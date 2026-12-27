//! Speculative verify passes on one conversation: `T` consecutive positions of the bound
//! seat in one pass through the batched-chat row kernels, each row attending causally to the rows before it.
//!
//! Row `i` is the token at position `pos + i`: row 0 the token already chosen, rows `1..T` drafts. The rows share the
//! dense projections, the MoE handoff and the head with `step_batch_chats` (the same kernels on the same scratch), so
//! a row computes what a batched chat row at that position computes. What differs is the seat: all rows belong to
//! one conversation, so
//!
//! * a row's window table names the ring slot or spill row of every position it may see, in a plain step's order
//!   (`spec_commit::window_table`), and the `T` rows' attention runs as one launch pair;
//! * compressed / index-key rows a row appends are read by the rows after it (the live row counts advance inside
//!   the pass);
//! * nothing a draft row writes replaces conversation state (`crate::spec_commit`): `spec_commit(kept)` copies the
//!   kept rows in, and a pass that is not committed leaves the conversation where it was.
use super::*;
use crate::spec_commit as plan;
use crate::spec_suffix::SPEC_MAX_T;

// The rows of a pass use the batched-chat scratch and its per-row indexer state.
const _: () = assert!(SPEC_MAX_T <= MAX_CHAT_BATCH);
const _: () = assert!(SPEC_MAX_T * 8 <= TOKP_PRE_OFF - TOKP_ARGMAX_OFF);

/// Scratch of the passes, reserved at load when they are requested (`spec_suffix::causal_verify_requested`).
pub(in crate::gpumodel) struct SpecBufs {
    /// [SPEC_MAX_T][W] i32: the rows' window tables at the attention kernel's stride
    wins: Buf,
    /// per layer with a compressor carry: its kv / score rows by position ([ratio - 1 + SPEC_MAX_T][hd] f32 each)
    journal: Vec<Option<(Buf, Buf)>>,
}

impl SpecBufs {
    pub(in crate::gpumodel) fn new(g: &Gpu, m: &Model, layers: &[DLayer]) -> Result<Self> {
        let c = &m.cfg;
        let rows = |ratio: usize| plan::journal_rows(ratio, SPEC_MAX_T) * c.head_dim * 4;
        let mut journal = Vec::with_capacity(layers.len());
        for (l, ml) in layers.iter().zip(&m.layers) {
            journal.push(match &l.comp_state {
                Some(_) => Some((g.alloc_zeroed(rows(ml.ratio))?, g.alloc_zeroed(rows(ml.ratio))?)),
                None => None,
            });
        }
        Ok(SpecBufs { wins: g.alloc_zeroed(SPEC_MAX_T * c.window * 4)?, journal })
    }

    pub(in crate::gpumodel) fn bytes(&self) -> usize {
        self.wins.bytes + self.journal.iter().flatten().map(|(k, s)| k.bytes + s.bytes).sum::<usize>()
    }
}

/// A pass waiting for `spec_commit`.
pub(in crate::gpumodel) struct SpecPass {
    p0: usize,
    t: usize,
    /// (compressed rows, index-key rows) per layer before the pass and after all of its rows
    before: Vec<(usize, usize)>,
    after: Vec<(usize, usize)>,
    /// the rows' Engram ids
    ids: Vec<i64>,
    /// per row: its logits came out non-finite (counted for the rows a commit keeps, never for dropped ones)
    bad: Vec<bool>,
    state_gen: u64,
}

/// What a verify pass returns: per row, the model's greedy choice for the next position, and (when asked for) the
/// raw logits.
pub struct SpecRows {
    pub argmax: Vec<u32>,
    /// empty unless the pass was asked for full logits
    pub logits: Vec<Vec<f32>>,
    /// per row: its logits hold a non-finite value. A pass reports this and counts nothing: `spec_commit` counts
    /// the rows it keeps, so a dropped draft row can never mark the conversation (`spec_suffix::cut_at_bad_row`).
    pub nonfinite: Vec<bool>,
}

/// The first largest finite-or-infinite value, as `argmax_f32_p1/p2` pick it; whether any value is not finite.
fn host_argmax(l: &[f32]) -> (u32, bool) {
    let (mut best, mut at, mut bad) = (f32::NEG_INFINITY, u32::MAX, false);
    for (i, &v) in l.iter().enumerate() {
        bad |= !v.is_finite();
        if v > best || (v == best && (i as u32) < at) {
            best = v;
            at = i as u32;
        }
    }
    (at, bad)
}

impl GpuModel<'_> {
    /// Rows the largest verify pass may have now; 1 when passes are unavailable (not requested at load, or a setup
    /// the batched-chat kernels do not cover).
    pub fn spec_causal_limit(&self) -> usize {
        if self.tp.is_some() { return 1; }
        // no passes with handoff settings under which a pass is not what plain steps compute (the tail skip, whose
        // keep rule looks at every row of a pass; expert deferral for one-row steps only): `PassEnv::refusal`.
        // Nothing is reserved at load with them either.
        if self.spec.is_none()
            || crate::spec_suffix::PassEnv::live().refusal().is_some()
            || self.chat_bufs.as_ref().is_none_or(|pb| pb.capacity() < SPEC_MAX_T)
            || self.spec_spill < plan::spill_rows(SPEC_MAX_T)
            || self.worker.is_none()
            || self.lp.is_some()
            || self.skip_experts
            || self.exp0.iter().any(|e| !e.is_fast())
            || self.aux.iter().any(|a| !a.exp.is_fast())
        {
            return 1;
        }
        SPEC_MAX_T
    }

    /// Ids below this are tokens a pass takes (the vocabulary, as far as the Engram id map reaches): image keys and
    /// other synthetic ids in a conversation's tokens are not.
    pub fn spec_vocab(&self) -> usize {
        self.m.cfg.vocab.min(self.m.cfg.engram_token_map.len())
    }

    /// True between a `verify_step_causal` and its `spec_commit` / `spec_abort`.
    pub fn spec_pending(&self) -> bool {
        self.spec_pass.is_some()
    }

    /// One pass over `tokens` (2..=`spec_causal_limit()`) at the bound conversation's next positions: `tokens[0]` is
    /// the token already chosen, the rest are drafts. Row `i` of the result is the model's output after
    /// `tokens[..=i]`. The conversation does not move: `spec_commit(kept)` then keeps the first `kept` tokens, and
    /// without it (`spec_abort`, or an error here) every later token sees the state from before the pass.
    /// `full_logits`: download every row's logits (sampling); otherwise only the rows' greedy choices leave the GPU.
    pub fn verify_step_causal(&mut self, tokens: &[u32], full_logits: bool) -> Result<SpecRows> {
        anyhow::ensure!(self.tp.is_none(), "causal verification incompatible with NVLink TP2");
        check_handoff_poison(self.is_handoff_poisoned())?;
        let t = tokens.len();
        anyhow::ensure!(self.spec_pass.is_none(), "a verify pass is waiting for spec_commit");
        if let Some(why) = crate::spec_suffix::PassEnv::live().refusal() {
            anyhow::bail!("verify passes are refused with {why}");
        }
        let limit = self.spec_causal_limit();
        anyhow::ensure!((2..=limit).contains(&t), "verify pass of {t} tokens (2..={limit} supported here)");
        // before any table is indexed: image keys (0xf000_0000 up) and other ids past the vocabulary are no tokens
        anyhow::ensure!(
            crate::spec_suffix::all_in_vocab(tokens, self.spec_vocab()),
            "verify pass with an id outside the vocabulary ({} tokens): {tokens:x?}",
            self.spec_vocab()
        );
        anyhow::ensure!(self.pos + t <= self.max_ctx, "context full");
        self.check_seat(self.pos + t)?;
        let pb = self.chat_bufs.take().expect("checked by spec_causal_limit");
        let sb = self.spec.take().expect("checked by spec_causal_limit");
        let p0 = self.pos;
        let counts = |gm: &Self| gm.layers.iter().map(|l| (l.n_comp, l.n_idx)).collect::<Vec<_>>();
        let before = counts(self);
        let ids: Vec<i64> = tokens.iter().map(|&tok| self.m.cfg.engram_token_map[tok as usize] as i64).collect();
        let mut published = false;
        self.verify_t = t;
        self.tier_sample = None;
        let evprof_on = self.evprof.is_some();
        if evprof_on {
            self.chat_ev_active = true;
        }
        let result = self.causal_pass(&pb, &sb, tokens, &ids, full_logits, &mut published);
        if evprof_on {
            self.chat_ev_active = false;
        }
        self.verify_t = 0;
        self.chat_bufs = Some(pb);
        self.spec = Some(sb);
        // The rows a pass appended sit behind the row counts until a commit counts them in.
        let after = counts(self);
        for (l, &(n_comp, n_idx)) in self.layers.iter_mut().zip(&before) {
            l.n_comp = n_comp;
            l.n_idx = n_idx;
        }
        self.pos = p0;
        let eg_poisoned = self.eng_gather.as_ref().is_some_and(|eg| eg.is_poisoned());
        let out = finalize_handoff_step(&mut self.handoff_poisoned, published || eg_poisoned, result);
        if self.handoff_poisoned {
            self.poison_handoff();
        }
        let rows = out?;
        self.seq_base = self.seq_base.wrapping_add(self.n_visits() as u32);
        // invalid numbers are counted at the commit, for kept rows only
        self.spec_pass = Some(SpecPass { p0, t, before, after, ids, bad: rows.nonfinite.clone(), state_gen: self.state_gen });
        if evprof_on {
            self.spec_ev = true;
            self.ev_collect_chats_nonfatal(t);
            self.spec_ev = false;
        }
        Ok(rows)
    }

    /// Drop a pass without keeping any of it (the conversation is where it was before the pass).
    pub fn spec_abort(&mut self) {
        self.spec_pass = None;
    }

    /// After `verify_step_causal`: keep its first `kept` tokens (1..=T; the chosen token and `kept - 1` drafts). The
    /// conversation is then exactly where decoding those tokens one at a time through the same rows would have left
    /// it, `download_logits` returns the last kept row's logits, and the between-token work of `kept` tokens runs
    /// (`after_pass`).
    pub fn spec_commit(&mut self, kept: usize) -> Result<()> {
        check_handoff_poison(self.is_handoff_poisoned())?;
        let pass = self.spec_pass.take().context("spec_commit without a verify pass")?;
        anyhow::ensure!((1..=pass.t).contains(&kept), "keep {kept} of {} rows", pass.t);
        anyhow::ensure!(
            plan::pass_current((pass.p0, pass.state_gen), (self.pos, self.state_gen)),
            "the conversation changed between the verify pass and its commit"
        );
        let res = self.spec_commit_rows(&pass, kept);
        if res.is_err() {
            // Some rows may be in: the conversation is neither before nor after the pass.
            self.poison_handoff();
        }
        res?;
        // B6: only the kept rows are the conversation's; a dropped draft row with invalid numbers changes nothing
        let bad = crate::spec_suffix::kept_nonfinite(&pass.bad, kept);
        if bad > 0 {
            self.nonfinite += bad;
            if !self.warned_nan {
                self.warned_nan = true;
                eprintln!("warning: non-finite logits in {bad} kept row(s) of a verify pass at position {} ({} rows, {kept} kept)", pass.p0, pass.t);
            }
        }
        self.after_pass(kept)
    }

    fn spec_commit_rows(&mut self, pass: &SpecPass, kept: usize) -> Result<()> {
        let m = self.m;
        let c = &m.cfg;
        let (w, hd, p0) = (c.window, c.head_dim, pass.p0);
        self.g.bind();
        let sb = self.spec.as_ref().context("verify pass scratch")?;
        let ring = plan::ring_commit(p0, kept, w);
        for (li, l) in self.layers.iter_mut().enumerate() {
            let row = |r: usize| (r * hd * 2) as u64;
            for r in &ring {
                self.g.dtod(l.window.ptr + row(r.dst), l.window.ptr + row(r.src), r.rows * hd * 2)?;
            }
            let ratio = m.layers[li].ratio;
            if let (Some((ks, ss)), Some((jk, js))) = (&l.comp_state, &sb.journal[li]) {
                let row = |r: usize| (r * hd * 4) as u64;
                for r in plan::carry_commit(p0, kept, ratio) {
                    self.g.dtod(ks.ptr + row(r.dst), jk.ptr + row(r.src), r.rows * hd * 4)?;
                    self.g.dtod(ss.ptr + row(r.dst), js.ptr + row(r.src), r.rows * hd * 4)?;
                }
            }
            let (b, a) = (pass.before[li], pass.after[li]);
            l.n_comp = plan::rows_kept(b.0, a.0, p0, kept, ratio);
            l.n_idx = plan::rows_kept(b.1, a.1, p0, kept, ratio);
        }
        self.engram_hist.extend_from_slice(&pass.ids[..kept]);
        self.pos = p0 + kept;
        let pb = self.chat_bufs.as_ref().context("verify pass rows")?;
        self.g.dtod(self.logits.ptr, pb.logits.ptr + ((kept - 1) * c.vocab * 4) as u64, c.vocab * 4)
    }

    fn causal_pass(
        &mut self,
        pb: &ChatBatchBufs,
        sb: &SpecBufs,
        tokens: &[u32],
        ids: &[i64],
        full_logits: bool,
        published: &mut bool,
    ) -> Result<SpecRows> {
        let m = self.m;
        let c = &m.cfg;
        let (n, d, hc, w, p0) = (tokens.len(), c.dim, c.hc, c.window, self.pos);
        if let Some(t) = self.tier {
            t.note_busy();
        }
        self.g.bind();
        self.img_rows.clear();
        let mut pos = Vec::with_capacity(n);
        // per row: its window table, then its visible row counts for index ratios 1 and 2 (as `window_row`)
        let mut windows = Vec::with_capacity(n * (w + 2));
        let mut tables = Vec::with_capacity(n * w);
        let mut hist = Vec::with_capacity(n);
        let mut chain = self.engram_hist[self.engram_hist.len().saturating_sub(c.engram_ngram.saturating_sub(1))..].to_vec();
        let mut h = vec![0f32; n * hc * d];
        let mut mix = vec![0f32; n * 24];
        for (i, &token) in tokens.iter().enumerate() {
            let p = p0 + i;
            pos.push(p as i32);
            let at = tables.len();
            tables.extend(plan::window_table(p0, i, w));
            windows.extend_from_slice(&tables[at..]);
            windows.extend([(p + 1) as i32, ((p + 1) / 2) as i32]);
            // each row's history holds the rows before it, as if they had been decoded
            hist.push(pending_history(&chain, ids[i], c.engram_ngram));
            chain.push(ids[i]);
            let offset = i * hc * d;
            m.embed.dequant(token as usize, &mut h[offset..offset + d]);
            for j in 1..hc {
                h.copy_within(offset..offset + d, offset + j * d);
            }
            mix[i * 24] = 1.;
        }
        anyhow::ensure!(windows.len() * 4 <= pb.wins.bytes && tables.len() * 4 <= sb.wins.bytes, "verify window scratch");
        // Every row's Engram ids are known here, before layer 0: hand them to the persistent threads first.
        let staged = self.eng_publish_batch(&hist)?;
        self.g.htod_sync(pb.pos.ptr, &pos)?;
        self.g.htod_sync(pb.wins.ptr, &windows)?;
        self.g.htod_sync(sb.wins.ptr, &tables)?;
        self.g.htod_sync(pb.h.ptr, &h)?;
        self.g.htod_sync(pb.mix_f.ptr, &mix)?;
        *published = !self.aux.is_empty();
        self.enqueue_aux(n)?;
        self.g.bind();
        let mut bound = 0usize;
        let mut rows = ChatRows { slots: &[], store: &mut [], bound: &mut bound, selection: Default::default(), causal: Some((n, sb)) };
        if staged {
            self.run_layers(LayerPass::Chats(pb, &mut rows), n, 0, true, true, None, Some(published))?;
            return self.causal_logits(pb, n, full_logits);
        }
        let fast = self.engram_fast;
        std::thread::scope(|scope| -> Result<()> {
            let (tx, rx) = std::sync::mpsc::channel();
            scope.spawn(move || {
                for eidx in 0..c.engram_layers.len() {
                    if tx.send(gather_histories(m, hist.iter().map(Vec::as_slice), n, eidx, fast)).is_err() {
                        break;
                    }
                }
            });
            self.run_layers(LayerPass::Chats(pb, &mut rows), n, 0, true, true, Some(&rx), Some(published))
        })?;
        self.causal_logits(pb, n, full_logits)
    }

    /// Output norm and head for every row (as `chunk_logits` for a verify pass), then the rows' greedy choices on the
    /// GPU, or all logits.
    fn causal_logits(&mut self, pb: &ChatBatchBufs, n: usize, full_logits: bool) -> Result<SpecRows> {
        let c = &self.m.cfg;
        let vocab = c.vocab;
        self.hc_pre_norm_rows_or_sep(pb.h.ptr, pb.mix_f.ptr, pb.x.ptr, &self.out_norm, n, false)?;
        if self.chat_ev_active {
            self.ev(c.n_layers, 0);
        }
        self.output_dot(pb.x.ptr, pb.logits.ptr, n)?;
        if self.chat_ev_active {
            self.ev(c.n_layers, 1);
        }
        if full_logits {
            let all: Vec<f32> = self.g.download(pb.logits.ptr, n * vocab)?;
            let logits: Vec<Vec<f32>> = all.chunks(vocab).map(|r| r.to_vec()).collect();
            let picks: Vec<(u32, bool)> = logits.iter().map(|l| host_argmax(l)).collect();
            return Ok(SpecRows { argmax: picks.iter().map(|p| p.0).collect(), nonfinite: picks.iter().map(|p| p.1).collect(), logits });
        }
        let p_v = self.argmax_part.ptr;
        let p_i = p_v + (ARGMAX_PARTS * 4) as u64;
        let p_nf = p_v + (ARGMAX_PARTS * 8) as u64;
        for t in 0..n {
            // the partials are reused row after row (one stream); each row's result has its own pinned host word pair
            let row = pb.logits.ptr + (t * vocab * 4) as u64;
            self.g.launch(self.k["argmax_f32_p1"], (ARGMAX_PARTS as u32, 1, 1), 256, 0, &[Arg::P(row), Arg::I(vocab as i32), Arg::P(p_v), Arg::P(p_i), Arg::P(p_nf)])?;
            self.g.launch(self.k["argmax_f32_p2"], (1, 1, 1), 128, 0, &[Arg::P(p_v), Arg::P(p_i), Arg::P(p_nf), Arg::I(ARGMAX_PARTS as i32), Arg::P(self.argmax_host_dev + (t * 8) as u64)])?;
        }
        self.g.sync()?;
        let mut out = SpecRows { argmax: Vec::with_capacity(n), logits: vec![], nonfinite: Vec::with_capacity(n) };
        for t in 0..n {
            let (best, bad) = unsafe {
                let p = self.tokp_host.host_ptr().add(TOKP_ARGMAX_OFF + t * 8) as *const u32;
                (std::ptr::read_volatile(p), std::ptr::read_volatile(p.add(1)) != 0)
            };
            out.argmax.push(best);
            out.nonfinite.push(bad);
        }
        Ok(out)
    }

    /// The rows' cache writes and selections for layer `li`, then their attention: `chat_attention`'s per-seat part
    /// for the rows of one conversation.
    pub(super) fn causal_rows(&mut self, pb: &ChatBatchBufs, li: usize, rows: &mut ChatRows) -> Result<()> {
        let (n, sb) = rows.causal.expect("causal rows");
        let p0 = self.pos;
        let mut ks = [0usize; MAX_CHAT_BATCH];
        // The indexer reads the row's position from the model.
        let cached = self.causal_caches(pb, sb, li, n, p0, rows, &mut ks);
        self.pos = p0;
        cached?;
        let c = &self.m.cfg;
        let (nh, hd, w) = (c.n_heads, c.head_dim, c.window);
        let l = &self.layers[li];
        let cache = |source: usize, k: usize| if k == 0 { 0 } else { self.layers[source].comp_cache.as_ref().unwrap().ptr };
        let at = |ptr: u64, i: usize, width: usize| ptr + (i * width * 4) as u64;
        // One launch pair when every row reads a full top-k (the kernel's index stride) from the same cache, or none.
        let source = rows.selection[0].source;
        let together = ks[..n].iter().all(|&k| k == ks[0])
            && (ks[0] == 0 || (ks[0] == c.idx_topk && rows.selection[..n].iter().all(|s| s.source == source)));
        if together {
            self.sparse_attn_small(n, pb.q.ptr, l.window.ptr, sb.wins.ptr, w, cache(source, ks[0]), pb.compidx.ptr, ks[0], l.sinks.ptr, pb.q.ptr)?;
        } else {
            for i in 0..n {
                let q = at(pb.q.ptr, i, nh * hd);
                self.sparse_attn_small(1, q, l.window.ptr, at(sb.wins.ptr, i, w), w, cache(rows.selection[i].source, ks[i]), at(pb.compidx.ptr, i, c.idx_topk), ks[i], l.sinks.ptr, q)?;
            }
        }
        if self.evprof.is_some() {
            self.ev_chat(li, n - 1, 2);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn causal_caches(&mut self, pb: &ChatBatchBufs, sb: &SpecBufs, li: usize, n: usize, p0: usize, rows: &mut ChatRows, ks: &mut [usize; MAX_CHAT_BATCH]) -> Result<()> {
        let (dim, q_lora, hd, w, topk) = {
            let c = &self.m.cfg;
            (c.dim, c.q_lora, c.head_dim, c.window, c.idx_topk)
        };
        let compressed = self.m.layers[li].ratio > 0;
        let kv_batched = (2..=crate::handoff::MAXT).contains(&n) && hd <= 1024 && hd % 32 == 0;
        if kv_batched {
            let l = &self.layers[li];
            let f = if compressed { &self.freqs.1 } else { &self.freqs.0 };
            let mut dsts = [0u64; crate::handoff::MAXT];
            for i in 0..n {
                dsts[i] = l.window.ptr + (plan::ring_row(p0, i, w) * hd * 2) as u64;
            }
            self.kv_norm_rope_store_batch(pb.kv.ptr, &l.kv_norm, hd, f, pb.pos.ptr, 0, &dsts, n)?;
        }
        let ev_on = self.evprof.is_some();
        for i in 0..n {
            self.pos = p0 + i;
            let state = &mut rows.selection[i];
            self.comp_src = state.source;
            self.idxk_src = state.index;
            self.rows_seen = state.seen;
            self.topk_k = state.k;
            let at = |ptr: u64, width: usize| ptr + (i * width * 4) as u64;
            let keep = pb.keep.ptr + (i * pb.keep_stride()) as u64;
            ks[i] = self.spec_cache(li, sb, p0, i, at(pb.x.ptr, dim), at(pb.qr.ptr, q_lora), at(pb.kv.ptr, hd), at(pb.wins.ptr, w + 2), keep, at(pb.compidx.ptr, topk), kv_batched)?;
            if ev_on {
                self.ev_chat(li, i, 1);
                // the rows' attention is one launch after the last row: it is timed on the last row
                if i + 1 < n {
                    self.ev_chat(li, i, 2);
                }
            }
            *state = Selection { source: self.comp_src, index: self.idxk_src, seen: self.rows_seen, k: self.topk_k };
        }
        Ok(())
    }

    /// `decode_cache` for row `i` of a pass that started at `p0` (`self.pos` is the row's position `p0 + i`): the
    /// same launches in the same order, with the window row and the compressor carry written where a draft row may
    /// write (`spec_commit`).
    #[allow(clippy::too_many_arguments)]
    fn spec_cache(&mut self, li: usize, sb: &SpecBufs, p0: usize, i: usize, x: u64, qr: u64, kv: u64, tokp: u64, keep: u64, idx: u64, kv_stored: bool) -> Result<usize> {
        let c = &self.m.cfg;
        let (t, hd, ratio) = (self.pos, c.head_dim, self.m.layers[li].ratio);
        debug_assert_eq!(t, p0 + i);
        let compressed = ratio > 0;
        let l = &self.layers[li];
        let w = c.window;
        if !kv_stored {
            let f = if compressed { &self.freqs.1 } else { &self.freqs.0 };
            let ring = l.window.ptr + (plan::ring_row(p0, i, w) * hd * 2) as u64;
            self.g.launch(self.k["kv_norm_rope_store"], (1, 1, 1), 1024, 0, &[Arg::P(kv), Arg::P(l.kv_norm.ptr), Arg::I(hd as i32), Arg::F(c.eps), Arg::P(f.ptr), Arg::I(c.rope_dim as i32), Arg::I(t as i32), Arg::P(ring)])?;
        }
        if self.evprof.is_some() {
            self.ev_chat(li, i, 0);
        }
        let mut n_comp_rows = 0usize;
        if compressed {
            let compress_len = (t + 1) / ratio;
            let is_src = c.kv_sources.contains(&li);
            let mut have_latent = false;
            if is_src {
                let l = &self.layers[li];
                if ratio == 1 {
                    self.gemv(l.comp_kv.as_ref().unwrap(), x, self.lat.ptr)?;
                    self.rmsnorm(self.lat.ptr, l.comp_norm.as_ref().unwrap(), self.lat.ptr, hd, false)?;
                    have_latent = true;
                } else {
                    let (ks, ss) = l.comp_state.as_ref().unwrap();
                    let (jk, js) = sb.journal[li].as_ref().context("verify pass: no carry journal for this layer")?;
                    let row = |r: usize| (r * hd * 4) as u64;
                    if i == 0 {
                        // the open group's positions before the pass, from the carry (which the pass leaves alone)
                        if let Some(seed) = plan::journal_seed(p0, ratio) {
                            self.g.dtod(jk.ptr + row(seed.dst), ks.ptr + row(seed.src), seed.rows * hd * 4)?;
                            self.g.dtod(js.ptr + row(seed.dst), ss.ptr + row(seed.src), seed.rows * hd * 4)?;
                        }
                    }
                    let mine = row(plan::journal_row(ratio, i));
                    self.gemv(l.comp_kv.as_ref().unwrap(), x, jk.ptr + mine)?;
                    self.gemv(l.comp_gate.as_ref().unwrap(), x, js.ptr + mine)?;
                    if let Some(from) = plan::pool_from(p0, i, ratio) {
                        self.g.launch(self.k["compress_pool"], (1, 1, 1), 512, 0, &[Arg::P(jk.ptr + row(from)), Arg::P(js.ptr + row(from)), Arg::P(self.lat.ptr), Arg::I(ratio as i32), Arg::I(hd as i32)])?;
                        self.rmsnorm(self.lat.ptr, l.comp_norm.as_ref().unwrap(), self.lat.ptr, hd, false)?;
                        have_latent = true;
                    }
                }
                self.comp_src = li;
            }
            if c.index_sources.contains(&li) {
                if compress_len == 0 {
                    self.topk_k = 0;
                } else {
                    self.indexer(li, have_latent, x, qr, tokp, keep, idx, i)?;
                }
            }
            if have_latent {
                self.rope(self.lat.ptr, 1, hd, true, t + 1 - ratio, false)?;
                self.append_cache(li, self.lat.ptr, 1, false)?;
                self.layers[li].n_comp += 1;
            }
            n_comp_rows = self.topk_k;
            if n_comp_rows > 0 {
                self.check_readable("compressed rows read", li, self.rows_seen, self.layers[self.comp_src].n_comp)?;
            }
        }
        Ok(n_comp_rows)
    }
}

#[test]
fn host_argmax_picks_the_first_largest_and_flags_bad_values() {
    assert_eq!(host_argmax(&[0.5, 2.0, 2.0, -1.0]), (1, false));
    assert_eq!(host_argmax(&[f32::NAN, 1.0, f32::INFINITY]), (2, true));
    assert_eq!(host_argmax(&[f32::NEG_INFINITY, f32::NEG_INFINITY]), (0, true));
}

#[test]
fn a_pass_fits_the_chat_scratch_and_the_argmax_host_words() {
    assert!(SPEC_MAX_T <= MAX_CHAT_BATCH);
    assert_eq!(plan::spill_rows(SPEC_MAX_T), SPEC_MAX_T - 1);
    // the window tables of a pass and a plain step agree on row 0
    for (p0, w) in [(0usize, 4usize), (1, 4), (8, 4), (130, 128)] {
        let plain: Vec<i32> = window_row(p0, w).take(w).collect();
        assert_eq!(plan::window_table(p0, 0, w).collect::<Vec<_>>(), plain, "p0 {p0} w {w}");
    }
}
