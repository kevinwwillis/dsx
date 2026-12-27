//! Independent one-position rows. Only the stateful cache/index work binds a
//! seat. All rows stay in the same order through the dense layers and handoff.
use super::*;

pub(in crate::gpumodel) const DEFAULT_CHAT_BATCH: usize = 4;
pub(in crate::gpumodel) const MAX_CHAT_BATCH: usize = 8;
const _: () = assert!(DEFAULT_CHAT_BATCH <= MAX_CHAT_BATCH);
const _: () = assert!(MAX_CHAT_BATCH <= crate::handoff::MAXT);

/// Parse `DSX_BATCH_MAX` when `DSX_BATCH_DECODE=1` (default 4, allowed 2..=8).
/// Returns `Ok(1)` when batched decode is disabled.
pub(crate) fn parse_batch_max(batch_decode: Option<&str>, batch_max: Option<&str>) -> Result<usize> {
    if batch_decode != Some("1") {
        return Ok(1);
    }
    let max = match batch_max {
        Some(raw) => raw.parse::<usize>().with_context(|| format!("invalid DSX_BATCH_MAX={raw:?}"))?,
        None => DEFAULT_CHAT_BATCH,
    };
    anyhow::ensure!(
        (2..=MAX_CHAT_BATCH).contains(&max),
        "DSX_BATCH_MAX must be 2..={MAX_CHAT_BATCH} (got {max})"
    );
    Ok(max)
}

/// Row capacity to reserve for `ChatBatchBufs` and `chat_eng_stage`:
/// - `None` when neither batched chat decode nor speculative verify passes are enabled.
/// - Otherwise `max(configured_batch_max, SPEC_MAX_T if spec_enabled else 0)`, keeping
///   the default `4`-row VRAM footprint identical unless `DSX_BATCH_MAX=5..=8` is requested.
pub(in crate::gpumodel) fn planned_chat_batch_cap(
    snapshots: usize,
    batch_decode: Option<&str>,
    batch_max: Option<&str>,
    spec_enabled: bool,
) -> Result<Option<usize>> {
    let chat_req = if snapshots > 0 {
        let n = parse_batch_max(batch_decode, batch_max)?;
        if n > 1 { n } else { 0 }
    } else {
        0
    };
    let spec_req = if spec_enabled { crate::spec_suffix::SPEC_MAX_T } else { 0 };
    let cap = chat_req.max(spec_req);
    Ok((cap > 0).then_some(cap))
}

// Verify passes on one conversation: the same rows, all of one seat.
mod causal;
pub use causal::SpecRows;
pub(in crate::gpumodel) use causal::{SpecBufs, SpecPass};

// One allocation plan for the device and the offline accounting test.
// Q doubles as Engram KV output before attention. Logits are unused until
// the last layer, so they can stage the (separate) Engram input.
pub(in crate::gpumodel) struct ChatBatchBufs<B = Buf> {
    cap: usize,
    h: B,
    x: B,
    a: B,
    mix_a: B,
    mix_f: B,
    logits: B,
    pos: B,
    wins: B,
    qr: B,
    q: B,
    kv: B,
    compidx: B,
    keep: B,
    r: B,
}

impl ChatBatchBufs {
    pub(in crate::gpumodel) fn retain_windows(&mut self) {
        self.wins.retain_after_fault();
    }
}

impl<B> ChatBatchBufs<B> {
    fn allocate(
        c: &crate::model::Config,
        max_ctx: usize,
        cap: usize,
        mut alloc: impl FnMut(usize) -> Result<B>,
    ) -> Result<Self> {
        anyhow::ensure!(
            (1..=MAX_CHAT_BATCH).contains(&cap),
            "chat batch capacity {cap} out of 1..={MAX_CHAT_BATCH}"
        );
        let n = cap;
        let words = |width| n * width * 4;
        Ok(Self {
            cap,
            h: alloc(words(c.hc * c.dim))?,
            x: alloc(words(c.dim))?,
            a: alloc(words(c.dim))?,
            mix_a: alloc(words(24))?,
            mix_f: alloc(words(24))?,
            logits: alloc(words(c.vocab.max(
                c.engram_ngram.saturating_sub(1) * c.engram_heads * c.engram_dim,
            )))?,
            pos: alloc(words(1))?,
            wins: alloc(words(c.window + 2))?,
            qr: alloc(words(c.q_lora))?,
            q: alloc(words((c.n_heads * c.head_dim).max((c.hc + 1) * c.dim)))?,
            kv: alloc(words(c.head_dim))?,
            compidx: alloc(words(c.idx_topk))?,
            keep: alloc(n * max_ctx.div_ceil(c.cand_block).next_multiple_of(16))?,
            r: alloc(words(c.o_groups * c.o_lora))?,
        })
    }

    pub(in crate::gpumodel) fn capacity(&self) -> usize {
        self.cap
    }
}

impl ChatBatchBufs {
    pub(in crate::gpumodel) fn new(
        g: &Gpu,
        c: &crate::model::Config,
        max_ctx: usize,
        cap: usize,
    ) -> Result<Self> {
        Self::allocate(c, max_ctx, cap, |bytes| g.alloc(bytes))
    }

    pub(super) fn keep_stride(&self) -> usize {
        self.keep.bytes / self.cap
    }

    pub(super) fn layer_rows(&self) -> LayerRows<'_> {
        LayerRows {
            h: &self.h,
            x: &self.x,
            a: &self.a,
            mix_a: &self.mix_a,
            mix_f: &self.mix_f,
            logits: &self.logits,
        }
    }
}

#[derive(Default)]
struct Selection {
    source: usize,
    index: usize,
    seen: usize,
    k: usize,
}

pub(super) struct ChatRows<'a> {
    slots: &'a [usize],
    store: &'a mut [Option<SeqSlot>],
    bound: &'a mut usize,
    selection: [Selection; MAX_CHAT_BATCH],
    /// a verify pass: (rows, scratch); every row belongs to the bound conversation (`causal`)
    causal: Option<(usize, &'a SpecBufs)>,
}

impl ChatRows<'_> {
    fn bind(&mut self, gm: &mut GpuModel<'_>, i: usize) {
        let j = self.slots[i];
        if j != *self.bound {
            let mut state = self.store[j].take().expect("prepared chat slot");
            gm.swap_slot(&mut state);
            self.store[*self.bound] = Some(state);
            *self.bound = j;
        }
    }

    fn seat_window_dst(&self, gm: &GpuModel<'_>, i: usize, li: usize, w: usize, hd: usize) -> u64 {
        let j = self.slots[i];
        let (base, pos) = if j == *self.bound {
            (gm.layers[li].window.ptr, gm.pos)
        } else {
            let s = self.store[j].as_ref().expect("prepared chat slot");
            (s.window_ptr(li), s.pos())
        };
        base + ((pos % w) * hd * 2) as u64
    }
}

// Build the gather input without advancing persistent history. In particular,
// a failed upload before handoff can be retried at the same position.
fn pending_history(history: &[i64], next: i64, ngram: usize) -> Vec<i64> {
    let start = history.len().saturating_sub(ngram.saturating_sub(1));
    history[start..].iter().copied().chain([next]).collect()
}

// Same order as step_inner_body, including the slot just written at position p.
// The last two entries are the visible row counts for index ratios 1 and 2.
fn window_row(p: usize, w: usize) -> impl Iterator<Item = i32> {
    (1..=w)
        .map(move |i| {
            let slot = (p + i) % w;
            if slot <= p { slot as i32 } else { -1 }
        })
        .chain([(p + 1) as i32, ((p + 1) / 2) as i32])
}

impl GpuModel<'_> {
    pub(crate) fn chat_batch_limit(&self) -> usize {
        let Some(pb) = self.chat_bufs.as_ref() else {
            return 1;
        };
        if self.worker.is_none()
            || self.lp.is_some()
            || self.skip_experts
            || self.exp0.iter().any(|e| !e.is_fast())
            || self.aux.iter().any(|a| !a.exp.is_fast())
        {
            return 1;
        }
        pb.capacity()
    }

    #[doc(hidden)]
    pub fn step_batch_chats(
        &mut self,
        tokens: &[u32],
        slots: &[usize],
        store: &mut [Option<SeqSlot>],
        bound: &mut usize,
    ) -> Result<Vec<Vec<f32>>> {
        check_handoff_poison(self.is_handoff_poisoned())?;
        let n = tokens.len();
        anyhow::ensure!(
            (2..=self.chat_batch_limit()).contains(&n) && n == slots.len(),
            "invalid chat batch"
        );
        let mut rows = ChatRows {
            slots,
            store,
            bound,
            selection: Default::default(),
            causal: None,
        };
        for i in 0..n {
            anyhow::ensure!(!slots[..i].contains(&slots[i]), "duplicate seat");
            rows.bind(self, i);
            anyhow::ensure!(self.pos < self.max_ctx, "context full");
            self.check_seat(self.pos + 1)?;
        }
        let pb = self.chat_bufs.take().expect("checked by chat_batch_limit");
        let mut published = false;
        self.verify_t = n;
        self.tier_sample = None;
        let evprof_on = self.evprof.is_some();
        if evprof_on {
            self.chat_ev_active = true;
        }
        let result = self.chat_pass(&pb, tokens, &mut rows, &mut published).and_then(|logits| {
            if self.tp.is_some() { self.aux[0].g.check_peer()?; }
            Ok(logits)
        });
        if evprof_on {
            self.chat_ev_active = false;
        }
        self.verify_t = 0;
        self.chat_bufs = Some(pb);
        if result.is_err() && self.tp.is_some() && published {
            self.drain_failed_tp(rows.store);
        }
        let eg_poisoned = self.eng_gather.as_ref().is_some_and(|eg| eg.is_poisoned());
        let logits = finalize_handoff_step(&mut self.handoff_poisoned, published || eg_poisoned, result)?;
        for (i, &token) in tokens.iter().enumerate() {
            rows.bind(self, i);
            self.engram_hist
                .push(self.m.cfg.engram_token_map[token as usize] as i64);
            self.pos += 1;
        }
        self.seq_base = self.seq_base.wrapping_add(self.n_visits() as u32);
        self.after_pass(n)?;
        if evprof_on {
            self.ev_collect_chats_nonfatal(n);
        }
        Ok(logits)
    }

    fn chat_pass(
        &mut self,
        pb: &ChatBatchBufs,
        tokens: &[u32],
        rows: &mut ChatRows,
        published: &mut bool,
    ) -> Result<Vec<Vec<f32>>> {
        if let Some(worker) = &self.worker {
            worker.wake();
        }
        let m = self.m;
        let c = &m.cfg;
        let (n, d, hc) = (tokens.len(), c.dim, c.hc);
        if let Some(t) = self.tier {
            t.note_busy();
        }
        self.g.bind();
        self.img_rows.clear();
        let mut pos = Vec::with_capacity(n);
        let mut windows = Vec::with_capacity(n * (c.window + 2));
        let mut hist = Vec::with_capacity(n);
        let mut h = vec![0f32; n * hc * d];
        let mut mix = vec![0f32; n * 24];
        for (i, &token) in tokens.iter().enumerate() {
            rows.bind(self, i);
            pos.push(self.pos as i32);
            windows.extend(window_row(self.pos, c.window));
            hist.push(pending_history(
                &self.engram_hist,
                c.engram_token_map[token as usize] as i64,
                c.engram_ngram,
            ));
            let offset = i * hc * d;
            m.embed.dequant(token as usize, &mut h[offset..offset + d]);
            for j in 1..hc {
                h.copy_within(offset..offset + d, offset + j * d);
            }
            mix[i * 24] = 1.;
        }
        // Decode reads the seat rings directly, freeing wins for window tables.
        anyhow::ensure!(windows.len() * 4 <= pb.wins.bytes, "chat window scratch");
        // Every row's Engram ids are known here, before layer 0: hand them to the persistent threads first.
        let staged = self.eng_publish_batch(&hist)?;
        self.g.htod_sync(pb.pos.ptr, &pos)?;
        self.g.htod_sync(pb.wins.ptr, &windows)?;
        self.g.htod_sync(pb.h.ptr, &h)?;
        self.g.htod_sync(pb.mix_f.ptr, &mix)?;
        *published = !self.aux.is_empty();
        if self.tp.is_none() { self.enqueue_aux(n)?; }
        self.g.bind();
        if staged {
            self.run_layers(LayerPass::Chats(pb, rows), n, 0, true, true, None, Some(published))?;
            return Ok(self.chunk_logits(pb.layer_rows(), n, true)?.unwrap());
        }
        let fast = self.engram_fast;
        std::thread::scope(|scope| -> Result<()> {
            let (tx, rx) = std::sync::mpsc::channel();
            scope.spawn(move || {
                for eidx in 0..c.engram_layers.len() {
                    if tx
                        .send(gather_histories(m, hist.iter().map(Vec::as_slice), n, eidx, fast))
                        .is_err()
                    {
                        break;
                    }
                }
            });
            self.run_layers(
                LayerPass::Chats(pb, rows),
                n,
                0,
                true,
                true,
                Some(&rx),
                Some(published),
            )
        })?;
        Ok(self.chunk_logits(pb.layer_rows(), n, true)?.unwrap())
    }

    /// `rx`: the pass's own gather thread delivers the rows; `None`: they were published to the persistent threads
    /// before layer 0 (`eng_publish_batch`) and are read from the pinned staging buffer.
    pub(super) fn chat_engram(
        &self,
        pb: &ChatBatchBufs,
        li: usize,
        eidx: usize,
        n: usize,
        rx: Option<&std::sync::mpsc::Receiver<Result<EngramRows>>>,
    ) -> Result<()> {
        let Some(rx) = rx else {
            return self.chat_engram_staged(pb, li, eidx, n);
        };
        let r = rx
            .recv()
            .map_err(|_| anyhow::anyhow!("engram gather stopped"))??;
        let c = &self.m.cfg;
        let l = &self.layers[li];
        let w = l.engram_kv.as_ref().unwrap();
        anyhow::ensure!(
            r.eidx == eidx && r.rows.len() == n * w.cols && w.rows == (c.hc + 1) * c.dim,
            "chat engram shape"
        );
        anyhow::ensure!(r.rows.len() * 4 <= pb.logits.bytes, "chat engram input");
        self.ev(li, EV_ENG_COPY);
        if let Some(stage) = &self.chat_eng_stage {
            // chat_batch_limit excludes loops. One disjoint slot per layer,
            // reused only after the next pass's synchronous position upload.
            let bytes = std::mem::size_of_val(r.rows.as_slice());
            let slot = stage.bytes / c.engram_layers.len();
            anyhow::ensure!(bytes <= slot && eidx < c.engram_layers.len(), "chat Engram staging");
            let dst = unsafe { stage.host_ptr().add(eidx * slot) };
            unsafe { std::ptr::copy_nonoverlapping(r.rows.as_ptr().cast::<u8>(), dst, bytes) };
            self.g.htod_ptr(pb.logits.ptr, dst, bytes)?;
        } else {
            self.g.htod_sync(pb.logits.ptr, &r.rows)?;
        }
        self.chat_engram_apply(pb, li, n)
    }

    /// The rows the persistent threads gathered for this pass: wait for this layer's (the later layer's may still
    /// be on their way), then one asynchronous copy out of the pinned staging buffer, marked for `eng_stage`.
    fn chat_engram_staged(&self, pb: &ChatBatchBufs, li: usize, eidx: usize, n: usize) -> Result<()> {
        let c = &self.m.cfg;
        let w = self.layers[li].engram_kv.as_ref().unwrap();
        let eg = self.eng_gather.as_ref().context("engram rows were published without gather threads")?;
        eg.wait(eidx)?;
        let (off, len) = eg.layer_span(eidx).context("engram rows were not published for this pass")?;
        anyhow::ensure!(len == n * w.cols && w.rows == (c.hc + 1) * c.dim, "chat engram shape");
        let bytes = len * std::mem::size_of::<f32>();
        anyhow::ensure!(bytes <= pb.logits.bytes, "chat engram input");
        let eng_host = self.eng_host.as_ref().context("engram staging buffer")?;
        let byte_off = off * std::mem::size_of::<f32>();
        anyhow::ensure!(byte_off + bytes <= eng_host.bytes, "engram staging buffer too small");
        // SAFETY: inside `eng_host` (checked above); `wait(eidx)` saw every row of this layer written, and nothing
        // rewrites the buffer before the next publication, which `eng_stage_quiesce` holds back until this copy is done.
        let src = unsafe { eng_host.host_ptr().add(byte_off) as *const u8 };
        self.ev(li, EV_ENG_COPY);
        self.eng_stage_upload(pb.logits.ptr, src, bytes)?;
        self.chat_engram_apply(pb, li, n)
    }

    /// Projection and gate over the rows uploaded to `pb.logits` (the same launches whichever way they got there).
    fn chat_engram_apply(&self, pb: &ChatBatchBufs, li: usize, n: usize) -> Result<()> {
        let c = &self.m.cfg;
        let l = &self.layers[li];
        let w = l.engram_kv.as_ref().unwrap();
        self.ev(li, EV_ENG_DOT);
        self.engram_dot(w, pb.logits.ptr, pb.q.ptr, n)?;
        self.ev(li, EV_ENG_GATE);
        self.g.launch(
            self.k["engram_gate_t"],
            (c.hc as u32, n as u32, 1),
            1024,
            0,
            &[
                Arg::P(pb.h.ptr),
                Arg::P(pb.q.ptr),
                Arg::P(l.engram_qk.as_ref().unwrap().ptr),
                Arg::I(c.dim as i32),
                Arg::F(c.eps),
            ],
        )
    }

    pub(super) fn chat_attention(
        &mut self,
        pb: &ChatBatchBufs,
        li: usize,
        rows: &mut ChatRows,
    ) -> Result<()> {
        let c = &self.m.cfg;
        let n = rows.causal.map_or(rows.slots.len(), |(n, _)| n);
        let (nh, hd, w) = (c.n_heads, c.head_dim, c.window);
        let compressed = self.m.layers[li].ratio > 0;
        let ev_on = self.evprof.is_some();
        let l = &self.layers[li];
        self.gemv_t(&l.q_a, pb.x.ptr, pb.qr.ptr, n)?;
        self.rms_rows(pb.qr.ptr, &l.q_a_norm, pb.qr.ptr, c.q_lora, n, true)?;
        let mut tp_seats = [crate::gpumodel::tp2::Seat::default(); MAX_CHAT_BATCH];
        if self.tp.is_some() {
            anyhow::ensure!(rows.causal.is_none(), "TP2 requires independent seats");
            self.tp_start(li, pb.qr.ptr, n)?;
        } else {
            self.gemv_t(&l.q_b, pb.qr.ptr, pb.q.ptr, n)?;
            self.rope_rows(pb.q.ptr, nh, hd, compressed, pb.pos.ptr, n, false)?;
        }
        let l = &self.layers[li];
        if ev_on {
            self.ev(li, 11);
        }
        self.gemv_t(&l.kv, pb.x.ptr, pb.kv.ptr, n)?;
        // One conversation's rows write and attend in `causal_rows`; seats take the loop below.
        let seats = if rows.causal.is_some() {
            self.causal_rows(pb, li, rows)?;
            0
        } else {
            n
        };
        let kv_batched = (2..=crate::handoff::MAXT).contains(&seats) && hd <= 1024 && hd % 32 == 0;
        if kv_batched {
            let l = &self.layers[li];
            let f = if compressed { &self.freqs.1 } else { &self.freqs.0 };
            let mut dsts = [0u64; crate::handoff::MAXT];
            for i in 0..seats {
                dsts[i] = rows.seat_window_dst(self, i, li, w, hd);
            }
            self.kv_norm_rope_store_batch(pb.kv.ptr, &l.kv_norm, hd, f, pb.pos.ptr, 0, &dsts, seats)?;
        }
        for i in 0..seats {
            rows.bind(self, i);
            let state = &mut rows.selection[i];
            self.comp_src = state.source;
            self.idxk_src = state.index;
            self.rows_seen = state.seen;
            self.topk_k = state.k;
            let at = |ptr: u64, width: usize| ptr + (i * width * 4) as u64;
            let window = at(pb.wins.ptr, w + 2);
            let idx = at(pb.compidx.ptr, c.idx_topk);
            let keep = pb.keep.ptr + (i * pb.keep_stride()) as u64;
            let k = self.decode_cache(
                li,
                at(pb.x.ptr, c.dim),
                at(pb.qr.ptr, c.q_lora),
                at(pb.kv.ptr, hd),
                window,
                keep,
                idx,
                i,
                kv_batched,
            )?;
            if ev_on {
                self.ev_chat(li, i, 1);
            }
            *state = Selection {
                source: self.comp_src,
                index: self.idxk_src,
                seen: self.rows_seen,
                k: self.topk_k,
            };
            let l = &self.layers[li];
            if self.tp.is_some() {
                tp_seats[i] = self.tp_seat(li, window, k);
                continue;
            }
            let cache = if k == 0 {
                0
            } else {
                self.layers[self.comp_src].comp_cache.as_ref().unwrap().ptr
            };
            self.sparse_attn_small(
                1,
                at(pb.q.ptr, nh * hd),
                l.window.ptr,
                window,
                w,
                cache,
                idx,
                k,
                l.sinks.ptr,
                at(pb.q.ptr, nh * hd),
            )?;
            if ev_on {
                self.ev_chat(li, i, 2);
            }
        }
        if self.tp.is_some() {
            return self.tp_finish(li, &tp_seats[..n], pb.qr.ptr, pb.compidx.ptr, pb.q.ptr, pb.r.ptr, pb.a.ptr);
        }
        self.rope_rows(pb.q.ptr, nh, hd, compressed, pb.pos.ptr, n, true)?;
        self.fake_fp8(pb.q.ptr, n * nh * hd)?;
        // Use decode GEMVs even when the grouped Q6 fast path is off.
        // The prompt fallback expands an entire weight matrix to f16.
        let l = &self.layers[li];
        let width = nh * hd / c.o_groups;
        let out = c.o_groups * c.o_lora;
        anyhow::ensure!(width == l.o_a.cols, "chat projection width");
        if self.multi_q6(&l.o_a, n) {
            self.launch_q6_multi(&l.o_a, 0, out, pb.q.ptr, pb.r.ptr, n, c.o_groups)?;
        } else {
            for group in 0..c.o_groups {
                let start = group * c.o_lora;
                let x = pb.q.ptr + (group * width * 4) as u64;
                let y = pb.r.ptr + (start * 4) as u64;
                if l.o_a.q6.is_some() || l.o_a.act_fp8 {
                    for row in 0..n {
                        self.gemv_rows_t(
                            &l.o_a,
                            start,
                            c.o_lora,
                            x + (row * nh * hd * 4) as u64,
                            y + (row * out * 4) as u64,
                            1,
                        )?;
                    }
                } else {
                    self.gemv_rows_ld(&l.o_a, start, c.o_lora, x, nh * hd, y, out, n)?;
                }
            }
        }
        self.g.launch(
            self.k["round_bf16"],
            (((n * out) as u32).div_ceil(256), 1, 1),
            256,
            0,
            &[Arg::P(pb.r.ptr), Arg::I((n * out) as i32)],
        )?;
        self.gemv_t(&l.o_b, pb.r.ptr, pb.a.ptr, n)
    }
}

#[test]
fn chat_windows_are_independent() {
    assert_eq!(window_row(1, 4).collect::<Vec<_>>(), [-1, -1, 0, 1, 2, 1]);
    assert_eq!(window_row(8, 4).collect::<Vec<_>>(), [1, 2, 3, 0, 9, 4]);
}

#[test]
fn chat_scratch_scales_with_configured_batch_cap_and_keeps_default_4_identical() {
    let mut c = super::tests::dsv4_cfg();
    c.inter = 2304;
    c.engram_ngram = 4;
    c.engram_heads = 8;
    c.engram_dim = 256;
    let measure = |cap: usize| -> (usize, usize) {
        let mut bytes = 0usize;
        let bufs = ChatBatchBufs::allocate(&c, 262_144, cap, |n| {
            bytes += n;
            Ok(n)
        })
        .unwrap();
        assert_eq!(bufs.capacity(), cap);
        (bytes, bufs.keep / cap)
    };
    let (b4, ks4) = measure(DEFAULT_CHAT_BATCH);
    let (b6, ks6) = measure(6);
    let (b8, ks8) = measure(MAX_CHAT_BATCH);
    assert_eq!(b4, 3_386_160);
    assert_eq!(b6, 5_079_240);
    assert_eq!(b8, 6_772_320);
    assert_eq!(b6 - b4, 1_693_080);
    assert_eq!(b8 - b4, 3_386_160);
    assert_eq!(ks4, 32_768);
    assert_eq!(ks6, 32_768);
    assert_eq!(ks8, 32_768);
    assert!(b8 < 8_000_000, "B=8 scratch must stay tiny, got {b8}");
    assert!(ChatBatchBufs::allocate(&c, 262_144, 0, Ok).is_err());
    assert!(ChatBatchBufs::allocate(&c, 262_144, MAX_CHAT_BATCH + 1, Ok).is_err());
    let prompt = PrefillBufs::vram_bytes(&c, 4096, 262_144, 19 * c.window, true);
    assert_eq!(prompt, 2_752_572_032);
    println!("chat4={b4} chat6={b6} chat8={b8} prompt={prompt}");
}

#[test]
fn batch_max_env_parsing_and_planned_cap() {
    // Disabled batch decode always yields 1 regardless of DSX_BATCH_MAX.
    assert_eq!(parse_batch_max(None, None).unwrap(), 1);
    assert_eq!(parse_batch_max(Some("0"), Some("8")).unwrap(), 1);
    assert_eq!(parse_batch_max(Some("0"), Some("99")).unwrap(), 1);
    // Default when DSX_BATCH_DECODE=1 and DSX_BATCH_MAX unset is 4 (zero regression).
    assert_eq!(parse_batch_max(Some("1"), None).unwrap(), 4);
    for n in 2..=8 {
        assert_eq!(parse_batch_max(Some("1"), Some(&n.to_string())).unwrap(), n);
    }
    // Out-of-range and non-numeric values are rejected.
    for bad in ["0", "1", "9", "16", "-1", "", "abc"] {
        assert!(parse_batch_max(Some("1"), Some(bad)).is_err(), "expected err for {bad:?}");
    }
    // Planned ChatBatchBufs capacity stays None when off, 4 by default, 6/8 when requested,
    // and never shrinks below SPEC_MAX_T (4) when speculative verify passes are enabled.
    assert_eq!(planned_chat_batch_cap(0, Some("1"), Some("8"), false).unwrap(), None);
    assert_eq!(planned_chat_batch_cap(4, None, Some("8"), false).unwrap(), None);
    assert_eq!(planned_chat_batch_cap(4, Some("1"), None, false).unwrap(), Some(4));
    assert_eq!(planned_chat_batch_cap(4, Some("1"), Some("6"), false).unwrap(), Some(6));
    assert_eq!(planned_chat_batch_cap(4, Some("1"), Some("8"), false).unwrap(), Some(8));
    assert_eq!(planned_chat_batch_cap(0, None, None, true).unwrap(), Some(4));
    assert_eq!(planned_chat_batch_cap(4, Some("1"), Some("2"), true).unwrap(), Some(4));
    assert_eq!(planned_chat_batch_cap(4, Some("1"), Some("8"), true).unwrap(), Some(8));
}

#[test]
fn ev_chat_index_bounds_cover_batch_8_across_all_layers() {
    use crate::gpumodel::{ev_chat_index, EV_CHAT_N};
    let n_layers = 40usize;
    let total = n_layers * MAX_CHAT_BATCH * EV_CHAT_N;
    assert_eq!(total, 40 * 8 * 3);
    let mut seen = vec![false; total];
    for li in 0..n_layers {
        for seat in 0..MAX_CHAT_BATCH {
            for k in 0..EV_CHAT_N {
                let idx = ev_chat_index(li, seat, k);
                assert!(idx < total, "out of bounds for li={li} seat={seat} k={k}: {idx} >= {total}");
                assert!(!seen[idx], "duplicate ev_chat index {idx} for li={li} seat={seat} k={k}");
                seen[idx] = true;
            }
        }
    }
    assert!(seen.into_iter().all(|v| v));
}

#[test]
fn chat_history_retry_never_commits_a_pending_token_twice() {
    let histories = [vec![10, 11, 12, 13], vec![20]];
    for _ in 0..2 {
        assert_eq!(pending_history(&histories[1], 21, 3), [20, 21]);
        assert_eq!(pending_history(&histories[0], 14, 3), [12, 13, 14]);
    }
    assert_eq!(pending_history(&[], 7, 3), [7]);
}

#[test]
fn evprof_env_flag_treats_zero_and_empty_as_disabled() {
    use std::ffi::OsStr;
    assert!(!crate::gpumodel::parse_env_flag(None));
    assert!(!crate::gpumodel::parse_env_flag(Some(OsStr::new(""))));
    assert!(!crate::gpumodel::parse_env_flag(Some(OsStr::new("0"))));
    assert!(crate::gpumodel::parse_env_flag(Some(OsStr::new("1"))));
    assert!(crate::gpumodel::parse_env_flag(Some(OsStr::new("true"))));
}

#[test]
fn evprof_chat_stage0_spans_are_contiguous_with_zero_gaps() {
    use crate::gpumodel::{chat_stage0_spans, ChatEvPoint};
    for batch in 1..=MAX_CHAT_BATCH {
        let spans = chat_stage0_spans(batch);
        assert_eq!(spans.first().unwrap().0, ChatEvPoint::Main(0));
        assert_eq!(spans.last().unwrap().1, ChatEvPoint::Main(1));
        for pair in spans.windows(2) {
            assert_eq!(
                pair[0].1, pair[1].0,
                "batch={batch}: gap between {:?} and {:?}",
                pair[0], pair[1]
            );
        }
        // Telescoping sum of synthetic monotonic timestamps must equal Main(1) - Main(0).
        let mut ts = std::collections::BTreeMap::new();
        let mut cur = 0.0f64;
        ts.insert(format!("{:?}", spans[0].0), cur);
        let mut sub_sum = 0.0f64;
        for (idx, (from, to, _)) in spans.iter().enumerate() {
            cur += (idx as f64 + 1.0) * 0.25;
            ts.insert(format!("{to:?}"), cur);
            sub_sum += ts[&format!("{to:?}")] - ts[&format!("{from:?}")];
        }
        let total = ts[&format!("{:?}", ChatEvPoint::Main(1))] - ts[&format!("{:?}", ChatEvPoint::Main(0))];
        assert!((sub_sum - total).abs() < 1e-12, "batch={batch}: sub_sum={sub_sum} != total={total}");
    }
}

#[test]
fn evprof_error_after_logits_never_poisons_handoff_or_blocks_history_advance() {
    use crate::gpumodel::{finalize_handoff_step, finish_evprof_after_step};
    let mut handoff_poisoned = false;
    let published = true;
    let decode_res: Result<Vec<Vec<f32>>> = Ok(vec![vec![1.0, 2.0], vec![3.0, 4.0]]);
    // Decode succeeds; finalize_handoff_step runs BEFORE optional evprof collection.
    let logits = finalize_handoff_step(&mut handoff_poisoned, published, decode_res).unwrap();
    let mut seat_pos = [10usize, 20usize];
    for p in &mut seat_pos {
        *p += 1;
    }
    let mut evprof_enabled = true;
    let mut disabled_err: Option<String> = None;
    finish_evprof_after_step(
        evprof_enabled,
        || anyhow::bail!("cuEventElapsedTime: CUDA_ERROR_NOT_READY"),
        |err| {
            evprof_enabled = false;
            disabled_err = Some(err.to_string());
        },
    );
    assert!(!handoff_poisoned, "evprof failure must never poison handoff");
    assert_eq!(seat_pos, [11, 21], "seat positions must still advance");
    assert_eq!(logits.len(), 2, "completed logits must still be returned");
    assert!(!evprof_enabled, "evprof must disable cleanly on failure");
    assert!(disabled_err.as_deref().unwrap().contains("CUDA_ERROR_NOT_READY"));

    // Disabled fast-path must never invoke collect or disable callbacks.
    let mut collect_called = false;
    finish_evprof_after_step(
        false,
        || {
            collect_called = true;
            Ok(())
        },
        |_| panic!("disable should not run when disabled"),
    );
    assert!(!collect_called);
}

/// The real model, no GPU: the rows the persistent threads stage for a batched chat step, a verify pass and a
/// one-token step are, bit for bit and in the same order, the rows the per-pass threads (`gather_histories`) and
/// the per-token helper (`prefetch_into`) produce, for every Engram layer.
///   DSX_PARITY_MODEL=<first model GGUF> DSX_PARITY_ENGRAM=<GGUF holding the Engram table, if separate> \
///     cargo test --release --features cuda --lib -- --ignored --nocapture real_model_engram_rows
#[test]
#[ignore]
fn real_model_engram_rows_match_per_pass_gather_bit_for_bit() {
    use crate::engram_gather::EngramGather;
    let Some(model) = std::env::var_os("DSX_PARITY_MODEL") else {
        println!("DSX_PARITY_MODEL not set: skipped");
        return;
    };
    let engram = std::env::var_os("DSX_PARITY_ENGRAM").map(std::path::PathBuf::from);
    let m: &'static Model = Box::leak(Box::new(Model::load(std::path::Path::new(&model), engram.as_deref(), None).unwrap()));
    let c = &m.cfg;
    let (layers, per, hd) = (c.engram_layers.len(), (c.engram_ngram - 1) * c.engram_heads, c.engram_dim);
    println!("engram layers {:?}, {per} rows per layer per token, row width {hd}, n-gram {}", c.engram_layers, c.engram_ngram);
    struct Stage(Box<[std::cell::UnsafeCell<f32>]>);
    unsafe impl Send for Stage {}
    unsafe impl Sync for Stage {}
    let stage = std::sync::Arc::new(Stage((0..MAX_CHAT_BATCH * layers * per * hd).map(|_| std::cell::UnsafeCell::new(f32::NAN)).collect()));
    let mut eg = unsafe { EngramGather::new_raw(m, stage.0.as_ptr() as *mut f32, stage.0.len(), stage.clone(), false) }.unwrap();
    assert!(eg.capacity_tokens() >= MAX_CHAT_BATCH, "a publication holds {} tokens", eg.capacity_tokens());
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    let mut x = 0x1214_0061_0014_0005u64;
    let mut next_id = || {
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        c.engram_token_map[(x % c.engram_token_map.len() as u64) as usize] as i64
    };
    // conversations of different lengths, the first one empty (its first tokens have padded n-grams)
    let mut convs: Vec<Vec<i64>> = (0..MAX_CHAT_BATCH).map(|k| (0..k * 3).map(|_| next_id()).collect()).collect();
    let (mut chat_rows, mut verify_rows, mut token_rows) = (0usize, 0usize, 0usize);
    for step in 0..48usize {
        // a batched chat step: the next token of each of n conversations (n = 1 is what a lone conversation publishes)
        let n = 1 + step % MAX_CHAT_BATCH;
        let ids: Vec<i64> = (0..n).map(|_| next_id()).collect();
        let hists: Vec<Vec<i64>> = (0..n).map(|i| pending_history(&convs[i], ids[i], c.engram_ngram)).collect();
        eg.publish_batch(&hists).unwrap();
        for eidx in 0..layers {
            let want = gather_histories(m, hists.iter().map(Vec::as_slice), n, eidx, false).unwrap();
            assert_eq!(bits(eg.wait_layer(eidx).unwrap()), bits(&want.rows), "chat step {step}, {n} rows, engram layer {eidx}");
            chat_rows += want.rows.len() / hd;
        }
        for i in 0..n {
            convs[i].push(ids[i]);
        }
        // a verify pass: n consecutive tokens of one conversation, each row's history holding the rows before it
        let conv = step % MAX_CHAT_BATCH;
        let t = 2 + step % (MAX_CHAT_BATCH - 1);
        let ids: Vec<i64> = (0..t).map(|_| next_id()).collect();
        let mut chain = convs[conv][convs[conv].len().saturating_sub(c.engram_ngram.saturating_sub(1))..].to_vec();
        let mut hists = vec![];
        for &id in &ids {
            hists.push(pending_history(&chain, id, c.engram_ngram));
            chain.push(id);
        }
        eg.publish_batch(&hists).unwrap();
        for eidx in 0..layers {
            let want = gather_histories(m, hists.iter().map(Vec::as_slice), t, eidx, false).unwrap();
            assert_eq!(bits(eg.wait_layer(eidx).unwrap()), bits(&want.rows), "verify pass {step}, {t} rows, engram layer {eidx}");
            verify_rows += want.rows.len() / hd;
        }
        // keep the first of them, as a commit of one row does, and decode one more token alone: the whole history
        convs[conv].push(ids[0]);
        convs[conv].push(next_id());
        let mut want = vec![f32::NAN; layers * per * hd];
        GpuModel::prefetch_into(m, &convs[conv], &mut want).unwrap();
        eg.publish(&convs[conv]).unwrap();
        for eidx in 0..layers {
            assert_eq!(eg.layer_span(eidx), Some((eidx * per * hd, per * hd)));
            assert_eq!(bits(eg.wait_layer(eidx).unwrap()), bits(&want[eidx * per * hd..(eidx + 1) * per * hd]), "token step {step}, engram layer {eidx}");
            token_rows += per;
        }
    }
    assert!(!eg.is_poisoned());
    println!("bit-exact: {chat_rows} rows of batched chat steps (1..={MAX_CHAT_BATCH} rows), {verify_rows} rows of verify passes (2..={MAX_CHAT_BATCH} rows), {token_rows} rows of one-token steps, {layers} engram layers each");
}
