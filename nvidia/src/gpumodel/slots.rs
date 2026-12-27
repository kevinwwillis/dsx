//! Conversation slots: the per-conversation decode state held apart from the model, so several conversations take
//! turns on one `GpuModel`.
//!
//! A conversation's persistent state is exactly what `ParkedState` copies (audited there): `pos`, every layer's window
//! ring, compressed-cache and index-key rows, compressor carry, `n_comp`, `n_idx`, and the Engram history. Everything
//! else in the model is rewritten inside each token or each prompt chunk (work buffers, the indexer's top-k, deferred
//! experts, which finish within their token) or follows the machine (expert residency). So switching conversations
//! between tokens is a swap of those buffers' handles: no copies, the kernels unchanged.
//!
//! Every kernel takes the cache pointers from `self.layers` at launch time (no captured graphs or pointer tables), so a
//! swap between tokens or chunks takes effect on the next launch. A swap happens only after the previous token or chunk
//! synchronized (`step` downloads its logits; every prefill chunk ends with a sync or a download).

use super::*;

struct SlotLayer {
    window: Buf,
    comp_cache: Option<SeatBuf>,
    idx_cache: Option<SeatBuf>,
    comp_state: Option<(Buf, Buf)>,
    n_comp: usize,
    n_idx: usize,
}

/// One conversation's decode state while it is not the model's live state.
pub struct SeqSlot {
    layers: Vec<SlotLayer>,
    pos: usize,
    engram_hist: Vec<i64>,
}

impl SeqSlot {
    pub fn pos(&self) -> usize {
        self.pos
    }

    pub(super) fn window_ptr(&self, li: usize) -> u64 {
        self.layers[li].window.ptr
    }

    /// Device bytes behind this slot's context-sized caches.
    pub fn rows_bytes(&self) -> usize {
        self.layers.iter().flat_map(|l| [&l.comp_cache, &l.idx_cache]).flatten().map(|c| c.mapped()).sum()
    }

    /// Device bytes held by this slot (of a growing cache, what is mapped).
    pub fn bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| {
                l.window.bytes
                    + l.comp_cache.as_ref().map_or(0, |b| b.mapped())
                    + l.idx_cache.as_ref().map_or(0, |b| b.mapped())
                    + l.comp_state.as_ref().map_or(0, |(k, s)| k.bytes + s.bytes)
            })
            .sum()
    }
}

impl GpuModel<'_> {
    /// An empty slot with the same buffers as the model's own state (zeroed, like a fresh model; growing caches with
    /// nothing mapped).
    pub fn alloc_slot(&self) -> Result<SeqSlot> {
        let _l = crate::memledger::label("conversation slot (take turns)");
        let mut layers = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            layers.push(SlotLayer {
                window: self.g.alloc_zeroed(l.window.bytes)?,
                comp_cache: l.comp_cache.as_ref().map(|b| b.another(&self.g)).transpose()?,
                idx_cache: l.idx_cache.as_ref().map(|b| b.another(&self.g)).transpose()?,
                comp_state: match &l.comp_state {
                    Some((k, s)) => Some((self.g.alloc_zeroed(k.bytes)?, self.g.alloc_zeroed(s.bytes)?)),
                    None => None,
                },
                n_comp: 0,
                n_idx: 0,
            });
        }
        self.g.sync()?;
        Ok(SeqSlot { layers, pos: 0, engram_hist: vec![] })
    }

    /// Exchange the model's live conversation state with `s`: afterwards the model runs `s`'s conversation and `s`
    /// holds the one that was live. Handles only, no copies.
    pub fn swap_slot(&mut self, s: &mut SeqSlot) {
        assert_eq!(s.layers.len(), self.layers.len(), "slot from another model");
        for (l, sl) in self.layers.iter_mut().zip(s.layers.iter_mut()) {
            std::mem::swap(&mut l.window, &mut sl.window);
            std::mem::swap(&mut l.comp_cache, &mut sl.comp_cache);
            std::mem::swap(&mut l.idx_cache, &mut sl.idx_cache);
            std::mem::swap(&mut l.comp_state, &mut sl.comp_state);
            std::mem::swap(&mut l.n_comp, &mut sl.n_comp);
            std::mem::swap(&mut l.n_idx, &mut sl.n_idx);
        }
        std::mem::swap(&mut self.pos, &mut s.pos);
        std::mem::swap(&mut self.engram_hist, &mut s.engram_hist);
        // the indexer's top-k belongs to the token that computed it
        self.topk_k = 0;
        self.state_replaced();
    }

    /// A rewind-point buffer (window rings + compressor carry), filled later by `snapshot_to`.
    pub fn alloc_snapshot(&self) -> Result<Snapshot> {
        let _l = crate::memledger::label("conversation rewind points (take turns)");
        let rings = self.g.alloc(self.ring_bytes() * self.layers.len())?;
        let states = self.g.alloc(self.state_bytes().max(1))?;
        Ok(Snapshot { pos: 0, rings, states, counters: vec![], engram_len: 0 })
    }

    /// Record the live state's rewind point into `s` (its buffers reused).
    pub fn snapshot_to(&self, s: &mut Snapshot) -> Result<()> {
        self.snapshot_into(s)
    }

    /// Copy rewind point `s` (a GPU snapshot) into the host arena as a host rewind point (same layout).
    pub fn snapshot_to_host(&self, s: &Snapshot, arena: &mut crate::hostcache::HostCacheArena) -> Result<super::HostRewindState> {
        let geo = self.state_geometry();
        let ring_total = geo.ring_bytes * geo.layers();
        let state_total = geo.state_total();
        let rings = arena.allocate(ring_total).map_err(|e| anyhow::anyhow!("{e}"))?;
        let states = if state_total > 0 {
            match arena.allocate(state_total) {
                Ok(e) => Some(e),
                Err(e) => {
                    arena.free(rings);
                    return Err(anyhow::anyhow!("{e}"));
                }
            }
        } else {
            None
        };
        let r = (|| -> Result<()> {
            self.g.dtoh_ptr(arena.extent_ptr(rings), s.rings.ptr, ring_total)?;
            if let Some(e) = states {
                self.g.dtoh_ptr(arena.extent_ptr(e), s.states.ptr, state_total)?;
            }
            self.g.sync()
        })();
        if let Err(e) = r {
            arena.free(rings);
            if let Some(e) = states {
                arena.free(e);
            }
            return Err(e);
        }
        Ok(super::HostRewindState::from_parts(s.pos, s.counters.clone(), s.engram_len, rings, states))
    }

    /// Make the live state the prefix of another conversation: `s` is a rewind point of the conversation now held in
    /// `donor` (taken while that conversation was live, and still valid: the donor has not rewritten the rows below
    /// `s`'s counters since). Copies the rings and carry from `s` and the used compressed / index rows and the Engram
    /// history from the donor.
    pub fn adopt_prefix(&mut self, donor: &SeqSlot, s: &Snapshot) -> Result<()> {
        anyhow::ensure!(donor.layers.len() == self.layers.len() && s.counters.len() == self.layers.len(), "rewind point from another model");
        anyhow::ensure!(s.engram_len <= donor.engram_hist.len(), "rewind point newer than its donor");
        // another conversation's prefix replaces the live state (possibly at the same position)
        self.state_replaced();
        self.map_seat(s.pos)?;
        let geo = self.state_geometry();
        let rb = geo.ring_bytes;
        let offs = self.state_offsets();
        for (i, l) in self.layers.iter_mut().enumerate() {
            let d = &donor.layers[i];
            self.g.dtod(l.window.ptr, s.rings.ptr + (i * rb) as u64, rb)?;
            if let Some((k, st)) = &l.comp_state {
                let per = geo.state_bytes[i] / 2;
                self.g.dtod(k.ptr, s.states.ptr + offs[i] as u64, per)?;
                self.g.dtod(st.ptr, s.states.ptr + (offs[i] + per) as u64, per)?;
            }
            let (nc, ni) = s.counters[i];
            anyhow::ensure!(nc <= d.n_comp && ni <= d.n_idx, "rewind point rows past the donor's");
            if let (Some(dst), Some(src)) = (&l.comp_cache, &d.comp_cache) {
                if nc > 0 {
                    anyhow::ensure!(nc * geo.comp_row_bytes[i] <= src.mapped().min(dst.mapped()), "prefix rows past the mapped compressed cache");
                    self.g.dtod(dst.ptr, src.ptr, nc * geo.comp_row_bytes[i])?;
                }
            }
            if let (Some(dst), Some(src)) = (&l.idx_cache, &d.idx_cache) {
                if ni > 0 {
                    anyhow::ensure!(ni * geo.idx_row_bytes[i] <= src.mapped().min(dst.mapped()), "prefix rows past the mapped index cache");
                    self.g.dtod(dst.ptr, src.ptr, ni * geo.idx_row_bytes[i])?;
                }
            }
            (l.n_comp, l.n_idx) = (nc, ni);
        }
        self.engram_hist.clear();
        self.engram_hist.extend_from_slice(&donor.engram_hist[..s.engram_len]);
        self.pos = s.pos;
        self.topk_k = 0;
        self.g.sync()
    }

    /// Tokens of prompt history after which the decoder layers' window rings are complete again when a prefill
    /// resumes from a rewind point taken between prompt chunks (non-final chunks skip the decoder layers, so their
    /// rings are stale there; the final chunk recomputes the last `cone` positions).
    pub fn decoder_cone(&self) -> usize {
        // the loop adapter's visits lengthen it (`cone`); --loop is refused with conversation slots
        self.cone()
    }

    /// Rewind point buffers and conversation slots reserved at load (`with_placement_turns`), taken by the runner.
    pub fn take_turn_reserve(&mut self) -> (Vec<SeqSlot>, Vec<Snapshot>) {
        (std::mem::take(&mut self.turn_slots), std::mem::take(&mut self.turn_snaps))
    }
}

/// Growing seats (`--turn-grow`): memory of the live state's context-sized caches, and the checks that
/// keep every kernel inside it. Without the option the caches are whole: nothing maps, and the checks never fail.
impl GpuModel<'_> {
    fn seat_caches(&self) -> impl Iterator<Item = &SeatBuf> {
        self.layers.iter().flat_map(|l| [&l.comp_cache, &l.idx_cache]).flatten()
    }

    /// The live state's growing caches: geometry and bytes mapped (empty without `--turn-grow`).
    fn growing(&self) -> Vec<(crate::seats::CacheGeo, usize)> {
        self.seat_caches().filter_map(|c| c.growing()).collect()
    }

    /// Do the live state's caches have memory for the rows of the first `tokens` positions?
    pub fn seat_covers(&self, tokens: usize) -> bool {
        self.grow.is_none() || crate::seats::covers(&self.growing(), tokens)
    }

    /// Bytes `map_seat(tokens)` would take from the GPU.
    pub fn seat_need(&self, tokens: usize) -> usize {
        crate::seats::seat_need(&self.growing(), tokens)
    }

    /// Bytes of the caches of an empty seat grown to `tokens` positions.
    pub fn seat_bytes_at(&self, tokens: usize) -> usize {
        let empty: Vec<_> = self.growing().into_iter().map(|(g, _)| (g, 0)).collect();
        crate::seats::seat_need(&empty, tokens)
    }

    /// Bytes a seat takes besides its growing caches: window rings, compressor carry and `snapshots` rewind points. The
    /// driver hands out large buffers in 2 MiB units and packs small ones together.
    pub fn seat_fixed_bytes(&self, snapshots: usize) -> usize {
        let unit = 2 << 20;
        let small: usize = self.layers.iter().map(|l| l.window.bytes + l.comp_state.as_ref().map_or(0, |(k, s)| k.bytes + s.bytes)).sum::<usize>() + snapshots * self.state_bytes().max(1);
        small.next_multiple_of(unit) + snapshots * (self.ring_bytes() * self.layers.len()).next_multiple_of(unit)
    }

    /// Device bytes behind the live state's context-sized caches now.
    pub fn rows_bytes(&self) -> usize {
        self.seat_caches().map(|c| c.mapped()).sum()
    }

    /// Between tokens, before memory is unmapped: expert replacements in flight land, and every stream of the main GPU
    /// finishes what is queued on it.
    pub fn settle(&mut self) -> Result<()> {
        super::check_handoff_poison(self.is_handoff_poisoned())?;
        self.adapt_flush()?;
        if self.tp.is_some() {
            let r = self.aux[0].g.ctx_sync();
            self.g.bind();
            r?;
        }
        self.g.ctx_sync()
    }

    /// Do the GPUs still work after an error? A CUDA error that breaks a context (illegal access, failed launch, lost
    /// device) comes back from every later call, this wait included; any other one (no memory, a refused mapping) does not.
    /// If the handoff is already poisoned, returns `Err` immediately without calling GPU sync.
    pub fn context_ok(&self) -> Result<()> {
        super::guard_context_ok(self.is_handoff_poisoned(), || {
            let r = self.g.ctx_sync().and_then(|_| self.aux.iter().try_for_each(|a| a.g.ctx_sync()));
            self.g.bind();
            r
        })
    }

    /// Put memory behind the live state's rows of the first `tokens` positions (whole growth steps). Between tokens
    /// and prompt chunks. On an error the rows mapped so far stay; calling again goes on from there. Returns the bytes
    /// added.
    pub fn map_seat(&mut self, tokens: usize) -> Result<usize> {
        super::check_handoff_poison(self.is_handoff_poisoned())?;
        if self.seat_covers(tokens) {
            return Ok(0);
        }
        anyhow::ensure!(tokens <= self.max_ctx, "{tokens} positions are past the context ({})", self.max_ctx);
        let _l = crate::memledger::label("conversation caches, rows mapped so far (growing seat)");
        let mut n = 0;
        for l in self.layers.iter_mut() {
            for c in [&mut l.comp_cache, &mut l.idx_cache].into_iter().flatten() {
                n += c.grow(&self.g, tokens)?;
            }
        }
        anyhow::ensure!(self.seat_covers(tokens), "a seat grown to {tokens} positions does not cover them");
        Ok(n)
    }

    /// Give back the memory of the live state's rows past the first `tokens` positions (never below its own position),
    /// whole growth steps only. Waits for the GPU first. Between tokens only, with no rewind point past `tokens` left.
    /// Returns the bytes freed.
    pub fn trim_seat(&mut self, tokens: usize) -> Result<usize> {
        super::check_handoff_poison(self.is_handoff_poisoned())?;
        let keep = tokens.max(self.pos);
        if self.growing().iter().all(|(g, mapped)| *mapped <= g.target(keep)) {
            return Ok(0);
        }
        self.settle()?;
        let mut n = 0;
        for l in self.layers.iter_mut() {
            for c in [&mut l.comp_cache, &mut l.idx_cache].into_iter().flatten() {
                n += c.shrink(keep)?;
            }
        }
        self.g.bind();
        Ok(n)
    }

    /// Main-GPU expert store in pieces: (largest expert, bytes the budget set aside for padding, bytes of the store's
    /// pieces no expert fills), bytes, as loaded.
    pub fn store_padding(&self) -> (usize, usize, usize) {
        let idle = self.exp0.as_ref().map_or(0, |s| {
            let (chunk, n, _) = s.chunk_info();
            (chunk * n).saturating_sub(s.bytes)
        });
        (self.store_pad.0, self.store_pad.1, idle)
    }

    /// Free memory on the main GPU, bytes.
    pub fn free_bytes(&self) -> Result<usize> {
        Ok(self.g.mem_info()?.0)
    }

    /// Bytes of every buffer dsx holds on the main GPU by its own ledger (0 without DSX_MEMLEDGER).
    pub fn ledger_bytes(&self) -> usize {
        crate::memledger::total(crate::memledger::Dev::Gpu(self.g.ordinal))
    }

    /// A row check failed: the bookkeeping is wrong (never: memory ran out).
    fn row_failed(&self, msg: String, write: bool) -> Result<()> {
        match crate::seats::fault(write, self.grow.is_some(), cfg!(debug_assertions)) {
            crate::seats::Fault::Panic => panic!("conversation cache: {msg}"),
            crate::seats::Fault::Refuse => {
                tracing::error!(event = "turns", action = "row-check-failed", "conversation cache: {msg}; pass refused");
                bail!("conversation cache: {msg}")
            }
            crate::seats::Fault::Log => {
                if !self.warned_rows.replace(true) {
                    tracing::warn!(event = "turns", action = "row-check-failed", "conversation cache: {msg} (logged once; whole caches hold zeros or older rows there)");
                }
                Ok(())
            }
        }
    }

    /// Before a pass: every row it writes (positions below `tokens`), and every row written before, has memory. Nothing
    /// was launched or counted yet, so a refusal leaves the conversation as it was.
    pub(super) fn check_seat(&self, tokens: usize) -> Result<()> {
        if self.seat_covers(tokens) {
            return Ok(());
        }
        let have: Vec<usize> = self.growing().iter().map(|(g, m)| m / g.row_bytes * g.ratio).collect();
        self.row_failed(format!("rows of {tokens} positions needed, memory for {:?} positions per cache", have), true)
    }

    /// At a write site: rows below `upto` (of `row` bytes) of `cache` have memory.
    pub(super) fn check_writable(&self, what: &str, li: usize, cache: &SeatBuf, upto: usize, row: usize) -> Result<()> {
        match crate::seats::row_fault(what, li, upto, cache.mapped() / row) {
            None => Ok(()),
            Some(e) => self.row_failed(e, true),
        }
    }

    /// At a read site: rows below `upto` were written (`written`: the rows of the cache the kernel reads, which may
    /// belong to an earlier layer).
    pub(super) fn check_readable(&self, what: &str, li: usize, upto: usize, written: usize) -> Result<()> {
        match crate::seats::row_fault(what, li, upto, written) {
            None => Ok(()),
            Some(e) => self.row_failed(e, false),
        }
    }
}

const STATE_MAGIC: &[u8; 8] = b"DSXSTAT1";

impl GpuModel<'_> {
    /// The live state as one self-describing byte image (used rows only): a prefix state written to disk
    ///. `tokens` are the key tokens behind the state (checked on load), `ctx` the model/numerics
    /// fingerprint. Synchronizes the engine stream.
    pub fn export_state(&self, tokens: &[u32], ctx: &str) -> Result<Vec<u8>> {
        Ok(self.export_state_until(tokens, ctx, &|| false)?.expect("nothing stops it"))
    }

    /// `export_state`, given up (None) when `stop` says so: asked before each cache of each layer is copied.
    pub fn export_state_until(&self, tokens: &[u32], ctx: &str, stop: &dyn Fn() -> bool) -> Result<Option<Vec<u8>>> {
        super::check_handoff_poison(self.is_handoff_poisoned())?;
        anyhow::ensure!(tokens.len() == self.pos, "state at {} but {} tokens", self.pos, tokens.len());
        self.check_seat(self.pos)?;
        let geo = self.state_geometry();
        let offs = self.state_offsets();
        let mut out = Vec::with_capacity(self.parked_state_bytes() + tokens.len() * 4 + 4096);
        out.extend_from_slice(STATE_MAGIC);
        let put = |o: &mut Vec<u8>, v: u64| o.extend_from_slice(&v.to_le_bytes());
        put(&mut out, ctx.len() as u64);
        out.extend_from_slice(ctx.as_bytes());
        put(&mut out, self.layers.len() as u64);
        put(&mut out, self.pos as u64);
        put(&mut out, self.engram_hist.len() as u64);
        put(&mut out, geo.ring_bytes as u64);
        for (i, l) in self.layers.iter().enumerate() {
            put(&mut out, l.n_comp as u64);
            put(&mut out, l.n_idx as u64);
            put(&mut out, geo.state_bytes[i] as u64);
            put(&mut out, geo.comp_row_bytes[i] as u64);
            put(&mut out, geo.idx_row_bytes[i] as u64);
        }
        for t in tokens {
            out.extend_from_slice(&t.to_le_bytes());
        }
        for e in &self.engram_hist {
            out.extend_from_slice(&e.to_le_bytes());
        }
        // device segments: ring, carry (kv, score), compressed rows, index rows, per layer
        let mut segs: Vec<(u64, usize)> = vec![];
        for (i, l) in self.layers.iter().enumerate() {
            segs.push((l.window.ptr, geo.ring_bytes));
            if let Some((k, s)) = &l.comp_state {
                let per = geo.state_bytes[i] / 2;
                segs.push((k.ptr, per));
                segs.push((s.ptr, per));
            }
            if let Some(c) = &l.comp_cache {
                segs.push((c.ptr, l.n_comp * geo.comp_row_bytes[i]));
            }
            if let Some(c) = &l.idx_cache {
                segs.push((c.ptr, l.n_idx * geo.idx_row_bytes[i]));
            }
        }
        let _ = offs;
        // (all of it reserved first: the buffer must not move while copies into it are under way)
        out.reserve_exact(segs.iter().map(|s| s.1).sum());
        let mut r = Ok(true);
        for (p, n) in segs {
            if stop() {
                r = Ok(false);
                break;
            }
            let at = out.len();
            out.resize(at + n, 0);
            if n > 0 {
                r = self.g.dtoh_ptr(unsafe { out.as_mut_ptr().add(at) }, p, n).map(|_| true);
                if r.is_err() {
                    break;
                }
            }
        }
        // whatever happened, no copy may still write into the buffer when it goes
        self.g.sync()?;
        Ok(r?.then_some(out))
    }

    /// The key tokens of a state image (header checked against `ctx`), without touching the device.
    pub fn state_tokens(img: &[u8], ctx: &str) -> Result<Vec<u32>> {
        let mut r = 0usize;
        let mut cut = |n: usize| -> Result<std::ops::Range<usize>> {
            anyhow::ensure!(r.checked_add(n).is_some_and(|e| e <= img.len()), "prefix state file is truncated or damaged");
            r += n;
            Ok(r - n..r)
        };
        let u = |b: &[u8]| u64::from_le_bytes(b.try_into().unwrap()) as usize;
        anyhow::ensure!(&img[cut(8)?] == STATE_MAGIC, "not a dsx prefix state");
        let n = u(&img[cut(8)?]);
        anyhow::ensure!(&img[cut(n)?] == ctx.as_bytes(), "prefix state from another model, build or numerics");
        let layers = u(&img[cut(8)?]);
        let pos = u(&img[cut(8)?]);
        let _elen = u(&img[cut(8)?]);
        let _ring = u(&img[cut(8)?]);
        cut(layers.checked_mul(40).ok_or_else(|| anyhow::anyhow!("damaged header"))?)?;
        let t = cut(pos.checked_mul(4).ok_or_else(|| anyhow::anyhow!("damaged header"))?)?;
        Ok(img[t].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    /// Make the live state the one in `img` (written by `export_state` for this model and `ctx`). Returns the key
    /// tokens behind it. The caller checks them against the prompt.
    pub fn import_state(&mut self, img: &[u8], ctx: &str) -> Result<Vec<u32>> {
        super::check_handoff_poison(self.is_handoff_poisoned())?;
        // the image replaces the live state (possibly at the same position)
        self.state_replaced();
        let mut r = 0usize;
        fn cut<'a>(img: &'a [u8], r: &mut usize, n: usize) -> Result<&'a [u8]> {
            anyhow::ensure!(r.checked_add(n).is_some_and(|e| e <= img.len()), "prefix state file is truncated or damaged");
            let s = &img[*r..*r + n];
            *r += n;
            Ok(s)
        }
        macro_rules! take {
            ($n:expr) => {
                cut(img, &mut r, $n)
            };
        }
        anyhow::ensure!(take!(8)? == STATE_MAGIC, "not a dsx prefix state");
        let u = |b: &[u8]| u64::from_le_bytes(b.try_into().unwrap()) as usize;
        let n = u(take!(8)?);
        anyhow::ensure!(take!(n)? == ctx.as_bytes(), "prefix state from another model or numerics");
        let geo = self.state_geometry();
        anyhow::ensure!(u(take!(8)?) == self.layers.len(), "prefix state layer count differs");
        let pos = u(take!(8)?);
        let elen = u(take!(8)?);
        anyhow::ensure!(u(take!(8)?) == geo.ring_bytes, "prefix state window differs");
        let mut counts = vec![];
        for i in 0..self.layers.len() {
            let (nc, ni) = (u(take!(8)?), u(take!(8)?));
            anyhow::ensure!(u(take!(8)?) == geo.state_bytes[i] && u(take!(8)?) == geo.comp_row_bytes[i] && u(take!(8)?) == geo.idx_row_bytes[i], "prefix state layout differs");
            counts.push((nc, ni));
        }
        anyhow::ensure!(pos < self.max_ctx(), "prefix state longer than the context");
        let tokens: Vec<u32> = take!(pos.checked_mul(4).ok_or_else(|| anyhow::anyhow!("damaged header"))?)?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let engram: Vec<i64> = take!(elen.checked_mul(8).ok_or_else(|| anyhow::anyhow!("damaged header"))?)?.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect();
        // (`bytes`: the context the caches are for; the image knows rows only, so it loads whatever a seat has mapped)
        let mut segs: Vec<(u64, usize, usize)> = vec![];
        for (i, l) in self.layers.iter().enumerate() {
            let (nc, ni) = counts[i];
            anyhow::ensure!(nc.max(ni) <= pos, "prefix state has more rows than tokens");
            segs.push((l.window.ptr, geo.ring_bytes, l.window.bytes));
            if let Some((k, s)) = &l.comp_state {
                let per = geo.state_bytes[i] / 2;
                segs.push((k.ptr, per, k.bytes));
                segs.push((s.ptr, per, s.bytes));
            }
            if let Some(c) = &l.comp_cache {
                segs.push((c.ptr, nc.checked_mul(geo.comp_row_bytes[i]).ok_or_else(|| anyhow::anyhow!("damaged header"))?, c.bytes));
            } else {
                anyhow::ensure!(nc == 0, "prefix state has compressed rows for a layer without a cache");
            }
            if let Some(c) = &l.idx_cache {
                segs.push((c.ptr, ni.checked_mul(geo.idx_row_bytes[i]).ok_or_else(|| anyhow::anyhow!("damaged header"))?, c.bytes));
            } else {
                anyhow::ensure!(ni == 0, "prefix state has index rows for a layer without a cache");
            }
        }
        let mut data = vec![];
        for &(p, len, cap) in &segs {
            anyhow::ensure!(len <= cap, "prefix state rows exceed the cache");
            data.push((p, take!(len)?));
        }
        anyhow::ensure!(r == img.len(), "prefix state file has trailing bytes");
        // the image is sound: memory for its rows (a growing seat; the runner made room), then the copies
        // (a refusal here is never the image's fault: `no_memory`)
        self.map_seat(pos).map_err(crate::gpu::for_no_memory)?;
        for (i, l) in self.layers.iter().enumerate() {
            for (c, n) in [(&l.comp_cache, counts[i].0 * geo.comp_row_bytes[i]), (&l.idx_cache, counts[i].1 * geo.idx_row_bytes[i])] {
                if c.as_ref().is_some_and(|c| n > c.mapped()) {
                    return Err(crate::gpu::for_no_memory(anyhow::anyhow!("prefix state rows past the mapped cache")));
                }
            }
        }
        for (p, b) in data {
            if !b.is_empty() {
                self.g.htod_ptr(p, b.as_ptr(), b.len())?;
            }
        }
        self.g.sync()?;
        for (l, (nc, ni)) in self.layers.iter_mut().zip(counts) {
            l.n_comp = nc;
            l.n_idx = ni;
        }
        self.engram_hist.clear();
        self.engram_hist.extend_from_slice(&engram);
        self.pos = pos;
        self.topk_k = 0;
        Ok(tokens)
    }
}

fn rewind_magic() -> &'static [u8; 8] {
    if crate::fp4_cache::layout().packed() { b"DSXRWND3" } else { b"DSXRWND1" }
}

fn rewind_header(pos: usize, engram_len: usize, counters: &[(usize, usize)], rb: usize, st: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(rb + st + 64 + counters.len() * 16);
    out.extend_from_slice(rewind_magic());
    for v in [pos, engram_len, counters.len(), rb, st] {
        out.extend_from_slice(&(v as u64).to_le_bytes());
    }
    for &(c, i) in counters {
        out.extend_from_slice(&(c as u64).to_le_bytes());
        out.extend_from_slice(&(i as u64).to_le_bytes());
    }
    out
}

struct Rewind {
    pos: usize,
    elen: usize,
    counters: Vec<(usize, usize)>,
    head: usize,
}

fn parse_rewind(b: &[u8], layers: usize, rb: usize, st: usize, history: usize, loaded: usize) -> Result<Rewind> {
    anyhow::ensure!(b.len() >= 48 && &b[..8] == rewind_magic(), "not a dsx rewind point");
    let u = |i: usize| u64::from_le_bytes(b[8 + i * 8..16 + i * 8].try_into().unwrap()) as usize;
    let (pos, elen, n) = (u(0), u(1), u(2));
    anyhow::ensure!(n == layers && u(3) == rb && u(4) == st, "rewind point from another model");
    let head = 48 + n * 16;
    anyhow::ensure!(b.len() == head + rb + st, "rewind point file has the wrong size");
    anyhow::ensure!(elen <= history && pos <= loaded, "rewind point is past the loaded state");
    let at = |i: usize| u64::from_le_bytes(b[48 + i * 8..56 + i * 8].try_into().unwrap()) as usize;
    let counters: Vec<(usize, usize)> = (0..n).map(|i| (at(2 * i), at(2 * i + 1))).collect();
    Ok(Rewind { pos, elen, counters, head })
}

#[test]
fn rewind_snapshot_at_125k() {
    let rows = [(125_114, 125_114), (62_557, 62_557), (0, 0)];
    let mut b = rewind_header(125_114, 125_114, &rows, 48, 32);
    b.extend(0..80);
    let r = parse_rewind(&b, 3, 48, 32, 130_000, 130_000).unwrap();
    assert_eq!((r.pos, r.elen), (125_114, 125_114));
    assert_eq!(r.counters, rows);
    assert_eq!(&b[r.head..], &(0..80).collect::<Vec<_>>());
    assert!(parse_rewind(&b, 3, 48, 32, 130_000, 125_113).is_err());
    b[7] ^= 2;
    assert!(parse_rewind(&b, 3, 48, 32, 130_000, 130_000).is_err());
}

impl GpuModel<'_> {
    /// Rewind point `s` as bytes (window rings, compressor carry, row counters, Engram length, position): with the
    /// whole state of its conversation loaded, `import_rewind` returns the live state to this point.
    pub fn export_rewind(&self, s: &Snapshot) -> Result<Vec<u8>> {
        super::check_handoff_poison(self.is_handoff_poisoned())?;
        let geo = self.state_geometry();
        let (rb, st) = (geo.ring_bytes * geo.layers(), geo.state_total());
        let mut out = rewind_header(s.pos, s.engram_len, &s.counters, rb, st);
        let at = out.len();
        out.resize(at + rb + st, 0);
        self.g.dtoh_ptr(unsafe { out.as_mut_ptr().add(at) }, s.rings.ptr, rb)?;
        if st > 0 {
            self.g.dtoh_ptr(unsafe { out.as_mut_ptr().add(at + rb) }, s.states.ptr, st)?;
        }
        self.g.sync()?;
        Ok(out)
    }

    /// Load a rewind point written by `export_rewind` into the GPU buffers of `s` (the live state stays): with its
    /// conversation's whole state back in a slot, it is a rewind point of that slot again.
    pub fn load_rewind(&self, b: &[u8], s: &mut Snapshot) -> Result<()> {
        super::check_handoff_poison(self.is_handoff_poisoned())?;
        let geo = self.state_geometry();
        let (rb, st) = (geo.ring_bytes * geo.layers(), geo.state_total());
        let Rewind { pos, elen, counters, head } = parse_rewind(b, self.layers.len(), rb, st, self.engram_hist.len(), self.pos)?;
        anyhow::ensure!(rb <= s.rings.bytes && st <= s.states.bytes, "rewind point exceeds snapshot buffers");
        anyhow::ensure!(self.layers.iter().zip(&counters).all(|(l, c)| c.0 <= l.n_comp && c.1 <= l.n_idx), "rewind point rows past the loaded state");
        self.g.htod_ptr(s.rings.ptr, b[head..].as_ptr(), rb)?;
        if st > 0 {
            self.g.htod_ptr(s.states.ptr, b[head + rb..].as_ptr(), st)?;
        }
        self.g.sync()?;
        (s.pos, s.engram_len, s.counters) = (pos, elen, counters);
        Ok(())
    }

    /// Return the live state to a rewind point written by `export_rewind` (its conversation's whole state must be
    /// loaded: compressed and index rows below the counters are append-only and stay).
    pub fn import_rewind(&mut self, b: &[u8]) -> Result<()> {
        super::check_handoff_poison(self.is_handoff_poisoned())?;
        // the live state goes back to the rewind point (possibly the position it already stands at)
        self.state_replaced();
        let geo = self.state_geometry();
        let (rb, st) = (geo.ring_bytes * geo.layers(), geo.state_total());
        let Rewind { pos, elen, counters, head } = parse_rewind(b, self.layers.len(), rb, st, self.engram_hist.len(), self.pos)?;
        let offs = self.state_offsets();
        let (rings, states) = (&b[head..head + rb], &b[head + rb..]);
        for (i, l) in self.layers.iter().enumerate() {
            anyhow::ensure!(counters[i].0 <= l.n_comp && counters[i].1 <= l.n_idx, "rewind point rows past the loaded state");
            self.g.htod_ptr(l.window.ptr, rings[i * geo.ring_bytes..].as_ptr(), geo.ring_bytes)?;
            if let Some((k, s)) = &l.comp_state {
                let per = geo.state_bytes[i] / 2;
                self.g.htod_ptr(k.ptr, states[offs[i]..].as_ptr(), per)?;
                self.g.htod_ptr(s.ptr, states[offs[i] + per..].as_ptr(), per)?;
            }
        }
        self.g.sync()?;
        for (l, c) in self.layers.iter_mut().zip(counters) {
            (l.n_comp, l.n_idx) = c;
        }
        self.engram_hist.truncate(elen);
        self.pos = pos;
        self.topk_k = 0;
        Ok(())
    }
}
