//! Routed experts resident in a GPU's memory (the main GPU's spare VRAM, or an aux GPU as a pure expert store), computed there
//! for one token: out = sum_e w_e * down(silu(min(gate x, L)) * clamp(up x, -L, L)).
//! By default the weights are repacked at upload (same bytes) for the fast kernels (expert_fast.cuh: int8 tensor-core
//! mma, int8 activations, up to 8 tokens per weight read); DSX_OLD_MOE=1 keeps the GGUF blocks and moe_gu / moe_down.

use crate::gguf::GType;
use crate::gpu::{Arg, Buf, Event, Gpu, Kernel, VmBuf};
use crate::model::Model;
use anyhow::{Result, bail};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Slot {
    pub(crate) gate: u64,
    pub(crate) up: u64,
    pub(crate) down: u64,
    pub(crate) gu: GType,
    pub(crate) dn: GType,
}

/// One expert's GGUF matrices: gate/up [inter][dim] in type `gu`, down [dim][inter] in `dn`.
pub struct RawExpert<'a> {
    pub gate: &'a [u8],
    pub up: &'a [u8],
    pub down: &'a [u8],
    pub gu: GType,
    pub dn: GType,
}

#[derive(Clone, Copy)]
pub struct ExpCfg {
    pub n_layers: usize,
    pub n_experts: usize,
    pub inter: usize,
    pub dim: usize,
    pub lim: f32,
    /// bit l: layer l's experts are stored in the Hadamard-rotated input basis (quant_act rotates x and h)
    pub rot: u64,
}

/// most tokens (T) and picks per token (K) of one run_device_fast call
pub const MAXT: usize = 8;
pub const MAXK: usize = 8;
/// warps per block of the fast kernels (KS in expert_fast.cuh): they split a 16-row tile's x-blocks
/// 16-row tiles per block of the fast kernels (ROWT in expert_fast.cuh; build with DSX_ROWT=n)
pub const ROWT: u32 = match option_env!("DSX_ROWT") {
    Some(s) => (s.as_bytes()[0] - b'0') as u32,
    None => 1,
};
pub const KS: u32 = match option_env!("DSX_KS") {
    Some(s) => (s.as_bytes()[0] - b'0') as u32,
    None => 2,
};

/// scratch of the fast path: x and h quantized (quant_act layout), h in f32, the call's plan, and moe_down_fast's
/// per-entry partial sums and row-tile counters
struct Fast {
    xq: Buf,
    xd: Buf,
    xs: Buf,
    aux_in: Buf,
    h: Buf,
    hq: Buf,
    hd: Buf,
    hs: Buf,
    plan: Buf,
    part: Buf,
    cnt: Buf,
}

// A specialized launch must be valid for every possible resident pick.
// Intersect on insertion, including adaptive swaps and chunk refills. A
// formerly mixed layer may conservatively stay generic after eviction.
#[derive(Clone, Copy, Default)]
struct RoutedTypes {
    seen: bool,
    gu_iq1: bool,
    down_iq1: bool,
    down_iq2: bool,
}

impl RoutedTypes {
    fn include(&mut self, gu: GType, dn: GType) {
        self.gu_iq1 = (!self.seen || self.gu_iq1) && gu == GType::Iq1S;
        self.down_iq1 = (!self.seen || self.down_iq1) && dn == GType::Iq1S;
        self.down_iq2 = (!self.seen || self.down_iq2) && dn == GType::Iq2Xxs;
        self.seen = true;
    }
}

pub struct GpuExperts {
    routed: Vec<RoutedTypes>,
    dp4a: bool,
    /// the store: one reserved range, backed in chunks that can be given back (`release_chunk` / `fill_chunk`)
    buf: VmBuf,
    /// device residency table [layers][E] of ExpSlot (offsets into `buf`, ~0 = not here), for moe_gu / moe_down
    tab: Buf,
    pub sel: Buf,
    pub wts: Buf,
    h: Buf,
    n_experts: usize,
    slots: HashMap<(usize, usize), Slot>,
    /// device buffers for one token: x in, out (sum), and scratch
    pub x: Buf,
    pub out: Buf,
    tmp_g: Buf,
    tmp_u: Buf,
    tmp_h: Buf,
    tmp_o: Buf,
    k: HashMap<&'static str, Kernel>,
    inter: usize,
    dim: usize,
    lim: f32,
    rot: u64,
    pub bytes: usize,
    /// dynamic shared memory of the fast kernels: the largest codebook table among the store's types
    smem: u32,
    /// weights repacked for the fast kernels (expert_fast.cuh); None = raw GGUF blocks (DSX_OLD_MOE=1)
    fast: Option<Fast>,
    /// adaptive residency (enable_swaps): in-flight replacements
    swap: Option<Swapper>,
    /// per layer: (gate / up, down) bits x 2 when the layer's experts are T16
    t16: Vec<Option<(usize, usize)>>,
    t16b: Option<T16Bufs>,
    /// k-splits of this store's T16 decode GEMVs (gate/up, down), see `t16_split`
    t16_split: (usize, usize),
}

/// An expert replacing a same-type victim in place: its raw matrices go to a staging buffer and are repacked into the
/// victim's slot on the side stream; it becomes resident (table entry, `slots`) only at commit, between tokens.
#[derive(Clone, Copy, Debug)]
struct Pending {
    l: usize,
    e: usize,
    slot: Slot,
    stage: usize,
}

/// Structured failure from `GpuExperts::begin_swap` (B5-R1 / B4/B5-R2), telling callers whether
/// side-stream DMA was submitted, whether the victim was already evicted, whether the caller's
/// pinned source buffer must be quarantined, and whether GPU/swap state is fatally poisoned.
#[derive(Debug)]
pub struct SwapErr {
    pub err: anyhow::Error,
    /// True once any side-stream copy or kernel was submitted during `begin_swap`.
    pub side_submitted: bool,
    /// `Some(victim)` if `victim` was already invalidated/removed from `slots` before failing.
    pub evicted_victim: Option<(usize, usize)>,
    /// True when the caller MUST NOT release/overwrite its pinned source buffer.
    pub must_quarantine_source: bool,
    /// True when swap/GPU state is unrecoverably poisoned and callers must stop tiering and latch
    /// `poison_handoff()`.
    pub fatal_poison: bool,
}

/// Outcome of `commit_ready_detailed`: preserves any experts committed before a mid-batch failure
/// so callers never drop ownership updates *and* never swallow the error.
pub struct CommitResult {
    pub committed: Vec<(usize, usize)>,
    pub err: Option<anyhow::Error>,
}

/// Backend operations used by `SwapMachine` (implemented by `&Gpu` in production and fault-injecting
/// mocks in offline unit tests).
pub(crate) trait SwapOps<E: Copy> {
    fn record(&mut self, e: E, side: bool) -> Result<()>;
    fn wait(&mut self, e: E, side: bool) -> Result<()>;
    fn htod_side(&mut self, dst: u64, src: &[u8]) -> Result<()>;
    fn write_entry(&mut self, l: usize, e: usize, sl: Option<&Slot>) -> Result<()>;
    fn repack_side(&mut self, ty: GType, src: u64, dst: u64, rows: usize, k: usize) -> Result<()>;
    fn side_sync(&mut self) -> Result<()>;
    fn done(&mut self, e: E) -> Result<bool>;
}

/// Pure swap state machine backing `GpuExperts`: tracks free staging slots, in-flight `Pending`
/// replacements, `side_dirty` (unsynchronized side-stream submissions), and fatal poison.
pub(crate) struct SwapMachine<E: Copy> {
    /// (stage device ptr, stage capacity bytes, completion event) per staging slot
    stage_meta: Vec<(u64, usize, E)>,
    free: Vec<usize>,
    pending: Vec<Pending>,
    after_main: E,
    /// Set whenever any side-stream work is submitted; cleared ONLY after a verified `side_sync()`.
    side_dirty: bool,
    /// Set after any unrecoverable swap/cancel/commit failure; prevents future swaps or commits.
    poisoned: bool,
}

impl<E: Copy> SwapMachine<E> {
    pub(crate) fn new(stage_meta: Vec<(u64, usize, E)>, after_main: E) -> Self {
        let n = stage_meta.len();
        Self {
            stage_meta,
            free: (0..n).rev().collect(),
            pending: vec![],
            after_main,
            side_dirty: false,
            poisoned: false,
        }
    }

    pub(crate) fn pending(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.pending.iter().map(|p| (p.l, p.e))
    }

    pub(crate) fn is_pending(&self, l: usize, e: usize) -> bool {
        self.pending.iter().any(|p| (p.l, p.e) == (l, e))
    }

    pub(crate) fn swap_room(&self) -> usize {
        if self.poisoned { 0 } else { self.free.len() }
    }

    pub(crate) fn is_side_dirty(&self) -> bool {
        self.side_dirty
    }

    #[cfg(test)]
    pub(crate) fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    pub(crate) fn can_release_chunk(&self) -> Result<()> {
        anyhow::ensure!(self.pending.is_empty(), "replacements in flight");
        anyhow::ensure!(!self.side_dirty, "unsynchronized side-stream swap work in flight");
        anyhow::ensure!(!self.poisoned, "expert swapper is poisoned");
        Ok(())
    }

    pub(crate) fn begin_swap(
        &mut self,
        slots: &mut HashMap<(usize, usize), Slot>,
        ops: &mut impl SwapOps<E>,
        inter: usize,
        dim: usize,
        victim: (usize, usize),
        new: (usize, usize),
        raw: [&[u8]; 3],
    ) -> std::result::Result<bool, SwapErr> {
        if self.poisoned {
            return Err(SwapErr {
                err: anyhow::anyhow!("expert swapper is poisoned"),
                side_submitted: false,
                evicted_victim: None,
                must_quarantine_source: false,
                fatal_poison: true,
            });
        }
        let Some(&slot) = slots.get(&victim) else { return Ok(false) };
        let Some(si) = self.free.pop() else { return Ok(false) };
        let (stage, stage_cap, ev) = self.stage_meta[si];
        let after_main = self.after_main;
        let total_raw = raw[0].len().saturating_add(raw[1].len()).saturating_add(raw[2].len());
        if total_raw > stage_cap {
            self.free.push(si);
            return Err(SwapErr {
                err: anyhow::anyhow!("begin_swap: expert raw size {total_raw} exceeds staging buffer {stage_cap}"),
                side_submitted: false,
                evicted_victim: None,
                must_quarantine_source: false,
                fatal_poison: false,
            });
        }
        let (og, ou) = (raw[0].len() as u64, (raw[0].len() + raw[1].len()) as u64);
        let mut side_submitted = false;
        let mut evicted_victim: Option<(usize, usize)> = None;

        let fail = |this: &mut Self, ops: &mut dyn FnMut() -> Result<()>, err: anyhow::Error, side_submitted: bool, evicted_victim: Option<(usize, usize)>| -> SwapErr {
            let is_oom = crate::gpu::no_memory(&err);
            let mut err = err;
            let sync_ok = if side_submitted {
                match ops() {
                    Ok(()) => {
                        this.side_dirty = false;
                        true
                    }
                    Err(se) => {
                        // Side stream did NOT sync: keep `side_dirty = true` and do not release staging slot.
                        this.side_dirty = true;
                        err = err.context(format!("cleanup side_sync failed: {se:#}"));
                        false
                    }
                }
            } else {
                true
            };
            if sync_ok && evicted_victim.is_none() {
                this.free.push(si);
            }
            let must_quarantine_source = (side_submitted && !sync_ok) || evicted_victim.is_some();
            let fatal_poison = !sync_ok || evicted_victim.is_some() || !is_oom;
            if fatal_poison {
                this.poisoned = true;
            }
            SwapErr {
                err,
                side_submitted,
                evicted_victim,
                must_quarantine_source,
                fatal_poison,
            }
        };

        // Phase 1 (pre-eviction): record main->side dependency and stage raw weights into the private
        // staging buffer before invalidating the GPU residency table or removing `victim` from `slots`.
        if let Err(e) = ops.record(after_main, false) {
            return Err(fail(self, &mut || ops.side_sync(), e, side_submitted, evicted_victim));
        }
        if let Err(e) = ops.wait(after_main, true) {
            return Err(fail(self, &mut || ops.side_sync(), e, side_submitted, evicted_victim));
        }
        if let Err(e) = ops.htod_side(stage, raw[0]) {
            return Err(fail(self, &mut || ops.side_sync(), e, side_submitted, evicted_victim));
        }
        side_submitted = true;
        self.side_dirty = true;
        if let Err(e) = ops.htod_side(stage + og, raw[1]) {
            return Err(fail(self, &mut || ops.side_sync(), e, side_submitted, evicted_victim));
        }
        if let Err(e) = ops.htod_side(stage + ou, raw[2]) {
            return Err(fail(self, &mut || ops.side_sync(), e, side_submitted, evicted_victim));
        }

        // Phase 2 (eviction + repack): invalidate GPU table entry first; only once queued, remove `victim`
        // from `slots`. Any error after eviction leaves `evicted_victim = Some(victim)`, `must_quarantine_source = true`,
        // and `fatal_poison = true`.
        if let Err(e) = ops.write_entry(victim.0, victim.1, None) {
            return Err(fail(self, &mut || ops.side_sync(), e, side_submitted, evicted_victim));
        }
        slots.remove(&victim);
        evicted_victim = Some(victim);

        if let Err(e) = ops.repack_side(slot.gu, stage, slot.gate, inter, dim) {
            return Err(fail(self, &mut || ops.side_sync(), e, side_submitted, evicted_victim));
        }
        if let Err(e) = ops.repack_side(slot.gu, stage + og, slot.up, inter, dim) {
            return Err(fail(self, &mut || ops.side_sync(), e, side_submitted, evicted_victim));
        }
        if let Err(e) = ops.repack_side(slot.dn, stage + ou, slot.down, dim, inter) {
            return Err(fail(self, &mut || ops.side_sync(), e, side_submitted, evicted_victim));
        }
        if let Err(e) = ops.record(ev, true) {
            return Err(fail(self, &mut || ops.side_sync(), e, side_submitted, evicted_victim));
        }
        self.pending.push(Pending { l: new.0, e: new.1, slot, stage: si });
        Ok(true)
    }

    /// Drop the in-flight replacement for `new`. ALWAYS removes the `Pending` entry before syncing
    /// so a failed `side_sync()` can NEVER leave a stale entry for a later `commit_ready()` to commit.
    pub(crate) fn cancel_swap(&mut self, ops: &mut impl SwapOps<E>, new: (usize, usize)) -> Result<bool> {
        let Some(i) = self.pending.iter().position(|p| (p.l, p.e) == new) else { return Ok(false) };
        let p = self.pending.swap_remove(i);
        match ops.side_sync() {
            Ok(()) => {
                self.side_dirty = false;
                self.free.push(p.stage);
                Ok(true)
            }
            Err(e) => {
                // Side stream did NOT sync: keep `side_dirty = true`, leak `p.stage`, and poison
                // the swapper so no future swap or commit can proceed.
                self.side_dirty = true;
                self.poisoned = true;
                Err(e.context(format!("cancel_swap({new:?}): side_sync failed after removing pending entry")))
            }
        }
    }

    /// Make finished replacements resident (`all`: synchronize side stream whenever `side_dirty` OR
    /// `!pending.is_empty()`). Never drops partial commit records when a mid-batch `write_entry` fails.
    pub(crate) fn commit_ready_detailed(
        &mut self,
        slots: &mut HashMap<(usize, usize), Slot>,
        ops: &mut impl SwapOps<E>,
        all: bool,
    ) -> CommitResult {
        if all && (self.side_dirty || !self.pending.is_empty()) {
            if let Err(e) = ops.side_sync() {
                self.poisoned = true;
                return CommitResult { committed: vec![], err: Some(e) };
            }
            self.side_dirty = false;
        }
        if self.poisoned {
            return CommitResult {
                committed: vec![],
                err: Some(anyhow::anyhow!("expert swapper is poisoned; refusing to commit replacements")),
            };
        }
        let mut done = vec![];
        let mut i = 0;
        while i < self.pending.len() {
            match ops.done(self.stage_meta[self.pending[i].stage].2) {
                Ok(true) => done.push(self.pending.swap_remove(i)),
                Ok(false) => i += 1,
                Err(e) => {
                    // Put already-polled `done` items back as pending so nothing is lost.
                    self.pending.extend(done);
                    self.poisoned = true;
                    return CommitResult { committed: vec![], err: Some(e) };
                }
            }
        }
        let mut out = vec![];
        let mut done = done.into_iter();
        while let Some(p) = done.next() {
            if let Err(e) = ops.write_entry(p.l, p.e, Some(&p.slot)) {
                self.pending.push(p);
                self.pending.extend(done);
                self.poisoned = true;
                return CommitResult { committed: out, err: Some(e) };
            }
            slots.insert((p.l, p.e), p.slot);
            self.free.push(p.stage);
            out.push((p.l, p.e));
        }
        CommitResult { committed: out, err: None }
    }
}

struct Swapper {
    /// owns staging device buffers so they outlive `machine`'s raw pointers
    _stage_bufs: Vec<Buf>,
    /// pinned ring of 32-byte table entries for async writes (at most a few dozen per token; the main stream is
    /// synchronized every token, so a slot is free again long before the ring wraps)
    ring: crate::gpu::HostBuf,
    ring_i: usize,
    machine: SwapMachine<Event>,
}

fn encode_entry(buf_ptr: u64, fast: bool, routed: &mut [RoutedTypes], l: usize, sl: Option<&Slot>) -> [u8; 32] {
    let mut b = [0u8; 32];
    match sl {
        Some(sl) => {
            routed[l].include(sl.gu, sl.dn);
            let id = |t: GType| slot_id(t, fast);
            b[0..8].copy_from_slice(&(sl.gate - buf_ptr).to_le_bytes());
            b[8..16].copy_from_slice(&(sl.up - buf_ptr).to_le_bytes());
            b[16..24].copy_from_slice(&(sl.down - buf_ptr).to_le_bytes());
            b[24..28].copy_from_slice(&id(sl.gu).to_le_bytes());
            b[28..32].copy_from_slice(&id(sl.dn).to_le_bytes());
        }
        None => b[0..8].copy_from_slice(&u64::MAX.to_le_bytes()),
    }
    b
}

struct GpuSwapOps<'a> {
    g: &'a Gpu,
    tab_ptr: u64,
    buf_ptr: u64,
    n_experts: usize,
    fast: bool,
    routed: &'a mut [RoutedTypes],
    ring: &'a mut crate::gpu::HostBuf,
    ring_i: &'a mut usize,
}

impl SwapOps<Event> for GpuSwapOps<'_> {
    fn record(&mut self, e: Event, side: bool) -> Result<()> {
        self.g.record(e, side)
    }

    fn wait(&mut self, e: Event, side: bool) -> Result<()> {
        self.g.wait(e, side)
    }

    fn htod_side(&mut self, dst: u64, src: &[u8]) -> Result<()> {
        self.g.htod_side(dst, src)
    }

    fn write_entry(&mut self, l: usize, e: usize, sl: Option<&Slot>) -> Result<()> {
        let b = encode_entry(self.buf_ptr, self.fast, self.routed, l, sl);
        let dst = self.tab_ptr + ((l * self.n_experts + e) * 32) as u64;
        let i = *self.ring_i % 1024;
        *self.ring_i += 1;
        let r = &mut self.ring.as_mut_slice::<u8>()[i * 32..i * 32 + 32];
        r.copy_from_slice(&b);
        self.g.htod(dst, r)
    }

    fn repack_side(&mut self, ty: GType, src: u64, dst: u64, rows: usize, k: usize) -> Result<()> {
        repack_on(self.g, true, ty, src, dst, rows, k)
    }

    fn side_sync(&mut self) -> Result<()> {
        self.g.side_sync()
    }

    fn done(&mut self, e: Event) -> Result<bool> {
        self.g.done(e)
    }
}

fn gemv_name(t: GType) -> Result<&'static str> {
    Ok(match t {
        GType::Q2_0 => "gemv_q2_0",
        GType::Ptq1_0 => "gemv_ptq1_0",
        GType::Q3K => "gemv_q3_k",
        GType::Q8_0 => "gemv_q8_0",
        t => bail!("no GPU expert kernel for {t:?}"),
    })
}

/// Dynamic shared memory the fast kernels need for `t`'s codebook tables (expert_fast.cuh iq_tab), bytes.
pub fn tile_smem(t: GType) -> u32 {
    4 * match t {
        GType::Iq1S => 0, // its grid is read through L1
        GType::Iq2S => 2048 + 256,
        GType::Iq2Xs => 1024 + 256,
        GType::Iq2Xxs => 512 + 256,
        _ => 0,
    }
}

fn is_t16(t: GType) -> bool {
    crate::t16::k2(t).is_some()
}

/// Table / prefill id of a resident type: repacked for the fast kernels (2000 + id; T16: exllamav3's tile order for
/// t16.cuh) unless the store is raw.
fn slot_id(t: GType, fast: bool) -> u32 {
    if fast { 2000 + t as u32 } else { t as u32 }
}

/// T16 decode scratch (t16.cuh t16d_*), for T tokens x K picks
struct T16Bufs {
    xpg: Buf,
    xpu: Buf,
    xpd: Buf,
    xdg: Buf,
    xsg: Buf,
    xdu: Buf,
    xsu: Buf,
    xdd: Buf,
    xsd: Buf,
    pg: Buf,
    pu: Buf,
    pd: Buf,
    h: Buf,
}
/// device pointers of a T16 decode pass's scratch (T16Bufs, or carved from a caller's buffer)
#[derive(Clone, Copy)]
pub struct T16Ptrs {
    xpg: u64,
    xpu: u64,
    xpd: u64,
    xdg: u64,
    xsg: u64,
    xdu: u64,
    xsu: u64,
    xdd: u64,
    xsd: u64,
    pg: u64,
    pu: u64,
    pd: u64,
    h: u64,
}

impl T16Ptrs {
    /// scratch bytes for `picks` (token, expert) picks, each piece 256-byte aligned
    pub fn bytes(picks: usize, dim: usize, inter: usize) -> usize {
        Self::layout(picks, dim, inter).1
    }
    fn layout(p: usize, d: usize, i: usize) -> ([usize; 13], usize) {
        let sizes = [p * d / 2, p * d / 2, p * i / 2, p * d / 256, p * d / 256, p * d / 256, p * d / 256, p * i / 256, p * i / 256, T16_SGU * p * i, T16_SGU * p * i, T16_SD * p * d, p * i];
        let mut offs = [0usize; 13];
        let mut o = 0;
        for (k, n) in sizes.iter().enumerate() {
            offs[k] = o;
            o += (n * 4).div_ceil(256) * 256;
        }
        (offs, o)
    }
    /// carve the scratch for `picks` picks out of [base, base + T16Ptrs::bytes(..))
    pub fn carve(base: u64, picks: usize, dim: usize, inter: usize) -> T16Ptrs {
        let (o, _) = Self::layout(picks, dim, inter);
        let at = |k: usize| base + o[k] as u64;
        T16Ptrs { xpg: at(0), xpu: at(1), xpd: at(2), xdg: at(3), xsg: at(4), xdu: at(5), xsu: at(6), xdd: at(7), xsd: at(8), pg: at(9), pu: at(10), pd: at(11), h: at(12) }
    }
}

impl T16Bufs {
    fn ptrs(&self) -> T16Ptrs {
        T16Ptrs {
            xpg: self.xpg.ptr,
            xpu: self.xpu.ptr,
            xpd: self.xpd.ptr,
            xdg: self.xdg.ptr,
            xsg: self.xsg.ptr,
            xdu: self.xdu.ptr,
            xsu: self.xsu.ptr,
            xdd: self.xdd.ptr,
            xsd: self.xsd.ptr,
            pg: self.pg.ptr,
            pu: self.pu.ptr,
            pd: self.pd.ptr,
            h: self.h.ptr,
        }
    }
}

/// k-splits of the T16 GEMVs: gate / up (dim / 256 = 20 groups), down (inter / 256 = 9 groups); the decode-path
/// harnesses (src/bin/t16-decode-*.rs) link these so their launches cannot drift from the engine's split counts
pub const T16_SGU: usize = 4;
pub const T16_SD: usize = 3;
/// the most k-splits `DSX_T16_SPLIT` may ask for (gate/up, down)
pub const T16_SGU_MAX: usize = 10;
pub const T16_SD_MAX: usize = 9;

/// How a GPU's T16 decode GEMVs split their k groups.
#[derive(Clone, Copy, PartialEq, Debug)]
enum T16Split {
    Fixed(usize, usize),
    /// time the candidates once at startup on this store's residents (`DSX_T16_SPLIT=auto`)
    Auto,
}

/// The decode k-splits for a GPU of compute capability `arch` (major*10+minor), from `DSX_T16_SPLIT`:
/// unset = the GPU's default, `0` = T16_SGU / T16_SD (main's numerics on every GPU), `GU,D` = both for every GPU,
/// `auto` = timed once at startup. The default is 3/1 on sm_86 (RTX 3090: an expert layer 149.7 -> 140.9 us and
/// 132 -> 123 us on two boxes, same choice when timed), T16_SGU / T16_SD elsewhere. A split changes the order the
/// per-split float partial sums are added, not the integer dot products, so outputs can differ in the last bits.
fn t16_split(arch: u32, env: Option<&str>) -> Result<T16Split> {
    Ok(match env.map(str::trim) {
        None | Some("") if arch == 86 => T16Split::Fixed(3, 1),
        None | Some("") => T16Split::Fixed(T16_SGU, T16_SD),
        Some("0") => T16Split::Fixed(T16_SGU, T16_SD),
        Some("auto") => T16Split::Auto,
        Some(v) => {
            let p: Vec<usize> = v.split(',').map(|x| x.trim().parse()).collect::<Result<_, _>>().map_err(|_| anyhow::anyhow!("DSX_T16_SPLIT={v}: expected GU,D, 0 or auto"))?;
            anyhow::ensure!(p.len() == 2 && (1..=T16_SGU_MAX).contains(&p[0]) && (1..=T16_SD_MAX).contains(&p[1]), "DSX_T16_SPLIT={v}: expected GU,D with GU in 1..={T16_SGU_MAX}, D in 1..={T16_SD_MAX}");
            T16Split::Fixed(p[0], p[1])
        }
    })
}

/// Type id of `t` repacked for the fast kernels (expert_fast.cuh), the same bytes per weight.
pub fn repacked_id(t: GType) -> Result<i32> {
    if !matches!(t, GType::Iq2Xxs | GType::Iq1S | GType::Iq2Xs | GType::Iq2S | GType::Q2K | GType::Iq3Xxs) && !is_t16(t) {
        gemv_name(t)?; // IQ2_XXS has only the fast (repacked) kernels
    }
    Ok(2000 + t as u32 as i32)
}

/// Enqueue: dst (a matrix of rows x k, same size as src) = src (raw GGUF blocks of type t) repacked.
pub fn repack(g: &Gpu, t: GType, src: u64, dst: u64, rows: usize, k: usize) -> Result<()> {
    repack_on(g, false, t, src, dst, rows, k)
}

fn repack_on(g: &Gpu, side: bool, t: GType, src: u64, dst: u64, rows: usize, k: usize) -> Result<()> {
    repacked_id(t)?;
    if let Some(k2) = crate::t16::k2(t) {
        // a matrix of `rows` outputs x `k` inputs: stored layout -> exllamav3's order
        let words = crate::t16::matrix_bytes(t, k, rows) / 4;
        let args = [Arg::I(k2 as i32), Arg::P(src), Arg::P(dst), Arg::I(k as i32), Arg::I(rows as i32)];
        let grid = ((words as u32).div_ceil(256), 1, 1);
        return if side { g.launch_side(g.kernel("repack_t16")?, grid, 256, 0, &args) } else { g.launch(g.kernel("repack_t16")?, grid, 256, 0, &args) };
    }
    let blocks = rows * k / t.block().0;
    let args = [Arg::I(t as u32 as i32), Arg::P(src), Arg::P(dst), Arg::I(rows as i32), Arg::I(k as i32)];
    let grid = ((blocks as u32).div_ceil(256), 1, 1);
    if side { g.launch_side(g.kernel("repack_expert")?, grid, 256, 0, &args) } else { g.launch(g.kernel("repack_expert")?, grid, 256, 0, &args) }
}

impl GpuExperts {
    /// Upload `which` (layer, expert) pairs into one device buffer on `g`, repacked for the fast kernels unless
    /// DSX_OLD_MOE is set.
    pub fn new(g: &Gpu, m: &Model, which: &[(usize, usize)]) -> Result<GpuExperts> {
        Self::new_chunked(g, m, which, 0)
    }

    /// `new` with the store in chunks of `chunk` bytes (0 = one chunk), so whole chunks can be given back while running.
    pub fn new_chunked(g: &Gpu, m: &Model, which: &[(usize, usize)], chunk: usize) -> Result<GpuExperts> {
        let c = &m.cfg;
        let cfg = ExpCfg { n_layers: c.n_layers, n_experts: c.n_experts, inter: c.inter, dim: c.dim, lim: c.swiglu_limit, rot: c.expert_rot.iter().enumerate().fold(0u64, |m, (l, &r)| m | ((r as u64) << l)) };
        let items: Vec<((usize, usize), RawExpert)> = which
            .iter()
            .map(|&(l, e)| {
                let x = &m.layers[l].experts[e];
                ((l, e), RawExpert { gate: x.gate.bytes(), up: x.up.bytes(), down: x.down.bytes(), gu: x.gate.ty, dn: x.down.ty })
            })
            .collect();
        Self::build_chunked(g, cfg, &items, std::env::var_os("DSX_OLD_MOE").is_none(), chunk)
    }

    /// Upload experts given as raw GGUF bytes; `fast` = repacked for the fast kernels (else raw, for moe_gu / moe_down).
    pub fn build(g: &Gpu, c: ExpCfg, items: &[((usize, usize), RawExpert)], fast: bool) -> Result<GpuExperts> {
        Self::build_chunked(g, c, items, fast, 0)
    }

    /// `build` with the store in chunks of `chunk` bytes (0 = one chunk); no expert straddles two chunks.
    pub fn build_chunked(g: &Gpu, c: ExpCfg, items: &[((usize, usize), RawExpert)], fast: bool, chunk: usize) -> Result<GpuExperts> {
        if fast && (c.dim % 256 != 0 || c.inter % 256 != 0) {
            bail!("fast expert kernels need dim and inter multiples of 256");
        }
        // matrices 256-byte aligned (the fast kernels load 16-byte vectors)
        let al = |n: usize| n.next_multiple_of(256);
        let size = |x: &RawExpert| al(x.gate.len()) + al(x.up.len()) + al(x.down.len());
        let total: usize = items.iter().map(|(_, x)| size(x)).sum();
        // chunks are a multiple of 2 MiB (the CUDA allocation granularity on these GPUs; alloc_chunked checks)
        let chunk = if chunk == 0 { total.max(1).next_multiple_of(2 << 20) } else { chunk.next_multiple_of(2 << 20) };
        let mut starts = Vec::with_capacity(items.len());
        let mut end = 0usize;
        for (_, x) in items {
            let sz = size(x);
            anyhow::ensure!(sz <= chunk, "an expert ({sz} bytes) is larger than a store chunk ({chunk})");
            if end % chunk + sz > chunk {
                end = end.next_multiple_of(chunk);
            }
            starts.push(end);
            end += sz;
        }
        let buf = g.alloc_chunked(end.max(1), chunk)?;
        anyhow::ensure!(buf.chunk == chunk, "store chunk {} rounded to {} by the allocation granularity", chunk, buf.chunk);
        let stage = if fast { Some(g.alloc(items.iter().map(|(_, x)| x.gate.len().max(x.down.len())).max().unwrap_or(1))?) } else { None };
        let mut slots = HashMap::new();
        let mut off = 0u64;
        for (((l, e), x), &st) in items.iter().zip(&starts) {
            off = st as u64;
            let mut put = |b: &[u8], t: GType, rows: usize, k: usize| -> Result<u64> {
                let p = buf.ptr + off;
                match &stage {
                    Some(s) => {
                        g.htod_sync(s.ptr, b)?;
                        repack(g, t, s.ptr, p, rows, k)?;
                    }
                    None => g.htod_sync(p, b)?,
                }
                off += al(b.len()) as u64;
                Ok(p)
            };
            for t in [x.gu, x.dn] {
                anyhow::ensure!(fast || !matches!(t, GType::Q2K | GType::Iq3Xxs), "Q2_K / IQ3_XXS experts require the fast store (unset DSX_OLD_MOE)");
                // a kernel exists for the layout; raw IQ stores (DSX_OLD_MOE) only have prefill's dequant_f16 so far
                if is_t16(t) {
                    anyhow::ensure!(fast, "T16 experts need the fast store (unset DSX_OLD_MOE)");
                } else if fast {
                    repacked_id(t)?;
                } else if !matches!(t, GType::Iq1S | GType::Iq2Xs | GType::Iq2S | GType::Iq2Xxs) {
                    gemv_name(t)?;
                }
            }
            let (gp, up, dp) = (put(x.gate, x.gu, c.inter, c.dim)?, put(x.up, x.gu, c.inter, c.dim)?, put(x.down, x.dn, c.dim, c.inter)?);
            slots.insert((*l, *e), Slot { gate: gp, up, down: dp, gu: x.gu, dn: x.dn });
        }
        g.sync()?;
        drop(stage);
        let id = |t: GType| slot_id(t, fast);
        // ExpSlot {u64 gate, up, down; i32 gu, dn} = 32 bytes, offsets relative to the store base
        let mut tab = vec![0u8; c.n_layers * c.n_experts * 32];
        for l in 0..c.n_layers {
            for e in 0..c.n_experts {
                let o = (l * c.n_experts + e) * 32;
                match slots.get(&(l, e)) {
                    Some(sl) => {
                        tab[o..o + 8].copy_from_slice(&(sl.gate - buf.ptr).to_le_bytes());
                        tab[o + 8..o + 16].copy_from_slice(&(sl.up - buf.ptr).to_le_bytes());
                        tab[o + 16..o + 24].copy_from_slice(&(sl.down - buf.ptr).to_le_bytes());
                        tab[o + 24..o + 28].copy_from_slice(&id(sl.gu).to_le_bytes());
                        tab[o + 28..o + 32].copy_from_slice(&id(sl.dn).to_le_bytes());
                    }
                    None => tab[o..o + 8].copy_from_slice(&u64::MAX.to_le_bytes()),
                }
            }
        }
        let tab = g.upload(&tab)?;
        let mut k = HashMap::new();
        for n in ["gemv_q2_0", "gemv_ptq1_0", "gemv_q3_k", "gemv_q8_0", "swiglu_s", "add_inplace", "moe_gu", "moe_down", "quant_act", "quant_act_pub", "aux_ingest_plan", "moe_gu_fast", "moe_down_fast", "moe_gu_iq1s_t1", "moe_down_iq1s_t1", "moe_down_iq2xxs_t1"] {
            k.insert(n, g.kernel(n)?);
        }
        let mut t16 = vec![None; c.n_layers];
        for ((l, _), x) in items {
            if let (Some(a), Some(b)) = (crate::t16::k2(x.gu), crate::t16::k2(x.dn)) {
                anyhow::ensure!(t16[*l].is_none_or(|v| v == (a, b)), "layer {l}: T16 experts of different K");
                t16[*l] = Some((a, b));
            } else {
                anyhow::ensure!(!is_t16(x.gu) && !is_t16(x.dn), "layer {l}: T16 mixed with other expert types");
            }
        }
        let split = t16_split(g.arch, std::env::var("DSX_T16_SPLIT").ok().as_deref())?;
        // scratch for the split in use (main's sizes with 4/3); `auto` tries up to the maxima
        let (sgu, sd) = match split {
            T16Split::Fixed(a, b) => (a.clamp(1, (c.dim / 256).max(1)), b.clamp(1, (c.inter / 256).max(1))),
            T16Split::Auto => (T16_SGU, T16_SD),
        };
        let (cgu, cd) = if split == T16Split::Auto { (T16_SGU_MAX, T16_SD_MAX) } else { (sgu, sd) };
        let t16b = if t16.iter().any(|v| v.is_some()) {
            for n in ["t16d_prep", "t16d_chat_3", "t16d_chat_4", "t16d_chat_5", "t16d_gemv_3", "t16d_gemv_4", "t16d_gemv_5", "t16d_gemv0_3", "t16d_gemv0_4", "t16d_gemv0_5", "t16d_post_gu", "t16d_post_down"] {
                k.insert(n, g.kernel(n)?);
            }
            let (p, d, i) = (MAXT * MAXK, c.dim, c.inter);
            let f4 = |n: usize| g.alloc_zeroed(n * 4);
            Some(T16Bufs {
                xpg: f4(p * d / 2)?,
                xpu: f4(p * d / 2)?,
                xpd: f4(p * i / 2)?,
                xdg: f4(p * d / 256)?,
                xsg: f4(p * d / 256)?,
                xdu: f4(p * d / 256)?,
                xsu: f4(p * d / 256)?,
                xdd: f4(p * i / 256)?,
                xsd: f4(p * i / 256)?,
                pg: f4(cgu * p * i)?,
                pu: f4(cgu * p * i)?,
                pd: f4(cd * p * d)?,
                h: f4(p * i)?,
            })
        } else {
            None
        };
        let f = |n: usize| g.alloc_zeroed(n * 4);
        let fast = if fast {
            let (nx, nh) = (MAXT * c.dim, MAXT * MAXK * c.inter);
            let aux_pkt_bytes = crate::handoff::AuxPktLayout::new(c.dim).total_bytes;
            Some(Fast {
                xq: g.alloc_zeroed(nx)?,
                xd: f(nx / 256)?,
                xs: g.alloc_zeroed(nx / 64 * 2)?,
                aux_in: g.alloc_zeroed(aux_pkt_bytes)?,
                h: f(nh)?,
                hq: g.alloc_zeroed(nh)?,
                hd: f(nh / 256)?,
                hs: g.alloc_zeroed(nh / 64 * 2)?,
                plan: f(1 + MAXT * MAXK * 10)?,
                part: f(MAXT * MAXK * 8 * c.dim)?,
                cnt: f(c.dim.div_ceil(16))?,
            })
        } else {
            None
        };
        let smem = slots.values().flat_map(|s| [tile_smem(s.gu), tile_smem(s.dn)]).max().unwrap_or(0);
        let mut routed = vec![RoutedTypes::default(); c.n_layers];
        for (&(l, _), sl) in &slots {
            routed[l].include(sl.gu, sl.dn);
        }
        let mut s = GpuExperts {
            routed,
            dp4a: !std::env::var("DSX_MOE_DP4A").is_ok_and(|v| v == "0"),
            buf,
            tab,
            sel: g.alloc_zeroed(4 * MAXT * MAXK)?,
            wts: g.alloc_zeroed(4 * MAXT * MAXK)?,
            h: f(16 * c.inter)?,
            n_experts: c.n_experts,
            slots,
            x: f(MAXT * c.dim)?,
            out: f(MAXT * c.dim)?,
            tmp_g: f(c.inter)?,
            tmp_u: f(c.inter)?,
            tmp_h: f(c.inter)?,
            tmp_o: f(c.dim)?,
            k,
            inter: c.inter,
            dim: c.dim,
            lim: c.lim,
            rot: c.rot,
            bytes: total,
            smem,
            fast,
            swap: None,
            t16,
            t16b,
            t16_split: (sgu, sd),
        };
        if s.t16b.is_some() {
            if split == T16Split::Auto {
                s.tune_t16_split(g)?;
            } else if (sgu, sd) != (T16_SGU, T16_SD) {
                eprintln!("GPU{}: T16 decode splits {sgu}/{sd} (DSX_T16_SPLIT=0 for {T16_SGU}/{T16_SD})", g.ordinal);
            }
        }
        Ok(s)
    }

    /// `DSX_T16_SPLIT=auto`: time one decode token's T16 layer on this store's residents (after a 300 ms warm-up,
    /// candidates interleaved over three rounds) and keep another split than T16_SGU / T16_SD only when it is at least
    /// 3 % faster. Timing near that threshold can choose differently on another start, so the default is a fixed split
    /// per GPU (`t16_split`); this is for finding one on a new GPU.
    fn tune_t16_split(&mut self, g: &Gpu) -> Result<()> {
        let (ggu, gd) = (self.dim / 256, self.inter / 256);
        let clamp = |(a, b): (usize, usize)| (a.clamp(1, T16_SGU_MAX.min(ggu)), b.clamp(1, T16_SD_MAX.min(gd)));
        // the T16 layer with the most residents here, up to six of its experts as one token's picks
        let mut per: HashMap<usize, Vec<usize>> = HashMap::new();
        for &(l, e) in self.slots.keys() {
            if self.is_t16_layer(l) {
                per.entry(l).or_default().push(e);
            }
        }
        let Some((l, mut es)) = per.into_iter().max_by_key(|(l, v)| (v.len(), usize::MAX - l)) else { return Ok(()) };
        es.sort_unstable();
        es.truncate(6.min(MAXK));
        let k = es.len();
        let (kg, kd) = self.t16[l].unwrap();
        let sel: Vec<i32> = es.iter().map(|&e| e as i32).collect();
        g.htod_sync(self.sel.ptr, &sel)?;
        g.htod_sync(self.wts.ptr, &vec![1.0f32 / k as f32; k])?;
        let mut s = 0x9e3779b9u32;
        let x: Vec<f32> = (0..self.dim)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s as f32 / u32::MAX as f32 - 0.5) * 2.0
            })
            .collect();
        g.htod_sync(self.x.ptr, &x)?;
        let b = self.t16b.as_ref().unwrap().ptrs();
        let run = |sp: (usize, usize)| self.run_t16_on(g, l, self.sel.ptr, self.wts.ptr, k, 1, self.x.ptr, self.out.ptr, kg, kd, &b, sp, false);
        let t0 = std::time::Instant::now();
        while t0.elapsed().as_millis() < 300 {
            for _ in 0..20 {
                run((T16_SGU, T16_SD))?;
            }
            g.sync()?;
        }
        let (e0, e1) = (g.owned_timed_event()?, g.owned_timed_event()?);
        let time = |sp: (usize, usize)| -> Result<f32> {
            g.record(e0.raw(), false)?;
            for _ in 0..40 {
                run(sp)?;
            }
            g.record(e1.raw(), false)?;
            g.event_sync(e1.raw())?;
            Ok(g.elapsed_ms(e0.raw(), e1.raw())? / 40.0)
        };
        let best = |cands: Vec<(usize, usize)>| -> Result<Vec<((usize, usize), f32)>> {
            let mut c: Vec<((usize, usize), f32)> = cands.into_iter().map(clamp).map(|p| (p, f32::INFINITY)).collect();
            c.dedup_by_key(|x| x.0);
            for _ in 0..3 {
                for x in c.iter_mut() {
                    x.1 = x.1.min(time(x.0)?);
                }
            }
            Ok(c)
        };
        let gu = best([2, 3, 4, 5, 7, 10].iter().map(|&a| (a, T16_SD)).collect())?;
        let bgu = gu.iter().min_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0.0;
        let mut all = best([1, 2, 3, 5, 9].iter().map(|&d| (bgu, d)).chain([(T16_SGU, T16_SD)]).collect())?;
        all.extend(gu);
        let def = all.iter().filter(|x| x.0 == (T16_SGU, T16_SD)).map(|x| x.1).fold(f32::INFINITY, f32::min);
        let (bp, bt) = all.iter().copied().min_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
        if bt * 1.03 <= def {
            self.t16_split = bp;
        }
        eprintln!(
            "GPU{} (sm_{}): T16 expert layer {:.1} us with splits {}/{}, {:.1} us with {}/{}: {}/{} (set DSX_T16_SPLIT={},{} to keep it)",
            g.ordinal, g.arch, def * 1e3, T16_SGU, T16_SD, bt * 1e3, bp.0, bp.1, self.t16_split.0, self.t16_split.1, self.t16_split.0, self.t16_split.1
        );
        Ok(())
    }

    /// T16 decode k-splits (gate/up, down) as resolved for this store (DSX_T16_SPLIT, default or timed)
    pub fn t16_split(&self) -> (usize, usize) {
        self.t16_split
    }

    /// Allow up to `n` in-flight replacements (fast layout only), each staging at most `max_raw` bytes.
    pub fn enable_swaps(&mut self, g: &Gpu, n: usize, max_raw: usize) -> Result<()> {
        if self.fast.is_none() || n == 0 {
            return Ok(());
        }
        let _l = crate::memledger::label("expert swap staging buffers");
        let mut stage_bufs = Vec::with_capacity(n);
        let mut stage_meta = Vec::with_capacity(n);
        for _ in 0..n {
            let b = g.alloc(max_raw)?;
            let ev = g.event()?;
            stage_meta.push((b.ptr, b.bytes, ev));
            stage_bufs.push(b);
        }
        let after_main = g.event()?;
        self.swap = Some(Swapper {
            _stage_bufs: stage_bufs,
            ring: crate::gpu::HostBuf::new(32 * 1024)?,
            ring_i: 0,
            machine: SwapMachine::new(stage_meta, after_main),
        });
        Ok(())
    }

    /// (gate/up type, down type) of a resident expert
    pub fn types(&self, l: usize, e: usize) -> Option<(GType, GType)> {
        self.slots.get(&(l, e)).map(|s| (s.gu, s.dn))
    }

    pub fn residents(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.slots.keys().copied()
    }

    /// replacements started and not committed yet
    pub fn pending(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.swap.iter().flat_map(|s| s.machine.pending())
    }

    /// free staging buffers (how many replacements can start now)
    pub fn swap_room(&self) -> usize {
        self.swap.as_ref().map_or(0, |s| s.machine.swap_room())
    }

    /// True if side-stream work was submitted without a subsequent verified `side_sync()`.
    pub fn is_side_dirty(&self) -> bool {
        self.swap.as_ref().is_some_and(|s| s.machine.is_side_dirty())
    }

    /// ExpSlot entry of `sl` (None = not resident) written to the device table, ordered on the main stream
    fn write_entry(&mut self, g: &Gpu, l: usize, e: usize, sl: Option<&Slot>) -> Result<()> {
        let b = encode_entry(self.buf.ptr, self.fast.is_some(), &mut self.routed, l, sl);
        let dst = self.tab.ptr + ((l * self.n_experts + e) * 32) as u64;
        match self.swap.as_mut() {
            Some(sw) => {
                let i = sw.ring_i % 1024;
                sw.ring_i += 1;
                let r = &mut sw.ring.as_mut_slice::<u8>()[i * 32..i * 32 + 32];
                r.copy_from_slice(&b);
                g.htod(dst, r)
            }
            None => g.htod_sync(dst, &b),
        }
    }

    /// Drop `victim` and start loading `new` (raw GGUF matrices `raw`, same types as the victim) into its slot; `new` is
    /// resident after commit_ready. May run while the main stream still has the current token queued: the table write
    /// follows that work on the main stream, and the copies into the slot wait for it on the side stream.
    ///
    /// Failure safety (B5 / B5-R1 / B4/B5-R2): all staging validation, side-stream H2D copies into the private staging
    /// buffer, and `after_main` event synchronization run *before* invalidating the GPU table entry or removing `victim`
    /// from `self.slots`. Any error after side-stream DMA submission attempts `g.side_sync()` before returning; if sync
    /// fails or eviction already occurred, `SwapErr` reports `must_quarantine_source = true` and `fatal_poison = true`.
    pub fn begin_swap(&mut self, g: &Gpu, victim: (usize, usize), new: (usize, usize), raw: [&[u8]; 3]) -> std::result::Result<bool, SwapErr> {
        let Some(sw) = self.swap.as_mut() else { return Ok(false) };
        let mut ops = GpuSwapOps {
            g,
            tab_ptr: self.tab.ptr,
            buf_ptr: self.buf.ptr,
            n_experts: self.n_experts,
            fast: self.fast.is_some(),
            routed: &mut self.routed,
            ring: &mut sw.ring,
            ring_i: &mut sw.ring_i,
        };
        sw.machine.begin_swap(&mut self.slots, &mut ops, self.inter, self.dim, victim, new, raw)
    }

    /// Drop the in-flight replacement that brings `new` in (an exchange whose other half failed): always removes `new`
    /// from `pending` before syncing the side stream so a sync failure can never leave a stale pending entry that a
    /// subsequent `commit_ready()` could commit. False when no replacement for `new` is in flight.
    pub fn cancel_swap(&mut self, g: &Gpu, new: (usize, usize)) -> Result<bool> {
        let Some(sw) = self.swap.as_mut() else { return Ok(false) };
        let mut ops = GpuSwapOps {
            g,
            tab_ptr: self.tab.ptr,
            buf_ptr: self.buf.ptr,
            n_experts: self.n_experts,
            fast: self.fast.is_some(),
            routed: &mut self.routed,
            ring: &mut sw.ring,
            ring_i: &mut sw.ring_i,
        };
        sw.machine.cancel_swap(&mut ops, new)
    }

    /// whether a replacement bringing (l, e) in is in flight
    pub fn is_pending(&self, l: usize, e: usize) -> bool {
        self.swap.as_ref().is_some_and(|sw| sw.machine.is_pending(l, e))
    }

    /// Make finished replacements resident (`all`: wait for every one and any unsynchronized `side_dirty` work).
    /// Returns both committed experts and any error so partial commits are booked and errors are never swallowed.
    pub fn commit_ready_detailed(&mut self, g: &Gpu, all: bool) -> CommitResult {
        let Some(sw) = self.swap.as_mut() else {
            return CommitResult { committed: vec![], err: None };
        };
        let mut ops = GpuSwapOps {
            g,
            tab_ptr: self.tab.ptr,
            buf_ptr: self.buf.ptr,
            n_experts: self.n_experts,
            fast: self.fast.is_some(),
            routed: &mut self.routed,
            ring: &mut sw.ring,
            ring_i: &mut sw.ring_i,
        };
        sw.machine.commit_ready_detailed(&mut self.slots, &mut ops, all)
    }

    /// Make finished replacements resident (`all`: wait for every one). Returns the experts committed.
    pub fn commit_ready(&mut self, g: &Gpu, all: bool) -> Result<Vec<(usize, usize)>> {
        let r = self.commit_ready_detailed(g, all);
        match r.err {
            None => Ok(r.committed),
            Some(e) => Err(e),
        }
    }

    /// device pointers (gate, up, down) of a resident expert and the type ids of gate/up and down as dequant_f16
    /// takes them (ggml id, or 2000 + id when repacked)
    pub fn slot_ptrs(&self, l: usize, e: usize) -> Option<(u64, u64, u64, i32, i32)> {
        let fast = self.fast.is_some();
        self.slots.get(&(l, e)).map(|s| (s.gate, s.up, s.down, slot_id(s.gu, fast) as i32, slot_id(s.dn, fast) as i32))
    }

    pub fn has(&self, l: usize, e: usize) -> bool {
        self.slots.contains_key(&(l, e))
    }

    /// The store chunk an expert's slot lies in.
    fn chunk_of(&self, sl: &Slot) -> usize {
        ((sl.gate - self.buf.ptr) as usize) / self.buf.chunk
    }

    /// Store chunks: (chunk bytes, total chunks, chunks backed by memory now).
    pub fn chunk_info(&self) -> (usize, usize, usize) {
        (self.buf.chunk, self.buf.chunks(), self.buf.mapped())
    }

    /// Residents of each backed chunk: (chunk, its experts).
    pub fn chunk_residents(&self) -> Vec<(usize, Vec<(usize, usize)>)> {
        let mut v: std::collections::BTreeMap<usize, Vec<(usize, usize)>> = (0..self.buf.chunks()).filter(|&i| self.buf.is_mapped(i)).map(|i| (i, vec![])).collect();
        for (k, sl) in &self.slots {
            if let Some(list) = v.get_mut(&self.chunk_of(sl)) {
                list.push(*k);
            }
        }
        v.into_iter().collect()
    }

    /// Give chunk `i`'s memory back: its experts stop being resident (table entries ~0) and the chunk is unmapped.
    /// Between tokens only, with no replacement in flight (`commit_ready(.., true)` first). Returns the experts that
    /// left, for the caller to hand to the CPU side (`on_cpu`).
    pub fn release_chunk(&mut self, g: &Gpu, i: usize) -> Result<Vec<(usize, usize)>> {
        anyhow::ensure!(self.buf.is_mapped(i), "store chunk {i} is not backed");
        if let Some(s) = self.swap.as_ref() {
            s.machine.can_release_chunk()?;
        }
        let gone: Vec<(usize, usize)> = self.slots.iter().filter(|(_, sl)| self.chunk_of(sl) == i).map(|(k, _)| *k).collect();
        for &(l, e) in &gone {
            // the GPU's table first: after an error here an expert is resident in both books or in neither
            self.write_entry(g, l, e, None)?;
            self.slots.remove(&(l, e));
        }
        g.sync()?;
        self.buf.unmap(i)?;
        Ok(gone)
    }

    /// Back chunk `i` with memory again and load `items` (raw GGUF matrices) into it, as many as fit, in order. Between
    /// tokens only. Returns the experts that became resident, for the caller to take off the CPU side.
    pub fn fill_chunk(&mut self, g: &Gpu, i: usize, items: &[((usize, usize), RawExpert)]) -> Result<Vec<(usize, usize)>> {
        let al = |n: usize| n.next_multiple_of(256);
        let (base, end) = (i * self.buf.chunk, (i + 1) * self.buf.chunk);
        let fast = self.fast.is_some();
        // before the chunk is mapped: failing afterwards would leave a backed chunk without experts
        let stage = if fast { Some(g.alloc(items.iter().map(|(_, x)| x.gate.len().max(x.down.len())).max().unwrap_or(1))?) } else { None };
        self.buf.map(i)?;
        let (inter, dim) = (self.inter, self.dim);
        let mut off = base;
        let mut placed = vec![];
        for ((l, e), x) in items {
            if self.slots.contains_key(&(*l, *e)) {
                continue;
            }
            // the same per-layer kind of expert as the store holds (T16 K, or no T16)
            let t16 = match (crate::t16::k2(x.gu), crate::t16::k2(x.dn)) {
                (Some(a), Some(b)) => Some((a, b)),
                _ => None,
            };
            if self.t16.get(*l).copied().flatten() != t16 {
                continue;
            }
            // the fast kernels' shared memory was sized at build for the types then resident (review D3)
            if fast && tile_smem(x.gu).max(tile_smem(x.dn)) > self.smem {
                continue;
            }
            let sz = al(x.gate.len()) + al(x.up.len()) + al(x.down.len());
            if off + sz > end {
                break;
            }
            let mut put = |b: &[u8], t: GType, rows: usize, k: usize| -> Result<u64> {
                let p = self.buf.ptr + off as u64;
                match &stage {
                    Some(st) => {
                        g.htod_sync(st.ptr, b)?;
                        repack(g, t, st.ptr, p, rows, k)?;
                    }
                    None => g.htod_sync(p, b)?,
                }
                off += al(b.len());
                Ok(p)
            };
            let (gp, up, dp) = (put(x.gate, x.gu, inter, dim)?, put(x.up, x.gu, inter, dim)?, put(x.down, x.dn, dim, inter)?);
            let sl = Slot { gate: gp, up, down: dp, gu: x.gu, dn: x.dn };
            self.write_entry(g, *l, *e, Some(&sl))?;
            self.slots.insert((*l, *e), sl);
            placed.push((*l, *e));
        }
        g.sync()?;
        drop(stage);
        Ok(placed)
    }

    /// true when the weights are in the fast-kernel layout
    pub fn is_fast(&self) -> bool {
        self.fast.is_some()
    }

    fn gemv(&self, g: &Gpu, ty: GType, w: u64, x: u64, y: u64, rows: usize, cols: usize) -> Result<()> {
        g.launch(
            self.k[gemv_name(ty)?],
            ((rows as u32).div_ceil(4), 1, 1),
            128,
            0,
            &[Arg::P(w), Arg::P(x), Arg::P(y), Arg::I(rows as i32), Arg::I(cols as i32), Arg::I(1), Arg::I(cols as i32), Arg::I(rows as i32)],
        )
    }

    /// Enqueue on g's stream: out (if `accumulate` is false it is zeroed first) += experts of layer `l`, input `x`
    /// (a device pointer on g).
    pub fn run(&self, g: &Gpu, l: usize, list: &[(usize, f32)], x: u64, out: u64) -> Result<()> {
        if self.fast.is_some() || std::env::var_os("DSX_MOE_DEVICE").is_some() {
            let sel: Vec<i32> = list.iter().map(|&(e, _)| e as i32).collect();
            let w: Vec<f32> = list.iter().map(|&(_, w)| w).collect();
            g.htod_sync(self.sel.ptr, &sel)?;
            g.htod_sync(self.wts.ptr, &w)?;
            return self.run_device(g, l, self.sel.ptr, self.wts.ptr, list.len(), x, out);
        }
        g.memset(out, self.dim * 4)?;
        for &(e, w) in list {
            let s = &self.slots[&(l, e)];
            self.gemv(g, s.gu, s.gate, x, self.tmp_g.ptr, self.inter, self.dim)?;
            self.gemv(g, s.gu, s.up, x, self.tmp_u.ptr, self.inter, self.dim)?;
            g.launch(
                self.k["swiglu_s"],
                ((self.inter as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[Arg::P(self.tmp_g.ptr), Arg::P(self.tmp_u.ptr), Arg::P(self.tmp_h.ptr), Arg::I(self.inter as i32), Arg::F(self.lim), Arg::F(w)],
            )?;
            self.gemv(g, s.dn, s.down, self.tmp_h.ptr, self.tmp_o.ptr, self.dim, self.inter)?;
            g.launch(self.k["add_inplace"], ((self.dim as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(out), Arg::P(self.tmp_o.ptr), Arg::I(self.dim as i32)])?;
        }
        Ok(())
    }
}

impl GpuExperts {
    /// Enqueue the resident picks of layer `l` (sel/wts device pointers, K picks) for one token: out = their
    /// weighted sum. Fast kernels when the store is repacked, else moe_gu / moe_down.
    pub fn run_device(&self, g: &Gpu, l: usize, sel: u64, wts: u64, k: usize, x: u64, out: u64) -> Result<()> {
        anyhow::ensure!(self.fast.is_some() || (self.rot >> l) & 1 == 0, "rotated experts need the repacked store (unset DSX_OLD_MOE)");
        if self.fast.is_some() {
            return self.run_device_fast(g, l, sel, wts, k, 1, x, out);
        }
        g.launch(
            self.k["moe_gu"],
            ((self.inter as u32).div_ceil(4), k as u32, 1),
            128,
            0,
            &[Arg::P(self.tab.ptr), Arg::I(l as i32), Arg::I(self.n_experts as i32), Arg::P(sel), Arg::P(wts), Arg::I(k as i32), Arg::P(self.buf.ptr), Arg::P(x), Arg::P(self.h.ptr), Arg::I(self.inter as i32), Arg::I(self.dim as i32), Arg::F(self.lim)],
        )?;
        g.launch(
            self.k["moe_down"],
            ((self.dim as u32).div_ceil(4), 1, 1),
            128,
            0,
            &[Arg::P(self.tab.ptr), Arg::I(l as i32), Arg::I(self.n_experts as i32), Arg::P(sel), Arg::I(k as i32), Arg::P(self.buf.ptr), Arg::P(self.h.ptr), Arg::P(out), Arg::I(self.inter as i32), Arg::I(self.dim as i32)],
        )
    }

    /// Override DSX_MOE_DP4A for A/B measurements on the same weights.
    pub fn set_moe_dp4a(&mut self, enabled: bool) {
        self.dp4a = enabled;
    }

    /// True when layer `l` on `T = 1` runs the dp4a `moe_gu_iq1s_t1` path (consuming unpermuted `xq` + per-32 `xs`).
    pub fn uses_gu_iq1_t1(&self, l: usize) -> bool {
        self.fast.is_some() && self.t16[l].is_none() && self.dp4a && KS == 2 && self.routed[l].gu_iq1
    }

    /// True when this store on `T = 1` can publish the dp4a `aux_pkt` (`quant_act_pub`) for aux GPUs in layer `l`.
    /// Covers layers where main GPU itself uses `moe_gu_iq1s_t1` or has no resident experts (`!seen`, so `plan[0] == 0`).
    pub fn can_emit_aux_pkt_t1(&self, l: usize) -> bool {
        self.fast.is_some()
            && self.t16[l].is_none()
            && self.dp4a
            && KS == 2
            && (self.routed[l].gu_iq1 || !self.routed[l].seen)
    }

    /// True when layer `l` on `T = 1` runs `moe_down_iq1s_t1` or `moe_down_iq2xxs_t1` (coalesced `float4` writeback).
    pub fn uses_down_dp4a_t1(&self, l: usize) -> bool {
        self.fast.is_some()
            && self.t16[l].is_none()
            && self.dp4a
            && KS == 2
            && (self.routed[l].down_iq1 || self.routed[l].down_iq2)
    }

    /// Enqueue T tokens' resident picks of layer `l` on the repacked store: sel/wts [T][K] and x [T][dim] device
    /// pointers, out [T][dim] = per token the weighted sum of its resident picks (0 if none). An expert picked by
    /// several tokens is read once. Four launches: quantize x (+ plan), gate/up, quantize h, down.
    #[allow(clippy::too_many_arguments)]
    pub fn run_device_fast(&self, g: &Gpu, l: usize, sel: u64, wts: u64, k: usize, t: usize, x: u64, out: u64) -> Result<()> {
        let Some(f) = self.fast.as_ref() else { bail!("expert store is not repacked (DSX_OLD_MOE)") };
        if t == 0 || t > MAXT || k == 0 || k > MAXK {
            bail!("run_device_fast: T = {t}, K = {k} (max {MAXT}, {MAXK})");
        }
        if let Some((kg, kd)) = self.t16[l] {
            return self.run_t16(g, l, sel, wts, k, t, x, out, kg, kd);
        }
        let dim = self.dim;
        let (tab, e) = (Arg::P(self.tab.ptr), Arg::I(self.n_experts as i32));
        let rot = ((self.rot >> l) & 1) as i32;
        // KS=2 is the reduction order implemented by routed_row.
        let r = if t == 1 && self.dp4a && KS == 2 { self.routed[l] } else { RoutedTypes::default() };
        // quant_act bit 1 skips the mma byte permutation for dp4a.
        g.launch(
            self.k["quant_act"],
            ((dim / 256) as u32, t as u32, 1),
            256,
            0,
            &[Arg::P(x), Arg::I(dim as i32), Arg::P(f.xq.ptr), Arg::P(f.xd.ptr), Arg::P(f.xs.ptr), Arg::P(sel), tab, Arg::I(l as i32), e, Arg::I(k as i32), Arg::I(t as i32), Arg::P(f.plan.ptr), Arg::I(rot | ((r.gu_iq1 as i32) << 1))],
        )?;
        self.run_after_quant_x(g, f, l, wts, k, t, f.xq.ptr, f.xd.ptr, f.xs.ptr, out, rot, r)
    }

    /// Match run_device_fast's quant_act layout. Raw and T16 kernels need x itself.
    pub(crate) fn peer_mode(&self, l: usize, t: usize) -> Option<i32> {
        (self.fast.is_some() && self.t16[l].is_none()).then(|| {
            ((self.rot >> l) & 1) as i32 | (((t == 1 && self.uses_gu_iq1_t1(l)) as i32) << 1)
        })
    }

    pub(crate) fn peer_plan(&self, g: &Gpu, kernel: Kernel, l: usize, k: usize, t: usize) -> Result<()> {
        if self.peer_mode(l, t).is_none() {
            return Ok(());
        }
        let f = self.fast.as_ref().unwrap();
        g.launch(kernel, (1, 1, 1), 128, 0, &[Arg::P(self.sel.ptr), Arg::P(self.tab.ptr),
            Arg::I(l as i32), Arg::I(self.n_experts as i32), Arg::I(k as i32), Arg::I(t as i32), Arg::P(f.plan.ptr)])
    }

    pub(crate) fn run_peer(&self, g: &Gpu, l: usize, k: usize, t: usize, base: u64) -> Result<()> {
        let mode = self.peer_mode(l, t);
        let p = crate::gpumodel::nvlink::Packet::new(self.dim, k, t, mode.is_none())?;
        let (wts, x) = (base + p.wts as u64, base + p.xq as u64);
        if let Some(rot) = mode {
            let r = if t == 1 && self.dp4a && KS == 2 { self.routed[l] } else { RoutedTypes::default() };
            self.run_after_quant_x(g, self.fast.as_ref().unwrap(), l, wts, k, t, x,
                base + p.xd as u64, base + p.xs as u64, self.out.ptr, rot & 1, r)
        } else if t == 1 {
            self.run_device(g, l, self.sel.ptr, wts, k, x, self.out.ptr)
        } else {
            self.run_device_fast(g, l, self.sel.ptr, wts, k, t, x, self.out.ptr)
        }
    }

    /// Main-GPU `T = 1` fast path (`DSX_AUX_FAST=1`): runs `quant_act_pub` (writing local VRAM and packed `aux_pkt`
    /// in `Xch`), raises `aux_route_flag = seq` immediately so aux GPUs run in parallel with main GPU's experts, then
    /// finishes gate/up, `quant_act(h)`, and down identically to `run_device_fast`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_device_pub_aux(
        &self,
        g: &Gpu,
        l: usize,
        sel: u64,
        wts: u64,
        k: usize,
        x: u64,
        out: u64,
        aux_pkt_dev: u64,
        aux_route_flag: u64,
        seq: u32,
    ) -> Result<()> {
        let Some(f) = self.fast.as_ref() else { bail!("expert store is not repacked (DSX_OLD_MOE)") };
        if k == 0 || k > MAXK {
            bail!("run_device_pub_aux: K = {k} (max {MAXK})");
        }
        anyhow::ensure!(self.can_emit_aux_pkt_t1(l), "run_device_pub_aux: layer {l} cannot emit dp4a aux_pkt");
        let dim = self.dim;
        let lay = crate::handoff::AuxPktLayout::new(dim);
        let (tab, e) = (Arg::P(self.tab.ptr), Arg::I(self.n_experts as i32));
        let rot = ((self.rot >> l) & 1) as i32;
        let r = self.routed[l];
        g.launch(
            self.k["quant_act_pub"],
            ((dim / 256) as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(x),
                Arg::I(dim as i32),
                Arg::P(f.xq.ptr),
                Arg::P(f.xd.ptr),
                Arg::P(f.xs.ptr),
                Arg::P(sel),
                Arg::P(wts),
                tab,
                Arg::I(l as i32),
                e,
                Arg::I(k as i32),
                Arg::P(f.plan.ptr),
                Arg::I(rot),
                Arg::P(aux_pkt_dev),
                Arg::I(lay.xd_off as i32),
                Arg::I(lay.xs_off as i32),
            ],
        )?;
        g.write_value(aux_route_flag, seq)?;
        self.run_after_quant_x(g, f, l, wts, k, 1, f.xq.ptr, f.xd.ptr, f.xs.ptr, out, rot, r)
    }

    /// Aux-GPU `T = 1` Option 2 ingest: zero-copy coalesced `ld.global.cv.v4.u32` copy of packed `aux_pkt` from mapped
    /// pinned `Xch` into `f.aux_in` (hot in L2) + resident expert `plan` build in one 256-thread launch.
    pub fn ingest_aux_pkt_zerocopy_t1(&self, g: &Gpu, l: usize, aux_pkt_dev: u64, k: usize) -> Result<()> {
        let Some(f) = self.fast.as_ref() else { bail!("expert store is not repacked (DSX_OLD_MOE)") };
        if k == 0 || k > MAXK {
            bail!("ingest_aux_pkt_zerocopy_t1: K = {k} (max {MAXK})");
        }
        let lay = crate::handoff::AuxPktLayout::new(self.dim);
        let n_vec4 = (lay.total_bytes / 16) as i32;
        g.launch(
            self.k["aux_ingest_plan"],
            (1, 1, 1),
            256,
            0,
            &[
                Arg::P(aux_pkt_dev),
                Arg::P(f.aux_in.ptr),
                Arg::I(n_vec4),
                Arg::P(self.tab.ptr),
                Arg::I(l as i32),
                Arg::I(self.n_experts as i32),
                Arg::I(k as i32),
                Arg::P(f.plan.ptr),
            ],
        )
    }

    /// Aux-GPU `T = 1` Option 1 ingest: single 5.5 KB `cuMemcpyHtoDAsync` into `f.aux_in` + plan-only `aux_ingest_plan`.
    pub fn ingest_aux_pkt_htod_t1(&self, g: &Gpu, l: usize, aux_pkt_host: &[u8], k: usize) -> Result<()> {
        let Some(f) = self.fast.as_ref() else { bail!("expert store is not repacked (DSX_OLD_MOE)") };
        if k == 0 || k > MAXK {
            bail!("ingest_aux_pkt_htod_t1: K = {k} (max {MAXK})");
        }
        g.htod(f.aux_in.ptr, aux_pkt_host)?;
        g.launch(
            self.k["aux_ingest_plan"],
            (1, 1, 1),
            256,
            0,
            &[
                Arg::P(f.aux_in.ptr),
                Arg::P(f.aux_in.ptr),
                Arg::I(0),
                Arg::P(self.tab.ptr),
                Arg::I(l as i32),
                Arg::I(self.n_experts as i32),
                Arg::I(k as i32),
                Arg::P(f.plan.ptr),
            ],
        )
    }

    /// Aux-GPU `T = 1` expert execution directly from `f.aux_in` (after `ingest_aux_pkt_*_t1`): skips `quant_act(x)`
    /// completely and runs `moe_gu_iq1s_t1`, `quant_act(h)`, and `moe_down_*_t1` into `out` (VRAM or mapped `Xch.y_aux`).
    pub fn run_device_from_aux_pkt_t1(&self, g: &Gpu, l: usize, k: usize, out: u64) -> Result<()> {
        let Some(f) = self.fast.as_ref() else { bail!("expert store is not repacked (DSX_OLD_MOE)") };
        anyhow::ensure!(self.uses_gu_iq1_t1(l), "run_device_from_aux_pkt_t1: layer {l} does not use dp4a gu_iq1");
        let lay = crate::handoff::AuxPktLayout::new(self.dim);
        let rot = ((self.rot >> l) & 1) as i32;
        let r = self.routed[l];
        self.run_after_quant_x(
            g,
            f,
            l,
            f.aux_in.ptr + lay.wts_off as u64,
            k,
            1,
            f.aux_in.ptr + lay.xq_off as u64,
            f.aux_in.ptr + lay.xd_off as u64,
            f.aux_in.ptr + lay.xs_off as u64,
            out,
            rot,
            r,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_after_quant_x(
        &self,
        g: &Gpu,
        f: &Fast,
        l: usize,
        wts: u64,
        k: usize,
        t: usize,
        xq: u64,
        xd: u64,
        xs: u64,
        out: u64,
        rot: i32,
        r: RoutedTypes,
    ) -> Result<()> {
        let (dim, inter) = (self.dim, self.inter);
        let (tab, e) = (Arg::P(self.tab.ptr), Arg::I(self.n_experts as i32));
        let down = r.down_iq1 || r.down_iq2;
        g.launch(
            self.k[if r.gu_iq1 { "moe_gu_iq1s_t1" } else { "moe_gu_fast" }],
            (
                (inter as u32).div_ceil(if r.gu_iq1 { 16 } else { 16 * ROWT }),
                if r.gu_iq1 { (t * k).min(2) as u32 } else { (t * k) as u32 },
                1,
            ),
            if r.gu_iq1 { 256 } else { 32 * KS },
            if r.gu_iq1 { 0 } else { self.smem },
            &[tab, Arg::I(l as i32), e, Arg::P(f.plan.ptr), Arg::P(wts), Arg::I(k as i32), Arg::P(self.buf.ptr), Arg::P(xq), Arg::P(xd), Arg::P(xs), Arg::P(f.h.ptr), Arg::I(inter as i32), Arg::I(dim as i32), Arg::F(self.lim)],
        )?;
        g.launch(
            self.k["quant_act"],
            ((inter / 256) as u32, (t * k) as u32, 1),
            256,
            0,
            &[Arg::P(f.h.ptr), Arg::I(inter as i32), Arg::P(f.hq.ptr), Arg::P(f.hd.ptr), Arg::P(f.hs.ptr), Arg::P(0), tab, Arg::I(0), e, Arg::I(0), Arg::I(0), Arg::P(if t == 1 { f.plan.ptr } else { 0 }), Arg::I(rot | ((down as i32) << 1))],
        )?;
        if down {
            if r.down_iq2 {
                return g.launch(
                    self.k["moe_down_iq2xxs_t1"],
                    ((dim as u32).div_ceil(32), 1, 1),
                    256,
                    0,
                    &[tab, Arg::I(l as i32), e, Arg::P(f.plan.ptr), Arg::P(self.buf.ptr), Arg::P(f.hq.ptr), Arg::P(f.hd.ptr), Arg::P(out), Arg::I(inter as i32), Arg::I(dim as i32)],
                );
            }
            return g.launch(
                self.k["moe_down_iq1s_t1"],
                ((dim as u32).div_ceil(32), 1, 1),
                256,
                0,
                &[tab, Arg::I(l as i32), e, Arg::P(f.plan.ptr), Arg::P(self.buf.ptr), Arg::P(f.hq.ptr), Arg::P(f.hd.ptr), Arg::P(f.hs.ptr), Arg::P(out), Arg::I(inter as i32), Arg::I(dim as i32)],
            );
        }
        g.launch(
            self.k["moe_down_fast"],
            ((dim as u32).div_ceil(16 * ROWT), (t * k) as u32, 1),
            32 * KS,
            self.smem,
            &[tab, Arg::I(l as i32), e, Arg::P(f.plan.ptr), Arg::I(k as i32), Arg::P(self.buf.ptr), Arg::P(f.hq.ptr), Arg::P(f.hd.ptr), Arg::P(f.hs.ptr), Arg::P(out), Arg::I(inter as i32), Arg::I(dim as i32), Arg::I(t as i32), Arg::P(f.part.ptr), Arg::P(f.cnt.ptr)],
        )
    }
}

impl GpuExperts {
    /// T16 layer (t16.cuh t16d_*): per pick, prepare x for gate and up, two GEMVs, swiglu, prepare h, the down
    /// GEMV, then each token's sum. Eight launches, no host round trip.
    #[allow(clippy::too_many_arguments)]
    fn run_t16(&self, g: &Gpu, l: usize, sel: u64, wts: u64, k: usize, t: usize, x: u64, out: u64, kg: usize, kd: usize) -> Result<()> {
        let b = self.t16b.as_ref().unwrap().ptrs();
        let chat = (2..=4).contains(&t) && t * k <= 32 && std::env::var("DSX_BATCH_DECODE").is_ok_and(|v| v == "1");
        self.run_t16_on(g, l, sel, wts, k, t, x, out, kg, kd, &b, self.t16_split, chat)
    }

    /// whether layer `l`'s experts here are T16 (run_t16_ext applies)
    pub fn is_t16_layer(&self, l: usize) -> bool {
        self.t16.get(l).is_some_and(|v| v.is_some())
    }

    /// The T16 decode kernels over `t` tokens x `k` picks with any t, on scratch carved from `scratch`
    /// (T16Ptrs::bytes(t * k, ..) bytes): every pick whose expert is resident here, out [t][dim] = each token's sum
    /// (written, not added; 0 for tokens without one). Prefill uses it for resident experts with few tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn run_t16_ext(&self, g: &Gpu, l: usize, sel: u64, wts: u64, k: usize, t: usize, x: u64, out: u64, scratch: u64) -> Result<()> {
        let Some((kg, kd)) = self.t16[l] else { bail!("run_t16_ext: layer {l} is not T16") };
        let b = T16Ptrs::carve(scratch, t * k, self.dim, self.inter);
        self.run_t16_on(g, l, sel, wts, k, t, x, out, kg, kd, &b, (T16_SGU, T16_SD), false)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_t16_on(&self, g: &Gpu, l: usize, sel: u64, wts: u64, k: usize, t: usize, x: u64, out: u64, kg: usize, kd: usize, b: &T16Ptrs, (sgu, sd): (usize, usize), chat: bool) -> Result<()> {
        let (dim, inter, picks) = (self.dim, self.inter, t * k);
        let (tab, base, e) = (Arg::P(self.tab.ptr), Arg::P(self.buf.ptr), Arg::I(self.n_experts as i32));
        let (li, ki, ti) = (Arg::I(l as i32), Arg::I(k as i32), Arg::I(t as i32));
        let blocks = |warps: usize| ((warps as u32).div_ceil(4), 1, 1);
        // DSX_T16_GEMV=0: the GEMV before cp.async staging (same launch and output bits; for A/Bs). SM70 has no
        // cp.async: there the plain kernel is picked by the device arch at run time (the env still overrides).
        let old = g.is_pre_sm80() || std::env::var("DSX_T16_GEMV").is_ok_and(|v| v == "0");
        let gemv = |k2: usize| self.k[if chat { ["t16d_chat_3", "t16d_chat_4", "t16d_chat_5"] } else if old { ["t16d_gemv0_3", "t16d_gemv0_4", "t16d_gemv0_5"] } else { ["t16d_gemv_3", "t16d_gemv_4", "t16d_gemv_5"] }[k2 - 3]];
        for (role, xp, xd, xs) in [(0, b.xpg, b.xdg, b.xsg), (1, b.xpu, b.xdu, b.xsu)] {
            g.launch(self.k["t16d_prep"], blocks(picks * dim / 256), 128, 0, &[Arg::P(x), Arg::I(0), Arg::P(sel), tab, base, li, e, ki, ti, Arg::I(role), Arg::I(dim as i32), Arg::I(inter as i32), Arg::I(kg as i32), Arg::P(xp), Arg::P(xd), Arg::P(xs)])?;
        }
        for (role, xp, xd, xs, part) in [(0, b.xpg, b.xdg, b.xsg, b.pg), (1, b.xpu, b.xdu, b.xsu, b.pu)] {
            g.launch(gemv(kg), blocks(picks * inter / 32 * sgu), 128, 0, &[Arg::P(xp), Arg::P(xd), Arg::P(xs), Arg::P(sel), tab, base, li, e, ki, ti, Arg::I(role), Arg::I(dim as i32), Arg::I(inter as i32), Arg::I(sgu as i32), Arg::P(part)])?;
        }
        g.launch(self.k["t16d_post_gu"], blocks(picks * inter / 128), 128, 0, &[Arg::P(b.pg), Arg::P(b.pu), Arg::I(sgu as i32), Arg::P(sel), Arg::P(wts), tab, base, li, e, ki, ti, Arg::I(dim as i32), Arg::I(inter as i32), Arg::I(kg as i32), Arg::F(self.lim), Arg::P(b.h)])?;
        g.launch(self.k["t16d_prep"], blocks(picks * inter / 256), 128, 0, &[Arg::P(b.h), Arg::I(1), Arg::P(sel), tab, base, li, e, ki, ti, Arg::I(2), Arg::I(inter as i32), Arg::I(dim as i32), Arg::I(kd as i32), Arg::P(b.xpd), Arg::P(b.xdd), Arg::P(b.xsd)])?;
        g.launch(gemv(kd), blocks(picks * dim / 32 * sd), 128, 0, &[Arg::P(b.xpd), Arg::P(b.xdd), Arg::P(b.xsd), Arg::P(sel), tab, base, li, e, ki, ti, Arg::I(2), Arg::I(inter as i32), Arg::I(dim as i32), Arg::I(sd as i32), Arg::P(b.pd)])?;
        g.launch(self.k["t16d_post_down"], blocks(t * dim / 128), 128, 0, &[Arg::P(b.pd), Arg::I(sd as i32), Arg::P(sel), tab, base, li, e, ki, ti, Arg::I(inter as i32), Arg::I(dim as i32), Arg::I(kd as i32), Arg::P(out)])
    }
}

/// Spread experts over the stores (`caps[i]` bytes each), hottest first (a ranking from routing statistics when
/// given, else layer-major round robin from expert 0). Stores with a lower `group` fill first (static stores before
/// adaptive ones, which reshuffle at run time anyway); within a group each expert goes to the least-filled store
/// that has room, so the hot experts, and the decode work, spread evenly over GPUs that run in parallel.
pub fn place(m: &Model, rank: Option<&[(usize, usize)]>, caps: &[usize], group: &[u8]) -> Vec<Vec<(usize, usize)>> {
    let c = &m.cfg;
    let order: Vec<(usize, usize)> = match rank {
        Some(r) => r.to_vec(),
        None => (0..c.n_experts).flat_map(|e| (0..c.n_layers).map(move |l| (l, e))).collect(),
    };
    let size = |l: usize, e: usize| {
        let x = &m.layers[l].experts[e];
        x.gate.bytes().len() + x.up.bytes().len() + x.down.bytes().len()
    };
    let mut out = vec![vec![]; caps.len()];
    for ((l, e), st) in order.iter().zip(assign(order.iter().map(|&(l, e)| size(l, e)), caps, group)) {
        if let Some(i) = st {
            out[i].push((*l, *e));
        }
    }
    out
}

/// place's fill rule on sizes: the store each item goes to (None = no room anywhere)
fn assign(sizes: impl Iterator<Item = usize>, caps: &[usize], group: &[u8]) -> Vec<Option<usize>> {
    let mut used = vec![0usize; caps.len()];
    sizes
        .map(|s| {
            let fill = |i: usize| used[i] as f64 / caps[i] as f64;
            let pick = (0..caps.len()).filter(|&i| used[i] + s <= caps[i]).min_by(|&i, &j| group[i].cmp(&group[j]).then(fill(i).total_cmp(&fill(j))));
            if let Some(i) = pick {
                used[i] += s;
            }
            pick
        })
        .collect()
}

#[cfg(test)]
mod place_tests {
    #[test]
    fn static_first_then_balanced() {
        // two static aux stores of 2 and one adaptive main store of 3; 8 unit experts, the last one has no room
        let o = super::assign([1usize; 8].into_iter(), &[2, 2, 3], &[0, 0, 1]);
        assert_eq!(o, vec![Some(0), Some(1), Some(0), Some(1), Some(2), Some(2), Some(2), None]);
    }

    #[test]
    fn two_store_order_unchanged() {
        // the old two-store rule: GPU1 (static) first, GPU0 takes what does not fit, smaller ones still go to GPU1
        let o = super::assign([3usize, 3, 1].into_iter(), &[4, 10], &[0, 1]);
        assert_eq!(o, vec![Some(0), Some(1), Some(0)]);
    }
}

/// Experts copied out of the mmapped file into one hugepage-backed, CUDA-registered host buffer: the CPU reads them
/// at RAM speed and prefill DMAs them to GPU0 at full PCIe speed (24.7 GB/s on .102 vs 13 from 4 KB pages).
pub struct Arena {
    pub buf: crate::gpu::HostBuf,
    /// (layer, expert) -> (gate, up, down) byte ranges in buf; `replace` changes it while the server is idle
    slots: std::sync::RwLock<HashMap<(usize, usize), [(usize, usize); 3]>>,
    pub bytes: usize,
}

const DIO_ALIGN: usize = 4096;

/// A page-aligned heap buffer (O_DIRECT needs aligned destinations).
struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for AlignedBuf {}

impl AlignedBuf {
    fn new(len: usize) -> AlignedBuf {
        let len = len.div_ceil(DIO_ALIGN) * DIO_ALIGN;
        let ptr = unsafe { std::alloc::alloc(std::alloc::Layout::from_size_align(len, DIO_ALIGN).unwrap()) };
        assert!(!ptr.is_null(), "alloc of {len} bytes failed");
        AlignedBuf { ptr, len }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.ptr, std::alloc::Layout::from_size_align(self.len, DIO_ALIGN).unwrap()) };
    }
}

/// Reads byte ranges of a mapped GGUF with O_DIRECT, bypassing the page cache: the range (a slice of one of the
/// file's mmaps) is widened to 4 KiB boundaries, read into a bounce buffer and copied out.
struct DirectReader {
    files: Vec<(usize, usize, std::fs::File)>, // (map start, map len, file opened with O_DIRECT)
}

impl DirectReader {
    fn open(g: &crate::gguf::Gguf) -> Result<DirectReader> {
        #[cfg(unix)]
        use std::os::unix::fs::OpenOptionsExt;
        #[cfg(unix)]
        const O_DIRECT: i32 = 0o40000; // x86_64 Linux
        // Windows: FILE_FLAG_NO_BUFFERING, the same contract (sector-aligned offsets, lengths and buffers; 4 KiB covers
        // 512 B and 4 KiB sectors)
        #[cfg(windows)]
        use std::os::windows::fs::OpenOptionsExt;
        #[cfg(windows)]
        const O_DIRECT: u32 = 0x2000_0000;
        let mut files = vec![];
        for (p, map) in g.paths.iter().zip(&g.maps) {
            let f = std::fs::OpenOptions::new().read(true).custom_flags(O_DIRECT).open(p)?;
            files.push((map.as_ptr() as usize, map.len(), f));
        }
        Ok(DirectReader { files })
    }

    fn read(&self, src: &[u8], dst: &mut [u8], bounce: &mut AlignedBuf) -> std::io::Result<()> {
        #[cfg(unix)]
        use std::os::unix::fs::FileExt;
        // seek_read passes the offset in an OVERLAPPED, so threads sharing the handle do not race on a file position
        #[cfg(windows)]
        use std::os::windows::fs::FileExt;
        let p = src.as_ptr() as usize;
        let Some((start, len, f)) = self.files.iter().find(|(s, n, _)| p >= *s && p + src.len() <= s + n) else {
            return Err(std::io::Error::other("range not in the model's files"));
        };
        let off = p - start;
        let a0 = off / DIO_ALIGN * DIO_ALIGN;
        let a1 = ((off + src.len()).div_ceil(DIO_ALIGN) * DIO_ALIGN).min(len.div_ceil(DIO_ALIGN) * DIO_ALIGN);
        assert!(a1 - a0 <= bounce.len);
        let b = unsafe { std::slice::from_raw_parts_mut(bounce.ptr, a1 - a0) };
        let mut done = 0;
        while done < off + src.len() - a0 {
            #[cfg(unix)]
            let n = f.read_at(&mut b[done..], (a0 + done) as u64)?;
            #[cfg(windows)]
            let n = f.seek_read(&mut b[done..], (a0 + done) as u64)?;
            if n == 0 {
                return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof));
            }
            done += n;
        }
        dst.copy_from_slice(&b[off - a0..off - a0 + src.len()]);
        Ok(())
    }
}

impl Arena {
    /// Copy `which` experts (in that order) until `cap` bytes; returns the arena and the experts that did not fit.
    pub fn new(m: &Model, which: &[(usize, usize)], cap: usize) -> Result<(Arena, Vec<(usize, usize)>)> {
        let size = |l: usize, e: usize| {
            let x = &m.layers[l].experts[e];
            x.gate.bytes().len() + x.up.bytes().len() + x.down.bytes().len()
        };
        let mut take = vec![];
        let mut rest = vec![];
        let mut tot = 0usize;
        let piece = crate::gpu::HostBuf::PIECE;
        for &(l, e) in which {
            let s = size(l, e);
            // no expert crosses a registration piece of the buffer (copies of it would fail)
            let off = if tot / piece != (tot + s - 1) / piece { (tot / piece + 1) * piece } else { tot };
            if off + s <= cap {
                take.push((l, e, off));
                tot = off + s;
            } else {
                rest.push((l, e));
            }
        }
        let t0 = std::time::Instant::now();
        // DSX_ARENA_PIN_GB=N: pin only the first N GB (the hottest experts; `which` is in rank order), the rest stays
        // ordinary RAM (see HostBuf::new_capped); default: pin all of it
        let pin_max = std::env::var("DSX_ARENA_PIN_GB").ok().and_then(|v| v.parse::<f64>().ok())
            .map_or(usize::MAX, |g| (g * (1u64 << 30) as f64) as usize);
        let buf = crate::gpu::HostBuf::new_capped(tot.max(1), pin_max)?;
        eprintln!("arena: {:.1} GB allocated, {:.1} GB of it pinned, in {:.1} s", tot as f64 / 1e9,
                  buf.pinned_bytes() as f64 / 1e9, t0.elapsed().as_secs_f64());
        let base = buf.host_ptr() as usize;
        let mut slots = HashMap::new();
        for &(l, e, off) in &take {
            let x = &m.layers[l].experts[e];
            let (a, b, c) = (x.gate.bytes().len(), x.up.bytes().len(), x.down.bytes().len());
            slots.insert((l, e), [(off, a), (off + a, b), (off + a + b, c)]);
        }
        // O_DIRECT reads from the GGUF files: 5.9 GB/s on .102's NVMe for expert-sized pieces vs 3.9-4.6 through the
        // mmap, and no page cache to reclaim while the arena fills most of the server's memory cgroup (the mmap copy
        // ran at ~1 GB/s there: 107 GB in 76-121 s). Falls back to the mmap copy (e.g. a file system without O_DIRECT).
        let direct = match &m.src {
            crate::model::Source::Gguf(g) => DirectReader::open(g).ok(),
            _ => None,
        };
        use rayon::prelude::*;
        let max_mat = take.iter().map(|&(l, e, _)| size(l, e)).max().unwrap_or(0);
        let failed = std::sync::atomic::AtomicBool::new(false);
        // one set of handles per thread: on Windows threads sharing one unbuffered handle serialize (16 threads, 3 MiB
        // reads: 4.7 GB/s shared vs 7.4 GB/s one handle each)
        let reopen = || match &m.src {
            crate::model::Source::Gguf(g) if direct.is_some() => DirectReader::open(g).ok(),
            _ => None,
        };
        take.par_iter().for_each_init(
            || (AlignedBuf::new(max_mat + 2 * DIO_ALIGN), reopen()),
            |(bounce, direct), &(l, e, off)| {
                let x = &m.layers[l].experts[e];
                let mut o = off;
                for mm in [&x.gate, &x.up, &x.down] {
                    let src = mm.bytes();
                    let dst = unsafe { std::slice::from_raw_parts_mut((base + o) as *mut u8, src.len()) };
                    if !direct.as_ref().is_some_and(|d| d.read(src, dst, bounce).is_ok()) {
                        failed.store(true, std::sync::atomic::Ordering::Relaxed);
                        dst.copy_from_slice(src);
                    }
                    o += src.len();
                }
            },
        );
        if direct.is_none() || failed.into_inner() {
            eprintln!("arena: O_DIRECT reads unavailable for some experts, copied them through the mmap");
        }
        if std::env::var_os("DSX_ARENA_VERIFY").is_some() {
            // compare every arena byte with the mmap (slow: reads the experts again through the page cache)
            let bad = take.par_iter().filter(|&&(l, e, off)| {
                let x = &m.layers[l].experts[e];
                let mut o = off;
                [&x.gate, &x.up, &x.down].iter().any(|mm| {
                    let src = mm.bytes();
                    let d = unsafe { std::slice::from_raw_parts((base + o) as *const u8, src.len()) };
                    o += src.len();
                    d != src
                })
            }).count();
            eprintln!("arena verify: {bad} of {} experts differ from the file", take.len());
        }
        Ok((Arena { buf, slots: std::sync::RwLock::new(slots), bytes: tot }, rest))
    }

    pub fn get(&self, l: usize, e: usize) -> Option<[&[u8]; 3]> {
        let s = *self.slots.read().unwrap().get(&(l, e))?;
        let b = self.buf.as_slice::<u8>();
        Some([&b[s[0].0..s[0].0 + s[0].1], &b[s[1].0..s[1].0 + s[1].1], &b[s[2].0..s[2].0 + s[2].1]])
    }

    /// Hand expert (l, e)'s bytes to `f` while `replace` is kept out (a reader on another thread than the engine's, e.g.
    /// automatic tiering copying an expert ahead of a move, sees either the old or the new expert, never a mix).
    /// False when the arena does not hold it.
    pub fn read_locked(&self, l: usize, e: usize, f: &mut dyn FnMut([&[u8]; 3])) -> bool {
        let slots = self.slots.read().unwrap();
        let Some(s) = slots.get(&(l, e)) else { return false };
        let b = self.buf.as_slice::<u8>();
        f([&b[s[0].0..s[0].0 + s[0].1], &b[s[1].0..s[1].0 + s[1].1], &b[s[2].0..s[2].0 + s[2].1]]);
        true
    }

    /// (expert, bytes) of every expert held
    pub fn sizes(&self) -> Vec<((usize, usize), usize)> {
        self.slots.read().unwrap().iter().map(|(k, r)| (*k, r.iter().map(|x| x.1).sum())).collect()
    }

    /// experts held
    pub fn len(&self) -> usize {
        self.slots.read().unwrap().len()
    }

    /// Put `new`'s bytes (gate, up, down) into the place of `victim`, whose three ranges must have the same lengths;
    /// false (and nothing changed) otherwise. `get` hands out slices without a lock, so the caller must be the only
    /// user of the arena while this runs: the engine thread, with no pass running, no copy from the arena in flight
    /// and the CPU worker idle (automatic tiering does it in pauses, tier.rs).
    pub fn replace(&self, victim: (usize, usize), new: (usize, usize), parts: [&[u8]; 3]) -> bool {
        let mut slots = self.slots.write().unwrap();
        let Some(&r) = slots.get(&victim) else { return false };
        if slots.contains_key(&new) || (0..3).any(|k| r[k].1 != parts[k].len()) {
            return false;
        }
        for k in 0..3 {
            // the buffer is ours to write: no reader per the contract above
            unsafe { std::ptr::copy_nonoverlapping(parts[k].as_ptr(), self.buf.host_ptr().add(r[k].0), r[k].1) };
        }
        slots.remove(&victim);
        slots.insert(new, r);
        true
    }
}

#[cfg(test)]
mod t16_split_tests {
    use super::{T16_SD, T16_SGU, T16Split, t16_split};

    #[test]
    fn defaults_and_overrides() {
        assert_eq!(t16_split(86, None).unwrap(), T16Split::Fixed(3, 1));
        assert_eq!(t16_split(80, None).unwrap(), T16Split::Fixed(T16_SGU, T16_SD));
        assert_eq!(t16_split(120, None).unwrap(), T16Split::Fixed(T16_SGU, T16_SD));
        // 0 restores main's split on every GPU
        assert_eq!(t16_split(86, Some("0")).unwrap(), T16Split::Fixed(T16_SGU, T16_SD));
        assert_eq!(t16_split(86, Some(" 5, 2 ")).unwrap(), T16Split::Fixed(5, 2));
        assert_eq!(t16_split(80, Some("auto")).unwrap(), T16Split::Auto);
        for bad in ["4", "0,3", "11,3", "4,10", "a,b", "4,3,2"] {
            assert!(t16_split(86, Some(bad)).is_err(), "{bad}");
        }
    }
}

#[cfg(test)]
mod swap_containment_tests {
    use super::{Slot, SwapMachine, SwapOps};
    use crate::gguf::GType;
    use anyhow::Result;
    use std::collections::HashMap;

    #[derive(Default)]
    struct FaultOps {
        htod_calls: usize,
        fail_htod_at: Option<usize>,
        fail_htod_oom: bool,
        fail_write_entry_at: Option<usize>,
        write_entry_calls: usize,
        fail_repack_at: Option<usize>,
        repack_calls: usize,
        fail_record_side: bool,
        fail_side_sync: bool,
        side_sync_calls: usize,
        done_ready: bool,
    }

    impl SwapOps<usize> for FaultOps {
        fn record(&mut self, _e: usize, side: bool) -> Result<()> {
            if side && self.fail_record_side {
                anyhow::bail!("cuEventRecord(side): CUDA error");
            }
            Ok(())
        }

        fn wait(&mut self, _e: usize, _side: bool) -> Result<()> {
            Ok(())
        }

        fn htod_side(&mut self, _dst: u64, _src: &[u8]) -> Result<()> {
            self.htod_calls += 1;
            if self.fail_htod_at == Some(self.htod_calls) {
                let err = anyhow::anyhow!("cuMemcpyHtoDAsync: injected failure");
                return Err(if self.fail_htod_oom { crate::gpu::for_no_memory(err) } else { err });
            }
            Ok(())
        }

        fn write_entry(&mut self, _l: usize, _e: usize, _sl: Option<&Slot>) -> Result<()> {
            self.write_entry_calls += 1;
            if self.fail_write_entry_at == Some(self.write_entry_calls) {
                anyhow::bail!("cuMemcpyHtoDAsync(table): injected failure");
            }
            Ok(())
        }

        fn repack_side(&mut self, _ty: GType, _src: u64, _dst: u64, _rows: usize, _k: usize) -> Result<()> {
            self.repack_calls += 1;
            if self.fail_repack_at == Some(self.repack_calls) {
                anyhow::bail!("cuLaunchKernel(repack): injected failure");
            }
            Ok(())
        }

        fn side_sync(&mut self) -> Result<()> {
            self.side_sync_calls += 1;
            if self.fail_side_sync {
                anyhow::bail!("cuStreamSynchronize(side): injected failure");
            }
            Ok(())
        }

        fn done(&mut self, _e: usize) -> Result<bool> {
            Ok(self.done_ready)
        }
    }

    fn sample_slot(base: u64) -> Slot {
        Slot { gate: base, up: base + 64, down: base + 128, gu: GType::Q2_0, dn: GType::Q2_0 }
    }

    #[test]
    fn b5_r1_begin_swap_syncs_side_stream_on_error_and_quarantines_when_sync_fails() {
        let raw = [&[1u8; 8][..], &[2u8; 8][..], &[3u8; 8][..]];

        // Case 1: htod_side #1 submits side DMA, #2 fails with OOM, cleanup side_sync() SUCCEEDS.
        let mut slots = HashMap::from([((0, 0), sample_slot(0x1000))]);
        let mut m = SwapMachine::new(vec![(0x2000, 128, 1)], 0);
        let mut ops = FaultOps { fail_htod_at: Some(2), fail_htod_oom: true, ..Default::default() };
        let se = m.begin_swap(&mut slots, &mut ops, 16, 16, (0, 0), (0, 1), raw).unwrap_err();
        assert!(se.side_submitted);
        assert_eq!(se.evicted_victim, None);
        assert_eq!(ops.side_sync_calls, 1, "cleanup must synchronize side stream after DMA submission");
        assert!(!se.must_quarantine_source, "verified side_sync allows caller to release pinned source");
        assert!(!se.fatal_poison, "pre-eviction OOM with verified side_sync stays recoverable");
        assert!(!m.is_side_dirty());
        assert!(!m.is_poisoned());
        assert_eq!(m.swap_room(), 1, "staging slot returned after verified side_sync");
        assert!(slots.contains_key(&(0, 0)), "victim remains GPU-resident on pre-eviction error");

        // Case 2: htod_side #1 submits side DMA, #2 fails, AND cleanup side_sync() FAILS.
        let mut slots2 = HashMap::from([((0, 0), sample_slot(0x1000))]);
        let mut m2 = SwapMachine::new(vec![(0x2000, 128, 1)], 0);
        let mut ops2 = FaultOps { fail_htod_at: Some(2), fail_side_sync: true, ..Default::default() };
        let se2 = m2.begin_swap(&mut slots2, &mut ops2, 16, 16, (0, 0), (0, 1), raw).unwrap_err();
        assert!(se2.side_submitted);
        assert_eq!(ops2.side_sync_calls, 1);
        assert!(se2.must_quarantine_source, "failed side_sync MUST quarantine pinned source");
        assert!(se2.fatal_poison, "failed side_sync MUST latch fatal poison");
        assert!(m2.is_side_dirty());
        assert!(m2.is_poisoned());
        assert_eq!(m2.swap_room(), 0, "staging slot must NOT be recycled after failed side_sync");

        // Case 3: Phase 1 succeeds (all 3 htod_side submitted), table write_entry(None) fails.
        let mut slots3 = HashMap::from([((0, 0), sample_slot(0x1000))]);
        let mut m3 = SwapMachine::new(vec![(0x2000, 128, 1)], 0);
        let mut ops3 = FaultOps { fail_write_entry_at: Some(1), fail_side_sync: true, ..Default::default() };
        let se3 = m3.begin_swap(&mut slots3, &mut ops3, 16, 16, (0, 0), (0, 1), raw).unwrap_err();
        assert!(se3.side_submitted);
        assert_eq!(se3.evicted_victim, None);
        assert_eq!(ops3.side_sync_calls, 1, "write_entry failure after Phase 1 must sync side stream");
        assert!(se3.must_quarantine_source);
        assert!(se3.fatal_poison);
    }

    #[test]
    fn b4_b5_r2_cancel_swap_removes_pending_even_when_side_sync_fails() {
        let raw = [&[1u8; 8][..], &[2u8; 8][..], &[3u8; 8][..]];
        let mut slots = HashMap::from([((0, 0), sample_slot(0x1000))]);
        let mut m = SwapMachine::new(vec![(0x2000, 128, 1)], 0);
        let mut ops = FaultOps { done_ready: true, ..Default::default() };
        assert!(m.begin_swap(&mut slots, &mut ops, 16, 16, (0, 0), (0, 1), raw).unwrap());
        assert!(m.is_pending(0, 1));
        assert!(m.is_side_dirty());

        // Inject side_sync failure during cancel_swap: Pending entry MUST still be removed!
        ops.fail_side_sync = true;
        let err = m.cancel_swap(&mut ops, (0, 1));
        assert!(err.is_err());
        assert!(!m.is_pending(0, 1), "Pending entry must be removed even when side_sync fails");
        assert!(m.is_poisoned());
        assert!(m.is_side_dirty());
        assert_eq!(m.swap_room(), 0);

        // Even if side_sync later succeeds, commit_ready_detailed must NEVER commit (0, 1).
        ops.fail_side_sync = false;
        let cr = m.commit_ready_detailed(&mut slots, &mut ops, false);
        assert!(cr.committed.is_empty());
        assert!(cr.err.is_some());
        assert!(!slots.contains_key(&(0, 1)), "cancelled expert must never become resident");
    }

    #[test]
    fn b4_b5_r2_untracked_post_eviction_side_dirty_forces_sync_on_commit_ready_all() {
        let raw = [&[1u8; 8][..], &[2u8; 8][..], &[3u8; 8][..]];
        let mut slots = HashMap::from([((0, 0), sample_slot(0x1000))]);
        let mut m = SwapMachine::new(vec![(0x2000, 128, 1)], 0);
        let mut ops = FaultOps {
            fail_record_side: true,
            fail_side_sync: true,
            ..Default::default()
        };

        // Repacks launch on side stream after eviction, then record(ev, true) fails and cleanup sync fails:
        // there is NO Pending entry, yet side-stream work is still unsynchronized (`side_dirty == true`).
        let se = m.begin_swap(&mut slots, &mut ops, 16, 16, (0, 0), (0, 1), raw).unwrap_err();
        assert_eq!(se.evicted_victim, Some((0, 0)));
        assert!(se.must_quarantine_source);
        assert!(se.fatal_poison);
        assert!(!m.is_pending(0, 1), "no Pending record was created");
        assert!(m.is_side_dirty(), "side_dirty must stay true until a verified side_sync");
        assert!(m.can_release_chunk().is_err(), "chunk release must refuse while side_dirty is true");

        // Even with empty `pending`, `commit_ready_detailed(all = true)` MUST call `side_sync()`!
        let syncs_before = ops.side_sync_calls;
        ops.fail_side_sync = false;
        let cr = m.commit_ready_detailed(&mut slots, &mut ops, true);
        assert_eq!(ops.side_sync_calls, syncs_before + 1, "commit_ready(all=true) must sync when side_dirty is true even with empty pending");
        assert!(!m.is_side_dirty(), "verified side_sync clears side_dirty");
        assert!(cr.committed.is_empty());
        assert!(cr.err.is_some(), "poisoned swapper still reports fatal error");
    }

    #[test]
    fn b4_b5_r2_commit_ready_detailed_preserves_partial_commits_and_error() {
        let raw = [&[1u8; 8][..], &[2u8; 8][..], &[3u8; 8][..]];
        let mut slots = HashMap::from([
            ((0, 0), sample_slot(0x1000)),
            ((0, 1), sample_slot(0x1200)),
        ]);
        let mut m = SwapMachine::new(vec![(0x2000, 128, 1), (0x2100, 128, 2)], 0);
        let mut ops = FaultOps { done_ready: true, ..Default::default() };
        assert!(m.begin_swap(&mut slots, &mut ops, 16, 16, (0, 0), (0, 2), raw).unwrap());
        assert!(m.begin_swap(&mut slots, &mut ops, 16, 16, (0, 1), (0, 3), raw).unwrap());
        // write_entry_calls is 2 so far (2 evictions); fail on the 4th write_entry (2nd commit).
        ops.fail_write_entry_at = Some(4);
        let cr = m.commit_ready_detailed(&mut slots, &mut ops, false);
        assert_eq!(cr.committed.len(), 1, "first committed expert must still be reported");
        assert!(cr.err.is_some(), "second commit's error must NOT be swallowed");
        assert!(m.is_poisoned());
    }
}
