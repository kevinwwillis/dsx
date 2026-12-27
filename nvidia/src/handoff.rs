//! Per-layer expert handoff through mapped host memory, with no host round trips inside a token.
//!
//! GPU0 publishes each layer's picks and expert input (`publish_route`) and raises `route`. The CPU worker thread
//! (spinning while active) computes the RAM-resident experts and raises `cpu`. Each aux GPU's stream waits on `route`
//! (cuStreamWaitValue32), runs its resident experts and raises its own flag (`aux_flag`). GPU0 waits on all of them
//! and adds everything (`combine_experts`). Flags are sequence numbers: token k, visit v -> k * visits + v + 1 (a visit is
//! a layer, or with the loop adapter a layer on one pass).

use crate::cpu::moe::{CpuMoe, ExpertW};
use crate::cpu::pool::{Pool, pin_to, topology};
use crate::gpu::HostBuf;
use crate::model::Model;
use anyhow::Result;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub const ROUTE: usize = 0;
pub const CPU: usize = 64;
/// aux GPU 0's flag; further aux GPUs use the free lines between WTS and X (`aux_flag`)
pub const GPU1: usize = 128;
pub const NTOK: usize = 192;
pub const SEL: usize = 256;
pub const WTS: usize = 512;
pub const X: usize = 1024;
/// tokens per handoff (verify batches)
pub const MAXT: usize = 8;
/// aux GPUs the exchange has flags and result slots for
pub const MAX_AUX: usize = 5;

/// flag offset of aux GPU `i`
pub fn aux_flag(i: usize) -> usize {
    assert!(i < MAX_AUX);
    if i == 0 { GPU1 } else { 768 + 64 * (i - 1) }
}

/// result slot offset of aux GPU `i` ([MAXT][dim] f32; combine_experts reads the same layout)
pub fn aux_y(i: usize, dim: usize) -> usize {
    X + (64 + 32 * i) * dim
}

/// DSX_DEFER: the CPU's deferred results alternate between two slots by layer (even layers here, odd in y_cpu3), after
/// the aux slots; y_cpu keeps the CPU's immediate experts
pub fn y_cpu2(dim: usize) -> usize {
    aux_y(MAX_AUX, dim)
}
pub fn y_cpu3(dim: usize) -> usize {
    y_cpu2(dim) + MAXT * 4 * dim
}

/// DSX_AUX_FAST: contiguous 64B-aligned single-token (`T = 1`) packed input packet for aux GPUs
/// (`sel + wts + xq + xd + xs`), written directly by main GPU's `quant_act_pub` into mapped pinned `Xch`.
pub fn aux_pkt(dim: usize) -> usize {
    (y_cpu3(dim) + MAXT * 4 * dim).next_multiple_of(64)
}

/// Byte offsets and total size (64B-aligned) of the `T = 1` packed aux-GPU input packet inside `Xch`.
/// Layout (`K <= 8`, `dim % 256 == 0` for fast expert kernels):
///   [0 .. 32)                  : sel [8] i32
///   [32 .. 64)                 : wts [8] f32
///   [64 .. 64 + dim)           : xq  [dim] i8 (unpermuted dp4a layout)
///   [xd_off .. xd_off + xd_b)  : xd  [dim / 256] f32
///   [xs_off .. xs_off + xs_b)  : xs  [dim / 32] i16 (per-32 activation sums)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuxPktLayout {
    pub sel_off: usize,
    pub wts_off: usize,
    pub xq_off: usize,
    pub xd_off: usize,
    pub xs_off: usize,
    pub total_bytes: usize,
}

impl AuxPktLayout {
    pub const fn new(dim: usize) -> Self {
        let sel_off = 0;
        let wts_off = 32;
        let xq_off = 64;
        let xd_off = (xq_off + dim).next_multiple_of(64);
        let xd_bytes = (dim / 256) * 4;
        let xs_off = (xd_off + xd_bytes).next_multiple_of(64);
        let xs_bytes = (dim / 32) * 2;
        let total_bytes = (xs_off + xs_bytes).next_multiple_of(64);
        Self { sel_off, wts_off, xq_off, xd_off, xs_off, total_bytes }
    }
}

/// DSX_AUX_FAST: main GPU raises this to `seq` once `quant_act_pub` has written the packed `aux_pkt` to `Xch`.
pub const AUX_ROUTE: usize = DIAG - 192;

/// DSX_DEFER: the CPU raises this to a layer's sequence number when its deferred experts are in their slot
pub const CPUD: usize = DIAG - 128;

/// DSX_DEFER: the CPU raises this to a layer's sequence number once it has copied that layer's picks and input, so the
/// main GPU may publish the next layer over them
pub const XACK: usize = DIAG - 64;

/// Parse `DSX_AUX_FAST`: default on (`None`, `""`, `"1"`), `"0"` restores the legacy 4-DMA path.
pub(crate) fn parse_aux_fast(raw: Option<&str>) -> bool {
    !matches!(raw.map(str::trim), Some("0"))
}

/// Resolved per-layer `DSX_AUX_FAST` actions for one aux GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuxFastPlan {
    /// Wait on `AUX_ROUTE` and ingest the packed `sel+wts+xq+xd+xs` packet (skipping 3 DMAs + duplicate `quant_act(x)`).
    pub use_pkt: bool,
    /// Write `moe_down_*_t1` directly to mapped pinned `Xch.y_aux` (eliminating `aux: dtoh`).
    pub direct_out: bool,
}

/// Decide whether an aux GPU uses the packed quantized input packet and/or direct mapped pinned writeback.
/// Falls back cleanly to the legacy 4-DMA path whenever `DSX_AUX_FAST=0`, `t != 1`, or the layer is non-dp4a.
pub const fn resolve_aux_fast_plan(
    aux_fast: bool,
    t: usize,
    main_can_emit_pkt: bool,
    aux_uses_gu_iq1: bool,
    aux_uses_down_dp4a: bool,
) -> AuxFastPlan {
    if !aux_fast || t != 1 {
        return AuxFastPlan { use_pkt: false, direct_out: false };
    }
    AuxFastPlan {
        use_pkt: main_can_emit_pkt && aux_uses_gu_iq1,
        direct_out: aux_uses_down_dp4a,
    }
}

/// DSX_DEFER=R: in decode, the CPU's experts the router ranked R or lower (0 = best of the 6) are added in layer L+1
/// instead of layer L, so the main GPU does not wait for them inside the layer; the last layer waits for everything.
/// Changes outputs (expert deferral as in KTransformers, SOSP '25, which keeps the top-ranked experts immediate).
pub fn defer() -> Option<usize> {
    static D: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *D.get_or_init(|| std::env::var("DSX_DEFER").ok().and_then(|v| v.parse().ok()))
}

pub(crate) fn defer_for(nt: usize) -> Option<usize> {
    static MULTI: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    defer().filter(|_| nt == 1 || *MULTI.get_or_init(|| std::env::var("DSX_DEFER_MULTI").map_or(true, |v| v != "0")))
}

/// DSX_TAIL_SKIP=R (R in 1..=5; 0 or unset = disabled): Basalt opt-in Tier-B lossy CPU tail-skip.
/// Skips a CPU-resident pick (e, tok) at rank >= R iff every token in the current pass that picked
/// expert e has rank >= R (window-aware keep). Kept weights are NOT renormalized.
pub fn tail_skip() -> Option<usize> {
    static S: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *S.get_or_init(|| parse_tail_skip(std::env::var("DSX_TAIL_SKIP").ok().as_deref()))
}

pub(crate) fn parse_tail_skip(raw: Option<&str>) -> Option<usize> {
    raw.and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&r| (1..=5).contains(&r))
}

// Classify deferral strictly per (token_row, slot_j), independent of every other row in the batch,
// so concurrent chats in a multi-row batch remain numerically isolated.
#[inline]
pub(crate) fn is_deferred_rank(defer_rank: Option<usize>, j: usize) -> bool {
    defer_rank.is_some_and(|r| late(r, j))
}

#[inline]
fn late(rank: usize, j: usize) -> bool {
    j >= rank
}

// Opt-in lossy tail-skip keeps a window-aware check across rows in the pass.
fn tail_late(sel: &[i32], k: usize, rank: usize, j: usize, e: usize) -> bool {
    let prefix = rank.min(k);
    j >= rank && (sel.len() == k || !sel.chunks_exact(k).any(|row| row[..prefix].contains(&(e as i32))))
}

#[inline]
pub(crate) fn should_tail_skip(sel: &[i32], k: usize, tail_rank: Option<usize>, j: usize, e: usize) -> bool {
    tail_rank.is_some_and(|r| tail_late(sel, k, r, j, e))
}

#[allow(clippy::too_many_arguments)]
fn collect_cpu_picks(
    sel: &[i32],
    wts: &[f32],
    nt: usize,
    top_k: usize,
    defer_rank: Option<usize>,
    tail_rank: Option<usize>,
    mut on_cpu: impl FnMut(usize, bool) -> bool,
    experts: &mut Vec<usize>,
    w: &mut Vec<f32>,
    dexperts: &mut Vec<usize>,
    dw: &mut Vec<f32>,
) -> u64 {
    let mut cpu_picks = 0u64;
    for t in 0..nt {
        for j in 0..top_k {
            let e = sel[t * top_k + j] as usize;
            let deferred = is_deferred_rank(defer_rank, j);
            if !on_cpu(e, deferred) {
                continue;
            }
            if should_tail_skip(sel, top_k, tail_rank, j, e) {
                continue;
            }
            cpu_picks += 1;
            let weight = wts[t * top_k + j];
            if deferred {
                add_pick(dexperts, dw, nt, e, t, weight);
            } else {
                add_pick(experts, w, nt, e, t, weight);
            }
        }
    }
    if nt > 1 {
        sort_picks_by_expert(experts, w, nt);
        sort_picks_by_expert(dexperts, dw, nt);
    }
    cpu_picks
}

// Canonical ascending expert-ID order for multi-row passes (nt > 1): every row's CPU experts
// accumulate in the same FP32 order regardless of which experts peer rows picked earlier in the batch,
// guaranteeing bit-exact cross-row isolation for `step_batch_chats` and `verify_step_causal` (S2).
fn sort_picks_by_expert(ids: &mut [usize], ws: &mut [f32], nt: usize) {
    let n = ids.len();
    for i in 1..n {
        let mut j = i;
        while j > 0 && ids[j - 1] > ids[j] {
            ids.swap(j - 1, j);
            let a = (j - 1) * nt;
            let b = j * nt;
            for k in 0..nt {
                ws.swap(a + k, b + k);
            }
            j -= 1;
        }
    }
}

// Count the picks actually executed for expert index `idx` in one list (immediate or deferred),
// so an expert that appears in both lists for different rows is never double-counted in tier hits.
fn list_hits(ws: &[f32], nt: usize, idx: usize) -> u64 {
    if nt == 1 {
        u64::from(ws[idx] != 0.0)
    } else {
        ws[idx * nt..(idx + 1) * nt].iter().filter(|&&v| v != 0.0).count() as u64
    }
}

#[cfg(test)]
fn expert_hits(sel: &[i32], nt: usize, e: usize) -> u64 {
    if nt == 1 { 1 } else { sel.iter().filter(|&&id| id == e as i32).count() as u64 }
}

fn add_pick(ids: &mut Vec<usize>, weights: &mut Vec<f32>, nt: usize, e: usize, t: usize, weight: f32) {
    let i = ids.iter().position(|&x| x == e).unwrap_or_else(|| {
        ids.push(e);
        weights.resize(ids.len() * nt, 0.0);
        ids.len() - 1
    });
    weights[i * nt + t] += weight;
}

pub(crate) fn decay_scores(scores: &[std::sync::atomic::AtomicU32], factor: f32) {
    for a in scores {
        let v = f32::from_bits(a.load(Ordering::Relaxed));
        if v != 0.0 {
            a.store(if v < 0.01 { 0.0 } else { v * factor }.to_bits(), Ordering::Relaxed);
        }
    }
}

pub struct Xch {
    pub buf: HostBuf,
    pub dim: usize,
}

impl Xch {
    pub fn new(dim: usize) -> Result<Xch> {
        let end = aux_pkt(dim) + AuxPktLayout::new(dim).total_bytes;
        anyhow::ensure!(end <= AUX_ROUTE, "exchange: dim {dim} too large for {MAX_AUX} aux slots + aux_pkt below AUX_ROUTE");
        Ok(Xch { buf: HostBuf::new(DIAG + 16 * 64)?, dim }) // 64 layers of diagnostics
    }
    pub fn at<T>(&self, off: usize) -> *mut T {
        unsafe { self.buf.host_ptr().add(off) as *mut T }
    }
    pub fn flag(&self, off: usize) -> &AtomicU32 {
        unsafe { &*(self.at::<AtomicU32>(off)) }
    }
    /// tokens in the current handoff
    pub fn ntok(&self) -> usize {
        unsafe { std::ptr::read_volatile(self.at::<i32>(NTOK)) as usize }
    }
    /// [t][k] picks / weights of `n` tokens
    pub fn sel(&self, n: usize) -> &[i32] {
        unsafe { std::slice::from_raw_parts(self.at(SEL), n) }
    }
    pub fn wts(&self, n: usize) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.at(WTS), n) }
    }
    pub fn x(&self, t: usize) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.at(X), t * self.dim) }
    }
    #[allow(clippy::mut_from_ref)]
    pub fn y_cpu(&self, t: usize) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.at(X + 32 * self.dim), t * self.dim) }
    }
    /// deferred result slot of visit `l` under DSX_DEFER (even visits: y_cpu2, odd: y_cpu3)
    #[allow(clippy::mut_from_ref)]
    pub fn y_cpu_deferred(&self, l: usize, t: usize) -> &mut [f32] {
        let off = if l % 2 == 0 { y_cpu2(self.dim) } else { y_cpu3(self.dim) };
        unsafe { std::slice::from_raw_parts_mut(self.at(off), t * self.dim) }
    }
    #[allow(clippy::mut_from_ref)]
    pub fn y_aux(&self, i: usize, t: usize) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.at(aux_y(i, self.dim)), t * self.dim) }
    }
    pub fn aux_pkt_slice(&self) -> &[u8] {
        let len = AuxPktLayout::new(self.dim).total_bytes;
        unsafe { std::slice::from_raw_parts(self.at(aux_pkt(self.dim)), len) }
    }
}

/// A prefill layer's share of routed experts for the CPU worker (prefill_moe): token windows of at most MAX_TOKENS
/// rows, each with its experts and their [expert][t] routing weights over the window's rows; x [n][dim] in; out
/// [n][dim] = the sum of the CPU experts' outputs.
#[derive(Default)]
pub struct PrefillJob {
    pub layer: usize,
    pub n: usize,
    pub windows: Vec<(usize, usize, Vec<usize>, Vec<f32>)>,
    pub x: Vec<f32>,
    pub out: Vec<f32>,
}

/// DSX_HANDOFF_IDLE_MS=0 keeps the original always-spin behavior.
fn handoff_idle(raw: Option<&str>) -> Duration {
    Duration::from_millis(raw.and_then(|v| v.trim().parse().ok()).unwrap_or(100))
}

/// The worker takes a submitted job between decode handoffs (prefill has none): state 0 idle, 1 submitted, 2 done.
#[derive(Default)]
pub struct PrefillChan {
    pub state: AtomicU32,
    pub job: std::sync::Mutex<PrefillJob>,
    worker: std::sync::OnceLock<std::thread::Thread>,
    parked: AtomicBool,
}

impl PrefillChan {
    pub fn submit(&self, job: PrefillJob) {
        *self.job.lock().unwrap() = job;
        self.state.store(1, Ordering::Release);
        self.wake();
    }

    fn wake(&self) {
        if self.parked.swap(false, Ordering::AcqRel) {
            self.worker.get().unwrap().unpark();
        }
    }

    // Announce parking before rechecking the flags. The paired swaps in wake and here
    // ensure a racing submit/stop is either visible on recheck or leaves an unpark token.
    #[cold]
    fn park(&self, route: &AtomicU32, seq: u32, stop: &AtomicBool) {
        self.parked.swap(true, Ordering::AcqRel);
        while self.parked.load(Ordering::Acquire)
            && route.load(Ordering::Acquire) < seq
            && !stop.load(Ordering::Relaxed)
            && self.state.load(Ordering::Acquire) != 1
        {
            // GPU stores cannot unpark us. A bare timeout must not restart the spin window.
            std::thread::park_timeout(Duration::from_millis(2));
        }
        self.parked.store(false, Ordering::Relaxed);
    }

    #[inline]
    fn wait_for_route(
        &self, route: &AtomicU32, seq: u32, stop: &AtomicBool, idle: Duration,
        mut last_work: Instant, mut prefill: impl FnMut(&mut PrefillJob),
    ) -> bool {
        let mut spins = 0u32;
        while route.load(Ordering::Acquire) < seq {
            if stop.load(Ordering::Relaxed) {
                return false;
            }
            if self.state.load(Ordering::Acquire) == 1 {
                let mut job = std::mem::take(&mut *self.job.lock().unwrap());
                prefill(&mut job);
                *self.job.lock().unwrap() = job;
                self.state.store(2, Ordering::Release);
                last_work = Instant::now();
            }
            std::hint::spin_loop();
            // Sample the clock at the same cadence as cpu::pool.
            spins = spins.wrapping_add(1);
            if spins % 1024 == 0 && !idle.is_zero() && last_work.elapsed() >= idle {
                self.park(route, seq, stop);
                last_work = Instant::now();
            }
        }
        true
    }
    /// wait for the submitted job and take it back (with its out)
    pub fn wait(&self) -> PrefillJob {
        while self.state.load(Ordering::Acquire) != 2 {
            std::hint::spin_loop();
        }
        let j = std::mem::take(&mut *self.job.lock().unwrap());
        self.state.store(0, Ordering::Release);
        j
    }
}

pub struct CpuWorker {
    pub pre: Arc<PrefillChan>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    pub busy_ns: Arc<std::sync::atomic::AtomicU64>,
    /// [idle between layers, prep (copy + union), forward] in ns, summed
    pub split_ns: Arc<[std::sync::atomic::AtomicU64; 3]>,
    /// per layer: [sum of (CPU wall clock when the picks were seen - GPU globaltimer at publish) ns, count]
    pub leg1_ns: Arc<Vec<[std::sync::atomic::AtomicU64; 2]>>,
    /// [layer * E + expert]: the CPU computes it (not resident on a GPU); changed only between tokens
    pub on_cpu: Arc<Vec<AtomicBool>>,
    /// [layer * E + expert]: picks, decayed x decay() (0.97) per decode pass (f32 bits), for adaptive GPU residency
    pub score: Arc<Vec<AtomicU32>>,
    /// [routed picks, picks computed by the CPU]
    pub picks: Arc<[std::sync::atomic::AtomicU64; 2]>,
}

/// u64 slots next to the flags: GPU publish time (ROUTE + 8), CPU store time (CPU + 8); per-layer GPU-side
/// handoff sums at DIAG + 16 * layer
pub const DIAG: usize = 2 << 20;

/// usage score decay per decode pass (DSX_DECAY, default 0.97)
pub fn decay() -> f32 {
    static D: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *D.get_or_init(|| std::env::var("DSX_DECAY").ok().and_then(|v| v.parse().ok()).unwrap_or(0.97))
}

/// score increment weight for deferred-rank picks (`j >= defer_rank`) in adaptive GPU residency
/// (`DSX_ADAPT_DEFER_W`, default `0.25` matching `tier::DEFERRED_WEIGHT`; `1.0` reproduces legacy unweighted scoring)
pub fn adapt_defer_weight() -> f32 {
    static W: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *W.get_or_init(|| parse_adapt_defer_weight(std::env::var("DSX_ADAPT_DEFER_W").ok().as_deref()))
}

pub(crate) fn parse_adapt_defer_weight(raw: Option<&str>) -> f32 {
    raw.and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|&v| v.is_finite() && v >= 0.0)
        .map(|v| if v == 0.0 { 0.0 } else { v })
        .unwrap_or(0.25)
}

#[inline]
pub fn adapt_score_inc(rank: usize, defer_rank: Option<usize>, defer_w: f32) -> f32 {
    if defer_rank.is_some_and(|r| rank >= r) { defer_w } else { 1.0 }
}

/// Layer-aware score increment for adaptive GPU residency: when `warm_score` (`DSX_WARM_SCORE`, default on) and
/// `defer_rank` are active, the final flush layer (`layer + 1 == n_layers`, `n_layers > 1`) cannot defer ranks
/// `>= defer_rank` to a next layer, so all `top_k` picks are weighted at `tier::FLUSH_LAYER_WEIGHT` (2.0x).
#[inline]
pub fn adapt_score_inc_layer(
    layer: usize,
    n_layers: usize,
    rank: usize,
    defer_rank: Option<usize>,
    defer_w: f32,
    warm_score: bool,
) -> f32 {
    if warm_score && defer_rank.is_some() && n_layers > 1 && layer + 1 == n_layers {
        crate::tier::FLUSH_LAYER_WEIGHT as f32
    } else {
        adapt_score_inc(rank, defer_rank, defer_w)
    }
}

pub fn wall_ns() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64)
}

impl CpuWorker {
    /// Start polling ahead of the first GPU publish after idle.
    pub(crate) fn wake(&self) {
        if self.pre.parked.load(Ordering::Acquire) {
            self.pre.wake();
        }
    }

    /// `on_cpu[l][e]`: the CPU computes expert e of layer l (not resident on a GPU).
    /// `visits`: the layer of each handoff in a token (the layers in order, or the loop adapter's walk, which visits
    /// the core layers once per pass)
    pub fn spawn(m: &'static Model, xch: &'static Xch, on_cpu: Vec<Vec<bool>>, top_k: usize, arena: Option<&'static crate::experts::Arena>, visits: Vec<usize>) -> CpuWorker {
        let ne = m.cfg.n_experts;
        let on_cpu: Arc<Vec<AtomicBool>> = Arc::new(on_cpu.iter().flatten().map(|&b| AtomicBool::new(b)).collect());
        let score: Arc<Vec<AtomicU32>> = Arc::new((0..on_cpu.len()).map(|_| AtomicU32::new(0)).collect());
        let (oc, sc) = (on_cpu.clone(), score.clone());
        let picks: Arc<[std::sync::atomic::AtomicU64; 2]> = Arc::new(Default::default());
        let pk = picks.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let busy_ns = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let split_ns: Arc<[std::sync::atomic::AtomicU64; 3]> = Arc::new(Default::default());
        let leg1_ns: Arc<Vec<[std::sync::atomic::AtomicU64; 2]>> = Arc::new((0..m.cfg.n_layers).map(|_| Default::default()).collect());
        let (st, busy, split, leg1) = (stop.clone(), busy_ns.clone(), split_ns.clone(), leg1_ns.clone());
        let pre: Arc<PrefillChan> = Arc::new(PrefillChan::default());
        let pc = pre.clone();
        let handle = std::thread::Builder::new()
            .name("cpu-experts".into())
            .spawn(move || {
                let topo = topology();
                if !pin_to(topo.worker) {
                    eprintln!("cpu pool: could not pin the CPU expert coordinator to cpu {}", topo.worker);
                }
                // reference layout: 14 threads on CPUs 0-13 (P-cores 0-6; other machines: cpu::pool::topology()): 24 ms/token of CPU experts vs 30 with 8 threads (measured on the
                // 1017 quant); CPUs 14-15 stay for the thread issuing GPU work and helpers. DSX_CPU_THREADS overrides.
                // Spin 50 ms between jobs (decode layers come every ~1 ms), then sleep so prefill gets the cores.
                // DSX_CPU_LIST=0,2,4 pins the pool to exactly those CPUs (experiments with core layouts)
                let list: Option<Vec<usize>> = std::env::var("DSX_CPU_LIST").ok().map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect());
                let n = std::env::var("DSX_CPU_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(topo.default_threads()).min(topo.max_threads());
                let cpus: Vec<usize> = list.unwrap_or_else(|| topo.pool[..n].to_vec());
                let mut cm = CpuMoe::new(Pool::new(&cpus, Duration::from_millis(50)));
                let nl = m.cfg.n_layers;
                let nv = visits.len();
                let d = m.cfg.dim;
                let mut seq = 0u32;
                let mut x = vec![0f32; d];
                let mut y = vec![0f32; d];
                let mut t_done = std::time::Instant::now();
                // profiling only (DSX_CPU_NOOP=1): skip the CPU experts to time the bare handoff (wrong output)
                let noop = std::env::var_os("DSX_CPU_NOOP").is_some();
                // DSX_LOG_ROUTES=path: one line per (pass, layer) with every token's picks, for placement studies
                let mut route_log = std::env::var("DSX_LOG_ROUTES").ok().and_then(|p| std::fs::File::create(p).ok()).map(std::io::BufWriter::new);
                // automatic tiering: usage counts, served-from tier, SSD-buffer copies (tier.rs)
                let tier = crate::tier::for_worker(nl, ne);
                let adapt_dw = adapt_defer_weight();
                let warm_score = crate::tier::warm_score_enabled();
                let tail_rank = tail_skip();
                let idle = handoff_idle(std::env::var("DSX_HANDOFF_IDLE_MS").ok().as_deref());
                loop {
                    seq += 1;
                    let vi = (seq as usize - 1) % nv;
                    let l = visits[vi];
                    // t_done is the previous decode completion, including deferred experts.
                    if !pc.wait_for_route(
                        xch.flag(ROUTE), seq, &st, idle, t_done,
                        |job| {
                            let ws = |l: usize, ids: &[usize]| -> Vec<ExpertW> {
                                ids.iter()
                                    .map(|&e| {
                                        let x = &m.layers[l].experts[e];
                                        match arena.and_then(|a| a.get(l, e)).or_else(|| tier.and_then(|t| t.ssd_get(l, e))) {
                                            Some([g, u, dn]) => ExpertW { gu: x.gate.ty, gate: g, up: u, dn: x.down.ty, down: dn },
                                            None => ExpertW { gu: x.gate.ty, gate: x.gate.bytes(), up: x.up.bytes(), dn: x.down.ty, down: x.down.bytes() },
                                        }
                                    })
                                    .collect()
                            };
                            cm.rot = m.cfg.expert_rot[job.layer];
                            job.out.clear();
                            job.out.resize(job.n * d, 0.0);
                            for (t0, t, ids, w) in &job.windows {
                                if !ids.is_empty() && !noop {
                                    let ex = ws(job.layer, ids);
                                    cm.forward(&ex, d, &job.x[t0 * d..(t0 + t) * d], *t, w, &mut job.out[t0 * d..(t0 + t) * d]);
                                }
                            }
                            if std::env::var_os("DSX_PRE_CPU_CHECK").is_some() {
                                // debugging: the job again token by token (t = 1 calls), relative error vs the windows
                                let mut o2 = vec![0f32; job.n * d];
                                for (t0, t, ids, w) in &job.windows {
                                    if ids.is_empty() {
                                        continue;
                                    }
                                    let ex = ws(job.layer, ids);
                                    for j in 0..*t {
                                        let wj: Vec<f32> = (0..ids.len()).map(|i| w[i * t + j]).collect();
                                        let sel: Vec<usize> = (0..ids.len()).filter(|&i| wj[i] != 0.0).collect();
                                        if sel.is_empty() {
                                            continue;
                                        }
                                        let exj: Vec<ExpertW> = sel.iter().map(|&i| ex[i]).collect();
                                        let wjj: Vec<f32> = sel.iter().map(|&i| wj[i]).collect();
                                        let r = t0 + j;
                                        cm.forward(&exj, d, &job.x[r * d..(r + 1) * d], 1, &wjj, &mut o2[r * d..(r + 1) * d]);
                                    }
                                }
                                let num: f64 = job.out.iter().zip(&o2).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
                                let den: f64 = o2.iter().map(|b| (*b as f64).powi(2)).sum();
                                let nexp: usize = job.windows.iter().map(|w| w.2.len()).sum();
                                let maxw = job.windows.iter().map(|w| w.2.len()).max().unwrap_or(0);
                                eprintln!("pre-cpu check layer {}: n {}, {} windows, {nexp} expert-windows (max {maxw}), windows vs single tokens rel {:.2e}", job.layer, job.n, job.windows.len(), (num / den.max(1e-30)).sqrt());
                            }
                        },
                    ) {
                        return;
                    }
                    let t0 = std::time::Instant::now();
                    let gp = unsafe { std::ptr::read_volatile(xch.at::<u64>(ROUTE + 8)) };
                    leg1[l][0].fetch_add(wall_ns().wrapping_sub(gp), Ordering::Relaxed);
                    leg1[l][1].fetch_add(1, Ordering::Relaxed);
                    split[0].fetch_add((t0 - t_done).as_nanos() as u64, Ordering::Relaxed);
                    let nt = xch.ntok().clamp(1, MAXT);
                    x.resize(nt * d, 0.0);
                    y.resize(nt * d, 0.0);
                    x.copy_from_slice(xch.x(nt));
                    let (sel, wts) = (xch.sel(nt * top_k).to_vec(), xch.wts(nt * top_k).to_vec());
                    if let Some(t) = tier {
                        t.note_picks(l, &sel, top_k, defer_for(nt));
                        if vi + 1 == nv {
                            t.note_decode();
                        }
                    }
                    // inputs copied: under DSX_DEFER the main GPU may now publish the next layer over them
                    xch.flag(XACK).store(seq, Ordering::Release);
                    let defer_rank = defer_for(nt);
                    if let Some(f) = route_log.as_mut() {
                        use std::io::Write;
                        let _ = writeln!(f, "{l} {}", sel.iter().map(|e| e.to_string()).collect::<Vec<_>>().join(" "));
                        if vi + 1 == nv {
                            let _ = f.flush();
                        }
                    }
                    // distinct CPU-side experts over the tokens, with per-token weights (0 = not routed there)
                    let mut experts: Vec<usize> = vec![];
                    let mut w: Vec<f32> = vec![];
                    let (mut dexperts, mut dw): (Vec<usize>, Vec<f32>) = (vec![], vec![]);
                    let cpu_picks = collect_cpu_picks(
                        &sel,
                        &wts,
                        nt,
                        top_k,
                        defer_rank,
                        tail_rank,
                        |e, deferred| {
                            let a = &sc[l * ne + e];
                            let inc = if warm_score && defer_rank.is_some() && nl > 1 && l + 1 == nl {
                                crate::tier::FLUSH_LAYER_WEIGHT as f32
                            } else if deferred {
                                adapt_dw
                            } else {
                                1.0
                            };
                            a.store((f32::from_bits(a.load(Ordering::Relaxed)) + inc).to_bits(), Ordering::Relaxed);
                            pk[0].fetch_add(1, Ordering::Relaxed);
                            if !oc[l * ne + e].load(Ordering::Relaxed) {
                                if let Some(tr) = tier {
                                    tr.note_gpu(l, e);
                                }
                                return false;
                            }
                            true
                        },
                        &mut experts,
                        &mut w,
                        &mut dexperts,
                        &mut dw,
                    );
                    pk[1].fetch_add(cpu_picks, Ordering::Relaxed);
                    y.iter_mut().for_each(|v| *v = 0.0);
                    let tf = std::time::Instant::now();
                    split[1].fetch_add((tf - t0).as_nanos() as u64, Ordering::Relaxed);
                    let weights = |ids: &[usize], ws: &[f32]| -> Vec<ExpertW> {
                        ids.iter()
                            .enumerate()
                            .map(|(idx, &e)| {
                                let x = &m.layers[l].experts[e];
                                let hits = list_hits(ws, nt, idx);
                                match arena.and_then(|a| a.get(l, e)) {
                                    Some([g, u, dn]) => {
                                        if let Some(t) = tier {
                                            t.note_hit(crate::tier::Hit::Arena, hits);
                                        }
                                        ExpertW { gu: x.gate.ty, gate: g, up: u, dn: x.down.ty, down: dn }
                                    }
                                    None => match tier.and_then(|t| t.ssd_get(l, e)) {
                                        Some([g, u, dn]) => {
                                            tier.unwrap().note_hit(crate::tier::Hit::Ssd, hits);
                                            ExpertW { gu: x.gate.ty, gate: g, up: u, dn: x.down.ty, down: dn }
                                        }
                                        None => {
                                            if let Some(t) = tier {
                                                t.note_hit(crate::tier::Hit::File, hits);
                                            }
                                            ExpertW { gu: x.gate.ty, gate: x.gate.bytes(), up: x.up.bytes(), dn: x.down.ty, down: x.down.bytes() }
                                        }
                                    },
                                }
                            })
                            .collect()
                    };
                    cm.rot = m.cfg.expert_rot[l];
                    let ran_imm = !experts.is_empty() && !noop;
                    if ran_imm {
                        cm.forward(&weights(&experts, &w), d, &x, nt, &w, &mut y);
                    }
                    split[2].fetch_add(tf.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    // Finish the first decay before publishing completion. after_pass
                    // applies the other k-1 only once the accepted length is known.
                    if nt > 1 && vi + 1 == nv {
                        decay_scores(&sc, decay());
                    }
                    xch.y_cpu(nt).copy_from_slice(&y);
                    unsafe { std::ptr::write_volatile(xch.at::<u64>(CPU + 8), wall_ns()) };
                    xch.flag(CPU).store(seq, Ordering::Release);
                    if defer_rank.is_some() {
                        // the deferred experts, while the main GPU runs the next layer; it adds them there
                        y.iter_mut().for_each(|v| *v = 0.0);
                        if !dexperts.is_empty() && !noop {
                            cm.forward_reuse(&weights(&dexperts, &dw), d, &x, nt, &dw, &mut y, ran_imm);
                        }
                        xch.y_cpu_deferred(vi, nt).copy_from_slice(&y);
                        xch.flag(CPUD).store(seq, Ordering::Release);
                    }
                    if nt == 1 && vi + 1 == nv {
                        decay_scores(&sc, decay());
                    }
                    t_done = std::time::Instant::now();
                    busy.fetch_add((t_done - t0).as_nanos() as u64, Ordering::Relaxed);
                }
            })
            .expect("spawn cpu-experts");
        pre.worker.set(handle.thread().clone()).unwrap();
        CpuWorker { pre, stop, handle: Some(handle), busy_ns, split_ns, leg1_ns, on_cpu, score, picks }
    }
}

impl Drop for CpuWorker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            self.pre.wake();
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_setting() {
        for raw in [None, Some(""), Some("-1"), Some("abc"), Some("18446744073709551616")] {
            assert_eq!(handoff_idle(raw), Duration::from_millis(100));
        }
        assert_eq!(handoff_idle(Some("0")), Duration::ZERO);
        assert_eq!(handoff_idle(Some(" 7 ")), Duration::from_millis(7));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn idle_cpu_and_wakes() {
        use std::sync::mpsc;
        use std::thread;

        fn wait_until(ready: impl Fn() -> bool) {
            let start = Instant::now();
            while !ready() {
                assert!(start.elapsed() < Duration::from_secs(1), "coordinator stalled");
                thread::yield_now();
            }
        }

        // Exercise the production wait loop and Drop with a host atomic in place of mapped ROUTE.
        let route = Arc::new(AtomicU32::new(0));
        let pre = Arc::new(PrefillChan::default());
        let stop = Arc::new(AtomicBool::new(false));
        let (flag, pc, st) = (route.clone(), pre.clone(), stop.clone());
        let (tx, rx) = mpsc::channel();
        let (path_tx, path_rx) = mpsc::channel();
        let idle = Duration::from_millis(10);
        let handle = thread::Builder::new().name("cpu-experts".into()).spawn(move || {
            let path = std::fs::read_link("/proc/thread-self").unwrap();
            path_tx.send(std::path::Path::new("/proc").join(path).join("schedstat")).unwrap();
            let mut seq = 1;
            while pc.wait_for_route(&flag, seq, &st, idle, Instant::now(), |job| job.out.push(42.0)) {
                tx.send(Instant::now()).unwrap();
                seq += 1;
            }
            tx.send(Instant::now()).unwrap();
        }).unwrap();
        pre.worker.set(handle.thread().clone()).unwrap();
        let worker = CpuWorker {
            pre: pre.clone(), stop, handle: Some(handle),
            busy_ns: Default::default(), split_ns: Default::default(), leg1_ns: Default::default(),
            on_cpu: Default::default(), score: Default::default(), picks: Default::default(),
        };
        let schedstat = path_rx.recv_timeout(Duration::from_secs(1)).unwrap();
        let cpu = || {
            let stats = std::fs::read_to_string(&schedstat).unwrap();
            Duration::from_nanos(stats.split_whitespace().next().unwrap().parse().unwrap())
        };
        let parked = || pre.parked.load(Ordering::Acquire);
        wait_until(parked);
        let before = cpu();
        thread::sleep(Duration::from_millis(200));
        let used = cpu() - before;
        assert!(used < Duration::from_millis(20), "idle CPU {used:?}");
        assert!(parked());

        let start = Instant::now();
        route.store(1, Ordering::Release); // no host wake
        let route_delay = rx.recv_timeout(Duration::from_millis(20)).unwrap() - start;
        wait_until(parked);
        let start = Instant::now();
        pre.submit(PrefillJob::default());
        wait_until(|| pre.state.load(Ordering::Acquire) == 2);
        let pre_delay = start.elapsed();
        assert_eq!(pre.wait().out, [42.0]);
        assert!(pre_delay < Duration::from_millis(20));
        wait_until(parked);
        let (joined, done) = mpsc::channel();
        thread::spawn(move || {
            let start = Instant::now();
            drop(worker);
            joined.send(start).unwrap();
        });
        let start = done.recv_timeout(Duration::from_secs(1)).expect("Drop failed to join");
        let stop_delay = rx.recv_timeout(Duration::from_millis(20)).unwrap() - start;
        assert!(stop_delay < Duration::from_millis(20));
        eprintln!("200ms idle CPU {used:?}, ROUTE {route_delay:?}, prefill {pre_delay:?}, stop {stop_delay:?}");
    }

    #[test]
    fn batched_tier_hits_count_picks_not_padded_rows() {
        let sel = [1, 2, 3, 2, 4, 2, 5, 1];
        let hits = (1..=5).map(|e| expert_hits(&sel, 4, e)).collect::<Vec<_>>();
        assert_eq!(hits, [2, 3, 1, 1, 1]);
        assert_eq!(hits.iter().sum::<u64>(), sel.len() as u64);
        assert_eq!(expert_hits(&sel[..2], 1, 2), 1);
    }

    #[test]
    fn deferred_expert_partition() {
        let sel = [1, 2, 3, 4, 5, 4, 6, 1, 7, 5];
        let (mut now, mut later) = ((vec![], vec![]), (vec![], vec![]));
        for (i, &e) in sel.iter().enumerate() {
            let dst = if late(3, i % 5) { &mut later } else { &mut now };
            add_pick(&mut dst.0, &mut dst.1, 2, e as usize, i / 5, (i + 1) as f32);
        }
        // Expert 4 appears at rank 3 in row 0 (deferred) and rank 0 in row 1 (immediate):
        // it must stay deferred for row 0 and immediate for row 1 independently!
        assert_eq!(now, (vec![1, 2, 3, 4, 6], vec![1., 8., 2., 0., 3., 0., 0., 6., 0., 7.]));
        assert_eq!(later, (vec![4, 5, 7], vec![4., 0., 5., 10., 0., 9.]));
        // Tier hit counting across split lists equals exact pick count (no double counting for expert 4).
        let imm_hits: u64 = (0..now.0.len()).map(|idx| list_hits(&now.1, 2, idx)).sum();
        let def_hits: u64 = (0..later.0.len()).map(|idx| list_hits(&later.1, 2, idx)).sum();
        assert_eq!(imm_hits + def_hits, sel.len() as u64);
        assert!(late(0, 0));
        assert!(!late(6, 4));
    }

    #[test]
    fn per_row_deferral_is_isolated_across_concurrent_chats() {
        // Chat A (row 0) selects CPU expert 42 at rank 5 (deferred under defer_rank=3).
        // Verify that adding/changing Chat B (row 1) — including selecting expert 42 at rank 0 —
        // NEVER alters Chat A's immediate vs deferred expert set or weights, and that adaptive
        // score classification agrees with Tier::note_picks_with on every (row, slot_j).
        let chat_a_sel = [10, 11, 12, 13, 14, 42];
        let chat_a_wts = [0.30, 0.24, 0.18, 0.12, 0.10, 0.06];
        let row_view = |ids: &[usize], ws: &[f32], nt: usize, row: usize| -> Vec<(usize, f32)> {
            let mut pairs: Vec<(usize, f32)> = ids
                .iter()
                .enumerate()
                .filter_map(|(i, &e)| {
                    let wt = ws[i * nt + row];
                    (wt != 0.0).then_some((e, wt))
                })
                .collect();
            pairs.sort_by_key(|&(e, _)| e);
            pairs
        };

        // Baseline: Chat A alone (nt = 1)
        let (mut a_imm_e, mut a_imm_w, mut a_def_e, mut a_def_w) = (vec![], vec![], vec![], vec![]);
        let mut a_def_flags = vec![];
        let n1 = collect_cpu_picks(
            &chat_a_sel,
            &chat_a_wts,
            1,
            6,
            Some(3),
            None,
            |e, deferred| {
                a_def_flags.push((e, deferred));
                true
            },
            &mut a_imm_e,
            &mut a_imm_w,
            &mut a_def_e,
            &mut a_def_w,
        );
        assert_eq!(n1, 6);
        let base_imm = row_view(&a_imm_e, &a_imm_w, 1, 0);
        let base_def = row_view(&a_def_e, &a_def_w, 1, 0);
        assert_eq!(base_imm, vec![(10, 0.30), (11, 0.24), (12, 0.18)]);
        assert_eq!(base_def, vec![(13, 0.12), (14, 0.10), (42, 0.06)]);

        // Batched with Chat B selecting expert 42 at rank 0 and expert 10 at rank 5 (opposite ranks!)
        let batch_sel = [
            10, 11, 12, 13, 14, 42, // row 0: Chat A
            42, 21, 22, 23, 24, 10, // row 1: Chat B
        ];
        let batch_wts = [
            0.30, 0.24, 0.18, 0.12, 0.10, 0.06,
            0.35, 0.20, 0.16, 0.13, 0.09, 0.07,
        ];
        let (mut b_imm_e, mut b_imm_w, mut b_def_e, mut b_def_w) = (vec![], vec![], vec![], vec![]);
        let mut batch_def_flags = vec![];
        let n2 = collect_cpu_picks(
            &batch_sel,
            &batch_wts,
            2,
            6,
            Some(3),
            None,
            |e, deferred| {
                batch_def_flags.push((e, deferred));
                true
            },
            &mut b_imm_e,
            &mut b_imm_w,
            &mut b_def_e,
            &mut b_def_w,
        );
        assert_eq!(n2, 12);
        // Chat A's immediate and deferred experts/weights are bit-for-bit identical to single-chat!
        assert_eq!(row_view(&b_imm_e, &b_imm_w, 2, 0), base_imm);
        assert_eq!(row_view(&b_def_e, &b_def_w, 2, 0), base_def);
        // Chat B's picks are also classified strictly by Chat B's own ranks (42 immediate, 10 deferred).
        assert_eq!(row_view(&b_imm_e, &b_imm_w, 2, 1), vec![(21, 0.20), (22, 0.16), (42, 0.35)]);
        assert_eq!(row_view(&b_def_e, &b_def_w, 2, 1), vec![(10, 0.07), (23, 0.13), (24, 0.09)]);
        // Both expert 10 and expert 42 appear in BOTH immediate and deferred lists, with disjoint non-zero rows.
        assert!(b_imm_e.contains(&42) && b_def_e.contains(&42));
        assert!(b_imm_e.contains(&10) && b_def_e.contains(&10));
        // Adaptive deferral flags for row 0 match single-chat exactly, and total deferred count matches Tier::note_picks_with.
        assert_eq!(&batch_def_flags[..6], &a_def_flags[..]);
        let tier = crate::tier::Tier::new(2, 64);
        tier.note_picks_with(0, &batch_sel, 6, Some(3), true);
        let handoff_def_count_42 = batch_def_flags.iter().filter(|&&(e, d)| e == 42 && d).count() as u32;
        let handoff_def_count_10 = batch_def_flags.iter().filter(|&&(e, d)| e == 10 && d).count() as u32;
        assert_eq!(handoff_def_count_42, 1);
        assert_eq!(handoff_def_count_10, 1);
        assert_eq!(tier.deferred_count(0, 42), handoff_def_count_42);
        assert_eq!(tier.deferred_count(0, 10), handoff_def_count_10);
    }

    #[test]
    fn adapt_score_weights_deferred_ranks() {
        for j in 0..6 {
            assert_eq!(adapt_score_inc(j, None, 0.25), 1.0);
            assert_eq!(adapt_score_inc(j, Some(3), 1.0), 1.0);
            let expected = if j < 3 { 1.0 } else { 0.25 };
            assert_eq!(adapt_score_inc(j, Some(3), 0.25), expected);
        }
        assert_eq!(adapt_score_inc(0, Some(0), 0.25), 0.25);
    }

    #[test]
    fn parse_adapt_defer_weight_validates_inputs() {
        assert_eq!(parse_adapt_defer_weight(None), 0.25);
        assert_eq!(parse_adapt_defer_weight(Some("NaN")), 0.25);
        assert_eq!(parse_adapt_defer_weight(Some("nan")), 0.25);
        assert_eq!(parse_adapt_defer_weight(Some("inf")), 0.25);
        assert_eq!(parse_adapt_defer_weight(Some("-inf")), 0.25);
        assert_eq!(parse_adapt_defer_weight(Some("-1.0")), 0.25);
        assert_eq!(parse_adapt_defer_weight(Some("-0.001")), 0.25);
        assert_eq!(parse_adapt_defer_weight(Some("not-a-float")), 0.25);
        assert_eq!(parse_adapt_defer_weight(Some("0.0")), 0.0);
        assert_eq!(parse_adapt_defer_weight(Some("0")), 0.0);
        assert_eq!(parse_adapt_defer_weight(Some("1.0")), 1.0);
        assert_eq!(parse_adapt_defer_weight(Some("0.5")), 0.5);
    }

    #[test]
    fn adapt_score_weights_flush_layer_2x_when_warm_score_and_defer_on() {
        let nl = 40;
        for j in 0..6 {
            // Non-final layers: normal defer weighting regardless of warm_score
            let normal = if j < 3 { 1.0 } else { 0.25 };
            assert_eq!(adapt_score_inc_layer(0, nl, j, Some(3), 0.25, true), normal);
            assert_eq!(adapt_score_inc_layer(38, nl, j, Some(3), 0.25, true), normal);
            assert_eq!(adapt_score_inc_layer(38, nl, j, Some(3), 0.25, false), normal);
            // Layer 39 (final flush layer) with warm_score=true and defer active: all 6 ranks weighted 2.0x
            assert_eq!(adapt_score_inc_layer(39, nl, j, Some(3), 0.25, true), 2.0);
            // Layer 39 with warm_score=false (DSX_WARM_SCORE=0): legacy 0.25 discount on ranks 3..5
            assert_eq!(adapt_score_inc_layer(39, nl, j, Some(3), 0.25, false), normal);
            // Without deferral: every layer is already un-deferred, so all ranks stay 1.0
            assert_eq!(adapt_score_inc_layer(39, nl, j, None, 0.25, true), 1.0);
        }
        // Single-layer model edge case: no earlier layers to defer relative to
        assert_eq!(adapt_score_inc_layer(0, 1, 4, Some(3), 0.25, true), 0.25);
    }

    #[test]
    fn tail_skip_default_noop_and_rank5_without_renorm() {
        assert_eq!(parse_tail_skip(None), None);
        assert_eq!(parse_tail_skip(Some("0")), None);
        assert_eq!(parse_tail_skip(Some("6")), None);
        assert_eq!(parse_tail_skip(Some("5")), Some(5));
        assert_eq!(parse_tail_skip(Some("4")), Some(4));

        // Single token, top_k=6: experts 10,11,12,13,14,15; CPU holds {11, 14, 15}, GPU holds {10, 12, 13}.
        let sel = [10, 11, 12, 13, 14, 15];
        let wts = [0.30, 0.25, 0.20, 0.12, 0.08, 0.05];
        let is_cpu = |e: usize, _: bool| matches!(e, 11 | 14 | 15);

        // DSX_TAIL_SKIP=0 (None): all CPU picks kept with exact untouched weights
        let (mut exp0, mut w0, mut dexp0, mut dw0) = (vec![], vec![], vec![], vec![]);
        let n0 = collect_cpu_picks(&sel, &wts, 1, 6, Some(3), parse_tail_skip(Some("0")), is_cpu, &mut exp0, &mut w0, &mut dexp0, &mut dw0);
        assert_eq!(n0, 3);
        assert_eq!((exp0, w0), (vec![11], vec![0.25]));
        assert_eq!((dexp0, dw0), (vec![14, 15], vec![0.08, 0.05]));

        // DSX_TAIL_SKIP=5: rank-5 CPU miss (15) skipped; kept weights (0.25, 0.08) are NOT renormalized
        let (mut exp5, mut w5, mut dexp5, mut dw5) = (vec![], vec![], vec![], vec![]);
        let n5 = collect_cpu_picks(&sel, &wts, 1, 6, Some(3), parse_tail_skip(Some("5")), is_cpu, &mut exp5, &mut w5, &mut dexp5, &mut dw5);
        assert_eq!(n5, 2);
        assert_eq!((exp5, w5), (vec![11], vec![0.25]));
        assert_eq!((dexp5, dw5), (vec![14], vec![0.08]));
    }

    #[test]
    fn tail_skip_window_aware_keep_and_rank4() {
        // Two tokens, top_k=6, all experts on CPU:
        // - Expert 20: token 0 at rank 5, token 1 at rank 2 -> MUST BE KEPT for BOTH tokens (window-aware)
        // - Expert 30: token 0 at rank 4, token 1 not picked -> KEPT for R=5, SKIPPED for R=4
        // - Expert 40: token 1 at rank 5, token 0 not picked -> SKIPPED for both R=5 and R=4
        let sel = [
            1, 2, 3, 4, 30, 20, // tok 0
            5, 6, 20, 7, 8, 40, // tok 1
        ];
        let wts = [
            0.30, 0.22, 0.18, 0.14, 0.10, 0.06,
            0.31, 0.21, 0.17, 0.13, 0.11, 0.07,
        ];
        let is_cpu = |e: usize, _: bool| matches!(e, 20 | 30 | 40);

        let (mut exp5, mut w5, mut dexp5, mut dw5) = (vec![], vec![], vec![], vec![]);
        let n5 = collect_cpu_picks(&sel, &wts, 2, 6, None, Some(5), is_cpu, &mut exp5, &mut w5, &mut dexp5, &mut dw5);
        assert_eq!(n5, 3);
        assert!(dexp5.is_empty() && dw5.is_empty());
        // Expert 20 kept for BOTH tok 0 (0.06) and tok 1 (0.17); Expert 30 kept for tok 0 (0.10, 0.0); Expert 40 dropped.
        // Multi-row passes canonicalize expert order by ascending expert ID for cross-row FP32 isolation.
        assert_eq!(exp5, vec![20, 30]);
        assert_eq!(w5, vec![0.06, 0.17, 0.10, 0.0]);

        let (mut exp4, mut w4, mut dexp4, mut dw4) = (vec![], vec![], vec![], vec![]);
        let n4 = collect_cpu_picks(&sel, &wts, 2, 6, None, Some(4), is_cpu, &mut exp4, &mut w4, &mut dexp4, &mut dw4);
        assert_eq!(n4, 2);
        assert!(dexp4.is_empty() && dw4.is_empty());
        // Under R=4, both 30 (rank 4 only) and 40 (rank 5 only) are skipped; 20 stays for BOTH tokens untouched
        assert_eq!(exp4, vec![20]);
        assert_eq!(w4, vec![0.06, 0.17]);
    }

    #[test]
    fn multi_row_cpu_picks_canonical_order_independent_of_peer_rows() {
        // Row B picks CPU experts [50, 10, 30] at ranks 0..2.
        // Whether Row B sits at row 0 (alone with a dummy) or at row 1 behind a Row A that shares
        // expert 30 at rank 0, Row B's active experts must appear in the exact same order [10, 30, 50].
        let is_cpu = |_: usize, _: bool| true;
        let sel_ref = [50, 10, 30, 60, 70, 80, 1, 2, 3, 4, 5, 6];
        let wts_ref = [0.4, 0.3, 0.2, 0.05, 0.03, 0.02, 0.4, 0.3, 0.2, 0.05, 0.03, 0.02];
        let (mut er, mut wr, mut der, mut dwr) = (vec![], vec![], vec![], vec![]);
        collect_cpu_picks(&sel_ref, &wts_ref, 2, 6, Some(3), None, is_cpu, &mut er, &mut wr, &mut der, &mut dwr);

        let sel_pair = [30, 2, 3, 4, 5, 6, 50, 10, 30, 60, 70, 80];
        let wts_pair = [0.4, 0.3, 0.2, 0.05, 0.03, 0.02, 0.4, 0.3, 0.2, 0.05, 0.03, 0.02];
        let (mut ep, mut wp, mut dep, mut dwp) = (vec![], vec![], vec![], vec![]);
        collect_cpu_picks(&sel_pair, &wts_pair, 2, 6, Some(3), None, is_cpu, &mut ep, &mut wp, &mut dep, &mut dwp);

        let row_seq = |ids: &[usize], ws: &[f32], row: usize| -> Vec<(usize, f32)> {
            ids.iter().enumerate().filter_map(|(i, &e)| {
                let wt = ws[i * 2 + row];
                (wt != 0.0).then_some((e, wt))
            }).collect()
        };
        assert_eq!(row_seq(&er, &wr, 0), vec![(10, 0.3), (30, 0.2), (50, 0.4)]);
        assert_eq!(row_seq(&ep, &wp, 1), vec![(10, 0.3), (30, 0.2), (50, 0.4)]);
        assert_eq!(row_seq(&der, &dwr, 0), row_seq(&dep, &dwp, 1));
    }

    #[test]
    fn aux_pkt_layout_alignment_and_bounds() {
        let dim = 5120usize;
        let lay = AuxPktLayout::new(dim);
        assert_eq!(lay.sel_off, 0);
        assert_eq!(lay.wts_off, 32);
        assert_eq!(lay.xq_off, 64);
        assert_eq!(lay.xd_off, 5184);
        assert_eq!(lay.xs_off, 5312);
        assert_eq!(lay.total_bytes, 5632);
        assert_eq!(lay.xq_off % 64, 0);
        assert_eq!(lay.xd_off % 64, 0);
        assert_eq!(lay.xs_off % 64, 0);
        assert_eq!(lay.total_bytes % 64, 0);
        // No overlap with y_cpu3 or AUX_ROUTE/CPUD/XACK
        let pkt_base = aux_pkt(dim);
        assert_eq!(pkt_base % 64, 0);
        assert!(pkt_base >= y_cpu3(dim) + MAXT * 4 * dim);
        assert!(pkt_base + lay.total_bytes <= AUX_ROUTE);
        assert_eq!(AUX_ROUTE % 64, 0);
        assert!(AUX_ROUTE + 64 <= CPUD);
        assert!(CPUD + 64 <= XACK);
        // Every aux_y slot is 16B-aligned for coalesced float4 direct writeback
        for i in 0..MAX_AUX {
            assert_eq!(aux_y(i, dim) % 16, 0);
        }
    }

    #[test]
    fn aux_fast_env_and_fallback_rules() {
        assert!(parse_aux_fast(None));
        assert!(parse_aux_fast(Some("")));
        assert!(parse_aux_fast(Some("1")));
        assert!(!parse_aux_fast(Some("0")));
        assert!(!parse_aux_fast(Some(" 0 ")));

        // Fast T=1 dp4a layer: both packed input and direct writeback active
        assert_eq!(
            resolve_aux_fast_plan(true, 1, true, true, true),
            AuxFastPlan { use_pkt: true, direct_out: true },
        );
        // DSX_AUX_FAST=0 restores legacy 4-DMA path completely
        assert_eq!(
            resolve_aux_fast_plan(false, 1, true, true, true),
            AuxFastPlan { use_pkt: false, direct_out: false },
        );
        // Multi-token (t > 1, e.g. verify batch) falls back cleanly to legacy 4-DMA path
        for t in [0, 2, 4, 8] {
            assert_eq!(
                resolve_aux_fast_plan(true, t, true, true, true),
                AuxFastPlan { use_pkt: false, direct_out: false },
            );
        }
        // Non-dp4a layer (e.g. DSX_MOE_DP4A=0, T16, Q2_0) falls back cleanly
        assert_eq!(
            resolve_aux_fast_plan(true, 1, false, false, false),
            AuxFastPlan { use_pkt: false, direct_out: false },
        );
        // Main GPU without exp0/dp4a cannot emit pkt, but aux with dp4a down can still use direct writeback
        assert_eq!(
            resolve_aux_fast_plan(true, 1, false, true, true),
            AuxFastPlan { use_pkt: false, direct_out: true },
        );
        // Aux with non-dp4a down still gets packed input if gu is dp4a, and falls back to DtoH for output
        assert_eq!(
            resolve_aux_fast_plan(true, 1, true, true, false),
            AuxFastPlan { use_pkt: true, direct_out: false },
        );
    }

    #[test]
    fn multi_row_nt6_and_nt8_canonical_cpu_and_aux_staging() {
        let dim = 5120usize;
        let top_k = 6usize;
        for nt in [6usize, 8usize] {
            // Exchange buffer byte geometry accommodates all nt rows for sel, wts, x, y_cpu, aux_y, y_cpu2/3.
            assert!(nt <= MAXT);
            assert!(SEL + nt * top_k * 4 <= WTS, "SEL overflows into WTS at nt={nt}");
            assert!(WTS + nt * top_k * 4 <= aux_flag(1), "WTS overflows into aux_flag(1) at nt={nt}");
            assert!(aux_flag(MAX_AUX - 1) + 64 <= X);
            assert!(X + nt * dim * 4 <= X + 32 * dim); // x fits before y_cpu
            assert!(X + 32 * dim + nt * dim * 4 <= aux_y(0, dim)); // y_cpu fits before aux_y(0)
            for i in 0..MAX_AUX {
                assert!(aux_y(i, dim) + nt * dim * 4 <= aux_y(i + 1, dim));
            }
            assert!(y_cpu2(dim) + nt * dim * 4 <= y_cpu3(dim));
            assert!(y_cpu3(dim) + nt * dim * 4 <= aux_pkt(dim));
            assert!(aux_pkt(dim) + AuxPktLayout::new(dim).total_bytes <= AUX_ROUTE);
            // Multi-row batches fall back cleanly to the multi-token aux staging path.
            assert_eq!(
                resolve_aux_fast_plan(true, nt, true, true, true),
                AuxFastPlan { use_pkt: false, direct_out: false },
            );

            // Build deterministic routing picks for nt rows where target_row appears either at row 0 or row nt-1.
            // Target row selects experts [90, 20, 50] immediate (ranks 0..2) and [70, 10, 40] deferred (ranks 3..5).
            let target_sel = [90i32, 20, 50, 70, 10, 40];
            let target_wts = [0.30f32, 0.25, 0.20, 0.12, 0.08, 0.05];
            let make_batch = |target_at: usize| -> (Vec<i32>, Vec<f32>) {
                let mut sel = Vec::with_capacity(nt * top_k);
                let mut wts = Vec::with_capacity(nt * top_k);
                for r in 0..nt {
                    if r == target_at {
                        sel.extend_from_slice(&target_sel);
                        wts.extend_from_slice(&target_wts);
                    } else {
                        // Peer rows share experts 10, 50, 90 at opposite ranks to test cross-row isolation.
                        let base = 100 + (r as i32) * 10;
                        sel.extend_from_slice(&[10, base + 1, 70, 50, 90, base + 2]);
                        wts.extend_from_slice(&[0.32, 0.22, 0.18, 0.14, 0.09, 0.05]);
                    }
                }
                (sel, wts)
            };

            let row_view = |ids: &[usize], ws: &[f32], row: usize| -> Vec<(usize, f32)> {
                ids.iter()
                    .enumerate()
                    .filter_map(|(idx, &e)| {
                        let v = ws[idx * nt + row];
                        (v != 0.0).then_some((e, v))
                    })
                    .collect()
            };

            let (sel_first, wts_first) = make_batch(0);
            let (mut e0, mut w0, mut de0, mut dw0) = (vec![], vec![], vec![], vec![]);
            let picks0 = collect_cpu_picks(
                &sel_first,
                &wts_first,
                nt,
                top_k,
                Some(3),
                None,
                |_, _| true,
                &mut e0,
                &mut w0,
                &mut de0,
                &mut dw0,
            );

            let (sel_last, wts_last) = make_batch(nt - 1);
            let (mut e1, mut w1, mut de1, mut dw1) = (vec![], vec![], vec![], vec![]);
            let picks1 = collect_cpu_picks(
                &sel_last,
                &wts_last,
                nt,
                top_k,
                Some(3),
                None,
                |_, _| true,
                &mut e1,
                &mut w1,
                &mut de1,
                &mut dw1,
            );

            assert_eq!(picks0, (nt * top_k) as u64);
            assert_eq!(picks1, (nt * top_k) as u64);
            // Expert lists are strictly ascending (canonical FP32 reduction order).
            assert!(e0.windows(2).all(|p| p[0] < p[1]), "immediate experts not ascending at nt={nt}");
            assert!(de0.windows(2).all(|p| p[0] < p[1]), "deferred experts not ascending at nt={nt}");
            // Target row sees the exact same canonical sequence regardless of slot position (0 vs nt-1).
            let want_imm = vec![(20, 0.25), (50, 0.20), (90, 0.30)];
            let want_def = vec![(10, 0.08), (40, 0.05), (70, 0.12)];
            assert_eq!(row_view(&e0, &w0, 0), want_imm);
            assert_eq!(row_view(&e1, &w1, nt - 1), want_imm);
            assert_eq!(row_view(&de0, &dw0, 0), want_def);
            assert_eq!(row_view(&de1, &dw1, nt - 1), want_def);
            // Tier hit counting across immediate + deferred lists equals exact total picks (no double count).
            let imm_hits: u64 = (0..e0.len()).map(|idx| list_hits(&w0, nt, idx)).sum();
            let def_hits: u64 = (0..de0.len()).map(|idx| list_hits(&dw0, nt, idx)).sum();
            assert_eq!(imm_hits + def_hits, (nt * top_k) as u64);
        }
    }
}
