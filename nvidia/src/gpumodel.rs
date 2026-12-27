//! Decode on GPU0: the dense half of every layer on the GPU, routed experts on the CPU.
//! Step for step the same math as model.rs's reference (`ref_step`), so the two can be compared per token.

use crate::gguf::GType;
use crate::gpu::{Arg, Buf, Gpu, Kernel, SeatBuf};
use crate::hostcache::{Extent, HostCacheArena};
use crate::model::{Mat, Model, dot, matvec};
use crate::numerics::{round_bf16, silu};
use anyhow::{Context, Result, bail};

mod dspark;
mod looped;
pub mod nvlink;
mod tp2;
mod prefill;
mod slots;
mod vision;
pub use slots::SeqSlot;
pub use dspark::DsparkGpu;
pub use vision::{VisionWeights, encode_image};
pub use prefill::PrefillBufs;
pub use prefill::SpecRows;
pub(crate) use prefill::parse_batch_max;
use std::cell::Cell;
use std::collections::HashMap;

struct DMat {
    buf: Buf,
    scale: Option<Buf>,
    ty: GType,
    rows: usize,
    cols: usize,
    act_fp8: bool,
    /// Q8_0 repacked at upload: buf = int8 [rows][cols], scale = f16 [rows][cols/32] (coalesced 16-byte loads)
    q8r: bool,
    /// DSX_DENSE_Q6: requantized to 6 bits (q6.rs planes): buf = lo nibbles, q6 = (hi codes, sub-scales, super-scales)
    q6: Option<(Buf, Buf, Buf)>,
}

impl DMat {
    /// plane weights (q6 or Q5_K) at row r0: [lo, hi, sc, d] pointers and the (GEMV, f16 dequant) kernels
    fn planes(&self, r0: usize) -> ([u64; 4], &'static str, &'static str) {
        let (hi, sc, d) = self.q6.as_ref().unwrap();
        let k = self.cols;
        if self.ty == GType::Q5K {
            return ([self.buf.ptr + (r0 * k / 2) as u64, hi.ptr + (r0 * k / 8) as u64, sc.ptr + (r0 * k / 16) as u64, d.ptr + (r0 * k / 128 * 2) as u64], "gemv_q5p", "dequant_q5p_f16");
        }
        ([self.buf.ptr + (r0 * k / 2) as u64, hi.ptr + (r0 * k / 4) as u64, sc.ptr + (r0 * k / 16) as u64, d.ptr + (r0 * k / 256 * 2) as u64], "gemv_q6p", "dequant_q6p_f16")
    }

    /// (weight pointer, scale pointer, dequant type id) for rows starting at r0
    fn ptrs(&self, r0: usize) -> (u64, u64, i32) {
        if self.q8r {
            return (self.buf.ptr + (r0 * self.cols) as u64, self.scale.as_ref().unwrap().ptr + (r0 * (self.cols / 32) * 2) as u64, 1008);
        }
        let rb = self.ty.row_bytes(self.cols);
        // FP8: one scale row per 32 weight rows; FP4: one per weight row
        let srow = if self.ty == GType::Fp4 { r0 } else { r0 / 32 };
        let sp = self.scale.as_ref().map_or(0, |s| s.ptr + (srow * (self.cols / 32)) as u64);
        let id = if self.ty == GType::Fp8B32 { 1000 } else { self.ty as u32 as i32 };
        (self.buf.ptr + (r0 * rb) as u64, sp, id)
    }
}

/// Q8_0 blocks -> (int8 [rows][k], f16 bits [rows][k/32])
fn repack_q8(raw: &[u8], rows: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
    let nb = k / 32;
    let mut qs = vec![0u8; rows * k];
    let mut d = vec![0u8; rows * nb * 2];
    for b in 0..rows * nb {
        let blk = &raw[b * 34..b * 34 + 34];
        d[2 * b..2 * b + 2].copy_from_slice(&blk[..2]);
        qs[b * 32..b * 32 + 32].copy_from_slice(&blk[2..]);
    }
    (qs, d)
}

struct DLayer {
    q_a: DMat,
    q_a_norm: Buf,
    q_b: DMat,
    kv: DMat,
    kv_norm: Buf,
    o_a: DMat,
    o_b: DMat,
    sinks: Buf,
    attn_norm: Buf,
    ffn_norm: Buf,
    comp_kv: Option<DMat>,
    comp_gate: Option<DMat>,
    comp_norm: Option<Buf>,
    idx_q_b: Option<DMat>,
    idx_proj: Option<DMat>,
    idx_k: Option<DMat>,
    idx_k_norm: Option<Buf>,
    hc_attn: (DMat, Buf, Buf), // fn (f16), scale, base
    hc_ffn: (DMat, Buf, Buf),
    gate_w: DMat,
    gate_bias: Buf,
    gate_bias_vl: Option<Buf>,
    sh_gate: DMat,
    sh_up: DMat,
    sh_down: DMat,
    engram_kv: Option<DMat>,
    engram_qk: Option<Buf>,
    // caches
    window: Buf,       // bf16 [W][hd]
    comp_cache: Option<SeatBuf>, // FP4 or bf16 [max/ratio][hd] (kv source layers)
    idx_cache: Option<SeatBuf>,  // FP4 or bf16 [max/ratio][idx_dim] (index-key owners)
    comp_state: Option<(Buf, Buf)>, // kv_state, score_state f32 [ratio][hd]
    n_comp: usize,
    n_idx: usize,
}

pub struct GpuModel<'m> {
    tp: Option<tp2::Tp>,
    pub m: &'m Model,
    pub g: Gpu,
    k: HashMap<&'static str, Kernel>,
    layers: Vec<DLayer>,
    head: DMat,
    out_norm: Buf,
    freqs: (Buf, Buf),
    /// the GPU `with_placement_draft` set the DSpark stack's room aside on
    pub draft_gpu: i32,
    // work buffers (T = 1)
    h: Buf,
    x: Buf,
    a: Buf,
    qr: Buf,
    q: Buf,
    kvv: Buf,
    o: Buf,
    r: Buf,
    mix_a: Buf,
    mix_f: Buf,
    /// decode hc mixes on GPU0's par stream: partial sums, and the fork / join events
    hc_part: Buf,
    hc_fork: crate::gpu::Event,
    hc_join: crate::gpu::Event,
    /// DSX_PAR_ATTN fork / join (see attention)
    attn_fork: crate::gpu::Event,
    attn_join: crate::gpu::Event,
    par_attn: bool,
    tmp: Buf,
    tmp2: Buf,
    iq: Buf,
    iw: Buf,
    score: Buf,
    /// split-K attention partials [8 tokens][ATTN_SPLITS tiles][heads][head_dim + 2] f32
    attn_part: Buf,
    nvis: Buf,
    win_idx: Buf,
    comp_idx: Buf,
    logits: Buf,
    lat: Buf,
    actq: Buf,
    pub pos: usize,
    max_ctx: usize,
    comp_src: usize,
    idxk_src: usize,
    topk_rows: Vec<i32>,
    /// DSpark: layers whose input residual `step` copies aside (`capture_hidden`), and where to
    hid_layers: Vec<usize>,
    hid_buf: Option<Buf>,
    /// DSpark: a prompt pass's residuals of its last <= window rows per target layer ([layer][window][hc][dim]) and
    /// (first position, rows) of the last pass that wrote them
    hid_pre: Option<Buf>,
    pub hid_pre_span: (usize, usize),
    candidates: Vec<bool>,
    engram_hist: Vec<i64>,
    /// routed experts on the CPU pool (GSQ block types); None = reference matvec (FP4 checkpoint)
    cpu_moe: Option<crate::cpu::moe::CpuMoe>,
    /// seconds spent in CPU experts / everything else, for profiling
    pub t_experts: f64,
    /// experts resident on the main GPU / on the aux GPUs (each in its own context)
    exp0: Option<crate::experts::GpuExperts>,
    aux: Vec<Aux>,
    out0: Buf,
    /// per-token constants (window slots, visible compressed rows per ratio), uploaded once per token
    tokp: Buf,
    tokp_host: crate::gpu::HostBuf,
    /// device partials for 2-stage GPU greedy argmax ([128] f32 val, [128] u32 idx, [128] u32 nonfinite)
    argmax_part: Buf,
    /// zero-copy device address of [best_idx, had_nonfinite] inside `tokp_host` at `TOKP_ARGMAX_OFF`
    argmax_host_dev: u64,
    /// byte offset inside `tokp_host` for pinned logits D2H staging
    logits_host_off: usize,
    topk: crate::topk::TopK,
    topk_scratch: Buf,
    keep: Buf,
    vector_index: bool,
    compact_index: Option<(Buf, Buf)>, // decode block IDs and (key, position) pairs
    bf16_index: bool,
    prefill_index: prefill::IndexMode,
    parallel_tail: bool,
    topk_k: usize,
    /// compressed rows the current top-k was chosen from: attention reads rows below it (`check_readable`)
    rows_seen: usize,
    /// conversation caches grow with the conversation (`--turn-grow`); None = whole caches
    grow: Option<crate::seats::GrowCfg>,
    /// the main store in pieces: (largest expert, bytes set aside for padding), bytes
    store_pad: (usize, usize),
    /// a row check failed on a whole cache and was logged (once)
    warned_rows: Cell<bool>,
    /// sync-free expert handoff (GGUF models): mapped exchange buffer, CPU worker thread, sequence base
    xch: Option<&'static crate::handoff::Xch>,
    worker: Option<crate::handoff::CpuWorker>,
    arena: Option<&'static crate::experts::Arena>,
    /// adaptive residency (the main GPU's store and fast-linked aux stores): replacements started per token per store
    /// (DSX_ADAPT, default 8; 0 = static placement)
    adapt: usize,
    pub adapt_swaps: usize,
    pub adapt_s: f64,
    /// on_cpu flag changes from adapt_step, applied after the token's sync (the CPU worker may still be running the token)
    adapt_flags: Vec<(usize, bool)>,
    /// automatic tiering (tier.rs): fixed-set stores take run-time moves; moves in flight ((layer, expert), prefetch slot)
    /// automatic tiering state when this model owns it (the first model of the process)
    tier: Option<&'static crate::tier::Tier>,
    tier_swap: bool,
    /// set after a failed run-time move: no further moves this run (tier_step_logged)
    tier_off: bool,
    /// the background thread; stopped and joined when the model is dropped
    tier_thread: Option<crate::tier::Thread>,
    tier_moves: Vec<((usize, usize), usize)>,
    pub tier_swaps: usize,
    /// the main GPU's expert store gives chunks to conversation slots (take turns, dynamic): its residents keep their
    /// arena copies, which the CPU computes them from while their chunk is given up and `take_chunk` refills from
    store_dynamic: bool,
    /// experts whose main-store chunk was given to a conversation slot: their arena copies stay (the CPU computes them
    /// from there, and `take_chunk` refills from them), so tiering's arena moves never take them
    given_up: std::collections::HashSet<(usize, usize)>,
    /// counts every replacement of the conversation state (reset, restore of a snapshot, rewind point or parked
    /// state, slot swap): a cache over the state (DSpark's draft rings) is stale once it changed
    pub state_gen: u64,
    /// decode tokens so far, and the layer whose expert kernels this token times (every tier::SAMPLE_EVERY tokens)
    tier_tokens: u64,
    tier_sample: Option<usize>,
    tev0: Option<[crate::gpu::Event; 2]>,
    /// the main GPU's waits in the sampled layer: before the CPU's experts, after them, after the aux GPUs'
    twait: Option<Vec<crate::gpu::Event>>,
    /// one-token Q8_0 GEMVs on gemv_q8r1 (DSX_Q8R1=0: gemv_q8r, for A/Bs)
    q8r1: bool,
    /// DSX_ENGRAM_FAST=1 (opt-in; default 0): small-T Engram Q8_0 GEMV + serialized warm-row gather
    engram_fast: bool,
    chat_eng_stage: Option<crate::gpu::HostBuf>,
    /// DSX_HEAD_TILES=1 (default): zero-VRAM head_q6_t2..t8 lm_head tiles (0 disables for A/Bs)
    head_tiles: bool,
    /// one-token Q6_K GEMVs on specialized zero-spill T=1 kernels (DSX_Q6_FAST=0: legacy gemv_q6*, for A/Bs)
    q6_fast: bool,
    q6_multi: bool,
    /// DSX_Q6_EXACT=1 subtracts 32 per code, holding v2 reduction order fixed.
    q6_exact: bool,
    /// DSX_Q6_W16=1 (opt-in; default 0): dispatch gemv_q6_w16x2(_bf) on q_b, o_a, and sh_down
    q6_w16: bool,
    /// DSX_FUSE_QAKV=1 (default): fuse q_a + kv into one gemv_q6_w32x2_dual launch (0 disables for A/Bs)
    fuse_qakv: bool,
    /// DSX_GPU_ARGMAX=1 (default): GPU-side greedy argmax into 8-byte mapped pinned host word (0 disables for A/Bs)
    gpu_argmax: bool,
    /// multi-token Q8_0 GEMVs (verify passes, drafts) on gemv_q8r4: with DSpark only (`draft` > 0), DSX_Q8R4=1/0 forces it
    q8r4: bool,
    /// one-token split-k GEMVs on the *_sk1 kernels (DSX_SK1=0: the generic ones, for A/Bs)
    sk1: bool,
    /// one-token deferred decode: injection + post-weights copy inside the combine launch (DSX_COMBINE_FUSED=0: separate)
    combine_fused: bool,
    /// one-token aux handoff fast path: packed quantized input packet + direct pinned writeback (DSX_AUX_FAST=0: legacy 4-DMA)
    aux_fast: bool,
    /// one token: wo_a's rounding inside its GEMV, shared gate + up + swiglu in one launch (DSX_FUSE2=0: separate)
    fuse2: bool,
    /// one token: attention merge + inverse RoPE + fake FP8 in one launch (DSX_FUSE3=0: separate)
    fuse3: bool,
    qb_rope: bool,
    /// one token: the sublayers' closing hc_post inside o_b's GEMV and combine_post (DSX_FUSE4=1; off by default)
    fuse4: bool,
    post_attn_done: bool,
    post_ffn_done: bool,
    warned_nan: bool,
    /// decoded tokens whose logits held an invalid number (the saved conversations are wiped then)
    pub nonfinite: u64,
    /// DSX_ENGRAM_PERSIST=1: persistent threads gather the rows into eng_host (declared first: dropped before it)
    eng_gather: Option<crate::engram_gather::EngramGather>,
    /// pinned staging for this token's Engram rows ([engram layer][rows][dim] f32), shared with `eng_gather`
    /// via `Arc` so detached workers after a poisoned drop can never outlive the pinned allocation.
    eng_host: Option<std::sync::Arc<crate::gpu::HostBuf>>,
    /// DSX_ENGRAM_PREFETCH / DSX_ENGRAM_PREFETCH_STEP (on by default): batched chat steps and verify passes publish
    /// their Engram rows to `eng_gather` before layer 0, and every copy out of `eng_host` goes through `eng_stage`
    /// (0: per-pass gather threads and unguarded copies, as before)
    eng_prefetch_step: bool,
    /// keeps `eng_host` from being rewritten while a copy out of it is still queued (`StageGuard`)
    eng_stage: crate::engram_gather::StageGuard,
    /// the main-stream mark behind the last copy out of `eng_host` (`eng_stage`)
    eng_stage_ev: Option<crate::gpu::OwnedEvent>,
    /// DSX_ROUTE_BIAS=x: per-layer selection bonus x for GPU-resident experts ([layers][E] f32), off by default
    bonus: Option<Buf>,
    pub pb: Option<PrefillBufs>,
    /// Reusable CUDA events owned by `GpuModel` and borrowed by each `PrefillBufs` (0 event churn on reclaim).
    pb_events: prefill::PrefillEvents<crate::gpu::OwnedEvent>,
    chat_bufs: Option<prefill::ChatBatchBufs>,
    /// Verify passes on one conversation (`verify_step_causal`, requested at load by DSX_SPEC_SUFFIX=1 or
    /// DSX_SPEC_CAUSAL=1): spill rows behind every window ring (0 = not requested), the passes' scratch, and the
    /// pass waiting for `spec_commit`.
    spec_spill: usize,
    spec: Option<prefill::SpecBufs>,
    spec_pass: Option<prefill::SpecPass>,
    /// Parameters for on-demand `PrefillBufs` allocation when `reclaim_prefill` frees them during decode.
    pb_cfg: Option<PrefillCfg>,
    /// DSX_DECODE_RECLAIM_PREFILL (default 1): release `PrefillBufs` during decode and lend its VRAM to `exp0`.
    reclaim_prefill: bool,
    /// Minimum main-GPU free VRAM preserved while toggling `PrefillBufs` <-> `exp0` chunks.
    reclaim_reserve: usize,
    /// take turns: conversation slots and rewind-point buffers reserved at load (`take_turn_reserve`)
    turn_slots: Vec<SeqSlot>,
    turn_snaps: Vec<Snapshot>,
    /// > 0 while a verify pass runs: prefill's experts go through the decode handoff
    verify_t: usize,
    /// speculative verify passes: the state before the pass (rewound for rejected tokens) and each ratio-2 compressor
    /// layer's per-token kv / score rows from the pass ([layer][2][MAXT][hd] f32), for the carried half pair
    vsnap: Option<Snapshot>,
    vrows: Option<Buf>,
    vpass: Option<(usize, usize, Vec<(usize, usize)>)>, // (first position, tokens, counters after the pass)
    /// DSX_PREGATE=1 (decode statistics): layer L+1's router applied to layer L's expert input, top-8 per layer, next to
    /// the actual top-6 ([layer][16] i32: 8 predicted, 6 actual); counted per token into pregate_stats
    pregate: Option<Buf>,
    /// [picks, predicted in top-6, predicted in top-8, CPU picks, CPU picks predicted in top-8]
    pub pregate_stats: [u64; 5],
    /// DSX_DEFER: each layer's ffn output mix (post, 4 f32) by layer parity, so its deferred experts can enter the
    /// residual with their own layer's weights one layer later
    dpost: Buf,
    /// image spans of the current prompt: (first position, span rows [len][dim] f32)
    pub images: Vec<(usize, Vec<f32>)>,
    /// image rows of the chunk being prefilled, chunk-local [lo, hi)
    img_rows: Vec<(usize, usize)>,
    skip_experts: bool,
    prof_host: bool,
    /// the exchange's address in the main GPU's context
    xch_dev: u64,
    /// the main GPU's host -> device GB/s (weighs its share of prefill's streamed experts against streaming aux GPUs)
    main_gbs: f64,
    seq_base: u32,
    /// Set permanently if a forward pass fails after publishing any route or aux-GPU handoff work,
    /// preventing subsequent calls from reusing `seq_base` values against a desynchronized worker.
    handoff_poisoned: bool,
    pub n_routed: [usize; 3], // routed expert evaluations served by the main GPU, the aux GPUs, the CPU
    /// DSX_EVPROF=1: owned timed events per decode layer on the main GPU ([layer][EV_N]) and each aux GPU; ms sums per stage
    ev0: Vec<crate::gpu::OwnedEvent>,
    /// DSX_EVPROF=1: per-seat owned timed events inside `chat_attention` ([layer][seat][EV_CHAT_N])
    ev_chat: Vec<crate::gpu::OwnedEvent>,
    /// True only while `step_batch_chats` is executing `run_layers` with `DSX_EVPROF` active
    chat_ev_active: bool,
    /// Latched on any non-fatal CUDA event record error so optional profiling disables cleanly after the step
    evprof_failed: Cell<bool>,
    pub evprof: Option<std::collections::BTreeMap<&'static str, f64>>,
    /// DSX_EVPROF=1: per-stage ms sums for batched chat decode (`step_batch_chats`), keyed by batch size (2..=8)
    pub evprof_batch: Option<std::collections::BTreeMap<usize, std::collections::BTreeMap<&'static str, f64>>>,
    /// DSX_EVPROF=1: the same per-stage ms sums for verify passes on one conversation (`verify_step_causal`), keyed
    /// by the rows of the pass (2..=4); `spec_ev` routes a collection here
    pub evprof_spec: Option<std::collections::BTreeMap<usize, std::collections::BTreeMap<&'static str, f64>>>,
    spec_ev: bool,
    spin_wait: bool,
    /// DSX_PROF=1: seconds per section (synchronizing after each), summed over steps
    pub prof: Option<std::collections::BTreeMap<&'static str, f64>>,
    /// the loop adapter (`--loop`): its weights, rings and row buffers; None runs every layer once
    lp: Option<looped::GpuLoop>,
    /// the visit being enqueued: its index in the token's walk, its pass and its LoRA
    cur_visit: usize,
    cur_pass: usize,
    cur_lora: Option<looped::LoraPtrs>,
}

/// A GPU besides the main one, holding routed experts only: decode experts through the exchange, its share of
/// prefill on shipped activations.
struct Aux {
    peer: Option<nvlink::Link>,
    g: Gpu,
    exp: crate::experts::GpuExperts,
    pre: Option<prefill::AuxPrefill>,
    /// the exchange's address in this GPU's context
    xdev: u64,
    /// replacements at run time like the main GPU's store (its host link is at least half as fast as the main one's;
    /// slower links keep a static hot set)
    adaptive: bool,
    /// Peer input preparation + push, timed entirely on the main device.
    send_ev: Vec<[crate::gpu::OwnedEvent; 2]>,
    /// DSX_EVPROF: [layer][4] owned timed events
    ev: Vec<crate::gpu::OwnedEvent>,
    /// tiering: timed events around one sampled layer's experts
    tev: Option<[crate::gpu::Event; 2]>,
}

/// A visible GPU as placement sees it.
#[derive(Clone, Debug)]
pub struct GpuInfo {
    pub ordinal: i32,
    pub name: String,
    pub total: usize,
    /// host -> device GB/s from pinned memory (the link: x16 vs x4)
    pub h2d_gbs: f64,
}

/// Every visible GPU (DSX_GPUS="0,2" limits them): memory and measured host -> device bandwidth.
pub fn probe_gpus() -> Result<Vec<GpuInfo>> {
    let only: Option<Vec<i32>> = std::env::var("DSX_GPUS").ok().map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect());
    let ords: Vec<i32> = (0..Gpu::count()?).filter(|i| only.as_ref().is_none_or(|o| o.contains(i))).collect();
    crate::gpu::pick_kernels(&ords)?;
    let gs: Vec<Gpu> = ords.iter().map(|&o| Gpu::new(o)).collect::<Result<_>>()?;
    let Some(g0) = gs.first() else { bail!("no CUDA devices") };
    g0.bind();
    let stage = crate::gpu::HostBuf::new(64 << 20)?;
    gs.iter().map(|g| Ok(GpuInfo { ordinal: g.ordinal, name: g.name.clone(), total: g.mem_info()?.1, h2d_gbs: g.h2d_gbs(&stage)? })).collect()
}

/// The main GPU (dense weights, KV, prefill, the expert cache that swaps): the best host link, within 15%, then
/// the most memory. DSX_MAIN_GPU=<ordinal> picks one (for comparisons: a GPU with faster memory but a slower host link).
pub fn pick_main(gpus: &[GpuInfo]) -> i32 {
    if let Some(o) = std::env::var("DSX_MAIN_GPU").ok().and_then(|v| v.trim().parse::<i32>().ok()) {
        if gpus.iter().any(|g| g.ordinal == o) {
            return o;
        }
        eprintln!("DSX_MAIN_GPU={o}: no such GPU, picking by host link");
    }
    let best = gpus.iter().map(|g| g.h2d_gbs).fold(0.0, f64::max);
    gpus.iter().filter(|g| g.h2d_gbs >= 0.85 * best).max_by_key(|g| g.total).map_or(0, |g| g.ordinal)
}

/// Where routed experts live besides the CPU.
#[derive(Clone, Debug)]
pub struct Placement {
    /// < 0: everything the main GPU has free after the dense half, caches and prefill buffers, minus `-gpu0_gb` GB
    /// of headroom
    pub gpu0_gb: f64,
    /// per aux GPU (every visible GPU but the main one); < 0: its free memory minus that headroom; 0 = no aux GPUs
    pub aux_gb: f64,
    /// CPU experts copied into a hugepage RAM arena (the rest stay in the mmapped file)
    pub arena_gb: f64,
    /// prefill chunk (tokens per pass); 0 = no prefill buffers
    pub prefill_chunk: usize,
    /// expert hotness ranking (rank.json: [[layer, expert, tokens], ...] hottest first); GPUs take the hottest,
    /// then the arena, the coldest stay in the file. None = layer-major round robin.
    pub rank: Option<std::path::PathBuf>,
}

const ENG_Q8: [&str; 8] = ["engram_q8_t1", "engram_q8_t2", "engram_q8_t3", "engram_q8_t4",
                          "engram_q8_t5", "engram_q8_t6", "engram_q8_t7", "engram_q8_t8"];
const HEAD_Q6: [&str; 7] = [
    "head_q6_t2", "head_q6_t3", "head_q6_t4", "head_q6_t5", "head_q6_t6", "head_q6_t7", "head_q6_t8",
];

// DSpark shares the main table but its block rows are always BF16. Keep
// every key identical to its CUDA symbol and dispatch only at cache reads.
fn main_kernels<T>(mut load: impl FnMut(&'static str) -> Result<T>) -> Result<HashMap<&'static str, T>> {
    let mut k = HashMap::new();
    for &name in KERNELS {
        k.insert(name, load(name)?);
        if let Some(packed) = packed_reader(name) {
            k.insert(packed, load(packed)?);
        }
    }
    k.insert("pack_fp4_cache", load("pack_fp4_cache")?);
    Ok(k)
}

fn packed_reader(name: &str) -> Option<&'static str> {
    Some(match name {
        "sparse_attn" => "sparse_attn_fp4",
        "sparse_attn_tile" => "sparse_attn_tile_fp4",
        "prefill_indexer_score_bf16" => "prefill_indexer_score_bf16_fp4",
        "pf_packed_tc" => "pf_packed_tc_fp4",
        "indexer_score" => "indexer_score_fp4",
        "indexer_score_vec" => "indexer_score_vec_fp4",
        "indexer_compact" => "indexer_compact_fp4",
        "indexer_compact_vec" => "indexer_compact_vec_fp4",
        "indexer_score_bf16" => "indexer_score_bf16_fp4",
        "indexer_score_bf16_parallel" => "indexer_score_bf16_parallel_fp4",
        _ => return None,
    })
}

#[inline]
fn cache_reader(name: &'static str) -> &'static str {
    if crate::fp4_cache::layout().packed() {
        packed_reader(name).expect("cache reader requires an FP4 kernel")
    } else {
        name
    }
}

pub const KERNELS: &[&str] = &[
    "prefill_indexer_score_bf16", "pf_keep_ids", "pf_packed_tc", "dequant_q6p_f16_ld",
    ENG_Q8[0], ENG_Q8[1], ENG_Q8[2], ENG_Q8[3], ENG_Q8[4], ENG_Q8[5], ENG_Q8[6], ENG_Q8[7],
    HEAD_Q6[0], HEAD_Q6[1], HEAD_Q6[2], HEAD_Q6[3], HEAD_Q6[4], HEAD_Q6[5], HEAD_Q6[6],
    "gemv_q8_0", "gemv_f16", "gemv_f32", "rmsnorm", "round_bf16", "rope", "fake_fp8", "fake_fp4", "hc_mixes", "hc_pre",
    "hc_post", "sparse_attn", "sparse_attn_tile", "sparse_attn_merge", "store_bf16", "indexer_score", "indexer_score_vec", "indexer_compact", "indexer_compact_vec", "indexer_score_bf16", "indexer_score_bf16_parallel", "compress_pool", "router_topk", "swiglu", "add_inplace",
    "engram_gate", "scale_bf16", "gemv_fp8b32", "gemv_fp8b32_o", "gemv_fp4", "dsp_argmax_add", "gemv_fp4_sel", "dsp_moe_sum", "dsp_gather_bf16", "dsp_count", "gemv_bf16", "fake_fp8_copy", "gemv_q2_0", "gemv_ptq1_0", "gemv_q3_k", "publish_route", "combine_experts", "spin_wait", "rope_pos", "compress_pairs", "gather_f16", "swiglu_rows_f16", "scatter_add", "engram_gate_t", "dequant_f16", "dequant_f16_iq8", "dequant_t16_f16", "t16_pre", "t16_post", "to_f16", "ring_scatter", "pack_f16", "gemv_q8r", "gemv_q8r4", "hc_dots", "hc_dots_t", "hc_finish", "hc_finish_w", "gemv_q8g", "hc_pre_mb", "hc_post_mb", "to_bf16", "gemv_q8r_sk", "gemv_f16_sk", "gemv_bf16_sk", "gemv_f32_sk", "hc_part", "hc_reduce", "gemv_q6p", "dequant_q6p_f16", "gemv_q5p", "dequant_q5p_f16", "gemv_q6g4", "gemv_q6g8", "gemv_q6m2", "gemv_q6m4", "gemv_q6m8", "gemv_q6s8", "gemv_q5p4",
    "fwht_rows_f16", "hc_reduce_finish", "kv_norm_rope_store", "add_noise_rows", "hc_add_post", "hc_add_post_rows", "hc_pre_norm", "router_publish", "gemv_q8r1", "gemv_bf16_sk1", "gemv_f16_sk1", "gemv_q8r_sk1", "combine_post", "gemv_q8g_bf", "gemv_q8r_gu", "sparse_attn_merge_rf", "gemv_q8r1_rope", "gemv_q8r1_post", "vit_rmsnorm", "vit_bias_add", "vit_rope_split", "vit_softmax", "vit_heads_merge", "vit_swiglu", "vit_unfold3", "vit_gelu_bias", "vit_to_bf16",
    "lora_down", "lora_up", "loop_entry_z", "loop_entry_out", "loop_cd",
    "gemv_q6_w32", "gemv_q6_w8", "gemv_q6_w32_bf", "gemv_q6_w32_post", "gemv_q6_gu_swiglu_1",
    "gemv_q6_w32_exact", "gemv_q6_w8_exact", "gemv_q6_w32_bf_exact", "gemv_q6_w32_post_exact", "gemv_q6_gu_swiglu_exact",
    "gemv_q6_w32x2", "gemv_q6_w8x2", "gemv_q6_w16x2", "gemv_q6_w32x2_bf", "gemv_q6_w16x2_bf", "gemv_q6_w32x2_post",
    "gemv_q6_w32x2_exact", "gemv_q6_w8x2_exact", "gemv_q6_w16x2_exact", "gemv_q6_w32x2_bf_exact", "gemv_q6_w16x2_bf_exact", "gemv_q6_w32x2_post_exact",
    "gemv_q6_w32x2_dual", "gemv_q6_w32x2_dual_exact",
    "argmax_f32_p1", "argmax_f32_p2",
    "kv_norm_rope_store_batch", "hc_post_mb_rows", "hc_pre_norm_rows",
    "hc_part_t4", "hc_part_t8", "hc_reduce_finish_t",
    "gemv_q6_sk_m2", "gemv_q6_sk_m4", "gemv_q6_sk_m8",
    "gemv_f16_sk4", "gemv_bf16_sk4", "gemv_f32_sk4", "gemv_q8r_sk4",
];

fn f32buf(g: &Gpu, v: &[f32]) -> Result<Buf> {
    g.upload(v)
}

// Decode runs on the selected main GPU, regardless of the auxiliary cards.
fn decode_bf16_enabled(setting: Option<&str>, pre_sm80: bool) -> bool {
    match setting {
        Some("1") if pre_sm80 => {
            eprintln!("DSX_INDEXER_BF16=1 requires SM80+, using standard decode scoring");
            false
        }
        None | Some("" | "auto" | "1") => !pre_sm80,
        Some("0") => false,
        Some(_) => {
            eprintln!("Expected DSX_INDEXER_BF16=0, 1 or auto, using standard decode scoring");
            false
        }
    }
}

fn decode_compact_enabled(setting: Option<&str>) -> bool {
    match setting {
        None | Some("" | "1") => true,
        Some("0") => false,
        Some(_) => {
            eprintln!("Expected DSX_INDEXER_COMPACT=0 or 1, enabling compact decode indexer");
            true
        }
    }
}

/// Default VMM chunk size (256 MiB) when `exp0` is chunked solely for decode-time `PrefillBufs` reclaim.
const RECLAIM_CHUNK_BYTES: usize = 256 << 20;

#[derive(Clone, Copy, Debug)]
struct PrefillCfg {
    tmax: usize,
    max_ctx: usize,
    cone: usize,
}

fn decode_reclaim_prefill_enabled(setting: Option<&str>) -> bool {
    match setting {
        None | Some("" | "1") => true,
        Some("0") => false,
        Some(_) => {
            eprintln!("Expected DSX_DECODE_RECLAIM_PREFILL=0 or 1, enabling decode prefill reclaim");
            true
        }
    }
}

/// Decide whether decode-time `PrefillBufs` reclamation is eligible.
/// Requires an actual RAM arena (`arena_gb > 0.0`): `take_chunk()` restores evicted main-GPU
/// expert chunks from `self.arena`, so enabling reclaim without an arena would map empty chunks.
#[allow(clippy::too_many_arguments)]
fn reclaim_prefill_eligible(
    env_setting: Option<&str>,
    prefill_chunk: usize,
    draft: usize,
    gpu0_gb: f64,
    arena_gb: f64,
    has_cpu_moe: bool,
    sync_moe: bool,
) -> bool {
    decode_reclaim_prefill_enabled(env_setting)
        && prefill_chunk > 0
        && draft == 0
        && gpu0_gb < 0.0
        && arena_gb > 0.0
        && has_cpu_moe
        && !sync_moe
}

fn validate_tokp_window(window: usize) -> Result<()> {
    let max_window = (TOKP_DEV_LEN.min(TOKP_ARGMAX_OFF / 4)).saturating_sub(2);
    debug_assert_eq!(max_window, 254);
    anyhow::ensure!(
        (1..=max_window).contains(&window),
        "window {window} outside supported device tokp capacity (1..={max_window})"
    );
    Ok(())
}

fn decode_parallel_tail_enabled(setting: Option<&str>) -> bool {
    match setting {
        None | Some("" | "1") => true,
        Some("0") => false,
        Some(_) => {
            eprintln!("Expected DSX_INDEXER_PARALLEL_TAIL=0 or 1, enabling parallel BF16 indexer tail");
            true
        }
    }
}

fn q6_w16_enabled(setting: Option<&str>) -> bool {
    matches!(setting.map(str::trim), Some("1"))
}

fn engram_fast_enabled(setting: Option<&str>) -> bool {
    matches!(setting.map(str::trim), Some("1"))
}

/// `StageGuard`'s view of the main GPU: the copy and its mark on the main stream.
struct EngStageOps<'a> {
    g: &'a Gpu,
    ev: crate::gpu::Event,
}

impl crate::engram_gather::StageOps for EngStageOps<'_> {
    fn h2d(&mut self, dst: u64, src: *const u8, bytes: usize) -> Result<()> {
        self.g.htod_ptr(dst, src, bytes)
    }
    fn record_done(&mut self) -> Result<()> {
        self.g.record(self.ev, false)
    }
    fn is_done(&mut self) -> Result<bool> {
        self.g.done(self.ev)
    }
}

fn head_tiles_enabled(setting: Option<&str>) -> bool {
    !matches!(setting.map(str::trim), Some("0"))
}

fn decode_vec_enabled(setting: Option<&str>) -> bool {
    match setting {
        None | Some("" | "1") => true,
        Some("0") => false,
        Some(_) => {
            eprintln!("Expected DSX_INDEXER_VEC=0 or 1, enabling vectorized decode indexer");
            true
        }
    }
}

impl<'m> GpuModel<'m> {
    pub fn new(m: &'m Model, ordinal: i32, max_ctx: usize) -> Result<GpuModel<'m>> {
        Self::with_placement(m, ordinal, max_ctx, Placement { gpu0_gb: 0.0, aux_gb: 0.0, arena_gb: 0.0, prefill_chunk: 0, rank: None })
    }

    /// `ordinal` < 0: pick the main GPU by measurement (pick_main); every other GPU becomes an aux expert store
    /// unless `pl.aux_gb` is 0.
    pub fn with_placement(m: &'m Model, ordinal: i32, max_ctx: usize, pl: Placement) -> Result<GpuModel<'m>> {
        Self::with_placement_draft(m, ordinal, max_ctx, pl, 0)
    }

    /// `with_placement`, leaving `draft` bytes for the DSpark stack on one GPU before experts fill them: the aux GPU
    /// with the most expert room when the stack takes at most a quarter of it (an aux GPU holds colder experts than
    /// the main one, and the draft then runs beside the main GPU instead of taking its memory), else the main GPU.
    /// DSX_DSPARK_GPU=<ordinal> picks one. The choice is `draft_gpu`.
    pub fn with_placement_draft(m: &'m Model, ordinal: i32, max_ctx: usize, pl: Placement, draft: usize) -> Result<GpuModel<'m>> {
        Self::with_placement_turns(m, ordinal, max_ctx, pl, draft, 0, 0, false, None)
    }

    /// `with_placement_draft`, plus `extra_slots` conversation slots and `snapshots` rewind-point buffers on the main
    /// GPU for the take-turns runner (`take_turn_reserve`), allocated before the experts take the rest of its memory.
    /// `dynamic`: the main GPU's expert store is built in chunks of one conversation's size (`turn_chunk_bytes`), so
    /// conversations can take memory from it while they exist (`give_chunk` / `take_chunk`).
    /// `grow` (with `dynamic`): the conversation caches, this model's own included, start without memory and grow
    /// (`map_seat`), and the store's chunks are `grow.piece` bytes.
    #[allow(clippy::too_many_arguments)]
    pub fn with_placement_turns(m: &'m Model, ordinal: i32, max_ctx: usize, pl: Placement, draft: usize, extra_slots: usize, snapshots: usize, dynamic: bool, grow: Option<crate::seats::GrowCfg>) -> Result<GpuModel<'m>> {
        let load = |allow_tp| Self::load_placement(m, ordinal, max_ctx, pl.clone(), draft, extra_slots, snapshots, dynamic, grow, allow_tp);
        match load(true) {
            Err(e) if e.is::<tp2::NoPlacement>() && std::env::var_os("DSX_NVLINK_TP2").is_none() => {
                // The failed load has dropped its shards before this retry. No
                // worker threads have started and no environment is mutated.
                eprintln!("{e:#}; retrying unsharded placement");
                load(false)
            }
            result => result,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn load_placement(m: &'m Model, ordinal: i32, max_ctx: usize, pl: Placement, draft: usize, extra_slots: usize, snapshots: usize, dynamic: bool, grow: Option<crate::seats::GrowCfg>, allow_tp: bool) -> Result<GpuModel<'m>> {
        anyhow::ensure!(grow.is_none() || (dynamic && extra_slots == 0), "growing conversation seats need dynamic slots");
        let probe = if ordinal < 0 || pl.aux_gb != 0.0 { probe_gpus()? } else { vec![] };
        let ordinal = if ordinal >= 0 { ordinal } else { pick_main(&probe) };
        if probe.len() > 1 {
            for p in &probe {
                eprintln!("GPU{} {}: {:.1} GB, host link {:.1} GB/s{}", p.ordinal, p.name, p.total as f64 / 1e9, p.h2d_gbs, if p.ordinal == ordinal { " (main)" } else { "" });
            }
        }
        let g = Gpu::new(ordinal)?;
        let packed = crate::fp4_cache::layout().packed();
        anyhow::ensure!(!packed || m.cfg.kv_sources.is_empty() || (m.cfg.head_dim, m.cfg.idx_dim) == (512, 128),
            "packed cache requires 512/128 channels, use DSX_FP4_CACHE=0 for other layouts");
        let mut k = main_kernels(|name| g.kernel(name))?;
        prefill::load_optional_kernels(&g, &mut k)?;
        let c = &m.cfg;
        let batch_decode = std::env::var("DSX_BATCH_DECODE").ok();
        let batch_max_env = std::env::var("DSX_BATCH_MAX").ok();
        let compact_slots = prefill::planned_chat_batch_cap(
            snapshots,
            batch_decode.as_deref(),
            batch_max_env.as_deref(),
            false,
        )?
        .unwrap_or(prefill::DEFAULT_CHAT_BATCH)
        .max(prefill::DEFAULT_CHAT_BATCH);
        // The producer and every consumer must use the same position space.
        let compact_index = if decode_compact_enabled(std::env::var("DSX_INDEXER_COMPACT").ok().as_deref())
            && max_ctx > crate::topk::CHUNK
            && (c.idx_heads, c.idx_dim, c.cand_block, c.cand_blocks, c.idx_topk) == (32, 128, 8, crate::topk::CHUNK / 8, 512)
            && c.index_sources.contains(&c.cand_layer)
            && c.index_sources.iter().filter(|&&i| i >= c.cand_layer).all(|&i| m.layers.get(i).is_some_and(|l| l.ratio == 1))
        {
            // Reserve per-seat candidate-block ID slots sized to the configured batch cap (default 4, up to 8)
            // so batched chat decode never aliases.
            Some((g.alloc(compact_slots * c.cand_blocks * 4)?, g.alloc(crate::topk::CHUNK * 8)?))
        } else {
            None
        };
        let dense_q6 = std::env::var_os("DSX_DENSE_Q6").is_some();
        let up = |w: &Mat| -> Result<DMat> {
            if w.ty == GType::Q8_0 && dense_q6 && w.cols % 256 == 0 {
                // decode the Q8_0 rows, requantize to 6 bits (ggml's Q6_K algorithm), upload as planes
                let (rows, k) = (w.rows, w.cols);
                let (mut lo, mut hi, mut sc, mut d) = (vec![0u8; rows * k / 2], vec![0u8; rows * k / 4], vec![0i8; rows * k / 16], vec![0u16; rows * k / 256]);
                use rayon::prelude::*;
                lo.par_chunks_mut(k / 2).zip(hi.par_chunks_mut(k / 4)).zip(sc.par_chunks_mut(k / 16)).zip(d.par_chunks_mut(k / 256)).enumerate().for_each(|(r, (((lo, hi), sc), d))| {
                    let mut x = vec![0f32; k];
                    w.dequant(r, &mut x);
                    crate::q6::quantize_row(&x, lo, hi, sc, d);
                });
                return Ok(DMat { buf: g.upload(&lo)?, scale: None, ty: w.ty, rows, cols: k, act_fp8: w.act_fp8, q8r: false, q6: Some((g.upload(&hi)?, g.upload(&sc)?, g.upload(&d)?)) });
            }
            if w.ty == GType::Q6K {
                // llama.cpp Q6_K (e.g. Unsloth's attention / head): the same codes, scales and d in the q6 planes, exact
                let (rows, k) = (w.rows, w.cols);
                let (mut lo, mut hi, mut sc, mut d) = (vec![0u8; rows * k / 2], vec![0u8; rows * k / 4], vec![0i8; rows * k / 16], vec![0u16; rows * k / 256]);
                use rayon::prelude::*;
                lo.par_chunks_mut(k / 2).zip(hi.par_chunks_mut(k / 4)).zip(sc.par_chunks_mut(k / 16)).zip(d.par_chunks_mut(k / 256)).enumerate().for_each(|(r, (((lo, hi), sc), d))| {
                    crate::q6::from_q6k_row(w.row(r), lo, hi, sc, d);
                });
                return Ok(DMat { buf: g.upload(&lo)?, scale: None, ty: w.ty, rows, cols: k, act_fp8: w.act_fp8, q8r: false, q6: Some((g.upload(&hi)?, g.upload(&sc)?, g.upload(&d)?)) });
            }
            if w.ty == GType::Q5K {
                // llama.cpp Q5_K (shared experts in some layers): exact 5-bit planes (q6.rs from_q5k_row)
                let (rows, k) = (w.rows, w.cols);
                let (mut lo, mut hb, mut sm, mut dd) = (vec![0u8; rows * k / 2], vec![0u8; rows * k / 8], vec![0u8; rows * k / 16], vec![0u16; rows * k / 128]);
                use rayon::prelude::*;
                lo.par_chunks_mut(k / 2).zip(hb.par_chunks_mut(k / 8)).zip(sm.par_chunks_mut(k / 16)).zip(dd.par_chunks_mut(k / 128)).enumerate().for_each(|(r, (((lo, hb), sm), dd))| {
                    crate::q6::from_q5k_row(w.row(r), lo, hb, sm, dd);
                });
                return Ok(DMat { buf: g.upload(&lo)?, scale: None, ty: w.ty, rows, cols: k, act_fp8: false, q8r: false, q6: Some((g.upload(&hb)?, g.upload(&sm)?, g.upload(&dd)?)) });
            }
            if w.ty == GType::Q8_0 {
                let (qs, d) = repack_q8(w.bytes(), w.rows, w.cols);
                return Ok(DMat { buf: g.upload(&qs)?, scale: Some(g.upload(&d)?), ty: w.ty, rows: w.rows, cols: w.cols, act_fp8: w.act_fp8, q8r: true, q6: None });
            }
            let scale = if w.scale_bytes().is_empty() { None } else { Some(g.upload(w.scale_bytes())?) };
            Ok(DMat { buf: g.upload(w.bytes())?, scale, ty: w.ty, rows: w.rows, cols: w.cols, act_fp8: w.act_fp8, q8r: false, q6: None })
        };
        let upo = |w: &Option<Mat>| -> Result<Option<DMat>> { w.as_ref().map(up).transpose() };
        // DSX_ENGRAM_FP8=1: an F16 engram wkv goes up as FP8 + 32x32 E8M0 scales (the checkpoint's layout), half the
        // bytes for its bandwidth-bound decode GEMV; only when the conversion is exact (the F16 came from that FP8)
        let engram_fp8 = std::env::var("DSX_ENGRAM_FP8").is_ok_and(|v| v == "1");
        let up_engram = |w: &Option<Mat>| -> Result<Option<DMat>> {
            let Some(w) = w else { return Ok(None) };
            if engram_fp8 && w.ty == GType::F16 {
                let h: &[half::f16] = unsafe { std::slice::from_raw_parts(w.bytes().as_ptr().cast(), w.rows * w.cols) };
                if let Some((q, sc)) = crate::numerics::f16_to_fp8b32(h, w.rows, w.cols) {
                    eprintln!("engram: {} as FP8 (exact), {:.0} MB", w.name, (q.len() + sc.len()) as f64 / 1e6);
                    return Ok(Some(DMat { buf: g.upload(&q)?, scale: Some(g.upload(&sc)?), ty: GType::Fp8B32, rows: w.rows, cols: w.cols, act_fp8: w.act_fp8, q8r: false, q6: None }));
                }
                eprintln!("engram: {} is not exact FP8, kept F16", w.name);
            }
            up(w).map(Some)
        };
        let upv = |v: &Option<Vec<f32>>| -> Result<Option<Buf>> { v.as_ref().map(|v| f32buf(&g, v)).transpose() };
        let f32mat = |v: &[f32], rows: usize| -> Result<DMat> {
            Ok(DMat { buf: g.upload(v)?, scale: None, ty: GType::F32, rows, cols: v.len() / rows, act_fp8: false, q8r: false, q6: None })
        };
        let bf16mat = |v: &[f32], rows: usize| -> Result<DMat> {
            let h: Vec<half::bf16> = v.iter().map(|&x| half::bf16::from_f32(x)).collect();
            debug_assert!(v.iter().zip(&h).all(|(a, b)| b.to_f32() == *a), "router weights are not exact bf16");
            Ok(DMat { buf: g.upload(&h)?, scale: None, ty: GType::BF16, rows, cols: v.len() / rows, act_fp8: false, q8r: false, q6: None })
        };
        let f16mat = f32mat; // hc fn matrices: kept f32 (exact for both F16 GGUF and F32 checkpoint values)
        let bf16zeros = |n: usize| g.alloc_zeroed(n * 2);
        // verify passes on one conversation park their draft rows behind the ring (none unless requested)
        let spec_wanted = crate::spec_suffix::causal_verify_requested();
        let spec_env = crate::spec_suffix::PassEnv::live();
        let mut early_aux = if allow_tp { tp2::peer(&g, m, &probe, pl.aux_gb, draft)? } else { None };
        let mut tp = early_aux
            .as_ref()
            .map(|a| tp2::Tp::new(&g, a, m, pl.prefill_chunk, pl.aux_gb))
            .transpose()
            .map_err(tp2::placement_failure)?;
        g.bind();
        let spec_allowed = tp.is_none() && crate::spec_suffix::causal_allowed(spec_wanted, spec_env);
        if let Some(why) = spec_env.refusal().filter(|_| spec_wanted) {
            eprintln!("verify passes: refused with {why}; DSX_SPEC_SUFFIX / DSX_SPEC_CAUSAL are ignored and decoding stays plain");
        }
        let spec_spill = if spec_allowed { crate::spec_commit::spill_rows(crate::spec_suffix::SPEC_MAX_T) } else { 0 };
        let eng_prefetch_step = crate::engram_gather::step_prefetch_enabled(
            std::env::var("DSX_ENGRAM_PREFETCH").ok().as_deref(),
            std::env::var("DSX_ENGRAM_PREFETCH_STEP").ok().as_deref(),
        );
        // a context-sized cache: `rows` rows of `row_bytes`, whole, or only its addresses when seats grow
        let seat_cache = |ratio: usize, rows: usize, row_bytes: usize, shared: bool| -> Result<SeatBuf> {
            match &grow {
                None => Ok(SeatBuf::whole(g.alloc_zeroed(rows * row_bytes)?)),
                Some(gr) => g.reserve_seat_peer(crate::seats::CacheGeo { ratio, row_bytes, full: rows * row_bytes, step: gr.step_tokens, gran: 1 }, early_aux.as_ref().filter(|_| shared)),
            }
        };
        let ml = crate::memledger::label("layer weights (attention, router, shared expert, Engram projections)");
        let mut layers = vec![];
        for l in &m.layers {
            let ratio = l.ratio.max(1);
            let is_src = c.kv_sources.contains(&l.id);
            if let (Some(tp), Some(other)) = (&mut tp, &early_aux) {
                tp.add(other, &l.q_b, &l.o_a, &l.o_b, &l.sinks).map_err(tp2::placement_failure)?;
                g.bind();
            }
            let proj = |w: &Mat, cols| if tp.is_some() { tp2::shard(&g, w, 0, cols).map_err(tp2::placement_failure) } else { up(w) };
            layers.push(DLayer {
                q_a: up(&l.q_a)?,
                q_a_norm: f32buf(&g, &l.q_a_norm)?,
                q_b: proj(&l.q_b, false)?,
                kv: up(&l.kv)?,
                kv_norm: f32buf(&g, &l.kv_norm)?,
                o_a: proj(&l.o_a, false)?,
                o_b: proj(&l.o_b, true)?,
                sinks: f32buf(&g, &l.sinks)?,
                attn_norm: f32buf(&g, &l.attn_norm)?,
                ffn_norm: f32buf(&g, &l.ffn_norm)?,
                comp_kv: upo(&l.comp_kv)?,
                comp_gate: upo(&l.comp_gate)?,
                comp_norm: upv(&l.comp_norm)?,
                idx_q_b: upo(&l.idx_q_b)?,
                idx_proj: upo(&l.idx_proj)?,
                idx_k: upo(&l.idx_k)?,
                idx_k_norm: upv(&l.idx_k_norm)?,
                // the hc fn matrices are F16 in the GGUF; the reference keeps them as f32 copies of those f16 values
                hc_attn: (f16mat(&l.hc_attn_fn, 24)?, f32buf(&g, &l.hc_attn_scale)?, f32buf(&g, &l.hc_attn_base)?),
                hc_ffn: (f16mat(&l.hc_ffn_fn, 24)?, f32buf(&g, &l.hc_ffn_scale)?, f32buf(&g, &l.hc_ffn_base)?),
                gate_w: bf16mat(&l.gate_w, c.n_experts)?,
                gate_bias: f32buf(&g, &l.gate_bias)?,
                gate_bias_vl: l.gate_bias_vl.as_ref().map(|b| f32buf(&g, b)).transpose()?,
                sh_gate: up(&l.sh_gate)?,
                sh_up: up(&l.sh_up)?,
                sh_down: up(&l.sh_down)?,
                engram_kv: up_engram(&l.engram_kv)?,
                engram_qk: upv(&l.engram_qk)?,
                window: { let _l = crate::memledger::label("sliding-window KV cache"); bf16zeros((c.window + spec_spill) * c.head_dim)? },
                comp_cache: if is_src { let _l = crate::memledger::label("compressed KV cache (sized for --ctx)"); Some(seat_cache(ratio, max_ctx / ratio, crate::fp4_cache::layout().stride(c.head_dim, 16), true)?) } else { None },
                idx_cache: if is_src { let _l = crate::memledger::label("indexer key cache (sized for --ctx)"); Some(seat_cache(ratio, max_ctx / ratio, crate::fp4_cache::layout().stride(c.idx_dim, 32), false)?) } else { None },
                comp_state: if is_src && ratio > 1 {
                    let _l = crate::memledger::label("KV compression state");
                    Some((g.alloc_zeroed(ratio * c.head_dim * 4)?, g.alloc_zeroed(ratio * c.head_dim * 4)?))
                } else {
                    None
                },
                n_comp: 0,
                n_idx: 0,
            });
        }
        drop(ml);
        let d = c.dim;
        let fz = |n: usize| g.alloc_zeroed(n * 4);
        let ml = crate::memledger::label("decode working buffers");
        validate_tokp_window(c.window)?;
        let logits_host_off = (TOKP_H_OFF + c.hc * d * 4).next_multiple_of(256);
        let mut tokp_host = crate::gpu::HostBuf::new((logits_host_off + c.vocab * 4).max(1 << 20))?;
        {
            let pre_base = TOKP_PRE_OFF / 4;
            let pre = &mut tokp_host.as_mut_slice::<f32>()[pre_base..pre_base + 24];
            pre.fill(0.0);
            pre[0] = 1.0;
        }
        let argmax_host_dev = tokp_host.dev_ptr(&g)? + TOKP_ARGMAX_OFF as u64;
        let argmax_part = g.alloc_zeroed(ARGMAX_PARTS * 12)?;
        let gm = GpuModel {
            tp,
            head: { let _l = crate::memledger::label("output head"); up(&m.head)? },
            out_norm: f32buf(&g, &m.out_norm)?,
            freqs: (f32buf(&g, &m.ropes.0.freqs)?, f32buf(&g, &m.ropes.1.freqs)?),
            h: fz(c.hc * d)?,
            x: fz(d)?,
            a: fz(d)?,
            qr: fz(c.q_lora)?,
            q: fz(c.n_heads * c.head_dim)?,
            kvv: fz(c.head_dim)?,
            o: fz(c.n_heads * c.head_dim)?,
            r: fz(c.o_groups * c.o_lora)?,
            mix_a: fz(24)?,
            mix_f: fz(24)?,
            hc_part: fz(crate::handoff::MAXT * 25 * 8)?,
            hc_fork: g.event()?,
            hc_join: g.event()?,
            attn_fork: g.event()?,
            attn_join: g.event()?,
            // window 34: +0.04 ms/token (36.01 -> 36.05 tok/s teacher-forced), under the 0.1 ms bar: opt-in
            par_attn: std::env::var("DSX_PAR_ATTN").is_ok_and(|v| v == "1"),
            tmp: fz(1 << 18)?,
            tmp2: fz(32768)?,
            iq: fz(c.idx_heads * c.idx_dim)?,
            iw: fz(c.idx_heads)?,
            score: fz(max_ctx)?,
            attn_part: fz(8 * ATTN_SPLITS * c.n_heads * (c.head_dim + 2))?,
            nvis: g.alloc_zeroed(4 * 8)?,
            win_idx: g.alloc_zeroed(4 * c.window)?,
            comp_idx: g.alloc_zeroed(4 * c.idx_topk)?,
            logits: fz(c.vocab)?,
            lat: fz(c.head_dim)?,
            actq: fz(8 * 32768)?,
            out0: fz(crate::handoff::MAXT * c.dim)?, // [t][dim]: verify passes run up to MAXT tokens
            tokp: g.alloc_zeroed(4 * TOKP_DEV_LEN)?,
            tokp_host,
            argmax_part,
            argmax_host_dev,
            logits_host_off,
            topk: crate::topk::TopK::new(&g)?,
            // shared by decode (1 row) and the prefill indexer (up to prefill::SUB rows per pass)
            topk_scratch: g.alloc_zeroed(crate::topk::TopK::topk_scratch(max_ctx, c.idx_topk, prefill::SUB).max(crate::topk::TopK::blocks_scratch(max_ctx, c.cand_block, c.cand_blocks, prefill::SUB)).max(64))?,
            keep: g.alloc_zeroed(max_ctx / c.cand_block + 64)?,
            vector_index: decode_vec_enabled(std::env::var("DSX_INDEXER_VEC").ok().as_deref()),
            compact_index,
            prefill_index: prefill::IndexMode::from_env(g.is_pre_sm80(), c),
            bf16_index: decode_bf16_enabled(std::env::var("DSX_INDEXER_BF16").ok().as_deref(), g.is_pre_sm80()),
            parallel_tail: decode_parallel_tail_enabled(std::env::var("DSX_INDEXER_PARALLEL_TAIL").ok().as_deref()),
            topk_k: 0,
            rows_seen: 0,
            grow,
            store_pad: (0, 0),
            warned_rows: Cell::new(false),
            xch: None,
            worker: None,
            arena: None,
            adapt: std::env::var("DSX_ADAPT").ok().and_then(|v| v.parse().ok()).unwrap_or(8),
            adapt_swaps: 0,
            adapt_s: 0.0,
            adapt_flags: vec![],
            tier: None,
            tier_swap: false,
            tier_off: false,
            tier_thread: None,
            tier_moves: vec![],
            tier_swaps: 0,
            store_dynamic: false,
            given_up: Default::default(),
            state_gen: 0,
            tier_tokens: 0,
            tier_sample: None,
            tev0: None,
            twait: None,
            engram_fast: engram_fast_enabled(std::env::var("DSX_ENGRAM_FAST").ok().as_deref()),
            chat_eng_stage: None,
            head_tiles: head_tiles_enabled(std::env::var("DSX_HEAD_TILES").ok().as_deref()),
            q8r1: std::env::var("DSX_Q8R1").map_or(true, |v| v != "0"),
            q6_multi: std::env::var("DSX_Q6_MULTITOK").map_or(true, |v| v != "0"),
            q6_fast: std::env::var("DSX_Q6_FAST").map_or(true, |v| v != "0"),
            q6_exact: std::env::var("DSX_Q6_EXACT").is_ok_and(|v| v == "1"),
            q6_w16: q6_w16_enabled(std::env::var("DSX_Q6_W16").ok().as_deref()),
            fuse_qakv: std::env::var("DSX_FUSE_QAKV").map_or(true, |v| v != "0"),
            gpu_argmax: std::env::var("DSX_GPU_ARGMAX").map_or(true, |v| v != "0"),
            q8r4: std::env::var("DSX_Q8R4").map_or(draft > 0, |v| v != "0"),
            sk1: std::env::var("DSX_SK1").map_or(true, |v| v != "0"),
            combine_fused: std::env::var("DSX_COMBINE_FUSED").map_or(true, |v| v != "0"),
            aux_fast: crate::handoff::parse_aux_fast(std::env::var("DSX_AUX_FAST").ok().as_deref()),
            fuse2: std::env::var("DSX_FUSE2").map_or(true, |v| v != "0"),
            fuse3: std::env::var("DSX_FUSE3").map_or(true, |v| v != "0"),
            qb_rope: std::env::var("DSX_QB_ROPE").is_ok_and(|v| v == "1"),
            // window 34: 36.05 -> 36.03 tok/s teacher-forced (no gain): opt-in
            fuse4: std::env::var("DSX_FUSE4").is_ok_and(|v| v == "1"),
            post_attn_done: false,
            post_ffn_done: false,
            warned_nan: false,
            nonfinite: 0,
            eng_gather: None,
            eng_host: Some(std::sync::Arc::new(crate::gpu::HostBuf::new(4 << 20)?)),
            eng_prefetch_step,
            eng_stage: Default::default(),
            eng_stage_ev: if eng_prefetch_step { Some(g.owned_event()?) } else { None },
            bonus: None,
            pb: None,
            pb_events: prefill::PrefillEvents::new(&g)?,
            chat_bufs: None,
            spec_spill,
            spec: None,
            spec_pass: None,
            pb_cfg: None,
            reclaim_prefill: false,
            reclaim_reserve: 0,
            verify_t: 0,
            vsnap: None,
            vrows: None,
            vpass: None,
            pregate: if std::env::var_os("DSX_PREGATE").is_some() { Some(g.alloc_zeroed(c.n_layers * 16 * 4 + 4096)?) } else { None },
            pregate_stats: [0; 5],
            dpost: g.alloc_zeroed(2 * crate::handoff::MAXT * 24 * 4)?,
            images: Vec::new(),
            img_rows: Vec::new(),
            skip_experts: std::env::var_os("DSX_SKIP_EXPERTS").is_some(),
            prof_host: std::env::var("DSX_PROF").is_ok_and(|v| v == "host"),
            xch_dev: 0,
            main_gbs: probe.iter().find(|p| p.ordinal == ordinal).map_or(1.0, |p| p.h2d_gbs),
            seq_base: 0,
            handoff_poisoned: false,
            layers,
            k,
            g,
            m,
            pos: 0,
            max_ctx,
            comp_src: usize::MAX,
            idxk_src: usize::MAX,
            topk_rows: vec![],
            hid_layers: vec![],
            hid_buf: None,
            hid_pre: None,
            hid_pre_span: (0, 0),
            candidates: vec![],
            engram_hist: vec![],
            turn_slots: vec![],
            turn_snaps: vec![],
            cpu_moe: if matches!(m.src, crate::model::Source::Gguf(_)) {
                let topo = crate::cpu::pool::topology(); // first use: before this thread pins itself
                // the caller spins too; keep it off the workers' cores
                if !crate::cpu::pool::pin_to(topo.main) {
                    eprintln!("cpu pool: could not pin the main thread to cpu {}", topo.main);
                }
                Some(crate::cpu::moe::CpuMoe::new(crate::cpu::pool::Pool::new(
                    &topo.sync_pool(),
                    std::time::Duration::from_millis(200),
                )))
            } else {
                None
            },
            t_experts: 0.0,
            exp0: None,
            aux: vec![],
            draft_gpu: -1,
            n_routed: [0; 3],
            ev0: vec![],
            ev_chat: vec![],
            chat_ev_active: false,
            evprof_failed: Cell::new(false),
            evprof: None,
            evprof_batch: None,
            evprof_spec: None,
            spec_ev: false,
            spin_wait: std::env::var_os("DSX_SPIN_WAIT").is_some(),
            prof: std::env::var_os("DSX_PROF").map(|_| Default::default()),
            lp: None,
            cur_visit: 0,
            cur_pass: 0,
            cur_lora: None,
        };
        drop(ml);
        let mut gm = gm;
        // the loop adapter's visits decide the prefill cone, so it comes first; its buffers, like prefill's, before the
        // experts take the rest of VRAM
        let lp = crate::looped::Loop::get().filter(|l| l.passes > 1);
        let visits = crate::looped::Loop::visits(lp, c.n_layers);
        if let Some(l) = lp {
            anyhow::ensure!(draft == 0, "--loop and DSpark (--dspark) together are not supported");
            // the loop's window rings of passes 1.. are conversation state that conversation slots, rewind points and
            // parked conversations do not carry
            anyhow::ensure!(extra_slots + snapshots == 0 && !dynamic, "--loop and --parallel together are not supported");
            let first = visits.iter().position(|&v| v == (l.core.0, 1)).expect("a pass 1");
            let rows = if pl.prefill_chunk > 0 { pl.prefill_chunk.min((visits.len() - first) * c.window).max(crate::handoff::MAXT) } else { 1 };
            gm.lp = Some(looped::GpuLoop::new(&gm.g, l, c, rows)?);
            let cone = gm.cone();
            if pl.prefill_chunk > 0 && pl.prefill_chunk < cone {
                eprintln!("loop: prompts longer than the prefill chunk ({}) need a chunk of at least {cone} tokens (--chunk)", pl.prefill_chunk);
            }
        }
        // take turns: the other conversations' slots and the rewind points, before the experts too
        for _ in 0..extra_slots {
            let slot = gm.alloc_slot()?;
            gm.turn_slots.push(slot);
        }
        for _ in 0..snapshots {
            let snap = gm.alloc_snapshot()?;
            gm.turn_snaps.push(snap);
        }
        if extra_slots + snapshots > 0 {
            let sb = gm.turn_slots.first().map_or(0, |s| s.bytes());
            let rb = gm.turn_snaps.first().map_or(0, |s| s.rings.bytes + s.states.bytes);
            eprintln!("take turns: {extra_slots} extra conversation slots ({:.2} GB each), {snapshots} rewind points ({:.1} MB each) on the main GPU", sb as f64 / 1e9, rb as f64 / 1e6);
        }
        // Reserve once, before measuring free VRAM for expert placement. Never
        // borrow prompt memory or shrink the expert store on a chat step.
        if let Some(chat_cap) = prefill::planned_chat_batch_cap(
            snapshots,
            batch_decode.as_deref(),
            batch_max_env.as_deref(),
            gm.spec_spill > 0,
        )? {
            let _label = crate::memledger::label("batched chat decode");
            gm.chat_bufs = Some(prefill::ChatBatchBufs::new(&gm.g, c, max_ctx, chat_cap)?);
            if gm.engram_fast && !c.engram_layers.is_empty() {
                let width = c.engram_ngram.saturating_sub(1) * c.engram_heads * c.engram_dim;
                let bytes = c.engram_layers.len() * chat_cap * width * 4;
                gm.chat_eng_stage = Some(crate::gpu::HostBuf::new(bytes)?);
            }
        }
        if gm.spec_spill > 0 {
            let _label = crate::memledger::label("verify passes on one conversation");
            let sb = prefill::SpecBufs::new(&gm.g, m, &gm.layers)?;
            eprintln!("verify passes: up to {} rows on one conversation ({} spill rows per window ring, {:.1} KB scratch)", crate::spec_suffix::SPEC_MAX_T, gm.spec_spill, sb.bytes() as f64 / 1e3);
            gm.spec = Some(sb);
        }
        let pb_cfg = PrefillCfg { tmax: pl.prefill_chunk, max_ctx, cone: gm.cone() };
        gm.pb_cfg = Some(pb_cfg);
        let pb_need = if pl.prefill_chunk > 0 {
            PrefillBufs::vram_bytes(c, pl.prefill_chunk, max_ctx, pb_cfg.cone, prefill::prefill_reuse_default())
        } else {
            0
        };
        let reclaim_env = std::env::var("DSX_DECODE_RECLAIM_PREFILL").ok();
        let sync_moe = std::env::var_os("DSX_SYNC_MOE").is_some();
        let want_reclaim = reclaim_prefill_eligible(
            reclaim_env.as_deref(),
            pl.prefill_chunk,
            draft,
            pl.gpu0_gb,
            pl.arena_gb,
            gm.cpu_moe.is_some(),
            sync_moe,
        );
        if !want_reclaim
            && decode_reclaim_prefill_enabled(reclaim_env.as_deref())
            && pl.prefill_chunk > 0
            && draft == 0
            && pl.gpu0_gb < 0.0
            && gm.cpu_moe.is_some()
            && !sync_moe
            && pl.arena_gb <= 0.0
        {
            eprintln!("decode prefill reclaim: disabled (requires a RAM arena; --arena-gb 0)");
        }
        let reclaim_reserve = if pl.gpu0_gb < 0.0 {
            ((-pl.gpu0_gb * 1e9) as usize).max(grow.map_or(0, |gr| gr.reserve))
        } else {
            0
        };
        let reclaim_chunk = grow
            .map_or_else(|| if dynamic { gm.turn_chunk_bytes(snapshots) } else { RECLAIM_CHUNK_BYTES }, |gr| gr.piece)
            .next_multiple_of(2 << 20);
        let mut reclaim_prefill = false;
        if want_reclaim {
            let (free_now, _) = gm.g.mem_info()?;
            if free_now.saturating_sub(reclaim_reserve) >= pb_need.saturating_add(reclaim_chunk) {
                reclaim_prefill = true;
                gm.reclaim_prefill = true;
                gm.reclaim_reserve = reclaim_reserve;
            }
        }
        if !reclaim_prefill {
            gm.pb = Some({
                let _l = crate::memledger::label("prompt-reading (prefill) buffers");
                PrefillBufs::new_reusing_events(&gm.g, m, pl.prefill_chunk, max_ctx, pb_cfg.cone, gm.pb_events.raw())?
            });
        }
        let mut gpu0_bytes = if pl.gpu0_gb < 0.0 {
            let (free, _) = gm.g.mem_info()?;
            free.saturating_sub((-pl.gpu0_gb * 1e9) as usize)
        } else {
            (pl.gpu0_gb * 1e9) as usize
        };
        // aux GPUs: every other probed GPU, each with its free memory minus headroom and its prefill buffers
        let mut aux_g: Vec<(Gpu, usize, bool, bool, f64)> = vec![]; // GPU, expert bytes, adaptive, streams prefill, link GB/s
        if pl.aux_gb != 0.0 {
            let main_bw = probe.iter().find(|p| p.ordinal == ordinal).map_or(0.0, |p| p.h2d_gbs);
            let others = probe.iter().filter(|p| p.ordinal != ordinal).count();
            if others > crate::handoff::MAX_AUX {
                eprintln!("{others} other GPUs: using the first {} (DSX_GPUS picks which)", crate::handoff::MAX_AUX);
            }
            for p in probe.iter().filter(|p| p.ordinal != ordinal).take(crate::handoff::MAX_AUX) {
                let ga = match early_aux.take() { Some(ga) => ga, None => Gpu::new(p.ordinal)? };
                // a link at least half as fast as the main GPU's: the store swaps experts like the main one and takes a
                // share of prefill's streamed experts (DSX_AUX_ADAPTIVE=1/0 and DSX_AUX_STREAM=1/0 override each)
                let fast = p.h2d_gbs >= 0.5 * main_bw;
                let adaptive = std::env::var("DSX_AUX_ADAPTIVE").map_or(fast, |v| v == "1");
                let stream = pl.prefill_chunk > 0 && std::env::var("DSX_AUX_STREAM").map_or(fast, |v| v == "1");
                let pre1 = if pl.prefill_chunk > 0 { prefill::aux_prefill_bytes(c, pl.prefill_chunk, stream) } else { 0 };
                let (free, _) = ga.mem_info()?;
                let bytes = if pl.aux_gb < 0.0 { free.saturating_sub((-pl.aux_gb * 1e9) as usize + pre1) } else { ((pl.aux_gb * 1e9) as usize).min(free.saturating_sub(pre1)) };
                aux_g.push((ga, bytes, gm.adapt > 0 && adaptive, stream, p.h2d_gbs));
            }
            gm.g.bind();
            // swapping aux stores need RAM copies of their experts: when the arena cannot hold them, they would push
            // more than 5% of the expert bytes out to the file (prefill then streams those from the page cache, the CPU
            // computes them from there), so the stores keep fixed sets unless DSX_AUX_ADAPTIVE=1 asks otherwise
            let swap_bytes: usize = aux_g.iter().filter(|a| a.2).map(|a| a.1).sum();
            if swap_bytes > 0 && pl.arena_gb > 0.0 && std::env::var_os("DSX_AUX_ADAPTIVE").is_none() {
                let total: usize = m.layers.iter().flat_map(|l| l.experts.iter()).map(|x| x.gate.bytes().len() + x.up.bytes().len() + x.down.bytes().len()).sum();
                let cap = (pl.arena_gb * 1e9) as usize;
                let extra = total.saturating_sub(cap) - total.saturating_sub(cap + swap_bytes);
                if extra > total / 20 {
                    eprintln!("aux GPUs keep fixed expert sets: their RAM copies need ~{:.0} GB more arena than --arena-gb {} (DSX_AUX_ADAPTIVE=1 swaps anyway)", extra as f64 / 1e9, pl.arena_gb);
                    for a in aux_g.iter_mut() {
                        a.2 = false;
                    }
                }
            }
        }
        gm.draft_gpu = gm.g.ordinal;
        if draft > 0 {
            let want = std::env::var("DSX_DSPARK_GPU").ok().and_then(|v| v.trim().parse::<i32>().ok());
            // on an aux GPU the stack also needs a copy of the main head, its own kernel module and scratch
            let aux_need = draft + gm.head.buf.bytes + gm.head.scale.as_ref().map_or(0, |s| s.bytes) + (512 << 20);
            let pick = match want {
                Some(o) => aux_g.iter().position(|a| a.0.ordinal == o && a.1 >= aux_need),
                None => aux_g.iter().enumerate().filter(|(_, a)| a.1 >= 4 * aux_need).max_by_key(|(_, a)| a.1).map(|(i, _)| i),
            };
            let set = match pick {
                Some(i) => {
                    aux_g[i].1 -= aux_need;
                    gm.draft_gpu = aux_g[i].0.ordinal;
                    aux_need
                }
                None => {
                    gpu0_bytes = gpu0_bytes.saturating_sub(draft);
                    draft
                }
            };
            eprintln!("DSpark draft: GPU{} ({:.2} GB set aside)", gm.draft_gpu, set as f64 / 1e9);
        }
        let mut prior: Vec<(usize, usize, u64)> = vec![];
        // automatic tiering (tier.rs): what this machine learned in earlier runs with this model (and overlay), if anything
        let model_paths: Vec<std::path::PathBuf> = match &m.src {
            crate::model::Source::Gguf(g) => g.paths.clone(),
            _ => vec![],
        };
        // DSX_TIER=0: tiering is inert. No state is looked for, read or written (no directory probed), nothing counted,
        // measured or moved, no staging buffers; --tier-reset deletes nothing; the placement below is --rank alone
        let tier_on = crate::tier::enabled();
        if !tier_on {
            eprintln!("tier: off (DSX_TIER=0): startup order from --rank alone, nothing learned, measured or moved{}",
                      if crate::tier::reset_requested() { "; --tier-reset ignored" } else { "" });
        }
        let tier_state = (tier_on && !model_paths.is_empty())
            .then(|| (crate::tier::state_path(&model_paths), crate::tier::models_id(&model_paths), crate::tier::state_name(&model_paths)));
        let candidates = if tier_on { crate::tier::state_candidates(&model_paths) } else { vec![] };
        if tier_on && crate::tier::reset_requested() {
            if let Some((_, _, name)) = &tier_state {
                let id = crate::tier::models_id(&model_paths);
                let n: usize = candidates.iter().map(|st| crate::tier::reset_files(st, &id)).sum::<usize>() + crate::tier::reset_ssd(name);
                eprintln!("tier: reset ({n} files removed): starting from the shipped ranking");
            }
        }
        let saved = crate::tier::load_for_start(tier_on, tier_state.as_ref().map(|(st, id, _)| (st.as_path(), id.as_str())), &candidates, c.n_layers, c.n_experts);
        let learned = saved.learned.clone();
        let rank: Option<Vec<(usize, usize)>> = match &pl.rank {
            None => None,
            Some(p) => {
                let v: Vec<(usize, usize, u64)> = serde_json::from_slice(&std::fs::read(p).with_context(|| format!("--rank {}", p.display()))?)
                    .with_context(|| format!("--rank {}", p.display()))?;
                prior = v.clone();
                let mut seen = std::collections::HashSet::new();
                let mut r: Vec<(usize, usize)> = v.into_iter().map(|(l, e, _)| (l, e)).filter(|x| seen.insert(*x)).collect();
                // experts the ranking does not cover go last, layer-major
                for e in 0..c.n_experts {
                    for l in 0..c.n_layers {
                        if seen.insert((l, e)) {
                            r.push((l, e));
                        }
                    }
                }
                Some(r)
            }
        };
        // learned usage reorders the startup placement (GPU stores, then arena, then file) toward what this machine uses
        let rank = if learned.tokens > 0.0 {
            eprintln!("tier: placement from {:.0} learned tokens ({:.0}% learned, {:.0}% shipped ranking)", learned.tokens, learned.alpha() * 100.0, (1.0 - learned.alpha()) * 100.0);
            Some(crate::tier::blend_rank(&prior, &learned, c.n_layers, c.n_experts))
        } else {
            rank
        };
        // static stores take the hottest experts first; the adaptive ones (the main GPU, fast-linked aux GPUs) the next
        // the chunked store maps whole chunks and no expert straddles two: the budget is rounded down to whole chunks,
        // less one largest expert of padding per chunk (review D5)
        let chunked = dynamic || reclaim_prefill;
        let gpu0_bytes = if chunked && gpu0_bytes > 0 {
            let chunk = reclaim_chunk;
            let big = (0..c.n_layers)
                .flat_map(|l| (0..c.n_experts).map(move |e| (l, e)))
                .map(|(l, e)| { let x = &m.layers[l].experts[e]; [x.gate.bytes().len(), x.up.bytes().len(), x.down.bytes().len()].iter().map(|n| n.next_multiple_of(256)).sum::<usize>() })
                .max()
                .unwrap_or(0);
            let (_, fit, pad) = crate::seats::store_budget(gpu0_bytes, chunk, big);
            gm.store_pad = (big, pad);
            fit
        } else {
            gpu0_bytes
        };
        let caps: Vec<usize> = std::iter::once(gpu0_bytes).chain(aux_g.iter().map(|a| a.1)).collect();
        let group: Vec<u8> = std::iter::once(1).chain(aux_g.iter().map(|a| a.2 as u8)).collect();
        // GPUs by UUID (stable across CUDA_VISIBLE_DEVICES orders): tiering keeps its measurements per GPU
        let uuids: Vec<String> = std::iter::once(crate::gpu::uuid(ordinal)).chain(aux_g.iter().map(|a| crate::gpu::uuid(a.0.ordinal))).collect();
        let mut tier_stores: Vec<crate::tier::StoreInfo> = vec![];
        if caps.iter().any(|&b| b > 0) {
            let sets = crate::experts::place(m, rank.as_deref(), &caps, &group);
            // staging for in-flight replacements: the largest expert's raw bytes
            let max_raw = (0..c.n_layers)
                .flat_map(|l| (0..c.n_experts).map(move |e| (l, e)))
                .map(|(l, e)| { let x = &m.layers[l].experts[e]; x.gate.bytes().len() + x.up.bytes().len() + x.down.bytes().len() })
                .max()
                .unwrap_or(0);
            if !sets[0].is_empty() {
                let chunk = if chunked { reclaim_chunk } else { 0 };
                let mut s0 = { let _l = crate::memledger::label("expert store, main GPU (adaptive cache)"); crate::experts::GpuExperts::new_chunked(&gm.g, m, &sets[0], chunk)? };
                if dynamic {
                    let (cb, n, _) = s0.chunk_info();
                    match grow {
                        None => eprintln!("take turns: main-GPU expert store in {n} chunks of {:.2} GB (one per extra conversation)", cb as f64 / 1e9),
                        Some(_) => eprintln!("take turns: main-GPU expert store in {n} pieces of {} MiB for growing conversation seats", cb >> 20),
                    }
                }
                if reclaim_prefill {
                    let (cb, n, _) = s0.chunk_info();
                    eprintln!(
                        "decode prefill reclaim: +{:.2} GB freed for main-GPU adaptive experts ({n} chunks of {} MiB; DSX_DECODE_RECLAIM_PREFILL=0 disables)",
                        pb_need as f64 / 1e9,
                        cb >> 20
                    );
                }
                // DSX_ADAPT_EARLY: replacements start before a token's sync and commit after the next token's, so a stage is
                // busy for two tokens and twice the stages are needed
                s0.enable_swaps(&gm.g, if adapt_early() { 2 } else { 1 } * gm.adapt, max_raw)?;
                // tiering: a fixed set takes run-time moves, one at a time (one staging buffer)
                let tier_moves = tier_on && gm.adapt == 0 && s0.is_fast();
                if tier_moves {
                    s0.enable_swaps(&gm.g, 1, max_raw)?;
                }
                tier_stores.push(crate::tier::StoreInfo {
                    uuid: uuids[0].clone(),
                    name: gm.g.name.clone(),
                    link_gbs: probe.iter().find(|p| p.ordinal == ordinal).map_or(0.0, |p| p.h2d_gbs),
                    tier_swaps: tier_moves,
                    swaps: s0.swap_room() > 0,
                });
                gm.exp0 = Some(s0);
                gm.store_dynamic = chunked;
            } else {
                // store 0 is always the main GPU's (tier.rs locations count stores from it)
                tier_stores.push(crate::tier::StoreInfo { uuid: uuids[0].clone(), name: gm.g.name.clone(), link_gbs: 0.0, tier_swaps: false, swaps: false });
            }
            let mut msg = format!("experts resident: GPU{ordinal} {} ({:.1} GB{})", sets[0].len(), gm.exp0.as_ref().map_or(0, |x| x.bytes) as f64 / 1e9,
                                  if tier_stores[0].tier_swaps { ", tier moves" } else { "" });
            for ((ga, _, adaptive, stream, bw), set) in aux_g.into_iter().zip(sets.iter().skip(1)) {
                if set.is_empty() {
                    continue;
                }
                let mut exp = { let _l = crate::memledger::label("expert store, second GPU"); crate::experts::GpuExperts::new(&ga, m, set)? };
                let adaptive = adaptive && exp.is_fast();
                if adaptive {
                    // DSX_ADAPT_AUX: in-flight replacements on aux GPUs (default DSX_ADAPT)
                    let n = std::env::var("DSX_ADAPT_AUX").ok().and_then(|v| v.parse().ok()).unwrap_or(gm.adapt);
                    exp.enable_swaps(&ga, if adapt_early() { 2 } else { 1 } * n, max_raw)?;
                }
                let tier_moves = tier_on && !adaptive && exp.is_fast();
                if tier_moves {
                    exp.enable_swaps(&ga, 1, max_raw)?;
                }
                tier_stores.push(crate::tier::StoreInfo { uuid: crate::gpu::uuid(ga.ordinal), name: ga.name.clone(), link_gbs: bw, tier_swaps: tier_moves, swaps: exp.swap_room() > 0 });
                let pre = if pl.prefill_chunk > 0 { Some({ let _l = crate::memledger::label("prompt-reading (prefill) buffers, second GPU"); prefill::AuxPrefill::new(&ga, m, pl.prefill_chunk, stream, bw)? }) } else { None };
                msg += &format!(", GPU{} {} ({:.1} GB, {}{}, {bw:.1} GB/s link)", ga.ordinal, set.len(), exp.bytes as f64 / 1e9,
                                if adaptive { "adaptive" } else if tier_moves { "static, tier moves" } else { "static" }, if stream { ", streams prefill experts" } else { "" });
                let peer = nvlink::Link::new(&gm.g, &ga, c.dim)?;
                gm.aux.push(Aux { peer, send_ev: vec![], g: ga, exp, pre, xdev: 0, adaptive, ev: vec![], tev: None });
            }
            gm.g.bind();
            eprintln!("{msg}");
        }
        if gm.tp.is_some() && (gm.aux.len() != 1 || gm.aux[0].peer.is_none() || gm.cpu_moe.is_none() || sync_moe || gm.skip_experts) {
            return Err(tp2::NoPlacement.into());
        }
        if reclaim_prefill && gm.exp0.is_none() {
            gm.reclaim_prefill = false;
            gm.pb = Some({
                let _l = crate::memledger::label("prompt-reading (prefill) buffers");
                PrefillBufs::new_reusing_events(&gm.g, m, pl.prefill_chunk, max_ctx, pb_cfg.cone, gm.pb_events.raw())?
            });
        }
        if let Some(x) = std::env::var("DSX_ROUTE_BIAS").ok().and_then(|v| v.parse::<f32>().ok()) {
            let mut b = vec![0f32; c.n_layers * c.n_experts];
            for l in 0..c.n_layers {
                for e in 0..c.n_experts {
                    if gm.resident(l, e) {
                        b[l * c.n_experts + e] = x;
                    }
                }
            }
            gm.bonus = Some(gm.g.upload(&b)?);
            eprintln!("route bias {x} toward GPU-resident experts (changes the model's routing)");
        }
        if gm.cpu_moe.is_some() && std::env::var_os("DSX_SYNC_MOE").is_none() {
            // the CPU worker owns the pool from here on
            gm.cpu_moe = None;
            let xch: &'static crate::handoff::Xch = Box::leak(Box::new({ let _l = crate::memledger::label("GPU-CPU exchange buffer"); crate::handoff::Xch::new(c.dim)? }));
            let on_cpu: Vec<Vec<bool>> = (0..c.n_layers)
                .map(|l| {
                    (0..c.n_experts)
                        .map(|e| !gm.resident(l, e))
                        .collect()
                })
                .collect();
            let ms: &'static Model = unsafe { std::mem::transmute::<&Model, &'static Model>(m) };
            let arena: Option<&'static crate::experts::Arena> = if pl.arena_gb > 0.0 {
                let order: Vec<(usize, usize)> = rank.clone().unwrap_or_else(|| (0..c.n_experts).flat_map(|e| (0..c.n_layers).map(move |l| (l, e))).collect());
                // the CPU's experts, and those an adaptive store may evict back to it
                let adaptive0 = gm.adapt > 0 && gm.exp0.as_ref().is_some_and(|s| s.is_fast());
                // RAM copies of the main GPU's experts: adaptive placement swaps from them, and with dynamic slots the
                // CPU computes a given-up chunk's experts from them (without, it reads them from the model file)
                let cpu: Vec<(usize, usize)> = order
                    .into_iter()
                    .filter(|&(l, e)| {
                        on_cpu[l][e] || ((adaptive0 || gm.store_dynamic) && gm.exp0.as_ref().unwrap().has(l, e)) || gm.aux.iter().any(|a| a.adaptive && a.exp.has(l, e))
                    })
                    .collect();
                m.drop_page_cache();
                let t = std::time::Instant::now();
                let (a, rest) = { let _l = crate::memledger::label("expert arena (CPU experts and RAM copies of the main GPU's)"); crate::experts::Arena::new(m, &cpu, (pl.arena_gb * 1e9) as usize)? };
                eprintln!("arena: {} experts, {:.1} GB in {:.0} s; {} left in the file", a.len(), a.bytes as f64 / 1e9, t.elapsed().as_secs_f64(), rest.len());
                // If O_DIRECT was unavailable the arena filled through the mmap: evict those pages again now that the
                // arena owns the bytes, before the server starts serving at near-full RAM.
                m.drop_page_cache();
                Some(Box::leak(Box::new(a)))
            } else {
                None
            };
            gm.arena = arena;
            if gm.reclaim_prefill && gm.arena.is_none() {
                gm.reclaim_prefill = false;
                if gm.pb.is_none() {
                    gm.pb = Some({
                        let _l = crate::memledger::label("prompt-reading (prefill) buffers");
                        PrefillBufs::new_reusing_events(&gm.g, m, pl.prefill_chunk, max_ctx, pb_cfg.cone, gm.pb_events.raw())?
                    });
                }
                eprintln!("decode prefill reclaim: disabled (no RAM arena active)");
            }
            // before the CPU worker starts: it counts picks into the process-wide tier state when there is one
            let tier = tier_on.then(|| crate::tier::Tier::init(c.n_layers, c.n_experts));
            gm.worker = Some(crate::handoff::CpuWorker::spawn(ms, xch, on_cpu, c.top_k, arena, visits.iter().map(|v| v.0).collect()));
            // tiering state is per process: only the first model's shape gets it (a second model, e.g. in a bench, runs without)
            let tier_ok = tier.is_some_and(|t| t.claim(c.n_layers, c.n_experts));
            if let (true, Some(tier), Some(path), Some((state, id, name))) = (tier_ok, tier, model_paths.first().cloned(), tier_state.clone()) {
                gm.tier = Some(tier);
                let ne = c.n_experts;
                // where every expert is computed from now: a GPU store, the arena, else the file side
                for l in 0..c.n_layers {
                    for e in 0..ne {
                        let loc = if gm.exp0.as_ref().is_some_and(|s| s.has(l, e)) {
                            crate::tier::LOC_GPU
                        } else if let Some(i) = gm.aux.iter().position(|a| a.exp.has(l, e)) {
                            crate::tier::LOC_GPU + 1 + i as u8
                        } else if arena.is_some_and(|a| a.get(l, e).is_some()) {
                            crate::tier::LOC_ARENA
                        } else {
                            crate::tier::LOC_FILE
                        };
                        tier.set_loc(l, e, loc);
                        tier.set_in_arena(l, e, arena.is_some_and(|a| a.get(l, e).is_some()));
                    }
                }
                // experts swap only within the same quant types
                let mut kinds: HashMap<(crate::gguf::GType, crate::gguf::GType), u32> = HashMap::new();
                let keys: Vec<u32> = (0..c.n_layers * ne)
                    .map(|i| {
                        let x = &m.layers[i / ne].experts[i % ne];
                        let n = kinds.len() as u32;
                        *kinds.entry((x.gate.ty, x.down.ty)).or_insert(n)
                    })
                    .collect();
                tier.set_keys(keys);
                let lens: Vec<[u32; 3]> = (0..c.n_layers)
                    .flat_map(|l| (0..ne).map(move |e| (l, e)))
                    .map(|(l, e)| {
                        let x = &m.layers[l].experts[e];
                        [x.gate.bytes().len() as u32, x.up.bytes().len() as u32, x.down.bytes().len() as u32]
                    })
                    .collect();
                // moves from the CPU need a fixed-set store, exchanges two stores that can swap, arena moves an arena
                if tier_stores.iter().any(|s| s.tier_swaps) || tier_stores.iter().filter(|s| s.swaps).count() >= 2 || arena.is_some() {
                    // pinned slots for the experts on their way to a GPU (the background thread fills them); an exchange
                    // carries two experts
                    let max_raw = lens.iter().map(|l| l.iter().map(|&n| n as usize).sum::<usize>()).max().unwrap_or(0);
                    match crate::gpu::HostBuf::new(crate::tier::PREFETCH_SLOTS * 2 * max_raw) {
                        Ok(b) => {
                            let b: &'static crate::gpu::HostBuf = Box::leak(Box::new(b));
                            tier.set_prefetch(crate::tier::Prefetch::new(b.host_ptr(), 2 * max_raw, crate::tier::PREFETCH_SLOTS));
                            gm.tier_swap = true;
                        }
                        Err(e) => eprintln!("tier: no prefetch buffer ({e}): GPU sets stay as placed"),
                    }
                    gm.g.bind();
                }
                tier.set_stores(tier_stores.clone());
                if gm.exp0.is_some() {
                    gm.tev0 = Some([gm.g.timed_event()?, gm.g.timed_event()?]);
                }
                // before the CPU wait, after it, after each aux GPU's wait
                gm.twait = Some((0..2 + gm.aux.len()).map(|_| gm.g.timed_event()).collect::<Result<Vec<_>>>()?);
                for a in gm.aux.iter_mut() {
                    a.tev = Some([a.g.timed_event()?, a.g.timed_event()?]);
                }
                gm.g.bind();
                let file_side: Vec<(usize, usize)> = (0..c.n_layers * ne).filter(|&i| tier.loc(i) == crate::tier::LOC_FILE).map(|i| (i / ne, i % ne)).collect();
                let fs_bytes: u64 = file_side.iter().map(|&(l, e)| lens[l * ne + e].iter().map(|&n| n as u64).sum::<u64>()).sum();
                // the model's medium, measured: a slow one (HDD, network, SATA) gets an SSD buffer for the file side
                let read = crate::tier::measure_read_mb_s(&path);
                let slow = crate::tier::rotational(&path) == Some(true) || read.is_some_and(|v| v < crate::tier::SLOW_READ_MB_S);
                // copies to another disk only when asked for (DSX_TIER_SSD=1); a slow medium is announced either way
                if slow && fs_bytes > 0 {
                    if crate::tier::opt_in("DSX_TIER_SSD") {
                        crate::tier::attach_ssd(tier, &path, &id, &name, lens, fs_bytes);
                    } else {
                        eprintln!("tier: model on a slow medium; DSX_TIER_SSD=1 would copy up to {:.0} GB of its file side into an SSD buffer on another device",
                                  (fs_bytes.min(crate::tier::SSD_MAX_BYTES)) as f64 / 1e9);
                    }
                }
                let warm = crate::tier::opt_in("DSX_TIER_WARM");
                if warm {
                    eprintln!("tier: page-cache warming on (DSX_TIER_WARM=1): pauses read up to {:.0} GB of the hottest file-side experts",
                              crate::tier::WARM_MAX_BYTES as f64 / 1e9);
                }
                eprintln!("tier: {} experts on the file side ({:.1} GB), model medium {}{}; state {}", file_side.len(), fs_bytes as f64 / 1e9,
                          read.map_or("unmeasured".to_string(), |v| format!("{v:.0} MB/s")), if slow { " (slow)" } else { "" }, state.display());
                let files: Vec<String> = model_paths.iter().map(|p| p.display().to_string()).collect();
                let bg = crate::tier::Background {
                    tier, state, id, files, top_k: c.top_k, saved,
                    model_disk: crate::tier::disk_key(&path), model_read_mb_s: read, slow_media: slow, warm,
                };
                crate::tier::remove_stale_temps(&bg.state);
                let mb: &'static ModelExperts = Box::leak(Box::new(ModelExperts(ms, arena)));
                gm.tier_thread = crate::tier::Tier::spawn(bg, mb);
            }
            // adaptive residency starts from the blended learned (.tier.json) + calibration prior distribution
            // (DSX_WARM_SCORE=1, default), scaled to the steady-state EMA magnitude so placed experts keep their
            // slots even when --rank is omitted. DSX_WARM_SCORE=0 restores legacy prior-only seeding for A/B.
            if let Some(w) = gm.worker.as_ref() {
                if crate::tier::warm_score_enabled() {
                    let defer_rank = crate::handoff::defer();
                    let adapt_dw = crate::handoff::adapt_defer_weight();
                    let expected_inc: f64 = (0..c.n_layers)
                        .map(|l| {
                            (0..c.top_k)
                                .map(|r| crate::handoff::adapt_score_inc_layer(l, c.n_layers, r, defer_rank, adapt_dw, true) as f64)
                                .sum::<f64>()
                        })
                        .sum();
                    let seeded = crate::tier::warm_seed_scores(&prior, &learned, c.n_layers, c.n_experts, expected_inc, crate::handoff::decay());
                    for (slot, v) in w.score.iter().zip(seeded) {
                        slot.store(v.to_bits(), std::sync::atomic::Ordering::Relaxed);
                    }
                } else {
                    let per_layer: u64 = prior.iter().filter(|x| x.0 == 0).map(|x| x.2).sum::<u64>().max(1) / c.top_k as u64;
                    for &(l, e, n) in &prior {
                        let v = n as f32 / per_layer as f32 / (1.0 - crate::handoff::decay());
                        w.score[l * c.n_experts + e].store(v.to_bits(), std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }
            gm.xch_dev = xch.buf.dev_ptr(&gm.g)?;
            for a in gm.aux.iter_mut() {
                a.xdev = xch.buf.dev_ptr(&a.g)?;
            }
            gm.g.bind();
            gm.xch = Some(xch);
        }
        if env_flag_enabled("DSX_EVPROF") {
            // Two trailing events bracket only the logits projection.
            let count = c.n_layers * EV_N + 2;
            gm.ev0.reserve(count);
            for _ in 0..count {
                gm.ev0.push(gm.g.owned_timed_event()?);
            }
            gm.ev_chat.reserve(c.n_layers * prefill::MAX_CHAT_BATCH * EV_CHAT_N);
            for _ in 0..c.n_layers * prefill::MAX_CHAT_BATCH * EV_CHAT_N {
                gm.ev_chat.push(gm.g.owned_timed_event()?);
            }
            for a in gm.aux.iter_mut() {
                if a.peer.is_some() {
                    for _ in 0..c.n_layers {
                        a.send_ev.push([gm.g.owned_timed_event()?, gm.g.owned_timed_event()?]);
                    }
                }
                a.ev.reserve(c.n_layers * 4);
                for _ in 0..c.n_layers * 4 {
                    a.ev.push(a.g.owned_timed_event()?);
                }
            }
            gm.g.bind();
            gm.evprof = Some(Default::default());
            gm.evprof_batch = Some(Default::default());
        }
        // the loop's extra visits go through the CPU worker's handoff (DSX_SYNC_MOE and HF checkpoints have none)
        anyhow::ensure!(gm.lp.is_none() || gm.worker.is_some(), "--loop needs the CPU expert worker (a GGUF export, DSX_SYNC_MOE unset)");
        Ok(gm)
    }

    /// Bytes one extra conversation takes on the main GPU: its slot, `snapshots` rewind points, and 128 MB for the
    /// allocator's rounding of its buffers.
    pub fn turn_chunk_bytes(&self, snapshots: usize) -> usize {
        let slot: usize = self
            .layers
            .iter()
            .map(|l| l.window.bytes + l.comp_cache.as_ref().map_or(0, |b| b.bytes) + l.idx_cache.as_ref().map_or(0, |b| b.bytes) + l.comp_state.as_ref().map_or(0, |(k, s)| k.bytes + s.bytes))
            .sum();
        slot + snapshots * (self.ring_bytes() * self.layers.len() + self.state_bytes().max(1)) + (128 << 20)
    }

    /// Main-GPU expert store chunks: (backed now, total). (0, 0) without a store.
    pub fn store_chunks(&self) -> (usize, usize) {
        self.exp0.as_ref().map_or((0, 0), |s| {
            let (_, n, m) = s.chunk_info();
            (m, n)
        })
    }

    /// True if an earlier forward pass, CPU-prefill submission, or persistent Engram gather worker
    /// entered a poisoned state, leaving GPU1 / CPU / Engram workers potentially desynchronized or wedged.
    pub fn is_handoff_poisoned(&self) -> bool {
        is_engine_handoff_poisoned(self.handoff_poisoned, self.eng_gather.as_ref())
            || (self.tp.is_some() && (self.g.check_peer().is_err() || self.aux.iter().any(|a| a.g.check_peer().is_err())))
    }

    /// Permanently poison this model after an unrecoverable mid-step, DMA, swap, cancel, or commit
    /// failure: disables foreground tiering moves and stops/poisons the background tier planner.
    pub(crate) fn poison_handoff(&mut self) {
        self.handoff_poisoned = true;
        self.tier_off = true;
        if let Some(t) = self.tier {
            t.poison();
        }
    }

    /// Configured prefill chunk capacity, even when `pb` is temporarily reclaimed for decode experts.
    pub fn prefill_tmax(&self) -> usize {
        self.pb.as_ref().map(|p| p.tmax).or_else(|| self.pb_cfg.map(|c| c.tmax)).unwrap_or(0)
    }

    /// Exact VRAM bytes of `PrefillBufs` for this model's configured prefill chunk.
    pub fn prefill_vram_bytes(&self) -> usize {
        self.pb_cfg.map_or(0, |cfg| {
            if cfg.tmax == 0 {
                0
            } else {
                PrefillBufs::vram_bytes(&self.m.cfg, cfg.tmax, cfg.max_ctx, cfg.cone, prefill::prefill_reuse_default())
            }
        })
    }

    /// Whether decode-time `PrefillBufs` reclamation is active on this model.
    pub fn reclaim_prefill_active(&self) -> bool {
        self.reclaim_prefill
    }

    /// Ensure `self.pb` is allocated (when `DSX_DECODE_RECLAIM_PREFILL=1` freed it for decode experts).
    /// Releases main-GPU expert chunks as needed to preserve `reclaim_reserve`, with rollback on OOM.
    pub fn ensure_prefill_bufs(&mut self) -> Result<()> {
        check_handoff_poison(self.is_handoff_poisoned())?;
        if self.pb.is_some() {
            return Ok(());
        }
        let cfg = self.pb_cfg.ok_or_else(|| anyhow::anyhow!("prefill buffers not configured"))?;
        self.adapt_flush()?;
        self.g.ctx_sync()?;
        let pb_need = PrefillBufs::vram_bytes(&self.m.cfg, cfg.tmax, cfg.max_ctx, cfg.cone, prefill::prefill_reuse_default());
        let want_free = pb_need.saturating_add(self.reclaim_reserve);
        let mut released = 0usize;
        while self.g.mem_info()?.0 < want_free {
            match self.give_chunk()? {
                Some(_) => released += 1,
                None => break,
            }
        }
        let pb_events = self.pb_events.raw();
        let alloc_pb = |g: &Gpu, m: &Model, cfg: PrefillCfg| -> Result<PrefillBufs> {
            let _l = crate::memledger::label("prompt-reading (prefill) buffers");
            PrefillBufs::new_reusing_events(g, m, cfg.tmax, cfg.max_ctx, cfg.cone, pb_events)
        };
        match alloc_pb(&self.g, self.m, cfg) {
            Ok(pb) => {
                self.pb = Some(pb);
                Ok(())
            }
            Err(first_err) => {
                for _ in 0..2 {
                    match self.give_chunk() {
                        Ok(Some(_)) => {
                            released += 1;
                            if let Ok(pb) = alloc_pb(&self.g, self.m, cfg) {
                                self.pb = Some(pb);
                                return Ok(());
                            }
                        }
                        _ => break,
                    }
                }
                for _ in 0..released {
                    if self.take_chunk().is_err() {
                        break;
                    }
                }
                Err(first_err)
            }
        }
    }

    /// Take ownership of `PrefillBufs` for a prefill/verify call, allocating them on demand if reclaimed.
    pub fn take_prefill_bufs(&mut self) -> Result<PrefillBufs> {
        self.ensure_prefill_bufs()?;
        self.pb.take().ok_or_else(|| anyhow::anyhow!("prefill buffers unavailable"))
    }

    /// Free `PrefillBufs` after prefill finishes and restore released main-GPU expert chunks for decode.
    /// Returns the number of experts restored to GPU VRAM.
    pub fn reclaim_prefill_bufs(&mut self) -> Result<usize> {
        if !self.reclaim_prefill || self.arena.is_none() || self.pb.is_none() {
            return Ok(0);
        }
        check_handoff_poison(self.is_handoff_poisoned())?;
        self.g.ctx_sync()?;
        drop(self.pb.take());
        let Some(s0) = self.exp0.as_ref() else {
            return Ok(0);
        };
        let (chunk_bytes, total, mapped) = s0.chunk_info();
        if mapped >= total || chunk_bytes == 0 {
            return Ok(0);
        }
        let mut restored = 0usize;
        let min_free = chunk_bytes.saturating_add(self.reclaim_reserve);
        while self.exp0.as_ref().is_some_and(|s| s.chunk_info().2 < s.chunk_info().1) {
            let free = self.g.mem_info()?.0;
            if free < min_free {
                break;
            }
            match self.take_chunk() {
                Ok(Some(n)) => restored += n,
                Ok(None) => break,
                Err(e) if crate::gpu::no_memory(&e) => break,
                Err(e) => return Err(e),
            }
        }
        Ok(restored)
    }

    /// Give the main GPU's coldest backed expert chunk back (its experts go to the CPU side), freeing about one
    /// conversation's memory. Between tokens only. Returns how many experts left, or None when no chunk is left.
    pub fn give_chunk(&mut self) -> Result<Option<usize>> {
        check_handoff_poison(self.is_handoff_poisoned())?;
        self.adapt_flush()?;
        let ne = self.m.cfg.n_experts;
        let Some(s0) = self.exp0.as_ref() else { return Ok(None) };
        let w = self.worker.as_ref();
        let sc = |l: usize, e: usize| w.map_or(0.0, |w| f32::from_bits(w.score[l * ne + e].load(std::sync::atomic::Ordering::Relaxed)) as f64);
        let Some((i, was, _)) = s0.chunk_residents().into_iter().map(|(i, v)| { let s = v.iter().map(|&(l, e)| sc(l, e)).sum::<f64>(); (i, v, s) }).min_by(|a, b| a.2.total_cmp(&b.2)) else {
            return Ok(None);
        };
        let r = self.exp0.as_mut().unwrap().release_chunk(&self.g, i);
        // also after an error part-way: an expert that left the store is the CPU's from now on, or nobody computes it
        let gone: Vec<(usize, usize)> = match &r {
            Ok(g) => g.clone(),
            Err(_) => was.into_iter().filter(|&(l, e)| !self.exp0.as_ref().unwrap().has(l, e)).collect(),
        };
        if let Some(w) = self.worker.as_ref() {
            for &(l, e) in &gone {
                w.on_cpu[l * ne + e].store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
        self.given_up.extend(gone.iter().copied());
        // tiering plans from where each expert is computed: these are the CPU's now
        if let Some(t) = self.tier {
            for &(l, e) in &gone {
                t.set_loc(l, e, if self.arena.is_some_and(|a| a.get(l, e).is_some()) { crate::tier::LOC_ARENA } else { crate::tier::LOC_FILE });
            }
        }
        self.g.bind();
        r.map(|_| Some(gone.len()))
    }

    /// Back a given-up chunk of the main GPU's expert store again and fill it with the hottest experts now on the CPU
    /// side that have RAM copies. Between tokens only. Returns how many experts came back, or None when every chunk is
    /// backed.
    pub fn take_chunk(&mut self) -> Result<Option<usize>> {
        check_handoff_poison(self.is_handoff_poisoned())?;
        self.adapt_flush()?;
        let ne = self.m.cfg.n_experts;
        let _l = crate::memledger::label("expert store, main GPU (adaptive cache)");
        let Some(s0) = self.exp0.as_ref() else { return Ok(None) };
        let (_, n, mapped) = s0.chunk_info();
        if mapped == n {
            return Ok(None);
        }
        let backed: std::collections::HashSet<usize> = s0.chunk_residents().into_iter().map(|(i, _)| i).collect();
        let i = (0..n).find(|i| !backed.contains(i)).unwrap();
        let (Some(w), Some(arena)) = (self.worker.as_ref(), self.arena) else {
            // no CPU worker or arena: back the chunk empty (adaptive residency, if any, fills it)
            self.exp0.as_mut().unwrap().fill_chunk(&self.g, i, &[])?;
            return Ok(Some(0));
        };
        let sc = |l: usize, e: usize| f32::from_bits(w.score[l * ne + e].load(std::sync::atomic::Ordering::Relaxed));
        let mut cand: Vec<(f32, usize, usize)> = (0..w.score.len())
            .filter_map(|k| {
                let (l, e) = (k / ne, k % ne);
                (w.on_cpu[k].load(std::sync::atomic::Ordering::Relaxed) && arena.get(l, e).is_some()).then(|| (sc(l, e), l, e))
            })
            .collect();
        cand.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let items: Vec<((usize, usize), crate::experts::RawExpert)> = cand
            .iter()
            .take(4096)
            .map(|&(_, l, e)| {
                let [gate, up, down] = arena.get(l, e).unwrap();
                let x = &self.m.layers[l].experts[e];
                ((l, e), crate::experts::RawExpert { gate, up, down, gu: x.gate.ty, dn: x.down.ty })
            })
            .collect();
        let r = self.exp0.as_mut().unwrap().fill_chunk(&self.g, i, &items);
        // also after an error part-way: an expert now in the store is no longer the CPU's, or both compute it
        let placed: Vec<(usize, usize)> = match &r {
            Ok(p) => p.clone(),
            Err(_) => items.iter().map(|x| x.0).filter(|&(l, e)| self.exp0.as_ref().unwrap().has(l, e)).collect(),
        };
        for &(l, e) in &placed {
            self.given_up.remove(&(l, e));
            w.on_cpu[l * ne + e].store(false, std::sync::atomic::Ordering::Relaxed);
            if let Some(t) = self.tier {
                t.set_loc(l, e, crate::tier::LOC_GPU);
            }
        }
        // every chunk backed again: no expert is the CPU's for want of a chunk
        if self.exp0.as_ref().is_some_and(|s| s.chunk_info().2 == s.chunk_info().1) {
            self.given_up.clear();
        }
        self.g.bind();
        r.map(|_| Some(placed.len()))
    }

    /// Numerics switches as resolved on this machine, per GPU (DSX_NOFMA, DSX_T16_SPLIT) plus the resolved Q6_K
    /// decode kernel regime (DSX_Q6_FAST, DSX_Q6_EXACT, DSX_FUSE2): states computed under other values must not be
    /// reused (the session cache and chatpool fingerprint).
    pub fn numerics_ident(&self) -> String {
        let gpus: Vec<(i32, bool, (usize, usize))> = std::iter::once((
            self.g.ordinal,
            self.g.nofma,
            self.exp0.as_ref().map_or((0, 0), |x| x.t16_split()),
        ))
        .chain(self.aux.iter().map(|a| (a.g.ordinal, a.g.nofma, a.exp.t16_split())))
        .collect();
        let base = format_numerics_ident_full(&gpus, self.q6_fast, self.q6_exact, self.fuse2, self.q6_w16, self.bf16_index);
        let batch_decode = std::env::var("DSX_BATCH_DECODE").ok();
        let batch_max = std::env::var("DSX_BATCH_MAX").ok();
        let max = prefill::parse_batch_max(batch_decode.as_deref(), batch_max.as_deref()).unwrap_or(1);
        let mut ident = format!("{base};q6multi={}:batch={max}:defer_multi={:?}", self.q6_multi as u8, crate::handoff::defer_for(2));
        ident.push_str(self.prefill_index.ident());
        ident.push_str(tp2::tag(self.tp.is_some()));
        if crate::fp4_cache::layout().packed() { ident.push_str(":fp4_cache=v3"); }
        if let Some(r) = crate::handoff::tail_skip() {
            ident.push_str(&format!(":tail_skip={r}"));
        }
        // suffix drafting computes a lone conversation's tokens with the multi-row kernels: states written with it
        // and without it are not the same numbers
        if let Some(tag) = crate::spec_suffix::ident_tag(&crate::spec_suffix::SuffixCfg::from_env(), crate::spec_suffix::PassEnv::live()).filter(|_| self.spec.is_some()) {
            ident.push_str(&tag);
        }
        ident
    }

    /// Whether GPU-side greedy argmax is enabled (`DSX_GPU_ARGMAX`, default true).
    pub fn gpu_argmax(&self) -> bool {
        self.gpu_argmax
    }

    /// true when a GPU store (main or aux) holds expert e of layer l
    fn resident(&self, l: usize, e: usize) -> bool {
        self.exp0.as_ref().is_some_and(|s| s.has(l, e)) || self.aux.iter().any(|a| a.exp.has(l, e))
    }

    /// The aux GPUs' part of one pass over all layers (T tokens): per layer each waits for the main GPU's picks, runs
    /// its resident ones and hands its sum back in its own slot.
    fn enqueue_aux(&self, t: usize) -> Result<()> {
        self.enqueue_aux_range(t, 0..self.n_visits())
    }

    fn aux_fast_plan(&self, a: &Aux, li: usize, t: usize) -> crate::handoff::AuxFastPlan {
        let main_can = self.exp0.as_ref().is_some_and(|s0| s0.can_emit_aux_pkt_t1(li));
        crate::handoff::resolve_aux_fast_plan(
            self.aux_fast,
            t,
            main_can,
            a.exp.uses_gu_iq1_t1(li),
            a.exp.uses_down_dp4a_t1(li),
        )
    }

    fn enqueue_aux_range(&self, t: usize, visits: std::ops::Range<usize>) -> Result<()> {
        let Some(xch) = self.xch else { return Ok(()) };
        let c = &self.m.cfg;
        let pkt_off = crate::handoff::aux_pkt(c.dim) as u64;
        for (i, a) in self.aux.iter().enumerate() {
            let (g1, s1) = (&a.g, &a.exp);
            g1.bind();
            let y_aux_dev = a.xdev + crate::handoff::aux_y(i, c.dim) as u64;
            let ev_on = !a.ev.is_empty();
            for vi in visits.clone() {
                let (li, pass) = self.visit(vi);
                let seq = nvlink::epoch(self.seq_base, vi);
                let plan = self.aux_fast_plan(a, li, t);
                let wait_off = if plan.use_pkt { crate::handoff::AUX_ROUTE } else { crate::handoff::ROUTE };
                if let Some(peer) = &a.peer {
                    peer.request.receive(g1, seq, nvlink::WAIT_CYCLES, s1.sel.ptr, t * c.top_k)?;
                } else {
                    g1.wait_value(a.xdev + wait_off as u64, seq)?;
                }
                let ev = |k: usize| {
                    if ev_on && pass == 0 && !self.evprof_failed.get() {
                        if let Err(err) = g1.record(a.ev[li * 4 + k].raw(), false) {
                            self.note_ev_record_err("aux event", err);
                        }
                    }
                };
                ev(0);
                if let Some(peer) = &a.peer {
                    s1.peer_plan(g1, peer.plan, li, c.top_k, t)?;
                } else if plan.use_pkt {
                    s1.ingest_aux_pkt_zerocopy_t1(g1, li, a.xdev + pkt_off, c.top_k)?;
                } else {
                    g1.htod(s1.sel.ptr, xch.sel(t * c.top_k))?;
                    g1.htod(s1.wts.ptr, xch.wts(t * c.top_k))?;
                    g1.htod(s1.x.ptr, xch.x(t))?;
                }
                ev(1);
                let timed = if t == 1 && pass == 0 && self.tier_sample == Some(li) { a.tev } else { None };
                if let Some([e0, _]) = timed {
                    g1.record(e0, false)?;
                }
                let out_ptr = if plan.direct_out { y_aux_dev } else { s1.out.ptr };
                if let Some(peer) = &a.peer {
                    s1.run_peer(g1, li, c.top_k, t, peer.request.data())?;
                } else if plan.use_pkt {
                    s1.run_device_from_aux_pkt_t1(g1, li, c.top_k, out_ptr)?;
                } else if t == 1 {
                    s1.run_device(g1, li, s1.sel.ptr, s1.wts.ptr, c.top_k, s1.x.ptr, out_ptr)?;
                } else {
                    s1.run_device_fast(g1, li, s1.sel.ptr, s1.wts.ptr, c.top_k, t, s1.x.ptr, out_ptr)?;
                }
                if let Some([_, e1]) = timed {
                    g1.record(e1, false)?;
                }
                ev(2);
                if let Some(peer) = &a.peer {
                    peer.reply.push(g1, seq, &peer.request, s1.out.ptr, t * c.dim * 4)?;
                    ev(3);
                    continue;
                }
                if !plan.direct_out {
                    g1.dtoh(xch.y_aux(i, t), s1.out.ptr)?;
                }
                ev(3);
                g1.write_value(a.xdev + crate::handoff::aux_flag(i) as u64, seq)?;
            }
        }
        Ok(())
    }

    /// Router, shared expert and the main GPU's resident experts here; CPU and aux GPUs through the exchange; no host
    /// sync.
    /// `x` [t][dim] in, `a` [t][dim] out (t <= 8).
    fn moe_fast_t(&mut self, li: usize, x: u64, a: u64, t: usize, residual: Option<(u64, u64)>, published_any: Option<&mut bool>) -> Result<()> {
        let m = self.m;
        let c = &m.cfg;
        let d = c.dim;
        // the handoff counts visits (with the loop adapter the core layers come once per pass)
        let vi = self.cur_visit;
        let seq = nvlink::epoch(self.seq_base, vi);
        let lora = self.cur_lora;
        let sampled = self.cur_pass == 0 && self.tier_sample == Some(li);
        let ev_on = self.evprof.is_some();
        let l = &self.layers[li];
        if ev_on {
            self.ev(li, 1);
        }
        self.gemv_t(&l.gate_w, x, self.tmp.ptr, t)?;
        let idx_buf = self.tmp2.ptr; // [t][k] i32 then [t][k] f32 at +256
        // one token: top-k and publish in one launch (router_publish, below)
        let fused = t == 1 && !self.skip_experts && self.pregate.is_none();
        if !fused {
            self.g.launch(self.k["router_topk"], (t as u32, 1, 1), 32, 0, &[Arg::P(self.tmp.ptr), Arg::P(l.gate_bias.ptr), Arg::P(idx_buf), Arg::P(idx_buf + 256), Arg::I(c.n_experts as i32), Arg::I(c.top_k as i32), Arg::F(c.route_scale), Arg::P(self.bonus_ptr(li))])?;
        }
        if let (Some(pg), 1) = (self.pregate.as_ref(), t) {
            // actual picks of this layer next to the prediction made one layer earlier
            self.g.dtod(pg.ptr + (li * 64 + 32) as u64, idx_buf, c.top_k * 4)?;
            if li + 1 < c.n_layers && std::env::var("DSX_PREGATE").is_ok_and(|v| v == "1") {
                let ln = &self.layers[li + 1];
                let scratch = pg.ptr + (c.n_layers * 64) as u64; // [8] i32 then [8] f32 weights
                self.gemv_t(&ln.gate_w, x, self.tmp.ptr, 1)?;
                self.g.launch(self.k["router_topk"], (1, 1, 1), 32, 0, &[Arg::P(self.tmp.ptr), Arg::P(ln.gate_bias.ptr), Arg::P(pg.ptr + ((li + 1) * 64) as u64), Arg::P(scratch + 32), Arg::I(c.n_experts as i32), Arg::I(8), Arg::F(c.route_scale), Arg::P(0)])?;
            }
        }
        if ev_on {
            self.ev(li, 2);
        }
        let d0 = self.xch_dev;
        if self.skip_experts {
            // profiling only (DSX_SKIP_EXPERTS=1): the dense half without routed experts (wrong output)
            let l = &self.layers[li];
            let inter = c.inter;
            let (g_ptr, u_ptr, hm) = (self.tmp.ptr, self.tmp.ptr + (t * inter * 4) as u64, self.tmp.ptr + (2 * t * inter * 4) as u64);
            self.gemv_t(&l.sh_gate, x, g_ptr, t)?;
            self.gemv_t(&l.sh_up, x, u_ptr, t)?;
            self.g.launch(self.k["swiglu"], ((inter as u32).div_ceil(256), t as u32, 1), 256, 0, &[Arg::P(g_ptr), Arg::P(u_ptr), Arg::I(inter as i32), Arg::P(0), Arg::P(hm), Arg::I(inter as i32), Arg::F(c.swiglu_limit)])?;
            return self.gemv_t(&l.sh_down, hm, a, t);
        }
        // DSX_DEFER (decode): the CPU may still be reading the previous layer's picks and input; publishing overwrites them
        let deferred = crate::handoff::defer_for(t).is_some();
        if deferred && vi > 0 {
            self.flag_wait(d0 + crate::handoff::XACK as u64, seq - 1)?;
        }
        if let Some(p) = published_any {
            *p = true;
        }
        if fused {
            self.g.launch(self.k["router_publish"], (1, 1, 1), 1024, 0, &[Arg::P(self.tmp.ptr), Arg::P(self.layers[li].gate_bias.ptr), Arg::P(idx_buf), Arg::P(idx_buf + 256), Arg::I(c.n_experts as i32), Arg::I(c.top_k as i32), Arg::F(c.route_scale), Arg::P(self.bonus_ptr(li)), Arg::P(x), Arg::I(d as i32), Arg::P(d0), Arg::I(seq as i32)])?;
        } else {
            self.g.launch(self.k["publish_route"], (1, 1, 1), 1024, 0, &[Arg::P(idx_buf), Arg::P(idx_buf + 256), Arg::I(c.top_k as i32), Arg::P(x), Arg::I(d as i32), Arg::P(d0), Arg::I(seq as i32), Arg::I(t as i32)])?;
        }
        let timed = if t == 1 && sampled { self.tev0 } else { None };
        if let Some([a, _]) = timed {
            self.g.record(a, false)?;
        }
        for a in &self.aux {
            if let Some(peer) = &a.peer {
                let mark = |k: usize| {
                    if self.cur_pass == 0 && !a.send_ev.is_empty() && !self.evprof_failed.get() {
                        if let Err(e) = self.g.record(a.send_ev[li][k].raw(), false) {
                            self.note_ev_record_err("peer send", e);
                        }
                    }
                };
                mark(0);
                peer.publish(&self.g, seq, d, c.top_k, t, a.exp.peer_mode(li, t), x, idx_buf)?;
                mark(1);
            }
        }
        let emit_aux_pkt = self.aux.iter().any(|a| a.peer.is_none() && self.aux_fast_plan(a, li, t).use_pkt);
        match self.exp0.as_ref() {
            Some(s0) if emit_aux_pkt => s0.run_device_pub_aux(
                &self.g,
                li,
                idx_buf,
                idx_buf + 256,
                c.top_k,
                x,
                self.out0.ptr,
                d0 + crate::handoff::aux_pkt(d) as u64,
                d0 + crate::handoff::AUX_ROUTE as u64,
                seq,
            )?,
            Some(s0) if t == 1 => s0.run_device(&self.g, li, idx_buf, idx_buf + 256, c.top_k, x, self.out0.ptr)?,
            Some(s0) => s0.run_device_fast(&self.g, li, idx_buf, idx_buf + 256, c.top_k, t, x, self.out0.ptr)?,
            None => self.g.memset(self.out0.ptr, t * d * 4)?,
        }
        if let Some([_, b]) = timed {
            self.g.record(b, false)?;
        }
        if ev_on {
            self.ev(li, 3);
        }
        let inter = c.inter;
        let (g_ptr, u_ptr, hm) = (self.tmp.ptr, self.tmp.ptr + (t * inter * 4) as u64, self.tmp.ptr + (2 * t * inter * 4) as u64);
        let l = &self.layers[li];
        // one token, Q8_0 gate and up on the one-row-per-warp path: both dots and swiglu in one launch (gemv_q8r_gu)
        let gu = |w: &DMat| w.ty == GType::Q8_0 && w.q8r && !w.act_fp8 && w.rows >= 2048;
        let gu_q6 = |w: &DMat| w.q6.is_some() && w.ty != GType::Q5K && !w.act_fp8 && w.rows == inter && w.rows >= 512 && w.cols == l.sh_gate.cols;
        if t == 1 && self.fuse2 && self.q8r1 && gu(&l.sh_gate) && gu(&l.sh_up) && lora.is_none() {
            let ((gw, gs, _), (uw, us, _)) = (l.sh_gate.ptrs(0), l.sh_up.ptrs(0));
            self.g.launch(self.k["gemv_q8r_gu"], ((inter as u32).div_ceil(4), 1, 1), 128, 0, &[Arg::P(gw), Arg::P(gs), Arg::P(uw), Arg::P(us), Arg::P(x), Arg::P(hm), Arg::I(inter as i32), Arg::I(l.sh_gate.cols as i32), Arg::F(c.swiglu_limit)])?;
        } else if t == 1 && self.fuse2 && self.q6_fast && gu_q6(&l.sh_gate) && gu_q6(&l.sh_up) && lora.is_none() {
            let ([glo, ghi, gsc, gd], _, _) = l.sh_gate.planes(0);
            let ([ulo, uhi, usc, ud], _, _) = l.sh_up.planes(0);
            self.g.launch(self.k["gemv_q6_gu_swiglu_exact"], ((inter as u32).div_ceil(4), 1, 1), 128, 0, &[Arg::P(glo), Arg::P(ghi), Arg::P(gsc), Arg::P(gd), Arg::P(ulo), Arg::P(uhi), Arg::P(usc), Arg::P(ud), Arg::P(x), Arg::P(hm), Arg::I(inter as i32), Arg::I(l.sh_gate.cols as i32), Arg::F(c.swiglu_limit)])?;
        } else {
            self.gemv_t(&l.sh_gate, x, g_ptr, t)?;
            self.gemv_t(&l.sh_up, x, u_ptr, t)?;
            if let Some(lo) = &lora {
                self.lora_add(&lo.w1, x, d, false, g_ptr, inter, t, looped::Z_W1, lo.scale)?;
                self.lora_add(&lo.w3, x, d, false, u_ptr, inter, t, looped::Z_W3, lo.scale)?;
            }
            self.g.launch(self.k["swiglu"], ((inter as u32).div_ceil(256), t as u32, 1), 256, 0, &[Arg::P(g_ptr), Arg::P(u_ptr), Arg::I(inter as i32), Arg::P(0), Arg::P(hm), Arg::I(inter as i32), Arg::F(c.swiglu_limit)])?;
        }
        self.gemv_t(&self.layers[li].sh_down, hm, a, t)?;
        if let Some(lo) = &lora {
            self.lora_add(&lo.w2, hm, inter, false, a, d, t, looped::Z_W2, lo.scale)?;
        }
        if ev_on {
            self.ev(li, 4);
        }
        // tiering: in the sampled layer, time the main GPU's waits for the CPU's experts and then the aux GPUs'
        let waits = if t == 1 && sampled { self.twait.clone() } else { None };
        if let Some(w) = &waits {
            self.g.record(w[0], false)?;
        }
        // the CPU's experts: this visit's (or, deferred, the previous visit's; the last visit, and with the loop adapter
        // the anchor and the end of each pass, wait for their own too: the residual there must be complete)
        let nv = self.n_visits();
        let flush = |v: usize| v + 1 == nv || self.lp.as_ref().is_some_and(|g| g.flush(v));
        let last = flush(vi);
        let carried = vi > 0 && !flush(vi - 1);
        self.flag_wait(d0 + crate::handoff::CPU as u64, seq)?;
        let mut cpu_mask = 1;
        // one token, deferred: the injection and the 16-byte post-weights copy go into the combine launch (combine_post)
        let fuse = deferred && residual.is_none() && self.combine_fused;
        let mut inj_off = -1i32;
        if deferred {
            // deferred slots: even visits bit 1, odd visits bit 2
            let slot = |v: usize| if v % 2 == 0 { 2 } else { 4 };
            // deferred experts enter the residual with their own layer's output weights (adding them to the next layer's
            // expert output instead mixes them with the wrong weights: KL 0.395 vs 0.383 at DSX_DEFER=3)
            let post = |v: usize| self.dpost.ptr + ((v % 2) * crate::handoff::MAXT * 24 * 4) as u64;
            let inject = true;
            if inject {
                // this layer's output weights (mix_f, from the par stream), for its own deferred experts next layer
                self.hc_join_main()?;
                if let Some((_, mix)) = residual {
                    self.g.dtod(post(vi), mix, t * 24 * 4)?;
                } else if !fuse {
                    self.g.dtod(self.dpost.ptr + ((vi % 2) * 16) as u64, self.mix_f.ptr + 16, 16)?;
                }
            }
            if carried {
                self.flag_wait(d0 + crate::handoff::CPUD as u64, seq - 1)?;
                if inject {
                    let off = if (vi - 1) % 2 == 0 { crate::handoff::y_cpu2(d) } else { crate::handoff::y_cpu3(d) };
                    if fuse {
                        inj_off = off as i32;
                    } else if let Some((h, _)) = residual {
                        self.g.launch(self.k["hc_add_post_rows"], ((d as u32).div_ceil(256), t as u32, 1), 256, 0,
                            &[Arg::P(h), Arg::P(d0 + off as u64), Arg::P(post(vi - 1)), Arg::I(d as i32)])?;
                    } else {
                        self.hc_join_main()?;
                        self.g.launch(self.k["hc_add_post"], ((d as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(self.h.ptr), Arg::P(d0 + off as u64), Arg::P(self.dpost.ptr + (((vi - 1) % 2) * 16) as u64), Arg::I(d as i32)])?;
                    }
                } else {
                    cpu_mask |= slot(vi - 1);
                }
            }
            if last {
                self.flag_wait(d0 + crate::handoff::CPUD as u64, seq)?;
                cpu_mask |= slot(vi);
            }
        }
        if ev_on {
            self.ev(li, 5);
        }
        if let Some(w) = &waits {
            self.g.record(w[1], false)?;
        }
        // Preserve aux addition order, including mixed mapped and peer devices.
        let mut ys = [Arg::P(0); crate::handoff::MAX_AUX];
        for (i, aux) in self.aux.iter().enumerate() {
            ys[i] = if let Some(peer) = &aux.peer {
                peer.reply.join(&self.g, seq, nvlink::WAIT_CYCLES)?;
                Arg::P(peer.reply.data())
            } else {
                self.flag_wait(d0 + crate::handoff::aux_flag(i) as u64, seq)?;
                Arg::P(d0 + crate::handoff::aux_y(i, d) as u64)
            };
            if let Some(w) = &waits {
                self.g.record(w[2 + i], false)?;
            }
        }
        if ev_on {
            self.ev(li, 6);
        }
        if fuse {
            let prev = self.dpost.ptr + (((vi + 1) % 2) * 16) as u64; // (vi - 1) % 2, used only when carried
            self.g.launch(
                self.k["combine_post"],
                ((d as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[Arg::P(a), Arg::P(self.out0.ptr), Arg::P(d0), Arg::I(d as i32), Arg::I(cpu_mask), Arg::I(self.aux.len() as i32), Arg::I(crate::handoff::y_cpu2(d) as i32), Arg::I(crate::handoff::y_cpu3(d) as i32), Arg::P(self.h.ptr), Arg::I(inj_off), Arg::P(prev), Arg::P(self.dpost.ptr + ((vi % 2) * 16) as u64), Arg::P(self.mix_f.ptr), Arg::I(self.fuse4 as i32), ys[0], ys[1], ys[2], ys[3], ys[4]],
            )?;
            // the layer's closing hc_post ran inside combine_post
            self.post_ffn_done = self.fuse4;
        } else {
            self.g.launch(self.k["combine_experts"], (((t * d) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(a), Arg::P(self.out0.ptr), Arg::P(d0), Arg::I(d as i32), Arg::I(cpu_mask), Arg::I(self.aux.len() as i32), Arg::I(t as i32), Arg::I(crate::handoff::y_cpu2(d) as i32), Arg::I(crate::handoff::y_cpu3(d) as i32), ys[0], ys[1], ys[2], ys[3], ys[4]])?;
        }
        if ev_on {
            self.ev(li, 7);
        }
        Ok(())
    }

    /// attention for t <= 8 queries (sparse_attn's contract): split-K partials, then the merge with the sink.
    /// DSX_OLD_ATTN=1 runs the serial single-kernel version.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sparse_attn_small(&self, t: usize, q: u64, win: u64, win_idx: u64, w: usize, comp: u64, comp_idx: u64, k: usize, sinks: u64, o: u64) -> Result<()> {
        let c = &self.m.cfg;
        let (nh, hd) = (c.n_heads, c.head_dim);
        let scale = 1.0 / (hd as f32).sqrt();
        if std::env::var_os("DSX_OLD_ATTN").is_some() {
            return self.g.launch(self.k[cache_reader("sparse_attn")], (t as u32, (nh / 8) as u32, 1), 256, 0, &[Arg::P(q), Arg::P(win), Arg::P(win_idx), Arg::I(w as i32), Arg::P(comp), Arg::P(comp_idx), Arg::I(k as i32), Arg::P(sinks), Arg::P(o), Arg::I(nh as i32), Arg::I(hd as i32), Arg::F(scale)]);
        }
        let s = (w + k).div_ceil(32);
        anyhow::ensure!(s <= ATTN_SPLITS, "attention over {} rows: more than {ATTN_SPLITS} tiles", w + k);
        self.g.launch(self.k[cache_reader("sparse_attn_tile")], (t as u32, (nh / 16) as u32, s as u32), 256, 0, &[Arg::P(q), Arg::P(win), Arg::P(win_idx), Arg::I(w as i32), Arg::P(comp), Arg::P(comp_idx), Arg::I(k as i32), Arg::P(self.attn_part.ptr), Arg::I(nh as i32), Arg::I(hd as i32), Arg::F(scale)])?;
        self.g.launch(self.k["sparse_attn_merge"], (t as u32, nh as u32, 1), 256, 0, &[Arg::P(self.attn_part.ptr), Arg::I(s as i32), Arg::P(sinks), Arg::P(o), Arg::I(nh as i32), Arg::I(hd as i32)])
    }

    /// Apply every queued `on_cpu` flag update to the CPU worker.
    fn flush_adapt_flags(&mut self) {
        if let Some(w) = self.worker.as_ref() {
            for (i, v) in self.adapt_flags.drain(..) {
                w.on_cpu[i].store(v, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    /// Between tokens, on every adaptive store (the main GPU's, fast-linked aux GPUs'): make finished replacements
    /// resident, then start up to `adapt` more per store: non-resident experts with the highest decayed usage take the
    /// slot of the coldest same-typed resident across the stores with room.
    /// The GPUs and the CPU worker are idle here (step downloaded the logits). An expert is computed by exactly one
    /// side in every token: the CPU stops at commit, starts again at eviction.
    /// Runs after the token's last launch and before its sync, while GPU0 still computes the last layer and the head:
    /// picks replacements and starts them (their copies wait for the token on the side stream); the victims' on_cpu flags
    /// go to `adapt_flags` for after the sync. Finished replacements are committed after the sync (`adapt_commit`).
    fn adapt_step(&mut self, budget: usize) -> Result<()> {
        if self.is_handoff_poisoned() {
            return Ok(());
        }
        let ne = self.m.cfg.n_experts;
        let tier = self.tier;
        let mut started = 0;
        let mut swap_err: Option<(anyhow::Error, bool, bool)> = None;
        {
            let (Some(w), Some(arena)) = (self.worker.as_ref(), self.arena) else { return Ok(()) };
            // replacements in flight on any store, tiering's included (typically <= 16 entries: flat Vec beats HashSet)
            let pending: Vec<(usize, usize)> =
                self.exp0.iter().flat_map(|s| s.pending()).chain(self.aux.iter().flat_map(|a| a.exp.pending())).collect();
            let flags = &mut self.adapt_flags;
            let mut stores: Vec<(&Gpu, &mut crate::experts::GpuExperts)> =
                self.exp0.as_mut().map(|s| (&self.g, s)).into_iter().chain(self.aux.iter_mut().filter(|a| a.adaptive).map(|a| (&a.g, &mut a.exp))).collect();
            // The requested budget never overrides the free staging slots.
            let room: usize = stores.iter().map(|(_, s)| s.swap_room()).sum::<usize>().min(budget);
            if room == 0 {
                return Ok(());
            }
            let sc = |l: usize, e: usize| f32::from_bits(w.score[l * ne + e].load(std::sync::atomic::Ordering::Relaxed));
            // Fast flat scan over scores: defer division, pending check, and arena RwLock/HashMap lookup to top candidates
            let mut raw_cand: Vec<(f32, usize)> = Vec::new();
            for i in 0..w.score.len() {
                let v = f32::from_bits(w.score[i].load(std::sync::atomic::Ordering::Relaxed));
                if v >= 1.0 && w.on_cpu[i].load(std::sync::atomic::Ordering::Relaxed) {
                    raw_cand.push((v, i));
                }
            }
            if raw_cand.is_empty() {
                return Ok(());
            }
            raw_cand.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            let mut cand: Vec<(f32, usize, usize, [&'static [u8]; 3])> = Vec::with_capacity(room * 4);
            for &(v, i) in &raw_cand {
                let (l, e) = (i / ne, i % ne);
                if pending.contains(&(l, e)) {
                    continue;
                }
                if let Some(raw) = arena.get(l, e) {
                    cand.push((v, l, e, raw));
                    if cand.len() == room * 4 {
                        break;
                    }
                }
            }
            if cand.is_empty() {
                return Ok(());
            }
            // Only collect residents matching a candidate's (gate.ty, down.ty) and colder than that type's hysteresis cutoff.
            let mut key_max: Vec<((crate::gguf::GType, crate::gguf::GType), f32)> = Vec::new();
            for &(v, l, e, _) in &cand {
                let x = &self.m.layers[l].experts[e];
                let key = (x.gate.ty, x.down.ty);
                if let Some(entry) = key_max.iter_mut().find(|(k, _)| *k == key) {
                    if v > entry.1 {
                        entry.1 = v;
                    }
                } else {
                    key_max.push((key, v));
                }
            }
            let n_keys = key_max.len();
            let global_cutoff = cand[0].0 * 0.5;
            // per store, per active key index: up to `keep` coldest residents, descending so .pop() returns the coldest
            let mut victims: Vec<Vec<Vec<(f32, usize, usize)>>> = stores
                .iter()
                .map(|(_, s)| {
                    let mut buckets: Vec<Vec<(f32, usize, usize)>> = (0..n_keys).map(|_| Vec::new()).collect();
                    let keep = s.swap_room().min(room);
                    if keep == 0 {
                        return buckets;
                    }
                    for (vl, ve) in s.residents() {
                        let vs = sc(vl, ve);
                        if vs >= global_cutoff {
                            continue;
                        }
                        // an expert tiering exchanged in to take work off a late GPU stays while it rests
                        if tier.is_some_and(|t| t.rests(vl, ve)) {
                            continue;
                        }
                        let x = &self.m.layers[vl].experts[ve];
                        let key = (x.gate.ty, x.down.ty);
                        let Some(ki) = key_max.iter().position(|(k, _)| *k == key) else { continue };
                        if vs >= key_max[ki].1 * 0.5 {
                            continue;
                        }
                        buckets[ki].push((vs, vl, ve));
                    }
                    for list in &mut buckets {
                        if list.len() > keep {
                            let split = list.len() - keep;
                            list.select_nth_unstable_by(split, |a, b| b.0.total_cmp(&a.0));
                            list.drain(..split);
                        }
                        list.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                    }
                    buckets
                })
                .collect();
            for &(v, l, e, raw) in cand.iter() {
                if started == room {
                    break;
                }
                let x = &self.m.layers[l].experts[e];
                let key = (x.gate.ty, x.down.ty);
                let ki = key_max.iter().position(|(k, _)| *k == key).unwrap();
                let best = (0..stores.len())
                    .filter(|&i| stores[i].1.swap_room() > 0)
                    .filter_map(|i| victims[i][ki].last().map(|&(vs, _, _)| (vs, i)))
                    .min_by(|a, b| a.0.total_cmp(&b.0));
                let Some((vs, i)) = best else { continue };
                if vs >= v * 0.5 {
                    continue; // hysteresis: replace only clearly colder residents
                }
                let (_, vl, ve) = victims[i][ki].pop().unwrap();
                let (g, s) = &mut stores[i];
                let r = s.begin_swap(g, (vl, ve), (l, e), raw);
                let evicted = !s.has(vl, ve);
                // Reconcile CPU ownership immediately if the victim left the GPU table, even on error.
                if evicted {
                    flags.push((vl * ne + ve, true));
                    if let Some(t) = tier {
                        t.set_loc(vl, ve, if arena.get(vl, ve).is_some() { crate::tier::LOC_ARENA } else { crate::tier::LOC_FILE });
                    }
                }
                match r {
                    Ok(true) => {
                        started += 1;
                        self.adapt_swaps += 1;
                        if let Some(t) = tier {
                            t.note_adaptive_swap();
                        }
                    }
                    Ok(false) => break,
                    Err(se) => {
                        swap_err = Some((se.err, evicted || se.evicted_victim.is_some(), se.fatal_poison));
                        break;
                    }
                }
            }
        }
        if let Some((err, evicted, fatal)) = swap_err {
            // B5: always flush every already-queued `adapt_flags` entry (including any earlier
            // successful swaps and any evicted victim from the failing swap) before propagating Err,
            // and latch fatal poison whenever a CUDA failure occurred after eviction/mutation.
            self.flush_adapt_flags();
            if evicted || fatal || !crate::gpu::no_memory(&err) {
                self.poison_handoff();
            }
            return Err(err);
        }
        Ok(())
    }

    /// After a token's sync: make finished replacements resident (table writes precede the next token's kernels)
    fn adapt_commit(&mut self) -> Result<()> {
        self.commit_swaps(false)
    }

    /// Before streamed prefill or evaluation, finish and commit every in-flight replacement.
    pub(crate) fn adapt_flush(&mut self) -> Result<()> {
        self.commit_swaps(true)
    }

    /// Commit finished replacements on every store that swaps (adaptive ones, and fixed sets taking tiering's moves):
    /// the CPU stops computing the new experts, tiering learns their store and frees their prefetch slots.
    fn commit_swaps(&mut self, all: bool) -> Result<()> {
        if self.is_handoff_poisoned() {
            return Ok(());
        }
        let ne = self.m.cfg.n_experts;
        let Some(w) = self.worker.as_ref() else { return Ok(()) };
        let tier = self.tier;
        let mut done: Vec<(usize, usize, usize)> = vec![];
        // a store that fails does not keep the others' (or its own earlier) commits from being booked below
        let mut failed: Option<anyhow::Error> = None;
        let mut book = |st: usize, r: crate::experts::CommitResult| {
            done.extend(r.committed.into_iter().map(|(l, e)| (st, l, e)));
            if let Some(e) = r.err {
                if failed.is_none() {
                    failed = Some(e);
                }
            }
        };
        if let Some(s) = self.exp0.as_mut() {
            book(0, s.commit_ready_detailed(&self.g, all));
        }
        for (i, a) in self.aux.iter_mut().enumerate() {
            book(i + 1, a.exp.commit_ready_detailed(&a.g, all));
        }
        for (st, l, e) in done {
            w.on_cpu[l * ne + e].store(false, std::sync::atomic::Ordering::Relaxed);
            if let Some(t) = tier {
                t.set_loc(l, e, crate::tier::LOC_GPU + st as u8);
                if let Some(k) = self.tier_moves.iter().position(|m| m.0 == (l, e)) {
                    let (_, slot) = self.tier_moves.swap_remove(k);
                    // an exchange has two copies in flight: the slot is free once both landed
                    if !self.tier_moves.iter().any(|m| m.1 == slot) {
                        if let Some(pf) = t.prefetch() {
                            pf.release(slot);
                        }
                    }
                }
            }
        }
        self.g.bind();
        if let Some(err) = failed {
            // Quarantine any remaining in-flight prefetch slots, flush pending CPU flags, and latch
            // fatal poison so no further requests or tiering moves run on a failed commit/sync.
            if let Some(t) = tier {
                if let Some(pf) = t.prefetch() {
                    for &(_, slot) in &self.tier_moves {
                        pf.quarantine(slot);
                    }
                }
            }
            self.flush_adapt_flags();
            self.poison_handoff();
            return Err(err);
        }
        Ok(())
    }

    /// Between tokens (and, with `idle`, in a pause): start at most one of tiering's planned moves, checked against the
    /// current state (a stale plan is dropped). GPU moves use the protocol of adapt_step: a victim leaves its store's
    /// table now and the CPU computes it from the next token on; the new expert enters a table only at commit, after its
    /// copy completed.
    /// * A move from the CPU: the new expert (on no GPU) replaces a colder resident of a fixed-set store.
    /// * An exchange: the new expert leaves a late GPU for an early one, whose colder victim takes its slot there. Both
    ///   leave their tables before either copy starts, so no expert is ever resident on two GPUs; until their copies
    ///   land, the CPU computes both.
    /// * A move into the arena (pauses only): a hot expert of the file side takes a cold one's place in the arena.
    fn tier_step(&mut self, idle: bool) -> Result<bool> {
        guard_tier_maintenance(self.is_handoff_poisoned(), || {
        let (Some(t), Some(w)) = (self.tier, self.worker.as_ref()) else { return Ok(false) };
        if self.tier_off {
            return Ok(false);
        }
        let Some(pf) = t.prefetch() else { return Ok(false) };
        let Some((slot, mv)) = pf.take(idle) else { return Ok(false) };
        let m = self.m;
        let ne = m.cfg.n_experts;
        let ((l, e), (vl, ve)) = (mv.new, mv.victim);
        let (x, v) = (&m.layers[l].experts[e], &m.layers[vl].experts[ve]);
        let types = (x.gate.ty, x.down.ty);
        let fits = |raw: [&[u8]; 3], x: &crate::model::Expert| raw[0].len() == x.gate.bytes().len() && raw[1].len() == x.up.bytes().len() && raw[2].len() == x.down.bytes().len();
        let busy = self.exp0.iter().flat_map(|s| s.pending()).chain(self.aux.iter().flat_map(|a| a.exp.pending())).any(|p| p == (l, e) || p == (vl, ve));
        let on_cpu = |l: usize, e: usize| w.on_cpu[l * ne + e].load(std::sync::atomic::Ordering::Relaxed);
        let side = |(l, e): (usize, usize)| if self.arena.is_some_and(|a| a.get(l, e).is_some()) { crate::tier::LOC_ARENA } else { crate::tier::LOC_FILE };
        let (loc_new, loc_victim) = (side((l, e)), side((vl, ve)));
        if mv.store == crate::tier::TO_ARENA {
            // the new expert has no arena copy and is the CPU's or a GPU resident; the victim's copy is either read by the CPU (it computes the
            // victim) or by nobody (the victim is resident on a fixed-set store; an adaptive store's residents keep theirs).
            // Nothing is in a copy, and once the streams are done nothing reads the arena in a pause.
            let victim_ok = (on_cpu(vl, ve) && !self.resident(vl, ve) && !self.given_up.contains(&(vl, ve)))
                || (self.exp0.as_ref().is_some_and(|s| s.has(vl, ve)) && self.adapt == 0 && !self.store_dynamic)
                || self.aux.iter().any(|a| !a.adaptive && a.exp.has(vl, ve));
            // (a GPU resident gets a copy before an exchange takes it into an adaptive store)
            let ok = idle && !busy && (on_cpu(l, e) || self.resident(l, e)) && loc_new == crate::tier::LOC_FILE && victim_ok
                && self.arena.is_some_and(|a| a.get(vl, ve).is_some());
            let mut done = false;
            if let (true, Some(arena), Some(raw)) = (ok, self.arena, pf.parts(slot)) {
                if fits(raw, x) {
                    let sync_res = (|| -> Result<()> {
                        self.g.sync()?;
                        self.g.side_sync()?;
                        for a in &self.aux {
                            a.g.sync()?;
                            a.g.side_sync()?;
                        }
                        Ok(())
                    })();
                    if let Err(err) = sync_res {
                        pf.quarantine(slot);
                        self.poison_handoff();
                        self.g.bind();
                        return Err(err.context("tier: arena move sync"));
                    }
                    done = arena.replace((vl, ve), (l, e), raw);
                }
            }
            if done {
                if t.loc(l * ne + e) == crate::tier::LOC_FILE {
                    t.set_loc(l, e, crate::tier::LOC_ARENA);
                }
                t.set_in_arena(l, e, true);
                t.set_in_arena(vl, ve, false);
                if t.loc(vl * ne + ve) == crate::tier::LOC_ARENA {
                    t.set_loc(vl, ve, crate::tier::LOC_FILE);
                }
                t.note_done(&mv);
                self.tier_swaps += 1;
            }
            pf.release(slot);
            self.g.bind();
            return Ok(done);
        }
        // every store by its tiering index: the main GPU's, then the aux GPUs'
        let new_on_gpu = self.resident(l, e);
        let adapt0 = self.adapt;
        let move_res: std::result::Result<bool, TierMoveErr> = {
            let mut stores: Vec<Option<(&Gpu, &mut crate::experts::GpuExperts, bool)>> =
                std::iter::once(self.exp0.as_mut().map(|s| (&self.g, s, adapt0 > 0))).chain(self.aux.iter_mut().map(|a| Some((&a.g, &mut a.exp, a.adaptive)))).collect();
            let mut res: std::result::Result<bool, TierMoveErr> = Ok(false);
            match mv.from {
                None => {
                    if let (true, Some(Some((g, s, adaptive))), Some(raw)) = (!busy && !new_on_gpu && on_cpu(l, e), stores.get_mut(mv.store), pf.parts(slot)) {
                        // the victim is the CPU's from the next token on: with an arena it has its copy there
                        let copy = self.arena.is_none() || loc_victim == crate::tier::LOC_ARENA;
                        if copy && !*adaptive && s.has(vl, ve) && s.swap_room() > 0 && s.types(vl, ve) == Some(types) && fits(raw, x) {
                            let mut live = LiveTierStore { g, exp: *s };
                            res = run_tier_cpu_move(
                                &mut live,
                                t,
                                pf,
                                slot,
                                ne,
                                (l, e),
                                (vl, ve),
                                loc_victim,
                                raw,
                                &mut self.adapt_flags,
                                &mut self.tier_moves,
                            );
                        }
                    }
                }
                Some(src) if src != mv.store && src.max(mv.store) < stores.len() => {
                    let (lo, hi) = stores.split_at_mut(src.max(mv.store));
                    let (a, b) = (&mut lo[src.min(mv.store)], &mut hi[0]);
                    let (from, to) = if src < mv.store { (a, b) } else { (b, a) };
                    if let (false, Some((gf, sf, af)), Some((gt, st, at)), Some(raw), Some(vraw)) = (busy, from.as_mut(), to.as_mut(), pf.parts(slot), pf.victim_parts(slot)) {
                        // an adaptive store keeps an arena copy of each resident: whoever enters one must have it
                        let copies = (!*at || loc_new == crate::tier::LOC_ARENA) && (!*af || loc_victim == crate::tier::LOC_ARENA);
                        let ready = copies && sf.has(l, e) && st.has(vl, ve) && sf.swap_room() > 0 && st.swap_room() > 0
                            && sf.types(l, e) == Some(types) && st.types(vl, ve) == Some(types) && fits(raw, x) && fits(vraw, v);
                        if ready {
                            let mut from_live = LiveTierStore { g: gf, exp: *sf };
                            let mut to_live = LiveTierStore { g: gt, exp: *st };
                            res = run_tier_exchange(
                                &mut from_live,
                                &mut to_live,
                                t,
                                pf,
                                slot,
                                ne,
                                (l, e),
                                (vl, ve),
                                loc_new,
                                loc_victim,
                                raw,
                                vraw,
                                &mut self.adapt_flags,
                                &mut self.tier_moves,
                            );
                        }
                    }
                }
                Some(_) => {}
            }
            res
        };
        let started = match move_res {
            Ok(v) => v,
            Err(me) => {
                if me.evicted_any || me.fatal_poison {
                    self.flush_adapt_flags();
                }
                if me.fatal_poison {
                    self.poison_handoff();
                }
                self.g.bind();
                return Err(me.err);
            }
        };
        if started {
            t.note_done(&mv);
            self.tier_swaps += 1;
        } else {
            pf.release(slot);
        }
        self.g.bind();
        Ok(started)
        })
    }

    /// Run one tiering move step. Benign no-ops (prefetch not ready, stale move, busy slot) return `Ok(false)`.
    /// Fatal CUDA / swap / exchange / cancel / sync failures flush `adapt_flags`, stop the background planner,
    /// latch `poison_handoff()`, and propagate `Err` so callers fail closed instead of continuing on corrupted state.
    fn tier_step_logged(&mut self, idle: bool) -> Result<bool> {
        if self.is_handoff_poisoned() {
            return Ok(false);
        }
        let step_res = self.tier_step(idle);
        let already_poisoned = self.is_handoff_poisoned();
        let tier = self.tier;
        let mut poisoned = false;
        let mut tier_off = self.tier_off;
        let out = run_tier_step_logged(
            &mut poisoned,
            &mut tier_off,
            tier,
            || self.flush_adapt_flags(),
            |p| {
                *p = already_poisoned;
                step_res
            },
        );
        self.tier_off = tier_off;
        if poisoned || already_poisoned {
            self.poison_handoff();
        }
        self.g.bind();
        out
    }

    /// While the server is idle (a pause of tier::IDLE_MS): one slice of tiering's moves on the engine thread. Commits
    /// finished copies and starts the next prefetched move (at most one in flight per store) or does one arena move; no
    /// token runs, so a victim's CPU flag is set at once. Returns true while moves remain (the caller comes back at once).
    pub fn tier_idle(&mut self) -> Result<bool> {
        guard_tier_maintenance(self.is_handoff_poisoned(), || {
            let Some(t) = self.tier else { return Ok(false) };
            if !self.tier_swap || !t.is_idle() {
                return Ok(false);
            }
            let res = (|| -> Result<bool> {
                self.commit_swaps(false)?;
                let started = self.tier_step_logged(true)?;
                Ok(started || !self.tier_moves.is_empty())
            })();
            self.flush_adapt_flags();
            if let Err(ref e) = res {
                if self.is_handoff_poisoned() || !crate::gpu::no_memory(e) {
                    self.poison_handoff();
                }
            }
            res
        })
    }

    /// After a sampled token's sync: its timed layer's expert-kernel time per store and the main GPU's waits, for
    /// tiering's measurements. A failed query only loses the sample: measurement never fails a token.
    fn tier_collect(&mut self) -> Result<()> {
        if self.is_handoff_poisoned() {
            self.tier_sample = None;
            return Ok(());
        }
        if self.tier_sample.take().is_none() {
            return Ok(());
        }
        let _ = self.tier_collect_inner();
        self.g.bind();
        Ok(())
    }

    fn tier_collect_inner(&mut self) -> Result<()> {
        let Some(t) = self.tier else { return Ok(()) };
        if let Some([a, b]) = self.tev0 {
            if self.g.done(b)? {
                t.note_gpu_ms(0, self.g.elapsed_ms(a, b)? as f64);
            }
        }
        if let Some(w) = self.twait.clone() {
            if self.g.done(*w.last().unwrap())? {
                let aux: Vec<f64> = (2..w.len()).map(|k| self.g.elapsed_ms(w[k - 1], w[k]).map(|x| x as f64)).collect::<Result<_>>()?;
                t.note_waits(self.g.elapsed_ms(w[0], w[1])? as f64, &aux);
            }
        }
        for (i, x) in self.aux.iter().enumerate() {
            if let Some([a, b]) = x.tev {
                x.g.bind();
                if x.g.done(b)? {
                    t.note_gpu_ms(i + 1, x.g.elapsed_ms(a, b)? as f64);
                }
            }
        }
        self.g.bind();
        Ok(())
    }

    /// DSX_PROF=1: synchronize GPU0 and add the time since `t0` under `name` (prefill profiling)
    pub(crate) fn prof_mark(&mut self, name: &'static str, t0: std::time::Instant) -> Result<()> {
        if self.prof.is_some() && !self.prof_host {
            self.g.sync()?;
            *self.prof.as_mut().unwrap().entry(name).or_default() += t0.elapsed().as_secs_f64();
        }
        Ok(())
    }

    /// DSX_PROF=host: add host time since `t0` under `name`
    fn hmark(&mut self, t0: std::time::Instant, name: &'static str) {
        if self.prof_host {
            *self.prof.as_mut().unwrap().entry(name).or_default() += t0.elapsed().as_secs_f64();
        }
    }

    /// GPU0's stream waits for a handoff flag: a spinning kernel (DSX_SPIN_WAIT) or cuStreamWaitValue32
    fn flag_wait(&self, addr: u64, seq: u32) -> Result<()> {
        if self.spin_wait {
            // the CPU flag's spin records GPU-side handoff time per layer
            let d0 = self.xch_dev;
            let diag = if addr == d0 + crate::handoff::CPU as u64 { d0 + (crate::handoff::DIAG + 16 * ((seq - 1) as usize % self.n_visits())) as u64 } else { 0 };
            self.g.launch(self.k["spin_wait"], (1, 1, 1), 1, 0, &[Arg::P(addr), Arg::I(seq as i32), Arg::P(diag)])
        } else {
            self.g.wait_value(addr, seq)
        }
    }

    fn note_ev_record_err(&self, stage: &str, err: anyhow::Error) {
        if !self.evprof_failed.replace(true) {
            eprintln!("warning: DSX_EVPROF record error at {stage}: {err:#}; disabling profiler after step");
        }
    }

    /// Cleanly disable optional `DSX_EVPROF` profiling after a profiler-only failure, destroying all
    /// owned CUDA events without aborting or poisoning the active decode step.
    fn disable_evprof(&mut self, stage: &str, err: &anyhow::Error) {
        eprintln!("warning: DSX_EVPROF disabled after {stage} error: {err:#}");
        self.ev0.clear();
        self.ev_chat.clear();
        for a in &mut self.aux {
            a.ev.clear();
            a.send_ev.clear();
        }
        self.chat_ev_active = false;
        self.evprof_failed.set(false);
        self.evprof = None;
        self.evprof_batch = None;
        self.evprof_spec = None;
        self.g.bind();
    }

    /// DSX_EVPROF: record stage `k` of layer `li` on GPU0's stream (non-fatal: profiler errors never fail decode)
    pub(super) fn ev(&self, li: usize, k: usize) {
        if self.ev0.is_empty() || self.evprof_failed.get() {
            return;
        }
        if let Err(err) = self.g.record(self.ev0[li * EV_N + k].raw(), false) {
            self.note_ev_record_err("main event", err);
        }
    }

    /// DSX_EVPROF: record per-seat stage `k` inside `chat_attention` for layer `li`, chat row `seat` (non-fatal)
    pub(super) fn ev_chat(&self, li: usize, seat: usize, k: usize) {
        if self.ev_chat.is_empty() || self.evprof_failed.get() {
            return;
        }
        if seat >= prefill::MAX_CHAT_BATCH || k >= EV_CHAT_N {
            self.note_ev_record_err(
                "chat event",
                anyhow::anyhow!("chat event out of bounds: li={li} seat={seat} k={k}"),
            );
            return;
        }
        let idx = ev_chat_index(li, seat, k);
        if idx >= self.ev_chat.len() {
            self.note_ev_record_err(
                "chat event",
                anyhow::anyhow!("chat event index {idx} >= {}", self.ev_chat.len()),
            );
            return;
        }
        if let Err(err) = self.g.record(self.ev_chat[idx].raw(), false) {
            self.note_ev_record_err("chat event", err);
        }
    }

    /// DSX_EVPROF: non-fatal wrapper around `ev_collect_chats` so profiler errors after logits download
    /// never abort decode, never poison handoff, and disable optional profiling cleanly.
    pub(super) fn ev_collect_chats_nonfatal(&mut self, batch: usize) {
        if self.evprof.is_none() {
            return;
        }
        if self.evprof_failed.get() {
            self.disable_evprof("event record", &anyhow::anyhow!("earlier event record failed"));
            return;
        }
        if let Err(err) = self.ev_collect_chats(batch) {
            self.disable_evprof("ev_collect_chats", &err);
        }
    }

    /// DSX_EVPROF: non-fatal wrapper around `ev_collect` for B=1 decode.
    fn ev_collect_nonfatal(&mut self) {
        if self.evprof.is_none() {
            return;
        }
        if self.evprof_failed.get() {
            self.disable_evprof("event record", &anyhow::anyhow!("earlier event record failed"));
            return;
        }
        if let Err(err) = self.ev_collect() {
            self.disable_evprof("ev_collect", &err);
        }
    }

    fn projection_times(&self) -> Result<std::collections::BTreeMap<&'static str, f64>> {
        let mut acc = std::collections::BTreeMap::new();
        let span = |li: usize, a, b| {
            let at = |k: usize| self.ev0[li * EV_N + k].raw();
            self.g.elapsed_ms(at(a), at(b)).map(f64::from)
        };
        acc.insert("8 lm_head", span(self.m.cfg.n_layers, 0, 1)?);
        for &li in &self.m.cfg.engram_layers {
            for (a, b, name) in [
                (0, EV_ENG_COPY, "   engram exposed wait"),
                (EV_ENG_COPY, EV_ENG_DOT, "   engram upload"),
                (EV_ENG_DOT, EV_ENG_GATE, "   engram projection"),
                (EV_ENG_GATE, 8, "   engram gate + tail"),
            ] {
                *acc.entry(name).or_default() += span(li, a, b)?;
            }
        }
        Ok(acc)
    }

    /// DSX_EVPROF: add this `step_batch_chats` (`B=2..=8`) step's per-stage GPU times into `evprof_batch[batch]`
    fn ev_collect_chats(&mut self, batch: usize) -> Result<()> {
        if self.ev0.is_empty() || batch == 0 || batch > prefill::MAX_CHAT_BATCH {
            return Ok(());
        }
        const N0: [&str; 7] = ["0 layer start -> moe (attn, engram, hc)", "1 router", "2 publish + GPU0 experts", "3 shared expert", "4 wait CPU experts", "5 wait aux GPUs", "6 combine"];
        const LW: [&str; 40] = ["w00", "w01", "w02", "w03", "w04", "w05", "w06", "w07", "w08", "w09", "w10", "w11", "w12", "w13", "w14", "w15", "w16", "w17", "w18", "w19", "w20", "w21", "w22", "w23", "w24", "w25", "w26", "w27", "w28", "w29", "w30", "w31", "w32", "w33", "w34", "w35", "w36", "w37", "w38", "w39"];
        let stage0_spans = if self.tp.is_some() { tp2::chat_spans(batch) } else { chat_stage0_spans(batch) };
        let mut acc = self.projection_times()?;
        for li in 0..self.m.cfg.n_layers {
            let base = li * EV_N;
            let resolve = |pt: ChatEvPoint| match pt {
                ChatEvPoint::Main(k) => self.ev0[base + k].raw(),
                ChatEvPoint::Chat(seat, k) => self.ev_chat[ev_chat_index(li, seat, k)].raw(),
            };
            for &(from, to, name) in &stage0_spans {
                let v = self.g.elapsed_ms(resolve(from), resolve(to))? as f64;
                *acc.entry(name).or_insert(0f64) += v;
                let enc_dec = match (name, li < 20) {
                    ("0e compress+indexer", true) => Some("   enc compress+indexer"),
                    ("0e compress+indexer", false) => Some("   dec compress+indexer"),
                    ("0f sparse_attn", true) => Some("   enc sparse_attn"),
                    ("0f sparse_attn", false) => Some("   dec sparse_attn"),
                    ("0g o proj", true) => Some("   enc o proj"),
                    ("0g o proj", false) => Some("   dec o proj"),
                    _ => None,
                };
                if let Some(tag) = enc_dec {
                    *acc.entry(tag).or_insert(0f64) += v;
                }
            }
            for k in 0..7 {
                *acc.entry(N0[k]).or_insert(0f64) += self.g.elapsed_ms(self.ev0[base + k].raw(), self.ev0[base + k + 1].raw())? as f64;
            }
            if li < 40 {
                *acc.entry(LW[li]).or_insert(0f64) += self.g.elapsed_ms(self.ev0[base + 4].raw(), self.ev0[base + 5].raw())? as f64;
            }
            if li + 1 < self.m.cfg.n_layers {
                *acc.entry("7 combine -> next layer").or_insert(0f64) += self.g.elapsed_ms(self.ev0[base + 7].raw(), self.ev0[(li + 1) * EV_N].raw())? as f64;
            }
        }
        for a in &self.aux {
            // A peer reply is visible before its trailing ev(3) is recorded.
            if let Some(last) = a.ev.last() {
                a.g.event_sync(last.raw())?;
            }
            const N1: [&str; 3] = ["aux: htod", "aux: experts", "aux: dtoh"];
            for li in 0..self.m.cfg.n_layers {
                for k in 0..3 {
                    // Input includes pack/push and local plan, never time spent waiting for the route.
                    if k == 0 && !a.send_ev.is_empty() {
                        let [start, end] = &a.send_ev[li];
                        *acc.entry(N1[k]).or_insert(0f64) += self.g.elapsed_ms(start.raw(), end.raw())? as f64;
                    }
                    *acc.entry(N1[k]).or_insert(0f64) += a.g.elapsed_ms(a.ev[li * 4 + k].raw(), a.ev[li * 4 + k + 1].raw())? as f64;
                }
                if li + 1 < self.m.cfg.n_layers {
                    *acc.entry("aux: dtoh -> next route").or_insert(0f64) += a.g.elapsed_ms(a.ev[li * 4 + 3].raw(), a.ev[(li + 1) * 4].raw())? as f64;
                }
            }
        }
        self.g.bind();
        let sums = if self.spec_ev { self.evprof_spec.get_or_insert_with(Default::default) } else { self.evprof_batch.as_mut().unwrap() };
        let p = sums.entry(batch).or_default();
        for (k, v) in acc {
            *p.entry(k).or_default() += v;
        }
        *p.entry("steps").or_default() += 1.0;
        Ok(())
    }

    /// DSX_EVPROF: add this step's per-stage GPU times (events are complete once the logits are downloaded)
    fn ev_collect(&mut self) -> Result<()> {
        if self.ev0.is_empty() {
            return Ok(());
        }
        const N0: [&str; 7] = ["0 layer start -> moe (attn, engram, hc)", "1 router", "2 publish + GPU0 experts", "3 shared expert", "4 wait CPU experts", "5 wait aux GPUs", "6 combine"];
        // (from, to, name) inside stage 0; attention parts split encoder (0-19) / decoder
        const SUB: [(usize, usize, &str); 8] = [(0, 8, "0a engram"), (8, 9, "0b hc+norm"), (9, 11, "0c q"), (11, 12, "0d kv"), (12, 13, "0e compress+indexer"), (13, 14, "0f sparse_attn"), (14, 10, "0g o proj"), (10, 1, "0h hc post/pre+norm")];
        let mut acc = self.projection_times()?;
        for li in 0..self.m.cfg.n_layers {
            let mut spans = SUB;
            if self.tp.is_some() {
                spans[4].1 = 15;
                *acc.entry("0c q").or_insert(0f64) += self.g.elapsed_ms(self.ev0[li * EV_N + 15].raw(), self.ev0[li * EV_N + 13].raw())? as f64;
            }
            for &(a, b, name) in &spans {
                let v = self.g.elapsed_ms(self.ev0[li * EV_N + a].raw(), self.ev0[li * EV_N + b].raw())? as f64;
                *acc.entry(name).or_insert(0f64) += v;
                if (12..=14).contains(&a) {
                    let tag: &'static str = match (a, li < 20) { (12, true) => "   enc compress+indexer", (12, false) => "   dec compress+indexer", (13, true) => "   enc sparse_attn", (13, false) => "   dec sparse_attn", (_, true) => "   enc o proj", (_, false) => "   dec o proj" };
                    *acc.entry(tag).or_insert(0f64) += v;
                }
            }
            for k in 0..7 {
                *acc.entry(N0[k]).or_insert(0f64) += self.g.elapsed_ms(self.ev0[li * EV_N + k].raw(), self.ev0[li * EV_N + k + 1].raw())? as f64;
            }
            const LW: [&str; 40] = ["w00", "w01", "w02", "w03", "w04", "w05", "w06", "w07", "w08", "w09", "w10", "w11", "w12", "w13", "w14", "w15", "w16", "w17", "w18", "w19", "w20", "w21", "w22", "w23", "w24", "w25", "w26", "w27", "w28", "w29", "w30", "w31", "w32", "w33", "w34", "w35", "w36", "w37", "w38", "w39"];
            if li < 40 {
                *acc.entry(LW[li]).or_insert(0f64) += self.g.elapsed_ms(self.ev0[li * EV_N + 4].raw(), self.ev0[li * EV_N + 5].raw())? as f64;
            }
            if li + 1 < self.m.cfg.n_layers {
                *acc.entry("7 combine -> next layer").or_insert(0f64) += self.g.elapsed_ms(self.ev0[li * EV_N + 7].raw(), self.ev0[(li + 1) * EV_N].raw())? as f64;
            }
        }
        // aux GPUs: summed over all of them
        for a in &self.aux {
            // A peer reply is visible before its trailing ev(3) is recorded.
            if let Some(last) = a.ev.last() {
                a.g.event_sync(last.raw())?;
            }
            const N1: [&str; 3] = ["aux: htod", "aux: experts", "aux: dtoh"];
            for li in 0..self.m.cfg.n_layers {
                for k in 0..3 {
                    // Input includes pack/push and local plan, never time spent waiting for the route.
                    if k == 0 && !a.send_ev.is_empty() {
                        let [start, end] = &a.send_ev[li];
                        *acc.entry(N1[k]).or_insert(0f64) += self.g.elapsed_ms(start.raw(), end.raw())? as f64;
                    }
                    *acc.entry(N1[k]).or_insert(0f64) += a.g.elapsed_ms(a.ev[li * 4 + k].raw(), a.ev[li * 4 + k + 1].raw())? as f64;
                }
                if li + 1 < self.m.cfg.n_layers {
                    *acc.entry("aux: dtoh -> next route").or_insert(0f64) += a.g.elapsed_ms(a.ev[li * 4 + 3].raw(), a.ev[(li + 1) * 4].raw())? as f64;
                }
            }
        }
        self.g.bind();
        let p = self.evprof.as_mut().unwrap();
        for (k, v) in acc {
            *p.entry(k).or_default() += v;
        }
        *p.entry("steps").or_default() += 1.0;
        Ok(())
    }

    fn moe_fast(&mut self, li: usize, published_any: &mut bool) -> Result<()> {
        let (x, a) = (self.x.ptr, self.a.ptr);
        self.moe_fast_t(li, x, a, 1, None, Some(published_any))
    }

    /// y[t][w.rows] = W x[t] for t <= 8 rows of x (row stride w.cols)
    fn gemv_t(&self, w: &DMat, x: u64, y: u64, t: usize) -> Result<()> {
        self.gemv_rows_t(w, 0, w.rows, x, y, t)
    }

    /// seconds the CPU expert worker has spent computing (0 without a worker)
    pub fn cpu_busy_s(&self) -> f64 {
        self.worker.as_ref().map_or(0.0, |w| w.busy_ns.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9)
    }

    /// per layer (GPU publish -> CPU sees picks, CPU flag store -> GPU sees it) in microseconds, averaged; the two
    /// clocks (GPU globaltimer, CPU wall clock) may be offset, which shifts the legs in opposite directions
    pub fn handoff_legs_us(&self) -> Vec<(f64, f64)> {
        let (Some(w), Some(x)) = (self.worker.as_ref(), self.xch) else { return vec![] };
        (0..self.m.cfg.n_layers)
            .map(|l| {
                let a = &w.leg1_ns[l];
                let (s1, n1) = (a[0].load(std::sync::atomic::Ordering::Relaxed) as i64, a[1].load(std::sync::atomic::Ordering::Relaxed).max(1) as f64);
                let d = unsafe { std::slice::from_raw_parts(x.at::<u64>(crate::handoff::DIAG + 16 * l), 2) };
                (s1 as f64 / n1 / 1e3, d[0] as i64 as f64 / (d[1].max(1) as f64) / 1e3)
            })
            .collect()
    }

    /// DSX_MEMLEDGER: writes the memory ledger at `point`, with the model file's bytes labeled by model part and each
    /// routed expert's bytes by where it is placed (a GPU store wins over its arena copy)
    pub fn memledger_dump(&self, point: &str) {
        if !crate::memledger::on() {
            return;
        }
        use crate::memledger::FileRange;
        let mut maps = vec![];
        let mut ranges = vec![];
        if let dsx_core::model::Source::Gguf(g) = &self.m.src {
            for (p, map) in g.paths.iter().zip(&g.maps) {
                maps.push((p.display().to_string(), map.as_ptr() as usize, map.len()));
            }
            for t in g.tensors.values() {
                let b = g.bytes(t);
                let part = if t.name.contains("_exps") {
                    "experts: read from the file when picked"
                } else if t.name.contains("per_layer_token_embd") {
                    "Engram lookup table"
                } else if t.name == "token_embd.weight" {
                    "token embedding"
                } else if t.name.starts_with("output.") {
                    "output head"
                } else {
                    "dense layer weights"
                };
                ranges.push(FileRange { ptr: b.as_ptr() as usize, len: b.len(), part });
            }
        }
        let c = &self.m.cfg;
        let tiers: [(&'static str, Box<dyn Fn(usize, usize) -> bool + '_>); 3] = [
            ("experts: copied to the RAM arena", Box::new(|l, e| self.arena.is_some_and(|a| a.get(l, e).is_some()))),
            ("experts: on the main GPU", Box::new(|l, e| self.exp0.as_ref().is_some_and(|x| x.has(l, e)))),
            ("experts: on the second GPU", Box::new(|l, e| self.aux.iter().any(|a| a.exp.has(l, e)))),
        ];
        for (part, has) in &tiers {
            for l in 0..c.n_layers {
                for (e, x) in self.m.layers[l].experts.iter().enumerate() {
                    if has(l, e) {
                        for b in [x.gate.bytes(), x.up.bytes(), x.down.bytes()] {
                            ranges.push(FileRange { ptr: b.as_ptr() as usize, len: b.len(), part });
                        }
                    }
                }
            }
        }
        let mut gpus = vec![];
        for g in std::iter::once(&self.g).chain(self.aux.iter().map(|a| &a.g)) {
            if let Ok((free, total)) = g.mem_info() {
                gpus.push(crate::memledger::GpuMem { ordinal: g.ordinal, bus: g.pci_bus_id(), free, total });
            }
        }
        self.g.bind();
        // the arena's split: experts only the CPU computes, and RAM copies of experts a GPU store holds (for swapping)
        let mut arena = serde_json::Value::Null;
        if let Some(a) = self.arena {
            let (mut cpu, mut copies) = ([0usize; 2], [0usize; 2]);
            for ((l, e), b) in a.sizes() {
                let on_gpu = self.exp0.as_ref().is_some_and(|x| x.has(l, e)) || self.aux.iter().any(|x| x.exp.has(l, e));
                let s = if on_gpu { &mut copies } else { &mut cpu };
                s[0] += 1;
                s[1] += b;
            }
            arena = serde_json::json!({"buffer_bytes": a.buf.bytes, "cpu_experts": cpu[0], "cpu_expert_bytes": cpu[1],
                                       "gpu_copies": copies[0], "gpu_copy_bytes": copies[1]});
        }
        let settings: Vec<String> = std::env::vars().filter(|(k, _)| k.starts_with("DSX_") && k != "DSX_MEMLEDGER").map(|(k, v)| format!("{k}={v}")).collect();
        let extra = serde_json::json!({"arena": arena, "max_ctx": self.max_ctx, "args": std::env::args().skip(1).collect::<Vec<_>>(), "env": settings});
        crate::memledger::dump(point, &maps, &ranges, &gpus, extra);
    }

    /// routed picks so far and how many the CPU computed
    pub fn cpu_picks(&self) -> (u64, u64) {
        self.worker.as_ref().map_or((0, 0), |w| (w.picks[0].load(std::sync::atomic::Ordering::Relaxed), w.picks[1].load(std::sync::atomic::Ordering::Relaxed)))
    }

    /// CPU worker [idle, prep, forward] seconds
    pub fn cpu_split_s(&self) -> [f64; 3] {
        self.worker.as_ref().map_or([0.0; 3], |w| std::array::from_fn(|i| w.split_ns[i].load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9))
    }

    fn bonus_ptr(&self, li: usize) -> u64 {
        self.bonus.as_ref().map_or(0, |b| b.ptr + (li * self.m.cfg.n_experts * 4) as u64)
    }

    fn gemv(&self, w: &DMat, x: u64, y: u64) -> Result<()> {
        self.gemv_rows(w, 0, w.rows, x, y)
    }

    /// rows [r0, r0 + n) of w
    fn gemv_rows(&self, w: &DMat, r0: usize, n: usize, x: u64, y: u64) -> Result<()> {
        self.gemv_rows_t(w, r0, n, x, y, 1)
    }

    fn gemv_rows_t(&self, w: &DMat, r0: usize, n: usize, x: u64, y: u64, t: usize) -> Result<()> {
        if w.q6.is_some() {
            return self.gemv_rows_q6(w, r0, n, x, y, t);
        }
        self.gemv_rows_ld(w, r0, n, x, w.cols, y, n, t)
    }

    /// Q6: 8 lanes per row (gemv_q6s8, 64 rows per block) for many rows of short k: more chunks per lane, and
    /// k / 32 need not split over 32 lanes (3090: q_b 32768 x 1280 85 -> 71 us, o_a 8 x 1024 x 4096 58 -> 48 us; o_b,
    /// the head and small matrices stay on 32 lanes)
    fn q6_s8(n: usize, k: usize) -> bool {
        n >= 4096 && k <= 4096 && (k / 32) % 8 == 0
    }

    /// rows from which Q5_K planes use the 4-row kernel (gemv_q5p4); Q6: from 512 rows (gemv_q6g4)
    const PLANES_R4_MIN: usize = 2048;

    fn multi_q6(&self, w: &DMat, t: usize) -> bool {
        (2..=8).contains(&t) && self.q6_multi && w.q6.is_some() && w.ty != GType::Q5K
    }

    fn launch_q6_multi(&self, w: &DMat, r0: usize, rows: usize, x: u64, y: u64, t: usize, groups: usize) -> Result<()> {
        let ([lo, hi, sc, d], _, _) = w.planes(r0);
        // FP32 split-K multi-row Q6_K (`gemv_q6_sk_m*`, e.g. kv 512x5120): max_abs <= 4e-6 vs `gemv_q6m*`,
        // dKL = +0.000000 on W32 Lucebox.
        if self.sk1 && rows <= 1024 && w.cols % 256 == 0 {
            let name = match t { 2 => "gemv_q6_sk_m2", 3..=4 => "gemv_q6_sk_m4", _ => "gemv_q6_sk_m8" };
            return self.g.launch(self.k[name], (rows as u32, 1, 1), 128, 0, &[
                Arg::P(lo), Arg::P(x), Arg::P(y), Arg::I(rows as i32), Arg::I(w.cols as i32), Arg::I(t as i32),
                Arg::I((groups * w.cols) as i32), Arg::I(rows as i32), Arg::P(hi), Arg::P(sc), Arg::P(d),
                Arg::I((rows / groups) as i32), Arg::I(w.cols as i32),
            ]);
        }
        let name = match t { 2 => "gemv_q6m2", 3..=4 => "gemv_q6m4", _ => "gemv_q6m8" };
        self.g.launch(self.k[name], ((rows as u32).div_ceil(4), 1, 1), 128, 0, &[
            Arg::P(lo), Arg::P(x), Arg::P(y), Arg::I(rows as i32), Arg::I(w.cols as i32), Arg::I(t as i32),
            Arg::I((groups * w.cols) as i32), Arg::I(rows as i32), Arg::P(hi), Arg::P(sc), Arg::P(d),
            Arg::I((rows / groups) as i32), Arg::I(w.cols as i32),
        ])
    }

    fn gemv_rows_q6(&self, w: &DMat, r0: usize, n: usize, x: u64, y: u64, t: usize) -> Result<()> {
        if t > 1 && self.multi_q6(w, t) {
            return self.launch_q6_multi(w, r0, n, x, y, t, 1);
        }
        let ([lo, hi, sc, d], kn, _) = w.planes(r0);
        let k = w.cols;
        // Paired-row parallel preload (v2.1 + W2-4B): w16x2 is opt-in via DSX_Q6_W16=1 (default 0 keeps
        // exact W32/W8 reduction order: w8x2 on sh_down and w32x2 on q_b, o_a, kv, q_a, o_b, lm_head).
        let (kn, rpb) = if kn == "gemv_q6p" && t == 1 && self.q6_fast {
            if self.q6_w16 && n >= 4096 && k <= 2304 {
                (if self.q6_exact { "gemv_q6_w16x2_exact" } else { "gemv_q6_w16x2" }, 16)
            } else if n >= 4096 && k == 2304 {
                (if self.q6_exact { "gemv_q6_w8x2_exact" } else { "gemv_q6_w8x2" }, 32)
            } else {
                (if self.q6_exact { "gemv_q6_w32x2_exact" } else { "gemv_q6_w32x2" }, 8)
            }
        } else {
            // 4 rows per warp once there are enough rows to fill the GPU (fewer blocks hurt small matrices)
            let r4 = if kn == "gemv_q6p" { n >= 512 } else { n >= Self::PLANES_R4_MIN };
            if kn == "gemv_q6p" && Self::q6_s8(n, k) {
                ("gemv_q6s8", 64)
            } else if r4 {
                (if kn == "gemv_q6p" { "gemv_q6g4" } else { "gemv_q5p4" }, 16)
            } else {
                (kn, 4)
            }
        };
        self.g.launch(
            self.k[kn],
            ((n as u32).div_ceil(rpb), 1, 1),
            128,
            0,
            // gemv_q6g's trailing (rows per group, x group stride): one group (the others ignore extra arguments)
            &[Arg::P(lo), Arg::P(x), Arg::P(y), Arg::I(n as i32), Arg::I(k as i32), Arg::I(t as i32), Arg::I(k as i32), Arg::I(n as i32), Arg::P(hi), Arg::P(sc), Arg::P(d), Arg::I(n as i32), Arg::I(0)],
        )
    }

    /// y[t][ldy] (rows r0..r0+n of W) = W x[t][ldx], t <= 8
    #[allow(clippy::too_many_arguments)]
    fn gemv_rows_ld(&self, w: &DMat, r0: usize, n: usize, x: u64, ldx: usize, y: u64, ldy: usize, t: usize) -> Result<()> {
        let kname = match w.ty {
            GType::Q8_0 if w.q8r => "gemv_q8r",
            GType::Q8_0 => "gemv_q8_0",
            GType::F16 => "gemv_f16",
            GType::BF16 => "gemv_bf16",
            GType::F32 => "gemv_f32",
            // converted from an F16 copy (DSX_ENGRAM_FP8; checkpoint FP8 weights quantize activations): gemv_f16's exact
            // arithmetic, bit-identical to the F16 path
            GType::Fp8B32 if !w.act_fp8 => "gemv_fp8b32_o",
            GType::Fp8B32 => "gemv_fp8b32",
            GType::Fp4 => "gemv_fp4",
            GType::Q2_0 => "gemv_q2_0",
            GType::Ptq1_0 => "gemv_ptq1_0",
            GType::Q3K => "gemv_q3_k",
            t => bail!("no GPU gemv for {t:?}"),
        };
        let (wp, sp, _) = w.ptrs(r0);
        let x = if w.act_fp8 {
            anyhow::ensure!(ldx == w.cols, "strided GEMV input with FP8 activations");
            self.g.launch(self.k["fake_fp8_copy"], ((((t * w.cols) / 32) as u32).div_ceil(8), 1, 1), 256, 0, &[Arg::P(x), Arg::P(self.actq.ptr), Arg::I((t * w.cols) as i32)])?;
            self.actq.ptr
        } else {
            x
        };
        let cols = w.cols as i32;
        // few rows: one block per row with the warps splitting k (measured faster below ~2K rows)
        let sk = n < 2048 && matches!(kname, "gemv_q8r" | "gemv_f16" | "gemv_bf16" | "gemv_f32");
        let kname = if sk { match kname { "gemv_q8r" => "gemv_q8r_sk", "gemv_f16" => "gemv_f16_sk", "gemv_bf16" => "gemv_bf16_sk", _ => "gemv_f32_sk" } } else { kname };
        // several tokens (verify passes, DSpark drafts): 4 rows per warp share each x load; at 1 row per warp the x reads
        // are T times the weight bytes (the 129K-row head: 3.4 ms for 5 rows). With DSpark only (`q8r4`): it changes the
        // summation order, so prefill chunks without --dspark keep main's numerics
        let kname = if kname == "gemv_q8r" && t > 1 && n % 16 == 0 && self.q8r4 { "gemv_q8r4" } else { kname };
        // one token: gemv_q8r without the MAXT accumulators (bit-identical, more warps per SM)
        let kname = if kname == "gemv_q8r" && t == 1 && self.q8r1 { "gemv_q8r1" } else { kname };
        // one token or small batch (2..=4), few rows: specialized split-k kernels with fewer accumulators (bit-identical)
        let kname = match kname {
            "gemv_bf16_sk" if t == 1 && self.sk1 => "gemv_bf16_sk1",
            "gemv_f16_sk" if t == 1 && self.sk1 => "gemv_f16_sk1",
            "gemv_q8r_sk" if t == 1 && self.sk1 => "gemv_q8r_sk1",
            "gemv_bf16_sk" if (2..=4).contains(&t) && self.sk1 => "gemv_bf16_sk4",
            "gemv_f16_sk" if (2..=4).contains(&t) && self.sk1 => "gemv_f16_sk4",
            "gemv_f32_sk" if (2..=4).contains(&t) && self.sk1 => "gemv_f32_sk4",
            "gemv_q8r_sk" if (2..=4).contains(&t) && self.sk1 => "gemv_q8r_sk4",
            k => k,
        };
        let per_block = if sk { 1 } else if matches!(kname, "gemv_q8r4" | "gemv_fp8b32" | "gemv_fp4") { 16 } else { 4 };
        self.g.launch(
            self.k[kname],
            ((n as u32).div_ceil(per_block), 1, 1),
            128,
            0,
            &[Arg::P(wp), Arg::P(x), Arg::P(y), Arg::I(n as i32), Arg::I(cols), Arg::I(t as i32), Arg::I(ldx as i32), Arg::I(ldy as i32), Arg::P(sp)],
        )
    }

    fn rmsnorm(&self, x: u64, w: &Buf, out: u64, n: usize, round: bool) -> Result<()> {
        let eps = self.m.cfg.eps;
        self.g.launch(
            self.k["rmsnorm"],
            (1, 1, 1),
            1024,
            0,
            &[Arg::P(x), Arg::P(w.ptr), Arg::P(out), Arg::I(n as i32), Arg::I(n as i32), Arg::I(n as i32), Arg::F(eps), Arg::I(round as i32)],
        )
    }

    /// One token: hc_pre with `mixes` (pre weights) into x, then rmsnorm(x, w), in one launch
    fn hc_pre_norm(&self, mixes: &Buf, w: &Buf, round: bool) -> Result<()> {
        let d = self.m.cfg.dim;
        self.g.launch(
            self.k["hc_pre_norm"],
            ((d as u32).div_ceil(1024), 1, 1),
            1024,
            0,
            &[Arg::P(self.h.ptr), Arg::P(mixes.ptr), Arg::P(self.x.ptr), Arg::P(w.ptr), Arg::I(d as i32), Arg::F(self.m.cfg.eps), Arg::I(round as i32)],
        )
    }

    fn rope(&self, x: u64, heads: usize, hd: usize, compressed: bool, pos: usize, inverse: bool) -> Result<()> {
        let c = &self.m.cfg;
        let f = if compressed { &self.freqs.1 } else { &self.freqs.0 };
        self.g.launch(
            self.k["rope"],
            (1, ((heads * c.rope_dim / 2) as u32).div_ceil(256), 1),
            256,
            0,
            &[Arg::P(x), Arg::P(f.ptr), Arg::I(heads as i32), Arg::I(hd as i32), Arg::I(c.rope_dim as i32), Arg::I((heads * hd) as i32), Arg::I(pos as i32), Arg::I(inverse as i32)],
        )
    }

    fn fake_fp8(&self, x: u64, n: usize) -> Result<()> {
        self.g.launch(self.k["fake_fp8"], ((n as u32 / 32).div_ceil(8), 1, 1), 256, 0, &[Arg::P(x), Arg::I(n as i32)])
    }

    // Shared by single/batched decode, causal verification and prompt chunks.
    // Index queries still use fake_fp4 in place and never enter the cache.
    fn append_cache(&self, li: usize, src: u64, count: usize, index: bool) -> Result<()> {
        let l = &self.layers[li];
        let (cache, start, width, group, what) = if index {
            (&l.idx_cache, l.n_idx, self.m.cfg.idx_dim, 32, "index rows written")
        } else {
            (&l.comp_cache, l.n_comp, self.m.cfg.head_dim, 16, "compressed rows written")
        };
        let cache = cache.as_ref().unwrap();
        let layout = crate::fp4_cache::layout();
        let stride = layout.stride(width, group);
        self.check_writable(what, li, cache, start + count, stride)?;
        let dst = cache.ptr + (start * stride) as u64;
        let n = count * width;
        if !layout.packed() {
            self.fake_fp4(src, n, group, !index)?;
            return self.store_bf16(src, dst, n);
        }
        self.g.launch(self.k["pack_fp4_cache"], ((n as u32).div_ceil(256), 1, 1), 256, 0,
            &[Arg::P(src), Arg::P(dst), Arg::I(n as i32), Arg::I(width as i32), Arg::I(group as i32)])
    }

    fn fake_fp4(&self, x: u64, n: usize, block: usize, e4m3s: bool) -> Result<()> {
        self.g.launch(
            self.k["fake_fp4"],
            ((n as u32 / 32).div_ceil(8), 1, 1),
            256,
            0,
            &[Arg::P(x), Arg::I(n as i32), Arg::I(block as i32), Arg::I(e4m3s as i32)],
        )
    }

    fn store_bf16(&self, x: u64, dst: u64, n: usize) -> Result<()> {
        self.g.launch(self.k["store_bf16"], ((n as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(x), Arg::P(dst), Arg::I(n as i32)])
    }

    /// Gather this token's Engram rows for every engram layer into `out` ([layer][rows][dim] f32), all rows in
    /// parallel (each is a random 264-byte read from the mmapped table). Runs on a helper thread while layer 0 runs.
    fn prefetch_into(m: &Model, hist: &[i64], out: &mut [f32]) -> Result<()> {
        let c = &m.cfg;
        let Some(tabs) = m.engram.as_ref() else { return Ok(()) };
        let hd = c.engram_dim;
        let per = (c.engram_ngram - 1) * c.engram_heads;
        for eidx in 0..c.engram_layers.len() {
            let tab = tabs.layer(eidx, hd)?;
            let tab = &tab;
            let ids = m.engram_hashes_for(hist, eidx);
            let off = eidx * per * hd;
            // 8 plain threads (not rayon: its pool shares cores with the spinning CPU-expert workers); uncached rows
            // are NVMe reads, so the parallelism is what hides them behind layer 0
            let rows: Vec<(usize, &mut [f32])> = ids.iter().map(|&r| r as usize).zip(out[off..off + per * hd].chunks_mut(hd)).collect();
            let mut groups: Vec<Vec<(usize, &mut [f32])>> = (0..8).map(|_| vec![]).collect();
            for (i, r) in rows.into_iter().enumerate() {
                groups[i % 8].push(r);
            }
            std::thread::scope(|sc| {
                for grp in groups {
                    sc.spawn(move || {
                        crate::cpu::pool::pin_to_set(&crate::cpu::pool::topology().aux);
                        for (row, o) in grp {
                            tab.row(row, o);
                        }
                    });
                }
            });
        }
        Ok(())
    }

    // Preserve explicit q8r4 (different sum order), activation quantization
    // and alternate checkpoint layouts. Only Engram callers enter this path.
    fn engram_dot(&self, w: &DMat, x: u64, y: u64, t: usize) -> Result<()> {
        if self.engram_fast && w.q8r && !w.act_fp8 && (w.rows, w.cols) == (25600, 6144)
            && (1..=8).contains(&t) && (t == 1 || !self.q8r4)
        {
            let (q, d, _) = w.ptrs(0);
            return self.g.launch(self.k[ENG_Q8[t - 1]], (6400, 1, 1), 128, 0,
                &[Arg::P(q), Arg::P(x), Arg::P(y), Arg::P(d), Arg::I(t as i32)]);
        }
        self.gemv_t(w, x, y, t)
    }

    fn output_dot(&self, x: u64, y: u64, t: usize) -> Result<()> {
        let w = &self.head;
        if self.head_tiles && (2..=8).contains(&t) && w.ty == GType::Q6K
            && (w.rows, w.cols) == (129280, 5120) && self.multi_q6(w, t)
        {
            let ([lo, hi, sc, d], _, _) = w.planes(0);
            return self.g.launch(self.k[HEAD_Q6[t - 2]], (32320, 1, 1), 128, 0, &[
                Arg::P(lo), Arg::P(x), Arg::P(y), Arg::I(w.rows as i32), Arg::I(w.cols as i32),
                Arg::I(t as i32), Arg::I(w.cols as i32), Arg::I(w.rows as i32),
                Arg::P(hi), Arg::P(sc), Arg::P(d),
            ]);
        }
        self.gemv_t(w, x, y, t)
    }

    /// Copy `bytes` at `src` inside `eng_host` to `dst` on the main stream. With DSX_ENGRAM_PREFETCH the copy is
    /// marked for `eng_stage_quiesce`; without, it is the plain asynchronous copy it was.
    pub(super) fn eng_stage_upload(&self, dst: u64, src: *const u8, bytes: usize) -> Result<()> {
        match self.eng_stage_ev.as_ref() {
            Some(ev) if self.eng_prefetch_step => self.eng_stage.upload(&mut EngStageOps { g: &self.g, ev: ev.raw() }, dst, src, bytes),
            _ => self.g.htod_ptr(dst, src, bytes),
        }
    }

    /// Run before anything rewrites `eng_host` (a publication, the per-token helper thread): every copy queued out
    /// of it has been carried out when this returns `Ok`. An error means the buffer can never be reused safely, so
    /// the engine stops taking steps.
    fn eng_stage_quiesce(&mut self) -> Result<()> {
        let Some(ev) = self.eng_stage_ev.as_ref() else { return Ok(()) };
        let r = self.eng_stage.quiesce(&mut EngStageOps { g: &self.g, ev: ev.raw() });
        if r.is_err() {
            self.handoff_poisoned = true;
        }
        r
    }

    /// One token's Engram rows to the persistent threads (`eng_gather` is set).
    fn eng_publish_token(&mut self) -> Result<()> {
        let th = std::time::Instant::now();
        self.eng_stage_quiesce()?;
        let eg = self.eng_gather.as_mut().expect("persistent engram gather");
        if let Err(e) = eg.publish(&self.engram_hist) {
            if eg.is_poisoned() {
                self.handoff_poisoned = true;
            }
            return Err(e);
        }
        self.hmark(th, "host: engram publish");
        Ok(())
    }

    /// DSX_ENGRAM_PREFETCH: the Engram rows of a batched chat step or verify pass (`hists[t]`: token `t`'s history,
    /// its own id last) to the persistent threads, before the pass uploads anything: they gather every Engram layer's
    /// rows, the first Engram layer's first, while the layers before it run. `false`: not taken (switched off, no
    /// persistent threads, or more tokens than a publication holds); the pass then gathers on its own threads.
    pub(super) fn eng_publish_batch(&mut self, hists: &[Vec<i64>]) -> Result<bool> {
        let capacity = self.eng_gather.as_ref().map(|eg| eg.capacity_tokens());
        if !crate::engram_gather::batch_on_persistent(self.eng_prefetch_step, self.m.cfg.engram_layers.len(), capacity, hists.len()) {
            return Ok(false);
        }
        self.eng_stage_quiesce()?;
        let eg = self.eng_gather.as_mut().expect("checked above");
        if let Err(e) = eg.publish_batch(hists) {
            if eg.is_poisoned() {
                self.handoff_poisoned = true;
            }
            return Err(e);
        }
        Ok(true)
    }

    fn engram(&mut self, li: usize, eidx: usize) -> Result<()> {
        // rows were staged by prefetch_into (joined before the first engram layer) or EngramGather
        // (waited on for layer `eidx` before calling here); copy ONLY layer `eidx`'s completed
        // range via raw pointer so we never construct a whole-buffer `&mut [f32]` over `eng_host`
        // while persistent workers may still be writing later engram layers.
        let c = &self.m.cfg;
        let n = (c.engram_ngram - 1) * c.engram_heads * c.engram_dim;
        let byte_off = eidx * n * std::mem::size_of::<f32>();
        let bytes = n * std::mem::size_of::<f32>();
        let eng_host = self.eng_host.as_ref().expect("eng_host initialized");
        anyhow::ensure!(byte_off + bytes <= eng_host.bytes, "engram staging buffer too small");
        // a one-token publication keeps the layout it always had: layer `eidx` at `eidx * n`
        debug_assert!(self.eng_gather.as_ref().and_then(|eg| eg.layer_span(eidx)).is_none_or(|span| span == (eidx * n, n)));
        let src = unsafe { eng_host.host_ptr().add(byte_off) as *const u8 };
        self.ev(li, EV_ENG_COPY);
        self.eng_stage_upload(self.tmp2.ptr, src, bytes)?;
        self.ev(li, EV_ENG_DOT);
        let l = &self.layers[li];
        self.engram_dot(l.engram_kv.as_ref().unwrap(), self.tmp2.ptr, self.tmp.ptr, 1)?;
        self.ev(li, EV_ENG_GATE);
        self.g.launch(
            self.k["engram_gate"],
            (c.hc as u32, 1, 1),
            1024,
            0,
            &[Arg::P(self.h.ptr), Arg::P(self.tmp.ptr), Arg::P(l.engram_qk.as_ref().unwrap().ptr), Arg::I(c.dim as i32), Arg::F(c.eps)],
        )
    }

    /// The sublayer's hc mixes into `out` on the par stream, beside the main stream's attention or MoE: they read h as
    /// it is now and are first needed by the hc_post after that work. `hc_join_main` must run before the main stream
    /// next writes h or reads `out`.
    fn hc_mixes(&self, fnw: &(DMat, Buf, Buf), out: &Buf) -> Result<()> {
        let c = &self.m.cfg;
        // dots split 8 ways for more blocks, then the per-token reduction
        let part = self.hc_part.ptr;
        self.g.par_after_main(self.hc_fork)?;
        self.g.launch_par(self.k["hc_part"], (25, 1, 8), 256, 0, &[Arg::P(fnw.0.buf.ptr), Arg::P(self.h.ptr), Arg::P(part), Arg::I((c.hc * c.dim) as i32), Arg::I(8)])?;
        self.g.launch_par(self.k["hc_reduce_finish"], (1, 1, 1), 32, 0, &[Arg::P(part), Arg::P(out.ptr), Arg::I((c.hc * c.dim) as i32), Arg::I(8), Arg::F(c.eps), Arg::P(fnw.1.ptr), Arg::P(fnw.2.ptr), Arg::F(c.hc_eps), Arg::I(c.sinkhorn_iters as i32)])?;
        self.g.record_par(self.hc_join)
    }

    /// the main stream waits for the last `hc_mixes`
    fn hc_join_main(&self) -> Result<()> {
        self.g.wait(self.hc_join, false)
    }

    fn attention(&mut self, li: usize) -> Result<()> {
        // with DSX_PAR_ATTN the main and par streams are exchanged for a part of it: an error there must not leave them so
        let streams = (self.g.stream, self.g.par);
        let r = self.attention_pass(li);
        if r.is_err() {
            (self.g.stream, self.g.par) = streams;
        }
        r
    }

    fn attention_pass(&mut self, li: usize) -> Result<()> {
        let m = self.m;
        let c = &m.cfg;
        let t = self.pos;
        let (hd, nh) = (c.head_dim, c.n_heads);
        let ratio = m.layers[li].ratio;
        let compressed = ratio > 0;
        let l = &self.layers[li];
        // the loop adapter's LoRA on this visit (wq_a, wkv, wq_b, wo_a, wo_b): the fused epilogues they would sit inside
        // are skipped
        let lora = self.cur_lora;
        let d = c.dim;
        let q6_ok = |w: &DMat| w.q6.is_some() && w.ty != GType::Q5K && !w.act_fp8;
        let fused_qakv = self.fuse_qakv && self.q6_fast && q6_ok(&l.q_a) && q6_ok(&l.kv) && l.q_a.cols == l.kv.cols;
        if fused_qakv {
            let ([alo, ahi, asc, ad], _, _) = l.q_a.planes(0);
            let ([blo, bhi, bsc, bd], _, _) = l.kv.planes(0);
            let (rows_a, rows_b, k) = (l.q_a.rows, l.kv.rows, l.q_a.cols);
            let blocks = (rows_a as u32).div_ceil(8) + (rows_b as u32).div_ceil(8);
            let kn = if self.q6_exact { "gemv_q6_w32x2_dual_exact" } else { "gemv_q6_w32x2_dual" };
            self.g.launch(
                self.k[kn],
                (blocks, 1, 1),
                128,
                0,
                &[
                    Arg::P(alo), Arg::P(ahi), Arg::P(asc), Arg::P(ad), Arg::P(self.qr.ptr), Arg::I(rows_a as i32),
                    Arg::P(blo), Arg::P(bhi), Arg::P(bsc), Arg::P(bd), Arg::P(self.kvv.ptr), Arg::I(rows_b as i32),
                    Arg::P(self.x.ptr), Arg::I(k as i32),
                ],
            )?;
        } else {
            self.gemv(&l.q_a, self.x.ptr, self.qr.ptr)?;
        }
        if let Some(lo) = &lora {
            self.lora_add(&lo.wq_a, self.x.ptr, d, false, self.qr.ptr, c.q_lora, 1, looped::Z_WQA, lo.scale)?;
        }
        self.rmsnorm(self.qr.ptr, &l.q_a_norm, self.qr.ptr, c.q_lora, true)?;
        if self.tp.is_some() {
            if !fused_qakv { self.gemv(&l.kv, self.x.ptr, self.kvv.ptr)?; }
            self.tp_start(li, self.qr.ptr, 1)?;
            if self.evprof.is_some() { self.ev(li, 11); }
            let k = self.decode_cache(li, self.x.ptr, self.qr.ptr, self.kvv.ptr, self.tokp.ptr, self.keep.ptr, self.comp_idx.ptr, 0, false)?;
            let seat = self.tp_seat(li, self.tokp.ptr, k);
            return self.tp_finish(li, &[seat], self.qr.ptr, self.comp_idx.ptr, self.q.ptr, self.r.ptr, self.a.ptr);
        }
        // DSX_PAR_ATTN: the kv / compressor / indexer branch (inputs x and qr, needed first by sparse attention) runs on the
        // par stream while the main stream runs q_b; joined before sparse attention
        let par_attn = self.par_attn;
        if par_attn {
            self.g.par_after_main(self.attn_fork)?;
        }
        // q_b's RoPE in the GEMV's epilogue (gemv_q8r1_rope) when q_b is the one-row-per-warp Q8_0 one
        let qb = &l.q_b;
        // off by default (DSX_QB_ROPE=1): on sm_86 its rotation differs from rope by 1 ulp in ~700 of 4096 values
        // (bench/qb_rope.cu on the 3090; exact on the 5090), and window 35's adapt-0 KL moved 0.160876 -> 0.170395
        if lora.is_none() && self.qb_rope && self.fuse3 && self.q8r1 && qb.ty == GType::Q8_0 && qb.q8r && !qb.act_fp8 && qb.rows >= 2048 && qb.rows % 4 == 0 && hd % 4 == 0 {
            let (wp, sp, _) = qb.ptrs(0);
            let f = if compressed { &self.freqs.1 } else { &self.freqs.0 };
            self.g.launch(self.k["gemv_q8r1_rope"], ((qb.rows / 4) as u32, 1, 1), 128, 0, &[Arg::P(wp), Arg::P(self.qr.ptr), Arg::P(self.q.ptr), Arg::I(qb.rows as i32), Arg::I(qb.cols as i32), Arg::P(sp), Arg::P(f.ptr), Arg::I(hd as i32), Arg::I(c.rope_dim as i32), Arg::I(t as i32)])?;
        } else {
            self.gemv(&l.q_b, self.qr.ptr, self.q.ptr)?;
            if let Some(lo) = &lora {
                self.lora_add(&lo.wq_b, self.qr.ptr, c.q_lora, false, self.q.ptr, nh * hd, 1, looped::Z_WQB, lo.scale)?;
            }
            self.rope(self.q.ptr, nh, hd, compressed, t, false)?;
        }
        let ev_on = self.evprof.is_some();
        if ev_on {
            self.ev(li, 11);
        }
        if par_attn {
            // every launch below goes to the par stream until the swap back
            std::mem::swap(&mut self.g.stream, &mut self.g.par);
        }
        let l = &self.layers[li];
        if !fused_qakv {
            self.gemv(&l.kv, self.x.ptr, self.kvv.ptr)?;
        }
        if let Some(lo) = &lora {
            self.lora_add(&lo.wkv, self.x.ptr, d, false, self.kvv.ptr, hd, 1, looped::Z_WKV, lo.scale)?;
        }
        let w = c.window;
        let n_comp_rows = self.decode_cache(li, self.x.ptr, self.qr.ptr, self.kvv.ptr, self.tokp.ptr, self.keep.ptr, self.comp_idx.ptr, 0, false)?;
        if par_attn {
            std::mem::swap(&mut self.g.stream, &mut self.g.par);
            self.g.record_par(self.attn_join)?;
            self.g.wait(self.attn_join, false)?;
        }
        if ev_on {
            self.ev(li, 13);
        }
        let l = &self.layers[li];
        let comp_ptr = if n_comp_rows > 0 { self.layers[self.comp_src].comp_cache.as_ref().unwrap().ptr } else { 0 };
        // the merge, the inverse RoPE and fake FP8 in one launch (sparse_attn_merge_rf) when the shapes fit it
        let fuse3 = self.fuse3 && hd == 512 && std::env::var_os("DSX_OLD_ATTN").is_none() && lora.is_none();
        if fuse3 {
            let s = (w + n_comp_rows).div_ceil(32);
            anyhow::ensure!(s <= ATTN_SPLITS, "attention over {} rows: more than {ATTN_SPLITS} tiles", w + n_comp_rows);
            let scale = 1.0 / (hd as f32).sqrt();
            self.g.launch(self.k[cache_reader("sparse_attn_tile")], (1, (nh / 16) as u32, s as u32), 256, 0, &[Arg::P(self.q.ptr), Arg::P(l.window.ptr), Arg::P(self.tokp.ptr), Arg::I(w as i32), Arg::P(comp_ptr), Arg::P(self.comp_idx.ptr), Arg::I(n_comp_rows as i32), Arg::P(self.attn_part.ptr), Arg::I(nh as i32), Arg::I(hd as i32), Arg::F(scale)])?;
            if ev_on {
                self.ev(li, 14);
            }
            let f = if compressed { &self.freqs.1 } else { &self.freqs.0 };
            self.g.launch(self.k["sparse_attn_merge_rf"], (1, nh as u32, 1), (hd / 2) as u32, 0, &[Arg::P(self.attn_part.ptr), Arg::I(s as i32), Arg::P(l.sinks.ptr), Arg::P(self.o.ptr), Arg::I(nh as i32), Arg::I(hd as i32), Arg::P(f.ptr), Arg::I(c.rope_dim as i32), Arg::I(t as i32)])?;
        } else {
            self.sparse_attn_small(1, self.q.ptr, l.window.ptr, self.tokp.ptr, w, comp_ptr, self.comp_idx.ptr, n_comp_rows, l.sinks.ptr, self.o.ptr)?;
            if ev_on {
                self.ev(li, 14);
            }
            self.rope(self.o.ptr, nh, hd, compressed, t, true)?;
            if let Some(lo) = &lora {
                // wo_a's LoRA reads the attention output before its FP8 rounding (the adapter's grouped input)
                self.lora_down(&lo.wo_a, self.o.ptr, nh * hd, false, 1, looped::Z_WOA)?;
            }
            self.fake_fp8(self.o.ptr, nh * hd)?;
        }
        let gsz = nh * hd / c.o_groups;
        let grouped_q6 = l.o_a.q6.is_some() && l.o_a.ty != GType::Q5K && c.o_lora % 16 == 0;
        let rounded = (l.o_a.q8r || (grouped_q6 && self.q6_fast)) && self.fuse2 && lora.is_none();
        if l.o_a.q8r {
            let (wp, sp, _) = l.o_a.ptrs(0);
            self.g.launch(self.k[if rounded { "gemv_q8g_bf" } else { "gemv_q8g" }], (((c.o_groups * c.o_lora) as u32).div_ceil(4), 1, 1), 128, 0, &[Arg::P(wp), Arg::P(self.o.ptr), Arg::P(self.r.ptr), Arg::I((c.o_groups * c.o_lora) as i32), Arg::I(gsz as i32), Arg::I(c.o_lora as i32), Arg::I(gsz as i32), Arg::P(sp)])?;
        } else if grouped_q6 {
            // 6-bit planes: every group in one launch (group gi's rows read o's slice gi)
            let ([lo, hi, sc, d], _, _) = l.o_a.planes(0);
            let rows = c.o_groups * c.o_lora;
            let (kn, rpb) = if rounded {
                if self.q6_w16 {
                    (if self.q6_exact { "gemv_q6_w16x2_bf_exact" } else { "gemv_q6_w16x2_bf" }, 16)
                } else {
                    (if self.q6_exact { "gemv_q6_w32x2_bf_exact" } else { "gemv_q6_w32x2_bf" }, 8)
                }
            } else if self.q6_fast {
                if self.q6_w16 {
                    (if self.q6_exact { "gemv_q6_w16x2_exact" } else { "gemv_q6_w16x2" }, 16)
                } else {
                    (if self.q6_exact { "gemv_q6_w32x2_exact" } else { "gemv_q6_w32x2" }, 8)
                }
            } else if Self::q6_s8(rows, gsz) {
                ("gemv_q6s8", 64)
            } else {
                ("gemv_q6g4", 16)
            };
            self.g.launch(
                self.k[kn],
                ((rows as u32).div_ceil(rpb), 1, 1),
                128,
                0,
                &[Arg::P(lo), Arg::P(self.o.ptr), Arg::P(self.r.ptr), Arg::I(rows as i32), Arg::I(gsz as i32), Arg::I(1), Arg::I(gsz as i32), Arg::I(rows as i32), Arg::P(hi), Arg::P(sc), Arg::P(d), Arg::I(c.o_lora as i32), Arg::I(gsz as i32)],
            )?;
        } else {
            for gi in 0..c.o_groups {
                self.gemv_rows(&l.o_a, gi * c.o_lora, c.o_lora, self.o.ptr + (gi * gsz * 4) as u64, self.r.ptr + (gi * c.o_lora * 4) as u64)?;
            }
        }
        if let Some(lo) = &lora {
            self.lora_up(&lo.wo_a, self.r.ptr, c.o_groups * c.o_lora, 1, looped::Z_WOA, lo.scale)?;
        }
        if !rounded {
            self.g.launch(self.k["round_bf16"], (((c.o_groups * c.o_lora) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(self.r.ptr), Arg::I((c.o_groups * c.o_lora) as i32)])?;
        }
        // o_b with the attention half's hc_post in its epilogue (gemv_q8r1_post)
        let ob = &l.o_b;
        if let Some(lo) = &lora {
            self.gemv(&l.o_b, self.r.ptr, self.a.ptr)?;
            return self.lora_add(&lo.wo_b, self.r.ptr, c.o_groups * c.o_lora, false, self.a.ptr, d, 1, looped::Z_WOB, lo.scale);
        }
        if self.fuse4 && self.q6_fast && ob.q6.is_some() && ob.ty != GType::Q5K && !ob.act_fp8 && ob.rows == c.dim {
            let ([lo, hi, sc, ds], _, _) = ob.planes(0);
            let (rows, k) = (ob.rows as i32, ob.cols as i32);
            let kn = if self.q6_exact { "gemv_q6_w32x2_post_exact" } else { "gemv_q6_w32x2_post" };
            self.hc_join_main()?;
            self.g.launch(self.k[kn], ((rows as u32).div_ceil(8), 1, 1), 128, 0, &[
                Arg::P(lo), Arg::P(self.r.ptr), Arg::P(self.a.ptr), Arg::I(rows), Arg::I(k), Arg::I(1), Arg::I(k), Arg::I(rows),
                Arg::P(hi), Arg::P(sc), Arg::P(ds), Arg::I(rows), Arg::I(0), Arg::P(self.h.ptr), Arg::P(self.mix_a.ptr),
            ])?;
            self.post_attn_done = true;
            return Ok(());
        }
        if self.fuse4 && self.q8r1 && ob.ty == GType::Q8_0 && ob.q8r && !ob.act_fp8 && ob.rows >= 2048 && ob.rows == c.dim {
            let (wp, sp, _) = ob.ptrs(0);
            let (rows, cols) = (ob.rows, ob.cols);
            self.hc_join_main()?;
            self.g.launch(self.k["gemv_q8r1_post"], ((rows as u32).div_ceil(4), 1, 1), 128, 0, &[Arg::P(wp), Arg::P(self.r.ptr), Arg::P(self.a.ptr), Arg::I(rows as i32), Arg::I(cols as i32), Arg::P(sp), Arg::P(self.h.ptr), Arg::P(self.mix_a.ptr)])?;
            self.post_attn_done = true;
            return Ok(());
        }
        self.gemv(&l.o_b, self.r.ptr, self.a.ptr)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn kv_norm_rope_store_batch(
        &self,
        kv: u64,
        norm: &Buf,
        hd: usize,
        freqs: &Buf,
        pos_arr: u64,
        dst_seq: u64,
        dsts: &[u64; crate::handoff::MAXT],
        n: usize,
    ) -> Result<()> {
        let c = &self.m.cfg;
        let block = if hd <= 512 { 512 } else { 1024 };
        self.g.launch(
            self.k["kv_norm_rope_store_batch"],
            (n as u32, 1, 1),
            block,
            0,
            &[
                Arg::P(kv),
                Arg::P(norm.ptr),
                Arg::I(hd as i32),
                Arg::F(c.eps),
                Arg::P(freqs.ptr),
                Arg::I(c.rope_dim as i32),
                Arg::P(pos_arr),
                Arg::P(dst_seq),
                Arg::P(dsts[0]),
                Arg::P(dsts[1]),
                Arg::P(dsts[2]),
                Arg::P(dsts[3]),
                Arg::P(dsts[4]),
                Arg::P(dsts[5]),
                Arg::P(dsts[6]),
                Arg::P(dsts[7]),
            ],
        )
    }

    // One position's cache writes and causal selection. Batch rows share dense
    // projections but supply independent window indices, masks and top-k arrays.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn decode_cache(&mut self, li: usize, x: u64, qr: u64, kv: u64, tokp: u64, keep: u64, idx: u64, seat: usize, kv_stored: bool) -> Result<usize> {
        let c = &self.m.cfg;
        let (t, hd, ratio) = (self.pos, c.head_dim, self.m.layers[li].ratio);
        let compressed = ratio > 0;
        let l = &self.layers[li];
        let w = c.window;
        if !kv_stored {
            // rmsnorm + rope + fake FP8 + bf16 into the window slot, one launch
            let f = if compressed { &self.freqs.1 } else { &self.freqs.0 };
            self.g.launch(self.k["kv_norm_rope_store"], (1, 1, 1), 1024, 0, &[Arg::P(kv), Arg::P(l.kv_norm.ptr), Arg::I(hd as i32), Arg::F(c.eps), Arg::P(f.ptr), Arg::I(c.rope_dim as i32), Arg::I(t as i32), Arg::P(l.window.ptr + ((t % w) * hd * 2) as u64)])?;
        }
        if self.evprof.is_some() {
            if self.chat_ev_active {
                self.ev_chat(li, seat, 0);
            } else {
                self.ev(li, 12);
            }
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
                    let slot = t % ratio;
                    self.gemv(l.comp_kv.as_ref().unwrap(), x, ks.ptr + (slot * hd * 4) as u64)?;
                    self.gemv(l.comp_gate.as_ref().unwrap(), x, ss.ptr + (slot * hd * 4) as u64)?;
                    if (t + 1) % ratio == 0 {
                        self.g.launch(self.k["compress_pool"], (1, 1, 1), 512, 0, &[Arg::P(ks.ptr), Arg::P(ss.ptr), Arg::P(self.lat.ptr), Arg::I(ratio as i32), Arg::I(hd as i32)])?;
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
                    self.indexer(li, have_latent, x, qr, tokp, keep, idx, seat)?;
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

    #[allow(clippy::too_many_arguments)]
    fn indexer(&mut self, li: usize, have_latent: bool, x: u64, qr: u64, tokp: u64, keep: u64, idx: u64, seat: usize) -> Result<()> {
        let m = self.m;
        let c = &m.cfg;
        let t = self.pos;
        let ratio = m.layers[li].ratio;
        let (id, nh) = (c.idx_dim, c.idx_heads);
        let owns_k = c.kv_sources.contains(&li);
        if owns_k {
            if have_latent {
                let l = &self.layers[li];
                self.gemv(l.idx_k.as_ref().unwrap(), self.lat.ptr, self.tmp.ptr)?;
                self.rmsnorm(self.tmp.ptr, l.idx_k_norm.as_ref().unwrap(), self.tmp.ptr, id, false)?;
                self.rope(self.tmp.ptr, 1, id, true, t + 1 - ratio, false)?;
                self.append_cache(li, self.tmp.ptr, 1, true)?;
                self.layers[li].n_idx += 1;
            }
            self.idxk_src = li;
        }
        let l = &self.layers[li];
        self.gemv(l.idx_q_b.as_ref().unwrap(), qr, self.iq.ptr)?;
        self.rope(self.iq.ptr, nh, id, true, t, false)?;
        self.fake_fp4(self.iq.ptr, nh * id, 32, false)?;
        self.gemv(l.idx_proj.as_ref().unwrap(), x, self.iw.ptr)?;
        let wscale = (id as f32).powf(-0.5) * (nh as f32).powf(-0.5);
        self.g.launch(self.k["scale_bf16"], (1, 1, 1), 32, 0, &[Arg::P(self.iw.ptr), Arg::I(nh as i32), Arg::F(wscale)])?;
        let end = (t + 1) / ratio;
        self.check_readable("index rows read", li, end, self.layers[self.idxk_src].n_idx)?;
        self.rows_seen = end;
        let nvis = tokp + 4 * (c.window + if ratio == 1 { 0 } else { 1 }) as u64;
        let kc = self.layers[self.idxk_src].idx_cache.as_ref().unwrap().ptr;
        let vector = self.vector_index && (nh, id) == (32, 128) && self.iq.ptr % 16 == 0 && kc % 8 == 0;
        let compact = self.compact_index.as_ref().filter(|(ids, _)| {
            end > crate::topk::CHUNK && (seat + 1) * c.cand_blocks * 4 <= ids.bytes
        });
        let compact_ids = |ids: &Buf| ids.ptr + (seat * c.cand_blocks * 4) as u64;
        if let Some((ids, pairs)) = compact.filter(|_| li > c.cand_layer) {
            self.g.launch(
                self.k[cache_reader(if vector { "indexer_compact_vec" } else { "indexer_compact" })],
                (c.cand_blocks as u32, 1, 1),
                256,
                0,
                &[Arg::P(self.iq.ptr), Arg::P(kc), Arg::P(self.iw.ptr), Arg::P(pairs.ptr), Arg::P(nvis), Arg::I(end as i32), Arg::P(compact_ids(ids))],
            )?;
            self.topk.packed_positions(&self.g, pairs.ptr, c.idx_topk, idx)?;
            self.topk_k = c.idx_topk;
            return Ok(());
        }
        let bf16 = self.bf16_index && li <= c.cand_layer && (nh, id) == (32, 128) && kc % 32 == 0;
        let fused = bf16 && li == c.cand_layer && c.cand_block == 8 && end.div_ceil(8) > crate::topk::BMAX_SPLIT;
        if bf16 {
            let maxima = if fused { self.topk_scratch.ptr } else { 0 };
            let (kernel, blocks) = if self.parallel_tail && end >= 16384 {
                // Full tiles use four warps per block. Reserve a separate block for any partial tile.
                ("indexer_score_bf16_parallel", (end & !15).div_ceil(64) + usize::from(end % 16 != 0))
            } else {
                ("indexer_score_bf16", end.div_ceil(64))
            };
            self.g.launch(
                self.k[cache_reader(kernel)],
                (blocks as u32, 1, 1),
                128,
                0,
                &[Arg::P(self.iq.ptr), Arg::P(kc), Arg::P(self.iw.ptr), Arg::P(self.score.ptr), Arg::P(nvis), Arg::I(end as i32), Arg::P(maxima)],
            )?;
        } else {
            self.g.launch(
                self.k[cache_reader(if vector { "indexer_score_vec" } else { "indexer_score" })],
                ((end as u32).div_ceil(8), 1, 1),
                256,
                0,
                &[Arg::P(self.iq.ptr), Arg::P(kc), Arg::P(self.iw.ptr), Arg::P(self.score.ptr), Arg::P(nvis), Arg::I(end as i32), Arg::I(nh as i32), Arg::I(id as i32)],
            )?;
        }
        let rows = crate::topk::Rows { scores: self.score.ptr, lds: end, rows: 1, ns: 0, n_max: end };
        if li == c.cand_layer {
            match (fused, compact) {
                (true, Some((ids, _))) => self.topk.block_ids_from_maxima(&self.g, &rows, compact_ids(ids), self.topk_scratch.ptr)?,
                (true, None) => self.topk.blocks_from_maxima(&self.g, &rows, 8, c.cand_blocks, keep, end.div_ceil(8), self.topk_scratch.ptr)?,
                (false, Some((ids, _))) => self.topk.block_ids(&self.g, &rows, compact_ids(ids), self.topk_scratch.ptr)?,
                (false, None) => self.topk.blocks(&self.g, &rows, c.cand_block, c.cand_blocks, keep, end.div_ceil(c.cand_block), self.topk_scratch.ptr)?,
            }
        }
        let mask = if li > c.cand_layer { keep } else { 0 };
        self.topk.topk(&self.g, &rows, c.idx_topk, mask, end.div_ceil(c.cand_block), c.cand_block, idx, c.idx_topk, self.topk_scratch.ptr)?;
        self.topk_k = c.idx_topk.min(end);
        Ok(())
    }

    #[allow(dead_code)]
    fn indexer_cpu_topk(&mut self, li: usize, end: usize) -> Result<()> {
        let c = &self.m.cfg;
        let mut score: Vec<f32> = self.g.download(self.score.ptr, end)?;
        // top-k on the CPU for now (the same selection as the reference)
        if li == c.cand_layer {
            let bs = c.cand_block;
            let nb = end.div_ceil(bs);
            let mut bscore: Vec<f32> = (0..nb).map(|b| score[b * bs..((b + 1) * bs).min(end)].iter().cloned().fold(f32::NEG_INFINITY, f32::max)).collect();
            bscore[(end - 1) / bs] = f32::INFINITY;
            let mut order: Vec<usize> = (0..nb).collect();
            order.sort_by(|&a, &b| bscore[b].partial_cmp(&bscore[a]).unwrap());
            let mut keep = vec![false; end];
            for &b in order.iter().take(c.cand_blocks.min(nb)) {
                if bscore[b] > f32::NEG_INFINITY {
                    for i in b * bs..((b + 1) * bs).min(end) {
                        keep[i] = true;
                    }
                }
            }
            self.candidates = keep;
        } else if li > c.cand_layer {
            for (s, v) in score.iter_mut().enumerate() {
                if !self.candidates.get(s).copied().unwrap_or(false) {
                    *v = f32::NEG_INFINITY;
                }
            }
        }
        let k = c.idx_topk.min(end);
        let mut order: Vec<usize> = (0..end).collect();
        order.sort_by(|&a, &b| score[b].partial_cmp(&score[a]).unwrap().then(a.cmp(&b)));
        let mut idx: Vec<usize> = order[..k].to_vec();
        idx.sort();
        let rows: Vec<i32> = idx.iter().map(|&i| if score[i] > f32::NEG_INFINITY { i as i32 } else { -1 }).collect();
        self.g.htod_sync(self.comp_idx.ptr, &rows)?;
        self.topk_k = rows.len();
        Ok(())
    }

    fn moe(&mut self, li: usize) -> Result<()> {
        anyhow::ensure!(!self.m.cfg.expert_rot[li], "layer {li}: rotated experts run on the handoff path only (the serial reference path doesn't rotate)");
        // router + shared expert on the GPU; routed experts on the CPU (reference matvec for now)
        let m = self.m;
        let c = &m.cfg;
        let d = c.dim;
        let l = &self.layers[li];
        self.gemv(&l.gate_w, self.x.ptr, self.tmp.ptr)?;
        let idx_buf = self.tmp2.ptr; // [k] i32 then [k] f32
        self.g.launch(self.k["router_topk"], (1, 1, 1), 32, 0, &[Arg::P(self.tmp.ptr), Arg::P(l.gate_bias.ptr), Arg::P(idx_buf), Arg::P(idx_buf + 64), Arg::I(c.n_experts as i32), Arg::I(c.top_k as i32), Arg::F(c.route_scale), Arg::P(self.bonus_ptr(li))])?;
        // shared expert
        let inter = c.inter;
        let (g_ptr, u_ptr, hm) = (self.tmp.ptr, self.tmp.ptr + (inter * 4) as u64, self.tmp.ptr + (2 * inter * 4) as u64);
        self.gemv(&l.sh_gate, self.x.ptr, g_ptr)?;
        self.gemv(&l.sh_up, self.x.ptr, u_ptr)?;
        self.g.launch(self.k["swiglu"], ((inter as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(g_ptr), Arg::P(u_ptr), Arg::I(inter as i32), Arg::P(0), Arg::P(hm), Arg::I(inter as i32), Arg::F(c.swiglu_limit)])?;
        self.gemv(&l.sh_down, hm, self.a.ptr)?;
        // routed experts on the CPU
        let sel: Vec<i32> = self.g.download(idx_buf, c.top_k)?;
        if std::env::var_os("DSX_ROUTES").is_some() && self.pos < 4 {
            eprintln!("gpu p{} l{li} {:?}", self.pos, sel);
        }
        if let Ok(path) = std::env::var("DSX_LOG_ROUTES") {
            // one line per (position, layer): the picks, for offline expert-overlap / hotness statistics
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
            writeln!(f, "{} {} {:?}", self.pos, li, sel)?;
        }
        let wts: Vec<f32> = self.g.download(idx_buf + 64, c.top_k)?;
        let x: Vec<f32> = self.g.download(self.x.ptr, d)?;
        let ml = &m.layers[li];
        // split the picks: aux stores, main GPU store, CPU
        let (mut l0, mut l1, mut lc) = (vec![], vec![vec![]; self.aux.len()], vec![]);
        for (j, &e) in sel.iter().enumerate() {
            let e = e as usize;
            if let Some(i) = self.aux.iter().position(|a| a.exp.has(li, e)) {
                l1[i].push((e, wts[j]));
            } else if self.exp0.as_ref().is_some_and(|s| s.has(li, e)) {
                l0.push((e, wts[j]));
            } else {
                lc.push((e, wts[j]));
            }
        }
        self.n_routed[0] += l0.len();
        self.n_routed[1] += l1.iter().map(|v| v.len()).sum::<usize>();
        self.n_routed[2] += lc.len();
        let mut out1 = vec![vec![0f32; d]; self.aux.len()];
        for ((a, li1), o1) in self.aux.iter().zip(&l1).zip(out1.iter_mut()) {
            if !li1.is_empty() {
                a.g.htod(a.exp.x.ptr, &x)?;
                a.exp.run(&a.g, li, li1, a.exp.x.ptr, a.exp.out.ptr)?;
                a.g.dtoh(o1, a.exp.out.ptr)?;
            }
        }
        if !l0.is_empty() {
            self.exp0.as_ref().unwrap().run(&self.g, li, &l0, self.x.ptr, self.out0.ptr)?;
        }
        let mut y = vec![0f32; d];
        let te = std::time::Instant::now();
        if let Some(cm) = self.cpu_moe.as_mut() {
            let ex: Vec<crate::cpu::moe::ExpertW> = lc
                .iter()
                .map(|&(e, _)| {
                    let x = &ml.experts[e];
                    crate::cpu::moe::ExpertW { gu: x.gate.ty, gate: x.gate.bytes(), up: x.up.bytes(), dn: x.down.ty, down: x.down.bytes() }
                })
                .collect();
            let w: Vec<f32> = lc.iter().map(|&(_, w)| w).collect();
            cm.forward(&ex, d, &x, 1, &w, &mut y);
        } else {
            for &(e, wt) in &lc {
                let ex = &ml.experts[e];
                let mut gv = vec![0f32; inter];
                let mut uv = vec![0f32; inter];
                matvec(&ex.gate, &x, &mut gv);
                matvec(&ex.up, &x, &mut uv);
                let lim = c.swiglu_limit;
                let hmid: Vec<f32> = gv.iter().zip(&uv).map(|(&g, &u)| round_bf16(silu(g.min(lim)) * u.clamp(-lim, lim) * wt)).collect();
                let mut o = vec![0f32; d];
                matvec(&ex.down, &hmid, &mut o);
                for i in 0..d {
                    y[i] += o[i];
                }
            }
        }
        self.t_experts += te.elapsed().as_secs_f64();
        for (a, li1) in self.aux.iter().zip(&l1) {
            if !li1.is_empty() {
                a.g.sync()?;
            }
        }
        self.g.bind();
        // shared + GPU0 experts are on the device; add the host parts, then bf16 like the reference
        let sh: Vec<f32> = self.g.download(self.a.ptr, d)?;
        let o0: Vec<f32> = if l0.is_empty() { vec![0f32; d] } else { self.g.download(self.out0.ptr, d)? };
        let out: Vec<f32> = (0..d).map(|i| round_bf16(y[i] + sh[i] + o0[i] + out1.iter().map(|o| o[i]).sum::<f32>())).collect();
        self.g.htod_sync(self.a.ptr, &out)?;
        let _ = dot;
        Ok(())
    }

    fn mark(&mut self, t: &mut std::time::Instant, name: &'static str) -> Result<()> {
        if self.prof.is_some() && !self.prof_host {
            self.g.sync()?;
            let e = t.elapsed().as_secs_f64();
            *self.prof.as_mut().unwrap().entry(name).or_default() += e;
            *t = std::time::Instant::now();
        }
        Ok(())
    }

    /// DSpark: from now on every `step` (row 0) and every verify pass (row t per token) copies the residual entering
    /// each of `layers` aside ([layer][MAXT][hc][dim]); `main_hidden` and DsparkGpu::observe_row read it.
    pub fn capture_hidden(&mut self, layers: &[usize]) -> Result<()> {
        let c = &self.m.cfg;
        self.hid_buf = if layers.is_empty() { None } else { Some(self.g.alloc(layers.len() * crate::handoff::MAXT * c.hc * c.dim * 4)?) };
        self.hid_pre = if layers.is_empty() || self.prefill_tmax() == 0 { None } else { Some(self.g.alloc(layers.len() * c.window * c.hc * c.dim * 4)?) };
        self.hid_pre_span = (0, 0);
        self.hid_layers = layers.to_vec();
        Ok(())
    }

    /// The last step's captured residuals as DSpark's `main_hidden`: per layer the mean over the hc streams, BF16-rounded.
    pub fn main_hidden(&self) -> Result<Vec<f32>> {
        let (c, b) = (&self.m.cfg, self.hid_buf.as_ref().context("capture_hidden not called")?);
        let (d, hc) = (c.dim, c.hc);
        let raw: Vec<f32> = self.g.download(b.ptr, self.hid_layers.len() * crate::handoff::MAXT * hc * d)?;
        Ok(raw
            .chunks(crate::handoff::MAXT * hc * d)
            .map(|c| &c[..hc * d])
            .flat_map(|h| (0..d).map(move |i| crate::numerics::round_bf16((0..hc).map(|k| h[k * d + i]).sum::<f32>() / hc as f32)))
            .collect())
    }

    /// After a speculative verify pass and `keep(k)`: the between-token work `step` does after its logits (expert
    /// exchanges, tiering moves and bookkeeping), so placement keeps adapting while most tokens come from passes.
    pub fn after_pass(&mut self, k: usize) -> Result<()> {
        check_handoff_poison(self.is_handoff_poisoned())?;
        let scale = k > 1 && std::env::var("DSX_ADAPT_MULTI").map_or(true, |v| v != "0");
        let (budget, extra) = pass_budget(self.adapt, k, scale);
        if extra > 0 {
            if let Some(w) = &self.worker {
                crate::handoff::decay_scores(&w.score, crate::handoff::decay().powi(extra as i32));
            }
        }
        self.tier_tokens += k as u64;
        let res = (|| -> Result<()> {
            if self.adapt > 0 || self.tier_swap {
                self.adapt_commit()?;
                if self.adapt > 0 {
                    self.adapt_step(budget)?;
                }
            }
            if self.tier_swap && self.tier_tokens % crate::tier::WORK_MOVE_EVERY < k as u64 {
                self.tier_step_logged(false)?;
            }
            self.tier_collect()?;
            Ok(())
        })();
        self.flush_adapt_flags();
        let out = finalize_handoff_step(&mut self.handoff_poisoned, true, res);
        if self.handoff_poisoned {
            self.poison_handoff();
        }
        out
    }

    /// Download the current logits vector from GPU0 via pinned async DMA into `tokp_host`.
    pub fn download_logits(&self) -> Result<Vec<f32>> {
        let vocab = self.m.cfg.vocab;
        let dst = unsafe { self.tokp_host.host_ptr().add(self.logits_host_off) };
        self.g.dtoh_ptr(dst, self.logits.ptr, vocab * 4)?;
        self.g.sync()?;
        let slice = unsafe { std::slice::from_raw_parts(dst as *const f32, vocab) };
        Ok(slice.to_vec())
    }

    /// Like `download_logits`, but checks handoff poison first and latches fatal poison if the
    /// D2H transfer or stream sync fails with a CUDA error.
    pub fn download_logits_checked(&mut self) -> Result<Vec<f32>> {
        check_handoff_poison(self.is_handoff_poisoned())?;
        let res = self.download_logits();
        let out = finalize_handoff_step(&mut self.handoff_poisoned, true, res);
        if self.handoff_poisoned {
            self.poison_handoff();
        }
        out
    }

    fn after_step_sync(&mut self, early: bool) -> Result<()> {
        let t = std::time::Instant::now();
        let res = (|| -> Result<()> {
            if self.adapt > 0 || self.tier_swap {
                self.adapt_commit()?;
                if self.adapt > 0 && !early {
                    self.adapt_step(self.adapt)?;
                }
            }
            if self.tier_swap && self.tier_tokens % crate::tier::WORK_MOVE_EVERY == 0 {
                self.tier_step_logged(false)?;
            }
            self.tier_collect()?;
            Ok(())
        })();
        self.flush_adapt_flags();
        self.adapt_s += t.elapsed().as_secs_f64();
        res
    }

    fn finish_step_stats(&mut self, token: u32, had_nonfinite: bool) -> Result<()> {
        if had_nonfinite {
            self.nonfinite += 1;
            if !self.warned_nan {
                self.warned_nan = true;
                eprintln!("warning: non-finite logits at position {} (token {token}); the routers fall back to valid experts", self.pos);
            }
        }
        if self.evprof.is_some() {
            self.ev_collect_nonfatal();
        }
        if let Some(pg) = self.pregate.as_ref() {
            let (nl, ne, k) = (self.m.cfg.n_layers, self.m.cfg.n_experts, self.m.cfg.top_k);
            let v: Vec<i32> = self.g.download(pg.ptr, nl * 16)?;
            for l in 1..nl {
                let (pred, act) = (&v[l * 16..l * 16 + 8], &v[l * 16 + 8..l * 16 + 8 + k]);
                for &e in act {
                    let cpu = self.worker.as_ref().is_some_and(|w| w.on_cpu[l * ne + e as usize].load(std::sync::atomic::Ordering::Relaxed));
                    let (in6, in8) = (pred[..k].contains(&e), pred.contains(&e));
                    self.pregate_stats[0] += 1;
                    self.pregate_stats[1] += in6 as u64;
                    self.pregate_stats[2] += in8 as u64;
                    self.pregate_stats[3] += cpu as u64;
                    self.pregate_stats[4] += (cpu && in8) as u64;
                }
            }
        }
        Ok(())
    }

    /// Run `step_inner_body` followed by post-publish GPU completion (`complete`) under a single
    /// fatal poison guard (B4):
    /// - Failures *before* route/aux publication (e.g., `check_seat` OOM, context full) remain
    ///   recoverable (unless `EngramGather` itself became poisoned).
    /// - Any failure *during or after* publication (argmax launch, logits D2H, `self.g.sync()`,
    ///   `after_step_sync()`, or `finish_step_stats()`) latches `handoff_poisoned = true`.
    fn run_step_guarded<T>(&mut self, token: u32, complete: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        check_handoff_poison(self.is_handoff_poisoned())?;
        if let Some(worker) = &self.worker {
            worker.wake();
        }
        let mut published_any = false;
        let res = self.step_inner_body(token, &mut published_any).and_then(|()| {
            // `step_inner_body` succeeded: `pos` and `seq_base` advanced and GPU kernels are in flight.
            // Every error from here through completion/sync is post-publish and must latch fatal poison.
            published_any = true;
            let result = complete(self)?;
            // Completion joins the reverse push. Check the QR slot as well
            // as the index slot before exposing even the current token.
            if self.tp.is_some() { self.aux[0].g.check_peer()?; }
            Ok(result)
        });
        if res.is_err() {
            if self.tp.is_some() && published_any { self.drain_failed_tp(&mut []); }
            self.flush_adapt_flags();
        }
        let eg_poisoned = self.eng_gather.as_ref().is_some_and(|eg| eg.is_poisoned());
        let out = finalize_handoff_step(&mut self.handoff_poisoned, published_any || eg_poisoned, res);
        if self.handoff_poisoned {
            self.poison_handoff();
        }
        out
    }

    /// Like `step`, but runs GPU-side greedy argmax + non-finite detection on GPU0 into an 8-byte mapped pinned host word,
    /// skipping the 517 KB logits D2H and CPU vocab scans. `self.logits` remains live on GPU0 for `download_logits()`.
    pub fn step_argmax(&mut self, token: u32) -> Result<u32> {
        check_handoff_poison(self.is_handoff_poisoned())?;
        let t_step = std::time::Instant::now();
        let early = adapt_early();
        self.tier_tokens += 1;
        self.tier_sample = (self.tier.is_some() && self.tier_tokens % crate::tier::SAMPLE_EVERY == 0)
            .then_some((self.tier_tokens / crate::tier::SAMPLE_EVERY) as usize % self.m.cfg.n_layers);
        let res = self.run_step_guarded(token, |this| {
            let vocab = this.m.cfg.vocab;
            let p_v = this.argmax_part.ptr;
            let p_i = p_v + (ARGMAX_PARTS * 4) as u64;
            let p_nf = p_v + (ARGMAX_PARTS * 8) as u64;
            this.g.launch(
                this.k["argmax_f32_p1"],
                (ARGMAX_PARTS as u32, 1, 1),
                256,
                0,
                &[Arg::P(this.logits.ptr), Arg::I(vocab as i32), Arg::P(p_v), Arg::P(p_i), Arg::P(p_nf)],
            )?;
            this.g.launch(
                this.k["argmax_f32_p2"],
                (1, 1, 1),
                128,
                0,
                &[Arg::P(p_v), Arg::P(p_i), Arg::P(p_nf), Arg::I(ARGMAX_PARTS as i32), Arg::P(this.argmax_host_dev)],
            )?;
            let t = std::time::Instant::now();
            if this.adapt > 0 && early {
                this.adapt_step(this.adapt)?;
            }
            this.adapt_s += t.elapsed().as_secs_f64();
            this.g.sync()?;
            let (best, had_nonfinite) = unsafe {
                let p = this.tokp_host.host_ptr().add(TOKP_ARGMAX_OFF) as *const u32;
                (std::ptr::read_volatile(p), std::ptr::read_volatile(p.add(1)) != 0)
            };
            this.after_step_sync(early)?;
            this.finish_step_stats(token, had_nonfinite)?;
            Ok(best)
        });
        if let Some(p) = self.prof.as_mut() {
            *p.entry("step total").or_default() += t_step.elapsed().as_secs_f64();
        }
        res
    }

    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        check_handoff_poison(self.is_handoff_poisoned())?;
        let t_step = std::time::Instant::now();
        // DSX_ADAPT_EARLY=1: scan and start replacements before the sync (off: window 30 measured the same swap count but
        // CPU picks 22.9 -> 26.2% and KL 0.151 -> 0.159; cause not found yet)
        let early = adapt_early();
        // tiering: time one layer's expert kernels every SAMPLE_EVERY tokens
        self.tier_tokens += 1;
        self.tier_sample = (self.tier.is_some() && self.tier_tokens % crate::tier::SAMPLE_EVERY == 0)
            .then_some((self.tier_tokens / crate::tier::SAMPLE_EVERY) as usize % self.m.cfg.n_layers);
        let r = self.run_step_guarded(token, |this| {
            let vocab = this.m.cfg.vocab;
            let dst = unsafe { this.tokp_host.host_ptr().add(this.logits_host_off) };
            this.g.dtoh_ptr(dst, this.logits.ptr, vocab * 4)?;
            let t = std::time::Instant::now();
            if this.adapt > 0 && early {
                this.adapt_step(this.adapt)?;
            }
            this.adapt_s += t.elapsed().as_secs_f64();
            this.g.sync()?;
            let l = unsafe { std::slice::from_raw_parts(dst as *const f32, vocab) }.to_vec();
            this.after_step_sync(early)?;
            let had_nonfinite = l.iter().any(|v| !v.is_finite());
            this.finish_step_stats(token, had_nonfinite)?;
            Ok(l)
        });
        if let Some(p) = self.prof.as_mut() {
            *p.entry("step total").or_default() += t_step.elapsed().as_secs_f64();
        }
        r
    }

    fn step_inner_body(&mut self, token: u32, published_any: &mut bool) -> Result<()> {
        let t_enq = std::time::Instant::now();
        let m = self.m;
        let c = &m.cfg;
        let d = c.dim;
        self.g.bind();
        if self.pos + 1 > self.max_ctx {
            bail!("context full");
        }
        self.check_seat(self.pos + 1)?;
        self.rows_seen = 0;
        self.engram_hist.push(c.engram_token_map[token as usize] as i64);
        // DSX_ENGRAM_PREFETCH: the token's rows are known from here on, so the persistent threads start now, ahead of
        // the token's uploads (otherwise below, where they always were published)
        let eng_early = self.eng_prefetch_step && self.eng_gather.is_some();
        if eng_early {
            self.eng_publish_token()?;
        }
        {
            let t = self.pos;
            let w = c.window;
            let hp = self.tokp_host.as_mut_slice::<i32>();
            let oldest = t % w + 1;
            for (j, i) in (oldest..w).chain(0..oldest).enumerate() {
                hp[j] = if i > t { -1 } else { i as i32 };
            }
            hp[w] = ((t + 1) / 1) as i32;
            hp[w + 1] = ((t + 1) / 2) as i32;
            self.g.htod(self.tokp.ptr, &hp[..w + 2])?;
        }
        let h_base = TOKP_H_OFF / 4;
        {
            let hbuf = &mut self.tokp_host.as_mut_slice::<f32>()[h_base..h_base + c.hc * d];
            m.embed.dequant(token as usize, &mut hbuf[..d]);
            for k in 1..c.hc {
                hbuf.copy_within(0..d, k * d);
            }
        }
        let h_src = unsafe { self.tokp_host.host_ptr().add(TOKP_H_OFF) as *const u8 };
        self.g.htod_ptr(self.h.ptr, h_src, c.hc * d * 4)?;
        // pre_mix for layer 0 = one-hot; kept in mix_f[0..4] as the "previous ffn pre" (pre-initialized in tokp_host)
        let pre_src = unsafe { self.tokp_host.host_ptr().add(TOKP_PRE_OFF) as *const u8 };
        self.g.htod_ptr(self.mix_f.ptr, pre_src, 24 * 4)?;
        // GPU1's work for the token is enqueued after GPU0's layer-0 attention (below): it cannot start before layer 0's
        // router publishes, and enqueueing it first (~0.15 ms of host calls) kept GPU0 idle at the token's start
        let mut aux_pending = self.tp.is_none() && self.worker.is_some() && !self.skip_experts;
        let slice_aux = aux_pending && !self.aux.is_empty() && self.xch.is_some()
            && !std::env::var("DSX_AUX_SLICE").is_ok_and(|v| v == "0");
        let visits = self.n_visits();
        // DSX_AUX_LATE=0: enqueue GPU1's token first, as before (window 31: late is +0.35% teacher-forced)
        if aux_pending && std::env::var("DSX_AUX_LATE").is_ok_and(|v| v == "0") {
            aux_pending = false;
            if !self.aux.is_empty() && self.xch.is_some() {
                *published_any = true;
            }
            self.enqueue_aux_range(1, aux_visits(visits, slice_aux, None))?;
            self.g.bind();
        }
        // Engram rows on persistent threads (DSX_ENGRAM_PERSIST=1) or a helper thread while layer 0 (no engram) is
        // enqueued and runs
        let mut prefetch = if eng_early {
            None
        } else if let Some(eg) = self.eng_gather.as_mut() {
            let th = std::time::Instant::now();
            if let Err(e) = eg.publish(&self.engram_hist) {
                if eg.is_poisoned() {
                    self.handoff_poisoned = true;
                }
                return Err(e);
            }
            self.hmark(th, "host: engram publish");
            None
        } else {
            // the helper thread rewrites `eng_host`: not while the previous token's copy out of it is still queued
            self.eng_stage_quiesce()?;
            let ms: &'static Model = unsafe { std::mem::transmute::<&Model, &'static Model>(m) };
            let hist = self.engram_hist.clone();
            let eng_host = std::sync::Arc::clone(self.eng_host.as_ref().expect("eng_host initialized"));
            // joined on every way out of this step (an error in layer 0 included): the helper never outlives the
            // step, so it never writes `eng_host` under a later step
            Some(crate::engram_gather::JoinOnDrop::new(std::thread::spawn(move || {
                crate::cpu::pool::pin_to_set(&crate::cpu::pool::topology().aux);
                let out = unsafe { std::slice::from_raw_parts_mut(eng_host.host_ptr() as *mut f32, eng_host.bytes / 4) };
                Self::prefetch_into(ms, &hist, out)
            })))
        };
        let mut tm = std::time::Instant::now();
        // the token's walk: every layer once, or with the loop adapter the core once per pass
        for vi in 0..self.n_visits() {
            let (li, pass) = self.visit(vi);
            self.cur_visit = vi;
            self.cur_pass = pass;
            self.cur_lora = self.lp.as_ref().and_then(|g| g.lora(li, pass));
            if let Some(p) = self.lp.as_ref().and_then(|g| g.enters(vi)) {
                // a later pass starts from the anchor and the previous pass's output (the workspace entry)
                self.hc_join_main()?;
                self.loop_enter(p, self.h.ptr, self.mix_f.ptr, 1, 0)?;
            }
            let ev_on = self.evprof.is_some();
            if ev_on {
                self.ev(li, 0);
            }
            if let Some(eidx) = c.engram_layers.iter().position(|&x| x == li) {
                if let Some(j) = prefetch.take() {
                    let tpe = std::time::Instant::now();
                    j.join().map_err(|_| anyhow::anyhow!("engram prefetch thread panicked"))??;
                    if let Some(p) = self.prof.as_mut() {
                        *p.entry("host: engram join wait").or_default() += tpe.elapsed().as_secs_f64();
                    }
                }
                if let Some(eg) = &self.eng_gather {
                    let tpe = std::time::Instant::now();
                    if let Err(e) = eg.wait(eidx) {
                        if eg.is_poisoned() {
                            self.handoff_poisoned = true;
                        }
                        return Err(e);
                    }
                    if let Some(p) = self.prof.as_mut() {
                        *p.entry("host: engram join wait").or_default() += tpe.elapsed().as_secs_f64();
                        let (cold, t) = eg.stats(eidx);
                        *p.entry(if eidx == 0 { "host: engram gather, 1st layer" } else { "host: engram gather, later" }).or_default() += t;
                        if eidx + 1 == c.engram_layers.len() {
                            // a count, printed in the ms/token column as rows per token
                            *p.entry("engram rows not cached (n)").or_default() += cold as f64 * 1e-3;
                        }
                    }
                }
                self.engram(li, eidx)?;
                self.mark(&mut tm, "engram")?;
            }
            if let (Some(k), Some(b)) = (self.hid_layers.iter().position(|&x| x == li), self.hid_buf.as_ref()) {
                // DSpark reads the residual entering this layer's attention (after Engram), as the CPU reference
                let row = c.hc * d * 4;
                self.g.dtod(b.ptr + (k * crate::handoff::MAXT * row) as u64, self.h.ptr, row)?;
            }
            if ev_on {
                self.ev(li, 8);
            }
            // attention half: mixes for this sublayer; input collapsed with the previous FFN's pre
            self.hc_pre_norm(&self.mix_f, &self.layers[li].attn_norm, true)?;
            self.hc_mixes(&self.layers[li].hc_attn, &self.mix_a)?;
            self.mark(&mut tm, "hc+norm")?;
            if ev_on {
                self.ev(li, 9);
            }
            let th = std::time::Instant::now();
            if let (Some(pg), true) = (self.pregate.as_ref(), std::env::var("DSX_PREGATE").is_ok_and(|v| v == "2")) {
                // this layer's own router on its attention input (before attention): what a prefetch could know
                let l = &self.layers[li];
                let scratch = pg.ptr + (c.n_layers * 64) as u64;
                self.gemv_t(&l.gate_w, self.x.ptr, self.tmp.ptr, 1)?;
                self.g.launch(self.k["router_topk"], (1, 1, 1), 32, 0, &[Arg::P(self.tmp.ptr), Arg::P(l.gate_bias.ptr), Arg::P(pg.ptr + (li * 64) as u64), Arg::P(scratch + 32), Arg::I(c.n_experts as i32), Arg::I(8), Arg::F(c.route_scale), Arg::P(0)])?;
            }
            self.loop_swap_ring(li, pass);
            if self.tp.is_some() { *published_any = true; }
            let r = self.attention(li);
            self.loop_swap_ring(li, pass);
            r?;
            if aux_pending {
                aux_pending = false;
                if !self.aux.is_empty() && self.xch.is_some() {
                    *published_any = true;
                }
                self.enqueue_aux_range(1, aux_visits(visits, slice_aux, None))?;
                self.g.bind();
            }
            if ev_on {
                self.ev(li, 10);
            }
            self.hmark(th, if li < 20 { "host: attention enc" } else { "host: attention dec" });
            self.mark(&mut tm, "attention")?;
            if !std::mem::take(&mut self.post_attn_done) {
                self.hc_join_main()?;
                self.g.launch(self.k["hc_post_mb"], ((d as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(self.h.ptr), Arg::P(self.a.ptr), Arg::P(self.mix_a.ptr), Arg::I(d as i32)])?;
            }
            // ffn half
            self.hc_pre_norm(&self.mix_a, &self.layers[li].ffn_norm, true)?;
            self.hc_mixes(&self.layers[li].hc_ffn, &self.mix_f)?;
            self.mark(&mut tm, "hc+norm")?;
            let th = std::time::Instant::now();
            if self.worker.is_some() { self.moe_fast(li, published_any)?; } else { self.moe(li)?; }
            self.hmark(th, if li < 20 { "host: moe enc" } else { "host: moe dec" });
            self.mark(&mut tm, "moe")?;
            if !std::mem::take(&mut self.post_ffn_done) {
                self.hc_join_main()?;
                self.g.launch(self.k["hc_post_mb"], ((d as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(self.h.ptr), Arg::P(self.a.ptr), Arg::P(self.mix_f.ptr), Arg::I(d as i32)])?;
            }
            if std::env::var_os("DSX_DUMP").is_some() && self.pos < 4 && pass == 0 {
                let h: Vec<f32> = self.g.download(self.h.ptr, c.hc * d)?;
                crate::model::dump("gpu", self.pos, li, &h);
            }
            if let Some(g) = self.lp.as_ref() {
                if vi == g.anchor_visit() {
                    self.hc_join_main()?;
                    self.loop_anchor(self.h.ptr, self.mix_f.ptr, 1)?;
                }
                if g.pass_end(vi) == Some(g.lp.passes - 1) && g.lp.cd_omega != 0.0 {
                    self.hc_join_main()?;
                    self.loop_cd(self.h.ptr, 1, 0)?;
                }
            }
            // The first slice already marked publication before any wait.
            // Count visits (including loop passes), never physical layers.
            if slice_aux && vi + 2 < visits {
                self.enqueue_aux_range(1, aux_visits(visits, true, Some(vi)))?;
                self.g.bind();
            }
        }
        (self.cur_visit, self.cur_pass, self.cur_lora) = (0, 0, None);
        self.hc_pre_norm(&self.mix_f, &self.out_norm, false)?;
        self.ev(c.n_layers, 0);
        self.gemv(&self.head, self.x.ptr, self.logits.ptr)?;
        self.ev(c.n_layers, 1);
        self.pos += 1;
        self.seq_base = self.seq_base.wrapping_add(self.n_visits() as u32);
        if let Some(p) = self.prof.as_mut() {
            *p.entry("host: enqueue (no-prof only)").or_default() += t_enq.elapsed().as_secs_f64();
        }
        Ok(())
    }
}

fn adapt_early() -> bool {
    std::env::var("DSX_ADAPT_EARLY").is_ok_and(|v| v == "1")
}

/// Device `tokp` capacity in `i32` elements (`window + 2` entries: `window` ring slots + 2 visible counts).
const TOKP_DEV_LEN: usize = 256;

/// Byte offsets inside `tokp_host` (all disjoint and cache-line/page aligned):
/// [0..4096): tokp i32 constants; [4096..4104): GPU argmax [best_idx, nonfinite] (a verify pass on one conversation:
/// one such pair per row, up to [4096..4128));
/// [4224..4320): constant layer-0 one-hot pre_mix; [4352..): token embedding h, then logits staging.
const TOKP_ARGMAX_OFF: usize = 4096;
const TOKP_PRE_OFF: usize = 4224;
const TOKP_H_OFF: usize = 4352;
const ARGMAX_PARTS: usize = 128;

/// most 32-row tiles of the small-T attention (window 128 + top-512 = 20)
const ATTN_SPLITS: usize = 32;

/// timed events per decode layer on GPU0 (DSX_EVPROF)
const EV_ENG_COPY: usize = 16;
const EV_ENG_DOT: usize = 17;
const EV_ENG_GATE: usize = 18;
const EV_N: usize = 19;
/// timed events per chat row per layer inside `chat_attention` (DSX_EVPROF):
/// [0] after `kv_norm_rope_store`, [1] after `decode_cache`, [2] after `sparse_attn_small`.
pub(crate) const EV_CHAT_N: usize = 3;

/// Flat index into `ev_chat` for layer `li`, chat row `seat` (`0..MAX_CHAT_BATCH`), stage `k` (`0..EV_CHAT_N`).
#[inline]
pub(crate) fn ev_chat_index(li: usize, seat: usize, k: usize) -> usize {
    debug_assert!(seat < prefill::MAX_CHAT_BATCH && k < EV_CHAT_N);
    (li * prefill::MAX_CHAT_BATCH + seat) * EV_CHAT_N + k
}

/// Event endpoint for contiguous stage-0 timing spans inside `step_batch_chats`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChatEvPoint {
    Main(usize),
    Chat(usize, usize),
}

/// Build the exact contiguous telescoping stage-0 timing spans from `Main(0)` to `Main(1)` for a
/// batched chat decode layer of size `batch` (`1..=MAX_CHAT_BATCH`), leaving zero omitted gaps
/// between per-seat events.
pub(crate) fn chat_stage0_spans(batch: usize) -> Vec<(ChatEvPoint, ChatEvPoint, &'static str)> {
    assert!((1..=prefill::MAX_CHAT_BATCH).contains(&batch));
    let mut spans = Vec::with_capacity(5 + batch * 3);
    spans.push((ChatEvPoint::Main(0), ChatEvPoint::Main(8), "0a engram"));
    spans.push((ChatEvPoint::Main(8), ChatEvPoint::Main(9), "0b hc+norm"));
    spans.push((ChatEvPoint::Main(9), ChatEvPoint::Main(11), "0c q"));
    for seat in 0..batch {
        let kv_start = if seat == 0 {
            ChatEvPoint::Main(11)
        } else {
            ChatEvPoint::Chat(seat - 1, 2)
        };
        spans.push((kv_start, ChatEvPoint::Chat(seat, 0), "0d kv"));
        spans.push((ChatEvPoint::Chat(seat, 0), ChatEvPoint::Chat(seat, 1), "0e compress+indexer"));
        spans.push((ChatEvPoint::Chat(seat, 1), ChatEvPoint::Chat(seat, 2), "0f sparse_attn"));
    }
    spans.push((ChatEvPoint::Chat(batch - 1, 2), ChatEvPoint::Main(10), "0g o proj"));
    spans.push((ChatEvPoint::Main(10), ChatEvPoint::Main(1), "0h hc post/pre+norm"));
    spans
}

/// Contain optional `DSX_EVPROF` collection errors after a completed decode step: logs/disables
/// profiling without ever aborting decode or poisoning handoff state.
#[cfg(test)]
pub(crate) fn finish_evprof_after_step<F, D>(
    evprof_on: bool,
    collect: F,
    disable: D,
) where
    F: FnOnce() -> Result<()>,
    D: FnOnce(&anyhow::Error),
{
    if !evprof_on {
        return;
    }
    if let Err(err) = collect() {
        disable(&err);
    }
}

/// True iff env var is set to a non-empty value other than `"0"`.
pub(crate) fn parse_env_flag(val: Option<&std::ffi::OsStr>) -> bool {
    val.is_some_and(|v| !v.is_empty() && v != "0")
}

pub(crate) fn env_flag_enabled(name: &str) -> bool {
    parse_env_flag(std::env::var_os(name).as_deref())
}

/// Decode state at a prompt boundary: enough to rewind there. Compressed KV and index-key caches are append-only,
/// so their row counters suffice; the window rings and the compressor's half groups are copied.
pub struct Snapshot {
    pub pos: usize,
    rings: Buf,
    states: Buf,
    counters: Vec<(usize, usize)>,
    engram_len: usize,
}

/// Per-layer geometry of the persistent KV state, taken from the runtime `Config` (no checkpoint-specific constants):
/// the window-ring bytes of every layer, the compressor carry bytes of the layers that own compressed state, and the
/// row widths of the compressed / index-key caches.
#[derive(Debug, Clone)]
pub struct StateGeometry {
    /// per layer: window ring, bf16 [window][head_dim]
    pub ring_bytes: usize,
    /// window rings: one per layer, then the loop adapter's per-pass rings (`--loop`)
    pub n_rings: usize,
    /// per layer: 0, or the compressor's kv + score carry groups (any ratio > 1)
    pub state_bytes: Vec<usize>,
    /// per layer: 0, or one compressed-cache row (bf16 [head_dim]) for the KV source layers
    pub comp_row_bytes: Vec<usize>,
    /// per layer: 0, or one index-key row (bf16 [idx_dim]) for the index-key owners
    pub idx_row_bytes: Vec<usize>,
}

impl StateGeometry {
    pub fn layers(&self) -> usize {
        self.state_bytes.len()
    }

    /// Bytes of a lightweight rewind state (window rings + compressor carry of every layer).
    pub fn rewind_bytes(&self) -> usize {
        self.ring_bytes * self.n_rings + self.state_bytes.iter().sum::<usize>()
    }

    pub fn state_total(&self) -> usize {
        self.state_bytes.iter().sum()
    }
}

/// A lightweight rewind point held in the host arena: every layer's window ring and compressor carry, the row
/// counters and the Engram history length. Compressed KV / index rows stay append-only on the device, so the counters
/// describe them. Prompt checkpoints and prefix anchors share this layout; only prompt checkpoints carry logits, and
/// those live in the session entry (not here).
pub struct HostRewindState {
    pub pos: usize,
    pub counters: Vec<(usize, usize)>,
    pub engram_len: usize,
    rings: Extent,
    states: Option<Extent>,
    payload_bytes: usize,
}

impl HostRewindState {
    pub(crate) fn from_parts(pos: usize, counters: Vec<(usize, usize)>, engram_len: usize, rings: Extent, states: Option<Extent>) -> Self {
        let payload_bytes = rings.len() + states.map_or(0, |s| s.len());
        Self { pos, counters, engram_len, rings, states, payload_bytes }
    }

    /// Arena bytes held by this rewind state (aligned extents).
    pub fn payload_bytes(&self) -> usize {
        self.payload_bytes
    }

    /// Return the extents to the arena (branch invalidation, checkpoint trimming, session eviction).
    pub fn free(&self, arena: &mut HostCacheArena) {
        arena.free(self.rings);
        if let Some(s) = self.states {
            arena.free(s);
        }
    }
}

/// A complete backing state of an independent conversation lineage, parked in the host arena.
///
/// Persistent sequence state (copied): `pos`, every layer's window ring, the used compressed-cache rows, the used
/// index-key rows, the compressor carry/state, `n_comp`, `n_idx`, the full Engram token history and the raw
/// next-token logits of the live state.
///
/// Not persistent, audited before this type was added:
///
/// * `seq_base` — a monotonic handoff sequence number for the CPU/aux worker protocol. It is never rewound on a
///   session switch (the worker only needs it to advance).
/// * adaptive expert state — expert residency, replacement state, decayed usage/hotness, adapt flags and placement.
///   These follow the machine and the current token stream, not a conversation.
/// * transient buffers, rebuilt by the next request: `images` / `img_rows`, `dpost`, `post_attn_done`,
///   `post_ffn_done`, `verify_t` / `vpass` / `vsnap` / `vrows`, scratch buffers, CUDA events and the candidate /
///   top-k / prefill scratch.
///
/// Only rows actually used (`n_comp`, `n_idx`) are copied: a `max_ctx`-sized cache of another session never rides
/// along.
pub struct ParkedState {
    pub pos: usize,
    pub counters: Vec<(usize, usize)>,
    pub engram: Vec<i64>,
    /// raw model logits after the parked sequence (hesitation penalties are applied to a sampling copy only)
    pub logits: Vec<f32>,
    rings: Extent,
    states: Option<Extent>,
    /// per layer: used compressed-cache rows (None when the layer owns no compressed cache)
    comp: Vec<Option<Extent>>,
    /// per layer: used index-key rows (None when the layer owns no index cache)
    idx: Vec<Option<Extent>>,
    payload_bytes: usize,
}

impl ParkedState {
    pub fn payload_bytes(&self) -> usize {
        self.payload_bytes
    }

    /// Return every extent to the arena.
    pub fn free(&self, arena: &mut HostCacheArena) {
        arena.free(self.rings);
        if let Some(s) = self.states {
            arena.free(s);
        }
        for e in self.comp.iter().chain(self.idx.iter()).flatten() {
            arena.free(*e);
        }
    }
}

fn align_up(n: usize, align: usize) -> usize {
    n.div_ceil(align) * align
}

impl GpuModel<'_> {
    fn ring_bytes(&self) -> usize {
        self.m.cfg.window * self.m.cfg.head_dim * 2
    }

    /// Cumulative compressor-state offsets per layer (`layers + 1` entries). Ratios differ per layer, so a single
    /// per-layer size would truncate or overrun the carry buffers of a model that is not ratio-2 everywhere.
    fn state_offsets(&self) -> Vec<usize> {
        let hd = self.m.cfg.head_dim;
        let mut offs = Vec::with_capacity(self.layers.len() + 1);
        offs.push(0);
        for (i, l) in self.layers.iter().enumerate() {
            let ratio = self.m.layers[i].ratio.max(1);
            let bytes = if l.comp_state.is_some() { 2 * ratio * hd * 4 } else { 0 };
            offs.push(offs[i] + bytes);
        }
        offs
    }

    fn state_bytes(&self) -> usize {
        self.state_offsets().last().copied().unwrap_or(0)
    }

    /// Persistent-state geometry of this model instance.
    pub fn state_geometry(&self) -> StateGeometry {
        let c = &self.m.cfg;
        let mut state_bytes = Vec::with_capacity(self.layers.len());
        let mut comp_row_bytes = Vec::with_capacity(self.layers.len());
        let mut idx_row_bytes = Vec::with_capacity(self.layers.len());
        for (i, l) in self.layers.iter().enumerate() {
            let ratio = self.m.layers[i].ratio.max(1);
            state_bytes.push(if l.comp_state.is_some() { 2 * ratio * c.head_dim * 4 } else { 0 });
            comp_row_bytes.push(if l.comp_cache.is_some() { crate::fp4_cache::layout().stride(c.head_dim, 16) } else { 0 });
            idx_row_bytes.push(if l.idx_cache.is_some() { crate::fp4_cache::layout().stride(c.idx_dim, 32) } else { 0 });
        }
        StateGeometry { ring_bytes: self.ring_bytes(), n_rings: self.layers.len() + self.loop_rings().len(), state_bytes, comp_row_bytes, idx_row_bytes }
    }

    /// Bytes a parked copy of the current sequence needs right now (used rows only, extents aligned).
    pub fn parked_state_bytes(&self) -> usize {
        let geo = self.state_geometry();
        let mut bytes = align_up(geo.ring_bytes * geo.n_rings, crate::hostcache::EXTENT_ALIGN);
        if geo.state_total() > 0 {
            bytes += align_up(geo.state_total(), crate::hostcache::EXTENT_ALIGN);
        }
        for (i, l) in self.layers.iter().enumerate() {
            if geo.comp_row_bytes[i] > 0 && l.n_comp > 0 {
                bytes += align_up(l.n_comp * geo.comp_row_bytes[i], crate::hostcache::EXTENT_ALIGN);
            }
            if geo.idx_row_bytes[i] > 0 && l.n_idx > 0 {
                bytes += align_up(l.n_idx * geo.idx_row_bytes[i], crate::hostcache::EXTENT_ALIGN);
            }
        }
        bytes
    }

    /// Heap bytes a parked copy keeps outside the arena: the full Engram history and the raw next-token logits.
    pub fn parked_heap_bytes(&self) -> usize {
        self.engram_hist.len() * std::mem::size_of::<i64>() + self.m.cfg.vocab * std::mem::size_of::<f32>()
    }

    /// Bytes of a lightweight rewind state (the same layout for prompt checkpoints and prefix anchors).
    pub fn rewind_state_bytes(&self) -> usize {
        let geo = self.state_geometry();
        let mut bytes = align_up(geo.ring_bytes * geo.n_rings, crate::hostcache::EXTENT_ALIGN);
        if geo.state_total() > 0 {
            bytes += align_up(geo.state_total(), crate::hostcache::EXTENT_ALIGN);
        }
        bytes
    }

    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    pub fn snapshot(&self) -> Result<Snapshot> {
        check_handoff_poison(self.is_handoff_poisoned())?;
        let rb = self.ring_bytes();
        let offs = self.state_offsets();
        let nl = self.layers.len();
        let rings = self.g.alloc(rb * (nl + self.loop_rings().len()))?;
        let states = self.g.alloc(self.state_bytes())?;
        for (i, l) in self.layers.iter().enumerate() {
            self.g.dtod(rings.ptr + (i * rb) as u64, l.window.ptr, rb)?;
            if let Some((k, s)) = &l.comp_state {
                let ratio = self.m.layers[i].ratio.max(1);
                let per = ratio * self.m.cfg.head_dim * 4;
                self.g.dtod(states.ptr + offs[i] as u64, k.ptr, per)?;
                self.g.dtod(states.ptr + (offs[i] + per) as u64, s.ptr, per)?;
            }
        }
        for (j, r) in self.loop_rings().iter().enumerate() {
            self.g.dtod(rings.ptr + ((nl + j) * rb) as u64, r.ptr, rb)?;
        }
        self.g.sync()?;
        Ok(Snapshot { pos: self.pos, rings, states, counters: self.layers.iter().map(|l| (l.n_comp, l.n_idx)).collect(), engram_len: self.engram_hist.len() })
    }

    /// The logits left by the last decode `step`: next-token logits after the cached generated tail. Prefill writes its
    /// boundary logits into `PrefillBufs`, so callers must use a saved prompt-boundary checkpoint for that case.
    pub fn read_logits(&self) -> Result<Vec<f32>> {
        check_handoff_poison(self.is_handoff_poisoned())?;
        self.g.download::<f32>(self.logits.ptr, self.m.cfg.vocab)
    }

    pub fn restore(&mut self, s: &Snapshot) -> Result<()> {
        check_handoff_poison(self.is_handoff_poisoned())?;
        self.state_replaced();
        let rb = self.ring_bytes();
        let offs = self.state_offsets();
        for (i, l) in self.layers.iter_mut().enumerate() {
            self.g.dtod(l.window.ptr, s.rings.ptr + (i * rb) as u64, rb)?;
            if let Some((k, st)) = &l.comp_state {
                let ratio = self.m.layers[i].ratio.max(1);
                let per = ratio * self.m.cfg.head_dim * 4;
                self.g.dtod(k.ptr, s.states.ptr + offs[i] as u64, per)?;
                self.g.dtod(st.ptr, s.states.ptr + (offs[i] + per) as u64, per)?;
            }
            (l.n_comp, l.n_idx) = s.counters[i];
            // the rewind point's rows are still in the caches: a seat never gives back rows below its position
            debug_assert!(l.comp_cache.as_ref().is_none_or(|c| l.n_comp * crate::fp4_cache::layout().stride(self.m.cfg.head_dim, 16) <= c.mapped()), "rewind point past the mapped rows");
            debug_assert!(l.idx_cache.as_ref().is_none_or(|c| l.n_idx * crate::fp4_cache::layout().stride(self.m.cfg.idx_dim, 32) <= c.mapped()), "rewind point past the mapped rows");
        }
        let nl = self.layers.len();
        for (j, r) in self.loop_rings().iter().enumerate() {
            self.g.dtod(r.ptr, s.rings.ptr + ((nl + j) * rb) as u64, rb)?;
        }
        self.engram_hist.truncate(s.engram_len);
        self.pos = s.pos;
        self.topk_k = 0;
        self.g.sync()
    }

    /// Copy the decode state into `s` (buffers reused): verify_spec's rewind point.
    fn snapshot_into(&self, s: &mut Snapshot) -> Result<()> {
        let rb = self.ring_bytes();
        let offs = self.state_offsets();
        for (i, l) in self.layers.iter().enumerate() {
            self.g.dtod(s.rings.ptr + (i * rb) as u64, l.window.ptr, rb)?;
            if let Some((k, st)) = &l.comp_state {
                let ratio = self.m.layers[i].ratio.max(1);
                let per = ratio * self.m.cfg.head_dim * 4;
                self.g.dtod(s.states.ptr + offs[i] as u64, k.ptr, per)?;
                self.g.dtod(s.states.ptr + (offs[i] + per) as u64, st.ptr, per)?;
            }
        }
        let nl = self.layers.len();
        for (j, r) in self.loop_rings().iter().enumerate() {
            self.g.dtod(s.rings.ptr + ((nl + j) * rb) as u64, r.ptr, rb)?;
        }
        s.counters = self.layers.iter().map(|l| (l.n_comp, l.n_idx)).collect();
        s.engram_len = self.engram_hist.len();
        s.pos = self.pos;
        Ok(())
    }

    /// Capture a lightweight rewind point into the host arena. All copies are enqueued on the engine stream and the
    /// stream is synchronized once before returning, so the arena bytes are safe to read/reuse afterwards (the
    /// park/restore boundary groups copies; there is no per-row or per-layer synchronization).
    pub fn capture_rewind(&self, arena: &mut HostCacheArena) -> Result<HostRewindState> {
        check_handoff_poison(self.is_handoff_poisoned())?;
        let geo = self.state_geometry();
        let ring_total = geo.ring_bytes * geo.n_rings;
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
        let offs = self.state_offsets();
        let ring_ptr = arena.extent_ptr(rings);
        let state_ptr = states.map(|s| arena.extent_ptr(s));
        let copy = (|| -> Result<()> {
            for (i, l) in self.layers.iter().enumerate() {
                self.g.dtoh_ptr(unsafe { ring_ptr.add(i * geo.ring_bytes) }, l.window.ptr, geo.ring_bytes)?;
                if let (Some((k, s)), Some(base)) = (&l.comp_state, state_ptr) {
                    let ratio = self.m.layers[i].ratio.max(1);
                    let per = ratio * self.m.cfg.head_dim * 4;
                    unsafe {
                        self.g.dtoh_ptr(base.add(offs[i]), k.ptr, per)?;
                        self.g.dtoh_ptr(base.add(offs[i] + per), s.ptr, per)?;
                    }
                }
            }
            for (j, r) in self.loop_rings().iter().enumerate() {
                self.g.dtoh_ptr(unsafe { ring_ptr.add((self.layers.len() + j) * geo.ring_bytes) }, r.ptr, geo.ring_bytes)?;
            }
            self.g.sync()
        })();
        if let Err(e) = copy {
            arena.free(rings);
            if let Some(s) = states {
                arena.free(s);
            }
            return Err(e);
        }
        let mut bytes = rings.len();
        if let Some(s) = states {
            bytes += s.len();
        }
        Ok(HostRewindState {
            pos: self.pos,
            counters: self.layers.iter().map(|l| (l.n_comp, l.n_idx)).collect(),
            engram_len: self.engram_hist.len(),
            rings,
            states,
            payload_bytes: bytes,
        })
    }

    /// Rewind to a host-backed checkpoint/anchor: restore window rings and compressor carry, reset the row counters
    /// and truncate the Engram history. Compressed and index rows below the counters stay as they are (append-only),
    /// and rows above them are rewritten by the replay that follows.
    pub fn restore_rewind(&mut self, arena: &HostCacheArena, s: &HostRewindState) -> Result<()> {
        check_handoff_poison(self.is_handoff_poisoned())?;
        self.state_replaced();
        let geo = self.state_geometry();
        let offs = self.state_offsets();
        let ring_ptr = arena.extent_ptr(s.rings) as *const u8;
        let state_ptr = s.states.map(|e| arena.extent_ptr(e) as *const u8);
        for (i, l) in self.layers.iter_mut().enumerate() {
            self.g.htod_ptr(l.window.ptr, unsafe { ring_ptr.add(i * geo.ring_bytes) }, geo.ring_bytes)?;
            if let (Some((k, st)), Some(base)) = (&l.comp_state, state_ptr) {
                let ratio = self.m.layers[i].ratio.max(1);
                let per = ratio * self.m.cfg.head_dim * 4;
                unsafe {
                    self.g.htod_ptr(k.ptr, base.add(offs[i]), per)?;
                    self.g.htod_ptr(st.ptr, base.add(offs[i] + per), per)?;
                }
            }
            (l.n_comp, l.n_idx) = s.counters[i];
        }
        let nl = self.layers.len();
        for (j, r) in self.loop_rings().iter().enumerate() {
            self.g.htod_ptr(r.ptr, unsafe { ring_ptr.add((nl + j) * geo.ring_bytes) }, geo.ring_bytes)?;
        }
        self.engram_hist.truncate(s.engram_len);
        self.pos = s.pos;
        self.topk_k = 0;
        self.g.sync()
    }

    /// Park the full backing state of the current sequence into the host arena (used rows only) together with the raw
    /// next-token logits and the full Engram history. One synchronization covers every copy.
    ///
    /// `logits` is supplied by the caller instead of being read from the device: prefill writes its boundary logits
    /// into `PrefillBufs`, so a request that ends before its first `step` would otherwise park stale decode logits.
    pub fn park_state(&self, arena: &mut HostCacheArena, logits: Vec<f32>) -> Result<ParkedState> {
        check_handoff_poison(self.is_handoff_poisoned())?;
        let geo = self.state_geometry();
        let layers = geo.layers();
        let ring_total = geo.ring_bytes * geo.n_rings;
        let state_total = geo.state_total();
        let mut bytes = 0usize;
        let cleanup = |arena: &mut HostCacheArena, rings: Extent, states: Option<Extent>, comp: Vec<Option<Extent>>, idx: Vec<Option<Extent>>| {
            arena.free(rings);
            if let Some(s) = states {
                arena.free(s);
            }
            for e in comp.iter().chain(idx.iter()).flatten() {
                arena.free(*e);
            }
        };
        let rings = match arena.allocate(ring_total) {
            Ok(e) => e,
            Err(e) => return Err(anyhow::anyhow!("{e}")),
        };
        bytes += rings.len();
        let states = if state_total > 0 {
            match arena.allocate(state_total) {
                Ok(e) => {
                    bytes += e.len();
                    Some(e)
                }
                Err(e) => {
                    cleanup(arena, rings, None, vec![], vec![]);
                    return Err(anyhow::anyhow!("{e}"));
                }
            }
        } else {
            None
        };
        let mut comp: Vec<Option<Extent>> = Vec::with_capacity(layers);
        let mut idx: Vec<Option<Extent>> = Vec::with_capacity(layers);
        for (i, l) in self.layers.iter().enumerate() {
            let comp_row = geo.comp_row_bytes[i];
            let idx_row = geo.idx_row_bytes[i];
            let c = if comp_row > 0 && l.n_comp > 0 {
                match arena.allocate(l.n_comp * comp_row) {
                    Ok(e) => {
                        bytes += e.len();
                        Some(e)
                    }
                    Err(e) => {
                        cleanup(arena, rings, states, comp, idx);
                        return Err(anyhow::anyhow!("{e}"));
                    }
                }
            } else {
                None
            };
            let x = if idx_row > 0 && l.n_idx > 0 {
                match arena.allocate(l.n_idx * idx_row) {
                    Ok(e) => {
                        bytes += e.len();
                        Some(e)
                    }
                    Err(e) => {
                        comp.push(c);
                        cleanup(arena, rings, states, comp, idx);
                        return Err(anyhow::anyhow!("{e}"));
                    }
                }
            } else {
                None
            };
            comp.push(c);
            idx.push(x);
        }
        let offs = self.state_offsets();
        let ring_ptr = arena.extent_ptr(rings);
        let state_ptr = states.map(|e| arena.extent_ptr(e));
        let copied = (|| -> Result<(Vec<f32>, Vec<i64>)> {
            let engram = self.engram_hist.clone();
            for (i, l) in self.layers.iter().enumerate() {
                self.g.dtoh_ptr(unsafe { ring_ptr.add(i * geo.ring_bytes) }, l.window.ptr, geo.ring_bytes)?;
                if let (Some((k, s)), Some(base)) = (&l.comp_state, state_ptr) {
                    let ratio = self.m.layers[i].ratio.max(1);
                    let per = ratio * self.m.cfg.head_dim * 4;
                    unsafe {
                        self.g.dtoh_ptr(base.add(offs[i]), k.ptr, per)?;
                        self.g.dtoh_ptr(base.add(offs[i] + per), s.ptr, per)?;
                    }
                }
                if let Some(e) = comp[i] {
                    self.g.dtoh_ptr(arena.extent_ptr(e), l.comp_cache.as_ref().expect("comp cache").ptr, l.n_comp * geo.comp_row_bytes[i])?;
                }
                if let Some(e) = idx[i] {
                    self.g.dtoh_ptr(arena.extent_ptr(e), l.idx_cache.as_ref().expect("index cache").ptr, l.n_idx * geo.idx_row_bytes[i])?;
                }
            }
            for (j, r) in self.loop_rings().iter().enumerate() {
                self.g.dtoh_ptr(unsafe { ring_ptr.add((self.layers.len() + j) * geo.ring_bytes) }, r.ptr, geo.ring_bytes)?;
            }
            self.g.sync()?;
            Ok((logits, engram))
        })();
        let (logits, engram) = match copied {
            Ok(v) => v,
            Err(e) => {
                cleanup(arena, rings, states, comp, idx);
                return Err(e);
            }
        };
        Ok(ParkedState {
            pos: self.pos,
            counters: self.layers.iter().map(|l| (l.n_comp, l.n_idx)).collect(),
            engram,
            logits,
            rings,
            states,
            comp,
            idx,
            payload_bytes: bytes,
        })
    }

    /// Restore a parked backing state: window rings, compressor carry, every used compressed/index row, the counters,
    /// the full Engram history, the position and the raw logits come back; the next prefill or decode continues from
    /// exactly where the session was parked.
    pub fn restore_state(&mut self, arena: &HostCacheArena, s: &ParkedState) -> Result<()> {
        check_handoff_poison(self.is_handoff_poisoned())?;
        self.state_replaced();
        let geo = self.state_geometry();
        let offs = self.state_offsets();
        anyhow::ensure!(s.counters.len() == self.layers.len(), "parked state has {} layers, model has {}", s.counters.len(), self.layers.len());
        self.map_seat(s.pos)?;
        let ring_ptr = arena.extent_ptr(s.rings) as *const u8;
        let state_ptr = s.states.map(|e| arena.extent_ptr(e) as *const u8);
        for (i, l) in self.layers.iter_mut().enumerate() {
            self.g.htod_ptr(l.window.ptr, unsafe { ring_ptr.add(i * geo.ring_bytes) }, geo.ring_bytes)?;
            if let (Some((k, st)), Some(base)) = (&l.comp_state, state_ptr) {
                let ratio = self.m.layers[i].ratio.max(1);
                let per = ratio * self.m.cfg.head_dim * 4;
                unsafe {
                    self.g.htod_ptr(k.ptr, base.add(offs[i]), per)?;
                    self.g.htod_ptr(st.ptr, base.add(offs[i] + per), per)?;
                }
            }
            let (n_comp, n_idx) = s.counters[i];
            if let (Some(e), Some(cache)) = (s.comp[i], l.comp_cache.as_ref()) {
                let len = n_comp * geo.comp_row_bytes[i];
                anyhow::ensure!(len <= e.len() && len <= cache.mapped(), "parked compressed rows exceed the cache");
                self.g.htod_ptr(cache.ptr, arena.extent_ptr(e) as *const u8, len)?;
            }
            if let (Some(e), Some(cache)) = (s.idx[i], l.idx_cache.as_ref()) {
                let len = n_idx * geo.idx_row_bytes[i];
                anyhow::ensure!(len <= e.len() && len <= cache.mapped(), "parked index rows exceed the cache");
                self.g.htod_ptr(cache.ptr, arena.extent_ptr(e) as *const u8, len)?;
            }
            l.n_comp = n_comp;
            l.n_idx = n_idx;
        }
        let nl = self.layers.len();
        for (j, r) in self.loop_rings().iter().enumerate() {
            self.g.htod_ptr(r.ptr, unsafe { ring_ptr.add((nl + j) * geo.ring_bytes) }, geo.ring_bytes)?;
        }
        self.engram_hist.clear();
        self.engram_hist.extend_from_slice(&s.engram);
        self.pos = s.pos;
        self.topk_k = 0;
        self.g.sync()
    }

    /// Speculative verify: like `verify` (logits after each of up to 8 tokens), but rewindable: `keep(k)` afterwards
    /// keeps the first k tokens' effects and drops the rest without another forward pass.
    pub fn verify_spec(&mut self, pb: &PrefillBufs, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        check_handoff_poison(self.is_handoff_poisoned())?;
        let c = &self.m.cfg;
        if self.vsnap.is_none() {
            let (rb, sb) = (self.ring_bytes(), self.state_bytes());
            let n = self.layers.len();
            self.vsnap = Some(Snapshot { pos: 0, rings: self.g.alloc(rb * n)?, states: self.g.alloc(sb * n)?, counters: vec![], engram_len: 0 });
            self.vrows = Some(self.g.alloc(n * 2 * crate::handoff::MAXT * c.head_dim * 4)?);
        }
        let mut snap = self.vsnap.take().unwrap();
        self.snapshot_into(&mut snap)?;
        self.vsnap = Some(snap);
        let p0 = self.pos;
        let r = self.verify(pb, tokens)?;
        self.vpass = Some((p0, tokens.len(), self.layers.iter().map(|l| (l.n_comp, l.n_idx)).collect()));
        Ok(r)
    }

    /// After verify_spec: keep the first `k` (1..=T) verified tokens. Rejected positions get their window slots back;
    /// compressed / index rows and the ratio-2 carry are recounted for the kept prefix.
    pub fn keep(&mut self, k: usize) -> Result<()> {
        let (p0, t, after) = self.vpass.take().expect("keep without verify_spec");
        anyhow::ensure!(k >= 1 && k <= t, "keep {k} of {t}");
        if k == t {
            return Ok(());
        }
        let c = &self.m.cfg;
        let (w, hd) = (c.window, c.head_dim);
        let snap = self.vsnap.as_ref().unwrap();
        let rows = self.vrows.as_ref().unwrap().ptr;
        let (rb, slot) = (self.ring_bytes(), hd * 2);
        // positions in [p0, p0 + k) that end a group of `ratio` (the compressed rows they add)
        let ends = |ratio: usize, n: usize| (p0..p0 + n).filter(|p| (p + 1) % ratio == 0).count();
        for (i, l) in self.layers.iter_mut().enumerate() {
            for p in p0 + k..p0 + t {
                let o = ((p % w) * slot) as u64;
                self.g.dtod(l.window.ptr + o, snap.rings.ptr + (i * rb) as u64 + o, slot)?;
            }
            let ratio = self.m.layers[i].ratio.max(1);
            let (b, a) = (snap.counters[i], after[i]);
            if a.0 > b.0 {
                l.n_comp = b.0 + ends(ratio, k);
            }
            if a.1 > b.1 {
                l.n_idx = b.1 + ends(ratio, k);
            }
            // ratio 2: the kept prefix ending on an even position leaves that position waiting in the carry
            if let Some((ks, ss)) = &l.comp_state {
                if ratio == 2 && a.0 > b.0 && (p0 + k - 1) % 2 == 0 {
                    let base = rows + (i * 2 * crate::handoff::MAXT * hd * 4) as u64;
                    let r = ((k - 1) * hd * 4) as u64;
                    self.g.dtod(ks.ptr, base + r, hd * 4)?;
                    self.g.dtod(ss.ptr, base + (crate::handoff::MAXT * hd * 4) as u64 + r, hd * 4)?;
                }
            }
        }
        self.engram_hist.truncate(snap.engram_len + k);
        self.pos = p0 + k;
        Ok(())
    }

    /// The live conversation state is being replaced or rewound from outside decode (a seat swap, a restore, an
    /// imported state or rewind point, an adopted prefix, a reset): whatever was derived from the old state is void,
    /// also when the new one stands at the same position. Moves the state generation and drops a verify pass that
    /// waits for its commit (its rows belonged to the old state).
    pub(crate) fn state_replaced(&mut self) {
        self.state_gen += 1;
        self.spec_pass = None;
    }

    /// Forget the sequence (caches are overwritten as positions are refilled; stale window slots are masked).
    pub fn reset(&mut self) {
        self.state_replaced();
        for l in self.layers.iter_mut() {
            l.n_comp = 0;
            l.n_idx = 0;
        }
        self.engram_hist.clear();
        self.pos = 0;
        self.topk_k = 0;
    }

    /// Logits after every token of `tokens` (one pass, decoder on every row): quality evaluation.
    pub fn eval_logits(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        check_handoff_poison(self.is_handoff_poisoned())?;
        let pb = self.take_prefill_bufs()?;
        if tokens.len() > pb.tmax {
            self.pb = Some(pb);
            anyhow::bail!("eval sequence longer than the prefill chunk");
        }
        let r = self.prefill_pass(&pb, tokens, true, true);
        self.pb = Some(pb);
        Ok(r?.unwrap())
    }

    /// Prefill `tokens` (continuing at self.pos) in chunks of at most `pb.tmax`; returns the last token's logits.
    /// Earlier chunks skip the decoder half, so the final chunk must cover the decoder cone (19 windows) unless the
    /// whole call fits in one chunk.
    pub fn prefill(&mut self, pb: &PrefillBufs, tokens: &[u32]) -> Result<Vec<f32>> {
        check_handoff_poison(self.is_handoff_poisoned())?;
        let cone = self.cone();
        let total = tokens.len();
        let mut s0 = 0;
        let mut logits = None;
        while s0 < total {
            let mut e = (s0 + pb.tmax).min(total);
            if e < total && total - e < cone {
                e = total.saturating_sub(cone).max(s0 + 1);
            }
            logits = self.prefill_chunk(pb, &tokens[s0..e], e == total)?;
            s0 = e;
        }
        logits.ok_or_else(|| anyhow::anyhow!("empty prompt"))
    }
}

impl GpuModel<'static> {
    /// Enable persistent Engram gather worker threads when `DSX_ENGRAM_PERSIST=1` and the model
    /// has Engram tables. Restricted to `GpuModel<'static>` so worker threads borrow `&'static Model`
    /// directly without any lifetime `transmute` (remaining sound even if a poisoned drop detaches
    /// a wedged worker).
    pub fn init_engram_persist(&mut self) -> Result<()> {
        if self.eng_gather.is_some()
            || self.m.engram.is_none()
            || !std::env::var("DSX_ENGRAM_PERSIST").is_ok_and(|v| v == "1")
        {
            return Ok(());
        }
        let eng_host = match self.eng_host.as_ref() {
            Some(h) => h,
            None => {
                self.eng_host = Some(std::sync::Arc::new(crate::gpu::HostBuf::new(4 << 20)?));
                self.eng_host.as_ref().expect("eng_host initialized")
            }
        };
        let out_ptr = eng_host.host_ptr() as *mut f32;
        let out_len = eng_host.bytes / std::mem::size_of::<f32>();
        // SAFETY: `self.m` is `&'static Model`; `eng_host` is 2 MiB-aligned pinned host memory of
        // `out_len` f32s; passing `Arc::clone(eng_host)` as `out_owner` keeps the pinned allocation
        // (and its CUDA registration) alive until the last worker drops `Arc<Shared>`, even after
        // a poisoned drop. Workers form only disjoint per-row `&mut [f32]` slices and `engram()`
        // reads only completed layers via raw ptr.
        self.eng_gather = Some(unsafe {
            crate::engram_gather::EngramGather::new_raw(
                self.m,
                out_ptr,
                out_len,
                std::sync::Arc::clone(eng_host) as std::sync::Arc<dyn Send + Sync>,
                self.prof.is_some(),
            )
        }?);
        eprintln!("engram: rows gathered by persistent threads (layer 1's first)");
        if self.eng_prefetch_step {
            let cap = self.eng_gather.as_ref().map_or(0, |eg| eg.capacity_tokens());
            eprintln!("engram: batched chat steps and verify passes prefetch on the same threads (up to {cap} rows a pass; DSX_ENGRAM_PREFETCH_STEP=0: per-pass threads)");
        }
        Ok(())
    }
}

/// The model's expert bytes for the tiering thread: from the arena when it holds them (read under its lock, so an
/// arena move on the engine thread waits), else the mapped file.
struct ModelExperts(&'static Model, Option<&'static crate::experts::Arena>);

impl crate::tier::ExpertBytes for ModelExperts {
    fn parts(&self, l: usize, e: usize) -> [&[u8]; 3] {
        let x = &self.0.layers[l].experts[e];
        [x.gate.bytes(), x.up.bytes(), x.down.bytes()]
    }

    fn read(&self, l: usize, e: usize, f: &mut dyn FnMut([&[u8]; 3])) {
        if !self.1.is_some_and(|a| a.read_locked(l, e, f)) {
            f(self.parts(l, e))
        }
    }
}

// Seed the first two visits at the normal early/late enqueue point.
// Thereafter the main stream stays one visit behind the aux queue.
fn aux_visits(n: usize, sliced: bool, completed: Option<usize>) -> std::ops::Range<usize> {
    match completed {
        None => 0..if sliced { n.min(2) } else { n },
        Some(i) if sliced && i + 2 < n => i + 2..i + 3,
        Some(_) => n..n,
    }
}

#[test]
fn auxiliary_queue_covers_each_visit_once() {
    for n in [0, 1, 2, 3, 40, 64] {
        for sliced in [false, true] {
            let mut queued = aux_visits(n, sliced, None).collect::<Vec<_>>();
            for i in 0..n {
                assert_eq!(queued.len(), if sliced { n.min(i + 2) } else { n });
                queued.extend(aux_visits(n, sliced, Some(i)));
            }
            assert_eq!(queued, (0..n).collect::<Vec<_>>());
        }
    }
}

/// Format the resolved numerics identity string embedded in `CacheContextFingerprint` (and persisted `ChatPool` state).
/// Includes per-GPU FMA/T16 switches and the resolved Q6_K T=1 numerical regime (`q6=legacy|fast|exact`,
/// `q6gu=exact|sep`, and optional `q6w16=1`), so changing `DSX_Q6_FAST`, `DSX_Q6_EXACT`, `DSX_FUSE2`, or `DSX_Q6_W16`
/// invalidates incompatible KV/logit caches.
#[cfg(test)]
pub(crate) fn format_numerics_ident(
    gpus: &[(i32, bool, (usize, usize))],
    q6_fast: bool,
    q6_exact: bool,
    fuse2: bool,
) -> String {
    format_numerics_ident_full(gpus, q6_fast, q6_exact, fuse2, false, false)
}

pub(crate) fn format_numerics_ident_full(
    gpus: &[(i32, bool, (usize, usize))],
    q6_fast: bool,
    q6_exact: bool,
    fuse2: bool,
    q6_w16: bool,
    bf16_index: bool,
) -> String {
    let mut parts: Vec<String> = gpus
        .iter()
        .map(|&(ordinal, nofma, (a, b))| format!("gpu{ordinal}:nofma={}:t16={a},{b}", nofma as u8))
        .collect();
    let q6 = if !q6_fast {
        "legacy"
    } else if q6_exact {
        "exact"
    } else {
        "fast"
    };
    let q6gu = if q6_fast && fuse2 { "exact" } else { "sep" };
    let idxbf16 = bf16_index as u8;
    if q6_fast && q6_w16 {
        parts.push(format!("q6={q6}:q6gu={q6gu}:q6w16=1:idxbf16={idxbf16}"));
    } else {
        parts.push(format!("q6={q6}:q6gu={q6gu}:idxbf16={idxbf16}"));
    }
    parts.join(";")
}

const HANDOFF_POISON_MSG: &str =
    "engine handoff desynchronized after earlier mid-step failure; restart required";

pub(crate) fn is_engine_handoff_poisoned(
    handoff_poisoned: bool,
    eng_gather: Option<&crate::engram_gather::EngramGather>,
) -> bool {
    handoff_poisoned || eng_gather.is_some_and(|eg| eg.is_poisoned())
}

pub(crate) fn check_handoff_poison(poisoned: bool) -> Result<()> {
    if poisoned {
        bail!("{HANDOFF_POISON_MSG}");
    }
    Ok(())
}

/// Guard for GPU context-health checks (`GpuModel::context_ok`): refuses immediately when poisoned
/// without calling `ctx_sync` on GPU0 or aux GPUs (which could block forever behind abandoned waits).
pub(crate) fn guard_context_ok<F: FnOnce() -> Result<()>>(poisoned: bool, sync: F) -> Result<()> {
    check_handoff_poison(poisoned)?;
    sync()
}

/// Guard for background tiering maintenance (`tier_idle`, `tier_step`): returns `Ok(false)`
/// immediately when poisoned without touching or synchronizing GPU0 or aux GPUs.
pub(crate) fn guard_tier_maintenance<F: FnOnce() -> Result<bool>>(poisoned: bool, work: F) -> Result<bool> {
    if poisoned {
        return Ok(false);
    }
    work()
}

pub(crate) fn finalize_handoff_step<T>(
    poisoned: &mut bool,
    published_any: bool,
    res: Result<T>,
) -> Result<T> {
    if res.is_err() && published_any {
        *poisoned = true;
    }
    res
}

/// Minimal swap-store interface shared by `GpuModel::tier_step` (via `LiveTierStore`) and
/// deterministic offline fault-injection unit tests.
trait TierSwapStore {
    fn has(&self, l: usize, e: usize) -> bool;
    fn is_pending(&self, l: usize, e: usize) -> bool;
    fn begin_swap(
        &mut self,
        victim: (usize, usize),
        new: (usize, usize),
        raw: [&[u8]; 3],
    ) -> std::result::Result<bool, crate::experts::SwapErr>;
    fn cancel_swap(&mut self, new: (usize, usize)) -> Result<bool>;
}

struct LiveTierStore<'a> {
    g: &'a Gpu,
    exp: &'a mut crate::experts::GpuExperts,
}

impl TierSwapStore for LiveTierStore<'_> {
    fn has(&self, l: usize, e: usize) -> bool {
        self.exp.has(l, e)
    }

    fn is_pending(&self, l: usize, e: usize) -> bool {
        self.exp.is_pending(l, e)
    }

    fn begin_swap(
        &mut self,
        victim: (usize, usize),
        new: (usize, usize),
        raw: [&[u8]; 3],
    ) -> std::result::Result<bool, crate::experts::SwapErr> {
        self.exp.begin_swap(self.g, victim, new, raw)
    }

    fn cancel_swap(&mut self, new: (usize, usize)) -> Result<bool> {
        self.exp.cancel_swap(self.g, new)
    }
}

struct TierMoveErr {
    err: anyhow::Error,
    fatal_poison: bool,
    evicted_any: bool,
}

/// Execute a single CPU -> GPU tier move with strict B5-R1 slot-quarantine and ownership
/// reconciliation semantics.
#[allow(clippy::too_many_arguments)]
fn run_tier_cpu_move(
    store: &mut impl TierSwapStore,
    tier: &crate::tier::Tier,
    pf: &crate::tier::Prefetch,
    slot: usize,
    ne: usize,
    new: (usize, usize),
    victim: (usize, usize),
    loc_victim: u8,
    raw: [&[u8]; 3],
    adapt_flags: &mut Vec<(usize, bool)>,
    tier_moves: &mut Vec<((usize, usize), usize)>,
) -> std::result::Result<bool, TierMoveErr> {
    let (l, e) = new;
    let (vl, ve) = victim;
    let r = store.begin_swap((vl, ve), (l, e), raw);
    // Whatever happened, a victim that left the table is the CPU's (an error may come after eviction).
    let evicted = !store.has(vl, ve);
    if evicted {
        adapt_flags.push((vl * ne + ve, true));
        tier.set_loc(vl, ve, loc_victim);
    }
    if store.is_pending(l, e) {
        tier_moves.push(((l, e), slot));
    }
    match r {
        Ok(v) => Ok(v),
        Err(se) => {
            let evicted_any = evicted || se.evicted_victim.is_some();
            let fatal_poison = se.fatal_poison || se.must_quarantine_source || evicted_any;
            // B5-R1: ONLY release the pinned prefetch slot if no side DMA quarantine is needed and
            // no fatal poison occurred; otherwise permanently quarantine the slot and stop tiering.
            if se.must_quarantine_source || fatal_poison {
                pf.quarantine(slot);
            } else if !store.is_pending(l, e) {
                pf.release(slot);
            }
            if fatal_poison {
                tier.poison();
            }
            Err(TierMoveErr {
                err: se.err.context("tier: move from the CPU"),
                fatal_poison,
                evicted_any,
            })
        }
    }
}

/// Execute a 2-GPU tier exchange with strict B5-R1 slot-quarantine and B4/B5-R2 cancellation
/// containment semantics.
#[allow(clippy::too_many_arguments)]
fn run_tier_exchange(
    from_store: &mut impl TierSwapStore,
    to_store: &mut impl TierSwapStore,
    tier: &crate::tier::Tier,
    pf: &crate::tier::Prefetch,
    slot: usize,
    ne: usize,
    new: (usize, usize),
    victim: (usize, usize),
    loc_new: u8,
    loc_victim: u8,
    raw: [&[u8]; 3],
    vraw: [&[u8]; 3],
    adapt_flags: &mut Vec<(usize, bool)>,
    tier_moves: &mut Vec<((usize, usize), usize)>,
) -> std::result::Result<bool, TierMoveErr> {
    let (l, e) = new;
    let (vl, ve) = victim;
    let r1 = to_store.begin_swap((vl, ve), (l, e), raw);
    let r2 = if matches!(r1, Ok(true)) {
        Some(from_store.begin_swap((l, e), (vl, ve), vraw))
    } else {
        None
    };
    let whole = matches!(r2, Some(Ok(true)));
    // Half an exchange: the copy into `to` must not land while (l, e) is still resident in `from`
    // (two GPUs would compute it); `cancel_swap` always removes its `Pending` entry before syncing.
    let mut cancel_err = None;
    if !whole && from_store.has(l, e) && to_store.is_pending(l, e) {
        if let Err(err) = to_store.cancel_swap((l, e)) {
            cancel_err = Some(err);
        }
    }
    let ev_to = !to_store.has(vl, ve);
    let ev_from = !from_store.has(l, e);
    if ev_to {
        adapt_flags.push((vl * ne + ve, true));
        tier.set_loc(vl, ve, loc_victim);
    }
    if ev_from {
        adapt_flags.push((l * ne + e, true));
        tier.set_loc(l, e, loc_new);
    }
    if to_store.is_pending(l, e) {
        tier_moves.push(((l, e), slot));
    }
    if from_store.is_pending(vl, ve) {
        tier_moves.push(((vl, ve), slot));
    }
    let (se1_quar, se1_fatal, se1_ev) = match &r1 {
        Err(se) => (se.must_quarantine_source, se.fatal_poison, se.evicted_victim.is_some()),
        _ => (false, false, false),
    };
    let (se2_quar, se2_fatal, se2_ev) = match &r2 {
        Some(Err(se)) => (se.must_quarantine_source, se.fatal_poison, se.evicted_victim.is_some()),
        _ => (false, false, false),
    };
    let swap_err = match (r1, r2) {
        (Err(se), _) => Some(se.err),
        (_, Some(Err(se))) => Some(se.err),
        (_, Some(Ok(false))) => Some(anyhow::anyhow!("the second half was refused")),
        _ => None,
    };
    let had_cancel_err = cancel_err.is_some();
    if let Some(err) = cancel_err.or(swap_err) {
        let evicted_any = ev_to || ev_from || se1_ev || se2_ev;
        let still_pending = to_store.is_pending(l, e)
            || from_store.is_pending(vl, ve)
            || tier_moves.iter().any(|m| m.1 == slot);
        let must_quarantine = had_cancel_err || se1_quar || se2_quar || still_pending;
        let fatal_poison = had_cancel_err || se1_fatal || se2_fatal || se1_quar || se2_quar || se1_ev || se2_ev;
        if must_quarantine || fatal_poison {
            pf.quarantine(slot);
        } else {
            pf.release(slot);
        }
        if fatal_poison {
            tier.poison();
        }
        return Err(TierMoveErr {
            err: err.context(format!("tier: exchange of ({l}, {e}) and ({vl}, {ve})")),
            fatal_poison,
            evicted_any,
        });
    }
    Ok(whole)
}

/// Fatal-containment wrapper backing `GpuModel::tier_step_logged`: benign no-ops return `Ok(false)`,
/// recoverable pre-eviction OOM disables foreground tiering cleanly, and any fatal CUDA / swap /
/// exchange / cancel / sync failure flushes `adapt_flags`, poisons the planner + engine, and propagates `Err`.
fn run_tier_step_logged(
    handoff_poisoned: &mut bool,
    tier_off: &mut bool,
    tier: Option<&crate::tier::Tier>,
    flush_adapt_flags: impl FnOnce(),
    step: impl FnOnce(&mut bool) -> Result<bool>,
) -> Result<bool> {
    if *handoff_poisoned {
        return Ok(false);
    }
    match step(handoff_poisoned) {
        Ok(v) => Ok(v),
        Err(e) => {
            flush_adapt_flags();
            *tier_off = true;
            if *handoff_poisoned || !crate::gpu::no_memory(&e) {
                eprintln!("tier: fatal run-time move error; poisoning engine: {e:#}");
                *handoff_poisoned = true;
                if let Some(t) = tier {
                    t.poison();
                }
                return Err(e);
            }
            eprintln!("tier: run-time moves off for this run: {e:#}");
            Ok(false)
        }
    }
}

/// Shared idle-slice containment used by `server::real::Real::idle` and `server::turns::Turns::idle`:
/// ensures any non-OOM failure from `tier_idle()` latches fatal poison so the engine loop exits cleanly.
pub(crate) fn contain_idle_tier_result(
    res: Result<bool>,
    mut poison_and_check: impl FnMut(bool) -> bool,
) -> bool {
    match res {
        Ok(more) => more,
        Err(e) => {
            let fatal = poison_and_check(!crate::gpu::no_memory(&e));
            tracing::error!(
                event = "tier",
                fatal,
                error = %format!("{e:#}"),
                "pause slice failed"
            );
            eprintln!("tier: pause slice failed: {e:#}");
            false
        }
    }
}

/// Pure helper mirroring `GpuModel::run_step_guarded`: pre-publish errors stay recoverable, while
/// any error during or after publication (including post-publish completion/sync) latches fatal poison.
#[cfg(test)]
fn run_step_phases<T>(
    poisoned: &mut bool,
    eg_poisoned: impl Fn() -> bool,
    enqueue: impl FnOnce(&mut bool) -> Result<()>,
    complete: impl FnOnce() -> Result<T>,
) -> Result<T> {
    check_handoff_poison(*poisoned || eg_poisoned())?;
    let mut published_any = false;
    let res = enqueue(&mut published_any).and_then(|()| {
        published_any = true;
        complete()
    });
    finalize_handoff_step(poisoned, published_any || eg_poisoned(), res)
}

/// Pure model of `adapt_step`'s multi-swap loop and `begin_swap`'s two-phase eviction protocol (B5):
/// verifies that partial swap failures (pre-eviction OR post-eviction) always flush `adapt_flags`
/// and never leave an expert missing from both GPU and CPU ownership.
#[cfg(test)]
fn run_adapt_swap_batch(
    gpu_resident: &mut [bool],
    on_cpu: &mut [bool],
    adapt_flags: &mut Vec<(usize, bool)>,
    poisoned: &mut bool,
    swaps: Vec<(usize, Result<bool>, bool)>, // (victim_idx, begin_swap_result, evicted_from_gpu)
) -> Result<usize> {
    let mut started = 0usize;
    let mut swap_err: Option<(anyhow::Error, bool)> = None;
    for (victim, result, evicted_from_gpu) in swaps {
        if evicted_from_gpu {
            gpu_resident[victim] = false;
            adapt_flags.push((victim, true));
        }
        match result {
            Ok(true) => started += 1,
            Ok(false) => break,
            Err(e) => {
                swap_err = Some((e, evicted_from_gpu));
                break;
            }
        }
    }
    if let Some((err, evicted)) = swap_err {
        for (idx, val) in adapt_flags.drain(..) {
            on_cpu[idx] = val;
        }
        if evicted || !crate::gpu::no_memory(&err) {
            *poisoned = true;
        }
        return Err(err);
    }
    for (idx, val) in adapt_flags.drain(..) {
        on_cpu[idx] = val;
    }
    Ok(started)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn fp4_cache_dispatch_keeps_dspark_tile_bf16() {
        // Use CUDA symbol names as handles to exercise the real loader offline.
        let k = main_kernels(Ok).unwrap();
        assert_eq!(k["sparse_attn_tile"], "sparse_attn_tile");
        let packed = std::env::var("DSX_FP4_CACHE").as_deref() != Ok("0");
        for name in ["prefill_indexer_score_bf16", "pf_packed_tc", "sparse_attn", "sparse_attn_tile", "indexer_score", "indexer_score_vec",
                     "indexer_compact", "indexer_compact_vec", "indexer_score_bf16", "indexer_score_bf16_parallel"] {
            let fp4 = format!("{name}_fp4");
            assert_eq!(k[name], name);
            assert_eq!(k[fp4.as_str()], fp4);
            assert_eq!(k[cache_reader(name)], if packed { fp4.as_str() } else { name });
        }
    }

    #[test]
    fn numerics_ident_distinguishes_q6_modes() {
        let gpus = [(0, false, (2, 1)), (1, false, (2, 1))];
        let legacy = format_numerics_ident(&gpus, false, false, true);
        let fast_sep = format_numerics_ident(&gpus, true, false, false);
        let fast_fused = format_numerics_ident(&gpus, true, false, true);
        let exact_sep = format_numerics_ident(&gpus, true, true, false);
        let exact_fused = format_numerics_ident(&gpus, true, true, true);

        let all = [&legacy, &fast_sep, &fast_fused, &exact_sep, &exact_fused];
        let unique: HashSet<&str> = all.iter().map(|s| s.as_str()).collect();
        assert_eq!(unique.len(), 5, "all 5 effective Q6 numerical regimes must produce distinct idents: {all:?}");

        // Toggling any of DSX_Q6_FAST, DSX_Q6_EXACT, or DSX_FUSE2 from default (true, false, true) changes ident.
        assert_ne!(fast_fused, legacy, "DSX_Q6_FAST=0 must change numerics_ident");
        assert_ne!(fast_fused, exact_fused, "DSX_Q6_EXACT=1 must change numerics_ident");
        assert_ne!(fast_fused, fast_sep, "DSX_FUSE2=0 must change numerics_ident");
        assert_ne!(exact_fused, exact_sep, "DSX_FUSE2=0 under DSX_Q6_EXACT=1 must change numerics_ident");

        // When DSX_Q6_FAST=0, Q6 kernels are legacy regardless of q6_exact/fuse2.
        assert_eq!(legacy, format_numerics_ident(&gpus, false, true, false));
        assert_eq!(legacy, format_numerics_ident(&gpus, false, false, false));
        assert!(fast_fused.contains("q6=fast:q6gu=exact"));
        assert!(exact_sep.contains("q6=exact:q6gu=sep"));
        assert!(legacy.contains("q6=legacy:q6gu=sep"));

        // DSX_Q6_W16=1 changes numerics_ident when DSX_Q6_FAST=1 (16-lane vs 32/8-lane reduction order),
        // and leaves legacy unchanged when DSX_Q6_FAST=0.
        let fast_w16 = format_numerics_ident_full(&gpus, true, false, true, true, false);
        let exact_w16 = format_numerics_ident_full(&gpus, true, true, true, true, false);
        let legacy_w16 = format_numerics_ident_full(&gpus, false, false, true, true, false);
        assert_ne!(fast_w16, fast_fused, "DSX_Q6_W16=1 must change numerics_ident under fast Q6");
        assert_ne!(exact_w16, exact_fused, "DSX_Q6_W16=1 must change numerics_ident under exact Q6");
        assert_ne!(fast_w16, exact_w16);
        assert_eq!(legacy_w16, legacy, "DSX_Q6_W16 must not change numerics_ident under legacy Q6");
        assert!(fast_w16.contains("q6=fast:q6gu=exact:q6w16=1:idxbf16=0"));

        // N3: resolved indexer_bf16 mode must produce distinct numerics_ident values.
        let fast_bf16_on = format_numerics_ident_full(&gpus, true, false, true, false, true);
        let fast_bf16_off = format_numerics_ident_full(&gpus, true, false, true, false, false);
        assert_ne!(fast_bf16_on, fast_bf16_off, "DSX_INDEXER_BF16 mode must change numerics_ident");
        assert!(fast_bf16_on.contains("idxbf16=1"));
        assert!(fast_bf16_off.contains("idxbf16=0"));
    }

    #[test]
    fn q6_w16_defaults_to_off() {
        assert!(!q6_w16_enabled(None));
        assert!(!q6_w16_enabled(Some("")));
        assert!(!q6_w16_enabled(Some("0")));
        assert!(!q6_w16_enabled(Some("false")));
        assert!(q6_w16_enabled(Some("1")));
        assert!(q6_w16_enabled(Some(" 1 ")));
    }

    #[test]
    fn wave4_freeze_env_defaults() {
        // DSX_HEAD_TILES defaults to ON (1), cleanly overridden by 0.
        assert!(head_tiles_enabled(None));
        assert!(head_tiles_enabled(Some("")));
        assert!(head_tiles_enabled(Some("1")));
        assert!(head_tiles_enabled(Some(" 1 ")));
        assert!(!head_tiles_enabled(Some("0")));
        assert!(!head_tiles_enabled(Some(" 0 ")));

        // DSX_ENGRAM_FAST defaults to OFF (0), cleanly opt-in via 1.
        assert!(!engram_fast_enabled(None));
        assert!(!engram_fast_enabled(Some("")));
        assert!(!engram_fast_enabled(Some("0")));
        assert!(!engram_fast_enabled(Some("false")));
        assert!(engram_fast_enabled(Some("1")));
        assert!(engram_fast_enabled(Some(" 1 ")));
    }

    #[test]
    fn handoff_poison_guard_blocks_after_mid_step_failure() {
        let mut poisoned = false;
        let mut seq_base = 0u32;
        let n_visits = 20u32;

        // Helper mimicking step_inner's check + publish + error/commit sequence.
        let run_step = |fail_at: Option<u32>, poisoned: &mut bool, seq_base: &mut u32| -> Result<Vec<u32>> {
            check_handoff_poison(*poisoned)?;
            let mut published_any = false;
            let mut published_seqs = Vec::new();
            let res: Result<()> = (|| {
                if fail_at == Some(0) {
                    bail!("context full before any publication");
                }
                for vi in 0..n_visits {
                    if fail_at == Some(vi + 1) {
                        bail!("engram wait timeout at layer {vi}");
                    }
                    published_any = true;
                    published_seqs.push(*seq_base + vi + 1);
                }
                *seq_base += n_visits;
                Ok(())
            })();
            finalize_handoff_step(poisoned, published_any, res)?;
            Ok(published_seqs)
        };

        // 1. Pre-publication failure (fail_at = 0) must NOT poison the engine.
        assert!(run_step(Some(0), &mut poisoned, &mut seq_base).is_err());
        assert!(!poisoned);
        assert_eq!(seq_base, 0);

        // 2. Normal step publishes seq 1..=20 and advances seq_base to 20.
        let seqs = run_step(None, &mut poisoned, &mut seq_base).unwrap();
        assert_eq!(seqs.len(), n_visits as usize);
        assert_eq!((seqs[0], *seqs.last().unwrap()), (1, 20));
        assert!(!poisoned);
        assert_eq!(seq_base, 20);

        // 3. Mid-step failure at layer 1 (after layer 0 already published seq 21) MUST poison.
        let err = run_step(Some(2), &mut poisoned, &mut seq_base).unwrap_err();
        assert!(err.to_string().contains("engram wait timeout"));
        assert!(poisoned, "mid-step failure after layer-0 publish must poison handoff");
        assert_eq!(seq_base, 20, "failed step did not advance seq_base");

        // 4. All subsequent steps must immediately bail instead of reusing seq 21!
        let err2 = run_step(None, &mut poisoned, &mut seq_base).unwrap_err();
        assert!(err2.to_string().contains("desynchronized"), "unexpected error: {err2:#}");
        assert!(poisoned);
        assert_eq!(seq_base, 20);
    }

    #[test]
    fn context_ok_and_tier_maintenance_skip_gpu_sync_when_poisoned() {
        let mut sync_calls = 0usize;
        // Healthy engine runs GPU sync and tier maintenance normally.
        guard_context_ok(false, || {
            sync_calls += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(sync_calls, 1);

        let mut tier_calls = 0usize;
        assert!(guard_tier_maintenance(false, || {
            tier_calls += 1;
            Ok(true)
        })
        .unwrap());
        assert_eq!(tier_calls, 1);

        // Poisoned engine MUST fail `context_ok` and skip `tier_idle`/`tier_step` WITHOUT ever
        // invoking GPU sync closures.
        let err = guard_context_ok(true, || {
            sync_calls += 1;
            Ok(())
        })
        .unwrap_err();
        assert!(err.to_string().contains("desynchronized"), "unexpected error: {err:#}");
        assert_eq!(sync_calls, 1, "context_ok must not sync GPUs when handoff_poisoned");

        let ran = guard_tier_maintenance(true, || {
            tier_calls += 1;
            Ok(true)
        })
        .unwrap();
        assert!(!ran, "tier maintenance must return Ok(false) when handoff_poisoned");
        assert_eq!(tier_calls, 1, "tier maintenance must not touch/sync GPUs when handoff_poisoned");
    }

    #[test]
    fn prefill_cpu_channel_poison_tracks_inflight_window() {
        use crate::handoff::{PrefillChan, PrefillJob};

        let chan = PrefillChan::default();
        let mut poisoned = false;

        // Helper mirroring `prefill_moe`'s `pre_inflight` tracking around `pre.submit` -> `pre.wait`.
        let run_prefill_layer = |chan: &PrefillChan,
                                 poisoned: &mut bool,
                                 fail_stage: Option<&str>|
         -> Result<()> {
            check_handoff_poison(*poisoned)?;
            let mut pre_inflight = false;
            let res = (|| -> Result<()> {
                if fail_stage == Some("before_submit") {
                    bail!("download x failed before submit");
                }
                let job = PrefillJob::default();
                pre_inflight = true;
                chan.submit(job);
                if fail_stage == Some("mid_flight") {
                    bail!("aux GPU sync failed while CPU prefill job in flight");
                }
                // Simulate CPU worker completing the job so `wait()` returns.
                assert_eq!(chan.state.load(std::sync::atomic::Ordering::Acquire), 1);
                chan.state.store(2, std::sync::atomic::Ordering::Release);
                let _done = chan.wait();
                pre_inflight = false;
                if fail_stage == Some("after_wait") {
                    bail!("htod failed after CPU job was already collected");
                }
                Ok(())
            })();
            finalize_handoff_step(poisoned, pre_inflight, res)
        };

        // 1. Failure before `pre.submit()` must NOT poison.
        assert!(run_prefill_layer(&chan, &mut poisoned, Some("before_submit")).is_err());
        assert!(!poisoned);
        assert_eq!(chan.state.load(std::sync::atomic::Ordering::Acquire), 0);

        // 2. Normal completion leaves channel idle and unpoisoned.
        run_prefill_layer(&chan, &mut poisoned, None).unwrap();
        assert!(!poisoned);
        assert_eq!(chan.state.load(std::sync::atomic::Ordering::Acquire), 0);

        // 3. Failure AFTER `pre.wait()` (channel already back to state 0) must NOT poison.
        assert!(run_prefill_layer(&chan, &mut poisoned, Some("after_wait")).is_err());
        assert!(!poisoned);
        assert_eq!(chan.state.load(std::sync::atomic::Ordering::Acquire), 0);

        // 4. Failure BETWEEN `pre.submit()` and `pre.wait()` MUST poison `handoff_poisoned`.
        let err = run_prefill_layer(&chan, &mut poisoned, Some("mid_flight")).unwrap_err();
        assert!(err.to_string().contains("aux GPU sync failed"));
        assert!(poisoned, "error while CPU prefill job is in flight must poison handoff");
        assert_eq!(chan.state.load(std::sync::atomic::Ordering::Acquire), 1);

        // 5. Subsequent call immediately bails without touching `PrefillChan`.
        let err2 = run_prefill_layer(&chan, &mut poisoned, None).unwrap_err();
        assert!(err2.to_string().contains("desynchronized"));
    }

    #[test]
    fn pre_publication_engram_poison_marks_engine_fatal() {
        use crate::engram_gather::{EngramGather, RowSource};
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::Duration;

        struct PanickingRows {
            armed: AtomicBool,
        }
        impl RowSource for PanickingRows {
            fn shape(&self) -> (usize, usize, usize) {
                (1, 2, 4)
            }
            fn hashes(&self, _hist: &[i64], _l: usize) -> Vec<u64> {
                vec![0, 1]
            }
            fn row_bytes(&self, _l: usize, _r: usize) -> &[u8] {
                &[]
            }
            fn row(&self, _l: usize, _r: usize, out: &mut [f32]) {
                if self.armed.load(Ordering::Acquire) {
                    panic!("simulated engram worker panic before route publication");
                }
                out.fill(1.0);
            }
        }

        let mut eg = EngramGather::with_source_timeout(
            Box::new(PanickingRows { armed: AtomicBool::new(true) }),
            false,
            &[0],
            Duration::from_millis(200),
        )
        .unwrap();
        let mut handoff_poisoned = false;
        let published_any = false;

        // Before the worker panics, the engine is healthy.
        assert!(!is_engine_handoff_poisoned(handoff_poisoned, Some(&eg)));

        // Trigger a pre-publication Engram gather failure (published_any == false):
        // publish() succeeds, then wait(0) observes the worker panic and poisons `eg`.
        eg.publish(&[1, 2, 3]).unwrap();
        let wait_res = eg.wait(0);
        assert!(wait_res.is_err(), "wait must fail when engram worker panics");
        assert!(eg.is_poisoned(), "engram gather must be permanently poisoned");

        // Even before `handoff_poisoned` is latched, `is_engine_handoff_poisoned` MUST report true!
        assert!(
            is_engine_handoff_poisoned(handoff_poisoned, Some(&eg)),
            "poisoned EngramGather with published_any == false must mark engine fatal immediately"
        );

        // Mirror `step_inner_body` + `step_inner` latching on `eg.wait` / `eg.publish` Err.
        if wait_res.is_err() && eg.is_poisoned() {
            handoff_poisoned = true;
        }
        let step_res = finalize_handoff_step(
            &mut handoff_poisoned,
            published_any || eg.is_poisoned(),
            wait_res,
        );
        assert!(step_res.is_err());
        assert!(handoff_poisoned, "handoff_poisoned must latch even when published_any == false");

        // Subsequent steps, context_ok, and tier maintenance must all refuse without touching GPUs.
        let poisoned_now = is_engine_handoff_poisoned(handoff_poisoned, Some(&eg));
        assert!(poisoned_now);
        assert!(check_handoff_poison(poisoned_now).is_err());
        let mut sync_calls = 0usize;
        assert!(guard_context_ok(poisoned_now, || {
            sync_calls += 1;
            Ok(())
        })
        .is_err());
        assert_eq!(sync_calls, 0);
        let mut tier_calls = 0usize;
        assert!(!guard_tier_maintenance(poisoned_now, || {
            tier_calls += 1;
            Ok(true)
        })
        .unwrap());
        assert_eq!(tier_calls, 0);
    }

    #[test]
    fn decode_indexer_and_reclaim_flag_defaults() {
        for old_gpu in [true, false] {
            for setting in [Some("0"), Some("invalid")] {
                assert!(!decode_bf16_enabled(setting, old_gpu));
            }
            for setting in [None, Some(""), Some("auto"), Some("1")] {
                assert_eq!(decode_bf16_enabled(setting, old_gpu), !old_gpu);
            }
        }
        for setting in [None, Some(""), Some("1"), Some("invalid")] {
            assert!(decode_compact_enabled(setting));
            assert!(decode_vec_enabled(setting));
            assert!(decode_parallel_tail_enabled(setting));
            assert!(decode_reclaim_prefill_enabled(setting));
        }
        assert!(!decode_compact_enabled(Some("0")));
        assert!(!decode_vec_enabled(Some("0")));
        assert!(!decode_parallel_tail_enabled(Some("0")));
        assert!(!decode_reclaim_prefill_enabled(Some("0")));
    }

    #[test]
    fn reclaim_prefill_requires_arena() {
        // B3: reclaim_prefill must be disabled when arena_gb <= 0.0 even when DSX_DECODE_RECLAIM_PREFILL=1/default
        // and adaptive swaps (DSX_ADAPT=8) would otherwise be on.
        assert!(!reclaim_prefill_eligible(None, 4096, 0, -1.5, 0.0, true, false));
        assert!(!reclaim_prefill_eligible(Some("1"), 4096, 0, -1.5, 0.0, true, false));
        assert!(!reclaim_prefill_eligible(Some("1"), 4096, 0, -1.5, -10.0, true, false));
        // Enabled when an actual RAM arena is present and env is default or "1".
        assert!(reclaim_prefill_eligible(None, 4096, 0, -1.5, 92.0, true, false));
        assert!(reclaim_prefill_eligible(Some("1"), 4096, 0, -1.5, 92.0, true, false));
        // Disabled when explicitly turned off or when prerequisites fail.
        assert!(!reclaim_prefill_eligible(Some("0"), 4096, 0, -1.5, 92.0, true, false));
        assert!(!reclaim_prefill_eligible(Some("1"), 0, 0, -1.5, 92.0, true, false));
        assert!(!reclaim_prefill_eligible(Some("1"), 4096, 1, -1.5, 92.0, true, false));
        assert!(!reclaim_prefill_eligible(Some("1"), 4096, 0, 10.0, 92.0, true, false));
        assert!(!reclaim_prefill_eligible(Some("1"), 4096, 0, -1.5, 92.0, false, false));
        assert!(!reclaim_prefill_eligible(Some("1"), 4096, 0, -1.5, 92.0, true, true));
    }

    #[test]
    fn post_publish_completion_failure_latches_fatal_poison() {
        // B4: pre-publish OOM stays recoverable; post-publish sync/argmax/D2H failure MUST latch poison.
        let mut poisoned = false;

        // 1. Pre-publish error (e.g. check_seat OOM) must NOT poison.
        let pre_err = run_step_phases(
            &mut poisoned,
            || false,
            |_pub| Err(crate::gpu::for_no_memory(anyhow::anyhow!("seat OOM"))),
            || Ok(42u32),
        );
        assert!(pre_err.is_err());
        assert!(!poisoned, "pre-publish OOM must stay recoverable");

        // 2. Normal step succeeds and stays unpoisoned.
        let tok = run_step_phases(
            &mut poisoned,
            || false,
            |pub_flag| {
                *pub_flag = true;
                Ok(())
            },
            || Ok(99u32),
        )
        .unwrap();
        assert_eq!(tok, 99);
        assert!(!poisoned);

        // 3. Post-publish async CUDA failure at self.g.sync()? (after enqueue returned Ok(()))
        // MUST latch fatal poison, even if enqueue did not set published_any (sync path).
        let post_err = run_step_phases(
            &mut poisoned,
            || false,
            |_pub_flag| Ok(()),
            || -> Result<u32> { anyhow::bail!("cuStreamSynchronize: illegal memory access") },
        );
        assert!(post_err.is_err());
        assert!(poisoned, "post-publish CUDA failure must latch handoff_poisoned");

        // 4. Subsequent steps are rejected immediately without touching GPU enqueue or completion.
        let touched = std::cell::Cell::new(false);
        let blocked = run_step_phases(
            &mut poisoned,
            || false,
            |_pub| {
                touched.set(true);
                Ok(())
            },
            || {
                touched.set(true);
                Ok(0u32)
            },
        );
        assert!(blocked.is_err());
        assert!(!touched.get(), "poisoned engine must reject subsequent steps immediately");
    }

    #[test]
    fn partial_adapt_swap_failure_never_orphans_expert_ownership() {
        // B5: swap #1 succeeds (evicting expert 0), swap #2 fails AFTER evicting expert 1 (repack error).
        // Both experts 0 and 1 must be marked CPU-owned before Err propagates, and fatal poison must latch.
        let mut gpu_res = [true, true, true, false];
        let mut on_cpu = [false, false, false, true];
        let mut flags = vec![];
        let mut poisoned = false;

        let res = run_adapt_swap_batch(
            &mut gpu_res,
            &mut on_cpu,
            &mut flags,
            &mut poisoned,
            vec![
                (0, Ok(true), true),
                (1, Err(anyhow::anyhow!("repack_on: CUDA error")), true),
            ],
        );
        assert!(res.is_err());
        assert!(flags.is_empty(), "adapt_flags must be flushed before returning Err");
        assert!(poisoned, "post-eviction CUDA error must latch fatal poison");
        for e in 0..4 {
            assert_ne!(
                gpu_res[e], on_cpu[e],
                "expert {e} ownership invariant broken: gpu={} cpu={}",
                gpu_res[e], on_cpu[e]
            );
        }
        assert!(on_cpu[0] && on_cpu[1] && !on_cpu[2]);

        // Case 2: swap #1 succeeds (evicts expert 0), swap #2 fails BEFORE eviction (e.g. staging validation).
        // Expert 0 must still be flushed to CPU-owned; expert 1 stays GPU-owned.
        let mut gpu_res2 = [true, true, false];
        let mut on_cpu2 = [false, false, true];
        let mut flags2 = vec![];
        let mut poisoned2 = false;
        let res2 = run_adapt_swap_batch(
            &mut gpu_res2,
            &mut on_cpu2,
            &mut flags2,
            &mut poisoned2,
            vec![
                (0, Ok(true), true),
                (1, Err(crate::gpu::for_no_memory(anyhow::anyhow!("staging OOM"))), false),
            ],
        );
        assert!(res2.is_err());
        assert!(flags2.is_empty());
        assert!(!poisoned2, "pre-eviction OOM does not need to poison");
        assert_eq!(gpu_res2, [false, true, false]);
        assert_eq!(on_cpu2, [true, false, true]);
    }

    #[test]
    fn tokp_window_validation_matches_device_allocation() {
        // N8: device tokp allocates TOKP_DEV_LEN=256 i32s (window + 2), so valid window is 1..=254.
        assert!(validate_tokp_window(0).is_err());
        assert!(validate_tokp_window(1).is_ok());
        assert!(validate_tokp_window(128).is_ok());
        assert!(validate_tokp_window(254).is_ok());
        assert!(validate_tokp_window(255).is_err());
        assert!(validate_tokp_window(1022).is_err());
        assert!(validate_tokp_window(1024).is_err());
        assert!(validate_tokp_window(usize::MAX).is_err());
    }

    #[derive(Default)]
    struct MockSwapOps {
        htod_calls: usize,
        fail_htod_at: Option<usize>,
        fail_htod_oom: bool,
        fail_repack_at: Option<usize>,
        repack_calls: usize,
        fail_side_sync: bool,
        side_sync_calls: usize,
        done_ready: bool,
    }

    impl crate::experts::SwapOps<usize> for MockSwapOps {
        fn record(&mut self, _e: usize, _side: bool) -> Result<()> { Ok(()) }
        fn wait(&mut self, _e: usize, _side: bool) -> Result<()> { Ok(()) }
        fn htod_side(&mut self, _dst: u64, _src: &[u8]) -> Result<()> {
            self.htod_calls += 1;
            if self.fail_htod_at == Some(self.htod_calls) {
                let err = anyhow::anyhow!("cuMemcpyHtoDAsync: injected failure");
                return Err(if self.fail_htod_oom { crate::gpu::for_no_memory(err) } else { err });
            }
            Ok(())
        }
        fn write_entry(&mut self, _l: usize, _e: usize, _sl: Option<&crate::experts::Slot>) -> Result<()> { Ok(()) }
        fn repack_side(&mut self, _ty: crate::gguf::GType, _src: u64, _dst: u64, _rows: usize, _k: usize) -> Result<()> {
            self.repack_calls += 1;
            if self.fail_repack_at == Some(self.repack_calls) {
                anyhow::bail!("repack_on: injected failure");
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
        fn done(&mut self, _e: usize) -> Result<bool> { Ok(self.done_ready) }
    }

    struct TestTierStore {
        slots: std::collections::HashMap<(usize, usize), crate::experts::Slot>,
        machine: crate::experts::SwapMachine<usize>,
        ops: MockSwapOps,
    }

    impl TestTierStore {
        fn new(residents: &[(usize, usize)], ops: MockSwapOps) -> Self {
            let slots = residents
                .iter()
                .enumerate()
                .map(|(i, &(l, e))| {
                    let base = 0x1000 + (i as u64) * 256;
                    ((l, e), crate::experts::Slot { gate: base, up: base + 64, down: base + 128, gu: crate::gguf::GType::Q2_0, dn: crate::gguf::GType::Q2_0 })
                })
                .collect();
            Self {
                slots,
                machine: crate::experts::SwapMachine::new(vec![(0x8000, 256, 1)], 0),
                ops,
            }
        }
    }

    impl TierSwapStore for TestTierStore {
        fn has(&self, l: usize, e: usize) -> bool { self.slots.contains_key(&(l, e)) }
        fn is_pending(&self, l: usize, e: usize) -> bool { self.machine.is_pending(l, e) }
        fn begin_swap(
            &mut self,
            victim: (usize, usize),
            new: (usize, usize),
            raw: [&[u8]; 3],
        ) -> std::result::Result<bool, crate::experts::SwapErr> {
            self.machine.begin_swap(&mut self.slots, &mut self.ops, 16, 16, victim, new, raw)
        }
        fn cancel_swap(&mut self, new: (usize, usize)) -> Result<bool> {
            self.machine.cancel_swap(&mut self.ops, new)
        }
    }

    fn make_tier_with_prefetch(ne: usize, n_slots: usize) -> (crate::tier::Tier, Vec<u8>) {
        let tier = crate::tier::Tier::new(1, ne);
        let mut mem = vec![0u8; n_slots * 256];
        let pf = crate::tier::Prefetch::new(mem.as_mut_ptr(), 256, n_slots);
        tier.set_prefetch(pf);
        (tier, mem)
    }

    #[test]
    fn b5_r1_tier_cpu_move_quarantines_slot_and_poisons_when_side_sync_fails() {
        let (tier, _mem) = make_tier_with_prefetch(4, 1);
        let pf = tier.prefetch().unwrap();
        let mv = crate::tier::Move { new: (0, 2), store: 0, victim: (0, 0), from: None };
        let s = pf.claim_for_test().unwrap();
        assert!(pf.fill(s, mv, [&[1u8; 8], &[2u8; 8], &[3u8; 8]], None));
        let (slot, _) = pf.take(false).unwrap();
        let raw = pf.parts(slot).unwrap();

        let mut store = TestTierStore::new(
            &[(0, 0)],
            MockSwapOps { fail_htod_at: Some(2), fail_side_sync: true, ..Default::default() },
        );
        let mut adapt_flags = vec![];
        let mut tier_moves = vec![];
        let err = run_tier_cpu_move(
            &mut store,
            &tier,
            pf,
            slot,
            4,
            mv.new,
            mv.victim,
            crate::tier::LOC_ARENA,
            raw,
            &mut adapt_flags,
            &mut tier_moves,
        )
        .unwrap_err();

        assert!(err.fatal_poison, "failed side_sync after DMA submission must latch fatal poison");
        assert_eq!(store.ops.side_sync_calls, 1);
        assert!(pf.is_quarantined(slot), "pinned prefetch slot must be quarantined, NOT released");
        assert!(pf.is_poisoned(), "prefetch pool must be poisoned");
        assert!(tier.is_stopped(), "background tier planner must be stopped");
        assert!(pf.claim_for_test().is_none(), "background planner must never reclaim quarantined slot");
        assert!(store.machine.is_side_dirty());
        assert_eq!(store.machine.swap_room(), 0);
    }

    #[test]
    fn b5_r1_tier_cpu_move_releases_slot_when_pre_eviction_oom_syncs_cleanly() {
        let (tier, _mem) = make_tier_with_prefetch(4, 1);
        let pf = tier.prefetch().unwrap();
        let mv = crate::tier::Move { new: (0, 2), store: 0, victim: (0, 0), from: None };
        let s = pf.claim_for_test().unwrap();
        assert!(pf.fill(s, mv, [&[1u8; 8], &[2u8; 8], &[3u8; 8]], None));
        let (slot, _) = pf.take(false).unwrap();
        let raw = pf.parts(slot).unwrap();

        let mut store = TestTierStore::new(
            &[(0, 0)],
            MockSwapOps { fail_htod_at: Some(2), fail_htod_oom: true, fail_side_sync: false, ..Default::default() },
        );
        let mut adapt_flags = vec![];
        let mut tier_moves = vec![];
        let err = run_tier_cpu_move(
            &mut store,
            &tier,
            pf,
            slot,
            4,
            mv.new,
            mv.victim,
            crate::tier::LOC_ARENA,
            raw,
            &mut adapt_flags,
            &mut tier_moves,
        )
        .unwrap_err();

        assert!(!err.fatal_poison, "clean pre-eviction OOM with verified side_sync stays recoverable");
        assert!(!err.evicted_any);
        assert_eq!(store.ops.side_sync_calls, 1);
        assert!(!pf.is_quarantined(slot), "verified side_sync allows releasing the pinned slot");
        assert!(!tier.is_stopped());
        assert_eq!(pf.claim_for_test(), Some(slot), "released slot is cleanly reusable");
        assert!(store.has(0, 0));
        assert!(adapt_flags.is_empty());
    }

    #[test]
    fn b5_r1_tier_cpu_move_post_eviction_repack_failure_quarantines_reconciles_and_poisons() {
        let (tier, _mem) = make_tier_with_prefetch(4, 1);
        tier.set_loc(0, 0, crate::tier::LOC_GPU);
        let pf = tier.prefetch().unwrap();
        let mv = crate::tier::Move { new: (0, 2), store: 0, victim: (0, 0), from: None };
        let s = pf.claim_for_test().unwrap();
        assert!(pf.fill(s, mv, [&[1u8; 8], &[2u8; 8], &[3u8; 8]], None));
        let (slot, _) = pf.take(false).unwrap();
        let raw = pf.parts(slot).unwrap();

        // Fail on repack #2 AFTER victim eviction, even though cleanup side_sync() succeeds.
        let mut store = TestTierStore::new(
            &[(0, 0)],
            MockSwapOps { fail_repack_at: Some(2), fail_side_sync: false, ..Default::default() },
        );
        let mut adapt_flags = vec![];
        let mut tier_moves = vec![];
        let err = run_tier_cpu_move(
            &mut store,
            &tier,
            pf,
            slot,
            4,
            mv.new,
            mv.victim,
            crate::tier::LOC_ARENA,
            raw,
            &mut adapt_flags,
            &mut tier_moves,
        )
        .unwrap_err();

        assert!(err.evicted_any);
        assert!(err.fatal_poison, "post-eviction repack failure must latch fatal poison");
        assert!(!store.has(0, 0));
        assert_eq!(adapt_flags, vec![(0, true)], "evicted victim must be handed to CPU");
        assert_eq!(tier.loc(0), crate::tier::LOC_ARENA);
        assert!(pf.is_quarantined(slot), "post-eviction failure must quarantine pinned slot");
        assert!(tier.is_stopped());
    }

    #[test]
    fn b4_b5_r2_failed_cancel_swap_removes_pending_blocks_commit_and_poisons() {
        let (tier, _mem) = make_tier_with_prefetch(4, 1);
        tier.set_loc(0, 0, crate::tier::LOC_GPU);
        tier.set_loc(0, 1, crate::tier::LOC_GPU + 1);
        let pf = tier.prefetch().unwrap();
        let mv = crate::tier::Move { new: (0, 1), store: 0, victim: (0, 0), from: Some(1) };
        let s = pf.claim_for_test().unwrap();
        assert!(pf.fill(s, mv, [&[1u8; 8], &[2u8; 8], &[3u8; 8]], Some([&[4u8; 8], &[5u8; 8], &[6u8; 8]])));
        let (slot, _) = pf.take(false).unwrap();
        let raw = pf.parts(slot).unwrap();
        let vraw = pf.victim_parts(slot).unwrap();

        // Leg 1 (`to_store`) succeeds; Leg 2 (`from_store`) fails pre-eviction (so (0,1) remains on
        // `from_store`); `to_store.cancel_swap((0,1))` hits a `side_sync()` error.
        let mut to_store = TestTierStore::new(
            &[(0, 0)],
            MockSwapOps { fail_side_sync: true, done_ready: true, ..Default::default() },
        );
        let mut from_store = TestTierStore::new(
            &[(0, 1)],
            MockSwapOps { fail_htod_at: Some(1), ..Default::default() },
        );
        let mut adapt_flags = vec![];
        let mut tier_moves = vec![];
        let err = run_tier_exchange(
            &mut from_store,
            &mut to_store,
            &tier,
            pf,
            slot,
            4,
            mv.new,
            mv.victim,
            crate::tier::LOC_ARENA,
            crate::tier::LOC_ARENA,
            raw,
            vraw,
            &mut adapt_flags,
            &mut tier_moves,
        )
        .unwrap_err();

        assert!(err.fatal_poison, "failed cancel_swap must latch fatal poison");
        assert!(!to_store.is_pending(0, 1), "cancel_swap must remove Pending even on side_sync error");
        assert!(from_store.has(0, 1), "source GPU still owns (0, 1)");
        assert!(!to_store.has(0, 1), "target GPU must NOT own (0, 1)");
        assert!(!to_store.has(0, 0), "evicted victim (0, 0) left target GPU");
        assert_eq!(adapt_flags, vec![(0, true)], "evicted victim (0, 0) must be handed to CPU");
        assert!(pf.is_quarantined(slot), "failed cancel_swap must quarantine pinned slot");
        assert!(tier.is_stopped());

        // Even if side_sync later recovers, commit_ready_detailed must NEVER commit (0, 1) to `to_store`.
        to_store.ops.fail_side_sync = false;
        let cr = to_store.machine.commit_ready_detailed(&mut to_store.slots, &mut to_store.ops, false);
        assert!(cr.committed.is_empty());
        assert!(cr.err.is_some());
        assert!(!to_store.has(0, 1), "duplicate expert on both GPUs must be impossible");
    }

    #[test]
    fn b4_b5_r2_tier_step_logged_and_idle_contain_fatal_errors_and_preserve_benign_noops() {
        // 1. Benign no-op (e.g. prefetch not ready / no move needed / slot busy) stays non-fatal.
        let (tier, _mem) = make_tier_with_prefetch(4, 1);
        let mut poisoned = false;
        let mut tier_off = false;
        let mut flushed = false;
        let noop = run_tier_step_logged(&mut poisoned, &mut tier_off, Some(&tier), || flushed = true, |_| Ok(false)).unwrap();
        assert!(!noop);
        assert!(!poisoned);
        assert!(!tier_off);
        assert!(!flushed);
        assert!(!tier.is_stopped());

        // 2. Recoverable pre-eviction OOM disables foreground tiering cleanly without poisoning.
        let oom_res = run_tier_step_logged(
            &mut poisoned,
            &mut tier_off,
            Some(&tier),
            || flushed = true,
            |_| Err(crate::gpu::for_no_memory(anyhow::anyhow!("staging OOM"))),
        )
        .unwrap();
        assert!(!oom_res);
        assert!(flushed, "adapt_flags must be flushed even on recoverable tier error");
        assert!(tier_off);
        assert!(!poisoned);
        assert!(!tier.is_stopped());

        // 3. Post-eviction OOM (where tier_step already latched poisoned) MUST NOT be swallowed!
        let mut poisoned_post = false;
        let mut tier_off_post = false;
        let mut flushed_post = false;
        let post_err = run_tier_step_logged(
            &mut poisoned_post,
            &mut tier_off_post,
            Some(&tier),
            || flushed_post = true,
            |p| {
                *p = true; // simulates tier_step latching poison on post-eviction error
                Err(crate::gpu::for_no_memory(anyhow::anyhow!("post-eviction OOM")))
            },
        );
        assert!(post_err.is_err(), "already-poisoned tier_step error must propagate");
        assert!(flushed_post);
        assert!(poisoned_post);
        assert!(tier.is_stopped());

        // 4. Real CUDA / swap / cancel / sync failure in tier_step_logged poisons and propagates Err.
        let (tier2, _mem2) = make_tier_with_prefetch(4, 1);
        let mut p2 = false;
        let mut off2 = false;
        let mut f2 = false;
        let cuda_err = run_tier_step_logged(
            &mut p2,
            &mut off2,
            Some(&tier2),
            || f2 = true,
            |_| anyhow::bail!("cuStreamSynchronize: illegal memory access"),
        );
        assert!(cuda_err.is_err(), "fatal CUDA tier error must propagate to run_step_guarded / idle");
        assert!(f2);
        assert!(p2);
        assert!(off2);
        assert!(tier2.is_stopped());

        // 5. Idle containment (`Real::idle` / `Turns::idle`): benign Ok preserves non-fatal state;
        // fatal commit/tier error latches poison so `Engine::is_fatal()` exits non-zero cleanly.
        let mut idle_poisoned = false;
        assert!(contain_idle_tier_result(Ok(true), |should| {
            if should { idle_poisoned = true; }
            idle_poisoned
        }));
        assert!(!idle_poisoned);
        assert!(!contain_idle_tier_result(Ok(false), |should| {
            if should { idle_poisoned = true; }
            idle_poisoned
        }));
        assert!(!idle_poisoned);

        let more = contain_idle_tier_result(
            Err(anyhow::anyhow!("commit_ready: cuStreamSynchronize failed")),
            |should| {
                if should { idle_poisoned = true; }
                idle_poisoned
            },
        );
        assert!(!more, "fatal idle error must stop idle loop");
        assert!(idle_poisoned, "fatal idle error must latch Engine::is_fatal()");
    }
}

// Two tokens of staging, further bounded by the free slots on each store.
fn pass_budget(base: usize, k: usize, scale: bool) -> (usize, usize) {
    let tokens = if scale { k.min(crate::handoff::MAXT) } else { k.min(1) };
    (base.saturating_mul(tokens.min(2)), tokens.saturating_sub(1))
}

#[test]
fn useful_tokens_bound_swaps_and_decay() {
    assert_eq!(pass_budget(4, 0, true), (0, 0));
    assert_eq!(pass_budget(4, 1, true), (4, 0));
    assert_eq!(pass_budget(4, 2, true), (8, 1));
    assert_eq!(pass_budget(4, 8, true), (8, 7));
    assert_eq!(pass_budget(4, 8, false), (4, 0));
    assert_eq!(pass_budget(usize::MAX, 4, true), (usize::MAX, 3));
    let score = [std::sync::atomic::AtomicU32::new(8f32.to_bits())];
    let (_, extra) = pass_budget(4, 3, true);
    crate::handoff::decay_scores(&score, 0.5);
    crate::handoff::decay_scores(&score, 0.5f32.powi(extra as i32));
    assert_eq!(score[0].load(std::sync::atomic::Ordering::Relaxed), 1f32.to_bits());
}
