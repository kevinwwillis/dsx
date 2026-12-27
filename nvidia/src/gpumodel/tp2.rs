//! Symmetric head split. All KV storage remains on the main rank.
//! GGUF slicing adapted from Wave 2 (89ed418), without mirrors or a split head.
use super::*;
use crate::gpu::{OwnedEvent, check};
use crate::handoff::MAXT;
use anyhow::ensure;
use cudarc::driver::sys as cu;
#[derive(Debug)]
pub(super) struct NoPlacement;
impl std::fmt::Display for NoPlacement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(
            "TP2 placement needs room for shards, scratch and a resident async peer expert store",
        )
    }
}
impl std::error::Error for NoPlacement {}

// Only a typed allocation failure may request an automatic retry. Keep
// the driver error in the chain for explicit TP2 and never hide CUDA faults.
pub(super) fn placement_failure(e: anyhow::Error) -> anyhow::Error {
    if crate::gpu::no_memory(&e) {
        e.context(NoPlacement)
    } else {
        e
    }
}

type Kernels = HashMap<&'static str, Kernel>;
const D: usize = 5120;
const HD: usize = 512;
const H: usize = 32;
const Q: usize = 1280;
const GROUP: usize = 1024;
const R: usize = 4096;
const W: usize = 128;
const K: usize = 512;
pub(super) fn validate(m: &Model) -> Result<()> {
    let c = &m.cfg;
    ensure!(
        (
            c.dim, c.n_heads, c.head_dim, c.q_lora, c.o_groups, c.o_lora, c.window, c.idx_topk,
            c.hc
        ) == (D, H * 2, HD, Q, 8, GROUP, W, K, 4),
        "TP2 needs the 1214 attention geometry"
    );
    let valid = |w: &Mat, r, k| w.ty == GType::Q6K && !w.act_fp8 && (w.rows, w.cols) == (r, k);
    for l in &m.layers {
        ensure!(
            valid(&l.q_b, 2 * H * HD, Q)
                && valid(&l.o_a, 2 * R, R)
                && valid(&l.o_b, D, 2 * R)
                && l.sinks.len() == 2 * H
                && l.ratio <= 2,
            "TP2 incompatible attention weights at layer {}",
            l.id
        );
    }
    Ok(())
}

fn partition(rows: usize, cols: usize, rank: usize, columns: bool) -> (usize, usize, usize) {
    if columns {
        (rows, cols / 2, 0)
    } else {
        (rows / 2, cols, rank * rows / 2)
    }
}

fn half(bytes: &[u8], rank: usize) -> &[u8] {
    let n = bytes.len() / 2;
    &bytes[rank * n..(rank + 1) * n]
}

// Slice the GGUF source before unpacking. A column cut is per row, on a
// 256-element block boundary. No transient full-device matrix is allocated.
pub(super) fn shard(g: &Gpu, w: &Mat, rank: usize, columns: bool) -> Result<DMat> {
    use rayon::prelude::*;
    let (rows, k, first) = partition(w.rows, w.cols, rank, columns);
    ensure!(
        w.ty == GType::Q6K && k % 256 == 0 && rank < 2,
        "invalid Q6_K shard"
    );
    let (mut lo, mut hi, mut sc, mut ds) = (
        vec![0u8; rows * k / 2],
        vec![0u8; rows * k / 4],
        vec![0i8; rows * k / 16],
        vec![0u16; rows * k / 256],
    );
    lo.par_chunks_mut(k / 2)
        .zip(hi.par_chunks_mut(k / 4))
        .zip(sc.par_chunks_mut(k / 16))
        .zip(ds.par_chunks_mut(k / 256))
        .enumerate()
        .for_each(|(r, (((lo, hi), sc), ds))| {
            let raw = w.row(first + r);
            crate::q6::from_q6k_row(if columns { half(raw, rank) } else { raw }, lo, hi, sc, ds);
        });
    Ok(DMat {
        buf: g.upload(&lo)?,
        scale: None,
        ty: w.ty,
        rows,
        cols: k,
        act_fp8: false,
        q8r: false,
        q6: Some((g.upload(&hi)?, g.upload(&sc)?, g.upload(&ds)?)),
    })
}

fn mode(flag: Option<&str>, p2p: Option<&str>) -> Result<(bool, bool)> {
    Ok(match flag.map(str::trim) {
        Some("0") => (false, false),
        Some("1") => (true, true),
        None => (p2p == Some("1"), false),
        _ => bail!("DSX_NVLINK_TP2 must be 0 or 1"),
    })
}
pub(super) fn tag(on: bool) -> &'static str {
    if on { ":nvlink_tp2=1" } else { "" }
}

// Match the bus IDs, not CUDA ordinals (CUDA_VISIBLE_DEVICES can reorder them).
fn nv4(a: &Gpu, b: &Gpu) -> Result<bool> {
    use cu::CUdevice_P2PAttribute::*;
    for (x, y) in [(a, b), (b, a)] {
        for (attr, want) in [
            (CU_DEVICE_P2P_ATTRIBUTE_PERFORMANCE_RANK, 0),
            (CU_DEVICE_P2P_ATTRIBUTE_NATIVE_ATOMIC_SUPPORTED, 1),
        ] {
            let mut v = 0;
            unsafe {
                check(
                    cu::cuDeviceGetP2PAttribute(&mut v, attr, x.ordinal, y.ordinal),
                    "TP2 peer attributes",
                )?;
            }
            if v != want {
                return Ok(false);
            }
        }
    }
    let smi = |args: &[&str]| -> Result<String> {
        let o = std::process::Command::new("nvidia-smi")
            .args(args)
            .output()?;
        ensure!(o.status.success(), "topology query failed");
        Ok(String::from_utf8(o.stdout)?)
    };
    let ids = smi(&["--query-gpu=index,pci.bus_id", "--format=csv,noheader"])?;
    let index = |g: &Gpu| -> Result<String> {
        let bus = g.pci_bus_id().to_ascii_lowercase();
        ensure!(!bus.is_empty());
        ids.lines()
            .filter_map(|l| l.split_once(','))
            .find(|(_, b)| b.trim().to_ascii_lowercase().ends_with(&bus))
            .map(|(i, _)| format!("GPU{}", i.trim()))
            .context("missing PCI bus")
    };
    let (x, y) = (index(a)?, index(b)?);
    topology_nv4(&smi(&["topo", "-m"])?, &x, &y)
}

fn topology_nv4(raw: &str, x: &str, y: &str) -> Result<bool> {
    // nvidia-smi can underline the header even when stdout is a pipe.
    let mut topo = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.next_if_eq(&'[').is_some() {
            chars
                .find(|c| ('@'..='~').contains(c))
                .context("incomplete topology CSI")?;
        } else {
            topo.push(c);
        }
    }
    let mut lines = topo.lines().filter(|l| !l.trim().is_empty());
    let col = lines
        .next()
        .context("empty topology")?
        .split_whitespace()
        .position(|s| s == y)
        .context("missing peer")?;
    Ok(lines.any(|l| {
        let mut w = l.split_whitespace();
        w.next() == Some(x) && w.nth(col) == Some("NV4")
    }))
}

pub(super) fn peer(
    g: &Gpu,
    m: &Model,
    probe: &[GpuInfo],
    gb: f64,
    draft: usize,
) -> Result<Option<Gpu>> {
    let (on, required) = mode(
        std::env::var("DSX_NVLINK_TP2").ok().as_deref(),
        std::env::var("DSX_NVLINK_P2P").ok().as_deref(),
    )?;
    if !on {
        return Ok(None);
    }
    let attempt = (|| -> Result<Gpu> {
        validate(m)?;
        ensure!(
            m.layers.len() == 40
                && probe.len() == 2
                && gb != 0.
                && draft == 0
                && crate::looped::Loop::get().is_none()
                && std::env::var_os("DSX_SYNC_MOE").is_none()
                && std::env::var_os("DSX_SKIP_EXPERTS").is_none(),
            "TP2 requires 40 layers, one aux GPU, async experts, no loop or DSpark"
        );
        let a = Gpu::new(
            probe
                .iter()
                .find(|p| p.ordinal != g.ordinal)
                .context("no peer")?
                .ordinal,
        )?;
        ensure!(
            nv4(g, &a)? && nvlink::connect(g, &a)?,
            "TP2 requires NV4 + bidirectional peer access"
        );
        Ok(a)
    })();
    g.bind();
    match attempt {
        Err(e) if !required => {
            eprintln!("TP2 inactive: {e:#}");
            Ok(None)
        }
        r => r.map(Some),
    }
}

pub(super) struct Weights {
    pub qb: DMat,
    pub oa: DMat,
    pub ob: DMat,
    sinks: Buf,
}
#[derive(Clone, Copy, Default)]
pub(super) struct Seat {
    win: u64,
    wi: u64,
    cache: u64,
    keys: usize,
    pos: i32,
}

struct Stream {
    ctx: cu::CUcontext,
    raw: cu::CUstream,
}
impl Drop for Stream {
    fn drop(&mut self) {
        unsafe {
            let mut prev = std::ptr::null_mut();
            cu::cuCtxGetCurrent(&mut prev);
            cu::cuCtxSetCurrent(self.ctx);
            cu::cuStreamDestroy_v2(self.raw);
            cu::cuCtxSetCurrent(prev);
        }
    }
}
impl Stream {
    fn new(g: &Gpu) -> Result<Self> {
        g.bind();
        let (mut low, mut high, mut raw) = (0, 0, std::ptr::null_mut());
        unsafe {
            check(
                cu::cuCtxGetStreamPriorityRange(&mut low, &mut high),
                "TP priority",
            )?;
            check(
                cu::cuStreamCreateWithPriority(&mut raw, 1, high),
                "TP stream",
            )?;
        }
        Ok(Self { ctx: g.ctx, raw })
    }
    fn with(&self, g: &mut Gpu, main: &Gpu, f: impl FnOnce(&Gpu) -> Result<()>) -> Result<()> {
        g.bind();
        let old = std::mem::replace(&mut g.stream, self.raw);
        let r = g.set_blas_stream(self.raw).and_then(|()| f(g));
        g.stream = old;
        let r2 = g.set_blas_stream(old);
        main.bind();
        r.and(r2)
    }
}

pub(super) const PEER_PREFILL_MIN_N: usize = 1024;
pub(super) const PEER_PREFILL_DEFAULT_SUB: usize = 2048;
pub(super) const PEER_PREFILL_MIN_AUX_EXPERTS: usize = 512 << 20;
// Largest single-rank FP16 weight tile: max(qb 16384x1280, oa_group 1024x4096, ob 5120x4096) * 2 B = 40 MiB.
pub(super) const PEER_PREFILL_W16_BYTES: usize = {
    let qb = H * HD * Q;
    let oa = GROUP * R;
    let ob = D * R;
    let m = if qb > oa { qb } else { oa };
    (if m > ob { m } else { ob }) * 2
};
// Per-row aux scratch for one sub-chunk: qr + q (reused as attn_out) + r + a + act16 + pos + winidx + compidx.
pub(super) const PEER_PREFILL_ROW_BYTES: usize =
    Q * 4 + H * HD * 4 + R * 4 + D * 4 + R * 2 + 4 + W * 4 + K * 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PrefillPeerMode {
    Off,
    Auto,
    On,
}

impl PrefillPeerMode {
    fn label(self) -> &'static str {
        match self {
            Self::Off => "0",
            Self::Auto => "auto",
            Self::On => "1",
        }
    }
}

fn parse_prefill_peer_mode(raw: Option<&str>) -> Result<PrefillPeerMode> {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        None | Some("" | "auto") => Ok(PrefillPeerMode::Auto),
        Some("1") => Ok(PrefillPeerMode::On),
        Some("0") => Ok(PrefillPeerMode::Off),
        Some(other) => bail!("DSX_PREFILL_PEER_ATTENTION must be auto, 1, or 0 (got {other:?})"),
    }
}

fn tp_weights_bytes(n_layers: usize) -> usize {
    let q6 = |rows: usize, cols: usize| rows * GType::Q6K.row_bytes(cols);
    n_layers * (q6(H * HD, Q) + q6(R, R) + q6(D, R) + H * 4)
}

fn prefill_peer_sub_chunk(prefill_chunk: usize) -> usize {
    if prefill_chunk < PEER_PREFILL_MIN_N {
        0
    } else {
        prefill_chunk.min(PEER_PREFILL_DEFAULT_SUB)
    }
}

fn prefill_peer_wins_bytes(wins_max_n: usize) -> usize {
    (W + wins_max_n) * HD * 2
}

fn prefill_peer_bytes(sub_chunk: usize, wins_max_n: usize) -> usize {
    sub_chunk
        .saturating_mul(PEER_PREFILL_ROW_BYTES)
        .saturating_add(PEER_PREFILL_W16_BYTES)
        .saturating_add(prefill_peer_wins_bytes(wins_max_n))
}

fn prefill_peer_budget_ok(
    free_bytes: usize,
    tp_weights: usize,
    aux_pre: usize,
    reserve_bytes: usize,
    scratch_bytes: usize,
    min_expert_bytes: usize,
) -> bool {
    let needed = tp_weights
        .saturating_add(aux_pre)
        .saturating_add(reserve_bytes)
        .saturating_add(scratch_bytes)
        .saturating_add(min_expert_bytes);
    free_bytes >= needed
}

fn peer_sub_chunks(n: usize, sub: usize) -> Vec<(usize, usize)> {
    if n == 0 || sub == 0 {
        return vec![];
    }
    (0..n)
        .step_by(sub)
        .map(|s0| (s0, sub.min(n - s0)))
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn peer_prefill_gate(
    has_peer: bool,
    li: usize,
    cand_layer: usize,
    r0: usize,
    n: usize,
    wins_max_n: usize,
    verify_t: usize,
    has_lora: bool,
) -> bool {
    has_peer
        && li <= cand_layer
        && r0 == 0
        && n >= PEER_PREFILL_MIN_N
        && n <= wins_max_n
        && verify_t == 0
        && !has_lora
}

fn peer_copy_raw(
    dst: u64,
    dst_ctx: cu::CUcontext,
    src: u64,
    src_ctx: cu::CUcontext,
    bytes: usize,
    stream: cu::CUstream,
    what: &str,
) -> Result<()> {
    unsafe {
        check(
            cu::cuMemcpyPeerAsync(dst, dst_ctx, src, src_ctx, bytes, stream),
            what,
        )
    }
}

// A wait on a never-recorded CUDA event is a no-op. Advance these
// phases only after successfully submitting the corresponding operations.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Phase {
    Ready(Option<usize>),
    Projecting(usize),
    Published(usize),
}
impl Phase {
    fn previous(self, li: usize) -> Result<Option<usize>> {
        let Self::Ready(prev) = self else {
            bail!("TP2 MoE event not recorded")
        };
        ensure!(
            li == prev.map_or(0, |p| (p + 1) % 40),
            "out-of-order TP2 layer"
        );
        Ok(prev)
    }
    fn moe(self, li: usize) -> Result<usize> {
        ensure!(self == Self::Published(li), "TP2 result not recorded");
        Ok(li)
    }
}

struct PeerPrefill {
    qr: Buf,
    q: Buf,
    r: Buf,
    a: Buf,
    act16: Buf,
    w16: Buf,
    pos: Buf,
    winidx: Buf,
    compidx: Buf,
    wins: Buf,
    attn_tc: crate::attn::SparseAttnTc,
    sub_chunk: usize,
    wins_max_n: usize,
    ev_main_ready: OwnedEvent,
    ev_main_copied: OwnedEvent,
    ev_aux_done: OwnedEvent,
}

impl PeerPrefill {
    fn try_new(
        main: &Gpu,
        aux: &Gpu,
        m: &Model,
        prefill_chunk: usize,
        aux_gb: f64,
    ) -> Result<Option<Self>> {
        let mode = parse_prefill_peer_mode(std::env::var("DSX_PREFILL_PEER_ATTENTION").ok().as_deref())?;
        if mode == PrefillPeerMode::Off {
            eprintln!("TP2 prefill peer attention: OFF (DSX_PREFILL_PEER_ATTENTION=0)");
            return Ok(None);
        }
        let sub_chunk = prefill_peer_sub_chunk(prefill_chunk);
        if sub_chunk == 0 {
            eprintln!(
                "TP2 prefill peer attention: OFF (prefill_chunk={prefill_chunk} < min_n={PEER_PREFILL_MIN_N})"
            );
            return Ok(None);
        }
        if aux.arch < 80 {
            eprintln!(
                "TP2 prefill peer attention: OFF (aux GPU{} SM{} < 80; tensor-core attention required)",
                aux.ordinal, aux.arch
            );
            return Ok(None);
        }
        let wins_max_n = prefill_chunk;
        let scratch = prefill_peer_bytes(sub_chunk, wins_max_n);
        let tp_w = tp_weights_bytes(m.layers.len());
        let aux_pre = prefill::aux_prefill_bytes(&m.cfg, prefill_chunk, true);
        let reserve = if aux_gb < 0.0 {
            (-aux_gb * 1e9) as usize
        } else {
            0
        };
        aux.bind();
        let (free, _) = aux.mem_info()?;
        if !prefill_peer_budget_ok(
            free,
            tp_w,
            aux_pre,
            reserve,
            scratch,
            PEER_PREFILL_MIN_AUX_EXPERTS,
        ) {
            let need = tp_w
                .saturating_add(aux_pre)
                .saturating_add(reserve)
                .saturating_add(scratch)
                .saturating_add(PEER_PREFILL_MIN_AUX_EXPERTS);
            eprintln!(
                "TP2 prefill peer attention: OFF (insufficient aux VRAM headroom: free={:.0} MiB < need={:.0} MiB, scratch={:.1} MiB)",
                free as f64 / (1u64 << 20) as f64,
                need as f64 / (1u64 << 20) as f64,
                scratch as f64 / (1u64 << 20) as f64,
            );
            main.bind();
            return Ok(None);
        }
        let _l = crate::memledger::label("TP2 prefill peer attention scratch (aux GPU)");
        let packed = crate::fp4_cache::layout().packed();
        let attn_tc = crate::attn::SparseAttnTc::with_cache(aux, packed)?;
        let peer = Self {
            qr: aux.alloc(sub_chunk * Q * 4)?,
            q: aux.alloc(sub_chunk * H * HD * 4)?,
            r: aux.alloc(sub_chunk * R * 4)?,
            a: aux.alloc(sub_chunk * D * 4)?,
            act16: aux.alloc(sub_chunk * R * 2)?,
            w16: aux.alloc(PEER_PREFILL_W16_BYTES)?,
            pos: aux.alloc(sub_chunk * 4)?,
            winidx: aux.alloc(sub_chunk * W * 4)?,
            compidx: aux.alloc(sub_chunk * K * 4)?,
            wins: aux.alloc(prefill_peer_wins_bytes(wins_max_n))?,
            attn_tc,
            sub_chunk,
            wins_max_n,
            ev_aux_done: aux.owned_event()?,
            ev_main_ready: {
                main.bind();
                main.owned_event()?
            },
            ev_main_copied: {
                main.bind();
                main.owned_event()?
            },
        };
        main.bind();
        eprintln!(
            "TP2 prefill peer attention: ON (mode={}, sub_chunk={sub_chunk}, wins_max={wins_max_n}, min_n={PEER_PREFILL_MIN_N}, aux_scratch={:.1} MiB, fp4_cache={packed})",
            mode.label(),
            scratch as f64 / (1u64 << 20) as f64,
        );
        Ok(Some(peer))
    }
}

pub(super) struct Tp {
    main_ctx: cu::CUcontext,
    pub layers: Vec<Weights>,
    stream: Stream,
    qr: nvlink::Slot,
    idx: nvlink::Slot,
    out: nvlink::Slot,
    q: Buf,
    r: Buf,
    a: Buf,
    part: Buf,
    ci: Buf,
    freq: [Buf; 2],
    k: Kernels,
    events: Vec<(OwnedEvent, OwnedEvent)>,
    phase: Cell<Phase>,
    peer_prefill: Option<PeerPrefill>,
}
impl Drop for Tp {
    fn drop(&mut self) {
        // PeerAsync pulls are submitted by main. A failed prefill may
        // still be reading the auxiliary planes or peer scratch at model destruction.
        crate::gpu::drop_after_peer_sync(self.main_ctx, self.peer_prefill.take());
        crate::gpu::drop_after_peer_sync(self.main_ctx, std::mem::take(&mut self.layers));
    }
}
impl Tp {
    pub(super) fn new(
        g: &Gpu,
        a: &Gpu,
        m: &Model,
        prefill_chunk: usize,
        aux_gb: f64,
    ) -> Result<Self> {
        let qr = nvlink::Slot::new(g, a, MAXT * Q * 4)?;
        let idx = nvlink::Slot::new(g, a, MAXT * K * 4)?;
        let out = nvlink::Slot::new(a, g, MAXT * D * 4)?;
        a.bind();
        let events = (0..m.layers.len())
            .map(|_| Ok((a.owned_event()?, a.owned_event()?)))
            .collect::<Result<_>>()?;
        let alloc = |n| a.alloc(n * 4);
        let peer_prefill = PeerPrefill::try_new(g, a, m, prefill_chunk, aux_gb)?;
        a.bind();
        Ok(Self {
            main_ctx: g.ctx,
            layers: vec![],
            stream: Stream::new(a)?,
            qr,
            idx,
            out,
            q: alloc(MAXT * H * HD)?,
            r: alloc(MAXT * R)?,
            a: alloc(MAXT * D)?,
            ci: alloc(MAXT * K)?,
            // Each seat merges before the next seat writes these partials.
            part: alloc(ATTN_SPLITS * H * (HD + 2))?,
            freq: [a.upload(&m.ropes.0.freqs)?, a.upload(&m.ropes.1.freqs)?],
            k: main_kernels(|name| a.kernel(name))?,
            events,
            phase: Cell::new(Phase::Ready(None)),
            peer_prefill,
        })
    }
    pub(super) fn add(&mut self, g: &Gpu, q: &Mat, a: &Mat, b: &Mat, sinks: &[f32]) -> Result<()> {
        g.bind();
        self.layers.push(Weights {
            qb: shard(g, q, 1, false)?,
            oa: shard(g, a, 1, false)?,
            ob: shard(g, b, 1, true)?,
            sinks: g.upload(&sinks[H..])?,
        });
        Ok(())
    }
}
#[derive(Clone, Copy)]
struct Mode {
    fast: bool,
    exact: bool,
    multi: bool,
    w16: bool,
}
struct Device<'a> {
    g: &'a Gpu,
    k: &'a Kernels,
    mode: Mode,
}
impl Device<'_> {
    fn mv(
        &self,
        w: &DMat,
        x: u64,
        y: u64,
        n: usize,
        grouped: bool,
        round_bf16: bool,
    ) -> Result<()> {
        self.mv_planes(
            w.planes(0).0,
            w.rows,
            w.cols,
            x,
            if grouped { H * HD } else { w.cols },
            y,
            w.rows,
            n,
            grouped,
            round_bf16,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn mv_planes(
        &self,
        [lo, hi, sc, d]: [u64; 4],
        rows: usize,
        cols: usize,
        x: u64,
        ldx: usize,
        y: u64,
        ldy: usize,
        n: usize,
        grouped: bool,
        round_bf16: bool,
    ) -> Result<()> {
        let (name, block) = if n > 1 && self.mode.multi {
            (
                match n {
                    2 => "gemv_q6m2",
                    3..=4 => "gemv_q6m4",
                    _ => "gemv_q6m8",
                },
                4,
            )
        } else if n == 1 && self.mode.fast && self.mode.w16 && (cols == Q || grouped) {
            (
                match (round_bf16, self.mode.exact) {
                    (true, true) => "gemv_q6_w16x2_bf_exact",
                    (true, false) => "gemv_q6_w16x2_bf",
                    (false, true) => "gemv_q6_w16x2_exact",
                    (false, false) => "gemv_q6_w16x2",
                },
                16,
            )
        } else if n == 1 && self.mode.fast {
            let name = match (round_bf16, self.mode.exact) {
                (true, true) => "gemv_q6_w32x2_bf_exact",
                (true, false) => "gemv_q6_w32x2_bf",
                (false, true) => "gemv_q6_w32x2_exact",
                (false, false) => "gemv_q6_w32x2",
            };
            (name, 8)
        } else if GpuModel::q6_s8(rows, cols) {
            ("gemv_q6s8", 64)
        } else {
            ("gemv_q6g4", 16)
        };
        let (rpg, stride) = if grouped { (GROUP, R) } else { (rows, 0) };
        self.g.launch(
            self.k[name],
            (rows.div_ceil(block) as u32, 1, 1),
            128,
            0,
            &[
                Arg::P(lo),
                Arg::P(x),
                Arg::P(y),
                Arg::I(rows as i32),
                Arg::I(cols as i32),
                Arg::I(n as i32),
                Arg::I(ldx as i32),
                Arg::I(ldy as i32),
                Arg::P(hi),
                Arg::P(sc),
                Arg::P(d),
                Arg::I(rpg as i32),
                Arg::I(stride as i32),
            ],
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn finish(
        &self,
        seats: &[Seat],
        ci: u64,
        q: u64,
        r: u64,
        a: u64,
        part: u64,
        freq: u64,
        rd: usize,
        sinks: u64,
        oa: &DMat,
        ob: &DMat,
        mut timed: impl FnMut(usize),
    ) -> Result<()> {
        use Arg::{F, I, P};
        for (i, s) in seats.iter().enumerate() {
            let row = q + (i * H * HD * 4) as u64;
            self.g.launch(
                self.k["rope"],
                (1, 1, 1),
                256,
                0,
                &[
                    P(row),
                    P(freq),
                    I(H as i32),
                    I(HD as i32),
                    I(rd as i32),
                    I((H * HD) as i32),
                    I(s.pos),
                    I(0),
                ],
            )?;
            let tiles = (W + s.keys).div_ceil(32);
            self.g.launch(
                self.k[cache_reader("sparse_attn_tile")],
                (1, (H / 16) as u32, tiles as u32),
                256,
                0,
                &[
                    P(row),
                    P(s.win),
                    P(s.wi),
                    I(W as i32),
                    P(s.cache),
                    P(ci + (i * K * 4) as u64),
                    I(s.keys as i32),
                    P(part),
                    I(H as i32),
                    I(HD as i32),
                    F(1. / (HD as f32).sqrt()),
                ],
            )?;
            timed(i);
            self.g.launch(
                self.k["sparse_attn_merge_rf"],
                (1, H as u32, 1),
                256,
                0,
                &[
                    P(part),
                    I(tiles as i32),
                    P(sinks),
                    P(row),
                    I(H as i32),
                    I(HD as i32),
                    P(freq),
                    I(rd as i32),
                    I(s.pos),
                ],
            )?;
        }
        let n = seats.len();
        let bf = n == 1 && self.mode.fast;
        self.mv(oa, q, r, n, true, bf)?;
        if !bf {
            self.g.launch(
                self.k["round_bf16"],
                ((n * R / 256) as u32, 1, 1),
                256,
                0,
                &[P(r), I((n * R) as i32)],
            )?;
        }
        self.mv(ob, r, a, n, false, false)
    }
}

// Shared exact single-rank attention pipeline: q_b -> RoPE -> SparseAttnTc -> inv RoPE -> fake_fp8 -> o_a (4 groups) -> round_bf16 -> o_b.
#[allow(clippy::too_many_arguments)]
fn half_attention_block(
    g: &Gpu,
    k: &Kernels,
    attn_tc: &crate::attn::SparseAttnTc,
    qb: &DMat,
    oa: &DMat,
    ob: &DMat,
    sinks: u64,
    freq: u64,
    rd: usize,
    qr: u64,
    pos: u64,
    wins: u64,
    winidx: u64,
    comp_ptr: u64,
    compidx: u64,
    kcomp: usize,
    q: u64,
    attn_out: u64,
    r: u64,
    a: u64,
    act16: u64,
    w16: u64,
    m: usize,
) -> Result<()> {
    // 1. q_b: [m, Q] @ [H*HD, Q]^T -> [m, H*HD]
    let [lo, hi, sc, d] = qb.planes(0).0;
    g.launch(
        k["pack_f16"],
        ((Q as u32).div_ceil(256), m as u32, 1),
        256,
        0,
        &[Arg::P(qr), Arg::I(Q as i32), Arg::P(act16), Arg::I(Q as i32)],
    )?;
    g.launch(
        k["dequant_q6p_f16"],
        ((Q as u32).div_ceil(256), (H * HD) as u32, 1),
        256,
        0,
        &[
            Arg::P(lo),
            Arg::P(hi),
            Arg::P(sc),
            Arg::P(d),
            Arg::P(w16),
            Arg::I((H * HD) as i32),
            Arg::I(Q as i32),
        ],
    )?;
    g.gemm_f16(act16, w16, q, m, Q, H * HD, H * HD)?;

    // 2. Forward RoPE on Q: [m, H, HD]
    g.launch(
        k["rope_pos"],
        (m as u32, 1, 1),
        256,
        0,
        &[
            Arg::P(q),
            Arg::P(freq),
            Arg::I(H as i32),
            Arg::I(HD as i32),
            Arg::I(rd as i32),
            Arg::I((H * HD) as i32),
            Arg::P(pos),
            Arg::I(0),
        ],
    )?;

    // 3. Tensor-core sparse attention on this rank's 32 heads (supports BF16 and FP4 cache).
    attn_tc.launch(
        g, q, wins, winidx, W, comp_ptr, compidx, kcomp, sinks, attn_out, m, H, HD,
    )?;

    // 4. Inverse RoPE on attention output: [m, H, HD]
    g.launch(
        k["rope_pos"],
        (m as u32, 1, 1),
        256,
        0,
        &[
            Arg::P(attn_out),
            Arg::P(freq),
            Arg::I(H as i32),
            Arg::I(HD as i32),
            Arg::I(rd as i32),
            Arg::I((H * HD) as i32),
            Arg::P(pos),
            Arg::I(1),
        ],
    )?;

    // 5. Fake FP8 quantization on attention output
    let nelem = m * H * HD;
    g.launch(
        k["fake_fp8"],
        ((nelem as u32 / 32).div_ceil(8), 1, 1),
        256,
        0,
        &[Arg::P(attn_out), Arg::I(nelem as i32)],
    )?;

    // 6. Grouped o_a (4 groups of [GROUP, R] = [1024, 4096]): [m, H*HD] -> [m, R]
    let [lo, hi, sc, ds] = oa.planes(0).0;
    for group in 0..4 {
        let offset = (group * GROUP * R) as u64;
        let x_ptr = attn_out + (group * R * 4) as u64;
        let y_ptr = r + (group * GROUP * 4) as u64;
        g.launch(
            k["pack_f16"],
            ((R as u32).div_ceil(256), m as u32, 1),
            256,
            0,
            &[
                Arg::P(x_ptr),
                Arg::I((H * HD) as i32),
                Arg::P(act16),
                Arg::I(R as i32),
            ],
        )?;
        g.launch(
            k["dequant_q6p_f16"],
            ((R as u32).div_ceil(256), GROUP as u32, 1),
            256,
            0,
            &[
                Arg::P(lo + offset / 2),
                Arg::P(hi + offset / 4),
                Arg::P(sc + offset / 16),
                Arg::P(ds + offset / 128),
                Arg::P(w16),
                Arg::I(GROUP as i32),
                Arg::I(R as i32),
            ],
        )?;
        g.gemm_f16(act16, w16, y_ptr, m, R, GROUP, R)?;
    }

    // 7. round_bf16 on r: [m, R]
    let nr = m * R;
    g.launch(
        k["round_bf16"],
        ((nr as u32).div_ceil(256), 1, 1),
        256,
        0,
        &[Arg::P(r), Arg::I(nr as i32)],
    )?;

    // 8. o_b: [m, R] @ [D, R]^T -> [m, D]
    let [lo, hi, sc, d] = ob.planes(0).0;
    g.launch(
        k["pack_f16"],
        ((R as u32).div_ceil(256), m as u32, 1),
        256,
        0,
        &[Arg::P(r), Arg::I(R as i32), Arg::P(act16), Arg::I(R as i32)],
    )?;
    g.launch(
        k["dequant_q6p_f16"],
        ((R as u32).div_ceil(256), D as u32, 1),
        256,
        0,
        &[
            Arg::P(lo),
            Arg::P(hi),
            Arg::P(sc),
            Arg::P(d),
            Arg::P(w16),
            Arg::I(D as i32),
            Arg::I(R as i32),
        ],
    )?;
    g.gemm_f16(act16, w16, a, m, R, D, D)
}

impl GpuModel<'_> {
    pub(super) fn prefill_peer_eligible(&self, li: usize, r0: usize, n: usize) -> bool {
        let Some(peer) = self.tp.as_ref().and_then(|tp| tp.peer_prefill.as_ref()) else {
            return false;
        };
        peer_prefill_gate(
            true,
            li,
            self.m.cfg.cand_layer,
            r0,
            n,
            peer.wins_max_n,
            self.verify_t,
            self.cur_lora.is_some(),
        )
    }

    /// Wave 8B: split encoder attention across main (heads 0..32, groups 0..4, o_b left half)
    /// and aux (heads 32..64, groups 4..8, o_b right half) in bounded sub-chunks over NVLink.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn tp_prefill_encoder_attn(
        &mut self,
        pb: &PrefillBufs,
        li: usize,
        n: usize,
        compressed: bool,
        posr: u64,
        winidx_base: u64,
        comp_ptr: u64,
        cidx_base: u64,
        kcomp: usize,
        dst: u64,
    ) -> Result<()> {
        let tp = self.tp.as_ref().unwrap();
        let peer = tp.peer_prefill.as_ref().unwrap();
        ensure!(
            pb.attn_tc.fast == peer.attn_tc.fast,
            "TP2 prefill peer attention fast-mode mismatch"
        );
        ensure!(kcomp == 0 || kcomp == K, "unexpected kcomp={kcomp}");
        let wins_bytes = (W + n) * HD * 2;
        ensure!(
            wins_bytes <= peer.wins.bytes && wins_bytes <= pb.wins.bytes,
            "TP2 prefill wins overflow: need={wins_bytes}"
        );
        ensure!(
            PEER_PREFILL_W16_BYTES <= pb.w16.bytes,
            "main w16 too small for TP2 prefill split"
        );

        let chunks = peer_sub_chunks(n, peer.sub_chunk);
        let rd = self.m.cfg.rope_dim;
        let main_freq = if compressed {
            self.freqs.1.ptr
        } else {
            self.freqs.0.ptr
        };
        let aux_freq = tp.freq[compressed as usize].ptr;
        let main_ctx = self.g.ctx;
        let l = &self.layers[li];
        let w = &tp.layers[li];

        // Publish main-side readiness for qr, pos, wins, winidx, comp_cache, and compidx once per layer.
        self.g.record(peer.ev_main_ready.raw(), false)?;
        let res = (|| -> Result<()> {
            // Pull wins once per layer onto aux before looping over sub-chunks.
            tp.stream.with(&mut self.aux[0].g, &self.g, |aux| {
                aux.wait(peer.ev_main_ready.raw(), false)?;
                peer_copy_raw(
                    peer.wins.ptr,
                    aux.ctx,
                    pb.wins.ptr,
                    main_ctx,
                    wins_bytes,
                    aux.stream,
                    "TP2 prefill peer wins",
                )
            })?;

            for (sub_i, &(s0, m)) in chunks.iter().enumerate() {
                ensure!(
                    m <= peer.sub_chunk
                        && m * D * 4 <= pb.out.bytes
                        && m * R * 2 <= pb.act16.bytes
                        && m * H * HD * 4 <= pb.q.bytes
                        && m * R * 4 <= pb.r.bytes,
                    "TP2 prefill sub-chunk bounds failed (m={m})"
                );
                let qr_m = pb.qr.ptr + (s0 * Q * 4) as u64;
                let pos_m = posr + (s0 * 4) as u64;
                let widx_m = winidx_base + (s0 * W * 4) as u64;
                let cidx_m = if kcomp > 0 {
                    cidx_base + (s0 * kcomp * 4) as u64
                } else {
                    0
                };
                let dst_m = dst + (s0 * D * 4) as u64;

                // 1. Enqueue aux's 32 heads on tp.stream.raw using its resident Q6_K shards.
                tp.stream.with(&mut self.aux[0].g, &self.g, |aux| {
                    if sub_i > 0 {
                        aux.wait(peer.ev_main_copied.raw(), false)?;
                    }
                    peer_copy_raw(
                        peer.qr.ptr,
                        aux.ctx,
                        qr_m,
                        main_ctx,
                        m * Q * 4,
                        aux.stream,
                        "TP2 prefill peer qr",
                    )?;
                    peer_copy_raw(
                        peer.pos.ptr,
                        aux.ctx,
                        pos_m,
                        main_ctx,
                        m * 4,
                        aux.stream,
                        "TP2 prefill peer pos",
                    )?;
                    peer_copy_raw(
                        peer.winidx.ptr,
                        aux.ctx,
                        widx_m,
                        main_ctx,
                        m * W * 4,
                        aux.stream,
                        "TP2 prefill peer winidx",
                    )?;
                    let aux_cidx = if kcomp > 0 {
                        peer_copy_raw(
                            peer.compidx.ptr,
                            aux.ctx,
                            cidx_m,
                            main_ctx,
                            m * kcomp * 4,
                            aux.stream,
                            "TP2 prefill peer compidx",
                        )?;
                        peer.compidx.ptr
                    } else {
                        0
                    };
                    half_attention_block(
                        aux,
                        &tp.k,
                        &peer.attn_tc,
                        &w.qb,
                        &w.oa,
                        &w.ob,
                        w.sinks.ptr,
                        aux_freq,
                        rd,
                        peer.qr.ptr,
                        peer.pos.ptr,
                        peer.wins.ptr,
                        peer.winidx.ptr,
                        comp_ptr,
                        aux_cidx,
                        kcomp,
                        peer.q.ptr,
                        peer.q.ptr,
                        peer.r.ptr,
                        peer.a.ptr,
                        peer.act16.ptr,
                        peer.w16.ptr,
                        m,
                    )?;
                    aux.record(peer.ev_aux_done.raw(), false)
                })?;

                // 2. Run main's 32 heads concurrently on main.stream using main's resident Q6_K shards.
                half_attention_block(
                    &self.g,
                    &self.k,
                    &pb.attn_tc,
                    &l.q_b,
                    &l.o_a,
                    &l.o_b,
                    l.sinks.ptr,
                    main_freq,
                    rd,
                    qr_m,
                    pos_m,
                    pb.wins.ptr,
                    widx_m,
                    comp_ptr,
                    cidx_m,
                    kcomp,
                    pb.q.ptr,
                    pb.attn_out(),
                    pb.r.ptr,
                    dst_m,
                    pb.act16.ptr,
                    pb.w16.ptr,
                    m,
                )?;

                // 3. Wait for aux's [m, D] partial o_b output, pull into dead pb.out, and accumulate.
                let aux_ctx = self.aux[0].g.ctx;
                self.g.bind();
                self.g.wait(peer.ev_aux_done.raw(), false)?;
                peer_copy_raw(
                    pb.out.ptr,
                    main_ctx,
                    peer.a.ptr,
                    aux_ctx,
                    m * D * 4,
                    self.g.stream,
                    "TP2 prefill peer o_b reduce",
                )?;
                if sub_i + 1 < chunks.len() {
                    self.g.record(peer.ev_main_copied.raw(), false)?;
                }
                self.g.launch(
                    self.k["add_inplace"],
                    (((m * D) as u32).div_ceil(256), 1, 1),
                    256,
                    0,
                    &[Arg::P(dst_m), Arg::P(pb.out.ptr), Arg::I((m * D) as i32)],
                )?;
            }
            Ok(())
        })();
        self.g.bind();
        res
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn tp_small_prefill(
        &self,
        p: [u64; 4],
        rows: usize,
        cols: usize,
        x: u64,
        ldx: usize,
        y: u64,
        ldy: usize,
        n: usize,
    ) -> Result<()> {
        Device {
            g: &self.g,
            k: &self.k,
            mode: self.tp_mode(),
        }
        .mv_planes(p, rows, cols, x, ldx, y, ldy, n, rows == GROUP, false)
    }

    // The caller may immediately discard every unbound seat after an error.
    // An ordinary cuMemFree of its window does not fence the peer reader.
    pub(super) fn drain_failed_tp(&mut self, store: &mut [Option<SeqSlot>]) {
        let peer = &self.aux[0].g;
        let drained = unsafe {
            cu::cuCtxSetCurrent(peer.ctx) == cu::CUresult::CUDA_SUCCESS
                && cu::cuCtxSynchronize() == cu::CUresult::CUDA_SUCCESS
        };
        self.g.bind();
        if !drained {
            eprintln!("TP2 peer drain failed; retaining live and swapped seat storage");
            for slot in store {
                std::mem::forget(slot.take());
            }
            for l in &mut self.layers {
                l.window.retain_after_fault();
                std::mem::forget(l.comp_cache.take());
            }
            if let Some(pb) = &mut self.chat_bufs {
                pb.retain_windows();
            }
            self.tokp.retain_after_fault();
        }
    }

    fn tp_mode(&self) -> Mode {
        Mode {
            fast: self.q6_fast,
            exact: self.q6_exact,
            multi: self.q6_multi,
            w16: self.q6_w16,
        }
    }
    pub(super) fn tp_seat(&self, li: usize, wi: u64, keys: usize) -> Seat {
        Seat {
            win: self.layers[li].window.ptr,
            wi,
            keys,
            pos: self.pos as i32,
            cache: if keys == 0 {
                0
            } else {
                self.layers[self.comp_src].comp_cache.as_ref().unwrap().ptr
            },
        }
    }

    pub(super) fn tp_start(&mut self, li: usize, qr: u64, n: usize) -> Result<()> {
        ensure!((1..=MAXT).contains(&n));
        let mode = self.tp_mode();
        let tp = self.tp.as_ref().unwrap();
        let epoch = nvlink::epoch(self.seq_base, li);
        let prev = tp.phase.get().previous(li)?;
        tp.qr.push(&self.g, epoch, &tp.out, qr, n * Q * 4)?;
        tp.phase.set(Phase::Projecting(li));
        tp.stream.with(&mut self.aux[0].g, &self.g, |g| {
            // Last recorded event, including the previous token's final layer.
            if let Some(last) = prev {
                g.wait(tp.events[last].1.raw(), false)?;
            }
            tp.qr.join(g, epoch, nvlink::WAIT_CYCLES)?;
            Device { g, k: &tp.k, mode }.mv(
                &tp.layers[li].qb,
                tp.qr.data(),
                tp.q.ptr,
                n,
                false,
                false,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn tp_finish(
        &mut self,
        li: usize,
        seats: &[Seat],
        qr: u64,
        ci: u64,
        q: u64,
        r: u64,
        a: u64,
    ) -> Result<()> {
        let n = seats.len();
        ensure!(seats.iter().all(|s| s.keys <= K));
        let mode = self.tp_mode();
        let tp = self.tp.as_ref().unwrap();
        let epoch = nvlink::epoch(self.seq_base, li);
        let l = &self.layers[li];
        let compressed = self.m.layers[li].ratio > 0;
        let rd = self.m.cfg.rope_dim;
        // Publication also fences window writes. Per-seat addresses and positions
        // are launch arguments, so a timed-out slot can never supply a pointer.
        ensure!(tp.phase.get() == Phase::Projecting(li));
        tp.idx.push(&self.g, epoch, &tp.out, ci, n * K * 4)?;
        let local = Device {
            g: &self.g,
            k: &self.k,
            mode,
        };
        if self.evprof.is_some() && !self.chat_ev_active {
            self.ev(li, 15);
        }
        local.mv(&l.q_b, qr, q, n, false, false)?;
        if self.evprof.is_some() {
            self.ev(li, 13);
        }
        tp.stream.with(&mut self.aux[0].g, &self.g, |g| {
            let w = &tp.layers[li];
            tp.idx.indices(g, epoch, &tp.ci, n * K)?;
            Device { g, k: &tp.k, mode }.finish(
                seats,
                tp.ci.ptr,
                tp.q.ptr,
                tp.r.ptr,
                tp.a.ptr,
                tp.part.ptr,
                tp.freq[compressed as usize].ptr,
                rd,
                w.sinks.ptr,
                &w.oa,
                &w.ob,
                |_| {},
            )?;
            tp.out.push(g, epoch, &tp.idx, tp.a.ptr, n * D * 4)?;
            g.record(tp.events[li].0.raw(), false)
        })?;
        tp.phase.set(Phase::Published(li));
        let freq = if compressed {
            self.freqs.1.ptr
        } else {
            self.freqs.0.ptr
        };
        local.finish(
            seats,
            ci,
            q,
            r,
            a,
            self.attn_part.ptr,
            freq,
            rd,
            l.sinks.ptr,
            &l.o_a,
            &l.o_b,
            |i| {
                if self.evprof.is_some() {
                    if self.chat_ev_active {
                        self.ev_chat(li, i, 2);
                    } else {
                        self.ev(li, 14);
                    }
                }
            },
        )?;
        tp.out.join(&self.g, epoch, nvlink::WAIT_CYCLES)?;
        self.g.launch(
            self.k["add_inplace"],
            ((n * D / 256) as u32, 1, 1),
            256,
            0,
            &[Arg::P(a), Arg::P(tp.out.data()), Arg::I((n * D) as i32)],
        )?;
        let aux = &self.aux[0].g;
        aux.bind();
        let res = (|| -> Result<()> {
            aux.wait(tp.events[tp.phase.get().moe(li)?].0.raw(), false)?;
            self.enqueue_aux_range(n, li..li + 1)?;
            aux.record(tp.events[li].1.raw(), false)?;
            tp.phase.set(Phase::Ready(Some(li)));
            Ok(())
        })();
        self.g.bind();
        res
    }
}

// Cache selection is serial, then one local Q projection, then all seat tiles.
pub(super) fn chat_spans(n: usize) -> Vec<(ChatEvPoint, ChatEvPoint, &'static str)> {
    use ChatEvPoint::{Chat, Main};
    let mut v = chat_stage0_spans(n);
    v.truncate(3);
    for i in 0..n {
        v.push((
            if i == 0 { Main(11) } else { Chat(i - 1, 1) },
            Chat(i, 0),
            "0d kv",
        ));
        v.push((Chat(i, 0), Chat(i, 1), "0e compress+indexer"));
    }
    v.extend([
        (Chat(n - 1, 1), Main(13), "0c q"),
        (Main(13), Chat(n - 1, 2), "0f sparse_attn"),
        (Chat(n - 1, 2), Main(10), "0g o proj"),
        (Main(10), Main(1), "0h hc post/pre+norm"),
    ]);
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn piped_topology_with_underlined_header() -> Result<()> {
        let topo = "\t\x1b[4mGPU0\tGPU1\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID\x1b[0m\nGPU0\t X \tNV4\t0-31\t0\t\tN/A\nGPU1\tNV4\t X \t0-31\t0\t\tN/A\n";
        for (x, y) in [("GPU1", "GPU0"), ("GPU0", "GPU1")] {
            assert!(topology_nv4(topo, x, y)?);
            assert!(topology_nv4(
                &topo.replace("NV4", "\x1b[1;32mNV4\x1b[0m"),
                x,
                y
            )?);
            assert!(!topology_nv4(&topo.replace("NV4", "PHB"), x, y)?);
        }
        Ok(())
    }

    #[test]
    fn gguf_shards_cover_every_q6_block_once() {
        let mut moved = 0;
        for (rows, k, col, layers) in [
            (32768, 1280, false, 40),
            (8192, 4096, false, 40),
            (5120, 8192, true, 40),
        ] {
            let bytes = GType::Q6K.row_bytes(k);
            let mut total = 0;
            for rank in 0..2 {
                let (r, c, start) = partition(rows, k, rank, col);
                assert_eq!(c % 256, 0);
                assert_eq!(start, if col { 0 } else { rank * r });
                total += r * GType::Q6K.row_bytes(c);
            }
            assert_eq!(total, rows * bytes);
            moved += layers * total / 2;
        }
        assert_eq!(moved, 1_926_758_400);
        assert_eq!(moved + 40 * H * 4, 1_926_763_520);
    }

    #[test]
    fn output_halves_repack_like_the_full_gguf_row() {
        let raw: Vec<_> = (0..32 * 210).map(|i| (i * 13 + i / 5) as u8).collect();
        let unpack = |b: &[u8]| {
            let k = b.len() / 210 * 256;
            let (mut l, mut h, mut s, mut d) = (
                vec![0; k / 2],
                vec![0; k / 4],
                vec![0; k / 16],
                vec![0; k / 256],
            );
            crate::q6::from_q6k_row(b, &mut l, &mut h, &mut s, &mut d);
            (l, h, s, d)
        };
        let (a, b, c, d) = unpack(half(&raw, 0));
        let (e, f, g, h) = unpack(half(&raw, 1));
        assert_eq!(
            unpack(&raw),
            (
                [a, e].concat(),
                [b, f].concat(),
                [c, g].concat(),
                [d, h].concat()
            )
        );
    }

    #[test]
    fn record_before_wait_across_layers_and_wrap() {
        let mut phase = Phase::Ready(None);
        for visit in 0..120 {
            let li = visit % 40;
            assert!(phase.moe(li).is_err());
            assert!(phase.previous((li + 1) % 40).is_err());
            assert_eq!(
                phase.previous(li).unwrap(),
                visit.checked_sub(1).map(|v| v % 40)
            );
            phase = Phase::Projecting(li);
            assert!(phase.moe(li).is_err());
            phase = Phase::Published(li);
            assert!(phase.previous((li + 1) % 40).is_err());
            assert_eq!(phase.moe(li).unwrap(), li);
            phase = Phase::Ready(Some(li));
        }
    }
    #[test]
    fn only_oom_is_a_retryable_shard_error() {
        let oom = crate::gpu::for_no_memory(anyhow::anyhow!("test allocation"));
        let marked = placement_failure(oom);
        assert!(marked.is::<NoPlacement>() && crate::gpu::no_memory(&marked));
        assert!(!placement_failure(anyhow::anyhow!("bad launch")).is::<NoPlacement>());
    }
    #[test]
    fn flags_and_fingerprint() {
        assert_eq!(mode(Some("0"), Some("1")).unwrap(), (false, false));
        assert_eq!(mode(Some("1"), None).unwrap(), (true, true));
        assert_eq!(mode(None, Some("1")).unwrap(), (true, false));
        assert_eq!(mode(None, None).unwrap(), (false, false));
        assert!(mode(Some("2"), None).is_err());
        assert_eq!(tag(false), "");
        assert_eq!(tag(true), ":nvlink_tp2=1");
    }
    #[test]
    fn profiling_follows_cache_then_batch_then_merge() {
        for n in 2..=8 {
            let v = chat_spans(n);
            for w in v.windows(2) {
                assert_eq!(w[0].1, w[1].0);
            }
            assert_eq!(v.iter().filter(|s| s.2 == "0e compress+indexer").count(), n);
        }
    }

    #[test]
    fn prefill_peer_env_parsing() {
        assert_eq!(parse_prefill_peer_mode(None).unwrap(), PrefillPeerMode::Auto);
        assert_eq!(parse_prefill_peer_mode(Some("")).unwrap(), PrefillPeerMode::Auto);
        assert_eq!(parse_prefill_peer_mode(Some("auto")).unwrap(), PrefillPeerMode::Auto);
        assert_eq!(parse_prefill_peer_mode(Some(" AUTO ")).unwrap(), PrefillPeerMode::Auto);
        assert_eq!(parse_prefill_peer_mode(Some("1")).unwrap(), PrefillPeerMode::On);
        assert_eq!(parse_prefill_peer_mode(Some("0")).unwrap(), PrefillPeerMode::Off);
        for bad in ["2", "yes", "true", "on", "invalid"] {
            assert!(parse_prefill_peer_mode(Some(bad)).is_err(), "bad={bad:?}");
        }
    }

    #[test]
    fn prefill_peer_sub_chunk_splitting_math() {
        assert_eq!(prefill_peer_sub_chunk(0), 0);
        assert_eq!(prefill_peer_sub_chunk(512), 0);
        assert_eq!(prefill_peer_sub_chunk(1023), 0);
        assert_eq!(prefill_peer_sub_chunk(1024), 1024);
        assert_eq!(prefill_peer_sub_chunk(2048), 2048);
        assert_eq!(prefill_peer_sub_chunk(4096), 2048);
        assert_eq!(prefill_peer_sub_chunk(8192), 2048);

        assert_eq!(
            peer_sub_chunks(8192, 2048),
            vec![(0, 2048), (2048, 2048), (4096, 2048), (6144, 2048)]
        );
        assert_eq!(peer_sub_chunks(8192, 4096), vec![(0, 4096), (4096, 4096)]);
        assert_eq!(peer_sub_chunks(3000, 2048), vec![(0, 2048), (2048, 952)]);
        assert_eq!(peer_sub_chunks(1024, 2048), vec![(0, 1024)]);
        assert_eq!(peer_sub_chunks(2051, 2048), vec![(0, 2048), (2048, 3)]);
        assert!(peer_sub_chunks(0, 2048).is_empty());
        assert!(peer_sub_chunks(1024, 0).is_empty());

        for (n, sub) in [(1024, 1024), (2048, 2048), (4096, 2048), (8192, 2048), (8192, 4096), (3333, 2048)] {
            let chunks = peer_sub_chunks(n, sub);
            let mut cursor = 0;
            for (s0, m) in chunks {
                assert_eq!(s0, cursor);
                assert!((1..=sub).contains(&m));
                cursor += m;
            }
            assert_eq!(cursor, n);
        }
    }

    #[test]
    fn prefill_peer_scratch_budget_exact() {
        assert_eq!(tp_weights_bytes(40), 1_926_763_520);
        assert_eq!(PEER_PREFILL_W16_BYTES, 40 << 20);
        assert_eq!(
            PEER_PREFILL_ROW_BYTES,
            1280 * 4 + 32 * 512 * 4 + 4096 * 4 + 5120 * 4 + 4096 * 2 + 4 + 128 * 4 + 512 * 4
        );
        assert_eq!(prefill_peer_wins_bytes(8192), (128 + 8192) * 512 * 2);
        let scratch_8k = prefill_peer_bytes(2048, 8192);
        assert_eq!(
            scratch_8k,
            2048 * 118_276 + (40 << 20) + (128 + 8192) * 1024
        );
        assert_eq!(scratch_8k, 292_691_968);

        let scratch_4k_sub = prefill_peer_bytes(4096, 8192);
        assert_eq!(scratch_4k_sub, 534_921_216);

        // Budget boundary checks including overflow safety.
        let need = 1_926_763_520usize + 2_000_000_000 + 250_000_000 + scratch_8k + PEER_PREFILL_MIN_AUX_EXPERTS;
        assert!(prefill_peer_budget_ok(
            need,
            1_926_763_520,
            2_000_000_000,
            250_000_000,
            scratch_8k,
            PEER_PREFILL_MIN_AUX_EXPERTS
        ));
        assert!(!prefill_peer_budget_ok(
            need - 1,
            1_926_763_520,
            2_000_000_000,
            250_000_000,
            scratch_8k,
            PEER_PREFILL_MIN_AUX_EXPERTS
        ));
        assert!(!prefill_peer_budget_ok(
            usize::MAX - 1,
            usize::MAX,
            1,
            0,
            0,
            0
        ));
    }

    #[test]
    fn prefill_peer_gate_eligibility() {
        // Encoder layers 0..=20 with n in [1024, 8192], r0=0, no verify, no LoRA.
        for li in 0..=20 {
            assert!(peer_prefill_gate(true, li, 20, 0, 1024, 8192, 0, false));
            assert!(peer_prefill_gate(true, li, 20, 0, 8192, 8192, 0, false));
        }
        // Decoder layers 21..=39 excluded.
        for li in 21..40 {
            assert!(!peer_prefill_gate(true, li, 20, 0, 2048, 8192, 0, false));
        }
        assert!(!peer_prefill_gate(false, 0, 20, 0, 2048, 8192, 0, false));
        assert!(!peer_prefill_gate(true, 0, 20, 1, 2048, 8192, 0, false));
        assert!(!peer_prefill_gate(true, 0, 20, 0, 1023, 8192, 0, false));
        assert!(!peer_prefill_gate(true, 0, 20, 0, 8193, 8192, 0, false));
        assert!(!peer_prefill_gate(true, 0, 20, 0, 2048, 8192, 1, false));
        assert!(!peer_prefill_gate(true, 0, 20, 0, 2048, 8192, 0, true));
    }

    #[test]
    fn prefill_peer_oa_group_plane_offsets_aligned() {
        for group in 0..4usize {
            let offset = group * GROUP * R;
            assert_eq!(offset % 2, 0);
            assert_eq!(offset % 4, 0);
            assert_eq!(offset % 16, 0);
            assert_eq!(offset % 128, 0);
            assert!(offset / 2 + GROUP * R / 2 <= R * R / 2);
            assert!(offset / 4 + GROUP * R / 4 <= R * R / 4);
            assert!(offset / 16 + GROUP * R / 16 <= R * R / 16);
            assert!(offset / 128 + GROUP * R / 128 <= R * R / 128);
        }
    }
}
