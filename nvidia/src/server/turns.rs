//! Several conversations taking turns on one GPU model (`--parallel N`).
//!
//! With one conversation at a time, a second agent session
//! waited for the first one's whole reply. Here every running conversation advances in turn: each engine step runs at
//! most one prompt chunk of the oldest conversation still reading its prompt, then one decoded token of each
//! conversation that is writing; while someone reads, the writers get `write_share` of the time (measured 2026-11-05:
//! one token per chunk left writers at 0.4-1.4 tok/s). A conversation's state lives in its own slot (`gpumodel::SeqSlot`) and is swapped into
//! the model for its turn. DSX_BATCH_DECODE=1 shares projections and experts for up to DSX_BATCH_MAX
//! pending tokens. Only the cache and attention work binds individual seats inside that pass.
//!
//! Prefix reuse per slot follows `turns_policy`: a slot keeps its conversation's tokens, prompt checkpoints (with
//! logits) and prefix anchors as GPU rewind points, reserved at load; a new conversation can start from another slot's
//! rewind point (copied). Generated tokens enter a slot's state only when the next turn steps them, so a reply that
//! ends leaves its last token out (the next prompt carries it and replays it).

use std::time::Instant;

use anyhow::Result;

use super::chatpool::{ChatPool, Kept, PoolCfg};
use super::engine::{BatchEngine, Finish, GenParams};
use super::real::{prompt_key, RealEngineArgs};
use super::sample::Sampler;
use super::turns_policy::{chunk_end, follow_target, parked_cover, plan, point_usable, replaces, Plan, PointView, SlotView, Source, CHECKPOINTS_PER_SLOT};
use crate::gpumodel::{GpuModel, Placement, SeqSlot, Snapshot, VisionWeights};
use crate::model::Model;

mod grow;
mod persist;
mod spec;

/// Prefix anchors kept per slot (the earliest: those are the ones a shared system / tools prefix can reuse).
const ANCHORS_PER_SLOT: usize = 6;
const SNAPS_PER_SLOT: usize = CHECKPOINTS_PER_SLOT + ANCHORS_PER_SLOT;

#[derive(Debug, Clone)]
pub struct TurnsArgs {
    /// conversations served at once (slots)
    pub parallel: usize,
    /// prompt chunk while other conversations are writing (tokens; at most the load-time chunk)
    pub turn_chunk: usize,
    /// share of the time the writing conversations get while another one reads its prompt (0..1): after a prompt chunk
    /// that took t, they write for t * share / (1 - share) before the next chunk
    pub write_share: f64,
    /// slots after the first take their GPU memory from the main GPU's expert store only while they hold a
    /// conversation; false = all slots reserved at load
    pub dynamic: bool,
    /// dynamic: a slot idle this long gives its memory back to the experts (its conversation waits on the NVMe)
    pub idle_release: std::time::Duration,
    /// conversations that lose their slot wait on the NVMe: folder, size limit (0 = never park)
    pub park: (std::path::PathBuf, u64),
    /// shared prompt prefixes saved on disk: folder, longest prefix saved (tokens), folder size limit
    pub prefix_disk: Option<(std::path::PathBuf, usize, u64)>,
    /// slots map GPU memory as their conversations grow instead of holding it for the whole context (
    /// needs `dynamic`)
    pub grow: Option<crate::seats::GrowCfg>,
    /// conversations that lose their slot, and shared prompt starts, are kept in this folder across restarts
    ///. Takes the place of `park` and `prefix_disk`, also when the folder cannot be used
    pub chat_pool: Option<PoolCfg>,
}

/// A conversation waiting on the NVMe: its whole state (used rows only) as a file, and the tokens behind it.
struct Parked {
    cached: Vec<u32>,
    /// its whole state, on the NVMe (`export_state`)
    file: std::path::PathBuf,
    /// the next-token logits after `cached`; None = it was sent to disk while its prompt was read
    logits: Option<Vec<f32>>,
    /// its prompt checkpoints (position, file, logits), for a next prompt that shares only part of `cached`
    points: Vec<(usize, std::path::PathBuf, Vec<f32>)>,
    bytes: u64,
    at: Instant,
}

impl Parked {
    fn delete(&self) {
        let _ = std::fs::remove_file(&self.file);
        for (_, f, _) in &self.points {
            let _ = std::fs::remove_file(f);
        }
    }
}

/// FNV-1a over token ids: names a prefix state file (the file also holds the tokens, checked on load).
fn tok_hash(t: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for x in t {
        for b in x.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

/// Prefix states on disk: a prompt prefix two conversations share (for example shared system guidance opening every
/// agent session) is written once at its anchor point and loaded by any later conversation that opens with it, also
/// after a restart, instead of being read again. Files are named `<tokens>-<hash>.dsxs` under a folder per model and
/// numerics fingerprint; the oldest go first past the size limit.
pub struct PrefixDisk {
    dir: std::path::PathBuf,
    ctx: String,
    max_tokens: usize,
    max_bytes: u64,
    files: Vec<(usize, u64, std::path::PathBuf)>,
    /// anchor points seen once in this run (pos, hash): the second sighting writes the file
    seen: std::collections::HashSet<(usize, u64)>,
}

/// A folder only this user can open (the files hold conversations' tokens).
fn private_dir(dir: &std::path::Path) -> std::io::Result<()> {
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
    std::fs::DirBuilder::new().recursive(true).mode(0o700).create(dir)?;
    std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))
}

impl PrefixDisk {
    pub fn open(root: &std::path::Path, ctx: String, max_tokens: usize, max_bytes: u64) -> Result<Self> {
        anyhow::ensure!(root.is_absolute(), "prefix folder {} is not an absolute path (no HOME?)", root.display());
        let dir = root.join(format!("{:016x}", tok_hash(&ctx.bytes().map(u32::from).collect::<Vec<_>>())));
        private_dir(root)?;
        private_dir(&dir)?;
        let mut files = vec![];
        for e in std::fs::read_dir(&dir)?.flatten() {
            let path = e.path();
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
            if name.ends_with(".tmp") {
                // a write cut short by a stop
                let _ = std::fs::remove_file(&path);
                continue;
            }
            let Some(stem) = name.strip_suffix(".dsxs") else { continue };
            let Some((p, h)) = stem.split_once('-') else { continue };
            if let (Ok(p), Ok(h)) = (p.parse::<usize>(), u64::from_str_radix(h, 16)) {
                files.push((p, h, path));
            }
        }
        tracing::info!(event = "turns", action = "prefix-disk", dir = %dir.display(), files = files.len(), max_tokens, max_gb = max_bytes as f64 / 1e9, "prefix states on disk");
        Ok(Self { dir, ctx, max_tokens, max_bytes, files, seen: Default::default() })
    }

    /// The longest saved prefix of `key` that an anchor may serve (at least `cone` prompt tokens after it).
    fn find(&self, key: &[u32], cone: usize) -> Option<(usize, std::path::PathBuf)> {
        self.files
            .iter()
            .filter(|(p, h, _)| *p > 0 && *p < key.len() && key.len() - p >= cone && tok_hash(&key[..*p]) == *h)
            .max_by_key(|(p, _, _)| *p)
            .map(|(p, _, f)| (*p, f.clone()))
    }

    fn has(&self, pos: usize, h: u64) -> bool {
        self.files.iter().any(|(p, x, _)| *p == pos && *x == h)
    }

    /// A file that failed to load: off the list and off the disk, so the next sighting writes it again.
    fn retire(&mut self, path: &std::path::Path) {
        self.files.retain(|(_, _, f)| f != path);
        let _ = std::fs::remove_file(path);
    }

    /// A file just loaded: its time moves to now, so the limit removes the least recently used first.
    fn touch(path: &std::path::Path) {
        if let Ok(f) = std::fs::File::options().write(true).open(path) {
            let _ = f.set_modified(std::time::SystemTime::now());
        }
    }

    /// Write `img` (the state at `pos`, hash `h`) and list it once it is complete, then trim the folder to the size
    /// limit, least recently used first (the files of this folder only: dsx wrote them).
    fn save(&mut self, pos: usize, h: u64, img: &[u8]) -> std::io::Result<()> {
        let path = self.dir.join(format!("{pos}-{h:016x}.dsxs"));
        let tmp = path.with_extension("tmp");
        if let Err(e) = std::fs::write(&tmp, img).and_then(|_| std::fs::rename(&tmp, &path)) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        self.files.push((pos, h, path.clone()));
        let mut all: Vec<(std::time::SystemTime, u64, std::path::PathBuf)> = std::fs::read_dir(&self.dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| e.path().extension().is_some_and(|x| x == "dsxs"))
            .filter_map(|e| e.metadata().ok().map(|m| (m.modified().unwrap_or(std::time::UNIX_EPOCH), m.len(), e.path())))
            .collect();
        all.sort();
        let mut total: u64 = all.iter().map(|a| a.1).sum();
        for (_, len, p) in all {
            if total <= self.max_bytes {
                break;
            }
            if p != path && std::fs::remove_file(&p).is_ok() {
                total -= len;
                self.files.retain(|(_, _, f)| *f != p);
            }
        }
        Ok(())
    }
}

struct Point {
    pos: usize,
    snap: Snapshot,
    /// prompt checkpoint: the next-token logits there; None = prefix anchor
    logits: Option<Vec<f32>>,
}

/// One slot's conversation lineage.
struct Lineage {
    /// the image-aware key tokens behind the slot's state
    cached: Vec<u32>,
    /// rewind points along `cached`, by position
    points: Vec<Point>,
    /// the next-token logits after `cached`, when the state is complete (None between prompt chunks)
    logits: Option<Vec<f32>>,
    last_used: u64,
    last_used_at: Instant,
    busy: Option<u64>,
    /// its state produced invalid numbers: never saved
    bad: bool,
    /// failed saves of this idle conversation
    tries: super::chatpool::SaveTries,
}

enum Phase {
    /// reading the prompt: the next chunk starts at `at`
    Prefill { at: usize, next_anchor: usize },
    /// waiting for conversation `leader`, which is reading the same prompt start, to pass its prefix anchor at `upto`;
    /// then this one copies that anchor instead of reading those tokens itself. The slot's state is the
    /// one at `start` until then.
    Follow { leader: u64, upto: usize },
    /// writing: `pending` was sampled and sent but is not in the state yet
    Decode { pending: Option<u32> },
    /// failed before its first prompt chunk (reported through `take_failed`); the slot's state is untouched
    Failed,
    /// growing seats: no GPU memory for it now, so it has no slot (`slot` is NO_SLOT) and goes on from `wait` later
    Waiting,
}

/// `Seq::slot` of a conversation without one.
const NO_SLOT: usize = usize::MAX;

struct Seq {
    slot: usize,
    prompt: Vec<u32>,
    key: Vec<u32>,
    params: GenParams,
    sampler: Sampler,
    /// Fixed at admission. A budget needs host sampling even between thinking blocks.
    gpu_greedy: bool,
    hes: Option<super::engine::Hesitation>,
    phase: Phase,
    start: usize,
    /// raw logits for the next sample (after the prompt or the last stepped token)
    logits: Option<Vec<f32>>,
    /// encoded image spans not yet in the state (first prefill chunk encodes them)
    images: Option<Vec<(usize, Vec<f32>)>>,
    order: u64,
    /// when it last got a prompt chunk (readers take turns)
    served: u64,
    /// the next-token logits of the state at `start`, if known: given back to the slot when the request ends before
    /// its first prompt chunk (the state is then still exactly the one at `start`)
    resume: Option<Vec<f32>>,
    /// prompt rows read in chunks before the final one, and how long those chunks took
    read: (usize, std::time::Duration),
    /// what a conversation waiting for a seat goes on from (`Phase::Waiting`)
    wait: Option<grow::Wait>,
    /// when it last got a seat
    seated: Instant,
    /// tokens reported for it so far (a drafted turn reports several and must stay within `max_new`)
    emitted: usize,
}

/// A conversation set up in a slot (`Turns::seat`).
struct Seated {
    slot: usize,
    source: Source,
    /// prompt tokens the slot's state covers
    start: usize,
    /// the next-token logits of the state at `start`, if known
    resume: Option<Vec<f32>>,
    /// the same when nothing of the prompt is left to read
    logits: Option<Vec<f32>>,
    /// leading tokens the prompt shares with any conversation held before
    shared: usize,
    began: Instant,
}

pub struct Turns {
    gm: GpuModel<'static>,
    vision: Option<VisionWeights>,
    /// slot states not in the model; `store[bound]` is None (its state is the model's)
    store: Vec<Option<SeqSlot>>,
    bound: usize,
    batch_max: usize,
    /// slot has GPU memory (always, unless dynamic)
    mem: Vec<bool>,
    dynamic: bool,
    idle_release: std::time::Duration,
    idle_checked: Instant,
    lineages: Vec<Lineage>,
    pool: Vec<Snapshot>,
    /// conversations waiting on the NVMe, oldest first
    parked: Vec<Parked>,
    disk: Option<PrefixDisk>,
    park_dir: std::path::PathBuf,
    park_max: u64,
    park_seq: u64,
    /// model and numerics fingerprint written into state files
    state_ctx: String,
    seqs: std::collections::BTreeMap<u64, Seq>,
    ended: Vec<(u64, Finish)>,
    failed: Vec<(u64, String)>,
    clock: u64,
    anchor_interval: usize,
    turn_chunk: usize,
    write_share: f64,
    /// how long the last prompt chunk took, and the writing time since it
    last_chunk: std::time::Duration,
    written_since_chunk: std::time::Duration,
    cone: usize,
    /// automatic tiering: the server is busy while any conversation runs (its pause work waits until none does)
    tier_busy: Option<crate::tier::Busy>,
    /// growing seats (`--turn-grow`); None = every slot holds its full memory
    grow: Option<grow::Grow>,
    /// conversations kept across restarts (`--chat-pool-dir`)
    chats: Option<ChatPool>,
    idle_saves: super::chatpool::IdleSaves,
    /// DSX_POOL_TEST_BAD=1, for tests: once, the first token written while another conversation waits for a seat with its
    /// state on disk counts as one with invalid numbers
    test_bad: bool,
    /// when background work makes way (`BatchEngine::attach`)
    calls: dsx_core::server::Calls,
    /// `GpuModel::nonfinite` when last looked at
    nonfinite: u64,
    /// `(slot, seq_id)` whose live next-token logits are sitting on GPU0 (`gm.logits`) after `step_argmax`
    /// and have not yet been downloaded to `lineages[slot].logits` / `seqs[seq_id].logits`.
    gpu_logits: Option<(usize, u64)>,
    /// Snapshot of cumulative EVPROF / CPU timing counters at the last quiet boundary (None when profiling is off).
    prof_last: Option<TurnsProfSnap>,
    /// suffix drafting for a conversation decoding alone (DSX_SPEC_SUFFIX=1; off by default)
    spec: spec::SpecTurns,
}

#[derive(Clone, Copy, Default, Debug)]
struct CpuSnap {
    busy_s: f64,
    picks: (u64, u64),
    split_s: [f64; 3],
}

#[derive(Clone, Copy, Default, Debug)]
struct CpuBatchAcc {
    steps: u64,
    busy_s: f64,
    picks_total: u64,
    picks_cpu: u64,
    split_s: [f64; 3],
}

impl CpuBatchAcc {
    fn add_delta(&mut self, before: CpuSnap, after: CpuSnap) {
        self.steps += 1;
        self.busy_s += (after.busy_s - before.busy_s).max(0.0);
        self.picks_total += after.picks.0.saturating_sub(before.picks.0);
        self.picks_cpu += after.picks.1.saturating_sub(before.picks.1);
        for i in 0..3 {
            self.split_s[i] += (after.split_s[i] - before.split_s[i]).max(0.0);
        }
    }

    fn format_line(&self, batch: usize) -> String {
        let steps = self.steps.max(1) as f64;
        let picks_pct = self.picks_cpu as f64 * 100.0 / self.picks_total.max(1) as f64;
        if batch == 1 {
            format!(
                "DSX_PROFILE_CPU busy_ms_per_step={:.6} picks_percent={:.6} idle_ms_per_step={:.6} prep_ms_per_step={:.6} forward_ms_per_step={:.6}",
                self.busy_s * 1000.0 / steps,
                picks_pct,
                self.split_s[0] * 1000.0 / steps,
                self.split_s[1] * 1000.0 / steps,
                self.split_s[2] * 1000.0 / steps,
            )
        } else {
            format!(
                "DSX_PROFILE_BATCH_CPU batch={} busy_ms_per_step={:.6} picks_percent={:.6} idle_ms_per_step={:.6} prep_ms_per_step={:.6} forward_ms_per_step={:.6}",
                batch,
                self.busy_s * 1000.0 / steps,
                picks_pct,
                self.split_s[0] * 1000.0 / steps,
                self.split_s[1] * 1000.0 / steps,
                self.split_s[2] * 1000.0 / steps,
            )
        }
    }
}

struct TurnsProfSnap {
    cpu_by_batch: std::collections::BTreeMap<usize, CpuBatchAcc>,
    evprof: std::collections::BTreeMap<&'static str, f64>,
    evprof_batch: std::collections::BTreeMap<usize, std::collections::BTreeMap<&'static str, f64>>,
}

impl TurnsProfSnap {
    fn record_step_cpu(&mut self, batch: usize, before: CpuSnap, after: CpuSnap) {
        self.cpu_by_batch.entry(batch).or_default().add_delta(before, after);
    }

    fn flush_lines(
        &mut self,
        evprof: Option<&std::collections::BTreeMap<&'static str, f64>>,
        evprof_batch: Option<&std::collections::BTreeMap<usize, std::collections::BTreeMap<&'static str, f64>>>,
    ) -> Vec<String> {
        let mut lines = Vec::new();
        let b1_steps = evprof.map_or(0.0, |ev| {
            ev.get("steps").copied().unwrap_or(0.0) - self.evprof.get("steps").copied().unwrap_or(0.0)
        });
        let b1_cpu = self.cpu_by_batch.remove(&1);
        if let Some(cpu) = b1_cpu.filter(|c| c.steps > 0) {
            lines.push(cpu.format_line(1));
        }
        if b1_steps > 0.0 {
            if let Some(ev) = evprof {
                lines.push(format!("DSX_PROFILE_EVENT_STEPS {}", b1_steps));
                for (stage, &ms) in ev.iter().filter(|(k, _)| **k != "steps") {
                    let before = self.evprof.get(stage).copied().unwrap_or(0.0);
                    lines.push(format!(
                        "DSX_PROFILE_EVENT {:?} ms_per_step={:.6}",
                        stage,
                        (ms - before) / b1_steps
                    ));
                }
                self.evprof = ev.clone();
            }
        }

        let mut batches: std::collections::BTreeSet<usize> = self.cpu_by_batch.keys().copied().collect();
        if let Some(evb) = evprof_batch {
            for (&batch, ev) in evb {
                let prev_steps = self
                    .evprof_batch
                    .get(&batch)
                    .and_then(|m| m.get("steps"))
                    .copied()
                    .unwrap_or(0.0);
                if ev.get("steps").copied().unwrap_or(0.0) - prev_steps > 0.0 {
                    batches.insert(batch);
                }
            }
        }

        for batch in batches {
            if let Some(cpu) = self.cpu_by_batch.remove(&batch).filter(|c| c.steps > 0) {
                lines.push(cpu.format_line(batch));
            }
            if let Some(ev) = evprof_batch.and_then(|evb| evb.get(&batch)) {
                let prev_map = self.evprof_batch.get(&batch);
                let prev_steps = prev_map.and_then(|m| m.get("steps")).copied().unwrap_or(0.0);
                let d_steps = ev.get("steps").copied().unwrap_or(0.0) - prev_steps;
                if d_steps > 0.0 {
                    lines.push(format!("DSX_PROFILE_BATCH_EVENT_STEPS batch={} steps={}", batch, d_steps));
                    for (stage, &ms) in ev.iter().filter(|(k, _)| **k != "steps") {
                        let before = prev_map.and_then(|m| m.get(stage)).copied().unwrap_or(0.0);
                        lines.push(format!(
                            "DSX_PROFILE_BATCH_EVENT batch={} {:?} ms_per_step={:.6}",
                            batch,
                            stage,
                            (ms - before) / d_steps
                        ));
                    }
                }
            }
        }
        if let Some(evb) = evprof_batch {
            self.evprof_batch = evb.clone();
        }
        lines
    }
}

// GPU state is created and used only on the engine thread (EngineHandle::spawn_batch builds us there).
unsafe impl Send for Turns {}

/// Runs on the engine thread (`EngineHandle::spawn_batch`).
pub fn turns_engine(args: &RealEngineArgs, t: &TurnsArgs) -> Result<Box<dyn BatchEngine>> {
    anyhow::ensure!(t.parallel >= 2, "take turns needs at least 2 slots");
    anyhow::ensure!(t.write_share.is_finite() && (0.0..=0.95).contains(&t.write_share), "--turn-write-share {} is not in 0..=0.95", t.write_share);
    anyhow::ensure!(t.grow.is_none() || t.dynamic, "--turn-grow and --turn-static exclude each other");
    let m: &'static Model = Box::leak(Box::new(if args.model.is_dir() {
        Model::load_hf(&args.model)?
    } else {
        Model::load(&args.model, args.engram.as_deref(), args.overlay.as_deref())?
    }));
    let pl = Placement { gpu0_gb: args.gpu0_gb, aux_gb: args.gpu1_gb, arena_gb: args.arena_gb, prefill_chunk: args.chunk, rank: args.rank.clone() };
    let vision = args.vision.as_deref().map(VisionWeights::load).transpose()?;
    let snaps = if t.dynamic { SNAPS_PER_SLOT } else { t.parallel * SNAPS_PER_SLOT };
    let extra = if t.dynamic { 0 } else { t.parallel - 1 };
    let mut gm = GpuModel::with_placement_turns(m, -1, args.ctx, pl, 0, extra, snaps, t.dynamic, t.grow)?;
    gm.init_engram_persist()?;
    let (slots, pool) = gm.take_turn_reserve();
    let tmax = gm.prefill_tmax();
    anyhow::ensure!(tmax > 0, "take turns needs the prefill buffers (--chunk)");
    let cone = gm.decoder_cone();
    anyhow::ensure!(tmax >= cone, "--chunk {tmax} is shorter than the decoder cone {cone}");
    let mut store: Vec<Option<SeqSlot>> = vec![None];
    store.extend(slots.into_iter().map(Some));
    store.resize_with(t.parallel, || None);
    let mem: Vec<bool> = (0..t.parallel).map(|j| j == 0 || !t.dynamic).collect();
    let lineages = (0..t.parallel).map(|_| Lineage { cached: vec![], points: vec![], logits: None, last_used: 0, last_used_at: Instant::now(), busy: None, bad: false, tries: Default::default() }).collect();
    tracing::info!(
        event = "turns",
        action = "configured",
        slots = t.parallel,
        turn_chunk = t.turn_chunk.min(tmax),
        write_share = t.write_share,
        rewind_points = snaps,
        dynamic = t.dynamic,
        idle_release_s = t.idle_release.as_secs(),
        anchor_interval = args.prefix_anchor_tokens,
        "conversations take turns"
    );
    let grow = t.grow.map(|c| grow::Grow::new(c, &gm)).transpose()?;
    // what makes a saved state valid: model, overlay, vision, config and numerics switches (the session cache's
    // fingerprint), plus the Engram table and the dsx build itself (a rebuild may change numerics), by path, size
    // and time
    let ident = |p: &std::path::Path| std::fs::metadata(p).map(|m| format!("{}:{}:{:?}", p.display(), m.len(), m.modified().ok())).unwrap_or_else(|_| format!("{}:?", p.display()));
    let state_ctx = format!(
        "{};engram:{};exe:{};skip:{:?}",
        super::session_cache::CacheContextFingerprint::build(&args.model, args.overlay.as_deref(), args.vision.as_deref(), &m.cfg, m.engram.is_some(), &gm.numerics_ident()).describe(),
        args.engram.as_deref().map_or_else(|| "none".to_string(), ident),
        std::env::current_exe().map_or_else(|_| "?".to_string(), |e| ident(&e)),
        std::env::var("DSX_SKIP_EXPERTS").ok(),
    );
    // with a chat pool neither the folder below nor the prefix folder is used, whether or not the pool can be
    let chats = t.chat_pool.as_ref().and_then(|c| ChatPool::open(c, &state_ctx).map_err(|e| tracing::warn!(event = "turns", action = "chat-pool-off", error = %e, "conversations are not saved in this run; one that has to wait for GPU memory is read again")).ok());
    // waiting conversations: a folder of this process; other runs' folders go unless their process still runs
    let park_dir = (t.chat_pool.is_none() && t.park.1 > 0 && t.park.0.is_absolute()).then(|| -> std::io::Result<std::path::PathBuf> {
        private_dir(&t.park.0)?;
        for e in std::fs::read_dir(&t.park.0)?.flatten() {
            let alive = e.file_name().to_str().and_then(|n| n.parse::<u32>().ok()).is_some_and(|pid| std::path::Path::new(&format!("/proc/{pid}")).exists());
            if !alive {
                let _ = std::fs::remove_dir_all(e.path());
            }
        }
        let d = t.park.0.join(std::process::id().to_string());
        private_dir(&d)?;
        Ok(d)
    }).and_then(|r| r.map_err(|e| tracing::warn!(error = %e, "waiting conversations on disk are off")).ok());
    let batch_max = crate::gpumodel::parse_batch_max(
        std::env::var("DSX_BATCH_DECODE").ok().as_deref(),
        std::env::var("DSX_BATCH_MAX").ok().as_deref(),
    )?
    .min(gm.chat_batch_limit());
    let prof_last = (gm.evprof.is_some() || crate::gpumodel::env_flag_enabled("DSX_TIMING_LOG")).then(|| TurnsProfSnap {
        cpu_by_batch: Default::default(),
        evprof: Default::default(),
        evprof_batch: Default::default(),
    });
    Ok(Box::new(Turns {
        batch_max,
        gm,
        vision,
        store,
        bound: 0,
        mem,
        dynamic: t.dynamic,
        idle_release: t.idle_release,
        idle_checked: Instant::now(),
        lineages,
        pool,
        parked: vec![],
        // a folder that cannot be made turns the feature off, never the server
        disk: t.prefix_disk.as_ref().filter(|_| t.chat_pool.is_none()).and_then(|(root, max_tokens, max_bytes)| match PrefixDisk::open(root, state_ctx.clone(), *max_tokens, *max_bytes) {
            Ok(d) => Some(d),
            Err(e) => {
                tracing::warn!(error = %e, dir = %root.display(), "prefix states on disk are off");
                None
            }
        }),
        park_dir: park_dir.clone().unwrap_or_default(),
        park_max: if park_dir.is_some() { t.park.1 } else { 0 },
        park_seq: 0,
        state_ctx: state_ctx.clone(),
        seqs: Default::default(),
        ended: vec![],
        failed: vec![],
        clock: 0,
        anchor_interval: args.prefix_anchor_tokens,
        turn_chunk: t.turn_chunk.clamp(1, tmax),
        write_share: t.write_share.clamp(0.0, 0.95),
        last_chunk: std::time::Duration::ZERO,
        written_since_chunk: std::time::Duration::ZERO,
        cone,
        tier_busy: None,
        grow,
        chats,
        idle_saves: super::chatpool::IdleSaves::new(t.chat_pool.as_ref().and_then(|c| c.idle_save), Instant::now()),
        calls: Default::default(),
        test_bad: t.chat_pool.is_some() && std::env::var("DSX_POOL_TEST_BAD").is_ok_and(|v| v == "1"),
        nonfinite: 0,
        gpu_logits: None,
        prof_last,
        spec: spec::SpecTurns::from_env(),
    }))
}

impl Drop for Turns {
    /// waiting conversations do not outlive the server (those in a chat pool do)
    fn drop(&mut self) {
        if self.park_max > 0 {
            let _ = std::fs::remove_dir_all(&self.park_dir);
        }
    }
}

impl Turns {
    /// Make slot `j`'s conversation the model's live state.
    fn bind(&mut self, j: usize) {
        if j == self.bound {
            return;
        }
        let mut s = self.store[j].take().expect("unbound slot holds its state");
        self.gm.swap_slot(&mut s);
        self.store[self.bound] = Some(s);
        self.bound = j;
    }

    /// Dynamic: give slot `j` GPU memory, taken from the main GPU's coldest expert chunk.
    fn acquire(&mut self, j: usize) -> Result<()> {
        let t = Instant::now();
        let Some(moved) = self.gm.give_chunk()? else { anyhow::bail!("no expert chunk left to give a conversation") };
        let slot = match self.gm.alloc_slot() {
            Ok(s) => s,
            Err(e) => {
                let _ = self.gm.take_chunk();
                return Err(e.context("conversation slot after giving up an expert chunk"));
            }
        };
        let mut snaps = Vec::with_capacity(SNAPS_PER_SLOT);
        for _ in 0..SNAPS_PER_SLOT {
            match self.gm.alloc_snapshot() {
                Ok(s) => snaps.push(s),
                Err(e) => {
                    drop(snaps);
                    drop(slot);
                    let _ = self.gm.take_chunk();
                    return Err(e.context("rewind points after giving up an expert chunk"));
                }
            }
        }
        self.pool.extend(snaps);
        self.store[j] = Some(slot);
        self.mem[j] = true;
        let (backed, total) = self.gm.store_chunks();
        tracing::info!(event = "turns", action = "slot-acquired", slot = j, experts_to_cpu = moved, store_chunks = backed, store_chunks_total = total, ms = t.elapsed().as_millis() as u64, "conversation slot took an expert chunk");
        Ok(())
    }

    /// Dynamic: slot `j` (idle) gives its memory back to the main GPU's experts; its conversation waits on the NVMe.
    fn release(&mut self, j: usize) -> Result<()> {
        if !self.mem[j] || self.lineages[j].busy.is_some() || self.mem.iter().filter(|&&m| m).count() < 2 {
            return Ok(());
        }
        let t = Instant::now();
        if !self.park_for_release(j) {
            return Ok(());
        }
        if self.bound == j {
            let k = (0..self.mem.len()).find(|&k| k != j && self.mem[k]).unwrap();
            self.bind(k);
        }
        self.forget(j);
        drop(self.store[j].take());
        for _ in 0..SNAPS_PER_SLOT {
            drop(self.pool.pop());
        }
        self.mem[j] = false;
        // a failed refill leaves the store a chunk smaller; the next release tries again (review D6)
        let back = match self.gm.take_chunk() {
            Ok(b) => b,
            Err(e) => {
                tracing::warn!(error = %e, "expert chunk could not be backed again");
                None
            }
        };
        let (backed, total) = self.gm.store_chunks();
        tracing::info!(event = "turns", action = "slot-released", slot = j, experts_to_gpu = back.unwrap_or(0), store_chunks = backed, store_chunks_total = total, ms = t.elapsed().as_millis() as u64, "idle conversation slot gave its memory back to the experts");
        Ok(())
    }

    /// Dynamic: slots idle longer than the limit give their memory back (checked at each start and between tokens,
    /// at most once a second; review D2). `quiet`: nothing runs, and a request that arrives comes before the next slot;
    /// a planned stop always does.
    fn release_idle(&mut self, now: bool, quiet: bool) -> Result<()> {
        if !self.dynamic || (!now && self.idle_checked.elapsed() < std::time::Duration::from_secs(1)) {
            return Ok(());
        }
        self.idle_checked = Instant::now();
        if self.grow.is_some() {
            return self.release_idle_seats(quiet);
        }
        let idle: Vec<usize> = (1..self.mem.len()).filter(|&j| self.mem[j] && self.lineages[j].busy.is_none() && self.lineages[j].last_used_at.elapsed() >= self.idle_release).collect();
        for j in self.calls.until(quiet, idle) {
            self.release(j)?;
        }
        Ok(())
    }

    /// Write idle slot `j`'s conversation to the NVMe before its slot is reused or released. Only a complete state
    /// (one with next-token logits) is kept; the oldest waiting conversations are dropped past the folder limit, and
    /// the conversation is dropped (read again from the start when it returns) when it cannot be written.
    /// False = it could not be written.
    fn park(&mut self, j: usize) -> bool {
        if self.gpu_logits.is_some_and(|(gj, _)| gj == j) && self.materialize_gpu_logits().is_err() {
            return false;
        }
        if self.chats.is_some() {
            return self.save_in_pool(j, false, &|| false) != Kept::Failed;
        }
        if self.park_max == 0 {
            return true;
        }
        let l = &self.lineages[j];
        let (Some(logits), false) = (l.logits.clone(), l.cached.is_empty()) else { return true };
        if l.busy.is_some() {
            return true;
        }
        let t = Instant::now();
        self.bind(j);
        let cached = self.lineages[j].cached.clone();
        let r = (|| -> Result<Parked> {
            self.park_seq += 1;
            let base = self.park_dir.join(format!("{}", self.park_seq));
            let file = base.with_extension("dsxs");
            let mut p = Parked { cached: cached.clone(), file: file.clone(), logits: Some(logits), points: vec![], bytes: 0, at: Instant::now() };
            let r = (|| -> Result<()> {
                let img = self.gm.export_state(&cached, &self.state_ctx)?;
                p.bytes = img.len() as u64;
                std::fs::write(&file, &img)?;
                // its checkpoints (anchors are not kept: a waiting conversation serves a new prompt only from a
                // checkpoint, as a slot does)
                for (k, q) in self.lineages[j].points.iter().enumerate() {
                    let Some(lg) = &q.logits else { continue };
                    let f = self.park_dir.join(format!("{}-{k}.dsxr", self.park_seq));
                    let b = self.gm.export_rewind(&q.snap)?;
                    p.points.push((q.pos, f.clone(), lg.clone()));
                    p.bytes += b.len() as u64;
                    std::fs::write(&f, &b)?;
                }
                Ok(())
            })();
            if let Err(e) = r {
                // nothing half-written stays behind
                p.delete();
                return Err(e);
            }
            Ok(p)
        })();
        match r {
            Ok(p) => {
                let bytes = p.bytes;
                self.keep_parked(p);
                tracing::info!(event = "turns", action = "parked", slot = j, tokens = cached.len(), bytes, waiting = self.parked.len(), ms = t.elapsed().as_millis() as u64, "conversation moved to the NVMe");
                true
            }
            Err(e) => {
                tracing::warn!(event = "turns", action = "park-failed", slot = j, error = %e, "conversation could not be moved to the NVMe; it will be read again");
                false
            }
        }
    }

    /// A conversation's files are complete: they join the waiting ones, under the folder limit.
    fn keep_parked(&mut self, p: Parked) {
        // an older copy of this conversation is superseded, now that the new one is safe
        self.parked.retain(|o| {
            let old = replaces(&p.cached, p.logits.is_some(), &o.cached, o.logits.is_some());
            if old {
                o.delete();
            }
            !old
        });
        self.parked.push(p);
        // the folder limit: the oldest waiting conversations go first
        let mut total: u64 = self.parked.iter().map(|p| p.bytes).sum();
        // (running conversations that wait for a seat are on disk too; they are never dropped)
        total += self.seqs.values().filter_map(|s| s.wait.as_ref()).map(|w| w.bytes()).sum::<u64>();
        while total > self.park_max && self.parked.len() > 1 {
            let o = self.parked.remove(0);
            o.delete();
            total -= o.bytes;
            tracing::info!(event = "turns", action = "parked-dropped", tokens = o.cached.len(), bytes = o.bytes, waited_s = o.at.elapsed().as_secs(), "oldest waiting conversation dropped (folder limit)");
        }
    }

    /// The bound slot's live state is an anchor point at `pos` of `key`: write it to disk the second time this prefix
    /// is seen (or when it came from another conversation), so a later conversation or a restart loads it.
    fn note_prefix(&mut self, key: &[u32], shared: bool) {
        if self.chats.is_some() {
            return self.note_pool_prefix(key, shared);
        }
        let pos = self.gm.pos;
        let Some(d) = self.disk.as_mut() else { return };
        if pos == 0 || pos > d.max_tokens || pos > key.len() {
            return;
        }
        let h = tok_hash(&key[..pos]);
        if d.has(pos, h) {
            return;
        }
        if !shared && d.seen.insert((pos, h)) {
            return;
        }
        let t = Instant::now();
        match self.gm.export_state(&key[..pos], &d.ctx) {
            Ok(img) => {
                match d.save(pos, h, &img) {
                    Ok(()) => tracing::info!(event = "turns", action = "prefix-saved", tokens = pos, bytes = img.len(), ms = t.elapsed().as_millis() as u64, "shared prompt prefix written to disk"),
                    Err(e) => tracing::warn!(event = "turns", action = "prefix-save-failed", error = %e, "shared prompt prefix not written"),
                }
            }
            Err(e) => tracing::warn!(event = "turns", action = "prefix-save-failed", error = %e, "shared prompt prefix not written"),
        }
    }

    /// The waiting conversation that covers the most of `key`: (index, rewind point to use or None for the whole
    /// state, tokens covered), see `parked_cover`.
    fn best_parked(&self, key: &[u32]) -> Option<(usize, Option<usize>, usize)> {
        if self.chats.as_ref().is_some_and(|p| p.stuck()) {
            return None;
        }
        let mut best: Option<(usize, Option<usize>, usize)> = None;
        for (i, cached) in self.saved_tokens().into_iter().enumerate() {
            if cached.len() >= self.gm.max_ctx() {
                continue; // kept from a run with a longer --ctx: it cannot be loaded now
            }
            let cand = parked_cover(key, self.cone, cached, self.saved_complete(i), self.saved_points(i).into_iter()).map(|(k, n)| (i, k, n));
            if let Some(c) = cand {
                if best.is_none_or(|b| c.2 > b.2) {
                    best = Some(c);
                }
            }
        }
        best
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    /// Drop slot `j`'s rewind points from index `from` on (their buffers go back to the pool).
    fn drop_points(&mut self, j: usize, from: usize) {
        let gone: Vec<Point> = self.lineages[j].points.drain(from..).collect();
        self.pool.extend(gone.into_iter().map(|p| p.snap));
    }

    /// Download deferred GPU logits still sitting in `gm.logits` into their slot (and active sequence).
    /// Does not discard `gpu_logits` ownership on failure; propagates the error after latching fatal poison.
    pub(super) fn materialize_gpu_logits(&mut self) -> Result<()> {
        let gpu_logits = &mut self.gpu_logits;
        let seqs = &mut self.seqs;
        let lineages = &mut self.lineages;
        let gm = &mut self.gm;
        materialize_deferred_logits(
            gpu_logits,
            || gm.download_logits_checked(),
            |j, id, l| {
                if let Some(s) = seqs.get_mut(&id) {
                    if s.slot == j {
                        s.logits = Some(l.clone());
                    }
                }
                if let Some(lin) = lineages.get_mut(j) {
                    lin.logits = Some(l);
                }
            },
        )
        .inspect_err(|e| {
            if let Some((j, id)) = self.gpu_logits {
                tracing::error!(event = "turns", slot = j, seq = id, error = %e, "failed to download deferred GPU logits");
            }
        })
    }

    /// Forget slot `j`'s lineage (after a failure its device state and tokens may disagree).
    fn forget(&mut self, j: usize) {
        if self.gpu_logits.is_some_and(|(gj, _)| gj == j) {
            self.gpu_logits = None;
        }
        self.drop_points(j, 0);
        let l = &mut self.lineages[j];
        l.cached.clear();
        l.logits = None;
        l.bad = false;
    }

    /// Record a rewind point of the bound slot's live state at its current position.
    fn capture(&mut self, logits: Option<Vec<f32>>) -> Result<()> {
        let j = self.bound;
        let pos = self.gm.pos;
        let l = &self.lineages[j];
        if l.points.last().is_some_and(|p| p.pos >= pos) {
            return Ok(());
        }
        let is_cp = logits.is_some();
        let count = l.points.iter().filter(|p| p.logits.is_some() == is_cp).count();
        if is_cp && count >= CHECKPOINTS_PER_SLOT {
            let i = l.points.iter().position(|p| p.logits.is_some()).unwrap();
            let p = self.lineages[j].points.remove(i);
            self.pool.push(p.snap);
        } else if !is_cp && count >= ANCHORS_PER_SLOT {
            return Ok(());
        }
        let Some(mut snap) = self.pool.pop() else { return Ok(()) };
        if let Err(e) = self.gm.snapshot_to(&mut snap) {
            self.pool.push(snap);
            return Err(e);
        }
        self.lineages[j].points.push(Point { pos, snap, logits });
        Ok(())
    }

    fn views(&self) -> Vec<SlotView<'_>> {
        self.lineages
            .iter()
            .zip(&self.mem)
            .map(|(l, &ready)| SlotView {
                busy: l.busy.is_some(),
                cached: &l.cached,
                live: l.logits.is_some(),
                points: l.points.iter().map(|p| PointView { pos: p.pos, logits: p.logits.is_some() }).collect(),
                last_used: l.last_used,
                ready,
                idle_s: l.last_used_at.elapsed().as_secs_f64(),
            })
            .collect()
    }

    /// Set slot `j` up at the plan's start: the model state, the lineage's tokens and points. Returns the next-token
    /// logits of the state at `start` when known (the first sample when no prompt token is left to read).
    fn set_up(&mut self, j: usize, source: Source, start: usize, key: &[u32]) -> Result<Option<Vec<f32>>> {
        self.bind(j);
        let n = key.len();
        match source {
            Source::Live => {
                let l = &self.lineages[j];
                let keep = l.points.iter().take_while(|p| p.pos <= start).count();
                self.drop_points(j, keep);
                let _ = n;
                let logits = self.lineages[j].logits.clone();
                let l = &mut self.lineages[j];
                l.cached.truncate(start);
                // reading more prompt: the state is incomplete until the final chunk
                if start < n {
                    l.logits = None;
                }
                Ok(logits)
            }
            Source::Own(i) => {
                self.gm.restore(&self.lineages[j].points[i].snap)?;
                let logits = self.lineages[j].points[i].logits.clone();
                self.drop_points(j, i + 1);
                let l = &mut self.lineages[j];
                l.cached.truncate(start);
                l.logits = None;
                Ok(logits)
            }
            Source::Donor { slot, point } => {
                let donor = self.store[slot].as_ref().expect("donor slot is not bound");
                let p = &self.lineages[slot].points[point];
                self.gm.adopt_prefix(donor, &p.snap)?;
                let logits = p.logits.clone();
                if logits.is_none() {
                    // an anchor another conversation shares: worth keeping on disk
                    self.note_prefix(key, true);
                }
                self.drop_points(j, 0);
                let l = &mut self.lineages[j];
                l.cached.clear();
                l.cached.extend_from_slice(&key[..start]);
                l.logits = None;
                Ok(logits)
            }
            Source::Cold => {
                self.gm.reset();
                self.drop_points(j, 0);
                let l = &mut self.lineages[j];
                l.cached.clear();
                l.logits = None;
                Ok(None)
            }
        }
    }

    /// One prompt chunk of a conversation reading its prompt; readers take turns (the one served longest ago).
    fn prefill_turn(&mut self, others_writing: bool) -> Result<()> {
        let Some((&id, _)) = self.seqs.iter().filter(|(_, s)| matches!(s.phase, Phase::Prefill { .. })).min_by_key(|(_, s)| (s.served, s.order)) else {
            return Ok(());
        };
        self.materialize_gpu_logits()?;
        let now = self.tick();
        self.seqs.get_mut(&id).unwrap().served = now;
        let (j, at, next_anchor, total) = {
            let s = &self.seqs[&id];
            let Phase::Prefill { at, next_anchor } = s.phase else { unreachable!() };
            (s.slot, at, next_anchor, s.prompt.len())
        };
        self.bind(j);
        // images not already in the state go through the vision tower once, before the first chunk
        if self.seqs[&id].images.is_none() {
            let mut enc = vec![];
            let ims = self.seqs[&id].params.images.clone();
            if ims.iter().any(|im| im.start + im.len() > at) && !self.reserve_ready(j)? {
                return self.wait_for_image(id, at + 1);
            }
            // a failure here touches no conversation state: only this request fails
            let r: Result<()> = (|| {
                for im in ims.iter().filter(|im| im.start + im.len() > at) {
                    let vw = self.vision.as_ref().ok_or_else(|| anyhow::anyhow!("image input needs the vision weights (--vision)"))?;
                    let tv = Instant::now();
                    enc.push((im.start, self.gm.encode_image(vw, im)?));
                    tracing::info!(patches = im.n_vit_h * im.n_vit_w, tokens = im.len(), ms = tv.elapsed().as_millis() as u64, "image encoded");
                }
                Ok(())
            })();
            if let Err(e) = r {
                self.seqs.get_mut(&id).unwrap().phase = Phase::Failed;
                self.failed.push((id, format!("{e:#}")));
                return Ok(());
            }
            self.seqs.get_mut(&id).unwrap().images = Some(enc);
        }
        let chunk = if others_writing { self.turn_chunk } else { self.gm.prefill_tmax() };
        // the final chunk holds the decoder cone (or the whole remaining prompt)
        let e = chunk_end(at, total, chunk, self.cone);
        let last = e == total;
        // a chunk writes rows up to its end before the position moves: they need memory first
        if !self.grow_seat(j, e, &[])? || self.test_park(id, at) {
            return self.wait_for_seat(id, e);
        }
        let pb = self.gm.take_prefill_bufs()?;
        let seq = self.seqs.get_mut(&id).unwrap();
        std::mem::swap(&mut self.gm.images, seq.images.as_mut().unwrap());
        let tc = Instant::now();
        let r = self.gm.prefill_chunk(&pb, &seq.prompt[at..e], last);
        let chunk_time = tc.elapsed();
        std::mem::swap(&mut self.gm.images, seq.images.as_mut().unwrap());
        self.gm.pb = Some(pb);
        let logits = r?;
        // (once per prompt; decoded tokens are looked at in `step`)
        if self.chats.is_some() && logits.as_ref().is_some_and(|l| l.iter().any(|v| !v.is_finite())) {
            self.bad_numbers(j);
        }
        let seq = self.seqs.get_mut(&id).unwrap();
        self.lineages[j].cached.extend_from_slice(&seq.key[at..e]);
        debug_assert_eq!(self.gm.pos, e);
        if last {
            let logits = logits.ok_or_else(|| anyhow::anyhow!("final prompt chunk returned no logits"))?;
            // the final chunk runs every layer (the decoder layers on its last `cone` rows); earlier chunks only the
            // layers up to the candidate layer
            tracing::info!(event = "turns", action = "prompt-read", seq = id, start = seq.start, rows_before = seq.read.0, ms_before = seq.read.1.as_millis() as u64, final_rows = e - at, final_ms = chunk_time.as_millis() as u64, "prompt read");
            seq.phase = Phase::Decode { pending: None };
            seq.images = Some(vec![]);
            seq.logits = Some(logits.clone());
            self.lineages[j].logits = Some(logits.clone());
            self.capture(Some(logits))?;
            if self.gm.reclaim_prefill_active()
                && !self.seqs.values().any(|s| matches!(s.phase, Phase::Prefill { .. }))
            {
                if let Err(e) = self.gm.reclaim_prefill_bufs() {
                    tracing::warn!(error = %e, "turns: prefill buffer reclaim failed");
                }
            }
        } else {
            seq.read.0 += e - at;
            seq.read.1 += chunk_time;
            let mut next = next_anchor;
            if self.anchor_interval > 0 && e >= next_anchor {
                self.capture(None)?;
                next = e + self.anchor_interval;
                let key = self.seqs[&id].key.clone();
                self.note_prefix(&key, false);
            }
            self.seqs.get_mut(&id).unwrap().phase = Phase::Prefill { at: e, next_anchor: next };
        }
        Ok(())
    }

    /// One token of every conversation that is writing.
    fn decode_turn(&mut self) -> Result<Vec<(u64, u32)>> {
        let mut out = vec![];
        let ids: Vec<u64> = self.seqs.iter().filter(|(_, s)| matches!(s.phase, Phase::Decode { .. })).map(|(&id, _)| id).collect();
        if self.gm.reclaim_prefill_active()
            && self.gm.pb.is_some()
            && !self.seqs.values().any(|s| matches!(s.phase, Phase::Prefill { .. }))
        {
            if let Err(e) = self.gm.reclaim_prefill_bufs() {
                tracing::warn!(error = %e, "turns: prefill buffer reclaim failed before decode turn");
            }
        }
        if ids.len() > 1 && self.batch_max > 1 {
            return self.decode_batches(&ids);
        }
        let decoding = ids.len();
        for id in ids {
            let j = self.seqs[&id].slot;
            let Phase::Decode { pending } = self.seqs[&id].phase else { unreachable!() };
            if let Some(tok) = pending {
                self.bind(j);
                if self.gm.pos + 1 >= self.gm.max_ctx() {
                    self.materialize_gpu_logits()?;
                    self.ended.push((id, Finish::Length));
                    continue;
                }
                let tokens = self.gm.pos + 1;
                if !self.grow_seat(j, tokens, &[])? || self.test_park(id, tokens - 1) {
                    self.materialize_gpu_logits()?;
                    self.wait_for_seat(id, tokens)?;
                    continue;
                }
                if self.gpu_logits.is_some_and(|(gj, _)| gj != j) {
                    self.materialize_gpu_logits()?;
                }
                // alone and drafting (DSX_SPEC_SUFFIX=1): the token and its drafts in one verify pass; the accepted
                // tokens go out one per step and are committed as they are delivered (`spec_step`, `spec_settle`)
                if let Some(first) = self.spec_turn(id, j, tok, decoding)? {
                    out.push(first);
                    continue;
                }
                let use_gpu_argmax = self.gm.gpu_argmax() && {
                    let s = &self.seqs[&id];
                    s.gpu_greedy && s.hes.is_none()
                };
                if use_gpu_argmax {
                    self.gpu_logits = None;
                    self.lineages[j].logits = None;
                    self.seqs.get_mut(&id).unwrap().logits = None;
                    let cpu0 = self.snap_cpu();
                    let next_tok = self.gm.step_argmax(tok)?;
                    self.record_cpu(1, cpu0);
                    self.check_numbers(j);
                    self.lineages[j].cached.push(tok);
                    self.gpu_logits = Some((j, id));
                    let s = self.seqs.get_mut(&id).unwrap();
                    s.phase = Phase::Decode { pending: Some(next_tok) };
                    out.push((id, next_tok));
                    continue;
                }
                // the logits stay in the sequence until the next one replaces them
                self.gpu_logits = None;
                self.lineages[j].logits = None;
                let cpu0 = self.snap_cpu();
                let l = self.gm.step(tok)?;
                self.record_cpu(1, cpu0);
                self.check_numbers(j);
                self.lineages[j].cached.push(tok);
                self.lineages[j].logits = Some(l.clone());
                self.seqs.get_mut(&id).unwrap().logits = Some(l);
            } else if self.gpu_logits.is_some_and(|(gj, _)| gj == j) {
                self.materialize_gpu_logits()?;
            }
            out.push((id, self.sample_next(id)));
        }
        Ok(out)
    }

    fn decode_batches(&mut self, ids: &[u64]) -> Result<Vec<(u64, u32)>> {
        self.materialize_gpu_logits()?;
        let mut ready = Vec::with_capacity(ids.len());
        let mut pending = Vec::with_capacity(ids.len());
        for &id in ids {
            let seq = &self.seqs[&id];
            let Phase::Decode { pending: token } = seq.phase else { continue };
            if let Some(tok) = token {
                let j = seq.slot;
                self.bind(j);
                let tokens = self.gm.pos + 1;
                if tokens >= self.gm.max_ctx() {
                    self.ended.push((id, Finish::Length));
                    continue;
                }
                if !self.grow_seat(j, tokens, &[])? || self.test_park(id, tokens - 1) {
                    self.wait_for_seat(id, tokens)?;
                    continue;
                }
                pending.push((id, j, tok));
            }
            ready.push(id);
        }
        for group in decode_groups(&pending, self.batch_max) {
            for &(_, j, _) in group {
                self.lineages[j].logits = None;
            }
            let logits = if let &[(_, j, tok)] = group {
                self.bind(j);
                let cpu0 = self.snap_cpu();
                let l = self.gm.step(tok)?;
                self.record_cpu(1, cpu0);
                vec![l]
            } else {
                let slots: Vec<_> = group.iter().map(|r| r.1).collect();
                let tokens: Vec<_> = group.iter().map(|r| r.2).collect();
                let cpu0 = self.snap_cpu();
                let l = self.gm.step_batch_chats(&tokens, &slots, &mut self.store, &mut self.bound)?;
                self.record_cpu(group.len(), cpu0);
                l
            };
            anyhow::ensure!(logits.len() == group.len(), "incomplete batch logits");
            for (&(id, j, tok), l) in group.iter().zip(logits) {
                if group.len() > 1 && l.iter().any(|v| !v.is_finite()) {
                    self.gm.nonfinite += 1;
                }
                self.check_numbers(j);
                self.lineages[j].cached.push(tok);
                self.lineages[j].logits = Some(l.clone());
                self.seqs.get_mut(&id).unwrap().logits = Some(l);
            }
        }
        // The worker owns stop and disconnect decisions. A new sample is only
        // committed on the next turn if its request still exists.
        Ok(ready.into_iter().map(|id| (id, self.sample_next(id))).collect())
    }

    #[inline]
    fn sample_next(&mut self, id: u64) -> u32 {
        let s = self.seqs.get_mut(&id).unwrap();
        let raw = s.logits.as_ref().expect("logits to sample");
        let tok = s.sampler.sample_turn(raw, &mut s.hes, &mut s.params.thinking_budget);
        s.phase = Phase::Decode { pending: Some(tok) };
        tok
    }

    /// The conversation reading its prompt that a new prompt `key` (served from `start` now) should wait for: the one
    /// whose next anchors reach furthest into the shared start (at least one anchor interval past `start`), the one
    /// nearest to that anchor on a tie. Returns (leader id, anchor position).
    fn leader_for(&self, key: &[u32], start: usize) -> Option<(u64, usize)> {
        let iv = self.anchor_interval;
        if iv == 0 {
            return None;
        }
        self.seqs
            .iter()
            .filter_map(|(&id, s)| {
                let Phase::Prefill { at, next_anchor } = s.phase else { return None };
                let lcp = key.iter().zip(&s.key).take_while(|(a, b)| a == b).count();
                let have = self.lineages[s.slot].points.iter().filter(|p| p.logits.is_none()).count();
                follow_target(lcp, key.len(), s.prompt.len(), self.cone, at, next_anchor, ANCHORS_PER_SLOT.saturating_sub(have), iv, start).map(|p| (id, p, at))
            })
            // the furthest anchor; on a tie, the reader nearest to it
            .max_by_key(|&(id, p, at)| (p, at, std::cmp::Reverse(id)))
            .map(|(id, p, _)| (id, p))
    }

    /// Conversations waiting for a leader: once the leader has read past `upto` (or is reading no more), start from
    /// the furthest saved point any other slot holds for this prompt (the leader's anchors first of all), else from
    /// their own start.
    fn wake_followers(&mut self) -> Result<()> {
        let waiting: Vec<(u64, u64, usize)> = self.seqs.iter().filter_map(|(&id, s)| match s.phase {
            Phase::Follow { leader, upto } => Some((id, leader, upto)),
            _ => None,
        }).collect();
        for (id, leader, upto) in waiting {
            let leader_at = self.seqs.get(&leader).and_then(|l| match l.phase {
                Phase::Prefill { at, .. } => Some(at),
                _ => None,
            });
            if leader_at.is_some_and(|at| at < upto) {
                continue;
            }
            let t = Instant::now();
            let (j, start) = (self.seqs[&id].slot, self.seqs[&id].start);
            let key = self.seqs[&id].key.clone();
            let n = key.len();
            // any slot's rewind point usable for this prompt, past where this conversation stands (the leader may have
            // taken its anchor elsewhere than predicted, or ended early with earlier anchors in place)
            let mut best: Option<(usize, usize, usize)> = None;
            for (ls, l) in self.lineages.iter().enumerate() {
                if ls == j {
                    continue;
                }
                let lcp = key.iter().zip(&l.cached).take_while(|(a, b)| a == b).count();
                for (k, p) in l.points.iter().enumerate() {
                    let v = PointView { pos: p.pos, logits: p.logits.is_some() };
                    if p.pos > start && p.pos < n && point_usable(v, lcp, n, self.cone) && best.is_none_or(|b| p.pos > b.2) {
                        best = Some((ls, k, p.pos));
                    }
                }
            }
            let iv = self.anchor_interval;
            let next = |s: usize| if iv > 0 { (s / iv + 1) * iv } else { usize::MAX };
            match best {
                Some((ls, point, pos)) => {
                    if !self.grow_seat(j, pos + 1, &[ls])? {
                        // growing seats: no memory for the copy now; it reads the prompt itself, and waits for a seat
                        // when a chunk finds no room either
                        self.seqs.get_mut(&id).unwrap().phase = Phase::Prefill { at: start, next_anchor: next(start) };
                        tracing::info!(event = "turns", action = "follow-ended", seq = id, slot = j, leader, start, "no GPU memory for a copy of the shared start; reading the prompt itself");
                        continue;
                    }
                    let logits = match self.set_up(j, Source::Donor { slot: ls, point }, pos, &key) {
                        Ok(l) => l,
                        Err(e) => {
                            // the copy did not happen in full: this conversation fails, its slot is forgotten
                            self.forget(j);
                            let s = self.seqs.get_mut(&id).unwrap();
                            s.phase = Phase::Failed;
                            s.resume = None;
                            self.failed.push((id, format!("{e:#}")));
                            continue;
                        }
                    };
                    let s = self.seqs.get_mut(&id).unwrap();
                    s.start = pos;
                    s.resume = logits;
                    s.phase = Phase::Prefill { at: pos, next_anchor: next(pos) };
                    tracing::info!(event = "turns", action = "followed", seq = id, slot = j, leader, donor_slot = ls, tokens = pos, ms = t.elapsed().as_millis() as u64, "copied the shared prompt start another conversation read");
                }
                None => {
                    self.seqs.get_mut(&id).unwrap().phase = Phase::Prefill { at: start, next_anchor: next(start) };
                    tracing::info!(event = "turns", action = "follow-ended", seq = id, slot = j, leader, leader_reading = leader_at.is_some(), start, "no saved point past this conversation's start; reading its prompt itself");
                }
            }
        }
        Ok(())
    }

    /// Set a slot up for a conversation with prompt `key`: pick the slot and what it starts from (`turns_policy`, a
    /// conversation waiting on the NVMe, a prefix on disk) and load that. None (growing seats only): there is no GPU
    /// memory for it now, and nothing was changed that the request depends on.
    fn seat(&mut self, key: &[u32]) -> Result<Option<Seated>> {
        let mut pl = plan(key, self.cone, &self.views()).ok_or_else(|| anyhow::anyhow!("no free slot"))?;
        if self.grow.is_some() {
            let room = match self.room_for_start(key, pl) {
                Ok(p) => p,
                Err(e) => {
                    self.start_error(e)?;
                    None
                }
            };
            let Some(p) = room else { return Ok(None) };
            pl = p;
        } else if !self.mem[pl.slot] {
            if let Err(e) = self.acquire(pl.slot) {
                tracing::warn!(error = %e, "no GPU memory for another conversation slot; using a slot that has memory");
                let mut v = self.views();
                for (j, x) in v.iter_mut().enumerate() {
                    if !self.mem[j] {
                        x.busy = true;
                    }
                }
                pl = plan(key, self.cone, &v).ok_or_else(|| anyhow::anyhow!("no free slot with memory"))?;
            }
        }
        let j = pl.slot;
        let t = Instant::now();
        // how many leading tokens this prompt shares with any conversation held now (slots or waiting): shows where
        // sessions stop matching (token counts only, no text)
        let lcp = |c: &[u32]| key.iter().zip(c).take_while(|(a, b)| a == b).count();
        let shared = self.lineages.iter().map(|l| lcp(&l.cached)).chain(self.saved_tokens().into_iter().map(lcp)).max().unwrap_or(0);
        // a conversation waiting on the NVMe that covers more of the prompt than any slot comes back into the target slot
        // the returning conversation leaves the waiting list first, so parking the target slot cannot drop it or move it
        let back = self.best_parked(key).filter(|&(_, _, n)| n > pl.start);
        // a saved prefix on disk that covers more than any slot or waiting conversation
        let from_disk = self.find_prefix(key).filter(|(p, _)| *p > pl.start && back.is_none_or(|b| *p > b.2));
        let back = if from_disk.is_some() { None } else { back };
        // (a pool keeps it on disk, out of reach of what parking the target slot removes)
        let kept = match (self.chats.as_mut(), back) {
            (Some(p), Some((i, point, n))) => Some((p.take(i), point, n)),
            _ => None,
        };
        let back = if kept.is_some() { None } else { back.map(|(i, point, n)| (self.parked.remove(i), point, n)) };
        if let (Some(p), Some((_, path))) = (self.chats.as_mut(), &from_disk) {
            p.hold_start(path, true);
        }
        // the target's conversation goes to the NVMe unless the prompt continues it (any source: an own checkpoint rewind
        // would discard its tail too)
        if !key.starts_with(&self.lineages[j].cached) {
            self.park(j);
        }
        if from_disk.is_some() || kept.is_some() || !matches!(pl.source, Source::Live | Source::Own(_)) {
            // another conversation's state comes into this slot
            self.lineages[j].bad = false;
        }
        if let Some((pos, path)) = from_disk {
            self.bind(j);
            let ctx = self.state_ctx.clone();
            // the file's tokens are checked before anything reaches the device (import_state validates all of it
            // first): a bad file leaves the slot as it was and the policy's plan stands
            let r = self.read_prefix(&path).and_then(|f| {
                let img = f.payload();
                let toks = GpuModel::state_tokens(img, &ctx)?;
                anyhow::ensure!(toks.len() == pos && key.starts_with(&toks), "prefix state tokens differ from the prompt");
                self.gm.import_state(img, &ctx)?;
                Ok(img.len())
            });
            if let Some(p) = self.chats.as_mut() {
                p.hold_start(&path, false);
            }
            match r {
                Ok(bytes) => {
                    PrefixDisk::touch(&path);
                    self.drop_points(j, 0);
                    let l = &mut self.lineages[j];
                    l.cached.clear();
                    l.cached.extend_from_slice(&key[..pos]);
                    l.logits = None;
                    tracing::info!(event = "turns", action = "prefix-loaded", slot = j, tokens = pos, bytes, ms = t.elapsed().as_millis() as u64, "shared prompt prefix loaded from disk");
                    pl = Plan { slot: j, source: Source::Live, start: pos };
                }
                Err(e) => {
                    tracing::warn!(event = "turns", action = "prefix-load-failed", error = %e, file = %path.display(), "prefix state not loaded (file retired); the conversation starts as planned");
                    self.retire_prefix(&path);
                }
            }
        }
        if let Some((e, point, n)) = kept {
            pl = self.load_from_pool(j, e, key, point, n, t);
        }
        if let Some((p, point, n)) = back {
            self.bind(j);
            let ctx = self.state_ctx.clone();
            let r = std::fs::read(&p.file).map_err(anyhow::Error::from).and_then(|img| {
                let toks = self.gm.import_state(&img, &ctx)?;
                anyhow::ensure!(toks == p.cached, "waiting conversation's file holds other tokens");
                if let Some(k) = point {
                    self.gm.import_rewind(&std::fs::read(&p.points[k].1)?)?;
                }
                Ok(())
            });
            p.delete();
            self.drop_points(j, 0);
            let waited = p.at.elapsed().as_secs();
            let l = &mut self.lineages[j];
            l.cached = p.cached;
            l.cached.truncate(n);
            l.logits = match point {
                Some(k) => p.points.into_iter().nth(k).map(|(_, _, lg)| lg),
                None => p.logits,
            };
            if let Err(e) = r {
                // the copy is gone; read the prompt from the start instead of failing the request
                tracing::warn!(event = "turns", action = "unpark-failed", slot = j, error = %e, "conversation could not come back from the NVMe; reading it again");
                self.forget(j);
                pl = Plan { slot: j, source: Source::Cold, start: 0 };
            } else {
                tracing::info!(event = "turns", action = "unparked", slot = j, tokens = n, from_point = point.is_some(), waited_s = waited, ms = t.elapsed().as_millis() as u64, "conversation back from the NVMe");
                pl = Plan { slot: j, source: Source::Live, start: n };
            }
        }
        let resume = match self.set_up(j, pl.source, pl.start, key) {
            Ok(l) => l,
            Err(e) => {
                self.forget(j);
                return Err(e);
            }
        };
        self.trim_start(key.len() + 1);
        let logits = resume.clone().filter(|_| pl.start == key.len());
        if pl.start == key.len() && logits.is_none() {
            // cannot happen by the policy (only points with logits serve a whole prompt); refuse before taking the slot
            self.forget(j);
            anyhow::bail!("no logits for a fully cached prompt");
        }
        Ok(Some(Seated { slot: j, source: pl.source, start: pl.start, resume, logits, shared, began: t }))
    }

    /// Slot `sd.slot` belongs to running conversation `id` from now on. Returns the tick.
    fn occupy(&mut self, id: u64, sd: &Seated) -> u64 {
        let now = self.tick();
        let l = &mut self.lineages[sd.slot];
        l.busy = Some(id);
        l.last_used = now;
        l.last_used_at = Instant::now();
        l.tries = Default::default();
        if let Some(lg) = &sd.logits {
            // the whole prompt was cached: the state is complete with these logits
            l.logits = Some(lg.clone());
        }
        now
    }

    /// What a conversation just set up does first.
    fn first_phase(&self, id: u64, sd: &Seated, key: &[u32]) -> Phase {
        let n = key.len();
        let follow = if sd.start == n { None } else { self.leader_for(key, sd.start) };
        if sd.start == n {
            Phase::Decode { pending: None }
        } else if let Some((leader, upto)) = follow {
            tracing::info!(event = "turns", action = "follow", seq = id, slot = sd.slot, leader, upto, "waits for another conversation reading the same prompt start");
            Phase::Follow { leader, upto }
        } else {
            let next_anchor = if self.anchor_interval > 0 { (sd.start / self.anchor_interval + 1) * self.anchor_interval } else { usize::MAX };
            Phase::Prefill { at: sd.start, next_anchor }
        }
    }

    fn step_inner(&mut self) -> Result<Vec<(u64, u32)>> {
        if self.gm.is_handoff_poisoned() {
            anyhow::bail!("engine handoff desynchronized after earlier mid-step failure; restart required");
        }
        // a verified run on its way out: its next token and nothing else, so the pass and its commit stay adjacent
        if let Some((id, tok)) = self.spec_step()? {
            if let Some(s) = self.seqs.get_mut(&id) {
                s.emitted += 1;
            }
            return Ok(vec![(id, tok)]);
        }
        self.release_idle(false, false)?;
        self.seats_turn()?;
        self.wake_followers()?;
        let writing = self.seqs.values().any(|s| matches!(s.phase, Phase::Decode { .. }));
        let reading = self.seqs.values().any(|s| matches!(s.phase, Phase::Prefill { .. }));
        // while someone reads, the writers get `write_share` of the time: after a chunk that took t, they write for
        // t * share / (1 - share) before the next one
        let owed = self.last_chunk.mul_f64(self.write_share / (1.0 - self.write_share));
        if reading && (!writing || self.written_since_chunk >= owed) {
            let t = Instant::now();
            self.prefill_turn(writing)?;
            self.last_chunk = t.elapsed();
            self.written_since_chunk = std::time::Duration::ZERO;
        }
        let t = Instant::now();
        let out = self.decode_turn()?;
        self.written_since_chunk += t.elapsed();
        for (id, _) in &out {
            if let Some(s) = self.seqs.get_mut(id) {
                s.emitted += 1;
            }
        }
        Ok(out)
    }
}

impl BatchEngine for Turns {
    /// A free slot that has memory, or a free one that can take an expert chunk (review D1: otherwise a request
    /// that cannot get memory would fail instead of waiting in the queue).
    fn has_room(&self) -> bool {
        if self.grow.is_some() {
            return self.has_seat_room();
        }
        let chunks = self.gm.store_chunks().0 > 0;
        self.lineages.iter().zip(&self.mem).any(|(l, &m)| l.busy.is_none() && (m || chunks))
    }

    fn start(&mut self, id: u64, prompt: &[u32], p: &GenParams) -> Result<()> {
        // seating a request uses the model: a run on its way out is settled with what was reported of it first
        self.spec_settle_or_forget();
        if self.gm.is_handoff_poisoned() {
            anyhow::bail!("engine handoff desynchronized after earlier mid-step failure; restart required");
        }
        self.materialize_gpu_logits()?;
        self.idle_saves.request(Instant::now());
        anyhow::ensure!(!prompt.is_empty(), "empty prompt");
        anyhow::ensure!(prompt.len() < self.gm.max_ctx(), "prompt of {} tokens does not fit the context ({})", prompt.len(), self.gm.max_ctx());
        let gpu_greedy = (p.temperature <= 0.0 || !p.temperature.is_finite()) && p.thinking_budget.is_none();
        let key = prompt_key(prompt, &p.images);
        if self.tier_busy.is_none() {
            self.tier_busy = crate::tier::global().map(|t| t.busy());
        }
        self.release_idle(true, false)?;
        let sd = if self.starts_at_once() { self.seat(&key)? } else { None };
        let Some(sd) = sd else {
            // growing seats: no memory for its start now; it waits ahead of later requests
            let now = self.tick();
            let s = Seq { slot: NO_SLOT, prompt: prompt.to_vec(), key, params: p.clone(), sampler: Sampler::from_params(p), gpu_greedy, hes: p.hesitation.clone(), phase: Phase::Waiting, start: 0, logits: None, images: None, order: now, served: 0, resume: None, read: (0, std::time::Duration::ZERO), wait: Some(grow::Wait::for_start()), seated: Instant::now(), emitted: 0 };
            self.seqs.insert(id, s);
            self.note_queued(id);
            return Ok(());
        };
        let now = self.occupy(id, &sd);
        tracing::info!(
            event = "turns",
            action = "start",
            seq = id,
            slot = sd.slot,
            source = ?sd.source,
            prompt_len = prompt.len(),
            shared_prefix = sd.shared,
            cached_prompt_tokens = sd.start,
            setup_ms = sd.began.elapsed().as_millis() as u64,
            running = self.seqs.len() + 1,
            "conversation started"
        );
        let phase = self.first_phase(id, &sd, &key);
        self.seqs.insert(
            id,
            Seq { slot: sd.slot, prompt: prompt.to_vec(), key, params: p.clone(), sampler: Sampler::from_params(p), gpu_greedy, hes: p.hesitation.clone(), phase, start: sd.start, logits: sd.logits, images: None, order: now, served: 0, resume: sd.resume, read: (0, std::time::Duration::ZERO), wait: None, seated: Instant::now(), emitted: 0 },
        );
        Ok(())
    }

    fn step(&mut self) -> Result<Vec<(u64, u32)>> {
        let r = self.step_inner();
        if r.is_err() {
            // the worker fails every running sequence; their slots' device state and tokens may disagree now
            let slots: Vec<usize> = self.seqs.values().map(|s| s.slot).filter(|&j| j != NO_SLOT).collect();
            self.spec_drop();
            for j in slots {
                self.forget(j);
            }
        }
        r
    }

    fn finish(&mut self, id: u64) {
        // a run on its way out ends here: what was reported of it is committed, the rest never enters the state
        self.spec_settle_or_forget();
        if !self.gm.is_handoff_poisoned() {
            let _ = self.materialize_gpu_logits();
        }
        self.idle_saves.request(Instant::now());
        let s = self.seqs.remove(&id);
        // (also after a failed start, which leaves no sequence behind)
        if self.seqs.is_empty() {
            self.tier_busy = None;
            self.flush_evprof_log();
        }
        let Some(s) = s else { return };
        self.seat_freed();
        if s.slot == NO_SLOT {
            // it was waiting for a seat: a complete state stays on disk like any parked conversation's
            if let Some(p) = self.chats.as_mut() {
                s.wait.into_iter().for_each(|w| w.into_pool(p));
            } else if let Some(p) = s.wait.and_then(|w| w.into_parked(s.logits)) {
                self.keep_parked(p);
            }
            return;
        }
        let now = self.tick();
        let l = &mut self.lineages[s.slot];
        l.busy = None;
        l.last_used = now;
        l.last_used_at = Instant::now();
        // a complete state keeps its logits (decoding, or a prompt read to its end); between prompt chunks it has none,
        // and a request that ended before its first chunk leaves the state at `start`, whose logits it carried
        match s.phase {
            Phase::Prefill { at, .. } if at == s.start => l.logits = s.resume,
            Phase::Failed | Phase::Follow { .. } => l.logits = s.resume,
            Phase::Prefill { .. } => l.logits = None,
            // (a waiting one has no slot: returned above)
            Phase::Decode { .. } | Phase::Waiting => {}
        }
    }

    fn cached_prompt_tokens(&self, id: u64) -> usize {
        self.seqs.get(&id).map_or(0, |s| s.start)
    }

    /// Growing seats: a request that first waited reports what it was finally seated with.
    fn cache_known(&self, id: u64) -> bool {
        self.seqs.get(&id).is_none_or(|s| s.slot != NO_SLOT)
    }

    fn take_ended(&mut self) -> Vec<(u64, Finish)> {
        std::mem::take(&mut self.ended)
    }

    fn take_failed(&mut self) -> Vec<(u64, String)> {
        std::mem::take(&mut self.failed)
    }

    fn attach(&mut self, calls: dsx_core::server::Calls) {
        self.calls = calls;
    }

    fn stop(&mut self, until: Instant) {
        self.spec_settle_or_forget();
        self.flush_evprof_log();
        if self.gm.is_handoff_poisoned() {
            return;
        }
        if self.materialize_gpu_logits().is_err() {
            return;
        }
        self.save_for_stop(until);
    }

    /// No conversation runs: slots idle past --turn-idle-release-s give their memory back on time (not only at the next
    /// request), then a slice of automatic tiering's pause work (moves, exchanges, arena copies; tier.rs)
    fn idle(&mut self) -> bool {
        self.spec_settle_or_forget();
        if self.gm.is_handoff_poisoned() {
            return false;
        }
        if self.materialize_gpu_logits().is_err() {
            return false;
        }
        if let Err(e) = self.release_idle(false, true) {
            tracing::warn!(event = "turns", error = %e, "releasing idle conversation slots failed; tried again at the next request");
            if self.gm.is_handoff_poisoned() {
                return false;
            }
        }
        if let Some(p) = self.chats.as_mut() {
            p.idle();
        }
        if self.save_when_quiet() {
            return true;
        }
        if self.seats_idle() {
            return true;
        }
        // Fatal commit/swap/cancel/sync errors latch poison so `BatchEngine::is_fatal()` trips and
        // `dsx-server` exits non-zero cleanly instead of continuing on corrupted GPU state.
        crate::gpumodel::contain_idle_tier_result(self.gm.tier_idle(), |should_poison| {
            if should_poison {
                self.gm.poison_handoff();
            }
            self.gm.is_handoff_poisoned()
        })
    }

    fn is_fatal(&self) -> bool {
        self.gm.is_handoff_poisoned()
    }
}

impl Turns {
    #[inline]
    fn snap_cpu(&self) -> Option<CpuSnap> {
        self.prof_last.as_ref().map(|_| CpuSnap {
            busy_s: self.gm.cpu_busy_s(),
            picks: self.gm.cpu_picks(),
            split_s: self.gm.cpu_split_s(),
        })
    }

    #[inline]
    fn record_cpu(&mut self, batch: usize, before: Option<CpuSnap>) {
        let Some(before) = before else {
            return;
        };
        let after = CpuSnap {
            busy_s: self.gm.cpu_busy_s(),
            picks: self.gm.cpu_picks(),
            split_s: self.gm.cpu_split_s(),
        };
        if let Some(prof) = self.prof_last.as_mut() {
            prof.record_step_cpu(batch, before, after);
        }
    }

    fn flush_evprof_log(&mut self) {
        self.flush_spec_log();
        let Some(prev) = self.prof_last.as_mut() else {
            return;
        };
        for line in prev.flush_lines(self.gm.evprof.as_ref(), self.gm.evprof_batch.as_ref()) {
            eprintln!("{line}");
        }
    }
}

/// Materialize deferred GPU logits without discarding ownership on download failure (N1/N2).
fn materialize_deferred_logits(
    gpu_logits: &mut Option<(usize, u64)>,
    download: impl FnOnce() -> Result<Vec<f32>>,
    deliver: impl FnOnce(usize, u64, Vec<f32>),
) -> Result<()> {
    let Some((j, id)) = *gpu_logits else { return Ok(()) };
    let logits = download()?;
    *gpu_logits = None;
    deliver(j, id, logits);
    Ok(())
}

// Avoid a singleton tail when the cap permits e.g. 3+2 instead of 4+1.
fn decode_groups(mut rows: &[(u64, usize, u32)], max: usize) -> impl Iterator<Item = &[(u64, usize, u32)]> {
    std::iter::from_fn(move || {
        if rows.is_empty() { return None; }
        let n = if max > 2 && rows.len() == max + 1 { max - 1 } else { rows.len().min(max) };
        let (group, rest) = rows.split_at(n);
        rows = rest;
        Some(group)
    })
}

#[test]
fn deferred_gpu_logits_materialize_and_preserve_ownership_on_error() {
    // 1. Download error MUST NOT discard `gpu_logits` ownership and must propagate Err.
    let mut gpu_logits = Some((2usize, 77u64));
    let mut delivered = None;
    let err = materialize_deferred_logits(
        &mut gpu_logits,
        || anyhow::bail!("cuMemcpyDtoHAsync: CUDA error"),
        |j, id, l| delivered = Some((j, id, l)),
    );
    assert!(err.is_err());
    assert_eq!(gpu_logits, Some((2, 77)), "failed download must not silently discard ownership");
    assert!(delivered.is_none());

    // 2. Successful materialization transfers logits and clears ownership.
    materialize_deferred_logits(
        &mut gpu_logits,
        || Ok(vec![1.0, 2.5, -0.5]),
        |j, id, l| delivered = Some((j, id, l)),
    )
    .unwrap();
    assert_eq!(gpu_logits, None);
    assert_eq!(delivered, Some((2, 77, vec![1.0, 2.5, -0.5])));
}

#[test]
fn batched_decode_preserves_request_seat_and_token() {
    let rows: Vec<(u64, usize, u32)> = (0..11)
        .map(|i| (100 + i as u64, i, 40 + i as u32))
        .collect();
    for cap in 2..=8 {
        for n in 0..=rows.len() {
            let groups: Vec<_> = decode_groups(&rows[..n], cap).collect();
            assert!(groups.iter().all(|g| !g.is_empty() && g.len() <= cap));
            assert_eq!(groups.concat(), rows[..n]);
        }
    }
    // Cap=4, 6, 8 batching and singleton-tail avoidance
    assert_eq!(decode_groups(&rows[..5], 4).map(<[_]>::len).collect::<Vec<_>>(), [3, 2]);
    assert_eq!(decode_groups(&rows[..6], 6).map(<[_]>::len).collect::<Vec<_>>(), [6]);
    assert_eq!(decode_groups(&rows[..7], 6).map(<[_]>::len).collect::<Vec<_>>(), [5, 2]);
    assert_eq!(decode_groups(&rows[..8], 6).map(<[_]>::len).collect::<Vec<_>>(), [6, 2]);
    assert_eq!(decode_groups(&rows[..8], 8).map(<[_]>::len).collect::<Vec<_>>(), [8]);
    assert_eq!(decode_groups(&rows[..9], 8).map(<[_]>::len).collect::<Vec<_>>(), [7, 2]);
    assert_eq!(decode_groups(&rows[..10], 8).map(<[_]>::len).collect::<Vec<_>>(), [8, 2]);
}

#[test]
fn turns_batch_max_env_clamps_to_model_limit() {
    let resolve = |decode: Option<&str>, max: Option<&str>, limit: usize| {
        crate::gpumodel::parse_batch_max(decode, max).map(|m| m.min(limit))
    };
    assert_eq!(resolve(None, Some("8"), 8).unwrap(), 1);
    assert_eq!(resolve(Some("1"), None, 8).unwrap(), 4);
    assert_eq!(resolve(Some("1"), Some("6"), 6).unwrap(), 6);
    assert_eq!(resolve(Some("1"), Some("6"), 4).unwrap(), 4);
    assert_eq!(resolve(Some("1"), Some("8"), 8).unwrap(), 8);
    assert_eq!(resolve(Some("1"), Some("8"), 1).unwrap(), 1);
    assert!(resolve(Some("1"), Some("9"), 8).is_err());
    assert!(resolve(Some("1"), Some("1"), 8).is_err());
}

#[test]
fn evprof_mixed_batch_cpu_accounting_buckets_per_actual_batch_size() {
    let mut prof = TurnsProfSnap {
        cpu_by_batch: Default::default(),
        evprof: Default::default(),
        evprof_batch: Default::default(),
    };
    // 1 step at B=1: busy=10ms, picks=10/100 (10%), split=[1ms, 2ms, 3ms]
    prof.record_step_cpu(
        1,
        CpuSnap { busy_s: 0.0, picks: (0, 0), split_s: [0.0, 0.0, 0.0] },
        CpuSnap { busy_s: 0.010, picks: (100, 10), split_s: [0.001, 0.002, 0.003] },
    );
    // 2 steps at B=2: busy=20ms + 24ms (avg 22ms), picks=40/200 + 60/200 (25%), split=[2+4=6 (3ms), 1+3=4 (2ms), 5+7=12 (6ms)]
    prof.record_step_cpu(
        2,
        CpuSnap { busy_s: 0.010, picks: (100, 10), split_s: [0.001, 0.002, 0.003] },
        CpuSnap { busy_s: 0.030, picks: (300, 50), split_s: [0.003, 0.003, 0.008] },
    );
    prof.record_step_cpu(
        2,
        CpuSnap { busy_s: 0.030, picks: (300, 50), split_s: [0.003, 0.003, 0.008] },
        CpuSnap { busy_s: 0.054, picks: (500, 110), split_s: [0.007, 0.006, 0.015] },
    );
    // 1 step at B=4: busy=40ms, picks=200/400 (50%), split=[8ms, 4ms, 12ms]
    prof.record_step_cpu(
        4,
        CpuSnap { busy_s: 0.054, picks: (500, 110), split_s: [0.007, 0.006, 0.015] },
        CpuSnap { busy_s: 0.094, picks: (900, 310), split_s: [0.015, 0.010, 0.027] },
    );

    let mut ev1 = std::collections::BTreeMap::new();
    ev1.insert("steps", 1.0);
    ev1.insert("0d kv", 0.3);
    let mut evb = std::collections::BTreeMap::new();
    let mut b2 = std::collections::BTreeMap::new();
    b2.insert("steps", 2.0);
    b2.insert("0d kv", 1.2);
    let mut b4 = std::collections::BTreeMap::new();
    b4.insert("steps", 1.0);
    b4.insert("0d kv", 2.1);
    evb.insert(2, b2);
    evb.insert(4, b4);

    let lines = prof.flush_lines(Some(&ev1), Some(&evb));
    assert!(lines.contains(&"DSX_PROFILE_CPU busy_ms_per_step=10.000000 picks_percent=10.000000 idle_ms_per_step=1.000000 prep_ms_per_step=2.000000 forward_ms_per_step=3.000000".to_string()), "lines={lines:#?}");
    assert!(lines.contains(&"DSX_PROFILE_BATCH_CPU batch=2 busy_ms_per_step=22.000000 picks_percent=25.000000 idle_ms_per_step=3.000000 prep_ms_per_step=2.000000 forward_ms_per_step=6.000000".to_string()), "lines={lines:#?}");
    assert!(lines.contains(&"DSX_PROFILE_BATCH_CPU batch=4 busy_ms_per_step=40.000000 picks_percent=50.000000 idle_ms_per_step=8.000000 prep_ms_per_step=4.000000 forward_ms_per_step=12.000000".to_string()), "lines={lines:#?}");

    // Second flush with no new steps must emit nothing.
    assert!(prof.flush_lines(Some(&ev1), Some(&evb)).is_empty());
}
