//! DSX_ENGRAM_PERSIST=1: decode's engram rows gathered by persistent threads (one per AUX CPU, pinned once) instead of
//! a helper thread per token that spawns 8 more per engram layer. The main thread hashes both engram layers' rows at the
//! start of the token and publishes them, layer 1's first; the workers take rows by an atomic index and count each
//! layer's finished rows, so layer 1 waits only for its own rows while the later layer's finish behind layers 1..13.
//! Rows not in the page cache are NVMe reads: each worker first asks the kernel to read its share of the token's rows
//! ahead (madvise WILLNEED, all queued at once) before copying any (DSX_ENGRAM_WILLNEED=0 skips that).
//!
//! One publication carries 1..=`capacity_tokens()` tokens (`publish_batch`): the rows of a batched chat step
//! (`step_batch_chats`, one token per conversation) or of a verify pass (`verify_step_causal`, consecutive tokens of
//! one conversation) are known before layer 0 starts just as one token's are, so the same threads gather them while
//! the layers before the first Engram layer run (DSX_ENGRAM_PREFETCH, `StageGuard` below for the copy to the GPU).
//! Staging layout of a publication: `[layer][token][rows per token][dim]` f32, layer `l` at `l * tokens * per * dim`
//! (one token: the layout it always had).
//!
//! Each publication is its own `Job` (row ids, claim index, per-layer counts). A worker that is late leaving an
//! earlier publication holds that publication's `Job`, whose rows are all claimed, so it can neither claim nor
//! misread a row of the next one (whose token count, and so layer boundaries, may differ).
use crate::model::Model;
use anyhow::{Result, bail};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

#[cfg(unix)]
unsafe extern "C" {
    fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
    fn mincore(addr: *mut std::ffi::c_void, len: usize, vec: *mut u8) -> i32;
}
#[cfg(windows)]
#[repr(C)]
struct MemoryRangeEntry {
    addr: *mut std::ffi::c_void,
    len: usize,
}
#[cfg(windows)]
unsafe extern "system" {
    fn GetCurrentProcess() -> isize;
    fn PrefetchVirtualMemory(process: isize, n: usize, entries: *const MemoryRangeEntry, flags: u32) -> i32;
}
/// Windows: no mincore; DSX_PROF's count of rows not in the page cache stays 0 there
#[cfg(windows)]
unsafe fn mincore(_addr: *mut std::ffi::c_void, _len: usize, _vec: *mut u8) -> i32 {
    -1
}
#[cfg(unix)]
const MADV_WILLNEED: i32 = 3;
const PAGE: usize = 4096;
/// rows a publication gathers, at most (DeepSeek-V4.1-Flash: 2 layers x 24 rows per token, so 8 tokens = 384 rows;
/// batched chat steps run up to 8 rows)
const MAX_ROWS: usize = 384;

fn pages(b: &[u8]) -> (*mut std::ffi::c_void, usize) {
    let a = b.as_ptr() as usize & !(PAGE - 1);
    let e = (b.as_ptr() as usize + b.len()).div_ceil(PAGE) * PAGE;
    (a as *mut std::ffi::c_void, e - a)
}

/// A hint for tiny batches only. A miss, unsupported platform, or unusually
/// wide row keeps the parallel cold-read path. Eviction after this test can
/// delay the read but cannot change its result.
#[cfg(feature = "cuda")]
pub(crate) fn row_cached(row: &[u8]) -> bool {
    let (addr, len) = pages(row);
    let mut state = [0u8; 2];
    let n = len / PAGE;
    // As in the persistent worker, pages() covers the full mapped row.
    // mincore writes one byte per page, including a possible straddling page.
    (1..=state.len()).contains(&n)
        && unsafe { mincore(addr, len, state.as_mut_ptr()) } == 0
        && state[..n].iter().all(|v| v & 1 != 0)
}

/// where the rows come from: the model's engram tables, or a test table
pub trait RowSource: Send + Sync {
    /// (engram layers, rows per layer per token, row width)
    fn shape(&self) -> (usize, usize, usize);
    /// layer `l`'s rows for the token history `hist`
    fn hashes(&self, hist: &[i64], l: usize) -> Vec<u64>;
    /// the bytes row(l, r) reads (for readahead and residency)
    fn row_bytes(&self, l: usize, r: usize) -> &[u8];
    fn row(&self, l: usize, r: usize, out: &mut [f32]);
}

struct ModelRows {
    m: &'static Model,
    tabs: Vec<crate::model::EngramLayer<'static>>,
}

impl RowSource for ModelRows {
    fn shape(&self) -> (usize, usize, usize) {
        let c = &self.m.cfg;
        (c.engram_layers.len(), (c.engram_ngram - 1) * c.engram_heads, c.engram_dim)
    }
    fn hashes(&self, hist: &[i64], l: usize) -> Vec<u64> {
        self.m.engram_hashes_for(hist, l)
    }
    fn row_bytes(&self, l: usize, r: usize) -> &[u8] {
        self.tabs[l].row_bytes(r)
    }
    fn row(&self, l: usize, r: usize, out: &mut [f32]) {
        self.tabs[l].row(r, out)
    }
}

/// Raw base pointer to the staging buffer (`[layers][tokens * per][dim]` f32 for the current publication).
///
/// # Safety invariants
/// - Points to a valid, properly aligned writable buffer of at least `len` `f32` elements whose
///   backing allocation is kept alive by `Shared::_out_owner` until the last worker drops
///   `Arc<Shared>` (even after `EngramGather::drop` detaches a wedged worker).
/// - Each worker only creates `&mut [f32]` for a single row index `i` exclusively claimed via
///   its publication's `Job::next.fetch_add(1, AcqRel)` (disjoint slice `[i * dim .. (i + 1) * dim]`).
/// - Readers only read layer `l`'s range `[l * lrows * dim .. (l + 1) * lrows * dim]` after
///   `wait(l)` observes `done[l] == lrows` (Acquire) and before the next `publish(&mut self, ...)`.
#[derive(Clone, Copy)]
struct OutPtr {
    ptr: *mut f32,
    len: usize,
}

// SAFETY: Concurrent writes are partitioned into strictly disjoint per-row ranges claimed
// atomically via `Job::next`, synchronized with readers via `Job::done[l]` (Release/Acquire)
// and across publications via `publish(&mut self)`'s exclusive access and bounded drain of the
// previous `Job` before the next one is handed out.
unsafe impl Send for OutPtr {}
unsafe impl Sync for OutPtr {}

impl OutPtr {
    /// Construct an exclusive mutable slice for a single claimed row `i` (`dim` `f32`s).
    ///
    /// # Safety
    /// - `i` must have been uniquely claimed by the caller within the current publication, so no
    ///   other thread reads or writes `[i * dim .. (i + 1) * dim]`.
    /// - `(i + 1) * dim <= self.len` (validated at construction and per publication).
    #[inline]
    unsafe fn row_mut<'a>(self, i: usize, dim: usize) -> &'a mut [f32] {
        let end = (i + 1) * dim;
        assert!(end <= self.len, "engram gather: row slice {end} exceeds output len {}", self.len);
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(i * dim), dim) }
    }
}

/// Heap-allocated `f32` staging buffer backing safe owner-managed [`EngramGather`] instances.
struct OwnedStaging {
    data: Box<[std::cell::UnsafeCell<f32>]>,
}

// SAFETY: Workers write strictly disjoint per-row slices claimed atomically via `Job::next`,
// and readers only observe layer `l` after `wait(l)` succeeds and before the next `publish(&mut self)`.
unsafe impl Send for OwnedStaging {}
unsafe impl Sync for OwnedStaging {}

impl OwnedStaging {
    fn new(len: usize) -> Arc<Self> {
        let data: Vec<std::cell::UnsafeCell<f32>> = (0..len).map(|_| std::cell::UnsafeCell::new(0.0)).collect();
        Arc::new(Self { data: data.into_boxed_slice() })
    }

    fn as_mut_ptr(&self) -> *mut f32 {
        // `UnsafeCell<f32>` is `#[repr(transparent)]` over `f32`.
        self.data.as_ptr() as *mut f32
    }

    fn len(&self) -> usize {
        self.data.len()
    }
}

/// Default bounded wait/drain budget for `publish()` and `wait()`.
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(10);

/// One publication: the rows of 1..=`cap_tokens` tokens. Immutable but for its claim index and counts, and never
/// reused: a worker holds the `Job` it is working on, so nothing a later publication does reaches it.
struct Job {
    /// which publication this is (1, 2, ...): a worker gathers each once
    id: u64,
    /// rows per layer (tokens x rows per token)
    lrows: usize,
    /// row ids, `[layer][token][rows per token]`
    rows: Box<[u64]>,
    /// next unclaimed index into `rows`
    next: AtomicUsize,
    /// finished rows per layer
    done: Box<[AtomicUsize]>,
    /// DSX_PROF: rows not resident when gathered, the publication time and each layer's gather time since then (ns)
    cold: AtomicU32,
    t_pub: u64,
    t_done: Box<[AtomicU64]>,
}

struct Shared {
    src: Box<dyn RowSource>,
    /// Keeps the staging allocation backing `out` alive until every worker finishes and drops
    /// its `Arc<Shared>`, preventing use-after-free even if `EngramGather::drop` detaches a
    /// wedged worker and the caller drops its own handle.
    _out_owner: Arc<dyn Send + Sync>,
    out: OutPtr,
    per: usize,
    layers: usize,
    dim: usize,
    /// most tokens one publication may carry (what `out` and `MAX_ROWS` hold)
    cap_tokens: usize,
    willneed: bool,
    timeout: Duration,
    /// bumped after `job` is replaced
    generation: AtomicU64,
    /// the current publication (held only to swap it in or clone it out)
    job: Mutex<Option<Arc<Job>>>,
    prof: bool,
    epoch: Instant,
    stop: AtomicBool,
    /// set permanently on worker panic or bounded wait/drain timeout
    poisoned: AtomicBool,
    /// workers that have left `worker` (counted on every way out, a panic included): what `Drop` waits on, bounded
    exited: Mutex<usize>,
    exit_cv: Condvar,
}

impl Shared {
    fn job(&self) -> Option<Arc<Job>> {
        // the lock is never held across a panic point; a poisoned lock still guards a valid value
        self.job.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }
}

pub struct EngramGather {
    sh: Arc<Shared>,
    /// the publication `wait` and `stats` refer to (the publisher's own handle: no lock on the token's path)
    cur: Option<Arc<Job>>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl EngramGather {
    /// Raw-pointer constructor backed by an `Arc` owner token (e.g. `Arc<HostBuf>` in `GpuModel`)
    /// so `GpuModel` never constructs a whole-buffer `&mut [f32]` over `eng_host` and workers
    /// detached by a drop can never outlive the staging allocation or `Model`.
    ///
    /// Taking `m: &'static Model` proves at compile time (with zero lifetime extension) that any
    /// detached worker reading `m` after the drop can never outlive `Model`.
    ///
    /// # Safety
    /// - `out` must be non-null, properly aligned for `f32`, and point to a writable allocation of
    ///   at least `out_len` `f32` elements kept alive for as long as `out_owner` is not dropped.
    /// - Outside `EngramGather`, callers may only read layer `l`'s slice (`layer_span(l)`)
    ///   after `wait(l)` returns `Ok(())` and before the next `publish(&mut self, ...)`.
    pub unsafe fn new_raw(
        m: &'static Model,
        out: *mut f32,
        out_len: usize,
        out_owner: Arc<dyn Send + Sync>,
        prof: bool,
    ) -> Result<EngramGather> {
        let tabs = m.engram.as_ref().ok_or_else(|| anyhow::anyhow!("no engram tables"))?;
        let tabs = (0..m.cfg.engram_layers.len()).map(|l| tabs.layer(l, m.cfg.engram_dim)).collect::<Result<Vec<_>>>()?;
        unsafe { Self::with_source_raw(Box::new(ModelRows { m, tabs }), out, out_len, out_owner, prof, &crate::cpu::pool::topology().aux, DEFAULT_TIMEOUT) }
    }

    /// Safe owner-backed constructor: allocates an `Arc`-owned staging buffer inside `Shared` and
    /// spawns one worker per CPU in `cpus` (each pinned to its CPU). Read completed layers via
    /// [`EngramGather::wait_layer`]. One token per publication (`with_source_tokens` for more).
    pub fn with_source(src: Box<dyn RowSource>, prof: bool, cpus: &[usize]) -> Result<EngramGather> {
        Self::with_source_timeout(src, prof, cpus, DEFAULT_TIMEOUT)
    }

    /// Safe owner-backed constructor with a custom bounded timeout for `publish()` drain and
    /// `wait()` / `wait_layer()` (useful in tests).
    pub fn with_source_timeout(
        src: Box<dyn RowSource>,
        prof: bool,
        cpus: &[usize],
        timeout: Duration,
    ) -> Result<EngramGather> {
        Self::with_source_tokens(src, prof, cpus, timeout, 1)
    }

    /// Safe owner-backed constructor for publications of up to `max_tokens` tokens (`publish_batch`).
    pub fn with_source_tokens(
        src: Box<dyn RowSource>,
        prof: bool,
        cpus: &[usize],
        timeout: Duration,
        max_tokens: usize,
    ) -> Result<EngramGather> {
        let (layers, per, dim) = src.shape();
        let total_rows = layers
            .checked_mul(per)
            .and_then(|n| n.checked_mul(max_tokens))
            .ok_or_else(|| anyhow::anyhow!("engram gather: row count overflow"))?;
        let total_elems = total_rows.checked_mul(dim).ok_or_else(|| anyhow::anyhow!("engram gather: element count overflow"))?;
        if max_tokens == 0 || total_rows > MAX_ROWS {
            bail!("engram gather: {layers} x {per} rows x {max_tokens} tokens do not fit");
        }
        let owner = OwnedStaging::new(total_elems);
        let ptr = owner.as_mut_ptr();
        let len = owner.len();
        // SAFETY: `owner` is a freshly allocated `OwnedStaging` of `len == total_elems` `f32`s,
        // kept alive inside `Shared::_out_owner` until the last worker drops `Arc<Shared>`, and
        // no external code holds a pointer to it.
        unsafe { Self::with_source_raw(src, ptr, len, owner, prof, cpus, timeout) }
    }

    /// Raw-pointer constructor with an explicit `out_owner` token and bounded timeout. A publication may carry as
    /// many tokens as `out_len` (and `MAX_ROWS`) hold: `capacity_tokens()`.
    ///
    /// # Safety
    /// - `out` must be non-null, properly aligned for `f32`, and point to a writable allocation of
    ///   at least `out_len` `f32` elements kept alive for as long as `out_owner` is not dropped
    ///   (including after an `EngramGather::drop` that detached workers still inside a row).
    /// - No other code may concurrently mutate `out`, and callers may only read layer `l`'s range
    ///   after `wait(l)` returns `Ok(())` and before the next `publish(&mut self, ...)`.
    pub unsafe fn with_source_raw(
        src: Box<dyn RowSource>,
        out: *mut f32,
        out_len: usize,
        out_owner: Arc<dyn Send + Sync>,
        prof: bool,
        cpus: &[usize],
        timeout: Duration,
    ) -> Result<EngramGather> {
        let (layers, per, dim) = src.shape();
        if cpus.is_empty() {
            bail!("engram gather: no CPUs to run the gather workers on");
        }
        if out.is_null() {
            bail!("engram gather: null output pointer");
        }
        let token_rows = layers.checked_mul(per).ok_or_else(|| anyhow::anyhow!("engram gather: row count overflow"))?;
        let token_elems = token_rows.checked_mul(dim).ok_or_else(|| anyhow::anyhow!("engram gather: element count overflow"))?;
        // a source without rows (no Engram layers) gathers nothing: its publications are empty
        let cap_tokens = if token_elems == 0 { 1 } else { (out_len / token_elems).min(MAX_ROWS / token_rows) };
        if cap_tokens == 0 {
            bail!("engram gather: {layers} x {per} rows do not fit");
        }
        let sh = Arc::new(Shared {
            src,
            _out_owner: out_owner,
            out: OutPtr { ptr: out, len: out_len },
            per,
            layers,
            dim,
            cap_tokens,
            willneed: !std::env::var("DSX_ENGRAM_WILLNEED").is_ok_and(|v| v == "0"),
            timeout,
            generation: AtomicU64::new(0),
            job: Mutex::new(None),
            prof,
            epoch: Instant::now(),
            stop: AtomicBool::new(false),
            poisoned: AtomicBool::new(false),
            exited: Mutex::new(0),
            exit_cv: Condvar::new(),
        });
        // Build `EngramGather` before spawning so any mid-loop spawn failure runs `Drop`
        // and stops/joins all previously spawned workers cleanly.
        let mut eg = EngramGather { sh: sh.clone(), cur: None, threads: Vec::with_capacity(cpus.len()) };
        for (w, &cpu) in cpus.iter().enumerate() {
            let (sh_w, nw) = (sh.clone(), cpus.len());
            let handle = std::thread::Builder::new()
                .name(format!("engram{w}"))
                .spawn(move || worker(&sh_w, w, nw, cpu))
                .map_err(anyhow::Error::from)?;
            eg.threads.push(handle);
        }
        Ok(eg)
    }

    /// True if a worker panicked or a bounded drain/wait timed out.
    pub fn is_poisoned(&self) -> bool {
        self.sh.poisoned.load(Acquire)
    }

    /// Most tokens one `publish_batch` may carry.
    pub fn capacity_tokens(&self) -> usize {
        self.sh.cap_tokens
    }

    /// The gather threads (they live as long as `self`: a publication starts none).
    pub fn workers(&self) -> usize {
        self.threads.len()
    }

    /// Bounded wait until `job`'s layer `l` is complete; a timeout poisons the gather.
    fn wait_done(&self, job: &Job, l: usize, what: &str) -> Result<()> {
        let sh = &*self.sh;
        let t0 = Instant::now();
        let mut spins = 0u32;
        while job.done[l].load(Acquire) < job.lrows {
            if sh.poisoned.load(Acquire) {
                bail!("engram gather: worker panicked while {what} layer {l}");
            }
            if t0.elapsed() > sh.timeout {
                sh.poisoned.store(true, Release);
                sh.stop.store(true, Release);
                bail!("engram gather: {what} layer {l}: rows not done after {:?}", sh.timeout);
            }
            if spins < 4096 {
                std::hint::spin_loop();
                spins += 1;
            } else if t0.elapsed() < Duration::from_millis(2) {
                std::thread::yield_now();
            } else {
                std::thread::sleep(Duration::from_micros(100));
            }
        }
        if sh.poisoned.load(Acquire) {
            bail!("engram gather: worker panicked while {what} layer {l}");
        }
        Ok(())
    }

    /// hash this token's rows (layer 1's first) and hand them to the workers; if a previous token returned early before
    /// waiting on every engram layer, finish waiting on its in-flight rows first with a bounded deadline so `out` is
    /// never written concurrently by two tokens. Takes `&mut self` so concurrent publishers are impossible at compile
    /// time. If poisoned or the drain times out, marks poisoned and returns `Err` without publishing or touching
    /// `out`.
    pub fn publish(&mut self, hist: &[i64]) -> Result<()> {
        self.publish_batch(&[hist])
    }

    /// `publish` for the tokens of one batched step: `hists[t]` is token `t`'s history (its own token last). Every
    /// layer's rows land as `[token][rows per token][dim]`, layer 1's first. `hists.len()` in
    /// 1..=`capacity_tokens()`; anything else is refused before the previous publication is touched.
    pub fn publish_batch<H: AsRef<[i64]>>(&mut self, hists: &[H]) -> Result<()> {
        let sh = &*self.sh;
        if sh.poisoned.load(Acquire) {
            bail!("engram gather: poisoned by earlier timeout or worker panic");
        }
        let tokens = hists.len();
        if tokens == 0 || tokens > sh.cap_tokens {
            bail!("engram gather: {tokens} tokens in one publication (1..={} fit)", sh.cap_tokens);
        }
        if let Some(prev) = self.cur.as_deref() {
            for l in 0..sh.layers {
                self.wait_done(prev, l, "draining prior generation")?;
            }
        }
        let lrows = tokens * sh.per;
        let mut rows = Vec::with_capacity(sh.layers * lrows);
        for l in 0..sh.layers {
            for h in hists {
                let ids = sh.src.hashes(h.as_ref(), l);
                if ids.len() != sh.per {
                    bail!("engram gather: layer {l} hashed {} rows, {} expected", ids.len(), sh.per);
                }
                rows.extend_from_slice(&ids);
            }
        }
        let job = Arc::new(Job {
            id: sh.generation.load(Relaxed) + 1,
            lrows,
            rows: rows.into_boxed_slice(),
            next: AtomicUsize::new(0),
            done: (0..sh.layers).map(|_| AtomicUsize::new(0)).collect(),
            cold: AtomicU32::new(0),
            t_pub: if sh.prof { sh.epoch.elapsed().as_nanos() as u64 } else { 0 },
            t_done: (0..sh.layers).map(|_| AtomicU64::new(0)).collect(),
        });
        *sh.job.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(job.clone());
        self.cur = Some(job);
        sh.generation.fetch_add(1, Release);
        for t in &self.threads {
            t.thread().unpark();
        }
        Ok(())
    }

    /// wait until engram layer `l`'s rows are in `out`
    pub fn wait(&self, l: usize) -> Result<()> {
        let sh = &*self.sh;
        if sh.poisoned.load(Acquire) {
            bail!("engram gather: poisoned by earlier timeout or worker panic");
        }
        if l >= sh.layers {
            bail!("engram gather: layer {l} out of range (layers={})", sh.layers);
        }
        let Some(job) = self.cur.as_deref() else {
            bail!("engram gather: wait for layer {l} with nothing published");
        };
        self.wait_done(job, l, "waiting for")
    }

    /// (offset, length) in `f32`s of layer `l`'s rows of the current publication inside the staging buffer
    /// (`[token][rows per token][dim]`); `None` before the first publication or for a layer out of range.
    pub fn layer_span(&self, l: usize) -> Option<(usize, usize)> {
        let job = self.cur.as_deref()?;
        (l < self.sh.layers).then(|| (l * job.lrows * self.sh.dim, job.lrows * self.sh.dim))
    }

    /// Wait until engram layer `l`'s rows are ready and return a shared slice over them.
    /// Because [`Self::publish`] requires `&mut self`, no new generation can overwrite the buffer
    /// while the returned slice is borrowed.
    pub fn wait_layer(&self, l: usize) -> Result<&[f32]> {
        self.wait(l)?;
        let sh = &*self.sh;
        let (off, len) = self.layer_span(l).expect("waited on a published layer");
        // SAFETY: `wait(l)` observed `done[l] == lrows` (Acquire) and `l < sh.layers`, so all
        // workers finished writing layer `l`; `publish(&mut self)` cannot run while `&self` is
        // borrowed; `sh._out_owner` keeps `sh.out` alive for `&self`; `off + len <= sh.out.len`
        // because a publication carries at most `cap_tokens` tokens.
        Ok(unsafe { std::slice::from_raw_parts(sh.out.ptr.add(off), len) })
    }

    /// DSX_PROF: (rows that were not in the page cache, layer `l`'s gather time in s) for the last token
    pub fn stats(&self, l: usize) -> (u32, f64) {
        match self.cur.as_deref() {
            Some(job) if l < job.t_done.len() => (job.cold.load(Relaxed), job.t_done[l].load(Relaxed) as f64 * 1e-9),
            _ => (0, 0.0),
        }
    }
}

/// What a gather that was already poisoned still waits for its threads when dropped: the timeout that poisoned it
/// was its full budget, and a thread that panicked or saw the poison is leaving anyway.
const POISONED_GRACE: Duration = Duration::from_millis(100);

impl Drop for EngramGather {
    /// Stops the threads and waits for them to leave, bounded, whether or not the gather was poisoned before: a
    /// pass that failed elsewhere (a CUDA error before its `wait`) drops a gather nobody timed out on, and one of
    /// its threads may be inside a row read that does not return. Threads that left are joined. One still inside a
    /// row after the bound is detached: it holds its own `Arc<Shared>` (the row source and the staging allocation),
    /// so what it reads and writes stays alive until it ends, and it claims no further row (`stop`).
    fn drop(&mut self) {
        let sh = &*self.sh;
        let grace = if sh.poisoned.load(Acquire) { sh.timeout.min(POISONED_GRACE) } else { sh.timeout };
        sh.stop.store(true, Release);
        for t in &self.threads {
            t.thread().unpark();
        }
        let (n, deadline) = (self.threads.len(), Instant::now() + grace);
        // never held across a panic point; a poisoned lock still guards a valid count
        let mut exited = sh.exited.lock().unwrap_or_else(PoisonError::into_inner);
        while *exited < n {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            exited = sh.exit_cv.wait_timeout(exited, left).unwrap_or_else(PoisonError::into_inner).0;
        }
        let all = *exited >= n;
        drop(exited);
        if !all {
            sh.poisoned.store(true, Release);
        }
        for t in self.threads.drain(..) {
            // a counted thread has nothing left to do but return: joining it does not block
            if all || t.is_finished() {
                let _ = t.join();
            }
        }
    }
}

/// Runs on every way out of a gather worker: counts the exit for `Drop`, and after a panic marks the shared state
/// poisoned and stops the sibling workers.
struct PanicGuard<'a> {
    sh: &'a Shared,
    armed: bool,
}

impl Drop for PanicGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.sh.poisoned.store(true, Release);
            self.sh.stop.store(true, Release);
        }
        *self.sh.exited.lock().unwrap_or_else(PoisonError::into_inner) += 1;
        self.sh.exit_cv.notify_all();
    }
}

fn worker(sh: &Shared, w: usize, nw: usize, cpu: usize) {
    let mut guard = PanicGuard { sh, armed: true };
    crate::cpu::pool::pin_to_set(&[cpu]);
    let (mut seen, mut last) = (0u64, 0u64);
    loop {
        // wait for a job: spin briefly, then park (unpark() from publish wakes it)
        let mut spins = 0u32;
        loop {
            if sh.stop.load(Acquire) || sh.poisoned.load(Acquire) {
                guard.armed = false;
                return;
            }
            let g = sh.generation.load(Acquire);
            if g != seen {
                seen = g;
                break;
            }
            if spins < 4096 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::park_timeout(Duration::from_millis(50));
            }
        }
        // the publication behind this generation, or a later one when this thread was slow to look (the later
        // generation then finds it already gathered)
        if let Some(job) = sh.job().filter(|job| job.id != last) {
            last = job.id;
            gather(sh, &job, w, nw);
        }
    }
}

/// One worker's part of one publication: queue the reads of its share of the rows, then copy rows as it claims them.
fn gather(sh: &Shared, job: &Job, w: usize, nw: usize) {
    let hd = sh.dim;
    let n = job.rows.len();
    let row_of = |i: usize| (i / job.lrows, job.rows[i] as usize);
    if sh.willneed || sh.prof {
        // this worker's share of the token's rows (layer 1's first): DSX_PROF counts the ones not in the page cache
        // (rows another worker already copied count as cached), then the reads are queued before blocking on any
        // Windows: PrefetchVirtualMemory returns only after it has queued the reads, so the worker's ranges go in one
        // call (48 one-page calls 4.4-4.9 ms, one 48-entry call 0.7-0.9 ms)
        #[cfg(windows)]
        let mut ranges: Vec<MemoryRangeEntry> = vec![];
        for i in (w..n).step_by(nw) {
            if sh.stop.load(Acquire) || sh.poisoned.load(Acquire) {
                break;
            }
            let (l, r) = row_of(i);
            let (a, len) = pages(sh.src.row_bytes(l, r));
            if sh.prof {
                let mut v = vec![0u8; len / PAGE];
                if unsafe { mincore(a, len, v.as_mut_ptr()) } == 0 && v.iter().any(|&b| b & 1 == 0) {
                    job.cold.fetch_add(1, Relaxed);
                }
            }
            #[cfg(unix)]
            if sh.willneed {
                unsafe { madvise(a, len, MADV_WILLNEED) };
            }
            #[cfg(windows)]
            if sh.willneed {
                ranges.push(MemoryRangeEntry { addr: a, len });
            }
        }
        #[cfg(windows)]
        if !ranges.is_empty() {
            unsafe { PrefetchVirtualMemory(GetCurrentProcess(), ranges.len(), ranges.as_ptr(), 0) };
        }
    }
    loop {
        if sh.stop.load(Acquire) || sh.poisoned.load(Acquire) {
            break;
        }
        let i = job.next.fetch_add(1, AcqRel);
        if i >= n {
            break;
        }
        let (l, r) = row_of(i);
        // SAFETY: `i < n = layers * lrows` was exclusively claimed via atomic fetch_add on this
        // publication's own counter, so `[i * hd .. (i + 1) * hd]` is strictly disjoint from every
        // other worker's claimed row and from any reader (which waits for `done[l] == lrows` before
        // reading layer `l`). `publish` hands out a new `Job` only after every row of this one is
        // done, so no row of two publications is ever written at once. Bounds
        // `(i + 1) * hd <= cap_tokens * layers * per * hd <= sh.out.len` hold by `cap_tokens`.
        let row_out = unsafe { sh.out.row_mut(i, hd) };
        sh.src.row(l, r, row_out);
        // AcqRel: each count takes over the rows counted before it, so the reader that sees the last count sees
        // every row of the layer
        if job.done[l].fetch_add(1, AcqRel) + 1 == job.lrows && sh.prof {
            job.t_done[l].store((sh.epoch.elapsed().as_nanos() as u64).saturating_sub(job.t_pub), Relaxed);
        }
    }
}

/// DSX_ENGRAM_PREFETCH (on by default; `0` turns it off, as it always has for prompt chunks) and
/// DSX_ENGRAM_PREFETCH_STEP (`0` turns off only the decode side: batched chat steps and verify passes gather on
/// per-pass threads and one-token steps copy unguarded, exactly as before, while prompt chunks keep their prefetch;
/// the control arm of an A/B on decode).
pub fn step_prefetch_enabled(prefetch: Option<&str>, step: Option<&str>) -> bool {
    let off = |v: Option<&str>| matches!(v.map(str::trim), Some("0"));
    !off(prefetch) && !off(step)
}

/// Whether a batched chat step or verify pass of `tokens` rows hands its Engram rows to the persistent threads
/// (`capacity`: the tokens one of their publications holds, `None` without DSX_ENGRAM_PERSIST). Otherwise the pass
/// gathers on its own threads, as it did before.
pub fn batch_on_persistent(enabled: bool, engram_layers: usize, capacity: Option<usize>, tokens: usize) -> bool {
    enabled && engram_layers > 0 && capacity.is_some_and(|cap| (1..=cap).contains(&tokens))
}

/// A helper thread that is joined when this is dropped: on every way out of the scope that started it, an early
/// error return included, the thread has ended before the scope's caller runs again. For a thread that writes a
/// buffer the next step reuses (the one-token step's Engram helper without DSX_ENGRAM_PERSIST=1).
pub struct JoinOnDrop<T>(Option<std::thread::JoinHandle<T>>);

impl<T> JoinOnDrop<T> {
    pub fn new(handle: std::thread::JoinHandle<T>) -> Self {
        JoinOnDrop(Some(handle))
    }

    /// Wait for the thread and take its result (`Err`: it panicked).
    pub fn join(mut self) -> std::thread::Result<T> {
        self.0.take().expect("joined at most once").join()
    }
}

impl<T> Drop for JoinOnDrop<T> {
    fn drop(&mut self) {
        if let Some(handle) = self.0.take() {
            // the result of a helper nobody waited for is of no use; its panic must not become this thread's
            let _ = handle.join();
        }
    }
}

/// The GPU side of a staged upload: what `StageGuard` needs of the device, so its ordering is tested without one.
pub trait StageOps {
    /// Queue an asynchronous copy of `bytes` at `src` (pinned staging) to `dst` on the main stream.
    fn h2d(&mut self, dst: u64, src: *const u8, bytes: usize) -> Result<()>;
    /// Mark the main stream right behind the copy just queued.
    fn record_done(&mut self) -> Result<()>;
    /// True once the mark has been reached (never blocks).
    fn is_done(&mut self) -> Result<bool>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StageState {
    /// no copy out of the staging buffer is outstanding
    Clear,
    /// a copy was queued and marked; the mark has not been seen reached yet
    InFlight,
    /// a copy may have been queued without a mark behind it: its end cannot be observed
    Unknown,
}

/// Keeps the pinned staging buffer and the asynchronous copies out of it apart. A copy queued with
/// `cuMemcpyHtoDAsync` reads the staging bytes when the stream reaches it, which can be after the call returns and
/// after the step that queued it has gone on; the gather threads write the same bytes at the next publication.
///
/// Invariant: between `upload` and the next successful `quiesce`, nothing may write the staging buffer. Callers
/// run `quiesce` immediately before every publication (the only writer), and it returns `Ok` only once the stream
/// has passed a mark recorded right behind the last copy. It does not lean on the step having ended with a stream
/// synchronization, and it never blocks without bound: an unfinished copy after `timeout`, or a copy whose mark
/// could not be recorded, is an error (the caller then stops using the engine) rather than a wait or an overwrite.
pub struct StageGuard {
    state: std::cell::Cell<StageState>,
    timeout: Duration,
}

impl Default for StageGuard {
    fn default() -> Self {
        Self::new(DEFAULT_TIMEOUT)
    }
}

impl StageGuard {
    pub fn new(timeout: Duration) -> Self {
        Self { state: std::cell::Cell::new(StageState::Clear), timeout }
    }

    /// True when no copy out of the staging buffer is outstanding as far as the guard has observed.
    pub fn is_clear(&self) -> bool {
        self.state.get() == StageState::Clear
    }

    /// Queue the copy and mark the stream behind it. The buffer counts as in use from before the copy is queued:
    /// if either call fails, it stays in use for good (`quiesce` refuses).
    pub fn upload(&self, ops: &mut impl StageOps, dst: u64, src: *const u8, bytes: usize) -> Result<()> {
        self.state.set(StageState::Unknown);
        ops.h2d(dst, src, bytes)?;
        ops.record_done()?;
        self.state.set(StageState::InFlight);
        Ok(())
    }

    /// Wait (bounded) until every copy queued through `upload` has left the staging buffer.
    pub fn quiesce(&self, ops: &mut impl StageOps) -> Result<()> {
        match self.state.get() {
            StageState::Clear => return Ok(()),
            StageState::Unknown => bail!("engram staging: an upload's completion was never marked; the buffer cannot be reused"),
            StageState::InFlight => {}
        }
        let t0 = Instant::now();
        let mut spins = 0u32;
        loop {
            if ops.is_done()? {
                self.state.set(StageState::Clear);
                return Ok(());
            }
            if t0.elapsed() > self.timeout {
                bail!("engram staging: upload still in flight after {:?}", self.timeout);
            }
            if spins < 4096 {
                std::hint::spin_loop();
                spins += 1;
            } else if t0.elapsed() < Duration::from_millis(2) {
                std::thread::yield_now();
            } else {
                std::thread::sleep(Duration::from_micros(100));
            }
        }
    }
}

#[cfg(all(test, feature = "cuda", target_os = "linux"))]
#[test]
fn tiny_batch_residency_checks_both_pages_and_rejects_oversize() {
    let data = vec![7u8; 4 * PAGE];
    let boundary = PAGE - (data.as_ptr() as usize % PAGE);
    // Fault in both pages, including the byte across the boundary.
    let row = &data[boundary - 1..boundary + 1];
    assert_eq!(std::hint::black_box(row), &[7, 7]);
    assert!(row_cached(row));
    assert!(!row_cached(&data));
}

#[cfg(test)]
mod stage_tests {
    use super::*;

    /// A device whose main stream reaches the mark behind a copy only after `polls_until_done` more queries, and
    /// that can be told to fail a call.
    #[derive(Default)]
    struct MockOps {
        log: Vec<&'static str>,
        fail_h2d: bool,
        fail_record: bool,
        fail_query: bool,
        polls_until_done: usize,
        never_done: bool,
    }

    impl StageOps for MockOps {
        fn h2d(&mut self, _dst: u64, _src: *const u8, _bytes: usize) -> Result<()> {
            self.log.push("h2d");
            if self.fail_h2d {
                bail!("cuMemcpyHtoDAsync: injected failure");
            }
            Ok(())
        }
        fn record_done(&mut self) -> Result<()> {
            self.log.push("record");
            if self.fail_record {
                bail!("cuEventRecord: injected failure");
            }
            Ok(())
        }
        fn is_done(&mut self) -> Result<bool> {
            self.log.push("query");
            if self.fail_query {
                bail!("cuEventQuery: injected failure");
            }
            if self.never_done || self.polls_until_done > 0 {
                self.polls_until_done = self.polls_until_done.saturating_sub(1);
                return Ok(false);
            }
            Ok(true)
        }
    }

    #[test]
    fn step_prefetch_flags() {
        // on by default; either flag at 0 turns the decode side off
        assert!(step_prefetch_enabled(None, None));
        assert!(step_prefetch_enabled(Some("1"), None));
        assert!(step_prefetch_enabled(Some(""), Some("")));
        assert!(step_prefetch_enabled(Some("1"), Some("1")));
        assert!(!step_prefetch_enabled(Some("0"), None));
        assert!(!step_prefetch_enabled(Some(" 0 "), Some("1")));
        assert!(!step_prefetch_enabled(None, Some("0")));
        assert!(!step_prefetch_enabled(Some("1"), Some(" 0 ")));
        assert!(!step_prefetch_enabled(Some("0"), Some("0")));
    }

    #[test]
    fn batch_route_falls_back_to_per_pass_threads() {
        // taken: switched on, Engram layers, persistent threads, 1..=capacity tokens
        for tokens in 1..=8 {
            assert!(batch_on_persistent(true, 2, Some(8), tokens));
        }
        assert!(!batch_on_persistent(true, 2, Some(8), 9));
        assert!(batch_on_persistent(true, 1, Some(4), 4));
        // DSX_ENGRAM_PREFETCH=0 / DSX_ENGRAM_PREFETCH_STEP=0: never, whatever else holds
        for tokens in 0..=8 {
            assert!(!batch_on_persistent(false, 2, Some(5), tokens));
        }
        // no persistent threads (DSX_ENGRAM_PERSIST unset), no Engram layers, or more tokens than a publication holds
        assert!(!batch_on_persistent(true, 2, None, 4));
        assert!(!batch_on_persistent(true, 0, Some(5), 4));
        assert!(!batch_on_persistent(true, 2, Some(5), 6));
        assert!(!batch_on_persistent(true, 2, Some(1), 2));
        assert!(!batch_on_persistent(true, 2, Some(5), 0));
    }

    #[test]
    fn stage_guard_is_clear_until_a_copy_is_queued() {
        let g = StageGuard::default();
        let mut ops = MockOps::default();
        assert!(g.is_clear());
        g.quiesce(&mut ops).unwrap();
        assert!(ops.log.is_empty(), "nothing outstanding: the device is not asked");
    }

    #[test]
    fn stage_guard_marks_behind_the_copy_and_waits_for_the_mark() {
        let g = StageGuard::default();
        let mut ops = MockOps { polls_until_done: 3, ..Default::default() };
        g.upload(&mut ops, 0x1000, std::ptr::null(), 64).unwrap();
        assert_eq!(ops.log, ["h2d", "record"], "the mark goes on the stream right behind the copy");
        assert!(!g.is_clear());
        // the staging buffer may be rewritten only after this returns: it does so only once the mark was reached
        g.quiesce(&mut ops).unwrap();
        assert_eq!(ops.log, ["h2d", "record", "query", "query", "query", "query"]);
        assert!(g.is_clear());
        // clear again: the next publication does not ask the device
        g.quiesce(&mut ops).unwrap();
        assert_eq!(ops.log.len(), 6);
    }

    #[test]
    fn stage_guard_covers_every_copy_of_a_pass_with_the_last_mark() {
        // two Engram layers: two copies, each marked; one wait covers both (the stream is in order)
        let g = StageGuard::default();
        let mut ops = MockOps::default();
        g.upload(&mut ops, 0x1000, std::ptr::null(), 64).unwrap();
        g.upload(&mut ops, 0x2000, std::ptr::null(), 64).unwrap();
        assert_eq!(ops.log, ["h2d", "record", "h2d", "record"]);
        assert!(!g.is_clear());
        g.quiesce(&mut ops).unwrap();
        assert!(g.is_clear());
    }

    #[test]
    fn stage_guard_refuses_reuse_when_a_copy_could_not_be_marked() {
        // the copy was queued, its mark was not: nothing can tell when the copy is done
        let g = StageGuard::default();
        let mut ops = MockOps { fail_record: true, ..Default::default() };
        assert!(g.upload(&mut ops, 0x1000, std::ptr::null(), 64).unwrap_err().to_string().contains("cuEventRecord"));
        assert!(!g.is_clear());
        ops.fail_record = false;
        let err = g.quiesce(&mut ops).unwrap_err();
        assert!(err.to_string().contains("never marked"), "unexpected error: {err:#}");
        assert!(!ops.log.contains(&"query"), "an unmarked copy is not waited on");
        assert!(g.quiesce(&mut ops).is_err(), "and stays refused");

        // the copy call itself failed: whether it was queued is unknown, so the buffer is not reused either
        let g = StageGuard::default();
        let mut ops = MockOps { fail_h2d: true, ..Default::default() };
        assert!(g.upload(&mut ops, 0x1000, std::ptr::null(), 64).is_err());
        assert_eq!(ops.log, ["h2d"], "no mark behind a copy that failed");
        assert!(g.quiesce(&mut ops).is_err());
    }

    #[test]
    fn stage_guard_wait_is_bounded_and_keeps_the_buffer_in_use() {
        let g = StageGuard::new(Duration::from_millis(40));
        let mut ops = MockOps { never_done: true, ..Default::default() };
        g.upload(&mut ops, 0x1000, std::ptr::null(), 64).unwrap();
        let t0 = Instant::now();
        let err = g.quiesce(&mut ops).unwrap_err();
        assert!(t0.elapsed() >= Duration::from_millis(40) && t0.elapsed() < Duration::from_secs(2), "not a bounded wait: {:?}", t0.elapsed());
        assert!(err.to_string().contains("still in flight"), "unexpected error: {err:#}");
        assert!(!g.is_clear(), "a copy that did not finish still owns the buffer");
        // the device caught up later: the buffer is free again
        ops.never_done = false;
        g.quiesce(&mut ops).unwrap();
        assert!(g.is_clear());
    }

    #[test]
    fn stage_guard_query_error_is_an_error_not_a_release() {
        let g = StageGuard::default();
        let mut ops = MockOps { fail_query: true, ..Default::default() };
        g.upload(&mut ops, 0x1000, std::ptr::null(), 64).unwrap();
        assert!(g.quiesce(&mut ops).unwrap_err().to_string().contains("cuEventQuery"));
        assert!(!g.is_clear());
    }

    /// The shape of the one-token step without DSX_ENGRAM_PERSIST=1: a helper is started, then the step fails
    /// before the layer that would have joined it.
    fn step_that_fails_in_layer_0(guarded: bool, wrote: &Arc<AtomicBool>, release: &Arc<AtomicBool>) -> Result<()> {
        let (w, r) = (wrote.clone(), release.clone());
        let helper = std::thread::spawn(move || {
            while !r.load(Acquire) {
                std::thread::sleep(Duration::from_millis(1));
            }
            // the helper's write to the staging buffer
            w.store(true, Release);
        });
        let _guard = guarded.then(|| JoinOnDrop::new(helper));
        if guarded {
            // the guard waits for the helper: let it finish a little after the step has started to fail
            let r = release.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(30));
                r.store(true, Release);
            });
        }
        bail!("layer 0 failed")
    }

    #[test]
    fn helper_is_joined_before_a_failing_step_returns() {
        let (wrote, release) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
        let t0 = Instant::now();
        assert!(step_that_fails_in_layer_0(true, &wrote, &release).is_err());
        assert!(wrote.load(Acquire), "the step returned while its helper had not written yet");
        assert!(t0.elapsed() >= Duration::from_millis(30));
        // without the guard the same step returns with its helper still to write: what the guard is for
        let (wrote, release) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
        assert!(step_that_fails_in_layer_0(false, &wrote, &release).is_err());
        assert!(!wrote.load(Acquire), "a detached helper cannot have written: nothing released it");
        release.store(true, Release);
        let t1 = Instant::now();
        while !wrote.load(Acquire) && t1.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(wrote.load(Acquire), "the detached helper writes after its step is gone");
    }

    #[test]
    fn helper_join_returns_its_result_and_reports_a_panic() {
        let ok = JoinOnDrop::new(std::thread::spawn(|| -> Result<u32> { Ok(7) }));
        assert_eq!(ok.join().expect("no panic").unwrap(), 7);
        let failed = JoinOnDrop::new(std::thread::spawn(|| -> Result<u32> { bail!("rows unreadable") }));
        assert!(failed.join().expect("no panic").unwrap_err().to_string().contains("rows unreadable"));
        let panicked = JoinOnDrop::new(std::thread::spawn(|| -> Result<u32> { panic!("helper panicked (expected in this test)") }));
        assert!(panicked.join().is_err());
    }

    #[test]
    fn dropping_a_panicked_helper_does_not_panic_the_step() {
        let done = Arc::new(AtomicBool::new(false));
        let d = done.clone();
        let guard = JoinOnDrop::new(std::thread::spawn(move || {
            d.store(true, Release);
            panic!("helper panicked (expected in this test)");
        }));
        drop(guard);
        assert!(done.load(Acquire));
    }
}
