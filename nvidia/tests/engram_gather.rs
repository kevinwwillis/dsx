//! engram_gather (DSX_ENGRAM_PERSIST=1) on a test table: a memory-mapped file of 2 layers x 4096 rows x 256 f32, 24
//! rows per layer per token. Checks that every token's rows land where the engram stage reads them, over many tokens
//! (layer 0 is read while layer 1's rows are still being written), and that rows dropped from the page cache count as
//! not cached. The ignored test times publish -> layer 0 ready next to the per-token threads it replaces:
//!   cargo test --release --test engram_gather -- --ignored --nocapture
//! Linux only: it drops pages with posix_fadvise and counts them with mincore.
#![cfg(unix)]
use dsx::engram_gather::{EngramGather, RowSource};
use std::cell::UnsafeCell;
use std::sync::{
    Arc, Condvar, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
use std::time::{Duration, Instant};

const LAYERS: usize = 2;
const PER: usize = 24;
const DIM: usize = 256;
const ROWS: usize = 4096;

unsafe extern "C" {
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
}

fn value(l: usize, r: usize, j: usize) -> f32 {
    (l * 5_000_000 + r * 1000 + j) as f32
}

struct MapRows {
    map: memmap2::Mmap,
    file: std::fs::File,
}

impl MapRows {
    fn new(name: &str) -> MapRows {
        let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
        let mut bytes = Vec::with_capacity(LAYERS * ROWS * DIM * 4);
        for l in 0..LAYERS {
            for r in 0..ROWS {
                for j in 0..DIM {
                    bytes.extend_from_slice(&value(l, r, j).to_le_bytes());
                }
            }
        }
        std::fs::write(&path, &bytes).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        file.sync_all().unwrap();
        let map = unsafe { memmap2::Mmap::map(&file).unwrap() };
        MapRows { map, file }
    }

    /// drop the file's pages from the page cache (they are clean after sync_all)
    fn evict(&self) {
        use std::os::fd::AsRawFd;
        unsafe { posix_fadvise(self.file.as_raw_fd(), 0, 0, 4) };
    }
}

fn hashes(hist: &[i64], l: usize) -> Vec<u64> {
    let t = *hist.last().unwrap() as u64;
    (0..PER as u64).map(|i| (t.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(i * 0x1234_5679 + l as u64 * 77) >> 17) % ROWS as u64).collect()
}

impl RowSource for MapRows {
    fn shape(&self) -> (usize, usize, usize) {
        (LAYERS, PER, DIM)
    }
    fn hashes(&self, hist: &[i64], l: usize) -> Vec<u64> {
        hashes(hist, l)
    }
    fn row_bytes(&self, l: usize, r: usize) -> &[u8] {
        let o = ((l * ROWS) + r) * DIM * 4;
        &self.map[o..o + DIM * 4]
    }
    fn row(&self, l: usize, r: usize, out: &mut [f32]) {
        for (j, o) in out.iter_mut().enumerate() {
            *o = f32::from_le_bytes(self.row_bytes(l, r)[j * 4..j * 4 + 4].try_into().unwrap());
        }
    }
}

fn check_layer(o: &[f32], hist: &[i64], l: usize) {
    assert_eq!(o.len(), PER * DIM);
    for (i, &r) in hashes(hist, l).iter().enumerate() {
        for j in [0, 1, DIM / 2, DIM - 1] {
            assert_eq!(o[i * DIM + j], value(l, r as usize, j), "token {}, layer {l}, row {i}", hist.len());
        }
    }
}

/// Real `Arc`-owned staging buffer with a `Drop` witness (no `Box::leak`), proving the backing
/// allocation stays alive while a detached worker finishes after a poisoned `EngramGather::drop`
/// and is freed cleanly once the worker exits.
struct WitnessBuf {
    data: Box<[UnsafeCell<f32>]>,
    dropped: Arc<AtomicBool>,
}

// SAFETY: Disjoint per-row writes by gather workers synchronized with reads after `wait(l)`.
unsafe impl Send for WitnessBuf {}
unsafe impl Sync for WitnessBuf {}

impl WitnessBuf {
    fn new(dropped: Arc<AtomicBool>) -> Arc<Self> {
        Self::with_tokens(dropped, 1)
    }

    /// room for publications of up to `tokens` tokens
    fn with_tokens(dropped: Arc<AtomicBool>, tokens: usize) -> Arc<Self> {
        let data: Vec<UnsafeCell<f32>> = (0..tokens * LAYERS * PER * DIM).map(|_| UnsafeCell::new(f32::NAN)).collect();
        Arc::new(Self { data: data.into_boxed_slice(), dropped })
    }

    fn as_mut_ptr(&self) -> *mut f32 {
        self.data.as_ptr() as *mut f32
    }

    fn len(&self) -> usize {
        self.data.len()
    }

    fn check(&self, hist: &[i64], l: usize) {
        let o = unsafe { std::slice::from_raw_parts(self.as_mut_ptr().add(l * PER * DIM), PER * DIM) };
        check_layer(o, hist, l);
    }
}

impl Drop for WitnessBuf {
    fn drop(&mut self) {
        self.dropped.store(true, Ordering::Release);
    }
}

/// the AUX CPUs this machine has; on smaller machines (CI runners have 4 CPUs) the last two CPUs instead
fn cpus() -> Vec<usize> {
    let n = std::thread::available_parallelism().map_or(4, |n| n.get());
    let aux: Vec<usize> = dsx::cpu::pool::AUX_CPUS.iter().copied().filter(|&c| c < n).collect();
    if aux.is_empty() { (n.saturating_sub(2)..n).collect() } else { aux }
}

#[test]
fn rows_land_in_place_every_token() {
    let src = MapRows::new("engram_gather_rows.bin");
    src.evict();
    let mut eg = EngramGather::with_source(Box::new(src), true, &cpus()).unwrap();
    let mut hist = vec![];
    for t in 0..3000i64 {
        hist.push(t * 7 + 3);
        eg.publish(&hist).unwrap();
        check_layer(eg.wait_layer(0).unwrap(), &hist, 0);
        check_layer(eg.wait_layer(1).unwrap(), &hist, 1);
        if t == 0 {
            let (cold, _) = eg.stats(1);
            println!("first token after evicting the file: {cold} of {} rows not cached", LAYERS * PER);
            assert!(cold > 0, "evicted rows counted as cached");
        }
        if t % 500 == 499 {
            // workers parked: the next publish has to wake them
            std::thread::sleep(Duration::from_millis(30));
        }
    }
}

/// Calling `publish` again without waiting for every layer of the previous token (e.g. after an early error return
/// mid-token) must drain the prior gather before reusing `out`, never corrupting the next token's rows.
#[test]
fn publish_drains_unwaited_prior_gather() {
    struct SlowRows(MapRows);
    impl RowSource for SlowRows {
        fn shape(&self) -> (usize, usize, usize) {
            self.0.shape()
        }
        fn hashes(&self, hist: &[i64], l: usize) -> Vec<u64> {
            self.0.hashes(hist, l)
        }
        fn row_bytes(&self, l: usize, r: usize) -> &[u8] {
            self.0.row_bytes(l, r)
        }
        fn row(&self, l: usize, r: usize, out: &mut [f32]) {
            if l == 1 {
                std::thread::yield_now();
            }
            self.0.row(l, r, out);
        }
    }
    let src = SlowRows(MapRows::new("engram_gather_drain.bin"));
    let mut eg = EngramGather::with_source(Box::new(src), false, &cpus()).unwrap();
    let mut hist = vec![];
    for t in 0..200i64 {
        hist.push(t * 11 + 5);
        eg.publish(&hist).unwrap();
        // Simulate early error return: skip wait(1) on even tokens, skip both waits on multiples of 3.
        if t % 3 != 0 {
            check_layer(eg.wait_layer(0).unwrap(), &hist, 0);
            if t % 2 != 0 {
                check_layer(eg.wait_layer(1).unwrap(), &hist, 1);
            }
        }
    }
    hist.push(9999);
    eg.publish(&hist).unwrap();
    check_layer(eg.wait_layer(0).unwrap(), &hist, 0);
    check_layer(eg.wait_layer(1).unwrap(), &hist, 1);
}

/// A worker blocked holding a claimed row past the bounded drain timeout must cause `publish()` to return `Err`,
/// mark the gather poisoned, preserve counters/buffer contents without overwriting them, fail fast on later calls
/// and `Drop`, AND keep the `Arc`-owned staging buffer alive until the detached worker finishes and exits cleanly.
#[test]
fn publish_drain_timeout_poisons_without_resetting_or_overwriting() {
    struct BlockingRows {
        inner: MapRows,
        in_row: Arc<AtomicBool>,
        release: Arc<(Mutex<bool>, Condvar)>,
        hashes_calls: Arc<AtomicUsize>,
    }
    impl RowSource for BlockingRows {
        fn shape(&self) -> (usize, usize, usize) {
            self.inner.shape()
        }
        fn hashes(&self, hist: &[i64], l: usize) -> Vec<u64> {
            self.hashes_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.hashes(hist, l)
        }
        fn row_bytes(&self, l: usize, r: usize) -> &[u8] {
            self.inner.row_bytes(l, r)
        }
        fn row(&self, l: usize, r: usize, out: &mut [f32]) {
            if l == 1 {
                self.in_row.store(true, Ordering::Release);
                let (lock, cv) = &*self.release;
                let mut g = lock.lock().unwrap();
                while !*g {
                    g = cv.wait(g).unwrap();
                }
            }
            self.inner.row(l, r, out);
        }
    }
    let in_row = Arc::new(AtomicBool::new(false));
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let hashes_calls = Arc::new(AtomicUsize::new(0));
    let src = BlockingRows {
        inner: MapRows::new("engram_gather_timeout.bin"),
        in_row: in_row.clone(),
        release: release.clone(),
        hashes_calls: hashes_calls.clone(),
    };
    let dropped = Arc::new(AtomicBool::new(false));
    let out = WitnessBuf::new(dropped.clone());
    let timeout = Duration::from_millis(60);
    let mut eg = unsafe {
        EngramGather::with_source_raw(
            Box::new(src),
            out.as_mut_ptr(),
            out.len(),
            Arc::clone(&out) as Arc<dyn Send + Sync>,
            false,
            &cpus(),
            timeout,
        )
    }
    .unwrap();

    let hist1 = vec![42i64];
    eg.publish(&hist1).unwrap();
    eg.wait(0).unwrap();
    out.check(&hist1, 0);
    // Wait until a worker has claimed and is blocked inside a layer-1 row.
    let wait_start = Instant::now();
    while !in_row.load(Ordering::Acquire) {
        assert!(wait_start.elapsed() < Duration::from_secs(2), "worker never entered layer-1 row");
        std::thread::yield_now();
    }
    let hashes_before = hashes_calls.load(Ordering::Relaxed);
    assert_eq!(hashes_before, LAYERS);

    // Second publish must fail after bounded timeout without resetting counters or overwriting layer 0.
    let hist2 = vec![42i64, 99];
    let t_pub = Instant::now();
    let err = eg.publish(&hist2).expect_err("publish must time out when prior worker is blocked");
    assert!(t_pub.elapsed() >= timeout, "returned before timeout elapsed");
    assert!(t_pub.elapsed() < Duration::from_secs(2), "drain was not bounded: {:?}", t_pub.elapsed());
    assert!(err.to_string().contains("not done"), "unexpected error: {err:#}");
    assert!(eg.is_poisoned(), "gather must be marked poisoned after drain timeout");
    assert_eq!(hashes_calls.load(Ordering::Relaxed), hashes_before, "publish must not hash/reset counters on timeout");
    out.check(&hist1, 0);

    // Subsequent wait() and publish() fail immediately without spinning for timeout again.
    let t_fast = Instant::now();
    assert!(eg.wait(0).is_err());
    assert!(eg.wait(1).is_err());
    assert!(eg.publish(&hist2).is_err());
    assert!(t_fast.elapsed() < Duration::from_millis(50), "poisoned calls should fail immediately");
    assert_eq!(hashes_calls.load(Ordering::Relaxed), hashes_before);
    out.check(&hist1, 0);

    // Dropping both the poisoned gather AND the caller's Arc handle must not hang, AND must keep
    // the backing buffer alive while the detached worker is still blocked inside `row()` (zero UAF).
    let t_drop = Instant::now();
    drop(eg);
    drop(out);
    assert!(t_drop.elapsed() < Duration::from_millis(200), "Drop hung on poisoned gather");
    std::thread::sleep(Duration::from_millis(20));
    assert!(!dropped.load(Ordering::Acquire), "staging buffer freed while detached worker is still blocked!");

    // Release the detached worker: it finishes its row safely into the live buffer, exits, drops
    // its `Arc<Shared>`, and only then frees `WitnessBuf`.
    *release.0.lock().unwrap() = true;
    release.1.notify_all();
    let free_start = Instant::now();
    while !dropped.load(Ordering::Acquire) {
        assert!(free_start.elapsed() < Duration::from_secs(2), "staging buffer leaked after detached worker exited");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// A worker panic must poison the gather via its drop guard so `wait()` and `publish()` fail cleanly and promptly
/// instead of spinning until the 10-second timeout.
#[test]
fn worker_panic_poisons_publish_and_wait() {
    struct PanicRows {
        inner: MapRows,
        hashes_calls: Arc<AtomicUsize>,
    }
    impl RowSource for PanicRows {
        fn shape(&self) -> (usize, usize, usize) {
            self.inner.shape()
        }
        fn hashes(&self, hist: &[i64], l: usize) -> Vec<u64> {
            self.hashes_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.hashes(hist, l)
        }
        fn row_bytes(&self, l: usize, r: usize) -> &[u8] {
            self.inner.row_bytes(l, r)
        }
        fn row(&self, l: usize, r: usize, out: &mut [f32]) {
            if l == 1 {
                panic!("intentional test worker panic on layer 1");
            }
            self.inner.row(l, r, out);
        }
    }
    let hashes_calls = Arc::new(AtomicUsize::new(0));
    let src = PanicRows { inner: MapRows::new("engram_gather_panic.bin"), hashes_calls: hashes_calls.clone() };
    // Long timeout proves poison detection wakes wait()/publish() promptly instead of waiting 10 s.
    let mut eg = EngramGather::with_source_timeout(Box::new(src), false, &cpus(), Duration::from_secs(10)).unwrap();

    eg.publish(&[7]).unwrap();
    let t0 = Instant::now();
    let err = eg.wait(1).expect_err("wait(1) must fail when layer-1 worker panics");
    assert!(t0.elapsed() < Duration::from_secs(2), "wait(1) took too long after worker panic: {:?}", t0.elapsed());
    assert!(err.to_string().contains("panic") || err.to_string().contains("poison"), "unexpected error: {err:#}");
    assert!(eg.is_poisoned());

    let hashes_before = hashes_calls.load(Ordering::Relaxed);
    let t1 = Instant::now();
    assert!(eg.wait(0).is_err(), "poisoned wait(0) must fail");
    assert!(eg.publish(&[7, 8]).is_err(), "poisoned publish must fail");
    assert!(t1.elapsed() < Duration::from_millis(50), "poisoned calls should fail immediately");
    assert_eq!(hashes_calls.load(Ordering::Relaxed), hashes_before, "poisoned publish must not reset or hash");
}

/// the per-token threads DSX_ENGRAM_PERSIST replaces: a helper thread that, per engram layer, spawns 8 pinned
/// scoped threads to gather that layer's rows; the step joins the helper before layer 1
fn old_gather(src: &MapRows, hist: &[i64], out: &mut [f32]) {
    let (src, out_ptr) = (src as *const MapRows as usize, out.as_mut_ptr() as usize);
    let hist = hist.to_vec();
    std::thread::spawn(move || {
        let src = unsafe { &*(src as *const MapRows) };
        dsx::cpu::pool::pin_to_set(&cpus());
        for l in 0..LAYERS {
            let ids = hashes(&hist, l);
            std::thread::scope(|sc| {
                for g in 0..8 {
                    let ids = &ids;
                    sc.spawn(move || {
                        dsx::cpu::pool::pin_to_set(&cpus());
                        for i in (g..PER).step_by(8) {
                            let o = unsafe { std::slice::from_raw_parts_mut((out_ptr as *mut f32).add((l * PER + i) * DIM), DIM) };
                            src.row(l, ids[i] as usize, o);
                        }
                    });
                }
            });
        }
    })
    .join()
    .unwrap();
}

#[test]
#[ignore]
fn gather_latency() {
    let pct = |v: &mut Vec<f64>, p: f64| {
        v.sort_by(f64::total_cmp);
        v[((v.len() - 1) as f64 * p) as usize]
    };
    let src = MapRows::new("engram_gather_lat.bin");
    let mut out_old = vec![f32::NAN; LAYERS * PER * DIM];
    let src2 = MapRows::new("engram_gather_lat2.bin");
    let mut eg = EngramGather::with_source(Box::new(src2), false, &cpus()).unwrap();
    let (mut old, mut l0, mut l1) = (vec![], vec![], vec![]);
    let mut hist = vec![];
    // interleaved; 5 ms between tokens so the workers park as they do between decode steps (~27 ms)
    for t in 0..400i64 {
        hist.push(t * 13 + 1);
        let t0 = Instant::now();
        old_gather(&src, &hist, &mut out_old);
        old.push(t0.elapsed().as_secs_f64() * 1e6);
        check_layer(&out_old[PER * DIM..2 * PER * DIM], &hist, 1);
        std::thread::sleep(Duration::from_millis(5));
        let t0 = Instant::now();
        eg.publish(&hist).unwrap();
        eg.wait(0).unwrap();
        l0.push(t0.elapsed().as_secs_f64() * 1e6);
        let layer1 = eg.wait_layer(1).unwrap();
        l1.push(t0.elapsed().as_secs_f64() * 1e6);
        check_layer(layer1, &hist, 1);
        std::thread::sleep(Duration::from_millis(5));
    }
    println!("rows cached; us from the token's start, median / p90 / p99 over {} tokens:", old.len());
    println!("  per-token threads, both layers: {:.0} / {:.0} / {:.0}", pct(&mut old, 0.5), pct(&mut old, 0.9), pct(&mut old, 0.99));
    println!("  persistent, layer 1 ready:      {:.0} / {:.0} / {:.0}", pct(&mut l0, 0.5), pct(&mut l0, 0.9), pct(&mut l0, 0.99));
    println!("  persistent, both layers ready:  {:.0} / {:.0} / {:.0}", pct(&mut l1, 0.5), pct(&mut l1, 0.9), pct(&mut l1, 0.99));
}

// ---------------------------------------------------------------------------------------------------------------
// DSX_ENGRAM_PREFETCH: publications of several tokens (batched chat steps, verify passes)
// ---------------------------------------------------------------------------------------------------------------

/// What a batched chat step or verify pass did before DSX_ENGRAM_PREFETCH (`chat_pass` + `gather_histories`): one
/// thread per pass, which inherits the caller's CPU affinity and gathers one Engram layer after the other, each
/// with up to 32 fresh threads over the layer's distinct rows; the rows come back per layer through a channel in
/// `[token][rows per token][dim]` order. Returns the layers and, in microseconds from the call, when the pass thread
/// first ran and when each layer's rows arrived. The caller is busy for `busy` first, as the step is while it
/// enqueues layer 0.
fn legacy_pass(src: &dyn RowSource, hists: &[Vec<i64>], all: &[usize], busy: Duration) -> (Vec<Vec<f32>>, f64, Vec<f64>) {
    let (layers, _, dim) = src.shape();
    let t0 = Instant::now();
    let started = std::sync::atomic::AtomicU64::new(0);
    let mut out = vec![];
    let mut at = vec![];
    std::thread::scope(|scope| {
        let (tx, rx) = std::sync::mpsc::channel();
        let started = &started;
        scope.spawn(move || {
            started.store(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            for l in 0..layers {
                let ids: Vec<u64> = hists.iter().flat_map(|h| src.hashes(h, l)).collect();
                let mut uniq = ids.clone();
                uniq.sort_unstable();
                uniq.dedup();
                let mut ubuf = vec![0f32; uniq.len() * dim];
                let per_thread = uniq.len().div_ceil(32).max(1);
                std::thread::scope(|sc| {
                    for (chunk, idc) in ubuf.chunks_mut(per_thread * dim).zip(uniq.chunks(per_thread)) {
                        sc.spawn(move || {
                            dsx::cpu::pool::pin_to_set(all);
                            for (o, &row) in chunk.chunks_mut(dim).zip(idc) {
                                src.row(l, row as usize, o);
                            }
                        });
                    }
                });
                let mut rows = vec![0f32; ids.len() * dim];
                for (o, id) in rows.chunks_mut(dim).zip(&ids) {
                    let u = uniq.binary_search(id).unwrap();
                    o.copy_from_slice(&ubuf[u * dim..(u + 1) * dim]);
                }
                if tx.send(rows).is_err() {
                    break;
                }
            }
        });
        while t0.elapsed() < busy {
            std::hint::spin_loop();
        }
        for _ in 0..layers {
            out.push(rx.recv().unwrap());
            at.push(t0.elapsed().as_secs_f64() * 1e6);
        }
    });
    (out, started.load(Ordering::Relaxed) as f64 * 1e-3, at)
}

/// A `RowSource` shared between a gather and the test that checks it.
struct Shared<S>(Arc<S>);
impl<S: RowSource> RowSource for Shared<S> {
    fn shape(&self) -> (usize, usize, usize) {
        self.0.shape()
    }
    fn hashes(&self, hist: &[i64], l: usize) -> Vec<u64> {
        self.0.hashes(hist, l)
    }
    fn row_bytes(&self, l: usize, r: usize) -> &[u8] {
        self.0.row_bytes(l, r)
    }
    fn row(&self, l: usize, r: usize, out: &mut [f32]) {
        self.0.row(l, r, out)
    }
}

/// Histories of `n` tokens whose last ids differ (so do their rows), `step` apart.
fn batch(n: usize, step: i64) -> Vec<Vec<i64>> {
    (0..n as i64).map(|t| vec![1, 2, step * 100 + t * 17 + 3]).collect()
}

/// B=1 and B=2..4, one layer and both: the rows of a batch land bit for bit where the per-pass threads put them
/// (`[token][rows per token][dim]` per layer), and where a one-token publication per token puts each token's.
#[test]
fn batch_rows_match_per_pass_threads_bit_for_bit() {
    let src = Arc::new(MapRows::new("engram_gather_batch_parity.bin"));
    let all: Vec<usize> = (0..std::thread::available_parallelism().map_or(4, |n| n.get())).collect();
    let mut eg = EngramGather::with_source_tokens(Box::new(Shared(src.clone())), false, &cpus(), Duration::from_secs(10), 4).unwrap();
    let mut one = EngramGather::with_source(Box::new(Shared(src.clone())), false, &cpus()).unwrap();
    assert_eq!((eg.capacity_tokens(), one.capacity_tokens()), (4, 1));
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    for step in 0..200i64 {
        // the batch size changes from one publication to the next, as it does when conversations come and go
        let n = [4, 1, 3, 2, 4, 4, 1, 2][step as usize % 8];
        let hists = batch(n, step);
        let (want, _, _) = legacy_pass(&*src, &hists, &all, Duration::ZERO);
        eg.publish_batch(&hists).unwrap();
        // either layer first: a step waits on layer 1 only, then on the later layer
        let order = if step % 2 == 0 { [0, 1] } else { [1, 0] };
        for l in order {
            assert_eq!(eg.layer_span(l), Some((l * n * PER * DIM, n * PER * DIM)));
            let got = eg.wait_layer(l).unwrap();
            assert_eq!(got.len(), n * PER * DIM);
            assert_eq!(bits(got), bits(&want[l]), "step {step}, {n} tokens, layer {l}");
            for (t, h) in hists.iter().enumerate() {
                check_layer(&got[t * PER * DIM..(t + 1) * PER * DIM], h, l);
            }
        }
        // each token alone (what a one-token step publishes) holds the same rows as its slice of the batch
        for (t, h) in hists.iter().enumerate() {
            one.publish(h).unwrap();
            for l in 0..LAYERS {
                let got = bits(&eg.wait_layer(l).unwrap()[t * PER * DIM..(t + 1) * PER * DIM]);
                assert_eq!(bits(one.wait_layer(l).unwrap()), got, "step {step}, token {t}, layer {l}");
            }
        }
    }
}

/// A publication takes 1..=capacity tokens; anything else is refused without disturbing the rows already there,
/// and a wait before the first publication is an error, not a wait.
#[test]
fn batch_capacity_is_enforced_and_refusals_change_nothing() {
    let src = MapRows::new("engram_gather_batch_cap.bin");
    let mut eg = EngramGather::with_source_tokens(Box::new(src), false, &cpus(), Duration::from_secs(10), 4).unwrap();
    assert!(eg.wait(0).is_err(), "nothing published yet");
    assert!(!eg.is_poisoned());
    assert_eq!(eg.layer_span(0), None);
    let hists = batch(3, 1);
    eg.publish_batch(&hists).unwrap();
    for l in 0..LAYERS {
        eg.wait(l).unwrap();
    }
    let none: [Vec<i64>; 0] = [];
    assert!(eg.publish_batch(&none).unwrap_err().to_string().contains("0 tokens"));
    assert!(eg.publish_batch(&batch(5, 2)).unwrap_err().to_string().contains("5 tokens"));
    assert!(!eg.is_poisoned(), "a refused publication is not a failure of the gather");
    for l in 0..LAYERS {
        assert_eq!(eg.layer_span(l), Some((l * 3 * PER * DIM, 3 * PER * DIM)));
        let got = eg.wait_layer(l).unwrap();
        for (t, h) in hists.iter().enumerate() {
            check_layer(&got[t * PER * DIM..(t + 1) * PER * DIM], h, l);
        }
    }
    // 8 tokens fits MAX_ROWS (384) exactly (2 layers x 24 rows x 8 tokens = 384); 9 tokens (432 rows) is refused.
    let src = MapRows::new("engram_gather_batch_cap8.bin");
    let eg8 = EngramGather::with_source_tokens(Box::new(src), false, &cpus(), Duration::from_secs(1), 8).unwrap();
    assert_eq!(eg8.capacity_tokens(), 8);
    drop(eg8);
    let src = MapRows::new("engram_gather_batch_cap2.bin");
    assert!(EngramGather::with_source_tokens(Box::new(src), false, &cpus(), Duration::from_secs(1), 9).is_err());
    let src = MapRows::new("engram_gather_batch_cap3.bin");
    assert!(EngramGather::with_source_tokens(Box::new(src), false, &cpus(), Duration::from_secs(1), 0).is_err());
}

/// The persistent threads are the only threads: thousands of publications of every size are all gathered by the
/// threads the gather started with (no thread per pass or per layer), the rows of the first Engram layer can be read
/// while the later layer's are still being written, and dropping the gather ends every one of them.
#[test]
fn batch_publications_reuse_the_same_threads_and_drop_joins_them() {
    thread_local! {
        /// this thread's directory under /proc (".../task/<tid>")
        static TASK: std::path::PathBuf = std::fs::read_link("/proc/thread-self").map(|p| std::path::Path::new("/proc").join(p)).unwrap();
    }
    // Records every thread that gathers a row. Slow rows in the later layer: layer 0 is read, checked and the next
    // publication requested while they run.
    struct Tracked {
        inner: MapRows,
        tasks: Arc<Mutex<std::collections::BTreeSet<std::path::PathBuf>>>,
    }
    impl RowSource for Tracked {
        fn shape(&self) -> (usize, usize, usize) {
            self.inner.shape()
        }
        fn hashes(&self, hist: &[i64], l: usize) -> Vec<u64> {
            self.inner.hashes(hist, l)
        }
        fn row_bytes(&self, l: usize, r: usize) -> &[u8] {
            self.inner.row_bytes(l, r)
        }
        fn row(&self, l: usize, r: usize, out: &mut [f32]) {
            TASK.with(|t| {
                let mut seen = self.tasks.lock().unwrap();
                if !seen.contains(t) {
                    seen.insert(t.clone());
                }
            });
            if l == 1 {
                std::thread::yield_now();
            }
            self.inner.row(l, r, out);
        }
    }
    let tasks = Arc::new(Mutex::new(std::collections::BTreeSet::new()));
    let workers = cpus();
    let src = Tracked { inner: MapRows::new("engram_gather_batch_threads.bin"), tasks: tasks.clone() };
    let mut eg = EngramGather::with_source_tokens(Box::new(src), false, &workers, Duration::from_secs(10), 4).unwrap();
    assert_eq!(eg.workers(), workers.len());
    let mut rows = 0usize;
    for step in 0..2000i64 {
        let n = 1 + (step as usize * 7) % 4;
        let hists = batch(n, step);
        eg.publish_batch(&hists).unwrap();
        rows += LAYERS * n * PER;
        let l0 = eg.wait_layer(0).unwrap();
        for (t, h) in hists.iter().enumerate() {
            check_layer(&l0[t * PER * DIM..(t + 1) * PER * DIM], h, 0);
        }
        // two of three passes also take the later layer; the third leaves it to the next publication's drain
        if step % 3 != 0 {
            let l1 = eg.wait_layer(1).unwrap();
            for (t, h) in hists.iter().enumerate() {
                check_layer(&l1[t * PER * DIM..(t + 1) * PER * DIM], h, 1);
            }
        }
        if step % 500 == 499 {
            std::thread::sleep(Duration::from_millis(30)); // parked workers have to be woken
        }
    }
    let seen = tasks.lock().unwrap().clone();
    assert!(rows > 200_000, "{rows} rows");
    assert!(
        (1..=workers.len()).contains(&seen.len()),
        "{rows} rows over 2000 publications were gathered by {} threads; the gather has {}",
        seen.len(),
        workers.len()
    );
    assert!(seen.iter().all(|t| t.exists()), "a gather thread ended while the gather lives");
    drop(eg);
    // joined: every thread that ever gathered a row is gone (its /proc entry goes a moment after the join returns)
    let t0 = Instant::now();
    while seen.iter().any(|t| t.exists()) {
        assert!(t0.elapsed() < Duration::from_secs(2), "gather threads outlived the gather: {seen:?}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// A worker that panics in the middle of a batch poisons the gather: the wait for the batch fails promptly (no
/// hang until the timeout), later publications are refused without hashing, and the drop does not wait on the
/// broken threads.
#[test]
fn batch_worker_panic_fails_the_pass_without_hanging() {
    struct PanicAt {
        inner: MapRows,
        bad: u64,
        hashes_calls: Arc<AtomicUsize>,
    }
    impl RowSource for PanicAt {
        fn shape(&self) -> (usize, usize, usize) {
            self.inner.shape()
        }
        fn hashes(&self, hist: &[i64], l: usize) -> Vec<u64> {
            self.hashes_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.hashes(hist, l)
        }
        fn row_bytes(&self, l: usize, r: usize) -> &[u8] {
            self.inner.row_bytes(l, r)
        }
        fn row(&self, l: usize, r: usize, out: &mut [f32]) {
            if l == 1 && r as u64 == self.bad {
                panic!("intentional test panic in the later layer of a batch");
            }
            self.inner.row(l, r, out);
        }
    }
    let hists = batch(4, 5);
    // a row of the batch's third token in the later layer
    let bad = hashes(&hists[2], 1)[7];
    let hashes_calls = Arc::new(AtomicUsize::new(0));
    let src = PanicAt { inner: MapRows::new("engram_gather_batch_panic.bin"), bad, hashes_calls: hashes_calls.clone() };
    let mut eg = EngramGather::with_source_tokens(Box::new(src), false, &cpus(), Duration::from_secs(10), 4).unwrap();
    eg.publish_batch(&hists).unwrap();
    let t0 = Instant::now();
    let err = eg.wait(1).expect_err("the later layer cannot complete");
    assert!(t0.elapsed() < Duration::from_secs(2), "wait took {:?} after a worker panic", t0.elapsed());
    assert!(err.to_string().contains("panic") || err.to_string().contains("poison"), "unexpected error: {err:#}");
    assert!(eg.is_poisoned());
    let hashed = hashes_calls.load(Ordering::Relaxed);
    assert_eq!(hashed, LAYERS * 4);
    let t1 = Instant::now();
    assert!(eg.publish_batch(&batch(2, 6)).is_err());
    assert!(eg.publish(&[1, 2, 3]).is_err());
    assert!(eg.wait(0).is_err());
    assert!(t1.elapsed() < Duration::from_millis(50), "calls on a poisoned gather must fail at once");
    assert_eq!(hashes_calls.load(Ordering::Relaxed), hashed, "a refused publication hashes nothing");
    let t2 = Instant::now();
    drop(eg);
    assert!(t2.elapsed() < Duration::from_millis(500), "drop hung on a poisoned gather");
}

/// A pass that fails before it reads its rows (an upload error, say) leaves a batch in flight. The next publication,
/// of another size, waits for it; a worker still inside the old batch can neither claim a row of the new one nor
/// read it with the old batch's layer boundaries.
#[test]
fn batch_abandoned_mid_gather_never_leaks_into_the_next() {
    // Layer 0 is slow, so the old batch is certainly still running when the next one is published.
    struct SlowFirst(MapRows);
    impl RowSource for SlowFirst {
        fn shape(&self) -> (usize, usize, usize) {
            self.0.shape()
        }
        fn hashes(&self, hist: &[i64], l: usize) -> Vec<u64> {
            self.0.hashes(hist, l)
        }
        fn row_bytes(&self, l: usize, r: usize) -> &[u8] {
            self.0.row_bytes(l, r)
        }
        fn row(&self, l: usize, r: usize, out: &mut [f32]) {
            if l == 0 && r % 5 == 0 {
                std::thread::sleep(Duration::from_micros(200));
            }
            self.0.row(l, r, out);
        }
    }
    let mut eg = EngramGather::with_source_tokens(Box::new(SlowFirst(MapRows::new("engram_gather_batch_abandon.bin"))), false, &cpus(), Duration::from_secs(10), 4).unwrap();
    for step in 0..300i64 {
        // abandoned: 4 tokens, no wait at all
        eg.publish_batch(&batch(4, step * 2)).unwrap();
        // the next pass has another size (other layer boundaries) and is read in full
        let n = 1 + step as usize % 3;
        let hists = batch(n, step * 2 + 1);
        eg.publish_batch(&hists).unwrap();
        for l in 0..LAYERS {
            let got = eg.wait_layer(l).unwrap();
            assert_eq!(got.len(), n * PER * DIM);
            for (t, h) in hists.iter().enumerate() {
                check_layer(&got[t * PER * DIM..(t + 1) * PER * DIM], h, l);
            }
        }
    }
    assert!(!eg.is_poisoned());
}

/// A batch whose rows never finish makes the next publication fail after the bounded wait instead of hanging or
/// overwriting: the stuck batch's rows stay as they are and the gather is poisoned.
#[test]
fn batch_stuck_gather_times_out_instead_of_hanging() {
    struct Stuck {
        inner: MapRows,
        release: Arc<(Mutex<bool>, Condvar)>,
    }
    impl RowSource for Stuck {
        fn shape(&self) -> (usize, usize, usize) {
            self.inner.shape()
        }
        fn hashes(&self, hist: &[i64], l: usize) -> Vec<u64> {
            self.inner.hashes(hist, l)
        }
        fn row_bytes(&self, l: usize, r: usize) -> &[u8] {
            self.inner.row_bytes(l, r)
        }
        fn row(&self, l: usize, r: usize, out: &mut [f32]) {
            if l == 1 {
                let (lock, cv) = &*self.release;
                let mut g = lock.lock().unwrap();
                while !*g {
                    g = cv.wait(g).unwrap();
                }
            }
            self.inner.row(l, r, out);
        }
    }
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let src = Stuck { inner: MapRows::new("engram_gather_batch_stuck.bin"), release: release.clone() };
    let timeout = Duration::from_millis(80);
    let mut eg = EngramGather::with_source_tokens(Box::new(src), false, &cpus(), timeout, 4).unwrap();
    let hists = batch(4, 9);
    eg.publish_batch(&hists).unwrap();
    eg.wait_layer(0).unwrap();
    let t0 = Instant::now();
    let err = eg.publish_batch(&batch(2, 10)).expect_err("the stuck batch must not be overwritten");
    assert!(t0.elapsed() >= timeout && t0.elapsed() < Duration::from_secs(2), "not a bounded wait: {:?}", t0.elapsed());
    assert!(err.to_string().contains("not done"), "unexpected error: {err:#}");
    assert!(eg.is_poisoned());
    assert!(eg.wait(0).is_err() && eg.publish_batch(&batch(1, 11)).is_err());
    // the refused publication changed nothing: the layout is still the stuck batch's four tokens
    assert_eq!(eg.layer_span(0), Some((0, 4 * PER * DIM)));
    let t1 = Instant::now();
    drop(eg);
    assert!(t1.elapsed() < Duration::from_millis(500), "drop hung on a stuck gather");
    *release.0.lock().unwrap() = true;
    release.1.notify_all();
}

/// A pass reads the first Engram layer's rows while the later layer's are still being gathered: with every row of
/// the later layer held back, the first layer is complete and correct, and the later one arrives once released.
#[test]
fn batch_first_layer_is_ready_while_the_later_layer_is_still_gathering() {
    struct Gated {
        inner: MapRows,
        release: Arc<(Mutex<bool>, Condvar)>,
        later_done: Arc<AtomicUsize>,
    }
    impl RowSource for Gated {
        fn shape(&self) -> (usize, usize, usize) {
            self.inner.shape()
        }
        fn hashes(&self, hist: &[i64], l: usize) -> Vec<u64> {
            self.inner.hashes(hist, l)
        }
        fn row_bytes(&self, l: usize, r: usize) -> &[u8] {
            self.inner.row_bytes(l, r)
        }
        fn row(&self, l: usize, r: usize, out: &mut [f32]) {
            if l == 1 {
                let (lock, cv) = &*self.release;
                let mut g = lock.lock().unwrap();
                while !*g {
                    g = cv.wait(g).unwrap();
                }
                drop(g);
                self.inner.row(l, r, out);
                self.later_done.fetch_add(1, Ordering::Release);
                return;
            }
            self.inner.row(l, r, out);
        }
    }
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let later_done = Arc::new(AtomicUsize::new(0));
    let src = Gated { inner: MapRows::new("engram_gather_batch_order.bin"), release: release.clone(), later_done: later_done.clone() };
    let mut eg = EngramGather::with_source_tokens(Box::new(src), false, &cpus(), Duration::from_secs(10), 4).unwrap();
    for (step, n) in [4usize, 1, 3].into_iter().enumerate() {
        *release.0.lock().unwrap() = false;
        later_done.store(0, Ordering::Release);
        let hists = batch(n, 40 + step as i64);
        eg.publish_batch(&hists).unwrap();
        // the pass reaches the first Engram layer: its rows are all there, none of the later layer's is
        let l0 = eg.wait_layer(0).unwrap();
        for (t, h) in hists.iter().enumerate() {
            check_layer(&l0[t * PER * DIM..(t + 1) * PER * DIM], h, 0);
        }
        assert_eq!(later_done.load(Ordering::Acquire), 0, "the later layer's rows were held back");
        // ... the layers in between run ...; the later layer's rows arrive behind them
        *release.0.lock().unwrap() = true;
        release.1.notify_all();
        let l1 = eg.wait_layer(1).unwrap();
        assert_eq!(later_done.load(Ordering::Acquire), n * PER);
        for (t, h) in hists.iter().enumerate() {
            check_layer(&l1[t * PER * DIM..(t + 1) * PER * DIM], h, 1);
        }
    }
}

/// The largest publication the model's shape allows: 8 tokens, filling all 384 of the 384 rows a publication may
/// carry across both layers (192 rows per layer). Bit for bit the per-pass threads' rows; a ninth token is refused,
/// also when the staging buffer would hold more; and an idle gather is dropped at once, not after its timeout.
#[test]
fn batch_of_eight_tokens_fills_384_of_384_rows() {
    let src = Arc::new(MapRows::new("engram_gather_batch_eight.bin"));
    let all: Vec<usize> = (0..std::thread::available_parallelism().map_or(4, |n| n.get())).collect();
    let timeout = Duration::from_secs(10);
    let mut eg = EngramGather::with_source_tokens(Box::new(Shared(src.clone())), false, &cpus(), timeout, 8).unwrap();
    assert_eq!(eg.capacity_tokens(), 8);
    assert_eq!(LAYERS * PER * 8, 384);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    for step in 0..64i64 {
        let n = [8, 1, 7, 6, 8, 4, 5, 2][step as usize % 8];
        let hists = batch(n, step);
        let (want, _, _) = legacy_pass(&*src, &hists, &all, Duration::ZERO);
        eg.publish_batch(&hists).unwrap();
        for l in if step % 2 == 0 { [0, 1] } else { [1, 0] } {
            assert_eq!(eg.layer_span(l), Some((l * n * PER * DIM, n * PER * DIM)));
            let got = eg.wait_layer(l).unwrap();
            assert_eq!(bits(got), bits(&want[l]), "step {step}, {n} tokens, layer {l}");
            for (t, h) in hists.iter().enumerate() {
                check_layer(&got[t * PER * DIM..(t + 1) * PER * DIM], h, l);
            }
        }
    }
    // A refused ninth token leaves a full 8-token publication intact and does not poison the gather.
    let hists = batch(8, 77);
    eg.publish_batch(&hists).unwrap();
    assert!(eg.publish_batch(&batch(9, 78)).unwrap_err().to_string().contains("9 tokens"));
    assert!(!eg.is_poisoned());
    for l in 0..LAYERS {
        assert_eq!(eg.layer_span(l), Some((l * 8 * PER * DIM, 8 * PER * DIM)));
        let got = eg.wait_layer(l).unwrap();
        for (t, h) in hists.iter().enumerate() {
            check_layer(&got[t * PER * DIM..(t + 1) * PER * DIM], h, l);
        }
    }
    let t0 = Instant::now();
    drop(eg);
    assert!(t0.elapsed() < Duration::from_secs(2), "an idle gather waited for its timeout to be dropped: {:?}", t0.elapsed());
    // Room for 10 tokens in the staging buffer: still capped at 8 by MAX_ROWS (384).
    let dropped = Arc::new(AtomicBool::new(false));
    let out = WitnessBuf::with_tokens(dropped.clone(), 10);
    let mut eg = unsafe {
        EngramGather::with_source_raw(
            Box::new(Shared(src.clone())),
            out.as_mut_ptr(),
            out.len(),
            Arc::clone(&out) as Arc<dyn Send + Sync>,
            false,
            &cpus(),
            timeout,
        )
    }
    .unwrap();
    assert_eq!(eg.capacity_tokens(), 8);
    assert!(eg.publish_batch(&batch(9, 79)).is_err());
    eg.publish_batch(&hists).unwrap();
    for l in 0..LAYERS {
        eg.wait(l).unwrap();
        let o = unsafe { std::slice::from_raw_parts(out.as_mut_ptr().add(l * 8 * PER * DIM), 8 * PER * DIM) };
        for (t, h) in hists.iter().enumerate() {
            check_layer(&o[t * PER * DIM..(t + 1) * PER * DIM], h, l);
        }
    }
    drop(eg);
    drop(out);
    assert!(dropped.load(Ordering::Acquire), "the gather's threads were joined, so the staging buffer is free");
}

/// A pass that fails before it waits for its rows (a CUDA error in layer 0) leaves a gather that nobody timed out
/// on, so it is not poisoned, and whose threads may be inside a row read that does not return. Dropping it must
/// come back within the gather's bound instead of joining those threads forever, and the row source and the
/// staging buffer must outlive the drop until the threads end.
#[test]
fn drop_of_an_unpoisoned_gather_with_blocked_threads_is_bounded() {
    struct Blocked {
        inner: MapRows,
        in_row: Arc<AtomicUsize>,
        release: Arc<(Mutex<bool>, Condvar)>,
    }
    impl RowSource for Blocked {
        fn shape(&self) -> (usize, usize, usize) {
            self.inner.shape()
        }
        fn hashes(&self, hist: &[i64], l: usize) -> Vec<u64> {
            self.inner.hashes(hist, l)
        }
        fn row_bytes(&self, l: usize, r: usize) -> &[u8] {
            self.inner.row_bytes(l, r)
        }
        fn row(&self, l: usize, r: usize, out: &mut [f32]) {
            self.in_row.fetch_add(1, Ordering::AcqRel);
            let (lock, cv) = &*self.release;
            let mut g = lock.lock().unwrap();
            while !*g {
                g = cv.wait(g).unwrap();
            }
            drop(g);
            // after the release: a write into the staging buffer by a thread the gather no longer owns
            self.inner.row(l, r, out);
        }
    }
    let in_row = Arc::new(AtomicUsize::new(0));
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let src = Blocked { inner: MapRows::new("engram_gather_drop_blocked.bin"), in_row: in_row.clone(), release: release.clone() };
    let dropped = Arc::new(AtomicBool::new(false));
    let out = WitnessBuf::with_tokens(dropped.clone(), 4);
    let timeout = Duration::from_millis(150);
    let workers = cpus().len();
    let mut eg = unsafe {
        EngramGather::with_source_raw(
            Box::new(src),
            out.as_mut_ptr(),
            out.len(),
            Arc::clone(&out) as Arc<dyn Send + Sync>,
            false,
            &cpus(),
            timeout,
        )
    }
    .unwrap();
    drop(out);
    eg.publish_batch(&batch(4, 3)).unwrap();
    let t0 = Instant::now();
    while in_row.load(Ordering::Acquire) < workers && t0.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(in_row.load(Ordering::Acquire), workers, "every thread is inside a row");
    // the pass never reached `wait`: nothing has poisoned the gather
    assert!(!eg.is_poisoned());
    // dropped on a thread of its own, so a drop that never returns fails this test instead of hanging it
    let (tx, rx) = std::sync::mpsc::channel();
    let dropper = std::thread::spawn(move || {
        let t = Instant::now();
        drop(eg);
        let _ = tx.send(t.elapsed());
    });
    let took = rx.recv_timeout(Duration::from_secs(5)).expect("dropping an unpoisoned gather hung on a thread inside a row");
    dropper.join().unwrap();
    assert!(took >= timeout && took < timeout + Duration::from_secs(2), "not the gather's bound: {took:?}");
    // the threads are still inside their rows: what they read and write is alive, and they take no further row
    assert!(!dropped.load(Ordering::Acquire), "the staging buffer was freed under threads still inside a row");
    assert_eq!(in_row.load(Ordering::Acquire), workers);
    *release.0.lock().unwrap() = true;
    release.1.notify_all();
    let t1 = Instant::now();
    while !dropped.load(Ordering::Acquire) && t1.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(dropped.load(Ordering::Acquire), "the detached threads did not end and free the staging buffer");
    assert_eq!(in_row.load(Ordering::Acquire), workers, "a detached thread took another row after the drop");
}

/// A device whose stream gets to a queued copy late: `h2d` only notes the copy, and the staging bytes are read when
/// the stream reaches it (`run`), as `cuMemcpyHtoDAsync` from pinned memory does. `is_done` says no `lag` times
/// before the stream gets there.
struct LateGpu {
    queued: Vec<(*const u8, usize)>,
    /// what reached the device, one entry per copy
    device: Vec<Vec<u8>>,
    lag: usize,
    queries: usize,
}

impl LateGpu {
    fn run(&mut self) {
        for (src, bytes) in self.queued.drain(..) {
            self.device.push(unsafe { std::slice::from_raw_parts(src, bytes) }.to_vec());
        }
    }
}

impl dsx::engram_gather::StageOps for LateGpu {
    fn h2d(&mut self, _dst: u64, src: *const u8, bytes: usize) -> anyhow::Result<()> {
        self.queued.push((src, bytes));
        Ok(())
    }
    fn record_done(&mut self) -> anyhow::Result<()> {
        Ok(())
    }
    fn is_done(&mut self) -> anyhow::Result<bool> {
        self.queries += 1;
        if self.lag > 0 {
            self.lag -= 1;
            return Ok(false);
        }
        self.run();
        Ok(true)
    }
}

fn bytes_of(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// The staging buffer is never rewritten while a copy out of it is still queued. Pass A's copies are queued but the
/// device has not carried them out when pass B starts; B's `quiesce` returns only after it has, so the device holds
/// A's rows, bit for bit, and B's publication then reuses the same bytes. The second half is the same sequence
/// without `quiesce`: the device ends up with B's rows in A's copy, which is what the guard is there to prevent
/// (and shows this test would see it).
#[test]
fn staging_is_not_rewritten_while_a_copy_out_of_it_is_queued() {
    use dsx::engram_gather::StageGuard;
    let run = |guarded: bool, name: &str| -> (Vec<Vec<u8>>, Vec<Vec<u8>>, Vec<Vec<u8>>, usize) {
        let dropped = Arc::new(AtomicBool::new(false));
        let out = WitnessBuf::with_tokens(dropped, 4);
        let mut eg = unsafe {
            EngramGather::with_source_raw(Box::new(MapRows::new(name)), out.as_mut_ptr(), out.len(), Arc::clone(&out) as Arc<dyn Send + Sync>, false, &cpus(), Duration::from_secs(10))
        }
        .unwrap();
        assert_eq!(eg.capacity_tokens(), 4);
        let guard = StageGuard::default();
        let mut gpu = LateGpu { queued: vec![], device: vec![], lag: 7, queries: 0 };
        // pass A: both Engram layers' rows are copied out of the staging buffer as the pass reaches each layer
        let a = batch(4, 70);
        guard.quiesce(&mut gpu).unwrap();
        eg.publish_batch(&a).unwrap();
        let mut rows_a = vec![];
        for l in 0..LAYERS {
            rows_a.push(bytes_of(eg.wait_layer(l).unwrap()));
            let (off, len) = eg.layer_span(l).unwrap();
            let src = unsafe { out.as_mut_ptr().add(off) } as *const u8;
            guard.upload(&mut gpu, 0x1000, src, len * 4).unwrap();
        }
        assert!(gpu.device.is_empty(), "the device has not reached A's copies yet");
        // pass B: other rows in the same staging bytes
        let b = batch(4, 71);
        if guarded {
            guard.quiesce(&mut gpu).unwrap();
            assert!(guard.is_clear());
        }
        eg.publish_batch(&b).unwrap();
        let rows_b: Vec<Vec<u8>> = (0..LAYERS).map(|l| bytes_of(eg.wait_layer(l).unwrap())).collect();
        gpu.run(); // unguarded: the stream gets to A's copies only now
        (rows_a, rows_b, gpu.device, gpu.queries)
    };
    let (rows_a, rows_b, device, queries) = run(true, "engram_gather_stage_guarded.bin");
    assert_ne!(rows_a, rows_b);
    assert_eq!(queries, 8, "B waited until the stream had passed the mark behind A's last copy");
    assert_eq!(device, rows_a, "A's copies carried A's rows");

    let (rows_a, rows_b, device, _) = run(false, "engram_gather_stage_unguarded.bin");
    assert_eq!(device, rows_b, "without the wait, A's copies carry B's rows");
    assert_ne!(device, rows_a);
}

/// The real Engram table (`DSX_ENGRAM_TABLE=<the GGUF holding per_layer_token_embd.weight>`), rows never read
/// before (random ids in a table far larger than RAM: every row is an NVMe read). Times, from the start of a pass,
/// when the first and the later Engram layer's rows are ready: the per-pass threads next to one publication on the
/// persistent threads, for 1..4 tokens. No GPU.
///   DSX_ENGRAM_TABLE=... DSX_BENCH_MAIN_CPU=20 DSX_BENCH_AUX_CPUS=21,22,25,26 DSX_BENCH_ALL_CPUS=17,18,... \
///     cargo test --release --test engram_gather -- --ignored --nocapture real_table
#[test]
#[ignore]
fn real_table_cold_latency() {
    let Some(path) = std::env::var_os("DSX_ENGRAM_TABLE") else {
        println!("DSX_ENGRAM_TABLE not set: skipped");
        return;
    };
    struct TableRows {
        _g: dsx::gguf::Gguf,
        mat: dsx::model::Mat,
        row0: [usize; 2],
        rows: [usize; 2],
    }
    impl RowSource for TableRows {
        fn shape(&self) -> (usize, usize, usize) {
            (2, PER, self.mat.cols)
        }
        fn hashes(&self, hist: &[i64], l: usize) -> Vec<u64> {
            // 24 unrelated rows per token and layer, as the model's hashed n-grams are
            let mut x = (*hist.last().unwrap() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ ((l as u64 + 1) << 56);
            (0..PER)
                .map(|_| {
                    x ^= x >> 30;
                    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    x ^= x >> 27;
                    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
                    x ^= x >> 31;
                    x % self.rows[l] as u64
                })
                .collect()
        }
        fn row_bytes(&self, l: usize, r: usize) -> &[u8] {
            self.mat.row(self.row0[l] + r)
        }
        fn row(&self, l: usize, r: usize, out: &mut [f32]) {
            self.mat.dequant(self.row0[l] + r, out)
        }
    }
    let g = dsx::gguf::Gguf::open(std::path::Path::new(&path)).unwrap();
    let t = g.get("per_layer_token_embd.weight").unwrap().clone();
    g.advise_random(&t);
    let mat = dsx::model::Mat::from_gguf(&g, &t);
    let n = t.n_rows();
    // DeepSeek-V4.1-Flash-1214: the first Engram layer's 24 heads hold 384,006,168 of the 768,022,850 rows
    let first = if n == 768_022_850 { 384_006_168 } else { n / 2 };
    println!("table: {} rows x {} ({:?}, {} bytes a row), layers of {first} and {} rows", n, mat.cols, mat.ty, mat.row(0).len(), n - first);
    let src = Arc::new(TableRows { _g: g, mat, row0: [0, first], rows: [first, n - first] });
    let list = |key: &str, default: Vec<usize>| -> Vec<usize> {
        std::env::var(key).map_or(default, |v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
    };
    let ncpu = std::thread::available_parallelism().map_or(4, |n| n.get());
    let main_cpu = list("DSX_BENCH_MAIN_CPU", vec![ncpu - 1])[0];
    let aux = list("DSX_BENCH_AUX_CPUS", cpus());
    let all = list("DSX_BENCH_ALL_CPUS", (0..ncpu).collect());
    let iters: i64 = std::env::var("DSX_BENCH_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(60);
    // the step's thread has one CPU, as dsx's has (`topology().main`)
    assert!(dsx::cpu::pool::pin_to_set(&[main_cpu]));
    println!("step thread on cpu {main_cpu}, persistent gather threads on {aux:?}, per-pass threads on {all:?}, {iters} passes each");
    let mut eg = EngramGather::with_source_tokens(Box::new(Shared(src.clone())), false, &aux, Duration::from_secs(10), 4).unwrap();
    let pct = |v: &mut Vec<f64>, p: f64| {
        v.sort_by(f64::total_cmp);
        v[((v.len() - 1) as f64 * p) as usize]
    };
    let show = |name: &str, v: &mut Vec<f64>| println!("    {name:<44} {:>7.0} {:>7.0} {:>7.0} {:>7.0}", pct(v, 0.5), pct(v, 0.9), pct(v, 0.99), pct(v, 1.0));
    // a salt per run: rows no earlier run of this test read
    let salt = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as i64 & 0x3fff_ffff_ffff;
    let mut tok = salt;
    let mut fresh = |n: usize| -> Vec<Vec<i64>> {
        (0..n)
            .map(|_| {
                tok += 1;
                vec![tok]
            })
            .collect()
    };
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    for busy_us in [0u64, 300] {
        let busy = Duration::from_micros(busy_us);
        for n in [1usize, 2, 4] {
            let (mut lg_start, mut lg0, mut lg1, mut pg0, mut pg1) = (vec![], vec![], vec![], vec![], vec![]);
            for _ in 0..iters {
                let h = fresh(n);
                let (want, started, at) = legacy_pass(&*src, &h, &all, busy);
                lg_start.push(started);
                lg0.push(at[0]);
                lg1.push(at[1]);
                std::thread::sleep(Duration::from_millis(25));
                let h2 = fresh(n);
                let t0 = Instant::now();
                eg.publish_batch(&h2).unwrap();
                while t0.elapsed() < busy {
                    std::hint::spin_loop();
                }
                eg.wait(0).unwrap();
                pg0.push(t0.elapsed().as_secs_f64() * 1e6);
                eg.wait(1).unwrap();
                pg1.push(t0.elapsed().as_secs_f64() * 1e6);
                std::thread::sleep(Duration::from_millis(25));
                // the same rows through both (now cached): bit for bit
                eg.publish_batch(&h).unwrap();
                for l in 0..2 {
                    assert_eq!(bits(eg.wait_layer(l).unwrap()), bits(&want[l]), "{n} tokens, layer {l}");
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            println!("{n} token(s), {} rows per layer, never read before; step thread busy {busy_us} us first; us from the pass's start:", n * PER);
            println!("    {:<44} {:>7} {:>7} {:>7} {:>7}", "", "median", "p90", "p99", "max");
            show("per-pass threads: pass thread first runs", &mut lg_start);
            show("per-pass threads: first layer's rows ready", &mut lg0);
            show("per-pass threads: later layer's rows ready", &mut lg1);
            show("persistent threads: first layer's rows ready", &mut pg0);
            show("persistent threads: later layer's rows ready", &mut pg1);
        }
    }
}

/// Where a cold gather's time goes on the real table (`DSX_ENGRAM_TABLE`, as `real_table_cold_latency`): one row
/// read by a page fault after an idle gap and right after another, a token's 24 rows asked for ahead and then
/// read, and how long a parked thread takes to run after it is unparked. No GPU.
#[test]
#[ignore]
fn real_table_fault_latency() {
    let Some(path) = std::env::var_os("DSX_ENGRAM_TABLE") else {
        println!("DSX_ENGRAM_TABLE not set: skipped");
        return;
    };
    unsafe extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
    }
    let g = dsx::gguf::Gguf::open(std::path::Path::new(&path)).unwrap();
    let t = g.get("per_layer_token_embd.weight").unwrap().clone();
    g.advise_random(&t);
    let mat = dsx::model::Mat::from_gguf(&g, &t);
    let n = t.n_rows() as u64;
    let list = |key: &str, default: Vec<usize>| -> Vec<usize> {
        std::env::var(key).map_or(default, |v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
    };
    let ncpu = std::thread::available_parallelism().map_or(4, |n| n.get());
    let main_cpu = list("DSX_BENCH_MAIN_CPU", vec![ncpu - 1])[0];
    let aux = list("DSX_BENCH_AUX_CPUS", cpus());
    assert!(dsx::cpu::pool::pin_to_set(&[main_cpu]));
    let mut x = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64;
    let mut row = || {
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        (x % n) as usize
    };
    let pct = |v: &mut Vec<f64>, p: f64| {
        v.sort_by(f64::total_cmp);
        v[((v.len() - 1) as f64 * p) as usize]
    };
    let show = |name: &str, v: &mut Vec<f64>| println!("  {name:<58} {:>6.0} {:>6.0} {:>6.0}", pct(v, 0.5), pct(v, 0.9), pct(v, 1.0));
    println!("us: median / p90 / max");
    let mut o = vec![0f32; mat.cols];
    let (mut idle, mut next, mut warm) = (vec![], vec![], vec![]);
    for _ in 0..60 {
        std::thread::sleep(Duration::from_millis(25));
        let (a, b) = (row(), row());
        let t0 = Instant::now();
        mat.dequant(a, &mut o);
        idle.push(t0.elapsed().as_secs_f64() * 1e6);
        let t0 = Instant::now();
        mat.dequant(b, &mut o);
        next.push(t0.elapsed().as_secs_f64() * 1e6);
        let t0 = Instant::now();
        mat.dequant(a, &mut o);
        warm.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    show("one row, page fault, after 25 ms idle", &mut idle);
    show("one row, page fault, right after another", &mut next);
    show("one row, cached", &mut warm);
    // the same single page fault after idle gaps of several lengths (the drive's own idle states, if any, show here)
    for gap_ms in [0u64, 1, 3, 10, 25, 100] {
        let mut v = vec![];
        for _ in 0..40 {
            // every gap follows a read, so the drive was awake when the gap began
            mat.dequant(row(), &mut o);
            let t_gap = Instant::now();
            if gap_ms >= 10 {
                std::thread::sleep(Duration::from_millis(gap_ms));
            } else {
                // short gaps spin: the thread's own wake-up is not in the number
                while t_gap.elapsed() < Duration::from_millis(gap_ms) {
                    std::hint::spin_loop();
                }
            }
            let a = row();
            let t0 = Instant::now();
            mat.dequant(a, &mut o);
            v.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        show(&format!("one row, page fault, {gap_ms} ms after the last read"), &mut v);
    }
    // 25 ms with the thread spinning instead of sleeping: the drive idles, this CPU does not
    let mut v = vec![];
    for _ in 0..40 {
        mat.dequant(row(), &mut o);
        let t_gap = Instant::now();
        while t_gap.elapsed() < Duration::from_millis(25) {
            std::hint::spin_loop();
        }
        let a = row();
        let t0 = Instant::now();
        mat.dequant(a, &mut o);
        v.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    show("one row, page fault, 25 ms after the last read (spinning)", &mut v);
    for rows in [24usize, 96] {
        let (mut adv, mut rd, mut tot) = (vec![], vec![], vec![]);
        for _ in 0..40 {
            std::thread::sleep(Duration::from_millis(25));
            let ids: Vec<usize> = (0..rows).map(|_| row()).collect();
            let t0 = Instant::now();
            for &r in &ids {
                let b = mat.row(r);
                let a = b.as_ptr() as usize & !4095;
                let e = (b.as_ptr() as usize + b.len()).div_ceil(4096) * 4096;
                unsafe { madvise(a as *mut std::ffi::c_void, e - a, 3) };
            }
            let t1 = t0.elapsed().as_secs_f64() * 1e6;
            for &r in &ids {
                mat.dequant(r, &mut o);
            }
            let t2 = t0.elapsed().as_secs_f64() * 1e6;
            adv.push(t1);
            rd.push(t2 - t1);
            tot.push(t2);
        }
        show(&format!("{rows} rows on one thread: read-ahead requests (WILLNEED)"), &mut adv);
        show(&format!("{rows} rows on one thread: then reading them all"), &mut rd);
        show(&format!("{rows} rows on one thread: total"), &mut tot);
    }
    // a parked thread on a gather CPU: from unpark to running
    let go = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let ran = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let epoch = Instant::now();
    let h = {
        let (go, ran, stop, cpu) = (go.clone(), ran.clone(), stop.clone(), aux[0]);
        std::thread::spawn(move || {
            dsx::cpu::pool::pin_to_set(&[cpu]);
            let mut seen = 0;
            while !stop.load(Ordering::Acquire) {
                let g = go.load(Ordering::Acquire);
                if g != seen {
                    seen = g;
                    ran.store(epoch.elapsed().as_nanos() as u64, Ordering::Release);
                } else {
                    std::thread::park_timeout(Duration::from_millis(50));
                }
            }
        })
    };
    let mut wake = vec![];
    for i in 1..=60u64 {
        std::thread::sleep(Duration::from_millis(25));
        ran.store(0, Ordering::Release);
        let t0 = epoch.elapsed().as_nanos() as u64;
        go.store(i, Ordering::Release);
        h.thread().unpark();
        while ran.load(Ordering::Acquire) == 0 {
            std::hint::spin_loop();
        }
        wake.push((ran.load(Ordering::Acquire) - t0) as f64 * 1e-3);
    }
    stop.store(true, Ordering::Release);
    h.thread().unpark();
    h.join().unwrap();
    show(&format!("parked thread on cpu {}: unpark to running", aux[0]), &mut wake);
}
