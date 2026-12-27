//! DSX_MEMLEDGER=<prefix>: a record of every buffer dsx holds (device, bytes, the code line that allocated it, the
//! label naming what it holds and the line that set the label), written as `<prefix>-<point>.json` at named points
//! (after loading, after the prompt, after decoding) beside what CUDA and Windows report at the same moment: each GPU's
//! used memory and PCI bus id, RAM and kernel memory, every process's private RAM, the model file's drive, which pages
//! of the mapped model file are in RAM (by model part and, for experts, by where dsx placed them), and dsx's resident
//! memory by kind. For the dsx inspector. Off, an allocation costs one check of a cached flag.
use std::cell::RefCell;
use std::collections::HashMap;
use std::panic::Location;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DSX_MEMLEDGER").is_ok_and(|v| !v.is_empty()))
}

fn prefix() -> String {
    std::env::var("DSX_MEMLEDGER").unwrap_or_default()
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dev {
    Gpu(i32),
    Host,
}

impl Dev {
    fn name(self) -> String {
        match self {
            Dev::Gpu(o) => format!("gpu{o}"),
            Dev::Host => "host".into(),
        }
    }
}

struct Entry {
    dev: Dev,
    bytes: usize,
    /// host buffers: start address and how many bytes from the start are page-locked by CUDA (always in RAM, even
    /// when Windows does not count them in the working set)
    ptr: usize,
    pinned: usize,
    loc: &'static Location<'static>,
    label: Option<(String, &'static Location<'static>)>,
}

static LIVE: Mutex<Option<HashMap<u64, Entry>>> = Mutex::new(None);
static NEXT: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static LABEL: RefCell<Vec<(String, &'static Location<'static>)>> = const { RefCell::new(Vec::new()) };
}

/// Names what the allocations made on this thread while it lives hold ("compressed KV cache"); the innermost label
/// wins, and the line that set it is recorded too (helpers and closures report their own line as the allocating one).
pub struct Label(bool);

#[track_caller]
pub fn label(s: impl Into<String>) -> Label {
    if !on() {
        return Label(false);
    }
    // read here: inside the closure below, Location::caller() would name the closure's own line
    let at = Location::caller();
    LABEL.with(|l| l.borrow_mut().push((s.into(), at)));
    Label(true)
}

impl Drop for Label {
    fn drop(&mut self) {
        if self.0 {
            LABEL.with(|l| l.borrow_mut().pop());
        }
    }
}

/// Records a buffer; returns its id for `remove` (0 when the ledger is off).
#[track_caller]
pub fn add(dev: Dev, bytes: usize, ptr: usize, pinned: usize) -> u64 {
    if !on() {
        return 0;
    }
    let label = LABEL.with(|l| l.borrow().last().cloned());
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let e = Entry { dev, bytes, ptr, pinned, loc: Location::caller(), label };
    LIVE.lock().unwrap().get_or_insert_with(HashMap::new).insert(id, e);
    id
}

pub fn remove(id: u64) {
    if id != 0 {
        if let Some(m) = LIVE.lock().unwrap().as_mut() {
            m.remove(&id);
        }
    }
}

/// Bytes of all live buffers on `dev` (0 when the ledger is off).
pub fn total(dev: Dev) -> usize {
    LIVE.lock().unwrap().as_ref().map_or(0, |m| m.values().filter(|e| e.dev == dev).map(|e| e.bytes).sum())
}

/// A labeled byte range of the mapped model file; later ranges override earlier ones where they overlap.
pub struct FileRange {
    pub ptr: usize,
    pub len: usize,
    pub part: &'static str,
}

/// One GPU at the dump: CUDA ordinal, PCI bus id, cuMemGetInfo's free and total.
pub struct GpuMem {
    pub ordinal: i32,
    pub bus: String,
    pub free: usize,
    pub total: usize,
}

fn path_of(l: &Location) -> String {
    l.file().replace('\\', "/")
}

/// Writes `<prefix>-<point>.json`. The system and process counters are read first, together; the scan of the mapped
/// model file's pages (seconds for a 234 GiB file) comes last. `extra` is stored as given.
pub fn dump(point: &str, maps: &[(String, usize, usize)], ranges: &[FileRange], gpus: &[GpuMem], extra: serde_json::Value) {
    if !on() {
        return;
    }
    let t = std::time::Instant::now();
    let unix_time = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0);
    let system = os::system();
    let programs = os::programs();
    let drive = maps.first().map(|m| os::drive(&m.0)).unwrap_or(serde_json::Value::Null);
    let process = os::process();
    type Key = (Dev, String, String, u32, String, u32);
    let mut groups: HashMap<Key, (usize, usize, usize)> = HashMap::new();
    let mut host = vec![];
    if let Some(m) = LIVE.lock().unwrap().as_ref() {
        for e in m.values() {
            let (what, lf, ll) = match &e.label {
                Some((s, l)) => (s.clone(), path_of(l), l.line()),
                None => (String::new(), String::new(), 0),
            };
            let g = groups.entry((e.dev, what, path_of(e.loc), e.loc.line(), lf, ll)).or_default();
            g.0 += 1;
            g.1 += e.bytes;
            g.2 += e.pinned;
            if e.dev == Dev::Host {
                host.push((e.ptr, e.bytes, e.pinned));
            }
        }
    }
    let mut entries: Vec<_> = groups.into_iter().collect();
    entries.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
    let entries: Vec<_> = entries
        .into_iter()
        .map(|((dev, what, file, line, lfile, lline), (count, bytes, pinned))| {
            serde_json::json!({"device": dev.name(), "what": what, "file": file, "line": line,
                               "label_file": lfile, "label_line": lline, "count": count, "bytes": bytes, "pinned": pinned})
        })
        .collect();
    // host buffers: bytes in RAM (locked by CUDA, or in the working set) and bytes Windows counts in the working set
    let (mut hb, mut hp, mut in_ram, mut in_ws) = (0usize, 0usize, 0usize, 0usize);
    for &(p, n, pin) in &host {
        let ws_pinned = os::resident(p, pin);
        let ws_rest = os::resident(p + pin, n - pin);
        hb += n;
        hp += pin;
        in_ram += pin + ws_rest;
        in_ws += ws_pinned + ws_rest;
    }
    let files: Vec<_> = maps
        .iter()
        .map(|(path, ptr, len)| {
            let parts: Vec<_> = os::file_parts(*ptr, *len, ranges)
                .into_iter()
                .map(|(part, bytes, resident)| serde_json::json!({"part": part, "bytes": bytes, "resident_bytes": resident}))
                .collect();
            serde_json::json!({"path": path, "bytes": len, "parts": parts})
        })
        .collect();
    let out = serde_json::json!({
        "point": point,
        "unix_time": unix_time,
        "pid": std::process::id(),
        "entries": entries,
        "host_buffers": {"bytes": hb, "pinned": hp, "in_ram": in_ram, "in_working_set": in_ws},
        "gpus": gpus.iter().map(|g| serde_json::json!({"ordinal": g.ordinal, "pci_bus_id": g.bus, "free": g.free, "total": g.total})).collect::<Vec<_>>(),
        "files": files,
        "drive": drive,
        "process": process,
        "system": system,
        "programs": programs,
        "extra": extra,
        "dump_seconds": t.elapsed().as_secs_f64(),
    });
    let path = format!("{}-{point}.json", prefix());
    match std::fs::write(&path, serde_json::to_string_pretty(&out).unwrap()) {
        Ok(()) => eprintln!("memory ledger: {path} ({:.1} s)", t.elapsed().as_secs_f64()),
        Err(e) => eprintln!("memory ledger: writing {path}: {e}"),
    }
}

#[cfg(windows)]
mod os {
    use super::FileRange;
    use std::ffi::c_void;

    const PAGE: usize = 4096;

    #[repr(C)]
    struct WsEx {
        va: usize,
        attrs: usize,
    }
    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        cb: u32,
        faults: u32,
        peak_ws: usize,
        ws: usize,
        qpp_peak: usize,
        qpp: usize,
        qnp_peak: usize,
        qnp: usize,
        pagefile: usize,
        pagefile_peak: usize,
        private: usize,
        private_ws: usize,
        shared_commit: usize,
    }
    #[repr(C)]
    #[derive(Default)]
    struct Perf {
        cb: u32,
        commit_total: usize,
        commit_limit: usize,
        commit_peak: usize,
        phys_total: usize,
        phys_avail: usize,
        system_cache: usize,
        kernel_total: usize,
        kernel_paged: usize,
        kernel_nonpaged: usize,
        page_size: usize,
        handles: u32,
        processes: u32,
        threads: u32,
    }
    #[repr(C)]
    struct MemInfo {
        base: usize,
        alloc_base: usize,
        alloc_protect: u32,
        partition: u16,
        size: usize,
        state: u32,
        protect: u32,
        kind: u32,
    }
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn K32QueryWorkingSetEx(h: *mut c_void, pv: *mut c_void, cb: u32) -> i32;
        fn K32GetProcessMemoryInfo(h: *mut c_void, c: *mut Counters, cb: u32) -> i32;
        fn K32GetPerformanceInfo(p: *mut Perf, cb: u32) -> i32;
        fn K32EnumProcesses(ids: *mut u32, cb: u32, needed: *mut u32) -> i32;
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut c_void;
        fn CloseHandle(h: *mut c_void) -> i32;
        fn QueryFullProcessImageNameW(h: *mut c_void, flags: u32, name: *mut u16, len: *mut u32) -> i32;
        fn VirtualQuery(addr: *const c_void, info: *mut MemInfo, len: usize) -> usize;
        fn GetDiskFreeSpaceExW(dir: *const u16, avail: *mut u64, total: *mut u64, free: *mut u64) -> i32;
    }

    /// in-working-set flags of the pages in [start, start + n pages), in chunks of 1 Mi pages
    fn each_page(start: usize, pages: usize, mut f: impl FnMut(usize, bool)) {
        const CHUNK: usize = 1 << 20;
        let mut buf: Vec<WsEx> = Vec::with_capacity(CHUNK.min(pages));
        let mut done = 0;
        while done < pages {
            let n = CHUNK.min(pages - done);
            buf.clear();
            buf.extend((0..n).map(|i| WsEx { va: start + (done + i) * PAGE, attrs: 0 }));
            let ok = unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), buf.as_mut_ptr() as *mut c_void, (n * std::mem::size_of::<WsEx>()) as u32) };
            assert!(ok != 0, "QueryWorkingSetEx failed");
            for (i, w) in buf.iter().enumerate() {
                f(done + i, w.attrs & 1 == 1);
            }
            done += n;
        }
    }

    /// bytes of [ptr, ptr + len) in this process's working set
    pub fn resident(ptr: usize, len: usize) -> usize {
        if len == 0 {
            return 0;
        }
        let start = ptr / PAGE * PAGE;
        let pages = (ptr + len).div_ceil(PAGE) - start / PAGE;
        let mut n = 0;
        each_page(start, pages, |_, v| n += v as usize);
        n * PAGE
    }

    /// (part, bytes, resident bytes) for a mapped file: each page counts for the part of the range covering its start
    pub fn file_parts(ptr: usize, len: usize, ranges: &[FileRange]) -> Vec<(String, usize, usize)> {
        let pages = len.div_ceil(PAGE);
        let mut names: Vec<&str> = vec!["file header and metadata"];
        let mut tag = vec![0u8; pages];
        for r in ranges {
            if r.ptr + r.len <= ptr || r.ptr >= ptr + len {
                continue;
            }
            let i = names.iter().position(|n| *n == r.part).unwrap_or_else(|| {
                names.push(r.part);
                names.len() - 1
            });
            let a = (r.ptr.max(ptr) - ptr).div_ceil(PAGE);
            let b = ((r.ptr + r.len).min(ptr + len) - ptr).div_ceil(PAGE);
            tag[a.min(pages)..b.min(pages)].fill(i as u8);
        }
        let mut tot = vec![0usize; names.len()];
        let mut res = vec![0usize; names.len()];
        each_page(ptr, pages, |i, v| {
            tot[tag[i] as usize] += 1;
            res[tag[i] as usize] += v as usize;
        });
        names.iter().enumerate().map(|(i, n)| (n.to_string(), tot[i] * PAGE, res[i] * PAGE)).collect()
    }

    /// this process: Windows' counters, and its committed address space by kind (private, mapped files, program
    /// images) with the bytes of each in the working set
    pub fn process() -> serde_json::Value {
        let mut c = Counters { cb: std::mem::size_of::<Counters>() as u32, ..Default::default() };
        let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } != 0;
        let (mut kinds, mut addr) = ([[0usize; 2]; 3], 0usize);
        loop {
            let mut m: MemInfo = unsafe { std::mem::zeroed() };
            if unsafe { VirtualQuery(addr as *const c_void, &mut m, std::mem::size_of::<MemInfo>()) } == 0 {
                break;
            }
            if m.state == 0x1000 {
                // MEM_PRIVATE, MEM_MAPPED, MEM_IMAGE
                let k = match m.kind { 0x20000 => 0, 0x40000 => 1, _ => 2 };
                kinds[k][0] += m.size;
                kinds[k][1] += resident(m.base, m.size);
            }
            match m.base.checked_add(m.size) {
                Some(n) if n > addr => addr = n,
                _ => break,
            }
        }
        serde_json::json!({
            "counters_ok": ok, "working_set": c.ws, "private_working_set": c.private_ws, "commit_charge": c.private,
            "committed": {"private": kinds[0][0], "mapped": kinds[1][0], "image": kinds[2][0]},
            "in_working_set": {"private": kinds[0][1], "mapped": kinds[1][1], "image": kinds[2][1]},
        })
    }

    pub fn system() -> serde_json::Value {
        let mut p = Perf { cb: std::mem::size_of::<Perf>() as u32, ..Default::default() };
        let ok = unsafe { K32GetPerformanceInfo(&mut p, p.cb) } != 0;
        let g = p.page_size;
        serde_json::json!({
            "counters_ok": ok, "ram_total": p.phys_total * g, "ram_available": p.phys_avail * g,
            "system_cache": p.system_cache * g, "kernel_paged": p.kernel_paged * g, "kernel_nonpaged": p.kernel_nonpaged * g,
            "commit_total": p.commit_total * g, "commit_limit": p.commit_limit * g,
        })
    }

    /// every process Windows lets us query: private working set summed by program name, largest first; plus how many
    /// could not be queried
    pub fn programs() -> serde_json::Value {
        let mut ids = vec![0u32; 8192];
        let mut needed = 0u32;
        if unsafe { K32EnumProcesses(ids.as_mut_ptr(), (ids.len() * 4) as u32, &mut needed) } == 0 {
            return serde_json::Value::Null;
        }
        ids.truncate(needed as usize / 4);
        let me = std::process::id();
        let mut by: std::collections::HashMap<String, (usize, usize)> = std::collections::HashMap::new();
        let mut closed = 0;
        for &pid in &ids {
            if pid == 0 || pid == me {
                continue;
            }
            // PROCESS_QUERY_LIMITED_INFORMATION
            let h = unsafe { OpenProcess(0x1000, 0, pid) };
            if h.is_null() {
                closed += 1;
                continue;
            }
            let mut c = Counters { cb: std::mem::size_of::<Counters>() as u32, ..Default::default() };
            let mut name = [0u16; 1024];
            let mut len = name.len() as u32;
            let got = unsafe { K32GetProcessMemoryInfo(h, &mut c, c.cb) } != 0;
            let nm = if unsafe { QueryFullProcessImageNameW(h, 0, name.as_mut_ptr(), &mut len) } != 0 {
                let s = String::from_utf16_lossy(&name[..len as usize]);
                s.rsplit(['\\', '/']).next().unwrap_or(&s).to_string()
            } else {
                format!("pid {pid}")
            };
            unsafe { CloseHandle(h) };
            if got {
                let e = by.entry(nm).or_default();
                e.0 += c.private_ws;
                e.1 += 1;
            } else {
                closed += 1;
            }
        }
        let mut v: Vec<_> = by.into_iter().collect();
        v.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
        serde_json::json!({
            "private_working_set": v.iter().map(|(n, (b, k))| serde_json::json!({"name": n, "bytes": b, "processes": k})).collect::<Vec<_>>(),
            "not_queried": closed,
        })
    }

    /// size and free space of the drive holding `path`
    pub fn drive(path: &str) -> serde_json::Value {
        let root: String = path.chars().take(3).collect();
        let w: Vec<u16> = root.encode_utf16().chain(std::iter::once(0)).collect();
        let (mut avail, mut total, mut free) = (0u64, 0u64, 0u64);
        if unsafe { GetDiskFreeSpaceExW(w.as_ptr(), &mut avail, &mut total, &mut free) } == 0 {
            return serde_json::Value::Null;
        }
        serde_json::json!({"root": root, "total": total, "free": free})
    }
}

#[cfg(not(windows))]
mod os {
    use super::FileRange;
    pub fn resident(_ptr: usize, _len: usize) -> usize {
        0
    }
    pub fn file_parts(_ptr: usize, len: usize, _ranges: &[FileRange]) -> Vec<(String, usize, usize)> {
        vec![("whole file (residency not measured on this OS)".into(), len, 0)]
    }
    pub fn process() -> serde_json::Value {
        serde_json::Value::Null
    }
    pub fn system() -> serde_json::Value {
        serde_json::Value::Null
    }
    pub fn programs() -> serde_json::Value {
        serde_json::Value::Null
    }
    pub fn drive(_path: &str) -> serde_json::Value {
        serde_json::Value::Null
    }
}
