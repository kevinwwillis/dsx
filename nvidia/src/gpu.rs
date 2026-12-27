//! The CUDA boundary: one context + stream per device, device buffers, host-registered memory,
//! kernel launches, events and CUDA graphs. Driven from the thread that created it.
#![allow(clippy::missing_safety_doc)]

use anyhow::{Result, bail};
use cudarc::cublas::sys as cb;
use cudarc::driver::sys as cu;
use std::cell::Cell;
use std::ffi::{CStr, CString, c_void};

pub fn check(r: cu::CUresult, what: &str) -> Result<()> {
    if r == cu::CUresult::CUDA_SUCCESS {
        return Ok(());
    }
    let mut msg: *const std::ffi::c_char = std::ptr::null();
    unsafe { cu::cuGetErrorString(r, &mut msg) };
    let text = if msg.is_null() { format!("{r:?}") } else { unsafe { CStr::from_ptr(msg) }.to_string_lossy().into_owned() };
    if r == cu::CUresult::CUDA_ERROR_OUT_OF_MEMORY {
        return Err(NoMemory(format!("{what}: {text}")).into());
    }
    bail!("{what}: {text}")
}

/// The driver had no memory: another try may go well.
#[derive(Debug)]
struct NoMemory(String);

impl std::fmt::Display for NoMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for NoMemory {}

/// This error means lack of memory, whatever it says.
pub fn for_no_memory(e: anyhow::Error) -> anyhow::Error {
    NoMemory(format!("{e:#}")).into()
}

/// Is lack of memory behind this error?
pub fn no_memory(e: &anyhow::Error) -> bool {
    e.chain().any(|c| c.is::<NoMemory>())
}

const KERNEL_IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dsx.fatbin"));
/// the same kernels compiled with --fmad=false (separate multiply and add)
const KERNEL_IMAGE_NOFMA: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dsx_nofma.fatbin"));

/// GPU ordinals that load the kernels without fused multiply-add (a GPU that throttles FFMA, like a CMP 170HX, runs the
/// decode GEMVs faster without it). Off unless asked for: `DSX_NOFMA=1,2` by hand, `DSX_NOFMA=auto` for what
/// `pick_kernels` measured. Needs the second kernel image, built only with the `nofma` feature.
static NOFMA: std::sync::OnceLock<Vec<i32>> = std::sync::OnceLock::new();

fn nofma_for(ordinal: i32) -> bool {
    let want = match std::env::var("DSX_NOFMA") {
        Ok(v) if v.trim() == "auto" => NOFMA.get().is_some_and(|l| l.contains(&ordinal)),
        Ok(v) => v.split(',').any(|s| s.trim().parse::<i32>().ok() == Some(ordinal)),
        Err(_) => false,
    };
    if want && KERNEL_IMAGE_NOFMA.is_empty() {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| eprintln!("DSX_NOFMA: this build has no kernels without FMA (cargo feature `nofma`); using the FMA kernels"));
        return false;
    }
    want
}

/// whether this build carries the kernels without FMA (cargo feature `nofma`)
pub fn has_nofma() -> bool {
    !KERNEL_IMAGE_NOFMA.is_empty()
}

/// Per GPU, time an attention-sized Q8 decode GEMV with both kernel images and keep the faster one (without FMA only when
/// it is at least 3 % faster). Only with `DSX_NOFMA=auto`; once per process, before the model's contexts load their kernels.
pub fn pick_kernels(ordinals: &[i32]) -> Result<()> {
    if NOFMA.get().is_some() || std::env::var("DSX_NOFMA").map_or(true, |v| v.trim() != "auto") || KERNEL_IMAGE_NOFMA.is_empty() {
        return Ok(());
    }
    let mut pick = vec![];
    for &o in ordinals {
        let (rows, cols) = (8192usize, 5120usize);
        // both images side by side, measured alternately after a warm-up: an idle GPU starts at a low clock and ramps
        // within ~100 ms (the first try timed both images at the same low clock and could not tell them apart)
        struct Bench {
            g: Gpu,
            k: Kernel,
            w: Buf,
            s: Buf,
            x: Buf,
            y: Buf,
        }
        let mk = |nofma: bool| -> Result<Bench> {
            let g = Gpu::new_with(o, nofma)?;
            let w = g.alloc(rows * cols)?;
            g.memset(w.ptr, rows * cols)?;
            let s = g.upload(&vec![0x1c00u16; rows * cols / 32])?;
            let x = g.alloc_zeroed(cols * 4)?;
            let y = g.alloc_zeroed(rows * 4)?;
            let k = g.kernel("gemv_q8r")?;
            Ok(Bench { g, k, w, s, x, y })
        };
        let run = |b: &Bench, m: usize| -> Result<f64> {
            b.g.sync()?;
            let t0 = std::time::Instant::now();
            for _ in 0..m {
                b.g.launch(b.k, ((rows as u32).div_ceil(4), 1, 1), 128, 0, &[Arg::P(b.w.ptr), Arg::P(b.x.ptr), Arg::P(b.y.ptr), Arg::I(rows as i32), Arg::I(cols as i32), Arg::I(1), Arg::I(cols as i32), Arg::I(rows as i32), Arg::P(b.s.ptr)])?;
            }
            b.g.sync()?;
            Ok(t0.elapsed().as_secs_f64() * 1e6 / m as f64)
        };
        let bs = [mk(false)?, mk(true)?];
        let warm = std::time::Instant::now();
        while warm.elapsed().as_millis() < 300 {
            run(&bs[0], 20)?;
            run(&bs[1], 20)?;
        }
        let mut us = [f64::MAX; 2];
        for _ in 0..6 {
            for i in 0..2 {
                us[i] = us[i].min(run(&bs[i], 40)?);
            }
        }
        let faster = us[1] < 0.97 * us[0];
        eprintln!("GPU{o}: decode GEMV {:.1} us with FMA, {:.1} us without: kernels {}", us[0], us[1], if faster { "without FMA" } else { "as built" });
        if faster {
            pick.push(o);
        }
    }
    let _ = NOFMA.set(pick);
    Ok(())
}

/// Device memory, freed on drop.
pub struct Buf {
    pub ptr: u64,
    pub bytes: usize,
    ctx: cu::CUcontext,
    /// memory ledger id (DSX_MEMLEDGER)
    led: u64,
}

impl Buf {
    // A terminal peer failure left this allocation potentially in use.
    // Keep the ledger entry and device allocation until context teardown.
    pub(crate) fn retain_after_fault(&mut self) {
        self.ptr = 0;
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        if self.ptr != 0 {
            crate::memledger::remove(self.led);
            unsafe {
                cu::cuCtxSetCurrent(self.ctx);
                cu::cuMemFree_v2(self.ptr);
            }
        }
    }
}

/// Device memory in one reserved address range, backed by physical memory in chunks that can be given back and taken
/// again while running (CUDA virtual memory): addresses inside the range never change, so offsets from `ptr` stay
/// valid while a chunk is unmapped. Used for the main GPU's expert store, so a conversation's KV state can take a
/// chunk's memory only while the conversation exists.
pub struct VmBuf {
    pub ptr: u64,
    /// reserved bytes (chunks x chunk)
    pub bytes: usize,
    pub chunk: usize,
    handles: Vec<Option<cu::CUmemGenericAllocationHandle>>,
    leds: Vec<u64>,
    ctx: cu::CUcontext,
    ordinal: i32,
    dev: i32,
}

impl VmBuf {
    fn prop(dev: i32) -> cu::CUmemAllocationProp {
        let mut prop: cu::CUmemAllocationProp = unsafe { std::mem::zeroed() };
        prop.type_ = cu::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type_ = cu::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = dev;
        prop
    }

    /// Number of mapped (backed) chunks.
    pub fn mapped(&self) -> usize {
        self.handles.iter().filter(|h| h.is_some()).count()
    }

    pub fn is_mapped(&self, i: usize) -> bool {
        self.handles.get(i).is_some_and(|h| h.is_some())
    }

    pub fn chunks(&self) -> usize {
        self.handles.len()
    }

    /// Back chunk `i` with physical memory.
    pub fn map(&mut self, i: usize) -> Result<()> {
        anyhow::ensure!(i < self.handles.len() && self.handles[i].is_none(), "chunk {i} is mapped or out of range");
        unsafe {
            cu::cuCtxSetCurrent(self.ctx);
            let prop = Self::prop(self.dev);
            let mut h: cu::CUmemGenericAllocationHandle = 0;
            check(cu::cuMemCreate(&mut h, self.chunk, &prop, 0), "cuMemCreate")?;
            let at = self.ptr + (i * self.chunk) as u64;
            if let Err(e) = check(cu::cuMemMap(at, self.chunk, 0, h, 0), "cuMemMap") {
                cu::cuMemRelease(h);
                return Err(e);
            }
            let desc = cu::CUmemAccessDesc {
                location: cu::CUmemLocation { type_: cu::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE, id: self.dev },
                flags: cu::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
            };
            if let Err(e) = check(cu::cuMemSetAccess(at, self.chunk, &desc, 1), "cuMemSetAccess") {
                cu::cuMemUnmap(at, self.chunk);
                cu::cuMemRelease(h);
                return Err(e);
            }
            self.handles[i] = Some(h);
        }
        self.leds[i] = crate::memledger::add(crate::memledger::Dev::Gpu(self.ordinal), self.chunk, 0, 0);
        Ok(())
    }

    /// Give chunk `i`'s physical memory back (nothing may use its addresses afterwards; synchronizes the device).
    pub fn unmap(&mut self, i: usize) -> Result<()> {
        anyhow::ensure!(self.is_mapped(i), "chunk {i} is not mapped");
        unsafe {
            cu::cuCtxSetCurrent(self.ctx);
            // the chunk stays as it is when the wait fails
            check(cu::cuCtxSynchronize(), "cuCtxSynchronize")?;
            let h = self.handles[i].take().unwrap();
            unmap_release(self.ptr + (i * self.chunk) as u64, self.chunk, h, self.leds[i], "expert store")
        }
    }
}

/// Unmap `bytes` at `at` and release their handle, also when the unmap fails (the memory then goes with its mapping, not
/// with a handle nobody holds any more); the ledger keeps what is still mapped. The caller has waited for the device.
unsafe fn unmap_release(at: u64, bytes: usize, h: cu::CUmemGenericAllocationHandle, led: u64, what: &str) -> Result<()> {
    let (un, re) = unsafe { (cu::cuMemUnmap(at, bytes), cu::cuMemRelease(h)) };
    if un == cu::CUresult::CUDA_SUCCESS {
        crate::memledger::remove(led);
    }
    check(un, &format!("cuMemUnmap ({what})")).and(check(re, &format!("cuMemRelease ({what})")))
}

impl Drop for VmBuf {
    fn drop(&mut self) {
        unsafe {
            cu::cuCtxSetCurrent(self.ctx);
            // cuMemFree waits for the device, cuMemUnmap does not: kernels still queued may read these pages
            cu::cuCtxSynchronize();
            for (i, h) in self.handles.iter_mut().enumerate() {
                if let Some(h) = h.take() {
                    cu::cuMemUnmap(self.ptr + (i * self.chunk) as u64, self.chunk);
                    cu::cuMemRelease(h);
                    crate::memledger::remove(self.leds[i]);
                }
            }
            if self.ptr != 0 {
                cu::cuMemAddressFree(self.ptr, self.bytes);
            }
        }
    }
}

/// One context-sized cache of a conversation (compressed K/V rows or index keys): either one allocation for the whole
/// context, or (`--turn-grow`) an address range reserved for the whole context with memory mapped behind its first
/// `mapped()` bytes only, grown as the conversation gets longer (`seats.rs`). `ptr` never changes and the kernels see the
/// same addresses either way. Nothing may touch bytes past `mapped()`: that is a GPU fault, so every write is checked
/// first (`gpumodel::GpuModel::check_writable`).
pub struct SeatBuf {
    pub ptr: u64,
    /// bytes for the whole context, mapped or not
    pub bytes: usize,
    mem: SeatMem,
}

enum SeatMem {
    Whole(Buf),
    Grows(Grows),
}

/// The mapped prefix of a growing cache: its mappings in address order, without gaps.
struct Grows {
    peer: Option<(i32, cu::CUcontext)>,
    geo: crate::seats::CacheGeo,
    segs: Vec<Seg>,
    mapped: usize,
    ptr: u64,
    reserved: usize,
    ctx: cu::CUcontext,
    ordinal: i32,
    dev: i32,
}

struct Seg {
    off: usize,
    bytes: usize,
    h: cu::CUmemGenericAllocationHandle,
    /// memory ledger id (DSX_MEMLEDGER)
    led: u64,
}

impl SeatBuf {
    pub fn whole(b: Buf) -> SeatBuf {
        SeatBuf { ptr: b.ptr, bytes: b.bytes, mem: SeatMem::Whole(b) }
    }

    /// Bytes backed by GPU memory, from the start.
    pub fn mapped(&self) -> usize {
        match &self.mem {
            SeatMem::Whole(b) => b.bytes,
            SeatMem::Grows(g) => g.mapped,
        }
    }

    pub fn grows(&self) -> bool {
        matches!(self.mem, SeatMem::Grows(_))
    }

    /// The geometry of a growing cache and the bytes it has mapped (None for a whole one).
    pub fn growing(&self) -> Option<(crate::seats::CacheGeo, usize)> {
        match &self.mem {
            SeatMem::Whole(_) => None,
            SeatMem::Grows(g) => Some((g.geo, g.mapped)),
        }
    }

    /// Another cache of the same kind and size, empty: whole and zeroed, or growing with nothing mapped.
    pub fn another(&self, g: &Gpu) -> Result<SeatBuf> {
        match &self.mem {
            SeatMem::Whole(b) => Ok(SeatBuf::whole(g.alloc_zeroed(b.bytes)?)),
            SeatMem::Grows(x) => g.reserve_seat_with(x.geo, x.peer),
        }
    }

    /// Map memory behind the rows of the first `tokens` positions (nothing to do when they are, or for a whole cache).
    /// The new bytes are zeroed on the main stream, like a whole cache at load. On an error what was mapped so far
    /// stays and is counted. Returns the bytes added.
    pub fn grow(&mut self, g: &Gpu, tokens: usize) -> Result<usize> {
        let SeatMem::Grows(x) = &mut self.mem else { return Ok(0) };
        let from = x.mapped;
        for (off, n) in x.geo.segments(x.mapped, tokens) {
            debug_assert_eq!(off, x.mapped);
            anyhow::ensure!(off + n <= x.reserved, "a conversation's cache cannot grow past the context it was reserved for");
            x.map(off, n)?;
            g.memset(x.ptr + off as u64, n)?;
        }
        Ok(x.mapped - from)
    }

    /// Give back the memory of whole growth steps past the first `tokens` positions. Waits for everything queued on
    /// the GPU first (all streams): a kernel may still read the rows. Between tokens only; nothing may use the rows
    /// afterwards until `grow` maps them again. Returns the bytes freed.
    pub fn shrink(&mut self, tokens: usize) -> Result<usize> {
        let SeatMem::Grows(x) = &mut self.mem else { return Ok(0) };
        let keep = x.geo.target(tokens);
        if x.mapped <= keep {
            return Ok(0);
        }
        let from = x.mapped;
        x.drain()?;
        while x.segs.last().is_some_and(|s| s.off >= keep) {
            x.unmap_last()?;
        }
        Ok(from - x.mapped)
    }
}

fn seat_access(dev: i32, peer: Option<i32>) -> ([cu::CUmemAccessDesc; 2], usize) {
    use cu::CUmemAccess_flags::*;
    let desc = |id, flags| cu::CUmemAccessDesc {
        location: cu::CUmemLocation { type_: cu::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE, id },
        flags,
    };
    ([desc(dev, CU_MEM_ACCESS_FLAGS_PROT_READWRITE),
      desc(peer.unwrap_or(dev), CU_MEM_ACCESS_FLAGS_PROT_READWRITE)], 1 + usize::from(peer.is_some()))
}

#[test]
fn seat_access_tracks_peer() {
    assert_eq!(seat_access(1, None).1, 1);
    let (d, n) = seat_access(1, Some(0));
    assert_eq!((n, d[0].location.id, d[1].location.id), (2, 1, 0));
    assert_eq!(d[1].flags, cu::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE);
}

impl Grows {
    fn drain(&self) -> Result<()> {
        unsafe {
            let peer = self.peer.map(|(_, ctx)| {
                check(cu::cuCtxSetCurrent(ctx), "bind seat peer")?;
                check(cu::cuCtxSynchronize(), "drain seat peer")
            }).transpose();
            check(cu::cuCtxSetCurrent(self.ctx), "bind seat owner")?;
            check(cu::cuCtxSynchronize(), "drain seat owner")?;
            peer?;
        }
        Ok(())
    }

    fn map(&mut self, off: usize, n: usize) -> Result<()> {
        let at = self.ptr + off as u64;
        let mut h: cu::CUmemGenericAllocationHandle = 0;
        unsafe {
            cu::cuCtxSetCurrent(self.ctx);
            let prop = VmBuf::prop(self.dev);
            check(cu::cuMemCreate(&mut h, n, &prop, 0), "cuMemCreate (conversation seat)")?;
            if let Err(e) = check(cu::cuMemMap(at, n, 0, h, 0), "cuMemMap (conversation seat)") {
                cu::cuMemRelease(h);
                return Err(e);
            }
            let (desc, count) = seat_access(self.dev, self.peer.map(|p| p.0));
            if let Err(e) = check(cu::cuMemSetAccess(at, n, desc.as_ptr(), count), "cuMemSetAccess (conversation seat)") {
                cu::cuMemUnmap(at, n);
                cu::cuMemRelease(h);
                return Err(e);
            }
        }
        let led = crate::memledger::add(crate::memledger::Dev::Gpu(self.ordinal), n, 0, 0);
        self.segs.push(Seg { off, bytes: n, h, led });
        self.mapped = off + n;
        Ok(())
    }

    /// Unmap the last mapping. The caller has waited for the device.
    fn unmap_last(&mut self) -> Result<()> {
        let Some(s) = self.segs.pop() else { return Ok(()) };
        // out of the count first: whatever the driver says, these rows are no longer to be used
        self.mapped = s.off;
        unsafe { unmap_release(self.ptr + s.off as u64, s.bytes, s.h, s.led, "conversation seat") }
    }
}

impl Drop for Grows {
    fn drop(&mut self) {
        unsafe {
            cu::cuCtxSetCurrent(self.ctx);
            if !self.segs.is_empty() {
                // cuMemFree waits for the device, cuMemUnmap does not: kernels still queued may read these pages
                if let Err(e) = self.drain() {
                    eprintln!("retaining seat after failed drain: {e:#}");
                    return;
                }
            }
            while !self.segs.is_empty() {
                if let Err(e) = self.unmap_last() {
                    eprintln!("conversation seat: {e:#}");
                }
            }
            if self.ptr != 0 {
                cu::cuMemAddressFree(self.ptr, self.reserved);
            }
        }
    }
}

/// The device's UUID as nvidia-smi prints it (`GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`): it names a GPU across
/// CUDA_VISIBLE_DEVICES orders and runs (tiering keeps measurements per GPU by it).
pub fn uuid(ordinal: i32) -> String {
    unsafe {
        let mut dev = 0;
        let mut u: cu::CUuuid = std::mem::zeroed();
        if cu::cuInit(0) != cu::CUresult::CUDA_SUCCESS
            || cu::cuDeviceGet(&mut dev, ordinal) != cu::CUresult::CUDA_SUCCESS
            || cu::cuDeviceGetUuid_v2(&mut u, dev) != cu::CUresult::CUDA_SUCCESS
        {
            return format!("GPU-ordinal-{ordinal}");
        }
        let b: Vec<u8> = u.bytes.iter().map(|&c| c as u8).collect();
        let h = |r: std::ops::Range<usize>| b[r].iter().map(|x| format!("{x:02x}")).collect::<String>();
        format!("GPU-{}-{}-{}-{}-{}", h(0..4), h(4..6), h(6..8), h(8..10), h(10..16))
    }
}

#[derive(Clone, Copy)]
pub struct Kernel(cu::CUfunction);
unsafe impl Send for Kernel {}

#[derive(Clone, Copy, Debug)]
pub enum Arg {
    P(u64),
    I(i32),
    F(f32),
}

pub struct Gpu {
    pub ordinal: i32,
    pub name: String,
    pub sms: usize,
    pub arch: u32,
    pub(crate) ctx: cu::CUcontext,
    peer_fault: std::cell::OnceCell<HostBuf>,
    pub stream: cu::CUstream,
    /// second stream for copies that overlap the main stream (prefill expert streaming)
    pub side: cu::CUstream,
    /// third stream for small decode work that runs beside the main stream (the hc mixes), joined by events
    pub par: cu::CUstream,
    /// its kernels were compiled without fused multiply-add (DSX_NOFMA, as resolved for this GPU)
    pub nofma: bool,
    module: cu::CUmodule,
    blas: Cell<cb::cublasHandle_t>,
}

#[derive(Clone, Copy)]
pub struct Event(cu::CUevent);

/// Owning CUDA event destroyed on drop in its originating CUDA context (saving and restoring the
/// calling thread's current context, like `HostBuf::Drop`). Non-`Copy` so partial construction
/// failures automatically destroy any already-created events without leaking driver handles.
pub struct OwnedEvent {
    raw: cu::CUevent,
    ctx: cu::CUcontext,
}

unsafe impl Send for OwnedEvent {}

impl OwnedEvent {
    #[inline]
    pub fn raw(&self) -> Event {
        Event(self.raw)
    }

    #[inline]
    fn from_raw(raw: cu::CUevent, ctx: cu::CUcontext) -> Self {
        Self { raw, ctx }
    }
}

impl Drop for OwnedEvent {
    fn drop(&mut self) {
        if self.raw.is_null() {
            return;
        }
        unsafe {
            let mut prev: cu::CUcontext = std::ptr::null_mut();
            let _ = cu::cuCtxGetCurrent(&mut prev);
            let switched = !self.ctx.is_null() && prev != self.ctx;
            if switched {
                let _ = cu::cuCtxSetCurrent(self.ctx);
            }
            let _ = cu::cuEventDestroy_v2(self.raw);
            if switched {
                let _ = cu::cuCtxSetCurrent(prev);
            }
        }
        self.raw = std::ptr::null_mut();
    }
}

unsafe impl Send for Gpu {}

/// Drain the context that can still write the allocation, even on an early
/// host error. Restore the previous context *after* freeing the resource:
/// Buf::drop binds the receiver, which may differ from the writer.
pub(crate) fn drop_after_peer_sync<T>(writer: cu::CUcontext, resource: T) {
    unsafe {
        let mut prev = std::ptr::null_mut();
        let saved = cu::cuCtxGetCurrent(&mut prev) == cu::CUresult::CUDA_SUCCESS;
        if cu::cuCtxSetCurrent(writer) == cu::CUresult::CUDA_SUCCESS
            && cu::cuCtxSynchronize() == cu::CUresult::CUDA_SUCCESS
        {
            drop(resource);
        } else {
            // Without a completed fence, freeing could race a late DMA.
            std::mem::forget(resource);
            eprintln!("CUDA peer teardown fence failed; retaining allocation");
        }
        if saved {
            let _ = cu::cuCtxSetCurrent(prev);
        }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // nv_wait may still publish a timeout into this mapped host word.
        if let Some(fault) = self.peer_fault.take() {
            drop_after_peer_sync(self.ctx, fault);
        }
    }
}

impl Gpu {
    pub fn new(ordinal: i32) -> Result<Gpu> {
        Self::new_with(ordinal, nofma_for(ordinal))
    }

    /// `nofma`: load the kernels compiled without fused multiply-add
    pub fn new_with(ordinal: i32, nofma: bool) -> Result<Gpu> {
        let kimage: &[u8] = if nofma { KERNEL_IMAGE_NOFMA } else { KERNEL_IMAGE };
        if kimage.is_empty() {
            bail!("built without the `cuda` feature: no kernels");
        }
        unsafe {
            check(cu::cuInit(0), "cuInit")?;
            let mut dev = 0;
            check(cu::cuDeviceGet(&mut dev, ordinal), "cuDeviceGet")?;
            let mut ctx = std::ptr::null_mut();
            check(cu::cuDevicePrimaryCtxRetain(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
            check(cu::cuCtxSetCurrent(ctx), "cuCtxSetCurrent")?;
            let mut name = [0 as std::ffi::c_char; 256];
            check(cu::cuDeviceGetName(name.as_mut_ptr(), 256, dev), "cuDeviceGetName")?;
            let name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
            let attr = |a| -> Result<i32> {
                let mut v = 0;
                check(cu::cuDeviceGetAttribute(&mut v, a, dev), "cuDeviceGetAttribute")?;
                Ok(v)
            };
            use cu::CUdevice_attribute::*;
            let major = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
            let minor = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
            let sms = attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as usize;
            let mut stream = std::ptr::null_mut();
            check(cu::cuStreamCreate(&mut stream, cu::CUstream_flags::CU_STREAM_NON_BLOCKING as u32), "cuStreamCreate")?;
            let mut side = std::ptr::null_mut();
            check(cu::cuStreamCreate(&mut side, cu::CUstream_flags::CU_STREAM_NON_BLOCKING as u32), "cuStreamCreate")?;
            let mut par = std::ptr::null_mut();
            check(cu::cuStreamCreate(&mut par, cu::CUstream_flags::CU_STREAM_NON_BLOCKING as u32), "cuStreamCreate")?;
            let image = {
                let mut v = vec![0u64; kimage.len().div_ceil(8)];
                std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, kimage.len()).copy_from_slice(kimage);
                v
            };
            let mut module = std::ptr::null_mut();
            check(cu::cuModuleLoadData(&mut module, image.as_ptr() as *const c_void), "cuModuleLoadData")?;
            Ok(Gpu { peer_fault: Default::default(), ordinal, name, sms, arch: (major * 10 + minor) as u32, ctx, stream, side, par, nofma, module, blas: Cell::new(std::ptr::null_mut()) })
        }
    }

    /// visible CUDA devices
    pub fn count() -> Result<i32> {
        let mut n = 0;
        unsafe {
            check(cu::cuInit(0), "cuInit")?;
            check(cu::cuDeviceGetCount(&mut n), "cuDeviceGetCount")?;
        }
        Ok(n)
    }

    /// the device is pre-SM80 (SM 7.x: Volta has no cp.async; SM75 is intentionally covered by the same pre-SM80
    /// guards — a multi-arch fatbin JIT'd onto SM75 must also pick the plain gemv): guarded-off kernels take their
    /// plain fallback, chosen at run time. arch is major*10+minor (70, 86, 120 — not the __CUDA_ARCH__ scale of
    /// 700/800); pre-SM80 = arch < 80.
    pub fn is_pre_sm80(&self) -> bool {
        self.arch < 80
    }

    /// host -> device bandwidth from pinned memory in GB/s (best of 3 copies of `stage`), which tells the link
    /// width apart (x16 vs x4)
    pub fn h2d_gbs(&self, stage: &HostBuf) -> Result<f64> {
        let d = self.alloc(stage.bytes)?;
        let mut best = 0f64;
        for _ in 0..3 {
            let t = std::time::Instant::now();
            self.htod(d.ptr, stage.as_slice::<u8>())?;
            self.sync()?;
            best = best.max(stage.bytes as f64 / t.elapsed().as_secs_f64() / 1e9);
        }
        Ok(best)
    }

    pub fn bind(&self) {
        unsafe { cu::cuCtxSetCurrent(self.ctx) };
    }

    fn blas(&self) -> Result<cb::cublasHandle_t> {
        if self.blas.get().is_null() {
            self.bind();
            let mut h = std::ptr::null_mut();
            unsafe {
                let st = cb::cublasCreate_v2(&mut h);
                if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                    bail!("cublasCreate: {st:?}");
                }
                cb::cublasSetStream_v2(h, self.stream.cast());
            }
            self.blas.set(h);
        }
        Ok(self.blas.get())
    }

    /// Rebind the cached cuBLAS handle (if already created) to `stream`.
    pub(crate) fn set_blas_stream(&self, stream: cu::CUstream) -> Result<()> {
        let h = self.blas.get();
        if !h.is_null() {
            self.bind();
            let st = unsafe { cb::cublasSetStream_v2(h, stream.cast()) };
            if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                bail!("cublasSetStream_v2: {st:?}");
            }
        }
        Ok(())
    }

    /// y[rows][ldy] (f32) = x[rows][inp] (f16) . w[out][inp]^T (f16), f32 accumulation (tensor cores)
    pub fn gemm_f16(&self, x: u64, w: u64, y: u64, rows: usize, inp: usize, out: usize, ldy: usize) -> Result<()> {
        let h = self.blas()?;
        self.bind();
        let (alpha, beta) = (1f32, 0f32);
        // column-major view: y^T (out x rows) = W (out x inp) . x^T (inp x rows)
        let st = unsafe {
            cb::cublasGemmEx(
                h,
                cb::cublasOperation_t::CUBLAS_OP_T,
                cb::cublasOperation_t::CUBLAS_OP_N,
                out as i32,
                rows as i32,
                inp as i32,
                (&alpha as *const f32).cast(),
                w as *const c_void,
                cb::cudaDataType_t::CUDA_R_16F,
                inp as i32,
                x as *const c_void,
                cb::cudaDataType_t::CUDA_R_16F,
                inp as i32,
                (&beta as *const f32).cast(),
                y as *mut c_void,
                cb::cudaDataType_t::CUDA_R_32F,
                ldy as i32,
                cb::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cb::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        };
        if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            bail!("cublasGemmEx: {st:?}");
        }
        Ok(())
    }

    /// y[rows][ldy] (f32) = x[rows][inp] (bf16) . w[out][inp]^T (bf16), f32 accumulation
    pub fn gemm_bf16(&self, x: u64, w: u64, y: u64, rows: usize, inp: usize, out: usize, ldy: usize) -> Result<()> {
        let h = self.blas()?;
        self.bind();
        let (alpha, beta) = (1f32, 0f32);
        // column-major view: y^T (out x rows) = W (out x inp) . x^T (inp x rows)
        let st = unsafe {
            cb::cublasGemmEx(
                h,
                cb::cublasOperation_t::CUBLAS_OP_T,
                cb::cublasOperation_t::CUBLAS_OP_N,
                out as i32,
                rows as i32,
                inp as i32,
                (&alpha as *const f32).cast(),
                w as *const c_void,
                cb::cudaDataType_t::CUDA_R_16BF,
                inp as i32,
                x as *const c_void,
                cb::cudaDataType_t::CUDA_R_16BF,
                inp as i32,
                (&beta as *const f32).cast(),
                y as *mut c_void,
                cb::cudaDataType_t::CUDA_R_32F,
                ldy as i32,
                cb::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cb::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        };
        if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            bail!("cublasGemmEx: {st:?}");
        }
        Ok(())
    }

    /// Batched bf16 GEMM, f32 out, `batch` problems at fixed strides (elements):
    /// y[rows][ldy] = x[rows][ldx] . op(w), with op(w) = w[out][ldw]^T (`w_t`) or w[inp][ldw] (not `w_t`)
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16_sb(&self, w_t: bool, x: u64, w: u64, y: u64, rows: usize, inp: usize, out: usize, ldx: usize, ldw: usize, ldy: usize,
                        sx: usize, sw: usize, sy: usize, batch: usize) -> Result<()> {
        let h = self.blas()?;
        self.bind();
        let (alpha, beta) = (1f32, 0f32);
        // column-major view: y^T (out x rows) = op(W) (out x inp) . x^T (inp x rows)
        let st = unsafe {
            cb::cublasGemmStridedBatchedEx(
                h,
                if w_t { cb::cublasOperation_t::CUBLAS_OP_T } else { cb::cublasOperation_t::CUBLAS_OP_N },
                cb::cublasOperation_t::CUBLAS_OP_N,
                out as i32,
                rows as i32,
                inp as i32,
                (&alpha as *const f32).cast(),
                w as *const c_void,
                cb::cudaDataType_t::CUDA_R_16BF,
                ldw as i32,
                sw as i64,
                x as *const c_void,
                cb::cudaDataType_t::CUDA_R_16BF,
                ldx as i32,
                sx as i64,
                (&beta as *const f32).cast(),
                y as *mut c_void,
                cb::cudaDataType_t::CUDA_R_32F,
                ldy as i32,
                sy as i64,
                batch as i32,
                cb::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cb::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        };
        if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            bail!("cublasGemmStridedBatchedEx: {st:?}");
        }
        Ok(())
    }

    /// y[rows][ldy] (f32) = x[rows][inp] (f32) . w[out][inp]^T (f32), exact f32 (no TF32)
    pub fn gemm_f32(&self, x: u64, w: u64, y: u64, rows: usize, inp: usize, out: usize, ldy: usize) -> Result<()> {
        let h = self.blas()?;
        self.bind();
        let (alpha, beta) = (1f32, 0f32);
        let st = unsafe {
            cb::cublasSgemm_v2(
                h,
                cb::cublasOperation_t::CUBLAS_OP_T,
                cb::cublasOperation_t::CUBLAS_OP_N,
                out as i32,
                rows as i32,
                inp as i32,
                &alpha,
                w as *const f32,
                inp as i32,
                x as *const f32,
                inp as i32,
                &beta,
                y as *mut f32,
                ldy as i32,
            )
        };
        if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            bail!("cublasSgemm: {st:?}");
        }
        Ok(())
    }

    pub fn dtod(&self, dst: u64, src: u64, bytes: usize) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuMemcpyDtoDAsync_v2(dst, src, bytes, self.stream), "cuMemcpyDtoDAsync") }
    }

    /// Record a device -> host copy on the stream (host destination may be CUDA-registered or pageable).
    pub fn dtoh_ptr(&self, dst: *mut u8, src: u64, bytes: usize) -> Result<()> {
        self.bind();
        unsafe {
            check(cu::cuMemcpyDtoHAsync_v2(dst as *mut c_void, src, bytes, self.stream), "cuMemcpyDtoHAsync")?;
            Ok(())
        }
    }

    /// Record a host -> device copy on the stream (host source should be page-locked for real asynchrony).
    pub fn htod_ptr(&self, dst: u64, src: *const u8, bytes: usize) -> Result<()> {
        self.bind();
        unsafe {
            check(cu::cuMemcpyHtoDAsync_v2(dst, src as *const c_void, bytes, self.stream), "cuMemcpyHtoDAsync")?;
            Ok(())
        }
    }

    pub fn kernel(&self, name: &str) -> Result<Kernel> {
        let c = CString::new(name)?;
        let mut f = std::ptr::null_mut();
        unsafe { check(cu::cuModuleGetFunction(&mut f, self.module, c.as_ptr()), name)? };
        Ok(Kernel(f))
    }

    pub fn set_smem(&self, k: Kernel, bytes: usize) -> Result<()> {
        unsafe {
            check(
                cu::cuFuncSetAttribute(
                    k.0,
                    cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    bytes as i32,
                ),
                "cuFuncSetAttribute",
            )
        }
    }

    #[track_caller]
    pub fn alloc(&self, bytes: usize) -> Result<Buf> {
        self.bind();
        let mut p = 0;
        unsafe { check(cu::cuMemAlloc_v2(&mut p, bytes.max(1)), "cuMemAlloc")? };
        let led = crate::memledger::add(crate::memledger::Dev::Gpu(self.ordinal), bytes.max(1), 0, 0);
        Ok(Buf { ptr: p, bytes, ctx: self.ctx, led })
    }

    /// A `VmBuf` of at least `bytes` in chunks of at least `chunk` bytes (rounded up to the allocation granularity),
    /// every chunk mapped.
    pub fn alloc_chunked(&self, bytes: usize, chunk: usize) -> Result<VmBuf> {
        self.bind();
        let mut dev: cu::CUdevice = 0;
        unsafe { check(cu::cuDeviceGet(&mut dev, self.ordinal), "cuDeviceGet")? };
        let prop = VmBuf::prop(dev);
        let mut gran = 0usize;
        unsafe { check(cu::cuMemGetAllocationGranularity(&mut gran, &prop, cu::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM), "cuMemGetAllocationGranularity")? };
        let chunk = chunk.max(1).next_multiple_of(gran.max(1));
        let n = bytes.max(1).div_ceil(chunk);
        let mut ptr = 0;
        unsafe { check(cu::cuMemAddressReserve(&mut ptr, n * chunk, 0, 0, 0), "cuMemAddressReserve")? };
        let mut v = VmBuf { ptr, bytes: n * chunk, chunk, handles: vec![None; n], leds: vec![0; n], ctx: self.ctx, ordinal: self.ordinal, dev };
        for i in 0..n {
            v.map(i)?;
        }
        Ok(v)
    }

    /// A conversation cache that grows (`SeatBuf::grow`): addresses for the whole context (`geo.full` bytes), no memory
    /// mapped yet. `geo.gran` is raised to the driver's granularity.
    pub fn reserve_seat(&self, geo: crate::seats::CacheGeo) -> Result<SeatBuf> {
        self.reserve_seat_peer(geo, None)
    }

    pub fn reserve_seat_peer(&self, geo: crate::seats::CacheGeo, other: Option<&Gpu>) -> Result<SeatBuf> {
        let peer = other.map(|gpu| -> Result<_> {
            let mut dev = 0;
            unsafe { check(cu::cuDeviceGet(&mut dev, gpu.ordinal), "seat peer device")? };
            Ok((dev, gpu.ctx))
        }).transpose()?;
        self.reserve_seat_with(geo, peer)
    }

    fn reserve_seat_with(&self, geo: crate::seats::CacheGeo, peer: Option<(i32, cu::CUcontext)>) -> Result<SeatBuf> {
        self.bind();
        let mut dev: cu::CUdevice = 0;
        unsafe { check(cu::cuDeviceGet(&mut dev, self.ordinal), "cuDeviceGet")? };
        let prop = VmBuf::prop(dev);
        let mut gran = 0usize;
        unsafe { check(cu::cuMemGetAllocationGranularity(&mut gran, &prop, cu::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM), "cuMemGetAllocationGranularity")? };
        let geo = crate::seats::CacheGeo { gran: gran.max(geo.gran).max(1), ..geo };
        let reserved = geo.full.max(1).next_multiple_of(geo.gran);
        let mut ptr = 0;
        unsafe { check(cu::cuMemAddressReserve(&mut ptr, reserved, 0, 0, 0), "cuMemAddressReserve (conversation seat)")? };
        Ok(SeatBuf { ptr, bytes: geo.full, mem: SeatMem::Grows(Grows { peer, geo, segs: vec![], mapped: 0, ptr, reserved, ctx: self.ctx, ordinal: self.ordinal, dev }) })
    }

    #[track_caller]
    pub fn alloc_zeroed(&self, bytes: usize) -> Result<Buf> {
        let b = self.alloc(bytes)?;
        self.memset(b.ptr, bytes)?;
        Ok(b)
    }

    pub fn memset(&self, ptr: u64, bytes: usize) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuMemsetD8Async(ptr, 0, bytes, self.stream), "cuMemsetD8Async") }
    }

    /// New buffer holding `data`, in stream order (a NULL-stream cuMemcpyHtoD from pageable memory can return before
    /// its DMA lands, and our non-blocking stream does not wait for it: kernels read stale tails).
    #[track_caller]
    pub fn upload<T: Copy>(&self, data: &[T]) -> Result<Buf> {
        let b = self.alloc(std::mem::size_of_val(data))?;
        self.htod_sync(b.ptr, data)?;
        Ok(b)
    }

    /// synchronous copy host -> device (any host memory)
    /// Copy in stream order (after everything already queued) and wait: `src` may be reused on return.
    /// (A plain cuMemcpyHtoD runs on the NULL stream, which does not order against our non-blocking stream.)
    pub fn htod_sync<T: Copy>(&self, dst: u64, src: &[T]) -> Result<()> {
        self.bind();
        unsafe {
            check(cu::cuMemcpyHtoDAsync_v2(dst, src.as_ptr() as *const c_void, std::mem::size_of_val(src), self.stream), "cuMemcpyHtoDAsync")?;
            check(cu::cuStreamSynchronize(self.stream), "cuStreamSynchronize")
        }
    }

    /// async copy on the stream; `src` must be page-locked (registered) for real asynchrony
    pub fn htod<T: Copy>(&self, dst: u64, src: &[T]) -> Result<()> {
        self.bind();
        unsafe {
            check(
                cu::cuMemcpyHtoDAsync_v2(dst, src.as_ptr() as *const c_void, std::mem::size_of_val(src), self.stream),
                "cuMemcpyHtoDAsync",
            )
        }
    }

    pub fn dtoh<T: Copy>(&self, dst: &mut [T], src: u64) -> Result<()> {
        self.bind();
        unsafe {
            check(
                cu::cuMemcpyDtoHAsync_v2(dst.as_mut_ptr() as *mut c_void, src, std::mem::size_of_val(dst), self.stream),
                "cuMemcpyDtoHAsync",
            )
        }
    }

    pub fn download<T: Copy + Default>(&self, src: u64, n: usize) -> Result<Vec<T>> {
        let mut v = vec![T::default(); n];
        self.sync()?;
        unsafe { check(cu::cuMemcpyDtoH_v2(v.as_mut_ptr() as *mut c_void, src, n * std::mem::size_of::<T>()), "cuMemcpyDtoH")? };
        Ok(v)
    }

    // An error-only doorbell. Success requires no extra transfers or syncs.
    pub(crate) fn peer_fault_ptr(&self) -> Result<u64> {
        if self.peer_fault.get().is_none() {
            self.bind();
            let _ = self.peer_fault.set(HostBuf::new(4)?);
        }
        self.peer_fault.get().unwrap().dev_ptr(self)
    }

    pub(crate) fn check_peer(&self) -> Result<()> {
        if let Some(f) = self.peer_fault.get() {
            anyhow::ensure!(unsafe { f.host_ptr().cast::<u32>().read_volatile() } == 0,
                "NVLink peer timeout or remote abort (sticky)");
        }
        Ok(())
    }

    pub fn sync(&self) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuStreamSynchronize(self.stream), "cuStreamSynchronize") }?;
        self.check_peer()
    }

    /// Wait for everything queued on this GPU's context, every stream (main, side, par).
    pub fn ctx_sync(&self) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuCtxSynchronize(), "cuCtxSynchronize") }?;
        self.check_peer()
    }

    /// PCI bus id ("0000:2D:00.0"), to match this device with nvidia-smi and Windows
    pub fn pci_bus_id(&self) -> String {
        let mut dev = 0;
        let mut b = [0 as std::ffi::c_char; 32];
        unsafe {
            if cu::cuDeviceGet(&mut dev, self.ordinal) as u32 != 0 || cu::cuDeviceGetPCIBusId(b.as_mut_ptr(), b.len() as i32, dev) as u32 != 0 {
                return String::new();
            }
            std::ffi::CStr::from_ptr(b.as_ptr()).to_string_lossy().into_owned()
        }
    }

    pub fn mem_info(&self) -> Result<(usize, usize)> {
        self.bind();
        let (mut free, mut total) = (0, 0);
        unsafe { check(cu::cuMemGetInfo_v2(&mut free, &mut total), "cuMemGetInfo")? };
        Ok((free, total))
    }

    pub fn event(&self) -> Result<Event> {
        self.bind();
        let mut e = std::ptr::null_mut();
        unsafe { check(cu::cuEventCreate(&mut e, cu::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32), "cuEventCreate")? };
        Ok(Event(e))
    }

    /// Owning event destroyed automatically on drop in this GPU's context.
    pub fn owned_event(&self) -> Result<OwnedEvent> {
        let e = self.event()?;
        Ok(OwnedEvent::from_raw(e.0, self.ctx))
    }

    /// an event with timing enabled (for `elapsed_ms`)
    pub fn timed_event(&self) -> Result<Event> {
        self.bind();
        let mut e = std::ptr::null_mut();
        unsafe { check(cu::cuEventCreate(&mut e, 0), "cuEventCreate")? };
        Ok(Event(e))
    }

    /// Owning timed event destroyed automatically on drop in this GPU's context.
    pub fn owned_timed_event(&self) -> Result<OwnedEvent> {
        let e = self.timed_event()?;
        Ok(OwnedEvent::from_raw(e.0, self.ctx))
    }

    /// Destroy a raw `Event` in this GPU's context, saving and restoring the caller's current context.
    pub fn destroy_event(&self, e: Event) -> Result<()> {
        if e.0.is_null() {
            return Ok(());
        }
        unsafe {
            let mut prev: cu::CUcontext = std::ptr::null_mut();
            let _ = cu::cuCtxGetCurrent(&mut prev);
            let switched = !self.ctx.is_null() && prev != self.ctx;
            if switched {
                let _ = cu::cuCtxSetCurrent(self.ctx);
            }
            let r = cu::cuEventDestroy_v2(e.0);
            if switched {
                let _ = cu::cuCtxSetCurrent(prev);
            }
            check(r, "cuEventDestroy")
        }
    }

    /// milliseconds between two completed timed events
    pub fn elapsed_ms(&self, a: Event, b: Event) -> Result<f32> {
        let mut ms = 0f32;
        unsafe { check(cu::cuEventElapsedTime_v2(&mut ms, a.0, b.0), "cuEventElapsedTime")? };
        Ok(ms)
    }

    /// record `e` on the main (side = false) or side stream
    pub fn record(&self, e: Event, side: bool) -> Result<()> {
        // the stream is this context's: another context current (a DSpark draft on an aux GPU) fails the record
        self.bind();
        unsafe { check(cu::cuEventRecord(e.0, if side { self.side } else { self.stream }), "cuEventRecord") }
    }

    /// make the main (side = false) or side stream wait for `e`
    pub fn wait(&self, e: Event, side: bool) -> Result<()> {
        unsafe { check(cu::cuStreamWaitEvent(if side { self.side } else { self.stream }, e.0, 0), "cuStreamWaitEvent") }
    }

    /// async host->device copy on the side stream (`src` should be page-locked to overlap)
    pub fn htod_side<T: Copy>(&self, dst: u64, src: &[T]) -> Result<()> {
        self.bind();
        unsafe {
            check(
                cu::cuMemcpyHtoDAsync_v2(dst, src.as_ptr() as *const c_void, std::mem::size_of_val(src), self.side),
                "cuMemcpyHtoDAsync",
            )
        }
    }

    /// Stream waits until the u32 at `addr` (device-visible, e.g. mapped host memory) is >= `value`.
    pub fn wait_value(&self, addr: u64, value: u32) -> Result<()> {
        unsafe {
            check(
                cu::cuStreamWaitValue32_v2(self.stream, addr, value, cu::CUstreamWaitValue_flags::CU_STREAM_WAIT_VALUE_GEQ as u32),
                "cuStreamWaitValue32",
            )
        }
    }

    /// Stream writes `value` to the u32 at `addr` once prior work on the stream is done.
    pub fn write_value(&self, addr: u64, value: u32) -> Result<()> {
        unsafe { check(cu::cuStreamWriteValue32_v2(self.stream, addr, value, 0), "cuStreamWriteValue32") }
    }

    pub fn launch(&self, k: Kernel, grid: (u32, u32, u32), block: u32, smem: u32, args: &[Arg]) -> Result<()> {
        self.launch_on(self.stream, k, grid, block, smem, args)
    }

    /// launch on the par stream (see `par`)
    pub fn launch_par(&self, k: Kernel, grid: (u32, u32, u32), block: u32, smem: u32, args: &[Arg]) -> Result<()> {
        self.launch_on(self.par, k, grid, block, smem, args)
    }

    /// fork: the par stream waits for everything enqueued on the main stream so far (`e` is recorded there)
    pub fn par_after_main(&self, e: Event) -> Result<()> {
        unsafe {
            check(cu::cuEventRecord(e.0, self.stream), "cuEventRecord")?;
            check(cu::cuStreamWaitEvent(self.par, e.0, 0), "cuStreamWaitEvent")
        }
    }

    /// join: record `e` on the par stream (the main stream waits for it with `wait(e, false)`)
    pub fn record_par(&self, e: Event) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuEventRecord(e.0, self.par), "cuEventRecord") }
    }

    /// launch on the side stream (background work that must not wait behind the main stream)
    pub fn launch_side(&self, k: Kernel, grid: (u32, u32, u32), block: u32, smem: u32, args: &[Arg]) -> Result<()> {
        self.launch_on(self.side, k, grid, block, smem, args)
    }

    /// true once all work recorded before `e` has finished (non-blocking)
    pub fn done(&self, e: Event) -> Result<bool> {
        self.bind();
        match unsafe { cu::cuEventQuery(e.0) } {
            cu::CUresult::CUDA_SUCCESS => Ok(true),
            cu::CUresult::CUDA_ERROR_NOT_READY => Ok(false),
            r => check(r, "cuEventQuery").map(|_| false),
        }
    }

    /// host waits for the work recorded before `e` (and nothing queued after it)
    pub fn event_sync(&self, e: Event) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuEventSynchronize(e.0), "cuEventSynchronize") }?;
        self.check_peer()
    }

    pub fn side_sync(&self) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuStreamSynchronize(self.side), "cuStreamSynchronize") }
    }

    fn launch_on(&self, stream: cu::CUstream, k: Kernel, grid: (u32, u32, u32), block: u32, smem: u32, args: &[Arg]) -> Result<()> {
        let mut vals = [0u64; 32];
        let mut ptrs = [std::ptr::null_mut::<c_void>(); 32];
        for (i, a) in args.iter().enumerate() {
            vals[i] = match *a {
                Arg::P(p) => p,
                Arg::I(v) => v as u32 as u64,
                Arg::F(v) => v.to_bits() as u64,
            };
        }
        for i in 0..args.len() {
            ptrs[i] = (&mut vals[i] as *mut u64).cast();
        }
        self.bind();
        unsafe {
            check(
                cu::cuLaunchKernel(k.0, grid.0, grid.1, grid.2, block, 1, 1, smem, stream, ptrs.as_mut_ptr(), std::ptr::null_mut()),
                "cuLaunchKernel",
            )
        }
    }
}

/// Host memory registered with CUDA (page-locked, DMA-able). Allocated 2 MB-aligned with transparent huge pages:
/// on .102 the IOMMU halves DMA bandwidth from 4 KB-page memory (13 vs 24.7 GB/s measured).
pub struct HostBuf {
    ptr: *mut u8,
    pub bytes: usize,
    /// Windows: allocated with VirtualAlloc(MEM_LARGE_PAGES) (freed with VirtualFree, not the Rust allocator)
    large: bool,
    /// registered ranges (offset, len): one, or 2 GiB pieces for hugepage buffers over 4 GiB
    regs: Vec<(usize, usize)>,
    /// CUDA context that was current when `regs` were registered (rebound on `Drop` if needed so
    /// dropping an `Arc<HostBuf>` on a non-engine worker thread can still call `cuMemHostUnregister`).
    ctx: cu::CUcontext,
    /// memory ledger id (DSX_MEMLEDGER)
    led: u64,
}

unsafe impl Send for HostBuf {}
unsafe impl Sync for HostBuf {}

impl HostBuf {
    /// buffers over 4 GiB are registered in pieces of this size (from the start); a copy must not cross a piece
    /// boundary (cuMemcpyHtoDAsync: invalid argument), so callers lay their contents out within pieces
    pub const PIECE: usize = 2 << 30;

    #[track_caller]
    pub fn new(bytes: usize) -> Result<HostBuf> {
        HostBuf::new_capped(bytes, usize::MAX)
    }

    /// Like `new`, but registers only the first `pin_max` bytes (whole pieces) with CUDA; the rest stays ordinary
    /// RAM. For the expert arena on Windows, where 4 KiB pages hit a lock limit (a 78 GB arena refused, a 66 GB one
    /// left no room for the small pinned buffers): the CPU computes its experts from any RAM, and the few copies of
    /// unpinned experts to a GPU go through the driver's pageable path (synchronous, slower). Callers put the experts
    /// they copy most at the start.
    #[track_caller]
    pub fn new_capped(bytes: usize, pin_max: usize) -> Result<HostBuf> {
        let align = 2 << 20;
        let size = bytes.div_ceil(align) * align;
        unsafe {
            let layout = std::alloc::Layout::from_size_align(size, align)?;
            // Windows: 2 MB pages when the account holds "Lock pages in memory" (they are never paged out, so big
            // buffers are not held to the 4 KiB-page lock limit that refused a 78 GB arena); else the Rust allocator
            let large_ptr = if size > 1 << 30 { win_large::alloc(size) } else { std::ptr::null_mut() };
            let large = !large_ptr.is_null();
            let ptr = if large { large_ptr } else { std::alloc::alloc(layout) };
            if ptr.is_null() {
                bail!("host alloc of {size} bytes failed");
            }
            let want_huge = arena_hugepage_enabled(std::env::var("DSX_ARENA_HUGEPAGE").ok().as_deref());
            if size > 1 << 30 {
                // off Windows the buffer is advised MADV_HUGEPAGE below unless DSX_ARENA_HUGEPAGE disables it
                let pages = if large {
                    "2 MB"
                } else if cfg!(windows) {
                    "4 KiB"
                } else if !want_huge {
                    "4 KiB (DSX_ARENA_HUGEPAGE=0)"
                } else {
                    "transparent huge (madvise)"
                };
                eprintln!("host buffer: {:.1} GB in {pages} pages", size as f64 / 1e9);
            }
            // hugepages, then zero on all cores: zeroing first (alloc_zeroed: posix_memalign + a one-thread memset,
            // 26 s for the 107.6 GB arena) faulted every page in as 4 KiB before the madvise, and 4 KiB pinned pages
            // copy to an RTX 3090 at 13.5 GB/s against 24.6 from hugepages (bench/pcie.cu)
            // large pages arrive committed, resident and zeroed
            let mut huge_advised = false;
            if !large {
                if cfg!(target_os = "linux") && want_huge {
                    match libc_madvise(ptr, size) {
                        Ok(()) => {
                            huge_advised = true;
                            if size > 1 << 30 {
                                eprintln!("host buffer: {:.1} GB MADV_HUGEPAGE advised (before cuMemHostRegister)", size as f64 / 1e9);
                            }
                        }
                        Err(e) => {
                            eprintln!("host buffer: warning: MADV_HUGEPAGE failed for {:.1} GB: {e} (continuing with default pages)", size as f64 / 1e9);
                        }
                    }
                }
                if size >= NO_DUMP_BYTES {
                    leave_out_of_dumps(ptr, size, true);
                }
                fault_in_paced(ptr, size, align, huge_advised);
            }
            // PORTABLE | DEVICEMAP: usable from every context, and addressable by kernels (zero-copy)
            // one cuMemHostRegister of ~100 GB of hugepages raised memory pressure past systemd-oomd's limit within
            // half a minute (a 4 KiB-page buffer of the same size registers in ~8 s without it), so big buffers are
            // registered in 2 GiB pieces, waiting between pieces while pressure is high; the pieces are contiguous and
            // only host pointers into them are used (dev_ptr is for small buffers)
            let piece = if size > 4 << 30 { HostBuf::PIECE } else { size };
            let mut ctx: cu::CUcontext = std::ptr::null_mut();
            let _ = cu::cuCtxGetCurrent(&mut ctx);
            let mut regs = vec![];
            let mut off = 0;
            let mut waited = 0f64;
            while off < size && off + piece.min(size - off) <= pin_max {
                let n = piece.min(size - off);
                check(cu::cuMemHostRegister_v2(ptr.add(off) as *mut c_void, n, 1 | 2), "cuMemHostRegister")?;
                regs.push((off, n));
                off += n;
                while off < size && waited < 120.0 && mem_pressure() > 20.0 {
                    std::thread::sleep(std::time::Duration::from_millis(500));
                    waited += 0.5;
                }
            }
            if regs.len() > 1 && std::env::var_os("DSX_TIME_PIN").is_some() {
                eprintln!("host buffer: registered in {} pieces, {waited:.1} s waiting on memory pressure", regs.len());
            }
            let pinned = regs.iter().map(|r| r.1).sum();
            let led = crate::memledger::add(crate::memledger::Dev::Host, size, ptr as usize, pinned);
            Ok(HostBuf { ptr, bytes: size, large, regs, ctx, led })
        }
    }
    pub fn host_ptr(&self) -> *mut u8 {
        self.ptr
    }
    /// bytes registered with CUDA (all of them unless created with `new_capped`)
    pub fn pinned_bytes(&self) -> usize {
        self.regs.iter().map(|r| r.1).sum()
    }
    /// The device address of this memory in `gpu`'s context (zero-copy access from kernels).
    pub fn dev_ptr(&self, gpu: &Gpu) -> Result<u64> {
        gpu.bind();
        let mut d = 0;
        unsafe { check(cu::cuMemHostGetDevicePointer_v2(&mut d, self.ptr as *mut c_void, 0), "cuMemHostGetDevicePointer")? };
        Ok(d)
    }
    pub fn as_slice<T: Copy>(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const T, self.bytes / std::mem::size_of::<T>()) }
    }
    pub fn as_mut_slice<T: Copy>(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut T, self.bytes / std::mem::size_of::<T>()) }
    }
}

impl Drop for HostBuf {
    fn drop(&mut self) {
        crate::memledger::remove(self.led);
        unsafe {
            if !self.regs.is_empty() {
                // `cuMemHostUnregister` requires a bound CUDA context. Save and restore the
                // calling thread's current context so dropping an `Arc<HostBuf>` from a detached
                // worker thread (which has no context bound) unregisters cleanly without affecting
                // engine-thread context state.
                let mut prev: cu::CUcontext = std::ptr::null_mut();
                let _ = cu::cuCtxGetCurrent(&mut prev);
                let switched = !self.ctx.is_null() && prev != self.ctx;
                if switched {
                    let _ = cu::cuCtxSetCurrent(self.ctx);
                }
                for &(off, _) in &self.regs {
                    cu::cuMemHostUnregister(self.ptr.add(off) as *mut c_void);
                }
                if switched {
                    let _ = cu::cuCtxSetCurrent(prev);
                }
            }
            if self.large {
                win_large::free(self.ptr);
            } else {
                if self.bytes >= NO_DUMP_BYTES {
                    // the allocator may hand the pages out again
                    leave_out_of_dumps(self.ptr, self.bytes, false);
                }
                std::alloc::dealloc(self.ptr, std::alloc::Layout::from_size_align(self.bytes, 2 << 20).unwrap());
            }
        }
    }
}

#[cfg(unix)]
unsafe extern "C" {
    fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
}
/// Large-page host memory on Windows; elsewhere `alloc` returns null and the caller uses the Rust allocator.
mod win_large {
    #[cfg(windows)]
    mod sys {
        use std::ffi::c_void;
        #[repr(C)]
        pub struct Luid {
            pub low: u32,
            pub high: i32,
        }
        #[repr(C)]
        pub struct TokenPrivileges {
            pub count: u32,
            pub luid: Luid,
            pub attributes: u32,
        }
        unsafe extern "system" {
            pub fn GetCurrentProcess() -> isize;
            pub fn GetLastError() -> u32;
            pub fn CloseHandle(h: isize) -> i32;
            pub fn VirtualAlloc(addr: *mut c_void, size: usize, kind: u32, protect: u32) -> *mut c_void;
            pub fn VirtualFree(addr: *mut c_void, size: usize, kind: u32) -> i32;
            pub fn GetLargePageMinimum() -> usize;
        }
        #[link(name = "advapi32")]
        unsafe extern "system" {
            pub fn OpenProcessToken(process: isize, access: u32, token: *mut isize) -> i32;
            pub fn LookupPrivilegeValueW(system: *const u16, name: *const u16, luid: *mut Luid) -> i32;
            pub fn AdjustTokenPrivileges(token: isize, disable_all: i32, new: *const TokenPrivileges, len: u32,
                                         prev: *mut c_void, ret_len: *mut u32) -> i32;
        }
    }

    /// Enable SeLockMemoryPrivilege in this process (the account must hold "Lock pages in memory") and allocate
    /// `size` bytes (a multiple of 2 MB) of large pages; null when either step fails.
    #[cfg(windows)]
    pub fn alloc(size: usize) -> *mut u8 {
        use sys::*;
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let ok = *ENABLED.get_or_init(|| unsafe {
            let mut tok = 0isize;
            if OpenProcessToken(GetCurrentProcess(), 0x0020 | 0x0008, &mut tok) == 0 {
                return false;
            }
            let name: Vec<u16> = "SeLockMemoryPrivilege\0".encode_utf16().collect();
            let mut tp = TokenPrivileges { count: 1, luid: Luid { low: 0, high: 0 }, attributes: 2 };
            let r = LookupPrivilegeValueW(std::ptr::null(), name.as_ptr(), &mut tp.luid) != 0
                && AdjustTokenPrivileges(tok, 0, &tp, 0, std::ptr::null_mut(), std::ptr::null_mut()) != 0
                && GetLastError() == 0; // ERROR_NOT_ALL_ASSIGNED (1300): the account lacks the right
            CloseHandle(tok);
            if !r {
                eprintln!("host buffer: no \"Lock pages in memory\" right; 4 KiB pages");
            }
            r
        });
        let min = unsafe { GetLargePageMinimum() };
        if !ok || min == 0 || size % min != 0 {
            return std::ptr::null_mut();
        }
        // MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES, PAGE_READWRITE
        let p = unsafe { VirtualAlloc(std::ptr::null_mut(), size, 0x1000 | 0x2000 | 0x2000_0000, 0x04) };
        if p.is_null() {
            eprintln!("host buffer: large-page allocation of {:.1} GB failed (error {}); 4 KiB pages", size as f64 / 1e9,
                      unsafe { GetLastError() });
        }
        p as *mut u8
    }
    #[cfg(windows)]
    pub unsafe fn free(p: *mut u8) {
        unsafe { sys::VirtualFree(p as *mut std::ffi::c_void, 0, 0x8000) };
    }
    #[cfg(not(windows))]
    pub fn alloc(_size: usize) -> *mut u8 {
        std::ptr::null_mut()
    }
    #[cfg(not(windows))]
    pub unsafe fn free(_p: *mut u8) {}
}

/// Windows: no transparent huge pages (2 MB pages there need the "Lock pages in memory" right and a dedicated
/// VirtualAlloc), so the arena uses 4 KiB pages and the page-size advice is a no-op.
#[cfg(windows)]
unsafe fn madvise(_addr: *mut c_void, _len: usize, _advice: i32) -> i32 {
    0
}

/// /proc/pressure/memory's "some avg10" (percent of the last 10 s with a task stalled on memory)
fn mem_pressure() -> f64 {
    std::fs::read_to_string("/proc/pressure/memory")
        .ok()
        .and_then(|s| s.lines().next().and_then(|l| l.split_whitespace().find_map(|w| w.strip_prefix("avg10=")).and_then(|v| v.parse().ok())))
        .unwrap_or(0.0)
}

/// Zero (fault in) `size` bytes at `ptr` on all cores, 1 GiB at a time. Hugepage faults may compact memory, and 16
/// threads stalling in compaction drove memory pressure past systemd-oomd's limit (50% for 20 s) and got the process
/// killed; so between chunks this waits while /proc/pressure/memory's "some avg10" is above 20%, and after 60 s of
/// waiting in total it gives up on hugepages (MADV_NOHUGEPAGE) for the rest.
unsafe fn fault_in_paced(ptr: *mut u8, size: usize, align: usize, mut huge: bool) {
    use rayon::prelude::*;
    let pressure = mem_pressure;
    let (base, chunk) = (ptr as usize, 1usize << 30);
    let mut waited = 0f64;
    let mut off = 0;
    while off < size {
        let n = chunk.min(size - off);
        (0..n / align).into_par_iter().for_each(|i| unsafe { std::ptr::write_bytes((base + off + i * align) as *mut u8, 0, align) });
        off += n;
        while huge && off < size && pressure() > 20.0 {
            if waited >= 60.0 {
                const MADV_NOHUGEPAGE: i32 = 15;
                unsafe { madvise((base + off) as *mut c_void, size - off, MADV_NOHUGEPAGE) };
                eprintln!("host buffer: memory pressure stayed high, 4 KiB pages for the last {:.1} GB", (size - off) as f64 / 1e9);
                huge = false;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(500));
            waited += 0.5;
        }
    }
    if size > 1 << 30 && waited > 0.0 {
        eprintln!("host buffer: {:.1} GB faulted in, {waited:.1} s waiting on memory pressure", size as f64 / 1e9);
    }
}

/// Host buffers from this size on are left out of core dumps (Linux): the expert arena (about 92 GB of weights on a 128 GB
/// machine), the experts on their way to a GPU, the prompt's activations on their way between GPUs, the host cache's slabs.
/// None of it helps to debug a crash, and a dump with it is cut off before the main thread's stack. The small ones (up to
/// 8 MiB, the CPU/GPU handshake among them) stay in.
const NO_DUMP_BYTES: usize = 16 << 20;

/// Leave `len` bytes at `p` (whole pages) out of core dumps, or take them in again. Advice only: a failure is harmless.
unsafe fn leave_out_of_dumps(p: *mut u8, len: usize, out: bool) {
    const MADV_DONTDUMP: i32 = 16;
    const MADV_DODUMP: i32 = 17;
    if cfg!(target_os = "linux") {
        unsafe { madvise(p as *mut c_void, len, if out { MADV_DONTDUMP } else { MADV_DODUMP }) };
    }
}

const LINUX_PAGE_SIZE: usize = 4096;

/// Parse `DSX_ARENA_HUGEPAGE` (default enabled; `"0"`, `"false"`, `"off"` disable).
pub fn arena_hugepage_enabled(raw: Option<&str>) -> bool {
    crate::seats::parse_opt_out_env(raw)
}

/// Best-effort `madvise(MADV_HUGEPAGE)` on a page-aligned Linux buffer (called before `cuMemHostRegister`).
#[cfg(target_os = "linux")]
unsafe fn advise_hugepage_checked(p: *mut u8, len: usize, page_size: usize) -> std::io::Result<()> {
    const MADV_HUGEPAGE: i32 = 14;
    if p.is_null() || len == 0 || page_size == 0 || !(p as usize).is_multiple_of(page_size) || !len.is_multiple_of(page_size) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("unaligned or empty buffer for MADV_HUGEPAGE (ptr={p:p}, len={len}, page_size={page_size})"),
        ));
    }
    let rc = unsafe { madvise(p as *mut c_void, len, MADV_HUGEPAGE) };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(not(target_os = "linux"))]
unsafe fn advise_hugepage_checked(_p: *mut u8, _len: usize, _page_size: usize) -> std::io::Result<()> {
    Ok(())
}

unsafe fn libc_madvise(p: *mut u8, len: usize) -> std::io::Result<()> {
    unsafe { advise_hugepage_checked(p, len, LINUX_PAGE_SIZE) }
}

#[cfg(all(test, target_os = "linux"))]
mod dump_tests {
    use super::*;

    #[test]
    fn lack_of_memory_is_told_apart_from_other_errors() {
        use anyhow::Context;
        let e = |r| check(r, "cuMemCreate").context("a seat").context("a conversation").unwrap_err();
        let full = e(cu::CUresult::CUDA_ERROR_OUT_OF_MEMORY);
        assert!(no_memory(&full) && format!("{full:#}").starts_with("a conversation: a seat: cuMemCreate: "), "{full:#}");
        assert!(!no_memory(&e(cu::CUresult::CUDA_ERROR_INVALID_VALUE)) && !no_memory(&anyhow::anyhow!("out of memory")));
        // a seat that could not grow, whatever the reason given
        let seat = for_no_memory(anyhow::anyhow!("rows past the mapped cache").context("a seat")).context("a conversation");
        assert!(no_memory(&seat) && format!("{seat:#}") == "a conversation: a seat: rows past the mapped cache", "{seat:#}");
    }

    /// The kernel's own word on a VmFlag of the mapping ("dd" = not in core dump, "hg" = MADV_HUGEPAGE). No GPU is used.
    fn has_vm_flag(p: *mut u8, flag: &str) -> bool {
        let at = p as usize;
        let mut inside = false;
        for l in std::fs::read_to_string("/proc/self/smaps").unwrap().lines() {
            if let Some((a, b)) = l.split_once(' ').and_then(|(r, _)| r.split_once('-')).and_then(|(a, b)| Some((usize::from_str_radix(a, 16).ok()?, usize::from_str_radix(b, 16).ok()?))) {
                inside = (a..b).contains(&at);
            } else if inside && let Some(f) = l.strip_prefix("VmFlags:") {
                return f.split_whitespace().any(|f| f == flag);
            }
        }
        panic!("address not mapped");
    }

    fn left_out(p: *mut u8) -> bool {
        has_vm_flag(p, "dd")
    }

    #[test]
    fn owned_event_null_drop_is_safe_without_cuda() {
        let e = OwnedEvent::from_raw(std::ptr::null_mut(), std::ptr::null_mut());
        assert!(e.raw().0.is_null());
        drop(e);
    }

    #[test]
    fn arena_hugepage_env_parsing() {
        assert!(arena_hugepage_enabled(None));
        assert!(arena_hugepage_enabled(Some("")));
        assert!(arena_hugepage_enabled(Some("1")));
        assert!(arena_hugepage_enabled(Some("true")));
        assert!(arena_hugepage_enabled(Some("on")));
        for off in ["0", "false", "FALSE", " off ", "Off"] {
            assert!(!arena_hugepage_enabled(Some(off)), "{off}");
        }
    }

    #[test]
    fn advise_hugepage_helper_validates_and_sets_vm_flag() {
        let layout = std::alloc::Layout::from_size_align(2 << 20, 2 << 20).unwrap();
        unsafe {
            assert!(advise_hugepage_checked(std::ptr::null_mut(), 2 << 20, LINUX_PAGE_SIZE).is_err());
            let p = std::alloc::alloc(layout);
            assert!(!p.is_null());
            assert!(advise_hugepage_checked(p, 0, LINUX_PAGE_SIZE).is_err());
            assert!(advise_hugepage_checked(p.add(1), 4096, LINUX_PAGE_SIZE).is_err());
            assert!(advise_hugepage_checked(p, 4095, LINUX_PAGE_SIZE).is_err());
            advise_hugepage_checked(p, 2 << 20, LINUX_PAGE_SIZE).unwrap();
            assert!(has_vm_flag(p, "hg"), "expected 'hg' VmFlag after MADV_HUGEPAGE");
            std::alloc::dealloc(p, layout);
        }
    }

    #[test]
    fn large_host_memory_is_left_out_of_core_dumps_until_it_is_freed() {
        let layout = std::alloc::Layout::from_size_align(NO_DUMP_BYTES, 2 << 20).unwrap();
        unsafe {
            let p = std::alloc::alloc(layout);
            assert!(!p.is_null() && !left_out(p));
            // in the order of `HostBuf::new_capped`
            libc_madvise(p, NO_DUMP_BYTES).unwrap();
            leave_out_of_dumps(p, NO_DUMP_BYTES, true);
            assert!(left_out(p) && left_out(p.add(NO_DUMP_BYTES - 1)));
            fault_in_paced(p, NO_DUMP_BYTES, 2 << 20, true);
            assert!(left_out(p));
            leave_out_of_dumps(p, NO_DUMP_BYTES, false);
            assert!(!left_out(p));
            std::alloc::dealloc(p, layout);
        }
    }
}
