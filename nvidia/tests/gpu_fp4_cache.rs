#![cfg(feature = "cuda")]
//! Synthetic GPU gate. Run only on an isolated device with --ignored --nocapture.
use anyhow::Result;
use dsx::gpu::{Arg::{self, F, I, P}, Buf, Gpu};

fn time(g: &Gpu, run: impl Fn() -> Result<()>) -> Result<f32> {
    let (a, b) = (g.owned_timed_event()?, g.owned_timed_event()?);
    run()?;
    g.record(a.raw(), false)?;
    for _ in 0..20 { run()?; }
    g.record(b.raw(), false)?;
    g.event_sync(b.raw())?;
    Ok(g.elapsed_ms(a.raw(), b.raw())? / 20.)
}

fn compare(label: &str, a: &[u32], b: &[u32]) {
    assert_eq!(a.len(), b.len());
    if let Some(i) = a.iter().zip(b).position(|(x, y)| x != y) {
        panic!("{label} mismatch at {i}, {:08x} vs {:08x}", a[i], b[i]);
    }
}

fn samples(n: usize) -> Vec<f32> {
    let mut x = 0x12345678u32;
    (0..n).map(|_| {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        (x as i32) as f32 / 1e9
    }).collect()
}

fn cache(g: &Gpu, width: usize, rows: usize) -> Result<[Buf; 2]> {
    // One extra codec-only row keeps nonfinite inputs out of score timings.
    let n = (rows + 1) * width;
    let group = if width == 512 { 16 } else { 32 };
    let mut x = samples(n);
    // Exact ties at scale one, signed zero, minimum scales and saturation.
    x[..group].fill(0.);
    x[..16].copy_from_slice(&[6., -0., 0.25, -0.25, 0.75, -0.75, 1.25, -1.25,
        1.75, -1.75, 2.5, -2.5, 3.5, -3.5, 5., -5.]);
    x[group..2 * group].fill(-0.);
    x[2 * group..3 * group].fill(0.007);
    x[3 * group..4 * group].fill(4000.);
    if width == 512 {
        // E4M3 subnormal scale code c represents c/512, with amax = 6*scale.
        for code in 2..=7 {
            let start = (code + 2) * group;
            x[start..start + group].fill(6. * code as f32 / 512.);
        }
    }
    let tail = &mut x[rows * width..];
    tail[0] = f32::NAN;
    tail[group] = f32::INFINITY;
    tail[2 * group] = f32::NEG_INFINITY;
    tail[3 * group..4 * group].fill(f32::NAN);
    let src = g.upload(&x)?;
    let plain = g.alloc(n * 2)?;
    let bytes = n / 2 + n / group;
    let packed = g.alloc(bytes)?;
    let decoded = g.alloc(n * 2)?;
    let grid = ((n as u32).div_ceil(256), 1, 1);
    g.launch(g.kernel("pack_fp4_cache")?, grid, 256, 0,
        &[P(src.ptr), P(packed.ptr), I(n as i32), I(width as i32), I(group as i32)])?;
    g.launch(g.kernel("fake_fp4")?, grid, 256, 0,
        &[P(src.ptr), I(n as i32), I(group as i32), I((group == 16) as i32)])?;
    g.launch(g.kernel("store_bf16")?, grid, 256, 0, &[P(src.ptr), P(plain.ptr), I(n as i32)])?;
    let unpack = g.kernel("unpack_fp4_cache")?;
    let read = || g.launch(unpack, ((n as u32).div_ceil(1024), 1, 1), 256, 0,
        &[P(packed.ptr), P(decoded.ptr), I(n as i32), I(width as i32)]);
    read()?;
    compare("BF16", &g.download(plain.ptr, n / 2)?, &g.download(decoded.ptr, n / 2)?);
    assert_eq!(g.download::<u8>(packed.ptr, 8)?, [0x87, 0x80, 0xa2, 0xa2, 0xc4, 0xc4, 0xe6, 0xe6]);
    if width == 512 {
        assert_eq!(g.download::<u8>(packed.ptr + 256 + 4, 6)?, [2, 3, 4, 5, 6, 7]);
    }
    let copy_ms = time(g, || g.dtod(decoded.ptr, plain.ptr, n * 2))?;
    let read_ms = time(g, read)?;
    eprintln!("{} x {width} BF16 D2D {copy_ms:.4} ms, unpack {read_ms:.4} ms, {:.3}x, {:.2} GB/s read+write",
        rows + 1, copy_ms / read_ms, (bytes + n * 2) as f32 / read_ms / 1e6);
    Ok([plain, packed])
}

// Exercise the actual production readers. Identical inputs except cache bytes.
// Poison output differently in each run to detect missing writes.
fn pair(g: &Gpu, name: &str, grid: (u32, u32, u32), block: u32, smem: usize,
        words: usize, args: impl Fn(usize, u64) -> Vec<Arg>) -> Result<()> {
    let out = g.alloc(words * 4)?;
    let mut reference = vec![];
    let mut ms = [0.; 2];
    for (i, suffix) in ["", "_fp4"].iter().enumerate() {
        let kernel = g.kernel(&format!("{name}{suffix}"))?;
        if smem > 0 { g.set_smem(kernel, smem)?; }
        let params = args(i, out.ptr);
        g.htod_sync(out.ptr, &vec![0xdead0000u32 + i as u32; words])?;
        ms[i] = time(g, || g.launch(kernel, grid, block, smem as u32, &params))?;
        let bits = g.download::<u32>(out.ptr, words)?;
        if i == 0 { reference = bits; } else { compare(name, &reference, &bits); }
    }
    eprintln!("{name} BF16 {:.4} ms, FP4 {:.4} ms, {:.3}x", ms[0], ms[1], ms[0] / ms[1]);
    Ok(())
}

#[test]
#[ignore = "serialized CUDA gate"]
fn indexer() -> Result<()> {
    let g = Gpu::new(0)?;
    let n = 131_070usize;
    let cache = cache(&g, 128, n)?;
    let q = g.upload(&samples(32 * 128))?;
    g.launch(g.kernel("fake_fp4")?, (16, 1, 1), 256, 0, &[P(q.ptr), I(4096), I(32), I(0)])?;
    let w = g.upload(&samples(32))?;
    let vis = g.upload(&[n as i32 - 2])?;
    let blocks = n.div_ceil(8) as u32;
    let ids = g.upload(&(0..blocks).rev().collect::<Vec<_>>())?;
    for name in ["indexer_score", "indexer_score_vec", "indexer_compact", "indexer_compact_vec",
                 "indexer_score_bf16", "indexer_score_bf16_parallel"] {
        let mma = name.contains("bf16");
        let compact = name.contains("compact");
        let count = if name.ends_with("parallel") { (n & !15).div_ceil(64) as u32 + 1 }
                    else if mma { n.div_ceil(64) as u32 } else { blocks };
        let words = if compact { blocks as usize * 16 } else if mma { n + blocks as usize * 2 } else { n };
        pair(&g, name, (count, 1, 1), if mma { 128 } else { 256 }, 0, words, |i, dst| {
            let mut args = vec![P(q.ptr), P(cache[i].ptr), P(w.ptr), P(dst), P(vis.ptr), I(n as i32)];
            if compact { args.push(P(ids.ptr)); }
            else if mma { args.push(P(dst + n as u64 * 4)); }
            else { args.extend([I(32), I(128)]); }
            args
        })?;
    }
    Ok(())
}

#[test]
#[ignore = "serialized CUDA gate"]
fn attention() -> Result<()> {
    let g = Gpu::new(0)?;
    let cache = cache(&g, 512, 65_536)?;
    let q = g.upload(&samples(4 * 32 * 512))?;
    let sinks = g.upload(&samples(32))?;
    let win = g.upload(&(0..4 * 128).map(|i| i % 128).collect::<Vec<i32>>())?;
    let ids = g.upload(&(0..4 * 509).map(|i| if i % 13 == 0 { -1 } else { (i * 117) % 65536 }).collect::<Vec<i32>>())?;
    for name in ["sparse_attn", "sparse_attn_tile", "sparse_attn_tc", "sparse_attn_tc_fast"] {
        let tile = name.ends_with("tile");
        let tc = name.contains("_tc");
        let grid = if tc { (4, 1, 1) } else if tile { (4, 2, 20) } else { (4, 4, 1) };
        let words = 4 * 32 * if tile { 20 * 514 } else { 512 };
        pair(&g, name, grid, 256, if tc { dsx::attn::smem_bytes(637) } else { 0 }, words, |i, dst| {
            let mut args = vec![P(q.ptr), P(cache[0].ptr), P(win.ptr), I(128), P(cache[i].ptr), P(ids.ptr), I(509)];
            if !tile { args.push(P(sinks.ptr)); }
            args.extend([P(dst), I(32), I(512), F(1. / 512f32.sqrt())]);
            args
        })?;
    }
    Ok(())
}
