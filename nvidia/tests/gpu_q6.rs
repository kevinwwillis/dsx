#![cfg(feature = "cuda")]
//! 6-bit dense planes: GPU GEMV vs the CPU decoder, and speed next to the repacked Q8 GEMV.
use dsx::gpu::*;
use std::time::Instant;

#[test]
fn q6_gemv() {
    let g = Gpu::new(0).unwrap();
    for (rows, k) in [(256usize, 1280usize), (32768, 1280), (5120, 8192)] {
        let x: Vec<f32> = (0..rows * k).map(|i| ((i * 2654435761usize) % 2001) as f32 / 1000.0 - 1.0).collect();
        let (mut lo, mut hi, mut sc, mut d) = (vec![0u8; rows * k / 2], vec![0u8; rows * k / 4], vec![0i8; rows * k / 16], vec![0u16; rows * k / 256]);
        for r in 0..rows {
            dsx::q6::quantize_row(&x[r * k..(r + 1) * k], &mut lo[r * k / 2..(r + 1) * k / 2], &mut hi[r * k / 4..(r + 1) * k / 4], &mut sc[r * k / 16..(r + 1) * k / 16], &mut d[r * k / 256..(r + 1) * k / 256]);
        }
        let v: Vec<f32> = (0..k).map(|i| (i % 13) as f32 * 0.1 - 0.6).collect();
        let (dl, dh, ds, dd, dv, dy) = (g.upload(&lo).unwrap(), g.upload(&hi).unwrap(), g.upload(&sc).unwrap(), g.upload(&d).unwrap(), g.upload(&v).unwrap(), g.alloc(rows * 4).unwrap());
        for (name, rpb) in [("gemv_q6p", 4u32), ("gemv_q6g4", 16), ("gemv_q6g8", 32)] {
        let kk = g.kernel(name).unwrap();
        let args = [Arg::P(dl.ptr), Arg::P(dv.ptr), Arg::P(dy.ptr), Arg::I(rows as i32), Arg::I(k as i32), Arg::I(1), Arg::I(k as i32), Arg::I(rows as i32), Arg::P(dh.ptr), Arg::P(ds.ptr), Arg::P(dd.ptr), Arg::I(rows as i32), Arg::I(0)];
        g.launch(kk, ((rows as u32).div_ceil(rpb), 1, 1), 128, 0, &args).unwrap();
        let got: Vec<f32> = g.download(dy.ptr, rows).unwrap();
        for r in (0..rows).step_by((rows / 8).max(1)) {
            let want: f64 = (0..k).map(|c| dsx::q6::dequant(&lo, &hi, &sc, &d, r * k + c) as f64 * v[c] as f64).sum();
            assert!((got[r] as f64 - want).abs() < 1e-3 * want.abs().max(1.0), "row {r}: {} vs {want}", got[r]);
        }
        let t = Instant::now();
        for _ in 0..50 { g.launch(kk, ((rows as u32).div_ceil(rpb), 1, 1), 128, 0, &args).unwrap(); }
        g.sync().unwrap();
        let us = t.elapsed().as_secs_f64() / 50.0 * 1e6;
        eprintln!("{name} {rows}x{k}: {us:.1} us, {:.0} GB/s ({:.0} G weights/s)", rows as f64 * k as f64 * 0.8203 / us / 1e3, (rows * k) as f64 / us / 1e3);
        }
    }
}

#[test]
fn q5k_gemv_and_dequant() {
    // random llama.cpp Q5_K rows repacked to 5-bit planes: GEMV (T = 3) and the f16 dequant vs the CPU decoder
    let g = Gpu::new(0).unwrap();
    for (rows, k) in [(2304usize, 4096usize), (4096, 2304)] {
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut raw: Vec<u8> = (0..rows * k / 256 * 176)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed as u8
            })
            .collect();
        for b in 0..rows * k / 256 {
            raw[b * 176..b * 176 + 2].copy_from_slice(&half::f16::from_f32(0.001).to_le_bytes());
            raw[b * 176 + 2..b * 176 + 4].copy_from_slice(&half::f16::from_f32(0.0004).to_le_bytes());
        }
        let (mut lo, mut hb, mut sm, mut dd) = (vec![0u8; rows * k / 2], vec![0u8; rows * k / 8], vec![0u8; rows * k / 16], vec![0u16; rows * k / 128]);
        let rb = k / 256 * 176;
        for r in 0..rows {
            dsx::q6::from_q5k_row(&raw[r * rb..(r + 1) * rb], &mut lo[r * k / 2..(r + 1) * k / 2], &mut hb[r * k / 8..(r + 1) * k / 8], &mut sm[r * k / 16..(r + 1) * k / 16], &mut dd[r * k / 128..(r + 1) * k / 128]);
        }
        let t = 3;
        let v: Vec<f32> = (0..t * k).map(|i| (i % 13) as f32 * 0.1 - 0.6 + (i / k) as f32 * 0.05).collect();
        let (dl, dh, ds, ddd, dv, dy, dw) = (g.upload(&lo).unwrap(), g.upload(&hb).unwrap(), g.upload(&sm).unwrap(), g.upload(&dd).unwrap(), g.upload(&v).unwrap(), g.alloc(t * rows * 4).unwrap(), g.alloc(rows * k * 2).unwrap());
        for (name, rpb) in [("gemv_q5p", 4u32), ("gemv_q5p4", 16)] {
        let kk = g.kernel(name).unwrap();
        let args = [Arg::P(dl.ptr), Arg::P(dv.ptr), Arg::P(dy.ptr), Arg::I(rows as i32), Arg::I(k as i32), Arg::I(t as i32), Arg::I(k as i32), Arg::I(rows as i32), Arg::P(dh.ptr), Arg::P(ds.ptr), Arg::P(ddd.ptr)];
        g.launch(kk, ((rows as u32).div_ceil(rpb), 1, 1), 128, 0, &args).unwrap();
        let got: Vec<f32> = g.download(dy.ptr, t * rows).unwrap();
        for tt in 0..t {
            for r in (0..rows).step_by(rows / 8) {
                let want: f64 = (0..k).map(|c| dsx::q6::dequant5(&lo, &hb, &sm, &dd, r * k + c) as f64 * v[tt * k + c] as f64).sum();
                let gr = got[tt * rows + r] as f64;
                assert!((gr - want).abs() < 1e-3 * want.abs().max(1.0), "{name} t {tt} row {r}: {gr} vs {want}");
            }
        }
        let args1 = [Arg::P(dl.ptr), Arg::P(dv.ptr), Arg::P(dy.ptr), Arg::I(rows as i32), Arg::I(k as i32), Arg::I(1), Arg::I(k as i32), Arg::I(rows as i32), Arg::P(dh.ptr), Arg::P(ds.ptr), Arg::P(ddd.ptr)];
        let tm = Instant::now();
        for _ in 0..50 { g.launch(kk, ((rows as u32).div_ceil(rpb), 1, 1), 128, 0, &args1).unwrap(); }
        g.sync().unwrap();
        let us = tm.elapsed().as_secs_f64() / 50.0 * 1e6;
        eprintln!("{name} {rows}x{k}: {us:.1} us, {:.0} GB/s", rows as f64 * k as f64 * 0.703 / us / 1e3);
        }
        g.launch(g.kernel("dequant_q5p_f16").unwrap(), ((k as u32).div_ceil(256), rows as u32, 1), 256, 0, &[Arg::P(dl.ptr), Arg::P(dh.ptr), Arg::P(ds.ptr), Arg::P(ddd.ptr), Arg::P(dw.ptr), Arg::I(rows as i32), Arg::I(k as i32)]).unwrap();
        let w16: Vec<half::f16> = g.download(dw.ptr, rows * k).unwrap();
        for i in (0..rows * k).step_by(997) {
            assert_eq!(w16[i], half::f16::from_f32(dsx::q6::dequant5(&lo, &hb, &sm, &dd, i)), "weight {i}");
        }
    }
}

/// The as-is UD file's Q6_K dense shapes on this GPU: gemv_q6p (1 row per warp; o_a as 8 group launches) vs the grouped
/// 4 / 8-row gemv_q6g, next to the repacked Q8 GEMV on the same shape (the speed the Q8 dense builds get).
/// cargo test --release --features cuda --test gpu_q6 q6_model_shapes -- --ignored --nocapture
#[test]
#[ignore]
fn q6_model_shapes() {
    let g = Gpu::new(0).unwrap();
    eprintln!("{}: us per call (GB/s of weight bytes), T=1", g.name);
    // (name, groups, rows per group, k)
    for (what, ng, rpg, k) in [("kv", 1usize, 512usize, 5120usize), ("q_a", 1, 1280, 5120), ("q_b", 1, 32768, 1280), ("o_a", 8, 1024, 4096), ("o_b", 1, 5120, 8192), ("head", 1, 129280, 5120)] {
        let rows = ng * rpg;
        let mut seed = 0x2545f4914f6cdd1du64;
        let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        let lo: Vec<u8> = (0..rows * k / 2).map(|_| rnd() as u8).collect();
        let hi: Vec<u8> = (0..rows * k / 4).map(|_| rnd() as u8).collect();
        let sc: Vec<i8> = (0..rows * k / 16).map(|_| (rnd() % 64) as i8 - 32).collect();
        let d: Vec<u16> = (0..rows * k / 256).map(|_| half::f16::from_f32(0.001).to_bits()).collect();
        let v: Vec<f32> = (0..ng * k).map(|i| (i % 13) as f32 * 0.1 - 0.6).collect();
        let (dl, dh, ds, dd, dv, dy) = (g.upload(&lo).unwrap(), g.upload(&hi).unwrap(), g.upload(&sc).unwrap(), g.upload(&d).unwrap(), g.upload(&v).unwrap(), g.alloc(rows * 4).unwrap());
        // correctness of the grouped kernels on a few rows
        let want = |r: usize| -> f64 { let gi = r / rpg; (0..k).map(|c| dsx::q6::dequant(&lo, &hi, &sc, &d, r * k + c) as f64 * v[gi * k + c] as f64).sum() };
        let bytes = rows as f64 * k as f64 * 0.8203;
        let mut line = format!("{what:5} {ng}x{rpg}x{k}:");
        let time = |f: &dyn Fn()| { f(); g.sync().unwrap(); let t = Instant::now(); for _ in 0..30 { f(); } g.sync().unwrap(); t.elapsed().as_secs_f64() / 30.0 * 1e6 };
        let k1 = g.kernel("gemv_q6p").unwrap();
        let us = time(&|| for gi in 0..ng {
            g.launch(k1, ((rpg as u32).div_ceil(4), 1, 1), 128, 0, &[Arg::P(dl.ptr + (gi * rpg * k / 2) as u64), Arg::P(dv.ptr + (gi * k * 4) as u64), Arg::P(dy.ptr + (gi * rpg * 4) as u64), Arg::I(rpg as i32), Arg::I(k as i32), Arg::I(1), Arg::I(k as i32), Arg::I(rpg as i32), Arg::P(dh.ptr + (gi * rpg * k / 4) as u64), Arg::P(ds.ptr + (gi * rpg * k / 16) as u64), Arg::P(dd.ptr + (gi * rpg * k / 256 * 2) as u64)]).unwrap();
        });
        line += &format!("  q6p {us:6.1} ({:4.0})", bytes / us / 1e3);
        for (name, prw) in [("gemv_q6g4", 4u32), ("gemv_q6g8", 8), ("gemv_q6s8", 16)] {
            let kk = g.kernel(name).unwrap();
            let args = [Arg::P(dl.ptr), Arg::P(dv.ptr), Arg::P(dy.ptr), Arg::I(rows as i32), Arg::I(k as i32), Arg::I(1), Arg::I(k as i32), Arg::I(rows as i32), Arg::P(dh.ptr), Arg::P(ds.ptr), Arg::P(dd.ptr), Arg::I(rpg as i32), Arg::I(k as i32)];
            g.launch(kk, ((rows as u32).div_ceil(4 * prw), 1, 1), 128, 0, &args).unwrap();
            let got: Vec<f32> = g.download(dy.ptr, rows).unwrap();
            for r in [0, rpg - 1, rows / 2 + 3, rows - 1] {
                let w = want(r);
                assert!((got[r] as f64 - w).abs() < 1e-3 * w.abs().max(1.0), "{name} {what} row {r}: {} vs {w}", got[r]);
            }
            let us = time(&|| g.launch(kk, ((rows as u32).div_ceil(4 * prw), 1, 1), 128, 0, &args).unwrap());
            line += &format!("  {} {us:6.1} ({:4.0})", &name[5..], bytes / us / 1e3);
        }
        // Q8 (repacked: int8 [rows][k], f16 scale per 32) on the same shape, ungrouped
        let q8: Vec<i8> = (0..rows * k).map(|_| rnd() as i8).collect();
        let s8: Vec<u16> = (0..rows * k / 32).map(|_| half::f16::from_f32(0.001).to_bits()).collect();
        let (dq, dsc) = (g.upload(&q8).unwrap(), g.upload(&s8).unwrap());
        let kq = g.kernel("gemv_q8r").unwrap();
        let vv: Vec<f32> = (0..k).map(|i| (i % 7) as f32 * 0.1).collect();
        let dvv = g.upload(&vv).unwrap();
        let us = time(&|| g.launch(kq, ((rows as u32).div_ceil(4), 1, 1), 128, 0, &[Arg::P(dq.ptr), Arg::P(dvv.ptr), Arg::P(dy.ptr), Arg::I(rows as i32), Arg::I(k as i32), Arg::I(1), Arg::I(k as i32), Arg::I(rows as i32), Arg::P(dsc.ptr)]).unwrap());
        line += &format!("  | q8r {us:6.1} ({:4.0} GB/s of its {:.0} MB)", rows as f64 * k as f64 * 1.0625 / us / 1e3, rows as f64 * k as f64 * 1.0625 / 1e6);
        eprintln!("{line}");
    }
}

// (label, rows, k, rows per input group)
const MAYA: [(&str, usize, usize, usize); 8] = [
    ("kv", 512, 5120, 512),
    ("q_a", 1280, 5120, 1280),
    ("q_b", 32768, 1280, 32768),
    ("o_a", 8192, 4096, 1024),
    ("o_b", 5120, 8192, 5120),
    ("gate/up", 2304, 5120, 2304),
    ("sh_down", 5120, 2304, 5120),
    ("lm_head", 129280, 5120, 129280),
];

type Variant = (&'static str, u32); // kernel, rows per 128-thread block
const W32: Variant = ("gemv_q6_w32", 4);
const W8: Variant = ("gemv_q6_w8", 16);
const W16: Variant = ("gemv_q6_w16", 8);
const PAIR32: Variant = ("gemv_q6_w32x2", 8);
const PAIR16: Variant = ("gemv_q6_w16x2", 16);
const PAIR8: Variant = ("gemv_q6_w8x2", 32);
const EXACT32: Variant = ("gemv_q6_w32_exact", 4);
const EXACT8: Variant = ("gemv_q6_w8_exact", 16);
const EXACT32X2: Variant = ("gemv_q6_w32x2_exact", 8);
const EXACT16X2: Variant = ("gemv_q6_w16x2_exact", 16);
const EXACT8X2: Variant = ("gemv_q6_w8x2_exact", 32);

#[derive(Copy, Clone, Eq, PartialEq)]
enum Epilogue {
    None,
    Bf16,
    Post,
    Swiglu,
}

struct Planes(Buf, Buf, Buf, Buf);

fn planes(g: &Gpu, n: usize, seed: &mut u64) -> Planes {
    let mut rnd = || {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    };
    // Upload one plane at a time to bound host memory for the vocabulary.
    let lo = g.upload(&(0..n / 2).map(|_| rnd() as u8).collect::<Vec<_>>()).unwrap();
    let hi = g.upload(&(0..n / 4).map(|_| rnd() as u8).collect::<Vec<_>>()).unwrap();
    let sc = g.upload(&(0..n / 16).map(|_| (rnd() % 63) as i8 - 31).collect::<Vec<_>>()).unwrap();
    let d = g.upload(&(0..n / 256).map(|_| half::f16::from_f32((1 + rnd() % 5) as f32 * 0.0001).to_bits()).collect::<Vec<_>>()).unwrap();
    Planes(lo, hi, sc, d)
}

fn check(label: &str, kernel: &str, expected: &[f32], actual: &[f32], bits: bool) {
    assert_eq!(expected.len(), actual.len());
    for (i, (&a, &b)) in expected.iter().zip(actual).enumerate() {
        let ok = if bits { a.to_bits() == b.to_bits() } else { (a - b).abs() < 1e-4 };
        assert!(a.is_finite() && b.is_finite() && ok, "{label} {kernel} [{i}] {a} vs {b}");
    }
}

// Build the launch lists before recording events. Include equivalent epilogues
// on both sides, and count both matrices (210 B per 256 weights) for gate/up.
fn fast_t1(bench: bool) {
    use Arg::{F, I, P};
    let g = Gpu::new(0).unwrap();
    let mut seed = 0x517cc1b727220a95;
    let (start, end) = (g.timed_event().unwrap(), g.timed_event().unwrap());
    if bench {
        eprintln!("{} | effective weight GB/s, 5 warmups + 50 timed calls", g.name);
        eprintln!("v2.1 and v2.1-ex include fusions (w32x2/w8x2 + w32x2_bf + w32x2_post + gu_swiglu_exact). Width sweeps use separate epilogues.");
        eprintln!("shape      rows x k      legacy ms GB/s    v2.1 ms GB/s    w8     w16    w32   w8x2  w16x2  w32x2 v2.1-ex (GB/s)");
    }
    for (label, rows, k, rpg) in MAYA.into_iter().chain([("tail", 131, 512, 131)].into_iter().filter(|_| !bench)) {
        let gu = label == "gate/up";
        let need_b = gu || label == "tail";
        let a = planes(&g, rows * k, &mut seed);
        let b = need_b.then(|| planes(&g, rows * k, &mut seed));
        let x = g.upload(&(0..rows / rpg * k).map(|i| ((i * 37) % 201) as f32 * 0.01 - 1.0).collect::<Vec<_>>()).unwrap();
        let pad = 4usize;
        let y = g.alloc((rows + pad) * 4).unwrap();
        let u = g.alloc((rows + pad) * 4).unwrap();
        let h = g.alloc((rows + pad) * 4).unwrap();
        let initial: Vec<f32> = (0..4 * rows).map(|i| (i % 71) as f32 / 71.0).collect();
        let mix = g.upload(&(0..24).map(|i| (i as f32 - 10.0) / 64.0).collect::<Vec<_>>()).unwrap();
        let (n, m) = (rows as i32, k as i32);
        let legacy = if rows >= 4096 && k <= 4096 { ("gemv_q6s8", 64) } else { ("gemv_q6g4", 16) };
        let selected = if rows >= 4096 && k == 2304 { PAIR8 } else { PAIR32 };
        let exact = if rows >= 4096 && k == 2304 { EXACT8X2 } else { EXACT32X2 };
        let args = |w: &Planes, out| vec![
            P(w.0.ptr), P(x.ptr), P(out), I(n), I(m), I(1), I(m), I(n),
            P(w.1.ptr), P(w.2.ptr), P(w.3.ptr), I(rpg as i32), I(if rpg == rows { 0 } else { m }),
        ];
        let sentinel = f32::from_bits(0x4974_2400);
        let mut poison = vec![f32::NAN; rows + pad];
        poison[rows..].fill(sentinel);
        let run = |(name, rpb): Variant, epilogue: Epilogue, fused: bool| {
            let state = g.upload(&initial).unwrap();
            let mut calls = Vec::new();
            let mut add = |kernel: &str, per_block, threads, params| {
                calls.push((g.kernel(kernel).unwrap(), (rows as u32).div_ceil(per_block), threads, params));
            };
            let mut out = y.ptr;
            match (epilogue, fused) {
                (Epilogue::Swiglu, true) => {
                    let b = b.as_ref().unwrap();
                    let kn = if name == W32.0 { "gemv_q6_gu_swiglu_1" } else { "gemv_q6_gu_swiglu_exact" };
                    add(kn, 4, 128, vec![
                        P(a.0.ptr), P(a.1.ptr), P(a.2.ptr), P(a.3.ptr), P(b.0.ptr), P(b.1.ptr), P(b.2.ptr), P(b.3.ptr),
                        P(x.ptr), P(h.ptr), I(n), I(m), F(7.0),
                    ]);
                    out = h.ptr;
                }
                (Epilogue::Bf16, true) => {
                    let (kn, f_rpb) = match name {
                        n if n == W32.0 => ("gemv_q6_w32_bf", 4),
                        n if n == EXACT32.0 => ("gemv_q6_w32_bf_exact", 4),
                        n if n == PAIR32.0 => ("gemv_q6_w32x2_bf", 8),
                        n if n == EXACT32X2.0 => ("gemv_q6_w32x2_bf_exact", 8),
                        n if n == PAIR16.0 => ("gemv_q6_w16x2_bf", 16),
                        n if n == EXACT16X2.0 => ("gemv_q6_w16x2_bf_exact", 16),
                        _ => panic!("unexpected bf16 fused variant: {name}"),
                    };
                    add(kn, f_rpb, 128, args(&a, y.ptr));
                }
                (Epilogue::Post, true) => {
                    let (kn, f_rpb) = match name {
                        n if n == W32.0 => ("gemv_q6_w32_post", 4),
                        n if n == EXACT32.0 => ("gemv_q6_w32_post_exact", 4),
                        n if n == PAIR32.0 => ("gemv_q6_w32x2_post", 8),
                        n if n == EXACT32X2.0 => ("gemv_q6_w32x2_post_exact", 8),
                        _ => panic!("unexpected post fused variant: {name}"),
                    };
                    let mut params = args(&a, y.ptr);
                    params.extend([P(state.ptr), P(mix.ptr)]);
                    add(kn, f_rpb, 128, params);
                }
                _ => {
                    add(name, rpb, 128, args(&a, y.ptr));
                    if epilogue == Epilogue::Swiglu || (gu && epilogue == Epilogue::None) {
                        let b = b.as_ref().unwrap();
                        add(name, rpb, 128, args(b, u.ptr));
                        if epilogue == Epilogue::Swiglu {
                            add("swiglu", 256, 256, vec![P(y.ptr), P(u.ptr), I(n), P(0), P(h.ptr), I(n), F(7.0)]);
                            out = h.ptr;
                        }
                    }
                    if epilogue == Epilogue::Bf16 {
                        add("round_bf16", 256, 256, vec![P(y.ptr), I(n)]);
                    }
                    if epilogue == Epilogue::Post {
                        add("hc_post_mb", 256, 256, vec![P(state.ptr), P(y.ptr), P(mix.ptr), I(n)]);
                    }
                }
            }
            let launch = || for (kernel, blocks, threads, params) in &calls {
                g.launch(*kernel, (*blocks, 1, 1), *threads, 0, params).unwrap();
            };
            if bench {
                for _ in 0..5 { launch(); }
                g.record(start, false).unwrap();
                for _ in 0..50 { launch(); }
                g.record(end, false).unwrap();
                g.event_sync(end).unwrap();
                let ms = g.elapsed_ms(start, end).unwrap() / 50.0;
                let bytes = rows * k / 256 * 210 * if gu { 2 } else { 1 };
                return (ms, bytes as f32 / (ms * 1e6), Vec::new());
            }
            // Missing stores or out-of-bounds tail writes must fail.
            g.htod_sync(y.ptr, &poison).unwrap();
            if need_b {
                g.htod_sync(u.ptr, &poison).unwrap();
                g.htod_sync(h.ptr, &poison).unwrap();
            }
            launch();
            let mut got: Vec<f32> = g.download(out, rows + pad).unwrap();
            assert!(
                got[rows..].iter().all(|v| v.to_bits() == sentinel.to_bits()),
                "{label} {name}: out-of-bounds write past row {rows}: {:?}",
                &got[rows..]
            );
            got.truncate(rows);
            if epilogue == Epilogue::None && gu {
                let mut ugot: Vec<f32> = g.download(u.ptr, rows + pad).unwrap();
                assert!(
                    ugot[rows..].iter().all(|v| v.to_bits() == sentinel.to_bits()),
                    "{label} {name} (u): out-of-bounds write past row {rows}: {:?}",
                    &ugot[rows..]
                );
                ugot.truncate(rows);
                got.extend(ugot);
            }
            if epilogue == Epilogue::Post {
                got.extend(g.download::<f32>(state.ptr, rows * 4).unwrap());
            }
            (0.0, 0.0, got)
        };
        if bench {
            let ep = match label {
                "o_a" => Epilogue::Bf16,
                "o_b" => Epilogue::Post,
                "gate/up" => Epilogue::Swiglu,
                _ => Epilogue::None,
            };
            let (old, bw, _) = run(legacy, ep, false);
            let (new, fast, _) = run(selected, ep, true);
            let [w8, w16, w32, p8, p16, p32] = [W8, W16, W32, PAIR8, PAIR16, PAIR32].map(|v| run(v, ep, false).1);
            let ex = run(exact, ep, true).1;
            eprintln!("{label:9} {rows:6}x{k:<5} {old:10.5} {bw:4.0} {new:10.5} {fast:4.0} {w8:6.0} {w16:6.0} {w32:6.0} {p8:6.0} {p16:6.0} {p32:6.0} {ex:7.0}");
        } else {
            let reference = run(legacy, Epilogue::None, false).2;
            for v in [W32, W16, W8, PAIR32, PAIR16, PAIR8, EXACT32, EXACT8, EXACT32X2, EXACT16X2, EXACT8X2] {
                check(label, v.0, &reference, &run(v, Epilogue::None, false).2, false);
            }
            // Rounding is discontinuous. Compare the raw dots to legacy above,
            // then require every fused epilogue to preserve every output bit
            // (including odd-row tail=131).
            if matches!(label, "o_a" | "tail") {
                for v in [W32, EXACT32, PAIR32, EXACT32X2, PAIR16, EXACT16X2] {
                    let want = run(v, Epilogue::Bf16, false).2;
                    check(label, v.0, &want, &run(v, Epilogue::Bf16, true).2, true);
                }
            }
            if matches!(label, "o_b" | "tail") {
                for v in [W32, EXACT32, PAIR32, EXACT32X2] {
                    let want = run(v, Epilogue::Post, false).2;
                    check(label, v.0, &want, &run(v, Epilogue::Post, true).2, true);
                }
            }
            if matches!(label, "gate/up" | "tail") {
                for v in [W32, EXACT32, EXACT32X2] {
                    let want = run(v, Epilogue::Swiglu, false).2;
                    check(label, v.0, &want, &run(v, Epilogue::Swiglu, true).2, true);
                }
            }
        }
    }
}

#[test]
fn q6_fast_t1_parity() {
    fast_t1(false);
}

#[test]
#[ignore]
fn q6_fast_t1_bench() {
    fast_t1(true);
}

/// W2-4B: bit-exact parity + microbench for fused `q_a + kv` (`gemv_q6_w32x2_dual` / `_exact`)
/// and `gemv_q6_w16x2` / `gemv_q6_w16x2_bf` vs `w32x2` / `w8x2`.
#[test]
fn q6_w2_4b_dual_qakv_and_w16_parity() {
    use Arg::{I, P};
    let g = Gpu::new(0).unwrap();
    let mut seed = 0x1234_5678_9abc_def0u64;
    let sentinel = f32::from_bits(0x4974_2400);
    let pad = 4usize;

    for (label, rows_a, rows_b, k) in [("q_a+kv", 1280usize, 512usize, 5120usize), ("odd_tail", 131, 67, 512)] {
        let a = planes(&g, rows_a * k, &mut seed);
        let b = planes(&g, rows_b * k, &mut seed);
        let x = g.upload(&(0..k).map(|i| ((i * 37) % 201) as f32 * 0.01 - 1.0).collect::<Vec<_>>()).unwrap();
        let ya_sep = g.alloc((rows_a + pad) * 4).unwrap();
        let yb_sep = g.alloc((rows_b + pad) * 4).unwrap();
        let ya_fus = g.alloc((rows_a + pad) * 4).unwrap();
        let yb_fus = g.alloc((rows_b + pad) * 4).unwrap();
        let mut poison_a = vec![f32::NAN; rows_a + pad];
        poison_a[rows_a..].fill(sentinel);
        let mut poison_b = vec![f32::NAN; rows_b + pad];
        poison_b[rows_b..].fill(sentinel);

        for (sep_kn, dual_kn) in [
            ("gemv_q6_w32x2", "gemv_q6_w32x2_dual"),
            ("gemv_q6_w32x2_exact", "gemv_q6_w32x2_dual_exact"),
        ] {
            g.htod_sync(ya_sep.ptr, &poison_a).unwrap();
            g.htod_sync(yb_sep.ptr, &poison_b).unwrap();
            g.htod_sync(ya_fus.ptr, &poison_a).unwrap();
            g.htod_sync(yb_fus.ptr, &poison_b).unwrap();

            let k_sep = g.kernel(sep_kn).unwrap();
            let k_dual = g.kernel(dual_kn).unwrap();
            let (na, nb, ki) = (rows_a as i32, rows_b as i32, k as i32);
            let args_a = [P(a.0.ptr), P(x.ptr), P(ya_sep.ptr), I(na), I(ki), I(1), I(ki), I(na), P(a.1.ptr), P(a.2.ptr), P(a.3.ptr), I(na), I(0)];
            let args_b = [P(b.0.ptr), P(x.ptr), P(yb_sep.ptr), I(nb), I(ki), I(1), I(ki), I(nb), P(b.1.ptr), P(b.2.ptr), P(b.3.ptr), I(nb), I(0)];
            let args_dual = [
                P(a.0.ptr), P(a.1.ptr), P(a.2.ptr), P(a.3.ptr), P(ya_fus.ptr), I(na),
                P(b.0.ptr), P(b.1.ptr), P(b.2.ptr), P(b.3.ptr), P(yb_fus.ptr), I(nb),
                P(x.ptr), I(ki),
            ];
            let ba = (rows_a as u32).div_ceil(8);
            let bb = (rows_b as u32).div_ceil(8);
            g.launch(k_sep, (ba, 1, 1), 128, 0, &args_a).unwrap();
            g.launch(k_sep, (bb, 1, 1), 128, 0, &args_b).unwrap();
            g.launch(k_dual, (ba + bb, 1, 1), 128, 0, &args_dual).unwrap();

            let mut got_a_sep: Vec<f32> = g.download(ya_sep.ptr, rows_a + pad).unwrap();
            let mut got_b_sep: Vec<f32> = g.download(yb_sep.ptr, rows_b + pad).unwrap();
            let mut got_a_fus: Vec<f32> = g.download(ya_fus.ptr, rows_a + pad).unwrap();
            let mut got_b_fus: Vec<f32> = g.download(yb_fus.ptr, rows_b + pad).unwrap();

            assert!(got_a_fus[rows_a..].iter().all(|v| v.to_bits() == sentinel.to_bits()), "{label} {dual_kn} ya sentinel clobbered");
            assert!(got_b_fus[rows_b..].iter().all(|v| v.to_bits() == sentinel.to_bits()), "{label} {dual_kn} yb sentinel clobbered");
            got_a_sep.truncate(rows_a);
            got_b_sep.truncate(rows_b);
            got_a_fus.truncate(rows_a);
            got_b_fus.truncate(rows_b);

            // 100% bit-exact parity!
            check(label, dual_kn, &got_a_sep, &got_a_fus, true);
            check(label, dual_kn, &got_b_sep, &got_b_fus, true);

            if label == "q_a+kv" && sep_kn == "gemv_q6_w32x2" {
                let (s, e) = (g.timed_event().unwrap(), g.timed_event().unwrap());
                for _ in 0..10 {
                    g.launch(k_sep, (ba, 1, 1), 128, 0, &args_a).unwrap();
                    g.launch(k_sep, (bb, 1, 1), 128, 0, &args_b).unwrap();
                }
                g.record(s, false).unwrap();
                for _ in 0..100 {
                    g.launch(k_sep, (ba, 1, 1), 128, 0, &args_a).unwrap();
                    g.launch(k_sep, (bb, 1, 1), 128, 0, &args_b).unwrap();
                }
                g.record(e, false).unwrap();
                g.event_sync(e).unwrap();
                let sep_us = g.elapsed_ms(s, e).unwrap() as f64 * 1e3 / 100.0;

                for _ in 0..10 {
                    g.launch(k_dual, (ba + bb, 1, 1), 128, 0, &args_dual).unwrap();
                }
                g.record(s, false).unwrap();
                for _ in 0..100 {
                    g.launch(k_dual, (ba + bb, 1, 1), 128, 0, &args_dual).unwrap();
                }
                g.record(e, false).unwrap();
                g.event_sync(e).unwrap();
                let fus_us = g.elapsed_ms(s, e).unwrap() as f64 * 1e3 / 100.0;
                let bytes = (rows_a + rows_b) as f64 * k as f64 / 256.0 * 210.0;
                eprintln!(
                    "W2-4B q_a+kv (1280+512)x5120: separate {sep_us:.2} us ({:.0} GB/s) vs fused dual {fus_us:.2} us ({:.0} GB/s), delta {:+.2} us/layer ({:+.2} ms/40L)",
                    bytes / (sep_us * 1e3),
                    bytes / (fus_us * 1e3),
                    fus_us - sep_us,
                    (fus_us - sep_us) * 40.0 / 1e3
                );
            }
        }
    }

    // Microbench w16x2(_bf) vs w32x2(_bf) / w8x2 on the 3 W2-4B target shapes
    let (s, e) = (g.timed_event().unwrap(), g.timed_event().unwrap());
    for (label, rows, k, rpg, old_kn, old_rpb, new_kn, new_rpb) in [
        ("q_b", 32768usize, 1280usize, 32768usize, "gemv_q6_w32x2", 8u32, "gemv_q6_w16x2", 16u32),
        ("o_a_bf", 8192, 4096, 1024, "gemv_q6_w32x2_bf", 8, "gemv_q6_w16x2_bf", 16),
        ("sh_down", 5120, 2304, 5120, "gemv_q6_w8x2", 32, "gemv_q6_w16x2", 16),
    ] {
        let w = planes(&g, rows * k, &mut seed);
        let x = g.upload(&(0..rows / rpg * k).map(|i| ((i * 29) % 199) as f32 * 0.01 - 1.0).collect::<Vec<_>>()).unwrap();
        let y = g.alloc(rows * 4).unwrap();
        let (n, m) = (rows as i32, k as i32);
        let xgs = if rpg == rows { 0 } else { m };
        let args = [P(w.0.ptr), P(x.ptr), P(y.ptr), I(n), I(m), I(1), I(m), I(n), P(w.1.ptr), P(w.2.ptr), P(w.3.ptr), I(rpg as i32), I(xgs)];
        let time_kn = |kn: &str, rpb: u32| -> f64 {
            let kk = g.kernel(kn).unwrap();
            let blk = (rows as u32).div_ceil(rpb);
            for _ in 0..10 { g.launch(kk, (blk, 1, 1), 128, 0, &args).unwrap(); }
            g.record(s, false).unwrap();
            for _ in 0..100 { g.launch(kk, (blk, 1, 1), 128, 0, &args).unwrap(); }
            g.record(e, false).unwrap();
            g.event_sync(e).unwrap();
            g.elapsed_ms(s, e).unwrap() as f64 * 1e3 / 100.0
        };
        let old_us = time_kn(old_kn, old_rpb);
        let new_us = time_kn(new_kn, new_rpb);
        let bytes = rows as f64 * k as f64 / 256.0 * 210.0;
        eprintln!(
            "W2-4B {label:7} {rows}x{k}: {old_kn} {old_us:.2} us ({:.0} GB/s) vs {new_kn} {new_us:.2} us ({:.0} GB/s), delta {:+.2} us/layer ({:+.2} ms/40L)",
            bytes / (old_us * 1e3),
            bytes / (new_us * 1e3),
            new_us - old_us,
            (new_us - old_us) * 40.0 / 1e3
        );
    }
}

/// W2-4B: 100% bit-exact parity + microbench for 2-stage GPU greedy argmax (`argmax_f32_p1` + `argmax_f32_p2`)
/// writing directly to a mapped pinned host word vs CPU `sample::argmax` + `is_finite`.
#[test]
fn gpu_argmax_parity_and_bench() {
    use Arg::{I, P};
    let g = Gpu::new(0).unwrap();
    let k1 = g.kernel("argmax_f32_p1").unwrap();
    let k2 = g.kernel("argmax_f32_p2").unwrap();
    const PARTS: usize = 128;
    let part = g.alloc_zeroed(PARTS * 12).unwrap();
    let p_v = part.ptr;
    let p_i = p_v + (PARTS * 4) as u64;
    let p_nf = p_v + (PARTS * 8) as u64;
    let host = HostBuf::new(1 << 20).unwrap();
    let host_dev = host.dev_ptr(&g).unwrap();

    let run_gpu = |logits: &[f32], unaligned_bytes: usize| -> (u32, bool) {
        let alloc_n = (logits.len() + 4).max(16);
        let mut padded = vec![0.0f32; alloc_n];
        let elem_off = unaligned_bytes / 4;
        padded[elem_off..elem_off + logits.len()].copy_from_slice(logits);
        let db = g.upload(&padded).unwrap();
        let ptr = db.ptr + unaligned_bytes as u64;
        g.launch(k1, (PARTS as u32, 1, 1), 256, 0, &[P(ptr), I(logits.len() as i32), P(p_v), P(p_i), P(p_nf)]).unwrap();
        g.launch(k2, (1, 1, 1), 128, 0, &[P(p_v), P(p_i), P(p_nf), I(PARTS as i32), P(host_dev)]).unwrap();
        g.sync().unwrap();
        let (idx, nf) = unsafe {
            let p = host.host_ptr() as *const u32;
            (std::ptr::read_volatile(p), std::ptr::read_volatile(p.add(1)) != 0)
        };
        (idx, nf)
    };

    let check_case = |name: &str, v: &[f32]| {
        let want_idx = dsx_core::server::sample::argmax(v);
        let want_nf = v.iter().any(|x| !x.is_finite());
        for off in [0usize, 4] {
            let (got_idx, got_nf) = run_gpu(v, off);
            assert_eq!(got_idx, want_idx, "{name} (off={off}): idx got {got_idx} vs cpu {want_idx}");
            assert_eq!(got_nf, want_nf, "{name} (off={off}): nonfinite got {got_nf} vs cpu {want_nf}");
        }
    };

    // Edge cases: empty, NaN, -inf, +inf, signed zero, ties
    check_case("empty", &[]);
    check_case("single_finite", &[-42.5]);
    check_case("single_nan", &[f32::NAN]);
    check_case("single_neg_inf", &[f32::NEG_INFINITY]);
    check_case("all_nan", &[f32::NAN; 17]);
    check_case("all_neg_inf", &[f32::NEG_INFINITY; 33]);
    check_case("nan_then_neg_inf", &[f32::NAN, f32::NEG_INFINITY, f32::NEG_INFINITY]);
    check_case("nan_then_flt_min_then_neg_inf", &[f32::NAN, -f32::MAX, f32::NEG_INFINITY]);
    check_case("pos_inf_tie", &[1.0, f32::INFINITY, 2.0, f32::INFINITY]);
    check_case("nan_pos_inf_tie", &[f32::NAN, f32::INFINITY, f32::INFINITY]);
    check_case("neg_zero_pos_zero", &[-0.0, 0.0, -1.0]);
    check_case("pos_zero_neg_zero", &[0.0, -0.0, -1.0]);
    check_case("neg_inf_zero_tie", &[f32::NEG_INFINITY, 0.0, 0.0]);
    check_case("leading_nan_finite", &[f32::NAN, 1.0, 2.0, -1.0]);

    // Full vocab (129,280) and unaligned tails (129,281..129,283): random, cross-CTA ties, scattered NaNs
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for n in [129_280usize, 129_281, 129_282, 129_283] {
        let mut v: Vec<f32> = (0..n).map(|_| ((rnd() % 20001) as f32) * 0.001 - 10.0).collect();
        check_case(&format!("random_{n}"), &v);

        // Exact cross-CTA tie: lowest index across blocks must win
        v[12_345] = 25.5;
        v[98_765] = 25.5;
        v[n - 1] = 25.5;
        check_case(&format!("cross_cta_tie_{n}"), &v);

        // Scattered NaNs must be ignored while setting had_nonfinite = true
        v[0] = f32::NAN;
        v[12_345] = f32::NAN;
        v[n - 1] = f32::NAN;
        check_case(&format!("scattered_nan_{n}"), &v);
    }

    // End-to-end latency microbench (129,280 floats):
    // 1) Old path: g.download (pageable) + CPU is_finite + CPU argmax
    // 2) Pinned async D2H + CPU is_finite + CPU argmax
    // 3) W2-4B GPU argmax -> 8-byte mapped pinned host word
    let vocab = 129_280usize;
    let v: Vec<f32> = (0..vocab).map(|i| ((i * 2654435761usize) % 10000) as f32 * 0.001 - 5.0).collect();
    let d_logits = g.upload(&v).unwrap();
    let iters = 200usize;

    // Warmup
    for _ in 0..20 {
        g.launch(k1, (PARTS as u32, 1, 1), 256, 0, &[P(d_logits.ptr), I(vocab as i32), P(p_v), P(p_i), P(p_nf)]).unwrap();
        g.launch(k2, (1, 1, 1), 128, 0, &[P(p_v), P(p_i), P(p_nf), I(PARTS as i32), P(host_dev)]).unwrap();
        g.sync().unwrap();
    }

    // 1) GPU kernel time alone (events)
    let (s, e) = (g.timed_event().unwrap(), g.timed_event().unwrap());
    g.record(s, false).unwrap();
    for _ in 0..iters {
        g.launch(k1, (PARTS as u32, 1, 1), 256, 0, &[P(d_logits.ptr), I(vocab as i32), P(p_v), P(p_i), P(p_nf)]).unwrap();
        g.launch(k2, (1, 1, 1), 128, 0, &[P(p_v), P(p_i), P(p_nf), I(PARTS as i32), P(host_dev)]).unwrap();
    }
    g.record(e, false).unwrap();
    g.event_sync(e).unwrap();
    let gpu_kernel_us = g.elapsed_ms(s, e).unwrap() as f64 * 1e3 / iters as f64;

    // 2) GPU argmax wall time (launch + sync + read 8-byte mapped host word)
    let t = Instant::now();
    let mut acc = 0u64;
    for _ in 0..iters {
        g.launch(k1, (PARTS as u32, 1, 1), 256, 0, &[P(d_logits.ptr), I(vocab as i32), P(p_v), P(p_i), P(p_nf)]).unwrap();
        g.launch(k2, (1, 1, 1), 128, 0, &[P(p_v), P(p_i), P(p_nf), I(PARTS as i32), P(host_dev)]).unwrap();
        g.sync().unwrap();
        acc += unsafe { std::ptr::read_volatile(host.host_ptr() as *const u32) } as u64;
    }
    let gpu_wall_us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;

    // 3) Pinned async D2H + sync + to_vec + CPU is_finite + CPU argmax
    let t = Instant::now();
    let dst = unsafe { host.host_ptr().add(8192) };
    for _ in 0..iters {
        g.dtoh_ptr(dst, d_logits.ptr, vocab * 4).unwrap();
        g.sync().unwrap();
        let l = unsafe { std::slice::from_raw_parts(dst as *const f32, vocab) }.to_vec();
        let _nf = l.iter().any(|x| !x.is_finite());
        acc += dsx_core::server::sample::argmax(&l) as u64;
    }
    let pinned_cpu_us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;

    // 4) Legacy pageable g.download + clone (turns.rs) + CPU is_finite + CPU argmax
    let t = Instant::now();
    for _ in 0..iters {
        let l: Vec<f32> = g.download(d_logits.ptr, vocab).unwrap();
        let _nf = l.iter().any(|x| !x.is_finite());
        let l2 = l.clone();
        acc += dsx_core::server::sample::argmax(&l2) as u64;
    }
    let legacy_cpu_us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;

    assert!(acc > 0);
    eprintln!(
        "W2-4B argmax (129,280 f32): gpu_kernel={gpu_kernel_us:.2} us, gpu_wall={gpu_wall_us:.2} us vs pinned_d2h+cpu={pinned_cpu_us:.2} us vs legacy_d2h+clone+cpu={legacy_cpu_us:.2} us (saved {:.2} us/tok)",
        legacy_cpu_us - gpu_wall_us
    );
}
