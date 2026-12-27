#![cfg(feature = "cuda")]
use dsx::gpu::*;


#[test]
#[ignore = "requires CUDA"]
fn multi_row() {
    let g = Gpu::new(0).unwrap();
    eprintln!("{}", g.name);
    for (what, ng, rpg, k) in [
        ("kv", 1, 512, 5120),
        ("q_a", 1, 1280, 5120),
        ("o_b", 1, 5120, 8192),
        ("q_b", 1usize, 32768usize, 1280usize),
        ("o_a", 8, 1024, 4096),
        ("sh_down", 1, 5120, 2304),
    ] {
        let rows = ng * rpg;
        let mut seed = 0x2545f4914f6cdd1du64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let lo: Vec<u8> = (0..rows * k / 2).map(|_| rnd() as u8).collect();
        let hi: Vec<u8> = (0..rows * k / 4).map(|_| rnd() as u8).collect();
        let sc: Vec<i8> = (0..rows * k / 16)
            .map(|_| (rnd() % 64) as i8 - 32)
            .collect();
        let d: Vec<u16> = (0..rows * k / 256)
            .map(|_| half::f16::from_f32((rnd() % 1000) as f32 * 1e-6).to_bits())
            .collect();
        let v: Vec<f32> = (0..8 * ng * k)
            .map(|i| (i % 13) as f32 * 0.1 - 0.6)
            .collect();
        let (dl, dh, ds, dd, dv, dy) = (
            g.upload(&lo).unwrap(),
            g.upload(&hi).unwrap(),
            g.upload(&sc).unwrap(),
            g.upload(&d).unwrap(),
            g.upload(&v).unwrap(),
            g.alloc(rows * 8 * 4).unwrap(),
        );

        for t in 2..=8 {
            let name = match t {
                2 => "gemv_q6m2",
                3 | 4 => "gemv_q6m4",
                _ => "gemv_q6m8",
            };
            let args = [
                Arg::P(dl.ptr),
                Arg::P(dv.ptr),
                Arg::P(dy.ptr),
                Arg::I(rows as i32),
                Arg::I(k as i32),
                Arg::I(t as i32),
                Arg::I((ng * k) as i32),
                Arg::I(rows as i32),
                Arg::P(dh.ptr),
                Arg::P(ds.ptr),
                Arg::P(dd.ptr),
                Arg::I(rpg as i32),
                Arg::I(k as i32),
            ];
            // Time the old grouped path as actually dispatched: strided pack,
            // dequant and cuBLAS per group. Compare numerics with FP32 GEMV
            // below to avoid attributing FP16 rounding to the new kernel.
            if ng > 1 && matches!(t, 2 | 4 | 8) {
                let act = g.alloc(2 * t * k).unwrap();
                let weights = g.alloc(2 * rpg * k).unwrap();
                let pack = g.kernel("pack_f16").unwrap();
                let dq = g.kernel("dequant_q6p_f16").unwrap();
                let legacy = || {
                    for group in 0..ng {
                        let first = (group * rpg * k) as u64;
                        g.launch(
                            pack,
                            ((k as u32).div_ceil(256), t as u32, 1),
                            256,
                            0,
                            &[
                                Arg::P(dv.ptr + (group * k * 4) as u64),
                                Arg::I((ng * k) as i32),
                                Arg::P(act.ptr),
                                Arg::I(k as i32),
                            ],
                        )
                        .unwrap();
                        g.launch(
                            dq,
                            ((k as u32).div_ceil(256), rpg as u32, 1),
                            256,
                            0,
                            &[
                                Arg::P(dl.ptr + first / 2),
                                Arg::P(dh.ptr + first / 4),
                                Arg::P(ds.ptr + first / 16),
                                Arg::P(dd.ptr + first / 128),
                                Arg::P(weights.ptr),
                                Arg::I(rpg as i32),
                                Arg::I(k as i32),
                            ],
                        )
                        .unwrap();
                        g.gemm_f16(
                            act.ptr,
                            weights.ptr,
                            dy.ptr + (group * rpg * 4) as u64,
                            t,
                            k,
                            rpg,
                            rows,
                        )
                        .unwrap();
                    }
                };
                legacy();
                g.sync().unwrap();
                eprintln!("{what} T={t} fp16 {:.2} us", median_us(&g, legacy));
            }
            let mut reference = None;
            for (kernel, rpb) in [("gemv_q6g4", 16), (name, 4)] {
                let f = g.kernel(kernel).unwrap();
                let run = || {
                    g.launch(f, ((rows as u32).div_ceil(rpb), 1, 1), 128, 0, &args)
                        .unwrap()
                };
                run();
                let y = g.download::<f32>(dy.ptr, t * rows).unwrap();
                if let Some(old) = reference.take() {
                    let old: Vec<f32> = old;
                    for (i, (&a, &b)) in y.iter().zip(&old).enumerate() {
                        assert!(
                            (a - b).abs() < 0.001 * b.abs().max(1.),
                            "{what} T={t} {i} {a} vs {b}"
                        );
                    }
                } else {
                    reference = Some(y.clone());
                }
                for tok in 0..t {
                    for group in 0..ng {
                        for r in [group * rpg, group * rpg + rpg / 2, (group + 1) * rpg - 1] {
                            let expect: f64 = (0..k)
                                .map(|i| {
                                    dsx::q6::dequant(&lo, &hi, &sc, &d, r * k + i) as f64
                                        * v[(tok * ng + group) * k + i] as f64
                                })
                                .sum();
                            let got = y[tok * rows + r] as f64;
                            assert!(
                                (got - expect).abs() < 0.001 * expect.abs().max(1.),
                                "{what} {kernel} T={t} {tok} {r}: {got} vs {expect}"
                            );
                        }
                    }
                }
                if matches!(t, 2 | 4 | 8) {
                    let us = median_us(&g, run);
                    eprintln!(
                        "{what} T={t} {kernel} {us:.2} us {:.2} GB/s",
                        (rows * k / 256 * 210) as f64 / us / 1000.
                    );
                }
            }
        }
    }
}

fn median_us(g: &Gpu, run: impl Fn()) -> f64 {
    // Time individual launches on the stream. Long host-side loops on a
    // shared device include intervals when another CUDA context is running.
    let mut samples = [0.; 31];
    let begin = g.timed_event().unwrap();
    let end = g.timed_event().unwrap();
    for us in &mut samples {
        g.record(begin, false).unwrap();
        run();
        g.record(end, false).unwrap();
        g.event_sync(end).unwrap();
        *us = f64::from(g.elapsed_ms(begin, end).unwrap()) * 1e3;
    }
    samples.sort_by(f64::total_cmp);
    samples[samples.len()/2]
}

#[test]
#[ignore = "requires CUDA"]
fn per_token_deferred_mix() {
    let g = Gpu::new(0).unwrap();
    let (n, d) = (8usize, 5120usize);
    let y: Vec<_> = (0..n * d).map(|i| (i / d + 1) as f32).collect();
    let mix: Vec<_> = (0..n * 24).map(|i| (i % 24 + i / 24) as f32).collect();
    let h = g.alloc_zeroed(n * 4 * d * 4).unwrap();
    let dy = g.upload(&y).unwrap();
    let dm = g.upload(&mix).unwrap();
    g.launch(
        g.kernel("hc_add_post_rows").unwrap(),
        ((d as u32).div_ceil(256), n as u32, 1),
        256,
        0,
        &[
            Arg::P(h.ptr),
            Arg::P(dy.ptr),
            Arg::P(dm.ptr),
            Arg::I(d as i32),
        ],
    )
    .unwrap();
    let out = g.download::<f32>(h.ptr, n * 4 * d).unwrap();
    for (i, &v) in out.iter().enumerate() {
        let (t, j) = (i / (4 * d), i / d % 4);
        assert_eq!(v, y[t * d + i % d] * mix[t * 24 + 4 + j]);
    }
}
