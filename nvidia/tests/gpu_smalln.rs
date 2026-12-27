#![cfg(feature = "cuda")]
//! Wave-4 small-n (`n = 1..=8`) GPU kernel parity & timing checks.
//! Run with: `cargo test --release --features cuda --test gpu_smalln -- --ignored --nocapture`
use dsx::gpu::*;

fn lcg(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

fn rand_f32(seed: &mut u64, n: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|_| (((lcg(seed) & 0xffff) as f32 / 32768.0) - 1.0) * scale)
        .collect()
}

fn median_us(g: &Gpu, run: impl Fn()) -> f64 {
    let mut samples = [0.0f64; 25];
    let begin = g.owned_timed_event().unwrap();
    let end = g.owned_timed_event().unwrap();
    // warmup
    for _ in 0..3 {
        run();
    }
    g.sync().unwrap();
    for us in &mut samples {
        g.record(begin.raw(), false).unwrap();
        run();
        g.record(end.raw(), false).unwrap();
        g.event_sync(end.raw()).unwrap();
        *us = f64::from(g.elapsed_ms(begin.raw(), end.raw()).unwrap()) * 1e3;
    }
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

#[test]
#[ignore = "requires CUDA"]
fn smalln_hc_mixes_pre_post_norm_parity() {
    let g = Gpu::new(0).unwrap();
    eprintln!("GPU: {}", g.name);
    let d = 5120usize;
    let hc = 4usize;
    let hcd = hc * d;
    let eps = 1e-6f32;
    let hc_eps = 1e-4f32;
    let iters = 20i32;

    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let fn_w = rand_f32(&mut seed, 24 * hcd, 0.05);
    let scale = vec![0.12f32, 0.09f32, 0.15f32];
    let base = rand_f32(&mut seed, 24, 0.5);
    let norm_w = rand_f32(&mut seed, d, 1.5);
    let h_init = rand_f32(&mut seed, 8 * hcd, 1.0);
    let a_init = rand_f32(&mut seed, 8 * d, 1.0);

    let d_fn = g.upload(&fn_w).unwrap();
    let d_sc = g.upload(&scale).unwrap();
    let d_bs = g.upload(&base).unwrap();
    let d_nw = g.upload(&norm_w).unwrap();
    let d_h0 = g.upload(&h_init).unwrap();
    let d_a = g.upload(&a_init).unwrap();
    let d_part_ref = g.alloc(25 * 8 * 4).unwrap();
    let d_part_new = g.alloc(8 * 25 * 8 * 4).unwrap();
    let d_mix_ref = g.alloc(8 * 24 * 4).unwrap();
    let d_mix_dots = g.alloc(8 * 24 * 4).unwrap();
    let d_mix_new = g.alloc(8 * 24 * 4).unwrap();
    let d_x_ref = g.alloc(8 * d * 4).unwrap();
    let d_x_new = g.alloc(8 * d * 4).unwrap();
    let d_h_ref = g.alloc(8 * hcd * 4).unwrap();
    let d_h_new = g.alloc(8 * hcd * 4).unwrap();

    for n in [1usize, 2, 3, 4, 5, 8] {
        // 1. hc_part_t4/t8 + hc_reduce_finish_t vs B=1 hc_part + hc_reduce_finish (BIT-EXACT)
        //    and vs hc_dots_t + hc_finish_w (< 1e-5)
        for t in 0..n {
            g.launch(
                g.kernel("hc_part").unwrap(),
                (25, 1, 8),
                256,
                0,
                &[
                    Arg::P(d_fn.ptr),
                    Arg::P(d_h0.ptr + (t * hcd * 4) as u64),
                    Arg::P(d_part_ref.ptr),
                    Arg::I(hcd as i32),
                    Arg::I(8),
                ],
            )
            .unwrap();
            g.launch(
                g.kernel("hc_reduce_finish").unwrap(),
                (1, 1, 1),
                32,
                0,
                &[
                    Arg::P(d_part_ref.ptr),
                    Arg::P(d_mix_ref.ptr + (t * 24 * 4) as u64),
                    Arg::I(hcd as i32),
                    Arg::I(8),
                    Arg::F(eps),
                    Arg::P(d_sc.ptr),
                    Arg::P(d_bs.ptr),
                    Arg::F(hc_eps),
                    Arg::I(iters),
                ],
            )
            .unwrap();
        }
        g.launch(
            g.kernel("hc_dots_t").unwrap(),
            (6, (n as u32).div_ceil(4), 1),
            256,
            0,
            &[
                Arg::P(d_fn.ptr),
                Arg::P(d_h0.ptr),
                Arg::P(d_mix_dots.ptr),
                Arg::I(hcd as i32),
                Arg::F(eps),
                Arg::I(n as i32),
            ],
        )
        .unwrap();
        g.launch(
            g.kernel("hc_finish_w").unwrap(),
            ((n as u32).div_ceil(4), 1, 1),
            128,
            0,
            &[
                Arg::P(d_mix_dots.ptr),
                Arg::P(d_sc.ptr),
                Arg::P(d_bs.ptr),
                Arg::F(hc_eps),
                Arg::I(iters),
                Arg::I(n as i32),
            ],
        )
        .unwrap();

        let kn = if n <= 4 { "hc_part_t4" } else { "hc_part_t8" };
        g.launch(
            g.kernel(kn).unwrap(),
            (25, 8, 1),
            256,
            0,
            &[
                Arg::P(d_fn.ptr),
                Arg::P(d_h0.ptr),
                Arg::P(d_part_new.ptr),
                Arg::I(hcd as i32),
                Arg::I(8),
                Arg::I(n as i32),
            ],
        )
        .unwrap();
        g.launch(
            g.kernel("hc_reduce_finish_t").unwrap(),
            (n as u32, 1, 1),
            32,
            0,
            &[
                Arg::P(d_part_new.ptr),
                Arg::P(d_mix_new.ptr),
                Arg::I(hcd as i32),
                Arg::I(8),
                Arg::F(eps),
                Arg::P(d_sc.ptr),
                Arg::P(d_bs.ptr),
                Arg::F(hc_eps),
                Arg::I(iters),
            ],
        )
        .unwrap();

        let mix_ref: Vec<f32> = g.download(d_mix_ref.ptr, n * 24).unwrap();
        let mix_dots: Vec<f32> = g.download(d_mix_dots.ptr, n * 24).unwrap();
        let mix_new: Vec<f32> = g.download(d_mix_new.ptr, n * 24).unwrap();
        for i in 0..n * 24 {
            assert_eq!(
                mix_new[i].to_bits(),
                mix_ref[i].to_bits(),
                "hc_part_t n={n} idx={i}: new={} vs B=1 ref={}",
                mix_new[i],
                mix_ref[i]
            );
            let diff = (mix_new[i] - mix_dots[i]).abs();
            assert!(
                diff < 1e-5,
                "hc_part_t n={n} idx={i}: diff vs hc_dots_t = {diff}"
            );
        }

        // 2. hc_pre_norm_rows vs hc_pre + rmsnorm (BIT-EXACT)
        for round in [0i32, 1i32] {
            g.launch(
                g.kernel("hc_pre").unwrap(),
                (n as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(d_h0.ptr),
                    Arg::P(d_mix_new.ptr),
                    Arg::I(0),
                    Arg::P(d_x_ref.ptr),
                    Arg::I(d as i32),
                ],
            )
            .unwrap();
            g.launch(
                g.kernel("rmsnorm").unwrap(),
                (n as u32, 1, 1),
                1024,
                0,
                &[
                    Arg::P(d_x_ref.ptr),
                    Arg::P(d_nw.ptr),
                    Arg::P(d_x_ref.ptr),
                    Arg::I(d as i32),
                    Arg::I(d as i32),
                    Arg::I(d as i32),
                    Arg::F(eps),
                    Arg::I(round),
                ],
            )
            .unwrap();
            g.launch(
                g.kernel("hc_pre_norm_rows").unwrap(),
                ((d as u32).div_ceil(1024), n as u32, 1),
                1024,
                0,
                &[
                    Arg::P(d_h0.ptr),
                    Arg::P(d_mix_new.ptr),
                    Arg::I(0),
                    Arg::P(d_x_new.ptr),
                    Arg::P(d_nw.ptr),
                    Arg::I(d as i32),
                    Arg::F(eps),
                    Arg::I(round),
                ],
            )
            .unwrap();
            let xr: Vec<f32> = g.download(d_x_ref.ptr, n * d).unwrap();
            let xn: Vec<f32> = g.download(d_x_new.ptr, n * d).unwrap();
            for i in 0..n * d {
                assert_eq!(
                    xn[i].to_bits(),
                    xr[i].to_bits(),
                    "hc_pre_norm_rows n={n} round={round} idx={i}: {} vs {}",
                    xn[i],
                    xr[i]
                );
            }
        }

        // 3. hc_post_mb_rows vs hc_post (BIT-EXACT)
        g.dtod(d_h_ref.ptr, d_h0.ptr, n * hcd * 4).unwrap();
        g.dtod(d_h_new.ptr, d_h0.ptr, n * hcd * 4).unwrap();
        g.launch(
            g.kernel("hc_post").unwrap(),
            (n as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(d_h_ref.ptr),
                Arg::P(d_a.ptr),
                Arg::P(d_mix_new.ptr),
                Arg::I(d as i32),
            ],
        )
        .unwrap();
        g.launch(
            g.kernel("hc_post_mb_rows").unwrap(),
            ((d as u32).div_ceil(256), n as u32, 1),
            256,
            0,
            &[
                Arg::P(d_h_new.ptr),
                Arg::P(d_a.ptr),
                Arg::P(d_mix_new.ptr),
                Arg::I(d as i32),
            ],
        )
        .unwrap();
        let hr: Vec<f32> = g.download(d_h_ref.ptr, n * hcd).unwrap();
        let hn: Vec<f32> = g.download(d_h_new.ptr, n * hcd).unwrap();
        for i in 0..n * hcd {
            assert_eq!(
                hn[i].to_bits(),
                hr[i].to_bits(),
                "hc_post_mb_rows n={n} idx={i}: {} vs {}",
                hn[i],
                hr[i]
            );
        }

        if n == 4 {
            let t_old_mix = median_us(&g, || {
                g.launch(
                    g.kernel("hc_dots_t").unwrap(),
                    (6, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(d_fn.ptr),
                        Arg::P(d_h0.ptr),
                        Arg::P(d_mix_dots.ptr),
                        Arg::I(hcd as i32),
                        Arg::F(eps),
                        Arg::I(4),
                    ],
                )
                .unwrap();
                g.launch(
                    g.kernel("hc_finish_w").unwrap(),
                    (1, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(d_mix_dots.ptr),
                        Arg::P(d_sc.ptr),
                        Arg::P(d_bs.ptr),
                        Arg::F(hc_eps),
                        Arg::I(iters),
                        Arg::I(4),
                    ],
                )
                .unwrap();
            });
            let t_new_mix = median_us(&g, || {
                g.launch(
                    g.kernel("hc_part_t4").unwrap(),
                    (25, 8, 1),
                    256,
                    0,
                    &[
                        Arg::P(d_fn.ptr),
                        Arg::P(d_h0.ptr),
                        Arg::P(d_part_new.ptr),
                        Arg::I(hcd as i32),
                        Arg::I(8),
                        Arg::I(4),
                    ],
                )
                .unwrap();
                g.launch(
                    g.kernel("hc_reduce_finish_t").unwrap(),
                    (4, 1, 1),
                    32,
                    0,
                    &[
                        Arg::P(d_part_new.ptr),
                        Arg::P(d_mix_new.ptr),
                        Arg::I(hcd as i32),
                        Arg::I(8),
                        Arg::F(eps),
                        Arg::P(d_sc.ptr),
                        Arg::P(d_bs.ptr),
                        Arg::F(hc_eps),
                        Arg::I(iters),
                    ],
                )
                .unwrap();
            });
            let t_old_pre = median_us(&g, || {
                g.launch(
                    g.kernel("hc_pre").unwrap(),
                    (4, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(d_h0.ptr),
                        Arg::P(d_mix_new.ptr),
                        Arg::I(0),
                        Arg::P(d_x_ref.ptr),
                        Arg::I(d as i32),
                    ],
                )
                .unwrap();
                g.launch(
                    g.kernel("rmsnorm").unwrap(),
                    (4, 1, 1),
                    1024,
                    0,
                    &[
                        Arg::P(d_x_ref.ptr),
                        Arg::P(d_nw.ptr),
                        Arg::P(d_x_ref.ptr),
                        Arg::I(d as i32),
                        Arg::I(d as i32),
                        Arg::I(d as i32),
                        Arg::F(eps),
                        Arg::I(1),
                    ],
                )
                .unwrap();
            });
            let t_new_pre = median_us(&g, || {
                g.launch(
                    g.kernel("hc_pre_norm_rows").unwrap(),
                    ((d as u32).div_ceil(1024), 4, 1),
                    1024,
                    0,
                    &[
                        Arg::P(d_h0.ptr),
                        Arg::P(d_mix_new.ptr),
                        Arg::I(0),
                        Arg::P(d_x_new.ptr),
                        Arg::P(d_nw.ptr),
                        Arg::I(d as i32),
                        Arg::F(eps),
                        Arg::I(1),
                    ],
                )
                .unwrap();
            });
            let t_old_post = median_us(&g, || {
                g.launch(
                    g.kernel("hc_post").unwrap(),
                    (4, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(d_h_ref.ptr),
                        Arg::P(d_a.ptr),
                        Arg::P(d_mix_new.ptr),
                        Arg::I(d as i32),
                    ],
                )
                .unwrap();
            });
            let t_new_post = median_us(&g, || {
                g.launch(
                    g.kernel("hc_post_mb_rows").unwrap(),
                    ((d as u32).div_ceil(256), 4, 1),
                    256,
                    0,
                    &[
                        Arg::P(d_h_new.ptr),
                        Arg::P(d_a.ptr),
                        Arg::P(d_mix_new.ptr),
                        Arg::I(d as i32),
                    ],
                )
                .unwrap();
            });
            eprintln!(
                "B=4 timing (x40 layers): hc_mixes {:.2} -> {:.2} us ({:.2} -> {:.2} ms) | hc_pre+norm {:.2} -> {:.2} us ({:.2} -> {:.2} ms) | hc_post {:.2} -> {:.2} us ({:.2} -> {:.2} ms)",
                t_old_mix, t_new_mix, t_old_mix * 0.04, t_new_mix * 0.04,
                t_old_pre, t_new_pre, t_old_pre * 0.04, t_new_pre * 0.04,
                t_old_post, t_new_post, t_old_post * 0.04, t_new_post * 0.04,
            );
        }
    }
    eprintln!("PASS: smalln_hc_mixes_pre_post_norm_parity");
}

#[test]
#[ignore = "requires CUDA"]
fn smalln_kv_norm_rope_store_batch_parity() {
    let g = Gpu::new(0).unwrap();
    let hd = 512usize;
    let rd = 64usize;
    let w = 128usize;
    let eps = 1e-6f32;
    let mut seed = 0x1234_5678_9abc_def0u64;
    let kv0 = rand_f32(&mut seed, 8 * hd, 2.0);
    let kw = rand_f32(&mut seed, hd, 1.2);
    let freqs: Vec<f32> = (0..rd / 2)
        .map(|i| 1.0f32 / 10000.0f32.powf((2 * i) as f32 / rd as f32))
        .collect();

    let d_kw = g.upload(&kw).unwrap();
    let d_fr = g.upload(&freqs).unwrap();
    let d_kv_ref = g.alloc(8 * hd * 4).unwrap();
    let d_kv_new = g.alloc(8 * hd * 4).unwrap();
    let d_seq = g.alloc_zeroed(8 * hd * 2).unwrap();

    // Mode 1: Independent chat seats (B=2..4) with distinct positions & distinct window buffers
    // Mode 2: Single-seat sequential verify (T=2..8) with pos0..pos0+T-1 + contiguous dst_seq
    for (mode, n, positions) in [
        ("chat_b2", 2usize, vec![17i32, 24011]),
        ("chat_b4", 4usize, vec![0i32, 127, 24576, 100003]),
        ("verify_t4", 4usize, vec![126i32, 127, 128, 129]),
        ("verify_t8", 8usize, vec![124i32, 125, 126, 127, 128, 129, 130, 131]),
    ] {
        let is_seq = mode.starts_with("verify");
        let rings_ref: Vec<Buf> = (0..if is_seq { 1 } else { n })
            .map(|_| g.alloc_zeroed(w * hd * 2).unwrap())
            .collect();
        let rings_new: Vec<Buf> = (0..if is_seq { 1 } else { n })
            .map(|_| g.alloc_zeroed(w * hd * 2).unwrap())
            .collect();
        let d_pos = g.upload(&positions).unwrap();

        g.htod_sync(d_kv_ref.ptr, &kv0[..n * hd]).unwrap();
        g.htod_sync(d_kv_new.ptr, &kv0[..n * hd]).unwrap();
        g.memset(d_seq.ptr, n * hd * 2).unwrap();

        // Reference: n serial launches of kv_norm_rope_store
        let mut dsts = [0u64; 8];
        for i in 0..n {
            let slot_idx = if is_seq { 0 } else { i };
            let off = ((positions[i] as usize % w) * hd * 2) as u64;
            dsts[i] = rings_new[slot_idx].ptr + off;
            g.launch(
                g.kernel("kv_norm_rope_store").unwrap(),
                (1, 1, 1),
                1024,
                0,
                &[
                    Arg::P(d_kv_ref.ptr + (i * hd * 4) as u64),
                    Arg::P(d_kw.ptr),
                    Arg::I(hd as i32),
                    Arg::F(eps),
                    Arg::P(d_fr.ptr),
                    Arg::I(rd as i32),
                    Arg::I(positions[i]),
                    Arg::P(rings_ref[slot_idx].ptr + off),
                ],
            )
            .unwrap();
        }

        // Batched: 1 launch
        let seq_ptr = if is_seq { d_seq.ptr } else { 0 };
        g.launch(
            g.kernel("kv_norm_rope_store_batch").unwrap(),
            (n as u32, 1, 1),
            512,
            0,
            &[
                Arg::P(d_kv_new.ptr),
                Arg::P(d_kw.ptr),
                Arg::I(hd as i32),
                Arg::F(eps),
                Arg::P(d_fr.ptr),
                Arg::I(rd as i32),
                Arg::P(d_pos.ptr),
                Arg::P(seq_ptr),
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
        .unwrap();

        let kv_r: Vec<f32> = g.download(d_kv_ref.ptr, n * hd).unwrap();
        let kv_n: Vec<f32> = g.download(d_kv_new.ptr, n * hd).unwrap();
        for i in 0..n * hd {
            assert_eq!(kv_n[i].to_bits(), kv_r[i].to_bits(), "{mode} kv[{i}]");
        }
        for (r, (b_ref, b_new)) in rings_ref.iter().zip(&rings_new).enumerate() {
            let rr: Vec<u16> = g.download(b_ref.ptr, w * hd).unwrap();
            let rn: Vec<u16> = g.download(b_new.ptr, w * hd).unwrap();
            assert_eq!(rn, rr, "{mode} ring[{r}] mismatch");
        }
        if is_seq {
            let seq_got: Vec<u16> = g.download(d_seq.ptr, n * hd).unwrap();
            let rr: Vec<u16> = g.download(rings_ref[0].ptr, w * hd).unwrap();
            for i in 0..n {
                let slot = (positions[i] as usize % w) * hd;
                assert_eq!(&seq_got[i * hd..(i + 1) * hd], &rr[slot..slot + hd], "{mode} seq[{i}]");
            }
        }

        if mode == "chat_b4" {
            let t_old = median_us(&g, || {
                for i in 0..4 {
                    let off = ((positions[i] as usize % w) * hd * 2) as u64;
                    g.launch(
                        g.kernel("kv_norm_rope_store").unwrap(),
                        (1, 1, 1),
                        1024,
                        0,
                        &[
                            Arg::P(d_kv_ref.ptr + (i * hd * 4) as u64),
                            Arg::P(d_kw.ptr),
                            Arg::I(hd as i32),
                            Arg::F(eps),
                            Arg::P(d_fr.ptr),
                            Arg::I(rd as i32),
                            Arg::I(positions[i]),
                            Arg::P(rings_ref[i].ptr + off),
                        ],
                    )
                    .unwrap();
                }
            });
            let t_new = median_us(&g, || {
                g.launch(
                    g.kernel("kv_norm_rope_store_batch").unwrap(),
                    (4, 1, 1),
                    512,
                    0,
                    &[
                        Arg::P(d_kv_new.ptr),
                        Arg::P(d_kw.ptr),
                        Arg::I(hd as i32),
                        Arg::F(eps),
                        Arg::P(d_fr.ptr),
                        Arg::I(rd as i32),
                        Arg::P(d_pos.ptr),
                        Arg::P(0),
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
                .unwrap();
            });
            eprintln!(
                "B=4 kv_norm_rope_store (x40L): 4x serial {:.2} us ({:.2} ms) -> 1x batch {:.2} us ({:.2} ms)",
                t_old, t_old * 0.04, t_new, t_new * 0.04
            );
        }
    }
    eprintln!("PASS: smalln_kv_norm_rope_store_batch_parity");
}

#[test]
#[ignore = "requires CUDA"]
fn smalln_q6_sk_and_plain_sk4_and_rope_parity() {
    let g = Gpu::new(0).unwrap();
    let mut seed = 0x2545_f491_4f6c_dd1du64;

    // 1. Q6_K split-K multi-row vs gemv_q6m* on kv (512x5120) and q_a (1280x5120)
    for (what, rows, k) in [("kv", 512usize, 5120usize), ("q_a", 1280, 5120)] {
        let lo: Vec<u8> = (0..rows * k / 2).map(|_| lcg(&mut seed) as u8).collect();
        let hi: Vec<u8> = (0..rows * k / 4).map(|_| lcg(&mut seed) as u8).collect();
        let sc: Vec<i8> = (0..rows * k / 16).map(|_| ((lcg(&mut seed) % 64) as i32 - 32) as i8).collect();
        let d: Vec<u16> = (0..rows * k / 256)
            .map(|_| half::f16::from_f32((lcg(&mut seed) % 1000) as f32 * 1e-6).to_bits())
            .collect();
        let v = rand_f32(&mut seed, 8 * k, 1.0);
        let (dl, dh, ds, dd, dv, dy_ref, dy_new) = (
            g.upload(&lo).unwrap(),
            g.upload(&hi).unwrap(),
            g.upload(&sc).unwrap(),
            g.upload(&d).unwrap(),
            g.upload(&v).unwrap(),
            g.alloc(rows * 8 * 4).unwrap(),
            g.alloc(rows * 8 * 4).unwrap(),
        );
        for t in [2usize, 3, 4, 5, 8] {
            let (k_ref, k_new) = match t {
                2 => ("gemv_q6m2", "gemv_q6_sk_m2"),
                3..=4 => ("gemv_q6m4", "gemv_q6_sk_m4"),
                _ => ("gemv_q6m8", "gemv_q6_sk_m8"),
            };
            let args_ref = [
                Arg::P(dl.ptr), Arg::P(dv.ptr), Arg::P(dy_ref.ptr),
                Arg::I(rows as i32), Arg::I(k as i32), Arg::I(t as i32),
                Arg::I(k as i32), Arg::I(rows as i32),
                Arg::P(dh.ptr), Arg::P(ds.ptr), Arg::P(dd.ptr),
                Arg::I(rows as i32), Arg::I(0),
            ];
            let args_new = [
                Arg::P(dl.ptr), Arg::P(dv.ptr), Arg::P(dy_new.ptr),
                Arg::I(rows as i32), Arg::I(k as i32), Arg::I(t as i32),
                Arg::I(k as i32), Arg::I(rows as i32),
                Arg::P(dh.ptr), Arg::P(ds.ptr), Arg::P(dd.ptr),
                Arg::I(rows as i32), Arg::I(0),
            ];
            g.launch(g.kernel(k_ref).unwrap(), ((rows as u32).div_ceil(4), 1, 1), 128, 0, &args_ref).unwrap();
            g.launch(g.kernel(k_new).unwrap(), (rows as u32, 1, 1), 128, 0, &args_new).unwrap();
            let yr: Vec<f32> = g.download(dy_ref.ptr, t * rows).unwrap();
            let yn: Vec<f32> = g.download(dy_new.ptr, t * rows).unwrap();
            let mut max_rel = 0.0f32;
            let mut max_abs = 0.0f32;
            for i in 0..t * rows {
                let abs = (yn[i] - yr[i]).abs();
                let rel = abs / yr[i].abs().max(1.0);
                max_abs = max_abs.max(abs);
                max_rel = max_rel.max(rel);
                assert!(rel < 1e-5, "{what} T={t} idx={i}: {} vs {} (abs={abs}, rel={rel})", yn[i], yr[i]);
            }
            if t == 4 {
                let t_ref = median_us(&g, || {
                    g.launch(g.kernel(k_ref).unwrap(), ((rows as u32).div_ceil(4), 1, 1), 128, 0, &args_ref).unwrap();
                });
                let t_new = median_us(&g, || {
                    g.launch(g.kernel(k_new).unwrap(), (rows as u32, 1, 1), 128, 0, &args_new).unwrap();
                });
                eprintln!(
                    "Q6 {what} ({rows}x{k}) T=4 (x40L): {k_ref} {:.2} us ({:.2} ms) -> {k_new} {:.2} us ({:.2} ms) | max_abs={max_abs:.2e} max_rel={max_rel:.2e}",
                    t_ref, t_ref * 0.04, t_new, t_new * 0.04
                );
            }
        }
    }

    // 2. gemv_q8r_sk4, gemv_f32_sk4, gemv_bf16_sk4, gemv_f16_sk4 vs gemv_*_sk (BIT-EXACT)
    let (rows, k) = (512usize, 5120usize);
    let x = rand_f32(&mut seed, 4 * k, 1.0);
    let d_x = g.upload(&x).unwrap();
    let d_yr = g.alloc(4 * rows * 4).unwrap();
    let d_yn = g.alloc(4 * rows * 4).unwrap();

    // Q8R
    let qs: Vec<i8> = (0..rows * k).map(|_| ((lcg(&mut seed) % 200) as i32 - 100) as i8).collect();
    let qd: Vec<u16> = (0..rows * k / 32)
        .map(|_| half::f16::from_f32((lcg(&mut seed) % 500) as f32 * 1e-4).to_bits())
        .collect();
    let (d_qs, d_qd) = (g.upload(&qs).unwrap(), g.upload(&qd).unwrap());
    for t in [2usize, 3, 4] {
        g.launch(g.kernel("gemv_q8r_sk").unwrap(), (rows as u32, 1, 1), 128, 0, &[
            Arg::P(d_qs.ptr), Arg::P(d_x.ptr), Arg::P(d_yr.ptr),
            Arg::I(rows as i32), Arg::I(k as i32), Arg::I(t as i32), Arg::I(k as i32), Arg::I(rows as i32), Arg::P(d_qd.ptr),
        ]).unwrap();
        g.launch(g.kernel("gemv_q8r_sk4").unwrap(), (rows as u32, 1, 1), 128, 0, &[
            Arg::P(d_qs.ptr), Arg::P(d_x.ptr), Arg::P(d_yn.ptr),
            Arg::I(rows as i32), Arg::I(k as i32), Arg::I(t as i32), Arg::I(k as i32), Arg::I(rows as i32), Arg::P(d_qd.ptr),
        ]).unwrap();
        let yr: Vec<f32> = g.download(d_yr.ptr, t * rows).unwrap();
        let yn: Vec<f32> = g.download(d_yn.ptr, t * rows).unwrap();
        for i in 0..t * rows {
            assert_eq!(yn[i].to_bits(), yr[i].to_bits(), "gemv_q8r_sk4 T={t} idx={i}");
        }
    }

    // F32 / F16 / BF16
    let wf32 = rand_f32(&mut seed, rows * k, 0.2);
    let wf16: Vec<u16> = wf32.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
    let wbf16: Vec<u16> = wf32.iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
    let d_wf32 = g.upload(&wf32).unwrap();
    let d_wf16 = g.upload(&wf16).unwrap();
    let d_wbf16 = g.upload(&wbf16).unwrap();
    for (base, ptr) in [("f32", d_wf32.ptr), ("f16", d_wf16.ptr), ("bf16", d_wbf16.ptr)] {
        for t in [2usize, 4] {
            g.launch(g.kernel(&format!("gemv_{base}_sk")).unwrap(), (rows as u32, 1, 1), 128, 0, &[
                Arg::P(ptr), Arg::P(d_x.ptr), Arg::P(d_yr.ptr),
                Arg::I(rows as i32), Arg::I(k as i32), Arg::I(t as i32), Arg::I(k as i32), Arg::I(rows as i32),
            ]).unwrap();
            g.launch(g.kernel(&format!("gemv_{base}_sk4")).unwrap(), (rows as u32, 1, 1), 128, 0, &[
                Arg::P(ptr), Arg::P(d_x.ptr), Arg::P(d_yn.ptr),
                Arg::I(rows as i32), Arg::I(k as i32), Arg::I(t as i32), Arg::I(k as i32), Arg::I(rows as i32),
            ]).unwrap();
            let yr: Vec<f32> = g.download(d_yr.ptr, t * rows).unwrap();
            let yn: Vec<f32> = g.download(d_yn.ptr, t * rows).unwrap();
            for i in 0..t * rows {
                assert_eq!(yn[i].to_bits(), yr[i].to_bits(), "gemv_{base}_sk4 T={t} idx={i}");
            }
        }
    }

    // 3. rope_pos multi-block (gy = 8) vs single-block (gy = 1) (BIT-EXACT)
    let (nh, hd, rd) = (64usize, 512usize, 64usize);
    let q0 = rand_f32(&mut seed, 4 * nh * hd, 1.0);
    let freqs: Vec<f32> = (0..rd / 2)
        .map(|i| 1.0f32 / 10000.0f32.powf((2 * i) as f32 / rd as f32))
        .collect();
    let d_fr = g.upload(&freqs).unwrap();
    let d_pos = g.upload(&[11i32, 2048, 24000, 99999]).unwrap();
    let d_qr = g.alloc(4 * nh * hd * 4).unwrap();
    let d_qn = g.alloc(4 * nh * hd * 4).unwrap();
    for inv in [0i32, 1i32] {
        g.htod_sync(d_qr.ptr, &q0).unwrap();
        g.htod_sync(d_qn.ptr, &q0).unwrap();
        g.launch(g.kernel("rope_pos").unwrap(), (4, 1, 1), 256, 0, &[
            Arg::P(d_qr.ptr), Arg::P(d_fr.ptr), Arg::I(nh as i32), Arg::I(hd as i32),
            Arg::I(rd as i32), Arg::I((nh * hd) as i32), Arg::P(d_pos.ptr), Arg::I(inv),
        ]).unwrap();
        g.launch(g.kernel("rope_pos").unwrap(), (4, 8, 1), 256, 0, &[
            Arg::P(d_qn.ptr), Arg::P(d_fr.ptr), Arg::I(nh as i32), Arg::I(hd as i32),
            Arg::I(rd as i32), Arg::I((nh * hd) as i32), Arg::P(d_pos.ptr), Arg::I(inv),
        ]).unwrap();
        let qr: Vec<f32> = g.download(d_qr.ptr, 4 * nh * hd).unwrap();
        let qn: Vec<f32> = g.download(d_qn.ptr, 4 * nh * hd).unwrap();
        for i in 0..4 * nh * hd {
            assert_eq!(qn[i].to_bits(), qr[i].to_bits(), "rope_pos inv={inv} idx={i}");
        }
    }
    eprintln!("PASS: smalln_q6_sk_and_plain_sk4_and_rope_parity");
}
