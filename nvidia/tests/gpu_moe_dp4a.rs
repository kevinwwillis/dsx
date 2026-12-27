#![cfg(feature = "cuda")]
//! Synthetic resident picks at the 1214 dimensions. Run with --nocapture for timings.
use dsx::experts::{ExpCfg, GpuExperts, KS, RawExpert};
use dsx::gguf::GType;
use dsx::gpu::Gpu;
use dsx::handoff::{AUX_ROUTE, Xch, aux_flag, aux_pkt, aux_y};

const DIM: usize = 5120;
const INTER: usize = 2304;
const K: usize = 6;

fn random(seed: &mut u64) -> u32 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed as u32
}

fn weights(t: GType, seed: &mut u64) -> Vec<u8> {
    let (width, bytes) = t.block();
    let mut data = vec![0; DIM * INTER / width * bytes];
    for block in data.chunks_exact_mut(bytes) {
        let scale = (1.0 + (random(seed) % 100) as f32 * 0.01) * 0.003;
        block[..2].copy_from_slice(&half::f16::from_f32(scale).to_le_bytes());
        for byte in &mut block[2..] {
            *byte = random(seed) as u8;
        }
    }
    data
}

fn run(g: &Gpu, store: &GpuExperts, layer: usize) {
    store.run_device_fast(g, layer, store.sel.ptr, store.wts.ptr, K, 1, store.x.ptr, store.out.ptr).unwrap();
}

// Alternate methods, then report median CUDA event time per four-launch call.
fn times(g: &Gpu, store: &mut GpuExperts, layer: usize) -> [f32; 2] {
    let (start, stop) = (g.timed_event().unwrap(), g.timed_event().unwrap());
    let mut samples = [[0f32; 9]; 2];
    for round in 0..10 {
        for mode in [round % 2, 1 - round % 2] {
            store.set_moe_dp4a(mode == 1);
            g.record(start, false).unwrap();
            for _ in 0..100 {
                run(g, store, layer);
            }
            g.record(stop, false).unwrap();
            g.event_sync(stop).unwrap();
            if round > 0 {
                samples[mode][round - 1] = 10.0 * g.elapsed_ms(start, stop).unwrap();
            }
        }
    }
    samples.map(|mut v| {
        v.sort_by(f32::total_cmp);
        v[4]
    })
}

#[test]
fn parity_and_bandwidth() {
    assert_eq!(KS, 2, "the T=1 specialization requires the standard KS");
    let g = Gpu::new(0).unwrap();
    println!("{} sm_{}", g.name, g.arch);
    let mut seed = 0x1234_5678_9abc_def0;
    let cfg = ExpCfg { n_layers: 2, n_experts: 12, inter: INTER, dim: DIM, lim: 10.0, rot: 0 };
    let mut mats = Vec::new();
    for dn in [GType::Iq1S, GType::Iq2Xxs] {
        for _ in 0..K {
            mats.push((dn, weights(GType::Iq1S, &mut seed), weights(GType::Iq1S, &mut seed), weights(dn, &mut seed)));
        }
    }
    let items: Vec<_> = mats.iter().enumerate().map(|(i, (dn, gate, up, down))| {
        ((i / K, i % K), RawExpert { gu: GType::Iq1S, dn: *dn, gate, up, down })
    }).collect();
    let mut store = GpuExperts::build(&g, cfg, &items, true).unwrap();
    let x: Vec<f32> = (0..DIM).map(|_| (random(&mut seed) % 2001) as f32 * 0.001 - 1.0).collect();
    g.htod_sync(store.x.ptr, &x).unwrap();
    g.htod_sync(store.wts.ptr, &[0.11f32, 0.27, 0.18, 0.32, 0.07, 0.05]).unwrap();
    for layer in 0..2 {
        let (dn, gate, up, down) = &mats[layer * K];
        for n in [0, 1, 2, 4, 6] {
            // Keep top-k fixed, interleave missing picks with the resident set.
            let sel = [3, 0, 5, 2, 1, 4].map(|e| if e < n { e } else { e + K } as i32);
            g.htod_sync(store.sel.ptr, &sel).unwrap();
            let [old, new] = [false, true].map(|enabled| {
                store.set_moe_dp4a(enabled);
                run(&g, &store, layer);
                g.download::<f32>(store.out.ptr, DIM).unwrap()
            });
            let mut max_abs = 0f32;
            let mut max_rel = 0f32;
            let mut mismatches = 0;
            for (&a, &b) in old.iter().zip(&new) {
                assert!(a.is_finite() && b.is_finite());
                max_abs = max_abs.max((a - b).abs());
                max_rel = max_rel.max((a - b).abs() / a.abs().max(f32::MIN_POSITIVE));
                mismatches += usize::from(a.to_bits() != b.to_bits());
            }
            println!("{dn:?} n={n} mismatches={mismatches} max_abs={max_abs:e} max_rel={max_rel:e}");
            assert_eq!(mismatches, 0);
            assert_eq!(old.iter().any(|&v| v != 0.0), n != 0);
            if n > 0 {
                let bytes = (n * (gate.len() + up.len() + down.len())) as f32;
                let [a, b] = times(&g, &mut store, layer);
                println!("{dn:?} n={n} legacy={a:.2} us {:.2} GB/s dp4a={b:.2} us {:.2} GB/s speedup={:.3}x",
                         bytes / (a * 1e3), bytes / (b * 1e3), a / b);
            }
        }
    }
    // Also verify Hadamard-rotated experts (rot bits set for both layers) stay bit-exact.
    let cfg_rot = ExpCfg { rot: 0b11, ..cfg };
    let mut store_rot = GpuExperts::build(&g, cfg_rot, &items, true).unwrap();
    g.htod_sync(store_rot.x.ptr, &x).unwrap();
    g.htod_sync(store_rot.wts.ptr, &[0.11f32, 0.27, 0.18, 0.32, 0.07, 0.05]).unwrap();
    for layer in 0..2 {
        let (dn, _, _, _) = &mats[layer * K];
        for n in [0, 1, 2, 4, 6] {
            let sel = [3, 0, 5, 2, 1, 4].map(|e| if e < n { e } else { e + K } as i32);
            g.htod_sync(store_rot.sel.ptr, &sel).unwrap();
            let [old, new] = [false, true].map(|enabled| {
                store_rot.set_moe_dp4a(enabled);
                run(&g, &store_rot, layer);
                g.download::<f32>(store_rot.out.ptr, DIM).unwrap()
            });
            let mut mismatches = 0;
            for (&a, &b) in old.iter().zip(&new) {
                assert!(a.is_finite() && b.is_finite());
                mismatches += usize::from(a.to_bits() != b.to_bits());
            }
            println!("{dn:?} rot=1 n={n} mismatches={mismatches}");
            assert_eq!(mismatches, 0);
        }
    }
}

#[test]
fn aux_fast_direct_writeback_parity_and_timing() {
    assert_eq!(KS, 2, "the T=1 specialization requires the standard KS");
    let g = Gpu::new(0).unwrap();
    let mut seed = 0xfeed_face_cafe_beef;
    let mut mats = Vec::new();
    for dn in [GType::Iq1S, GType::Iq2Xxs] {
        for _ in 0..K {
            mats.push((dn, weights(GType::Iq1S, &mut seed), weights(GType::Iq1S, &mut seed), weights(dn, &mut seed)));
        }
    }
    let items: Vec<_> = mats.iter().enumerate().map(|(i, (dn, gate, up, down))| {
        ((i / K, i % K), RawExpert { gu: GType::Iq1S, dn: *dn, gate, up, down })
    }).collect();
    let x: Vec<f32> = (0..DIM).map(|_| (random(&mut seed) % 2001) as f32 * 0.001 - 1.0).collect();
    let wts = [0.11f32, 0.27, 0.18, 0.32, 0.07, 0.05];
    let xch = Xch::new(DIM).unwrap();
    let xdev = xch.buf.dev_ptr(&g).unwrap();
    let pkt_dev = xdev + aux_pkt(DIM) as u64;
    let aux_route_dev = xdev + AUX_ROUTE as u64;
    let y_aux_dev = xdev + aux_y(0, DIM) as u64;
    let aux_done_dev = xdev + aux_flag(0) as u64;
    let mut seq = 1u32;

    for rot_mask in [0u64, 0b11u64] {
        let cfg = ExpCfg { n_layers: 2, n_experts: 12, inter: INTER, dim: DIM, lim: 10.0, rot: rot_mask };
        let store = GpuExperts::build(&g, cfg, &items, true).unwrap();
        g.htod_sync(store.x.ptr, &x).unwrap();
        g.htod_sync(store.wts.ptr, &wts).unwrap();
        for layer in 0..2 {
            let (dn, _, _, _) = &mats[layer * K];
            for n in [0, 1, 2, 4, 6] {
                let sel = [3, 0, 5, 2, 1, 4].map(|e| if e < n { e } else { e + K } as i32);
                g.htod_sync(store.sel.ptr, &sel).unwrap();
                // Legacy 4-DMA reference: write Xch.sel/wts/x, 3x HtoD, run_device, DtoH into Xch.y_aux
                unsafe {
                    std::ptr::copy_nonoverlapping(sel.as_ptr(), xch.at::<i32>(dsx::handoff::SEL), K);
                    std::ptr::copy_nonoverlapping(wts.as_ptr(), xch.at::<f32>(dsx::handoff::WTS), K);
                    std::ptr::copy_nonoverlapping(x.as_ptr(), xch.at::<f32>(dsx::handoff::X), DIM);
                }
                xch.y_aux(0, 1).fill(f32::NAN);
                g.htod(store.sel.ptr, xch.sel(K)).unwrap();
                g.htod(store.wts.ptr, xch.wts(K)).unwrap();
                g.htod(store.x.ptr, xch.x(1)).unwrap();
                store.run_device(&g, layer, store.sel.ptr, store.wts.ptr, K, store.x.ptr, store.out.ptr).unwrap();
                g.dtoh(xch.y_aux(0, 1), store.out.ptr).unwrap();
                g.sync().unwrap();
                let legacy_out = xch.y_aux(0, 1).to_vec();

                // Main GPU quant_act_pub -> Xch.aux_pkt + AUX_ROUTE signal + main out0 parity
                store.run_device_pub_aux(
                    &g, layer, store.sel.ptr, store.wts.ptr, K, store.x.ptr, store.out.ptr,
                    pkt_dev, aux_route_dev, seq,
                ).unwrap();
                let main_out = g.download::<f32>(store.out.ptr, DIM).unwrap();
                assert_eq!(xch.flag(AUX_ROUTE).load(std::sync::atomic::Ordering::Acquire), seq);
                let main_mismatches = legacy_out.iter().zip(&main_out).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                assert_eq!(main_mismatches, 0, "main quant_act_pub out0 mismatch {dn:?} rot={rot_mask} n={n}");

                // Option 2: zero-copy ld.global.cv.v4.u32 ingest + direct mapped Xch.y_aux writeback
                xch.y_aux(0, 1).fill(f32::NAN);
                g.wait_value(aux_route_dev, seq).unwrap();
                store.ingest_aux_pkt_zerocopy_t1(&g, layer, pkt_dev, K).unwrap();
                store.run_device_from_aux_pkt_t1(&g, layer, K, y_aux_dev).unwrap();
                g.write_value(aux_done_dev, seq).unwrap();
                g.sync().unwrap();
                assert_eq!(xch.flag(aux_flag(0)).load(std::sync::atomic::Ordering::Acquire), seq);
                let opt2_mismatches = legacy_out.iter().zip(xch.y_aux(0, 1)).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                assert_eq!(opt2_mismatches, 0, "opt2 zerocopy+direct_out mismatch {dn:?} rot={rot_mask} n={n}");

                // Option 1: single 5.5 KB HtoD + plan-only kernel + direct mapped Xch.y_aux writeback
                seq += 1;
                xch.y_aux(0, 1).fill(f32::NAN);
                store.ingest_aux_pkt_htod_t1(&g, layer, xch.aux_pkt_slice(), K).unwrap();
                store.run_device_from_aux_pkt_t1(&g, layer, K, y_aux_dev).unwrap();
                g.write_value(aux_done_dev, seq).unwrap();
                g.sync().unwrap();
                assert_eq!(xch.flag(aux_flag(0)).load(std::sync::atomic::Ordering::Acquire), seq);
                let opt1_mismatches = legacy_out.iter().zip(xch.y_aux(0, 1)).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                assert_eq!(opt1_mismatches, 0, "opt1 htod+direct_out mismatch {dn:?} rot={rot_mask} n={n}");
                println!("aux_fast {dn:?} rot={rot_mask} n={n}: main_mm={main_mismatches} opt1_mm={opt1_mismatches} opt2_mm={opt2_mismatches}");
                seq += 1;
            }
        }
        // Timing benchmark on rot=0, n=3 (typical aux share of 6 picks) for IQ1_S and IQ2_XXS
        if rot_mask == 0 {
            let sel = [0i32, 1, 2, 6, 7, 8];
            unsafe {
                std::ptr::copy_nonoverlapping(sel.as_ptr(), xch.at::<i32>(dsx::handoff::SEL), K);
                std::ptr::copy_nonoverlapping(wts.as_ptr(), xch.at::<f32>(dsx::handoff::WTS), K);
                std::ptr::copy_nonoverlapping(x.as_ptr(), xch.at::<f32>(dsx::handoff::X), DIM);
            }
            g.htod_sync(store.sel.ptr, &sel).unwrap();
            let (e0, e1, e2, e3) = (g.timed_event().unwrap(), g.timed_event().unwrap(), g.timed_event().unwrap(), g.timed_event().unwrap());
            for layer in 0..2 {
                let (dn, _, _, _) = &mats[layer * K];
                store.run_device_pub_aux(&g, layer, store.sel.ptr, store.wts.ptr, K, store.x.ptr, store.out.ptr, pkt_dev, aux_route_dev, seq).unwrap();
                g.sync().unwrap();
                let iters = 200;
                for (name, mode) in [("legacy_4dma", 0), ("opt1_htod_direct", 1), ("opt2_zerocopy_direct", 2)] {
                    // warmup
                    for _ in 0..20 {
                        match mode {
                            0 => {
                                g.htod(store.sel.ptr, xch.sel(K)).unwrap();
                                g.htod(store.wts.ptr, xch.wts(K)).unwrap();
                                g.htod(store.x.ptr, xch.x(1)).unwrap();
                                store.run_device(&g, layer, store.sel.ptr, store.wts.ptr, K, store.x.ptr, store.out.ptr).unwrap();
                                g.dtoh(xch.y_aux(0, 1), store.out.ptr).unwrap();
                            }
                            1 => {
                                store.ingest_aux_pkt_htod_t1(&g, layer, xch.aux_pkt_slice(), K).unwrap();
                                store.run_device_from_aux_pkt_t1(&g, layer, K, y_aux_dev).unwrap();
                            }
                            _ => {
                                store.ingest_aux_pkt_zerocopy_t1(&g, layer, pkt_dev, K).unwrap();
                                store.run_device_from_aux_pkt_t1(&g, layer, K, y_aux_dev).unwrap();
                            }
                        }
                    }
                    g.sync().unwrap();
                    let (mut t_in, mut t_exp, mut t_out) = (0.0f64, 0.0f64, 0.0f64);
                    for _ in 0..iters {
                        g.record(e0, false).unwrap();
                        match mode {
                            0 => {
                                g.htod(store.sel.ptr, xch.sel(K)).unwrap();
                                g.htod(store.wts.ptr, xch.wts(K)).unwrap();
                                g.htod(store.x.ptr, xch.x(1)).unwrap();
                            }
                            1 => store.ingest_aux_pkt_htod_t1(&g, layer, xch.aux_pkt_slice(), K).unwrap(),
                            _ => store.ingest_aux_pkt_zerocopy_t1(&g, layer, pkt_dev, K).unwrap(),
                        }
                        g.record(e1, false).unwrap();
                        if mode == 0 {
                            store.run_device(&g, layer, store.sel.ptr, store.wts.ptr, K, store.x.ptr, store.out.ptr).unwrap();
                        } else {
                            store.run_device_from_aux_pkt_t1(&g, layer, K, y_aux_dev).unwrap();
                        }
                        g.record(e2, false).unwrap();
                        if mode == 0 {
                            g.dtoh(xch.y_aux(0, 1), store.out.ptr).unwrap();
                        }
                        g.record(e3, false).unwrap();
                        g.event_sync(e3).unwrap();
                        t_in += g.elapsed_ms(e0, e1).unwrap() as f64 * 1e3;
                        t_exp += g.elapsed_ms(e1, e2).unwrap() as f64 * 1e3;
                        t_out += g.elapsed_ms(e2, e3).unwrap() as f64 * 1e3;
                    }
                    let d = iters as f64;
                    println!("bench {dn:?} n=3 {name:20}: in={:.2} us  exp={:.2} us  out={:.2} us  total={:.2} us  (40L={:.2} ms)",
                        t_in / d, t_exp / d, t_out / d, (t_in + t_exp + t_out) / d, (t_in + t_exp + t_out) / d * 0.04);
                }
                seq += 1;
            }
        }
    }
}
