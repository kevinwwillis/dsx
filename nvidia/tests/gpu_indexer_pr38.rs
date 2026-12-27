#![cfg(feature = "cuda")]
//! PR #38 decode indexer parity & microbench (BF16 WMMA + compact candidates + fused maxima + vec loads)
//! plus BF16 router (`gemv_bf16_sk1` vs `gemv_bf16_sk4`) parity & microbench.
use dsx::gpu::*;
use dsx::topk::{CHUNK, Rows, TopK};

fn time_gpu<F: FnMut() -> anyhow::Result<()>>(g: &Gpu, warmup: usize, iters: usize, mut f: F) -> anyhow::Result<f64> {
    let ev0 = g.timed_event()?;
    let ev1 = g.timed_event()?;
    for _ in 0..warmup {
        f()?;
    }
    g.sync()?;
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        g.record(ev0, false)?;
        f()?;
        g.record(ev1, false)?;
        g.sync()?;
        samples.push(g.elapsed_ms(ev0, ev1)? as f64 * 1000.0); // microseconds
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    Ok(samples[samples.len() / 2])
}

#[test]
fn decode_indexer_compact_and_vec_parity() -> anyhow::Result<()> {
    let g = Gpu::new(0)?;
    let tk = TopK::new(&g)?;
    let mut seed = 927u64;
    let mut rand = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % 20001) as f32 / 10000. - 1.
    };
    let k = g.upload(&(0..262144 * 128).map(|_| half::bf16::from_f32(rand())).collect::<Vec<_>>())?;
    let q = g.upload(&(0..4096).map(|_| rand()).collect::<Vec<_>>())?;
    let ids = g.alloc(2048 * 4)?;
    let pairs = g.alloc(CHUNK * 8)?;
    let pos = g.alloc(512 * 4)?;
    for (n, hide, tied) in [
        (8192usize, 0, false), (16384, 0, false), (16385, 0, false), (32768, 0, false),
        (32771, 11, false), (65536, 0, false), (131072, 0, false), (131073, 0, false),
        (262144, 0, false), (32769, 0, true), (131073, 6000, true), (262143, 262139, true),
    ] {
        let w = g.upload(&(0..32).map(|_| if tied { 0. } else { rand() }).collect::<Vec<_>>())?;
        let vis = g.upload(&[(n - hide) as i32])?;
        let score = g.alloc(n * 4)?;
        let dense = g.alloc(n * 4)?;
        let nb = n.div_ceil(8);
        let mask = g.alloc(nb)?;
        let tmp = g.alloc(TopK::blocks_scratch(n, 8, 2048, 1).max(TopK::topk_scratch(n, 512, 1)).max(8))?;
        let rows = Rows { scores: score.ptr, lds: n, rows: 1, ns: 0, n_max: n };
        g.launch(
            g.kernel("indexer_score")?, (nb as u32, 1, 1), 256, 0,
            &[Arg::P(q.ptr), Arg::P(k.ptr), Arg::P(w.ptr), Arg::P(score.ptr), Arg::P(vis.ptr), Arg::I(n as i32), Arg::I(32), Arg::I(128)],
        )?;
        g.launch(
            g.kernel("indexer_score_vec")?, (nb as u32, 1, 1), 256, 0,
            &[Arg::P(q.ptr), Arg::P(k.ptr), Arg::P(w.ptr), Arg::P(dense.ptr), Arg::P(vis.ptr), Arg::I(n as i32), Arg::I(32), Arg::I(128)],
        )?;
        assert_eq!(g.download::<u32>(score.ptr, n)?, g.download::<u32>(dense.ptr, n)?, "scores n={n}");
        tk.blocks(&g, &rows, 8, 2048, mask.ptr, nb, tmp.ptr)?;
        tk.topk(&g, &rows, 512, mask.ptr, nb, 8, pos.ptr, 512, tmp.ptr)?;
        let reference = g.download::<i32>(pos.ptr, 512)?;
        tk.block_ids(&g, &rows, ids.ptr, tmp.ptr)?;
        let kept: Vec<_> = g.download::<u8>(mask.ptr, nb)?.into_iter().enumerate().filter_map(|(i, b)| (b != 0).then_some(i as i32)).collect();
        let selected: Vec<_> = g.download::<i32>(ids.ptr, 2048)?.into_iter().filter(|&i| i != -1).collect();
        assert_eq!(kept, selected, "block IDs n={n}");
        for kernel in ["indexer_compact", "indexer_compact_vec"] {
            g.launch(
                g.kernel(kernel)?, (2048, 1, 1), 256, 0,
                &[Arg::P(q.ptr), Arg::P(k.ptr), Arg::P(w.ptr), Arg::P(pairs.ptr), Arg::P(vis.ptr), Arg::I(n as i32), Arg::P(ids.ptr)],
            )?;
            tk.packed_positions(&g, pairs.ptr, 512, pos.ptr)?;
            assert_eq!(reference, g.download::<i32>(pos.ptr, 512)?, "{kernel} positions n={n}");
        }
    }
    Ok(())
}

#[test]
fn decode_indexer_bf16_and_fused_compact_parity() -> anyhow::Result<()> {
    let g = Gpu::new(0)?;
    if g.is_pre_sm80() {
        eprintln!("skipping BF16 WMMA parity on pre-SM80 GPU");
        return Ok(());
    }
    let tk = TopK::new(&g)?;
    let mut seed = 927u64;
    let mut rand = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % 20001) as f32 / 10000. - 1.
    };
    let size = 262144 * 128;
    let raw = g.upload(&(0..size).map(|_| rand()).collect::<Vec<_>>())?;
    let k = g.alloc(size * 2)?;
    let q = g.upload(&(0..4096).map(|_| rand()).collect::<Vec<_>>())?;
    for (ptr, len) in [(raw.ptr, size), (q.ptr, 4096)] {
        g.launch(g.kernel("fake_fp4")?, ((len / 256) as u32, 1, 1), 256, 0, &[Arg::P(ptr), Arg::I(len as i32), Arg::I(32), Arg::I(0)])?;
    }
    g.launch(g.kernel("store_bf16")?, ((size / 256) as u32, 1, 1), 256, 0, &[Arg::P(raw.ptr), Arg::P(k.ptr), Arg::I(size as i32)])?;
    let pos = g.alloc(512 * 4)?;
    let ids = g.alloc(2048 * 4)?;
    let pairs = g.alloc(CHUNK * 8)?;
    for (n, hide, tied) in [
        (15usize, 0, false), (16, 1, false), (63, 0, false), (8192, 0, false), (32768, 0, false), (32769, 0, false),
        (32776, 8, false), (32779, 4, false), (32783, 0, false), (32831, 11, false), (65536, 0, false), (131071, 0, false),
        (131072, 0, false), (131073, 6000, true), (262143, 262139, true), (262144, 0, false),
    ] {
        let w = g.upload(&(0..32).map(|_| if tied { 0. } else { rand() }).collect::<Vec<_>>())?;
        let vis = g.upload(&[(n - hide) as i32])?;
        let score = g.alloc(n * 4)?;
        let nb = n.div_ceil(8);
        let mask = g.alloc(nb)?;
        let tmp = g.alloc(TopK::blocks_scratch(n, 8, 2048, 1).max(TopK::topk_scratch(n, 512, 1)).max(8))?;
        let rows = Rows { scores: score.ptr, lds: n, rows: 1, ns: 0, n_max: n };
        let mut expected = None;
        for path in 0..3 {
            let tc = path != 0;
            let fused = tc && nb > 4096;
            let mut args = vec![Arg::P(q.ptr), Arg::P(k.ptr), Arg::P(w.ptr), Arg::P(score.ptr), Arg::P(vis.ptr), Arg::I(n as i32)];
            if tc {
                args.push(Arg::P(if fused { tmp.ptr } else { 0 }));
                let (kernel, blocks) = if path == 2 {
                    ("indexer_score_bf16_parallel", (n & !15).div_ceil(64) + usize::from(n % 16 != 0))
                } else {
                    ("indexer_score_bf16", n.div_ceil(64))
                };
                g.launch(g.kernel(kernel)?, (blocks as u32, 1, 1), 128, 0, &args)?;
            } else {
                args.extend([Arg::I(32), Arg::I(128)]);
                g.launch(g.kernel("indexer_score")?, (nb as u32, 1, 1), 256, 0, &args)?;
            }
            if fused {
                tk.blocks_from_maxima(&g, &rows, 8, 2048, mask.ptr, nb, tmp.ptr)?;
            } else {
                tk.blocks(&g, &rows, 8, 2048, mask.ptr, nb, tmp.ptr)?;
            }
            tk.topk(&g, &rows, 512, 0, nb, 8, pos.ptr, 512, tmp.ptr)?;
            let result = (g.download::<u32>(score.ptr, n)?, g.download::<u8>(mask.ptr, nb)?, g.download::<i32>(pos.ptr, 512)?);
            if let Some(reference) = &expected {
                assert!(&result == reference, "path={path} scores, mask or Top-K differ at length {n}");
            } else {
                expected = Some(result);
            }
            // Also verify the combined BF16 fused maxima -> block_ids_from_maxima -> indexer_compact_vec path!
            if fused && n > CHUNK {
                let kernel = if path == 2 { "indexer_score_bf16_parallel" } else { "indexer_score_bf16" };
                let blocks = if path == 2 { (n & !15).div_ceil(64) + usize::from(n % 16 != 0) } else { n.div_ceil(64) };
                g.launch(g.kernel(kernel)?, (blocks as u32, 1, 1), 128, 0, &[
                    Arg::P(q.ptr), Arg::P(k.ptr), Arg::P(w.ptr), Arg::P(score.ptr), Arg::P(vis.ptr), Arg::I(n as i32), Arg::P(tmp.ptr),
                ])?;
                tk.block_ids_from_maxima(&g, &rows, ids.ptr, tmp.ptr)?;
                let kept: Vec<_> = expected.as_ref().unwrap().1.iter().enumerate().filter_map(|(i, &b)| (b != 0).then_some(i as i32)).collect();
                let selected: Vec<_> = g.download::<i32>(ids.ptr, 2048)?.into_iter().filter(|&i| i != -1).collect();
                assert_eq!(kept, selected, "fused block_ids_from_maxima mismatch at n={n} path={path}");
                // Check later-layer compact top-512 vs masked reference
                tk.topk(&g, &rows, 512, mask.ptr, nb, 8, pos.ptr, 512, tmp.ptr)?;
                let masked_ref = g.download::<i32>(pos.ptr, 512)?;
                g.launch(
                    g.kernel("indexer_compact_vec")?, (2048, 1, 1), 256, 0,
                    &[Arg::P(q.ptr), Arg::P(k.ptr), Arg::P(w.ptr), Arg::P(pairs.ptr), Arg::P(vis.ptr), Arg::I(n as i32), Arg::P(ids.ptr)],
                )?;
                tk.packed_positions(&g, pairs.ptr, 512, pos.ptr)?;
                assert_eq!(masked_ref, g.download::<i32>(pos.ptr, 512)?, "fused->compact top-512 mismatch at n={n} path={path}");
            }
            g.htod_sync(score.ptr, &vec![f32::NAN; n])?;
            g.htod_sync(mask.ptr, &vec![2u8; nb])?;
            g.htod_sync(pos.ptr, &[-1i32; 512])?;
        }
    }
    Ok(())
}

#[test]
fn decode_indexer_and_router_microbench() -> anyhow::Result<()> {
    let g = Gpu::new(0)?;
    let tk = TopK::new(&g)?;
    let mut seed = 1337u64;
    let mut rand = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % 20001) as f32 / 10000. - 1.
    };
    let max_n = 262144usize;
    let size = max_n * 128;
    let raw = g.upload(&(0..size).map(|_| rand()).collect::<Vec<_>>())?;
    let k = g.alloc(size * 2)?;
    let q = g.upload(&(0..4096).map(|_| rand()).collect::<Vec<_>>())?;
    for (ptr, len) in [(raw.ptr, size), (q.ptr, 4096)] {
        g.launch(g.kernel("fake_fp4")?, ((len / 256) as u32, 1, 1), 256, 0, &[Arg::P(ptr), Arg::I(len as i32), Arg::I(32), Arg::I(0)])?;
    }
    g.launch(g.kernel("store_bf16")?, ((size / 256) as u32, 1, 1), 256, 0, &[Arg::P(raw.ptr), Arg::P(k.ptr), Arg::I(size as i32)])?;
    let w = g.upload(&(0..32).map(|_| rand()).collect::<Vec<_>>())?;
    let score = g.alloc(max_n * 4)?;
    let mask = g.alloc(max_n / 8 + 16)?;
    let ids = g.alloc(2048 * 4)?;
    let pairs = g.alloc(CHUNK * 8)?;
    let pos = g.alloc(512 * 4)?;
    let tmp = g.alloc(TopK::blocks_scratch(max_n, 8, 2048, 1).max(TopK::topk_scratch(max_n, 512, 1)).max(8))?;

    let k_base = g.kernel("indexer_score")?;
    let k_vec = g.kernel("indexer_score_vec")?;
    let k_bf16 = g.kernel("indexer_score_bf16")?;
    let k_bf16_par = g.kernel("indexer_score_bf16_parallel")?;
    let k_cmp_vec = g.kernel("indexer_compact_vec")?;

    eprintln!("\n=== Decode Indexer Microbench on {} ===", g.name);
    for n in [32768usize, 131072, 131079, 262144] {
        let vis = g.upload(&[n as i32])?;
        let nb = n.div_ceil(8);
        let rows = Rows { scores: score.ptr, lds: n, rows: 1, ns: 0, n_max: n };
        let fused = nb > 4096;

        let t_base_score = time_gpu(&g, 5, 25, || {
            g.launch(k_base, (nb as u32, 1, 1), 256, 0, &[Arg::P(q.ptr), Arg::P(k.ptr), Arg::P(w.ptr), Arg::P(score.ptr), Arg::P(vis.ptr), Arg::I(n as i32), Arg::I(32), Arg::I(128)])
        })?;
        let t_vec_score = time_gpu(&g, 5, 25, || {
            g.launch(k_vec, (nb as u32, 1, 1), 256, 0, &[Arg::P(q.ptr), Arg::P(k.ptr), Arg::P(w.ptr), Arg::P(score.ptr), Arg::P(vis.ptr), Arg::I(n as i32), Arg::I(32), Arg::I(128)])
        })?;
        let t_bf16_score = time_gpu(&g, 5, 25, || {
            g.launch(k_bf16, (n.div_ceil(64) as u32, 1, 1), 128, 0, &[Arg::P(q.ptr), Arg::P(k.ptr), Arg::P(w.ptr), Arg::P(score.ptr), Arg::P(vis.ptr), Arg::I(n as i32), Arg::P(if fused { tmp.ptr } else { 0 })])
        })?;
        let par_blocks = (n & !15).div_ceil(64) + usize::from(n % 16 != 0);
        let t_bf16_par = time_gpu(&g, 5, 25, || {
            g.launch(k_bf16_par, (par_blocks as u32, 1, 1), 128, 0, &[Arg::P(q.ptr), Arg::P(k.ptr), Arg::P(w.ptr), Arg::P(score.ptr), Arg::P(vis.ptr), Arg::I(n as i32), Arg::P(if fused { tmp.ptr } else { 0 })])
        })?;
        // Full cand_layer pipeline: base vs BF16+fused+block_ids
        let t_cand_base = time_gpu(&g, 5, 25, || {
            g.launch(k_base, (nb as u32, 1, 1), 256, 0, &[Arg::P(q.ptr), Arg::P(k.ptr), Arg::P(w.ptr), Arg::P(score.ptr), Arg::P(vis.ptr), Arg::I(n as i32), Arg::I(32), Arg::I(128)])?;
            tk.blocks(&g, &rows, 8, 2048, mask.ptr, nb, tmp.ptr)?;
            tk.topk(&g, &rows, 512, 0, nb, 8, pos.ptr, 512, tmp.ptr)
        })?;
        let t_cand_pr38 = time_gpu(&g, 5, 25, || {
            g.launch(k_bf16, (n.div_ceil(64) as u32, 1, 1), 128, 0, &[Arg::P(q.ptr), Arg::P(k.ptr), Arg::P(w.ptr), Arg::P(score.ptr), Arg::P(vis.ptr), Arg::I(n as i32), Arg::P(if fused { tmp.ptr } else { 0 })])?;
            if fused {
                tk.block_ids_from_maxima(&g, &rows, ids.ptr, tmp.ptr)?;
            } else {
                tk.block_ids(&g, &rows, ids.ptr, tmp.ptr)?;
            }
            tk.topk(&g, &rows, 512, 0, nb, 8, pos.ptr, 512, tmp.ptr)
        })?;
        // Later layer pipeline: base masked vs compact_vec
        let t_post_base = time_gpu(&g, 5, 25, || {
            g.launch(k_base, (nb as u32, 1, 1), 256, 0, &[Arg::P(q.ptr), Arg::P(k.ptr), Arg::P(w.ptr), Arg::P(score.ptr), Arg::P(vis.ptr), Arg::I(n as i32), Arg::I(32), Arg::I(128)])?;
            tk.topk(&g, &rows, 512, mask.ptr, nb, 8, pos.ptr, 512, tmp.ptr)
        })?;
        let t_post_compact = time_gpu(&g, 5, 25, || {
            g.launch(k_cmp_vec, (2048, 1, 1), 256, 0, &[Arg::P(q.ptr), Arg::P(k.ptr), Arg::P(w.ptr), Arg::P(pairs.ptr), Arg::P(vis.ptr), Arg::I(n as i32), Arg::P(ids.ptr)])?;
            tk.packed_positions(&g, pairs.ptr, 512, pos.ptr)
        })?;
        eprintln!(
            "n={n:<6} | score: base={t_base_score:6.1}us vec={t_vec_score:6.1}us bf16={t_bf16_score:6.1}us bf16_par={t_bf16_par:6.1}us ({:.2}x) | cand_L: base={t_cand_base:6.1}us pr38={t_cand_pr38:6.1}us ({:.2}x) | post_L: base={t_post_base:6.1}us compact_vec={t_post_compact:6.1}us ({:.2}x)",
            t_base_score / t_bf16_par,
            t_cand_base / t_cand_pr38,
            t_post_base / t_post_compact,
        );
    }
    Ok(())
}

#[test]
fn prefill_reuse_inplace_and_vmm_reclaim_parity() -> anyhow::Result<()> {
    let g = Gpu::new(0)?;
    let mut seed = 4242u64;
    let mut rand = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % 20001) as f32 / 10000. - 1.
    };

    // 1. fake_fp8_copy in-place (src == dst, used when DSX_PREFILL_REUSE_BUFFERS=1 aliases Engram input & tmp)
    let n = 16384usize;
    let src_host: Vec<f32> = (0..n).map(|_| rand() * 3.0).collect();
    let src = g.upload(&src_host)?;
    let dst = g.alloc(n * 4)?;
    let inplace = g.upload(&src_host)?;
    let fp8 = g.kernel("fake_fp8_copy")?;
    g.launch(fp8, (((n / 32) as u32).div_ceil(8), 1, 1), 256, 0, &[Arg::P(src.ptr), Arg::P(dst.ptr), Arg::I(n as i32)])?;
    g.launch(fp8, (((n / 32) as u32).div_ceil(8), 1, 1), 256, 0, &[Arg::P(inplace.ptr), Arg::P(inplace.ptr), Arg::I(n as i32)])?;
    assert_eq!(g.download::<u32>(dst.ptr, n)?, g.download::<u32>(inplace.ptr, n)?, "fake_fp8_copy in-place mismatch");

    // 2. SparseAttnTc in-place (q == o, used when DSX_PREFILL_REUSE_BUFFERS=1 frees pb.o)
    let (t, h, hd, w, k) = (16usize, 64usize, 512usize, 128usize, 64usize);
    let q_host: Vec<f32> = (0..t * h * hd).map(|_| rand()).collect();
    let win = g.upload(&(0..w * hd).map(|_| half::bf16::from_f32(rand())).collect::<Vec<_>>())?;
    let comp = g.upload(&(0..k * hd).map(|_| half::bf16::from_f32(rand())).collect::<Vec<_>>())?;
    let win_idx = g.upload(&(0..t * w).map(|i| (i % w) as i32).collect::<Vec<_>>())?;
    let comp_idx = g.upload(&(0..t * k).map(|i| (i % k) as i32).collect::<Vec<_>>())?;
    let sinks = g.upload(&(0..h).map(|_| rand()).collect::<Vec<_>>())?;
    let q_ref = g.upload(&q_host)?;
    let o_ref = g.alloc(t * h * hd * 4)?;
    let q_inplace = g.upload(&q_host)?;
    let tc = dsx::attn::SparseAttnTc::new(&g)?;
    tc.launch(&g, q_ref.ptr, win.ptr, win_idx.ptr, w, comp.ptr, comp_idx.ptr, k, sinks.ptr, o_ref.ptr, t, h, hd)?;
    tc.launch(&g, q_inplace.ptr, win.ptr, win_idx.ptr, w, comp.ptr, comp_idx.ptr, k, sinks.ptr, q_inplace.ptr, t, h, hd)?;
    assert_eq!(g.download::<u32>(o_ref.ptr, t * h * hd)?, g.download::<u32>(q_inplace.ptr, t * h * hd)?, "SparseAttnTc in-place (q==o) mismatch");

    // 3. CUDA VMM chunk unmap -> temporary PrefillBufs-style alloc -> drop -> remap round-trip
    let chunk = 64 << 20; // 64 MiB
    let mut vm = g.alloc_chunked(chunk * 3, chunk)?;
    assert_eq!((vm.chunks(), vm.mapped()), (3, 3));
    let (free_before, _) = g.mem_info()?;
    vm.unmap(1)?;
    vm.unmap(2)?;
    assert_eq!(vm.mapped(), 1);
    let (free_after_unmap, _) = g.mem_info()?;
    assert!(free_after_unmap >= free_before + chunk, "VMM unmap must return physical VRAM to CUDA");
    let transient = g.alloc(chunk * 2)?;
    g.ctx_sync()?;
    drop(transient);
    vm.map(1)?;
    vm.map(2)?;
    assert_eq!(vm.mapped(), 3);
    Ok(())
}
