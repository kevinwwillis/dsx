#![cfg(feature = "cuda")]
use anyhow::Result;
use dsx::gpu::{Arg, Gpu};
use dsx::topk::{Rows, TopK};

// Different FP32 reduction orders can move a score across the selection boundary.
// Compare each selector to its own scores, including lower-position tie breaking.
// This requires identical selections across kernels whenever the margin is safe.
fn top(scores: &[f32], k: usize) -> Vec<usize> {
    let mut ids: Vec<_> = (0..scores.len()).filter(|&i| scores[i] != f32::NEG_INFINITY).collect();
    if ids.len() > k {
        ids.select_nth_unstable_by(k, |&i, &j| scores[j].partial_cmp(&scores[i]).unwrap().then(i.cmp(&j)));
        ids.truncate(k);
        ids.sort_unstable();
    }
    ids
}

fn close(x: f32, y: f32) -> bool {
    // Unit-scale fake-FP4 fixtures, with an absolute allowance near cancellation.
    x.is_finite() && y.is_finite() && (x - y).abs() <= 1e-4 + 1e-5 * x.abs().max(y.abs())
}

fn check_pos(scores: &[f32], pos: &[i32]) {
    let mut expected: Vec<_> = top(scores, pos.len()).into_iter().map(|i| i as i32).collect();
    expected.resize(pos.len(), -1);
    assert_eq!(pos, expected);
}

#[test]
fn selection_boundary() {
    let a = [1.0, 1.000001, 0.0];
    let b = [1.000001, 1.0, 0.0];
    assert!(close(a[0], b[0]) && close(a[1], b[1]));
    assert!(!close(1.0, 1.1) && !close(0.0, f32::NAN));
    assert_ne!(top(&a, 1), top(&b, 1));
    assert_eq!(top(&a, 2), top(&b, 2));
    assert_eq!(top(&[0.0, -0.0, 0.0], 2), [0, 1]);
}

fn time(g: &Gpu, run: impl Fn() -> Result<()>) -> Result<f32> {
    let (a, b) = (g.owned_timed_event()?, g.owned_timed_event()?);
    run()?;
    g.record(a.raw(), false)?;
    for _ in 0..10 {
        run()?;
    }
    g.record(b.raw(), false)?;
    g.event_sync(b.raw())?;
    Ok(g.elapsed_ms(a.raw(), b.raw())? / 10.)
}

// Compare selections for the same mask. Every changed position must be
// within twice the observed score error of the scalar selection boundary.
fn agreement(reference: &[f32], scores: &[f32], pos: &[i32]) -> (usize, usize, f32) {
    check_pos(scores, pos);
    let scalar = top(reference, 512);
    let mut delta = 0f32;
    for (&a, &b) in reference.iter().zip(scores) {
        if a == f32::NEG_INFINITY {
            assert_eq!(a, b);
        } else {
            assert!(close(a, b), "scalar={a} wmma={b}");
            delta = delta.max((a - b).abs());
        }
    }
    let cutoff = scalar.iter().map(|&i| reference[i]).fold(f32::INFINITY, f32::min);
    let mut same = 0;
    for &i in pos.iter().filter(|&&x| x >= 0) {
        if scalar.binary_search(&(i as usize)).is_ok() {
            same += 1;
        } else {
            assert!(cutoff - reference[i as usize] <= 2. * delta);
        }
    }
    (same, scalar.len(), delta)
}

#[test]
#[ignore = "requires an isolated SM80+ GPU"]
fn prefill_pr40() -> Result<()> {
    let g = Gpu::new(0)?;
    anyhow::ensure!(!g.is_pre_sm80(), "requires SM80+");
    let tk = TopK::new(&g)?;
    let mut seed = 927u64;
    let mut rand = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % 20001) as f32 / 10000. - 1.
    };
    // Match the model's fake FP4 on both inputs. Include a full query batch and partial key tiles.
    let size = 262144 * 128;
    let raw = g.upload(&(0..size).map(|_| rand()).collect::<Vec<_>>())?;
    let plain = g.alloc(size * 2)?;
    let fp4 = g.alloc(size / 128 * 68)?;
    g.launch(
        g.kernel("pack_fp4_cache")?,
        ((size / 256) as u32, 1, 1),
        256,
        0,
        &[Arg::P(raw.ptr), Arg::P(fp4.ptr), Arg::I(size as i32), Arg::I(128), Arg::I(32)],
    )?;
    let q = g.upload(&(0..256 * 4096).map(|_| rand()).collect::<Vec<_>>())?;
    for (ptr, len) in [(raw.ptr, size), (q.ptr, 256 * 4096)] {
        g.launch(g.kernel("fake_fp4")?, ((len / 256) as u32, 1, 1), 256, 0, &[Arg::P(ptr), Arg::I(len as i32), Arg::I(32), Arg::I(0)])?;
    }
    g.launch(g.kernel("store_bf16")?, ((size / 256) as u32, 1, 1), 256, 0, &[Arg::P(raw.ptr), Arg::P(plain.ptr), Arg::I(size as i32)])?;
    drop(raw);
    for (suffix, k) in [("", &plain), ("_fp4", &fp4)] {
        let scalar = g.kernel(&format!("indexer_score{suffix}"))?;
        let dense = g.kernel(&format!("prefill_indexer_score_bf16{suffix}"))?;
        let packed_tc = g.kernel(&format!("pf_packed_tc{suffix}"))?;
        let compact = g.kernel("pf_keep_ids")?;
        for (n, count) in
            [(1usize, 2usize), (15, 4), (16, 3), (65, 7), (513, 256), (16385, 8), (32768, 256), (32771, 4), (131073, 4), (262144, 5)]
        {
            let ns: Vec<i32> = (0..count).map(|i| n.saturating_sub(count - 1 - i) as i32).collect();
            let vis = g.upload(&ns)?;
            // All visible scores tie in the last query.
            let w = g.upload(&(0..count * 32).map(|i| if i / 32 == count - 1 { 0. } else { rand() }).collect::<Vec<_>>())?;
            let nb = n.div_ceil(8);
            let tmp = g.alloc(TopK::blocks_scratch(n, 8, 2048, count).max(TopK::topk_scratch(n, 512, count)).max(8))?;
            let mut expected: Option<Vec<f32>> = None;
            let mut scalar_ms = 0.;
            let mut scalar_score = None;
            for tc in [false, true] {
                let score = g.upload(&vec![f32::NAN; n * count])?;
                let mask = g.alloc_zeroed(nb * count)?;
                let pos = g.alloc(count * 512 * 4)?;
                let rows = Rows { scores: score.ptr, lds: n, rows: count, ns: vis.ptr, n_max: n };
                let args = |dst| {
                    [Arg::P(q.ptr), Arg::P(k.ptr), Arg::P(w.ptr), Arg::P(dst), Arg::P(vis.ptr), Arg::I(n as i32), Arg::I(32), Arg::I(128)]
                };
                let run_scalar = |dst| g.launch(scalar, (nb as u32, count as u32, 1), 256, 0, &args(dst));
                let ms = time(&g, || {
                    if tc {
                        g.launch(dense, (n.div_ceil(64) as u32, count as u32, 1), 128, 0, &args(score.ptr)[..6])
                    } else {
                        run_scalar(score.ptr)
                    }
                })?;
                let mut stats = (0usize, 0usize, 0f32);
                tk.blocks(&g, &rows, 8, 2048, mask.ptr, nb, tmp.ptr)?;
                tk.topk(&g, &rows, 512, 0, nb, 8, pos.ptr, 512, tmp.ptr)?;
                let scores = g.download::<f32>(score.ptr, n * count)?;
                let masks = g.download::<u8>(mask.ptr, nb * count)?;
                let positions = g.download::<i32>(pos.ptr, 512 * count)?;
                for (t, &len) in ns.iter().enumerate() {
                    let row = &scores[t * n..(t + 1) * n];
                    let (visible, hidden) = row.split_at(len as usize);
                    assert!(hidden.iter().all(|&x| x == f32::NEG_INFINITY));
                    assert!(visible.iter().all(|x| x.is_finite()));
                    if let Some(reference) = &expected {
                        let (same, total, delta) = agreement(&reference[t * n..(t + 1) * n], row, &positions[t * 512..(t + 1) * 512]);
                        stats = (stats.0 + same, stats.1 + total, stats.2.max(delta));
                    } else {
                        check_pos(visible, &positions[t * 512..(t + 1) * 512]);
                    }
                    let mut blocks: Vec<_> = visible.chunks(8).map(|b| b.iter().copied().fold(f32::NEG_INFINITY, f32::max)).collect();
                    if let Some(last) = blocks.last_mut() {
                        *last = f32::INFINITY;
                    }
                    let mut keep = vec![0u8; nb];
                    for i in top(&blocks, 2048) {
                        keep[i] = 1;
                    }
                    assert_eq!(&masks[t * nb..(t + 1) * nb], keep);
                }
                if !tc {
                    scalar_ms = ms;
                    scalar_score = Some(score);
                    expected = Some(scores);
                    continue;
                }
                eprintln!(
                    "dense fp4={} n={n} rows={count} scalar_ms={scalar_ms} tc_ms={ms} speedup={:.3} topk={}/{} max_abs={}",
                    !suffix.is_empty(),
                    scalar_ms / ms,
                    stats.0,
                    stats.1,
                    stats.2
                );
                // Exercise packing below the production threshold too, including padded IDs.
                if n < 513 {
                    continue;
                }
                stats = (0, 0, 0.);
                let baseline = scalar_score.as_ref().unwrap().ptr;
                let masked_ms = time(&g, || {
                    run_scalar(baseline)?;
                    tk.topk(&g, &Rows { scores: baseline, ..rows }, 512, mask.ptr, nb, 8, pos.ptr, 512, tmp.ptr)
                })?;
                let masked_pos = g.download::<i32>(pos.ptr, count * 512)?;
                let ids = g.alloc(count * 2048 * 4)?;
                let pairs = g.alloc(count * 16384 * 8)?;
                let packed_ms = time(&g, || {
                    g.launch(
                        compact,
                        (count as u32, 1, 1),
                        1024,
                        0,
                        &[Arg::P(mask.ptr), Arg::I(nb as i32), Arg::P(vis.ptr), Arg::P(ids.ptr)],
                    )?;
                    g.launch(
                        packed_tc,
                        (256, count as u32, 1),
                        128,
                        0,
                        &[Arg::P(q.ptr), Arg::P(k.ptr), Arg::P(w.ptr), Arg::P(pairs.ptr), Arg::P(vis.ptr), Arg::P(ids.ptr)],
                    )?;
                    tk.prefill_packed(&g, count, pairs.ptr, pos.ptr)
                })?;
                let packed = g.download::<u32>(pairs.ptr, count * 16384 * 2)?;
                let positions = g.download::<i32>(pos.ptr, count * 512)?;
                for (t, &len) in ns.iter().enumerate() {
                    let mut row = vec![f32::NEG_INFINITY; len as usize];
                    let mut reference = row.clone();
                    let mut pairs = packed[t * 32768..(t + 1) * 32768].chunks_exact(2);
                    for (i, x) in row.iter_mut().enumerate() {
                        if masks[t * nb + i / 8] == 0 {
                            continue;
                        }
                        reference[i] = expected.as_ref().unwrap()[t * n + i];
                        let pair = pairs.next().unwrap();
                        assert_eq!(pair[1], i as u32);
                        // Invert tk_key. A padded pair must never be a visible key.
                        let key = pair[0];
                        *x = f32::from_bits(if key >> 31 == 0 { !key } else { key ^ 0x80000000 });
                        assert!(close(scores[t * n + i], *x), "packed score n={n} t={t} i={i}");
                    }
                    assert!(pairs.all(|pair| pair[0] == 0x007fffff));
                    check_pos(&reference, &masked_pos[t * 512..(t + 1) * 512]);
                    let (same, total, delta) = agreement(&reference, &row, &positions[t * 512..(t + 1) * 512]);
                    stats = (stats.0 + same, stats.1 + total, stats.2.max(delta));
                }
                eprintln!(
                    "packed fp4={} n={n} rows={count} masked_ms={masked_ms} packed_ms={packed_ms} speedup={:.3} topk={}/{} max_abs={}",
                    !suffix.is_empty(),
                    masked_ms / packed_ms,
                    stats.0,
                    stats.1,
                    stats.2
                );
            }
        }
    }
    Ok(())
}
