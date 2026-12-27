#![cfg(feature = "cuda")]
//! Manual hardware gates only. Run serially under the idle wrapper, with
//! DSX_TP2_GGUF and (when needed) DSX_TP2_ENGRAM pointing at the 1214 export.
use anyhow::{Context, Result, ensure};
use dsx::{
    gpu::{Arg, Gpu},
    gpumodel::{GpuModel, Placement, nvlink},
    model::Model,
    seats::{CacheGeo, GrowCfg},
};
use std::{
    path::PathBuf,
    process::Command,
    time::{Duration, Instant},
};

#[test]
#[ignore = "NV4 hardware only"]
fn grow_shrink_peer_reads() -> Result<()> {
    let (main, aux) = (Gpu::new(1)?, Gpu::new(0)?);
    ensure!(nvlink::connect(&main, &aux)?);
    let step = 4096;
    let mut seat = main.reserve_seat_peer(
        CacheGeo {
            ratio: 1,
            row_bytes: 512,
            full: step * 512 * 4,
            step,
            gran: 1,
        },
        Some(&aux),
    )?;
    let mut other = seat.another(&main)?;
    let result = aux.alloc(4096)?;
    let add = aux.kernel("add_inplace")?;
    for turn in 1..=256 {
        std::mem::swap(&mut seat, &mut other);
        seat.grow(&main, step)?;
        seat.grow(&main, step * 4)?;
        let at = seat.ptr + (step * 512 * 4 - 4096) as u64;
        let words: Vec<f32> = (0..1024).map(|i| (turn * 2048 + i) as f32).collect();
        main.htod_sync(at, &words)?;
        aux.memset(result.ptr, 4096)?;
        aux.launch(
            add,
            (4, 1, 1),
            256,
            0,
            &[Arg::P(result.ptr), Arg::P(at), Arg::I(1024)],
        )?;
        // No explicit wait here: shrink must drain the remote reader.
        ensure!(seat.shrink(step)? > 0);
        assert_eq!(aux.download::<f32>(result.ptr, 1024)?, words);
    }
    Ok(())
}

fn run_model() -> Result<Vec<Vec<f32>>> {
    let gguf = PathBuf::from(std::env::var("DSX_TP2_GGUF")?);
    let eng = std::env::var_os("DSX_TP2_ENGRAM").map(PathBuf::from);
    let m = Model::load(&gguf, eng.as_deref(), None)?;
    ensure!(m.layers.len() == 40);
    let pl = Placement {
        // Identical static expert placement isolates single-rank vs split attention.
        gpu0_gb: 4.,
        aux_gb: 4.,
        arena_gb: 0.,
        prefill_chunk: 1152,
        rank: None,
    };
    let grow = GrowCfg {
        step_tokens: 512,
        piece: 128 << 20,
        reserve: 1 << 30,
        floor: 0.5,
        wait_limit: Duration::from_secs(60),
    };
    let mut gm = GpuModel::with_placement_turns(&m, 1, 4096, pl, 0, 0, 1, true, Some(grow))?;
    let id = gm.numerics_ident();
    ensure!(
        id.contains(":fp4_cache=v3")
            && id.contains(":nvlink_tp2=1") == (std::env::var("DSX_NVLINK_TP2")? == "1")
    );
    let mut store = vec![None];
    let mut rows = vec![];
    let pb = gm.take_prefill_bufs()?;
    // Different positions and different data in all eight windows. Every
    // compressed layer sees at least 512 rows, including ratio-two layers.
    for seat in 0..8 {
        if seat != 0 {
            let mut empty = gm.alloc_slot()?;
            gm.swap_slot(&mut empty);
            store[seat - 1] = Some(empty);
            store.push(None);
        }
        gm.map_seat(1200)?;
        let prompt: Vec<u32> = (0..1040 + seat * 11)
            .map(|i| ((i * 173 + seat * 31) % 32000 + 1) as u32)
            .collect();
        let start = Instant::now();
        rows.push(
            gm.prefill_chunk(&pb, &prompt, true)?
                .context("missing prefill logits")?,
        );
        eprintln!("prefill seat {seat} {:?}", start.elapsed());
        let short = vec![301 + seat as u32; seat + 1];
        rows.push(
            gm.prefill_chunk(&pb, &short, true)?
                .context("short prefill logits")?,
        );
    }
    let mut bound = 7;
    for n in [1, 4, 2, 3, 5, 6, 7, 8, 1, 4] {
        let tokens: Vec<u32> = (0..n).map(|i| 111 * (1 + i as u32)).collect();
        let slots: Vec<_> = (0..n).collect();
        let start = Instant::now();
        if n == 1 {
            rows.push(gm.step(123)?);
        } else {
            rows.extend(gm.step_batch_chats(&tokens, &slots, &mut store, &mut bound)?);
        }
        eprintln!("40L B={n} {:?}", start.elapsed());
    }
    gm.settle()?;
    Ok(rows)
}

fn kl(a: &[f32], b: &[f32]) -> f64 {
    let lse = |v: &[f32]| {
        let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        max + v.iter().map(|&x| (x as f64 - max).exp()).sum::<f64>().ln()
    };
    let (x, y) = (lse(a), lse(b));
    a.iter()
        .zip(b)
        .map(|(&i, &j)| (i as f64 - x).exp() * (i as f64 - x - j as f64 + y))
        .sum()
}

#[test]
#[ignore = "two 3090s and the full model, serial idle harness only"]
fn fp32_split_vs_full() -> Result<()> {
    // Separate processes give both arms all VRAM and fresh process-wide flags.
    if std::env::var_os("DSX_TP2_CHILD").is_some() {
        let rows = run_model()?;
        println!("\nTP2_ROWS={}", serde_json::to_string(&rows)?);
        return Ok(());
    }
    let arm = |flag: &str| -> Result<Vec<Vec<f32>>> {
        let out = Command::new(std::env::current_exe()?)
            .args(["--ignored", "--exact", "fp32_split_vs_full", "--nocapture"])
            .env("DSX_TP2_CHILD", "1")
            .env("DSX_NVLINK_TP2", flag)
            .env("DSX_NVLINK_P2P", "1")
            .env("DSX_FP4_CACHE", "1")
            .env("DSX_BATCH_DECODE", "1")
            .env("DSX_BATCH_MAX", "8")
            .env("DSX_TIER", "0")
            .env("DSX_ADAPT", "0")
            .env("DSX_AUX_STREAM", "0")
            .env("DSX_PREFILL_CPU", "0")
            .output()?;
        eprintln!("TP={flag} {}", String::from_utf8_lossy(&out.stderr));
        ensure!(out.status.success(), "arm {flag} failed");
        let s = String::from_utf8(out.stdout)?;
        Ok(serde_json::from_str(
            s.lines()
                .find_map(|l| l.strip_prefix("TP2_ROWS="))
                .context("missing results")?,
        )?)
    };
    let (full, split) = (arm("0")?, arm("1")?);
    assert_eq!((full.len(), split.len()), (57, 57));
    let mut scores = Vec::with_capacity(full.len());
    let mut failed = Vec::new();
    for (i, (a, b)) in full.iter().zip(&split).enumerate() {
        let d = if a.len() == b.len() && !a.is_empty() {
            kl(a, b)
        } else {
            f64::NAN
        };
        let exact = a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        let stage = match i {
            0..=15 if i % 2 == 0 => "long-prefill",
            0..=15 => "short-prefill",
            _ => "decode",
        };
        eprintln!("row {i} KL {d:.9} {stage} bit_exact={exact}");
        scores.push(d);
        if !d.is_finite() || d > 0.0005 {
            failed.push(i);
        }
    }
    scores.sort_by(f64::total_cmp);
    eprintln!(
        "KL rows={} min={:.9} med={:.9} max={:.9} failed={failed:?}",
        scores.len(), scores[0], scores[scores.len() / 2], scores[scores.len() - 1]
    );
    ensure!(failed.is_empty(), "invalid or above 0.0005 KL at rows {failed:?}");
    Ok(())
}
