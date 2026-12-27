#![cfg(feature = "cuda")]
//! Full-shape, synthetic, isolated CUDA checks. No model or server required.
//! Explicitly ignored so offline validation never creates a CUDA context.
use anyhow::Result;
use dsx::gpu::*;

fn measure(
    g: &Gpu,
    name: &str,
    blocks: u32,
    args: &[Arg],
    dst: u64,
    len: usize,
) -> Result<Vec<u32>> {
    let kernel = g.kernel(name)?;
    let launch = || g.launch(kernel, (blocks, 1, 1), 128, 0, args);
    g.htod_sync(dst, &vec![f32::NAN; len])?;
    launch()?;
    let bits = g.download::<u32>(dst, len)?;
    assert!(
        bits.iter().all(|&v| f32::from_bits(v).is_finite()),
        "{name}"
    );
    let start = g.owned_timed_event()?;
    let end = g.owned_timed_event()?;
    g.record(start.raw(), false)?;
    for _ in 0..20 {
        launch()?;
    }
    g.record(end.raw(), false)?;
    g.event_sync(end.raw())?;
    eprintln!(
        "{name} {:.4} ms/launch",
        g.elapsed_ms(start.raw(), end.raw())? / 20.
    );
    Ok(bits)
}

fn check(a: &[u32], b: &[u32], t: usize) {
    assert_eq!(a.len(), b.len());
    if let Some(i) = a.iter().zip(b).position(|(x, y)| x != y) {
        panic!("T={t} first mismatch at {i}: {:08x} vs {:08x}", a[i], b[i]);
    }
}

#[test]
#[ignore = "requires isolated CUDA device"]
fn engram_head() -> Result<()> {
    let g = Gpu::new(0)?;
    let mut seed = 0x2545f4914f6cdd1du64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for (rows, k) in [(25600usize, 6144usize), (129280, 5120)] {
        let head = k == 5120;
        let n = rows * k;
        let x = g.upload(
            &(0..8 * k)
                .map(|_| (rnd() as i16) as f32 / 19235.)
                .collect::<Vec<_>>(),
        )?;
        let y = g.alloc(8 * rows * 4)?;
        let w = g.upload(
            &(0..if head { n / 2 } else { n })
                .map(|_| rnd() as u8)
                .collect::<Vec<_>>(),
        )?;
        let d = g.upload(
            &(0..n / if head { 256 } else { 32 })
                .map(|_| half::f16::from_f32((rnd() % 1000) as f32 * 1e-5))
                .collect::<Vec<_>>(),
        )?;
        let hi = if head {
            Some(g.upload(&(0..n / 4).map(|_| rnd() as u8).collect::<Vec<_>>())?)
        } else {
            None
        };
        let sc = if head {
            Some(g.upload(&(0..n / 16).map(|_| rnd() as i8).collect::<Vec<_>>())?)
        } else {
            None
        };
        for t in 1..=8 {
            eprintln!("T={t}");
            let mut args = vec![
                Arg::P(w.ptr),
                Arg::P(x.ptr),
                Arg::P(y.ptr),
                Arg::I(rows as i32),
                Arg::I(k as i32),
                Arg::I(t as i32),
                Arg::I(k as i32),
                Arg::I(rows as i32),
            ];
            let run = |name: &str, per: usize, args: &[Arg]| {
                measure(&g, name, (rows / per) as u32, args, y.ptr, rows * t)
            };
            if head {
                args.extend([
                    Arg::P(hi.as_ref().unwrap().ptr),
                    Arg::P(sc.as_ref().unwrap().ptr),
                    Arg::P(d.ptr),
                    Arg::I(rows as i32),
                    Arg::I(k as i32),
                ]);
                let name = match t {
                    1 => "gemv_q6_w32x2",
                    2 => "gemv_q6m2",
                    3 | 4 => "gemv_q6m4",
                    _ => "gemv_q6m8",
                };
                let baseline = run(name, if t == 1 { 8 } else { 4 }, &args)?;
                if t > 1 {
                    check(
                        &baseline,
                        &run(&format!("head_q6_t{t}"), 4, &args[..11])?,
                        t,
                    );
                }
            } else {
                args.push(Arg::P(d.ptr));
                let baseline = run(if t == 1 { "gemv_q8r1" } else { "gemv_q8r" }, 4, &args)?;
                let fast = [
                    Arg::P(w.ptr),
                    Arg::P(x.ptr),
                    Arg::P(y.ptr),
                    Arg::P(d.ptr),
                    Arg::I(t as i32),
                ];
                check(&baseline, &run(&format!("engram_q8_t{t}"), 4, &fast)?, t);
            }
        }
    }
    Ok(())
}
