#![cfg(feature = "cuda")]
//! Explicit two-GPU gate only. Run under the serialized idle harness.
use anyhow::Result;
use dsx::gpu::{Arg, Gpu, HostBuf};
use dsx::gpumodel::nvlink::{Link, Packet, WAIT_CYCLES, copy};
const D: usize = 5120;
const K: usize = 8;

fn packet_roundtrip(main: &Gpu, aux: &Gpu, link: &Link, t: usize, epoch: &mut u32) -> Result<()> {
    let n = t * D;
    let p = Packet::new(D, K, t, false)?;
    let x: Vec<_> = (0..n)
        .map(|i| ((i * 173 % 199) as f32 - 99.) / 31.)
        .collect();
    let mut idx = [0u32; 128];
    for i in 0..t * K {
        idx[i] = (i * 5 % 13) as u32;
        idx[64 + i] = (0.125f32 / (1 + i) as f32).to_bits();
    }
    let input = main.upload(&x)?;
    let route = main.upload(&idx)?;
    let mode = if t == 1 { 3 } else { (t & 1) as i32 };
    // Reference: mapped host x and route, receiver-side quant_act + plan.
    let mut mapped = HostBuf::new(512 + n * 4)?;
    mapped.as_mut_slice::<u32>()[..128].copy_from_slice(&idx);
    mapped.as_mut_slice::<f32>()[128..128 + n].copy_from_slice(&x);
    let m = mapped.dev_ptr(aux)?;
    let table = aux.alloc_zeroed(32 * 13)?;
    let baseline = aux.alloc_zeroed(p.bytes)?;
    let expected = aux.alloc_zeroed(4 * (1 + 640))?;
    let plan = aux.alloc_zeroed(expected.bytes)?;
    let sel = aux.alloc_zeroed(256)?;
    let y: Vec<u32> = (0..n)
        .map(|i| (i as u32).wrapping_mul(0x9e3779b9) ^ t as u32)
        .collect();
    let result = aux.upload(&y)?;
    let mut host_y = HostBuf::new(4 * n)?;
    aux.dtoh(&mut host_y.as_mut_slice::<u32>()[..n], result.ptr)?;
    let b = baseline.ptr;
    aux.launch(
        aux.kernel("quant_act")?,
        ((D / 256) as u32, t as u32, 1),
        256,
        0,
        &[
            Arg::P(m + 512),
            Arg::I(D as i32),
            Arg::P(b + p.xq as u64),
            Arg::P(b + p.xd as u64),
            Arg::P(b + p.xs as u64),
            Arg::P(m),
            Arg::P(table.ptr),
            Arg::I(0),
            Arg::I(13),
            Arg::I(K as i32),
            Arg::I(t as i32),
            Arg::P(expected.ptr),
            Arg::I(mode),
        ],
    )?;
    aux.sync()?;
    *epoch = epoch.wrapping_add(1);
    link.publish(main, *epoch, D, K, t, Some(mode), input.ptr, route.ptr)?;
    link.request
        .receive(aux, *epoch, WAIT_CYCLES, sel.ptr, t * K)?;
    aux.launch(
        link.plan,
        (1, 1, 1),
        128,
        0,
        &[
            Arg::P(sel.ptr),
            Arg::P(table.ptr),
            Arg::I(0),
            Arg::I(13),
            Arg::I(K as i32),
            Arg::I(t as i32),
            Arg::P(plan.ptr),
        ],
    )?;
    link.reply
        .push(aux, *epoch, &link.request, result.ptr, n * 4)?;
    link.reply.join(main, *epoch, WAIT_CYCLES)?;
    assert_eq!(
        main.download::<u32>(link.reply.data(), n)?,
        &host_y.as_slice::<u32>()[..n]
    );
    assert_eq!(
        aux.download::<u32>(plan.ptr, 641)?,
        aux.download::<u32>(expected.ptr, 641)?
    );
    let got = aux.download::<u32>(link.request.data(), p.bytes / 4)?;
    let reference = aux.download::<u32>(b, p.bytes / 4)?;
    assert_eq!(&got[..p.picks], &idx[..p.picks]);
    assert_eq!(&got[p.wts / 4..p.wts / 4 + p.picks], &idx[64..64 + p.picks]);
    // Alignment gaps and unused MMA sums are unspecified.
    for (start, len) in [
        (p.xq, n),
        (p.xd, n / 64),
        (p.xs, if t == 1 { n / 16 } else { n / 32 }),
    ] {
        let r = start / 4..(start + len) / 4;
        assert_eq!(got[r.clone()], reference[r]);
    }
    // Stream-ordered packet+result RTT, excluding quantization and expert work.
    let body = main.upload(&reference)?;
    let start = main.owned_timed_event()?;
    let end = main.owned_timed_event()?;
    main.record(start.raw(), false)?;
    for _ in 0..128 {
        *epoch = epoch.wrapping_add(1);
        link.request.packet(
            main,
            *epoch,
            &link.reply,
            body.ptr + p.xq as u64,
            p,
            route.ptr,
            route.ptr + 256,
        )?;
        link.request
            .receive(aux, *epoch, WAIT_CYCLES, sel.ptr, t * K)?;
        link.reply
            .push(aux, *epoch, &link.request, result.ptr, n * 4)?;
        link.reply.join(main, *epoch, WAIT_CYCLES)?;
    }
    main.record(end.raw(), false)?;
    main.sync()?;
    eprintln!(
        "B={t} mean queued RTT {:.3} us",
        main.elapsed_ms(start.raw(), end.raw())? * 1000. / 128.
    );
    assert_eq!(main.download::<u32>(link.reply.data(), n)?, y);
    Ok(())
}

fn prefill(main: &Gpu, aux: &Gpu) -> Result<()> {
    let n = D * 4096;
    let v: Vec<_> = (0..n)
        .map(|i| (i as u32).wrapping_mul(0x41c64e6d))
        .collect();
    let x = main.upload(&v[..n / 2])?;
    let out = aux.upload(&v)?;
    let x16 = aux.alloc(n * 2)?;
    let go = main.alloc(n * 4)?;
    let sent = main.owned_event()?;
    let ready = aux.owned_event()?;
    copy(main, aux, true, &x16, &x, n * 2)?;
    main.record(sent.raw(), false)?;
    aux.bind();
    aux.wait(sent.raw(), false)?;
    aux.record(ready.raw(), false)?;
    main.bind();
    main.wait(ready.raw(), false)?;
    copy(main, aux, false, &go, &out, n * 4)?;
    assert!(main.download::<u32>(go.ptr, n)? == v);
    assert!(aux.download::<u32>(x16.ptr, n / 2)? == v[..n / 2]);
    Ok(())
}

#[test]
#[ignore = "requires exclusive NVLink pair, deliberately triggers sticky abort"]
fn gpu_nvlink_p2p() -> Result<()> {
    let main = Gpu::new(1)?;
    let aux = Gpu::new(0)?;
    let link = Link::new(&main, &aux, D)?.expect("bidirectional P2P required");
    let mut epoch = u32::MAX - 30;
    for t in 1..=8 {
        packet_roundtrip(&main, &aux, &link, t, &mut epoch)?;
    }
    prefill(&main, &aux)?;
    // A missing request poisons the receiver and the next response propagates it.
    epoch = epoch.wrapping_add(1);
    let started = std::time::Instant::now();
    link.request.join(&aux, epoch, 100_000)?;
    assert!(aux.sync().unwrap_err().to_string().contains("peer timeout"));
    link.request.join(&aux, epoch, WAIT_CYCLES)?;
    link.reply
        .push(&aux, epoch, &link.request, link.request.data(), 16)?;
    link.reply.join(&main, epoch, WAIT_CYCLES)?;
    assert!(
        main.sync()
            .unwrap_err()
            .to_string()
            .contains("remote abort")
    );
    assert!(aux.sync().is_err());
    // A second full wait (or a reply that omitted the abort) takes multiple
    // seconds on SM86, despite the first short timeout.
    assert!(started.elapsed() < std::time::Duration::from_secs(1));
    Ok(())
}
