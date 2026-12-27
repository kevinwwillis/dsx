//! Single-producer, single-consumer peer slots. A request and its reply form
//! a depth-one ring: the reply acknowledges consumption of the request, and
//! the next request acknowledges consumption of the reply. For deeper TP
//! pipelines allocate one pair per outstanding exchange. For symmetric
//! pushes, alternate two pairs: each rank must consume epoch i before
//! sending i+1 and join i+1 before reusing the pair from i. A local join
//! alone does not acknowledge consumption on the other rank.
//! All buffers here are ordinary cuMemAlloc (Buf), never seat/store mappings.
use crate::experts::{MAXK, MAXT};
use crate::gpu::{Arg, Buf, Gpu, Kernel, check};
use anyhow::{Result, ensure};
use cudarc::driver::sys as cu;

const HEADER: usize = 128;
pub const WAIT_CYCLES: u64 = 8_000_000_000;

fn enabled(v: Option<&str>) -> bool {
    !matches!(v.map(str::trim), Some("0"))
}

pub fn connect(main: &Gpu, aux: &Gpu) -> Result<bool> {
    if !enabled(std::env::var("DSX_NVLINK_P2P").ok().as_deref()) || main.ordinal == aux.ordinal {
        return Ok(false);
    }
    let directions = [(main, aux), (aux, main)];
    unsafe {
        for (a, b) in directions {
            let (mut x, mut y, mut ok) = (0, 0, 0);
            check(cu::cuDeviceGet(&mut x, a.ordinal), "cuDeviceGet")?;
            check(cu::cuDeviceGet(&mut y, b.ordinal), "cuDeviceGet")?;
            check(
                cu::cuDeviceCanAccessPeer(&mut ok, x, y),
                "cuDeviceCanAccessPeer",
            )?;
            if ok != 1 {
                return Ok(false);
            }
        }
        let mut opened = false;
        for (a, b) in directions {
            check(cu::cuCtxSetCurrent(a.ctx), "cuCtxSetCurrent")?;
            use cu::CUresult::*;
            match cu::cuCtxEnablePeerAccess(b.ctx, 0) {
                CUDA_SUCCESS => opened = true,
                CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED => (),
                err => {
                    main.bind();
                    if opened {
                        check(cu::cuCtxDisablePeerAccess(aux.ctx), "rollback peer access")?;
                    }
                    eprintln!("peer access unavailable ({err:?}), using mapped host");
                    return Ok(false);
                }
            }
        }
    }
    main.bind();
    Ok(true)
}

/// Enqueue on the main stream for both directions. Caller supplies the
/// inter-context ready event and ensures neither buffer is reused early.
pub fn copy(main: &Gpu, aux: &Gpu, to_aux: bool, dst: &Buf, src: &Buf, bytes: usize) -> Result<()> {
    ensure!(bytes <= dst.bytes && bytes <= src.bytes);
    let (to, from) = if to_aux { (aux, main) } else { (main, aux) };
    main.bind();
    unsafe {
        check(
            cu::cuMemcpyPeerAsync(dst.ptr, to.ctx, src.ptr, from.ctx, bytes, main.stream),
            "cuMemcpyPeerAsync",
        )
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Packet {
    pub picks: usize,
    pub wts: usize,
    pub xq: usize,
    pub xd: usize,
    pub xs: usize,
    pub bytes: usize,
}

impl Packet {
    pub fn new(d: usize, k: usize, t: usize, raw: bool) -> Result<Self> {
        ensure!((1..=MAXT).contains(&t) && (1..=MAXK).contains(&k));
        ensure!(d > 0 && d % 256 == 0 && d <= i32::MAX as usize / (MAXT * 8));
        let picks = t * k;
        let wts = (4 * picks).next_multiple_of(32);
        let xq = 2 * wts;
        let n = d * t;
        let xd = xq + n;
        let xs = (xd + n / 64).next_multiple_of(64);
        let bytes = if raw {
            xq + 4 * n
        } else {
            (xs + n / 16).next_multiple_of(64)
        };
        Ok(Self {
            picks,
            wts,
            xq,
            xd,
            xs,
            bytes,
        })
    }
}

pub struct Slot {
    buf: Option<Buf>,
    tx_ctx: cu::CUcontext,
    push: Kernel,
    wait: Kernel,
    fault: u64,
    tx: i32,
    rx: i32,
}

impl Drop for Slot {
    fn drop(&mut self) {
        // Freeing in rx alone cannot fence a remote nv_push from tx.
        if let Some(buf) = self.buf.take() {
            crate::gpu::drop_after_peer_sync(self.tx_ctx, buf);
        }
    }
}

impl Slot {
    fn buffer(&self) -> &Buf {
        self.buf.as_ref().expect("slot buffer exists until drop")
    }

    pub fn new(tx: &Gpu, rx: &Gpu, bytes: usize) -> Result<Self> {
        ensure!(bytes > 0 && bytes % 16 == 0 && bytes <= i32::MAX as usize);
        let buf = rx.alloc_zeroed(HEADER + bytes)?;
        // A remote push must never race the asynchronous initialization.
        rx.sync()?;
        tx.bind();
        let push = tx.kernel("nv_push")?;
        rx.bind();
        Ok(Self {
            buf: Some(buf),
            tx_ctx: tx.ctx,
            push,
            wait: rx.kernel("nv_wait")?,
            fault: rx.peer_fault_ptr()?,
            tx: tx.ordinal,
            rx: rx.ordinal,
        })
    }

    pub fn data(&self) -> u64 {
        self.buffer().ptr + HEADER as u64
    }

    /// 'inbound' propagates a previous receive failure to the other rank.
    pub fn push(&self, g: &Gpu, epoch: u32, inbound: &Slot, src: u64, bytes: usize) -> Result<()> {
        self.send(g, epoch, inbound, src, bytes, 0, 0, 0, 0)
    }

    pub fn packet(
        &self,
        g: &Gpu,
        epoch: u32,
        inbound: &Slot,
        body: u64,
        p: Packet,
        sel: u64,
        wts: u64,
    ) -> Result<()> {
        self.send(
            g,
            epoch,
            inbound,
            body,
            p.bytes - p.xq,
            sel,
            wts,
            p.picks,
            p.wts / 4,
        )
    }

    fn send(
        &self,
        g: &Gpu,
        epoch: u32,
        inbound: &Slot,
        src: u64,
        bytes: usize,
        sel: u64,
        wts: u64,
        picks: usize,
        stride: usize,
    ) -> Result<()> {
        ensure!(g.ordinal == self.tx && inbound.rx == self.tx && inbound.tx == self.rx);
        ensure!(
            bytes % 16 == 0
                && src % 16 == 0
                && bytes <= self.buffer().bytes - HEADER
                && 8 * stride <= self.buffer().bytes - HEADER - bytes
        );
        g.launch(
            self.push,
            (1, 1, 1),
            512,
            0,
            &[
                Arg::P(self.buffer().ptr),
                Arg::I(epoch as i32),
                Arg::P(inbound.buffer().ptr),
                Arg::P(src),
                Arg::I((bytes / 16) as i32),
                Arg::P(sel),
                Arg::P(wts),
                Arg::I(picks as i32),
                Arg::I(stride as i32),
            ],
        )
    }

    pub fn join(&self, g: &Gpu, epoch: u32, cycles: u64) -> Result<()> {
        self.receive(g, epoch, cycles, 0, 0)
    }

    pub fn receive(&self, g: &Gpu, epoch: u32, cycles: u64, sel: u64, picks: usize) -> Result<()> {
        ensure!(picks <= MAXK * MAXT);
        self.wait_payload(g, epoch, cycles, sel, picks)
    }

    pub(super) fn indices(&self, g: &Gpu, epoch: u32, dst: &Buf, count: usize) -> Result<()> {
        ensure!(count <= 512 * MAXT && 4 * count <= dst.bytes);
        self.wait_payload(g, epoch, WAIT_CYCLES, dst.ptr, count)
    }

    fn wait_payload(&self, g: &Gpu, epoch: u32, cycles: u64, sel: u64, picks: usize) -> Result<()> {
        ensure!(g.ordinal == self.rx && picks * 4 <= self.buffer().bytes - HEADER);
        g.launch(
            self.wait,
            (1, 1, 1),
            128,
            0,
            &[
                Arg::P(self.buffer().ptr),
                Arg::I(epoch as i32),
                Arg::P(cycles),
                Arg::P(self.fault),
                Arg::P(sel),
                Arg::I(picks as i32),
            ],
        )
    }
}

pub struct Link {
    pub request: Slot,
    pub reply: Slot,
    pub plan: Kernel,
    quant: Kernel,
    scratch: Buf,
}

impl Link {
    pub fn new(main: &Gpu, aux: &Gpu, d: usize) -> Result<Option<Self>> {
        if !connect(main, aux)? {
            return Ok(None);
        }
        let request = Slot::new(main, aux, Packet::new(d, MAXK, MAXT, true)?.bytes)?;
        let reply = Slot::new(aux, main, d * MAXT * 4)?;
        aux.bind();
        let plan = aux.kernel("nv_plan")?;
        main.bind();
        let quant = main.kernel("quant_act")?;
        let scratch = main.alloc_zeroed(Packet::new(d, MAXK, MAXT, false)?.bytes)?;
        eprintln!(
            "GPU{} <-> GPU{} peer decode + prefill enabled",
            main.ordinal, aux.ordinal
        );
        Ok(Some(Self {
            request,
            reply,
            plan,
            quant,
            scratch,
        }))
    }

    pub fn publish(
        &self,
        g: &Gpu,
        epoch: u32,
        d: usize,
        k: usize,
        t: usize,
        mode: Option<i32>,
        x: u64,
        idx: u64,
    ) -> Result<()> {
        let p = Packet::new(d, k, t, mode.is_none())?;
        ensure!(
            p.bytes <= self.request.buffer().bytes - HEADER
                && (mode.is_none() || p.bytes <= self.scratch.bytes)
        );
        let body = if let Some(rot) = mode {
            // Use the receiver's dp4a/MMA permutation and rotation, even if
            // main has no resident expert or a different quantization type.
            let b = self.scratch.ptr;
            g.launch(
                self.quant,
                ((d / 256) as u32, t as u32, 1),
                256,
                0,
                &[
                    Arg::P(x),
                    Arg::I(d as i32),
                    Arg::P(b + p.xq as u64),
                    Arg::P(b + p.xd as u64),
                    Arg::P(b + p.xs as u64),
                    Arg::P(0),
                    Arg::P(0),
                    Arg::I(0),
                    Arg::I(0),
                    Arg::I(k as i32),
                    Arg::I(t as i32),
                    Arg::P(0),
                    Arg::I(rot),
                ],
            )?;
            b + p.xq as u64
        } else {
            x
        };
        self.request
            .packet(g, epoch, &self.reply, body, p, idx, idx + 256)
    }
}

// Equality (not >=) is safe because the reverse join prevents overtaking.
// Zero is a valid epoch after MAX; a fresh zero-filled slot starts at one.
pub(super) fn epoch(base: u32, visit: usize) -> u32 {
    base.wrapping_add(visit as u32).wrapping_add(1)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packet_bounds() {
        for d in [256, 5120, 7168] {
            for t in 1..=MAXT {
                for k in 1..=MAXK {
                    let p = Packet::new(d, k, t, false).unwrap();
                    assert!(p.picks * 4 <= p.wts && p.wts + p.picks * 4 <= p.xq);
                    assert_eq!(p.xq % 64, 0);
                    assert_eq!(p.xd, p.xq + d * t);
                    assert!(p.xd + d * t / 64 <= p.xs);
                    assert_eq!(p.xs % 64, 0);
                    assert!(p.xs + d * t / 16 <= p.bytes);
                    assert_eq!(p.bytes % 64, 0);
                    assert!(p.bytes <= Packet::new(d, MAXK, MAXT, false).unwrap().bytes);
                    assert_eq!(Packet::new(d, k, t, true).unwrap().bytes, p.xq + 4 * d * t);
                    if t == 1 {
                        let old = crate::handoff::AuxPktLayout::new(d);
                        assert_eq!(
                            (p.wts, p.xq, p.xd, p.xs, p.bytes),
                            (
                                old.wts_off,
                                old.xq_off,
                                old.xd_off,
                                old.xs_off,
                                old.total_bytes
                            )
                        );
                    }
                }
            }
        }
        for (d, k, t) in [
            (0, 1, 1),
            (257, 1, 1),
            (5120, 9, 1),
            (5120, 0, 1),
            (5120, 8, 0),
            (5120, 8, 9),
            (usize::MAX, 1, 1),
        ] {
            assert!(Packet::new(d, k, t, false).is_err());
        }
    }

    #[test]
    fn wraps_without_repeating_previous_epoch() {
        assert_eq!(epoch(0, 0), 1);
        assert_eq!([0, 1, 2].map(|v| epoch(u32::MAX - 1, v)), [u32::MAX, 0, 1]);
    }

    #[test]
    fn transport_switch() {
        assert!(enabled(None) && enabled(Some("1")));
        assert!(!enabled(Some("0")) && !enabled(Some(" 0 ")));
    }

    #[test]
    fn numerics_ident_has_no_transport_component() {
        assert_eq!(
            super::super::format_numerics_ident_full(
                &[(1, false, (2, 1)), (0, false, (2, 1))],
                true,
                false,
                true,
                false,
                true
            ),
            "gpu1:nofma=0:t16=2,1;gpu0:nofma=0:t16=2,1;q6=fast:q6gu=exact:idxbf16=1"
        );
    }
}
