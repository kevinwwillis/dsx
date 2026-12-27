//! CPU expert matvec: int8 activations (256-blocks) x GGUF weight rows, AVX2 with AVX-VNNI, AVX-512 VNNI or neither
//! (`isa`, picked once at run time).
//! Rows are read once and used for up to 8 token vectors (verify batches).
//!
//! Per-format activation layouts (built once per token, so weights need no shuffles):
//!   Q2_0  : per 128 (two blocks) byte 32k + 16j + m = q[64j + 4m + k], so bit-plane k of the
//!           two blocks' qs (loaded as one ymm) lines up with plane k of the activations
//!   PTQ1_0: per 128-block 160 bytes, plane n (32 bytes) = q at the weights of trit n of block bytes 0..32
//!           (bytes 26..32 and the 5th trit of qh are zero slots)
//!   Q3_K, Q8_0, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S: natural order
//! The offset formats (code - 1, trit - 1, Q3_K's -4) get the subtrahend from per-dword sums (`q2n`, `t1n`,
//! stored negated so they seed the accumulator) or per-16 sums (`s16`).

use crate::formats::dequant_row;
use crate::gguf::GType;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub const QK: usize = 256;
/// tokens per kernel pass (larger batches are split)
pub const MAX_T: usize = 8;

const fn q2_idx() -> [u8; 128] {
    let mut t = [0u8; 128];
    let mut k = 0;
    while k < 4 {
        let mut j = 0;
        while j < 2 {
            let mut m = 0;
            while m < 16 {
                t[32 * k + 16 * j + m] = (64 * j + 4 * m + k) as u8;
                m += 1;
            }
            j += 1;
        }
        k += 1;
    }
    t
}
const fn t1_idx() -> [u8; 160] {
    let mut t = [255u8; 160];
    let mut n = 0;
    while n < 5 {
        let mut j = 0;
        while j < 32 {
            t[32 * n + j] = if j < 16 {
                (16 * n + j) as u8
            } else if j < 24 {
                (80 + 8 * n + j - 16) as u8
            } else if j < 26 && n < 4 {
                (120 + 2 * n + j - 24) as u8
            } else {
                255
            };
            j += 1;
        }
        n += 1;
    }
    t
}
static Q2_IDX: [u8; 128] = q2_idx();
static T1_IDX: [u8; 160] = t1_idx();
#[repr(align(64))]
struct Align64<T>(T);

const fn ksigns_sign8() -> [u64; 128] {
    let mut t = [0u64; 128];
    let mut si = 0usize;
    while si < 128 {
        // KSIGNS_IQ2XS[si]: 7 sign bits plus even-parity 8th bit
        let sb = (si as u8) | (((si.count_ones() & 1) as u8) << 7);
        let mut w = 0u64;
        let mut j = 0usize;
        while j < 8 {
            let b: u8 = if (sb >> j) & 1 != 0 { 0xff } else { 0x01 };
            w |= (b as u64) << (8 * j);
            j += 1;
        }
        t[si] = w;
        si += 1;
    }
    t
}
/// 1 KB L1d-resident pre-expanded sign bytes (`+1` / `-1`) for `KSIGNS_IQ2XS`.
static KSIGNS_SIGN8: Align64<[u64; 128]> = Align64(ksigns_sign8());

/// Former 256 KB signed IQ2_XXS codebook table, kept only for the bit-identity reference test.
#[cfg(test)]
fn iq2_signed() -> &'static [u64] {
    static T: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut t = vec![0u64; 256 * 128];
        for (gi, &g) in crate::iqgrid::IQ2XXS_GRID.iter().enumerate() {
            for (si, &sb) in crate::iqgrid::KSIGNS_IQ2XS.iter().enumerate() {
                let b: [u8; 8] = std::array::from_fn(|j| {
                    let m = (g >> (8 * j)) as u8 as i8;
                    (if sb >> j & 1 != 0 { -m } else { m }) as u8
                });
                t[gi << 7 | si] = u64::from_le_bytes(b);
            }
        }
        t
    })
}

const L_Q2: u8 = 1;
const L_T1: u8 = 2;

fn grow<V: Default + Clone>(v: &mut Vec<V>, len: usize) {
    if v.len() < len {
        v.resize(len, V::default())
    }
}

fn layout_bit(t: GType) -> u8 {
    match t {
        GType::Q2_0 => L_Q2,
        GType::Ptq1_0 => L_T1,
        GType::Q2K | GType::Iq3Xxs | GType::Q3K | GType::Q8_0 | GType::Iq2Xxs | GType::Iq2Xs | GType::Iq2S | GType::Iq1S => 0,
        _ => panic!("{t:?}: no CPU kernel"),
    }
}

/// T quantized activation vectors of n (multiple of 256). Buffers are reused across `reset`s.
#[derive(Default)]
pub struct QAct {
    pub t: usize,
    pub n: usize,
    layouts: u8,
    d: Vec<f32>,   // [t][n/256]
    q: Vec<i8>,    // [t][n]
    s16: Vec<i16>, // [t][n/16]
    q2: Vec<i8>,   // [t][n]
    q2n: Vec<i32>, // [t][n/128][8]
    t1: Vec<i8>,   // [t][n/128*160]
    t1n: Vec<i32>, // [t][n/128][8]
}

/// Raw view of a QAct's buffers so several threads can quantize disjoint blocks.
#[derive(Clone, Copy)]
pub struct QActRaw {
    n: usize,
    layouts: u8,
    d: *mut f32,
    q: *mut i8,
    s16: *mut i16,
    q2: *mut i8,
    q2n: *mut i32,
    t1: *mut i8,
    t1n: *mut i32,
}
unsafe impl Send for QActRaw {}
unsafe impl Sync for QActRaw {}

impl QAct {
    pub fn new(x: &[f32], t: usize, n: usize, tys: &[GType]) -> QAct {
        let mut a = QAct::default();
        a.reset(t, n, tys);
        a.quantize(x);
        a
    }

    /// Size for t vectors of n with the layouts the weight types `tys` need.
    pub fn reset(&mut self, t: usize, n: usize, tys: &[GType]) {
        assert!(n % QK == 0, "activation length {n} is not a multiple of {QK}");
        self.t = t;
        self.n = n;
        self.layouts = tys.iter().fold(0, |a, &ty| a | layout_bit(ty));
        grow(&mut self.d, t * n / QK);
        grow(&mut self.q, t * n);
        grow(&mut self.s16, t * n / 16);
        if self.layouts & L_Q2 != 0 {
            grow(&mut self.q2, t * n);
            grow(&mut self.q2n, t * n / 16);
        }
        if self.layouts & L_T1 != 0 {
            grow(&mut self.t1, t * n / 128 * 160);
            grow(&mut self.t1n, t * n / 16);
        }
    }

    pub fn has(&self, ty: GType) -> bool {
        let b = layout_bit(ty);
        self.layouts & b == b
    }

    /// x: [t][n]
    pub fn quantize(&mut self, x: &[f32]) {
        assert_eq!(x.len(), self.t * self.n);
        let r = self.raw();
        for tok in 0..self.t {
            for b in 0..self.n / QK {
                unsafe { r.quantize_block(tok, b, &x[tok * self.n + b * QK..][..QK]) };
            }
        }
    }

    pub fn raw(&mut self) -> QActRaw {
        QActRaw {
            n: self.n,
            layouts: self.layouts,
            d: self.d.as_mut_ptr(),
            q: self.q.as_mut_ptr(),
            s16: self.s16.as_mut_ptr(),
            q2: self.q2.as_mut_ptr(),
            q2n: self.q2n.as_mut_ptr(),
            t1: self.t1.as_mut_ptr(),
            t1n: self.t1n.as_mut_ptr(),
        }
    }

    pub fn scale(&self, tok: usize, blk: usize) -> f32 {
        self.d[tok * self.n / QK + blk]
    }
    pub fn qs(&self, tok: usize) -> &[i8] {
        &self.q[tok * self.n..][..self.n]
    }
    /// Dequantized vector (q * d).
    pub fn dequant(&self, tok: usize) -> Vec<f32> {
        self.qs(tok)
            .iter()
            .enumerate()
            .map(|(i, &q)| q as f32 * self.scale(tok, i / QK))
            .collect()
    }

    fn tok(&self, tok: usize, ty: GType) -> Tok {
        assert!(self.has(ty), "activation lacks the {ty:?} layout");
        let n = self.n;
        unsafe {
            match ty {
                GType::Q2_0 => Tok {
                    x: self.q2.as_ptr().add(tok * n),
                    o: self.q2n.as_ptr().add(tok * n / 16),
                    s: std::ptr::null(),
                    d: self.d.as_ptr().add(tok * n / QK),
                },
                GType::Ptq1_0 => Tok {
                    x: self.t1.as_ptr().add(tok * n / 128 * 160),
                    o: self.t1n.as_ptr().add(tok * n / 16),
                    s: std::ptr::null(),
                    d: self.d.as_ptr().add(tok * n / QK),
                },
                _ => Tok {
                    x: self.q.as_ptr().add(tok * n),
                    o: std::ptr::null(),
                    s: self.s16.as_ptr().add(tok * n / 16),
                    d: self.d.as_ptr().add(tok * n / QK),
                },
            }
        }
    }
}

impl QActRaw {
    /// Quantize 256 values into block `blk` of token `tok`: d = amax / 127, q = round(x / d) (ties to even).
    /// Safety: buffers sized by `reset`; no other thread touches this (tok, blk).
    pub unsafe fn quantize_block(&self, tok: usize, blk: usize, x: &[f32]) {
        let x: &[f32; QK] = x.try_into().unwrap();
        #[cfg(target_arch = "x86_64")]
        match isa() {
            Isa::Vnni => return unsafe { vnni::quantize_block(self, tok, blk, x) },
            Isa::Vnni512 => return unsafe { vnni512::quantize_block(self, tok, blk, x) },
            Isa::Avx2 => return unsafe { avx2::quantize_block(self, tok, blk, x) },
            Isa::Scalar => {}
        }
        unsafe { self.quantize_block_scalar(tok, blk, x) }
    }

    unsafe fn quantize_block_scalar(&self, tok: usize, blk: usize, x: &[f32; QK]) {
        let amax = x.iter().fold(0f32, |a, &v| a.max(v.abs()));
        let d = amax / 127.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        let mut q = [0i8; QK];
        for (q, &v) in q.iter_mut().zip(x) {
            *q = (v * id).round_ties_even() as i8;
        }
        let n = self.n;
        let e0 = tok * n + blk * QK; // element offset
        unsafe {
            *self.d.add(e0 / QK) = d;
            std::ptr::copy_nonoverlapping(q.as_ptr(), self.q.add(e0), QK);
            for g in 0..16 {
                *self.s16.add(e0 / 16 + g) = q[16 * g..16 * g + 16].iter().map(|&v| v as i16).sum();
            }
            if self.layouts & L_Q2 != 0 {
                for h in 0..2 {
                    let src = &q[128 * h..128 * h + 128];
                    let dst = std::slice::from_raw_parts_mut(self.q2.add(e0 + 128 * h), 128);
                    for (o, &i) in dst.iter_mut().zip(&Q2_IDX) {
                        *o = src[i as usize];
                    }
                    let neg = std::slice::from_raw_parts_mut(self.q2n.add((e0 + 128 * h) / 16), 8);
                    dword_neg_sums(dst, neg);
                }
            }
            if self.layouts & L_T1 != 0 {
                for h in 0..2 {
                    let src = &q[128 * h..128 * h + 128];
                    let b128 = (e0 + 128 * h) / 128;
                    let dst = std::slice::from_raw_parts_mut(self.t1.add(b128 * 160), 160);
                    for (o, &i) in dst.iter_mut().zip(&T1_IDX) {
                        *o = if i == 255 { 0 } else { src[i as usize] };
                    }
                    let neg = std::slice::from_raw_parts_mut(self.t1n.add(b128 * 8), 8);
                    dword_neg_sums(dst, neg);
                }
            }
        }
    }
}

/// neg[l] = -(sum of bytes 4l..4l+4 of every 32-byte plane)
fn dword_neg_sums(planes: &[i8], neg: &mut [i32]) {
    neg.fill(0);
    for p in planes.chunks_exact(32) {
        for (l, o) in neg.iter_mut().enumerate() {
            *o -= p[4 * l..4 * l + 4].iter().map(|&v| v as i32).sum::<i32>();
        }
    }
}

#[derive(Clone, Copy)]
struct Tok {
    x: *const i8,
    o: *const i32,
    s: *const i16,
    d: *const f32,
}

/// The CPU kernels' instruction set.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Isa {
    /// AVX2 + AVX-VNNI (Alder Lake and later desktops)
    Vnni,
    /// AVX2 + AVX-512 VNNI on ymm (Ice Lake and later Xeons, Zen 4/5)
    Vnni512,
    /// AVX2 alone (Zen 2/3, Haswell to Comet Lake)
    Avx2,
    Scalar,
}

impl Isa {
    pub fn supported(self) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            let base = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c");
            match self {
                Isa::Vnni => base && is_x86_feature_detected!("avxvnni") && is_x86_feature_detected!("bmi2"),
                Isa::Vnni512 => base && is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("bmi2"),
                Isa::Avx2 => base,
                Isa::Scalar => true,
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        matches!(self, Isa::Scalar)
    }
}

/// The best supported instruction set; DSX_CPU_ISA=vnni|avx512vnni|avx2|scalar picks a lower one.
pub fn isa() -> Isa {
    use std::sync::OnceLock;
    static ISA: OnceLock<Isa> = OnceLock::new();
    *ISA.get_or_init(|| {
        let all = [Isa::Vnni, Isa::Vnni512, Isa::Avx2, Isa::Scalar];
        let want = match std::env::var("DSX_CPU_ISA").as_deref() {
            Ok("vnni") => Some(Isa::Vnni),
            Ok("avx512vnni") => Some(Isa::Vnni512),
            Ok("avx2") => Some(Isa::Avx2),
            Ok("scalar") => Some(Isa::Scalar),
            _ => None,
        };
        let isa = want.filter(|i| i.supported()).unwrap_or_else(|| all.into_iter().find(|i| i.supported()).unwrap());
        if isa != Isa::Vnni {
            eprintln!("cpu kernels: {isa:?}");
        }
        isa
    })
}

pub fn simd_ok() -> bool {
    isa() != Isa::Scalar
}

/// out[j][r] = row r . token j, for all act.t tokens; rows = contiguous rows of `cols` weights.
pub fn dot_rows(ty: GType, rows: &[u8], cols: usize, act: &QAct, out: &mut [f32]) {
    let nr = rows.len() / ty.row_bytes(cols);
    let toks: Vec<usize> = (0..act.t).collect();
    dot_rows_sel(ty, rows, cols, act, &toks, out, nr);
}

/// out[j * ostride + r] = row r . token toks[j].
pub fn dot_rows_sel(ty: GType, rows: &[u8], cols: usize, act: &QAct, toks: &[usize], out: &mut [f32], ostride: usize) {
    dot_rows_isa(isa(), ty, rows, cols, act, toks, out, ostride)
}

#[allow(clippy::too_many_arguments)]
fn dot_rows_isa(isa: Isa, ty: GType, rows: &[u8], cols: usize, act: &QAct, toks: &[usize], out: &mut [f32], ostride: usize) {
    let rb = ty.row_bytes(cols);
    assert!(rows.len() % rb == 0 && act.n == cols);
    let nr = rows.len() / rb;
    if nr == 0 || toks.is_empty() {
        return;
    }
    assert!(out.len() >= (toks.len() - 1) * ostride + nr && ostride >= nr);
    if isa == Isa::Scalar {
        return dot_rows_scalar(ty, rows, cols, act, toks, out, ostride);
    }
    #[cfg(target_arch = "x86_64")]
    for (c, tc) in toks.chunks(MAX_T).enumerate() {
        let mut tp = [Tok {
            x: std::ptr::null(),
            o: std::ptr::null(),
            s: std::ptr::null(),
            d: std::ptr::null(),
        }; MAX_T];
        for (p, &t) in tp.iter_mut().zip(tc) {
            *p = act.tok(t, ty);
        }
        let o = out[c * MAX_T * ostride..].as_mut_ptr();
        macro_rules! run {
            ($m:ident, $f:ident) => {
                unsafe {
                    match tc.len() {
                        1 => $m::$f::<1>(rows, nr, cols, &tp, o, ostride),
                        2 => $m::$f::<2>(rows, nr, cols, &tp, o, ostride),
                        3 => $m::$f::<3>(rows, nr, cols, &tp, o, ostride),
                        4 => $m::$f::<4>(rows, nr, cols, &tp, o, ostride),
                        5 => $m::$f::<5>(rows, nr, cols, &tp, o, ostride),
                        6 => $m::$f::<6>(rows, nr, cols, &tp, o, ostride),
                        7 => $m::$f::<7>(rows, nr, cols, &tp, o, ostride),
                        _ => $m::$f::<8>(rows, nr, cols, &tp, o, ostride),
                    }
                }
            };
        }
        macro_rules! go {
            ($f:ident) => {
                match isa {
                    Isa::Vnni => run!(vnni, $f),
                    Isa::Vnni512 => run!(vnni512, $f),
                    _ => run!(avx2, $f),
                }
            };
        }
        match ty {
            GType::Q2_0 => go!(rows_q2_0),
            GType::Ptq1_0 => go!(rows_ptq1_0),
            GType::Q2K => go!(rows_q2_k),
            GType::Iq3Xxs => go!(rows_iq3_xxs),
            GType::Q3K => go!(rows_q3_k),
            GType::Q8_0 => go!(rows_q8_0),
            GType::Iq2Xxs => go!(rows_iq2_xxs),
            GType::Iq1S => go!(rows_iq1_s),
            GType::Iq2Xs => go!(rows_iq2_xs),
            GType::Iq2S => go!(rows_iq2_s),
            _ => panic!("{ty:?}: no CPU kernel"),
        }
    }
}

/// Reference: formats::dequant_row weights x the int8 activations, exact per weight block, f64 across blocks.
pub fn dot_rows_scalar(
    ty: GType,
    rows: &[u8],
    cols: usize,
    act: &QAct,
    toks: &[usize],
    out: &mut [f32],
    ostride: usize,
) {
    let rb = ty.row_bytes(cols);
    let wb = ty.block().0.min(QK); // weight blocks never straddle a 256-block
    let mut w = vec![0f32; cols];
    for (r, row) in rows.chunks_exact(rb).enumerate() {
        dequant_row(ty, row, &mut w);
        for (j, &t) in toks.iter().enumerate() {
            let q = act.qs(t);
            let mut acc = 0f64;
            for b in 0..cols / wb {
                // code * d * q is exact in f32 and so is the block sum (multiples of d, < 2^24 units)
                let s: f32 = (b * wb..(b + 1) * wb).map(|i| w[i] * q[i] as f32).sum();
                acc += s as f64 * act.scale(t, b * wb / QK) as f64;
            }
            out[j * ostride + r] = acc as f32;
        }
    }
}

#[inline(always)]
fn q3k_scales(raw: &[u8]) -> [i8; 16] {
    let a = |i: usize| u32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap());
    let (a0, a1, tmp) = (a(0), a(1), a(2));
    let (k1, k2) = (0x0303_0303u32, 0x0f0f_0f0fu32);
    let s = [
        (a0 & k2) | ((tmp & k1) << 4),
        (a1 & k2) | (((tmp >> 2) & k1) << 4),
        ((a0 >> 4) & k2) | (((tmp >> 4) & k1) << 4),
        ((a1 >> 4) & k2) | (((tmp >> 6) & k1) << 4),
    ];
    let mut o = [0i8; 16];
    for i in 0..16 {
        o[i] = (s[i / 4] >> (8 * (i % 4))) as u8 as i8 - 32;
    }
    o
}

/// The SIMD kernels, compiled once per instruction set (`isa`). They differ only in `dp`, the u8 x i8 -> i32
/// dot product of four byte pairs added to s: AVX-VNNI's and AVX-512 VNNI's vpdpbusd, or AVX2's
/// vpmaddubsw + vpmaddwd. The AVX2 form is exact here because no byte pair sums past i16: the largest is
/// Q8_0's 2 * 128 * 127 = 32512.
macro_rules! isa_kernels {
    ($m:ident, $feat:literal, $pdep:literal, |$s:ident, $a:ident, $b:ident| $dp:expr) => {
        #[cfg(target_arch = "x86_64")]
        mod $m {
            use super::*;

            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn dp($s: __m256i, $a: __m256i, $b: __m256i) -> __m256i {
                $dp
            }

            #[target_feature(enable = $feat)]
            pub(super) unsafe fn quantize_block(r: &QActRaw, tok: usize, blk: usize, x: &[f32; QK]) {
                let xp = x.as_ptr();
                let mut m = _mm256_setzero_ps();
                let sign = _mm256_set1_ps(-0.0);
                for i in 0..QK / 8 {
                    m = _mm256_max_ps(m, _mm256_andnot_ps(sign, unsafe { _mm256_loadu_ps(xp.add(8 * i)) }));
                }
                let m4 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
                let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
                let amax = _mm_cvtss_f32(_mm_max_ss(m2, _mm_movehdup_ps(m2)));
                let d = amax / 127.0;
                let id = _mm256_set1_ps(if d > 0.0 { 1.0 / d } else { 0.0 });
                let e0 = tok * r.n + blk * QK;
                let ones = _mm256_set1_epi8(1);
                unsafe {
                    *r.d.add(e0 / QK) = d;
                    let q = r.q.add(e0);
                    let fix = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
                    for g in 0..QK / 32 {
                        // cvtps rounds to nearest even (MXCSR default), like round_ties_even
                        let c = |k: usize| _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp.add(32 * g + 8 * k)), id));
                        let ab = _mm256_packs_epi32(c(0), c(1));
                        let cd = _mm256_packs_epi32(c(2), c(3));
                        let v = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(ab, cd), fix);
                        _mm256_storeu_si256(q.add(32 * g) as *mut __m256i, v);
                        // per-16 sums: sad of q + 128 over 8 bytes
                        let sad = _mm256_sad_epu8(_mm256_xor_si256(v, _mm256_set1_epi8(-128)), _mm256_setzero_si256());
                        let mut e = [0u64; 4];
                        _mm256_storeu_si256(e.as_mut_ptr() as *mut __m256i, sad);
                        *r.s16.add(e0 / 16 + 2 * g) = (e[0] + e[1]) as i16 - 2048;
                        *r.s16.add(e0 / 16 + 2 * g + 1) = (e[2] + e[3]) as i16 - 2048;
                    }
                    if r.layouts & L_Q2 != 0 {
                        // per 128: 4x4 byte transpose in each 16-byte group, then a 4x4 dword transpose
                        let t4 = _mm256_setr_epi8(
                            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7,
                            11, 15,
                        );
                        for h in 0..2 {
                            let src = q.add(128 * h);
                            let v: [__m256i; 4] = std::array::from_fn(|g| {
                                let lo = _mm_loadu_si128(src.add(16 * g) as *const __m128i);
                                let hi = _mm_loadu_si128(src.add(64 + 16 * g) as *const __m128i);
                                _mm256_shuffle_epi8(_mm256_set_m128i(hi, lo), t4)
                            });
                            let t0 = _mm256_unpacklo_epi32(v[0], v[1]);
                            let t1 = _mm256_unpacklo_epi32(v[2], v[3]);
                            let t2 = _mm256_unpackhi_epi32(v[0], v[1]);
                            let t3 = _mm256_unpackhi_epi32(v[2], v[3]);
                            let p = [
                                _mm256_unpacklo_epi64(t0, t1),
                                _mm256_unpackhi_epi64(t0, t1),
                                _mm256_unpacklo_epi64(t2, t3),
                                _mm256_unpackhi_epi64(t2, t3),
                            ];
                            let dst = r.q2.add(e0 + 128 * h);
                            let mut s = _mm256_setzero_si256();
                            for k in 0..4 {
                                _mm256_storeu_si256(dst.add(32 * k) as *mut __m256i, p[k]);
                                s = dp(s, ones, p[k]);
                            }
                            let neg = _mm256_sub_epi32(_mm256_setzero_si256(), s);
                            _mm256_storeu_si256(r.q2n.add((e0 + 128 * h) / 16) as *mut __m256i, neg);
                        }
                    }
                    if r.layouts & L_T1 != 0 {
                        for h in 0..2 {
                            let src = q.add(128 * h);
                            let b128 = (e0 + 128 * h) / 128;
                            let dst = r.t1.add(b128 * 160);
                            let mut s = _mm256_setzero_si256();
                            for n in 0..5 {
                                let lo = _mm_loadu_si128(src.add(16 * n) as *const __m128i);
                                let mut hi = _mm_loadl_epi64(src.add(80 + 8 * n) as *const __m128i);
                                if n < 4 {
                                    let w = std::ptr::read_unaligned(src.add(120 + 2 * n) as *const i16);
                                    hi = _mm_insert_epi16(hi, w as i32, 4);
                                }
                                let p = _mm256_set_m128i(hi, lo);
                                _mm256_storeu_si256(dst.add(32 * n) as *mut __m256i, p);
                                s = dp(s, ones, p);
                            }
                            let neg = _mm256_sub_epi32(_mm256_setzero_si256(), s);
                            _mm256_storeu_si256(r.t1n.add(b128 * 8) as *mut __m256i, neg);
                        }
                    }
                }
            }

            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn hsum(v: __m256) -> f32 {
                let a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
                let a = _mm_add_ps(a, _mm_movehl_ps(a, a));
                _mm_cvtss_f32(_mm_add_ss(a, _mm_movehdup_ps(a)))
            }

            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn f16_ld(p: *const u8) -> f32 {
                let bits = unsafe { std::ptr::read_unaligned(p as *const u16) };
                _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32)))
            }

            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn ld(p: *const i8) -> __m256i {
                unsafe { _mm256_loadu_si256(p as *const __m256i) }
            }

            /// Q2_0: two blocks per step; qs of both in one ymm (lane = block), plane k = (v >> 2k) & 3.
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn rows_q2_0<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
                let rb = cols / 64 * 18;
                let m3 = _mm256_set1_epi8(3);
                for r in 0..nr {
                    let row = unsafe { w.as_ptr().add(r * rb) };
                    let mut acc = [_mm256_setzero_ps(); T];
                    for p in 0..cols / 128 {
                        unsafe {
                            let b = row.add(36 * p);
                            let v = _mm256_set_m128i(
                                _mm_loadu_si128(b.add(20) as *const __m128i),
                                _mm_loadu_si128(b.add(2) as *const __m128i),
                            );
                            let c = [
                                _mm256_and_si256(v, m3),
                                _mm256_and_si256(_mm256_srli_epi16(v, 2), m3),
                                _mm256_and_si256(_mm256_srli_epi16(v, 4), m3),
                                _mm256_and_si256(_mm256_srli_epi16(v, 6), m3),
                            ];
                            let (d0, d1) = (
                                std::ptr::read_unaligned(b as *const i16),
                                std::ptr::read_unaligned(b.add(18) as *const i16),
                            );
                            let dw = _mm256_cvtph_ps(_mm_set_epi16(d1, d1, d1, d1, d0, d0, d0, d0));
                            for j in 0..T {
                                let t = &tp[j];
                                let x = t.x.add(128 * p);
                                let mut s = _mm256_loadu_si256(t.o.add(8 * p) as *const __m256i);
                                s = dp(s, c[0], ld(x));
                                s = dp(s, c[1], ld(x.add(32)));
                                s = dp(s, c[2], ld(x.add(64)));
                                s = dp(s, c[3], ld(x.add(96)));
                                let sc = _mm256_mul_ps(dw, _mm256_broadcast_ss(&*t.d.add(p / 2)));
                                acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), sc, acc[j]);
                            }
                        }
                    }
                    for j in 0..T {
                        unsafe { *out.add(j * os + r) = hsum(acc[j]) };
                    }
                }
            }

            /// PTQ1_0: one block per step, 32-byte load (26 used); trit planes by u <- 3u (mod 256) on u = q ^ 0x80,
            /// trit = (u > -43) + (u > 42): the decoder's ((q * 3^n) & 255) * 3 >> 8 without byte multiplies.
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn rows_ptq1_0<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
                let rb = cols / 128 * 28;
                let (k80, lo, hi) = (_mm256_set1_epi8(-128), _mm256_set1_epi8(-43), _mm256_set1_epi8(42));
                let zero = _mm256_setzero_si256();
                let mut tail = [0u8; 32];
                for r in 0..nr {
                    let mut acc = [_mm256_setzero_ps(); T];
                    for b in 0..cols / 128 {
                        let off = r * rb + 28 * b;
                        unsafe {
                            let p = if off + 32 <= w.len() {
                                w.as_ptr().add(off)
                            } else {
                                tail[..28].copy_from_slice(&w[off..off + 28]);
                                tail.as_ptr()
                            };
                            let mut u = _mm256_xor_si256(_mm256_loadu_si256(p as *const __m256i), k80);
                            let mut c = [zero; 5];
                            for cn in c.iter_mut() {
                                let (m1, m2) = (_mm256_cmpgt_epi8(u, lo), _mm256_cmpgt_epi8(u, hi));
                                *cn = _mm256_sub_epi8(_mm256_sub_epi8(zero, m1), m2);
                                u = _mm256_add_epi8(u, _mm256_add_epi8(u, u));
                                // keep LLVM from folding the chain into byte multiplies by 3^n (pmullw/pmaddubsw emulation)
                                std::arch::asm!("/* {0} */", inout(ymm_reg) u, options(pure, nomem, nostack, preserves_flags));
                            }
                            let dw = _mm256_set1_ps(f16_ld(p.add(26)));
                            for j in 0..T {
                                let t = &tp[j];
                                let x = t.x.add(160 * b);
                                let mut s = _mm256_loadu_si256(t.o.add(8 * b) as *const __m256i);
                                for n in 0..5 {
                                    s = dp(s, c[n], ld(x.add(32 * n)));
                                }
                                acc[j] = _mm256_fmadd_ps(
                                    _mm256_cvtepi32_ps(s),
                                    _mm256_mul_ps(dw, _mm256_broadcast_ss(&*t.d.add(b / 2))),
                                    acc[j],
                                );
                            }
                        }
                    }
                    for j in 0..T {
                        unsafe { *out.add(j * os + r) = hsum(acc[j]) };
                    }
                }
            }


            /// Q2_K: exact unsigned scaled codes <=45, plus the separate minimum contribution.
            /// Codes and per-16 scales are expanded in registers (shift/and, pshufb, one vpmullw); the byte
            /// vectors fed to `dp` are the same as the former scalar build, so the result is bit-identical.
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn rows_q2_k<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
                let nb = cols / 256;
                let rb = nb * 84;
                assert!(w.len() >= nr * rb);
                let m3 = _mm256_set1_epi8(3);
                let m15 = _mm_set1_epi8(15);
                // group g (32 weights): lane 0 uses scale byte 2g, lane 1 byte 2g + 1.
                // sw: the scale as the low byte of every i16 (high byte zeroed by index -128); since a lane's
                // scale is uniform and code * scale <= 45, vpmullw yields both bytes' products without carry.
                let sw: [__m256i; 8] = std::array::from_fn(|g| {
                    let c: [i8; 32] = std::array::from_fn(|i| if i % 2 == 0 { (2 * g + i / 16) as i8 } else { -128 });
                    unsafe { _mm256_loadu_si256(c.as_ptr() as *const __m256i) }
                });
                // sb: the scale byte broadcast to every byte of its lane (for the minimum codes)
                let sb: [__m256i; 8] = std::array::from_fn(|g| {
                    let c: [i8; 32] = std::array::from_fn(|i| (2 * g + i / 16) as i8);
                    unsafe { _mm256_loadu_si256(c.as_ptr() as *const __m256i) }
                });
                for r in 0..nr {
                    let mut acc = [_mm256_setzero_ps(); T];
                    for b in 0..nb {
                        unsafe {
                            let p = w.as_ptr().add(r * rb + 84 * b);
                            let s = _mm_loadu_si128(p as *const __m128i);
                            let slo = _mm256_broadcastsi128_si256(_mm_and_si128(s, m15));
                            let shi = _mm256_broadcastsi128_si256(_mm_and_si128(_mm_srli_epi16(s, 4), m15));
                            let qs = [_mm256_loadu_si256(p.add(16) as *const __m256i), _mm256_loadu_si256(p.add(48) as *const __m256i)];
                            let mut plus = [_mm256_setzero_si256(); T];
                            let mut minus = [_mm256_setzero_si256(); T];
                            for g in 0..8 {
                                let q = qs[g / 4];
                                let c = match g % 4 {
                                    0 => q,
                                    1 => _mm256_srli_epi16(q, 2),
                                    2 => _mm256_srli_epi16(q, 4),
                                    _ => _mm256_srli_epi16(q, 6),
                                };
                                let vv = _mm256_mullo_epi16(_mm256_and_si256(c, m3), _mm256_shuffle_epi8(slo, sw[g]));
                                let mm = _mm256_shuffle_epi8(shi, sb[g]);
                                for j in 0..T {
                                    let x = ld(tp[j].x.add(b * 256 + g * 32));
                                    plus[j] = dp(plus[j], vv, x);
                                    minus[j] = dp(minus[j], mm, x);
                                }
                            }
                            let d = _mm256_set1_ps(f16_ld(p.add(80)));
                            let dm = _mm256_set1_ps(f16_ld(p.add(82)));
                            for j in 0..T {
                                let v = _mm256_sub_ps(_mm256_mul_ps(d, _mm256_cvtepi32_ps(plus[j])), _mm256_mul_ps(dm, _mm256_cvtepi32_ps(minus[j])));
                                acc[j] = _mm256_fmadd_ps(v, _mm256_broadcast_ss(&*tp[j].d.add(b)), acc[j]);
                            }
                        }
                    }
                    for j in 0..T { unsafe { *out.add(j * os + r) = hsum(acc[j]); } }
                }
            }

            /// Former scalar-build Q2_K kernel, kept only as the bit-identity reference for `rows_q2_k`.
            #[cfg(test)]
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn rows_q2_k_v1<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
                let nb = cols / 256;
                for r in 0..nr {
                    let mut acc = [_mm256_setzero_ps(); T];
                    for b in 0..nb {
                        let p = &w[(r * nb + b) * 84..][..84];
                        let mut plus = [_mm256_setzero_si256(); T];
                        let mut minus = [_mm256_setzero_si256(); T];
                        for g in 0..8 {
                            let mut v = [0u8; 32];
                            let mut m = [0u8; 32];
                            for i in 0..32 {
                                let sc = p[2 * g + i / 16];
                                v[i] = ((p[16 + (g / 4) * 32 + i] >> (2 * (g % 4))) & 3) * (sc & 15);
                                m[i] = sc >> 4;
                            }
                            unsafe {
                                let vv = ld(v.as_ptr() as *const i8);
                                let mm = ld(m.as_ptr() as *const i8);
                                for j in 0..T {
                                    let x = ld(tp[j].x.add(b * 256 + g * 32));
                                    plus[j] = dp(plus[j], vv, x);
                                    minus[j] = dp(minus[j], mm, x);
                                }
                            }
                        }
                        unsafe {
                            let d = _mm256_set1_ps(f16_ld(p.as_ptr().add(80)));
                            let dm = _mm256_set1_ps(f16_ld(p.as_ptr().add(82)));
                            for j in 0..T {
                                let v = _mm256_sub_ps(_mm256_mul_ps(d, _mm256_cvtepi32_ps(plus[j])), _mm256_mul_ps(dm, _mm256_cvtepi32_ps(minus[j])));
                                acc[j] = _mm256_fmadd_ps(v, _mm256_broadcast_ss(&*tp[j].d.add(b)), acc[j]);
                            }
                        }
                    }
                    for j in 0..T { unsafe { *out.add(j * os + r) = hsum(acc[j]); } }
                }
            }

            /// IQ3_XXS: 4-weight grid entries, sign patterns, and odd integer scale per 32.
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn rows_iq3_xxs<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
                use crate::iqgrid::{IQ3XXS_GRID, KSIGNS_IQ2XS};
                let nb = cols / 256;
                for r in 0..nr {
                    let mut acc = [_mm256_setzero_ps(); T];
                    for b in 0..nb {
                        let p = &w[(r * nb + b) * 98..][..98];
                        let mut tot = [_mm256_setzero_si256(); T];
                        for g in 0..8 {
                            let sg = u32::from_le_bytes(p[66 + 4*g..70 + 4*g].try_into().unwrap());
                            // Keep codebook bytes unsigned; expand 4 sign masks with SIMD.
                            let grids: [u32; 8] = std::array::from_fn(|q|
                                IQ3XXS_GRID[p[2 + 8*g + q] as usize]);
                            let signs = u32::from_le_bytes(std::array::from_fn(|q|
                                KSIGNS_IQ2XS[((sg >> (7*q)) & 127) as usize]));
                            unsafe {
                                let av = _mm256_loadu_si256(grids.as_ptr() as *const __m256i);
                                let broadcast = _mm256_setr_epi8(
                                    0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,
                                    2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3);
                                let bits = _mm256_setr_epi8(
                                    1,2,4,8,16,32,64,-128,1,2,4,8,16,32,64,-128,
                                    1,2,4,8,16,32,64,-128,1,2,4,8,16,32,64,-128);
                                let flags = _mm256_and_si256(
                                    _mm256_shuffle_epi8(_mm256_set1_epi32(signs as i32), broadcast), bits);
                                let negative = _mm256_xor_si256(
                                    _mm256_cmpeq_epi8(flags, _mm256_setzero_si256()),
                                    _mm256_set1_epi8(-1));
                                let v = _mm256_or_si256(negative, _mm256_set1_epi8(1));
                                let sc = _mm256_set1_epi32((2 * (sg >> 28) + 1) as i32);
                                for j in 0..T {
                                    let x = _mm256_sign_epi8(ld(tp[j].x.add(b*256+g*32)), v);
                                    let dot = dp(_mm256_setzero_si256(), av, x);
                                    tot[j] = _mm256_add_epi32(tot[j], _mm256_mullo_epi32(dot, sc));
                                }
                            }
                        }
                        unsafe {
                            let dw = _mm256_set1_ps(f16_ld(p.as_ptr()) * 0.25);
                            for j in 0..T {
                                acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot[j]), _mm256_mul_ps(dw, _mm256_broadcast_ss(&*tp[j].d.add(b))), acc[j]);
                            }
                        }
                    }
                    for j in 0..T { unsafe { *out.add(j * os + r) = hsum(acc[j]); } }
                }
            }

            /// Q3_K: chunk (h, j) of 32 weights = 128h + 32j + l, natural order; code u = low2 | hbit << 2 in 0..7 (q = u - 4).
            /// maddubs + madd by the two 16-weight sub-scales, then -4 * sum(scale * s16) per block.
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn rows_q3_k<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
                let rb = cols / 256 * 110;
                let (m3, m4) = (_mm256_set1_epi8(3), _mm256_set1_epi8(4));
                // lane 0 <- i16 element 2j, lane 1 <- 2j + 1
                let shuf: [__m256i; 4] = std::array::from_fn(|j| {
                    let c: [i8; 32] = std::array::from_fn(|i| (4 * j + 2 * (i / 16) + i % 2) as i8);
                    unsafe { _mm256_loadu_si256(c.as_ptr() as *const __m256i) }
                });
                for r in 0..nr {
                    let mut acc = [_mm256_setzero_ps(); T];
                    for blk in 0..cols / 256 {
                        unsafe {
                            let p = w.as_ptr().add(r * rb + 110 * blk);
                            let hm = _mm256_loadu_si256(p as *const __m256i);
                            let qs = [
                                _mm256_loadu_si256(p.add(32) as *const __m256i),
                                _mm256_loadu_si256(p.add(64) as *const __m256i),
                            ];
                            let sc8 = q3k_scales(std::slice::from_raw_parts(p.add(96), 12));
                            let sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(sc8.as_ptr() as *const __m128i));
                            let half = [
                                _mm256_permute2x128_si256(sc16, sc16, 0x00),
                                _mm256_permute2x128_si256(sc16, sc16, 0x11),
                            ];
                            let mut u = [_mm256_setzero_si256(); 8];
                            let mut sc = [_mm256_setzero_si256(); 8];
                            for h in 0..2 {
                                for j in 0..4 {
                                    let low = match j {
                                        0 => qs[h],
                                        1 => _mm256_srli_epi16(qs[h], 2),
                                        2 => _mm256_srli_epi16(qs[h], 4),
                                        _ => _mm256_srli_epi16(qs[h], 6),
                                    };
                                    // hmask bit 4h + j -> bit 2
                                    let hb = match 4 * h + j {
                                        0 => _mm256_slli_epi16(hm, 2),
                                        1 => _mm256_slli_epi16(hm, 1),
                                        2 => hm,
                                        3 => _mm256_srli_epi16(hm, 1),
                                        4 => _mm256_srli_epi16(hm, 2),
                                        5 => _mm256_srli_epi16(hm, 3),
                                        6 => _mm256_srli_epi16(hm, 4),
                                        _ => _mm256_srli_epi16(hm, 5),
                                    };
                                    u[4 * h + j] = _mm256_or_si256(_mm256_and_si256(low, m3), _mm256_and_si256(hb, m4));
                                    sc[4 * h + j] = _mm256_shuffle_epi8(half[h], shuf[j]);
                                }
                            }
                            let dw = _mm256_set1_ps(f16_ld(p.add(108)));
                            for jt in 0..T {
                                let t = &tp[jt];
                                let x = t.x.add(256 * blk);
                                let s16 = _mm256_loadu_si256(t.s.add(16 * blk) as *const __m256i);
                                let mut s = _mm256_slli_epi32(_mm256_madd_epi16(sc16, s16), 2);
                                s = _mm256_sub_epi32(_mm256_setzero_si256(), s);
                                for c in 0..8 {
                                    s = _mm256_add_epi32(
                                        s,
                                        _mm256_madd_epi16(_mm256_maddubs_epi16(u[c], ld(x.add(32 * c))), sc[c]),
                                    );
                                }
                                acc[jt] = _mm256_fmadd_ps(
                                    _mm256_cvtepi32_ps(s),
                                    _mm256_mul_ps(dw, _mm256_broadcast_ss(&*t.d.add(blk))),
                                    acc[jt],
                                );
                            }
                        }
                    }
                    for j in 0..T {
                        unsafe { *out.add(j * os + r) = hsum(acc[j]) };
                    }
                }
            }

            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn iq2xxs_load_sub(grid: *const u64, ks8: *const u64, ls16p: *const i16, p: *const u8, ib: usize) -> (__m256i, __m256i, __m256i) {
                unsafe {
                    let q = std::ptr::read_unaligned(p.add(2 + 8 * ib) as *const u64);
                    let g = q as u32 as usize;
                    let sg = (q >> 32) as usize;
                    let a0 = _mm_loadl_epi64(grid.add(g & 255) as *const __m128i);
                    let a1 = _mm_loadl_epi64(grid.add((g >> 8) & 255) as *const __m128i);
                    let a2 = _mm_loadl_epi64(grid.add((g >> 16) & 255) as *const __m128i);
                    let a3 = _mm_loadl_epi64(grid.add((g >> 24) & 255) as *const __m128i);
                    let aw = _mm256_set_m128i(_mm_unpacklo_epi64(a2, a3), _mm_unpacklo_epi64(a0, a1));

                    let s0 = _mm_loadl_epi64(ks8.add(sg & 127) as *const __m128i);
                    let s1 = _mm_loadl_epi64(ks8.add((sg >> 7) & 127) as *const __m128i);
                    let s2 = _mm_loadl_epi64(ks8.add((sg >> 14) & 127) as *const __m128i);
                    let s3 = _mm_loadl_epi64(ks8.add((sg >> 21) & 127) as *const __m128i);
                    let sm = _mm256_set_m128i(_mm_unpacklo_epi64(s2, s3), _mm_unpacklo_epi64(s0, s1));

                    let ls = _mm256_set1_epi16(*ls16p.add(sg >> 28));
                    (aw, sm, ls)
                }
            }

            /// IQ2_XXS (ggml's format and tables): L1-resident 2 KB unsigned `IQ2XXS_GRID` + 1 KB pre-expanded
            /// `KSIGNS_SIGN8` (`{+1, -1}` bytes) replaces the 256 KB `iq2_signed` table and eliminates `abs_epi8`.
            /// All `IQ2XXS_GRID` magnitudes are strictly positive ({8, 25, 43}), so `sign(x, sm)` and
            /// `maddubs(aw, x)` are bit-for-bit identical to the former kernel. `T == 1` unrolls 2 rows per pass
            /// with prefetching to halve activation loads and improve ILP.
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn rows_iq2_xxs<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
                static LS16: [i16; 16] = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31];
                let grid = crate::iqgrid::IQ2XXS_GRID.as_ptr();
                let ks8 = KSIGNS_SIGN8.0.as_ptr();
                let ls16p = LS16.as_ptr();
                let nblk = cols / 256;
                let rb = nblk * 66;
                let mut r = 0;
                if T == 1 {
                    let tx = tp[0].x;
                    let td = tp[0].d;
                    while r + 1 < nr {
                        let mut acc0 = _mm256_setzero_ps();
                        let mut acc1 = _mm256_setzero_ps();
                        let row0 = unsafe { w.as_ptr().add(r * rb) };
                        let row1 = unsafe { row0.add(rb) };
                        for blk in 0..nblk {
                            unsafe {
                                let p0 = row0.add(66 * blk);
                                let p1 = row1.add(66 * blk);
                                if blk + 3 < nblk {
                                    _mm_prefetch(p0.add(198) as *const i8, _MM_HINT_T0);
                                    _mm_prefetch(p1.add(198) as *const i8, _MM_HINT_T0);
                                }
                                let xp = tx.add(256 * blk);
                                let mut tot0 = _mm256_setzero_si256();
                                let mut tot1 = _mm256_setzero_si256();
                                for ib in 0..8 {
                                    let xv = ld(xp.add(32 * ib));
                                    let (aw0, sm0, ls0) = iq2xxs_load_sub(grid, ks8, ls16p, p0, ib);
                                    let (aw1, sm1, ls1) = iq2xxs_load_sub(grid, ks8, ls16p, p1, ib);
                                    let x0 = _mm256_sign_epi8(xv, sm0);
                                    let x1 = _mm256_sign_epi8(xv, sm1);
                                    tot0 = _mm256_add_epi32(tot0, _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, x0), ls0));
                                    tot1 = _mm256_add_epi32(tot1, _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, x1), ls1));
                                }
                                let dw0 = _mm256_set1_ps(f16_ld(p0) * 0.125);
                                let dw1 = _mm256_set1_ps(f16_ld(p1) * 0.125);
                                let xd = _mm256_broadcast_ss(&*td.add(blk));
                                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot0), _mm256_mul_ps(dw0, xd), acc0);
                                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot1), _mm256_mul_ps(dw1, xd), acc1);
                            }
                        }
                        unsafe {
                            *out.add(r) = hsum(acc0);
                            *out.add(r + 1) = hsum(acc1);
                        }
                        r += 2;
                    }
                }
                while r < nr {
                    let mut acc = [_mm256_setzero_ps(); T];
                    let row = unsafe { w.as_ptr().add(r * rb) };
                    for blk in 0..nblk {
                        unsafe {
                            let p = row.add(66 * blk);
                            if blk + 3 < nblk {
                                _mm_prefetch(p.add(198) as *const i8, _MM_HINT_T0);
                            }
                            let mut tot = [_mm256_setzero_si256(); T];
                            for ib in 0..8 {
                                let (aw, sm, ls) = iq2xxs_load_sub(grid, ks8, ls16p, p, ib);
                                for j in 0..T {
                                    let x = _mm256_sign_epi8(ld(tp[j].x.add(256 * blk + 32 * ib)), sm);
                                    tot[j] = _mm256_add_epi32(tot[j], _mm256_madd_epi16(_mm256_maddubs_epi16(aw, x), ls));
                                }
                            }
                            let dw = _mm256_set1_ps(f16_ld(p) * 0.125);
                            for j in 0..T {
                                acc[j] = _mm256_fmadd_ps(
                                    _mm256_cvtepi32_ps(tot[j]),
                                    _mm256_mul_ps(dw, _mm256_broadcast_ss(&*tp[j].d.add(blk))),
                                    acc[j],
                                );
                            }
                        }
                    }
                    for j in 0..T {
                        unsafe { *out.add(j * os + r) = hsum(acc[j]) };
                    }
                    r += 1;
                }
            }

            /// Former 256 KB-table IQ2_XXS kernel, kept only as the bit-identity reference for `rows_iq2_xxs`.
            #[cfg(test)]
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn rows_iq2_xxs_v1<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
                let sg_t = iq2_signed().as_ptr();
                let rb = cols / 256 * 66;
                for r in 0..nr {
                    let mut acc = [_mm256_setzero_ps(); T];
                    for blk in 0..cols / 256 {
                        unsafe {
                            let p = w.as_ptr().add(r * rb + 66 * blk);
                            let mut tot = [_mm256_setzero_si256(); T];
                            for ib in 0..8 {
                                let g = std::ptr::read_unaligned(p.add(2 + 8 * ib) as *const u32) as u64;
                                let sg = std::ptr::read_unaligned(p.add(6 + 8 * ib) as *const u32) as u64;
                                let ix = if $pdep {
                                    _pdep_u64(g, 0x7f80_7f80_7f80_7f80) | _pdep_u64(sg, 0x007f_007f_007f_007f)
                                } else {
                                    (0..4).fold(0u64, |a, l| a | ((g >> (8 * l)) & 255) << (16 * l + 7) | ((sg >> (7 * l)) & 127) << (16 * l))
                                };
                                let e = |l: usize| *sg_t.add((ix >> (16 * l)) as u16 as usize);
                                let lo = _mm_set_epi64x(e(1) as i64, e(0) as i64);
                                let hi = _mm_set_epi64x(e(3) as i64, e(2) as i64);
                                let wv = _mm256_set_m128i(hi, lo);
                                let aw = _mm256_abs_epi8(wv);
                                let ls = _mm256_set1_epi16(2 * (sg >> 28) as i16 + 1);
                                for j in 0..T {
                                    let x = _mm256_sign_epi8(ld(tp[j].x.add(256 * blk + 32 * ib)), wv);
                                    tot[j] = _mm256_add_epi32(tot[j], _mm256_madd_epi16(_mm256_maddubs_epi16(aw, x), ls));
                                }
                            }
                            let dw = _mm256_set1_ps(f16_ld(p) * 0.125);
                            for j in 0..T {
                                acc[j] = _mm256_fmadd_ps(
                                    _mm256_cvtepi32_ps(tot[j]),
                                    _mm256_mul_ps(dw, _mm256_broadcast_ss(&*tp[j].d.add(blk))),
                                    acc[j],
                                );
                            }
                        }
                    }
                    for j in 0..T {
                        unsafe { *out.add(j * os + r) = hsum(acc[j]) };
                    }
                }
            }

            /// IQ1_S (ggml's format and table): per 32 weights four ternary codebook rows (2048 x 8 bytes, L1-resident),
            /// weights in {-1, 0, +1} so `sign(x, w)` already zeroes `w == 0` and negates `w == -1` without `abs(w)`.
            /// Since `2s + 1 <= 15`, `maddubs_epi16(2s + 1, sign(x, w))` sums across all 8 sub-blocks in `i16`
            /// (`8 * 15 * 256 = 30720 < 32767`, exact without saturation) with one `madd_epi16` per 256-block instead
            /// of eight; the +-1/8 shift is one `madd_epi16` per 256-block and row. `T == 1` unrolls 2 rows per pass
            /// to halve activation loads. Bit-for-bit identical to the former kernel.
            /// Decode all 32 11-bit IQ1_S grid indices, 8 unsigned scales (`2s+1`), and 8 signed shift scales
            /// (`+-(2s+1)`) for one 256-weight block using AVX2 (single 16-byte `qh` load, eliminating scalar
            /// bit-unpacking and `bextr` pressure on Zen 2).
            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn iq1s_decode_blk(
                p: *const u8,
                ca: __m256i,
                cb: __m256i,
                mul: __m256i,
                m0e: __m256i,
                k14: __m128i,
                k1: __m128i,
                ix: *mut u16,
                ls: *mut i8,
            ) -> __m128i {
                unsafe {
                    let qh = _mm_loadu_si128(p.add(34) as *const __m128i);
                    let h = _mm256_broadcastsi128_si256(qh);
                    let ha = _mm256_srli_epi16(_mm256_and_si256(_mm256_mullo_epi16(_mm256_shuffle_epi8(h, ca), mul), m0e), 1);
                    let hb = _mm256_srli_epi16(_mm256_and_si256(_mm256_mullo_epi16(_mm256_shuffle_epi8(h, cb), mul), m0e), 1);
                    let qa = _mm256_cvtepu8_epi16(_mm_loadu_si128(p.add(2) as *const __m128i));
                    let qb = _mm256_cvtepu8_epi16(_mm_loadu_si128(p.add(18) as *const __m128i));
                    _mm256_storeu_si256(ix as *mut __m256i, _mm256_or_si256(qa, ha));
                    _mm256_storeu_si256(ix.add(16) as *mut __m256i, _mm256_or_si256(qb, hb));
                    let ls16 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(qh, 11), k14), k1);
                    let ls8 = _mm_packus_epi16(ls16, ls16);
                    _mm_storel_epi64(ls as *mut __m128i, ls8);
                    _mm_sign_epi16(ls16, _mm_or_si128(qh, k1))
                }
            }

            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn iq1s_gather4(grid: *const u64, ix: *const u16) -> __m256i {
                unsafe {
                    let g0 = _mm_loadl_epi64(grid.add(*ix as usize) as *const __m128i);
                    let g1 = _mm_loadl_epi64(grid.add(*ix.add(1) as usize) as *const __m128i);
                    let g2 = _mm_loadl_epi64(grid.add(*ix.add(2) as usize) as *const __m128i);
                    let g3 = _mm_loadl_epi64(grid.add(*ix.add(3) as usize) as *const __m128i);
                    _mm256_set_m128i(_mm_unpacklo_epi64(g2, g3), _mm_unpacklo_epi64(g0, g1))
                }
            }

            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn iq1s_dsum128(psum: __m128i, sl16: __m128i) -> i32 {
                let v = _mm_madd_epi16(psum, sl16);
                let v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4e));
                _mm_cvtsi128_si32(_mm_add_epi32(v, _mm_shuffle_epi32(v, 0xb1)))
            }

            #[target_feature(enable = $feat)]
            pub(super) unsafe fn rows_iq1_s<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
                // Segment size S = 20 blocks (1 pass for DeepSeek cols = 5120, nblk = 20): separates the AVX2
                // index/scale decode (which needs 6 YMM constants) from the gather+dot loop (eliminating YMM
                // spills and store-to-load forwarding stalls on Zen 2).
                const S: usize = 20;
                let grid = crate::iqgrid::IQ1S_GRID.as_ptr();
                let ones16 = _mm256_set1_epi16(1);
                let ca = _mm256_setr_epi8(
                    0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3,
                    4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7,
                );
                let cb = _mm256_add_epi8(ca, _mm256_set1_epi8(8));
                let mul = _mm256_setr_epi16(512, 64, 8, 1, 512, 64, 8, 1, 512, 64, 8, 1, 512, 64, 8, 1);
                let m0e = _mm256_set1_epi16(0x0e00);
                let k14 = _mm_set1_epi16(14);
                let k1 = _mm_set1_epi16(1);
                let nblk = cols / 256;
                let rb = nblk * 50;
                let mut ix0 = std::mem::MaybeUninit::<[[u16; 32]; S]>::uninit();
                let mut ix1 = std::mem::MaybeUninit::<[[u16; 32]; S]>::uninit();
                let mut ls0b = std::mem::MaybeUninit::<[[i8; 8]; S]>::uninit();
                let mut ls1b = std::mem::MaybeUninit::<[[i8; 8]; S]>::uninit();
                let mut sl0 = std::mem::MaybeUninit::<[__m128i; S]>::uninit();
                let mut sl1 = std::mem::MaybeUninit::<[__m128i; S]>::uninit();
                let ix0p = ix0.as_mut_ptr() as *mut u16;
                let ix1p = ix1.as_mut_ptr() as *mut u16;
                let ls0p = ls0b.as_mut_ptr() as *mut i8;
                let ls1p = ls1b.as_mut_ptr() as *mut i8;
                let sl0p = sl0.as_mut_ptr() as *mut __m128i;
                let sl1p = sl1.as_mut_ptr() as *mut __m128i;
                let mut r = 0;
                if T == 1 {
                    let tx = tp[0].x;
                    let ts = tp[0].s;
                    let td = tp[0].d;
                    while r + 1 < nr {
                        let mut acc0 = _mm256_setzero_ps();
                        let mut acc1 = _mm256_setzero_ps();
                        let mut accd0 = 0f32;
                        let mut accd1 = 0f32;
                        let row0 = unsafe { w.as_ptr().add(r * rb) };
                        let row1 = unsafe { row0.add(rb) };
                        let mut b0 = 0;
                        while b0 < nblk {
                            let ns = (nblk - b0).min(S);
                            unsafe {
                                for k in 0..ns {
                                    let p0 = row0.add(50 * (b0 + k));
                                    let p1 = row1.add(50 * (b0 + k));
                                    if k + 4 < ns {
                                        _mm_prefetch(p0.add(200) as *const i8, _MM_HINT_T0);
                                        _mm_prefetch(p1.add(200) as *const i8, _MM_HINT_T0);
                                    }
                                    *sl0p.add(k) = iq1s_decode_blk(p0, ca, cb, mul, m0e, k14, k1, ix0p.add(32 * k), ls0p.add(8 * k));
                                    *sl1p.add(k) = iq1s_decode_blk(p1, ca, cb, mul, m0e, k14, k1, ix1p.add(32 * k), ls1p.add(8 * k));
                                }
                                for k in 0..ns {
                                    let blk = b0 + k;
                                    let p0 = row0.add(50 * blk);
                                    let p1 = row1.add(50 * blk);
                                    let xp = tx.add(256 * blk);
                                    let mut tot0 = _mm256_setzero_si256();
                                    let mut tot1 = _mm256_setzero_si256();
                                    let ixp0 = ix0p.add(32 * k);
                                    let ixp1 = ix1p.add(32 * k);
                                    let lsp0 = ls0p.add(8 * k);
                                    let lsp1 = ls1p.add(8 * k);
                                    for ib in 0..8 {
                                        let xv = ld(xp.add(32 * ib));
                                        let wv0 = iq1s_gather4(grid, ixp0.add(4 * ib));
                                        let wv1 = iq1s_gather4(grid, ixp1.add(4 * ib));
                                        let ls0 = _mm256_set1_epi8(*lsp0.add(ib));
                                        let ls1 = _mm256_set1_epi8(*lsp1.add(ib));
                                        tot0 = _mm256_add_epi16(tot0, _mm256_maddubs_epi16(ls0, _mm256_sign_epi8(xv, wv0)));
                                        tot1 = _mm256_add_epi16(tot1, _mm256_maddubs_epi16(ls1, _mm256_sign_epi8(xv, wv1)));
                                    }
                                    let s16 = _mm256_loadu_si256(ts.add(16 * blk) as *const __m256i);
                                    let psum = _mm_hadd_epi16(_mm256_castsi256_si128(s16), _mm256_extracti128_si256(s16, 1));
                                    let dt = *td.add(blk);
                                    let dd0 = f16_ld(p0) * dt;
                                    let dd1 = f16_ld(p1) * dt;
                                    acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(tot0, ones16)), _mm256_set1_ps(dd0), acc0);
                                    acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(tot1, ones16)), _mm256_set1_ps(dd1), acc1);
                                    accd0 += dd0 * 0.125 * iq1s_dsum128(psum, *sl0p.add(k)) as f32;
                                    accd1 += dd1 * 0.125 * iq1s_dsum128(psum, *sl1p.add(k)) as f32;
                                }
                            }
                            b0 += ns;
                        }
                        unsafe {
                            *out.add(r) = hsum(acc0) + accd0;
                            *out.add(r + 1) = hsum(acc1) + accd1;
                        }
                        r += 2;
                    }
                }
                while r < nr {
                    let mut acc = [_mm256_setzero_ps(); T];
                    let mut accd = [0f32; T];
                    let row = unsafe { w.as_ptr().add(r * rb) };
                    let mut b0 = 0;
                    while b0 < nblk {
                        let ns = (nblk - b0).min(S);
                        unsafe {
                            for k in 0..ns {
                                let p = row.add(50 * (b0 + k));
                                if k + 4 < ns {
                                    _mm_prefetch(p.add(200) as *const i8, _MM_HINT_T0);
                                }
                                *sl0p.add(k) = iq1s_decode_blk(p, ca, cb, mul, m0e, k14, k1, ix0p.add(32 * k), ls0p.add(8 * k));
                            }
                            for k in 0..ns {
                                let blk = b0 + k;
                                let p = row.add(50 * blk);
                                let mut tot16 = [_mm256_setzero_si256(); T];
                                let ixp = ix0p.add(32 * k);
                                let lsp = ls0p.add(8 * k);
                                for ib in 0..8 {
                                    let wv = iq1s_gather4(grid, ixp.add(4 * ib));
                                    let ls8 = _mm256_set1_epi8(*lsp.add(ib));
                                    for j in 0..T {
                                        let x = _mm256_sign_epi8(ld(tp[j].x.add(256 * blk + 32 * ib)), wv);
                                        tot16[j] = _mm256_add_epi16(tot16[j], _mm256_maddubs_epi16(ls8, x));
                                    }
                                }
                                let dw = f16_ld(p);
                                for j in 0..T {
                                    let dd = dw * *tp[j].d.add(blk);
                                    let tot = _mm256_madd_epi16(tot16[j], ones16);
                                    acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot), _mm256_set1_ps(dd), acc[j]);
                                    let s16 = _mm256_loadu_si256(tp[j].s.add(16 * blk) as *const __m256i);
                                    let psum = _mm_hadd_epi16(_mm256_castsi256_si128(s16), _mm256_extracti128_si256(s16, 1));
                                    accd[j] += dd * 0.125 * iq1s_dsum128(psum, *sl0p.add(k)) as f32;
                                }
                            }
                        }
                        b0 += ns;
                    }
                    for j in 0..T {
                        unsafe { *out.add(j * os + r) = hsum(acc[j]) + accd[j] };
                    }
                    r += 1;
                }
            }

            /// IQ2_XS: per 8 weights a u16 (9-bit index into the 512-row magnitude grid, 7-bit ksigns index); per 16 weights a
            /// 4-bit scale s (weight = d (2s + 1) / 8 x magnitude x sign). Signs become a byte mask (broadcast, and, cmpeq) for
            /// sign(x, mask | 1); |w| x x by maddubs, madd by the two 16-weight scales.
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn rows_iq2_xs<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
                let grid = crate::iqgrid::IQ2XS_GRID.as_ptr();
                let ks = crate::iqgrid::KSIGNS_IQ2XS.as_ptr();
                let rb = cols / 256 * 74;
                let rep = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0);
                let bits = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
                let one = _mm256_set1_epi8(1);
                // i16 lane l of the scale vector: byte 2 ib (low 8 lanes = first 16 weights) or 2 ib + 1, high byte zero
                let lsi = _mm256_set_epi64x(0x8001_8001_8001_8001u64 as i64, 0x8001_8001_8001_8001u64 as i64, 0x8000_8000_8000_8000u64 as i64, 0x8000_8000_8000_8000u64 as i64);
                for r in 0..nr {
                    let mut acc = [_mm256_setzero_ps(); T];
                    for blk in 0..cols / 256 {
                        unsafe {
                            let p = w.as_ptr().add(r * rb + 74 * blk);
                            let mut tot = [_mm256_setzero_si256(); T];
                            let lsb = {
                                // 2s + 1 per 16 weights as bytes (lo, hi of each 32), in both lanes
                                let sc8 = _mm_loadl_epi64(p.add(66) as *const __m128i);
                                let m = _mm_set1_epi8(15);
                                let v = _mm_unpacklo_epi8(_mm_and_si128(sc8, m), _mm_and_si128(_mm_srli_epi16(sc8, 4), m));
                                _mm256_broadcastsi128_si256(_mm_add_epi8(_mm_add_epi8(v, v), _mm_set1_epi8(1)))
                            };
                            for ib in 0..8 {
                                let q = std::ptr::read_unaligned(p.add(2 + 8 * ib) as *const u64);
                                let e = |l: usize| *grid.add(((q >> (16 * l)) & 511) as usize);
                                let sg = |l: usize| *ks.add(((q >> (16 * l + 9)) & 127) as usize) as u32;
                                let wv = _mm256_set_epi64x(e(3) as i64, e(2) as i64, e(1) as i64, e(0) as i64);
                                let sb = sg(0) | sg(1) << 8 | sg(2) << 16 | sg(3) << 24;
                                let m = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(sb as i32), rep), bits), bits);
                                let sm = _mm256_or_si256(m, one);
                                let ls = _mm256_shuffle_epi8(lsb, _mm256_add_epi8(lsi, _mm256_set1_epi8(2 * ib as i8)));
                                for j in 0..T {
                                    let x = _mm256_sign_epi8(ld(tp[j].x.add(256 * blk + 32 * ib)), sm);
                                    tot[j] = _mm256_add_epi32(tot[j], _mm256_madd_epi16(_mm256_maddubs_epi16(wv, x), ls));
                                }
                            }
                            let dw = _mm256_set1_ps(f16_ld(p) * 0.125);
                            for j in 0..T {
                                acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot[j]), _mm256_mul_ps(dw, _mm256_broadcast_ss(&*tp[j].d.add(blk))), acc[j]);
                            }
                        }
                    }
                    for j in 0..T {
                        unsafe { *out.add(j * os + r) = hsum(acc[j]) };
                    }
                }
            }

            /// IQ2_S: per 8 weights a 10-bit index into the 1024-row magnitude grid (low byte in qs, 2 bits in qh) and an
            /// explicit sign byte; scales as IQ2_XS.
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn rows_iq2_s<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
                let grid = crate::iqgrid::IQ2S_GRID.as_ptr();
                let rb = cols / 256 * 82;
                let rep = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0);
                let bits = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
                let one = _mm256_set1_epi8(1);
                // i16 lane l of the scale vector: byte 2 ib (low 8 lanes = first 16 weights) or 2 ib + 1, high byte zero
                let lsi = _mm256_set_epi64x(0x8001_8001_8001_8001u64 as i64, 0x8001_8001_8001_8001u64 as i64, 0x8000_8000_8000_8000u64 as i64, 0x8000_8000_8000_8000u64 as i64);
                for r in 0..nr {
                    let mut acc = [_mm256_setzero_ps(); T];
                    for blk in 0..cols / 256 {
                        unsafe {
                            let p = w.as_ptr().add(r * rb + 82 * blk);
                            let mut tot = [_mm256_setzero_si256(); T];
                            let lsb = {
                                // 2s + 1 per 16 weights as bytes (lo, hi of each 32), in both lanes
                                let sc8 = _mm_loadl_epi64(p.add(74) as *const __m128i);
                                let m = _mm_set1_epi8(15);
                                let v = _mm_unpacklo_epi8(_mm_and_si128(sc8, m), _mm_and_si128(_mm_srli_epi16(sc8, 4), m));
                                _mm256_broadcastsi128_si256(_mm_add_epi8(_mm_add_epi8(v, v), _mm_set1_epi8(1)))
                            };
                            for ib in 0..8 {
                                let qs = std::ptr::read_unaligned(p.add(2 + 4 * ib) as *const u32) as usize;
                                let qh = *p.add(66 + ib) as usize;
                                let e = |l: usize| *grid.add((qs >> (8 * l)) & 255 | (qh << (8 - 2 * l)) & 0x300);
                                let wv = _mm256_set_epi64x(e(3) as i64, e(2) as i64, e(1) as i64, e(0) as i64);
                                let sb = std::ptr::read_unaligned(p.add(34 + 4 * ib) as *const i32);
                                let m = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(sb), rep), bits), bits);
                                let sm = _mm256_or_si256(m, one);
                                let ls = _mm256_shuffle_epi8(lsb, _mm256_add_epi8(lsi, _mm256_set1_epi8(2 * ib as i8)));
                                for j in 0..T {
                                    let x = _mm256_sign_epi8(ld(tp[j].x.add(256 * blk + 32 * ib)), sm);
                                    tot[j] = _mm256_add_epi32(tot[j], _mm256_madd_epi16(_mm256_maddubs_epi16(wv, x), ls));
                                }
                            }
                            let dw = _mm256_set1_ps(f16_ld(p) * 0.125);
                            for j in 0..T {
                                acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot[j]), _mm256_mul_ps(dw, _mm256_broadcast_ss(&*tp[j].d.add(blk))), acc[j]);
                            }
                        }
                    }
                    for j in 0..T {
                        unsafe { *out.add(j * os + r) = hsum(acc[j]) };
                    }
                }
            }

            /// Q8_0: |w| x sign(x, w).
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn rows_q8_0<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
                let rb = cols / 32 * 34;
                for r in 0..nr {
                    let mut acc = [_mm256_setzero_ps(); T];
                    for b in 0..cols / 32 {
                        unsafe {
                            let p = w.as_ptr().add(r * rb + 34 * b);
                            let q = _mm256_loadu_si256(p.add(2) as *const __m256i);
                            let aq = _mm256_sign_epi8(q, q);
                            let dw = _mm256_set1_ps(f16_ld(p));
                            for j in 0..T {
                                let t = &tp[j];
                                let xs = _mm256_sign_epi8(ld(t.x.add(32 * b)), q);
                                let s = dp(_mm256_setzero_si256(), aq, xs);
                                acc[j] = _mm256_fmadd_ps(
                                    _mm256_cvtepi32_ps(s),
                                    _mm256_mul_ps(dw, _mm256_broadcast_ss(&*t.d.add(b / 8))),
                                    acc[j],
                                );
                            }
                        }
                    }
                    for j in 0..T {
                        unsafe { *out.add(j * os + r) = hsum(acc[j]) };
                    }
                }
            }
        }
    };
}

isa_kernels!(vnni, "avx2,avxvnni,fma,f16c,bmi2", true, |s, a, b| _mm256_dpbusd_avx_epi32(s, a, b));
isa_kernels!(vnni512, "avx2,avx512vnni,avx512vl,fma,f16c,bmi2", true, |s, a, b| _mm256_dpbusd_epi32(s, a, b));
isa_kernels!(avx2, "avx2,fma,f16c", false, |s, a, b| _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_maddubs_epi16(a, b), _mm256_set1_epi16(1))));

#[cfg(test)]
pub mod tests {
    use super::*;
    use half::f16;

    pub struct Rng(pub u64);
    impl Rng {
        pub fn u64(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        pub fn f32(&mut self) -> f32 {
            (self.u64() >> 40) as f32 / (1u64 << 24) as f32
        }
        pub fn normal(&mut self) -> f32 {
            let (a, b) = (self.f32().max(1e-7), self.f32());
            (-2.0 * a.ln()).sqrt() * (std::f32::consts::TAU * b).cos()
        }
    }

    /// Random rows: random codes, fp16 scales in a sane range.
    pub fn rand_rows(ty: GType, nr: usize, cols: usize, rng: &mut Rng) -> Vec<u8> {
        let mut v: Vec<u8> = (0..ty.row_bytes(cols) * nr).map(|_| rng.u64() as u8).collect();
        fix_scales(ty, &mut v, rng);
        v
    }

    pub fn fix_scales(ty: GType, v: &mut [u8], rng: &mut Rng) {
        let (_, bs) = ty.block();
        let at = match ty {
            GType::Q2_0 | GType::Q8_0 | GType::Iq2Xxs | GType::Iq2Xs | GType::Iq2S | GType::Iq1S => 0,
            GType::Ptq1_0 => 26,
            GType::Q3K => 108,
            GType::Q2K => 80,
            GType::Iq3Xxs => 0,
            _ => unreachable!(),
        };
        let range = if ty == GType::Q3K { 0.002 } else { 0.05 };
        for blk in v.chunks_exact_mut(bs) {
            let d = f16::from_f32(range * (0.5 + rng.f32()));
            blk[at..at + 2].copy_from_slice(&d.to_le_bytes());
            if ty == GType::Q2K { blk[82..84].copy_from_slice(&f16::from_f32(0.015 * rng.f32()).to_le_bytes()); }
        }
    }

    fn rel(a: &[f32], b: &[f32]) -> f64 {
        let num: f64 = a.iter().zip(b).map(|(&x, &y)| ((x - y) as f64).powi(2)).sum();
        let den: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum();
        (num / den).sqrt()
    }

    pub fn f32_ref(ty: GType, rows: &[u8], cols: usize, x: &[f32]) -> Vec<f32> {
        let rb = ty.row_bytes(cols);
        let mut w = vec![0f32; cols];
        rows.chunks_exact(rb)
            .map(|row| {
                dequant_row(ty, row, &mut w);
                w.iter().zip(x).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() as f32
            })
            .collect()
    }

    /// the SIMD instruction sets this CPU runs
    fn simd_isas() -> Vec<Isa> {
        let v: Vec<Isa> = [Isa::Vnni, Isa::Vnni512, Isa::Avx2].into_iter().filter(|i| i.supported()).collect();
        assert!(!v.is_empty(), "test box lacks AVX2");
        v
    }

    #[test]
    fn kernels_match_scalar() {
        for isa in simd_isas() {
            kernels_match_scalar_on(isa);
        }
    }

    fn kernels_match_scalar_on(isa: Isa) {
        let mut rng = Rng(0x9e3779b97f4a7c15);
        for ty in [GType::Q2K, GType::Iq3Xxs, GType::Q2_0, GType::Ptq1_0, GType::Q3K, GType::Q8_0, GType::Iq2Xxs, GType::Iq2Xs, GType::Iq2S, GType::Iq1S] {
            for &cols in &[5120usize, 2304] {
                for t in [1usize, 3, 6, 8, 11] {
                    let nr = 37;
                    let rows = rand_rows(ty, nr, cols, &mut rng);
                    let x: Vec<f32> = (0..t * cols).map(|_| rng.normal()).collect();
                    let act = QAct::new(&x, t, cols, &[ty]);
                    let toks: Vec<usize> = (0..t).collect();
                    let (mut simd, mut sc) = (vec![0f32; t * nr], vec![0f32; t * nr]);
                    dot_rows_isa(isa, ty, &rows, cols, &act, &toks, &mut simd, nr);
                    dot_rows_scalar(ty, &rows, cols, &act, &toks, &mut sc, nr);
                    let e_sc = rel(&simd, &sc);
                    let reff: Vec<f32> = (0..t)
                        .flat_map(|j| f32_ref(ty, &rows, cols, &x[j * cols..(j + 1) * cols]))
                        .collect();
                    let e_f32 = rel(&simd, &reff);
                    if t == 6 {
                        println!("{isa:?} {ty:?} cols {cols} T {t}: vs int8 scalar {e_sc:.2e}, vs f32 {e_f32:.2e}");
                    }
                    assert!(e_sc < 1e-6, "{isa:?} {ty:?} cols {cols} T {t}: {e_sc}");
                    assert!(e_f32 < 2e-2, "{isa:?} {ty:?} cols {cols} T {t}: {e_f32}");
                }
            }
        }
    }

    /// IQ1_S: every codebook entry is strictly in {-1, 0, +1}, rows computed together match each one alone bit for
    /// bit, and the output matches the former kernel (c535dfc) bit for bit by hash (and across odd/even row counts
    /// and extreme scales/activations).
    #[test]
    fn iq1s_rows_together_or_alone() {
        for &entry in &crate::iqgrid::IQ1S_GRID {
            for b in entry.to_le_bytes() {
                assert!(matches!(b as i8, -1 | 0 | 1), "unexpected IQ1S_GRID weight {}", b as i8);
            }
        }
        for isa in simd_isas() {
            let mut hash = 0xcbf2_9ce4_8422_2325u64;
            let mut rng = Rng(0x1df0_9a3c_77e1_0b55);
            for &cols in &[5120usize, 2304] {
                for t in 1..=MAX_T {
                    let nr = 31;
                    let rows = rand_rows(GType::Iq1S, nr, cols, &mut rng);
                    let x: Vec<f32> = (0..t * cols).map(|_| rng.normal()).collect();
                    let act = QAct::new(&x, t, cols, &[GType::Iq1S]);
                    let toks: Vec<usize> = (0..t).collect();
                    let (mut all, mut one) = (vec![0f32; t * nr], vec![0f32; t * nr]);
                    dot_rows_isa(isa, GType::Iq1S, &rows, cols, &act, &toks, &mut all, nr);
                    for j in 0..t {
                        dot_rows_isa(isa, GType::Iq1S, &rows, cols, &act, &[j], &mut one[j * nr..], nr);
                    }
                    for (a, b) in all.iter().zip(&one) {
                        assert_eq!(a.to_bits(), b.to_bits(), "{isa:?} cols {cols} T {t}");
                        hash = (hash ^ a.to_bits() as u64).wrapping_mul(0x100_0000_01b3);
                    }
                }
            }
            println!("{isa:?} hash {hash:#018x}");
            if isa == Isa::Avx2 {
                assert_eq!(hash, 0xf57c_a44b_1f84_9daa, "not the numbers of the former kernel (c535dfc)");
            }
        }
        // Extreme values: max scale (l1=15), deterministic all +1 (grid idx 2047) and all -1 (grid idx 0) weights,
        // max-magnitude int8 activations (+-127) aligned constructively across all 8 sub-blocks so every i16 accumulator
        // lane reaches +-30,480 (= 8 * 15 * 254 < 32,767) without overflow/saturation, for odd & even nr.
        assert_eq!(crate::iqgrid::IQ1S_GRID[0], 0xffff_ffff_ffff_ffff, "grid idx 0 must be all -1");
        assert_eq!(crate::iqgrid::IQ1S_GRID[2047], 0x0101_0101_0101_0101, "grid idx 2047 must be all +1");
        for isa in simd_isas() {
            for &nr in &[1usize, 2, 3, 16, 17, 64] {
                let cols = 512;
                let nblk = cols / 256;
                for pattern in 0..3 {
                    let mut rows = vec![0u8; nr * nblk * 50];
                    for blk in rows.chunks_exact_mut(50) {
                        // f16 +1.0 super-scale (0x3c00)
                        blk[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
                        for ib in 0..8 {
                            // pattern 0: all +1 (max positive i16 sum +30,480)
                            // pattern 1: all -1 (max negative i16 sum -30,480)
                            // pattern 2: alternating +1/-1 per sub-block, matched by x sign per 32-elt sub-block
                            let all_pos = match pattern {
                                0 => true,
                                1 => false,
                                _ => ib % 2 == 0,
                            };
                            let (qs_byte, qh_grid_bits): (u8, u16) = if all_pos { (0xff, 0x0fff) } else { (0x00, 0x0000) };
                            blk[2 + 4 * ib..6 + 4 * ib].fill(qs_byte);
                            let sign = if ib % 2 == 0 { 0x8000u16 } else { 0 };
                            let qh = sign | (7u16 << 12) | qh_grid_bits;
                            blk[34 + 2 * ib..36 + 2 * ib].copy_from_slice(&qh.to_le_bytes());
                        }
                    }
                    let x: Vec<f32> = (0..cols)
                        .map(|i| match pattern {
                            2 => if ((i % 256) / 32) % 2 == 0 { 1.0 } else { -1.0 },
                            _ => 1.0,
                        })
                        .collect();
                    let act = QAct::new(&x, 1, cols, &[GType::Iq1S]);
                    let (mut simd, mut sc) = (vec![0f32; nr], vec![0f32; nr]);
                    dot_rows_isa(isa, GType::Iq1S, &rows, cols, &act, &[0], &mut simd, nr);
                    dot_rows_scalar(GType::Iq1S, &rows, cols, &act, &[0], &mut sc, nr);
                    // Base term: 2 blocks * 256 weights * l1=15 * |w*x|=1 = +-7680 (each i16 lane hits +-30,480).
                    // Shift term: cancels to 0 on patterns 0/1 (alternating shift signs, constant x),
                    // and equals -960 on pattern 2 (both shift sign and x alternate per sub-block) -> 6720.
                    let expected = match pattern {
                        0 => 7680.0f32,
                        1 => -7680.0f32,
                        _ => 6720.0f32,
                    };
                    for r in 0..nr {
                        assert!(
                            (sc[r] - expected).abs() < 1e-2,
                            "pattern={pattern} expected {expected} (full i16 accumulator ceiling), got {}",
                            sc[r]
                        );
                    }
                    let e = rel(&simd, &sc);
                    assert!(e < 1e-6, "{isa:?} extreme pattern={pattern} nr={nr}: rel err {e}");
                }
            }
        }
    }

    /// The L1-resident 3 KB IQ2_XXS kernel (2 KB unsigned `IQ2XXS_GRID` + 1 KB `KSIGNS_SIGN8` + 2-row T=1 unrolling)
    /// must reproduce the former 256 KB-table `rows_iq2_xxs_v1` bit for bit across random, extreme, and odd/even row
    /// counts, and match `T=1` vs batched `T>1` bit for bit.
    #[test]
    fn iq2xxs_l1_bit_identical_to_v1() {
        // Verify KSIGNS_SIGN8 matches KSIGNS_IQ2XS and every IQ2XXS_GRID byte is strictly positive (<= 43).
        for (si, (&sb, &w)) in crate::iqgrid::KSIGNS_IQ2XS.iter().zip(&KSIGNS_SIGN8.0).enumerate() {
            let bytes = w.to_le_bytes();
            for (j, &b) in bytes.iter().enumerate() {
                let want = if (sb >> j) & 1 != 0 { 0xffu8 } else { 0x01u8 };
                assert_eq!(b, want, "KSIGNS_SIGN8[{si}] byte {j}");
            }
        }
        for (gi, &g) in crate::iqgrid::IQ2XXS_GRID.iter().enumerate() {
            for b in g.to_le_bytes() {
                assert!((1..=43).contains(&b), "IQ2XXS_GRID[{gi}] unexpected byte {b}");
            }
        }
        for isa in simd_isas() {
            let mut hash_v1 = 0xcbf2_9ce4_8422_2325u64;
            let mut hash_v2 = 0xcbf2_9ce4_8422_2325u64;
            let mut rng = Rng(0x7a3d_91c4_e5b2_0f89);
            for mode in 0..4 {
                for &cols in &[5120usize, 2304] {
                    let nrs: &[usize] = if mode == 0 { &[1, 2, 3, 29, 32] } else { &[1, 17, 29] };
                    for &nr in nrs {
                        let ts: &[usize] = if nr == 29 { &[1, 2, 3, 4, 5, 6, 7, 8] } else { &[1, 3] };
                        for &t in ts {
                            let mut rows = rand_rows(GType::Iq2Xxs, nr, cols, &mut rng);
                            for blk in rows.chunks_exact_mut(66) {
                                match mode {
                                    1 => blk[2..66].fill(0xff), // max scale (15 -> ls=31), grid=255, all-neg signs
                                    2 => blk[2..66].fill(0x00), // min scale (0 -> ls=1), grid=0, all-pos signs
                                    3 => blk[1] |= 0x80,        // negative f16 super-scale d
                                    _ => {}
                                }
                            }
                            let mut x: Vec<f32> = (0..t * cols).map(|_| rng.normal()).collect();
                            if mode == 1 {
                                for (i, v) in x.iter_mut().enumerate() {
                                    *v = if i % 3 == 0 { 1.0 } else if i % 3 == 1 { -1.0 } else { 0.0 };
                                }
                            }
                            let act = QAct::new(&x, t, cols, &[GType::Iq2Xxs]);
                            let mut tp = [Tok { x: std::ptr::null(), o: std::ptr::null(), s: std::ptr::null(), d: std::ptr::null() }; MAX_T];
                            for (j, p) in tp.iter_mut().enumerate().take(t) {
                                *p = act.tok(j, GType::Iq2Xxs);
                            }
                            let (mut a, mut b) = (vec![0f32; t * nr], vec![0f32; t * nr]);
                            macro_rules! both {
                                ($m:ident, $n:literal) => {
                                    unsafe {
                                        $m::rows_iq2_xxs_v1::<$n>(&rows, nr, cols, &tp, a.as_mut_ptr(), nr);
                                        $m::rows_iq2_xxs::<$n>(&rows, nr, cols, &tp, b.as_mut_ptr(), nr);
                                    }
                                };
                            }
                            macro_rules! by_t {
                                ($m:ident) => {
                                    match t {
                                        1 => both!($m, 1),
                                        2 => both!($m, 2),
                                        3 => both!($m, 3),
                                        4 => both!($m, 4),
                                        5 => both!($m, 5),
                                        6 => both!($m, 6),
                                        7 => both!($m, 7),
                                        _ => both!($m, 8),
                                    }
                                };
                            }
                            match isa {
                                Isa::Vnni => by_t!(vnni),
                                Isa::Vnni512 => by_t!(vnni512),
                                _ => by_t!(avx2),
                            }
                            for i in 0..t * nr {
                                assert_eq!(
                                    a[i].to_bits(),
                                    b[i].to_bits(),
                                    "{isa:?} mode {mode} cols {cols} nr {nr} T {t} i {i}: {} vs {}",
                                    a[i],
                                    b[i]
                                );
                                hash_v1 = (hash_v1 ^ a[i].to_bits() as u64).wrapping_mul(0x100_0000_01b3);
                                hash_v2 = (hash_v2 ^ b[i].to_bits() as u64).wrapping_mul(0x100_0000_01b3);
                            }
                            // Also verify batched T>1 matches individual T=1 calls bit for bit (2-row unroll path)
                            if t > 1 {
                                let mut one = vec![0f32; t * nr];
                                for j in 0..t {
                                    dot_rows_isa(isa, GType::Iq2Xxs, &rows, cols, &act, &[j], &mut one[j * nr..], nr);
                                }
                                for i in 0..t * nr {
                                    assert_eq!(b[i].to_bits(), one[i].to_bits(), "{isa:?} T={t} vs T=1 mismatch at {i}");
                                }
                            }
                        }
                    }
                }
            }
            println!("{isa:?} IQ2_XXS hash v1={hash_v1:#018x} v2={hash_v2:#018x}");
            assert_eq!(hash_v1, hash_v2);
            if isa == Isa::Avx2 {
                assert_eq!(hash_v2, 0x6498_c3b5_aaea_50a4, "IQ2_XXS hash drifted from v1 baseline");
            }
        }
    }

    /// The register-built Q2_K kernel must reproduce the former scalar build bit for bit (same bytes into `dp`,
    /// same lane sums), including saturated scales/codes, zero scales, negative d/dmin and extreme activations.
    #[test]
    fn q2k_v2_bit_identical_to_v1() {
        let mut rng = Rng(0x51ed_270b_9a3c_4e1d);
        for isa in simd_isas() {
            for mode in 0..4 {
                for &cols in &[5120usize, 2304] {
                    for t in 1..=MAX_T {
                        let nr = 29;
                        let mut rows = rand_rows(GType::Q2K, nr, cols, &mut rng);
                        for blk in rows.chunks_exact_mut(84) {
                            match mode {
                                1 => blk[..80].fill(0xff),
                                2 => blk[..16].fill(0),
                                3 => { blk[81] |= 0x80; blk[83] |= 0x80; } // negative d, dmin
                                _ => {}
                            }
                        }
                        let mut x: Vec<f32> = (0..t * cols).map(|_| rng.normal()).collect();
                        if mode == 1 { for (i, v) in x.iter_mut().enumerate() { *v = if i % 3 == 0 { 1.0 } else if i % 3 == 1 { -1.0 } else { 0.0 }; } }
                        let act = QAct::new(&x, t, cols, &[GType::Q2K]);
                        let mut tp = [Tok { x: std::ptr::null(), o: std::ptr::null(), s: std::ptr::null(), d: std::ptr::null() }; MAX_T];
                        for (j, p) in tp.iter_mut().enumerate().take(t) { *p = act.tok(j, GType::Q2K); }
                        let (mut a, mut b) = (vec![0f32; t * nr], vec![0f32; t * nr]);
                        macro_rules! both {
                            ($m:ident, $n:literal) => { unsafe {
                                $m::rows_q2_k_v1::<$n>(&rows, nr, cols, &tp, a.as_mut_ptr(), nr);
                                $m::rows_q2_k::<$n>(&rows, nr, cols, &tp, b.as_mut_ptr(), nr);
                            } };
                        }
                        macro_rules! by_t {
                            ($m:ident) => { match t { 1 => both!($m, 1), 2 => both!($m, 2), 3 => both!($m, 3), 4 => both!($m, 4),
                                5 => both!($m, 5), 6 => both!($m, 6), 7 => both!($m, 7), _ => both!($m, 8) } };
                        }
                        match isa { Isa::Vnni => by_t!(vnni), Isa::Vnni512 => by_t!(vnni512), _ => by_t!(avx2) }
                        for i in 0..t * nr {
                            assert_eq!(a[i].to_bits(), b[i].to_bits(), "{isa:?} mode {mode} cols {cols} T {t} i {i}: {} vs {}", a[i], b[i]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn quantize_simd_matches_scalar() {
        let mut rng = Rng(3);
        let (t, n) = (3, 2304);
        let tys = [GType::Q2_0, GType::Ptq1_0, GType::Q3K];
        let mut x: Vec<f32> = (0..t * n).map(|_| rng.normal() * 3.0).collect();
        x[300..556].fill(0.0); // an all-zero block
        x[5] = 1e4; // an outlier
        for isa in simd_isas() {
            let mut a = QAct::default();
            a.reset(t, n, &tys);
            let r = a.raw();
            for tok in 0..t {
                for blk in 0..n / QK {
                    let xb: &[f32; QK] = x[tok * n + blk * QK..][..QK].try_into().unwrap();
                    unsafe {
                        match isa {
                            Isa::Vnni => vnni::quantize_block(&r, tok, blk, xb),
                            Isa::Vnni512 => vnni512::quantize_block(&r, tok, blk, xb),
                            _ => avx2::quantize_block(&r, tok, blk, xb),
                        }
                    }
                }
            }
            quantize_matches_scalar(&a, &x, t, n, &tys);
        }
    }

    fn quantize_matches_scalar(a: &QAct, x: &[f32], t: usize, n: usize, tys: &[GType]) {
        let mut b = QAct::default();
        b.reset(t, n, tys);
        let r = b.raw();
        for tok in 0..t {
            for blk in 0..n / QK {
                let xb: &[f32; QK] = x[tok * n + blk * QK..][..QK].try_into().unwrap();
                unsafe { r.quantize_block_scalar(tok, blk, xb) };
            }
        }
        assert_eq!(a.d, b.d);
        assert_eq!(a.q, b.q);
        assert_eq!(a.s16, b.s16);
        assert_eq!(a.q2, b.q2);
        assert_eq!(a.q2n, b.q2n);
        assert_eq!(a.t1, b.t1);
        assert_eq!(a.t1n, b.t1n);
    }

    #[test]
    fn selected_tokens_and_stride() {
        let mut rng = Rng(7);
        let (ty, cols, nr) = (GType::Q2_0, 2304, 5);
        let rows = rand_rows(ty, nr, cols, &mut rng);
        let x: Vec<f32> = (0..4 * cols).map(|_| rng.normal()).collect();
        let act = QAct::new(&x, 4, cols, &[ty, GType::Ptq1_0]);
        let mut all = vec![0f32; 4 * nr];
        dot_rows(ty, &rows, cols, &act, &mut all);
        let mut sel = vec![0f32; 2 * 9];
        dot_rows_sel(ty, &rows, cols, &act, &[3, 1], &mut sel, 9);
        assert_eq!(&sel[..nr], &all[3 * nr..4 * nr]);
        assert_eq!(&sel[9..9 + nr], &all[nr..2 * nr]);
    }

    #[test]
    fn ptq1_tail_block() {
        // last block of a slice is read through the 32-byte tail copy
        let mut rng = Rng(11);
        let (ty, cols) = (GType::Ptq1_0, 2304);
        let rows = rand_rows(ty, 1, cols, &mut rng);
        let x: Vec<f32> = (0..cols).map(|_| rng.normal()).collect();
        let act = QAct::new(&x, 1, cols, &[ty]);
        let (mut a, mut b) = ([0f32], [0f32]);
        dot_rows(ty, &rows, cols, &act, &mut a);
        dot_rows_scalar(ty, &rows, cols, &act, &[0], &mut b, 1);
        assert!((a[0] - b[0]).abs() <= 1e-5 * b[0].abs().max(1.0));
    }
}
