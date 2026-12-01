//! Five-trit row-scaled matrices: one i8 code in `[-121, 121]` per weight
//! plus one per-row scale (unsigned Q32.32).
//!
//! `value(r, c) = data[r * cols + c] * scales_q32[r] / 2^32`. Int8-class
//! precision at one byte per weight, exact integer accumulation, one scale
//! multiply per row: half the bytes per weight of TQ1.9.
//! [`RowScaledTQ19`](super::RowScaledTQ19) is the same construction with ten
//! trits in an i16; this one trades precision for half the bytes streamed per
//! output element.
//!
//! Every kernel computes the same integer `sum(code * x)` per row before the
//! row scale, whichever path it takes (scalar, AVX2 on split halves, the
//! 4x4 register tile), so the matvec forms agree bit for bit.
//!
//! Profile support: realtime (i32 activations, any `GMATH_FRAC_BITS`). The
//! SIMD kernels split a 32-bit activation into 16-bit halves.


use g_math::fixed_point::{Fixed, FixedNum};
use crate::exact::Rounding;
use rayon::prelude::*;

/// Largest code: `(3^5 - 1) / 2`.
pub const TQ5_MAX: i8 = 121;
/// The wide output keeps `FRAC_BITS` extra fractional bits: the Q32.32 scale
/// is shifted out by `32 - FRAC_BITS` instead of 32.

/// A row-major matrix of five-trit codes with a per-row scale.
///
/// Value of entry `(r, c)` = `data[r * cols + c] * scales_q32[r] / 2^32`.
#[derive(Clone)]
pub struct RowScaledTQ5 {
    rows: usize,
    cols: usize,
    data: Vec<i8>,
    scales_q32: Vec<u64>,
    /// Output rounding (see [`Rounding`]).
    rounding: Rounding,
}

/// An activation vector split into signed 16-bit halves: `x = hi * 65536 + lo` exactly.
/// Built once per matvec. `None` when some |x| >= 2^30 (the split would not fit i16 at the
/// extreme): callers use the scalar dot instead.
///
/// The high half is zero for every element below 2^15 in magnitude, so when few
/// elements carry one, a row's dot runs as one 16-bit multiply-add over `lo` plus a scalar
/// correction over the listed high halves: `sum(c*x) = sum(c*lo) + (sum(c*hi) << 16)`, the
/// same integer as the dense two-multiply form.
pub(crate) struct SplitActivation {
    pub(crate) lo: Vec<i16>,
    pub(crate) hi: Vec<i16>,
    /// `(index, hi)` for every element whose high half is not zero.
    pub(crate) hi_nz: Vec<(u32, i16)>,
}

impl SplitActivation {
    pub(crate) fn new(x: &[i32]) -> Option<Self> {
        // unsigned_abs: |i32::MIN| is 2^31, which `abs` cannot represent
        if x.iter().any(|&v| v.unsigned_abs() >= 1 << 30) {
            return None;
        }
        let lo: Vec<i16> = x.iter().map(|&v| v as i16).collect(); // sign-extended low 16 bits
        let hi: Vec<i16> = x
            .iter()
            .zip(&lo)
            .map(|(&v, &l)| ((v - l as i32) >> 16) as i16)
            .collect();
        let hi_nz = hi
            .iter()
            .enumerate()
            .filter(|(_, &h)| h != 0)
            .map(|(i, &h)| (i as u32, h))
            .collect();
        Some(Self { lo, hi, hi_nz })
    }

    /// At most one element in eight carries a high half: the low-half multiply plus the
    /// scalar correction is then cheaper than two dense multiplies.
    #[inline]
    pub(crate) fn sparse(&self) -> bool {
        self.hi_nz.len() * 8 <= self.lo.len()
    }

    /// `sum(code * hi) << 16` over the listed high halves.
    #[inline]
    fn hi_correction(&self, row: &[i8]) -> i64 {
        let mut s = 0i64;
        for &(i, h) in &self.hi_nz {
            s += row[i as usize] as i64 * h as i64;
        }
        s << 16
    }
}

/// Whether the AVX2 kernel is usable on this machine (checked once).
pub(crate) fn avx2_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::is_x86_feature_detected!("avx2"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Whether hardware SIMD kernels (AVX2 on x86_64 or baseline NEON on aarch64)
/// are usable on this machine.
pub(crate) fn simd_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        avx2_available()
    }
    #[cfg(target_arch = "aarch64")]
    {
        true
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        false
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_split_neon(row: &[i8], xs: &SplitActivation) -> i64 {
    use std::arch::aarch64::*;
    let n = row.len();
    let (lo, hi) = (&xs.lo, &xs.hi);
    let mut total: i64 = 0;
    let mut i = 0usize;
    let vec_end = n / 16 * 16;
    while i < vec_end {
        let block_end = (i + 64 * 16).min(vec_end);
        let mut lo_a = vdupq_n_s32(0);
        let mut lo_b = vdupq_n_s32(0);
        let mut hi_a = vdupq_n_s32(0);
        let mut hi_b = vdupq_n_s32(0);
        while i < block_end {
            let c = vld1q_s8(row.as_ptr().add(i));
            let c0 = vmovl_s8(vget_low_s8(c));
            let c1 = vmovl_high_s8(c);
            let c0_lo = vget_low_s16(c0);
            let c1_lo = vget_low_s16(c1);
            let l0 = vld1q_s16(lo.as_ptr().add(i));
            let l1 = vld1q_s16(lo.as_ptr().add(i + 8));
            let h0 = vld1q_s16(hi.as_ptr().add(i));
            let h1 = vld1q_s16(hi.as_ptr().add(i + 8));
            lo_a = vmlal_s16(lo_a, c0_lo, vget_low_s16(l0));
            lo_a = vmlal_high_s16(lo_a, c0, l0);
            lo_b = vmlal_s16(lo_b, c1_lo, vget_low_s16(l1));
            lo_b = vmlal_high_s16(lo_b, c1, l1);
            hi_a = vmlal_s16(hi_a, c0_lo, vget_low_s16(h0));
            hi_a = vmlal_high_s16(hi_a, c0, h0);
            hi_b = vmlal_s16(hi_b, c1_lo, vget_low_s16(h1));
            hi_b = vmlal_high_s16(hi_b, c1, h1);
            i += 16;
        }
        let sum_lo = vaddvq_s64(vpadalq_s32(vpadalq_s32(vdupq_n_s64(0), lo_a), lo_b));
        let sum_hi = vaddvq_s64(vpadalq_s32(vpadalq_s32(vdupq_n_s64(0), hi_a), hi_b));
        total += sum_lo + (sum_hi << 16);
    }
    for k in vec_end..n {
        total += row[k] as i64 * (lo[k] as i64 + ((hi[k] as i64) << 16));
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_lo_neon(row: &[i8], lo: &[i16]) -> i64 {
    use std::arch::aarch64::*;
    let n = row.len();
    let mut total: i64 = 0;
    let mut i = 0usize;
    let vec_end = n / 16 * 16;
    while i < vec_end {
        let block_end = (i + 64 * 16).min(vec_end);
        let mut acc_a = vdupq_n_s32(0);
        let mut acc_b = vdupq_n_s32(0);
        while i < block_end {
            let c = vld1q_s8(row.as_ptr().add(i));
            let c0 = vmovl_s8(vget_low_s8(c));
            let c1 = vmovl_high_s8(c);
            let l0 = vld1q_s16(lo.as_ptr().add(i));
            let l1 = vld1q_s16(lo.as_ptr().add(i + 8));
            acc_a = vmlal_s16(acc_a, vget_low_s16(c0), vget_low_s16(l0));
            acc_a = vmlal_high_s16(acc_a, c0, l0);
            acc_b = vmlal_s16(acc_b, vget_low_s16(c1), vget_low_s16(l1));
            acc_b = vmlal_high_s16(acc_b, c1, l1);
            i += 16;
        }
        total += vaddvq_s64(vpadalq_s32(vpadalq_s32(vdupq_n_s64(0), acc_a), acc_b));
    }
    for k in vec_end..n {
        total += row[k] as i64 * lo[k] as i64;
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn tile_lo_neon<const R: usize, const T: usize>(rows: [&[i8]; R], los: [&[i16]; T], n: usize) -> [[i64; T]; R] {
    use std::arch::aarch64::*;
    let vec_end = n / 16 * 16;
    let mut i = 0usize;
    let mut total = [[0i64; T]; R];
    while i < vec_end {
        let block_end = (i + 64 * 16).min(vec_end);
        let mut acc_a = [[vdupq_n_s32(0); T]; R];
        let mut acc_b = [[vdupq_n_s32(0); T]; R];
        while i < block_end {
            let mut c0 = [vdupq_n_s16(0); R];
            let mut c1 = [vdupq_n_s16(0); R];
            for r in 0..R {
                let c = vld1q_s8(rows[r].as_ptr().add(i));
                c0[r] = vmovl_s8(vget_low_s8(c));
                c1[r] = vmovl_high_s8(c);
            }
            for t in 0..T {
                let l0 = vld1q_s16(los[t].as_ptr().add(i));
                let l1 = vld1q_s16(los[t].as_ptr().add(i + 8));
                let l0_lo = vget_low_s16(l0);
                let l1_lo = vget_low_s16(l1);
                for r in 0..R {
                    acc_a[r][t] = vmlal_s16(acc_a[r][t], vget_low_s16(c0[r]), l0_lo);
                    acc_a[r][t] = vmlal_high_s16(acc_a[r][t], c0[r], l0);
                    acc_b[r][t] = vmlal_s16(acc_b[r][t], vget_low_s16(c1[r]), l1_lo);
                    acc_b[r][t] = vmlal_high_s16(acc_b[r][t], c1[r], l1);
                }
            }
            i += 16;
        }
        for r in 0..R {
            for t in 0..T {
                total[r][t] += vaddvq_s64(vpadalq_s32(vpadalq_s32(vdupq_n_s64(0), acc_a[r][t]), acc_b[r][t]));
            }
        }
    }
    for k in vec_end..n {
        for r in 0..R {
            for t in 0..T {
                total[r][t] += rows[r][k] as i64 * los[t][k] as i64;
            }
        }
    }
    total
}

/// `sum(code * x)` from the split halves: `sum(code * lo) + (sum(code * hi) << 16)`.
/// Each product is below 2^22 (|code| <= 121, |half| <= 2^15); a 16-bit multiply-add
/// pairs two, and a 32-bit lane takes at most 64 of those before widening, so no partial
/// sum ever exceeds 2^29. Same integer result as the scalar `dot`, in a different order.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_split_avx2(row: &[i8], xs: &SplitActivation) -> i64 {
    use std::arch::x86_64::*;
    let n = row.len();
    let (lo, hi) = (&xs.lo, &xs.hi);
    let mut total: i64 = 0;
    let mut i = 0usize;
    let vec_end = n / 16 * 16;
    while i < vec_end {
        let block_end = (i + 64 * 16).min(vec_end);
        let mut acc_lo = _mm256_setzero_si256();
        let mut acc_hi = _mm256_setzero_si256();
        while i < block_end {
            // SAFETY: i + 16 <= n and lo/hi have length n; the loads tolerate any alignment.
            let c = _mm256_cvtepi8_epi16(_mm_loadu_si128(row.as_ptr().add(i) as *const __m128i));
            let l = _mm256_loadu_si256(lo.as_ptr().add(i) as *const __m256i);
            let h = _mm256_loadu_si256(hi.as_ptr().add(i) as *const __m256i);
            acc_lo = _mm256_add_epi32(acc_lo, _mm256_madd_epi16(c, l));
            acc_hi = _mm256_add_epi32(acc_hi, _mm256_madd_epi16(c, h));
            i += 16;
        }
        let mut lanes = [0i32; 8];
        _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc_lo);
        let sum_lo: i64 = lanes.iter().map(|&v| v as i64).sum();
        _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc_hi);
        let sum_hi: i64 = lanes.iter().map(|&v| v as i64).sum();
        total += sum_lo + (sum_hi << 16);
    }
    for k in vec_end..n {
        total += row[k] as i64 * (lo[k] as i64 + ((hi[k] as i64) << 16));
    }
    total
}

/// `sum(code * lo)` alone: one 16-bit multiply-add per 16 columns, same lane bound as
/// [`dot_split_avx2`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_lo_avx2(row: &[i8], lo: &[i16]) -> i64 {
    use std::arch::x86_64::*;
    let n = row.len();
    let mut total: i64 = 0;
    let mut i = 0usize;
    let vec_end = n / 16 * 16;
    while i < vec_end {
        let block_end = (i + 64 * 16).min(vec_end);
        let mut acc = _mm256_setzero_si256();
        while i < block_end {
            // SAFETY: i + 16 <= n and lo has length n; the loads tolerate any alignment.
            let c = _mm256_cvtepi8_epi16(_mm_loadu_si128(row.as_ptr().add(i) as *const __m128i));
            let l = _mm256_loadu_si256(lo.as_ptr().add(i) as *const __m256i);
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(c, l));
            i += 16;
        }
        let mut lanes = [0i32; 8];
        _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
        total += lanes.iter().map(|&v| v as i64).sum::<i64>();
    }
    for k in vec_end..n {
        total += row[k] as i64 * lo[k] as i64;
    }
    total
}

/// Register tile: `sum(code * lo)` for `R` rows x `T` activation vectors at
/// once. Each loaded weight vector feeds `T` tokens and each loaded activation
/// vector `R` rows. AVX2 has 16 vector registers: `R * T` accumulators plus
/// the `R` widened weight vectors plus one activation must fit, or the
/// accumulators spill to memory on every step (the 4 x 4 tile needed 21).
/// Every accumulator lane has the same bound as [`dot_split_avx2`] (64
/// multiply-adds of products below 2^22 before widening), so the sums are
/// the same integers in any tile shape.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn tile_lo<const R: usize, const T: usize>(rows: [&[i8]; R], los: [&[i16]; T], n: usize) -> [[i64; T]; R] {
    use std::arch::x86_64::*;
    let vec_end = n / 16 * 16;
    let mut i = 0usize;
    let mut total = [[0i64; T]; R];
    while i < vec_end {
        let block_end = (i + 64 * 16).min(vec_end);
        let mut acc = [[_mm256_setzero_si256(); T]; R];
        while i < block_end {
            let mut c = [_mm256_setzero_si256(); R];
            for r in 0..R {
                // SAFETY: i + 16 <= n and every row has n codes.
                c[r] = _mm256_cvtepi8_epi16(_mm_loadu_si128(rows[r].as_ptr().add(i) as *const __m128i));
            }
            for t in 0..T {
                // SAFETY: i + 16 <= n and every activation has n elements.
                let l = _mm256_loadu_si256(los[t].as_ptr().add(i) as *const __m256i);
                for r in 0..R {
                    acc[r][t] = _mm256_add_epi32(acc[r][t], _mm256_madd_epi16(c[r], l));
                }
            }
            i += 16;
        }
        let mut lanes = [0i32; 8];
        for r in 0..R {
            for t in 0..T {
                _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc[r][t]);
                total[r][t] += lanes.iter().map(|&v| v as i64).sum::<i64>();
            }
        }
    }
    for k in vec_end..n {
        for r in 0..R {
            for t in 0..T {
                total[r][t] += rows[r][k] as i64 * los[t][k] as i64;
            }
        }
    }
    total
}

/// Weight bytes below which `matvec_par` runs on the calling thread.
pub(crate) const SERIAL_BELOW_BYTES: usize = 256 * 1024;
/// Weight bytes per parallel task at least (fewer, larger tasks per fork/join).
pub(crate) const MIN_TASK_BYTES: usize = 64 * 1024;

/// Rows per register tile and tokens per full tile of the batched matvec.
const TILE_R: usize = 3;
const TILE_T: usize = 4;

impl RowScaledTQ5 {
    /// Construct from parts; `data.len() == rows * cols`, `scales_q32.len() == rows`,
    /// every code in `[-121, 121]` (the kernels' overflow bounds rest on it).
    pub fn from_parts(rows: usize, cols: usize, data: Vec<i8>, scales_q32: Vec<u64>) -> Self {
        assert_eq!(
            data.len(),
            rows * cols,
            "RowScaledTQ5: data length mismatch"
        );
        assert_eq!(
            scales_q32.len(),
            rows,
            "RowScaledTQ5: scales length mismatch"
        );
        assert!(data.iter().all(|&w| w != i8::MIN && w.abs() <= TQ5_MAX), "RowScaledTQ5: code outside [-121, 121]");
        // each term of a row sum is below 2^38, so 2^24 columns stay below 2^62
        assert!(cols < 1 << 24, "RowScaledTQ5: more than 2^24 columns");
        Self {
            rows,
            cols,
            data,
            scales_q32,
            rounding: Rounding::Default,
        }
    }
    /// The same matrix rounding its outputs by `rounding` (see [`Rounding`]).
    pub fn with_rounding(mut self, rounding: Rounding) -> Self {
        self.rounding = rounding;
        self
    }
    /// The rounding mode applied to every output.
    pub fn rounding(&self) -> Rounding {
        self.rounding
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn cols(&self) -> usize {
        self.cols
    }
    pub fn data(&self) -> &[i8] {
        &self.data
    }
    pub fn scales_q32(&self) -> &[u64] {
        &self.scales_q32
    }
    /// Bytes of weight + scale storage (1 B/weight + 8 B/row).
    pub fn size_bytes(&self) -> usize {
        self.data.len() + self.scales_q32.len() * 8
    }

    /// Exact integer dot: `sum(code * x)` in i64. Safe for `cols < 2^24`
    /// (`|code| <= 121 < 2^7`, `|x| < 2^31`, so each term is below 2^38). Summed in
    /// 16-wide blocks so the compiler can widen the products in SIMD lanes; integer
    /// addition is associative, so the result is the same in any order.
    #[inline]
    fn dot(row: &[i8], x: &[i32]) -> i64 {
        let n = row.len() / 16 * 16;
        let blocks: i64 = row[..n]
            .chunks_exact(16)
            .zip(x[..n].chunks_exact(16))
            .map(|(r, v)| {
                let mut s = 0i64;
                for k in 0..16 {
                    s += (r[k] as i32 as i64) * (v[k] as i64);
                }
                s
            })
            .sum();
        blocks
            + row[n..]
                .iter()
                .zip(&x[n..])
                .map(|(&c, &v)| c as i64 * v as i64)
                .sum::<i64>()
    }

    /// The row dot through the fastest exact path available: AVX2 on the split halves,
    /// else the scalar loop.
    #[inline(always)]
    fn dot_any(row: &[i8], x: &[i32], split: Option<&SplitActivation>) -> i64 {
        #[cfg(target_arch = "x86_64")]
        if let Some(xs) = split {
            if avx2_available() {
                // SAFETY: avx2_available() checked the CPU feature; slices share the length.
                return unsafe {
                    if xs.sparse() {
                        dot_lo_avx2(row, &xs.lo) + xs.hi_correction(row)
                    } else {
                        dot_split_avx2(row, xs)
                    }
                };
            }
        }
        #[cfg(target_arch = "aarch64")]
        if let Some(xs) = split {
            // SAFETY: NEON is baseline on aarch64; slices share the length.
            return unsafe {
                if xs.sparse() {
                    dot_lo_neon(row, &xs.lo) + xs.hi_correction(row)
                } else {
                    dot_split_neon(row, xs)
                }
            };
        }
        Self::dot(row, x)
    }

    /// `acc * s / 2^32` rounded by the matrix's mode (floor as `Default`),
    /// narrowed to storage; fails loud on overflow.
    #[inline(always)]
    fn scale_row(&self, acc: i64, s_q32: u64) -> i32 {
        let p = acc as i128 * s_q32 as i128;
        let scaled = match self.rounding {
            Rounding::Default => p >> 32,
            Rounding::Nearest => ((p >> 31) + 1) >> 1,
        };
        if scaled > i32::MAX as i128 || scaled < i32::MIN as i128 {
            panic!("RowScaledTQ5: scaled output exceeds storage range");
        }
        scaled as i32
    }

    /// Matvec: `out[r] = floor(sum(code * x) * s_r / 2^32)`.
    ///
    /// # Panics
    /// Panics if `x.len() != self.cols()` or a result leaves the storage range.
    fn matvec_raw(&self, x: &[i32]) -> Vec<i32> {
        assert_eq!(x.len(), self.cols, "RowScaledTQ5::matvec: activation length mismatch");
        let split = SplitActivation::new(x);
        (0..self.rows)
            .map(|r| {
                let row = &self.data[r * self.cols..(r + 1) * self.cols];
                self.scale_row(Self::dot_any(row, x, split.as_ref()), self.scales_q32[r])
            })
            .collect()
    }

    /// Row-parallel [`matvec`](Self::matvec): the same results.
    fn matvec_par_raw(&self, x: &[i32]) -> Vec<i32> {
        assert_eq!(
            x.len(),
            self.cols,
            "RowScaledTQ5::matvec_par: activation length mismatch"
        );
        if self.serial_is_faster() {
            return self.matvec_raw(x);
        }
        let split = SplitActivation::new(x);
        (0..self.rows)
            .into_par_iter()
            .with_min_len(self.min_rows_per_task())
            .map(|r| {
                let row = &self.data[r * self.cols..(r + 1) * self.cols];
                self.scale_row(Self::dot_any(row, x, split.as_ref()), self.scales_q32[r])
            })
            .collect()
    }

    /// Below this many weight bytes one thread finishes before a fork/join
    /// across the pool pays for itself (measured; the results are the same
    /// either way, every row is the same integer computation).
    #[inline]
    fn serial_is_faster(&self) -> bool {
        self.rows * self.cols < SERIAL_BELOW_BYTES
    }

    /// Rows per parallel task: at least `MIN_TASK_BYTES` of weights each.
    #[inline]
    fn min_rows_per_task(&self) -> usize {
        (MIN_TASK_BYTES / self.cols.max(1)).max(1)
    }

    /// Batched matvec. Activations whose high halves are sparse go through the 4x4 register
    /// tile (one low-half multiply per element, high halves corrected per row), in token
    /// chunks sized so a chunk's low halves stay in L2; the rest (dense high halves, values
    /// too large to split, rows past the last full group of 4, no AVX2) take the per-row dot.
    /// Every path computes the same integer `sum(code * x)` before the row scale.
    fn matvec_batch_par_raw(&self, batch: &[&[i32]]) -> Vec<Vec<i32>> {
        let rows = self.rows;
        let mut flat = vec![0i32; batch.len() * rows];
        self.matvec_batch_par_into_raw(batch, &mut flat);
        if rows == 0 {
            return vec![Vec::new(); batch.len()];
        }
        flat.chunks_exact(rows).map(<[i32]>::to_vec).collect()
    }

    /// [`matvec_batch_par`](Self::matvec_batch_par) writing into a
    /// caller-provided buffer, flat and batch-major: `out[b * rows + r]` is
    /// row `r` of the result for `batch[b]`. The same values; no result
    /// vector is allocated.
    ///
    /// # Panics
    /// Panics on an activation length mismatch or if
    /// `out.len() != batch.len() * rows`.
    fn matvec_batch_par_into_raw(&self, batch: &[&[i32]], out: &mut [i32]) {
        for x in batch {
            assert_eq!(
                x.len(),
                self.cols,
                "RowScaledTQ5::matvec_batch_par: activation length mismatch"
            );
        }
        let (rows, cols) = (self.rows, self.cols);
        let sink = super::ops::BatchOut::new(out, rows, batch.len(), "RowScaledTQ5::matvec_batch_par_into");
        let splits: Vec<Option<SplitActivation>> =
            batch.iter().map(|x| SplitActivation::new(x)).collect();
        let tile_ok = simd_available();
        let (fast, slow): (Vec<usize>, Vec<usize>) = (0..batch.len())
            .partition(|&k| tile_ok && splits[k].as_ref().is_some_and(|s| s.sparse()));
        let row = |r: usize| &self.data[r * cols..(r + 1) * cols];
        let groups = rows / TILE_R;
        // tokens per chunk: their low halves (2 bytes per element) within ~256 KiB, a multiple of TILE_T
        let chunk = ((256 * 1024) / (2 * cols.max(1))).clamp(TILE_T, 64) / TILE_T * TILE_T;
        for toks in fast.chunks(chunk) {
            // SAFETY (every write below): each token index appears once in
            // `fast` or `slow`, and each parallel task owns its rows (a group
            // of TILE_R here, one row in the per-row path), so no two
            // concurrent writes name the same (token, row).
            (0..groups).into_par_iter().for_each(|g| {
                let r0 = g * TILE_R;
                let rs: [&[i8]; TILE_R] = std::array::from_fn(|r| row(r0 + r));
                for blk in toks.chunks(TILE_T) {
                    // one tile of TILE_R rows x blk.len() tokens
                    let mut acc = [[0i64; TILE_T]; TILE_R];
                    #[cfg(target_arch = "x86_64")]
                    // SAFETY: tile_ok checked AVX2; rows and activations have `cols` elements.
                    unsafe {
                        let lo = |t: usize| &splits[blk[t]].as_ref().unwrap().lo[..];
                        match blk.len() {
                            4 => acc = tile_lo::<TILE_R, 4>(rs, [lo(0), lo(1), lo(2), lo(3)], cols),
                            3 => { let a = tile_lo::<TILE_R, 3>(rs, [lo(0), lo(1), lo(2)], cols); for r in 0..TILE_R { acc[r][..3].copy_from_slice(&a[r]); } }
                            2 => { let a = tile_lo::<TILE_R, 2>(rs, [lo(0), lo(1)], cols); for r in 0..TILE_R { acc[r][..2].copy_from_slice(&a[r]); } }
                            _ => { let a = tile_lo::<TILE_R, 1>(rs, [lo(0)], cols); for r in 0..TILE_R { acc[r][0] = a[r][0]; } }
                        }
                    }
                    #[cfg(target_arch = "aarch64")]
                    // SAFETY: NEON is baseline on aarch64; rows and activations have `cols` elements.
                    unsafe {
                        let lo = |t: usize| &splits[blk[t]].as_ref().unwrap().lo[..];
                        match blk.len() {
                            4 => acc = tile_lo_neon::<TILE_R, 4>(rs, [lo(0), lo(1), lo(2), lo(3)], cols),
                            3 => { let a = tile_lo_neon::<TILE_R, 3>(rs, [lo(0), lo(1), lo(2)], cols); for r in 0..TILE_R { acc[r][..3].copy_from_slice(&a[r]); } }
                            2 => { let a = tile_lo_neon::<TILE_R, 2>(rs, [lo(0), lo(1)], cols); for r in 0..TILE_R { acc[r][..2].copy_from_slice(&a[r]); } }
                            _ => { let a = tile_lo_neon::<TILE_R, 1>(rs, [lo(0)], cols); for r in 0..TILE_R { acc[r][0] = a[r][0]; } }
                        }
                    }
                    for (t, &k) in blk.iter().enumerate() {
                        let sp = splits[k].as_ref().unwrap();
                        for r in 0..TILE_R {
                            let v = self.scale_row(acc[r][t] + sp.hi_correction(rs[r]), self.scales_q32[r0 + r]);
                            unsafe { sink.write(k, r0 + r, v) };
                        }
                    }
                }
            });
            // rows past the last full group
            for r in groups * TILE_R..rows {
                for &k in toks {
                    let v = self.scale_row(
                        Self::dot_any(row(r), batch[k], splits[k].as_ref()),
                        self.scales_q32[r],
                    );
                    unsafe { sink.write(k, r, v) };
                }
            }
        }
        // the per-row path: each row is read once per tile of 8 such tokens, so the row stays in L1
        const TILE: usize = 8;
        for tile in slow.chunks(TILE) {
            (0..rows).into_par_iter().for_each(|r| {
                for &k in tile {
                    let v = self.scale_row(
                        Self::dot_any(row(r), batch[k], splits[k].as_ref()),
                        self.scales_q32[r],
                    );
                    unsafe { sink.write(k, r, v) };
                }
            });
        }
    }

    /// `acc * s / 2^(32 - FRAC_BITS)` rounded by the matrix's mode; fails
    /// loud past the compute range.
    #[inline(always)]
    fn scale_row_q2f(&self, acc: i64, s_q32: u64, q2f_shift: u32) -> i64 {
        let p = acc as i128 * s_q32 as i128;
        let wide = match self.rounding {
            Rounding::Default => p >> q2f_shift,
            Rounding::Nearest => ((p >> (q2f_shift - 1)) + 1) >> 1,
        };
        if wide > i64::MAX as i128 || wide < i64::MIN as i128 {
            panic!("RowScaledTQ5: q2f scaled output exceeds compute range");
        }
        wide as i64
    }

    /// Wide-output matvec at `2 * FRAC_BITS` fractional bits:
    /// `floor(sum(code * x) * s_r / 2^(32 - FRAC_BITS))`, one rounding.
    ///
    /// # Panics
    /// Panics if `x.len() != self.cols()` or a result leaves the compute range.
    fn matvec_q2f_raw(&self, x: &[i32], q2f_shift: u32) -> Vec<i64> {
        assert_eq!(x.len(), self.cols, "RowScaledTQ5::matvec_q2f: activation length mismatch");
        let split = SplitActivation::new(x);
        (0..self.rows)
            .map(|r| {
                let row = &self.data[r * self.cols..(r + 1) * self.cols];
                self.scale_row_q2f(Self::dot_any(row, x, split.as_ref()), self.scales_q32[r], q2f_shift)
            })
            .collect()
    }

    /// Row-parallel [`matvec_q2f`](Self::matvec_q2f): the same results.
    fn matvec_q2f_par_raw(&self, x: &[i32], q2f_shift: u32) -> Vec<i64> {
        assert_eq!(
            x.len(),
            self.cols,
            "RowScaledTQ5::matvec_q2f_par: activation length mismatch"
        );
        if self.serial_is_faster() {
            return self.matvec_q2f_raw(x, q2f_shift);
        }
        let split = SplitActivation::new(x);
        (0..self.rows)
            .into_par_iter()
            .with_min_len(self.min_rows_per_task())
            .map(|r| {
                let row = &self.data[r * self.cols..(r + 1) * self.cols];
                self.scale_row_q2f(Self::dot_any(row, x, split.as_ref()), self.scales_q32[r], q2f_shift)
            })
            .collect()
    }

    /// The exact row value `sum(code * x) * s / 2^32` for limbed wide activations.
    fn wide_row(&self, r: usize, limbs: &[(u32, Vec<i32>)], splits: &[Option<SplitActivation>]) -> g_math::fixed_point::I512 {
        use g_math::fixed_point::I512;
        let row = &self.data[r * self.cols..(r + 1) * self.cols];
        let mut total = I512::from(0i128);
        for ((k, l), sp) in limbs.iter().zip(splits) {
            total = total + (I512::from(Self::dot_any(row, l, sp.as_ref()) as i128) << (30 * *k as usize));
        }
        crate::exact::round_shift_i512(total * I512::from(self.scales_q32[r] as i128), -32, self.rounding)
    }

    fn matvec_wide_act_raw<W: g_math::fixed_point::Storage + Into<i128>>(&self, x: &[W], par: bool) -> Vec<W> {
        assert_eq!(x.len(), self.cols, "RowScaledTQ5::matvec_wide_act: activation length mismatch");
        let limbs = crate::exact::limbs30(x, <W as g_math::fixed_point::WideInt>::BITS);
        let splits: Vec<Option<SplitActivation>> = limbs.iter().map(|(_, l)| SplitActivation::new(l)).collect();
        let out = |r: usize| crate::exact::narrow_wide::<W>(self.wide_row(r, &limbs, &splits), "RowScaledTQ5");
        if par && !self.serial_is_faster() {
            (0..self.rows).into_par_iter().with_min_len(self.min_rows_per_task()).map(out).collect()
        } else {
            (0..self.rows).map(out).collect()
        }
    }

    /// `matvec` for activations of a wider word (i64 or i128 storage, e.g.
    /// Q32.32 or Q64.64, at any split): the exact value `sum(code * x) * s /
    /// 2^32` rounded once at the activations' format by the matrix's rounding
    /// mode. The activations run as exact 30-bit limbs through the 32-bit
    /// kernels; a reference path, not a hot one.
    pub fn matvec_wide_act<W: g_math::fixed_point::Storage + Into<i128>, const F: u32>(&self, x: &[Fixed<W, F>]) -> Vec<Fixed<W, F>>
    where
        Fixed<W, F>: FixedNum<Storage = W>,
    {
        self.matvec_wide_act_raw(Fixed::raw_slice(x), false).into_iter().map(Fixed::from_raw).collect()
    }

    /// [`Self::matvec_wide_act`] with the rows in parallel: the same results.
    pub fn matvec_wide_act_par<W: g_math::fixed_point::Storage + Into<i128>, const F: u32>(&self, x: &[Fixed<W, F>]) -> Vec<Fixed<W, F>>
    where
        Fixed<W, F>: FixedNum<Storage = W>,
    {
        self.matvec_wide_act_raw(Fixed::raw_slice(x), true).into_iter().map(Fixed::from_raw).collect()
    }

    /// Serialize: `rows (u32) | cols (u32) | codes (i8 each) | scales (u64 each)`,
    /// little-endian.
    pub fn write_to<W: std::io::Write>(&self, w: &mut W) -> std::io::Result<()> {
        w.write_all(&(self.rows as u32).to_le_bytes())?;
        w.write_all(&(self.cols as u32).to_le_bytes())?;
        let bytes: Vec<u8> = self.data.iter().map(|&v| v as u8).collect();
        w.write_all(&bytes)?;
        for &s in &self.scales_q32 {
            w.write_all(&s.to_le_bytes())?;
        }
        Ok(())
    }

    /// Deserialize (inverse of [`write_to`](Self::write_to)). A code outside
    /// `[-121, 121]` is `InvalidData`.
    pub fn read_from<R: std::io::Read>(r: &mut R) -> std::io::Result<Self> {
        let mut buf4 = [0u8; 4];
        r.read_exact(&mut buf4)?;
        let rows = u32::from_le_bytes(buf4) as usize;
        r.read_exact(&mut buf4)?;
        let cols = u32::from_le_bytes(buf4) as usize;
        let len = rows.checked_mul(cols).ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "RowScaledTQ5: dimensions overflow"))?;
        let mut bytes = vec![0u8; len];
        r.read_exact(&mut bytes)?;
        let data: Vec<i8> = bytes.into_iter().map(|b| b as i8).collect();
        if data.iter().any(|&c| c == i8::MIN || c.abs() > TQ5_MAX) {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "RowScaledTQ5: code outside [-121, 121]"));
        }
        let mut scales = vec![0u64; rows];
        let mut buf8 = [0u8; 8];
        for s in scales.iter_mut() {
            r.read_exact(&mut buf8)?;
            *s = u64::from_le_bytes(buf8);
        }
        Ok(Self::from_parts(rows, cols, data, scales))
    }
}

/// The public forms over the activations' format `Fixed<i32, F>`: the raw
/// kernels above run on the 32-bit words, the wide output keeps `F` extra
/// fractional bits (the Q32.32 scale is shifted out by `32 - F`).
impl RowScaledTQ5 {
    /// `y = W x` with per-row scales: `floor(sum(code * x) * s_r / 2^32)`.
    pub fn matvec<const F: u32>(&self, x: &[Fixed<i32, F>]) -> Vec<Fixed<i32, F>>
    where
        Fixed<i32, F>: FixedNum<Storage = i32>,
    {
        self.matvec_raw(Fixed::raw_slice(x)).into_iter().map(Fixed::from_raw).collect()
    }
    /// [`RowScaledTQ5::matvec`] with the rows in parallel.
    pub fn matvec_par<const F: u32>(&self, x: &[Fixed<i32, F>]) -> Vec<Fixed<i32, F>>
    where
        Fixed<i32, F>: FixedNum<Storage = i32>,
    {
        self.matvec_par_raw(Fixed::raw_slice(x)).into_iter().map(Fixed::from_raw).collect()
    }
    /// A batch of activations, rows in parallel, one result vector per activation.
    pub fn matvec_batch_par<const F: u32>(&self, batch: &[&[Fixed<i32, F>]]) -> Vec<Vec<Fixed<i32, F>>>
    where
        Fixed<i32, F>: FixedNum<Storage = i32>,
    {
        let raw: Vec<&[i32]> = batch.iter().map(|x| Fixed::raw_slice(x)).collect();
        self.matvec_batch_par_raw(&raw).into_iter().map(|v| v.into_iter().map(Fixed::from_raw).collect()).collect()
    }
    /// [`RowScaledTQ5::matvec_batch_par`] into a caller buffer of `batch.len() * rows`
    /// values, activation-major.
    pub fn matvec_batch_par_into<const F: u32>(&self, batch: &[&[Fixed<i32, F>]], out: &mut [Fixed<i32, F>])
    where
        Fixed<i32, F>: FixedNum<Storage = i32>,
    {
        let raw: Vec<&[i32]> = batch.iter().map(|x| Fixed::raw_slice(x)).collect();
        self.matvec_batch_par_into_raw(&raw, Fixed::raw_slice_mut(out))
    }
    /// Wide-output matvec at `2F` fractional bits:
    /// `floor(sum(code * x) * s_r / 2^(32 - F))`, one rounding.
    pub fn matvec_q2f<const F: u32>(&self, x: &[Fixed<i32, F>]) -> Vec<i64>
    where
        Fixed<i32, F>: FixedNum<Storage = i32>,
    {
        self.matvec_q2f_raw(Fixed::raw_slice(x), 32 - F)
    }
    /// [`RowScaledTQ5::matvec_q2f`] with the rows in parallel.
    pub fn matvec_q2f_par<const F: u32>(&self, x: &[Fixed<i32, F>]) -> Vec<i64>
    where
        Fixed<i32, F>: FixedNum<Storage = i32>,
    {
        self.matvec_q2f_par_raw(Fixed::raw_slice(x), 32 - F)
    }
}

