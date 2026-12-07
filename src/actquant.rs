//! Activation quantisation for block-scaled checkpoints, evaluated exactly:
//! the rule such checkpoints declare for their expert inputs, with every
//! step done in exact integer / rational arithmetic instead of binary32
//! (the runtimes evaluate it in binary32 and disagree with each other on
//! the operation order; this is the rule itself, no float anywhere).
//!
//! NVFP4, per row of activations (`quantize_nvfp4`):
//! - `amax = max |x|`; the row factor is `amax / 1536` (`1536 = 6 * 256`).
//! - Per 16-block with `bm = max |x|` in the block, two candidate E4M3
//!   scales, nearest-even and saturating at 448: `s6 = bm * 256 / amax`
//!   (the block maximum maps to 6) and `s4 = bm * 384 / amax` (maps to 4).
//! - For each candidate, every element `x / (s * amax / 1536)` rounds to
//!   E2M1 (nearest, ties to the even code, saturating at 6); the candidate
//!   is scored by the exact sum of `|dequantised - x|`; 4 is chosen only if
//!   its sum is strictly smaller (a tie keeps 6). A zero scale gives zero
//!   codes (the value is zero either way).
//! - Value of element `i`: `E2M1(code) * E4M3(scale) * amax / 1536`.
//!
//! MXFP8, per 32-block (`quantize_mxfp8`): the shared exponent is the
//! smallest `e` with `2^e >= amax_block / 448` (no element exceeds 448),
//! clamped to the UE8M0 range; elements `x / 2^e` round to E4M3 (nearest
//! even, saturating at 448). A zero block has exponent field 0.
//!
//! The matvecs on quantised activations (`NvFp4Matrix::matvec_quantized`,
//! `MxFp8Matrix::matvec_quantized`) form the exact sum over both quantised
//! operands and round it once by the matrix's [`Rounding`](crate::Rounding).
//! They are exact reference paths (scalar): for evaluating the rule's effect
//! on a model, not yet the hot path.

use crate::bits::{decompose_e4m3, E2M1_X2};
use crate::exact::round_div_i512;
use crate::tq5::simd_available;
use crate::{MxFp8Matrix, NvFp4Matrix};
use g_math::fixed_point::{Fixed, FixedNum, I512};
use rayon::prelude::*;

/// E4M3 (OCP "fn") value of a pattern times 2^9: an exact integer.
fn e4m3_x512(bits: u8) -> i128 {
    let (neg, m, e) = decompose_e4m3(bits).expect("E4M3 NaN");
    let v = (m as i128) << (e + 9);
    if neg { -v } else { v }
}

/// `floor(n / d)` and whether the remainder is above, at or below half
/// (n, d > 0): the pieces of a nearest-even rounding.
fn floor_and_half(n: i128, d: i128) -> (i128, std::cmp::Ordering) {
    let (q, r) = (n / d, n % d);
    (q, (2 * r).cmp(&d))
}

/// Nearest-even E4M3 pattern of the positive rational `n / d`, saturating
/// at 448 (0x7E). `n >= 0`, `d > 0`.
pub(crate) fn e4m3_rne(n: i128, d: i128) -> u8 {
    use std::cmp::Ordering::*;
    if n == 0 {
        return 0;
    }
    // compare with 448: n / d >= 448 saturates (448 is the largest finite)
    if n >= 448 * d {
        return 0x7E;
    }
    // subnormal grid m * 2^-9 below 2^-6 (= 8 * 2^-9)
    if n * 512 < 8 * d {
        let (q, h) = floor_and_half(n * 512, d);
        let m = match h {
            Greater => q + 1,
            Equal => q + (q & 1),
            Less => q,
        };
        return m as u8; // m <= 8; m = 8 is the normal 2^-6 (pattern 0x08)
    }
    // normal: find E (1..15) with 8 * 2^(E-10) <= v < 16 * 2^(E-10)
    let mut e = 1i32;
    while e < 15 && scaled_cmp(n, d, 16, e - 10) != Less {
        e += 1;
    }
    // q = v * 2^(10 - E) in [8, 16): round to an integer, ties to even
    let (num, den) = if e <= 10 { (n << (10 - e), d) } else { (n, d << (e - 10)) };
    let (q, h) = floor_and_half(num, den);
    let mut m = match h {
        Greater => q + 1,
        Equal => q + (q & 1),
        Less => q,
    };
    let mut e = e;
    if m == 16 {
        m = 8;
        e += 1;
    }
    let code = ((e as i128) << 3) | (m - 8);
    if code > 0x7E { 0x7E } else { code as u8 }
}

/// Sign of `n / d - k * 2^p` (exact).
fn scaled_cmp(n: i128, d: i128, k: i128, p: i32) -> std::cmp::Ordering {
    if p >= 0 { n.cmp(&((k * d) << p)) } else { (n << (-p)).cmp(&(k * d)) }
}

/// The E2M1 code (twice its value, signed: `E2M1_X2` form) nearest to the
/// rational `n / d` (`d > 0`), ties to the even code, saturating at 6.
fn e2m1_x2_rne(n: i128, d: i128) -> i8 {
    // thresholds in quarters of the value: 0.25 0.75 1.25 1.75 2.5 3.5 5,
    // the codes below/at them: tie -> even code (0, 1.0, 2.0, 4.0 sides)
    let a = n.unsigned_abs() as i128 * 4; // 4 |v| = a / d
    let t = |q: i128| a.cmp(&(q * d));
    use std::cmp::Ordering::*;
    let x2: i8 = if t(1) != Greater {
        0
    } else if t(3) == Less {
        1
    } else if t(5) != Greater {
        2
    } else if t(7) == Less {
        3
    } else if t(10) != Greater {
        4
    } else if t(14) == Less {
        6
    } else if t(20) != Greater {
        8
    } else {
        12
    };
    if n < 0 { -x2 } else { x2 }
}

/// Activations quantised to NVFP4 by the exact rule (see the module notes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Nvfp4Activation {
    /// Twice the E2M1 value per element (`E2M1_X2` form, in [-12, 12]).
    pub codes_x2: Vec<i8>,
    /// E4M3 scale pattern per 16 elements.
    pub scales: Vec<u8>,
    /// `max |x|` as the activations' raw word (the row factor is `amax / 1536`).
    pub amax_raw: i64,
}

/// Activations quantised to MXFP8 by the exact rule (see the module notes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mxfp8Activation {
    /// E4M3 pattern per element.
    pub elems: Vec<u8>,
    /// UE8M0 exponent field per 32 elements (`2^(field - 127)`).
    pub scales: Vec<u8>,
    /// The activations' fraction bits (the elements carry `x * 2^-F`).
    pub frac: u32,
}

/// Quantise a row of activations to NVFP4 (four-over-six, exact).
///
/// # Panics
/// Panics if the length is not a multiple of 16.
pub fn quantize_nvfp4<const F: u32>(x: &[Fixed<i32, F>]) -> Nvfp4Activation
where
    Fixed<i32, F>: FixedNum<Storage = i32>,
{
    assert!(x.len() % 16 == 0, "quantize_nvfp4: length must be a multiple of 16");
    let xr: Vec<i128> = x.iter().map(|v| v.raw() as i128).collect();
    let amax = xr.iter().map(|v| v.abs()).max().unwrap_or(0);
    let mut codes_x2 = vec![0i8; x.len()];
    let mut scales = vec![0u8; x.len() / 16];
    if amax == 0 {
        return Nvfp4Activation { codes_x2, scales, amax_raw: 0 };
    }
    for (b, blk) in xr.chunks_exact(16).enumerate() {
        let bm = blk.iter().map(|v| v.abs()).max().unwrap();
        let mut best: Option<(i128, u8, [i8; 16])> = None;
        for target in [256i128, 384] {
            // scale = bm * (1536 / target_max) / amax, target_max 6 or 4
            let s = e4m3_rne(bm * target, amax);
            let s512 = e4m3_x512(s);
            let mut q = [0i8; 16];
            let mut err = 0i128;
            for (i, &xi) in blk.iter().enumerate() {
                // x / (s * amax / 1536) = xi * 1536 * 512 / (s512 * amax)
                if s512 != 0 {
                    q[i] = e2m1_x2_rne(xi * 1536 * 512, s512 * amax);
                }
                // |x2/2 * s512/512 * amax/1536 - xi| * (2 * 512 * 1536)
                err += (q[i] as i128 * s512 * amax - xi * 2 * 512 * 1536).abs();
            }
            // 6 first: the 4 candidate wins only if strictly smaller
            if best.as_ref().map_or(true, |b| err < b.0) {
                best = Some((err, s, q));
            }
        }
        let (_, s, q) = best.unwrap();
        scales[b] = s;
        codes_x2[b * 16..b * 16 + 16].copy_from_slice(&q);
    }
    Nvfp4Activation { codes_x2, scales, amax_raw: amax as i64 }
}

/// Quantise a row of activations to MXFP8 (ceil exponent, exact).
///
/// # Panics
/// Panics if the length is not a multiple of 32.
pub fn quantize_mxfp8<const F: u32>(x: &[Fixed<i32, F>]) -> Mxfp8Activation
where
    Fixed<i32, F>: FixedNum<Storage = i32>,
{
    assert!(x.len() % 32 == 0, "quantize_mxfp8: length must be a multiple of 32");
    let mut elems = vec![0u8; x.len()];
    let mut scales = vec![0u8; x.len() / 32];
    for (b, blk) in x.chunks_exact(32).enumerate() {
        let raw: Vec<i128> = blk.iter().map(|v| v.raw() as i128).collect();
        let amax = raw.iter().map(|v| v.abs()).max().unwrap();
        if amax == 0 {
            continue; // field 0, all elements 0
        }
        // value = raw * 2^-F; smallest e with 2^e >= amax 2^-F / 448
        // start just below the answer: 448 * 2^(L - 10) < 2^(L - 1) <= amax (L = bit length)
        let len = 128 - amax.leading_zeros() as i32;
        let mut e: i32 = (len - F as i32 - 10).max(-127);
        while e < 127 && scaled_cmp(amax, 448, 1, e + F as i32) == std::cmp::Ordering::Greater {
            e += 1;
        }
        scales[b] = (e + 127) as u8;
        for (i, &v) in raw.iter().enumerate() {
            // x / 2^e = v * 2^(-F - e)
            let k = -(F as i32) - e;
            let (n, d) = if k >= 0 { (v.abs() << k, 1) } else { (v.abs(), 1i128 << (-k)) };
            let code = e4m3_rne(n, d);
            elems[b * 32 + i] = if v < 0 && code != 0 { code | 0x80 } else { code };
        }
    }
    Mxfp8Activation { elems, scales, frac: F }
}

// ---------------------------------------------------------------------------
// SIMD block dot kernels for quantized activations (Rank 4)
// ---------------------------------------------------------------------------

/// Scalar exact NVFP4 row sum: `sum_b (mult[w_scales[b]] * a_sx[b]) * dot16(E2M1_X2[code], a_x2)`.
#[inline]
fn nvfp4_quant_row_scalar(
    packed: &[u8],
    w_scales: &[u8],
    mult: &[i32; 256],
    nb: usize,
    a_x2: &[i8],
    a_sx: &[i64],
) -> i128 {
    let mut row_sum = 0i128;
    let full = nb / 2;
    for p in 0..full {
        let blk = &packed[p * 16..p * 16 + 16];
        let b0 = 2 * p;
        let b1 = b0 + 1;
        let a0 = &a_x2[b0 * 16..b0 * 16 + 16];
        let a1 = &a_x2[b1 * 16..b1 * 16 + 16];
        let mut d0 = 0i32;
        let mut d1 = 0i32;
        for k in 0..16 {
            let byte = blk[k];
            d0 += E2M1_X2[(byte & 0x0F) as usize] as i32 * a0[k] as i32;
            d1 += E2M1_X2[(byte >> 4) as usize] as i32 * a1[k] as i32;
        }
        let s0 = mult[w_scales[b0] as usize] as i64 * a_sx[b0];
        let s1 = mult[w_scales[b1] as usize] as i64 * a_sx[b1];
        row_sum += (d0 as i64 * s0) as i128 + (d1 as i64 * s1) as i128;
    }
    if nb % 2 == 1 {
        let b = nb - 1;
        let blk = &packed[full * 16..full * 16 + 16];
        let a0 = &a_x2[b * 16..b * 16 + 16];
        let mut d0 = 0i32;
        for k in 0..16 {
            d0 += E2M1_X2[(blk[k] & 0x0F) as usize] as i32 * a0[k] as i32;
        }
        let s0 = mult[w_scales[b] as usize] as i64 * a_sx[b];
        row_sum += (d0 as i64 * s0) as i128;
    }
    row_sum
}

/// AVX2 exact NVFP4 row sum on quantized activations:
/// decodes 32 E2M1 codes per 16-byte load with `_mm_shuffle_epi8`, dots each
/// 16-element block with `_mm256_madd_epi16` (exact in `i32`, `|dot| <= 2304`),
/// and accumulates in `i128` (zero `I512` inside the loop).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn nvfp4_quant_row_avx2(
    packed: *const u8,
    w_scales: *const u8,
    mult: &[i32; 256],
    nb: usize,
    a_i16: *const i16,
    a_sx: *const i64,
) -> i128 {
    use std::arch::x86_64::*;
    const TABLE: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
    let lut = _mm_loadu_si128(TABLE.as_ptr() as *const __m128i);
    let mask0f = _mm_set1_epi8(0x0F);

    #[inline(always)]
    unsafe fn hsum8_i32(v: __m256i) -> i32 {
        let hi = _mm256_extracti128_si256::<1>(v);
        let lo = _mm256_castsi256_si128(v);
        let s = _mm_add_epi32(lo, hi);
        let s = _mm_add_epi32(s, _mm_srli_si128::<8>(s));
        let s = _mm_add_epi32(s, _mm_srli_si128::<4>(s));
        _mm_cvtsi128_si32(s)
    }

    let mut row_sum = 0i128;
    let full = nb / 2;
    for p in 0..full {
        let bytes = _mm_loadu_si128(packed.add(p * 16) as *const __m128i);
        let lo_nib = _mm_and_si128(bytes, mask0f);
        let hi_nib = _mm_and_si128(_mm_srli_epi16::<4>(bytes), mask0f);

        let w0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, lo_nib));
        let w1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, hi_nib));

        let b0 = 2 * p;
        let b1 = b0 + 1;
        let a0 = _mm256_loadu_si256(a_i16.add(b0 * 16) as *const __m256i);
        let a1 = _mm256_loadu_si256(a_i16.add(b1 * 16) as *const __m256i);

        let d0 = hsum8_i32(_mm256_madd_epi16(w0, a0));
        let d1 = hsum8_i32(_mm256_madd_epi16(w1, a1));

        let s0 = *mult.get_unchecked(*w_scales.add(b0) as usize) as i64 * *a_sx.add(b0);
        let s1 = *mult.get_unchecked(*w_scales.add(b1) as usize) as i64 * *a_sx.add(b1);
        row_sum += (d0 as i64 * s0) as i128 + (d1 as i64 * s1) as i128;
    }
    if nb % 2 == 1 {
        let b = nb - 1;
        let bytes = _mm_loadu_si128(packed.add(full * 16) as *const __m128i);
        let lo_nib = _mm_and_si128(bytes, mask0f);
        let w0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, lo_nib));
        let a0 = _mm256_loadu_si256(a_i16.add(b * 16) as *const __m256i);
        let d0 = hsum8_i32(_mm256_madd_epi16(w0, a0));
        let s0 = *mult.get_unchecked(*w_scales.add(b) as usize) as i64 * *a_sx.add(b);
        row_sum += (d0 as i64 * s0) as i128;
    }
    row_sum
}

/// NEON exact NVFP4 row sum on quantized activations.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn nvfp4_quant_row_neon(
    packed: *const u8,
    w_scales: *const u8,
    mult: &[i32; 256],
    nb: usize,
    a_x2: *const i8,
    a_sx: *const i64,
) -> i128 {
    use std::arch::aarch64::*;
    const TABLE: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
    let lut = vld1q_s8(TABLE.as_ptr());
    let mask0f = vdupq_n_u8(0x0F);

    let mut row_sum = 0i128;
    let full = nb / 2;
    for p in 0..full {
        let bytes = vld1q_u8(packed.add(p * 16));
        let w0 = vqtbl1q_s8(lut, vandq_u8(bytes, mask0f));
        let w1 = vqtbl1q_s8(lut, vshrq_n_u8::<4>(bytes));
        let b0 = 2 * p;
        let b1 = b0 + 1;
        let a0 = vld1q_s8(a_x2.add(b0 * 16));
        let a1 = vld1q_s8(a_x2.add(b1 * 16));
        let p0 = vmlal_high_s8(vmull_s8(vget_low_s8(w0), vget_low_s8(a0)), w0, a0);
        let p1 = vmlal_high_s8(vmull_s8(vget_low_s8(w1), vget_low_s8(a1)), w1, a1);
        let d0 = vaddlvq_s16(p0);
        let d1 = vaddlvq_s16(p1);
        let s0 = *mult.get_unchecked(*w_scales.add(b0) as usize) as i64 * *a_sx.add(b0);
        let s1 = *mult.get_unchecked(*w_scales.add(b1) as usize) as i64 * *a_sx.add(b1);
        row_sum += (d0 as i64 * s0) as i128 + (d1 as i64 * s1) as i128;
    }
    if nb % 2 == 1 {
        let b = nb - 1;
        let bytes = vld1q_u8(packed.add(full * 16));
        let w0 = vqtbl1q_s8(lut, vandq_u8(bytes, mask0f));
        let a0 = vld1q_s8(a_x2.add(b * 16));
        let p0 = vmlal_high_s8(vmull_s8(vget_low_s8(w0), vget_low_s8(a0)), w0, a0);
        let d0 = vaddlvq_s16(p0);
        let s0 = *mult.get_unchecked(*w_scales.add(b) as usize) as i64 * *a_sx.add(b);
        row_sum += (d0 as i64 * s0) as i128;
    }
    row_sum
}

/// Scalar 32-element MXFP8 block dot (`|dot| < 2^41`, exact in `i64`).
#[inline]
fn mxfp8_blk32_scalar(w_elems: &[u8], a_vals: &[i32], elem_tbl: &[i32; 256]) -> i64 {
    let mut s = 0i64;
    for j in 0..32 {
        s += elem_tbl[w_elems[j] as usize] as i64 * a_vals[j] as i64;
    }
    s
}

/// AVX2 32-element MXFP8 block dot: decodes 8 finite E4M3 weights at a time
/// in registers via `vpsllvd` (no gather) and accumulates exact 64-bit products
/// with `_mm256_mul_epi32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mxfp8_blk32_avx2(w_elems: *const u8, a_vals: *const i32) -> i64 {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    let one = _mm256_set1_epi32(1);
    let m7 = _mm256_set1_epi32(7);
    let m8 = _mm256_set1_epi32(8);
    let m15 = _mm256_set1_epi32(15);

    let mut acc_even = zero;
    let mut acc_odd = zero;
    let mut off = 0usize;
    while off < 32 {
        let raw8 = _mm_loadl_epi64(w_elems.add(off) as *const __m128i);
        let b32 = _mm256_cvtepu8_epi32(raw8);
        let e = _mm256_and_si256(_mm256_srli_epi32::<3>(b32), m15);
        let is_norm = _mm256_cmpgt_epi32(e, zero);
        let mant = _mm256_or_si256(_mm256_and_si256(b32, m7), _mm256_and_si256(is_norm, m8));
        let sh = _mm256_max_epi32(_mm256_sub_epi32(e, one), zero);
        let mag = _mm256_sllv_epi32(mant, sh);
        let sign = _mm256_srai_epi32::<31>(_mm256_slli_epi32::<24>(b32));
        let w = _mm256_sub_epi32(_mm256_xor_si256(mag, sign), sign);

        let av = _mm256_loadu_si256(a_vals.add(off) as *const __m256i);
        acc_even = _mm256_add_epi64(acc_even, _mm256_mul_epi32(w, av));
        acc_odd = _mm256_add_epi64(
            acc_odd,
            _mm256_mul_epi32(_mm256_srli_epi64::<32>(w), _mm256_srli_epi64::<32>(av)),
        );
        off += 8;
    }
    let sum = _mm256_add_epi64(acc_even, acc_odd);
    let hi = _mm256_extracti128_si256::<1>(sum);
    let lo = _mm256_castsi256_si128(sum);
    let s2 = _mm_add_epi64(lo, hi);
    _mm_cvtsi128_si64(s2) + _mm_extract_epi64::<1>(s2)
}

/// NEON 32-element MXFP8 block dot (exact `i64`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn mxfp8_blk32_neon(w_elems: *const u8, a_vals: *const i32, elem_tbl: &[i32; 256]) -> i64 {
    use std::arch::aarch64::*;
    let mut acc = vdupq_n_s64(0);
    let mut off = 0usize;
    while off < 32 {
        let w_arr = [
            *elem_tbl.get_unchecked(*w_elems.add(off) as usize),
            *elem_tbl.get_unchecked(*w_elems.add(off + 1) as usize),
            *elem_tbl.get_unchecked(*w_elems.add(off + 2) as usize),
            *elem_tbl.get_unchecked(*w_elems.add(off + 3) as usize),
        ];
        let wv = vld1q_s32(w_arr.as_ptr());
        let av = vld1q_s32(a_vals.add(off));
        acc = vmlal_s32(acc, vget_low_s32(wv), vget_low_s32(av));
        acc = vmlal_high_s32(acc, wv, av);
        off += 4;
    }
    vaddvq_s64(acc)
}

#[inline]
fn mxfp8_quant_row_finish<const F: u32>(
    w_elems: &[u8],
    w_scales: &[u8],
    a_vals: &[i32],
    a_scales: &[u8],
    rounding: crate::Rounding,
    use_simd: bool,
) -> Fixed<i32, F>
where
    Fixed<i32, F>: FixedNum<Storage = i32>,
{
    let nb = w_scales.len();
    assert!(
        w_elems.len() >= nb * 32 && a_vals.len() >= nb * 32 && a_scales.len() >= nb,
        "mxfp8_quant_row_finish: slice length mismatch"
    );
    let elem_tbl = MxFp8Matrix::elem_table_ref();
    let mut blk_dots = [0i64; 256];
    let mut blk_exps = [0i32; 256];
    let mut heap_dots: Vec<i64>;
    let mut heap_exps: Vec<i32>;
    let (dots, exps): (&mut [i64], &mut [i32]) = if nb <= 256 {
        (&mut blk_dots[..nb], &mut blk_exps[..nb])
    } else {
        heap_dots = vec![0i64; nb];
        heap_exps = vec![0i32; nb];
        (&mut heap_dots, &mut heap_exps)
    };

    let mut emin = i32::MAX;
    let mut emax = i32::MIN;
    let base_bias = F as i32 - 272; // -136 - 127 - 9 + F

    for b in 0..nb {
        let d = if use_simd {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: simd_available() verified AVX2; b * 32 + 32 <= cols.
            unsafe {
                mxfp8_blk32_avx2(w_elems.as_ptr().add(b * 32), a_vals.as_ptr().add(b * 32))
            }
            #[cfg(target_arch = "aarch64")]
            // SAFETY: NEON available on aarch64; b * 32 + 32 <= cols.
            unsafe {
                mxfp8_blk32_neon(w_elems.as_ptr().add(b * 32), a_vals.as_ptr().add(b * 32), elem_tbl)
            }
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            {
                mxfp8_blk32_scalar(&w_elems[b * 32..b * 32 + 32], &a_vals[b * 32..b * 32 + 32], elem_tbl)
            }
        } else {
            mxfp8_blk32_scalar(&w_elems[b * 32..b * 32 + 32], &a_vals[b * 32..b * 32 + 32], elem_tbl)
        };
        dots[b] = d;
        if d != 0 {
            let e = w_scales[b] as i32 + a_scales[b] as i32 + base_bias;
            exps[b] = e;
            emin = emin.min(e);
            emax = emax.max(e);
        }
    }

    if emin == i32::MAX {
        return Fixed::from_raw(0);
    }

    let s = if (emax - emin) <= 64 {
        let mut acc = 0i128;
        for b in 0..nb {
            if dots[b] != 0 {
                acc += (dots[b] as i128) << (exps[b] - emin) as u32;
            }
        }
        I512::from(acc)
    } else {
        let mut acc = I512::from(0i128);
        for b in 0..nb {
            if dots[b] != 0 {
                acc = acc + (I512::from(dots[b] as i128) << (exps[b] - emin) as usize);
            }
        }
        acc
    };
    let v = crate::exact::round_shift_i512(s, emin, rounding);
    Fixed::from_raw(crate::exact::narrow_wide::<i32>(v, "MxFp8Matrix::matvec_quantized"))
}

impl NvFp4Matrix {
    /// `W x` on NVFP4-quantised activations ([`quantize_nvfp4`]): the exact
    /// sum over both quantised operands, rounded once to the activations'
    /// format by the matrix's rounding mode. Accelerated via AVX2/NEON block
    /// dot kernels (bit-identical to the scalar `I512` reference).
    ///
    /// # Panics
    /// Panics on a length mismatch or a result beyond the storage range.
    pub fn matvec_quantized<const F: u32>(&self, a: &Nvfp4Activation) -> Vec<Fixed<i32, F>>
    where
        Fixed<i32, F>: FixedNum<Storage = i32>,
    {
        self.matvec_quantized_impl(a, false)
    }

    /// Parallel version of [`NvFp4Matrix::matvec_quantized`] across matrix rows
    /// via Rayon (bit-identical to sequential).
    ///
    /// # Panics
    /// Panics on a length mismatch or a result beyond the storage range.
    pub fn matvec_quantized_par<const F: u32>(&self, a: &Nvfp4Activation) -> Vec<Fixed<i32, F>>
    where
        Fixed<i32, F>: FixedNum<Storage = i32>,
    {
        self.matvec_quantized_impl(a, true)
    }

    fn matvec_quantized_impl<const F: u32>(&self, a: &Nvfp4Activation, parallel: bool) -> Vec<Fixed<i32, F>>
    where
        Fixed<i32, F>: FixedNum<Storage = i32>,
    {
        let (nb, pairs, packed, scales, mult, finish_num, finish_shift, finish_den) = self.actquant_parts();
        assert_eq!(a.codes_x2.len(), self.cols(), "matvec_quantized: activation length mismatch");
        assert_eq!(a.scales.len(), nb, "matvec_quantized: activation scales length mismatch");
        if a.amax_raw == 0 || self.rows() == 0 {
            return vec![Fixed::from_raw(0); self.rows()];
        }
        let sx: Vec<i64> = a.scales.iter().map(|&s| e4m3_x512(s) as i64).collect();
        let use_simd = simd_available();
        #[cfg(target_arch = "x86_64")]
        let a_i16: Vec<i16> = if use_simd { a.codes_x2.iter().map(|&v| v as i16).collect() } else { Vec::new() };
        let num_factor = I512::from(finish_num) * I512::from(a.amax_raw as i128);
        let den_base = I512::from(finish_den as i128) * I512::from(2i128 * 512 * 1536);
        let (den_shifted, lshift) = if finish_shift >= 0 {
            (den_base, finish_shift as usize)
        } else {
            (den_base << (-finish_shift) as usize, 0usize)
        };
        let rounding = self.rounding();
        let eval_row = |r: usize| -> Fixed<i32, F> {
            let p_row = &packed[r * pairs * 16..(r + 1) * pairs * 16];
            let s_row = &scales[r * nb..(r + 1) * nb];
            let row_sum = if use_simd {
                #[cfg(target_arch = "x86_64")]
                // SAFETY: simd_available() checked AVX2; all slices match row dimensions.
                unsafe {
                    nvfp4_quant_row_avx2(p_row.as_ptr(), s_row.as_ptr(), mult, nb, a_i16.as_ptr(), sx.as_ptr())
                }
                #[cfg(target_arch = "aarch64")]
                // SAFETY: NEON available on aarch64; all slices match row dimensions.
                unsafe {
                    nvfp4_quant_row_neon(p_row.as_ptr(), s_row.as_ptr(), mult, nb, a.codes_x2.as_ptr(), sx.as_ptr())
                }
                #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                {
                    nvfp4_quant_row_scalar(p_row, s_row, mult, nb, &a.codes_x2, &sx)
                }
            } else {
                nvfp4_quant_row_scalar(p_row, s_row, mult, nb, &a.codes_x2, &sx)
            };
            let n = if lshift > 0 {
                (I512::from(row_sum) * num_factor) << lshift
            } else {
                I512::from(row_sum) * num_factor
            };
            let v = round_div_i512(n, den_shifted, rounding);
            Fixed::from_raw(crate::exact::narrow_wide::<i32>(v, "NvFp4Matrix::matvec_quantized"))
        };
        if parallel {
            (0..self.rows()).into_par_iter().map(eval_row).collect()
        } else {
            (0..self.rows()).map(eval_row).collect()
        }
    }
}

impl MxFp8Matrix {
    /// `W x` on MXFP8-quantised activations ([`quantize_mxfp8`]): the exact
    /// sum over both quantised operands, rounded once by the matrix's
    /// rounding mode. Accelerated via AVX2/NEON block dot kernels (bit-identical
    /// to the scalar `I512` reference).
    ///
    /// # Panics
    /// Panics on a length or format mismatch or a result beyond the storage range.
    pub fn matvec_quantized<const F: u32>(&self, a: &Mxfp8Activation) -> Vec<Fixed<i32, F>>
    where
        Fixed<i32, F>: FixedNum<Storage = i32>,
    {
        self.matvec_quantized_impl(a, false)
    }

    /// Parallel version of [`MxFp8Matrix::matvec_quantized`] across matrix rows
    /// via Rayon (bit-identical to sequential).
    ///
    /// # Panics
    /// Panics on a length or format mismatch or a result beyond the storage range.
    pub fn matvec_quantized_par<const F: u32>(&self, a: &Mxfp8Activation) -> Vec<Fixed<i32, F>>
    where
        Fixed<i32, F>: FixedNum<Storage = i32>,
    {
        self.matvec_quantized_impl(a, true)
    }

    fn matvec_quantized_impl<const F: u32>(&self, a: &Mxfp8Activation, parallel: bool) -> Vec<Fixed<i32, F>>
    where
        Fixed<i32, F>: FixedNum<Storage = i32>,
    {
        assert_eq!(a.elems.len(), self.cols(), "matvec_quantized: activation length mismatch");
        assert_eq!(a.scales.len(), self.cols() / 32, "matvec_quantized: activation scales length mismatch");
        assert_eq!(a.frac, F, "matvec_quantized: activations quantised at another format");
        if self.rows() == 0 {
            return Vec::new();
        }
        let a_vals: Vec<i32> = a.elems.iter().map(|&b| e4m3_x512(b) as i32).collect();
        let use_simd = simd_available();
        let rounding = self.rounding();
        let eval_row = |r: usize| -> Fixed<i32, F> {
            let (w_elems, w_scales) = self.row(r);
            mxfp8_quant_row_finish::<F>(w_elems, w_scales, &a_vals, &a.scales, rounding, use_simd)
        };
        if parallel {
            (0..self.rows()).into_par_iter().map(eval_row).collect()
        } else {
            (0..self.rows()).map(eval_row).collect()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every positive rational on a fine grid rounds to the E4M3 value the
    /// definition gives (nearest, ties to even, saturating at 448).
    #[test]
    fn e4m3_rne_is_nearest_even() {
        let vals: Vec<(u8, i128)> = (0u8..=0x7E).map(|b| (b, e4m3_x512(b))).collect();
        // v = n / 2^12 for n up to 448 * 2^12 + margin, in units of 2^-9 * 2^-3
        for n in (0..(460i128 << 12)).step_by(7) {
            let got = e4m3_rne(n, 1 << 12);
            // reference: nearest by |v - val| in units of 2^-12; ties -> even mantissa
            let v8 = n; // value * 2^12; vals in 2^-9 units -> * 8
            let mut best = (0u8, i128::MAX);
            for &(b, x512) in &vals {
                let dist = (v8 - x512 * 8).abs();
                if dist < best.1 || (dist == best.1 && b % 2 == 0) {
                    best = (b, dist);
                }
            }
            let want = if n >= 448 << 12 { 0x7E } else { best.0 };
            assert_eq!(got, want, "n {n}");
        }
    }

    #[test]
    fn e2m1_rne_thresholds() {
        // value in quarters: 0..28
        let want = [0, 0, 1, 2, 2, 2, 3, 4, 4, 4, 4, 6, 6, 6, 8, 8, 8, 8, 8, 8, 8, 12, 12, 12, 12, 12, 12, 12, 12];
        for (q, &w) in want.iter().enumerate() {
            assert_eq!(e2m1_x2_rne(q as i128, 4), w, "value {q}/4");
            assert_eq!(e2m1_x2_rne(-(q as i128), 4), -w);
        }
    }
}
