//! Activation quantisation (NVFP4 four-over-six, MXFP8 ceil exponent) and
//! the matvecs on quantised activations against an independent Fraction
//! implementation of the same exact rule (scripts/generate_actquant_refs.py):
//! codes, scales, row factor, and floor / nearest outputs. No floats.

#[path = "data/actquant_refs.rs"]
mod refs;

use g_math::fixed_point::Fixed;
use g_math_inference::{quantize_mxfp8, quantize_nvfp4, MxFp8Matrix, NvFp4Matrix, Rounding};

macro_rules! check {
    ($c:expr, $F:literal) => {{
        type X = Fixed<i32, $F>;
        let c = $c;
        let x: Vec<X> = c.x.iter().map(|&v| X::from_raw(v)).collect();
        let nv = quantize_nvfp4(&x);
        assert_eq!(nv.codes_x2, c.nv_codes, "NVFP4 codes");
        assert_eq!(nv.scales, c.nv_scales, "NVFP4 scales");
        assert_eq!(nv.amax_raw, c.nv_amax, "NVFP4 amax");
        let mx = quantize_mxfp8(&x);
        assert_eq!(mx.elems, c.mx_elems, "MXFP8 elements");
        assert_eq!(mx.scales, c.mx_scales, "MXFP8 scales");
        let nvm = NvFp4Matrix::from_parts(refs::ROWS, refs::COLS, refs::NV_CODES.to_vec(), refs::NV_SCALES.to_vec(), refs::NV_AMAX, refs::NV_DEN).unwrap();
        let mxm = MxFp8Matrix::from_parts(refs::ROWS, refs::COLS, refs::MX_ELEMS.to_vec(), refs::MX_SCALES.to_vec()).unwrap();
        let raw = |v: Vec<X>| v.into_iter().map(|y| y.raw() as i64).collect::<Vec<i64>>();
        assert_eq!(raw(nvm.matvec_quantized::<$F>(&nv)), c.nv_floor, "NVFP4 quantised matvec, floor");
        assert_eq!(raw(nvm.matvec_quantized_par::<$F>(&nv)), c.nv_floor, "NVFP4 quantised matvec_par, floor");
        assert_eq!(raw(nvm.clone().with_rounding(Rounding::Nearest).matvec_quantized::<$F>(&nv)), c.nv_near, "NVFP4 quantised matvec, nearest");
        assert_eq!(raw(nvm.clone().with_rounding(Rounding::Nearest).matvec_quantized_par::<$F>(&nv)), c.nv_near, "NVFP4 quantised matvec_par, nearest");
        assert_eq!(raw(mxm.matvec_quantized::<$F>(&mx)), c.mx_floor, "MXFP8 quantised matvec, floor");
        assert_eq!(raw(mxm.matvec_quantized_par::<$F>(&mx)), c.mx_floor, "MXFP8 quantised matvec_par, floor");
        assert_eq!(raw(mxm.clone().with_rounding(Rounding::Nearest).matvec_quantized::<$F>(&mx)), c.mx_near, "MXFP8 quantised matvec, nearest");
        assert_eq!(raw(mxm.clone().with_rounding(Rounding::Nearest).matvec_quantized_par::<$F>(&mx)), c.mx_near, "MXFP8 quantised matvec_par, nearest");
    }};
}

#[test]
fn activation_quantisation_equals_the_fraction_rule() {
    let mut n = 0;
    for c in refs::CASES {
        match c.frac {
            10 => check!(c, 10),
            _ => check!(c, 16),
        }
        n += 1;
    }
    eprintln!(
        "{n} activation rows: codes, scales and quantised matvecs equal the Fraction rule ({} blocks chose the 4 candidate, {} ties kept 6, {} zero and {} subnormal scales on nonzero blocks)",
        refs::CHOSE4, refs::TIES_KEPT_6, refs::ZERO_SCALE, refs::SUBNORMAL_SCALE
    );
    // the gate reaches both candidates and the small-scale edges
    assert!(n > 0 && refs::CHOSE4 > 0 && refs::ZERO_SCALE > 0 && refs::SUBNORMAL_SCALE > 0);
}

#[test]
fn simd_matvec_quantized_matches_i512_oracle_across_shapes_and_extreme_spreads() {
    use g_math::fixed_point::I512;
    use g_math_inference::bits::decompose_e4m3;

    fn e4m3_x512_oracle(b: u8) -> i128 {
        let (neg, m, e) = decompose_e4m3(b).unwrap();
        let v = (m as i128) << (e + 9);
        if neg { -v } else { v }
    }
    fn round_div_oracle(n: I512, d: I512, r: Rounding) -> i32 {
        // Exact Euclidean/floor div and half-up nearest for positive d
        let mut q = n / d;
        let rem = n % d;
        match r {
            Rounding::Default => {
                if rem < I512::from(0i128) {
                    q = q - I512::from(1i128);
                }
            }
            Rounding::Nearest => {
                let two_n = (n << 1) + d;
                let mut q2 = two_n / (d << 1);
                let rem2 = two_n % (d << 1);
                if rem2 < I512::from(0i128) {
                    q2 = q2 - I512::from(1i128);
                }
                q = q2;
            }
        }
        q.as_i128() as i32
    }
    fn next_u64(s: &mut u64) -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s
    }

    let mut seed = 0xCAFE_BABEu64;
    // Test odd block count (48 cols = 3 NVFP4 blocks), standard (64, 128), and wide MXFP8 scale spread (> 64 bits).
    for &(rows, cols, wide_spread) in &[(7usize, 48usize, false), (16, 64, false), (19, 128, true)] {
        type Q = Fixed<i32, 10>;
        let x: Vec<Q> = (0..cols)
            .map(|_| Q::from_raw((next_u64(&mut seed) % 4001) as i32 - 2000))
            .collect();

        // NVFP4 (even & odd block counts, zero activation check)
        let nv_codes: Vec<u8> = (0..rows * cols / 2).map(|_| next_u64(&mut seed) as u8).collect();
        let nv_scales: Vec<u8> = (0..rows * cols / 16)
            .map(|_| 0x20 + (next_u64(&mut seed) % 32) as u8)
            .collect();
        let nv_base = NvFp4Matrix::from_parts(rows, cols, nv_codes, nv_scales, 0x3F80_0000, 0x4400_0000).unwrap();
        let a_nv = quantize_nvfp4(&x);
        let a_sx: Vec<i128> = a_nv.scales.iter().map(|&s| e4m3_x512_oracle(s)).collect();
        for rounding in [Rounding::Default, Rounding::Nearest] {
            let nvm = nv_base.clone().with_rounding(rounding);
            let got = nvm.matvec_quantized::<10>(&a_nv);
            let got_par = nvm.matvec_quantized_par::<10>(&a_nv);
            assert_eq!(got, got_par);
            for r in 0..rows {
                let (nums, e, den) = nvm.dequant_row_exact(r);
                let mut s = I512::from(0i128);
                for b in 0..cols / 16 {
                    let mut blk = 0i128;
                    for j in b * 16..b * 16 + 16 {
                        blk += nums[j] as i128 * a_nv.codes_x2[j] as i128;
                    }
                    s = s + I512::from(blk) * I512::from(a_sx[b]);
                }
                let n = s * I512::from(a_nv.amax_raw as i128);
                let d = I512::from(den as i128) * I512::from(2i128 * 512 * 1536);
                let (n, d) = if e >= 0 { (n << e as usize, d) } else { (n, d << (-e) as usize) };
                assert_eq!(got[r].raw(), round_div_oracle(n, d, rounding), "NVFP4 rows={rows} cols={cols} r={r}");
            }
        }
        // Zero activation
        let z_nv = quantize_nvfp4(&vec![Q::from_raw(0); cols]);
        assert_eq!(nv_base.matvec_quantized::<10>(&z_nv), vec![Q::from_raw(0); rows]);

        // MXFP8 (when cols % 32 == 0)
        if cols % 32 == 0 {
            let mx_elems: Vec<u8> = (0..rows * cols)
                .map(|_| {
                    let b = (next_u64(&mut seed) & 0xFF) as u8;
                    if b & 0x7F == 0x7F { 0x38 } else { b }
                })
                .collect();
            let mx_scales: Vec<u8> = (0..rows * cols / 32)
                .map(|b| {
                    if wide_spread && b % 4 == 0 {
                        50 // 75-bit spread below 125! Forces I512 accumulation branch
                    } else {
                        120 + (next_u64(&mut seed) % 6) as u8
                    }
                })
                .collect();
            let mx_base = MxFp8Matrix::from_parts(rows, cols, mx_elems, mx_scales).unwrap();
            let a_mx = quantize_mxfp8(&x);
            for rounding in [Rounding::Default, Rounding::Nearest] {
                let mxm = mx_base.clone().with_rounding(rounding);
                let got = mxm.matvec_quantized::<10>(&a_mx);
                let got_par = mxm.matvec_quantized_par::<10>(&a_mx);
                assert_eq!(got, got_par);
                for r in 0..rows {
                    let wts = mxm.dequant_row_exact(r);
                    let terms: Vec<(i128, i32)> = (0..cols)
                        .map(|c| {
                            let (w, ew) = wts[c];
                            let xv = e4m3_x512_oracle(a_mx.elems[c]);
                            (w as i128 * xv, ew + a_mx.scales[c / 32] as i32 - 127 - 9 + 10)
                        })
                        .collect();
                    let emin = terms.iter().filter(|t| t.0 != 0).map(|t| t.1).min().unwrap_or(0);
                    let s = terms.iter().fold(I512::from(0i128), |acc, &(v, e)| {
                        if v == 0 { acc } else { acc + (I512::from(v) << (e - emin) as usize) }
                    });
                    let (n, d) = if emin >= 0 { (s << emin as usize, I512::from(1i128)) } else { (s, I512::from(1i128) << (-emin) as usize) };
                    assert_eq!(got[r].raw(), round_div_oracle(n, d, rounding), "MXFP8 rows={rows} cols={cols} r={r}");
                }
            }
        }
    }
}
