//! Regression tests for the 2026-12-06 ecosystem audit findings in `g_math_inference`:
//! - #18: Safe `tq19_dot` / `tq19_dot_q2f` / `trit_dot` must enforce length
//!        equality at runtime (including in `--release` builds), never letting
//!        AVX2/NEON read past the end of `activations`.
//! - #19: `NvFp4Matrix::matvec_quantized(_par)` and `MxFp8Matrix::matvec_quantized(_par)`
//!        must validate public `scales` length at runtime, never dereferencing
//!        empty/short `scales` slices via raw SIMD pointers (SIGSEGV).

use g_math::fixed_point::Fixed;
use g_math_inference::{
    tq19_dot, tq19_dot_q2f, trit_dot, HybridTQ19, MxFp8Matrix, Mxfp8Activation, NvFp4Matrix,
    Nvfp4Activation, PlanarTQ19, PlaneData,
};

type Q16 = Fixed<i32, 16>;

#[test]
#[should_panic(expected = "length mismatch")]
fn audit_18_tq19_dot_mismatched_lengths_panics_in_release() {
    // Previously only `debug_assert_eq!`; in `--release` AVX2 read 32 elements
    // from an 8-element activation slice and returned garbage heap data.
    let weights = vec![19_683i16; 32];
    let activations = vec![Q16::from_raw(1 << 16); 8];
    let _ = tq19_dot(&weights, &activations);
}

#[test]
#[should_panic(expected = "length mismatch")]
fn audit_18_tq19_dot_q2f_mismatched_lengths_panics_in_release() {
    let weights = vec![19_683i16; 32];
    let activations = vec![Q16::from_raw(1 << 16); 8];
    let _ = tq19_dot_q2f(&weights, &activations);
}

#[test]
#[should_panic(expected = "length mismatch")]
fn audit_18_trit_dot_mismatched_lengths_panics_in_release() {
    let trits = vec![1i8; 32];
    let activations = vec![Q16::from_raw(1 << 16); 8];
    let _ = trit_dot(&trits, &activations);
}

#[test]
#[should_panic(expected = "activation scales length mismatch")]
fn audit_19_nvfp4_empty_scales_panics_instead_of_sigsegv() {
    let m = NvFp4Matrix::from_parts(2, 32, vec![0x11u8; 2 * 32 / 2], vec![0x38u8; 2 * 2], 1.0f32.to_bits(), 1.0f32.to_bits()).unwrap();
    let bad = Nvfp4Activation {
        codes_x2: vec![2i8; 32],
        scales: Vec::new(),
        amax_raw: 1 << 16,
    };
    let _ = m.matvec_quantized::<16>(&bad);
}

#[test]
#[should_panic(expected = "activation scales length mismatch")]
fn audit_19_nvfp4_empty_scales_par_panics_instead_of_sigsegv() {
    let m = NvFp4Matrix::from_parts(2, 32, vec![0x11u8; 2 * 32 / 2], vec![0x38u8; 2 * 2], 1.0f32.to_bits(), 1.0f32.to_bits()).unwrap();
    let bad = Nvfp4Activation {
        codes_x2: vec![2i8; 32],
        scales: vec![0x38], // expected 2 scales for 32 cols
        amax_raw: 1 << 16,
    };
    let _ = m.matvec_quantized_par::<16>(&bad);
}

#[test]
#[should_panic(expected = "activation scales length mismatch")]
fn audit_19_mxfp8_empty_scales_panics() {
    let m = MxFp8Matrix::from_parts(2, 64, vec![0x38u8; 2 * 64], vec![127u8; 2 * 2]).unwrap();
    let bad = Mxfp8Activation {
        elems: vec![0x38; 64],
        scales: Vec::new(),
        frac: 16,
    };
    let _ = m.matvec_quantized::<16>(&bad);
}

#[test]
#[should_panic(expected = "hi_cols entry out of bounds")]
fn audit_priv_13_hybrid_from_parts_oob_col_rejected() {
    // Exact private-audit #13 reproducer: previously caused OOB heap write via get_unchecked_mut.
    let m = HybridTQ19::from_parts(
        1,
        16,
        vec![0u8; 24],
        vec![0, 4],
        vec![17, 18, 19, 20],
        vec![13; 4],
    );
    let _ = m.matvec(&[Q16::from_int(1); 16]);
}

#[test]
#[should_panic(expected = "hi_row_ptr end exceeds hi_cols length")]
fn audit_priv_13_hybrid_from_parts_bad_row_ptr_rejected() {
    let _ = HybridTQ19::from_parts(1, 16, vec![0u8; 24], vec![0, 99], vec![0], vec![1]);
}

#[test]
#[should_panic(expected = "hi_vals entry outside [-13, 13]")]
fn audit_priv_13_hybrid_from_parts_bad_hi_val_rejected() {
    let _ = HybridTQ19::from_parts(1, 16, vec![0u8; 24], vec![0, 1], vec![0], vec![127]);
}

#[test]
#[should_panic(expected = "sparse column index out of bounds")]
fn audit_priv_13_planar_from_parts_oob_sparse_col_rejected() {
    let mut planes = std::array::from_fn(|_| PlaneData::Empty);
    planes[0] = PlaneData::Sparse {
        row_ptr_pos: vec![0, 1],
        cols_pos: vec![99],
        row_ptr_neg: vec![0, 0],
        cols_neg: vec![],
    };
    let _ = PlanarTQ19::from_parts(1, 16, planes);
}
