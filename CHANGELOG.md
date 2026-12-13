# Changelog

All notable changes to g_math_inference are documented in this file. Each
release names the g_math version it was verified against.

## [0.2.0] - 2026-12-13

Verified against g_math 0.8.0. The version moves to 0.2 because the kernels
take and return g_math's `Fixed<S, F>`, and g_math 0.8 types are distinct
from 0.7 types: a program moves both crates together.

No kernel changed. Every output integer, error and panic equals 0.1.8:
the suite (523 tests at the default formats, 803 with the 32-bit splits), the
differential gate against the g_math 0.6.7 kernels at Q22.10, Q16.16 and
Q32.32, and the comparison with the published 0.1.2 on the same raw words
all pass against g_math 0.8.0.

### Changed

- **Depends on `g_math = "0.8.0"`** (was 0.7.8). See g_math's
  `docs/UPGRADING_0.8.md` for what changes in g_math itself; none of it is
  in the integer kernels this crate uses.

### Security / Soundness

- **`HybridTQ19::from_parts` and `PlanarTQ19::from_parts` validate their
  invariants** (lengths, offsets and index ranges) before any kernel can read
  through them.

### Tests

- The performance gate (`perf_gate/`) links both g_math lines, since the
  0.1.2 it compares with is on g_math 0.7; it passes the same raw words to
  both crates.

## [0.1.8] - 2026-12-07

Verified against g_math 0.7.8.

### Security / Soundness

- **Runtime bounds checks before unsafe SIMD:** replaced `debug_assert!` with runtime `assert!` bounds checks ahead of unsafe AVX2/NEON kernels in `tq19_dot`, `trit_dot`, and sibling `hybrid`, `planar`, and `blockscaled` kernels (audit #18).
- **Activation scale bounds assertions:** enforced `scales.len()` checks in `Nvfp4Activation`, `Mxfp8Activation`, and `mxfp8_quant_row_finish` to prevent release-mode SIGSEGV on empty or short scale slices (audit #19).

## [0.1.7] - 2026-12-01

Additive and bit-identical: every existing output integer and error is unchanged.
Verified against g_math 0.7.7.

### Added

- **Parallel quantized-activation matvecs (`src/actquant.rs`)**:
  - `NvFp4Matrix::matvec_quantized_par` and `MxFp8Matrix::matvec_quantized_par`
    via Rayon, bit-identical to `matvec_quantized`.
- **AArch64 NEON SIMD parity**:
  - Added `#[cfg(target_arch = "aarch64")]` NEON implementations matching the
    x86_64 AVX2/SSE2 kernels across all forward SIMD modules (`simd.rs`,
    `ops.rs`, `tq5.rs`, `ptq1.rs`, `blockscaled.rs`, `rowscaled.rs`,
    `planar.rs`, `hybrid.rs`, `lowrank.rs`, `actquant.rs`, `lib.rs`). Note:
    audited against `std::arch::aarch64` signatures; awaits native AArch64
    hardware/CI execution.

### Changed

- **SIMD `matvec_quantized` kernels (`src/actquant.rs`)**: replaced per-row
  `dequant_row_exact` + scalar `I512` loops with direct AVX2/NEON block-dot
  kernels (`_mm_shuffle_epi8` + `_mm256_madd_epi16` for NVFP4; in-register
  `vpsllvd` E4M3 decode + `_mm256_mul_epi32` for MXFP8) and single-pass `i128`
  block accumulation with `I512` fallback for >64-bit exponent spreads.
  Measured at 1024×1024 (i7-7700, 4 cores): NVFP4 **4,817 µs -> 206 µs seq
  (23.4×) / 68 µs par (70.8×)**; MXFP8 **15.6–17.3 ms -> 441 µs seq (35–39×) /
  125 µs par (125–139×)**. 100% bit-identical.
- **Block-scaled decode optimizations (`src/blockscaled.rs`)**:
  - Interleaved 2-row NVFP4 decode (`row_pair_out` via `nvfp4_tile::<2, 1/2>`
    and NEON parity) sharing activation vector loads across row pairs.
  - Per-row MXFP8 exponent class selection (`row_smin`, `row_spread`,
    `row_class`, 5-entry shared `row_simds`) so an outlier row no longer forces
    8/15 classes or scalar fallback across the rest of the matrix: 4096×4096
    outlier-row MXFP8 `matvec_par` **1,902–1,973 µs -> 1,060 µs (1.8× faster)**.
    100% bit-identical.
- **`Ptq1Matrix` sign-only fast path (`src/ptq1.rs`)**: 2-row interleaved AVX2
  `vpsignd` (`dot_block_sign_2rows_avx2`, `dot_block_sign_avx2::<1..=4>`) and
  NEON parity when prepared activations satisfy `|u| < 2^27` (zero multiplies,
  zero limb splits, zero scratch, zero outlier passes): 4096×4096 Hadamard-1024
  `matvec_par` **712–889 µs -> 585 µs (1.22–1.52× faster)**. 100% bit-identical.
- **`HybridTQ19` codegen pin (`src/hybrid.rs`)**: extracted `#[inline(never)]`
  2-block/32-weight AVX2 (`reconstruct_blocks_avx2`), SSE2, and NEON
  reconstruction kernels plus `.with_min_len(64)` Rayon chunking, eliminating
  build-to-build 38–50% LLVM codegen bistability (**4,115–5,690 µs -> 3,704 µs**,
  1.11–1.54× faster). 100% bit-identical.

### Validation

- Extended `tests/actquant_validation.rs` with `I512` differential tests across
  odd block counts, >64-bit MXFP8 exponent spreads, zero activations, both
  rounding modes, and sequential/parallel parity.
- All release validation suites (`blockscaled_validation`, `ptq1_validation`,
  `actquant_validation`, `tq19_validation`, `rowscaled_batch_validation`, etc.)
  pass against `g_math 0.7.7` from crates.io.

## [0.1.6] - 2026-11-26

Additive: every released result is unchanged. Verified against g_math 0.7.6
(the Walsh-Hadamard transform of `Ptq1Matrix` is g_math's
`walsh_hadamard_blocks_in_place`).

### Added

- **`Ptq1Matrix`**: ternary weights in the PTQ1_0 GGUF block layout (128
  weights in 28 bytes: base-3 trits packed five and four per byte, one
  binary16 scale per block), computed on exactly at 1.75 bits per weight.
  Every byte decodes by the integer formula of the format (`((q * 3^n mod
  256) * 3) >> 8`), every finite binary16 scale is an exact integer times
  `2^-24`. `with_hadamard(block, signs)` applies the checkpoints' input
  rotation `H D x / sqrt(block)` (block a power of four up to 4096) on the
  exact integers, the `1 / sqrt(block)` folded into the one rounding. The
  forms of the other scaled matrices: `matvec`, `_par`, `matvec_q2f(_par)`,
  `matvec_batch_par(_into)`, `matvec_q2f_batch_par(_into)`, `with_rounding`,
  `dequant_row_exact`. Kernels: each row's block scales are folded into
  16-bit weights (blocks within four binades of the row's largest scale;
  smaller ones added per block, exactly), a row panel is decoded once and
  run against four activations at a time by 16-bit multiply-adds over exact
  activation limbs (width chosen per call from the activations' range).
- **`RowScaledTQ19`**: `matvec_batch_par`, `_into` and
  `matvec_q2f_batch_par` load each 16-column weight chunk once for four
  activations and multiply 16-bit pairs (the activations as exact 11-bit
  limbs, the lanes moved to 64 bits before they can overflow): 2304 x 3072
  at 8 activations in 0.37-0.53x the time (two runs; the old path varies
  more than the new), the 200058-row head at 8 in 0.31-0.47x;
  `matvec_rows(rows, x)` and `matvec_rows_q2f`: the outputs of a subset of
  rows, equal to those rows of `matvec`.
- **`I16Matrix`**: a dense i16 matrix with an exact `matvec_i64(_par)`
  (`sum F[r][j] * t[j]` in i64 for every i16 input: 32-bit lanes moved to 64
  bits on a period derived from the largest entries; a pair of -32768
  products takes the exact scalar path). 200058 x 256 in 3.6 ms on 4 cores.
- **`NvFp4Matrix` / `MxFp8Matrix::matvec_q2f_batch_par(_into)`**: the
  batched wide output, by the same decode-once kernels as
  `matvec_batch_par`.
- **`bits::f32_to_raw`, `f32_to_storage_raw`, `f32_to_fixed`**: binary32
  patterns at a fixed-point format, truncated toward zero like the 16-bit
  decoders (`decompose_f32` is the exact value).

### Validation

- `tests/ptq1_validation.rs`: exact-fraction references (decode, binary16,
  the transform with and without signs), each value confirmed by mpmath at
  200 digits with a real square root; a 2304 x 2048 random differential
  against an independent integer reference, batches 1..9 and 64, 1/2/3/8
  threads; worst-case lanes (folded weights 2047 * 2^4, every limb at its
  largest) and outlier blocks; construction errors. Unit tests: the decode
  equal to the format's reference loop for every byte at every position,
  the canonical encoding round trip, all finite binary16 patterns.
- `tests/rowscaled_batch_validation.rs`: mpmath references for every
  batched and row-subset form at both roundings (Q22.10, Q16.16, column
  tails); batched equal to single at batches 1..9, 16, 64 and 1/2/3/8
  threads; worst-case lanes at every limb count.
- `tests/i16_gemv_validation.rs`: references (integers, confirmed by
  mpmath) in every lane regime, including a pair whose products sum to 2^31.
- `tests/f32_decoder_validation.rs`: 153 binary32 patterns against mpmath
  at six formats.
- `tests/blockscaled_validation.rs`: the batched wide forms against the
  references; the reference generator now confirms every output by mpmath.
- Planted kernel changes (decode, fold, limb widths, flush periods, outlier
  blocks, the pair fallback) each fail a gate.

## [0.1.5] - 2026-11-24

Every released result is unchanged unless a matrix is switched to
`Rounding::Nearest`. Verified against g_math 0.7.3 to 0.7.5.

### Added

- **`Rounding { Default, Nearest }`** on `RowScaledTQ5`, `RowScaledTQ19`,
  `TQ19Matrix`, `PlanarTQ19`, `HybridTQ19`, `NvFp4Matrix`, `MxFp8Matrix`
  (`with_rounding`, `rounding`; `from_tq19` repacks keep the mode).
  `Default` is the released rounding (floor for the row- and block-scaled
  forms, toward zero for the TQ1.9 forms, two roundings in
  `RowScaledTQ19`). `Nearest` rounds the exact value once to nearest, ties
  toward +infinity, in every form (par, batch, batch_into, q2f): no half-unit
  bias per output. The same speed.
- **`matvec_wide_act(_par)`** on `NvFp4Matrix`, `MxFp8Matrix`,
  `RowScaledTQ5`: activations at Q32.32 or Q64.64 (any i64 / i128 split),
  the exact value rounded once at that format. The activations run as
  exact 30-bit limbs through the 32-bit kernels (all-zero limbs skipped),
  combined at 512 bits: a precision reference path. The i128 word gains the
  wide epilogues, so `RowScaledTQ19` and the TQ1.9 `q2f` forms run at
  Q64.64 through their generic methods.
- **Activation quantisation, exact** (`quantize_nvfp4`, `quantize_mxfp8`,
  `Nvfp4Activation`, `Mxfp8Activation`, and `matvec_quantized` on
  `NvFp4Matrix` / `MxFp8Matrix`): the rule block-scaled checkpoints declare
  for expert inputs (NVFP4: per-row `amax / 1536`, four-over-six block
  scales chosen by the exact sum of absolute errors, a tie keeps 6, E2M1
  and E4M3 nearest-even; MXFP8: the smallest power of two keeping every
  element within 448), evaluated exactly in integers. The runtimes evaluate
  it in binary32 and disagree on the operation order; this is the rule
  itself, no float. `matvec_quantized` forms the exact sum over both
  quantised operands, rounded once: a reference path for evaluating the
  rule's effect on a model.

### Changed

- `matvec_batch_par(_into)` on `NvFp4Matrix` with few activations (up to 8
  activation halves, the speculative-checking sizes) decodes each row once
  in registers for all of them instead of through the scratch tile: the
  same results; batch 2 at 2304 x 2304 287 -> ~240 us.

### Validation

- `tests/rounding_wide_validation.rs`: every form under `Nearest` and the
  wide paths against 512-bit references from the stored weights; widened
  32-bit activations equal to `matvec`. `tests/blockscaled_validation.rs`:
  the Fraction references gain nearest values, every form checked under
  both modes. `tests/actquant_validation.rs`: codes, scales and quantised
  matvecs equal an independent Fraction implementation of the rule (48
  rows; 137 blocks choose 4, 59 error ties keep 6, zero and subnormal block
  scales reached; flipping the tie rule fails the gate).

## [0.1.4] - 2026-11-23

Block-scaled weights computed on directly, exactly, in integers. Nothing
already shipped changes: every existing kernel returns the same integers.
Verified against g_math 0.7.3 and 0.7.4.

### Added

- `NvFp4Matrix`: four-bit E2M1 codes, an E4M3 scale per 16 columns and one
  `amax / den` factor per matrix, at the stored 4.5 bits per weight.
  `value = E2M1(code) * E4M3(scale) * amax / den`; the factor is held as an
  exact fraction (`den` is not a power of two in shipped checkpoints), so a
  row costs one exact floor division at the end, by a precomputed
  reciprocal. Codes are regrouped once at construction (same bytes) so one
  load gives sixteen codes in column order; `to_codes` returns the stored
  layout.
- `MxFp8Matrix`: E4M3 elements and a UE8M0 scale per 32 columns (8.25 bits
  per weight). Single rows run in 16-bit exponent classes with the block
  shift folded into a table; batches decode each row once into two 16-bit
  limbs per weight.
- Both: `matvec`, `matvec_par`, `matvec_batch_par(_into)`, `matvec_q2f(_par)`
  with the signatures and output rounding of `RowScaledTQ5`
  (`floor(sum value * x)`, panic past the word), `dequant_row_exact`,
  `simd_eligible`. Any matrix outside the AVX2 bounds (block scales far
  apart) takes the exact scalar path (i128, or I512 for MXFP8 scale spreads
  beyond 52).
- `bits`: `E2M1_X2` / `e2m1_x2`, `decompose_e4m3`, `ue8m0_exponent`,
  `decompose_f32`, as integers and powers of two (no float type).

### Validation

- `tests/blockscaled_validation.rs`: the decoders against Fraction values
  from the format definitions for every pattern; 229 reference rows
  (scripts/generate_blockscaled_refs.py, Fraction arithmetic, no floats) at
  subnormal, zero, negative and largest scales, UE8M0 0 and 254, amax/den of
  every kind and |x| up to 2^31, every form and each row alone (value or
  panic); a random differential at 2304 x 2304 and 2304 x 1152 with batches
  1 to 9 and 64 at 1, 2, 3 and 8 threads, every SIMD class count and the
  scalar paths: 3.3 million row outputs, all exact. With `GMI_REAL_SLICES`,
  real checkpoint slices against exact outputs
  (scripts/generate_blockscaled_real_refs.py). Mutations of the kernels
  (nibble order, class tables, limb shift and order, floor division) each
  fail the gate.

### Speed

i7-7700, 4 cores / 8 threads, one of 16 matrices per call (DRAM, as a
model's experts), us per call, against `RowScaledTQ5` at the same shape:

| 2304 x 2304 | TQ5 | NVFP4 | MXFP8 |
|---|---|---|---|
| bits per weight | 8.03 | 4.50 | 8.25 |
| matvec, 1 thread | 496 | 518 | 2180 |
| matvec_par | 210 | 149 | 529 |
| matvec_batch_par, 64 | 4673 | 5403 | 10050 |

On these 4 cores NVFP4 decode is compute-bound (the shuffle port decodes
two codes per byte); with more cores it reaches the bandwidth bound at
about 0.56 of TQ5's bytes. MXFP8's 18-bit elements need several 16-bit
multiply-adds each.

## [0.1.3] - 2026-11-22

Speed only; every result is the same integer as in 0.1.2. Verified against
g_math 0.7.2 and 0.7.3.

### Changed

- `RowScaledTQ5::matvec_batch_par` (and `_into`): a 3-row by 4-token register
  tile replaces the 4 x 4 one, whose 16 accumulators, 4 widened weight
  vectors and one activation (21) exceeded AVX2's 16 vector registers and
  spilled on every step. The 1 to 3 tokens left over in a chunk run a
  3 x 1..3 tile instead of one dot per row and token, which is what batches
  of 2 and 3 take. Batch 64: 12 to 21 percent faster; batches of 2, 3 and 8:
  10 to 22 percent (i7-7700, 8 threads).
- `RowScaledTQ5::matvec_par` and `matvec_q2f_par`: below 256 KiB of weights
  the calling thread does the work (a fork/join across the pool cost more
  than the rows), and parallel tasks take at least 64 KiB of weights each.

### Validation

- `perf_gate/` (not packaged): every RowScaledTQ5 entry point against the
  published 0.1.2 on shapes that reach every path (rows and columns on and
  off the tile and SIMD widths, batches 1 to 9 and 64, activations with
  sparse, dense and unsplittable high halves, scales that reach the overflow
  panic), at Q22.10 and Q16.16: 6912 outcomes, panics included, all equal.

## [0.1.2] - 2026-10-17

Licence only; the code is identical to 0.1.0 and 0.1.1. Verified against
g_math 0.7.0.

### Licence

- Source-available under PolyForm Noncommercial 1.0.0 (`LICENSE.md`);
  `Cargo.toml` declares `PolyForm-Noncommercial-1.0.0`. This replaces the
  proprietary `LICENSE` of 0.1.0 and 0.1.1.
- `MANIFERENCE-GRANT.md`: everyone licensed for maniference (PolyForm
  Noncommercial, PolyForm Small Business or a commercial licence) may use
  g_math_inference as part of maniference on the same terms. Use apart from
  maniference, or to build a competing inference engine, is not covered.
- `COMMERCIAL.md`: component licences at one fifth of the maniference
  price, a perpetual licence at 3x, a field-of-use limit, and a competitor
  licence by agreement.

## [0.1.1] - 2026-10-17

Licence only; the code is identical to 0.1.0. Verified against g_math 0.7.0.

### Licence

- `LICENSE` grants a free 30-day evaluation for non-production use (0.1.0
  granted no use without a licence agreement). Production use and
  redistribution still require a licence agreement; enquiries to
  niels@nierto.com.

## [0.1.0] - 2026-10-17

Verified against g_math 0.7.0.

### Added

- The ternary inference kernels, formerly the module `g_math::tq19` behind
  the `inference` feature of g_math (up to 0.6.8), as their own crate:
  `TQ19Matrix`, `PlanarTQ19`, `HybridTQ19`, `RowScaledTQ19`, `RowScaledTQ5`;
  `tq19_dot`, `tq19_dot_q2f`, `trit_dot`, `packed_trit_dot`, the matvec
  family (plain, `_par`, `_batch`, `_batch_par`, `_batch_par_into`,
  `_q2f`, `_q2f_par`, `_q2f_batch_par`) and `packed_trit_matvec(_par)`;
  `TqWord`, `WideOutput`; the weight decoders (`bits`) and the quantisers
  (`quantize`); the AVX2 kernels.
- Every result is bit-identical to g_math 0.6.7's module: the differential
  gate compares each kernel with g_math 0.6.7 at its six builds (realtime
  F = 10 and 16, compact, embedded, balanced, scientific) and finds no
  difference in value, error or panic.

### Changed (from g_math 0.6.x's module)

- The kernels take activation slices of a format, `&[Fixed<S, F>]`, instead
  of raw integers of the build profile; `Fixed::from_raw_slice` /
  `raw_slice` convert without copying. The wide outputs are `Compute<T>`.
- Paths: `g_math::tq19::X` is `g_math_inference::X`.

### Licence

Proprietary (see `LICENSE`), with a free 30-day evaluation for non-production use; licensing enquiries to niels@nierto.com. The versions of this code published inside
g_math 0.4.x to 0.6.8 remain available under MIT or Apache-2.0.
