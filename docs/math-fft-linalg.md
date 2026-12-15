# Math, FFT, and linear algebra

The numeric heavyweights are three opt-in, `no_std`, zero-external-dependency,
`unsafe`-free crates. Enable them through facade features `math`, `fft`, and
`linalg`; on the facade they are exposed as named modules (`numrust::math`,
`numrust::fft`, `numrust::linalg`), and each crate can also be used directly.

| Crate | Facade feature | Facade module | Depends on | Oracle coverage |
|---|---|---|---|---|
| `numrust-math` | `math` | `numrust::math` | none | 4,863 cases (31 unary + 14 binary) |
| `numrust-fft` | `fft` (pulls `core`, `math`) | `numrust::fft` | `numrust-core`, `numrust-math` | 514 transform/frequency cases + 40 errors |
| `numrust-linalg` | `linalg` (pulls `core`, `math`) | `numrust::linalg` | `numrust-core`, `numrust-math` | 568 cases + 41 errors |

## `numrust-math`

Deterministic pure-Rust elementary math functions matching NumPy 2.5.5 unary
and binary math-ufunc semantics. No platform libm is called; the backend uses
only `core` (`f64::mul_add` plus ordinary IEEE-754 operations), with
double-double range reduction and polynomials.

### API shape

- **31 unary f64 functions** at the crate root (plus `_f32` variants):
  `exp`, `exp2`, `expm1`, `log`, `log2`, `log10`, `log1p`, `sqrt`, `cbrt`,
  `sin`, `cos`, `tan`, `arcsin`, `arccos`, `arctan`, `sinh`, `cosh`, `tanh`,
  `arcsinh`, `arccosh`, `arctanh`, `reciprocal`, `abs`, `sign`, `floor`,
  `ceil`, `trunc`, `rint`, `deg2rad`, `rad2deg`, `square`.
- **14 binary f64 functions** (plus `_f32`): `power`, `float_power`, `hypot`,
  `arctan2`, `maximum`, `minimum`, `fmax`, `fmin`, `copysign`, `remainder`,
  `r#mod` (`mod` operator alias; `mod_f32` for f32), `divmod` (returns
  `(quotient, remainder)`), `logaddexp`, `logaddexp2`. `floor_divide` is also
  exported for f64.
- Single-precision variants use a `_f32` suffix (`exp_f32`, `power_f32`, ...).
  `float_power_f32` returns `f64`, matching NumPy 2.5.5's float32→float64
  upcast contract.
- Features: `default = []`; `std` and reserved `platform-libm` are no-ops and
  do not change the verified pure-Rust numerical path.

```rust
use numrust_math::{divmod, exp, exp_f32, power, sqrt};

assert!((exp(1.0) - core::f64::consts::E).abs() < 1e-15);
assert_eq!(sqrt(4.0), 2.0);
assert_eq!(power(2.0, 10.0), 1024.0);
assert_eq!(divmod(7.0, 3.0), (2.0, 1.0));
assert_eq!(exp_f32(0.0), 1.0);
```

### Algorithms and ULP policy

- **Exact IEEE operations (0 ULP):** `abs`, `sign`, `floor`, `ceil`, `trunc`,
  `rint`, `reciprocal`, finite `sqrt`, `square`, `maximum`, `minimum`, `fmax`,
  `fmin`, `copysign` — including signed-zero significance and NumPy's tie
  selection rules for `maximum`/`minimum`/`fmax`/`fmin`.
- **Near-exact (≤1 ULP):** `deg2rad` / `rad2deg` constant multiplications.
- **ULP (≤4 ULP):** libm-dependent functions (`exp*`, `log*`, trig,
  hyperbolic/inverse, `cbrt`, `power`/`float_power`, `hypot`, `arctan2`,
  `remainder`/`mod`/`divmod`, `logaddexp*`). Special-case contracts (±inf, NaN,
  ±0, overflow to inf, underflow to zero) are still exact; NaN outputs are
  canonical positive quiet NaNs.
- **Large trig arguments:** a Payne–Hanek-style reduction handles huge finite
  inputs up to `1e300` using extended-precision π parts rather than naive
  range reduction.
- **Warnings:** NumPy emits `RuntimeWarning` for invalid domains,
  divide-by-zero, overflow, and underflow. Rust has no warning channel;
  conditions are represented by IEEE-754 values (for example `log(0.0) ==
  -inf`, `sqrt(-1.0)` is NaN). NaN payload/sign bits are not modeled.
- **Special functions:** NumPy 2.5.5 exposes no public `np.erf`/`np.erfc`/
  `np.gamma`/`np.lgamma` ufuncs and no `np.special` module (`scipy` is not in
  the pinned environment); `np.euler_gamma` is the only related constant. The
  oracle records these availability probes with 0 special-function cases, and
  no separate special-function ufuncs are exposed.

All 4,863 oracle cases (2,497 unary + 2,366 binary across float64/float32;
2,432 f64 + 2,431 f32) pass under this policy, including signed-zero, NaN,
±inf, subnormal, domain, and overflow edge inputs.

## `numrust-fft`

Caller-buffer FFT operations matching NumPy 2.5.5 `numpy.fft` wrapper
semantics and error contracts.

### Operations

- `fft`, `ifft`, `rfft`, `irfft`
- `fft2`, `ifft2`, `fftn`, `ifftn`
- `fftshift`, `ifftshift` (exact permutations)
- `fftfreq`, `rfftfreq` (exact `f64` frequency generators)

### Inputs, axes, and norms

- Complex transforms accept real (`f64`/`f32`) and complex
  (`Complex128`/`Complex64`) input slices through the `ComplexInput` trait,
  matching NumPy's promotion of real input to a complex spectrum. `irfft` takes
  complex input and returns real output.
- `axis: Option<isize>` normalizes negative axes and reproduces NumPy's
  `axis=None` `TypeError` contract; `n: Option<isize>` truncates/zero-pads and
  reproduces non-positive-`n` `ValueError` messages. 2-D/N-D functions take
  `s: Option<&[isize]>` and `axes: Option<&[isize]>`.
- `Norm::{Backward, Forward, Ortho}` (also parseable via `Norm::parse`)
  matches NumPy's `norm=` scaling. `rfft` returns the non-negative half-spectrum
  (`n/2 + 1`); `irfft`'s default target length is `2 * (m - 1)`; complex input
  to `rfft` is rejected with NumPy's `TypeError` message.
- Frequency generators always return `f64`, as in NumPy.

### Allocation and scratch contract

By default the crate performs **no allocation**: every transform takes
`out: &mut [Complex<T>]`/`&mut [T]` of the exact output element count and
`scratch: &mut [Complex<T>]` with `scratch.len() >= 4 * L`, where `L` is the
largest transform length along any transformed axis (`n`, or the maximum
target size in `s`/the input shape). Shifts take only `out`; frequency
generators take an `f64` output slice. Wrong lengths return `FftError` with
NumPy-compatible messages.

`numrust-fft`'s optional `alloc` feature adds `fft_vec`, `ifft_vec`,
`rfft_vec`, `irfft_vec`, `fftshift_vec`, `ifftshift_vec`, `fftfreq_vec`,
`rfftfreq_vec`, which allocate their own output and scratch. This feature is
**separate** from the facade `alloc` feature (which forwards only to
`numrust-array?/alloc`); enable `numrust-fft/alloc` directly or build with
`--all-features`.

```rust
use numrust_core::Complex128;
use numrust_fft::{fft, ifft, Norm};

let input = [1.0_f64, 2.0, 3.0, 4.0];
let mut out = [Complex128::new(0.0, 0.0); 4];
let mut scratch = [Complex128::new(0.0, 0.0); 16];
fft(&input, &[4], None, Some(-1), Norm::Backward, &mut out, &mut scratch).unwrap();
assert!((out[0].re - 10.0).abs() < 1e-12);

let mut roundtrip = [Complex128::new(0.0, 0.0); 4];
ifft(&out, &[4], None, Some(-1), Norm::Backward, &mut roundtrip, &mut scratch).unwrap();
for (got, want) in roundtrip.iter().zip(input.iter()) {
    assert!((got.re - want).abs() < 1e-12);
    assert!(got.im.abs() < 1e-12);
}
```

### Algorithm and tolerances

- The 1-D kernel is a mixed-radix Cooley–Tukey transform (smallest prime factor
  recursion) with a direct DFT for prime factors and lengths up to 4.
- Twiddles come from `numrust-math`'s deterministic `sin`/`cos`; quarter-turn
  twiddles are exact. Multidimensional transforms apply successive axis passes.
- All 514 oracle transform/frequency cases and all 40 error contracts pass.
  General `f64`/`Complex128` transforms are compared with NumPy 2.5.5
  pocketfft at `rtol = atol = 1e-12`; length-1/impulse/constant/alternating
  patterns are exact, and shifts and frequency generators are checked
  bit-for-bit.
- `FftError` carries an `ErrorKind` mapping to Python exception classes
  (`ValueError`, `TypeError`, `IndexError`, `ZeroDivisionError`) and a
  stack-allocated message; invalid `norm` strings longer than 79 bytes are
  truncated in the diagnostic.

### Limitations

- General transform outputs are tolerance-evaluated, not bit-identical to
  NumPy's pocketfft (a pure-Rust mixed-radix backend is not derived from or
  bit-equal to pocketfft).
- Prime-length transforms use an `O(n^2)` direct DFT base (no Bluestein
  acceleration yet), which is slower than pocketfft for large prime lengths.
- `f32`/`Complex64` is supported by the generic API and tested for
  roundtrip/tolerance/edge behavior, but pinned oracle vectors cover only
  `f64`/`Complex128` transforms and `f64` frequencies.
- `rfft` rejects complex input; `axis=None` is an error contract; length-0
  transforms are error contracts.

## `numrust-linalg`

Caller-buffer, allocation-free linear algebra matching NumPy 2.5.5
`numpy.linalg`/array-product semantics, with no fixed matrix-size limit.

### Operations and algorithms

All routines take borrowed row-major data slices plus shape slices and write
into caller-provided output/work buffers:

| Operations | Algorithm / notes |
|---|---|
| `solve`, `inv`, `det`, `slogdet`, `matrix_power` (f64/f32) | Partial-pivoting LU; `det`/`slogdet` handle sign and singular cases with NumPy error contracts |
| `matrix_power_i64` | Exact integer powers via repeated squaring; rejects negative exponents with `LinAlgError::NegativeIntegerPower` |
| `cholesky` | Lower/upper factorization of SPD matrices; non-positive/NaN pivot → `NotPositiveDefinite` |
| `qr` | Householder QR, `QrMode::{Reduced, Complete}` (parseable by name) |
| `svd` | General one-sided Jacobi SVD, `full_matrices` and `compute_uv` options |
| `eig` | Real inputs converted to complex; shifted complex QR iteration with Wilkinson shifts; returns `Complex64`/`Complex128` eigenvalues and eigenvectors; eigenvectors are nullspace bases from Gauss–Jordan reduction, orthonormalized as needed for repeated eigenvalues; includes a convergence guard falling back to the current diagonal on pathological inputs |
| `eigh` | Cyclic Jacobi on the selected triangle (`Uplo::{Lower, Upper}`), eigenvalues ascending, orthonormal eigenvectors |
| `norm` | Vector orders `None, 1, 2, inf, -1, -inf`; matrix orders `None/fro, nuc, 1, -1, 2, -2, inf, -inf`; 3-D+ `ord=None`; `NormOrder` parses tokens |
| `matmul` (NumPy `@`), `dot`, `transpose` | Batched/2-D real `f64`/`f32`/`i64`; NumPy shape/broadcast/axis error contracts |

Scratch helpers: `qr_scratch_len`, `svd_scratch_len`, `eig_pivot_len`,
`eig_scratch_len`, `norm_scratch_len`, `matrix_power_scratch_len`. Every
routine writes into caller-provided output/scratch slices and never allocates.

```rust
use numrust_linalg::{det, inv, solve};

let a = [4.0_f64, 7.0, 2.0, 6.0];
let mut work = [0.0_f64; 4];
let mut out = [0.0_f64; 4];
inv(&a, &[2, 2], &mut out, &mut work).unwrap();
assert!((out[0] - 0.6).abs() < 1e-12);
let mut w = [0.0_f64; 4];
solve(&a, &[2, 2], &[1.0, 2.0], &[2], &mut w, &mut work).unwrap();
assert!((w[0] - (-0.8)).abs() < 1e-12);
let mut dw = [0.0_f64; 4];
let d = det(&a, &[2, 2], &mut dw).unwrap();
assert!((d - 10.0).abs() < 1e-12);
```

### Tolerances and invariants

All 568 oracle cases and 41 error contracts pass:

- **Unique-output operations** (`solve`, `inv`, `det`, `slogdet`, `cholesky`,
  `norm`, `matrix_power`, `matmul`, `dot`, `transpose`): `f64` tolerance
  `rtol = atol = 1e-12`; `f32` `rtol = 1e-5`, `atol = 1e-6`; ill-conditioned
  fixtures `rtol = 1e-6`, `atol = 1e-8`. Integer `matrix_power_i64`, `matmul`,
  `dot`, and `transpose` results are exact.
- **Sign/order-ambiguous decompositions** (`qr`, `svd`, `eig`, `eigh`): checked
  by algebraic invariants (`A = QR`, `U S Vh = A`, `A V = V diag(w)`,
  orthonormality, spectral order) and unique spectral values rather than
  element-wise LAPACK equality, because LAPACK's eigenvector signs and ordering
  are platform/build-dependent.
- Integer matrices are converted to `f64` for decomposition routines, matching
  NumPy; exact integer paths remain for the integer products and powers.
- `LinAlgError` is a single enum covering NumPy `LinAlgError`, `ValueError`,
  and `AxisError` branches, with inline shapes/strings so exact NumPy messages
  stay allocation-free (invalid `norm` strings stored inline). Rust buffer
  length/shape contracts add `BufferLengthMismatch`/`OutputShapeMismatch`.

### Limitations

- Complex **inputs** are not implemented (the oracle has no complex input
  fixtures); complex **outputs** are implemented for `eig` via
  `numrust_core::{Complex64, Complex128}`.
- `matmul`/`dot`/`transpose` cover real `f64`/`f32`/`i64`.
- `matrix_power_i64` rejects negative powers with
  `LinAlgError::NegativeIntegerPower` rather than computing an integer inverse;
  use floating `matrix_power` for negative exponents.
- `qr`/`svd`/`eig`/`eigh` signs and vector ordering are
  implementation-defined; `eig` has a convergence guard falling back to the
  current diagonal on pathological non-converging inputs.
- Operations that NumPy restricts to 2-D reject higher-rank arrays with
  `LinAlgError::UnsupportedRank` (or dimensionality errors); `norm` supports
  3-D+ `ord=None`.
- Multivariate-normal internal factorization lives in `numrust-random`
  (symmetric-PSD Jacobi) rather than this crate.
