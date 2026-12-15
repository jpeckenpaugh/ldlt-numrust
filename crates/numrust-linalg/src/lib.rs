//! `no_std`, allocation-free, `unsafe`-free linear algebra matching NumPy
//! 2.5.5 `numpy.linalg` and array-product semantics on the pinned oracle
//! vectors (`tools/numpy_oracle/vectors/linalg.json`, 568 successful cases and
//! 41 error contracts).
//!
//! # Scope and API shape
//!
//! Every routine takes row-major borrowed slices plus shape slices and writes
//! into caller-provided output and scratch slices; the crate never allocates
//! and has no fixed matrix-size limit. It depends only on `numrust-core`
//! (complex scalars) and `numrust-math` (deterministic `sqrt`/`hypot`/`log`).
//!
//! * `solve` / `inv` / `det` / `slogdet` / `matrix_power`: partial-pivoting LU
//!   for `f64`/`f32`; `matrix_power_i64` preserves exact `int64` powers.
//! * `cholesky`: lower/upper factorization of SPD matrices.
//! * `qr`: Householder QR (`reduced`/`complete`).
//! * `svd`: general one-sided Jacobi SVD (`full_matrices`, `compute_uv`).
//! * `eig`: general real matrices via shifted complex QR iteration, returning
//!   `Complex64`/`Complex128` eigenvalues and eigenvectors exactly as NumPy
//!   2.5.5 does.
//! * `eigh`: symmetric cyclic Jacobi (`UPLO=L/U`, ascending eigenvalues).
//! * `norm`: vector orders `None,1,2,inf,-1,-inf`; matrix orders
//!   `None/fro,nuc,1,-1,2,-2,inf,-inf`; 3-D+ `ord=None`.
//! * `matmul` (NumPy `@`), `dot`, and `transpose` for `f64`/`f32`/`i64`.
//!
//! # Numerical tolerances and deviations
//!
//! Eval class: **approximate** (matches `LINALG.md`). The oracle guidance is
//! float64 `rtol=1e-12, atol=1e-12`; float32 `rtol=1e-5, atol=1e-6`;
//! ill-conditioned fixtures `rtol=1e-6, atol=1e-8`. Integer matrices are
//! converted to `f64` by callers for decomposition routines (or by the crate
//! API using `f64`), matching NumPy; `matrix_power_i64`, `matmul`, `dot`, and
//! `transpose` preserve `i64` results exactly.
//!
//! QR, SVD, `eig`, and `eigh` column/vector signs and ordering are
//! implementation-defined (LAPACK itself does not fix them across backends);
//! tests validate their algebraic invariants and compare
//! singular/eigenvalue multisets within the oracle tolerances instead of
//! element-wise LAPACK equality. `eig` uses a convergence guard that falls back
//! to the current diagonal on pathological non-converging inputs.
//!
//! Complex **inputs** are not implemented (the oracle contains no complex
//! input fixtures); complex **outputs** are implemented for `eig` via
//! `numrust_core::{Complex64, Complex128}`. `matmul`/`dot`/`transpose` cover
//! the real dtypes represented in the oracle (`f64`, `f32`, `i64`).
//!
//! # Example
//!
//! ```
//! use numrust_linalg::{det, inv, solve};
//!
//! let a = [4.0_f64, 7.0, 2.0, 6.0];
//! let mut work = [0.0_f64; 4];
//! let mut out = [0.0_f64; 4];
//! inv(&a, &[2, 2], &mut out, &mut work).unwrap();
//! assert!((out[0] - 0.6).abs() < 1e-12);
//! let mut w = [0.0_f64; 4];
//! solve(&a, &[2, 2], &[1.0, 2.0], &[2], &mut w, &mut work).unwrap();
//! assert!((w[0] - (-0.8)).abs() < 1e-12);
//! let mut dw = [0.0_f64; 4];
//! let d = det(&a, &[2, 2], &mut dw).unwrap();
//! assert!((d - 10.0).abs() < 1e-12);
//! ```

#![no_std]
#![forbid(unsafe_code)]
// Matrix kernels index row-major buffers by axis; explicit ranges are clearer
// than iterator adapters. LinAlgError carries inline shapes/strings so exact
// NumPy messages stay allocation-free. `svd` intentionally exposes the full
// NumPy parameter set (shape, layout flags, and four buffers).
#![allow(clippy::needless_range_loop)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::result_large_err)]

mod cholesky;
mod eig;
mod error;
mod lu;
mod norm;
mod ops;
mod qr;
mod scalar;
mod svd;
mod util;

pub use numrust_core::{Complex, Complex128, Complex64};

pub use cholesky::cholesky;
pub use eig::{eig, eig_pivot_len, eig_scratch_len, eigh, Uplo};
pub use error::{InlineShape, InlineStr, LinAlgError};
pub use lu::{det, inv, matrix_power, matrix_power_i64, matrix_power_scratch_len, slogdet, solve};
pub use norm::{norm, norm_scratch_len, NormOrder};
pub use ops::{dot, matmul, transpose};
pub use qr::{qr, qr_scratch_len, QrMode};
pub use scalar::{RealFloat, RingScalar};
pub use svd::{svd, svd_scratch_len};
