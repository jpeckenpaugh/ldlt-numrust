//! Cholesky factorization (`potrf` lower/upper semantics).
//!
//! NumPy 2.5.5 reference: `numpy/linalg/_linalg.py::cholesky` and
//! `numpy/linalg/_umath_linalg.c.src` (LAPACK `potrf`). Only the selected
//! triangle of the input is read: the lower triangle when `upper == false`,
//! the upper triangle when `upper == true`.

use crate::error::LinAlgError;
use crate::scalar::RealFloat;
use crate::util::{check_input_len, check_output_len, require_square};

/// Computes the Cholesky factor of a symmetric positive-definite matrix.
///
/// With `upper == false`, writes lower-triangular `L` with `L L^T = A`; with
/// `upper == true`, writes upper-triangular `U` with `U^T U = A`. The unused
/// triangle of `out` is zeroed. Returns
/// [`LinAlgError::NotPositiveDefinite`] if a diagonal pivot is not strictly
/// positive.
pub fn cholesky<F: RealFloat>(
    a: &[F],
    shape: &[usize],
    upper: bool,
    out: &mut [F],
) -> Result<(), LinAlgError> {
    let n = require_square(shape)?;
    check_input_len(a.len(), n * n)?;
    check_output_len(out.len(), n * n)?;
    let nn = n * n;
    for v in &mut out[..nn] {
        *v = F::zero();
    }
    if upper {
        for i in 0..n {
            for j in i..n {
                let mut sum = a[i * n + j];
                for k in 0..i {
                    sum = sum - out[k * n + i] * out[k * n + j];
                }
                if i == j {
                    if sum.is_nan_val() || sum <= F::zero() {
                        return Err(LinAlgError::NotPositiveDefinite);
                    }
                    out[i * n + i] = sum.sqrt_val();
                } else {
                    out[i * n + j] = sum / out[i * n + i];
                }
            }
        }
    } else {
        for i in 0..n {
            for j in 0..=i {
                let mut sum = a[i * n + j];
                for k in 0..j {
                    sum = sum - out[i * n + k] * out[j * n + k];
                }
                if i == j {
                    if sum.is_nan_val() || sum <= F::zero() {
                        return Err(LinAlgError::NotPositiveDefinite);
                    }
                    out[i * n + i] = sum.sqrt_val();
                } else {
                    out[i * n + j] = sum / out[j * n + j];
                }
            }
        }
    }
    Ok(())
}
