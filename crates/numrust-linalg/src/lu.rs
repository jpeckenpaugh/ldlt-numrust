//! LU-based dense solves: `solve`, `inv`, `det`, `slogdet`, and
//! `matrix_power`.
//!
//! NumPy 2.5.5 reference: `numpy/linalg/_linalg.py` wrappers around LAPACK
//! `gesv`/`getrf`/`getri`/`getrs` semantics. Partial pivoting is used for
//! numerical stability; an exactly zero pivot is reported as a singular
//! matrix, matching LAPACK `getrf` info > 0.

use crate::error::LinAlgError;
use crate::scalar::{RealFloat, RingScalar};
use crate::util::{check_input_len, check_output_len, require_square};

/// In-place LU solve with partial pivoting.
///
/// `a` holds the row-major `n x n` matrix and is overwritten with its U factor.
/// `b` holds `n x nrhs` right-hand sides row-major and is overwritten with the
/// solution. Returns `false` if an exactly zero (or NaN) pivot is encountered.
pub(crate) fn lu_solve_in_place<F: RealFloat>(
    a: &mut [F],
    b: &mut [F],
    n: usize,
    nrhs: usize,
) -> bool {
    for k in 0..n {
        let mut p = k;
        let mut max = a[k * n + k].abs_val();
        for i in (k + 1)..n {
            let v = a[i * n + k].abs_val();
            if v > max {
                max = v;
                p = i;
            }
        }
        if max.is_nan_val() || max <= F::zero() {
            return false;
        }
        if p != k {
            for j in 0..n {
                a.swap(k * n + j, p * n + j);
            }
            for c in 0..nrhs {
                b.swap(k * nrhs + c, p * nrhs + c);
            }
        }
        let pivot = a[k * n + k];
        for i in (k + 1)..n {
            let factor = a[i * n + k] / pivot;
            a[i * n + k] = F::zero();
            for j in (k + 1)..n {
                a[i * n + j] = a[i * n + j] - factor * a[k * n + j];
            }
            for c in 0..nrhs {
                b[i * nrhs + c] = b[i * nrhs + c] - factor * b[k * nrhs + c];
            }
        }
    }
    for i in (0..n).rev() {
        for c in 0..nrhs {
            let mut sum = b[i * nrhs + c];
            for j in (i + 1)..n {
                sum = sum - a[i * n + j] * b[j * nrhs + c];
            }
            b[i * nrhs + c] = sum / a[i * n + i];
        }
    }
    true
}

/// Factors `a` with partial pivoting and accumulates determinant factors.
///
/// Returns `(det, sign, logabsdet)`. For singular matrices returns
/// `(0, 0, -inf)`.
fn det_factors<F: RealFloat>(a: &mut [F], n: usize) -> (F, F, F) {
    let mut det = F::one();
    let mut sign = F::one();
    let mut logabs = F::zero();
    for k in 0..n {
        let mut p = k;
        let mut max = a[k * n + k].abs_val();
        for i in (k + 1)..n {
            let v = a[i * n + k].abs_val();
            if v > max {
                max = v;
                p = i;
            }
        }
        if max.is_nan_val() || max <= F::zero() {
            return (F::zero(), F::zero(), -F::infinity());
        }
        if p != k {
            for j in k..n {
                a.swap(k * n + j, p * n + j);
            }
            det = -det;
            sign = -sign;
        }
        let pivot = a[k * n + k];
        if pivot < F::zero() {
            sign = -sign;
        }
        det = det * pivot;
        logabs = logabs + pivot.abs_val().log_val();
        for i in (k + 1)..n {
            let factor = a[i * n + k] / pivot;
            a[i * n + k] = F::zero();
            for j in (k + 1)..n {
                a[i * n + j] = a[i * n + j] - factor * a[k * n + j];
            }
        }
    }
    (det, sign, logabs)
}

/// Solves `a @ x = b` for a 1-D or 2-D right-hand side.
///
/// Shapes follow NumPy: `a_shape` must be `[n, n]`; `b_shape` is either `[n]`
/// or `[n, nrhs]`. The solution is written to `out` with the same shape as
/// `b`; `work` must hold at least `n * n` elements.
pub fn solve<F: RealFloat>(
    a: &[F],
    a_shape: &[usize],
    b: &[F],
    b_shape: &[usize],
    out: &mut [F],
    work: &mut [F],
) -> Result<(), LinAlgError> {
    let n = require_square(a_shape)?;
    check_input_len(a.len(), n * n)?;
    check_output_len(work.len(), n * n)?;
    let nrhs;
    if b_shape.len() == 1 {
        if b_shape[0] != n {
            return Err(LinAlgError::GufuncCoreDimMismatch {
                name: "solve1",
                operand: 1,
                core_dim: 0,
                signature: "(m,m),(m)->(m)",
                size: b_shape[0],
                expected: n,
            });
        }
        nrhs = 1;
        if b.len() != n {
            return Err(LinAlgError::BufferLengthMismatch {
                expected: n,
                actual: b.len(),
            });
        }
        check_output_len(out.len(), n)?;
    } else if b_shape.len() == 2 {
        if b_shape[0] != n {
            return Err(LinAlgError::GufuncCoreDimMismatch {
                name: "solve",
                operand: 1,
                core_dim: 0,
                signature: "(m,m),(m,n)->(m,n)",
                size: b_shape[0],
                expected: n,
            });
        }
        nrhs = b_shape[1];
        let expected = n * nrhs;
        if b.len() != expected {
            return Err(LinAlgError::BufferLengthMismatch {
                expected,
                actual: b.len(),
            });
        }
        check_output_len(out.len(), expected)?;
    } else {
        return Err(LinAlgError::UnsupportedRank {
            rank: b_shape.len(),
        });
    }

    work[..n * n].copy_from_slice(&a[..n * n]);
    out[..n * nrhs].copy_from_slice(&b[..n * nrhs]);
    if !lu_solve_in_place(&mut work[..n * n], &mut out[..n * nrhs], n, nrhs) {
        return Err(LinAlgError::SingularMatrix);
    }
    Ok(())
}

/// Multiplies two row-major square matrices into `out`.
fn matmul_square_float<F: RealFloat>(a: &[F], b: &[F], out: &mut [F], n: usize) {
    for i in 0..n {
        for j in 0..n {
            let mut sum = F::zero();
            for k in 0..n {
                sum = sum + a[i * n + k] * b[k * n + j];
            }
            out[i * n + j] = sum;
        }
    }
}

/// Computes the inverse of a square matrix into `out`.
///
/// `work` must hold at least `n * n` elements. Raises
/// [`LinAlgError::SingularMatrix`] on a singular input.
pub fn inv<F: RealFloat>(
    a: &[F],
    shape: &[usize],
    out: &mut [F],
    work: &mut [F],
) -> Result<(), LinAlgError> {
    let n = require_square(shape)?;
    check_input_len(a.len(), n * n)?;
    check_output_len(out.len(), n * n)?;
    check_output_len(work.len(), n * n)?;
    work[..n * n].copy_from_slice(&a[..n * n]);
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = if i == j { F::one() } else { F::zero() };
        }
    }
    if !lu_solve_in_place(&mut work[..n * n], &mut out[..n * n], n, n) {
        return Err(LinAlgError::SingularMatrix);
    }
    Ok(())
}

/// Determinant via partial-pivoting LU; `work` needs `n * n` elements.
pub fn det<F: RealFloat>(a: &[F], shape: &[usize], work: &mut [F]) -> Result<F, LinAlgError> {
    let n = require_square(shape)?;
    check_input_len(a.len(), n * n)?;
    check_output_len(work.len(), n * n)?;
    work[..n * n].copy_from_slice(&a[..n * n]);
    let (det, _, _) = det_factors(&mut work[..n * n], n);
    Ok(det)
}

/// Sign and natural log of the absolute determinant.
///
/// Singular matrices return `(0.0, -inf)`, matching NumPy; 0x0 returns
/// `(1.0, 0.0)`. `work` needs `n * n` elements.
pub fn slogdet<F: RealFloat>(
    a: &[F],
    shape: &[usize],
    work: &mut [F],
) -> Result<(F, F), LinAlgError> {
    let n = require_square(shape)?;
    check_input_len(a.len(), n * n)?;
    check_output_len(work.len(), n * n)?;
    work[..n * n].copy_from_slice(&a[..n * n]);
    let (_, sign, logabs) = det_factors(&mut work[..n * n], n);
    Ok((sign, logabs))
}

/// Scratch length required by [`matrix_power`] and
/// [`matrix_power_i64`] for an `n x n` matrix.
pub const fn matrix_power_scratch_len(n: usize) -> usize {
    let nn = n.saturating_mul(n);
    nn.saturating_mul(2)
}

/// Raises a floating-point square matrix to an integer power.
///
/// Negative powers invert first via LU; zero returns the identity. `work`
/// must hold at least [`matrix_power_scratch_len`] elements.
pub fn matrix_power<F: RealFloat>(
    a: &[F],
    shape: &[usize],
    n_power: i64,
    out: &mut [F],
    work: &mut [F],
) -> Result<(), LinAlgError> {
    let n = require_square(shape)?;
    check_input_len(a.len(), n * n)?;
    check_output_len(out.len(), n * n)?;
    check_output_len(work.len(), matrix_power_scratch_len(n))?;
    let nn = n * n;
    let (base, temp) = work[..2 * nn].split_at_mut(nn);

    let exp: u64 = if n_power < 0 {
        work_base_inverse(a, n, base, temp)?;
        n_power.unsigned_abs()
    } else {
        base.copy_from_slice(&a[..nn]);
        n_power as u64
    };

    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = if i == j { F::one() } else { F::zero() };
        }
    }

    let mut e = exp;
    while e > 0 {
        if e & 1 == 1 {
            matmul_square_float(&out[..nn], &base[..nn], &mut temp[..nn], n);
            out[..nn].copy_from_slice(&temp[..nn]);
        }
        e >>= 1;
        if e > 0 {
            matmul_square_float(&base[..nn], &base[..nn], &mut temp[..nn], n);
            base[..nn].copy_from_slice(&temp[..nn]);
        }
    }
    Ok(())
}

fn work_base_inverse<F: RealFloat>(
    a: &[F],
    n: usize,
    base: &mut [F],
    temp: &mut [F],
) -> Result<(), LinAlgError> {
    let nn = n * n;
    // Use `temp` as the LU workspace and `base` as the identity/solution.
    temp[..nn].copy_from_slice(&a[..nn]);
    for i in 0..n {
        for j in 0..n {
            base[i * n + j] = if i == j { F::one() } else { F::zero() };
        }
    }
    if !lu_solve_in_place(&mut temp[..nn], &mut base[..nn], n, n) {
        return Err(LinAlgError::SingularMatrix);
    }
    Ok(())
}

fn matmul_square_i64(a: &[i64], b: &[i64], out: &mut [i64], n: usize) {
    for i in 0..n {
        for j in 0..n {
            let mut sum = 0i64;
            for k in 0..n {
                sum = sum.wrapping_add(a[i * n + k].wrapping_mul(b[k * n + j]));
            }
            out[i * n + j] = sum;
        }
    }
}

/// Raises an `int64` square matrix to a non-negative integer power, preserving
/// the integer dtype like NumPy. Arithmetic wraps on overflow (`i64` two's
/// complement). Negative powers return [`LinAlgError::NegativeIntegerPower`]
/// because the integer inverse is not defined in this crate.
pub fn matrix_power_i64(
    a: &[i64],
    shape: &[usize],
    n_power: i64,
    out: &mut [i64],
    work: &mut [i64],
) -> Result<(), LinAlgError> {
    let n = require_square(shape)?;
    check_input_len(a.len(), n * n)?;
    check_output_len(out.len(), n * n)?;
    check_output_len(work.len(), matrix_power_scratch_len(n))?;
    if n_power < 0 {
        return Err(LinAlgError::NegativeIntegerPower);
    }
    let nn = n * n;
    let (base, temp) = work[..2 * nn].split_at_mut(nn);
    base[..nn].copy_from_slice(&a[..nn]);
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = if i == j { 1 } else { 0 };
        }
    }
    let mut e = n_power as u64;
    while e > 0 {
        if e & 1 == 1 {
            matmul_square_i64(&out[..nn], &base[..nn], &mut temp[..nn], n);
            out[..nn].copy_from_slice(&temp[..nn]);
        }
        e >>= 1;
        if e > 0 {
            matmul_square_i64(&base[..nn], &base[..nn], &mut temp[..nn], n);
            base[..nn].copy_from_slice(&temp[..nn]);
        }
    }
    Ok(())
}

/// Generic helper used by tests and callers that want the nine plain
/// `RingScalar` operations without a floating-point bound. Kept private to
/// avoid duplicating the public matrix helpers in this module.
#[allow(dead_code)]
fn _check_ring<T: RingScalar>() {}
