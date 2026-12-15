//! Householder QR factorization (`geqrf`/`orgqr` semantics).
//!
//! NumPy 2.5.5 reference: `numpy/linalg/_linalg.py::qr` and the LAPACK
//! `geqrf`/`orgqr` wrappers in `numpy/linalg/_umath_linalg.c.src`. Reduced
//! mode returns `Q` of shape `(m, k)` and `R` of shape `(k, n)` with
//! `k = min(m, n)`; complete mode returns `Q` `(m, m)` and `R` `(m, n)`.
//! Column signs are not canonicalized, matching the oracle's invariant-based
//! validation of QR.

use crate::error::{InlineStr, LinAlgError};
use crate::scalar::RealFloat;
use crate::util::{check_input_len, check_output_len, require_2d};

/// QR output mode.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum QrMode {
    /// `Q` is `(m, k)`, `R` is `(k, n)`.
    Reduced,
    /// `Q` is `(m, m)`, `R` is `(m, n)`.
    Complete,
}

impl QrMode {
    /// Parses NumPy mode strings. Only `reduced` and `complete` are
    /// implemented; other strings return
    /// [`LinAlgError::UnrecognizedMode`] with NumPy's message format.
    pub fn parse(mode: &str) -> Result<Self, LinAlgError> {
        match mode {
            "reduced" => Ok(QrMode::Reduced),
            "complete" => Ok(QrMode::Complete),
            other => Err(LinAlgError::UnrecognizedMode(InlineStr::new(other))),
        }
    }
}

/// Scratch length required by [`qr`] for an `m x n` input.
///
/// The factor workspace holds the `m x n` working copy plus an `m x m`
/// accumulator for the full orthonormal `Q` (reduced mode takes its first
/// `min(m, n)` columns).
pub const fn qr_scratch_len(m: usize, n: usize) -> usize {
    m.saturating_mul(n).saturating_add(m.saturating_mul(m))
}

/// Computes the QR factorization of an `m x n` matrix in row-major layout.
///
/// `work` must hold at least [`qr_scratch_len`] elements. `q` and `r` must be
/// large enough for the selected [`QrMode`].
pub fn qr<F: RealFloat>(
    a: &[F],
    shape: &[usize],
    mode: QrMode,
    q: &mut [F],
    r: &mut [F],
    work: &mut [F],
) -> Result<(), LinAlgError> {
    let (m, n) = require_2d(shape)?;
    let mn = m * n;
    let mm = m * m;
    check_input_len(a.len(), mn)?;
    check_output_len(work.len(), qr_scratch_len(m, n))?;
    let k = m.min(n);
    let (q_rows, q_cols, r_rows) = match mode {
        QrMode::Reduced => (m, k, k),
        QrMode::Complete => (m, m, m),
    };
    let q_len = q_rows * q_cols;
    let r_len = r_rows * n;
    check_output_len(q.len(), q_len)?;
    check_output_len(r.len(), r_len)?;

    let (factor, acc) = work.split_at_mut(mn);
    let f = &mut factor[..mn];
    let qfull = &mut acc[..mm];
    f.copy_from_slice(&a[..mn]);
    for i in 0..m {
        for c in 0..m {
            qfull[i * m + c] = if i == c { F::one() } else { F::zero() };
        }
    }

    let two = F::from_usize(2);
    for j in 0..k {
        let mut sum_sq = F::zero();
        for i in j..m {
            let x = f[i * n + j];
            sum_sq = sum_sq + x * x;
        }
        let norm = sum_sq.sqrt_val();
        if norm == F::zero() {
            continue;
        }
        let x0 = f[j * n + j];
        let alpha = if x0 < F::zero() { norm } else { -norm };
        // Store Householder vector v in column j of f temporarily.
        f[j * n + j] = x0 - alpha;
        let mut vnorm2 = F::zero();
        for i in j..m {
            let v = f[i * n + j];
            vnorm2 = vnorm2 + v * v;
        }
        if vnorm2 == F::zero() {
            f[j * n + j] = alpha;
            for i in (j + 1)..m {
                f[i * n + j] = F::zero();
            }
            continue;
        }
        let scale = two / vnorm2;
        // Apply H = I - scale * v v^T from the left to trailing columns.
        for col in (j + 1)..n {
            let mut dot = F::zero();
            for i in j..m {
                dot = dot + f[i * n + j] * f[i * n + col];
            }
            let factor = scale * dot;
            for i in j..m {
                f[i * n + col] = f[i * n + col] - factor * f[i * n + j];
            }
        }
        // Accumulate Q <- Q H from the right on the full m x m matrix.
        for row in 0..m {
            let mut dot = F::zero();
            for p in j..m {
                dot = dot + qfull[row * m + p] * f[p * n + j];
            }
            let base = scale * dot;
            for col in j..m {
                qfull[row * m + col] = qfull[row * m + col] - base * f[col * n + j];
            }
        }
        // Finalize column j of the working factor.
        f[j * n + j] = alpha;
        for i in (j + 1)..m {
            f[i * n + j] = F::zero();
        }
    }

    // Copy R (upper triangle; entries below the diagonal are zero already).
    for i in 0..r_rows {
        for j in 0..n {
            r[i * n + j] = f[i * n + j];
        }
    }
    // Copy the requested columns of Q.
    for i in 0..q_rows {
        for c in 0..q_cols {
            q[i * q_cols + c] = qfull[i * m + c];
        }
    }
    Ok(())
}
