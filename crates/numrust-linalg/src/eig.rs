//! Symmetric and general eigenproblems.
//!
//! NumPy 2.5.5 reference: `numpy/linalg/_linalg.py::eigh` / `eig` and LAPACK
//! `syevd`/`geev`.
//!
//! * `eigh`: cyclic Jacobi rotations on the symmetric matrix formed from the
//!   selected UPLO triangle, eigenvalues sorted ascending.
//! * `eig`: real input is converted to complex `Complex<F>`; eigenvalues come
//!   from shifted complex QR iteration with Wilkinson shifts, and eigenvectors
//!   are nullspace bases of `A - lambda I` computed by Gauss-Jordan reduction
//!   (orthonormalized only as needed by repeated eigenvalues through distinct
//!   free variables). Eigenvalue ordering and eigenvector signs are
//!   implementation-defined; oracle validation checks invariants and the
//!   eigenvalue multiset.

use numrust_core::Complex;

use crate::error::LinAlgError;
use crate::scalar::{
    c_abs, c_add, c_conj, c_div, c_mul, c_norm_sq, c_one, c_scale, c_sqrt, c_sub, c_zero, RealFloat,
};
use crate::util::{check_input_len, check_output_len, require_square};

/// Symmetric-matrix triangle selector (`UPLO`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Uplo {
    /// Read the lower triangle (`UPLO='L'`, NumPy default).
    Lower,
    /// Read the upper triangle (`UPLO='U'`).
    Upper,
}

impl Uplo {
    /// Parses `"L"` or `"U"`, returning
    /// [`LinAlgError::InvalidUplo`] otherwise.
    pub fn parse(value: &str) -> Result<Self, LinAlgError> {
        match value {
            "L" => Ok(Uplo::Lower),
            "U" => Ok(Uplo::Upper),
            _ => Err(LinAlgError::InvalidUplo),
        }
    }
}

/// Cyclic Jacobi eigendecomposition of a real symmetric matrix.
///
/// `work` must hold at least `n * n` elements; it stores the working symmetric
/// matrix. `w` receives eigenvalues ascending and `v` receives orthonormal
/// eigenvectors as columns (`n x n` row-major). Only the triangle selected by
/// `uplo` is read from `a`.
pub fn eigh<F: RealFloat>(
    a: &[F],
    shape: &[usize],
    uplo: Uplo,
    w: &mut [F],
    v: &mut [F],
    work: &mut [F],
) -> Result<(), LinAlgError> {
    let n = require_square(shape)?;
    let nn = n * n;
    check_input_len(a.len(), nn)?;
    check_output_len(w.len(), n)?;
    check_output_len(v.len(), nn)?;
    check_output_len(work.len(), nn)?;
    if n == 0 {
        return Ok(());
    }
    for i in 0..n {
        for j in 0..n {
            let val = match uplo {
                Uplo::Upper => {
                    if i <= j {
                        a[i * n + j]
                    } else {
                        a[j * n + i]
                    }
                }
                Uplo::Lower => {
                    if i >= j {
                        a[i * n + j]
                    } else {
                        a[j * n + i]
                    }
                }
            };
            work[i * n + j] = val;
            v[i * n + j] = if i == j { F::one() } else { F::zero() };
        }
    }

    let eps = F::epsilon();
    let two = F::from_usize(2);
    let four = F::from_usize(4);
    let max_sweeps = 64usize;
    for _ in 0..max_sweeps {
        let mut off_max = F::zero();
        for p in 0..n {
            for q in (p + 1)..n {
                let val = work[p * n + q].abs_val();
                if val > off_max {
                    off_max = val;
                }
            }
        }
        if off_max == F::zero() {
            break;
        }
        let mut diag_scale = F::zero();
        for i in 0..n {
            let val = work[i * n + i].abs_val();
            if val > diag_scale {
                diag_scale = val;
            }
        }
        if diag_scale < F::one() {
            diag_scale = F::one();
        }
        if off_max <= eps * diag_scale / four {
            break;
        }
        let mut any_rotated = false;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = work[p * n + q];
                if apq == F::zero() {
                    continue;
                }
                any_rotated = true;
                let app = work[p * n + p];
                let aqq = work[q * n + q];
                let tau = (aqq - app) / (two * apq);
                let t = if tau >= F::zero() {
                    F::one() / (tau + (F::one() + tau * tau).sqrt_val())
                } else {
                    -F::one() / (-tau + (F::one() + tau * tau).sqrt_val())
                };
                let cs = F::one() / (F::one() + t * t).sqrt_val();
                let sn = t * cs;

                work[p * n + p] = app - t * apq;
                work[q * n + q] = aqq + t * apq;
                work[p * n + q] = F::zero();
                work[q * n + p] = F::zero();
                for k in 0..n {
                    if k != p && k != q {
                        let akp = work[k * n + p];
                        let akq = work[k * n + q];
                        let new_kp = cs * akp - sn * akq;
                        let new_kq = sn * akp + cs * akq;
                        work[k * n + p] = new_kp;
                        work[p * n + k] = new_kp;
                        work[k * n + q] = new_kq;
                        work[q * n + k] = new_kq;
                    }
                }
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = cs * vkp - sn * vkq;
                    v[k * n + q] = sn * vkp + cs * vkq;
                }
            }
        }
        if !any_rotated {
            break;
        }
    }
    for i in 0..n {
        w[i] = work[i * n + i];
    }
    // Selection sort ascending, swapping eigenvector columns in lockstep.
    for i in 0..n {
        let mut best = i;
        for j in (i + 1)..n {
            if w[j] < w[best] {
                best = j;
            }
        }
        if best != i {
            w.swap(i, best);
            for row in 0..n {
                v.swap(row * n + i, row * n + best);
            }
        }
    }
    Ok(())
}

/// Scratch length required by [`eig`] for an `n x n` real matrix.
pub const fn eig_scratch_len(n: usize) -> usize {
    let nn = n.saturating_mul(n);
    nn.saturating_mul(2).saturating_add(n)
}

/// Pivot-index buffer length required by [`eig`] for an `n x n` matrix.
pub const fn eig_pivot_len(n: usize) -> usize {
    n
}

/// General real-matrix eigendecomposition returning complex eigenvalues and
/// right eigenvectors (matching NumPy 2.5.5, which returns complex arrays for
/// `eig` even when all imaginary parts are zero).
///
/// `w` receives `n` eigenvalues and `v` receives unit-norm eigenvectors as
/// columns (`n x n` row-major, complex). `work` must hold at least
/// [`eig_scratch_len`] complex elements and `piv` at least
/// [`eig_pivot_len`] elements. Eigenvalue order and eigenvector phases are
/// implementation-defined.
pub fn eig<F: RealFloat>(
    a: &[F],
    shape: &[usize],
    w: &mut [Complex<F>],
    v: &mut [Complex<F>],
    work: &mut [Complex<F>],
    piv: &mut [usize],
) -> Result<(), LinAlgError> {
    let n = require_square(shape)?;
    let nn = n * n;
    check_input_len(a.len(), nn)?;
    check_output_len(w.len(), n)?;
    check_output_len(v.len(), nn)?;
    check_output_len(work.len(), eig_scratch_len(n))?;
    check_output_len(piv.len(), eig_pivot_len(n))?;
    if n == 0 {
        return Ok(());
    }

    let eps = F::epsilon();
    let one = F::one();
    let two = F::from_usize(2);
    let four = F::from_usize(4);
    let mut scale = F::zero();
    for &val in a {
        let av = val.abs_val();
        if av > scale {
            scale = av;
        }
    }
    if scale < one {
        scale = one;
    }

    let (m_part, rest) = work.split_at_mut(nn);
    let (q_part, temp) = rest.split_at_mut(nn);
    let m = &mut m_part[..nn];
    let q = &mut q_part[..nn];
    let tmp = &mut temp[..n];

    for i in 0..n {
        for j in 0..n {
            m[i * n + j] = Complex::new(a[i * n + j], F::zero());
        }
    }

    // Shifted complex QR iteration for eigenvalues.
    let mut k = n;
    let max_iter = 250usize.saturating_mul(n).saturating_add(250);
    let mut total_iter = 0usize;
    let defl_tol = eps * F::from_usize(16) * scale;
    while k > 0 {
        if k == 1 {
            w[0] = m[0];
            break;
        }
        let mut row_off = F::zero();
        for j in 0..(k - 1) {
            row_off = row_off + c_abs(m[(k - 1) * n + j]);
        }
        if row_off <= defl_tol {
            w[k - 1] = m[(k - 1) * n + (k - 1)];
            k -= 1;
            continue;
        }
        if total_iter >= max_iter {
            // Convergence guard: fall back to the current diagonal rather than
            // looping forever on pathological inputs.
            for i in 0..k {
                w[i] = m[i * n + i];
            }
            break;
        }
        total_iter += 1;

        // Wilkinson shift from the trailing 2x2 block.
        let a00 = m[(k - 2) * n + (k - 2)];
        let a01 = m[(k - 2) * n + (k - 1)];
        let a10 = m[(k - 1) * n + (k - 2)];
        let a11 = m[(k - 1) * n + (k - 1)];
        let tr = c_add(a00, a11);
        let det = c_sub(c_mul(a00, a11), c_mul(a01, a10));
        let disc = c_sub(c_mul(tr, tr), c_scale(det, four));
        let sq = c_sqrt(disc);
        let half = one / two;
        let lam1 = c_scale(c_add(tr, sq), half);
        let lam2 = c_scale(c_sub(tr, sq), half);
        let mu = if c_abs(c_sub(lam1, a11)) <= c_abs(c_sub(lam2, a11)) {
            lam1
        } else {
            lam2
        };

        // Shift active block.
        for i in 0..k {
            m[i * n + i] = c_sub(m[i * n + i], mu);
        }
        // Initialize Q = I (k x k, stride k).
        for idx in 0..k * k {
            q[idx] = c_zero();
        }
        for i in 0..k {
            q[i * k + i] = c_one();
        }
        // Householder QR of the shifted active block, accumulating Q on the
        // right as Q <- Q H_j.
        for j in 0..k {
            let mut norm2 = F::zero();
            for i in j..k {
                norm2 = norm2 + c_norm_sq(m[i * n + j]);
            }
            let norm = norm2.sqrt_val();
            if norm == F::zero() {
                continue;
            }
            let x0 = m[j * n + j];
            let abs_x0 = c_abs(x0);
            let phase = if abs_x0 == F::zero() {
                c_one()
            } else {
                c_scale(x0, one / abs_x0)
            };
            let alpha = c_scale(phase, -norm);
            let v0 = c_sub(x0, alpha);
            let inv_v0 = c_div(c_one(), v0);
            let mut unorm2 = one;
            for i in (j + 1)..k {
                let ui = c_mul(m[i * n + j], inv_v0);
                m[i * n + j] = ui;
                unorm2 = unorm2 + c_norm_sq(ui);
            }
            let beta = two / unorm2;
            // Apply H from the left to trailing columns.
            for col in (j + 1)..k {
                let mut dot = m[j * n + col];
                for i in (j + 1)..k {
                    dot = c_add(dot, c_mul(c_conj(m[i * n + j]), m[i * n + col]));
                }
                let factor = c_scale(dot, beta);
                m[j * n + col] = c_sub(m[j * n + col], factor);
                for i in (j + 1)..k {
                    m[i * n + col] = c_sub(m[i * n + col], c_mul(factor, m[i * n + j]));
                }
            }
            // Q <- Q * H (right multiplication); rows of Q are length k.
            for row in 0..k {
                let mut dot = q[row * k + j];
                for t in (j + 1)..k {
                    dot = c_add(dot, c_mul(q[row * k + t], m[t * n + j]));
                }
                let base = c_scale(dot, beta);
                q[row * k + j] = c_sub(q[row * k + j], base);
                for col in (j + 1)..k {
                    q[row * k + col] = c_sub(q[row * k + col], c_mul(base, c_conj(m[col * n + j])));
                }
            }
            m[j * n + j] = alpha;
        }

        // New active block = R * Q + mu * I.
        for i in 0..k {
            for j in 0..k {
                tmp[j] = c_zero();
            }
            for c in i..k {
                let r_ic = m[i * n + c];
                if c_abs(r_ic) == F::zero() {
                    continue;
                }
                for j in 0..k {
                    tmp[j] = c_add(tmp[j], c_mul(r_ic, q[c * k + j]));
                }
            }
            for j in 0..k {
                m[i * n + j] = tmp[j];
            }
            m[i * n + i] = c_add(m[i * n + i], mu);
        }
    }

    // Eigenvectors via nullspace bases of (A - lambda I).
    let pivot_tol = eps * F::from_usize(64 * n) * scale;
    let dup_tol = eps * F::from_usize(64) * scale;
    for col_j in 0..n {
        let lambda = w[col_j];
        for r in 0..n {
            for c in 0..n {
                let entry = Complex::new(a[r * n + c], F::zero());
                m[r * n + c] = if r == c { c_sub(entry, lambda) } else { entry };
            }
        }
        let mut rank = 0usize;
        for col in 0..n {
            if rank == n {
                break;
            }
            let mut p = rank;
            let mut max = c_abs(m[rank * n + col]);
            for r in (rank + 1)..n {
                let val = c_abs(m[r * n + col]);
                if val > max {
                    max = val;
                    p = r;
                }
            }
            if max.is_nan_val() || max <= pivot_tol {
                continue;
            }
            if p != rank {
                for c in 0..n {
                    m.swap(rank * n + c, p * n + c);
                }
            }
            let pivot = m[rank * n + col];
            for c in 0..n {
                m[rank * n + c] = c_div(m[rank * n + c], pivot);
            }
            for r in 0..n {
                if r != rank {
                    let factor = m[r * n + col];
                    if c_abs(factor) > F::zero() {
                        for c in 0..n {
                            m[r * n + c] = c_sub(m[r * n + c], c_mul(factor, m[rank * n + c]));
                        }
                    }
                }
            }
            piv[rank] = col;
            rank += 1;
        }

        // Count free columns and group repeated eigenvalues by occurrence.
        let mut free_count = 0usize;
        for col in 0..n {
            let mut is_pivot = false;
            for r in 0..rank {
                if piv[r] == col {
                    is_pivot = true;
                    break;
                }
            }
            if !is_pivot {
                free_count += 1;
            }
        }
        let mut occurrence = 0usize;
        for m_idx in 0..col_j {
            if c_abs(c_sub(w[m_idx], lambda)) <= dup_tol {
                occurrence += 1;
            }
        }
        let free_col = if free_count == 0 {
            col_j % n
        } else {
            let wanted = occurrence % free_count;
            let mut seen = 0usize;
            let mut chosen = col_j % n;
            for col in 0..n {
                let mut is_pivot = false;
                for r in 0..rank {
                    if piv[r] == col {
                        is_pivot = true;
                        break;
                    }
                }
                if !is_pivot {
                    if seen == wanted {
                        chosen = col;
                        break;
                    }
                    seen += 1;
                }
            }
            chosen
        };
        for r in 0..n {
            v[r * n + col_j] = c_zero();
        }
        v[free_col * n + col_j] = c_one();
        for r in 0..rank {
            let pc = piv[r];
            v[pc * n + col_j] = c_scale(m[r * n + free_col], -one);
        }
        let mut norm2 = F::zero();
        for r in 0..n {
            norm2 = norm2 + c_norm_sq(v[r * n + col_j]);
        }
        let norm = norm2.sqrt_val();
        if norm > F::zero() {
            let inv = one / norm;
            for r in 0..n {
                v[r * n + col_j] = c_scale(v[r * n + col_j], inv);
            }
        }
    }
    Ok(())
}
