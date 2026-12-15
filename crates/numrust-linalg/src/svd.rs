//! General SVD via one-sided Jacobi column orthogonalization.
//!
//! NumPy 2.5.5 reference: `numpy/linalg/_linalg.py::svd` and LAPACK
//! `gesdd`/`gesvd`. One-sided Jacobi is chosen over a symmetric-eigenvalue
//! shortcut because the oracle includes general non-symmetric and rectangular
//! matrices. The algorithm is high-relative-accuracy for small dense matrices,
//! and singular-vector signs/order follow our deterministic descending-sigma
//! convention rather than a byte-for-byte LAPACK match; the oracle validates
//! SVD by reconstruction, orthonormality, and singular-value comparison.

use crate::error::LinAlgError;
use crate::scalar::RealFloat;
use crate::util::{check_input_len, check_output_len, require_2d};

/// Scratch length required by [`svd`].
pub const fn svd_scratch_len(m: usize, n: usize, full_matrices: bool, compute_uv: bool) -> usize {
    let r = if m >= n { m } else { n };
    let c = if m >= n { n } else { m };
    let rc = r.saturating_mul(c);
    if !compute_uv {
        return rc;
    }
    let nu = if full_matrices { r } else { c };
    rc.saturating_add(c.saturating_mul(c))
        .saturating_add(r.saturating_mul(nu))
}

fn copy_tall<F: RealFloat>(a: &[F], m: usize, n: usize, b: &mut [F]) {
    if m >= n {
        b[..m * n].copy_from_slice(&a[..m * n]);
    } else {
        // B = A^T, shape n x m.
        for i in 0..n {
            for j in 0..m {
                b[i * m + j] = a[j * n + i];
            }
        }
    }
}

fn jacobi_columns<F: RealFloat>(b: &mut [F], r: usize, c: usize, v: &mut [F], update_v: bool) {
    let eps = F::epsilon();
    let one = F::one();
    let two = F::from_usize(2);
    let max_sweeps = 64usize;
    for _ in 0..max_sweeps {
        let mut any_rotated = false;
        for p in 0..c {
            for q in (p + 1)..c {
                let mut alpha = F::zero();
                let mut beta = F::zero();
                let mut gamma = F::zero();
                for i in 0..r {
                    let bp = b[i * c + p];
                    let bq = b[i * c + q];
                    alpha = alpha + bp * bp;
                    beta = beta + bq * bq;
                    gamma = gamma + bp * bq;
                }
                if gamma == F::zero() {
                    continue;
                }
                let denom = (alpha * beta).sqrt_val();
                if denom == F::zero() || gamma.abs_val() <= eps * denom {
                    continue;
                }
                let zeta = (beta - alpha) / (two * gamma);
                let sign = if zeta >= F::zero() { one } else { -one };
                let t = sign / (zeta.abs_val() + (one + zeta * zeta).sqrt_val());
                let cs = one / (one + t * t).sqrt_val();
                let sn = t * cs;
                for i in 0..r {
                    let bp = b[i * c + p];
                    let bq = b[i * c + q];
                    b[i * c + p] = cs * bp - sn * bq;
                    b[i * c + q] = sn * bp + cs * bq;
                }
                if update_v {
                    for i in 0..c {
                        let vp = v[i * c + p];
                        let vq = v[i * c + q];
                        v[i * c + p] = cs * vp - sn * vq;
                        v[i * c + q] = sn * vp + cs * vq;
                    }
                }
                any_rotated = true;
            }
        }
        if !any_rotated {
            break;
        }
    }
}

fn column_norm<F: RealFloat>(b: &[F], r: usize, c: usize, col: usize) -> F {
    let mut sum = F::zero();
    for i in 0..r {
        let x = b[i * c + col];
        sum = sum + x * x;
    }
    sum.sqrt_val()
}

fn swap_columns<F: RealFloat>(m: &mut [F], rows: usize, cols: usize, a: usize, b: usize) {
    for i in 0..rows {
        m.swap(i * cols + a, i * cols + b);
    }
}

/// Singular values descending with `compute_uv == false`, or full SVD.
///
/// Shapes follow NumPy: input `shape` is `[m, n]`. `s` receives `min(m, n)`
/// singular values in descending order. When `compute_uv` is true, `u` has
/// shape `(m, m)` (full) or `(m, k)` (reduced), and `vh` has shape `(n, n)`
/// (full) or `(k, n)` (reduced), with `k = min(m, n)`. `work` must hold at
/// least [`svd_scratch_len`] elements.
pub fn svd<F: RealFloat>(
    a: &[F],
    shape: &[usize],
    full_matrices: bool,
    compute_uv: bool,
    u: &mut [F],
    s: &mut [F],
    vh: &mut [F],
    work: &mut [F],
) -> Result<(), LinAlgError> {
    let (m, n) = require_2d(shape)?;
    check_input_len(a.len(), m * n)?;
    let k = m.min(n);
    check_output_len(s.len(), k)?;
    let r = if m >= n { m } else { n };
    let c = if m >= n { n } else { m };
    let nu = if full_matrices { r } else { c };
    let u_rows = m;
    let u_cols = if full_matrices { m } else { k };
    let vh_rows = if full_matrices { n } else { k };
    if compute_uv {
        check_output_len(u.len(), u_rows * u_cols)?;
        check_output_len(vh.len(), vh_rows * n)?;
    }
    let scratch = svd_scratch_len(m, n, full_matrices, compute_uv);
    check_output_len(work.len(), scratch)?;

    if !compute_uv {
        let b = &mut work[..r * c];
        copy_tall(a, m, n, b);
        jacobi_columns(b, r, c, &mut [], false);
        for j in 0..c {
            s[j] = column_norm(b, r, c, j);
        }
        for i in 0..c {
            let mut best = i;
            for j in (i + 1)..c {
                if s[j] > s[best] {
                    best = j;
                }
            }
            if best != i {
                s.swap(i, best);
            }
        }
        return Ok(());
    }

    let rc = r * c;
    let cc = c * c;
    let (b_part, rest) = work.split_at_mut(rc);
    let (v_part, uext) = rest.split_at_mut(cc);
    let b = &mut b_part[..rc];
    let v = &mut v_part[..cc];
    let u_ext = &mut uext[..r * nu];

    copy_tall(a, m, n, b);
    for i in 0..c {
        for j in 0..c {
            v[i * c + j] = if i == j { F::one() } else { F::zero() };
        }
    }
    jacobi_columns(b, r, c, v, true);

    for j in 0..c {
        s[j] = column_norm(b, r, c, j);
    }
    for i in 0..c {
        let mut best = i;
        for j in (i + 1)..c {
            if s[j] > s[best] {
                best = j;
            }
        }
        if best != i {
            s.swap(i, best);
            swap_columns(b, r, c, i, best);
            swap_columns(v, c, c, i, best);
        }
    }

    let eps = F::epsilon();
    let sigma_max = if c > 0 { s[0] } else { F::zero() };
    let tol = eps * sigma_max * F::from_usize(r.max(c));
    let mut rank_count = 0usize;
    for j in 0..c {
        if s[j] > tol {
            rank_count += 1;
        } else {
            s[j] = F::zero();
        }
    }

    // Build the tall left singular factor U_ext (r x nu).
    for j in 0..rank_count {
        let sig = s[j];
        for i in 0..r {
            u_ext[i * nu + j] = b[i * c + j] / sig;
        }
    }
    let threshold = F::one() / (F::from_usize(r).sqrt_val() * F::from_usize(2));
    for j in rank_count..nu {
        let mut accepted = false;
        for t in 0..r {
            for i in 0..r {
                u_ext[i * nu + j] = F::zero();
            }
            u_ext[t * nu + j] = F::one();
            // Two-pass modified Gram-Schmidt against the previous columns.
            for _ in 0..2 {
                for k in 0..j {
                    let mut dot = F::zero();
                    for i in 0..r {
                        dot = dot + u_ext[i * nu + k] * u_ext[i * nu + j];
                    }
                    for i in 0..r {
                        u_ext[i * nu + j] = u_ext[i * nu + j] - dot * u_ext[i * nu + k];
                    }
                }
            }
            let mut norm2 = F::zero();
            for i in 0..r {
                let z = u_ext[i * nu + j];
                norm2 = norm2 + z * z;
            }
            let norm = norm2.sqrt_val();
            if norm > threshold {
                for i in 0..r {
                    u_ext[i * nu + j] = u_ext[i * nu + j] / norm;
                }
                accepted = true;
                break;
            }
        }
        if !accepted {
            // Mathematically unreachable for j < r; leave a zero column rather
            // than NaN if numerical underflow defeats every basis candidate.
            for i in 0..r {
                u_ext[i * nu + j] = F::zero();
            }
        }
    }

    if m >= n {
        u[..m * u_cols].copy_from_slice(&u_ext[..m * u_cols]);
        for j in 0..n {
            for i in 0..n {
                vh[j * n + i] = v[i * n + j];
            }
        }
    } else {
        // A = V S U_ext^T: final U is V (m x m), final Vh is U_ext^T.
        u[..m * m].copy_from_slice(&v[..c * c]);
        for j in 0..nu {
            for i in 0..n {
                vh[j * n + i] = u_ext[i * nu + j];
            }
        }
    }
    Ok(())
}

/// Computes `(max, min, sum)` of the singular values without storing them.
///
/// Used by matrix norms `2`, `-2`, and `nuc`. `work` must hold `max(m,n) *
/// min(m,n)` elements. For zero singular-value count all three outputs are 0.
pub(crate) fn singular_stats<F: RealFloat>(
    a: &[F],
    m: usize,
    n: usize,
    work: &mut [F],
) -> Result<(F, F, F), LinAlgError> {
    let r = if m >= n { m } else { n };
    let c = if m >= n { n } else { m };
    check_output_len(work.len(), r * c)?;
    if c == 0 {
        return Ok((F::zero(), F::zero(), F::zero()));
    }
    let b = &mut work[..r * c];
    copy_tall(a, m, n, b);
    jacobi_columns(b, r, c, &mut [], false);
    let mut max_val = F::zero();
    let mut min_val = F::infinity();
    let mut sum = F::zero();
    for j in 0..c {
        let val = column_norm(b, r, c, j);
        if val > max_val {
            max_val = val;
        }
        if val < min_val {
            min_val = val;
        }
        sum = sum + val;
    }
    Ok((max_val, min_val, sum))
}
