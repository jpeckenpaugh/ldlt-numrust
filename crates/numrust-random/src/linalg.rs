//! Small pure-Rust linear algebra helpers for `multivariate_normal`.
//!
//! NumPy 2.5.5's `Generator.multivariate_normal` factors the covariance matrix
//! with LAPACK (`cholesky`/`eigh`/`svd`). This crate is `no_std`, zero
//! dependency, and allocation-free, so it provides deterministic pure-Rust
//! implementations operating on caller-provided scratch slices:
//!
//! * Cholesky (`potrf` lower) is implemented directly.
//! * `eigh` uses the cyclic Jacobi method on the symmetric matrix formed from
//!   the lower triangle (matching LAPACK's default `UPLO='L'`), returning
//!   eigenvalues ascending and orthonormal eigenvectors as columns.
//! * `svd` is implemented for symmetric covariance matrices via the same
//!   symmetric eigendecomposition, ordering singular values descending. This
//!   is the clean symmetric PSD subset NumPy uses in practice; general
//!   non-symmetric SVD is not implemented (a deviation documented in
//!   `multivariate.rs`).
//!
//! Eigenvector signs and ordering for repeated or zero eigenvalues are
//! implementation-defined, exactly as they are across LAPACK/BLAS builds.
//! The pure-Rust routines use explicit `sqrt`/divisions (no FMA contraction).

use crate::extended::ExtendedError;
use crate::math::sqrt_f64;

/// Lower-triangular Cholesky factor `L` with `L L^T = cov`.
///
/// `factor` must have length at least `n * n`; upper-triangle entries are
/// zeroed. Returns [`ExtendedError::MvnCholeskyNotPositiveDefinite`] if a
/// pivot is not strictly positive.
pub(crate) fn cholesky_lower(
    cov: &[f64],
    n: usize,
    factor: &mut [f64],
) -> Result<(), ExtendedError> {
    factor[..n * n].fill(0.0);
    for i in 0..n {
        for j in 0..=i {
            let mut sum = cov[i * n + j];
            for k in 0..j {
                sum -= factor[i * n + k] * factor[j * n + k];
            }
            if i == j {
                if sum.is_nan() || sum <= 0.0 {
                    return Err(ExtendedError::MvnCholeskyNotPositiveDefinite);
                }
                factor[i * n + i] = sqrt_f64(sum);
            } else {
                factor[i * n + j] = sum / factor[j * n + j];
            }
        }
    }
    Ok(())
}

/// Cyclic Jacobi eigendecomposition of the symmetric matrix given by the lower
/// triangle of `cov` (NumPy/LAPACK default `UPLO='L'`).
///
/// On return, `vectors` holds orthonormal eigenvectors as columns (`n * n`),
/// and `eigenvalues[..n]` holds the eigenvalues in ascending order. `work`
/// must have length at least `n * n`.
pub(crate) fn symmetric_eigen(
    cov: &[f64],
    n: usize,
    vectors: &mut [f64],
    work: &mut [f64],
    eigenvalues: &mut [f64],
) {
    // Copy the symmetric matrix using its lower triangle and initialize V = I.
    for i in 0..n {
        for j in 0..n {
            let value = if i >= j {
                cov[i * n + j]
            } else {
                cov[j * n + i]
            };
            work[i * n + j] = value;
            vectors[i * n + j] = if i == j { 1.0 } else { 0.0 };
        }
    }

    let max_sweeps = 64usize;
    for _ in 0..max_sweeps {
        let mut off_max = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = work[p * n + q].abs();
                if apq > off_max {
                    off_max = apq;
                }
            }
        }
        if off_max <= 1e-300 {
            break;
        }
        let diag_scale = (0..n)
            .map(|i| work[i * n + i].abs())
            .fold(0.0f64, f64::max)
            .max(1.0);
        if off_max <= 1e-16 * diag_scale {
            break;
        }

        let mut any_rotated = false;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = work[p * n + q];
                if apq == 0.0 {
                    continue;
                }
                let threshold = 1e-17 * (work[p * n + p].abs() + work[q * n + q].abs()).max(1e-300);
                if apq.abs() <= threshold {
                    continue;
                }
                any_rotated = true;
                let app = work[p * n + p];
                let aqq = work[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + sqrt_f64(1.0 + tau * tau))
                } else {
                    -1.0 / (-tau + sqrt_f64(1.0 + tau * tau))
                };
                let c = 1.0 / sqrt_f64(1.0 + t * t);
                let s = t * c;

                work[p * n + p] = app - t * apq;
                work[q * n + q] = aqq + t * apq;
                work[p * n + q] = 0.0;
                work[q * n + p] = 0.0;
                for k in 0..n {
                    if k != p && k != q {
                        let akp = work[k * n + p];
                        let akq = work[k * n + q];
                        let new_kp = c * akp - s * akq;
                        let new_kq = s * akp + c * akq;
                        work[k * n + p] = new_kp;
                        work[p * n + k] = new_kp;
                        work[k * n + q] = new_kq;
                        work[q * n + k] = new_kq;
                    }
                }
                for k in 0..n {
                    let vkp = vectors[k * n + p];
                    let vkq = vectors[k * n + q];
                    vectors[k * n + p] = c * vkp - s * vkq;
                    vectors[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
        if !any_rotated {
            break;
        }
    }
    for i in 0..n {
        eigenvalues[i] = work[i * n + i];
    }
    // Selection sort ascending, swapping eigenvector columns in lockstep.
    for i in 0..n {
        let mut best = i;
        for j in (i + 1)..n {
            if eigenvalues[j] < eigenvalues[best] {
                best = j;
            }
        }
        if best != i {
            eigenvalues.swap(i, best);
            for row in 0..n {
                vectors.swap(row * n + i, row * n + best);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;

    #[test]
    fn cholesky_lower_reconstructs_covariance() {
        let cov = [4.0, 1.0, 0.5, 1.0, 3.0, -0.25, 0.5, -0.25, 2.0];
        let mut l = [0.0; 9];
        cholesky_lower(&cov, 3, &mut l).unwrap();
        // Upper triangle must be zero.
        assert_eq!(l[1], 0.0);
        assert_eq!(l[2], 0.0);
        assert_eq!(l[5], 0.0);
        for i in 0..3 {
            for j in 0..3 {
                let mut sum = 0.0;
                for k in 0..3 {
                    sum += l[i * 3 + k] * l[j * 3 + k];
                }
                assert!((sum - cov[i * 3 + j]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn cholesky_rejects_non_positive_definite() {
        let mut l = [0.0; 4];
        assert_eq!(
            cholesky_lower(&[1.0, 2.0, 2.0, 1.0], 2, &mut l),
            Err(ExtendedError::MvnCholeskyNotPositiveDefinite)
        );
        assert_eq!(
            cholesky_lower(&[1.0, 0.0, 0.0, 0.0], 2, &mut l),
            Err(ExtendedError::MvnCholeskyNotPositiveDefinite)
        );
    }

    #[test]
    fn symmetric_eigen_diagonalizes_2x2_and_3x3() {
        let cov2 = [1.0, 0.5, 0.5, 2.0];
        let mut v = [0.0; 4];
        let mut w = [0.0; 4];
        let mut e = [0.0; 2];
        symmetric_eigen(&cov2, 2, &mut v, &mut w, &mut e);
        assert!(e[0] < e[1]);
        for i in 0..2 {
            for j in 0..2 {
                let mut recon = 0.0;
                for k in 0..2 {
                    recon += v[i * 2 + k] * e[k] * v[j * 2 + k];
                }
                assert!((recon - cov2[i * 2 + j]).abs() < 1e-12);
            }
        }
        // Orthonormal columns.
        for a in 0..2 {
            for b in 0..2 {
                let mut dot = 0.0;
                for row in 0..2 {
                    dot += v[row * 2 + a] * v[row * 2 + b];
                }
                let expected = if a == b { 1.0 } else { 0.0 };
                assert!((dot - expected).abs() < 1e-12);
            }
        }

        let cov3 = [2.0, 0.3, -0.2, 0.3, 1.0, 0.1, -0.2, 0.1, 0.5];
        let mut v3 = [0.0; 9];
        let mut w3 = [0.0; 9];
        let mut e3 = [0.0; 3];
        symmetric_eigen(&cov3, 3, &mut v3, &mut w3, &mut e3);
        assert!(e3[0] <= e3[1] && e3[1] <= e3[2]);
        for i in 0..3 {
            for j in 0..3 {
                let mut recon = 0.0;
                for k in 0..3 {
                    recon += v3[i * 3 + k] * e3[k] * v3[j * 3 + k];
                }
                assert!((recon - cov3[i * 3 + j]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn symmetric_eigen_handles_singular_and_zero_matrices() {
        let cov = [1.0, 0.0, 0.0, 0.0];
        let mut v = [0.0; 4];
        let mut w = [0.0; 4];
        let mut e = [0.0; 2];
        symmetric_eigen(&cov, 2, &mut v, &mut w, &mut e);
        assert!((e[0]).abs() < 1e-15);
        assert!((e[1] - 1.0).abs() < 1e-15);

        let zero = [0.0; 4];
        symmetric_eigen(&zero, 2, &mut v, &mut w, &mut e);
        assert!(e.iter().all(|x| x.abs() < 1e-15));
    }
}
