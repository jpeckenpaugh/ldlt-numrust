//! NumPy 2.5.5-compatible multivariate distributions on [`crate::Generator`].
//!
//! Reference: NumPy 2.5.5 `numpy/random/_generator.pyx` (`multinomial`,
//! `dirichlet`, `multivariate_normal`) and `distributions.c`
//! (`random_multinomial`, `random_binomial`).
//!
//! # No-allocation shape mapping
//!
//! * `multinomial(n, pvals, out)` treats `out` as rows of length
//!   `pvals.len()`, matching `size = (out.len() / pvals.len(),)`.
//! * `dirichlet(alpha, out)` treats `out` as rows of length `alpha.len()`,
//!   matching `size = (out.len() / alpha.len(),)`.
//! * `multivariate_normal(mean, cov, ..., out, scratch)` treats `out` as rows
//!   of length `mean.len()`, matching `size = (out.len() / mean.len(),)`;
//!   caller-provided [`MultivariateNormalScratch`] buffers stand in for
//!   NumPy's temporary factor and sample-row arrays.
//!
//! # `multivariate_normal` factorization methods
//!
//! * `Cholesky`: lower-triangular `L`, `L L^T = cov`; errors with
//!   `Matrix is not positive definite` if a pivot is not positive.
//! * `Eigh`: pure-Rust cyclic Jacobi symmetric eigendecomposition (`UPLO='L'`),
//!   eigenvalues ascending, factor `u * sqrt(abs(s))`.
//! * `Svd`: for symmetric covariance matrices, uses the same symmetric
//!   eigendecomposition with singular values ordered descending. Full general
//!   non-symmetric SVD parity with LAPACK is out of scope; the symmetric PSD
//!   covariance subset used by `Generator.multivariate_normal` is covered.
//!
//! LAPACK eigenvector sign/order choices for repeated or zero eigenvalues are
//! build-dependent; this crate uses deterministic Jacobi signs. Outputs that
//! depend on those signs can differ from the canonical arm64 vectors while
//! remaining a valid factor of the same covariance. Random draws and final
//! generator state are exact for every factor method because factorization
//! never consumes random bits.

use crate::bit_generator::BitGenerator;
use crate::continuous::standard_normal_f64;
use crate::discrete::{binomial_sample, standard_gamma_f64};
use crate::extended::{beta_f64, ExtendedError};
use crate::fma::fma_f64;
use crate::generator::Generator;
use crate::linalg::{cholesky_lower, symmetric_eigen};
use crate::math::{abs_f64, sqrt_f64};

/// Factorization method for [`Generator::multivariate_normal`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MvnMethod {
    /// Eigen decomposition using the lower triangle (`method='eigh'`).
    Eigh,
    /// Singular value decomposition (`method='svd'`, NumPy default).
    Svd,
    /// Lower-triangular Cholesky factor (`method='cholesky'`).
    Cholesky,
}

impl MvnMethod {
    /// Parse a NumPy `method=` string, returning
    /// [`ExtendedError::MvnInvalidMethod`] on an unknown name.
    pub fn from_name(name: &str) -> Result<Self, ExtendedError> {
        match name {
            "eigh" => Ok(MvnMethod::Eigh),
            "svd" => Ok(MvnMethod::Svd),
            "cholesky" => Ok(MvnMethod::Cholesky),
            _ => Err(ExtendedError::MvnInvalidMethod),
        }
    }
}

/// Positive-semidefinite validation mode for [`Generator::multivariate_normal`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CheckValid {
    /// Report invalid covariance like NumPy's warning path; since `no_std`
    /// has no warning facility this continues sampling.
    #[default]
    Warn,
    /// Return [`ExtendedError::MvnCovNotPsd`] on invalid covariance.
    Raise,
    /// Skip the positive-semidefinite check.
    Ignore,
}

/// Options for [`Generator::multivariate_normal`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MvnOptions {
    /// Covariance factorization method (NumPy default `method='svd'`).
    pub method: MvnMethod,
    /// Positive-semidefinite validation mode (NumPy default `check_valid='warn'`).
    pub check_valid: CheckValid,
    /// Relative/absolute tolerance for the PSD check (NumPy default `1e-8`).
    pub tol: f64,
}

impl MvnOptions {
    /// Options with the given factor method and NumPy's defaults
    /// (`check_valid='warn'`, `tol=1e-8`).
    pub const fn new(method: MvnMethod) -> Self {
        Self {
            method,
            check_valid: CheckValid::Warn,
            tol: 1e-8,
        }
    }

    /// Set the `check_valid` mode.
    pub const fn with_check_valid(mut self, check_valid: CheckValid) -> Self {
        self.check_valid = check_valid;
        self
    }

    /// Set the PSD tolerance.
    pub const fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }
}

impl Default for MvnOptions {
    fn default() -> Self {
        Self::new(MvnMethod::Svd)
    }
}

/// Caller-provided scratch buffers for [`Generator::multivariate_normal`].
///
/// * `factor`: at least `N * N` floats (the factor matrix).
/// * `work`: at least `N * N` floats for `Eigh`/`Svd` (may be empty for
///   `Cholesky`).
/// * `row`: at least `N` floats (sample-row copy / eigenvalue scratch).
#[derive(Debug)]
pub struct MultivariateNormalScratch<'a> {
    /// Factor matrix scratch (`N * N`).
    pub factor: &'a mut [f64],
    /// Eigendecomposition work matrix scratch (`N * N`, needed for eigh/svd).
    pub work: &'a mut [f64],
    /// Row / eigenvalue scratch (`N`).
    pub row: &'a mut [f64],
}

impl<'a> MultivariateNormalScratch<'a> {
    /// Construct a scratch bundle from the three buffers.
    pub fn new(factor: &'a mut [f64], work: &'a mut [f64], row: &'a mut [f64]) -> Self {
        Self { factor, work, row }
    }
}

/// NumPy's `kahan_sum` used for multinomial probability validation.
fn kahan_sum(values: &[f64]) -> f64 {
    let mut sum = 0.0f64;
    let mut c = 0.0f64;
    for &value in values {
        let y = value - c;
        let t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    sum
}

/// Validate a 0-D / N-D shape descriptor for `Generator.multinomial`'s
/// `pvals`: NumPy requires at least one dimension with a nonzero last axis.
pub fn validate_multinomial_ndim(ndim: usize, last_dim: usize) -> Result<(), ExtendedError> {
    if ndim == 0 || last_dim == 0 {
        Err(ExtendedError::MultinomialPvalsEmpty)
    } else {
        Ok(())
    }
}

/// Validate a 0-D / N-D shape descriptor for `Generator.dirichlet`'s `alpha`:
/// scalar (0-D) raises `TypeError` on `len()`, 2-D+ fails 1-D conversion with
/// `object too deep for desired array`.
pub fn validate_dirichlet_ndim(ndim: usize) -> Result<(), ExtendedError> {
    if ndim == 0 {
        Err(ExtendedError::DirichletAlphaUnsized)
    } else if ndim > 1 {
        Err(ExtendedError::DirichletAlphaNot1D)
    } else {
        Ok(())
    }
}

/// Validate `pvals` following NumPy's `multinomial` order: non-empty last
/// dimension, entries in `[0, 1]` and not NaN, then `sum(pvals[:-1]) <= 1`.
pub fn validate_multinomial_pvals(pvals: &[f64]) -> Result<(), ExtendedError> {
    if pvals.is_empty() {
        return Err(ExtendedError::MultinomialPvalsEmpty);
    }
    for &p in pvals {
        if p.is_nan() || p < 0.0 || p > 1.0 {
            return Err(ExtendedError::MultinomialPvalsOutOfRange);
        }
    }
    if kahan_sum(&pvals[..pvals.len() - 1]) > 1.0 + 1e-12 {
        return Err(ExtendedError::MultinomialPvalsSumGtOne);
    }
    Ok(())
}

/// Validate mean/cov shape metadata for `multivariate_normal`, mirroring
/// NumPy's order: mean 1-D, cov 2-D square, then matching length.
pub fn validate_multivariate_normal_shapes(
    mean_ndim: usize,
    mean_len: usize,
    cov_ndim: usize,
    cov_rows: usize,
    cov_cols: usize,
) -> Result<(), ExtendedError> {
    if mean_ndim != 1 {
        return Err(ExtendedError::MvnMeanNot1D);
    }
    if cov_ndim != 2 || cov_rows != cov_cols {
        return Err(ExtendedError::MvnCovNot2DSquare);
    }
    if mean_len != cov_rows {
        return Err(ExtendedError::MvnMeanCovLengthMismatch);
    }
    Ok(())
}

/// Suffix sum `sum(alpha[start..])` accumulated right-to-left exactly like
/// NumPy's `alpha_csum_data` loop.
fn suffix_sum(alpha: &[f64], start: usize) -> f64 {
    let mut csum = 0.0;
    let mut j = alpha.len();
    while j > start {
        j -= 1;
        csum += alpha[j];
    }
    csum
}

/// NumPy's `random_multinomial` for one row (output row must already be zeroed).
fn multinomial_row<B: BitGenerator>(bitgen: &mut B, n: i64, pvals: &[f64], row: &mut [i64]) {
    let d = pvals.len();
    let mut remaining_p = 1.0;
    let mut dn = n;
    for j in 0..d.saturating_sub(1) {
        let count = binomial_sample(bitgen, dn, pvals[j] / remaining_p);
        row[j] = count;
        dn -= count;
        if dn <= 0 {
            break;
        }
        remaining_p -= pvals[j];
    }
    if dn > 0 {
        row[d - 1] = dn;
    }
}

/// Square root of a nonnegative `usize` if exact.
fn exact_sqrt_usize(value: usize) -> Option<usize> {
    let r = sqrt_f64(value as f64) as usize;
    if r * r == value {
        Some(r)
    } else if (r + 1) * (r + 1) == value {
        Some(r + 1)
    } else {
        None
    }
}

impl<B: BitGenerator> Generator<B> {
    /// Fill `out` like `Generator.multinomial(n, pvals, size=rows)` where
    /// `rows = out.len() / pvals.len()`, writing C-order rows of length `k`.
    ///
    /// Uses NumPy's sequential `random_binomial(pvals[j]/remaining_p, dn)`
    /// construction with the final category receiving the remainder and early
    /// stop when `dn <= 0`; output is pre-zeroed like NumPy's `np.zeros`.
    pub fn multinomial(
        &mut self,
        n: i64,
        pvals: &[f64],
        out: &mut [i64],
    ) -> Result<(), ExtendedError> {
        validate_multinomial_pvals(pvals)?;
        if n < 0 {
            return Err(ExtendedError::MultinomialNegativeN);
        }
        let d = pvals.len();
        if !out.len().is_multiple_of(d) {
            return Err(ExtendedError::ShapeMismatch {
                expected: (out.len() / d) * d,
                actual: out.len(),
            });
        }
        let bitgen = self.bit_generator_mut();
        for row in out.chunks_exact_mut(d) {
            row.fill(0);
            multinomial_row(bitgen, n, pvals, row);
        }
        Ok(())
    }

    /// Fill `out` like `Generator.dirichlet(alpha, size=rows)` where
    /// `rows = out.len() / alpha.len()`, writing C-order rows of length `k`.
    ///
    /// Selects NumPy's stick-breaking beta path when `alpha.max() < 0.1`
    /// (including the all-zero no-draw zero result) and the gamma
    /// normalization path otherwise.
    pub fn dirichlet(&mut self, alpha: &[f64], out: &mut [f64]) -> Result<(), ExtendedError> {
        if alpha.iter().any(|&a| a < 0.0) {
            return Err(ExtendedError::DirichletAlphaNegative);
        }
        let k = alpha.len();
        if k == 0 {
            if out.is_empty() {
                return Ok(());
            }
            return Err(ExtendedError::ShapeMismatch {
                expected: 0,
                actual: out.len(),
            });
        }
        if !out.len().is_multiple_of(k) {
            return Err(ExtendedError::ShapeMismatch {
                expected: (out.len() / k) * k,
                actual: out.len(),
            });
        }

        let mut max_alpha = alpha[0];
        let mut has_nan = alpha[0].is_nan();
        for &a in &alpha[1..] {
            if a.is_nan() {
                has_nan = true;
            } else if !max_alpha.is_nan() && a > max_alpha {
                max_alpha = a;
            }
        }
        let small_alpha = !has_nan && max_alpha < 0.1;

        let bitgen = self.bit_generator_mut();
        if small_alpha {
            // NumPy starts from np.zeros; zeroing preserves that on early breaks.
            out.fill(0.0);
            let total_suffix = suffix_sum(alpha, 0);
            if total_suffix > 0.0 {
                for row in out.chunks_exact_mut(k) {
                    let mut acc = 1.0;
                    for j in 0..k - 1 {
                        let suffix = suffix_sum(alpha, j + 1);
                        let v = beta_f64(bitgen, alpha[j], suffix);
                        row[j] = acc * v;
                        acc *= 1.0 - v;
                        if suffix == 0.0 {
                            break;
                        }
                    }
                    row[k - 1] = acc;
                }
            }
        } else {
            for row in out.chunks_exact_mut(k) {
                let mut acc = 0.0;
                for j in 0..k {
                    let value = standard_gamma_f64(bitgen, alpha[j]);
                    row[j] = value;
                    acc += value;
                }
                let inv_acc = 1.0 / acc;
                for slot in row.iter_mut() {
                    *slot *= inv_acc;
                }
            }
        }
        Ok(())
    }

    /// Fill `out` like `Generator.multivariate_normal(mean, cov, size=rows,
    /// check_valid=..., tol=..., method=...)` where `rows = out.len() /
    /// mean.len()`.
    ///
    /// Standard normals are drawn into `out` first, matching NumPy's ordering
    /// (so factorization errors occur after the draws). The covariance factor
    /// is then computed using [`MultivariateNormalScratch`] and the rows are
    /// transformed as `mean + x @ factor.T`.
    ///
    /// [`MvnMethod::Svd`] and [`MvnMethod::Eigh`] use deterministic symmetric
    /// Jacobi eigenvectors; eigenvector signs can differ from LAPACK builds.
    pub fn multivariate_normal(
        &mut self,
        mean: &[f64],
        cov: &[f64],
        options: MvnOptions,
        out: &mut [f64],
        scratch: MultivariateNormalScratch<'_>,
    ) -> Result<(), ExtendedError> {
        let MvnOptions {
            method,
            check_valid,
            tol,
        } = options;
        let n = mean.len();
        // Flat cov slice: infer square shape from its length.
        let cov_dim = match exact_sqrt_usize(cov.len()) {
            Some(k) => k,
            None => return Err(ExtendedError::MvnCovNot2DSquare),
        };
        if cov_dim != n {
            return Err(ExtendedError::MvnMeanCovLengthMismatch);
        }
        if n == 0 {
            if out.is_empty() {
                return Ok(());
            }
            return Err(ExtendedError::ShapeMismatch {
                expected: 0,
                actual: out.len(),
            });
        }
        if !out.len().is_multiple_of(n) {
            return Err(ExtendedError::ShapeMismatch {
                expected: (out.len() / n) * n,
                actual: out.len(),
            });
        }
        if scratch.factor.len() < n * n {
            return Err(ExtendedError::ScratchTooSmall {
                needed: n * n,
                provided: scratch.factor.len(),
            });
        }
        if scratch.row.len() < n {
            return Err(ExtendedError::ScratchTooSmall {
                needed: n,
                provided: scratch.row.len(),
            });
        }
        if matches!(method, MvnMethod::Eigh | MvnMethod::Svd) && scratch.work.len() < n * n {
            return Err(ExtendedError::ScratchTooSmall {
                needed: n * n,
                provided: scratch.work.len(),
            });
        }

        let bitgen = self.bit_generator_mut();
        // NumPy draws x = standard_normal(final_shape) before factoring cov.
        for slot in out.iter_mut() {
            *slot = standard_normal_f64(bitgen);
        }

        let MultivariateNormalScratch { factor, work, row } = scratch;
        match method {
            MvnMethod::Cholesky => {
                cholesky_lower(cov, n, factor)?;
            }
            MvnMethod::Eigh => {
                symmetric_eigen(cov, n, factor, work, row);
                if check_valid == CheckValid::Raise {
                    for &s in &row[..n] {
                        if s < -tol {
                            return Err(ExtendedError::MvnCovNotPsd);
                        }
                    }
                }
                for i in 0..n {
                    let scale = sqrt_f64(abs_f64(row[i]));
                    for j in 0..n {
                        factor[j * n + i] *= scale;
                    }
                }
            }
            MvnMethod::Svd => {
                if cov.iter().any(|c| !c.is_finite()) {
                    return Err(ExtendedError::MvnSvdDidNotConverge);
                }
                symmetric_eigen(cov, n, factor, work, row);
                if check_valid == CheckValid::Raise {
                    let mut psd = true;
                    for i in 0..n {
                        for j in 0..n {
                            let mut recon = 0.0;
                            for k in 0..n {
                                recon += factor[i * n + k] * row[k] * factor[j * n + k];
                            }
                            let target = cov[i * n + j];
                            if abs_f64(recon - target) > tol + tol * abs_f64(target) {
                                psd = false;
                                break;
                            }
                        }
                        if !psd {
                            break;
                        }
                    }
                    if !psd {
                        return Err(ExtendedError::MvnCovNotPsd);
                    }
                }
                // Stable descending sort of eigenpairs (equal singular values
                // keep their ascending eigenvector order, matching LAPACK's
                // identity choice for repeated singular values).
                for i in 0..n {
                    let mut best = i;
                    for j in (i + 1)..n {
                        if row[j] > row[best] {
                            best = j;
                        }
                    }
                    if best != i {
                        row.swap(i, best);
                        for r in 0..n {
                            factor.swap(r * n + i, r * n + best);
                        }
                    }
                }
                for i in 0..n {
                    let scale = sqrt_f64(abs_f64(row[i]));
                    for j in 0..n {
                        factor[j * n + i] *= scale;
                    }
                }
            }
        }

        // Transform every row: mean + x @ factor.T.
        for sample in out.chunks_exact_mut(n) {
            row[..n].copy_from_slice(sample);
            for j in 0..n {
                let mut sum = 0.0f64;
                for i in 0..n {
                    sum = fma_f64(row[i], factor[j * n + i], sum);
                }
                sample[j] = mean[j] + sum;
            }
        }
        Ok(())
    }
}
