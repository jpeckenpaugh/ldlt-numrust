//! NumPy 2.5.5-compatible extended univariate distributions on
//! [`crate::Generator`].
//!
//! Reference: NumPy 2.5.5 `numpy/random/src/distributions/distributions.c`
//! (`random_standard_gamma`, `random_gamma`, `random_beta`,
//! `random_chisquare`, `random_f`, `random_standard_t`, `random_lognormal`,
//! `random_logistic`, `random_weibull`, `random_pareto`, `random_rayleigh`,
//! `random_laplace`, `random_triangular`) and the parameter validation in
//! `numpy/random/_generator.pyx` + `numpy/random/_common.pyx`.
//!
//! # Validation and tolerances
//!
//! * Parameter validation mirrors NumPy's scalar checks and error message
//!   text via [`ExtendedError`]'s `Display` implementation. `CONS_NON_NEGATIVE`
//!   rejects negative values and `-0.0` (via the sign bit) while accepting NaN;
//!   `CONS_POSITIVE` rejects `<= 0` (so NaN passes); triangular validates
//!   `left > mode`, `mode > right`, then `left == right`.
//! * No-draw paths (`standard_gamma(0)`, `gamma(shape=0)`,
//!   `weibull(a=0)`, empty output slices) preserve the generator stream
//!   exactly.
//! * FMA-contracted affine expressions (`loc + scale*x`, `mean + sigma*x`)
//!   use [`crate::fma::fma_f64`] to match the arm64 NumPy oracle build.
//! * Transcendental expressions (`pow`, `log`, `exp`, `log1p`, `expm1`) use
//!   the crate's deterministic pure-Rust [`crate::math`] helpers. They may
//!   differ by a few ULP from the platform libm used by NumPy; rejection
//!   decisions near a threshold are same-platform exact rather than
//!   cross-platform bit-exact (see `tools/numpy_oracle/vectors/EXTENDED.md`).

use core::fmt;

use crate::bit_generator::BitGenerator;
use crate::continuous::{next_double, standard_exponential_f64, standard_normal_f64};
use crate::discrete::standard_gamma_f64;
use crate::fma::fma_f64;
use crate::generator::Generator;
use crate::math::{exp_f64, expm1_f64, log1p_f64, log_f64, pow_f64, sqrt_f64};

/// NumPy's `BETA_TINY_THRESHOLD` from `distributions.c`.
const BETA_TINY_THRESHOLD: f64 = 3e-103;

/// Error returned by the extended [`Generator`] distributions.
///
/// `Display` reproduces the NumPy 2.5.5 exception message for each contract
/// where it has a direct Rust analogue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExtendedError {
    /// `standard_gamma` / `gamma`: `shape < 0` (including `-0.0`, `-inf`).
    ShapeNegative,
    /// `gamma`: `scale < 0` (including `-0.0`, `-inf`).
    ScaleNegative,
    /// `beta`: `a <= 0` (NaN is accepted by NumPy's scalar check).
    BetaANonPositive,
    /// `beta`: `b <= 0` (NaN is accepted by NumPy's scalar check).
    BetaBNonPositive,
    /// `chisquare` / `standard_t`: `df <= 0`.
    DfNonPositive,
    /// `f`: `dfnum <= 0`.
    DfnumNonPositive,
    /// `f`: `dfden <= 0`.
    DfdenNonPositive,
    /// `lognormal`: `sigma < 0` (including `-0.0`, `-inf`; NaN accepted).
    SigmaNegative,
    /// `weibull`: `a < 0` (including `-0.0`; NaN accepted).
    WeibullANegative,
    /// `pareto`: `a <= 0`.
    ParetoANonPositive,
    /// `triangular`: `left > mode`.
    TriangularLeftGtMode,
    /// `triangular`: `mode > right`.
    TriangularModeGtRight,
    /// `triangular`: `left == right`.
    TriangularLeftEqRight,
    /// `multinomial`: `n < 0`.
    MultinomialNegativeN,
    /// `multinomial`: `pvals < 0, pvals > 1 or pvals contains NaNs`.
    MultinomialPvalsOutOfRange,
    /// `multinomial`: missing/empty last dimension.
    MultinomialPvalsEmpty,
    /// `multinomial`: `sum(pvals[:-1]) > 1.0`.
    MultinomialPvalsSumGtOne,
    /// `dirichlet`: `alpha < 0`.
    DirichletAlphaNegative,
    /// `dirichlet`: 2-D or higher `alpha` passed where 1-D is required.
    DirichletAlphaNot1D,
    /// `dirichlet`: scalar `alpha` (NumPy raises `TypeError` on `len()`).
    DirichletAlphaUnsized,
    /// `multivariate_normal`: invalid factor method.
    MvnInvalidMethod,
    /// `multivariate_normal`: `mean must be 1 dimensional`.
    MvnMeanNot1D,
    /// `multivariate_normal`: `cov must be 2 dimensional and square`.
    MvnCovNot2DSquare,
    /// `multivariate_normal`: `mean and cov must have same length`.
    MvnMeanCovLengthMismatch,
    /// `multivariate_normal`: `covariance is not symmetric positive-semidefinite.`
    MvnCovNotPsd,
    /// `multivariate_normal`: `check_valid` not one of warn/raise/ignore.
    MvnInvalidCheckValid,
    /// `multivariate_normal` (`svd`): `SVD did not converge`.
    MvnSvdDidNotConverge,
    /// `multivariate_normal` (`cholesky`): `Matrix is not positive definite`.
    MvnCholeskyNotPositiveDefinite,
    /// A size dimension is negative (`negative dimensions are not allowed`).
    NegativeDimensions,
    /// Caller-provided output slice length does not match the implied shape.
    ShapeMismatch {
        /// Expected flat length.
        expected: usize,
        /// Actual flat length.
        actual: usize,
    },
    /// Caller-provided scratch buffer was too short.
    ScratchTooSmall {
        /// Required length.
        needed: usize,
        /// Provided length.
        provided: usize,
    },
}

impl fmt::Display for ExtendedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ExtendedError::ShapeNegative => f.write_str("shape < 0"),
            ExtendedError::ScaleNegative => f.write_str("scale < 0"),
            ExtendedError::BetaANonPositive => f.write_str("a <= 0"),
            ExtendedError::BetaBNonPositive => f.write_str("b <= 0"),
            ExtendedError::DfNonPositive => f.write_str("df <= 0"),
            ExtendedError::DfnumNonPositive => f.write_str("dfnum <= 0"),
            ExtendedError::DfdenNonPositive => f.write_str("dfden <= 0"),
            ExtendedError::SigmaNegative => f.write_str("sigma < 0"),
            ExtendedError::WeibullANegative => f.write_str("a < 0"),
            ExtendedError::ParetoANonPositive => f.write_str("a <= 0"),
            ExtendedError::TriangularLeftGtMode => f.write_str("left > mode"),
            ExtendedError::TriangularModeGtRight => f.write_str("mode > right"),
            ExtendedError::TriangularLeftEqRight => f.write_str("left == right"),
            ExtendedError::MultinomialNegativeN => f.write_str("n < 0"),
            ExtendedError::MultinomialPvalsOutOfRange => {
                f.write_str("pvals < 0, pvals > 1 or pvals contains NaNs")
            }
            ExtendedError::MultinomialPvalsEmpty => f.write_str(
                "pvals must have at least 1 dimension and the last dimension of pvals must be greater than 0.",
            ),
            ExtendedError::MultinomialPvalsSumGtOne => f.write_str("sum(pvals[:-1]) > 1.0"),
            ExtendedError::DirichletAlphaNegative => f.write_str("alpha < 0"),
            ExtendedError::DirichletAlphaNot1D => f.write_str("object too deep for desired array"),
            ExtendedError::DirichletAlphaUnsized => {
                f.write_str("object of type 'float' has no len()")
            }
            ExtendedError::MvnInvalidMethod => {
                f.write_str("method must be one of {'eigh', 'svd', 'cholesky'}")
            }
            ExtendedError::MvnMeanNot1D => f.write_str("mean must be 1 dimensional"),
            ExtendedError::MvnCovNot2DSquare => f.write_str("cov must be 2 dimensional and square"),
            ExtendedError::MvnMeanCovLengthMismatch => {
                f.write_str("mean and cov must have same length")
            }
            ExtendedError::MvnCovNotPsd => {
                f.write_str("covariance is not symmetric positive-semidefinite.")
            }
            ExtendedError::MvnInvalidCheckValid => {
                f.write_str("check_valid must equal 'warn', 'raise', or 'ignore'")
            }
            ExtendedError::MvnSvdDidNotConverge => f.write_str("SVD did not converge"),
            ExtendedError::MvnCholeskyNotPositiveDefinite => {
                f.write_str("Matrix is not positive definite")
            }
            ExtendedError::NegativeDimensions => f.write_str("negative dimensions are not allowed"),
            ExtendedError::ShapeMismatch { expected, actual } => {
                write!(f, "array has length {actual}, expected {expected}")
            }
            ExtendedError::ScratchTooSmall { needed, provided } => write!(
                f,
                "scratch buffer too small: need {needed} elements, got {provided}"
            ),
        }
    }
}

impl core::error::Error for ExtendedError {}

/// Validate a dimension list like NumPy's negative-dimension check, returning
/// the flat element count. `size = None` is represented by an empty list and
/// returns `1`, matching NumPy's scalar output shape.
pub fn validate_size_dims(dims: &[i64]) -> Result<usize, ExtendedError> {
    let mut count: usize = 1;
    for &dim in dims {
        if dim < 0 {
            return Err(ExtendedError::NegativeDimensions);
        }
        count = count
            .checked_mul(dim as usize)
            .ok_or(ExtendedError::NegativeDimensions)?;
    }
    Ok(count)
}

#[inline]
fn validate_non_negative(value: f64, err: ExtendedError) -> Result<(), ExtendedError> {
    if !value.is_nan() && value.is_sign_negative() {
        Err(err)
    } else {
        Ok(())
    }
}

#[inline]
fn validate_positive(value: f64, err: ExtendedError) -> Result<(), ExtendedError> {
    if value <= 0.0 {
        Err(err)
    } else {
        Ok(())
    }
}

/// `random_beta` from NumPy 2.5.5 `distributions.c` (parameters assumed > 0).
pub(crate) fn beta_f64<B: BitGenerator>(bitgen: &mut B, a: f64, b: f64) -> f64 {
    if a <= 1.0 && b <= 1.0 {
        if a < BETA_TINY_THRESHOLD && b < BETA_TINY_THRESHOLD {
            let u = next_double(bitgen);
            return if (a + b) * u < a { 1.0 } else { 0.0 };
        }
        loop {
            let u = next_double(bitgen);
            let v = next_double(bitgen);
            let x = pow_f64(u, 1.0 / a);
            let y = pow_f64(v, 1.0 / b);
            let xpy = x + y;
            if xpy <= 1.0 && u + v > 0.0 {
                if x > 0.0 && y > 0.0 {
                    return x / xpy;
                }
                let log_x = log_f64(u) / a;
                let log_y = log_f64(v) / b;
                let delta = log_x - log_y;
                return if delta > 0.0 {
                    exp_f64(-log1p_f64(exp_f64(-delta)))
                } else {
                    exp_f64(delta - log1p_f64(exp_f64(delta)))
                };
            }
        }
    } else {
        let ga = standard_gamma_f64(bitgen, a);
        let gb = standard_gamma_f64(bitgen, b);
        ga / (ga + gb)
    }
}

/// `random_chisquare` from `distributions.c`.
pub(crate) fn chisquare_f64<B: BitGenerator>(bitgen: &mut B, df: f64) -> f64 {
    2.0 * standard_gamma_f64(bitgen, df / 2.0)
}

/// `random_f` from `distributions.c`.
fn f_f64<B: BitGenerator>(bitgen: &mut B, dfnum: f64, dfden: f64) -> f64 {
    let subexpr1 = chisquare_f64(bitgen, dfnum) * dfden;
    let subexpr2 = chisquare_f64(bitgen, dfden) * dfnum;
    subexpr1 / subexpr2
}

/// `random_standard_t` from `distributions.c`.
fn standard_t_f64<B: BitGenerator>(bitgen: &mut B, df: f64) -> f64 {
    let num = standard_normal_f64(bitgen);
    let denom = standard_gamma_f64(bitgen, df / 2.0);
    sqrt_f64(df / 2.0) * num / sqrt_f64(denom)
}

/// `random_logistic` from `distributions.c`.
fn logistic_f64<B: BitGenerator>(bitgen: &mut B, loc: f64, scale: f64) -> f64 {
    loop {
        let u = next_double(bitgen);
        if u > 0.0 {
            let value = log_f64(u / (1.0 - u));
            return fma_f64(scale, value, loc);
        }
    }
}

/// `random_laplace` from `distributions.c`.
fn laplace_f64<B: BitGenerator>(bitgen: &mut B, loc: f64, scale: f64) -> f64 {
    loop {
        let u = next_double(bitgen);
        if u >= 0.5 {
            let value = log_f64(2.0 - u - u);
            return fma_f64(scale, -value, loc);
        } else if u > 0.0 {
            let value = log_f64(u + u);
            return fma_f64(scale, value, loc);
        }
    }
}

/// `random_triangular` from `distributions.c`.
fn triangular_f64<B: BitGenerator>(bitgen: &mut B, left: f64, mode: f64, right: f64) -> f64 {
    let base = right - left;
    let leftbase = mode - left;
    let ratio = leftbase / base;
    let leftprod = leftbase * base;
    let rightprod = (right - mode) * base;
    let u = next_double(bitgen);
    if u <= ratio {
        left + sqrt_f64(u * leftprod)
    } else {
        right - sqrt_f64((1.0 - u) * rightprod)
    }
}

impl<B: BitGenerator> Generator<B> {
    /// Fill `out` like `Generator.standard_gamma(shape, size=len(out))`.
    ///
    /// `shape == 0` returns zeros without consuming draws; `shape == 1` uses
    /// the Ziggurat exponential; `shape < 1` uses NumPy's Johnk/boost loop and
    /// `shape > 1` uses Marsaglia-Tsang.
    pub fn standard_gamma(&mut self, shape: f64, out: &mut [f64]) -> Result<(), ExtendedError> {
        validate_non_negative(shape, ExtendedError::ShapeNegative)?;
        let bitgen = self.bit_generator_mut();
        for slot in out.iter_mut() {
            *slot = standard_gamma_f64(bitgen, shape);
        }
        Ok(())
    }

    /// Scalar form of [`Generator::standard_gamma`].
    pub fn standard_gamma_one(&mut self, shape: f64) -> Result<f64, ExtendedError> {
        validate_non_negative(shape, ExtendedError::ShapeNegative)?;
        Ok(standard_gamma_f64(self.bit_generator_mut(), shape))
    }

    /// Fill `out` like `Generator.gamma(shape, scale, size=len(out))`.
    ///
    /// Computes `scale * standard_gamma(shape)`. `scale == 0` still consumes
    /// the gamma draws; `shape == 0` consumes none.
    pub fn gamma(&mut self, shape: f64, scale: f64, out: &mut [f64]) -> Result<(), ExtendedError> {
        validate_non_negative(shape, ExtendedError::ShapeNegative)?;
        validate_non_negative(scale, ExtendedError::ScaleNegative)?;
        let bitgen = self.bit_generator_mut();
        for slot in out.iter_mut() {
            *slot = scale * standard_gamma_f64(bitgen, shape);
        }
        Ok(())
    }

    /// Scalar form of [`Generator::gamma`].
    pub fn gamma_one(&mut self, shape: f64, scale: f64) -> Result<f64, ExtendedError> {
        validate_non_negative(shape, ExtendedError::ShapeNegative)?;
        validate_non_negative(scale, ExtendedError::ScaleNegative)?;
        Ok(scale * standard_gamma_f64(self.bit_generator_mut(), shape))
    }

    /// Fill `out` like `Generator.beta(a, b, size=len(out))`.
    ///
    /// Mirrors NumPy's tiny-threshold single-uniform path, Johnk's algorithm
    /// for `a <= 1 && b <= 1`, and the two-gamma path otherwise.
    pub fn beta(&mut self, a: f64, b: f64, out: &mut [f64]) -> Result<(), ExtendedError> {
        validate_positive(a, ExtendedError::BetaANonPositive)?;
        validate_positive(b, ExtendedError::BetaBNonPositive)?;
        let bitgen = self.bit_generator_mut();
        for slot in out.iter_mut() {
            *slot = beta_f64(bitgen, a, b);
        }
        Ok(())
    }

    /// Scalar form of [`Generator::beta`].
    pub fn beta_one(&mut self, a: f64, b: f64) -> Result<f64, ExtendedError> {
        validate_positive(a, ExtendedError::BetaANonPositive)?;
        validate_positive(b, ExtendedError::BetaBNonPositive)?;
        Ok(beta_f64(self.bit_generator_mut(), a, b))
    }

    /// Fill `out` like `Generator.chisquare(df, size=len(out))`.
    pub fn chisquare(&mut self, df: f64, out: &mut [f64]) -> Result<(), ExtendedError> {
        validate_positive(df, ExtendedError::DfNonPositive)?;
        let bitgen = self.bit_generator_mut();
        for slot in out.iter_mut() {
            *slot = chisquare_f64(bitgen, df);
        }
        Ok(())
    }

    /// Scalar form of [`Generator::chisquare`].
    pub fn chisquare_one(&mut self, df: f64) -> Result<f64, ExtendedError> {
        validate_positive(df, ExtendedError::DfNonPositive)?;
        Ok(chisquare_f64(self.bit_generator_mut(), df))
    }

    /// Fill `out` like `Generator.f(dfnum, dfden, size=len(out))`.
    pub fn f(&mut self, dfnum: f64, dfden: f64, out: &mut [f64]) -> Result<(), ExtendedError> {
        validate_positive(dfnum, ExtendedError::DfnumNonPositive)?;
        validate_positive(dfden, ExtendedError::DfdenNonPositive)?;
        let bitgen = self.bit_generator_mut();
        for slot in out.iter_mut() {
            *slot = f_f64(bitgen, dfnum, dfden);
        }
        Ok(())
    }

    /// Scalar form of [`Generator::f`].
    pub fn f_one(&mut self, dfnum: f64, dfden: f64) -> Result<f64, ExtendedError> {
        validate_positive(dfnum, ExtendedError::DfnumNonPositive)?;
        validate_positive(dfden, ExtendedError::DfdenNonPositive)?;
        Ok(f_f64(self.bit_generator_mut(), dfnum, dfden))
    }

    /// Fill `out` like `Generator.standard_t(df, size=len(out))`.
    pub fn standard_t(&mut self, df: f64, out: &mut [f64]) -> Result<(), ExtendedError> {
        validate_positive(df, ExtendedError::DfNonPositive)?;
        let bitgen = self.bit_generator_mut();
        for slot in out.iter_mut() {
            *slot = standard_t_f64(bitgen, df);
        }
        Ok(())
    }

    /// Scalar form of [`Generator::standard_t`].
    pub fn standard_t_one(&mut self, df: f64) -> Result<f64, ExtendedError> {
        validate_positive(df, ExtendedError::DfNonPositive)?;
        Ok(standard_t_f64(self.bit_generator_mut(), df))
    }

    /// Fill `out` like `Generator.lognormal(mean, sigma, size=len(out))`.
    ///
    /// Computes `exp(mean + sigma * standard_normal)`; `sigma == 0` still
    /// consumes standard-normal draws.
    pub fn lognormal(
        &mut self,
        mean: f64,
        sigma: f64,
        out: &mut [f64],
    ) -> Result<(), ExtendedError> {
        validate_non_negative(sigma, ExtendedError::SigmaNegative)?;
        let bitgen = self.bit_generator_mut();
        for slot in out.iter_mut() {
            let x = standard_normal_f64(bitgen);
            let normal = fma_f64(sigma, x, mean);
            *slot = exp_f64(normal);
        }
        Ok(())
    }

    /// Scalar form of [`Generator::lognormal`].
    pub fn lognormal_one(&mut self, mean: f64, sigma: f64) -> Result<f64, ExtendedError> {
        validate_non_negative(sigma, ExtendedError::SigmaNegative)?;
        let x = standard_normal_f64(self.bit_generator_mut());
        Ok(exp_f64(fma_f64(sigma, x, mean)))
    }

    /// Fill `out` like `Generator.logistic(loc, scale, size=len(out))`.
    ///
    /// Uses `loc + scale * log(U/(1-U))` and retries `U == 0`.
    pub fn logistic(&mut self, loc: f64, scale: f64, out: &mut [f64]) -> Result<(), ExtendedError> {
        validate_non_negative(scale, ExtendedError::ScaleNegative)?;
        let bitgen = self.bit_generator_mut();
        for slot in out.iter_mut() {
            *slot = logistic_f64(bitgen, loc, scale);
        }
        Ok(())
    }

    /// Scalar form of [`Generator::logistic`].
    pub fn logistic_one(&mut self, loc: f64, scale: f64) -> Result<f64, ExtendedError> {
        validate_non_negative(scale, ExtendedError::ScaleNegative)?;
        Ok(logistic_f64(self.bit_generator_mut(), loc, scale))
    }

    /// Fill `out` like `Generator.weibull(a, size=len(out))`.
    ///
    /// `a == 0` returns zeros without drawing; otherwise draws
    /// `pow(standard_exponential, 1/a)`.
    pub fn weibull(&mut self, a: f64, out: &mut [f64]) -> Result<(), ExtendedError> {
        validate_non_negative(a, ExtendedError::WeibullANegative)?;
        let bitgen = self.bit_generator_mut();
        for slot in out.iter_mut() {
            if a == 0.0 {
                *slot = 0.0;
            } else {
                let x = standard_exponential_f64(bitgen);
                *slot = pow_f64(x, 1.0 / a);
            }
        }
        Ok(())
    }

    /// Scalar form of [`Generator::weibull`].
    pub fn weibull_one(&mut self, a: f64) -> Result<f64, ExtendedError> {
        validate_non_negative(a, ExtendedError::WeibullANegative)?;
        if a == 0.0 {
            Ok(0.0)
        } else {
            let x = standard_exponential_f64(self.bit_generator_mut());
            Ok(pow_f64(x, 1.0 / a))
        }
    }

    /// Fill `out` like `Generator.pareto(a, size=len(out))`.
    pub fn pareto(&mut self, a: f64, out: &mut [f64]) -> Result<(), ExtendedError> {
        validate_positive(a, ExtendedError::ParetoANonPositive)?;
        let bitgen = self.bit_generator_mut();
        for slot in out.iter_mut() {
            let x = standard_exponential_f64(bitgen);
            *slot = expm1_f64(x / a);
        }
        Ok(())
    }

    /// Scalar form of [`Generator::pareto`].
    pub fn pareto_one(&mut self, a: f64) -> Result<f64, ExtendedError> {
        validate_positive(a, ExtendedError::ParetoANonPositive)?;
        let x = standard_exponential_f64(self.bit_generator_mut());
        Ok(expm1_f64(x / a))
    }

    /// Fill `out` like `Generator.rayleigh(scale, size=len(out))`.
    pub fn rayleigh(&mut self, scale: f64, out: &mut [f64]) -> Result<(), ExtendedError> {
        validate_non_negative(scale, ExtendedError::ScaleNegative)?;
        let bitgen = self.bit_generator_mut();
        for slot in out.iter_mut() {
            let x = standard_exponential_f64(bitgen);
            *slot = scale * sqrt_f64(2.0 * x);
        }
        Ok(())
    }

    /// Scalar form of [`Generator::rayleigh`].
    pub fn rayleigh_one(&mut self, scale: f64) -> Result<f64, ExtendedError> {
        validate_non_negative(scale, ExtendedError::ScaleNegative)?;
        let x = standard_exponential_f64(self.bit_generator_mut());
        Ok(scale * sqrt_f64(2.0 * x))
    }

    /// Fill `out` like `Generator.laplace(loc, scale, size=len(out))`.
    pub fn laplace(&mut self, loc: f64, scale: f64, out: &mut [f64]) -> Result<(), ExtendedError> {
        validate_non_negative(scale, ExtendedError::ScaleNegative)?;
        let bitgen = self.bit_generator_mut();
        for slot in out.iter_mut() {
            *slot = laplace_f64(bitgen, loc, scale);
        }
        Ok(())
    }

    /// Scalar form of [`Generator::laplace`].
    pub fn laplace_one(&mut self, loc: f64, scale: f64) -> Result<f64, ExtendedError> {
        validate_non_negative(scale, ExtendedError::ScaleNegative)?;
        Ok(laplace_f64(self.bit_generator_mut(), loc, scale))
    }

    /// Fill `out` like
    /// `Generator.triangular(left, mode, right, size=len(out))`.
    pub fn triangular(
        &mut self,
        left: f64,
        mode: f64,
        right: f64,
        out: &mut [f64],
    ) -> Result<(), ExtendedError> {
        if left > mode {
            return Err(ExtendedError::TriangularLeftGtMode);
        }
        if mode > right {
            return Err(ExtendedError::TriangularModeGtRight);
        }
        if left == right {
            return Err(ExtendedError::TriangularLeftEqRight);
        }
        let bitgen = self.bit_generator_mut();
        for slot in out.iter_mut() {
            *slot = triangular_f64(bitgen, left, mode, right);
        }
        Ok(())
    }

    /// Scalar form of [`Generator::triangular`].
    pub fn triangular_one(
        &mut self,
        left: f64,
        mode: f64,
        right: f64,
    ) -> Result<f64, ExtendedError> {
        if left > mode {
            return Err(ExtendedError::TriangularLeftGtMode);
        }
        if mode > right {
            return Err(ExtendedError::TriangularModeGtRight);
        }
        if left == right {
            return Err(ExtendedError::TriangularLeftEqRight);
        }
        Ok(triangular_f64(self.bit_generator_mut(), left, mode, right))
    }
}
