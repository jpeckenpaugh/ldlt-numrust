//! Scalar traits and generic complex helpers used by the linear algebra
//! kernels. Implementations exist only for the Rust primitive dtypes that the
//! oracle covers (`f64`, `f32`, and `i64` for exact ring operations).

use core::ops::{Add, Div, Mul, Neg, Sub};
use numrust_core::Complex;

/// Minimal ring operations for exact integer/float matrix products, powers,
/// dot products, and transposes.
pub trait RingScalar: Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> {
    /// Additive identity.
    fn zero() -> Self;
    /// Multiplicative identity.
    fn one() -> Self;
}

impl RingScalar for f64 {
    #[inline]
    fn zero() -> Self {
        0.0
    }
    #[inline]
    fn one() -> Self {
        1.0
    }
}

impl RingScalar for f32 {
    #[inline]
    fn zero() -> Self {
        0.0
    }
    #[inline]
    fn one() -> Self {
        1.0
    }
}

impl RingScalar for i64 {
    #[inline]
    fn zero() -> Self {
        0
    }
    #[inline]
    fn one() -> Self {
        1
    }
}

/// Real floating-point operations needed by the decomposition routines.
///
/// All transcendentals route through `numrust-math` so the crate stays
/// deterministic and `no_std`.
pub trait RealFloat: RingScalar + Div<Output = Self> + Neg<Output = Self> + PartialOrd {
    /// Machine epsilon for the type.
    fn epsilon() -> Self;
    /// Positive infinity.
    fn infinity() -> Self;
    /// Converts a `usize` dimension count to the float type (sizes in this
    /// crate are small enough to be represented exactly for oracle matrices).
    fn from_usize(value: usize) -> Self;
    /// Absolute value.
    fn abs_val(self) -> Self;
    /// Square root.
    fn sqrt_val(self) -> Self;
    /// `sqrt(x^2 + y^2)` without avoidable overflow.
    fn hypot_val(self, other: Self) -> Self;
    /// Natural logarithm.
    fn log_val(self) -> Self;
    /// NaN test.
    fn is_nan_val(self) -> bool;
}

impl RealFloat for f64 {
    #[inline]
    fn epsilon() -> Self {
        f64::EPSILON
    }
    #[inline]
    fn infinity() -> Self {
        f64::INFINITY
    }
    #[inline]
    fn from_usize(value: usize) -> Self {
        value as f64
    }
    #[inline]
    fn abs_val(self) -> Self {
        numrust_math::abs(self)
    }
    #[inline]
    fn sqrt_val(self) -> Self {
        numrust_math::sqrt(self)
    }
    #[inline]
    fn hypot_val(self, other: Self) -> Self {
        numrust_math::hypot(self, other)
    }
    #[inline]
    fn log_val(self) -> Self {
        numrust_math::log(self)
    }
    #[inline]
    fn is_nan_val(self) -> bool {
        self.is_nan()
    }
}

impl RealFloat for f32 {
    #[inline]
    fn epsilon() -> Self {
        f32::EPSILON
    }
    #[inline]
    fn infinity() -> Self {
        f32::INFINITY
    }
    #[inline]
    fn from_usize(value: usize) -> Self {
        value as f32
    }
    #[inline]
    fn abs_val(self) -> Self {
        numrust_math::abs_f32(self)
    }
    #[inline]
    fn sqrt_val(self) -> Self {
        numrust_math::sqrt_f32(self)
    }
    #[inline]
    fn hypot_val(self, other: Self) -> Self {
        numrust_math::hypot_f32(self, other)
    }
    #[inline]
    fn log_val(self) -> Self {
        numrust_math::log_f32(self)
    }
    #[inline]
    fn is_nan_val(self) -> bool {
        self.is_nan()
    }
}

#[inline]
pub(crate) fn c_zero<F: RealFloat>() -> Complex<F> {
    Complex::new(F::zero(), F::zero())
}

#[inline]
pub(crate) fn c_one<F: RealFloat>() -> Complex<F> {
    Complex::new(F::one(), F::zero())
}

#[inline]
pub(crate) fn c_add<F: RealFloat>(a: Complex<F>, b: Complex<F>) -> Complex<F> {
    Complex::new(a.re + b.re, a.im + b.im)
}

#[inline]
pub(crate) fn c_sub<F: RealFloat>(a: Complex<F>, b: Complex<F>) -> Complex<F> {
    Complex::new(a.re - b.re, a.im - b.im)
}

#[inline]
pub(crate) fn c_mul<F: RealFloat>(a: Complex<F>, b: Complex<F>) -> Complex<F> {
    Complex::new(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
}

#[inline]
pub(crate) fn c_scale<F: RealFloat>(a: Complex<F>, s: F) -> Complex<F> {
    Complex::new(a.re * s, a.im * s)
}

#[inline]
pub(crate) fn c_conj<F: RealFloat>(a: Complex<F>) -> Complex<F> {
    Complex::new(a.re, -a.im)
}

#[inline]
pub(crate) fn c_abs<F: RealFloat>(a: Complex<F>) -> F {
    a.re.hypot_val(a.im)
}

#[inline]
pub(crate) fn c_norm_sq<F: RealFloat>(a: Complex<F>) -> F {
    a.re * a.re + a.im * a.im
}

/// Smith's scaled complex division, avoiding overflow for moderate inputs.
pub(crate) fn c_div<F: RealFloat>(a: Complex<F>, b: Complex<F>) -> Complex<F> {
    let br = b.re;
    let bi = b.im;
    if br == F::zero() && bi == F::zero() {
        let nan = F::zero() / F::zero();
        return Complex::new(nan, nan);
    }
    if br.abs_val() >= bi.abs_val() {
        let r = bi / br;
        let den = br + bi * r;
        Complex::new((a.re + a.im * r) / den, (a.im - a.re * r) / den)
    } else {
        let r = br / bi;
        let den = bi + br * r;
        Complex::new((a.im + a.re * r) / den, (a.im * r - a.re) / den)
    }
}

/// Principal complex square root.
pub(crate) fn c_sqrt<F: RealFloat>(a: Complex<F>) -> Complex<F> {
    if a.im == F::zero() {
        if a.re >= F::zero() {
            Complex::new(a.re.sqrt_val(), F::zero())
        } else {
            Complex::new(F::zero(), (-a.re).sqrt_val())
        }
    } else {
        let r = a.re.hypot_val(a.im);
        let half = F::one() / F::from_usize(2);
        let real = ((r + a.re) * half).sqrt_val();
        let mut imag = ((r - a.re) * half).sqrt_val();
        if a.im < F::zero() {
            imag = -imag;
        }
        Complex::new(real, imag)
    }
}
