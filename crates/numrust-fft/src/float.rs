//! Generic floating-point and complex input support.

use numrust_core::{Complex, Complex128, Complex64};

/// Floating-point scalar supported by the FFT kernels (`f64` and `f32`).
///
/// This trait is public because it appears in the signatures of the generic
/// transform functions, but its method surface is an implementation detail.
pub trait FftFloat:
    Copy
    + Default
    + PartialOrd
    + core::ops::Add<Output = Self>
    + core::ops::Sub<Output = Self>
    + core::ops::Mul<Output = Self>
    + core::ops::Div<Output = Self>
    + core::ops::Neg<Output = Self>
{
    /// Additive identity.
    fn zero() -> Self;
    /// Multiplicative identity.
    fn one() -> Self;
    /// Converts an `f64` constant to this scalar type.
    fn from_f64(value: f64) -> Self;
    /// Converts a non-negative size to this scalar type.
    fn from_usize(value: usize) -> Self;
}

impl FftFloat for f64 {
    #[inline]
    fn zero() -> Self {
        0.0
    }
    #[inline]
    fn one() -> Self {
        1.0
    }
    #[inline]
    fn from_f64(value: f64) -> Self {
        value
    }
    #[inline]
    fn from_usize(value: usize) -> Self {
        value as f64
    }
}

impl FftFloat for f32 {
    #[inline]
    fn zero() -> Self {
        0.0
    }
    #[inline]
    fn one() -> Self {
        1.0
    }
    #[inline]
    fn from_f64(value: f64) -> Self {
        value as f32
    }
    #[inline]
    fn from_usize(value: usize) -> Self {
        value as f32
    }
}

/// Input element accepted by complex-valued transforms (`fft`, `ifft`,
/// `fft2`, `ifft2`, `fftn`, `ifftn`, and `rfft`).
///
/// Implemented for `f64`, `f32`, [`Complex64`], and [`Complex128`]. Real
/// inputs are promoted to complex with a zero imaginary component, matching
/// NumPy's `float64 -> complex128` / `float32 -> complex64` promotion.
pub trait ComplexInput: Copy {
    /// Component float type of the resulting complex spectrum.
    type Real: FftFloat;

    /// Whether the input element is already complex.
    const IS_COMPLEX: bool;

    /// Converts this element into a complex number.
    fn to_complex(self) -> Complex<Self::Real>;
}

impl ComplexInput for f64 {
    type Real = f64;
    const IS_COMPLEX: bool = false;
    #[inline]
    fn to_complex(self) -> Complex<f64> {
        Complex::new(self, 0.0)
    }
}

impl ComplexInput for f32 {
    type Real = f32;
    const IS_COMPLEX: bool = false;
    #[inline]
    fn to_complex(self) -> Complex<f32> {
        Complex::new(self, 0.0)
    }
}

impl ComplexInput for Complex128 {
    type Real = f64;
    const IS_COMPLEX: bool = true;
    #[inline]
    fn to_complex(self) -> Complex<f64> {
        self
    }
}

impl ComplexInput for Complex64 {
    type Real = f32;
    const IS_COMPLEX: bool = true;
    #[inline]
    fn to_complex(self) -> Complex<f32> {
        self
    }
}

#[inline]
pub(crate) fn c_zero<T: FftFloat>() -> Complex<T> {
    Complex::new(T::zero(), T::zero())
}

#[inline]
pub(crate) fn c_add<T: FftFloat>(a: Complex<T>, b: Complex<T>) -> Complex<T> {
    Complex::new(a.re + b.re, a.im + b.im)
}

#[inline]
pub(crate) fn c_mul<T: FftFloat>(a: Complex<T>, b: Complex<T>) -> Complex<T> {
    Complex::new(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
}

#[inline]
pub(crate) fn c_conj<T: FftFloat>(value: Complex<T>) -> Complex<T> {
    Complex::new(value.re, -value.im)
}
