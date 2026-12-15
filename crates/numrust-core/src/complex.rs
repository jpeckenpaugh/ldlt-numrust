//! Complex scalar representation for NumPy `complex64` and `complex128`.
//!
//! NumPy 2.5.5 reference: `numpy/_core/src/multiarray/arraytypes.c.src`
//! (`CFLOAT`, `CDOUBLE` scalar storage). `Complex<T>` is a plain
//! representation; complex-to-real casts follow [`crate::cast_scalar`].

use core::ops::{Add, Div, Mul, Neg, Sub};

/// A complex number with real and imaginary components of type `T`.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Complex<T> {
    /// Real component.
    pub re: T,
    /// Imaginary component.
    pub im: T,
}

/// NumPy `complex64`: two `f32` components.
pub type Complex64 = Complex<f32>;
/// NumPy `complex128`: two `f64` components.
pub type Complex128 = Complex<f64>;

impl<T> Complex<T> {
    /// Constructs `re + im * i`.
    #[inline]
    pub const fn new(re: T, im: T) -> Self {
        Self { re, im }
    }

    /// Constructs a real value with zero imaginary component.
    #[inline]
    pub fn from_real(re: T) -> Self
    where
        T: Copy + From<u8>,
    {
        Self { re, im: T::from(0) }
    }

    /// Returns the complex conjugate.
    #[inline]
    pub fn conj(self) -> Self
    where
        T: Copy + Neg<Output = T>,
    {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    /// Applies `f` independently to the real and imaginary components.
    #[inline]
    pub fn map<U>(self, mut f: impl FnMut(T) -> U) -> Complex<U> {
        Complex {
            re: f(self.re),
            im: f(self.im),
        }
    }
}

impl<T> Complex<T>
where
    T: Copy + Add<Output = T> + Sub<Output = T> + Mul<Output = T>,
{
    /// Squared Euclidean norm `re^2 + im^2`.
    #[inline]
    pub fn norm_sq(self) -> T {
        self.re * self.re + self.im * self.im
    }
}

macro_rules! float_complex_methods {
    ($ty:ty) => {
        impl Complex<$ty> {
            /// Returns `true` if either component is NaN.
            #[inline]
            pub fn is_nan(self) -> bool {
                self.re.is_nan() || self.im.is_nan()
            }

            /// Returns `true` if both components are finite.
            #[inline]
            pub fn is_finite(self) -> bool {
                self.re.is_finite() && self.im.is_finite()
            }

            /// Returns `true` if either component is infinite.
            #[inline]
            pub fn is_infinite(self) -> bool {
                self.re.is_infinite() || self.im.is_infinite()
            }

            /// Returns `true` if either component is nonzero (NumPy truthiness).
            #[inline]
            pub fn is_truthy(self) -> bool {
                self.re != 0.0 || self.im != 0.0
            }
        }
    };
}

float_complex_methods!(f32);
float_complex_methods!(f64);

impl<T> Add for Complex<T>
where
    T: Add<Output = T>,
{
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl<T> Sub for Complex<T>
where
    T: Sub<Output = T>,
{
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl<T> Mul for Complex<T>
where
    T: Copy + Add<Output = T> + Sub<Output = T> + Mul<Output = T>,
{
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

impl<T> Div for Complex<T>
where
    T: Copy + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        let denom = rhs.re * rhs.re + rhs.im * rhs.im;
        Self {
            re: (self.re * rhs.re + self.im * rhs.im) / denom,
            im: (self.im * rhs.re - self.re * rhs.im) / denom,
        }
    }
}

impl<T> Neg for Complex<T>
where
    T: Neg<Output = T>,
{
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}
