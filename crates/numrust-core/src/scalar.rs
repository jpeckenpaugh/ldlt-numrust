//! Scalar value representation and dtype marker traits.

use crate::cast::{cast_scalar, CastResult};
use crate::complex::{Complex128, Complex64};
use crate::convert::ConvertError;
use crate::dtype::DType;
use crate::float16::Float16;

/// A dynamically-typed NumPy scalar value for one of the 14 supported dtypes.
///
/// `Scalar` is useful for value-level casting tests and conversion tables;
/// statically typed Rust values should implement [`Element`] / [`NumPyScalar`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Scalar {
    Bool(bool),
    Int8(i8),
    Int16(i16),
    Int32(i32),
    Int64(i64),
    UInt8(u8),
    UInt16(u16),
    UInt32(u32),
    UInt64(u64),
    Float16(Float16),
    Float32(f32),
    Float64(f64),
    Complex64(Complex64),
    Complex128(Complex128),
}

impl Scalar {
    /// The dtype of this scalar value.
    pub const fn dtype(self) -> DType {
        match self {
            Scalar::Bool(_) => DType::Bool,
            Scalar::Int8(_) => DType::Int8,
            Scalar::Int16(_) => DType::Int16,
            Scalar::Int32(_) => DType::Int32,
            Scalar::Int64(_) => DType::Int64,
            Scalar::UInt8(_) => DType::UInt8,
            Scalar::UInt16(_) => DType::UInt16,
            Scalar::UInt32(_) => DType::UInt32,
            Scalar::UInt64(_) => DType::UInt64,
            Scalar::Float16(_) => DType::Float16,
            Scalar::Float32(_) => DType::Float32,
            Scalar::Float64(_) => DType::Float64,
            Scalar::Complex64(_) => DType::Complex64,
            Scalar::Complex128(_) => DType::Complex128,
        }
    }

    /// Casts this scalar to `to` using NumPy `astype` semantics.
    ///
    /// Integer narrowing wraps modulo the target width; float-to-integer
    /// conversion truncates toward zero and saturates with an invalid-value
    /// warning contract (see [`cast_scalar`]).
    #[inline]
    pub fn cast(self, to: DType) -> CastResult {
        cast_scalar(self, to)
    }
}

macro_rules! impl_scalar_conversions {
    ($ty:ty, $variant:ident) => {
        impl From<$ty> for Scalar {
            #[inline]
            fn from(value: $ty) -> Self {
                Scalar::$variant(value)
            }
        }
    };
}

impl_scalar_conversions!(bool, Bool);
impl_scalar_conversions!(i8, Int8);
impl_scalar_conversions!(i16, Int16);
impl_scalar_conversions!(i32, Int32);
impl_scalar_conversions!(i64, Int64);
impl_scalar_conversions!(u8, UInt8);
impl_scalar_conversions!(u16, UInt16);
impl_scalar_conversions!(u32, UInt32);
impl_scalar_conversions!(u64, UInt64);
impl_scalar_conversions!(Float16, Float16);
impl_scalar_conversions!(f32, Float32);
impl_scalar_conversions!(f64, Float64);
impl_scalar_conversions!(Complex64, Complex64);
impl_scalar_conversions!(Complex128, Complex128);

/// Marker trait mapping a Rust scalar type to its NumPy dtype.
pub trait Element: Copy + 'static {
    /// The NumPy dtype represented by this Rust type.
    const DTYPE: DType;
}

/// Statically typed scalar conversion trait for the 14 supported scalar types.
pub trait NumPyScalar: Element + Sized {
    /// Converts this value into the dynamic [`Scalar`] representation.
    fn to_scalar(self) -> Scalar;

    /// Converts a dynamic scalar into this concrete Rust type using the same
    /// conversion contract as [`cast_scalar`].
    fn from_scalar(scalar: Scalar) -> Result<Self, ConvertError>;
}

macro_rules! impl_numpy_scalar {
    ($ty:ty, $dtype:ident, $variant:ident) => {
        impl Element for $ty {
            const DTYPE: DType = DType::$dtype;
        }

        impl NumPyScalar for $ty {
            #[inline]
            fn to_scalar(self) -> Scalar {
                Scalar::$variant(self)
            }

            fn from_scalar(scalar: Scalar) -> Result<Self, ConvertError> {
                match scalar.cast(DType::$dtype).value {
                    Scalar::$variant(value) => Ok(value),
                    _ => Err(ConvertError::Unsupported {
                        from: scalar.dtype(),
                        to: DType::$dtype,
                    }),
                }
            }
        }
    };
}

impl_numpy_scalar!(bool, Bool, Bool);
impl_numpy_scalar!(i8, Int8, Int8);
impl_numpy_scalar!(i16, Int16, Int16);
impl_numpy_scalar!(i32, Int32, Int32);
impl_numpy_scalar!(i64, Int64, Int64);
impl_numpy_scalar!(u8, UInt8, UInt8);
impl_numpy_scalar!(u16, UInt16, UInt16);
impl_numpy_scalar!(u32, UInt32, UInt32);
impl_numpy_scalar!(u64, UInt64, UInt64);
impl_numpy_scalar!(Float16, Float16, Float16);
impl_numpy_scalar!(f32, Float32, Float32);
impl_numpy_scalar!(f64, Float64, Float64);
impl_numpy_scalar!(Complex64, Complex64, Complex64);
impl_numpy_scalar!(Complex128, Complex128, Complex128);
