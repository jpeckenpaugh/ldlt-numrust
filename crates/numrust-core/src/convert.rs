//! Strict Python-scalar-to-NumPy-scalar conversion (constructor error contract).
//!
//! NumPy 2.5.5 references:
//! - `numpy/_core/src/multiarray/scalartypes.c.src` (scalar constructors)
//! - `tools/numpy_oracle/vectors/PROMOTION.md` (constructor errors and
//!   truthiness rules)

use core::fmt;

use crate::cast::cast_scalar;
use crate::complex::Complex;
use crate::dtype::DType;
use crate::float16::Float16;
use crate::promote::WeakScalar;
use crate::scalar::Scalar;

/// The Python exception class modeled by a [`ConvertError`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ErrorKind {
    /// `OverflowError`.
    Overflow,
    /// `ValueError`.
    Value,
    /// `TypeError`.
    Type,
}

/// Error raised by strict scalar construction/conversion.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ConvertError {
    /// Python integer `value` does not fit `dtype`
    /// (`OverflowError: Python integer <n> out of bounds for <dtype>`).
    IntOutOfRange { value: i128, dtype: DType },
    /// Python integer outside the 64-bit C-long range
    /// (`OverflowError: Python int too large to convert to C long`).
    IntTooLargeToConvertToCLong,
    /// `ValueError: cannot convert float NaN to integer`.
    FloatNaNToInt,
    /// `OverflowError: cannot convert float infinity to integer`.
    FloatInfinityToInt,
    /// Finite float (after truncation) outside the target integer dtype.
    FloatOutOfRangeToInt { dtype: DType },
    /// Complex to integer constructor (`TypeError: int() argument ...`).
    ComplexToInt,
    /// Complex to float constructor (`TypeError: float() argument ...`).
    ComplexToFloat,
    /// Complex to bool constructor (not exercised by the oracle).
    ComplexToBool,
    /// Unsupported conversion pair.
    Unsupported { from: DType, to: DType },
}

impl ConvertError {
    /// Returns the corresponding Python exception category.
    pub const fn kind(self) -> ErrorKind {
        match self {
            ConvertError::IntOutOfRange { .. }
            | ConvertError::IntTooLargeToConvertToCLong
            | ConvertError::FloatInfinityToInt
            | ConvertError::FloatOutOfRangeToInt { .. } => ErrorKind::Overflow,
            ConvertError::FloatNaNToInt => ErrorKind::Value,
            ConvertError::ComplexToInt
            | ConvertError::ComplexToFloat
            | ConvertError::ComplexToBool
            | ConvertError::Unsupported { .. } => ErrorKind::Type,
        }
    }
}

impl fmt::Display for ConvertError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            ConvertError::IntOutOfRange { value, dtype } => {
                write!(f, "Python integer {} out of bounds for {}", value, dtype)
            }
            ConvertError::IntTooLargeToConvertToCLong => {
                f.write_str("Python int too large to convert to C long")
            }
            ConvertError::FloatNaNToInt => f.write_str("cannot convert float NaN to integer"),
            ConvertError::FloatInfinityToInt => {
                f.write_str("cannot convert float infinity to integer")
            }
            ConvertError::FloatOutOfRangeToInt { dtype } => {
                write!(f, "cannot convert float out of range for {}", dtype)
            }
            ConvertError::ComplexToInt => f.write_str(
                "int() argument must be a string, a bytes-like object or a real number, not 'complex'",
            ),
            ConvertError::ComplexToFloat => f.write_str(
                "float() argument must be a string or a real number, not 'complex'",
            ),
            ConvertError::ComplexToBool => f.write_str("cannot convert complex to bool"),
            ConvertError::Unsupported { from, to } => {
                write!(f, "cannot convert from {} to {}", from, to)
            }
        }
    }
}

pub(crate) fn integer_out_of_range_error(dtype: DType, value: i128) -> ConvertError {
    match dtype {
        DType::Int64 => {
            if value < i64::MIN as i128 || value > i64::MAX as i128 {
                ConvertError::IntTooLargeToConvertToCLong
            } else {
                ConvertError::IntOutOfRange { value, dtype }
            }
        }
        DType::UInt64 => {
            if value < 0 {
                ConvertError::IntOutOfRange { value, dtype }
            } else if value > u64::MAX as i128 {
                ConvertError::IntTooLargeToConvertToCLong
            } else {
                ConvertError::IntOutOfRange { value, dtype }
            }
        }
        _ => ConvertError::IntOutOfRange { value, dtype },
    }
}

fn int_to_scalar_checked(value: i128, to: DType) -> Result<Scalar, ConvertError> {
    match to {
        DType::Bool => Ok(Scalar::Bool(value != 0)),
        DType::Int8 => fit_int(value, to).map(|v| Scalar::Int8(v as i8)),
        DType::Int16 => fit_int(value, to).map(|v| Scalar::Int16(v as i16)),
        DType::Int32 => fit_int(value, to).map(|v| Scalar::Int32(v as i32)),
        DType::Int64 => fit_int(value, to).map(|v| Scalar::Int64(v as i64)),
        DType::UInt8 => fit_int(value, to).map(|v| Scalar::UInt8(v as u8)),
        DType::UInt16 => fit_int(value, to).map(|v| Scalar::UInt16(v as u16)),
        DType::UInt32 => fit_int(value, to).map(|v| Scalar::UInt32(v as u32)),
        DType::UInt64 => fit_int(value, to).map(|v| Scalar::UInt64(v as u64)),
        DType::Float16 => Ok(Scalar::Float16(Float16::from_f64(value as f64))),
        DType::Float32 => Ok(Scalar::Float32(value as f32)),
        DType::Float64 => Ok(Scalar::Float64(value as f64)),
        DType::Complex64 => Ok(Scalar::Complex64(Complex::new(value as f32, 0.0))),
        DType::Complex128 => Ok(Scalar::Complex128(Complex::new(value as f64, 0.0))),
    }
}

fn fit_int(value: i128, dtype: DType) -> Result<i128, ConvertError> {
    match dtype.int_info() {
        Some(info) if value >= info.min && value <= info.max => Ok(value),
        _ => Err(integer_out_of_range_error(dtype, value)),
    }
}

fn float_to_real_scalar_checked(value: f64, to: DType) -> Result<Scalar, ConvertError> {
    match to {
        DType::Float16 => Ok(Scalar::Float16(Float16::from_f64(value))),
        DType::Float32 => Ok(Scalar::Float32(value as f32)),
        DType::Float64 => Ok(Scalar::Float64(value)),
        DType::Complex64 => Ok(Scalar::Complex64(Complex::new(value as f32, 0.0))),
        DType::Complex128 => Ok(Scalar::Complex128(Complex::new(value, 0.0))),
        _ => {
            if value.is_nan() {
                return Err(ConvertError::FloatNaNToInt);
            }
            if value.is_infinite() {
                return Err(ConvertError::FloatInfinityToInt);
            }
            // Python int(float) truncates toward zero, then NumPy checks the
            // target integer range.
            let truncated = value as i128;
            let info = match to.int_info() {
                Some(info) => info,
                None => {
                    return Err(ConvertError::Unsupported {
                        from: DType::Float64,
                        to,
                    })
                }
            };
            if truncated < info.min || truncated > info.max {
                return Err(ConvertError::FloatOutOfRangeToInt { dtype: to });
            }
            int_to_scalar_checked(truncated, to)
        }
    }
}

/// Strictly converts a weak Python scalar to a concrete NumPy scalar,
/// matching NumPy 2.5.5 scalar-constructor semantics.
///
/// Covers all 16 `nep50.scalar_constructor_errors` records (including exact
/// error messages) and all 6 `nep50.scalar_constructor_values` records.
pub fn convert_weak_scalar(scalar: WeakScalar, to: DType) -> Result<Scalar, ConvertError> {
    match scalar {
        WeakScalar::Bool(value) => Ok(cast_scalar(Scalar::Bool(value), to).value),
        WeakScalar::Int(value) => int_to_scalar_checked(value, to),
        WeakScalar::Float(value) => {
            if to == DType::Bool {
                Ok(Scalar::Bool(value != 0.0))
            } else {
                float_to_real_scalar_checked(value, to)
            }
        }
        WeakScalar::Complex(value) => match to {
            DType::Bool => Ok(Scalar::Bool(value.re != 0.0 || value.im != 0.0)),
            DType::Complex64 => Ok(Scalar::Complex64(Complex::new(
                value.re as f32,
                value.im as f32,
            ))),
            DType::Complex128 => Ok(Scalar::Complex128(Complex::new(value.re, value.im))),
            DType::Float16 | DType::Float32 | DType::Float64 => Err(ConvertError::ComplexToFloat),
            _ => Err(ConvertError::ComplexToInt),
        },
    }
}

impl WeakScalar {
    /// Converts this weak scalar strictly to `to`; see
    /// [`convert_weak_scalar`].
    pub fn convert(self, to: DType) -> Result<Scalar, ConvertError> {
        convert_weak_scalar(self, to)
    }
}
