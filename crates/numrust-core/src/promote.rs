//! NEP 50 dtype promotion and weak Python scalar resolution.
//!
//! NumPy 2.5.5 references:
//! - `numpy/_core/src/multiarray/convert_datatype.c` (`PyArray_ResultType`,
//!   `PyArray_CanCastTypeTo`)
//! - `numpy/_core/src/umath/ufunc_type_resolution.c` (weak scalar loop
//!   selection)
//! - `numpy/_core/getlimits.py` / `min_scalar_type`
//! - `tools/numpy_oracle/vectors/promotion.json`

use crate::cast::{can_cast, CastMode};
use crate::complex::Complex;
use crate::convert::{integer_out_of_range_error, ConvertError};
use crate::dtype::{DType, Kind};
use crate::float16::Float16;

/// A weak Python scalar (NEP 50 category + value).
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum WeakScalar {
    /// Python `bool`.
    Bool(bool),
    /// Python `int` (arbitrary precision modeled within `i128`).
    Int(i128),
    /// Python `float` (`f64`).
    Float(f64),
    /// Python `complex` (`Complex<f64>`), an extension beyond the oracle's
    /// bool/int/float weak-scalar records.
    Complex(Complex<f64>),
}

/// The category of a weak Python scalar, independent of its value.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum WeakScalarKind {
    Bool,
    Int,
    Float,
    Complex,
}

impl WeakScalar {
    /// Returns the scalar's weak kind.
    pub const fn kind(self) -> WeakScalarKind {
        match self {
            WeakScalar::Bool(_) => WeakScalarKind::Bool,
            WeakScalar::Int(_) => WeakScalarKind::Int,
            WeakScalar::Float(_) => WeakScalarKind::Float,
            WeakScalar::Complex(_) => WeakScalarKind::Complex,
        }
    }
}

impl From<bool> for WeakScalar {
    #[inline]
    fn from(value: bool) -> Self {
        WeakScalar::Bool(value)
    }
}

macro_rules! impl_from_weak {
    ($ty:ty, $variant:ident) => {
        impl From<$ty> for WeakScalar {
            #[inline]
            fn from(value: $ty) -> Self {
                WeakScalar::$variant(value as _)
            }
        }
    };
}

impl_from_weak!(i8, Int);
impl_from_weak!(i16, Int);
impl_from_weak!(i32, Int);
impl_from_weak!(i64, Int);
impl_from_weak!(u8, Int);
impl_from_weak!(u16, Int);
impl_from_weak!(u32, Int);
impl_from_weak!(u64, Int);
impl_from_weak!(i128, Int);
impl_from_weak!(f32, Float);
impl_from_weak!(f64, Float);

fn signed_dtype_for_bits(bits: u32) -> DType {
    if bits <= 8 {
        DType::Int8
    } else if bits <= 16 {
        DType::Int16
    } else if bits <= 32 {
        DType::Int32
    } else {
        DType::Int64
    }
}

fn unsigned_dtype_for_bits(bits: u32) -> DType {
    if bits <= 8 {
        DType::UInt8
    } else if bits <= 16 {
        DType::UInt16
    } else if bits <= 32 {
        DType::UInt32
    } else {
        DType::UInt64
    }
}

fn can_cast_safe(from: DType, to: DType) -> bool {
    can_cast(from, to, CastMode::Safe)
}

fn smallest_float_casting_all(dtypes: &[DType]) -> DType {
    for candidate in [DType::Float16, DType::Float32, DType::Float64] {
        if dtypes.iter().all(|&d| can_cast_safe(d, candidate)) {
            return candidate;
        }
    }
    DType::Float64
}

/// Binary strong-dtype promotion matching NumPy 2.5.5
/// `np.result_type(dtype(a), dtype(b))` for all 196 ordered pairs.
///
/// Note: NumPy 2.5.5's multi-argument `result_type` is not associative for 14
/// of the 2,744 ordered triples (for example
/// `(int8, uint8, float16) -> float16`, whereas
/// `promote(promote(int8, uint8), float16) -> float32`). Use
/// [`result_type`] for 3-or-more dtype lists; [`promote`] is the exact binary
/// operation.
pub fn promote(a: DType, b: DType) -> DType {
    if a == DType::Bool {
        return b;
    }
    if b == DType::Bool {
        return a;
    }

    let ka = a.kind();
    let kb = b.kind();

    if ka == Kind::Complex || kb == Kind::Complex {
        if can_cast_safe(a, DType::Complex64) && can_cast_safe(b, DType::Complex64) {
            return DType::Complex64;
        }
        return DType::Complex128;
    }

    if ka == Kind::Float || kb == Kind::Float {
        return smallest_float_casting_all(&[a, b]);
    }

    match (ka, kb) {
        (Kind::SignedInteger, Kind::SignedInteger) => signed_dtype_for_bits(a.bits().max(b.bits())),
        (Kind::UnsignedInteger, Kind::UnsignedInteger) => {
            unsigned_dtype_for_bits(a.bits().max(b.bits()))
        }
        (Kind::SignedInteger, Kind::UnsignedInteger)
        | (Kind::UnsignedInteger, Kind::SignedInteger) => {
            let (signed_bits, unsigned_bits) = if ka == Kind::SignedInteger {
                (a.bits(), b.bits())
            } else {
                (b.bits(), a.bits())
            };
            let needed = signed_bits.max(unsigned_bits + 1);
            if needed <= 64 {
                signed_dtype_for_bits(needed)
            } else {
                DType::Float64
            }
        }
        _ => DType::Bool,
    }
}

/// Multi-dtype strong promotion matching NumPy 2.5.5 `np.result_type` for all
/// 2,744 ordered triples in the oracle (and every binary pair).
///
/// Returns `None` for an empty slice. Note that the result is not defined as a
/// left- or right-fold of [`promote`]; NumPy resolves all inputs together
/// (integer inputs are individually checked for safe castability into the
/// chosen float/complex target).
pub fn result_type(dtypes: &[DType]) -> Option<DType> {
    if dtypes.is_empty() {
        return None;
    }
    if dtypes.iter().all(|&d| d == DType::Bool) {
        return Some(DType::Bool);
    }

    if dtypes.iter().any(|&d| d.is_complex()) {
        if dtypes.iter().all(|&d| can_cast_safe(d, DType::Complex64)) {
            return Some(DType::Complex64);
        }
        return Some(DType::Complex128);
    }

    if dtypes.iter().any(|&d| d.is_float()) {
        return Some(smallest_float_casting_all(dtypes));
    }

    let mut max_signed = 0u32;
    let mut max_unsigned = 0u32;
    for &d in dtypes {
        match d.kind() {
            Kind::SignedInteger => max_signed = max_signed.max(d.bits()),
            Kind::UnsignedInteger => max_unsigned = max_unsigned.max(d.bits()),
            Kind::Bool => {}
            _ => {}
        }
    }
    if max_signed == 0 && max_unsigned == 0 {
        return Some(DType::Bool);
    }
    if max_unsigned == 0 {
        return Some(signed_dtype_for_bits(max_signed));
    }
    if max_signed == 0 {
        return Some(unsigned_dtype_for_bits(max_unsigned));
    }
    let needed = max_signed.max(max_unsigned + 1);
    if needed <= 64 {
        Some(signed_dtype_for_bits(needed))
    } else {
        Some(DType::Float64)
    }
}

/// Convenience wrapper for `result_type(&[a, b, c])`.
pub fn promote3(a: DType, b: DType, c: DType) -> DType {
    match result_type(&[a, b, c]) {
        Some(dtype) => dtype,
        None => DType::Bool,
    }
}

/// Resolves the result dtype of combining strong dtype `dtype` with a weak
/// Python scalar, keyed only by the scalar's kind.
///
/// Matches all 252 `nep50.dtype_python_scalar_result_type` oracle records:
/// - Python `bool` preserves any dtype;
/// - Python `int` preserves non-bool dtypes and promotes `bool` to `int64`;
/// - Python `float` promotes bool/int/uint to `float64` and preserves float
///   and complex dtypes;
/// - Python `complex` promotes bool/int/uint/float64 to `complex128`, and
///   float16/float32/complex64 to `complex64` (extension outside the oracle's
///   252 records).
pub fn result_type_scalar_kind(dtype: DType, kind: WeakScalarKind) -> DType {
    match kind {
        WeakScalarKind::Bool => dtype,
        WeakScalarKind::Int => {
            if dtype == DType::Bool {
                DType::Int64
            } else {
                dtype
            }
        }
        WeakScalarKind::Float => match dtype.kind() {
            Kind::Bool | Kind::SignedInteger | Kind::UnsignedInteger => DType::Float64,
            Kind::Float | Kind::Complex => dtype,
        },
        WeakScalarKind::Complex => match dtype {
            DType::Float16 | DType::Float32 | DType::Complex64 => DType::Complex64,
            _ => DType::Complex128,
        },
    }
}

/// Resolves the result dtype of combining strong dtype `dtype` with a weak
/// Python scalar value (dtype-only, no range error).
pub fn result_type_scalar(dtype: DType, scalar: WeakScalar) -> DType {
    result_type_scalar_kind(dtype, scalar.kind())
}

/// Checks whether a weak scalar fits a target integer dtype under NEP 50.
///
/// Only `WeakScalar::Int` has a representability check; Python bool and float
/// scalars never trigger an integer-range error in the oracle (floats may
/// overflow to infinity during a cast with a RuntimeWarning instead).
pub fn check_weak_scalar_fits(dtype: DType, scalar: WeakScalar) -> Result<(), ConvertError> {
    if let WeakScalar::Int(value) = scalar {
        if let Some(info) = dtype.int_info() {
            if value < info.min || value > info.max {
                return Err(integer_out_of_range_error(dtype, value));
            }
        }
    }
    Ok(())
}

/// Resolves the loop dtype for `strong_dtype <op> weak_scalar`, including the
/// NEP 50 integer range check that raises `OverflowError` for out-of-range
/// Python integers (as recorded in `nep50.array_python_scalar_add` and
/// `nep50.scalar_expressions`).
pub fn resolve_binary_weak_dtype(dtype: DType, scalar: WeakScalar) -> Result<DType, ConvertError> {
    let result = result_type_scalar(dtype, scalar);
    check_weak_scalar_fits(result, scalar)?;
    Ok(result)
}

/// `np.min_scalar_type` for an integer value: smallest dtype that can hold it.
///
/// Positive values select the smallest unsigned dtype (`0` -> `uint8`, up to
/// `uint64`); negative values select the smallest signed dtype. Values outside
/// the range of all 14 supported dtypes (outside `i64::MIN..=u64::MAX`) fall
/// back to `float64`; NumPy would return `object` for those, which is out of
/// scope for this crate.
pub fn min_scalar_type_int(value: i128) -> DType {
    if value < 0 {
        if value >= i64::MIN as i128 {
            if value >= i8::MIN as i128 {
                DType::Int8
            } else if value >= i16::MIN as i128 {
                DType::Int16
            } else if value >= i32::MIN as i128 {
                DType::Int32
            } else {
                DType::Int64
            }
        } else {
            DType::Float64
        }
    } else if value <= u8::MAX as i128 {
        DType::UInt8
    } else if value <= u16::MAX as i128 {
        DType::UInt16
    } else if value <= u32::MAX as i128 {
        DType::UInt32
    } else if value <= u64::MAX as i128 {
        DType::UInt64
    } else {
        DType::Float64
    }
}

/// `np.min_scalar_type` for an unsigned integer value.
pub fn min_scalar_type_uint(value: u128) -> DType {
    if value <= u8::MAX as u128 {
        DType::UInt8
    } else if value <= u16::MAX as u128 {
        DType::UInt16
    } else if value <= u32::MAX as u128 {
        DType::UInt32
    } else if value <= u64::MAX as u128 {
        DType::UInt64
    } else {
        DType::Float64
    }
}

/// `np.min_scalar_type` for a floating-point value: smallest float dtype that
/// represents the value exactly (NaN is assigned `float16`, matching the rule
/// that any float dtype can hold NaN).
pub fn min_scalar_type_float(value: f64) -> DType {
    if value.is_nan() {
        return DType::Float16;
    }
    let half = Float16::from_f64(value);
    if half.to_f64() == value {
        return DType::Float16;
    }
    let single = value as f32;
    if single as f64 == value {
        return DType::Float32;
    }
    DType::Float64
}

/// `np.min_scalar_type` for a weak scalar value, matching all 23 oracle
/// records (Python bool/int/float and representative NumPy scalar values).
pub fn min_scalar_type(scalar: WeakScalar) -> DType {
    match scalar {
        WeakScalar::Bool(_) => DType::Bool,
        WeakScalar::Int(value) => min_scalar_type_int(value),
        WeakScalar::Float(value) => min_scalar_type_float(value),
        WeakScalar::Complex(value) => {
            let re_f32 = value.re as f32;
            let im_f32 = value.im as f32;
            if re_f32 as f64 == value.re && im_f32 as f64 == value.im {
                DType::Complex64
            } else {
                DType::Complex128
            }
        }
    }
}
