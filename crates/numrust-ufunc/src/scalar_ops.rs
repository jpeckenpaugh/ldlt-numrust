//! Dynamic-scalar arithmetic, comparison, and truthiness kernels used by the
//! typed ufunc/reduction front ends.

use core::cmp::Ordering;
use numrust_core::{cast_scalar, Complex, DType, Float16, Scalar};

use crate::error::UfuncError;
use crate::math::{
    abs_f32, abs_f64, f32_is_nan, f64_is_nan, floor_divide_f32, floor_divide_f64, pow_f32, pow_f64,
    remainder_f32, remainder_f64, sqrt_f32, sqrt_f64,
};

/// Sorting algorithm selector matching `numpy.sort(..., kind=...)`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SortKind {
    /// Stable sort (`kind="stable"`).
    Stable,
    /// Quicksort (`kind="quicksort"`). This crate uses the same stable
    /// insertion kernel as [`SortKind::Stable`], which matches all pinned
    /// oracle tie orders; see [`crate::sort`] for the documented caveat.
    Quicksort,
}

/// Internal comparison operator set.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum CompareOp {
    Equal,
    NotEqual,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
}

/// Internal arithmetic operator set.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum ArithOp {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Rem,
    Pow,
    BitAnd,
    BitOr,
    BitXor,
}

#[inline]
pub(crate) fn cast_to(value: Scalar, dtype: DType) -> Scalar {
    cast_scalar(value, dtype).value
}

#[inline]
pub(crate) fn scalar_is_nan(value: Scalar) -> bool {
    match value {
        Scalar::Float16(v) => v.is_nan(),
        Scalar::Float32(v) => f32_is_nan(v),
        Scalar::Float64(v) => f64_is_nan(v),
        Scalar::Complex64(v) => f32_is_nan(v.re) || f32_is_nan(v.im),
        Scalar::Complex128(v) => f64_is_nan(v.re) || f64_is_nan(v.im),
        _ => false,
    }
}

#[inline]
pub(crate) fn scalar_truthy(value: Scalar) -> bool {
    match value {
        Scalar::Bool(v) => v,
        Scalar::Int8(v) => v != 0,
        Scalar::Int16(v) => v != 0,
        Scalar::Int32(v) => v != 0,
        Scalar::Int64(v) => v != 0,
        Scalar::UInt8(v) => v != 0,
        Scalar::UInt16(v) => v != 0,
        Scalar::UInt32(v) => v != 0,
        Scalar::UInt64(v) => v != 0,
        Scalar::Float16(v) => v.to_f32() != 0.0,
        Scalar::Float32(v) => v != 0.0,
        Scalar::Float64(v) => v != 0.0,
        Scalar::Complex64(v) => v.re != 0.0 || v.im != 0.0,
        Scalar::Complex128(v) => v.re != 0.0 || v.im != 0.0,
    }
}

/// Exact same-dtype equality for `unique` grouping (NaN handling controlled by
/// the caller; `-0.0 == 0.0` is true here).
pub(crate) fn scalar_eq(a: Scalar, b: Scalar) -> bool {
    match (a, b) {
        (Scalar::Bool(x), Scalar::Bool(y)) => x == y,
        (Scalar::Int8(x), Scalar::Int8(y)) => x == y,
        (Scalar::Int16(x), Scalar::Int16(y)) => x == y,
        (Scalar::Int32(x), Scalar::Int32(y)) => x == y,
        (Scalar::Int64(x), Scalar::Int64(y)) => x == y,
        (Scalar::UInt8(x), Scalar::UInt8(y)) => x == y,
        (Scalar::UInt16(x), Scalar::UInt16(y)) => x == y,
        (Scalar::UInt32(x), Scalar::UInt32(y)) => x == y,
        (Scalar::UInt64(x), Scalar::UInt64(y)) => x == y,
        (Scalar::Float16(x), Scalar::Float16(y)) => x == y,
        (Scalar::Float32(x), Scalar::Float32(y)) => x == y,
        (Scalar::Float64(x), Scalar::Float64(y)) => x == y,
        (Scalar::Complex64(x), Scalar::Complex64(y)) => x.re == y.re && x.im == y.im,
        (Scalar::Complex128(x), Scalar::Complex128(y)) => x.re == y.re && x.im == y.im,
        _ => false,
    }
}

/// Equal for `unique`, including `NaN == NaN` when `equal_nan` is set.
pub(crate) fn scalar_unique_eq(a: Scalar, b: Scalar, equal_nan: bool) -> bool {
    if equal_nan && scalar_is_nan(a) && scalar_is_nan(b) {
        return true;
    }
    scalar_eq(a, b)
}

fn ordered_pair(a: Scalar, b: Scalar) -> Option<Ordering> {
    macro_rules! ord {
        ($x:expr, $y:expr) => {
            Some(if $x < $y {
                Ordering::Less
            } else if $x > $y {
                Ordering::Greater
            } else {
                Ordering::Equal
            })
        };
    }
    match (a, b) {
        (Scalar::Bool(x), Scalar::Bool(y)) => ord!(x, y),
        (Scalar::Int8(x), Scalar::Int8(y)) => ord!(x, y),
        (Scalar::Int16(x), Scalar::Int16(y)) => ord!(x, y),
        (Scalar::Int32(x), Scalar::Int32(y)) => ord!(x, y),
        (Scalar::Int64(x), Scalar::Int64(y)) => ord!(x, y),
        (Scalar::UInt8(x), Scalar::UInt8(y)) => ord!(x, y),
        (Scalar::UInt16(x), Scalar::UInt16(y)) => ord!(x, y),
        (Scalar::UInt32(x), Scalar::UInt32(y)) => ord!(x, y),
        (Scalar::UInt64(x), Scalar::UInt64(y)) => ord!(x, y),
        (Scalar::Float16(x), Scalar::Float16(y)) => x.to_f32().partial_cmp(&y.to_f32()),
        (Scalar::Float32(x), Scalar::Float32(y)) => x.partial_cmp(&y),
        (Scalar::Float64(x), Scalar::Float64(y)) => x.partial_cmp(&y),
        _ => None,
    }
}

#[inline]
pub(crate) fn scalar_less(a: Scalar, b: Scalar) -> bool {
    ordered_pair(a, b) == Some(Ordering::Less)
}

#[inline]
pub(crate) fn scalar_greater(a: Scalar, b: Scalar) -> bool {
    ordered_pair(a, b) == Some(Ordering::Greater)
}

/// Total order used by sorting/unique: NaN sorts to the end, `-0.0 == 0.0`.
pub(crate) fn scalar_sort_cmp(a: Scalar, b: Scalar) -> Ordering {
    match (a, b) {
        (Scalar::Complex64(x), Scalar::Complex64(y)) => {
            let re = if f32_is_nan(x.re) && f32_is_nan(y.re) {
                Ordering::Equal
            } else if f32_is_nan(x.re) {
                Ordering::Greater
            } else if f32_is_nan(y.re) {
                Ordering::Less
            } else {
                x.re.partial_cmp(&y.re).unwrap_or(Ordering::Equal)
            };
            if re != Ordering::Equal {
                re
            } else if f32_is_nan(x.im) && f32_is_nan(y.im) {
                Ordering::Equal
            } else if f32_is_nan(x.im) {
                Ordering::Greater
            } else if f32_is_nan(y.im) {
                Ordering::Less
            } else {
                x.im.partial_cmp(&y.im).unwrap_or(Ordering::Equal)
            }
        }
        (Scalar::Complex128(x), Scalar::Complex128(y)) => {
            let re = if f64_is_nan(x.re) && f64_is_nan(y.re) {
                Ordering::Equal
            } else if f64_is_nan(x.re) {
                Ordering::Greater
            } else if f64_is_nan(y.re) {
                Ordering::Less
            } else {
                x.re.partial_cmp(&y.re).unwrap_or(Ordering::Equal)
            };
            if re != Ordering::Equal {
                re
            } else if f64_is_nan(x.im) && f64_is_nan(y.im) {
                Ordering::Equal
            } else if f64_is_nan(x.im) {
                Ordering::Greater
            } else if f64_is_nan(y.im) {
                Ordering::Less
            } else {
                x.im.partial_cmp(&y.im).unwrap_or(Ordering::Equal)
            }
        }
        _ => {
            let an = scalar_is_nan(a);
            let bn = scalar_is_nan(b);
            if an && bn {
                Ordering::Equal
            } else if an {
                Ordering::Greater
            } else if bn {
                Ordering::Less
            } else {
                ordered_pair(a, b).unwrap_or(Ordering::Equal)
            }
        }
    }
}

pub(crate) fn scalar_zero(ty: DType) -> Scalar {
    match ty {
        DType::Bool => Scalar::Bool(false),
        DType::Int8 => Scalar::Int8(0),
        DType::Int16 => Scalar::Int16(0),
        DType::Int32 => Scalar::Int32(0),
        DType::Int64 => Scalar::Int64(0),
        DType::UInt8 => Scalar::UInt8(0),
        DType::UInt16 => Scalar::UInt16(0),
        DType::UInt32 => Scalar::UInt32(0),
        DType::UInt64 => Scalar::UInt64(0),
        DType::Float16 => Scalar::Float16(Float16::ZERO),
        DType::Float32 => Scalar::Float32(0.0),
        DType::Float64 => Scalar::Float64(0.0),
        DType::Complex64 => Scalar::Complex64(Complex::new(0.0, 0.0)),
        DType::Complex128 => Scalar::Complex128(Complex::new(0.0, 0.0)),
    }
}

pub(crate) fn scalar_one(ty: DType) -> Scalar {
    match ty {
        DType::Bool => Scalar::Bool(true),
        DType::Int8 => Scalar::Int8(1),
        DType::Int16 => Scalar::Int16(1),
        DType::Int32 => Scalar::Int32(1),
        DType::Int64 => Scalar::Int64(1),
        DType::UInt8 => Scalar::UInt8(1),
        DType::UInt16 => Scalar::UInt16(1),
        DType::UInt32 => Scalar::UInt32(1),
        DType::UInt64 => Scalar::UInt64(1),
        DType::Float16 => Scalar::Float16(Float16::ONE),
        DType::Float32 => Scalar::Float32(1.0),
        DType::Float64 => Scalar::Float64(1.0),
        DType::Complex64 => Scalar::Complex64(Complex::new(1.0, 0.0)),
        DType::Complex128 => Scalar::Complex128(Complex::new(1.0, 0.0)),
    }
}

macro_rules! signed_int_arith {
    ($variant:ident, $ty:ty, $a:expr, $b:expr, $op:expr) => {{
        let (x, y): ($ty, $ty) = match ($a, $b) {
            (Scalar::$variant(x), Scalar::$variant(y)) => (x, y),
            _ => unreachable!("caller casts both operands to the loop dtype"),
        };
        let v: $ty = match $op {
            ArithOp::Add => x.wrapping_add(y),
            ArithOp::Sub => x.wrapping_sub(y),
            ArithOp::Mul => x.wrapping_mul(y),
            ArithOp::FloorDiv => {
                if y == 0 {
                    0
                } else if y == -1 {
                    x.wrapping_neg()
                } else {
                    let mut q = x / y;
                    let r = x % y;
                    if r != 0 && ((r < 0) != (y < 0)) {
                        q -= 1;
                    }
                    q
                }
            }
            ArithOp::Rem => {
                if y == 0 || y == -1 {
                    0
                } else {
                    let r = x % y;
                    if r != 0 && ((r < 0) != (y < 0)) {
                        r + y
                    } else {
                        r
                    }
                }
            }
            ArithOp::Pow => {
                if y < 0 {
                    return Err(UfuncError::NegativeIntegerPower);
                }
                let mut n = y as u64;
                let mut result: $ty = 1;
                let mut base = x;
                while n > 0 {
                    if (n & 1) == 1 {
                        result = result.wrapping_mul(base);
                    }
                    n >>= 1;
                    if n > 0 {
                        base = base.wrapping_mul(base);
                    }
                }
                result
            }
            ArithOp::BitAnd => x & y,
            ArithOp::BitOr => x | y,
            ArithOp::BitXor => x ^ y,
            ArithOp::Div => unreachable!("integer true divide casts to floating dtype first"),
        };
        Ok(Scalar::$variant(v))
    }};
}

macro_rules! unsigned_int_arith {
    ($variant:ident, $ty:ty, $a:expr, $b:expr, $op:expr) => {{
        let (x, y): ($ty, $ty) = match ($a, $b) {
            (Scalar::$variant(x), Scalar::$variant(y)) => (x, y),
            _ => unreachable!("caller casts both operands to the loop dtype"),
        };
        let v: $ty = match $op {
            ArithOp::Add => x.wrapping_add(y),
            ArithOp::Sub => x.wrapping_sub(y),
            ArithOp::Mul => x.wrapping_mul(y),
            ArithOp::FloorDiv => {
                if y == 0 {
                    0
                } else {
                    x / y
                }
            }
            ArithOp::Rem => {
                if y == 0 {
                    0
                } else {
                    x % y
                }
            }
            ArithOp::Pow => {
                let mut n = y as u64;
                let mut result: $ty = 1;
                let mut base = x;
                while n > 0 {
                    if (n & 1) == 1 {
                        result = result.wrapping_mul(base);
                    }
                    n >>= 1;
                    if n > 0 {
                        base = base.wrapping_mul(base);
                    }
                }
                result
            }
            ArithOp::BitAnd => x & y,
            ArithOp::BitOr => x | y,
            ArithOp::BitXor => x ^ y,
            ArithOp::Div => unreachable!("integer true divide casts to floating dtype first"),
        };
        Ok(Scalar::$variant(v))
    }};
}

/// Applies an arithmetic/bitwise operator to two values already cast to the
/// same computation dtype `ty`.
pub(crate) fn scalar_arith(
    op: ArithOp,
    a: Scalar,
    b: Scalar,
    ty: DType,
) -> Result<Scalar, UfuncError> {
    match ty {
        DType::Bool => {
            let (x, y) = match (a, b) {
                (Scalar::Bool(x), Scalar::Bool(y)) => (x, y),
                _ => unreachable!("caller casts both operands to Bool"),
            };
            let v = match op {
                ArithOp::Add | ArithOp::BitOr => x || y,
                ArithOp::Mul | ArithOp::BitAnd => x && y,
                ArithOp::BitXor => x ^ y,
                ArithOp::Sub => return Err(UfuncError::BoolSubtract),
                ArithOp::FloorDiv | ArithOp::Rem | ArithOp::Pow | ArithOp::Div => {
                    unreachable!("bool arithmetic is resolved before kernel")
                }
            };
            Ok(Scalar::Bool(v))
        }
        DType::Int8 => signed_int_arith!(Int8, i8, a, b, op),
        DType::Int16 => signed_int_arith!(Int16, i16, a, b, op),
        DType::Int32 => signed_int_arith!(Int32, i32, a, b, op),
        DType::Int64 => signed_int_arith!(Int64, i64, a, b, op),
        DType::UInt8 => unsigned_int_arith!(UInt8, u8, a, b, op),
        DType::UInt16 => unsigned_int_arith!(UInt16, u16, a, b, op),
        DType::UInt32 => unsigned_int_arith!(UInt32, u32, a, b, op),
        DType::UInt64 => unsigned_int_arith!(UInt64, u64, a, b, op),
        DType::Float16 => {
            let (x, y) = match (a, b) {
                (Scalar::Float16(x), Scalar::Float16(y)) => (x.to_f32(), y.to_f32()),
                _ => unreachable!("caller casts both operands to Float16"),
            };
            let v = match op {
                ArithOp::Add => x + y,
                ArithOp::Sub => x - y,
                ArithOp::Mul => x * y,
                ArithOp::Div => x / y,
                ArithOp::FloorDiv => floor_divide_f32(x, y),
                ArithOp::Rem => remainder_f32(x, y),
                ArithOp::Pow => pow_f32(x, y),
                ArithOp::BitAnd | ArithOp::BitOr | ArithOp::BitXor => {
                    return Err(UfuncError::UfuncNotSupported { name: "bitwise" })
                }
            };
            Ok(Scalar::Float16(Float16::from_f32(v)))
        }
        DType::Float32 => {
            let (x, y) = match (a, b) {
                (Scalar::Float32(x), Scalar::Float32(y)) => (x, y),
                _ => unreachable!("caller casts both operands to Float32"),
            };
            let v = match op {
                ArithOp::Add => x + y,
                ArithOp::Sub => x - y,
                ArithOp::Mul => x * y,
                ArithOp::Div => x / y,
                ArithOp::FloorDiv => floor_divide_f32(x, y),
                ArithOp::Rem => remainder_f32(x, y),
                ArithOp::Pow => pow_f32(x, y),
                ArithOp::BitAnd | ArithOp::BitOr | ArithOp::BitXor => {
                    return Err(UfuncError::UfuncNotSupported { name: "bitwise" })
                }
            };
            Ok(Scalar::Float32(v))
        }
        DType::Float64 => {
            let (x, y) = match (a, b) {
                (Scalar::Float64(x), Scalar::Float64(y)) => (x, y),
                _ => unreachable!("caller casts both operands to Float64"),
            };
            let v = match op {
                ArithOp::Add => x + y,
                ArithOp::Sub => x - y,
                ArithOp::Mul => x * y,
                ArithOp::Div => x / y,
                ArithOp::FloorDiv => floor_divide_f64(x, y),
                ArithOp::Rem => remainder_f64(x, y),
                ArithOp::Pow => pow_f64(x, y),
                ArithOp::BitAnd | ArithOp::BitOr | ArithOp::BitXor => {
                    return Err(UfuncError::UfuncNotSupported { name: "bitwise" })
                }
            };
            Ok(Scalar::Float64(v))
        }
        DType::Complex64 => {
            let (x, y) = match (a, b) {
                (Scalar::Complex64(x), Scalar::Complex64(y)) => (x, y),
                _ => unreachable!("caller casts both operands to Complex64"),
            };
            let v = match op {
                ArithOp::Add => x + y,
                ArithOp::Sub => x - y,
                ArithOp::Mul => x * y,
                ArithOp::Div => x / y,
                ArithOp::FloorDiv | ArithOp::Rem | ArithOp::Pow => {
                    return Err(UfuncError::UfuncNotSupported {
                        name: "complex arithmetic",
                    })
                }
                ArithOp::BitAnd | ArithOp::BitOr | ArithOp::BitXor => {
                    return Err(UfuncError::UfuncNotSupported { name: "bitwise" })
                }
            };
            Ok(Scalar::Complex64(v))
        }
        DType::Complex128 => {
            let (x, y) = match (a, b) {
                (Scalar::Complex128(x), Scalar::Complex128(y)) => (x, y),
                _ => unreachable!("caller casts both operands to Complex128"),
            };
            let v = match op {
                ArithOp::Add => x + y,
                ArithOp::Sub => x - y,
                ArithOp::Mul => x * y,
                ArithOp::Div => x / y,
                ArithOp::FloorDiv | ArithOp::Rem | ArithOp::Pow => {
                    return Err(UfuncError::UfuncNotSupported {
                        name: "complex arithmetic",
                    })
                }
                ArithOp::BitAnd | ArithOp::BitOr | ArithOp::BitXor => {
                    return Err(UfuncError::UfuncNotSupported { name: "bitwise" })
                }
            };
            Ok(Scalar::Complex128(v))
        }
    }
}

/// Unary `negative` in the input dtype.
pub(crate) fn scalar_neg(value: Scalar) -> Result<Scalar, UfuncError> {
    Ok(match value {
        Scalar::Bool(_) => return Err(UfuncError::BoolNegative),
        Scalar::Int8(v) => Scalar::Int8(v.wrapping_neg()),
        Scalar::Int16(v) => Scalar::Int16(v.wrapping_neg()),
        Scalar::Int32(v) => Scalar::Int32(v.wrapping_neg()),
        Scalar::Int64(v) => Scalar::Int64(v.wrapping_neg()),
        Scalar::UInt8(v) => Scalar::UInt8(v.wrapping_neg()),
        Scalar::UInt16(v) => Scalar::UInt16(v.wrapping_neg()),
        Scalar::UInt32(v) => Scalar::UInt32(v.wrapping_neg()),
        Scalar::UInt64(v) => Scalar::UInt64(v.wrapping_neg()),
        Scalar::Float16(v) => Scalar::Float16(Float16::from_f32(-v.to_f32())),
        Scalar::Float32(v) => Scalar::Float32(-v),
        Scalar::Float64(v) => Scalar::Float64(-v),
        Scalar::Complex64(v) => Scalar::Complex64(-v),
        Scalar::Complex128(v) => Scalar::Complex128(-v),
    })
}

/// Unary `absolute` in the result dtype (complex magnitudes return real).
pub(crate) fn scalar_abs(value: Scalar) -> Scalar {
    match value {
        Scalar::Bool(v) => Scalar::Bool(v),
        Scalar::Int8(v) => Scalar::Int8(v.wrapping_abs()),
        Scalar::Int16(v) => Scalar::Int16(v.wrapping_abs()),
        Scalar::Int32(v) => Scalar::Int32(v.wrapping_abs()),
        Scalar::Int64(v) => Scalar::Int64(v.wrapping_abs()),
        Scalar::UInt8(v) => Scalar::UInt8(v),
        Scalar::UInt16(v) => Scalar::UInt16(v),
        Scalar::UInt32(v) => Scalar::UInt32(v),
        Scalar::UInt64(v) => Scalar::UInt64(v),
        Scalar::Float16(v) => Scalar::Float16(Float16::from_f32(abs_f32(v.to_f32()))),
        Scalar::Float32(v) => Scalar::Float32(abs_f32(v)),
        Scalar::Float64(v) => Scalar::Float64(abs_f64(v)),
        Scalar::Complex64(v) => {
            let re = v.re;
            let im = v.im;
            Scalar::Float32(sqrt_f32(re * re + im * im))
        }
        Scalar::Complex128(v) => {
            let re = v.re;
            let im = v.im;
            Scalar::Float64(sqrt_f64(re * re + im * im))
        }
    }
}

/// Unary bitwise `invert`; floats are rejected before calling.
pub(crate) fn scalar_invert(value: Scalar) -> Scalar {
    match value {
        Scalar::Bool(v) => Scalar::Bool(!v),
        Scalar::Int8(v) => Scalar::Int8(!v),
        Scalar::Int16(v) => Scalar::Int16(!v),
        Scalar::Int32(v) => Scalar::Int32(!v),
        Scalar::Int64(v) => Scalar::Int64(!v),
        Scalar::UInt8(v) => Scalar::UInt8(!v),
        Scalar::UInt16(v) => Scalar::UInt16(!v),
        Scalar::UInt32(v) => Scalar::UInt32(!v),
        Scalar::UInt64(v) => Scalar::UInt64(!v),
        other => other,
    }
}

/// `equal`/`not_equal`/ordering comparison on two same-dtype values.
pub(crate) fn scalar_compare(op: CompareOp, a: Scalar, b: Scalar) -> bool {
    if let (Scalar::Complex64(x), Scalar::Complex64(y)) = (a, b) {
        return match op {
            CompareOp::Equal => x.re == y.re && x.im == y.im,
            CompareOp::NotEqual => !(x.re == y.re && x.im == y.im),
            _ => false,
        };
    }
    if let (Scalar::Complex128(x), Scalar::Complex128(y)) = (a, b) {
        return match op {
            CompareOp::Equal => x.re == y.re && x.im == y.im,
            CompareOp::NotEqual => !(x.re == y.re && x.im == y.im),
            _ => false,
        };
    }
    match op {
        CompareOp::Equal => scalar_eq(a, b),
        CompareOp::NotEqual => {
            if scalar_is_nan(a) || scalar_is_nan(b) {
                true
            } else {
                !scalar_eq(a, b)
            }
        }
        CompareOp::Less => scalar_less(a, b),
        CompareOp::LessEqual => {
            scalar_less(a, b) || (!scalar_is_nan(a) && !scalar_is_nan(b) && scalar_eq(a, b))
        }
        CompareOp::Greater => scalar_greater(a, b),
        CompareOp::GreaterEqual => {
            scalar_greater(a, b) || (!scalar_is_nan(a) && !scalar_is_nan(b) && scalar_eq(a, b))
        }
    }
}
