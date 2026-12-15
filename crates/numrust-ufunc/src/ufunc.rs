//! Broadcasting unary/binary ufunc engine with NumPy 2.5.5 loop selection.

use numrust_array::{ArrayView, ArrayViewMut, Shape};
use numrust_core::{promote, DType, Kind, NumPyScalar, Scalar};

use crate::error::UfuncError;
use crate::scalar_ops::{
    cast_to, scalar_abs, scalar_arith, scalar_compare, scalar_invert, scalar_neg, scalar_truthy,
    ArithOp, CompareOp,
};

/// Binary ufunc selector.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Subtract,
    Multiply,
    TrueDivide,
    FloorDivide,
    Remainder,
    Power,
    Equal,
    NotEqual,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    BitwiseAnd,
    BitwiseOr,
    BitwiseXor,
    LogicalAnd,
    LogicalOr,
}

impl BinaryOp {
    /// Canonical NumPy ufunc name.
    pub const fn name(self) -> &'static str {
        match self {
            BinaryOp::Add => "add",
            BinaryOp::Subtract => "subtract",
            BinaryOp::Multiply => "multiply",
            BinaryOp::TrueDivide => "true_divide",
            BinaryOp::FloorDivide => "floor_divide",
            BinaryOp::Remainder => "remainder",
            BinaryOp::Power => "power",
            BinaryOp::Equal => "equal",
            BinaryOp::NotEqual => "not_equal",
            BinaryOp::Less => "less",
            BinaryOp::LessEqual => "less_equal",
            BinaryOp::Greater => "greater",
            BinaryOp::GreaterEqual => "greater_equal",
            BinaryOp::BitwiseAnd => "bitwise_and",
            BinaryOp::BitwiseOr => "bitwise_or",
            BinaryOp::BitwiseXor => "bitwise_xor",
            BinaryOp::LogicalAnd => "logical_and",
            BinaryOp::LogicalOr => "logical_or",
        }
    }

    const fn arith_op(self) -> Option<ArithOp> {
        match self {
            BinaryOp::Add => Some(ArithOp::Add),
            BinaryOp::Subtract => Some(ArithOp::Sub),
            BinaryOp::Multiply => Some(ArithOp::Mul),
            BinaryOp::TrueDivide => Some(ArithOp::Div),
            BinaryOp::FloorDivide => Some(ArithOp::FloorDiv),
            BinaryOp::Remainder => Some(ArithOp::Rem),
            BinaryOp::Power => Some(ArithOp::Pow),
            BinaryOp::BitwiseAnd => Some(ArithOp::BitAnd),
            BinaryOp::BitwiseOr => Some(ArithOp::BitOr),
            BinaryOp::BitwiseXor => Some(ArithOp::BitXor),
            _ => None,
        }
    }

    const fn compare_op(self) -> Option<CompareOp> {
        match self {
            BinaryOp::Equal => Some(CompareOp::Equal),
            BinaryOp::NotEqual => Some(CompareOp::NotEqual),
            BinaryOp::Less => Some(CompareOp::Less),
            BinaryOp::LessEqual => Some(CompareOp::LessEqual),
            BinaryOp::Greater => Some(CompareOp::Greater),
            BinaryOp::GreaterEqual => Some(CompareOp::GreaterEqual),
            _ => None,
        }
    }
}

/// Unary ufunc selector.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    Negative,
    Absolute,
    Invert,
    LogicalNot,
}

impl UnaryOp {
    /// Canonical NumPy ufunc name (as used in `negative`/`absolute`/`invert`
    /// error messages).
    pub const fn name(self) -> &'static str {
        match self {
            UnaryOp::Negative => "negative",
            UnaryOp::Absolute => "absolute",
            UnaryOp::Invert => "invert",
            UnaryOp::LogicalNot => "logical_not",
        }
    }
}

fn resolve_binary(op: BinaryOp, a: DType, b: DType) -> Result<(DType, DType), UfuncError> {
    let is_bool = matches!((a, b), (DType::Bool, DType::Bool));
    match op {
        BinaryOp::Subtract => {
            if is_bool {
                return Err(UfuncError::BoolSubtract);
            }
            let p = promote(a, b);
            Ok((p, p))
        }
        BinaryOp::Add | BinaryOp::Multiply => {
            let p = promote(a, b);
            Ok((p, p))
        }
        BinaryOp::TrueDivide => {
            let p = promote(a, b);
            let r = if matches!(p.kind(), Kind::Float | Kind::Complex) {
                p
            } else {
                DType::Float64
            };
            Ok((r, r))
        }
        BinaryOp::FloorDivide | BinaryOp::Remainder | BinaryOp::Power => {
            if a.is_complex() || b.is_complex() {
                return Err(UfuncError::UfuncNotSupported { name: op.name() });
            }
            let p = if is_bool { DType::Int8 } else { promote(a, b) };
            Ok((p, p))
        }
        BinaryOp::Equal | BinaryOp::NotEqual => {
            let p = promote(a, b);
            Ok((p, DType::Bool))
        }
        BinaryOp::Less | BinaryOp::LessEqual | BinaryOp::Greater | BinaryOp::GreaterEqual => {
            if a.is_complex() || b.is_complex() {
                return Err(UfuncError::UfuncNotSupported { name: op.name() });
            }
            let p = promote(a, b);
            Ok((p, DType::Bool))
        }
        BinaryOp::BitwiseAnd | BinaryOp::BitwiseOr | BinaryOp::BitwiseXor => {
            if !matches!(
                a.kind(),
                Kind::Bool | Kind::SignedInteger | Kind::UnsignedInteger
            ) || !matches!(
                b.kind(),
                Kind::Bool | Kind::SignedInteger | Kind::UnsignedInteger
            ) {
                return Err(UfuncError::UfuncNotSupported { name: op.name() });
            }
            let p = promote(a, b);
            Ok((p, p))
        }
        BinaryOp::LogicalAnd | BinaryOp::LogicalOr => {
            let p = promote(a, b);
            Ok((p, DType::Bool))
        }
    }
}

fn resolve_unary(op: UnaryOp, a: DType) -> Result<DType, UfuncError> {
    match op {
        UnaryOp::Negative => {
            if a == DType::Bool {
                Err(UfuncError::BoolNegative)
            } else {
                Ok(a)
            }
        }
        UnaryOp::Absolute => Ok(match a {
            DType::Complex64 => DType::Float32,
            DType::Complex128 => DType::Float64,
            other => other,
        }),
        UnaryOp::Invert => {
            if matches!(a.kind(), Kind::Float | Kind::Complex) {
                Err(UfuncError::UfuncNotSupported { name: "invert" })
            } else {
                Ok(a)
            }
        }
        UnaryOp::LogicalNot => Ok(DType::Bool),
    }
}

fn broadcast_pair(a: &Shape, b: &Shape) -> Result<Shape, UfuncError> {
    numrust_array::broadcast_shapes(&[a.as_slice(), b.as_slice()]).map_err(|_| {
        UfuncError::BroadcastMismatch {
            shape_a: *a,
            shape_b: *b,
        }
    })
}

fn ensure_output<O: NumPyScalar>(
    out: &ArrayViewMut<'_, O>,
    expected_dtype: DType,
    expected_shape: &Shape,
) -> Result<(), UfuncError> {
    if O::DTYPE != expected_dtype {
        return Err(UfuncError::OutputDtypeMismatch {
            expected: expected_dtype,
            got: O::DTYPE,
        });
    }
    if out.shape() != expected_shape {
        return Err(UfuncError::OutputShapeMismatch {
            expected: *expected_shape,
            got: *out.shape(),
        });
    }
    Ok(())
}

fn broadcast_offset<T>(src: &ArrayView<'_, T>, out_shape: &Shape, out_flat: usize) -> usize {
    let src_shape = src.shape();
    let out_ndim = out_shape.ndim();
    let src_ndim = src_shape.ndim();
    let lead = out_ndim - src_ndim;
    let mut rem = out_flat;
    let mut off = src.offset();
    let dims = out_shape.as_slice();
    let src_dims = src_shape.as_slice();
    let strides = src.strides().as_slice();
    for out_axis in (0..out_ndim).rev() {
        let dim = dims[out_axis];
        let idx = if dim == 0 { 0 } else { rem % dim };
        rem /= dim.max(1);
        if out_axis >= lead {
            let src_axis = out_axis - lead;
            if src_dims[src_axis] != 1 {
                off += (idx as isize) * strides[src_axis];
            }
        }
    }
    usize::try_from(off).unwrap_or(usize::MAX)
}

fn read_broadcast<T: NumPyScalar>(
    src: &ArrayView<'_, T>,
    out_shape: &Shape,
    out_flat: usize,
) -> Scalar {
    let off = broadcast_offset(src, out_shape, out_flat);
    src.data()
        .get(off)
        .copied()
        .unwrap_or(src.data()[0])
        .to_scalar()
}

/// Applies a binary ufunc with NumPy broadcasting to caller-provided output.
///
/// Returns the broadcast result shape. The output dtype must equal the NumPy
/// 2.5.5 loop result dtype for the operand dtypes, and the output shape must
/// equal the broadcast shape; arbitrary strides (including zero-stride
/// broadcast views and negative strides) are supported.
pub fn binary<A, B, O>(
    op: BinaryOp,
    a: ArrayView<'_, A>,
    b: ArrayView<'_, B>,
    mut out: ArrayViewMut<'_, O>,
) -> Result<Shape, UfuncError>
where
    A: NumPyScalar,
    B: NumPyScalar,
    O: NumPyScalar,
{
    let (compute, result_dtype) = resolve_binary(op, A::DTYPE, B::DTYPE)?;
    let shape = broadcast_pair(a.shape(), b.shape())?;
    ensure_output(&out, result_dtype, &shape)?;
    let total = shape.size();
    let arith = op.arith_op();
    let cmp = op.compare_op();
    for flat in 0..total {
        let left = read_broadcast(&a, &shape, flat);
        let right = read_broadcast(&b, &shape, flat);
        let result = if let Some(cmp_op) = cmp {
            if matches!(A::DTYPE, DType::Complex64 | DType::Complex128)
                && matches!(
                    op,
                    BinaryOp::Less
                        | BinaryOp::LessEqual
                        | BinaryOp::Greater
                        | BinaryOp::GreaterEqual
                )
            {
                return Err(UfuncError::UfuncNotSupported { name: op.name() });
            }
            Scalar::Bool(scalar_compare(
                cmp_op,
                cast_to(left, compute),
                cast_to(right, compute),
            ))
        } else if matches!(op, BinaryOp::LogicalAnd | BinaryOp::LogicalOr) {
            let v = match op {
                BinaryOp::LogicalAnd => scalar_truthy(left) && scalar_truthy(right),
                _ => scalar_truthy(left) || scalar_truthy(right),
            };
            Scalar::Bool(v)
        } else if let Some(arith_op) = arith {
            let left = cast_to(left, compute);
            let right = cast_to(right, compute);
            scalar_arith(arith_op, left, right, compute)?
        } else {
            return Err(UfuncError::UfuncNotSupported { name: op.name() });
        };
        let converted = O::from_scalar(result).map_err(|_| UfuncError::OutputDtypeMismatch {
            expected: result_dtype,
            got: O::DTYPE,
        })?;
        if let Some(slot) = out.get_flat_mut(flat) {
            *slot = converted;
        }
    }
    Ok(shape)
}

/// Applies a unary ufunc to caller-provided output with exact shape/dtype
/// validation.
pub fn unary<T, O>(
    op: UnaryOp,
    a: ArrayView<'_, T>,
    mut out: ArrayViewMut<'_, O>,
) -> Result<Shape, UfuncError>
where
    T: NumPyScalar,
    O: NumPyScalar,
{
    let result_dtype = resolve_unary(op, T::DTYPE)?;
    let shape = *a.shape();
    ensure_output(&out, result_dtype, &shape)?;
    for flat in 0..shape.size() {
        let value = a.get_flat(flat).copied().unwrap_or(a.data()[0]).to_scalar();
        let result = match op {
            UnaryOp::Negative => scalar_neg(value)?,
            UnaryOp::Absolute => scalar_abs(value),
            UnaryOp::Invert => scalar_invert(value),
            UnaryOp::LogicalNot => Scalar::Bool(!scalar_truthy(value)),
        };
        let converted = O::from_scalar(result).map_err(|_| UfuncError::OutputDtypeMismatch {
            expected: result_dtype,
            got: O::DTYPE,
        })?;
        if let Some(slot) = out.get_flat_mut(flat) {
            *slot = converted;
        }
    }
    Ok(shape)
}

macro_rules! binary_wrapper {
    ($fn_name:ident, $op:ident) => {
        /// Applies the NumPy `$fn_name` ufunc with broadcasting.
        pub fn $fn_name<A, B, O>(
            a: ArrayView<'_, A>,
            b: ArrayView<'_, B>,
            out: ArrayViewMut<'_, O>,
        ) -> Result<Shape, UfuncError>
        where
            A: NumPyScalar,
            B: NumPyScalar,
            O: NumPyScalar,
        {
            binary(BinaryOp::$op, a, b, out)
        }
    };
}

binary_wrapper!(add, Add);
binary_wrapper!(subtract, Subtract);
binary_wrapper!(multiply, Multiply);
binary_wrapper!(true_divide, TrueDivide);
binary_wrapper!(floor_divide, FloorDivide);
binary_wrapper!(remainder, Remainder);
binary_wrapper!(power, Power);
binary_wrapper!(equal, Equal);
binary_wrapper!(not_equal, NotEqual);
binary_wrapper!(less, Less);
binary_wrapper!(less_equal, LessEqual);
binary_wrapper!(greater, Greater);
binary_wrapper!(greater_equal, GreaterEqual);
binary_wrapper!(bitwise_and, BitwiseAnd);
binary_wrapper!(bitwise_or, BitwiseOr);
binary_wrapper!(bitwise_xor, BitwiseXor);
binary_wrapper!(logical_and, LogicalAnd);
binary_wrapper!(logical_or, LogicalOr);

macro_rules! unary_wrapper {
    ($fn_name:ident, $op:ident) => {
        /// Applies the NumPy `$fn_name` ufunc.
        pub fn $fn_name<T, O>(
            a: ArrayView<'_, T>,
            out: ArrayViewMut<'_, O>,
        ) -> Result<Shape, UfuncError>
        where
            T: NumPyScalar,
            O: NumPyScalar,
        {
            unary(UnaryOp::$op, a, out)
        }
    };
}

unary_wrapper!(negative, Negative);
unary_wrapper!(absolute, Absolute);
unary_wrapper!(invert, Invert);
unary_wrapper!(logical_not, LogicalNot);
