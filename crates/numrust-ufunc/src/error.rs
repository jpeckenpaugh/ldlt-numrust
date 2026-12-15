//! Error contracts with NumPy 2.5.5-compatible exception types and messages.
//!
//! NumPy references:
//! - `numpy/_core/src/umath/ufunc_object.c` (broadcast mismatch formatting)
//! - `numpy/_core/src/umath/ufunc_type_resolution.c` (unsupported loop message)
//! - `numpy/_core/_methods.py` / `fromnumeric.py` (empty reduction messages)
//! - `numpy/_core/shape_base.py` (concatenate/stack errors)
//! - `numpy/_core/src/multiarray/mapping.c` (`AxisError` formatting)

use core::fmt;
use numrust_array::{ArrayError, Shape};
use numrust_core::DType;

/// Errors produced by ufuncs, reductions, sorting, `unique`, and
/// `concatenate`/`stack`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum UfuncError {
    /// Binary operands could not be broadcast together. Display matches
    /// NumPy's `operands could not be broadcast together with shapes ... `
    /// (including the trailing space and comma-free shape formatting).
    BroadcastMismatch {
        /// Shape of the first operand.
        shape_a: Shape,
        /// Shape of the second operand.
        shape_b: Shape,
    },
    /// `bool` does not support `subtract` in NumPy.
    BoolSubtract,
    /// `bool` does not support unary `negative` in NumPy.
    BoolNegative,
    /// A ufunc has no loop matching the input dtypes (for example bitwise
    /// ops on floats or `invert` on floats).
    UfuncNotSupported {
        /// NumPy ufunc name (without quotes), e.g. `"bitwise_and"`.
        name: &'static str,
    },
    /// Integers cannot be raised to negative integer powers.
    NegativeIntegerPower,
    /// The caller-provided output dtype does not equal the NumPy result dtype.
    OutputDtypeMismatch {
        /// Required NumPy result dtype.
        expected: DType,
        /// Caller-provided output dtype.
        got: DType,
    },
    /// The caller-provided output shape does not equal the NumPy result shape.
    OutputShapeMismatch {
        /// Required NumPy result shape.
        expected: Shape,
        /// Caller-provided output shape.
        got: Shape,
    },
    /// A caller-provided output/scratch slice is shorter than required.
    BufferTooSmall {
        /// Minimum required number of elements.
        needed: usize,
        /// Provided length.
        actual: usize,
    },
    /// Axis outside `[-ndim, ndim)`.
    AxisOutOfBounds {
        /// Original axis argument.
        axis: isize,
        /// Rank of the array the axis applies to.
        ndim: usize,
    },
    /// Duplicate axis in a reduction axis tuple.
    DuplicateAxis,
    /// `argmin`/`argmax` reject tuple axes.
    TupleAxisNotSupported,
    /// `min` of an empty reduction with no identity.
    EmptyMinimum,
    /// `max` of an empty reduction with no identity.
    EmptyMaximum,
    /// `argmin` of an empty reduction sequence.
    EmptyArgMin,
    /// `argmax` of an empty reduction sequence.
    EmptyArgMax,
    /// A reduction is not defined for the requested dtype in this crate.
    UnsupportedReduction {
        /// NumPy function name.
        func: &'static str,
        /// Dtype that is unsupported.
        dtype: DType,
    },
    /// `concatenate([])`.
    ConcatEmpty,
    /// `stack([])`.
    StackEmpty,
    /// `concatenate` inputs differ in a non-concatenation dimension.
    ConcatDimMismatch {
        /// The mismatching dimension index.
        dim: usize,
        /// Earlier operand index.
        idx_a: usize,
        /// Size in the earlier operand.
        size_a: usize,
        /// Later operand index.
        idx_b: usize,
        /// Size in the later operand.
        size_b: usize,
    },
    /// `concatenate` inputs have different ranks.
    ConcatRankMismatch {
        /// Earlier operand index.
        idx_a: usize,
        /// Rank of the earlier operand.
        ndim_a: usize,
        /// Later operand index.
        idx_b: usize,
        /// Rank of the later operand.
        ndim_b: usize,
    },
    /// `stack` inputs do not all have the same shape.
    StackShapeMismatch,
    /// A shape/layout error propagated from `numrust-array`.
    Shape(ArrayError),
}

fn fmt_broadcast_shape(shape: &Shape, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str("(")?;
    for (i, dim) in shape.as_slice().iter().enumerate() {
        if i > 0 {
            f.write_str(",")?;
        }
        write!(f, "{dim}")?;
    }
    if shape.ndim() == 1 {
        f.write_str(",")?;
    }
    f.write_str(")")
}

impl UfuncError {
    /// The Python exception class name NumPy raises for this contract.
    pub const fn exception_type(&self) -> &'static str {
        match self {
            UfuncError::BoolSubtract
            | UfuncError::BoolNegative
            | UfuncError::UfuncNotSupported { .. }
            | UfuncError::TupleAxisNotSupported
            | UfuncError::UnsupportedReduction { .. } => "TypeError",
            UfuncError::AxisOutOfBounds { .. } => "AxisError",
            _ => "ValueError",
        }
    }
}

impl fmt::Display for UfuncError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            UfuncError::BroadcastMismatch { shape_a, shape_b } => {
                f.write_str("operands could not be broadcast together with shapes ")?;
                fmt_broadcast_shape(&shape_a, f)?;
                f.write_str(" ")?;
                fmt_broadcast_shape(&shape_b, f)?;
                f.write_str(" ")
            }
            UfuncError::BoolSubtract => f.write_str(
                "numpy boolean subtract, the `-` operator, is not supported, use the bitwise_xor, the `^` operator, or the logical_xor function instead.",
            ),
            UfuncError::BoolNegative => f.write_str(
                "The numpy boolean negative, the `-` operator, is not supported, use the `~` operator or the logical_not function instead.",
            ),
            UfuncError::UfuncNotSupported { name } => write!(
                f,
                "ufunc '{name}' not supported for the input types, and the inputs could not be safely coerced to any supported types according to the casting rule ''safe''"
            ),
            UfuncError::NegativeIntegerPower => {
                f.write_str("Integers to negative integer powers are not allowed.")
            }
            UfuncError::OutputDtypeMismatch { expected, got } => write!(
                f,
                "output dtype {} does not match NumPy result dtype {}",
                got.name(),
                expected.name()
            ),
            UfuncError::OutputShapeMismatch { expected, got } => write!(
                f,
                "output shape {got} does not match NumPy result shape {expected}"
            ),
            UfuncError::BufferTooSmall { needed, actual } => write!(
                f,
                "destination buffer is too small: need {needed} elements, got {actual}"
            ),
            UfuncError::AxisOutOfBounds { axis, ndim } => write!(
                f,
                "axis {axis} is out of bounds for array of dimension {ndim}"
            ),
            UfuncError::DuplicateAxis => f.write_str("duplicate value in 'axis'"),
            UfuncError::TupleAxisNotSupported => {
                f.write_str("'tuple' object cannot be interpreted as an integer")
            }
            UfuncError::EmptyMinimum => f.write_str(
                "zero-size array to reduction operation minimum which has no identity",
            ),
            UfuncError::EmptyMaximum => f.write_str(
                "zero-size array to reduction operation maximum which has no identity",
            ),
            UfuncError::EmptyArgMin => {
                f.write_str("attempt to get argmin of an empty sequence")
            }
            UfuncError::EmptyArgMax => {
                f.write_str("attempt to get argmax of an empty sequence")
            }
            UfuncError::UnsupportedReduction { func, dtype } => write!(
                f,
                "reduction '{func}' is not supported for dtype {}",
                dtype.name()
            ),
            UfuncError::ConcatEmpty => {
                f.write_str("need at least one array to concatenate")
            }
            UfuncError::StackEmpty => f.write_str("need at least one array to stack"),
            UfuncError::ConcatDimMismatch {
                dim,
                idx_a,
                size_a,
                idx_b,
                size_b,
            } => write!(
                f,
                "all the input array dimensions except for the concatenation axis must match exactly, but along dimension {dim}, the array at index {idx_a} has size {size_a} and the array at index {idx_b} has size {size_b}"
            ),
            UfuncError::ConcatRankMismatch {
                idx_a,
                ndim_a,
                idx_b,
                ndim_b,
            } => write!(
                f,
                "all the input arrays must have same number of dimensions, but the array at index {idx_a} has {ndim_a} dimension(s) and the array at index {idx_b} has {ndim_b} dimension(s)"
            ),
            UfuncError::StackShapeMismatch => {
                f.write_str("all input arrays must have the same shape")
            }
            UfuncError::Shape(err) => fmt::Display::fmt(&err, f),
        }
    }
}

impl From<ArrayError> for UfuncError {
    fn from(err: ArrayError) -> Self {
        UfuncError::Shape(err)
    }
}
