//! Error contracts with NumPy 2.5.5-compatible messages.
//!
//! NumPy references:
//! - `numpy/_core/src/multiarray/mapping.c` (index errors, too many indices)
//! - `numpy/_core/src/multiarray/shape.c` (broadcast shape mismatch)
//! - `numpy/_core/src/multiarray/preparation.c` (assignment broadcast errors)
//! - `numpy/_core/src/multiarray/iterators.c` (broadcast dimension matching)

use crate::shape::{Shape, MAX_RANK};
use core::fmt;

/// Errors produced by shape, view, indexing, broadcasting, and reshape APIs.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ArrayError {
    /// A shape or slicing result exceeded [`MAX_RANK`].
    RankOverflow {
        /// The unsupported rank.
        rank: usize,
    },
    /// The product of dimensions overflows `usize`.
    ShapeOverflow,
    /// A borrowed buffer length does not match the declared shape.
    DataLengthMismatch {
        /// Required element count for the shape.
        expected: usize,
        /// Actual borrowed slice length.
        actual: usize,
    },
    /// A view's strides do not have the same rank as its shape.
    StrideRankMismatch {
        /// Shape rank.
        shape_ndim: usize,
        /// Strides rank.
        strides_ndim: usize,
    },
    /// A view's reachable element offsets fall outside the borrowed buffer.
    OffsetOutOfBounds {
        /// Minimum reachable element offset.
        min_offset: isize,
        /// Maximum reachable element offset.
        max_offset: isize,
        /// Borrowed buffer length.
        data_len: usize,
    },
    /// Index/slice arithmetic overflowed `isize`.
    OffsetOverflow,
    /// More integer/slice indices were supplied than array dimensions.
    TooManyIndices {
        /// Array rank.
        ndim: usize,
        /// Number of consuming indices supplied.
        indexed: usize,
    },
    /// An integer index is outside `[-size, size)`.
    IndexOutOfBounds {
        /// Original index value as written in the index expression.
        index: isize,
        /// Axis being indexed.
        axis: usize,
        /// Axis length.
        size: usize,
    },
    /// A slice step of zero was supplied.
    SliceStepZero,
    /// More than one ellipsis was supplied in a single index expression.
    MultipleEllipsis,
    /// An axis is outside `[-ndim, ndim)`.
    AxisOutOfBounds {
        /// Original axis value.
        axis: isize,
        /// Array rank.
        ndim: usize,
    },
    /// Transpose axes are not a permutation of `0..ndim`.
    InvalidAxes,
    /// A reshape changes the total number of elements.
    ReshapeMismatch {
        /// Current element count.
        from_len: usize,
        /// Requested shape.
        to: Shape,
    },
    /// `broadcast_shapes` found two incompatible arguments.
    BroadcastMismatch {
        /// First conflicting argument index.
        arg_a: usize,
        /// Shape of the first conflicting argument.
        shape_a: Shape,
        /// Second conflicting argument index.
        arg_b: usize,
        /// Shape of the second conflicting argument.
        shape_b: Shape,
    },
    /// In-place assignment cannot broadcast the source into the destination.
    CannotBroadcastInput {
        /// Source shape.
        from: Shape,
        /// Destination shape.
        to: Shape,
    },
    /// `broadcast_to` cannot broadcast the source into the requested shape.
    CannotBroadcastTo {
        /// Source shape.
        from: Shape,
        /// Requested target shape.
        to: Shape,
    },
    /// A reshape/transpose requiring contiguous data was applied to a
    /// non-contiguous view and no copying allocator is available.
    NotContiguous,
    /// A destination output slice is shorter than the source element count.
    BufferTooSmall {
        /// Number of elements needed.
        needed: usize,
        /// Destination slice length.
        actual: usize,
    },
    /// A dtype cast used by assignment failed to convert to the target type.
    CastFailed,
}

fn fmt_compact_shape(shape: &Shape, f: &mut fmt::Formatter<'_>) -> fmt::Result {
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

impl fmt::Display for ArrayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            ArrayError::RankOverflow { rank } => {
                write!(f, "maximum supported rank is {MAX_RANK}, got {rank}")
            }
            ArrayError::ShapeOverflow => {
                write!(f, "array shape is too large: element count overflows usize")
            }
            ArrayError::DataLengthMismatch { expected, actual } => {
                write!(
                    f,
                    "buffer length {actual} does not match shape size {expected}"
                )
            }
            ArrayError::StrideRankMismatch {
                shape_ndim,
                strides_ndim,
            } => {
                write!(
                    f,
                    "strides have rank {strides_ndim}, but shape has rank {shape_ndim}"
                )
            }
            ArrayError::OffsetOutOfBounds {
                min_offset,
                max_offset,
                data_len,
            } => {
                write!(
                    f,
                    "view element range [{min_offset}, {max_offset}] is out of bounds for buffer of length {data_len}"
                )
            }
            ArrayError::OffsetOverflow => {
                write!(f, "element offset arithmetic overflowed isize")
            }
            ArrayError::TooManyIndices { ndim, indexed } => {
                write!(
                    f,
                    "too many indices for array: array is {ndim}-dimensional, but {indexed} were indexed"
                )
            }
            ArrayError::IndexOutOfBounds { index, axis, size } => {
                write!(
                    f,
                    "index {index} is out of bounds for axis {axis} with size {size}"
                )
            }
            ArrayError::SliceStepZero => write!(f, "slice step cannot be zero"),
            ArrayError::MultipleEllipsis => {
                write!(f, "an index can only have a single ellipsis ('...')")
            }
            ArrayError::AxisOutOfBounds { axis, ndim } => {
                write!(
                    f,
                    "axis {axis} is out of bounds for array of dimension {ndim}"
                )
            }
            ArrayError::InvalidAxes => write!(f, "axes don't match array"),
            ArrayError::ReshapeMismatch { from_len, to } => {
                write!(f, "cannot reshape array of size {from_len} into shape {to}")
            }
            ArrayError::BroadcastMismatch {
                arg_a,
                shape_a,
                arg_b,
                shape_b,
            } => {
                write!(
                    f,
                    "shape mismatch: objects cannot be broadcast to a single shape.  Mismatch is between arg {arg_a} with shape {shape_a} and arg {arg_b} with shape {shape_b}."
                )
            }
            ArrayError::CannotBroadcastInput { from, to } => {
                f.write_str("could not broadcast input array from shape ")?;
                fmt_compact_shape(&from, f)?;
                f.write_str(" into shape ")?;
                fmt_compact_shape(&to, f)
            }
            ArrayError::CannotBroadcastTo { from, to } => {
                write!(
                    f,
                    "cannot broadcast an array from shape {from} to shape {to}"
                )
            }
            ArrayError::NotContiguous => {
                write!(f, "cannot reshape a non-contiguous array without copying")
            }
            ArrayError::BufferTooSmall { needed, actual } => {
                write!(
                    f,
                    "destination buffer is too small: need {needed} elements, got {actual}"
                )
            }
            ArrayError::CastFailed => {
                write!(f, "could not convert value to the target dtype")
            }
        }
    }
}
