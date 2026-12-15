//! `concatenate` and `stack` over heterogeneous typed array views via a
//! zero-allocation operand trait object.

use numrust_array::{ArrayView, ArrayViewMut, Shape, MAX_RANK};
use numrust_core::{result_type, DType, NumPyScalar, Scalar};

use crate::error::UfuncError;

/// Object-safe view of a typed array used by [`concatenate`] and [`stack`].
///
/// Implemented for `ArrayView<'_, T>` for every `T: NumPyScalar`, allowing
/// operands of different dtypes to be combined with NumPy multi-argument
/// promotion.
pub trait ConcatOperand {
    /// Operand shape.
    fn shape(&self) -> Shape;
    /// Operand dtype.
    fn dtype(&self) -> DType;
    /// Logical row-major element `flat` as a dynamic scalar.
    fn logical_scalar(&self, flat: usize) -> Option<Scalar>;
}

impl<T: NumPyScalar> ConcatOperand for ArrayView<'_, T> {
    fn shape(&self) -> Shape {
        *self.shape()
    }

    fn dtype(&self) -> DType {
        T::DTYPE
    }

    fn logical_scalar(&self, flat: usize) -> Option<Scalar> {
        self.get_flat(flat).map(|v| v.to_scalar())
    }
}

fn promote_operands(inputs: &[&dyn ConcatOperand]) -> DType {
    let len = inputs.len();
    if len <= 32 {
        let mut arr = [DType::Bool; 32];
        for (i, input) in inputs.iter().enumerate() {
            arr[i] = input.dtype();
        }
        result_type(&arr[..len]).unwrap_or(DType::Bool)
    } else {
        // Fall back to pairwise promotion for unusually long input lists.
        let mut acc = inputs[0].dtype();
        for input in &inputs[1..] {
            acc = numrust_core::promote(acc, input.dtype());
        }
        acc
    }
}

fn decode_coords(shape: &Shape, flat: usize) -> [usize; MAX_RANK] {
    let mut coords = [0usize; MAX_RANK];
    let mut rem = flat;
    let dims = shape.as_slice();
    for axis in (0..shape.ndim()).rev() {
        let dim = dims[axis];
        coords[axis] = if dim == 0 { 0 } else { rem % dim };
        rem /= dim.max(1);
    }
    coords
}

fn flat_from_coords(shape: &Shape, coords: &[usize; MAX_RANK]) -> usize {
    let mut flat = 0usize;
    let mut stride = 1usize;
    for axis in (0..shape.ndim()).rev() {
        flat += coords[axis] * stride;
        stride = stride.saturating_mul(shape.as_slice()[axis]);
    }
    flat
}

/// Concatenates array views along an existing axis, or flattens when
/// `axis=None`, writing a promoted-dtype result into `out`.
pub fn concatenate<O: NumPyScalar>(
    inputs: &[&dyn ConcatOperand],
    axis: Option<isize>,
    mut out: ArrayViewMut<'_, O>,
) -> Result<Shape, UfuncError> {
    if inputs.is_empty() {
        return Err(UfuncError::ConcatEmpty);
    }
    let expected_dtype = promote_operands(inputs);
    if O::DTYPE != expected_dtype {
        return Err(UfuncError::OutputDtypeMismatch {
            expected: expected_dtype,
            got: O::DTYPE,
        });
    }

    let result_shape = match axis {
        None => {
            let mut total = 0usize;
            for input in inputs {
                total = total.saturating_add(input.shape().size());
            }
            Shape::from_slice(&[total])?
        }
        Some(raw_axis) => {
            let ndim = inputs[0].shape().ndim();
            let normalized = if raw_axis < 0 {
                raw_axis + ndim as isize
            } else {
                raw_axis
            };
            if normalized < 0 || normalized >= ndim as isize {
                return Err(UfuncError::AxisOutOfBounds {
                    axis: raw_axis,
                    ndim,
                });
            }
            let axis_idx = normalized as usize;
            let first = inputs[0].shape();
            for (idx, input) in inputs.iter().enumerate().skip(1) {
                let shape = input.shape();
                if shape.ndim() != first.ndim() {
                    return Err(UfuncError::ConcatRankMismatch {
                        idx_a: 0,
                        ndim_a: first.ndim(),
                        idx_b: idx,
                        ndim_b: shape.ndim(),
                    });
                }
                for dim in 0..first.ndim() {
                    if dim == axis_idx {
                        continue;
                    }
                    let a = first.as_slice()[dim];
                    let b = shape.as_slice()[dim];
                    if a != b {
                        return Err(UfuncError::ConcatDimMismatch {
                            dim,
                            idx_a: 0,
                            size_a: a,
                            idx_b: idx,
                            size_b: b,
                        });
                    }
                }
            }
            let mut dims = [0usize; MAX_RANK];
            for (dim, slot) in dims.iter_mut().enumerate().take(first.ndim()) {
                *slot = if dim == axis_idx {
                    let mut sum = 0usize;
                    for input in inputs {
                        sum = sum.saturating_add(input.shape().as_slice()[dim]);
                    }
                    sum
                } else {
                    first.as_slice()[dim]
                };
            }
            Shape::from_slice(&dims[..first.ndim()])?
        }
    };

    if out.shape() != &result_shape {
        return Err(UfuncError::OutputShapeMismatch {
            expected: result_shape,
            got: *out.shape(),
        });
    }

    match axis {
        None => {
            let mut pos = 0usize;
            for input in inputs {
                let shape = input.shape();
                for flat in 0..shape.size() {
                    let scalar = match input.logical_scalar(flat) {
                        Some(v) => v,
                        None => continue,
                    };
                    let converted =
                        O::from_scalar(scalar).map_err(|_| UfuncError::OutputDtypeMismatch {
                            expected: expected_dtype,
                            got: O::DTYPE,
                        })?;
                    if let Some(slot) = out.get_flat_mut(pos) {
                        *slot = converted;
                    }
                    pos += 1;
                }
            }
        }
        Some(raw_axis) => {
            let ndim = result_shape.ndim();
            let normalized = if raw_axis < 0 {
                raw_axis + ndim as isize
            } else {
                raw_axis
            };
            let axis_idx = normalized as usize;
            let mut axis_offset = 0usize;
            for input in inputs {
                let shape = input.shape();
                for flat in 0..shape.size() {
                    let scalar = match input.logical_scalar(flat) {
                        Some(v) => v,
                        None => continue,
                    };
                    let input_coords = decode_coords(&shape, flat);
                    let mut out_coords = input_coords;
                    out_coords[axis_idx] += axis_offset;
                    let out_flat = flat_from_coords(&result_shape, &out_coords);
                    let converted =
                        O::from_scalar(scalar).map_err(|_| UfuncError::OutputDtypeMismatch {
                            expected: expected_dtype,
                            got: O::DTYPE,
                        })?;
                    if let Some(slot) = out.get_flat_mut(out_flat) {
                        *slot = converted;
                    }
                }
                axis_offset += shape.as_slice()[axis_idx];
            }
        }
    }
    Ok(result_shape)
}

/// Stacks array views along a new axis (inserted at `axis`), writing a
/// promoted-dtype result into `out`.
pub fn stack<O: NumPyScalar>(
    inputs: &[&dyn ConcatOperand],
    axis: isize,
    mut out: ArrayViewMut<'_, O>,
) -> Result<Shape, UfuncError> {
    if inputs.is_empty() {
        return Err(UfuncError::StackEmpty);
    }
    let first = inputs[0].shape();
    for input in inputs.iter().skip(1) {
        if input.shape() != first {
            return Err(UfuncError::StackShapeMismatch);
        }
    }
    let ndim = first.ndim();
    let out_ndim = ndim + 1;
    let normalized = if axis < 0 {
        axis + out_ndim as isize
    } else {
        axis
    };
    if normalized < 0 || normalized >= out_ndim as isize {
        return Err(UfuncError::AxisOutOfBounds {
            axis,
            ndim: out_ndim,
        });
    }
    let axis_idx = normalized as usize;
    let mut dims = [0usize; MAX_RANK];
    for (j, slot) in dims.iter_mut().enumerate().take(out_ndim) {
        *slot = if j == axis_idx {
            inputs.len()
        } else {
            let src = if j < axis_idx { j } else { j - 1 };
            first.as_slice()[src]
        };
    }
    let result_shape = Shape::from_slice(&dims[..out_ndim])?;
    let expected_dtype = promote_operands(inputs);
    if O::DTYPE != expected_dtype {
        return Err(UfuncError::OutputDtypeMismatch {
            expected: expected_dtype,
            got: O::DTYPE,
        });
    }
    if out.shape() != &result_shape {
        return Err(UfuncError::OutputShapeMismatch {
            expected: result_shape,
            got: *out.shape(),
        });
    }
    for (input_index, input) in inputs.iter().enumerate() {
        let shape = input.shape();
        for flat in 0..shape.size() {
            let scalar = match input.logical_scalar(flat) {
                Some(v) => v,
                None => continue,
            };
            let input_coords = decode_coords(&shape, flat);
            let mut out_coords = [0usize; MAX_RANK];
            for (j, slot) in out_coords.iter_mut().enumerate().take(out_ndim) {
                *slot = if j == axis_idx {
                    input_index
                } else {
                    let src = if j < axis_idx { j } else { j - 1 };
                    input_coords[src]
                };
            }
            let out_flat = flat_from_coords(&result_shape, &out_coords);
            let converted =
                O::from_scalar(scalar).map_err(|_| UfuncError::OutputDtypeMismatch {
                    expected: expected_dtype,
                    got: O::DTYPE,
                })?;
            if let Some(slot) = out.get_flat_mut(out_flat) {
                *slot = converted;
            }
        }
    }
    Ok(result_shape)
}
