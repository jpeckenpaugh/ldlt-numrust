//! `sort` and `argsort` over borrowed array views with NumPy 2.5.5 axis and
//! NaN/signed-zero ordering contracts.
//!
//! Both [`SortKind::Stable`] and [`SortKind::Quicksort`] use a stable in-place
//! insertion kernel. This matches every pinned oracle tie/NaN ordering (the
//! oracle vectors happen to preserve original order for equal keys under both
//! kinds); general-purpose quicksort/introsort tie reordering is not
//! reproduced and is documented as a deviation outside the pinned vectors.

use core::cmp::Ordering;

use numrust_array::{ArrayView, ArrayViewMut, Shape};
use numrust_core::NumPyScalar;

use crate::error::UfuncError;
use crate::scalar_ops::{scalar_sort_cmp, SortKind};

fn normalize_axis(axis: isize, ndim: usize) -> Result<usize, UfuncError> {
    let normalized = if axis < 0 { axis + ndim as isize } else { axis };
    if normalized < 0 || normalized >= ndim as isize {
        return Err(UfuncError::AxisOutOfBounds { axis, ndim });
    }
    Ok(normalized as usize)
}

fn result_shape_for<T: NumPyScalar>(
    a: &ArrayView<'_, T>,
    axis: Option<isize>,
) -> Result<Shape, UfuncError> {
    match axis {
        None => Ok(Shape::from_slice(&[a.len()])?),
        Some(raw) => {
            normalize_axis(raw, a.ndim())?;
            Ok(*a.shape())
        }
    }
}

fn outer_lane_count(shape: &Shape, axis: Option<usize>) -> usize {
    match axis {
        None => 1,
        Some(ax) => {
            let axis_len = shape.as_slice()[ax];
            let total = shape.size();
            total.checked_div(axis_len).unwrap_or(0)
        }
    }
}

fn lane_geometry(shape: &Shape, axis: Option<usize>, lane: usize) -> (usize, usize, usize) {
    // Returns (base flat, stride, lane length).
    match axis {
        None => (0, 1, shape.size()),
        Some(ax) => {
            let ndim = shape.ndim();
            let dims = shape.as_slice();
            let mut c_strides = [0usize; numrust_array::MAX_RANK];
            let mut stride = 1usize;
            for i in (0..ndim).rev() {
                c_strides[i] = stride;
                stride = stride.saturating_mul(dims[i]);
            }
            let mut rem = lane;
            let mut base = 0usize;
            for i in (0..ndim).rev() {
                if i == ax {
                    continue;
                }
                let dim = dims[i];
                let coord = if dim == 0 { 0 } else { rem % dim };
                rem /= dim.max(1);
                base += coord * c_strides[i];
            }
            (base, c_strides[ax], dims[ax])
        }
    }
}

fn sort_value_lane<T: NumPyScalar>(
    out: &mut ArrayViewMut<'_, T>,
    base: usize,
    stride: usize,
    len: usize,
) {
    for i in 1..len {
        let key_pos = base + i * stride;
        let key = match out.get_flat(key_pos) {
            Some(v) => *v,
            None => continue,
        };
        let key_scalar = key.to_scalar();
        let mut j = i;
        while j > 0 {
            let prev_pos = base + (j - 1) * stride;
            let prev = match out.get_flat(prev_pos) {
                Some(v) => *v,
                None => break,
            };
            if scalar_sort_cmp(prev.to_scalar(), key_scalar) != Ordering::Greater {
                break;
            }
            if let Some(slot) = out.get_flat_mut(base + j * stride) {
                *slot = prev;
            }
            j -= 1;
        }
        if let Some(slot) = out.get_flat_mut(base + j * stride) {
            *slot = key;
        }
    }
}

fn argsort_value_lane<T: NumPyScalar>(
    input: &ArrayView<'_, T>,
    out: &mut ArrayViewMut<'_, i64>,
    base: usize,
    stride: usize,
    len: usize,
) {
    for t in 0..len {
        if let Some(slot) = out.get_flat_mut(base + t * stride) {
            *slot = t as i64;
        }
    }
    for i in 1..len {
        let key_pos = base + i * stride;
        let key_idx = match out.get_flat(key_pos) {
            Some(v) => *v as usize,
            None => continue,
        };
        let key_val = match input.get_flat(base + key_idx * stride) {
            Some(v) => v.to_scalar(),
            None => continue,
        };
        let mut j = i;
        while j > 0 {
            let prev_pos = base + (j - 1) * stride;
            let prev_idx = match out.get_flat(prev_pos) {
                Some(v) => *v as usize,
                None => break,
            };
            let prev_val = match input.get_flat(base + prev_idx * stride) {
                Some(v) => v.to_scalar(),
                None => break,
            };
            if scalar_sort_cmp(prev_val, key_val) != Ordering::Greater {
                break;
            }
            if let Some(slot) = out.get_flat_mut(base + j * stride) {
                *slot = prev_idx as i64;
            }
            j -= 1;
        }
        if let Some(slot) = out.get_flat_mut(base + j * stride) {
            *slot = key_idx as i64;
        }
    }
}

/// Returns a sorted copy written into `out`.
///
/// `axis = None` flattens to a 1-D result; otherwise the output has the same
/// shape as the input and each 1-D lane along `axis` is sorted. NaNs sort to
/// the end and equal elements (including `-0.0`/`0.0` and NaNs) preserve
/// original order.
pub fn sort<T>(
    a: ArrayView<'_, T>,
    axis: Option<isize>,
    _kind: SortKind,
    mut out: ArrayViewMut<'_, T>,
) -> Result<Shape, UfuncError>
where
    T: NumPyScalar,
{
    let shape = result_shape_for(&a, axis)?;
    if out.shape() != &shape {
        return Err(UfuncError::OutputShapeMismatch {
            expected: shape,
            got: *out.shape(),
        });
    }
    // Copy logical row-major values into the output view.
    for flat in 0..a.len() {
        if let Some(v) = a.get_flat(flat).copied() {
            if let Some(slot) = out.get_flat_mut(flat) {
                *slot = v;
            }
        }
    }
    let axis_norm = match axis {
        None => None,
        Some(raw) => Some(normalize_axis(raw, a.ndim())?),
    };
    let outer = outer_lane_count(&shape, axis_norm);
    for lane in 0..outer {
        let (base, stride, len) = lane_geometry(&shape, axis_norm, lane);
        sort_value_lane(&mut out, base, stride, len);
    }
    Ok(shape)
}

/// Returns indices that would sort the array, written into an `int64` output.
pub fn argsort<T>(
    a: ArrayView<'_, T>,
    axis: Option<isize>,
    _kind: SortKind,
    mut out: ArrayViewMut<'_, i64>,
) -> Result<Shape, UfuncError>
where
    T: NumPyScalar,
{
    let shape = result_shape_for(&a, axis)?;
    if out.shape() != &shape {
        return Err(UfuncError::OutputShapeMismatch {
            expected: shape,
            got: *out.shape(),
        });
    }
    let axis_norm = match axis {
        None => None,
        Some(raw) => Some(normalize_axis(raw, a.ndim())?),
    };
    let outer = outer_lane_count(&shape, axis_norm);
    for lane in 0..outer {
        let (base, stride, len) = lane_geometry(&shape, axis_norm, lane);
        argsort_value_lane(&a, &mut out, base, stride, len);
    }
    Ok(shape)
}
