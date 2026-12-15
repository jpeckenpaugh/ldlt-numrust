//! `unique` with sorted values and optional `return_index`, `return_inverse`,
//! `return_counts`, `equal_nan`, and axis reduction, without allocation.

use core::cmp::Ordering;

use numrust_array::{ArrayView, Shape, MAX_RANK};
use numrust_core::NumPyScalar;

use crate::error::UfuncError;
use crate::scalar_ops::{scalar_eq, scalar_is_nan, scalar_sort_cmp, scalar_unique_eq};

/// Options for [`unique`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct UniqueOptions {
    /// Axis to collapse, or `None` to flatten the input first.
    pub axis: Option<isize>,
    /// Collapse all NaNs into one when `true` (NumPy default).
    pub equal_nan: bool,
}

impl Default for UniqueOptions {
    fn default() -> Self {
        UniqueOptions {
            axis: None,
            equal_nan: true,
        }
    }
}

impl UniqueOptions {
    /// Constructs unique options.
    pub const fn new(axis: Option<isize>, equal_nan: bool) -> Self {
        UniqueOptions { axis, equal_nan }
    }
}

/// Caller-provided output/scratch buffers for [`unique`].
///
/// `values` must have capacity for at least the input element count (it is
/// also used as sort scratch); the optional `index`/`inverse`/`counts` slices
/// are only required when the corresponding `Some` is passed and may be sized
/// to the maximum possible result length (input axis length/size). `scratch`
/// is required for `axis=Some` (length at least the axis length) and may be
/// empty for `axis=None`.
pub struct UniqueOutputs<'a, T> {
    /// Sorted unique values output buffer (capacity at least input size).
    pub values: &'a mut [T],
    /// Optional `return_index` buffer (`int64`).
    pub index: Option<&'a mut [i64]>,
    /// Optional `return_inverse` buffer (`int64`).
    pub inverse: Option<&'a mut [i64]>,
    /// Optional `return_counts` buffer (`int64`).
    pub counts: Option<&'a mut [i64]>,
    /// Scratch permutation buffer for `axis=Some`.
    pub scratch: &'a mut [i64],
}

/// Result metadata from [`unique`]: number of unique entries and the shape of
/// the values output.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct UniqueResult {
    /// Number of unique values (or unique slices along `axis`).
    pub unique_count: usize,
    /// Shape of the unique values result.
    pub values_shape: Shape,
}

fn sort_pairs<T: NumPyScalar>(values: &mut [T], indices: &mut [i64]) {
    let n = values.len();
    for i in 1..n {
        let key_val = values[i];
        let key_idx = indices[i];
        let key_scalar = key_val.to_scalar();
        let mut j = i;
        while j > 0 {
            let prev_scalar = values[j - 1].to_scalar();
            if scalar_sort_cmp(prev_scalar, key_scalar) != Ordering::Greater {
                break;
            }
            values[j] = values[j - 1];
            indices[j] = indices[j - 1];
            j -= 1;
        }
        values[j] = key_val;
        indices[j] = key_idx;
    }
}

fn sort_values<T: NumPyScalar>(values: &mut [T]) {
    let n = values.len();
    for i in 1..n {
        let key_val = values[i];
        let key_scalar = key_val.to_scalar();
        let mut j = i;
        while j > 0 {
            let prev_scalar = values[j - 1].to_scalar();
            if scalar_sort_cmp(prev_scalar, key_scalar) != Ordering::Greater {
                break;
            }
            values[j] = values[j - 1];
            j -= 1;
        }
        values[j] = key_val;
    }
}

fn fill_inverse<T: NumPyScalar>(
    a: &ArrayView<'_, T>,
    unique_values: &[T],
    unique_count: usize,
    equal_nan: bool,
    inverse: &mut [i64],
) {
    let n = a.len();
    // Locate the first NaN unique slot (always at the end of the sorted list).
    let mut first_nan = usize::MAX;
    if equal_nan {
        for (u, value) in unique_values.iter().take(unique_count).enumerate() {
            if scalar_is_nan(value.to_scalar()) {
                first_nan = u;
                break;
            }
        }
    }
    let mut seen_nan = 0usize;
    for i in 0..n {
        let orig = match a.get_flat(i) {
            Some(v) => v.to_scalar(),
            None => continue,
        };
        let found = if scalar_is_nan(orig) {
            if equal_nan {
                first_nan
            } else {
                let mut nan_u = 0usize;
                for value in unique_values.iter().take(unique_count) {
                    if scalar_is_nan(value.to_scalar()) {
                        nan_u += 1;
                    }
                }
                // Unique NaN slots are the final `nan_u` entries; pick the
                // one matching this occurrence in original order.
                let slot = unique_count - nan_u + seen_nan;
                seen_nan += 1;
                slot
            }
        } else {
            let mut hit = 0usize;
            for (u, value) in unique_values.iter().take(unique_count).enumerate() {
                if !scalar_is_nan(value.to_scalar()) && scalar_eq(orig, value.to_scalar()) {
                    hit = u;
                    break;
                }
            }
            hit
        };
        if let Some(slot) = inverse.get_mut(i) {
            *slot = found as i64;
        }
    }
}

fn c_strides(shape: &Shape) -> [usize; MAX_RANK] {
    let mut strides = [0usize; MAX_RANK];
    let mut stride = 1usize;
    for axis in (0..shape.ndim()).rev() {
        strides[axis] = stride;
        stride = stride.saturating_mul(shape.as_slice()[axis]);
    }
    strides
}

fn slice_flat_pos(
    shape: &Shape,
    strides: &[usize; MAX_RANK],
    axis: usize,
    slice: usize,
    k: usize,
) -> usize {
    let ndim = shape.ndim();
    let dims = shape.as_slice();
    let mut rem = k;
    let mut coords = [0usize; MAX_RANK];
    for i in (0..ndim).rev() {
        if i == axis {
            continue;
        }
        let dim = dims[i];
        coords[i] = if dim == 0 { 0 } else { rem % dim };
        rem /= dim.max(1);
    }
    coords[axis] = slice;
    let mut flat = 0usize;
    for i in 0..ndim {
        flat += coords[i] * strides[i];
    }
    flat
}

fn slice_cmp<T: NumPyScalar>(
    a: &ArrayView<'_, T>,
    shape: &Shape,
    strides: &[usize; MAX_RANK],
    axis: usize,
    slice_a: usize,
    slice_b: usize,
    slice_len: usize,
) -> Ordering {
    for k in 0..slice_len {
        let pa = slice_flat_pos(shape, strides, axis, slice_a, k);
        let pb = slice_flat_pos(shape, strides, axis, slice_b, k);
        let va = match a.get_flat(pa) {
            Some(v) => v.to_scalar(),
            None => continue,
        };
        let vb = match a.get_flat(pb) {
            Some(v) => v.to_scalar(),
            None => continue,
        };
        let ord = scalar_sort_cmp(va, vb);
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}

#[allow(clippy::too_many_arguments)]
fn slice_equal<T: NumPyScalar>(
    a: &ArrayView<'_, T>,
    shape: &Shape,
    strides: &[usize; MAX_RANK],
    axis: usize,
    slice_a: usize,
    slice_b: usize,
    slice_len: usize,
    equal_nan: bool,
) -> bool {
    for k in 0..slice_len {
        let pa = slice_flat_pos(shape, strides, axis, slice_a, k);
        let pb = slice_flat_pos(shape, strides, axis, slice_b, k);
        let va = match a.get_flat(pa) {
            Some(v) => v.to_scalar(),
            None => return false,
        };
        let vb = match a.get_flat(pb) {
            Some(v) => v.to_scalar(),
            None => return false,
        };
        if !scalar_unique_eq(va, vb, equal_nan) {
            return false;
        }
    }
    true
}

/// Computes `numpy.unique` semantics: sorted unique values plus optional
/// first-occurrence indices, inverse mapping, and counts.
///
/// `axis=None` flattens and returns a 1-D values shape `[unique_count]`.
/// `axis=Some(a)` sorts slices along `a` lexicographically and returns the
/// input shape with axis `a` replaced by `unique_count`.
pub fn unique<T: NumPyScalar>(
    a: ArrayView<'_, T>,
    options: UniqueOptions,
    outputs: UniqueOutputs<'_, T>,
) -> Result<UniqueResult, UfuncError> {
    let UniqueOutputs {
        values,
        mut index,
        mut inverse,
        mut counts,
        scratch,
    } = outputs;
    let n = a.len();

    match options.axis {
        None => {
            if values.len() < n {
                return Err(UfuncError::BufferTooSmall {
                    needed: n,
                    actual: values.len(),
                });
            }
            if let Some(idx) = index.as_deref() {
                if idx.len() < n {
                    return Err(UfuncError::BufferTooSmall {
                        needed: n,
                        actual: idx.len(),
                    });
                }
            }
            if let Some(inv) = inverse.as_deref() {
                if inv.len() < n {
                    return Err(UfuncError::BufferTooSmall {
                        needed: n,
                        actual: inv.len(),
                    });
                }
            }
            if let Some(cnt) = counts.as_deref() {
                if cnt.len() < n {
                    return Err(UfuncError::BufferTooSmall {
                        needed: n,
                        actual: cnt.len(),
                    });
                }
            }
            for (i, slot) in values.iter_mut().enumerate().take(n) {
                if let Some(v) = a.get_flat(i).copied() {
                    *slot = v;
                }
            }
            match index {
                Some(idx) => {
                    for (i, slot) in idx.iter_mut().enumerate().take(n) {
                        *slot = i as i64;
                    }
                    sort_pairs(&mut values[..n], &mut idx[..n]);
                    let mut write = 0usize;
                    let mut i = 0usize;
                    while i < n {
                        let mut j = i + 1;
                        let base = values[i].to_scalar();
                        while j < n
                            && scalar_unique_eq(values[j].to_scalar(), base, options.equal_nan)
                        {
                            j += 1;
                        }
                        values[write] = values[i];
                        idx[write] = idx[i];
                        if let Some(cnt) = counts.as_deref_mut() {
                            cnt[write] = (j - i) as i64;
                        }
                        write += 1;
                        i = j;
                    }
                    if let Some(inv) = inverse.as_deref_mut() {
                        fill_inverse(&a, values, write, options.equal_nan, inv);
                    }
                    let shape = Shape::from_slice(&[write])?;
                    Ok(UniqueResult {
                        unique_count: write,
                        values_shape: shape,
                    })
                }
                None => {
                    sort_values(&mut values[..n]);
                    let mut write = 0usize;
                    let mut i = 0usize;
                    while i < n {
                        let mut j = i + 1;
                        let base = values[i].to_scalar();
                        while j < n
                            && scalar_unique_eq(values[j].to_scalar(), base, options.equal_nan)
                        {
                            j += 1;
                        }
                        values[write] = values[i];
                        if let Some(cnt) = counts.as_deref_mut() {
                            cnt[write] = (j - i) as i64;
                        }
                        write += 1;
                        i = j;
                    }
                    if let Some(inv) = inverse.as_deref_mut() {
                        fill_inverse(&a, values, write, options.equal_nan, inv);
                    }
                    let shape = Shape::from_slice(&[write])?;
                    Ok(UniqueResult {
                        unique_count: write,
                        values_shape: shape,
                    })
                }
            }
        }
        Some(raw_axis) => {
            let ndim = a.ndim();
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
            let axis = normalized as usize;
            let shape = *a.shape();
            let dims = shape.as_slice();
            let axis_len = dims[axis];
            let slice_len = n.checked_div(axis_len).unwrap_or(0);
            let strides = c_strides(&shape);

            if axis_len == 0 {
                let result_shape = shape;
                return Ok(UniqueResult {
                    unique_count: 0,
                    values_shape: result_shape,
                });
            }
            if scratch.len() < axis_len {
                return Err(UfuncError::BufferTooSmall {
                    needed: axis_len,
                    actual: scratch.len(),
                });
            }
            if let Some(idx) = index.as_deref() {
                if idx.len() < axis_len {
                    return Err(UfuncError::BufferTooSmall {
                        needed: axis_len,
                        actual: idx.len(),
                    });
                }
            }
            if let Some(inv) = inverse.as_deref() {
                if inv.len() < axis_len {
                    return Err(UfuncError::BufferTooSmall {
                        needed: axis_len,
                        actual: inv.len(),
                    });
                }
            }
            if let Some(cnt) = counts.as_deref() {
                if cnt.len() < axis_len {
                    return Err(UfuncError::BufferTooSmall {
                        needed: axis_len,
                        actual: cnt.len(),
                    });
                }
            }
            for (i, slot) in scratch.iter_mut().enumerate().take(axis_len) {
                *slot = i as i64;
            }
            // Stable insertion sort of slice indices by lexicographic order.
            for i in 1..axis_len {
                let key_idx = scratch[i] as usize;
                let mut j = i;
                while j > 0 {
                    let prev_idx = scratch[j - 1] as usize;
                    if slice_cmp(&a, &shape, &strides, axis, prev_idx, key_idx, slice_len)
                        != Ordering::Greater
                    {
                        break;
                    }
                    scratch[j] = scratch[j - 1];
                    j -= 1;
                }
                scratch[j] = key_idx as i64;
            }
            // Compact unique slice representatives into scratch prefix.
            let mut unique_count = 0usize;
            let mut i = 0usize;
            while i < axis_len {
                let base_slice = scratch[i] as usize;
                let mut j = i + 1;
                while j < axis_len
                    && slice_equal(
                        &a,
                        &shape,
                        &strides,
                        axis,
                        scratch[j] as usize,
                        base_slice,
                        slice_len,
                        options.equal_nan,
                    )
                {
                    j += 1;
                }
                scratch[unique_count] = base_slice as i64;
                if let Some(idx) = index.as_deref_mut() {
                    idx[unique_count] = base_slice as i64;
                }
                if let Some(cnt) = counts.as_deref_mut() {
                    cnt[unique_count] = (j - i) as i64;
                }
                unique_count += 1;
                i = j;
            }
            let mut out_dims = [0usize; MAX_RANK];
            for d in 0..ndim {
                out_dims[d] = if d == axis { unique_count } else { dims[d] };
            }
            let result_shape = Shape::from_slice(&out_dims[..ndim])?;
            let needed_values = unique_count.saturating_mul(slice_len);
            if values.len() < needed_values {
                return Err(UfuncError::BufferTooSmall {
                    needed: needed_values,
                    actual: values.len(),
                });
            }
            let out_strides = c_strides(&result_shape);
            for (u, &src) in scratch.iter().take(unique_count).enumerate() {
                let src_slice = src as usize;
                for k in 0..slice_len {
                    let src_pos = slice_flat_pos(&shape, &strides, axis, src_slice, k);
                    let dst_pos = slice_flat_pos(&result_shape, &out_strides, axis, u, k);
                    if let Some(v) = a.get_flat(src_pos).copied() {
                        values[dst_pos] = v;
                    }
                }
            }
            if let Some(inv) = inverse {
                for (s, slot) in inv.iter_mut().enumerate().take(axis_len) {
                    let mut hit = 0usize;
                    for u in 0..unique_count {
                        let mut equal = true;
                        for k in 0..slice_len {
                            let pa = slice_flat_pos(&shape, &strides, axis, s, k);
                            let pb = slice_flat_pos(&result_shape, &out_strides, axis, u, k);
                            let va = match a.get_flat(pa) {
                                Some(v) => v.to_scalar(),
                                None => continue,
                            };
                            let vb = match values.get(pb) {
                                Some(v) => v.to_scalar(),
                                None => continue,
                            };
                            if !scalar_unique_eq(va, vb, options.equal_nan) {
                                equal = false;
                                break;
                            }
                        }
                        if equal {
                            hit = u;
                            break;
                        }
                    }
                    *slot = hit as i64;
                }
            }
            Ok(UniqueResult {
                unique_count,
                values_shape: result_shape,
            })
        }
    }
}
