//! Basic slicing and indexing specifications.
//!
//! NumPy 2.5.5 references:
//! - `numpy/_core/src/multiarray/mapping.c`
//! - `numpy/_core/src/multiarray/item_selection.c`
//! - Python `slice.indices` normalization rules for `start:stop:step`.
//!
//! Integer-array indexing and boolean-mask indexing are intentionally not
//! implemented yet; this module covers basic indexing (integers, slices,
//! `newaxis`, and `ellipsis`) over 1-D, 2-D, 3-D, and general rank views.

use crate::error::ArrayError;
use crate::shape::{Shape, Strides, MAX_RANK};

/// One element of a basic NumPy index tuple.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SliceSpec {
    /// Integer index along the current axis (negative values count from end).
    Index(isize),
    /// Slice along the current axis.
    Slice {
        /// Inclusive start (negative counts from end; `None` uses Python's
        /// default: 0 for positive steps, `size - 1` for negative steps).
        start: Option<isize>,
        /// Exclusive stop (negative counts from end; `None` uses Python's
        /// default: `size` for positive steps, before 0 for negative steps).
        stop: Option<isize>,
        /// Non-zero step; `None` means 1.
        step: Option<isize>,
    },
    /// Insert a length-1 axis (`None` in NumPy).
    NewAxis,
    /// Expand to as many full slices as needed (`...` in NumPy).
    Ellipsis,
}

impl SliceSpec {
    /// Full slice `:`.
    pub const fn full() -> Self {
        SliceSpec::Slice {
            start: None,
            stop: None,
            step: None,
        }
    }

    /// Slice with explicit optional start/stop/step.
    pub const fn slice(start: Option<isize>, stop: Option<isize>, step: Option<isize>) -> Self {
        SliceSpec::Slice { start, stop, step }
    }

    /// Slice with a default step of 1.
    pub const fn range(start: Option<isize>, stop: Option<isize>) -> Self {
        SliceSpec::Slice {
            start,
            stop,
            step: None,
        }
    }

    /// Slice with a step and default start/stop (`::step`).
    pub const fn stepped(step: isize) -> Self {
        SliceSpec::Slice {
            start: None,
            stop: None,
            step: Some(step),
        }
    }

    /// Integer index.
    pub const fn index(value: isize) -> Self {
        SliceSpec::Index(value)
    }
}

impl From<isize> for SliceSpec {
    #[inline]
    fn from(value: isize) -> Self {
        SliceSpec::Index(value)
    }
}

impl From<i32> for SliceSpec {
    #[inline]
    fn from(value: i32) -> Self {
        SliceSpec::Index(value as isize)
    }
}

/// Planned layout from a block of basic index specs.
#[derive(Copy, Clone, Debug)]
pub(crate) struct SlicePlan {
    pub shape: Shape,
    pub strides: Strides,
    pub offset: isize,
}

fn checked_offset_add(offset: isize, index: isize, stride: isize) -> Result<isize, ArrayError> {
    let delta = index
        .checked_mul(stride)
        .ok_or(ArrayError::OffsetOverflow)?;
    offset.checked_add(delta).ok_or(ArrayError::OffsetOverflow)
}

fn normalize_integer_index(raw: isize, size: usize, axis: usize) -> Result<isize, ArrayError> {
    let size_i = isize::try_from(size).map_err(|_| ArrayError::OffsetOverflow)?;
    let normalized = if raw < 0 { raw + size_i } else { raw };
    if normalized < 0 || normalized >= size_i {
        return Err(ArrayError::IndexOutOfBounds {
            index: raw,
            axis,
            size,
        });
    }
    Ok(normalized)
}

fn normalize_slice(
    size: usize,
    start: Option<isize>,
    stop: Option<isize>,
    step: Option<isize>,
) -> Result<(isize, isize, usize), ArrayError> {
    let step = step.unwrap_or(1);
    if step == 0 {
        return Err(ArrayError::SliceStepZero);
    }
    let len = isize::try_from(size).map_err(|_| ArrayError::OffsetOverflow)?;

    if step > 0 {
        let start = match start {
            None => 0,
            Some(s) => {
                let s = if s < 0 { s + len } else { s };
                s.clamp(0, len)
            }
        };
        let stop = match stop {
            None => len,
            Some(s) => {
                let s = if s < 0 { s + len } else { s };
                s.clamp(0, len)
            }
        };
        let count = if start < stop {
            let diff = stop - start - 1;
            (diff / step + 1) as usize
        } else {
            0
        };
        Ok((start, step, count))
    } else {
        let start = match start {
            None => len - 1,
            Some(s) => {
                let s = if s < 0 { s + len } else { s };
                s.clamp(-1, len - 1)
            }
        };
        let stop = match stop {
            None => -1,
            Some(s) => {
                let s = if s < 0 { s + len } else { s };
                s.clamp(-1, len - 1)
            }
        };
        let count = if start > stop {
            let diff = start - stop - 1;
            (diff / (-step) + 1) as usize
        } else {
            0
        };
        Ok((start, step, count))
    }
}

/// Computes the result layout of applying `specs` to a base layout.
///
/// The returned offset is validated against the base data separately by the
/// view constructor (empty results may carry an out-of-range offset).
pub(crate) fn plan_slice(
    base_shape: &Shape,
    base_strides: &Strides,
    base_offset: isize,
    specs: &[SliceSpec],
) -> Result<SlicePlan, ArrayError> {
    let ndim = base_shape.ndim();

    let mut ellipsis_count = 0usize;
    let mut consumed = 0usize;
    for spec in specs {
        match spec {
            SliceSpec::Ellipsis => ellipsis_count += 1,
            SliceSpec::Index(_) | SliceSpec::Slice { .. } => consumed += 1,
            SliceSpec::NewAxis => {}
        }
    }
    if ellipsis_count > 1 {
        return Err(ArrayError::MultipleEllipsis);
    }
    if consumed > ndim {
        return Err(ArrayError::TooManyIndices {
            ndim,
            indexed: consumed,
        });
    }

    let mut out_dims = [0usize; MAX_RANK];
    let mut out_strides = [0isize; MAX_RANK];
    let mut out_ndim = 0usize;
    let mut axis = 0usize;
    let mut offset = base_offset;

    let mut push_dim = |dim: usize, stride: isize| -> Result<(), ArrayError> {
        if out_ndim >= MAX_RANK {
            return Err(ArrayError::RankOverflow { rank: out_ndim + 1 });
        }
        out_dims[out_ndim] = dim;
        out_strides[out_ndim] = stride;
        out_ndim += 1;
        Ok(())
    };

    let remaining_full_slices = ndim - consumed;
    for spec in specs {
        match *spec {
            SliceSpec::NewAxis => push_dim(1, 0)?,
            SliceSpec::Ellipsis => {
                for _ in 0..remaining_full_slices {
                    let dim = base_shape.as_slice()[axis];
                    let stride = base_strides.as_slice()[axis];
                    push_dim(dim, stride)?;
                    axis += 1;
                }
            }
            SliceSpec::Index(raw) => {
                let size = base_shape.as_slice()[axis];
                let idx = normalize_integer_index(raw, size, axis)?;
                let stride = base_strides.as_slice()[axis];
                offset = checked_offset_add(offset, idx, stride)?;
                axis += 1;
            }
            SliceSpec::Slice { start, stop, step } => {
                let size = base_shape.as_slice()[axis];
                let stride = base_strides.as_slice()[axis];
                let (norm_start, norm_step, count) = normalize_slice(size, start, stop, step)?;
                offset = checked_offset_add(offset, norm_start, stride)?;
                let new_stride = stride
                    .checked_mul(norm_step)
                    .ok_or(ArrayError::OffsetOverflow)?;
                push_dim(count, new_stride)?;
                axis += 1;
            }
        }
    }

    // Missing trailing indices are full slices (e.g. a[1] on a 2-D array).
    while axis < ndim {
        let dim = base_shape.as_slice()[axis];
        let stride = base_strides.as_slice()[axis];
        push_dim(dim, stride)?;
        axis += 1;
    }

    let shape = Shape::from_slice(&out_dims[..out_ndim])?;
    let strides = Strides::from_slice(&out_strides[..out_ndim])?;
    Ok(SlicePlan {
        shape,
        strides,
        offset,
    })
}
