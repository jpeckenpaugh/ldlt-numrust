//! Safe `no_std` borrowed array views with arbitrary element strides.
//!
//! NumPy 2.5.5 references:
//! - `numpy/_core/src/multiarray/ndarraytypes.h` (shape/strides/data layout)
//! - `numpy/_core/src/multiarray/mapping.c` (basic slicing and indexing)
//! - `numpy/_core/src/multiarray/preparation.c` (in-place assignment and
//!   broadcasting)
//! - `numpy/_core/src/multiarray/shape.c` (reshape and transpose)
//!
//! `ArrayView`/`ArrayViewMut` store a borrowed slice, a [`Shape`], signed
//! element [`Strides`] (positive, negative, or zero), and an element offset.
//! No raw pointers or `unsafe` are used.

use crate::error::ArrayError;
use crate::index::{plan_slice, SlicePlan, SliceSpec};
use crate::shape::{broadcast_shapes, normalize_axis, Order, Shape, Strides, MAX_RANK};
use core::fmt;
use core::iter::FusedIterator;
use numrust_core::{cast_scalar, NumPyScalar};

fn validate_layout(
    data_len: usize,
    shape: &Shape,
    strides: &Strides,
    offset: isize,
) -> Result<(), ArrayError> {
    if shape.ndim() != strides.ndim() {
        return Err(ArrayError::StrideRankMismatch {
            shape_ndim: shape.ndim(),
            strides_ndim: strides.ndim(),
        });
    }
    if shape.size() == 0 {
        return Ok(());
    }
    let mut min_offset = offset;
    let mut max_offset = offset;
    let dims = shape.as_slice();
    let str = strides.as_slice();
    for axis in 0..shape.ndim() {
        let dim = dims[axis];
        if dim > 1 {
            let steps = isize::try_from(dim - 1).map_err(|_| ArrayError::OffsetOverflow)?;
            let delta = steps
                .checked_mul(str[axis])
                .ok_or(ArrayError::OffsetOverflow)?;
            if delta >= 0 {
                max_offset = max_offset
                    .checked_add(delta)
                    .ok_or(ArrayError::OffsetOverflow)?;
            } else {
                min_offset = min_offset
                    .checked_add(delta)
                    .ok_or(ArrayError::OffsetOverflow)?;
            }
        }
    }
    if min_offset < 0 || max_offset < 0 || (max_offset as usize) >= data_len {
        return Err(ArrayError::OffsetOutOfBounds {
            min_offset,
            max_offset,
            data_len,
        });
    }
    Ok(())
}

fn offset_for_flat(shape: &Shape, strides: &Strides, offset: isize, flat: usize) -> Option<usize> {
    if flat >= shape.size() {
        return None;
    }
    let mut rem = flat;
    let mut off = offset;
    for axis in (0..shape.ndim()).rev() {
        let dim = shape.as_slice()[axis];
        if dim == 0 {
            return None;
        }
        let idx = rem % dim;
        rem /= dim;
        let idx_i = isize::try_from(idx).ok()?;
        let delta = idx_i.checked_mul(strides.as_slice()[axis])?;
        off = off.checked_add(delta)?;
    }
    if rem != 0 {
        return None;
    }
    usize::try_from(off).ok()
}

fn offset_for_index(
    shape: &Shape,
    strides: &Strides,
    offset: isize,
    data_len: usize,
    index: &[usize],
) -> Option<usize> {
    if index.len() != shape.ndim() {
        return None;
    }
    let mut off = offset;
    for axis in 0..shape.ndim() {
        let idx = *index.get(axis)?;
        if idx >= shape.as_slice()[axis] {
            return None;
        }
        let idx_i = isize::try_from(idx).ok()?;
        let delta = idx_i.checked_mul(strides.as_slice()[axis])?;
        off = off.checked_add(delta)?;
    }
    let off = usize::try_from(off).ok()?;
    if off < data_len {
        Some(off)
    } else {
        None
    }
}

fn make_plan_view<'a, T>(data: &'a [T], plan: SlicePlan) -> Result<ArrayView<'a, T>, ArrayError> {
    validate_layout(data.len(), &plan.shape, &plan.strides, plan.offset)?;
    Ok(ArrayView {
        data,
        shape: plan.shape,
        strides: plan.strides,
        offset: plan.offset,
    })
}

pub(crate) fn make_plan_view_mut<'a, T>(
    data: &'a mut [T],
    plan: SlicePlan,
) -> Result<ArrayViewMut<'a, T>, ArrayError> {
    validate_layout(data.len(), &plan.shape, &plan.strides, plan.offset)?;
    Ok(ArrayViewMut {
        data,
        shape: plan.shape,
        strides: plan.strides,
        offset: plan.offset,
    })
}

/// Iterator over the logical row-major (C-order) elements of a view.
#[derive(Clone)]
pub struct ArrayViewIter<'a, T> {
    data: &'a [T],
    shape: Shape,
    strides: Strides,
    offset: isize,
    next_flat: usize,
    len: usize,
}

impl<'a, T> ArrayViewIter<'a, T> {
    #[inline]
    fn new(data: &'a [T], shape: Shape, strides: Strides, offset: isize) -> Self {
        ArrayViewIter {
            data,
            shape,
            strides,
            offset,
            next_flat: 0,
            len: shape.size(),
        }
    }

    #[cfg(feature = "alloc")]
    pub(crate) fn from_parts(data: &'a [T], shape: Shape, strides: Strides, offset: isize) -> Self {
        Self::new(data, shape, strides, offset)
    }
}

impl<'a, T> Iterator for ArrayViewIter<'a, T> {
    type Item = &'a T;

    fn next(&mut self) -> Option<Self::Item> {
        if self.next_flat >= self.len {
            return None;
        }
        let flat = self.next_flat;
        self.next_flat += 1;
        let off = offset_for_flat(&self.shape, &self.strides, self.offset, flat)?;
        self.data.get(off)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.len - self.next_flat;
        (remaining, Some(remaining))
    }
}

impl<'a, T> ExactSizeIterator for ArrayViewIter<'a, T> {
    fn len(&self) -> usize {
        self.len - self.next_flat
    }
}

impl<'a, T> FusedIterator for ArrayViewIter<'a, T> {}

/// Immutable borrowed array view with shape, signed element strides, and offset.
#[derive(Clone)]
pub struct ArrayView<'a, T> {
    data: &'a [T],
    shape: Shape,
    strides: Strides,
    offset: isize,
}

impl<T> fmt::Debug for ArrayView<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ArrayView")
            .field("shape", &self.shape)
            .field("strides", &self.strides)
            .field("offset", &self.offset)
            .finish()
    }
}

impl<'a, T> ArrayView<'a, T> {
    /// Creates a C-contiguous view over a slice whose length equals
    /// `shape`'s element count.
    pub fn from_slice(data: &'a [T], shape: &[usize]) -> Result<Self, ArrayError> {
        let shape = Shape::from_slice(shape)?;
        let strides = Strides::c_order(&shape)?;
        if data.len() != shape.size() {
            return Err(ArrayError::DataLengthMismatch {
                expected: shape.size(),
                actual: data.len(),
            });
        }
        Ok(ArrayView {
            data,
            shape,
            strides,
            offset: 0,
        })
    }

    /// Creates a C-contiguous view from a pre-validated [`Shape`].
    pub fn from_shape(data: &'a [T], shape: Shape) -> Result<Self, ArrayError> {
        let strides = Strides::c_order(&shape)?;
        if data.len() != shape.size() {
            return Err(ArrayError::DataLengthMismatch {
                expected: shape.size(),
                actual: data.len(),
            });
        }
        Ok(ArrayView {
            data,
            shape,
            strides,
            offset: 0,
        })
    }

    /// Creates a view with explicit element strides starting at offset 0.
    ///
    /// The borrowed slice may be larger than the logical view (for example a
    /// subarray or a strided view); every reachable element offset must be in
    /// bounds.
    pub fn from_slice_with_strides(
        data: &'a [T],
        shape: &[usize],
        strides: &[isize],
    ) -> Result<Self, ArrayError> {
        Self::from_slice_with_strides_and_offset(data, shape, strides, 0)
    }

    /// Creates a view with explicit element strides and starting element
    /// offset.
    pub fn from_slice_with_strides_and_offset(
        data: &'a [T],
        shape: &[usize],
        strides: &[isize],
        offset: usize,
    ) -> Result<Self, ArrayError> {
        let shape = Shape::from_slice(shape)?;
        let strides = Strides::from_slice(strides)?;
        let offset = isize::try_from(offset).map_err(|_| ArrayError::OffsetOverflow)?;
        validate_layout(data.len(), &shape, &strides, offset)?;
        Ok(ArrayView {
            data,
            shape,
            strides,
            offset,
        })
    }

    /// Creates a view from pre-validated layout parts.
    pub fn from_parts(
        data: &'a [T],
        shape: Shape,
        strides: Strides,
        offset: usize,
    ) -> Result<Self, ArrayError> {
        let offset = isize::try_from(offset).map_err(|_| ArrayError::OffsetOverflow)?;
        validate_layout(data.len(), &shape, &strides, offset)?;
        Ok(ArrayView {
            data,
            shape,
            strides,
            offset,
        })
    }

    /// View shape.
    #[inline]
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// View element strides (in elements).
    #[inline]
    pub fn strides(&self) -> &Strides {
        &self.strides
    }

    /// Starting element offset into the borrowed slice.
    #[inline]
    pub fn offset(&self) -> isize {
        self.offset
    }

    /// Rank of the view.
    #[inline]
    pub fn ndim(&self) -> usize {
        self.shape.ndim()
    }

    /// Logical number of elements.
    #[inline]
    pub fn len(&self) -> usize {
        self.shape.size()
    }

    /// Returns `true` when the view has zero elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Underlying borrowed slice (including any elements outside the view).
    #[inline]
    pub fn data(&self) -> &'a [T] {
        self.data
    }

    /// Returns `true` if the view is C-contiguous.
    #[inline]
    pub fn is_contiguous(&self) -> bool {
        self.strides.is_c_contiguous(&self.shape)
    }

    /// Returns `true` if the view is C-contiguous.
    #[inline]
    pub fn is_c_contiguous(&self) -> bool {
        self.strides.is_c_contiguous(&self.shape)
    }

    /// Returns `true` if the view is F-contiguous.
    #[inline]
    pub fn is_f_contiguous(&self) -> bool {
        self.strides.is_f_contiguous(&self.shape)
    }

    /// Computes the physical element offset for a logical multi-index with
    /// checked arithmetic.
    pub fn flat_offset(&self, index: &[usize]) -> Result<usize, ArrayError> {
        if index.len() != self.ndim() {
            return Err(ArrayError::TooManyIndices {
                ndim: self.ndim(),
                indexed: index.len(),
            });
        }
        offset_for_index(
            &self.shape,
            &self.strides,
            self.offset,
            self.data.len(),
            index,
        )
        .ok_or(ArrayError::OffsetOutOfBounds {
            min_offset: self.offset,
            max_offset: self.offset,
            data_len: self.data.len(),
        })
    }

    /// Gets the element at a logical multi-index.
    pub fn get(&self, index: &[usize]) -> Option<&T> {
        let off = offset_for_index(
            &self.shape,
            &self.strides,
            self.offset,
            self.data.len(),
            index,
        )?;
        self.data.get(off)
    }

    /// Gets the element at a logical row-major flat index in `0..len()`.
    pub fn get_flat(&self, flat: usize) -> Option<&T> {
        let off = offset_for_flat(&self.shape, &self.strides, self.offset, flat)?;
        self.data.get(off)
    }

    /// Gets the element of a 0-d view.
    pub fn scalar(&self) -> Option<&T> {
        if self.shape.ndim() == 0 {
            self.get(&[])
        } else {
            None
        }
    }

    /// Iterates elements in logical row-major order.
    pub fn iter(&self) -> ArrayViewIter<'a, T> {
        ArrayViewIter::new(self.data, self.shape, self.strides, self.offset)
    }

    /// Copies logical elements into `dst` in row-major order.
    pub fn copy_into(&self, dst: &mut [T]) -> Result<usize, ArrayError>
    where
        T: Copy,
    {
        let needed = self.len();
        if dst.len() < needed {
            return Err(ArrayError::BufferTooSmall {
                needed,
                actual: dst.len(),
            });
        }
        for (i, value) in self.iter().enumerate() {
            dst[i] = *value;
        }
        Ok(needed)
    }

    /// Returns `true` if logical elements equal `expected` elementwise.
    pub fn eq_slice(&self, expected: &[T]) -> bool
    where
        T: PartialEq,
    {
        self.len() == expected.len()
            && self
                .iter()
                .zip(expected.iter())
                .all(|(actual, expected)| actual == expected)
    }

    /// Applies basic NumPy indexing/slicing specs, returning a new view.
    pub fn slice(&self, specs: &[SliceSpec]) -> Result<ArrayView<'a, T>, ArrayError> {
        let plan = plan_slice(&self.shape, &self.strides, self.offset, specs)?;
        make_plan_view(self.data, plan)
    }

    /// Alias for [`ArrayView::slice`].
    pub fn index(&self, specs: &[SliceSpec]) -> Result<ArrayView<'a, T>, ArrayError> {
        self.slice(specs)
    }

    /// Reshapes a C-contiguous view to `new_shape` without copying.
    pub fn reshape(&self, new_shape: &[usize]) -> Result<ArrayView<'a, T>, ArrayError> {
        self.reshape_order(new_shape, Order::C)
    }

    /// Reshapes a C- or F-contiguous view without copying.
    pub fn reshape_order(
        &self,
        new_shape: &[usize],
        order: Order,
    ) -> Result<ArrayView<'a, T>, ArrayError> {
        let new_shape = Shape::from_slice(new_shape)?;
        if new_shape.size() != self.len() {
            return Err(ArrayError::ReshapeMismatch {
                from_len: self.len(),
                to: new_shape,
            });
        }
        if !self.is_empty() {
            let contiguous = match order {
                Order::C => self.is_c_contiguous(),
                Order::F => self.is_f_contiguous(),
            };
            if !contiguous {
                return Err(ArrayError::NotContiguous);
            }
        }
        let new_strides = order.strides(&new_shape)?;
        let plan = SlicePlan {
            shape: new_shape,
            strides: new_strides,
            offset: self.offset,
        };
        make_plan_view(self.data, plan)
    }

    /// Broadcasts this view to `target_shape` with zero strides.
    pub fn broadcast_to(&self, target_shape: &[usize]) -> Result<ArrayView<'a, T>, ArrayError> {
        let target = Shape::from_slice(target_shape)?;
        let src_ndim = self.ndim();
        let dst_ndim = target.ndim();
        if src_ndim > dst_ndim {
            for axis in 0..(src_ndim - dst_ndim) {
                if self.shape.as_slice()[axis] != 1 {
                    return Err(ArrayError::CannotBroadcastTo {
                        from: self.shape,
                        to: target,
                    });
                }
            }
        }
        let mut out_strides = [0isize; MAX_RANK];
        let lead = dst_ndim.saturating_sub(src_ndim);
        for (axis, slot) in out_strides.iter_mut().enumerate().take(dst_ndim) {
            let target_dim = target.as_slice()[axis];
            if axis < lead {
                *slot = 0;
                continue;
            }
            let src_axis = axis - lead;
            let src_dim = self.shape.as_slice()[src_axis];
            let src_stride = self.strides.as_slice()[src_axis];
            if src_dim == target_dim {
                *slot = src_stride;
            } else if src_dim == 1 {
                *slot = 0;
            } else {
                return Err(ArrayError::CannotBroadcastTo {
                    from: self.shape,
                    to: target,
                });
            }
        }
        let plan = SlicePlan {
            shape: target,
            strides: Strides::from_slice(&out_strides[..dst_ndim])?,
            offset: self.offset,
        };
        make_plan_view(self.data, plan)
    }

    /// Broadcasts view to a shape that must also be compatible with a second
    /// view, returning the broadcast target shape.
    pub fn broadcast_shape_with(&self, other: &ArrayView<'a, T>) -> Result<Shape, ArrayError> {
        broadcast_shapes(&[self.shape.as_slice(), other.shape.as_slice()])
    }

    /// Transposes the view using an explicit axis permutation.
    pub fn transpose(&self, axes: &[usize]) -> Result<ArrayView<'a, T>, ArrayError> {
        let ndim = self.ndim();
        if axes.len() != ndim {
            return Err(ArrayError::InvalidAxes);
        }
        let mut seen = [false; MAX_RANK];
        for &axis in axes {
            if axis >= ndim || seen[axis] {
                return Err(ArrayError::InvalidAxes);
            }
            seen[axis] = true;
        }
        let mut out_dims = [0usize; MAX_RANK];
        let mut out_strides = [0isize; MAX_RANK];
        for (out_axis, &in_axis) in axes.iter().enumerate() {
            out_dims[out_axis] = self.shape.as_slice()[in_axis];
            out_strides[out_axis] = self.strides.as_slice()[in_axis];
        }
        let shape = Shape::from_slice(&out_dims[..ndim])?;
        let strides = Strides::from_slice(&out_strides[..ndim])?;
        let plan = SlicePlan {
            shape,
            strides,
            offset: self.offset,
        };
        make_plan_view(self.data, plan)
    }

    /// Reverses all axes (NumPy `transpose()` with default axes).
    pub fn transposed(&self) -> ArrayView<'a, T> {
        let ndim = self.ndim();
        let mut axes = [0usize; MAX_RANK];
        for (i, slot) in axes.iter_mut().enumerate().take(ndim) {
            *slot = ndim - 1 - i;
        }
        // Always a valid permutation of this view's layout.
        self.transpose(&axes[..ndim])
            .expect("reverse-axis permutation is always valid")
    }

    /// Swaps two axes (NumPy `swapaxes`).
    pub fn swapaxes(&self, axis1: isize, axis2: isize) -> Result<ArrayView<'a, T>, ArrayError> {
        let ndim = self.ndim();
        let a1 = normalize_axis(axis1, ndim)?;
        let a2 = normalize_axis(axis2, ndim)?;
        let mut axes = [0usize; MAX_RANK];
        for (i, slot) in axes.iter_mut().enumerate().take(ndim) {
            *slot = i;
        }
        axes.swap(a1, a2);
        self.transpose(&axes[..ndim])
    }
}

/// Mutable borrowed array view with shape, signed element strides, and offset.
pub struct ArrayViewMut<'a, T> {
    data: &'a mut [T],
    shape: Shape,
    strides: Strides,
    offset: isize,
}

impl<T> fmt::Debug for ArrayViewMut<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ArrayViewMut")
            .field("shape", &self.shape)
            .field("strides", &self.strides)
            .field("offset", &self.offset)
            .finish()
    }
}

impl<'a, T> ArrayViewMut<'a, T> {
    /// Creates a C-contiguous mutable view over a slice whose length equals
    /// `shape`'s element count.
    pub fn from_slice(data: &'a mut [T], shape: &[usize]) -> Result<Self, ArrayError> {
        let shape = Shape::from_slice(shape)?;
        let strides = Strides::c_order(&shape)?;
        if data.len() != shape.size() {
            return Err(ArrayError::DataLengthMismatch {
                expected: shape.size(),
                actual: data.len(),
            });
        }
        Ok(ArrayViewMut {
            data,
            shape,
            strides,
            offset: 0,
        })
    }

    /// Creates a C-contiguous mutable view from a pre-validated [`Shape`].
    pub fn from_shape(data: &'a mut [T], shape: Shape) -> Result<Self, ArrayError> {
        let strides = Strides::c_order(&shape)?;
        if data.len() != shape.size() {
            return Err(ArrayError::DataLengthMismatch {
                expected: shape.size(),
                actual: data.len(),
            });
        }
        Ok(ArrayViewMut {
            data,
            shape,
            strides,
            offset: 0,
        })
    }

    /// Creates a mutable view with explicit element strides at offset 0.
    pub fn from_slice_with_strides(
        data: &'a mut [T],
        shape: &[usize],
        strides: &[isize],
    ) -> Result<Self, ArrayError> {
        Self::from_slice_with_strides_and_offset(data, shape, strides, 0)
    }

    /// Creates a mutable view with explicit element strides and offset.
    pub fn from_slice_with_strides_and_offset(
        data: &'a mut [T],
        shape: &[usize],
        strides: &[isize],
        offset: usize,
    ) -> Result<Self, ArrayError> {
        let shape = Shape::from_slice(shape)?;
        let strides = Strides::from_slice(strides)?;
        let offset = isize::try_from(offset).map_err(|_| ArrayError::OffsetOverflow)?;
        validate_layout(data.len(), &shape, &strides, offset)?;
        Ok(ArrayViewMut {
            data,
            shape,
            strides,
            offset,
        })
    }

    /// Creates a mutable view from pre-validated layout parts.
    pub fn from_parts(
        data: &'a mut [T],
        shape: Shape,
        strides: Strides,
        offset: usize,
    ) -> Result<Self, ArrayError> {
        let offset = isize::try_from(offset).map_err(|_| ArrayError::OffsetOverflow)?;
        validate_layout(data.len(), &shape, &strides, offset)?;
        Ok(ArrayViewMut {
            data,
            shape,
            strides,
            offset,
        })
    }

    /// Borrows a read-only view of the same elements.
    pub fn as_view(&self) -> ArrayView<'_, T> {
        ArrayView {
            data: &self.data[..],
            shape: self.shape,
            strides: self.strides,
            offset: self.offset,
        }
    }

    /// View shape.
    #[inline]
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// View element strides (in elements).
    #[inline]
    pub fn strides(&self) -> &Strides {
        &self.strides
    }

    /// Starting element offset into the borrowed slice.
    #[inline]
    pub fn offset(&self) -> isize {
        self.offset
    }

    /// Rank of the view.
    #[inline]
    pub fn ndim(&self) -> usize {
        self.shape.ndim()
    }

    /// Logical number of elements.
    #[inline]
    pub fn len(&self) -> usize {
        self.shape.size()
    }

    /// Returns `true` when the view has zero elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` if the view is C-contiguous.
    #[inline]
    pub fn is_contiguous(&self) -> bool {
        self.strides.is_c_contiguous(&self.shape)
    }

    /// Returns `true` if the view is C-contiguous.
    #[inline]
    pub fn is_c_contiguous(&self) -> bool {
        self.strides.is_c_contiguous(&self.shape)
    }

    /// Returns `true` if the view is F-contiguous.
    #[inline]
    pub fn is_f_contiguous(&self) -> bool {
        self.strides.is_f_contiguous(&self.shape)
    }

    /// Computes the physical element offset for a logical multi-index.
    pub fn flat_offset(&self, index: &[usize]) -> Result<usize, ArrayError> {
        if index.len() != self.ndim() {
            return Err(ArrayError::TooManyIndices {
                ndim: self.ndim(),
                indexed: index.len(),
            });
        }
        offset_for_index(
            &self.shape,
            &self.strides,
            self.offset,
            self.data.len(),
            index,
        )
        .ok_or(ArrayError::OffsetOutOfBounds {
            min_offset: self.offset,
            max_offset: self.offset,
            data_len: self.data.len(),
        })
    }

    /// Gets the element at a logical multi-index.
    pub fn get(&self, index: &[usize]) -> Option<&T> {
        let off = offset_for_index(
            &self.shape,
            &self.strides,
            self.offset,
            self.data.len(),
            index,
        )?;
        self.data.get(off)
    }

    /// Gets a mutable reference to the element at a logical multi-index.
    pub fn get_mut(&mut self, index: &[usize]) -> Option<&mut T> {
        let off = offset_for_index(
            &self.shape,
            &self.strides,
            self.offset,
            self.data.len(),
            index,
        )?;
        self.data.get_mut(off)
    }

    /// Gets the element at a logical row-major flat index.
    pub fn get_flat(&self, flat: usize) -> Option<&T> {
        let off = offset_for_flat(&self.shape, &self.strides, self.offset, flat)?;
        self.data.get(off)
    }

    /// Gets a mutable reference to the element at a logical row-major flat index.
    pub fn get_flat_mut(&mut self, flat: usize) -> Option<&mut T> {
        let off = offset_for_flat(&self.shape, &self.strides, self.offset, flat)?;
        self.data.get_mut(off)
    }

    /// Gets the element of a 0-d view.
    pub fn scalar(&self) -> Option<&T> {
        if self.shape.ndim() == 0 {
            self.get(&[])
        } else {
            None
        }
    }

    /// Iterates elements in logical row-major order through a shared borrow.
    pub fn iter(&self) -> ArrayViewIter<'_, T> {
        ArrayViewIter::new(&self.data[..], self.shape, self.strides, self.offset)
    }

    /// Applies `f` to every logical element in row-major order.
    pub fn for_each_mut(&mut self, mut f: impl FnMut(&mut T)) {
        let shape = self.shape;
        let strides = self.strides;
        let offset = self.offset;
        let len = self.len();
        for flat in 0..len {
            if let Some(off) = offset_for_flat(&shape, &strides, offset, flat) {
                if let Some(slot) = self.data.get_mut(off) {
                    f(slot);
                }
            }
        }
    }

    /// Copies logical elements into `dst` in row-major order.
    pub fn copy_into(&self, dst: &mut [T]) -> Result<usize, ArrayError>
    where
        T: Copy,
    {
        let needed = self.len();
        if dst.len() < needed {
            return Err(ArrayError::BufferTooSmall {
                needed,
                actual: dst.len(),
            });
        }
        for (i, value) in self.iter().enumerate() {
            dst[i] = *value;
        }
        Ok(needed)
    }

    /// Returns `true` if logical elements equal `expected` elementwise.
    pub fn eq_slice(&self, expected: &[T]) -> bool
    where
        T: PartialEq,
    {
        self.len() == expected.len()
            && self
                .iter()
                .zip(expected.iter())
                .all(|(actual, expected)| actual == expected)
    }

    /// Applies basic indexing/slicing specs, returning a mutable subview.
    pub fn slice<'s>(&'s mut self, specs: &[SliceSpec]) -> Result<ArrayViewMut<'s, T>, ArrayError> {
        let plan = plan_slice(&self.shape, &self.strides, self.offset, specs)?;
        make_plan_view_mut(&mut self.data[..], plan)
    }

    /// Alias for [`ArrayViewMut::slice`].
    pub fn index<'s>(&'s mut self, specs: &[SliceSpec]) -> Result<ArrayViewMut<'s, T>, ArrayError> {
        self.slice(specs)
    }

    /// Fills every logical element with `value`.
    pub fn fill(&mut self, value: T)
    where
        T: Copy,
    {
        self.for_each_mut(|slot| *slot = value);
    }

    /// Assigns from a same-dtype view with NumPy broadcasting.
    ///
    /// Validates broadcast compatibility before mutating any destination
    /// element, returning the exact NumPy
    /// `could not broadcast input array from shape ... into shape ...` error
    /// when incompatible.
    pub fn copy_from(&mut self, src: &ArrayView<'_, T>) -> Result<(), ArrayError>
    where
        T: Copy,
    {
        check_assign_compatible(&self.shape, &src.shape)?;
        let dst_shape = self.shape;
        let dst_strides = self.strides;
        let dst_offset = self.offset;
        let len = self.len();
        let dst_data_len = self.data.len();
        for flat in 0..len {
            let dst_off = offset_for_flat(&dst_shape, &dst_strides, dst_offset, flat).ok_or(
                ArrayError::OffsetOutOfBounds {
                    min_offset: dst_offset,
                    max_offset: dst_offset,
                    data_len: dst_data_len,
                },
            )?;
            let src_off = src_offset_for_dst_flat(
                &dst_shape,
                &src.shape,
                &src.strides,
                src.offset,
                src.data.len(),
                flat,
            )?;
            let value = *src.data.get(src_off).ok_or(ArrayError::OffsetOutOfBounds {
                min_offset: src.offset,
                max_offset: src.offset,
                data_len: src.data.len(),
            })?;
            let slot = self
                .data
                .get_mut(dst_off)
                .ok_or(ArrayError::OffsetOutOfBounds {
                    min_offset: dst_offset,
                    max_offset: dst_offset,
                    data_len: dst_data_len,
                })?;
            *slot = value;
        }
        Ok(())
    }

    /// Alias for [`ArrayViewMut::copy_from`].
    pub fn assign(&mut self, src: &ArrayView<'_, T>) -> Result<(), ArrayError>
    where
        T: Copy,
    {
        self.copy_from(src)
    }

    /// Assigns from a differently-typed view with broadcasting and NumPy
    /// scalar-cast semantics (truncation for float-to-int, truthiness for
    /// int-to-bool, wrapping for integer narrowing).
    pub fn assign_cast<S>(&mut self, src: &ArrayView<'_, S>) -> Result<(), ArrayError>
    where
        S: NumPyScalar,
        T: NumPyScalar,
    {
        check_assign_compatible(&self.shape, &src.shape)?;
        let dst_shape = self.shape;
        let dst_strides = self.strides;
        let dst_offset = self.offset;
        let len = self.len();
        let dst_data_len = self.data.len();
        for flat in 0..len {
            let dst_off = offset_for_flat(&dst_shape, &dst_strides, dst_offset, flat).ok_or(
                ArrayError::OffsetOutOfBounds {
                    min_offset: dst_offset,
                    max_offset: dst_offset,
                    data_len: dst_data_len,
                },
            )?;
            let src_off = src_offset_for_dst_flat(
                &dst_shape,
                &src.shape,
                &src.strides,
                src.offset,
                src.data.len(),
                flat,
            )?;
            let value = *src.data.get(src_off).ok_or(ArrayError::OffsetOutOfBounds {
                min_offset: src.offset,
                max_offset: src.offset,
                data_len: src.data.len(),
            })?;
            let cast = cast_scalar(value.to_scalar(), T::DTYPE).value;
            let converted = T::from_scalar(cast).map_err(|_| ArrayError::CastFailed)?;
            let slot = self
                .data
                .get_mut(dst_off)
                .ok_or(ArrayError::OffsetOutOfBounds {
                    min_offset: dst_offset,
                    max_offset: dst_offset,
                    data_len: dst_data_len,
                })?;
            *slot = converted;
        }
        Ok(())
    }

    /// Fills every element with a scalar converted via NumPy cast semantics.
    pub fn fill_cast<S>(&mut self, value: S) -> Result<(), ArrayError>
    where
        S: NumPyScalar,
        T: NumPyScalar,
    {
        let cast = cast_scalar(value.to_scalar(), T::DTYPE).value;
        let converted = T::from_scalar(cast).map_err(|_| ArrayError::CastFailed)?;
        self.for_each_mut(|slot| *slot = converted);
        Ok(())
    }

    /// Reshapes a C-contiguous mutable view without copying.
    pub fn reshape<'s>(
        &'s mut self,
        new_shape: &[usize],
    ) -> Result<ArrayViewMut<'s, T>, ArrayError> {
        let new_shape = Shape::from_slice(new_shape)?;
        if new_shape.size() != self.len() {
            return Err(ArrayError::ReshapeMismatch {
                from_len: self.len(),
                to: new_shape,
            });
        }
        if !self.is_empty() && !self.is_c_contiguous() {
            return Err(ArrayError::NotContiguous);
        }
        let strides = Strides::c_order(&new_shape)?;
        let plan = SlicePlan {
            shape: new_shape,
            strides,
            offset: self.offset,
        };
        make_plan_view_mut(&mut self.data[..], plan)
    }
}

fn check_assign_compatible(dst: &Shape, src: &Shape) -> Result<(), ArrayError> {
    let dst_ndim = dst.ndim();
    let src_ndim = src.ndim();
    if src_ndim > dst_ndim {
        return Err(ArrayError::CannotBroadcastInput {
            from: *src,
            to: *dst,
        });
    }
    let lead = dst_ndim - src_ndim;
    for src_axis in 0..src_ndim {
        let src_dim = src.as_slice()[src_axis];
        let dst_dim = dst.as_slice()[lead + src_axis];
        if src_dim != dst_dim && src_dim != 1 {
            return Err(ArrayError::CannotBroadcastInput {
                from: *src,
                to: *dst,
            });
        }
    }
    Ok(())
}

fn src_offset_for_dst_flat(
    dst_shape: &Shape,
    src_shape: &Shape,
    src_strides: &Strides,
    src_offset: isize,
    src_len: usize,
    dst_flat: usize,
) -> Result<usize, ArrayError> {
    let dst_ndim = dst_shape.ndim();
    let src_ndim = src_shape.ndim();
    if dst_flat >= dst_shape.size() {
        return Err(ArrayError::OffsetOutOfBounds {
            min_offset: src_offset,
            max_offset: src_offset,
            data_len: src_len,
        });
    }
    let lead = dst_ndim - src_ndim;
    let mut rem = dst_flat;
    let mut off = src_offset;
    for axis in (0..dst_ndim).rev() {
        let dim = dst_shape.as_slice()[axis];
        let idx = rem % dim;
        rem /= dim;
        if axis >= lead {
            let src_axis = axis - lead;
            let src_dim = src_shape.as_slice()[src_axis];
            if src_dim != 1 {
                let idx_i = isize::try_from(idx).map_err(|_| ArrayError::OffsetOverflow)?;
                let delta = idx_i
                    .checked_mul(src_strides.as_slice()[src_axis])
                    .ok_or(ArrayError::OffsetOverflow)?;
                off = off.checked_add(delta).ok_or(ArrayError::OffsetOverflow)?;
            }
        }
    }
    let off = usize::try_from(off).map_err(|_| ArrayError::OffsetOverflow)?;
    if off < src_len {
        Ok(off)
    } else {
        Err(ArrayError::OffsetOutOfBounds {
            min_offset: src_offset,
            max_offset: src_offset,
            data_len: src_len,
        })
    }
}
