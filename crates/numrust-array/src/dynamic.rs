//! `alloc`-gated owned dynamic array.
//!
//! NumPy 2.5.5 references:
//! - `numpy/_core/src/multiarray/ctors.c` (owned contiguous array creation)
//! - `numpy/_core/src/multiarray/shape.c` (reshape)
//! - `numpy/_core/src/multiarray/mapping.c` (basic indexing)

use crate::error::ArrayError;
use crate::index::SliceSpec;
use crate::shape::{Shape, Strides};
use crate::view::{ArrayView, ArrayViewIter, ArrayViewMut};
use alloc::vec;
use alloc::vec::Vec;

/// Owned C-contiguous dynamic array backed by `alloc::vec::Vec`.
///
/// Only available with the `alloc` feature. The default `no_std` build has no
/// allocation paths; use [`crate::ArrayView`] / [`crate::ArrayViewMut`] there.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArrayD<T> {
    data: Vec<T>,
    shape: Shape,
    strides: Strides,
}

impl<T> ArrayD<T> {
    /// Creates an array from a vector whose length matches `shape`.
    pub fn from_vec(data: Vec<T>, shape: &[usize]) -> Result<Self, ArrayError> {
        let shape = Shape::from_slice(shape)?;
        if data.len() != shape.size() {
            return Err(ArrayError::DataLengthMismatch {
                expected: shape.size(),
                actual: data.len(),
            });
        }
        let strides = Strides::c_order(&shape)?;
        Ok(ArrayD {
            data,
            shape,
            strides,
        })
    }

    /// Creates an array by cloning values from a borrowed slice.
    pub fn from_slice(data: &[T], shape: &[usize]) -> Result<Self, ArrayError>
    where
        T: Clone,
    {
        Self::from_vec(data.to_vec(), shape)
    }

    /// Creates an array filled with clones of `value`.
    pub fn from_elem(value: T, shape: &[usize]) -> Result<Self, ArrayError>
    where
        T: Clone,
    {
        let shape = Shape::from_slice(shape)?;
        let strides = Strides::c_order(&shape)?;
        let data = vec![value; shape.size()];
        Ok(ArrayD {
            data,
            shape,
            strides,
        })
    }

    /// Creates a zero-initialized array (`T: Default + Clone`).
    pub fn zeros(shape: &[usize]) -> Result<Self, ArrayError>
    where
        T: Default + Clone,
    {
        Self::from_elem(T::default(), shape)
    }

    /// Consumes the array, returning its row-major backing vector.
    pub fn into_vec(self) -> Vec<T> {
        self.data
    }

    /// Borrows the row-major backing storage as a slice.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// Mutably borrows the row-major backing storage as a slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Array shape.
    #[inline]
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Element strides (always C-contiguous for owned `ArrayD`).
    #[inline]
    pub fn strides(&self) -> &Strides {
        &self.strides
    }

    /// Rank of the array.
    #[inline]
    pub fn ndim(&self) -> usize {
        self.shape.ndim()
    }

    /// Number of logical elements.
    #[inline]
    pub fn len(&self) -> usize {
        self.shape.size()
    }

    /// Returns `true` if the array has zero elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Borrows an immutable view of the whole array.
    #[inline]
    pub fn as_view(&self) -> ArrayView<'_, T> {
        ArrayView::from_shape(&self.data, self.shape)
            .expect("ArrayD invariants guarantee a valid contiguous view")
    }

    /// Borrows a mutable view of the whole array.
    #[inline]
    pub fn as_view_mut(&mut self) -> ArrayViewMut<'_, T> {
        ArrayViewMut::from_shape(&mut self.data, self.shape)
            .expect("ArrayD invariants guarantee a valid contiguous view")
    }

    /// Gets the element at a logical multi-index.
    pub fn get(&self, index: &[usize]) -> Option<&T> {
        let offset = c_offset(&self.shape, index)?;
        self.data.get(offset)
    }

    /// Gets a mutable reference at a logical multi-index.
    pub fn get_mut(&mut self, index: &[usize]) -> Option<&mut T> {
        let offset = c_offset(&self.shape, index)?;
        self.data.get_mut(offset)
    }

    /// Applies basic indexing/slicing specs, borrowing a view into this array.
    pub fn slice(&self, specs: &[SliceSpec]) -> Result<ArrayView<'_, T>, ArrayError> {
        self.as_view().slice(specs)
    }

    /// Applies basic indexing/slicing specs, borrowing a mutable view.
    pub fn slice_mut(&mut self, specs: &[SliceSpec]) -> Result<ArrayViewMut<'_, T>, ArrayError> {
        let shape = self.shape;
        let strides = self.strides;
        let plan = crate::index::plan_slice(&shape, &strides, 0, specs)?;
        let data: &mut [T] = &mut self.data[..];
        crate::view::make_plan_view_mut(data, plan)
    }

    /// Iterates elements in logical row-major order.
    pub fn iter(&self) -> ArrayViewIter<'_, T> {
        ArrayViewIter::from_parts(&self.data, self.shape, self.strides, 0)
    }

    /// Reshapes in place, preserving row-major data order.
    pub fn reshape(&mut self, new_shape: &[usize]) -> Result<(), ArrayError> {
        let new_shape = Shape::from_slice(new_shape)?;
        if new_shape.size() != self.len() {
            return Err(ArrayError::ReshapeMismatch {
                from_len: self.len(),
                to: new_shape,
            });
        }
        let strides = Strides::c_order(&new_shape)?;
        self.shape = new_shape;
        self.strides = strides;
        Ok(())
    }

    /// Copies elements into a new `Vec` in row-major order.
    pub fn to_vec(&self) -> Vec<T>
    where
        T: Clone,
    {
        self.data.clone()
    }
}

fn c_offset(shape: &Shape, index: &[usize]) -> Option<usize> {
    if index.len() != shape.ndim() {
        return None;
    }
    let mut offset = 0usize;
    for axis in 0..shape.ndim() {
        let idx = *index.get(axis)?;
        let dim = shape.as_slice()[axis];
        if idx >= dim {
            return None;
        }
        offset = offset.checked_mul(dim)?.checked_add(idx)?;
    }
    Some(offset)
}
