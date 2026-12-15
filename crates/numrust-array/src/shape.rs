//! Inline shape and stride representation for up to [`MAX_RANK`] dimensions.
//!
//! NumPy 2.5.5 references:
//! - `numpy/_core/src/multiarray/shape.c` (dimension validation and broadcast
//!   dimension matching)
//! - `numpy/_core/src/multiarray/iterators.c` (broadcast shape remapping)
//! - `numpy/lib/_shape_base_impl.py` (`broadcast_shapes` error formatting)

use crate::error::ArrayError;
use core::fmt;

/// Maximum supported number of dimensions without allocation.
pub const MAX_RANK: usize = 16;

/// A fixed-capacity, validated array shape.
///
/// `Shape` is `Copy` and stores up to [`MAX_RANK`] dimensions inline. The
/// cached element count is always the checked product of the dimensions.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Shape {
    dims: [usize; MAX_RANK],
    ndim: u8,
    size: usize,
}

impl Shape {
    /// The 0-d scalar shape `()`.
    pub const SCALAR: Shape = Shape {
        dims: [0; MAX_RANK],
        ndim: 0,
        size: 1,
    };

    /// Creates a validated shape from dimensions.
    ///
    /// Returns [`ArrayError::RankOverflow`] if `dims.len() > MAX_RANK` and
    /// [`ArrayError::ShapeOverflow`] if the element count overflows `usize`.
    pub fn from_slice(dims: &[usize]) -> Result<Self, ArrayError> {
        if dims.len() > MAX_RANK {
            return Err(ArrayError::RankOverflow { rank: dims.len() });
        }
        let mut out = [0usize; MAX_RANK];
        let mut size: usize = 1;
        for (i, &dim) in dims.iter().enumerate() {
            out[i] = dim;
            size = size.checked_mul(dim).ok_or(ArrayError::ShapeOverflow)?;
        }
        Ok(Shape {
            dims: out,
            ndim: dims.len() as u8,
            size,
        })
    }

    /// Alias for [`Shape::from_slice`].
    pub fn new(dims: &[usize]) -> Result<Self, ArrayError> {
        Self::from_slice(dims)
    }

    /// Number of dimensions (the length of the shape tuple).
    #[inline]
    pub const fn ndim(&self) -> usize {
        self.ndim as usize
    }

    /// Alias for [`Shape::ndim`] matching slice-style length.
    #[inline]
    pub const fn len(&self) -> usize {
        self.ndim as usize
    }

    /// Returns `true` when the shape has rank 0 (matching `len() == 0`).
    ///
    /// This is about the length of the shape tuple, not the element count; use
    /// [`Shape::has_zero_elements`] for zero-element shapes.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.ndim == 0
    }

    /// Returns `true` for a 0-d scalar shape.
    #[inline]
    pub const fn is_scalar(&self) -> bool {
        self.ndim == 0
    }

    /// Total number of elements (product of dimensions).
    #[inline]
    pub const fn size(&self) -> usize {
        self.size
    }

    /// Alias for [`Shape::size`]: total number of elements.
    #[inline]
    pub const fn numel(&self) -> usize {
        self.size
    }

    /// Returns `true` when the array has zero elements.
    #[inline]
    pub const fn has_zero_elements(&self) -> bool {
        self.size == 0
    }

    /// Dimensions as a slice.
    #[inline]
    pub fn as_slice(&self) -> &[usize] {
        &self.dims[..self.ndim as usize]
    }

    /// Dimension on `axis`, or `None` if out of range.
    #[inline]
    pub fn get(&self, axis: usize) -> Option<usize> {
        if axis < self.ndim() {
            Some(self.dims[axis])
        } else {
            None
        }
    }

    /// Iterates dimensions from axis 0 to `ndim - 1`.
    #[inline]
    pub fn iter(&self) -> core::slice::Iter<'_, usize> {
        self.as_slice().iter()
    }

    /// NumPy `broadcast_shapes` on two already validated shapes.
    pub fn broadcast(&self, other: &Shape) -> Result<Shape, ArrayError> {
        broadcast_shapes(&[self.as_slice(), other.as_slice()])
    }
}

impl Default for Shape {
    #[inline]
    fn default() -> Self {
        Shape::SCALAR
    }
}

impl TryFrom<&[usize]> for Shape {
    type Error = ArrayError;

    #[inline]
    fn try_from(dims: &[usize]) -> Result<Self, Self::Error> {
        Shape::from_slice(dims)
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("(")?;
        for (i, dim) in self.as_slice().iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{dim}")?;
        }
        if self.ndim() == 1 {
            f.write_str(",")?;
        }
        f.write_str(")")
    }
}

/// Array memory-order selector for contiguous stride computation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Order {
    /// Row-major / C order (last axis varies fastest).
    C,
    /// Column-major / Fortran order (first axis varies fastest).
    F,
}

impl Order {
    /// Computes contiguous strides for `shape` in this order.
    ///
    /// Strides are measured in elements (not bytes), so negative and zero
    /// strides fit naturally with safe Rust slice indexing. Use
    /// [`Strides::byte_strides`] to scale them by `size_of::<T>()`.
    pub fn strides(self, shape: &Shape) -> Result<Strides, ArrayError> {
        match self {
            Order::C => Strides::c_order(shape),
            Order::F => Strides::f_order(shape),
        }
    }
}

/// Strides for up to [`MAX_RANK`] dimensions, in elements.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Strides {
    strides: [isize; MAX_RANK],
    ndim: u8,
}

impl Strides {
    /// Validated strides from raw element strides.
    pub fn from_slice(strides: &[isize]) -> Result<Self, ArrayError> {
        if strides.len() > MAX_RANK {
            return Err(ArrayError::RankOverflow {
                rank: strides.len(),
            });
        }
        let mut out = [0isize; MAX_RANK];
        out[..strides.len()].copy_from_slice(strides);
        Ok(Strides {
            strides: out,
            ndim: strides.len() as u8,
        })
    }

    /// Contiguous row-major (C-order) element strides.
    pub fn c_order(shape: &Shape) -> Result<Self, ArrayError> {
        let ndim = shape.ndim();
        let mut out = [0isize; MAX_RANK];
        if ndim > 0 {
            let mut stride: isize = 1;
            for axis in (0..ndim).rev() {
                out[axis] = stride;
                let dim = isize::try_from(shape.as_slice()[axis])
                    .map_err(|_| ArrayError::ShapeOverflow)?;
                stride = stride.checked_mul(dim).ok_or(ArrayError::ShapeOverflow)?;
            }
        }
        Ok(Strides {
            strides: out,
            ndim: ndim as u8,
        })
    }

    /// Contiguous column-major (Fortran-order) element strides.
    pub fn f_order(shape: &Shape) -> Result<Self, ArrayError> {
        let ndim = shape.ndim();
        let mut out = [0isize; MAX_RANK];
        if ndim > 0 {
            let mut stride: isize = 1;
            for (axis, slot) in out.iter_mut().enumerate().take(ndim) {
                *slot = stride;
                let dim = isize::try_from(shape.as_slice()[axis])
                    .map_err(|_| ArrayError::ShapeOverflow)?;
                stride = stride.checked_mul(dim).ok_or(ArrayError::ShapeOverflow)?;
            }
        }
        Ok(Strides {
            strides: out,
            ndim: ndim as u8,
        })
    }

    /// Number of stride entries.
    #[inline]
    pub const fn ndim(&self) -> usize {
        self.ndim as usize
    }

    /// Strides as a slice.
    #[inline]
    pub fn as_slice(&self) -> &[isize] {
        &self.strides[..self.ndim as usize]
    }

    /// Stride on `axis`, or `None` if out of range.
    #[inline]
    pub fn get(&self, axis: usize) -> Option<isize> {
        if axis < self.ndim() {
            Some(self.strides[axis])
        } else {
            None
        }
    }

    /// Scales element strides into byte strides for an element size.
    pub fn byte_strides(&self, element_size: usize) -> Result<Strides, ArrayError> {
        let elem = isize::try_from(element_size).map_err(|_| ArrayError::ShapeOverflow)?;
        let mut out = [0isize; MAX_RANK];
        let ndim = self.ndim();
        for (axis, slot) in out.iter_mut().enumerate().take(ndim) {
            *slot = self.strides[axis]
                .checked_mul(elem)
                .ok_or(ArrayError::ShapeOverflow)?;
        }
        Ok(Strides {
            strides: out,
            ndim: self.ndim,
        })
    }

    /// Returns `true` if these strides describe a C-contiguous layout for
    /// `shape` (non-negative, ignoring size-0/1 axes).
    pub fn is_c_contiguous(&self, shape: &Shape) -> bool {
        if self.ndim() != shape.ndim() {
            return false;
        }
        if shape.size() <= 1 {
            return true;
        }
        let mut expected: usize = 1;
        let dims = shape.as_slice();
        let strides = self.as_slice();
        for axis in (0..shape.ndim()).rev() {
            let dim = dims[axis];
            if dim > 1 {
                if strides[axis] < 0 || strides[axis] as usize != expected {
                    return false;
                }
                match expected.checked_mul(dim) {
                    Some(next) => expected = next,
                    None => return false,
                }
            }
        }
        true
    }

    /// Returns `true` if these strides describe an F-contiguous layout for
    /// `shape` (non-negative, ignoring size-0/1 axes).
    pub fn is_f_contiguous(&self, shape: &Shape) -> bool {
        if self.ndim() != shape.ndim() {
            return false;
        }
        if shape.size() <= 1 {
            return true;
        }
        let mut expected: usize = 1;
        let dims = shape.as_slice();
        let strides = self.as_slice();
        for axis in 0..shape.ndim() {
            let dim = dims[axis];
            if dim > 1 {
                if strides[axis] < 0 || strides[axis] as usize != expected {
                    return false;
                }
                match expected.checked_mul(dim) {
                    Some(next) => expected = next,
                    None => return false,
                }
            }
        }
        true
    }
}

/// Broadcasts any number of shapes using NumPy 2.5.5 rules.
///
/// Dimensions are right-aligned; missing leading dimensions act as 1; each
/// axis combines equal sizes or stretches a size-1 dimension. Error messages
/// match NumPy's `ValueError` text, including the two conflicting argument
/// indices and their original shapes.
pub fn broadcast_shapes(shapes: &[&[usize]]) -> Result<Shape, ArrayError> {
    if shapes.is_empty() {
        return Ok(Shape::SCALAR);
    }

    let mut max_rank = 0usize;
    for shape in shapes {
        if shape.len() > MAX_RANK {
            return Err(ArrayError::RankOverflow { rank: shape.len() });
        }
        // Validate element-count overflow for every input shape.
        Shape::from_slice(shape)?;
        if shape.len() > max_rank {
            max_rank = shape.len();
        }
    }

    let mut result = [1usize; MAX_RANK];
    let mut owner = [usize::MAX; MAX_RANK];

    for (arg_idx, shape) in shapes.iter().enumerate() {
        let rank = shape.len();
        for pos in 0..rank {
            let dim = shape[rank - 1 - pos];
            if dim == 1 {
                continue;
            }
            let out_slot = max_rank - 1 - pos;
            if result[out_slot] == 1 {
                result[out_slot] = dim;
                owner[out_slot] = arg_idx;
            } else if result[out_slot] != dim {
                let owner_idx = owner[out_slot];
                let shape_a = Shape::from_slice(shapes[owner_idx])?;
                let shape_b = Shape::from_slice(shapes[arg_idx])?;
                return Err(ArrayError::BroadcastMismatch {
                    arg_a: owner_idx,
                    shape_a,
                    arg_b: arg_idx,
                    shape_b,
                });
            }
        }
    }

    Shape::from_slice(&result[..max_rank])
}

/// Two-shape convenience wrapper around [`broadcast_shapes`].
pub fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Shape, ArrayError> {
    broadcast_shapes(&[a, b])
}

/// Normalizes a possibly negative axis against `ndim`.
pub(crate) fn normalize_axis(axis: isize, ndim: usize) -> Result<usize, ArrayError> {
    let ndim_i = isize::try_from(ndim).map_err(|_| ArrayError::ShapeOverflow)?;
    let normalized = if axis < 0 { axis + ndim_i } else { axis };
    if normalized < 0 || normalized >= ndim_i {
        return Err(ArrayError::AxisOutOfBounds { axis, ndim });
    }
    Ok(normalized as usize)
}
