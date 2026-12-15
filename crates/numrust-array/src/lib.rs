//! `no_std`, `unsafe`-free array shape, stride, view, slicing, broadcasting,
//! assignment, and reshape semantics matching NumPy 2.5.5.
//!
//! The default build uses only `core` (plus the workspace `numrust-core`
//! crate) and never allocates. Optional `alloc` enables the owned
//! [`ArrayD`] type.
//!
//! # Implemented surface
//!
//! * Inline [`Shape`] (up to [`MAX_RANK`] = 16 dimensions) and signed element
//!   [`Strides`] in C or Fortran order.
//! * Safe borrowed [`ArrayView`] and [`ArrayViewMut`] over slices with
//!   positive, negative, zero (broadcast), or arbitrary element strides,
//!   checked offset arithmetic, row-major iterators, and contiguous checks.
//! * Basic NumPy indexing/slicing via [`SliceSpec`]: integer indices, slices
//!   with optional/negative steps, `newaxis`, and `ellipsis` for 1-D/2-D/3-D
//!   and general rank. Error messages match the pinned oracle contracts.
//! * [`broadcast_shapes`], zero-stride `broadcast_to`, broadcasting in-place
//!   assignment ([`ArrayViewMut::copy_from`]), and NumPy-cast assignment
//!   through `numrust-core` ([`ArrayViewMut::assign_cast`]).
//! * Non-copying reshape for contiguous C/F views, transpose, `transposed`,
//!   and `swapaxes`.
//! * `alloc` feature: owned contiguous [`ArrayD`].
//!
//! Integer-array (fancy) indexing and boolean-mask indexing are not yet
//! implemented; only basic indexing described above is supported.
//!
//! NumPy 2.5.5 references: `numpy/_core/src/multiarray/mapping.c`,
//! `item_selection.c`, `preparation.c`, `shape.c`, `iterators.c`, and the
//! pinned oracle vectors in
//! `tools/numpy_oracle/vectors/array_semantics.json`.

#![no_std]
#![forbid(unsafe_code)]
// `ArrayError` stores inline `Shape`s so exact NumPy error messages can be
// formatted without allocation; carrying them in `Result` is intentional.
#![allow(clippy::result_large_err)]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(feature = "alloc")]
mod dynamic;
mod error;
mod index;
mod shape;
mod view;

#[cfg(feature = "alloc")]
pub use dynamic::ArrayD;
pub use error::ArrayError;
pub use index::SliceSpec;
pub use shape::{broadcast_shape, broadcast_shapes, Order, Shape, Strides, MAX_RANK};
pub use view::{ArrayView, ArrayViewIter, ArrayViewMut};
