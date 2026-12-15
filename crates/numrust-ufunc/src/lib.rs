//! `no_std`, `unsafe`-free NumPy 2.5.5-compatible ufunc, reduction, sorting,
//! `unique`, and `concatenate`/`stack` operations over borrowed array views.
//!
//! The crate uses only `core` plus the workspace `numrust-core` and
//! `numrust-array` crates: no allocator, no `std`, no external crates, and no
//! `unsafe` code. Every operation writes into caller-provided buffers
//! (`ArrayViewMut` or slices) whose shape and dtype are validated against the
//! NumPy result dtype/shape.
//!
//! # Supported dtypes
//!
//! All unary/binary ufuncs cover `bool`, every signed/unsigned integer width
//! (`int8`..`int64`, `uint8`..`uint64`), and `float32`/`float64`. `float16`
//! works for promotion/loop selection and arithmetic via `f32` intermediates.
//! Complex dtypes are supported for the operations where NumPy defines a loop
//! in this crate (`add`, `subtract`, `multiply`, `true_divide`, `negative`,
//! `absolute`, `equal`, `not_equal`, and logical ops); complex ordering,
//! bitwise, floor-divide, remainder, and integer power are rejected with
//! [`UfuncError::UnsupportedInput`]. Reductions cover bool/integer/float dtypes
//! (complex `sum`/`prod`/`mean` work; complex `min`/`max`/`argmin`/`argmax`
//! and `var`/`std` are rejected).
//!
//! # Typed API and caller-provided output
//!
//! Operations are generic over the input/output scalar types from
//! `numrust-core` (`NumPyScalar`). The output scalar type selects the exact
//! NumPy result dtype; a mismatch returns
//! [`UfuncError::OutputDtypeMismatch`]. For example:
//!
//! ```
//! use numrust_array::{ArrayView, ArrayViewMut};
//! use numrust_ufunc::add;
//!
//! let a = [1i8, 2];
//! let b = [3i8, 4];
//! let mut out = [0i8; 2];
//! let av = ArrayView::from_slice(&a, &[2]).unwrap();
//! let bv = ArrayView::from_slice(&b, &[2]).unwrap();
//! let ov = ArrayViewMut::from_slice(&mut out, &[2]).unwrap();
//! let shape = add(av, bv, ov).unwrap();
//! assert_eq!(shape.as_slice(), &[2]);
//! assert_eq!(out, [4, 6]);
//! ```
//!
//! NumPy 2.5.5 references: `numpy/_core/src/umath/ufunc_object.c`,
//! `ufunc_type_resolution.c`, `loops.c.src`, `loops_utils.h.src`;
//! `numpy/_core/_methods.py`, `fromnumeric.py`;
//! `numpy/_core/src/npysort/{quicksort,timsort,heapsort,radixsort}.cpp`;
//! `numpy/lib/_arraysetops_impl.py`; `numpy/_core/shape_base.py`. Pinned oracle
//! vectors live in `tools/numpy_oracle/vectors/array_semantics.json`.

#![no_std]
#![forbid(unsafe_code)]
// `UfuncError` carries inline `Shape`s/DType metadata so exact NumPy messages
// can be formatted without allocation.
#![allow(clippy::result_large_err)]

mod concat;
mod error;
mod math;
mod reduction;
mod scalar_ops;
mod sort;
mod ufunc;
mod unique;

pub use concat::{concatenate, stack, ConcatOperand};
pub use error::UfuncError;
pub use reduction::{
    all, any, argmax, argmin, count_nonzero, max, mean, min, prod, std, sum, var, Axis,
};
pub use scalar_ops::SortKind;
pub use sort::{argsort, sort};
pub use ufunc::{
    absolute, add, binary, bitwise_and, bitwise_or, bitwise_xor, equal, floor_divide, greater,
    greater_equal, invert, less, less_equal, logical_and, logical_not, logical_or, multiply,
    negative, not_equal, power, remainder, subtract, true_divide, unary, BinaryOp, UnaryOp,
};
pub use unique::{unique, UniqueOptions, UniqueOutputs, UniqueResult};
