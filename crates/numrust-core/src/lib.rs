//! `no_std` core dtype, promotion, casting, and scalar conversion layer
//! matching NumPy 2.5.5 semantics.
//!
//! The crate uses only `core`: no allocator, no `std`, no external crates, and
//! no `unsafe` code.
//!
//! Implemented against pinned NumPy 2.5.5 oracle vectors in
//! `tools/numpy_oracle/vectors/promotion.json`:
//!
//! * 14 dtypes (`bool`, signed/unsigned 8/16/32/64-bit integers, `float16/32/64`,
//!   `complex64/128`) with exact `iinfo`/`finfo` bounds.
//! * All 196 ordered strong-dtype promotion pairs via [`promote`] and all
//!   2,744 ordered triples via [`result_type`].
//! * NEP 50 weak Python scalar promotion (`result_type_scalar`), range errors,
//!   and `min_scalar_type`.
//! * `CastMode` / [`can_cast`] for all 784 oracle casting checks, plus
//!   value-level [`cast_scalar`] conversion for all 196 dtype pairs (1,204
//!   oracle conversions) and strict constructor conversion
//!   [`convert_weak_scalar`].
//!
//! Note on NumPy 2.5.5 multi-argument promotion: `np.result_type` is not
//! associative for 14 of the 2,744 triples (see [`promote`]), so use
//! [`result_type`] for 3+ dtypes.
//!
//! ```
//! use numrust_core::{can_cast, promote, CastMode, DType};
//!
//! assert_eq!(promote(DType::Int8, DType::UInt8), DType::Int16);
//! assert!(can_cast(DType::Int8, DType::Int16, CastMode::Safe));
//! assert!(can_cast(DType::Int16, DType::Int8, CastMode::SameKind));
//! ```

#![no_std]
#![forbid(unsafe_code)]

mod cast;
mod complex;
mod convert;
mod dtype;
mod float16;
mod promote;
mod scalar;

pub use cast::{
    can_cast, cast_scalar, CastMode, CastResult, CastWarnings, COMPLEX_TO_REAL_MESSAGE,
    INVALID_VALUE_MESSAGE, OVERFLOW_MESSAGE,
};
pub use complex::{Complex, Complex128, Complex64};
pub use convert::{convert_weak_scalar, ConvertError, ErrorKind};
pub use dtype::{DType, FloatInfo, IntInfo, Kind};
pub use float16::Float16;
pub use promote::{
    check_weak_scalar_fits, min_scalar_type, min_scalar_type_float, min_scalar_type_int,
    min_scalar_type_uint, promote, promote3, resolve_binary_weak_dtype, result_type,
    result_type_scalar, result_type_scalar_kind, WeakScalar, WeakScalarKind,
};
pub use scalar::{Element, NumPyScalar, Scalar};
