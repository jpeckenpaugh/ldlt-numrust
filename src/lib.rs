//! `no_std` port of NumPy's `SeedSequence` and `PCG64` bit generator.
//!
//! The crate uses only `core`: no allocator, no `std`, no external crates,
//! and no `unsafe` code.
//!
//! The algorithms match NumPy 2.x:
//!
//! * `SeedSequence` follows `numpy/random/bit_generator.pyx` (O'Neill's
//!   `seed_seq` alternative, with NumPy's constants and mixing order).
//! * `PCG64` follows `numpy/random/src/pcg64/pcg64.{h,c}`: PCG XSL RR 128/64
//!   with NumPy's 128-bit multiplier and seeding procedure.
//!
//! ```
//! use numrust::{PCG64, SeedSequence};
//!
//! let ss = SeedSequence::<4>::from_u64(0).unwrap();
//! let mut rng = PCG64::from_seed_sequence(&ss);
//! assert_eq!(rng.next_u64(), 0xa30febcfd9c2825f);
//! ```
//!
//! Scope: this crate ports seeding, raw bit generation (`next_u64`,
//! `next_u32`, state access, `advance`), and `Generator.integers(..., dtype=uint64)`
//! bounded sampling (Lemire and masked paths). Other NumPy distributions are
//! not included.
//!
//! With the default `core` feature, NumPy 2.5.5 dtype metadata, NEP 50
//! promotion, casting rules, and scalar conversions from `numrust-core` are
//! re-exported at the crate root (for example [`DType`], [`promote`],
//! [`can_cast`], and [`Scalar`]).

#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "core")]
pub use numrust_core::*;

#[cfg(feature = "array")]
pub use numrust_array::*;

#[cfg(feature = "ufunc")]
pub use numrust_ufunc::*;

/// Deterministic `no_std` elementary math functions (NumPy 2.5.5 math ufunc
/// semantics). Exposed as a module rather than glob-reexported because names
/// such as `power` and `remainder` overlap with the ufunc facade exports.
#[cfg(feature = "math")]
pub mod math {
    pub use numrust_math::*;
}

/// NumPy-compatible FFT operations.
#[cfg(feature = "fft")]
pub mod fft {
    pub use numrust_fft::*;
}

/// NumPy-compatible linear algebra operations.
#[cfg(feature = "linalg")]
pub mod linalg {
    pub use numrust_linalg::*;
}

#[cfg(feature = "random")]
pub use numrust_random::{
    sample_count_from_dims, validate_dirichlet_ndim, validate_multinomial_ndim,
    validate_multinomial_pvals, validate_multivariate_normal_shapes, validate_probabilities,
    validate_probabilities_with_ndim, validate_size_dims, BitGenerator, BoundedError, CheckValid,
    Choice2dGeometry, ChoiceOptions, ChoiceScratch, DiscreteError, ExtendedError, Generator,
    Integer, IntegerError, LegacyChoiceOptions, LegacyError, LegacyRandomState, LegacySeedError,
    LegacyState, MultivariateNormalScratch, MvnMethod, MvnOptions, Philox, ProbabilityPrecision,
    RandomState, SamplingError, ScaleError, SeedError, SeedSequence, SpawnError, StateError,
    UniformError, MT19937, PCG64, PCG64DXSM, SFC64,
};
