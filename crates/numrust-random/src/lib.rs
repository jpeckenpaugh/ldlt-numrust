//! `no_std` port of NumPy's `SeedSequence`, built-in bit generators, and
//! `Generator` distributions.
//!
//! The crate uses only `core`: no allocator, no `std`, no external crates,
//! and no `unsafe` code.
//!
//! References are NumPy 2.5.5:
//!
//! * `SeedSequence` follows `numpy/random/bit_generator.pyx` (O'Neill's
//!   `seed_seq` alternative, with NumPy's constants and mixing order).
//! * `PCG64` follows `numpy/random/src/pcg64/pcg64.{h,c}`: PCG XSL RR 128/64
//!   with NumPy's 128-bit multiplier and seeding procedure.
//! * `PCG64DXSM`, `MT19937`, `Philox`, and `SFC64` follow their NumPy 2.5.5
//!   reference implementations in `numpy/random/src/{pcg64,mt19937,philox,sfc64}`
//!   and `numpy/random/_{pcg64,mt19937,philox,sfc64}.pyx`.
//! * Bounded integers follow `numpy/random/src/distributions/distributions.c`
//!   (`random_bounded_*`), `numpy/random/_bounded_integers.pyx.in`, and
//!   `numpy/random/_generator.pyx`.

#![no_std]
#![forbid(unsafe_code)]

mod bit_generator;
mod continuous;
mod discrete;
mod extended;
mod fma;
mod generator;
mod integers;
mod legacy;
mod linalg;
mod math;
mod mt19937;
mod multivariate;
mod pcg64;
mod pcg64dxsm;
mod philox;
mod sampling;
mod seed_sequence;
mod sfc64;
mod ziggurat_constants;

pub use bit_generator::{BitGenerator, StateError};
pub use continuous::{ScaleError, UniformError};
pub use discrete::DiscreteError;
pub use extended::{validate_size_dims, ExtendedError};
pub use generator::Generator;
pub use integers::{BoundedError, Integer, IntegerError};
pub use legacy::{
    LegacyChoiceOptions, LegacyError, LegacyRandomState, LegacySeedError, LegacyState, RandomState,
};
pub use mt19937::MT19937;
pub use multivariate::{
    validate_dirichlet_ndim, validate_multinomial_ndim, validate_multinomial_pvals,
    validate_multivariate_normal_shapes, CheckValid, MultivariateNormalScratch, MvnMethod,
    MvnOptions,
};
pub use pcg64::PCG64;
pub use pcg64dxsm::PCG64DXSM;
pub use philox::Philox;
pub use sampling::{
    sample_count_from_dims, validate_probabilities, validate_probabilities_with_ndim,
    Choice2dGeometry, ChoiceOptions, ChoiceScratch, ProbabilityPrecision, SamplingError,
};
pub use seed_sequence::{SeedError, SeedSequence, SpawnError};
pub use sfc64::SFC64;
