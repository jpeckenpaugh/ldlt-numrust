//! `no_std` port of NumPy's `SeedSequence`, `PCG64` bit generator, and
//! `Generator` bounded integer sampling.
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
//! * Bounded integers follow `numpy/random/src/distributions/distributions.c`
//!   (`random_bounded_*`), `numpy/random/_bounded_integers.pyx.in`, and
//!   `numpy/random/_generator.pyx`.

#![no_std]
#![forbid(unsafe_code)]

mod bit_generator;
mod continuous;
mod discrete;
mod fma;
mod generator;
mod integers;
mod math;
mod pcg64;
mod sampling;
mod seed_sequence;
mod ziggurat_constants;

pub use bit_generator::BitGenerator;
pub use continuous::{ScaleError, UniformError};
pub use discrete::DiscreteError;
pub use generator::Generator;
pub use integers::{BoundedError, Integer, IntegerError};
pub use pcg64::PCG64;
pub use sampling::{
    sample_count_from_dims, validate_probabilities, validate_probabilities_with_ndim,
    Choice2dGeometry, ChoiceOptions, ChoiceScratch, ProbabilityPrecision, SamplingError,
};
pub use seed_sequence::{SeedError, SeedSequence};
