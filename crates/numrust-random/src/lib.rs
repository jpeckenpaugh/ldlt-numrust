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

#![no_std]
#![forbid(unsafe_code)]

mod integers;
mod pcg64;
mod seed_sequence;

pub use integers::BoundedError;
pub use pcg64::PCG64;
pub use seed_sequence::{SeedError, SeedSequence};
