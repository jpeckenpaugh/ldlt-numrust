//! NumPy-compatible `Generator` container.
//!
//! Reference: NumPy 2.5.5 `numpy/random/_generator.pyx` (`Generator` and
//! `Generator.integers`) plus `numpy/random/_bounded_integers.pyx.in` and
//! `numpy/random/src/distributions/distributions.c`.
//!
//! Rust-idiomatic signatures match NumPy 2.5.5 semantics: scalar `low`/`high`
//! are wide integers (validated against the selected dtype's bounds),
//! `high = None` means `0..low` (with `endpoint` still applied to `low`),
//! output is written into a caller-provided slice with no allocation, and
//! `use_masked` selects between NumPy's masked rejection and Lemire
//! algorithms (NumPy's `Generator.integers` always passes `use_masked=false`;
//! the option exists here to exercise both paths bit-exactly).

use crate::bit_generator::BitGenerator;
use crate::integers::{fill_bounded, Integer, IntegerError};
use crate::pcg64::PCG64;

/// Distribution generator owning a [`BitGenerator`], analogous to NumPy's
/// `Generator`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Generator<B> {
    bit_generator: B,
}

impl<B> Generator<B> {
    /// Wrap a bit generator, like `np.random.Generator(bit_generator)`.
    pub const fn new(bit_generator: B) -> Self {
        Self { bit_generator }
    }

    /// Borrow the wrapped bit generator (`Generator.bit_generator`).
    pub fn bit_generator(&self) -> &B {
        &self.bit_generator
    }

    /// Mutably borrow the wrapped bit generator.
    pub fn bit_generator_mut(&mut self) -> &mut B {
        &mut self.bit_generator
    }

    /// Consume the generator and return the wrapped bit generator.
    pub fn into_bit_generator(self) -> B {
        self.bit_generator
    }
}

impl<B: BitGenerator> Generator<B> {
    /// Fill `out` with bounded integers, mirroring
    /// `Generator.integers(low, high, size=len(out), dtype=T, endpoint=...)`.
    ///
    /// Semantics (NumPy 2.5.5):
    /// * With `high = Some(h)`, the interval is `[low, h)` when `endpoint` is
    ///   false and `[low, h]` when `endpoint` is true.
    /// * With `high = None`, `low` plays the role of `high` and the lower
    ///   bound becomes `0`; `endpoint` still applies (matching NumPy, where
    ///   `high` is reassigned before the endpoint adjustment).
    /// * Bounds are validated against the dtype's minimum and maximum. `low`
    ///   and `high` use `i128`, which can represent every endpoint for all
    ///   eight NumPy integer dtypes, including `2^64` as an exclusive upper
    ///   bound for `u64` and `-2^63`/`2^63` for `i64`.
    /// * Sampling width follows the output dtype: 8- and 16-bit dtypes use
    ///   NumPy's buffered byte/half-word draws from `next_u32`, 32-bit dtypes
    ///   use `next_u32` (with `rng == u32::MAX` returning `next_u32`
    ///   directly), and 64-bit dtypes use the `uint64` path including its
    ///   32-bit branch for `rng <= u32::MAX`.
    /// * `rng == 0` (a single-value range) consumes no random bits.
    /// * `use_masked = true` selects masked rejection; `false` selects
    ///   Lemire's method. Both match NumPy's C implementations bit-for-bit.
    ///
    /// No allocation is performed; `out` is filled in order. The internal
    /// 8/16-bit packing buffers are local to this call, matching one NumPy
    /// `random_bounded_uint{8,16}_fill` call.
    pub fn integers<T: Integer>(
        &mut self,
        low: i128,
        high: Option<i128>,
        out: &mut [T],
        endpoint: bool,
        use_masked: bool,
    ) -> Result<(), IntegerError> {
        fill_bounded(
            &mut self.bit_generator,
            low,
            high,
            out,
            endpoint,
            use_masked,
        )
    }

    /// Scalar form of [`Generator::integers`] returning one draw.
    pub fn integer<T: Integer>(
        &mut self,
        low: i128,
        high: Option<i128>,
        endpoint: bool,
        use_masked: bool,
    ) -> Result<T, IntegerError> {
        let mut out = [T::from_unsigned_bits(0); 1];
        self.integers(low, high, &mut out, endpoint, use_masked)?;
        Ok(out[0])
    }
}

impl Generator<PCG64> {
    /// Construct a `PCG64`-backed generator seeded from a `u64`, matching
    /// `np.random.default_rng(seed)` with the default PCG64 bit generator.
    pub fn from_seed_u64(seed: u64) -> Self {
        Self::new(PCG64::new(seed))
    }

    /// Construct a `PCG64`-backed generator seeded from a `u128`.
    pub fn from_seed_u128(seed: u128) -> Self {
        Self::new(PCG64::new_u128(seed))
    }
}
