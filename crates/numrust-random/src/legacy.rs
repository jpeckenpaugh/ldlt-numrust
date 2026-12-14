//! NumPy 2.5.5-compatible legacy `RandomState` (MT19937-based).
//!
//! Reference: NumPy 2.5.5 `numpy/random/mtrand.pyx`,
//! `numpy/random/_mt19937.pyx`, `numpy/random/_bounded_integers.pyx.in`,
//! `numpy/random/src/mt19937/mt19937.c`,
//! `numpy/random/src/legacy/legacy-distributions.c`, and
//! `numpy/random/src/distributions/distributions.c`.
//!
//! `RandomState` is the legacy container distinct from
//! [`crate::Generator`]: it owns an MT19937 bit generator with legacy direct
//! seeding (`init_genrand` for a scalar seed and `init_by_array` for a seed
//! sequence) and the single cached Marsaglia-polar Gaussian used by legacy
//! `normal`/`standard_normal`/`gamma`. New code should use
//! [`crate::Generator`].
//!
//! # Rust-idiomatic mapping of NumPy constructor errors
//!
//! NumPy's `RandomState(seed)` rejects negative or `>= 2**32` integer seeds
//! and empty seed sequences with `ValueError`; those are represented by
//! [`LegacySeedError`]. Unsupported seed types (`float`, `str`, `uint64`
//! ndarrays, and `SeedSequence` objects) are `TypeError`s in NumPy and are
//! compile-time type errors here: the constructors only accept integer and
//! `u32` slice seeds. There is no implicit OS-entropy seed because this crate
//! has no OS entropy source.
//!
//! # Float exactness and tolerance policy
//!
//! Integer draws, bounded `randint` outputs, `choice`/`permutation`/`shuffle`
//! index permutations, `bytes`, and all MT19937 state transitions are exact
//! on every platform. `random`/`random_sample`/`rand` values use the exact
//! IEEE-754 split 53-bit formula. `normal`/`standard_normal` and legacy
//! `gamma` call `log`/`sqrt`/`pow` from [`crate::math`] (pure Rust, a few ULP
//! from platform libm; measured up to 18 ULP on the checked-in vectors); draw
//! consumption and `has_gauss`/`cached_gaussian` state transitions are exact,
//! while final floating-point values are documented as ULP-tolerant against
//! the macOS arm64 NumPy 2.5.5 oracle.
//! Legacy `poisson` uses the same Knuth/PTRS algorithms as NumPy's
//! `random_poisson` and may change retry counts only under libm drift near a
//! rejection threshold.
//!
//! All array outputs are written into caller-provided slices or shuffled in
//! place; sampling operations do not allocate. Weighted `choice` and
//! unweighted no-replacement `choice` use [`ChoiceScratch`] for CDFs,
//! indices, and the permutation buffer.

use core::fmt;

use crate::bit_generator::{BitGenerator, StateError};
use crate::discrete::poisson_sample;
use crate::integers::{fill_bounded, gen_mask, next_bounded_uint64, Integer, IntegerError};
use crate::math::{log_f64, pow_f64, sqrt_f64};
use crate::mt19937::MT19937;
use crate::sampling::ChoiceScratch;

const N: usize = 624;

/// Error returned when constructing or reseeding a legacy [`RandomState`].
///
/// The `Display` messages reproduce the scalar `ValueError` messages raised
/// by NumPy 2.5.5's legacy seeding path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LegacySeedError {
    /// An integer seed was outside `0..=2**32 - 1`.
    SeedOutOfRange,
    /// A seed array was empty.
    EmptySeed,
}

impl fmt::Display for LegacySeedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LegacySeedError::SeedOutOfRange => f.write_str("Seed must be between 0 and 2**32 - 1"),
            LegacySeedError::EmptySeed => f.write_str("Seed must be non-empty"),
        }
    }
}

impl core::error::Error for LegacySeedError {}

/// Errors returned by legacy [`RandomState`] distribution methods.
///
/// `Display` reproduces NumPy 2.5.5 `RandomState` `ValueError` messages where
/// a direct Rust analogue exists. Slice length/scratch contracts are
/// Rust-specific extensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LegacyError {
    /// Scalar population `a <= 0` with a non-empty sample.
    NonPositivePopulation,
    /// Array population is empty with a non-empty sample.
    EmptyPopulation,
    /// Negative output shape dimension.
    NegativeDimensions,
    /// A shape dimension does not fit in `usize` or its product overflows.
    ShapeOverflow,
    /// Caller-provided slice length does not match the requested shape.
    ShapeMismatch {
        /// Expected flat length.
        expected: usize,
        /// Actual flat length.
        actual: usize,
    },
    /// `replace == false` and `size > population`.
    SampleLargerThanPopulation,
    /// `p` was not 1-D (only reachable through explicit ndim metadata).
    ProbabilitiesNot1D,
    /// `p.len() != population`.
    PopulationProbabilityMismatch,
    /// Kahan sum of `p` is NaN.
    ProbabilitiesContainNaN,
    /// An entry of `p` is negative (`-0.0` is accepted).
    ProbabilitiesNegative,
    /// `abs(sum(p) - 1) > sqrt(f64::EPSILON)`.
    ProbabilitiesSumNotOne,
    /// `replace == false` with fewer positive-probability entries than `size`.
    TooFewNonZeroProbabilities,
    /// Caller-provided scratch buffer was too short.
    ScratchTooSmall {
        /// Required length.
        needed: usize,
        /// Provided length.
        provided: usize,
    },
    /// A zero-dimensional array was passed to a sequence operation.
    ZeroDimensional,
    /// Gamma `shape` was negative or `-0.0`.
    NegativeShape,
    /// Normal/gamma `scale` was negative, `-inf`, or `-0.0`.
    NegativeScale,
    /// Poisson `lam` was negative or NaN.
    PoissonNegativeOrNanLam,
    /// Poisson `lam` exceeds the legacy 64-bit long `10 * sigma` limit.
    PoissonLamTooLarge,
}

impl fmt::Display for LegacyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LegacyError::NonPositivePopulation => {
                f.write_str("a must be greater than 0 unless no samples are taken")
            }
            LegacyError::EmptyPopulation => {
                f.write_str("'a' cannot be empty unless no samples are taken")
            }
            LegacyError::NegativeDimensions => f.write_str("Negative dimensions are not allowed"),
            LegacyError::ShapeOverflow => f.write_str("shape is too large"),
            LegacyError::ShapeMismatch { expected, actual } => {
                write!(f, "array has length {actual}, expected {expected}")
            }
            LegacyError::SampleLargerThanPopulation => {
                f.write_str("Cannot take a larger sample than population when 'replace=False'")
            }
            LegacyError::ProbabilitiesNot1D => f.write_str("'p' must be 1-dimensional"),
            LegacyError::PopulationProbabilityMismatch => {
                f.write_str("'a' and 'p' must have same size")
            }
            LegacyError::ProbabilitiesContainNaN => f.write_str("probabilities contain NaN"),
            LegacyError::ProbabilitiesNegative => f.write_str("probabilities are not non-negative"),
            LegacyError::ProbabilitiesSumNotOne => f.write_str("probabilities do not sum to 1"),
            LegacyError::TooFewNonZeroProbabilities => {
                f.write_str("Fewer non-zero entries in p than size")
            }
            LegacyError::ScratchTooSmall { needed, provided } => write!(
                f,
                "scratch buffer too small: need {needed} elements, got {provided}"
            ),
            LegacyError::ZeroDimensional => {
                f.write_str("x must be an integer or at least 1-dimensional")
            }
            LegacyError::NegativeShape => f.write_str("shape < 0"),
            LegacyError::NegativeScale => f.write_str("scale < 0"),
            LegacyError::PoissonNegativeOrNanLam => f.write_str("lam < 0 or lam is NaN"),
            LegacyError::PoissonLamTooLarge => f.write_str("lam value too large"),
        }
    }
}

impl core::error::Error for LegacyError {}

/// Options for legacy `RandomState.choice`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LegacyChoiceOptions<'a> {
    /// Sample with replacement (NumPy default `true`).
    pub replace: bool,
    /// Optional probability vector, validated with NumPy's legacy
    /// `sqrt(f64::EPSILON)` absolute-sum tolerance.
    pub probabilities: Option<&'a [f64]>,
}

impl Default for LegacyChoiceOptions<'_> {
    fn default() -> Self {
        Self {
            replace: true,
            probabilities: None,
        }
    }
}

/// Snapshot of the legacy `RandomState` state tuple.
///
/// Mirrors `RandomState.get_state()` fields: MT19937 `key[624]`, `pos`,
/// `has_gauss`, and `cached_gaussian`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LegacyState {
    /// The 624-word MT19937 state array.
    pub key: [u32; N],
    /// Current state index in `0..=624`.
    pub pos: usize,
    /// Whether the cached Gaussian is pending.
    pub has_gauss: bool,
    /// Cached second Marsaglia-polar Gaussian (reset to `+0.0` when consumed).
    pub cached_gaussian: f64,
}

/// Legacy NumPy `RandomState` (MT19937-based).
///
/// This is the frozen NumPy legacy API, distinct from [`crate::Generator`].
/// It uses MT19937 with `init_genrand`/`init_by_array` seeding, legacy
/// masked bounded-integer sampling, legacy `choice`/`permutation`/`shuffle`,
/// the Marsaglia-polar Gaussian cache, and legacy gamma/poisson algorithms.
#[derive(Clone, Debug, PartialEq)]
pub struct RandomState {
    bitgen: MT19937,
    has_gauss: bool,
    cached_gaussian: f64,
}

/// Alias emphasizing that this is NumPy's legacy `RandomState`.
pub type LegacyRandomState = RandomState;

impl RandomState {
    /// Construct from a scalar integer seed `0..=2**32 - 1`.
    ///
    /// Seeds outside that range return
    /// [`LegacySeedError::SeedOutOfRange`], matching NumPy's
    /// `ValueError: Seed must be between 0 and 2**32 - 1`.
    pub fn new(seed: u64) -> Result<Self, LegacySeedError> {
        Self::from_seed_u64(seed)
    }

    /// Construct from a scalar `u128` seed (validated to fit in `u32`).
    pub fn new_u128(seed: u128) -> Result<Self, LegacySeedError> {
        Self::from_seed_u128(seed)
    }

    /// Construct from a scalar `u32` seed (always valid).
    pub fn from_seed_u32(seed: u32) -> Self {
        Self {
            bitgen: MT19937::from_legacy_seed(seed),
            has_gauss: false,
            cached_gaussian: 0.0,
        }
    }

    /// Construct from a scalar `u64` seed, validating NumPy's range.
    pub fn from_seed_u64(seed: u64) -> Result<Self, LegacySeedError> {
        if seed > u32::MAX as u64 {
            return Err(LegacySeedError::SeedOutOfRange);
        }
        Ok(Self::from_seed_u32(seed as u32))
    }

    /// Construct from a scalar `u128` seed, validating NumPy's range.
    pub fn from_seed_u128(seed: u128) -> Result<Self, LegacySeedError> {
        if seed > u32::MAX as u128 {
            return Err(LegacySeedError::SeedOutOfRange);
        }
        Ok(Self::from_seed_u32(seed as u32))
    }

    /// Construct from a signed scalar seed, matching NumPy's negative-seed
    /// `ValueError`.
    pub fn from_seed_i64(seed: i64) -> Result<Self, LegacySeedError> {
        if seed < 0 || seed > u32::MAX as i64 {
            return Err(LegacySeedError::SeedOutOfRange);
        }
        Ok(Self::from_seed_u32(seed as u32))
    }

    /// Construct from a non-empty `u32` seed sequence using NumPy's
    /// `init_by_array` legacy seeding path.
    pub fn from_seed_words(seed: &[u32]) -> Result<Self, LegacySeedError> {
        if seed.is_empty() {
            return Err(LegacySeedError::EmptySeed);
        }
        Ok(Self {
            bitgen: MT19937::from_legacy_array(seed),
            has_gauss: false,
            cached_gaussian: 0.0,
        })
    }

    /// Alias for [`RandomState::from_seed_words`] matching `np.random.RandomState(array_like)`.
    pub fn from_seed_array(seed: &[u32]) -> Result<Self, LegacySeedError> {
        Self::from_seed_words(seed)
    }

    /// Construct from a signed integer sequence using NumPy's legacy
    /// `init_by_array` path, validating each entry is in `0..=2**32 - 1`.
    pub fn from_seed_i64_words(seed: &[i64]) -> Result<Self, LegacySeedError> {
        if seed.is_empty() {
            return Err(LegacySeedError::EmptySeed);
        }
        for &value in seed {
            if value < 0 || value > u32::MAX as i64 {
                return Err(LegacySeedError::SeedOutOfRange);
            }
        }
        Ok(Self {
            bitgen: MT19937::from_legacy_array_with(seed.len(), |j| seed[j] as u32),
            has_gauss: false,
            cached_gaussian: 0.0,
        })
    }

    /// Construct from a `u64` sequence, validating each entry fits in `u32`.
    pub fn from_seed_u64_words(seed: &[u64]) -> Result<Self, LegacySeedError> {
        if seed.is_empty() {
            return Err(LegacySeedError::EmptySeed);
        }
        for &value in seed {
            if value > u32::MAX as u64 {
                return Err(LegacySeedError::SeedOutOfRange);
            }
        }
        Ok(Self {
            bitgen: MT19937::from_legacy_array_with(seed.len(), |j| seed[j] as u32),
            has_gauss: false,
            cached_gaussian: 0.0,
        })
    }

    /// Reconstruct from raw legacy state (the `set_state` tuple fields).
    ///
    /// `pos` must be in `0..=624`; otherwise returns
    /// [`StateError::Mt19937PositionOutOfRange`].
    pub fn from_state(
        key: [u32; N],
        pos: usize,
        has_gauss: bool,
        cached_gaussian: f64,
    ) -> Result<Self, StateError> {
        let bitgen = MT19937::from_state(key, pos)?;
        Ok(Self {
            bitgen,
            has_gauss,
            cached_gaussian,
        })
    }

    /// Reconstruct from a [`LegacyState`].
    pub fn from_legacy_state(state: LegacyState) -> Result<Self, StateError> {
        Self::from_state(state.key, state.pos, state.has_gauss, state.cached_gaussian)
    }

    /// Current state snapshot (`get_state()` fields).
    pub fn state(&self) -> LegacyState {
        LegacyState {
            key: *self.bitgen.key(),
            pos: self.bitgen.pos(),
            has_gauss: self.has_gauss,
            cached_gaussian: self.cached_gaussian,
        }
    }

    /// Replace the full state after validating `pos` (`0..=624`).
    pub fn set_state(&mut self, state: LegacyState) -> Result<(), StateError> {
        let next = Self::from_legacy_state(state)?;
        *self = next;
        Ok(())
    }

    /// Replace the MT19937 key words without touching `pos` or the Gaussian
    /// cache.
    pub fn set_key(&mut self, key: [u32; N]) {
        let bitgen =
            MT19937::from_state(key, self.bitgen.pos()).expect("existing pos is always in 0..=624");
        self.bitgen = bitgen;
    }

    /// Set the MT19937 position (`0..=624`).
    pub fn set_pos(&mut self, pos: usize) -> Result<(), StateError> {
        if pos > N {
            return Err(StateError::Mt19937PositionOutOfRange(pos));
        }
        let mut updated = MT19937::from_state(*self.bitgen.key(), pos)?;
        core::mem::swap(&mut self.bitgen, &mut updated);
        Ok(())
    }

    /// Set the cached-Gaussian flag and value.
    pub fn set_gauss_cache(&mut self, has_gauss: bool, cached_gaussian: f64) {
        self.has_gauss = has_gauss;
        self.cached_gaussian = cached_gaussian;
    }

    /// Current 624-word MT19937 key.
    pub fn key(&self) -> &[u32; N] {
        self.bitgen.key()
    }

    /// Alias for [`RandomState::key`] matching the vector field name.
    pub fn key_u32(&self) -> &[u32; N] {
        self.bitgen.key()
    }

    /// Current MT19937 state index.
    pub fn pos(&self) -> usize {
        self.bitgen.pos()
    }

    /// Whether a cached Gaussian awaits consumption.
    pub fn has_gauss(&self) -> bool {
        self.has_gauss
    }

    /// Cached second polar Gaussian (`+0.0` when `has_gauss == false`).
    pub fn cached_gaussian(&self) -> f64 {
        self.cached_gaussian
    }

    /// Borrow the underlying MT19937 bit generator.
    pub fn bit_generator(&self) -> &MT19937 {
        &self.bitgen
    }

    /// Mutably borrow the underlying MT19937 bit generator.
    pub fn bit_generator_mut(&mut self) -> &mut MT19937 {
        &mut self.bitgen
    }

    /// Reseed with a scalar `u32`, resetting the Gaussian cache.
    pub fn seed_u32(&mut self, seed: u32) {
        self.bitgen = MT19937::from_legacy_seed(seed);
        self.has_gauss = false;
        self.cached_gaussian = 0.0;
    }

    /// Reseed with a scalar `u64`, matching `RandomState.seed(seed)`.
    pub fn seed(&mut self, seed: u64) -> Result<(), LegacySeedError> {
        if seed > u32::MAX as u64 {
            return Err(LegacySeedError::SeedOutOfRange);
        }
        self.seed_u32(seed as u32);
        Ok(())
    }

    /// Reseed from a `u128` scalar seed.
    pub fn seed_u128(&mut self, seed: u128) -> Result<(), LegacySeedError> {
        if seed > u32::MAX as u128 {
            return Err(LegacySeedError::SeedOutOfRange);
        }
        self.seed_u32(seed as u32);
        Ok(())
    }

    /// Reseed from a signed scalar seed.
    pub fn seed_i64(&mut self, seed: i64) -> Result<(), LegacySeedError> {
        if seed < 0 || seed > u32::MAX as i64 {
            return Err(LegacySeedError::SeedOutOfRange);
        }
        self.seed_u32(seed as u32);
        Ok(())
    }

    /// Reseed from a non-empty `u32` sequence (`init_by_array`).
    pub fn seed_words(&mut self, seed: &[u32]) -> Result<(), LegacySeedError> {
        if seed.is_empty() {
            return Err(LegacySeedError::EmptySeed);
        }
        self.bitgen = MT19937::from_legacy_array(seed);
        self.has_gauss = false;
        self.cached_gaussian = 0.0;
        Ok(())
    }

    #[inline]
    fn reset_cached_after_pop(&mut self) -> f64 {
        let value = self.cached_gaussian;
        self.has_gauss = false;
        self.cached_gaussian = 0.0;
        value
    }

    /// Legacy Marsaglia-polar Gaussian (`legacy_gauss`).
    fn legacy_gauss(&mut self) -> f64 {
        if self.has_gauss {
            return self.reset_cached_after_pop();
        }
        loop {
            let x1 = 2.0 * self.bitgen.next_double() - 1.0;
            let x2 = 2.0 * self.bitgen.next_double() - 1.0;
            let r2 = x1 * x1 + x2 * x2;
            if r2 >= 1.0 || r2 == 0.0 {
                continue;
            }
            let f = sqrt_f64((-2.0 * log_f64(r2)) / r2);
            self.cached_gaussian = f * x1;
            self.has_gauss = true;
            return f * x2;
        }
    }

    /// Legacy inverse-CDF standard exponential (`-log(1 - U)`).
    fn legacy_standard_exponential(&mut self) -> f64 {
        -log_f64(1.0 - self.bitgen.next_double())
    }

    /// Legacy `standard_gamma` (Marsaglia-Tsang / rejection, with polar
    /// Gaussian cache for `shape > 1`).
    fn legacy_standard_gamma(&mut self, shape: f64) -> f64 {
        if shape == 1.0 {
            self.legacy_standard_exponential()
        } else if shape == 0.0 {
            0.0
        } else if shape < 1.0 {
            loop {
                let u = self.bitgen.next_double();
                let v = self.legacy_standard_exponential();
                if u <= 1.0 - shape {
                    let x = pow_f64(u, 1.0 / shape);
                    if x <= v {
                        return x;
                    }
                } else {
                    let y = -log_f64((1.0 - u) / shape);
                    let x = pow_f64(1.0 - shape + shape * y, 1.0 / shape);
                    if x <= v + y {
                        return x;
                    }
                }
            }
        } else {
            let b = shape - 1.0 / 3.0;
            let c = 1.0 / sqrt_f64(9.0 * b);
            loop {
                let mut x;
                let mut v;
                loop {
                    x = self.legacy_gauss();
                    v = 1.0 + c * x;
                    if v > 0.0 {
                        break;
                    }
                }
                v = v * v * v;
                let u = self.bitgen.next_double();
                if u < 1.0 - 0.0331 * (x * x) * (x * x) {
                    return b * v;
                }
                if log_f64(u) < 0.5 * x * x + b * (1.0 - v + log_f64(v)) {
                    return b * v;
                }
            }
        }
    }

    /// Fill `out` with legacy `random`/`random_sample` values in `[0, 1)`.
    pub fn random(&mut self, out: &mut [f64]) {
        for slot in out.iter_mut() {
            *slot = self.bitgen.next_double();
        }
    }

    /// Alias for [`RandomState::random`] (`random_sample`).
    pub fn random_sample(&mut self, out: &mut [f64]) {
        self.random(out);
    }

    /// Scalar legacy `random`/`random_sample` draw.
    pub fn random_one(&mut self) -> f64 {
        self.bitgen.next_double()
    }

    /// Alias for [`RandomState::random_one`] (`random_sample`).
    pub fn random_sample_one(&mut self) -> f64 {
        self.random_one()
    }

    /// Fill `out` like legacy `rand(shape=len(out))`.
    pub fn rand(&mut self, out: &mut [f64]) {
        self.random(out);
    }

    /// Scalar legacy `rand()`.
    pub fn rand_one(&mut self) -> f64 {
        self.random_one()
    }

    /// Fill `out` like legacy `randint(low, high, size=len(out), dtype=T)`
    /// with half-open `[low, high)` (or `[0, low)` when `high` is `None`).
    ///
    /// Uses NumPy's legacy masked rejection (`use_masked=true`) and buffered
    /// 8/16-bit draws via [`fill_bounded`].
    pub fn randint<T: Integer>(
        &mut self,
        low: i128,
        high: Option<i128>,
        out: &mut [T],
    ) -> Result<(), IntegerError> {
        self.randint_endpoint(low, high, out, false)
    }

    /// Legacy bounded integer fill with explicit `endpoint` flag.
    ///
    /// `endpoint = false` matches public `RandomState.randint`; `true`
    /// samples the closed interval `[low, high]` like the internal
    /// `_rand_*` `closed=True` path.
    pub fn randint_endpoint<T: Integer>(
        &mut self,
        low: i128,
        high: Option<i128>,
        out: &mut [T],
        endpoint: bool,
    ) -> Result<(), IntegerError> {
        fill_bounded(&mut self.bitgen, low, high, out, endpoint, true)
    }

    /// Scalar form of [`RandomState::randint`].
    pub fn randint_one<T: Integer>(
        &mut self,
        low: i128,
        high: Option<i128>,
    ) -> Result<T, IntegerError> {
        let mut out = [T::from_unsigned_bits(0); 1];
        self.randint(low, high, &mut out)?;
        Ok(out[0])
    }

    /// Legacy deprecated `random_integers(low, high, size=len(out))` for
    /// `i64` (`long`) output.
    ///
    /// Samples the closed interval `[low, high]`; when `high` is `None`,
    /// samples `[1, low]` (NumPy's legacy default). Implemented via
    /// `randint(low, high + 1)` with `i128` intermediate arithmetic.
    pub fn random_integers(
        &mut self,
        low: i64,
        high: Option<i64>,
        out: &mut [i64],
    ) -> Result<(), IntegerError> {
        let (low, high_exclusive) = match high {
            None => (1i128, low as i128 + 1),
            Some(high) => (low as i128, high as i128 + 1),
        };
        self.randint(low, Some(high_exclusive), out)
    }

    /// Scalar form of [`RandomState::random_integers`].
    pub fn random_integers_one(
        &mut self,
        low: i64,
        high: Option<i64>,
    ) -> Result<i64, IntegerError> {
        let mut out = [0i64; 1];
        self.random_integers(low, high, &mut out)?;
        Ok(out[0])
    }

    /// Legacy `bytes(length = out.len())`.
    ///
    /// Mirrors `RandomState.bytes`: `n_uint32 = ((length - 1) // 4 + 1)` with
    /// C truncating division, so `length == 0` still consumes one `uint32`
    /// (leaving `pos == 1` after a fresh seed). Words are packed
    /// little-endian and truncated to `out.len()` bytes.
    pub fn bytes(&mut self, out: &mut [u8]) {
        let n_uint32 = if out.is_empty() {
            1
        } else {
            (out.len() - 1) / 4 + 1
        };
        let mut pos = 0usize;
        for _ in 0..n_uint32 {
            let word = self.bitgen.next_u32().to_le_bytes();
            if pos < out.len() {
                let take = core::cmp::min(4, out.len() - pos);
                out[pos..pos + take].copy_from_slice(&word[..take]);
                pos += take;
            }
        }
    }

    #[inline]
    fn random_interval_usize(&mut self, maximum: usize) -> usize {
        legacy_random_interval(&mut self.bitgen, maximum)
    }

    /// In-place legacy `RandomState.shuffle(x)` for a 1-D slice.
    pub fn shuffle<T>(&mut self, values: &mut [T]) {
        for i in (1..values.len()).rev() {
            let j = self.random_interval_usize(i);
            values.swap(i, j);
        }
    }

    /// In-place legacy `RandomState.shuffle(x)` along axis 0 of a row-major
    /// array with the given shape.
    ///
    /// Legacy `shuffle` only permutes the first axis. Empty arrays are
    /// no-ops with no draws; rank-1 is equivalent to [`RandomState::shuffle`].
    pub fn shuffle_axis0<T>(
        &mut self,
        values: &mut [T],
        shape: &[usize],
    ) -> Result<(), LegacyError> {
        if shape.is_empty() {
            return Err(LegacyError::ZeroDimensional);
        }
        let expected = product_usize(shape)?;
        if values.len() != expected {
            return Err(LegacyError::ShapeMismatch {
                expected,
                actual: values.len(),
            });
        }
        if values.is_empty() {
            return Ok(());
        }
        let rows = shape[0];
        let row_len = expected / rows;
        for i in (1..rows).rev() {
            let j = self.random_interval_usize(i);
            if i != j && row_len > 0 {
                let (a, b) = if i < j {
                    (i * row_len, j * row_len)
                } else {
                    (j * row_len, i * row_len)
                };
                // Swap row blocks without allocating.
                for offset in 0..row_len {
                    values.swap(a + offset, b + offset);
                }
            }
        }
        Ok(())
    }

    /// Fill `out` like `permutation(n)` for integer `n`.
    ///
    /// Negative `n` produces an empty permutation (matching `np.arange(n)`);
    /// `out` must have length `max(n, 0)`.
    pub fn permutation_range(&mut self, n: i64, out: &mut [usize]) -> Result<(), LegacyError> {
        let expected = if n < 0 { 0 } else { n as usize };
        if out.len() != expected {
            return Err(LegacyError::ShapeMismatch {
                expected,
                actual: out.len(),
            });
        }
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = i;
        }
        self.shuffle(out);
        Ok(())
    }

    /// Copy 1-D `values` into `out` and shuffle (`permutation(values)`).
    pub fn permutation<T: Copy>(&mut self, values: &[T], out: &mut [T]) -> Result<(), LegacyError> {
        if out.len() != values.len() {
            return Err(LegacyError::ShapeMismatch {
                expected: values.len(),
                actual: out.len(),
            });
        }
        out.copy_from_slice(values);
        self.shuffle(out);
        Ok(())
    }

    /// Copy a row-major array and permute along axis 0 like
    /// `RandomState.permutation(arr)`.
    ///
    /// For rank >= 2 NumPy shuffles an index vector of length `shape[0]`
    /// before indexing, so even an array with zero total elements consumes
    /// those row-shuffle draws; this method reproduces that stream behavior.
    pub fn permutation_axis0<T: Copy>(
        &mut self,
        values: &[T],
        shape: &[usize],
        out: &mut [T],
    ) -> Result<(), LegacyError> {
        if shape.is_empty() {
            return Err(LegacyError::ZeroDimensional);
        }
        let expected = product_usize(shape)?;
        if values.len() != expected {
            return Err(LegacyError::ShapeMismatch {
                expected,
                actual: values.len(),
            });
        }
        if out.len() != expected {
            return Err(LegacyError::ShapeMismatch {
                expected,
                actual: out.len(),
            });
        }
        if shape.len() == 1 {
            out.copy_from_slice(values);
            self.shuffle(out);
            return Ok(());
        }
        out.copy_from_slice(values);
        let rows = shape[0];
        let row_len = expected.checked_div(rows).unwrap_or(0);
        for i in (1..rows).rev() {
            let j = self.random_interval_usize(i);
            if i != j && row_len > 0 {
                let (a, b) = if i < j {
                    (i * row_len, j * row_len)
                } else {
                    (j * row_len, i * row_len)
                };
                for offset in 0..row_len {
                    out.swap(a + offset, b + offset);
                }
            }
        }
        Ok(())
    }

    /// Legacy `choice(a=population, ...)` for scalar population, writing
    /// sampled indices into `out`.
    ///
    /// `size_dims` is the output shape (`&[]` for scalar `size=None`, `&[n]`
    /// for 1-D). Arguments are validated in NumPy legacy order, then sampling
    /// uses legacy algorithms:
    /// * unweighted with replacement: `randint(0, population, dtype=long)`
    ///   masked rejection;
    /// * weighted with replacement: `random_sample` uniforms and right-side
    ///   `searchsorted` over the normalized CDF;
    /// * unweighted without replacement: `permutation(population)[:size]`
    ///   (requires `scratch.tail.len() >= population`);
    /// * weighted without replacement: batched `rand(size - n_uniq)` draws
    ///   with CDF recomputation and first-occurrence deduplication
    ///   (requires `scratch.cdf.len() >= population`).
    pub fn choice_range(
        &mut self,
        population: i128,
        size_dims: &[i64],
        options: LegacyChoiceOptions<'_>,
        out: &mut [usize],
        scratch: ChoiceScratch<'_>,
    ) -> Result<(), LegacyError> {
        let count = sample_count_from_dims(size_dims)?;
        if out.len() != count {
            return Err(LegacyError::ShapeMismatch {
                expected: count,
                actual: out.len(),
            });
        }
        let pop_size = if population <= 0 {
            if count > 0 {
                return Err(LegacyError::NonPositivePopulation);
            }
            0
        } else {
            usize::try_from(population).map_err(|_| LegacyError::ShapeOverflow)?
        };
        let ChoiceScratch {
            indices: _,
            cdf,
            tail,
        } = scratch;
        legacy_choice_indices_into(&mut self.bitgen, pop_size, options, out, cdf, tail)
    }

    /// Legacy `choice` over a 1-D array population, filling `out` with
    /// sampled elements.
    ///
    /// `scratch.indices` must have length at least the sample count (used for
    /// sampled population indices); `scratch.cdf`/`scratch.tail` follow
    /// [`RandomState::choice_range`].
    pub fn choice_array_1d<T: Copy>(
        &mut self,
        population: &[T],
        size_dims: &[i64],
        options: LegacyChoiceOptions<'_>,
        out: &mut [T],
        scratch: ChoiceScratch<'_>,
    ) -> Result<(), LegacyError> {
        let count = sample_count_from_dims(size_dims)?;
        if out.len() != count {
            return Err(LegacyError::ShapeMismatch {
                expected: count,
                actual: out.len(),
            });
        }
        let pop_size = population.len();
        if pop_size == 0 && count > 0 {
            return Err(LegacyError::EmptyPopulation);
        }
        let ChoiceScratch { indices, cdf, tail } = scratch;
        if indices.len() < count {
            return Err(LegacyError::ScratchTooSmall {
                needed: count,
                provided: indices.len(),
            });
        }
        let index_out = &mut indices[..count];
        legacy_choice_indices_into(&mut self.bitgen, pop_size, options, index_out, cdf, tail)?;
        for (slot, &index) in out.iter_mut().zip(index_out.iter()) {
            *slot = population[index];
        }
        Ok(())
    }

    /// Standard normal fill (`legacy_gauss`, cached polar Gaussian).
    pub fn standard_normal(&mut self, out: &mut [f64]) {
        for slot in out.iter_mut() {
            *slot = self.legacy_gauss();
        }
    }

    /// Scalar `standard_normal`.
    pub fn standard_normal_one(&mut self) -> f64 {
        self.legacy_gauss()
    }

    /// Normal fill `loc + scale * standard_normal` with legacy validation and
    /// cached polar Gaussian.
    pub fn normal(&mut self, loc: f64, scale: f64, out: &mut [f64]) -> Result<(), LegacyError> {
        validate_non_negative_scale(scale)?;
        for slot in out.iter_mut() {
            let g = self.legacy_gauss();
            *slot = loc + scale * g;
        }
        Ok(())
    }

    /// Scalar `normal`.
    pub fn normal_one(&mut self, loc: f64, scale: f64) -> Result<f64, LegacyError> {
        validate_non_negative_scale(scale)?;
        let g = self.legacy_gauss();
        Ok(loc + scale * g)
    }

    /// Legacy gamma fill (`scale * legacy_standard_gamma`).
    pub fn gamma(&mut self, shape: f64, scale: f64, out: &mut [f64]) -> Result<(), LegacyError> {
        validate_non_negative_shape(shape)?;
        validate_non_negative_scale(scale)?;
        for slot in out.iter_mut() {
            *slot = scale * self.legacy_standard_gamma(shape);
        }
        Ok(())
    }

    /// Scalar `gamma`.
    pub fn gamma_one(&mut self, shape: f64, scale: f64) -> Result<f64, LegacyError> {
        validate_non_negative_shape(shape)?;
        validate_non_negative_scale(scale)?;
        Ok(scale * self.legacy_standard_gamma(shape))
    }

    /// Legacy `poisson` fill (`random_poisson`: Knuth below 10, PTRS at or
    /// above 10, zero without drawing for `lam == 0`).
    pub fn poisson(&mut self, lam: f64, out: &mut [i64]) -> Result<(), LegacyError> {
        validate_legacy_poisson(lam)?;
        for slot in out.iter_mut() {
            *slot = poisson_sample(&mut self.bitgen, lam);
        }
        Ok(())
    }

    /// Scalar legacy `poisson`.
    pub fn poisson_one(&mut self, lam: f64) -> Result<i64, LegacyError> {
        validate_legacy_poisson(lam)?;
        Ok(poisson_sample(&mut self.bitgen, lam))
    }
}

impl BitGenerator for RandomState {
    fn next_u32(&mut self) -> u32 {
        self.bitgen.next_u32()
    }

    fn next_u64(&mut self) -> u64 {
        self.bitgen.next_u64()
    }

    fn has_uint32(&self) -> bool {
        false
    }

    fn uinteger(&self) -> u32 {
        0
    }

    fn next_double(&mut self) -> f64 {
        self.bitgen.next_double()
    }
}

fn product_usize(shape: &[usize]) -> Result<usize, LegacyError> {
    let mut product = 1usize;
    for &dim in shape {
        product = product.checked_mul(dim).ok_or(LegacyError::ShapeOverflow)?;
    }
    Ok(product)
}

fn sample_count_from_dims(size_dims: &[i64]) -> Result<usize, LegacyError> {
    let mut count = 1usize;
    for &dim in size_dims {
        if dim < 0 {
            return Err(LegacyError::NegativeDimensions);
        }
        let dim_usize = usize::try_from(dim).map_err(|_| LegacyError::ShapeOverflow)?;
        count = count
            .checked_mul(dim_usize)
            .ok_or(LegacyError::ShapeOverflow)?;
    }
    Ok(count)
}

#[inline]
fn validate_non_negative_scale(scale: f64) -> Result<(), LegacyError> {
    if scale.is_nan() || !scale.is_sign_negative() {
        Ok(())
    } else {
        Err(LegacyError::NegativeScale)
    }
}

#[inline]
fn validate_non_negative_shape(shape: f64) -> Result<(), LegacyError> {
    if shape.is_nan() || !shape.is_sign_negative() {
        Ok(())
    } else {
        Err(LegacyError::NegativeShape)
    }
}

/// `LEGACY_POISSON_LAM_MAX` on the 64-bit oracle platform: `i64::MAX -
/// sqrt(i64::MAX) * 10`.
const LEGACY_POISSON_LAM_MAX: f64 = 9.223372006484771e18;

#[inline]
fn validate_legacy_poisson(lam: f64) -> Result<(), LegacyError> {
    if lam.is_nan() || lam < 0.0 {
        return Err(LegacyError::PoissonNegativeOrNanLam);
    }
    if lam > LEGACY_POISSON_LAM_MAX {
        return Err(LegacyError::PoissonLamTooLarge);
    }
    Ok(())
}

const ATOL_F64: f64 = 1.490_116_119_384_765_6e-8;

fn kahan_sum(values: &[f64]) -> f64 {
    let mut sum = 0.0f64;
    let mut compensation = 0.0f64;
    for &value in values {
        let y = value - compensation;
        let t = sum + y;
        compensation = (t - sum) - y;
        sum = t;
    }
    sum
}

fn validate_legacy_probabilities(p: &[f64], pop_size: usize) -> Result<(), LegacyError> {
    if p.len() != pop_size {
        return Err(LegacyError::PopulationProbabilityMismatch);
    }
    let p_sum = kahan_sum(p);
    if p_sum.is_nan() {
        return Err(LegacyError::ProbabilitiesContainNaN);
    }
    if p.iter().any(|&value| value < 0.0) {
        return Err(LegacyError::ProbabilitiesNegative);
    }
    if (p_sum - 1.0).abs() > ATOL_F64 {
        return Err(LegacyError::ProbabilitiesSumNotOne);
    }
    Ok(())
}

/// `numpy.searchsorted(cdf, value, side="right")`.
fn searchsorted_right(cdf: &[f64], value: f64) -> usize {
    let mut lo = 0usize;
    let mut hi = cdf.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if value < cdf[mid] {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

fn build_legacy_cdf(
    p: &[f64],
    found: &[usize],
    cdf_scratch: &mut [f64],
) -> Result<(), LegacyError> {
    let pop_size = p.len();
    if cdf_scratch.len() < pop_size {
        return Err(LegacyError::ScratchTooSmall {
            needed: pop_size,
            provided: cdf_scratch.len(),
        });
    }
    let cdf = &mut cdf_scratch[..pop_size];
    let mut acc = 0.0f64;
    for (i, slot) in cdf.iter_mut().enumerate() {
        if !found.contains(&i) {
            acc += p[i];
        }
        *slot = acc;
    }
    let total = acc;
    for slot in cdf.iter_mut() {
        *slot /= total;
    }
    Ok(())
}

fn legacy_random_interval(bitgen: &mut MT19937, maximum: usize) -> usize {
    if maximum == 0 {
        return 0;
    }
    let maximum_u64 = maximum as u64;
    let mask = gen_mask(maximum_u64);
    if maximum_u64 <= u32::MAX as u64 {
        loop {
            let value = (bitgen.next_u32() as u64) & mask;
            if value <= maximum_u64 {
                return value as usize;
            }
        }
    } else {
        loop {
            let value = bitgen.next_u64() & mask;
            if value <= maximum_u64 {
                return value as usize;
            }
        }
    }
}

fn legacy_choice_indices_into(
    bitgen: &mut MT19937,
    pop_size: usize,
    options: LegacyChoiceOptions<'_>,
    index_out: &mut [usize],
    cdf_scratch: &mut [f64],
    tail_scratch: &mut [usize],
) -> Result<(), LegacyError> {
    let count = index_out.len();
    if let Some(p) = options.probabilities {
        validate_legacy_probabilities(p, pop_size)?;
        if !options.replace && count > pop_size {
            return Err(LegacyError::SampleLargerThanPopulation);
        }
        if !options.replace {
            let positive = p.iter().filter(|&&value| value > 0.0).count();
            if positive < count {
                return Err(LegacyError::TooFewNonZeroProbabilities);
            }
        }
        if count == 0 {
            return Ok(());
        }
        if options.replace {
            build_legacy_cdf(p, &[], cdf_scratch)?;
            let cdf = &cdf_scratch[..pop_size];
            for slot in index_out.iter_mut() {
                let u = bitgen.next_double();
                *slot = searchsorted_right(cdf, u);
            }
        } else {
            let mut n_uniq = 0usize;
            while n_uniq < count {
                let remaining = count - n_uniq;
                build_legacy_cdf(p, &index_out[..n_uniq], cdf_scratch)?;
                let cdf = &cdf_scratch[..pop_size];
                let mut added = 0usize;
                for _ in 0..remaining {
                    let u = bitgen.next_double();
                    let candidate = searchsorted_right(cdf, u);
                    if !index_out[..n_uniq + added].contains(&candidate) {
                        index_out[n_uniq + added] = candidate;
                        added += 1;
                    }
                }
                n_uniq += added;
            }
        }
        return Ok(());
    }

    if options.replace {
        if pop_size == 0 {
            return Ok(());
        }
        let rng = (pop_size - 1) as u64;
        for slot in index_out.iter_mut() {
            *slot = next_bounded_uint64(bitgen, 0, rng, true) as usize;
        }
        return Ok(());
    }

    if count > pop_size {
        return Err(LegacyError::SampleLargerThanPopulation);
    }
    if count == 0 {
        return Ok(());
    }
    // Legacy no-replacement unweighted is `permutation(pop_size)[:size]`.
    if tail_scratch.len() < pop_size {
        return Err(LegacyError::ScratchTooSmall {
            needed: pop_size,
            provided: tail_scratch.len(),
        });
    }
    let perm = &mut tail_scratch[..pop_size];
    for (i, slot) in perm.iter_mut().enumerate() {
        *slot = i;
    }
    for i in (1..pop_size).rev() {
        let j = legacy_random_interval(bitgen, i);
        perm.swap(i, j);
    }
    index_out.copy_from_slice(&perm[..count]);
    Ok(())
}
