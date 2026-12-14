//! Port of NumPy's `MT19937` bit generator.
//!
//! Reference: NumPy 2.5.5 `numpy/random/_mt19937.pyx` and
//! `numpy/random/src/mt19937/mt19937.{c,h}`.
//!
//! `BitGenerator`-style seeding fills the 624-word state from
//! `SeedSequence.generate_state(624, uint32)`, forces `key[0] = 0x80000000`,
//! and starts at `pos = 623`. The legacy direct-seeding `RandomState` path
//! (`init_genrand`/`init_by_array`) is separate.

use crate::bit_generator::{BitGenerator, StateError};
use crate::seed_sequence::SeedSequence;

const N: usize = 624;
const M: usize = 397;
const MATRIX_A: u32 = 0x9908_b0df;
const UPPER_MASK: u32 = 0x8000_0000;
const LOWER_MASK: u32 = 0x7fff_ffff;
const STATE_LEN: usize = N;

/// Mersenne Twister MT19937 with NumPy's state layout (`key[624]`, `pos`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MT19937 {
    key: [u32; N],
    pos: usize,
}

impl MT19937 {
    /// Seed from a `u64` like `np.random.MT19937(seed)`.
    pub fn new(seed: u64) -> Self {
        let ss = SeedSequence::<4>::from_u64(seed)
            .expect("pool size 4 satisfies SeedSequence's minimum");
        Self::from_seed_sequence(&ss)
    }

    /// Seed from a `u128` like `np.random.MT19937(seed)`.
    pub fn new_u128(seed: u128) -> Self {
        let ss = SeedSequence::<4>::from_u128(seed)
            .expect("pool size 4 satisfies SeedSequence's minimum");
        Self::from_seed_sequence(&ss)
    }

    /// Seed from any `SeedSequence` with pool size `POOL_SIZE`.
    pub fn from_seed_sequence<const POOL_SIZE: usize>(ss: &SeedSequence<POOL_SIZE>) -> Self {
        let mut key = [0u32; N];
        ss.generate_state_u32(&mut key);
        // NumPy 2.5.5 `_mt19937.pyx`: key[0] is forced to 0x80000000 and
        // key[1..] comes from the SeedSequence output; pos is left at 623.
        key[0] = 0x8000_0000;
        Self { key, pos: N - 1 }
    }

    /// Legacy `RandomState(seed)` direct seeding (`init_genrand` /
    /// `mt19937_seed`): `key[0] = seed`, recurrence with `+ i`, `pos = 624`.
    pub(crate) fn from_legacy_seed(seed: u32) -> Self {
        let mut key = [0u32; N];
        key[0] = seed;
        for i in 1..N {
            key[i] = 1_812_433_253u32
                .wrapping_mul(key[i - 1] ^ (key[i - 1] >> 30))
                .wrapping_add(i as u32);
        }
        Self { key, pos: N }
    }

    /// Legacy `RandomState(array_seed)` seeding (`mt19937_init_by_array`).
    ///
    /// `init_key` must be non-empty.
    pub(crate) fn from_legacy_array(init_key: &[u32]) -> Self {
        debug_assert!(!init_key.is_empty());
        Self::from_legacy_array_with(init_key.len(), |j| init_key[j])
    }

    /// Legacy `init_by_array` seeding with an indexable seed accessor.
    ///
    /// This supports arbitrarily long seed sequences without allocating.
    pub(crate) fn from_legacy_array_with<F: Fn(usize) -> u32>(
        key_length: usize,
        key_at: F,
    ) -> Self {
        debug_assert!(key_length > 0);
        let mut key = [0u32; N];
        key[0] = 19_650_218u32;
        for i in 1..N {
            key[i] = 1_812_433_253u32
                .wrapping_mul(key[i - 1] ^ (key[i - 1] >> 30))
                .wrapping_add(i as u32);
        }
        let mut i = 1usize;
        let mut j = 0usize;
        let k = if N > key_length { N } else { key_length };
        for _ in 0..k {
            let mixed = key[i - 1] ^ (key[i - 1] >> 30);
            key[i] = (key[i] ^ mixed.wrapping_mul(1_664_525u32))
                .wrapping_add(key_at(j))
                .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= N {
                key[0] = key[N - 1];
                i = 1;
            }
            if j >= key_length {
                j = 0;
            }
        }
        for _ in 0..(N - 1) {
            let mixed = key[i - 1] ^ (key[i - 1] >> 30);
            key[i] = (key[i] ^ mixed.wrapping_mul(1_566_083_941u32)).wrapping_sub(i as u32);
            i += 1;
            if i >= N {
                key[0] = key[N - 1];
                i = 1;
            }
        }
        key[0] = 0x8000_0000u32;
        Self { key, pos: N }
    }

    /// Reconstruct from raw state, matching NumPy's `state` setter.
    ///
    /// `pos` must be in `0..=624`; otherwise returns
    /// [`StateError::Mt19937PositionOutOfRange`].
    pub fn from_state(key: [u32; N], pos: usize) -> Result<Self, StateError> {
        if pos > STATE_LEN {
            return Err(StateError::Mt19937PositionOutOfRange(pos));
        }
        Ok(Self { key, pos })
    }

    /// Current 624-word state, matching NumPy's `state['state']['key']`.
    pub fn key(&self) -> &[u32; N] {
        &self.key
    }

    /// Alias for [`MT19937::key`] matching the normalized vector field name.
    pub fn key_u32(&self) -> &[u32; N] {
        &self.key
    }

    /// Current state index, matching NumPy's `state['state']['pos']`.
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Current cached-32-bit flag (always `false` for MT19937).
    pub fn has_uint32(&self) -> bool {
        false
    }

    /// Current cached-32-bit value (always `0` for MT19937).
    pub fn uinteger(&self) -> u32 {
        0
    }

    #[inline]
    fn generate(&mut self) {
        for i in 0..(N - M) {
            let y = (self.key[i] & UPPER_MASK) | (self.key[i + 1] & LOWER_MASK);
            self.key[i] = self.key[i + M] ^ (y >> 1) ^ if y & 1 != 0 { MATRIX_A } else { 0 };
        }
        for i in (N - M)..(N - 1) {
            let y = (self.key[i] & UPPER_MASK) | (self.key[i + 1] & LOWER_MASK);
            self.key[i] = self.key[i - (N - M)] ^ (y >> 1) ^ if y & 1 != 0 { MATRIX_A } else { 0 };
        }
        let y = (self.key[N - 1] & UPPER_MASK) | (self.key[0] & LOWER_MASK);
        self.key[N - 1] = self.key[M - 1] ^ (y >> 1) ^ if y & 1 != 0 { MATRIX_A } else { 0 };
        self.pos = 0;
    }

    /// Next raw 32-bit output (`mt19937_next32` / `random_raw`).
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        if self.pos == STATE_LEN {
            self.generate();
        }
        let mut y = self.key[self.pos];
        self.pos += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    /// Next raw 64-bit output (`mt19937_next64`): two consecutive 32-bit
    /// draws combined as `(w0 << 32) | w1`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        ((self.next_u32() as u64) << 32) | (self.next_u32() as u64)
    }

    /// NumPy's legacy MT19937 `next_double`: 53-bit split from two 32-bit
    /// draws, `((a >> 5) * 2^26 + (b >> 6)) / 2^53`.
    #[inline]
    pub fn next_double(&mut self) -> f64 {
        let a = self.next_u32() >> 5;
        let b = self.next_u32() >> 6;
        ((a as f64) * 67_108_864.0 + (b as f64)) / 9_007_199_254_740_992.0
    }
}

impl BitGenerator for MT19937 {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        MT19937::next_u64(self)
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        MT19937::next_u32(self)
    }

    #[inline]
    fn has_uint32(&self) -> bool {
        MT19937::has_uint32(self)
    }

    #[inline]
    fn uinteger(&self) -> u32 {
        MT19937::uinteger(self)
    }

    #[inline]
    fn next_double(&mut self) -> f64 {
        MT19937::next_double(self)
    }
}
