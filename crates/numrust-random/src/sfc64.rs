//! Port of NumPy's `SFC64` bit generator.
//!
//! Reference: NumPy 2.5.5 `numpy/random/_sfc64.pyx` and
//! `numpy/random/src/sfc64/sfc64.{c,h}`.

use crate::bit_generator::BitGenerator;
use crate::seed_sequence::SeedSequence;

/// Small Fast Chaotic x64 generator with NumPy's 4-word state and cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SFC64 {
    state: [u64; 4],
    has_uint32: bool,
    uinteger: u32,
}

impl SFC64 {
    /// Seed from a `u64` like `np.random.SFC64(seed)`.
    pub fn new(seed: u64) -> Self {
        let ss = SeedSequence::<4>::from_u64(seed)
            .expect("pool size 4 satisfies SeedSequence's minimum");
        Self::from_seed_sequence(&ss)
    }

    /// Seed from a `u128` like `np.random.SFC64(seed)`.
    pub fn new_u128(seed: u128) -> Self {
        let ss = SeedSequence::<4>::from_u128(seed)
            .expect("pool size 4 satisfies SeedSequence's minimum");
        Self::from_seed_sequence(&ss)
    }

    /// Seed from any `SeedSequence` with pool size `POOL_SIZE`.
    ///
    /// NumPy's `sfc64_set_seed` places the three generated words in
    /// `s[0..3]`, sets `s[3] = 1`, and iterates the generator 12 times.
    pub fn from_seed_sequence<const POOL_SIZE: usize>(ss: &SeedSequence<POOL_SIZE>) -> Self {
        let mut seed = [0u64; 3];
        ss.generate_state_u64(&mut seed);
        Self::from_seed_words(seed)
    }

    /// Seed from the three generated words, matching `sfc64_set_seed`.
    pub fn from_seed_words(seed: [u64; 3]) -> Self {
        let mut rng = Self {
            state: [seed[0], seed[1], seed[2], 1],
            has_uint32: false,
            uinteger: 0,
        };
        for _ in 0..12 {
            let _ = SFC64::next_u64(&mut rng);
        }
        rng.has_uint32 = false;
        rng.uinteger = 0;
        rng
    }

    /// Reconstruct from raw state, matching NumPy's `state` setter.
    pub fn from_state(state: [u64; 4], has_uint32: bool, uinteger: u32) -> Self {
        Self {
            state,
            has_uint32,
            uinteger,
        }
    }

    /// Current state `[a, b, c, counter]` (`state['state']['state']`).
    pub fn state(&self) -> &[u64; 4] {
        &self.state
    }

    /// Alias for [`SFC64::state`] matching the normalized vector name.
    pub fn state_u64(&self) -> &[u64; 4] {
        &self.state
    }

    /// Cached high 32-bit half flag from `sfc64_next32`.
    pub fn has_uint32(&self) -> bool {
        self.has_uint32
    }

    /// Cached high 32-bit half from `sfc64_next32`.
    pub fn uinteger(&self) -> u32 {
        self.uinteger
    }

    #[inline]
    fn next_word(&mut self) -> u64 {
        let s = &mut self.state;
        let tmp = s[0].wrapping_add(s[1]).wrapping_add(s[3]);
        s[3] = s[3].wrapping_add(1);
        s[0] = s[1] ^ (s[1] >> 11);
        s[1] = s[2].wrapping_add(s[2] << 3);
        s[2] = s[2].rotate_left(24).wrapping_add(tmp);
        tmp
    }

    /// Next raw 64-bit output (`sfc64_next64` / `random_raw`).
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.next_word()
    }

    /// Next raw 32-bit output (`sfc64_next32`), low word first with the high
    /// word cached.
    pub fn next_u32(&mut self) -> u32 {
        if self.has_uint32 {
            self.has_uint32 = false;
            return self.uinteger;
        }
        let next = self.next_word();
        self.has_uint32 = true;
        self.uinteger = (next >> 32) as u32;
        next as u32
    }
}

impl BitGenerator for SFC64 {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        SFC64::next_u64(self)
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        SFC64::next_u32(self)
    }

    #[inline]
    fn has_uint32(&self) -> bool {
        SFC64::has_uint32(self)
    }

    #[inline]
    fn uinteger(&self) -> u32 {
        SFC64::uinteger(self)
    }
}
