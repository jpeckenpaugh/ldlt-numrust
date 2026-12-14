//! Port of NumPy's `PCG64` bit generator.
//!
//! Reference: `numpy/random/src/pcg64/pcg64.h` and `numpy/random/_pcg64.pyx`
//! in NumPy 2.x. This is PCG XSL RR 128/64:
//!
//! ```text
//! state <- state * MULT + inc        (mod 2^128)
//! output = rotr64(high ^ low, high >> 58)
//! ```
//!
//! Seeding matches NumPy: `SeedSequence.generate_state(4, uint64)` supplies
//! `[s0, s1, s2, s3]`; `initstate = s0 << 64 | s1` and
//! `initseq = s2 << 64 | s3`, then `initseq` is doubled and set odd, and the
//! standard PCG `srandom` two-step initialization is applied.

use crate::bit_generator::BitGenerator;
use crate::seed_sequence::SeedSequence;

/// PCG64 default 128-bit LCG multiplier:
/// `PCG_DEFAULT_MULTIPLIER_HIGH << 64 | PCG_DEFAULT_MULTIPLIER_LOW`.
const PCG_DEFAULT_MULTIPLIER: u128 = 0x2360_ed05_1fc6_5da4_4385_df64_9fcc_f645;

/// PCG XSL RR 128/64 bit generator with NumPy's seeding and state layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PCG64 {
    state: u128,
    inc: u128,
    has_uint32: bool,
    uinteger: u32,
}

impl PCG64 {
    /// Seed from a `u64` like `np.random.PCG64(seed)`.
    pub fn new(seed: u64) -> Self {
        let ss = SeedSequence::<4>::from_u64(seed)
            .expect("pool size 4 satisfies SeedSequence's minimum");
        Self::from_seed_sequence(&ss)
    }

    /// Seed from a `u128` like `np.random.PCG64(seed)`.
    pub fn new_u128(seed: u128) -> Self {
        let ss = SeedSequence::<4>::from_u128(seed)
            .expect("pool size 4 satisfies SeedSequence's minimum");
        Self::from_seed_sequence(&ss)
    }

    /// Seed from any `SeedSequence` with pool size `POOL_SIZE`.
    pub fn from_seed_sequence<const POOL_SIZE: usize>(ss: &SeedSequence<POOL_SIZE>) -> Self {
        let mut words = [0u64; 4];
        ss.generate_state_u64(&mut words);
        let initstate = ((words[0] as u128) << 64) | (words[1] as u128);
        let initseq = ((words[2] as u128) << 64) | (words[3] as u128);
        Self::from_initstate_initseq(initstate, initseq)
    }

    /// The PCG `srandom` initialization used by NumPy's `pcg64_set_seed`.
    pub fn from_initstate_initseq(initstate: u128, initseq: u128) -> Self {
        let mut rng = Self {
            state: 0,
            inc: (initseq.wrapping_shl(1)) | 1,
            has_uint32: false,
            uinteger: 0,
        };
        rng.step();
        rng.state = rng.state.wrapping_add(initstate);
        rng.step();
        rng.has_uint32 = false;
        rng.uinteger = 0;
        rng
    }

    /// Reconstruct from raw PCG state, matching NumPy's `state` setter.
    pub fn from_state(state: u128, inc: u128, has_uint32: bool, uinteger: u32) -> Self {
        Self {
            state,
            inc,
            has_uint32,
            uinteger,
        }
    }

    #[inline]
    fn step(&mut self) {
        self.state = self
            .state
            .wrapping_mul(PCG_DEFAULT_MULTIPLIER)
            .wrapping_add(self.inc);
    }

    #[inline]
    fn output(state: u128) -> u64 {
        let high = (state >> 64) as u64;
        let low = state as u64;
        (high ^ low).rotate_right((state >> 122) as u32)
    }

    /// Current 128-bit LCG state, matching NumPy's `state['state']['state']`.
    pub fn state(&self) -> u128 {
        self.state
    }

    /// Current 128-bit LCG increment, matching NumPy's `state['state']['inc']`.
    pub fn inc(&self) -> u128 {
        self.inc
    }

    /// Cached high 32-bit half flag from `pcg64_next32`.
    pub fn has_uint32(&self) -> bool {
        self.has_uint32
    }

    /// Cached high 32-bit half from `pcg64_next32`.
    pub fn uinteger(&self) -> u32 {
        self.uinteger
    }

    /// Next raw 64-bit output (`pcg64_next64` / `random_raw`).
    ///
    /// Like NumPy's `next_uint64`, this advances the LCG by one step and does
    /// not touch the `next_u32` cache.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.step();
        Self::output(self.state)
    }

    /// Next raw 32-bit output (`pcg64_next32`).
    ///
    /// A 64-bit draw is split across two calls: the low 32 bits are returned
    /// first and the high 32 bits are cached for the next call, matching the
    /// C implementation used by NumPy.
    pub fn next_u32(&mut self) -> u32 {
        if self.has_uint32 {
            self.has_uint32 = false;
            return self.uinteger;
        }
        let next = self.next_u64();
        self.has_uint32 = true;
        self.uinteger = (next >> 32) as u32;
        next as u32
    }

    /// Advance the generator by `delta` LCG steps (Python `PCG64.advance`).
    ///
    /// Uses the Brown/LCG binary exponentiation from NumPy's
    /// `pcg_advance_lcg_128` and resets the cached `next_u32` high half, as
    /// NumPy does.
    pub fn advance(&mut self, delta: u128) {
        let mut delta = delta;
        let mut cur_mult = PCG_DEFAULT_MULTIPLIER;
        let mut cur_plus = self.inc;
        let mut acc_mult: u128 = 1;
        let mut acc_plus: u128 = 0;
        while delta > 0 {
            if delta & 1 == 1 {
                acc_mult = acc_mult.wrapping_mul(cur_mult);
                acc_plus = acc_plus.wrapping_mul(cur_mult).wrapping_add(cur_plus);
            }
            cur_plus = cur_mult.wrapping_add(1).wrapping_mul(cur_plus);
            cur_mult = cur_mult.wrapping_mul(cur_mult);
            delta >>= 1;
        }
        self.state = acc_mult.wrapping_mul(self.state).wrapping_add(acc_plus);
        self.has_uint32 = false;
        self.uinteger = 0;
    }
}

impl BitGenerator for PCG64 {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        PCG64::next_u64(self)
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        PCG64::next_u32(self)
    }

    #[inline]
    fn has_uint32(&self) -> bool {
        PCG64::has_uint32(self)
    }

    #[inline]
    fn uinteger(&self) -> u32 {
        PCG64::uinteger(self)
    }

    #[inline]
    fn supports_advance(&self) -> bool {
        true
    }

    #[inline]
    fn advance(&mut self, delta: u128) {
        PCG64::advance(self, delta)
    }
}
