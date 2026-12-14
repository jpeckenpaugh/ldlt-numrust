//! Port of NumPy's `PCG64DXSM` bit generator.
//!
//! Reference: NumPy 2.5.5 `numpy/random/_pcg64.pyx` and
//! `numpy/random/src/pcg64/pcg64.{c,h}`. This is PCG CM DXSM 128/64: a
//! 128-bit LCG with the 64-bit cheap multiplier `0xda942042e4dd58b5`, the
//! DXSM output function applied to the pre-iterated state, and NumPy's
//! seeding through `SeedSequence` + `pcg_cm_srandom_r`.

use crate::bit_generator::BitGenerator;
use crate::seed_sequence::SeedSequence;

const PCG_CHEAP_MULTIPLIER: u128 = 0xda94_2042_e4dd_58b5;
// NumPy's `pcg64_set_seed` calls `pcg64_srandom_r` (the default PCG
// multiplier) for both PCG64 and PCG64DXSM, even though DXSM steps with the
// cheap multiplier after seeding.
const PCG_DEFAULT_MULTIPLIER: u128 = 0x2360_ed05_1fc6_5da4_4385_df64_9fcc_f645;

/// PCG64DXSM (PCG CM DXSM 128/64) with NumPy's state layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PCG64DXSM {
    state: u128,
    inc: u128,
    has_uint32: bool,
    uinteger: u32,
}

impl PCG64DXSM {
    /// Seed from a `u64` like `np.random.PCG64DXSM(seed)`.
    pub fn new(seed: u64) -> Self {
        let ss = SeedSequence::<4>::from_u64(seed)
            .expect("pool size 4 satisfies SeedSequence's minimum");
        Self::from_seed_sequence(&ss)
    }

    /// Seed from a `u128` like `np.random.PCG64DXSM(seed)`.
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
            inc: initseq.wrapping_shl(1) | 1,
            has_uint32: false,
            uinteger: 0,
        };
        rng.state = rng
            .state
            .wrapping_mul(PCG_DEFAULT_MULTIPLIER)
            .wrapping_add(rng.inc);
        rng.state = rng.state.wrapping_add(initstate);
        rng.state = rng
            .state
            .wrapping_mul(PCG_DEFAULT_MULTIPLIER)
            .wrapping_add(rng.inc);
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
            .wrapping_mul(PCG_CHEAP_MULTIPLIER)
            .wrapping_add(self.inc);
    }

    #[inline]
    fn output(state: u128) -> u64 {
        let mut hi = (state >> 64) as u64;
        let mut lo = state as u64;
        lo |= 1;
        hi ^= hi >> 32;
        hi = hi.wrapping_mul(0xda94_2042_e4dd_58b5);
        hi ^= hi >> 48;
        hi = hi.wrapping_mul(lo);
        hi
    }

    /// Current 128-bit LCG state, matching NumPy's `state['state']['state']`.
    pub fn state(&self) -> u128 {
        self.state
    }

    /// Current 128-bit increment, matching NumPy's `state['state']['inc']`.
    pub fn inc(&self) -> u128 {
        self.inc
    }

    /// Cached high 32-bit half flag from `pcg64_cm_next32`.
    pub fn has_uint32(&self) -> bool {
        self.has_uint32
    }

    /// Cached high 32-bit half from `pcg64_cm_next32`.
    pub fn uinteger(&self) -> u32 {
        self.uinteger
    }

    /// Next raw 64-bit output (`pcg64_cm_next64` / `random_raw`): DXSM output
    /// from the pre-iterated state, then one LCG step.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let ret = Self::output(self.state);
        self.step();
        ret
    }

    /// Next raw 32-bit output (`pcg64_cm_next32`), low word first with the
    /// high word cached.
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

    /// Advance the generator by `delta` LCG steps (Python
    /// `PCG64DXSM.advance`), resetting the cached `next_u32` high half.
    pub fn advance(&mut self, delta: u128) {
        let mut delta = delta;
        let mut cur_mult = PCG_CHEAP_MULTIPLIER;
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

impl BitGenerator for PCG64DXSM {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        PCG64DXSM::next_u64(self)
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        PCG64DXSM::next_u32(self)
    }

    #[inline]
    fn has_uint32(&self) -> bool {
        PCG64DXSM::has_uint32(self)
    }

    #[inline]
    fn uinteger(&self) -> u32 {
        PCG64DXSM::uinteger(self)
    }

    #[inline]
    fn supports_advance(&self) -> bool {
        true
    }

    #[inline]
    fn advance(&mut self, delta: u128) {
        PCG64DXSM::advance(self, delta)
    }
}
