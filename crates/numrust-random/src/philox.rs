//! Port of NumPy's `Philox` bit generator.
//!
//! Reference: NumPy 2.5.5 `numpy/random/_philox.pyx` and
//! `numpy/random/src/philox/philox.{c,h}`: Philox4x64-10 with a 256-bit
//! counter (`[u64; 4]`) and 128-bit key (`[u64; 2]`), plus NumPy's 4-word
//! output buffer and 32-bit cache.

use crate::bit_generator::{BitGenerator, StateError};
use crate::seed_sequence::SeedSequence;

const BUFFER_SIZE: usize = 4;
const PHILOX_ROUNDS: usize = 10;
const MULT_0: u64 = 0xD2E7_470E_E14C_6C93;
const MULT_1: u64 = 0xCA5A_8263_9512_1157;
const WEYL_0: u64 = 0x9E37_79B9_7F4A_7C15;
const WEYL_1: u64 = 0xBB67_AE85_84CA_A73B;

#[inline]
fn mulhilo64(a: u64, b: u64) -> (u64, u64) {
    let product = (a as u128) * (b as u128);
    (product as u64, (product >> 64) as u64)
}

#[inline]
fn philox_round(ctr: [u64; 4], key: [u64; 2]) -> [u64; 4] {
    let (lo0, hi0) = mulhilo64(MULT_0, ctr[0]);
    let (lo1, hi1) = mulhilo64(MULT_1, ctr[2]);
    [hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0]
}

fn philox4x64_10(mut ctr: [u64; 4], mut key: [u64; 2]) -> [u64; 4] {
    ctr = philox_round(ctr, key);
    for _ in 1..PHILOX_ROUNDS {
        key[0] = key[0].wrapping_add(WEYL_0);
        key[1] = key[1].wrapping_add(WEYL_1);
        ctr = philox_round(ctr, key);
    }
    ctr
}

/// Philox4x64-10 counter-based bit generator with NumPy's state layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Philox {
    counter: [u64; 4],
    key: [u64; 2],
    buffer: [u64; BUFFER_SIZE],
    buffer_pos: usize,
    has_uint32: bool,
    uinteger: u32,
}

impl Philox {
    /// Seed from a `u64` like `np.random.Philox(seed)`.
    pub fn new(seed: u64) -> Self {
        let ss = SeedSequence::<4>::from_u64(seed)
            .expect("pool size 4 satisfies SeedSequence's minimum");
        Self::from_seed_sequence(&ss)
    }

    /// Seed from a `u128` like `np.random.Philox(seed)`.
    pub fn new_u128(seed: u128) -> Self {
        let ss = SeedSequence::<4>::from_u128(seed)
            .expect("pool size 4 satisfies SeedSequence's minimum");
        Self::from_seed_sequence(&ss)
    }

    /// Seed from any `SeedSequence` with pool size `POOL_SIZE`.
    pub fn from_seed_sequence<const POOL_SIZE: usize>(ss: &SeedSequence<POOL_SIZE>) -> Self {
        let mut key = [0u64; 2];
        ss.generate_state_u64(&mut key);
        Self::from_key_counter(key, [0; 4])
    }

    /// Seed from an explicit 128-bit key and 256-bit counter, matching
    /// `Philox(key=..., counter=...)`.
    pub fn from_key_counter(key: [u64; 2], counter: [u64; 4]) -> Self {
        Self {
            counter,
            key,
            buffer: [0; BUFFER_SIZE],
            buffer_pos: BUFFER_SIZE,
            has_uint32: false,
            uinteger: 0,
        }
    }

    /// Reconstruct from raw state, matching NumPy's `state` setter.
    ///
    /// `buffer_pos` must be in `1..=4`; otherwise returns
    /// [`StateError::PhiloxBufferPositionOutOfRange`].
    #[allow(clippy::too_many_arguments)]
    pub fn from_state(
        counter: [u64; 4],
        key: [u64; 2],
        buffer: [u64; BUFFER_SIZE],
        buffer_pos: usize,
        has_uint32: bool,
        uinteger: u32,
    ) -> Result<Self, StateError> {
        if !(1..=BUFFER_SIZE).contains(&buffer_pos) {
            return Err(StateError::PhiloxBufferPositionOutOfRange(buffer_pos));
        }
        Ok(Self {
            counter,
            key,
            buffer,
            buffer_pos,
            has_uint32,
            uinteger,
        })
    }

    /// Current 256-bit counter (`state['state']['counter']`).
    pub fn counter(&self) -> &[u64; 4] {
        &self.counter
    }

    /// Alias for [`Philox::counter`] matching the normalized vector name.
    pub fn counter_u64(&self) -> &[u64; 4] {
        &self.counter
    }

    /// Current 128-bit key (`state['state']['key']`).
    pub fn key(&self) -> &[u64; 2] {
        &self.key
    }

    /// Current key words under the normalized vector name.
    pub fn key_u64(&self) -> &[u64; 2] {
        &self.key
    }

    /// Current buffered output block (`state['buffer']`).
    pub fn buffer(&self) -> &[u64; BUFFER_SIZE] {
        &self.buffer
    }

    /// Current buffer position (`state['buffer_pos']`, 1..=4).
    pub fn buffer_pos(&self) -> usize {
        self.buffer_pos
    }

    /// Cached high 32-bit half flag from `philox_next32`.
    pub fn has_uint32(&self) -> bool {
        self.has_uint32
    }

    /// Cached high 32-bit half from `philox_next32`.
    pub fn uinteger(&self) -> u32 {
        self.uinteger
    }

    #[inline]
    fn next_word(&mut self) -> u64 {
        if self.buffer_pos < BUFFER_SIZE {
            let out = self.buffer[self.buffer_pos];
            self.buffer_pos += 1;
            return out;
        }
        // Increment the 256-bit counter with carry.
        self.counter[0] = self.counter[0].wrapping_add(1);
        if self.counter[0] == 0 {
            self.counter[1] = self.counter[1].wrapping_add(1);
            if self.counter[1] == 0 {
                self.counter[2] = self.counter[2].wrapping_add(1);
                if self.counter[2] == 0 {
                    self.counter[3] = self.counter[3].wrapping_add(1);
                }
            }
        }
        self.buffer = philox4x64_10(self.counter, self.key);
        self.buffer_pos = 1;
        self.buffer[0]
    }

    /// Next raw 64-bit output (`philox_next64` / `random_raw`).
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.next_word()
    }

    /// Next raw 32-bit output (`philox_next32`), low word first with the
    /// high word cached.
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

    /// Advance the 256-bit counter by `delta` (treated as an unsigned
    /// 256-bit little-endian word array, matching NumPy's `advance` step
    /// representation), clearing the buffer and 32-bit cache.
    pub fn advance_u256(&mut self, delta: [u64; 4]) {
        let mut carry: u128 = 0;
        for (slot, &word) in self.counter.iter_mut().zip(delta.iter()) {
            let sum = (*slot as u128) + (word as u128) + carry;
            *slot = sum as u64;
            carry = sum >> 64;
        }
        self.buffer = [0; BUFFER_SIZE];
        self.buffer_pos = BUFFER_SIZE;
        self.has_uint32 = false;
        self.uinteger = 0;
    }

    /// Advance the generator by `delta` counter steps (Python
    /// `Philox.advance(delta)` for a value fitting in 128 bits), clearing
    /// the buffered block and 32-bit cache.
    ///
    /// Use [`Philox::advance_u256`] for deltas above `2^128 - 1`, such as
    /// Python's `-1` (which wraps to `[u64::MAX; 4]`).
    pub fn advance(&mut self, delta: u128) {
        self.advance_u256([delta as u64, (delta >> 64) as u64, 0, 0]);
    }
}

impl BitGenerator for Philox {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        Philox::next_u64(self)
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        Philox::next_u32(self)
    }

    #[inline]
    fn has_uint32(&self) -> bool {
        Philox::has_uint32(self)
    }

    #[inline]
    fn uinteger(&self) -> u32 {
        Philox::uinteger(self)
    }

    #[inline]
    fn supports_advance(&self) -> bool {
        true
    }

    #[inline]
    fn advance(&mut self, delta: u128) {
        Philox::advance(self, delta)
    }
}
