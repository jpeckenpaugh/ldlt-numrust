//! Port of NumPy's `SeedSequence`.
//!
//! Reference: `numpy/random/bit_generator.pyx` in NumPy 2.x. The entropy is
//! supplied as `u32` words (little-endian base-2^32 digits, as NumPy's
//! `_coerce_to_uint32_array` produces for non-negative integers), and an
//! optional `spawn_key` slice. No allocation is required: the assembled
//! entropy stream is read word by word.

const INIT_A: u32 = 0x43b0_d7e5;
const MULT_A: u32 = 0x931e_8875;
const INIT_B: u32 = 0x8b51_f9dd;
const MULT_B: u32 = 0x58f3_8ded;
const MIX_MULT_L: u32 = 0xca01_f9dd;
const MIX_MULT_R: u32 = 0x4973_f715;
const XSHIFT: u32 = 16;

const DEFAULT_POOL_SIZE: usize = 4;

/// Errors from constructing a `SeedSequence`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeedError {
    /// NumPy requires `pool_size >= 4`.
    PoolTooSmall,
    /// The `pool_size` generic parameter does not fit this machine's `usize`.
    PoolTooLarge,
}

#[inline]
fn hashmix(value: u32, hash_const: &mut u32) -> u32 {
    let mut value = value ^ *hash_const;
    *hash_const = hash_const.wrapping_mul(MULT_A);
    value = value.wrapping_mul(*hash_const);
    value ^ (value >> XSHIFT)
}

#[inline]
fn mix(x: u32, y: u32) -> u32 {
    let mut result = MIX_MULT_L
        .wrapping_mul(x)
        .wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    result ^= result >> XSHIFT;
    result
}

/// NumPy-compatible seed sequence with a fixed compile-time pool size.
///
/// `POOL_SIZE` defaults to 4 (the NumPy default, a 128-bit pool).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeedSequence<const POOL_SIZE: usize = DEFAULT_POOL_SIZE> {
    pool: [u32; POOL_SIZE],
}

impl<const POOL_SIZE: usize> SeedSequence<POOL_SIZE> {
    /// Build from NumPy's `entropy` and `spawn_key` word arrays.
    ///
    /// `entropy_words` are the little-endian base-2^32 digits of the entropy
    /// integer (use `&[0]` for integer zero, as NumPy does). `spawn_key` is
    /// the tuple of non-negative integers used by `SeedSequence.spawn`; pass
    /// `&[]` for an unspawned sequence.
    pub fn from_words(entropy_words: &[u32], spawn_key: &[u32]) -> Result<Self, SeedError> {
        if POOL_SIZE < DEFAULT_POOL_SIZE {
            return Err(SeedError::PoolTooSmall);
        }
        let mut pool = [0u32; POOL_SIZE];
        mix_entropy(&mut pool, entropy_words, spawn_key);
        Ok(Self { pool })
    }

    /// Build from a `u64` seed like `np.random.SeedSequence(seed)`.
    pub fn from_u64(seed: u64) -> Result<Self, SeedError> {
        let mut words = [0u32; 2];
        words[0] = seed as u32;
        words[1] = (seed >> 32) as u32;
        // NumPy treats zero entropy as a single zero word; `seed == 0`
        // implies `words[1] == 0`, so both cases trim to one word.
        let len = if words[1] == 0 { 1 } else { 2 };
        Self::from_words(&words[..len], &[])
    }

    /// Build from a `u128` seed like `np.random.SeedSequence(seed)`.
    pub fn from_u128(seed: u128) -> Result<Self, SeedError> {
        let mut words = [0u32; 4];
        for (i, word) in words.iter_mut().enumerate() {
            *word = (seed >> (32 * i)) as u32;
        }
        let mut len = 4;
        while len > 1 && words[len - 1] == 0 {
            len -= 1;
        }
        if seed == 0 {
            len = 1;
        }
        Self::from_words(&words[..len], &[])
    }

    /// Build from a `u128` seed with an explicit spawn key, as produced by
    /// `SeedSequence(seed).spawn(...)`.
    pub fn from_u128_with_spawn(seed: u128, spawn_key: &[u32]) -> Result<Self, SeedError> {
        let mut words = [0u32; 4];
        for (i, word) in words.iter_mut().enumerate() {
            *word = (seed >> (32 * i)) as u32;
        }
        let mut len = 4;
        while len > 1 && words[len - 1] == 0 {
            len -= 1;
        }
        if seed == 0 {
            len = 1;
        }
        Self::from_words(&words[..len], spawn_key)
    }

    /// Build from a small slice of integer entropy values, each interpreted
    /// as a non-negative integer (NumPy concatenates their `u32` words).
    /// Convenience for seeds whose words are all `u32`-sized values.
    pub fn from_entropy_values(values: &[u32]) -> Result<Self, SeedError> {
        Self::from_words(values, &[])
    }

    /// The mixed entropy pool (same as NumPy's `ss.pool`).
    pub fn pool(&self) -> &[u32; POOL_SIZE] {
        &self.pool
    }

    /// Fill `out` like `SeedSequence.generate_state(len, dtype=np.uint32)`.
    pub fn generate_state_u32(&self, out: &mut [u32]) {
        let mut hash_const = INIT_B;
        for (i, slot) in out.iter_mut().enumerate() {
            let mut data_val = self.pool[i % POOL_SIZE];
            data_val ^= hash_const;
            hash_const = hash_const.wrapping_mul(MULT_B);
            data_val = data_val.wrapping_mul(hash_const);
            data_val ^= data_val >> XSHIFT;
            *slot = data_val;
        }
    }

    /// Fill `out` like `SeedSequence.generate_state(len, dtype=np.uint64)`.
    ///
    /// NumPy generates twice as many `u32` words and views them as
    /// little-endian pairs, so each `u64` is `lo | hi << 32`.
    pub fn generate_state_u64(&self, out: &mut [u64]) {
        let mut hash_const = INIT_B;
        let mut next_word = |pool_idx: usize| -> u32 {
            let mut data_val = self.pool[pool_idx % POOL_SIZE];
            data_val ^= hash_const;
            hash_const = hash_const.wrapping_mul(MULT_B);
            data_val = data_val.wrapping_mul(hash_const);
            data_val ^= data_val >> XSHIFT;
            data_val
        };
        for (i, slot) in out.iter_mut().enumerate() {
            let lo = next_word(2 * i) as u64;
            let hi = next_word(2 * i + 1) as u64;
            *slot = lo | (hi << 32);
        }
    }
}

/// A zero-allocation view of NumPy's assembled entropy array:
/// `run_entropy` (padded with zeros to `pool_size` when a spawn key is
/// present and the run entropy is shorter) followed by `spawn_key`.
struct AssembledEntropy<'a> {
    run: &'a [u32],
    spawn_key: &'a [u32],
    run_len: usize,
    total_len: usize,
}

impl<'a> AssembledEntropy<'a> {
    fn new(run: &'a [u32], spawn_key: &'a [u32], pool_size: usize) -> Self {
        let run_len = if !spawn_key.is_empty() && run.len() < pool_size {
            pool_size
        } else {
            run.len()
        };
        Self {
            run,
            spawn_key,
            run_len,
            total_len: run_len + spawn_key.len(),
        }
    }

    #[inline]
    fn word(&self, idx: usize) -> u32 {
        if idx < self.run_len {
            if idx < self.run.len() {
                self.run[idx]
            } else {
                0
            }
        } else {
            // `idx` is guaranteed to be within `total_len` by callers.
            let spawn_idx = idx - self.run_len;
            if spawn_idx < self.spawn_key.len() {
                self.spawn_key[spawn_idx]
            } else {
                0
            }
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.total_len
    }
}

fn mix_entropy<const POOL_SIZE: usize>(
    mixer: &mut [u32; POOL_SIZE],
    run_entropy: &[u32],
    spawn_key: &[u32],
) {
    let entropy = AssembledEntropy::new(run_entropy, spawn_key, POOL_SIZE);
    let mut hash_const = INIT_A;

    // Add in the entropy up to the pool size; keep hashing zeros if short.
    for (i, slot) in mixer.iter_mut().enumerate() {
        let value = if i < entropy.len() {
            entropy.word(i)
        } else {
            0
        };
        *slot = hashmix(value, &mut hash_const);
    }

    // Mix all bits together so late bits can affect earlier bits.
    for i_src in 0..POOL_SIZE {
        for i_dst in 0..POOL_SIZE {
            if i_src != i_dst {
                let mixed = hashmix(mixer[i_src], &mut hash_const);
                mixer[i_dst] = mix(mixer[i_dst], mixed);
            }
        }
    }

    // Add any remaining entropy, mixing each new entropy word with each
    // pool word.
    for i_src in POOL_SIZE..entropy.len() {
        let value = entropy.word(i_src);
        for slot in mixer.iter_mut() {
            let mixed = hashmix(value, &mut hash_const);
            *slot = mix(*slot, mixed);
        }
    }
}
