//! Port of NumPy's `SeedSequence` and its spawning semantics.
//!
//! Reference: `numpy/random/bit_generator.pyx` in NumPy 2.5.5. The entropy is
//! supplied as `u32` words (little-endian base-2^32 digits, as NumPy's
//! `_coerce_to_uint32_array` produces for non-negative integers), and an
//! optional `spawn_key` slice. No allocation is required: the assembled
//! entropy stream is read word by word.
//!
//! To support `spawn`, `spawn_key`, and `n_children_spawned` without an
//! allocator, the original entropy words and spawn key are retained in
//! fixed-capacity inline arrays whose capacities are const generic
//! parameters (defaults: 32 entropy words, 8 spawn-key words). Sequences
//! with longer entropy can still be constructed and used for
//! `generate_state`; only `spawn` requires the stored entropy to fit.

use core::fmt;

const INIT_A: u32 = 0x43b0_d7e5;
const MULT_A: u32 = 0x931e_8875;
const INIT_B: u32 = 0x8b51_f9dd;
const MULT_B: u32 = 0x58f3_8ded;
const MIX_MULT_L: u32 = 0xca01_f9dd;
const MIX_MULT_R: u32 = 0x4973_f715;
const XSHIFT: u32 = 16;

const DEFAULT_POOL_SIZE: usize = 4;
const DEFAULT_ENTROPY_CAP: usize = 32;
const DEFAULT_SPAWN_KEY_CAP: usize = 8;

/// Errors from constructing a `SeedSequence`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeedError {
    /// NumPy requires `pool_size >= 4`.
    PoolTooSmall,
    /// The `pool_size` generic parameter does not fit this machine's `usize`.
    PoolTooLarge,
}

/// Errors from spawning child `SeedSequence`s.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpawnError {
    /// The original entropy did not fit in the inline storage capacity, so
    /// children cannot be reconstructed without an allocator. Increase
    /// `ENTROPY_CAP` or spawn from a bounded-entropy parent.
    EntropyTooLong,
    /// The child's `spawn_key` does not fit in the inline storage capacity.
    /// Increase `SPAWN_KEY_CAP`.
    SpawnKeyTooLong,
    /// `n_children_spawned` would overflow `u64`.
    TooManyChildren,
}

impl fmt::Display for SpawnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SpawnError::EntropyTooLong => f.write_str("spawn entropy exceeds inline storage"),
            SpawnError::SpawnKeyTooLong => f.write_str("spawn_key exceeds inline storage"),
            SpawnError::TooManyChildren => f.write_str("n_children_spawned overflow"),
        }
    }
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

/// NumPy-compatible seed sequence with a fixed compile-time pool size and
/// inline storage for spawning.
///
/// `POOL_SIZE` defaults to 4 (the NumPy default, a 128-bit pool).
/// `ENTROPY_CAP` and `SPAWN_KEY_CAP` bound the inline storage used to
/// implement `spawn` without allocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeedSequence<
    const POOL_SIZE: usize = DEFAULT_POOL_SIZE,
    const ENTROPY_CAP: usize = DEFAULT_ENTROPY_CAP,
    const SPAWN_KEY_CAP: usize = DEFAULT_SPAWN_KEY_CAP,
> {
    pool: [u32; POOL_SIZE],
    entropy: [u32; ENTROPY_CAP],
    entropy_len: usize,
    entropy_complete: bool,
    spawn_key: [u32; SPAWN_KEY_CAP],
    spawn_key_len: usize,
    spawn_key_complete: bool,
    n_children_spawned: u64,
}

impl<const POOL_SIZE: usize, const ENTROPY_CAP: usize, const SPAWN_KEY_CAP: usize>
    SeedSequence<POOL_SIZE, ENTROPY_CAP, SPAWN_KEY_CAP>
{
    fn from_parts_unchecked(
        entropy_words: &[u32],
        spawn_key: &[u32],
        n_children_spawned: u64,
    ) -> Self {
        let mut pool = [0u32; POOL_SIZE];
        mix_entropy(&mut pool, entropy_words, spawn_key);

        let mut entropy = [0u32; ENTROPY_CAP];
        let entropy_take = core::cmp::min(entropy_words.len(), ENTROPY_CAP);
        entropy[..entropy_take].copy_from_slice(&entropy_words[..entropy_take]);

        let mut spawn_key_storage = [0u32; SPAWN_KEY_CAP];
        let spawn_take = core::cmp::min(spawn_key.len(), SPAWN_KEY_CAP);
        spawn_key_storage[..spawn_take].copy_from_slice(&spawn_key[..spawn_take]);

        Self {
            pool,
            entropy,
            entropy_len: entropy_take,
            entropy_complete: entropy_words.len() <= ENTROPY_CAP,
            spawn_key: spawn_key_storage,
            spawn_key_len: spawn_take,
            spawn_key_complete: spawn_key.len() <= SPAWN_KEY_CAP,
            n_children_spawned,
        }
    }

    /// Build from NumPy's `entropy` and `spawn_key` word arrays.
    ///
    /// `entropy_words` are the little-endian base-2^32 digits of the entropy
    /// integer (use `&[0]` for integer zero, as NumPy does). `spawn_key` is
    /// the tuple of non-negative integers used by `SeedSequence.spawn`; pass
    /// `&[]` for an unspawned sequence.
    pub fn from_words(entropy_words: &[u32], spawn_key: &[u32]) -> Result<Self, SeedError> {
        Self::from_words_with_children(entropy_words, spawn_key, 0)
    }

    /// Reconstruct a sequence including `n_children_spawned`, matching
    /// NumPy's `SeedSequence(entropy, spawn_key=..., n_children_spawned=...)`
    /// serialization fields.
    pub fn from_words_with_children(
        entropy_words: &[u32],
        spawn_key: &[u32],
        n_children_spawned: u64,
    ) -> Result<Self, SeedError> {
        if POOL_SIZE < DEFAULT_POOL_SIZE {
            return Err(SeedError::PoolTooSmall);
        }
        Ok(Self::from_parts_unchecked(
            entropy_words,
            spawn_key,
            n_children_spawned,
        ))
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

    /// The configured pool size (same as NumPy's `ss.pool_size`).
    pub fn pool_size(&self) -> usize {
        POOL_SIZE
    }

    /// The stored run-entropy words (normalized little-endian base-2^32
    /// digits, matching `ss.entropy` after coercion). Truncated to
    /// `ENTROPY_CAP` if the original entropy exceeded the inline capacity.
    pub fn entropy_words(&self) -> &[u32] {
        &self.entropy[..self.entropy_len]
    }

    /// Whether the full original entropy is retained for spawning.
    pub fn entropy_complete(&self) -> bool {
        self.entropy_complete
    }

    /// The spawn key tuple (same as NumPy's `ss.spawn_key`).
    pub fn spawn_key(&self) -> &[u32] {
        &self.spawn_key[..self.spawn_key_len]
    }

    /// Number of children already spawned (same as NumPy's
    /// `ss.n_children_spawned`).
    pub fn n_children_spawned(&self) -> u64 {
        self.n_children_spawned
    }

    /// Set `n_children_spawned`, matching the NumPy constructor keyword.
    pub fn set_n_children_spawned(&mut self, n: u64) {
        self.n_children_spawned = n;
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

    fn check_spawn(&self, count: usize) -> Result<(), SpawnError> {
        if count == 0 {
            return Ok(());
        }
        if !self.entropy_complete {
            return Err(SpawnError::EntropyTooLong);
        }
        if !self.spawn_key_complete || self.spawn_key_len >= SPAWN_KEY_CAP {
            return Err(SpawnError::SpawnKeyTooLong);
        }
        if self.n_children_spawned.checked_add(count as u64).is_none() {
            return Err(SpawnError::TooManyChildren);
        }
        Ok(())
    }

    fn child_with_index(&self, index: u32) -> Self {
        let mut key = [0u32; SPAWN_KEY_CAP];
        let len = self.spawn_key_len;
        key[..len].copy_from_slice(&self.spawn_key[..len]);
        key[len] = index;
        let mut entropy = [0u32; ENTROPY_CAP];
        entropy[..self.entropy_len].copy_from_slice(&self.entropy[..self.entropy_len]);
        Self::from_parts_unchecked(&entropy[..self.entropy_len], &key[..=len], 0)
    }

    /// Spawn one child sequence, extending the spawn key with the current
    /// `n_children_spawned` index and incrementing that counter.
    pub fn spawn_one(&mut self) -> Result<Self, SpawnError> {
        self.check_spawn(1)?;
        let child = self.child_with_index(self.n_children_spawned as u32);
        self.n_children_spawned += 1;
        Ok(child)
    }

    /// Spawn `N` children into a fixed-size array, mirroring
    /// `SeedSequence.spawn(n_children)` without allocation.
    ///
    /// Returns [`SpawnError::EntropyTooLong`] if the original entropy exceeded
    /// inline storage, or [`SpawnError::SpawnKeyTooLong`] if the child key
    /// depth exceeds `SPAWN_KEY_CAP`. `N == 0` succeeds without changing
    /// `n_children_spawned`.
    pub fn spawn<const N: usize>(&mut self) -> Result<[Self; N], SpawnError> {
        self.check_spawn(N)?;
        if N == 0 {
            return Ok(core::array::from_fn(|_| unreachable!()));
        }
        let start = self.n_children_spawned;
        let mut offset = 0usize;
        let children = core::array::from_fn(|_| {
            let index = start.wrapping_add(offset as u64) as u32;
            offset += 1;
            self.child_with_index(index)
        });
        self.n_children_spawned = start + N as u64;
        Ok(children)
    }

    /// Spawn `out.len()` children into caller-provided storage, filling it in
    /// order and incrementing `n_children_spawned` by `out.len()`.
    pub fn spawn_into(&mut self, out: &mut [Self]) -> Result<(), SpawnError> {
        self.check_spawn(out.len())?;
        if out.is_empty() {
            return Ok(());
        }
        let start = self.n_children_spawned;
        for (offset, slot) in out.iter_mut().enumerate() {
            let index = start.wrapping_add(offset as u64) as u32;
            *slot = self.child_with_index(index);
        }
        self.n_children_spawned = start + out.len() as u64;
        Ok(())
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
