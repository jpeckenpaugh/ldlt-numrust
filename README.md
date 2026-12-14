# ldlt-numrust

A `no_std`, zero-dependency, `unsafe`-free Rust port of NumPy's
`SeedSequence` and `PCG64` bit generator.

## Feasibility verdict

**Yes — fully feasible.** Both algorithms are pure fixed-width integer
arithmetic over small fixed-size state; neither needs `std`, allocation,
floating point, or OS randomness once the seed is supplied:

- `SeedSequence` is a stream of `u32` mixing operations over a fixed pool
  (default 4 words). Arbitrary-length entropy is read word-by-word, so no
  buffer is required.
- `PCG64` is a 128-bit LCG with a 128-bit odd increment, a 64-bit rotate/XOR
  output, optional cached 32-bit half, and `advance` via binary
  exponentiation. Rust's `u128` wrapping arithmetic maps directly to NumPy's
  `pcg128_t` operations, including the non-native fallback in `pcg64.h`.

This crate reproduces NumPy 2.5.5 bit-for-bit for seeds, spawned keys,
multi-word/large entropy, initial state/increment, raw 64-bit streams,
32-bit low/high splitting, and `advance`.

## Scope

Included:

- `SeedSequence<const POOL_SIZE: usize = 4>` with `from_words`,
  `from_entropy_values`, `from_u64`, `from_u128`, `from_u128_with_spawn`,
  `generate_state_u32`, `generate_state_u64`, and `pool()`.
- `PCG64` with `new`, `new_u128`, `from_seed_sequence`,
  `from_initstate_initseq`, `from_state`, `next_u64`, `next_u32`,
  `state`, `inc`, `has_uint32`, `uinteger`, and `advance`.

Not included (out of scope for this crate, but also feasible in `no_std`):

- NumPy `Generator` distributions and `integers()`/bounded-integer sampling.
- Random entropy from the OS (`SeedSequence()` with `entropy=None`); no_std
  callers must supply entropy.
- Serialization/pickling helpers.

## Usage

```rust
use ldlt_numrust::{PCG64, SeedSequence};

let ss = SeedSequence::<4>::from_u64(0).unwrap();
let mut rng = PCG64::from_seed_sequence(&ss);
assert_eq!(rng.next_u64(), 0xa30febcfd9c2825f);
```

Or directly: `let mut rng = PCG64::new(42);`.

## Verification

```sh
cargo test
cargo check --target wasm32-unknown-unknown
```

Test vectors in `tests/numpy_vectors.rs` were generated with NumPy 2.5.5.
The library itself is `#![no_std]` and uses only `core`; tests use the normal
Rust test harness.

## Attribution

Algorithms and constants come from NumPy's `numpy/random/bit_generator.pyx`
(SeedSequence, derived from Melissa O'Neill's `seed_seq` alternative) and
`numpy/random/src/pcg64/pcg64.{h,c}` (PCG64, Melissa O'Neill / Robert Kern),
both distributed under permissive licenses (MIT/Apache-2.0/BSD-3-Clause
notices in the upstream files).
