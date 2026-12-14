# ldlt-numrust

GitHub repository: <https://github.com/jpeckenpaugh/ldlt-numrust>  
crates.io package: [`numrust`](https://crates.io/crates/numrust)

A `no_std`, zero-dependency, `unsafe`-free Rust port of NumPy's
`SeedSequence`, `PCG64` bit generator, and `Generator.integers(...,
dtype=uint64)` bounded sampling.

## Feasibility verdict

**Yes — fully feasible, including bounded integers.** The algorithms are pure
fixed-width integer arithmetic over small fixed-size state; none needs `std`,
allocation, floating point, or OS randomness once the seed is supplied:

- `SeedSequence` is a stream of `u32` mixing operations over a fixed pool
  (default 4 words). Arbitrary-length entropy is read word-by-word, so no
  buffer is required.
- `PCG64` is a 128-bit LCG with a 128-bit odd increment, a 64-bit rotate/XOR
  output, optional cached 32-bit half, and `advance` via binary
  exponentiation. Rust's `u128` wrapping arithmetic maps directly to NumPy's
  `pcg128_t` operations, including the non-native fallback in `pcg64.h`.
- `Generator.integers(..., dtype=uint64)` reduces to Lemire's 128-bit
  multiply/rejection and masked rejection over `next_u32`/`next_u64`, plus
  NumPy's path selection (`rng <= u32::MAX` uses 32-bit draws and PCG64's
  32-bit cache).

This crate reproduces NumPy 2.5.5 bit-for-bit for seeds, spawned keys,
multi-word/large entropy, initial state/increment, raw 64-bit streams,
32-bit low/high splitting, `advance`, and `uint64` bounded integer draws.

## Scope

Included:

- `SeedSequence<const POOL_SIZE: usize = 4>` with `from_words`,
  `from_entropy_values`, `from_u64`, `from_u128`, `from_u128_with_spawn`,
  `generate_state_u32`, `generate_state_u64`, and `pool()`.
- `PCG64` with `new`, `new_u128`, `from_seed_sequence`,
  `from_initstate_initseq`, `from_state`, `next_u64`, `next_u32`,
  `state`, `inc`, `has_uint32`, `uinteger`, and `advance`.
- Bounded `u64` sampling: `next_bounded_u64`, `fill_bounded_u64`,
  `integers_u64`, and `integer_u64`, matching NumPy's `uint64` path with
  both default Lemire (`use_masked=false`) and masked (`use_masked=true`)
  algorithms, including the `rng <= u32::MAX` 32-bit branch and special
  cases `rng == 0`, `rng == u32::MAX`, `rng == u64::MAX`.

Not included (also feasible in `no_std`, but out of scope):

- Other NumPy distributions (uniform floats, normal, etc.) and non-`uint64`
  bounded integer dtypes (`int64`, `uint32`, ...).
- Random entropy from the OS (`SeedSequence()` with `entropy=None`); no_std
  callers must supply entropy.
- Serialization/pickling helpers.

## Usage

```rust
use numrust::{PCG64, SeedSequence};

// NumPy: rng = np.random.default_rng(0)
//        rng.integers(1, 2**31 - 1, size=2, dtype=np.uint64)
let mut rng = PCG64::new(0);
let mut out = [0u64; 2];
rng.integers_u64(1, 2_147_483_647, &mut out, false).unwrap();
assert_eq!(out, [1826701614, 1367864807]);

// Raw bits: assert_eq!(PCG64::new(0).next_u64(), 0xa30febcfd9c2825f);
let ss = SeedSequence::<4>::from_u64(0).unwrap();
assert_eq!(PCG64::from_seed_sequence(&ss).next_u64(), 0xa30febcfd9c2825f);
```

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
(SeedSequence, derived from Melissa O'Neill's `seed_seq` alternative),
`numpy/random/src/pcg64/pcg64.{h,c}` (PCG64, Melissa O'Neill / Robert Kern),
and `numpy/random/src/distributions/distributions.c` +
`numpy/random/_bounded_integers.pyx.in` (bounded integers), all distributed
under permissive licenses (MIT/Apache-2.0/BSD-3-Clause notices in the
upstream files).
