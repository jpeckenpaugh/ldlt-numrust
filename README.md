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

## Workspace layout

- `numrust` (repository root): facade crate preserving the public
  `numrust::{SeedSequence, PCG64, ...}` exports. Default features:
  `random`; `no_std`, no external dependencies, no `unsafe`.
- `crates/numrust-random`: implementation of `SeedSequence`, `PCG64`, and
  bounded `uint64` sampling.
- `tools/numpy_oracle/`: offline Python/NumPy tooling that generates and
  verifies the checked-in reference vectors under
  `tools/numpy_oracle/vectors/` (NumPy 2.5.5). Python is not needed to build
  or test the Rust crates.

## Compatibility matrix (v0)

Per `plan.md` scope tiers:

| Tier | Area | Status (v0) |
|---|---|---|
| 1 | Random: `SeedSequence`, bit generators, `Generator` distributions, legacy `RandomState` | **Implemented and tested:** `SeedSequence` (seeding, spawning, state generation), `PCG64` (state/increment, raw 64/32-bit streams, `advance`), and bounded `uint64` sampling (`Generator.integers(..., dtype=uint64)`, Lemire and masked paths). **Planned:** remaining integer dtypes and float/uniform/other distributions, additional bit generators, legacy `RandomState`, spawning/state serialization. |
| 2 | Array semantics: dtypes, casting/NEP 50 promotion, broadcasting, strides/views, indexing, ufuncs, reductions, sorting | **Planned** — no array implementation yet. |
| 3 | Numeric heavyweights: math/special functions, FFT, linalg, multivariate distributions | **Planned** — optional, feature-gated crates with tolerance-based evals. |
| 4 | Object/string/datetime dtypes, `.npy` I/O, printing/repr, masked arrays, OS entropy, Python interop | **Out of scope** — documented non-goals. |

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
cargo check --no-default-features
cargo check --no-default-features --features random
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo check --target wasm32-unknown-unknown
cargo check --target thumbv7em-none-eabi
python3 tools/numpy_oracle/check_manifest.py
```

The library itself is `#![no_std]`, forbids `unsafe`, and has no
non-workspace dependencies under default features; tests use the normal Rust
test harness. Test vectors in `tests/numpy_vectors.rs` match the generated
NumPy 2.5.5 reference vectors under `tools/numpy_oracle/vectors/`.

### Oracle tooling

`tools/numpy_oracle/` regenerates and verifies the checked-in vectors using a
pinned Python 3.12 + NumPy 2.5.5 environment; see
[`tools/numpy_oracle/README.md`](tools/numpy_oracle/README.md) for setup. With
the local `.venv` created:

```sh
cd tools/numpy_oracle
.venv/bin/python generate_vectors.py --check
.venv/bin/python verify_existing_vectors.py
```

`check_manifest.py` uses only the Python standard library and verifies the
generator hash, vector checksums/sizes, and that no vector files are missing or
unlisted.

### CI

`.github/workflows/ci.yml` runs format and Clippy checks, default/feature/target
builds (`--no-default-features`, `random`, `wasm32-unknown-unknown`,
`thumbv7em-none-eabi`), the `forbid(unsafe_code)` and default-feature
dependency audits, the stdlib manifest check, and a separate pinned-NumPy job
that verifies vectors are reproducible (`generate_vectors.py --check`) and
match `tests/numpy_vectors.rs`.

## Attribution

Algorithms and constants come from NumPy's `numpy/random/bit_generator.pyx`
(SeedSequence, derived from Melissa O'Neill's `seed_seq` alternative),
`numpy/random/src/pcg64/pcg64.{h,c}` (PCG64, Melissa O'Neill / Robert Kern),
and `numpy/random/src/distributions/distributions.c` +
`numpy/random/_bounded_integers.pyx.in` (bounded integers), all distributed
under permissive licenses (MIT/Apache-2.0/BSD-3-Clause notices in the
upstream files).
