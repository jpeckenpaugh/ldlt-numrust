# ldlt-numrust

GitHub repository: <https://github.com/jpeckenpaugh/ldlt-numrust>  
crates.io package: [`numrust`](https://crates.io/crates/numrust)

A `no_std`, zero-dependency, `unsafe`-free Rust port of NumPy's
`SeedSequence`, `PCG64` bit generator, and `PCG64`-backed `Generator` sampling
APIs (integers, continuous draws, sampling, and discrete distributions).

## Feasibility verdict

**Yes — fully feasible, including bounded integers and floating-point
sampling.** The algorithms are deterministic over small fixed-size state; none
needs `std`, an allocator, external crates, or OS randomness once the seed is
supplied:

- `SeedSequence` is a stream of `u32` mixing operations over a fixed pool
  (default 4 words). Arbitrary-length entropy is read word-by-word, so no
  buffer is required.
- `PCG64` is a 128-bit LCG with a 128-bit odd increment, a 64-bit rotate/XOR
  output, optional cached 32-bit half, and `advance` via binary
  exponentiation. Rust's `u128` wrapping arithmetic maps directly to NumPy's
  `pcg128_t` operations, including the non-native fallback in `pcg64.h`.
- `Generator.integers` covers all eight integer dtypes via Lemire's
  multiply/rejection and masked rejection over `next_u32`/`next_u64`, plus
  NumPy's path selection (for example, `rng <= u32::MAX` uses 32-bit draws and
  PCG64's 32-bit cache).
- Continuous and discrete distributions use deterministic IEEE-754 arithmetic
  with in-crate math helpers for libm-dependent branches; sampling uses
  NumPy's bounded draws, Fisher-Yates/Floyd/weighted-choice, and sorted-CDF
  algorithms over caller-provided slices.

On the canonical oracle platform (macOS arm64, NumPy 2.5.5) the checked
vectors currently match bit-for-bit across seeding, all integer dtypes,
continuous draws, sampling, and discrete distributions. Float evaluation
policy: arithmetic-exact paths are matched exactly, while libm/FMA-dependent
branches are documented with ULP tolerances for cross-platform portability.

## Workspace layout

- `numrust` (repository root): facade crate preserving the public
  `numrust::{SeedSequence, PCG64, Generator, ...}` exports. Default features:
  `random`; `no_std`, no external dependencies, no `unsafe`.
- `crates/numrust-random`: implementation of `SeedSequence`, `PCG64`,
  `BitGenerator`, `Generator`, and the integer, continuous, sampling, and
  discrete APIs.
- `tools/numpy_oracle/`: offline Python/NumPy tooling that generates and
  verifies the checked-in reference vectors under
  `tools/numpy_oracle/vectors/` (NumPy 2.5.5), including the generator,
  manifest checker, and per-surface verification scripts. Python is not needed
  to build or test the Rust crates.

## Compatibility matrix (v1)

Per `plan.md` scope tiers:

| Tier | Area | Status (v1) |
|---|---|---|
| 1 | Random: `SeedSequence`, bit generators, `Generator` distributions, legacy `RandomState` | **Implemented and tested:** `SeedSequence`; `PCG64`; `BitGenerator` trait and `Generator<B>`; `Generator.integers` for all integer dtypes (`uint8`–`uint64`, `int8`–`int64`, Lemire and masked); continuous draws (`random`, `uniform`, `standard_normal`, `normal`, `standard_exponential`, `exponential`, f64/f32 variants, `bytes`); sampling (`choice_*`, `random_interval`, `shuffle`, `shuffle_axis`, `permutation_range`, `permutation`, `permutation_axis`, `permuted`); discrete (`binomial`, `poisson`, `geometric`, `negative_binomial`, `hypergeometric`, `logseries`, plus scalar `_one` variants) and error types (`IntegerError`, `UniformError`, `ScaleError`, `SamplingError`, `DiscreteError`). **Planned:** other bit generators, spawning helpers, legacy `RandomState`, extended distributions (`gamma`, `beta`, `chisquare`, `f`, `standard_t`, `multinomial`, `dirichlet`, `multivariate_normal`, etc.; oracle vectors exist but Rust implementation is pending), state serialization. |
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
- `BitGenerator` trait and `Generator<B>` with `from_seed_u64`,
  `from_seed_u128`, and accessors for the wrapped bit generator.
- Integers: `Generator::integers` / `Generator::integer` for all eight integer
  dtypes (`uint8`–`uint64`, `int8`–`int64`), including Lemire and masked paths,
  `endpoint`, `high = None`, and exact error contracts; low-level
  `next_bounded_u64`, `fill_bounded_u64`, `integers_u64`, and `integer_u64`.
- Continuous: `random`, `random_f32`, `uniform`, `uniform_f32`,
  `standard_normal`, `standard_normal_f32`, `normal`, `normal_f32`,
  `standard_exponential`, `standard_exponential_f32`, `exponential`,
  `exponential_f32`, `bytes`, and scalar `_one` variants, with `IntegerError` /
  `UniformError` / `ScaleError` validation.
- Sampling: `choice_*` (range, 1-D/2-D arrays, weighted/unweighted,
  with/without replacement), `random_interval`, `shuffle`, `shuffle_axis`,
  `permutation_range`, `permutation`, `permutation_axis`, `permuted`, and
  `SamplingError` contracts.
- Discrete: `binomial`, `poisson`, `geometric`, `negative_binomial`,
  `hypergeometric`, `logseries`, scalar `_one` variants, and `DiscreteError`
  contracts.

Not included (planned or documented non-goals):

- Other bit generators, spawning helpers, legacy `RandomState`, and state
  serialization/pickling helpers.
- Extended distributions (`gamma`, `beta`, `chisquare`, `f`, `standard_t`,
  `lognormal`, `logistic`, `weibull`, `pareto`, `rayleigh`, `laplace`,
  `triangular`, `multinomial`, `dirichlet`, `multivariate_normal`); oracle
  vectors exist, but the Rust implementation is pending.
- NumPy array/container semantics and ndarray abstractions; methods operate on
  caller-provided slices or return scalars.
- Random entropy from the OS (`SeedSequence()` with `entropy=None`); `no_std`
  callers must supply entropy.

## Usage

```rust
use numrust::{Generator, PCG64, SeedSequence};

// NumPy: rng = np.random.default_rng(0)
//        rng.integers(1, 2**31 - 1, size=2, dtype=np.uint64)
let mut rng = PCG64::new(0);
let mut out = [0u64; 2];
rng.integers_u64(1, 2_147_483_647, &mut out, false).unwrap();
assert_eq!(out, [1826701614, 1367864807]);

// Generator wrapper: np.random.default_rng(42)
let mut gen = Generator::from_seed_u64(42);
let mut ints = [0i32; 2];
gen.integers(-5, Some(5), &mut ints, false, false).unwrap();
let _normal = gen.standard_normal_one();

// Raw bits: assert_eq!(PCG64::new(0).next_u64(), 0xa30febcfd9c2825f);
let ss = SeedSequence::<4>::from_u64(0).unwrap();
assert_eq!(PCG64::from_seed_sequence(&ss).next_u64(), 0xa30febcfd9c2825f);
```

## Verification

```sh
cargo test --workspace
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
test harness. Test vectors in `tests/numpy_vectors.rs` and the
`tests/generator_*.rs` suites (with helpers under `tests/support/`) match the
generated NumPy 2.5.5 reference vectors under `tools/numpy_oracle/vectors/`.

### Oracle tooling

`tools/numpy_oracle/` regenerates and verifies the checked-in vectors using a
pinned Python 3.12 + NumPy 2.5.5 environment; see
[`tools/numpy_oracle/README.md`](tools/numpy_oracle/README.md) for setup. With
the local `.venv` created:

```sh
cd tools/numpy_oracle
.venv/bin/python generate_vectors.py --check
.venv/bin/python verify_existing_vectors.py
.venv/bin/python verify_integers_dtypes.py
.venv/bin/python verify_continuous.py
.venv/bin/python verify_sampling.py
.venv/bin/python verify_discrete.py
.venv/bin/python verify_extended.py
```

`check_manifest.py` uses only the Python standard library and verifies the
generator hash, vector checksums/sizes, and that no vector files are missing or
unlisted.

### CI

`.github/workflows/ci.yml` runs format and Clippy checks, `cargo test
--workspace`, default/feature/target builds (`--no-default-features`, `random`,
`wasm32-unknown-unknown`, `thumbv7em-none-eabi`), the `forbid(unsafe_code)` and
default-feature dependency audits, the stdlib manifest check, and a separate
pinned-NumPy job that verifies vectors are reproducible
(`generate_vectors.py --check`) and runs all verification scripts
(`verify_existing_vectors.py`, `verify_integers_dtypes.py`,
`verify_continuous.py`, `verify_sampling.py`, `verify_discrete.py`,
`verify_extended.py`).

## Attribution

Algorithms and constants come from NumPy's `numpy/random/bit_generator.pyx`
(SeedSequence, derived from Melissa O'Neill's `seed_seq` alternative),
`numpy/random/src/pcg64/pcg64.{h,c}` (PCG64, Melissa O'Neill / Robert Kern),
`numpy/random/_generator.pyx`,
`numpy/random/src/distributions/distributions.c`, and
`numpy/random/_bounded_integers.pyx.in` (integers, continuous, sampling, and
discrete distributions), all distributed under permissive licenses
(MIT/Apache-2.0/BSD-3-Clause notices in the upstream files).
