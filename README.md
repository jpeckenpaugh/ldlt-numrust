# ldlt-numrust

GitHub repository: <https://github.com/jpeckenpaugh/ldlt-numrust>  
crates.io package: [`numrust`](https://crates.io/crates/numrust)

A `no_std`, zero-dependency, `unsafe`-free Rust port of NumPy's
`SeedSequence`, built-in bit generators (`PCG64`, `PCG64DXSM`, `MT19937`,
`Philox`, `SFC64`), `Generator` sampling APIs (integers, continuous draws,
sampling, discrete, extended univariate and multivariate distributions),
legacy MT19937-based `RandomState`, core dtype/NEP 50 promotion semantics,
`no_std` array containers/views/ufuncs/reductions/sorting (with an optional
`alloc` feature for dynamic-dimensional arrays), and deterministic pure-Rust
elementary math functions (with an opt-in `math` feature).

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
vectors match bit-for-bit across seeding, all bit generators, integer dtypes,
continuous draws, sampling, discrete distributions, and core dtype
promotion/casting. Float evaluation policy: arithmetic-exact paths are matched
exactly, while libm/FMA-dependent branches are documented with ULP tolerances
for cross-platform portability. Legacy `RandomState` integer/state streams are
exact; its `normal` and `gamma` float branches use a documented 18 ULP
tolerance against the macOS arm64 NumPy libm reference. Extended univariate
transcendentals and `dirichlet` use pure-Rust math helpers checked within a
documented `1e-12` relative tolerance (zeros exact) while generator state
streams stay exact; multinomial draws are exact integers. Multivariate-normal
Cholesky outputs are bit-exact on 59 of 60 checked values (`1e-12` relative
tolerance on the remaining one), and `eigh`/`svd` use a deterministic
symmetric Jacobi factorizer with documented LAPACK sign/order deviations
(random stream and state remain exact).

## Workspace layout

- `numrust` (repository root): facade crate preserving the public
  `numrust::{SeedSequence, PCG64, Generator, ...}` exports and re-exporting
  `numrust_core`, `numrust_array`, and `numrust_ufunc` items. Default features:
  `random`, `core`, `array`, `ufunc` (all optional); `ufunc` includes `array`
  and `core`, `array` includes `core`; `alloc` forwards to
  `numrust-array?/alloc` and enables `ArrayD`. The opt-in `math` feature
  forwards to `numrust-math` and exposes it as the `numrust::math` module
  (module path avoids collisions with ufunc facade names such as `power`).
  `no_std`, no external dependencies, no `unsafe`.
- `crates/numrust-random`: implementation of `SeedSequence` and spawning
  helpers, `BitGenerator` and the five built-in bit generators, `Generator`
  (integers, continuous, sampling, discrete, extended univariate and
  multivariate distributions), legacy `RandomState`, and the error types.
- `crates/numrust-core`: `no_std` core dtype system with 14 dtypes
  (`bool`, `int8`–`int64`, `uint8`–`uint64`, `float16`/`float32`/`float64`,
  `complex64`/`complex128`), `iinfo`/`finfo` bounds, NEP 50 weak-scalar
  promotion, casting rules/conversions, and scalar conversion helpers.
- `crates/numrust-array`: `no_std` array containers and semantics — `Shape`,
  `Strides`, `ArrayView`/`ArrayViewMut` with slicing, basic indexing,
  broadcasting, reshape, transpose, and assignment; `alloc`-gated `ArrayD`.
- `crates/numrust-ufunc`: `no_std` ufuncs and array operations — arithmetic
  and comparison/logical ufuncs, reductions (`sum`, `prod`, `min`, `max`,
  `mean`, `var`, `std`, `argmin`, `argmax`, `any`, `all`,
  `count_nonzero`), sorting/searching (`sort`, `argsort`, `unique`), and
  `concat`/`stack`.
- `crates/numrust-math`: deterministic pure-Rust `no_std` elementary math
  functions (31 unary, 14 binary f64/f32 operations) matching NumPy 2.5.5
  math ufunc semantics, including Payne-Hanek argument reduction for huge trig
  inputs up to `1e300`. Features: `default = []`; `std` and reserved/no-op
  `platform-libm` do not change the verified pure-Rust numerical path.
- `tools/numpy_oracle/`: offline Python/NumPy tooling that generates and
  verifies the checked-in reference vectors under
  `tools/numpy_oracle/vectors/` (NumPy 2.5.5), including the generator,
  manifest checker, and per-surface verification scripts (including
  `verify_promotion.py`, `verify_array_semantics.py`, and
  `verify_math_functions.py`). Python is not needed to build or test the Rust
  crates.

## Compatibility matrix (v5)

Per `plan.md` scope tiers:

| Tier | Area | Status (v5) |
|---|---|---|
| 1 | Random: `SeedSequence`, bit generators, `Generator` distributions, legacy `RandomState` | **Implemented and tested:** `SeedSequence` with spawning helpers (`spawn`, `spawn_one`, `spawn_into`, `spawn_key`, `entropy_words`, `pool_size`, `n_children_spawned`, `set_n_children_spawned`, `from_words_with_children`, `entropy_complete`); all five built-in bit generators (`PCG64`, `PCG64DXSM`, `MT19937`, `Philox`, `SFC64`) via the extended `BitGenerator` trait (`next_double`, `supports_advance`) and `Generator<B>`; `Generator` with PCG64 for all integer dtypes (`uint8`–`uint64`, `int8`–`int64`, Lemire and masked); continuous draws (`random`, `uniform`, `standard_normal`, `normal`, `standard_exponential`, `exponential`, f64/f32 variants, `bytes`); sampling (`choice_*`, `random_interval`, `shuffle`, `shuffle_axis`, `permutation_range`, `permutation`, `permutation_axis`, `permuted`); discrete (`binomial`, `poisson`, `geometric`, `negative_binomial`, `hypergeometric`, `logseries`, plus scalar `_one` variants); extended univariate (`standard_gamma`, `gamma`, `beta`, `chisquare`, `f`, `standard_t`, `lognormal`, `logistic`, `weibull`, `pareto`, `rayleigh`, `laplace`, `triangular`, plus `_one` variants); multivariate (`multinomial`, `dirichlet`, `multivariate_normal` with `cholesky`/`eigh`/`svd` symmetric-PSD paths); legacy `RandomState`/`LegacyRandomState` with `LegacyState`, legacy seeding/state access, and legacy methods (`randint`, `random`, `rand`, `random_integers`, `choice`, `permutation`, `shuffle`, `bytes`, `normal`, `standard_normal`, `gamma`, `poisson`); and error types (`IntegerError`, `UniformError`, `ScaleError`, `SamplingError`, `DiscreteError`, `ExtendedError`, `LegacySeedError`, `LegacyError`, `SpawnError`, `StateError`). State serialization: plain-data state access exists for generators and legacy state; pickling-style serialization is out of scope. |
| 2 | Array semantics: dtypes, casting/NEP 50 promotion, broadcasting, strides/views, indexing, ufuncs, reductions, sorting | **Implemented and tested (core surface):** dtype system (`numrust-core`, 14 dtypes including `float16`/complex, bounds, NEP 50 promotion, casting, scalar conversion); `numrust-array` shapes/strides/views, slicing, basic indexing, broadcasting, reshape, transpose, and assignment, plus `alloc`-gated `ArrayD`; `numrust-ufunc` arithmetic/comparison/logical ufuncs, reductions (`sum`, `prod`, `min`, `max`, `mean`, `var`, `std`, `argmin`, `argmax`, `any`, `all`, `count_nonzero`), sort/argsort/unique, and concat/stack. **Deferred/remaining:** fancy indexing (integer-array and boolean masks); general introsort tie behavior outside pinned vectors; pairwise summation parity for large arrays; optional broader ufunc math/special coverage. |
| 3 | Numeric heavyweights: math/special functions, FFT, general linalg | **Implemented and tested (elementary math):** opt-in `numrust-math` crate (facade module `numrust::math`, feature `math`) provides 31 unary and 14 binary no_std pure-Rust f64/f32 elementary functions matching all 4,863 math-function oracle cases within the documented ULP policy (exact for `abs`/`sign`/rounding/`sqrt`/selection/`copysign`, `<= 1 ULP` for `deg2rad`/`rad2deg`, `<= 4 ULP` for transcendentals; NaN payload/sign and RuntimeWarnings not modeled). Multivariate distributions (including MVN `cholesky`/`eigh`/`svd` internal linalg) are done under `random`. Special functions are not separately exposed by NumPy 2.5.5 (`erf`/`gamma` absent); FFT and general linalg remain pending (only MVN's internal linalg exists). |
| 4 | Object/string/datetime dtypes, `.npy` I/O, printing/repr, masked arrays, OS entropy, Python interop | **Out of scope** — documented non-goals. |

## Scope

Included:

- `SeedSequence<const POOL_SIZE: usize = 4>` with `from_words`,
  `from_words_with_children`, `from_entropy_values`, `from_u64`, `from_u128`,
  `from_u128_with_spawn`, `generate_state_u32`, `generate_state_u64`, `pool()`,
  and spawning/state helpers (`spawn`, `spawn_one`, `spawn_into`, `spawn_key`,
  `entropy_words`, `entropy_complete`, `pool_size`, `n_children_spawned`,
  `set_n_children_spawned`).
- Bit generators `PCG64`, `PCG64DXSM`, `MT19937`, `Philox`, and `SFC64` with
  seeding/state constructors and accessors, `next_u64`, `next_u32`,
  `next_double`, state/cache access, and `advance` where NumPy supports it
  (`PCG64`, `PCG64DXSM`, `Philox`; not `MT19937`/`SFC64`).
- `BitGenerator` trait (including `next_double` and `supports_advance`) and
  `Generator<B>` with `from_seed_u64`, `from_seed_u128`, and accessors for the
  wrapped bit generator.
- Legacy `RandomState` (alias `LegacyRandomState`) with legacy MT19937 seeding
  and `LegacyState` access, `randint`, `random`/`random_sample`/`rand`,
  `random_integers`, `choice`, `permutation`, `shuffle`, `bytes`,
  `normal`/`standard_normal`, `gamma`, and `poisson`.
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
- Extended univariate: `standard_gamma`, `gamma`, `beta`, `chisquare`, `f`,
  `standard_t`, `lognormal`, `logistic`, `weibull`, `pareto`, `rayleigh`,
  `laplace`, `triangular` (slice and scalar `_one` variants) with
  `ExtendedError` contracts; outputs use deterministic pure-Rust math helpers
  verified within a documented `1e-12` relative tolerance while stream state
  is exact.
- Multivariate: `multinomial` (exact integer draws), `dirichlet`, and
  `multivariate_normal` (caller-provided scratch, `cholesky`/`eigh`/`svd`
  symmetric-PSD factorization paths, `CheckValid` modes) with documented
  tolerance/LAPACK sign-order deviations for `eigh`/`svd`.
- Core dtype layer via the optional `core` feature (`numrust-core`, enabled by
  default): 14 dtypes (`bool`, `int8`–`int64`, `uint8`–`uint64`, `float16`,
  `float32`, `float64`, `complex64`, `complex128`), exact `iinfo`/`finfo`
  bounds, NEP 50 weak-scalar and strong promotion, casting modes and scalar
  conversions, and scalar wrapper types.
- Array layer via the optional `array` feature (`numrust-array`, includes
  `core`): `Shape`, `Strides`, `ArrayView`/`ArrayViewMut`, slicing, basic
  indexing, broadcasting, reshape, transpose, assignment, and `ArrayD` under
  the `alloc` feature.
- Ufunc layer via the optional `ufunc` feature (`numrust-ufunc`, includes
  `array` and `core`): unary/binary arithmetic, comparison, and logical
  ufuncs; reductions `sum`, `prod`, `min`, `max`, `mean`, `var`, `std`,
  `argmin`, `argmax`, `any`, `all`, `count_nonzero`; sorting/`argsort`/
  `unique`; `concat`/`stack`. Default features enable `random`, `core`,
  `array`, and `ufunc`; `alloc` enables `ArrayD` and is tested.
- Math layer via the optional `math` feature (`numrust-math`, not enabled by
  default, exposes `numrust::math`): 31 unary and 14 binary f64/f32 elementary
  functions matching NumPy 2.5.5 math ufunc semantics, checked against all
  4,863 oracle cases with exact IEEE/special-value contracts. `no_std` and
  dependency-free; `std` and reserved `platform-libm` features do not alter
  the deterministic pure-Rust backend.

Not included (planned or documented non-goals):

- Pickling-style state serialization (plain-data state access and
  restore via `LegacyState`/`from_state` are included; serialization is out of
  scope).
- Fancy indexing (integer-array and boolean-mask indexing) is deferred;
  general introsort tie ordering outside pinned vectors, pairwise summation
  parity for large arrays, and broader ufunc math/special coverage remain
  optional/deferred.
- Special functions, FFT, and general linalg remain out of scope/pending;
  NumPy 2.5.5 exposes no general special-function ufuncs (`erf`/`gamma`
  absent), and only multivariate-normal internal linalg exists.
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
cargo test --workspace --features alloc
cargo test --workspace --all-features
cargo test --workspace --features math
cargo check --no-default-features
cargo check --no-default-features --features random
cargo check --no-default-features --features core
cargo check --no-default-features --features array
cargo check --no-default-features --features ufunc
cargo check --no-default-features --features math
cargo check --no-default-features --features array,alloc
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --workspace --all-targets --features alloc -- -D warnings
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo check --target wasm32-unknown-unknown --no-default-features --features math
cargo check --target thumbv7em-none-eabi --no-default-features --features math
python3 tools/numpy_oracle/check_manifest.py
```

The library itself is `#![no_std]`, forbids `unsafe`, and has no
non-workspace dependencies under default features; tests use the normal Rust
test harness. The facade's default features are `random`, `core`, `array`, and
`ufunc`; `core`/`array` can be selected without `random` for
`no_std`/no-allocator builds, and `alloc` enables `ArrayD` (tested in CI).
Test vectors in `tests/numpy_vectors.rs`, the `tests/generator_*.rs` suites
(including `generator_extended.rs` for extended univariate and multivariate
draws), `tests/generator_bitgenerators.rs`, and `tests/legacy_randomstate.rs`
(with helpers under `tests/support/`) match the generated NumPy 2.5.5
reference vectors under `tools/numpy_oracle/vectors/`. `numrust-core` has its
own oracle tests under `crates/numrust-core/tests/` for promotion, casting,
scalars, and bounds; `numrust-array` and `numrust-ufunc` have tests for
shape/view behavior, allocation-gated arrays, and oracle-checked array
semantics (`crates/numrust-array/tests/`, `crates/numrust-ufunc/tests/`),
with facade smoke tests in `tests/array_facade.rs` and `tests/ufunc_facade.rs`.
`numrust-math` has crate oracle tests in
`crates/numrust-math/tests/oracle_math_functions.rs` (all 4,863 cases),
edge-behavior checks in `edge_behavior.rs`, and a facade feature test in
`tests/math_facade.rs`. Math accuracy policy: exact for `abs`/`sign`/rounding/
`sqrt`/selection/`copysign`; `<= 1 ULP` for `deg2rad`/`rad2deg`; `<= 4 ULP`
for transcendentals and modular functions; NaN payload/sign bits and
RuntimeWarnings are not modeled.
Legacy `normal`/`gamma` float comparisons use a documented 18 ULP tolerance
against the macOS arm64 NumPy libm reference; integer and state streams are
exact. Extended univariate transcendentals and `dirichlet` use a documented
`1e-12` relative tolerance (zeros exact) with exact stream state; multinomial
is exact. `multivariate_normal` `cholesky` is bit-exact on 59 of 60 checked
values (`1e-12` relative tolerance on the last); `eigh`/`svd` verify covariance
reconstruction and canonical-vector agreement where LAPACK eigenvector signs
match, using a deterministic Jacobi factorizer.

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
.venv/bin/python verify_bitgenerators.py
.venv/bin/python verify_legacy.py
.venv/bin/python verify_promotion.py
.venv/bin/python verify_array_semantics.py
.venv/bin/python verify_math_functions.py
```

`verify_bitgenerators.py` checks `vectors/bitgenerators.json` across
`PCG64`, `PCG64DXSM`, `MT19937`, `Philox`, and `SFC64`; `verify_legacy.py`
checks `vectors/legacy.json` for legacy `RandomState`. Phase 3 oracle
verifiers `verify_promotion.py` and `verify_array_semantics.py` check
`vectors/promotion.json` (dtype bounds, NEP 50 promotion, casting, scalar
conversion) and `vectors/array_semantics.json` (broadcasting, ufuncs, indexing,
reductions, sorting, concatenate/stack) against pinned NumPy 2.5.5.
`verify_math_functions.py` checks `vectors/math_functions.json`, the oracle
for elementary unary/binary float64/float32 ufuncs, special inputs, dtypes,
warnings, and outputs under the documented ULP tolerances (plus the rendered
math summary).
`check_manifest.py` uses only the Python standard library and verifies the
generator hash, vector checksums/sizes, and that no vector files are missing or
unlisted.

### CI

`.github/workflows/ci.yml` runs format and Clippy checks (default, `alloc`,
and `--all-features`), `cargo test --workspace` (default, `alloc`, and
`--all-features`), default/feature/target builds (`--no-default-features`,
`random`, `core`, `array`, `ufunc`, `math`, `array,alloc`, plus
`wasm32-unknown-unknown` and `thumbv7em-none-eabi` checks including `math`),
the `forbid(unsafe_code)` and default-feature dependency audits, the stdlib
manifest check, and a separate pinned-NumPy job
that verifies vectors are reproducible (`generate_vectors.py --check`) and
runs all verification scripts (`verify_existing_vectors.py`,
`verify_integers_dtypes.py`, `verify_continuous.py`, `verify_sampling.py`,
`verify_discrete.py`, `verify_extended.py`, `verify_bitgenerators.py`,
`verify_legacy.py`, `verify_promotion.py`, `verify_array_semantics.py`,
`verify_math_functions.py`).

## Attribution

Algorithms and constants come from NumPy's `numpy/random/bit_generator.pyx`
(SeedSequence and spawning, derived from Melissa O'Neill's `seed_seq`
alternative), `numpy/random/src/pcg64/pcg64.{h,c}` (PCG64/PCG64DXSM, Melissa
O'Neill / Robert Kern), `numpy/random/src/{mt19937,philox,sfc64}/` and the
matching `_*.pyx` bindings (MT19937, Philox, SFC64; MT19937 also follows
Matsumoto and Nishimura), `numpy/random/_generator.pyx`,
`numpy/random/_mt19937.pyx`/`mtrand.pyx` (legacy `RandomState`),
`numpy/random/src/distributions/distributions.c`, and
`numpy/random/_bounded_integers.pyx.in` (integers, continuous, sampling,
discrete, and legacy distributions), all distributed under permissive
licenses (MIT/Apache-2.0/BSD-3-Clause notices in the upstream files).
