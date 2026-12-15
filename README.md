# ldlt-numrust

GitHub repository: <https://github.com/jpeckenpaugh/ldlt-numrust>  
crates.io package: [`numrust`](https://crates.io/crates/numrust)

A `no_std`, zero-dependency, `unsafe`-free Rust port of NumPy's
`SeedSequence`, built-in bit generators (`PCG64`, `PCG64DXSM`, `MT19937`,
`Philox`, `SFC64`), `Generator` sampling APIs (integers, continuous draws,
sampling, discrete, extended univariate and multivariate distributions),
legacy MT19937-based `RandomState`, core dtype/NEP 50 promotion semantics,
`no_std` array containers/views/ufuncs/reductions/sorting (with an optional
`alloc` feature for dynamic-dimensional arrays), deterministic pure-Rust
elementary math functions (opt-in `math` feature), caller-buffer FFT
operations (opt-in `fft` feature), and caller-buffer linear algebra (opt-in
`linalg` feature).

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

Phase 5 adds two opt-in, `no_std`, zero-external-dependency crates in the same
caller-buffer style and with the same `unsafe`-free policy:

- `numrust-fft`: all 514 oracle transform/frequency cases and 40 error
  contracts pass. General `f64`/`Complex128` transforms are compared with
  NumPy 2.5.5 pocketfft at `rtol = atol = 1e-12` (a pure-Rust mixed-radix
  backend is not bit-identical to pocketfft); shifts and frequency generators
  are exact and checked bit-for-bit. No allocation is required: callers pass
  output and scratch slices (`scratch.len() >= 4 * L`, largest transformed
  axis length `L`). The crate's optional `alloc` feature adds `*_vec`
  conveniences.
- `numrust-linalg`: all 568 oracle cases and 41 error contracts pass.
  Unique-output operations (`solve`, `inv`, `det`, `slogdet`, `cholesky`,
  `norm`, `matrix_power`, `matmul`, `dot`, `transpose`) are checked with
  documented tolerances (f64 `rtol = atol = 1e-12`, f32 `rtol = 1e-5`/
  `atol = 1e-6`, ill-conditioned fixtures `rtol = 1e-6`/`atol = 1e-8`; integer
  `matrix_power`/`matmul`/`dot`/`transpose` exact). Sign/order-ambiguous
  decompositions (`qr`, `svd`, `eig`, `eigh`) are checked by algebraic
  invariants and unique spectral values rather than LAPACK element-wise
  equality. Every routine writes into caller-provided output/scratch slices
  and never allocates.

## Workspace layout

- `numrust` (repository root): facade crate preserving the public
  `numrust::{SeedSequence, PCG64, Generator, ...}` exports and re-exporting
  `numrust_core`, `numrust_array`, and `numrust_ufunc` items. Default features:
  `random`, `core`, `array`, `ufunc` (all optional); `ufunc` includes `array`
  and `core`, `array` includes `core`. Opt-in `math`, `fft`, and `linalg`
  features forward to `numrust-math`, `numrust-fft`, and `numrust-linalg` and
  expose `numrust::math`, `numrust::fft`, and `numrust::linalg` modules
  (module paths avoid collisions with ufunc facade names such as `power`);
  `fft` and `linalg` include `core` and `math`. The `alloc` feature forwards
  to `numrust-array?/alloc` and enables `ArrayD`; `numrust-fft`'s separate
  `alloc` feature enables its `*_vec` helpers. `no_std`, no external
  dependencies, no `unsafe`.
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
- `crates/numrust-fft`: `no_std`, zero-external-dependency FFT operations —
  caller-buffer `fft`, `ifft`, `rfft`, `irfft`, `fft2`, `ifft2`, `fftn`,
  `ifftn`, exact `fftshift`/`ifftshift`/`fftfreq`/`rfftfreq`, real and complex
  inputs, `axis`/`n`/`s`/`norm` handling, and NumPy-compatible error
  contracts. Alloc-free by default (`scratch.len() >= 4 * L`); optional
  `alloc` feature adds `*_vec` helpers. Uses a mixed-radix Cooley–Tukey core
  (direct DFT for prime factors and small lengths).
- `crates/numrust-linalg`: `no_std`, zero-external-dependency linear algebra —
  caller-buffer `solve`, `inv`, `det`, `slogdet`, `cholesky`, `qr`, `svd`,
  `eig` (complex output for real matrices), `eigh`, `norm`, `matrix_power`
  (plus exact-integer `matrix_power_i64`), `matmul`, `dot`, and `transpose`,
  with scratch-length helpers and NumPy-compatible error contracts. No
  allocation and no fixed matrix-size limit.
- `tools/numpy_oracle/`: offline Python/NumPy tooling that generates and
  verifies the checked-in reference vectors under
  `tools/numpy_oracle/vectors/` (NumPy 2.5.5), including the generator,
  manifest checker, and per-surface verification scripts (including
  `verify_promotion.py`, `verify_array_semantics.py`,
  `verify_math_functions.py`, `verify_fft.py`, and `verify_linalg.py`).
  Python is not needed to build or test the Rust crates.

## Compatibility matrix (v6)

Per `plan.md` scope tiers (all phases 0–5 implemented):

| Tier | Area | Status (v6) |
|---|---|---|
| 1 | Random: `SeedSequence`, bit generators, `Generator` distributions, legacy `RandomState` | **Complete:** `SeedSequence` with spawning helpers (`spawn`, `spawn_one`, `spawn_into`, `spawn_key`, `entropy_words`, `pool_size`, `n_children_spawned`, `set_n_children_spawned`, `from_words_with_children`, `entropy_complete`); all five built-in bit generators (`PCG64`, `PCG64DXSM`, `MT19937`, `Philox`, `SFC64`) via the extended `BitGenerator` trait (`next_double`, `supports_advance`) and `Generator<B>`; `Generator` with PCG64 for all integer dtypes (`uint8`–`uint64`, `int8`–`int64`, Lemire and masked); continuous draws (`random`, `uniform`, `standard_normal`, `normal`, `standard_exponential`, `exponential`, f64/f32 variants, `bytes`); sampling (`choice_*`, `random_interval`, `shuffle`, `shuffle_axis`, `permutation_range`, `permutation`, `permutation_axis`, `permuted`); discrete (`binomial`, `poisson`, `geometric`, `negative_binomial`, `hypergeometric`, `logseries`, plus scalar `_one` variants); extended univariate (`standard_gamma`, `gamma`, `beta`, `chisquare`, `f`, `standard_t`, `lognormal`, `logistic`, `weibull`, `pareto`, `rayleigh`, `laplace`, `triangular`, plus `_one` variants); multivariate (`multinomial`, `dirichlet`, `multivariate_normal` with `cholesky`/`eigh`/`svd` symmetric-PSD paths); legacy `RandomState`/`LegacyRandomState` with `LegacyState`, legacy seeding/state access, and legacy methods (`randint`, `random`, `rand`, `random_integers`, `choice`, `permutation`, `shuffle`, `bytes`, `normal`, `standard_normal`, `gamma`, `poisson`); and error types (`IntegerError`, `UniformError`, `ScaleError`, `SamplingError`, `DiscreteError`, `ExtendedError`, `LegacySeedError`, `LegacyError`, `SpawnError`, `StateError`). State serialization: plain-data state access exists for generators and legacy state; pickling-style serialization is out of scope. |
| 2 | Array semantics: dtypes, casting/NEP 50 promotion, broadcasting, strides/views, indexing, ufuncs, reductions, sorting | **Complete with documented deferrals:** dtype system (`numrust-core`, 14 dtypes including `float16`/complex, bounds, NEP 50 promotion, casting, scalar conversion); `numrust-array` shapes/strides/views, slicing, basic indexing, broadcasting, reshape, transpose, and assignment, plus `alloc`-gated `ArrayD`; `numrust-ufunc` arithmetic/comparison/logical ufuncs, reductions (`sum`, `prod`, `min`, `max`, `mean`, `var`, `std`, `argmin`, `argmax`, `any`, `all`, `count_nonzero`), sort/argsort/unique, and concat/stack. **Deferred:** fancy indexing (integer-array and boolean masks); general introsort tie behavior outside pinned vectors; pairwise summation parity for large arrays; optional broader ufunc math/special coverage. |
| 3 | Numeric heavyweights: math/special functions, FFT, general linalg | **Complete with documented tolerances/deferrals:** `numrust-math` (opt-in `math`, facade `numrust::math`) provides 31 unary and 14 binary no_std pure-Rust f64/f32 elementary functions matching all 4,863 math-function oracle cases within the documented ULP policy (exact for `abs`/`sign`/rounding/`sqrt`/selection/`copysign`, `<= 1 ULP` for `deg2rad`/`rad2deg`, `<= 4 ULP` for transcendentals; NaN payload/sign and RuntimeWarnings not modeled). `numrust-fft` (opt-in `fft`, facade `numrust::fft`) implements `fft`/`ifft`/`rfft`/`irfft`/`fft2`/`ifft2`/`fftn`/`ifftn` plus exact `fftshift`/`ifftshift`/`fftfreq`/`rfftfreq`, passing all 514 oracle cases and 40 errors with f64 tolerance `1e-12` and documented pocketfft divergence. `numrust-linalg` (opt-in `linalg`, facade `numrust::linalg`) implements `solve`/`inv`/`det`/`slogdet`/`cholesky`/`qr`/`svd`/`eig`/`eigh`/`norm`/`matrix_power`/`matmul`/`dot`/`transpose`, passing all 568 oracle cases and 41 errors under documented tolerances and algebraic invariants for sign/order-ambiguous factorizations. Multivariate distributions (including MVN `cholesky`/`eigh`/`svd` internal linalg) are done under `random`. **Deferred:** separate special-function ufuncs (not exposed by NumPy 2.5.5; `erf`/`gamma` absent); complex linalg inputs; negative `i64` matrix powers; FFT `f32`/`Complex64` oracle vectors, Bluestein acceleration for large prime lengths. |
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
- FFT layer via the optional `fft` feature (`numrust-fft`, includes `core`
  and `math`, exposes `numrust::fft`): caller-buffer `fft`, `ifft`, `rfft`,
  `irfft`, `fft2`, `ifft2`, `fftn`, `ifftn` for `f64`/`f32` real and
  `Complex128`/`Complex64` input via `ComplexInput`, with NumPy `axis`/`n`/`s`
  and `Norm` (`backward`/`forward`/`ortho`) semantics; exact
  `fftshift`/`ifftshift`/`fftfreq`/`rfftfreq`. Transforms require an output
  slice of the exact size and scratch of at least `4 * L` (`L` = largest
  transformed length), and return NumPy-compatible `FftError` contracts for
  invalid arguments/lengths. All 514 oracle cases and 40 error cases pass;
  `f64`/`Complex128` transforms use `rtol = atol = 1e-12` against pocketfft
  (shifts/frequencies exact). `numrust-fft`'s optional `alloc` feature adds
  `fft_vec`/`ifft_vec`/`rfft_vec`/`irfft_vec`/`fftshift_vec`/`ifftshift_vec`/
  `fftfreq_vec`/`rfftfreq_vec`; the facade `alloc` feature does not enable
  them (enable the `numrust-fft` crate's `alloc` feature directly for now).
- Linalg layer via the optional `linalg` feature (`numrust-linalg`, includes
  `core` and `math`, exposes `numrust::linalg`): caller-buffer `solve`, `inv`,
  `det`, `slogdet`, `cholesky`, `qr`, `svd`, `eig` (complex eigenvalues and
  eigenvectors for real matrices), `eigh`, `norm`, `matrix_power` (floating
  point; `matrix_power_i64` preserves exact `i64`), `matmul`, `dot`, and
  `transpose`, with scratch-length helpers and `LinAlgError` contracts. All 568
  oracle cases and 41 error cases pass using documented tolerances (f64
  `rtol = atol = 1e-12`, f32 `rtol = 1e-5`/`atol = 1e-6`, ill-conditioned
  `rtol = 1e-6`/`atol = 1e-8`) and algebraic invariants for `qr`/`svd`/`eig`/
  `eigh` sign/order ambiguity.

Not included (planned or documented non-goals/limitations):

- Pickling-style state serialization (plain-data state access and
  restore via `LegacyState`/`from_state` are included; serialization is out of
  scope).
- Fancy indexing (integer-array and boolean-mask indexing) is deferred;
  general introsort tie ordering outside pinned vectors, pairwise summation
  parity for large arrays, and broader ufunc math/special coverage remain
  optional/deferred.
- Special-function ufuncs are not separately exposed (NumPy 2.5.5 exposes no
  general `erf`/`gamma` ufuncs); multivariate-normal internal linalg stays in
  `random` alongside the public `linalg` crate.
- FFT limitations: general transform outputs are tolerance-evaluated, not
  bit-identical to NumPy's pocketfft; prime-length transforms use an `O(n^2)`
  direct DFT base (no Bluestein yet); `f32`/`Complex64` works via the generic
  API but the pinned FFT oracle vectors cover only `f64`/`Complex128`
  transforms and `f64` frequencies.
- Linalg limitations: complex **inputs** are not implemented (`eig` does
  produce complex outputs); `matmul`/`dot`/`transpose` cover real
  `f64`/`f32`/`i64`; `matrix_power_i64` rejects negative powers (the code
  returns a documented `LinAlgError` rather than an integer inverse);
  `qr`/`svd`/`eig`/`eigh` signs and ordering are implementation-defined and
  `eig` has a convergence guard falling back to the current diagonal on
  pathological inputs.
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
# `default-members` includes the root facade and every crate, so a bare
# `cargo test` (or `cargo test --all-targets`) runs the entire workspace.
cargo test --all-targets
cargo test --workspace --all-features --all-targets
cargo test --workspace
cargo test --workspace --features alloc
cargo test --workspace --all-features
cargo test --workspace --features math
cargo test --workspace --features fft
cargo test --workspace --features linalg
cargo test --workspace --features fft,linalg
cargo test -p numrust-fft --all-features
cargo test -p numrust-linalg
cargo check --no-default-features
cargo check --no-default-features --features random
cargo check --no-default-features --features core
cargo check --no-default-features --features array
cargo check --no-default-features --features ufunc
cargo check --no-default-features --features math
cargo check --no-default-features --features fft
cargo check --no-default-features --features linalg
cargo check --no-default-features --features fft,linalg
cargo check --no-default-features --features array,alloc
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --workspace --all-targets --features alloc -- -D warnings
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo check --target wasm32-unknown-unknown --no-default-features --features math
cargo check --target wasm32-unknown-unknown --no-default-features --features fft
cargo check --target wasm32-unknown-unknown --no-default-features --features linalg
cargo check --target wasm32-unknown-unknown --no-default-features --features fft,linalg
cargo check --target thumbv7em-none-eabi --no-default-features --features math
cargo check --target thumbv7em-none-eabi --no-default-features --features fft
cargo check --target thumbv7em-none-eabi --no-default-features --features linalg
cargo check --target thumbv7em-none-eabi --no-default-features --features fft,linalg
python3 tools/numpy_oracle/check_manifest.py
```

`Cargo.lock` is committed to the repository for reproducible workspace
builds. A root `Dockerfile` provides a reproducible Debian-based environment
with the stable Rust toolchain (rustfmt/clippy plus the wasm32/thumb targets)
and Python 3.12 for the oracle tooling; it runs
`cargo test --workspace --all-features --all-targets`. `config/default.toml`
holds informational default run/verification settings (the canonical test
command, workspace/all-targets/all-features flags, formatting and clippy
commands); it is a convenience descriptor for scorecards and tooling, not a
file loaded or required by the `numrust` crate.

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
`numrust-fft` has crate oracle tests in
`crates/numrust-fft/tests/fft_oracle.rs` (all 514 transform/frequency cases
within `rtol = atol = 1e-12` for f64/Complex128; exact shifts and
frequencies; all 40 error contracts) plus `extra.rs` for alloc helpers,
f32/Complex64 roundtrips, and edge behavior. `numrust-linalg` has crate oracle
tests in `crates/numrust-linalg/tests/oracle_linalg.rs` (all 568 cases,
41 error contracts, exact integer paths, tolerance-checked unique outputs,
and algebraic invariants for QR/SVD/eig/eigh) plus `edge_cases.rs`; the oracle
is also replayed independently by `verify_linalg.py`.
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
.venv/bin/python verify_fft.py
.venv/bin/python verify_linalg.py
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
math summary). Phase 5 verifiers `verify_fft.py` and `verify_linalg.py` check
`vectors/fft.json` (514 successful cases + 40 error contracts) and
`vectors/linalg.json` (568 successful cases + 41 error contracts) against the
pinned NumPy 2.5.5 build: FFT replay exact-bit on NumPy's own pocketfft and
linalg unique outputs within per-case tolerances, sign/order-ambiguous
decompositions via algebraic invariants and spectral values, and all error
messages/classes exact. `check_manifest.py` uses only the Python standard library and verifies the
generator hash, vector checksums/sizes, and that no vector files are missing or
unlisted.

### CI

`.github/workflows/ci.yml` runs format and Clippy checks (default, `alloc`,
and `--all-features`), `cargo test --workspace` (default, `alloc`, and
`--all-features`), default/feature/target builds (`--no-default-features`,
`random`, `core`, `array`, `ufunc`, `math`, `fft`, `linalg`, `fft,linalg`,
`array,alloc`, plus `wasm32-unknown-unknown` and `thumbv7em-none-eabi`
checks including `math`, `fft`, `linalg`, and `fft,linalg`), the
`forbid(unsafe_code)` and default-feature dependency audits, the stdlib
manifest check, and a separate pinned-NumPy job
that verifies vectors are reproducible (`generate_vectors.py --check`) and
runs all verification scripts (`verify_existing_vectors.py`,
`verify_integers_dtypes.py`, `verify_continuous.py`, `verify_sampling.py`,
`verify_discrete.py`, `verify_extended.py`, `verify_bitgenerators.py`,
`verify_legacy.py`, `verify_promotion.py`, `verify_array_semantics.py`,
`verify_math_functions.py`, `verify_fft.py`, `verify_linalg.py`).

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

Phase 3–5 references: dtype/promotion and ufunc semantics from NumPy's
`numpy/_core` (NEP 50 casting/promotion rules and ufunc loops), and the
elementary math function contracts from `numpy/_core`/`numpy/lib` ufuncs
(pure-Rust implementations). FFT wrappers, validation, `axis`/`n`/`s`/`norm`
semantics and tolerance guidance follow NumPy 2.5.5
`numpy/fft/_pocketfft.py` and its pocketfft backend
(`numpy/fft/pocketfft/pocketfft_hdronly.h`, pocketfft by Martin Reinecke);
the Rust backend is an independent mixed-radix implementation and is not
derived from pocketfft code. Linear algebra operations and error contracts
follow NumPy 2.5.5 `numpy/linalg/_linalg.py` and its LAPACK solver
conventions (`gesv`/`getrf`/`getri`/`getrs`, Householder QR, Jacobi
SVD/eigh, and `eig` complex QR iteration); the Rust routines are independent
implementations with LAPACK-compatible sign/order flexibility rather than
LAPACK source translations. NumPy, pocketfft, and LAPACK are distributed
under permissive licenses (BSD-3-Clause; LAPACK's modified BSD license).
