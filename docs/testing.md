# Testing, oracle tooling, and verification

## Evaluation philosophy

`numrust` is verified against an **offline, pinned NumPy 2.5.5 oracle** on the
canonical platform (macOS arm64). Python/NumPy is only needed to regenerate or
re-verify the checked-in JSON vectors; building and testing the Rust workspace
does not require Python.

Every checked-in vector file is generated deterministically from NumPy 2.5.5
and recorded with exact IEEE hex values (including signed zero and NaN/inf),
shapes/dtypes/scalar-vs-ndarray kinds, final generator state/cache fields, and
exact exception class/message contracts where applicable. The oracle is
replayed independently by per-surface Python verifiers against the pinned
NumPy build, while Rust tests consume the same JSON files (or mirrors/
hardcoded vectors) to verify the Rust implementation.

Accuracy is evaluated by area: arithmetic/state-exact paths use bit equality;
libm/FMA/pocketfft/LAPACK-dependent paths use documented ULP or
relative/absolute tolerances and algebraic invariants. A change that alters
vectors or manifests must be accompanied by regenerated vectors and a passing
`generate_vectors.py --check`.

## Vector suites and counts

Vectors live under `tools/numpy_oracle/vectors/`, with human-readable summaries
in matching `*.md` files (not part of the checksummed manifest) and a
`manifest.json` recording the NumPy version, metadata, generator script
hashes, and each vector file's SHA-256/size.

| Vector file | Contents / coverage |
|---|---|
| `seed_sequence.json` | `SeedSequence` u32/u64/u128 state, spawn keys, multi-word/large entropy |
| `pcg64.json` | `PCG64` initial state/increment, raw 64-bit streams, 32-bit split pairs, `advance` |
| `integers_u64.json` | `Generator.integers(..., dtype=uint64)`, Lemire and masked, boundaries and rejection loops |
| `integers_dtypes.json` | All 8 integer dtypes, both paths, half-open/`endpoint`/`high=None`, min/max boundaries, 352 value records + 64 error contracts (8 per dtype) |
| `continuous.json` | `random`, `uniform`, `standard_normal`, `standard_exponential`, `normal`, `exponential` (f64/f32 variants), `bytes`, cache-state fields, split sequences, error contracts |
| `sampling.json` | `choice` uniform/array/axis/weighted, `permutation`, `shuffle`, `permuted`, sequential cache checks, error contracts |
| `discrete.json` | `binomial`, `poisson`, `geometric`, `negative_binomial`, `hypergeometric`, `logseries`, branch seeds, sequential cases, error contracts |
| `extended.json` | 13 extended univariate distributions plus `multinomial`, `dirichlet`, `multivariate_normal`; 16 sections, shapes/order, final cache/state, error contracts |
| `bitgenerators.json` | All 5 generators: seeding forms/states, raw streams, state after draws, `Generator.random`/`integers`, cache sequences, state roundtrips, advance support/behavior |
| `legacy.json` | Legacy `RandomState`: constructors/states, `randint` all dtypes, `random`/`random_sample`/`rand`, `random_integers`, `choice`, `permutation`, `shuffle`, `bytes`, `normal`/`standard_normal`, `gamma`, `poisson`, sequential cache, state snapshots |
| `promotion.json` | 196 pairs + 2,744 triples, NEP 50 weak scalars/arithmetic/errors, `min_scalar_type`, 784 `can_cast` checks, 196 pair/1,204 value `astype` conversions + warnings, `iinfo`/`finfo` bounds hex |
| `array_semantics.json` | `broadcast_shapes`, ufuncs (incl. errors), basic indexing/slicing/assignment/view mutation, reductions, sort/argsort/unique, concatenate/stack |
| `math_functions.json` | 31 unary (2,497 cases) + 14 binary (2,366 cases) f64/f32 math ufuncs; 4,863 total (2,432 f64, 2,431 f32), 385 warning-record cases, special-function availability probes |
| `fft.json` | 514 transform/frequency cases + 40 error contracts; `fft`/`ifft`/`rfft`/`irfft`/`fft2`/`ifft2`/`fftn`/`ifftn`/`fftshift`/`ifftshift`/`fftfreq`/`rfftfreq`; lengths 1–100, 2-D/3-D, norms, axes, `n` truncation/padding |
| `linalg.json` | 568 cases + 41 error contracts across 65 fixtures: `solve`, `inv`, `det`, `slogdet`, `cholesky`, `qr`, `svd`, `eig`, `eigh`, `norm`, `matrix_power`, `matmul`, `@`, `dot`, `transpose` |

Notable details:

- **Integers:** Lemire vectors come from public
  `np.random.default_rng(seed).integers(..., dtype=np.uint64)` and are
  cross-checked against NumPy's compiled `random_bounded_uint64`; masked vectors
  call the compiled fill helper directly and are cross-checked against a
  pure-Python mirror. Signed dtypes reinterpret same-width unsigned fills.
- **Floats:** recorded as exact `float.hex()` strings (including `nan`/`inf`);
  float32 values are exact binary32 values widened to double hex.
- **Promotion:** all dtype tables cover 14 dtypes; out-of-range float-to-int
  `astype` sentinels are pinned to the canonical arm64 build and documented as
  platform-dependent.
- **Math:** inputs/outputs are fixed-width big-endian IEEE bit hex; inputs in
  `math_functions.json` use `np.float64`/`np.float32` scalars with warning
  capture; `float_power` float32 inputs return `float64`. The JSON
  `special_functions` section records that NumPy 2.5.5 has no public
  `erf`/`gamma` ufuncs and 0 special-function cases.
- **FFT:** real arrays use fixed-width IEEE hex; complex arrays store
  `{"re": hex, "im": hex}` pairs. `verify_fft.py` replays pocketfft bit-exactly;
  alternate backends use ~1e-12 relative tolerance (plus atol for near-zero
  bins), while length-1/impulse/constant/alternating patterns are exact.
- **Linalg:** arrays are exact IEEE hex (`int` encoding for integers); scalar
  results are 0-d array records; per-case tolerance/invariant metadata is
  stored (`*_invariants` for `qr`/`svd`/`eig`/`eigh`).

Per-file generation details and coverage tables are in
`tools/numpy_oracle/vectors/*.md`.

## Oracle tooling and manifest checks

`tools/numpy_oracle/` contains the generator, manifest checker, verifier
scripts, pinned requirements, and vectors. Python 3.12 with NumPy 2.5.5 is
pinned in `requirements.lock`; `requirements.txt` pins NumPy 2.5.5. Full setup
and per-script descriptions are in
[`tools/numpy_oracle/README.md`](../tools/numpy_oracle/README.md).

`check_manifest.py` uses only the Python standard library (no NumPy needed) and
verifies the generator script hash (including auxiliary
`generate_semantics.py` and `generate_fft_linalg.py` hashes), every vector
file's SHA-256/size, and that no vector files are missing or unlisted.
`generate_vectors.py --check` verifies reproducibility against the pinned NumPy
environment.

## Local oracle setup

```sh
cd tools/numpy_oracle
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.lock
```

The local `.venv/` is gitignored. CPython 3.12–3.15 works (tested with
3.12.15). See [`tools/numpy_oracle/README.md`](../tools/numpy_oracle/README.md)
for details.

## Running verification

### Rust workspace commands

The canonical whole-suite command is `make test` (245 tests), which runs
`cargo test --workspace --all-features --all-targets`. The root `Makefile` also
provides `make test-default`, `make check`, `make fmt`, `make fmt-check`,
`make clippy`, `make oracle` (manifest checksums), and `make bench`.

```sh
make test
make test-default
make check
make fmt-check
make clippy
make oracle
```

Equivalent direct Cargo commands:

```sh
# `default-members` includes the root facade and every library crate, so a
# bare `cargo test` (or `cargo test --all-targets`) runs all library crates.
# The std-only benchmark crate is a workspace member built separately with
# `-p numrust-bench` or `--workspace`.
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

### Oracle verifier scripts

With the local `.venv` created (from `tools/numpy_oracle/`):

```sh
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

- `verify_existing_vectors.py` parses hardcoded vectors in
  `tests/numpy_vectors.rs` and checks they reproduce exactly.
- `verify_integers_dtypes.py`, `verify_continuous.py`,
  `verify_sampling.py`, `verify_discrete.py`, and `verify_extended.py` replay
  public APIs, raw-PCG64 mirrors, cache/state checks, no-draw/zero-size stream
  checks, structural invariants, and exact error contracts for their suites.
  In `verify_extended.py`, `multivariate_normal` `svd`/`eigh` stored draws are
  checked for shape/finiteness only because LAPACK eigenvector/singular-vector
  signs/order vary across builds; current public output is compared within
  `rtol=atol=1e-10` against the local linalg mirror (which must reconstruct
  the covariance), while Cholesky stored values are checked at the same
  tolerance and all stream/state checks remain exact.
- `verify_bitgenerators.py` checks `vectors/bitgenerators.json` across all five
  generators (seeding, raw streams, state normalization/roundtrip, advance,
  cache sequences, error contracts); `verify_legacy.py` checks
  `vectors/legacy.json` for legacy `RandomState` (constructor states/errors,
  method sections, cache toggling, state snapshots, `LEGACY.md` sync).
- `verify_promotion.py` checks `vectors/promotion.json` (exhaustive
  `result_type` pairs/triples, NEP 50 weak-scalar/arithmetic
  results/warnings/errors, scalar constructor contracts, `min_scalar_type`, all
  `can_cast` modes, all `astype` conversions/warnings, `iinfo`/`finfo` hex
  bounds, `PROMOTION.md` sync); `verify_array_semantics.py` checks
  `vectors/array_semantics.json` (broadcast shapes, ufunc replay, indexing and
  assignment/view mutation, reductions, sorting/unique/concat-stack,
  `ARRAY_SEMANTICS.md` sync).
- `verify_math_functions.py` checks `vectors/math_functions.json` (schema,
  metadata, availability probes, `np.euler_gamma`, special-input tables, exact
  replay of all 4,863 cases with IEEE bit equality/output dtype/divmod pairs/
  warnings, `MATH_FUNCTIONS.md` sync).
- `verify_fft.py` checks `vectors/fft.json` (schema/coverage, exact input
  roundtrips, bit-exact replay of all 514 transform/frequency cases through
  `np.fft`, exact error contracts, `FFT.md` sync); `verify_linalg.py` checks
  `vectors/linalg.json` (schema/coverage, exact input roundtrips, unique
  outputs within stored tolerances, invariant checks on stored and replayed
  decompositions, spectral values, exact error contracts, `LINALG.md` sync).

## Test layout

Rust tests use the normal Rust test harness; test vectors are checked in under
`tools/numpy_oracle/vectors/`.

- **Workspace root `tests/`:**
  - `numpy_vectors.rs` — core hardcoded and vector-driven random checks.
  - `generator_bitgenerators.rs`, `generator_integers.rs`,
    `generator_continuous.rs`, `generator_sampling.rs`,
    `generator_discrete.rs`, `generator_extended.rs`,
    `legacy_randomstate.rs` — per-surface generator/legacy suites
    (`generator_extended.rs` covers extended univariate and multivariate draws).
  - `support/` — shared vector parsers for bit generators, continuous, discrete,
    extended, and legacy vectors.
  - Facade smoke tests: `array_facade.rs`, `ufunc_facade.rs`, `math_facade.rs`.
- **`crates/numrust-core/tests/`:** `bounds_and_types.rs`,
  `oracle_promotion.rs`, `oracle_casting.rs`, `oracle_scalars.rs`.
- **`crates/numrust-array/tests/`:** `shape_view.rs`,
  `oracle_array_semantics.rs`, `alloc_array.rs`.
- **`crates/numrust-ufunc/tests/`:** `oracle_array_semantics.rs`,
  `extra_behavior.rs`.
- **`crates/numrust-math/tests/`:** `oracle_math_functions.rs` (all 4,863
  cases), `edge_behavior.rs`.
- **`crates/numrust-fft/tests/`:** `fft_oracle.rs` (all 514
  transform/frequency cases, exact shifts/frequencies, 40 error contracts),
  `extra.rs` (alloc helpers, f32/Complex64 roundtrips, edge behavior).
- **`crates/numrust-linalg/tests/`:** `oracle_linalg.rs` (all 568 cases, 41
  error contracts, exact integer paths, tolerance-checked unique outputs,
  algebraic invariants for QR/SVD/eig/eigh), `edge_cases.rs`.

## Accuracy and tolerance summary

| Area | Policy |
|---|---|
| Random streams/state, integers, sampling, `bytes`, multinomial | Exact bit-for-bit |
| Random continuous/discrete/libm branches | Same-platform exact; FMA/ULP caveats documented; stream state exact |
| Legacy `normal`/`standard_normal`/`gamma` | Documented **18 ULP** tolerance vs macOS arm64 NumPy libm reference; integer/state streams exact |
| Extended univariate + `dirichlet` | **`1e-12` relative** tolerance (zeros exact); stream state exact |
| `multivariate_normal` `cholesky` | Bit-exact on 59 of 60 checked values; `1e-12` relative on the last; stream/state exact |
| `multivariate_normal` `eigh`/`svd` | Covariance reconstruction + canonical-vector agreement where LAPACK signs match; deterministic Jacobi factorizer |
| Dtypes/promotion/casting | Exact for pairs/triples/weak scalars/cast modes/bounds; 145 float/complex→int conversions use documented saturating contract; warning-set differences only on 4 unsigned-target pairs |
| Array semantics | Exact values/dtypes/shapes/errors on pinned vectors; float reductions/sort tie ordering carry cross-platform caveats |
| Math | Exact 0 ULP for IEEE/selection/rounding/`sqrt`/`copysign`; ≤1 ULP for `deg2rad`/`rad2deg`; ≤4 ULP for transcendentals/modular; exact special-value contracts; NaN payload/sign not modeled |
| FFT | `f64`/`Complex128` `rtol = atol = 1e-12` vs pocketfft; shifts and frequencies exact; f32/Complex64 tested separately |
| Linalg | Unique outputs f64 `rtol = atol = 1e-12`, f32 `rtol = 1e-5`/`atol = 1e-6`, ill-conditioned `rtol = 1e-6`/`atol = 1e-8`; integer matrix ops exact; decompositions verified by invariants |

## Benchmarks

A local benchmark suite comparing Python NumPy 2.5.5 with Rust `numrust`
(release build) lives in `benchmarks/` (`numpy_bench.py`, `compare.py`,
`README.md`) and `crates/numrust-bench/` (an unpublished dev-tool binary using
only `std`). Reproduction instructions and methodology caveats are in
[`benchmarks/README.md`](../benchmarks/README.md); the checked-in local report
and interpretation are in [`docs/benchmarks.md`](benchmarks.md).

Benchmarks are **not run in CI** because timing is noisy across shared
runners; the checked-in numbers are a machine-specific snapshot.

## CI and workspace files

`.github/workflows/ci.yml` has two jobs:

1. **Test, lint, and build contracts** (Ubuntu, stable Rust + rustfmt/clippy +
   `wasm32-unknown-unknown`/`thumbv7em-none-eabi`):
   - `cargo fmt --all --check`.
   - Clippy with `-D warnings` for default features, `alloc`, and
     `--all-features`.
   - Tests: `cargo test --workspace --all-targets` (default features),
     `--features alloc`, `--all-features`, and `cargo test --all-targets` via
     `default-members` (root facade plus every library crate; the benchmark
     binary is covered by the `--workspace` runs).
   - Feature checks with `--no-default-features`: no features, `random`, `core`,
     `array`, `ufunc`, `math`, `fft`, `linalg`, `fft,linalg`, `array,alloc`,
     and `core,array,ufunc` (the last is CI-only beyond the local list above).
   - Target checks on `wasm32-unknown-unknown` and `thumbv7em-none-eabi`:
     default features, no default features, and `--no-default-features` with
     `random`, `core`, `math`, `fft`, `linalg`, and `fft,linalg`.
   - `forbid(unsafe_code)` audit across every `src`/`crates` `lib.rs`.
   - Default-feature dependency audit via `cargo tree -p numrust --edges normal`
     asserting only workspace crates.
   - `python3 tools/numpy_oracle/check_manifest.py` (stdlib-only manifest check).
2. **NumPy oracle consistency** (macOS 15 arm64, Python 3.12, pinned
   NumPy 2.5.5). The oracle job runs on an Apple Silicon runner to match the
   canonical macOS arm64 reference platform for FMA/libm-sensitive values
   (e.g. `uniform_float64/large_span_seed0_size1`); Linux x86_64 libm/FMA
   differences would otherwise cause ~1 ULP mismatches against the checked-in
   vectors. The Rust test job remains on Ubuntu and separately covers Linux,
   `wasm32-unknown-unknown`, and `thumbv7em-none-eabi`. Job steps:
   - `generate_vectors.py --check` plus every verifier script:
     `verify_existing_vectors.py`, `verify_integers_dtypes.py`,
     `verify_continuous.py`, `verify_sampling.py`, `verify_discrete.py`,
     `verify_extended.py`, `verify_bitgenerators.py`, `verify_legacy.py`,
     `verify_promotion.py`, `verify_array_semantics.py`,
     `verify_math_functions.py`, `verify_fft.py`, `verify_linalg.py`.

Repository support files:

- **`Cargo.lock`** is committed for reproducible workspace builds.
- **`Dockerfile`** provides a reproducible `python:3.12-slim-bookworm` Debian
  environment with the stable Rust toolchain (rustfmt/clippy plus wasm32 and
  thumb targets) and pinned Python/NumPy oracle requirements; it runs
  `cargo test --workspace --all-features --all-targets`.
- **`Makefile`** provides the canonical `make test` target plus `test-default`,
  `check`, `fmt`, `fmt-check`, `clippy`, `oracle`, and `bench` shortcuts.
- **`config/default.toml`** holds informational default run/verification
  settings (canonical test command `cargo test --workspace --all-features
  --all-targets`, equivalent `make test`, workspace/all-targets/all-features
  flags, formatting and clippy commands). It is a convenience descriptor for
  scorecards and tooling, not a file loaded or required by the `numrust` crate.
- **`tools/numpy_oracle/.venv/`** is local-only and gitignored.
- **`tools/numpy_oracle/check_manifest.py`** needs only the Python standard
  library.
