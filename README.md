# numrust

GitHub: <https://github.com/jpeckenpaugh/ldlt-numrust> · crates.io: [`numrust`](https://crates.io/crates/numrust) · [Releases](https://github.com/jpeckenpaugh/ldlt-numrust/releases)

A `no_std`, zero-dependency, `unsafe`-free Rust port of core NumPy functionality,
verified against pinned NumPy 2.5.5 oracle vectors. It covers NumPy's
`SeedSequence`, built-in bit generators (`PCG64`, `PCG64DXSM`, `MT19937`,
`Philox`, `SFC64`), `Generator` distributions (integers, continuous, sampling,
discrete, extended univariate, multivariate), legacy `RandomState`, core
dtype/NEP 50 promotion semantics, `no_std` arrays/views/ufuncs/reductions/sorting,
deterministic pure-Rust elementary math functions, caller-buffer FFT operations,
and caller-buffer linear algebra.

## Quick start

```toml
[dependencies]
numrust = "0.2"
```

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

The facade enables `random`, `core`, `array`, and `ufunc` by default. Enable
`math`, `fft`, and `linalg` for the optional numeric crates, and `alloc` for
dynamic-dimensional `ArrayD`.

## Packages and features

| Package | Role | Default features |
|---|---|---|
| [`numrust`](https://docs.rs/numrust) (root) | Facade re-exporting all default surfaces; named modules for `math`, `fft`, `linalg` | `random`, `core`, `array`, `ufunc` |
| [`numrust-random`](https://docs.rs/numrust-random) | `SeedSequence`, 5 bit generators, `Generator`, `RandomState`, random errors | — |
| [`numrust-core`](https://docs.rs/numrust-core) | 14 dtypes, bounds, NEP 50 promotion, casting, scalars | — |
| [`numrust-array`](https://docs.rs/numrust-array) | `Shape`, `Strides`, views, basic indexing, broadcasting, reshape, transpose, assignment | — (`alloc` for `ArrayD`) |
| [`numrust-ufunc`](https://docs.rs/numrust-ufunc) | Arithmetic/comparison/logical ufuncs, reductions, sort/argsort/unique, concat/stack | — |
| [`numrust-math`](https://docs.rs/numrust-math) | 31 unary + 14 binary pure-Rust f64/f32 elementary functions | — |
| [`numrust-fft`](https://docs.rs/numrust-fft) | Caller-buffer FFT and frequency helpers | — (`alloc` for `*_vec`) |
| [`numrust-linalg`](https://docs.rs/numrust-linalg) | Caller-buffer linear algebra and decompositions | — |

| Facade feature | Enables | Notes |
|---|---|---|
| `random` | `numrust-random` | Default |
| `core` | `numrust-core` | Default; re-exported at root |
| `array` | `numrust-array`, `core` | Default; re-exported at root |
| `ufunc` | `numrust-ufunc`, `array`, `core` | Default; re-exported at root |
| `math` | `numrust-math` | Opt-in; exported as `numrust::math`; `numrust-math` `std`/`platform-libm` are no-ops |
| `fft` | `numrust-fft`, `core`, `math` | Opt-in; exported as `numrust::fft` |
| `linalg` | `numrust-linalg`, `core`, `math` | Opt-in; exported as `numrust::linalg` |
| `alloc` | `numrust-array?/alloc` | Enables `ArrayD`; `numrust-fft` has a separate `alloc` feature for `*_vec` helpers |

All crates are `#![no_std]`, `#![forbid(unsafe_code)]`, and have no external
dependencies. `numrust-fft` and `numrust-linalg` also depend on workspace
`numrust-core` and `numrust-math`.

## Compatibility at a glance

| Tier | Area | Status |
|---|---|---|
| 1 | Random: `SeedSequence`, bit generators, `Generator`, legacy `RandomState` | Complete; bit-exact streams on the canonical oracle, with documented ULP/tolerance points |
| 2 | Dtype/promotion/casting, arrays/views/indexing, ufuncs/reductions/sorting | Complete with documented deferrals (fancy/boolean indexing, sort tie parity, pairwise summation) |
| 3 | Elementary math, FFT, linear algebra | Complete with documented ULP/tolerance policies and LAPACK sign/order flexibility |
| 4 | Object/string/datetime dtypes, `.npy` I/O, printing, masked arrays, OS entropy, Python interop | Out of scope |

No OS entropy source: `no_std` callers supply all seed material. State is
plain-data accessible; pickling-style serialization is out of scope. See
[Compatibility](docs/compatibility.md) for the full matrix and deviations.

## Documentation

- [Overview](docs/overview.md) — motivation, design principles, what the project covers
- [Architecture](docs/architecture.md) — crate map, feature graph, stream/state design, buffers, errors
- [Compatibility](docs/compatibility.md) — full v6 matrix, NumPy 2.5.5 comparison, API mapping, deviations
- [Random subsystem](docs/random.md) — seeding, bit generators, `Generator`, distributions, legacy `RandomState`
- [Arrays, dtypes, and ufuncs](docs/arrays.md) — core dtypes, NEP 50, views/indexing, ufuncs, sorting
- [Math, FFT, and linear algebra](docs/math-fft-linalg.md) — numerical APIs, algorithms, tolerances, limits
- [Testing and verification](docs/testing.md) — oracle tooling, vector suites, test layout, CI, local setup
- [Benchmarks](docs/benchmarks.md) — local NumPy 2.5.5 vs Rust benchmark methodology, environment, and results
- [Attribution](docs/attribution.md) — upstream references, licenses, independent-implementation notes

Tooling details live in [`tools/numpy_oracle/README.md`](tools/numpy_oracle/README.md).

## Verification

The canonical whole-suite command is `make test` (245 tests):

```sh
make test
make check
make clippy
make oracle
```

It runs `cargo test --workspace --all-features --all-targets`. Equivalent
direct commands include:

```sh
cargo test --all-targets
cargo test --workspace --all-features --all-targets
cargo check --workspace --all-targets --all-features
cargo clippy --workspace --all-targets --all-features -- -D warnings
python3 tools/numpy_oracle/check_manifest.py
```

CI runs Rust tests/lints/feature-target checks on Ubuntu (including
`wasm32-unknown-unknown` and `thumbv7em-none-eabi`). The NumPy oracle job runs
on macOS arm64 (`macos-15`) to match the canonical FMA/libm reference platform
used to generate the checked-in vectors. The complete command list,
feature/target matrices, oracle verifier scripts, CI jobs, and local
oracle-venv setup are in [Testing](docs/testing.md).

## License and attribution

Licensed under the MIT License. Algorithms, constants, and semantics reference
NumPy 2.5.5 (and pocketfft/LAPACK conventions); the Rust implementations are
independent. See [Attribution](docs/attribution.md) for upstream sources,
licenses, and notices.
