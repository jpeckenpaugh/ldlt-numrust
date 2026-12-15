# Random subsystem (`numrust-random`)

`numrust-random` is a `no_std`, allocation-free, `unsafe`-free port of NumPy
2.5.5 random number generation: `SeedSequence`, five built-in bit generators,
`Generator` distributions, and the legacy MT19937-based `RandomState`. It is
enabled by the facade's default `random` feature and re-exported at the
`numrust` root.

## Quick example

```rust
use numrust::{Generator, PCG64, SeedSequence};

// np.random.default_rng(0).integers(1, 2**31 - 1, size=2, dtype=np.uint64)
let mut rng = PCG64::new(0);
let mut out = [0u64; 2];
rng.integers_u64(1, 2_147_483_647, &mut out, false).unwrap();
assert_eq!(out, [1826701614, 1367864807]);

// np.random.default_rng(42)
let mut gen = Generator::from_seed_u64(42);
let mut ints = [0i32; 2];
gen.integers(-5, Some(5), &mut ints, false, false).unwrap();
let normal = gen.standard_normal_one();

// Raw state/stream
let ss = SeedSequence::<4>::from_u64(0).unwrap();
let mut raw = PCG64::from_seed_sequence(&ss);
assert_eq!(raw.next_u64(), 0xa30febcfd9c2825f);
let _ = normal;
```

## `SeedSequence`

Reference: NumPy 2.5.5 `numpy/random/bit_generator.pyx` (O'Neill's `seed_seq`
alternative, with NumPy's constants and mixing order).

`SeedSequence<const POOL_SIZE: usize = 4, const ENTROPY_CAP: usize = 32,
const SPAWN_KEY_CAP: usize = 8>` holds the fixed-size mixing pool and inline
storage for entropy, spawn key, and child count. Entropy is supplied as `u32`
words (little-endian base-2^32 digits). Construction and state generation read
entropy word-by-word and allocate nothing.

- **Constructors:** `from_words(&[u32], &[u32])`,
  `from_words_with_children(entropy, spawn_key, n_children_spawned)`,
  `from_entropy_values(&[u32])`, `from_u64(u64)`, `from_u128(u128)`,
  `from_u128_with_spawn(u128, &[u32])`.
- **State generation:** `generate_state_u32(&mut [u32])`,
  `generate_state_u64(&mut [u64])`.
- **Inspection:** `pool()`, `pool_size()`, `entropy_words()`,
  `entropy_complete()`, `spawn_key()`, `n_children_spawned()`,
  `set_n_children_spawned(n)`.
- **Spawning:** `spawn_one()`, `spawn::<N>()`, `spawn_into(&mut [Self])`.
  Spawning increments `n_children_spawned` and appends the child index to the
  spawn key, matching NumPy. Because storage is inline, entropy longer than
  `ENTROPY_CAP` or a spawn key longer than `SPAWN_KEY_CAP` returns
  `SpawnError::EntropyTooLong` / `SpawnError::SpawnKeyTooLong`; overflow of
  `n_children_spawned` returns `SpawnError::TooManyChildren`.
- **Errors:** `SeedError::{PoolTooSmall, PoolTooLarge}`,
  `SpawnError::{EntropyTooLong, SpawnKeyTooLong, TooManyChildren}`. NumPy
  requires `POOL_SIZE >= 4`.

```rust
use numrust::{PCG64, SeedSequence};

let mut parent = SeedSequence::<4>::from_u64(42).unwrap();
let children = parent.spawn::<2>().unwrap();
let mut rngs = [
    PCG64::from_seed_sequence(&children[0]),
    PCG64::from_seed_sequence(&children[1]),
];
let _ = rngs[0].next_u64();
let _ = rngs[1].next_u64();
```

## Bit generators

The `BitGenerator` trait mirrors NumPy's `bitgen_t` function table:
`next_u64`, `next_u32`, `has_uint32`, `uinteger`, `next_double` (default
`((next_u64 >> 11) * 2^-53)`, overridden by `MT19937` with the legacy split
53-bit formula), `supports_advance`, and `advance(delta)` (default panics for
generators where NumPy 2.5.5 has no `advance`). `advance` is available as an
inherent method on `PCG64`, `PCG64DXSM`, and `Philox` and via the trait; check
`supports_advance` before calling generically.

All five generators expose seeding from `u64`/`u128`/`SeedSequence` and raw
state constructors/accessors with NumPy's state layouts:

| Generator | Seeding / state | Raw width | 32-bit cache | `advance` (NumPy 2.5.5) | State layout |
|---|---|---|---|---|---|
| `PCG64` | `new`, `new_u128`, `from_seed_sequence`, `from_initstate_initseq`, `from_state`, `state()`, `inc()`, `has_uint32()`, `uinteger()` | 64-bit | Yes | **Yes** (binary exponentiation) | 128-bit `state`, 128-bit `inc`, cache |
| `PCG64DXSM` | Same constructor/accessor family | 64-bit | Yes | **Yes** | 128-bit `state`, 128-bit `inc`, cache |
| `MT19937` | `new`, `new_u128`, `from_seed_sequence`, `from_state` (`key[624]`, `pos`), `state()`/`from_state`; `SeedSequence` seeding forces `key[0] = 0x80000000`, `pos = 623` | 32-bit | No | **No** (`supports_advance() == false`) | `key[624]`, `pos` |
| `Philox` | `new`, `new_u128`, `from_seed_sequence`, `from_state`; counter-based | 64-bit | Yes | **Yes** (advance clears its 4×32 buffer) | `counter[4]`, `key[2]`, `buffer[4]`, `buffer_pos`, cache |
| `SFC64` | `new`, `new_u128`, `from_seed_sequence`, `from_state` | 64-bit | Yes | **No** (`supports_advance() == false`) | `state[4]`, cache |

State restoration validates positions with `StateError`:
`Mt19937PositionOutOfRange` (`pos` must be 0..=624, i.e. between 0 and 624
inclusive) and `PhiloxBufferPositionOutOfRange` (`buffer_pos` must be 1..=4).

`PCG64` is PCG XSL RR 128/64: `state <- state * MULT + inc (mod 2^128)`,
`output = rotr64(high ^ low, high >> 58)`, with NumPy's default 128-bit
multiplier and two-step seeding from four 64-bit `SeedSequence` words. Wrapping
`u128` arithmetic maps directly to NumPy's `pcg128_t` operations.

`PCG64` also exposes low-level bounded helpers matching NumPy's C helpers:
`next_bounded_u64(off, rng, use_masked)`,
`fill_bounded_u64(off, rng, out, use_masked)`, and convenience
`integers_u64(low, high_exclusive, out, use_masked)` /
`integer_u64(low, high_exclusive, use_masked)` returning `BoundedError`.

### 32-bit cache semantics

`next_u32` splits one 64-bit draw into low then high halves, reflected by
`has_uint32`/`uinteger`. This cache is part of the stream for float32 draws,
`bytes`, narrow integer fills, `random_interval`, and mixed sequential calls.
The pinned oracle records cache state after every case.

## `Generator<B>`

`Generator<B>` owns any `BitGenerator` and mirrors NumPy's `Generator`:

- `Generator::new(bitgen)`, `bit_generator()`, `bit_generator_mut()`,
  `into_bit_generator()`.
- `Generator::<PCG64>::from_seed_u64(seed)` /
  `from_seed_u128(seed)` match `np.random.default_rng(seed)`.

### Integers

`Generator::integers<T: Integer>(low, high: Option<i128>, out, endpoint,
use_masked) -> Result<(), IntegerError>` and scalar
`Generator::integer<T>(...)` cover all eight dtypes: `u8`, `u16`, `u32`, `u64`,
`i8`, `i16`, `i32`, `i64` (`uint8`–`uint64`, `int8`–`int64`).

- `high = Some(h)` is `[low, h)` or `[low, h]` with `endpoint = true`;
  `high = None` makes the range `[0, low)` / `[0, low]` (with `endpoint`
  still applied, matching NumPy).
- Bounds use `i128`, representing every endpoint including `2^64` as an
  exclusive upper bound for `u64` and `-2^63`/`2^63` for `i64`.
- **Sampling width follows the dtype:** 8/16-bit dtypes use NumPy's buffered
  draws (four bytes / two half-words per `next_u32`, with local buffers per
  fill call); 32-bit dtypes use `next_u32` (with direct draw when
  `rng == u32::MAX`); 64-bit dtypes use the `uint64` path including its 32-bit
  branch for `rng <= u32::MAX`. Signed dtypes reinterpret the same-width
  unsigned bits as two's complement.
- `use_masked = false` selects Lemire multiplication/rejection; `true` selects
  masked rejection. NumPy's public `Generator.integers` uses Lemire
  (`use_masked=false`); both paths are ported and oracle-checked bit-for-bit.
- `rng == 0` (a single-value interval) consumes no random bits.
- Errors: `IntegerError::{LowOutOfBounds, HighOutOfBounds, EmptyRange}`
  matching NumPy's `ValueError` conditions; `BoundedError::{EmptyRange,
  HighTooLarge}` for the low-level `u64` helpers.

### Continuous

All methods fill caller-provided slices; scalar `_one` variants exist:

| Method family | f64 | f32 | Scalar variants | Validation |
|---|---|---|---|---|
| Uniform `[0, 1)` | `random` | `random_f32` | `random_one`, `random_f32_one` | — |
| Uniform `[low, high)` | `uniform` | `uniform_f32` | `uniform_one`, `uniform_f32_one` | `UniformError` |
| Standard normal | `standard_normal` | `standard_normal_f32` | `standard_normal_one`, `standard_normal_f32_one` | — |
| Normal | `normal` | `normal_f32` | `normal_one`, `normal_f32_one` | `ScaleError` |
| Standard exponential | `standard_exponential` | `standard_exponential_f32` | `standard_exponential_one`, `standard_exponential_f32_one` | — |
| Exponential | `exponential` | `exponential_f32` | `exponential_one`, `exponential_f32_one` | `ScaleError` |
| Bytes | `bytes(&mut [u8])` | — | — | — |

`standard_normal`/`standard_exponential` use NumPy 2.5.5's stateless Ziggurat
(no cached Gaussian in 2.5.5). `bytes(0)` consumes one `next_u32` before
returning (matching NumPy's C-truncating length calculation). The oracle
covers `uniform`/`normal`/`exponential` f64 public API and derived float32
reference variants (NumPy 2.5.5's `uniform`, `normal`, and `exponential` accept
no `dtype` keyword; `random`, `standard_normal`, and `standard_exponential`
accept `dtype=float64|float32`).

Exactness caveats: NumPy 2.5.5 on arm64 contracts `uniform`'s
`low + (high-low)*u` and `normal`'s `loc + scale*x` into FMA (single rounding).
The crate uses `fma_f64` internally for those formulas; rare Ziggurat fallback
branches call deterministic pure-Rust math (`log1p`/`exp`/`log1pf`/`expf`).
Same-platform vectors are exact; use FMA or a documented ~1 ULP tolerance for
those formulas and a small ULP tolerance where transcendentals contribute on
other platforms.

### Sampling

`SamplingError` covers NumPy error messages and Rust buffer contracts. All
operations work on caller-provided slices without allocating:

- `random_interval(maximum) -> usize` — NumPy's masked rejection interval draw.
- `shuffle(values)`, `shuffle_axis(values, shape, axis)` — in-place
  Fisher–Yates; 2-D+ shuffles swap whole slices along `axis`.
- `permutation_range(n, out)`, `permutation(values, out)`,
  `permutation_axis(values, shape, axis, out)`, `permuted(values, shape, axis,
  out)` — copy into caller output; `permuted(axis=...)` independently shuffles
  each slice in C iteration order. `permutation`/`shuffle` use
  `random_interval` (masked 32/64-bit rejection).
- `choice_range(pop_size, size_dims, out, options, scratch)` — uniform scalar
  population. With replacement uses the Lemire `integers` path; without
  replacement uses Floyd's hash-set algorithm with `random_bounded_uint64` and
  an optional `_shuffle_int` (Lemire) when `shuffle=True`; full-size
  `shuffle=False` returns identity after consuming draws; `pop_size > 10000`
  exercises NumPy's tail-shuffle heuristic (`ChoiceScratch::tail`).
- `choice_array_1d(values, size_dims, axis/options...)` and
  `choice_array_2d(...)` — 1-D/2-D populations along an axis, uniform or
  weighted, with/without replacement, plus `ChoiceOptions`,
  `ChoiceScratch { indices, cdf, tail }`, and `Choice2dGeometry`.
- Weighted choice casts probabilities to f64, validates with Kahan sum
  `abs(kahan_sum(p) - 1) <= atol` where `atol = sqrt(f64::EPSILON)` (~1.49e-8)
  or `max(..., sqrt(p.dtype eps))` (~3.45e-4 for float32, selected via
  `ProbabilityPrecision::Float32`), and samples using `cumsum` /
  `searchsorted(side='right')` with rejection/dedup resampling when
  `replace=False`.
- `validate_probabilities`, `validate_probabilities_with_ndim`,
  `sample_count_from_dims` are exported for callers carrying shape metadata.

### Discrete distributions

All produce `i64` outputs into slices with scalar `_one` variants and return
`DiscreteError` with NumPy's validation messages:

- `binomial(n: i64, p)` — inversion for `n*p <= 30` / BTPE otherwise, with
  complement handling for `p > 0.5`; `p=0`/`n=0` consume no draws, `p=1`
  consumes one `next_double` per sample and returns `n`.
- `poisson(lam)` — Knuth multiplication for `lam < 10` and Hoermann PTRS for
  `lam >= 10`; rejects negative/NaN/too-large `lam`.
- `geometric(p)` — arithmetic search for `p >= 1/3`, inversion via
  `standard_exponential`/`log1p` below; `p=1` valid, `p=0`/`p>1`/NaN errors.
- `negative_binomial(n, p)` — gamma–Poisson wiring with `n` as a float shape
  (`<1`, `==1`, `>1` branches); `p=1` returns zeros while consuming gamma
  draws; too-large-lam contract included.
- `hypergeometric(ngood, nbad, nsample)` — direct `random_interval` path and
  HRUA ratio-of-uniforms, complement handling for `sample > total/2`, and
  degenerate no-draw cases.
- `logseries(p)` — early-1/return-2/log branch structure; `p=0` consumes one
  draw per sample returning 1.

### Extended univariate distributions

`standard_gamma`, `gamma`, `beta`, `chisquare`, `f`, `standard_t`, `lognormal`,
`logistic`, `weibull`, `pareto`, `rayleigh`, `laplace`, `triangular` — each
with slice and `_one` variants and `ExtendedError` contracts:

- Parameter validation mirrors NumPy scalar checks, including sign-bit
  rejection of `-0.0` where NumPy rejects it and NaN acceptance where NumPy's
  scalar checks accept it; `triangular` validates `left > mode`, `mode > right`,
  then `left == right`.
- Gamma shape `<1`/`==1`/`>1` branches; beta Johnk and gamma paths with the
  tiny-alpha threshold; no-draw paths (`standard_gamma(0)`, `gamma(shape=0)`,
  `weibull(a=0)`, empty output) preserve stream state exactly.
- Affine expressions (`loc + scale*x`, `mean + sigma*x`) use FMA matching the
  arm64 oracle; transcendentals use `numrust-random`'s deterministic pure-Rust
  math helpers.
- Outputs are verified within a documented `1e-12` relative tolerance (zeros
  exact) while generator state/stream consumption stays exact. Rejection
  decisions near thresholds are same-platform exact rather than cross-platform
  bit-exact.

### Multivariate distributions

- `multinomial(n, pvals, out)` — exact integer draws. Treats `out` as rows of
  length `pvals.len()`; sequential `random_binomial` splitting with the last
  category receiving the remainder; validates `n >= 0`, `pvals` range/NaN,
  `sum(pvals[:-1]) <= 1 + 1e-12`, and non-empty last dimension.
- `dirichlet(alpha, out)` — rows of length `alpha.len()`. Standard
  gamma-normalization path; `alpha.max() < 0.1` stick-breaking beta path; mixed
  zero/positive alpha; all-zero alpha consumes no draws and returns zeros.
- `multivariate_normal(mean, cov, opts, out, scratch)` — `opts: MvnOptions`
  with `method: MvnMethod` (`Svd` default, `Eigh`, `Cholesky`), `check_valid:
  CheckValid` (`Warn` default, `Raise`, `Ignore`), and `tol` (default `1e-8`).
  `MultivariateNormalScratch::new(factor, work, row)` requires `factor >=
  N*N`, `work >= N*N` for eigh/svd (may be empty for cholesky), and `row >= N`.
  Output rows are `size + (N,)` flattened (mean along the last axis).
  - `Cholesky`: lower factor `L L^T = cov`; errors with `Matrix is not
    positive definite` on non-positive pivots.
  - `Eigh`/`Svd`: pure-Rust cyclic Jacobi symmetric eigendecomposition
    (`UPLO='L'`, ascending eigenvalues for eigh; descending singular values for
    symmetric svd), factor `u * sqrt(abs(s))`; general non-symmetric SVD parity
    with LAPACK is out of scope (symmetric PSD covariance subset is covered).
  - Random draws and final generator state are exact for every method because
    factorization never consumes random bits. `Cholesky` outputs are bit-exact
    on 59 of 60 checked values (`1e-12` relative on the remaining one);
    `eigh`/`svd` signs/order are deterministic Jacobi choices that can differ
    from LAPACK's build-dependent signs while remaining valid covariance
    factors. Validation helpers: `validate_multinomial_ndim`,
    `validate_multinomial_pvals`, `validate_dirichlet_ndim`,
    `validate_multivariate_normal_shapes`, `validate_size_dims`.

## Legacy `RandomState`

`RandomState` (alias `LegacyRandomState`) is NumPy 2.5.5's frozen legacy API,
distinct from `Generator`. It owns an `MT19937` with legacy direct seeding
(`init_genrand` for scalar seeds, `init_by_array` for sequences) and a single
cached Marsaglia-polar Gaussian (`has_gauss`/`cached_gaussian`).

- **Constructors/reseeding:** `new(seed: u64)`, `new_u128`, `from_seed_u32`,
  `from_seed_u64`, `from_seed_u128`, `from_seed_i64`, `from_seed_words(&[u32])`,
  `from_seed_array`, `from_seed_i64_words`, `from_seed_u64_words`, `seed*`
  methods, `from_state`/`from_legacy_state`, `state`/`set_state`, and direct
  accessors (`key`, `key_u32`, `pos`, `has_gauss`, `cached_gaussian`,
  `set_key`, `set_pos`, `set_gauss_cache`, `bit_generator`/
  `bit_generator_mut`).
- **Seeding scope:** integer seeds `0..=2^32-1`; invalid/empty seeds return
  `LegacySeedError::{SeedOutOfRange, EmptySeed}`. NumPy's unsupported seed
  types (`float`, `str`, `uint64` ndarrays, `SeedSequence` objects) are
  compile-time type errors in Rust because constructors only accept integer
  and `u32`/`i64`/`u64` slice seeds. There is no implicit OS-entropy seed.
- **Methods:** `randint` (all 8 dtypes, masked legacy rejection, buffered
  draws) and `randint_endpoint`/`randint_one`; `random`/`random_sample`/`rand`
  (+ `_one`); `random_integers` (inclusive high, matching the deprecated
  NumPy method); `choice` with `LegacyChoiceOptions { replace,
  probabilities }` and `ChoiceScratch`; `permutation`; `shuffle`; `bytes`;
  `normal`/`standard_normal`; `gamma`; `poisson`.
- **State:** `LegacyState` snapshots `key[624]`, `pos`, `has_gauss`, and
  `cached_gaussian`; state roundtrips and full-key snapshots are checked,
  including MT19937's key twist after `random(1000)`.
- **Tolerance:** integer draws, `randint`, permutations, `shuffle`, `bytes`,
  MT19937 state transitions, exact IEEE uniforms, and Gaussian cache state
  transitions are exact. `normal`/`standard_normal` and `gamma` call
  pure-Rust `log`/`sqrt`/`pow` and differ by up to a documented **18 ULP**
  against the macOS arm64 NumPy libm reference. Legacy `poisson` uses the same
  Knuth/PTRS algorithms; libm drift near a rejection threshold could change
  retry counts across platforms.

## Error types summary

| Error | Produced by | Notes |
|---|---|---|
| `SeedError` | `SeedSequence` constructors | `PoolTooSmall`, `PoolTooLarge` |
| `SpawnError` | `spawn*` | Inline capacity/child-count limits |
| `StateError` | state restore | MT19937 `pos`, Philox `buffer_pos` checks |
| `BoundedError` | `PCG64::integers_u64` et al. | `EmptyRange`, `HighTooLarge` |
| `IntegerError` | `Generator::integers` | Low/high dtype bounds, empty range |
| `UniformError` | `uniform` | `low >= high`/invalid bounds |
| `ScaleError` | `normal`, `exponential` | Negative/`-0.0`/`-inf` scale |
| `SamplingError` | `choice_*`, `shuffle*`, `permut*` | Population/size/probability/axis/shape/scratch contracts |
| `DiscreteError` | discrete methods | Parameter validation matching NumPy messages |
| `ExtendedError` | extended + multivariate methods | Parameter/shape/PSD/factorization contracts |
| `LegacySeedError` | legacy constructors/seeding | Seed range/empty sequence |
| `LegacyError` | legacy methods | Includes Poisson lam-too-large, negative shape/scale, sampling/probability errors |

All error `Display` implementations reproduce pinned NumPy 2.5.5 exception
messages where a direct Rust analogue exists; buffer/length/shape mismatches
are Rust-specific contracts.

## NumPy comparison and caveats

- **Stream-exactness:** seeding, bit generator states, raw words, integer
  draws, sampling, bytes, multivariate streams, and legacy state transitions are
  exact on the canonical oracle platform. Float values dependent on libm/FMA
  carry the tolerances above.
- **No OS entropy:** NumPy constructors with `seed=None` pull OS entropy;
  numrust requires caller-supplied entropy for deterministic `no_std` use.
- **No pickling:** plain-data state access/restore exists, but Python pickle
  compatibility is out of scope.
- **Error mapping:** NumPy `ValueError`/`TypeError`/`IndexError`/
  `AttributeError`/`LinAlgError` messages become typed Rust errors or
  compile-time type constraints; some error variants are additional
  Rust-specific buffer/shape contracts.
- **No RuntimeWarning:** `multivariate_normal` `check_valid='warn'` continues
  sampling (`CheckValid::Warn`) rather than warning; choose `CheckValid::Raise`
  for errors.
- **`use_masked`:** NumPy's public `Generator.integers` uses Lemire; the masked
  path is exposed to match NumPy's internal bounded-fill helpers bit-for-bit.
- **No allocations:** output slices, shape descriptors, `ChoiceScratch`, and
  `MultivariateNormalScratch` replace NumPy's implicit arrays.
