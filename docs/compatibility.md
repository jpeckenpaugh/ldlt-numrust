# Compatibility with NumPy 2.5.5

`numrust` targets NumPy 2.5.5 semantics on the canonical oracle platform
(macOS arm64). This page summarizes the v6 compatibility matrix, maps NumPy
APIs to numrust APIs, explains the exact-vs-tolerance policy per area, and
lists deviations, deferrals, and known limitations.

Scope tiers follow [`plan.md`](../plan.md); tiers 1–3 are implemented, tier 4
is a documented non-goal.

## Compatibility matrix (v6)

| Tier | Area | Status (v6) |
|---|---|---|
| 1 | Random: `SeedSequence`, bit generators, `Generator` distributions, legacy `RandomState` | **Complete:** `SeedSequence` with spawning helpers (`spawn`, `spawn_one`, `spawn_into`, `spawn_key`, `entropy_words`, `pool_size`, `n_children_spawned`, `set_n_children_spawned`, `from_words_with_children`, `entropy_complete`); all five built-in bit generators (`PCG64`, `PCG64DXSM`, `MT19937`, `Philox`, `SFC64`) via the extended `BitGenerator` trait (`next_double`, `supports_advance`) and `Generator<B>`; `Generator` with PCG64 for all integer dtypes (`uint8`–`uint64`, `int8`–`int64`, Lemire and masked); continuous draws (`random`, `uniform`, `standard_normal`, `normal`, `standard_exponential`, `exponential`, f64/f32 variants, `bytes`); sampling (`choice_*`, `random_interval`, `shuffle`, `shuffle_axis`, `permutation_range`, `permutation`, `permutation_axis`, `permuted`); discrete (`binomial`, `poisson`, `geometric`, `negative_binomial`, `hypergeometric`, `logseries`, plus scalar `_one` variants); extended univariate (`standard_gamma`, `gamma`, `beta`, `chisquare`, `f`, `standard_t`, `lognormal`, `logistic`, `weibull`, `pareto`, `rayleigh`, `laplace`, `triangular`, plus `_one` variants); multivariate (`multinomial`, `dirichlet`, `multivariate_normal` with `cholesky`/`eigh`/`svd` symmetric-PSD paths); legacy `RandomState`/`LegacyRandomState` with `LegacyState`, legacy seeding/state access, and legacy methods (`randint`, `random`, `rand`, `random_integers`, `choice`, `permutation`, `shuffle`, `bytes`, `normal`, `standard_normal`, `gamma`, `poisson`); and error types (`IntegerError`, `UniformError`, `ScaleError`, `SamplingError`, `DiscreteError`, `ExtendedError`, `LegacySeedError`, `LegacyError`, `SpawnError`, `StateError`). State serialization: plain-data state access exists for generators and legacy state; pickling-style serialization is out of scope. |
| 2 | Array semantics: dtypes, casting/NEP 50 promotion, broadcasting, strides/views, indexing, ufuncs, reductions, sorting | **Complete with documented deferrals:** dtype system (`numrust-core`, 14 dtypes including `float16`/complex, bounds, NEP 50 promotion, casting, scalar conversion); `numrust-array` shapes/strides/views, slicing, basic indexing, broadcasting, reshape, transpose, and assignment, plus `alloc`-gated `ArrayD`; `numrust-ufunc` arithmetic/comparison/logical ufuncs, reductions (`sum`, `prod`, `min`, `max`, `mean`, `var`, `std`, `argmin`, `argmax`, `any`, `all`, `count_nonzero`), sort/argsort/unique, and concat/stack. **Deferred:** fancy indexing (integer-array and boolean masks); general introsort tie behavior outside pinned vectors; pairwise summation parity for large arrays; optional broader ufunc math/special coverage. |
| 3 | Numeric heavyweights: math/special functions, FFT, general linalg | **Complete with documented tolerances/deferrals:** `numrust-math` (opt-in `math`, facade `numrust::math`) provides 31 unary and 14 binary `no_std` pure-Rust f64/f32 elementary functions matching all 4,863 math-function oracle cases within the documented ULP policy (exact for `abs`/`sign`/rounding/`sqrt`/selection/`copysign`, `<= 1 ULP` for `deg2rad`/`rad2deg`, `<= 4 ULP` for transcendentals; NaN payload/sign and RuntimeWarnings not modeled). `numrust-fft` (opt-in `fft`, facade `numrust::fft`) implements `fft`/`ifft`/`rfft`/`irfft`/`fft2`/`ifft2`/`fftn`/`ifftn` plus exact `fftshift`/`ifftshift`/`fftfreq`/`rfftfreq`, passing all 514 oracle cases and 40 errors with f64 tolerance `1e-12` and documented pocketfft divergence. `numrust-linalg` (opt-in `linalg`, facade `numrust::linalg`) implements `solve`/`inv`/`det`/`slogdet`/`cholesky`/`qr`/`svd`/`eig`/`eigh`/`norm`/`matrix_power`/`matmul`/`dot`/`transpose`, passing all 568 oracle cases and 41 errors under documented tolerances and algebraic invariants for sign/order-ambiguous factorizations. Multivariate distributions (including MVN `cholesky`/`eigh`/`svd` internal linalg) are done under `random`. **Deferred:** separate special-function ufuncs (not exposed by NumPy 2.5.5; `erf`/`gamma` absent); complex linalg inputs; negative `i64` matrix powers; FFT `f32`/`Complex64` oracle vectors, Bluestein acceleration for large prime lengths. |
| 4 | Object/string/datetime dtypes, `.npy` I/O, printing/repr, masked arrays, OS entropy, Python interop | **Out of scope** — documented non-goals. |

## Supported surfaces by tier

### Tier 1 — Random

- **Seeding:** `SeedSequence<POOL_SIZE>` with `from_words`,
  `from_words_with_children`, `from_entropy_values`, `from_u64`, `from_u128`,
  `from_u128_with_spawn`, `generate_state_u32`, `generate_state_u64`, `pool`,
  and spawning/state helpers (`spawn`, `spawn_one`, `spawn_into`, `spawn_key`,
  `entropy_words`, `entropy_complete`, `pool_size`, `n_children_spawned`,
  `set_n_children_spawned`).
- **Bit generators:** `PCG64`, `PCG64DXSM`, `MT19937`, `Philox`, `SFC64` with
  seeding/state constructors and accessors, `next_u64`, `next_u32`,
  `next_double`, state/cache access, and `advance` where NumPy supports it
  (`PCG64`, `PCG64DXSM`, `Philox`; not `MT19937`/`SFC64`).
- **Wrappers:** `BitGenerator` trait (with `next_double` and
  `supports_advance`), `Generator<B>` with `from_seed_u64`,
  `from_seed_u128`, and wrapped-bit-generator accessors.
- **Generator methods:**
  - Integers: `integers`, `integer` for all 8 dtypes, Lemire and masked paths,
    `endpoint`, `high = None`, exact error contracts; low-level
    `next_bounded_u64`, `fill_bounded_u64`, `integers_u64`, `integer_u64`.
  - Continuous: `random`, `random_f32`, `uniform`, `uniform_f32`,
    `standard_normal`, `standard_normal_f32`, `normal`, `normal_f32`,
    `standard_exponential`, `standard_exponential_f32`, `exponential`,
    `exponential_f32`, `bytes`, and scalar `_one` variants, with
    `IntegerError` / `UniformError` / `ScaleError` validation.
  - Sampling: `choice_*` (range, 1-D/2-D arrays, weighted/unweighted,
    with/without replacement), `random_interval`, `shuffle`, `shuffle_axis`,
    `permutation_range`, `permutation`, `permutation_axis`, `permuted`, and
    `SamplingError` contracts.
  - Discrete: `binomial`, `poisson`, `geometric`, `negative_binomial`,
    `hypergeometric`, `logseries`, scalar `_one` variants, and
    `DiscreteError` contracts.
  - Extended univariate: `standard_gamma`, `gamma`, `beta`, `chisquare`, `f`,
    `standard_t`, `lognormal`, `logistic`, `weibull`, `pareto`, `rayleigh`,
    `laplace`, `triangular` (slice and scalar `_one` variants) with
    `ExtendedError` contracts.
  - Multivariate: `multinomial` (exact integer draws), `dirichlet`,
    `multivariate_normal` (caller scratch, `cholesky`/`eigh`/`svd`
    symmetric-PSD factorization paths, `CheckValid` modes) with documented
    tolerance/LAPACK sign-order deviations for `eigh`/`svd`.
- **Legacy:** `RandomState` (alias `LegacyRandomState`) with legacy MT19937
  seeding, `LegacyState`, `randint`, `random`/`random_sample`/`rand`,
  `random_integers`, `choice`, `permutation`, `shuffle`, `bytes`,
  `normal`/`standard_normal`, `gamma`, and `poisson`.

See [Random subsystem](random.md) for full details, examples, and caveats.

### Tier 2 — Dtypes, arrays, ufuncs

- **Core (`numrust-core`):** 14 dtypes (`bool`, `int8`–`int64`, `uint8`–`uint64`,
  `float16`, `float32`, `float64`, `complex64`, `complex128`), exact
  `iinfo`/`finfo` bounds, NEP 50 weak-scalar and strong promotion, casting
  modes and scalar conversions, scalar wrapper types.
- **Array (`numrust-array`):** `Shape`, `Strides`, `ArrayView`/`ArrayViewMut`,
  slicing, basic indexing, broadcasting, reshape, transpose, assignment, and
  `alloc`-gated `ArrayD`.
- **Ufunc (`numrust-ufunc`):** unary/binary arithmetic, comparison, bitwise,
  and logical ufuncs; reductions `sum`, `prod`, `min`, `max`, `mean`, `var`,
  `std`, `argmin`, `argmax`, `any`, `all`, `count_nonzero`;
  sorting/`argsort`/`unique`; `concat`/`stack`.

See [Arrays, dtypes, and ufuncs](arrays.md).

### Tier 3 — Math, FFT, linear algebra

- **Math (`numrust-math`, `--features math`):** 31 unary and 14 binary
  f64/f32 elementary functions matching NumPy 2.5.5 math ufunc semantics,
  including Payne–Hanek reduction; all 4,863 oracle cases pass within the ULP
  policy.
- **FFT (`numrust-fft`, `--features fft`):** caller-buffer `fft`, `ifft`,
  `rfft`, `irfft`, `fft2`, `ifft2`, `fftn`, `ifftn` for real and complex input
  via `ComplexInput`, NumPy `axis`/`n`/`s`/`norm` semantics; exact
  `fftshift`/`ifftshift`/`fftfreq`/`rfftfreq`; 514 cases + 40 errors;
  `scratch.len() >= 4 * L`; optional separate `alloc` → `*_vec` helpers.
- **Linear algebra (`numrust-linalg`, `--features linalg`):** caller-buffer
  `solve`, `inv`, `det`, `slogdet`, `cholesky`, `qr`, `svd`, `eig`, `eigh`,
  `norm`, `matrix_power` (plus exact `matrix_power_i64`), `matmul`, `dot`,
  `transpose`; scratch-length helpers and `LinAlgError`; 568 cases + 41 errors.

See [Math, FFT, and linear algebra](math-fft-linalg.md).

### Tier 4 — Out of scope

Documented non-goals: object/string/datetime dtypes, `.npy` I/O,
printing/repr, masked arrays, OS entropy (`SeedSequence()` with
`entropy=None`), pickling-style serialization, and Python interop.

## API naming mapping

The crate is a Rust library, not a Python binding: shapes/sizes are explicit
slice lengths, and `size=` maps to caller buffer lengths (often with shape
slices such as `&[2, 3]`). Representative NumPy calls and their Rust
counterparts:

| NumPy 2.5.5 | numrust |
|---|---|
| `np.random.default_rng(seed)` | `numrust::Generator::from_seed_u64(seed)` / `from_seed_u128` (default PCG64); or `Generator::new(PCG64::new(seed))` |
| `np.random.PCG64(seed)` | `numrust::PCG64::new(seed)` / `new_u128` / `from_seed_sequence` / `from_state` |
| `np.random.PCG64DXSM`, `MT19937`, `Philox`, `SFC64` | `numrust::{PCG64DXSM, MT19937, Philox, SFC64}` |
| `np.random.SeedSequence(entropy)` | `numrust::SeedSequence::<4>::from_u64/u128/from_words/from_entropy_values`; `spawn`/`spawn_one`/`spawn_into` |
| `rng.integers(low, high, size=n, dtype=T, endpoint=..., ...)` | `Generator::integers::<T>(low, Some(high), &mut out, endpoint, use_masked)`; `Generator::integer` scalar; `PCG64::integers_u64` for `u64` convenience |
| `rng.random(size)` / `uniform` / `normal` / `standard_normal` / `standard_exponential` / `exponential` / `bytes` | `Generator::random(&mut [f64])` etc. (plus `*_f32` and `*_one` variants) |
| `rng.choice` | `Generator::choice_range`, `choice_array_1d`, `choice_array_2d` + `ChoiceOptions`, `ChoiceScratch` |
| `rng.shuffle` / `permuted` / `permutation` | `Generator::shuffle`, `shuffle_axis`, `permuted`, `permutation`, `permutation_range`, `permutation_axis` |
| `rng.binomial`, `poisson`, `geometric`, `negative_binomial`, `hypergeometric`, `logseries` | Same-named `Generator` methods (slice and `_one`) |
| `rng.gamma`, `beta`, `chisquare`, `f`, `standard_t`, `lognormal`, `logistic`, `weibull`, `pareto`, `rayleigh`, `laplace`, `triangular`, `standard_gamma` | Same-named `Generator` methods (slice and `_one`) |
| `rng.multinomial`, `dirichlet`, `multivariate_normal` | Same-named `Generator` methods; MVN takes `MvnOptions` + `MultivariateNormalScratch` |
| `np.random.RandomState(seed)` / `mtrand` legacy methods | `numrust::RandomState` (alias `LegacyRandomState`) + `LegacyState`, `LegacyChoiceOptions` |
| `np.dtype`, `np.iinfo`, `np.finfo` | `numrust::DType`, `IntInfo`/`FloatInfo` via `DType::int_info`/`float_info` |
| `np.promote_types(a, b)` | `numrust::promote(a, b)` (binary only; see non-associativity note) |
| `np.result_type(*dtypes)` | `numrust::result_type(&[DType])`; `result_type_scalar`, `resolve_binary_weak_dtype` for NEP 50 |
| `np.can_cast(from, to, casting=...)` | `numrust::can_cast(from, to, CastMode)` |
| `np.astype` / scalar cast | `numrust::cast_scalar(Scalar, DType)` returning `CastResult` with warnings |
| `np.min_scalar_type(x)` | `numrust::min_scalar_type`, `min_scalar_type_int/uint/float` |
| `np.min_scalar_type`/Python scalar constructor errors | `convert_weak_scalar`, `check_weak_scalar_fits`, `ConvertError` |
| `np.ndarray` view / indexing | `numrust::ArrayView`, `ArrayViewMut`, `SliceSpec` (basic indexing only); owned `ArrayD` under `alloc` |
| `np.broadcast_shapes` / `broadcast_to` | `numrust::broadcast_shapes`, `broadcast_shape`, `ArrayView`/`ArrayViewMut::copy_from` |
| `np.reshape`, `transpose`, `swapaxes` | `ArrayView::reshape`, `transpose`, `transposed`, `swapaxes` (reshape non-copying for contiguous C/F views) |
| `np.add`, `subtract`, `multiply`, `true_divide`, `floor_divide`, `remainder`, `power`, comparisons, bitwise/logical, `negative`, `absolute`, `invert` | `numrust::{add, subtract, ..., binary(..., BinaryOp::*), unary(..., UnaryOp::*)}`; typed output view selects dtype |
| `np.sum`, `prod`, `min`, `max`, `mean`, `var`, `std`, `argmin`, `argmax`, `any`, `all`, `count_nonzero` | Same-named `numrust_ufunc` functions with `Axis` and `keepdims` |
| `np.sort`, `argsort`, `unique` | `numrust::{sort, argsort, SortKind}`, `unique(..., UniqueOptions, UniqueOutputs)` |
| `np.concatenate`, `np.stack` | `numrust::{concatenate, stack}`, `ConcatOperand` |
| `np.exp`, `sin`, `sqrt`, `power`, ... math ufuncs | `numrust::math::*` / `numrust_math` (f64 names at root; `_f32` suffix for f32; `r#mod` alias; `divmod` returns tuple) |
| `np.fft.fft`, `ifft`, `rfft`, `irfft`, `fft2`, `ifft2`, `fftn`, `ifftn` | `numrust::fft::{fft, ifft, ...}` with shape/size/axis/norm slices and output/scratch buffers; `*_vec` with `numrust-fft/alloc` |
| `np.fft.fftshift`, `ifftshift`, `fftfreq`, `rfftfreq` | Same-named `numrust::fft` functions (exact) |
| `np.linalg.solve`, `inv`, `det`, `slogdet`, `cholesky`, `qr`, `svd`, `eig`, `eigh`, `norm`, `matrix_power`, `matmul`, `dot`, `transpose` | Same-named `numrust::linalg` functions with shape/flag/order arguments and output/work slices |
| `@` / `np.matmul` | `numrust::linalg::matmul` (and ufunc `multiply` for elementwise) |

## Exact-vs-tolerance policy

| Area | Policy on canonical platform | Portability notes |
|---|---|---|
| `SeedSequence`, bit generator seeding/state, raw streams, 32-bit cache | Exact | Deterministic integer arithmetic; cross-platform exact |
| `Generator` integers (all 8 dtypes, Lemire + masked), sampling indices/permutations, `bytes`, no-draw paths | Exact | Arithmetic/IEEE-exact; cross-platform exact |
| `Generator` continuous draws | Exact on canonical arm64 build; `uniform`/`normal` FMA-contracted formulas; rare Ziggurat fallback calls libm | Use FMA or documented ~1 ULP tolerance for formula rounding and a small ULP tolerance where transcendentals contribute |
| Discrete distributions | Arithmetic-exact paths (geometric search, hypergeometric direct, `p=0`/`p=1` draw counts, etc.) exact; libm-dependent branches (binomial BTPE/inversion, Poisson PTRS, geometric inversion, negative binomial, HRUA, logseries log) same-platform exact | State/stream consumption matches; libm drift near rejection thresholds may change a retry count across platforms |
| Extended univariate + `dirichlet` | Transcendentals use pure-Rust math, verified within `1e-12` relative tolerance (zeros exact); stream state exact | FMA-contracted affine expressions match arm64; rejection decisions near thresholds are same-platform exact |
| `multinomial` | Exact integer draws | Sequential binomial splitting; state exact |
| `multivariate_normal` | Random stream/state exact for all methods; `cholesky` bit-exact on 59 of 60 checked values (`1e-12` relative on the remaining one); `eigh`/`svd` use deterministic Jacobi signs/order and verify covariance reconstruction + canonical-vector agreement where LAPACK signs match | LAPACK eigenvector signs/order are build-dependent; outputs remain valid factors |
| Legacy `RandomState` | Integer/state streams, `randint`, permutations, `bytes`, exact IEEE uniforms, cached-Gaussian state transitions exact; `normal`/`standard_normal`/`gamma` float values within 18 ULP of macOS arm64 NumPy libm reference | libm drift can also alter Poisson retry counts near rejection thresholds |
| Dtypes/promotion/casting | All 196 pairs, 2,744 triples, weak scalar cases, `can_cast` modes, bounds exact; 196 dtype-pair conversions with 145 platform-specific float/complex→int values (see below) | Float→int out-of-range values pinned to arm64 NumPy; Rust defines a saturating contract |
| Array semantics | Values/dtypes/shapes/errors match pinned vectors; integer/bool arithmetic exact; float floor_divide/remainder/power and reductions rely on libm/pairwise kernels and are pinned to canonical platform | Quicksort tie ordering and pairwise summation block order carry documented caveats |
| Elementary math | Exact for `abs`/`sign`/rounding/`sqrt` (finite)/selection/`copysign`; ≤1 ULP for `deg2rad`/`rad2deg`; ≤4 ULP for transcendentals/modular; exact special-value contracts; NaN payload/sign not modeled | No RuntimeWarnings; canonical quiet NaN for NaN outputs |
| FFT transforms | `f64`/`Complex128` within `rtol = atol = 1e-12` vs pocketfft; shifts and frequencies exact bit-for-bit; length-1/impulse/constant/alternating patterns exact | Pure-Rust mixed-radix backend is not bit-identical to pocketfft; `f32`/`Complex64` supported but not oracle-vector-pinned |
| Linear algebra | Unique outputs tolerances: f64 `rtol = atol = 1e-12`; f32 `rtol = 1e-5`, `atol = 1e-6`; ill-conditioned fixtures `rtol = 1e-6`, `atol = 1e-8`; integer `matrix_power_i64`/`matmul`/`dot`/`transpose` exact; `qr`/`svd`/`eig`/`eigh` verified by algebraic invariants and spectral values | Sign/order ambiguity matches LAPACK flexibility; tolerance should scale with `cond(A)*eps` for ill-conditioned inputs |

## Documented deviations and deferrals

### Random

- **No OS entropy:** `SeedSequence()` / bit-generator constructors with
  `seed=None` are not available; callers supply seed material.
- **No pickling-style serialization:** plain-data state accessors and restore
  (`LegacyState`, `from_state`, generator state fields) are provided, but
  Python pickle compatibility is out of scope.
- **Python runtime type errors become compile-time constraints:** unsupported
  seed types for legacy `RandomState`, read-only `shuffle` inputs, non-1-D
  probability vectors, and non-array `out` arguments are rejected by Rust's
  types. Explicit validation helpers such as `validate_probabilities_with_ndim`
  cover shape-carrying callers.
- **No `RuntimeWarning` channel:** `multivariate_normal`'s `check_valid='warn'`
  (`CheckValid::Warn`, the default) continues sampling instead of emitting a
  warning; `CheckValid::Raise` returns `ExtendedError::MvnCovNotPsd`.
- **NaN payload/sign bits and warning text** are not modeled in Rust outputs.
- **SeedSequence spawn storage** is bounded by inline const-generic capacities
  (`ENTROPY_CAP = 32`, `SPAWN_KEY_CAP = 8` by default); exceeding them gives
  `SpawnError::EntropyTooLong`/`SpawnKeyTooLong` rather than allocating.
- **Extended distributions** use deterministic pure-Rust math; outputs are
  within `1e-12` relative tolerance with exact stream state, not guaranteed
  bit-identical across libm/LAPACK builds.
- **Multivariate-normal linalg** lives inside `numrust-random` (symmetric-PSD
  Jacobi factorization) alongside the public `numrust-linalg` crate.

### Arrays, dtypes, ufuncs

- **Fancy indexing deferred:** integer-array indexing and boolean-mask indexing
  are not implemented; basic indexing (`SliceSpec` integers, slices, negative
  steps, `newaxis`, ellipsis) is.
- **Sort tie behavior:** `stable` and `quicksort` both use a stable in-place
  insertion kernel in `numrust-ufunc`; this matches pinned oracle tie/NaN
  vectors (which preserve equal-key order), but NumPy's general introsort tie
  reordering outside pinned vectors is not reproduced. NaN placement at the end
  and stable equal/NaN ordering are preserved.
- **Pairwise summation parity:** float reductions use the crate's kernels rather
  than NumPy's SIMD/pairwise summation block ordering; small arrays are exact on
  the pinned platform, while large-array float `sum`/`prod`/`mean`/`var`/`std`
  may differ by a few ULPs. Integer/bool reductions are exact.
- **Float→integer out-of-range cast contract:** of 1,204 oracle value
  conversions, all 196 dtype-pair warning sets match except that
  unsigned integer target pairs emit `INVALID_VALUE` alongside the oracle's
  warning behavior; the remaining 145 platform-specific float/complex→integer
  sentinel conversions are covered by a documented saturating contract
  (truncate toward zero, NaN → 0, ±inf/out-of-range saturate to target
  min/max, with warning flags) because C/NumPy conversion differs across
  architectures/SIMD paths.
- **Warnings:** NumPy `RuntimeWarning` conditions are not emitted; `CastResult`
  carries explicit `CastWarnings` bits (`INVALID_VALUE`, `OVERFLOW`,
  `COMPLEX_TO_REAL`), and other APIs represent conditions via IEEE values or
  error results.
- **Scalar overflow vs constructor errors:** weak-Python-scalar out-of-range
  operations return `ConvertError` with the NumPy `OverflowError`/`ValueError`/
  `TypeError` category; in-range arithmetic overflow wraps modulo the dtype
  width.
- **NaN payload/sign bits** are not modeled; outputs compare with `is_nan`.
- **Ufunc coverage** is the arithmetic/comparison/bitwise/logical set plus the
  reductions above, not NumPy's full math/ufunc catalog; math functions live in
  the opt-in `numrust-math` crate rather than as array ufunc loops. Complex
  dtype loops cover `add`, `subtract`, `multiply`, `true_divide`, `negative`,
  `absolute`, `equal`, `not_equal`, and logical ops; ordering/bitwise/
  floor-divide/remainder/integer-power reject complex inputs.
- **`ArrayD`** is gated behind `alloc`; without it use borrowed views over
  caller arrays.
- **`float16`** works through promotion/loop selection and arithmetic via `f32`
  intermediates; complex `min`/`max`/`argmin`/`argmax`/`var`/`std` are rejected.

### Math, FFT, linear algebra

- **Special functions:** separate special-function ufuncs are not exposed
  because NumPy 2.5.5 has no public `np.erf`/`np.erfc`/`np.gamma`/`np.lgamma`
  ufuncs and no `np.special` module; the oracle records availability probes
  with 0 special-function cases. `np.euler_gamma` is recorded as a constant.
- **Math warnings:** NumPy emits `RuntimeWarning` for invalid domain,
  divide-by-zero, overflow, and underflow; Rust returns the IEEE result only.
- **FFT:** general transform outputs are tolerance-evaluated against pocketfft,
  not bit-identical; prime-length transforms use an `O(n^2)` direct DFT base
  (no Bluestein yet); `f32`/`Complex64` works via the generic API but pinned
  oracle vectors cover only `f64`/`Complex128` transforms and `f64`
  frequencies; invalid `norm` strings longer than 79 bytes are truncated in
  `FftError`; `fftshift`/`ifftshift`/`fftfreq`/`rfftfreq` are exact.
- **Linear algebra:** complex **inputs** are not implemented (`eig` produces
  complex outputs for real matrices); `matmul`/`dot`/`transpose` cover real
  `f64`/`f32`/`i64`; `matrix_power_i64` rejects negative powers with
  `LinAlgError::NegativeIntegerPower` rather than producing an integer inverse;
  `qr`/`svd`/`eig`/`eigh` signs and vector ordering are implementation-defined;
  `eig` has a convergence guard that falls back to the current diagonal on
  pathological non-converging inputs; `LinAlgError` is a single enum covering
  NumPy `LinAlgError`/`ValueError`/`AxisError` branches; arrays above 2-D are
  rejected by operations that NumPy restricts to 2-D (with explicit
  `UnsupportedRank`/dimensionality errors), while `norm` supports 3-D+ `ord=None`.

## Known limitations table

| Area | Limitation | Status / mitigation |
|---|---|---|
| Random | No OS entropy / `seed=None` | Out of scope; supply seeds |
| Random | No pickle-compatible serialization | Out of scope; plain-data state access included |
| Random | Legacy float distributions libm-dependent | 18 ULP tolerance vs canonical arm64 reference; streams/state exact |
| Random | Extended univariate / `dirichlet` libm-dependent | `1e-12` relative tolerance (zeros exact); stream state exact |
| Random | `multivariate_normal` `eigh`/`svd` sign/order deviations | Deterministic Jacobi; covariance reconstructed; stream exact |
| Random | `SeedSequence` spawn limited by inline capacity | Increase `ENTROPY_CAP`/`SPAWN_KEY_CAP` const generics |
| Arrays | Fancy/boolean indexing deferred | Use basic indexing / collect manually |
| Arrays | General introsort tie parity not reproduced | Stable insertion kernel matches pinned vectors |
| Arrays | Pairwise summation parity for large arrays | Small arrays exact; use tolerance for large float reductions |
| Arrays | Float→int out-of-range platform dependence | Saturating contract for 145 oracle cases |
| Arrays | No RuntimeWarnings | IEEE values + `CastWarnings` bits |
| Arrays | `ArrayD` requires `alloc`; no owned arrays otherwise | Borrowed `ArrayView`/`ArrayViewMut` |
| Math | No special-function ufuncs | Absent from NumPy 2.5.5 public API; 0 oracle cases |
| Math | NaN payload/sign not modeled; ≤4 ULP transcendental bound | Special-value contracts preserved; compare NaNs with `is_nan` |
| FFT | Not bit-identical to pocketfft | `rtol = atol = 1e-12` for f64; shifts/freqs exact |
| FFT | Prime lengths use direct O(n²) DFT base | No Bluestein acceleration yet |
| FFT | f32/Complex64 not in pinned oracle vectors | Generic API covered by roundtrip/edge tests |
| FFT | `*_vec` helpers require `numrust-fft/alloc`, not facade `alloc` | Enable crate feature directly or `--all-features` |
| Linalg | No complex inputs; real `f64`/`f32`/`i64` only | `eig` returns complex outputs |
| Linalg | Negative `i64` matrix power rejected | Use floating `matrix_power` for negative exponents |
| Linalg | `eig` convergence guard may fall back on pathological inputs | Documented deterministic fallback to current diagonal |
| Linalg | Sign/order of `qr`/`svd`/`eig`/`eigh` implementation-defined | Invariant-based verification, like LAPACK flexibility |
| All | Tier 4 features excluded | Object/string/datetime dtypes, `.npy`, printing, masked arrays, Python interop |
