# NumPy oracle tooling

Offline, deterministic generator for the NumPy **2.5.5** reference vectors used
by `numrust`. Python/NumPy is only needed to regenerate vectors; Rust tests and
CI consume the checked-in JSON files under `vectors/`.

## Pinned environment

- Python: CPython 3.12–3.15 (tested with 3.12.15)
- NumPy: `2.5.5` (`requirements.txt`, exact pins in `requirements.lock`)
- The local virtualenv lives at `.venv/` and is gitignored.

Create the virtualenv and install the pinned dependency:

```sh
cd tools/numpy_oracle
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.lock
```

Any CPython 3.12, 3.13, 3.14, or 3.15 interpreter works (for example
`/Users/jarad/.local/bin/python3.12`); use `python3.12 -m venv .venv`.

## Regenerate vectors

```sh
.venv/bin/python generate_vectors.py
```

This writes deterministic JSON files plus `vectors/manifest.json`:

| File | Contents |
|---|---|
| `vectors/seed_sequence.json` | `SeedSequence` u32/u64/u128 state, spawn keys, multi-word/large entropy |
| `vectors/pcg64.json` | `PCG64` initial state/increment, raw 64-bit streams, 32-bit split pairs, `advance` |
| `vectors/integers_u64.json` | `Generator.integers(..., dtype=uint64)` values, Lemire (`use_masked=false`) and masked (`use_masked=true`), including `rng == 0`, `u32::MAX`, `u64::MAX` and rejection-loop cases |
| `vectors/integers_dtypes.json` | `Generator.integers` across all 8 integer dtypes (`uint8`–`uint64`, `int8`–`int64`), both Lemire and masked paths, half-open/`endpoint=True`/`high=None`, min/max boundaries, small/wide/rejection cases, and exact expected-error contract cases |
| `vectors/INTEGERS_DTYPES.md` | Human-readable coverage summary generated alongside `integers_dtypes.json` (not part of the checksummed manifest) |
| `vectors/continuous.json` | `Generator` continuous draws with `PCG64`: `random` (float64/float32 sizes 0/1/2/3/5/7/16/100 + scalar), `uniform`, `standard_normal` (float64/float32, Ziggurat fallback seeds, split-call 32-bit cache cases), `standard_exponential` (float64/float32), `normal`, `exponential`, `bytes` (tricky lengths incl. 0), derived float32 reference variants, exact cache-state fields, and expected-error contracts |
| `vectors/CONTINUOUS.md` | Human-readable continuous-draw coverage, algorithm/FMA/libm caveats, and edge/error contract notes (not part of the checksummed manifest) |
| `vectors/sampling.json` | `Generator` discrete sampling with `PCG64`: `choice` (uniform/weighted, with/without replacement, scalar/array/axis populations, `shuffle` flag, size/shape edge cases, large-population heuristic), `permutation` (integer ranges and int64/float64 arrays, 1D/2D axes), `shuffle` (1D/2D int64/float64, sequential cache sharing), `permuted` (axis=None/axis/out), and exact error contracts |
| `vectors/SAMPLING.md` | Human-readable sampling coverage, NumPy Fisher-Yates/Floyd/weighted-choice algorithm notes, probability tolerance boundaries, and error contract summary (not part of the checksummed manifest) |
| `vectors/discrete.json` | `Generator` discrete distributions with `PCG64`: `binomial`, `poisson`, `geometric`, `negative_binomial`, `hypergeometric`, `logseries`, dedicated BTPE/PTRS/HRUA/logseries branch seeds, a mixed sequential cache-state sequence, and exact error contracts |
| `vectors/DISCRETE.md` | Human-readable discrete-distribution coverage, arithmetic-exact vs libm-dependent branch notes, and edge/error contract summary (not part of the checksummed manifest) |
| `vectors/extended.json` | `Generator` extended distributions with `PCG64`: `standard_gamma`, `gamma`, `beta`, `chisquare`, `f`, `standard_t`, `lognormal`, `logistic`, `weibull`, `pareto`, `rayleigh`, `laplace`, `triangular`, plus `multinomial`, `dirichlet`, `multivariate_normal` (branch/parameter grids, output shapes/order, exact values/float hex, final PCG64 cache+128-bit state, and exact error contracts) |
| `vectors/EXTENDED.md` | Human-readable extended-distribution coverage, branch/algorithm notes, libm/FMA/LAPACK exactness caveats, multivariate shape/axis ordering, and error contract summary (not part of the checksummed manifest) |
| `vectors/bitgenerators.json` | All built-in bit generators (`MT19937`, `Philox`, `SFC64`, `PCG64DXSM`, `PCG64`): constructor seeding from ints `0,1,42,2**63-1,2**64-1,2**128-1`, int sequences and `SeedSequence(42)`; exact constructor acceptance/error contracts; normalized state dictionaries after seeding, raw streams, Generator draws, mixed 32-bit-cache sequences, state restore roundtrips, and advance support/behavior (with full MT19937 keys and Philox counter/key/buffer layouts); `Generator.random` float64/float32 and `Generator.integers` across seeds, sizes, dtypes, full-range 32/64-bit bounds, and independent raw-word float mirrors |
| `vectors/BITGENERATORS.md` | Human-readable bit-generator coverage, state layouts, 32-bit cache semantics, algorithms/reference files, advance support, and exactness caveats (not part of the checksummed manifest) |
| `vectors/legacy.json` | Legacy `RandomState` (MT19937-based): integer constructor seeds `0,1,42,1234` with full `get_state()` keys/pos/has_gauss/cached_gaussian; constructor error contracts including unsupported `SeedSequence`; `randint` across all 8 integer dtypes/bounds, `random`/`random_sample`, `rand`, `random_integers`, `choice`, `permutation`, `shuffle`, `bytes`, `normal`/`standard_normal` with cached-Gaussian sequences, `gamma`, `poisson`, mixed sequential calls, and full-key state snapshots including MT19937 key twist |
| `vectors/LEGACY.md` | Human-readable legacy `RandomState` coverage, seeding/state tuple layout, legacy algorithms/reference files, cached-Gaussian details, and libm/exactness caveats (not part of the checksummed manifest) |
| `vectors/promotion.json` | NumPy 2.5.5 dtype promotion/casting tables over bool/int8–64/uint8–64/float16–64/complex64–128: exhaustive ordered `np.result_type` pairs/triples, NEP 50 weak Python scalar promotion and array+scalar arithmetic, scalar-vs-array arithmetic promotion matrices and overflow/error/warning contracts, scalar constructor errors/values, `np.min_scalar_type`, `np.can_cast` safe/same_kind/unsafe/no matrix, representative `astype` conversion values/warnings, and exact `iinfo`/`finfo` bounds hex tables |
| `vectors/PROMOTION.md` | Human-readable promotion/casting coverage, NEP 50/overflow/casting semantics, reference files, bounds encoding, and float-to-int exactness caveats (not part of the checksummed manifest) |
| `vectors/array_semantics.json` | Core array semantics: `broadcast_shapes` compatible/error table, arithmetic/comparison/bitwise/logical/unary ufunc values/dtypes/hex/errors across bool/integer/float32/64 arrays with 0-d/1D/2D/3D broadcasting and integer overflow/special float/div-by-zero cases, basic indexing/slicing (negative steps, newaxis, ellipsis, shapes, exact errors) and assignment/view mutation, reductions (`sum`,`prod`,`min`,`max`,`mean`,`var`,`std`,`argmin`,`argmax`,`any`,`all`,`count_nonzero`) across dtypes/axes/keepdims/empty/NaN, sort/argsort stable/quicksort, unique flags/axis, and concatenate/stack basics |
| `vectors/ARRAY_SEMANTICS.md` | Human-readable array-semantics coverage, ufunc/indexing/reduction/sorting/concat semantics, reference files, and exactness/tolerance caveats (not part of the checksummed manifest) |
| `vectors/math_functions.json` | Phase 4 math oracle vectors: 31 unary and 14 binary float64/float32 ufuncs (`exp`…`square`; `power`, `float_power`, `hypot`, `arctan2`, `maximum`/`minimum`/`fmax`/`fmin`, `copysign`, `remainder`/`mod`, `divmod` pair, `logaddexp`/`logaddexp2`), special inputs (+0, -0, ±1, ±0.5, 2, 10, 1e-8, 1e8, ±subnormal, pi, e, ±inf, nan), explicit domain edges, deterministic seeded grids, exact IEEE input/output bit hex, output dtype, captured warnings, per-function complexity/domain/libm metadata, tolerance policy, and special-function availability probes |
| `vectors/MATH_FUNCTIONS.md` | Human-readable math-function coverage, encoding, special-value table, tolerance/exactness policy, per-function complexity/domain/libm caveats, NaN/signed-zero/warning notes, and reference files (not part of the checksummed manifest) |
| `vectors/fft.json` | Phase 5 FFT oracle vectors: `np.fft.fft`, `ifft`, `rfft`, `irfft`, `fft2`, `ifft2`, `fftn`, `ifftn`, `fftshift`, `ifftshift`, `fftfreq`, `rfftfreq`; fixed deterministic real/complex inputs at lengths 1,2,3,4,5,7,8,15,16,17,32,100 and 2D shapes (2,3),(4,4),(3,5), arbitrary `n=3/5/7` truncation/padding, `norm='backward'/'forward'/'ortho'`, axis choices, 3D cases, exact IEEE hex real/complex pairs, and exact error contracts |
| `vectors/FFT.md` | Human-readable FFT coverage, hex encoding, norm/axis/error-contract notes, tolerance and pocketfft-vs-Rust-backend caveats, and reference files (not part of the checksummed manifest) |
| `vectors/linalg.json` | Phase 5 linear algebra oracle vectors: `solve`, `inv`, `det`, `slogdet`, `cholesky` (lower/upper), `qr` (reduced/complete), `svd` (full_matrices false/true and values-only), `eig`, `eigh` (UPLO L/U), `norm` (vector/matrix ords 1,2,inf,-1,-inf,fro,nuc,None), `matrix_power`, `matmul`/`@`/`dot`, `transpose`; deterministic 1x1–4x4, non-square, identity, diagonal, SPD, symmetric indefinite, singular/rank-deficient, ill-conditioned, empty, float64/float32/int fixtures; exact IEEE hex and per-case tolerance/invariant metadata plus exact error contracts |
| `vectors/LINALG.md` | Human-readable linalg coverage, encoding, float64/float32/ill-conditioned tolerance policy, LAPACK sign/order invariant-verification guidance, branch/error notes, and reference files (not part of the checksummed manifest) |

The manifest records the NumPy version, informational Python/platform
metadata, the generator scripts' SHA-256 hashes (`generate_vectors.py` plus
auxiliary `generate_semantics.py` and `generate_fft_linalg.py`), and the
SHA-256/size of every vector file.

Lemire vectors come from the public
`np.random.default_rng(seed).integers(..., dtype=np.uint64)` API and are
cross-checked against NumPy's compiled `random_bounded_uint64` C helper.
Masked vectors call that compiled helper directly (via `ctypes`, pinned to
NumPy 2.5.5) and are cross-checked against an independent pure-Python mirror
of `random_bounded_uint64_fill`.

For `integers_dtypes.json`, each successful case is stored twice: Lemire
values are the primary public
`np.random.default_rng(seed).integers(..., dtype=...)` outputs (also
cross-checked against the compiled helper), while masked values come from
NumPy 2.5.5's compiled `random_bounded_uint{8,16,32,64}_fill` helper and are
cross-checked against a pure-Python mirror of the bounded fill algorithms
(including the 8/16-bit 32-bit draw buffer and PCG64 `next_uint32` cache).
Signed dtypes use the same-width unsigned fill helper with two's-complement
`low`/`rng` and reinterpretation, matching NumPy's `_rand_int8`–`_rand_int64`
in `_bounded_integers.pyx.in`.

| dtype | value records (Lemire + masked) | coverage highlights |
|---|---:|---|
| `uint8` | 38 | full range 0..255/256, buffered 8-bit draws, masked rejection, max boundaries |
| `uint16` | 38 | full range 0..65535/65536, buffered 16-bit draws, masked rejection, max boundaries |
| `uint32` | 42 | full range/`rng == u32::MAX` direct draw, near-max Lemire threshold, masked rejection |
| `uint64` | 54 | full range/`rng == u64::MAX`, `rng == u32::MAX` boundary, wide 64-bit Lemire/masked rejection, max-end cases |
| `int8` | 40 | min..max full range, negative ranges, buffered draws, masked rejection |
| `int16` | 40 | min..max full range, negative ranges, buffered draws, masked rejection |
| `int32` | 42 | min..max full range/`rng == u32::MAX`, near-max span, negative/cross-zero cases |
| `int64` | 58 | min..max full range/`rng == u64::MAX`, `rng == u32::MAX` boundary, wide/negative rejection, max-end cases |

Each dtype also has 8 expected-error contract cases (`error_cases` in the JSON)
covering empty/reversed ranges, `high=None` `high <= 0`, and out-of-bounds
`low`/`high` for both open and inclusive bounds. `high=None` semantics are
`[0, low)` or `[0, low]` when `endpoint=True`. See
`vectors/INTEGERS_DTYPES.md` for the generated per-dtype counts.

For `continuous.json`, every case uses
`np.random.Generator(np.random.PCG64(seed))` with seeds matching
`pcg64.json` (`0`, `1`, `42`, `1234`). Float outputs are stored as exact
`float.hex()` strings (including `nan`/`inf`/`-inf`; float32 values are the
exact binary32 value widened to double hex), and every case records final
`has_uint32`/`uinteger` PCG64 cache fields. Notes on exactness and contracts:

- Public dtype support in NumPy 2.5.5: `random`, `standard_normal`, and
  `standard_exponential` accept `dtype=float64|float32`; `uniform`, `normal`,
  and `exponential` are **float64 only** (no `dtype` keyword). The
  `*_float32_reference` sections are derived from public float32 primitives
  and explicit float32 arithmetic and documented as such.
- `standard_normal`/`standard_exponential` use NumPy's stateless Ziggurat
  (no cached gaussian in 2.5.5); PCG64's 32-bit cache affects float32 draws
  and `bytes`. Dedicated fallback seeds exercise rejection/tail/libm paths.
- `bytes(0)` consumes one `next_uint32` (Cython's C-truncating `n_uint32`
  calculation) before returning `b""`; sequential vectors verify this cache
  persistence/reuse.
- Exactness caveats: NumPy 2.5.5 on arm64 contracts `uniform`'s
  `low + (high-low)*u` and `normal`'s `loc + scale*x` into FMA (single
  rounding), while rare Ziggurat fallback branches call platform libm
  (`log1p`/`exp`/`log1pf`/`expf`). Same-platform vectors are exact; use FMA or
  a documented 1-ULP tolerance for those arithmetic formulas and a small ULP
  tolerance where transcendendentals contribute. See `vectors/CONTINUOUS.md`.

For `sampling.json`, every case uses
`np.random.Generator(np.random.PCG64(seed))` with seeds `0`, `1`, `42`, `1234`
(plus seed 0 large-population `choice` cases). Integer outputs are exact
decimal values; float64 inputs/outputs are exact `float.hex()` strings; every
case records final `has_uint32`/`uinteger` PCG64 cache fields (and sequential
sections record them after each call). Notable contracts:

- `choice` without `p`: `replace=True` uses the Lemire `integers` path;
  `replace=False` uses Floyd's hash-set algorithm with
  `random_bounded_uint64` and an optional `_shuffle_int` (also Lemire) when
  `shuffle=True`; full-size `shuffle=False` returns identity after consuming
  draws. `pop_size > 10000` exercises NumPy's tail-shuffle heuristic.
- `choice` with `p`: cast to float64 and validated with
  `abs(kahan_sum(p)-1) <= atol`, where `atol=sqrt(float64 eps)` (~1.49e-8)
  or `max(..., sqrt(p.dtype eps))` for floating ndarray `p` (~3.45e-4 for
  float32). Weighted sampling uses `cumsum`/`searchsorted(side='right')`
  (with rejection/dedup resampling when `replace=False`), not the unweighted
  path.
- `permutation`/`shuffle` use NumPy's Fisher-Yates with `random_interval`
  (masked `next_uint32`/`next_uint64` rejection); `shuffle` on 2D+ arrays
  swaps whole slices along `axis`. `permuted(axis=...)` independently shuffles
  each slice in all-but-axis C iteration order.
- Error cases record exact exception class name and message (`AxisError`
  included), including population/size bounds, negative `size`, negative/
  zero/NaN/Inf probabilities, probability sum tolerance failures,
  `replace=False` non-zero-count errors, read-only/shape/cast issues for
  `permuted(out=...)`, and axis errors.

See `vectors/SAMPLING.md` for detailed algorithm and edge-case notes.

For `discrete.json`, every case uses
`np.random.Generator(np.random.PCG64(seed))` with fresh seeds `0`, `1`, `42`,
`1234` (the `sequential` section shares one PCG64 per seed across six mixed
calls). Integer outputs are exact decimal JSON integers; float parameters
(`p`, `lam`, `n` for negative binomial) are exact `float.hex()` strings
(including `nan`/`inf`). Every record stores final `has_uint32` /
`uinteger` cache fields and the final 128-bit `state.state` hex. Coverage
includes:

- `binomial`: n {0,1,5,50,1000,1000000} × p {0,0.01,0.3,0.5,0.99,1} ×
  sizes {0,1,2,5,16,100} × seeds, plus BTPE branch seeds (rectangle, wedge
  reject, left/right, step50 accept/reject, step52 squeeze accept/reject,
  exact accept/reject). `p=0`/`n=0` consume no draws; `p=1` consumes one
  `next_double` per sample and returns n.
- `poisson`: lam {0, 1e-6, 0.5, 5, nextafter(10,0), 10, 30, 100, 1000} ×
  sizes × seeds, plus PTRS fast/log accept/reject branch seeds at lam=10 and
  100. Covers Knuth multiplication (`lam<10`) and Hoermann PTRS (`lam>=10`).
- `geometric`: p {1, 0.5, 1/3, 0.1, 0.01, 1e-6, 1e-12} × sizes × seeds;
  arithmetic search path for `p>=1/3`, inversion via
  `standard_exponential`/`log1p` below that; `p=1` is valid, `p=0`/`p>1`/NaN
  are error contracts.
- `negative_binomial`: representative (n,p) covering gamma shape `<1`, `==1`
  and `>1`, p=1 zero outputs with gamma draws consumed, plus invalid-param
  and too-large-lam error contracts.
- `hypergeometric`: representative valid `(ngood,nbad,nsample)` covering the
  direct `random_interval` path (including PCG64 32-bit cache effects) and
  HRUA ratio-of-uniforms, plus dedicated HRUA outside/fast/log branch seeds
  and invalid-parameter error contracts.
- `logseries`: p {0, 1e-6, 0.1, 0.5, 0.9, 0.999999} × sizes × seeds, plus
  branch seeds for early-1, `V>=q`, return-2, and log branches.
- Exactness caveats: geometric search, hypergeometric direct, no-draw cases
  and binomial `p=1` draw count/value are arithmetic-exact across IEEE
  platforms; binomial inversion/BTPE, poisson mult/PTRS, geometric inversion,
  negative_binomial, hypergeometric HRUA and logseries log branch depend on
  platform libm (`exp`/`log`/`log1p`/`expm1`/`sqrt`/`pow`) and are
  same-platform exact rather than cross-platform bit-exact. See
  `vectors/DISCRETE.md`.

For `extended.json`, every case uses
`np.random.Generator(np.random.PCG64(seed))` with fresh seeds `0`, `1`, `42`,
`1234`. Float parameters/outputs are exact `float.hex()` strings (including
`nan`/`inf`/`-inf`); multinomial outputs are exact JSON integers; values are
flattened in C order with `output_shape` recorded; every case records final
`has_uint32`/`uinteger` cache fields and the final 128-bit `state.state` hex.
Coverage highlights:

- Univariate (`standard_gamma`, `gamma`, `beta`, `chisquare`, `f`,
  `standard_t`, `lognormal`, `logistic`, `weibull`, `pareto`, `rayleigh`,
  `laplace`, `triangular`): shapes `<1`, `==1`, `>1`, tiny (`1e-4`, beta
  `1e-104` tiny-threshold pair) and large (`100`); scales including `0`, `1`,
  `2.5`; beta Johnk vs gamma branches; sizes `0,1,2,5,16` across seeds plus
  representative scalar (`size=None`), `100`, and tuple `(2,3)`.
- `multinomial`: n `{0,1,5,10,20,100}`, 1–4 categories, zero probabilities,
  pvals with last-element implicit remainder, sizes `None/0/1/2/5/16/(2,3)`
  and `100`; output shape `size+(k,)`. Sequential `random_binomial` splitting
  consumes streams through binomial inversion/BTPE.
- `dirichlet`: standard gamma-normalization path, `alpha.max() < 0.1`
  stick-breaking beta path, mixed zero/positive alpha, all-zero alpha (no
  draws, zeros), single component, tiny alphas; sizes
  `None/0/1/2/5/16/(2,3)` and `100`; output shape `size+(k,)` and rows sum to
  one.
- `multivariate_normal`: 2-D/3-D means/covariances (identity, correlated,
  diagonal, singular PSD, zero cov), default `method='svd'` plus `eigh` and
  `cholesky` positive-definite cases; sizes `None/0/1/2/5/16/(2,3)`; output
  shape `size+(N,)` with mean along the last axis (`(N,)` when `size=None`).
- Exactness caveats: these algorithms call platform libm
  (`exp`/`log`/`log1p`/`expm1`/`pow`/`sqrt`) and/or Ziggurat fallback math;
  NumPy's arm64 build may also contract multiply+add into FMA.
  `multivariate_normal` additionally depends on LAPACK SVD/eigh/Cholesky
  factor values/signs/order (Cholesky is the most cross-backend stable).
  Vectors are exact on the canonical NumPy 2.5.5 arm64 platform; use
  documented ULP/tolerance bounds (or recompute the linalg factor) across
  libm/LAPACK builds. Deterministic no-draw cases preserve stream state.
- Error contracts record exact exception class/message for invalid shape/scale/
  df/alpha/pvals/size/method/cov/PSD cases, including LAPACK `LinAlgError`
  messages.

See `vectors/EXTENDED.md` for per-section coverage counts and detailed
algorithms/caveats.

For `bitgenerators.json`, every built-in generator (`MT19937`, `Philox`,
`SFC64`, `PCG64DXSM`, and existing `PCG64`) is covered under direct
`BitGen(seed)`, `Generator(BitGen(seed))`, and state inspection:

- Constructor seeding forms: ints `0, 1, 42, 2**63-1, 2**64-1, 2**128-1`,
  sequence `[1, 2, 3]`, and `SeedSequence(42)` all succeed in NumPy 2.5.5;
  extra accepted forms (`[1, 2**64]`, `[]`, `uint64` ndarray, `seed=None`)
  and exact errors for negative int (`ValueError: expected non-negative
  integer`), float/string (`TypeError: SeedSequence expects int or sequence
  of ints for entropy not ...`) are recorded. State layouts: MT19937
  `key[624]+pos` (no cache fields); Philox `counter[4]/key[2]` plus
  `buffer[4]/buffer_pos/has_uint32/uinteger`; SFC64 `state[4]` plus cache;
  PCG64/PCG64DXSM 128-bit `state`/`inc` (hex) plus cache.
- Raw streams: `random_raw(8)` for seeds `0,1,42,1234` with full final
  states; raw widths are 32-bit for MT19937 and 64-bit for the others.
- `Generator.random` float64/float32 across sizes `0,1,2,3,5,7,16,100` and
  scalars, `Generator.integers` across signed/unsigned dtypes, `2**32`/`2**64`
  full-range bounds, sizes `0..16` and scalars, plus mixed sequential calls
  exercising 32-bit cache persistence (low word first, high word cached in
  `uinteger`). MT19937 `next_double` uses the legacy split 53-bit formula
  `((w0 >> 5)*67108864 + (w1 >> 6))/2**53`; the 64-bit generators use
  `next_u64 >> 11`. All outputs are exact integer/float-bit arithmetic.
- State restore roundtrips verify `bg.state = saved`; `advance(delta)` is
  supported only by `Philox`, `PCG64`, and `PCG64DXSM` (deltas `0,1,7,
  2**64, 2**128-1, -1`, plus post-draw cases; Philox advance clears its
  buffer), while `MT19937`/`SFC64` raise exact `AttributeError` contracts.

For `legacy.json`, all cases use legacy `np.random.RandomState(seed)` with
seeds `0,1,42,1234` (not `Generator`):

- Constructors: integer seeds `0..2**32-1` via legacy `init_genrand` with
  full 624-word key/pos/has_gauss/cached_gaussian; exact errors for seeds
  `>= 2**32`, negative, float, string, empty sequence, `uint64` ndarray, and
  unsupported `SeedSequence(42)`. Sequence seeding uses legacy
  `init_by_array`; `RandomState` is not `SeedSequence`-seeded in 2.5.5.
- Method coverage: `randint` across all 8 integer dtypes plus bounds/scalars;
  `random`/`random_sample` alias; `rand` shapes; `random_integers`
  (inclusive high, deprecated); `choice` scalar/array/weighted replace modes;
  `permutation` int ranges/1D/2D arrays; `shuffle` in-place 1D/2D; `bytes`
  lengths `0..100`; `normal`/`standard_normal` standard/shifted/zero-scale
  grids plus sequential scalar calls showing `has_gauss` toggling and
  `cached_gaussian` reuse/reset; `gamma` and `poisson` representative grids;
  mixed sequential calls; and full-key state snapshots including the
  `random(1000)` MT19937 twist.
- Exactness caveats: MT19937/randint/index shuffles/bytes and exact
  IEEE uniforms are cross-platform exact; legacy `normal`/`standard_normal`
  use Marsaglia polar Gaussians (Box-Muller-family) with cached Gaussian and
  platform libm `sqrt`/`log`; `gamma`/`poisson` also call libm. Use the
  same-platform oracle or documented ULP/tolerance bounds where libm
  contributes. See `vectors/LEGACY.md`.

For `promotion.json`, all dtype tables are generated by
`generate_semantics.py` against NumPy 2.5.5. Strong dtype `np.result_type`
covers all 196 ordered pairs and 2,744 ordered triples across 14 dtypes.
NEP 50 weak scalars record `np.result_type(dtype, Python bool/int/float)`,
array+Python-scalar addition (results/warnings/errors), scalar-scalar vs
array-array addition promotion matrices, curated overflow/out-of-range scalar
expressions (e.g. `np.int8(1) + 1000` raises `OverflowError: Python integer
1000 out of bounds for int8`; in-range scalar overflow wraps with
`RuntimeWarning`), scalar constructor `ValueError`/`OverflowError` contracts
for NaN/inf/out-of-range values, and `np.min_scalar_type`. Casting records
`np.can_cast` across all dtype pairs in the four modes plus `astype`
conversions per dtype pair with exact values and warning records (NaN/inf
float-to-int `astype` warns rather than raising; scalar construction is the
raising contract). Bounds store exact `iinfo` ints and `finfo` hex strings
(min/max/eps/epsneg/tiny/smallest_normal/smallest_subnormal/resolution).
Out-of-range float-to-int `astype` sentinel values are pinned to the canonical
arm64 NumPy 2.5.5 build and documented as platform-dependent; see
`vectors/PROMOTION.md`.

For `array_semantics.json`, `broadcast_shapes`, ufuncs, indexing/assignment,
reductions, sort/argsort, unique, and concatenate/stack are stored as
replayable inputs/results (flattened C-order values, dtype, shape,
scalar-vs-ndarray kind, exact float hex, and exact exception type/message).
Coverage includes all listed ufunc families across the 11 ufunc dtypes
(`bool`, `int8`–`int64`, `uint8`–`uint64`, `float32`/`float64`), mixed-dtype
promotion examples, integer wraparound, bool-specific subtract/negative
errors, float bitwise errors, divide/remainder-by-zero values, negative
integer powers, NaN/±inf/±0.0 cases, 0-d/1D/2D/3D broadcasting, 1D/2D/3D
slicing (negative steps, newaxis, ellipsis, out-of-bounds/too-many-indices/
step-zero errors), broadcast assignment and non-contiguous view mutation,
reductions across axes/keepdims/empty/NaN/error contracts, sorting with
stable/quicksort NaN/±0.0 cases, unique with counts/index/inverse, and
concatenate/stack errors. Float `floor_divide`/`remainder`/`power` and float
reductions rely on libm/pairwise kernels; those and quicksort tie ordering are
pinned to the canonical platform and carry documented tolerance/portability
caveats in `vectors/ARRAY_SEMANTICS.md`.

For `math_functions.json`, all unary/binary elementary ufuncs are evaluated
on `np.float64` and `np.float32` scalars (float32 cases computed with
`dtype=np.float32`; NumPy's `float_power` upcasts float32 inputs and returns
float64, recorded per case as `output_dtype: "float64"`). Every function
includes the full special-value set, explicit domain/overflow edges, and a
deterministic seeded grid (seed from SHA-256 of `unary:<name>:<dtype>` or
`binary:<name>:<dtype>`); binary functions add `(special, 2)`, `(2, special)`,
curated signed-zero/NaN/±inf/subnormal cross-pairs, and seeded pair grids.
Inputs/outputs are stored as fixed-width big-endian IEEE-754 bit hex (16
nibbles float64, 8 nibbles float32) so signed zero and NaN bits are explicit;
`divmod` stores `output_hex` as `[quotient_hex, remainder_hex]`. Each case
records `function`, `kind`, input `dtype`, `output_dtype`, `input_kind`
(`special`/`edge`/`grid`), label, input hex(es), output hex, and a `warnings`
list of `'<Category>: <message>'` strings captured with errstate `warn` and
warning filter `always` (empty when no warning). Per-function metadata
classifies category, complexity, domain caveats, libm dependence, eval class,
and recommended ULP bound:

- **Exact (0 ULP)**: IEEE bit/selection/rounding operations (`abs`, `sign`,
  `floor`, `ceil`, `trunc`, `rint`, `reciprocal`, `sqrt` finite results,
  `square`, `maximum`, `minimum`, `fmax`, `fmin`, `copysign`); signed zero is
  significant, NaN payload/sign bits are not portable.
- **Near-exact (≤1 ULP)**: `deg2rad`/`rad2deg` constant multiplications.
- **ULP (≤4 ULP)**: all libm-dependent functions (`exp*`, `log*`, trig,
  hyperbolic/inverse, `cbrt`, `power`/`float_power`, `hypot`, `arctan2`,
  `remainder`/`mod`/`divmod`, `logaddexp*`). Exact special-case contracts
  (±inf/NaN/±0/overflow to inf/underflow to zero, warning presence/messages)
  still apply; NaN outputs are stored as canonical positive quiet NaNs.

NumPy 2.5.5 exposes no public `np.erf`/`np.erfc`/`np.gamma`/`np.lgamma` ufuncs
and no `np.special` module (and `scipy` is not in the pinned environment);
`np.euler_gamma` is the only related constant. The JSON
`special_functions` section records these availability probes and notes that
special-function vectors are absent (0 cases) rather than approximated. See
`vectors/MATH_FUNCTIONS.md` for the full tables and caveats.

For `fft.json`, all transform/frequency cases are grouped by operation with
exact input array records and JSON-normalized kwargs. Real arrays store
fixed-width big-endian IEEE-754 hex (`0x` + 16 nibbles float64, 8 float32);
complex arrays store C-order `{"re": hex, "im": hex}` pairs. Coverage spans
all lengths 1,2,3,4,5,7,8,15,16,17,32,100 (real and complex), 2D shapes
(2,3),(4,4),(3,5), explicit `n=3/5/7` truncation/padding for
fft/ifft/rfft/irfft (plus odd-length `irfft` default-`n` cases and length-1
requiring explicit `n=1`), all three norm modes, axis choices, 3D fftn/ifftn,
fftshift/ifftshift axes, and fftfreq/rfftfreq sample spacings. NumPy 2.5.5
pocketfft is replayed bit-exactly by `verify_fft.py`; alternate Rust DFT/
Cooley-Tukey/Bluestein backends should use the documented ~1e-12 relative
tolerance (few ULP * log n) for general inputs, while length-1/impulse/
constant/alternating special patterns are exact and length-0 transforms are
error contracts. See `vectors/FFT.md`.

For `linalg.json`, all array values are exact IEEE hex (integers use decimal
`encoding: "int"`), with scalar results stored as 0-d array records.
Operations cover solve/inv/det/slogdet/cholesky/qr/svd/eig/eigh/norm/
matrix_power/matmul/@/dot/transpose across small deterministic float64,
float32, and int64 fixtures (including 1x1–4x4, non-square, identity,
diagonal, SPD, symmetric indefinite, rotation/complex-eigenvalue,
singular/rank-deficient, ill-conditioned diagonal and Hilbert, and empty
shapes). `solve`/`inv`/`det`/`slogdet`/`cholesky`/`norm`/`matrix_power`/
`matmul`/`dot`/`transpose` store unique numeric outputs with per-case
tolerances (rtol 1e-12/atol 1e-12 float64, rtol 1e-5/atol 1e-6 float32,
rtol 1e-6/atol 1e-8 ill-conditioned); `qr`/`svd`/`eig`/`eigh` are marked
`*_invariants` and verified by algebraic invariants (A=QR, U S Vh=A,
A V = V diag(w), orthonormality, descending/ascending spectral order)
because LAPACK sign/order conventions are platform-dependent. Exact
exception class/message contracts cover singular/indefinite/non-square/1D/
shape/order/axes error branches. See `vectors/LINALG.md`.

## Verify manifest and checksums

```sh
.venv/bin/python generate_vectors.py --check
# or, using only the Python standard library (no NumPy needed):
python3 check_manifest.py
```

`check_manifest.py` verifies the generator script hash (and auxiliary
`generate_semantics.py` hash), every vector file's SHA-256/size, and that no
vector files are missing or unlisted. Informational Python/platform fields
are not enforced.

## Verify against existing hardcoded tests

```sh
.venv/bin/python verify_existing_vectors.py
```

This parses the hardcoded vectors in `tests/numpy_vectors.rs` and checks that
the generated vectors reproduce all of them exactly.

Verify the all-dtype integer vectors directly against the pinned Python/NumPy
oracle (public `Generator.integers` for Lemire, compiled fill helpers plus the
pure-Python mirror for masked, and exact exception contracts):

```sh
.venv/bin/python verify_integers_dtypes.py
```

Verify the continuous-draw vectors against the pinned Python/NumPy oracle
(public API reproduction, raw-word mirrors for `random`/`uniform`/`bytes`,
cache-state checks, split-sequence checks, and exact error contracts):

```sh
.venv/bin/python verify_continuous.py
```

Verify the discrete sampling vectors against the pinned Python/NumPy oracle
(public API reproduction, independent raw-PCG64 mirrors of bounded Lemire,
weighted cdf/searchsorted, `random_interval` Fisher-Yates, and `permuted`
slice shuffles, sequential cache-state checks, and exact error contracts):

```sh
.venv/bin/python verify_sampling.py
```

Verify the discrete-distribution vectors against the pinned Python/NumPy
oracle (public API reproduction, output values and final PCG64 cache/state,
independent raw-PCG64 mirrors of binomial inversion/BTPE, poisson mult/PTRS,
geometric search/inversion, negative_binomial gamma/poisson wiring,
hypergeometric direct/HRUA, logseries branches, shared-state sequential
checks, and exact error contracts):

```sh
.venv/bin/python verify_discrete.py
```

Verify the extended-distribution vectors against the pinned Python/NumPy
oracle (public API reproduction of all 16 sections with shapes/order, final
PCG64 cache+state, raw next_double mirrors for logistic/laplace/triangular,
sequential-binomial multinomial mirror, dirichlet gamma/stick-breaking beta
mirror, multivariate_normal standard-normal + linalg-factor mirror,
no-draw/zero-size stream checks, structural row sums, EXTENDED.md sync, and
exact error contracts). multivariate_normal `cholesky` compares stored and
replayed values within `rtol=atol=1e-10` (zeros/non-finites exact);
`svd`/`eigh` validate stored shape/finiteness only and compare current public
output within the same tolerance to the local linalg mirror, whose factor must
reconstruct the covariance, since LAPACK signs/order are build-dependent:

```sh
.venv/bin/python verify_extended.py
```

Verify the bit-generator family vectors against the pinned Python/NumPy
oracle (all constructor seeding states/contracts, raw streams and state
normalization, `Generator.random`/`integers` reproduction plus independent
raw-word float mirrors, mixed 32-bit-cache sequences, state restore
roundtrips, advance cases, and BITGENERATORS.md sync):

```sh
.venv/bin/python verify_bitgenerators.py
```

Verify the legacy `RandomState` vectors against the pinned Python/NumPy
oracle (constructor full states and error contracts, all method sections,
sequential normal cache toggling, mixed sequential calls, full-key state
snapshots, and LEGACY.md sync):

```sh
.venv/bin/python verify_legacy.py
```

Verify the dtype promotion/casting vectors against the pinned Python/NumPy
oracle (exhaustive `result_type` pairs/triples, NEP 50 weak-scalar and
array/scalar arithmetic results/warnings/errors, scalar constructor
contracts, `min_scalar_type`, all `can_cast` modes, all `astype` conversions
and warnings, `iinfo`/`finfo` hex bounds, and PROMOTION.md sync):

```sh
.venv/bin/python verify_promotion.py
```

Verify the core array-semantics vectors against the pinned Python/NumPy
oracle (broadcast_shapes values/errors, all ufunc replay results/errors,
slicing/indexing and assignment/view mutation, reductions across bases/axes/
empty/errors, sorting/unique/concat-stack replay, and ARRAY_SEMANTICS.md
sync):

```sh
.venv/bin/python verify_array_semantics.py
```

Verify the math-function vectors against the pinned Python/NumPy oracle
(schema/metadata/coverage, special-function availability probes,
`np.euler_gamma`, special-input tables, exact replay of all 4,863 unary/binary
cases with IEEE bit equality/output dtype/divmod pair/captured warning lists,
and MATH_FUNCTIONS.md sync):

```sh
.venv/bin/python verify_math_functions.py
```

Verify the FFT oracle vectors against the pinned Python/NumPy oracle
(schema/coverage checks, exact IEEE hex input roundtrips, replay of all
transform/frequency cases through `np.fft` with exact output bits, exact
error contracts, and FFT.md sync):

```sh
.venv/bin/python verify_fft.py
```

Verify the linear algebra oracle vectors against the pinned Python/NumPy
oracle (schema/coverage checks, exact IEEE hex input roundtrips, replay of
unique-output operations within stored tolerances, QR/SVD/eig/eigh invariant
checks on stored and replayed decompositions, spectral-value comparisons,
exact error contracts, and LINALG.md sync):

```sh
.venv/bin/python verify_linalg.py
```
