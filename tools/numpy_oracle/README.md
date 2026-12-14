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

The manifest records the NumPy version, informational Python/platform
metadata, the generator script's SHA-256, and the SHA-256/size of every vector
file.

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

## Verify manifest and checksums

```sh
.venv/bin/python generate_vectors.py --check
# or, using only the Python standard library (no NumPy needed):
python3 check_manifest.py
```

`check_manifest.py` verifies the generator script hash, every vector file's
SHA-256/size, and that no vector files are missing or unlisted. Informational
Python/platform fields are not enforced.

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
exact error contracts):

```sh
.venv/bin/python verify_extended.py
```
