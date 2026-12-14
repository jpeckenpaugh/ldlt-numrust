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
