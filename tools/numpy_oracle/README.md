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

The manifest records the NumPy version, informational Python/platform
metadata, the generator script's SHA-256, and the SHA-256/size of every vector
file.

Lemire vectors come from the public
`np.random.default_rng(seed).integers(..., dtype=np.uint64)` API and are
cross-checked against NumPy's compiled `random_bounded_uint64` C helper.
Masked vectors call that compiled helper directly (via `ctypes`, pinned to
NumPy 2.5.5) and are cross-checked against an independent pure-Python mirror
of `random_bounded_uint64_fill`.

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
