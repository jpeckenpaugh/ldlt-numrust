# Attribution and licenses

`numrust` is licensed under the MIT License. Algorithms and constants are
derived from NumPy 2.5.5 sources and related upstream references, which are
distributed under permissive licenses. The Rust implementations are
independent reimplementations unless noted; no upstream source code is vendored
into this repository.

## NumPy random and distribution sources

Algorithms and constants come from NumPy's:

- `numpy/random/bit_generator.pyx` — `SeedSequence` and spawning, derived from
  Melissa O'Neill's `seed_seq` alternative.
- `numpy/random/src/pcg64/pcg64.{h,c}` — `PCG64` and `PCG64DXSM` (Melissa
  O'Neill / Robert Kern), including the 128-bit multiplier/seeding and
  non-native fallback behavior.
- `numpy/random/src/{mt19937,philox,sfc64}/` and the matching
  `_*.pyx` bindings — `MT19937`, `Philox`, `SFC64`; MT19937 also follows
  Matsumoto and Nishimura.
- `numpy/random/_generator.pyx`, `numpy/random/_mt19937.pyx`/`mtrand.pyx`
  (legacy `RandomState`).
- `numpy/random/src/distributions/distributions.c` — bounded integers
  (Lemire/masked), continuous, sampling, discrete, extended, and multivariate
  distributions, plus bounded-fill helpers.
- `numpy/random/_bounded_integers.pyx.in` — integer fill loops.
- `numpy/random/src/legacy/legacy-distributions.c` — legacy distribution
  algorithms.

These are distributed under permissive licenses (MIT/Apache-2.0/BSD-3-Clause
notices in the upstream files). NumPy itself is distributed under the
BSD-3-Clause license.

## Dtypes, arrays, math, FFT, and linear algebra references

- **Dtype/promotion/array semantics** follow NumPy's `numpy/_core` sources
  (NEP 50 casting/promotion rules, ufunc loops, `mapping.c`, `item_selection.c`,
  `preparation.c`, `shape.c`, `iterators.c`, `npysort/*`, `_methods.py`,
  `fromnumeric.py`, `_arraysetops_impl.py`, `shape_base.py`) and the pinned
  NumPy 2.5.5 oracle vectors.
- **Elementary math function contracts** follow `numpy/_core` / `numpy/lib`
  ufunc semantics and the pinned `math_functions.json` oracle. The functions
  are pure-Rust implementations and do not call platform libm.
- **FFT wrappers, validation, `axis`/`n`/`s`/`norm` semantics, and tolerance
  guidance** follow NumPy 2.5.5 `numpy/fft/_pocketfft.py` and its pocketfft
  backend (`numpy/fft/pocketfft/pocketfft_hdronly.h`; pocketfft by Martin
  Reinecke). The Rust backend is an independent mixed-radix Cooley–Tukey
  implementation with direct DFT bases and is not derived from pocketfft
  code.
- **Linear algebra operations and error contracts** follow NumPy 2.5.5
  `numpy/linalg/_linalg.py` and its LAPACK solver conventions
  (`gesv`/`getrf`/`getri`/`getrs`, Householder QR, Jacobi SVD/eigh, and `eig`
  complex QR iteration). The Rust routines are independent implementations with
  LAPACK-compatible sign/order flexibility rather than LAPACK source
  translations.

## Licenses and notices

| Upstream | License | Relationship |
|---|---|---|
| NumPy 2.5.5 | BSD-3-Clause | Reference semantics, algorithms, constants, oracle vectors; no source vendored |
| pocketfft (Martin Reinecke) | BSD-3-Clause (as distributed in NumPy) | Reference FFT behavior/tolerances; Rust backend is independent |
| LAPACK | Modified BSD license | Reference factorizations/error conventions; Rust routines are independent |
| PCG (Melissa O'Neill / Robert Kern) | MIT/Apache-2.0 (as in NumPy `pcg64`) | Reference algorithm/constants for `PCG64`/`PCG64DXSM` |
| Melissa O'Neill `seed_seq` alternative | As distributed in NumPy (`bit_generator.pyx`) | Reference for `SeedSequence` |
| MT19937 (Matsumoto & Nishimura) | As distributed in NumPy | Reference for MT19937 state/seeding |

The project itself is MIT-licensed; see the repository license metadata. Keep
the upstream license/notice files with any redistribution that includes
derived algorithm descriptions or reference vectors.

## Oracle tooling

`tools/numpy_oracle/` is original project tooling that imports NumPy (pinned
2.5.5) to generate and verify reference vectors. It depends on the permissive
licenses of Python, NumPy, and the pinned packages recorded in
`tools/numpy_oracle/requirements.lock`. See
[`tools/numpy_oracle/README.md`](../tools/numpy_oracle/README.md) for tooling
details and upstream file references per vector suite.
