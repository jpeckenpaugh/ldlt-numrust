# Project overview

`numrust` is a `no_std`, zero-external-dependency, `unsafe`-free Rust port of
core NumPy functionality. It targets deterministic, embeddable, allocation-free
use cases where callers want NumPy-compatible numeric behavior and streams
without a Rust runtime, allocator, or C math library dependency.

The scope follows three implemented tiers and one documented out-of-scope tier
(originally laid out in [`plan.md`](../plan.md)):

1. **Random** — `SeedSequence`, five bit generators, `Generator` distributions,
   legacy `RandomState`, and error contracts.
2. **Array semantics** — dtypes, NEP 50 promotion/casting, shapes/views/basic
   indexing/broadcasting, ufuncs, reductions, sorting, `unique`, and
   concatenate/stack.
3. **Numeric heavyweights** — elementary math functions, FFT operations, and
   general linear algebra.
4. **Out of scope** — object/string/datetime dtypes, `.npy` I/O, printing/repr,
   masked arrays, OS entropy, and Python interop.

## Motivation

NumPy is the reference for array semantics and random-number streams, but its
implementation depends on CPython, an allocator, platform libm/LAPACK, and a
large runtime. Many Rust and embedded projects need a small subset of that
behavior with stronger deployment constraints:

- deterministic results on `no_std` targets, including wasm and Cortex-M;
- no external crates and no `unsafe`;
- caller-owned buffers instead of hidden allocation;
- exact reproduction of NumPy random streams where feasible, and explicit,
  documented tolerances where platform math or factorization order intervenes.

`numrust` is verified against an offline, pinned NumPy 2.5.5 oracle on macOS
arm64. The canonical platform fixes bit-level reference values; portability
caveats are documented per surface rather than hidden behind a single blanket
claim.

## Determinism and `no_std` fit

The algorithms are deterministic over small fixed-size state. None requires
`std`, an allocator, external crates, or OS randomness once the seed is
supplied:

- `SeedSequence` is a stream of `u32` mixing operations over a fixed pool
  (default 4 words). Arbitrary-length entropy is read word-by-word, and inline
  const-generic storage backs spawning metadata without allocation.
- `PCG64` is a 128-bit LCG with a 128-bit odd increment, a 64-bit rotate/XOR
  output, an optional cached 32-bit half, and `advance` via binary
  exponentiation. Rust's `u128` wrapping arithmetic maps directly to NumPy's
  `pcg128_t` operations.
- `Generator.integers` covers all eight integer dtypes via Lemire's
  multiply/rejection and masked rejection over `next_u32`/`next_u64`, plus
  NumPy's path selection (for example `rng <= u32::MAX` uses 32-bit draws and
  PCG64's 32-bit cache).
- Continuous and discrete distributions use deterministic IEEE-754 arithmetic
  with in-crate math helpers for libm-dependent branches. Sampling uses
  NumPy's bounded draws, Fisher–Yates/Floyd/weighted-choice, and sorted-CDF
  algorithms over caller-provided slices.
- Core dtype promotion/casting and array semantics are pure logic over borrowed
  slices.
- FFT and linear algebra operate on caller-provided output and scratch slices;
  the FFT backend uses a mixed-radix Cooley–Tukey core with direct DFT bases,
  and linear algebra uses LU, Householder QR, Jacobi SVD/eigh, and shifted
  complex QR iteration.

The pure-Rust elementary math crate removes the platform libm dependency from
FFT twiddles, random-distribution branches, and linear algebra helpers. Its
functions are checked against NumPy's math ufuncs under a documented exactness
and ULP policy.

## Design principles

- **`no_std` first.** Every crate is `#![no_std]`, `#![forbid(unsafe_code)]`,
  and uses only `core` plus workspace crates. No crate links an allocator by
  default.
- **Caller buffers, no hidden allocation.** Array operations write into
  caller-provided `ArrayViewMut`/slices; random sampling takes output and
  `ChoiceScratch`/`MultivariateNormalScratch`; FFT requires output plus scratch
  (`scratch.len() >= 4 * L`); linear algebra provides scratch-length helpers.
- **Explicit opt-in features.** The facade defaults to `random`, `core`,
  `array`, and `ufunc`. `math`, `fft`, and `linalg` are opt-in; `alloc` is
  opt-in for `ArrayD` and separately for `numrust-fft`'s `*_vec` helpers.
- **Exact-vs-tolerance evaluation policy.** Arithmetic-exact paths (random
  state streams, integers, shifts/frequencies, integer linalg, promotion,
  casting values) are matched bit-for-bit. libm/FMA/pocketfft/LAPACK-dependent
  outputs carry per-area documented ULP or relative/absolute tolerances.
- **Rust-idiomatic API with NumPy-normative semantics.** Shapes and I/O are
  explicit Rust slices, generics, and enums. NumPy exception classes map to
  typed Rust errors whose `Display` text matches pinned NumPy messages where a
  direct analogue exists. Some Python runtime errors become compile-time type
  constraints (for example passing a float seed or read-only slice for
  `shuffle`) and are documented as such.
- **Deterministic, independent implementations.** Algorithms and constants
  follow NumPy sources; FFT and linear algebra backends are independent Rust
  implementations with LAPACK-compatible sign/order flexibility rather than
  source translations.

## What is covered

| Surface | Highlights |
|---|---|
| Random | `SeedSequence` with spawning; `PCG64`, `PCG64DXSM`, `MT19937`, `Philox`, `SFC64`; `Generator` integers/continuous/sampling/discrete/extended/multivariate; legacy `RandomState` and snapshot state; error types |
| Core dtypes | 14 dtypes (`bool`, 8/16/32/64-bit signed and unsigned ints, `float16/32/64`, `complex64/128`), exact `iinfo`/`finfo` bounds, NEP 50 weak-scalar promotion, casting modes, scalar conversion |
| Arrays/ufuncs | Inline `Shape`/`Strides` up to rank 16, `ArrayView`/`ArrayViewMut`, basic slicing/indexing, broadcasting, reshape/transpose, assignment; arithmetic/comparison/logical ufuncs, reductions, sort/argsort/unique, concat/stack; `alloc`-gated `ArrayD` |
| Math | 31 unary and 14 binary f64/f32 elementary functions matching NumPy 2.5.5 ufunc semantics, including Payne–Hanek reduction for huge trig arguments |
| FFT | `fft`, `ifft`, `rfft`, `irfft`, `fft2`, `ifft2`, `fftn`, `ifftn`, exact `fftshift`/`ifftshift`/`fftfreq`/`rfftfreq`, axis/n/s/norm handling, caller scratch |
| Linear algebra | `solve`, `inv`, `det`, `slogdet`, `cholesky`, `qr`, `svd`, `eig` (complex outputs for real input), `eigh`, `norm`, `matrix_power` plus exact `matrix_power_i64`, `matmul`, `dot`, `transpose` |

## High-level component map

```text
numrust (facade crate, default: random + core + array + ufunc)
├── numrust-random   (no deps)              SeedSequence, bit generators, Generator, RandomState
├── numrust-core     (no deps)              dtypes, bounds, NEP 50 promotion, casting, scalars
├── numrust-array    (depends on core)      Shape/Strides/views/indexing; alloc-gated ArrayD
├── numrust-ufunc    (depends on core,      ufuncs, reductions, sort/unique, concat/stack
│                     array)
├── numrust-math     (no deps, opt-in)      31 unary + 14 binary deterministic f64/f32 functions
├── numrust-fft      (core + math, opt-in)  caller-buffer FFT/frequency operations; own alloc feature
└── numrust-linalg   (core + math, opt-in)  caller-buffer linear algebra and factorizations
```

The facade glob-re-exports `core`, `array`, `ufunc`, and an explicit list from
`random`; `math`, `fft`, and `linalg` are exposed as named modules to avoid
collisions with ufunc names such as `power` and `remainder`. Details of the
feature/dependency graph are in [Architecture](architecture.md).

## Compatibility and scope summary

- **Exact on the canonical platform:** seeding/state/streams, integer draws,
  sampling indices/permutations, `bytes`, dtype promotion/casting values, FFT
  shifts/frequencies, integer linear algebra, and documented no-draw paths.
- **Tolerance-evaluated:** legacy `RandomState` `normal`/`gamma` (18 ULP),
  extended univariate/`dirichlet` transcendentals (1e-12 relative, zeros
  exact), multivariate-normal `cholesky` (59/60 bit-exact, remaining 1e-12),
  elementary math (exact for IEEE/selection/rounding, ≤1 ULP for degree/radian
  conversion, ≤4 ULP for transcendentals), FFT transforms (rtol = atol = 1e-12
  vs pocketfft), linear algebra unique outputs (f64 1e-12, f32 1e-5/1e-6,
  ill-conditioned 1e-6/1e-8).
- **Documented deferrals:** fancy/boolean indexing, general introsort tie
  parity, pairwise summation parity, special-function ufuncs (NumPy 2.5.5
  exposes no public `erf`/`gamma` ufuncs), complex linear-algebra inputs,
  negative `i64` matrix powers, FFT `f32`/`Complex64` oracle vectors, and
  Bluestein acceleration for large prime lengths.
- **Non-goals:** OS entropy, pickling-style serialization, object/string/datetime
  dtypes, `.npy` I/O, printing/repr, masked arrays, and Python interop.

See [Compatibility](compatibility.md) for the full v6 matrix, per-surface
mapping to NumPy APIs, and known limitations.
