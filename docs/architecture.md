# Architecture

The project is a Cargo workspace with a facade crate at the repository root
and seven implementation crates under `crates/`. All crates are
`#![no_std]`, `#![forbid(unsafe_code)]`, and depend only on `core` plus other
workspace crates. CI enforces both the `forbid(unsafe_code)` attribute on every
`lib.rs` and an audit that the facade has no non-workspace normal
dependencies.

## Workspace crates and responsibilities

| Crate | Path | Responsibility | Dependencies |
|---|---|---|---|
| `numrust` | root (`src/lib.rs`, version 0.2.0) | Facade crate: preserves `numrust::{SeedSequence, PCG64, Generator, ...}` and root re-exports; exposes `numrust::math`, `numrust::fft`, `numrust::linalg` | Optional workspace crates |
| `numrust-random` | `crates/numrust-random` | `SeedSequence` + spawning, `BitGenerator` trait, all five bit generators, `Generator` distributions, legacy `RandomState`, random error types, internal deterministic math/FMA/linalg helpers | none |
| `numrust-core` | `crates/numrust-core` | 14 dtypes, `IntInfo`/`FloatInfo` bounds, NEP 50 weak-scalar and strong promotion, casting modes/conversions, scalar types and conversion traits | none |
| `numrust-array` | `crates/numrust-array` | Inline `Shape` (up to `MAX_RANK` = 16), signed `Strides`, `ArrayView`/`ArrayViewMut`, basic indexing/slicing, broadcasting, reshape/transpose, assignment, `alloc`-gated `ArrayD` | `numrust-core` |
| `numrust-ufunc` | `crates/numrust-ufunc` | Unary/binary arithmetic, comparison, bitwise, and logical ufuncs; reductions; `sort`/`argsort`; `unique`; `concatenate`/`stack` over borrowed views | `numrust-core`, `numrust-array` |
| `numrust-math` | `crates/numrust-math` | 31 unary and 14 binary deterministic pure-Rust f64/f32 elementary functions; double-double helpers; Payne–Hanek reduction | none |
| `numrust-fft` | `crates/numrust-fft` | Caller-buffer FFT/ifft/rfft/irfft/fft2/fftn transforms, shifts, frequency generators; optional `alloc` `*_vec` helpers | `numrust-core`, `numrust-math` |
| `numrust-linalg` | `crates/numrust-linalg` | Caller-buffer solve/inv/det/slogdet/cholesky/qr/svd/eig/eigh/norm/matrix_power/matmul/dot/transpose and scratch-length helpers | `numrust-core`, `numrust-math` |

The root `Cargo.toml` lists the facade and all seven library crates in
`default-members`, so bare `cargo test` / `cargo test --all-targets` exercises
every library crate. The std-only benchmark binary (`crates/numrust-bench`) is
a workspace member but not a default member, so it is built separately with
`-p numrust-bench` or `--workspace`.

## Feature and dependency graph

Facade features (`[features]` in root `Cargo.toml`):

- **Default:** `random`, `core`, `array`, `ufunc`.
- `random` → `dep:numrust-random`.
- `core` → `dep:numrust-core`.
- `array` → `dep:numrust-array`, `core`.
- `ufunc` → `dep:numrust-ufunc`, `array`, `core`.
- `math` → `dep:numrust-math` (not default).
- `fft` → `dep:numrust-fft`, `core`, `math` (not default).
- `linalg` → `dep:numrust-linalg`, `core`, `math` (not default).
- `alloc` → `numrust-array?/alloc` (enables `ArrayD` only when `array` is
  active; does not pull in optional crates).

Crate-local features:

- `numrust-array`: `default = []`; `alloc = []` enables `extern crate alloc`
  and the owned contiguous `ArrayD`.
- `numrust-math`: `default = []`; `std` and `platform-libm` are reserved/no-op
  features and do not change the verified pure-Rust numerical path.
- `numrust-fft`: `default = []`; `alloc = []` enables `*_vec` helpers:
  `fft_vec`, `ifft_vec`, `rfft_vec`, `irfft_vec`, `fftshift_vec`,
  `ifftshift_vec`, `fftfreq_vec`, `rfftfreq_vec`. This is **separate** from
  the facade `alloc` feature, which does not enable `numrust-fft/alloc`;
  enable the `numrust-fft` crate feature directly (or `--all-features`).
- `numrust-linalg` and the other crates have no optional features beyond the
  above.

`core`/`array`/`ufunc` can be selected without `random` for `no_std`,
no-allocator builds that only need array semantics. `fft` and `linalg` both
pull in `core` (complex scalar types) and `math` (deterministic twiddles and
math helpers).

## Facade export model

In `src/lib.rs`:

- `#[cfg(feature = "core")] pub use numrust_core::*;`
- `#[cfg(feature = "array")] pub use numrust_array::*;`
- `#[cfg(feature = "ufunc")] pub use numrust_ufunc::*;`
- `#[cfg(feature = "random")]` explicitly re-exports the random API: types
  such as `SeedSequence`, `PCG64`, `PCG64DXSM`, `MT19937`, `Philox`, `SFC64`,
  `Generator`, `RandomState`/`LegacyRandomState`, `LegacyState`, `CheckValid`,
  `MvnMethod`, `MvnOptions`, `ChoiceOptions`, `ChoiceScratch`,
  `Choice2dGeometry`, `MultivariateNormalScratch`, `ProbabilityPrecision`,
  the `Integer` trait, validation helpers (`sample_count_from_dims`,
  `validate_*`), and error/trait exports.
- `math`, `fft`, and `linalg` are exposed as **modules** (`pub mod math
  { pub use numrust_math::*; }`, etc.) rather than glob re-exports, because
  names such as `power` and `remainder` overlap the ufunc facade exports.

```rust
use numrust::{Generator, PCG64};              // default features
use numrust::math::exp;                        // --features math
use numrust::fft::{fft, Norm};                 // --features fft
use numrust::linalg::solve;                    // --features linalg
```

## State and stream design

### SeedSequence

`SeedSequence<const POOL_SIZE: usize = 4, const ENTROPY_CAP: usize = 32,
const SPAWN_KEY_CAP: usize = 8>` follows NumPy's `numpy/random/bit_generator.pyx`
(O'Neill's `seed_seq` alternative) using only `u32` mixing operations. Entropy
is supplied as `u32` words (little-endian base-2^32 digits) and read
word-by-word, so construction/generation needs no allocation. To support
`spawn`, `spawn_one`, `spawn_into`, `spawn_key`, and `n_children_spawned`
without an allocator, original entropy and spawn key are retained inline up to
the const-generic capacities; longer entropy can still generate state, but
spawning returns `SpawnError::EntropyTooLong` / `SpawnKeyTooLong` if it does
not fit. `n_children_spawned` overflow yields
`SpawnError::TooManyChildren`.

### Bit generators

The `BitGenerator` trait mirrors NumPy's `bitgen_t` function table:

- `next_u64`, `next_u32`, `has_uint32`, `uinteger`;
- provided `next_double` (`((next_u64 >> 11) * 2^-53)` by default; `MT19937`
  overrides with the legacy split 53-bit formula);
- `supports_advance` (default `false`) and `advance(delta)` (default panics
  with a clear message for generators where NumPy 2.5.5 has no `advance`:
  `MT19937`, `SFC64`; it is not exposed as an inherent method on those).

The 32-bit cache semantics are reproduced: `next_u32` splits one 64-bit draw
into low then high halves, reflected by `has_uint32`/`uinteger`. NumPy's
`next_u32` caching affects float32 draws, `bytes`, and narrow integer fills.
All five generators expose seeding/state constructors and accessors; advance
is implemented for `PCG64`, `PCG64DXSM`, and `Philox` (`Philox` advance clears
its buffer). `PCG64`/`PCG64DXSM` use 128-bit state/inc with wrapping arithmetic
matching NumPy's `pcg128_t` operations.

`Generator<B>` wraps any `BitGenerator`. `Generator<PCG64>` adds
`from_seed_u64` / `from_seed_u128` matching `np.random.default_rng(seed)`.
`RandomState` (alias `LegacyRandomState`) is separate: it owns an `MT19937`
with legacy `init_genrand`/`init_by_array` seeding and the cached Marsaglia
polar Gaussian, and does not accept a `SeedSequence`.

### Caller-buffer convention

No default API allocates. Outputs are caller-provided flat slices plus shape
descriptors:

- `Generator::integers` fills `&mut [T]`; continuous and univariate methods
  fill `&mut [f64]`/`&mut [f32]`/`&mut [u8]`; scalar `_one` variants use a
  stack temporary internally.
- Sampling: array-population `choice_*` takes output plus `ChoiceScratch`
  (`indices: &mut [usize]`, `cdf: &mut [f64]`, `tail: &mut [usize]`). Weighted
  choice needs `cdf` of length `population`; large-population no-replacement
  choice uses `tail` when NumPy's tail-shuffle heuristic applies. `shuffle`
  mutates in place; `permutation`/`permuted` write into caller slices.
- Multivariate: `multinomial` and `dirichlet` fill row-major output slices
  (`out.len() / k` rows); `multivariate_normal` additionally takes
  `MultivariateNormalScratch { factor, work, row }` (`factor` ≥ N², `work` ≥ N²
  for `eigh`/`svd` and may be empty for `cholesky`, `row` ≥ N).
- Array/ufunc: `ArrayView`/`ArrayViewMut` over borrowed slices, with output
  dtype/shape validated against the NumPy result; `unique` takes
  `UniqueOutputs` buffers.
- FFT: every transform takes `out` of the exact output element count and
  `scratch` of at least `4 * L`, where `L` is the largest transformed axis
  length (`n`, or max `s`/input shape). Shifts take only `out`; frequency
  generators take an `f64` slice.
- Linear algebra: every routine takes borrowed row-major data plus shape
  slices and caller-provided output/work slices; `qr_scratch_len`,
  `svd_scratch_len`, `eig_pivot_len`/`eig_scratch_len`, `norm_scratch_len`,
  and `matrix_power_scratch_len` help size buffers. There is no fixed
  matrix-size limit.

## Algorithms by subsystem

| Subsystem | Algorithms / implementation notes |
|---|---|
| `numrust-random` | `SeedSequence` hashmix/mix; PCG XSL RR 128/64 two-step seeding for `PCG64`; `PCG64DXSM`; MT19937 624-word state; Philox counter-based 4×32 buffer; SFC64 state[4]; Lemire multiply/rejection and masked rejection with buffered 8/16-bit draws; Ziggurat normals/exponentials; NumPy sampling (Floyd, Fisher–Yates, weighted CDF/searchsorted, tail shuffle); binomial inversion/BTPE, Knuth/PTRS Poisson, geometric search/inversion, negative binomial, hypergeometric direct/HRUA, logseries; gamma/beta/etc. via deterministic pure-Rust math and FMA-contracted affine steps; symmetric Jacobi linalg inside MVN; legacy Marsaglia-polar Gaussian |
| `numrust-core` | Static promotion lattice tables, exhaustive strong pairs/triples, NEP 50 weak scalar resolution, `CastMode` lattice, value-level casts with warning flags, `Float16` software conversion, complex scalar arithmetic, strict constructor conversion errors |
| `numrust-array` | Checked shape/stride arithmetic, basic `SliceSpec` planning (integers, slices/negative steps, `newaxis`, ellipsis), zero-stride broadcasting, broadcast copy and cast assignment, non-copying reshape for contiguous C/F views, transpose/swapaxes, `ArrayD` contiguous storage under `alloc` |
| `numrust-ufunc` | Generic typed broadcasting engine selecting NumPy result dtypes; scalar kernels for arithmetic/comparison/bitwise/logical; reductions with axis/tuple/keepdims/empty/NaN rules; stable in-place insertion sort for `sort`/`argsort` (matching pinned vector ties); allocation-free `unique` incl. axis and flags; `concat`/`stack` validation |
| `numrust-math` | Exact IEEE operations; double-double range reduction and polynomials; Payne–Hanek-style reduction for large trig arguments up to `1e300`; special-value contracts for NaN/±inf/signed zero/overflow/underflow |
| `numrust-fft` | Mixed-radix Cooley–Tukey recursion (smallest prime factor) with direct DFT for prime factors and lengths ≤4; quarter-turn twiddles exact, others from `numrust-math` `sin`/`cos`; multidimensional transforms by successive axis passes; NumPy `axis`/`n`/`s`/`norm` validation and error messages |
| `numrust-linalg` | Partial-pivoting LU (`solve`, `inv`, `det`, `slogdet`, `matrix_power`); exact `i64` matrix power; lower/upper Cholesky; Householder QR (reduced/complete); one-sided Jacobi SVD (`full_matrices`, `compute_uv`); shifted complex QR iteration `eig` with nullspace eigenvectors and convergence guard; cyclic Jacobi `eigh`; vector/matrix norms incl. nuc/2/-2; batched `matmul`, `dot`, `transpose` |

## Error model

NumPy's exception classes are mapped to typed Rust enums; `Display`
reproduces pinned NumPy messages where a direct analogue exists. Rust API
buffer/shape contracts add explicit mismatch variants.

| Crate | Error types | Notable mapping |
|---|---|---|
| `numrust-random` | `SeedError`, `SpawnError`, `StateError`, `BoundedError`, `IntegerError`, `UniformError`, `ScaleError`, `SamplingError`, `DiscreteError`, `ExtendedError`, `LegacySeedError`, `LegacyError` | NumPy `ValueError`/`TypeError`/`AttributeError`/`IndexError` messages; Python-object/type errors are often compile-time type constraints (for example `RandomState` rejects unsupported seed types at compile time; read-only `shuffle` inputs are rejected by `&mut [T]`) |
| `numrust-core` | `ConvertError` with `ErrorKind::{Overflow, Value, Type}`, `CastWarnings` flags | Strict weak-scalar constructor errors vs. `astype` warning flags |
| `numrust-array` | `ArrayError` | Indexing/shape/slice errors with NumPy messages |
| `numrust-ufunc` | `UfuncError` | Broadcast, dtype-loop, output dtype/shape, axis, empty-reduction, concat/stack errors |
| `numrust-fft` | `FftError` + `ErrorKind::{ValueError, TypeError, IndexError, ZeroDivisionError}` | Stores kind and inline message; invalid `norm` string truncated at 79 bytes |
| `numrust-linalg` | `LinAlgError` (single enum) + `InlineStr`/`InlineShape` | Covers NumPy `LinAlgError`, `ValueError`, and `AxisError` branches in one enum for Rust matching; inline storage keeps messages allocation-free |

No `RuntimeWarning` channel exists in `no_std` Rust. Conditions are represented
by IEEE-754 return values (for example `log(0.0) == -inf`, `sqrt(-1.0)` is
NaN) or explicit `CastWarnings` bits in the core casting API.

## Guarantees

- `#![no_std]` and `#![forbid(unsafe_code)]` in the facade and every crate;
  CI verifies the attribute is present on every `lib.rs`.
- Zero external dependencies in any crate; the facade's default-feature normal
  dependency tree is audited in CI to contain workspace crates only.
- No allocator unless an `alloc` feature is enabled (`numrust-array/alloc` for
  `ArrayD`, `numrust-fft/alloc` for `*_vec` helpers). Tests use the standard
  Rust test harness.
- Cross-target checks in CI cover `wasm32-unknown-unknown` and
  `thumbv7em-none-eabi` for core feature combinations including `math`, `fft`,
  `linalg`, and `fft,linalg`.
