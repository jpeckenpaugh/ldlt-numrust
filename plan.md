# numrust expansion plan: toward broader NumPy compatibility in `no_std` Rust

## 1. Vision

Grow `numrust` from a focused RNG port into a from-scratch, `#![no_std]`,
zero-dependency-by-default, `unsafe`-free Rust library whose behavior is
**specified and verified against pinned NumPy releases** — a practical drop-in
for the parts of NumPy that make sense in Rust and on embedded targets.

"Compatibility" is defined per subsystem and per eval tier, not as an
open-ended promise:

- **Exact**: identical results to NumPy across platforms (RNG streams, integer
  arithmetic, dtypes, promotion, broadcasting, indexing, shape semantics).
- **Tolerance**: results within documented ULP/relative/absolute bounds
  (floating-point math ufuncs, special functions).
- **Approximate**: results within documented numerical tolerances (FFT,
  linear algebra), matching NumPy's own platform-variance reality.

### Guiding principles

1. **Pin the reference.** Every module names the NumPy version and upstream
   source files it mirrors (starting from NumPy 2.5.5). Upgrades are explicit
   and accompanied by regenerated vectors.
2. **Deterministic where possible, tolerant where necessary.** Never claim
   cross-platform bit-exactness for code that depends on libm or CPU-dispatched
   BLAS/SIMD kernels.
3. **`no_std` first.** `core`-only default build. Add an `alloc` feature for
   dynamic arrays, and `std` only for optional conveniences.
4. **Explicit RNG objects only.** No hidden global RNG state (`np.random.seed`)
   in the default build; legacy global-state behavior may be emulated behind
   `std`.
5. **Rust-idiomatic API, NumPy-normative semantics.** Signatures and idioms are
   Rust-native; names, argument order, edge cases, overflow rules, and error
   behavior follow the NumPy reference.
6. **No `unsafe`, no mandatory dependencies.** Optional features (e.g., SIMD
   via audited intrinsics, platform math backends) are opt-in and documented.
7. **Evals are part of the product.** Every feature ships with spec references,
   generated vectors, and CI coverage; tests never require Python at runtime.

## 2. Scope tiers

| Tier | Area | Status target |
|---|---|---|
| 1 | Random: `SeedSequence`, bit generators, `Generator` distributions, legacy `RandomState` | Core focus after plan adoption |
| 2 | Array semantics: dtypes, casting/NEP 50 promotion, broadcasting, strides/views, indexing, ufuncs, reductions, sorting | Main expansion effort |
| 3 | Numeric heavyweights: common math/special functions, FFT, linalg, multivariate distributions | Optional features, tolerance evals |
| 4 | Out of scope: object/string/datetime dtypes, `.npy` I/O, printing/repr, masked arrays, OS entropy, Python interop | Documented as non-goals |

The README will carry a living compatibility matrix showing implemented /
tested / out-of-scope items per tier.

## 3. Target architecture

Transition to a Cargo workspace with a facade crate preserving the `numrust`
name and existing public exports:

| Crate | Responsibility | Default features |
|---|---|---|
| `numrust` (facade) | Re-exports feature-gated modules; preserves `numrust::{SeedSequence, PCG64, ...}` | `random`, `no_std` |
| `numrust-core` | Scalar/dtype traits, element conversions, overflow/wrapping rules | `core` only |
| `numrust-array` | Shapes, strides, views, broadcasting, slicing, fixed-size and (with `alloc`) dynamic arrays | `core`, `alloc` optional |
| `numrust-ufunc` | Unary/binary kernels, reductions, NEP 50 promotion | `core` |
| `numrust-random` | Existing code moves here: `SeedSequence`, `BitGenerator` trait, `PCG64` + others, `Generator`, distributions, `RandomState` | `core` |
| `numrust-math` (optional) | Deterministic elementary/special functions for `no_std`; platform-libm backend under feature flag | `core` |
| `numrust-fft`, `numrust-linalg` (optional) | Tier 3 numerics behind features/crates | opt-in |

Notes:

- Do not over-fragment prematurely: if workspace overhead slows early work,
  start with modules inside one crate and split once Tier 2 grows. The crate
  boundaries above are the intended end state.
- Random API shape:
  - `BitGenerator` trait (`next_u64`, `next_u32`, state/advance access,
    NumPy's 32-bit cache semantics).
  - `Generator<B>` owning distribution methods mirroring NumPy's
    `distributions.c` and `_generator.pyx`.
  - Separate `RandomState` implementation for legacy MT19937 algorithms.
- Feature flags:
  - `default = ["random"]` (or equivalent) — `no_std`, no alloc.
  - `alloc` — dynamic arrays / `Vec`-backed results.
  - `std` — implies `alloc`; optional I/O, global-state emulation.
  - `libm-backend` / `platform-math` — choose math backend for float kernels.

## 4. Eval framework

Evals are generated artifacts checked into the repository; Python/NumPy is
only used offline by a development tool.

### 4.1 Tooling (`tools/numpy_oracle/`)

- Python script(s) with a pinned environment (lockfile specifying Python and
  NumPy 2.5.5, ideally also platform/libm metadata in the manifest).
- Generates: golden vector files, checksummed manifests, promotion/casting
  tables, and API coverage inventories.
- Supports ad-hoc differential runs for developers, but CI consumes only
  checked-in files.

### 4.2 Vector categories

1. **Known-answer vectors** — fixed seeds/inputs for regression and stream
   stability (existing `tests/numpy_vectors.rs` pattern, generalized).
2. **Randomized differential vectors** — seeds, bounds, dtypes, shapes,
   axes, non-contiguous views, empty/zero-size arrays.
3. **Edge cases** — overflow, NaN/inf, empty ranges, `u64::MAX`/`0`,
   negative strides, aliased `out=`, 0-d arrays, endianness.
4. **Property tests** — invariants where exhaustive vectors are unwieldy.
5. **Generated tables** — NumPy 2.x dtype-promotion/casting result matrices.
6. **API inventory** — scripted list of NumPy public API symbols with status
   implemented / tested / out-of-scope, producing a coverage percentage.

### 4.3 Eval classes and tolerances

| Class | Applies to | Rule |
|---|---|---|
| Exact | RNG, seed sequences, integer arithmetic, dtypes, promotion, shape/broadcast/indexing | Byte-identical to checked-in NumPy vectors |
| ULP / exact-same-libm | float math ufuncs, distributions using transcendentals | Documented ULP bound vs canonical vectors, or same-platform libm note |
| Approximate | FFT, linalg, special functions | Documented relative/absolute tolerance per function |
| Contract | API-level errors/panics, `out=` semantics, overflow rules | Assertions on error variants and behavior |

Every eval has a spec header citing the NumPy version, function/file, and
assertion class. Tolerance constants live in one place per module.

### 4.4 CI contract

- `cargo test` (default features), `--features alloc`, `--features std`
- `cargo check --no-default-features`
- Cross-builds: `wasm32-unknown-unknown`, `thumbv7em-none-eabi` (no_std bare metal)
- Verify `#![forbid(unsafe_code)]` in default crates
- Default-feature dependency audit stays empty
- Vector manifest checksum validation
- No Python required in CI

## 5. Phased roadmap

### Phase 0 — Groundwork and eval harness

**Steps**
1. Refactor into workspace/facade (or module layout ready to split) without
   breaking current public API.
2. Build `tools/numpy_oracle/` with pinned environment; move existing vectors
   to generated, manifest-checked format.
3. Add CI matrix (default, `alloc`, `std`, `no-default-features`, wasm32,
   bare-metal) and format/lint checks.
4. Add module spec headers naming NumPy 2.5.5 reference files.
5. Add API coverage inventory script and initial compatibility matrix in README.

**Deliverables**
- Workspace or module scaffold; existing tests green.
- Versioned vector generator + manifest/checksum check.
- CI workflow covering all build contracts.
- README compatibility matrix v0 and `plan.md` adoption notes.

**Exit criteria**
- `cargo test` and all target/feature builds pass; existing behavior unchanged.
- CI regenerates-vector check is reproducible from a clean pinned env.

---

### Phase 1 — Complete `Generator` for `PCG64`

**Steps**
1. Define `BitGenerator` trait and refactor `PCG64` behind it while keeping
   existing inherent APIs compatible.
2. Implement `integers` across all integer dtypes (`u8`–`u64`, `i8`–`i64`),
   all bound combinations, `use_masked`, and NumPy's path-selection rules
   (32-bit cache, `rng == 0`, `u32::MAX`, `u64::MAX`).
3. Implement `random`/`uniform` (float32/float64) and core continuous
   distributions matching NumPy's algorithms: `normal`/`standard_normal`,
   `exponential`, `logistic`, `loguniform`/`uniform` variants as prioritized.
4. Implement discrete draws where tractable bit-exactly: `integers`,
   `binomial`/`poisson`/`geometric` (note any libm/tolerance caveats),
   `choice`, `permutation`, `shuffle`, `bytes`.
5. Establish float-parity policy: select canonical math backend or tolerance
   bounds; document where platform libm causes ULP drift.
6. Generate vector suites per method across seeds, shapes, dtypes, and edge
   cases; add property tests.

**Deliverables**
- `Generator<B: BitGenerator>` with the prioritized distribution surface.
- Generated exact vectors for all integer/RNG paths and table-driven
  float-path evals with documented tolerances.
- Spec documentation per method with NumPy source references.

**Exit criteria**
- All integer/RNG paths match NumPy 2.5.5 bit-for-bit on checked-in vectors.
- Float paths pass documented tolerance evals; all CI contracts green.

---

### Phase 2 — Full bit-generator family and spawning

**Steps**
1. Implement `MT19937`, `Philox`, `SFC64`, and `PCG64DXSM` behind
   `BitGenerator`, including seeding, state get/set, and `advance` where
   NumPy supports it.
2. Implement `SeedSequence` spawning semantics and derived keys; add
   arbitrary-length/large-entropy cases.
3. Implement legacy `RandomState` API (MT19937-based algorithms) as a separate
   type, matching NumPy's legacy behavior (not `Generator`).
4. Add optional `std` feature global-state emulation if desired, isolated from
   no_std core.
5. Expand golden vectors per generator and per distribution path; test
   generator switching against identical `Generator` methods.

**Deliverables**
- All NumPy 2.5.5 bit generators under `numrust-random`.
- Spawning and state (de)serialization (plain data structures; no Python pickle).
- Legacy `RandomState` implementation.
- Generator-matrix eval suite (each distribution × each generator where
  applicable).

**Exit criteria**
- Bit-exact parity for all supported generators and legacy paths on vectors.
- Stream stability checks: same seed across builds/platforms yields identical
  integer outputs.

---

### Phase 3 — Core array semantics

**Steps**
1. `numrust-core`: dtype marker traits, scalar types, conversion/casting rules,
   NEP 50 promotion logic generated from NumPy 2.5.5 tables.
2. `numrust-array`: shape/stride representation, fixed-size arrays
   (`[T; N]`/const-generic shapes) as default, `alloc`-gated `ArrayD<T>`,
   slicing, views, negative strides, broadcasting, reshape, 0-d and empty
   arrays.
3. Indexing semantics: basic slicing, integer/array indexing where feasible,
   assignment through views, aliasing rules.
4. `numrust-ufunc`: unary/binary kernels for arithmetic, comparisons, bitwise,
   logical, and core math operations; broadcasting application; `out=` support.
5. Reductions: `sum`, `prod`, `min`, `max`, `mean`, `var`, `std`, `argmin`,
   `argmax`, along axes with NumPy's dtype and NaN/overflow rules.
6. Sorting: `sort`, `argsort`, `unique` basics; stable/unstable behavior as
   specified.
7. Expose facade API and document Rust-idiomatic signatures alongside NumPy
   references.

**Deliverables**
- `numrust-core`, `numrust-array`, `numrust-ufunc` crates (or modules).
- Generated promotion/casting matrix evals.
- Shape/stride/broadcast/indexing differential vector suites.
- Feature matrix docs: default no-alloc, `alloc`, `std`.

**Exit criteria**
- Exact parity on all checked-in dtype/promotion/shape/indexing/reduction
  vectors; no alloc required for default fixed-size paths.
- Bare-metal and wasm builds pass; `alloc`/`std` builds pass full tests.

---

### Phase 4 — Math, special functions, and multivariate draws

**Steps**
1. Define `numrust-math` backend policy: deterministic pure-Rust implementations
   for `no_std`, optional platform-libm backend behind feature flag. Document
   which functions are exact only to ULP tolerance vs NumPy.
2. Implement elementary functions needed by distributions and ufuncs (`exp`,
   `log`, `sqrt`, `sin`, `cos`, `tan`, `pow`, `erf`, `lgamma`, etc.) with
   ULP-focused test vectors.
3. Implement remaining common `Generator` distributions (gamma, beta, chi2,
   f, t, dirichlet, multinomial, multivariate_normal, etc.) with tolerance
   evals; note any algorithm paths requiring exact math backend.
4. Add ufunc coverage for math/special ops with tolerance evals.

**Deliverables**
- `numrust-math` with documented deterministic behavior and tolerance tables.
- Remaining distribution suite + multivariate draws.
- Generated tolerance-based vector files with per-function bounds.

**Exit criteria**
- All math/distribution evals meet documented tolerances on all CI targets.
- No default-feature external dependencies; optional backends clearly gated.

---

### Phase 5 — Optional FFT and linalg (Tier 3)

**Steps**
1. `numrust-fft`: pure-Rust Cooley–Tukey/Bluestein implementation, `no_std + alloc`
   feature-gated; complex support, axes, normalization modes matching NumPy.
2. `numrust-linalg`: core operations (matmul already from ufuncs, solve, inv,
   det, cholesky, QR, SVD/eig later), fixed-size first, alloc-gated for dynamic.
3. Tolerance evals against NumPy for representative and adversarial matrices
   (ill-conditioned, rank-deficient, empty, non-contiguous).
4. Performance sanity benchmarks documented separately from correctness evals.

**Deliverables**
- Optional `numrust-fft` and `numrust-linalg` crates/features.
- Tolerance-based eval suite and numerical stability notes.

**Exit criteria**
- Evals pass with documented tolerances; default crate builds remain
  dependency-free and unchanged.

---

## 6. Milestone summary

| Phase | Main deliverable | Eval class focus |
|---|---|---|
| 0 | Workspace + oracle tooling + CI contract | Regression + build contract |
| 1 | Complete `Generator` for `PCG64` | Exact integers/RNG; tolerance floats |
| 2 | All bit generators + `RandomState` + spawning | Exact stream parity |
| 3 | Core array/dtype/ufunc engine | Exact semantics + promotion tables |
| 4 | Math/special/multivariate | ULP/tolerance |
| 5 | Optional FFT/linalg | Relative/absolute tolerance |

## 7. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Array semantics under-scoped (broadcasting, promotion, views, aliasing) | Spec-driven, generated promotion/broadcast vectors; phase exits gate on them |
| Float exactness claims impossible across platforms | Explicit eval classes; tolerance tables; canonical math backend policy |
| Scope creep toward "all of NumPy" | Tier matrix + README coverage inventory; Tier 4 explicitly out of scope |
| `no_std` math parity | Separate `numrust-math`; deterministic backend + ULP evals, optional platform backend |
| Performance gap from no-unsafe/no-deps | Autovectorization; opt-in SIMD feature behind audit; track perf separately from correctness |
| Vector drift on NumPy upgrades | Pinned generator environment, checksummed manifests, explicit version bump PRs |
| Workspace fragmentation overhead | Start with modules, split when Tier 2 justifies it |
