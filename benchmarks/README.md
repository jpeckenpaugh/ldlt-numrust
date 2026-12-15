# Benchmarks

Reproducible local benchmark/evaluation suite comparing Python **NumPy 2.5.5**
against **Rust `numrust`** (release build).

The suite consists of:

- `crates/numrust-bench/` — std-only Rust harness (`numrust-bench`, dev tool,
  `publish = false`). It uses `std::time::Instant`, `std::hint::black_box`,
  deterministic inputs, warmup, configurable repeats, and manual JSON output.
  No Criterion or other external dependencies.
- `benchmarks/numpy_bench.py` — stdlib + NumPy mirror with identical case
  names, parameters, input generation, warmup/repeats, and JSON schema.
  Timing uses `time.perf_counter_ns` with GC disabled; `%timeit` is not used.
- `benchmarks/compare.py` — stdlib-only combiner that validates both JSON
  files and emits the Markdown report (`docs/benchmarks.md`).

Benchmarks are **not run in CI** because timing is noisy on shared runners.
Results are machine-specific; see [docs/benchmarks.md](../docs/benchmarks.md)
for the checked-in local snapshot and methodology caveats.

## Reproduce

From the repository root:

```sh
# 1. Build the Rust harness in release mode (required; debug builds are not comparable)
cargo build --release -p numrust-bench

# 2. Run Rust benchmarks (defaults: warmup=3, repeats=25)
./target/release/numrust-bench --json target/bench_rust.json

# 3. Run Python benchmarks against the pinned NumPy 2.5.5 oracle venv
tools/numpy_oracle/.venv/bin/python benchmarks/numpy_bench.py \
    --json target/bench_numpy.json

# 4. Combine into the Markdown report
python3 benchmarks/compare.py \
    --rust target/bench_rust.json \
    --numpy target/bench_numpy.json \
    --out docs/benchmarks.md
```

See [`tools/numpy_oracle/README.md`](../tools/numpy_oracle/README.md) for
setting up the pinned Python 3.12 + NumPy 2.5.5 virtualenv if it does not
already exist. The Python script needs only NumPy (no SciPy, `pytest`, or
`timeit`).

### Smoke / configurable runs

Both harnesses accept the same options:

```sh
./target/release/numrust-bench --quick --json target/bench_rust_quick.json
tools/numpy_oracle/.venv/bin/python benchmarks/numpy_bench.py --quick \
    --json target/bench_numpy_quick.json
python3 benchmarks/compare.py \
    --rust target/bench_rust_quick.json \
    --numpy target/bench_numpy_quick.json
```

`--quick` uses `warmup=1, repeats=3` with the same case sizes (smoke mode).
`--warmup N` and `--repeats N` override the defaults in both harnesses; use
identical values on both sides so `compare.py` accepts the pair. The JSON
schema records per-case parameters, iterations, warmup, repeats, raw
per-sample `samples_ns` (normalized per op), median/min ns/op, and ns/element,
plus runtime/environment metadata.

## Cases and semantics

Groups and case names are identical in both harnesses:

- **RNG:** `pcg64_seed`, `raw_u64` (262,144 draws), `integers_u64_1024`,
  `integers_u64_262144`, `integers_i32_262144`, `random_f64_262144`,
  `standard_normal_f64_262144`, `exponential_f64_262144`,
  `shuffle_u64_4096` (all seeded with 42; PCG64 streams match).
- **Core:** `promote_dtype` micro (int32+float64), `add_u64_1m`,
  `add_f64_1m`, `sum_u64_1m`, `sort_f64_2048`.
- **Math:** `exp_f64_65536`, `sqrt_f64_65536`, `pow_f64_65536` (exponent 1.3)
  — Rust scalar loop over `numrust::math` vs vectorized NumPy ufuncs.
- **FFT:** `fft_f64_64`, `fft_f64_256`, `fft_f64_1024`, `fft_f64_4096` —
  real f64 input to complex128 output, backward normalization; Rust
  caller-provided output/scratch vs `np.fft.fft`.
- **Linalg:** `matmul_f64_32`, `solve_f64_32`, `cholesky_f64_32`,
  `svd_f64_16` (singular values only, `compute_uv=false`).

Deterministic inputs come from a shared SplitMix64 stream and closed-form
matrices generated outside timing. RNG cases advance a persistent seeded
generator across repeated calls (state is not reset each sample).

### Methodology caveats

- **Allocation asymmetry:** Rust uses caller-provided output/scratch buffers
  allocated before timing (the library crates are allocation-free). NumPy uses
  the normal Python idiom (`a + b`, `np.sort`, `np.exp`, `np.fft.fft`,
  `np.linalg.*`), which allocates a new output array per call; NumPy RNG calls
  also allocate output arrays while Rust fills preallocated slices. This
  favors Rust on small calls and is a small but nonzero part of large-array
  timings. Python call overhead is included.
- **Sort size:** `numrust-ufunc` currently uses a stable insertion sort
  (`O(n²)`) versus NumPy's `O(n log n)` sort, so `sort_f64_2048` uses
  `n=2048` instead of 65,536 to keep the suite fast; the gap is algorithmic,
  not just language overhead.
- **Math:** scalar-loop Rust vs SIMD/vectorized NumPy; not a scalar-vs-scalar
  comparison.
- **Flavours of `ns/op`:** one op is one API call processing `n` elements.
  `compare.py` defines `Ratio (NumPy/Rust) = numpy_ns / rust_ns`, so ratio > 1
  means Rust is faster. `ns/element` = `ns/op / n`.
- **Noise:** medians over a small number of samples on one machine, without
  CPU pinning or confidence intervals. CPU frequency/thermal state and
  scheduling can move individual medians noticeably between runs; rerun before
  drawing conclusions. These microbenchmarks do not establish
  application-level performance.
