#!/usr/bin/env python3
"""NumPy 2.5.5 benchmark mirror for `crates/numrust-bench`.

Uses only the Python standard library plus NumPy. The case names, parameters,
input generation, warmup/repeats, and JSON schema intentionally match the Rust
harness (`crates/numrust-bench/src/main.rs`). Timing uses
`time.perf_counter_ns` with GC disabled during the timed sections.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

MASK64 = (1 << 64) - 1


def splitmix64_next(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    z = (z ^ (z >> 31)) & MASK64
    return state, z


def fill_u64_list(n: int, seed: int) -> list[int]:
    state = seed & MASK64
    out = []
    append = out.append
    for _ in range(n):
        state, value = splitmix64_next(state)
        append(value)
    return out


def fill_u64_array(n: int, seed: int) -> np.ndarray:
    return np.array(fill_u64_list(n, seed), dtype=np.uint64)


def fill_f64_array(n: int, seed: int) -> np.ndarray:
    state = seed & MASK64
    out = np.empty(n, dtype=np.float64)
    # Fill via a Python list to keep the exact same bit stream as Rust.
    values = []
    append = values.append
    scale = 1.0 / 9007199254740992.0
    for _ in range(n):
        state, value = splitmix64_next(state)
        append((value >> 11) * scale)
    out[:] = values
    return out


def spd_matrix(n: int) -> np.ndarray:
    out = np.empty((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            v = ((i * i + j * j + 3 * i * j) % 29) / 29.0
            diag = 1.0 + (i % 7) * 0.01 if i == j else 0.0
            out[i, j] = 0.01 * v + diag
    return out


def solve_rhs(n: int) -> np.ndarray:
    return np.array([((i * 7 + 3) % 11) - 5.0 for i in range(n)], dtype=np.float64)


class Runner:
    def __init__(self, warmup: int, repeats: int) -> None:
        self.warmup = warmup
        self.repeats = repeats
        self.cases: list[dict] = []

    def add_case(self, name: str, group: str, description: str, params: dict,
                 iterations: int, fn) -> None:
        for _ in range(self.warmup):
            sink = fn()
        del sink
        samples: list[float] = []
        for _ in range(self.repeats):
            t0 = time.perf_counter_ns()
            for _ in range(iterations):
                sink = fn()
            elapsed_ns = (time.perf_counter_ns() - t0) / iterations
            del sink
            samples.append(elapsed_ns)
        n = max(int(params.get("n", 1)), 1)
        median_ns = statistics.median(samples)
        min_ns = min(samples)
        self.cases.append({
            "name": name,
            "group": group,
            "description": description,
            "params": params,
            "iterations": iterations,
            "warmup": self.warmup,
            "repeats": self.repeats,
            "samples_ns": [round(s, 3) for s in samples],
            "median_ns": round(median_ns, 3),
            "min_ns": round(min_ns, 3),
            "ns_per_element": round(median_ns / n, 6),
        })


def register_rng(runner: Runner) -> None:
    throughput_n = 262_144
    raw_n = 262_144
    shuffle_n = 4096

    runner.add_case(
        "rng.pcg64_seed",
        "rng",
        "Construct PCG64 from seed 42",
        {"n": 1, "seed": 42},
        64,
        lambda: np.random.PCG64(42),
    )

    bg = np.random.PCG64(42)
    runner.add_case(
        "rng.raw_u64",
        "rng",
        "Draw raw u64 words via PCG64::next_u64 / PCG64.random_raw(N)",
        {"n": raw_n, "seed": 42},
        1,
        lambda: bg.random_raw(raw_n),
    )

    for n, name in ((1024, "rng.integers_u64_1024"),
                    (throughput_n, "rng.integers_u64_262144")):
        rng = np.random.default_rng(42)
        runner.add_case(
            name,
            "rng",
            "Generator.integers uint64 in [0, 2^64)",
            {"n": n, "seed": 42, "low": 0, "high": 1 << 64},
            1,
            lambda rng=rng, n=n: rng.integers(0, 1 << 64, size=n, dtype=np.uint64),
        )

    rng = np.random.default_rng(42)
    runner.add_case(
        "rng.integers_i32_262144",
        "rng",
        "Generator.integers int32 in [-2^31, 2^31)",
        {"n": throughput_n, "seed": 42, "low": -(1 << 31), "high": 1 << 31},
        1,
        lambda: rng.integers(-(1 << 31), 1 << 31, size=throughput_n, dtype=np.int32),
    )

    rng = np.random.default_rng(42)
    runner.add_case(
        "rng.random_f64_262144",
        "rng",
        "Generator.random float64 in [0, 1)",
        {"n": throughput_n, "seed": 42},
        1,
        lambda: rng.random(throughput_n),
    )

    rng = np.random.default_rng(42)
    runner.add_case(
        "rng.standard_normal_f64_262144",
        "rng",
        "Generator.standard_normal float64 (Ziggurat)",
        {"n": throughput_n, "seed": 42},
        1,
        lambda: rng.standard_normal(throughput_n),
    )

    rng = np.random.default_rng(42)
    runner.add_case(
        "rng.exponential_f64_262144",
        "rng",
        "Generator.exponential(scale=1.0) float64",
        {"n": throughput_n, "seed": 42, "scale": 1.0},
        1,
        lambda: rng.exponential(1.0, throughput_n),
    )

    rng = np.random.default_rng(42)
    values = np.arange(shuffle_n, dtype=np.uint64)
    runner.add_case(
        "rng.shuffle_u64_4096",
        "rng",
        "Generator.shuffle in-place on uint64 array",
        {"n": shuffle_n, "seed": 42},
        1,
        lambda: rng.shuffle(values),
    )


def register_core(runner: Runner) -> None:
    dt_a = np.dtype("int32")
    dt_b = np.dtype("float64")
    runner.add_case(
        "core.promote_dtype",
        "core",
        "NEP 50 dtype promotion microbenchmark (int32, float64)",
        {"n": 1, "dtypes": "int32,float64"},
        1024,
        lambda: np.promote_types(dt_a, dt_b),
    )

    n = 1_048_576

    a = np.array([v & 0xFFFF_FFFF for v in fill_u64_list(n, 7)], dtype=np.uint64)
    b = np.array([v & 0xFFFF_FFFF for v in fill_u64_list(n, 8)], dtype=np.uint64)
    runner.add_case(
        "core.add_u64_1m",
        "core",
        "ufunc add on uint64 arrays (wrapping-free inputs)",
        {"n": n, "seed": 7},
        1,
        lambda: a + b,
    )

    a = fill_f64_array(n, 7)
    b = fill_f64_array(n, 8)
    runner.add_case(
        "core.add_f64_1m",
        "core",
        "ufunc add on float64 arrays",
        {"n": n, "seed": 7},
        1,
        lambda: a + b,
    )

    a = np.array([v & 0xFFFF_FFFF for v in fill_u64_list(n, 9)], dtype=np.uint64)
    runner.add_case(
        "core.sum_u64_1m",
        "core",
        "ufunc sum reduction over uint64 array (no overflow)",
        {"n": n, "seed": 9},
        1,
        lambda: a.sum(),
    )

    sort_n = 2048
    a = fill_f64_array(sort_n, 7)
    runner.add_case(
        "core.sort_f64_2048",
        "core",
        "sort float64 array (numrust uses stable insertion sort)",
        {"n": sort_n, "seed": 7},
        1,
        lambda: np.sort(a),
    )


def register_math(runner: Runner) -> None:
    n = 65_536
    inputs = 0.25 + 4.0 * fill_f64_array(n, 11)

    runner.add_case(
        "math.exp_f64_65536",
        "math",
        "exp on float64: scalar Rust loop vs vectorized np.exp",
        {"n": n, "seed": 11},
        1,
        lambda: np.exp(inputs),
    )
    runner.add_case(
        "math.sqrt_f64_65536",
        "math",
        "sqrt on float64: scalar Rust loop vs vectorized np.sqrt",
        {"n": n, "seed": 11},
        1,
        lambda: np.sqrt(inputs),
    )
    runner.add_case(
        "math.pow_f64_65536",
        "math",
        "power on float64 with exponent 1.3: scalar Rust loop vs vectorized np.power",
        {"n": n, "seed": 11, "exponent": 1.3},
        1,
        lambda: np.power(inputs, 1.3),
    )


def register_fft(runner: Runner) -> None:
    for n in (64, 256, 1024, 4096):
        inputs = fill_f64_array(n, 13)
        runner.add_case(
            f"fft.fft_f64_{n}",
            "fft",
            "1-D complex FFT of real f64 input via caller-provided out/scratch",
            {"n": n, "seed": 13},
            1,
            lambda inputs=inputs: np.fft.fft(inputs),
        )


def register_linalg(runner: Runner) -> None:
    n = 32
    a = fill_f64_array(n * n, 17).reshape(n, n)
    b = fill_f64_array(n * n, 23).reshape(n, n)
    runner.add_case(
        "linalg.matmul_f64_32",
        "linalg",
        "Dense f64 matmul (n x n) @ (n x n)",
        {"n": n, "seed": 17},
        1,
        lambda: a @ b,
    )

    a = spd_matrix(n)
    b = solve_rhs(n)
    runner.add_case(
        "linalg.solve_f64_32",
        "linalg",
        "Solve A x = b for dense SPD f64 matrix",
        {"n": n},
        1,
        lambda: np.linalg.solve(a, b),
    )

    a = spd_matrix(n)
    runner.add_case(
        "linalg.cholesky_f64_32",
        "linalg",
        "Lower Cholesky factorization of SPD f64 matrix",
        {"n": n},
        1,
        lambda: np.linalg.cholesky(a),
    )

    sn = 16
    a = (fill_f64_array(sn * sn, 23) - 0.5).reshape(sn, sn)
    runner.add_case(
        "linalg.svd_f64_16",
        "linalg",
        "Singular values only (compute_uv=false) via one-sided Jacobi SVD",
        {"n": sn, "seed": 23, "compute_uv": False},
        1,
        lambda: np.linalg.svd(a, compute_uv=False),
    )


def command_output(args: list[str]) -> str | None:
    try:
        out = subprocess.run(args, check=True, capture_output=True, text=True)
        return out.stdout.strip()
    except Exception:
        return None


def cpu_info() -> str:
    if sys.platform == "darwin":
        cpu = command_output(["sysctl", "-n", "machdep.cpu.brand_string"])
        if cpu:
            return cpu
    elif sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.machine()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NumPy benchmark mirror for numrust-bench")
    parser.add_argument("--json", metavar="PATH", help="write JSON results to PATH")
    parser.add_argument("--quick", action="store_true", help="smoke mode (warmup=1, repeats=3)")
    parser.add_argument("--warmup", type=int, default=None, help="warmup calls per case")
    parser.add_argument("--repeats", type=int, default=None, help="timed samples per case")
    args = parser.parse_args()
    if args.warmup is None:
        args.warmup = 1 if args.quick else 3
    if args.repeats is None:
        args.repeats = 3 if args.quick else 25
    return args


def main() -> int:
    args = parse_args()
    print(
        f"numpy-bench: NumPy {np.__version__}, warmup={args.warmup}, "
        f"repeats={args.repeats}, quick={args.quick}",
        file=sys.stderr,
    )

    runner = Runner(args.warmup, args.repeats)
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        register_rng(runner)
        register_core(runner)
        register_math(runner)
        register_fft(runner)
        register_linalg(runner)
    finally:
        if gc_was_enabled:
            gc.enable()

    payload = {
        "schema_version": 1,
        "language": "python",
        "runtime": {
            "name": platform.python_implementation(),
            "implementation": platform.python_implementation(),
            "version": platform.python_version(),
            "numpy": np.__version__,
        },
        "environment": {
            "platform": platform.platform(),
            "os": platform.system().lower(),
            "arch": platform.machine(),
            "cpu": cpu_info(),
        },
        "config": {
            "quick": args.quick,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "timer": "time.perf_counter_ns",
        },
        "cases": runner.cases,
    }

    print(f"{'case':<32} {'median ns/op':>14} {'ns/element':>12}")
    for case in runner.cases:
        print(f"{case['name']:<32} {case['median_ns']:>14.3f} {case['ns_per_element']:>12.3f}")

    if args.json:
        path = Path(args.json)
        if path.parent and str(path.parent) != "":
            path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
        print(f"wrote {args.json}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
