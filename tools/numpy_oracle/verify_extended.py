#!/usr/bin/env python3
"""Verify vectors/extended.json against the pinned NumPy 2.5.5 oracle.

Checks:
- Every univariate, multinomial, dirichlet, and multivariate_normal case
  reproduces exactly through the public
  `np.random.Generator(np.random.PCG64(seed))` API, including output shape,
  order, values, and final PCG64 cache/state fields.
- Independent mirrors:
  - logistic/laplace/triangular values and stream advancement are mirrored
    from raw PCG64 next_double draws and the documented formulas.
  - multinomial is mirrored by sequential calls to the public binomial
    method with NumPy's pvals[j]/remaining_p split (last category takes the
    remainder), checking integer values and state consumption.
  - dirichlet is mirrored by the public standard_gamma normalization path and
    the alpha.max()<0.1 stick-breaking beta path (including no-draw all-zero
    / empty alpha), checking values and state.
  - multivariate_normal is mirrored by drawing public standard_normal of the
    documented shape, factoring cov with np.linalg.svd/eigh/cholesky, and
    applying mean + x @ factor.T, checking axis/order, values, and state.
    Cholesky stored values are checked within a tight tolerance (zeros and
    non-finite values exact). SVD/eigh factors have LAPACK-build-dependent
    eigenvector/singular-vector signs and order, so stored values are checked
    only for shape/finiteness; current public output is compared tightly
    against the local linalg mirror and the local factor must reconstruct cov.
- Structural checks: multinomial row sums equal n; dirichlet rows sum to 1
  (or zero for all-zero alpha); output_shape = size + last dimension.
- No-draw cases preserve the initial PCG64 state exactly.
- Every error_cases entry reproduces the exact exception class name/message.
- EXTENDED.md is byte-identical to render_extended_summary(extended.json).

Usage (from tools/numpy_oracle with the pinned .venv):
    .venv/bin/python verify_extended.py
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VECTORS_DIR = HERE / "vectors"
sys.path.insert(0, str(HERE))

from generate_vectors import (  # noqa: E402
    _ext_call_size,
    _ext_error_call,
    _from_hex_float,
    _hex_float,
    render_extended_summary,
)

SEEDS = {0, 1, 42, 1234}


def _state_fields(bg: np.random.PCG64) -> dict:
    state = bg.state
    return {
        "final_has_uint32": int(state["has_uint32"]),
        "final_uinteger_hex": (
            f"0x{int(state['uinteger']) & 0xFFFF_FFFF:08x}"
        ),
        "final_state_hex": f"0x{int(state['state']['state']):032x}",
    }


def _assert_state(case: dict, bg: np.random.PCG64) -> None:
    expected = _state_fields(bg)
    for key, value in expected.items():
        assert case[key] == value, (
            case["label"],
            key,
            case[key],
            value,
        )


def _assert_values_close(
    expected: list[float],
    actual: list[float],
    *,
    label: str,
    what: str,
    rtol: float = 1e-10,
    atol: float = 1e-10,
) -> None:
    """Compare flattened float values with zeros/non-finites preserved."""
    assert len(expected) == len(actual), (
        label,
        what,
        "length mismatch",
        len(expected),
        len(actual),
    )
    for index, (exp, got) in enumerate(zip(expected, actual)):
        if math.isnan(exp) or math.isnan(got):
            assert math.isnan(exp) and math.isnan(got), (
                label,
                what,
                index,
                exp,
                got,
            )
        elif math.isinf(exp) or math.isinf(got) or exp == 0.0 or got == 0.0:
            assert exp == got, (label, what, index, exp, got)
        else:
            assert math.isclose(
                exp, got, rel_tol=rtol, abs_tol=atol
            ), (label, what, index, exp, got, rtol, atol)


class _RawPCG64:
    def __init__(self, seed: int) -> None:
        self.bg = np.random.PCG64(seed)
        self.draws = 0

    def next_double(self) -> float:
        word = int(self.bg.random_raw(1)[0])
        self.draws += 1
        return (word >> 11) * (1.0 / 9007199254740992.0)


def _mirror_next_double_method(case: dict) -> list[float]:
    raw = _RawPCG64(case["seed_u64"])
    method = case["method"]
    args = [_from_hex_float(v) for v in case["args_hex"]]
    count = 1
    if isinstance(case["size"], list):
        for dim in case["size"]:
            count *= dim
    elif case["size"] is not None:
        count = case["size"]
    out = []
    for _ in range(count):
        if method == "logistic":
            loc, scale = args
            u = raw.next_double()
            while u == 0.0:
                u = raw.next_double()
            out.append(loc + scale * math.log(u / (1.0 - u)))
        elif method == "laplace":
            loc, scale = args
            u = raw.next_double()
            while u == 0.0:
                u = raw.next_double()
            if u >= 0.5:
                out.append(loc - scale * math.log(2.0 - u - u))
            else:
                out.append(loc + scale * math.log(u + u))
        elif method == "triangular":
            left, mode, right = args
            base = right - left
            leftbase = mode - left
            ratio = leftbase / base
            leftprod = leftbase * base
            rightprod = (right - mode) * base
            u = raw.next_double()
            if u <= ratio:
                out.append(left + math.sqrt(u * leftprod))
            else:
                out.append(right - math.sqrt((1.0 - u) * rightprod))
        else:
            raise AssertionError(method)
    assert _state_fields(raw.bg) == {
        k: case[k]
        for k in (
            "final_has_uint32",
            "final_uinteger_hex",
            "final_state_hex",
        )
    }, (case["label"], "raw next_double state mismatch")
    return out


def _verify_univariate(case: dict) -> None:
    bg = np.random.PCG64(case["seed_u64"])
    rng = np.random.Generator(bg)
    args = [_from_hex_float(v) for v in case["args_hex"]]
    out = getattr(rng, case["method"])(
        *args, size=_ext_call_size(case["size"])
    )
    arr = np.asarray(out)
    expected_shape = [] if arr.ndim == 0 else [int(v) for v in arr.shape]
    assert case["output_shape"] == expected_shape, (
        case["label"],
        case["output_shape"],
        expected_shape,
    )
    flat = [float(v) for v in arr.reshape(-1)]
    expected_hex = [_hex_float(v) for v in flat]
    assert case["values_hex"] == expected_hex, (
        case["label"],
        "public API value mismatch",
    )
    _assert_state(case, bg)

    # Representative deterministic no-draw branches preserve initial state.
    args_f = args
    if (
        (case["method"] == "standard_gamma" and args_f[0] == 0.0)
        or (case["method"] == "gamma" and args_f[0] == 0.0)
        or (case["method"] == "weibull" and args_f[0] == 0.0)
    ):
        initial = _state_fields(np.random.PCG64(case["seed_u64"]))
        for key, value in initial.items():
            assert case[key] == value, (
                case["label"],
                "no-draw case consumed stream",
                key,
            )

    # Zero-sized outputs consume no stream draws.
    if case["size"] == 0 or case["size"] == [0] or (
        isinstance(case["size"], list) and 0 in case["size"]
    ):
        initial = _state_fields(np.random.PCG64(case["seed_u64"]))
        for key, value in initial.items():
            assert case[key] == value, (
                case["label"],
                "zero-size case consumed stream",
                key,
            )

    if case["method"] in ("logistic", "laplace", "triangular"):
        mirrored = _mirror_next_double_method(case)
        assert case["values_hex"] == [_hex_float(v) for v in mirrored], (
            case["label"],
            "raw next_double formula mirror mismatch",
        )


def _verify_multinomial(case: dict) -> None:
    bg = np.random.PCG64(case["seed_u64"])
    rng = np.random.Generator(bg)
    pvals = [_from_hex_float(v) for v in case["pvals_hex"]]
    n = int(case["n"])
    out = rng.multinomial(
        n, np.array(pvals, dtype=np.float64), size=_ext_call_size(case["size"])
    )
    arr = np.asarray(out)
    assert case["output_shape"] == [int(v) for v in arr.shape], (
        case["label"],
        "shape mismatch",
    )
    assert case["values"] == [int(v) for v in arr.reshape(-1)], (
        case["label"],
        "public API value mismatch",
    )
    _assert_state(case, bg)

    # Structural: category counts are nonnegative and each row sums to n.
    flat = np.array(case["values"], dtype=object)
    k = len(pvals)
    rows = flat.reshape(-1, k) if k else flat.reshape(0, 0)
    for row in rows:
        vals = [int(v) for v in row]
        assert all(v >= 0 for v in vals), (case["label"], vals)
        assert sum(vals) == n, (case["label"], vals, n)

    # Independent sequential-binomial mirror using the public binomial API.
    bg2 = np.random.PCG64(case["seed_u64"])
    rng2 = np.random.Generator(bg2)
    size = case["size"]
    if isinstance(size, list):
        samples = 1
        for dim in size:
            samples *= dim
    elif size is None:
        samples = 1
    else:
        samples = int(size)
    mirrored = []
    for _ in range(samples):
        remaining_p = 1.0
        dn = n
        row = [0] * k
        for j in range(k - 1):
            if k == 0:
                break
            val = int(rng2.binomial(dn, pvals[j] / remaining_p))
            row[j] = val
            dn -= val
            if dn <= 0:
                break
            remaining_p -= pvals[j]
        if dn > 0 and k > 0:
            row[k - 1] = dn
        mirrored.extend(row)
    if k > 0:
        assert mirrored == case["values"], (
            case["label"],
            "sequential binomial mirror mismatch",
        )
    _assert_state(case, bg2)

    if size == 0 or size == [0] or (
        isinstance(size, list) and 0 in size
    ) or n == 0:
        initial = _state_fields(np.random.PCG64(case["seed_u64"]))
        for key, value in initial.items():
            assert case[key] == value, (
                case["label"],
                "expected no stream draws",
                key,
            )


def _dirichlet_mirror(seed: int, alpha: list[float], shape: tuple[int, ...]):
    bg = np.random.PCG64(seed)
    rng = np.random.Generator(bg)
    k = len(alpha)
    samples = int(np.prod(shape[:-1], dtype=np.int64)) if shape else 0
    out = np.zeros(shape, dtype=np.float64)
    vals = out.reshape(-1, k) if k > 0 else out.reshape(-1, 0)
    if k > 0 and max(alpha) < 0.1:
        suffix = [0.0] * k
        csum = 0.0
        for j in range(k - 1, -1, -1):
            csum += alpha[j]
            suffix[j] = csum
        if csum > 0:
            for i in range(samples):
                acc = 1.0
                for j in range(k - 1):
                    v = rng.beta(alpha[j], suffix[j + 1])
                    vals[i, j] = acc * v
                    acc *= 1.0 - v
                    if suffix[j + 1] == 0:
                        break
                vals[i, k - 1] = acc
    else:
        for i in range(samples):
            acc = 0.0
            for j in range(k):
                vals[i, j] = rng.standard_gamma(alpha[j])
                acc = acc + vals[i, j]
            invacc = 1.0 / acc if acc != 0.0 else float("inf")
            for j in range(k):
                vals[i, j] = vals[i, j] * invacc
    return out.reshape(-1), bg


def _verify_dirichlet(case: dict) -> None:
    bg = np.random.PCG64(case["seed_u64"])
    rng = np.random.Generator(bg)
    alpha = [_from_hex_float(v) for v in case["alpha_hex"]]
    out = rng.dirichlet(
        np.array(alpha, dtype=np.float64), size=_ext_call_size(case["size"])
    )
    arr = np.asarray(out)
    assert case["output_shape"] == [int(v) for v in arr.shape], (
        case["label"],
        "shape mismatch",
    )
    flat = [float(v) for v in arr.reshape(-1)]
    assert case["values_hex"] == [_hex_float(v) for v in flat], (
        case["label"],
        "public API value mismatch",
    )
    _assert_state(case, bg)

    # Structural row sums (skip remains empty).
    k = len(alpha)
    if k > 0 and arr.size > 0:
        rows = arr.reshape(-1, k)
        all_zero = all(a == 0.0 for a in alpha)
        for row in rows:
            if all_zero:
                assert np.all(row == 0.0), (case["label"], row)
            else:
                assert abs(float(np.sum(row)) - 1.0) < 1e-12, (
                    case["label"],
                    row,
                )

    # Independent algorithm mirror (gamma normalization / stick-breaking).
    shape = tuple(case["output_shape"])
    if not shape:
        shape = (k,)
    if k == 0:
        assert case["values_hex"] == []
        initial = _state_fields(np.random.PCG64(case["seed_u64"]))
        for key, value in initial.items():
            assert case[key] == value, (
                case["label"],
                "empty alpha consumed stream",
                key,
            )
        return
    if 0 in shape:
        initial = _state_fields(np.random.PCG64(case["seed_u64"]))
        for key, value in initial.items():
            assert case[key] == value, (
                case["label"],
                "zero-size dirichlet consumed stream",
                key,
            )
        return
    # Recompute with the exact shape required by NumPy: (samples, k).
    samples = int(np.prod(shape[:-1], dtype=np.int64))
    mirror, bg2 = _dirichlet_mirror(
        case["seed_u64"], alpha, (samples, k)
    )
    assert case["values_hex"] == [_hex_float(float(v)) for v in mirror], (
        case["label"],
        "dirichlet algorithm mirror mismatch",
    )
    _assert_state(case, bg2)

    if all(a == 0.0 for a in alpha):
        initial = _state_fields(np.random.PCG64(case["seed_u64"]))
        for key, value in initial.items():
            assert case[key] == value, (
                case["label"],
                "all-zero alpha consumed stream",
                key,
            )


def _verify_mvn(case: dict) -> None:
    """Verify one multivariate_normal case.

    SVD/eigh eigenvectors (and singular vectors for repeated/zero values) can
    change sign or order across LAPACK builds, which changes individual draws
    even though the covariance, stream consumption, and state are identical.
    Stored SVD/eigh draws are therefore validated structurally, while the
    current public API is checked against a local linalg mirror. Cholesky is
    unique, so its stored draws are checked closely (not bit-exactly across
    libm/BLAS builds). Zero-size/no-draw state preservation and the exact
    PCG64 stream/state check apply to every method.
    """
    bg = np.random.PCG64(case["seed_u64"])
    rng = np.random.Generator(bg)
    mean = np.array(
        [_from_hex_float(v) for v in case["mean_hex"]], dtype=np.float64
    )
    rows, cols = case["cov_shape"]
    cov = np.array(
        [_from_hex_float(v) for v in case["cov_hex"]], dtype=np.float64
    ).reshape(rows, cols)
    method = case["factor_method"]
    out = rng.multivariate_normal(
        mean,
        cov,
        size=_ext_call_size(case["size"]),
        method=method,
    )
    arr = np.asarray(out)
    assert case["output_shape"] == [int(v) for v in arr.shape], (
        case["label"],
        "shape mismatch",
    )
    flat = [float(v) for v in arr.reshape(-1)]
    stored = [_from_hex_float(v) for v in case["values_hex"]]
    expected_len = int(np.prod(case["output_shape"], dtype=np.int64))
    assert len(stored) == expected_len, (
        case["label"],
        "stored values length mismatch",
        len(stored),
        expected_len,
    )
    _assert_state(case, bg)

    # Independent mirror: standard_normal draws + explicit linalg factor.
    bg2 = np.random.PCG64(case["seed_u64"])
    rng2 = np.random.Generator(bg2)
    size = case["size"]
    if size is None:
        shape = []
    elif isinstance(size, list):
        shape = [int(v) for v in size]
    else:
        shape = [int(size)]
    n = mean.shape[0]
    final_shape = shape + [n]
    x = rng2.standard_normal(tuple(final_shape)).reshape(-1, n)
    if method == "svd":
        u, s, _vh = np.linalg.svd(cov)
        factor = u * np.sqrt(s)
    elif method == "eigh":
        s, u = np.linalg.eigh(cov)
        factor = u * np.sqrt(np.abs(s))
    elif method == "cholesky":
        factor = np.linalg.cholesky(cov)
    else:
        raise AssertionError(method)
    mirrored = (mean + x @ factor.T).reshape(tuple(final_shape))
    mirrored_flat = [float(v) for v in mirrored.reshape(-1)]
    _assert_state(case, bg2)

    if method == "cholesky":
        # Cholesky factor is unique: stored draws and both replays should agree
        # closely; preserve exact zeros/infinities while allowing ULP/FMA drift.
        _assert_values_close(
            stored,
            flat,
            label=case["label"],
            what="cholesky public API value mismatch",
        )
        _assert_values_close(
            stored,
            mirrored_flat,
            label=case["label"],
            what="cholesky algorithm mirror mismatch",
        )
        _assert_values_close(
            flat,
            mirrored_flat,
            label=case["label"],
            what="cholesky public/mirror mismatch",
        )
        assert all(math.isfinite(v) for v in flat), (
            case["label"],
            "cholesky non-finite output",
        )
    elif method in ("svd", "eigh"):
        # LAPACK sign/order differences are valid across builds: never compare
        # stored draws element-wise to this build's replay. Validate stored
        # structure/finiteness, then compare current public output to the local
        # independent mirror and check the mirror factor reconstructs cov.
        assert all(math.isfinite(v) for v in stored), (
            case["label"],
            "stored svd/eigh value is non-finite",
        )
        assert all(math.isfinite(v) for v in flat), (
            case["label"],
            "svd/eigh public output is non-finite",
        )
        assert all(math.isfinite(v) for v in mirrored_flat), (
            case["label"],
            "svd/eigh mirror output is non-finite",
        )
        reconstructed = factor @ factor.T
        assert np.allclose(
            reconstructed,
            cov,
            rtol=1e-10,
            atol=1e-10,
        ), (
            case["label"],
            "svd/eigh factor covariance reconstruction mismatch",
        )
        _assert_values_close(
            mirrored_flat,
            flat,
            label=case["label"],
            what="svd/eigh public API vs local mirror mismatch",
        )
    else:
        raise AssertionError(method)

    if size == 0 or size == [0] or (
        isinstance(size, list) and 0 in size
    ):
        initial = _state_fields(np.random.PCG64(case["seed_u64"]))
        for key, value in initial.items():
            assert case[key] == value, (
                case["label"],
                "zero-size mvn consumed stream",
                key,
            )

def main() -> int:
    obj = json.loads(
        (VECTORS_DIR / "extended.json").read_text(encoding="utf-8")
    )
    assert obj["numpy_version"] == np.__version__ == "2.5.5", (
        obj["numpy_version"],
        np.__version__,
    )
    assert obj["schema_version"] == 1
    assert set(obj["cases"]) == {
        "standard_gamma",
        "gamma",
        "beta",
        "chisquare",
        "f",
        "standard_t",
        "lognormal",
        "logistic",
        "weibull",
        "pareto",
        "rayleigh",
        "laplace",
        "triangular",
        "multinomial",
        "dirichlet",
        "multivariate_normal",
    }

    for section, cases in obj["cases"].items():
        labels = set()
        for case in cases:
            assert case["label"] not in labels, ("duplicate label", case["label"])
            labels.add(case["label"])
            assert case["seed_u64"] in SEEDS, (section, case["seed_u64"])
            if section in ("multinomial",):
                _verify_multinomial(case)
            elif section == "dirichlet":
                _verify_dirichlet(case)
            elif section == "multivariate_normal":
                _verify_mvn(case)
            else:
                assert case["method"] == section
                _verify_univariate(case)
        # Coverage metadata must match actual case/value counts.
        info = obj["coverage"][section]
        assert info["cases"] == len(cases), (section, info, len(cases))
        values = sum(
            len(case["values_hex"]) if "values_hex" in case else len(case["values"])
            for case in cases
        )
        assert info["values"] == values, (section, info, values)

    # Error contracts: exact exception class and message, no state reliance.
    for spec in obj["error_cases"]:
        rng = np.random.Generator(np.random.PCG64(0))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _ext_error_call(rng, spec)
        except Exception as exc:  # noqa: BLE001 - compare exact oracle contract
            assert type(exc).__name__ == spec["expected_exception"], (
                spec["label"],
                type(exc).__name__,
                spec["expected_exception"],
            )
            assert str(exc) == spec["expected_message"], (
                spec["label"],
                str(exc),
                spec["expected_message"],
            )
        else:
            raise AssertionError(
                f"expected error for {spec['label']!r} but call succeeded"
            )

    # Human-readable summary must stay in sync with the JSON artifact.
    rendered = render_extended_summary(obj)
    assert (VECTORS_DIR / "EXTENDED.md").read_text(encoding="utf-8") == rendered

    total_cases = sum(len(v) for v in obj["cases"].values())
    total_values = sum(v["values"] for v in obj["coverage"].values())
    print(
        f"extended vectors OK: {len(obj['cases'])} sections, "
        f"{total_cases} cases, {total_values} values, "
        f"{len(obj['error_cases'])} error contracts, NumPy {obj['numpy_version']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
