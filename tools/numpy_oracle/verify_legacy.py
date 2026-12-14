#!/usr/bin/env python3
"""Verify vectors/legacy.json against the pinned NumPy 2.5.5 oracle.

Checks:
- Legacy RandomState integer constructor states (full 624-word key, pos,
  has_gauss, cached_gaussian) and exact constructor error contracts,
  including unsupported SeedSequence scanning in NumPy 2.5.5.
- Every method section (randint dtypes/bounds, random/random_sample, rand,
  random_integers, choice, permutation, shuffle, bytes, normal,
  standard_normal, gamma, poisson) reproduces exact outputs and final
  pos/has_gauss/cached_gaussian state through public RandomState APIs.
- Sequential single normal() calls verify has_gauss/cached_gaussian cache
  toggling; mixed sequential calls verify shared-state stream progression.
- Full-key state snapshots reproduce exact `get_state()` tuples, including
  key twisting after 624-word boundary crossing.
- LEGACY.md is byte-identical to render_legacy_summary(json).
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VECTORS_DIR = HERE / "vectors"
sys.path.insert(0, str(HERE))

from generate_vectors import (  # noqa: E402
    _from_hex_float,
    _hex_float,
    render_legacy_summary,
)


def _state_full(rs: np.random.RandomState) -> dict:
    kind, key, pos, has_gauss, cached = rs.get_state()
    assert kind == "MT19937"
    return {
        "bit_generator": kind,
        "key_u32": [int(x) for x in key],
        "pos": int(pos),
        "has_gauss": int(has_gauss),
        "cached_gaussian_hex": _hex_float(float(cached)),
    }


def _state_compact(rs: np.random.RandomState) -> dict:
    kind, _key, pos, has_gauss, cached = rs.get_state()
    assert kind == "MT19937"
    return {
        "pos": int(pos),
        "has_gauss": int(has_gauss),
        "cached_gaussian_hex": _hex_float(float(cached)),
    }


def _apply(rs: np.random.RandomState, method: str, params: dict):
    if method == "randint":
        high = None if params["high"] is None else int(params["high"])
        return rs.randint(
            int(params["low"]),
            high,
            size=params["size"],
            dtype=getattr(np, params["dtype"]),
        )
    if method in ("random", "random_sample"):
        return getattr(rs, method)(size=params["size"])
    if method == "rand":
        shape = params["shape"]
        return rs.rand() if shape is None else rs.rand(*shape)
    if method == "random_integers":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            return rs.random_integers(
                int(params["low"]),
                int(params["high"]),
                size=params["size"],
            )
    if method == "choice":
        if params["a_kind"] == "scalar":
            a = int(params["a"])
        else:
            a = np.array(
                params["a_values"], dtype=getattr(np, params["a_dtype"])
            )
        p = params.get("p_hex")
        if p is not None:
            p = np.array([_from_hex_float(v) for v in p], dtype=np.float64)
        return rs.choice(
            a,
            size=params["size"],
            replace=params["replace"],
            p=p,
        )
    if method == "permutation":
        if "n" in params:
            return rs.permutation(int(params["n"]))
        arr = np.array(
            params["input_values"], dtype=getattr(np, params["input_dtype"])
        )
        if params["input_shape"] is not None:
            arr = arr.reshape(tuple(params["input_shape"]))
        return rs.permutation(arr)
    if method == "shuffle":
        arr = np.array(
            params["input_values"], dtype=getattr(np, params["input_dtype"])
        )
        if params["input_shape"] is not None:
            arr = arr.reshape(tuple(params["input_shape"]))
        ret = rs.shuffle(arr)
        assert ret is None
        return arr
    if method == "bytes":
        return rs.bytes(int(params["length"]))
    if method == "normal":
        return rs.normal(
            _from_hex_float(params["loc_hex"]),
            _from_hex_float(params["scale_hex"]),
            size=params["size"],
        )
    if method == "standard_normal":
        return rs.standard_normal(size=params["size"])
    if method == "gamma":
        return rs.gamma(
            _from_hex_float(params["shape_hex"]),
            _from_hex_float(params["scale_hex"]),
            size=params["size"],
        )
    if method == "poisson":
        return rs.poisson(
            _from_hex_float(params["lam_hex"]), size=params["size"]
        )
    raise AssertionError(f"unknown legacy method {method!r}")


def _serialize(method: str, out) -> dict:
    if method == "bytes":
        return {"output_kind": "bytes", "hex": out.hex()}
    if method in (
        "normal",
        "standard_normal",
        "gamma",
        "random",
        "random_sample",
        "rand",
    ):
        arr = np.asarray(out)
        return {
            "output_kind": "float_hex",
            "output_shape": list(arr.shape),
            "values_hex": [_hex_float(float(v)) for v in arr.reshape(-1)],
        }
    arr = np.asarray(out)
    if method == "poisson" or arr.dtype.kind in ("i", "u"):
        return {
            "output_kind": "integers",
            "output_shape": list(arr.shape),
            "values": [int(v) for v in arr.reshape(-1)],
        }
    if arr.dtype.kind == "f":
        return {
            "output_kind": "float_hex",
            "output_shape": list(arr.shape),
            "values_hex": [_hex_float(float(v)) for v in arr.reshape(-1)],
        }
    raise AssertionError((method, arr.dtype))


def _verify_case(case: dict) -> None:
    rs = np.random.RandomState(case["seed_u32"])
    method = case["method"]
    params = case["params"]
    out = _apply(rs, method, params)
    payload = _serialize(method, out)
    for key, val in payload.items():
        assert case[key] == val, (
            case["label"],
            key,
            case[key],
            val,
        )
    if method == "shuffle":
        assert case["input_before"] == params["input_values"], case["label"]
    assert case["final_state"] == _state_compact(rs), (
        case["label"],
        "final state mismatch",
        case["final_state"],
        _state_compact(rs),
    )


def main() -> int:
    obj = json.loads(
        (VECTORS_DIR / "legacy.json").read_text(encoding="utf-8")
    )
    assert obj["numpy_version"] == np.__version__ == "2.5.5", (
        obj["numpy_version"],
        np.__version__,
    )
    assert obj["schema_version"] == 1

    # Constructor accepted seeds and full states.
    for rec in obj["constructors"]["accepted"]:
        rs = np.random.RandomState(rec["seed_u32"])
        assert _state_full(rs) == rec["state"], (
            rec["label"],
            "constructor state mismatch",
        )

    # Constructor error contracts.
    error_args = {
        "int_big": lambda s: int(s),
        "negative_int": lambda s: int(s),
        "float": lambda s: float(s),
        "string": lambda s: "42",
        "empty_sequence": lambda s: [],
        "uint64_ndarray": lambda s: np.array([1, 2, 3], dtype=np.uint64),
        "seed_sequence": lambda s: np.random.SeedSequence(42),
    }
    for spec in obj["constructors"]["error_cases"]:
        kind = spec["seed_kind"]
        arg = error_args[kind](spec["seed_value_repr"])
        try:
            np.random.RandomState(arg)
        except Exception as exc:  # noqa: BLE001 - exact oracle contract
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
            raise AssertionError(f"expected error for {spec['label']}")

    expected_sections = {
        "randint",
        "random",
        "rand",
        "random_integers",
        "choice",
        "permutation",
        "shuffle",
        "bytes",
        "normal",
        "standard_normal",
        "gamma",
        "poisson",
    }
    assert set(obj["cases"]) == expected_sections
    for section, cases in obj["cases"].items():
        labels = set()
        for case in cases:
            assert case["label"] not in labels, (section, case["label"])
            labels.add(case["label"])
            if section == "random":
                assert case["method"] in ("random", "random_sample")
            else:
                assert case["method"] == section
            _verify_case(case)
        info = obj["coverage"][section]
        assert info["cases"] == len(cases), (section, info, len(cases))

    # Sequential normal cache behavior.
    for seq in obj["sequential"]["normal_cache"]:
        rs = np.random.RandomState(seq["seed_u32"])
        for i, call in enumerate(seq["calls"]):
            val = rs.normal()
            assert call["index"] == i
            assert call["value_hex"] == _hex_float(float(val)), (
                seq["label"],
                i,
                "normal value mismatch",
            )
            assert call["state"] == _state_compact(rs), (
                seq["label"],
                i,
                "normal cache state mismatch",
            )
        assert seq["final_state"] == _state_compact(rs)

    # Mixed sequential calls sharing one RandomState.
    for seq in obj["sequential"]["mixed"]:
        rs = np.random.RandomState(seq["seed_u32"])
        for call in seq["calls"]:
            out = _apply(rs, call["method"], call["params"])
            payload = _serialize(call["method"], out)
            for key, val in payload.items():
                assert call[key] == val, (
                    seq["label"],
                    call["label"],
                    key,
                    call[key],
                    val,
                )
            assert call["final_state"] == _state_compact(rs), (
                seq["label"],
                call["label"],
                "mixed sequential state mismatch",
            )
        assert seq["final_state"] == _state_compact(rs)

    # Full-state snapshots (including key twist).
    for snap in obj["state_snapshots"]:
        rs = np.random.RandomState(snap["seed_u32"])
        for call in snap["calls"]:
            _apply(rs, call["method"], call["params"])
        assert _state_full(rs) == snap["final_state"], (
            snap["label"],
            "full state snapshot mismatch",
        )

    # Alias/equivalence checks asserted by the generator.
    for seed in (0, 1, 42, 1234):
        assert np.array_equal(
            np.random.RandomState(seed).random(size=5),
            np.random.RandomState(seed).random_sample(size=5),
        )
        assert np.array_equal(
            np.random.RandomState(seed).normal(size=5),
            np.random.RandomState(seed).standard_normal(size=5),
        )

    cov = obj["coverage"]
    assert cov["sequential_normal_cache"]["sequences"] == len(
        obj["sequential"]["normal_cache"]
    )
    assert cov["sequential_mixed"]["sequences"] == len(
        obj["sequential"]["mixed"]
    )
    assert cov["state_snapshots"] == len(obj["state_snapshots"])
    assert cov["constructor_error_cases"] == len(
        obj["constructors"]["error_cases"]
    )

    rendered = render_legacy_summary(obj)
    assert (VECTORS_DIR / "LEGACY.md").read_text(
        encoding="utf-8"
    ) == rendered

    total_cases = sum(len(v) for v in obj["cases"].values())
    print(
        "legacy RandomState vectors OK: "
        f"{len(obj['cases'])} method sections, {total_cases} cases, "
        f"{len(obj['state_snapshots'])} full-state snapshots, "
        f"{len(obj['constructors']['error_cases'])} constructor errors, "
        f"NumPy {obj['numpy_version']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
