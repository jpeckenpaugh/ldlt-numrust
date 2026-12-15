#!/usr/bin/env python3
"""Verify vectors/promotion.json against the pinned NumPy 2.5.5 oracle.

Checks:
- exhaustive strong-dtype ``np.result_type`` pair/triple matrices;
- NEP 50 weak Python scalar result types and array+Python scalar arithmetic
  results/errors/warnings;
- NumPy scalar arithmetic promotion matrices (scalar vs array) and curated
  overflow/out-of-range/warning/error contracts;
- scalar constructor error/value contracts;
- ``np.can_cast`` matrices for safe/same_kind/unsafe/no and astype conversion
  values/warnings for every ordered dtype pair;
- ``iinfo``/``finfo`` bounds tables (float hex exactness);
- PROMOTION.md is byte-identical to the rendered summary.

Usage (from tools/numpy_oracle with the pinned .venv):
    .venv/bin/python verify_promotion.py
"""

from __future__ import annotations

import itertools
import json
import operator
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VECTORS_DIR = HERE / "vectors"
sys.path.insert(0, str(HERE))

from generate_semantics import (  # noqa: E402
    _decode_operand,
    decode_array,
    decode_python_scalar,
    decode_scalar,
    encode_array,
    encode_result,
    encode_scalar,
    encode_warnings,
    render_promotion_summary,
)

OP_MAP = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
    "//": operator.floordiv,
    "%": operator.mod,
    "**": operator.pow,
}


def run(fn, *, capture_warnings=False, suppress_numpy_errors=False):
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        try:
            if suppress_numpy_errors:
                with np.errstate(all="ignore"):
                    value = fn()
            else:
                value = fn()
        except Exception as exc:  # noqa: BLE001 - compare exact contract
            return (
                {"error": {"type": type(exc).__name__, "message": str(exc)}},
                encode_warnings(ws) if capture_warnings else [],
            )
    return (
        {"result": encode_result(value)},
        encode_warnings(ws) if capture_warnings else [],
    )


def _check_result_or_error(record: dict, expected: dict, label: str) -> None:
    if "error" in record:
        assert "error" in expected, (label, "stored error but call succeeded")
        assert record["error"] == expected["error"], (
            label,
            record["error"],
            expected["error"],
        )
    else:
        assert "result" in expected, (label, "stored result but call failed", expected)
        assert record["result"] == expected["result"], (
            label,
            record["result"],
            expected["result"],
        )


def main() -> int:
    if np.__version__ != "2.5.5":
        print(
            f"FAIL: NumPy 2.5.5 required, found {np.__version__}",
            file=sys.stderr,
        )
        return 1

    obj = json.loads(
        (VECTORS_DIR / "promotion.json").read_text(encoding="utf-8")
    )
    assert obj["schema_version"] == 1
    assert obj["numpy_version"] == np.__version__
    dtypes = obj["dtypes"]
    assert dtypes == [
        "bool",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "float16",
        "float32",
        "float64",
        "complex64",
        "complex128",
    ]
    noncomplex = dtypes[:12]

    # Strong dtype result_type pairs/triples (exhaustive ordered).
    pairs = obj["result_type"]["pairs"]
    assert len(pairs) == len(dtypes) ** 2
    seen = set()
    for rec in pairs:
        key = (rec["a"], rec["b"])
        assert key not in seen, ("duplicate pair", key)
        seen.add(key)
        expected = np.result_type(np.dtype(rec["a"]), np.dtype(rec["b"])).name
        assert rec["result"] == expected, (key, rec["result"], expected)
    assert seen == set(itertools.product(dtypes, dtypes))

    triples = obj["result_type"]["triples"]
    assert len(triples) == len(dtypes) ** 3
    seen = set()
    for rec in triples:
        key = (rec["a"], rec["b"], rec["c"])
        assert key not in seen, ("duplicate triple", key)
        seen.add(key)
        expected = np.result_type(
            np.dtype(rec["a"]), np.dtype(rec["b"]), np.dtype(rec["c"])
        ).name
        assert rec["result"] == expected, (key, rec["result"], expected)
    assert seen == set(itertools.product(dtypes, dtypes, dtypes))

    # NEP 50 weak scalar result_type table.
    for rec in obj["nep50"]["dtype_python_scalar_result_type"]:
        value = decode_python_scalar(rec["python_scalar"])
        try:
            result = np.result_type(np.dtype(rec["dtype"]), value)
        except Exception as exc:  # noqa: BLE001
            assert "error" in rec, (rec["dtype"], rec["python_scalar"])
            assert rec["error"] == {
                "type": type(exc).__name__,
                "message": str(exc),
            }
        else:
            assert "error" not in rec, (rec["dtype"], rec["python_scalar"])
            assert rec["result_dtype"] == result.name, (
                rec["dtype"],
                rec["python_scalar"],
                rec["result_dtype"],
                result.name,
            )

    # Array + Python scalar add cases.
    for rec in obj["nep50"]["array_python_scalar_add"]:
        arr = decode_array(rec["array"])
        scalar = decode_python_scalar(rec["scalar"])
        expected, ws = run(
            lambda a=arr, s=scalar: np.add(a, s),
            capture_warnings=True,
        )
        _check_result_or_error(rec, expected, rec["label"])
        assert rec["warnings"] == ws, (rec["label"], rec["warnings"], ws)

    # NumPy scalar-scalar add matrix and array-array add matrix.
    for rec in obj["nep50"]["scalar_dtype_add_matrix"]:
        a = np.dtype(rec["a"]).type(True if rec["a"] == "bool" else 1)
        b = np.dtype(rec["b"]).type(True if rec["b"] == "bool" else 1)
        expected, ws = run(
            lambda x=a, y=b: x + y,
            capture_warnings=True,
        )
        _check_result_or_error(rec, expected, (rec["a"], rec["b"]))
        assert rec["warnings"] == ws, (rec["a"], rec["b"], rec["warnings"], ws)

    for rec in obj["nep50"]["array_dtype_add_matrix"]:
        av = [True, False] if rec["a"] == "bool" else [1, 2]
        bv = [True, False] if rec["b"] == "bool" else [1, 2]
        a = np.array(av, dtype=np.dtype(rec["a"]))
        b = np.array(bv, dtype=np.dtype(rec["b"]))
        expected, _ = run(
            lambda x=a, y=b: np.add(x, y),
            suppress_numpy_errors=True,
        )
        _check_result_or_error(rec, expected, (rec["a"], rec["b"]))

    # Curated scalar expressions with warnings/errors.
    for rec in obj["nep50"]["scalar_expressions"]:
        left = _decode_operand(rec["left"])
        right = _decode_operand(rec["right"])
        op = OP_MAP[rec["op"]]
        expected, ws = run(
            lambda l=left, r=right, o=op: o(l, r),
            capture_warnings=True,
        )
        _check_result_or_error(rec, expected, rec["label"])
        assert rec["warnings"] == ws, (rec["label"], rec["warnings"], ws)

    # Scalar constructor errors/value contracts.
    for rec in obj["nep50"]["scalar_constructor_errors"]:
        value = _decode_operand(rec["input"])
        dt = np.dtype(rec["dtype"])
        try:
            dt.type(value)
        except Exception as exc:  # noqa: BLE001
            assert type(exc).__name__ == rec["expected_exception"], rec
            assert str(exc) == rec["expected_message"], (rec, str(exc))
        else:
            raise AssertionError(f"expected constructor error: {rec['label']}")

    for rec in obj["nep50"]["scalar_constructor_values"]:
        value = decode_python_scalar(rec["input"])
        dt = np.dtype(rec["dtype"])
        result = dt.type(value)
        assert rec["result"] == encode_scalar(result, rec["dtype"]), rec

    # min_scalar_type table.
    for rec in obj["min_scalar_type"]:
        value = _decode_operand(rec["input"])
        expected = np.min_scalar_type(value).name
        assert rec["result_dtype"] == expected, (
            rec["label"],
            rec["input"],
            rec["result_dtype"],
            expected,
        )

    # can_cast matrix.
    can_cast = obj["casting"]["can_cast"]
    assert len(can_cast) == len(dtypes) ** 2
    seen = set()
    for rec in can_cast:
        key = (rec["from"], rec["to"])
        assert key not in seen, ("duplicate can_cast pair", key)
        seen.add(key)
        for mode in ("safe", "same_kind", "unsafe", "no"):
            expected = bool(
                np.can_cast(
                    np.dtype(rec["from"]),
                    np.dtype(rec["to"]),
                    casting=mode,
                )
            )
            assert rec[mode] is expected, (key, mode, rec[mode], expected)
    assert seen == set(itertools.product(dtypes, dtypes))

    # astype conversion values/warnings.
    astype = obj["casting"]["astype"]
    assert len(astype) == len(dtypes) ** 2
    seen = set()
    for rec in astype:
        key = (rec["from"], rec["to"])
        assert key not in seen, ("duplicate astype pair", key)
        seen.add(key)
        from_dt = np.dtype(rec["from"])
        to_dt = np.dtype(rec["to"])
        src_vals = [decode_scalar(v, rec["from"]) for v in rec["inputs"]]
        src = np.array(src_vals, dtype=from_dt)
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            converted = src.astype(to_dt)
        assert rec["warnings"] == encode_warnings(ws), (
            key,
            rec["warnings"],
            encode_warnings(ws),
        )
        actual_outputs = [
            encode_scalar(v, rec["to"]) for v in converted.reshape(-1)
        ]
        assert rec["outputs"] == actual_outputs, (
            key,
            rec["outputs"],
            actual_outputs,
        )
    assert seen == set(itertools.product(dtypes, dtypes))

    # Bounds tables.
    bounds = obj["bounds"]
    assert set(bounds) == set(dtypes)
    for dtype_name in dtypes:
        rec = bounds[dtype_name]
        dt = np.dtype(dtype_name)
        if dtype_name == "bool":
            assert rec["kind"] == "bool"
            assert rec["min"] is False and rec["max"] is True
            assert rec["bits"] == 1
        elif dtype_name.startswith("int") or dtype_name.startswith("uint"):
            info = np.iinfo(dt)
            assert rec == {
                "kind": "integer",
                "bits": int(info.bits),
                "min": int(info.min),
                "max": int(info.max),
            }, (dtype_name, rec)
        else:
            fi = np.finfo(dt)
            expected_kind = (
                "float" if dtype_name in ("float16", "float32", "float64")
                else "complex"
            )
            assert rec["kind"] == expected_kind
            if expected_kind == "complex":
                component = "float32" if dtype_name == "complex64" else "float64"
                assert rec["component_dtype"] == component
            for field in [
                "min",
                "max",
                "eps",
                "epsneg",
                "tiny",
                "smallest_normal",
                "smallest_subnormal",
                "resolution",
            ]:
                assert rec[f"{field}_hex"] == float(getattr(fi, field)).hex(), (
                    dtype_name,
                    field,
                )
            for field in [
                "bits",
                "iexp",
                "machep",
                "maxexp",
                "minexp",
                "negep",
                "nmant",
                "precision",
            ]:
                assert rec[field] == int(getattr(fi, field)), (
                    dtype_name,
                    field,
                )

    # Coverage metadata and documentation sync.
    cov = obj["coverage"]
    assert cov["result_type_pairs"] == len(pairs)
    assert cov["result_type_triples"] == len(triples)
    assert cov["weak_scalar_result_type"] == len(
        obj["nep50"]["dtype_python_scalar_result_type"]
    )
    assert cov["array_python_scalar_add"] == len(
        obj["nep50"]["array_python_scalar_add"]
    )
    assert cov["scalar_dtype_add_matrix"] == len(
        obj["nep50"]["scalar_dtype_add_matrix"]
    )
    assert cov["array_dtype_add_matrix"] == len(
        obj["nep50"]["array_dtype_add_matrix"]
    )
    assert cov["scalar_expressions"] == len(obj["nep50"]["scalar_expressions"])
    assert cov["scalar_constructor_errors"] == len(
        obj["nep50"]["scalar_constructor_errors"]
    )
    assert cov["scalar_constructor_values"] == len(
        obj["nep50"]["scalar_constructor_values"]
    )
    assert cov["min_scalar_type"] == len(obj["min_scalar_type"])
    assert cov["can_cast_pairs"] == len(can_cast)
    assert cov["can_cast_checks"] == len(can_cast) * 4
    assert cov["astype_dtype_pairs"] == len(astype)
    assert cov["astype_value_casts"] == sum(len(c["inputs"]) for c in astype)
    assert cov["bounds_entries"] == len(bounds)
    rendered = render_promotion_summary(obj)
    assert (VECTORS_DIR / "PROMOTION.md").read_text(encoding="utf-8") == rendered

    print(
        f"promotion vectors OK: {len(pairs)} pairs, {len(triples)} triples, "
        f"{cov['weak_scalar_result_type']} weak-scalar result types, "
        f"{cov['scalar_expressions']} scalar expressions, "
        f"{cov['min_scalar_type']} min_scalar_type cases, "
        f"{cov['can_cast_checks']} can_cast checks, "
        f"{cov['astype_value_casts']} astype conversions, "
        f"{cov['bounds_entries']} bounds tables, NumPy {obj['numpy_version']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
