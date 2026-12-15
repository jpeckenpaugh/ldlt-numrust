#!/usr/bin/env python3
"""Verify vectors/math_functions.json against the pinned NumPy 2.5.5 oracle.

Checks:
- schema/metadata/coverage structure for every unary and binary function;
- special-function availability probes (erf/erfc/gamma/lgamma/np.special are
  absent in NumPy 2.5.5) and np.euler_gamma constant hex;
- per-dtype special-input tables and their presence in unary/binary cases;
- every unary/binary case is replayed through the public NumPy ufunc with
  exact IEEE input bits, checking output dtype, output bit hex (including
  divmod's quotient/remainder pair), and exact captured RuntimeWarning list;
- float_power float32 cases record output_dtype float64;
- MATH_FUNCTIONS.md is byte-identical to the rendered summary.

Usage (from tools/numpy_oracle with the pinned .venv):
    .venv/bin/python verify_math_functions.py
"""

from __future__ import annotations

import json
import struct
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VECTORS_DIR = HERE / "vectors"
sys.path.insert(0, str(HERE))

from generate_vectors import (  # noqa: E402
    MATH_BINARY_FUNCTIONS,
    MATH_SPECIAL_FUNCTION_NAMES,
    MATH_UNARY_FUNCTIONS,
    render_math_functions_summary,
)

EXPECTED_SPECIAL_LABELS = [
    "pos_zero",
    "neg_zero",
    "one",
    "neg_one",
    "half",
    "neg_half",
    "two",
    "ten",
    "tiny_1e-8",
    "large_1e8",
    "subnormal",
    "neg_subnormal",
    "pi",
    "e",
    "pos_inf",
    "neg_inf",
    "nan",
]

EXPECTED_META_KEYS = {
    "category",
    "complexity",
    "domain_caveats",
    "caveats",
    "libm_dependent",
    "eval_class",
    "recommended_max_ulps",
    "output_form",
    "output_names",
    "result_dtype_rule",
}


def _dtype(dtype_name: str):
    if dtype_name == "float64":
        return np.float64
    if dtype_name == "float32":
        return np.float32
    raise AssertionError(f"unknown dtype: {dtype_name!r}")


def _decode_hex(dtype_name: str, text: str):
    assert isinstance(text, str) and text.startswith("0x"), text
    nibbles = 16 if dtype_name == "float64" else 8
    assert len(text) == 2 + nibbles, (dtype_name, text)
    int(text[2:], 16)
    raw = bytes.fromhex(text[2:])
    if dtype_name == "float64":
        value = struct.unpack(">d", raw)[0]
        return np.float64(value)
    value = struct.unpack(">f", raw)[0]
    return np.float32(value)


def _encode_hex(dtype_name: str, value) -> str:
    if dtype_name == "float64":
        raw = struct.pack(">d", float(np.float64(value)))
        return "0x" + raw.hex()
    raw = struct.pack(">f", float(np.float32(value)))
    return "0x" + raw.hex()


def _capture(func, args):
    with np.errstate(all="warn"), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = func(*args)
    warns = [f"{w.category.__name__}: {w.message}" for w in caught]
    return result, warns


def _verify_special_functions(obj: dict) -> None:
    special = obj["special_functions"]
    expected_probes = list(MATH_SPECIAL_FUNCTION_NAMES) + ["special"]
    assert list(special["probes"].keys()) == expected_probes, special["probes"]
    available = []
    for name in expected_probes:
        present = getattr(np, name, None) is not None
        info = special["probes"][name]
        assert info["present"] == present, (name, info, present)
        assert info["python_type"] == (
            type(getattr(np, name)).__name__ if present else None
        ), (name, info)
        if name in MATH_SPECIAL_FUNCTION_NAMES and present:
            available.append(name)
    assert special["available_functions"] == available, special
    special_module_present = getattr(np, "special", None) is not None
    expected_status = (
        "present" if (available or special_module_present)
        else "unavailable_in_numpy_2_5_5"
    )
    assert special["status"] == expected_status, special["status"]
    expected_gamma = (
        _encode_hex("float64", np.euler_gamma)
        if hasattr(np, "euler_gamma")
        else None
    )
    assert special["euler_gamma_hex"] == expected_gamma, special
    assert obj["coverage"]["special_function_cases"] == 0
    assert obj["coverage"]["special_function_available"] == (
        special["status"] == "present"
    )


def _verify_special_inputs(obj: dict) -> None:
    table = obj["special_inputs"]
    assert list(table.keys()) == ["float64", "float32"], table.keys()
    for dtype_name in ("float64", "float32"):
        rows = table[dtype_name]
        assert [r["label"] for r in rows] == EXPECTED_SPECIAL_LABELS, rows
        for row in rows:
            bits = _decode_hex(dtype_name, row["input_hex"])
            assert _encode_hex(dtype_name, bits) == row["input_hex"]
            label = row["label"]
            if label == "subnormal":
                assert np.isfinite(bits) and bits > 0
            elif label == "neg_subnormal":
                assert np.isfinite(bits) and bits < 0
            elif label == "pos_inf":
                assert np.isposinf(bits)
            elif label == "neg_inf":
                assert np.isneginf(bits)
            elif label == "nan":
                assert np.isnan(bits)
            elif label == "pos_zero":
                assert bits == 0 and not np.signbit(bits)
            elif label == "neg_zero":
                assert bits == 0 and np.signbit(bits)
            else:
                assert np.isfinite(bits), (label, bits)


def _verify_unary(obj: dict) -> tuple[int, int]:
    total = 0
    warning_cases = 0
    functions = obj["unary"]
    assert list(functions.keys()) == MATH_UNARY_FUNCTIONS, list(functions.keys())
    for name, entry in functions.items():
        meta = entry["metadata"]
        assert set(meta.keys()) == EXPECTED_META_KEYS, (name, meta.keys())
        assert meta["output_form"] == "single"
        cases = entry["cases"]
        assert cases, name
        special_hex_by_label = {
            row["label"]: row["input_hex"]
            for row in obj["special_inputs"]["float64"]
        }
        special_hex_by_label_f32 = {
            row["label"]: row["input_hex"]
            for row in obj["special_inputs"]["float32"]
        }
        fn = getattr(np, name)
        seen_special_labels = {"float64": set(), "float32": set()}
        for case in cases:
            total += 1
            assert case["function"] == name, case
            assert case["kind"] == "unary", case
            assert case["dtype"] in ("float64", "float32"), case
            assert case["input_kind"] in ("special", "edge", "grid"), case
            dtype_name = case["dtype"]
            x = _decode_hex(dtype_name, case["input_hex"])
            assert _encode_hex(dtype_name, x) == case["input_hex"], case
            if case["input_kind"] == "special":
                special_table = (
                    special_hex_by_label
                    if dtype_name == "float64"
                    else special_hex_by_label_f32
                )
                label = case["input_label"]
                assert label in special_table, (name, label)
                assert case["input_hex"] == special_table[label], (name, case)
                seen_special_labels[dtype_name].add(label)
            result, warns = _capture(fn, (x,))
            out_dtype = str(np.dtype(result.dtype))
            assert case["output_dtype"] == out_dtype, (name, case, out_dtype)
            out_hex = _encode_hex(out_dtype, result)
            assert case["output_hex"] == out_hex, (
                name,
                dtype_name,
                case["input_hex"],
                case["output_hex"],
                out_hex,
            )
            assert case["warnings"] == warns, (
                name,
                dtype_name,
                case["input_hex"],
                case["warnings"],
                warns,
            )
            if warns:
                warning_cases += 1
        for dtype_name in ("float64", "float32"):
            assert seen_special_labels[dtype_name] == set(
                EXPECTED_SPECIAL_LABELS
            ), (name, dtype_name, seen_special_labels[dtype_name])
    return total, warning_cases


def _verify_binary(obj: dict) -> tuple[int, int]:
    total = 0
    warning_cases = 0
    functions = obj["binary"]
    assert list(functions.keys()) == MATH_BINARY_FUNCTIONS, list(functions.keys())
    for name, entry in functions.items():
        meta = entry["metadata"]
        assert set(meta.keys()) == EXPECTED_META_KEYS, (name, meta.keys())
        if name == "divmod":
            assert meta["output_form"] == "pair"
            assert meta["output_names"] == ["quotient", "remainder"]
        else:
            assert meta["output_form"] == "single"
        cases = entry["cases"]
        assert cases, name
        fn = getattr(np, name)
        special_hex = {
            dtype_name: {
                row["input_hex"]
                for row in obj["special_inputs"][dtype_name]
            }
            for dtype_name in ("float64", "float32")
        }
        seen_special_inputs = {"float64": set(), "float32": set()}
        for case in cases:
            total += 1
            assert case["function"] == name, case
            assert case["kind"] == "binary", case
            assert case["dtype"] in ("float64", "float32"), case
            assert case["input_kind"] in ("special", "edge", "grid"), case
            dtype_name = case["dtype"]
            x = _decode_hex(dtype_name, case["input_a_hex"])
            y = _decode_hex(dtype_name, case["input_b_hex"])
            assert _encode_hex(dtype_name, x) == case["input_a_hex"], case
            assert _encode_hex(dtype_name, y) == case["input_b_hex"], case
            if case["input_kind"] == "special":
                for h in (case["input_a_hex"], case["input_b_hex"]):
                    if h in special_hex[dtype_name]:
                        seen_special_inputs[dtype_name].add(h)
            result, warns = _capture(fn, (x, y))
            if name == "divmod":
                assert isinstance(result, tuple) and len(result) == 2, result
                out_dtype = str(np.dtype(result[0].dtype))
                assert str(np.dtype(result[1].dtype)) == out_dtype, result
                assert isinstance(case["output_hex"], list) and len(
                    case["output_hex"]
                ) == 2, case
                out_hex = [
                    _encode_hex(out_dtype, result[0]),
                    _encode_hex(out_dtype, result[1]),
                ]
            else:
                out_dtype = str(np.dtype(result.dtype))
                assert isinstance(case["output_hex"], str), case
                out_hex = _encode_hex(out_dtype, result)
            if name == "float_power" and dtype_name == "float32":
                assert out_dtype == "float64", (case, out_dtype)
            else:
                assert out_dtype == dtype_name, (name, dtype_name, out_dtype)
            assert case["output_dtype"] == out_dtype, (name, case, out_dtype)
            assert case["output_hex"] == out_hex, (
                name,
                dtype_name,
                case["input_a_hex"],
                case["input_b_hex"],
                case["output_hex"],
                out_hex,
            )
            assert case["warnings"] == warns, (
                name,
                dtype_name,
                case["input_a_hex"],
                case["input_b_hex"],
                case["warnings"],
                warns,
            )
            if warns:
                warning_cases += 1
        for dtype_name in ("float64", "float32"):
            assert seen_special_inputs[dtype_name] == special_hex[dtype_name], (
                name,
                dtype_name,
                sorted(special_hex[dtype_name] - seen_special_inputs[dtype_name]),
            )
    return total, warning_cases


def main() -> int:
    if np.__version__ != "2.5.5":
        print(
            f"FAIL: NumPy 2.5.5 required, found {np.__version__}",
            file=sys.stderr,
        )
        return 1

    obj = json.loads(
        (VECTORS_DIR / "math_functions.json").read_text(encoding="utf-8")
    )
    assert obj["schema_version"] == 1
    assert obj["numpy_version"] == np.__version__
    assert obj["encoding"]["input_hex"] and obj["encoding"]["output_hex"]
    assert obj["tolerance_policy"]["exact"]["max_ulps"] == 0
    assert obj["tolerance_policy"]["ulp"]["max_ulps"] == 4

    _verify_special_functions(obj)
    _verify_special_inputs(obj)
    unary_cases, unary_warn = _verify_unary(obj)
    binary_cases, binary_warn = _verify_binary(obj)

    cov = obj["coverage"]
    assert cov["unary_functions"] == len(obj["unary"])
    assert cov["binary_functions"] == len(obj["binary"])
    assert cov["unary_cases"] == unary_cases
    assert cov["binary_cases"] == binary_cases
    assert cov["total_cases"] == unary_cases + binary_cases
    assert cov["float64_cases"] + cov["float32_cases"] == cov["total_cases"]
    assert cov["warning_cases"] == unary_warn + binary_warn
    assert cov["special_function_cases"] == 0

    rendered = render_math_functions_summary(obj)
    actual_md = (VECTORS_DIR / "MATH_FUNCTIONS.md").read_text(encoding="utf-8")
    assert actual_md == rendered, (
        "MATH_FUNCTIONS.md out of sync with render_math_functions_summary()"
    )

    print(
        f"math_functions verify OK: {cov['unary_functions']} unary "
        f"({unary_cases} cases), {cov['binary_functions']} binary "
        f"({binary_cases} cases), {cov['warning_cases']} warning cases, "
        f"{len(obj['special_functions']['available_functions'])} special "
        f"functions available, NumPy {obj['numpy_version']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
