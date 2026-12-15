#!/usr/bin/env python3
"""Verify vectors/array_semantics.json against the pinned NumPy 2.5.5 oracle.

Checks:
- broadcast_shapes compatible shapes and exact ValueError contracts;
- all ufunc cases (arithmetic/comparison/bitwise/logical/unary, overflow,
  special float values, 0-d/broadcasting/mixed dtypes) by replaying stored
  input arrays and comparing exact serialized results or exception contracts;
- slicing/indexing cases, in-place assignment, view mutation, and exact
  indexing/assignment errors;
- reductions across stored bases/dtypes/axes/keepdims/empty shapes and errors;
- sort/argsort stable/quicksort, unique, concatenate/stack cases;
- ARRAY_SEMANTICS.md is byte-identical to the rendered summary.

Usage (from tools/numpy_oracle with the pinned .venv):
    .venv/bin/python verify_array_semantics.py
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

from generate_semantics import (  # noqa: E402
    decode_array,
    decode_index_items,
    encode_array,
    encode_result,
    render_array_semantics_summary,
)


def _check_result_or_error(record: dict, fn, label: str) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            with np.errstate(all="ignore"):
                value = fn()
        except Exception as exc:  # noqa: BLE001 - compare exact contract
            assert "error" in record, (
                label,
                "expected result but call raised",
                type(exc).__name__,
                str(exc),
            )
            assert record["error"] == {
                "type": type(exc).__name__,
                "message": str(exc),
            }, (label, record["error"], type(exc).__name__, str(exc))
        else:
            assert "result" in record, (
                label,
                "expected error but call succeeded",
                value,
            )
            actual = encode_result(value)
            assert record["result"] == actual, (
                label,
                record["result"],
                actual,
            )


def _verify_broadcast(obj: dict) -> None:
    section = obj["broadcast_shapes"]
    labels = set()
    for case in section["cases"]:
        assert case["label"] not in labels, ("duplicate broadcast label", case["label"])
        labels.add(case["label"])
        shapes = [tuple(s) for s in case["shapes"]]
        actual = list(np.broadcast_shapes(*shapes))
        assert case["result_shape"] == actual, (
            case["label"],
            case["result_shape"],
            actual,
        )
    for case in section["error_cases"]:
        assert case["label"] not in labels, ("duplicate broadcast label", case["label"])
        labels.add(case["label"])
        shapes = [tuple(s) for s in case["shapes"]]
        try:
            np.broadcast_shapes(*shapes)
        except Exception as exc:  # noqa: BLE001
            assert type(exc).__name__ == case["expected_exception"], case
            assert str(exc) == case["expected_message"], (case, str(exc))
        else:
            raise AssertionError(f"expected broadcast error: {case['label']}")


def _verify_ufuncs(obj: dict) -> int:
    cases = obj["ufuncs"]["cases"]
    labels = set()
    errors = 0
    for case in cases:
        assert case["label"] not in labels, ("duplicate ufunc label", case["label"])
        labels.add(case["label"])
        inputs = [decode_array(inp) for inp in case["inputs"]]
        op = case["op"]
        _check_result_or_error(
            case,
            lambda op=op, inputs=inputs: getattr(np, op)(*inputs),
            case["label"],
        )
        if "error" in case:
            errors += 1
    return errors


def _verify_indexing(obj: dict) -> tuple[int, int, int, int]:
    section = obj["indexing"]
    bases = {name: decode_array(enc) for name, enc in section["bases"].items()}
    labels = set()
    index_errors = 0
    for case in section["cases"]:
        assert case["label"] not in labels, ("duplicate index label", case["label"])
        labels.add(case["label"])
        base = bases[case["base"]]
        index = decode_index_items(case["index"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                result = base[index]
            except Exception as exc:  # noqa: BLE001
                assert "error" in case, (case["label"], "unexpected error", exc)
                assert case["error"] == {
                    "type": type(exc).__name__,
                    "message": str(exc),
                }, (case["label"], case["error"], type(exc).__name__, str(exc))
                index_errors += 1
            else:
                assert "result" in case, (
                    case["label"],
                    "expected error but slice succeeded",
                    result,
                )
                assert case["result"] == encode_result(result), (
                    case["label"],
                    case["result"],
                    encode_result(result),
                )
        # Basic shape invariant for ndarray results.
        if "result" in case and case["result"]["kind"] == "ndarray":
            assert case["result"]["shape"] == list(np.shape(base[index])), (
                case["label"],
            )

    for case in section["assignment_cases"]:
        arr = decode_array(case["base"]).copy()
        target = decode_index_items(case["target_index"])
        value = decode_array(case["value"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            arr[target] = value
        assert encode_array(arr) == case["result_base"], (
            case["label"],
            encode_array(arr),
            case["result_base"],
        )

    for case in section["view_assignment_cases"]:
        arr = decode_array(case["base"]).copy()
        view = arr[decode_index_items(case["view_index"])]
        value = decode_array(case["value"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            view[...] = value
        assert encode_array(arr) == case["expected_base"], (
            case["label"],
            "base mutation mismatch",
            encode_array(arr),
            case["expected_base"],
        )
        assert encode_array(view) == case["expected_view"], (
            case["label"],
            "view mismatch",
            encode_array(view),
            case["expected_view"],
        )

    assignment_errors = 0
    for case in section["assignment_error_cases"]:
        arr = decode_array(case["base"]).copy()
        original = arr.copy()
        target = decode_index_items(case["target_index"])
        value = decode_array(case["value"])
        try:
            arr[target] = value
        except Exception as exc:  # noqa: BLE001
            assert type(exc).__name__ == case["expected_exception"], case
            assert str(exc) == case["expected_message"], (case, str(exc))
            assert np.array_equal(arr, original), (
                case["label"],
                "failed assignment mutated base",
            )
            assignment_errors += 1
        else:
            raise AssertionError(
                f"expected assignment error: {case['label']}"
            )

    return (
        index_errors,
        len(section["assignment_cases"]),
        len(section["view_assignment_cases"]),
        assignment_errors,
    )


def _verify_reductions(obj: dict) -> int:
    section = obj["reductions"]
    bases = {name: decode_array(enc) for name, enc in section["bases"].items()}
    labels = set()
    errors = 0
    for case in section["cases"]:
        assert case["label"] not in labels, ("duplicate reduction label", case["label"])
        labels.add(case["label"])
        arr = bases[case["base"]]
        axis = case["axis"]
        if isinstance(axis, list):
            axis = tuple(axis)
        kwargs = {
            "axis": axis,
            "keepdims": case["keepdims"],
        }
        if "dtype" in case:
            kwargs["dtype"] = np.dtype(case["dtype"])
        func = case["func"]
        _check_result_or_error(
            case,
            lambda func=func, arr=arr, kwargs=kwargs: getattr(np, func)(
                arr, **kwargs
            ),
            case["label"],
        )
        if "error" in case:
            errors += 1
    return errors


def _verify_sorting(obj: dict) -> tuple[int, int, int]:
    section = obj["sorting"]
    bases = {name: decode_array(enc) for name, enc in section["bases"].items()}
    labels = set()
    sort_errors = 0
    for case in section["sort_cases"]:
        assert case["label"] not in labels, ("duplicate sort label", case["label"])
        labels.add(case["label"])
        arr = bases[case["base"]]
        func = case["func"]
        _check_result_or_error(
            case,
            lambda func=func, arr=arr, case=case: getattr(np, func)(
                arr, axis=case["axis"], kind=case["kind"]
            ),
            case["label"],
        )
        if "error" in case:
            sort_errors += 1

    unique_bases = {
        name: decode_array(enc)
        for name, enc in section["unique_bases"].items()
    }
    unique_labels = set()
    for case in section["unique_cases"]:
        assert case["label"] not in unique_labels, (
            "duplicate unique label",
            case["label"],
        )
        unique_labels.add(case["label"])
        arr = unique_bases[case["base"]]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                value = np.unique(
                    arr,
                    return_index=case["return_index"],
                    return_inverse=case["return_inverse"],
                    return_counts=case["return_counts"],
                    axis=case["axis"],
                    equal_nan=case["equal_nan"],
                )
            except Exception as exc:  # noqa: BLE001
                assert "error" in case, (case["label"], exc)
                assert case["error"] == {
                    "type": type(exc).__name__,
                    "message": str(exc),
                }, (case["label"], case["error"], type(exc).__name__, str(exc))
                continue
            assert "outputs" in case, (case["label"], "expected error")
            if (
                case["return_index"]
                or case["return_inverse"]
                or case["return_counts"]
            ):
                parts = list(value)
                values = parts.pop(0)
                expected: dict[str, dict] = {
                    "values": encode_array(values)
                }
                if case["return_index"]:
                    expected["index"] = encode_array(parts.pop(0))
                if case["return_inverse"]:
                    expected["inverse"] = encode_array(parts.pop(0))
                if case["return_counts"]:
                    expected["counts"] = encode_array(parts.pop(0))
            else:
                expected = {"values": encode_array(value)}
            assert case["outputs"] == expected, (
                case["label"],
                case["outputs"],
                expected,
            )

    concat_bases = {
        name: decode_array(enc)
        for name, enc in section["concat_bases"].items()
    }
    concat_errors = 0
    concat_labels = set()
    for case in section["concat_stack_cases"]:
        assert case["label"] not in concat_labels, (
            "duplicate concat/stack label",
            case["label"],
        )
        concat_labels.add(case["label"])
        arrs = [concat_bases[name] for name in case["inputs"]]
        op = case["op"]
        _check_result_or_error(
            case,
            lambda op=op, arrs=arrs, case=case: getattr(np, op)(
                arrs, axis=case["axis"]
            ),
            case["label"],
        )
        if "error" in case:
            concat_errors += 1

    return sort_errors, len(section["unique_cases"]), concat_errors


def main() -> int:
    if np.__version__ != "2.5.5":
        print(
            f"FAIL: NumPy 2.5.5 required, found {np.__version__}",
            file=sys.stderr,
        )
        return 1

    obj = json.loads(
        (VECTORS_DIR / "array_semantics.json").read_text(encoding="utf-8")
    )
    assert obj["schema_version"] == 1
    assert obj["numpy_version"] == np.__version__
    assert obj["ufunc_dtypes"] == [
        "bool",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "float32",
        "float64",
    ]

    _verify_broadcast(obj)
    ufunc_errors = _verify_ufuncs(obj)
    (
        index_errors,
        assignment_cases,
        view_cases,
        assignment_errors,
    ) = _verify_indexing(obj)
    reduction_errors = _verify_reductions(obj)
    sort_errors, unique_cases, concat_errors = _verify_sorting(obj)

    # Coverage metadata and documentation sync.
    cov = obj["coverage"]
    assert cov["broadcast_shapes_cases"] == len(obj["broadcast_shapes"]["cases"])
    assert cov["broadcast_shapes_error_cases"] == len(
        obj["broadcast_shapes"]["error_cases"]
    )
    assert cov["ufunc_cases"] == len(obj["ufuncs"]["cases"])
    assert cov["ufunc_error_cases"] == ufunc_errors
    assert cov["indexing_cases"] == len(obj["indexing"]["cases"])
    assert cov["indexing_error_cases"] == index_errors
    assert cov["assignment_cases"] == assignment_cases
    assert cov["view_assignment_cases"] == view_cases
    assert cov["assignment_error_cases"] == assignment_errors
    assert cov["reduction_bases"] == len(obj["reductions"]["bases"])
    assert cov["reduction_cases"] == len(obj["reductions"]["cases"])
    assert cov["reduction_error_cases"] == reduction_errors
    assert cov["sort_bases"] == len(obj["sorting"]["bases"])
    assert cov["sort_cases"] == len(obj["sorting"]["sort_cases"])
    assert cov["sort_error_cases"] == sort_errors
    assert cov["unique_bases"] == len(obj["sorting"]["unique_bases"])
    assert cov["unique_cases"] == unique_cases
    assert cov["concat_bases"] == len(obj["sorting"]["concat_bases"])
    assert cov["concat_stack_cases"] == len(
        obj["sorting"]["concat_stack_cases"]
    )
    assert cov["concat_stack_error_cases"] == concat_errors

    rendered = render_array_semantics_summary(obj)
    assert (
        VECTORS_DIR / "ARRAY_SEMANTICS.md"
    ).read_text(encoding="utf-8") == rendered

    total_errors = (
        cov["broadcast_shapes_error_cases"]
        + ufunc_errors
        + index_errors
        + assignment_errors
        + reduction_errors
        + sort_errors
        + concat_errors
    )
    print(
        f"array_semantics verify OK: {cov['broadcast_shapes_cases']} "
        f"broadcast shapes, {cov['ufunc_cases']} ufunc cases, "
        f"{cov['indexing_cases']} indexing cases, "
        f"{assignment_cases} assignments, {view_cases} view assignments, "
        f"{cov['reduction_cases']} reductions, {cov['sort_cases']} sort cases, "
        f"{unique_cases} unique cases, {cov['concat_stack_cases']} "
        f"concat/stack cases, {total_errors} error contracts, "
        f"NumPy {obj['numpy_version']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
