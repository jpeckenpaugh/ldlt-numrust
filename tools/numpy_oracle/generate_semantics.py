#!/usr/bin/env python3
"""Generate NumPy 2.5.5 oracle vectors for Phase 3 core array semantics.

This module produces two vector families, invoked from ``generate_vectors.py``:

* ``vectors/promotion.json`` (+ ``PROMOTION.md``): dtype promotion matrices
  (``np.result_type`` pairs/triples), NEP 50 weak-scalar promotion and scalar
  arithmetic overflow/error contracts, casting matrices (``np.can_cast`` and
  representative ``astype`` conversions), and ``iinfo``/``finfo`` bounds.
* ``vectors/array_semantics.json`` (+ ``ARRAY_SEMANTICS.md``): broadcast
  shape matching, ufunc arithmetic/comparison/bitwise/logical semantics over
  small arrays, basic slicing/indexing and assignment, reductions, sorting,
  unique, and concatenate/stack basics.

All data is deterministic and derived solely from the pinned Python/NumPy
environment. Float values are stored as exact Python ``float.hex()`` strings
(float16/float32 values widened exactly to double hex), including
``nan``/``inf``/``-inf``.
"""

from __future__ import annotations

import itertools
import operator
import warnings
from typing import Any

import numpy as np

ALL_DTYPES = [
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

NONCOMPLEX_DTYPES = ALL_DTYPES[:12]

UFUNC_DTYPES = [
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

INTEGER_DTYPES = [
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
]

SIGNED_DTYPES = ["int8", "int16", "int32", "int64"]
UNSIGNED_DTYPES = ["uint8", "uint16", "uint32", "uint64"]
FLOAT_DTYPES = ["float16", "float32", "float64"]


def np_dtype(name: str) -> np.dtype:
    return np.dtype(name)


def parse_float_hex(value: str) -> float:
    if value == "nan":
        return float("nan")
    if value == "inf":
        return float("inf")
    if value == "-inf":
        return float("-inf")
    return float.fromhex(value)


def encode_scalar(value: Any, dtype_name: str) -> Any:
    if dtype_name == "bool":
        return bool(value)
    if dtype_name.startswith("int") or dtype_name.startswith("uint"):
        return int(value)
    if dtype_name in ("float16", "float32", "float64"):
        return float(value).hex()
    if dtype_name in ("complex64", "complex128"):
        c = complex(value)
        return [float(c.real).hex(), float(c.imag).hex()]
    raise ValueError(f"unsupported dtype: {dtype_name}")


def decode_scalar(encoded: Any, dtype_name: str) -> Any:
    dt = np_dtype(dtype_name)
    if dtype_name == "bool":
        return np.bool_(bool(encoded))
    if dtype_name.startswith("int") or dtype_name.startswith("uint"):
        return dt.type(int(encoded))
    if dtype_name in ("float16", "float32", "float64"):
        return dt.type(parse_float_hex(encoded))
    if dtype_name in ("complex64", "complex128"):
        re, im = encoded
        return dt.type(complex(parse_float_hex(re), parse_float_hex(im)))
    raise ValueError(f"unsupported dtype: {dtype_name}")


def encode_python_scalar(value: Any) -> dict:
    if isinstance(value, (bool, np.bool_)):
        return {"kind": "bool", "value": bool(value)}
    if isinstance(value, (int, np.integer)):
        return {"kind": "int", "value": str(int(value))}
    if isinstance(value, (float, np.floating)):
        return {"kind": "float", "value_hex": float(value).hex()}
    if isinstance(value, (complex, np.complexfloating)):
        c = complex(value)
        return {
            "kind": "complex",
            "value_hex": [float(c.real).hex(), float(c.imag).hex()],
        }
    raise TypeError(f"unsupported Python scalar: {value!r}")


def decode_python_scalar(encoded: dict) -> Any:
    kind = encoded["kind"]
    if kind == "bool":
        return bool(encoded["value"])
    if kind == "int":
        return int(encoded["value"])
    if kind == "float":
        return parse_float_hex(encoded["value_hex"])
    if kind == "complex":
        re, im = encoded["value_hex"]
        return complex(parse_float_hex(re), parse_float_hex(im))
    raise ValueError(f"unsupported scalar kind: {kind!r}")


def encode_array(arr: Any) -> dict:
    a = np.asarray(arr)
    name = a.dtype.name
    flat = a.reshape(-1)
    return {
        "dtype": name,
        "shape": list(a.shape),
        "values": [encode_scalar(v, name) for v in flat],
    }


def decode_array(encoded: dict) -> np.ndarray:
    dtype_name = encoded["dtype"]
    values = [decode_scalar(v, dtype_name) for v in encoded["values"]]
    return np.array(values, dtype=np_dtype(dtype_name)).reshape(
        tuple(encoded["shape"])
    )


def encode_result(result: Any) -> dict:
    if isinstance(result, np.ndarray):
        out = {"kind": "ndarray"}
        out.update(encode_array(result))
        return out
    out = {"kind": "scalar"}
    out.update(encode_array(result))
    return out


def encode_warnings(ws: list[warnings.WarningMessage]) -> list[dict]:
    return [
        {"category": type(w.message).__name__, "message": str(w.message)}
        for w in ws
    ]


def run_capture(
    fn,
    *,
    capture_warnings: bool = False,
    suppress_numpy_errors: bool = False,
) -> tuple[dict, list[warnings.WarningMessage]]:
    """Run ``fn`` and return a result-or-error dict plus recorded warnings."""
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        try:
            if suppress_numpy_errors:
                with np.errstate(all="ignore"):
                    value = fn()
            else:
                value = fn()
        except Exception as exc:  # noqa: BLE001 - record exact NumPy contract
            record = {
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                }
            }
            return record, ws if capture_warnings else []
    return {"result": value}, ws if capture_warnings else []


# ---------------------------------------------------------------------------
# A. Promotion and casting vectors
# ---------------------------------------------------------------------------


def _encode_operand_numpy_scalar(dtype_name: str, value: Any) -> dict:
    dt = np_dtype(dtype_name)
    scalar = dt.type(value)
    return {
        "kind": "numpy_scalar",
        "dtype": dtype_name,
        "value": encode_scalar(scalar, dtype_name),
    }


def _decode_operand(operand: dict) -> Any:
    kind = operand["kind"]
    if kind == "numpy_scalar":
        return decode_scalar(operand["value"], operand["dtype"])
    return decode_python_scalar(operand)


PYTHON_SCALAR_SPECS = [
    ("bool_true", True),
    ("bool_false", False),
    ("int_0", 0),
    ("int_1", 1),
    ("int_127", 127),
    ("int_128", 128),
    ("int_255", 255),
    ("int_256", 256),
    ("int_neg1", -1),
    ("int_neg128", -128),
    ("int_neg129", -129),
    ("int_i64max", (1 << 63) - 1),
    ("int_i64max_plus1", 1 << 63),
    ("int_u64max", (1 << 64) - 1),
    ("float_0", 0.0),
    ("float_1_5", 1.5),
    ("float_neg2_5", -2.5),
    ("float_1e300", 1e300),
]

ARRAY_SCALAR_ADD_SPECS = [
    ("bool_true", True),
    ("int_1", 1),
    ("int_127", 127),
    ("int_128", 128),
    ("int_neg1", -1),
    ("int_1000", 1000),
    ("float_1_5", 1.5),
    ("float_1e300", 1e300),
]


def _array_operand(dtype_name: str, values: list[Any], shape: list[int] | None = None) -> np.ndarray:
    arr = np.array(values, dtype=np_dtype(dtype_name))
    if shape is not None:
        arr = arr.reshape(tuple(shape))
    return arr


def _source_values_for_astype() -> dict[str, list[Any]]:
    nan = float("nan")
    inf = float("inf")
    return {
        "bool": [False, True],
        "int8": [-128, -1, 0, 1, 127],
        "int16": [-32768, -1, 0, 1, 32767],
        "int32": [-2147483648, -1, 0, 1, 2147483647],
        "int64": [-(1 << 63), -1, 0, 1, (1 << 63) - 1],
        "uint8": [0, 1, 127, 128, 255],
        "uint16": [0, 1, 255, 256, 65535],
        "uint32": [0, 1, 1 << 31, (1 << 32) - 1],
        "uint64": [0, 1, 1 << 63, (1 << 64) - 1],
        "float16": [0.0, -0.0, 1.5, -2.5, 65504.0, inf, -inf, nan],
        "float32": [
            0.0, -0.0, 0.9, -0.9, 1.5, -1.5, 127.9, 128.0,
            255.9, 300.0, 1e10, -1e10, nan, inf, -inf,
        ],
        "float64": [
            0.0, -0.0, 0.9, -0.9, 1.5, -1.5, 127.9, 128.0,
            255.9, 300.0, 1e10, -1e10, nan, inf, -inf,
        ],
        "complex64": [0j, 1 + 2j, -1.5 + 0.25j, 3.5 - 4.25j],
        "complex128": [0j, 1 + 2j, -1.5 + 0.25j, 1e20 + 1e20j],
    }


def _encode_bounds_entry(dtype_name: str) -> dict:
    dt = np_dtype(dtype_name)
    if dtype_name == "bool":
        return {
            "kind": "bool",
            "bits": 1,
            "min": False,
            "max": True,
            "note": "np.iinfo(np.bool_) is unsupported in NumPy 2.5.5; bounds are False/True",
        }
    if dtype_name.startswith("int") or dtype_name.startswith("uint"):
        info = np.iinfo(dt)
        return {
            "kind": "integer",
            "bits": int(info.bits),
            "min": int(info.min),
            "max": int(info.max),
        }
    if dtype_name in ("float16", "float32", "float64"):
        fi = np.finfo(dt)
        return {
            "kind": "float",
            "bits": int(fi.bits),
            "min_hex": float(fi.min).hex(),
            "max_hex": float(fi.max).hex(),
            "eps_hex": float(fi.eps).hex(),
            "epsneg_hex": float(fi.epsneg).hex(),
            "tiny_hex": float(fi.tiny).hex(),
            "smallest_normal_hex": float(fi.smallest_normal).hex(),
            "smallest_subnormal_hex": float(fi.smallest_subnormal).hex(),
            "resolution_hex": float(fi.resolution).hex(),
            "iexp": int(fi.iexp),
            "machep": int(fi.machep),
            "maxexp": int(fi.maxexp),
            "minexp": int(fi.minexp),
            "negep": int(fi.negep),
            "nmant": int(fi.nmant),
            "precision": int(fi.precision),
        }
    if dtype_name in ("complex64", "complex128"):
        component = "float32" if dtype_name == "complex64" else "float64"
        fi = np.finfo(dt)  # NumPy returns the component float finfo.
        return {
            "kind": "complex",
            "component_dtype": component,
            "bits": int(fi.bits),
            "min_hex": float(fi.min).hex(),
            "max_hex": float(fi.max).hex(),
            "eps_hex": float(fi.eps).hex(),
            "epsneg_hex": float(fi.epsneg).hex(),
            "tiny_hex": float(fi.tiny).hex(),
            "smallest_normal_hex": float(fi.smallest_normal).hex(),
            "smallest_subnormal_hex": float(fi.smallest_subnormal).hex(),
            "resolution_hex": float(fi.resolution).hex(),
            "iexp": int(fi.iexp),
            "machep": int(fi.machep),
            "maxexp": int(fi.maxexp),
            "minexp": int(fi.minexp),
            "negep": int(fi.negep),
            "nmant": int(fi.nmant),
            "precision": int(fi.precision),
        }
    raise ValueError(f"unsupported dtype: {dtype_name}")


def gen_promotion_vectors() -> tuple[dict, dict]:
    # Exhaustive ordered pairs and triples of dtype objects (strong dtypes).
    pairs = []
    for a, b in itertools.product(ALL_DTYPES, ALL_DTYPES):
        pairs.append(
            {
                "a": a,
                "b": b,
                "result": np.result_type(np_dtype(a), np_dtype(b)).name,
            }
        )

    triples = []
    for a, b, c in itertools.product(ALL_DTYPES, ALL_DTYPES, ALL_DTYPES):
        triples.append(
            {
                "a": a,
                "b": b,
                "c": c,
                "result": np.result_type(
                    np_dtype(a), np_dtype(b), np_dtype(c)
                ).name,
            }
        )

    weak_result_type = []
    for dtype_name in ALL_DTYPES:
        for label, value in PYTHON_SCALAR_SPECS:
            record = {
                "dtype": dtype_name,
                "python_scalar_label": label,
                "python_scalar": encode_python_scalar(value),
            }
            try:
                result = np.result_type(np_dtype(dtype_name), value)
            except Exception as exc:  # noqa: BLE001 - record contract
                record["error"] = {
                    "type": type(exc).__name__,
                    "message": str(exc),
                }
            else:
                record["result_dtype"] = result.name
            weak_result_type.append(record)

    array_scalar_add = []
    for dtype_name in NONCOMPLEX_DTYPES:
        base_values = [True, False] if dtype_name == "bool" else [1, 2]
        base_arr = _array_operand(dtype_name, base_values)
        for label, value in ARRAY_SCALAR_ADD_SPECS:
            record = {
                "label": f"{dtype_name}_plus_{label}",
                "array": encode_array(base_arr),
                "scalar": encode_python_scalar(value),
            }
            res, ws = run_capture(
                lambda arr=base_arr, val=value: np.add(arr, val),
                capture_warnings=True,
            )
            if "result" in res:
                record["result"] = encode_result(res["result"])
            else:
                record["error"] = res["error"]
            record["warnings"] = encode_warnings(ws)
            array_scalar_add.append(record)

    scalar_dtype_add = []
    for a, b in itertools.product(NONCOMPLEX_DTYPES, NONCOMPLEX_DTYPES):
        left = _encode_operand_numpy_scalar(a, True if a == "bool" else 1)
        right = _encode_operand_numpy_scalar(b, True if b == "bool" else 1)
        record = {"a": a, "b": b}
        res, ws = run_capture(
            lambda l=left, r=right: _decode_operand(l) + _decode_operand(r),
            capture_warnings=True,
        )
        if "result" in res:
            record["result"] = encode_result(res["result"])
        else:
            record["error"] = res["error"]
        record["warnings"] = encode_warnings(ws)
        scalar_dtype_add.append(record)

    array_dtype_add = []
    for a, b in itertools.product(NONCOMPLEX_DTYPES, NONCOMPLEX_DTYPES):
        av = [True, False] if a == "bool" else [1, 2]
        bv = [True, False] if b == "bool" else [1, 2]
        left_arr = _array_operand(a, av)
        right_arr = _array_operand(b, bv)
        record = {"a": a, "b": b}
        res, _ = run_capture(
            lambda x=left_arr, y=right_arr: np.add(x, y),
            suppress_numpy_errors=True,
        )
        if "result" in res:
            record["result"] = encode_result(res["result"])
        else:
            record["error"] = res["error"]
        array_dtype_add.append(record)

    # Curated scalar arithmetic expressions (Python/NEP 50 + overflow).
    def np_op(dtype_name: str, value: Any) -> dict:
        return _encode_operand_numpy_scalar(dtype_name, value)

    def py_op(value: Any) -> dict:
        return encode_python_scalar(value)

    scalar_expr_specs = [
        ("int8_127_plus_int8_1", "+", np_op("int8", 127), np_op("int8", 1)),
        ("int8_127_plus_py_1", "+", np_op("int8", 127), py_op(1)),
        ("int8_1_plus_py_1000", "+", np_op("int8", 1), py_op(1000)),
        ("int8_1_plus_py_128", "+", np_op("int8", 1), py_op(128)),
        ("int8_1_plus_py_neg129", "+", np_op("int8", 1), py_op(-129)),
        ("int16_32767_plus_int16_1", "+", np_op("int16", 32767), np_op("int16", 1)),
        ("int32_max_plus_int32_1", "+", np_op("int32", 2147483647), np_op("int32", 1)),
        ("int64_max_plus_py_1", "+", np_op("int64", (1 << 63) - 1), py_op(1)),
        ("uint8_1_minus_py_2", "-", np_op("uint8", 1), py_op(2)),
        ("uint8_1_plus_uint8_255", "+", np_op("uint8", 1), np_op("uint8", 255)),
        ("uint8_1_plus_py_256", "+", np_op("uint8", 1), py_op(256)),
        ("uint8_1_plus_py_neg1", "+", np_op("uint8", 1), py_op(-1)),
        ("uint8_1_minus_py_neg1", "-", np_op("uint8", 1), py_op(-1)),
        ("uint64_max_plus_py_1", "+", np_op("uint64", (1 << 64) - 1), py_op(1)),
        ("float16_65504_plus_float16_100", "+", np_op("float16", 65504.0), np_op("float16", 100.0)),
        ("float32_3e38_plus_float32_3e38", "+", np_op("float32", 3.0e38), np_op("float32", 3.0e38)),
        ("float64_1e308_plus_float64_1e308", "+", np_op("float64", 1.0e308), np_op("float64", 1.0e308)),
        ("bool_true_plus_bool_true", "+", np_op("bool", True), np_op("bool", True)),
        ("bool_true_plus_py_1", "+", np_op("bool", True), py_op(1)),
        ("int8_1_div_int8_2", "/", np_op("int8", 1), np_op("int8", 2)),
        ("int8_1_plus_int16_1", "+", np_op("int8", 1), np_op("int16", 1)),
        ("uint8_1_plus_int8_1", "+", np_op("uint8", 1), np_op("int8", 1)),
        ("float32_1_plus_float32_2", "+", np_op("float32", 1.0), np_op("float32", 2.0)),
        ("float32_1_plus_float64_2", "+", np_op("float32", 1.0), np_op("float64", 2.0)),
        ("float32_1_plus_py_1_5", "+", np_op("float32", 1.0), py_op(1.5)),
        ("int64_1_plus_py_1_5", "+", np_op("int64", 1), py_op(1.5)),
        ("int8_1_floordiv_int8_2", "//", np_op("int8", 1), np_op("int8", 2)),
        ("int8_1_mod_int8_2", "%", np_op("int8", 1), np_op("int8", 2)),
        ("int8_2_pow_int8_6", "**", np_op("int8", 2), np_op("int8", 6)),
    ]
    op_map = {
        "+": operator.add,
        "-": operator.sub,
        "*": operator.mul,
        "/": operator.truediv,
        "//": operator.floordiv,
        "%": operator.mod,
        "**": operator.pow,
    }
    scalar_expressions = []
    for label, op, left, right in scalar_expr_specs:
        record = {
            "label": label,
            "op": op,
            "left": left,
            "right": right,
        }
        res, ws = run_capture(
            lambda o=op, l=left, r=right: op_map[o](
                _decode_operand(l), _decode_operand(r)
            ),
            capture_warnings=True,
        )
        if "result" in res:
            record["result"] = encode_result(res["result"])
        else:
            record["error"] = res["error"]
        record["warnings"] = encode_warnings(ws)
        scalar_expressions.append(record)

    constructor_error_specs = [
        ("int8_from_128", "int8", py_op(128)),
        ("int8_from_neg129", "int8", py_op(-129)),
        ("int8_from_200", "int8", py_op(200)),
        ("uint8_from_neg1", "uint8", py_op(-1)),
        ("uint8_from_256", "uint8", py_op(256)),
        ("int64_from_i64max_plus1", "int64", py_op(1 << 63)),
        ("uint64_from_neg1", "uint64", py_op(-1)),
        ("uint64_from_u64max_plus1", "uint64", py_op(1 << 64)),
        ("int8_from_nan", "int8", py_op(float("nan"))),
        ("int64_from_nan", "int64", py_op(float("nan"))),
        ("uint64_from_nan", "uint64", py_op(float("nan"))),
        ("int8_from_inf", "int8", py_op(float("inf"))),
        ("int64_from_inf", "int64", py_op(float("inf"))),
        ("int64_from_neg_inf", "int64", py_op(-float("inf"))),
        ("float64_from_complex", "float64", py_op(1 + 2j)),
        ("int64_from_complex", "int64", py_op(1 + 2j)),
    ]
    scalar_constructor_errors = []
    for label, dtype_name, input_op in constructor_error_specs:
        dt = np_dtype(dtype_name)
        try:
            value = dt.type(_decode_operand(input_op))
        except Exception as exc:  # noqa: BLE001 - record exact contract
            scalar_constructor_errors.append(
                {
                    "label": label,
                    "dtype": dtype_name,
                    "input": input_op,
                    "expected_exception": type(exc).__name__,
                    "expected_message": str(exc),
                }
            )
        else:
            raise AssertionError(
                f"expected NumPy scalar constructor error for {label}, got {value!r}"
            )

    scalar_constructor_values = []
    for label, dtype_name, value in [
        ("bool_from_int_2", "bool", 2),
        ("bool_from_int_0", "bool", 0),
        ("bool_from_float_neg0", "bool", -0.0),
        ("bool_from_nan", "bool", float("nan")),
        ("int8_from_float_1_9", "int8", 1.9),
        ("int8_from_float_neg1_9", "int8", -1.9),
    ]:
        dt = np_dtype(dtype_name)
        scalar = dt.type(value)
        scalar_constructor_values.append(
            {
                "label": label,
                "dtype": dtype_name,
                "input": encode_python_scalar(value),
                "result": encode_scalar(scalar, dtype_name),
            }
        )

    min_scalar_type_cases = []
    for label, value in PYTHON_SCALAR_SPECS:
        operand = encode_python_scalar(value)
        min_scalar_type_cases.append(
            {
                "label": f"python_{label}",
                "input": operand,
                "result_dtype": np.min_scalar_type(value).name,
            }
        )
    for label, dtype_name, value in [
        ("numpy_int8_neg1", "int8", -1),
        ("numpy_int16_1", "int16", 1),
        ("numpy_uint8_255", "uint8", 255),
        ("numpy_float32_1", "float32", 1.0),
        ("numpy_float64_1", "float64", 1.0),
    ]:
        operand = _encode_operand_numpy_scalar(dtype_name, value)
        min_scalar_type_cases.append(
            {
                "label": label,
                "input": operand,
                "result_dtype": np.min_scalar_type(
                    _decode_operand(operand)
                ).name,
            }
        )

    # Casting matrices.
    modes = ["safe", "same_kind", "unsafe", "no"]
    can_cast = []
    for a, b in itertools.product(ALL_DTYPES, ALL_DTYPES):
        rec = {"from": a, "to": b}
        for mode in modes:
            rec[mode] = bool(np.can_cast(np_dtype(a), np_dtype(b), casting=mode))
        can_cast.append(rec)

    source_values = _source_values_for_astype()
    astype_cases = []
    for from_dtype, to_dtype in itertools.product(ALL_DTYPES, ALL_DTYPES):
        raw_values = source_values[from_dtype]
        dt_from = np_dtype(from_dtype)
        dt_to = np_dtype(to_dtype)
        src = np.array(raw_values, dtype=dt_from)
        input_encoded = [encode_scalar(v, from_dtype) for v in src.reshape(-1)]
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            converted = src.astype(dt_to)
        outputs = [
            encode_scalar(v, to_dtype) for v in converted.reshape(-1)
        ]
        astype_cases.append(
            {
                "from": from_dtype,
                "to": to_dtype,
                "inputs": input_encoded,
                "outputs": outputs,
                "warnings": encode_warnings(ws),
            }
        )

    bounds = {name: _encode_bounds_entry(name) for name in ALL_DTYPES}

    coverage = {
        "result_type_pairs": len(pairs),
        "result_type_triples": len(triples),
        "weak_scalar_result_type": len(weak_result_type),
        "array_python_scalar_add": len(array_scalar_add),
        "scalar_dtype_add_matrix": len(scalar_dtype_add),
        "array_dtype_add_matrix": len(array_dtype_add),
        "scalar_expressions": len(scalar_expressions),
        "scalar_constructor_errors": len(scalar_constructor_errors),
        "scalar_constructor_values": len(scalar_constructor_values),
        "min_scalar_type": len(min_scalar_type_cases),
        "can_cast_pairs": len(can_cast),
        "can_cast_modes": len(modes),
        "can_cast_checks": len(can_cast) * len(modes),
        "astype_dtype_pairs": len(astype_cases),
        "astype_value_casts": sum(
            len(case["inputs"]) for case in astype_cases
        ),
        "bounds_entries": len(bounds),
    }

    obj = {
        "schema_version": 1,
        "numpy_version": np.__version__,
        "description": (
            "NumPy 2.5.5 dtype promotion and casting oracle: exhaustive "
            "result_type pairs/triples across bool/int/uint/float/complex "
            "dtypes, NEP 50 weak Python scalar promotion, scalar-vs-array "
            "arithmetic promotion and overflow/error contracts, can_cast "
            "matrix for safe/same_kind/unsafe/no, representative astype "
            "conversion values with warnings, and iinfo/finfo bounds."
        ),
        "dtypes": ALL_DTYPES,
        "result_type": {"pairs": pairs, "triples": triples},
        "nep50": {
            "dtype_python_scalar_result_type": weak_result_type,
            "array_python_scalar_add": array_scalar_add,
            "scalar_dtype_add_matrix": scalar_dtype_add,
            "array_dtype_add_matrix": array_dtype_add,
            "scalar_expressions": scalar_expressions,
            "scalar_constructor_errors": scalar_constructor_errors,
            "scalar_constructor_values": scalar_constructor_values,
        },
        "min_scalar_type": min_scalar_type_cases,
        "casting": {
            "can_cast": can_cast,
            "astype": astype_cases,
        },
        "bounds": bounds,
        "coverage": coverage,
    }
    return obj, coverage


def render_promotion_summary(obj: dict) -> str:
    cov = obj["coverage"]
    dtypes = obj["dtypes"]
    lines = [
        "# Dtype promotion and casting oracle vectors",
        "",
        f"Generated by `generate_vectors.py` (via `generate_semantics.py`) "
        f"against NumPy {obj['numpy_version']}.",
        "Source data: `vectors/promotion.json` (schema version "
        f"{obj['schema_version']}).",
        "",
        "Dtypes covered (14): " + ", ".join(f"`{d}`" for d in dtypes) + ".",
        "",
        "## Coverage",
        "",
        "| Section | Records |",
        "|---|---:|",
        f"| `result_type.pairs` (all ordered strong dtype pairs) | {cov['result_type_pairs']} |",
        f"| `result_type.triples` (all ordered strong dtype triples) | {cov['result_type_triples']} |",
        f"| `nep50.dtype_python_scalar_result_type` | {cov['weak_scalar_result_type']} |",
        f"| `nep50.array_python_scalar_add` | {cov['array_python_scalar_add']} |",
        f"| `nep50.scalar_dtype_add_matrix` | {cov['scalar_dtype_add_matrix']} |",
        f"| `nep50.array_dtype_add_matrix` | {cov['array_dtype_add_matrix']} |",
        f"| `nep50.scalar_expressions` | {cov['scalar_expressions']} |",
        f"| `nep50.scalar_constructor_errors` | {cov['scalar_constructor_errors']} |",
        f"| `nep50.scalar_constructor_values` | {cov['scalar_constructor_values']} |",
        f"| `min_scalar_type` | {cov['min_scalar_type']} |",
        f"| `casting.can_cast` dtype pairs × {cov['can_cast_modes']} modes | {cov['can_cast_checks']} |",
        f"| `casting.astype` dtype pairs | {cov['astype_dtype_pairs']} |",
        f"| `casting.astype` individual value conversions | {cov['astype_value_casts']} |",
        f"| `bounds` dtype entries | {cov['bounds_entries']} |",
        "",
        "## Promotion semantics (NumPy 2.5.5 / NEP 50)",
        "",
        "- `result_type.pairs` and `result_type.triples` call "
        "`np.result_type(np.dtype(a), ...)` exhaustively over all ordered "
        "combinations of the 14 strong dtypes. Strong dtype promotion follows "
        "NumPy's lattice: bool < signed/unsigned integers (same-kind width "
        "rules, signed takes precedence at equal width where needed), then "
        "float16 < float32 < float64, with float64 for int64+uint64, and "
        "complex64/complex128 combining real component promotion.",
        "- NEP 50 weak scalars: a Python `bool`/`int`/`float` never forces a "
        "strong dtype upgrade by itself. `np.result_type(dtype, py_scalar)` "
        "reports the weak result dtype, e.g. `int8` with any Python int stays "
        "`int8` and `float32` with Python float stays `float32`; `bool` with a "
        "Python int promotes to `int64`. Python int/float with integer/float "
        "array dtypes preserve the array dtype when the scalar can be "
        "represented by the ufunc loop.",
        "- NumPy scalar arithmetic (`np.int8(1) + np.int16(1)`, etc.) follows "
        "the same strong-dtype promotion as 1-element arrays "
        "(`scalar_dtype_add_matrix` vs `array_dtype_add_matrix`), except that "
        "scalar results are NumPy scalars (0-d arrays likewise produce "
        "scalars in ufunc calls in NumPy 2.x).",
        "- Out-of-range Python integer scalars combined with a narrow NumPy "
        "scalar/array raise `OverflowError` (message `Python integer <n> out "
        "of bounds for <dtype>`). In-range arithmetic that overflows the "
        "dtype wraps modulo 2**bits and emits a `RuntimeWarning` (`overflow "
        "encountered in scalar <op>`). `array_python_scalar_add` and "
        "`scalar_expressions` record exact values, warnings, or errors.",
        "- NumPy scalar construction itself raises `OverflowError` for "
        "out-of-range Python integers (including `np.uint8(-1)`) and for "
        "float `inf` to integer (`cannot convert float infinity to integer`), "
        "and `ValueError` for float `nan` to integer (`cannot convert float "
        "NaN to integer`). `np.bool_(x)` accepts numeric/NaN values via "
        "truthiness; complex-to-real scalar construction raises `TypeError`.",
        "",
        "## Casting rules",
        "",
        "- `casting.can_cast` records `np.can_cast(from_dtype, to_dtype, "
        "casting=mode)` for all 196 ordered pairs in modes `safe`, "
        "`same_kind`, `unsafe`, and `no`. Mode semantics mirror NumPy's "
        "`PyArray_CanCastTypeTo`: `safe` requires precision/value preservation, "
        "`same_kind` allows same-kind narrowing but not cross-kind casts such "
        "as float->int, `unsafe` allows all conversions, and `no` permits only "
        "identical dtypes.",
        "- `casting.astype` stores `src.astype(to)` (default `casting='unsafe'`) "
        "for representative boundary, negative, zero, truncation, wrap, NaN, "
        "inf, and complex values per source dtype and target dtype. Inputs and "
        "outputs are encoded in the source/target dtype (floats as exact "
        "`float.hex()` strings widened to double, complex as `[re_hex, "
        "im_hex]`). Warning records contain exact category and message, e.g. "
        "`RuntimeWarning: invalid value encountered in cast` for float "
        "NaN/inf to integer, and `ComplexWarning: Casting complex values to "
        "real discards the imaginary part` for complex-to-real.",
        "- `astype` never raises for NaN/inf float-to-int by default in NumPy "
        "2.5.5: it emits a `RuntimeWarning` and returns an implementation/"
        "platform conversion value (e.g. `nan` -> 0, `+inf` -> dtype max or "
        "narrower wrap on the pinned arm64 build). The scalar constructors "
        "in `nep50.scalar_constructor_errors` are the raising error contract.",
        "",
        "## Bounds tables",
        "",
        "- Integer dtypes store `iinfo` `bits`, `min`, `max` as exact JSON "
        "integers; bool records `min=false`, `max=true` (NumPy has no "
        "`iinfo(bool)`).",
        "- Float dtypes store `finfo` `min`, `max`, `eps`, `epsneg`, `tiny`, "
        "`smallest_normal`, `smallest_subnormal`, and `resolution` as exact "
        "`float.hex()` strings widened from float16/float32 to double, plus "
        "integer fields `bits`, `iexp`, `machep`, `maxexp`, `minexp`, `negep`, "
        "`nmant`, `precision`. Complex entries state their component float "
        "dtype and mirror its finfo parameters.",
        "- `min_scalar_type` records `np.min_scalar_type(value)` for Python "
        "bool/int/float scalars and representative NumPy scalars, capturing "
        "the smallest dtype that can hold each value (e.g. Python `0` -> "
        "`uint8`, `-1` -> `int8`, `128` -> `uint8`, `1e300` -> `float64`, "
        "Python `float` literals fitting float16 -> `float16`).",
        "",
        "## Reference files (NumPy 2.5.5)",
        "",
        "- `numpy/_core/src/multiarray/convert_datatype.c` "
        "(`PyArray_ResultType`, `PyArray_CanCastTypeTo`, promotion/casting "
        "lattice tables).",
        "- `numpy/_core/src/multiarray/abstractdtypes.c` and "
        "`numpy/_core/src/multiarray/descriptor.c` (dtype discovery, scalar "
        "abstract dtypes).",
        "- `numpy/_core/src/umath/ufunc_type_resolution.c` (weak-scalar "
        "resolution and ufunc loop selection under NEP 50).",
        "- `numpy/_core/src/multiarray/arraytypes.c.src` (scalar and array "
        "cast loops).",
        "- `numpy/_core/getlimits.py` (`finfo`/`iinfo`) and "
        "`numpy/_core/include/numpy/ndarraytypes.h`.",
        "",
        "## Exactness caveats",
        "",
        "- Promotion matrices, `can_cast`, `iinfo`/`finfo` bounds, integer "
        "wraparound, and exception contracts are exact and portable across "
        "platforms for NumPy 2.5.5.",
        "- Out-of-range float-to-integer `astype` results and warnings are "
        "pinned to the canonical NumPy 2.5.5 arm64 platform; C/NumPy "
        "conversion of NaN/Inf/out-of-range values to narrower integers can "
        "differ across architectures/SIMD paths. Treat the stored sentinel "
        "values as same-platform oracle values and document/define the Rust "
        "conversion contract explicitly (for example Rust `as` saturates and "
        "maps NaN to zero).",
        "- Scalar overflow `RuntimeWarning` text and module/stacklevel are "
        "not stored; only category and message strings are recorded.",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# B. Array semantics vectors
# ---------------------------------------------------------------------------


def _make_ufunc_case(label: str, op: str, inputs: list[np.ndarray]) -> dict:
    record = {
        "label": label,
        "op": op,
        "inputs": [encode_array(x) for x in inputs],
    }
    res, _ = run_capture(
        lambda: getattr(np, op)(*inputs),
        suppress_numpy_errors=True,
    )
    if "result" in res:
        record["result"] = encode_result(res["result"])
    else:
        record["error"] = res["error"]
    return record


def _generate_ufunc_cases() -> list[dict]:
    cases: list[dict] = []

    def bool_pairs() -> tuple[list[bool], list[bool]]:
        return [False, False, True, True], [False, True, False, True]

    def generic_pairs(dt: str) -> tuple[list[Any], list[Any]]:
        if dt == "bool":
            return bool_pairs()
        if dt in SIGNED_DTYPES:
            return [-5, -2, -1, 0, 1, 2, 3], [2, 3, 1, 2, -2, 3, 1]
        if dt in UNSIGNED_DTYPES:
            return [0, 1, 2, 3, 5, 7, 1], [1, 2, 3, 1, 2, 4, 1]
        return (
            [-2.5, -1.0, -0.0, 0.0, 1.0, 2.5, 1.0],
            [2.0, 3.0, 1.0, 2.0, -2.0, 3.0, 4.0],
        )

    def power_pairs(dt: str) -> tuple[list[Any], list[Any]]:
        if dt == "bool":
            return bool_pairs()
        if dt in SIGNED_DTYPES:
            return [-2, -1, 0, 1, 2, 3, -1], [0, 1, 2, 3, 2, 2, 3]
        if dt in UNSIGNED_DTYPES:
            return [0, 1, 2, 3, 5, 7, 1], [0, 1, 2, 3, 1, 2, 0]
        return (
            [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, -1.0],
            [0.0, 1.0, 2.0, 3.0, 2.0, 2.0, 3.0],
        )

    def comparison_pairs(dt: str) -> tuple[list[Any], list[Any]]:
        if dt == "bool":
            return bool_pairs()
        if dt in SIGNED_DTYPES:
            return [-5, -1, 0, 1, 2, 3, 2], [-5, 0, 0, 1, 3, 2, 2]
        if dt in UNSIGNED_DTYPES:
            return [0, 1, 1, 2, 3, 5, 7], [0, 2, 1, 3, 2, 5, 6]
        nan = float("nan")
        return (
            [-2.5, -1.0, -0.0, 0.0, 1.0, 2.5, nan],
            [-2.5, 0.0, 0.0, -0.0, 1.0, 3.0, 1.0],
        )

    # Same-dtype arithmetic binary ops (including bool contracts/errors).
    for dt in UFUNC_DTYPES:
        for op in [
            "add",
            "subtract",
            "multiply",
            "true_divide",
            "floor_divide",
            "remainder",
        ]:
            left, right = generic_pairs(dt)
            cases.append(
                _make_ufunc_case(
                    f"{op}_{dt}",
                    op,
                    [_array_operand(dt, left), _array_operand(dt, right)],
                )
            )
        left, right = power_pairs(dt)
        cases.append(
            _make_ufunc_case(
                f"power_{dt}",
                "power",
                [_array_operand(dt, left), _array_operand(dt, right)],
            )
        )

    # Comparisons.
    for dt in UFUNC_DTYPES:
        left, right = comparison_pairs(dt)
        a = _array_operand(dt, left)
        b = _array_operand(dt, right)
        for op in [
            "equal",
            "not_equal",
            "less",
            "less_equal",
            "greater",
            "greater_equal",
        ]:
            cases.append(_make_ufunc_case(f"{op}_{dt}", op, [a, b]))

    # Bitwise binary on bool/integers, plus float error contracts.
    for dt in ["bool"] + INTEGER_DTYPES:
        left, right = generic_pairs(dt)
        a = _array_operand(dt, left)
        b = _array_operand(dt, right)
        for op in ["bitwise_and", "bitwise_or", "bitwise_xor"]:
            cases.append(_make_ufunc_case(f"{op}_{dt}", op, [a, b]))
    for dt in ["float32", "float64"]:
        a = _array_operand(dt, [1.0, 2.0])
        b = _array_operand(dt, [3.0, 4.0])
        for op in ["bitwise_and", "bitwise_or", "bitwise_xor"]:
            cases.append(_make_ufunc_case(f"{op}_{dt}_error", op, [a, b]))
        cases.append(
            _make_ufunc_case(
                f"invert_{dt}_error",
                "invert",
                [_array_operand(dt, [1.0, 2.0])],
            )
        )

    # Bitwise invert on bool/integers.
    for dt in ["bool"] + INTEGER_DTYPES:
        if dt == "bool":
            vals = [False, True]
        elif dt in SIGNED_DTYPES:
            vals = [-5, -1, 0, 1, 2, 3]
        else:
            vals = [0, 1, 2, 3, 255]
        cases.append(
            _make_ufunc_case(
                f"invert_{dt}", "invert", [_array_operand(dt, vals)]
            )
        )

    # Logical binary and/or on all 12 dtypes.
    for dt in UFUNC_DTYPES:
        if dt == "bool":
            left, right = bool_pairs()
        elif dt in SIGNED_DTYPES:
            left = [-1, 0, 1, 2, 0, 3, 0]
            right = [0, 0, 1, 0, 2, 3, 4]
        elif dt in UNSIGNED_DTYPES:
            left = [1, 0, 2, 0, 3, 0, 7]
            right = [0, 0, 1, 0, 2, 3, 4]
        else:
            nan = float("nan")
            inf = float("inf")
            left = [-0.0, 0.0, 1.0, -1.0, nan, inf, 0.0]
            right = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, nan]
        a = _array_operand(dt, left)
        b = _array_operand(dt, right)
        for op in ["logical_and", "logical_or"]:
            cases.append(_make_ufunc_case(f"{op}_{dt}", op, [a, b]))

    # Logical not unary on all 12 dtypes.
    for dt in UFUNC_DTYPES:
        if dt == "bool":
            vals = [False, True]
        elif dt in SIGNED_DTYPES:
            vals = [-1, 0, 1, 2]
        elif dt in UNSIGNED_DTYPES:
            vals = [0, 1, 2, 3]
        else:
            inf = float("inf")
            nan = float("nan")
            vals = [-0.0, 0.0, 1.0, nan, inf]
        cases.append(
            _make_ufunc_case(
                f"logical_not_{dt}", "logical_not", [_array_operand(dt, vals)]
            )
        )

    # Unary negative/absolute on all 12 dtypes.
    for dt in UFUNC_DTYPES:
        if dt == "bool":
            vals = [False, True]
        elif dt in SIGNED_DTYPES:
            vals = [-5, -1, 0, 1, 2, 3]
        elif dt in UNSIGNED_DTYPES:
            vals = [0, 1, 2, 3, 5, 7]
        else:
            inf = float("inf")
            nan = float("nan")
            vals = [-2.5, -1.0, -0.0, 0.0, 1.0, 2.5, inf, -inf, nan]
        a = _array_operand(dt, vals)
        for op in ["negative", "absolute"]:
            cases.append(_make_ufunc_case(f"{op}_{dt}", op, [a]))

    # Dedicated integer overflow wrapping cases.
    overflow_specs = [
        ("overflow_int8_add", "add", "int8", [127, -128, 100], [1, -1, 100]),
        ("overflow_int8_subtract", "subtract", "int8", [127, -128], [-1, 1]),
        ("overflow_int8_multiply", "multiply", "int8", [64, -128], [2, -1]),
        ("overflow_int8_negative", "negative", "int8", [-128, -1], None),
        ("overflow_int8_absolute", "absolute", "int8", [-128, -1], None),
        ("overflow_int8_power", "power", "int8", [2, 2, -2], [7, 8, 7]),
        ("overflow_uint8_add", "add", "uint8", [255, 0], [1, 255]),
        ("overflow_uint8_subtract", "subtract", "uint8", [0, 1], [1, 2]),
        ("overflow_uint8_multiply", "multiply", "uint8", [128, 200], [2, 2]),
        ("overflow_uint8_power", "power", "uint8", [2, 2, 16], [7, 8, 2]),
        ("overflow_uint8_negative", "negative", "uint8", [0, 1, 255], None),
        ("overflow_uint8_absolute", "absolute", "uint8", [0, 1, 255], None),
        ("overflow_int16_add", "add", "int16", [32767, -32768], [1, -1]),
        ("overflow_int16_multiply", "multiply", "int16", [30000], [2]),
        ("overflow_uint16_add", "add", "uint16", [65535, 0], [1, 65535]),
        ("overflow_uint16_subtract", "subtract", "uint16", [0, 1], [1, 2]),
        ("overflow_int32_add", "add", "int32", [2147483647, -2147483648], [1, -1]),
        ("overflow_int32_multiply", "multiply", "int32", [100000], [100000]),
        ("overflow_int32_negative", "negative", "int32", [-2147483648], None),
        ("overflow_int32_absolute", "absolute", "int32", [-2147483648], None),
        ("overflow_uint32_add", "add", "uint32", [(1 << 32) - 1, 0], [1, (1 << 32) - 1]),
        ("overflow_uint32_multiply", "multiply", "uint32", [1 << 16], [1 << 16]),
        ("overflow_int64_add", "add", "int64", [(1 << 63) - 1, -(1 << 63)], [1, -1]),
        ("overflow_int64_subtract", "subtract", "int64", [-(1 << 63)], [1]),
        ("overflow_int64_multiply", "multiply", "int64", [1 << 31], [1 << 32]),
        ("overflow_int64_negative", "negative", "int64", [-(1 << 63)], None),
        ("overflow_int64_absolute", "absolute", "int64", [-(1 << 63)], None),
        ("overflow_uint64_add", "add", "uint64", [(1 << 64) - 1, 1 << 63], [1, 1 << 63]),
        ("overflow_uint64_multiply", "multiply", "uint64", [1 << 32], [1 << 32]),
        ("overflow_uint64_negative", "negative", "uint64", [0, 1, 1 << 63, (1 << 64) - 1], None),
    ]
    for label, op, dt, left, right in overflow_specs:
        inputs = [_array_operand(dt, left)]
        if right is not None:
            inputs.append(_array_operand(dt, right))
        cases.append(_make_ufunc_case(label, op, inputs))

    # Division/remainder by zero and integer negative power errors.
    cases.append(
        _make_ufunc_case(
            "true_divide_int32_by_zero",
            "true_divide",
            [_array_operand("int32", [1, 0, -1]), _array_operand("int32", [0, 0, 0])],
        )
    )
    cases.append(
        _make_ufunc_case(
            "true_divide_uint8_by_zero",
            "true_divide",
            [_array_operand("uint8", [1, 0, 2]), _array_operand("uint8", [0, 0, 0])],
        )
    )
    cases.append(
        _make_ufunc_case(
            "true_divide_int64_by_zero",
            "true_divide",
            [_array_operand("int64", [1, 0, -1]), _array_operand("int64", [0, 0, 0])],
        )
    )
    for op in ["floor_divide", "remainder"]:
        cases.append(
            _make_ufunc_case(
                f"{op}_int64_by_zero",
                op,
                [_array_operand("int64", [1, -1, 0]), _array_operand("int64", [0, 0, 0])],
            )
        )
        cases.append(
            _make_ufunc_case(
                f"{op}_uint8_by_zero",
                op,
                [_array_operand("uint8", [1, 2, 0]), _array_operand("uint8", [0, 0, 0])],
            )
        )
    cases.append(
        _make_ufunc_case(
            "floor_divide_int8_min_by_neg_one",
            "floor_divide",
            [_array_operand("int8", [-128]), _array_operand("int8", [-1])],
        )
    )
    cases.append(
        _make_ufunc_case(
            "remainder_int8_min_by_neg_one",
            "remainder",
            [_array_operand("int8", [-128]), _array_operand("int8", [-1])],
        )
    )
    for dt in SIGNED_DTYPES:
        cases.append(
            _make_ufunc_case(
                f"power_{dt}_negative_exponent_error",
                "power",
                [_array_operand(dt, [2]), _array_operand(dt, [-1])],
            )
        )

    # Float special values for arithmetic and power.
    nan = float("nan")
    inf = float("inf")
    special_a = [nan, inf, -inf, 0.0, -0.0, 1.0, -1.0]
    special_b = [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    for dt in ["float32", "float64"]:
        a = _array_operand(dt, special_a)
        b = _array_operand(dt, special_b)
        for op in [
            "add",
            "subtract",
            "multiply",
            "true_divide",
            "floor_divide",
            "remainder",
        ]:
            cases.append(_make_ufunc_case(f"{op}_{dt}_special", op, [a, b]))
        pbase = _array_operand(dt, [nan, inf, -inf, 0.0, -0.0, 1.0, -1.0])
        pexp = _array_operand(dt, [2.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.5])
        cases.append(
            _make_ufunc_case(f"power_{dt}_special", "power", [pbase, pexp])
        )
        negbase = _array_operand(dt, [2.0, -2.0, 0.0])
        negexp = _array_operand(dt, [-1.0, -2.0, -1.0])
        cases.append(
            _make_ufunc_case(
                f"power_{dt}_negative_exponents", "power", [negbase, negexp]
            )
        )

    # 0-d arrays and broadcasting shapes.
    cases.append(
        _make_ufunc_case(
            "zero_d_add_int32",
            "add",
            [_array_operand("int32", 2, shape=[]), _array_operand("int32", 3, shape=[])],
        )
    )
    cases.append(
        _make_ufunc_case(
            "zero_d_multiply_float32",
            "multiply",
            [
                _array_operand("float32", 2.5, shape=[]),
                _array_operand("float32", -4.0, shape=[]),
            ],
        )
    )
    cases.append(
        _make_ufunc_case(
            "zero_d_with_1d_add_int64",
            "add",
            [
                _array_operand("int64", 10, shape=[]),
                _array_operand("int64", [1, 2, 3]),
            ],
        )
    )
    cases.append(
        _make_ufunc_case(
            "broadcast_2d_1d_add_int32",
            "add",
            [
                _array_operand("int32", [[1, 2, 3], [4, 5, 6]]),
                _array_operand("int32", [10, 20, 30]),
            ],
        )
    )
    cases.append(
        _make_ufunc_case(
            "broadcast_2d_col_row_multiply_float32",
            "multiply",
            [
                _array_operand("float32", [[1.5], [2.5]]),
                _array_operand("float32", [[10.0, 20.0, 30.0]]),
            ],
        )
    )
    cases.append(
        _make_ufunc_case(
            "broadcast_3d_subtract_int16",
            "subtract",
            [
                _array_operand(
                    "int16",
                    [0, 1, 2, 3, 4, 5],
                    shape=[2, 1, 3],
                ),
                _array_operand("int16", [10, 20], shape=[1, 2, 1]),
            ],
        )
    )
    cases.append(
        _make_ufunc_case(
            "broadcast_incompatible_int32_error",
            "add",
            [
                _array_operand("int32", [[1, 2, 3], [4, 5, 6]]),
                _array_operand("int32", [[1, 2], [3, 4]]),
            ],
        )
    )
    cases.append(
        _make_ufunc_case(
            "broadcast_incompatible_float64_error",
            "multiply",
            [_array_operand("float64", [1, 2, 3]), _array_operand("float64", [1, 2])],
        )
    )

    # Representative mixed-dtype binary ops.
    mixed_pairs = [
        ("bool", "int8"),
        ("int8", "uint8"),
        ("int8", "int16"),
        ("int16", "int32"),
        ("int32", "uint32"),
        ("int64", "uint64"),
        ("int32", "float32"),
        ("int64", "float32"),
        ("int64", "float64"),
        ("float32", "float64"),
        ("uint8", "float32"),
        ("bool", "float32"),
    ]
    for a_dt, b_dt in mixed_pairs:
        if a_dt == "bool":
            av = [True, False]
        else:
            av = [1, 2]
        if b_dt == "bool":
            bv = [True, False]
        else:
            bv = [3, 4]
        a = _array_operand(a_dt, av)
        b = _array_operand(b_dt, bv)
        for op in ["add", "subtract", "multiply", "true_divide"]:
            cases.append(
                _make_ufunc_case(f"mixed_{op}_{a_dt}_{b_dt}", op, [a, b])
            )

    return cases


BROADCAST_SHAPE_OK = [
    ("scalar_only", [[], []]),
    ("scalar_and_1d", [[], [3]]),
    ("same_1d", [[3], [3]]),
    ("one_and_1d", [[1], [3]]),
    ("2d_and_1d_trailing", [[2, 3], [3]]),
    ("2d_and_2d_row", [[2, 3], [2, 1]]),
    ("2d_and_2d_col", [[2, 1], [1, 3]]),
    ("2d_and_2d_same", [[2, 3], [2, 3]]),
    ("2d_and_2d_trailing", [[2, 3], [1, 3]]),
    ("zero_and_one", [[0], [1]]),
    ("zero_and_zero", [[0], [0]]),
    ("zero_3d_and_2d", [[2, 0, 3], [1, 3]]),
    ("three_shapes", [[2, 3], [2, 3], [3]]),
    ("three_shapes_broadcast", [[2, 1, 3], [1, 4, 1], [4, 3]]),
    ("rank_expand", [[5, 2, 3], [2, 3]]),
]

BROADCAST_SHAPE_ERRORS = [
    ("2d_and_1d_mismatch", [[2, 3], [4]]),
    ("2d_and_2d_mismatch", [[2, 3], [2, 2]]),
    ("1d_and_1d_mismatch", [[3], [2]]),
    ("three_shapes_mismatch", [[3], [2, 3], [4]]),
    ("zero_and_one_axis_mismatch", [[0, 3], [2, 3]]),
]


def _generate_broadcast_shapes() -> dict:
    cases = []
    for label, shapes in BROADCAST_SHAPE_OK:
        result = np.broadcast_shapes(*(tuple(s) for s in shapes))
        cases.append(
            {
                "label": label,
                "shapes": shapes,
                "result_shape": list(result),
            }
        )
    error_cases = []
    for label, shapes in BROADCAST_SHAPE_ERRORS:
        try:
            np.broadcast_shapes(*(tuple(s) for s in shapes))
        except Exception as exc:  # noqa: BLE001 - record exact error
            error_cases.append(
                {
                    "label": label,
                    "shapes": shapes,
                    "expected_exception": type(exc).__name__,
                    "expected_message": str(exc),
                }
            )
        else:
            raise AssertionError(f"expected broadcast_shapes error for {label}")
    return {"cases": cases, "error_cases": error_cases}


def _slice_item(start: int | None, stop: int | None, step: int | None) -> dict:
    return {"kind": "slice", "start": start, "stop": stop, "step": step}


def _int_item(value: int) -> dict:
    return {"kind": "int", "value": value}


def _newaxis_item() -> dict:
    return {"kind": "newaxis"}


def _ellipsis_item() -> dict:
    return {"kind": "ellipsis"}


def decode_index_items(items: list[dict]) -> tuple:
    decoded: list[Any] = []
    for item in items:
        kind = item["kind"]
        if kind == "slice":
            decoded.append(
                slice(item["start"], item["stop"], item["step"])
            )
        elif kind == "int":
            decoded.append(int(item["value"]))
        elif kind == "newaxis":
            decoded.append(None)
        elif kind == "ellipsis":
            decoded.append(Ellipsis)
        else:
            raise ValueError(f"unsupported index item: {kind!r}")
    return tuple(decoded)


def _generate_indexing() -> dict:
    bases = {
        "a1": np.arange(6, dtype=np.int32),
        "a2": np.arange(12, dtype=np.int32).reshape(3, 4),
        "a3": np.arange(24, dtype=np.int32).reshape(2, 3, 4),
    }
    encoded_bases = {name: encode_array(arr) for name, arr in bases.items()}

    S = _slice_item
    I = _int_item
    N = _newaxis_item
    E = _ellipsis_item
    ALL = S(None, None, None)

    specs: list[tuple[str, str, list[dict]]] = [
        # 1D
        ("1d_full", "a1", [ALL]),
        ("1d_1_to_5", "a1", [S(1, 5, None)]),
        ("1d_step2", "a1", [S(None, None, 2)]),
        ("1d_reverse", "a1", [S(None, None, -1)]),
        ("1d_4_to_1_negstep", "a1", [S(4, 1, -1)]),
        ("1d_neg3_tail", "a1", [S(-3, None, None)]),
        ("1d_drop_last2", "a1", [S(None, -2, None)]),
        ("1d_step3", "a1", [S(None, None, 3)]),
        ("1d_out_of_range_slice", "a1", [S(10, 20, None)]),
        ("1d_step_neg2", "a1", [S(None, None, -2)]),
        ("1d_index0", "a1", [I(0)]),
        ("1d_index_neg1", "a1", [I(-1)]),
        ("1d_index3", "a1", [I(3)]),
        ("1d_index6_oob", "a1", [I(6)]),
        ("1d_index_neg7_oob", "a1", [I(-7)]),
        ("1d_newaxis_front", "a1", [N(), ALL]),
        ("1d_newaxis_back", "a1", [ALL, N()]),
        ("1d_ellipsis_index", "a1", [E(), I(2)]),
        ("1d_newaxis_ellipsis_index", "a1", [N(), E(), I(2)]),
        ("1d_step_zero_error", "a1", [S(None, None, 0)]),
        # 2D
        ("2d_full", "a2", [ALL, ALL]),
        ("2d_rows1_cols2", "a2", [S(1, None, None), S(None, 2, None)]),
        ("2d_neg_steps", "a2", [S(None, None, -1), S(None, None, -2)]),
        ("2d_col2", "a2", [ALL, I(2)]),
        ("2d_row1", "a2", [I(1)]),
        ("2d_scalar_1_2", "a2", [I(1), I(2)]),
        ("2d_scalar_neg1_neg1", "a2", [I(-1), I(-1)]),
        ("2d_newaxis_front", "a2", [N(), ALL, ALL]),
        ("2d_ellipsis_col1", "a2", [E(), I(1)]),
        ("2d_newaxis_back", "a2", [E(), N()]),
        ("2d_row0_ellipsis", "a2", [I(0), E()]),
        ("2d_empty_row_slice", "a2", [S(1, 1, None), ALL]),
        ("2d_row3_oob", "a2", [I(3), ALL]),
        ("2d_col4_oob", "a2", [I(0), I(4)]),
        ("2d_too_many_indices", "a2", [I(0), I(0), I(0)]),
        ("2d_newaxis_mix", "a2", [N(), I(0), ALL, N()]),
        # 3D
        ("3d_row1_step2_cols1", "a3", [I(1), S(None, None, 2), S(1, None, None)]),
        ("3d_ellipsis_last2", "a3", [E(), I(2)]),
        ("3d_row0_ellipsis_last", "a3", [I(0), E(), I(-1)]),
        ("3d_neg_steps", "a3", [S(None, None, -1), ALL, S(None, None, -2)]),
        ("3d_newaxis_both_ends", "a3", [N(), E(), N()]),
        ("3d_scalar_0_1_2", "a3", [I(0), I(1), I(2)]),
        ("3d_scalar_neg1_neg1_neg1", "a3", [I(-1), I(-1), I(-1)]),
        ("3d_empty_axis0", "a3", [S(0, 0, None), ALL, ALL]),
        ("3d_row2_oob", "a3", [I(2)]),
        ("3d_col3_oob", "a3", [I(0), I(3), I(0)]),
        ("3d_depth4_oob", "a3", [I(0), I(0), I(4)]),
        ("3d_too_many_indices", "a3", [I(0), I(0), I(0), I(0)]),
    ]

    cases = []
    for label, base_name, items in specs:
        index = decode_index_items(items)
        record = {"label": label, "base": base_name, "index": items}
        try:
            res = bases[base_name][index]
        except Exception as exc:  # noqa: BLE001 - record exact contract
            record["error"] = {
                "type": type(exc).__name__,
                "message": str(exc),
            }
        else:
            record["result"] = encode_result(res)
        cases.append(record)

    assignment_cases = []
    assignment_specs = [
        (
            "assign_2d_subblock",
            np.arange(6, dtype=np.int32).reshape(2, 3),
            [ALL, S(1, None, None)],
            np.array([[10, 11], [12, 13]], dtype=np.int32),
        ),
        (
            "assign_broadcast_row",
            np.zeros((2, 3), dtype=np.int32),
            [ALL, ALL],
            np.array([10, 20, 30], dtype=np.int32),
        ),
        (
            "assign_broadcast_col",
            np.zeros((2, 3), dtype=np.int32),
            [ALL, ALL],
            np.array([[1], [2]], dtype=np.int32),
        ),
        (
            "assign_scalar_0d",
            np.zeros((2, 3), dtype=np.int32),
            [ALL, ALL],
            np.array(7, dtype=np.int32),
        ),
        (
            "assign_reversed_1d",
            np.arange(6, dtype=np.int32),
            [S(None, None, -1)],
            np.array([10, 11, 12, 13, 14, 15], dtype=np.int32),
        ),
        (
            "assign_empty_slice",
            np.arange(6, dtype=np.int32).reshape(2, 3),
            [S(1, 1, None), ALL],
            np.zeros((0, 3), dtype=np.int32),
        ),
        (
            "assign_float_to_int_truncates",
            np.zeros((2,), dtype=np.int32),
            [ALL],
            np.array([1.9, -2.9], dtype=np.float64),
        ),
        (
            "assign_int_to_bool_truthiness",
            np.zeros((3,), dtype=bool),
            [ALL],
            np.array([0, 2, -1], dtype=np.int32),
        ),
    ]
    for label, base_arr, items, value_arr in assignment_specs:
        arr = base_arr.copy()
        index = decode_index_items(items)
        arr[index] = value_arr
        assignment_cases.append(
            {
                "label": label,
                "base": encode_array(base_arr),
                "target_index": items,
                "value": encode_array(value_arr),
                "result_base": encode_array(arr),
            }
        )

    view_assignment_cases = []
    view_specs = [
        (
            "view_1d_step2_assign",
            np.arange(6, dtype=np.int32),
            [S(None, None, 2)],
            np.array([10, 11, 12], dtype=np.int32),
        ),
        (
            "view_2d_reverse_step_assign",
            np.arange(12, dtype=np.int32).reshape(3, 4),
            [S(None, None, -1), S(1, None, 2)],
            np.array([[100, 101], [102, 103], [104, 105]], dtype=np.int32),
        ),
    ]
    for label, base_arr, view_items, value_arr in view_specs:
        arr = base_arr.copy()
        view = arr[decode_index_items(view_items)]
        view[...] = value_arr
        view_assignment_cases.append(
            {
                "label": label,
                "base": encode_array(base_arr),
                "view_index": view_items,
                "value": encode_array(value_arr),
                "expected_base": encode_array(arr),
                "expected_view": encode_array(view),
            }
        )

    assignment_error_cases = []
    base_arr = np.zeros((2, 3), dtype=np.int32)
    bad_value = np.array([1, 2], dtype=np.int32)
    try:
        arr = base_arr.copy()
        arr[decode_index_items([ALL, ALL])] = bad_value
    except Exception as exc:  # noqa: BLE001 - record exact contract
        assignment_error_cases.append(
            {
                "label": "assign_broadcast_mismatch",
                "base": encode_array(base_arr),
                "target_index": [ALL, ALL],
                "value": encode_array(bad_value),
                "expected_exception": type(exc).__name__,
                "expected_message": str(exc),
            }
        )
    else:
        raise AssertionError("expected broadcast assignment error")

    return {
        "bases": encoded_bases,
        "cases": cases,
        "assignment_cases": assignment_cases,
        "view_assignment_cases": view_assignment_cases,
        "assignment_error_cases": assignment_error_cases,
    }


REDUCTION_FUNCS = [
    "sum",
    "prod",
    "min",
    "max",
    "mean",
    "var",
    "std",
    "argmin",
    "argmax",
    "any",
    "all",
    "count_nonzero",
]


def _gen_reduction_bases() -> dict[str, np.ndarray]:
    nan = float("nan")
    inf = float("inf")
    return {
        "int32_1d": np.array([3, -1, 2, 0, 5, -4], dtype=np.int32),
        "int8_1d": np.array([-128, -1, 0, 1, 127], dtype=np.int8),
        "uint8_1d": np.array([0, 1, 2, 3, 255], dtype=np.uint8),
        "int16_1d": np.array([10, 20, 30], dtype=np.int16),
        "int64_1d": np.array([1, -2, 3, -4, 5], dtype=np.int64),
        "uint64_1d": np.array([1, 2, 3], dtype=np.uint64),
        "uint64_wrap_1d": np.array([1 << 63, 1 << 63, 2], dtype=np.uint64),
        "bool_1d": np.array([True, False, True, True], dtype=bool),
        "float32_1d": np.array([1.5, -2.0, 0.5, 4.0], dtype=np.float32),
        "float64_1d": np.array([1.5, -2.0, 0.5, 4.0], dtype=np.float64),
        "nan_float64_1d": np.array([1.0, nan, -2.0, 3.0], dtype=np.float64),
        "nan_float32_1d": np.array([1.0, nan, -2.0, 3.0], dtype=np.float32),
        "inf_float64_1d": np.array([1.0, inf, -inf, 2.0], dtype=np.float64),
        "int32_2d": np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32),
        "int32_2d_neg": np.array([[3, -1, 2], [0, 5, -4]], dtype=np.int32),
        "bool_2d": np.array(
            [[True, False, True], [False, False, True]], dtype=bool
        ),
        "float64_2d": np.array(
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64
        ),
        "float32_2d": np.array(
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32
        ),
        "int32_3d": np.arange(8, dtype=np.int32).reshape(2, 2, 2),
        "empty_float64": np.array([], dtype=np.float64),
        "empty_int32": np.array([], dtype=np.int32),
        "empty_2x0_int32": np.zeros((2, 0), dtype=np.int32),
        "empty_0x3_int32": np.zeros((0, 3), dtype=np.int32),
        "empty_bool": np.array([], dtype=bool),
    }


def _generate_reductions() -> dict:
    bases = _gen_reduction_bases()
    encoded_bases = {name: encode_array(arr) for name, arr in bases.items()}
    cases: list[dict] = []

    def add_case(
        label: str,
        func: str,
        base_name: str,
        axis: int | tuple[int, ...] | None = None,
        keepdims: bool = False,
        dtype_name: str | None = None,
    ) -> None:
        arr = bases[base_name]
        kwargs: dict[str, Any] = {"axis": axis, "keepdims": keepdims}
        if dtype_name is not None:
            kwargs["dtype"] = np_dtype(dtype_name)
        record: dict[str, Any] = {
            "label": label,
            "base": base_name,
            "func": func,
            "axis": list(axis) if isinstance(axis, tuple) else axis,
            "keepdims": keepdims,
        }
        if dtype_name is not None:
            record["dtype"] = dtype_name
        res, _ = run_capture(
            lambda: getattr(np, func)(arr, **kwargs),
            suppress_numpy_errors=True,
        )
        if "result" in res:
            record["result"] = encode_result(res["result"])
        else:
            record["error"] = res["error"]
        cases.append(record)

    one_d_bases = [
        "int32_1d",
        "int8_1d",
        "uint8_1d",
        "int16_1d",
        "int64_1d",
        "uint64_1d",
        "uint64_wrap_1d",
        "bool_1d",
        "float32_1d",
        "float64_1d",
        "nan_float64_1d",
        "nan_float32_1d",
        "inf_float64_1d",
    ]
    for base_name in one_d_bases:
        for func in REDUCTION_FUNCS:
            add_case(f"{func}_{base_name}", func, base_name)

    # keepdims on a representative 1D base.
    for func in REDUCTION_FUNCS:
        add_case(f"{func}_int32_1d_keepdims", func, "int32_1d", keepdims=True)

    # 2D bases across all axes and keepdims.
    two_d_bases = [
        "int32_2d",
        "int32_2d_neg",
        "bool_2d",
        "float64_2d",
        "float32_2d",
    ]
    for base_name in two_d_bases:
        for func in REDUCTION_FUNCS:
            for axis in [None, 0, 1]:
                add_case(
                    f"{func}_{base_name}_axis_{axis}",
                    func,
                    base_name,
                    axis=axis,
                )
        for func in ["sum", "mean", "var", "std", "argmin", "argmax"]:
            for axis in [0, 1]:
                add_case(
                    f"{func}_{base_name}_axis_{axis}_keepdims",
                    func,
                    base_name,
                    axis=axis,
                    keepdims=True,
                )
    # Negative axis representative cases.
    for func in ["sum", "prod", "min", "max", "argmin", "argmax"]:
        add_case(
            f"{func}_int32_2d_axis_neg1",
            func,
            "int32_2d",
            axis=-1,
        )
    # 3D tuple-axis reductions.
    for func in REDUCTION_FUNCS:
        add_case(
            f"{func}_int32_3d_axis_0_2",
            func,
            "int32_3d",
            axis=(0, 2),
        )
    for func in ["sum", "mean", "var", "std"]:
        add_case(
            f"{func}_int32_3d_axis_0_2_keepdims",
            func,
            "int32_3d",
            axis=(0, 2),
            keepdims=True,
        )

    # Empty arrays: identity reductions, NaN statistics, error contracts.
    for base_name in ["empty_float64", "empty_int32", "empty_bool"]:
        for func in REDUCTION_FUNCS:
            add_case(f"{func}_{base_name}", func, base_name)
    for base_name in ["empty_2x0_int32", "empty_0x3_int32"]:
        for func in REDUCTION_FUNCS:
            for axis in [None, 0, 1]:
                add_case(
                    f"{func}_{base_name}_axis_{axis}",
                    func,
                    base_name,
                    axis=axis,
                )

    # Explicit dtype overrides to exercise wrapping in sum/prod/mean.
    override_specs = [
        ("sum_int8_dtype_int8", "sum", "int8_1d", None, False, "int8"),
        ("prod_int8_dtype_int8", "prod", "int8_1d", None, False, "int8"),
        ("sum_uint8_dtype_uint8", "sum", "uint8_1d", None, False, "uint8"),
        ("prod_uint8_dtype_uint8", "prod", "uint8_1d", None, False, "uint8"),
        ("sum_int32_dtype_int16", "sum", "int32_2d", 1, False, "int16"),
        ("mean_int8_dtype_float32", "mean", "int8_1d", None, False, "float32"),
        ("var_int32_dtype_float32", "var", "int32_2d", 1, False, "float32"),
        ("std_int32_dtype_float32", "std", "int32_2d", 1, False, "float32"),
        ("sum_bool_dtype_int8", "sum", "bool_2d", 0, False, "int8"),
    ]
    for label, func, base_name, axis, keepdims, dtype_name in override_specs:
        add_case(label, func, base_name, axis=axis, keepdims=keepdims, dtype_name=dtype_name)

    return {"bases": encoded_bases, "cases": cases}


def _generate_sorting() -> dict:
    nan = float("nan")
    inf = float("inf")
    bases = {
        "int32_dup": np.array([3, 1, 2, 1, -5, 3, 0], dtype=np.int32),
        "int32_2d": np.array([[3, 1, 2], [0, 5, -1]], dtype=np.int32),
        "uint8_dup": np.array([255, 0, 1, 1, 128, 0], dtype=np.uint8),
        "bool_dup": np.array([True, False, True, False], dtype=bool),
        "float64_ties_nan": np.array(
            [nan, 1.0, -0.0, 0.0, inf, -inf, nan, 1.0], dtype=np.float64
        ),
        "float32_ties_nan": np.array(
            [nan, 1.0, -0.0, 0.0, inf, -inf, nan, 1.0], dtype=np.float32
        ),
        "empty_int32": np.array([], dtype=np.int32),
        "single_nan_float64": np.array([nan], dtype=np.float64),
    }
    encoded_bases = {name: encode_array(arr) for name, arr in bases.items()}

    sort_cases: list[dict] = []
    kind_list = ["stable", "quicksort"]

    def add_sort_case(
        label: str,
        base_name: str,
        func: str,
        axis: int | None,
        kind: str,
    ) -> None:
        arr = bases[base_name]
        record: dict[str, Any] = {
            "label": label,
            "base": base_name,
            "func": func,
            "axis": axis,
            "kind": kind,
        }
        res, _ = run_capture(
            lambda: getattr(np, func)(arr, axis=axis, kind=kind),
            suppress_numpy_errors=True,
        )
        if "result" in res:
            record["result"] = encode_result(res["result"])
        else:
            record["error"] = res["error"]
        sort_cases.append(record)

    for base_name in [
        "int32_dup",
        "uint8_dup",
        "bool_dup",
        "float64_ties_nan",
        "float32_ties_nan",
        "empty_int32",
        "single_nan_float64",
    ]:
        for func in ["sort", "argsort"]:
            for kind in kind_list:
                add_sort_case(
                    f"{func}_{base_name}_{kind}",
                    base_name,
                    func,
                    -1,
                    kind,
                )
    for axis in [-1, 0, None]:
        for func in ["sort", "argsort"]:
            for kind in kind_list:
                axis_label = "none" if axis is None else str(axis)
                add_sort_case(
                    f"{func}_int32_2d_axis_{axis_label}_{kind}",
                    "int32_2d",
                    func,
                    axis,
                    kind,
                )
    # Sorting axis error contract on a 1D array.
    try:
        np.sort(bases["int32_dup"], axis=1)
    except Exception as exc:  # noqa: BLE001 - record exact contract
        sort_cases.append(
            {
                "label": "sort_int32_dup_axis1_error",
                "base": "int32_dup",
                "func": "sort",
                "axis": 1,
                "kind": "quicksort",
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                },
            }
        )
    else:
        raise AssertionError("expected sort axis error")

    # Unique cases.
    unique_bases = {
        "int32_dup": np.array([3, 1, 2, 1, 3, 3], dtype=np.int32),
        "uint8_dup": np.array([255, 0, 1, 1, 128, 0], dtype=np.uint8),
        "bool_dup": np.array([True, False, True], dtype=bool),
        "float64_nan": np.array(
            [nan, 1.0, -0.0, 0.0, nan, 1.0], dtype=np.float64
        ),
        "float32_nan": np.array(
            [nan, -0.0, 0.0, nan, 2.0], dtype=np.float32
        ),
        "int32_2d": np.array([[3, 1], [3, 2]], dtype=np.int32),
        "empty_int32": np.array([], dtype=np.int32),
    }
    encoded_unique_bases = {
        name: encode_array(arr) for name, arr in unique_bases.items()
    }
    unique_cases: list[dict] = []

    def add_unique_case(
        label: str,
        base_name: str,
        axis: int | None,
        equal_nan: bool,
        return_index: bool,
        return_inverse: bool,
        return_counts: bool,
    ) -> None:
        arr = unique_bases[base_name]
        record: dict[str, Any] = {
            "label": label,
            "base": base_name,
            "axis": axis,
            "equal_nan": equal_nan,
            "return_index": return_index,
            "return_inverse": return_inverse,
            "return_counts": return_counts,
        }
        res, _ = run_capture(
            lambda: np.unique(
                arr,
                return_index=return_index,
                return_inverse=return_inverse,
                return_counts=return_counts,
                axis=axis,
                equal_nan=equal_nan,
            ),
            suppress_numpy_errors=True,
        )
        if "error" in res:
            record["error"] = res["error"]
        else:
            value = res["result"]
            if return_index or return_inverse or return_counts:
                parts = list(value)
                values = parts.pop(0)
                out: dict[str, Any] = {"values": encode_array(values)}
                if return_index:
                    out["index"] = encode_array(parts.pop(0))
                if return_inverse:
                    out["inverse"] = encode_array(parts.pop(0))
                if return_counts:
                    out["counts"] = encode_array(parts.pop(0))
                record["outputs"] = out
            else:
                record["outputs"] = {"values": encode_array(value)}
        unique_cases.append(record)

    for base_name in [
        "int32_dup",
        "uint8_dup",
        "bool_dup",
        "float64_nan",
        "float32_nan",
        "empty_int32",
    ]:
        add_unique_case(
            f"unique_{base_name}_all_flags",
            base_name,
            None,
            True,
            True,
            True,
            True,
        )
    add_unique_case(
        "unique_float64_nan_equal_nan_false",
        "float64_nan",
        None,
        False,
        True,
        True,
        True,
    )
    add_unique_case(
        "unique_int32_2d_default_flatten",
        "int32_2d",
        None,
        True,
        False,
        False,
        True,
    )
    add_unique_case(
        "unique_int32_2d_axis0",
        "int32_2d",
        0,
        True,
        False,
        False,
        True,
    )
    add_unique_case(
        "unique_int32_2d_axis1",
        "int32_2d",
        1,
        True,
        False,
        False,
        True,
    )

    # Concatenate/stack basics.
    concat_bases = {
        "x_int8": np.array([1, 2], dtype=np.int8),
        "y_int16": np.array([3, 4], dtype=np.int16),
        "z_float32": np.array([5.0, 6.0], dtype=np.float32),
        "a_2x3_int32": np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32),
        "b_2x2_int32": np.array([[7, 8], [9, 10]], dtype=np.int32),
        "c_1x3_int16": np.array([[11, 12, 13]], dtype=np.int16),
        "d_2x3_int32": np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32),
        "e_3x2_int32": np.array([[1, 2], [3, 4], [5, 6]], dtype=np.int32),
    }
    encoded_concat_bases = {
        name: encode_array(arr) for name, arr in concat_bases.items()
    }
    concat_stack_cases: list[dict] = []

    def add_concat_stack_case(
        label: str,
        op: str,
        input_names: list[str],
        axis: int | None,
    ) -> None:
        arrs = [concat_bases[name] for name in input_names]
        record: dict[str, Any] = {
            "label": label,
            "op": op,
            "inputs": input_names,
            "axis": axis,
        }
        res, _ = run_capture(
            lambda: getattr(np, op)(arrs, axis=axis),
            suppress_numpy_errors=True,
        )
        if "result" in res:
            record["result"] = encode_result(res["result"])
        else:
            record["error"] = res["error"]
        concat_stack_cases.append(record)

    add_concat_stack_case(
        "concatenate_1d_mixed_int8_int16", "concatenate",
        ["x_int8", "y_int16"], 0,
    )
    add_concat_stack_case(
        "concatenate_1d_axis_none", "concatenate",
        ["x_int8", "y_int16"], None,
    )
    add_concat_stack_case(
        "concatenate_2d_axis1", "concatenate",
        ["a_2x3_int32", "b_2x2_int32"], 1,
    )
    add_concat_stack_case(
        "concatenate_2d_axis0_mixed_uint8_int16", "concatenate",
        ["a_2x3_int32", "c_1x3_int16"], 0,
    )
    add_concat_stack_case(
        "concatenate_1d_mixed_int8_float32", "concatenate",
        ["x_int8", "z_float32"], 0,
    )
    add_concat_stack_case(
        "concatenate_error_shape_mismatch", "concatenate",
        ["d_2x3_int32", "e_3x2_int32"], 1,
    )
    add_concat_stack_case(
        "concatenate_error_empty_list", "concatenate", [], 0,
    )
    add_concat_stack_case(
        "stack_1d_axis0_mixed_int8_int16", "stack",
        ["x_int8", "y_int16"], 0,
    )
    add_concat_stack_case(
        "stack_1d_axis1_mixed_int8_int16", "stack",
        ["x_int8", "y_int16"], 1,
    )
    add_concat_stack_case(
        "stack_1d_axis_neg1_mixed_int8_int16", "stack",
        ["x_int8", "y_int16"], -1,
    )
    add_concat_stack_case(
        "stack_1d_axis0_mixed_int8_float32", "stack",
        ["x_int8", "z_float32"], 0,
    )
    add_concat_stack_case(
        "stack_error_axis_oob", "stack",
        ["x_int8", "y_int16"], 3,
    )

    return {
        "bases": encoded_bases,
        "sort_cases": sort_cases,
        "unique_bases": encoded_unique_bases,
        "unique_cases": unique_cases,
        "concat_bases": encoded_concat_bases,
        "concat_stack_cases": concat_stack_cases,
    }


def gen_array_semantics_vectors() -> tuple[dict, dict]:
    broadcast = _generate_broadcast_shapes()
    ufunc_cases = _generate_ufunc_cases()
    indexing = _generate_indexing()
    reductions = _generate_reductions()
    sorting = _generate_sorting()

    ufunc_errors = sum(1 for c in ufunc_cases if "error" in c)
    index_errors = sum(1 for c in indexing["cases"] if "error" in c)
    reduction_errors = sum(1 for c in reductions["cases"] if "error" in c)
    sort_errors = sum(1 for c in sorting["sort_cases"] if "error" in c)
    concat_errors = sum(
        1 for c in sorting["concat_stack_cases"] if "error" in c
    )

    coverage = {
        "broadcast_shapes_cases": len(broadcast["cases"]),
        "broadcast_shapes_error_cases": len(broadcast["error_cases"]),
        "ufunc_cases": len(ufunc_cases),
        "ufunc_error_cases": ufunc_errors,
        "indexing_cases": len(indexing["cases"]),
        "indexing_error_cases": index_errors,
        "assignment_cases": len(indexing["assignment_cases"]),
        "view_assignment_cases": len(indexing["view_assignment_cases"]),
        "assignment_error_cases": len(
            indexing["assignment_error_cases"]
        ),
        "reduction_bases": len(reductions["bases"]),
        "reduction_cases": len(reductions["cases"]),
        "reduction_error_cases": reduction_errors,
        "sort_bases": len(sorting["bases"]),
        "sort_cases": len(sorting["sort_cases"]),
        "sort_error_cases": sort_errors,
        "unique_bases": len(sorting["unique_bases"]),
        "unique_cases": len(sorting["unique_cases"]),
        "concat_bases": len(sorting["concat_bases"]),
        "concat_stack_cases": len(sorting["concat_stack_cases"]),
        "concat_stack_error_cases": concat_errors,
    }

    obj = {
        "schema_version": 1,
        "numpy_version": np.__version__,
        "description": (
            "NumPy 2.5.5 core array semantics oracle: broadcast_shapes "
            "compatible/error tables, arithmetic/comparison/bitwise/logical/"
            "unary ufunc values and errors across bool/int/uint/float32/64 "
            "arrays with broadcasting and overflow wrapping, basic "
            "slicing/indexing/assignment/view semantics, reductions across "
            "dtypes/axes/keepdims/empty shapes with NaN and error contracts, "
            "sort/argsort stable/quicksort, unique, and concatenate/stack."
        ),
        "ufunc_dtypes": UFUNC_DTYPES,
        "broadcast_shapes": broadcast,
        "ufuncs": {"cases": ufunc_cases},
        "indexing": indexing,
        "reductions": reductions,
        "sorting": sorting,
        "coverage": coverage,
    }
    return obj, coverage


def render_array_semantics_summary(obj: dict) -> str:
    cov = obj["coverage"]
    lines = [
        "# Core array semantics oracle vectors",
        "",
        f"Generated by `generate_vectors.py` (via `generate_semantics.py`) "
        f"against NumPy {obj['numpy_version']}.",
        "Source data: `vectors/array_semantics.json` (schema version "
        f"{obj['schema_version']}).",
        "",
        "## Coverage",
        "",
        "| Section | Cases / records |",
        "|---|---:|",
        f"| `broadcast_shapes.cases` | {cov['broadcast_shapes_cases']} |",
        f"| `broadcast_shapes.error_cases` | {cov['broadcast_shapes_error_cases']} |",
        f"| `ufuncs.cases` (incl. {cov['ufunc_error_cases']} error contracts) | {cov['ufunc_cases']} |",
        f"| `indexing.cases` (incl. {cov['indexing_error_cases']} errors) | {cov['indexing_cases']} |",
        f"| `indexing.assignment_cases` | {cov['assignment_cases']} |",
        f"| `indexing.view_assignment_cases` | {cov['view_assignment_cases']} |",
        f"| `indexing.assignment_error_cases` | {cov['assignment_error_cases']} |",
        f"| `reductions.cases` over {cov['reduction_bases']} bases (incl. {cov['reduction_error_cases']} errors) | {cov['reduction_cases']} |",
        f"| `sorting.sort_cases` over {cov['sort_bases']} bases (incl. {cov['sort_error_cases']} errors) | {cov['sort_cases']} |",
        f"| `sorting.unique_cases` over {cov['unique_bases']} bases | {cov['unique_cases']} |",
        f"| `sorting.concat_stack_cases` over {cov['concat_bases']} bases (incl. {cov['concat_stack_error_cases']} errors) | {cov['concat_stack_cases']} |",
        "",
        "Ufunc dtypes: " + ", ".join(f"`{d}`" for d in obj["ufunc_dtypes"]) + ".",
        "Inputs and results are stored as flattened C-order values with dtype "
        "and shape; float values are exact Python `float.hex()` strings widened "
        "from float32 to double (including `nan`/`inf`/`-inf`), and every "
        "result records whether NumPy returned an `ndarray` or a NumPy scalar.",
        "",
        "## Broadcasting semantics",
        "",
        "- `broadcast_shapes.cases` records compatible shape tuples "
        "(0-d `[]`, equal ranks, dimension insertion from the right, size-1 "
        "stretching, size-0 vs size-1, and multi-arg shapes). Shapes are "
        "compared by right-aligned dimensions where missing leading dims act "
        "as 1 and equal or size-1 dimensions combine.",
        "- `broadcast_shapes.error_cases` records exact `ValueError` messages, "
        "which NumPy formats with two spaces between sentences and the first "
        "conflicting argument indices/shapes.",
        "- Ufunc broadcasting cases include 0-d/0-d (which return a NumPy "
        "scalar in NumPy 2.x), 0-d with 1D, `(2,3)+(3,)`, `(2,1)*(1,3)`, "
        "3-D `(2,1,3)-(1,2,1)` expansion, and incompatible-operand error "
        "contracts (`operands could not be broadcast together with shapes ...`).",
        "",
        "## Ufunc semantics",
        "",
        "- Arithmetic: `add`, `subtract`, `multiply`, `true_divide`, "
        "`floor_divide`, `remainder`, `power` over same-dtype 1D arrays for "
        "bool/int8/16/32/64/uint8/16/32/64/float32/64 (11 ufunc dtypes). "
        "Comparisons: `equal`, `not_equal`, `less`, `less_equal`, `greater`, "
        "`greater_equal` return bool. Bitwise: `bitwise_and`/`or`/`xor`/"
        "`invert` on bool/integers with float `TypeError` contracts. Logical: "
        "`logical_and`/`or`/`not` return bool for all 11 ufunc dtypes (NaN and "
        "±0 truthiness included). Unary: `negative` and `absolute` on all 11 "
        "ufunc dtypes.",
        "- Inclusion rules match NumPy 2.5.5 ufunc loop selection: bool "
        "`add`/`multiply` are logical OR/AND; bool `subtract` and `negative` "
        "raise `TypeError` with NumPy's boolean-specific message; bool "
        "`true_divide` returns float64, bool `floor_divide`/`remainder`/`power` "
        "return bool/int loop results as stored. Integer overflow wraps "
        "two's-complement modulo 2**bits (`int8(127)+1 == -128`, "
        "`uint8(0)-1 == 255`, negating `int8(-128)`/`int64::MIN` stays MIN, "
        "absolute of MIN stays MIN).",
        "- Division/remainder edge contracts: integer `true_divide` by zero "
        "returns float64 ±inf/NaN; integer `floor_divide`/`remainder` by zero "
        "return 0 (with RuntimeWarning suppressed in these value vectors); "
        "`int8(-128)//-1 == -128`, `int8(-128)%-1 == 0`; integer `power` with "
        "a negative exponent raises `ValueError: Integers to negative integer "
        "powers are not allowed.`; float special cases include NaN/±inf/±0.0, "
        "floor/remainder by zero, and fractional/negative powers.",
        "- Mixed-dtype representative pairs record NEP 50 strong promotion "
        "through ufunc loop selection (e.g. `int8+uint8 -> int16`, "
        "`int64+uint64 -> float64`, `float32+float64 -> float64`).",
        "",
        "## Indexing, slicing, and assignment",
        "",
        "- Bases: 1D `int32` `arange(6)`, 2D `(3,4)`, and 3D `(2,3,4)` "
        "`arange` arrays. Index specs are JSON tokens for `slice`, integer, "
        "`newaxis`, and `ellipsis` applied as a tuple; results record shape, "
        "flattened C-order values, dtype, and scalar-vs-ndarray kind.",
        "- Cases cover positive/negative steps, reversed slices, negative "
        "indexing, empty/out-of-range slices, newaxis placement, ellipsis, "
        "3D slicing, and exact `IndexError`/`ValueError` contracts for "
        "out-of-bounds integer indices, too many indices, and slice step zero.",
        "- In-place assignment cases cover slice assignment, broadcast of row "
        "`(3,)`, column `(2,1)`, and 0-d scalar values into a `(2,3)` array, "
        "reversed-stride writes, empty slice assignment, float-to-int "
        "truncation, int-to-bool truthiness, and the exact broadcast-mismatch "
        "`ValueError`. View assignment cases assign through non-contiguous "
        "step/reversed views and verify both view and base mutation.",
        "",
        "## Reductions",
        "",
        "- `sum`, `prod`, `min`, `max`, `mean`, `var`, `std`, `argmin`, "
        "`argmax`, `any`, `all`, `count_nonzero` across bool/int8/16/32/64/"
        "uint8/16/32/64/float32/64, signed/unsigned wrapping bases, float NaN/"
        "inf bases, 1D keepdims, 2D `axis=None/0/1` with keepdims, negative "
        "axis, and 3D tuple axes.",
        "- Dtype rules stored per result: integer `sum`/`prod` widen to int64 "
        "(unsigned to uint64) and wrap at that width; bool `sum`/`prod` -> "
        "int64; `min`/`max` preserve input dtype; `mean`/`var`/`std` return "
        "float64 except float32 inputs stay float32; `argmin`/`argmax`/"
        "`count_nonzero` return int64; `any`/`all` return bool. Explicit "
        "`dtype=` overrides cover int8/uint8 wrapping and float32 "
        "mean/var/std.",
        "- NaN semantics: `sum`/`min`/`max`/`mean`/`var`/`std` propagate NaN; "
        "`argmin`/`argmax` return the first NaN index; `min`/`max`/`argmin`/"
        "`argmax` on empty reductions raise exact `ValueError` messages "
        "(`zero-size array to reduction operation minimum/maximum which has no "
        "identity`, `attempt to get argmin/argmax of an empty sequence`); "
        "`argmin`/`argmax` reject tuple `axis` with NumPy's exact `TypeError` "
        "(`'tuple' object cannot be interpreted as an integer`) while other "
        "reductions accept tuple axes; "
        "empty `sum` -> 0, `prod` -> 1, `any` -> false, `all` -> true, "
        "`count_nonzero` -> 0; empty-axis reductions return empty arrays when "
        "the reduced axis is non-empty (e.g. shape `(2,0)` axis 1 reduces to "
        "shape `(2,)`), and `mean`/`var`/`std` return NaN with warnings "
        "suppressed.",
        "",
        "## Sorting, unique, concatenate/stack",
        "",
        "- `sort`/`argsort` over int32/uint8/bool/float32/float64-with-NaN/"
        "±0.0/empty/single-NaN bases for `kind='stable'` and "
        "`kind='quicksort'`; 2D arrays across `axis=-1/0/None`; exact "
        "`AxisError` contract for an out-of-range axis.",
        "- `unique` covers duplicates, bool, NaN/±0.0 floats (default "
        "`equal_nan=True` collapses multiple NaNs and treats `-0.0`/`0.0` as "
        "equal while retaining the first sorted occurrence), "
        "`equal_nan=False`, `return_index`/`return_inverse`/`return_counts`, "
        "flatten default and 2D `axis=0`/`axis=1`, and empty arrays.",
        "- `concatenate`/`stack` cover 1D/2D mixed-dtype promotion, "
        "`concatenate(axis=None)`, stack positive/negative axes, and exact "
        "shape-mismatch / empty-list / stack axis `AxisError` contracts.",
        "",
        "## Reference files (NumPy 2.5.5)",
        "",
        "- `numpy/_core/src/multiarray/iterators.c`, `shape.c`, and "
        "`numpy/_core/src/multiarray/nditer_*` (broadcast dimension matching "
        "and strides); `numpy/lib/_shape_base_impl.py` (`broadcast_shapes`).",
        "- `numpy/_core/src/umath/ufunc_object.c`, "
        "`numpy/_core/src/umath/ufunc_type_resolution.c`, and "
        "`numpy/_core/src/umath/loops.c.src` / `loops_arithm_fp.dispatch.c.src` "
        " (ufunc loops, type resolution, wrapping/error behavior).",
        "- `numpy/_core/src/multiarray/mapping.c`, `item_selection.c`, and "
        "`numpy/_core/src/multiarray/preparation.c` (basic slicing, newaxis, "
        "ellipsis, assignment).",
        "- `numpy/_core/_methods.py`, `numpy/_core/fromnumeric.py`, and "
        "`numpy/_core/src/umath/ufunc_object.c` (reduction identities, dtype "
        "selection, pairwise summation); `numpy/_core/src/umath/loops_utils.h.src` "
        "for pairwise float summation helpers.",
        "- `numpy/_core/src/npysort/quicksort.cpp`, `timsort.cpp`, "
        "`heapsort.cpp`, `radixsort.cpp` (sort/argsort kinds); "
        "`numpy/lib/_arraysetops_impl.py` (`unique`); "
        "`numpy/_core/src/multiarray/multiarraymodule.c` / "
        "`numpy/_core/shape_base.py` (concatenate/stack wiring).",
        "",
        "## Exactness and tolerance caveats",
        "",
        "- Dtype promotion/result dtypes, int/uint/bool arithmetic and "
        "bitwise/logical/comparison results, overflow wrapping, shapes, "
        "slicing/indexing values, assignment, concatenate/stack shapes and "
        "values, and all exception messages are exact and cross-platform for "
        "NumPy 2.5.5.",
        "- Float comparisons, bool results of logical ops, and basic IEEE "
        "`add`/`subtract`/`multiply`/`true_divide` on float32/float64 are "
        "deterministic IEEE-754 operations under round-to-nearest (stored as "
        "exact hex, preserving signed zero, inf, and NaN). `floor_divide`/"
        "`remainder`/`power` rely on `floor`/`fmod`/`pow` libm kernels and "
        "may differ by 1 ULP or NaN payload across platforms; vectors are "
        "exact on the canonical NumPy 2.5.5 arm64 build, so use documented "
        "tolerance/same-platform checks for those float operations.",
        "- Float reductions (`sum`, `prod`, `mean`, `var`, `std`) use NumPy's "
        "pairwise summation/accumulation kernels and `sqrt` for `std`; small "
        "arrays are exact on the pinned platform, but SIMD/pairwise block "
        "ordering and libm `sqrt` rounding across builds may shift results by "
        "a few ULPs. Integer/bool reductions are exact; use tolerance for "
        "cross-platform float reduction parity.",
        "- NaN placement in `sort`/`argsort` puts all NaNs at the end, and "
        "`stable` preserves original order of equal elements and NaNs; "
        "`quicksort` tie/NaN ordering is pinned to NumPy's introsort "
        "implementation and should not be assumed stable across alternate "
        "sort algorithms. Signed-zero ordering among equal zeros is captured "
        "as oracle values.",
        "- `unique` behavior depends on the sort path (`equal_nan=True` "
        "collapses NaNs into one with first sorted index/count; `-0.0` and "
        "`0.0` compare equal and retain the first sorted representation). "
        "Counts/indices are exact for this pinned NumPy implementation.",
        "",
    ]
    return "\n".join(lines)
