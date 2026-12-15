#!/usr/bin/env python3
"""Deterministic NumPy 2.5.5 oracle generators for FFT and linear algebra.

This module is imported by ``generate_vectors.py``.  It produces two JSON
vector files plus their human-readable companion documents:

* ``vectors/fft.json`` / ``vectors/FFT.md``
* ``vectors/linalg.json`` / ``vectors/LINALG.md``

Floating-point inputs and outputs are stored as exact fixed-width big-endian
IEEE-754 bit strings: ``0x`` followed by 16 hex digits for float64/complex128
components, or 8 hex digits for float32/complex64 components.  Complex values
are stored as ``{"re": hex, "im": hex}`` pairs (or a parallel list of pairs in
``data``).  Integer arrays use decimal integers with ``encoding: "int"``.

The values are generated against NumPy 2.5.5 (pocketfft for FFT; LAPACK via
``numpy.linalg`` for linear algebra).  FFT and linalg are approximate/tolerance
eval classes, so the verifier scripts replay the vectors against the pinned
NumPy oracle and check decomposition invariants rather than only raw elements.
"""

from __future__ import annotations

import math
import struct
import warnings

import numpy as np


# ---------------------------------------------------------------------------
# Shared encoding helpers
# ---------------------------------------------------------------------------


def _float_format(dtype: np.dtype) -> tuple[str, int]:
    dtype = np.dtype(dtype)
    if dtype in (np.dtype(np.float64), np.dtype(np.complex128)):
        return ">d", 8
    if dtype in (np.dtype(np.float32), np.dtype(np.complex64)):
        return ">f", 4
    raise ValueError(f"unsupported floating dtype: {dtype}")


def _hex_bytes(raw: bytes, width: int) -> list[str]:
    return [f"0x{raw[i:i + width].hex()}" for i in range(0, len(raw), width)]


def encode_array(value) -> dict:
    """Encode a NumPy array/scalar as a JSON-safe exact array record."""
    arr = np.asarray(value)
    dtype = arr.dtype
    shape = [int(x) for x in arr.shape]
    if dtype.kind == "c":
        fmt, width = _float_format(dtype)
        re_bytes = np.ascontiguousarray(arr.real, dtype=fmt).tobytes()
        im_bytes = np.ascontiguousarray(arr.imag, dtype=fmt).tobytes()
        re_hex = _hex_bytes(re_bytes, width)
        im_hex = _hex_bytes(im_bytes, width)
        data = [{"re": r, "im": i} for r, i in zip(re_hex, im_hex)]
        return {
            "shape": shape,
            "dtype": str(dtype),
            "encoding": "ieee_be_hex_complex_pairs",
            "data": data,
        }
    if dtype.kind == "f":
        fmt, width = _float_format(dtype)
        raw = np.ascontiguousarray(arr, dtype=fmt).tobytes()
        return {
            "shape": shape,
            "dtype": str(dtype),
            "encoding": "ieee_be_hex",
            "data": _hex_bytes(raw, width),
        }
    if dtype.kind in "iu":
        return {
            "shape": shape,
            "dtype": str(dtype),
            "encoding": "int",
            "data": [int(x) for x in arr.reshape(-1)],
        }
    if dtype.kind == "b":
        return {
            "shape": shape,
            "dtype": str(dtype),
            "encoding": "bool",
            "data": [bool(x) for x in arr.reshape(-1)],
        }
    raise ValueError(f"unsupported dtype for vector encoding: {dtype}")


def _hex_to_float(text: str, fmt: str) -> float:
    raw = bytes.fromhex(text[2:])
    return struct.unpack(fmt, raw)[0]


def decode_array(record: dict) -> np.ndarray:
    """Decode an exact array record produced by :func:`encode_array`."""
    dtype = np.dtype(record["dtype"])
    shape = tuple(int(x) for x in record["shape"])
    encoding = record["encoding"]
    data = record["data"]
    expected = int(np.prod(shape, dtype=np.int64)) if shape else 1
    if len(data) != expected:
        raise ValueError(
            f"array data length {len(data)} != expected {expected} for shape {shape}"
        )
    if encoding == "int":
        return np.asarray(data, dtype=dtype).reshape(shape)
    if encoding == "bool":
        return np.asarray(data, dtype=dtype).reshape(shape)
    if encoding == "ieee_be_hex":
        fmt, _width = _float_format(dtype)
        vals = [_hex_to_float(h, fmt) for h in data]
        return np.asarray(vals, dtype=dtype).reshape(shape)
    if encoding == "ieee_be_hex_complex_pairs":
        fmt, _width = _float_format(dtype)
        re_vals = [_hex_to_float(item["re"], fmt) for item in data]
        im_vals = [_hex_to_float(item["im"], fmt) for item in data]
        part_dtype = np.float32 if dtype == np.complex64 else np.float64
        out = np.empty(shape, dtype=dtype)
        out.real = np.asarray(re_vals, dtype=part_dtype).reshape(shape)
        out.imag = np.asarray(im_vals, dtype=part_dtype).reshape(shape)
        return out
    raise ValueError(f"unknown encoding: {encoding}")


def _param_json_safe(value):
    if isinstance(value, tuple):
        return [_param_json_safe(v) for v in value]
    if isinstance(value, list):
        return [_param_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {k: _param_json_safe(v) for k, v in value.items()}
    if isinstance(value, float):
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        if math.isnan(value):
            return "nan"
    return value


# ---------------------------------------------------------------------------
# FFT vectors
# ---------------------------------------------------------------------------


FFT_LENGTHS = [1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 32, 100]
FFT_2D_SHAPES = [(2, 3), (4, 4), (3, 5)]
FFT_N_CASES = [
    (8, 3),
    (8, 5),
    (8, 7),
    (3, 5),
    (3, 7),
    (5, 3),
    (5, 7),
    (4, 3),
    (4, 5),
    (4, 7),
    (7, 3),
    (7, 5),
    (1, 3),
]
FFT_NORMS = ["backward", "forward", "ortho"]
FFT_NORM_LENGTHS = [1, 3, 4, 5, 8, 17]

FFT_TOLERANCE_POLICY = {
    "eval_class": "approximate",
    "float64_recommended_relative_tolerance": 1e-12,
    "float64_recommended_absolute_tolerance": 1e-12,
    "ulp_note": (
        "A pure Rust DFT/Cooley-Tukey/Bluestein backend can differ from "
        "NumPy's pocketfft by a few ULP times O(log n) per stage in addition "
        "to trigonometric twiddle error. Use rtol ~1e-12 (float64) plus an "
        "atol ~1e-12 for near-zero bins; for very large n or ill-scaled inputs "
        "prefer comparing relative to the output magnitude or max(||x||_1, "
        "||x||_2) * eps * log2(n)."
    ),
    "exact_cases": (
        "Length-1 fft/ifft/rfft, zero arrays, and integer-bin patterns whose "
        "twiddles are exactly +/-1, +/-i (e.g. impulses, constants, alternating "
        "+/-1 for power-of-two lengths) are exact (zero rounding) on pocketfft. "
        "Length 0 is an error contract, not an empty result, in NumPy 2.5.5."
    ),
    "platform_backend_caveats": (
        "NumPy 2.5.5 uses pocketfft (C++ header-only, sin/cos twiddles from "
        "platform libm). A pure Rust backend (DFT, radix-2/4/mixed-radix "
        "Cooley-Tukey, Bluestein for arbitrary lengths) will not be bit-identical "
        "for general inputs; compare via the tolerance class. fftshift/ifftshift, "
        "fftfreq/rfftfreq are exact index/arithmetic operations (frequencies "
        "depend on IEEE division 1/(n*d))."
    ),
}

# Cached input helpers -------------------------------------------------------


def _fft_flat_index(shape) -> np.ndarray:
    return np.arange(int(np.prod(shape)), dtype=np.float64).reshape(shape)


def _fft_real(shape) -> np.ndarray:
    idx = _fft_flat_index(shape)
    return ((idx * 7) % 11 - 5.0) / 4.0


def _fft_imag(shape) -> np.ndarray:
    idx = _fft_flat_index(shape)
    return ((idx * 5) % 9 - 4.0) / 2.0


def _fft_complex(shape) -> np.ndarray:
    return _fft_real(shape) + 1j * _fft_imag(shape)


def _fft_pattern(shape, kind: str) -> np.ndarray:
    base = np.zeros(shape, dtype=np.float64)
    if kind == "impulse":
        base.reshape(-1)[0] = 1.0
        return base
    if kind == "constant":
        return np.ones(shape, dtype=np.float64)
    if kind == "zeros":
        return base
    if kind == "alternating":
        idx = _fft_flat_index(shape)
        return np.where((idx.astype(np.int64) % 2) == 0, 1.0, -1.0)
    raise ValueError(kind)


def _fft_params_call(op: str, arr: np.ndarray, params: dict):
    fn = getattr(np.fft, op)
    return fn(arr, **params)


def _fft_case(op: str, cid: str, x: np.ndarray, params: dict, note: str | None = None) -> dict:
    out = _fft_params_call(op, x, params)
    rec = {
        "id": cid,
        "op": op,
        "input": encode_array(x),
        "params": _param_json_safe(params),
        "output": encode_array(out),
    }
    if note:
        rec["note"] = note
    return rec


def _fft_error_case(op: str, cid: str, x: np.ndarray | None, params: dict) -> dict:
    try:
        if x is None:
            getattr(np.fft, op)(**params)
        else:
            _fft_params_call(op, x, params)
    except Exception as exc:  # noqa: BLE001 - exact contract capture
        return {
            "id": cid,
            "op": op,
            "input": None if x is None else encode_array(x),
            "params": _param_json_safe(params),
            "error": {
                "type": type(exc).__name__,
                "message": str(exc),
            },
        }
    raise AssertionError(f"expected error for FFT error case {cid}")


def _gen_fft_operations() -> dict:
    ops: dict[str, list[dict]] = {}

    def add(op: str, cid: str, x: np.ndarray, params: dict, note: str | None = None):
        ops.setdefault(op, []).append(_fft_case(op, f"{op}:{cid}", x, params, note))

    # --- fft -------------------------------------------------------------
    for n in FFT_LENGTHS:
        add("fft", f"len{n}_real", _fft_real((n,)), {"axis": -1, "norm": "backward"})
        add("fft", f"len{n}_complex", _fft_complex((n,)), {"axis": -1, "norm": "backward"})
    for kind in ("impulse", "constant", "zeros", "alternating"):
        add(
            "fft",
            f"exact_len8_{kind}",
            _fft_pattern((8,), kind),
            {"axis": -1, "norm": "backward"},
            note="exact twiddle/special pattern",
        )
    add(
        "fft",
        "exact_len4_impulse_complex",
        (1.0 + 0j) * _fft_pattern((4,), "impulse"),
        {"axis": -1, "norm": "backward"},
        note="exact twiddle/special pattern",
    )
    for in_len, n in FFT_N_CASES:
        add("fft", f"n{in_len}_to_{n}_real", _fft_real((in_len,)), {"n": n, "axis": -1, "norm": "backward"})
        add("fft", f"n{in_len}_to_{n}_complex", _fft_complex((in_len,)), {"n": n, "axis": -1, "norm": "backward"})
    for norm in FFT_NORMS:
        add("fft", f"norm_{norm}_len8_real", _fft_real((8,)), {"axis": -1, "norm": norm})
        add("fft", f"norm_{norm}_len8_complex", _fft_complex((8,)), {"axis": -1, "norm": norm})
    for n in (1, 3, 4, 5, 17):
        for norm in ("forward", "ortho"):
            add("fft", f"norm_{norm}_len{n}_real", _fft_real((n,)), {"axis": -1, "norm": norm})
    for shape in FFT_2D_SHAPES:
        tag = "x".join(str(x) for x in shape)
        for axis in (0, 1, -1):
            add("fft", f"2d_{tag}_real_axis{axis}", _fft_real(shape), {"axis": axis, "norm": "backward"})
        add("fft", f"2d_{tag}_complex_axis-2", _fft_complex(shape), {"axis": -2, "norm": "backward"})
    add("fft", "3d_2x3x4_real_axis1", _fft_real((2, 3, 4)), {"axis": 1, "norm": "backward"})
    add("fft", "3d_2x3x4_complex_axis-2", _fft_complex((2, 3, 4)), {"axis": -2, "norm": "backward"})

    # --- ifft ------------------------------------------------------------
    for n in FFT_LENGTHS:
        add("ifft", f"len{n}_real", _fft_real((n,)), {"axis": -1, "norm": "backward"})
        add("ifft", f"len{n}_complex", _fft_complex((n,)), {"axis": -1, "norm": "backward"})
    for kind in ("impulse", "constant", "zeros", "alternating"):
        add(
            "ifft",
            f"exact_len8_{kind}",
            _fft_pattern((8,), kind),
            {"axis": -1, "norm": "backward"},
            note="exact twiddle/special pattern",
        )
    for in_len, n in FFT_N_CASES:
        add("ifft", f"n{in_len}_to_{n}_real", _fft_real((in_len,)), {"n": n, "axis": -1, "norm": "backward"})
        add("ifft", f"n{in_len}_to_{n}_complex", _fft_complex((in_len,)), {"n": n, "axis": -1, "norm": "backward"})
    for norm in FFT_NORMS:
        add("ifft", f"norm_{norm}_len8_real", _fft_real((8,)), {"axis": -1, "norm": norm})
        add("ifft", f"norm_{norm}_len8_complex", _fft_complex((8,)), {"axis": -1, "norm": norm})
    for n in (1, 3, 4, 5, 17):
        for norm in ("forward", "ortho"):
            add("ifft", f"norm_{norm}_len{n}_real", _fft_real((n,)), {"axis": -1, "norm": norm})
    for shape in FFT_2D_SHAPES:
        tag = "x".join(str(x) for x in shape)
        for axis in (0, 1, -1):
            add("ifft", f"2d_{tag}_complex_axis{axis}", _fft_complex(shape), {"axis": axis, "norm": "backward"})
        add("ifft", f"2d_{tag}_real_axis-2", _fft_real(shape), {"axis": -2, "norm": "backward"})
    add("ifft", "3d_2x3x4_complex_axis1", _fft_complex((2, 3, 4)), {"axis": 1, "norm": "backward"})

    # --- rfft ------------------------------------------------------------
    for n in FFT_LENGTHS:
        add("rfft", f"len{n}_real", _fft_real((n,)), {"axis": -1, "norm": "backward"})
    for kind in ("impulse", "constant", "zeros", "alternating"):
        add(
            "rfft",
            f"exact_len8_{kind}",
            _fft_pattern((8,), kind),
            {"axis": -1, "norm": "backward"},
            note="exact twiddle/special pattern",
        )
    for in_len, n in FFT_N_CASES:
        add("rfft", f"n{in_len}_to_{n}", _fft_real((in_len,)), {"n": n, "axis": -1, "norm": "backward"})
    for norm in FFT_NORMS:
        add("rfft", f"norm_{norm}_len8", _fft_real((8,)), {"axis": -1, "norm": norm})
    for n in (1, 3, 4, 5, 17):
        for norm in ("forward", "ortho"):
            add("rfft", f"norm_{norm}_len{n}", _fft_real((n,)), {"axis": -1, "norm": norm})
    for shape in FFT_2D_SHAPES:
        tag = "x".join(str(x) for x in shape)
        for axis in (0, 1, -1):
            add("rfft", f"2d_{tag}_axis{axis}", _fft_real(shape), {"axis": axis, "norm": "backward"})
    add("rfft", "3d_2x3x4_axis1", _fft_real((2, 3, 4)), {"axis": 1, "norm": "backward"})

    # --- irfft -----------------------------------------------------------
    for n in FFT_LENGTHS:
        spec = np.fft.rfft(_fft_real((n,)))
        if n > 1:
            add("irfft", f"inverse_len{n}_default_n", spec, {"axis": -1, "norm": "backward"})
        add("irfft", f"inverse_len{n}_n{n}", spec, {"n": n, "axis": -1, "norm": "backward"})
    spec8 = np.fft.rfft(_fft_real((8,)))
    for n in (1, 2, 3, 5, 6, 7, 10):
        add("irfft", f"spec_len8_to_{n}", spec8, {"n": n, "axis": -1, "norm": "backward"})
    for src_len in (3, 4, 5, 7, 8):
        spec = np.fft.rfft(_fft_real((src_len,)))
        for n in (3, 5, 7):
            add(
                "irfft",
                f"src{src_len}_to_n{n}",
                spec,
                {"n": n, "axis": -1, "norm": "backward"},
            )
    for norm in FFT_NORMS:
        add("irfft", f"norm_{norm}_len8", spec8, {"n": 8, "axis": -1, "norm": norm})
        spec5 = np.fft.rfft(_fft_real((5,)))
        add("irfft", f"norm_{norm}_len5", spec5, {"n": 5, "axis": -1, "norm": norm})
    for shape in FFT_2D_SHAPES:
        tag = "x".join(str(x) for x in shape)
        x = _fft_real(shape)
        for axis in (0, 1, -1):
            spec = np.fft.rfft(x, axis=axis)
            add(
                "irfft",
                f"roundtrip_2d_{tag}_axis{axis}",
                spec,
                {"n": shape[axis], "axis": axis, "norm": "backward"},
            )
    add("irfft", "exact_len8_impulse_n8", np.fft.rfft(_fft_pattern((8,), "impulse")), {"n": 8, "axis": -1, "norm": "backward"}, note="exact twiddle/special pattern")
    add("irfft", "exact_len8_zeros_n8", np.fft.rfft(_fft_pattern((8,), "zeros")), {"n": 8, "axis": -1, "norm": "backward"}, note="exact twiddle/special pattern")

    # --- fft2 ------------------------------------------------------------
    for shape in FFT_2D_SHAPES:
        tag = "x".join(str(x) for x in shape)
        add("fft2", f"{tag}_real_default", _fft_real(shape), {"axes": (-2, -1), "norm": "backward"})
        add("fft2", f"{tag}_complex_default", _fft_complex(shape), {"axes": (-2, -1), "norm": "backward"})
        for axes in ((0, 1), (1, 0)):
            add("fft2", f"{tag}_real_axes{axes[0]}{axes[1]}", _fft_real(shape), {"axes": axes, "norm": "backward"})
    for shape, s in [((4, 4), (2, 3)), ((4, 4), (3, 5)), ((4, 4), (5, 3)), ((2, 3), (4, 5)), ((2, 3), (1, 2)), ((3, 5), (2, 4))]:
        tag = "x".join(str(x) for x in shape)
        stag = "x".join(str(x) for x in s)
        add("fft2", f"{tag}_s{stag}_real", _fft_real(shape), {"s": s, "axes": (-2, -1), "norm": "backward"})
    for norm in FFT_NORMS:
        add("fft2", f"norm_{norm}_2x3_real", _fft_real((2, 3)), {"axes": (-2, -1), "norm": norm})
        add("fft2", f"norm_{norm}_2x3_complex", _fft_complex((2, 3)), {"axes": (-2, -1), "norm": norm})

    # --- ifft2 -----------------------------------------------------------
    for shape in FFT_2D_SHAPES:
        tag = "x".join(str(x) for x in shape)
        add("ifft2", f"{tag}_complex_default", _fft_complex(shape), {"axes": (-2, -1), "norm": "backward"})
        add("ifft2", f"{tag}_real_default", _fft_real(shape), {"axes": (-2, -1), "norm": "backward"})
        for axes in ((0, 1), (1, 0)):
            add("ifft2", f"{tag}_complex_axes{axes[0]}{axes[1]}", _fft_complex(shape), {"axes": axes, "norm": "backward"})
    for shape, s in [((4, 4), (2, 3)), ((4, 4), (3, 5)), ((2, 3), (4, 5)), ((3, 5), (2, 4))]:
        tag = "x".join(str(x) for x in shape)
        stag = "x".join(str(x) for x in s)
        add("ifft2", f"{tag}_s{stag}_complex", _fft_complex(shape), {"s": s, "axes": (-2, -1), "norm": "backward"})
    for norm in FFT_NORMS:
        add("ifft2", f"norm_{norm}_2x3_complex", _fft_complex((2, 3)), {"axes": (-2, -1), "norm": norm})

    # --- fftn / ifftn ----------------------------------------------------
    for n in (1, 4, 5, 7):
        add("fftn", f"1d_len{n}_real", _fft_real((n,)), {"norm": "backward"})
        add("ifftn", f"1d_len{n}_complex", _fft_complex((n,)), {"norm": "backward"})
    for shape in ((2, 3), (4, 4), (2, 2, 3), (2, 3, 2)):
        tag = "x".join(str(x) for x in shape)
        add("fftn", f"{tag}_real_default", _fft_real(shape), {"norm": "backward"})
        add("fftn", f"{tag}_complex_default", _fft_complex(shape), {"norm": "backward"})
        add("ifftn", f"{tag}_complex_default", _fft_complex(shape), {"norm": "backward"})
        add("ifftn", f"{tag}_real_default", _fft_real(shape), {"norm": "backward"})
    for axes in ((0, 1, 2), (2, 0), (1,)):
        tag = "".join(str(a) for a in axes)
        add("fftn", f"3d_2x3x2_real_axes{tag}", _fft_real((2, 3, 2)), {"axes": axes, "norm": "backward"})
        add("ifftn", f"3d_2x3x2_complex_axes{tag}", _fft_complex((2, 3, 2)), {"axes": axes, "norm": "backward"})
    for axes, s in [((2, 0), (3, 2)), ((0, 1), (1, 4)), ((1,), (4,))]:
        tag = "".join(str(a) for a in axes)
        stag = "x".join(str(x) for x in s)
        add("fftn", f"3d_2x3x2_real_axes{tag}_s{stag}", _fft_real((2, 3, 2)), {"axes": axes, "s": s, "norm": "backward"})
        add("ifftn", f"3d_2x3x2_complex_axes{tag}_s{stag}", _fft_complex((2, 3, 2)), {"axes": axes, "s": s, "norm": "backward"})
    for norm in FFT_NORMS:
        add("fftn", f"norm_{norm}_2x3_real", _fft_real((2, 3)), {"norm": norm})
        add("ifftn", f"norm_{norm}_2x3_complex", _fft_complex((2, 3)), {"norm": norm})
        add("fftn", f"norm_{norm}_2x2x3_complex", _fft_complex((2, 2, 3)), {"norm": norm})
        add("ifftn", f"norm_{norm}_2x2x3_real", _fft_real((2, 2, 3)), {"norm": norm})

    # --- fftshift / ifftshift -------------------------------------------
    for n in FFT_LENGTHS:
        add("fftshift", f"len{n}_real", _fft_real((n,)), {"axes": None})
        add("ifftshift", f"len{n}_real", _fft_real((n,)), {"axes": None})
    for n in (4, 5, 8):
        add("fftshift", f"len{n}_complex", _fft_complex((n,)), {"axes": None})
        add("ifftshift", f"len{n}_complex", _fft_complex((n,)), {"axes": None})
    add("fftshift", "len0_empty", np.array([], dtype=np.float64), {"axes": None})
    add("ifftshift", "len0_empty", np.array([], dtype=np.float64), {"axes": None})
    add("fftshift", "exact_len8_alternating", _fft_pattern((8,), "alternating"), {"axes": None})
    add("ifftshift", "exact_len8_alternating", _fft_pattern((8,), "alternating"), {"axes": None})
    for shape in FFT_2D_SHAPES:
        tag = "x".join(str(x) for x in shape)
        for axes in (None, 0, 1, -1, (0, 1)):
            atag = "None" if axes is None else ("".join(str(a) for a in axes) if isinstance(axes, tuple) else str(axes))
            add("fftshift", f"2d_{tag}_real_axes{atag}", _fft_real(shape), {"axes": axes})
            add("ifftshift", f"2d_{tag}_real_axes{atag}", _fft_real(shape), {"axes": axes})
    for axes in (None, 1, (0, 1), (0, 2), (1, 2)):
        atag = "None" if axes is None else ("".join(str(a) for a in axes) if isinstance(axes, tuple) else str(axes))
        add("fftshift", f"3d_2x3x4_complex_axes{atag}", _fft_complex((2, 3, 4)), {"axes": axes})
        add("ifftshift", f"3d_2x3x4_real_axes{atag}", _fft_real((2, 3, 4)), {"axes": axes})

    return ops


def _gen_fft_errors() -> list[dict]:
    errs: list[dict] = []
    x3 = np.array([1.25, -0.5, 2.0], dtype=np.float64)
    x2d = _fft_real((2, 3))
    c3 = np.array([1.0 + 2.0j, -0.5 + 0.25j, 0.0 - 1.0j], dtype=np.complex128)
    empty = np.array([], dtype=np.float64)
    spec_empty = np.array([], dtype=np.complex128)
    spec1 = np.array([1.0 + 0.5j], dtype=np.complex128)
    spec3 = np.array([1.0 + 0.5j, -0.25 + 1.0j, 2.0 - 0.5j], dtype=np.complex128)

    def add(cid, op, x, params):
        errs.append(_fft_error_case(op, cid, x, params))

    add("fft_n_negative", "fft", x3, {"n": -1})
    add("fft_n_zero", "fft", x3, {"n": 0})
    add("fft_empty", "fft", empty, {})
    add("fft_axis_oob_1d", "fft", x3, {"axis": 2})
    add("fft_axis_oob_2d", "fft", x2d, {"axis": 2})
    add("fft_axis_none", "fft", x2d, {"axis": None})
    add("fft_bad_norm", "fft", x3, {"norm": "bad"})
    add("ifft_n_negative", "ifft", x3, {"n": -1})
    add("ifft_n_zero", "ifft", x3, {"n": 0})
    add("ifft_empty", "ifft", empty, {})
    add("ifft_axis_oob", "ifft", x2d, {"axis": 2})
    add("ifft_bad_norm", "ifft", x3, {"norm": "bad"})
    add("rfft_n_negative", "rfft", x3, {"n": -1})
    add("rfft_n_zero", "rfft", x3, {"n": 0})
    add("rfft_empty", "rfft", empty, {})
    add("rfft_complex_input", "rfft", c3, {})
    add("rfft_axis_oob", "rfft", x2d, {"axis": 2})
    add("rfft_bad_norm", "rfft", x3, {"norm": "bad"})
    add("irfft_empty_default_n", "irfft", spec_empty, {})
    add("irfft_empty_n0", "irfft", spec_empty, {"n": 0})
    add("irfft_len1_default_n", "irfft", spec1, {})
    add("irfft_n_negative", "irfft", spec3, {"n": -1})
    add("irfft_n_zero", "irfft", spec3, {"n": 0})
    add("irfft_axis_oob", "irfft", np.ones((2, 3), dtype=np.complex128), {"axis": 2})
    add("irfft_bad_norm", "irfft", spec3, {"norm": "bad"})
    add("fft2_1d_input", "fft2", x3, {})
    add("fft2_axes_oob", "fft2", x2d, {"axes": (0, 2)})
    add("fft2_bad_norm", "fft2", x2d, {"norm": "bad"})
    add("fftn_bad_norm", "fftn", x2d, {"norm": "bad"})
    add("ifftn_axes_oob", "ifftn", x2d, {"axes": (0, 2)})
    add("fftshift_axis_oob_1d", "fftshift", x3, {"axes": 2})
    add("fftshift_axis_oob_2d", "fftshift", x2d, {"axes": 2})
    add("fftshift_axes_len_mismatch", "fftshift", x2d, {"axes": (0, 1, 2)})
    add("ifftshift_axis_oob_2d", "ifftshift", x2d, {"axes": 2})
    add("ifftshift_axes_oob_tuple", "ifftshift", x2d, {"axes": (0, 2)})
    add("fftfreq_n_zero", "fftfreq", None, {"n": 0})
    add("fftfreq_n_negative", "fftfreq", None, {"n": -1})
    add("fftfreq_d_zero", "fftfreq", None, {"n": 4, "d": 0.0})
    add("rfftfreq_n_zero", "rfftfreq", None, {"n": 0})
    add("rfftfreq_d_zero", "rfftfreq", None, {"n": 4, "d": 0.0})
    return errs


def _gen_fft_ops_with_params() -> dict:
    ops = _gen_fft_operations()

    def add_freq(op: str, cid: str, n: int, d: float):
        out = getattr(np.fft, op)(n, d=d)
        ops.setdefault(op, []).append(
            {
                "id": f"{op}:{cid}",
                "op": op,
                "input": None,
                "params": _param_json_safe({"n": n, "d": d}),
                "output": encode_array(out),
            }
        )

    for n in FFT_LENGTHS:
        add_freq("fftfreq", f"n{n}_d1", n, 1.0)
        add_freq("rfftfreq", f"n{n}_d1", n, 1.0)
    for n in (1, 2, 3, 4, 5, 7, 8, 16, 17, 32):
        for d in (0.5, 2.0):
            add_freq("fftfreq", f"n{n}_d{d}", n, d)
            add_freq("rfftfreq", f"n{n}_d{d}", n, d)
    add_freq("fftfreq", "n8_d025", 8, 0.25)
    add_freq("rfftfreq", "n8_d025", 8, 0.25)
    # NumPy 2.5.5 quirk: rfftfreq(-1) returns an empty array rather than
    # raising, unlike fftfreq(-1).
    add_freq("rfftfreq", "n_negative_returns_empty", -1, 1.0)
    return ops


def gen_fft_vectors() -> dict:
    ops = _gen_fft_ops_with_params()
    errors = _gen_fft_errors()
    coverage = {
        "operations": {op: len(cases) for op, cases in ops.items()},
        "total_cases": sum(len(cases) for cases in ops.values()),
        "error_contracts": len(errors),
        "transform_lengths": list(FFT_LENGTHS),
        "transform_2d_shapes": [list(s) for s in FFT_2D_SHAPES],
        "n_truncation_padding_pairs": [list(p) for p in FFT_N_CASES],
        "norms": list(FFT_NORMS),
        "functions_covered": sorted(list(ops.keys())),
    }
    return {
        "schema_version": 1,
        "numpy_version": np.__version__,
        "description": (
            "Deterministic NumPy 2.5.5 FFT oracle vectors: 1D/2D/ND fft/ifft/"
            "rfft/irfft/fft2/ifft2/fftn/ifftn transforms, fftshift/ifftshift, "
            "fftfreq/rfftfreq, fixed deterministic real/complex input sets, "
            "truncation/padding sizes, axes/norm modes, exact IEEE hex "
            "input/outputs, and exact error contracts."
        ),
        "encoding": {
            "real_arrays": (
                "shape + dtype + encoding='ieee_be_hex' + data list of fixed-width "
                "big-endian IEEE-754 hex strings (16 nibbles float64, 8 float32)."
            ),
            "complex_arrays": (
                "shape + dtype + encoding='ieee_be_hex_complex_pairs' + data list "
                "of {'re': hex, 'im': hex} pairs in C order; components use the "
                "precision of complex128 (16 nibbles) or complex64 (8 nibbles)."
            ),
            "params": (
                "JSON-normalized kwargs passed to the public np.fft function. "
                "Tuple-valued axes/s parameters appear as JSON lists and should be "
                "converted back to tuples when replaying. fftfreq/rfftfreq cases "
                "have input=null and pass n/d as keyword arguments."
            ),
            "error_contracts": (
                "Each error record stores op, optional input array, params, and "
                "the exact exception class name and message raised by NumPy 2.5.5."
            ),
        },
        "tolerance_policy": FFT_TOLERANCE_POLICY,
        "operations": ops,
        "error_contracts": errors,
        "coverage": coverage,
    }


def render_fft_summary(obj: dict) -> str:
    cov = obj["coverage"]
    pol = obj["tolerance_policy"]
    lines = [
        "# FFT oracle vectors",
        "",
        "Generated by `generate_fft_linalg.py` (called from "
        "`generate_vectors.py`) against NumPy "
        f"{obj['numpy_version']}. Source data: `vectors/fft.json` "
        "(schema version 1).",
        "",
        "## Coverage",
        "",
        f"- Total successful transform/frequency cases: {cov['total_cases']}.",
        f"- Error-contract cases: {cov['error_contracts']}.",
        "- Transform lengths: "
        + ", ".join(f"`{n}`" for n in cov["transform_lengths"])
        + ".",
        "- 2D shapes: "
        + ", ".join(f"`{tuple(s)}`" for s in cov["transform_2d_shapes"])
        + ".",
        "- Norms: "
        + ", ".join(f"`{n}`" for n in cov["norms"])
        + ".",
        "- Arbitrary-n truncation/padding `(input_len -> n)` pairs: "
        + ", ".join(
            f"`{p[0]}->{p[1]}`" for p in cov["n_truncation_padding_pairs"]
        )
        + ".",
        "",
        "| operation | cases |",
        "|---|---:|",
    ]
    for op, count in cov["operations"].items():
        lines.append(f"| `np.fft.{op}` | {count} |")
    lines.extend(
        [
            "",
            "## Encoding",
            "",
            "- Real inputs/outputs: `shape`, `dtype`, "
            "`encoding=\"ieee_be_hex\"`, and `data` as exact fixed-width "
            "big-endian IEEE-754 bit hex strings (`0x` + 16 nibbles for "
            "float64, 8 for float32).",
            "- Complex inputs/outputs: `encoding="
            "\"ieee_be_hex_complex_pairs\"` and `data` as C-order pairs "
            "`{\"re\": hex, \"im\": hex}` (complex128 components use 16 "
            "nibbles; complex64 uses 8).",
            "- Inputs record exact bit patterns; deterministic real inputs use "
            "the dyadic formula `((i*7) % 11 - 5)/4` and imaginary inputs use "
            "`((i*5) % 9 - 4)/2`, plus impulse/constant/zero/alternating "
            "special patterns.",
            "- `params` stores the kwargs used to call the public function; "
            "JSON lists for `axes`/`s` should be converted to tuples when "
            "replaying. `fftfreq`/`rfftfreq` cases have `input: null` and pass "
            "`n`/`d` directly.",
            "",
            "## Operations covered",
            "",
            "- `fft`/`ifft`: lengths 1,2,3,4,5,7,8,15,16,17,32,100 on real and "
            "complex deterministic inputs; explicit `n=3/5/7` truncation and "
            "padding cases (plus other input lengths); `norm` backward/forward/"
            "ortho; 2D axis choices 0/1/-1/-2 and a 3D axis case.",
            "- `rfft`/`irfft`: real inputs across all lengths, complex "
            "half-spectra from `rfft` and explicit `irfft(..., n=...)` "
            "truncation/padding (including odd lengths where the default "
            "`2*(m-1)` differs from the original length, and length-1 requiring "
            "explicit `n=1`); norms and 2D axis roundtrips.",
            "- `fft2`/`ifft2`: shapes (2,3), (4,4), (3,5), real/complex, "
            "default/swapped axes, explicit `s` truncation/padding, norms.",
            "- `fftn`/`ifftn`: 1D, 2D, 3D shapes, explicit axes tuples, `s` "
            "with explicit axes, and all norm modes.",
            "- `fftshift`/`ifftshift`: all transform lengths, empty length 0, "
            "2D/3D axis `None`/int/tuple choices, complex inputs.",
            "- `fftfreq`/`rfftfreq`: all lengths and sample spacings "
            "`d=1,0.5,2,0.25` (output is float64).",
            "",
            "## Error contracts",
            "",
            "Recorded with exact exception class and message: invalid `n<=0` "
            "and empty-array transforms (`ValueError: Invalid number of FFT "
            "data points (...) specified.`), `irfft` default `n=0` for a "
            "1-point spectrum and empty spectra, complex input to `rfft`, "
            "out-of-range/deprecated `axis=None`, invalid `norm` values, "
            "`fft2` on 1D arrays, out-of-range `axes`, `fftshift`/`ifftshift` "
            "axis errors, and `fftfreq`/`rfftfreq` zero/negative `n` or `d=0`.",
            "",
            "## Tolerance and exactness guidance",
            "",
            f"- Eval class: **{pol['eval_class']}**.",
            f"- Recommended float64 relative tolerance: "
            f"`{pol['float64_recommended_relative_tolerance']}`; absolute "
            f"tolerance for near-zero bins: "
            f"`{pol['float64_recommended_absolute_tolerance']}`.",
            f"- {pol['ulp_note']}",
            f"- Exact cases: {pol['exact_cases']}",
            f"- Platform/backend caveats: {pol['platform_backend_caveats']}",
            "",
            "## Reference files (NumPy 2.5.5)",
            "",
            "- `numpy/fft/_pocketfft.py` and `numpy/fft/_pocketfft_umath.c` "
            "(public wrappers, axes/n/s validation, norm scaling, rfft/irfft "
            "half-spectrum handling).",
            "- `numpy/fft/pocketfft/pocketfft_hdronly.h` (mixed-radix "
            "Cooley-Tukey/Bluestein implementation, twiddle generation).",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Linear algebra vectors
# ---------------------------------------------------------------------------


LINALG_FLOAT64_TOLERANCE = {"rtol": 1e-12, "atol": 1e-12}
LINALG_FLOAT32_TOLERANCE = {"rtol": 1e-5, "atol": 1e-6}
LINALG_ILL_CONDITIONED_TOLERANCE = {"rtol": 1e-6, "atol": 1e-8}

LINALG_TOLERANCE_POLICY = {
    "eval_class": "approximate",
    "float64": LINALG_FLOAT64_TOLERANCE,
    "float32": LINALG_FLOAT32_TOLERANCE,
    "ill_conditioned": LINALG_ILL_CONDITIONED_TOLERANCE,
    "int_inputs": (
        "Integer matrices are converted by NumPy to float64 for solve/inv/det/"
        "slogdet/cholesky/qr/svd/eig/eigh/norm and use float64 tolerances; "
        "matrix_power and matmul/dot/transpose preserve integer dtypes and use "
        "exact integer comparison."
    ),
    "tolerance_guidance": (
        "For unique-output operations (solve, inv, det, slogdet, cholesky, "
        "norm, matrix_power, matmul, dot, transpose), compare stored values "
        "with the documented per-case tolerance. Use rtol=1e-12, atol=1e-12 "
        "for float64 and rtol=1e-5, atol=1e-6 for float32 on well-conditioned "
        "matrices. Ill-conditioned fixtures (ill_cond_3, hilbert_3) carry "
        "rtol=1e-6, atol=1e-8; a cross-backend implementation should scale "
        "tolerance with cond(A)*eps (and for solve/inv check the residual "
        "A@x-b or A@inv(A)-I as well)."
    ),
    "invariant_guidance": (
        "LAPACK does not uniquely fix eigenvector/singular-vector/Q/R signs, "
        "eigenvalue or singular-value ordering, or the orthogonal complement "
        "basis in complete QR/SVD. For qr/svd/eig/eigh cases, verify the "
        "stored outputs satisfy their documented invariants (A=Q@R, "
        "Q^T@Q=I with R upper triangular; A=U@diag(s)@Vh with U/Vh orthonormal "
        "and s descending nonnegative; A@V=V@diag(w) and ||A@v_j-w_j*v_j|| "
        "small with unit-norm eigenvectors; eigh eigenvalues ascending and "
        "A@V=V@diag(w)) rather than requiring element-wise equality with "
        "NumPy's chosen signs/order. Singular values and eigenvalues are "
        "compared up to tolerance/ordering as noted per case."
    ),
    "branch_cases": (
        "Singular/rank-deficient matrices: inv/solve/matrix_power with "
        "negative power raise LinAlgError('Singular matrix'); cholesky on "
        "indefinite or singular matrices raises LinAlgError('Matrix is not "
        "positive definite'); det returns 0/tiny; slogdet returns sign=0 and "
        "logabsdet=-inf; svd works and returns zero/tiny singular values; "
        "eig/eigh return zero eigenvalues. Empty (0,0) matrices are covered "
        "for inv/det/slogdet/cholesky/qr/svd/eig/eigh/norm/matrix_power where "
        "NumPy supports them. Non-square inputs raise exact shape errors for "
        "operations requiring square matrices. np.linalg.eig in NumPy 2.5.5 "
        "returns complex eigenvalues/eigenvectors even when imaginary parts "
        "are zero (complex128 for float64/int, complex64 for float32)."
    ),
}


def _make_matrices() -> dict[str, np.ndarray]:
    f64 = np.float64
    f32 = np.float32
    i64 = np.int64
    mats: dict[str, np.ndarray] = {}
    mats["m1_f64"] = np.array([[3.0]], dtype=f64)
    mats["m1_int"] = np.array([[3]], dtype=i64)
    mats["m1_f32"] = np.array([[3.0]], dtype=f32)
    mats["m2_f64"] = np.array([[4.0, 7.0], [2.0, 6.0]], dtype=f64)
    mats["m2_int"] = np.array([[4, 7], [2, 6]], dtype=i64)
    mats["m2_f32"] = np.array([[4.0, 7.0], [2.0, 6.0]], dtype=f32)
    mats["spd_2_f64"] = np.array([[4.0, 2.0], [2.0, 5.0]], dtype=f64)
    mats["spd_2_int"] = np.array([[4, 2], [2, 5]], dtype=i64)
    mats["spd_2_f32"] = np.array([[4.0, 2.0], [2.0, 5.0]], dtype=f32)
    mats["spd_3_f64"] = np.array(
        [[2.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 2.0]], dtype=f64
    )
    mats["spd_3_int"] = np.array(
        [[2, -1, 0], [-1, 2, -1], [0, -1, 2]], dtype=i64
    )
    mats["spd_3_f32"] = np.array(
        [[2.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 2.0]], dtype=f32
    )
    mats["spd_4_f64"] = np.array(
        [
            [10.0, 1.0, 2.0, 0.0],
            [1.0, 12.0, 1.0, 2.0],
            [2.0, 1.0, 14.0, 1.0],
            [0.0, 2.0, 1.0, 9.0],
        ],
        dtype=f64,
    )
    mats["spd_4_f32"] = mats["spd_4_f64"].astype(f32)
    mats["identity_3"] = np.eye(3, dtype=f64)
    mats["identity_3_int"] = np.eye(3, dtype=i64)
    mats["diag_mixed_3"] = np.diag([2.0, -3.0, 5.0]).astype(f64)
    mats["diag_pos_4"] = np.diag([2.0, 3.0, 5.0, 0.5]).astype(f64)
    mats["diag_pos_4_f32"] = mats["diag_pos_4"].astype(f32)
    mats["nonsym_3_f64"] = np.array(
        [[3.0, 1.0, 0.0], [0.0, 2.0, 1.0], [1.0, 0.0, 1.0]], dtype=f64
    )
    mats["nonsym_3_f32"] = mats["nonsym_3_f64"].astype(f32)
    mats["nonsym_3_int"] = np.array([[3, 1, 0], [0, 2, 1], [1, 0, 1]], dtype=i64)
    mats["rot_2_f64"] = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=f64)
    mats["sym_indef_2_f64"] = np.array([[0.0, 2.0], [2.0, 0.0]], dtype=f64)
    mats["rect_2x3_f64"] = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=f64)
    mats["rect_2x3_f32"] = mats["rect_2x3_f64"].astype(f32)
    mats["rect_2x3_int"] = np.array([[1, 2, 3], [4, 5, 6]], dtype=i64)
    mats["rect_3x2_f64"] = np.array(
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=f64
    )
    mats["rect_2x4_f64"] = np.array(
        [[1.0, -2.0, 0.0, 3.0], [2.0, 1.0, -1.0, 0.0]], dtype=f64
    )
    mats["rect_4x2_f64"] = np.array(
        [[1.0, 2.0], [-2.0, 1.0], [0.0, -1.0], [3.0, 0.0]], dtype=f64
    )
    mats["sing_2_f64"] = np.array([[1.0, 2.0], [2.0, 4.0]], dtype=f64)
    mats["sing_2_f32"] = mats["sing_2_f64"].astype(f32)
    mats["sing_2_int"] = np.array([[1, 2], [2, 4]], dtype=i64)
    mats["sing_3_f64"] = np.array(
        [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [1.0, 0.0, 1.0]], dtype=f64
    )
    mats["ill_cond_3_f64"] = np.diag([1.0, 1e-8, 1e-4]).astype(f64)
    mats["hilbert_3_f64"] = np.array(
        [[1.0 / (i + j + 1) for j in range(3)] for i in range(3)], dtype=f64
    )
    mats["empty_0"] = np.empty((0, 0), dtype=f64)
    mats["empty_0x3"] = np.empty((0, 3), dtype=f64)
    mats["empty_3x0"] = np.empty((3, 0), dtype=f64)
    mats["vec1_f64"] = np.array([3.5], dtype=f64)
    mats["vec2_f64"] = np.array([1.0, -2.0], dtype=f64)
    mats["vec3_f64"] = np.array([1.5, -2.5, 3.0], dtype=f64)
    mats["vec4_f64"] = np.array([1.0, 2.0, -1.0, 0.5], dtype=f64)
    mats["vec5_f64"] = np.array([3.0, -4.0, 0.0, 0.5, -1.25], dtype=f64)
    mats["vec_zero_3"] = np.zeros(3, dtype=f64)
    mats["vec3_int"] = np.array([3, -4, 0], dtype=i64)
    mats["vec1_int"] = np.array([-7], dtype=i64)
    mats["vec3_f32"] = np.array([1.5, -2.5, 3.0], dtype=f32)
    mats["vec2_f32"] = np.array([1.0, -2.0], dtype=f32)
    mats["vec3_f64_b"] = np.array([2.0, -1.0, 0.5], dtype=f64)
    mats["vec2_f64_b"] = np.array([-0.5, 1.25], dtype=f64)
    mats["rhs_2_f64"] = np.array([1.0, 2.0], dtype=f64)

    # Small 3D arrays for batched matmul/dot tests.
    def pattern(shape, dtype, offset):
        idx = np.arange(int(np.prod(shape)), dtype=np.int64).reshape(shape)
        vals = ((idx * 3 + offset) % 7) - 3
        if np.dtype(dtype).kind in "iu":
            return vals.astype(dtype)
        return (vals.astype(np.float64) / 2.0).astype(dtype)

    mats["a3_f64"] = pattern((2, 2, 3), f64, 0)
    mats["b3_f64"] = pattern((2, 3, 2), f64, 1)
    mats["c3_f64"] = pattern((2, 3, 2), f64, 2)
    mats["a3_f32"] = pattern((2, 2, 3), f32, 0)
    mats["b3_f32"] = pattern((2, 3, 2), f32, 1)
    mats["a3_int"] = pattern((2, 2, 3), i64, 0)
    mats["b3_int"] = pattern((2, 3, 2), i64, 1)
    mats["t3d_f64"] = pattern((2, 3, 4), f64, 3)
    mats["t3d_f32"] = pattern((2, 3, 4), f32, 3)
    mats["t3d_int"] = pattern((2, 3, 4), i64, 3)
    mats["t2d_f64"] = pattern((2, 3), f64, 1)
    mats["t2d_f32"] = pattern((2, 3), f32, 1)
    mats["t2d_int"] = pattern((2, 3), i64, 1)
    return mats


LINALG_FIXTURES = _make_matrices()

ILL_CONDITIONED_LABELS = {"ill_cond_3_f64", "hilbert_3_f64"}


def _matrix(label: str) -> np.ndarray:
    return LINALG_FIXTURES[label]


def _linalg_dtype_precision(dtype_str: str) -> str:
    if dtype_str in ("float32", "complex64"):
        return "float32"
    return "float64"


def _tolerance_for(dtype_str: str, ill: bool = False) -> dict:
    precision = _linalg_dtype_precision(dtype_str)
    if precision == "float32":
        tol = dict(LINALG_FLOAT32_TOLERANCE)
    else:
        tol = dict(LINALG_FLOAT64_TOLERANCE)
        if ill:
            tol = dict(LINALG_ILL_CONDITIONED_TOLERANCE)
    return tol


def _call_linalg(op: str, inputs: dict[str, np.ndarray], params: dict):
    if op == "solve":
        return np.linalg.solve(inputs["a"], inputs["b"])
    if op == "inv":
        return np.linalg.inv(inputs["a"])
    if op == "det":
        return np.linalg.det(inputs["a"])
    if op == "slogdet":
        return np.linalg.slogdet(inputs["a"])
    if op == "cholesky":
        return np.linalg.cholesky(inputs["a"], upper=params.get("upper", False))
    if op == "qr":
        return np.linalg.qr(inputs["a"], mode=params.get("mode", "reduced"))
    if op == "svd":
        return np.linalg.svd(
            inputs["a"],
            full_matrices=params.get("full_matrices", True),
            compute_uv=params.get("compute_uv", True),
        )
    if op == "eig":
        return np.linalg.eig(inputs["a"])
    if op == "eigh":
        return np.linalg.eigh(inputs["a"], UPLO=params.get("UPLO", "L"))
    if op == "norm":
        return np.linalg.norm(inputs["x"], ord=_decode_norm_ord(params.get("ord")))
    if op == "matrix_power":
        return np.linalg.matrix_power(inputs["a"], params["n"])
    if op == "matmul":
        return np.matmul(inputs["a"], inputs["b"])
    if op == "matmul_operator":
        return inputs["a"] @ inputs["b"]
    if op == "dot":
        return np.dot(inputs["a"], inputs["b"])
    if op == "transpose":
        axes = params.get("axes")
        if axes is not None:
            axes = tuple(axes)
        return np.transpose(inputs["x"], axes=axes)
    raise ValueError(f"unknown linalg op: {op}")


def _decode_norm_ord(value):
    if value == "inf":
        return np.inf
    if value == "-inf":
        return -np.inf
    if value == "None":
        return None
    return value


def _encode_norm_ord(value):
    if value is None:
        return None
    if isinstance(value, float):
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
    return value


def _linalg_case(
    op: str,
    cid: str,
    input_specs: list[tuple[str, str]],
    params: dict,
    output_names: tuple[str, ...] | str,
    check: str,
    note: str | None = None,
) -> dict:
    inputs = {name: _matrix(label) for name, label in input_specs}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _call_linalg(op, inputs, params)
    if isinstance(output_names, str):
        output_names = (output_names,)
        result_tuple = (result,)
    else:
        if not isinstance(result, tuple):
            raise AssertionError(f"{op} {cid}: expected tuple result")
        result_tuple = result
    assert len(result_tuple) == len(output_names), (op, cid, len(result_tuple), output_names)
    outputs = {
        name: encode_array(value) for name, value in zip(output_names, result_tuple)
    }
    inherited = any(
        label in ILL_CONDITIONED_LABELS for _name, label in input_specs
    )
    main_output = outputs[output_names[0]]
    if check == "tolerance":
        tol = _tolerance_for(main_output["dtype"], ill=inherited)
    elif check in (
        "qr_invariants",
        "svd_invariants",
        "eig_invariants",
        "eigh_invariants",
    ):
        tol = _tolerance_for(main_output["dtype"], ill=inherited)
    else:
        tol = None
    rec = {
        "id": f"{op}:{cid}",
        "op": op,
        "inputs": {
            name: encode_array(value) for name, value in inputs.items()
        },
        "labels": {name: label for name, label in input_specs},
        "params": _param_json_safe(params),
        "outputs": outputs,
        "check": check,
    }
    if tol is not None:
        rec["tolerance"] = tol
    if caught:
        rec["warnings"] = [f"{w.category.__name__}: {w.message}" for w in caught]
    if note:
        rec["note"] = note
    return rec


def _linalg_error_case(
    op: str,
    cid: str,
    input_specs: list[tuple[str, str]],
    params: dict,
) -> dict:
    inputs = {name: _matrix(label) for name, label in input_specs}
    try:
        _call_linalg(op, inputs, params)
    except Exception as exc:  # noqa: BLE001 - exact contract capture
        return {
            "id": f"{op}:{cid}",
            "op": op,
            "inputs": {
                name: encode_array(value) for name, value in inputs.items()
            },
            "labels": {name: label for name, label in input_specs},
            "params": _param_json_safe(params),
            "error": {
                "type": type(exc).__name__,
                "message": str(exc),
            },
        }
    raise AssertionError(f"expected linalg error for {op}:{cid}")


def _gen_linalg_operations() -> dict[str, list[dict]]:
    ops: dict[str, list[dict]] = {}

    def add(
        op: str,
        cid: str,
        input_specs: list[tuple[str, str]],
        params: dict,
        output_names: tuple[str, ...] | str,
        check: str,
        note: str | None = None,
    ):
        ops.setdefault(op, []).append(
            _linalg_case(op, cid, input_specs, params, output_names, check, note)
        )

    # --- solve -----------------------------------------------------------
    solve_mats = [
        "m1_f64",
        "m2_f64",
        "spd_2_f64",
        "spd_3_f64",
        "spd_4_f64",
        "identity_3",
        "diag_mixed_3",
        "nonsym_3_f64",
        "rot_2_f64",
        "ill_cond_3_f64",
        "hilbert_3_f64",
    ]
    b_label_by_size = {1: "vec1_f64", 2: "vec2_f64", 3: "vec3_f64", 4: "vec4_f64"}
    for label in solve_mats:
        a = _matrix(label)
        n = a.shape[0]
        b_label = b_label_by_size[n]
        add(
            "solve",
            f"{label}_vec",
            [("a", label), ("b", b_label)],
            {},
            "solution",
            "tolerance",
        )
        if n in (2, 3):
            b2 = np.array(
                [[1.0, -0.5], [2.0, 0.25], [-1.0, 1.5]][:n], dtype=np.float64
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                out = np.linalg.solve(a, b2)
            tol = _tolerance_for(out.dtype, ill=label in ILL_CONDITIONED_LABELS)
            ops.setdefault("solve", []).append(
                {
                    "id": f"solve:{label}_mat_rhs",
                    "op": "solve",
                    "inputs": {
                        "a": encode_array(a),
                        "b": encode_array(b2),
                    },
                    "labels": {"a": label, "b": f"inline_{n}x2"},
                    "params": {},
                    "outputs": {"solution": encode_array(out)},
                    "check": "tolerance",
                    "tolerance": tol,
                }
            )
    for label in ("m2_f32", "spd_3_f32", "spd_4_f32"):
        a = _matrix(label)
        n = a.shape[0]
        b = (
            _matrix("rhs_2_f64").astype(np.float32)
            if n == 2
            else np.array([1.0, 2.0, -1.0, 0.5][:n], dtype=np.float32)
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = np.linalg.solve(a, b)
        ops.setdefault("solve", []).append(
            {
                "id": f"solve:{label}_vec",
                "op": "solve",
                "inputs": {"a": encode_array(a), "b": encode_array(b)},
                "labels": {"a": label, "b": "inline_f32_vec"},
                "params": {},
                "outputs": {"solution": encode_array(out)},
                "check": "tolerance",
                "tolerance": _tolerance_for(out.dtype),
            }
        )
    for label in ("m2_int", "spd_3_int", "identity_3_int"):
        a = _matrix(label)
        n = a.shape[0]
        b = np.array([1, 2, -1][:n], dtype=np.int64)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = np.linalg.solve(a, b)
        ops.setdefault("solve", []).append(
            {
                "id": f"solve:{label}_vec",
                "op": "solve",
                "inputs": {"a": encode_array(a), "b": encode_array(b)},
                "labels": {"a": label, "b": "inline_int_vec"},
                "params": {},
                "outputs": {"solution": encode_array(out)},
                "check": "tolerance",
                "tolerance": _tolerance_for(out.dtype),
            }
        )
    # empty solve cases
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out_empty_vec = np.linalg.solve(_matrix("empty_0"), np.empty(0, dtype=np.float64))
        out_empty_mat = np.linalg.solve(_matrix("empty_0"), np.empty((0, 2), dtype=np.float64))
    for suffix, out in (("vec", out_empty_vec), ("mat", out_empty_mat)):
        ops.setdefault("solve", []).append(
            {
                "id": f"solve:empty_0_{suffix}",
                "op": "solve",
                "inputs": {
                    "a": encode_array(_matrix("empty_0")),
                    "b": encode_array(np.empty(0) if suffix == "vec" else np.empty((0, 2))),
                },
                "labels": {"a": "empty_0", "b": f"empty_{suffix}"},
                "params": {},
                "outputs": {"solution": encode_array(out)},
                "check": "tolerance",
                "tolerance": dict(LINALG_FLOAT64_TOLERANCE),
            }
        )

    # --- inv -------------------------------------------------------------
    inv_labels = [
        "m1_f64",
        "m2_f64",
        "spd_2_f64",
        "spd_3_f64",
        "spd_4_f64",
        "identity_3",
        "diag_mixed_3",
        "diag_pos_4",
        "nonsym_3_f64",
        "rot_2_f64",
        "ill_cond_3_f64",
        "hilbert_3_f64",
    ]
    for label in inv_labels:
        add("inv", f"{label}", [("a", label)], {}, "inverse", "tolerance")
    for label in ("m2_f32", "spd_3_f32", "spd_4_f32"):
        add("inv", f"{label}", [("a", label)], {}, "inverse", "tolerance")
    for label in ("m2_int", "spd_3_int", "identity_3_int", "m1_int"):
        add("inv", f"{label}", [("a", label)], {}, "inverse", "tolerance")
    add("inv", "empty_0", [("a", "empty_0")], {}, "inverse", "tolerance")

    # --- det -------------------------------------------------------------
    det_labels = [
        "m1_f64",
        "m2_f64",
        "spd_2_f64",
        "spd_3_f64",
        "spd_4_f64",
        "identity_3",
        "diag_mixed_3",
        "diag_pos_4",
        "nonsym_3_f64",
        "rot_2_f64",
        "sing_2_f64",
        "sing_3_f64",
        "ill_cond_3_f64",
        "hilbert_3_f64",
    ]
    for label in det_labels:
        add("det", f"{label}", [("a", label)], {}, "det", "tolerance")
    for label in ("m2_f32", "spd_3_f32", "spd_4_f32"):
        add("det", f"{label}", [("a", label)], {}, "det", "tolerance")
    for label in ("m2_int", "spd_3_int", "identity_3_int", "sing_2_int"):
        add("det", f"{label}", [("a", label)], {}, "det", "tolerance")
    add("det", "empty_0", [("a", "empty_0")], {}, "det", "tolerance")

    # --- slogdet ---------------------------------------------------------
    slog_labels = [
        "m1_f64",
        "m2_f64",
        "spd_2_f64",
        "spd_3_f64",
        "spd_4_f64",
        "identity_3",
        "diag_mixed_3",
        "diag_pos_4",
        "nonsym_3_f64",
        "rot_2_f64",
        "sing_2_f64",
        "sing_3_f64",
        "ill_cond_3_f64",
        "hilbert_3_f64",
    ]
    for label in slog_labels:
        add(
            "slogdet",
            f"{label}",
            [("a", label)],
            {},
            ("sign", "logabsdet"),
            "tolerance",
        )
    for label in ("m2_f32", "spd_3_f32"):
        add("slogdet", f"{label}", [("a", label)], {}, ("sign", "logabsdet"), "tolerance")
    for label in ("m2_int", "spd_3_int", "sing_2_int"):
        add("slogdet", f"{label}", [("a", label)], {}, ("sign", "logabsdet"), "tolerance")
    add("slogdet", "empty_0", [("a", "empty_0")], {}, ("sign", "logabsdet"), "tolerance")

    # --- cholesky --------------------------------------------------------
    chol_labels = [
        "m1_f64",
        "spd_2_f64",
        "spd_3_f64",
        "spd_4_f64",
        "identity_3",
        "diag_pos_4",
        "ill_cond_3_f64",
        "hilbert_3_f64",
    ]
    for label in chol_labels:
        add(
            "cholesky",
            f"{label}_lower",
            [("a", label)],
            {"upper": False},
            "factor",
            "tolerance",
        )
    for label in ("spd_2_f64", "spd_3_f64", "spd_4_f64", "identity_3"):
        add(
            "cholesky",
            f"{label}_upper",
            [("a", label)],
            {"upper": True},
            "factor",
            "tolerance",
        )
    for label in ("spd_2_f32", "spd_3_f32", "spd_4_f32"):
        add(
            "cholesky",
            f"{label}_lower",
            [("a", label)],
            {"upper": False},
            "factor",
            "tolerance",
        )
    add(
        "cholesky",
        "spd_2_f32_upper",
        [("a", "spd_2_f32")],
        {"upper": True},
        "factor",
        "tolerance",
    )
    for label in ("spd_2_int", "spd_3_int"):
        add(
            "cholesky",
            f"{label}_lower",
            [("a", label)],
            {"upper": False},
            "factor",
            "tolerance",
        )
    add(
        "cholesky",
        "spd_3_int_upper",
        [("a", "spd_3_int")],
        {"upper": True},
        "factor",
        "tolerance",
    )
    add("cholesky", "empty_0", [("a", "empty_0")], {"upper": False}, "factor", "tolerance")

    # --- qr --------------------------------------------------------------
    qr_labels = [
        "m1_f64",
        "m2_f64",
        "spd_2_f64",
        "spd_3_f64",
        "spd_4_f64",
        "identity_3",
        "diag_mixed_3",
        "nonsym_3_f64",
        "rot_2_f64",
        "rect_2x3_f64",
        "rect_3x2_f64",
        "rect_2x4_f64",
        "sing_2_f64",
        "sing_3_f64",
        "ill_cond_3_f64",
        "hilbert_3_f64",
        "empty_0",
        "empty_0x3",
        "empty_3x0",
    ]
    for label in qr_labels:
        add(
            "qr",
            f"{label}_reduced",
            [("a", label)],
            {"mode": "reduced"},
            ("q", "r"),
            "qr_invariants",
        )
        add(
            "qr",
            f"{label}_complete",
            [("a", label)],
            {"mode": "complete"},
            ("q", "r"),
            "qr_invariants",
        )
    for label in ("m2_f32", "spd_3_f32", "rect_2x3_f32"):
        for mode in ("reduced", "complete"):
            add(
                "qr",
                f"{label}_{mode}",
                [("a", label)],
                {"mode": mode},
                ("q", "r"),
                "qr_invariants",
            )
    for label in ("m2_int", "spd_3_int", "rect_2x3_int"):
        for mode in ("reduced", "complete"):
            add(
                "qr",
                f"{label}_{mode}",
                [("a", label)],
                {"mode": mode},
                ("q", "r"),
                "qr_invariants",
            )

    # --- svd -------------------------------------------------------------
    svd_labels = [
        "m1_f64",
        "m2_f64",
        "spd_2_f64",
        "spd_3_f64",
        "spd_4_f64",
        "identity_3",
        "diag_mixed_3",
        "nonsym_3_f64",
        "rot_2_f64",
        "rect_2x3_f64",
        "rect_3x2_f64",
        "rect_2x4_f64",
        "sing_2_f64",
        "sing_3_f64",
        "ill_cond_3_f64",
        "hilbert_3_f64",
        "empty_0",
        "empty_0x3",
        "empty_3x0",
    ]
    for label in svd_labels:
        for full in (False, True):
            add(
                "svd",
                f"{label}_full{int(full)}",
                [("a", label)],
                {"full_matrices": full, "compute_uv": True},
                ("u", "s", "vh"),
                "svd_invariants",
            )
    for label in ("m2_f32", "spd_3_f32", "rect_2x3_f32"):
        for full in (False, True):
            add(
                "svd",
                f"{label}_full{int(full)}",
                [("a", label)],
                {"full_matrices": full, "compute_uv": True},
                ("u", "s", "vh"),
                "svd_invariants",
            )
    for label in ("m2_int", "spd_3_int", "rect_2x3_int"):
        for full in (False, True):
            add(
                "svd",
                f"{label}_full{int(full)}",
                [("a", label)],
                {"full_matrices": full, "compute_uv": True},
                ("u", "s", "vh"),
                "svd_invariants",
            )
    for label in ("m2_f64", "spd_3_f64", "rect_2x3_f64", "sing_2_f64", "empty_0x3"):
        add(
            "svd",
            f"{label}_values_only",
            [("a", label)],
            {"full_matrices": False, "compute_uv": False},
            "s",
            "svd_invariants",
        )

    # --- eig -------------------------------------------------------------
    eig_labels = [
        "m1_f64",
        "m2_f64",
        "spd_2_f64",
        "spd_3_f64",
        "spd_4_f64",
        "identity_3",
        "diag_mixed_3",
        "diag_pos_4",
        "nonsym_3_f64",
        "rot_2_f64",
        "sing_2_f64",
        "sing_3_f64",
        "ill_cond_3_f64",
        "hilbert_3_f64",
        "empty_0",
    ]
    for label in eig_labels:
        add(
            "eig",
            f"{label}",
            [("a", label)],
            {},
            ("w", "v"),
            "eig_invariants",
        )
    for label in ("m2_f32", "spd_3_f32"):
        add("eig", f"{label}", [("a", label)], {}, ("w", "v"), "eig_invariants")
    for label in ("m2_int", "spd_3_int"):
        add("eig", f"{label}", [("a", label)], {}, ("w", "v"), "eig_invariants")

    # --- eigh ------------------------------------------------------------
    eigh_labels = [
        "m1_f64",
        "spd_2_f64",
        "spd_3_f64",
        "spd_4_f64",
        "identity_3",
        "diag_mixed_3",
        "diag_pos_4",
        "sym_indef_2_f64",
        "sing_2_f64",
        "ill_cond_3_f64",
        "hilbert_3_f64",
        "empty_0",
    ]
    for label in eigh_labels:
        for uplo in ("L", "U"):
            add(
                "eigh",
                f"{label}_uplo{uplo}",
                [("a", label)],
                {"UPLO": uplo},
                ("w", "v"),
                "eigh_invariants",
            )
    for label in ("spd_2_f32", "spd_3_f32"):
        for uplo in ("L", "U"):
            add(
                "eigh",
                f"{label}_uplo{uplo}",
                [("a", label)],
                {"UPLO": uplo},
                ("w", "v"),
                "eigh_invariants",
            )
    for label in ("spd_2_int", "spd_3_int"):
        for uplo in ("L", "U"):
            add(
                "eigh",
                f"{label}_uplo{uplo}",
                [("a", label)],
                {"UPLO": uplo},
                ("w", "v"),
                "eigh_invariants",
            )

    # --- norm ------------------------------------------------------------
    vector_labels = [
        "vec1_f64",
        "vec2_f64",
        "vec3_f64",
        "vec5_f64",
        "vec_zero_3",
        "vec3_int",
        "vec1_int",
        "vec3_f32",
        "vec2_f32",
    ]
    vector_ords = [None, 1, 2, float("inf"), -1, float("-inf")]
    for label in vector_labels:
        for ord_value in vector_ords:
            otag = "None" if ord_value is None else str(ord_value).replace("inf", "inf").replace("-", "neg")
            add(
                "norm",
                f"{label}_ord{otag}",
                [("x", label)],
                {"ord": _encode_norm_ord(ord_value)},
                "norm",
                "tolerance",
            )
    matrix_labels = [
        "m1_f64",
        "m2_f64",
        "spd_3_f64",
        "spd_4_f64",
        "identity_3",
        "diag_mixed_3",
        "nonsym_3_f64",
        "rect_2x3_f64",
        "rect_3x2_f64",
        "rect_2x4_f64",
        "sing_2_f64",
        "sing_3_f64",
        "ill_cond_3_f64",
        "hilbert_3_f64",
        "empty_0",
    ]
    matrix_ords = [None, "fro", "nuc", 1, -1, 2, -2, float("inf"), float("-inf")]
    for label in matrix_labels:
        for ord_value in matrix_ords:
            if label == "empty_0" and (
                ord_value in (-1, -2)
                or (isinstance(ord_value, float) and math.isinf(ord_value) and ord_value < 0)
            ):
                continue
            if ord_value is None:
                otag = "None"
            elif isinstance(ord_value, str):
                otag = ord_value
            elif isinstance(ord_value, float):
                otag = "posinf" if ord_value > 0 else "neginf"
            else:
                otag = "neg" + str(-ord_value) if ord_value < 0 else str(ord_value)
            add(
                "norm",
                f"{label}_ord{otag}",
                [("x", label)],
                {"ord": _encode_norm_ord(ord_value)},
                "norm",
                "tolerance",
            )
    for label in ("m2_f32", "spd_3_f32", "rect_2x3_f32"):
        for ord_value in (None, "fro", "nuc", 1, 2, float("inf")):
            if ord_value is None:
                otag = "None"
            elif isinstance(ord_value, str):
                otag = ord_value
            elif isinstance(ord_value, float):
                otag = "posinf"
            else:
                otag = str(ord_value)
            add(
                "norm",
                f"{label}_ord{otag}",
                [("x", label)],
                {"ord": _encode_norm_ord(ord_value)},
                "norm",
                "tolerance",
            )
    for label in ("m2_int", "spd_3_int", "rect_2x3_int"):
        for ord_value in (None, "fro", "nuc", 1, 2, float("inf")):
            if ord_value is None:
                otag = "None"
            elif isinstance(ord_value, str):
                otag = ord_value
            elif isinstance(ord_value, float):
                otag = "posinf"
            else:
                otag = str(ord_value)
            add(
                "norm",
                f"{label}_ord{otag}",
                [("x", label)],
                {"ord": _encode_norm_ord(ord_value)},
                "norm",
                "tolerance",
            )
    # 3D array norm (ord None computes Frobenius over all elements)
    from_3d = _matrix("t3d_f64")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out3d = np.linalg.norm(from_3d, ord=None)
    ops.setdefault("norm", []).append(
        {
            "id": "norm:3d_2x3x4_ordNone",
            "op": "norm",
            "inputs": {"x": encode_array(from_3d)},
            "labels": {"x": "t3d_f64"},
            "params": {"ord": None},
            "outputs": {"norm": encode_array(out3d)},
            "check": "tolerance",
            "tolerance": _tolerance_for(encode_array(out3d)["dtype"]),
        }
    )

    # --- matrix_power ----------------------------------------------------
    mp_specs = [
        ("m1_f64", [-2, -1, 0, 1, 3]),
        ("m2_f64", [-2, -1, 0, 1, 2, 3]),
        ("spd_3_f64", [-1, 0, 2]),
        ("nonsym_3_f64", [-1, 0, 2]),
        ("identity_3", [-3, 0, 5]),
        ("spd_4_f64", [0, 1, 2]),
        ("m2_f32", [-1, 0, 2]),
        ("spd_3_f32", [2]),
        ("m2_int", [0, 1, 2, 3]),
        ("spd_3_int", [2]),
        ("identity_3_int", [0, 2]),
        ("empty_0", [0, 2]),
    ]
    for label, powers in mp_specs:
        for power in powers:
            add(
                "matrix_power",
                f"{label}_pow{str(power).replace('-', 'neg')}",
                [("a", label)],
                {"n": power},
                "result",
                "tolerance",
            )

    # --- matmul / @ / dot / transpose -----------------------------------
    matmul_specs = [
        ("vec3_f64", "vec3_f64"),
        ("vec3_int", "vec3_int"),
        ("m2_f64", "vec2_f64"),
        ("vec2_f64", "m2_f64"),
        ("m2_f64", "m2_f64"),
        ("m2_f64", "rect_2x3_f64"),
        ("rect_2x3_f64", "rect_3x2_f64"),
        ("rect_3x2_f64", "rect_2x3_f64"),
        ("rect_2x4_f64", "rect_4x2_f64"),
        ("rect_4x2_f64", "rect_2x4_f64"),
        ("m2_int", "m2_int"),
        ("m2_f32", "m2_f32"),
        ("a3_f64", "b3_f64"),
        ("a3_f64", "rect_3x2_f64"),
        ("a3_f32", "b3_f32"),
        ("a3_int", "b3_int"),
    ]
    for left, right in matmul_specs:
        add(
            "matmul",
            f"{left}_x_{right}",
            [("a", left), ("b", right)],
            {},
            "result",
            "tolerance",
        )
    for left, right in (
        ("m2_f64", "m2_f64"),
        ("rect_2x3_f64", "rect_3x2_f64"),
        ("a3_f64", "b3_f64"),
        ("m2_int", "m2_int"),
    ):
        add(
            "matmul_operator",
            f"{left}_at_{right}",
            [("a", left), ("b", right)],
            {},
            "result",
            "tolerance",
        )
    dot_specs = [
        ("vec3_f64", "vec3_f64"),
        ("vec3_int", "vec3_int"),
        ("m2_f64", "vec2_f64"),
        ("vec2_f64", "m2_f64"),
        ("m2_f64", "m2_f64"),
        ("rect_2x3_f64", "rect_3x2_f64"),
        ("a3_f64", "rect_3x2_f64"),
        ("rect_2x4_f64", "rect_4x2_f64"),
        ("a3_f64", "b3_f64"),
        ("a3_f32", "b3_f32"),
        ("a3_int", "b3_int"),
    ]
    for left, right in dot_specs:
        add(
            "dot",
            f"{left}_dot_{right}",
            [("a", left), ("b", right)],
            {},
            "result",
            "tolerance",
        )
    # 2D dot 3D: (3,2) dot a3 (2,2,3)? derive inline valid shapes from fixtures:
    # np.dot(rect_3x2_f64, a3_f64) aligns 2 with a3.shape[-2]=2 -> (3,2,2,3)
    add(
        "dot",
        "rect_3x2_dot_a3_f64_broadcast",
        [("a", "rect_3x2_f64"), ("b", "a3_f64")],
        {},
        "result",
        "tolerance",
    )

    transpose_specs = [
        ("t2d_f64", None),
        ("t2d_f64", (1, 0)),
        ("t2d_f32", None),
        ("t2d_f32", (1, 0)),
        ("t2d_int", None),
        ("t3d_f64", None),
        ("t3d_f64", (1, 0, 2)),
        ("t3d_f64", (2, 0, 1)),
        ("t3d_f32", (1, 2, 0)),
        ("t3d_int", (2, 1, 0)),
        ("vec3_f64", None),
    ]
    for label, axes in transpose_specs:
        atag = "None" if axes is None else "".join(str(a) for a in axes)
        add(
            "transpose",
            f"{label}_axes{atag}",
            [("x", label)],
            {"axes": axes},
            "result",
            "tolerance",
        )

    return ops


def _gen_linalg_errors() -> list[dict]:
    specs = [
        ("inv", "singular_2", [("a", "sing_2_f64")], {}),
        ("inv", "singular_3", [("a", "sing_3_f64")], {}),
        ("inv", "rect_2x3", [("a", "rect_2x3_f64")], {}),
        ("inv", "1d", [("a", "vec3_f64")], {}),
        ("solve", "singular", [("a", "sing_2_f64"), ("b", "rhs_2_f64")], {}),
        ("solve", "b_shape_mismatch", [("a", "m2_f64")], {}),
        ("solve", "a_rect", [("a", "rect_2x3_f64"), ("b", "vec3_f64")], {}),
        ("solve", "a_1d", [("a", "vec3_f64"), ("b", "vec3_f64")], {}),
        ("det", "rect", [("a", "rect_2x3_f64")], {}),
        ("det", "1d", [("a", "vec3_f64")], {}),
        ("slogdet", "rect", [("a", "rect_2x3_f64")], {}),
        ("slogdet", "1d", [("a", "vec3_f64")], {}),
        ("cholesky", "indefinite", [("a", "sym_indef_2_f64")], {"upper": False}),
        ("cholesky", "singular", [("a", "sing_2_f64")], {"upper": False}),
        ("cholesky", "rect", [("a", "rect_2x3_f64")], {"upper": False}),
        ("cholesky", "1d", [("a", "vec3_f64")], {"upper": False}),
        ("qr", "bad_mode", [("a", "m2_f64")], {"mode": "bad"}),
        ("qr", "1d", [("a", "vec3_f64")], {"mode": "reduced"}),
        ("svd", "1d", [("a", "vec3_f64")], {"full_matrices": True, "compute_uv": True}),
        ("eig", "rect", [("a", "rect_2x3_f64")], {}),
        ("eig", "1d", [("a", "vec3_f64")], {}),
        ("eigh", "bad_uplo", [("a", "spd_2_f64")], {"UPLO": "bad"}),
        ("eigh", "rect", [("a", "rect_2x3_f64")], {"UPLO": "L"}),
        ("eigh", "1d", [("a", "vec3_f64")], {"UPLO": "L"}),
        ("norm", "vector_fro", [("x", "vec3_f64")], {"ord": "fro"}),
        ("norm", "vector_nuc", [("x", "vec3_f64")], {"ord": "nuc"}),
        ("norm", "vector_bad", [("x", "vec3_f64")], {"ord": "bad"}),
        ("norm", "matrix_bad", [("x", "m2_f64")], {"ord": "bad"}),
        ("norm", "3d_ord1", [("x", "t3d_f64")], {"ord": 1}),
        ("norm", "empty_ord_neg1", [("x", "empty_0")], {"ord": -1}),
        ("norm", "empty_ord_neg2", [("x", "empty_0")], {"ord": -2}),
        ("norm", "empty_ord_neginf", [("x", "empty_0")], {"ord": float("-inf")}),
        ("matrix_power", "singular_neg", [("a", "sing_2_f64")], {"n": -1}),
        ("matrix_power", "rect", [("a", "rect_2x3_f64")], {"n": 2}),
        ("matmul", "mismatch", None, {}),
        ("matmul", "scalar_operand", None, {}),
        ("dot", "mismatch", None, {}),
        ("dot", "1d_2d_mismatch", None, {}),
        ("transpose", "repeated_axis", [("x", "t2d_f64")], {"axes": (0, 0)}),
        ("transpose", "axes_len", [("x", "t2d_f64")], {"axes": (0,)}),
        ("transpose", "axis_oob", [("x", "t2d_f64")], {"axes": (0, 2)}),
    ]
    errors: list[dict] = []
    # Custom inline-input error cases first.
    custom_calls = [
        (
            "solve",
            "b_shape_mismatch",
            {"a": _matrix("m2_f64"), "b": np.ones(3, dtype=np.float64)},
            {"a": "m2_f64", "b": "inline_len3"},
            {},
        ),
        (
            "matmul",
            "mismatch",
            {"a": _matrix("rect_2x3_f64"), "b": _matrix("m2_f64")},
            {"a": "rect_2x3_f64", "b": "m2_f64"},
            {},
        ),
        (
            "matmul",
            "scalar_operand",
            {"a": np.asarray(1.0), "b": np.asarray(2.0)},
            {"a": "inline_0d", "b": "inline_0d"},
            {},
        ),
        (
            "dot",
            "mismatch",
            {"a": _matrix("rect_2x3_f64"), "b": _matrix("m2_f64")},
            {"a": "rect_2x3_f64", "b": "m2_f64"},
            {},
        ),
        (
            "dot",
            "1d_2d_mismatch",
            {"a": _matrix("vec3_f64"), "b": _matrix("m2_f64")},
            {"a": "vec3_f64", "b": "m2_f64"},
            {},
        ),
    ]
    handled = set()
    for op, cid, inputs, labels, params in custom_calls:
        try:
            _call_linalg(op, inputs, params)
        except Exception as exc:  # noqa: BLE001
            errors.append(
                {
                    "id": f"{op}:{cid}",
                    "op": op,
                    "inputs": {k: encode_array(v) for k, v in inputs.items()},
                    "labels": labels,
                    "params": _param_json_safe(params),
                    "error": {"type": type(exc).__name__, "message": str(exc)},
                }
            )
            handled.add((op, cid))
        else:
            raise AssertionError(f"expected error for {op}:{cid}")

    for op, cid, input_specs, params in specs:
        if (op, cid) in handled or (op == "solve" and cid == "b_shape_mismatch"):
            continue
        if input_specs is None:
            continue
        errors.append(_linalg_error_case(op, cid, input_specs, params))
    return errors


def gen_linalg_vectors() -> dict:
    ops = _gen_linalg_operations()
    errors = _gen_linalg_errors()
    coverage = {
        "operations": {op: len(cases) for op, cases in ops.items()},
        "total_cases": sum(len(cases) for cases in ops.values()),
        "error_contracts": len(errors),
        "functions_covered": sorted(list(ops.keys())),
        "fixtures": sorted(LINALG_FIXTURES.keys()),
    }
    return {
        "schema_version": 1,
        "numpy_version": np.__version__,
        "description": (
            "Deterministic NumPy 2.5.5 linear algebra oracle vectors: solve, "
            "inv, det, slogdet, cholesky (lower/upper), qr (reduced/complete), "
            "svd (full_matrices false/true, compute_uv false), eig, eigh "
            "(UPLO L/U), norm (vector/matrix ords), matrix_power, matmul/@/dot "
            "and transpose on small deterministic float64/float32/int matrices "
            "(including identity, diagonal, SPD, non-symmetric, non-square, "
            "singular/rank-deficient, ill-conditioned and empty 0x0 shapes), "
            "exact IEEE hex values, invariant metadata for sign/order-ambiguous "
            "decompositions, and exact error contracts."
        ),
        "encoding": {
            "arrays": (
                "Array records contain shape, dtype, encoding and data. Floats "
                "use encoding='ieee_be_hex' with fixed-width big-endian hex "
                "strings (0x + 16 nibbles float64, 8 float32). Complex values "
                "use encoding='ieee_be_hex_complex_pairs' with C-order "
                "{'re': hex, 'im': hex} pairs. Integers use encoding='int' "
                "with decimal values. Scalars are 0-d records (shape=[])."
            ),
            "params": (
                "JSON-normalized kwargs/arguments replayed through the public "
                "NumPy API. For norm, ord values +inf/-inf are stored as "
                "strings 'inf'/'-inf'; None is JSON null. For transpose, axes "
                "sequences are stored as JSON lists."
            ),
            "error_contracts": (
                "Each error record stores op, input arrays, params, labels, "
                "and exact exception class/message raised by NumPy 2.5.5."
            ),
        },
        "tolerance_policy": LINALG_TOLERANCE_POLICY,
        "operations": ops,
        "error_contracts": errors,
        "coverage": coverage,
    }


def render_linalg_summary(obj: dict) -> str:
    cov = obj["coverage"]
    pol = obj["tolerance_policy"]
    lines = [
        "# Linear algebra oracle vectors",
        "",
        "Generated by `generate_fft_linalg.py` (called from "
        "`generate_vectors.py`) against NumPy "
        f"{obj['numpy_version']}. Source data: `vectors/linalg.json` "
        "(schema version 1).",
        "",
        "## Coverage",
        "",
        f"- Total successful cases: {cov['total_cases']}.",
        f"- Error-contract cases: {cov['error_contracts']}.",
        f"- Fixtures: {len(cov['fixtures'])} named deterministic matrices/"
        "vectors/3D arrays (small dyadic/exact entries).",
        "",
        "| operation | cases |",
        "|---|---:|",
    ]
    for op, count in cov["operations"].items():
        lines.append(f"| `np.linalg.{op}` / `{op}` | {count} |")
    lines.extend(
        [
            "",
            "## Coverage highlights",
            "",
            "- Matrices: sizes 1x1, 2x2, 3x3, 4x4; non-square 2x3, 3x2, 2x4, "
            "4x2; identities; positive/negative diagonal; symmetric SPD "
            "(2x2/3x3/4x4); symmetric indefinite; rotation with complex "
            "eigenvalues; non-symmetric invertible; singular/rank-deficient "
            "(2x2/3x3); ill-conditioned diagonal `diag(1,1e-8,1e-4)` and 3x3 "
            "Hilbert; empty (0,0), (0,3), (3,0) shapes.",
            "- Input dtypes: float64 throughout, float32 and int64 variants "
            "for representative matrices/vectors; integer matrix_power and "
            "matmul/dot/transpose preserve integer dtypes, while integer "
            "linalg decompositions/routines convert to float64 like NumPy.",
            "- Operations: `solve` (vector and matrix RHS), `inv`, `det`, "
            "`slogdet`, `cholesky` (`upper=False/True`), `qr` (`reduced`/"
            "`complete`), `svd` (`full_matrices=False/True`, plus "
            "`compute_uv=False` singular values), `eig`, `eigh` (`UPLO=L/U`), "
            "`norm` (vector ords `None,1,2,inf,-1,-inf`; matrix ords "
            "`None,'fro','nuc',1,-1,2,-2,inf,-inf`; 3D `ord=None`), "
            "`matrix_power` (negative/zero/positive powers), `matmul`, `@` "
            "operator, `dot` (1D/2D/3D, including 3D dot vs batched matmul "
            "shape differences), and `transpose` (2D/3D axes choices).",
            "",
            "## Encoding",
            "",
            "- Array records: `shape`, `dtype`, `encoding`, `data`; scalars "
            "(det, slogdet sign/logabsdet, norm, scalar matmul/dot) are 0-d "
            "records with `shape: []`.",
            "- Float arrays: exact fixed-width big-endian IEEE-754 bit hex "
            "strings (`0x` + 16 nibbles for float64, 8 for float32). Complex "
            "arrays (always returned by `np.linalg.eig` in NumPy 2.5.5 in this "
            "build) store C-order `{\"re\": hex, \"im\": hex}` pairs using the "
            "precision of complex128 or complex64.",
            "- Integer arrays: decimal JSON integers with `encoding: \"int\"`.",
            "- Inputs are stored with their original dtype and exact hex bits; "
            "every case has `labels`, `params`, `outputs`, `check`, and (for "
            "tolerance/invariant cases) a recommended `tolerance` object.",
            "",
            "## Tolerance and exactness policy",
            "",
            f"- Eval class: **{pol['eval_class']}**.",
            f"- float64: `rtol={pol['float64']['rtol']}`, "
            f"`atol={pol['float64']['atol']}`.",
            f"- float32: `rtol={pol['float32']['rtol']}`, "
            f"`atol={pol['float32']['atol']}`.",
            f"- Ill-conditioned fixtures: `rtol={pol['ill_conditioned']['rtol']}`, "
            f"`atol={pol['ill_conditioned']['atol']}`; other cases inherit "
            "the base dtype tolerance.",
            f"- {pol['tolerance_guidance']}",
            f"- {pol['int_inputs']}",
            f"- {pol['invariant_guidance']}",
            f"- Branch/edge cases: {pol['branch_cases']}",
            "",
            "## Error contracts",
            "",
            "Exact class/message contracts cover: singular `inv`/`solve`/"
            "`cholesky`/negative `matrix_power` (`LinAlgError: Singular "
            "matrix` or `Matrix is not positive definite`), non-square/1D "
            "shape errors, `solve` RHS core-dimension mismatch, invalid QR "
            "mode, invalid `eigh` UPLO, invalid `norm` vector/matrix orders "
            "and 3D ordinal norm, `matmul`/`dot` misaligned shapes and 0-d "
            "matmul, and `transpose` repeated/out-of-range/mismatched axes.",
            "",
            "## Reference files (NumPy 2.5.5)",
            "",
            "- `numpy/linalg/_linalg.py` (public `solve`, `inv`, `det`, "
            "`slogdet`, `cholesky`, `qr`, `svd`, `eig`, `eigh`, `norm`, "
            "`matrix_power` wrappers, UPLO/mode validation, error messages).",
            "- `numpy/linalg/_umath_linalg.c.src` and bundled LAPACK "
            "(`lapack_lite`/BLAS dispatch) for sign/order conventions and "
            "platform-dependent floating-point details.",
            "- `numpy/_core/src/umath/matmul.c.src` and `numpy/_core/numeric.py` "
            "(`matmul`/`@` gufunc, `dot`, `transpose`).",
            "",
        ]
    )
    return "\n".join(lines)
