#!/usr/bin/env python3
"""Verify vectors/fft.json against the pinned NumPy 2.5.5 oracle.

Checks:
- schema, metadata, encoding and coverage counts;
- every successful FFT/ifft/rfft/irfft/fft2/ifft2/fftn/ifftn/fftshift/
  ifftshift/fftfreq/rfftfreq case is replayed through the public np.fft API
  from the stored exact IEEE hex inputs/params and compared element-for-element
  (shape, dtype, encoding and exact input/output bits);
- all error contracts raise the exact exception class and message;
- FFT.md is byte-identical to the rendered summary.

Unlike the tolerance-based Rust evals, this script replays the *same pinned
NumPy 2.5.5 pocketfft* build and therefore requires exact bits on that build;
the JSON/doc records the nonzero tolerance guidance for alternate Rust
backends.

Usage (from tools/numpy_oracle with the pinned .venv):
    .venv/bin/python verify_fft.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VECTORS_DIR = HERE / "vectors"
sys.path.insert(0, str(HERE))

from generate_fft_linalg import (  # noqa: E402
    FFT_LENGTHS,
    decode_array,
    encode_array,
    render_fft_summary,
)

REQUIRED_OPS = {
    "fft",
    "ifft",
    "rfft",
    "irfft",
    "fft2",
    "ifft2",
    "fftn",
    "ifftn",
    "fftshift",
    "ifftshift",
    "fftfreq",
    "rfftfreq",
}


def _norm_params(params: dict) -> dict:
    out = {}
    for key, value in params.items():
        if key in ("axes", "s") and isinstance(value, list):
            out[key] = tuple(value)
        else:
            out[key] = value
    return out


def _call(case: dict):
    op = case["op"]
    fn = getattr(np.fft, op)
    params = _norm_params(case["params"])
    if case.get("input") is None:
        return fn(**params)
    return fn(decode_array(case["input"]), **params)


def _assert_same_array(expected: dict, actual: dict, context: str) -> None:
    for key in ("shape", "dtype", "encoding"):
        assert expected[key] == actual[key], (
            f"{context}: field {key!r} mismatch: "
            f"expected={expected[key]!r} actual={actual[key]!r}"
        )
    assert len(expected["data"]) == len(actual["data"]), (
        f"{context}: data length mismatch "
        f"{len(expected['data'])} != {len(actual['data'])}"
    )
    assert expected["data"] == actual["data"], (
        f"{context}: exact output bits differ: "
        f"expected={expected['data'][:4]} actual={actual['data'][:4]}"
    )


def main() -> int:
    if np.__version__ != "2.5.5":
        print(
            f"FAIL: NumPy 2.5.5 required, found {np.__version__}",
            file=sys.stderr,
        )
        return 1

    obj = json.loads((VECTORS_DIR / "fft.json").read_text(encoding="utf-8"))
    assert obj["schema_version"] == 1
    assert obj["numpy_version"] == np.__version__
    assert obj["encoding"]["real_arrays"]
    assert obj["encoding"]["complex_arrays"]
    assert obj["encoding"]["params"]
    assert obj["encoding"]["error_contracts"]
    pol = obj["tolerance_policy"]
    assert pol["eval_class"] == "approximate"
    assert pol["float64_recommended_relative_tolerance"] == 1e-12
    assert pol["float64_recommended_absolute_tolerance"] == 1e-12

    ops = obj["operations"]
    assert set(ops) == REQUIRED_OPS, sorted(set(ops) ^ REQUIRED_OPS)
    cov = obj["coverage"]
    assert cov["functions_covered"] == sorted(REQUIRED_OPS)
    assert cov["transform_lengths"] == FFT_LENGTHS
    assert cov["transform_2d_shapes"] == [[2, 3], [4, 4], [3, 5]]
    assert cov["norms"] == ["backward", "forward", "ortho"]
    assert cov["operations"] == {op: len(cases) for op, cases in ops.items()}
    assert cov["total_cases"] == sum(len(cases) for cases in ops.values())

    seen_ids: set[str] = set()
    total = 0
    for op, cases in ops.items():
        assert cases, f"empty operation list: {op}"
        for case in cases:
            total += 1
            assert case["op"] == op, case
            cid = case["id"]
            assert cid not in seen_ids, f"duplicate case id: {cid}"
            seen_ids.add(cid)
            assert cid.startswith(op + ":"), cid
            if case["input"] is not None:
                rec = case["input"]
                assert rec["encoding"] in (
                    "ieee_be_hex",
                    "ieee_be_hex_complex_pairs",
                ), rec["encoding"]
                # Roundtrip decode/encode must preserve exact bits.
                arr = decode_array(rec)
                assert encode_array(arr) == rec, f"{cid}: input encode roundtrip"
            out = case["output"]
            assert out["encoding"] in (
                "ieee_be_hex",
                "ieee_be_hex_complex_pairs",
            ), out["encoding"]
            actual = encode_array(_call(case))
            _assert_same_array(out, actual, cid)

    errors = obj["error_contracts"]
    assert cov["error_contracts"] == len(errors)
    for case in errors:
        cid = case["id"]
        assert cid not in seen_ids, f"duplicate case id: {cid}"
        seen_ids.add(cid)
        assert case["op"] in REQUIRED_OPS, case
        try:
            _call(case)
        except Exception as exc:  # noqa: BLE001 - contract comparison
            expected = case["error"]
            assert type(exc).__name__ == expected["type"], (
                f"{cid}: exception type {type(exc).__name__!r} != "
                f"{expected['type']!r} (message={str(exc)!r})"
            )
            assert str(exc) == expected["message"], (
                f"{cid}: exception message {str(exc)!r} != "
                f"{expected['message']!r}"
            )
        else:
            raise AssertionError(f"{cid}: expected error but call succeeded")

    rendered = render_fft_summary(obj)
    actual_md = (VECTORS_DIR / "FFT.md").read_text(encoding="utf-8")
    assert actual_md == rendered, "FFT.md out of sync with render_fft_summary()"

    print(
        f"fft verify OK: {total} cases across {len(ops)} operations, "
        f"{len(errors)} error contracts, NumPy {obj['numpy_version']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
