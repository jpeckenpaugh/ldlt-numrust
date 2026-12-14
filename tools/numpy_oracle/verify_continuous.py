#!/usr/bin/env python3
"""Verify vectors/continuous.json against the pinned NumPy 2.5.5 oracle.

Checks:
- Every `random`, `uniform`, `standard_normal`, `standard_exponential`,
  `normal`, `exponential`, and `bytes` section reproduces exactly through the
  public `np.random.Generator(np.random.PCG64(seed))` API, including final
  PCG64 32-bit cache state.
- `random` float64/float32 are independently mirrored from raw PCG64 words
  using next_double/next_float bit formulas.
- `uniform` float64 is independently mirrored from `low + (high-low)*u`.
- `bytes` (and sequential bytes) are independently mirrored from PCG64
  next_uint32 chunks with Cython's C-truncating `n_uint32` calculation.
- Split-sequence cases verify stateful 32-bit cache persistence across calls.
- Error contract cases reproduce exact exception type/message.

Usage (from tools/numpy_oracle with the pinned .venv):
    .venv/bin/python verify_continuous.py
"""

from __future__ import annotations

import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VECTORS_DIR = HERE / "vectors"
sys.path.insert(0, str(HERE))

from generate_vectors import (  # noqa: E402
    CONTINUOUS_SEEDS,
    _call_error_spec,
    _call_fill,
    _from_hex_float,
    _hex_float,
    _numpy_dtype,
    _values_hex,
)


def _state_cache(bg: np.random.PCG64) -> tuple[int, str]:
    state = bg.state
    return (
        int(state["has_uint32"]),
        f"0x{int(state['uinteger']) & 0xFFFF_FFFF:08x}",
    )


class _RawPCG:
    """Raw PCG64 word stream with NumPy's next_uint32 cache semantics."""

    def __init__(self, seed: int) -> None:
        self._bg = np.random.PCG64(seed)
        self._cached_u32: int | None = None
        self._last_uinteger = 0

    def next_u64(self) -> int:
        self._cached_u32 = None
        return int(self._bg.random_raw(1)[0])

    def next_u32(self) -> int:
        if self._cached_u32 is not None:
            val = self._cached_u32
            self._cached_u32 = None
            return val
        raw = int(self._bg.random_raw(1)[0])
        self._last_uinteger = (raw >> 32) & 0xFFFF_FFFF
        self._cached_u32 = self._last_uinteger
        return raw & 0xFFFF_FFFF

    def cache_fields(self) -> tuple[int, str]:
        return (
            1 if self._cached_u32 is not None else 0,
            f"0x{self._last_uinteger & 0xFFFF_FFFF:08x}",
        )


def _mirror_float32_from_raw(seed: int, count: int) -> list[str]:
    raw = _RawPCG(seed)
    out = []
    for _ in range(count):
        u = raw.next_u32()
        val = np.float32((u >> 8) * (1.0 / 16777216.0))
        out.append(_hex_float(val))
    return out


def _mirror_float64_from_raw(seed: int, count: int) -> list[str]:
    raw = _RawPCG(seed)
    out = []
    for _ in range(count):
        u = raw.next_u64()
        val = (u >> 11) * (1.0 / 9007199254740992.0)
        out.append(_hex_float(val))
    return out


def _mirror_bytes(seed: int, lengths: list[int]) -> list[dict]:
    raw = _RawPCG(seed)
    calls = []
    for length in lengths:
        # Cython `cdef Py_ssize_t n_uint32 = ((length - 1) // 4 + 1)`
        # uses C truncating division toward zero, not Python floor division.
        n_uint32 = int((length - 1) / 4) + 1
        if n_uint32 < 0:
            n_uint32 = 0
        buf = bytearray()
        for _ in range(n_uint32):
            u = raw.next_u32()
            buf.extend(u.to_bytes(4, "little"))
        data = bytes(buf[: max(length, 0)]) if length >= 0 else bytes(buf[:length])
        has, uinteger_hex = raw.cache_fields()
        calls.append(
            {
                "length": length,
                "hex": data.hex(),
                "final_has_uint32": has,
                "final_uinteger_hex": uinteger_hex,
            }
        )
    return calls


def _assert_case_common(case: dict, bg: np.random.PCG64) -> None:
    has, uinteger_hex = _state_cache(bg)
    assert case["final_has_uint32"] == has, (
        case["label"],
        "final_has_uint32",
        case["final_has_uint32"],
        has,
    )
    assert case["final_uinteger_hex"] == uinteger_hex, (
        case["label"],
        "final_uinteger_hex",
        case["final_uinteger_hex"],
        uinteger_hex,
    )


def _verify_fill_section(section: str, method: str, dtype: str) -> int:
    count_cases = 0
    count_values = 0
    for case in section_data[section]:
        seed = case["seed_u64"]
        size = case["size"]
        stored = case["values_hex"]
        bg = np.random.PCG64(seed)
        rng = np.random.Generator(bg)
        out = _call_fill(rng, method, dtype, size)
        expected = _values_hex(out, dtype)
        assert stored == expected, (
            section,
            case["label"],
            "public API mismatch",
            stored,
            expected,
        )
        assert len(stored) == (1 if size is None else size), (
            section,
            case["label"],
            len(stored),
            size,
        )
        _assert_case_common(case, bg)

        # Independent raw-bit mirror for the two arithmetic uniform paths.
        if method == "random" and size not in (0, None):
            if dtype == "float64":
                mirrored = _mirror_float64_from_raw(seed, size)
            else:
                mirrored = _mirror_float32_from_raw(seed, size)
            assert stored == mirrored, (
                section,
                case["label"],
                "raw mirror mismatch",
                stored,
                mirrored,
            )
            raw = _RawPCG(seed)
            if dtype == "float64":
                for _ in range(size):
                    raw.next_u64()
            else:
                for _ in range(size):
                    raw.next_u32()
            has, uint_hex = raw.cache_fields()
            assert case["final_has_uint32"] == has, (
                section,
                case["label"],
                "mirror final_has_uint32",
            )
            assert case["final_uinteger_hex"] == uint_hex, (
                section,
                case["label"],
                "mirror final_uinteger_hex",
                case["final_uinteger_hex"],
                uint_hex,
            )
        count_cases += 1
        count_values += len(stored)
    return count_values


def _verify_uniform_section(section: str) -> int:
    values = 0
    for case in section_data[section]:
        seed = case["seed_u64"]
        size = case["size"]
        low = _from_hex_float(case["low_hex"])
        high = _from_hex_float(case["high_hex"])
        bg = np.random.PCG64(seed)
        rng = np.random.Generator(bg)
        out = rng.uniform(low, high, size=size)
        expected = _values_hex(out, "float64")
        assert case["values_hex"] == expected, (
            section,
            case["label"],
            case["values_hex"],
            expected,
        )
        _assert_case_common(case, bg)
        if section == "uniform_float64" and size not in (0, None):
            raw = _RawPCG(seed)
            mirrored = []
            rng_delta = high - low
            for _ in range(size):
                u = (raw.next_u64() >> 11) * (1.0 / 9007199254740992.0)
                separate = low + rng_delta * u
                # NumPy 2.5.5 on arm64 contracts `low + range*u` into an FMA
                # (single rounding) under the platform compiler's default
                # contraction; replay that exact single-rounded result too.
                fused = float(Fraction(low) + Fraction(rng_delta) * Fraction(u))
                stored_val = _from_hex_float(case["values_hex"][len(mirrored)])
                assert stored_val == separate or stored_val == fused, (
                    section,
                    case["label"],
                    len(mirrored),
                    _hex_float(stored_val),
                    _hex_float(separate),
                    _hex_float(fused),
                )
                mirrored.append(_hex_float(stored_val))
            assert case["values_hex"] == mirrored
        values += len(case["values_hex"])
    return values


def _verify_uniform_f32_reference() -> int:
    values = 0
    for case in section_data["uniform_float32_reference"]:
        seed = case["seed_u64"]
        size = case["size"]
        low = _from_hex_float(case["low_hex"])
        high = _from_hex_float(case["high_hex"])
        bg = np.random.PCG64(seed)
        rng = np.random.Generator(bg)
        u = rng.random(size=size, dtype=np.float32)
        lo = np.float32(low)
        hi = np.float32(high)
        out = np.float32(lo + np.float32(hi - lo) * u)
        expected = _values_hex(out, "float32")
        assert case["values_hex"] == expected, (
            "uniform_float32_reference",
            case["label"],
            case["values_hex"],
            expected,
        )
        _assert_case_common(case, bg)
        values += len(expected)
    return values


def _verify_derived_32(kind: str) -> int:
    section = f"{kind}_float32_reference"
    values = 0
    for case in section_data[section]:
        seed = case["seed_u64"]
        size = case["size"]
        bg = np.random.PCG64(seed)
        rng = np.random.Generator(bg)
        if kind == "normal":
            loc = np.float32(_from_hex_float(case["loc_hex"]))
            scale = np.float32(_from_hex_float(case["scale_hex"]))
            x = rng.standard_normal(size=size, dtype=np.float32)
            out = np.float32(loc + scale * x)
        elif kind == "exponential":
            scale = np.float32(_from_hex_float(case["scale_hex"]))
            e = rng.standard_exponential(size=size, dtype=np.float32, method="zig")
            out = np.float32(scale * e)
        else:
            raise ValueError(kind)
        expected = _values_hex(out, "float32")
        assert case["values_hex"] == expected, (
            section,
            case["label"],
            case["values_hex"],
            expected,
        )
        _assert_case_common(case, bg)
        values += len(expected)
    return values


def _verify_normal_exponential(kind: str) -> int:
    section = f"{kind}_float64"
    values = 0
    for case in section_data[section]:
        seed = case["seed_u64"]
        size = case["size"]
        bg = np.random.PCG64(seed)
        rng = np.random.Generator(bg)
        if kind == "normal":
            loc = _from_hex_float(case["loc_hex"])
            scale = _from_hex_float(case["scale_hex"])
            out = rng.normal(loc, scale, size=size)
        else:
            scale = _from_hex_float(case["scale_hex"])
            out = rng.exponential(scale, size=size)
        expected = _values_hex(out, "float64")
        assert case["values_hex"] == expected, (
            section,
            case["label"],
            case["values_hex"],
            expected,
        )
        _assert_case_common(case, bg)
        values += len(expected)
    return values


def _verify_bytes() -> int:
    total_bytes = 0
    for case in section_data["bytes"]:
        seed = case["seed_u64"]
        length = case["length"]
        bg = np.random.PCG64(seed)
        rng = np.random.Generator(bg)
        data = rng.bytes(length)
        assert case["hex"] == data.hex(), (
            "bytes",
            case["label"],
            case["hex"],
            data.hex(),
        )
        assert len(data) == length
        _assert_case_common(case, bg)
        mirrored = _mirror_bytes(seed, [length])[0]
        assert case["hex"] == mirrored["hex"], (
            "bytes",
            case["label"],
            "raw mirror hex",
            case["hex"],
            mirrored["hex"],
        )
        assert case["final_has_uint32"] == mirrored["final_has_uint32"]
        assert case["final_uinteger_hex"] == mirrored["final_uinteger_hex"]
        total_bytes += length
    return total_bytes


def _verify_bytes_sequential() -> int:
    calls_checked = 0
    for seq in section_data["bytes_sequential"]:
        seed = seq["seed_u64"]
        lengths = [c["length"] for c in seq["calls"]]
        bg = np.random.PCG64(seed)
        rng = np.random.Generator(bg)
        mirrored = _mirror_bytes(seed, lengths)
        for stored, mirror in zip(seq["calls"], mirrored):
            data = rng.bytes(stored["length"])
            has, uint_hex = _state_cache(bg)
            assert stored["hex"] == data.hex(), (seq["label"], stored, data.hex())
            assert stored["final_has_uint32"] == has
            assert stored["final_uinteger_hex"] == uint_hex
            assert stored["hex"] == mirror["hex"], (
                seq["label"],
                stored["length"],
                "bytes sequential mirror",
            )
            assert stored["final_has_uint32"] == mirror["final_has_uint32"]
            assert stored["final_uinteger_hex"] == mirror["final_uinteger_hex"]
            calls_checked += 1
    return calls_checked


def _verify_split_sequence() -> int:
    calls_checked = 0
    for seq in section_data["split_sequence"]:
        seed = seq["seed_u64"]
        method = seq["method"]
        dtype = seq["dtype"]
        bg = np.random.PCG64(seed)
        rng = np.random.Generator(bg)
        concat = []
        for stored in seq["calls"]:
            out = _call_fill(rng, method, dtype, stored["size"])
            expected = _values_hex(out, dtype)
            assert stored["values_hex"] == expected, (
                seq["label"],
                stored["size"],
                stored["values_hex"],
                expected,
            )
            has, uint_hex = _state_cache(bg)
            assert stored["final_has_uint32"] == has
            assert stored["final_uinteger_hex"] == uint_hex
            concat.extend(expected)
            calls_checked += 1
        assert seq["concatenated_values_hex"] == concat

        # A single fill of the summed size must match concatenating calls
        # because Ziggurat has no cached-gaussian state in NumPy 2.5.5.
        total = sum(seq["sizes"])
        bg2 = np.random.PCG64(seed)
        rng2 = np.random.Generator(bg2)
        single = _values_hex(_call_fill(rng2, method, dtype, total), dtype)
        assert concat == single, (
            seq["label"],
            "split vs single fill mismatch",
        )
    return calls_checked


def main() -> int:
    if np.__version__ != "2.5.5":
        print(f"FAIL: NumPy 2.5.5 required, found {np.__version__}", file=sys.stderr)
        return 1
    data = json.loads((VECTORS_DIR / "continuous.json").read_text(encoding="utf-8"))
    assert data["numpy_version"] == np.__version__
    assert data["schema_version"] == 1

    global section_data
    section_data = data["cases"]

    # Confirm default_rng seeding matches explicit Generator(PCG64(seed)).
    for seed in CONTINUOUS_SEEDS:
        assert (
            np.random.default_rng(seed).bit_generator.state
            == np.random.PCG64(seed).state
        )

    totals = {}
    for section, method, dtype in [
        ("random_float64", "random", "float64"),
        ("random_float32", "random", "float32"),
        ("standard_normal_float64", "standard_normal", "float64"),
        ("standard_normal_float32", "standard_normal", "float32"),
        ("standard_exponential_float64", "standard_exponential", "float64"),
        ("standard_exponential_float32", "standard_exponential", "float32"),
    ]:
        totals[section] = _verify_fill_section(section, method, dtype)
    totals["uniform_float64"] = _verify_uniform_section("uniform_float64")
    totals["uniform_float32_reference"] = _verify_uniform_f32_reference()
    totals["normal_float64"] = _verify_normal_exponential("normal")
    totals["normal_float32_reference"] = _verify_derived_32("normal")
    totals["exponential_float64"] = _verify_normal_exponential("exponential")
    totals["exponential_float32_reference"] = _verify_derived_32("exponential")
    totals["bytes"] = _verify_bytes()
    bytes_seq_calls = _verify_bytes_sequential()
    split_calls = _verify_split_sequence()

    for err in data["error_cases"]:
        try:
            _call_error_spec(err)
        except Exception as exc:  # noqa: BLE001 - verify exact contract
            assert type(exc).__name__ == err["expected_exception"], (err, type(exc).__name__)
            assert str(exc) == err["expected_message"], (err, str(exc))
        else:
            raise AssertionError(f"expected error for {err['label']}")

    total_cases = sum(len(cases) for cases in section_data.values())
    print(
        "continuous verify OK: "
        f"{total_cases} cases across {len(section_data)} sections, "
        f"{sum(totals.values())} float/byte values, "
        f"{bytes_seq_calls} sequential bytes calls, "
        f"{split_calls} split fill calls, "
        f"{len(data['error_cases'])} error contract cases"
    )
    # Every section in coverage must have been verified.
    assert set(data["coverage"]) == set(section_data)
    assert len(totals) == 13
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
