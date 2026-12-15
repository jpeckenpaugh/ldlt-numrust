#!/usr/bin/env python3
"""Deterministically generate the NumPy 2.5.5 oracle vectors for `numrust`.

Outputs JSON vector files and a checksummed manifest under `vectors/`.
Requires NumPy 2.5.5 in the active Python environment (see README.md).

Usage:
    python generate_vectors.py          # regenerate vectors + manifest
    python generate_vectors.py --check  # verify manifest/checksums only
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import platform
import struct
import sys
import warnings
from pathlib import Path

import numpy as np

from generate_semantics import (
    gen_array_semantics_vectors,
    gen_promotion_vectors,
    render_array_semantics_summary,
    render_promotion_summary,
)
from generate_fft_linalg import (
    gen_fft_vectors,
    gen_linalg_vectors,
    render_fft_summary,
    render_linalg_summary,
)

HERE = Path(__file__).resolve().parent
VECTORS_DIR = HERE / "vectors"
MANIFEST_PATH = VECTORS_DIR / "manifest.json"
SCRIPT_PATH = Path(__file__).resolve()
EXPECTED_NUMPY = "2.5.5"

MASK64 = (1 << 64) - 1


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def hex32(value: int) -> str:
    return f"0x{value:032x}"


def hex16(value: int) -> str:
    return f"0x{value:016x}"


# ---------------------------------------------------------------------------
# SeedSequence vectors
# ---------------------------------------------------------------------------

W32_SEEDS = [
    0,
    1,
    42,
    1234,
    9_223_372_036_854_775_808,
    18_446_744_073_709_551_615,
]

U128_CASES = [
    (1 << 128) - 1,
    18_446_744_073_709_551_623,
]


def gen_seed_sequence_vectors() -> dict:
    u32_cases = []
    for seed in W32_SEEDS:
        ss = np.random.SeedSequence(seed)
        words = [int(x) for x in ss.generate_state(8, np.uint32)]
        u32_cases.append({"seed_u64": seed, "words_u32": words})

    u64_cases = []
    for seed in [0, 42]:
        ss = np.random.SeedSequence(seed)
        words = [int(x) for x in ss.generate_state(4, np.uint64)]
        u64_cases.append({"seed_u64": seed, "words_u64": words})

    u128_cases = []
    for seed in U128_CASES:
        ss = np.random.SeedSequence(seed)
        words = [int(x) for x in ss.generate_state(4, np.uint64)]
        u128_cases.append({"seed_u128": str(seed), "words_u64": words})

    spawn_cases = []
    children = np.random.SeedSequence(1234).spawn(3)
    for i, child in enumerate(children):
        assert child.spawn_key == (i,)
        words = [int(x) for x in child.generate_state(4, np.uint64)]
        spawn_cases.append(
            {
                "seed_u128": "1234",
                "spawn_key": [i],
                "words_u64": words,
            }
        )
    manual = np.random.SeedSequence(42, spawn_key=(1, 2))
    assert manual.spawn_key == (1, 2)
    spawn_cases.append(
        {
            "seed_u128": "42",
            "spawn_key": [1, 2],
            "words_u64": [int(x) for x in manual.generate_state(4, np.uint64)],
        }
    )

    # Multi-word entropy list.
    ss_list = np.random.SeedSequence([1, 2, 3])
    words_list = [int(x) for x in ss_list.generate_state(8, np.uint32)]
    # Explicit little-endian uint32 entropy words must agree with list form.
    ss_words = np.random.SeedSequence(np.array([1, 2, 3], dtype=np.uint32))
    assert words_list == [int(x) for x in ss_words.generate_state(8, np.uint32)]

    # SeedSequence(2**256 + 12345), little-endian words:
    # [12345, 0, 0, 0, 0, 0, 0, 0, 1].
    big_words = [12345] + [0] * 7 + [1]
    ss_big = np.random.SeedSequence(2**256 + 12345)
    words_big = [int(x) for x in ss_big.generate_state(8, np.uint32)]

    multiword_cases = [
        {
            "entropy_words_u32": [1, 2, 3],
            "words_u32": words_list,
        },
        {
            "entropy_words_u32": big_words,
            "words_u32": words_big,
        },
    ]

    return {
        "schema_version": 1,
        "numpy_version": np.__version__,
        "cases": {
            "generate_state_u32_from_u64": u32_cases,
            "generate_state_u64_from_u64": u64_cases,
            "generate_state_u64_from_u128": u128_cases,
            "spawn": spawn_cases,
            "multiword_entropy": multiword_cases,
        },
    }


# ---------------------------------------------------------------------------
# PCG64 vectors
# ---------------------------------------------------------------------------

PCG_SEEDS = [0, 1, 42, 1234]
ADVANCE_SEED = 42
ADVANCE_DELTA = 123_456_789_012_345_678_901_234_567_890


def gen_pcg64_vectors() -> dict:
    raw_cases = []
    for seed in PCG_SEEDS:
        bg = np.random.PCG64(seed)
        state = bg.state
        st = int(state["state"]["state"])
        inc = int(state["state"]["inc"])
        raw = [int(x) for x in bg.random_raw(5)]
        # Fresh bit generator must have no pending 32-bit cache.
        assert state["has_uint32"] == 0
        raw_cases.append(
            {
                "seed_u64": seed,
                "state_hex": hex32(st),
                "inc_hex": hex32(inc),
                "raw_u64_hex": [hex16(x) for x in raw],
            }
        )

    # PCG64 32-bit layout: low 32 bits first, high 32 bits cached for next call.
    bg = np.random.PCG64(0)
    raw4 = [int(x) for x in bg.random_raw(4)]
    u32_pairs = [
        {
            "raw_u64_hex": hex16(raw),
            "low_u32": raw & 0xFFFF_FFFF,
            "high_u32": raw >> 32,
        }
        for raw in raw4
    ]

    bg = np.random.PCG64(ADVANCE_SEED)
    bg.advance(ADVANCE_DELTA)
    adv_state = int(bg.state["state"]["state"])
    adv_raw = [int(x) for x in bg.random_raw(3)]
    advance_cases = [
        {
            "seed_u64": ADVANCE_SEED,
            "advance": str(ADVANCE_DELTA),
            "state_after_hex": hex32(adv_state),
            "raw_u64_hex": [hex16(x) for x in adv_raw],
        }
    ]

    return {
        "schema_version": 1,
        "numpy_version": np.__version__,
        "raw_streams": raw_cases,
        "u32_split_seed_0": u32_pairs,
        "advance": advance_cases,
    }


# ---------------------------------------------------------------------------
# integers_u64 vectors (Generator.integers(..., dtype=uint64))
# ---------------------------------------------------------------------------

# Bounds mirror tests/numpy_vectors.rs. high is exclusive and may be 2**64.
EXISTING_INTEGER_CASES = [
    (0, 1, 2_147_483_647, 8),
    (1, 1, 2_147_483_647, 8),
    (42, 1, 2_147_483_647, 8),
    (7, 1, (1 << 33) + 123, 4),
    (3, 0, 1 << 32, 4),
    (9, 10, 1 << 64, 4),
    (5, 5, 6, 4),
    (0, 0, 1 << 64, 4),
    (123, 1 << 40, (1 << 63) + 7, 4),
]

# Extra cases chosen to exercise rejection loops in masked sampling as well as
# both the 32-bit and 64-bit masked/Lemire branches.
EXTRA_INTEGER_CASES = [
    # rng = 4, u32 mask = 7: frequent masked rejection.
    (0, 0, 5, 16),
    (1, 0, 5, 16),
    # rng = 2**32 + 4 > u32::MAX, mask = 2**33 - 1: ~50% rejection on u64 path.
    (2, 1 << 40, (1 << 40) + 0x1_0000_0005, 16),
    # rng = 2**32 - 2: exercises 32-bit Nelder/Lemire threshold near u32::MAX.
    (3, 0, 0xFFFF_FFFF, 8),
]


class _BitGenC(ctypes.Structure):
    _fields_ = [
        ("state", ctypes.c_void_p),
        ("next_uint64", ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p)),
        ("next_uint32", ctypes.CFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p)),
        ("next_double", ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_void_p)),
        ("next_raw", ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p)),
    ]


def _load_bounded_c_symbol():
    """Load NumPy's compiled C bounded-uint64 helper (for masked vectors)."""
    import numpy.random._bounded_integers as bounded

    lib = ctypes.CDLL(bounded.__file__)
    for symbol in ("random_bounded_uint64", "_random_bounded_uint64"):
        fn = getattr(lib, symbol, None)
        if fn is not None:
            fn.argtypes = [
                ctypes.POINTER(_BitGenC),
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_bool,
            ]
            fn.restype = ctypes.c_uint64
            return fn
    raise RuntimeError(
        "NumPy _bounded_integers library does not export random_bounded_uint64; "
        "cannot generate masked oracle vectors"
    )


def _make_bitgen_c(bg: np.random.PCG64) -> _BitGenC:
    c = bg.ctypes

    def fnptr(ctype, fn):
        return ctype(ctypes.cast(fn, ctypes.c_void_p).value)

    return _BitGenC(
        ctypes.c_void_p(c.state_address),
        fnptr(ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p), c.next_uint64),
        fnptr(ctypes.CFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p), c.next_uint32),
        fnptr(ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_void_p), c.next_double),
        ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p)(),
    )


def _gen_mask(max_value: int) -> int:
    mask = max_value & MASK64
    for shift in (1, 2, 4, 8, 16, 32):
        mask |= mask >> shift
    return mask & MASK64


def generate_bounded_uint64_c(
    c_fn,
    seed: int,
    low: int,
    high: int,
    count: int,
    use_masked: bool,
) -> list[int]:
    """Call NumPy 2.5.5's C `random_bounded_uint64` directly."""
    assert 0 <= low < high <= (1 << 64)
    bg = np.random.PCG64(seed)
    bitgen = _make_bitgen_c(bg)
    rng = (high - 1 - low) & MASK64
    mask = _gen_mask(rng)
    return [
        int(c_fn(ctypes.byref(bitgen), low, rng, mask, use_masked))
        for _ in range(count)
    ]


def generate_bounded_uint64_py(
    seed: int,
    low: int,
    high: int,
    count: int,
    use_masked: bool,
) -> list[int]:
    """Pure-Python mirror of `random_bounded_uint64_fill` for cross-checking."""
    assert 0 <= low < high <= (1 << 64)
    bg = np.random.PCG64(seed)
    raw_iter = iter(lambda: int(bg.random_raw(1)[0]), None)
    cached_u32 = None

    def next_u64() -> int:
        nonlocal cached_u32
        cached_u32 = None
        return next(raw_iter)

    def next_u32() -> int:
        nonlocal cached_u32
        if cached_u32 is not None:
            val = cached_u32
            cached_u32 = None
            return val
        val = next(raw_iter)
        cached_u32 = val >> 32
        return val & 0xFFFF_FFFF

    def lemire32(rng: int) -> int:
        rng_excl = rng + 1
        m = next_u32() * rng_excl
        leftover = m & 0xFFFF_FFFF
        if leftover < rng_excl:
            threshold = (0xFFFF_FFFF - rng) % rng_excl
            while leftover < threshold:
                m = next_u32() * rng_excl
                leftover = m & 0xFFFF_FFFF
        return m >> 32

    def lemire64(rng: int) -> int:
        rng_excl = rng + 1
        m = next_u64() * rng_excl
        leftover = m & MASK64
        if leftover < rng_excl:
            threshold = (MASK64 - rng) % rng_excl
            while leftover < threshold:
                m = next_u64() * rng_excl
                leftover = m & MASK64
        return m >> 64

    rng = (high - 1 - low) & MASK64
    mask = _gen_mask(rng)
    out = []
    for _ in range(count):
        if rng == 0:
            val = 0
        elif rng <= 0xFFFF_FFFF:
            if rng == 0xFFFF_FFFF:
                val = next_u32()
            elif use_masked:
                while (val := next_u32() & mask) > rng:
                    pass
            else:
                val = lemire32(rng)
        elif rng == MASK64:
            val = next_u64()
        elif use_masked:
            while (val := next_u64() & mask) > rng:
                pass
        else:
            val = lemire64(rng)
        out.append((low + val) & MASK64)
    return out


def gen_integers_u64_vectors() -> dict:
    c_fn = _load_bounded_c_symbol()
    cases = []
    all_base = EXISTING_INTEGER_CASES + EXTRA_INTEGER_CASES
    for seed, low, high, count in all_base:
        for use_masked in (False, True):
            values_c = generate_bounded_uint64_c(
                c_fn, seed, low, high, count, use_masked
            )
            values_py = generate_bounded_uint64_py(
                seed, low, high, count, use_masked
            )
            if values_c != values_py:
                raise AssertionError(
                    f"Python mirror disagrees with NumPy C for "
                    f"seed={seed} low={low} high={high} count={count} "
                    f"masked={use_masked}: {values_c} != {values_py}"
                )
            if not use_masked:
                # Public Generator.integers is the primary oracle for Lemire.
                public = [
                    int(x)
                    for x in np.random.default_rng(seed).integers(
                        low, high, size=count, dtype=np.uint64
                    )
                ]
                if values_c != public:
                    raise AssertionError(
                        f"C helper disagrees with Generator.integers for "
                        f"seed={seed} low={low} high={high}: "
                        f"{values_c} != {public}"
                    )
                values = public
            else:
                values = values_c
            cases.append(
                {
                    "seed_u64": seed,
                    "low_u64": low,
                    "high_u128": str(high),
                    "use_masked": use_masked,
                    "values_u64": values,
                }
            )
    return {
        "schema_version": 1,
        "numpy_version": np.__version__,
        "cases": cases,
    }


# ---------------------------------------------------------------------------
# integers_dtypes vectors (Generator.integers across every integer dtype)
# ---------------------------------------------------------------------------

INTEGER_DTYPE_SPECS = [
    {
        "name": "uint8",
        "bits": 8,
        "signed": False,
        "ct": ctypes.c_uint8,
        "fill_symbol": "random_bounded_uint8_fill",
    },
    {
        "name": "uint16",
        "bits": 16,
        "signed": False,
        "ct": ctypes.c_uint16,
        "fill_symbol": "random_bounded_uint16_fill",
    },
    {
        "name": "uint32",
        "bits": 32,
        "signed": False,
        "ct": ctypes.c_uint32,
        "fill_symbol": "random_bounded_uint32_fill",
    },
    {
        "name": "uint64",
        "bits": 64,
        "signed": False,
        "ct": ctypes.c_uint64,
        "fill_symbol": "random_bounded_uint64_fill",
    },
    {
        "name": "int8",
        "bits": 8,
        "signed": True,
        "ct": ctypes.c_uint8,
        "fill_symbol": "random_bounded_uint8_fill",
    },
    {
        "name": "int16",
        "bits": 16,
        "signed": True,
        "ct": ctypes.c_uint16,
        "fill_symbol": "random_bounded_uint16_fill",
    },
    {
        "name": "int32",
        "bits": 32,
        "signed": True,
        "ct": ctypes.c_uint32,
        "fill_symbol": "random_bounded_uint32_fill",
    },
    {
        "name": "int64",
        "bits": 64,
        "signed": True,
        "ct": ctypes.c_uint64,
        "fill_symbol": "random_bounded_uint64_fill",
    },
]


def _integer_case_hints(spec: dict) -> list[dict]:
    """Curated cases per integer dtype covering every bounded-int path."""
    bits = spec["bits"]
    signed = spec["signed"]
    card = 1 << bits
    lo = -(1 << (bits - 1)) if signed else 0
    hi = (1 << (bits - 1)) - 1 if signed else card - 1

    cases: list[dict] = []

    def add(
        label: str,
        seed: int,
        low: int,
        high: int | None,
        endpoint: bool,
        count: int,
    ) -> None:
        cases.append(
            {
                "label": label,
                "seed_u64": seed,
                "low": low,
                "high": high,
                "endpoint": endpoint,
                "size": count,
            }
        )

    # Full dtype range, both public bound spellings, plus high=None.
    add("full_range_open", 0, lo, hi + 1, False, 16)
    add("full_range_endpoint", 1, lo, hi, True, 16)
    add("high_none_full_unsigned" if not signed else "high_none_upper",
        2, hi + 1, None, False, 16)
    add("high_none_max_endpoint", 3, hi, None, True, 16)
    add("high_none_mid", 42, 5, None, False, 8)
    add("high_none_mid_endpoint", 7, 5, None, True, 8)

    # Degenerate single-value intervals (rng == 0) and low==high endpoint.
    add("single_value_open_max", 4, hi, hi + 1, False, 4)
    add("single_value_open_min", 5, lo, lo + 1, False, 4)
    add("single_value_endpoint_max", 6, hi, hi, True, 4)
    add("single_value_endpoint_min", 8, lo, lo, True, 4)

    # Small ranges: rng == 1, rng == 2, and a masked-rejection-heavy rng == 4
    # (mask 7, ~3/8 rejection).
    add("small_span_2", 9, 0, 2, False, 16)
    add("small_span_3", 10, 0, 3, False, 16)
    add("small_rejection_rng4", 0, 0, 5, False, 32)
    add("small_rejection_rng4_seed1", 1, 0, 5, False, 32)

    # Boundaries near dtype max, both forbidden-even-above-max and inclusive.
    add("near_max_span_3", 11, hi - 2, hi + 1, False, 16)
    add("near_max_endpoint_span_3", 12, hi - 2, hi, True, 16)

    # Width-specific buffered narrow path vs 32/64-bit paths.
    if bits == 8:
        add("buffered_medium_rejection", 13, 0 if not signed else -64,
            0x81 if not signed else 65, False, 32)
    elif bits == 16:
        add("buffered_medium_rejection", 13, 100 if not signed else -16384,
            100 + 0x4001 if not signed else 1, False, 32)
    elif bits == 32:
        if signed:
            add("medium_rejection", 13, lo, lo + 0x80000001, False, 24)
            add("near_u32_max_span", 14, lo, hi, False, 16)
        else:
            add("medium_rejection", 13, 1000, 1000 + 0x80000001, False, 24)
            add("u32_max_direct", 14, 0, 1 << 32, False, 16)
            add("near_u32_max_span", 15, 0, (1 << 32) - 1, False, 16)
    elif bits == 64:
        add("medium_rejection", 13, -(1 << 31) if signed else (1 << 40),
            (-(1 << 31) if signed else (1 << 40)) + 0x80000001, False, 24)
        add("u32_max_direct", 14, 0, 1 << 32, False, 16)
        add("u32_max_direct_offset", 15, 1 << 40, (1 << 40) + (1 << 32),
            False, 16)
        add("near_u32_max_span", 16, 0, (1 << 32) - 1, False, 16)
        add("wide_span_2p32_plus_1", 17, 0, (1 << 32) + 1, False, 16)
        # rng = 2**32 + 4, mask = 2**33 - 1: ~50% masked rejection on the
        # 64-bit rejection loop.
        add("wide_rejection_64", 18, 1 << 40,
            (1 << 40) + 0x1_0000_0005, False, 24)
        add("wide_rejection_64_seed2", 2, 1 << 40,
            (1 << 40) + 0x1_0000_0005, False, 24)
        if signed:
            add("wide_negative", 19, -(1 << 40),
                -(1 << 40) + 0x1_0000_0005, False, 16)
            add("near_i64_max_span_5", 20, hi - 4, hi + 1, False, 16)
            add("near_i64_max_endpoint_span_5", 21, hi - 4, hi, True, 16)
        else:
            add("near_u64_max_span_5", 20, (1 << 64) - 5, 1 << 64, False, 16)
            add("near_u64_max_endpoint_span_5", 21, (1 << 64) - 5,
                (1 << 64) - 1, True, 16)

    if signed:
        add("negative_range", 22, lo, lo + 50, False, 16)
        add("cross_zero", 23, -7, 8, False, 16)
        add("cross_zero_endpoint", 24, -7, 7, True, 16)
    else:
        add("offset_small", 22, 1, 6, False, 16)
        add("mid_upper_span_3", 23, hi - 4, hi - 1, False, 16)

    return cases


def _integer_error_cases() -> list[dict]:
    """API contract error cases mirroring NumPy 2.5.5 validation messages."""
    errors: list[dict] = []
    for spec in INTEGER_DTYPE_SPECS:
        name = spec["name"]
        bits = spec["bits"]
        signed = spec["signed"]
        card = 1 << bits
        lo = -(1 << (bits - 1)) if signed else 0
        hi = (1 << (bits - 1)) - 1 if signed else card - 1

        def add(
            label: str,
            low: int,
            high: int | None,
            endpoint: bool,
            exc_type: str,
            message: str,
            size: int = 3,
        ) -> None:
            errors.append(
                {
                    "label": label,
                    "dtype": name,
                    "seed_u64": 0,
                    "low": str(low),
                    "high": None if high is None else str(high),
                    "endpoint": endpoint,
                    "size": size,
                    "expected_exception": exc_type,
                    "expected_message": message,
                }
            )

        add("empty_open_low_equals_high", 5, 5, False, "ValueError",
            "low >= high")
        add("reversed_open", 6, 5, False, "ValueError", "low >= high")
        add("reversed_endpoint", 6, 5, True, "ValueError", "low > high")
        add("high_none_zero", 0, None, False, "ValueError", "high <= 0")
        add("high_none_negative", -1, None, False, "ValueError",
            "high <= 0")
        add("low_out_of_bounds", lo - 1, hi + 1, False, "ValueError",
            f"low is out of bounds for {name}")
        add("high_out_of_bounds_open", 0, hi + 2, False, "ValueError",
            f"high is out of bounds for {name}")
        add("high_out_of_bounds_endpoint", 0, hi + 1, True, "ValueError",
            f"high is out of bounds for {name}")
    return errors


def _cast_dtype(dtype_name: str):
    return getattr(np, dtype_name)


def _signed_value(raw: int, bits: int, signed: bool) -> int:
    if not signed:
        return raw
    sign_bit = 1 << (bits - 1)
    if raw & sign_bit:
        return raw - (1 << bits)
    return raw


def _load_bounded_fill_symbols() -> dict[str, object]:
    """Load NumPy's compiled per-width `random_bounded_*_fill` helpers."""
    import numpy.random._bounded_integers as bounded

    lib = ctypes.CDLL(bounded.__file__)
    loaded = {}
    for spec in INTEGER_DTYPE_SPECS:
        symbol = spec["fill_symbol"]
        if symbol in loaded:
            continue
        fn = getattr(lib, symbol, None)
        if fn is None:
            raise RuntimeError(
                f"NumPy _bounded_integers library does not export {symbol}; "
                "cannot generate masked integer dtype vectors"
            )
        ct = spec["ct"]
        fn.argtypes = [
            ctypes.POINTER(_BitGenC),
            ct,
            ct,
            ctypes.c_ssize_t,
            ctypes.c_bool,
            ctypes.POINTER(ct),
        ]
        fn.restype = None
        loaded[symbol] = fn
    return loaded


def _gen_mask_bits(max_value: int, bits: int) -> int:
    return _gen_mask(max_value) & ((1 << bits) - 1)


def generate_bounded_fill_c(
    c_fn,
    ct,
    bits: int,
    seed: int,
    low: int,
    high: int,
    count: int,
    use_masked: bool,
) -> list[int]:
    """Call NumPy 2.5.5's C `random_bounded_uint{8,16,32,64}_fill` helper."""
    modulus = 1 << bits
    off = low % modulus
    rng = (high - 1 - low) % modulus
    bg = np.random.PCG64(seed)
    bitgen = _make_bitgen_c(bg)
    out = (ct * count)()
    c_fn(ctypes.byref(bitgen), ct(off), ct(rng), count, use_masked, out)
    return [int(x) for x in out]


def generate_bounded_fill_py(
    bits: int,
    seed: int,
    low: int,
    high: int,
    count: int,
    use_masked: bool,
) -> list[int]:
    """Pure-Python mirror of NumPy 2.5.5's unsigned bounded fill helpers.

    Mirrors both the PCG64 next_uint32 cache and the local 32-bit draw buffer
    used by the 8/16-bit hidden buffered helpers. Signed dtypes call the
    unsigned helper for their width with two's-complement `off` and `rng` and
    reinterpret the stored bit pattern (matching `_rand_int*` in
    `_bounded_integers.pyx.in`).
    """
    modulus = 1 << bits
    mask_bits = modulus - 1
    off = low % modulus
    rng = (high - 1 - low) % modulus
    mask = _gen_mask_bits(rng, bits)

    bg = np.random.PCG64(seed)
    raw_iter = iter(lambda: int(bg.random_raw(1)[0]), None)
    cached_u32: int | None = None

    def next_u64() -> int:
        nonlocal cached_u32
        cached_u32 = None
        return next(raw_iter)

    def next_u32() -> int:
        nonlocal cached_u32
        if cached_u32 is not None:
            val = cached_u32
            cached_u32 = None
            return val
        val = next(raw_iter)
        cached_u32 = val >> 32
        return val & 0xFFFF_FFFF

    buf_word = 0
    buf_count = 0

    def buffered_u(bits_: int) -> int:
        nonlocal buf_word, buf_count
        if buf_count == 0:
            buf_word = next_u32()
            buf_count = (32 // bits_) - 1
        else:
            buf_word >>= bits_
            buf_count -= 1
        return buf_word & ((1 << bits_) - 1)

    def next_for_width(draw_bits: int) -> int:
        if draw_bits == 8:
            return buffered_u(8)
        if draw_bits == 16:
            return buffered_u(16)
        if draw_bits == 32:
            return next_u32()
        return next_u64()

    def draw_value(draw_bits: int, draw_rng: int, draw_mask: int) -> int:
        draw_mod_mask = (1 << draw_bits) - 1
        rng_excl = draw_rng + 1
        if draw_rng == 0:
            return 0
        if draw_rng == draw_mod_mask:
            return next_for_width(draw_bits) & draw_mod_mask
        if use_masked:
            while True:
                val = next_for_width(draw_bits) & draw_mask
                if val <= draw_rng:
                    return val
        m = next_for_width(draw_bits) * rng_excl
        leftover = m & draw_mod_mask
        if leftover < rng_excl:
            threshold = (draw_mod_mask - draw_rng) % rng_excl
            while leftover < threshold:
                m = next_for_width(draw_bits) * rng_excl
                leftover = m & draw_mod_mask
        return m >> draw_bits

    def draw() -> int:
        if rng == 0:
            return off
        if bits == 64 and rng <= 0xFFFF_FFFF:
            val = draw_value(32, rng, mask & 0xFFFF_FFFF)
        elif bits == 64:
            val = draw_value(64, rng, mask)
        else:
            val = draw_value(bits, rng, mask)
        return (off + val) & mask_bits

    return [draw() for _ in range(count)]


def _call_public_integers(
    spec: dict,
    seed: int,
    low: int,
    high: int | None,
    endpoint: bool,
    size: int,
) -> list[int]:
    rng = np.random.default_rng(seed)
    out = rng.integers(
        low,
        high,
        size=size,
        dtype=_cast_dtype(spec["name"]),
        endpoint=endpoint,
    )
    return [int(x) for x in out]


def gen_integers_dtypes_vectors() -> tuple[dict, dict]:
    fill_symbols = _load_bounded_fill_symbols()
    cases = []
    per_dtype = {}

    for spec in INTEGER_DTYPE_SPECS:
        name = spec["name"]
        bits = spec["bits"]
        signed = spec["signed"]
        ct = spec["ct"]
        c_fn = fill_symbols[spec["fill_symbol"]]
        dtype_cases = _integer_case_hints(spec)
        dtype_counts = {"cases": 0, "lemire": 0, "masked": 0}
        for hint in dtype_cases:
            low = hint["low"]
            high = hint["high"]
            endpoint = hint["endpoint"]
            count = hint["size"]
            # Resolve high=None and endpoint=True to the exclusive upper bound
            # used by the internal closed-interval bounded fill helper.
            if high is None:
                eff_low = 0
                eff_high_excl = low + 1 if endpoint else low
            else:
                eff_low = low
                eff_high_excl = high + 1 if endpoint else high
            assert eff_low < eff_high_excl, (name, hint)

            for use_masked in (False, True):
                values_c_raw = generate_bounded_fill_c(
                    c_fn, ct, bits, hint["seed_u64"], eff_low,
                    eff_high_excl, count, use_masked
                )
                values_py_raw = generate_bounded_fill_py(
                    bits, hint["seed_u64"], eff_low, eff_high_excl,
                    count, use_masked
                )
                if values_c_raw != values_py_raw:
                    raise AssertionError(
                        f"Python mirror disagrees with NumPy C for {name} "
                        f"{hint['label']} masked={use_masked}: "
                        f"{values_c_raw} != {values_py_raw}"
                    )
                values_c = [
                    _signed_value(v, bits, signed) for v in values_c_raw
                ]
                if not use_masked:
                    public = _call_public_integers(
                        spec, hint["seed_u64"], low, high, endpoint, count
                    )
                    if values_c != public:
                        raise AssertionError(
                            f"C helper disagrees with Generator.integers for "
                            f"{name} {hint['label']}: "
                            f"{values_c} != {public}"
                        )
                    values = public
                else:
                    values = values_c
                cases.append(
                    {
                        "label": hint["label"],
                        "dtype": name,
                        "seed_u64": hint["seed_u64"],
                        "low": str(low),
                        "high": None if high is None else str(high),
                        "endpoint": endpoint,
                        "size": count,
                        "use_masked": use_masked,
                        "values": values,
                    }
                )
                dtype_counts["cases"] += 1
                dtype_counts["lemire" if not use_masked else "masked"] += 1
        per_dtype[name] = dtype_counts

    error_cases = []
    for err in _integer_error_cases():
        spec = next(s for s in INTEGER_DTYPE_SPECS if s["name"] == err["dtype"])
        low = int(err["low"])
        high = None if err["high"] is None else int(err["high"])
        try:
            np.random.default_rng(err["seed_u64"]).integers(
                low,
                high,
                size=err["size"],
                dtype=_cast_dtype(err["dtype"]),
                endpoint=err["endpoint"],
            )
        except Exception as exc:  # noqa: BLE001 - record exact NumPy error
            actual_type = type(exc).__name__
            actual_message = str(exc)
        else:
            raise AssertionError(
                f"expected {err['expected_exception']} for {err['dtype']} "
                f"{err['label']}, but Generator.integers succeeded"
            )
        if (
            actual_type != err["expected_exception"]
            or actual_message != err["expected_message"]
        ):
            raise AssertionError(
                f"NumPy error mismatch for {err['dtype']} {err['label']}: "
                f"expected {err['expected_exception']}: "
                f"{err['expected_message']!r}, got "
                f"{actual_type}: {actual_message!r}"
            )
        error_cases.append(err)

    summary = {
        "dtypes": [spec["name"] for spec in INTEGER_DTYPE_SPECS],
        "per_dtype": per_dtype,
        "error_cases": len(error_cases),
    }
    obj = {
        "schema_version": 1,
        "numpy_version": np.__version__,
        "description": (
            "Generator(np.random.PCG64(seed)).integers vectors across all "
            "NumPy integer dtypes. Each success case has a Lemire "
            "(use_masked=false) and masked (use_masked=true) record. Lemire "
            "values come from the public Generator.integers API and are "
            "cross-checked against NumPy's compiled bounded-fill helper; "
            "masked values come from that compiled helper (ctypes, pinned to "
            "NumPy 2.5.5) and are cross-checked against a pure-Python mirror. "
            "Signed dtypes map to the same-width unsigned helper using "
            "two's-complement low/rng and are reinterpreted (see "
            "_bounded_integers.pyx.in _rand_int*)."
        ),
        "high_none_note": (
            "When high is null, Generator.integers(low, None, endpoint=E) "
            "means low=0 and high=low; endpoint=True is closed [0, low]."
        ),
        "masked_method": (
            "ctypes calls to NumPy 2.5.5 _bounded_integers.so exported "
            "random_bounded_uint{8,16,32,64}_fill with PCG64 bitgen; "
            "cross-checked with generate_bounded_fill_py."
        ),
        "summary": summary,
        "cases": cases,
        "error_cases": error_cases,
    }
    return obj, per_dtype


def render_integers_dtypes_summary(
    obj: dict, per_dtype: dict
) -> str:
    """Compact human-readable coverage summary for the integer dtype suite."""
    lines = [
        "# `Generator.integers` dtype vector coverage",
        "",
        f"Generated by `generate_vectors.py` against NumPy {obj['numpy_version']}.",
        "Source data: `vectors/integers_dtypes.json` (schema version "
        f"{obj['schema_version']}).",
        "",
        "Every successful case below has both a Lemire (`use_masked=false`, "
        "public `Generator.integers` oracle) and a masked (`use_masked=true`, "
        "compiled NumPy bounded-fill helper + pure-Python mirror) record. "
        "Signed dtypes use the same-width unsigned fill helper with "
        "two's-complement reinterpretation.",
        "",
        "| dtype | case records | Lemire | masked | open | endpoint | high=None | error contract cases |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    error_counts: dict[str, int] = {}
    for err in obj["error_cases"]:
        error_counts[err["dtype"]] = error_counts.get(err["dtype"], 0) + 1
    for spec in INTEGER_DTYPE_SPECS:
        name = spec["name"]
        dtype_cases = [c for c in obj["cases"] if c["dtype"] == name]
        open_n = sum(1 for c in dtype_cases if not c["endpoint"])
        end_n = sum(1 for c in dtype_cases if c["endpoint"])
        none_n = sum(1 for c in dtype_cases if c["high"] is None)
        counts = per_dtype[name]
        lines.append(
            f"| `{name}` | {counts['cases']} | {counts['lemire']} | "
            f"{counts['masked']} | {open_n} | {end_n} | {none_n} | "
            f"{error_counts.get(name, 0)} |"
        )
    total_cases = len(obj["cases"])
    lines += [
        "",
        f"Totals: {total_cases} value records across "
        f"{len(INTEGER_DTYPE_SPECS)} dtypes and "
        f"{len(obj['error_cases'])} expected-error contract records.",
        "",
        "## Path and edge coverage",
        "",
        "- Half-open `[low, high)`, `endpoint=True` `[low, high]`, and "
        "`high=None` (`[0, low)` / `[0, low]`) semantics.",
        "- Full dtype range (`uint8`/`uint16`/`uint32`/`uint64` inclusive "
        "max and `int8`–`int64` min..max), including `high = max + 1` "
        "where NumPy permits it, and single-value (`rng == 0`) intervals.",
        "- Bounds near type min/max, including `uint64`/`int64` max-end cases "
        "and `low == high` endpoint success; out-of-range bounds, empty "
        "ranges, reversed bounds, and `high=None` `high <= 0` errors are "
        "listed under `error_cases`.",
        "- Narrow 8/16-bit buffered draws (including 32-bit draw buffer reuse "
        "and masked rejection), 32-bit direct/Lemire threshold paths, and "
        "64-bit wide ranges (`rng > u32::MAX`, `rng == u32::MAX`, "
        "`rng == u64::MAX`) with rejection-loop cases.",
        "- `uint32`/`uint64` max boundary cases (`rng == 0xFFFFFFFF` direct "
        "32-bit draw, near-max `rng == 0xFFFFFFFE` Lemire threshold, "
        "`rng == 0xFFFFFFFFFFFFFFFF` direct 64-bit draw).",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# continuous vectors (Generator random/uniform/standard_normal/normal/
# exponential/standard_exponential/bytes with PCG64)
# ---------------------------------------------------------------------------

CONTINUOUS_SEEDS = PCG_SEEDS
CONTINUOUS_SIZES = [0, 1, 2, 3, 5, 7, 16, 100]
CONTINUOUS_BYTES_LENGTHS = [0, 1, 3, 4, 7, 8, 15, 16, 31, 100]

# Seeds found by inspecting how many raw words NumPy's Ziggurat paths consume
# (fast path = 1 draw; rejection/tail/fallback = 2+ draws, using libm/log1p/exp).
FALLBACK_SEEDS = {
    "standard_normal_float64": [15, 163, 61],
    "standard_normal_float32": [15, 163, 2429],
    "standard_exponential_float64": [82, 201],
    "standard_exponential_float32": [216, 4841],
}


def _hex_float(value) -> str:
    """Encode a float as a full-precision hex string (incl. nan/inf), no JSON NaN."""
    f = float(value)
    if math.isnan(f):
        return "nan"
    if math.isinf(f):
        return "inf" if f > 0 else "-inf"
    return f.hex()


def _from_hex_float(text: str) -> float:
    if text == "nan":
        return float("nan")
    if text == "inf":
        return float("inf")
    if text == "-inf":
        return float("-inf")
    return float.fromhex(text)


def _bitgen_cache(bg: np.random.PCG64) -> dict:
    state = bg.state
    return {
        "final_has_uint32": int(state["has_uint32"]),
        "final_uinteger_hex": f"0x{int(state['uinteger']) & 0xFFFF_FFFF:08x}",
    }


def _values_hex(out, dtype: str) -> list[str]:
    arr = np.asarray(out)
    if dtype == "float32":
        return [_hex_float(np.float32(v)) for v in arr.reshape(-1)]
    return [_hex_float(float(v)) for v in arr.reshape(-1)]


def _numpy_dtype(dtype: str):
    return np.float32 if dtype == "float32" else np.float64


def _call_fill(rng: np.random.Generator, method: str, dtype: str, size):
    dt = _numpy_dtype(dtype)
    if method == "random":
        return rng.random(size=size, dtype=dt)
    if method == "standard_normal":
        return rng.standard_normal(size=size, dtype=dt)
    if method == "standard_exponential":
        return rng.standard_exponential(size=size, dtype=dt, method="zig")
    raise ValueError(f"unknown fill method {method!r}")


def _make_fill_case(
    method: str, dtype: str, seed: int, size, label: str
) -> dict:
    bg = np.random.PCG64(seed)
    rng = np.random.Generator(bg)
    out = _call_fill(rng, method, dtype, size)
    case = {
        "label": label,
        "seed_u64": seed,
        "size": size,
        "values_hex": _values_hex(out, dtype),
    }
    case.update(_bitgen_cache(bg))
    return case


def _gen_fill_suite(method: str, dtype: str) -> list[dict]:
    cases: list[dict] = []
    for seed in CONTINUOUS_SEEDS:
        for size in CONTINUOUS_SIZES:
            cases.append(
                _make_fill_case(
                    method, dtype, seed, size, f"seed{seed}_size{size}"
                )
            )
    for seed in (0, 42):
        cases.append(
            _make_fill_case(method, dtype, seed, None, f"seed{seed}_scalar")
        )
    for seed in FALLBACK_SEEDS.get(f"{method}_{dtype}", []):
        for size in (1, 3):
            cases.append(
                _make_fill_case(
                    method,
                    dtype,
                    seed,
                    size,
                    f"fallback_plus_size{size}_seed{seed}",
                )
            )
    return cases


def _make_uniform_case(
    label: str, seed: int, low: float, high: float, size
) -> dict:
    bg = np.random.PCG64(seed)
    rng = np.random.Generator(bg)
    out = rng.uniform(low, high, size=size)
    case = {
        "label": label,
        "seed_u64": seed,
        "size": size,
        "low_hex": _hex_float(low),
        "high_hex": _hex_float(high),
        "values_hex": _values_hex(out, "float64"),
    }
    case.update(_bitgen_cache(bg))
    return case


def _make_normal_case(
    label: str, seed: int, loc: float, scale: float, size
) -> dict:
    bg = np.random.PCG64(seed)
    rng = np.random.Generator(bg)
    out = rng.normal(loc, scale, size=size)
    case = {
        "label": label,
        "seed_u64": seed,
        "size": size,
        "loc_hex": _hex_float(loc),
        "scale_hex": _hex_float(scale),
        "values_hex": _values_hex(out, "float64"),
    }
    case.update(_bitgen_cache(bg))
    return case


def _make_exponential_case(
    label: str, seed: int, scale: float, size
) -> dict:
    bg = np.random.PCG64(seed)
    rng = np.random.Generator(bg)
    out = rng.exponential(scale, size=size)
    case = {
        "label": label,
        "seed_u64": seed,
        "size": size,
        "scale_hex": _hex_float(scale),
        "values_hex": _values_hex(out, "float64"),
    }
    case.update(_bitgen_cache(bg))
    return case


def _make_uniform_f32_reference_case(
    label: str, seed: int, low: float, high: float, size: int
) -> dict:
    """Float32 reference derived with NumPy float32 ops (no public dtype= API)."""
    bg = np.random.PCG64(seed)
    rng = np.random.Generator(bg)
    u = rng.random(size=size, dtype=np.float32)
    lo = np.float32(low)
    hi = np.float32(high)
    range_f = np.float32(hi - lo)
    out = np.float32(lo + range_f * u)
    case = {
        "label": label,
        "seed_u64": seed,
        "size": size,
        "low_hex": _hex_float(lo),
        "high_hex": _hex_float(hi),
        "values_hex": _values_hex(out, "float32"),
    }
    case.update(_bitgen_cache(bg))
    return case


def _make_normal_f32_reference_case(
    label: str, seed: int, loc: float, scale: float, size: int
) -> dict:
    bg = np.random.PCG64(seed)
    rng = np.random.Generator(bg)
    x = rng.standard_normal(size=size, dtype=np.float32)
    loc_f = np.float32(loc)
    scale_f = np.float32(scale)
    out = np.float32(loc_f + scale_f * x)
    case = {
        "label": label,
        "seed_u64": seed,
        "size": size,
        "loc_hex": _hex_float(loc_f),
        "scale_hex": _hex_float(scale_f),
        "values_hex": _values_hex(out, "float32"),
    }
    case.update(_bitgen_cache(bg))
    return case


def _make_exponential_f32_reference_case(
    label: str, seed: int, scale: float, size: int
) -> dict:
    bg = np.random.PCG64(seed)
    rng = np.random.Generator(bg)
    e = rng.standard_exponential(size=size, dtype=np.float32, method="zig")
    scale_f = np.float32(scale)
    out = np.float32(scale_f * e)
    case = {
        "label": label,
        "seed_u64": seed,
        "size": size,
        "scale_hex": _hex_float(scale_f),
        "values_hex": _values_hex(out, "float32"),
    }
    case.update(_bitgen_cache(bg))
    return case


def _make_bytes_case(label: str, seed: int, length: int) -> dict:
    bg = np.random.PCG64(seed)
    rng = np.random.Generator(bg)
    data = rng.bytes(length)
    case = {
        "label": label,
        "seed_u64": seed,
        "length": length,
        "hex": data.hex(),
    }
    case.update(_bitgen_cache(bg))
    return case


def _gen_random_cases() -> tuple[list[dict], list[dict]]:
    return (
        _gen_fill_suite("random", "float64"),
        _gen_fill_suite("random", "float32"),
    )


def _gen_uniform_cases() -> tuple[list[dict], list[dict]]:
    # (label, low, high, sizes) with fresh seed 0 and 42 for every config.
    configs = [
        ("default", 0.0, 1.0, [1, 2, 3, 5, 7, 16, 100]),
        ("negative_range", -5.0, -1.0, [1, 2, 3, 5, 16]),
        ("cross_zero", -1.0, 1.0, [1, 2, 5, 16]),
        ("offset_large", 1.0e12, 1.0e12 + 7.0, [1, 2, 5, 16]),
        ("large_span", -1.0e300, 1.0e300, [1, 5]),
        ("negative_large", -1.0e308, -1.0e307, [1, 5]),
        ("equal_positive", 2.5, 2.5, [1, 3, 16]),
        ("equal_negative", -7.25, -7.25, [1, 3]),
        ("equal_neg_zero_low", -0.0, 0.0, [1, 3]),
        ("small_range", 0.0, 1.0e-300, [1, 5, 16]),
        ("subnormal_high", 0.0, 5.0e-324, [1, 5]),
    ]
    cases: list[dict] = []
    for name, low, high, sizes in configs:
        for seed in (0, 42):
            for size in sizes:
                cases.append(
                    _make_uniform_case(
                        f"{name}_seed{seed}_size{size}",
                        seed,
                        low,
                        high,
                        size,
                    )
                )
    for seed in (0, 1, 42, 1234):
        cases.append(
            _make_uniform_case(
                f"default_seed{seed}_scalar", seed, 0.0, 1.0, None
            )
        )
    for seed in (1, 1234):
        for size in (5, 16):
            cases.append(
                _make_uniform_case(
                    f"cross_zero_seed{seed}_size{size}",
                    seed,
                    -1.0,
                    1.0,
                    size,
                )
            )

    f32_configs = [
        ("default", 0.0, 1.0, [1, 2, 3, 5, 7, 16, 100]),
        ("negative_range", -5.0, -1.0, [1, 2, 5, 16]),
        ("cross_zero", -1.0, 1.0, [1, 2, 5, 16]),
        ("offset_1000", 1000.0, 1007.0, [1, 2, 5, 16]),
        ("equal_positive", 2.5, 2.5, [1, 3, 16]),
        ("negative_large", -1.0e30, -1.0e29, [1, 5]),
        ("small_range", 0.0, 1.0e-30, [1, 5]),
    ]
    f32_cases: list[dict] = []
    for name, low, high, sizes in f32_configs:
        for seed in (0, 42):
            for size in sizes:
                f32_cases.append(
                    _make_uniform_f32_reference_case(
                        f"{name}_seed{seed}_size{size}",
                        seed,
                        low,
                        high,
                        size,
                    )
                )
    return cases, f32_cases


def _gen_normal_cases() -> tuple[list[dict], list[dict]]:
    configs = [
        ("standard", 0.0, 1.0, [1, 2, 3, 5, 7, 16, 100]),
        ("shifted", 3.0, 2.5, [1, 2, 3, 5, 7, 16, 100]),
        ("negative_both", -5.0, 2.0, [1, 2, 5, 16]),
        ("large_loc", 1.0e6, 1.0e-3, [1, 2, 5, 16]),
        ("scale_zero", 3.0, 0.0, [1, 2, 3, 5]),
        ("scale_zero_origin", 0.0, 0.0, [1, 3, 16]),
        ("loc_neg_zero_scale_zero", -0.0, 0.0, [1, 3, 5]),
        ("scale_nan", 0.0, float("nan"), [1, 3]),
        ("loc_nan_scale_zero", float("nan"), 0.0, [1, 3]),
        ("loc_nan_scale_one", float("nan"), 1.0, [1, 3]),
        ("scale_inf", 0.0, float("inf"), [1, 3, 5]),
        ("loc_inf_scale_one", float("inf"), 1.0, [1, 3]),
    ]
    cases: list[dict] = []
    for name, loc, scale, sizes in configs:
        seeds = (0, 1, 42, 1234) if name in ("standard", "shifted") else (0, 42)
        for seed in seeds:
            for size in sizes:
                cases.append(
                    _make_normal_case(
                        f"{name}_seed{seed}_size{size}",
                        seed,
                        loc,
                        scale,
                        size,
                    )
                )
    for seed in (0, 42):
        cases.append(
            _make_normal_case(
                f"standard_seed{seed}_scalar", seed, 0.0, 1.0, None
            )
        )
    # Standard-normal fallback seeds through the public normal() API.
    for seed in (15, 163):
        cases.append(
            _make_normal_case(
                f"fallback_seed{seed}_size1", seed, 0.0, 1.0, 1
            )
        )

    f32_configs = [
        ("standard", 0.0, 1.0, [1, 2, 3, 5, 7, 16, 100]),
        ("shifted", 3.0, 2.5, [1, 2, 3, 5, 7, 16, 100]),
        ("negative_both", -5.0, 2.0, [1, 2, 5, 16]),
        ("large_loc", 1.0e6, 1.0e-3, [1, 2, 5, 16]),
        ("scale_zero", 3.0, 0.0, [1, 2, 3, 5]),
        ("scale_nan", 0.0, float("nan"), [1, 3]),
        ("scale_inf", 0.0, float("inf"), [1, 3]),
    ]
    f32_cases: list[dict] = []
    for name, loc, scale, sizes in f32_configs:
        for seed in (0, 42):
            for size in sizes:
                f32_cases.append(
                    _make_normal_f32_reference_case(
                        f"{name}_seed{seed}_size{size}",
                        seed,
                        loc,
                        scale,
                        size,
                    )
                )
    return cases, f32_cases


def _gen_exponential_cases() -> tuple[list[dict], list[dict]]:
    configs = [
        ("standard", 1.0, [1, 2, 3, 5, 7, 16, 100]),
        ("scale_2_5", 2.5, [1, 2, 3, 5, 7, 16, 100]),
        ("scale_small", 1.0e-3, [1, 2, 5, 16]),
        ("scale_large", 1.0e12, [1, 2, 5, 16]),
        ("scale_zero", 0.0, [1, 2, 3, 5, 16]),
        ("scale_nan", float("nan"), [1, 3]),
        ("scale_inf", float("inf"), [1, 3, 5]),
        ("scale_subnormal", 5.0e-324, [1, 3]),
    ]
    cases: list[dict] = []
    for name, scale, sizes in configs:
        seeds = (0, 1, 42, 1234) if name in ("standard", "scale_2_5") else (0, 42)
        for seed in seeds:
            for size in sizes:
                cases.append(
                    _make_exponential_case(
                        f"{name}_seed{seed}_size{size}",
                        seed,
                        scale,
                        size,
                    )
                )
    for seed in (0, 42):
        cases.append(
            _make_exponential_case(
                f"standard_seed{seed}_scalar", seed, 1.0, None
            )
        )
    for seed in (82, 201):
        cases.append(
            _make_exponential_case(
                f"fallback_seed{seed}_size1", seed, 2.5, 1
            )
        )

    f32_configs = [
        ("standard", 1.0, [1, 2, 3, 5, 7, 16, 100]),
        ("scale_2_5", 2.5, [1, 2, 3, 5, 7, 16, 100]),
        ("scale_zero", 0.0, [1, 2, 3, 5, 16]),
        ("scale_nan", float("nan"), [1, 3]),
        ("scale_inf", float("inf"), [1, 3]),
    ]
    f32_cases: list[dict] = []
    for name, scale, sizes in f32_configs:
        for seed in (0, 42):
            for size in sizes:
                f32_cases.append(
                    _make_exponential_f32_reference_case(
                        f"{name}_seed{seed}_size{size}",
                        seed,
                        scale,
                        size,
                    )
                )
    return cases, f32_cases


def _gen_bytes_cases() -> list[dict]:
    cases: list[dict] = []
    for seed in CONTINUOUS_SEEDS:
        for length in CONTINUOUS_BYTES_LENGTHS:
            cases.append(
                _make_bytes_case(
                    f"seed{seed}_length{length}", seed, length
                )
            )
    return cases


def _gen_bytes_sequential_cases() -> list[dict]:
    sequences = [
        ("seed0_cache_reuse_0_1_3_4_7", 0, [0, 1, 3, 4, 7]),
        ("seed42_tricky_split", 42, [1, 3, 4, 5, 7, 8]),
        ("seed1_lengths", 1, [0, 0, 1, 3, 4, 15, 16]),
        ("seed1234_lengths", 1234, [31, 1, 2, 3, 100]),
    ]
    out = []
    for label, seed, lengths in sequences:
        bg = np.random.PCG64(seed)
        rng = np.random.Generator(bg)
        calls = []
        for length in lengths:
            data = rng.bytes(length)
            call = {"length": length, "hex": data.hex()}
            call.update(_bitgen_cache(bg))
            calls.append(call)
        out.append({"label": label, "seed_u64": seed, "calls": calls})
    return out


def _gen_split_sequence_cases() -> list[dict]:
    specs = [
        ("random", "float64", 42, [1, 2, 3, 5, 7]),
        ("random", "float32", 42, [1, 2, 3, 5, 7]),
        ("standard_normal", "float64", 42, [1, 2, 3, 5, 7]),
        ("standard_normal", "float32", 42, [1, 2, 3, 5, 7]),
        ("standard_exponential", "float64", 42, [1, 2, 3, 5]),
        ("standard_exponential", "float32", 42, [1, 2, 3, 5]),
    ]
    out = []
    for method, dtype, seed, sizes in specs:
        bg = np.random.PCG64(seed)
        rng = np.random.Generator(bg)
        calls = []
        concatenated: list[str] = []
        for size in sizes:
            value = _call_fill(rng, method, dtype, size)
            vals = _values_hex(value, dtype)
            concatenated.extend(vals)
            call = {"size": size, "values_hex": vals}
            call.update(_bitgen_cache(bg))
            calls.append(call)
        out.append(
            {
                "label": f"{method}_{dtype}_seed{seed}",
                "method": method,
                "dtype": dtype,
                "seed_u64": seed,
                "sizes": sizes,
                "calls": calls,
                "concatenated_values_hex": concatenated,
            }
        )
    return out


def _continuous_error_specs() -> list[dict]:
    return [
        {
            "label": "uniform_reversed",
            "kind": "distribution",
            "method": "uniform",
            "params": {"low_hex": _hex_float(2.0), "high_hex": _hex_float(1.0), "size": 3},
            "expected_exception": "ValueError",
            "expected_message": "high - low < 0",
        },
        {
            "label": "uniform_reversed_negative_zero_range",
            "kind": "distribution",
            "method": "uniform",
            "params": {"low_hex": _hex_float(0.0), "high_hex": _hex_float(-0.0), "size": 3},
            "expected_exception": "ValueError",
            "expected_message": "high - low < 0",
        },
        {
            "label": "uniform_nan_low",
            "kind": "distribution",
            "method": "uniform",
            "params": {"low_hex": "nan", "high_hex": _hex_float(1.0), "size": 2},
            "expected_exception": "OverflowError",
            "expected_message": "high - low range exceeds valid bounds",
        },
        {
            "label": "uniform_nan_high",
            "kind": "distribution",
            "method": "uniform",
            "params": {"low_hex": _hex_float(0.0), "high_hex": "nan", "size": 2},
            "expected_exception": "OverflowError",
            "expected_message": "high - low range exceeds valid bounds",
        },
        {
            "label": "uniform_inf_high",
            "kind": "distribution",
            "method": "uniform",
            "params": {"low_hex": _hex_float(0.0), "high_hex": "inf", "size": 2},
            "expected_exception": "OverflowError",
            "expected_message": "high - low range exceeds valid bounds",
        },
        {
            "label": "uniform_neg_inf_low",
            "kind": "distribution",
            "method": "uniform",
            "params": {"low_hex": "-inf", "high_hex": _hex_float(1.0), "size": 2},
            "expected_exception": "OverflowError",
            "expected_message": "high - low range exceeds valid bounds",
        },
        {
            "label": "uniform_equal_inf",
            "kind": "distribution",
            "method": "uniform",
            "params": {"low_hex": "inf", "high_hex": "inf", "size": 2},
            "expected_exception": "OverflowError",
            "expected_message": "high - low range exceeds valid bounds",
        },
        {
            "label": "uniform_finite_diff_overflow",
            "kind": "distribution",
            "method": "uniform",
            "params": {"low_hex": _hex_float(-1.0e308), "high_hex": _hex_float(1.0e308), "size": 2},
            "expected_exception": "OverflowError",
            "expected_message": "high - low range exceeds valid bounds",
        },
        {
            "label": "uniform_array_nonfinite",
            "kind": "uniform_array_nonfinite",
            "low_hex": [_hex_float(0.0), "inf"],
            "high_hex": [_hex_float(1.0), _hex_float(2.0)],
            "expected_exception": "OverflowError",
            "expected_message": "Range exceeds valid bounds",
        },
        {
            "label": "normal_negative_scale",
            "kind": "distribution",
            "method": "normal",
            "params": {"loc_hex": _hex_float(0.0), "scale_hex": _hex_float(-1.0), "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "scale < 0",
        },
        {
            "label": "normal_negative_inf_scale",
            "kind": "distribution",
            "method": "normal",
            "params": {"loc_hex": _hex_float(0.0), "scale_hex": "-inf", "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "scale < 0",
        },
        {
            "label": "normal_negative_zero_scale",
            "kind": "distribution",
            "method": "normal",
            "params": {"loc_hex": _hex_float(2.0), "scale_hex": _hex_float(-0.0), "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "scale < 0",
        },
        {
            "label": "exponential_negative_scale",
            "kind": "distribution",
            "method": "exponential",
            "params": {"scale_hex": _hex_float(-1.0), "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "scale < 0",
        },
        {
            "label": "exponential_negative_inf_scale",
            "kind": "distribution",
            "method": "exponential",
            "params": {"scale_hex": "-inf", "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "scale < 0",
        },
        {
            "label": "exponential_negative_zero_scale",
            "kind": "distribution",
            "method": "exponential",
            "params": {"scale_hex": _hex_float(-0.0), "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "scale < 0",
        },
        {
            "label": "random_unsupported_float16",
            "kind": "dtype_error",
            "method": "random",
            "dtype": "float16",
            "size": 2,
            "expected_exception": "TypeError",
            "expected_message": "Unsupported dtype dtype('float16') for random",
        },
        {
            "label": "standard_normal_unsupported_float16",
            "kind": "dtype_error",
            "method": "standard_normal",
            "dtype": "float16",
            "size": 2,
            "expected_exception": "TypeError",
            "expected_message": "Unsupported dtype dtype('float16') for standard_normal",
        },
        {
            "label": "standard_exponential_unsupported_float16",
            "kind": "dtype_error",
            "method": "standard_exponential",
            "dtype": "float16",
            "size": 2,
            "expected_exception": "TypeError",
            "expected_message": "Unsupported dtype dtype('float16') for standard_exponential",
        },
        {
            "label": "uniform_dtype_kwarg_unsupported",
            "kind": "kwargs_error",
            "method": "uniform",
            "args": [_hex_float(0.0), _hex_float(1.0)],
            "kwargs": {"size": 2, "dtype": "float32"},
            "expected_exception": "TypeError",
            "expected_message": "uniform() got an unexpected keyword argument 'dtype'",
        },
        {
            "label": "normal_dtype_kwarg_unsupported",
            "kind": "kwargs_error",
            "method": "normal",
            "args": [_hex_float(0.0), _hex_float(1.0)],
            "kwargs": {"size": 2, "dtype": "float32"},
            "expected_exception": "TypeError",
            "expected_message": "normal() got an unexpected keyword argument 'dtype'",
        },
        {
            "label": "exponential_dtype_kwarg_unsupported",
            "kind": "kwargs_error",
            "method": "exponential",
            "args": [_hex_float(1.0)],
            "kwargs": {"size": 2, "dtype": "float32"},
            "expected_exception": "TypeError",
            "expected_message": "exponential() got an unexpected keyword argument 'dtype'",
        },
    ]


def _call_error_spec(spec: dict) -> None:
    rng = np.random.Generator(np.random.PCG64(0))
    kind = spec["kind"]
    if kind == "distribution":
        params = spec["params"]
        size = params["size"]
        method = spec["method"]
        if method == "uniform":
            rng.uniform(
                _from_hex_float(params["low_hex"]),
                _from_hex_float(params["high_hex"]),
                size=size,
            )
        elif method == "normal":
            rng.normal(
                _from_hex_float(params["loc_hex"]),
                _from_hex_float(params["scale_hex"]),
                size=size,
            )
        elif method == "exponential":
            rng.exponential(
                _from_hex_float(params["scale_hex"]), size=size
            )
        else:
            raise ValueError(f"unknown error method {method!r}")
    elif kind == "uniform_array_nonfinite":
        low = np.array(
            [_from_hex_float(x) for x in spec["low_hex"]], dtype=np.float64
        )
        high = np.array(
            [_from_hex_float(x) for x in spec["high_hex"]], dtype=np.float64
        )
        rng.uniform(low, high)
    elif kind == "dtype_error":
        fn = getattr(rng, spec["method"])
        fn(size=spec["size"], dtype=getattr(np, spec["dtype"]))
    elif kind == "kwargs_error":
        fn = getattr(rng, spec["method"])
        args = [_from_hex_float(x) for x in spec["args"]]
        kwargs = dict(spec["kwargs"])
        if "dtype" in kwargs:
            kwargs["dtype"] = getattr(np, kwargs["dtype"])
        fn(*args, **kwargs)
    else:
        raise ValueError(f"unknown error kind {kind!r}")


def _validate_continuous_error_specs() -> list[dict]:
    error_cases = []
    for spec in _continuous_error_specs():
        try:
            _call_error_spec(spec)
        except Exception as exc:  # noqa: BLE001 - record/check exact NumPy error
            actual_type = type(exc).__name__
            actual_message = str(exc)
        else:
            raise AssertionError(
                f"expected {spec['expected_exception']} for "
                f"{spec['label']}, but call succeeded"
            )
        if (
            actual_type != spec["expected_exception"]
            or actual_message != spec["expected_message"]
        ):
            raise AssertionError(
                f"NumPy error mismatch for {spec['label']}: expected "
                f"{spec['expected_exception']}: {spec['expected_message']!r}, "
                f"got {actual_type}: {actual_message!r}"
            )
        error_cases.append(spec)
    return error_cases


def gen_continuous_vectors() -> tuple[dict, dict]:
    if np.random.default_rng(42).bit_generator.__class__ is not np.random.PCG64:
        raise AssertionError("default_rng no longer uses PCG64")
    for seed in CONTINUOUS_SEEDS:
        if (
            np.random.default_rng(seed).bit_generator.state
            != np.random.PCG64(seed).state
        ):
            raise AssertionError(
                f"default_rng({seed}) state differs from Generator(PCG64({seed}))"
            )

    random_f64, random_f32 = _gen_random_cases()
    uniform_f64, uniform_f32_ref = _gen_uniform_cases()
    stdnorm_f64 = _gen_fill_suite("standard_normal", "float64")
    stdnorm_f32 = _gen_fill_suite("standard_normal", "float32")
    stdexp_f64 = _gen_fill_suite("standard_exponential", "float64")
    stdexp_f32 = _gen_fill_suite("standard_exponential", "float32")
    normal_f64, normal_f32_ref = _gen_normal_cases()
    exponential_f64, exponential_f32_ref = _gen_exponential_cases()
    bytes_cases = _gen_bytes_cases()
    bytes_sequential = _gen_bytes_sequential_cases()
    split_sequence = _gen_split_sequence_cases()
    error_cases = _validate_continuous_error_specs()

    sections = {
        "random_float64": random_f64,
        "random_float32": random_f32,
        "uniform_float64": uniform_f64,
        "uniform_float32_reference": uniform_f32_ref,
        "standard_normal_float64": stdnorm_f64,
        "standard_normal_float32": stdnorm_f32,
        "standard_exponential_float64": stdexp_f64,
        "standard_exponential_float32": stdexp_f32,
        "normal_float64": normal_f64,
        "normal_float32_reference": normal_f32_ref,
        "exponential_float64": exponential_f64,
        "exponential_float32_reference": exponential_f32_ref,
        "bytes": bytes_cases,
        "bytes_sequential": bytes_sequential,
        "split_sequence": split_sequence,
    }
    coverage = {}
    for name, cases in sections.items():
        if name in ("bytes_sequential", "split_sequence"):
            coverage[name] = {"cases": len(cases)}
            continue
        values = 0
        for case in cases:
            if "values_hex" in case:
                values += len(case["values_hex"])
            elif "hex" in case:
                values += len(case["hex"]) // 2
        coverage[name] = {
            "cases": len(cases),
            "values": values,
        }

    api_contract_notes = {
        "generator": (
            "All vectors use np.random.Generator(np.random.PCG64(seed)); "
            "default_rng(seed) is verified to produce identical PCG64 state "
            "for the seeds used here (0, 1, 42, 1234) and matches pcg64.json."
        ),
        "public_dtype_support": {
            "random": "float64/float32 via dtype=; other dtypes TypeError",
            "standard_normal": "float64/float32 via dtype=; other dtypes TypeError",
            "standard_exponential": "float64/float32 via dtype=; method='zig' or 'inv'",
            "uniform": "float64 only in NumPy 2.5.5; no dtype keyword",
            "normal": "float64 only in NumPy 2.5.5; no dtype keyword",
            "exponential": "float64 only in NumPy 2.5.5; no dtype keyword",
        },
        "float32_reference_note": (
            "uniform_float32_reference, normal_float32_reference and "
            "exponential_float32_reference are derived using public NumPy "
            "float32 primitives and explicit float32 arithmetic because "
            "NumPy 2.5.5's public uniform/normal/exponential methods do not "
            "accept dtype. Formulas: uniform = low + (high-low)*random_f32; "
            "normal = loc + scale*standard_normal_f32; "
            "exponential = scale*standard_exponential_f32 (zig)."
        ),
        "algorithm_notes": {
            "random": (
                "float64: next_double = (next_uint64 >> 11) * 2^-53. "
                "float32: next_float = (next_uint32 >> 8) * 2^-24."
            ),
            "uniform": (
                "C random_uniform(bitgen, low, range) = low + range * "
                "next_double, with range = high - low validated before drawing. "
                "On NumPy's arm64 build the compiler contracts this expression "
                "into a fused multiply-add (single rounding), which can differ "
                "by 1 ULP from separate multiply+add on other platforms/compilers."
            ),
            "standard_normal": (
                "Ziggurat (Marsaglia-Tsang) from distributions.c. No Box-Muller/"
                "gauss cache exists in NumPy 2.5.5; draws are stateless apart "
                "from PCG64's 32-bit cache used by float32 next_uint32. Fast "
                "path is arithmetic only; rejection/tail branches use log1p/"
                "exp (double) or log1pf/expf (float32)."
            ),
            "standard_exponential": (
                "Ziggurat from distributions.c. Fast path arithmetic only; "
                "tail/index-0 branch uses log1p or exp (log1pf/expf for "
                "float32)."
            ),
            "normal": (
                "loc + scale * standard_normal (double-precision public API). "
                "Compiler FMA contraction of the multiply-add can cause 1-ULP "
                "differences across builds/platforms."
            ),
            "exponential": (
                "scale * random_standard_exponential (Ziggurat; not inverse-CDF "
                "log1p unless standard_exponential method='inv'). This is a "
                "single multiply (no FMA ambiguity), but its Ziggurat fallback "
                "branches call libm log1p/exp."
            ),
            "bytes": (
                "Implemented as integers(0, 2**32, size=n_uint32, "
                "dtype=uint32).astype('<u4').tobytes()[:length], where Cython "
                "computes n_uint32 = ((length - 1) // 4 + 1) with C truncating "
                "division. Thus length=0 computes n_uint32=1 and consumes one "
                "next_uint32 (leaving PCG64's 32-bit cache populated), then "
                "slices to empty. Output is little-endian 32-bit chunks, "
                "independent of host endianness."
            ),
        },
        "edge_semantics": {
            "uniform_low_equals_high": (
                "Accepted (range 0) and still consumes one next_double per "
                "element; returns low (with signed-zero behavior of low + 0*u)."
            ),
            "uniform_signed_zero": (
                "low=-0.0, high=0.0 gives range +0.0 and returns +0.0. "
                "low=0.0, high=-0.0 gives range -0.0, which fails the "
                "CONS_NON_NEGATIVE signbit check with ValueError high - low < 0."
            ),
            "uniform_nonfinite": (
                "Any non-finite high-low (NaN/Inf inputs or finite subtraction "
                "overflow) raises OverflowError 'high - low range exceeds valid "
                "bounds' for scalar inputs, or 'Range exceeds valid bounds' for "
                "array inputs, before checking range < 0."
            ),
            "normal_scale_zero": (
                "Accepted and still consumes one standard_normal draw per "
                "element; returns loc + 0*x (signed zero may depend on sign of x, "
                "e.g. loc=-0.0 can produce both +0.0 and -0.0)."
            ),
            "normal_exponential_negative_zero_scale": (
                "Rejected with ValueError 'scale < 0' because NumPy's "
                "CONS_NON_NEGATIVE check rejects signbit (including -0.0) but "
                "explicitly allows NaN."
            ),
            "normal_exponential_nan": (
                "NaN loc/scale is allowed (not rejected) and propagates to NaN "
                "results. Positive infinity scale is allowed and yields inf/"
                "-inf for normal and inf for exponential."
            ),
            "bytes_zero_and_cache": (
                "bytes(0) consumes one next_uint32. Positive length L consumes "
                "max(1, ceil(L/4)) next_uint32 draws; odd draw counts leave "
                "PCG64 has_uint32=1 with the cached high word. bytes_sequential "
                "vectors capture this cache persistence/reuse. Negative lengths "
                "are not validated by NumPy 2.5.5 (C truncating division + "
                "Python slice) and should not be relied upon."
            ),
            "float_exactness_and_tolerance": (
                "random, bytes, and single multiplies on the Ziggurat fast path "
                "are IEEE-754 exact across IEEE platforms. However NumPy's "
                "arm64 compiler contracts `low + range*u` (uniform) and "
                "`loc + scale*x` (normal) into FMAs, so separate multiply+add "
                "implementations may differ by 1 ULP; use fused multiply-add or "
                "a 1-ULP tolerance for those formulas. standard_normal/"
                "standard_exponential (and normal/exponential) rejection/tail "
                "branches call platform libm log1p/exp/log1pf/expf, so rare "
                "fallback draws (~0.7% of normal/exponential draws, plus "
                "index-0 tail ~0.4%) may drift by a few ULP across "
                "platforms/libm versions. Dedicated fallback_seed cases are "
                "included; on the canonical oracle platform they are exact, "
                "and cross-platform tests should use a documented small ULP "
                "tolerance for FMA-formula outputs and fallback branches. "
                "Stream advancement is unaffected because branch/retry counts "
                "depend on raw integer bits (except libm comparisons at "
                "accept/reject boundaries); exact same-platform comparison is "
                "expected."
            ),
        },
    }

    obj = {
        "schema_version": 1,
        "numpy_version": np.__version__,
        "description": (
            "Generator(np.random.PCG64(seed)) continuous-draw vectors for "
            "random, uniform, standard_normal, standard_exponential, normal, "
            "exponential, and bytes. Floats are stored as full-precision "
            "Python float.hex() strings (including 'nan', 'inf', '-inf') for "
            "the exact represented value; parameters are also hex-encoded. "
            "Each case starts from a fresh PCG64(seed) and records final "
            "PCG64 32-bit cache fields."
        ),
        "api_contract_notes": api_contract_notes,
        "coverage": coverage,
        "cases": sections,
        "error_cases": error_cases,
    }
    return obj, coverage


def render_continuous_summary(obj: dict) -> str:
    lines = [
        "# `Generator` continuous-draw vector coverage",
        "",
        f"Generated by `generate_vectors.py` against NumPy {obj['numpy_version']}.",
        "Source data: `vectors/continuous.json` (schema version "
        f"{obj['schema_version']}).",
        "",
        "All cases use `np.random.Generator(np.random.PCG64(seed))` with fresh "
        "seeds matching `vectors/pcg64.json` (`0`, `1`, `42`, `1234`). Values "
        "are stored as exact `float.hex()` strings; float32 values are the "
        "exact binary32 value widened to double hex. Every case records the "
        "final `has_uint32` / `uinteger` PCG64 cache fields.",
        "",
        "| Section | Cases | Values / bytes |",
        "|---|---:|---:|",
    ]
    for name, info in obj["coverage"].items():
        if name in ("bytes_sequential", "split_sequence"):
            lines.append(f"| `{name}` | {info['cases']} sequences | — |")
        else:
            lines.append(
                f"| `{name}` | {info['cases']} | {info['values']} |"
            )
    lines += [
        f"| `error_cases` | {len(obj['error_cases'])} | — |",
        "",
        "## Public API dtype support (NumPy 2.5.5)",
        "",
        "- `random`, `standard_normal`, `standard_exponential`: support "
        "`dtype=float64` and `dtype=float32` (other dtypes raise `TypeError`).",
        "- `uniform`, `normal`, `exponential`: **float64 only** in NumPy "
        "2.5.5; they do not accept a `dtype` keyword.",
        "- `*_float32_reference` sections are derived with public NumPy "
        "float32 primitives and explicit float32 arithmetic (`low + "
        "(high-low)*random_f32`, `loc + scale*standard_normal_f32`, "
        "`scale*standard_exponential_f32`) as reference vectors for a "
        "float32 extension; they are not direct outputs of a public NumPy "
        "dtype= method.",
        "",
        "## Algorithms and exactness",
        "",
        "- `random` float64: `next_double = (next_uint64 >> 11) * 2^-53`; "
        "float32: `next_float = (next_uint32 >> 8) * 2^-24` (uses PCG64's "
        "32-bit cache). Sizes `0,1,2,3,5,7,16,100` expose odd/even cache "
        "boundaries.",
        "- `uniform`: `low + (high-low) * next_double`; range validated before "
        "drawing.",
        "- `standard_normal`: NumPy 2.5.5 uses stateless Ziggurat (no cached "
        "gaussian in modern NumPy). Fast path is arithmetic-only; rejection and "
        "index-0 tail branches use `log1p`/`exp` (double) or `log1pf`/`expf` "
        "(float32). Dedicated fallback-seed cases exercise these branches.",
        "- `standard_exponential`: Ziggurat (method `zig`), same fast-path vs "
        "`log1p`/`exp` caveat. `normal` is `loc + scale*standard_normal`; "
        "`exponential` is `scale*standard_exponential`.",
        "- `bytes`: `integers(0, 2**32, dtype=uint32)` chunks packed "
        "little-endian, truncated to length. Because Cython uses truncating "
        "division, `bytes(0)` computes `n_uint32=1` and **consumes one "
        "`next_uint32`** before returning empty bytes. Lengths "
        "`0,1,3,4,7,8,15,16,31,100` are covered; sequential cases verify "
        "32-bit cache persistence and reuse.",
        "- Platform/compiler caveats: NumPy 2.5.5 on arm64 contracts "
        "`low + (high-low)*u` (uniform) and `loc + scale*x` (normal) into "
        "fused multiply-add (single rounding), which can differ by 1 ULP from "
        "separate multiply+add on other platforms/compilers; use FMA or a 1-ULP "
        "tolerance for those formulas. Rare Ziggurat rejection/tail draws call "
        "platform libm `log1p`/`exp`/`log1pf`/`expf`, so those values can drift "
        "by a few ULP across libm implementations. `random`, `bytes`, "
        "`exponential` scale multiply, and Ziggurat fast-path values are exact "
        "across IEEE-754 platforms. On the oracle platform all checked-in "
        "values are exact; cross-platform tests should apply the documented "
        "small ULP tolerance where FMA/transcendental fallbacks contribute.",
        "",
        "## Edge and error contracts",
        "",
        "- `uniform`: `low == high` is valid and still consumes RNG; `-0.0` "
        "handling follows `high - low` signbit (`low=-0.0, high=0.0` accepted; "
        "`low=0.0, high=-0.0` raises `ValueError: high - low < 0`). Any "
        "non-finite/overflowing range raises `OverflowError` "
        "(`high - low range exceeds valid bounds` scalar; `Range exceeds valid "
        "bounds` array).",
        "- `normal`/`exponential`: `scale < 0` raises `ValueError: scale < 0`, "
        "including `-0.0` and `-inf`; NaN scale/loc is accepted and propagates; "
        "`scale=0` is accepted and still consumes draws; `scale=inf` is allowed.",
        "- `random`/`standard_normal`/`standard_exponential`: unsupported "
        "dtype (`float16`) raises `TypeError`; `uniform`/`normal`/`exponential` "
        "reject a `dtype=` keyword with `TypeError`.",
        "- `error_cases` records exact exception class and message for every "
        "contract case above.",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# sampling vectors (Generator choice/permutation/shuffle/permuted with PCG64)
# ---------------------------------------------------------------------------

SAMPLING_SEEDS = PCG_SEEDS
SAMPLING_NS = [0, 1, 2, 10, 100]

SAMPLING_P_SKEW5 = [0.05, 0.05, 0.1, 0.1, 0.7]
SAMPLING_P_ZEROS5 = [0.5, 0.0, 0.0, 0.25, 0.25]
SAMPLING_P10 = [0.01, 0.04, 0.05, 0.1, 0.1, 0.1, 0.15, 0.15, 0.2, 0.1]
# Sum differs from 1 by ~1.49e-8 (passes) / ~1.5e-8 (fails) against
# atol = sqrt(float64 eps) = 1.4901161193847656e-8.
SAMPLING_P_TOL_LOW4 = [0.25, 0.25, 0.25, 0.25 - 1.49e-8]
SAMPLING_P_TOL_HIGH4 = [0.25, 0.25, 0.25, 0.25 + 1.49e-8]
SAMPLING_P_F32_TOL5 = [0.2001, 0.2, 0.2, 0.2, 0.2]
SAMPLING_P_NEGZERO5 = [-0.0, 0.25, 0.25, 0.25, 0.25]


def _json_size_value(size):
    if isinstance(size, tuple):
        return list(size)
    return size


def _sampling_output_payload(out) -> dict:
    arr = np.asarray(out)
    dtype = str(arr.dtype)
    if isinstance(out, int):
        kind = "python_int"
    elif isinstance(out, np.generic):
        kind = "numpy_scalar"
    else:
        kind = "ndarray"
    payload = {
        "output_kind": kind,
        "output_dtype": dtype,
        "output_shape": list(arr.shape),
    }
    flat = arr.reshape(-1)
    if dtype == "float64":
        payload["output_hex"] = [_hex_float(v) for v in flat]
    else:
        payload["output_values"] = [int(v) for v in flat]
    return payload


def _sampling_input_payload(arr) -> dict:
    arr = np.asarray(arr)
    dtype = str(arr.dtype)
    payload = {"a_dtype": dtype, "a_shape": list(arr.shape)}
    flat = arr.reshape(-1)
    if dtype == "float64":
        payload["a_hex"] = [_hex_float(v) for v in flat]
    else:
        payload["a_values"] = [int(v) for v in flat]
    return payload


def _sampling_p_payload(p) -> dict:
    if p is None:
        return {}
    arr = np.asarray(p)
    source_dtype = str(arr.dtype)
    if not np.issubdtype(arr.dtype, np.floating):
        source_dtype = "float64"
    p64 = arr.astype(np.float64)
    return {
        "p_hex": [_hex_float(float(v)) for v in p64.reshape(-1)],
        "p_source_dtype": source_dtype,
    }


def _sampling_make_input(shape: tuple[int, ...], dtype: str):
    n = int(np.prod(shape)) if shape else 1
    if dtype == "int64":
        return np.arange(n, dtype=np.int64).reshape(shape)
    if dtype == "float64":
        if n == 0:
            return np.empty(shape, dtype=np.float64)
        return np.linspace(-2.5, 3.25, n, dtype=np.float64).reshape(shape)
    raise ValueError(dtype)


def _make_choice_case(
    label: str,
    seed: int,
    *,
    a=None,
    a_kind: str = "int",
    a_int: int | None = None,
    size=None,
    replace: bool = True,
    p=None,
    axis: int = 0,
    shuffle: bool = True,
) -> dict:
    bg = np.random.PCG64(seed)
    rng = np.random.Generator(bg)
    a_arg = a_int if a_kind == "int" else a
    out = rng.choice(
        a_arg, size=size, replace=replace, p=p, axis=axis, shuffle=shuffle
    )
    case = {
        "label": label,
        "seed_u64": seed,
        "a_kind": a_kind,
        "size": _json_size_value(size),
        "replace": bool(replace),
        "shuffle": bool(shuffle),
        "axis": int(axis),
    }
    if a_kind == "int":
        case["a_int"] = int(a_int)
    else:
        case.update(_sampling_input_payload(a))
    case.update(_sampling_p_payload(p))
    case.update(_sampling_output_payload(out))
    case.update(_bitgen_cache(bg))
    return case


def _gen_choice_uniform_cases() -> list[dict]:
    cases: list[dict] = []
    specs = [
        ("pop5_size_none_replace", 5, None, True, True),
        ("pop5_size0_replace", 5, 0, True, True),
        ("pop5_size3_replace", 5, 3, True, True),
        ("pop5_size3_no_replace_shuffle", 5, 3, False, True),
        ("pop5_size3_no_replace_noshuffle", 5, 3, False, False),
        ("pop5_size5_full_no_replace_shuffle", 5, 5, False, True),
        ("pop5_size5_full_no_replace_noshuffle", 5, 5, False, False),
        ("pop1_size1_no_replace", 1, 1, False, True),
        ("pop10_size2x3_replace", 10, (2, 3), True, True),
        ("pop10_size2x3_no_replace", 10, (2, 3), False, True),
        ("pop5_size_empty_tuple_replace", 5, (), True, True),
        ("pop0_size0_replace", 0, 0, True, True),
        ("pop0_size0_no_replace", 0, 0, False, True),
        ("pop_neg1_size0_replace", -1, 0, True, True),
    ]
    for seed in SAMPLING_SEEDS:
        for name, pop, size, replace, shuffle in specs:
            cases.append(
                _make_choice_case(
                    f"seed{seed}_{name}",
                    seed,
                    a_kind="int",
                    a_int=pop,
                    size=size,
                    replace=replace,
                    shuffle=shuffle,
                )
            )
    return cases


def _gen_choice_array_cases() -> list[dict]:
    int_a = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    float_a = np.array([1.5, -2.25, 3.75, 0.0, 4.5], dtype=np.float64)
    specs = [
        ("size_none_replace", None, True, True),
        ("size0_replace", 0, True, True),
        ("size3_replace", 3, True, True),
        ("size3_no_replace_shuffle", 3, False, True),
        ("size5_full_no_replace_noshuffle", 5, False, False),
    ]
    cases: list[dict] = []
    for seed in SAMPLING_SEEDS:
        for label_prefix, arr in (("int64", int_a), ("float64", float_a)):
            for name, size, replace, shuffle in specs:
                cases.append(
                    _make_choice_case(
                        f"seed{seed}_{label_prefix}_{name}",
                        seed,
                        a=arr,
                        a_kind="array",
                        size=size,
                        replace=replace,
                        shuffle=shuffle,
                    )
                )
        cases.append(
            _make_choice_case(
                f"seed{seed}_empty_int64_size0_replace",
                seed,
                a=np.empty(0, dtype=np.int64),
                a_kind="array",
                size=0,
                replace=True,
                shuffle=True,
            )
        )
    return cases


def _gen_choice_axis_cases() -> list[dict]:
    int_a = np.arange(12, dtype=np.int64).reshape(3, 4)
    float_a = np.linspace(-3.0, 8.0, 12, dtype=np.float64).reshape(3, 4)
    cases: list[dict] = []
    core_specs = [
        ("axis0_size2_replace", 0, 2, True, True, None),
        ("axis0_size2_no_replace_shuffle", 0, 2, False, True, None),
        ("axis1_size2_replace", 1, 2, True, True, None),
        ("axis1_size2_no_replace_shuffle", 1, 2, False, True, None),
        ("axis_neg1_size2_no_replace_shuffle", -1, 2, False, True, None),
        ("axis1_size2x2_no_replace_shuffle", 1, (2, 2), False, True, None),
        ("axis1_size_none_replace", 1, None, True, True, None),
    ]
    for seed in SAMPLING_SEEDS:
        for label_prefix, arr in (("int64", int_a), ("float64", float_a)):
            for name, axis, size, replace, shuffle, p in core_specs:
                cases.append(
                    _make_choice_case(
                        f"seed{seed}_{label_prefix}_{name}",
                        seed,
                        a=arr,
                        a_kind="array",
                        size=size,
                        replace=replace,
                        p=p,
                        axis=axis,
                        shuffle=shuffle,
                    )
                )
    weighted_specs = [
        ("axis0_weighted_replace", 0, 2, True, True, [0.2, 0.3, 0.5]),
        ("axis0_weighted_no_replace", 0, 2, False, True, [0.2, 0.3, 0.5]),
        ("axis1_weighted_no_replace", 1, 2, False, True, [0.1, 0.2, 0.3, 0.4]),
    ]
    for seed in (0, 42):
        for label_prefix, arr in (("int64", int_a), ("float64", float_a)):
            for name, axis, size, replace, shuffle, p in weighted_specs:
                cases.append(
                    _make_choice_case(
                        f"seed{seed}_{label_prefix}_{name}",
                        seed,
                        a=arr,
                        a_kind="array",
                        size=size,
                        replace=replace,
                        p=p,
                        axis=axis,
                        shuffle=shuffle,
                    )
                )
    return cases


def _gen_choice_weighted_cases() -> list[dict]:
    cases: list[dict] = []
    p_skew = SAMPLING_P_SKEW5
    for seed in SAMPLING_SEEDS:
        specs = [
            ("p5_skew_size_none_replace", p_skew, None, True, True),
            ("p5_skew_size0_replace", p_skew, 0, True, True),
            ("p5_skew_size3_replace", p_skew, 3, True, True),
            ("p5_skew_size6_replace", p_skew, 6, True, True),
            ("p5_skew_size2x3_replace", p_skew, (2, 3), True, True),
            ("p5_skew_size3_no_replace_shuffle", p_skew, 3, False, True),
            ("p5_skew_size3_no_replace_noshuffle", p_skew, 3, False, False),
            ("p5_skew_size5_full_no_replace_shuffle", p_skew, 5, False, True),
            ("p5_zeros_size2_no_replace", SAMPLING_P_ZEROS5, 2, False, True),
            ("p5_zeros_size3_no_replace", SAMPLING_P_ZEROS5, 3, False, True),
            ("p10_size5_no_replace", SAMPLING_P10, 5, False, True),
        ]
        for name, p, size, replace, shuffle in specs:
            pop = len(p)
            cases.append(
                _make_choice_case(
                    f"seed{seed}_{name}",
                    seed,
                    a_kind="int",
                    a_int=pop,
                    size=size,
                    replace=replace,
                    p=list(p),
                    shuffle=shuffle,
                )
            )
    tolerance_specs = [
        ("p4_tol_low_size2_replace", SAMPLING_P_TOL_LOW4, 2, True, True, "float64"),
        ("p4_tol_low_size2_no_replace", SAMPLING_P_TOL_LOW4, 2, False, True, "float64"),
        ("p4_tol_high_size2_replace", SAMPLING_P_TOL_HIGH4, 2, True, True, "float64"),
        ("p4_tol_high_size2_no_replace", SAMPLING_P_TOL_HIGH4, 2, False, True, "float64"),
        ("p5_f32_tol_size2_replace", SAMPLING_P_F32_TOL5, 2, True, True, "float32"),
        ("p5_f32_tol_size2_no_replace", SAMPLING_P_F32_TOL5, 2, False, True, "float32"),
        ("p5_negzero_size2_replace", SAMPLING_P_NEGZERO5, 2, True, True, "float64"),
    ]
    for seed in (0, 42):
        for name, p, size, replace, shuffle, p_dtype in tolerance_specs:
            p_arr = np.asarray(p, dtype=getattr(np, p_dtype))
            cases.append(
                _make_choice_case(
                    f"seed{seed}_{name}",
                    seed,
                    a_kind="int",
                    a_int=len(p),
                    size=size,
                    replace=replace,
                    p=p_arr,
                    shuffle=shuffle,
                )
            )
    # Large-population heuristic branches (pop_size > 10000):
    # shuffle=True cutoff 50 => size > 200, shuffle=False cutoff 20 => size > 500.
    for name, size, shuffle in (
        ("pop10001_size250_no_replace_shuffle", 250, True),
        ("pop10001_size501_no_replace_noshuffle", 501, False),
    ):
        cases.append(
            _make_choice_case(
                f"seed0_{name}",
                0,
                a_kind="int",
                a_int=10001,
                size=size,
                replace=False,
                shuffle=shuffle,
            )
        )
    return cases


def _choice_call_record(rng, bg: np.random.PCG64, label: str, **kwargs) -> dict:
    a_kind = kwargs.get("a_kind", "int")
    a_arg = kwargs.get("a_int") if a_kind == "int" else kwargs.get("a")
    out = rng.choice(
        a_arg,
        size=kwargs.get("size"),
        replace=kwargs.get("replace", True),
        p=kwargs.get("p"),
        axis=kwargs.get("axis", 0),
        shuffle=kwargs.get("shuffle", True),
    )
    record = {
        "label": label,
        "method": "choice",
        "a_kind": a_kind,
        "size": _json_size_value(kwargs.get("size")),
        "replace": bool(kwargs.get("replace", True)),
        "shuffle": bool(kwargs.get("shuffle", True)),
        "axis": int(kwargs.get("axis", 0)),
    }
    if a_kind == "int":
        record["a_int"] = int(kwargs["a_int"])
    elif a_kind == "array":
        record.update(_sampling_input_payload(kwargs["a"]))
    if kwargs.get("p") is not None:
        record.update(_sampling_p_payload(kwargs["p"]))
    record.update(_sampling_output_payload(out))
    record.update(_bitgen_cache(bg))
    return record


def _gen_mixed_sequential_cases() -> list[dict]:
    sequences: list[dict] = []
    for seed in SAMPLING_SEEDS:
        bg = np.random.PCG64(seed)
        rng = np.random.Generator(bg)
        calls: list[dict] = []

        calls.append(
            _choice_call_record(
                rng, bg, "choice_pop5_size3_replace",
                a_kind="int", a_int=5, size=3, replace=True, shuffle=True,
            )
        )
        calls.append(
            _choice_call_record(
                rng, bg, "choice_pop5_size3_no_replace_shuffle",
                a_kind="int", a_int=5, size=3, replace=False, shuffle=True,
            )
        )
        calls.append(
            _choice_call_record(
                rng, bg, "choice_pop5_size2_weighted_no_replace",
                a_kind="int", a_int=5, size=2, replace=False,
                p=SAMPLING_P_SKEW5, shuffle=True,
            )
        )

        arr = np.arange(10, dtype=np.int64)
        rng.shuffle(arr)
        rec = {
            "label": "shuffle_len10_int64",
            "method": "shuffle",
            "dtype": "int64",
            "shape": [10],
            "axis": 0,
            "input_values": list(range(10)),
            "output_shape": [10],
            "output_values": [int(v) for v in arr],
        }
        rec.update(_bitgen_cache(bg))
        calls.append(rec)

        arr = np.arange(3, 6, dtype=np.int64)
        perm = rng.permutation(arr)
        rec = {
            "label": "permutation_array_int64_len3",
            "method": "permutation",
            "input_dtype": "int64",
            "input_shape": [3],
            "input_values": [3, 4, 5],
            "output_shape": [3],
            "output_values": [int(v) for v in perm],
        }
        rec.update(_bitgen_cache(bg))
        calls.append(rec)

        arr2 = np.arange(12, dtype=np.float64).reshape(3, 4)
        out2 = rng.permuted(arr2, axis=1)
        rec = {
            "label": "permuted_shape3x4_float64_axis1",
            "method": "permuted",
            "dtype": "float64",
            "shape": [3, 4],
            "axis": 1,
            "input_hex": [_hex_float(v) for v in arr2.reshape(-1)],
            "output_shape": [3, 4],
            "output_hex": [_hex_float(v) for v in out2.reshape(-1)],
        }
        rec.update(_bitgen_cache(bg))
        calls.append(rec)

        sequences.append(
            {"label": f"seed{seed}_mixed_sequence", "seed_u64": seed, "calls": calls}
        )
    return sequences


def _gen_permutation_range_cases() -> list[dict]:
    cases: list[dict] = []
    for seed in SAMPLING_SEEDS:
        for n in SAMPLING_NS:
            bg = np.random.PCG64(seed)
            rng = np.random.Generator(bg)
            out = rng.permutation(n)
            case = {
                "label": f"seed{seed}_n{n}",
                "seed_u64": seed,
                "n": n,
                "output_dtype": str(out.dtype),
                "output_shape": list(out.shape),
                "output_values": [int(v) for v in out.reshape(-1)],
            }
            case.update(_bitgen_cache(bg))
            cases.append(case)
    return cases


def _gen_permutation_array_cases() -> list[dict]:
    cases: list[dict] = []
    for seed in SAMPLING_SEEDS:
        for dtype in ("int64", "float64"):
            for n in SAMPLING_NS:
                if dtype == "int64":
                    arr = np.arange(n, dtype=np.int64) * 3 - 7
                else:
                    if n == 0:
                        arr = np.empty(0, dtype=np.float64)
                    else:
                        arr = np.linspace(-2.5, 3.25, n, dtype=np.float64)
                bg = np.random.PCG64(seed)
                rng = np.random.Generator(bg)
                out = rng.permutation(arr)
                case = {
                    "label": f"seed{seed}_{dtype}_n{n}",
                    "seed_u64": seed,
                    "input_dtype": dtype,
                    "input_shape": [n],
                }
                if dtype == "float64":
                    case["input_hex"] = [_hex_float(v) for v in arr]
                    case["output_hex"] = [_hex_float(v) for v in out]
                else:
                    case["input_values"] = [int(v) for v in arr]
                    case["output_values"] = [int(v) for v in out]
                case["output_shape"] = list(out.shape)
                case.update(_bitgen_cache(bg))
                cases.append(case)
    return cases


def _gen_permutation_array_2d_cases() -> list[dict]:
    cases: list[dict] = []
    specs = []
    for seed in SAMPLING_SEEDS:
        for axis in (0, 1, -1):
            specs.append((seed, "int64", axis))
    for seed in (0, 42):
        for axis in (0, 1):
            specs.append((seed, "float64", axis))
    for seed, dtype, axis in specs:
        if dtype == "int64":
            arr = np.arange(12, dtype=np.int64).reshape(3, 4)
        else:
            arr = np.linspace(-3.0, 8.0, 12, dtype=np.float64).reshape(3, 4)
        bg = np.random.PCG64(seed)
        rng = np.random.Generator(bg)
        out = rng.permutation(arr, axis=axis)
        case = {
            "label": f"seed{seed}_{dtype}_axis{axis}",
            "seed_u64": seed,
            "input_dtype": dtype,
            "input_shape": [3, 4],
            "axis": axis,
            "output_shape": list(out.shape),
        }
        if dtype == "float64":
            case["input_hex"] = [_hex_float(v) for v in arr.reshape(-1)]
            case["output_hex"] = [_hex_float(v) for v in out.reshape(-1)]
        else:
            case["input_values"] = [int(v) for v in arr.reshape(-1)]
            case["output_values"] = [int(v) for v in out.reshape(-1)]
        case.update(_bitgen_cache(bg))
        cases.append(case)
    return cases


def _gen_shuffle_array_cases() -> list[dict]:
    cases: list[dict] = []
    for seed in SAMPLING_SEEDS:
        for dtype in ("int64", "float64"):
            for n in SAMPLING_NS:
                arr = _sampling_make_input((n,), dtype)
                original = arr.copy()
                bg = np.random.PCG64(seed)
                rng = np.random.Generator(bg)
                result = rng.shuffle(arr)
                if result is not None:
                    raise AssertionError("Generator.shuffle must return None")
                case = {
                    "label": f"seed{seed}_{dtype}_n{n}",
                    "seed_u64": seed,
                    "dtype": dtype,
                    "shape": [n],
                    "axis": 0,
                    "returned_none": True,
                }
                if dtype == "float64":
                    case["input_hex"] = [_hex_float(v) for v in original]
                    case["output_hex"] = [_hex_float(v) for v in arr]
                else:
                    case["input_values"] = [int(v) for v in original]
                    case["output_values"] = [int(v) for v in arr]
                case.update(_bitgen_cache(bg))
                cases.append(case)
            # Empty 2D arrays short-circuit before drawing.
            arr2 = _sampling_make_input((2, 3), dtype)
            for axis in (0, 1, -1):
                work = arr2.copy()
                original = work.copy()
                bg = np.random.PCG64(seed)
                rng = np.random.Generator(bg)
                rng.shuffle(work, axis=axis)
                case = {
                    "label": f"seed{seed}_{dtype}_shape2x3_axis{axis}",
                    "seed_u64": seed,
                    "dtype": dtype,
                    "shape": [2, 3],
                    "axis": axis,
                    "returned_none": True,
                }
                if dtype == "float64":
                    case["input_hex"] = [_hex_float(v) for v in original.reshape(-1)]
                    case["output_hex"] = [_hex_float(v) for v in work.reshape(-1)]
                else:
                    case["input_values"] = [int(v) for v in original.reshape(-1)]
                    case["output_values"] = [int(v) for v in work.reshape(-1)]
                case.update(_bitgen_cache(bg))
                cases.append(case)
    return cases


def _gen_shuffle_sequential_cases() -> list[dict]:
    call_specs = [
        ("len10_int64_axis0", (10,), "int64", 0),
        ("len2_int64_axis0", (2,), "int64", 0),
        ("len5_float64_axis0", (5,), "float64", 0),
        ("len0_int64_axis0", (0,), "int64", 0),
        ("len1_int64_axis0", (1,), "int64", 0),
        ("shape3x4_int64_axis0", (3, 4), "int64", 0),
        ("shape3x4_float64_axis1", (3, 4), "float64", 1),
        ("len7_int64_axis0", (7,), "int64", 0),
        ("len100_int64_axis0", (100,), "int64", 0),
    ]
    sequences: list[dict] = []
    for seed in SAMPLING_SEEDS:
        bg = np.random.PCG64(seed)
        rng = np.random.Generator(bg)
        calls: list[dict] = []
        for name, shape, dtype, axis in call_specs:
            arr = _sampling_make_input(shape, dtype)
            original = arr.copy()
            rng.shuffle(arr, axis=axis)
            call = {
                "label": name,
                "dtype": dtype,
                "shape": list(shape),
                "axis": axis,
                "output_shape": list(arr.shape),
            }
            if dtype == "float64":
                call["input_hex"] = [_hex_float(v) for v in original.reshape(-1)]
                call["output_hex"] = [_hex_float(v) for v in arr.reshape(-1)]
            else:
                call["input_values"] = [int(v) for v in original.reshape(-1)]
                call["output_values"] = [int(v) for v in arr.reshape(-1)]
            call.update(_bitgen_cache(bg))
            calls.append(call)
        sequences.append(
            {"label": f"seed{seed}_shuffle_sequence", "seed_u64": seed, "calls": calls}
        )
    return sequences


def _gen_permuted_cases() -> list[dict]:
    cases: list[dict] = []

    def add_case(
        label: str,
        seed: int,
        arr,
        axis,
        *,
        out_provided: bool = False,
    ) -> None:
        original = arr.copy()
        bg = np.random.PCG64(seed)
        rng = np.random.Generator(bg)
        if out_provided:
            out = np.empty_like(arr)
            result = rng.permuted(arr, axis=axis, out=out)
            if result is not out:
                raise AssertionError("permuted(out=...) must return out")
        else:
            out = None
            result = rng.permuted(arr, axis=axis)
        if not np.array_equal(arr, original):
            raise AssertionError("permuted must not modify input when out is None/new")
        dtype = str(arr.dtype)
        case = {
            "label": label,
            "seed_u64": seed,
            "dtype": dtype,
            "shape": list(arr.shape),
            "axis": axis,
            "out_provided": bool(out_provided),
            "output_shape": list(result.shape),
        }
        if dtype == "float64":
            case["input_hex"] = [_hex_float(v) for v in original.reshape(-1)]
            case["output_hex"] = [_hex_float(v) for v in result.reshape(-1)]
        else:
            case["input_values"] = [int(v) for v in original.reshape(-1)]
            case["output_values"] = [int(v) for v in result.reshape(-1)]
        case.update(_bitgen_cache(bg))
        cases.append(case)

    for seed in SAMPLING_SEEDS:
        for dtype in ("int64", "float64"):
            for n in SAMPLING_NS:
                arr = _sampling_make_input((n,), dtype)
                add_case(f"seed{seed}_{dtype}_1d_n{n}_axis_none", seed, arr, None)
    for seed in SAMPLING_SEEDS:
        arr = np.arange(12, dtype=np.int64).reshape(3, 4)
        for axis in (None, 0, 1, -1):
            add_case(f"seed{seed}_int64_shape3x4_axis{axis}", seed, arr, axis)
    for seed in (0, 42):
        arr = np.linspace(-3.0, 8.0, 12, dtype=np.float64).reshape(3, 4)
        for axis in (None, 0, 1, -1):
            add_case(f"seed{seed}_float64_shape3x4_axis{axis}", seed, arr, axis)
    for seed in SAMPLING_SEEDS:
        arr = np.arange(12, dtype=np.int64).reshape(3, 4)
        for axis in (None, 0, 1):
            add_case(
                f"seed{seed}_int64_shape3x4_axis{axis}_out",
                seed,
                arr,
                axis,
                out_provided=True,
            )
    return cases


def _sampling_error_specs() -> list[dict]:
    def choice_int(label, a, size, *, replace=True, shuffle=True, p=None,
                   p_source_dtype="float64", axis=0, exc="ValueError", msg=None):
        spec = {
            "label": label,
            "method": "choice",
            "a_kind": "int",
            "a_int": a,
            "size": size,
            "replace": replace,
            "shuffle": shuffle,
            "axis": axis,
            "expected_exception": exc,
            "expected_message": msg,
        }
        if p is not None:
            p_arr = np.asarray(
                p, dtype=np.float64 if p_source_dtype == "float64" else np.float32
            )
            p64 = p_arr.astype(np.float64)
            spec["p_hex"] = [_hex_float(float(v)) for v in p64.reshape(-1)]
            spec["p_source_dtype"] = p_source_dtype
            if p_arr.ndim != 1:
                spec["p_shape"] = list(p_arr.shape)
        return spec

    def choice_array(label, arr, size, *, axis=0, replace=True, shuffle=True,
                     p=None, exc="ValueError", msg=None):
        spec = {
            "label": label,
            "method": "choice",
            "a_kind": "array",
            "a_dtype": str(arr.dtype),
            "a_shape": list(arr.shape),
            "size": size,
            "replace": replace,
            "shuffle": shuffle,
            "axis": axis,
            "expected_exception": exc,
            "expected_message": msg,
        }
        if str(arr.dtype) == "float64":
            spec["a_hex"] = [_hex_float(float(v)) for v in arr.reshape(-1)]
        else:
            spec["a_values"] = [int(v) for v in arr.reshape(-1)]
        if p is not None:
            p_arr = np.asarray(p, dtype=np.float64)
            spec["p_hex"] = [_hex_float(float(v)) for v in p_arr.reshape(-1)]
            spec["p_source_dtype"] = "float64"
            if p_arr.ndim != 1:
                spec["p_shape"] = list(p_arr.shape)
        return spec

    sum_msg = (
        "Probabilities do not sum to 1. See Notes section of docstring for "
        "more information."
    )
    specs = [
        choice_int(
            "choice_pop0_size_none", 0, None,
            msg="a must be a positive integer unless no samples are taken",
        ),
        choice_int(
            "choice_pop_negative_size_none", -1, None,
            msg="a must be a positive integer unless no samples are taken",
        ),
        choice_int(
            "choice_pop_negative_size2", -1, 2,
            msg="a must be a positive integer unless no samples are taken",
        ),
        choice_array(
            "choice_empty_1d_size1",
            np.empty(0, dtype=np.int64),
            1,
            msg="a cannot be empty unless no samples are taken",
        ),
        choice_array(
            "choice_empty_2d_axis0_size1",
            np.zeros((0, 3), dtype=np.int64),
            1,
            axis=0,
            msg="a cannot be empty unless no samples are taken",
        ),
        choice_array(
            "choice_empty_2d_axis1_size1",
            np.zeros((3, 0), dtype=np.int64),
            1,
            axis=1,
            msg="a cannot be empty unless no samples are taken",
        ),
        choice_int(
            "choice_size_gt_pop_no_replace", 5, 6, replace=False,
            msg="Cannot take a larger sample than population when replace is False",
        ),
        choice_int(
            "choice_size_gt_pop_weighted_no_replace", 5, 6, replace=False,
            p=[0.2] * 5,
            msg="Cannot take a larger sample than population when replace is False",
        ),
        choice_int(
            "choice_negative_size_replace", 5, -1,
            msg="negative dimensions are not allowed",
        ),
        choice_int(
            "choice_negative_size_no_replace", 5, -1, replace=False,
            msg="negative dimensions are not allowed",
        ),
        choice_int(
            "choice_p_negative", 5, 2, p=[0.5, 0.5, -0.1, 0.1, 0.0],
            msg="Probabilities are not non-negative",
        ),
        choice_int(
            "choice_p_all_zero", 5, 2, p=[0.0] * 5,
            replace=False, msg=sum_msg,
        ),
        choice_int(
            "choice_p_sum_low_1e-7", 4, 2, p=[0.25, 0.25, 0.25, 0.25 - 1e-7],
            msg=sum_msg,
        ),
        choice_int(
            "choice_p_sum_high_1e-7", 4, 2, p=[0.25, 0.25, 0.25, 0.25 + 1e-7],
            msg=sum_msg,
        ),
        choice_int(
            "choice_p_sum_low_1_5e-8", 4, 2, p=[0.25, 0.25, 0.25, 0.25 - 1.5e-8],
            replace=False, msg=sum_msg,
        ),
        choice_int(
            "choice_p_nan", 5, 2, p=[0.2, 0.2, float("nan"), 0.2, 0.2],
            msg="Probabilities contain NaN",
        ),
        choice_int(
            "choice_p_pos_inf", 5, 2, p=[float("inf"), 0.0, 0.0, 0.0, 0.0],
            msg="Probabilities contain NaN",
        ),
        choice_int(
            "choice_p_neg_inf", 5, 2, p=[float("-inf"), 1.0, 0.0, 0.0, 0.0],
            msg="Probabilities contain NaN",
        ),
        choice_int(
            "choice_p_2d", 5, 2, p=[[0.5, 0.5]],
            msg="p must be 1-dimensional",
        ),
        choice_int(
            "choice_p_wrong_length", 5, 2, p=[0.5, 0.5],
            msg="a and p must have same size",
        ),
        choice_int(
            "choice_p_empty_pop5", 5, 2, p=[],
            msg="a and p must have same size",
        ),
        choice_int(
            "choice_p_empty_pop0_size0", 0, 0, p=[],
            msg=sum_msg,
        ),
        choice_int(
            "choice_p_fewer_nonzero_no_replace", 5, 3, replace=False,
            p=[0.5, 0.5, 0.0, 0.0, 0.0],
            msg="Fewer non-zero entries in p than size",
        ),
        choice_int(
            "choice_p_f32_sum_out_of_tolerance", 5, 2,
            p=np.array([0.1] * 5, dtype=np.float32), p_source_dtype="float32",
            msg=sum_msg,
        ),
        choice_int(
            "choice_p_negzero_only_no_replace", 3, 2, replace=False,
            p=[-0.0, 1.0, 0.0],
            msg="Fewer non-zero entries in p than size",
        ),
        {
            "label": "choice_a_none",
            "method": "choice",
            "a_kind": "none",
            "size": 3,
            "replace": True,
            "shuffle": True,
            "axis": 0,
            "expected_exception": "ValueError",
            "expected_message": "a must be a sequence or an integer, not <class 'NoneType'>",
        },
        {
            "label": "choice_a_str",
            "method": "choice",
            "a_kind": "str",
            "a_str": "abc",
            "size": 2,
            "replace": True,
            "shuffle": True,
            "axis": 0,
            "expected_exception": "ValueError",
            "expected_message": "a must be a sequence or an integer, not <class 'str'>",
        },
    ]
    # 0-d float ndarray as population (non-integer scalar).
    specs.append(
        {
            "label": "choice_a_0d_float",
            "method": "choice",
            "a_kind": "array_0d_float",
            "a_float_hex": _hex_float(5.5),
            "size": 3,
            "replace": True,
            "shuffle": True,
            "axis": 0,
            "expected_exception": "ValueError",
            "expected_message": (
                "a must be a sequence or an integer, not <class 'numpy.ndarray'>"
            ),
        }
    )
    # Axis validation uses a.shape[axis] directly (Python IndexError).
    specs.append(
        capture_error_spec(
            "choice_axis_out_of_bounds",
            "choice",
            {
                "a_kind": "array",
                "a_dtype": "int64",
                "a_shape": [2, 3],
                "a_values": list(range(6)),
                "size": 2,
                "replace": True,
                "shuffle": True,
                "axis": 2,
            },
        )
    )

    specs.extend(
        [
            {
                "label": "permutation_axis_out_of_bounds_1d",
                "method": "permutation",
                "x_kind": "array_int",
                "x_shape": [3],
                "x_values": [1, 2, 3],
                "axis": 1,
                "expected_exception": "AxisError",
                "expected_message": "axis 1 is out of bounds for array of dimension 1",
            },
            {
                "label": "permutation_float_scalar",
                "method": "permutation",
                "x_kind": "float_scalar",
                "x_float_hex": _hex_float(3.5),
                "axis": 0,
                "expected_exception": "AxisError",
                "expected_message": "axis 0 is out of bounds for array of dimension 0",
            },
            {
                "label": "shuffle_readonly",
                "method": "shuffle",
                "x_kind": "readonly_array_int",
                "x_shape": [5],
                "x_values": [0, 1, 2, 3, 4],
                "axis": 0,
                "expected_exception": "ValueError",
                "expected_message": "array is read-only",
            },
            {
                "label": "shuffle_axis_out_of_bounds",
                "method": "shuffle",
                "x_kind": "array_int",
                "x_shape": [2, 3],
                "x_values": list(range(6)),
                "axis": 2,
                "expected_exception": "AxisError",
                "expected_message": "axis 2 is out of bounds for array of dimension 2",
            },
            {
                "label": "shuffle_zero_d",
                "method": "shuffle",
                "x_kind": "array_0d_int",
                "x_value": 5,
                "axis": 0,
                "expected_exception": "TypeError",
                "expected_message": "len() of unsized object",
            },
            {
                "label": "shuffle_sequence_nonzero_axis",
                "method": "shuffle",
                "x_kind": "list_int",
                "x_values": [1, 2, 3],
                "axis": 1,
                "expected_exception": "NotImplementedError",
                "expected_message": "Axis argument is only supported on ndarray objects",
            },
            {
                "label": "shuffle_tuple",
                "method": "shuffle",
                "x_kind": "tuple_int",
                "x_value": [1, 2, 3],
                "axis": 0,
                "expected_exception": "TypeError",
                "expected_message": "'tuple' object does not support item assignment",
            },
            {
                "label": "permuted_out_not_ndarray",
                "method": "permuted",
                "x_kind": "array_int",
                "x_shape": [2, 3],
                "x_values": list(range(6)),
                "axis": 1,
                "out_kind": "list",
                "expected_exception": "TypeError",
                "expected_message": "out must be a numpy array",
            },
            {
                "label": "permuted_out_shape_mismatch",
                "method": "permuted",
                "x_kind": "array_int",
                "x_shape": [2, 3],
                "x_values": list(range(6)),
                "axis": 1,
                "out_kind": "wrong_shape",
                "out_shape": [2, 2],
                "expected_exception": "ValueError",
                "expected_message": "out must have the same shape as x",
            },
            {
                "label": "permuted_out_readonly",
                "method": "permuted",
                "x_kind": "array_int",
                "x_shape": [2, 3],
                "x_values": list(range(6)),
                "axis": 1,
                "out_kind": "readonly_int",
                "out_shape": [2, 3],
                "expected_exception": "ValueError",
                "expected_message": "out is read-only",
            },
            {
                "label": "permuted_axis_out_of_bounds",
                "method": "permuted",
                "x_kind": "array_int",
                "x_shape": [2, 3],
                "x_values": list(range(6)),
                "axis": 2,
                "out_kind": "none",
                "expected_exception": "AxisError",
                "expected_message": "axis 2 is out of bounds for array of dimension 2",
            },
            {
                "label": "permuted_scalar_axis_none",
                "method": "permuted",
                "x_kind": "array_0d_int",
                "x_value": 5,
                "axis": None,
                "out_kind": "none",
                "expected_exception": "TypeError",
                "expected_message": "len() of unsized object",
            },
            {
                "label": "permuted_scalar_axis0",
                "method": "permuted",
                "x_kind": "array_0d_int",
                "x_value": 5,
                "axis": 0,
                "out_kind": "none",
                "expected_exception": "AxisError",
                "expected_message": "axis 0 is out of bounds for array of dimension 0",
            },
            {
                "label": "permuted_out_unsafe_cast",
                "method": "permuted",
                "x_kind": "array_float",
                "x_shape": [3],
                "x_hex": [_hex_float(1.5), _hex_float(2.5), _hex_float(3.5)],
                "axis": 0,
                "out_kind": "int_same_shape",
                "out_shape": [3],
                "expected_exception": "TypeError",
                "expected_message": (
                    "Cannot cast array data from dtype('float64') to dtype('int64') "
                    "according to the rule 'safe'"
                ),
            },
        ]
    )
    return specs


def capture_error_spec(label: str, method: str, params: dict) -> dict:
    """Fill in exact exception type/message by running the call once."""
    rng = np.random.Generator(np.random.PCG64(0))
    try:
        _sampling_error_call(rng, {"label": label, "method": method, **params})
    except Exception as exc:  # noqa: BLE001 - record exact NumPy error
        spec = {
            "label": label,
            "method": method,
            **params,
            "expected_exception": type(exc).__name__,
            "expected_message": str(exc),
        }
        return spec
    raise AssertionError(f"expected error for {label}, but call succeeded")


def _sampling_a_from_spec(spec: dict):
    kind = spec["a_kind"]
    if kind == "int":
        return spec["a_int"]
    if kind == "none":
        return None
    if kind == "str":
        return spec["a_str"]
    if kind == "array_0d_float":
        return np.array(_from_hex_float(spec["a_float_hex"]), dtype=np.float64)
    if kind == "array":
        dtype = np.float64 if spec["a_dtype"] == "float64" else np.int64
        if dtype is np.float64:
            vals = [_from_hex_float(x) for x in spec["a_hex"]]
        else:
            vals = list(spec["a_values"])
        return np.array(vals, dtype=dtype).reshape(spec["a_shape"])
    raise ValueError(f"unknown a_kind {kind!r}")


def _sampling_p_from_spec(spec: dict):
    if "p_hex" not in spec:
        return None
    vals = [_from_hex_float(x) for x in spec["p_hex"]]
    source = spec.get("p_source_dtype", "float64")
    if source == "float32":
        return np.array(vals, dtype=np.float32)
    if "p_shape" in spec:
        return np.array(vals, dtype=np.float64).reshape(spec["p_shape"])
    return np.array(vals, dtype=np.float64)


def _sampling_size_from_json(size):
    if isinstance(size, list):
        return tuple(size)
    return size


def _sampling_error_call(rng: np.random.Generator, spec: dict) -> None:
    method = spec["method"]
    if method == "choice":
        a = _sampling_a_from_spec(spec)
        p = _sampling_p_from_spec(spec)
        if "p_shape" in spec and p is not None:
            pass
        rng.choice(
            a,
            size=_sampling_size_from_json(spec["size"]),
            replace=spec["replace"],
            p=p,
            axis=spec["axis"],
            shuffle=spec["shuffle"],
        )
    elif method == "permutation":
        kind = spec["x_kind"]
        if kind == "float_scalar":
            x = _from_hex_float(spec["x_float_hex"])
        elif kind == "array_int":
            x = np.array(spec["x_values"], dtype=np.int64).reshape(spec["x_shape"])
        else:
            raise ValueError(f"unknown permutation x_kind {kind!r}")
        rng.permutation(x, axis=spec["axis"])
    elif method == "shuffle":
        kind = spec["x_kind"]
        if kind == "array_int":
            x = np.array(spec["x_values"], dtype=np.int64).reshape(spec["x_shape"])
        elif kind == "readonly_array_int":
            x = np.array(spec["x_values"], dtype=np.int64).reshape(spec["x_shape"])
            x.flags.writeable = False
        elif kind == "array_0d_int":
            x = np.array(spec["x_value"], dtype=np.int64)
        elif kind == "list_int":
            x = list(spec["x_values"])
        elif kind == "tuple_int":
            x = tuple(spec["x_value"])
        else:
            raise ValueError(f"unknown shuffle x_kind {kind!r}")
        rng.shuffle(x, axis=spec["axis"])
    elif method == "permuted":
        kind = spec["x_kind"]
        if kind == "array_int":
            x = np.array(spec["x_values"], dtype=np.int64).reshape(spec["x_shape"])
        elif kind == "array_float":
            x = np.array(
                [_from_hex_float(v) for v in spec["x_hex"]], dtype=np.float64
            ).reshape(spec["x_shape"])
        elif kind == "array_0d_int":
            x = np.array(spec["x_value"], dtype=np.int64)
        else:
            raise ValueError(f"unknown permuted x_kind {kind!r}")
        out_kind = spec.get("out_kind", "none")
        out = None
        if out_kind == "list":
            out = [0, 0]
        elif out_kind == "wrong_shape":
            out = np.zeros(spec["out_shape"], dtype=np.int64)
        elif out_kind == "readonly_int":
            out = np.zeros(spec["out_shape"], dtype=np.int64)
            out.flags.writeable = False
        elif out_kind == "int_same_shape":
            out = np.zeros(spec["out_shape"], dtype=np.int64)
        elif out_kind != "none":
            raise ValueError(f"unknown out_kind {out_kind!r}")
        rng.permuted(x, axis=spec["axis"], out=out)
    else:
        raise ValueError(f"unknown sampling error method {method!r}")


def _validate_sampling_error_specs() -> list[dict]:
    error_cases = []
    for spec in _sampling_error_specs():
        try:
            _sampling_error_call(
                np.random.Generator(np.random.PCG64(0)), spec
            )
        except Exception as exc:  # noqa: BLE001 - record/check exact NumPy error
            actual_type = type(exc).__name__
            actual_message = str(exc)
        else:
            raise AssertionError(
                f"expected {spec['expected_exception']} for {spec['label']}, "
                "but call succeeded"
            )
        if (
            actual_type != spec["expected_exception"]
            or actual_message != spec["expected_message"]
        ):
            raise AssertionError(
                f"NumPy error mismatch for {spec['label']}: expected "
                f"{spec['expected_exception']}: {spec['expected_message']!r}, "
                f"got {actual_type}: {actual_message!r}"
            )
        error_cases.append(spec)
    return error_cases


def gen_sampling_vectors() -> tuple[dict, dict]:
    if np.random.default_rng(42).bit_generator.__class__ is not np.random.PCG64:
        raise AssertionError("default_rng no longer uses PCG64")
    for seed in SAMPLING_SEEDS:
        if (
            np.random.default_rng(seed).bit_generator.state
            != np.random.PCG64(seed).state
        ):
            raise AssertionError(
                f"default_rng({seed}) state differs from Generator(PCG64({seed}))"
            )

    choice_uniform = _gen_choice_uniform_cases()
    choice_array = _gen_choice_array_cases()
    choice_axis = _gen_choice_axis_cases()
    choice_weighted = _gen_choice_weighted_cases()
    mixed_sequential = _gen_mixed_sequential_cases()
    permutation_range = _gen_permutation_range_cases()
    permutation_array = _gen_permutation_array_cases()
    permutation_array_2d = _gen_permutation_array_2d_cases()
    shuffle_array = _gen_shuffle_array_cases()
    shuffle_sequential = _gen_shuffle_sequential_cases()
    permuted = _gen_permuted_cases()
    error_cases = _validate_sampling_error_specs()

    sections = {
        "choice_uniform": choice_uniform,
        "choice_array": choice_array,
        "choice_axis": choice_axis,
        "choice_weighted": choice_weighted,
        "mixed_sequential": mixed_sequential,
        "permutation_range": permutation_range,
        "permutation_array": permutation_array,
        "permutation_array_2d": permutation_array_2d,
        "shuffle_array": shuffle_array,
        "shuffle_sequential": shuffle_sequential,
        "permuted": permuted,
    }

    def count_values(case: dict) -> int:
        if "output_values" in case:
            return len(case["output_values"])
        if "output_hex" in case:
            return len(case["output_hex"])
        if "calls" in case:
            return sum(count_values(c) for c in case["calls"])
        return 0

    coverage = {}
    for name, cases in sections.items():
        if name.endswith("_sequential"):
            coverage[name] = {"cases": len(cases), "calls": sum(len(c["calls"]) for c in cases)}
        else:
            coverage[name] = {
                "cases": len(cases),
                "values": sum(count_values(c) for c in cases),
            }

    api_contract_notes = {
        "generator": (
            "All vectors use np.random.Generator(np.random.PCG64(seed)) with "
            "fresh seeds 0, 1, 42, 1234; default_rng(seed) is checked to match "
            "PCG64 state for these seeds."
        ),
        "choice_algorithms": {
            "replace_true_no_p": (
                "idx = integers(0, pop_size, size=shape, dtype=int64): Lemire "
                "bounded_uint64 fill; for pop_size <= 2**32 this consumes "
                "PCG64 next_uint32 (with 32-bit cache)."
            ),
            "replace_false_no_p": (
                "Floyd's algorithm using random_bounded_uint64(0, j, mask=0, "
                "use_masked=0) for j = pop_size-size .. pop_size-1, then "
                "optional _shuffle_int(size, 1) using the same Lemire bounded "
                "draw when shuffle=True (shuffle=False skips that final "
                "shuffle, and a full-size sample returns identity without "
                "extra shuffle despite consuming draws)."
            ),
            "replace_false_large_population": (
                "If pop_size > 10000 and size > pop_size // cutoff (cutoff=50 "
                "when shuffle=True, 20 when shuffle=False), NumPy tail-shuffles "
                "np.arange(pop_size) with _shuffle_int(first=max(pop_size-size,1)) "
                "and takes the last size elements; covered by pop=10001 cases."
            ),
            "replace_true_with_p": (
                "cdf = p.cumsum(); cdf /= cdf[-1]; draw size float64 uniforms "
                "via next_double; idx = cdf.searchsorted(u, side='right'). "
                "Different algorithm/stream from p=None even for uniform p."
            ),
            "replace_false_with_p": (
                "Rejection resampling: repeatedly draw (size-n_uniq) next_double "
                "values, zero already-selected p entries, recompute normalized "
                "cdf, take cdf.searchsorted(..., side='right'), deduplicate via "
                "np.unique(return_index=True) + sorted first-occurrence indices, "
                "until n_uniq == size. Duplicate draws can consume extra words "
                "(seed 1 p5_skew case exercises n_uniq retry)."
            ),
            "axis": (
                "For ndarray a with ndim > 0, pop_size = a.shape[axis]; sampled "
                "indices are applied with a.take(idx, axis=axis), inserting the "
                "size shape at axis. Negative axes are normalized by ndarray "
                "indexing/take. Out-of-bounds axis raises IndexError from "
                "a.shape[axis] (not AxisError)."
            ),
        },
        "permutation_algorithms": {
            "integer_range": (
                "permutation(int N): arr = np.arange(N); shuffle(arr). N<0 "
                "likewise yields an empty array. N=0/1 consume no random words."
            ),
            "array": (
                "permutation(array): 1D shuffles a copy in place via the 1D "
                "fast-path Fisher-Yates using random_interval."
            ),
            "array_2d": (
                "For ndim>1, permutes idx=np.arange(a.shape[axis]) with "
                "shuffle(idx), then returns a with slices indexed by idx along "
                "axis. This yields the same index permutation as shuffle(arr, "
                "axis=axis) for the same seed/length (both use random_interval "
                "for i = axis_len-1 .. 1)."
            ),
        },
        "shuffle_algorithms": {
            "fisher_yates": (
                "1D ndarray fast path (_shuffle_raw_wrap, first=1): for i = "
                "n-1 down to 1, j = random_interval(i), swap elements i and j. "
                "random_interval uses next_uint32 with mask rejection for i <= "
                "u32::MAX (and next_uint64 above); i=0 consumes no words."
            ),
            "2d_axis": (
                "Non-1D ndarray: normalize axis, swapaxes(x, 0, axis), then "
                "for i = len(x)-1 down to 1, j = random_interval(i), swap "
                "slices i and j along axis. Swapping rows of the swapped array "
                "swaps whole slices along axis (e.g. axis=1 permutes columns "
                "consistently across all rows). Empty arrays are no-ops with "
                "no draws."
            ),
            "sequence": (
                "Python mutable sequences use untyped path: Axis must be 0; "
                "for i = n-1 down to 1, j = random_interval(i), Python swap."
            ),
        },
        "permuted_algorithms": {
            "axis_none": (
                "Copies x (order='K'), flattens in order='A' for C/F-contiguous "
                "arrays (or makes a contiguous copy), then applies 1D shuffle "
                "(first=1) using random_interval. Output has original shape."
            ),
            "axis": (
                "Copies x, then independently shuffles every slice along axis "
                "using _shuffle_raw_wrap(axlen, first=0): for i = axlen-1 down "
                "to 0, j = random_interval(i), swap. Iteration over slices "
                "follows NumPy's all-but-axis C-order iterator (for a C-order "
                "2D array: axis=0 shuffles columns left-to-right, axis=1 "
                "shuffles rows top-to-bottom)."
            ),
            "out": (
                "out must be an ndarray with matching shape and writeable/"
                "safe-cast fields; result is stored into and returns out. "
                "Non-contiguous/strided views and F-order arrays are not "
                "separately vectorized (noted as out of scope for this suite)."
            ),
        },
        "p_validation": {
            "tolerance": (
                "p is cast to float64; validation is kahan_sum(p) with atol = "
                "sqrt(float64 eps) = 1.4901161193847656e-8, or max(that, "
                "sqrt(p.dtype eps)) when p is a floating ndarray (float32 "
                "atol ~3.45e-4). Checks order: ndim==1 ('p must be "
                "1-dimensional'), size match ('a and p must have same size'), "
                "NaN in sum ('Probabilities contain NaN'), any p<0 "
                "('Probabilities are not non-negative'), |sum-1|>atol (long "
                "sum-to-1 message). -0.0 is accepted by p<0 check. For "
                "replace=False, |sum-1| check precedes 'Fewer non-zero entries "
                "in p than size'."
            ),
            "tolerance_cases": (
                "p4_tol_low/high use sum deviations ~1.49e-8 (pass); "
                "p5_f32_tol uses a float32 ndarray with ~1.0001e-4 deviation "
                "(pass via larger float32 atol); error_cases include deviations "
                "1.5e-8, 1e-7, all-zero, float32 out-of-tolerance."
            ),
            "choice_axis_note": (
                "For array populations with p, p length is compared against "
                "pop_size = a.shape[axis] (not total a.size); verified in "
                "choice_axis weighted cases."
            ),
        },
        "error_contracts": (
            "Every error case records exact exception class name and message. "
            "AxisError is numpy.exceptions.AxisError (class name 'AxisError')."
        ),
    }

    obj = {
        "schema_version": 1,
        "numpy_version": np.__version__,
        "description": (
            "Generator(PCG64(seed)) discrete sampling vectors for choice, "
            "permutation, shuffle, and permuted. Integers are exact decimal "
            "values; float64 inputs/outputs are exact Python float.hex() "
            "strings. Every case records final PCG64 has_uint32/uinteger cache "
            "fields; sequential sections record per-call cache fields."
        ),
        "api_contract_notes": api_contract_notes,
        "coverage": coverage,
        "cases": sections,
        "error_cases": error_cases,
    }
    return obj, coverage


def render_sampling_summary(obj: dict) -> str:
    lines = [
        "# `Generator` discrete sampling vector coverage",
        "",
        f"Generated by `generate_vectors.py` against NumPy {obj['numpy_version']}.",
        "Source data: `vectors/sampling.json` (schema version "
        f"{obj['schema_version']}).",
        "",
        "All cases use `np.random.Generator(np.random.PCG64(seed))` with fresh "
        "seeds `0`, `1`, `42`, `1234` (plus seed 0 large-population choice "
        "cases). Integer outputs are exact decimal values; float64 inputs and "
        "outputs are exact `float.hex()` strings. Every case records the final "
        "`has_uint32` / `uinteger` PCG64 cache fields; sequential sections "
        "record them after each call.",
        "",
        "| Section | Cases | Output values / calls |",
        "|---|---:|---:|",
    ]
    for name, info in obj["coverage"].items():
        if "calls" in info:
            lines.append(
                f"| `{name}` | {info['cases']} sequences | {info['calls']} calls |"
            )
        else:
            lines.append(f"| `{name}` | {info['cases']} | {info['values']} |")
    lines += [
        f"| `error_cases` | {len(obj['error_cases'])} | — |",
        "",
        "## Coverage",
        "",
        "- `choice_uniform`: scalar integer population, `p=None`, with/without "
        "replacement, `size` scalar/tuple/`()`/`None`/0, full permutation "
        "`replace=False`, `shuffle=True/False`, population 0 with size 0, "
        "populations 1/5/10.",
        "- `choice_array`: 1D `int64` and `float64` array populations, including "
        "scalar (`size=None`) numpy-scalar output, empty size 0, empty "
        "population with size 0, with/without replacement, `shuffle` flag, and "
        "full-size `shuffle=False` identity.",
        "- `choice_axis`: 2D `int64`/`float64` populations along `axis=0`, `1`, "
        "`-1`, 2D `size=(2,2)`, `size=None`, and weighted `p` along each axis.",
        "- `choice_weighted`: `p` sampling with replacement (cdf/searchsorted "
        "over `next_double`), without replacement (rejection/dedup resampling, "
        "including a seed-1 duplicate-retry case and full weighted "
        "permutation), zero-probability entries, `p` sum tolerance boundary "
        "cases (float64 ~1.49e-8 pass; float32 ~1e-4 pass via float32 atol), "
        "`-0.0` probability, and large-population tail-shuffle heuristic "
        "(`pop=10001`, both cutoffs).",
        "- `permutation_range`: integer ranges `N=0,1,2,10,100`; outputs are "
        "length-`N` permutations of `0..N-1`.",
        "- `permutation_array`: 1D `int64`/`float64` arrays with `N=0,1,2,10,100`; "
        "`int64` values `3i-7`, `float64` values `linspace(-2.5, 3.25, N)`.",
        "- `permutation_array_2d`: 2D (`3x4`) arrays along axes `0`, `1`, `-1`.",
        "- `shuffle_array`: 1D `int64`/`float64` arrays `N=0,1,2,10,100` plus 2D "
        "`(2,3)` arrays along axes `0`, `1`, `-1`; verifies in-place mutation "
        "and `None` return.",
        "- `shuffle_sequential`: per-seed sequences of 9 `shuffle` calls mixing "
        "1D, 2D, empty/1-element, int64/float64, sharing one PCG64 cache.",
        "- `mixed_sequential`: per-seed sequences mixing choice (uniform, "
        "unweighted no-replace, weighted no-replace), shuffle, permutation, "
        "and permuted on one PCG64 state.",
        "- `permuted`: 1D `int64`/`float64` sizes `0,1,2,10,100`, 2D `(3,4)` "
        "along `axis=None,0,1,-1`, and `out=` cases; includes axis=None "
        "flattening and independent slice shuffles.",
        "",
        "## Algorithms (NumPy 2.5.5 reference sources)",
        "",
        "- `choice` (`numpy/random/_generator.pyx`):",
        "  - `p=None, replace=True`: `integers(0, pop_size, size=shape, "
        "dtype=int64)` (Lemire bounded_uint64 fill, `next_uint32` path with "
        "cache for small populations).",
        "  - `p=None, replace=False`: Floyd's algorithm with a hash set, "
        "`random_bounded_uint64(0, j, 0, 0)` for `j=pop-size..pop-1`, then "
        "`_shuffle_int(size, 1)` when `shuffle=True` (also bounded/Lemire, not "
        "`random_interval`). For `size=pop_size` Floyd inserts `j` each step; "
        "with `shuffle=False` this returns identity after consuming draws.",
        "  - Large-population branch (`pop_size > 10000` and `size > "
        "pop_size//cutoff`, cutoff 50/20): tail shuffle of `arange(pop_size)` "
        "via `_shuffle_int(first=max(pop-size,1))`.",
        "  - `p` given: cast p to float64, validate (see below), then",
        "    - replace=True: `cdf=p.cumsum(); cdf/=cdf[-1]; u=random(shape); "
        "idx=cdf.searchsorted(u, side='right')`.",
        "    - replace=False: rejection resampling loop; draw `(size-n_uniq)` "
        "`next_double` values, zero used p entries, recompute normalized cdf, "
        "searchsorted, `np.unique(..., return_index=True)` sorted indices, "
        "accumulate unique indices until `size`.",
        "- `permutation`: `N` int -> `arange(N)` then `shuffle`; array 1D -> "
        "copy then 1D shuffle; array ndim>1 -> shuffle `arange(shape[axis])` "
        "then take along axis.",
        "- `shuffle`: 1D fast path `_shuffle_raw_wrap(first=1)`: for `i=n-1..1`, "
        "`j=random_interval(i)`, swap. `random_interval` draws `next_uint32` "
        "(or `next_uint64` above u32) masked to the next `2^k-1 >= i` with "
        "rejection until `value <= i`; `i=0` returns 0 with no draw. 2D+ path "
        "swapaxes(0,axis), then `i=len-1..1` swaps slices via `random_interval`.",
        "- `permuted`: axis=None flattens order='A' and applies 1D shuffle "
        "(`first=1`); axis given copies and independently shuffles each slice "
        "along axis with `_shuffle_raw_wrap(first=0)`, iterating slices in "
        "NumPy's all-but-axis C order. `out=` is verified for identity return "
        "and optional safe casting restrictions.",
        "",
        "## Edge and error contracts",
        "",
        "- Population size 0: `choice(0, size=0)` succeeds (empty), "
        "`choice(0, size=None/positive)` raises `ValueError: a must be a "
        "positive integer unless no samples are taken`. Negative scalar `a` "
        "behaves the same and `a=-1, size=0` is accepted.",
        "- Empty array population: `size=0` succeeds; positive size raises "
        "`ValueError: a cannot be empty unless no samples are taken` "
        "(checked against `a.shape[axis]`).",
        "- `replace=False` and `size > pop_size`: `ValueError: Cannot take a "
        "larger sample than population when replace is False` (before `p` "
        "non-zero validation).",
        "- Negative `size`: `ValueError: negative dimensions are not allowed` "
        "for both replace modes.",
        "- `p` validation order/messages: `p must be 1-dimensional`; `a and p "
        "must have same size`; `Probabilities contain NaN` (also triggered by "
        "`+/-inf`, because the Kahan sum becomes NaN); `Probabilities are not "
        "non-negative`; then sum tolerance message `Probabilities do not sum "
        "to 1. See Notes section of docstring for more information.` "
        "Tolerance is `abs(kahan_sum(p) - 1) <= atol` with `atol = "
        "sqrt(float64 eps) = 1.4901161193847656e-8`, raised to "
        "`sqrt(p.dtype eps)` (~3.45e-4) when `p` is a floating ndarray. "
        "Successful boundary vectors use deviations ~1.49e-8 (float64) and "
        "~1e-4 (float32); error vectors use 1.5e-8, 1e-7, all-zero, and a "
        "float32 input whose sum is ~0.5. `-0.0` is not negative and is "
        "accepted.",
        "- `replace=False` with `p`: `Fewer non-zero entries in p than size` "
        "when count(p>0) < size (checked after sum validation); `-0.0` counts "
        "as zero.",
        "- Scalar `a` must be an integer: `None`, `str`, or 0-d float ndarray "
        "raise `ValueError: a must be a sequence or an integer, not ...`.",
        "- Choice `axis` out of bounds on an array population raises "
        "`IndexError: tuple index out of range` (because NumPy indexes "
        "`a.shape[axis]` directly).",
        "- `permutation`/`shuffle`/`permuted` invalid axes raise "
        "`numpy.exceptions.AxisError` (class name `AxisError`). `shuffle` on a "
        "read-only ndarray raises `ValueError: array is read-only`; on a 0-d "
        "array `TypeError: len() of unsized object`; on a non-ndarray sequence "
        "with non-zero axis `NotImplementedError: Axis argument is only "
        "supported on ndarray objects`; immutable tuples raise `TypeError` on "
        "item assignment.",
        "- `permuted` `out=`: non-ndarray `TypeError: out must be a numpy "
        "array`; wrong shape `ValueError: out must have the same shape as x`; "
        "read-only `ValueError: out is read-only`; unsafe cast float64->int64 "
        "`TypeError: Cannot cast array data from ... according to the rule "
        "'safe'`.",
        "- Negative integer `N` for `permutation(N)` returns an empty int64 "
        "array (like `np.arange(N)`), while float scalar raises `AxisError: "
        "axis 0 is out of bounds for array of dimension 0`.",
        "",
        "## Scope notes and caveats",
        "",
        "- `choice` output dtype for array populations follows `a.dtype` "
        "(int64/float64); scalar population returns int64 (Python `int` when "
        "`size=None`, numpy scalar when `a` is an array and `size=None`, 0-d "
        "ndarray when `size=()`).",
        "- `permuted` non-contiguous/strided views, F-order arrays, and "
        "object dtypes are out of scope for this vector suite (noted as "
        "algorithmic caveat; contiguous C-order paths and out= are covered).",
        "- Python mutable-sequence `shuffle` vectors are not recorded "
        "(ndarray int64/float64 paths cover the same Fisher-Yates draws); the "
        "error contract for non-ndarray nonzero axis is recorded.",
        "- All algorithms here are integer/exact-comparison based (no libm "
        "transcendentals); `choice` with `p` uses float64 cumsum/division/"
        "searchsorted which are deterministic IEEE-754 operations on the "
        "pinned platform and mirrored independently in `verify_sampling.py`.",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# discrete vectors (Generator binomial/poisson/geometric/negative_binomial/
# hypergeometric/logseries with PCG64)
# ---------------------------------------------------------------------------

DISCRETE_SEEDS = PCG_SEEDS
DISCRETE_SIZES = [0, 1, 2, 5, 16, 100]
DISCRETE_BINOMIAL_NS = [0, 1, 5, 50, 1000, 1_000_000]
DISCRETE_BINOMIAL_PS = [0.0, 0.01, 0.3, 0.5, 0.99, 1.0]
DISCRETE_POISSON_LAMS = [
    0.0,
    1.0e-6,
    0.5,
    5.0,
    math.nextafter(10.0, 0.0),
    10.0,
    30.0,
    100.0,
    1000.0,
]
DISCRETE_GEOMETRIC_PS = [
    1.0,
    0.5,
    1.0 / 3.0,
    0.1,
    0.01,
    1.0e-6,
    1.0e-12,
]
DISCRETE_NEGBINOM_CONFIGS = [
    (1.0, 0.5),
    (0.5, 0.5),
    (5.25, 0.5),
    (1.0, 0.1),
    (1.0, 0.9),
    (1.0, 1.0),
    (0.5, 0.1),
]
DISCRETE_HYPERGEOM_CONFIGS = [
    (5, 2, 1),
    (100, 2, 10),
    (15, 15, 15),
    (50, 50, 10),
    (1000, 500, 20),
    (5, 5, 0),
    (5, 0, 3),
    (5, 5, 8),
    (5, 5, 10),
    (1_000_000, 1_000_000, 20),
]
DISCRETE_LOGSERIES_PS = [0.0, 1.0e-6, 0.1, 0.5, 0.9, 0.999999]


def _discrete_state_fields(bg: np.random.PCG64) -> dict:
    state = bg.state
    return {
        "final_has_uint32": int(state["has_uint32"]),
        "final_uinteger_hex": f"0x{int(state['uinteger']) & 0xFFFF_FFFF:08x}",
        "final_state_hex": hex32(int(state["state"]["state"])),
    }


def _decode_discrete_float_field(value):
    if isinstance(value, list):
        return np.array(
            [_from_hex_float(v) for v in value], dtype=np.float64
        )
    return _from_hex_float(value)


def _decode_discrete_int_field(value):
    if isinstance(value, list):
        return np.array(value, dtype=np.int64)
    return int(value)


def _discrete_call_from_params(
    rng: np.random.Generator, method: str, params: dict, size
):
    if method == "binomial":
        return rng.binomial(
            _decode_discrete_int_field(params["n"]),
            _decode_discrete_float_field(params["p_hex"]),
            size=size,
        )
    if method == "poisson":
        return rng.poisson(
            _decode_discrete_float_field(params["lam_hex"]), size=size
        )
    if method == "geometric":
        return rng.geometric(
            _decode_discrete_float_field(params["p_hex"]), size=size
        )
    if method == "negative_binomial":
        return rng.negative_binomial(
            _decode_discrete_float_field(params["n_hex"]),
            _decode_discrete_float_field(params["p_hex"]),
            size=size,
        )
    if method == "hypergeometric":
        return rng.hypergeometric(
            _decode_discrete_int_field(params["ngood"]),
            _decode_discrete_int_field(params["nbad"]),
            _decode_discrete_int_field(params["nsample"]),
            size=size,
        )
    if method == "logseries":
        return rng.logseries(
            _decode_discrete_float_field(params["p_hex"]), size=size
        )
    raise AssertionError(f"unknown discrete method {method!r}")


def _discrete_values(out) -> list[int]:
    arr = np.asarray(out)
    if arr.ndim == 0:
        return [int(out)]
    assert arr.dtype == np.int64, arr.dtype
    return [int(v) for v in arr.reshape(-1)]


def _make_discrete_case(
    method: str, label: str, seed: int, size, params: dict
) -> dict:
    rec = {
        "label": label,
        "method": method,
        "seed_u64": seed,
        "size": size,
    }
    rec.update(params)
    bg = np.random.PCG64(seed)
    rng = np.random.Generator(bg)
    out = _discrete_call_from_params(rng, method, rec, size)
    rec["values"] = _discrete_values(out)
    rec.update(_discrete_state_fields(bg))
    return rec


def _gen_binomial_cases() -> list[dict]:
    cases: list[dict] = []
    for n in DISCRETE_BINOMIAL_NS:
        for p in DISCRETE_BINOMIAL_PS:
            for seed in DISCRETE_SEEDS:
                for size in DISCRETE_SIZES:
                    cases.append(
                        _make_discrete_case(
                            "binomial",
                            f"n{n}_p{repr(p)}_seed{seed}_size{size}",
                            seed,
                            size,
                            {"n": n, "p_hex": _hex_float(p)},
                        )
                    )
    branch_specs = [
        (1000, 0.5, 4, "btpe_left_step52_squeeze_accept"),
        (1000, 0.5, 5, "btpe_wedge_reject_rect"),
        (1000, 0.5, 9, "btpe_wedge_step50_accept"),
        (1000, 0.5, 10, "btpe_left_step52_exact_accept"),
        (1000, 0.5, 13, "btpe_wedge_step50_reject_then_accept"),
        (1000, 0.5, 40, "btpe_wedge_step52_squeeze_reject_then_accept"),
        (1000, 0.5, 82, "btpe_right_step52_squeeze_reject_rect"),
        (1_000_000, 0.3, 343, "btpe_wedge_step52_exact_reject_rect"),
        (1_000_000, 0.3, 360, "btpe_wedge_step52_squeeze_reject_then_exact_accept"),
    ]
    for n, p, seed, branch in branch_specs:
        cases.append(
            _make_discrete_case(
                "binomial",
                f"branch_n{n}_p{repr(p)}_{branch}_seed{seed}",
                seed,
                1,
                {"n": n, "p_hex": _hex_float(p)},
            )
        )
    return cases


def _gen_poisson_cases() -> list[dict]:
    cases: list[dict] = []
    for lam in DISCRETE_POISSON_LAMS:
        for seed in DISCRETE_SEEDS:
            for size in DISCRETE_SIZES:
                cases.append(
                    _make_discrete_case(
                        "poisson",
                        f"lam{repr(lam)}_seed{seed}_size{size}",
                        seed,
                        size,
                        {"lam_hex": _hex_float(lam)},
                    )
                )
    branch_specs = [
        (10.0, 0, "ptrs_fast_accept"),
        (10.0, 1, "ptrs_log_reject_then_log_accept"),
        (10.0, 5, "ptrs_log_reject_then_fast_accept"),
        (10.0, 34, "ptrs_reject_then_log_accept"),
        (10.0, 53, "ptrs_reject_log_reject_log_accept"),
        (100.0, 8, "ptrs_log_reject_then_log_accept"),
        (100.0, 12, "ptrs_log_reject_then_fast_accept"),
        (100.0, 34, "ptrs_reject_then_fast_accept"),
    ]
    for lam, seed, branch in branch_specs:
        cases.append(
            _make_discrete_case(
                "poisson",
                f"branch_lam{repr(lam)}_{branch}_seed{seed}",
                seed,
                1,
                {"lam_hex": _hex_float(lam)},
            )
        )
    return cases


def _gen_geometric_cases() -> list[dict]:
    cases: list[dict] = []
    for p in DISCRETE_GEOMETRIC_PS:
        for seed in DISCRETE_SEEDS:
            for size in DISCRETE_SIZES:
                cases.append(
                    _make_discrete_case(
                        "geometric",
                        f"p{repr(p)}_seed{seed}_size{size}",
                        seed,
                        size,
                        {"p_hex": _hex_float(p)},
                    )
                )
    return cases


def _gen_negative_binomial_cases() -> list[dict]:
    cases: list[dict] = []
    for n, p in DISCRETE_NEGBINOM_CONFIGS:
        for seed in DISCRETE_SEEDS:
            for size in DISCRETE_SIZES:
                cases.append(
                    _make_discrete_case(
                        "negative_binomial",
                        f"n{repr(float(n))}_p{repr(float(p))}_seed{seed}_size{size}",
                        seed,
                        size,
                        {"n_hex": _hex_float(n), "p_hex": _hex_float(p)},
                    )
                )
    return cases


def _gen_hypergeometric_cases() -> list[dict]:
    cases: list[dict] = []
    for ngood, nbad, nsample in DISCRETE_HYPERGEOM_CONFIGS:
        for seed in DISCRETE_SEEDS:
            for size in DISCRETE_SIZES:
                cases.append(
                    _make_discrete_case(
                        "hypergeometric",
                        f"good{ngood}_bad{nbad}_sample{nsample}_seed{seed}_size{size}",
                        seed,
                        size,
                        {
                            "ngood": ngood,
                            "nbad": nbad,
                            "nsample": nsample,
                        },
                    )
                )
    branch_specs = [
        (0, "hrua_outside_reject_then_fast_accept"),
        (1, "hrua_fast_reject_outside_then_fast_accept"),
        (2, "hrua_outside_fast_reject_log_accept"),
        (21, "hrua_fast_reject_outside_log_reject_then_fast_accept"),
        (33, "hrua_log_accept"),
        (55, "hrua_outside_log_reject_then_fast_accept"),
        (88, "hrua_log_reject_then_fast_accept"),
    ]
    for seed, branch in branch_specs:
        cases.append(
            _make_discrete_case(
                "hypergeometric",
                f"branch_good100_bad2_sample10_{branch}_seed{seed}",
                seed,
                1,
                {"ngood": 100, "nbad": 2, "nsample": 10},
            )
        )
    return cases


def _gen_logseries_cases() -> list[dict]:
    cases: list[dict] = []
    for p in DISCRETE_LOGSERIES_PS:
        for seed in DISCRETE_SEEDS:
            for size in DISCRETE_SIZES:
                cases.append(
                    _make_discrete_case(
                        "logseries",
                        f"p{repr(p)}_seed{seed}_size{size}",
                        seed,
                        size,
                        {"p_hex": _hex_float(p)},
                    )
                )
    branch_specs = [
        (0, "early_v_ge_p_returns_1"),
        (2, "v_ge_q_returns_1"),
        (3, "else_returns_2"),
        (29, "log_branch_returns_value"),
        (34, "log_branch_returns_value"),
    ]
    for seed, branch in branch_specs:
        cases.append(
            _make_discrete_case(
                "logseries",
                f"branch_p0.5_{branch}_seed{seed}",
                seed,
                1,
                {"p_hex": _hex_float(0.5)},
            )
        )
    return cases


def _gen_discrete_sequential_cases() -> list[dict]:
    call_specs = [
        ("binomial", 5, {"n": 1000, "p_hex": _hex_float(0.5)}),
        ("poisson", 3, {"lam_hex": _hex_float(30.0)}),
        ("geometric", 4, {"p_hex": _hex_float(0.5)}),
        ("hypergeometric", 3, {"ngood": 5, "nbad": 2, "nsample": 1}),
        ("logseries", 2, {"p_hex": _hex_float(0.5)}),
        (
            "negative_binomial",
            2,
            {"n_hex": _hex_float(2.0), "p_hex": _hex_float(0.5)},
        ),
    ]
    out = []
    for seed in DISCRETE_SEEDS:
        bg = np.random.PCG64(seed)
        rng = np.random.Generator(bg)
        calls = []
        for index, (method, size, params) in enumerate(call_specs):
            rec = {
                "label": f"call{index}_{method}",
                "method": method,
                "size": size,
            }
            rec.update(params)
            out_arr = _discrete_call_from_params(rng, method, rec, size)
            rec["values"] = _discrete_values(out_arr)
            rec.update(_discrete_state_fields(bg))
            calls.append(rec)
        out.append(
            {
                "label": f"mixed_seed{seed}",
                "seed_u64": seed,
                "calls": calls,
            }
        )
    return out


def _discrete_error_specs() -> list[dict]:
    return [
        {
            "label": "binomial_p_negative",
            "method": "binomial",
            "params": {"n": 5, "p_hex": _hex_float(-0.1), "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "p < 0, p > 1 or p is NaN",
        },
        {
            "label": "binomial_p_above_one",
            "method": "binomial",
            "params": {"n": 5, "p_hex": _hex_float(1.1), "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "p < 0, p > 1 or p is NaN",
        },
        {
            "label": "binomial_p_nan",
            "method": "binomial",
            "params": {"n": 5, "p_hex": "nan", "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "p < 0, p > 1 or p is NaN",
        },
        {
            "label": "binomial_n_negative",
            "method": "binomial",
            "params": {"n": -1, "p_hex": _hex_float(0.5), "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "n < 0",
        },
        {
            "label": "binomial_p_array_invalid",
            "method": "binomial",
            "params": {
                "n": 5,
                "p_hex": [_hex_float(0.1), _hex_float(1.5)],
                "size": 2,
            },
            "expected_exception": "ValueError",
            "expected_message": "p < 0, p > 1 or p contains NaNs",
        },
        {
            "label": "binomial_p_array_nan",
            "method": "binomial",
            "params": {"n": 5, "p_hex": [_hex_float(0.1), "nan"], "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "p < 0, p > 1 or p contains NaNs",
        },
        {
            "label": "binomial_n_array_negative",
            "method": "binomial",
            "params": {"n": [5, -1], "p_hex": _hex_float(0.5), "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "n < 0",
        },
        {
            "label": "poisson_lam_negative",
            "method": "poisson",
            "params": {"lam_hex": _hex_float(-1.0), "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "lam < 0 or lam is NaN",
        },
        {
            "label": "poisson_lam_nan_scalar",
            "method": "poisson",
            "params": {"lam_hex": "nan", "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "lam < 0 or lam is NaN",
        },
        {
            "label": "poisson_lam_inf",
            "method": "poisson",
            "params": {"lam_hex": "inf", "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "lam value too large",
        },
        {
            "label": "poisson_lam_too_large",
            "method": "poisson",
            "params": {"lam_hex": _hex_float(1.0e19), "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "lam value too large",
        },
        {
            "label": "poisson_lam_array_negative",
            "method": "poisson",
            "params": {
                "lam_hex": [_hex_float(1.0), _hex_float(-1.0)],
                "size": 2,
            },
            "expected_exception": "ValueError",
            "expected_message": "lam < 0 or lam contains NaNs",
        },
        {
            "label": "poisson_lam_array_nan",
            "method": "poisson",
            "params": {"lam_hex": [_hex_float(1.0), "nan"], "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "lam value too large",
        },
        {
            "label": "poisson_lam_array_inf",
            "method": "poisson",
            "params": {"lam_hex": [_hex_float(1.0), "inf"], "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "lam value too large",
        },
        {
            "label": "geometric_p_zero",
            "method": "geometric",
            "params": {"p_hex": _hex_float(0.0), "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "p <= 0, p > 1 or p contains NaNs",
        },
        {
            "label": "geometric_p_negative",
            "method": "geometric",
            "params": {"p_hex": _hex_float(-0.1), "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "p <= 0, p > 1 or p contains NaNs",
        },
        {
            "label": "geometric_p_above_one",
            "method": "geometric",
            "params": {"p_hex": _hex_float(1.1), "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "p <= 0, p > 1 or p contains NaNs",
        },
        {
            "label": "geometric_p_nan",
            "method": "geometric",
            "params": {"p_hex": "nan", "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "p <= 0, p > 1 or p contains NaNs",
        },
        {
            "label": "geometric_p_array_zero",
            "method": "geometric",
            "params": {
                "p_hex": [_hex_float(0.5), _hex_float(0.0)],
                "size": 2,
            },
            "expected_exception": "ValueError",
            "expected_message": "p <= 0, p > 1 or p contains NaNs",
        },
        {
            "label": "negative_binomial_n_zero",
            "method": "negative_binomial",
            "params": {
                "n_hex": _hex_float(0.0),
                "p_hex": _hex_float(0.5),
                "size": 2,
            },
            "expected_exception": "ValueError",
            "expected_message": "n <= 0",
        },
        {
            "label": "negative_binomial_n_negative",
            "method": "negative_binomial",
            "params": {
                "n_hex": _hex_float(-1.0),
                "p_hex": _hex_float(0.5),
                "size": 2,
            },
            "expected_exception": "ValueError",
            "expected_message": "n <= 0",
        },
        {
            "label": "negative_binomial_n_nan",
            "method": "negative_binomial",
            "params": {
                "n_hex": "nan",
                "p_hex": _hex_float(0.5),
                "size": 2,
            },
            "expected_exception": "ValueError",
            "expected_message": "n must not be NaN",
        },
        {
            "label": "negative_binomial_p_zero",
            "method": "negative_binomial",
            "params": {
                "n_hex": _hex_float(1.0),
                "p_hex": _hex_float(0.0),
                "size": 2,
            },
            "expected_exception": "ValueError",
            "expected_message": "p <= 0, p > 1 or p contains NaNs",
        },
        {
            "label": "negative_binomial_p_above_one",
            "method": "negative_binomial",
            "params": {
                "n_hex": _hex_float(1.0),
                "p_hex": _hex_float(1.1),
                "size": 2,
            },
            "expected_exception": "ValueError",
            "expected_message": "p <= 0, p > 1 or p contains NaNs",
        },
        {
            "label": "negative_binomial_p_nan",
            "method": "negative_binomial",
            "params": {
                "n_hex": _hex_float(1.0),
                "p_hex": "nan",
                "size": 2,
            },
            "expected_exception": "ValueError",
            "expected_message": "p <= 0, p > 1 or p contains NaNs",
        },
        {
            "label": "negative_binomial_lam_too_large",
            "method": "negative_binomial",
            "params": {
                "n_hex": _hex_float(1.0e9),
                "p_hex": _hex_float(1.0e-10),
                "size": 2,
            },
            "expected_exception": "ValueError",
            "expected_message": (
                "n too large or p too small, see Generator.negative_binomial Notes"
            ),
        },
        {
            "label": "negative_binomial_n_array_zero",
            "method": "negative_binomial",
            "params": {
                "n_hex": [_hex_float(1.0), _hex_float(0.0)],
                "p_hex": _hex_float(0.5),
                "size": 2,
            },
            "expected_exception": "ValueError",
            "expected_message": "n <= 0",
        },
        {
            "label": "negative_binomial_n_array_nan",
            "method": "negative_binomial",
            "params": {
                "n_hex": [_hex_float(1.0), "nan"],
                "p_hex": _hex_float(0.5),
                "size": 2,
            },
            "expected_exception": "ValueError",
            "expected_message": "n must not be NaN",
        },
        {
            "label": "negative_binomial_p_array_zero",
            "method": "negative_binomial",
            "params": {
                "n_hex": _hex_float(1.0),
                "p_hex": [_hex_float(0.5), _hex_float(0.0)],
                "size": 2,
            },
            "expected_exception": "ValueError",
            "expected_message": "p <= 0, p > 1 or p contains NaNs",
        },
        {
            "label": "negative_binomial_p_array_nan",
            "method": "negative_binomial",
            "params": {
                "n_hex": _hex_float(1.0),
                "p_hex": [_hex_float(0.5), "nan"],
                "size": 2,
            },
            "expected_exception": "ValueError",
            "expected_message": "p <= 0, p > 1 or p contains NaNs",
        },
        {
            "label": "hypergeometric_ngood_negative",
            "method": "hypergeometric",
            "params": {"ngood": -1, "nbad": 5, "nsample": 2, "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "ngood < 0",
        },
        {
            "label": "hypergeometric_nbad_negative",
            "method": "hypergeometric",
            "params": {"ngood": 5, "nbad": -1, "nsample": 2, "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "nbad < 0",
        },
        {
            "label": "hypergeometric_nsample_negative",
            "method": "hypergeometric",
            "params": {"ngood": 5, "nbad": 5, "nsample": -1, "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "nsample < 0",
        },
        {
            "label": "hypergeometric_ngood_too_large",
            "method": "hypergeometric",
            "params": {
                "ngood": 10**9,
                "nbad": 5,
                "nsample": 2,
                "size": 2,
            },
            "expected_exception": "ValueError",
            "expected_message": "both ngood and nbad must be less than 1000000000",
        },
        {
            "label": "hypergeometric_nbad_too_large",
            "method": "hypergeometric",
            "params": {
                "ngood": 5,
                "nbad": 10**9,
                "nsample": 2,
                "size": 2,
            },
            "expected_exception": "ValueError",
            "expected_message": "both ngood and nbad must be less than 1000000000",
        },
        {
            "label": "hypergeometric_nsample_gt_total",
            "method": "hypergeometric",
            "params": {"ngood": 5, "nbad": 2, "nsample": 8, "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "ngood + nbad < nsample",
        },
        {
            "label": "hypergeometric_sum_check_before_negative",
            "method": "hypergeometric",
            "params": {"ngood": -5, "nbad": 1, "nsample": 2, "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "ngood + nbad < nsample",
        },
        {
            "label": "hypergeometric_ngood_array_negative",
            "method": "hypergeometric",
            "params": {"ngood": [5, -1], "nbad": 5, "nsample": 2, "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "ngood < 0",
        },
        {
            "label": "hypergeometric_nbad_array_negative",
            "method": "hypergeometric",
            "params": {"ngood": 5, "nbad": [5, -1], "nsample": 2, "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "nbad < 0",
        },
        {
            "label": "hypergeometric_nsample_array_negative",
            "method": "hypergeometric",
            "params": {"ngood": 5, "nbad": 5, "nsample": [2, -1], "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "nsample < 0",
        },
        {
            "label": "hypergeometric_ngood_array_too_large",
            "method": "hypergeometric",
            "params": {
                "ngood": [10**9, 5],
                "nbad": 5,
                "nsample": 2,
                "size": 2,
            },
            "expected_exception": "ValueError",
            "expected_message": "both ngood and nbad must be less than 1000000000",
        },
        {
            "label": "hypergeometric_nsample_array_gt_total",
            "method": "hypergeometric",
            "params": {"ngood": 5, "nbad": 2, "nsample": [2, 8], "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "ngood + nbad < nsample",
        },
        {
            "label": "logseries_p_negative",
            "method": "logseries",
            "params": {"p_hex": _hex_float(-0.1), "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "p < 0, p >= 1 or p is NaN",
        },
        {
            "label": "logseries_p_one",
            "method": "logseries",
            "params": {"p_hex": _hex_float(1.0), "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "p < 0, p >= 1 or p is NaN",
        },
        {
            "label": "logseries_p_above_one",
            "method": "logseries",
            "params": {"p_hex": _hex_float(1.1), "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "p < 0, p >= 1 or p is NaN",
        },
        {
            "label": "logseries_p_nan",
            "method": "logseries",
            "params": {"p_hex": "nan", "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "p < 0, p >= 1 or p is NaN",
        },
        {
            "label": "logseries_p_array_nan",
            "method": "logseries",
            "params": {"p_hex": [_hex_float(0.1), "nan"], "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "p < 0, p >= 1 or p contains NaNs",
        },
        {
            "label": "logseries_p_array_one",
            "method": "logseries",
            "params": {"p_hex": [_hex_float(0.1), _hex_float(1.0)], "size": 2},
            "expected_exception": "ValueError",
            "expected_message": "p < 0, p >= 1 or p contains NaNs",
        },
    ]


def _call_discrete_error_spec(spec: dict) -> None:
    rng = np.random.Generator(
        np.random.PCG64(spec.get("seed_u64", 0))
    )
    params = spec["params"]
    size = params.get("size")
    _discrete_call_from_params(rng, spec["method"], params, size)


def _validate_discrete_error_specs() -> list[dict]:
    error_cases = []
    for spec in _discrete_error_specs():
        try:
            _call_discrete_error_spec(spec)
        except Exception as exc:  # noqa: BLE001 - record exact NumPy error
            actual_type = type(exc).__name__
            actual_message = str(exc)
        else:
            raise AssertionError(
                f"expected {spec['expected_exception']} for "
                f"{spec['label']}, but call succeeded"
            )
        if (
            actual_type != spec["expected_exception"]
            or actual_message != spec["expected_message"]
        ):
            raise AssertionError(
                f"NumPy error mismatch for {spec['label']}: expected "
                f"{spec['expected_exception']}: {spec['expected_message']!r}, "
                f"got {actual_type}: {actual_message!r}"
            )
        error_cases.append(spec)
    return error_cases


def gen_discrete_vectors() -> tuple[dict, dict]:
    if np.random.default_rng(42).bit_generator.__class__ is not np.random.PCG64:
        raise AssertionError("default_rng no longer uses PCG64")
    for seed in DISCRETE_SEEDS:
        if (
            np.random.default_rng(seed).bit_generator.state
            != np.random.PCG64(seed).state
        ):
            raise AssertionError(
                f"default_rng({seed}) state differs from Generator(PCG64({seed}))"
            )

    sections = {
        "binomial": _gen_binomial_cases(),
        "poisson": _gen_poisson_cases(),
        "geometric": _gen_geometric_cases(),
        "negative_binomial": _gen_negative_binomial_cases(),
        "hypergeometric": _gen_hypergeometric_cases(),
        "logseries": _gen_logseries_cases(),
        "sequential": _gen_discrete_sequential_cases(),
    }
    error_cases = _validate_discrete_error_specs()

    coverage = {}
    for name, cases in sections.items():
        if name == "sequential":
            coverage[name] = {
                "cases": len(cases),
                "calls": sum(len(seq["calls"]) for seq in cases),
            }
        else:
            coverage[name] = {
                "cases": len(cases),
                "values": sum(len(case["values"]) for case in cases),
            }

    api_contract_notes = {
        "generator": (
            "All vectors use np.random.Generator(np.random.PCG64(seed)); "
            "default_rng(seed) is verified to produce identical PCG64 state "
            "for seeds 0, 1, 42, 1234 and matches pcg64.json."
        ),
        "encoding": (
            "Integer outputs are exact JSON integers (int64 arrays flattened "
            "in C order; size is always an integer, including 0). Float "
            "parameters are exact Python float.hex() strings (plus 'nan', "
            "'inf', '-inf'); negative_binomial n is also stored as hex. Every "
            "record stores the final PCG64 has_uint32/uinteger 32-bit cache "
            "fields and the final 128-bit PCG64 state.state as hex."
        ),
        "algorithms": {
            "binomial": (
                "random_binomial (distributions.c). n==0 or p==0 returns 0 "
                "without drawing; p==1 takes the p>0.5 inversion branch with "
                "q=0, consuming one next_double per sample and returning n. "
                "p<=0.5 uses inversion when p*n<=30 (p>0.5 uses q=1-p and "
                "returns n - result). Inversion initializes qn = "
                "exp(n*log1p(-p)); BTPE initializes with sqrt/floor and its "
                "left/right branches call log(v), step52 calls log(v) and "
                "multiple log() terms for the exact acceptance test, step50 "
                "uses arithmetic only. Branch seeds cover rectangle, wedge, "
                "left/right exponential, step50 accept/reject, step52 squeeze "
                "accept/reject and exact accept/reject; brute-force p=1 "
                "consumes one next_double per sample."
            ),
            "poisson": (
                "random_poisson (distributions.c). lam==0 returns 0 without "
                "drawing; 0<lam<10 uses Knuth multiplication (exp(-lam) and "
                "variable next_double draws); lam>=10 uses Hoermann PTRS "
                "(sqrt/log initialization, two next_double draws per loop, "
                "fast rectangle acceptance us>=0.07 && V<=vr, rejection for "
                "k<0 or (us<0.013 && V>us), and log/loggam acceptance test). "
                "Dedicated branch seeds cover fast accept, log accept/reject "
                "and early reject."
            ),
            "geometric": (
                "random_geometric (distributions.c). p>=1/3 uses "
                "random_geometric_search: arithmetic-only cumulative loop "
                "after one next_double per sample (exact IEEE arithmetic). "
                "p<1/3 uses random_geometric_inversion: ceil(-E/log1p(-p)) "
                "where E is standard_exponential (Ziggurat; fast path "
                "arithmetic, rare tail/reject uses log1p/exp). p==1 is valid, "
                "consumes one next_double per sample, and returns 1; p<=0, "
                "p>1 and NaN are rejected."
            ),
            "negative_binomial": (
                "random_negative_binomial: Y = random_gamma(n, (1-p)/p) "
                "(scale * random_standard_gamma), then random_poisson(Y). "
                "Gamma shape==1 uses standard_exponential; shape<1 uses the "
                "log/pow/exp small-shape loop; shape>1 uses Marsaglia-Tsang "
                "with standard_normal, log and pow. Outputs/stream consumption "
                "are therefore libm/Ziggurat dependent on nearly every "
                "sample. p==1 still consumes gamma draws but Y=0 so poisson "
                "returns 0 without drawing."
            ),
            "hypergeometric": (
                "random_hypergeometric (random_hypergeometric.c). Direct "
                "path when sample<10 or sample>good+bad-10: sequential "
                "random_interval draws using masked next_uint32 (<=u32) or "
                "next_uint64, with integer-only arithmetic (exact, and the "
                "source of PCG64 32-bit cache population). Otherwise HRUA "
                "ratio-of-uniforms: sqrt/floor initialization, logfactorial "
                "lookup table (k<=125) or Stirling log approximation, log(U) "
                "slow acceptance, plus outside/fast-accept/fast-reject "
                "branches; dedicated seeds hit all HRUA branches."
            ),
            "logseries": (
                "random_logseries (distributions.c): r=log1p(-p); each loop "
                "draws V first. V>=p returns 1 (one draw, arithmetic compare). "
                "Otherwise draws U, q=-expm1(r*U); V<=q*q takes floor(1+log(V)"
                "/log(q)) (rejects if result<1 or V==0); V>=q returns 1; else "
                "returns 2. p==0 is valid and consumes one next_double per "
                "sample returning 1. p>=1 or p<0 or NaN is rejected."
            ),
        },
        "exactness": {
            "arithmetic_exact": (
                "geometric p>=1/3 (search loop), hypergeometric direct path "
                "(random_interval integer draws), branch/stream consumption "
                "of zero-draw cases (binomial p=0/n=0, poisson lam=0, "
                "hypergeometric nsample=0 or degenerate all-good cases) and "
                "binomial p=1 deterministic n (one next_double consumed per "
                "sample) are exact across IEEE platforms. Branch choice can "
                "still depend on libm-derived thresholds on the other paths."
            ),
            "libm_dependent": (
                "binomial inversion (exp/log1p initialization, then arithmetic "
                "recurrence) and BTPE left/right/step52 (log/sqrt and logs in "
                "the exact acceptance formula) depend on libm exp/log1p/sqrt/"
                "log; poisson mult depends on exp(-lam), PTRS on sqrt/log/"
                "loggam; geometric inversion on log1p plus Ziggurat libm "
                "fallback; negative_binomial on gamma/normal/exponential/pow/"
                "log; hypergeometric HRUA on sqrt/log/logfactorial (Stirling "
                "log above 125); logseries log branch on log1p/expm1/log. "
                "Integer outputs require exact same-platform libm and "
                "rounding to reproduce bit-for-bit; across libm versions a "
                "near-threshold comparison can change acceptance/retry count "
                "or an integer floor, so these are same-platform exact / "
                "documented-libm caveat rather than cross-platform exact."
            ),
        },
        "error_contracts": (
            "Every error case stores exact exception class name and message. "
            "Scalar and array validation messages differ for some methods "
            "(for example scalar poisson NaN gives 'lam < 0 or lam is NaN' "
            "while array NaN gives 'lam value too large'); hypergeometric "
            "checks ngood/nbad < 1e9 and ngood+nbad >= nsample before "
            "non-negativity constraints."
        ),
    }

    obj = {
        "schema_version": 1,
        "numpy_version": np.__version__,
        "description": (
            "Generator(np.random.PCG64(seed)) discrete distribution vectors "
            "for binomial, poisson, geometric, negative_binomial, "
            "hypergeometric, logseries, plus a mixed sequential cache-state "
            "suite. Outputs are exact JSON integers; float parameters are "
            "stored as exact Python float.hex() strings; every record stores "
            "final PCG64 has_uint32/uinteger cache fields and final state hex."
        ),
        "api_contract_notes": api_contract_notes,
        "coverage": coverage,
        "cases": sections,
        "error_cases": error_cases,
    }
    return obj, coverage


def render_discrete_summary(obj: dict) -> str:
    lines = [
        "# `Generator` discrete-distribution vector coverage",
        "",
        f"Generated by `generate_vectors.py` against NumPy {obj['numpy_version']}.",
        "Source data: `vectors/discrete.json` (schema version "
        f"{obj['schema_version']}).",
        "",
        "All cases use `np.random.Generator(np.random.PCG64(seed))` with fresh "
        "seeds `0`, `1`, `42`, `1234` (sequential cases share one PCG64 per "
        "seed). Integer outputs are exact decimal JSON integers; float "
        "parameters are exact `float.hex()` strings (plus `nan`/`inf`). Every "
        "case records final `has_uint32` / `uinteger` PCG64 cache fields and "
        "the final 128-bit `state.state` hex.",
        "",
        "| Section | Cases | Output values / calls |",
        "|---|---:|---:|",
    ]
    for name, info in obj["coverage"].items():
        if "calls" in info:
            lines.append(
                f"| `{name}` | {info['cases']} sequences | {info['calls']} calls |"
            )
        else:
            lines.append(f"| `{name}` | {info['cases']} | {info['values']} |")
    lines += [
        f"| `error_cases` | {len(obj['error_cases'])} | — |",
        "",
        "## Coverage",
        "",
        "- `binomial`: full grid n ∈ {0, 1, 5, 50, 1000, 1000000} × p ∈ "
        "{0, 0.01, 0.3, 0.5, 0.99, 1} × seeds × sizes "
        "{0, 1, 2, 5, 16, 100}, plus BTPE branch seeds at n=1000, p=0.5 "
        "(rectangle, wedge reject, left/right, step50 accept/reject, "
        "step52 squeeze accept/reject, exact accept) and n=1000000, p=0.3 "
        "(step52 exact reject/accept). p=0/n=0 consume no draws; p=1 consumes "
        "one `next_double` per sample and returns n.",
        "- `poisson`: lam ∈ {0, 1e-6, 0.5, 5, nextafter(10, 0), 10, 30, 100, "
        "1000} × seeds × sizes. Covers lam=0, Knuth multiplication (<10, "
        "including tiny lam), and PTRS (>=10) fast accept, log accept/reject, "
        "and early reject branch seeds at lam=10 and 100.",
        "- `geometric`: p ∈ {1, 0.5, 1/3, 0.1, 0.01, 1e-6, 1e-12} × seeds × "
        "sizes. p=1 and p>=1/3 (including the 1/3 boundary) use the "
        "arithmetic search path; p<1/3 uses inversion via "
        "standard_exponential/log1p. p=0, p<0, p>1 and NaN are error "
        "contracts.",
        "- `negative_binomial`: (n,p) ∈ {(1,0.5), (0.5,0.5), (5.25,0.5), "
        "(1,0.1), (1,0.9), (1,1), (0.5,0.1)} × seeds × sizes; exercises "
        "gamma shape==1, shape<1 and shape>1 branches, p=1 zero output with "
        "gamma draws consumed, and the too-large-lam contract "
        "n=1e9, p=1e-10.",
        "- `hypergeometric`: (ngood,nbad,nsample) ∈ {(5,2,1), (100,2,10), "
        "(15,15,15), (50,50,10), (1000,500,20), (5,5,0), (5,0,3), (5,5,8), "
        "(5,5,10), (1000000,1000000,20)} × seeds × sizes; covers direct "
        "random_interval path (including 32-bit cache effects), HRUA path, "
        "complement sample>total/2, degenerate no-draw cases, and dedicated "
        "HRUA outside/fast-accept/fast-reject/log-accept/log-reject seeds.",
        "- `logseries`: p ∈ {0, 1e-6, 0.1, 0.5, 0.9, 0.999999} × seeds × "
        "sizes; p=0 consumes one draw per sample returning 1; dedicated p=0.5 "
        "branch seeds cover V>=p early 1, V>=q 1, else 2, and log branch.",
        "- `sequential`: per-seed calls mixing binomial, poisson, geometric, "
        "hypergeometric (populates the PCG64 32-bit cache via "
        "random_interval), logseries (next_double leaves the cache intact), "
        "and negative_binomial, recording values and cache/state after each "
        "call.",
        "",
        "## Algorithms and exactness (NumPy 2.5.5 `distributions.c`)",
        "",
        "- `binomial`: `n==0 || p==0` returns 0 without drawing. `p<=0.5` uses "
        "`random_binomial_inversion` when `p*n<=30` (`q=1-p` and `n - result` "
        "for `p>0.5`), else BTPE. Inversion initializes `qn=exp(n*log1p(-p))` "
        "and then uses arithmetic recurrence on `next_double`; BTPE left/right "
        "branches use `log(v)`, step52 uses `log(v)` plus logarithmic exact "
        "acceptance terms, step50 is arithmetic. `p==1` takes the inversion "
        "branch with `q=0`, consuming one `next_double` per sample and "
        "returning n.",
        "- `poisson`: `lam==0` returns 0 without drawing; `0<lam<10` uses Knuth "
        "multiplication (`exp(-lam)`, variable `next_double` draws); "
        "`lam>=10` uses Hoermann PTRS (`sqrt`/`log` init, two draws per loop, "
        "fast rectangle acceptance, early reject, and `log`/`loggam` "
        "acceptance test).",
        "- `geometric`: `p>=1/3` uses arithmetic cumulative search with one "
        "`next_double` start; `p<1/3` uses "
        "`ceil(-standard_exponential()/log1p(-p))` capped at `INT64_MAX`.",
        "- `negative_binomial`: `random_gamma(n, (1-p)/p)` then "
        "`random_poisson(Y)`. Gamma shape==1 -> standard_exponential; shape<1 "
        "-> log/pow/exp rejection loop; shape>1 -> Marsaglia-Tsang with "
        "standard_normal/log/pow. p==1 consumes gamma draws but yields Y=0 "
        "and then poisson returns 0 without drawing.",
        "- `hypergeometric`: direct path when `sample<10` or "
        "`sample>good+bad-10` using `random_interval` masked "
        "`next_uint32`/`next_uint64` (integer-only, exact, populates PCG64 "
        "32-bit cache); otherwise HRUA ratio-of-uniforms with `sqrt`/`floor`, "
        "`logfactorial` table (k<=125) or Stirling `log`, and "
        "`log(U)` slow acceptance.",
        "- `logseries`: `r=log1p(-p)`, draws V first (`V>=p` -> 1); otherwise "
        "U, `q=-expm1(r*U)`, `V<=q*q` -> `floor(1+log(V)/log(q))` (reject if "
        "<1 or V==0), `V>=q` -> 1, else 2.",
        "",
        "### Arithmetic-exact vs libm-dependent branches",
        "",
        "- **Exact across IEEE platforms**: `geometric` search path "
        "(`p>=1/3`); `hypergeometric` direct path (`random_interval` integer "
        "draws); no-draw degenerate cases; `binomial p=1` deterministic value "
        "and per-sample draw count.",
        "- **libm/floating-threshold dependent (same-platform exact)**: "
        "`binomial` inversion (`exp`/`log1p`) and BTPE (`sqrt`, `log`, exact "
        "step52 logs); `poisson` mult (`exp`) and PTRS (`sqrt`/`log`/`loggam`); "
        "`geometric` inversion (`log1p` + Ziggurat tail libm); "
        "`negative_binomial` (gamma/normal/exponential/pow/log); "
        "`hypergeometric` HRUA (`sqrt`/`log`/Stirling log); `logseries` log "
        "branch (`log1p`/`expm1`/`log`). Near-threshold libm differences can "
        "alter retry counts or integer floor, so cross-platform tests should "
        "treat these as same-platform vectors, not bit-exact guarantees.",
        "",
        "## Edge and error contracts",
        "",
        "- `binomial`: scalar invalid p -> `ValueError: p < 0, p > 1 or p is "
        "NaN`; array invalid p -> `... p contains NaNs`; negative n -> "
        "`n < 0`.",
        "- `poisson`: scalar negative/NaN lam -> `lam < 0 or lam is NaN`; "
        "inf/too large -> `lam value too large`. Array negative -> "
        "`lam < 0 or lam contains NaNs`; array NaN/inf -> `lam value too "
        "large` (NumPy checks `<= POISSON_LAM_MAX` first, and NaN fails that "
        "comparison).",
        "- `geometric`: p<=0, p>1 or NaN -> "
        "`p <= 0, p > 1 or p contains NaNs`; p=1 is valid.",
        "- `negative_binomial`: n<=0 -> `n <= 0`; NaN n -> `n must not be "
        "NaN`; p outside (0,1] or NaN -> `p <= 0, p > 1 or p contains NaNs`; "
        "n=1e9,p=1e-10 exceeds `POISSON_LAM_MAX` -> `n too large or p too "
        "small, see Generator.negative_binomial Notes`.",
        "- `hypergeometric`: ngood/nbad >= 1e9 -> `both ngood and nbad must be "
        "less than 1000000000`; ngood+nbad < nsample -> "
        "`ngood + nbad < nsample`; negative args -> `ngood < 0` / `nbad < 0` "
        "/ `nsample < 0`. Scalar validation checks the max and sum before "
        "non-negativity; array validation checks max and sum before "
        "non-negativity constraints too.",
        "- `logseries`: p<0, p>=1 or scalar NaN -> "
        "`p < 0, p >= 1 or p is NaN`; array -> `... p contains NaNs`.",
        "- `error_cases` records exact exception class and message for every "
        "scalar and array contract case above.",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# extended vectors (additional continuous/univariate + multivariate draws)
# ---------------------------------------------------------------------------

EXTENDED_SEEDS = PCG_SEEDS
EXTENDED_BASE_SIZES = [0, 1, 2, 5, 16]


def _ext_json_size(size):
    if isinstance(size, tuple):
        return list(size)
    return size


def _ext_call_size(size):
    if isinstance(size, (list, tuple)):
        return tuple(size)
    return size


def _ext_state_fields(bg: np.random.PCG64) -> dict:
    state = bg.state
    return {
        "final_has_uint32": int(state["has_uint32"]),
        "final_uinteger_hex": (
            f"0x{int(state['uinteger']) & 0xFFFF_FFFF:08x}"
        ),
        "final_state_hex": f"0x{int(state['state']['state']):032x}",
    }


def _ext_univariate_case(
    label: str,
    method: str,
    args: tuple[float, ...],
    size,
    seed: int,
) -> dict:
    bg = np.random.PCG64(seed)
    rng = np.random.Generator(bg)
    out = getattr(rng, method)(*args, size=_ext_call_size(size))
    arr = np.asarray(out)
    if arr.ndim == 0:
        shape = []
        flat = [float(arr)]
    else:
        shape = [int(v) for v in arr.shape]
        flat = [float(v) for v in arr.reshape(-1)]
    return {
        "label": label,
        "seed_u64": int(seed),
        "method": method,
        "args_hex": [_hex_float(v) for v in args],
        "size": _ext_json_size(size),
        "output_shape": shape,
        "values_hex": [_hex_float(v) for v in flat],
        **_ext_state_fields(bg),
    }


def _gen_ext_univariate_section(
    method: str,
    combos: list[tuple[float, ...]],
    seeds: list[int],
    sizes: list,
    extras: list[tuple[tuple[float, ...], object]] | None = None,
) -> list[dict]:
    cases = []
    for combo in combos:
        args = tuple(float(v) for v in combo)
        for seed in seeds:
            for size in sizes:
                label = (
                    f"{method}({args!r}, size={size!r}, seed={seed})"
                )
                cases.append(
                    _ext_univariate_case(label, method, args, size, seed)
                )
    for combo, size in extras or []:
        args = tuple(float(v) for v in combo)
        for seed in seeds:
            label = f"{method}({args!r}, size={size!r}, seed={seed})"
            cases.append(
                _ext_univariate_case(label, method, args, size, seed)
            )
    return cases


def _gen_ext_univariate_sections() -> dict[str, list[dict]]:
    seeds = EXTENDED_SEEDS
    sizes = EXTENDED_BASE_SIZES
    sections: dict[str, list[dict]] = {}

    sections["standard_gamma"] = _gen_ext_univariate_section(
        "standard_gamma",
        [
            (0.0,),
            (1e-4,),
            (0.1,),
            (0.5,),
            (1.0,),
            (1.5,),
            (2.0,),
            (10.0,),
            (100.0,),
        ],
        seeds,
        sizes,
        extras=[((0.5,), None), ((0.5,), 100), ((1.0,), (2, 3))],
    )

    sections["gamma"] = _gen_ext_univariate_section(
        "gamma",
        [
            (shape, scale)
            for shape in (1e-4, 0.1, 0.5, 1.0, 1.5, 2.0, 10.0, 100.0)
            for scale in (1.0, 2.5)
        ],
        seeds,
        sizes,
        extras=[((0.5, 2.5), None), ((0.5, 2.5), 100), ((2.0, 2.5), (2, 3))],
    )

    sections["beta"] = _gen_ext_univariate_section(
        "beta",
        [
            (0.05, 0.05),
            (0.1, 0.5),
            (0.5, 0.5),
            (0.5, 2.0),
            (1.0, 1.0),
            (1.0, 2.0),
            (2.0, 1.0),
            (2.0, 5.0),
            (10.0, 0.5),
            (10.0, 10.0),
            (100.0, 100.0),
            (1e-104, 1e-104),
        ],
        seeds,
        sizes,
        extras=[((0.5, 2.0), None), ((0.5, 2.0), 100), ((2.0, 5.0), (2, 3))],
    )

    sections["chisquare"] = _gen_ext_univariate_section(
        "chisquare",
        [(df,) for df in (0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0)],
        seeds,
        sizes,
        extras=[((2.0,), None), ((2.0,), 100), ((5.0,), (2, 3))],
    )

    sections["f"] = _gen_ext_univariate_section(
        "f",
        [
            (0.5, 0.5),
            (1.0, 1.0),
            (1.0, 5.0),
            (5.0, 1.0),
            (5.0, 10.0),
            (10.0, 10.0),
            (100.0, 100.0),
        ],
        seeds,
        sizes,
        extras=[((5.0, 10.0), None), ((5.0, 10.0), 100), ((2.0, 3.0), (2, 3))],
    )

    sections["standard_t"] = _gen_ext_univariate_section(
        "standard_t",
        [(df,) for df in (0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0)],
        seeds,
        sizes,
        extras=[((5.0,), None), ((5.0,), 100), ((2.0,), (2, 3))],
    )

    sections["lognormal"] = _gen_ext_univariate_section(
        "lognormal",
        [
            (mean, sigma)
            for mean in (-1.0, 0.0, 2.0)
            for sigma in (0.0, 0.5, 1.0, 2.0)
        ],
        seeds,
        sizes,
        extras=[((0.0, 1.0), None), ((0.0, 1.0), 100), ((1.0, 0.5), (2, 3))],
    )

    sections["logistic"] = _gen_ext_univariate_section(
        "logistic",
        [
            (loc, scale)
            for loc in (-2.0, 0.0, 1.0)
            for scale in (0.0, 0.5, 1.0, 2.0)
        ],
        seeds,
        sizes,
        extras=[((0.0, 1.0), None), ((0.0, 1.0), 100), ((1.0, 0.5), (2, 3))],
    )

    sections["weibull"] = _gen_ext_univariate_section(
        "weibull",
        [(a,) for a in (0.0, 0.5, 1.0, 2.0, 5.0)],
        seeds,
        sizes,
        extras=[((2.0,), None), ((2.0,), 100), ((1.5,), (2, 3))],
    )

    sections["pareto"] = _gen_ext_univariate_section(
        "pareto",
        [(a,) for a in (0.5, 1.0, 2.0, 5.0)],
        seeds,
        sizes,
        extras=[((2.0,), None), ((2.0,), 100), ((1.5,), (2, 3))],
    )

    sections["rayleigh"] = _gen_ext_univariate_section(
        "rayleigh",
        [(scale,) for scale in (0.0, 0.5, 1.0, 2.0)],
        seeds,
        sizes,
        extras=[((1.0,), None), ((1.0,), 100), ((2.0,), (2, 3))],
    )

    sections["laplace"] = _gen_ext_univariate_section(
        "laplace",
        [
            (loc, scale)
            for loc in (-2.0, 0.0, 1.0)
            for scale in (0.0, 0.5, 1.0, 2.0)
        ],
        seeds,
        sizes,
        extras=[((0.0, 1.0), None), ((0.0, 1.0), 100), ((1.0, 0.5), (2, 3))],
    )

    sections["triangular"] = _gen_ext_univariate_section(
        "triangular",
        [
            (0.0, 0.5, 1.0),
            (0.0, 0.0, 1.0),
            (0.0, 1.0, 1.0),
            (-1.0, 0.0, 2.0),
            (2.0, 3.0, 10.0),
            (0.5, 0.5, 1.0),
            (0.0, 0.2, 1.0),
        ],
        seeds,
        sizes,
        extras=[
            ((0.0, 0.5, 1.0), None),
            ((0.0, 0.5, 1.0), 100),
            ((-1.0, 0.0, 2.0), (2, 3)),
        ],
    )

    return sections


def _ext_multinomial_case(
    label: str, n: int, pvals: list[float], size, seed: int
) -> dict:
    bg = np.random.PCG64(seed)
    rng = np.random.Generator(bg)
    out = rng.multinomial(
        int(n), np.array(pvals, dtype=np.float64), size=_ext_call_size(size)
    )
    arr = np.asarray(out)
    return {
        "label": label,
        "seed_u64": int(seed),
        "method": "multinomial",
        "n": int(n),
        "pvals_hex": [_hex_float(v) for v in pvals],
        "size": _ext_json_size(size),
        "output_shape": [int(v) for v in arr.shape],
        "values": [int(v) for v in arr.reshape(-1)],
        **_ext_state_fields(bg),
    }


def _gen_ext_multinomial_section() -> list[dict]:
    seeds = EXTENDED_SEEDS
    sizes = EXTENDED_BASE_SIZES
    combos = [
        (0, [0.2, 0.8]),
        (1, [0.5, 0.5]),
        (5, [0.1, 0.2, 0.7]),
        (10, [0.25, 0.25, 0.25, 0.25]),
        (100, [0.05, 0.15, 0.5, 0.3]),
        (10, [0.0, 1.0, 0.0]),
        (10, [1.0, 0.0]),
        (20, [0.5]),
    ]
    cases = []
    for n, pvals in combos:
        for seed in seeds:
            for size in sizes:
                label = (
                    f"multinomial({n}, {pvals!r}, size={size!r}, seed={seed})"
                )
                cases.append(
                    _ext_multinomial_case(label, n, pvals, size, seed)
                )
            for size in (None, (2, 3)):
                label = (
                    f"multinomial({n}, {pvals!r}, size={size!r}, seed={seed})"
                )
                cases.append(
                    _ext_multinomial_case(label, n, pvals, size, seed)
                )
    for size in (100,):
        n, pvals = 100, [0.05, 0.15, 0.5, 0.3]
        for seed in seeds:
            label = f"multinomial({n}, {pvals!r}, size={size!r}, seed={seed})"
            cases.append(_ext_multinomial_case(label, n, pvals, size, seed))
    return cases


def _ext_dirichlet_case(
    label: str, alpha: list[float], size, seed: int
) -> dict:
    bg = np.random.PCG64(seed)
    rng = np.random.Generator(bg)
    out = rng.dirichlet(
        np.array(alpha, dtype=np.float64), size=_ext_call_size(size)
    )
    arr = np.asarray(out)
    return {
        "label": label,
        "seed_u64": int(seed),
        "method": "dirichlet",
        "alpha_hex": [_hex_float(v) for v in alpha],
        "size": _ext_json_size(size),
        "output_shape": [int(v) for v in arr.shape],
        "values_hex": [_hex_float(float(v)) for v in arr.reshape(-1)],
        **_ext_state_fields(bg),
    }


def _gen_ext_dirichlet_section() -> list[dict]:
    seeds = EXTENDED_SEEDS
    sizes = EXTENDED_BASE_SIZES
    alphas = [
        [1.0, 1.0],
        [0.5, 0.5],
        [0.05, 0.05],
        [0.02, 0.05, 0.03],
        [1.0, 2.0, 3.0],
        [10.0, 5.0, 3.0],
        [0.5, 2.5, 5.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0],
        [1e-3, 1e-2, 0.05],
    ]
    cases = []
    for alpha in alphas:
        for seed in seeds:
            for size in sizes:
                label = f"dirichlet({alpha!r}, size={size!r}, seed={seed})"
                cases.append(_ext_dirichlet_case(label, alpha, size, seed))
            for size in (None, (2, 3)):
                label = f"dirichlet({alpha!r}, size={size!r}, seed={seed})"
                cases.append(_ext_dirichlet_case(label, alpha, size, seed))
    for size in (100,):
        alpha = [1.0, 2.0, 3.0]
        for seed in seeds:
            label = f"dirichlet({alpha!r}, size={size!r}, seed={seed})"
            cases.append(_ext_dirichlet_case(label, alpha, size, seed))
    return cases


def _ext_mvn_case(
    label: str,
    mean: list[float],
    cov: list[list[float]],
    size,
    method: str,
    seed: int,
) -> dict:
    bg = np.random.PCG64(seed)
    rng = np.random.Generator(bg)
    cov_arr = np.array(cov, dtype=np.float64)
    out = rng.multivariate_normal(
        np.array(mean, dtype=np.float64),
        cov_arr,
        size=_ext_call_size(size),
        method=method,
    )
    arr = np.asarray(out)
    n = len(mean)
    return {
        "label": label,
        "seed_u64": int(seed),
        "method": "multivariate_normal",
        "factor_method": method,
        "mean_hex": [_hex_float(v) for v in mean],
        "cov_shape": [n, n],
        "cov_hex": [_hex_float(float(v)) for v in cov_arr.reshape(-1)],
        "size": _ext_json_size(size),
        "output_shape": [int(v) for v in arr.shape],
        "values_hex": [_hex_float(float(v)) for v in arr.reshape(-1)],
        **_ext_state_fields(bg),
    }


def _gen_ext_mvn_section() -> list[dict]:
    seeds = EXTENDED_SEEDS
    sizes = [None, 0, 1, 2, 5, 16, (2, 3)]
    combos = [
        ([0.0, 0.0], [[1.0, 0.0], [0.0, 1.0]]),
        ([0.0, 1.0], [[1.0, 0.5], [0.5, 2.0]]),
        (
            [1.0, -1.0, 0.5],
            [
                [2.0, 0.3, -0.2],
                [0.3, 1.0, 0.1],
                [-0.2, 0.1, 0.5],
            ],
        ),
        ([0.0, 0.0], [[4.0, 0.0], [0.0, 0.25]]),
        ([0.0, 0.0], [[1.0, 0.0], [0.0, 0.0]]),
        ([0.0, 0.0], [[0.0, 0.0], [0.0, 0.0]]),
        ([2.0, 3.0], [[2.0, -1.0], [-1.0, 1.0]]),
    ]
    cases = []
    for mean, cov in combos:
        for seed in seeds:
            for size in sizes:
                label = (
                    f"multivariate_normal({mean!r}, {cov!r}, "
                    f"size={size!r}, method='svd', seed={seed})"
                )
                cases.append(
                    _ext_mvn_case(label, mean, cov, size, "svd", seed)
                )
    method_combos = [
        ([0.0, 1.0], [[1.0, 0.5], [0.5, 2.0]]),
        ([0.0, 0.0], [[4.0, 0.0], [0.0, 0.25]]),
        ([2.0, 3.0], [[2.0, -1.0], [-1.0, 1.0]]),
    ]
    for method in ("eigh", "cholesky"):
        for mean, cov in method_combos:
            for seed in seeds:
                for size in (None, 0, 2, 5, (2, 3)):
                    label = (
                        f"multivariate_normal({mean!r}, {cov!r}, "
                        f"size={size!r}, method={method!r}, seed={seed})"
                    )
                    cases.append(
                        _ext_mvn_case(label, mean, cov, size, method, seed)
                    )
    return cases


def _ext_univ_error_spec(label, method, args, size=None):
    return {
        "label": label,
        "kind": "univariate",
        "method": method,
        "args_hex": [_hex_float(v) for v in args],
        "size": _ext_json_size(size),
    }


def _ext_extended_error_specs() -> list[dict]:
    specs = [
        _ext_univ_error_spec("gamma_shape_negative", "gamma", (-1.0, 1.0)),
        _ext_univ_error_spec(
            "gamma_shape_negative_zero", "gamma", (-0.0, 1.0)
        ),
        _ext_univ_error_spec(
            "gamma_shape_neg_inf", "gamma", (float("-inf"), 1.0)
        ),
        _ext_univ_error_spec("gamma_scale_negative", "gamma", (2.0, -1.0)),
        _ext_univ_error_spec(
            "gamma_scale_negative_zero", "gamma", (2.0, -0.0)
        ),
        _ext_univ_error_spec(
            "gamma_negative_size", "gamma", (2.0, 1.0), -1
        ),
        _ext_univ_error_spec(
            "standard_gamma_shape_negative", "standard_gamma", (-1.0,)
        ),
        _ext_univ_error_spec(
            "standard_gamma_shape_negative_zero",
            "standard_gamma",
            (-0.0,),
        ),
        _ext_univ_error_spec("beta_a_zero", "beta", (0.0, 1.0)),
        _ext_univ_error_spec("beta_a_negative", "beta", (-1.0, 1.0)),
        _ext_univ_error_spec("beta_b_zero", "beta", (1.0, 0.0)),
        _ext_univ_error_spec("beta_b_negative", "beta", (1.0, -1.0)),
        _ext_univ_error_spec("beta_both_zero", "beta", (0.0, 0.0)),
        _ext_univ_error_spec("chisquare_df_zero", "chisquare", (0.0,)),
        _ext_univ_error_spec("chisquare_df_negative", "chisquare", (-1.0,)),
        _ext_univ_error_spec(
            "chisquare_df_negative_zero", "chisquare", (-0.0,)
        ),
        _ext_univ_error_spec("f_dfnum_zero", "f", (0.0, 1.0)),
        _ext_univ_error_spec("f_dfnum_negative", "f", (-1.0, 1.0)),
        _ext_univ_error_spec("f_dfden_zero", "f", (1.0, 0.0)),
        _ext_univ_error_spec("f_dfden_negative", "f", (1.0, -1.0)),
        _ext_univ_error_spec("f_both_zero", "f", (0.0, 0.0)),
        _ext_univ_error_spec("standard_t_df_zero", "standard_t", (0.0,)),
        _ext_univ_error_spec(
            "standard_t_df_negative", "standard_t", (-1.0,)
        ),
        _ext_univ_error_spec(
            "standard_t_df_negative_zero", "standard_t", (-0.0,)
        ),
        _ext_univ_error_spec(
            "lognormal_sigma_negative", "lognormal", (0.0, -1.0)
        ),
        _ext_univ_error_spec(
            "lognormal_sigma_negative_zero", "lognormal", (0.0, -0.0)
        ),
        _ext_univ_error_spec(
            "logistic_scale_negative", "logistic", (0.0, -1.0)
        ),
        _ext_univ_error_spec(
            "logistic_scale_negative_zero", "logistic", (0.0, -0.0)
        ),
        _ext_univ_error_spec("weibull_a_negative", "weibull", (-1.0,)),
        _ext_univ_error_spec(
            "weibull_a_negative_zero", "weibull", (-0.0,)
        ),
        _ext_univ_error_spec("pareto_a_zero", "pareto", (0.0,)),
        _ext_univ_error_spec("pareto_a_negative", "pareto", (-1.0,)),
        _ext_univ_error_spec(
            "pareto_a_negative_zero", "pareto", (-0.0,)
        ),
        _ext_univ_error_spec("rayleigh_scale_negative", "rayleigh", (-1.0,)),
        _ext_univ_error_spec(
            "rayleigh_scale_negative_zero", "rayleigh", (-0.0,)
        ),
        _ext_univ_error_spec(
            "laplace_scale_negative", "laplace", (0.0, -1.0)
        ),
        _ext_univ_error_spec(
            "laplace_scale_negative_zero", "laplace", (0.0, -0.0)
        ),
        _ext_univ_error_spec(
            "triangular_left_eq_right", "triangular", (1.0, 1.0, 1.0)
        ),
        _ext_univ_error_spec(
            "triangular_mode_gt_right", "triangular", (0.0, 1.5, 1.0)
        ),
        _ext_univ_error_spec(
            "triangular_left_gt_mode", "triangular", (1.0, 0.5, 1.0)
        ),
        {
            "label": "multinomial_n_negative",
            "kind": "multinomial",
            "n": -1,
            "pvals_hex": [_hex_float(0.5), _hex_float(0.5)],
            "size": None,
        },
        {
            "label": "multinomial_pvals_negative",
            "kind": "multinomial",
            "n": 10,
            "pvals_hex": [_hex_float(-0.1), _hex_float(1.1)],
            "size": None,
        },
        {
            "label": "multinomial_pvals_gt_one",
            "kind": "multinomial",
            "n": 10,
            "pvals_hex": [_hex_float(1.5), _hex_float(-0.5)],
            "size": None,
        },
        {
            "label": "multinomial_pvals_nan",
            "kind": "multinomial",
            "n": 10,
            "pvals_hex": ["nan", _hex_float(1.0)],
            "size": None,
        },
        {
            "label": "multinomial_pvals_inf",
            "kind": "multinomial",
            "n": 10,
            "pvals_hex": ["inf", _hex_float(0.0)],
            "size": None,
        },
        {
            "label": "multinomial_pvals_empty",
            "kind": "multinomial",
            "n": 10,
            "pvals_hex": [],
            "size": None,
        },
        {
            "label": "multinomial_pvals_scalar",
            "kind": "multinomial",
            "n": 10,
            "pvals_scalar_hex": _hex_float(0.5),
            "size": None,
        },
        {
            "label": "multinomial_pvals_sum_gt_one",
            "kind": "multinomial",
            "n": 10,
            "pvals_hex": [
                _hex_float(0.6),
                _hex_float(0.6),
                _hex_float(0.1),
            ],
            "size": None,
        },
        {
            "label": "multinomial_negative_size",
            "kind": "multinomial",
            "n": 10,
            "pvals_hex": [_hex_float(0.5), _hex_float(0.5)],
            "size": -1,
        },
        {
            "label": "dirichlet_alpha_negative",
            "kind": "dirichlet",
            "alpha_hex": [_hex_float(-1.0), _hex_float(1.0)],
            "size": None,
        },
        {
            "label": "dirichlet_alpha_2d",
            "kind": "dirichlet",
            "alpha_2d_hex": [
                [_hex_float(1.0), _hex_float(2.0)],
                [_hex_float(3.0), _hex_float(4.0)],
            ],
            "size": None,
        },
        {
            "label": "dirichlet_alpha_scalar",
            "kind": "dirichlet",
            "alpha_scalar_hex": _hex_float(1.0),
            "size": None,
        },
        {
            "label": "mvn_mean_cov_length_mismatch",
            "kind": "mvn",
            "mean_hex": [
                _hex_float(0.0),
                _hex_float(1.0),
                _hex_float(2.0),
            ],
            "cov_shape": [2, 2],
            "cov_hex": [
                _hex_float(1.0),
                _hex_float(0.0),
                _hex_float(0.0),
                _hex_float(1.0),
            ],
            "size": None,
            "method": "svd",
            "check_valid": "warn",
        },
        {
            "label": "mvn_cov_not_2d_square",
            "kind": "mvn",
            "mean_hex": [_hex_float(0.0), _hex_float(1.0)],
            "cov_shape": [1, 2],
            "cov_hex": [_hex_float(1.0), _hex_float(0.0)],
            "size": None,
            "method": "svd",
            "check_valid": "warn",
        },
        {
            "label": "mvn_mean_0d",
            "kind": "mvn",
            "mean_0d_hex": _hex_float(0.0),
            "cov_shape": [1, 1],
            "cov_hex": [_hex_float(1.0)],
            "size": None,
            "method": "svd",
            "check_valid": "warn",
        },
        {
            "label": "mvn_invalid_method",
            "kind": "mvn",
            "mean_hex": [_hex_float(0.0), _hex_float(1.0)],
            "cov_shape": [2, 2],
            "cov_hex": [
                _hex_float(1.0),
                _hex_float(0.5),
                _hex_float(0.5),
                _hex_float(2.0),
            ],
            "size": None,
            "method": "bad",
            "check_valid": "warn",
        },
        {
            "label": "mvn_not_psd_raise",
            "kind": "mvn",
            "mean_hex": [_hex_float(0.0), _hex_float(1.0)],
            "cov_shape": [2, 2],
            "cov_hex": [
                _hex_float(1.0),
                _hex_float(3.0),
                _hex_float(2.0),
                _hex_float(1.0),
            ],
            "size": None,
            "method": "svd",
            "check_valid": "raise",
        },
        {
            "label": "mvn_nonfinite_cov_svd",
            "kind": "mvn",
            "mean_hex": [_hex_float(0.0), _hex_float(1.0)],
            "cov_shape": [2, 2],
            "cov_hex": [
                "nan",
                _hex_float(0.0),
                _hex_float(0.0),
                _hex_float(1.0),
            ],
            "size": None,
            "method": "svd",
            "check_valid": "warn",
        },
        {
            "label": "mvn_cholesky_not_pd",
            "kind": "mvn",
            "mean_hex": [_hex_float(0.0), _hex_float(1.0)],
            "cov_shape": [2, 2],
            "cov_hex": [
                _hex_float(1.0),
                _hex_float(2.0),
                _hex_float(2.0),
                _hex_float(1.0),
            ],
            "size": None,
            "method": "cholesky",
            "check_valid": "warn",
        },
        {
            "label": "mvn_negative_size",
            "kind": "mvn",
            "mean_hex": [_hex_float(0.0), _hex_float(1.0)],
            "cov_shape": [2, 2],
            "cov_hex": [
                _hex_float(1.0),
                _hex_float(0.0),
                _hex_float(0.0),
                _hex_float(1.0),
            ],
            "size": -1,
            "method": "svd",
            "check_valid": "warn",
        },
    ]
    return specs


def _ext_error_call(rng: np.random.Generator, spec: dict) -> None:
    kind = spec["kind"]
    size = _ext_call_size(spec.get("size"))
    if kind == "univariate":
        args = [_from_hex_float(v) for v in spec["args_hex"]]
        getattr(rng, spec["method"])(*args, size=size)
    elif kind == "multinomial":
        if "pvals_scalar_hex" in spec:
            pvals = _from_hex_float(spec["pvals_scalar_hex"])
        else:
            pvals = np.array(
                [_from_hex_float(v) for v in spec["pvals_hex"]],
                dtype=np.float64,
            )
        rng.multinomial(spec["n"], pvals, size=size)
    elif kind == "dirichlet":
        if "alpha_scalar_hex" in spec:
            alpha = _from_hex_float(spec["alpha_scalar_hex"])
        elif "alpha_2d_hex" in spec:
            alpha = np.array(
                [
                    [_from_hex_float(v) for v in row]
                    for row in spec["alpha_2d_hex"]
                ],
                dtype=np.float64,
            )
        else:
            alpha = np.array(
                [_from_hex_float(v) for v in spec["alpha_hex"]],
                dtype=np.float64,
            )
        rng.dirichlet(alpha, size=size)
    elif kind == "mvn":
        if "mean_0d_hex" in spec:
            mean = np.array(
                _from_hex_float(spec["mean_0d_hex"]), dtype=np.float64
            )
        else:
            mean = np.array(
                [_from_hex_float(v) for v in spec["mean_hex"]],
                dtype=np.float64,
            )
        rows, cols = spec["cov_shape"]
        flat = [_from_hex_float(v) for v in spec["cov_hex"]]
        cov = np.array(flat, dtype=np.float64).reshape(rows, cols)
        rng.multivariate_normal(
            mean,
            cov,
            size=size,
            check_valid=spec["check_valid"],
            method=spec["method"],
        )
    else:
        raise AssertionError(f"unknown kind {kind!r}")


def _validate_extended_error_specs() -> list[dict]:
    validated = []
    import warnings

    for spec in _ext_extended_error_specs():
        rng = np.random.Generator(np.random.PCG64(0))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _ext_error_call(rng, spec)
        except Exception as exc:  # noqa: BLE001 - record exact NumPy error
            entry = dict(spec)
            entry["expected_exception"] = type(exc).__name__
            entry["expected_message"] = str(exc)
            validated.append(entry)
        else:
            raise AssertionError(
                f"expected error for {spec['label']!r}, but call succeeded"
            )
    return validated


def gen_extended_vectors() -> tuple[dict, dict]:
    if np.random.default_rng(42).bit_generator.__class__ is not np.random.PCG64:
        raise AssertionError("default_rng no longer uses PCG64")
    for seed in EXTENDED_SEEDS:
        if (
            np.random.default_rng(seed).bit_generator.state
            != np.random.PCG64(seed).state
        ):
            raise AssertionError(
                f"default_rng({seed}) state differs from Generator(PCG64({seed}))"
            )

    univariate = _gen_ext_univariate_sections()
    sections = {
        **univariate,
        "multinomial": _gen_ext_multinomial_section(),
        "dirichlet": _gen_ext_dirichlet_section(),
        "multivariate_normal": _gen_ext_mvn_section(),
    }
    error_cases = _validate_extended_error_specs()

    coverage = {}
    for name, cases in sections.items():
        values = 0
        for case in cases:
            if "values_hex" in case:
                values += len(case["values_hex"])
            else:
                values += len(case["values"])
        coverage[name] = {"cases": len(cases), "values": values}

    api_contract_notes = {
        "generator": (
            "All vectors use np.random.Generator(np.random.PCG64(seed)); "
            "default_rng(seed) is verified to produce identical PCG64 state "
            "for seeds 0, 1, 42, 1234 and matches pcg64.json."
        ),
        "encoding": (
            "Univariate and multivariate float outputs and float parameters "
            "are exact Python float.hex() strings (plus 'nan', 'inf', '-inf'); "
            "multinomial outputs are exact JSON integers. Every record stores "
            "output_shape (C-order flattened values), final PCG64 "
            "has_uint32/uinteger cache fields, and the final 128-bit "
            "PCG64 state.state as hex."
        ),
        "sizes": (
            "Univariate sections cover sizes 0, 1, 2, 5, 16 across seeds; "
            "each also includes representative scalar (size=None), size=100, "
            "and tuple-size (2,3) cases. Multivariate sections cover "
            "size=None, 0, 1, 2, 5, 16, and tuple size (2,3), recording the "
            "NumPy output shape (size + (k,) for multinomial/dirichlet, "
            "size + (N,) for multivariate_normal; size=None drops the size "
            "axis and returns (k,) or (N,))."
        ),
        "algorithms": {
            "standard_gamma": (
                "random_standard_gamma (distributions.c): shape==1 -> "
                "standard_exponential (Ziggurat); shape==0 -> 0.0 without "
                "drawing; shape<1 -> Johnk/boost rejection loop drawing U and "
                "standard_exponential with pow/log; shape>1 -> Marsaglia-Tsang "
                "using standard_normal, sqrt, pow/cube, next_double and log."
            ),
            "gamma": (
                "scale * random_standard_gamma(shape). shape==0 consumes no "
                "draws; scale==0 still draws standard_gamma then multiplies by "
                "0. Negative shape/scale (including -0.0) rejected; NaN/inf "
                "parameters are accepted and propagate (nonfinite branches "
                "still consume draws)."
            ),
            "beta": (
                "random_beta (distributions.c). When a<=1 and b<=1: if both "
                "are < 3e-103 uses one next_double and returns (a+b)*U < a "
                "(0/1); otherwise Johnk's algorithm draws two next_doubles, "
                "X=pow(U,1/a), Y=pow(V,1/b), rejects until X+Y<=1 and U+V>0, "
                "then returns X/(X+Y), with log/exp fallback if X or Y "
                "underflows. Otherwise draws standard_gamma(a) and "
                "standard_gamma(b) and returns Ga/(Ga+Gb)."
            ),
            "chisquare": "2.0 * random_standard_gamma(df/2.0).",
            "f": (
                "random_f: subexpr1=random_chisquare(dfnum)*dfden; "
                "subexpr2=random_chisquare(dfden)*dfnum; returns "
                "subexpr1/subexpr2 (two gamma draws; order matters for "
                "stream consumption)."
            ),
            "standard_t": (
                "random_standard_t: draws standard_normal then "
                "standard_gamma(df/2); returns "
                "sqrt(df/2)*num/sqrt(denom)."
            ),
            "lognormal": (
                "exp(random_normal(mean, sigma)) = "
                "exp(mean + sigma*standard_normal). sigma==0 still consumes "
                "standard_normal draws and returns exp(mean)."
            ),
            "logistic": (
                "random_logistic: draws U=next_double; if U>0 returns "
                "loc + scale*log(U/(1-U)); U==0 recurses to draw again. "
                "scale==0 still consumes next_double and returns loc."
            ),
            "weibull": (
                "random_weibull: a==0 returns 0.0 without drawing; otherwise "
                "pow(random_standard_exponential, 1/a) (Ziggurat exponential)."
            ),
            "pareto": (
                "random_pareto (Pareto II/Lomax): "
                "expm1(random_standard_exponential / a)."
            ),
            "rayleigh": (
                "random_rayleigh: scale * sqrt(2*random_standard_exponential) "
                "(Ziggurat exponential)."
            ),
            "laplace": (
                "random_laplace: U=next_double; if U>=0.5 returns "
                "loc - scale*log(2-U-U); else if U>0 returns "
                "loc + scale*log(U+U); U==0 recurses."
            ),
            "triangular": (
                "random_triangular: base=right-left, leftbase=mode-left, "
                "ratio=leftbase/base, leftprod=leftbase*base, "
                "rightprod=(right-mode)*base; U=next_double; if U<=ratio "
                "left+sqrt(U*leftprod) else right-sqrt((1-U)*rightprod)."
            ),
            "multinomial": (
                "random_multinomial (distributions.c): sequential binomial "
                "splitting over categories j=0..d-2 with probability "
                "pvals[j]/remaining_p and remaining total dn, stopping if "
                "dn<=0; last category receives leftover dn. Each binomial "
                "uses random_binomial (inversion when p*n<=30 else BTPE, with "
                "the n->n-result complement when p>0.5). pvals last element "
                "is assumed to be remaining probability; sum(pvals[:-1]) must "
                "be <= 1 + 1e-12, not necessarily equal to 1."
            ),
            "dirichlet": (
                "Python/Cython dirichlet: alpha cast to C-contiguous float64 "
                "1-D, alpha<0 rejected (alpha==0 and NaN allowed). If k>0 and "
                "alpha.max()<0.1 uses stick-breaking with k-1 random_beta "
                "draws (alpha[j], suffix-sum alpha[j+1:]), breaking early if "
                "the remaining suffix sum is 0; all-zero alpha returns zeros "
                "without drawing. Otherwise draws one random_standard_gamma "
                "per component and normalizes by the sum."
            ),
            "multivariate_normal": (
                "Python/Cython multivariate_normal: draws standard_normal "
                "with shape=size+(N,) (C order), reshapes to (-1,N), casts "
                "cov to float64, factors cov (method='svd' default: "
                "u*sqrt(s) from np.linalg.svd; 'eigh': u*sqrt(abs(s)) from "
                "np.linalg.eigh; 'cholesky': lower Cholesky factor), then "
                "computes mean + x @ factor.T and reshapes to size+(N,). "
                "size=None yields (N,). size=0 draws no normals. "
                "check_valid='warn' default validates PSD via allclose / "
                "eigenvalue tolerance; method='cholesky' bypasses check_valid "
                "and raises LinAlgError if not positive definite."
            ),
        },
        "exactness": {
            "arithmetic_exact_stream": (
                "RNG stream consumption is deterministic for each branch and "
                "captured by final_state_hex. Pure arithmetic branches "
                "(standard_gamma shape==0; weibull a==0; gamma scale "
                "multiply; rayleigh scale multiply; multivariate_normal "
                "standard_normal stream placement) have exact integer stream "
                "consumption, but most output values depend on libm or LAPACK "
                "as noted below."
            ),
            "libm_dependent": (
                "standard_gamma/gamma/chisquare/f/standard_t/beta/"
                "lognormal/logistic/weibull/pareto/rayleigh/laplace/"
                "triangular and the gamma/beta paths in dirichlet call libm "
                "functions (exp, log, log1p, expm1, pow, sqrt) and/or "
                "Ziggurat standard_normal/standard_exponential fallback "
                "log1p/exp. Across platforms/libm versions outputs (and "
                "rarely branch decisions near acceptance thresholds) can "
                "diverge by a few ULP or alter retry counts. Treat these as "
                "same-platform exact vectors with documented ULP tolerance "
                "for cross-platform tests; compare final_state_hex exactly "
                "only on the canonical platform/backend."
            ),
            "fma_caveats": (
                "Expressions like loc + scale*x, left + sqrt(...), "
                "1 - 0.0331*..., mean + x @ factor.T, and binomial BTPE "
                "arithmetic can be contracted to FMA by NumPy's arm64 build, "
                "differing by 1 ULP from separately rounded multiply+add. "
                "Reproduce with FMA or allow a small ULP tolerance."
            ),
            "linalg_dependent": (
                "multivariate_normal outputs depend on NumPy/LAPACK "
                "np.linalg.svd / eigh / cholesky factor values and signs. "
                "SVD/eigh factor sign/order can differ across LAPACK builds "
                "or when singular values are repeated, changing per-coordinate "
                "draws even with identical standard_normal stream; "
                "method='cholesky' is the most stable cross-backend choice. "
                "The stored vectors reproduce exactly with the canonical "
                "NumPy 2.5.5 arm64 LAPACK build; cross-platform tests should "
                "use tolerance or compare the factor-based formula with the "
                "platform's own factorization."
            ),
            "multinomial": (
                "multinomial draws are integer outputs driven by "
                "random_binomial; inversion initializes exp(n*log1p(-p)) and "
                "BTPE uses sqrt/log/log-based acceptance, so branch choices "
                "and retry counts are libm-dependent even though outputs are "
                "integers. Cases n=0, p=0 category, and single-category "
                "p=1 take no-draw or deterministic paths; p=1 first category "
                "consumes draws via inversion. Use same-platform exactness or "
                "tolerance-aware tests."
            ),
        },
        "error_contracts": (
            "error_cases stores exact exception class name and message for "
            "scalar parameter bounds (gamma shape/scale, beta a/b, chisquare/"
            "f/t df, lognormal sigma, logistic/laplace scale, weibull/pareto/"
            "rayleigh parameters, triangular ordering), invalid multinomial "
            "n/pvals/sum/size, invalid dirichlet alpha shape/negative, and "
            "multivariate_normal mean/cov shape, invalid method, non-PSD "
            "check_valid='raise' ValueError, non-finite cov LinAlgError, "
            "cholesky non-PD LinAlgError, and negative size. LAPACK-derived "
            "LinAlgError messages may vary across linear algebra backends."
        ),
    }

    obj = {
        "schema_version": 1,
        "numpy_version": np.__version__,
        "description": (
            "Generator(np.random.PCG64(seed)) extended distribution vectors: "
            "standard_gamma, gamma, beta, chisquare, f, standard_t, "
            "lognormal, logistic, weibull, pareto, rayleigh, laplace, "
            "triangular, multinomial, dirichlet, and multivariate_normal. "
            "Floats are exact Python float.hex() strings; multinomial outputs "
            "are exact JSON integers; every record stores output shape, final "
            "PCG64 32-bit cache fields, and final 128-bit state."
        ),
        "api_contract_notes": api_contract_notes,
        "coverage": coverage,
        "cases": sections,
        "error_cases": error_cases,
    }
    return obj, coverage


def render_extended_summary(obj: dict) -> str:
    lines = [
        "# Extended `Generator` distribution vector coverage",
        "",
        f"Generated by `generate_vectors.py` against NumPy {obj['numpy_version']}.",
        "Source data: `vectors/extended.json` (schema version "
        f"{obj['schema_version']}).",
        "",
        "All cases use `np.random.Generator(np.random.PCG64(seed))` with fresh "
        "seeds `0`, `1`, `42`, `1234`. Float outputs and float parameters are "
        "exact `float.hex()` strings (plus `nan`/`inf`/`-inf`); multinomial "
        "outputs are exact decimal JSON integers. Values are flattened in C "
        "order and accompanied by `output_shape`. Every case records final "
        "`has_uint32` / `uinteger` PCG64 cache fields and the final 128-bit "
        "`state.state` hex.",
        "",
        "| Section | Cases | Output values |",
        "|---|---:|---:|",
    ]
    for name, info in obj["coverage"].items():
        lines.append(f"| `{name}` | {info['cases']} | {info['values']} |")
    lines += [
        f"| `error_cases` | {len(obj['error_cases'])} | — |",
        "",
        "## Coverage",
        "",
        "- Univariate: `standard_gamma`, `gamma`, `beta`, `chisquare`, `f`, "
        "`standard_t`, `lognormal`, `logistic`, `weibull`, `pareto`, "
        "`rayleigh`, `laplace`, and `triangular`. Parameter grids cover "
        "shapes <1, ==1, >1, tiny and large values; scales including 0, 1 "
        "and 2.5; beta tiny-threshold, Johnk (both <=1) and gamma path; "
        "lognormal sigma=0; weibull a=0; rayleigh/laplace/logistic scale=0; "
        "triangular interior, left==mode, mode==right and negative/wide "
        "intervals. Sizes 0, 1, 2, 5, 16 for all parameter combinations plus "
        "representative scalar (size=None), size=100, and tuple size (2,3) "
        "cases.",
        "- `multinomial`: n {0,1,5,10,20,100} and category counts 1..4, "
        "including zero probabilities, p=1, pvals sum <=1 with last category "
        "as remainder, sizes None/0/1/2/5/16/(2,3), and size=100 "
        "representative cases. Output shape is `size + (k,)` (or `(k,)` for "
        "size=None); values sum to n per row.",
        "- `dirichlet`: alpha vectors covering standard gamma path, "
        "`alpha.max()<0.1` stick-breaking beta path, mixed zero/positive "
        "alpha, all-zero alpha (no-draw zeros), single component, and tiny "
        "alphas; sizes None/0/1/2/5/16/(2,3) and size=100. Output shape is "
        "`size + (k,)` (or `(k,)` for size=None); rows sum to 1.",
        "- `multivariate_normal`: 2-D and 3-D means/covariances including "
        "identity, positively/negatively correlated, diagonal, positive "
        "semidefinite singular, and zero covariance; default `method='svd'` "
        "for all plus `eigh` and `cholesky` for three positive-definite "
        "cases; sizes None/0/1/2/5/16/(2,3). Output shape is `size + (N,)` "
        "with `mean` along the last axis and covariance `(N,N)`; size=None "
        "returns `(N,)`, size=0 returns `(0,N)` without consuming draws.",
        "",
        "## Algorithms and exactness (NumPy 2.5.5)",
        "",
        "- `standard_gamma` (`random_standard_gamma`): shape==1 -> "
        "standard_exponential (Ziggurat); shape==0 -> 0.0 with **no draws**; "
        "shape<1 -> Johnk/boost loop with `pow`/`log` and "
        "standard_exponential; shape>1 -> Marsaglia-Tsang with "
        "standard_normal, `sqrt`, cube and `log` acceptance (fast squeeze "
        "`U < 1 - 0.0331*X^4` then log check).",
        "- `gamma`: `scale * random_standard_gamma(shape)`. `scale==0` still "
        "consumes the gamma draws; `shape==0` consumes no draws. Negative "
        "shape/scale (including `-0.0`) rejected; NaN/inf accepted and "
        "propagate (consuming draws on the nonfinite path).",
        "- `beta` (`random_beta`): for `a<=1 && b<=1`, both below "
        "`3e-103` uses one uniform threshold `(a+b)*U < a`; otherwise Johnk's "
        "algorithm draws two uniforms per trial (`pow(U,1/a)`, `pow(V,1/b)`, "
        "accept `X+Y<=1 && U+V>0`, log/exp fallback underflow). For a>1 or "
        "b>1 draws `standard_gamma(a)` then `standard_gamma(b)` and returns "
        "`Ga/(Ga+Gb)`.",
        "- `chisquare`: `2 * standard_gamma(df/2)`. `f`: "
        "`(chisquare(dfnum)*dfden)/(chisquare(dfden)*dfnum)`. `standard_t`: "
        "`sqrt(df/2)*standard_normal/sqrt(standard_gamma(df/2))`.",
        "- `lognormal`: `exp(mean + sigma*standard_normal)` (normal draws "
        "even at sigma=0). `logistic`: `loc + scale*log(U/(1-U))` with "
        "`U==0` retry. `weibull`: `pow(standard_exponential, 1/a)` (a=0 "
        "returns 0 without drawing). `pareto`: "
        "`expm1(standard_exponential/a)`. `rayleigh`: "
        "`scale*sqrt(2*standard_exponential)`. `laplace`: uses one uniform "
        "and `log(2-2U)` / `log(2U)` with `U==0` retry. `triangular`: "
        "inverse-CDF with `sqrt(U*leftprod)` / `sqrt((1-U)*rightprod)`.",
        "- `multinomial` (`random_multinomial`): sequential "
        "`random_binomial(pvals[j]/remaining_p, dn)` for j=0..d-2 with early "
        "stop when `dn<=0`; final category receives remainder. Binomial uses "
        "inversion for p*n<=30 and BTPE otherwise, with complement p>0.5. "
        "`sum(pvals[:-1]) <= 1 + 1e-12` is validated; last element is "
        "implicit remainder.",
        "- `dirichlet`: if `k>0 && alpha.max()<0.1` uses stick-breaking with "
        "`random_beta(alpha[j], suffix_sum[j+1])` (early break on zero "
        "suffix; all-zero alpha returns zeros without drawing). Otherwise "
        "draws `standard_gamma(alpha[j])` per component and divides by the "
        "sum. Output shape `size + (k,)`.",
        "- `multivariate_normal`: draws `standard_normal(size + (N,))`, "
        "reshapes to `(-1,N)`, factors `cov` via `np.linalg.svd` (`u*"
        "sqrt(s)`), `eigh` (`u*sqrt(abs(s))`), or `cholesky` (lower factor), "
        "then computes `mean + x @ factor.T` and reshapes to `size + (N,)`.",
        "",
        "### Exactness and tolerance caveats",
        "",
        "- **Same-platform exact, libm-dependent**: gamma-family, beta, "
        "chisquare, f, t, lognormal, logistic, weibull, pareto, rayleigh, "
        "laplace, triangular, dirichlet gamma/beta normalization, and "
        "multinomial integer draws all depend on platform libm "
        "(`exp`/`log`/`log1p`/`expm1`/`pow`/`sqrt`) and Ziggurat "
        "fallback math. Outputs may drift by a few ULP across libm versions "
        "and rare near-threshold draws can change acceptance/retry counts "
        "(and therefore streams). Treat vectors as canonical same-platform "
        "references with documented ULP tolerance for cross-platform tests.",
        "- **FMA contraction**: NumPy's arm64 build can contract "
        "`loc + scale*x`, `mean + x @ factor.T`, triangular/rayleigh "
        "expressions and binomial acceptance arithmetic into FMA, differing "
        "by 1 ULP from separate multiply+add. Use FMA or a small ULP "
        "tolerance.",
        "- **LAPACK-dependent (`multivariate_normal`)**: SVD/eigh factor "
        "signs/order (especially repeated/zero singular values) and Cholesky "
        "rounding depend on the LAPACK/BLAS build. Stored draws reproduce "
        "exactly with the canonical NumPy 2.5.5 arm64 LAPACK; cross-platform "
        "tests should apply tolerance or recompute the factor with the "
        "platform linalg and compare against the raw standard-normal stream. "
        "`method='cholesky'` is the most portable exact-factor choice.",
        "- **Stream/state exactness**: final `state.state` and cache fields "
        "are exact for each branch on the canonical backend; when libm/FMA "
        "differences alter a rejection decision they can diverge. "
        "Deterministic no-draw cases (`standard_gamma(0)`, `weibull(0)`, "
        "zero-size arrays, all-zero dirichlet in stick-breaking path) have "
        "exact stream preservation.",
        "",
        "## Error contracts",
        "",
        "- Univariate bounds: `gamma` shape/scale < 0 (including `-0.0`) -> "
        "`ValueError: shape < 0` / `scale < 0`; `standard_gamma` shape < 0 -> "
        "`shape < 0`; `beta` a/b <= 0 -> `a <= 0` / `b <= 0`; `chisquare` "
        "df <= 0 -> `df <= 0`; `f` -> `dfnum <= 0` / `dfden <= 0`; "
        "`standard_t` `df <= 0`; `lognormal` `sigma < 0`; "
        "`logistic`/`laplace`/`rayleigh` `scale < 0`; `weibull` `a < 0` "
        "(a=0 valid); `pareto` `a <= 0`; `triangular` `left == right`, "
        "`mode > right`, `left > mode`.",
        "- Multinomial: `n < 0`; pvals outside [0,1]/NaN -> `pvals < 0, "
        "pvals > 1 or pvals contains NaNs`; empty/last dim 0 -> `pvals must "
        "have at least 1 dimension and the last dimension of pvals must be "
        "greater than 0`; `sum(pvals[:-1]) > 1.0`; negative size.",
        "- Dirichlet: `alpha < 0`; 2-D alpha rejected by 1-D C-contiguous "
        "conversion; scalar alpha -> `TypeError: len() of unsized object`.",
        "- Multivariate normal: `mean and cov must have same length`; "
        "`cov must be 2 dimensional and square`; `mean must be 1 dimensional`; "
        "invalid method -> `method must be one of {'eigh', 'svd', "
        "'cholesky'}`; non-PSD with `check_valid='raise'` -> `covariance is "
        "not symmetric positive-semidefinite.`; non-finite cov SVD -> "
        "`LinAlgError: SVD did not converge`; non-PD Cholesky -> `LinAlgError` "
        "(LAPACK message).",
        "- `error_cases` records exact exception class and message for every "
        "contract case above.",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Bit-generator family vectors (MT19937, Philox, SFC64, PCG64DXSM, PCG64)
# ---------------------------------------------------------------------------

BITGEN_NAMES = ["MT19937", "Philox", "SFC64", "PCG64DXSM", "PCG64"]
BITGEN_SEEDS = [0, 1, 42, 1234]
BITGEN_RAW_COUNT = 8
BITGEN_GENERATOR_SIZES = [0, 1, 2, 3, 5, 7, 16, 100]

# Successful constructor seeding forms recorded with full post-seed state.
BITGEN_SEEDING_FORMS = [
    ("int_0", "int", 0),
    ("int_1", "int", 1),
    ("int_42", "int", 42),
    ("int_2p63_m1", "int", (1 << 63) - 1),
    ("int_2p64_m1", "int", (1 << 64) - 1),
    ("int_2p128_m1", "int", (1 << 128) - 1),
    ("sequence_1_2_3", "sequence", [1, 2, 3]),
    ("seed_sequence_42", "seed_sequence", 42),
]

BITGEN_INTEGER_CONFIGS = [
    {
        "label": "int64_0_100",
        "low": 0,
        "high": 100,
        "dtype": "int64",
        "sizes": [0, 1, 2, 5, 16],
    },
    {
        "label": "int32_neg10_10",
        "low": -10,
        "high": 10,
        "dtype": "int32",
        "sizes": [0, 1, 2, 5, 16],
    },
    {
        "label": "uint64_full_u32",
        "low": 0,
        "high": 1 << 32,
        "dtype": "uint64",
        "sizes": [0, 1, 5, 16],
    },
    {
        "label": "uint64_full_u64",
        "low": 0,
        "high": 1 << 64,
        "dtype": "uint64",
        "sizes": [1, 2, 5, 16],
    },
    {
        "label": "uint8_0_256",
        "low": 0,
        "high": 256,
        "dtype": "uint8",
        "sizes": [0, 1, 5, 16],
    },
    {
        "label": "uint16_0_65536",
        "low": 0,
        "high": 65536,
        "dtype": "uint16",
        "sizes": [1, 5, 16],
    },
]

BITGEN_CACHE_CALL_SPECS = [
    {"label": "raw1", "method": "random_raw", "count": 1},
    {"label": "f32_2", "method": "random_float32", "size": 2},
    {
        "label": "u8_5",
        "method": "integers",
        "low": 0,
        "high": 256,
        "dtype": "uint8",
        "size": 5,
    },
    {"label": "f64_2", "method": "random_float64", "size": 2},
    {
        "label": "u64_u32_3",
        "method": "integers",
        "low": 0,
        "high": 1 << 32,
        "dtype": "uint64",
        "size": 3,
    },
    {"label": "bytes6", "method": "bytes", "length": 6},
    {"label": "raw1_again", "method": "random_raw", "count": 1},
]

BITGEN_ADVANCE_DELTAS = [
    0,
    1,
    7,
    1 << 64,
    (1 << 128) - 1,
    -1,
]


def _bitgen_class(name: str):
    return getattr(np.random, name)


def _bitgen_normalize_state(bg) -> dict:
    """Normalize a NumPy bit-generator `.state` dictionary to JSON fields."""
    raw = bg.state
    name = raw["bit_generator"]
    inner = raw["state"]
    if name == "MT19937":
        return {
            "bit_generator": name,
            "key_u32": [int(x) for x in inner["key"]],
            "pos": int(inner["pos"]),
        }
    if name == "Philox":
        return {
            "bit_generator": name,
            "counter_u64": [int(x) for x in inner["counter"]],
            "key_u64": [int(x) for x in inner["key"]],
            "buffer_u64": [int(x) for x in raw["buffer"]],
            "buffer_pos": int(raw["buffer_pos"]),
            "has_uint32": int(raw["has_uint32"]),
            "uinteger": int(raw["uinteger"]),
        }
    if name == "SFC64":
        return {
            "bit_generator": name,
            "state_u64": [int(x) for x in inner["state"]],
            "has_uint32": int(raw["has_uint32"]),
            "uinteger": int(raw["uinteger"]),
        }
    if name in ("PCG64", "PCG64DXSM"):
        return {
            "bit_generator": name,
            "state_hex": hex32(int(inner["state"])),
            "inc_hex": hex32(int(inner["inc"])),
            "has_uint32": int(raw["has_uint32"]),
            "uinteger": int(raw["uinteger"]),
        }
    raise AssertionError(f"unexpected bit generator {name!r}")


def _bitgen_compact_state(bg) -> dict:
    """Compact final state for high-volume cases.

    MT19937's 624-word key is omitted here (it is unchanged for short draws and
    captured in full in the seeding, raw-stream, state-after-draw, and advance
    sections); all other generator states are small and stored in full.
    """
    state = _bitgen_normalize_state(bg)
    if state["bit_generator"] == "MT19937":
        return {"bit_generator": "MT19937", "pos": state["pos"]}
    return state


def _bitgen_seed_record(name: str, label: str, kind: str, value) -> dict:
    cls = _bitgen_class(name)
    if kind == "int":
        bg = cls(int(value))
    elif kind == "sequence":
        bg = cls(list(value))
    elif kind == "seed_sequence":
        bg = cls(np.random.SeedSequence(int(value)))
    else:
        raise AssertionError(kind)
    rec = {
        "label": f"{name}_{label}",
        "bit_generator": name,
        "input_kind": kind,
    }
    if kind == "int":
        rec["seed_dec"] = str(value)
    elif kind == "sequence":
        rec["sequence"] = [int(x) for x in value]
    else:
        rec["seed_sequence_seed_u64"] = int(value)
    rec["state"] = _bitgen_normalize_state(bg)
    return rec


def _bitgen_construct_from_record(cls, rec: dict):
    kind = rec["input_kind"]
    if kind == "int":
        return cls(int(rec["seed_dec"]))
    if kind == "sequence":
        return cls(list(rec["sequence"]))
    if kind == "seed_sequence":
        return cls(np.random.SeedSequence(int(rec["seed_sequence_seed_u64"])))
    raise AssertionError(kind)


def _bitgen_run_draw_kind(kind: str, bg) -> dict:
    rng = np.random.Generator(bg)
    if kind == "random_raw_3":
        vals = [int(x) for x in bg.random_raw(3)]
        return {
            "output_kind": "raw_hex",
            "raw_width_bits": 32 if bg.__class__.__name__ == "MT19937" else 64,
            "values_hex": [f"0x{v:016x}" for v in vals],
        }
    if kind == "random_float64_5":
        out = rng.random(5, dtype=np.float64)
        return {
            "output_kind": "float_hex",
            "values_hex": _values_hex(out, "float64"),
        }
    if kind == "random_float32_5":
        out = rng.random(5, dtype=np.float32)
        return {
            "output_kind": "float_hex",
            "values_hex": _values_hex(out, "float32"),
        }
    if kind == "integers_int64_5":
        out = rng.integers(0, 100, size=5, dtype=np.int64)
        return {
            "output_kind": "integers",
            "values": [int(x) for x in np.asarray(out).reshape(-1)],
        }
    if kind == "integers_uint64_full_5":
        out = rng.integers(0, 1 << 64, size=5, dtype=np.uint64)
        return {
            "output_kind": "integers",
            "values": [int(x) for x in np.asarray(out).reshape(-1)],
        }
    if kind == "bytes_7":
        data = rng.bytes(7)
        return {"output_kind": "bytes", "hex": data.hex()}
    raise AssertionError(kind)


def _bitgen_run_cache_call(bg, rng, spec: dict) -> dict:
    method = spec["method"]
    if method == "random_raw":
        vals = [int(x) for x in bg.random_raw(spec["count"])]
        return {
            "output_kind": "raw_hex",
            "raw_width_bits": 32 if bg.__class__.__name__ == "MT19937" else 64,
            "values_hex": [f"0x{v:016x}" for v in vals],
        }
    if method == "random_float32":
        out = rng.random(spec["size"], dtype=np.float32)
        return {
            "output_kind": "float_hex",
            "values_hex": _values_hex(out, "float32"),
        }
    if method == "random_float64":
        out = rng.random(spec["size"], dtype=np.float64)
        return {
            "output_kind": "float_hex",
            "values_hex": _values_hex(out, "float64"),
        }
    if method == "integers":
        out = rng.integers(
            spec["low"],
            spec["high"],
            size=spec["size"],
            dtype=getattr(np, spec["dtype"]),
        )
        return {
            "output_kind": "integers",
            "values": [int(x) for x in np.asarray(out).reshape(-1)],
        }
    if method == "bytes":
        return {"output_kind": "bytes", "hex": rng.bytes(spec["length"]).hex()}
    raise AssertionError(method)


def _bitgen_constructor_acceptance() -> dict:
    extra_cases = [
        ("sequence_big", "sequence_big", [1, 1 << 64]),
        ("sequence_empty", "sequence_empty", []),
        ("numpy_uint64_array", "numpy_uint64_array", [1, 2, 3]),
        ("none_os_entropy", "none", None),
    ]
    extra = []
    for label, kind, value in extra_cases:
        accepted = {}
        errors = {}
        for name in BITGEN_NAMES:
            cls = _bitgen_class(name)
            try:
                if kind == "sequence_big":
                    cls([1, 1 << 64])
                elif kind == "sequence_empty":
                    cls([])
                elif kind == "numpy_uint64_array":
                    cls(np.array([1, 2, 3], dtype=np.uint64))
                else:
                    cls(None)
            except Exception as exc:  # noqa: BLE001 - record exact NumPy result
                accepted[name] = False
                errors[name] = {
                    "exception": type(exc).__name__,
                    "message": str(exc),
                }
            else:
                accepted[name] = True
        entry = {"label": label, "kind": kind, "accepted": accepted}
        if errors:
            entry["errors"] = errors
        extra.append(entry)

    error_cases = []
    error_inputs = [
        ("negative_int", -1, "-1"),
        ("float", 1.5, "1.5"),
        ("string", "42", '"42"'),
    ]
    for name in BITGEN_NAMES:
        cls = _bitgen_class(name)
        for label, arg, repr_text in error_inputs:
            try:
                cls(arg)
            except Exception as exc:  # noqa: BLE001 - record exact NumPy error
                error_cases.append(
                    {
                        "label": f"{name}_{label}",
                        "bit_generator": name,
                        "input_label": label,
                        "input_repr": repr_text,
                        "expected_exception": type(exc).__name__,
                        "expected_message": str(exc),
                    }
                )
            else:
                raise AssertionError(
                    f"expected {name}({repr_text}) to fail"
                )
    return {
        "accepted_note": (
            "All five built-in generators accept non-negative Python ints "
            "(arbitrary precision, including 2**128-1), sequences of ints, "
            "SeedSequence objects, uint64 numpy arrays of ints, empty "
            "sequences, and seed=None (OS entropy; non-deterministic, not "
            "vectorized). Negative ints, floats, and strings fail with the "
            "recorded exact errors."
        ),
        "extra_form_acceptance": extra,
        "error_cases": error_cases,
    }


def gen_bitgenerator_vectors() -> tuple[dict, dict]:
    seeding = []
    for name in BITGEN_NAMES:
        for label, kind, value in BITGEN_SEEDING_FORMS:
            seeding.append(_bitgen_seed_record(name, label, kind, value))

    raw_streams = []
    for name in BITGEN_NAMES:
        cls = _bitgen_class(name)
        for seed in BITGEN_SEEDS:
            bg = cls(seed)
            vals = [int(x) for x in bg.random_raw(BITGEN_RAW_COUNT)]
            raw_streams.append(
                {
                    "label": f"{name}_seed{seed}",
                    "bit_generator": name,
                    "seed_u64": seed,
                    "count": BITGEN_RAW_COUNT,
                    "raw_width_bits": 32 if name == "MT19937" else 64,
                    "raw_hex": [f"0x{v:016x}" for v in vals],
                    "final_state": _bitgen_normalize_state(bg),
                }
            )

    state_after_draws = []
    draw_kinds = [
        "random_raw_3",
        "random_float64_5",
        "random_float32_5",
        "integers_int64_5",
        "integers_uint64_full_5",
        "bytes_7",
    ]
    for name in BITGEN_NAMES:
        cls = _bitgen_class(name)
        for seed in [0, 42]:
            for kind in draw_kinds:
                bg = cls(seed)
                payload = _bitgen_run_draw_kind(kind, bg)
                case = {
                    "label": f"{name}_seed{seed}_{kind}",
                    "bit_generator": name,
                    "seed_u64": seed,
                    "draw_kind": kind,
                }
                case.update(payload)
                case["final_state"] = _bitgen_normalize_state(bg)
                state_after_draws.append(case)

    random_float64 = []
    random_float32 = []
    for name in BITGEN_NAMES:
        cls = _bitgen_class(name)
        for seed in BITGEN_SEEDS:
            for size in BITGEN_GENERATOR_SIZES:
                bg = cls(seed)
                rng = np.random.Generator(bg)
                out = rng.random(size=size, dtype=np.float64)
                random_float64.append(
                    {
                        "label": f"{name}_seed{seed}_size{size}",
                        "bit_generator": name,
                        "seed_u64": seed,
                        "size": size,
                        "values_hex": _values_hex(out, "float64"),
                        "final_state": _bitgen_compact_state(bg),
                    }
                )
                bg = cls(seed)
                rng = np.random.Generator(bg)
                out = rng.random(size=size, dtype=np.float32)
                random_float32.append(
                    {
                        "label": f"{name}_seed{seed}_size{size}",
                        "bit_generator": name,
                        "seed_u64": seed,
                        "size": size,
                        "values_hex": _values_hex(out, "float32"),
                        "final_state": _bitgen_compact_state(bg),
                    }
                )
        for seed in (0, 42):
            bg = cls(seed)
            rng = np.random.Generator(bg)
            out = rng.random(size=None, dtype=np.float64)
            random_float64.append(
                {
                    "label": f"{name}_seed{seed}_scalar",
                    "bit_generator": name,
                    "seed_u64": seed,
                    "size": None,
                    "values_hex": _values_hex(out, "float64"),
                    "final_state": _bitgen_compact_state(bg),
                }
            )
            bg = cls(seed)
            rng = np.random.Generator(bg)
            out = rng.random(size=None, dtype=np.float32)
            random_float32.append(
                {
                    "label": f"{name}_seed{seed}_scalar",
                    "bit_generator": name,
                    "seed_u64": seed,
                    "size": None,
                    "values_hex": _values_hex(out, "float32"),
                    "final_state": _bitgen_compact_state(bg),
                }
            )

    integers_cases = []
    for name in BITGEN_NAMES:
        cls = _bitgen_class(name)
        for seed in BITGEN_SEEDS:
            for cfg in BITGEN_INTEGER_CONFIGS:
                for size in cfg["sizes"]:
                    bg = cls(seed)
                    rng = np.random.Generator(bg)
                    out = rng.integers(
                        cfg["low"],
                        cfg["high"],
                        size=size,
                        dtype=getattr(np, cfg["dtype"]),
                    )
                    integers_cases.append(
                        {
                            "label": (
                                f"{name}_seed{seed}_{cfg['label']}_size{size}"
                            ),
                            "bit_generator": name,
                            "seed_u64": seed,
                            "config": cfg["label"],
                            "low_dec": str(cfg["low"]),
                            "high_dec": str(cfg["high"]),
                            "dtype": cfg["dtype"],
                            "size": size,
                            "values": [
                                int(x) for x in np.asarray(out).reshape(-1)
                            ],
                            "final_state": _bitgen_compact_state(bg),
                        }
                    )
        for seed in (0, 42):
            bg = cls(seed)
            rng = np.random.Generator(bg)
            out = rng.integers(0, 100, size=None, dtype=np.int64)
            integers_cases.append(
                {
                    "label": f"{name}_seed{seed}_int64_0_100_scalar",
                    "bit_generator": name,
                    "seed_u64": seed,
                    "config": "int64_0_100",
                    "low_dec": "0",
                    "high_dec": "100",
                    "dtype": "int64",
                    "size": None,
                    "values": [int(out)],
                    "final_state": _bitgen_compact_state(bg),
                }
            )

    cache_sequences = []
    for name in BITGEN_NAMES:
        cls = _bitgen_class(name)
        for seed in [42]:
            bg = cls(seed)
            rng = np.random.Generator(bg)
            calls = []
            for spec in BITGEN_CACHE_CALL_SPECS:
                call = _bitgen_run_cache_call(bg, rng, spec)
                call["label"] = spec["label"]
                call["call"] = {
                    k: v for k, v in spec.items() if k != "label"
                }
                call["final_state"] = _bitgen_normalize_state(bg)
                calls.append(call)
            cache_sequences.append(
                {
                    "label": f"{name}_seed{seed}_mixed_cache_sequence",
                    "bit_generator": name,
                    "seed_u64": seed,
                    "calls": calls,
                }
            )

    state_roundtrip = []
    for name in BITGEN_NAMES:
        cls = _bitgen_class(name)
        bg = cls(42)
        saved = bg.state
        first = [int(x) for x in bg.random_raw(3)]
        bg.state = saved
        restored = [int(x) for x in bg.random_raw(3)]
        state_roundtrip.append(
            {
                "label": f"{name}_seed42_restore_after_3_raw",
                "bit_generator": name,
                "seed_u64": 42,
                "raw_first_hex": [f"0x{v:016x}" for v in first],
                "raw_after_restore_hex": [
                    f"0x{v:016x}" for v in restored
                ],
                "roundtrip_equal": first == restored,
            }
        )
        if first != restored:
            raise AssertionError(f"{name} state restore roundtrip failed")

    advance_support = {}
    advance_errors = {}
    advance_cases = []
    for name in BITGEN_NAMES:
        cls = _bitgen_class(name)
        bg = cls(42)
        supported = hasattr(bg, "advance")
        advance_support[name] = supported
        if not supported:
            try:
                bg.advance(1)
            except Exception as exc:  # noqa: BLE001 - record exact error
                advance_errors[name] = {
                    "expected_exception": type(exc).__name__,
                    "expected_message": str(exc),
                }
            else:
                raise AssertionError(f"{name}.advance unexpectedly succeeded")
            continue
        for pre_draws in (0, 5):
            deltas = BITGEN_ADVANCE_DELTAS if pre_draws == 0 else [1]
            for delta in deltas:
                bg = cls(42)
                if pre_draws:
                    bg.random_raw(pre_draws)
                bg.advance(delta)
                state_after_advance = _bitgen_normalize_state(bg)
                raw = [int(x) for x in bg.random_raw(2)]
                advance_cases.append(
                    {
                        "label": (
                            f"{name}_seed42_pre{pre_draws}_delta{delta}"
                        ),
                        "bit_generator": name,
                        "seed_u64": 42,
                        "pre_draws": pre_draws,
                        "advance_dec": str(delta),
                        "state_after_advance": state_after_advance,
                        "raw_hex": [f"0x{v:016x}" for v in raw],
                        "final_state": _bitgen_normalize_state(bg),
                    }
                )

    coverage = {
        "seeding": len(seeding),
        "raw_streams": len(raw_streams),
        "state_after_draws": len(state_after_draws),
        "random_float64": len(random_float64),
        "random_float32": len(random_float32),
        "integers": len(integers_cases),
        "cache_sequences": len(cache_sequences),
        "state_roundtrip": len(state_roundtrip),
        "advance_cases": len(advance_cases),
    }
    obj = {
        "schema_version": 1,
        "numpy_version": np.__version__,
        "description": (
            "NumPy 2.5.5 bit-generator vectors for MT19937, Philox, SFC64, "
            "PCG64DXSM, and PCG64: constructor seeding forms and exact errors, "
            "normalized state dictionaries after seeding/draws/advance, raw "
            "streams, Generator.random float64/float32, Generator.integers "
            "across integer dtypes/bounds/32-bit and 64-bit paths, mixed "
            "32-bit-cache sequences, state restore roundtrips, and advance "
            "support/behavior."
        ),
        "bit_generators": BITGEN_NAMES,
        "constructor_acceptance": _bitgen_constructor_acceptance(),
        "seeding": seeding,
        "raw_streams": raw_streams,
        "state_after_draws": state_after_draws,
        "generator_outputs": {
            "random_float64": random_float64,
            "random_float32": random_float32,
            "integers": integers_cases,
        },
        "cache_sequences": cache_sequences,
        "state_roundtrip": state_roundtrip,
        "advance": {
            "supported": advance_support,
            "unsupported_errors": advance_errors,
            "cases": advance_cases,
        },
        "coverage": coverage,
    }
    return obj, coverage


def render_bitgenerator_summary(obj: dict) -> str:
    lines = [
        "# Built-in bit-generator oracle vectors",
        "",
        f"Generated by `generate_vectors.py` against NumPy {obj['numpy_version']}.",
        "Source data: `vectors/bitgenerators.json` (schema version "
        f"{obj['schema_version']}).",
        "",
        "Covered generators: "
        + ", ".join(f"`{name}`" for name in obj["bit_generators"])
        + ".",
        "",
        "## Coverage",
        "",
        "| Section | Records |",
        "|---|---:|",
    ]
    for name, count in obj["coverage"].items():
        lines.append(f"| `{name}` | {count} |")
    error_count = len(obj["constructor_acceptance"]["error_cases"])
    lines += [
        f"| `constructor_error_cases` | {error_count} |",
        "",
        "Seeding covers ints `0`, `1`, `42`, `2**63-1`, `2**64-1`, "
        "`2**128-1`, sequence `[1, 2, 3]`, and `SeedSequence(42)` for every "
        "generator with full post-seed state. Raw streams cover seeds "
        "`0, 1, 42, 1234` with eight outputs each; `Generator.random` "
        "float64/float32 and `Generator.integers` cover sizes `0..100` "
        "(including scalar `size=None`), signed/unsigned dtypes, full-range "
        "`2**32`/`2**64` bounds, and mixed cache sequences.",
        "",
        "## Constructor acceptance (NumPy 2.5.5)",
        "",
        obj["constructor_acceptance"]["accepted_note"],
        "",
        "| Form | " + " | ".join(f"`{n}`" for n in obj["bit_generators"]) + " |",
        "|---|" + "---|" * len(obj["bit_generators"]),
    ]
    for entry in obj["constructor_acceptance"]["extra_form_acceptance"]:
        cells = [
            "accepted"
            if entry["accepted"][name]
            else (
                "ERR "
                + entry["errors"][name]["exception"]
            )
            for name in obj["bit_generators"]
        ]
        lines.append(
            f"| `{entry['label']}` | " + " | ".join(cells) + " |"
        )
    lines += [
        "",
        "Exact constructor error contracts:",
        "",
        "| Case | Exception | Message |",
        "|---|---|---|",
    ]
    for err in obj["constructor_acceptance"]["error_cases"]:
        lines.append(
            f"| `{err['label']}` | `{err['expected_exception']}` | "
            f"`{err['expected_message']}` |"
        )

    lines += [
        "",
        "## State layouts",
        "",
        "- `MT19937`: state keys `key` (624 x `uint32`, serialized as "
        "`key_u32`) and `pos` (`0..623`). No `has_uint32`/`uinteger` cache "
        "fields; `random_raw` yields 32-bit values (returned in a `uint64` "
        "array), and `next_uint64` concatenates two consecutive words as "
        "`(w0 << 32) | w1`. `next_double` uses the legacy 53-bit split "
        "`((w0 >> 5) * 67108864.0 + (w1 >> 6)) / 2**53`, not `next_u64 >> 11`.",
        "- `Philox`: state keys `counter` (4 x `uint64`), `key` (2 x `uint64`), "
        "plus top-level `buffer` (4 x `uint64`), `buffer_pos` (`1..4`), "
        "`has_uint32`, and `uinteger`. Each generated block increments the "
        "128-bit counter; four buffered `uint64` words are consumed before the "
        "next block (`buffer_pos == 4` means empty before the next draw).",
        "- `PCG64DXSM`: state keys `state` and `inc` (both 128-bit unsigned, "
        "serialized as fixed-width 32-hex-digit strings), plus `has_uint32` and "
        "`uinteger`. `PCG64` has the same state layout and is retained alongside "
        "the new generators for cross-generator coverage.",
        "- `SFC64`: state key `state` (4 x `uint64`: `a`, `b`, `c`, counter), "
        "plus `has_uint32` and `uinteger`. Counter starts at 13.",
        "- For 64-bit generators with a 32-bit cache (`Philox`, `SFC64`, "
        "`PCG64DXSM`, `PCG64`), `next_uint32` consumes the low 32 bits of the "
        "next 64-bit word and caches the high 32 bits in `uinteger` with "
        "`has_uint32=1`; the next `next_uint32` call returns the cache and sets "
        "`has_uint32=0` (the stored `uinteger` field retains the last cached "
        "value).",
        "",
        "## Algorithms and reference files (NumPy 2.5.5)",
        "",
        "- `MT19937`: `numpy/random/_mt19937.pyx`, "
        "`numpy/random/src/mt19937/mt19937.c` (Mersenne Twister MT19937, "
        "period 2**19937-1). Built-in `np.random.MT19937(seed)` seeds through "
        "`SeedSequence`; legacy `RandomState(seed)` uses the separate direct "
        "`init_genrand` seeding path documented in `LEGACY.md`.",
        "- `Philox`: `numpy/random/_philox.pyx`, "
        "`numpy/random/src/philox/philox.c` (Philox4x64-10 counter-based "
        "generator with 128-bit counter and 128-bit key).",
        "- `SFC64`: `numpy/random/_sfc64.pyx`, "
        "`numpy/random/src/sfc64/sfc64.c` (Small Fast Chaotic x64). Output is "
        "`tmp = a + b + counter` (mod 2**64), then counter increments, "
        "`a = b ^ (b >> 11)`, `b = c + (c << 3)`, "
        "`c = rotl(c, 24) + tmp`.",
        "- `PCG64` / `PCG64DXSM`: `numpy/random/_pcg64.pyx`, "
        "`numpy/random/src/pcg64/pcg64.c` / `pcg64.h`. `PCG64` uses the PCG-XSL-"
        "RR-128/64 output function; `PCG64DXSM` uses the DXSM output function "
        "with the same 128-bit state/increment layout.",
        "",
        "## Advance support",
        "",
        "| Generator | `advance` attribute | Notes |",
        "|---|---|---|",
    ]
    for name in obj["bit_generators"]:
        supported = obj["advance"]["supported"][name]
        if supported:
            note = (
                "Supports `advance(delta)` for deltas `0, 1, 7, 2**64, "
                "2**128-1, -1` (negative wraps mod 2**128); no error cases."
            )
        else:
            note = obj["advance"]["unsupported_errors"][name][
                "expected_message"
            ]
            note = f"Not supported: `AttributeError: {note}`"
        lines.append(
            f"| `{name}` | {'yes' if supported else 'no'} | {note} |"
        )
    lines += [
        "",
        "`Philox.advance(delta)` adds `delta` to the 128-bit counter and clears "
        "the block buffer (`buffer` zeros, `buffer_pos=4`, cache fields reset). "
        "`PCG64`/`PCG64DXSM` advance the 128-bit LCG state by `delta` steps. "
        "`MT19937` and `SFC64` in NumPy 2.5.5 expose no `advance` method.",
        "",
        "## Exactness and tolerance caveats",
        "",
        "- `random_raw`, state fields, and `Generator.integers` integer outputs "
        "are exact across platforms: bit-generator arithmetic is pure integer "
        "operation (wrapping/uint64/uint128). MT19937 streams are pure integer "
        "exact; Philox counter/key, SFC64 state update, and PCG state/increment "
        "updates are likewise integer-exact.",
        "- `Generator.random` float64/float32 arithmetic uses exact IEEE-754 "
        "bit construction (`(u >> 11) * 2**-53` for the 64-bit generators; "
        "`(u32 >> 8) * 2**-24` for float32; MT19937 uses the split 53-bit "
        "`next_double` formula above). These are cross-platform exact on "
        "IEEE-754 binary64/binary32 targets.",
        "- `Generator.integers` values are exact across platforms for the "
        "supported integer paths because Lemire/masked bounded sampling is "
        "integer arithmetic plus rejection loops; the 32-bit cache state fields "
        "are part of the oracle contract.",
        "- No transcendental/libm functions are used by this vector file; all "
        "recorded outputs are integer or exact float-bit construction.",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Legacy RandomState vectors (MT19937-based)
# ---------------------------------------------------------------------------

LEGACY_SEEDS = [0, 1, 42, 1234]
LEGACY_RANDINT_DTYPES = [
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
]
LEGACY_RANDOM_SIZES = [0, 1, 2, 3, 5, 16, 100]
LEGACY_BYTES_LENGTHS = [0, 1, 3, 4, 7, 8, 15, 16, 31, 100]
LEGACY_PERMUTATION_NS = [0, 1, 2, 10, 100]


def _legacy_state_full(rs: np.random.RandomState) -> dict:
    kind, key, pos, has_gauss, cached = rs.get_state()
    assert kind == "MT19937"
    return {
        "bit_generator": kind,
        "key_u32": [int(x) for x in key],
        "pos": int(pos),
        "has_gauss": int(has_gauss),
        "cached_gaussian_hex": _hex_float(float(cached)),
    }


def _legacy_state_compact(rs: np.random.RandomState) -> dict:
    kind, _key, pos, has_gauss, cached = rs.get_state()
    assert kind == "MT19937"
    return {
        "pos": int(pos),
        "has_gauss": int(has_gauss),
        "cached_gaussian_hex": _hex_float(float(cached)),
    }


def _legacy_apply_call(rs: np.random.RandomState, method: str, params: dict):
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


def _legacy_serialize_output(method: str, out) -> dict:
    if method == "bytes":
        return {"output_kind": "bytes", "hex": out.hex()}
    if method in ("normal", "standard_normal", "gamma", "random",
                  "random_sample", "rand"):
        arr = np.asarray(out)
        return {
            "output_kind": "float_hex",
            "output_shape": list(arr.shape),
            "values_hex": [_hex_float(float(v)) for v in arr.reshape(-1)],
        }
    arr = np.asarray(out)
    if method == "poisson":
        return {
            "output_kind": "integers",
            "output_shape": list(arr.shape),
            "values": [int(v) for v in arr.reshape(-1)],
        }
    if arr.dtype.kind in ("i", "u"):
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


def _legacy_make_case(
    seed: int,
    method: str,
    params: dict,
    label: str,
    extra: dict | None = None,
) -> dict:
    rs = np.random.RandomState(seed)
    out = _legacy_apply_call(rs, method, params)
    rec = {
        "label": label,
        "seed_u32": seed,
        "method": method,
        "params": params,
    }
    if extra:
        rec.update(extra)
    rec.update(_legacy_serialize_output(method, out))
    rec["final_state"] = _legacy_state_compact(rs)
    return rec


def _gen_legacy_randint_cases() -> list[dict]:
    cases = []
    for dtype_name in LEGACY_RANDINT_DTYPES:
        for seed in LEGACY_SEEDS:
            params = {
                "low": 0,
                "high": 100,
                "size": 5,
                "dtype": dtype_name,
            }
            cases.append(
                _legacy_make_case(
                    seed,
                    "randint",
                    params,
                    f"dtype_{dtype_name}_seed{seed}_0_100_size5",
                )
            )
    for dtype_name in ("int64", "int32"):
        for seed in (0, 42):
            for size in (0, 1, 2, 16):
                params = {
                    "low": 0,
                    "high": 100,
                    "size": size,
                    "dtype": dtype_name,
                }
                cases.append(
                    _legacy_make_case(
                        seed,
                        "randint",
                        params,
                        f"dtype_{dtype_name}_seed{seed}_0_100_size{size}",
                    )
                )
            large_high = 1 << 32 if dtype_name == "int64" else 1 << 30
            extra_params = [
                ("high_none_100", {"low": 100, "high": None,
                                   "size": 5, "dtype": dtype_name}),
                ("negative", {"low": -10, "high": 10,
                              "size": 5, "dtype": dtype_name}),
                ("large", {"low": 0, "high": large_high,
                           "size": 5, "dtype": dtype_name}),
                ("scalar", {"low": 0, "high": 100,
                            "size": None, "dtype": dtype_name}),
            ]
            for label, params in extra_params:
                cases.append(
                    _legacy_make_case(
                        seed,
                        "randint",
                        params,
                        f"dtype_{dtype_name}_seed{seed}_{label}",
                    )
                )
    return cases


def _gen_legacy_random_cases() -> list[dict]:
    cases = []
    for seed in LEGACY_SEEDS:
        for size in LEGACY_RANDOM_SIZES:
            cases.append(
                _legacy_make_case(
                    seed,
                    "random",
                    {"size": size},
                    f"seed{seed}_size{size}",
                )
            )
        cases.append(
            _legacy_make_case(
                seed,
                "random",
                {"size": None},
                f"seed{seed}_scalar",
            )
        )
    for seed in LEGACY_SEEDS:
        for size in (0, 1, 5, 16):
            cases.append(
                _legacy_make_case(
                    seed,
                    "random_sample",
                    {"size": size},
                    f"random_sample_seed{seed}_size{size}",
                )
            )
    # Verify the alias agrees with random() for shared seeds/sizes.
    for seed in LEGACY_SEEDS:
        for size in (0, 1, 5, 16):
            a = np.random.RandomState(seed).random(size=size)
            b = np.random.RandomState(seed).random_sample(size=size)
            if not np.array_equal(a, b):
                raise AssertionError("RandomState.random != random_sample")
    return cases


def _gen_legacy_rand_cases() -> list[dict]:
    cases = []
    specs = [
        ("scalar", None),
        ("shape1", [1]),
        ("shape5", [5]),
        ("shape2x3", [2, 3]),
    ]
    for seed in LEGACY_SEEDS:
        for label, shape in specs:
            params = {"shape": shape}
            cases.append(
                _legacy_make_case(
                    seed,
                    "rand",
                    params,
                    f"seed{seed}_{label}",
                )
            )
    return cases


def _gen_legacy_random_integers_cases() -> list[dict]:
    cases = []
    configs = [
        (1, 5, [0, 1, 5, 16]),
        (0, 1, [1, 5]),
        (-3, 3, [1, 5]),
    ]
    for seed in LEGACY_SEEDS:
        for low, high, sizes in configs:
            for size in sizes:
                params = {"low": low, "high": high, "size": size}
                cases.append(
                    _legacy_make_case(
                        seed,
                        "random_integers",
                        params,
                        f"seed{seed}_low{low}_high{high}_size{size}",
                    )
                )
        cases.append(
            _legacy_make_case(
                seed,
                "random_integers",
                {"low": 1, "high": 5, "size": None},
                f"seed{seed}_low1_high5_scalar",
            )
        )
    return cases


def _gen_legacy_choice_cases() -> list[dict]:
    cases = []
    for seed in LEGACY_SEEDS:
        for size, replace in [
            (None, True),
            (0, True),
            (1, True),
            (5, True),
            (16, True),
            (5, False),
            (10, False),
        ]:
            params = {
                "a_kind": "scalar",
                "a": 10,
                "size": size,
                "replace": replace,
                "p_hex": None,
            }
            cases.append(
                _legacy_make_case(
                    seed,
                    "choice",
                    params,
                    f"scalar_a10_seed{seed}_size{size}_replace{replace}",
                )
            )
        weighted_p = [0.1, 0.2, 0.3, 0.1, 0.3]
        for size, replace in [(5, True), (2, False)]:
            params = {
                "a_kind": "scalar",
                "a": 5,
                "size": size,
                "replace": replace,
                "p_hex": [_hex_float(v) for v in weighted_p],
            }
            cases.append(
                _legacy_make_case(
                    seed,
                    "choice",
                    params,
                    f"scalar_a5_weighted_seed{seed}_size{size}_replace{replace}",
                )
            )
    for seed in (0, 42):
        a_values = [10, 20, 30, 40, 50]
        for replace in (True, False):
            params = {
                "a_kind": "array",
                "a_values": a_values,
                "a_dtype": "int64",
                "size": 5,
                "replace": replace,
                "p_hex": None,
            }
            cases.append(
                _legacy_make_case(
                    seed,
                    "choice",
                    params,
                    f"array_unweighted_seed{seed}_replace{replace}",
                )
            )
            params = {
                "a_kind": "array",
                "a_values": a_values,
                "a_dtype": "int64",
                "size": 5,
                "replace": replace,
                "p_hex": [
                    _hex_float(v)
                    for v in [0.1, 0.2, 0.3, 0.1, 0.3]
                ],
            }
            cases.append(
                _legacy_make_case(
                    seed,
                    "choice",
                    params,
                    f"array_weighted_seed{seed}_replace{replace}",
                )
            )
    return cases


def _gen_legacy_permutation_cases() -> list[dict]:
    cases = []
    for seed in LEGACY_SEEDS:
        for n in LEGACY_PERMUTATION_NS:
            cases.append(
                _legacy_make_case(
                    seed,
                    "permutation",
                    {"n": n},
                    f"range_n{n}_seed{seed}",
                )
            )
        input_values = [3 * i - 7 for i in range(10)]
        params = {
            "input_values": input_values,
            "input_dtype": "int64",
            "input_shape": None,
        }
        cases.append(
            _legacy_make_case(
                seed,
                "permutation",
                params,
                f"array1d_int64_seed{seed}",
            )
        )
    for seed in (0, 42):
        shape = [3, 4]
        params = {
            "input_values": list(range(12)),
            "input_dtype": "int64",
            "input_shape": shape,
        }
        cases.append(
            _legacy_make_case(
                seed,
                "permutation",
                params,
                f"array2d_3x4_seed{seed}",
            )
        )
    return cases


def _gen_legacy_shuffle_cases() -> list[dict]:
    cases = []
    for seed in LEGACY_SEEDS:
        for n in (0, 1, 2, 10, 100):
            input_values = [3 * i - 7 for i in range(n)]
            params = {
                "input_values": input_values,
                "input_dtype": "int64",
                "input_shape": [n] if n else [0],
            }
            cases.append(
                _legacy_make_case(
                    seed,
                    "shuffle",
                    params,
                    f"array1d_int64_n{n}_seed{seed}",
                    extra={"input_before": list(input_values)},
                )
            )
    for seed in (0, 42):
        input_values = list(range(12))
        params = {
            "input_values": input_values,
            "input_dtype": "int64",
            "input_shape": [3, 4],
        }
        cases.append(
            _legacy_make_case(
                seed,
                "shuffle",
                params,
                f"array2d_3x4_seed{seed}",
                extra={"input_before": list(input_values)},
            )
        )
    return cases


def _gen_legacy_bytes_cases() -> list[dict]:
    cases = []
    for seed in LEGACY_SEEDS:
        for length in LEGACY_BYTES_LENGTHS:
            cases.append(
                _legacy_make_case(
                    seed,
                    "bytes",
                    {"length": length},
                    f"seed{seed}_length{length}",
                )
            )
    return cases


def _gen_legacy_normal_cases() -> list[dict]:
    cases = []
    configs = [
        ("standard", 0.0, 1.0, LEGACY_SEEDS,
         [0, 1, 2, 3, 5, 16, 100]),
        ("shifted", 3.0, 2.5, [0, 42], [1, 2, 5, 16]),
        ("scale_zero", 3.0, 0.0, [0, 42], [1, 3, 5]),
    ]
    for name, loc, scale, seeds, sizes in configs:
        for seed in seeds:
            for size in sizes:
                params = {
                    "loc_hex": _hex_float(loc),
                    "scale_hex": _hex_float(scale),
                    "size": size,
                }
                cases.append(
                    _legacy_make_case(
                        seed,
                        "normal",
                        params,
                        f"{name}_seed{seed}_size{size}",
                    )
                )
    for seed in (0, 42):
        params = {
            "loc_hex": _hex_float(0.0),
            "scale_hex": _hex_float(1.0),
            "size": None,
        }
        cases.append(
            _legacy_make_case(
                seed,
                "normal",
                params,
                f"standard_seed{seed}_scalar",
            )
        )
    return cases


def _gen_legacy_standard_normal_cases() -> list[dict]:
    cases = []
    for seed in LEGACY_SEEDS:
        for size in [0, 1, 2, 3, 5, 16, 100]:
            cases.append(
                _legacy_make_case(
                    seed,
                    "standard_normal",
                    {"size": size},
                    f"seed{seed}_size{size}",
                )
            )
    for seed in (0, 42):
        cases.append(
            _legacy_make_case(
                seed,
                "standard_normal",
                {"size": None},
                f"seed{seed}_scalar",
            )
        )
    # standard_normal must agree with normal(0, 1).
    for seed in LEGACY_SEEDS:
        for size in (0, 1, 5, 16):
            a = np.random.RandomState(seed).normal(size=size)
            b = np.random.RandomState(seed).standard_normal(size=size)
            if not np.array_equal(a, b):
                raise AssertionError(
                    "RandomState.normal(0,1) != standard_normal"
                )
    return cases


def _gen_legacy_gamma_cases() -> list[dict]:
    cases = []
    for shape in (0.5, 1.0, 2.5, 10.0):
        for seed in LEGACY_SEEDS:
            for size in [0, 1, 2, 5, 16]:
                params = {
                    "shape_hex": _hex_float(shape),
                    "scale_hex": _hex_float(1.0),
                    "size": size,
                }
                cases.append(
                    _legacy_make_case(
                        seed,
                        "gamma",
                        params,
                        f"shape{shape}_scale1_seed{seed}_size{size}",
                    )
                )
    for shape in (0.5, 1.0, 2.5):
        for seed in (0, 42):
            for size in (1, 5):
                params = {
                    "shape_hex": _hex_float(shape),
                    "scale_hex": _hex_float(2.5),
                    "size": size,
                }
                cases.append(
                    _legacy_make_case(
                        seed,
                        "gamma",
                        params,
                        f"shape{shape}_scale2.5_seed{seed}_size{size}",
                    )
                )
    return cases


def _gen_legacy_poisson_cases() -> list[dict]:
    cases = []
    for lam in (0.0, 0.5, 1.0, 5.0, 10.0, 30.0, 100.0):
        for seed in LEGACY_SEEDS:
            for size in [0, 1, 2, 5, 16]:
                params = {
                    "lam_hex": _hex_float(lam),
                    "size": size,
                }
                cases.append(
                    _legacy_make_case(
                        seed,
                        "poisson",
                        params,
                        f"lam{lam}_seed{seed}_size{size}",
                    )
                )
    return cases


def _gen_legacy_sequential_cases() -> dict:
    normal_cache = []
    for seed in (0, 42):
        rs = np.random.RandomState(seed)
        calls = []
        for index in range(5):
            value = rs.normal()
            st = _legacy_state_compact(rs)
            calls.append(
                {
                    "index": index,
                    "value_hex": _hex_float(float(value)),
                    "state": st,
                }
            )
        normal_cache.append(
            {
                "label": f"normal_seed{seed}_five_scalar_calls",
                "seed_u32": seed,
                "calls": calls,
                "final_state": _legacy_state_compact(rs),
            }
        )

    mixed = []
    mixed_calls = [
        ("randint", {"low": 0, "high": 100, "size": 5, "dtype": "int64"}),
        ("random", {"size": 3}),
        ("normal", {
            "loc_hex": _hex_float(0.0),
            "scale_hex": _hex_float(1.0),
            "size": 1,
        }),
        ("bytes", {"length": 5}),
        ("gamma", {
            "shape_hex": _hex_float(1.0),
            "scale_hex": _hex_float(1.0),
            "size": 2,
        }),
        ("poisson", {"lam_hex": _hex_float(5.0), "size": 2}),
        ("normal", {
            "loc_hex": _hex_float(0.0),
            "scale_hex": _hex_float(1.0),
            "size": None,
        }),
        ("random_sample", {"size": 2}),
    ]
    for seed in (0, 42):
        rs = np.random.RandomState(seed)
        calls = []
        for index, (method, params) in enumerate(mixed_calls):
            out = _legacy_apply_call(rs, method, params)
            call = {
                "label": f"call{index}_{method}",
                "method": method,
                "params": params,
            }
            call.update(_legacy_serialize_output(method, out))
            call["final_state"] = _legacy_state_compact(rs)
            calls.append(call)
        mixed.append(
            {
                "label": f"mixed_seed{seed}",
                "seed_u32": seed,
                "calls": calls,
                "final_state": _legacy_state_compact(rs),
            }
        )
    return {"normal_cache": normal_cache, "mixed": mixed}


def _gen_legacy_state_snapshots() -> list[dict]:
    specs = [
        ("seed42_after_randint5", 42,
         [("randint", {"low": 0, "high": 100, "size": 5,
                       "dtype": "int64"})]),
        ("seed0_after_randint5", 0,
         [("randint", {"low": 0, "high": 100, "size": 5,
                       "dtype": "int64"})]),
        ("seed42_after_random5", 42, [("random", {"size": 5})]),
        ("seed42_after_random1000_twist", 42, [("random", {"size": 1000})]),
        ("seed42_after_normal1_cache_on", 42,
         [("normal", {"loc_hex": _hex_float(0.0),
                      "scale_hex": _hex_float(1.0), "size": 1})]),
        ("seed42_after_normal2_cache_off", 42,
         [("normal", {"loc_hex": _hex_float(0.0),
                      "scale_hex": _hex_float(1.0), "size": 2})]),
        ("seed42_after_normal1_then_scalar", 42,
         [("normal", {"loc_hex": _hex_float(0.0),
                      "scale_hex": _hex_float(1.0), "size": 1}),
          ("normal", {"loc_hex": _hex_float(0.0),
                      "scale_hex": _hex_float(1.0), "size": None})]),
        ("seed42_after_gamma5", 42,
         [("gamma", {"shape_hex": _hex_float(1.0),
                     "scale_hex": _hex_float(1.0), "size": 5})]),
        ("seed42_after_poisson5", 42,
         [("poisson", {"lam_hex": _hex_float(5.0), "size": 5})]),
        ("seed42_after_permutation10", 42,
         [("permutation", {"n": 10})]),
        ("seed42_after_bytes10", 42, [("bytes", {"length": 10})]),
    ]
    snapshots = []
    for label, seed, calls in specs:
        rs = np.random.RandomState(seed)
        for method, params in calls:
            _legacy_apply_call(rs, method, params)
        snapshots.append(
            {
                "label": label,
                "seed_u32": seed,
                "calls": [
                    {"method": method, "params": params}
                    for method, params in calls
                ],
                "final_state": _legacy_state_full(rs),
            }
        )
    return snapshots


def _gen_legacy_constructor_errors() -> list[dict]:
    error_specs = [
        ("seed_2p32", "int_big", "4294967296", 1 << 32),
        ("seed_negative", "negative_int", "-1", -1),
        ("seed_float", "float", "1.5", 1.5),
        ("seed_string", "string", '"42"', "42"),
        ("seed_empty_sequence", "empty_sequence", "[]", []),
        ("seed_uint64_ndarray", "uint64_ndarray",
         "np.array([1, 2, 3], dtype=np.uint64)",
         np.array([1, 2, 3], dtype=np.uint64)),
        ("seed_seed_sequence_42", "seed_sequence", "SeedSequence(42)",
         np.random.SeedSequence(42)),
    ]
    errors = []
    for label, kind, repr_text, arg in error_specs:
        try:
            np.random.RandomState(arg)
        except Exception as exc:  # noqa: BLE001 - record exact NumPy error
            errors.append(
                {
                    "label": label,
                    "seed_kind": kind,
                    "seed_value_repr": repr_text,
                    "expected_exception": type(exc).__name__,
                    "expected_message": str(exc),
                }
            )
        else:
            raise AssertionError(
                f"expected RandomState({repr_text}) to fail"
            )
    return errors


def gen_legacy_vectors() -> tuple[dict, dict]:
    constructors = []
    for seed in LEGACY_SEEDS:
        rs = np.random.RandomState(seed)
        constructors.append(
            {
                "label": f"seed{seed}",
                "seed_u32": seed,
                "state": _legacy_state_full(rs),
            }
        )
    sections = {
        "randint": _gen_legacy_randint_cases(),
        "random": _gen_legacy_random_cases(),
        "rand": _gen_legacy_rand_cases(),
        "random_integers": _gen_legacy_random_integers_cases(),
        "choice": _gen_legacy_choice_cases(),
        "permutation": _gen_legacy_permutation_cases(),
        "shuffle": _gen_legacy_shuffle_cases(),
        "bytes": _gen_legacy_bytes_cases(),
        "normal": _gen_legacy_normal_cases(),
        "standard_normal": _gen_legacy_standard_normal_cases(),
        "gamma": _gen_legacy_gamma_cases(),
        "poisson": _gen_legacy_poisson_cases(),
    }
    sequential = _gen_legacy_sequential_cases()
    snapshots = _gen_legacy_state_snapshots()
    errors = _gen_legacy_constructor_errors()

    coverage = {}
    for name, cases in sections.items():
        coverage[name] = {
            "cases": len(cases),
            "values": sum(
                len(c.get("values", c.get("values_hex", [])))
                if c["output_kind"] != "bytes"
                else len(bytes.fromhex(c["hex"]))
                for c in cases
            ),
        }
    coverage["sequential_normal_cache"] = {
        "sequences": len(sequential["normal_cache"]),
        "calls": sum(len(s["calls"]) for s in sequential["normal_cache"]),
    }
    coverage["sequential_mixed"] = {
        "sequences": len(sequential["mixed"]),
        "calls": sum(len(s["calls"]) for s in sequential["mixed"]),
    }
    coverage["state_snapshots"] = len(snapshots)
    coverage["constructor_error_cases"] = len(errors)

    obj = {
        "schema_version": 1,
        "numpy_version": np.__version__,
        "description": (
            "Legacy NumPy 2.5.5 RandomState vectors (MT19937-based): integer "
            "constructor seeds 0/1/42/1234 with full get_state() keys, "
            "constructor error contracts (including unsupported "
            "SeedSequence), exact outputs and state for randint across all "
            "integer dtypes, random/random_sample/rand, random_integers, "
            "choice, permutation, shuffle, bytes, normal/standard_normal "
            "with has_gauss/cached_gaussian caching, gamma, poisson, "
            "sequential cache/mixed calls, and full-key state snapshots."
        ),
        "constructors": {
            "accepted": constructors,
            "error_cases": errors,
            "notes": (
                "RandomState accepts integer seeds in 0..2**32-1 and "
                "non-empty sequences of int32-range words (init_by_array). It "
                "rejects seeds >= 2**32, negative seeds, floats, strings, empty "
                "sequences, uint64 ndarrays (safe-cast error), and "
                "SeedSequence objects (TypeError, unsupported in 2.5.5)."
            ),
        },
        "cases": sections,
        "sequential": sequential,
        "state_snapshots": snapshots,
        "coverage": coverage,
    }
    return obj, coverage


def render_legacy_summary(obj: dict) -> str:
    lines = [
        "# Legacy `RandomState` oracle vectors",
        "",
        f"Generated by `generate_vectors.py` against NumPy {obj['numpy_version']}.",
        "Source data: `vectors/legacy.json` (schema version "
        f"{obj['schema_version']}).",
        "",
        "All cases use legacy `np.random.RandomState(seed)`, not `Generator`.",
        "Integer outputs are exact decimal values; float outputs (including "
        "`cached_gaussian`) are exact `float.hex()` strings. Method cases "
        "record final `pos`, `has_gauss`, and `cached_gaussian_hex`; the "
        "constructor and `state_snapshots` sections record the complete "
        "624-word MT19937 `key_u32` state.",
        "",
        "## Coverage",
        "",
        "| Section | Cases / sequences | Values / calls |",
        "|---|---:|---:|",
    ]
    for name, info in obj["coverage"].items():
        if isinstance(info, int):
            lines.append(f"| `{name}` | {info} | — |")
        elif "sequences" in info:
            lines.append(
                f"| `{name}` | {info['sequences']} | {info['calls']} calls |"
            )
        elif "cases" in info:
            lines.append(
                f"| `{name}` | {info['cases']} | {info['values']} |"
            )
    lines += [
        "",
        "Coverage highlights:",
        "",
        "- `randint`: all eight NumPy integer dtypes (`int8`–`int64`, "
        "`uint8`–`uint64`), `low/high`/`high=None`, scalar `size=None`, "
        "negative/large bounds.",
        "- `random`/`random_sample`/`rand`: sizes `0,1,2,3,5,16,100`, scalar "
        "draws, multi-dimensional `rand` shapes.",
        "- `random_integers` (inclusive high, deprecated but vectorized), "
        "`choice` (unweighted/weighted, with/without replacement, scalar/"
        "array populations), `permutation` (int ranges, 1D/2D arrays), "
        "`shuffle` (in-place 1D/2D arrays), `bytes` (lengths `0..100`).",
        "- `normal`/`standard_normal`: standard/shifted/zero-scale grids, "
        "scalar and array sizes, and sequential single-draw cache sequences "
        "showing `has_gauss` toggling and `cached_gaussian` reuse/reset.",
        "- `gamma`: shapes `<1`, `==1`, `>1`, scale `1.0`/`2.5`; "
        "`poisson`: `lam` `0..100` including Knuth/PTRS paths.",
        "",
        "## State layout and seeding",
        "",
        "`RandomState.get_state()` returns `('MT19937', key, pos, has_gauss, "
        "cached_gaussian)` where `key` is 624 `uint32` words, `pos` is the "
        "current index in `0..624`, `has_gauss` is `0`/`1`, and "
        "`cached_gaussian` is the second Box-Muller-family (Marsaglia polar) "
        "normal awaiting consumption. The JSON state layout is "
        "`bit_generator`, `key_u32`, `pos`, `has_gauss`, "
        "`cached_gaussian_hex`.",
        "",
        "- Integer seed `0 <= s < 2**32`: legacy `init_genrand(s)` sets "
        "`key[0] = s` and `key[i] = (1812433253 * (key[i-1] ^ (key[i-1] >> 30)) "
        "+ i) mod 2**32` for `i = 1..623`, `pos=624`, `has_gauss=0`, "
        "`cached_gaussian=0.0`. This differs from `np.random.MT19937(s)`, "
        "which seeds through `SeedSequence`.",
        "- A sequence of ints uses legacy `init_by_array`; `SeedSequence` is "
        "not supported by `RandomState` in NumPy 2.5.5 (`TypeError: Cannot "
        "cast scalar from dtype('O') to dtype('int64') according to the rule "
        "'safe'`). Seeds `>= 2**32` and negative seeds raise `ValueError: "
        "Seed must be between 0 and 2**32 - 1`; empty sequences raise "
        "`ValueError: Seed must be non-empty`.",
        "- `key` is only twisted when `pos` reaches 624; short method cases "
        "record `pos`/cache fields and full-key changes are captured in "
        "`state_snapshots` (including the `random(1000)` twist case).",
        "",
        "## Legacy algorithms and reference files (NumPy 2.5.5)",
        "",
        "- `numpy/random/mtrand.pyx` / `numpy/random/_mt19937.pyx` and "
        "`numpy/random/src/mt19937/mt19937.c`: MT19937 core and legacy "
        "`RandomState` binding.",
        "- `numpy/random/src/distributions/distributions.c`: legacy bounded "
        "`randint` rejection paths, `rk_double` 53-bit uniform generation from "
        "two 32-bit MT outputs, legacy gamma/poisson/normal samplers.",
        "- `random`/`random_sample`: each double consumes two MT19937 `uint32` "
        "words via `((a >> 5) * 67108864.0 + (b >> 6)) / 2**53` (same "
        "`next_double` formula as `MT19937` bit generator). `rand` and "
        "`random_integers` build on the same legacy paths.",
        "- `normal`/`standard_normal`: legacy Marsaglia polar Gaussian "
        "(Box-Muller-family) with a single cached second Gaussian. Odd calls "
        "leave `has_gauss=1` and `cached_gaussian` set; the next call returns "
        "the cache and clears `has_gauss=0`, `cached_gaussian=0.0`. Vector "
        "sizes consume draws in pairs so `normal(3)` leaves one cached value "
        "and `normal(2)` leaves none.",
        "- `randint`: legacy dtype-aware bounded integer sampling (masked "
        "rejection, not Generator's Lemire path); narrower 8/16-bit dtypes use "
        "32-bit buffered draws and therefore consume words differently from "
        "64-bit `randint`.",
        "- `choice`/`permutation`/`shuffle`: legacy `RandomState` algorithms "
        "using MT19937 draws (distinct from `Generator` sampling); `shuffle` "
        "on 2D arrays permutes rows along axis 0 and returns `None`. `bytes` "
        "uses legacy byte extraction and consumes draws even for length 0.",
        "- `gamma` (legacy Marsaglia-Tsang/gamma rejection) and `poisson` "
        "(Knuth/PTRS) match `RandomState`'s legacy implementations, not the "
        "`Generator` Ziggurat paths.",
        "",
        "## Exactness and tolerance caveats",
        "",
        "- MT19937 state transitions, `random_raw`-equivalent integer draws, "
        "`randint` integer outputs, `permutation`/`shuffle` index permutations, "
        "and `bytes` are pure integer operations and are cross-platform exact.",
        "- `random`/`random_sample`/`rand`/`random_integers` uniform values "
        "use exact IEEE-754 binary arithmetic from integer words; exact on "
        "IEEE-754 platforms (same formula as MT19937 `next_double`).",
        "- `normal`/`standard_normal` call platform libm `sqrt`/`log` and "
        "`gamma`/`poisson` call `exp`/`log`/`pow`/`sqrt`. Vectors are exact on "
        "the canonical NumPy 2.5.5 arm64 build; across libm implementations "
        "use same-platform oracle checks or documented ULP/relative "
        "tolerances for those transcendental paths. State caching "
        "(`has_gauss`/`cached_gaussian`) and draw consumption are exact and "
        "must be preserved even if a final normal value differs by ULPs.",
        "- `cached_gaussian` is stored as `0x0.0p+0` when `has_gauss == 0` "
        "(NumPy resets it to `+0.0` on consumption).",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Elementary / special math function vectors (Phase 4)
# ---------------------------------------------------------------------------

MATH_UNARY_FUNCTIONS = [
    "exp",
    "exp2",
    "expm1",
    "log",
    "log2",
    "log10",
    "log1p",
    "sqrt",
    "cbrt",
    "sin",
    "cos",
    "tan",
    "arcsin",
    "arccos",
    "arctan",
    "sinh",
    "cosh",
    "tanh",
    "arcsinh",
    "arccosh",
    "arctanh",
    "reciprocal",
    "abs",
    "sign",
    "floor",
    "ceil",
    "trunc",
    "rint",
    "deg2rad",
    "rad2deg",
    "square",
]

MATH_BINARY_FUNCTIONS = [
    "power",
    "float_power",
    "hypot",
    "arctan2",
    "maximum",
    "minimum",
    "fmax",
    "fmin",
    "copysign",
    "remainder",
    "mod",
    "divmod",
    "logaddexp",
    "logaddexp2",
]

MATH_SPECIAL_FUNCTION_NAMES = ["erf", "erfc", "gamma", "lgamma"]
MATH_SPECIAL_PROBES = MATH_SPECIAL_FUNCTION_NAMES + ["special"]

MATH_TOLERANCE_POLICY = {
    "exact": {
        "max_ulps": 0,
        "rule": (
            "Bit-exact for finite/special values on IEEE-754 targets (sign of "
            "zero is significant). NaN sign/payload bits are not guaranteed; "
            "compare NaNs with isnan()."
        ),
    },
    "near-exact": {
        "max_ulps": 1,
        "rule": (
            "Exact IEEE arithmetic formula on the pinned vector, but a "
            "reimplementation may round the embedded constant differently; "
            "allow <=1 ULP."
        ),
    },
    "ulp": {
        "max_ulps": 4,
        "rule": (
            "Platform libm/NumPy ufunc kernel dependent (exp/log/trig/pow/"
            "hypot/etc.); use <=4 ULP against these vectors across platforms, "
            "or the same-platform libm for tighter parity. Exact special-case "
            "value/sign contracts (NaN, +/-inf, +/-0, overflow/underflow to "
            "inf/0) should still match; NaN payload/sign bits are not portable."
        ),
    },
}

MATH_SPECIAL_INPUT_SPECS = [
    ("pos_zero", 0.0),
    ("neg_zero", -0.0),
    ("one", 1.0),
    ("neg_one", -1.0),
    ("half", 0.5),
    ("neg_half", -0.5),
    ("two", 2.0),
    ("ten", 10.0),
    ("tiny_1e-8", 1e-8),
    ("large_1e8", 1e8),
    ("subnormal", "__subnormal__"),
    ("neg_subnormal", "__neg_subnormal__"),
    ("pi", "__pi__"),
    ("e", "__e__"),
    ("pos_inf", math.inf),
    ("neg_inf", -math.inf),
    ("nan", math.nan),
]


def _math_dtype(dtype_name: str):
    if dtype_name == "float64":
        return np.float64
    if dtype_name == "float32":
        return np.float32
    raise ValueError(f"unsupported math vector dtype: {dtype_name!r}")


def _math_dtype_name(dtype) -> str:
    name = str(np.dtype(dtype))
    if name in ("float32", "float64"):
        return name
    raise ValueError(f"unexpected math result dtype: {name!r}")


def _math_special_value(dtype_name: str, spec):
    dt = _math_dtype(dtype_name)
    if isinstance(spec, str):
        if spec == "__subnormal__":
            return dt(np.finfo(dt).smallest_subnormal)
        if spec == "__neg_subnormal__":
            return -dt(np.finfo(dt).smallest_subnormal)
        if spec == "__pi__":
            return dt(math.pi)
        if spec == "__e__":
            return dt(math.e)
        raise ValueError(f"unknown math special input token: {spec!r}")
    return dt(spec)


def _math_scalar_hex(dtype_name: str, value) -> str:
    if dtype_name == "float64":
        bits = struct.unpack(">Q", struct.pack(">d", float(np.float64(value))))[0]
        return f"0x{bits:016x}"
    if dtype_name == "float32":
        bits = struct.unpack(">I", struct.pack(">f", float(np.float32(value))))[0]
        return f"0x{bits:08x}"
    raise ValueError(f"unsupported math hex dtype: {dtype_name!r}")


def _math_special_inputs(dtype_name: str) -> list[tuple[str, object, str]]:
    rows = []
    for label, spec in MATH_SPECIAL_INPUT_SPECS:
        value = _math_special_value(dtype_name, spec)
        rows.append((label, value, _math_scalar_hex(dtype_name, value)))
    return rows


def _math_meta(
    *,
    category: str,
    complexity: str,
    domain_caveats: str,
    caveats: str,
    libm_dependent: bool,
    eval_class: str,
    max_ulps: int,
    output_form: str = "single",
    output_names: list[str] | None = None,
    result_dtype_rule: str = "same as input",
) -> dict:
    return {
        "category": category,
        "complexity": complexity,
        "domain_caveats": domain_caveats,
        "caveats": caveats,
        "libm_dependent": libm_dependent,
        "eval_class": eval_class,
        "recommended_max_ulps": max_ulps,
        "output_form": output_form,
        "output_names": output_names or ["output"],
        "result_dtype_rule": result_dtype_rule,
    }


MATH_UNARY_METADATA = {
    "exp": _math_meta(
        category="exponential",
        complexity="transcendental (libm exp/expf)",
        domain_caveats=(
            "All real inputs. Overflows to +inf above ~709.78 (float64) / "
            "~88.72 (float32); underflows to +0 below ~-745.13 / ~-103.97. "
            "exp(+inf)=+inf, exp(-inf)=+0, exp(nan)=nan."
        ),
        caveats="Platform libm/SIMD exp/expf; special values and warning flags are contractual.",
        libm_dependent=True,
        eval_class="ulp",
        max_ulps=4,
    ),
    "exp2": _math_meta(
        category="exponential",
        complexity="transcendental (libm exp2/exp2f)",
        domain_caveats=(
            "All real inputs. Overflows above 1024 (float64) / 128 (float32); "
            "underflows below -1075 / -150. exp2(+inf)=+inf, exp2(-inf)=+0."
        ),
        caveats="Platform libm/SIMD exp2/exp2f; base-2 result may differ across libms by a few ULP.",
        libm_dependent=True,
        eval_class="ulp",
        max_ulps=4,
    ),
    "expm1": _math_meta(
        category="exponential",
        complexity="transcendental (libm expm1/expm1f, accurate near zero)",
        domain_caveats=(
            "All real inputs. expm1(-inf)=-1, expm1(+inf)=+inf, expm1(nan)=nan; "
            "overflow/underflow thresholds match exp."
        ),
        caveats="Small-|x| accuracy requires libm expm1 rather than exp(x)-1.",
        libm_dependent=True,
        eval_class="ulp",
        max_ulps=4,
    ),
    "log": _math_meta(
        category="logarithmic",
        complexity="transcendental (libm log/logf)",
        domain_caveats=(
            "x > 0 finite. x=+0/-0 -> -inf with divide-by-zero warning; x<0 "
            "or nan -> nan with invalid warning; log(+inf)=+inf, log(-inf)=nan."
        ),
        caveats="Platform libm/SIMD log/logf; invalid-domain results produce canonical NaNs.",
        libm_dependent=True,
        eval_class="ulp",
        max_ulps=4,
    ),
    "log2": _math_meta(
        category="logarithmic",
        complexity="transcendental (libm log2/log2f)",
        domain_caveats=(
            "x > 0 finite. x=+0/-0 -> -inf (divide-by-zero warning); x<0/nan "
            "-> nan (invalid warning); log2(+inf)=+inf."
        ),
        caveats="Platform libm/SIMD log2/log2f.",
        libm_dependent=True,
        eval_class="ulp",
        max_ulps=4,
    ),
    "log10": _math_meta(
        category="logarithmic",
        complexity="transcendental (libm log10/log10f)",
        domain_caveats=(
            "x > 0 finite. x=+0/-0 -> -inf (divide-by-zero warning); x<0/nan "
            "-> nan (invalid warning); log10(+inf)=+inf."
        ),
        caveats="Platform libm/SIMD log10/log10f.",
        libm_dependent=True,
        eval_class="ulp",
        max_ulps=4,
    ),
    "log1p": _math_meta(
        category="logarithmic",
        complexity="transcendental (libm log1p/log1pf, accurate near zero)",
        domain_caveats=(
            "x > -1 finite. x=-1 -> -inf (divide-by-zero warning); x<-1 or nan "
            "-> nan (invalid warning); log1p(+inf)=+inf, log1p(-inf)=nan."
        ),
        caveats="Small-|x| accuracy requires libm log1p rather than log(1+x).",
        libm_dependent=True,
        eval_class="ulp",
        max_ulps=4,
    ),
    "sqrt": _math_meta(
        category="algebraic",
        complexity="IEEE-754 square root (hardware correctly rounded)",
        domain_caveats=(
            "x >= 0 finite, plus +inf. x<0 (except -0) -> nan with invalid "
            "warning; sqrt(-0)=-0; sqrt(+inf)=+inf; sqrt(nan)=nan."
        ),
        caveats=(
            "IEEE-754 requires correctly rounded sqrt/sqrtf, so finite outputs "
            "are cross-platform exact; only NaN payload/sign bits may vary."
        ),
        libm_dependent=False,
        eval_class="exact",
        max_ulps=0,
    ),
    "cbrt": _math_meta(
        category="algebraic",
        complexity="algebraic (libm cbrt/cbrtf)",
        domain_caveats=(
            "All real inputs; odd symmetry preserved. cbrt(-0)=-0, cbrt(+/-inf)="
            "+/-inf, cbrt(nan)=nan."
        ),
        caveats="Platform libm/SIMD cbrt/cbrtf; result may differ by a few ULP.",
        libm_dependent=True,
        eval_class="ulp",
        max_ulps=4,
    ),
    "sin": _math_meta(
        category="trigonometric",
        complexity="medium (libm sin, argument reduction near multiples of pi/2)",
        domain_caveats=(
            "All real inputs; +/-inf and nan -> nan (invalid warning); sin(+/-0)="
            "+/-0. Accuracy for huge arguments depends on libm range reduction."
        ),
        caveats="Platform libm/SIMD sin/sinf; large-angle vectors are informative, not bit-portable.",
        libm_dependent=True,
        eval_class="ulp",
        max_ulps=4,
    ),
    "cos": _math_meta(
        category="trigonometric",
        complexity="medium (libm cos, argument reduction near multiples of pi)",
        domain_caveats=(
            "All real inputs; +/-inf and nan -> nan (invalid warning); cos(+/-0)="
            "1. Huge-argument accuracy depends on libm range reduction."
        ),
        caveats="Platform libm/SIMD cos/cosf; large-angle vectors are informative, not bit-portable.",
        libm_dependent=True,
        eval_class="ulp",
        max_ulps=4,
    ),
    "tan": _math_meta(
        category="trigonometric",
        complexity="high (libm tan, pole/argument reduction sensitivity)",
        domain_caveats=(
            "All real inputs; +/-inf and nan -> nan (invalid warning); tan(+/-0)="
            "+/-0. Near odd multiples of pi/2 results are huge and sensitive to "
            "argument reduction; no exact pole exists for a finite rounded input."
        ),
        caveats="Platform libm/SIMD tan/tanf; expect larger relative drift near poles.",
        libm_dependent=True,
        eval_class="ulp",
        max_ulps=4,
    ),
    "arcsin": _math_meta(
        category="inverse_trigonometric",
        complexity="medium (libm asin)",
        domain_caveats=(
            "Domain [-1, 1]; |x|>1 -> nan (invalid warning); arcsin(+/-1)="
            "+/-pi/2; arcsin(+/-0)=+/-0; +/-inf -> nan."
        ),
        caveats="Platform libm/SIMD asin/asinf; finite results <=4 ULP.",
        libm_dependent=True,
        eval_class="ulp",
        max_ulps=4,
    ),
    "arccos": _math_meta(
        category="inverse_trigonometric",
        complexity="medium (libm acos, endpoint cancellation near 1)",
        domain_caveats=(
            "Domain [-1, 1]; |x|>1 -> nan (invalid warning); arccos(1)=+0, "
            "arccos(-1)=pi; +/-inf -> nan."
        ),
        caveats="Platform libm/SIMD acos/acosf; near x=1 accuracy depends on libm.",
        libm_dependent=True,
        eval_class="ulp",
        max_ulps=4,
    ),
    "arctan": _math_meta(
        category="inverse_trigonometric",
        complexity="medium (libm atan)",
        domain_caveats=(
            "All real inputs; arctan(+/-inf)=+/-pi/2; arctan(+/-0)=+/-0; "
            "arctan(nan)=nan."
        ),
        caveats="Platform libm/SIMD atan/atanf.",
        libm_dependent=True,
        eval_class="ulp",
        max_ulps=4,
    ),
    "sinh": _math_meta(
        category="hyperbolic",
        complexity="medium (libm sinh; overflow for large |x|)",
        domain_caveats=(
            "All real inputs; overflows to +/-inf above ~710 (float64) / ~89 "
            "(float32); sinh(+/-0)=+/-0; sinh(+/-inf)=+/-inf."
        ),
        caveats="Platform libm/SIMD sinh/sinhf; reduced accuracy near overflow.",
        libm_dependent=True,
        eval_class="ulp",
        max_ulps=4,
    ),
    "cosh": _math_meta(
        category="hyperbolic",
        complexity="medium (libm cosh; overflow for large |x|)",
        domain_caveats=(
            "All real inputs; overflows to +inf above ~710 (float64) / ~89 "
            "(float32); cosh(+/-0)=1; cosh(+/-inf)=+inf."
        ),
        caveats="Platform libm/SIMD cosh/coshf; reduced accuracy near overflow.",
        libm_dependent=True,
        eval_class="ulp",
        max_ulps=4,
    ),
    "tanh": _math_meta(
        category="hyperbolic",
        complexity="medium (libm tanh; saturates to +/-1)",
        domain_caveats=(
            "All real inputs; tanh(+/-inf)=+/-1; tanh(+/-0)=+/-0; tanh(nan)=nan."
        ),
        caveats="Platform libm/SIMD tanh/tanhf.",
        libm_dependent=True,
        eval_class="ulp",
        max_ulps=4,
    ),
    "arcsinh": _math_meta(
        category="inverse_hyperbolic",
        complexity="medium (libm asinh)",
        domain_caveats=(
            "All real inputs; arcsinh(+/-inf)=+/-inf; arcsinh(+/-0)=+/-0; "
            "arcsinh(nan)=nan."
        ),
        caveats="Platform libm/SIMD asinh/asinhf; accurate for large and tiny |x|.",
        libm_dependent=True,
        eval_class="ulp",
        max_ulps=4,
    ),
    "arccosh": _math_meta(
        category="inverse_hyperbolic",
        complexity="medium (libm acosh, boundary at x=1)",
        domain_caveats=(
            "Domain x >= 1 (or +inf); x<1 including +/-0 -> nan (invalid "
            "warning); arccosh(1)=+0; arccosh(+inf)=+inf."
        ),
        caveats="Platform libm/SIMD acosh/acoshf; near x=1 sensitive to libm accuracy.",
        libm_dependent=True,
        eval_class="ulp",
        max_ulps=4,
    ),
    "arctanh": _math_meta(
        category="inverse_hyperbolic",
        complexity="medium (libm atanh, poles at +/-1)",
        domain_caveats=(
            "Domain |x| < 1; arctanh(+/-1)=+/-inf (divide-by-zero warning); "
            "|x|>1 or +/-inf -> nan (invalid warning); arctanh(+/-0)=+/-0."
        ),
        caveats="Platform libm/SIMD atanh/atanhf; accuracy degrades near +/-1.",
        libm_dependent=True,
        eval_class="ulp",
        max_ulps=4,
    ),
    "reciprocal": _math_meta(
        category="arithmetic",
        complexity="low (IEEE-754 division 1/x)",
        domain_caveats=(
            "x=+/-0 -> +/-inf (divide-by-zero warning); subnormal x may "
            "overflow to +/-inf; reciprocal(+/-inf)=+/-0; sign preserved."
        ),
        caveats="IEEE division is correctly rounded; exact for finite normal results.",
        libm_dependent=False,
        eval_class="exact",
        max_ulps=0,
    ),
    "abs": _math_meta(
        category="bitwise_ieee",
        complexity="low (clear sign bit / fabs)",
        domain_caveats=(
            "abs(-0)=+0; abs(+/-inf)=+inf; abs(nan)=nan with sign bit cleared."
        ),
        caveats="Bit-level sign clear; finite/inf outputs exact across IEEE platforms.",
        libm_dependent=False,
        eval_class="exact",
        max_ulps=0,
    ),
    "sign": _math_meta(
        category="selection",
        complexity="low (comparison/selection)",
        domain_caveats=(
            "sign(x) is -1, +0, or +1 for finite nonzero/zero; sign(+/-0)=+0 "
            "(NumPy 2.5.5 returns positive zero for -0.0); sign(+/-inf)=+/-1; "
            "sign(nan)=nan."
        ),
        caveats="Exact value contract for canonical NaN; NaN sign/payload not preserved.",
        libm_dependent=False,
        eval_class="exact",
        max_ulps=0,
    ),
    "floor": _math_meta(
        category="rounding",
        complexity="low (IEEE floor)",
        domain_caveats=(
            "All finite/infinite inputs; floor(-0)=-0; floor(+/-inf)=+/-inf; "
            "floor(nan)=nan; integer-valued inputs unchanged."
        ),
        caveats="Exact rounding operation, no libm transcendental dependence.",
        libm_dependent=False,
        eval_class="exact",
        max_ulps=0,
    ),
    "ceil": _math_meta(
        category="rounding",
        complexity="low (IEEE ceil)",
        domain_caveats=(
            "All finite/infinite inputs; ceil(-0)=-0; ceil(+/-inf)=+/-inf; "
            "ceil(nan)=nan."
        ),
        caveats="Exact rounding operation, no libm transcendental dependence.",
        libm_dependent=False,
        eval_class="exact",
        max_ulps=0,
    ),
    "trunc": _math_meta(
        category="rounding",
        complexity="low (truncate toward zero)",
        domain_caveats=(
            "All finite/infinite inputs; trunc(-0)=-0; trunc(+/-inf)=+/-inf; "
            "trunc(nan)=nan."
        ),
        caveats="Exact rounding operation, no libm transcendental dependence.",
        libm_dependent=False,
        eval_class="exact",
        max_ulps=0,
    ),
    "rint": _math_meta(
        category="rounding",
        complexity="low (round to nearest, ties to even)",
        domain_caveats=(
            "All finite/infinite inputs under round-to-nearest-even; rint(-0)="
            "-0; rint(+/-inf)=+/-inf; rint(nan)=nan; ties like 0.5->0, 1.5->2, "
            "2.5->2."
        ),
        caveats="Requires default IEEE round-to-nearest-even mode; exact on pinned platforms.",
        libm_dependent=False,
        eval_class="exact",
        max_ulps=0,
    ),
    "deg2rad": _math_meta(
        category="conversion",
        complexity="low (constant multiply by pi/180)",
        domain_caveats=(
            "All real inputs; +/-inf and nan propagate; overflow only near max "
            "finite input."
        ),
        caveats=(
            "NumPy computes x*(pi/180) with a compiled constant; exact on the "
            "pinned platform, allow <=1 ULP if constant rounding differs."
        ),
        libm_dependent=False,
        eval_class="near-exact",
        max_ulps=1,
    ),
    "rad2deg": _math_meta(
        category="conversion",
        complexity="low (constant multiply by 180/pi)",
        domain_caveats=(
            "All real inputs; +/-inf and nan propagate; overflow only near max "
            "finite input."
        ),
        caveats=(
            "NumPy computes x*(180/pi) with a compiled constant; exact on the "
            "pinned platform, allow <=1 ULP if constant rounding differs."
        ),
        libm_dependent=False,
        eval_class="near-exact",
        max_ulps=1,
    ),
    "square": _math_meta(
        category="arithmetic",
        complexity="low (IEEE multiply x*x)",
        domain_caveats=(
            "Overflows to +inf for large |x|; square(+/-0)=+0; square(+/-inf)="
            "+inf; square(nan)=nan."
        ),
        caveats="Single IEEE multiplication, correctly rounded and cross-platform exact.",
        libm_dependent=False,
        eval_class="exact",
        max_ulps=0,
    ),
}

MATH_BINARY_METADATA = {
    "power": _math_meta(
        category="power",
        complexity="high (libm pow, many special-case branches)",
        domain_caveats=(
            "General pow overloads: negative base with non-integer exponent -> "
            "nan (invalid warning); 0**negative -> +inf (divide-by-zero "
            "warning); 0**0=1; +/-inf/nan follow NumPy special-case table; "
            "overflow/underflow possible."
        ),
        caveats="Platform libm/SIMD pow/powf; special-case values/signs are contractual, finite results <=4 ULP.",
        libm_dependent=True,
        eval_class="ulp",
        max_ulps=4,
    ),
    "float_power": _math_meta(
        category="power",
        complexity="high (float_power; always float64 in NumPy 2.5.5)",
        domain_caveats=(
            "Same special-case rules as power; inputs are converted to float64 "
            "before evaluation. NumPy 2.5.5 returns float64 even for float32 "
            "inputs."
        ),
        caveats=(
            "Platform libm pow; float32 input dtype is recorded as the input "
            "dtype while output_dtype is float64 (upcast is part of the "
            "contract). Results <=4 ULP."
        ),
        libm_dependent=True,
        eval_class="ulp",
        max_ulps=4,
        result_dtype_rule="always float64 (NumPy float_power upcasts float32 inputs)",
    ),
    "hypot": _math_meta(
        category="algebraic",
        complexity="medium (libm hypot, overflow-safe scaling)",
        domain_caveats=(
            "Avoids intermediate overflow/underflow; hypot(+/-inf, y)=+inf even "
            "when y is nan; both +/-0 -> +0; nan otherwise propagates."
        ),
        caveats="Platform libm hypot/hypotf; finite outputs <=4 ULP.",
        libm_dependent=True,
        eval_class="ulp",
        max_ulps=4,
    ),
    "arctan2": _math_meta(
        category="inverse_trigonometric",
        complexity="high (libm atan2 branch cuts and signed-zero quadrant rules)",
        domain_caveats=(
            "All finite/infinite pairs; any nan operand -> nan; signed "
            "zeros determine +/-0 vs +/-pi and +/-pi/2 on the branch cuts; "
            "(+/-inf,+/-inf) -> +/-pi/4 or +/-3pi/4 per sign rules."
        ),
        caveats="Platform libm/SIMD atan2; branch-cut special values are exact contracts.",
        libm_dependent=True,
        eval_class="ulp",
        max_ulps=4,
    ),
    "maximum": _math_meta(
        category="selection",
        complexity="low (comparison-based NaN-propagating maximum)",
        domain_caveats=(
            "NaN in either operand propagates (canonical NaN output); signed "
            "zeros compare equal and NumPy returns the second operand on ties "
            "(e.g. maximum(-0,+0)=+0, maximum(+0,-0)=+0 in 2.5.5); +/-inf "
            "compare normally."
        ),
        caveats="Exact value/sign contract on the pinned build; NaN payload/sign not portable.",
        libm_dependent=False,
        eval_class="exact",
        max_ulps=0,
    ),
    "minimum": _math_meta(
        category="selection",
        complexity="low (comparison-based NaN-propagating minimum)",
        domain_caveats=(
            "NaN in either operand propagates; signed-zero ties follow NumPy "
            "selection order; +/-inf compare normally."
        ),
        caveats="Exact value/sign contract on the pinned build; NaN payload/sign not portable.",
        libm_dependent=False,
        eval_class="exact",
        max_ulps=0,
    ),
    "fmax": _math_meta(
        category="selection",
        complexity="low (NaN-ignoring maximum)",
        domain_caveats=(
            "fmax(nan, x)=x and fmax(x, nan)=x for non-NaN x; both NaN -> nan; "
            "signed-zero tie selection follows NumPy 2.5.5; +/-inf compare normally."
        ),
        caveats="Exact value/sign contract; NaN payload/sign not portable.",
        libm_dependent=False,
        eval_class="exact",
        max_ulps=0,
    ),
    "fmin": _math_meta(
        category="selection",
        complexity="low (NaN-ignoring minimum)",
        domain_caveats=(
            "fmin(nan, x)=x and fmin(x, nan)=x for non-NaN x; both NaN -> nan; "
            "signed-zero tie selection follows NumPy 2.5.5."
        ),
        caveats="Exact value/sign contract; NaN payload/sign not portable.",
        libm_dependent=False,
        eval_class="exact",
        max_ulps=0,
    ),
    "copysign": _math_meta(
        category="bitwise_ieee",
        complexity="low (bit-level sign transfer)",
        domain_caveats=(
            "Result magnitude is |a| and sign comes from b, including signed "
            "zeros and NaNs: copysign(nan, -1) has negative sign bit; "
            "copysign(1, -0)=-1."
        ),
        caveats="Bit-level sign copy for canonical values; exact across IEEE platforms.",
        libm_dependent=False,
        eval_class="exact",
        max_ulps=0,
    ),
    "remainder": _math_meta(
        category="modular",
        complexity="medium (fmod plus floor adjustment; libm-dependent)",
        domain_caveats=(
            "Result has sign of divisor; divisor +/-0 -> nan (NumPy 2.5.5 emits "
            "no RuntimeWarning for this scalar case); infinite/nan operand "
            "pairs follow NumPy's special-case table; signed zero of the result "
            "is captured in hex and overflow/underflow warnings are recorded."
        ),
        caveats=(
            "Uses libm fmod/floor_adjust; likely 0 ULP on IEEE fmod but allow "
            "<=4 ULP across libm implementations. NumPy mod is the same ufunc "
            "object as remainder."
        ),
        libm_dependent=True,
        eval_class="ulp",
        max_ulps=4,
    ),
    "mod": _math_meta(
        category="modular",
        complexity="medium (alias of np.remainder ufunc)",
        domain_caveats=(
            "np.mod is np.remainder (same ufunc object in NumPy 2.5.5); sign of "
            "divisor, divisor-zero nan rules, and signed-zero results match remainder."
        ),
        caveats="Replayed via np.mod; warning messages may say 'remainder' because NumPy aliases the ufunc.",
        libm_dependent=True,
        eval_class="ulp",
        max_ulps=4,
    ),
    "divmod": _math_meta(
        category="modular",
        complexity="medium (two-output floor quotient + remainder ufunc)",
        domain_caveats=(
            "Returns (quotient, remainder) with quotient=floor(a/b) and "
            "remainder=a-quotient*b (sign of divisor); divisor +/-0 -> quotient "
            "+/-inf and remainder nan (NumPy records divide-by-zero warning; "
            "exact per-case warning list is stored); special inf/nan rules "
            "captured in vectors."
        ),
        caveats=(
            "Two outputs serialized as output_hex=[quotient_hex, remainder_hex] "
            "with output_names=[quotient, remainder]; tolerance <=4 ULP and exact "
            "special-case contracts."
        ),
        libm_dependent=True,
        eval_class="ulp",
        max_ulps=4,
        output_form="pair",
        output_names=["quotient", "remainder"],
    ),
    "logaddexp": _math_meta(
        category="log-sum-exp",
        complexity="medium (stable log(exp(a)+exp(b)) via log1p/exp)",
        domain_caveats=(
            "Stable across finite ranges (logaddexp(x,x)=x+ln2, no overflow for "
            "normal finite x); logaddexp(-inf,-inf)=-inf; +inf dominates; nan "
            "propagates unless paired with +inf per NumPy rule table."
        ),
        caveats="Platform libm exp/log1p and branch ordering; <=4 ULP.",
        libm_dependent=True,
        eval_class="ulp",
        max_ulps=4,
    ),
    "logaddexp2": _math_meta(
        category="log-sum-exp",
        complexity="medium (stable base-2 log(2**a+2**b) via log1p/log2)",
        domain_caveats=(
            "Stable base-2 variant; logaddexp2(-inf,-inf)=-inf; +inf dominates; "
            "nan propagates per rule table; finite large inputs avoid overflow."
        ),
        caveats="Platform libm exp2/log1p/log2 and branch ordering; <=4 ULP.",
        libm_dependent=True,
        eval_class="ulp",
        max_ulps=4,
    ),
}


MATH_UNARY_GRID_SPECS = {
    "exp": [("linear", -10.0, 10.0, 12), ("linear", -700.0, 700.0, 8)],
    "exp2": [("linear", -10.0, 10.0, 12), ("linear", -1000.0, 1000.0, 8)],
    "expm1": [("linear", -10.0, 10.0, 12), ("linear", -700.0, 700.0, 8)],
    "log": [("log", "tiny", "max", 8), ("linear", 0.001, 10.0, 8)],
    "log2": [("log", "tiny", "max", 8), ("linear", 0.001, 10.0, 8)],
    "log10": [("log", "tiny", "max", 8), ("linear", 0.001, 10.0, 8)],
    "log1p": [("linear", -0.999999, 100.0, 12), ("log", 1e-12, 1e8, 6)],
    "sqrt": [("log", "tiny", "max", 8), ("linear", 0.0, 100.0, 8)],
    "cbrt": [("linear", -100.0, 100.0, 10), ("log_signed", "tiny", "max", 8)],
    "sin": [("linear", -math.pi, math.pi, 12), ("linear", -100.0, 100.0, 8)],
    "cos": [("linear", -math.pi, math.pi, 12), ("linear", -100.0, 100.0, 8)],
    "tan": [("linear", -math.pi, math.pi, 12), ("linear", -100.0, 100.0, 8)],
    "arcsin": [("linear", -1.0, 1.0, 12)],
    "arccos": [("linear", -1.0, 1.0, 12)],
    "arctan": [("linear", -10.0, 10.0, 12), ("log_signed", 1e-8, 1e8, 6)],
    "sinh": [("linear", -10.0, 10.0, 12), ("linear", -100.0, 100.0, 6)],
    "cosh": [("linear", -10.0, 10.0, 12), ("linear", -100.0, 100.0, 6)],
    "tanh": [("linear", -10.0, 10.0, 12), ("linear", -100.0, 100.0, 6)],
    "arcsinh": [("linear", -10.0, 10.0, 12), ("log_signed", "tiny", "max", 6)],
    "arccosh": [("linear", 1.0, 100.0, 10), ("log", 1.0, "max", 8)],
    "arctanh": [("linear", -1.0, 1.0, 12)],
    "reciprocal": [("linear", -10.0, 10.0, 12), ("log_signed", "tiny", "max", 8)],
    "abs": [("linear", -100.0, 100.0, 12), ("linear", -2.5, 2.5, 8)],
    "sign": [("linear", -100.0, 100.0, 12), ("linear", -1.0, 1.0, 8)],
    "floor": [("linear", -100.0, 100.0, 12), ("linear", -2.5, 2.5, 8)],
    "ceil": [("linear", -100.0, 100.0, 12), ("linear", -2.5, 2.5, 8)],
    "trunc": [("linear", -100.0, 100.0, 12), ("linear", -2.5, 2.5, 8)],
    "rint": [("linear", -100.0, 100.0, 12), ("linear", -2.5, 2.5, 8)],
    "deg2rad": [("linear", -360.0, 360.0, 12), ("linear", -10.0, 10.0, 8)],
    "rad2deg": [("linear", -360.0, 360.0, 12), ("linear", -10.0, 10.0, 8)],
    "square": [("linear", -100.0, 100.0, 12), ("linear", -1e8, 1e8, 8)],
}

MATH_UNARY_EXPLICIT_VALUES = {
    "exp": [709.0, 710.0, -745.0, -746.0, math.log(2.0), 0.6931471805599453],
    "exp2": [1024.0, 1023.0, -1074.0, -1075.0, 128.0, -150.0],
    "expm1": [709.0, 710.0, -745.0, -746.0, 1e-8, -1e-8],
    "log": [1e-30, 1e-10, 1e-4, 0.5, 2.0, 10.0, 1e10, 1e30],
    "log2": [1e-30, 1e-10, 1e-4, 0.5, 2.0, 10.0, 1e10, 1e30],
    "log10": [1e-30, 1e-10, 1e-4, 0.5, 2.0, 10.0, 1e10, 1e30],
    "log1p": [-0.999999999, -0.5, -0.1, -1e-8, 1e-8, 0.1, 0.5, 1.0, 10.0, 1e8],
    "sqrt": [1e-30, 1e-16, 0.25, 0.5, 2.0, 4.0, 1e16, 1e30],
    "cbrt": [-1e30, -1.0, -0.5, 0.5, 1.0, 1e30],
    "sin": [math.pi / 2, math.pi / 4, math.pi / 6, 3 * math.pi / 2, 2 * math.pi, -math.pi / 2, 1e7, -1e7, 1e15],
    "cos": [math.pi / 2, math.pi / 4, math.pi / 6, 3 * math.pi / 2, 2 * math.pi, -math.pi / 2, 1e7, -1e7, 1e15],
    "tan": [math.pi / 2, math.pi / 4, math.pi / 6, 3 * math.pi / 2, 2 * math.pi, -math.pi / 2, 1e7, -1e7, 1e15],
    "arcsin": [-0.999999, -0.75, -0.25, 0.25, 0.75, 0.999999],
    "arccos": [-0.999999, -0.75, -0.25, 0.25, 0.75, 0.999999],
    "arctan": [-1e30, -10.0, -1.0, 1.0, 10.0, 1e30],
    "sinh": [-710.0, -100.0, -20.0, 20.0, 100.0, 710.0],
    "cosh": [-710.0, -100.0, -20.0, 20.0, 100.0, 710.0],
    "tanh": [-20.0, -10.0, -1.0, 1.0, 10.0, 20.0],
    "arcsinh": [-1e30, -10.0, 10.0, 1e30],
    "arccosh": [1.0, 1.0000001, 1.0001, 2.0, 10.0, 1e6, 1e30],
    "arctanh": [-0.999999, -0.9, -0.75, -0.5, 0.5, 0.75, 0.9, 0.999999],
    "reciprocal": [-1e30, -1e-30, 1e-30, 1e30],
    "abs": [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5],
    "sign": [-2.5, -0.5, 0.5, 2.5],
    "floor": [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5],
    "ceil": [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5],
    "trunc": [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5],
    "rint": [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 4503599627370497.0, -4503599627370497.0],
    "deg2rad": [-180.0, -90.0, -45.0, 30.0, 45.0, 90.0, 180.0, 1e8],
    "rad2deg": [-180.0, -90.0, -45.0, 30.0, 45.0, 90.0, 180.0, 1e8],
    "square": [-1e19, -1e8, -1.0, 1.0, 1e8, 1e19],
}

MATH_BINARY_GRID_SPECS = {
    "power": [
        ("pair", ("linear", -10.0, 10.0), ("linear", -5.0, 5.0), 16),
        ("pair", ("log", 1e-8, 1e8), ("linear", -10.0, 10.0), 12),
    ],
    "float_power": [
        ("pair", ("linear", -10.0, 10.0), ("linear", -5.0, 5.0), 16),
        ("pair", ("log", 1e-8, 1e8), ("linear", -10.0, 10.0), 12),
    ],
    "hypot": [
        ("pair", ("linear", -100.0, 100.0), ("linear", -100.0, 100.0), 12),
        ("pair", ("log_signed", "tiny", "sqrtmax"), ("log_signed", "tiny", "sqrtmax"), 8),
    ],
    "arctan2": [
        ("pair", ("linear", -10.0, 10.0), ("linear", -10.0, 10.0), 16),
        ("pair", ("log_signed", 1e-8, 1e8), ("log_signed", 1e-8, 1e8), 8),
    ],
    "maximum": [
        ("pair", ("linear", -100.0, 100.0), ("linear", -100.0, 100.0), 16),
    ],
    "minimum": [
        ("pair", ("linear", -100.0, 100.0), ("linear", -100.0, 100.0), 16),
    ],
    "fmax": [
        ("pair", ("linear", -100.0, 100.0), ("linear", -100.0, 100.0), 16),
    ],
    "fmin": [
        ("pair", ("linear", -100.0, 100.0), ("linear", -100.0, 100.0), 16),
    ],
    "copysign": [
        ("pair", ("linear", -100.0, 100.0), ("linear", -100.0, 100.0), 16),
        ("pair", ("log_signed", "tiny", "max"), ("log_signed", "tiny", "max"), 6),
    ],
    "remainder": [
        ("pair", ("linear", -10.0, 10.0), ("linear", -10.0, 10.0), 16),
        ("pair", ("linear", 0.001, 100.0), ("linear", 0.001, 100.0), 8),
    ],
    "mod": [
        ("pair", ("linear", -10.0, 10.0), ("linear", -10.0, 10.0), 16),
        ("pair", ("linear", 0.001, 100.0), ("linear", 0.001, 100.0), 8),
    ],
    "divmod": [
        ("pair", ("linear", -10.0, 10.0), ("linear", -10.0, 10.0), 16),
        ("pair", ("linear", 0.001, 100.0), ("linear", 0.001, 100.0), 8),
    ],
    "logaddexp": [
        ("pair", ("linear", -50.0, 50.0), ("linear", -50.0, 50.0), 12),
        ("pair", ("linear", -700.0, 700.0), ("linear", -700.0, 700.0), 8),
    ],
    "logaddexp2": [
        ("pair", ("linear", -50.0, 50.0), ("linear", -50.0, 50.0), 12),
        ("pair", ("linear", -700.0, 700.0), ("linear", -700.0, 700.0), 8),
    ],
}

MATH_BINARY_EXPLICIT_PAIRS = {
    "power": [
        (2.0, 10.0),
        (2.0, -1.0),
        (-2.0, 3.0),
        (-2.0, 0.5),
        (-1.0, 0.5),
        (0.0, -1.0),
        (0.0, 0.0),
        (1.0, 1e8),
        (1e8, 2.0),
        (2.0, 1024.0),
        (-0.0, 3.0),
        (-0.0, -2.0),
    ],
    "float_power": [
        (2.0, 10.0),
        (2.0, -1.0),
        (-2.0, 3.0),
        (-2.0, 0.5),
        (-1.0, 0.5),
        (0.0, -1.0),
        (0.0, 0.0),
        (1.0, 1e8),
        (1e8, 2.0),
        (2.0, 1024.0),
        (-0.0, 3.0),
        (-0.0, -2.0),
    ],
    "hypot": [(3.0, 4.0), (-3.0, 4.0), (1e30, 1e30), (1e-30, 1e-30)],
    "arctan2": [
        (1.0, 1.0),
        (1.0, -1.0),
        (-1.0, 1.0),
        (-1.0, -1.0),
        (0.0, 1.0),
        (1.0, 0.0),
        (-0.0, 1.0),
        (1.0, -0.0),
        (0.0, -1.0),
        (-1.0, 0.0),
        (-0.0, -1.0),
        (-1.0, -0.0),
    ],
    "maximum": [(-0.0, 0.0), (0.0, -0.0), (1.0, 1.0), (-1.0, -1.0)],
    "minimum": [(-0.0, 0.0), (0.0, -0.0), (1.0, 1.0), (-1.0, -1.0)],
    "fmax": [(-0.0, 0.0), (0.0, -0.0), (1.0, 1.0), (-1.0, -1.0)],
    "fmin": [(-0.0, 0.0), (0.0, -0.0), (1.0, 1.0), (-1.0, -1.0)],
    "copysign": [(-0.0, 1.0), (0.0, -1.0), (-1.0, 0.0), (1.0, -0.0), (2.0, -0.0)],
    "remainder": [
        (5.0, 3.0),
        (-5.0, 3.0),
        (5.0, -3.0),
        (-5.0, -3.0),
        (1.0, 0.3),
        (-1.0, 0.3),
        (0.0, 5.0),
        (-0.0, 5.0),
        (2.5, 0.5),
        (1e8, 3.0),
    ],
    "mod": [
        (5.0, 3.0),
        (-5.0, 3.0),
        (5.0, -3.0),
        (-5.0, -3.0),
        (1.0, 0.3),
        (-1.0, 0.3),
        (0.0, 5.0),
        (-0.0, 5.0),
        (2.5, 0.5),
        (1e8, 3.0),
    ],
    "divmod": [
        (5.0, 3.0),
        (-5.0, 3.0),
        (5.0, -3.0),
        (-5.0, -3.0),
        (1.0, 0.3),
        (-1.0, 0.3),
        (0.0, 5.0),
        (-0.0, 5.0),
        (2.5, 0.5),
        (1e8, 3.0),
    ],
    "logaddexp": [
        (1000.0, 1000.0),
        (-1000.0, -1000.0),
        (1000.0, -1000.0),
        (0.0, 0.0),
        (-0.0, -0.0),
    ],
    "logaddexp2": [
        (1000.0, 1000.0),
        (-1000.0, -1000.0),
        (1000.0, -1000.0),
        (0.0, 0.0),
        (-0.0, -0.0),
    ],
}

MATH_BINARY_CURATED_SPECIAL_PAIRS = [
    ("pos_zero", "pos_zero"),
    ("pos_zero", "neg_zero"),
    ("neg_zero", "pos_zero"),
    ("neg_zero", "neg_zero"),
    ("one", "pos_zero"),
    ("one", "neg_zero"),
    ("neg_one", "pos_zero"),
    ("nan", "one"),
    ("one", "nan"),
    ("nan", "nan"),
    ("nan", "pos_inf"),
    ("pos_inf", "one"),
    ("neg_inf", "one"),
    ("pos_inf", "pos_inf"),
    ("neg_inf", "neg_inf"),
    ("pos_inf", "neg_inf"),
    ("subnormal", "two"),
    ("two", "subnormal"),
    ("subnormal", "neg_half"),
    ("one", "ten"),
    ("ten", "one"),
    ("neg_one", "half"),
    ("half", "neg_one"),
    ("large_1e8", "large_1e8"),
    ("tiny_1e-8", "tiny_1e-8"),
    ("pi", "e"),
    ("e", "pi"),
]


def _math_resolve_bound(dtype, bound):
    if isinstance(bound, str):
        fi = np.finfo(dtype)
        if bound == "tiny":
            return float(fi.tiny)
        if bound == "max":
            return float(fi.max) * 0.5
        if bound == "sqrtmax":
            return math.sqrt(float(fi.max)) * 0.5
        raise ValueError(f"unknown math grid bound token: {bound!r}")
    return float(bound)


def _math_seed(label: str) -> int:
    return int.from_bytes(
        hashlib.sha256(label.encode("ascii")).digest()[:8], "little"
    )


def _math_sample_spec(rng, dtype, mode: str, lo_b, hi_b, count: int) -> list[float]:
    lo = _math_resolve_bound(dtype, lo_b)
    hi = _math_resolve_bound(dtype, hi_b)
    if lo > hi:
        raise ValueError(f"math grid bound order invalid: {lo} > {hi}")
    if mode == "linear":
        return [float(x) for x in rng.uniform(lo, hi, size=count)]
    if mode == "log":
        llo = math.log(lo)
        lhi = math.log(hi)
        out = []
        for e in rng.uniform(llo, lhi, size=count):
            mag = math.exp(float(e))
            out.append(min(max(mag, lo), hi))
        return out
    if mode == "log_signed":
        llo = math.log(lo)
        lhi = math.log(hi)
        mags = []
        for e in rng.uniform(llo, lhi, size=count):
            mag = math.exp(float(e))
            mags.append(min(max(mag, lo), hi))
        signs = rng.integers(0, 2, size=count)
        return [(-m if int(s) == 0 else m) for m, s in zip(mags, signs)]
    raise ValueError(f"unknown math grid mode: {mode!r}")


def _math_capture_call(func, args):
    with np.errstate(all="warn"), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = func(*args)
    warning_list = [
        f"{w.category.__name__}: {w.message}" for w in caught
    ]
    return result, warning_list


def _math_unary_cases(name: str) -> dict[str, list[dict]]:
    fn = getattr(np, name)
    by_dtype = {}
    for dtype_name in ("float64", "float32"):
        dt = _math_dtype(dtype_name)
        cases = []
        seen = set()

        def add_case(x, input_kind, label):
            x = dt(x)
            h = _math_scalar_hex(dtype_name, x)
            if h in seen:
                return
            seen.add(h)
            result, warns = _math_capture_call(fn, (x,))
            out_dtype = _math_dtype_name(result.dtype)
            cases.append(
                {
                    "function": name,
                    "kind": "unary",
                    "dtype": dtype_name,
                    "output_dtype": out_dtype,
                    "input_kind": input_kind,
                    "input_label": label,
                    "input_hex": h,
                    "output_hex": _math_scalar_hex(out_dtype, result),
                    "warnings": warns,
                }
            )

        for label, value, _in_hex in _math_special_inputs(dtype_name):
            add_case(value, "special", label)
        for idx, value in enumerate(MATH_UNARY_EXPLICIT_VALUES[name]):
            add_case(value, "edge", f"edge_{idx}")
        rng = np.random.default_rng(_math_seed(f"unary:{name}:{dtype_name}"))
        for idx, value in enumerate(
            _math_grid_values(name, dtype_name, dt, rng)
        ):
            add_case(value, "grid", f"grid_{idx}")
        by_dtype[dtype_name] = cases
    return by_dtype


def _math_grid_values(name: str, dtype_name: str, dtype, rng) -> list[float]:
    values = []
    for mode, lo, hi, count in MATH_UNARY_GRID_SPECS[name]:
        values.extend(_math_sample_spec(rng, dtype, mode, lo, hi, count))
    return values


def _math_binary_cases(name: str) -> dict[str, list[dict]]:
    fn = getattr(np, name)
    by_dtype = {}
    for dtype_name in ("float64", "float32"):
        dt = _math_dtype(dtype_name)
        cases = []
        seen = set()
        special_rows = _math_special_inputs(dtype_name)
        special_values = {label: value for label, value, _h in special_rows}
        two_value = _math_special_value(dtype_name, 2.0)

        def add_case(a, b, input_kind, label):
            x = dt(a)
            y = dt(b)
            ha = _math_scalar_hex(dtype_name, x)
            hb = _math_scalar_hex(dtype_name, y)
            pair = (ha, hb)
            if pair in seen:
                return
            seen.add(pair)
            result, warns = _math_capture_call(fn, (x, y))
            if name == "divmod":
                assert isinstance(result, tuple) and len(result) == 2
                out_dtype = _math_dtype_name(result[0].dtype)
                assert _math_dtype_name(result[1].dtype) == out_dtype
                output_hex = [
                    _math_scalar_hex(out_dtype, result[0]),
                    _math_scalar_hex(out_dtype, result[1]),
                ]
            else:
                out_dtype = _math_dtype_name(result.dtype)
                output_hex = _math_scalar_hex(out_dtype, result)
            cases.append(
                {
                    "function": name,
                    "kind": "binary",
                    "dtype": dtype_name,
                    "output_dtype": out_dtype,
                    "input_kind": input_kind,
                    "input_label": label,
                    "input_a_hex": ha,
                    "input_b_hex": hb,
                    "output_hex": output_hex,
                    "warnings": warns,
                }
            )

        for label, value, _h in special_rows:
            add_case(value, two_value, "special", f"{label},two")
            add_case(two_value, value, "special", f"two,{label}")
        for left_label, right_label in MATH_BINARY_CURATED_SPECIAL_PAIRS:
            if left_label not in special_values or right_label not in special_values:
                raise KeyError((name, left_label, right_label))
            add_case(
                special_values[left_label],
                special_values[right_label],
                "special",
                f"{left_label},{right_label}",
            )
        for idx, (a, b) in enumerate(MATH_BINARY_EXPLICIT_PAIRS[name]):
            add_case(a, b, "edge", f"edge_{idx}")
        rng = np.random.default_rng(_math_seed(f"binary:{name}:{dtype_name}"))
        grid_pairs = []
        for _mode, a_spec, b_spec, count in MATH_BINARY_GRID_SPECS[name]:
            avals = _math_sample_spec(
                rng, dt, a_spec[0], a_spec[1], a_spec[2], count
            )
            bvals = _math_sample_spec(
                rng, dt, b_spec[0], b_spec[1], b_spec[2], count
            )
            grid_pairs.extend(zip(avals, bvals))
        for idx, (a, b) in enumerate(grid_pairs):
            add_case(a, b, "grid", f"grid_{idx}")
        by_dtype[dtype_name] = cases
    return by_dtype


def _math_special_availability() -> dict:
    probes = {}
    for name in MATH_SPECIAL_PROBES:
        obj = getattr(np, name, None)
        probes[name] = {
            "present": obj is not None,
            "python_type": type(obj).__name__ if obj is not None else None,
        }
    available = [
        name for name in MATH_SPECIAL_FUNCTION_NAMES if probes[name]["present"]
    ]
    special_module_present = probes["special"]["present"]
    euler_gamma_hex = (
        _math_scalar_hex("float64", np.euler_gamma)
        if hasattr(np, "euler_gamma")
        else None
    )
    if available or special_module_present:
        note = (
            "Public special functions were detected in this NumPy build; "
            "extend generate_vectors.py to add dedicated vector sections."
        )
    else:
        note = (
            "NumPy 2.5.5 core exposes no public np.erf, np.erfc, np.gamma, "
            "np.lgamma ufuncs and no np.special module; scipy is not part of "
            "the pinned oracle environment. np.euler_gamma is the only related "
            "public constant. Special-function vectors are therefore absent "
            "from this file (0 cases) rather than approximated."
        )
    return {
        "status": "present" if (available or special_module_present) else "unavailable_in_numpy_2_5_5",
        "checked_functions": list(MATH_SPECIAL_FUNCTION_NAMES),
        "available_functions": available,
        "probes": probes,
        "euler_gamma_hex": euler_gamma_hex,
        "note": note,
    }


def gen_math_functions_vectors() -> dict:
    special_inputs = {}
    for dtype_name in ("float64", "float32"):
        special_inputs[dtype_name] = [
            {"label": label, "input_hex": h}
            for label, _value, h in _math_special_inputs(dtype_name)
        ]

    unary = {}
    total_warning_cases = 0
    total_cases = 0
    dtype_cases = {"float64": 0, "float32": 0}
    for name in MATH_UNARY_FUNCTIONS:
        meta = MATH_UNARY_METADATA[name]
        by_dtype = _math_unary_cases(name)
        cases = by_dtype["float64"] + by_dtype["float32"]
        warning_cases = sum(1 for c in cases if c["warnings"])
        total_warning_cases += warning_cases
        total_cases += len(cases)
        for dtype_name in ("float64", "float32"):
            dtype_cases[dtype_name] += len(by_dtype[dtype_name])
        unary[name] = {
            "metadata": meta,
            "cases": cases,
        }

    binary = {}
    for name in MATH_BINARY_FUNCTIONS:
        meta = MATH_BINARY_METADATA[name]
        by_dtype = _math_binary_cases(name)
        cases = by_dtype["float64"] + by_dtype["float32"]
        warning_cases = sum(1 for c in cases if c["warnings"])
        total_warning_cases += warning_cases
        total_cases += len(cases)
        for dtype_name in ("float64", "float32"):
            dtype_cases[dtype_name] += len(by_dtype[dtype_name])
        binary[name] = {
            "metadata": meta,
            "cases": cases,
        }

    special = _math_special_availability()
    coverage = {
        "unary_functions": len(MATH_UNARY_FUNCTIONS),
        "binary_functions": len(MATH_BINARY_FUNCTIONS),
        "unary_cases": sum(len(v["cases"]) for v in unary.values()),
        "binary_cases": sum(len(v["cases"]) for v in binary.values()),
        "total_cases": total_cases,
        "float64_cases": dtype_cases["float64"],
        "float32_cases": dtype_cases["float32"],
        "warning_cases": total_warning_cases,
        "special_function_cases": 0,
        "special_function_available": special["status"] == "present",
    }
    return {
        "schema_version": 1,
        "numpy_version": np.__version__,
        "description": (
            "Deterministic NumPy 2.5.5 oracle vectors for unary/binary "
            "elementary math ufuncs on float32/float64, with special-value "
            "inputs, domain-appropriate seeded grids, exact IEEE hex "
            "input/output bits, and captured RuntimeWarning presence/messages."
        ),
        "encoding": {
            "input_hex": (
                "Fixed-width IEEE-754 bit pattern, big-endian hex digits: "
                "16 nibbles for float64, 8 nibbles for float32."
            ),
            "output_hex": (
                "Fixed-width IEEE-754 bit pattern in output_dtype; a two-element "
                "list [quotient_hex, remainder_hex] for divmod."
            ),
            "warnings": (
                "List of '<WarningCategory>: <message>' strings captured while "
                "calling the scalar ufunc with np.errstate(all='warn') and "
                "warnings.simplefilter('always'). Empty list means no warning."
            ),
        },
        "tolerance_policy": MATH_TOLERANCE_POLICY,
        "special_inputs": special_inputs,
        "special_functions": special,
        "unary": unary,
        "binary": binary,
        "coverage": coverage,
    }


def render_math_functions_summary(obj: dict) -> str:
    cov = obj["coverage"]
    special = obj["special_functions"]
    lines = [
        "# Elementary / special math function oracle vectors",
        "",
        "Generated by `generate_vectors.py` against NumPy "
        f"{obj['numpy_version']}. Source data: `vectors/math_functions.json` "
        "(schema version 1).",
        "",
        "## Coverage",
        "",
        f"- Unary functions: {cov['unary_functions']} "
        f"({cov['unary_cases']} cases across float64/float32).",
        f"- Binary functions: {cov['binary_functions']} "
        f"({cov['binary_cases']} cases across float64/float32).",
        f"- Total cases: {cov['total_cases']} "
        f"(float64: {cov['float64_cases']}, float32: {cov['float32_cases']}).",
        f"- Cases with captured warnings: {cov['warning_cases']}.",
        f"- Special-function cases: {cov['special_function_cases']} "
        f"(available: {cov['special_function_available']}).",
        "",
        "Each unary/binary function record stores per-function classification "
        "(category, complexity, domain caveats, libm dependence, eval class, "
        "recommended ULP bound) plus per-case records with `function`, `kind`, "
        "input `dtype`, `output_dtype`, `input_kind` "
        "(`special`/`edge`/`grid`), label, exact input/output IEEE bit hex, "
        "and captured `warnings`.",
        "",
        "Input hex uses fixed-width big-endian IEEE-754 bits: 16 hex digits "
        "(`0x...`) for float64 and 8 for float32. `output_hex` uses the case's "
        "`output_dtype`; it is a two-element `[quotient_hex, remainder_hex]` "
        "list for `divmod`. float32 cases are computed by calling the NumPy "
        "ufunc on `np.float32` operands (NumPy `float_power` upcasts float32 "
        "inputs and returns float64, recorded as `output_dtype: float64`).",
        "",
        "## Inputs",
        "",
        "Every unary function includes all special inputs below plus explicit "
        "domain edges and a deterministic seeded grid (seed derived from "
        "SHA-256 of `unary:<name>:<dtype>`). Every binary function includes "
        "`(special, 2)`, `(2, special)`, curated special cross-pairs "
        "(signed zero, NaN, +-inf, subnormal, large/tiny), explicit edges, "
        "and a deterministic seeded pair grid (seed from "
        "`binary:<name>:<dtype>`).",
        "",
        "| dtype | special input | exact hex |",
        "|---|---|---|",
    ]
    for dtype_name in ("float64", "float32"):
        for row in obj["special_inputs"][dtype_name]:
            lines.append(
                f"| `{dtype_name}` | `{row['label']}` | `{row['input_hex']}` |"
            )
    lines.extend(
        [
            "",
            "## Special functions in NumPy 2.5.5",
            "",
            f"Status: `{special['status']}`.",
            "",
            special["note"],
            "",
            "Probed symbols: "
            + ", ".join(
                f"`{name}`={'present' if info['present'] else 'absent'}"
                for name, info in special["probes"].items()
            )
            + ".",
        ]
    )
    if special.get("euler_gamma_hex"):
        lines.append(
            f"`np.euler_gamma` constant (float64 hex): "
            f"`{special['euler_gamma_hex']}`."
        )
    lines.extend(
        [
            "",
            "## Tolerance and exactness policy",
            "",
            "- **Exact** (`recommended_max_ulps: 0`): IEEE bit-level operations "
            "and selections (`abs`, `sign`, `floor`, `ceil`, `trunc`, `rint`, "
            "`reciprocal`, `sqrt` on finite inputs, `square`, `maximum`, "
            "`minimum`, `fmax`, `fmin`, `copysign`) are cross-platform exact "
            "for values and signed zero, except NaN sign/payload bits.",
            "- **Near-exact** (`recommended_max_ulps: 1`): `deg2rad`/`rad2deg` "
            "constant multiplications; exact on the pinned build, allow 1 ULP "
            "if the embedded constant rounds differently.",
            "- **ULP** (`recommended_max_ulps: 4`): libm-dependent elementary/"
            "binary functions (`exp*`, `log*`, trig/hyperbolic/inverse, `cbrt`, "
            "`power`, `float_power`, `hypot`, `arctan2`, `remainder`/`mod`/"
            "`divmod`, `logaddexp*`). Use <=4 ULP against these vectors across "
            "platforms/libms; exact special-case contracts (NaN, +/-inf, +/-0, "
            "overflow to inf, underflow to 0) and warning presence/messages "
            "should still match.",
            "- NaN results are recorded as canonical positive quiet NaNs "
            "(`0x7ff8000000000000` float64, `0x7fc00000` float32) unless an "
            "operation preserves a payload. libm/SIMD platforms may differ in "
            "NaN sign/payload; compare NaNs with `isnan`, not raw bits. Signed "
            "zero (`-0.0` vs `+0.0`) *is* semantically significant and stored "
            "as distinct hex (`0x8000...` vs `0x0000...`).",
            "- Warnings are stored per case as captured `RuntimeWarning` "
            "category/message strings (or empty list), with NumPy errstate "
            "`warn` and Python warning filter `always`. Invalid domains produce "
            "NaN and/or warnings exactly as recorded.",
            "",
            "## Unary functions",
            "",
            "| Function | Category | Complexity | Eval class / max ULP | Libm | f64 cases | f32 cases | Warn cases | Domain / caveats |",
            "|---|---|---|---|---|---:|---:|---:|---|",
        ]
    )
    for name in MATH_UNARY_FUNCTIONS:
        entry = obj["unary"][name]
        meta = entry["metadata"]
        cases = entry["cases"]
        f64 = sum(1 for c in cases if c["dtype"] == "float64")
        f32 = sum(1 for c in cases if c["dtype"] == "float32")
        warns = sum(1 for c in cases if c["warnings"])
        caveat = meta["domain_caveats"].replace("|", "\\|").replace("\n", " ")
        extra = meta["caveats"].replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| `{name}` | {meta['category']} | {meta['complexity']} | "
            f"{meta['eval_class']} / {meta['recommended_max_ulps']} | "
            f"{'yes' if meta['libm_dependent'] else 'no'} | {f64} | {f32} | "
            f"{warns} | {caveat} {extra} |"
        )
    lines.extend(
        [
            "",
            "## Binary functions",
            "",
            "| Function | Category | Complexity | Eval class / max ULP | Libm | f64 cases | f32 cases | Warn cases | Domain / caveats |",
            "|---|---|---|---|---|---:|---:|---:|---|",
        ]
    )
    for name in MATH_BINARY_FUNCTIONS:
        entry = obj["binary"][name]
        meta = entry["metadata"]
        cases = entry["cases"]
        f64 = sum(1 for c in cases if c["dtype"] == "float64")
        f32 = sum(1 for c in cases if c["dtype"] == "float32")
        warns = sum(1 for c in cases if c["warnings"])
        caveat = meta["domain_caveats"].replace("|", "\\|").replace("\n", " ")
        extra = meta["caveats"].replace("|", "\\|").replace("\n", " ")
        if name == "divmod":
            caveat = (
                "output_form=pair, output_names=[quotient, remainder]. "
                + caveat
            )
        lines.append(
            f"| `{name}` | {meta['category']} | {meta['complexity']} | "
            f"{meta['eval_class']} / {meta['recommended_max_ulps']} | "
            f"{'yes' if meta['libm_dependent'] else 'no'} | {f64} | {f32} | "
            f"{warns} | {caveat} {extra} |"
        )
    lines.extend(
        [
            "",
            "## Platform/libm and verification notes",
            "",
            "- Elementary transcendental ufuncs call platform libm (and "
            "CPU-dispatched NumPy SIMD loops on some builds), so finite results "
            "are pinned to this NumPy 2.5.5 Darwin arm64 oracle platform. Use "
            "same-platform replay for bit-identical checks or the per-function "
            "ULP bound above.",
            "- `sqrt`, `reciprocal`, `square`, `abs`, rounding functions, "
            "comparisons/selections (`maximum`/`minimum`/`fmax`/`fmin`), and "
            "`copysign` do not depend on transcendental libm; they are exact "
            "IEEE contracts apart from NaN payload/sign bits.",
            "- `remainder`/`mod`/`divmod` and `logaddexp*` depend on libm "
            "`fmod`/`log1p`/`exp`/`log` kernels and use the ULP class; signed "
            "zeros and special inf/NaN outputs remain exact contracts.",
            "- The JSON stores warning presence and exact warning strings per "
            "case; `verify_math_functions.py` replays every case against the "
            "pinned NumPy 2.5.5 environment and checks hex bits, output dtype, "
            "warnings, coverage metadata, special-function availability, and "
            "byte-identical sync of this document.",
            "",
            "## Reference files (NumPy 2.5.5)",
            "",
            "- `numpy/_core/src/umath/loops_math.dispatch.c.src` and "
            "`loops_umath_fp.dispatch.c.src` (SIMD/libm dispatch for math "
            "ufuncs), `numpy/_core/src/umath/loops.c.src` (scalar loops and "
            "special-case kernels), `numpy/_core/src/umath/umathmodule.c` "
            "(ufunc registration, `float_power` float64 promotion).",
            "- `numpy/_core/src/common/npy_math.c.src` / `npy_math_complex.c.src` "
            "(NumPy math wrappers, degree/radian constants, NaN/inf contracts).",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Output + manifest
# ---------------------------------------------------------------------------


def write_json(path: Path, obj: dict) -> None:
    text = json.dumps(obj, indent=2, ensure_ascii=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def generate_all() -> None:
    if np.__version__ != EXPECTED_NUMPY:
        raise RuntimeError(
            f"NumPy {EXPECTED_NUMPY} required, found {np.__version__}"
        )
    if not ((3, 12) <= sys.version_info[:2] <= (3, 15)):
        raise RuntimeError(
            "Python 3.12-3.15 required, found "
            f"{sys.version_info.major}.{sys.version_info.minor}"
        )

    VECTORS_DIR.mkdir(parents=True, exist_ok=True)
    integers_dtypes_obj, per_dtype = gen_integers_dtypes_vectors()
    continuous_obj, _ = gen_continuous_vectors()
    sampling_obj, _ = gen_sampling_vectors()
    discrete_obj, _ = gen_discrete_vectors()
    extended_obj, _ = gen_extended_vectors()
    bitgenerators_obj, _ = gen_bitgenerator_vectors()
    legacy_obj, _ = gen_legacy_vectors()
    promotion_obj, _ = gen_promotion_vectors()
    array_semantics_obj, _ = gen_array_semantics_vectors()
    math_functions_obj = gen_math_functions_vectors()
    fft_obj = gen_fft_vectors()
    linalg_obj = gen_linalg_vectors()
    files = {
        "seed_sequence.json": gen_seed_sequence_vectors(),
        "pcg64.json": gen_pcg64_vectors(),
        "integers_u64.json": gen_integers_u64_vectors(),
        "integers_dtypes.json": integers_dtypes_obj,
        "continuous.json": continuous_obj,
        "sampling.json": sampling_obj,
        "discrete.json": discrete_obj,
        "extended.json": extended_obj,
        "bitgenerators.json": bitgenerators_obj,
        "legacy.json": legacy_obj,
        "promotion.json": promotion_obj,
        "array_semantics.json": array_semantics_obj,
        "math_functions.json": math_functions_obj,
        "fft.json": fft_obj,
        "linalg.json": linalg_obj,
    }
    for name, obj in files.items():
        write_json(VECTORS_DIR / name, obj)
    (VECTORS_DIR / "INTEGERS_DTYPES.md").write_text(
        render_integers_dtypes_summary(integers_dtypes_obj, per_dtype),
        encoding="utf-8",
    )
    (VECTORS_DIR / "CONTINUOUS.md").write_text(
        render_continuous_summary(continuous_obj),
        encoding="utf-8",
    )
    (VECTORS_DIR / "SAMPLING.md").write_text(
        render_sampling_summary(sampling_obj),
        encoding="utf-8",
    )
    (VECTORS_DIR / "DISCRETE.md").write_text(
        render_discrete_summary(discrete_obj),
        encoding="utf-8",
    )
    (VECTORS_DIR / "EXTENDED.md").write_text(
        render_extended_summary(extended_obj),
        encoding="utf-8",
    )
    (VECTORS_DIR / "BITGENERATORS.md").write_text(
        render_bitgenerator_summary(bitgenerators_obj),
        encoding="utf-8",
    )
    (VECTORS_DIR / "LEGACY.md").write_text(
        render_legacy_summary(legacy_obj),
        encoding="utf-8",
    )
    (VECTORS_DIR / "PROMOTION.md").write_text(
        render_promotion_summary(promotion_obj),
        encoding="utf-8",
    )
    (VECTORS_DIR / "ARRAY_SEMANTICS.md").write_text(
        render_array_semantics_summary(array_semantics_obj),
        encoding="utf-8",
    )
    (VECTORS_DIR / "MATH_FUNCTIONS.md").write_text(
        render_math_functions_summary(math_functions_obj),
        encoding="utf-8",
    )
    (VECTORS_DIR / "FFT.md").write_text(
        render_fft_summary(fft_obj),
        encoding="utf-8",
    )
    (VECTORS_DIR / "LINALG.md").write_text(
        render_linalg_summary(linalg_obj),
        encoding="utf-8",
    )

    vector_meta = {}
    for name in sorted(files):
        path = VECTORS_DIR / name
        vector_meta[name] = {
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }

    manifest = {
        "schema_version": 1,
        "oracle": "numpy",
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "python_version_note": "informational; not verified by --check",
        "platform_note": (
            f"informational; {platform.system()} {platform.machine()}"
        ),
        "generator": {
            "file": SCRIPT_PATH.name,
            "sha256": sha256_file(SCRIPT_PATH),
        },
        "auxiliary_generators": [
            {
                "file": "generate_semantics.py",
                "sha256": sha256_file(HERE / "generate_semantics.py"),
            },
            {
                "file": "generate_fft_linalg.py",
                "sha256": sha256_file(HERE / "generate_fft_linalg.py"),
            },
        ],
        "vector_files": vector_meta,
    }
    write_json(MANIFEST_PATH, manifest)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify existing vectors and manifest without regenerating",
    )
    args = parser.parse_args(argv)

    if args.check:
        sys.path.insert(0, str(HERE))
        from check_manifest import verify_manifest

        try:
            manifest = verify_manifest(MANIFEST_PATH, VECTORS_DIR, SCRIPT_PATH)
        except ValueError as exc:
            print(f"manifest check FAILED: {exc}", file=sys.stderr)
            return 1
        print(
            f"manifest check OK: {len(manifest['vector_files'])} vector file(s), "
            f"NumPy {manifest['numpy_version']}"
        )
        return 0

    generate_all()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    print(
        f"generated {len(manifest['vector_files'])} vector file(s) with "
        f"NumPy {manifest['numpy_version']} into {VECTORS_DIR}"
    )
    for name, info in sorted(manifest["vector_files"].items()):
        print(f"  {name}: {info['sha256']} ({info['bytes']} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
