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
import sys
from pathlib import Path

import numpy as np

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
    files = {
        "seed_sequence.json": gen_seed_sequence_vectors(),
        "pcg64.json": gen_pcg64_vectors(),
        "integers_u64.json": gen_integers_u64_vectors(),
        "integers_dtypes.json": integers_dtypes_obj,
        "continuous.json": continuous_obj,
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
