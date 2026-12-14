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
    files = {
        "seed_sequence.json": gen_seed_sequence_vectors(),
        "pcg64.json": gen_pcg64_vectors(),
        "integers_u64.json": gen_integers_u64_vectors(),
        "integers_dtypes.json": integers_dtypes_obj,
    }
    for name, obj in files.items():
        write_json(VECTORS_DIR / name, obj)
    (VECTORS_DIR / "INTEGERS_DTYPES.md").write_text(
        render_integers_dtypes_summary(integers_dtypes_obj, per_dtype),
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
