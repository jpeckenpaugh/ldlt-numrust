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
    files = {
        "seed_sequence.json": gen_seed_sequence_vectors(),
        "pcg64.json": gen_pcg64_vectors(),
        "integers_u64.json": gen_integers_u64_vectors(),
    }
    for name, obj in files.items():
        write_json(VECTORS_DIR / name, obj)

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
