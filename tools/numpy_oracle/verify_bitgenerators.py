#!/usr/bin/env python3
"""Verify vectors/bitgenerators.json against the pinned NumPy 2.5.5 oracle.

Checks:
- Constructor seeding forms (ints incl. 128-bit, int sequence, SeedSequence)
  reproduce the exact normalized state dictionaries for MT19937, Philox,
  SFC64, PCG64DXSM, and PCG64.
- Constructor acceptance extra forms and exact error contracts.
- Raw streams (`random_raw`), state after raw/Generator/bytes draws, full
  state normalization, and state restore roundtrips.
- `Generator.random` float64/float32 and `Generator.integers` outputs and
  final states across seeds, sizes, bounds, and dtypes.
- Independent raw-word mirrors of float64/float32 uniform construction,
  including MT19937's legacy split 53-bit formula and the 32-bit cache
  (low word first, high word cached) for 64-bit generators.
- Mixed sequential cache persistence across calls.
- `advance` support/behavior for supported generators and exact
  AttributeError contracts for MT19937/SFC64.
- BITGENERATORS.md is byte-identical to render_bitgenerator_summary(json).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VECTORS_DIR = HERE / "vectors"
sys.path.insert(0, str(HERE))

from generate_vectors import (  # noqa: E402
    BITGEN_SEEDING_FORMS,
    _from_hex_float,
    _hex_float,
    render_bitgenerator_summary,
)

MASK32 = (1 << 32) - 1
MASK64 = (1 << 64) - 1


def _normalize_state(bg) -> dict:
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
            "state_hex": f"0x{int(inner['state']):032x}",
            "inc_hex": f"0x{int(inner['inc']):032x}",
            "has_uint32": int(raw["has_uint32"]),
            "uinteger": int(raw["uinteger"]),
        }
    raise AssertionError(f"unexpected bit generator {name!r}")


def _compact_state(bg) -> dict:
    state = _normalize_state(bg)
    if state["bit_generator"] == "MT19937":
        return {"bit_generator": "MT19937", "pos": state["pos"]}
    return state


def _construct(cls, rec: dict):
    kind = rec["input_kind"]
    if kind == "int":
        return cls(int(rec["seed_dec"]))
    if kind == "sequence":
        return cls(list(rec["sequence"]))
    if kind == "seed_sequence":
        return cls(np.random.SeedSequence(int(rec["seed_sequence_seed_u64"])))
    raise AssertionError(kind)


def _run_draw_kind(kind: str, bg) -> dict:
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
            "values_hex": [_hex_float(float(v)) for v in out],
        }
    if kind == "random_float32_5":
        out = rng.random(5, dtype=np.float32)
        return {
            "output_kind": "float_hex",
            "values_hex": [_hex_float(np.float32(v)) for v in out],
        }
    if kind == "integers_int64_5":
        out = rng.integers(0, 100, size=5, dtype=np.int64)
        return {
            "output_kind": "integers",
            "values": [int(x) for x in out],
        }
    if kind == "integers_uint64_full_5":
        out = rng.integers(0, 1 << 64, size=5, dtype=np.uint64)
        return {
            "output_kind": "integers",
            "values": [int(x) for x in out],
        }
    if kind == "bytes_7":
        return {"output_kind": "bytes", "hex": rng.bytes(7).hex()}
    raise AssertionError(kind)


def _run_cache_call(bg, rng, spec: dict) -> dict:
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
            "values_hex": [_hex_float(np.float32(v)) for v in out],
        }
    if method == "random_float64":
        out = rng.random(spec["size"], dtype=np.float64)
        return {
            "output_kind": "float_hex",
            "values_hex": [_hex_float(float(v)) for v in out],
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
            "values": [int(x) for x in out],
        }
    if method == "bytes":
        return {"output_kind": "bytes", "hex": rng.bytes(spec["length"]).hex()}
    raise AssertionError(method)


def _raw_iter(name: str, seed: int):
    cls = getattr(np.random, name)
    bg = cls(seed)

    def next_raw():
        return int(bg.random_raw(1)[0])

    return next_raw


def _mirror_random_f64(name: str, seed: int, count: int) -> list[str]:
    next_raw = _raw_iter(name, seed)
    out = []
    if name == "MT19937":
        for _ in range(count):
            a = next_raw()
            b = next_raw()
            val = ((a >> 5) * 67108864.0 + (b >> 6)) / 9007199254740992.0
            out.append(_hex_float(val))
    else:
        for _ in range(count):
            u = next_raw()
            val = (u >> 11) * (1.0 / 9007199254740992.0)
            out.append(_hex_float(val))
    return out


def _mirror_random_f32(name: str, seed: int, count: int) -> list[str]:
    next_raw = _raw_iter(name, seed)
    out = []
    if name == "MT19937":
        for _ in range(count):
            u = next_raw() & MASK32
            val = np.float32((u >> 8) * (1.0 / 16777216.0))
            out.append(_hex_float(val))
    else:
        cached = None
        for _ in range(count):
            if cached is not None:
                u = cached
                cached = None
            else:
                raw = next_raw() & MASK64
                u = raw & MASK32
                cached = raw >> 32
            val = np.float32((u >> 8) * (1.0 / 16777216.0))
            out.append(_hex_float(val))
    return out


def _verify_state_fields(obj: dict) -> None:
    # Check normalized state field shapes/types for every state-bearing entry.
    def check(state: dict) -> None:
        name = state["bit_generator"]
        if name == "MT19937":
            if "key_u32" in state:
                assert isinstance(state["key_u32"], list)
                assert len(state["key_u32"]) == 624
                assert all(isinstance(x, int) and 0 <= x < 1 << 32
                           for x in state["key_u32"])
            else:
                assert set(state) == {"bit_generator", "pos"}, state.keys()
            assert 0 <= state["pos"] <= 624
        elif name == "Philox":
            assert len(state["counter_u64"]) == 4
            assert len(state["key_u64"]) == 2
            assert len(state["buffer_u64"]) == 4
            assert 1 <= state["buffer_pos"] <= 4
            assert state["has_uint32"] in (0, 1)
            assert 0 <= state["uinteger"] < 1 << 32
        elif name == "SFC64":
            assert len(state["state_u64"]) == 4
            assert state["has_uint32"] in (0, 1)
            assert 0 <= state["uinteger"] < 1 << 32
        else:
            assert len(state["state_hex"]) == 34
            assert len(state["inc_hex"]) == 34
            assert state["has_uint32"] in (0, 1)
            assert 0 <= state["uinteger"] < 1 << 32

    for rec in obj["seeding"]:
        check(rec["state"])
    for rec in obj["raw_streams"]:
        check(rec["final_state"])
    for rec in obj["state_after_draws"]:
        check(rec["final_state"])
    for seq in obj["cache_sequences"]:
        for call in seq["calls"]:
            check(call["final_state"])
    for rec in obj["advance"]["cases"]:
        check(rec["state_after_advance"])
        check(rec["final_state"])
    for rec in obj["generator_outputs"]["random_float64"]:
        check(rec["final_state"])
    for rec in obj["generator_outputs"]["random_float32"]:
        check(rec["final_state"])
    for rec in obj["generator_outputs"]["integers"]:
        check(rec["final_state"])


def main() -> int:
    obj = json.loads(
        (VECTORS_DIR / "bitgenerators.json").read_text(encoding="utf-8")
    )
    assert obj["numpy_version"] == np.__version__ == "2.5.5", (
        obj["numpy_version"],
        np.__version__,
    )
    assert obj["schema_version"] == 1
    assert obj["bit_generators"] == [
        "MT19937", "Philox", "SFC64", "PCG64DXSM", "PCG64"
    ]
    _verify_state_fields(obj)

    # Constructor acceptance extra forms.
    accepted = obj["constructor_acceptance"]
    for entry in accepted["extra_form_acceptance"]:
        kind = entry["kind"]
        for name, expected in entry["accepted"].items():
            cls = getattr(np.random, name)
            try:
                if kind == "sequence_big":
                    cls([1, 1 << 64])
                elif kind == "sequence_empty":
                    cls([])
                elif kind == "numpy_uint64_array":
                    cls(np.array([1, 2, 3], dtype=np.uint64))
                elif kind == "none":
                    cls(None)
                else:
                    raise AssertionError(kind)
            except Exception as exc:  # noqa: BLE001
                assert not expected, (entry["label"], name, exc)
                err = entry["errors"][name]
                assert type(exc).__name__ == err["exception"]
                assert str(exc) == err["message"]
            else:
                assert expected, (entry["label"], name, "unexpected success")

    for spec in accepted["error_cases"]:
        name = spec["bit_generator"]
        cls = getattr(np.random, name)
        input_label = spec["input_label"]
        arg = {
            "negative_int": -1,
            "float": 1.5,
            "string": "42",
        }[input_label]
        try:
            cls(arg)
        except Exception as exc:  # noqa: BLE001 - exact oracle contract
            assert type(exc).__name__ == spec["expected_exception"], (
                spec["label"],
                type(exc).__name__,
                spec["expected_exception"],
            )
            assert str(exc) == spec["expected_message"], (
                spec["label"],
                str(exc),
                spec["expected_message"],
            )
        else:
            raise AssertionError(f"expected error for {spec['label']}")

    # Seeding forms with full post-seed state.
    assert len(obj["seeding"]) == len(BITGEN_SEEDING_FORMS) * len(
        obj["bit_generators"]
    )
    for rec in obj["seeding"]:
        cls = getattr(np.random, rec["bit_generator"])
        bg = _construct(cls, rec)
        assert _normalize_state(bg) == rec["state"], (
            rec["label"],
            "state after seeding mismatch",
        )

    # Raw streams and full state after draws.
    for rec in obj["raw_streams"]:
        cls = getattr(np.random, rec["bit_generator"])
        bg = cls(rec["seed_u64"])
        raw = [int(x) for x in bg.random_raw(rec["count"])]
        assert [int(x, 16) for x in rec["raw_hex"]] == raw, (
            rec["label"],
            "raw stream mismatch",
        )
        bits = rec["raw_width_bits"]
        assert all(0 <= v < (1 << bits) for v in raw), rec["label"]
        assert _normalize_state(bg) == rec["final_state"], (
            rec["label"],
            "raw final state mismatch",
        )

    for rec in obj["state_after_draws"]:
        cls = getattr(np.random, rec["bit_generator"])
        bg = cls(rec["seed_u64"])
        payload = _run_draw_kind(rec["draw_kind"], bg)
        for key, val in payload.items():
            assert rec[key] == val, (rec["label"], key, rec[key], val)
        assert _normalize_state(bg) == rec["final_state"], (
            rec["label"],
            "state after draw mismatch",
        )
        if rec["draw_kind"] == "random_float64_5":
            mirrored = _mirror_random_f64(
                rec["bit_generator"], rec["seed_u64"], 5
            )
            assert rec["values_hex"] == mirrored, (
                rec["label"],
                "raw float64 mirror mismatch",
            )
        if rec["draw_kind"] == "random_float32_5":
            mirrored = _mirror_random_f32(
                rec["bit_generator"], rec["seed_u64"], 5
            )
            assert rec["values_hex"] == mirrored, (
                rec["label"],
                "raw float32 mirror mismatch",
            )

    # Generator.random outputs, cache/state fields, independent raw mirrors.
    for section, dtype in (
        ("random_float64", "float64"),
        ("random_float32", "float32"),
    ):
        for rec in obj["generator_outputs"][section]:
            cls = getattr(np.random, rec["bit_generator"])
            bg = cls(rec["seed_u64"])
            rng = np.random.Generator(bg)
            out = rng.random(size=rec["size"], dtype=getattr(np, dtype))
            if rec["size"] is None:
                expected = [_hex_float(
                    np.float32(out) if dtype == "float32" else float(out)
                )]
            else:
                expected = [
                    _hex_float(np.float32(v) if dtype == "float32" else float(v))
                    for v in np.asarray(out).reshape(-1)
                ]
            assert rec["values_hex"] == expected, (
                rec["label"],
                "Generator.random mismatch",
                rec["values_hex"],
                expected,
            )
            assert _compact_state(bg) == rec["final_state"], (
                rec["label"],
                "final state mismatch",
            )
            size = 1 if rec["size"] is None else rec["size"]
            if size:
                if dtype == "float64":
                    mirrored = _mirror_random_f64(
                        rec["bit_generator"], rec["seed_u64"], size
                    )
                else:
                    mirrored = _mirror_random_f32(
                        rec["bit_generator"], rec["seed_u64"], size
                    )
                assert rec["values_hex"] == mirrored, (
                    rec["label"],
                    "independent raw mirror mismatch",
                    rec["values_hex"],
                    mirrored,
                )

    # Generator.integers outputs and final state.
    for rec in obj["generator_outputs"]["integers"]:
        cls = getattr(np.random, rec["bit_generator"])
        bg = cls(rec["seed_u64"])
        rng = np.random.Generator(bg)
        out = rng.integers(
            int(rec["low_dec"]),
            int(rec["high_dec"]),
            size=rec["size"],
            dtype=getattr(np, rec["dtype"]),
        )
        if rec["size"] is None:
            expected = [int(out)]
        else:
            expected = [int(x) for x in np.asarray(out).reshape(-1)]
        assert rec["values"] == expected, (
            rec["label"],
            "Generator.integers mismatch",
        )
        assert _compact_state(bg) == rec["final_state"], (
            rec["label"],
            "integers final state mismatch",
        )

    # Mixed sequential cache behavior.
    for seq in obj["cache_sequences"]:
        cls = getattr(np.random, seq["bit_generator"])
        bg = cls(seq["seed_u64"])
        rng = np.random.Generator(bg)
        for call in seq["calls"]:
            spec = call["call"]
            payload = _run_cache_call(bg, rng, spec)
            for key, val in payload.items():
                assert call[key] == val, (
                    seq["label"],
                    call["label"],
                    key,
                    call[key],
                    val,
                )
            assert _normalize_state(bg) == call["final_state"], (
                seq["label"],
                call["label"],
                "cache sequence final state mismatch",
            )

    # State restore roundtrip.
    for rec in obj["state_roundtrip"]:
        cls = getattr(np.random, rec["bit_generator"])
        bg = cls(rec["seed_u64"])
        saved = bg.state
        first = [int(x) for x in bg.random_raw(3)]
        bg.state = saved
        restored = [int(x) for x in bg.random_raw(3)]
        assert rec["raw_first_hex"] == [f"0x{v:016x}" for v in first]
        assert rec["raw_after_restore_hex"] == [
            f"0x{v:016x}" for v in restored
        ]
        assert first == restored
        assert rec["roundtrip_equal"] is True

    # Advance support and behavior.
    advance = obj["advance"]
    for name in obj["bit_generators"]:
        cls = getattr(np.random, name)
        bg = cls(42)
        supported = hasattr(bg, "advance")
        assert advance["supported"][name] == supported, name
        if not supported:
            err = advance["unsupported_errors"][name]
            try:
                bg.advance(1)
            except Exception as exc:  # noqa: BLE001
                assert type(exc).__name__ == err["expected_exception"]
                assert str(exc) == err["expected_message"]
            else:
                raise AssertionError(f"{name}.advance succeeded unexpectedly")
    for rec in advance["cases"]:
        cls = getattr(np.random, rec["bit_generator"])
        bg = cls(rec["seed_u64"])
        if rec["pre_draws"]:
            bg.random_raw(rec["pre_draws"])
        bg.advance(int(rec["advance_dec"]))
        assert _normalize_state(bg) == rec["state_after_advance"], (
            rec["label"],
            "state after advance mismatch",
        )
        raw = [int(x) for x in bg.random_raw(2)]
        assert [int(x, 16) for x in rec["raw_hex"]] == raw, (
            rec["label"],
            "raw after advance mismatch",
        )
        assert _normalize_state(bg) == rec["final_state"], (
            rec["label"],
            "final state after advance mismatch",
        )

    # Coverage metadata must match actual record counts.
    cov = obj["coverage"]
    assert cov["seeding"] == len(obj["seeding"])
    assert cov["raw_streams"] == len(obj["raw_streams"])
    assert cov["state_after_draws"] == len(obj["state_after_draws"])
    assert cov["random_float64"] == len(
        obj["generator_outputs"]["random_float64"]
    )
    assert cov["random_float32"] == len(
        obj["generator_outputs"]["random_float32"]
    )
    assert cov["integers"] == len(obj["generator_outputs"]["integers"])
    assert cov["cache_sequences"] == len(obj["cache_sequences"])
    assert cov["state_roundtrip"] == len(obj["state_roundtrip"])
    assert cov["advance_cases"] == len(advance["cases"])

    rendered = render_bitgenerator_summary(obj)
    assert (VECTORS_DIR / "BITGENERATORS.md").read_text(
        encoding="utf-8"
    ) == rendered

    print(
        "bitgenerator vectors OK: "
        f"{len(obj['bit_generators'])} generators, "
        f"{cov['seeding']} seeding states, "
        f"{cov['raw_streams']} raw streams, "
        f"{cov['state_after_draws']} draw states, "
        f"{cov['random_float64']}+{cov['random_float32']} random outputs, "
        f"{cov['integers']} integers cases, "
        f"{cov['advance_cases']} advance cases, "
        f"{len(accepted['error_cases'])} constructor errors, "
        f"NumPy {obj['numpy_version']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
