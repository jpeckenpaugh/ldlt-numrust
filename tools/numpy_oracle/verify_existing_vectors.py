#!/usr/bin/env python3
"""Compare generated oracle vectors against hardcoded tests/numpy_vectors.rs.

This is a one-time/regression check that the generated JSON vectors reproduce
every vector currently embedded in the Rust test file. Uses only stdlib.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
RUST_TESTS = REPO_ROOT / "tests" / "numpy_vectors.rs"
VECTORS_DIR = HERE / "vectors"


def parse_uint(expr: str) -> int:
    s = expr.strip()
    s = s.replace("u128::MAX", str((1 << 128) - 1))
    s = s.replace("u64::MAX", str((1 << 64) - 1))
    s = s.replace("u128", "").replace("u64", "").replace("_", "")
    if not re.fullmatch(r"[0-9+\-*/() <>]+", s):
        raise ValueError(f"unsupported integer expression: {expr!r}")
    return int(eval(s, {"__builtins__": {}}, {}))  # noqa: S307 - restricted


def int_list(text: str) -> list[int]:
    return [int(x.replace("_", "")) for x in re.findall(r"[0-9][0-9_]*", text)]


def function_body(source: str, name: str) -> str:
    start = source.index(f"fn {name}(")
    next_test = source.find("#[test]", start)
    return source[start:] if next_test == -1 else source[start:next_test]


def const_block(source: str, name: str) -> str:
    start = source.index(f"const {name}")
    eq = source.index("= &[", start) + len("= &[")
    end = source.index("];", eq)
    return source[eq:end]


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"{'PASS' if ok else 'FAIL'}: {name}")
    if not ok and detail:
        print(f"  {detail}")
    return ok


def main() -> int:
    source = RUST_TESTS.read_text(encoding="utf-8")
    seed_vec = json.loads((VECTORS_DIR / "seed_sequence.json").read_text())
    pcg_vec = json.loads((VECTORS_DIR / "pcg64.json").read_text())
    int_vec = json.loads((VECTORS_DIR / "integers_u64.json").read_text())

    seed_cases = seed_vec["cases"]
    ok = True

    # --- SeedSequence W32 ---
    rust_w32 = [
        (parse_uint(m.group(1)), int_list(m.group(2)))
        for m in re.finditer(
            r"\(\s*([^,\n]+?)\s*,\s*\[([0-9_,\s]+)\]\s*,?\s*\)",
            const_block(source, "W32"),
        )
    ]
    json_w32 = [
        (c["seed_u64"], c["words_u32"])
        for c in seed_cases["generate_state_u32_from_u64"]
    ]
    ok &= check("seed_sequence_u32", rust_w32 == json_w32,
                f"rust={rust_w32}\n  json={json_w32}")

    # --- SeedSequence W64 ---
    rust_w64 = [
        (parse_uint(m.group(1)), int_list(m.group(2)))
        for m in re.finditer(
            r"\(\s*([0-9_]+)\s*,\s*\[([0-9_,\s]+)\]\s*,?\s*\)",
            const_block(source, "W64"),
        )
    ]
    json_w64 = [
        (c["seed_u64"], c["words_u64"])
        for c in seed_cases["generate_state_u64_from_u64"]
    ]
    ok &= check("seed_sequence_u64", rust_w64 == json_w64,
                f"rust={rust_w64}\n  json={json_w64}")

    # --- SeedSequence u128 ---
    body = function_body(source, "seed_sequence_u128_matches_numpy")
    rust_u128 = [
        (parse_uint(m.group(1)), int_list(m.group(2)))
        for m in re.finditer(
            r"\(\s*([^,\n]+?)\s*,\s*\[([0-9_,\s]+)\]\s*,?\s*\)",
            body,
        )
    ]
    json_u128 = [
        (int(c["seed_u128"]), c["words_u64"])
        for c in seed_cases["generate_state_u64_from_u128"]
    ]
    ok &= check("seed_sequence_u128", rust_u128 == json_u128,
                f"rust={rust_u128}\n  json={json_u128}")

    # --- SeedSequence spawn ---
    body = function_body(source, "seed_sequence_spawn_and_manual_spawn_key")
    children_start = body.index("let children")
    children_eq = body.index("= [", children_start) + len("= [")
    children_end = body.index("];", children_eq)
    children_arrays = [
        int_list(m.group(1))
        for m in re.finditer(r"\[([0-9_,\s]+)\]", body[children_eq:children_end])
    ]
    rust_spawn = [
        (int(c["seed_u128"]), c["spawn_key"], c["words_u64"])
        for c in seed_cases["spawn"]
    ]
    expected_spawn = [(1234, [i], arr) for i, arr in enumerate(children_arrays)]
    manual_match = re.search(
        r"from_u128_with_spawn\(42, &\[1, 2\]\)(.+?)assert_eq!\(\s*out,\s*\[([0-9_,\s]+)\]\s*\)",
        body,
        re.S,
    )
    if manual_match:
        expected_spawn.append((42, [1, 2], int_list(manual_match.group(2))))
    else:
        expected_spawn.append((42, [1, 2], "MISSING"))
    ok &= check("seed_sequence_spawn", rust_spawn == expected_spawn,
                f"rust={expected_spawn}\n  json={rust_spawn}")

    # --- SeedSequence multiword / large entropy ---
    body = function_body(source, "seed_sequence_multiword_and_large_entropy")
    rust_multi = [
        int_list(m.group(1))
        for m in re.finditer(
            r"assert_eq!\(\s*out,\s*\[([0-9_,\s]+)\]\s*\)", body, re.S
        )
    ]
    json_multi = [c["words_u32"] for c in seed_cases["multiword_entropy"]]
    ok &= check("seed_sequence_multiword", rust_multi == json_multi,
                f"rust={rust_multi}\n  json={json_multi}")

    # --- PCG64 raw streams/state ---
    body = function_body(source, "pcg64_matches_numpy_state_and_raw_streams")
    rust_pcg = []
    for m in re.finditer(
        r'\(\s*([0-9_]+)\s*,\s*"(0x[0-9a-fA-F]+)"\s*,\s*"(0x[0-9a-fA-F]+)"'
        r'\s*,\s*\[([^\]]+)\]\s*,?\s*\)',
        body,
        re.S,
    ):
        raw = re.findall(r"0x[0-9a-fA-F]+", m.group(4))
        rust_pcg.append(
            (
                parse_uint(m.group(1)),
                int(m.group(2), 16),
                int(m.group(3), 16),
                [int(x, 16) for x in raw],
            )
        )
    json_pcg = [
        (
            c["seed_u64"],
            int(c["state_hex"], 16),
            int(c["inc_hex"], 16),
            [int(x, 16) for x in c["raw_u64_hex"]],
        )
        for c in pcg_vec["raw_streams"]
    ]
    ok &= check("pcg64_state_raw_streams", rust_pcg == json_pcg,
                f"rust={rust_pcg}\n  json={json_pcg}")

    # --- PCG64 next_u32 pairs ---
    body = function_body(source, "pcg64_next_u32_pairs_match_c_layout")
    raw_block = re.search(r"let expected_raw = \[(.+?)\];", body, re.S)
    rust_raw = (
        [int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", raw_block.group(1))]
        if raw_block
        else []
    )
    json_raw = [int(c["raw_u64_hex"], 16) for c in pcg_vec["u32_split_seed_0"]]
    pairs_ok = rust_raw == json_raw and all(
        c["low_u32"] == int(c["raw_u64_hex"], 16) & 0xFFFFFFFF
        and c["high_u32"] == int(c["raw_u64_hex"], 16) >> 32
        for c in pcg_vec["u32_split_seed_0"]
    )
    ok &= check("pcg64_u32_pairs", pairs_ok,
                f"rust={rust_raw}\n  json={json_raw}")

    # --- integers_u64 ---
    body = function_body(source, "integers_u64_matches_numpy")
    cases_start = body.index("= &[", body.index("let cases")) + len("= &[")
    cases_end = body.index("\n    ];", cases_start)
    cases_src = body[cases_start:cases_end]
    rust_int = []
    for m in re.finditer(
        r"\(\s*([^,]+?)\s*,\s*([^,]+?)\s*,\s*([^,]+?)\s*,\s*&\[([^\]]*)\]\s*,?\s*\)",
        cases_src,
        re.S,
    ):
        rust_int.append(
            (
                parse_uint(m.group(1)),
                parse_uint(m.group(2)),
                parse_uint(m.group(3)),
                int_list(m.group(4)),
            )
        )
    json_int = [
        (
            c["seed_u64"],
            c["low_u64"],
            int(c["high_u128"]),
            c["values_u64"],
        )
        for c in int_vec["cases"]
        if not c["use_masked"]
    ]
    # Generated JSON includes extra Lemire cases after the existing ones; compare
    # the exact existing prefix.
    ok &= check(
        "integers_u64_lemire",
        rust_int == json_int[: len(rust_int)] and len(rust_int) == 9,
        f"rust={rust_int}\n  json_prefix={json_int[: len(rust_int)]}",
    )

    # --- PCG64 advance ---
    body = function_body(source, "pcg64_advance_matches_numpy")
    adv_seed = int(re.search(r"PCG64::new\(([0-9_]+)\)", body).group(1))
    adv_delta = parse_uint(re.search(r"rng\.advance\(([0-9_]+)\)", body).group(1))
    adv_state = int(
        re.search(r"rng\.state\(\),\s*(0x[0-9a-fA-F]+)", body).group(1), 16
    )
    adv_raw = [
        int(x, 16)
        for x in re.findall(r"assert_eq!\(rng\.next_u64\(\),\s*(0x[0-9a-fA-F]+)\)", body)
    ]
    adv_json = pcg_vec["advance"][0]
    adv_ok = (
        adv_seed == adv_json["seed_u64"]
        and adv_delta == int(adv_json["advance"])
        and adv_state == int(adv_json["state_after_hex"], 16)
        and adv_raw == [int(x, 16) for x in adv_json["raw_u64_hex"]]
    )
    ok &= check(
        "pcg64_advance",
        adv_ok,
        f"rust={(adv_seed, adv_delta, hex(adv_state), adv_raw)}\n"
        f"  json={adv_json}",
    )

    print("ALL EXISTING VECTORS MATCH" if ok else "MISMATCHES FOUND")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
