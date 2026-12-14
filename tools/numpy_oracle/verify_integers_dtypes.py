#!/usr/bin/env python3
"""Verify vectors/integers_dtypes.json against the pinned NumPy 2.5.5 oracle.

Unlike verify_existing_vectors.py (which checks hardcoded Rust test vectors),
this script checks the generated all-dtype integer vectors directly against
the Python-side NumPy oracle:

- Lemire (`use_masked=false`) values are reproduced with the public
  `np.random.default_rng(seed).integers(...)` API.
- Masked (`use_masked=true`) values are reproduced via NumPy 2.5.5's compiled
  `_bounded_integers` fill helpers (ctypes), cross-checked against the
  pure-Python mirror in generate_vectors.py.
- Error contract cases are re-run to confirm the exact exception type/message.

Usage (from tools/numpy_oracle with the pinned .venv):
    .venv/bin/python verify_integers_dtypes.py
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
    INTEGER_DTYPE_SPECS,
    _cast_dtype,
    _call_public_integers,
    _load_bounded_fill_symbols,
    _signed_value,
    generate_bounded_fill_c,
    generate_bounded_fill_py,
)


def main() -> int:
    if np.__version__ != "2.5.5":
        print(f"FAIL: NumPy 2.5.5 required, found {np.__version__}", file=sys.stderr)
        return 1

    data = json.loads((VECTORS_DIR / "integers_dtypes.json").read_text(encoding="utf-8"))
    assert data["numpy_version"] == np.__version__
    specs = {spec["name"]: spec for spec in INTEGER_DTYPE_SPECS}
    assert set(data["summary"]["dtypes"]) == set(specs)

    fill_symbols = _load_bounded_fill_symbols()
    seen_dtypes = set()
    seen_masked = {False: 0, True: 0}

    for case in data["cases"]:
        dtype_name = case["dtype"]
        spec = specs[dtype_name]
        seen_dtypes.add(dtype_name)
        seen_masked[case["use_masked"]] += 1
        bits = spec["bits"]
        signed = spec["signed"]
        low = int(case["low"])
        high = None if case["high"] is None else int(case["high"])
        endpoint = case["endpoint"]
        count = case["size"]
        seed = case["seed_u64"]
        stored = case["values"]
        assert len(stored) == count, (dtype_name, case["label"])

        if case["use_masked"]:
            if high is None:
                eff_low = 0
                eff_high_excl = low + 1 if endpoint else low
            else:
                eff_low = low
                eff_high_excl = high + 1 if endpoint else high
            raw_c = generate_bounded_fill_c(
                fill_symbols[spec["fill_symbol"]],
                spec["ct"],
                bits,
                seed,
                eff_low,
                eff_high_excl,
                count,
                True,
            )
            raw_py = generate_bounded_fill_py(
                bits, seed, eff_low, eff_high_excl, count, True
            )
            assert raw_c == raw_py, (dtype_name, case["label"], "C != py mirror")
            expected = [_signed_value(v, bits, signed) for v in raw_c]
        else:
            expected = _call_public_integers(
                spec, seed, low, high, endpoint, count
            )

        assert stored == expected, (
            f"mismatch for {dtype_name} {case['label']} "
            f"masked={case['use_masked']}: stored={stored} expected={expected}"
        )

        # Independent invariants: values fit dtype and requested interval.
        info = np.iinfo(_cast_dtype(dtype_name))
        interval_low = 0 if high is None else low
        raw_high = low if high is None else high
        interval_high_incl = raw_high if endpoint else raw_high - 1
        for value in stored:
            assert int(info.min) <= value <= int(info.max), (
                dtype_name, case["label"], value
            )
            assert interval_low <= value <= interval_high_incl, (
                dtype_name,
                case["label"],
                value,
                interval_low,
                interval_high_incl,
            )

    assert seen_dtypes == set(specs), f"missing dtypes: {set(specs) - seen_dtypes}"
    assert seen_masked[False] > 0 and seen_masked[True] > 0

    for err in data["error_cases"]:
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
        except Exception as exc:  # noqa: BLE001 - verify exact contract
            assert type(exc).__name__ == err["expected_exception"], err
            assert str(exc) == err["expected_message"], (err, str(exc))
        else:
            raise AssertionError(f"expected error for {err['dtype']} {err['label']}")

    print(
        f"integers_dtypes verify OK: {len(data['cases'])} value records "
        f"({seen_masked[False]} Lemire, {seen_masked[True]} masked) across "
        f"{len(seen_dtypes)} dtypes, {len(data['error_cases'])} error cases"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
