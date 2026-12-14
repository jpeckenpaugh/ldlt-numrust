#!/usr/bin/env python3
"""Verify vectors/sampling.json against the pinned NumPy 2.5.5 oracle.

Checks:
- Every choice/permutation/shuffle/permuted case reproduces exactly through
  the public np.random.Generator(np.random.PCG64(seed)) API, including final
  PCG64 has_uint32/uinteger cache state.
- `choice` (uniform, weighted, axis, large-population heuristic, mixed
  sequential), `permutation` (integer range and arrays), `shuffle` (1D/2D,
  sequential) and `permuted` outputs are independently mirrored from raw PCG64
  words using NumPy's exact algorithms:
  * bounded_uint64 Lemire draws for choice replace=True / Floyd / _shuffle_int,
  * cdf + searchsorted and rejection/dedup resampling for weighted choice,
  * random_interval masked rejection Fisher-Yates for permutation/shuffle,
  * all-but-axis slice iteration for permuted.
- Sequential sections verify cache persistence/reuse across calls sharing one
  PCG64 state.
- Error contract cases reproduce exact exception type/message.

Usage (from tools/numpy_oracle with the pinned .venv):
    .venv/bin/python verify_sampling.py
"""

from __future__ import annotations

import bisect
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VECTORS_DIR = HERE / "vectors"
sys.path.insert(0, str(HERE))

from generate_vectors import _from_hex_float, _hex_float  # noqa: E402

MASK32 = (1 << 32) - 1
MASK64 = (1 << 64) - 1


def _state_cache(bg: np.random.PCG64) -> tuple[int, str]:
    state = bg.state
    return (
        int(state["has_uint32"]),
        f"0x{int(state['uinteger']) & MASK32:08x}",
    )


def _assert_cache(rec: dict, bg: np.random.PCG64) -> None:
    has, uint_hex = _state_cache(bg)
    assert rec["final_has_uint32"] == has, (
        rec.get("label"),
        "final_has_uint32",
        rec["final_has_uint32"],
        has,
    )
    assert rec["final_uinteger_hex"] == uint_hex, (
        rec.get("label"),
        "final_uinteger_hex",
        rec["final_uinteger_hex"],
        uint_hex,
    )


def _gen_mask(value: int) -> int:
    mask = value & MASK64
    for shift in (1, 2, 4, 8, 16, 32):
        mask |= mask >> shift
    return mask & MASK64


class RawSampler:
    """Raw PCG64 word stream with NumPy's next_uint32 cache semantics.

    Next_uint64 (and next_double) advance the PCG state but leave the 32-bit
    cache fields untouched, matching PCG64/random_raw in NumPy 2.5.5.
    """

    def __init__(self, seed: int) -> None:
        self.bg = np.random.PCG64(seed)

    def next_u64(self) -> int:
        return int(self.bg.random_raw(1)[0])

    def next_u32(self) -> int:
        state = self.bg.state
        if int(state["has_uint32"]):
            cached = int(state["uinteger"]) & MASK32
            # Consume cache via the public ctypes callback to match PCG64.
            return int(self.bg.ctypes.next_uint32(self.bg.ctypes.state))
        raw = int(self.bg.random_raw(1)[0])
        self.bg.state = {
            "bit_generator": "PCG64",
            "state": self.bg.state["state"],
            "has_uint32": 1,
            "uinteger": (raw >> 32) & MASK32,
        }
        return raw & MASK32

    def next_double(self) -> float:
        return (self.next_u64() >> 11) * (1.0 / 9007199254740992.0)

    def bounded_uint64(self, rng: int, use_masked: bool = False) -> int:
        """NumPy 2.5.5 random_bounded_uint64 with off=0."""
        if rng == 0:
            return 0
        mask = _gen_mask(rng)
        if rng <= MASK32:
            if rng == MASK32:
                return self.next_u32()
            if use_masked:
                while True:
                    val = self.next_u32() & mask
                    if val <= rng:
                        return val
            rng_excl = rng + 1
            m = self.next_u32() * rng_excl
            leftover = m & MASK32
            if leftover < rng_excl:
                threshold = (MASK32 - rng) % rng_excl
                while leftover < threshold:
                    m = self.next_u32() * rng_excl
                    leftover = m & MASK32
            return m >> 32
        if rng == MASK64:
            return self.next_u64()
        if use_masked:
            while True:
                val = self.next_u64() & mask
                if val <= rng:
                    return val
        rng_excl = rng + 1
        m = self.next_u64() * rng_excl
        leftover = m & MASK64
        if leftover < rng_excl:
            threshold = (MASK64 - rng) % rng_excl
            while leftover < threshold:
                m = self.next_u64() * rng_excl
                leftover = m & MASK64
        return m >> 64

    def random_interval(self, maximum: int) -> int:
        if maximum == 0:
            return 0
        mask = _gen_mask(maximum)
        if maximum <= MASK32:
            while True:
                value = self.next_u32() & mask
                if value <= maximum:
                    return value
        while True:
            value = self.next_u64() & mask
            if value <= maximum:
                return value


def _mirror_cumsum(values: list[float]) -> list[float]:
    out = []
    acc = 0.0
    for value in values:
        acc += value
        out.append(acc)
    return out


def _mirror_cdf(p: list[float]) -> list[float]:
    cdf = _mirror_cumsum(p)
    total = cdf[-1]
    return [v / total for v in cdf]


def _mirror_searchsorted_right(cdf: list[float], value: float) -> int:
    return bisect.bisect_right(cdf, value)


def _mirror_choice_indices(
    sampler: RawSampler,
    pop_size: int,
    size,
    replace: bool,
    shuffle: bool,
    p: list[float] | None,
) -> tuple[list[int], tuple[int, ...], int]:
    shape: tuple[int, ...]
    if size is None:
        shape = ()
        count = 1
    elif isinstance(size, list):
        shape = tuple(size)
        count = int(np.prod(shape)) if shape else 1
    else:
        shape = (size,)
        count = int(size)
    if replace:
        if p is None:
            idx = [sampler.bounded_uint64(pop_size - 1) for _ in range(count)]
        else:
            cdf = _mirror_cdf(p)
            idx = [
                _mirror_searchsorted_right(cdf, sampler.next_double())
                for _ in range(count)
            ]
        return idx, shape, count

    if count > pop_size:
        raise AssertionError("invalid vector: size > pop_size without replace")
    if p is not None:
        p_work = list(p)
        found = [0] * count
        n_uniq = 0
        while n_uniq < count:
            draws = [sampler.next_double() for _ in range(count - n_uniq)]
            if n_uniq > 0:
                for k in range(n_uniq):
                    p_work[found[k]] = 0.0
            cdf = _mirror_cdf(p_work)
            new = [_mirror_searchsorted_right(cdf, u) for u in draws]
            seen = set()
            kept = []
            for value in new:
                if value not in seen:
                    seen.add(value)
                    kept.append(value)
            for k, value in enumerate(kept):
                found[n_uniq + k] = value
            n_uniq += len(kept)
        return found, shape, count

    cutoff = 50 if shuffle else 20
    if pop_size > 10000 and count > (pop_size // cutoff):
        idx = list(range(pop_size))
        first = max(pop_size - count, 1)
        for i in range(pop_size - 1, first - 1, -1):
            j = sampler.bounded_uint64(i)
            idx[i], idx[j] = idx[j], idx[i]
        idx = idx[pop_size - count :]
    else:
        set_size = int(1.2 * count)
        mask = _gen_mask(set_size)
        set_size = 1 + mask
        hash_set = [None] * set_size
        idx = [0] * count
        for j in range(pop_size - count, pop_size):
            val = sampler.bounded_uint64(j)
            loc = val & mask
            while hash_set[loc] is not None and hash_set[loc] != val:
                loc = (loc + 1) & mask
            if hash_set[loc] is None:
                hash_set[loc] = val
                idx[j - pop_size + count] = val
            else:
                loc = j & mask
                while hash_set[loc] is not None:
                    loc = (loc + 1) & mask
                hash_set[loc] = j
                idx[j - pop_size + count] = j
        if shuffle:
            for i in range(count - 1, 0, -1):
                j = sampler.bounded_uint64(i)
                idx[i], idx[j] = idx[j], idx[i]
    return idx, shape, count


def _shuffle_1d(sampler: RawSampler, values: list, first: int = 1) -> list:
    arr = list(values)
    n = len(arr)
    for i in range(n - 1, first - 1, -1):
        j = sampler.random_interval(i)
        arr[i], arr[j] = arr[j], arr[i]
    return arr


def _shuffle_2d(
    sampler: RawSampler, flat: list, shape: tuple[int, int], axis: int
) -> list:
    rows, cols = shape
    arr = list(flat)
    if rows * cols == 0:
        return arr
    axis_norm = axis % 2
    length = rows if axis_norm == 0 else cols
    for i in range(length - 1, 0, -1):
        j = sampler.random_interval(i)
        if axis_norm == 0:
            for c in range(cols):
                arr[i * cols + c], arr[j * cols + c] = (
                    arr[j * cols + c],
                    arr[i * cols + c],
                )
        else:
            for r in range(rows):
                arr[r * cols + i], arr[r * cols + j] = (
                    arr[r * cols + j],
                    arr[r * cols + i],
                )
    return arr


def _shuffle_array_mirror(
    sampler: RawSampler, flat: list, shape: tuple[int, ...], axis: int
) -> list:
    if len(shape) == 1:
        if shape[0] == 0:
            return list(flat)
        return _shuffle_1d(sampler, flat, first=1)
    if len(shape) == 2:
        return _shuffle_2d(sampler, flat, (shape[0], shape[1]), axis)
    raise AssertionError(f"unsupported shuffle rank {len(shape)}")


def _permutation_2d_mirror(
    sampler: RawSampler, flat: list, shape: tuple[int, int], axis: int
) -> list:
    rows, cols = shape
    axis_norm = axis % 2
    length = rows if axis_norm == 0 else cols
    idx = _shuffle_1d(sampler, list(range(length)), first=1)
    if axis_norm == 0:
        out = []
        for r in idx:
            out.extend(flat[r * cols : (r + 1) * cols])
        return out
    out = []
    for r in range(rows):
        for c in idx:
            out.append(flat[r * cols + c])
    return out


def _permuted_mirror(
    sampler: RawSampler, flat: list, shape: tuple[int, ...], axis
) -> list:
    if axis is None:
        if len(shape) == 1:
            return _shuffle_1d(sampler, flat, first=1)
        if len(shape) == 2:
            return _shuffle_1d(sampler, flat, first=1)
        raise AssertionError(f"unsupported permuted rank {len(shape)}")
    if len(shape) == 1:
        arr = list(flat)
        n = shape[0]
        for i in range(n - 1, -1, -1):
            j = sampler.random_interval(i)
            arr[i], arr[j] = arr[j], arr[i]
        return arr
    if len(shape) == 2:
        rows, cols = shape
        arr = list(flat)
        axis_norm = axis % 2
        if axis_norm == 0:
            # NumPy iterates all-but-axis slices in C order: columns c=0..C-1.
            for c in range(cols):
                n = rows
                for i in range(n - 1, -1, -1):
                    j = sampler.random_interval(i)
                    arr[i * cols + c], arr[j * cols + c] = (
                        arr[j * cols + c],
                        arr[i * cols + c],
                    )
        else:
            # Rows r=0..R-1.
            for r in range(rows):
                n = cols
                for i in range(n - 1, -1, -1):
                    j = sampler.random_interval(i)
                    arr[r * cols + i], arr[r * cols + j] = (
                        arr[r * cols + j],
                        arr[r * cols + i],
                    )
        return arr
    raise AssertionError(f"unsupported permuted rank {len(shape)}")


def _record_p(rec: dict):
    if "p_hex" not in rec:
        return None
    vals = [_from_hex_float(x) for x in rec["p_hex"]]
    if rec.get("p_source_dtype") == "float32":
        return np.array(vals, dtype=np.float32)
    return np.array(vals, dtype=np.float64)


def _record_p_list(rec: dict):
    if "p_hex" not in rec:
        return None
    return [_from_hex_float(x) for x in rec["p_hex"]]


def _record_array(rec: dict, prefix: str = "a"):
    dtype = rec[f"{prefix}_dtype"]
    shape = tuple(rec[f"{prefix}_shape"])
    if dtype == "float64":
        vals = [_from_hex_float(x) for x in rec[f"{prefix}_hex"]]
        return np.array(vals, dtype=np.float64).reshape(shape)
    vals = list(rec[f"{prefix}_values"])
    return np.array(vals, dtype=np.int64).reshape(shape)


def _record_choice_a(rec: dict):
    kind = rec.get("a_kind", "int")
    if kind == "int":
        return rec["a_int"]
    if kind == "none":
        return None
    if kind == "str":
        return rec["a_str"]
    if kind == "array_0d_float":
        return np.array(_from_hex_float(rec["a_float_hex"]), dtype=np.float64)
    if kind == "array":
        return _record_array(rec, "a")
    raise AssertionError(f"unknown a_kind {kind!r}")


def _size_from_record(rec: dict):
    size = rec.get("size")
    if isinstance(size, list):
        return tuple(size)
    return size


def _out_flat_records(rec: dict, dtype: str):
    if dtype == "float64":
        return [_from_hex_float(x) for x in rec["output_hex"]]
    return list(rec["output_values"])


def _out_stored_json(rec: dict, dtype: str):
    if dtype == "float64":
        return rec["output_hex"]
    return rec["output_values"]


def _flat_to_json(vals: list, dtype: str):
    if dtype == "float64":
        return [_hex_float(np.float64(v)) for v in vals]
    return [int(v) for v in vals]


def _assert_output_payload(rec: dict, out, context: str) -> None:
    arr = np.asarray(out)
    dtype = str(arr.dtype)
    assert rec["output_dtype"] == dtype, (context, "dtype", rec["output_dtype"], dtype)
    assert rec["output_shape"] == list(arr.shape), (
        context,
        "shape",
        rec["output_shape"],
        list(arr.shape),
    )
    kind = rec["output_kind"]
    if kind == "python_int":
        assert isinstance(out, int), (context, "expected python int", type(out))
    elif kind == "numpy_scalar":
        assert isinstance(out, np.generic), (context, "expected numpy scalar", type(out))
    else:
        assert kind == "ndarray" and isinstance(out, np.ndarray), (
            context,
            "expected ndarray",
            type(out),
        )
    flat = arr.reshape(-1)
    if dtype == "float64":
        expected = [_hex_float(np.float64(v)) for v in flat]
        assert rec["output_hex"] == expected, (context, "output_hex", rec["output_hex"], expected)
    else:
        expected = [int(v) for v in flat]
        assert rec["output_values"] == expected, (
            context,
            "output_values",
            rec["output_values"],
            expected,
        )


def _mirror_choice_record(
    sampler: RawSampler, rec: dict
) -> tuple[list, str, tuple[int, ...]]:
    p_list = _record_p_list(rec)
    a_kind = rec.get("a_kind", "int")
    axis = rec.get("axis", 0)
    if a_kind == "int":
        pop_size = rec["a_int"]
        idx, sample_shape, count = _mirror_choice_indices(
            sampler,
            pop_size,
            rec.get("size"),
            rec.get("replace", True),
            rec.get("shuffle", True),
            p_list,
        )
        return idx, "int64", sample_shape
    if a_kind == "array":
        a = _record_array(rec, "a")
        a_shape = a.shape
        a_dtype = str(a.dtype)
        axis_norm = axis % len(a_shape)
        pop_size = a_shape[axis_norm]
        idx, sample_shape, count = _mirror_choice_indices(
            sampler,
            pop_size,
            rec.get("size"),
            rec.get("replace", True),
            rec.get("shuffle", True),
            p_list,
        )
        if len(a_shape) == 1:
            if a_dtype == "float64":
                vals = [float(a[i]) for i in idx]
            else:
                vals = [int(a[i]) for i in idx]
            return vals, a_dtype, sample_shape
        if len(a_shape) == 2:
            rows, cols = a_shape
            if axis_norm == 0:
                out = []
                for s in idx:
                    for c in range(cols):
                        out.append(a[s, c])
                out_shape = sample_shape + (cols,)
            else:
                out = []
                for r in range(rows):
                    for s in idx:
                        out.append(a[r, s])
                out_shape = (rows,) + sample_shape
            if a_dtype == "float64":
                return [float(v) for v in out], a_dtype, out_shape
            return [int(v) for v in out], a_dtype, out_shape
        raise AssertionError(f"unsupported choice array rank {len(a_shape)}")
    raise AssertionError(f"unsupported mirror a_kind {a_kind!r}")


def _check_mirror_choice(rec: dict, sampler: RawSampler, context: str) -> int:
    vals, dtype, out_shape = _mirror_choice_record(sampler, rec)
    assert list(out_shape) == rec["output_shape"], (
        context,
        "mirror shape",
        out_shape,
        rec["output_shape"],
    )
    if dtype == "float64":
        expected = [_hex_float(np.float64(v)) for v in vals]
        assert rec["output_hex"] == expected, (
            context,
            "mirror output_hex",
            rec["output_hex"],
            expected,
        )
    else:
        expected = [int(v) for v in vals]
        assert rec["output_values"] == expected, (
            context,
            "mirror output_values",
            rec["output_values"],
            expected,
        )
    return len(vals)


def _public_call_record(rng: np.random.Generator, rec: dict):
    method = rec.get("method", "choice")
    if method == "choice":
        a = _record_choice_a(rec)
        p = _record_p(rec)
        return rng.choice(
            a,
            size=_size_from_record(rec),
            replace=rec.get("replace", True),
            p=p,
            axis=rec.get("axis", 0),
            shuffle=rec.get("shuffle", True),
        )
    if method == "permutation":
        if "input_values" in rec:
            arr = np.array(rec["input_values"], dtype=np.int64).reshape(rec["input_shape"])
        else:
            arr = np.array(
                [_from_hex_float(v) for v in rec["input_hex"]], dtype=np.float64
            ).reshape(rec["input_shape"])
        return rng.permutation(arr, axis=rec.get("axis", 0))
    if method == "shuffle":
        if rec["dtype"] == "float64":
            arr = np.array(
                [_from_hex_float(v) for v in rec["input_hex"]], dtype=np.float64
            ).reshape(rec["shape"])
        else:
            arr = np.array(rec["input_values"], dtype=np.int64).reshape(rec["shape"])
        ret = rng.shuffle(arr, axis=rec["axis"])
        assert ret is None, (rec["label"], "shuffle must return None")
        return arr
    if method == "permuted":
        if rec["dtype"] == "float64":
            arr = np.array(
                [_from_hex_float(v) for v in rec["input_hex"]], dtype=np.float64
            ).reshape(rec["shape"])
        else:
            arr = np.array(rec["input_values"], dtype=np.int64).reshape(rec["shape"])
        axis = rec["axis"]
        if rec.get("out_provided"):
            out = np.empty_like(arr)
            res = rng.permuted(arr, axis=axis, out=out)
            assert res is out, (rec["label"], "permuted out identity")
            return out
        return rng.permuted(arr, axis=axis)
    raise AssertionError(f"unknown method {method!r}")


def _check_public_output(rec: dict, out, context: str) -> None:
    arr = np.asarray(out)
    if "output_dtype" in rec:
        _assert_output_payload(rec, out, context)
        return
    dtype = rec.get("dtype", rec.get("input_dtype", "int64"))
    assert rec["output_shape"] == list(arr.shape), (
        context,
        "shape",
        rec["output_shape"],
        list(arr.shape),
    )
    flat = arr.reshape(-1)
    if dtype == "float64":
        expected = [_hex_float(np.float64(v)) for v in flat]
        assert rec["output_hex"] == expected, (context, "output_hex")
    else:
        expected = [int(v) for v in flat]
        assert rec["output_values"] == expected, (context, "output_values")


def _input_flat_for_mirror(rec: dict, dtype: str, prefix: str = "input"):
    if dtype == "float64":
        return [_from_hex_float(x) for x in rec[f"{prefix}_hex"]]
    return list(rec[f"{prefix}_values"])


def _expected_json_flat(rec: dict, vals: list, dtype: str) -> list:
    if dtype == "float64":
        return [_hex_float(np.float64(v)) for v in vals]
    return [int(v) for v in vals]


def _stored_flat_json(rec: dict, dtype: str) -> list:
    if dtype == "float64":
        return rec["output_hex"]
    return rec["output_values"]


def _verify_choice_section(name: str, cases: list[dict]) -> int:
    total_values = 0
    for rec in cases:
        context = f"{name}/{rec['label']}"
        bg = np.random.PCG64(rec["seed_u64"])
        rng = np.random.Generator(bg)
        out = _public_call_record(rng, rec)
        _assert_output_payload(rec, out, context)
        _assert_cache(rec, bg)
        sampler = RawSampler(rec["seed_u64"])
        total_values += _check_mirror_choice(rec, sampler, context)
        stored_has, stored_hex = _state_cache(sampler.bg)
        assert rec["final_has_uint32"] == stored_has, (context, "mirror cache has")
        assert rec["final_uinteger_hex"] == stored_hex, (context, "mirror cache uint")
    return total_values


def _verify_permutation_range(cases: list[dict]) -> int:
    total = 0
    for rec in cases:
        context = f"permutation_range/{rec['label']}"
        bg = np.random.PCG64(rec["seed_u64"])
        rng = np.random.Generator(bg)
        out = rng.permutation(rec["n"])
        assert str(out.dtype) == rec["output_dtype"], context
        assert list(out.shape) == rec["output_shape"], context
        assert [int(v) for v in out.reshape(-1)] == rec["output_values"], context
        assert sorted(rec["output_values"]) == list(range(max(rec["n"], 0))), context
        _assert_cache(rec, bg)
        sampler = RawSampler(rec["seed_u64"])
        n = rec["n"]
        if n <= 0:
            mirrored = []
        else:
            mirrored = _shuffle_1d(sampler, list(range(n)), first=1)
        assert mirrored == rec["output_values"], (
            context,
            "Fisher-Yates mirror mismatch",
            mirrored,
            rec["output_values"],
        )
        stored_has, stored_hex = _state_cache(sampler.bg)
        assert rec["final_has_uint32"] == stored_has, (context, "mirror cache has")
        assert rec["final_uinteger_hex"] == stored_hex, (context, "mirror cache uint")
        total += len(rec["output_values"])
    return total


def _verify_permutation_array(cases: list[dict], two_d: bool = False) -> int:
    total = 0
    for rec in cases:
        context = f"permutation_array{'_2d' if two_d else ''}/{rec['label']}"
        dtype = rec["input_dtype"]
        shape = tuple(rec["input_shape"])
        if dtype == "float64":
            arr = np.array(
                [_from_hex_float(v) for v in rec["input_hex"]], dtype=np.float64
            ).reshape(shape)
        else:
            arr = np.array(rec["input_values"], dtype=np.int64).reshape(shape)
        original = arr.copy()
        bg = np.random.PCG64(rec["seed_u64"])
        rng = np.random.Generator(bg)
        if two_d:
            out = rng.permutation(arr, axis=rec["axis"])
            axis = rec["axis"]
        else:
            out = rng.permutation(arr)
            axis = 0
        assert not np.shares_memory(arr, out) or arr.size == 0, context
        if two_d:
            expected_flat = _permutation_2d_mirror(
                RawSampler(rec["seed_u64"]), _input_flat_for_mirror(rec, dtype, "input"),
                (shape[0], shape[1]), axis,
            )
        else:
            sampler = RawSampler(rec["seed_u64"])
            if shape[0] <= 1:
                expected_flat = _input_flat_for_mirror(rec, dtype, "input")
            else:
                expected_flat = _shuffle_1d(
                    sampler, _input_flat_for_mirror(rec, dtype, "input"), first=1
                )
        # Public API output check and mirror check.
        assert list(out.shape) == rec["output_shape"], context
        flat = out.reshape(-1)
        if dtype == "float64":
            expected_hex = [_hex_float(np.float64(v)) for v in flat]
            assert rec["output_hex"] == expected_hex, context
            mirror_hex = [_hex_float(np.float64(v)) for v in expected_flat]
            assert rec["output_hex"] == mirror_hex, (
                context,
                "mirror output_hex",
                rec["output_hex"],
                mirror_hex,
            )
            # Also verify arr unchanged and all elements are a permutation.
            assert np.array_equal(arr, original), context
        else:
            expected_int = [int(v) for v in flat]
            assert rec["output_values"] == expected_int, context
            mirror_int = [int(v) for v in expected_flat]
            assert rec["output_values"] == mirror_int, (
                context,
                "mirror output_values",
                rec["output_values"],
                mirror_int,
            )
            assert sorted(mirror_int) == sorted(rec["input_values"]), context
        _assert_cache(rec, bg)
        # Mirror used a fresh sampler with the same seed, so its cache matches.
        sampler_check = RawSampler(rec["seed_u64"])
        if two_d:
            _permutation_2d_mirror(
                sampler_check, _input_flat_for_mirror(rec, dtype, "input"),
                (shape[0], shape[1]), rec["axis"],
            )
        elif shape[0] > 1:
            _shuffle_1d(
                sampler_check, _input_flat_for_mirror(rec, dtype, "input"), first=1
            )
        stored_has, stored_hex = _state_cache(sampler_check.bg)
        assert rec["final_has_uint32"] == stored_has, (context, "mirror cache has")
        assert rec["final_uinteger_hex"] == stored_hex, (context, "mirror cache uint")
        total += len(flat)
    return total


def _verify_shuffle_section(cases: list[dict]) -> int:
    total = 0
    for rec in cases:
        context = f"shuffle_array/{rec['label']}"
        dtype = rec["dtype"]
        shape = tuple(rec["shape"])
        if dtype == "float64":
            arr = np.array(
                [_from_hex_float(v) for v in rec["input_hex"]], dtype=np.float64
            ).reshape(shape)
        else:
            arr = np.array(rec["input_values"], dtype=np.int64).reshape(shape)
        bg = np.random.PCG64(rec["seed_u64"])
        rng = np.random.Generator(bg)
        ret = rng.shuffle(arr, axis=rec["axis"])
        assert ret is None, context
        flat = arr.reshape(-1)
        if dtype == "float64":
            expected = [_hex_float(np.float64(v)) for v in flat]
            assert rec["output_hex"] == expected, context
        else:
            expected = [int(v) for v in flat]
            assert rec["output_values"] == expected, context
        _assert_cache(rec, bg)
        sampler = RawSampler(rec["seed_u64"])
        mirrored = _shuffle_array_mirror(
            sampler,
            _input_flat_for_mirror(rec, dtype, "input"),
            shape,
            rec["axis"],
        )
        if dtype == "float64":
            mirror_json = [_hex_float(np.float64(v)) for v in mirrored]
            assert rec["output_hex"] == mirror_json, (
                context,
                "Fisher-Yates mirror mismatch",
                rec["output_hex"],
                mirror_json,
            )
        else:
            mirror_json = [int(v) for v in mirrored]
            assert rec["output_values"] == mirror_json, (
                context,
                "Fisher-Yates mirror mismatch",
                rec["output_values"],
                mirror_json,
            )
        stored_has, stored_hex = _state_cache(sampler.bg)
        assert rec["final_has_uint32"] == stored_has, (context, "mirror cache has")
        assert rec["final_uinteger_hex"] == stored_hex, (context, "mirror cache uint")
        total += len(flat)
    return total


def _verify_shuffle_sequential(cases: list[dict]) -> int:
    total_calls = 0
    for seq in cases:
        context = f"shuffle_sequential/{seq['label']}"
        bg = np.random.PCG64(seq["seed_u64"])
        rng = np.random.Generator(bg)
        sampler = RawSampler(seq["seed_u64"])
        for call in seq["calls"]:
            ccontext = f"{context}/{call['label']}"
            dtype = call["dtype"]
            shape = tuple(call["shape"])
            if dtype == "float64":
                arr = np.array(
                    [_from_hex_float(v) for v in call["input_hex"]], dtype=np.float64
                ).reshape(shape)
            else:
                arr = np.array(call["input_values"], dtype=np.int64).reshape(shape)
            ret = rng.shuffle(arr, axis=call["axis"])
            assert ret is None, ccontext
            flat = arr.reshape(-1)
            if dtype == "float64":
                expected = [_hex_float(np.float64(v)) for v in flat]
                assert call["output_hex"] == expected, ccontext
            else:
                expected = [int(v) for v in flat]
                assert call["output_values"] == expected, ccontext
            _assert_cache(call, bg)
            mirrored = _shuffle_array_mirror(
                sampler,
                _input_flat_for_mirror(call, dtype, "input"),
                shape,
                call["axis"],
            )
            if dtype == "float64":
                mirror_json = [_hex_float(np.float64(v)) for v in mirrored]
                assert call["output_hex"] == mirror_json, (ccontext, "mirror")
            else:
                mirror_json = [int(v) for v in mirrored]
                assert call["output_values"] == mirror_json, (ccontext, "mirror")
            stored_has, stored_hex = _state_cache(sampler.bg)
            assert call["final_has_uint32"] == stored_has, (ccontext, "mirror cache has")
            assert call["final_uinteger_hex"] == stored_hex, (
                ccontext,
                "mirror cache uint",
            )
            total_calls += 1
    return total_calls


def _verify_mixed_sequential(cases: list[dict]) -> int:
    total_calls = 0
    for seq in cases:
        context = f"mixed_sequential/{seq['label']}"
        bg = np.random.PCG64(seq["seed_u64"])
        rng = np.random.Generator(bg)
        sampler = RawSampler(seq["seed_u64"])
        for call in seq["calls"]:
            ccontext = f"{context}/{call['label']}"
            method = call["method"]
            out = _public_call_record(rng, call)
            if method == "choice":
                _assert_output_payload(call, out, ccontext)
            else:
                _check_public_output(call, out, ccontext)
            _assert_cache(call, bg)
            if method == "choice":
                _check_mirror_choice(call, sampler, ccontext)
            elif method == "shuffle":
                dtype = call["dtype"]
                shape = tuple(call["shape"])
                mirrored = _shuffle_array_mirror(
                    sampler,
                    _input_flat_for_mirror(call, dtype, "input"),
                    shape,
                    call["axis"],
                )
                assert _stored_flat_json(call, dtype) == _expected_json_flat(
                    call, mirrored, dtype
                ), (ccontext, "shuffle mirror")
            elif method == "permutation":
                mirrored = _shuffle_1d(
                    sampler, call["input_values"], first=1
                )
                assert call["output_values"] == mirrored, (
                    ccontext,
                    "permutation mirror",
                )
            elif method == "permuted":
                dtype = call["dtype"]
                mirrored = _permuted_mirror(
                    sampler,
                    _input_flat_for_mirror(call, dtype, "input"),
                    tuple(call["shape"]),
                    call["axis"],
                )
                assert call["output_hex"] == _expected_json_flat(
                    call, mirrored, dtype
                ), (ccontext, "permuted mirror")
            else:
                raise AssertionError(f"unknown mixed method {method!r}")
            stored_has, stored_hex = _state_cache(sampler.bg)
            assert call["final_has_uint32"] == stored_has, (ccontext, "mirror cache has")
            assert call["final_uinteger_hex"] == stored_hex, (
                ccontext,
                "mirror cache uint",
            )
            total_calls += 1
    return total_calls


def _verify_permuted(cases: list[dict]) -> int:
    total = 0
    for rec in cases:
        context = f"permuted/{rec['label']}"
        dtype = rec["dtype"]
        shape = tuple(rec["shape"])
        if dtype == "float64":
            arr = np.array(
                [_from_hex_float(v) for v in rec["input_hex"]], dtype=np.float64
            ).reshape(shape)
        else:
            arr = np.array(rec["input_values"], dtype=np.int64).reshape(shape)
        original = arr.copy()
        bg = np.random.PCG64(rec["seed_u64"])
        rng = np.random.Generator(bg)
        if rec.get("out_provided"):
            out_buf = np.empty_like(arr)
            out = rng.permuted(arr, axis=rec["axis"], out=out_buf)
            assert out is out_buf, context
        else:
            out = rng.permuted(arr, axis=rec["axis"])
        assert np.array_equal(arr, original), (context, "input modified")
        assert list(out.shape) == rec["output_shape"], context
        flat = out.reshape(-1)
        if dtype == "float64":
            expected = [_hex_float(np.float64(v)) for v in flat]
            assert rec["output_hex"] == expected, context
        else:
            expected = [int(v) for v in flat]
            assert rec["output_values"] == expected, context
        _assert_cache(rec, bg)
        sampler = RawSampler(rec["seed_u64"])
        mirrored = _permuted_mirror(
            sampler,
            _input_flat_for_mirror(rec, dtype, "input"),
            shape,
            rec["axis"],
        )
        if dtype == "float64":
            mirror_json = [_hex_float(np.float64(v)) for v in mirrored]
            assert rec["output_hex"] == mirror_json, (
                context,
                "permuted mirror mismatch",
                rec["output_hex"],
                mirror_json,
            )
        else:
            mirror_json = [int(v) for v in mirrored]
            assert rec["output_values"] == mirror_json, (
                context,
                "permuted mirror mismatch",
                rec["output_values"],
                mirror_json,
            )
        stored_has, stored_hex = _state_cache(sampler.bg)
        assert rec["final_has_uint32"] == stored_has, (context, "mirror cache has")
        assert rec["final_uinteger_hex"] == stored_hex, (context, "mirror cache uint")
        total += len(flat)
    return total


def _call_error_spec(rng: np.random.Generator, spec: dict) -> None:
    method = spec["method"]

    def build_p():
        if "p_hex" not in spec:
            return None
        vals = [_from_hex_float(x) for x in spec["p_hex"]]
        dt = np.float32 if spec.get("p_source_dtype") == "float32" else np.float64
        arr = np.array(vals, dtype=dt)
        if "p_shape" in spec:
            arr = arr.reshape(spec["p_shape"])
        return arr

    if method == "choice":
        kind = spec["a_kind"]
        if kind == "int":
            a = spec["a_int"]
        elif kind == "none":
            a = None
        elif kind == "str":
            a = spec["a_str"]
        elif kind == "array_0d_float":
            a = np.array(_from_hex_float(spec["a_float_hex"]), dtype=np.float64)
        elif kind == "array":
            if spec["a_dtype"] == "float64":
                vals = [_from_hex_float(x) for x in spec["a_hex"]]
                a = np.array(vals, dtype=np.float64).reshape(spec["a_shape"])
            else:
                a = np.array(spec["a_values"], dtype=np.int64).reshape(spec["a_shape"])
        else:
            raise AssertionError(kind)
        size = spec["size"]
        if isinstance(size, list):
            size = tuple(size)
        rng.choice(
            a,
            size=size,
            replace=spec["replace"],
            p=build_p(),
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
            raise AssertionError(kind)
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
            raise AssertionError(kind)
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
            raise AssertionError(kind)
        out_kind = spec.get("out_kind", "none")
        out = None
        if out_kind == "list":
            out = [0, 0]
        elif out_kind in ("wrong_shape", "int_same_shape"):
            out = np.zeros(spec["out_shape"], dtype=np.int64)
        elif out_kind == "readonly_int":
            out = np.zeros(spec["out_shape"], dtype=np.int64)
            out.flags.writeable = False
        elif out_kind != "none":
            raise AssertionError(out_kind)
        rng.permuted(x, axis=spec["axis"], out=out)
    else:
        raise AssertionError(method)


def main() -> int:
    if np.__version__ != "2.5.5":
        print(f"FAIL: NumPy 2.5.5 required, found {np.__version__}", file=sys.stderr)
        return 1
    data = json.loads((VECTORS_DIR / "sampling.json").read_text(encoding="utf-8"))
    assert data["numpy_version"] == np.__version__
    assert data["schema_version"] == 1
    sections = data["cases"]

    totals = {}
    totals["choice_uniform"] = _verify_choice_section(
        "choice_uniform", sections["choice_uniform"]
    )
    totals["choice_array"] = _verify_choice_section(
        "choice_array", sections["choice_array"]
    )
    totals["choice_axis"] = _verify_choice_section(
        "choice_axis", sections["choice_axis"]
    )
    totals["choice_weighted"] = _verify_choice_section(
        "choice_weighted", sections["choice_weighted"]
    )
    mixed_calls = _verify_mixed_sequential(sections["mixed_sequential"])
    totals["permutation_range"] = _verify_permutation_range(
        sections["permutation_range"]
    )
    totals["permutation_array"] = _verify_permutation_array(
        sections["permutation_array"]
    )
    totals["permutation_array_2d"] = _verify_permutation_array(
        sections["permutation_array_2d"], two_d=True
    )
    totals["shuffle_array"] = _verify_shuffle_section(sections["shuffle_array"])
    shuffle_calls = _verify_shuffle_sequential(sections["shuffle_sequential"])
    totals["permuted"] = _verify_permuted(sections["permuted"])

    for err in data["error_cases"]:
        rng = np.random.Generator(np.random.PCG64(0))
        try:
            _call_error_spec(rng, err)
        except Exception as exc:  # noqa: BLE001 - verify exact contract
            assert type(exc).__name__ == err["expected_exception"], (
                err["label"],
                type(exc).__name__,
                err["expected_exception"],
            )
            assert str(exc) == err["expected_message"], (
                err["label"],
                str(exc),
                err["expected_message"],
            )
        else:
            raise AssertionError(f"expected error for {err['label']}")

    total_cases = sum(len(cases) for cases in sections.values())
    print(
        "sampling verify OK: "
        f"{total_cases} cases across {len(sections)} sections, "
        f"{sum(totals.values())} output values, "
        f"{mixed_calls} mixed sequential calls, "
        f"{shuffle_calls} shuffle sequential calls, "
        f"{len(data['error_cases'])} error contract cases"
    )
    assert set(data["coverage"]) == set(sections)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
