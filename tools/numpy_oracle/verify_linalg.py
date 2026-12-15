#!/usr/bin/env python3
"""Verify vectors/linalg.json against the pinned NumPy 2.5.5 oracle.

Checks:
- schema, metadata, encoding, fixture/tolerance policy and coverage counts;
- every successful case is replayed through the public NumPy linalg API from
  the stored exact IEEE hex inputs/params;
- unique-output operations (solve/inv/det/slogdet/cholesky/norm/
  matrix_power/matmul/dot/transpose) are compared element-wise within the
  documented per-case tolerance (exact for integer dtypes, exact signed
  infinities for -inf logabsdet);
- sign/order-ambiguous decompositions (qr/svd/eig/eigh) are checked through
  algebraic invariants on both stored and replayed outputs (A=Q@R with
  orthonormal Q and upper-triangular R; U@diag(s)@Vh=A with orthonormal
  U/Vh and descending nonnegative singular values; A@V=V@diag(w) residuals
  with unit-norm eigenvectors; eigh ascending eigenvalues), plus comparison of
  the unique spectral values (|diag(R)|, singular values, eigenvalue multisets);
- all error contracts raise the exact exception class and message;
- LINALG.md is byte-identical to the rendered summary.

Usage (from tools/numpy_oracle with the pinned .venv):
    .venv/bin/python verify_linalg.py
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VECTORS_DIR = HERE / "vectors"
sys.path.insert(0, str(HERE))

from generate_fft_linalg import (  # noqa: E402
    LINALG_FLOAT32_TOLERANCE,
    LINALG_FLOAT64_TOLERANCE,
    LINALG_ILL_CONDITIONED_TOLERANCE,
    decode_array,
    encode_array,
    render_linalg_summary,
)

REQUIRED_OPS = {
    "solve",
    "inv",
    "det",
    "slogdet",
    "cholesky",
    "qr",
    "svd",
    "eig",
    "eigh",
    "norm",
    "matrix_power",
    "matmul",
    "matmul_operator",
    "dot",
    "transpose",
}

OUTPUT_NAMES = {
    "solve": ("solution",),
    "inv": ("inverse",),
    "det": ("det",),
    "slogdet": ("sign", "logabsdet"),
    "cholesky": ("factor",),
    "qr": ("q", "r"),
    "svd": ("u", "s", "vh"),
    "eig": ("w", "v"),
    "eigh": ("w", "v"),
    "norm": ("norm",),
    "matrix_power": ("result",),
    "matmul": ("result",),
    "matmul_operator": ("result",),
    "dot": ("result",),
    "transpose": ("result",),
}


def _normalize_params(op: str, params: dict) -> dict:
    out = dict(params)
    if op == "transpose" and out.get("axes") is not None:
        out["axes"] = tuple(out["axes"])
    if op == "norm":
        value = out.get("ord")
        if value == "inf":
            out["ord"] = np.inf
        elif value == "-inf":
            out["ord"] = -np.inf
    return out


def _replay(op: str, inputs: dict[str, np.ndarray], params: dict):
    if op == "solve":
        return np.linalg.solve(inputs["a"], inputs["b"])
    if op == "inv":
        return np.linalg.inv(inputs["a"])
    if op == "det":
        return np.linalg.det(inputs["a"])
    if op == "slogdet":
        return np.linalg.slogdet(inputs["a"])
    if op == "cholesky":
        return np.linalg.cholesky(
            inputs["a"], upper=params.get("upper", False)
        )
    if op == "qr":
        return np.linalg.qr(inputs["a"], mode=params.get("mode", "reduced"))
    if op == "svd":
        return np.linalg.svd(
            inputs["a"],
            full_matrices=params.get("full_matrices", True),
            compute_uv=params.get("compute_uv", True),
        )
    if op == "eig":
        return np.linalg.eig(inputs["a"])
    if op == "eigh":
        return np.linalg.eigh(inputs["a"], UPLO=params.get("UPLO", "L"))
    if op == "norm":
        return np.linalg.norm(inputs["x"], ord=params.get("ord"))
    if op == "matrix_power":
        return np.linalg.matrix_power(inputs["a"], params["n"])
    if op == "matmul":
        return np.matmul(inputs["a"], inputs["b"])
    if op == "matmul_operator":
        return inputs["a"] @ inputs["b"]
    if op == "dot":
        return np.dot(inputs["a"], inputs["b"])
    if op == "transpose":
        return np.transpose(inputs["x"], axes=params.get("axes"))
    raise ValueError(f"unknown linalg op: {op}")


def _call_linalg_case(case: dict) -> tuple[dict[str, np.ndarray], list[str]]:
    op = case["op"]
    inputs = {
        name: decode_array(rec) for name, rec in case["inputs"].items()
    }
    params = _normalize_params(op, case["params"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _replay(op, inputs, params)
    warns = [f"{w.category.__name__}: {w.message}" for w in caught]
    if op == "svd" and not params.get("compute_uv", True):
        return {"s": np.asarray(result)}, warns
    names = OUTPUT_NAMES[op]
    if len(names) == 1:
        return {names[0]: np.asarray(result)}, warns
    assert isinstance(result, tuple), (op, type(result))
    return (
        {name: np.asarray(value) for name, value in zip(names, result)},
        warns,
    )


def _assert_close_numeric(
    expected, actual, tol: dict, context: str, *, allow_dtype_diff: bool = True
) -> None:
    e = np.asarray(expected)
    a = np.asarray(actual)
    assert e.shape == a.shape, (
        f"{context}: shape mismatch {e.shape} != {a.shape}"
    )
    if not allow_dtype_diff:
        assert np.dtype(e.dtype) == np.dtype(a.dtype), (
            f"{context}: dtype mismatch {e.dtype} != {a.dtype}"
        )
    rtol = float(tol["rtol"])
    atol = float(tol["atol"])
    if e.dtype.kind in "iu" and a.dtype.kind in "iu":
        assert np.array_equal(e, a), f"{context}: integer values differ"
        return
    parts_e = (e.real, e.imag) if e.dtype.kind == "c" else (e,)
    parts_a = (a.real, a.imag) if a.dtype.kind == "c" else (a,)
    for ep_raw, ap_raw in zip(parts_e, parts_a):
        ep = ep_raw.astype(np.float64)
        ap = ap_raw.astype(np.float64)
        nan_e = np.isnan(ep)
        nan_a = np.isnan(ap)
        assert np.array_equal(nan_e, nan_a), f"{context}: NaN mismatch"
        inf_e = np.isinf(ep)
        inf_a = np.isinf(ap)
        assert np.array_equal(inf_e, inf_a), f"{context}: Inf mismatch"
        if np.any(inf_e):
            assert np.all(ep[inf_e] == ap[inf_a]), (
                f"{context}: signed infinity mismatch"
            )
        finite = ~(nan_e | inf_e)
        if np.any(finite):
            diff = np.abs(ep[finite] - ap[finite])
            bound = atol + rtol * np.abs(ep[finite])
            if not np.all(diff <= bound):
                worst = int(np.argmax(diff - bound))
                raise AssertionError(
                    f"{context}: tolerance exceeded (rtol={rtol}, atol={atol}): "
                    f"expected={ep[finite][worst]!r} actual={ap[finite][worst]!r} "
                    f"diff={diff[worst]!r} bound={bound[worst]!r}"
                )


def _assert_record_compatible(expected: dict, actual: dict, context: str) -> None:
    for key in ("shape", "dtype", "encoding"):
        assert expected[key] == actual[key], (
            f"{context}: metadata {key!r} mismatch: "
            f"{expected[key]!r} != {actual[key]!r}"
        )


def _assert_close_record(
    expected: dict, actual: dict, tol: dict, context: str
) -> None:
    _assert_record_compatible(expected, actual, context)
    _assert_close_numeric(
        decode_array(expected), decode_array(actual), tol, context,
        allow_dtype_diff=False,
    )


def _check_tolerance_case(case: dict, tol: dict) -> None:
    expected_outputs = case["outputs"]
    replayed, warns = _call_linalg_case(case)
    assert case.get("warnings", []) == warns, (
        f"{case['id']}: warnings mismatch {case.get('warnings', [])} != {warns}"
    )
    assert set(expected_outputs) == set(replayed), (
        f"{case['id']}: output names {sorted(expected_outputs)} != "
        f"{sorted(replayed)}"
    )
    for name, expected_rec in expected_outputs.items():
        actual_rec = encode_array(replayed[name])
        _assert_close_record(
            expected_rec, actual_rec, tol, f"{case['id']}/{name}"
        )


def _check_qr_invariants(
    A: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    mode: str,
    tol: dict,
    context: str,
) -> None:
    A = np.asarray(A)
    Q = np.asarray(Q)
    R = np.asarray(R)
    m, n = A.shape
    k = min(m, n)
    if mode == "reduced":
        exp_q, exp_r = (m, k), (k, n)
    elif mode == "complete":
        exp_q, exp_r = (m, m), (m, n)
    else:
        raise AssertionError(f"{context}: unexpected mode {mode!r}")
    assert Q.shape == exp_q, f"{context}: Q shape {Q.shape} != {exp_q}"
    assert R.shape == exp_r, f"{context}: R shape {R.shape} != {exp_r}"
    Af = A.astype(np.float64)
    Qf = Q.astype(np.float64)
    Rf = R.astype(np.float64)
    _assert_close_numeric(Qf @ Rf, Af, tol, f"{context}: A=Q@R")
    _assert_close_numeric(
        np.eye(Qf.shape[1], dtype=np.float64),
        Qf.T @ Qf,
        tol,
        f"{context}: Q^T@Q=I",
    )
    max_r = max(1.0, float(np.max(np.abs(Rf))) if Rf.size else 1.0)
    for i in range(Rf.shape[0]):
        for j in range(min(i, Rf.shape[1])):
            assert abs(float(Rf[i, j])) <= tol["atol"] + tol["rtol"] * max_r, (
                f"{context}: R not upper triangular at ({i},{j})={Rf[i, j]!r}"
            )


def _check_svd_invariants(
    A: np.ndarray,
    outputs: dict[str, np.ndarray],
    full_matrices: bool,
    compute_uv: bool,
    tol: dict,
    context: str,
) -> None:
    A = np.asarray(A)
    m, n = A.shape
    k = min(m, n)
    s = np.asarray(outputs["s"])
    assert s.shape == (k,), f"{context}: s shape {s.shape} != {(k,)}"
    sf = s.astype(np.float64)
    assert np.all(sf >= -tol["atol"]), f"{context}: negative singular value"
    scale = max(1.0, float(np.max(np.abs(sf))) if sf.size else 1.0)
    assert np.all(sf[:-1] + tol["atol"] + tol["rtol"] * scale >= sf[1:]), (
        f"{context}: singular values not descending: {sf!r}"
    )
    if not compute_uv:
        assert set(outputs) == {"s"}, outputs.keys()
        return
    assert set(outputs) == {"u", "s", "vh"}, outputs.keys()
    U = np.asarray(outputs["u"])
    Vh = np.asarray(outputs["vh"])
    if full_matrices:
        exp_u, exp_vh = (m, m), (n, n)
    else:
        exp_u, exp_vh = (m, k), (k, n)
    assert U.shape == exp_u, f"{context}: U shape {U.shape} != {exp_u}"
    assert Vh.shape == exp_vh, f"{context}: Vh shape {Vh.shape} != {exp_vh}"
    Uf = U.astype(np.float64)
    Vhf = Vh.astype(np.float64)
    Af = A.astype(np.float64)
    # Orthonormal columns of U, orthonormal rows of Vh.
    _assert_close_numeric(
        np.eye(Uf.shape[1], dtype=np.float64),
        Uf.T @ Uf,
        tol,
        f"{context}: U^T U=I",
    )
    _assert_close_numeric(
        np.eye(Vhf.shape[0], dtype=np.float64),
        Vhf @ Vhf.T,
        tol,
        f"{context}: Vh Vh^T=I",
    )
    # Reconstruction; supports empty k=0 shapes.
    diag_s = np.diag(sf) if k else np.zeros((0, 0), dtype=np.float64)
    recon = Uf[:, :k] @ diag_s @ Vhf[:k, :]
    assert recon.shape == A.shape, (
        f"{context}: reconstructed shape {recon.shape} != {A.shape}"
    )
    _assert_close_numeric(recon, Af, tol, f"{context}: U diag(s) Vh=A")


def _check_eig_invariants(
    A: np.ndarray,
    w: np.ndarray,
    v: np.ndarray,
    tol: dict,
    context: str,
) -> None:
    A = np.asarray(A)
    w = np.asarray(w)
    v = np.asarray(v)
    n = A.shape[0]
    assert A.shape == (n, n), f"{context}: A not square {A.shape}"
    assert w.shape == (n,), f"{context}: w shape {w.shape} != {(n,)}"
    assert v.shape == (n, n), f"{context}: v shape {v.shape} != {(n, n)}"
    Af = A.astype(np.complex128)
    wf = w.astype(np.complex128)
    vf = v.astype(np.complex128)
    norms = np.linalg.norm(vf, axis=0)
    for j in range(n):
        assert abs(float(norms[j]) - 1.0) <= tol["atol"] + tol["rtol"], (
            f"{context}: eigenvector {j} norm {norms[j]!r} != 1"
        )
    a_norm = float(np.linalg.norm(Af, "fro")) if n else 0.0
    w_max = float(np.max(np.abs(wf))) if n else 0.0
    scale = max(1.0, a_norm + w_max)
    for j in range(n):
        residual = Af @ vf[:, j] - wf[j] * vf[:, j]
        res_norm = float(np.linalg.norm(residual))
        bound = tol["atol"] * max(1.0, np.sqrt(n)) + tol["rtol"] * scale
        assert res_norm <= bound, (
            f"{context}: eigenpair {j} residual {res_norm!r} > {bound!r}"
        )


def _assert_eigenvalue_multiset_close(
    expected_w: np.ndarray,
    actual_w: np.ndarray,
    tol: dict,
    context: str,
) -> None:
    remaining = [complex(x) for x in actual_w]
    for e_raw in expected_w:
        e = complex(e_raw)
        found = False
        for idx, r in enumerate(remaining):
            bound = tol["atol"] + tol["rtol"] * max(abs(e), abs(r), 1.0)
            if abs(e - r) <= bound:
                remaining.pop(idx)
                found = True
                break
        assert found, (
            f"{context}: eigenvalue {e!r} not matched in replay {actual_w!r}"
        )


def _check_eigh_invariants(
    A: np.ndarray,
    w: np.ndarray,
    v: np.ndarray,
    tol: dict,
    context: str,
) -> None:
    A = np.asarray(A)
    w = np.asarray(w)
    v = np.asarray(v)
    n = A.shape[0]
    assert A.shape == (n, n), f"{context}: A not square {A.shape}"
    assert w.shape == (n,), f"{context}: w shape {w.shape} != {(n,)}"
    assert v.shape == (n, n), f"{context}: v shape {v.shape} != {(n, n)}"
    Af = A.astype(np.float64)
    wf = w.astype(np.float64)
    vf = v.astype(np.float64)
    max_w = max(1.0, float(np.max(np.abs(wf))) if n else 1.0)
    for j in range(max(0, n - 1)):
        assert wf[j] <= wf[j + 1] + tol["atol"] + tol["rtol"] * max_w, (
            f"{context}: eigh eigenvalues not ascending: {wf!r}"
        )
    _assert_close_numeric(
        Af @ vf,
        vf * wf[None, :],
        tol,
        f"{context}: A@V=V@diag(w)",
    )
    _assert_close_numeric(
        np.eye(n, dtype=np.float64),
        vf.T @ vf,
        tol,
        f"{context}: V^T@V=I",
    )


def _check_invariant_case(case: dict, tol: dict) -> None:
    cid = case["id"]
    op = case["op"]
    inputs = {
        name: decode_array(rec) for name, rec in case["inputs"].items()
    }
    expected_outputs = {
        name: decode_array(rec) for name, rec in case["outputs"].items()
    }
    replayed, warns = _call_linalg_case(case)
    assert case.get("warnings", []) == warns, (
        f"{cid}: warnings mismatch {case.get('warnings', [])} != {warns}"
    )
    replayed_records = {
        name: encode_array(value) for name, value in replayed.items()
    }
    assert set(expected_outputs) == set(replayed), (
        f"{cid}: output names {sorted(expected_outputs)} != {sorted(replayed)}"
    )
    for name, expected_rec in case["outputs"].items():
        _assert_record_compatible(
            expected_rec, replayed_records[name], f"{cid}/{name}"
        )
    params = _normalize_params(op, case["params"])
    if op == "qr":
        mode = params.get("mode", "reduced")
        _check_qr_invariants(
            inputs["a"], expected_outputs["q"], expected_outputs["r"], mode,
            tol, f"{cid}/stored",
        )
        _check_qr_invariants(
            inputs["a"], replayed["q"], replayed["r"], mode, tol,
            f"{cid}/replay",
        )
        k = min(inputs["a"].shape)
        de = np.abs(np.diag(expected_outputs["r"].astype(np.float64))[:k])
        da = np.abs(np.diag(replayed["r"].astype(np.float64))[:k])
        _assert_close_numeric(de, da, tol, f"{cid}: |diag(R)|")
    elif op == "svd":
        full = params.get("full_matrices", True)
        compute_uv = params.get("compute_uv", True)
        _check_svd_invariants(
            inputs["a"], expected_outputs, full, compute_uv, tol,
            f"{cid}/stored",
        )
        _check_svd_invariants(
            inputs["a"], replayed, full, compute_uv, tol, f"{cid}/replay",
        )
        _assert_close_numeric(
            expected_outputs["s"].astype(np.float64),
            replayed["s"].astype(np.float64),
            tol,
            f"{cid}: singular values stored vs replay",
        )
    elif op == "eig":
        _check_eig_invariants(
            inputs["a"], expected_outputs["w"], expected_outputs["v"], tol,
            f"{cid}/stored",
        )
        _check_eig_invariants(
            inputs["a"], replayed["w"], replayed["v"], tol,
            f"{cid}/replay",
        )
        _assert_eigenvalue_multiset_close(
            expected_outputs["w"], replayed["w"], tol, cid
        )
    elif op == "eigh":
        _check_eigh_invariants(
            inputs["a"], expected_outputs["w"], expected_outputs["v"], tol,
            f"{cid}/stored",
        )
        _check_eigh_invariants(
            inputs["a"], replayed["w"], replayed["v"], tol, f"{cid}/replay",
        )
        _assert_close_numeric(
            expected_outputs["w"].astype(np.float64),
            replayed["w"].astype(np.float64),
            tol,
            f"{cid}: eigenvalues stored vs replay",
        )
    else:
        raise AssertionError(f"{cid}: unknown invariant check for {op}")


def main() -> int:
    if np.__version__ != "2.5.5":
        print(
            f"FAIL: NumPy 2.5.5 required, found {np.__version__}",
            file=sys.stderr,
        )
        return 1

    obj = json.loads((VECTORS_DIR / "linalg.json").read_text(encoding="utf-8"))
    assert obj["schema_version"] == 1
    assert obj["numpy_version"] == np.__version__
    assert obj["encoding"]["arrays"]
    assert obj["encoding"]["params"]
    assert obj["encoding"]["error_contracts"]
    pol = obj["tolerance_policy"]
    assert pol["eval_class"] == "approximate"
    assert pol["float64"] == LINALG_FLOAT64_TOLERANCE
    assert pol["float32"] == LINALG_FLOAT32_TOLERANCE
    assert pol["ill_conditioned"] == LINALG_ILL_CONDITIONED_TOLERANCE

    ops = obj["operations"]
    assert set(ops) == REQUIRED_OPS, sorted(set(ops) ^ REQUIRED_OPS)
    cov = obj["coverage"]
    assert cov["functions_covered"] == sorted(REQUIRED_OPS)
    assert cov["operations"] == {op: len(cases) for op, cases in ops.items()}
    assert cov["total_cases"] == sum(len(cases) for cases in ops.values())
    assert cov["fixtures"] == sorted(cov["fixtures"])
    assert len(cov["fixtures"]) > 0

    seen_ids: set[str] = set()
    total = 0
    count_by_check: dict[str, int] = {}
    for op, cases in ops.items():
        assert cases, f"empty operation list: {op}"
        for case in cases:
            total += 1
            assert case["op"] == op, case
            cid = case["id"]
            assert cid not in seen_ids, f"duplicate case id: {cid}"
            seen_ids.add(cid)
            assert cid.startswith(op + ":"), cid
            # Input records must roundtrip exactly.
            for name, rec in case["inputs"].items():
                assert rec["encoding"] in (
                    "ieee_be_hex",
                    "ieee_be_hex_complex_pairs",
                    "int",
                    "bool",
                ), (cid, name, rec["encoding"])
                arr = decode_array(rec)
                assert encode_array(arr) == rec, (
                    f"{cid}/{name}: input encode roundtrip"
                )
            check = case["check"]
            count_by_check[check] = count_by_check.get(check, 0) + 1
            if check == "tolerance":
                assert "tolerance" in case, cid
                _check_tolerance_case(case, case["tolerance"])
            elif check in (
                "qr_invariants",
                "svd_invariants",
                "eig_invariants",
                "eigh_invariants",
            ):
                assert "tolerance" in case, cid
                _check_invariant_case(case, case["tolerance"])
            else:
                raise AssertionError(f"{cid}: unknown check mode {check!r}")

    errors = obj["error_contracts"]
    assert cov["error_contracts"] == len(errors)
    for case in errors:
        cid = case["id"]
        assert cid not in seen_ids, f"duplicate case id: {cid}"
        seen_ids.add(cid)
        op = case["op"]
        assert op in REQUIRED_OPS, case
        inputs = {
            name: decode_array(rec) for name, rec in case["inputs"].items()
        }
        params = _normalize_params(op, case["params"])
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _replay(op, inputs, params)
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

    rendered = render_linalg_summary(obj)
    actual_md = (VECTORS_DIR / "LINALG.md").read_text(encoding="utf-8")
    assert actual_md == rendered, (
        "LINALG.md out of sync with render_linalg_summary()"
    )

    print(
        f"linalg verify OK: {total} cases across {len(ops)} operations "
        f"({count_by_check}), {len(errors)} error contracts, "
        f"NumPy {obj['numpy_version']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
