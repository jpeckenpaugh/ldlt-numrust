//! NumPy 2.5.5 oracle tests for `numrust-linalg`.
//!
//! Covers all 568 successful cases and all 41 error contracts from
//! `tools/numpy_oracle/vectors/linalg.json`, plus algebraic invariant checks
//! for QR, SVD, eig, and eigh as specified in `LINALG.md`.

#![allow(clippy::too_many_arguments)]

mod common;

use common::*;
use numrust_linalg::{
    cholesky, det, dot, eig, eig_pivot_len, eig_scratch_len, eigh, inv, matmul, matrix_power,
    matrix_power_i64, matrix_power_scratch_len, norm, norm_scratch_len, qr, qr_scratch_len,
    slogdet, solve, svd, svd_scratch_len, transpose, Complex, QrMode, Uplo,
};

fn cases_for(op: &'static str) -> impl Iterator<Item = &'static Case> {
    CASES.iter().filter(move |c| c.op == op)
}

fn check_shape(case_id: &str, label: &str, got: &[usize], expected: &[usize]) {
    assert_eq!(got, expected, "{case_id} {label}: shape mismatch");
}

#[test]
fn oracle_solve() {
    let mut count = 0;
    for case in cases_for("solve") {
        count += 1;
        let a_arr = input(case, "a");
        let b_arr = input(case, "b");
        let out_arr = output(case, "solution");
        assert_eq!(out_arr.shape, b_arr.shape, "{}", case.id);
        if is_f32(out_arr) {
            let a = arr_f32(a_arr);
            let b = arr_f32(b_arr);
            let expected = arr_f32(out_arr);
            let mut out = vec![0.0f32; b.len()];
            let mut work = vec![0.0f32; a.len()];
            solve(&a, a_arr.shape, &b, b_arr.shape, &mut out, &mut work)
                .unwrap_or_else(|e| panic!("{}: {e}", case.id));
            assert_f32_slice(
                case.id,
                "solution",
                &out,
                &expected,
                case.rtol as f32,
                case.atol as f32,
            );
        } else {
            let a = arr_f64(a_arr);
            let b = arr_f64(b_arr);
            let expected = arr_f64(out_arr);
            let mut out = vec![0.0f64; b.len()];
            let mut work = vec![0.0f64; a.len()];
            solve(&a, a_arr.shape, &b, b_arr.shape, &mut out, &mut work)
                .unwrap_or_else(|e| panic!("{}: {e}", case.id));
            assert_f64_slice(case.id, "solution", &out, &expected, case.rtol, case.atol);
        }
    }
    assert_eq!(count, 28);
}

#[test]
fn oracle_inv() {
    let mut count = 0;
    for case in cases_for("inv") {
        count += 1;
        let a_arr = input(case, "a");
        let out_arr = output(case, "inverse");
        assert_eq!(out_arr.shape, a_arr.shape, "{}", case.id);
        if is_f32(out_arr) {
            let a = arr_f32(a_arr);
            let expected = arr_f32(out_arr);
            let mut out = vec![0.0f32; a.len()];
            let mut work = vec![0.0f32; a.len()];
            inv(&a, a_arr.shape, &mut out, &mut work)
                .unwrap_or_else(|e| panic!("{}: {e}", case.id));
            assert_f32_slice(
                case.id,
                "inverse",
                &out,
                &expected,
                case.rtol as f32,
                case.atol as f32,
            );
        } else {
            let a = arr_f64(a_arr);
            let expected = arr_f64(out_arr);
            let mut out = vec![0.0f64; a.len()];
            let mut work = vec![0.0f64; a.len()];
            inv(&a, a_arr.shape, &mut out, &mut work)
                .unwrap_or_else(|e| panic!("{}: {e}", case.id));
            assert_f64_slice(case.id, "inverse", &out, &expected, case.rtol, case.atol);
        }
    }
    assert_eq!(count, 20);
}

#[test]
fn oracle_det() {
    let mut count = 0;
    for case in cases_for("det") {
        count += 1;
        let a_arr = input(case, "a");
        let out_arr = output(case, "det");
        if is_f32(out_arr) {
            let a = arr_f32(a_arr);
            let expected = arr_f32(out_arr)[0];
            let mut work = vec![0.0f32; a.len()];
            let got =
                det(&a, a_arr.shape, &mut work).unwrap_or_else(|e| panic!("{}: {e}", case.id));
            assert!(
                close_f32(got, expected, case.rtol as f32, case.atol as f32),
                "{}: det got {got:?}, expected {expected:?}",
                case.id
            );
        } else {
            let a = arr_f64(a_arr);
            let expected = arr_f64(out_arr)[0];
            let mut work = vec![0.0f64; a.len()];
            let got =
                det(&a, a_arr.shape, &mut work).unwrap_or_else(|e| panic!("{}: {e}", case.id));
            assert!(
                close_f64(got, expected, case.rtol, case.atol),
                "{}: det got {got:?}, expected {expected:?}",
                case.id
            );
        }
    }
    assert_eq!(count, 22);
}

#[test]
fn oracle_slogdet() {
    let mut count = 0;
    for case in cases_for("slogdet") {
        count += 1;
        let a_arr = input(case, "a");
        let sign_exp = output(case, "sign");
        let log_exp = output(case, "logabsdet");
        if is_f32(sign_exp) {
            let a = arr_f32(a_arr);
            let es = arr_f32(sign_exp)[0];
            let el = arr_f32(log_exp)[0];
            let mut work = vec![0.0f32; a.len()];
            let (sign, logabs) =
                slogdet(&a, a_arr.shape, &mut work).unwrap_or_else(|e| panic!("{}: {e}", case.id));
            assert!(
                close_f32(sign, es, case.rtol as f32, case.atol as f32)
                    && close_f32(logabs, el, case.rtol as f32, case.atol as f32),
                "{}: slogdet got ({sign:?}, {logabs:?}), expected ({es:?}, {el:?})",
                case.id
            );
        } else {
            let a = arr_f64(a_arr);
            let es = arr_f64(sign_exp)[0];
            let el = arr_f64(log_exp)[0];
            let mut work = vec![0.0f64; a.len()];
            let (sign, logabs) =
                slogdet(&a, a_arr.shape, &mut work).unwrap_or_else(|e| panic!("{}: {e}", case.id));
            assert!(
                close_f64(sign, es, case.rtol, case.atol)
                    && close_f64(logabs, el, case.rtol, case.atol),
                "{}: slogdet got ({sign:?}, {logabs:?}), expected ({es:?}, {el:?})",
                case.id
            );
        }
    }
    assert_eq!(count, 20);
}

#[test]
fn oracle_cholesky() {
    let mut count = 0;
    for case in cases_for("cholesky") {
        count += 1;
        let a_arr = input(case, "a");
        let out_arr = output(case, "factor");
        let upper = case.params.upper.unwrap_or(false);
        assert_eq!(out_arr.shape, a_arr.shape, "{}", case.id);
        if is_f32(out_arr) {
            let a = arr_f32(a_arr);
            let expected = arr_f32(out_arr);
            let mut out = vec![0.0f32; a.len()];
            cholesky(&a, a_arr.shape, upper, &mut out)
                .unwrap_or_else(|e| panic!("{}: {e}", case.id));
            assert_f32_slice(
                case.id,
                "factor",
                &out,
                &expected,
                case.rtol as f32,
                case.atol as f32,
            );
        } else {
            let a = arr_f64(a_arr);
            let expected = arr_f64(out_arr);
            let mut out = vec![0.0f64; a.len()];
            cholesky(&a, a_arr.shape, upper, &mut out)
                .unwrap_or_else(|e| panic!("{}: {e}", case.id));
            assert_f64_slice(case.id, "factor", &out, &expected, case.rtol, case.atol);
        }
    }
    assert_eq!(count, 20);
}

fn qr_invariants_f64(
    case_id: &str,
    a: &[f64],
    m: usize,
    n: usize,
    complete: bool,
    q: &[f64],
    r: &[f64],
    rtol: f64,
    atol: f64,
) {
    let k = m.min(n);
    let q_cols = if complete { m } else { k };
    let r_rows = if complete { m } else { k };
    assert_eq!(q.len(), m * q_cols, "{case_id}: q len");
    assert_eq!(r.len(), r_rows * n, "{case_id}: r len");
    // Reconstruct A = Q R.
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0;
            let max_c = if complete { m } else { k };
            for c in 0..max_c {
                sum += q[i * q_cols + c] * r[c * n + j];
            }
            let expected = if m * n == 0 { 0.0 } else { a[i * n + j] };
            let scale = expected.abs().max(1.0);
            assert!(
                (sum - expected).abs() <= atol + rtol * scale,
                "{case_id}: Q@R[{i},{j}] = {sum}, expected {expected}"
            );
        }
    }
    // Q^T Q = I.
    for c1 in 0..q_cols {
        for c2 in 0..q_cols {
            let mut dotv = 0.0;
            for i in 0..m {
                dotv += q[i * q_cols + c1] * q[i * q_cols + c2];
            }
            let expected = if c1 == c2 { 1.0 } else { 0.0 };
            assert!(
                (dotv - expected).abs() <= atol + rtol,
                "{case_id}: (Q^T Q)[{c1},{c2}] = {dotv}, expected {expected}"
            );
        }
    }
    // R upper triangular.
    for i in 0..r_rows {
        for j in 0..n.min(i) {
            assert!(
                r[i * n + j].abs() <= atol + rtol,
                "{case_id}: R[{i},{j}] = {} not upper triangular",
                r[i * n + j]
            );
        }
    }
}

fn qr_invariants_f32(
    case_id: &str,
    a: &[f32],
    m: usize,
    n: usize,
    complete: bool,
    q: &[f32],
    r: &[f32],
    rtol: f32,
    atol: f32,
) {
    let k = m.min(n);
    let q_cols = if complete { m } else { k };
    let r_rows = if complete { m } else { k };
    assert_eq!(q.len(), m * q_cols, "{case_id}: q len");
    assert_eq!(r.len(), r_rows * n, "{case_id}: r len");
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f32;
            let max_c = if complete { m } else { k };
            for c in 0..max_c {
                sum += q[i * q_cols + c] * r[c * n + j];
            }
            let expected = if m * n == 0 { 0.0 } else { a[i * n + j] };
            let scale = expected.abs().max(1.0);
            assert!(
                (sum - expected).abs() <= atol + rtol * scale,
                "{case_id}: Q@R[{i},{j}] = {sum}, expected {expected}"
            );
        }
    }
    for c1 in 0..q_cols {
        for c2 in 0..q_cols {
            let mut dotv = 0.0f32;
            for i in 0..m {
                dotv += q[i * q_cols + c1] * q[i * q_cols + c2];
            }
            let expected = if c1 == c2 { 1.0 } else { 0.0 };
            assert!(
                (dotv - expected).abs() <= atol + rtol,
                "{case_id}: (Q^T Q)[{c1},{c2}] = {dotv}, expected {expected}"
            );
        }
    }
    for i in 0..r_rows {
        for j in 0..n.min(i) {
            assert!(
                r[i * n + j].abs() <= atol + rtol,
                "{case_id}: R[{i},{j}] = {} not upper triangular",
                r[i * n + j]
            );
        }
    }
}

#[test]
fn oracle_qr_invariants() {
    let mut count = 0;
    for case in cases_for("qr") {
        count += 1;
        let a_arr = input(case, "a");
        let q_exp = output(case, "q");
        let r_exp = output(case, "r");
        let m = a_arr.shape[0];
        let n = a_arr.shape[1];
        let k = m.min(n);
        let complete = match case.params.mode.unwrap() {
            "reduced" => false,
            "complete" => true,
            other => panic!("unexpected mode {other}"),
        };
        let mode = if complete {
            QrMode::Complete
        } else {
            QrMode::Reduced
        };
        let q_cols = if complete { m } else { k };
        let r_rows = if complete { m } else { k };
        check_shape(case.id, "q", &[m, q_cols], q_exp.shape);
        check_shape(case.id, "r", &[r_rows, n], r_exp.shape);
        let mut q = vec![0.0f64; m * q_cols];
        let mut r = vec![0.0f64; r_rows * n];
        let mut work = vec![0.0f64; qr_scratch_len(m, n)];
        if is_f32(q_exp) {
            let a32 = arr_f32(a_arr);
            let q32_exp_shape = q_exp.shape;
            let r32_exp_shape = r_exp.shape;
            assert_eq!(q32_exp_shape, &[m, q_cols]);
            assert_eq!(r32_exp_shape, &[r_rows, n]);
            let mut q32 = vec![0.0f32; m * q_cols];
            let mut r32 = vec![0.0f32; r_rows * n];
            let mut w32 = vec![0.0f32; qr_scratch_len(m, n)];
            qr(&a32, a_arr.shape, mode, &mut q32, &mut r32, &mut w32)
                .unwrap_or_else(|e| panic!("{}: {e}", case.id));
            qr_invariants_f32(
                case.id,
                &a32,
                m,
                n,
                complete,
                &q32,
                &r32,
                case.rtol as f32,
                case.atol as f32,
            );
        } else {
            let a = arr_f64(a_arr);
            qr(&a, a_arr.shape, mode, &mut q, &mut r, &mut work)
                .unwrap_or_else(|e| panic!("{}: {e}", case.id));
            qr_invariants_f64(case.id, &a, m, n, complete, &q, &r, case.rtol, case.atol);
        }
    }
    assert_eq!(count, 50);
}

fn svd_invariants_f64(
    case_id: &str,
    a: &[f64],
    m: usize,
    n: usize,
    full: bool,
    u: &[f64],
    s: &[f64],
    vh: &[f64],
    rtol: f64,
    atol: f64,
) {
    let k = m.min(n);
    let u_cols = if full { m } else { k };
    let vh_rows = if full { n } else { k };
    assert_eq!(u.len(), m * u_cols, "{case_id}: u len");
    assert_eq!(s.len(), k, "{case_id}: s len");
    assert_eq!(vh.len(), vh_rows * n, "{case_id}: vh len");
    for i in 0..k {
        assert!(s[i] >= 0.0, "{case_id}: negative singular value {}", s[i]);
        if i + 1 < k {
            assert!(s[i] + atol >= s[i + 1], "{case_id}: s not descending");
        }
    }
    // Reconstruct A = U diag(s) Vh using leading k columns/rows.
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0;
            for c in 0..k {
                sum += u[i * u_cols + c] * s[c] * vh[c * n + j];
            }
            let expected = if m * n == 0 { 0.0 } else { a[i * n + j] };
            let scale = expected.abs().max(1.0);
            assert!(
                (sum - expected).abs() <= atol + rtol * scale,
                "{case_id}: U S Vh[{i},{j}] = {sum}, expected {expected}"
            );
        }
    }
    for c1 in 0..u_cols {
        for c2 in 0..u_cols {
            let mut dotv = 0.0;
            for i in 0..m {
                dotv += u[i * u_cols + c1] * u[i * u_cols + c2];
            }
            let expected = if c1 == c2 { 1.0 } else { 0.0 };
            assert!(
                (dotv - expected).abs() <= atol + rtol,
                "{case_id}: U orthonormal [{c1},{c2}] = {dotv}"
            );
        }
    }
    for r1 in 0..vh_rows {
        for r2 in 0..vh_rows {
            let mut dotv = 0.0;
            for j in 0..n {
                dotv += vh[r1 * n + j] * vh[r2 * n + j];
            }
            let expected = if r1 == r2 { 1.0 } else { 0.0 };
            assert!(
                (dotv - expected).abs() <= atol + rtol,
                "{case_id}: Vh orthonormal [{r1},{r2}] = {dotv}"
            );
        }
    }
}

fn svd_invariants_f32(
    case_id: &str,
    a: &[f32],
    m: usize,
    n: usize,
    full: bool,
    u: &[f32],
    s: &[f32],
    vh: &[f32],
    rtol: f32,
    atol: f32,
) {
    let k = m.min(n);
    let u_cols = if full { m } else { k };
    let vh_rows = if full { n } else { k };
    assert_eq!(u.len(), m * u_cols, "{case_id}: u len");
    assert_eq!(s.len(), k, "{case_id}: s len");
    assert_eq!(vh.len(), vh_rows * n, "{case_id}: vh len");
    for i in 0..k {
        assert!(s[i] >= 0.0, "{case_id}: negative singular value {}", s[i]);
        if i + 1 < k {
            assert!(s[i] + atol >= s[i + 1], "{case_id}: s not descending");
        }
    }
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f32;
            for c in 0..k {
                sum += u[i * u_cols + c] * s[c] * vh[c * n + j];
            }
            let expected = if m * n == 0 { 0.0 } else { a[i * n + j] };
            let scale = expected.abs().max(1.0);
            assert!(
                (sum - expected).abs() <= atol + rtol * scale,
                "{case_id}: U S Vh[{i},{j}] = {sum}, expected {expected}"
            );
        }
    }
    for c1 in 0..u_cols {
        for c2 in 0..u_cols {
            let mut dotv = 0.0f32;
            for i in 0..m {
                dotv += u[i * u_cols + c1] * u[i * u_cols + c2];
            }
            let expected = if c1 == c2 { 1.0 } else { 0.0 };
            assert!(
                (dotv - expected).abs() <= atol + rtol,
                "{case_id}: U orthonormal [{c1},{c2}] = {dotv}"
            );
        }
    }
    for r1 in 0..vh_rows {
        for r2 in 0..vh_rows {
            let mut dotv = 0.0f32;
            for j in 0..n {
                dotv += vh[r1 * n + j] * vh[r2 * n + j];
            }
            let expected = if r1 == r2 { 1.0 } else { 0.0 };
            assert!(
                (dotv - expected).abs() <= atol + rtol,
                "{case_id}: Vh orthonormal [{r1},{r2}] = {dotv}"
            );
        }
    }
}

#[test]
fn oracle_svd_invariants() {
    let mut count = 0;
    for case in cases_for("svd") {
        count += 1;
        let a_arr = input(case, "a");
        let s_exp = output(case, "s");
        let compute_uv = case.params.compute_uv.unwrap_or(true);
        let full = case.params.full_matrices.unwrap_or(false);
        let m = a_arr.shape[0];
        let n = a_arr.shape[1];
        let k = m.min(n);
        let u_cols = if full { m } else { k };
        let vh_rows = if full { n } else { k };
        check_shape(case.id, "s", &[k], s_exp.shape);
        if compute_uv {
            check_shape(case.id, "u", &[m, u_cols], output(case, "u").shape);
            check_shape(case.id, "vh", &[vh_rows, n], output(case, "vh").shape);
        }
        if is_f32(s_exp) {
            let a = arr_f32(a_arr);
            let expected = arr_f32(s_exp);
            let mut s = vec![0.0f32; k];
            if compute_uv {
                let mut u = vec![0.0f32; m * u_cols];
                let mut vh = vec![0.0f32; vh_rows * n];
                let mut work = vec![0.0f32; svd_scratch_len(m, n, full, true)];
                svd(
                    &a,
                    a_arr.shape,
                    full,
                    true,
                    &mut u,
                    &mut s,
                    &mut vh,
                    &mut work,
                )
                .unwrap_or_else(|e| panic!("{}: {e}", case.id));
                assert_f32_slice(
                    case.id,
                    "s",
                    &s,
                    &expected,
                    case.rtol as f32,
                    case.atol as f32,
                );
                svd_invariants_f32(
                    case.id,
                    &a,
                    m,
                    n,
                    full,
                    &u,
                    &s,
                    &vh,
                    case.rtol as f32,
                    case.atol as f32,
                );
            } else {
                let mut work = vec![0.0f32; svd_scratch_len(m, n, full, false)];
                svd(
                    &a,
                    a_arr.shape,
                    full,
                    false,
                    &mut [],
                    &mut s,
                    &mut [],
                    &mut work,
                )
                .unwrap_or_else(|e| panic!("{}: {e}", case.id));
                assert_f32_slice(
                    case.id,
                    "s",
                    &s,
                    &expected,
                    case.rtol as f32,
                    case.atol as f32,
                );
            }
        } else {
            let a = arr_f64(a_arr);
            let expected = arr_f64(s_exp);
            let mut s = vec![0.0f64; k];
            if compute_uv {
                let mut u = vec![0.0f64; m * u_cols];
                let mut vh = vec![0.0f64; vh_rows * n];
                let mut work = vec![0.0f64; svd_scratch_len(m, n, full, true)];
                svd(
                    &a,
                    a_arr.shape,
                    full,
                    true,
                    &mut u,
                    &mut s,
                    &mut vh,
                    &mut work,
                )
                .unwrap_or_else(|e| panic!("{}: {e}", case.id));
                assert_f64_slice(case.id, "s", &s, &expected, case.rtol, case.atol);
                svd_invariants_f64(case.id, &a, m, n, full, &u, &s, &vh, case.rtol, case.atol);
            } else {
                let mut work = vec![0.0f64; svd_scratch_len(m, n, full, false)];
                svd(
                    &a,
                    a_arr.shape,
                    full,
                    false,
                    &mut [],
                    &mut s,
                    &mut [],
                    &mut work,
                )
                .unwrap_or_else(|e| panic!("{}: {e}", case.id));
                assert_f64_slice(case.id, "s", &s, &expected, case.rtol, case.atol);
            }
        }
    }
    assert_eq!(count, 55);
}

fn match_eigenvalues_c128(
    case_id: &str,
    actual: &[Complex<f64>],
    expected: &[Complex<f64>],
    rtol: f64,
    atol: f64,
) -> bool {
    fn rec(
        idx: usize,
        actual: &[Complex<f64>],
        expected: &[Complex<f64>],
        used: &mut [bool],
        rtol: f64,
        atol: f64,
    ) -> bool {
        if idx == expected.len() {
            return true;
        }
        for j in 0..actual.len() {
            if !used[j] && close_c128(actual[j], expected[idx], rtol, atol) {
                used[j] = true;
                if rec(idx + 1, actual, expected, used, rtol, atol) {
                    return true;
                }
                used[j] = false;
            }
        }
        false
    }
    let _ = case_id;
    let mut used = vec![false; actual.len()];
    rec(0, actual, expected, &mut used, rtol, atol)
}

fn match_eigenvalues_c64(
    actual: &[Complex<f32>],
    expected: &[Complex<f32>],
    rtol: f32,
    atol: f32,
) -> bool {
    fn rec(
        idx: usize,
        actual: &[Complex<f32>],
        expected: &[Complex<f32>],
        used: &mut [bool],
        rtol: f32,
        atol: f32,
    ) -> bool {
        if idx == expected.len() {
            return true;
        }
        for j in 0..actual.len() {
            if !used[j] && close_c64(actual[j], expected[idx], rtol, atol) {
                used[j] = true;
                if rec(idx + 1, actual, expected, used, rtol, atol) {
                    return true;
                }
                used[j] = false;
            }
        }
        false
    }
    let mut used = vec![false; actual.len()];
    rec(0, actual, expected, &mut used, rtol, atol)
}

#[test]
fn oracle_eig_invariants() {
    let mut count = 0;
    for case in cases_for("eig") {
        count += 1;
        let a_arr = input(case, "a");
        let w_exp = output(case, "w");
        let v_exp = output(case, "v");
        let n = a_arr.shape[0];
        check_shape(case.id, "w", &[n], w_exp.shape);
        check_shape(case.id, "v", &[n, n], v_exp.shape);
        if is_c64(w_exp) {
            let a = arr_f32(a_arr);
            let expected_w = arr_c64(w_exp);
            let mut w = vec![Complex::new(0.0f32, 0.0f32); n];
            let mut v = vec![Complex::new(0.0f32, 0.0f32); n * n];
            let mut work = vec![Complex::new(0.0f32, 0.0f32); eig_scratch_len(n)];
            let mut piv = vec![0usize; eig_pivot_len(n)];
            eig(&a, a_arr.shape, &mut w, &mut v, &mut work, &mut piv)
                .unwrap_or_else(|e| panic!("{}: {e}", case.id));
            assert!(
                match_eigenvalues_c64(&w, &expected_w, case.rtol as f32, case.atol as f32),
                "{}: eigenvalue multiset mismatch: got {w:?}, expected {expected_w:?}",
                case.id
            );
            let a64: Vec<f64> = a.iter().map(|&x| x as f64).collect();
            let scale: f64 = a64.iter().map(|x| x.abs()).sum::<f64>() + 1.0;
            let tol = (case.atol as f32 as f64) + (case.rtol as f32 as f64) * scale;
            for j in 0..n {
                let mut norm2 = 0.0f64;
                for i in 0..n {
                    let c = v[i * n + j];
                    norm2 += (c.re as f64) * (c.re as f64) + (c.im as f64) * (c.im as f64);
                }
                assert!(
                    (norm2.sqrt() - 1.0).abs() <= tol * 10.0,
                    "{}: eigenvector {j} norm {}",
                    case.id,
                    norm2.sqrt()
                );
                let wj = w[j];
                for i in 0..n {
                    let mut acc = Complex::new(0.0f64, 0.0f64);
                    for c in 0..n {
                        let av = a64[i * n + c];
                        let vc = v[c * n + j];
                        acc.re += av * vc.re as f64;
                        acc.im += av * vc.im as f64;
                    }
                    let wi = Complex::new(wj.re as f64, wj.im as f64);
                    let vi = Complex::new(v[i * n + j].re as f64, v[i * n + j].im as f64);
                    let res = Complex::new(
                        acc.re - (wi.re * vi.re - wi.im * vi.im),
                        acc.im - (wi.re * vi.im + wi.im * vi.re),
                    );
                    assert!(
                        res.re.hypot(res.im) <= tol * 10.0,
                        "{}: eig residual [{i},{j}] = {:?}",
                        case.id,
                        res
                    );
                }
            }
        } else {
            let a = arr_f64(a_arr);
            let expected_w = arr_c128(w_exp);
            let mut w = vec![Complex::new(0.0f64, 0.0f64); n];
            let mut v = vec![Complex::new(0.0f64, 0.0f64); n * n];
            let mut work = vec![Complex::new(0.0f64, 0.0f64); eig_scratch_len(n)];
            let mut piv = vec![0usize; eig_pivot_len(n)];
            eig(&a, a_arr.shape, &mut w, &mut v, &mut work, &mut piv)
                .unwrap_or_else(|e| panic!("{}: {e}", case.id));
            assert!(
                match_eigenvalues_c128(case.id, &w, &expected_w, case.rtol, case.atol),
                "{}: eigenvalue multiset mismatch: got {w:?}, expected {expected_w:?}",
                case.id
            );
            let scale: f64 = a.iter().map(|x| x.abs()).sum::<f64>() + 1.0;
            let tol = case.atol + case.rtol * scale;
            for j in 0..n {
                let mut norm2 = 0.0f64;
                for i in 0..n {
                    let c = v[i * n + j];
                    norm2 += c.re * c.re + c.im * c.im;
                }
                assert!(
                    (norm2.sqrt() - 1.0).abs() <= tol * 10.0,
                    "{}: eigenvector {j} norm {}",
                    case.id,
                    norm2.sqrt()
                );
                let wj = w[j];
                for i in 0..n {
                    let mut acc = Complex::new(0.0f64, 0.0f64);
                    for c in 0..n {
                        let av = a[i * n + c];
                        let vc = v[c * n + j];
                        acc.re += av * vc.re;
                        acc.im += av * vc.im;
                    }
                    let vi = v[i * n + j];
                    let res = Complex::new(
                        acc.re - (wj.re * vi.re - wj.im * vi.im),
                        acc.im - (wj.re * vi.im + wj.im * vi.re),
                    );
                    assert!(
                        res.re.hypot(res.im) <= tol * 10.0,
                        "{}: eig residual [{i},{j}] = {:?}",
                        case.id,
                        res
                    );
                }
            }
        }
    }
    assert_eq!(count, 19);
}

fn eigh_invariants_f64(
    case_id: &str,
    a: &[f64],
    n: usize,
    upper: bool,
    w: &[f64],
    v: &[f64],
    rtol: f64,
    atol: f64,
) {
    let mut scale = 1.0f64;
    for &x in a {
        scale = scale.max(x.abs());
    }
    let tol = atol + rtol * scale * (n as f64);
    for i in 0..n.saturating_sub(1) {
        assert!(
            w[i] <= w[i + 1] + tol,
            "{case_id}: eigh eigenvalues not ascending"
        );
    }
    // Reconstruct symmetric A from the selected triangle.
    for j in 0..n {
        for i in 0..n {
            let mut acc = 0.0;
            for c in 0..n {
                acc += a[i.min(c) * n + i.max(c)] * v[c * n + j];
            }
            let expected = w[j] * v[i * n + j];
            assert!(
                (acc - expected).abs() <= tol * 10.0,
                "{case_id}: A@v != w*v at [{i},{j}]"
            );
        }
    }
    for c1 in 0..n {
        for c2 in 0..n {
            let mut dotv = 0.0;
            for i in 0..n {
                dotv += v[i * n + c1] * v[i * n + c2];
            }
            let expected = if c1 == c2 { 1.0 } else { 0.0 };
            assert!(
                (dotv - expected).abs() <= tol * 10.0,
                "{case_id}: eigh V orthonormal failed [{c1},{c2}]"
            );
        }
    }
    let _ = upper;
}

fn eigh_invariants_f32(
    case_id: &str,
    a: &[f32],
    n: usize,
    w: &[f32],
    v: &[f32],
    rtol: f32,
    atol: f32,
) {
    let mut scale = 1.0f64;
    for &x in a {
        scale = scale.max(x.abs() as f64);
    }
    let tol = (atol as f64) + (rtol as f64) * scale * (n as f64);
    for i in 0..n.saturating_sub(1) {
        assert!(
            (w[i] as f64) <= (w[i + 1] as f64) + tol,
            "{case_id}: eigh eigenvalues not ascending"
        );
    }
    let a64: Vec<f64> = a.iter().map(|&x| x as f64).collect();
    let v64: Vec<f64> = v.iter().map(|&x| x as f64).collect();
    for j in 0..n {
        for i in 0..n {
            let mut acc = 0.0;
            for c in 0..n {
                acc += a64[i.min(c) * n + i.max(c)] * v64[c * n + j];
            }
            let expected = w[j] as f64 * v64[i * n + j];
            assert!(
                (acc - expected).abs() <= tol * 10.0,
                "{case_id}: A@v != w*v at [{i},{j}]"
            );
        }
    }
    for c1 in 0..n {
        for c2 in 0..n {
            let mut dotv = 0.0;
            for i in 0..n {
                dotv += v64[i * n + c1] * v64[i * n + c2];
            }
            let expected = if c1 == c2 { 1.0 } else { 0.0 };
            assert!(
                (dotv - expected).abs() <= tol * 10.0,
                "{case_id}: eigh V orthonormal failed [{c1},{c2}]"
            );
        }
    }
}

#[test]
fn oracle_eigh_invariants() {
    let mut count = 0;
    for case in cases_for("eigh") {
        count += 1;
        let a_arr = input(case, "a");
        let w_exp = output(case, "w");
        let v_exp = output(case, "v");
        let n = a_arr.shape[0];
        check_shape(case.id, "w", &[n], w_exp.shape);
        check_shape(case.id, "v", &[n, n], v_exp.shape);
        let uplo = Uplo::parse(case.params.uplo.unwrap()).unwrap();
        if is_f32(w_exp) {
            let a = arr_f32(a_arr);
            let expected_w = arr_f32(w_exp);
            let mut w = vec![0.0f32; n];
            let mut v = vec![0.0f32; n * n];
            let mut work = vec![0.0f32; n * n];
            eigh(&a, a_arr.shape, uplo, &mut w, &mut v, &mut work)
                .unwrap_or_else(|e| panic!("{}: {e}", case.id));
            assert_f32_slice(
                case.id,
                "w",
                &w,
                &expected_w,
                case.rtol as f32,
                case.atol as f32,
            );
            eigh_invariants_f32(case.id, &a, n, &w, &v, case.rtol as f32, case.atol as f32);
        } else {
            let a = arr_f64(a_arr);
            let expected_w = arr_f64(w_exp);
            let mut w = vec![0.0f64; n];
            let mut v = vec![0.0f64; n * n];
            let mut work = vec![0.0f64; n * n];
            eigh(&a, a_arr.shape, uplo, &mut w, &mut v, &mut work)
                .unwrap_or_else(|e| panic!("{}: {e}", case.id));
            assert_f64_slice(case.id, "w", &w, &expected_w, case.rtol, case.atol);
            eigh_invariants_f64(
                case.id,
                &a,
                n,
                matches!(uplo, Uplo::Upper),
                &w,
                &v,
                case.rtol,
                case.atol,
            );
        }
    }
    assert_eq!(count, 32);
}

#[test]
fn oracle_norm() {
    let mut count = 0;
    for case in cases_for("norm") {
        count += 1;
        let x_arr = input(case, "x");
        let out_arr = output(case, "norm");
        let ord = norm_order(&case.params);
        let scratch_len = if x_arr.shape.len() == 2 {
            norm_scratch_len(x_arr.shape[0], x_arr.shape[1])
        } else {
            0
        };
        if is_f32(out_arr) {
            let x = arr_f32(x_arr);
            let expected = arr_f32(out_arr)[0];
            let mut work = vec![0.0f32; scratch_len];
            let got = norm(&x, x_arr.shape, ord, &mut work)
                .unwrap_or_else(|e| panic!("{}: {e}", case.id));
            assert!(
                close_f32(got, expected, case.rtol as f32, case.atol as f32),
                "{}: norm got {got:?}, expected {expected:?}",
                case.id
            );
        } else {
            let x = arr_f64(x_arr);
            let expected = arr_f64(out_arr)[0];
            let mut work = vec![0.0f64; scratch_len];
            let got = norm(&x, x_arr.shape, ord, &mut work)
                .unwrap_or_else(|e| panic!("{}: {e}", case.id));
            assert!(
                close_f64(got, expected, case.rtol, case.atol),
                "{}: norm got {got:?}, expected {expected:?}",
                case.id
            );
        }
    }
    assert_eq!(count, 223);
}

#[test]
fn oracle_matrix_power() {
    let mut count = 0;
    for case in cases_for("matrix_power") {
        count += 1;
        let a_arr = input(case, "a");
        let out_arr = output(case, "result");
        let n_power = case.params.n.unwrap();
        assert_eq!(out_arr.shape, a_arr.shape, "{}", case.id);
        if is_int(out_arr) {
            let a = arr_i64(a_arr);
            let expected = arr_i64(out_arr);
            let n = a_arr.shape[0];
            let mut out = vec![0i64; n * n];
            let mut work = vec![0i64; matrix_power_scratch_len(n)];
            matrix_power_i64(&a, a_arr.shape, n_power, &mut out, &mut work)
                .unwrap_or_else(|e| panic!("{}: {e}", case.id));
            assert_eq!(out, expected, "{}: int matrix_power", case.id);
        } else if is_f32(out_arr) {
            let a = arr_f32(a_arr);
            let expected = arr_f32(out_arr);
            let n = a_arr.shape[0];
            let mut out = vec![0.0f32; n * n];
            let mut work = vec![0.0f32; matrix_power_scratch_len(n)];
            matrix_power(&a, a_arr.shape, n_power, &mut out, &mut work)
                .unwrap_or_else(|e| panic!("{}: {e}", case.id));
            assert_f32_slice(
                case.id,
                "result",
                &out,
                &expected,
                case.rtol as f32,
                case.atol as f32,
            );
        } else {
            let a = arr_f64(a_arr);
            let expected = arr_f64(out_arr);
            let n = a_arr.shape[0];
            let mut out = vec![0.0f64; n * n];
            let mut work = vec![0.0f64; matrix_power_scratch_len(n)];
            matrix_power(&a, a_arr.shape, n_power, &mut out, &mut work)
                .unwrap_or_else(|e| panic!("{}: {e}", case.id));
            assert_f64_slice(case.id, "result", &out, &expected, case.rtol, case.atol);
        }
    }
    assert_eq!(count, 36);
}

fn run_matmul_like(case: &Case) {
    let a_arr = input(case, "a");
    let b_arr = input(case, "b");
    let out_arr = output(case, "result");
    if is_int(out_arr) {
        let a = arr_i64(a_arr);
        let b = arr_i64(b_arr);
        let expected = arr_i64(out_arr);
        let mut out = vec![0i64; shape_len(out_arr.shape)];
        matmul(&a, a_arr.shape, &b, b_arr.shape, &mut out, out_arr.shape)
            .unwrap_or_else(|e| panic!("{}: {e}", case.id));
        assert_eq!(out, expected, "{}", case.id);
    } else if is_f32(out_arr) {
        let a = arr_f32(a_arr);
        let b = arr_f32(b_arr);
        let expected = arr_f32(out_arr);
        let mut out = vec![0.0f32; shape_len(out_arr.shape)];
        matmul(&a, a_arr.shape, &b, b_arr.shape, &mut out, out_arr.shape)
            .unwrap_or_else(|e| panic!("{}: {e}", case.id));
        assert_f32_slice(
            case.id,
            "result",
            &out,
            &expected,
            case.rtol as f32,
            case.atol as f32,
        );
    } else {
        let a = arr_f64(a_arr);
        let b = arr_f64(b_arr);
        let expected = arr_f64(out_arr);
        let mut out = vec![0.0f64; shape_len(out_arr.shape)];
        matmul(&a, a_arr.shape, &b, b_arr.shape, &mut out, out_arr.shape)
            .unwrap_or_else(|e| panic!("{}: {e}", case.id));
        assert_f64_slice(case.id, "result", &out, &expected, case.rtol, case.atol);
    }
}

#[test]
fn oracle_matmul() {
    let mut count = 0;
    for case in cases_for("matmul") {
        count += 1;
        run_matmul_like(case);
    }
    assert_eq!(count, 16);
}

#[test]
fn oracle_matmul_operator() {
    let mut count = 0;
    for case in cases_for("matmul_operator") {
        count += 1;
        // `@` maps to the same matmul kernel.
        run_matmul_like(case);
    }
    assert_eq!(count, 4);
}

#[test]
fn oracle_dot() {
    let mut count = 0;
    for case in cases_for("dot") {
        count += 1;
        let a_arr = input(case, "a");
        let b_arr = input(case, "b");
        let out_arr = output(case, "result");
        if is_int(out_arr) {
            let a = arr_i64(a_arr);
            let b = arr_i64(b_arr);
            let expected = arr_i64(out_arr);
            let mut out = vec![0i64; shape_len(out_arr.shape)];
            dot(&a, a_arr.shape, &b, b_arr.shape, &mut out, out_arr.shape)
                .unwrap_or_else(|e| panic!("{}: {e}", case.id));
            assert_eq!(out, expected, "{}", case.id);
        } else if is_f32(out_arr) {
            let a = arr_f32(a_arr);
            let b = arr_f32(b_arr);
            let expected = arr_f32(out_arr);
            let mut out = vec![0.0f32; shape_len(out_arr.shape)];
            dot(&a, a_arr.shape, &b, b_arr.shape, &mut out, out_arr.shape)
                .unwrap_or_else(|e| panic!("{}: {e}", case.id));
            assert_f32_slice(
                case.id,
                "result",
                &out,
                &expected,
                case.rtol as f32,
                case.atol as f32,
            );
        } else {
            let a = arr_f64(a_arr);
            let b = arr_f64(b_arr);
            let expected = arr_f64(out_arr);
            let mut out = vec![0.0f64; shape_len(out_arr.shape)];
            dot(&a, a_arr.shape, &b, b_arr.shape, &mut out, out_arr.shape)
                .unwrap_or_else(|e| panic!("{}: {e}", case.id));
            assert_f64_slice(case.id, "result", &out, &expected, case.rtol, case.atol);
        }
    }
    assert_eq!(count, 12);
}

#[test]
fn oracle_transpose() {
    let mut count = 0;
    for case in cases_for("transpose") {
        count += 1;
        let x_arr = input(case, "x");
        let out_arr = output(case, "result");
        let axes_vec: Option<Vec<usize>> = match case.params.axes {
            AxesParam::Absent | AxesParam::Null => None,
            AxesParam::List(xs) => Some(xs.iter().map(|&x| x as usize).collect()),
        };
        let axes = axes_vec.as_deref();
        if is_int(out_arr) {
            let x = arr_i64(x_arr);
            let expected = arr_i64(out_arr);
            let mut out = vec![0i64; x.len()];
            transpose(&x, x_arr.shape, axes, &mut out)
                .unwrap_or_else(|e| panic!("{}: {e}", case.id));
            assert_eq!(out, expected, "{}", case.id);
        } else if is_f32(out_arr) {
            let x = arr_f32(x_arr);
            let expected = arr_f32(out_arr);
            let mut out = vec![0.0f32; x.len()];
            transpose(&x, x_arr.shape, axes, &mut out)
                .unwrap_or_else(|e| panic!("{}: {e}", case.id));
            assert_f32_slice(
                case.id,
                "result",
                &out,
                &expected,
                case.rtol as f32,
                case.atol as f32,
            );
        } else {
            let x = arr_f64(x_arr);
            let expected = arr_f64(out_arr);
            let mut out = vec![0.0f64; x.len()];
            transpose(&x, x_arr.shape, axes, &mut out)
                .unwrap_or_else(|e| panic!("{}: {e}", case.id));
            assert_f64_slice(case.id, "result", &out, &expected, case.rtol, case.atol);
        }
    }
    assert_eq!(count, 11);
}

fn error_input<'a>(ec: &'a ErrorCase, name: &str) -> &'a Arr {
    ec.inputs
        .iter()
        .find(|(k, _)| *k == name)
        .map(|(_, v)| v)
        .unwrap_or_else(|| panic!("error case {} missing input {name}", ec.id))
}

#[test]
fn oracle_error_contracts() {
    let mut count = 0;
    for ec in ERROR_CASES {
        count += 1;
        let message = match ec.op {
            "solve" => {
                let a_arr = error_input(ec, "a");
                let b_arr = error_input(ec, "b");
                let a = arr_f64(a_arr);
                let b = arr_f64(b_arr);
                let mut out = vec![0.0f64; b.len()];
                let mut work = vec![0.0f64; a.len()];
                error_message(solve(&a, a_arr.shape, &b, b_arr.shape, &mut out, &mut work))
            }
            "matmul" => {
                let a_arr = error_input(ec, "a");
                let b_arr = error_input(ec, "b");
                let a = arr_f64(a_arr);
                let b = arr_f64(b_arr);
                let mut out = vec![0.0f64; 1];
                error_message(matmul(&a, a_arr.shape, &b, b_arr.shape, &mut out, &[]))
            }
            "dot" => {
                let a_arr = error_input(ec, "a");
                let b_arr = error_input(ec, "b");
                let a = arr_f64(a_arr);
                let b = arr_f64(b_arr);
                let mut out = vec![0.0f64; 1];
                error_message(dot(&a, a_arr.shape, &b, b_arr.shape, &mut out, &[]))
            }
            "inv" => {
                let a_arr = error_input(ec, "a");
                let a = arr_f64(a_arr);
                let mut out = vec![0.0f64; a.len()];
                let mut work = vec![0.0f64; a.len()];
                error_message(inv(&a, a_arr.shape, &mut out, &mut work))
            }
            "det" => {
                let a_arr = error_input(ec, "a");
                let a = arr_f64(a_arr);
                let mut work = vec![0.0f64; a.len()];
                match det(&a, a_arr.shape, &mut work) {
                    Ok(_) => panic!("{}: expected error", ec.id),
                    Err(e) => e.to_string(),
                }
            }
            "slogdet" => {
                let a_arr = error_input(ec, "a");
                let a = arr_f64(a_arr);
                let mut work = vec![0.0f64; a.len()];
                match slogdet(&a, a_arr.shape, &mut work) {
                    Ok(_) => panic!("{}: expected error", ec.id),
                    Err(e) => e.to_string(),
                }
            }
            "cholesky" => {
                let a_arr = error_input(ec, "a");
                let a = arr_f64(a_arr);
                let mut out = vec![0.0f64; shape_len(a_arr.shape)];
                error_message(cholesky(
                    &a,
                    a_arr.shape,
                    ec.params.upper.unwrap_or(false),
                    &mut out,
                ))
            }
            "qr" => {
                if ec.id == "qr:bad_mode" {
                    match QrMode::parse(ec.params.mode.unwrap()) {
                        Ok(_) => panic!("{}: expected error", ec.id),
                        Err(e) => e.to_string(),
                    }
                } else {
                    let a_arr = error_input(ec, "a");
                    let a = arr_f64(a_arr);
                    let mut q = Vec::new();
                    let mut r = Vec::new();
                    let mut work = Vec::new();
                    error_message(qr(
                        &a,
                        a_arr.shape,
                        QrMode::Reduced,
                        &mut q,
                        &mut r,
                        &mut work,
                    ))
                }
            }
            "svd" => {
                let a_arr = error_input(ec, "a");
                let a = arr_f64(a_arr);
                let mut u = Vec::new();
                let mut s = Vec::new();
                let mut vh = Vec::new();
                let mut work = Vec::new();
                error_message(svd(
                    &a,
                    a_arr.shape,
                    ec.params.full_matrices.unwrap_or(true),
                    ec.params.compute_uv.unwrap_or(true),
                    &mut u,
                    &mut s,
                    &mut vh,
                    &mut work,
                ))
            }
            "eig" => {
                let a_arr = error_input(ec, "a");
                let a = arr_f64(a_arr);
                let mut w = Vec::new();
                let mut v = Vec::new();
                let mut work = Vec::new();
                let mut piv = Vec::new();
                error_message(eig(&a, a_arr.shape, &mut w, &mut v, &mut work, &mut piv))
            }
            "eigh" => {
                if ec.id == "eigh:bad_uplo" {
                    match Uplo::parse(ec.params.uplo.unwrap()) {
                        Ok(_) => panic!("{}: expected error", ec.id),
                        Err(e) => e.to_string(),
                    }
                } else {
                    let a_arr = error_input(ec, "a");
                    let a = arr_f64(a_arr);
                    let mut w = Vec::new();
                    let mut v = Vec::new();
                    let mut work = Vec::new();
                    error_message(eigh(
                        &a,
                        a_arr.shape,
                        Uplo::Lower,
                        &mut w,
                        &mut v,
                        &mut work,
                    ))
                }
            }
            "norm" => {
                let x_arr = error_input(ec, "x");
                let x = arr_f64(x_arr);
                let mut work = if x_arr.shape.len() == 2 {
                    vec![0.0f64; norm_scratch_len(x_arr.shape[0], x_arr.shape[1])]
                } else {
                    Vec::new()
                };
                let ord = norm_order(&ec.params);
                match norm(&x, x_arr.shape, ord, &mut work) {
                    Ok(_) => panic!("{}: expected error", ec.id),
                    Err(e) => e.to_string(),
                }
            }
            "matrix_power" => {
                let a_arr = error_input(ec, "a");
                let a = arr_f64(a_arr);
                let n = a_arr.shape[0];
                let mut out = vec![0.0f64; n * n];
                let mut work = vec![0.0f64; matrix_power_scratch_len(n)];
                error_message(matrix_power(
                    &a,
                    a_arr.shape,
                    ec.params.n.unwrap(),
                    &mut out,
                    &mut work,
                ))
            }
            "transpose" => {
                let x_arr = error_input(ec, "x");
                let x = arr_f64(x_arr);
                let axes_vec: Option<Vec<usize>> = match ec.params.axes {
                    AxesParam::Absent | AxesParam::Null => None,
                    AxesParam::List(xs) => Some(xs.iter().map(|&v| v as usize).collect()),
                };
                let mut out = vec![0.0f64; x.len()];
                error_message(transpose(&x, x_arr.shape, axes_vec.as_deref(), &mut out))
            }
            other => panic!("unhandled error op {other}"),
        };
        assert_eq!(message, ec.expected, "error contract {}", ec.id);
    }
    assert_eq!(count, 41);
}
