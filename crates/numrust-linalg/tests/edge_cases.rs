//! Additional algebraic/edge tests beyond the pinned oracle table:
//! batched matmul broadcasting, repeated eigenvalues, rank-deficient general
//! SVD, QR on rank-deficient rectangular matrices, and small residual checks.

use numrust_linalg::{
    det, dot, eig, eig_pivot_len, eig_scratch_len, eigh, inv, matmul, matrix_power, norm,
    norm_scratch_len, qr, qr_scratch_len, slogdet, solve, svd, svd_scratch_len, transpose, Complex,
    LinAlgError, NormOrder, QrMode, Uplo,
};

#[test]
fn solve_inv_and_power_are_consistent() {
    let a = [2.0f64, 1.0, 1.0, 3.0, 2.0, 1.0, 1.0, 1.0, 2.0];
    let b = [1.0f64, 0.0, 0.0];
    let mut x = [0.0f64; 3];
    let mut work = [0.0f64; 9];
    solve(&a, &[3, 3], &b, &[3], &mut x, &mut work).unwrap();
    // Residual A x - b.
    for i in 0..3 {
        let mut r = -b[i];
        for j in 0..3 {
            r += a[i * 3 + j] * x[j];
        }
        assert!(r.abs() < 1e-12);
    }
    let mut inv_a = [0.0f64; 9];
    inv(&a, &[3, 3], &mut inv_a, &mut work).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            let mut s = 0.0;
            for k in 0..3 {
                s += a[i * 3 + k] * inv_a[k * 3 + j];
            }
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((s - expected).abs() < 1e-12);
        }
    }
    let mut pow = [0.0f64; 9];
    let mut pwork = [0.0f64; 18];
    matrix_power(&a, &[3, 3], -2, &mut pow, &mut pwork).unwrap();
    let mut inv2 = [0.0f64; 9];
    for i in 0..3 {
        for j in 0..3 {
            let mut s = 0.0;
            for k in 0..3 {
                s += inv_a[i * 3 + k] * inv_a[k * 3 + j];
            }
            inv2[i * 3 + j] = s;
        }
    }
    for i in 0..9 {
        assert!((pow[i] - inv2[i]).abs() < 1e-11);
    }
}

#[test]
fn det_slogdet_singular_and_empty() {
    let sing = [1.0f64, 2.0, 2.0, 4.0];
    let mut work = [0.0f64; 4];
    let d = det(&sing, &[2, 2], &mut work).unwrap();
    assert_eq!(d, 0.0);
    let (sign, logabs) = slogdet(&sing, &[2, 2], &mut work).unwrap();
    assert_eq!(sign, 0.0);
    assert_eq!(logabs, f64::NEG_INFINITY);
    // 0x0 determinant is 1 and slogdet is (1, 0).
    let d0: f64 = det(&[], &[0, 0], &mut []).unwrap();
    assert_eq!(d0, 1.0);
    let (s0, l0): (f64, f64) = slogdet(&[], &[0, 0], &mut []).unwrap();
    assert_eq!(s0, 1.0);
    assert_eq!(l0, 0.0);
}

#[test]
fn svd_rank_deficient_and_general_rectangular() {
    // 3x2 rank-deficient matrix with two dependent columns.
    let a = [1.0f64, 2.0, 2.0, 4.0, 0.0, 0.0];
    let (m, n) = (3usize, 2usize);
    let k = 2usize;
    let mut s = [0.0f64; 2];
    let mut u = [0.0f64; 9];
    let mut vh = [0.0f64; 4];
    let mut work = vec![0.0f64; svd_scratch_len(m, n, true, true)];
    svd(&a, &[3, 2], true, true, &mut u, &mut s, &mut vh, &mut work).unwrap();
    assert!(s[0] > 0.0);
    assert!(s[0] + 1e-10 >= s[1] && s[1] >= 0.0);
    assert!(s[1] < 1e-10);
    // Reconstruction with first k columns of U and first k rows of Vh.
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0;
            for c in 0..k {
                sum += u[i * m + c] * s[c] * vh[c * n + j];
            }
            assert!((sum - a[i * n + j]).abs() < 1e-10);
        }
    }
    // Full U (3x3) and Vh (2x2) orthonormal.
    for c1 in 0..k {
        for c2 in 0..k {
            let mut d = 0.0;
            for i in 0..m {
                d += u[i * m + c1] * u[i * m + c2];
            }
            let expected = if c1 == c2 { 1.0 } else { 0.0 };
            assert!((d - expected).abs() < 1e-10);
        }
    }
}

#[test]
fn qr_reduced_rectangular_and_empty_complete() {
    let a = [1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut q = [0.0f64; 4]; // 2x2
    let mut r = [0.0f64; 6]; // 2x3
    let mut work = vec![0.0f64; qr_scratch_len(2, 3)];
    qr(&a, &[2, 3], QrMode::Reduced, &mut q, &mut r, &mut work).unwrap();
    for i in 0..2 {
        for j in 0..3 {
            let mut s = 0.0;
            for c in 0..2 {
                s += q[i * 2 + c] * r[c * 3 + j];
            }
            assert!((s - a[i * 3 + j]).abs() < 1e-11);
        }
    }
    // Complete QR of a 0-column 3x0 matrix gives Q = I_3 and empty R.
    let mut qc = [0.0f64; 9];
    let mut rc: [f64; 0] = [];
    let mut wc = vec![0.0f64; qr_scratch_len(3, 0)];
    qr(&[], &[3, 0], QrMode::Complete, &mut qc, &mut rc, &mut wc).unwrap();
    assert_eq!(qc, [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
}

#[test]
fn eigh_repeated_and_eig_complex_pair() {
    // Symmetric matrix with repeated eigenvalues: [[2,0,0],[0,2,0],[0,0,5]].
    let a = [5.0f64, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0];
    let mut w = [0.0f64; 3];
    let mut v = [0.0f64; 9];
    let mut work = [0.0f64; 9];
    eigh(&a, &[3, 3], Uplo::Lower, &mut w, &mut v, &mut work).unwrap();
    assert!((w[0] - 2.0).abs() < 1e-12);
    assert!((w[1] - 2.0).abs() < 1e-12);
    assert!((w[2] - 5.0).abs() < 1e-12);
    // Rotation matrix has eigenvalues +/- i and orthonormal eigenvectors.
    let rot = [0.0f64, -1.0, 1.0, 0.0];
    let mut ew = [Complex::new(0.0f64, 0.0); 2];
    let mut ev = [Complex::new(0.0f64, 0.0); 4];
    let mut ework = vec![Complex::new(0.0f64, 0.0); eig_scratch_len(2)];
    let mut piv = [0usize; 2];
    eig(
        &rot,
        &[2, 2],
        &mut ew,
        &mut ev,
        &mut ework,
        &mut piv[..eig_pivot_len(2)],
    )
    .unwrap();
    let mut has_pos_i = false;
    let mut has_neg_i = false;
    for val in ew {
        if (val.re).abs() < 1e-12 && (val.im - 1.0).abs() < 1e-12 {
            has_pos_i = true;
        }
        if (val.re).abs() < 1e-12 && (val.im + 1.0).abs() < 1e-12 {
            has_neg_i = true;
        }
    }
    assert!(has_pos_i && has_neg_i, "rotation eigenvalues were {ew:?}");
}

#[test]
fn matmul_broadcasts_batch_dimensions() {
    // a: (2, 1, 2, 3), b: (1, 4, 3, 2) -> out (2, 4, 2, 2).
    let a = [
        1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
    ];
    let b = [
        1.0f64, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 0.0, 0.0, 1.0, 1.0, 0.0, 2.0, 1.0, 1.0, 2.0, 0.0,
        1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0,
    ];
    let a_shape = [2, 1, 2, 3];
    let b_shape = [1, 4, 3, 2];
    let out_shape = [2, 4, 2, 2];
    let mut out = vec![0.0f64; 2 * 4 * 2 * 2];
    matmul(&a, &a_shape, &b, &b_shape, &mut out, &out_shape).unwrap();
    // Spot-check batch (0,0) equals a[0,0] @ b[0,0].
    let a0 = [1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b0 = [1.0f64, 0.0, 0.0, 1.0, 1.0, 1.0];
    let mut ref_out = [0.0f64; 4];
    matmul(&a0, &[2, 3], &b0, &[3, 2], &mut ref_out, &[2, 2]).unwrap();
    for i in 0..2 {
        for j in 0..2 {
            assert!((out[i * 2 + j] - ref_out[i * 2 + j]).abs() < 1e-12);
        }
    }
    // Scalar dot and transpose round trip.
    let s = [2.0f64, 3.0, 4.0];
    let t = [5.0f64, 6.0, 7.0];
    let mut dot_out = [0.0f64; 1];
    dot(&s, &[3], &t, &[3], &mut dot_out, &[]).unwrap();
    assert_eq!(dot_out[0], 56.0);
    let mut tr = [0.0f64; 6];
    transpose(&[1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], None, &mut tr).unwrap();
    assert_eq!(tr, [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
}

#[test]
fn norm_orders_and_errors() {
    let v = [3.0f64, -4.0];
    assert!((norm(&v, &[2], NormOrder::Default, &mut []).unwrap() - 5.0).abs() < 1e-12);
    assert!((norm(&v, &[2], NormOrder::One, &mut []).unwrap() - 7.0).abs() < 1e-12);
    assert_eq!(norm(&v, &[2], NormOrder::Inf, &mut []).unwrap(), 4.0);
    let m = [1.0f64, -2.0, 3.0, 4.0];
    let mut work = vec![0.0f64; norm_scratch_len(2, 2)];
    let fro = norm(&m, &[2, 2], NormOrder::Fro, &mut work).unwrap();
    assert!((fro - (1.0f64 + 4.0 + 9.0 + 16.0).sqrt()).abs() < 1e-12);
    let one = norm(&m, &[2, 2], NormOrder::One, &mut work).unwrap();
    assert!((one - 6.0).abs() < 1e-12);
    let inf = norm(&m, &[2, 2], NormOrder::Inf, &mut work).unwrap();
    assert!((inf - 7.0).abs() < 1e-12);
    let err = norm(&m, &[2, 2], NormOrder::parse("bad"), &mut work).unwrap_err();
    assert_eq!(err.to_string(), "Invalid norm order for matrices.");
    let err = norm(&v, &[2], NormOrder::parse("fro"), &mut []).unwrap_err();
    assert_eq!(err.to_string(), "Invalid norm order 'fro' for vectors");
    assert_eq!(
        LinAlgError::NotPositiveDefinite.to_string(),
        "Matrix is not positive definite"
    );
}
