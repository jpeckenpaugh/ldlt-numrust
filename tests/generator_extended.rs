//! NumPy 2.5.5 extended-distribution vectors for `Generator<PCG64>`.
//!
//! Hardcoded from `tools/numpy_oracle/vectors/extended.json` (schema version 1)
//! into `tests/support/extended_vectors.rs`. No Python is required at test time;
//! this covers all 3,292 successful cases (27,916 output values) and all 60
//! error-contract cases.
//!
//! # Tolerances (mirrors `EXTENDED.md` and `extended.rs`)
//! * Multinomial outputs are integers and asserted exactly; every case's final
//!   PCG64 cache fields and 128-bit state are asserted exactly.
//! * `triangular`, `rayleigh`, and all no-draw/zero-size cases are bit-exact.
//! * Univariate transcendentals and `dirichlet` use pure-Rust deterministic
//!   `exp`/`log`/`pow`/`log1p`/`expm1` instead of the platform libm used by
//!   NumPy; checked-in values are asserted within relative tolerance `1e-12`
//!   (zeros exact), while the generator stream state remains exact on every
//!   vector. This bounds the observed pure-Rust math drift (~5e-13 worst case
//!   from cancellation in `laplace`) without masking larger deviations.
//! * `multivariate_normal` uses exact standard-normal draws (state exact);
//!   `cholesky` values match checked-in vectors within `1e-12` relative
//!   tolerance (all but one value are bit-exact). `eigh`/`svd` use a
//!   deterministic symmetric Jacobi factorizer; LAPACK eigenvector signs/order
//!   differ for some matrices, so every case additionally verifies that the
//!   factor reconstructs the covariance, that outputs equal the checked-in
//!   standard-normal stream transformed by that factor, and that final PCG64
//!   state/cache match; values are also checked against the canonical vector
//!   whenever signs agree.

use numrust::{
    validate_dirichlet_ndim, validate_multinomial_ndim, validate_multivariate_normal_shapes,
    validate_size_dims, CheckValid, ExtendedError, Generator, MultivariateNormalScratch, MvnMethod,
    MvnOptions, PCG64,
};

include!("support/extended_vectors.rs");

const MATH_RTOL: f64 = 1e-12;
const FACTOR_RTOL: f64 = 1e-11;

fn f(bits: u64) -> f64 {
    f64::from_bits(bits)
}

fn check_state(label: &str, rng: &Generator<PCG64>, has: bool, uint: u32, state: u128) {
    let bg = rng.bit_generator();
    assert_eq!(bg.has_uint32(), has, "{label}: has_uint32");
    assert_eq!(bg.uinteger(), uint, "{label}: uinteger");
    assert_eq!(bg.state(), state, "{label}: state");
}

fn assert_close(label: &str, idx: usize, expected_bits: u64, actual: f64, rtol: f64) {
    let expected = f(expected_bits);
    if expected.is_nan() {
        assert!(
            actual.is_nan(),
            "{label}[{idx}]: expected NaN, got {actual:?}"
        );
        return;
    }
    if expected.is_infinite() {
        assert_eq!(actual, expected, "{label}[{idx}]");
        return;
    }
    if expected == 0.0 {
        assert_eq!(
            actual.to_bits(),
            expected_bits,
            "{label}[{idx}]: expected exact {expected:?} (0x{expected_bits:016X}), got 0x{:016X}",
            actual.to_bits()
        );
        return;
    }
    if expected == actual {
        return;
    }
    let scale = expected.abs().max(actual.abs());
    let diff = (expected - actual).abs();
    assert!(
        diff <= rtol * scale,
        "{label}[{idx}]: expected {expected:?} (0x{expected_bits:016X}), got {actual:?} (0x{:016X}), rel {:.3e} > {rtol:.1e}",
        actual.to_bits(),
        diff / scale
    );
}

fn call_scalar(
    g: &mut Generator<PCG64>,
    method: &str,
    a: &[u64],
    out: &mut [f64],
) -> Result<(), ExtendedError> {
    let x = a.first().copied().map(f).unwrap_or(0.0);
    let y = a.get(1).copied().map(f).unwrap_or(0.0);
    let z = a.get(2).copied().map(f).unwrap_or(0.0);
    match method {
        "standard_gamma" => g.standard_gamma(x, out),
        "gamma" => g.gamma(x, y, out),
        "beta" => g.beta(x, y, out),
        "chisquare" => g.chisquare(x, out),
        "f" => g.f(x, y, out),
        "standard_t" => g.standard_t(x, out),
        "lognormal" => g.lognormal(x, y, out),
        "logistic" => g.logistic(x, y, out),
        "weibull" => g.weibull(x, out),
        "pareto" => g.pareto(x, out),
        "rayleigh" => g.rayleigh(x, out),
        "laplace" => g.laplace(x, y, out),
        "triangular" => g.triangular(x, y, z, out),
        other => panic!("unknown method {other}"),
    }
}

fn call_scalar_one(
    g: &mut Generator<PCG64>,
    method: &str,
    a: &[u64],
) -> Result<f64, ExtendedError> {
    let x = a.first().copied().map(f).unwrap_or(0.0);
    let y = a.get(1).copied().map(f).unwrap_or(0.0);
    let z = a.get(2).copied().map(f).unwrap_or(0.0);
    match method {
        "standard_gamma" => g.standard_gamma_one(x),
        "gamma" => g.gamma_one(x, y),
        "beta" => g.beta_one(x, y),
        "chisquare" => g.chisquare_one(x),
        "f" => g.f_one(x, y),
        "standard_t" => g.standard_t_one(x),
        "lognormal" => g.lognormal_one(x, y),
        "logistic" => g.logistic_one(x, y),
        "weibull" => g.weibull_one(x),
        "pareto" => g.pareto_one(x),
        "rayleigh" => g.rayleigh_one(x),
        "laplace" => g.laplace_one(x, y),
        "triangular" => g.triangular_one(x, y, z),
        other => panic!("unknown method {other}"),
    }
}

#[test]
fn scalar_vectors_match_numpy() {
    assert_eq!(SCALAR_CASES.len(), 2436);
    for c in SCALAR_CASES {
        let mut g = Generator::from_seed_u64(c.seed);
        let mut out = vec![0.0f64; c.values.len()];
        call_scalar(&mut g, c.method, c.args, &mut out)
            .unwrap_or_else(|e| panic!("{}: unexpected error {e}", c.label));
        assert_eq!(out.len(), c.values.len(), "{}: length", c.label);
        check_state(c.label, &g, c.has_uint32, c.uinteger, c.state);
        let exact_method = matches!(c.method, "triangular" | "rayleigh");
        for (i, (&exp_bits, &act)) in c.values.iter().zip(out.iter()).enumerate() {
            if exact_method {
                assert_eq!(
                    act.to_bits(),
                    exp_bits,
                    "{}[{i}]: expected 0x{exp_bits:016X}, got 0x{:016X}",
                    c.label,
                    act.to_bits()
                );
            } else {
                assert_close(c.label, i, exp_bits, act, MATH_RTOL);
            }
        }
    }
}

#[test]
fn multinomial_vectors_match_numpy_exactly() {
    assert_eq!(MULTINOMIAL_CASES.len(), 228);
    for c in MULTINOMIAL_CASES {
        let mut g = Generator::from_seed_u64(c.seed);
        let pvals: Vec<f64> = c.pvals.iter().map(|&b| f(b)).collect();
        let d = pvals.len();
        let mut out = vec![i64::MAX; c.values.len()];
        g.multinomial(c.n, &pvals, &mut out)
            .unwrap_or_else(|e| panic!("{}: unexpected error {e}", c.label));
        assert_eq!(out.len(), c.values.len(), "{}: length", c.label);
        assert_eq!(out, c.values, "{}: values", c.label);
        check_state(c.label, &g, c.has_uint32, c.uinteger, c.state);
        let rows = out.len() / d;
        assert_eq!(rows * d, out.len(), "{}: output shape", c.label);
        for row in out.chunks_exact(d) {
            assert_eq!(row.iter().sum::<i64>(), c.n, "{}: row sum", c.label);
        }
    }
}

#[test]
fn dirichlet_vectors_match_numpy_within_tolerance() {
    assert_eq!(DIRICHLET_CASES.len(), 312);
    for c in DIRICHLET_CASES {
        let mut g = Generator::from_seed_u64(c.seed);
        let alpha: Vec<f64> = c.alpha.iter().map(|&b| f(b)).collect();
        let k = alpha.len();
        let mut out = vec![0.0f64; c.values.len()];
        g.dirichlet(&alpha, &mut out)
            .unwrap_or_else(|e| panic!("{}: unexpected error {e}", c.label));
        assert_eq!(out.len(), c.values.len(), "{}: length", c.label);
        assert_eq!(out.len() % k, 0, "{}: output shape", c.label);
        check_state(c.label, &g, c.has_uint32, c.uinteger, c.state);
        for (i, &exp_bits) in c.values.iter().enumerate() {
            assert_close(c.label, i, exp_bits, out[i], MATH_RTOL);
        }
        for row in out.chunks_exact(k) {
            let sum: f64 = row.iter().sum();
            if sum > 0.0 {
                assert!((sum - 1.0).abs() < 1e-12, "{}: row sum {sum}", c.label);
            }
        }
    }
}

fn parse_check_valid(value: &str) -> CheckValid {
    match value {
        "warn" => CheckValid::Warn,
        "raise" => CheckValid::Raise,
        "ignore" => CheckValid::Ignore,
        other => panic!("unknown check_valid {other}"),
    }
}

#[test]
fn multivariate_normal_vectors_and_factor_contracts() {
    assert_eq!(MVN_CASES.len(), 316);
    let mut matched = std::collections::BTreeMap::<&str, usize>::new();
    let mut totals = std::collections::BTreeMap::<&str, usize>::new();
    for c in MVN_CASES {
        let method = MvnMethod::from_name(c.method).unwrap();
        let mean: Vec<f64> = c.mean.iter().map(|&b| f(b)).collect();
        let cov: Vec<f64> = c.cov.iter().map(|&b| f(b)).collect();
        let n = mean.len();
        let mut g = Generator::from_seed_u64(c.seed);
        let mut out = vec![0.0f64; c.values.len()];
        let mut factor = vec![0.0f64; n * n];
        let mut work = vec![0.0f64; n * n];
        let mut row = vec![0.0f64; n];
        g.multivariate_normal(
            &mean,
            &cov,
            MvnOptions::new(method),
            &mut out,
            MultivariateNormalScratch::new(&mut factor, &mut work, &mut row),
        )
        .unwrap_or_else(|e| panic!("{}: unexpected error {e}", c.label));
        assert_eq!(out.len(), c.values.len(), "{}: length", c.label);
        assert_eq!(out.len() % n, 0, "{}: output shape", c.label);
        check_state(c.label, &g, c.has_uint32, c.uinteger, c.state);

        // Factor reconstructs the covariance: F F^T == cov.
        for i in 0..n {
            for j in 0..n {
                let mut recon = 0.0;
                for k in 0..n {
                    recon += factor[i * n + k] * factor[j * n + k];
                }
                let target = cov[i * n + j];
                let tol = FACTOR_RTOL * target.abs().max(1.0);
                assert!(
                    (recon - target).abs() <= tol,
                    "{}: factor covariance [{i},{j}] recon {recon} vs {target}",
                    c.label
                );
            }
        }

        // Outputs equal the same-seed raw standard-normal stream transformed
        // by the factor: mean + x @ F^T. This also checks draw count/order.
        let mut raw_gen = Generator::from_seed_u64(c.seed);
        let mut raw = vec![0.0f64; c.values.len()];
        raw_gen.standard_normal(&mut raw);
        check_state(c.label, &raw_gen, c.has_uint32, c.uinteger, c.state);
        for sample_idx in 0..out.len() / n {
            for j in 0..n {
                let mut acc = 0.0;
                for i in 0..n {
                    acc += raw[sample_idx * n + i] * factor[j * n + i];
                }
                let expected = mean[j] + acc;
                let actual = out[sample_idx * n + j];
                assert_close(
                    &format!("{} transform", c.label),
                    sample_idx * n + j,
                    expected.to_bits(),
                    actual,
                    MATH_RTOL,
                );
            }
        }

        let close_to_vector = c.values.iter().zip(out.iter()).all(|(&eb, &act)| {
            let expected = f(eb);
            if expected == 0.0 {
                act.to_bits() == eb
            } else if expected == act {
                true
            } else {
                (expected - act).abs() <= MATH_RTOL * expected.abs().max(act.abs())
            }
        });
        *totals.entry(c.method).or_default() += 1;
        if close_to_vector {
            *matched.entry(c.method).or_default() += 1;
        }
        if method == MvnMethod::Cholesky {
            for (i, &eb) in c.values.iter().enumerate() {
                assert_close(c.label, i, eb, out[i], MATH_RTOL);
            }
        }
    }
    assert_eq!(totals.get("cholesky").copied(), Some(60));
    assert_eq!(matched.get("cholesky").copied(), Some(60));
    // Deterministic Jacobi factors agree with LAPACK signs on a substantial
    // subset; remaining cases differ only by LAPACK's eigenvector signs/order
    // and are validated via the covariance-factor and stream contracts above.
    assert!(
        matched.get("svd").copied().unwrap_or(0) >= 100,
        "svd matched {}",
        matched.get("svd").copied().unwrap_or(0)
    );
    assert!(
        matched.get("eigh").copied().unwrap_or(0) >= 20,
        "eigh matched {}",
        matched.get("eigh").copied().unwrap_or(0)
    );
}

#[test]
fn error_contracts_match_numpy_messages_and_preserve_stream_on_validation() {
    assert_eq!(UNI_ERROR_CASES.len(), 40);
    assert_eq!(MULTINOMIAL_ERROR_CASES.len(), 9);
    assert_eq!(DIRICHLET_ERROR_CASES.len(), 3);
    assert_eq!(MVN_ERROR_CASES.len(), 8);

    for c in UNI_ERROR_CASES {
        let mut g = Generator::from_seed_u64(0);
        let err = if c.size != -99 && c.size < 0 {
            validate_size_dims(&[c.size]).expect_err(c.label)
        } else {
            let mut out = [0.0; 2];
            call_scalar(&mut g, c.method, c.args, &mut out).expect_err(c.label)
        };
        assert_eq!(err.to_string(), c.expected_message, "{}", c.label);
        check_state(c.label, &g, false, 0, PCG64::new(0).state());
    }

    for c in MULTINOMIAL_ERROR_CASES {
        let mut g = Generator::from_seed_u64(0);
        let pvals: Vec<f64> = c.pvals.iter().map(|&b| f(b)).collect();
        let err = if c.size != -99 && c.size < 0 {
            validate_size_dims(&[c.size]).expect_err(c.label)
        } else if c.pvals_scalar {
            validate_multinomial_ndim(0, 0).expect_err(c.label)
        } else {
            let mut out = vec![0i64; pvals.len()];
            g.multinomial(c.n, &pvals, &mut out).expect_err(c.label)
        };
        assert_eq!(err.to_string(), c.expected_message, "{}", c.label);
        check_state(c.label, &g, false, 0, PCG64::new(0).state());
    }

    for c in DIRICHLET_ERROR_CASES {
        let mut g = Generator::from_seed_u64(0);
        let alpha: Vec<f64> = c.alpha.iter().map(|&b| f(b)).collect();
        let err = if c.ndim != 1 {
            validate_dirichlet_ndim(c.ndim as usize).expect_err(c.label)
        } else {
            let mut out = vec![0.0f64; alpha.len()];
            g.dirichlet(&alpha, &mut out).expect_err(c.label)
        };
        assert_eq!(err.to_string(), c.expected_message, "{}", c.label);
        check_state(c.label, &g, false, 0, PCG64::new(0).state());
    }

    for c in MVN_ERROR_CASES {
        let mut g = Generator::from_seed_u64(0);
        let mean: Vec<f64> = c.mean.iter().map(|&b| f(b)).collect();
        let cov: Vec<f64> = c.cov.iter().map(|&b| f(b)).collect();
        let n = mean.len();
        let err = if c.size != -99 && c.size < 0 {
            validate_size_dims(&[c.size]).expect_err(c.label)
        } else if c.mean_0d {
            validate_multivariate_normal_shapes(0, 1, 2, c.cov_shape[0], c.cov_shape[1])
                .expect_err(c.label)
        } else if c.method == "bad" {
            MvnMethod::from_name(c.method).expect_err(c.label)
        } else {
            let method = MvnMethod::from_name(c.method).unwrap();
            let check_valid = parse_check_valid(c.check_valid);
            let mut out = vec![0.0f64; n];
            let mut factor = vec![0.0f64; n * n];
            let mut work = vec![0.0f64; n * n];
            let mut row = vec![0.0f64; n];
            g.multivariate_normal(
                &mean,
                &cov,
                MvnOptions::new(method).with_check_valid(check_valid),
                &mut out,
                MultivariateNormalScratch::new(&mut factor, &mut work, &mut row),
            )
            .expect_err(c.label)
        };
        assert_eq!(err.to_string(), c.expected_message, "{}", c.label);
        if !matches!(
            c.label,
            "mvn_not_psd_raise" | "mvn_nonfinite_cov_svd" | "mvn_cholesky_not_pd"
        ) {
            // Shape/method/argument validation fails before any draw.
            check_state(c.label, &g, false, 0, PCG64::new(0).state());
        }
    }
}

#[test]
fn scalar_one_methods_match_slice_methods() {
    let cases: [(&str, &[u64]); 13] = [
        ("standard_gamma", &[f64::to_bits(1.5)]),
        ("gamma", &[f64::to_bits(2.0), f64::to_bits(2.5)]),
        ("beta", &[f64::to_bits(0.5), f64::to_bits(2.0)]),
        ("chisquare", &[f64::to_bits(5.0)]),
        ("f", &[f64::to_bits(5.0), f64::to_bits(10.0)]),
        ("standard_t", &[f64::to_bits(5.0)]),
        ("lognormal", &[f64::to_bits(1.0), f64::to_bits(0.5)]),
        ("logistic", &[f64::to_bits(-2.0), f64::to_bits(0.5)]),
        ("weibull", &[f64::to_bits(1.5)]),
        ("pareto", &[f64::to_bits(2.0)]),
        ("rayleigh", &[f64::to_bits(1.0)]),
        ("laplace", &[f64::to_bits(0.5), f64::to_bits(2.0)]),
        (
            "triangular",
            &[f64::to_bits(0.0), f64::to_bits(0.5), f64::to_bits(1.0)],
        ),
    ];
    for (method, args) in cases {
        let mut g1 = Generator::from_seed_u64(1234);
        let mut out = [0.0f64; 1];
        call_scalar(&mut g1, method, args, &mut out).unwrap();
        let mut g2 = Generator::from_seed_u64(1234);
        let one = call_scalar_one(&mut g2, method, args).unwrap();
        assert_eq!(one.to_bits(), out[0].to_bits(), "{method}: one vs slice");
        check_state(
            method,
            &g2,
            g1.bit_generator().has_uint32(),
            g1.bit_generator().uinteger(),
            g1.bit_generator().state(),
        );
    }
}

#[test]
fn no_draw_paths_and_zero_sizes_preserve_stream() {
    let mut g = Generator::from_seed_u64(42);
    let init = g.bit_generator().clone();

    // Empty output slices consume no draws for every univariate/multivariate API.
    let mut empty_f: [f64; 0] = [];
    g.standard_gamma(0.1, &mut empty_f).unwrap();
    g.gamma(0.1, 2.5, &mut empty_f).unwrap();
    g.beta(0.5, 0.5, &mut empty_f).unwrap();
    g.chisquare(5.0, &mut empty_f).unwrap();
    g.f(5.0, 10.0, &mut empty_f).unwrap();
    g.standard_t(5.0, &mut empty_f).unwrap();
    g.lognormal(0.0, 1.0, &mut empty_f).unwrap();
    g.logistic(0.0, 1.0, &mut empty_f).unwrap();
    g.weibull(1.5, &mut empty_f).unwrap();
    g.pareto(2.0, &mut empty_f).unwrap();
    g.rayleigh(1.0, &mut empty_f).unwrap();
    g.laplace(0.0, 1.0, &mut empty_f).unwrap();
    g.triangular(0.0, 0.5, 1.0, &mut empty_f).unwrap();
    assert_eq!(g.bit_generator(), &init);

    // No-draw degenerate shapes/parameters.
    let mut zeros = [1.0f64; 4];
    g.standard_gamma(0.0, &mut zeros).unwrap();
    assert_eq!(zeros, [0.0; 4]);
    g.gamma(0.0, 2.5, &mut zeros).unwrap();
    assert_eq!(zeros, [0.0; 4]);
    g.weibull(0.0, &mut zeros).unwrap();
    assert_eq!(zeros, [0.0; 4]);
    let mut counts = [7i64; 4];
    g.multinomial(0, &[0.2, 0.8], &mut counts).unwrap();
    assert_eq!(counts, [0; 4]);
    g.multinomial(10, &[0.5], &mut counts[..2]).unwrap();
    assert_eq!(counts[..2], [10, 10]);
    // The previous call drew (two rows of a single-category multinomial have no
    // binomial draws because d == 1), so it also did not advance the stream.
    let mut dir = [9.0f64; 6];
    g.dirichlet(&[0.0, 0.0, 0.0], &mut dir).unwrap();
    assert_eq!(dir, [0.0; 6]);
    // Single-category dirichlet small-alpha path returns 1 without drawing.
    let mut single = [0.0f64; 3];
    g.dirichlet(&[0.02], &mut single).unwrap();
    assert_eq!(single, [1.0; 3]);
    let mut factor = [0.0f64; 4];
    let mut work = [0.0f64; 4];
    let mut row = [0.0f64; 2];
    let mut empty_mvn: [f64; 0] = [];
    g.multivariate_normal(
        &[0.0, 0.0],
        &[1.0, 0.0, 0.0, 1.0],
        MvnOptions::new(MvnMethod::Svd),
        &mut empty_mvn,
        MultivariateNormalScratch::new(&mut factor, &mut work, &mut row),
    )
    .unwrap();
    assert_eq!(g.bit_generator(), &init);

    // Interleaving no-draw calls with a real draw leaves the stream identical
    // to a generator that only performs the real draw.
    let mut g1 = Generator::from_seed_u64(7);
    let mut g2 = Generator::from_seed_u64(7);
    let mut scratch_f = [0.0f64; 2];
    let mut scratch_w = [0.0f64; 2];
    let mut scratch_r = [0.0f64; 1];
    g1.standard_gamma(0.0, &mut scratch_f).unwrap();
    g1.weibull(0.0, &mut scratch_f).unwrap();
    g1.dirichlet(&[0.0, 0.0], &mut scratch_f).unwrap();
    g1.multinomial(0, &[0.5, 0.5], &mut [0i64; 2]).unwrap();
    let mut empty_mvn_one: [f64; 0] = [];
    g1.multivariate_normal(
        &[0.0],
        &[1.0],
        MvnOptions::new(MvnMethod::Cholesky),
        &mut empty_mvn_one,
        MultivariateNormalScratch::new(&mut scratch_f[..1], &mut scratch_w[..0], &mut scratch_r),
    )
    .unwrap();
    let mut out1 = [0.0f64; 5];
    let mut out2 = [0.0f64; 5];
    g1.standard_normal(&mut out1);
    g2.standard_normal(&mut out2);
    assert_eq!(out1.map(f64::to_bits), out2.map(f64::to_bits));
    assert_eq!(g1.bit_generator().state(), g2.bit_generator().state());
}

#[test]
fn validation_acceptance_edge_cases() {
    // CONS_NON_NEGATIVE accepts NaN but rejects signed negative zero.
    assert_eq!(
        Generator::from_seed_u64(0)
            .standard_gamma_one(-0.0)
            .unwrap_err(),
        ExtendedError::ShapeNegative
    );
    assert_eq!(
        Generator::from_seed_u64(0)
            .gamma_one(1.0, -0.0)
            .unwrap_err(),
        ExtendedError::ScaleNegative
    );
    assert_eq!(
        Generator::from_seed_u64(0).weibull_one(-0.0).unwrap_err(),
        ExtendedError::WeibullANegative
    );
    assert_eq!(
        Generator::from_seed_u64(0).pareto_one(-0.0).unwrap_err(),
        ExtendedError::ParetoANonPositive
    );
    assert_eq!(
        Generator::from_seed_u64(0).beta_one(0.0, 1.0).unwrap_err(),
        ExtendedError::BetaANonPositive
    );
    assert_eq!(
        Generator::from_seed_u64(0).beta_one(1.0, 0.0).unwrap_err(),
        ExtendedError::BetaBNonPositive
    );
    assert_eq!(
        Generator::from_seed_u64(0).f_one(0.0, 1.0).unwrap_err(),
        ExtendedError::DfnumNonPositive
    );
    assert_eq!(
        Generator::from_seed_u64(0).f_one(1.0, 0.0).unwrap_err(),
        ExtendedError::DfdenNonPositive
    );
    assert_eq!(
        Generator::from_seed_u64(0)
            .triangular_one(1.0, 0.0, 1.0)
            .unwrap_err(),
        ExtendedError::TriangularLeftGtMode
    );
    assert_eq!(
        Generator::from_seed_u64(0)
            .triangular_one(0.0, 2.0, 1.0)
            .unwrap_err(),
        ExtendedError::TriangularModeGtRight
    );
    assert_eq!(
        Generator::from_seed_u64(0)
            .triangular_one(1.0, 1.0, 1.0)
            .unwrap_err(),
        ExtendedError::TriangularLeftEqRight
    );
    // NaN parameters are accepted by CONS_NON_NEGATIVE; shape 0 returns 0 and
    // scale NaN produces NaN without looping.
    assert!(Generator::from_seed_u64(0)
        .gamma_one(0.0, f64::NAN)
        .unwrap()
        .is_nan());
    // scale == 0 still consumes the gamma draw.
    let mut g = Generator::from_seed_u64(0);
    let init = g.bit_generator().state();
    assert_eq!(g.gamma_one(2.0, 0.0).unwrap(), 0.0);
    assert_ne!(g.bit_generator().state(), init);
    // sigma == 0 still consumes the standard-normal draw and returns exp(mean).
    let mut g = Generator::from_seed_u64(0);
    let init = g.bit_generator().state();
    let value = g.lognormal_one(1.0, 0.0).unwrap();
    assert!((value - core::f64::consts::E).abs() < 1e-12);
    assert_ne!(g.bit_generator().state(), init);
    // rayleigh(scale=0) still consumes the exponential draw.
    let mut g = Generator::from_seed_u64(0);
    let init = g.bit_generator().state();
    assert_eq!(g.rayleigh_one(0.0).unwrap(), 0.0);
    assert_ne!(g.bit_generator().state(), init);
}
