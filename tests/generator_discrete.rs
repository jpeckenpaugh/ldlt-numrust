//! NumPy 2.5.5 discrete-distribution vectors for `Generator<PCG64>`.
//!
//! Data source: `tools/numpy_oracle/vectors/discrete.json` (schema version
//! 1), converted to Rust literals in `tests/support/discrete_vectors.rs`.
//! Every successful case verifies all output values, the final PCG64
//! `has_uint32`/`uinteger` cache fields, and the final 128-bit PCG64 state.
//! Sequential cases share one PCG64 across mixed distribution calls and check
//! the cache/state after each call. Scalar error cases check the exact
//! NumPy 2.5.5 message through `DiscreteError`'s `Display` implementation.
//!
//! Array-parameter error cases from the JSON file are not represented because
//! this Rust API takes scalar parameters and writes into a caller-provided
//! slice (there is no parameter broadcasting yet).

use numrust::{DiscreteError, Generator, PCG64};

include!("support/discrete_vectors.rs");

fn call_fill(
    rng: &mut Generator<PCG64>,
    method: &str,
    ints: [i64; 3],
    floats: [u64; 2],
    out: &mut [i64],
) -> Result<(), DiscreteError> {
    let [n, n2, n3] = ints;
    let f1 = f64::from_bits(floats[0]);
    let f2 = f64::from_bits(floats[1]);
    match method {
        "binomial" => rng.binomial(n, f1, out),
        "poisson" => rng.poisson(f1, out),
        "geometric" => rng.geometric(f1, out),
        "negative_binomial" => rng.negative_binomial(f1, f2, out),
        "hypergeometric" => rng.hypergeometric(n, n2, n3, out),
        "logseries" => rng.logseries(f1, out),
        other => panic!("unknown method {other}"),
    }
}

fn check_state(label: &str, rng: &Generator<PCG64>, has: bool, uinteger: u32, state: u128) {
    let bg = rng.bit_generator();
    assert_eq!(bg.has_uint32(), has, "{label}: has_uint32");
    assert_eq!(bg.uinteger(), uinteger, "{label}: uinteger");
    assert_eq!(bg.state(), state, "{label}: state");
}

#[test]
fn discrete_vectors_match_numpy() {
    assert_eq!(DISCRETE_CASES.len(), 1829);
    for case in DISCRETE_CASES {
        let mut rng = Generator::from_seed_u64(case.seed);
        let mut out = vec![0i64; case.values.len()];
        call_fill(
            &mut rng,
            case.method,
            [case.n, case.n2, case.n3],
            [case.f1_bits, case.f2_bits],
            &mut out,
        )
        .unwrap_or_else(|err| panic!("{}: unexpected error {err}", case.label));
        assert_eq!(out, case.values, "{}: values", case.label);
        check_state(case.label, &rng, case.has_uint32, case.uinteger, case.state);
    }
}

#[test]
fn sequential_vectors_match_numpy_and_preserve_cache() {
    assert_eq!(SEQUENTIAL_CASES.len(), 4);
    for seq in SEQUENTIAL_CASES {
        let mut rng = Generator::from_seed_u64(seq.seed);
        for call in seq.calls {
            let mut out = vec![0i64; call.values.len()];
            call_fill(
                &mut rng,
                call.method,
                [call.n, call.n2, call.n3],
                [call.f1_bits, call.f2_bits],
                &mut out,
            )
            .unwrap_or_else(|err| panic!("{}/{}: unexpected error {err}", seq.label, call.label));
            assert_eq!(out, call.values, "{}/{}: values", seq.label, call.label);
            check_state(call.label, &rng, call.has_uint32, call.uinteger, call.state);
        }
    }
}

#[test]
fn scalar_error_contracts_match_numpy_messages() {
    assert_eq!(ERROR_CASES.len(), 30);
    for case in ERROR_CASES {
        let mut rng = Generator::from_seed_u64(0);
        let mut out = [0i64; 2];
        let err = call_fill(
            &mut rng,
            case.method,
            [case.n, case.n2, case.n3],
            [case.f1_bits, case.f2_bits],
            &mut out,
        )
        .expect_err(case.label);
        assert_eq!(err.to_string(), case.expected_message, "{}", case.label);
        // Validation fails before any draw.
        let bg = rng.bit_generator();
        assert!(!bg.has_uint32(), "{}: cache untouched", case.label);
        assert_eq!(bg.uinteger(), 0, "{}: cache untouched", case.label);
        assert_eq!(
            bg.state(),
            PCG64::new(0).state(),
            "{}: state untouched",
            case.label
        );
    }
}

#[test]
fn scalar_one_methods_and_boundary_contracts() {
    let mut rng = Generator::from_seed_u64(42);
    assert_eq!(rng.binomial_one(0, 0.5).unwrap(), 0);
    assert_eq!(rng.poisson_one(0.0).unwrap(), 0);
    assert_eq!(rng.geometric_one(1.0).unwrap(), 1);
    assert_eq!(rng.hypergeometric_one(5, 5, 10).unwrap(), 5);
    assert_eq!(rng.logseries_one(0.0).unwrap(), 1);
    let negbin = rng.negative_binomial_one(1.0, 1.0).unwrap();
    assert_eq!(negbin, 0);

    // -0.0 is accepted wherever p >= 0 is valid (NumPy comparisons).
    let mut rng = Generator::from_seed_u64(0);
    assert_eq!(rng.binomial_one(5, -0.0).unwrap(), 0);
    assert_eq!(rng.logseries_one(-0.0).unwrap(), 1);

    assert_eq!(
        rng.binomial_one(-1, 2.0).unwrap_err(),
        DiscreteError::BinomialInvalidP
    );
    assert_eq!(
        rng.poisson_one(f64::INFINITY).unwrap_err(),
        DiscreteError::PoissonLamTooLarge
    );
    assert_eq!(
        rng.negative_binomial_one(f64::NAN, 0.5).unwrap_err(),
        DiscreteError::NegativeBinomialNanN
    );
    assert_eq!(
        rng.negative_binomial_one(0.0, 0.5).unwrap_err(),
        DiscreteError::NegativeBinomialNonPositiveN
    );
    assert_eq!(
        rng.hypergeometric_one(5, 5, -1).unwrap_err(),
        DiscreteError::HypergeometricNegativeNsample
    );
}
