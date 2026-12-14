//! NumPy 2.5.5 legacy `RandomState` oracle vectors.
//!
//! Hardcoded from `tools/numpy_oracle/vectors/legacy.json` (schema version 1)
//! in `tests/support/legacy_vectors.rs`. No Python/NumPy is needed at test
//! time.
//!
//! Exactness policy (mirrors `crates/numrust-random/src/legacy.rs`):
//! * MT19937 seeding/state transitions, full 624-word keys, `pos`,
//!   `has_gauss`, `randint` outputs, `permutation`/`shuffle` permutations,
//!   `bytes`, `poisson` integer outputs, and `random`/`random_sample`/`rand`
//!   float bits are asserted exactly.
//! * `normal`/`standard_normal`/`gamma` values and cached Gaussian values
//!   traverse `log`/`pow`/`sqrt`; values are allowed up to 18 ULP against the
//!   macOS arm64 NumPy 2.5.5 oracle because this crate substitutes pure-Rust
//!   `no_std` math for platform libm. Draw consumption and cache state remain
//!   exact and are asserted separately.

use numrust::{
    BitGenerator, IntegerError, LegacyChoiceOptions, LegacyError, LegacyRandomState,
    LegacySeedError, LegacyState, RandomState, ScaleError, StateError, MT19937,
};

include!("support/legacy_vectors.rs");

const LIBM_ULP_F64: u64 = 18;

fn ulp_diff(expected_bits: u64, actual_bits: u64) -> Option<u64> {
    let expected = f64::from_bits(expected_bits);
    let actual = f64::from_bits(actual_bits);
    if expected.is_nan() || actual.is_nan() {
        return if expected.is_nan() && actual.is_nan() {
            Some(0)
        } else {
            None
        };
    }
    if expected_bits == actual_bits {
        return Some(0);
    }
    if expected == 0.0 || actual == 0.0 {
        return None;
    }
    if expected.is_infinite() || actual.is_infinite() {
        return None;
    }
    let ord = |bits: u64| -> i128 {
        if (bits >> 63) != 0 {
            -((bits & 0x7fff_ffff_ffff_ffff) as i128)
        } else {
            bits as i128
        }
    };
    Some(ord(expected_bits).abs_diff(ord(actual_bits)) as u64)
}

fn assert_f64_bits(label: &str, expected_bits: u64, actual: f64, max_ulp: u64) {
    let actual_bits = actual.to_bits();
    match ulp_diff(expected_bits, actual_bits) {
        Some(ulp) if ulp <= max_ulp => {}
        Some(ulp) => panic!(
            "{label}: expected 0x{expected_bits:016X} ({:?}), got 0x{actual_bits:016X} ({actual:?}), diff {ulp} ULP > {max_ulp}",
            f64::from_bits(expected_bits)
        ),
        None => panic!(
            "{label}: expected 0x{expected_bits:016X} ({:?}), got 0x{actual_bits:016X} ({actual:?})",
            f64::from_bits(expected_bits)
        ),
    }
}

fn assert_f64_values(label: &str, expected: &[u64], actual: &[f64], max_ulp: u64) {
    assert_eq!(expected.len(), actual.len(), "{label}: length");
    for (i, (&exp, &act)) in expected.iter().zip(actual.iter()).enumerate() {
        assert_f64_bits(&format!("{label}[{i}]"), exp, act, max_ulp);
    }
}

fn assert_compact_state(label: &str, rng: &RandomState, expected: CompactState) {
    assert_eq!(rng.pos(), expected.pos, "{label}: pos");
    assert_eq!(rng.has_gauss(), expected.has_gauss, "{label}: has_gauss");
    let expected_cached = f64::from_bits(expected.cached_bits);
    if expected.has_gauss || expected.cached_bits != 0 {
        assert_f64_bits(
            &format!("{label}: cached_gaussian"),
            expected.cached_bits,
            rng.cached_gaussian(),
            LIBM_ULP_F64,
        );
    } else {
        assert_eq!(
            rng.cached_gaussian().to_bits(),
            0,
            "{label}: cached_gaussian reset to +0.0"
        );
        assert_eq!(
            expected_cached.to_bits(),
            0,
            "{label}: oracle cached_gaussian expected +0.0"
        );
    }
}

enum CallOutput {
    Integers(Vec<i64>),
    Floats(Vec<f64>),
    Bytes(Vec<u8>),
}

fn size_count(size: Option<usize>) -> usize {
    size.unwrap_or(1)
}

fn shape_count(shape: &[usize]) -> usize {
    shape.iter().product()
}

fn f64_from_bits(bits: u64) -> f64 {
    f64::from_bits(bits)
}

fn p_values(p: Option<&[u64]>) -> Option<Vec<f64>> {
    p.map(|bits| bits.iter().map(|&b| f64::from_bits(b)).collect())
}

fn apply_call(rng: &mut RandomState, spec: CallSpec) -> CallOutput {
    match spec {
        CallSpec::Randint {
            dtype,
            low,
            high,
            size,
        } => {
            let count = size_count(size);
            macro_rules! run {
                ($t:ty) => {{
                    let mut buf = vec![0 as $t; count];
                    rng.randint::<$t>(low, high, &mut buf)
                        .unwrap_or_else(|e| panic!("randint error: {e:?}"));
                    CallOutput::Integers(buf.into_iter().map(|v| v as i64).collect())
                }};
            }
            match dtype {
                LegacyDtype::I8 => run!(i8),
                LegacyDtype::I16 => run!(i16),
                LegacyDtype::I32 => run!(i32),
                LegacyDtype::I64 => run!(i64),
                LegacyDtype::U8 => run!(u8),
                LegacyDtype::U16 => run!(u16),
                LegacyDtype::U32 => run!(u32),
                LegacyDtype::U64 => run!(u64),
            }
        }
        CallSpec::Random { size } => {
            let mut out = vec![0.0; size_count(size)];
            rng.random(&mut out);
            CallOutput::Floats(out)
        }
        CallSpec::RandomSample { size } => {
            let mut out = vec![0.0; size_count(size)];
            rng.random_sample(&mut out);
            CallOutput::Floats(out)
        }
        CallSpec::Rand { shape } => {
            let count = match shape {
                None => 1,
                Some(s) => shape_count(s),
            };
            let mut out = vec![0.0; count];
            rng.rand(&mut out);
            CallOutput::Floats(out)
        }
        CallSpec::RandomIntegers { low, high, size } => {
            let mut out = vec![0i64; size_count(size)];
            rng.random_integers(low, high, &mut out).unwrap();
            CallOutput::Integers(out)
        }
        CallSpec::ChoiceScalar {
            population,
            replace,
            p,
            size,
        } => {
            let count = size_count(size);
            let p_vals = p_values(p);
            let pop = if population > 0 {
                population as usize
            } else {
                0
            };
            let mut out = vec![0usize; count];
            let mut indices = vec![0usize; count];
            let mut cdf = vec![0.0f64; pop];
            let mut tail = vec![0usize; pop.max(count)];
            let options = LegacyChoiceOptions {
                replace,
                probabilities: p_vals.as_deref(),
            };
            rng.choice_range(
                population,
                &size.map(|n| vec![n as i64]).unwrap_or_default(),
                options,
                &mut out,
                numrust::ChoiceScratch::new(&mut indices, &mut cdf, &mut tail),
            )
            .unwrap();
            CallOutput::Integers(out.into_iter().map(|v| v as i64).collect())
        }
        CallSpec::ChoiceArray {
            values,
            replace,
            p,
            size,
        } => {
            let count = size_count(size);
            let p_vals = p_values(p);
            let mut out = vec![0i64; count];
            let mut indices = vec![0usize; count];
            let mut cdf = vec![0.0f64; values.len()];
            let mut tail = vec![0usize; values.len().max(count)];
            let options = LegacyChoiceOptions {
                replace,
                probabilities: p_vals.as_deref(),
            };
            rng.choice_array_1d(
                values,
                &size.map(|n| vec![n as i64]).unwrap_or_default(),
                options,
                &mut out,
                numrust::ChoiceScratch::new(&mut indices, &mut cdf, &mut tail),
            )
            .unwrap();
            CallOutput::Integers(out)
        }
        CallSpec::PermutationRange { n } => {
            let len = if n < 0 { 0 } else { n as usize };
            let mut out = vec![0usize; len];
            rng.permutation_range(n, &mut out).unwrap();
            CallOutput::Integers(out.into_iter().map(|v| v as i64).collect())
        }
        CallSpec::PermutationArray1D { values } => {
            let mut out = vec![0i64; values.len()];
            rng.permutation(values, &mut out).unwrap();
            CallOutput::Integers(out)
        }
        CallSpec::PermutationArray2D { values, rows, cols } => {
            let mut out = vec![0i64; values.len()];
            rng.permutation_axis0(values, &[rows, cols], &mut out)
                .unwrap();
            CallOutput::Integers(out)
        }
        CallSpec::Shuffle { values, shape } => {
            let mut out = values.to_vec();
            rng.shuffle_axis0(&mut out, shape).unwrap();
            CallOutput::Integers(out)
        }
        CallSpec::Bytes { length } => {
            let mut out = vec![0u8; length];
            rng.bytes(&mut out);
            CallOutput::Bytes(out)
        }
        CallSpec::Normal {
            loc_bits,
            scale_bits,
            size,
        } => {
            let mut out = vec![0.0; size_count(size)];
            rng.normal(f64_from_bits(loc_bits), f64_from_bits(scale_bits), &mut out)
                .unwrap();
            CallOutput::Floats(out)
        }
        CallSpec::StandardNormal { size } => {
            let mut out = vec![0.0; size_count(size)];
            rng.standard_normal(&mut out);
            CallOutput::Floats(out)
        }
        CallSpec::Gamma {
            shape_bits,
            scale_bits,
            size,
        } => {
            let mut out = vec![0.0; size_count(size)];
            rng.gamma(
                f64_from_bits(shape_bits),
                f64_from_bits(scale_bits),
                &mut out,
            )
            .unwrap();
            CallOutput::Floats(out)
        }
        CallSpec::Poisson { lam_bits, size } => {
            let mut out = vec![0i64; size_count(size)];
            rng.poisson(f64_from_bits(lam_bits), &mut out).unwrap();
            CallOutput::Integers(out)
        }
    }
}

fn assert_expected(label: &str, spec: CallSpec, expected: Expected, actual: CallOutput) {
    match (expected, actual) {
        (Expected::Integers(exp), CallOutput::Integers(act)) => {
            assert_eq!(exp, act.as_slice(), "{label}: integers")
        }
        (Expected::Bytes(exp), CallOutput::Bytes(act)) => {
            assert_eq!(exp, act.as_slice(), "{label}: bytes")
        }
        (Expected::Floats(exp), CallOutput::Floats(act)) => {
            let max_ulp = match spec {
                CallSpec::Normal { .. }
                | CallSpec::StandardNormal { .. }
                | CallSpec::Gamma { .. } => LIBM_ULP_F64,
                _ => 0,
            };
            assert_f64_values(label, exp, &act, max_ulp);
        }
        _ => panic!("{label}: output kind mismatch"),
    }
}

fn spec_method_name(spec: CallSpec) -> &'static str {
    match spec {
        CallSpec::Randint { .. } => "randint",
        CallSpec::Random { .. } => "random",
        CallSpec::RandomSample { .. } => "random_sample",
        CallSpec::Rand { .. } => "rand",
        CallSpec::RandomIntegers { .. } => "random_integers",
        CallSpec::ChoiceScalar { .. } | CallSpec::ChoiceArray { .. } => "choice",
        CallSpec::PermutationRange { .. }
        | CallSpec::PermutationArray1D { .. }
        | CallSpec::PermutationArray2D { .. } => "permutation",
        CallSpec::Shuffle { .. } => "shuffle",
        CallSpec::Bytes { .. } => "bytes",
        CallSpec::Normal { .. } => "normal",
        CallSpec::StandardNormal { .. } => "standard_normal",
        CallSpec::Gamma { .. } => "gamma",
        CallSpec::Poisson { .. } => "poisson",
    }
}

#[test]
fn constructor_states_match_numpy() {
    assert_eq!(CONSTRUCTOR_CASES.len(), 4);
    for case in CONSTRUCTOR_CASES {
        let rng = RandomState::from_seed_u32(case.seed);
        let state = rng.state();
        assert_eq!(state.key, case.key, "{}: key", case.label);
        assert_eq!(state.pos, case.pos, "{}: pos", case.label);
        assert_eq!(state.has_gauss, case.has_gauss, "{}: has_gauss", case.label);
        assert_eq!(
            state.cached_gaussian.to_bits(),
            case.cached_bits,
            "{}: cached_gaussian",
            case.label
        );
        assert_eq!(rng.key(), &case.key, "{}: key accessor", case.label);
        assert_eq!(rng.key_u32(), &case.key, "{}: key_u32 accessor", case.label);
        assert_eq!(rng.pos(), case.pos, "{}: pos accessor", case.label);
        assert_eq!(
            rng.has_gauss(),
            case.has_gauss,
            "{}: has_gauss accessor",
            case.label
        );
    }
}

#[test]
fn constructor_errors_match_representable_contracts() {
    assert_eq!(CONSTRUCTOR_ERROR_CASES.len(), 7);
    for case in CONSTRUCTOR_ERROR_CASES {
        assert!(!case.seed_value_repr.is_empty());
        match case.kind {
            SeedErrorKind::IntBig => {
                let value: u64 = case.seed_value_repr.parse().unwrap();
                let err = RandomState::from_seed_u64(value).unwrap_err();
                assert_eq!(err, LegacySeedError::SeedOutOfRange, "{}", case.label);
                assert_eq!(err.to_string(), case.expected_message, "{}", case.label);
                assert_eq!(
                    RandomState::from_seed_u128(value as u128).unwrap_err(),
                    LegacySeedError::SeedOutOfRange
                );
                assert_eq!(
                    RandomState::from_seed_i64(value as i64).unwrap_err(),
                    LegacySeedError::SeedOutOfRange
                );
            }
            SeedErrorKind::NegativeInt => {
                let value: i64 = case.seed_value_repr.parse().unwrap();
                let err = RandomState::from_seed_i64(value).unwrap_err();
                assert_eq!(err, LegacySeedError::SeedOutOfRange, "{}", case.label);
                assert_eq!(err.to_string(), case.expected_message, "{}", case.label);
            }
            SeedErrorKind::EmptySequence => {
                let err = RandomState::from_seed_words(&[]).unwrap_err();
                assert_eq!(err, LegacySeedError::EmptySeed, "{}", case.label);
                assert_eq!(err.to_string(), case.expected_message, "{}", case.label);
                assert_eq!(
                    RandomState::from_seed_i64_words(&[]).unwrap_err(),
                    LegacySeedError::EmptySeed
                );
                assert_eq!(
                    RandomState::from_seed_u64_words(&[]).unwrap_err(),
                    LegacySeedError::EmptySeed
                );
            }
            // NumPy raises TypeError for these seed types; in Rust they are
            // rejected at compile time by the constructor signatures.
            SeedErrorKind::Float
            | SeedErrorKind::String
            | SeedErrorKind::Uint64NumpyArray
            | SeedErrorKind::SeedSequence => {
                assert!(!case.expected_message.is_empty());
            }
        }
    }
}

#[test]
fn method_vectors_match_numpy() {
    assert_eq!(METHOD_CASES.len(), 602);
    for case in METHOD_CASES {
        let mut rng = RandomState::from_seed_u32(case.seed);
        let actual = apply_call(&mut rng, case.spec);
        assert_expected(case.label, case.spec, case.expected, actual);
        assert_compact_state(case.label, &rng, case.final_state);
    }
}

#[test]
fn sequential_normal_cache_toggles() {
    assert_eq!(NORMAL_CACHE_SEQS.len(), 2);
    for seq in NORMAL_CACHE_SEQS {
        let mut rng = RandomState::from_seed_u32(seq.seed);
        for (i, call) in seq.calls.iter().enumerate() {
            let value = rng.normal_one(0.0, 1.0).unwrap();
            assert_f64_bits(
                &format!("{}/{i}", seq.label),
                call.value_bits,
                value,
                LIBM_ULP_F64,
            );
            assert_compact_state(&format!("{}/{i}", seq.label), &rng, call.state);
        }
        assert_compact_state(seq.label, &rng, seq.final_state);
        // Odd number of calls leaves a cached Gaussian pending.
        assert!(rng.has_gauss());
        assert_ne!(rng.cached_gaussian(), 0.0);
    }
}

#[test]
fn sequential_mixed_calls_share_state() {
    assert_eq!(MIXED_SEQS.len(), 2);
    for seq in MIXED_SEQS {
        let mut rng = RandomState::from_seed_u32(seq.seed);
        for call in seq.calls {
            let actual = apply_call(&mut rng, call.spec);
            assert_expected(call.label, call.spec, call.expected, actual);
            assert_compact_state(call.label, &rng, call.final_state);
        }
        assert_compact_state(seq.label, &rng, seq.final_state);
    }
}

#[test]
fn full_key_state_snapshots_match_including_twist() {
    assert_eq!(STATE_SNAPSHOTS.len(), 11);
    for snap in STATE_SNAPSHOTS {
        let mut rng = RandomState::from_seed_u32(snap.seed);
        for call in snap.calls {
            assert_eq!(spec_method_name(call.spec), call.method);
            let _ = apply_call(&mut rng, call.spec);
        }
        let state = rng.state();
        assert_eq!(state.key, snap.final_key, "{}: full key", snap.label);
        assert_eq!(state.pos, snap.final_pos, "{}: pos", snap.label);
        assert_eq!(
            state.has_gauss, snap.final_has_gauss,
            "{}: has_gauss",
            snap.label
        );
        if snap.final_has_gauss {
            assert_f64_bits(
                &format!("{}: cached_gaussian", snap.label),
                snap.final_cached_bits,
                state.cached_gaussian,
                LIBM_ULP_F64,
            );
        } else {
            assert_eq!(state.cached_gaussian.to_bits(), 0, "{}", snap.label);
        }
        assert_eq!(rng.key(), &snap.final_key, "{}: key accessor", snap.label);
    }

    // Explicitly cover the 1000-double twist case: random consumes 2000
    // uint32 words, triggering MT19937 twist at pos 624 and again at 1248.
    let snap = STATE_SNAPSHOTS
        .iter()
        .find(|s| s.label == "seed42_after_random1000_twist")
        .unwrap();
    assert_eq!(snap.final_pos, 128);
    let mut rng = RandomState::from_seed_u32(42);
    let mut out = [0.0f64; 1000];
    rng.random(&mut out);
    assert_eq!(rng.key(), &snap.final_key);
    assert_eq!(rng.pos(), 128);
}

#[test]
fn seeding_variants_state_setters_and_errors() {
    let expect = RandomState::from_seed_u32(42).state();
    assert_eq!(LegacyRandomState::from_seed_u32(42).state(), expect);
    assert_eq!(RandomState::new(42).unwrap().state(), expect);
    assert_eq!(RandomState::new_u128(42).unwrap().state(), expect);
    assert_eq!(RandomState::from_seed_u64(42).unwrap().state(), expect);
    assert_eq!(RandomState::from_seed_u128(42).unwrap().state(), expect);
    assert_eq!(RandomState::from_seed_i64(42).unwrap().state(), expect);

    assert_eq!(
        RandomState::new(u32::MAX as u64 + 1).unwrap_err(),
        LegacySeedError::SeedOutOfRange
    );
    assert_eq!(
        RandomState::new_u128(u32::MAX as u128 + 1).unwrap_err(),
        LegacySeedError::SeedOutOfRange
    );
    assert_eq!(
        RandomState::from_seed_i64(-1).unwrap_err(),
        LegacySeedError::SeedOutOfRange
    );
    assert_eq!(
        RandomState::from_seed_i64_words(&[1, -1]).unwrap_err(),
        LegacySeedError::SeedOutOfRange
    );
    assert_eq!(
        RandomState::from_seed_u64_words(&[1, u32::MAX as u64 + 1]).unwrap_err(),
        LegacySeedError::SeedOutOfRange
    );

    let words = [1u32, 2, 3];
    let a = RandomState::from_seed_words(&words).unwrap();
    let b = RandomState::from_seed_array(&words).unwrap();
    let c = RandomState::from_seed_i64_words(&[1, 2, 3]).unwrap();
    let d = RandomState::from_seed_u64_words(&[1, 2, 3]).unwrap();
    assert_eq!(a.state(), b.state());
    assert_eq!(a.state(), c.state());
    assert_eq!(a.state(), d.state());
    assert_ne!(a.state().key, expect.key);
    assert_eq!(a.pos(), 624);
    // init_by_array sets the top bit of key[0] and matches NumPy's
    // mt19937_init_by_array word values for seed [1, 2, 3].
    assert_eq!(a.key()[0] & 0x8000_0000, 0x8000_0000);
    assert_eq!(
        &a.key()[..6],
        &[2147483648, 188977461, 1294596893, 2973183027, 3419002639, 115315456]
    );
    assert_eq!(
        &a.key()[310..314],
        &[4184327141, 81153851, 356246454, 2821471811]
    );
    assert_eq!(&a.key()[621..], &[3195312232, 2189402571, 2738794993]);
    // Seed sequences longer than 624 words are supported without allocating.
    let long = vec![7u32; 700];
    let long_rng = RandomState::from_seed_words(&long).unwrap();
    assert_eq!(long_rng.pos(), 624);

    // Reseeding resets the cached Gaussian and matches fresh state.
    let mut rng = RandomState::from_seed_u32(0);
    let _ = rng.normal_one(0.0, 1.0).unwrap();
    assert!(rng.has_gauss());
    rng.seed(42).unwrap();
    assert_eq!(rng.state(), expect);
    assert!(!rng.has_gauss());
    assert_eq!(rng.cached_gaussian().to_bits(), 0);
    rng.seed(0).unwrap();
    let _ = rng.normal_one(0.0, 1.0).unwrap();
    rng.seed_words(&words).unwrap();
    assert_eq!(rng.state(), a.state());
    rng.seed_u32(42);
    assert_eq!(rng.state(), expect);
    assert_eq!(
        rng.seed(u32::MAX as u64 + 1).unwrap_err(),
        LegacySeedError::SeedOutOfRange
    );
    assert_eq!(
        rng.seed_i64(-1).unwrap_err(),
        LegacySeedError::SeedOutOfRange
    );
    assert_eq!(
        rng.seed_u128(u32::MAX as u128 + 1).unwrap_err(),
        LegacySeedError::SeedOutOfRange
    );
    assert_eq!(rng.seed_words(&[]).unwrap_err(), LegacySeedError::EmptySeed);

    // State setters round-trip and validate pos.
    let mut copy = RandomState::from_seed_u32(1);
    let snap = RandomState::from_seed_u32(42).state();
    copy.set_state(snap).unwrap();
    assert_eq!(copy.state(), snap);
    let bad = LegacyState { pos: 625, ..snap };
    assert_eq!(
        copy.set_state(bad).unwrap_err(),
        StateError::Mt19937PositionOutOfRange(625)
    );
    assert_eq!(
        copy.state(),
        snap,
        "failed set_state leaves state unchanged"
    );
    assert_eq!(
        RandomState::from_state(snap.key, 625, false, 0.0).unwrap_err(),
        StateError::Mt19937PositionOutOfRange(625)
    );
    copy.set_pos(623).unwrap();
    assert_eq!(copy.pos(), 623);
    assert_eq!(
        copy.set_pos(625).unwrap_err(),
        StateError::Mt19937PositionOutOfRange(625)
    );
    let key = copy.key().to_owned();
    copy.set_gauss_cache(true, 1.25);
    assert!(copy.has_gauss());
    assert_eq!(copy.cached_gaussian(), 1.25);
    let mut replacement_key = key;
    replacement_key[0] ^= 1;
    copy.set_key(replacement_key);
    assert_eq!(copy.key(), &replacement_key);
    assert_eq!(copy.pos(), 623);

    // Raw BitGenerator access delegates to MT19937 with legacy next_double.
    let mut rs = RandomState::from_seed_u32(0);
    let mut mt = MT19937::from_state(*rs.key(), rs.pos()).unwrap();
    assert_eq!(rs.next_u32(), mt.next_u32());
    assert!(!BitGenerator::has_uint32(&rs));
    assert_eq!(BitGenerator::uinteger(&rs), 0);
    assert_eq!(rs.bit_generator().key(), mt.key());
}

#[test]
fn parameter_and_validation_error_contracts() {
    let mut rng = RandomState::from_seed_u32(0);
    let mut ints = [0i8; 2];
    assert_eq!(
        rng.randint::<i8>(-129, Some(0), &mut ints).unwrap_err(),
        IntegerError::LowOutOfBounds
    );
    assert_eq!(
        rng.randint::<i8>(0, Some(129), &mut ints).unwrap_err(),
        IntegerError::HighOutOfBounds
    );
    assert_eq!(
        rng.randint::<i8>(5, Some(5), &mut ints).unwrap_err(),
        IntegerError::EmptyRange
    );
    let mut uints = [0u8; 2];
    assert_eq!(
        rng.randint::<u8>(10, Some(10), &mut uints).unwrap_err(),
        IntegerError::EmptyRange
    );
    let mut ok = [0i8; 3];
    rng.randint::<i8>(0, Some(1), &mut ok).unwrap();
    assert!(ok.iter().all(|&v| v == 0));
    assert_eq!(rng.pos(), 624, "single-value range consumes no draws");
    let mut endpoint = [0i8; 4];
    rng.randint_endpoint::<i8>(0, Some(1), &mut endpoint, true)
        .unwrap();
    assert!(endpoint.iter().all(|&v| (0..=1).contains(&v)));

    let mut floats = [0.0f64; 2];
    let pos_before_validation = rng.pos();
    assert_eq!(
        rng.normal(0.0, -1.0, &mut floats).unwrap_err(),
        LegacyError::NegativeScale
    );
    assert_eq!(
        rng.normal(0.0, -0.0, &mut floats).unwrap_err(),
        LegacyError::NegativeScale
    );
    assert_eq!(LegacyError::NegativeScale.to_string(), "scale < 0");
    assert_eq!(
        rng.gamma(-1.0, 1.0, &mut floats).unwrap_err(),
        LegacyError::NegativeShape
    );
    assert_eq!(LegacyError::NegativeShape.to_string(), "shape < 0");
    assert_eq!(
        rng.gamma(1.0, -1.0, &mut floats).unwrap_err(),
        LegacyError::NegativeScale
    );
    assert_eq!(
        rng.pos(),
        pos_before_validation,
        "validation fails before drawing"
    );
    // NaN passes NumPy's non-negative signbit predicate; negative values
    // (including -0.0) are rejected before any draw as asserted above.
    let mut poisson_out = [0i64; 2];
    assert_eq!(
        rng.poisson(-1.0, &mut poisson_out).unwrap_err(),
        LegacyError::PoissonNegativeOrNanLam
    );
    assert_eq!(
        rng.poisson(f64::NAN, &mut poisson_out).unwrap_err(),
        LegacyError::PoissonNegativeOrNanLam
    );
    assert_eq!(
        rng.poisson(f64::INFINITY, &mut poisson_out).unwrap_err(),
        LegacyError::PoissonLamTooLarge
    );
    assert_eq!(rng.poisson_one(0.0).unwrap(), 0);
    assert_eq!(rng.poisson_one(-0.0).unwrap(), 0);

    let mut scratch_indices = [0usize; 2];
    let mut scratch_cdf = [0.0f64; 2];
    let mut scratch_tail = [0usize; 2];
    let mut choice_out = [0usize; 2];
    let set = |rng: &mut RandomState, out: &mut [usize]| {
        let mut idx = [0usize; 2];
        let mut cdf = [0.0f64; 2];
        let mut tail = [0usize; 2];
        rng.choice_range(
            5,
            &[2],
            LegacyChoiceOptions::default(),
            out,
            numrust::ChoiceScratch::new(&mut idx, &mut cdf, &mut tail),
        )
    };
    assert!(set(&mut rng, &mut choice_out).is_ok());
    let err = rng
        .choice_range(
            0,
            &[1],
            LegacyChoiceOptions::default(),
            &mut choice_out[..1],
            numrust::ChoiceScratch::new(&mut scratch_indices, &mut scratch_cdf, &mut scratch_tail),
        )
        .unwrap_err();
    assert_eq!(err, LegacyError::NonPositivePopulation);
    assert_eq!(
        err.to_string(),
        "a must be greater than 0 unless no samples are taken"
    );
    let p_bad = [0.1f64, 0.1];
    let mut idx = [0usize; 1];
    let mut cdf = [0.0f64; 2];
    let mut tail = [0usize; 2];
    let err = rng
        .choice_range(
            2,
            &[1],
            LegacyChoiceOptions {
                replace: true,
                probabilities: Some(&p_bad),
            },
            &mut choice_out[..1],
            numrust::ChoiceScratch::new(&mut idx, &mut cdf, &mut tail),
        )
        .unwrap_err();
    assert_eq!(err, LegacyError::ProbabilitiesSumNotOne);
    assert_eq!(err.to_string(), "probabilities do not sum to 1");
    let p_neg = [-0.1f64, 1.1];
    let err = rng
        .choice_range(
            2,
            &[1],
            LegacyChoiceOptions {
                replace: true,
                probabilities: Some(&p_neg),
            },
            &mut choice_out[..1],
            numrust::ChoiceScratch::new(&mut idx, &mut cdf, &mut tail),
        )
        .unwrap_err();
    assert_eq!(err, LegacyError::ProbabilitiesNegative);
    assert_eq!(err.to_string(), "probabilities are not non-negative");
    let p_nan = [f64::NAN, 1.0];
    let err = rng
        .choice_range(
            2,
            &[1],
            LegacyChoiceOptions {
                replace: true,
                probabilities: Some(&p_nan),
            },
            &mut choice_out[..1],
            numrust::ChoiceScratch::new(&mut idx, &mut cdf, &mut tail),
        )
        .unwrap_err();
    assert_eq!(err, LegacyError::ProbabilitiesContainNaN);
    assert_eq!(err.to_string(), "probabilities contain NaN");
    let p_len = [1.0f64];
    let err = rng
        .choice_range(
            2,
            &[1],
            LegacyChoiceOptions {
                replace: true,
                probabilities: Some(&p_len),
            },
            &mut choice_out[..1],
            numrust::ChoiceScratch::new(&mut idx, &mut cdf, &mut tail),
        )
        .unwrap_err();
    assert_eq!(err, LegacyError::PopulationProbabilityMismatch);
    assert_eq!(err.to_string(), "'a' and 'p' must have same size");
    let p_ok = [0.5f64, 0.5];
    let err = rng
        .choice_range(
            2,
            &[3],
            LegacyChoiceOptions {
                replace: false,
                probabilities: Some(&p_ok),
            },
            &mut choice_out[..2],
            numrust::ChoiceScratch::new(&mut idx, &mut cdf, &mut tail),
        )
        .unwrap_err();
    // out len is 2 while requested count is 3, so shape mismatch is caught
    // before sampling; use a 3-element output to reach the sample-size error.
    assert!(matches!(err, LegacyError::ShapeMismatch { .. }));
    let mut out3 = [0usize; 3];
    let err = rng
        .choice_range(
            2,
            &[3],
            LegacyChoiceOptions {
                replace: false,
                probabilities: Some(&p_ok),
            },
            &mut out3,
            numrust::ChoiceScratch::new(&mut idx, &mut cdf, &mut tail),
        )
        .unwrap_err();
    assert_eq!(err, LegacyError::SampleLargerThanPopulation);

    // Negative/zero-size shapes and zero-d arrays.
    let mut zero_out: [usize; 0] = [];
    let err = rng
        .choice_range(
            2,
            &[-1],
            LegacyChoiceOptions::default(),
            &mut zero_out,
            numrust::ChoiceScratch::new(&mut idx, &mut cdf, &mut tail),
        )
        .unwrap_err();
    assert_eq!(err, LegacyError::NegativeDimensions);
    let mut zero_i64: [i64; 10] = [0; 10];
    assert_eq!(
        rng.shuffle_axis0(&mut zero_i64, &[]).unwrap_err(),
        LegacyError::ZeroDimensional
    );
    let mut empty_perm: [i64; 0] = [];
    assert_eq!(
        rng.permutation_axis0(&[], &[], &mut empty_perm)
            .unwrap_err(),
        LegacyError::ZeroDimensional
    );
    let mut range_out = [0usize; 0];
    let pos_before_range = rng.pos();
    rng.permutation_range(-3, &mut range_out).unwrap();
    assert_eq!(rng.pos(), pos_before_range);

    // Alias/equivalence: random == random_sample and normal(0,1) == standard_normal.
    let mut a = RandomState::from_seed_u32(7);
    let mut b = RandomState::from_seed_u32(7);
    let mut x = [0.0f64; 5];
    let mut y = [0.0f64; 5];
    a.random(&mut x);
    b.random_sample(&mut y);
    assert_eq!(x.map(f64::to_bits), y.map(f64::to_bits));
    let mut n1 = RandomState::from_seed_u32(7);
    let mut n2 = RandomState::from_seed_u32(7);
    let mut g1 = [0.0f64; 4];
    let mut g2 = [0.0f64; 4];
    n1.normal(0.0, 1.0, &mut g1).unwrap();
    n2.standard_normal(&mut g2);
    for (v1, v2) in g1.iter().zip(g2.iter()) {
        assert_eq!(v1.to_bits(), v2.to_bits());
    }
    assert_eq!(n1.state().key, n2.state().key);
    assert_eq!(n1.has_gauss(), n2.has_gauss());

    // ScaleError and ChoiceScratch exports remain source-compatible and
    // distinct from LegacyError.
    let _ = ScaleError::NegativeScale.to_string();
}
