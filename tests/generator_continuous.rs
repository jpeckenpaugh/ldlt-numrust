//! NumPy 2.5.5 continuous-draw vectors for `Generator<PCG64>`.
//!
//! Data source: `tools/numpy_oracle/vectors/continuous.json` (schema version
//! 1), converted to exact IEEE-754 bit patterns in
//! `tests/support/continuous_vectors.rs`. Every included case also verifies
//! PCG64's final `has_uint32`/`uinteger` 32-bit cache fields.
//!
//! Tolerance policy (mirrors `crates/numrust-random/src/continuous.rs`):
//! * `random`, `uniform`, `bytes`, and scalar/fill wrappers that only shuffle
//!   raw bits are asserted bit-exactly (0 ULP).
//! * `standard_normal`, `standard_exponential`, `normal`, and `exponential`
//!   are allowed up to 4 ULP for values that traverse NumPy's platform-libm
//!   Ziggurat rejection/tail branches (`exp`/`log1p`/`expf`/`log1pf`).
//!   Values where the deterministic software math matches are still asserted
//!   equal via the same helper (a diff of 0 is exact).

use numrust::{Generator, ScaleError, UniformError, PCG64};

include!("support/continuous_vectors.rs");

const EXACT_F64: u64 = 0;
const EXACT_F32: u64 = 0;
const LIBM_ULP_F64: u64 = 4;
const LIBM_ULP_F32: u64 = 4;

fn diff_f64(expected_bits: u64, actual_bits: u64) -> Option<u64> {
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
    // Preserve signed-zero distinctions as exact mismatches.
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

fn diff_f32(expected_bits: u32, actual_bits: u32) -> Option<u64> {
    let expected = f32::from_bits(expected_bits);
    let actual = f32::from_bits(actual_bits);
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
    let ord = |bits: u32| -> i64 {
        if (bits >> 31) != 0 {
            -((bits & 0x7fff_ffff) as i64)
        } else {
            bits as i64
        }
    };
    Some(ord(expected_bits).abs_diff(ord(actual_bits)))
}

fn assert_f64_values(label: &str, expected: &[u64], actual: &[f64], max_ulp: u64) {
    assert_eq!(expected.len(), actual.len(), "{label}: length mismatch");
    for (i, (&exp, &act)) in expected.iter().zip(actual.iter()).enumerate() {
        let act_bits = act.to_bits();
        match diff_f64(exp, act_bits) {
            Some(ulp) if ulp <= max_ulp => {}
            Some(ulp) => panic!(
                "{label}[{i}]: expected 0x{exp:016X} ({:?}), got 0x{act_bits:016X} ({act:?}), diff {ulp} ULP > {max_ulp}",
                f64::from_bits(exp)
            ),
            None => panic!(
                "{label}[{i}]: expected 0x{exp:016X} ({:?}), got 0x{act_bits:016X} ({act:?})",
                f64::from_bits(exp)
            ),
        }
    }
}

fn assert_f32_values(label: &str, expected: &[u32], actual: &[f32], max_ulp: u64) {
    assert_eq!(expected.len(), actual.len(), "{label}: length mismatch");
    for (i, (&exp, &act)) in expected.iter().zip(actual.iter()).enumerate() {
        let act_bits = act.to_bits();
        match diff_f32(exp, act_bits) {
            Some(ulp) if ulp <= max_ulp => {}
            Some(ulp) => panic!(
                "{label}[{i}]: expected 0x{exp:08X} ({:?}), got 0x{act_bits:08X} ({act:?}), diff {ulp} ULP > {max_ulp}",
                f32::from_bits(exp)
            ),
            None => panic!(
                "{label}[{i}]: expected 0x{exp:08X} ({:?}), got 0x{act_bits:08X} ({act:?})",
                f32::from_bits(exp)
            ),
        }
    }
}

fn check_cache(gen: &Generator<PCG64>, label: &str, has_uint32: bool, uinteger: u32) {
    let bg = gen.bit_generator();
    assert_eq!(bg.has_uint32(), has_uint32, "{label}: has_uint32");
    assert_eq!(bg.uinteger(), uinteger, "{label}: uinteger");
}

fn state_snapshot(gen: &Generator<PCG64>) -> (u128, u128, bool, u32) {
    let bg = gen.bit_generator();
    (bg.state(), bg.inc(), bg.has_uint32(), bg.uinteger())
}

#[test]
fn random_vectors_are_exact_and_preserve_cache() {
    for case in RANDOM_F64_CASES {
        let mut gen = Generator::from_seed_u64(case.seed);
        if case.scalar {
            let value = gen.random_one();
            assert_f64_values(case.label, case.values, &[value], EXACT_F64);
        } else {
            let mut out = vec![0.0f64; case.values.len()];
            gen.random(&mut out);
            assert_f64_values(case.label, case.values, &out, EXACT_F64);
        }
        check_cache(&gen, case.label, case.has_uint32, case.uinteger);
    }
    for case in RANDOM_F32_CASES {
        let mut gen = Generator::from_seed_u64(case.seed);
        if case.scalar {
            let value = gen.random_f32_one();
            assert_f32_values(case.label, case.values, &[value], EXACT_F32);
        } else {
            let mut out = vec![0.0f32; case.values.len()];
            gen.random_f32(&mut out);
            assert_f32_values(case.label, case.values, &out, EXACT_F32);
        }
        check_cache(&gen, case.label, case.has_uint32, case.uinteger);
    }
}

#[test]
fn uniform_vectors_are_exact_and_preserve_cache() {
    for case in UNIFORM_F64_CASES {
        let low = f64::from_bits(case.low);
        let high = f64::from_bits(case.high);
        let mut gen = Generator::from_seed_u64(case.seed);
        if case.scalar {
            let value = gen
                .uniform_one(low, high)
                .unwrap_or_else(|err| panic!("{}: unexpected {err}", case.label));
            assert_f64_values(case.label, case.values, &[value], EXACT_F64);
        } else {
            let mut out = vec![0.0f64; case.values.len()];
            gen.uniform(low, high, &mut out)
                .unwrap_or_else(|err| panic!("{}: unexpected {err}", case.label));
            assert_f64_values(case.label, case.values, &out, EXACT_F64);
        }
        check_cache(&gen, case.label, case.has_uint32, case.uinteger);
    }
    for case in UNIFORM_F32_CASES {
        let low = f32::from_bits(case.low);
        let high = f32::from_bits(case.high);
        let mut gen = Generator::from_seed_u64(case.seed);
        let mut out = vec![0.0f32; case.values.len()];
        gen.uniform_f32(low, high, &mut out)
            .unwrap_or_else(|err| panic!("{}: unexpected {err}", case.label));
        assert_f32_values(case.label, case.values, &out, EXACT_F32);
        check_cache(&gen, case.label, case.has_uint32, case.uinteger);
    }
}

#[test]
fn standard_normal_and_exponential_vectors_preserve_cache() {
    for case in STANDARD_NORMAL_F64_CASES {
        let mut gen = Generator::from_seed_u64(case.seed);
        if case.scalar {
            let value = gen.standard_normal_one();
            assert_f64_values(case.label, case.values, &[value], LIBM_ULP_F64);
        } else {
            let mut out = vec![0.0f64; case.values.len()];
            gen.standard_normal(&mut out);
            assert_f64_values(case.label, case.values, &out, LIBM_ULP_F64);
        }
        check_cache(&gen, case.label, case.has_uint32, case.uinteger);
    }
    for case in STANDARD_NORMAL_F32_CASES {
        let mut gen = Generator::from_seed_u64(case.seed);
        if case.scalar {
            let value = gen.standard_normal_f32_one();
            assert_f32_values(case.label, case.values, &[value], LIBM_ULP_F32);
        } else {
            let mut out = vec![0.0f32; case.values.len()];
            gen.standard_normal_f32(&mut out);
            assert_f32_values(case.label, case.values, &out, LIBM_ULP_F32);
        }
        check_cache(&gen, case.label, case.has_uint32, case.uinteger);
    }
    for case in STANDARD_EXPONENTIAL_F64_CASES {
        let mut gen = Generator::from_seed_u64(case.seed);
        if case.scalar {
            let value = gen.standard_exponential_one();
            assert_f64_values(case.label, case.values, &[value], LIBM_ULP_F64);
        } else {
            let mut out = vec![0.0f64; case.values.len()];
            gen.standard_exponential(&mut out);
            assert_f64_values(case.label, case.values, &out, LIBM_ULP_F64);
        }
        check_cache(&gen, case.label, case.has_uint32, case.uinteger);
    }
    for case in STANDARD_EXPONENTIAL_F32_CASES {
        let mut gen = Generator::from_seed_u64(case.seed);
        if case.scalar {
            let value = gen.standard_exponential_f32_one();
            assert_f32_values(case.label, case.values, &[value], LIBM_ULP_F32);
        } else {
            let mut out = vec![0.0f32; case.values.len()];
            gen.standard_exponential_f32(&mut out);
            assert_f32_values(case.label, case.values, &out, LIBM_ULP_F32);
        }
        check_cache(&gen, case.label, case.has_uint32, case.uinteger);
    }
}

#[test]
fn normal_and_exponential_vectors_preserve_cache() {
    for case in NORMAL_F64_CASES {
        let loc = f64::from_bits(case.loc);
        let scale = f64::from_bits(case.scale);
        let mut gen = Generator::from_seed_u64(case.seed);
        if case.scalar {
            let value = gen
                .normal_one(loc, scale)
                .unwrap_or_else(|err| panic!("{}: unexpected {err}", case.label));
            assert_f64_values(case.label, case.values, &[value], LIBM_ULP_F64);
        } else {
            let mut out = vec![0.0f64; case.values.len()];
            gen.normal(loc, scale, &mut out)
                .unwrap_or_else(|err| panic!("{}: unexpected {err}", case.label));
            assert_f64_values(case.label, case.values, &out, LIBM_ULP_F64);
        }
        check_cache(&gen, case.label, case.has_uint32, case.uinteger);
    }
    for case in NORMAL_F32_CASES {
        let loc = f32::from_bits(case.loc);
        let scale = f32::from_bits(case.scale);
        let mut gen = Generator::from_seed_u64(case.seed);
        let mut out = vec![0.0f32; case.values.len()];
        gen.normal_f32(loc, scale, &mut out)
            .unwrap_or_else(|err| panic!("{}: unexpected {err}", case.label));
        assert_f32_values(case.label, case.values, &out, LIBM_ULP_F32);
        check_cache(&gen, case.label, case.has_uint32, case.uinteger);
    }
    for case in EXPONENTIAL_F64_CASES {
        let scale = f64::from_bits(case.scale);
        let mut gen = Generator::from_seed_u64(case.seed);
        if case.scalar {
            let value = gen
                .exponential_one(scale)
                .unwrap_or_else(|err| panic!("{}: unexpected {err}", case.label));
            assert_f64_values(case.label, case.values, &[value], LIBM_ULP_F64);
        } else {
            let mut out = vec![0.0f64; case.values.len()];
            gen.exponential(scale, &mut out)
                .unwrap_or_else(|err| panic!("{}: unexpected {err}", case.label));
            assert_f64_values(case.label, case.values, &out, LIBM_ULP_F64);
        }
        check_cache(&gen, case.label, case.has_uint32, case.uinteger);
    }
    for case in EXPONENTIAL_F32_CASES {
        let scale = f32::from_bits(case.scale);
        let mut gen = Generator::from_seed_u64(case.seed);
        let mut out = vec![0.0f32; case.values.len()];
        gen.exponential_f32(scale, &mut out)
            .unwrap_or_else(|err| panic!("{}: unexpected {err}", case.label));
        assert_f32_values(case.label, case.values, &out, LIBM_ULP_F32);
        check_cache(&gen, case.label, case.has_uint32, case.uinteger);
    }
}

#[test]
fn bytes_vectors_match_exactly_including_empty_slice_cache() {
    for case in BYTES_CASES {
        let mut gen = Generator::from_seed_u64(case.seed);
        let mut out = vec![0u8; case.bytes.len()];
        gen.bytes(&mut out);
        assert_eq!(out, case.bytes, "{}: bytes mismatch", case.label);
        check_cache(&gen, case.label, case.has_uint32, case.uinteger);
    }
    for case in BYTES_SEQUENTIAL_CASES {
        let mut gen = Generator::from_seed_u64(case.seed);
        for (i, call) in case.calls.iter().enumerate() {
            let mut out = vec![0u8; call.bytes.len()];
            gen.bytes(&mut out);
            assert_eq!(out, call.bytes, "{} call {i}: bytes mismatch", case.label);
            check_cache(&gen, case.label, call.has_uint32, call.uinteger);
        }
    }
}

#[test]
fn split_sequence_vectors_preserve_stream_and_cache_boundaries() {
    for case in SPLIT_SEQ_F64_CASES {
        let max_ulp = if case.method.starts_with("standard_") {
            LIBM_ULP_F64
        } else {
            EXACT_F64
        };
        let mut gen = Generator::from_seed_u64(case.seed);
        for (i, call) in case.calls.iter().enumerate() {
            let mut out = vec![0.0f64; call.values.len()];
            match case.method {
                "random" => gen.random(&mut out),
                "standard_normal" => gen.standard_normal(&mut out),
                "standard_exponential" => gen.standard_exponential(&mut out),
                other => panic!("{}: unknown method {other}", case.label),
            }
            let label = format!("{} call {i}", case.label);
            assert_f64_values(&label, call.values, &out, max_ulp);
            check_cache(&gen, &label, call.has_uint32, call.uinteger);
        }
    }
    for case in SPLIT_SEQ_F32_CASES {
        let max_ulp = if case.method.starts_with("standard_") {
            LIBM_ULP_F32
        } else {
            EXACT_F32
        };
        let mut gen = Generator::from_seed_u64(case.seed);
        for (i, call) in case.calls.iter().enumerate() {
            let mut out = vec![0.0f32; call.values.len()];
            match case.method {
                "random" => gen.random_f32(&mut out),
                "standard_normal" => gen.standard_normal_f32(&mut out),
                "standard_exponential" => gen.standard_exponential_f32(&mut out),
                other => panic!("{}: unknown method {other}", case.label),
            }
            let label = format!("{} call {i}", case.label);
            assert_f32_values(&label, call.values, &out, max_ulp);
            check_cache(&gen, &label, call.has_uint32, call.uinteger);
        }
    }
}

#[test]
fn uniform_error_contracts_match_numpy() {
    let cases: &[(f64, f64, UniformError)] = &[
        (2.0, 1.0, UniformError::ReversedRange),
        (0.0, -0.0, UniformError::ReversedRange),
        (f64::NAN, 1.0, UniformError::RangeOverflow),
        (0.0, f64::NAN, UniformError::RangeOverflow),
        (0.0, f64::INFINITY, UniformError::RangeOverflow),
        (f64::NEG_INFINITY, 1.0, UniformError::RangeOverflow),
        (f64::INFINITY, f64::INFINITY, UniformError::RangeOverflow),
        (-1.0e308, 1.0e308, UniformError::RangeOverflow),
    ];
    for &(low, high, expected) in cases {
        let mut gen = Generator::from_seed_u64(0);
        let before = state_snapshot(&gen);
        let mut out = [0.0f64; 3];
        assert_eq!(gen.uniform(low, high, &mut out), Err(expected));
        assert_eq!(state_snapshot(&gen), before, "fill error consumed RNG");
        assert_eq!(gen.uniform_one(low, high), Err(expected));
        assert_eq!(state_snapshot(&gen), before, "scalar error consumed RNG");

        // Float32 extension applies the same validation/error classes.
        let mut gen32 = Generator::from_seed_u64(0);
        let before32 = state_snapshot(&gen32);
        let low32 = low as f32;
        let high32 = high as f32;
        let mut out32 = [0.0f32; 3];
        let err32 = gen32.uniform_f32(low32, high32, &mut out32).unwrap_err();
        assert_eq!(err32, expected, "f32 uniform: low={low}, high={high}");
        assert_eq!(state_snapshot(&gen32), before32);
    }

    // low == high is valid, returns low, and still consumes one draw/element.
    let mut equal_gen = Generator::from_seed_u64(0);
    let mut equal_out = [0.0f64; 5];
    equal_gen.uniform(2.5, 2.5, &mut equal_out).unwrap();
    assert_eq!(equal_out, [2.5; 5]);
    let mut reference_gen = Generator::from_seed_u64(0);
    let mut reference_out = [0.0f64; 5];
    reference_gen.random(&mut reference_out);
    assert_eq!(state_snapshot(&equal_gen), state_snapshot(&reference_gen));

    // low == high == -0.0: low + +0.0 * u rounds to +0.0 (IEEE RN).
    let mut zero_gen = Generator::from_seed_u64(0);
    let value = zero_gen.uniform_one(-0.0, -0.0).unwrap();
    assert_eq!(value.to_bits(), 0.0f64.to_bits());

    // low = -0.0, high = 0.0: range is +0.0, returns +0.0.
    let mut signed_gen = Generator::from_seed_u64(0);
    let value = signed_gen.uniform_one(-0.0, 0.0).unwrap();
    assert_eq!(value.to_bits(), 0.0f64.to_bits());
}

#[test]
fn scale_error_contracts_match_numpy() {
    for &scale in &[-1.0f64, f64::NEG_INFINITY, -0.0f64] {
        let mut gen = Generator::from_seed_u64(0);
        let before = state_snapshot(&gen);
        let mut normal_out = [0.0f64; 2];
        let mut exp_out = [0.0f64; 2];
        assert_eq!(
            gen.normal(0.0, scale, &mut normal_out),
            Err(ScaleError::NegativeScale)
        );
        assert_eq!(state_snapshot(&gen), before);
        assert_eq!(gen.normal_one(0.0, scale), Err(ScaleError::NegativeScale));
        assert_eq!(state_snapshot(&gen), before);
        assert_eq!(
            gen.exponential(scale, &mut exp_out),
            Err(ScaleError::NegativeScale)
        );
        assert_eq!(state_snapshot(&gen), before);
        assert_eq!(gen.exponential_one(scale), Err(ScaleError::NegativeScale));
        assert_eq!(state_snapshot(&gen), before);

        let scale32 = scale as f32;
        let mut gen32 = Generator::from_seed_u64(0);
        let before32 = state_snapshot(&gen32);
        let mut n32 = [0.0f32; 2];
        let mut e32 = [0.0f32; 2];
        assert_eq!(
            gen32.normal_f32(0.0, scale32, &mut n32),
            Err(ScaleError::NegativeScale)
        );
        assert_eq!(
            gen32.exponential_f32(scale32, &mut e32),
            Err(ScaleError::NegativeScale)
        );
        assert_eq!(state_snapshot(&gen32), before32);
    }

    // NaN and +inf scale are accepted; NaN propagates and +inf*positive -> inf.
    let mut gen = Generator::from_seed_u64(0);
    let nan = gen.normal_one(0.0, f64::NAN).unwrap();
    assert!(nan.is_nan());
    let inf = gen.normal_one(0.0, f64::INFINITY).unwrap();
    assert!(inf.is_infinite());
    let nan_exp = gen.exponential_one(f64::NAN).unwrap();
    assert!(nan_exp.is_nan());
    let inf_exp = gen.exponential_one(f64::INFINITY).unwrap();
    assert!(inf_exp.is_infinite());

    // scale == 0 still consumes one standard draw per element.
    let mut normal_zero = Generator::from_seed_u64(0);
    let mut out = [0.0f64; 4];
    normal_zero.normal(3.0, 0.0, &mut out).unwrap();
    assert_eq!(out, [3.0; 4]);
    let mut normal_ref = Generator::from_seed_u64(0);
    let mut tmp = [0.0f64; 4];
    normal_ref.standard_normal(&mut tmp);
    assert_eq!(state_snapshot(&normal_zero), state_snapshot(&normal_ref));

    let mut exp_zero = Generator::from_seed_u64(0);
    exp_zero.exponential(0.0, &mut out).unwrap();
    assert_eq!(out, [0.0; 4]);
    let mut exp_ref = Generator::from_seed_u64(0);
    exp_ref.standard_exponential(&mut tmp);
    assert_eq!(state_snapshot(&exp_zero), state_snapshot(&exp_ref));
}

#[test]
fn bytes_consumption_and_scalar_fill_equivalence() {
    // bytes(0) consumes one next_u32, matching NumPy's truncating division.
    let mut bytes_gen = Generator::from_seed_u64(0);
    bytes_gen.bytes(&mut []);
    let mut manual_gen = Generator::from_seed_u64(0);
    let first = manual_gen.bit_generator_mut().next_u32();
    assert_eq!(first, 0xd9c2_825f);
    assert_eq!(state_snapshot(&bytes_gen), state_snapshot(&manual_gen));
    check_cache(&bytes_gen, "bytes(0)", true, 0xa30f_ebcf);

    // Positive length consumes ceil(length / 4) next_u32 draws.
    for length in [1usize, 3, 4, 5, 7, 8, 15, 16, 100] {
        let mut bytes_gen = Generator::from_seed_u64(0);
        let mut buf = vec![0u8; length];
        bytes_gen.bytes(&mut buf);
        let mut manual_gen = Generator::from_seed_u64(0);
        let mut expected = Vec::with_capacity(length);
        for _ in 0..((length - 1) / 4 + 1) {
            expected.extend_from_slice(&manual_gen.bit_generator_mut().next_u32().to_le_bytes());
        }
        expected.truncate(length);
        assert_eq!(buf, expected, "length {length}");
        assert_eq!(state_snapshot(&bytes_gen), state_snapshot(&manual_gen));
    }

    // Scalar helpers advance the stream identically to the slice fills.
    let mut a = Generator::from_seed_u64(42);
    let mut b = Generator::from_seed_u64(42);
    let r = a.random_one();
    let u = a.uniform_one(0.0, 1.0).unwrap();
    let n = a.normal_one(3.0, 2.5).unwrap();
    let e = a.exponential_one(2.5).unwrap();
    let mut buf = [0.0f64; 1];
    b.random(&mut buf);
    assert_eq!(r.to_bits(), buf[0].to_bits());
    b.uniform(0.0, 1.0, &mut buf).unwrap();
    assert_eq!(u.to_bits(), buf[0].to_bits());
    b.normal(3.0, 2.5, &mut buf).unwrap();
    assert_eq!(n.to_bits(), buf[0].to_bits());
    b.exponential(2.5, &mut buf).unwrap();
    assert_eq!(e.to_bits(), buf[0].to_bits());
    assert_eq!(state_snapshot(&a), state_snapshot(&b));
}
