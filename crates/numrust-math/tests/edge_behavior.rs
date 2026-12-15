//! Edge-case and API contract checks beyond the generated NumPy oracle suite.

use numrust_math::*;

fn ulp_f64(a: f64, b: f64) -> u64 {
    fn key(x: f64) -> u64 {
        let bits = x.to_bits();
        if bits & 0x8000_0000_0000_0000 != 0 {
            !bits
        } else {
            bits | 0x8000_0000_0000_0000
        }
    }
    key(a).abs_diff(key(b))
}

#[test]
fn huge_trig_arguments_match_reference() {
    // Reference values from Python's math.sin/cos (correctly rounded libm) on
    // the oracle platform; all arguments are above the Cody-Waite range and
    // exercise the binary 2/pi reduction path.
    let cases = [
        (1e16, 0x3fe8_f334_432e_bba5u64),
        (1e20, 0xbfe4_a5e6_05fd_6450),
        (1e100, 0xbfd8_5c5e_5b92_9359),
        (1e300, 0xbfea_2c16_b010_e385),
        (1.234_567_890_123_456_8e16, 0xbfe4_05bd_21ea_7604),
        (-1e300, 0x3fea_2c16_b010_e385),
    ];
    for (x, expected_bits) in cases {
        let expected = f64::from_bits(expected_bits);
        let actual = sin(x);
        assert!(
            ulp_f64(actual, expected) <= 4,
            "sin({x:e}): got {actual:e}, expected {expected:e}"
        );
    }
    // cos is even, sin/tan are odd.
    assert_eq!(sin(-1.25e300), -sin(1.25e300));
    assert_eq!(cos(-1.25e300), cos(1.25e300));
    assert_eq!(tan_f32(0.0), 0.0_f32);
}

#[test]
fn special_value_contracts() {
    assert_eq!(sqrt(-0.0).to_bits(), (-0.0_f64).to_bits());
    assert!(sqrt(-1.0).is_nan());
    assert!(sqrt(f64::NEG_INFINITY).is_nan());
    assert_eq!(log(0.0), f64::NEG_INFINITY);
    assert_eq!(log(-0.0), f64::NEG_INFINITY);
    assert!(log(-1.0).is_nan());
    assert_eq!(arctanh(1.0), f64::INFINITY);
    assert_eq!(arctanh(-1.0), f64::NEG_INFINITY);
    assert_eq!(reciprocal(0.0), f64::INFINITY);
    assert_eq!(reciprocal(-0.0), f64::NEG_INFINITY);
    assert_eq!(sign(-0.0).to_bits(), 0.0_f64.to_bits());
    assert_eq!(floor(-0.25), -1.0);
    assert_eq!(ceil(-0.25).to_bits(), (-0.0_f64).to_bits());
    assert_eq!(rint(-0.5).to_bits(), (-0.0_f64).to_bits());
    assert_eq!(rint(2.5), 2.0);
    assert_eq!(rint(3.5), 4.0);
    assert_eq!(maximum(-0.0, 0.0), 0.0);
    assert_eq!(minimum(-0.0, 0.0), -0.0);
    assert!(fmax(f64::NAN, 2.0) == 2.0);
    assert!(fmin(f64::NAN, 2.0) == 2.0);
    assert_eq!(copysign(1.0, -0.0), -1.0);
    assert_eq!(remainder(-0.0, 2.0), 0.0);
    assert_eq!(divmod(7.0, 3.0), (2.0, 1.0));
    assert_eq!(divmod(-1.0, 2.0), (-1.0, 1.0));
    assert_eq!(r#mod(-1.0, 2.0), 1.0);
    assert_eq!(mod_f32(-1.0, 2.0), 1.0);
    assert_eq!(power(0.0, 0.0), 1.0);
    assert_eq!(power(1.0, f64::NAN), 1.0);
    assert_eq!(power(-1.0, f64::INFINITY), 1.0);
    assert_eq!(hypot(f64::INFINITY, f64::NAN), f64::INFINITY);
    assert_eq!(arctan2(0.0, -0.0), core::f64::consts::PI);
    assert_eq!(arctan2(-0.0, 2.0).to_bits(), (-0.0_f64).to_bits());
    assert_eq!(logaddexp(f64::NEG_INFINITY, 2.0), 2.0);
    assert_eq!(logaddexp2(2.0, 2.0), 3.0);
    assert_eq!(deg2rad_f32(1.0), 0.017_453_292_f32);
}

#[test]
fn float_power_f32_returns_f64() {
    let v: f64 = float_power_f32(2.0, 3.0);
    assert_eq!(v, 8.0_f64);
    assert_eq!(v.to_bits(), 8.0_f64.to_bits());
}
