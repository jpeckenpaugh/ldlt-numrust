//! Shared helpers for the numrust-linalg oracle tests.
//!
//! Eval class: approximate. Tolerance constants mirror LINALG.md:
//! float64 rtol/atol = 1e-12; float32 rtol=1e-5, atol=1e-6; ill-conditioned
//! per-case tolerances are stored in the generated vector table.

#![allow(dead_code)]

use numrust_linalg::{Complex, Complex128, Complex64, LinAlgError, NormOrder};

#[path = "../data/linalg_vectors.rs"]
pub mod data;

pub use data::{Arr, AxesParam, Case, Data, ErrorCase, OrdParam, Params, CASES, ERROR_CASES};

pub const F64_RTOL: f64 = 1e-12;
pub const F64_ATOL: f64 = 1e-12;
pub const F32_RTOL: f32 = 1e-5;
pub const F32_ATOL: f32 = 1e-6;

pub fn arr_f64(a: &Arr) -> Vec<f64> {
    match a.data {
        Data::F64(bits) => bits.iter().map(|&x| f64::from_bits(x)).collect(),
        Data::F32(bits) => bits.iter().map(|&x| f32::from_bits(x) as f64).collect(),
        Data::I64(xs) => xs.iter().map(|&x| x as f64).collect(),
        Data::C128(_) | Data::C64(_) => panic!("complex data requested as f64"),
    }
}

pub fn arr_f32(a: &Arr) -> Vec<f32> {
    match a.data {
        Data::F32(bits) => bits.iter().map(|&x| f32::from_bits(x)).collect(),
        Data::F64(bits) => bits.iter().map(|&x| f64::from_bits(x) as f32).collect(),
        Data::I64(xs) => xs.iter().map(|&x| x as f32).collect(),
        Data::C128(_) | Data::C64(_) => panic!("complex data requested as f32"),
    }
}

pub fn arr_i64(a: &Arr) -> Vec<i64> {
    match a.data {
        Data::I64(xs) => xs.to_vec(),
        _ => panic!("non-integer data requested as i64"),
    }
}

pub fn arr_c128(a: &Arr) -> Vec<Complex128> {
    match a.data {
        Data::C128(pairs) => pairs
            .iter()
            .map(|&(re, im)| Complex::new(f64::from_bits(re), f64::from_bits(im)))
            .collect(),
        _ => panic!("non-complex128 data requested as c128"),
    }
}

pub fn arr_c64(a: &Arr) -> Vec<Complex64> {
    match a.data {
        Data::C64(pairs) => pairs
            .iter()
            .map(|&(re, im)| Complex::new(f32::from_bits(re), f32::from_bits(im)))
            .collect(),
        _ => panic!("non-complex64 data requested as c64"),
    }
}

pub fn is_f32(a: &Arr) -> bool {
    matches!(a.data, Data::F32(_))
}

pub fn is_int(a: &Arr) -> bool {
    matches!(a.data, Data::I64(_))
}

pub fn is_c64(a: &Arr) -> bool {
    matches!(a.data, Data::C64(_))
}

pub fn input<'a>(case: &'a Case, name: &str) -> &'a Arr {
    case.inputs
        .iter()
        .find(|(k, _)| *k == name)
        .map(|(_, v)| v)
        .unwrap_or_else(|| panic!("case {} missing input {name}", case.id))
}

pub fn output<'a>(case: &'a Case, name: &str) -> &'a Arr {
    case.outputs
        .iter()
        .find(|(k, _)| *k == name)
        .map(|(_, v)| v)
        .unwrap_or_else(|| panic!("case {} missing output {name}", case.id))
}

pub fn shape_len(shape: &[usize]) -> usize {
    shape.iter().product()
}

pub fn close_f64(actual: f64, expected: f64, rtol: f64, atol: f64) -> bool {
    if expected.is_nan() {
        return actual.is_nan();
    }
    if expected.is_infinite() {
        return actual == expected;
    }
    (actual - expected).abs() <= atol + rtol * expected.abs()
}

pub fn close_f32(actual: f32, expected: f32, rtol: f32, atol: f32) -> bool {
    if expected.is_nan() {
        return actual.is_nan();
    }
    if expected.is_infinite() {
        return actual == expected;
    }
    (actual - expected).abs() <= atol + rtol * expected.abs()
}

pub fn close_c128(actual: Complex128, expected: Complex128, rtol: f64, atol: f64) -> bool {
    let dr = actual.re - expected.re;
    let di = actual.im - expected.im;
    let diff = dr.hypot(di);
    let mag = expected.re.hypot(expected.im);
    diff <= atol + rtol * mag
}

pub fn close_c64(actual: Complex64, expected: Complex64, rtol: f32, atol: f32) -> bool {
    let dr = actual.re - expected.re;
    let di = actual.im - expected.im;
    let diff = dr.hypot(di);
    let mag = expected.re.hypot(expected.im);
    diff <= atol + rtol * mag
}

pub fn assert_f64_slice(
    case_id: &str,
    label: &str,
    actual: &[f64],
    expected: &[f64],
    rtol: f64,
    atol: f64,
) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{case_id} {label}: length mismatch"
    );
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            close_f64(a, e, rtol, atol),
            "{case_id} {label}[{i}]: got {a:?}, expected {e:?} (rtol={rtol}, atol={atol})"
        );
    }
}

pub fn assert_f32_slice(
    case_id: &str,
    label: &str,
    actual: &[f32],
    expected: &[f32],
    rtol: f32,
    atol: f32,
) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{case_id} {label}: length mismatch"
    );
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            close_f32(a, e, rtol, atol),
            "{case_id} {label}[{i}]: got {a:?}, expected {e:?} (rtol={rtol}, atol={atol})"
        );
    }
}

pub fn norm_order(params: &Params) -> NormOrder {
    match params.ord {
        OrdParam::Absent | OrdParam::Null => NormOrder::Default,
        OrdParam::Int(1) => NormOrder::One,
        OrdParam::Int(2) => NormOrder::Two,
        OrdParam::Int(-1) => NormOrder::NegOne,
        OrdParam::Int(-2) => NormOrder::NegTwo,
        OrdParam::Int(_) => NormOrder::Named(numrust_linalg::InlineStr::new("unsupported")),
        OrdParam::Str(s) => NormOrder::parse(s),
    }
}

pub fn error_message(result: Result<(), LinAlgError>) -> String {
    match result {
        Ok(()) => panic!("expected an error, operation succeeded"),
        Err(e) => e.to_string(),
    }
}
