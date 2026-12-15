//! Replay of the pinned NumPy 2.5.5 FFT oracle (all 514 success cases and
//! all 40 error contracts) without Python at test time.

#[path = "support/fft_vectors_data.rs"]
mod data;

use data::{Array, ArrayData, AxesSpec, AxisSpec, Case, ErrorCase, Op};
use numrust_core::Complex128;
use numrust_fft::{
    fft, fft2, fftfreq, fftn, fftshift, ifft, ifft2, ifftn, ifftshift, irfft, rfft, rfftfreq,
    FftError, Norm,
};

fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

enum Decoded {
    Real(Vec<f64>),
    Complex(Vec<Complex128>),
}

fn decode(array: &Array) -> Decoded {
    assert_eq!(numel(array.shape), data_len(&array.data));
    match &array.data {
        ArrayData::Real(bits) => Decoded::Real(bits.iter().map(|&b| f64::from_bits(b)).collect()),
        ArrayData::Complex(pairs) => Decoded::Complex(
            pairs
                .iter()
                .map(|&(re, im)| Complex128::new(f64::from_bits(re), f64::from_bits(im)))
                .collect(),
        ),
    }
}

fn data_len(data: &ArrayData) -> usize {
    match data {
        ArrayData::Real(bits) => bits.len(),
        ArrayData::Complex(pairs) => pairs.len(),
    }
}

fn single_axis(params: &data::Params) -> Option<isize> {
    match params.axis {
        AxisSpec::Absent => Some(-1),
        AxisSpec::Null => None,
        AxisSpec::Value(value) => Some(value),
    }
}

fn axes_opt(spec: AxesSpec, storage: &mut [isize; 1]) -> Option<&[isize]> {
    match spec {
        AxesSpec::Absent | AxesSpec::Null => None,
        AxesSpec::Single(value) => {
            storage[0] = value;
            Some(&storage[..])
        }
        AxesSpec::Tuple(tuple) => Some(tuple),
    }
}

fn assert_close(got: f64, expected: f64, context: &str) {
    if got == expected {
        return;
    }
    let diff = (got - expected).abs();
    let limit = 1e-12 + 1e-12 * expected.abs();
    assert!(
        diff <= limit,
        "{context}: got {got:?}, expected {expected:?}, diff {diff:?} > {limit:?}"
    );
}

fn assert_complex_close(got: Complex128, expected: Complex128, context: &str) {
    assert_close(got.re, expected.re, &format!("{context} (real)"));
    assert_close(got.im, expected.im, &format!("{context} (imag)"));
}

fn expected_complex(array: &Array) -> Vec<Complex128> {
    match &array.data {
        ArrayData::Complex(pairs) => pairs
            .iter()
            .map(|&(re, im)| Complex128::new(f64::from_bits(re), f64::from_bits(im)))
            .collect(),
        ArrayData::Real(_) => panic!("expected complex output"),
    }
}

fn expected_real(array: &Array) -> Vec<f64> {
    match &array.data {
        ArrayData::Real(bits) => bits.iter().map(|&b| f64::from_bits(b)).collect(),
        ArrayData::Complex(_) => panic!("expected real output"),
    }
}

fn run_transform_single(case: &Case, inverse: bool, real_output: bool) -> Result<(), FftError> {
    let params = &case.params;
    let shape = case.input.as_ref().expect("input").shape;
    let decoded = decode(case.input.as_ref().unwrap());
    let axis = single_axis(params);
    let norm = params.norm.unwrap_or("backward");
    let out_len = numel(case.output.shape);
    let mut scratch = vec![Complex128::new(0.0, 0.0); 512];

    if real_output {
        let Decoded::Complex(input) = &decoded else {
            panic!("{}: expected complex input", case.id);
        };
        let mut out = vec![0.0f64; out_len];
        irfft(input, shape, params.n, axis, norm, &mut out, &mut scratch)?;
        for (i, &expected) in expected_real(&case.output).iter().enumerate() {
            assert_close(out[i], expected, &format!("{}[{i}]", case.id));
        }
        return Ok(());
    }

    let mut out = vec![Complex128::new(0.0, 0.0); out_len];
    match &decoded {
        Decoded::Real(input) => {
            if inverse {
                ifft(input, shape, params.n, axis, norm, &mut out, &mut scratch)?;
            } else {
                fft(input, shape, params.n, axis, norm, &mut out, &mut scratch)?;
            }
        }
        Decoded::Complex(input) => {
            if inverse {
                ifft(input, shape, params.n, axis, norm, &mut out, &mut scratch)?;
            } else {
                fft(input, shape, params.n, axis, norm, &mut out, &mut scratch)?;
            }
        }
    }
    for (i, &expected) in expected_complex(&case.output).iter().enumerate() {
        assert_complex_close(out[i], expected, &format!("{}[{i}]", case.id));
    }
    Ok(())
}

fn run_rfft(case: &Case) -> Result<(), FftError> {
    let params = &case.params;
    let shape = case.input.as_ref().expect("input").shape;
    let decoded = decode(case.input.as_ref().unwrap());
    let axis = single_axis(params);
    let norm = params.norm.unwrap_or("backward");
    let out_len = numel(case.output.shape);
    let mut out = vec![Complex128::new(0.0, 0.0); out_len];
    let mut scratch = vec![Complex128::new(0.0, 0.0); 512];
    let Decoded::Real(input) = &decoded else {
        panic!("{}: expected real input", case.id);
    };
    rfft(input, shape, params.n, axis, norm, &mut out, &mut scratch)?;
    for (i, &expected) in expected_complex(&case.output).iter().enumerate() {
        assert_complex_close(out[i], expected, &format!("{}[{i}]", case.id));
    }
    Ok(())
}

fn run_nd(case: &Case, inverse: bool, two_d: bool) -> Result<(), FftError> {
    let params = &case.params;
    let shape = case.input.as_ref().expect("input").shape;
    let decoded = decode(case.input.as_ref().unwrap());
    let mut axis_storage = [0isize; 1];
    let axes = axes_opt(params.axes, &mut axis_storage);
    let norm = params.norm.unwrap_or("backward");
    let out_len = numel(case.output.shape);
    let mut out = vec![Complex128::new(0.0, 0.0); out_len];
    let mut scratch = vec![Complex128::new(0.0, 0.0); 512];

    let result = match &decoded {
        Decoded::Real(input) => match (two_d, inverse) {
            (true, false) => fft2(input, shape, params.s, axes, norm, &mut out, &mut scratch),
            (true, true) => ifft2(input, shape, params.s, axes, norm, &mut out, &mut scratch),
            (false, false) => fftn(input, shape, params.s, axes, norm, &mut out, &mut scratch),
            (false, true) => ifftn(input, shape, params.s, axes, norm, &mut out, &mut scratch),
        },
        Decoded::Complex(input) => match (two_d, inverse) {
            (true, false) => fft2(input, shape, params.s, axes, norm, &mut out, &mut scratch),
            (true, true) => ifft2(input, shape, params.s, axes, norm, &mut out, &mut scratch),
            (false, false) => fftn(input, shape, params.s, axes, norm, &mut out, &mut scratch),
            (false, true) => ifftn(input, shape, params.s, axes, norm, &mut out, &mut scratch),
        },
    };
    result?;
    for (i, &expected) in expected_complex(&case.output).iter().enumerate() {
        assert_complex_close(out[i], expected, &format!("{}[{i}]", case.id));
    }
    Ok(())
}

fn run_shift(case: &Case, forward: bool) -> Result<(), FftError> {
    let params = &case.params;
    let shape = case.input.as_ref().expect("input").shape;
    let decoded = decode(case.input.as_ref().unwrap());
    let mut axis_storage = [0isize; 1];
    let axes = axes_opt(params.axes, &mut axis_storage);
    match (&decoded, &case.output.data) {
        (Decoded::Real(input), ArrayData::Real(expected)) => {
            let mut out = vec![0.0f64; input.len()];
            if forward {
                fftshift(input, shape, axes, &mut out)?;
            } else {
                ifftshift(input, shape, axes, &mut out)?;
            }
            assert_eq!(out.len(), expected.len());
            for (i, (&got, &want)) in out.iter().zip(expected.iter()).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    want,
                    "{}[{i}]: shift must preserve exact bits",
                    case.id
                );
            }
        }
        (Decoded::Complex(input), ArrayData::Complex(expected)) => {
            let mut out = vec![Complex128::new(0.0, 0.0); input.len()];
            if forward {
                fftshift(input, shape, axes, &mut out)?;
            } else {
                ifftshift(input, shape, axes, &mut out)?;
            }
            assert_eq!(out.len(), expected.len());
            for (i, (got, &(re, im))) in out.iter().zip(expected.iter()).enumerate() {
                assert_eq!(got.re.to_bits(), re, "{}[{i}] real bits", case.id);
                assert_eq!(got.im.to_bits(), im, "{}[{i}] imag bits", case.id);
            }
        }
        _ => panic!("{}: dtype mismatch", case.id),
    }
    Ok(())
}

fn run_freq(case: &Case, real_only: bool) -> Result<(), FftError> {
    let params = &case.params;
    let n = params.n.expect("n");
    let d = params.d.unwrap_or(1.0);
    let expected = expected_real(&case.output);
    let mut out = vec![0.0f64; expected.len()];
    if real_only {
        rfftfreq(n, d, &mut out)?;
    } else {
        fftfreq(n, d, &mut out)?;
    }
    for (i, (&got, &want)) in out.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{}[{i}]: frequency arithmetic must match NumPy bits exactly (got {got:?}, want {want:?})",
            case.id
        );
    }
    Ok(())
}

#[test]
fn oracle_success_cases() {
    let mut count = 0usize;
    for case in data::CASES {
        count += 1;
        let result = match case.op {
            Op::Fft => run_transform_single(case, false, false),
            Op::Ifft => run_transform_single(case, true, false),
            Op::Rfft => run_rfft(case),
            Op::Irfft => run_transform_single(case, true, true),
            Op::Fft2 => run_nd(case, false, true),
            Op::Ifft2 => run_nd(case, true, true),
            Op::Fftn => run_nd(case, false, false),
            Op::Ifftn => run_nd(case, true, false),
            Op::Fftshift => run_shift(case, true),
            Op::Ifftshift => run_shift(case, false),
            Op::Fftfreq => run_freq(case, false),
            Op::Rfftfreq => run_freq(case, true),
        };
        assert!(result.is_ok(), "{}: unexpected error {:?}", case.id, result);
    }
    assert_eq!(count, 514, "oracle success case count");
}

fn run_error(case: &ErrorCase) -> FftError {
    let params = &case.params;
    let norm = params.norm.unwrap_or("backward");
    let mut scratch = vec![Complex128::new(0.0, 0.0); 4096];
    let mut axis_storage = [0isize; 1];

    let decoded = case.input.as_ref().map(decode);
    let shape: &[usize] = case.input.as_ref().map_or(&[], |a| a.shape);

    match case.op {
        Op::Fft | Op::Ifft | Op::Rfft => {
            let axis = single_axis(params);
            let mut out = vec![Complex128::new(0.0, 0.0); 4096];
            let inverse = case.op == Op::Ifft;
            let result = match &decoded {
                Some(Decoded::Real(input)) => match case.op {
                    Op::Fft => fft(input, shape, params.n, axis, norm, &mut out, &mut scratch),
                    Op::Ifft => ifft(input, shape, params.n, axis, norm, &mut out, &mut scratch),
                    Op::Rfft => rfft(input, shape, params.n, axis, norm, &mut out, &mut scratch),
                    _ => unreachable!(),
                },
                Some(Decoded::Complex(input)) => match case.op {
                    Op::Fft => fft(input, shape, params.n, axis, norm, &mut out, &mut scratch),
                    Op::Ifft => ifft(input, shape, params.n, axis, norm, &mut out, &mut scratch),
                    Op::Rfft => rfft(input, shape, params.n, axis, norm, &mut out, &mut scratch),
                    _ => unreachable!(),
                },
                None => {
                    let _ = inverse;
                    panic!("{}: missing input", case.id)
                }
            };
            result.expect_err(case.id)
        }
        Op::Irfft => {
            let axis = single_axis(params);
            let mut out = vec![0.0f64; 4096];
            let Decoded::Complex(input) = decoded.as_ref().expect("input") else {
                panic!("{}: expected complex input", case.id);
            };
            irfft(input, shape, params.n, axis, norm, &mut out, &mut scratch).expect_err(case.id)
        }
        Op::Fft2 | Op::Ifft2 | Op::Fftn | Op::Ifftn => {
            let axes = axes_opt(params.axes, &mut axis_storage);
            let mut out = vec![Complex128::new(0.0, 0.0); 4096];
            let result = match &decoded {
                Some(Decoded::Real(input)) => match case.op {
                    Op::Fft2 => fft2(input, shape, params.s, axes, norm, &mut out, &mut scratch),
                    Op::Ifft2 => ifft2(input, shape, params.s, axes, norm, &mut out, &mut scratch),
                    Op::Fftn => fftn(input, shape, params.s, axes, norm, &mut out, &mut scratch),
                    Op::Ifftn => ifftn(input, shape, params.s, axes, norm, &mut out, &mut scratch),
                    _ => unreachable!(),
                },
                Some(Decoded::Complex(input)) => match case.op {
                    Op::Fft2 => fft2(input, shape, params.s, axes, norm, &mut out, &mut scratch),
                    Op::Ifft2 => ifft2(input, shape, params.s, axes, norm, &mut out, &mut scratch),
                    Op::Fftn => fftn(input, shape, params.s, axes, norm, &mut out, &mut scratch),
                    Op::Ifftn => ifftn(input, shape, params.s, axes, norm, &mut out, &mut scratch),
                    _ => unreachable!(),
                },
                None => panic!("{}: missing input", case.id),
            };
            result.expect_err(case.id)
        }
        Op::Fftshift | Op::Ifftshift => {
            let axes = axes_opt(params.axes, &mut axis_storage);
            let forward = case.op == Op::Fftshift;
            match decoded.as_ref().expect("input") {
                Decoded::Real(input) => {
                    let mut out = vec![0.0f64; 4096];
                    if forward {
                        fftshift(input, shape, axes, &mut out).expect_err(case.id)
                    } else {
                        ifftshift(input, shape, axes, &mut out).expect_err(case.id)
                    }
                }
                Decoded::Complex(input) => {
                    let mut out = vec![Complex128::new(0.0, 0.0); 4096];
                    if forward {
                        fftshift(input, shape, axes, &mut out).expect_err(case.id)
                    } else {
                        ifftshift(input, shape, axes, &mut out).expect_err(case.id)
                    }
                }
            }
        }
        Op::Fftfreq => {
            let n = params.n.expect("n");
            let d = params.d.unwrap_or(1.0);
            let mut out = vec![0.0f64; 4096];
            fftfreq(n, d, &mut out).expect_err(case.id)
        }
        Op::Rfftfreq => {
            let n = params.n.expect("n");
            let d = params.d.unwrap_or(1.0);
            let mut out = vec![0.0f64; 4096];
            rfftfreq(n, d, &mut out).expect_err(case.id)
        }
    }
}

#[test]
fn oracle_error_contracts() {
    let mut count = 0usize;
    for case in data::ERRORS {
        count += 1;
        let err = run_error(case);
        assert_eq!(
            err.kind().as_str(),
            case.error_kind,
            "{}: error kind mismatch (message {:?})",
            case.id,
            err.to_string()
        );
        assert_eq!(
            err.to_string(),
            case.error_message,
            "{}: error message mismatch",
            case.id
        );
    }
    assert_eq!(count, 40, "oracle error case count");
}

#[test]
fn exact_trivial_and_special_cases() {
    // Length-1 transforms are exact (no twiddle rounding).
    let mut scratch = [Complex128::new(0.0, 0.0); 8];
    let mut out = [Complex128::new(0.0, 0.0); 1];
    fft(
        &[-1.25f64],
        &[1],
        None,
        Some(-1),
        Norm::Backward,
        &mut out,
        &mut scratch,
    )
    .unwrap();
    assert_eq!(out[0], Complex128::new(-1.25, 0.0));
    ifft(
        &[Complex128::new(-1.25, 3.5)],
        &[1],
        None,
        Some(-1),
        Norm::Backward,
        &mut out,
        &mut scratch,
    )
    .unwrap();
    assert_eq!(out[0], Complex128::new(-1.25, 3.5));
    rfft(
        &[-1.25f64],
        &[1],
        None,
        Some(-1),
        Norm::Backward,
        &mut out,
        &mut scratch,
    )
    .unwrap();
    assert_eq!(out[0], Complex128::new(-1.25, 0.0));

    // Zero arrays are exact.
    let mut len8 = [Complex128::new(0.0, 0.0); 8];
    let mut scratch32 = [Complex128::new(0.0, 0.0); 32];
    fft(
        &[0.0f64; 8],
        &[8],
        None,
        Some(-1),
        Norm::Backward,
        &mut len8,
        &mut scratch32,
    )
    .unwrap();
    assert!(len8.iter().all(|&v| v == Complex128::new(0.0, 0.0)));

    // Length-8 constant input: only DC is nonzero, exactly.
    let ones = [1.0f64; 8];
    fft(
        &ones,
        &[8],
        None,
        Some(-1),
        Norm::Backward,
        &mut len8,
        &mut scratch32,
    )
    .unwrap();
    assert_eq!(len8[0], Complex128::new(8.0, 0.0));
    for value in &len8[1..] {
        assert_eq!(*value, Complex128::new(0.0, 0.0));
    }

    // Length-8 alternating +/-1: bins 4 is 8, others zero.
    let alternating = [1.0f64, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0];
    fft(
        &alternating,
        &[8],
        None,
        Some(-1),
        Norm::Backward,
        &mut len8,
        &mut scratch32,
    )
    .unwrap();
    assert_eq!(len8[4], Complex128::new(8.0, 0.0));
    for (i, value) in len8.iter().enumerate() {
        if i != 4 {
            assert_eq!(*value, Complex128::new(0.0, 0.0), "bin {i}");
        }
    }
}
