//! Additional invariants: f32 support, inverse roundtrips, validation, alloc.

use numrust_core::{Complex, Complex128, Complex64};
use numrust_fft::{fft, fft2, fftn, ifft, ifft2, ifftn, irfft, rfft, ErrorKind, Norm, NormParam};

fn assert_close_f64(a: f64, b: f64, tolerance: f64) {
    let diff = (a - b).abs();
    let limit = tolerance + tolerance * b.abs();
    assert!(diff <= limit, "got {a:?}, want {b:?}, diff {diff:?}");
}

#[test]
fn f64_inverse_roundtrip_all_lengths_and_norms() {
    let lengths = [1usize, 2, 3, 4, 5, 7, 8, 15, 16, 17, 32, 100];
    for &n in &lengths {
        let input: Vec<Complex128> = (0..n)
            .map(|i| {
                Complex::new(
                    (((i * 7) % 11) as f64 - 5.0) / 4.0,
                    (((i * 5) % 9) as f64 - 4.0) / 2.0,
                )
            })
            .collect();
        let mut scratch = vec![Complex128::new(0.0, 0.0); 4 * n];
        for norm in [Norm::Backward, Norm::Forward, Norm::Ortho] {
            let mut spectrum = vec![Complex128::new(0.0, 0.0); n];
            let mut restored = vec![Complex128::new(0.0, 0.0); n];
            fft(
                &input,
                &[n],
                None,
                Some(-1),
                norm,
                &mut spectrum,
                &mut scratch,
            )
            .unwrap();
            ifft(
                &spectrum,
                &[n],
                None,
                Some(-1),
                norm,
                &mut restored,
                &mut scratch,
            )
            .unwrap();
            for (got, want) in restored.iter().zip(input.iter()) {
                assert_close_f64(got.re, want.re, 1e-12);
                assert_close_f64(got.im, want.im, 1e-12);
            }
        }
    }
}

#[test]
fn real_roundtrip_f64_and_f32() {
    for &n in &[1usize, 2, 3, 4, 5, 7, 8, 15, 16, 17, 32, 100] {
        let input64: Vec<f64> = (0..n)
            .map(|i| (((i * 7) % 11) as f64 - 5.0) / 4.0)
            .collect();
        let half = n / 2 + 1;
        let mut spec = vec![Complex128::new(0.0, 0.0); half];
        let mut scratch = vec![Complex128::new(0.0, 0.0); 4 * n];
        rfft(
            &input64,
            &[n],
            None,
            Some(-1),
            Norm::Backward,
            &mut spec,
            &mut scratch,
        )
        .unwrap();
        let mut restored = vec![0.0f64; n];
        irfft(
            &spec,
            &[half],
            Some(n as isize),
            Some(-1),
            Norm::Backward,
            &mut restored,
            &mut scratch,
        )
        .unwrap();
        for (got, want) in restored.iter().zip(input64.iter()) {
            assert_close_f64(*got, *want, 1e-12);
        }

        // f32 / Complex64 path.
        let input32: Vec<f32> = input64.iter().map(|&v| v as f32).collect();
        let mut spec32 = vec![Complex64::new(0.0, 0.0); half];
        let mut scratch32 = vec![Complex64::new(0.0, 0.0); 4 * n];
        rfft(
            &input32,
            &[n],
            None,
            Some(-1),
            Norm::Backward,
            &mut spec32,
            &mut scratch32,
        )
        .unwrap();
        // Compare against f64 spectrum cast to f32 with f32-appropriate tolerance.
        for (k, (got, want)) in spec32.iter().zip(spec.iter()).enumerate() {
            let scale = want.re.abs().max(want.im.abs()).max(1.0) as f32;
            let tolerance = 1e-5 * scale;
            assert!(
                (got.re - want.re as f32).abs() <= tolerance,
                "n={n} bin={k} re diff {}",
                (got.re - want.re as f32).abs()
            );
            assert!(
                (got.im - want.im as f32).abs() <= tolerance,
                "n={n} bin={k} im diff {}",
                (got.im - want.im as f32).abs()
            );
        }
        let mut restored32 = vec![0.0f32; n];
        irfft(
            &spec32,
            &[half],
            Some(n as isize),
            Some(-1),
            Norm::Backward,
            &mut restored32,
            &mut scratch32,
        )
        .unwrap();
        for (got, want) in restored32.iter().zip(input32.iter()) {
            let tolerance = 2e-5 + 2e-5 * want.abs();
            assert!(
                (got - want).abs() <= tolerance,
                "n={n}: f32 roundtrip got {got}, want {want}"
            );
        }
    }
}

#[test]
fn f32_complex_nd_and_norms() {
    let shape = [2usize, 3];
    let input: Vec<Complex<f32>> = (0..6)
        .map(|i| Complex::new(i as f32 * 0.5, (3 - i) as f32 * -0.25))
        .collect();
    let mut spectrum = vec![Complex64::new(0.0, 0.0); 6];
    let mut restored = vec![Complex64::new(0.0, 0.0); 6];
    let mut scratch = vec![Complex64::new(0.0, 0.0); 64];
    for norm in [Norm::Backward, Norm::Forward, Norm::Ortho] {
        fft2(
            &input,
            &shape,
            None,
            None,
            norm,
            &mut spectrum,
            &mut scratch,
        )
        .unwrap();
        ifft2(
            &spectrum,
            &shape,
            None,
            None,
            norm,
            &mut restored,
            &mut scratch,
        )
        .unwrap();
        for (got, want) in restored.iter().zip(input.iter()) {
            assert!((got.re - want.re).abs() <= 2e-5);
            assert!((got.im - want.im).abs() <= 2e-5);
        }
    }

    let mut fft3 = vec![Complex64::new(0.0, 0.0); 12];
    let mut scratch3 = vec![Complex64::new(0.0, 0.0); 128];
    let input3: Vec<f32> = (0..12).map(|i| (i as f32) / 3.0 - 1.0).collect();
    fftn(
        &input3,
        &[2, 3, 2],
        None,
        Some(&[2, 0]),
        Norm::Ortho,
        &mut fft3,
        &mut scratch3,
    )
    .unwrap();
    let mut restored3 = vec![Complex64::new(0.0, 0.0); 12];
    ifftn(
        &fft3,
        &[2, 3, 2],
        None,
        Some(&[2, 0]),
        Norm::Ortho,
        &mut restored3,
        &mut scratch3,
    )
    .unwrap();
    for (got, want) in restored3.iter().zip(input3.iter()) {
        assert!((got.re - want).abs() <= 2e-5);
        assert!(got.im.abs() <= 2e-5);
    }
}

#[test]
fn validation_errors_for_buffers_and_generic_norm() {
    let mut out = [Complex128::new(0.0, 0.0); 4];
    let mut scratch = [Complex128::new(0.0, 0.0); 16];

    // Output length validation.
    let mut short_out = [Complex128::new(0.0, 0.0); 2];
    let err = fft(
        &[1.0f64, 2.0, 3.0],
        &[3],
        None,
        Some(-1),
        Norm::Backward,
        &mut short_out,
        &mut scratch,
    )
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::ValueError);

    // Scratch length validation.
    let mut short_scratch = [Complex128::new(0.0, 0.0); 4];
    let err = fft(
        &[1.0f64, 2.0, 3.0],
        &[3],
        None,
        Some(-1),
        Norm::Backward,
        &mut out[..3],
        &mut short_scratch,
    )
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::ValueError);

    // Input length validation.
    let err = fft(
        &[1.0f64, 2.0],
        &[3],
        None,
        Some(-1),
        Norm::Backward,
        &mut out[..3],
        &mut scratch,
    )
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::ValueError);

    // Generic norm parameter forms.
    assert_eq!(Norm::parse("ortho").unwrap().as_str(), "ortho");
    assert_eq!(Norm::parse("forward").unwrap().as_str(), "forward");
    let err = Norm::parse("invalid").unwrap_err();
    assert_eq!(err.kind(), ErrorKind::ValueError);
    assert_eq!(
        err.to_string(),
        "Invalid norm value invalid; should be \"backward\", \"ortho\" or \"forward\"."
    );
    // Option<&str>: None resolves to Backward without error.
    assert!(Option::<&str>::None.resolve_norm().is_ok());

    // Errors implement core::error::Error.
    fn assert_error<E: core::error::Error>(_: &E) {}
    assert_error(&err);
}

#[cfg(feature = "alloc")]
#[test]
fn alloc_convenience_helpers() {
    use numrust_fft::{
        fft_vec, fftfreq_vec, fftshift_vec, ifft_vec, ifftshift_vec, irfft_vec, rfft_vec,
        rfftfreq_vec,
    };

    let input = [1.0f64, 2.0, 3.0, 4.0];
    let spectrum = fft_vec(&input, &[4], None, Some(-1), Norm::Backward).unwrap();
    let restored = ifft_vec(&spectrum, &[4], None, Some(-1), Norm::Backward).unwrap();
    for (got, want) in restored.iter().zip(input.iter()) {
        assert!((got.re - want).abs() < 1e-12);
    }
    let half = rfft_vec(&input, &[4], None, Some(-1), "backward").unwrap();
    let real = irfft_vec(&half, &[3], Some(4), Some(-1), Norm::Backward).unwrap();
    for (got, want) in real.iter().zip(input.iter()) {
        assert!((got - want).abs() < 1e-12);
    }
    let shifted = fftshift_vec(&input, &[4], None).unwrap();
    assert_eq!(shifted, vec![3.0, 4.0, 1.0, 2.0]);
    assert_eq!(ifftshift_vec(&shifted, &[4], None).unwrap(), input);
    assert_eq!(fftfreq_vec(4, 1.0).unwrap(), vec![0.0, 0.25, -0.5, -0.25]);
    assert_eq!(rfftfreq_vec(4, 1.0).unwrap(), vec![0.0, 0.25, 0.5]);
    assert!(fftshift_vec::<f64>(&[], &[0], None).unwrap().is_empty());
}
