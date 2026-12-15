//! Deterministic, pure-Rust elementary math functions matching NumPy 2.5.5
//! unary/binary math ufunc semantics.
//!
//! # Backend policy
//!
//! This crate is `#![no_std]`, has no external dependencies, and forbids
//! `unsafe`. The default backend is deterministic pure-Rust arithmetic using
//! only `core` (`f64::mul_add` plus ordinary IEEE-754 operations); it does not
//! call the platform libm. An optional platform backend is reserved behind the
//! `platform-libm` feature; it is currently deliberately left as a no-op so the
//! deterministic backend stays the sole verified implementation. The `std`
//! feature is also reserved for future API affordances and does not change the
//! numerical path.
//!
//! The pure-Rust implementations are checked against all 4,863 NumPy 2.5.5
//! oracle cases in `tools/numpy_oracle/vectors/math_functions.json`:
//!
//! * Exact IEEE operations (`sqrt`, `reciprocal`, `square`, `abs`, `sign`,
//!   `floor`, `ceil`, `trunc`, `rint`, `maximum`, `minimum`, `fmax`, `fmin`,
//!   `copysign`) are bit-exact apart from NaN payload/sign bits (which are
//!   compared with `is_nan`).
//! * `deg2rad` / `rad2deg` allow the oracle's 1 ULP constant-rounding slack.
//! * Transcendental and modular functions (`exp*`, `log*`, trig/hyperbolic,
//!   `cbrt`, `power`, `float_power`, `hypot`, `arctan2`, `remainder`, `mod`,
//!   `divmod`, `logaddexp*`) stay within the oracle's documented <= 4 ULP
//!   bound for finite values and preserve exact special-value contracts
//!   (`NaN`, `±inf`, signed zero, overflow to `inf`, underflow to `0`).
//!
//! NumPy emits `RuntimeWarning` for invalid domains, divide-by-zero, overflow,
//! and underflow. Rust has no equivalent warning channel; those conditions are
//! represented purely by their IEEE-754 return values (for example `log(0.0)
//! == -inf` and `sqrt(-1.0)` is `NaN`).
//!
//! # API shape
//!
//! Double-precision functions use their NumPy names at the crate root
//! (`exp`, `log`, `sqrt`, `power`, `remainder`, `divmod`, ...). The `mod`
//! operator alias is exposed as `r#mod` for `f64` and `mod_f32` for `f32`.
//! Single-precision functions carry a `_f32` suffix (`exp_f32`, `power_f32`,
//! ...); `float_power_f32` returns `f64` to match NumPy 2.5.5's upcast contract.
//! `divmod` / `divmod_f32` return `(quotient, remainder)`.
//!
//! ```
//! use numrust_math::{divmod, exp, exp_f32, power, sqrt};
//!
//! assert!((exp(1.0) - core::f64::consts::E).abs() < 1e-15);
//! assert_eq!(sqrt(4.0), 2.0);
//! assert_eq!(power(2.0, 10.0), 1024.0);
//! assert_eq!(divmod(7.0, 3.0), (2.0, 1.0));
//! assert_eq!(exp_f32(0.0), 1.0);
//! ```

#![no_std]
#![forbid(unsafe_code)]

mod dd;
mod f32_impl;
mod f64_impl;

pub use f32_impl::{
    abs_f32, arccos_f32, arccosh_f32, arcsin_f32, arcsinh_f32, arctan2_f32, arctan_f32,
    arctanh_f32, cbrt_f32, ceil_f32, copysign_f32, cos_f32, cosh_f32, deg2rad_f32, divmod_f32,
    exp2_f32, exp_f32, expm1_f32, float_power_f32, floor_f32, fmax_f32, fmin_f32, hypot_f32,
    log10_f32, log1p_f32, log2_f32, log_f32, logaddexp2_f32, logaddexp_f32, maximum_f32,
    minimum_f32, mod_f32, power_f32, rad2deg_f32, reciprocal_f32, remainder_f32, rint_f32,
    sign_f32, sin_f32, sinh_f32, sqrt_f32, square_f32, tan_f32, tanh_f32, trunc_f32,
};
pub use f64_impl::{
    abs, arccos, arccosh, arcsin, arcsinh, arctan, arctan2, arctanh, cbrt, ceil, copysign, cos,
    cosh, deg2rad, divmod, exp, exp2, expm1, float_power, floor, floor_divide, fmax, fmin, hypot,
    log, log10, log1p, log2, logaddexp, logaddexp2, maximum, minimum, power, r#mod, rad2deg,
    reciprocal, remainder, rint, sign, sin, sinh, sqrt, square, tan, tanh, trunc,
};
