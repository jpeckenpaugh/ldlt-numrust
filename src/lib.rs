//! `no_std`, `unsafe`-free, zero-external-dependency Rust port of core NumPy
//! functionality, verified against pinned NumPy 2.5.5 oracle vectors.
//!
//! The crate uses only `core` and workspace crates: no allocator (unless the
//! optional `alloc` feature is enabled), no `std`, no external dependencies,
//! and no `unsafe` code.
//!
//! Implemented surface, controlled by Cargo features:
//!
//! * `random` (default): `SeedSequence`, the `PCG64`, `PCG64DXSM`, `MT19937`,
//!   `Philox`, and `SFC64` bit generators, `Generator<B>` distributions
//!   (integers, continuous, sampling, discrete, extended univariate, and
//!   multivariate), legacy `RandomState`/`LegacyState`, and error types.
//! * `core` (default): the 14 NumPy-compatible dtypes, `iinfo`/`finfo`
//!   bounds, NEP 50 weak-scalar promotion, casting rules, and scalar
//!   conversions, re-exported at the crate root (for example [`DType`],
//!   [`promote`], [`can_cast`], and [`Scalar`]).
//! * `array` (default, includes `core`): shapes, strides, views/mutable views,
//!   slicing, basic indexing, broadcasting, reshape, transpose, assignment,
//!   and `alloc`-gated `ArrayD`.
//! * `ufunc` (default, includes `array` and `core`): arithmetic, comparison,
//!   and logical ufuncs, reductions, sorting/searching, and `concat`/`stack`.
//! * `math` (opt-in, module [`math`]): deterministic pure-Rust elementary
//!   f64/f32 functions (31 unary, 14 binary) under a documented ULP policy.
//! * `fft` (opt-in, includes `core` and `math`, module [`fft`]): caller-buffer
//!   `fft`/`ifft`/`rfft`/`irfft`, `fft2`/`ifft2`, `fftn`/`ifftn`,
//!   `fftshift`/`ifftshift`, and `fftfreq`/`rfftfreq` with NumPy-compatible
//!   `axis`/`n`/`s`/`norm` and error contracts; transforms are compared within
//!   `1e-12` relative/absolute tolerance to NumPy's pocketfft, while shifts and
//!   frequencies are exact. The separate `numrust-fft` crate has an `alloc`
//!   feature for `*_vec` convenience helpers.
//! * `linalg` (opt-in, includes `core` and `math`, module [`linalg`]):
//!   caller-buffer `solve`, `inv`, `det`, `slogdet`, `cholesky`, `qr`, `svd`,
//!   `eig` (complex output for real matrices), `eigh`, `norm`, `matrix_power`,
//!   `matmul`, `dot`, and `transpose` with exact NumPy error contracts;
//!   verified within documented tolerances (f64 `1e-12`, f32 `1e-5`/`1e-6`,
//!   ill-conditioned `1e-6`/`1e-8`) with algebraic invariants for
//!   sign/order-ambiguous factorizations. Complex inputs and negative `i64`
//!   matrix powers are not implemented.
//!
//! Algorithms match NumPy 2.x sources, including `numpy/random/bit_generator.pyx`
//! (`SeedSequence`, O'Neill's `seed_seq` alternative), `numpy/random/src/pcg64/`
//! (`PCG64`/`PCG64DXSM`), `numpy/random/_generator.pyx` and
//! `distributions.c`, `numpy/fft/_pocketfft.py`, and `numpy/linalg/_linalg.py`.
//!
//! ```
//! use numrust::{PCG64, SeedSequence};
//!
//! let ss = SeedSequence::<4>::from_u64(0).unwrap();
//! let mut rng = PCG64::from_seed_sequence(&ss);
//! assert_eq!(rng.next_u64(), 0xa30febcfd9c2825f);
//! ```

#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "core")]
pub use numrust_core::*;

#[cfg(feature = "array")]
pub use numrust_array::*;

#[cfg(feature = "ufunc")]
pub use numrust_ufunc::*;

/// Deterministic `no_std` elementary math functions (NumPy 2.5.5 math ufunc
/// semantics). Exposed as a module rather than glob-reexported because names
/// such as `power` and `remainder` overlap with the ufunc facade exports.
#[cfg(feature = "math")]
pub mod math {
    pub use numrust_math::*;
}

/// NumPy-compatible FFT operations.
#[cfg(feature = "fft")]
pub mod fft {
    pub use numrust_fft::*;
}

/// NumPy-compatible linear algebra operations.
#[cfg(feature = "linalg")]
pub mod linalg {
    pub use numrust_linalg::*;
}

#[cfg(feature = "random")]
pub use numrust_random::{
    sample_count_from_dims, validate_dirichlet_ndim, validate_multinomial_ndim,
    validate_multinomial_pvals, validate_multivariate_normal_shapes, validate_probabilities,
    validate_probabilities_with_ndim, validate_size_dims, BitGenerator, BoundedError, CheckValid,
    Choice2dGeometry, ChoiceOptions, ChoiceScratch, DiscreteError, ExtendedError, Generator,
    Integer, IntegerError, LegacyChoiceOptions, LegacyError, LegacyRandomState, LegacySeedError,
    LegacyState, MultivariateNormalScratch, MvnMethod, MvnOptions, Philox, ProbabilityPrecision,
    RandomState, SamplingError, ScaleError, SeedError, SeedSequence, SpawnError, StateError,
    UniformError, MT19937, PCG64, PCG64DXSM, SFC64,
};
