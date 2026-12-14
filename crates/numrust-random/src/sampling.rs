//! NumPy 2.5.5-compatible discrete sampling: `choice`, `permutation`,
//! `shuffle`, and `permuted`.
//!
//! Reference: NumPy 2.5.5 `numpy/random/_generator.pyx` (`choice`,
//! `permutation`, `shuffle`, `permuted`), `numpy/random/src/distributions/
//! distributions.c` (`random_bounded_uint64`, `random_interval`), and the
//! checked-in oracle vectors in `tools/numpy_oracle/vectors/sampling.json`.
//!
//! # No-allocation design
//!
//! Everything in this module works on caller-provided slices:
//! * scalar-population `choice` writes sampled indices (`usize`) directly into
//!   the caller's output slice;
//! * array-population `choice` fills a caller-provided value output slice and
//!   uses [`ChoiceScratch`] for indices, weighted CDFs, and the large-population
//!   tail-shuffle buffer;
//! * `shuffle` mutates a slice in place;
//! * `permutation` and `permuted` copy into a caller-provided output slice.
//!
//! Weighted choice needs a `float64` scratch slice of length `population`
//! (`scratch.cdf`) to hold the normalized cumulative distribution (or, for
//! weighted sampling without replacement, the recomputed work probabilities).
//! Sampling without replacement from a population larger than 10,000 whose
//! sample size crosses NumPy's tail-shuffle threshold needs
//! `scratch.tail` of length `population`. No allocation is performed and the
//! crate remains `no_std`, zero-dependency, and `unsafe`-free.
//!
//! # Rust-idiomatic mapping of Python errors
//!
//! Some NumPy exceptions are tied to Python objects and are compile-time
//! constraints in Rust: passing `None`/`str`/0-d float as a scalar population,
//! passing a read-only array or immutable tuple to `shuffle`, passing a
//! non-ndarray `out`, or an unsafe dtype cast for `permuted(out=...)` are all
//! rejected by the type system (`&[T]`, `&mut [T]`, and the output element
//! type). A two-dimensional `p` is not representable because probabilities are
//! passed as `&[f64]`; [`SamplingError::ProbabilitiesNot1D`] is still exposed
//! through [`validate_probabilities_with_ndim`] for callers that carry shape
//! metadata. Negative sizes and axes, empty populations, impossible samples,
//! and probability validation failures return [`SamplingError`] with NumPy's
//! messages in `Display`.

use core::fmt;

use crate::bit_generator::BitGenerator;
use crate::generator::Generator;
use crate::integers::{gen_mask, next_bounded_uint64};

/// Absolute tolerance NumPy uses for `abs(kahan_sum(p) - 1)` with `p` of
/// `float64` (`sqrt(f64::EPSILON) == 2^-26`).
const ATOL_F64: f64 = 1.490_116_119_384_765_6e-8;

/// Absolute tolerance NumPy uses when `p` originates from a floating
/// `float32` array: `sqrt(f32::EPSILON) == 2^-11.5`.
const ATOL_F32: f64 = 3.452_669_830_012_439_3e-4;

/// Source dtype of a probability vector, selecting NumPy's sum-to-one
/// tolerance.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ProbabilityPrecision {
    /// `p` came from `float64` (NumPy default tolerance `sqrt(eps)`).
    #[default]
    Float64,
    /// `p` came from a floating `float32` ndarray (tolerance
    /// `sqrt(float32 eps)`).
    Float32,
}

impl ProbabilityPrecision {
    #[inline]
    fn atol(self) -> f64 {
        match self {
            ProbabilityPrecision::Float64 => ATOL_F64,
            ProbabilityPrecision::Float32 => ATOL_F32,
        }
    }
}

/// Errors raised by the discrete sampling methods.
///
/// `Display` reproduces NumPy 2.5.5's exception messages where the error has a
/// direct Rust analogue. `ShapeMismatch`, `ShapeOverflow`, and
/// `ScratchTooSmall` are Rust API/shape-buffer contracts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplingError {
    /// Scalar population `a <= 0` with a non-empty sample.
    NonPositivePopulation,
    /// Array population has length zero along `axis` with a non-empty sample.
    EmptyPopulation,
    /// A sample size dimension is negative.
    NegativeDimensions,
    /// A shape dimension in `i64` does not fit in `usize`.
    ShapeOverflow,
    /// Caller-provided output or input slice length does not match the shape.
    ShapeMismatch {
        /// Expected flat length from `shape`/`size`.
        expected: usize,
        /// Actual flat slice length.
        actual: usize,
    },
    /// `replace == false` and `size > population`.
    SampleLargerThanPopulation,
    /// `p` had `ndim != 1`. Rust probability slices are always 1-D; this
    /// variant is produced by [`validate_probabilities_with_ndim`].
    ProbabilitiesNot1D,
    /// `p.len() != population`.
    PopulationProbabilityMismatch,
    /// Kahan sum of `p` is NaN (including `+/-inf` in multi-entry vectors).
    ProbabilitiesContainNaN,
    /// `p` contains a negative entry (`-0.0` is accepted).
    ProbabilitiesNegative,
    /// `abs(kahan_sum(p) - 1) > atol`.
    ProbabilitiesSumNotOne,
    /// `replace == false` with fewer positive-probability entries than `size`.
    TooFewNonZeroProbabilities,
    /// Array-population choice `axis` out of bounds (NumPy raises
    /// `IndexError: tuple index out of range` here rather than `AxisError`).
    ChoiceAxisOutOfBounds,
    /// Axis out of bounds for `shuffle`, `permutation`, or `permuted`.
    AxisOutOfBounds {
        /// Axis as supplied by the caller.
        axis: i64,
        /// Number of dimensions of the input.
        ndim: usize,
    },
    /// A 0-d scalar was passed where NumPy calls `len()` on an unsized object.
    ZeroDimensional,
    /// A caller-provided scratch buffer was too short.
    ScratchTooSmall {
        /// Required length.
        needed: usize,
        /// Provided length.
        provided: usize,
    },
}

impl fmt::Display for SamplingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SamplingError::NonPositivePopulation => {
                f.write_str("a must be a positive integer unless no samples are taken")
            }
            SamplingError::EmptyPopulation => {
                f.write_str("a cannot be empty unless no samples are taken")
            }
            SamplingError::NegativeDimensions => {
                f.write_str("negative dimensions are not allowed")
            }
            SamplingError::ShapeOverflow => f.write_str("shape is too large"),
            SamplingError::ShapeMismatch { expected, actual } => {
                write!(f, "array has length {actual}, expected {expected}")
            }
            SamplingError::SampleLargerThanPopulation => {
                f.write_str("Cannot take a larger sample than population when replace is False")
            }
            SamplingError::ProbabilitiesNot1D => f.write_str("p must be 1-dimensional"),
            SamplingError::PopulationProbabilityMismatch => {
                f.write_str("a and p must have same size")
            }
            SamplingError::ProbabilitiesContainNaN => f.write_str("Probabilities contain NaN"),
            SamplingError::ProbabilitiesNegative => {
                f.write_str("Probabilities are not non-negative")
            }
            SamplingError::ProbabilitiesSumNotOne => f.write_str(
                "Probabilities do not sum to 1. See Notes section of docstring for more information.",
            ),
            SamplingError::TooFewNonZeroProbabilities => {
                f.write_str("Fewer non-zero entries in p than size")
            }
            SamplingError::ChoiceAxisOutOfBounds => f.write_str("tuple index out of range"),
            SamplingError::AxisOutOfBounds { axis, ndim } => {
                write!(
                    f,
                    "axis {axis} is out of bounds for array of dimension {ndim}"
                )
            }
            SamplingError::ZeroDimensional => f.write_str("len() of unsized object"),
            SamplingError::ScratchTooSmall { needed, provided } => write!(
                f,
                "scratch buffer too small: need {needed} elements, got {provided}"
            ),
        }
    }
}

impl core::error::Error for SamplingError {}

/// Options for [`Generator::choice_range`], [`Generator::choice_array_1d`],
/// and [`Generator::choice_array_2d`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChoiceOptions<'a> {
    /// Sample with replacement (NumPy `replace=True`, the default).
    pub replace: bool,
    /// Shuffle unweighted samples without replacement (NumPy `shuffle=True`,
    /// ignored for weighted sampling without replacement and for arrays along
    /// `axis`, matching NumPy).
    pub shuffle: bool,
    /// Optional probability vector, cast to `f64` as NumPy does.
    pub probabilities: Option<&'a [f64]>,
    /// Original probability dtype, controlling the sum-to-one tolerance.
    pub precision: ProbabilityPrecision,
}

impl Default for ChoiceOptions<'_> {
    fn default() -> Self {
        Self {
            replace: true,
            shuffle: true,
            probabilities: None,
            precision: ProbabilityPrecision::Float64,
        }
    }
}

/// Caller-provided scratch space for `choice`.
///
/// * `cdf`: length at least `population` when weighted sampling is requested
///   with a non-empty result. Holds the normalized CDF (with replacement) or
///   recomputed work probabilities/CDF (without replacement).
/// * `tail`: length at least `population` only for unweighted sampling without
///   replacement when NumPy takes the large-population tail-shuffle branch
///   (`population > 10000` and `size > population // cutoff`).
/// * `indices`: length at least the sample count for array-population choice;
///   ignored by scalar-population `choice_range` (the output slice itself is
///   the index buffer).
pub struct ChoiceScratch<'a> {
    /// Scratch for sampled array indices.
    pub indices: &'a mut [usize],
    /// Scratch for weighted CDF/work probabilities.
    pub cdf: &'a mut [f64],
    /// Scratch for the large-population tail shuffle.
    pub tail: &'a mut [usize],
}

impl<'a> ChoiceScratch<'a> {
    /// Construct a scratch bundle from the three buffer kinds.
    pub fn new(indices: &'a mut [usize], cdf: &'a mut [f64], tail: &'a mut [usize]) -> Self {
        Self { indices, cdf, tail }
    }
}

/// 2-D array geometry and axis for [`Generator::choice_array_2d`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Choice2dGeometry {
    /// Number of rows (axis 0 length).
    pub rows: usize,
    /// Number of columns (axis 1 length).
    pub cols: usize,
    /// Axis along which to sample (`0`, `1`, `-1`, or `-2`).
    pub axis: isize,
}

impl Choice2dGeometry {
    /// Construct geometry for `rows x cols` along `axis`.
    pub const fn new(rows: usize, cols: usize, axis: isize) -> Self {
        Self { rows, cols, axis }
    }
}

/// NumPy's `_kahan_sum` over a slice of `f64`.
fn kahan_sum(values: &[f64]) -> f64 {
    let mut sum = 0.0f64;
    let mut c = 0.0f64;
    for &value in values {
        let y = value - c;
        let t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    sum
}

/// Validate probabilities against `population` using NumPy's check order:
/// divisibility/shape, NaN sum, negative entries, then sum tolerance.
fn validate_probabilities_ndim(
    p: &[f64],
    ndim: usize,
    population: usize,
    precision: ProbabilityPrecision,
) -> Result<(), SamplingError> {
    if ndim != 1 {
        return Err(SamplingError::ProbabilitiesNot1D);
    }
    if p.len() != population {
        return Err(SamplingError::PopulationProbabilityMismatch);
    }
    let sum = kahan_sum(p);
    if sum.is_nan() {
        return Err(SamplingError::ProbabilitiesContainNaN);
    }
    if p.iter().any(|&value| value < 0.0) {
        return Err(SamplingError::ProbabilitiesNegative);
    }
    if (sum - 1.0).abs() > precision.atol() {
        return Err(SamplingError::ProbabilitiesSumNotOne);
    }
    Ok(())
}

/// Validate a 1-D probability vector against `population`, returning the
/// matching [`SamplingError`] on failure.
pub fn validate_probabilities(
    p: &[f64],
    population: usize,
    precision: ProbabilityPrecision,
) -> Result<(), SamplingError> {
    validate_probabilities_ndim(p, 1, population, precision)
}

/// Validate a probability vector while also supplying its NumPy-style
/// dimensionality. `ndim != 1` returns [`SamplingError::ProbabilitiesNot1D`]
/// before length/NaN/sign/sum checks.
pub fn validate_probabilities_with_ndim(
    p: &[f64],
    ndim: usize,
    population: usize,
    precision: ProbabilityPrecision,
) -> Result<(), SamplingError> {
    validate_probabilities_ndim(p, ndim, population, precision)
}

/// Parse a NumPy-style sample `size` shape into its flat sample count.
///
/// An empty slice represents a scalar size (`size=None` or `size=()`), whose
/// count is 1. Any negative dimension returns
/// [`SamplingError::NegativeDimensions`].
pub fn sample_count_from_dims(dims: &[i64]) -> Result<usize, SamplingError> {
    let mut count = 1usize;
    for &dim in dims {
        if dim < 0 {
            return Err(SamplingError::NegativeDimensions);
        }
        let dim = usize::try_from(dim).map_err(|_| SamplingError::ShapeOverflow)?;
        count = count.checked_mul(dim).ok_or(SamplingError::ShapeOverflow)?;
    }
    Ok(count)
}

fn product_usize(shape: &[usize]) -> Result<usize, SamplingError> {
    let mut product = 1usize;
    for &dim in shape {
        product = product
            .checked_mul(dim)
            .ok_or(SamplingError::ShapeOverflow)?;
    }
    Ok(product)
}

fn normalize_axis(axis: isize, ndim: usize) -> Result<usize, SamplingError> {
    let ndim_i = ndim as isize;
    let normalized = if axis < 0 { axis + ndim_i } else { axis };
    if normalized < 0 || normalized >= ndim_i {
        return Err(SamplingError::AxisOutOfBounds {
            axis: axis as i64,
            ndim,
        });
    }
    Ok(normalized as usize)
}

/// NumPy's `random_interval`: masked rejection over `next_uint32` up to
/// `u32::MAX` and `next_uint64` above; `maximum == 0` consumes no words.
fn random_interval<B: BitGenerator>(bitgen: &mut B, maximum: usize) -> usize {
    if maximum == 0 {
        return 0;
    }
    let maximum_u64 = maximum as u64;
    let mask = gen_mask(maximum_u64);
    if maximum_u64 <= u32::MAX as u64 {
        loop {
            let value = (bitgen.next_u32() as u64) & mask;
            if value <= maximum_u64 {
                return value as usize;
            }
        }
    } else {
        loop {
            let value = bitgen.next_u64() & mask;
            if value <= maximum_u64 {
                return value as usize;
            }
        }
    }
}

/// NumPy's `next_double`: `(next_uint64 >> 11) * 2^-53`.
#[inline]
fn next_double<B: BitGenerator>(bitgen: &mut B) -> f64 {
    ((bitgen.next_u64() >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
}

/// `numpy.searchsorted(cdf, value, side="right")` on a sorted slice: index of
/// the first element strictly greater than `value`.
fn searchsorted_right(cdf: &[f64], value: f64) -> usize {
    let mut lo = 0usize;
    let mut hi = cdf.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if value < cdf[mid] {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

/// Recompute a normalized CDF into `cdf_scratch` from `p`, treating indices in
/// `zeroed` as having probability zero.
fn build_cdf(p: &[f64], zeroed: &[usize], cdf_scratch: &mut [f64]) -> Result<(), SamplingError> {
    let pop_size = p.len();
    if cdf_scratch.len() < pop_size {
        return Err(SamplingError::ScratchTooSmall {
            needed: pop_size,
            provided: cdf_scratch.len(),
        });
    }
    let mut acc = 0.0f64;
    for i in 0..pop_size {
        if !zeroed.contains(&i) {
            acc += p[i];
        }
        cdf_scratch[i] = acc;
    }
    let total = acc;
    for slot in cdf_scratch[..pop_size].iter_mut() {
        *slot /= total;
    }
    Ok(())
}

fn choice_indices_impl<B: BitGenerator>(
    bitgen: &mut B,
    pop_size: usize,
    options: ChoiceOptions<'_>,
    out: &mut [usize],
    cdf_scratch: &mut [f64],
    tail_scratch: &mut [usize],
) -> Result<(), SamplingError> {
    let count = out.len();
    if pop_size == 0 && count > 0 {
        return Err(SamplingError::NonPositivePopulation);
    }
    if let Some(p) = options.probabilities {
        validate_probabilities(p, pop_size, options.precision)?;
        if !options.replace && count > pop_size {
            return Err(SamplingError::SampleLargerThanPopulation);
        }
        if !options.replace {
            let positive = p.iter().filter(|&&value| value > 0.0).count();
            if positive < count {
                return Err(SamplingError::TooFewNonZeroProbabilities);
            }
        }
        if count == 0 {
            return Ok(());
        }
        if options.replace {
            build_cdf(p, &[], cdf_scratch)?;
            let cdf = &cdf_scratch[..pop_size];
            for slot in out.iter_mut() {
                let u = next_double(bitgen);
                *slot = searchsorted_right(cdf, u);
            }
        } else {
            let mut n_uniq = 0usize;
            while n_uniq < count {
                let remaining = count - n_uniq;
                build_cdf(p, &out[..n_uniq], cdf_scratch)?;
                let cdf = &cdf_scratch[..pop_size];
                for _ in 0..remaining {
                    let u = next_double(bitgen);
                    let candidate = searchsorted_right(cdf, u);
                    if !out[..n_uniq].contains(&candidate) {
                        out[n_uniq] = candidate;
                        n_uniq += 1;
                    }
                }
            }
        }
        return Ok(());
    }

    if options.replace {
        for slot in out.iter_mut() {
            *slot = next_bounded_uint64(bitgen, 0, (pop_size - 1) as u64, false) as usize;
        }
        return Ok(());
    }

    if count > pop_size {
        return Err(SamplingError::SampleLargerThanPopulation);
    }
    if pop_size == 0 || count == 0 {
        return Ok(());
    }

    let cutoff = if options.shuffle { 50 } else { 20 };
    if pop_size > 10_000 && count > pop_size / cutoff {
        if tail_scratch.len() < pop_size {
            return Err(SamplingError::ScratchTooSmall {
                needed: pop_size,
                provided: tail_scratch.len(),
            });
        }
        for (i, slot) in tail_scratch[..pop_size].iter_mut().enumerate() {
            *slot = i;
        }
        let first = core::cmp::max(pop_size - count, 1);
        for i in (first..pop_size).rev() {
            let j = next_bounded_uint64(bitgen, 0, i as u64, false) as usize;
            tail_scratch.swap(i, j);
        }
        let start = pop_size - count;
        out.copy_from_slice(&tail_scratch[start..pop_size]);
        return Ok(());
    }

    // Floyd's algorithm; `out[..k]` holds the set of already-inserted values,
    // so duplicate detection needs no hash table or allocation.
    for k in 0..count {
        let j = pop_size - count + k;
        let value = next_bounded_uint64(bitgen, 0, j as u64, false) as usize;
        out[k] = if out[..k].contains(&value) { j } else { value };
    }
    if options.shuffle {
        for i in (1..count).rev() {
            let j = next_bounded_uint64(bitgen, 0, i as u64, false) as usize;
            out.swap(i, j);
        }
    }
    Ok(())
}

impl<B: BitGenerator> Generator<B> {
    /// NumPy's `random_interval(maximum)`: uniform integer in `[0, maximum]`
    /// using masked rejection (`next_uint32` up to `u32::MAX`, else
    /// `next_uint64`). `maximum == 0` consumes no random words.
    pub fn random_interval(&mut self, maximum: usize) -> usize {
        random_interval(self.bit_generator_mut(), maximum)
    }

    /// In-place NumPy `Generator.shuffle` on a 1-D slice (Fisher-Yates with
    /// `random_interval` for `i = len - 1 ..= 1`). Empty and one-element
    /// slices consume no draws.
    pub fn shuffle<T>(&mut self, values: &mut [T]) {
        let bitgen = self.bit_generator_mut();
        for i in (1..values.len()).rev() {
            let j = random_interval(bitgen, i);
            values.swap(i, j);
        }
    }

    /// In-place NumPy `Generator.shuffle(values, axis=axis)` on a row-major
    /// array of arbitrary rank.
    ///
    /// Axis validity is checked first; empty arrays are no-ops with no draws.
    /// For rank 1 this is equivalent to [`Generator::shuffle`]. For rank >= 2
    /// NumPy swaps whole slices along `axis` for `i = axis_len - 1 ..= 1`.
    pub fn shuffle_axis<T>(
        &mut self,
        values: &mut [T],
        shape: &[usize],
        axis: isize,
    ) -> Result<(), SamplingError> {
        let ndim = shape.len();
        if ndim == 0 {
            return Err(SamplingError::ZeroDimensional);
        }
        let expected = product_usize(shape)?;
        if values.len() != expected {
            return Err(SamplingError::ShapeMismatch {
                expected,
                actual: values.len(),
            });
        }
        let normalized = normalize_axis(axis, ndim)?;
        let axis_len = shape[normalized];
        if values.is_empty() || axis_len <= 1 {
            return Ok(());
        }
        let axis_stride = product_usize(&shape[normalized + 1..])?;
        let outer = expected / (axis_len * axis_stride);
        let bitgen = self.bit_generator_mut();
        for i in (1..axis_len).rev() {
            let j = random_interval(bitgen, i);
            for o in 0..outer {
                let base = o * axis_len * axis_stride;
                for inner in 0..axis_stride {
                    values.swap(
                        base + i * axis_stride + inner,
                        base + j * axis_stride + inner,
                    );
                }
            }
        }
        Ok(())
    }

    /// Fill `out` like `Generator.permutation(N)` for scalar integer `N`.
    ///
    /// `out` must have length `max(N, 0)`; negative `N` yields an empty
    /// permutation (like `np.arange(N)`), matching NumPy. `N = 0` and `N = 1`
    /// consume no draws.
    pub fn permutation_range(&mut self, n: i64, out: &mut [usize]) -> Result<(), SamplingError> {
        let expected = if n < 0 { 0 } else { n as usize };
        if out.len() != expected {
            return Err(SamplingError::ShapeMismatch {
                expected,
                actual: out.len(),
            });
        }
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = i;
        }
        self.shuffle(out);
        Ok(())
    }

    /// Copy the 1-D `values` slice into `out` and shuffle it like
    /// `Generator.permutation(values)`.
    pub fn permutation<T: Copy>(
        &mut self,
        values: &[T],
        out: &mut [T],
    ) -> Result<(), SamplingError> {
        if out.len() != values.len() {
            return Err(SamplingError::ShapeMismatch {
                expected: values.len(),
                actual: out.len(),
            });
        }
        out.copy_from_slice(values);
        self.shuffle(out);
        Ok(())
    }

    /// Copy a row-major array and permute it along `axis` like
    /// `Generator.permutation(values, axis=axis)`.
    ///
    /// For rank 1 this matches [`Generator::permutation`]. For rank >= 2
    /// NumPy shuffles an index vector of length `shape[axis]` (consuming those
    /// draws even when another dimension is zero) and takes slices along the
    /// axis; on non-empty arrays that is identical to copying and swapping
    /// hyperplanes with the same `random_interval` draws. For empty arrays we
    /// consume the same index-shuffle draws as NumPy without moving elements.
    pub fn permutation_axis<T: Copy>(
        &mut self,
        values: &[T],
        shape: &[usize],
        axis: isize,
        out: &mut [T],
    ) -> Result<(), SamplingError> {
        let ndim = shape.len();
        if ndim == 0 {
            return Err(SamplingError::AxisOutOfBounds {
                axis: axis as i64,
                ndim: 0,
            });
        }
        let expected = product_usize(shape)?;
        if values.len() != expected {
            return Err(SamplingError::ShapeMismatch {
                expected,
                actual: values.len(),
            });
        }
        if out.len() != expected {
            return Err(SamplingError::ShapeMismatch {
                expected,
                actual: out.len(),
            });
        }
        let normalized = normalize_axis(axis, ndim)?;
        let axis_len = shape[normalized];
        if ndim == 1 {
            if out.is_empty() {
                return Ok(());
            }
            out.copy_from_slice(values);
            self.shuffle(out);
            return Ok(());
        }
        if out.is_empty() {
            // NumPy's multi-dimensional path still shuffles the index vector
            // of length shape[axis] before indexing an empty result.
            let bitgen = self.bit_generator_mut();
            for i in (1..axis_len).rev() {
                let _ = random_interval(bitgen, i);
            }
            return Ok(());
        }
        out.copy_from_slice(values);
        let axis_stride = product_usize(&shape[normalized + 1..])?;
        let outer = expected / (axis_len * axis_stride);
        let bitgen = self.bit_generator_mut();
        for i in (1..axis_len).rev() {
            let j = random_interval(bitgen, i);
            for o in 0..outer {
                let base = o * axis_len * axis_stride;
                for inner in 0..axis_stride {
                    out.swap(
                        base + i * axis_stride + inner,
                        base + j * axis_stride + inner,
                    );
                }
            }
        }
        Ok(())
    }

    /// Copy a row-major array and independently shuffle slices along `axis`,
    /// or shuffle the flattened array when `axis` is `None`, matching
    /// `Generator.permuted(values, axis=axis)`.
    ///
    /// * `axis = None`: copy, flatten (row-major/C order for our contiguous
    ///   representation), and apply the 1-D shuffle (`first = 1`). A 0-d
    ///   `shape = []` returns [`SamplingError::ZeroDimensional`].
    /// * `axis = Some(axis)`: copy and independently shuffle every slice along
    ///   `axis` using `random_interval` for `i = axis_len - 1 ..= 0`
    ///   (`first = 0`; the `i = 0` iteration consumes no words). Slices are
    ///   visited in NumPy's all-but-axis C order. A 0-d shape returns
    ///   [`SamplingError::AxisOutOfBounds`] with `ndim = 0`.
    ///
    /// Empty arrays consume no draws for `permuted` (unlike `permutation`'s
    /// multi-dimensional index shuffle).
    pub fn permuted<T: Copy>(
        &mut self,
        values: &[T],
        shape: &[usize],
        axis: Option<isize>,
        out: &mut [T],
    ) -> Result<(), SamplingError> {
        let ndim = shape.len();
        if ndim == 0 {
            return match axis {
                None => Err(SamplingError::ZeroDimensional),
                Some(axis) => Err(SamplingError::AxisOutOfBounds {
                    axis: axis as i64,
                    ndim: 0,
                }),
            };
        }
        let expected = product_usize(shape)?;
        if values.len() != expected {
            return Err(SamplingError::ShapeMismatch {
                expected,
                actual: values.len(),
            });
        }
        if out.len() != expected {
            return Err(SamplingError::ShapeMismatch {
                expected,
                actual: out.len(),
            });
        }
        let Some(axis) = axis else {
            out.copy_from_slice(values);
            self.shuffle(out);
            return Ok(());
        };
        let normalized = normalize_axis(axis, ndim)?;
        out.copy_from_slice(values);
        if out.is_empty() {
            return Ok(());
        }
        let axis_len = shape[normalized];
        if axis_len <= 1 {
            return Ok(());
        }
        let axis_stride = product_usize(&shape[normalized + 1..])?;
        let bitgen = self.bit_generator_mut();
        // Visiting row-major flat bases whose axis coordinate is zero yields
        // all-but-axis slices in C order.
        for base in 0..out.len() {
            if (base / axis_stride) % axis_len != 0 {
                continue;
            }
            for i in (0..axis_len).rev() {
                let j = random_interval(bitgen, i);
                out.swap(base + i * axis_stride, base + j * axis_stride);
            }
        }
        Ok(())
    }

    /// Scalar-integer-population `Generator.choice(a, size=..., replace=...,
    /// p=..., shuffle=...)`, writing the sampled indices (`0..a`) into `out`.
    ///
    /// `size_dims` is NumPy's `size` shape; use `&[]` for scalar `size=None`
    /// or `size=()`, and `&[n]` / `&[r, c]` for arrays. `out.len()` must equal
    /// the product of `size_dims`. Negative sizes return
    /// [`SamplingError::NegativeDimensions`].
    ///
    /// Validation order follows NumPy: size shape, scalar population (`a <= 0`
    /// is accepted only for an empty sample, except array-style empty errors),
    /// flattening `p` validation (length/NaN/negative/sum), then
    /// `replace == false` sample-size checks.
    pub fn choice_range(
        &mut self,
        population: i128,
        size_dims: &[i64],
        options: ChoiceOptions<'_>,
        out: &mut [usize],
        scratch: ChoiceScratch<'_>,
    ) -> Result<(), SamplingError> {
        let count = sample_count_from_dims(size_dims)?;
        if out.len() != count {
            return Err(SamplingError::ShapeMismatch {
                expected: count,
                actual: out.len(),
            });
        }
        let pop_size = if population <= 0 {
            if count > 0 {
                return Err(SamplingError::NonPositivePopulation);
            }
            0
        } else {
            usize::try_from(population).map_err(|_| SamplingError::ShapeOverflow)?
        };
        let ChoiceScratch {
            indices: _,
            cdf,
            tail,
        } = scratch;
        choice_indices_impl(self.bit_generator_mut(), pop_size, options, out, cdf, tail)
    }

    /// 1-D array-population `Generator.choice(a, size=..., replace=...,
    /// p=..., shuffle=...)`, filling `out` with sampled elements of
    /// `population`.
    ///
    /// `scratch.indices` must have length at least the sample count and is
    /// used to hold sampled indices before mapping them to `population`
    /// values. `scratch.cdf` / `scratch.tail` follow [`ChoiceScratch`].
    pub fn choice_array_1d<T: Copy>(
        &mut self,
        population: &[T],
        size_dims: &[i64],
        options: ChoiceOptions<'_>,
        out: &mut [T],
        scratch: ChoiceScratch<'_>,
    ) -> Result<(), SamplingError> {
        let count = sample_count_from_dims(size_dims)?;
        if out.len() != count {
            return Err(SamplingError::ShapeMismatch {
                expected: count,
                actual: out.len(),
            });
        }
        let pop_size = population.len();
        if pop_size == 0 && count > 0 {
            return Err(SamplingError::EmptyPopulation);
        }
        let ChoiceScratch {
            indices: index_scratch,
            cdf,
            tail,
        } = scratch;
        if index_scratch.len() < count {
            return Err(SamplingError::ScratchTooSmall {
                needed: count,
                provided: index_scratch.len(),
            });
        }
        let indices = &mut index_scratch[..count];
        choice_indices_impl(
            self.bit_generator_mut(),
            pop_size,
            options,
            indices,
            cdf,
            tail,
        )?;
        for (slot, &index) in out.iter_mut().zip(indices.iter()) {
            *slot = population[index];
        }
        Ok(())
    }

    /// 2-D row-major array-population `Generator.choice(a, size=...,
    /// replace=..., p=..., axis=..., shuffle=...)`.
    ///
    /// Sampled indices along `geometry.axis` are applied like `a.take(idx,
    /// axis=axis)`: for axis 0 `out` contains the selected rows flattened
    /// (length `count * cols`); for axis 1 `out` is row-major with shape
    /// `(rows, sample_shape...)` flattened (length `rows * count`). `p` is
    /// validated against the population size `rows` or `cols` along the axis,
    /// matching NumPy. Out-of-bounds choice axes return
    /// [`SamplingError::ChoiceAxisOutOfBounds`] (`IndexError: tuple index out
    /// of range`) rather than `AxisOutOfBounds`, as in NumPy.
    pub fn choice_array_2d<T: Copy>(
        &mut self,
        population: &[T],
        geometry: Choice2dGeometry,
        size_dims: &[i64],
        options: ChoiceOptions<'_>,
        out: &mut [T],
        scratch: ChoiceScratch<'_>,
    ) -> Result<(), SamplingError> {
        let Choice2dGeometry { rows, cols, axis } = geometry;
        let total = rows.checked_mul(cols).ok_or(SamplingError::ShapeOverflow)?;
        if population.len() != total {
            return Err(SamplingError::ShapeMismatch {
                expected: total,
                actual: population.len(),
            });
        }
        let normalized = if axis < 0 { axis + 2 } else { axis };
        if !(0..2).contains(&normalized) {
            return Err(SamplingError::ChoiceAxisOutOfBounds);
        }
        let axis_zero = normalized == 0;
        let count = sample_count_from_dims(size_dims)?;
        let (pop_size, other_dim) = if axis_zero {
            (rows, cols)
        } else {
            (cols, rows)
        };
        let expected_out = count
            .checked_mul(other_dim)
            .ok_or(SamplingError::ShapeOverflow)?;
        if out.len() != expected_out {
            return Err(SamplingError::ShapeMismatch {
                expected: expected_out,
                actual: out.len(),
            });
        }
        if pop_size == 0 && count > 0 {
            return Err(SamplingError::EmptyPopulation);
        }
        let ChoiceScratch {
            indices: index_scratch,
            cdf,
            tail,
        } = scratch;
        if index_scratch.len() < count {
            return Err(SamplingError::ScratchTooSmall {
                needed: count,
                provided: index_scratch.len(),
            });
        }
        let indices = &mut index_scratch[..count];
        choice_indices_impl(
            self.bit_generator_mut(),
            pop_size,
            options,
            indices,
            cdf,
            tail,
        )?;
        if axis_zero {
            for (k, &row) in indices.iter().enumerate() {
                let src = &population[row * cols..(row + 1) * cols];
                let dst = &mut out[k * cols..(k + 1) * cols];
                dst.copy_from_slice(src);
            }
        } else {
            for r in 0..rows {
                let row_base = r * cols;
                let out_base = r * count;
                for (k, &col) in indices.iter().enumerate() {
                    out[out_base + k] = population[row_base + col];
                }
            }
        }
        Ok(())
    }
}
