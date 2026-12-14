//! NumPy 2.5.5 discrete sampling vectors for `choice`, `permutation`,
//! `shuffle`, and `permuted`.
//!
//! Hardcoded from `tools/numpy_oracle/vectors/sampling.json` (schema version
//! 1). All integer outputs are exact; float64 values are stored as exact IEEE
//! bit patterns. Every case verifies PCG64's final `has_uint32`/`uinteger`
//! cache fields. No Python is required at test time.

use numrust::{
    sample_count_from_dims, validate_probabilities, validate_probabilities_with_ndim,
    Choice2dGeometry, ChoiceOptions, ChoiceScratch, Generator, ProbabilityPrecision, SamplingError,
    PCG64,
};

#[derive(Clone, Copy)]
enum Values {
    I(&'static [i64]),
    F(&'static [u64]),
}

fn f64s(bits: &[u64]) -> Vec<f64> {
    bits.iter().map(|&b| f64::from_bits(b)).collect()
}

fn assert_cache(g: &Generator<PCG64>, has: bool, uint: u32, label: &str) {
    assert_eq!(g.bit_generator().has_uint32(), has, "{label}: has_uint32");
    assert_eq!(g.bit_generator().uinteger(), uint, "{label}: uinteger");
}

fn bits_of(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

#[derive(Clone, Copy)]
struct ScalarChoiceCase {
    label: &'static str,
    seed: u64,
    population: i128,
    size_dims: &'static [i64],
    replace: bool,
    shuffle: bool,
    p: Option<&'static [u64]>,
    precision: ProbabilityPrecision,
    expected: &'static [i64],
    has: bool,
    uint: u32,
}

fn run_scalar_choice(c: &ScalarChoiceCase) {
    let mut g = Generator::from_seed_u64(c.seed);
    let pop = if c.population > 0 {
        c.population as usize
    } else {
        0
    };
    let count = sample_count_from_dims(c.size_dims).unwrap_or(1);
    let mut out = vec![0usize; c.expected.len()];
    let mut indices = vec![0usize; count];
    let mut cdf = vec![0.0f64; pop];
    let mut tail = vec![0usize; pop];
    let p_vals: Option<Vec<f64>> = c.p.map(f64s);
    let options = ChoiceOptions {
        replace: c.replace,
        shuffle: c.shuffle,
        probabilities: p_vals.as_deref(),
        precision: c.precision,
    };
    let res = g.choice_range(
        c.population,
        c.size_dims,
        options,
        &mut out,
        ChoiceScratch::new(&mut indices, &mut cdf, &mut tail),
    );
    assert!(res.is_ok(), "{}: {res:?}", c.label);
    let expected: Vec<usize> = c.expected.iter().map(|&x| x as usize).collect();
    assert_eq!(out, expected, "{}: output", c.label);
    assert_cache(&g, c.has, c.uint, c.label);
}

#[derive(Clone, Copy)]
struct ArrayChoiceCase {
    label: &'static str,
    seed: u64,
    input: Values,
    rows: usize,
    cols: usize,
    axis: isize,
    size_dims: &'static [i64],
    replace: bool,
    shuffle: bool,
    p: Option<&'static [u64]>,
    precision: ProbabilityPrecision,
    output: Values,
    has: bool,
    uint: u32,
}

fn run_array_choice(c: &ArrayChoiceCase, is_2d: bool) {
    let mut g = Generator::from_seed_u64(c.seed);
    let sample_count = sample_count_from_dims(c.size_dims).unwrap();
    let p_vals: Option<Vec<f64>> = c.p.map(f64s);
    let options = ChoiceOptions {
        replace: c.replace,
        shuffle: c.shuffle,
        probabilities: p_vals.as_deref(),
        precision: c.precision,
    };
    match (c.input, c.output) {
        (Values::I(inp), Values::I(exp)) => {
            let pop = inp.len();
            let mut out = vec![0i64; exp.len()];
            let mut indices = vec![0usize; sample_count];
            let mut cdf = vec![0.0f64; pop];
            let mut tail = vec![0usize; pop];
            let res = if is_2d {
                g.choice_array_2d(
                    inp,
                    Choice2dGeometry::new(c.rows, c.cols, c.axis),
                    c.size_dims,
                    options,
                    &mut out,
                    ChoiceScratch::new(&mut indices, &mut cdf, &mut tail),
                )
            } else {
                g.choice_array_1d(
                    inp,
                    c.size_dims,
                    options,
                    &mut out,
                    ChoiceScratch::new(&mut indices, &mut cdf, &mut tail),
                )
            };
            assert!(res.is_ok(), "{}: {res:?}", c.label);
            assert_eq!(out, exp, "{}: output", c.label);
        }
        (Values::F(inp), Values::F(exp)) => {
            let pop = inp.len();
            let input = f64s(inp);
            let mut out = vec![0.0f64; exp.len()];
            let mut indices = vec![0usize; sample_count];
            let mut cdf = vec![0.0f64; pop];
            let mut tail = vec![0usize; pop];
            let res = if is_2d {
                g.choice_array_2d(
                    &input,
                    Choice2dGeometry::new(c.rows, c.cols, c.axis),
                    c.size_dims,
                    options,
                    &mut out,
                    ChoiceScratch::new(&mut indices, &mut cdf, &mut tail),
                )
            } else {
                g.choice_array_1d(
                    &input,
                    c.size_dims,
                    options,
                    &mut out,
                    ChoiceScratch::new(&mut indices, &mut cdf, &mut tail),
                )
            };
            assert!(res.is_ok(), "{}: {res:?}", c.label);
            assert_eq!(bits_of(&out), exp, "{}: output bits", c.label);
        }
        _ => panic!("{}: mismatched input/output dtype", c.label),
    }
    assert_cache(&g, c.has, c.uint, c.label);
}

const SCALAR_CHOICE_CASES: &[ScalarChoiceCase] = &[
    ScalarChoiceCase {
        label: "seed0_pop5_size_none_replace",
        seed: 0,
        population: 5i128,
        size_dims: &[],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64],
        has: true,
        uint: 0xA30FEBCF,
    },
    ScalarChoiceCase {
        label: "seed0_pop5_size0_replace",
        seed: 0,
        population: 5i128,
        size_dims: &[0i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed0_pop5_size3_replace",
        seed: 0,
        population: 5i128,
        size_dims: &[3i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 3i64, 2i64],
        has: true,
        uint: 0x4510BDF8,
    },
    ScalarChoiceCase {
        label: "seed0_pop5_size3_no_replace_shuffle",
        seed: 0,
        population: 5i128,
        size_dims: &[3i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[3i64, 4i64, 2i64],
        has: true,
        uint: 0x0A7D3DA9,
    },
    ScalarChoiceCase {
        label: "seed0_pop5_size3_no_replace_noshuffle",
        seed: 0,
        population: 5i128,
        size_dims: &[3i64],
        replace: false,
        shuffle: false,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[2i64, 3i64, 4i64],
        has: true,
        uint: 0x4510BDF8,
    },
    ScalarChoiceCase {
        label: "seed0_pop5_size5_full_no_replace_shuffle",
        seed: 0,
        population: 5i128,
        size_dims: &[5i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 2i64, 3i64, 0i64, 1i64],
        has: false,
        uint: 0x043B27B6,
    },
    ScalarChoiceCase {
        label: "seed0_pop5_size5_full_no_replace_noshuffle",
        seed: 0,
        population: 5i128,
        size_dims: &[5i64],
        replace: false,
        shuffle: false,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[0i64, 1i64, 2i64, 3i64, 4i64],
        has: false,
        uint: 0x4510BDF8,
    },
    ScalarChoiceCase {
        label: "seed0_pop1_size1_no_replace",
        seed: 0,
        population: 1i128,
        size_dims: &[1i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[0i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed0_pop10_size2x3_replace",
        seed: 0,
        population: 10i128,
        size_dims: &[2i64, 3i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[8i64, 6i64, 5i64, 2i64, 3i64, 0i64],
        has: false,
        uint: 0x0A7D3DA9,
    },
    ScalarChoiceCase {
        label: "seed0_pop10_size2x3_no_replace",
        seed: 0,
        population: 10i128,
        size_dims: &[2i64, 3i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[2i64, 3i64, 6i64, 8i64, 0i64, 4i64],
        has: true,
        uint: 0xE9AA5979,
    },
    ScalarChoiceCase {
        label: "seed0_pop5_size_empty_tuple_replace",
        seed: 0,
        population: 5i128,
        size_dims: &[],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64],
        has: true,
        uint: 0xA30FEBCF,
    },
    ScalarChoiceCase {
        label: "seed0_pop0_size0_replace",
        seed: 0,
        population: 0i128,
        size_dims: &[0i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed0_pop0_size0_no_replace",
        seed: 0,
        population: 0i128,
        size_dims: &[0i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed0_pop_neg1_size0_replace",
        seed: 0,
        population: -1i128,
        size_dims: &[0i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed1_pop5_size_none_replace",
        seed: 1,
        population: 5i128,
        size_dims: &[],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[2i64],
        has: true,
        uint: 0x8306BDF3,
    },
    ScalarChoiceCase {
        label: "seed1_pop5_size0_replace",
        seed: 1,
        population: 5i128,
        size_dims: &[0i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed1_pop5_size3_replace",
        seed: 1,
        population: 5i128,
        size_dims: &[3i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[2i64, 2i64, 3i64],
        has: true,
        uint: 0xF35196BB,
    },
    ScalarChoiceCase {
        label: "seed1_pop5_size3_no_replace_shuffle",
        seed: 1,
        population: 5i128,
        size_dims: &[3i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[2i64, 1i64, 3i64],
        has: true,
        uint: 0x24E7A4F6,
    },
    ScalarChoiceCase {
        label: "seed1_pop5_size3_no_replace_noshuffle",
        seed: 1,
        population: 5i128,
        size_dims: &[3i64],
        replace: false,
        shuffle: false,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[1i64, 2i64, 3i64],
        has: true,
        uint: 0xF35196BB,
    },
    ScalarChoiceCase {
        label: "seed1_pop5_size5_full_no_replace_shuffle",
        seed: 1,
        population: 5i128,
        size_dims: &[5i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[3i64, 1i64, 2i64, 4i64, 0i64],
        has: false,
        uint: 0xF2DAB0AE,
    },
    ScalarChoiceCase {
        label: "seed1_pop5_size5_full_no_replace_noshuffle",
        seed: 1,
        population: 5i128,
        size_dims: &[5i64],
        replace: false,
        shuffle: false,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[0i64, 1i64, 2i64, 3i64, 4i64],
        has: false,
        uint: 0xF35196BB,
    },
    ScalarChoiceCase {
        label: "seed1_pop1_size1_no_replace",
        seed: 1,
        population: 1i128,
        size_dims: &[1i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[0i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed1_pop10_size2x3_replace",
        seed: 1,
        population: 10i128,
        size_dims: &[2i64, 3i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 5i64, 7i64, 9i64, 0i64, 1i64],
        has: false,
        uint: 0x24E7A4F6,
    },
    ScalarChoiceCase {
        label: "seed1_pop10_size2x3_no_replace",
        seed: 1,
        population: 10i128,
        size_dims: &[2i64, 3i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[5i64, 3i64, 7i64, 2i64, 1i64, 0i64],
        has: true,
        uint: 0x6C5F1F45,
    },
    ScalarChoiceCase {
        label: "seed1_pop5_size_empty_tuple_replace",
        seed: 1,
        population: 5i128,
        size_dims: &[],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[2i64],
        has: true,
        uint: 0x8306BDF3,
    },
    ScalarChoiceCase {
        label: "seed1_pop0_size0_replace",
        seed: 1,
        population: 0i128,
        size_dims: &[0i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed1_pop0_size0_no_replace",
        seed: 1,
        population: 0i128,
        size_dims: &[0i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed1_pop_neg1_size0_replace",
        seed: 1,
        population: -1i128,
        size_dims: &[0i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed42_pop5_size_none_replace",
        seed: 42,
        population: 5i128,
        size_dims: &[],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[0i64],
        has: true,
        uint: 0xC621FBCD,
    },
    ScalarChoiceCase {
        label: "seed42_pop5_size0_replace",
        seed: 42,
        population: 5i128,
        size_dims: &[0i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed42_pop5_size3_replace",
        seed: 42,
        population: 5i128,
        size_dims: &[3i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[0i64, 3i64, 3i64],
        has: true,
        uint: 0x705A5661,
    },
    ScalarChoiceCase {
        label: "seed42_pop5_size3_no_replace_shuffle",
        seed: 42,
        population: 5i128,
        size_dims: &[3i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 0i64, 3i64],
        has: true,
        uint: 0xDBCD12C2,
    },
    ScalarChoiceCase {
        label: "seed42_pop5_size3_no_replace_noshuffle",
        seed: 42,
        population: 5i128,
        size_dims: &[3i64],
        replace: false,
        shuffle: false,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[0i64, 3i64, 4i64],
        has: true,
        uint: 0x705A5661,
    },
    ScalarChoiceCase {
        label: "seed42_pop5_size5_full_no_replace_shuffle",
        seed: 42,
        population: 5i128,
        size_dims: &[5i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 1i64, 0i64, 3i64, 2i64],
        has: false,
        uint: 0xB286B60E,
    },
    ScalarChoiceCase {
        label: "seed42_pop5_size5_full_no_replace_noshuffle",
        seed: 42,
        population: 5i128,
        size_dims: &[5i64],
        replace: false,
        shuffle: false,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[0i64, 1i64, 2i64, 3i64, 4i64],
        has: false,
        uint: 0x705A5661,
    },
    ScalarChoiceCase {
        label: "seed42_pop1_size1_no_replace",
        seed: 42,
        population: 1i128,
        size_dims: &[1i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[0i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed42_pop10_size2x3_replace",
        seed: 42,
        population: 10i128,
        size_dims: &[2i64, 3i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[0i64, 7i64, 6i64, 4i64, 4i64, 8i64],
        has: false,
        uint: 0xDBCD12C2,
    },
    ScalarChoiceCase {
        label: "seed42_pop10_size2x3_no_replace",
        seed: 42,
        population: 10i128,
        size_dims: &[2i64, 3i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[6i64, 4i64, 8i64, 9i64, 3i64, 0i64],
        has: true,
        uint: 0xF9C262ED,
    },
    ScalarChoiceCase {
        label: "seed42_pop5_size_empty_tuple_replace",
        seed: 42,
        population: 5i128,
        size_dims: &[],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[0i64],
        has: true,
        uint: 0xC621FBCD,
    },
    ScalarChoiceCase {
        label: "seed42_pop0_size0_replace",
        seed: 42,
        population: 0i128,
        size_dims: &[0i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed42_pop0_size0_no_replace",
        seed: 42,
        population: 0i128,
        size_dims: &[0i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed42_pop_neg1_size0_replace",
        seed: 42,
        population: -1i128,
        size_dims: &[0i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed1234_pop5_size_none_replace",
        seed: 1234,
        population: 5i128,
        size_dims: &[],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64],
        has: true,
        uint: 0xFA08FEF3,
    },
    ScalarChoiceCase {
        label: "seed1234_pop5_size0_replace",
        seed: 1234,
        population: 5i128,
        size_dims: &[0i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed1234_pop5_size3_replace",
        seed: 1234,
        population: 5i128,
        size_dims: &[3i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 4i64, 4i64],
        has: true,
        uint: 0x615481F7,
    },
    ScalarChoiceCase {
        label: "seed1234_pop5_size3_no_replace_shuffle",
        seed: 1234,
        population: 5i128,
        size_dims: &[3i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 2i64, 3i64],
        has: true,
        uint: 0xEC59DD7C,
    },
    ScalarChoiceCase {
        label: "seed1234_pop5_size3_no_replace_noshuffle",
        seed: 1234,
        population: 5i128,
        size_dims: &[3i64],
        replace: false,
        shuffle: false,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[2i64, 3i64, 4i64],
        has: true,
        uint: 0x615481F7,
    },
    ScalarChoiceCase {
        label: "seed1234_pop5_size5_full_no_replace_shuffle",
        seed: 1234,
        population: 5i128,
        size_dims: &[5i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[1i64, 2i64, 4i64, 3i64, 0i64],
        has: false,
        uint: 0x42FE4652,
    },
    ScalarChoiceCase {
        label: "seed1234_pop5_size5_full_no_replace_noshuffle",
        seed: 1234,
        population: 5i128,
        size_dims: &[5i64],
        replace: false,
        shuffle: false,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[0i64, 1i64, 2i64, 3i64, 4i64],
        has: false,
        uint: 0x615481F7,
    },
    ScalarChoiceCase {
        label: "seed1234_pop1_size1_no_replace",
        seed: 1234,
        population: 1i128,
        size_dims: &[1i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[0i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed1234_pop10_size2x3_replace",
        seed: 1234,
        population: 10i128,
        size_dims: &[2i64, 3i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[9i64, 9i64, 9i64, 3i64, 1i64, 9i64],
        has: false,
        uint: 0xEC59DD7C,
    },
    ScalarChoiceCase {
        label: "seed1234_pop10_size2x3_no_replace",
        seed: 1234,
        population: 10i128,
        size_dims: &[2i64, 3i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[6i64, 1i64, 3i64, 9i64, 5i64, 4i64],
        has: true,
        uint: 0x1E3B3A1F,
    },
    ScalarChoiceCase {
        label: "seed1234_pop5_size_empty_tuple_replace",
        seed: 1234,
        population: 5i128,
        size_dims: &[],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64],
        has: true,
        uint: 0xFA08FEF3,
    },
    ScalarChoiceCase {
        label: "seed1234_pop0_size0_replace",
        seed: 1234,
        population: 0i128,
        size_dims: &[0i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed1234_pop0_size0_no_replace",
        seed: 1234,
        population: 0i128,
        size_dims: &[0i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed1234_pop_neg1_size0_replace",
        seed: 1234,
        population: -1i128,
        size_dims: &[0i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed0_p5_skew_size_none_replace",
        seed: 0,
        population: 5i128,
        size_dims: &[],
        replace: true,
        shuffle: true,
        p: Some(&[
            0x3FA999999999999A,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FE6666666666666,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed0_p5_skew_size0_replace",
        seed: 0,
        population: 5i128,
        size_dims: &[0i64],
        replace: true,
        shuffle: true,
        p: Some(&[
            0x3FA999999999999A,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FE6666666666666,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed0_p5_skew_size3_replace",
        seed: 0,
        population: 5i128,
        size_dims: &[3i64],
        replace: true,
        shuffle: true,
        p: Some(&[
            0x3FA999999999999A,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FE6666666666666,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 3i64, 0i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed0_p5_skew_size6_replace",
        seed: 0,
        population: 5i128,
        size_dims: &[6i64],
        replace: true,
        shuffle: true,
        p: Some(&[
            0x3FA999999999999A,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FE6666666666666,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 3i64, 0i64, 0i64, 4i64, 4i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed0_p5_skew_size2x3_replace",
        seed: 0,
        population: 5i128,
        size_dims: &[2i64, 3i64],
        replace: true,
        shuffle: true,
        p: Some(&[
            0x3FA999999999999A,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FE6666666666666,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 3i64, 0i64, 0i64, 4i64, 4i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed0_p5_skew_size3_no_replace_shuffle",
        seed: 0,
        population: 5i128,
        size_dims: &[3i64],
        replace: false,
        shuffle: true,
        p: Some(&[
            0x3FA999999999999A,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FE6666666666666,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 3i64, 0i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed0_p5_skew_size3_no_replace_noshuffle",
        seed: 0,
        population: 5i128,
        size_dims: &[3i64],
        replace: false,
        shuffle: false,
        p: Some(&[
            0x3FA999999999999A,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FE6666666666666,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 3i64, 0i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed0_p5_skew_size5_full_no_replace_shuffle",
        seed: 0,
        population: 5i128,
        size_dims: &[5i64],
        replace: false,
        shuffle: true,
        p: Some(&[
            0x3FA999999999999A,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FE6666666666666,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 3i64, 0i64, 2i64, 1i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed0_p5_zeros_size2_no_replace",
        seed: 0,
        population: 5i128,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: Some(&[
            0x3FE0000000000000,
            0x0000000000000000,
            0x0000000000000000,
            0x3FD0000000000000,
            0x3FD0000000000000,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[3i64, 0i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed0_p5_zeros_size3_no_replace",
        seed: 0,
        population: 5i128,
        size_dims: &[3i64],
        replace: false,
        shuffle: true,
        p: Some(&[
            0x3FE0000000000000,
            0x0000000000000000,
            0x0000000000000000,
            0x3FD0000000000000,
            0x3FD0000000000000,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[3i64, 0i64, 4i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed0_p10_size5_no_replace",
        seed: 0,
        population: 10i128,
        size_dims: &[5i64],
        replace: false,
        shuffle: true,
        p: Some(&[
            0x3F847AE147AE147B,
            0x3FA47AE147AE147B,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FC3333333333333,
            0x3FC3333333333333,
            0x3FC999999999999A,
            0x3FB999999999999A,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[7i64, 4i64, 1i64, 8i64, 9i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed1_p5_skew_size_none_replace",
        seed: 1,
        population: 5i128,
        size_dims: &[],
        replace: true,
        shuffle: true,
        p: Some(&[
            0x3FA999999999999A,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FE6666666666666,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed1_p5_skew_size0_replace",
        seed: 1,
        population: 5i128,
        size_dims: &[0i64],
        replace: true,
        shuffle: true,
        p: Some(&[
            0x3FA999999999999A,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FE6666666666666,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed1_p5_skew_size3_replace",
        seed: 1,
        population: 5i128,
        size_dims: &[3i64],
        replace: true,
        shuffle: true,
        p: Some(&[
            0x3FA999999999999A,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FE6666666666666,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 4i64, 2i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed1_p5_skew_size6_replace",
        seed: 1,
        population: 5i128,
        size_dims: &[6i64],
        replace: true,
        shuffle: true,
        p: Some(&[
            0x3FA999999999999A,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FE6666666666666,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 4i64, 2i64, 4i64, 4i64, 4i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed1_p5_skew_size2x3_replace",
        seed: 1,
        population: 5i128,
        size_dims: &[2i64, 3i64],
        replace: true,
        shuffle: true,
        p: Some(&[
            0x3FA999999999999A,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FE6666666666666,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 4i64, 2i64, 4i64, 4i64, 4i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed1_p5_skew_size3_no_replace_shuffle",
        seed: 1,
        population: 5i128,
        size_dims: &[3i64],
        replace: false,
        shuffle: true,
        p: Some(&[
            0x3FA999999999999A,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FE6666666666666,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 2i64, 3i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed1_p5_skew_size3_no_replace_noshuffle",
        seed: 1,
        population: 5i128,
        size_dims: &[3i64],
        replace: false,
        shuffle: false,
        p: Some(&[
            0x3FA999999999999A,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FE6666666666666,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 2i64, 3i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed1_p5_skew_size5_full_no_replace_shuffle",
        seed: 1,
        population: 5i128,
        size_dims: &[5i64],
        replace: false,
        shuffle: true,
        p: Some(&[
            0x3FA999999999999A,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FE6666666666666,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 2i64, 1i64, 3i64, 0i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed1_p5_zeros_size2_no_replace",
        seed: 1,
        population: 5i128,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: Some(&[
            0x3FE0000000000000,
            0x0000000000000000,
            0x0000000000000000,
            0x3FD0000000000000,
            0x3FD0000000000000,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[3i64, 4i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed1_p5_zeros_size3_no_replace",
        seed: 1,
        population: 5i128,
        size_dims: &[3i64],
        replace: false,
        shuffle: true,
        p: Some(&[
            0x3FE0000000000000,
            0x0000000000000000,
            0x0000000000000000,
            0x3FD0000000000000,
            0x3FD0000000000000,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[3i64, 4i64, 0i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed1_p10_size5_no_replace",
        seed: 1,
        population: 10i128,
        size_dims: &[5i64],
        replace: false,
        shuffle: true,
        p: Some(&[
            0x3F847AE147AE147B,
            0x3FA47AE147AE147B,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FC3333333333333,
            0x3FC3333333333333,
            0x3FC999999999999A,
            0x3FB999999999999A,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[6i64, 9i64, 3i64, 5i64, 7i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed42_p5_skew_size_none_replace",
        seed: 42,
        population: 5i128,
        size_dims: &[],
        replace: true,
        shuffle: true,
        p: Some(&[
            0x3FA999999999999A,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FE6666666666666,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed42_p5_skew_size0_replace",
        seed: 42,
        population: 5i128,
        size_dims: &[0i64],
        replace: true,
        shuffle: true,
        p: Some(&[
            0x3FA999999999999A,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FE6666666666666,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed42_p5_skew_size3_replace",
        seed: 42,
        population: 5i128,
        size_dims: &[3i64],
        replace: true,
        shuffle: true,
        p: Some(&[
            0x3FA999999999999A,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FE6666666666666,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 4i64, 4i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed42_p5_skew_size6_replace",
        seed: 42,
        population: 5i128,
        size_dims: &[6i64],
        replace: true,
        shuffle: true,
        p: Some(&[
            0x3FA999999999999A,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FE6666666666666,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 4i64, 4i64, 4i64, 1i64, 4i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed42_p5_skew_size2x3_replace",
        seed: 42,
        population: 5i128,
        size_dims: &[2i64, 3i64],
        replace: true,
        shuffle: true,
        p: Some(&[
            0x3FA999999999999A,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FE6666666666666,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 4i64, 4i64, 4i64, 1i64, 4i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed42_p5_skew_size3_no_replace_shuffle",
        seed: 42,
        population: 5i128,
        size_dims: &[3i64],
        replace: false,
        shuffle: true,
        p: Some(&[
            0x3FA999999999999A,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FE6666666666666,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 3i64, 0i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed42_p5_skew_size3_no_replace_noshuffle",
        seed: 42,
        population: 5i128,
        size_dims: &[3i64],
        replace: false,
        shuffle: false,
        p: Some(&[
            0x3FA999999999999A,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FE6666666666666,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 3i64, 0i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed42_p5_skew_size5_full_no_replace_shuffle",
        seed: 42,
        population: 5i128,
        size_dims: &[5i64],
        replace: false,
        shuffle: true,
        p: Some(&[
            0x3FA999999999999A,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FE6666666666666,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 1i64, 3i64, 0i64, 2i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed42_p5_zeros_size2_no_replace",
        seed: 42,
        population: 5i128,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: Some(&[
            0x3FE0000000000000,
            0x0000000000000000,
            0x0000000000000000,
            0x3FD0000000000000,
            0x3FD0000000000000,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 0i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed42_p5_zeros_size3_no_replace",
        seed: 42,
        population: 5i128,
        size_dims: &[3i64],
        replace: false,
        shuffle: true,
        p: Some(&[
            0x3FE0000000000000,
            0x0000000000000000,
            0x0000000000000000,
            0x3FD0000000000000,
            0x3FD0000000000000,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 0i64, 3i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed42_p10_size5_no_replace",
        seed: 42,
        population: 10i128,
        size_dims: &[5i64],
        replace: false,
        shuffle: true,
        p: Some(&[
            0x3F847AE147AE147B,
            0x3FA47AE147AE147B,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FC3333333333333,
            0x3FC3333333333333,
            0x3FC999999999999A,
            0x3FB999999999999A,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[8i64, 6i64, 7i64, 2i64, 9i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed1234_p5_skew_size_none_replace",
        seed: 1234,
        population: 5i128,
        size_dims: &[],
        replace: true,
        shuffle: true,
        p: Some(&[
            0x3FA999999999999A,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FE6666666666666,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed1234_p5_skew_size0_replace",
        seed: 1234,
        population: 5i128,
        size_dims: &[0i64],
        replace: true,
        shuffle: true,
        p: Some(&[
            0x3FA999999999999A,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FE6666666666666,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed1234_p5_skew_size3_replace",
        seed: 1234,
        population: 5i128,
        size_dims: &[3i64],
        replace: true,
        shuffle: true,
        p: Some(&[
            0x3FA999999999999A,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FE6666666666666,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 4i64, 4i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed1234_p5_skew_size6_replace",
        seed: 1234,
        population: 5i128,
        size_dims: &[6i64],
        replace: true,
        shuffle: true,
        p: Some(&[
            0x3FA999999999999A,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FE6666666666666,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 4i64, 4i64, 3i64, 4i64, 2i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed1234_p5_skew_size2x3_replace",
        seed: 1234,
        population: 5i128,
        size_dims: &[2i64, 3i64],
        replace: true,
        shuffle: true,
        p: Some(&[
            0x3FA999999999999A,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FE6666666666666,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 4i64, 4i64, 3i64, 4i64, 2i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed1234_p5_skew_size3_no_replace_shuffle",
        seed: 1234,
        population: 5i128,
        size_dims: &[3i64],
        replace: false,
        shuffle: true,
        p: Some(&[
            0x3FA999999999999A,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FE6666666666666,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 1i64, 0i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed1234_p5_skew_size3_no_replace_noshuffle",
        seed: 1234,
        population: 5i128,
        size_dims: &[3i64],
        replace: false,
        shuffle: false,
        p: Some(&[
            0x3FA999999999999A,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FE6666666666666,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 1i64, 0i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed1234_p5_skew_size5_full_no_replace_shuffle",
        seed: 1234,
        population: 5i128,
        size_dims: &[5i64],
        replace: false,
        shuffle: true,
        p: Some(&[
            0x3FA999999999999A,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FE6666666666666,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 3i64, 0i64, 1i64, 2i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed1234_p5_zeros_size2_no_replace",
        seed: 1234,
        population: 5i128,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: Some(&[
            0x3FE0000000000000,
            0x0000000000000000,
            0x0000000000000000,
            0x3FD0000000000000,
            0x3FD0000000000000,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 0i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed1234_p5_zeros_size3_no_replace",
        seed: 1234,
        population: 5i128,
        size_dims: &[3i64],
        replace: false,
        shuffle: true,
        p: Some(&[
            0x3FE0000000000000,
            0x0000000000000000,
            0x0000000000000000,
            0x3FD0000000000000,
            0x3FD0000000000000,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 0i64, 3i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed1234_p10_size5_no_replace",
        seed: 1234,
        population: 10i128,
        size_dims: &[5i64],
        replace: false,
        shuffle: true,
        p: Some(&[
            0x3F847AE147AE147B,
            0x3FA47AE147AE147B,
            0x3FA999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FB999999999999A,
            0x3FC3333333333333,
            0x3FC3333333333333,
            0x3FC999999999999A,
            0x3FB999999999999A,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[9i64, 5i64, 4i64, 2i64, 3i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed0_p4_tol_low_size2_replace",
        seed: 0,
        population: 4i128,
        size_dims: &[2i64],
        replace: true,
        shuffle: true,
        p: Some(&[
            0x3FD0000000000000,
            0x3FD0000000000000,
            0x3FD0000000000000,
            0x3FCFFFFFE000A36C,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[2i64, 1i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed0_p4_tol_low_size2_no_replace",
        seed: 0,
        population: 4i128,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: Some(&[
            0x3FD0000000000000,
            0x3FD0000000000000,
            0x3FD0000000000000,
            0x3FCFFFFFE000A36C,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[2i64, 1i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed0_p4_tol_high_size2_replace",
        seed: 0,
        population: 4i128,
        size_dims: &[2i64],
        replace: true,
        shuffle: true,
        p: Some(&[
            0x3FD0000000000000,
            0x3FD0000000000000,
            0x3FD0000000000000,
            0x3FD000000FFFAE4A,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[2i64, 1i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed0_p4_tol_high_size2_no_replace",
        seed: 0,
        population: 4i128,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: Some(&[
            0x3FD0000000000000,
            0x3FD0000000000000,
            0x3FD0000000000000,
            0x3FD000000FFFAE4A,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[2i64, 1i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed0_p5_f32_tol_size2_replace",
        seed: 0,
        population: 5i128,
        size_dims: &[2i64],
        replace: true,
        shuffle: true,
        p: Some(&[
            0x3FC99CE080000000,
            0x3FC99999A0000000,
            0x3FC99999A0000000,
            0x3FC99999A0000000,
            0x3FC99999A0000000,
        ]),
        precision: ProbabilityPrecision::Float32,
        expected: &[3i64, 1i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed0_p5_f32_tol_size2_no_replace",
        seed: 0,
        population: 5i128,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: Some(&[
            0x3FC99CE080000000,
            0x3FC99999A0000000,
            0x3FC99999A0000000,
            0x3FC99999A0000000,
            0x3FC99999A0000000,
        ]),
        precision: ProbabilityPrecision::Float32,
        expected: &[3i64, 1i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed0_p5_negzero_size2_replace",
        seed: 0,
        population: 5i128,
        size_dims: &[2i64],
        replace: true,
        shuffle: true,
        p: Some(&[
            0x8000000000000000,
            0x3FD0000000000000,
            0x3FD0000000000000,
            0x3FD0000000000000,
            0x3FD0000000000000,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[3i64, 2i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed42_p4_tol_low_size2_replace",
        seed: 42,
        population: 4i128,
        size_dims: &[2i64],
        replace: true,
        shuffle: true,
        p: Some(&[
            0x3FD0000000000000,
            0x3FD0000000000000,
            0x3FD0000000000000,
            0x3FCFFFFFE000A36C,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[3i64, 1i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed42_p4_tol_low_size2_no_replace",
        seed: 42,
        population: 4i128,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: Some(&[
            0x3FD0000000000000,
            0x3FD0000000000000,
            0x3FD0000000000000,
            0x3FCFFFFFE000A36C,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[3i64, 1i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed42_p4_tol_high_size2_replace",
        seed: 42,
        population: 4i128,
        size_dims: &[2i64],
        replace: true,
        shuffle: true,
        p: Some(&[
            0x3FD0000000000000,
            0x3FD0000000000000,
            0x3FD0000000000000,
            0x3FD000000FFFAE4A,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[3i64, 1i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed42_p4_tol_high_size2_no_replace",
        seed: 42,
        population: 4i128,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: Some(&[
            0x3FD0000000000000,
            0x3FD0000000000000,
            0x3FD0000000000000,
            0x3FD000000FFFAE4A,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[3i64, 1i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed42_p5_f32_tol_size2_replace",
        seed: 42,
        population: 5i128,
        size_dims: &[2i64],
        replace: true,
        shuffle: true,
        p: Some(&[
            0x3FC99CE080000000,
            0x3FC99999A0000000,
            0x3FC99999A0000000,
            0x3FC99999A0000000,
            0x3FC99999A0000000,
        ]),
        precision: ProbabilityPrecision::Float32,
        expected: &[3i64, 2i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed42_p5_f32_tol_size2_no_replace",
        seed: 42,
        population: 5i128,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: Some(&[
            0x3FC99CE080000000,
            0x3FC99999A0000000,
            0x3FC99999A0000000,
            0x3FC99999A0000000,
            0x3FC99999A0000000,
        ]),
        precision: ProbabilityPrecision::Float32,
        expected: &[3i64, 2i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed42_p5_negzero_size2_replace",
        seed: 42,
        population: 5i128,
        size_dims: &[2i64],
        replace: true,
        shuffle: true,
        p: Some(&[
            0x8000000000000000,
            0x3FD0000000000000,
            0x3FD0000000000000,
            0x3FD0000000000000,
            0x3FD0000000000000,
        ]),
        precision: ProbabilityPrecision::Float64,
        expected: &[4i64, 2i64],
        has: false,
        uint: 0x00000000,
    },
    ScalarChoiceCase {
        label: "seed0_pop10001_size250_no_replace_shuffle",
        seed: 0,
        population: 10001i128,
        size_dims: &[250i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[
            2524i64, 7426i64, 5484i64, 1375i64, 9424i64, 8520i64, 4198i64, 2207i64, 3360i64,
            6346i64, 651i64, 6098i64, 8214i64, 4832i64, 645i64, 2616i64, 9075i64, 8779i64, 5009i64,
            9807i64, 7406i64, 892i64, 156i64, 3032i64, 7031i64, 9067i64, 277i64, 4905i64, 6008i64,
            1792i64, 9821i64, 7966i64, 396i64, 6771i64, 9110i64, 1455i64, 4333i64, 6432i64,
            5276i64, 4175i64, 2605i64, 9508i64, 9045i64, 1367i64, 7855i64, 8745i64, 2276i64,
            3202i64, 4703i64, 9907i64, 8060i64, 3762i64, 8724i64, 3600i64, 9537i64, 5068i64,
            1459i64, 3534i64, 9390i64, 8117i64, 9627i64, 808i64, 8475i64, 1170i64, 144i64, 9975i64,
            9503i64, 6561i64, 9107i64, 9529i64, 7160i64, 1300i64, 1129i64, 1814i64, 9158i64,
            9084i64, 6989i64, 7364i64, 7219i64, 2770i64, 4076i64, 764i64, 7727i64, 2264i64,
            5206i64, 4133i64, 4893i64, 4009i64, 7456i64, 8216i64, 4527i64, 160i64, 9341i64,
            5943i64, 9797i64, 3442i64, 6107i64, 9310i64, 4188i64, 490i64, 4924i64, 1928i64,
            9406i64, 4673i64, 4340i64, 4039i64, 9139i64, 7532i64, 6203i64, 5029i64, 1040i64,
            6277i64, 3601i64, 479i64, 9294i64, 7481i64, 1968i64, 8787i64, 6632i64, 8904i64,
            2948i64, 8875i64, 5730i64, 6153i64, 896i64, 9348i64, 1960i64, 9845i64, 3996i64,
            5633i64, 514i64, 7580i64, 2279i64, 6972i64, 7872i64, 8848i64, 4452i64, 8504i64,
            1486i64, 5673i64, 3324i64, 6640i64, 579i64, 784i64, 8673i64, 7835i64, 2369i64, 3132i64,
            7792i64, 3968i64, 8244i64, 3734i64, 832i64, 480i64, 6173i64, 7075i64, 2250i64, 2615i64,
            8822i64, 3252i64, 3881i64, 7540i64, 3350i64, 5001i64, 5893i64, 9926i64, 3192i64,
            2525i64, 5669i64, 6674i64, 3550i64, 5272i64, 9269i64, 723i64, 8829i64, 7135i64,
            4823i64, 4199i64, 3080i64, 3728i64, 5217i64, 8398i64, 7167i64, 5751i64, 1342i64,
            8696i64, 3865i64, 6997i64, 6843i64, 8353i64, 6466i64, 9446i64, 6817i64, 3774i64,
            9755i64, 8007i64, 9920i64, 4585i64, 3817i64, 7603i64, 6124i64, 2560i64, 6442i64,
            5232i64, 6676i64, 82i64, 1237i64, 53i64, 282i64, 4016i64, 4210i64, 4792i64, 2986i64,
            801i64, 5396i64, 220i64, 8604i64, 890i64, 9992i64, 8441i64, 7276i64, 7628i64, 334i64,
            5529i64, 8553i64, 3932i64, 27i64, 6694i64, 8142i64, 2768i64, 9333i64, 5589i64, 5427i64,
            6313i64, 7284i64, 9694i64, 6059i64, 5030i64, 9118i64, 6488i64, 8126i64, 1751i64,
            165i64, 752i64, 409i64, 3077i64, 2697i64, 5110i64, 6369i64, 8507i64,
        ],
        has: false,
        uint: 0x4244F331,
    },
    ScalarChoiceCase {
        label: "seed0_pop10001_size501_no_replace_noshuffle",
        seed: 0,
        population: 10001i128,
        size_dims: &[501i64],
        replace: false,
        shuffle: false,
        p: None,
        precision: ProbabilityPrecision::Float64,
        expected: &[
            802i64, 7934i64, 5199i64, 620i64, 8390i64, 8685i64, 4615i64, 6228i64, 7262i64, 5733i64,
            4184i64, 7738i64, 7929i64, 4578i64, 6160i64, 7621i64, 411i64, 9166i64, 2434i64,
            1741i64, 4795i64, 9414i64, 4976i64, 4655i64, 9090i64, 7698i64, 7001i64, 1879i64,
            2516i64, 5515i64, 537i64, 884i64, 2143i64, 7528i64, 6550i64, 4839i64, 7099i64, 4390i64,
            233i64, 6781i64, 1070i64, 3034i64, 3407i64, 6430i64, 2484i64, 1561i64, 381i64, 4741i64,
            9409i64, 6055i64, 6424i64, 8299i64, 2014i64, 671i64, 1242i64, 702i64, 5675i64, 1217i64,
            2648i64, 8750i64, 8846i64, 7323i64, 1291i64, 8728i64, 5737i64, 4518i64, 2210i64,
            8357i64, 9372i64, 3781i64, 3045i64, 840i64, 2594i64, 6949i64, 6790i64, 602i64, 8903i64,
            3716i64, 6514i64, 1697i64, 3021i64, 7129i64, 5318i64, 4791i64, 4816i64, 692i64, 839i64,
            9227i64, 8480i64, 5775i64, 8828i64, 5541i64, 6325i64, 1871i64, 5561i64, 6453i64,
            3473i64, 1799i64, 7664i64, 3068i64, 9272i64, 5663i64, 9692i64, 9395i64, 7122i64,
            7422i64, 5222i64, 61i64, 4296i64, 5491i64, 344i64, 9438i64, 5050i64, 855i64, 2947i64,
            5033i64, 7230i64, 5059i64, 7523i64, 1867i64, 7175i64, 5564i64, 6837i64, 5402i64,
            5558i64, 8762i64, 8600i64, 3808i64, 6551i64, 1608i64, 7905i64, 6883i64, 457i64,
            6455i64, 1011i64, 1361i64, 5421i64, 2382i64, 9604i64, 8297i64, 6058i64, 7214i64,
            9276i64, 8927i64, 5462i64, 9244i64, 5082i64, 6443i64, 2642i64, 7839i64, 9908i64,
            8494i64, 2625i64, 1763i64, 617i64, 3050i64, 7113i64, 9608i64, 5546i64, 3325i64,
            6140i64, 4934i64, 1588i64, 8516i64, 6172i64, 8342i64, 4929i64, 2608i64, 9511i64,
            9963i64, 77i64, 7502i64, 6700i64, 9942i64, 4755i64, 4730i64, 3040i64, 4159i64, 4172i64,
            3685i64, 4613i64, 575i64, 3949i64, 8374i64, 357i64, 1228i64, 7609i64, 9143i64, 6146i64,
            6808i64, 9210i64, 2654i64, 5080i64, 6326i64, 2508i64, 762i64, 1063i64, 3540i64, 991i64,
            96i64, 1099i64, 8050i64, 8343i64, 4030i64, 7665i64, 7985i64, 5759i64, 418i64, 9135i64,
            8835i64, 404i64, 3948i64, 7956i64, 1413i64, 9176i64, 8241i64, 249i64, 5771i64, 2249i64,
            5371i64, 797i64, 3591i64, 6192i64, 9326i64, 6907i64, 6093i64, 8029i64, 7958i64,
            4784i64, 4017i64, 4402i64, 2806i64, 4425i64, 5455i64, 594i64, 7883i64, 7440i64,
            5395i64, 8359i64, 5708i64, 7812i64, 2808i64, 7584i64, 1213i64, 1222i64, 2201i64,
            2130i64, 8657i64, 2043i64, 2356i64, 2658i64, 2524i64, 7426i64, 5484i64, 1375i64,
            9424i64, 8520i64, 4198i64, 2207i64, 3360i64, 6346i64, 651i64, 6098i64, 8214i64,
            4832i64, 645i64, 2616i64, 9075i64, 8779i64, 5009i64, 9807i64, 7406i64, 892i64, 156i64,
            3032i64, 7031i64, 9067i64, 277i64, 4905i64, 6008i64, 1792i64, 9821i64, 7966i64, 396i64,
            6771i64, 9110i64, 1455i64, 4333i64, 6432i64, 5276i64, 4175i64, 2605i64, 9508i64,
            9045i64, 1367i64, 7855i64, 8745i64, 2276i64, 3202i64, 4703i64, 9907i64, 8060i64,
            3762i64, 8724i64, 3600i64, 9537i64, 5068i64, 1459i64, 3534i64, 9390i64, 8117i64,
            9627i64, 808i64, 8475i64, 1170i64, 144i64, 9975i64, 9503i64, 6561i64, 9107i64, 9529i64,
            7160i64, 1300i64, 1129i64, 1814i64, 9158i64, 9084i64, 6989i64, 7364i64, 7219i64,
            2770i64, 4076i64, 764i64, 7727i64, 2264i64, 5206i64, 4133i64, 4893i64, 4009i64,
            7456i64, 8216i64, 4527i64, 160i64, 9341i64, 5943i64, 9797i64, 3442i64, 6107i64,
            9310i64, 4188i64, 490i64, 4924i64, 1928i64, 9406i64, 4673i64, 4340i64, 4039i64,
            9139i64, 7532i64, 6203i64, 5029i64, 1040i64, 6277i64, 3601i64, 479i64, 9294i64,
            7481i64, 1968i64, 8787i64, 6632i64, 8904i64, 2948i64, 8875i64, 5730i64, 6153i64,
            896i64, 9348i64, 1960i64, 9845i64, 3996i64, 5633i64, 514i64, 7580i64, 2279i64, 6972i64,
            7872i64, 8848i64, 4452i64, 8504i64, 1486i64, 5673i64, 3324i64, 6640i64, 579i64, 784i64,
            8673i64, 7835i64, 2369i64, 3132i64, 7792i64, 3968i64, 8244i64, 3734i64, 832i64, 480i64,
            6173i64, 7075i64, 2250i64, 2615i64, 8822i64, 3252i64, 3881i64, 7540i64, 3350i64,
            5001i64, 5893i64, 9926i64, 3192i64, 2525i64, 5669i64, 6674i64, 3550i64, 5272i64,
            9269i64, 723i64, 8829i64, 7135i64, 4823i64, 4199i64, 3080i64, 3728i64, 5217i64,
            8398i64, 7167i64, 5751i64, 1342i64, 8696i64, 3865i64, 6997i64, 6843i64, 8353i64,
            6466i64, 9446i64, 6817i64, 3774i64, 9755i64, 8007i64, 9920i64, 4585i64, 3817i64,
            7603i64, 6124i64, 2560i64, 6442i64, 5232i64, 6676i64, 82i64, 1237i64, 53i64, 282i64,
            4016i64, 4210i64, 4792i64, 2986i64, 801i64, 5396i64, 220i64, 8604i64, 890i64, 9992i64,
            8441i64, 7276i64, 7628i64, 334i64, 5529i64, 8553i64, 3932i64, 27i64, 6694i64, 8142i64,
            2768i64, 9333i64, 5589i64, 5427i64, 6313i64, 7284i64, 9694i64, 6059i64, 5030i64,
            9118i64, 6488i64, 8126i64, 1751i64, 165i64, 752i64, 409i64, 3077i64, 2697i64, 5110i64,
            6369i64, 8507i64,
        ],
        has: true,
        uint: 0x61BE9D09,
    },
];

const ARRAY1_CHOICE_CASES: &[ArrayChoiceCase] = &[
    ArrayChoiceCase {
        label: "seed0_int64_size_none_replace",
        seed: 0,
        input: Values::I(&[10i64, 20i64, 30i64, 40i64, 50i64]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[50i64]),
        has: true,
        uint: 0xA30FEBCF,
    },
    ArrayChoiceCase {
        label: "seed0_int64_size0_replace",
        seed: 0,
        input: Values::I(&[10i64, 20i64, 30i64, 40i64, 50i64]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[0i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[]),
        has: false,
        uint: 0x00000000,
    },
    ArrayChoiceCase {
        label: "seed0_int64_size3_replace",
        seed: 0,
        input: Values::I(&[10i64, 20i64, 30i64, 40i64, 50i64]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[3i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[50i64, 40i64, 30i64]),
        has: true,
        uint: 0x4510BDF8,
    },
    ArrayChoiceCase {
        label: "seed0_int64_size3_no_replace_shuffle",
        seed: 0,
        input: Values::I(&[10i64, 20i64, 30i64, 40i64, 50i64]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[3i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[40i64, 50i64, 30i64]),
        has: true,
        uint: 0x0A7D3DA9,
    },
    ArrayChoiceCase {
        label: "seed0_int64_size5_full_no_replace_noshuffle",
        seed: 0,
        input: Values::I(&[10i64, 20i64, 30i64, 40i64, 50i64]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[5i64],
        replace: false,
        shuffle: false,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[10i64, 20i64, 30i64, 40i64, 50i64]),
        has: false,
        uint: 0x4510BDF8,
    },
    ArrayChoiceCase {
        label: "seed0_float64_size_none_replace",
        seed: 0,
        input: Values::F(&[
            0x3FF8000000000000,
            0xC002000000000000,
            0x400E000000000000,
            0x0000000000000000,
            0x4012000000000000,
        ]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[0x4012000000000000]),
        has: true,
        uint: 0xA30FEBCF,
    },
    ArrayChoiceCase {
        label: "seed0_float64_size0_replace",
        seed: 0,
        input: Values::F(&[
            0x3FF8000000000000,
            0xC002000000000000,
            0x400E000000000000,
            0x0000000000000000,
            0x4012000000000000,
        ]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[0i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[]),
        has: false,
        uint: 0x00000000,
    },
    ArrayChoiceCase {
        label: "seed0_float64_size3_replace",
        seed: 0,
        input: Values::F(&[
            0x3FF8000000000000,
            0xC002000000000000,
            0x400E000000000000,
            0x0000000000000000,
            0x4012000000000000,
        ]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[3i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[0x4012000000000000, 0x0000000000000000, 0x400E000000000000]),
        has: true,
        uint: 0x4510BDF8,
    },
    ArrayChoiceCase {
        label: "seed0_float64_size3_no_replace_shuffle",
        seed: 0,
        input: Values::F(&[
            0x3FF8000000000000,
            0xC002000000000000,
            0x400E000000000000,
            0x0000000000000000,
            0x4012000000000000,
        ]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[3i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[0x0000000000000000, 0x4012000000000000, 0x400E000000000000]),
        has: true,
        uint: 0x0A7D3DA9,
    },
    ArrayChoiceCase {
        label: "seed0_float64_size5_full_no_replace_noshuffle",
        seed: 0,
        input: Values::F(&[
            0x3FF8000000000000,
            0xC002000000000000,
            0x400E000000000000,
            0x0000000000000000,
            0x4012000000000000,
        ]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[5i64],
        replace: false,
        shuffle: false,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0x3FF8000000000000,
            0xC002000000000000,
            0x400E000000000000,
            0x0000000000000000,
            0x4012000000000000,
        ]),
        has: false,
        uint: 0x4510BDF8,
    },
    ArrayChoiceCase {
        label: "seed0_empty_int64_size0_replace",
        seed: 0,
        input: Values::I(&[]),
        rows: 1,
        cols: 0usize,
        axis: 0,
        size_dims: &[0i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[]),
        has: false,
        uint: 0x00000000,
    },
    ArrayChoiceCase {
        label: "seed1_int64_size_none_replace",
        seed: 1,
        input: Values::I(&[10i64, 20i64, 30i64, 40i64, 50i64]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[30i64]),
        has: true,
        uint: 0x8306BDF3,
    },
    ArrayChoiceCase {
        label: "seed1_int64_size0_replace",
        seed: 1,
        input: Values::I(&[10i64, 20i64, 30i64, 40i64, 50i64]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[0i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[]),
        has: false,
        uint: 0x00000000,
    },
    ArrayChoiceCase {
        label: "seed1_int64_size3_replace",
        seed: 1,
        input: Values::I(&[10i64, 20i64, 30i64, 40i64, 50i64]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[3i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[30i64, 30i64, 40i64]),
        has: true,
        uint: 0xF35196BB,
    },
    ArrayChoiceCase {
        label: "seed1_int64_size3_no_replace_shuffle",
        seed: 1,
        input: Values::I(&[10i64, 20i64, 30i64, 40i64, 50i64]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[3i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[30i64, 20i64, 40i64]),
        has: true,
        uint: 0x24E7A4F6,
    },
    ArrayChoiceCase {
        label: "seed1_int64_size5_full_no_replace_noshuffle",
        seed: 1,
        input: Values::I(&[10i64, 20i64, 30i64, 40i64, 50i64]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[5i64],
        replace: false,
        shuffle: false,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[10i64, 20i64, 30i64, 40i64, 50i64]),
        has: false,
        uint: 0xF35196BB,
    },
    ArrayChoiceCase {
        label: "seed1_float64_size_none_replace",
        seed: 1,
        input: Values::F(&[
            0x3FF8000000000000,
            0xC002000000000000,
            0x400E000000000000,
            0x0000000000000000,
            0x4012000000000000,
        ]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[0x400E000000000000]),
        has: true,
        uint: 0x8306BDF3,
    },
    ArrayChoiceCase {
        label: "seed1_float64_size0_replace",
        seed: 1,
        input: Values::F(&[
            0x3FF8000000000000,
            0xC002000000000000,
            0x400E000000000000,
            0x0000000000000000,
            0x4012000000000000,
        ]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[0i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[]),
        has: false,
        uint: 0x00000000,
    },
    ArrayChoiceCase {
        label: "seed1_float64_size3_replace",
        seed: 1,
        input: Values::F(&[
            0x3FF8000000000000,
            0xC002000000000000,
            0x400E000000000000,
            0x0000000000000000,
            0x4012000000000000,
        ]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[3i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[0x400E000000000000, 0x400E000000000000, 0x0000000000000000]),
        has: true,
        uint: 0xF35196BB,
    },
    ArrayChoiceCase {
        label: "seed1_float64_size3_no_replace_shuffle",
        seed: 1,
        input: Values::F(&[
            0x3FF8000000000000,
            0xC002000000000000,
            0x400E000000000000,
            0x0000000000000000,
            0x4012000000000000,
        ]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[3i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[0x400E000000000000, 0xC002000000000000, 0x0000000000000000]),
        has: true,
        uint: 0x24E7A4F6,
    },
    ArrayChoiceCase {
        label: "seed1_float64_size5_full_no_replace_noshuffle",
        seed: 1,
        input: Values::F(&[
            0x3FF8000000000000,
            0xC002000000000000,
            0x400E000000000000,
            0x0000000000000000,
            0x4012000000000000,
        ]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[5i64],
        replace: false,
        shuffle: false,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0x3FF8000000000000,
            0xC002000000000000,
            0x400E000000000000,
            0x0000000000000000,
            0x4012000000000000,
        ]),
        has: false,
        uint: 0xF35196BB,
    },
    ArrayChoiceCase {
        label: "seed1_empty_int64_size0_replace",
        seed: 1,
        input: Values::I(&[]),
        rows: 1,
        cols: 0usize,
        axis: 0,
        size_dims: &[0i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[]),
        has: false,
        uint: 0x00000000,
    },
    ArrayChoiceCase {
        label: "seed42_int64_size_none_replace",
        seed: 42,
        input: Values::I(&[10i64, 20i64, 30i64, 40i64, 50i64]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[10i64]),
        has: true,
        uint: 0xC621FBCD,
    },
    ArrayChoiceCase {
        label: "seed42_int64_size0_replace",
        seed: 42,
        input: Values::I(&[10i64, 20i64, 30i64, 40i64, 50i64]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[0i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[]),
        has: false,
        uint: 0x00000000,
    },
    ArrayChoiceCase {
        label: "seed42_int64_size3_replace",
        seed: 42,
        input: Values::I(&[10i64, 20i64, 30i64, 40i64, 50i64]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[3i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[10i64, 40i64, 40i64]),
        has: true,
        uint: 0x705A5661,
    },
    ArrayChoiceCase {
        label: "seed42_int64_size3_no_replace_shuffle",
        seed: 42,
        input: Values::I(&[10i64, 20i64, 30i64, 40i64, 50i64]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[3i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[50i64, 10i64, 40i64]),
        has: true,
        uint: 0xDBCD12C2,
    },
    ArrayChoiceCase {
        label: "seed42_int64_size5_full_no_replace_noshuffle",
        seed: 42,
        input: Values::I(&[10i64, 20i64, 30i64, 40i64, 50i64]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[5i64],
        replace: false,
        shuffle: false,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[10i64, 20i64, 30i64, 40i64, 50i64]),
        has: false,
        uint: 0x705A5661,
    },
    ArrayChoiceCase {
        label: "seed42_float64_size_none_replace",
        seed: 42,
        input: Values::F(&[
            0x3FF8000000000000,
            0xC002000000000000,
            0x400E000000000000,
            0x0000000000000000,
            0x4012000000000000,
        ]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[0x3FF8000000000000]),
        has: true,
        uint: 0xC621FBCD,
    },
    ArrayChoiceCase {
        label: "seed42_float64_size0_replace",
        seed: 42,
        input: Values::F(&[
            0x3FF8000000000000,
            0xC002000000000000,
            0x400E000000000000,
            0x0000000000000000,
            0x4012000000000000,
        ]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[0i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[]),
        has: false,
        uint: 0x00000000,
    },
    ArrayChoiceCase {
        label: "seed42_float64_size3_replace",
        seed: 42,
        input: Values::F(&[
            0x3FF8000000000000,
            0xC002000000000000,
            0x400E000000000000,
            0x0000000000000000,
            0x4012000000000000,
        ]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[3i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[0x3FF8000000000000, 0x0000000000000000, 0x0000000000000000]),
        has: true,
        uint: 0x705A5661,
    },
    ArrayChoiceCase {
        label: "seed42_float64_size3_no_replace_shuffle",
        seed: 42,
        input: Values::F(&[
            0x3FF8000000000000,
            0xC002000000000000,
            0x400E000000000000,
            0x0000000000000000,
            0x4012000000000000,
        ]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[3i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[0x4012000000000000, 0x3FF8000000000000, 0x0000000000000000]),
        has: true,
        uint: 0xDBCD12C2,
    },
    ArrayChoiceCase {
        label: "seed42_float64_size5_full_no_replace_noshuffle",
        seed: 42,
        input: Values::F(&[
            0x3FF8000000000000,
            0xC002000000000000,
            0x400E000000000000,
            0x0000000000000000,
            0x4012000000000000,
        ]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[5i64],
        replace: false,
        shuffle: false,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0x3FF8000000000000,
            0xC002000000000000,
            0x400E000000000000,
            0x0000000000000000,
            0x4012000000000000,
        ]),
        has: false,
        uint: 0x705A5661,
    },
    ArrayChoiceCase {
        label: "seed42_empty_int64_size0_replace",
        seed: 42,
        input: Values::I(&[]),
        rows: 1,
        cols: 0usize,
        axis: 0,
        size_dims: &[0i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[]),
        has: false,
        uint: 0x00000000,
    },
    ArrayChoiceCase {
        label: "seed1234_int64_size_none_replace",
        seed: 1234,
        input: Values::I(&[10i64, 20i64, 30i64, 40i64, 50i64]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[50i64]),
        has: true,
        uint: 0xFA08FEF3,
    },
    ArrayChoiceCase {
        label: "seed1234_int64_size0_replace",
        seed: 1234,
        input: Values::I(&[10i64, 20i64, 30i64, 40i64, 50i64]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[0i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[]),
        has: false,
        uint: 0x00000000,
    },
    ArrayChoiceCase {
        label: "seed1234_int64_size3_replace",
        seed: 1234,
        input: Values::I(&[10i64, 20i64, 30i64, 40i64, 50i64]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[3i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[50i64, 50i64, 50i64]),
        has: true,
        uint: 0x615481F7,
    },
    ArrayChoiceCase {
        label: "seed1234_int64_size3_no_replace_shuffle",
        seed: 1234,
        input: Values::I(&[10i64, 20i64, 30i64, 40i64, 50i64]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[3i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[50i64, 30i64, 40i64]),
        has: true,
        uint: 0xEC59DD7C,
    },
    ArrayChoiceCase {
        label: "seed1234_int64_size5_full_no_replace_noshuffle",
        seed: 1234,
        input: Values::I(&[10i64, 20i64, 30i64, 40i64, 50i64]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[5i64],
        replace: false,
        shuffle: false,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[10i64, 20i64, 30i64, 40i64, 50i64]),
        has: false,
        uint: 0x615481F7,
    },
    ArrayChoiceCase {
        label: "seed1234_float64_size_none_replace",
        seed: 1234,
        input: Values::F(&[
            0x3FF8000000000000,
            0xC002000000000000,
            0x400E000000000000,
            0x0000000000000000,
            0x4012000000000000,
        ]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[0x4012000000000000]),
        has: true,
        uint: 0xFA08FEF3,
    },
    ArrayChoiceCase {
        label: "seed1234_float64_size0_replace",
        seed: 1234,
        input: Values::F(&[
            0x3FF8000000000000,
            0xC002000000000000,
            0x400E000000000000,
            0x0000000000000000,
            0x4012000000000000,
        ]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[0i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[]),
        has: false,
        uint: 0x00000000,
    },
    ArrayChoiceCase {
        label: "seed1234_float64_size3_replace",
        seed: 1234,
        input: Values::F(&[
            0x3FF8000000000000,
            0xC002000000000000,
            0x400E000000000000,
            0x0000000000000000,
            0x4012000000000000,
        ]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[3i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[0x4012000000000000, 0x4012000000000000, 0x4012000000000000]),
        has: true,
        uint: 0x615481F7,
    },
    ArrayChoiceCase {
        label: "seed1234_float64_size3_no_replace_shuffle",
        seed: 1234,
        input: Values::F(&[
            0x3FF8000000000000,
            0xC002000000000000,
            0x400E000000000000,
            0x0000000000000000,
            0x4012000000000000,
        ]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[3i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[0x4012000000000000, 0x400E000000000000, 0x0000000000000000]),
        has: true,
        uint: 0xEC59DD7C,
    },
    ArrayChoiceCase {
        label: "seed1234_float64_size5_full_no_replace_noshuffle",
        seed: 1234,
        input: Values::F(&[
            0x3FF8000000000000,
            0xC002000000000000,
            0x400E000000000000,
            0x0000000000000000,
            0x4012000000000000,
        ]),
        rows: 1,
        cols: 5usize,
        axis: 0,
        size_dims: &[5i64],
        replace: false,
        shuffle: false,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0x3FF8000000000000,
            0xC002000000000000,
            0x400E000000000000,
            0x0000000000000000,
            0x4012000000000000,
        ]),
        has: false,
        uint: 0x615481F7,
    },
    ArrayChoiceCase {
        label: "seed1234_empty_int64_size0_replace",
        seed: 1234,
        input: Values::I(&[]),
        rows: 1,
        cols: 0usize,
        axis: 0,
        size_dims: &[0i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[]),
        has: false,
        uint: 0x00000000,
    },
];

const AXIS_CHOICE_CASES: &[ArrayChoiceCase] = &[
    ArrayChoiceCase {
        label: "seed0_int64_axis0_size2_replace",
        seed: 0,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 0isize,
        size_dims: &[2i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[8i64, 9i64, 10i64, 11i64, 4i64, 5i64, 6i64, 7i64]),
        has: false,
        uint: 0xA30FEBCF,
    },
    ArrayChoiceCase {
        label: "seed0_int64_axis0_size2_no_replace_shuffle",
        seed: 0,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 0isize,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64]),
        has: true,
        uint: 0x4510BDF8,
    },
    ArrayChoiceCase {
        label: "seed0_int64_axis1_size2_replace",
        seed: 0,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[2i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[3i64, 2i64, 7i64, 6i64, 11i64, 10i64]),
        has: false,
        uint: 0xA30FEBCF,
    },
    ArrayChoiceCase {
        label: "seed0_int64_axis1_size2_no_replace_shuffle",
        seed: 0,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[2i64, 3i64, 6i64, 7i64, 10i64, 11i64]),
        has: true,
        uint: 0x4510BDF8,
    },
    ArrayChoiceCase {
        label: "seed0_int64_axis_neg1_size2_no_replace_shuffle",
        seed: 0,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: -1isize,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[2i64, 3i64, 6i64, 7i64, 10i64, 11i64]),
        has: true,
        uint: 0x4510BDF8,
    },
    ArrayChoiceCase {
        label: "seed0_int64_axis1_size2x2_no_replace_shuffle",
        seed: 0,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[2i64, 2i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[
            3i64, 2i64, 0i64, 1i64, 7i64, 6i64, 4i64, 5i64, 11i64, 10i64, 8i64, 9i64,
        ]),
        has: false,
        uint: 0x0A7D3DA9,
    },
    ArrayChoiceCase {
        label: "seed0_int64_axis1_size_none_replace",
        seed: 0,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[3i64, 7i64, 11i64]),
        has: true,
        uint: 0xA30FEBCF,
    },
    ArrayChoiceCase {
        label: "seed0_float64_axis0_size2_replace",
        seed: 0,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 0isize,
        size_dims: &[2i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
        ]),
        has: false,
        uint: 0xA30FEBCF,
    },
    ArrayChoiceCase {
        label: "seed0_float64_axis0_size2_no_replace_shuffle",
        seed: 0,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 0isize,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        has: true,
        uint: 0x4510BDF8,
    },
    ArrayChoiceCase {
        label: "seed0_float64_axis1_size2_replace",
        seed: 0,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[2i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0x0000000000000000,
            0xBFF0000000000000,
            0x4010000000000000,
            0x4008000000000000,
            0x4020000000000000,
            0x401C000000000000,
        ]),
        has: false,
        uint: 0xA30FEBCF,
    },
    ArrayChoiceCase {
        label: "seed0_float64_axis1_size2_no_replace_shuffle",
        seed: 0,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0xBFF0000000000000,
            0x0000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        has: true,
        uint: 0x4510BDF8,
    },
    ArrayChoiceCase {
        label: "seed0_float64_axis_neg1_size2_no_replace_shuffle",
        seed: 0,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: -1isize,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0xBFF0000000000000,
            0x0000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        has: true,
        uint: 0x4510BDF8,
    },
    ArrayChoiceCase {
        label: "seed0_float64_axis1_size2x2_no_replace_shuffle",
        seed: 0,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[2i64, 2i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0x0000000000000000,
            0xBFF0000000000000,
            0xC008000000000000,
            0xC000000000000000,
            0x4010000000000000,
            0x4008000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4020000000000000,
            0x401C000000000000,
            0x4014000000000000,
            0x4018000000000000,
        ]),
        has: false,
        uint: 0x0A7D3DA9,
    },
    ArrayChoiceCase {
        label: "seed0_float64_axis1_size_none_replace",
        seed: 0,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[0x0000000000000000, 0x4010000000000000, 0x4020000000000000]),
        has: true,
        uint: 0xA30FEBCF,
    },
    ArrayChoiceCase {
        label: "seed1_int64_axis0_size2_replace",
        seed: 1,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 0isize,
        size_dims: &[2i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[4i64, 5i64, 6i64, 7i64, 4i64, 5i64, 6i64, 7i64]),
        has: false,
        uint: 0x8306BDF3,
    },
    ArrayChoiceCase {
        label: "seed1_int64_axis0_size2_no_replace_shuffle",
        seed: 1,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 0isize,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64]),
        has: true,
        uint: 0xF35196BB,
    },
    ArrayChoiceCase {
        label: "seed1_int64_axis1_size2_replace",
        seed: 1,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[2i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[1i64, 2i64, 5i64, 6i64, 9i64, 10i64]),
        has: false,
        uint: 0x8306BDF3,
    },
    ArrayChoiceCase {
        label: "seed1_int64_axis1_size2_no_replace_shuffle",
        seed: 1,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[1i64, 2i64, 5i64, 6i64, 9i64, 10i64]),
        has: true,
        uint: 0xF35196BB,
    },
    ArrayChoiceCase {
        label: "seed1_int64_axis_neg1_size2_no_replace_shuffle",
        seed: 1,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: -1isize,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[1i64, 2i64, 5i64, 6i64, 9i64, 10i64]),
        has: true,
        uint: 0xF35196BB,
    },
    ArrayChoiceCase {
        label: "seed1_int64_axis1_size2x2_no_replace_shuffle",
        seed: 1,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[2i64, 2i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[
            1i64, 2i64, 0i64, 3i64, 5i64, 6i64, 4i64, 7i64, 9i64, 10i64, 8i64, 11i64,
        ]),
        has: false,
        uint: 0x24E7A4F6,
    },
    ArrayChoiceCase {
        label: "seed1_int64_axis1_size_none_replace",
        seed: 1,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[1i64, 5i64, 9i64]),
        has: true,
        uint: 0x8306BDF3,
    },
    ArrayChoiceCase {
        label: "seed1_float64_axis0_size2_replace",
        seed: 1,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 0isize,
        size_dims: &[2i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
        ]),
        has: false,
        uint: 0x8306BDF3,
    },
    ArrayChoiceCase {
        label: "seed1_float64_axis0_size2_no_replace_shuffle",
        seed: 1,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 0isize,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
        ]),
        has: true,
        uint: 0xF35196BB,
    },
    ArrayChoiceCase {
        label: "seed1_float64_axis1_size2_replace",
        seed: 1,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[2i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0xC000000000000000,
            0xBFF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4018000000000000,
            0x401C000000000000,
        ]),
        has: false,
        uint: 0x8306BDF3,
    },
    ArrayChoiceCase {
        label: "seed1_float64_axis1_size2_no_replace_shuffle",
        seed: 1,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0xC000000000000000,
            0xBFF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4018000000000000,
            0x401C000000000000,
        ]),
        has: true,
        uint: 0xF35196BB,
    },
    ArrayChoiceCase {
        label: "seed1_float64_axis_neg1_size2_no_replace_shuffle",
        seed: 1,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: -1isize,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0xC000000000000000,
            0xBFF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4018000000000000,
            0x401C000000000000,
        ]),
        has: true,
        uint: 0xF35196BB,
    },
    ArrayChoiceCase {
        label: "seed1_float64_axis1_size2x2_no_replace_shuffle",
        seed: 1,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[2i64, 2i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0xC000000000000000,
            0xBFF0000000000000,
            0xC008000000000000,
            0x0000000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x3FF0000000000000,
            0x4010000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4014000000000000,
            0x4020000000000000,
        ]),
        has: false,
        uint: 0x24E7A4F6,
    },
    ArrayChoiceCase {
        label: "seed1_float64_axis1_size_none_replace",
        seed: 1,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[0xC000000000000000, 0x4000000000000000, 0x4018000000000000]),
        has: true,
        uint: 0x8306BDF3,
    },
    ArrayChoiceCase {
        label: "seed42_int64_axis0_size2_replace",
        seed: 42,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 0isize,
        size_dims: &[2i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[0i64, 1i64, 2i64, 3i64, 8i64, 9i64, 10i64, 11i64]),
        has: false,
        uint: 0xC621FBCD,
    },
    ArrayChoiceCase {
        label: "seed42_int64_axis0_size2_no_replace_shuffle",
        seed: 42,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 0isize,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[0i64, 1i64, 2i64, 3i64, 8i64, 9i64, 10i64, 11i64]),
        has: true,
        uint: 0x705A5661,
    },
    ArrayChoiceCase {
        label: "seed42_int64_axis1_size2_replace",
        seed: 42,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[2i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[0i64, 3i64, 4i64, 7i64, 8i64, 11i64]),
        has: false,
        uint: 0xC621FBCD,
    },
    ArrayChoiceCase {
        label: "seed42_int64_axis1_size2_no_replace_shuffle",
        seed: 42,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[0i64, 3i64, 4i64, 7i64, 8i64, 11i64]),
        has: true,
        uint: 0x705A5661,
    },
    ArrayChoiceCase {
        label: "seed42_int64_axis_neg1_size2_no_replace_shuffle",
        seed: 42,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: -1isize,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[0i64, 3i64, 4i64, 7i64, 8i64, 11i64]),
        has: true,
        uint: 0x705A5661,
    },
    ArrayChoiceCase {
        label: "seed42_int64_axis1_size2x2_no_replace_shuffle",
        seed: 42,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[2i64, 2i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[
            0i64, 2i64, 3i64, 1i64, 4i64, 6i64, 7i64, 5i64, 8i64, 10i64, 11i64, 9i64,
        ]),
        has: false,
        uint: 0xDBCD12C2,
    },
    ArrayChoiceCase {
        label: "seed42_int64_axis1_size_none_replace",
        seed: 42,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[0i64, 4i64, 8i64]),
        has: true,
        uint: 0xC621FBCD,
    },
    ArrayChoiceCase {
        label: "seed42_float64_axis0_size2_replace",
        seed: 42,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 0isize,
        size_dims: &[2i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        has: false,
        uint: 0xC621FBCD,
    },
    ArrayChoiceCase {
        label: "seed42_float64_axis0_size2_no_replace_shuffle",
        seed: 42,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 0isize,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        has: true,
        uint: 0x705A5661,
    },
    ArrayChoiceCase {
        label: "seed42_float64_axis1_size2_replace",
        seed: 42,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[2i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0xC008000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4020000000000000,
        ]),
        has: false,
        uint: 0xC621FBCD,
    },
    ArrayChoiceCase {
        label: "seed42_float64_axis1_size2_no_replace_shuffle",
        seed: 42,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0xC008000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4020000000000000,
        ]),
        has: true,
        uint: 0x705A5661,
    },
    ArrayChoiceCase {
        label: "seed42_float64_axis_neg1_size2_no_replace_shuffle",
        seed: 42,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: -1isize,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0xC008000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4020000000000000,
        ]),
        has: true,
        uint: 0x705A5661,
    },
    ArrayChoiceCase {
        label: "seed42_float64_axis1_size2x2_no_replace_shuffle",
        seed: 42,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[2i64, 2i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0xC008000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0xC000000000000000,
            0x3FF0000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4000000000000000,
            0x4014000000000000,
            0x401C000000000000,
            0x4020000000000000,
            0x4018000000000000,
        ]),
        has: false,
        uint: 0xDBCD12C2,
    },
    ArrayChoiceCase {
        label: "seed42_float64_axis1_size_none_replace",
        seed: 42,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[0xC008000000000000, 0x3FF0000000000000, 0x4014000000000000]),
        has: true,
        uint: 0xC621FBCD,
    },
    ArrayChoiceCase {
        label: "seed1234_int64_axis0_size2_replace",
        seed: 1234,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 0isize,
        size_dims: &[2i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[8i64, 9i64, 10i64, 11i64, 8i64, 9i64, 10i64, 11i64]),
        has: false,
        uint: 0xFA08FEF3,
    },
    ArrayChoiceCase {
        label: "seed1234_int64_axis0_size2_no_replace_shuffle",
        seed: 1234,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 0isize,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64]),
        has: true,
        uint: 0x615481F7,
    },
    ArrayChoiceCase {
        label: "seed1234_int64_axis1_size2_replace",
        seed: 1234,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[2i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[3i64, 3i64, 7i64, 7i64, 11i64, 11i64]),
        has: false,
        uint: 0xFA08FEF3,
    },
    ArrayChoiceCase {
        label: "seed1234_int64_axis1_size2_no_replace_shuffle",
        seed: 1234,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[2i64, 3i64, 6i64, 7i64, 10i64, 11i64]),
        has: true,
        uint: 0x615481F7,
    },
    ArrayChoiceCase {
        label: "seed1234_int64_axis_neg1_size2_no_replace_shuffle",
        seed: 1234,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: -1isize,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[2i64, 3i64, 6i64, 7i64, 10i64, 11i64]),
        has: true,
        uint: 0x615481F7,
    },
    ArrayChoiceCase {
        label: "seed1234_int64_axis1_size2x2_no_replace_shuffle",
        seed: 1234,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[2i64, 2i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[
            2i64, 3i64, 0i64, 1i64, 6i64, 7i64, 4i64, 5i64, 10i64, 11i64, 8i64, 9i64,
        ]),
        has: false,
        uint: 0xEC59DD7C,
    },
    ArrayChoiceCase {
        label: "seed1234_int64_axis1_size_none_replace",
        seed: 1234,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[3i64, 7i64, 11i64]),
        has: true,
        uint: 0xFA08FEF3,
    },
    ArrayChoiceCase {
        label: "seed1234_float64_axis0_size2_replace",
        seed: 1234,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 0isize,
        size_dims: &[2i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        has: false,
        uint: 0xFA08FEF3,
    },
    ArrayChoiceCase {
        label: "seed1234_float64_axis0_size2_no_replace_shuffle",
        seed: 1234,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 0isize,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        has: true,
        uint: 0x615481F7,
    },
    ArrayChoiceCase {
        label: "seed1234_float64_axis1_size2_replace",
        seed: 1234,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[2i64],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0x0000000000000000,
            0x0000000000000000,
            0x4010000000000000,
            0x4010000000000000,
            0x4020000000000000,
            0x4020000000000000,
        ]),
        has: false,
        uint: 0xFA08FEF3,
    },
    ArrayChoiceCase {
        label: "seed1234_float64_axis1_size2_no_replace_shuffle",
        seed: 1234,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0xBFF0000000000000,
            0x0000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        has: true,
        uint: 0x615481F7,
    },
    ArrayChoiceCase {
        label: "seed1234_float64_axis_neg1_size2_no_replace_shuffle",
        seed: 1234,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: -1isize,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0xBFF0000000000000,
            0x0000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        has: true,
        uint: 0x615481F7,
    },
    ArrayChoiceCase {
        label: "seed1234_float64_axis1_size2x2_no_replace_shuffle",
        seed: 1234,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[2i64, 2i64],
        replace: false,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0xBFF0000000000000,
            0x0000000000000000,
            0xC008000000000000,
            0xC000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x401C000000000000,
            0x4020000000000000,
            0x4014000000000000,
            0x4018000000000000,
        ]),
        has: false,
        uint: 0xEC59DD7C,
    },
    ArrayChoiceCase {
        label: "seed1234_float64_axis1_size_none_replace",
        seed: 1234,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[],
        replace: true,
        shuffle: true,
        p: None,
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[0x0000000000000000, 0x4010000000000000, 0x4020000000000000]),
        has: true,
        uint: 0xFA08FEF3,
    },
    ArrayChoiceCase {
        label: "seed0_int64_axis0_weighted_replace",
        seed: 0,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 0isize,
        size_dims: &[2i64],
        replace: true,
        shuffle: true,
        p: Some(&[0x3FC999999999999A, 0x3FD3333333333333, 0x3FE0000000000000]),
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[8i64, 9i64, 10i64, 11i64, 4i64, 5i64, 6i64, 7i64]),
        has: false,
        uint: 0x00000000,
    },
    ArrayChoiceCase {
        label: "seed0_int64_axis0_weighted_no_replace",
        seed: 0,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 0isize,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: Some(&[0x3FC999999999999A, 0x3FD3333333333333, 0x3FE0000000000000]),
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[8i64, 9i64, 10i64, 11i64, 4i64, 5i64, 6i64, 7i64]),
        has: false,
        uint: 0x00000000,
    },
    ArrayChoiceCase {
        label: "seed0_int64_axis1_weighted_no_replace",
        seed: 0,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: Some(&[
            0x3FB999999999999A,
            0x3FC999999999999A,
            0x3FD3333333333333,
            0x3FD999999999999A,
        ]),
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[3i64, 1i64, 7i64, 5i64, 11i64, 9i64]),
        has: false,
        uint: 0x00000000,
    },
    ArrayChoiceCase {
        label: "seed0_float64_axis0_weighted_replace",
        seed: 0,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 0isize,
        size_dims: &[2i64],
        replace: true,
        shuffle: true,
        p: Some(&[0x3FC999999999999A, 0x3FD3333333333333, 0x3FE0000000000000]),
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
        ]),
        has: false,
        uint: 0x00000000,
    },
    ArrayChoiceCase {
        label: "seed0_float64_axis0_weighted_no_replace",
        seed: 0,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 0isize,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: Some(&[0x3FC999999999999A, 0x3FD3333333333333, 0x3FE0000000000000]),
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
        ]),
        has: false,
        uint: 0x00000000,
    },
    ArrayChoiceCase {
        label: "seed0_float64_axis1_weighted_no_replace",
        seed: 0,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: Some(&[
            0x3FB999999999999A,
            0x3FC999999999999A,
            0x3FD3333333333333,
            0x3FD999999999999A,
        ]),
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0x0000000000000000,
            0xC000000000000000,
            0x4010000000000000,
            0x4000000000000000,
            0x4020000000000000,
            0x4018000000000000,
        ]),
        has: false,
        uint: 0x00000000,
    },
    ArrayChoiceCase {
        label: "seed42_int64_axis0_weighted_replace",
        seed: 42,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 0isize,
        size_dims: &[2i64],
        replace: true,
        shuffle: true,
        p: Some(&[0x3FC999999999999A, 0x3FD3333333333333, 0x3FE0000000000000]),
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[8i64, 9i64, 10i64, 11i64, 4i64, 5i64, 6i64, 7i64]),
        has: false,
        uint: 0x00000000,
    },
    ArrayChoiceCase {
        label: "seed42_int64_axis0_weighted_no_replace",
        seed: 42,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 0isize,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: Some(&[0x3FC999999999999A, 0x3FD3333333333333, 0x3FE0000000000000]),
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[8i64, 9i64, 10i64, 11i64, 4i64, 5i64, 6i64, 7i64]),
        has: false,
        uint: 0x00000000,
    },
    ArrayChoiceCase {
        label: "seed42_int64_axis1_weighted_no_replace",
        seed: 42,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: Some(&[
            0x3FB999999999999A,
            0x3FC999999999999A,
            0x3FD3333333333333,
            0x3FD999999999999A,
        ]),
        precision: ProbabilityPrecision::Float64,
        output: Values::I(&[3i64, 2i64, 7i64, 6i64, 11i64, 10i64]),
        has: false,
        uint: 0x00000000,
    },
    ArrayChoiceCase {
        label: "seed42_float64_axis0_weighted_replace",
        seed: 42,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 0isize,
        size_dims: &[2i64],
        replace: true,
        shuffle: true,
        p: Some(&[0x3FC999999999999A, 0x3FD3333333333333, 0x3FE0000000000000]),
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
        ]),
        has: false,
        uint: 0x00000000,
    },
    ArrayChoiceCase {
        label: "seed42_float64_axis0_weighted_no_replace",
        seed: 42,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 0isize,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: Some(&[0x3FC999999999999A, 0x3FD3333333333333, 0x3FE0000000000000]),
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
        ]),
        has: false,
        uint: 0x00000000,
    },
    ArrayChoiceCase {
        label: "seed42_float64_axis1_weighted_no_replace",
        seed: 42,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        rows: 3usize,
        cols: 4usize,
        axis: 1isize,
        size_dims: &[2i64],
        replace: false,
        shuffle: true,
        p: Some(&[
            0x3FB999999999999A,
            0x3FC999999999999A,
            0x3FD3333333333333,
            0x3FD999999999999A,
        ]),
        precision: ProbabilityPrecision::Float64,
        output: Values::F(&[
            0x0000000000000000,
            0xBFF0000000000000,
            0x4010000000000000,
            0x4008000000000000,
            0x4020000000000000,
            0x401C000000000000,
        ]),
        has: false,
        uint: 0x00000000,
    },
];

#[derive(Clone, Copy)]
struct PermRangeCase {
    label: &'static str,
    seed: u64,
    n: i64,
    expected: &'static [usize],
    has: bool,
    uint: u32,
}
const PERM_RANGE_CASES: &[PermRangeCase] = &[
    PermRangeCase {
        label: "seed0_n0",
        seed: 0,
        n: 0,
        expected: &[],
        has: false,
        uint: 0x00000000,
    },
    PermRangeCase {
        label: "seed0_n1",
        seed: 0,
        n: 1,
        expected: &[0usize],
        has: false,
        uint: 0x00000000,
    },
    PermRangeCase {
        label: "seed0_n2",
        seed: 0,
        n: 2,
        expected: &[0usize, 1usize],
        has: true,
        uint: 0xA30FEBCF,
    },
    PermRangeCase {
        label: "seed0_n10",
        seed: 0,
        n: 10,
        expected: &[
            4usize, 6usize, 2usize, 7usize, 3usize, 5usize, 9usize, 0usize, 8usize, 1usize,
        ],
        has: false,
        uint: 0xE9AA5979,
    },
    PermRangeCase {
        label: "seed0_n100",
        seed: 0,
        n: 100,
        expected: &[
            82usize, 36usize, 20usize, 5usize, 93usize, 16usize, 94usize, 52usize, 72usize,
            90usize, 83usize, 13usize, 81usize, 37usize, 11usize, 10usize, 75usize, 8usize,
            27usize, 9usize, 97usize, 23usize, 22usize, 19usize, 50usize, 98usize, 85usize,
            44usize, 71usize, 4usize, 25usize, 70usize, 34usize, 39usize, 64usize, 57usize,
            65usize, 42usize, 66usize, 15usize, 30usize, 2usize, 35usize, 86usize, 43usize,
            17usize, 74usize, 28usize, 87usize, 18usize, 80usize, 3usize, 1usize, 55usize, 53usize,
            24usize, 68usize, 21usize, 47usize, 0usize, 60usize, 6usize, 62usize, 67usize, 45usize,
            84usize, 26usize, 51usize, 49usize, 91usize, 92usize, 99usize, 40usize, 61usize,
            12usize, 32usize, 96usize, 46usize, 58usize, 14usize, 73usize, 38usize, 88usize,
            31usize, 89usize, 48usize, 77usize, 76usize, 7usize, 63usize, 69usize, 78usize,
            59usize, 54usize, 29usize, 41usize, 56usize, 33usize, 79usize, 95usize,
        ],
        has: false,
        uint: 0x5D77DC28,
    },
    PermRangeCase {
        label: "seed1_n0",
        seed: 1,
        n: 0,
        expected: &[],
        has: false,
        uint: 0x00000000,
    },
    PermRangeCase {
        label: "seed1_n1",
        seed: 1,
        n: 1,
        expected: &[0usize],
        has: false,
        uint: 0x00000000,
    },
    PermRangeCase {
        label: "seed1_n2",
        seed: 1,
        n: 2,
        expected: &[0usize, 1usize],
        has: true,
        uint: 0x8306BDF3,
    },
    PermRangeCase {
        label: "seed1_n10",
        seed: 1,
        n: 10,
        expected: &[
            8usize, 4usize, 7usize, 0usize, 1usize, 2usize, 5usize, 9usize, 6usize, 3usize,
        ],
        has: false,
        uint: 0x6C5F1F45,
    },
    PermRangeCase {
        label: "seed1_n100",
        seed: 1,
        n: 100,
        expected: &[
            48usize, 8usize, 16usize, 81usize, 6usize, 99usize, 38usize, 5usize, 55usize, 34usize,
            20usize, 67usize, 56usize, 85usize, 87usize, 17usize, 60usize, 43usize, 19usize,
            80usize, 45usize, 14usize, 62usize, 70usize, 75usize, 94usize, 54usize, 47usize,
            84usize, 23usize, 30usize, 29usize, 79usize, 44usize, 71usize, 66usize, 28usize,
            61usize, 15usize, 39usize, 63usize, 73usize, 52usize, 27usize, 3usize, 68usize,
            35usize, 21usize, 7usize, 65usize, 22usize, 31usize, 64usize, 13usize, 88usize,
            98usize, 24usize, 33usize, 89usize, 95usize, 86usize, 90usize, 25usize, 9usize,
            57usize, 78usize, 0usize, 49usize, 18usize, 4usize, 37usize, 1usize, 11usize, 12usize,
            83usize, 97usize, 92usize, 40usize, 10usize, 58usize, 93usize, 26usize, 91usize,
            96usize, 53usize, 50usize, 2usize, 42usize, 76usize, 74usize, 51usize, 36usize,
            69usize, 72usize, 32usize, 41usize, 46usize, 82usize, 77usize, 59usize,
        ],
        has: true,
        uint: 0x2688CB97,
    },
    PermRangeCase {
        label: "seed42_n0",
        seed: 42,
        n: 0,
        expected: &[],
        has: false,
        uint: 0x00000000,
    },
    PermRangeCase {
        label: "seed42_n1",
        seed: 42,
        n: 1,
        expected: &[0usize],
        has: false,
        uint: 0x00000000,
    },
    PermRangeCase {
        label: "seed42_n2",
        seed: 42,
        n: 2,
        expected: &[1usize, 0usize],
        has: true,
        uint: 0xC621FBCD,
    },
    PermRangeCase {
        label: "seed42_n10",
        seed: 42,
        n: 10,
        expected: &[
            5usize, 6usize, 0usize, 7usize, 3usize, 2usize, 4usize, 9usize, 1usize, 8usize,
        ],
        has: false,
        uint: 0xF9C262ED,
    },
    PermRangeCase {
        label: "seed42_n100",
        seed: 42,
        n: 100,
        expected: &[
            59usize, 21usize, 56usize, 18usize, 33usize, 42usize, 50usize, 27usize, 92usize,
            71usize, 2usize, 25usize, 24usize, 52usize, 81usize, 99usize, 51usize, 61usize, 4usize,
            97usize, 94usize, 37usize, 28usize, 80usize, 7usize, 57usize, 79usize, 26usize,
            76usize, 78usize, 38usize, 0usize, 86usize, 46usize, 10usize, 29usize, 70usize,
            45usize, 17usize, 39usize, 91usize, 40usize, 89usize, 5usize, 68usize, 1usize, 95usize,
            84usize, 63usize, 3usize, 83usize, 93usize, 20usize, 87usize, 43usize, 73usize,
            32usize, 75usize, 23usize, 96usize, 69usize, 15usize, 48usize, 55usize, 60usize,
            9usize, 62usize, 31usize, 72usize, 16usize, 44usize, 82usize, 67usize, 34usize,
            30usize, 58usize, 74usize, 88usize, 98usize, 54usize, 49usize, 6usize, 90usize,
            11usize, 85usize, 41usize, 22usize, 19usize, 35usize, 64usize, 47usize, 12usize,
            53usize, 14usize, 13usize, 66usize, 36usize, 65usize, 77usize, 8usize,
        ],
        has: false,
        uint: 0x07E3AD77,
    },
    PermRangeCase {
        label: "seed1234_n0",
        seed: 1234,
        n: 0,
        expected: &[],
        has: false,
        uint: 0x00000000,
    },
    PermRangeCase {
        label: "seed1234_n1",
        seed: 1234,
        n: 1,
        expected: &[0usize],
        has: false,
        uint: 0x00000000,
    },
    PermRangeCase {
        label: "seed1234_n2",
        seed: 1234,
        n: 2,
        expected: &[1usize, 0usize],
        has: true,
        uint: 0xFA08FEF3,
    },
    PermRangeCase {
        label: "seed1234_n10",
        seed: 1234,
        n: 10,
        expected: &[
            8usize, 9usize, 5usize, 0usize, 2usize, 6usize, 4usize, 7usize, 1usize, 3usize,
        ],
        has: true,
        uint: 0x1E3B3A1F,
    },
    PermRangeCase {
        label: "seed1234_n100",
        seed: 1234,
        n: 100,
        expected: &[
            26usize, 86usize, 84usize, 56usize, 66usize, 40usize, 89usize, 81usize, 99usize,
            19usize, 97usize, 91usize, 96usize, 42usize, 15usize, 92usize, 22usize, 44usize,
            24usize, 39usize, 71usize, 75usize, 59usize, 21usize, 67usize, 33usize, 61usize,
            32usize, 88usize, 10usize, 50usize, 34usize, 18usize, 94usize, 25usize, 69usize,
            74usize, 41usize, 76usize, 57usize, 78usize, 5usize, 65usize, 30usize, 12usize,
            35usize, 90usize, 49usize, 85usize, 43usize, 46usize, 79usize, 9usize, 53usize,
            20usize, 51usize, 13usize, 93usize, 68usize, 63usize, 73usize, 29usize, 16usize,
            28usize, 55usize, 47usize, 38usize, 36usize, 80usize, 23usize, 98usize, 64usize,
            62usize, 0usize, 37usize, 11usize, 72usize, 87usize, 45usize, 17usize, 83usize, 3usize,
            8usize, 77usize, 2usize, 48usize, 54usize, 60usize, 6usize, 27usize, 95usize, 7usize,
            31usize, 70usize, 4usize, 82usize, 14usize, 52usize, 1usize, 58usize,
        ],
        has: true,
        uint: 0x73BEE7A3,
    },
];

#[derive(Clone, Copy)]
struct ArrayPermCase {
    label: &'static str,
    seed: u64,
    input: Values,
    shape: &'static [usize],
    axis: Option<isize>,
    output: Values,
    has: bool,
    uint: u32,
}
#[derive(Clone, Copy)]
struct ShuffleCase {
    label: &'static str,
    seed: u64,
    input: Values,
    shape: &'static [usize],
    axis: Option<isize>,
    output: Values,
    has: bool,
    uint: u32,
}
const PERM_ARRAY_CASES: &[ArrayPermCase] = &[
    ArrayPermCase {
        label: "seed0_int64_n0",
        seed: 0,
        input: Values::I(&[]),
        shape: &[0usize],
        axis: None,
        output: Values::I(&[]),
        has: false,
        uint: 0x00000000,
    },
    ArrayPermCase {
        label: "seed0_int64_n1",
        seed: 0,
        input: Values::I(&[-7i64]),
        shape: &[1usize],
        axis: None,
        output: Values::I(&[-7i64]),
        has: false,
        uint: 0x00000000,
    },
    ArrayPermCase {
        label: "seed0_int64_n2",
        seed: 0,
        input: Values::I(&[-7i64, -4i64]),
        shape: &[2usize],
        axis: None,
        output: Values::I(&[-7i64, -4i64]),
        has: true,
        uint: 0xA30FEBCF,
    },
    ArrayPermCase {
        label: "seed0_int64_n10",
        seed: 0,
        input: Values::I(&[
            -7i64, -4i64, -1i64, 2i64, 5i64, 8i64, 11i64, 14i64, 17i64, 20i64,
        ]),
        shape: &[10usize],
        axis: None,
        output: Values::I(&[
            5i64, 11i64, -1i64, 14i64, 2i64, 8i64, 20i64, -7i64, 17i64, -4i64,
        ]),
        has: false,
        uint: 0xE9AA5979,
    },
    ArrayPermCase {
        label: "seed0_int64_n100",
        seed: 0,
        input: Values::I(&[
            -7i64, -4i64, -1i64, 2i64, 5i64, 8i64, 11i64, 14i64, 17i64, 20i64, 23i64, 26i64, 29i64,
            32i64, 35i64, 38i64, 41i64, 44i64, 47i64, 50i64, 53i64, 56i64, 59i64, 62i64, 65i64,
            68i64, 71i64, 74i64, 77i64, 80i64, 83i64, 86i64, 89i64, 92i64, 95i64, 98i64, 101i64,
            104i64, 107i64, 110i64, 113i64, 116i64, 119i64, 122i64, 125i64, 128i64, 131i64, 134i64,
            137i64, 140i64, 143i64, 146i64, 149i64, 152i64, 155i64, 158i64, 161i64, 164i64, 167i64,
            170i64, 173i64, 176i64, 179i64, 182i64, 185i64, 188i64, 191i64, 194i64, 197i64, 200i64,
            203i64, 206i64, 209i64, 212i64, 215i64, 218i64, 221i64, 224i64, 227i64, 230i64, 233i64,
            236i64, 239i64, 242i64, 245i64, 248i64, 251i64, 254i64, 257i64, 260i64, 263i64, 266i64,
            269i64, 272i64, 275i64, 278i64, 281i64, 284i64, 287i64, 290i64,
        ]),
        shape: &[100usize],
        axis: None,
        output: Values::I(&[
            239i64, 101i64, 53i64, 8i64, 272i64, 41i64, 275i64, 149i64, 209i64, 263i64, 242i64,
            32i64, 236i64, 104i64, 26i64, 23i64, 218i64, 17i64, 74i64, 20i64, 284i64, 62i64, 59i64,
            50i64, 143i64, 287i64, 248i64, 125i64, 206i64, 5i64, 68i64, 203i64, 95i64, 110i64,
            185i64, 164i64, 188i64, 119i64, 191i64, 38i64, 83i64, -1i64, 98i64, 251i64, 122i64,
            44i64, 215i64, 77i64, 254i64, 47i64, 233i64, 2i64, -4i64, 158i64, 152i64, 65i64,
            197i64, 56i64, 134i64, -7i64, 173i64, 11i64, 179i64, 194i64, 128i64, 245i64, 71i64,
            146i64, 140i64, 266i64, 269i64, 290i64, 113i64, 176i64, 29i64, 89i64, 281i64, 131i64,
            167i64, 35i64, 212i64, 107i64, 257i64, 86i64, 260i64, 137i64, 224i64, 221i64, 14i64,
            182i64, 200i64, 227i64, 170i64, 155i64, 80i64, 116i64, 161i64, 92i64, 230i64, 278i64,
        ]),
        has: false,
        uint: 0x5D77DC28,
    },
    ArrayPermCase {
        label: "seed0_float64_n0",
        seed: 0,
        input: Values::F(&[]),
        shape: &[0usize],
        axis: None,
        output: Values::F(&[]),
        has: false,
        uint: 0x00000000,
    },
    ArrayPermCase {
        label: "seed0_float64_n1",
        seed: 0,
        input: Values::F(&[0xC004000000000000]),
        shape: &[1usize],
        axis: None,
        output: Values::F(&[0xC004000000000000]),
        has: false,
        uint: 0x00000000,
    },
    ArrayPermCase {
        label: "seed0_float64_n2",
        seed: 0,
        input: Values::F(&[0xC004000000000000, 0x400A000000000000]),
        shape: &[2usize],
        axis: None,
        output: Values::F(&[0xC004000000000000, 0x400A000000000000]),
        has: true,
        uint: 0xA30FEBCF,
    },
    ArrayPermCase {
        label: "seed0_float64_n10",
        seed: 0,
        input: Values::F(&[
            0xC004000000000000,
            0xBFFDC71C71C71C72,
            0xBFF38E38E38E38E4,
            0xBFE2AAAAAAAAAAAC,
            0x3FAC71C71C71C700,
            0x3FE638E38E38E38C,
            0x3FF5555555555554,
            0x3FFF8E38E38E38E0,
            0x4004E38E38E38E38,
            0x400A000000000000,
        ]),
        shape: &[10usize],
        axis: None,
        output: Values::F(&[
            0x3FAC71C71C71C700,
            0x3FF5555555555554,
            0xBFF38E38E38E38E4,
            0x3FFF8E38E38E38E0,
            0xBFE2AAAAAAAAAAAC,
            0x3FE638E38E38E38C,
            0x400A000000000000,
            0xC004000000000000,
            0x4004E38E38E38E38,
            0xBFFDC71C71C71C72,
        ]),
        has: false,
        uint: 0xE9AA5979,
    },
    ArrayPermCase {
        label: "seed0_float64_n100",
        seed: 0,
        input: Values::F(&[
            0xC004000000000000,
            0xC003890CEDE62434,
            0xC0031219DBCC4867,
            0xC0029B26C9B26C9B,
            0xC0022433B79890CF,
            0xC001AD40A57EB503,
            0xC001364D9364D936,
            0xC000BF5A814AFD6A,
            0xC00048676F31219E,
            0xBFFFA2E8BA2E8BA3,
            0xBFFEB50295FAD40A,
            0xBFFDC71C71C71C72,
            0xBFFCD9364D9364D9,
            0xBFFBEB50295FAD40,
            0xBFFAFD6A052BF5A8,
            0xBFFA0F83E0F83E10,
            0xBFF9219DBCC48677,
            0xBFF833B79890CEDE,
            0xBFF745D1745D1746,
            0xBFF657EB50295FAD,
            0xBFF56A052BF5A815,
            0xBFF47C1F07C1F07C,
            0xBFF38E38E38E38E4,
            0xBFF2A052BF5A814B,
            0xBFF1B26C9B26C9B2,
            0xBFF0C48676F3121A,
            0xBFEFAD40A57EB502,
            0xBFEDD1745D1745D2,
            0xBFEBF5A814AFD6A0,
            0xBFEA19DBCC486770,
            0xBFE83E0F83E0F83E,
            0xBFE662433B79890E,
            0xBFE48676F31219DC,
            0xBFE2AAAAAAAAAAAA,
            0xBFE0CEDE62433B7A,
            0xBFDDE62433B79890,
            0xBFDA2E8BA2E8BA30,
            0xBFD676F31219DBD0,
            0xBFD2BF5A814AFD68,
            0xBFCE0F83E0F83E10,
            0xBFC6A052BF5A8150,
            0xBFBE62433B798900,
            0xBFAF07C1F07C1F00,
            0xBF64AFD6A052C000,
            0x3FAC71C71C71C700,
            0x3FBD1745D1745D20,
            0x3FC5FAD40A57EB50,
            0x3FCD6A052BF5A810,
            0x3FD26C9B26C9B270,
            0x3FD62433B79890D0,
            0x3FD9DBCC48676F30,
            0x3FDD9364D9364D90,
            0x3FE0A57EB50295FC,
            0x3FE2814AFD6A052C,
            0x3FE45D1745D1745C,
            0x3FE638E38E38E38C,
            0x3FE814AFD6A052C0,
            0x3FE9F07C1F07C1F0,
            0x3FEBCC48676F3120,
            0x3FEDA814AFD6A054,
            0x3FEF83E0F83E0F84,
            0x3FF0AFD6A052BF5A,
            0x3FF19DBCC48676F2,
            0x3FF28BA2E8BA2E8C,
            0x3FF379890CEDE624,
            0x3FF4676F31219DBC,
            0x3FF5555555555556,
            0x3FF6433B79890CEE,
            0x3FF731219DBCC486,
            0x3FF81F07C1F07C20,
            0x3FF90CEDE62433B8,
            0x3FF9FAD40A57EB50,
            0x3FFAE8BA2E8BA2E8,
            0x3FFBD6A052BF5A80,
            0x3FFCC48676F31218,
            0x3FFDB26C9B26C9B4,
            0x3FFEA052BF5A814C,
            0x3FFF8E38E38E38E4,
            0x40003E0F83E0F83E,
            0x4000B50295FAD40A,
            0x40012BF5A814AFD6,
            0x4001A2E8BA2E8BA2,
            0x400219DBCC486770,
            0x400290CEDE62433C,
            0x400307C1F07C1F08,
            0x40037EB50295FAD4,
            0x4003F5A814AFD6A0,
            0x40046C9B26C9B26C,
            0x4004E38E38E38E38,
            0x40055A814AFD6A06,
            0x4005D1745D1745D2,
            0x400648676F31219E,
            0x4006BF5A814AFD6A,
            0x4007364D9364D936,
            0x4007AD40A57EB502,
            0x40082433B79890CE,
            0x40089B26C9B26C9C,
            0x40091219DBCC4868,
            0x4009890CEDE62434,
            0x400A000000000000,
        ]),
        shape: &[100usize],
        axis: None,
        output: Values::F(&[
            0x400219DBCC486770,
            0xBFDA2E8BA2E8BA30,
            0xBFF56A052BF5A815,
            0xC001AD40A57EB503,
            0x4007364D9364D936,
            0xBFF9219DBCC48677,
            0x4007AD40A57EB502,
            0x3FE0A57EB50295FC,
            0x3FFAE8BA2E8BA2E8,
            0x4005D1745D1745D2,
            0x400290CEDE62433C,
            0xBFFBEB50295FAD40,
            0x4001A2E8BA2E8BA2,
            0xBFD676F31219DBD0,
            0xBFFDC71C71C71C72,
            0xBFFEB50295FAD40A,
            0x3FFDB26C9B26C9B4,
            0xC00048676F31219E,
            0xBFEDD1745D1745D2,
            0xBFFFA2E8BA2E8BA3,
            0x40091219DBCC4868,
            0xBFF2A052BF5A814B,
            0xBFF38E38E38E38E4,
            0xBFF657EB50295FAD,
            0x3FD9DBCC48676F30,
            0x4009890CEDE62434,
            0x40037EB50295FAD4,
            0x3FAC71C71C71C700,
            0x3FF9FAD40A57EB50,
            0xC0022433B79890CF,
            0xBFF0C48676F3121A,
            0x3FF90CEDE62433B8,
            0xBFE0CEDE62433B7A,
            0xBFCE0F83E0F83E10,
            0x3FF379890CEDE624,
            0x3FE9F07C1F07C1F0,
            0x3FF4676F31219DBC,
            0xBFAF07C1F07C1F00,
            0x3FF5555555555556,
            0xBFFA0F83E0F83E10,
            0xBFE83E0F83E0F83E,
            0xC0031219DBCC4867,
            0xBFDDE62433B79890,
            0x4003F5A814AFD6A0,
            0xBF64AFD6A052C000,
            0xBFF833B79890CEDE,
            0x3FFCC48676F31218,
            0xBFEBF5A814AFD6A0,
            0x40046C9B26C9B26C,
            0xBFF745D1745D1746,
            0x40012BF5A814AFD6,
            0xC0029B26C9B26C9B,
            0xC003890CEDE62434,
            0x3FE638E38E38E38C,
            0x3FE2814AFD6A052C,
            0xBFF1B26C9B26C9B2,
            0x3FF731219DBCC486,
            0xBFF47C1F07C1F07C,
            0x3FCD6A052BF5A810,
            0xC004000000000000,
            0x3FEF83E0F83E0F84,
            0xC001364D9364D936,
            0x3FF19DBCC48676F2,
            0x3FF6433B79890CEE,
            0x3FBD1745D1745D20,
            0x400307C1F07C1F08,
            0xBFEFAD40A57EB502,
            0x3FDD9364D9364D90,
            0x3FD62433B79890D0,
            0x400648676F31219E,
            0x4006BF5A814AFD6A,
            0x400A000000000000,
            0xBFC6A052BF5A8150,
            0x3FF0AFD6A052BF5A,
            0xBFFCD9364D9364D9,
            0xBFE48676F31219DC,
            0x40089B26C9B26C9C,
            0x3FC5FAD40A57EB50,
            0x3FEBCC48676F3120,
            0xBFFAFD6A052BF5A8,
            0x3FFBD6A052BF5A80,
            0xBFD2BF5A814AFD68,
            0x4004E38E38E38E38,
            0xBFE662433B79890E,
            0x40055A814AFD6A06,
            0x3FD26C9B26C9B270,
            0x3FFF8E38E38E38E4,
            0x3FFEA052BF5A814C,
            0xC000BF5A814AFD6A,
            0x3FF28BA2E8BA2E8C,
            0x3FF81F07C1F07C20,
            0x40003E0F83E0F83E,
            0x3FEDA814AFD6A054,
            0x3FE45D1745D1745C,
            0xBFEA19DBCC486770,
            0xBFBE62433B798900,
            0x3FE814AFD6A052C0,
            0xBFE2AAAAAAAAAAAA,
            0x4000B50295FAD40A,
            0x40082433B79890CE,
        ]),
        has: false,
        uint: 0x5D77DC28,
    },
    ArrayPermCase {
        label: "seed1_int64_n0",
        seed: 1,
        input: Values::I(&[]),
        shape: &[0usize],
        axis: None,
        output: Values::I(&[]),
        has: false,
        uint: 0x00000000,
    },
    ArrayPermCase {
        label: "seed1_int64_n1",
        seed: 1,
        input: Values::I(&[-7i64]),
        shape: &[1usize],
        axis: None,
        output: Values::I(&[-7i64]),
        has: false,
        uint: 0x00000000,
    },
    ArrayPermCase {
        label: "seed1_int64_n2",
        seed: 1,
        input: Values::I(&[-7i64, -4i64]),
        shape: &[2usize],
        axis: None,
        output: Values::I(&[-7i64, -4i64]),
        has: true,
        uint: 0x8306BDF3,
    },
    ArrayPermCase {
        label: "seed1_int64_n10",
        seed: 1,
        input: Values::I(&[
            -7i64, -4i64, -1i64, 2i64, 5i64, 8i64, 11i64, 14i64, 17i64, 20i64,
        ]),
        shape: &[10usize],
        axis: None,
        output: Values::I(&[
            17i64, 5i64, 14i64, -7i64, -4i64, -1i64, 8i64, 20i64, 11i64, 2i64,
        ]),
        has: false,
        uint: 0x6C5F1F45,
    },
    ArrayPermCase {
        label: "seed1_int64_n100",
        seed: 1,
        input: Values::I(&[
            -7i64, -4i64, -1i64, 2i64, 5i64, 8i64, 11i64, 14i64, 17i64, 20i64, 23i64, 26i64, 29i64,
            32i64, 35i64, 38i64, 41i64, 44i64, 47i64, 50i64, 53i64, 56i64, 59i64, 62i64, 65i64,
            68i64, 71i64, 74i64, 77i64, 80i64, 83i64, 86i64, 89i64, 92i64, 95i64, 98i64, 101i64,
            104i64, 107i64, 110i64, 113i64, 116i64, 119i64, 122i64, 125i64, 128i64, 131i64, 134i64,
            137i64, 140i64, 143i64, 146i64, 149i64, 152i64, 155i64, 158i64, 161i64, 164i64, 167i64,
            170i64, 173i64, 176i64, 179i64, 182i64, 185i64, 188i64, 191i64, 194i64, 197i64, 200i64,
            203i64, 206i64, 209i64, 212i64, 215i64, 218i64, 221i64, 224i64, 227i64, 230i64, 233i64,
            236i64, 239i64, 242i64, 245i64, 248i64, 251i64, 254i64, 257i64, 260i64, 263i64, 266i64,
            269i64, 272i64, 275i64, 278i64, 281i64, 284i64, 287i64, 290i64,
        ]),
        shape: &[100usize],
        axis: None,
        output: Values::I(&[
            137i64, 17i64, 41i64, 236i64, 11i64, 290i64, 107i64, 8i64, 158i64, 95i64, 53i64,
            194i64, 161i64, 248i64, 254i64, 44i64, 173i64, 122i64, 50i64, 233i64, 128i64, 35i64,
            179i64, 203i64, 218i64, 275i64, 155i64, 134i64, 245i64, 62i64, 83i64, 80i64, 230i64,
            125i64, 206i64, 191i64, 77i64, 176i64, 38i64, 110i64, 182i64, 212i64, 149i64, 74i64,
            2i64, 197i64, 98i64, 56i64, 14i64, 188i64, 59i64, 86i64, 185i64, 32i64, 257i64, 287i64,
            65i64, 92i64, 260i64, 278i64, 251i64, 263i64, 68i64, 20i64, 164i64, 227i64, -7i64,
            140i64, 47i64, 5i64, 104i64, -4i64, 26i64, 29i64, 242i64, 284i64, 269i64, 113i64,
            23i64, 167i64, 272i64, 71i64, 266i64, 281i64, 152i64, 143i64, -1i64, 119i64, 221i64,
            215i64, 146i64, 101i64, 200i64, 209i64, 89i64, 116i64, 131i64, 239i64, 224i64, 170i64,
        ]),
        has: true,
        uint: 0x2688CB97,
    },
    ArrayPermCase {
        label: "seed1_float64_n0",
        seed: 1,
        input: Values::F(&[]),
        shape: &[0usize],
        axis: None,
        output: Values::F(&[]),
        has: false,
        uint: 0x00000000,
    },
    ArrayPermCase {
        label: "seed1_float64_n1",
        seed: 1,
        input: Values::F(&[0xC004000000000000]),
        shape: &[1usize],
        axis: None,
        output: Values::F(&[0xC004000000000000]),
        has: false,
        uint: 0x00000000,
    },
    ArrayPermCase {
        label: "seed1_float64_n2",
        seed: 1,
        input: Values::F(&[0xC004000000000000, 0x400A000000000000]),
        shape: &[2usize],
        axis: None,
        output: Values::F(&[0xC004000000000000, 0x400A000000000000]),
        has: true,
        uint: 0x8306BDF3,
    },
    ArrayPermCase {
        label: "seed1_float64_n10",
        seed: 1,
        input: Values::F(&[
            0xC004000000000000,
            0xBFFDC71C71C71C72,
            0xBFF38E38E38E38E4,
            0xBFE2AAAAAAAAAAAC,
            0x3FAC71C71C71C700,
            0x3FE638E38E38E38C,
            0x3FF5555555555554,
            0x3FFF8E38E38E38E0,
            0x4004E38E38E38E38,
            0x400A000000000000,
        ]),
        shape: &[10usize],
        axis: None,
        output: Values::F(&[
            0x4004E38E38E38E38,
            0x3FAC71C71C71C700,
            0x3FFF8E38E38E38E0,
            0xC004000000000000,
            0xBFFDC71C71C71C72,
            0xBFF38E38E38E38E4,
            0x3FE638E38E38E38C,
            0x400A000000000000,
            0x3FF5555555555554,
            0xBFE2AAAAAAAAAAAC,
        ]),
        has: false,
        uint: 0x6C5F1F45,
    },
    ArrayPermCase {
        label: "seed1_float64_n100",
        seed: 1,
        input: Values::F(&[
            0xC004000000000000,
            0xC003890CEDE62434,
            0xC0031219DBCC4867,
            0xC0029B26C9B26C9B,
            0xC0022433B79890CF,
            0xC001AD40A57EB503,
            0xC001364D9364D936,
            0xC000BF5A814AFD6A,
            0xC00048676F31219E,
            0xBFFFA2E8BA2E8BA3,
            0xBFFEB50295FAD40A,
            0xBFFDC71C71C71C72,
            0xBFFCD9364D9364D9,
            0xBFFBEB50295FAD40,
            0xBFFAFD6A052BF5A8,
            0xBFFA0F83E0F83E10,
            0xBFF9219DBCC48677,
            0xBFF833B79890CEDE,
            0xBFF745D1745D1746,
            0xBFF657EB50295FAD,
            0xBFF56A052BF5A815,
            0xBFF47C1F07C1F07C,
            0xBFF38E38E38E38E4,
            0xBFF2A052BF5A814B,
            0xBFF1B26C9B26C9B2,
            0xBFF0C48676F3121A,
            0xBFEFAD40A57EB502,
            0xBFEDD1745D1745D2,
            0xBFEBF5A814AFD6A0,
            0xBFEA19DBCC486770,
            0xBFE83E0F83E0F83E,
            0xBFE662433B79890E,
            0xBFE48676F31219DC,
            0xBFE2AAAAAAAAAAAA,
            0xBFE0CEDE62433B7A,
            0xBFDDE62433B79890,
            0xBFDA2E8BA2E8BA30,
            0xBFD676F31219DBD0,
            0xBFD2BF5A814AFD68,
            0xBFCE0F83E0F83E10,
            0xBFC6A052BF5A8150,
            0xBFBE62433B798900,
            0xBFAF07C1F07C1F00,
            0xBF64AFD6A052C000,
            0x3FAC71C71C71C700,
            0x3FBD1745D1745D20,
            0x3FC5FAD40A57EB50,
            0x3FCD6A052BF5A810,
            0x3FD26C9B26C9B270,
            0x3FD62433B79890D0,
            0x3FD9DBCC48676F30,
            0x3FDD9364D9364D90,
            0x3FE0A57EB50295FC,
            0x3FE2814AFD6A052C,
            0x3FE45D1745D1745C,
            0x3FE638E38E38E38C,
            0x3FE814AFD6A052C0,
            0x3FE9F07C1F07C1F0,
            0x3FEBCC48676F3120,
            0x3FEDA814AFD6A054,
            0x3FEF83E0F83E0F84,
            0x3FF0AFD6A052BF5A,
            0x3FF19DBCC48676F2,
            0x3FF28BA2E8BA2E8C,
            0x3FF379890CEDE624,
            0x3FF4676F31219DBC,
            0x3FF5555555555556,
            0x3FF6433B79890CEE,
            0x3FF731219DBCC486,
            0x3FF81F07C1F07C20,
            0x3FF90CEDE62433B8,
            0x3FF9FAD40A57EB50,
            0x3FFAE8BA2E8BA2E8,
            0x3FFBD6A052BF5A80,
            0x3FFCC48676F31218,
            0x3FFDB26C9B26C9B4,
            0x3FFEA052BF5A814C,
            0x3FFF8E38E38E38E4,
            0x40003E0F83E0F83E,
            0x4000B50295FAD40A,
            0x40012BF5A814AFD6,
            0x4001A2E8BA2E8BA2,
            0x400219DBCC486770,
            0x400290CEDE62433C,
            0x400307C1F07C1F08,
            0x40037EB50295FAD4,
            0x4003F5A814AFD6A0,
            0x40046C9B26C9B26C,
            0x4004E38E38E38E38,
            0x40055A814AFD6A06,
            0x4005D1745D1745D2,
            0x400648676F31219E,
            0x4006BF5A814AFD6A,
            0x4007364D9364D936,
            0x4007AD40A57EB502,
            0x40082433B79890CE,
            0x40089B26C9B26C9C,
            0x40091219DBCC4868,
            0x4009890CEDE62434,
            0x400A000000000000,
        ]),
        shape: &[100usize],
        axis: None,
        output: Values::F(&[
            0x3FD26C9B26C9B270,
            0xC00048676F31219E,
            0xBFF9219DBCC48677,
            0x4001A2E8BA2E8BA2,
            0xC001364D9364D936,
            0x400A000000000000,
            0xBFD2BF5A814AFD68,
            0xC001AD40A57EB503,
            0x3FE638E38E38E38C,
            0xBFE0CEDE62433B7A,
            0xBFF56A052BF5A815,
            0x3FF6433B79890CEE,
            0x3FE814AFD6A052C0,
            0x40037EB50295FAD4,
            0x40046C9B26C9B26C,
            0xBFF833B79890CEDE,
            0x3FEF83E0F83E0F84,
            0xBF64AFD6A052C000,
            0xBFF657EB50295FAD,
            0x40012BF5A814AFD6,
            0x3FBD1745D1745D20,
            0xBFFAFD6A052BF5A8,
            0x3FF19DBCC48676F2,
            0x3FF90CEDE62433B8,
            0x3FFDB26C9B26C9B4,
            0x4007AD40A57EB502,
            0x3FE45D1745D1745C,
            0x3FCD6A052BF5A810,
            0x400307C1F07C1F08,
            0xBFF2A052BF5A814B,
            0xBFE83E0F83E0F83E,
            0xBFEA19DBCC486770,
            0x4000B50295FAD40A,
            0x3FAC71C71C71C700,
            0x3FF9FAD40A57EB50,
            0x3FF5555555555556,
            0xBFEBF5A814AFD6A0,
            0x3FF0AFD6A052BF5A,
            0xBFFA0F83E0F83E10,
            0xBFCE0F83E0F83E10,
            0x3FF28BA2E8BA2E8C,
            0x3FFBD6A052BF5A80,
            0x3FE0A57EB50295FC,
            0xBFEDD1745D1745D2,
            0xC0029B26C9B26C9B,
            0x3FF731219DBCC486,
            0xBFDDE62433B79890,
            0xBFF47C1F07C1F07C,
            0xC000BF5A814AFD6A,
            0x3FF4676F31219DBC,
            0xBFF38E38E38E38E4,
            0xBFE662433B79890E,
            0x3FF379890CEDE624,
            0xBFFBEB50295FAD40,
            0x4004E38E38E38E38,
            0x4009890CEDE62434,
            0xBFF1B26C9B26C9B2,
            0xBFE2AAAAAAAAAAAA,
            0x40055A814AFD6A06,
            0x40082433B79890CE,
            0x4003F5A814AFD6A0,
            0x4005D1745D1745D2,
            0xBFF0C48676F3121A,
            0xBFFFA2E8BA2E8BA3,
            0x3FE9F07C1F07C1F0,
            0x40003E0F83E0F83E,
            0xC004000000000000,
            0x3FD62433B79890D0,
            0xBFF745D1745D1746,
            0xC0022433B79890CF,
            0xBFD676F31219DBD0,
            0xC003890CEDE62434,
            0xBFFDC71C71C71C72,
            0xBFFCD9364D9364D9,
            0x400290CEDE62433C,
            0x40091219DBCC4868,
            0x4006BF5A814AFD6A,
            0xBFC6A052BF5A8150,
            0xBFFEB50295FAD40A,
            0x3FEBCC48676F3120,
            0x4007364D9364D936,
            0xBFEFAD40A57EB502,
            0x400648676F31219E,
            0x40089B26C9B26C9C,
            0x3FE2814AFD6A052C,
            0x3FD9DBCC48676F30,
            0xC0031219DBCC4867,
            0xBFAF07C1F07C1F00,
            0x3FFEA052BF5A814C,
            0x3FFCC48676F31218,
            0x3FDD9364D9364D90,
            0xBFDA2E8BA2E8BA30,
            0x3FF81F07C1F07C20,
            0x3FFAE8BA2E8BA2E8,
            0xBFE48676F31219DC,
            0xBFBE62433B798900,
            0x3FC5FAD40A57EB50,
            0x400219DBCC486770,
            0x3FFF8E38E38E38E4,
            0x3FEDA814AFD6A054,
        ]),
        has: true,
        uint: 0x2688CB97,
    },
    ArrayPermCase {
        label: "seed42_int64_n0",
        seed: 42,
        input: Values::I(&[]),
        shape: &[0usize],
        axis: None,
        output: Values::I(&[]),
        has: false,
        uint: 0x00000000,
    },
    ArrayPermCase {
        label: "seed42_int64_n1",
        seed: 42,
        input: Values::I(&[-7i64]),
        shape: &[1usize],
        axis: None,
        output: Values::I(&[-7i64]),
        has: false,
        uint: 0x00000000,
    },
    ArrayPermCase {
        label: "seed42_int64_n2",
        seed: 42,
        input: Values::I(&[-7i64, -4i64]),
        shape: &[2usize],
        axis: None,
        output: Values::I(&[-4i64, -7i64]),
        has: true,
        uint: 0xC621FBCD,
    },
    ArrayPermCase {
        label: "seed42_int64_n10",
        seed: 42,
        input: Values::I(&[
            -7i64, -4i64, -1i64, 2i64, 5i64, 8i64, 11i64, 14i64, 17i64, 20i64,
        ]),
        shape: &[10usize],
        axis: None,
        output: Values::I(&[
            8i64, 11i64, -7i64, 14i64, 2i64, -1i64, 5i64, 20i64, -4i64, 17i64,
        ]),
        has: false,
        uint: 0xF9C262ED,
    },
    ArrayPermCase {
        label: "seed42_int64_n100",
        seed: 42,
        input: Values::I(&[
            -7i64, -4i64, -1i64, 2i64, 5i64, 8i64, 11i64, 14i64, 17i64, 20i64, 23i64, 26i64, 29i64,
            32i64, 35i64, 38i64, 41i64, 44i64, 47i64, 50i64, 53i64, 56i64, 59i64, 62i64, 65i64,
            68i64, 71i64, 74i64, 77i64, 80i64, 83i64, 86i64, 89i64, 92i64, 95i64, 98i64, 101i64,
            104i64, 107i64, 110i64, 113i64, 116i64, 119i64, 122i64, 125i64, 128i64, 131i64, 134i64,
            137i64, 140i64, 143i64, 146i64, 149i64, 152i64, 155i64, 158i64, 161i64, 164i64, 167i64,
            170i64, 173i64, 176i64, 179i64, 182i64, 185i64, 188i64, 191i64, 194i64, 197i64, 200i64,
            203i64, 206i64, 209i64, 212i64, 215i64, 218i64, 221i64, 224i64, 227i64, 230i64, 233i64,
            236i64, 239i64, 242i64, 245i64, 248i64, 251i64, 254i64, 257i64, 260i64, 263i64, 266i64,
            269i64, 272i64, 275i64, 278i64, 281i64, 284i64, 287i64, 290i64,
        ]),
        shape: &[100usize],
        axis: None,
        output: Values::I(&[
            170i64, 56i64, 161i64, 47i64, 92i64, 119i64, 143i64, 74i64, 269i64, 206i64, -1i64,
            68i64, 65i64, 149i64, 236i64, 290i64, 146i64, 176i64, 5i64, 284i64, 275i64, 104i64,
            77i64, 233i64, 14i64, 164i64, 230i64, 71i64, 221i64, 227i64, 107i64, -7i64, 251i64,
            131i64, 23i64, 80i64, 203i64, 128i64, 44i64, 110i64, 266i64, 113i64, 260i64, 8i64,
            197i64, -4i64, 278i64, 245i64, 182i64, 2i64, 242i64, 272i64, 53i64, 254i64, 122i64,
            212i64, 89i64, 218i64, 62i64, 281i64, 200i64, 38i64, 137i64, 158i64, 173i64, 20i64,
            179i64, 86i64, 209i64, 41i64, 125i64, 239i64, 194i64, 95i64, 83i64, 167i64, 215i64,
            257i64, 287i64, 155i64, 140i64, 11i64, 263i64, 26i64, 248i64, 116i64, 59i64, 50i64,
            98i64, 185i64, 134i64, 29i64, 152i64, 35i64, 32i64, 191i64, 101i64, 188i64, 224i64,
            17i64,
        ]),
        has: false,
        uint: 0x07E3AD77,
    },
    ArrayPermCase {
        label: "seed42_float64_n0",
        seed: 42,
        input: Values::F(&[]),
        shape: &[0usize],
        axis: None,
        output: Values::F(&[]),
        has: false,
        uint: 0x00000000,
    },
    ArrayPermCase {
        label: "seed42_float64_n1",
        seed: 42,
        input: Values::F(&[0xC004000000000000]),
        shape: &[1usize],
        axis: None,
        output: Values::F(&[0xC004000000000000]),
        has: false,
        uint: 0x00000000,
    },
    ArrayPermCase {
        label: "seed42_float64_n2",
        seed: 42,
        input: Values::F(&[0xC004000000000000, 0x400A000000000000]),
        shape: &[2usize],
        axis: None,
        output: Values::F(&[0x400A000000000000, 0xC004000000000000]),
        has: true,
        uint: 0xC621FBCD,
    },
    ArrayPermCase {
        label: "seed42_float64_n10",
        seed: 42,
        input: Values::F(&[
            0xC004000000000000,
            0xBFFDC71C71C71C72,
            0xBFF38E38E38E38E4,
            0xBFE2AAAAAAAAAAAC,
            0x3FAC71C71C71C700,
            0x3FE638E38E38E38C,
            0x3FF5555555555554,
            0x3FFF8E38E38E38E0,
            0x4004E38E38E38E38,
            0x400A000000000000,
        ]),
        shape: &[10usize],
        axis: None,
        output: Values::F(&[
            0x3FE638E38E38E38C,
            0x3FF5555555555554,
            0xC004000000000000,
            0x3FFF8E38E38E38E0,
            0xBFE2AAAAAAAAAAAC,
            0xBFF38E38E38E38E4,
            0x3FAC71C71C71C700,
            0x400A000000000000,
            0xBFFDC71C71C71C72,
            0x4004E38E38E38E38,
        ]),
        has: false,
        uint: 0xF9C262ED,
    },
    ArrayPermCase {
        label: "seed42_float64_n100",
        seed: 42,
        input: Values::F(&[
            0xC004000000000000,
            0xC003890CEDE62434,
            0xC0031219DBCC4867,
            0xC0029B26C9B26C9B,
            0xC0022433B79890CF,
            0xC001AD40A57EB503,
            0xC001364D9364D936,
            0xC000BF5A814AFD6A,
            0xC00048676F31219E,
            0xBFFFA2E8BA2E8BA3,
            0xBFFEB50295FAD40A,
            0xBFFDC71C71C71C72,
            0xBFFCD9364D9364D9,
            0xBFFBEB50295FAD40,
            0xBFFAFD6A052BF5A8,
            0xBFFA0F83E0F83E10,
            0xBFF9219DBCC48677,
            0xBFF833B79890CEDE,
            0xBFF745D1745D1746,
            0xBFF657EB50295FAD,
            0xBFF56A052BF5A815,
            0xBFF47C1F07C1F07C,
            0xBFF38E38E38E38E4,
            0xBFF2A052BF5A814B,
            0xBFF1B26C9B26C9B2,
            0xBFF0C48676F3121A,
            0xBFEFAD40A57EB502,
            0xBFEDD1745D1745D2,
            0xBFEBF5A814AFD6A0,
            0xBFEA19DBCC486770,
            0xBFE83E0F83E0F83E,
            0xBFE662433B79890E,
            0xBFE48676F31219DC,
            0xBFE2AAAAAAAAAAAA,
            0xBFE0CEDE62433B7A,
            0xBFDDE62433B79890,
            0xBFDA2E8BA2E8BA30,
            0xBFD676F31219DBD0,
            0xBFD2BF5A814AFD68,
            0xBFCE0F83E0F83E10,
            0xBFC6A052BF5A8150,
            0xBFBE62433B798900,
            0xBFAF07C1F07C1F00,
            0xBF64AFD6A052C000,
            0x3FAC71C71C71C700,
            0x3FBD1745D1745D20,
            0x3FC5FAD40A57EB50,
            0x3FCD6A052BF5A810,
            0x3FD26C9B26C9B270,
            0x3FD62433B79890D0,
            0x3FD9DBCC48676F30,
            0x3FDD9364D9364D90,
            0x3FE0A57EB50295FC,
            0x3FE2814AFD6A052C,
            0x3FE45D1745D1745C,
            0x3FE638E38E38E38C,
            0x3FE814AFD6A052C0,
            0x3FE9F07C1F07C1F0,
            0x3FEBCC48676F3120,
            0x3FEDA814AFD6A054,
            0x3FEF83E0F83E0F84,
            0x3FF0AFD6A052BF5A,
            0x3FF19DBCC48676F2,
            0x3FF28BA2E8BA2E8C,
            0x3FF379890CEDE624,
            0x3FF4676F31219DBC,
            0x3FF5555555555556,
            0x3FF6433B79890CEE,
            0x3FF731219DBCC486,
            0x3FF81F07C1F07C20,
            0x3FF90CEDE62433B8,
            0x3FF9FAD40A57EB50,
            0x3FFAE8BA2E8BA2E8,
            0x3FFBD6A052BF5A80,
            0x3FFCC48676F31218,
            0x3FFDB26C9B26C9B4,
            0x3FFEA052BF5A814C,
            0x3FFF8E38E38E38E4,
            0x40003E0F83E0F83E,
            0x4000B50295FAD40A,
            0x40012BF5A814AFD6,
            0x4001A2E8BA2E8BA2,
            0x400219DBCC486770,
            0x400290CEDE62433C,
            0x400307C1F07C1F08,
            0x40037EB50295FAD4,
            0x4003F5A814AFD6A0,
            0x40046C9B26C9B26C,
            0x4004E38E38E38E38,
            0x40055A814AFD6A06,
            0x4005D1745D1745D2,
            0x400648676F31219E,
            0x4006BF5A814AFD6A,
            0x4007364D9364D936,
            0x4007AD40A57EB502,
            0x40082433B79890CE,
            0x40089B26C9B26C9C,
            0x40091219DBCC4868,
            0x4009890CEDE62434,
            0x400A000000000000,
        ]),
        shape: &[100usize],
        axis: None,
        output: Values::F(&[
            0x3FEDA814AFD6A054,
            0xBFF47C1F07C1F07C,
            0x3FE814AFD6A052C0,
            0xBFF745D1745D1746,
            0xBFE2AAAAAAAAAAAA,
            0xBFAF07C1F07C1F00,
            0x3FD9DBCC48676F30,
            0xBFEDD1745D1745D2,
            0x4006BF5A814AFD6A,
            0x3FF9FAD40A57EB50,
            0xC0031219DBCC4867,
            0xBFF0C48676F3121A,
            0xBFF1B26C9B26C9B2,
            0x3FE0A57EB50295FC,
            0x4001A2E8BA2E8BA2,
            0x400A000000000000,
            0x3FDD9364D9364D90,
            0x3FF0AFD6A052BF5A,
            0xC0022433B79890CF,
            0x40091219DBCC4868,
            0x4007AD40A57EB502,
            0xBFD676F31219DBD0,
            0xBFEBF5A814AFD6A0,
            0x40012BF5A814AFD6,
            0xC000BF5A814AFD6A,
            0x3FE9F07C1F07C1F0,
            0x4000B50295FAD40A,
            0xBFEFAD40A57EB502,
            0x3FFEA052BF5A814C,
            0x40003E0F83E0F83E,
            0xBFD2BF5A814AFD68,
            0xC004000000000000,
            0x4003F5A814AFD6A0,
            0x3FC5FAD40A57EB50,
            0xBFFEB50295FAD40A,
            0xBFEA19DBCC486770,
            0x3FF90CEDE62433B8,
            0x3FBD1745D1745D20,
            0xBFF833B79890CEDE,
            0xBFCE0F83E0F83E10,
            0x400648676F31219E,
            0xBFC6A052BF5A8150,
            0x40055A814AFD6A06,
            0xC001AD40A57EB503,
            0x3FF731219DBCC486,
            0xC003890CEDE62434,
            0x40082433B79890CE,
            0x400307C1F07C1F08,
            0x3FF28BA2E8BA2E8C,
            0xC0029B26C9B26C9B,
            0x400290CEDE62433C,
            0x4007364D9364D936,
            0xBFF56A052BF5A815,
            0x40046C9B26C9B26C,
            0xBF64AFD6A052C000,
            0x3FFBD6A052BF5A80,
            0xBFE48676F31219DC,
            0x3FFDB26C9B26C9B4,
            0xBFF2A052BF5A814B,
            0x40089B26C9B26C9C,
            0x3FF81F07C1F07C20,
            0xBFFA0F83E0F83E10,
            0x3FD26C9B26C9B270,
            0x3FE638E38E38E38C,
            0x3FEF83E0F83E0F84,
            0xBFFFA2E8BA2E8BA3,
            0x3FF19DBCC48676F2,
            0xBFE662433B79890E,
            0x3FFAE8BA2E8BA2E8,
            0xBFF9219DBCC48677,
            0x3FAC71C71C71C700,
            0x400219DBCC486770,
            0x3FF6433B79890CEE,
            0xBFE0CEDE62433B7A,
            0xBFE83E0F83E0F83E,
            0x3FEBCC48676F3120,
            0x3FFCC48676F31218,
            0x4004E38E38E38E38,
            0x4009890CEDE62434,
            0x3FE45D1745D1745C,
            0x3FD62433B79890D0,
            0xC001364D9364D936,
            0x4005D1745D1745D2,
            0xBFFDC71C71C71C72,
            0x40037EB50295FAD4,
            0xBFBE62433B798900,
            0xBFF38E38E38E38E4,
            0xBFF657EB50295FAD,
            0xBFDDE62433B79890,
            0x3FF379890CEDE624,
            0x3FCD6A052BF5A810,
            0xBFFCD9364D9364D9,
            0x3FE2814AFD6A052C,
            0xBFFAFD6A052BF5A8,
            0xBFFBEB50295FAD40,
            0x3FF5555555555556,
            0xBFDA2E8BA2E8BA30,
            0x3FF4676F31219DBC,
            0x3FFF8E38E38E38E4,
            0xC00048676F31219E,
        ]),
        has: false,
        uint: 0x07E3AD77,
    },
    ArrayPermCase {
        label: "seed1234_int64_n0",
        seed: 1234,
        input: Values::I(&[]),
        shape: &[0usize],
        axis: None,
        output: Values::I(&[]),
        has: false,
        uint: 0x00000000,
    },
    ArrayPermCase {
        label: "seed1234_int64_n1",
        seed: 1234,
        input: Values::I(&[-7i64]),
        shape: &[1usize],
        axis: None,
        output: Values::I(&[-7i64]),
        has: false,
        uint: 0x00000000,
    },
    ArrayPermCase {
        label: "seed1234_int64_n2",
        seed: 1234,
        input: Values::I(&[-7i64, -4i64]),
        shape: &[2usize],
        axis: None,
        output: Values::I(&[-4i64, -7i64]),
        has: true,
        uint: 0xFA08FEF3,
    },
    ArrayPermCase {
        label: "seed1234_int64_n10",
        seed: 1234,
        input: Values::I(&[
            -7i64, -4i64, -1i64, 2i64, 5i64, 8i64, 11i64, 14i64, 17i64, 20i64,
        ]),
        shape: &[10usize],
        axis: None,
        output: Values::I(&[
            17i64, 20i64, 8i64, -7i64, -1i64, 11i64, 5i64, 14i64, -4i64, 2i64,
        ]),
        has: true,
        uint: 0x1E3B3A1F,
    },
    ArrayPermCase {
        label: "seed1234_int64_n100",
        seed: 1234,
        input: Values::I(&[
            -7i64, -4i64, -1i64, 2i64, 5i64, 8i64, 11i64, 14i64, 17i64, 20i64, 23i64, 26i64, 29i64,
            32i64, 35i64, 38i64, 41i64, 44i64, 47i64, 50i64, 53i64, 56i64, 59i64, 62i64, 65i64,
            68i64, 71i64, 74i64, 77i64, 80i64, 83i64, 86i64, 89i64, 92i64, 95i64, 98i64, 101i64,
            104i64, 107i64, 110i64, 113i64, 116i64, 119i64, 122i64, 125i64, 128i64, 131i64, 134i64,
            137i64, 140i64, 143i64, 146i64, 149i64, 152i64, 155i64, 158i64, 161i64, 164i64, 167i64,
            170i64, 173i64, 176i64, 179i64, 182i64, 185i64, 188i64, 191i64, 194i64, 197i64, 200i64,
            203i64, 206i64, 209i64, 212i64, 215i64, 218i64, 221i64, 224i64, 227i64, 230i64, 233i64,
            236i64, 239i64, 242i64, 245i64, 248i64, 251i64, 254i64, 257i64, 260i64, 263i64, 266i64,
            269i64, 272i64, 275i64, 278i64, 281i64, 284i64, 287i64, 290i64,
        ]),
        shape: &[100usize],
        axis: None,
        output: Values::I(&[
            71i64, 251i64, 245i64, 161i64, 191i64, 113i64, 260i64, 236i64, 290i64, 50i64, 284i64,
            266i64, 281i64, 119i64, 38i64, 269i64, 59i64, 125i64, 65i64, 110i64, 206i64, 218i64,
            170i64, 56i64, 194i64, 92i64, 176i64, 89i64, 257i64, 23i64, 143i64, 95i64, 47i64,
            275i64, 68i64, 200i64, 215i64, 116i64, 221i64, 164i64, 227i64, 8i64, 188i64, 83i64,
            29i64, 98i64, 263i64, 140i64, 248i64, 122i64, 131i64, 230i64, 20i64, 152i64, 53i64,
            146i64, 32i64, 272i64, 197i64, 182i64, 212i64, 80i64, 41i64, 77i64, 158i64, 134i64,
            107i64, 101i64, 233i64, 62i64, 287i64, 185i64, 179i64, -7i64, 104i64, 26i64, 209i64,
            254i64, 128i64, 44i64, 242i64, 2i64, 17i64, 224i64, -1i64, 137i64, 155i64, 173i64,
            11i64, 74i64, 278i64, 14i64, 86i64, 203i64, 5i64, 239i64, 35i64, 149i64, -4i64, 167i64,
        ]),
        has: true,
        uint: 0x73BEE7A3,
    },
    ArrayPermCase {
        label: "seed1234_float64_n0",
        seed: 1234,
        input: Values::F(&[]),
        shape: &[0usize],
        axis: None,
        output: Values::F(&[]),
        has: false,
        uint: 0x00000000,
    },
    ArrayPermCase {
        label: "seed1234_float64_n1",
        seed: 1234,
        input: Values::F(&[0xC004000000000000]),
        shape: &[1usize],
        axis: None,
        output: Values::F(&[0xC004000000000000]),
        has: false,
        uint: 0x00000000,
    },
    ArrayPermCase {
        label: "seed1234_float64_n2",
        seed: 1234,
        input: Values::F(&[0xC004000000000000, 0x400A000000000000]),
        shape: &[2usize],
        axis: None,
        output: Values::F(&[0x400A000000000000, 0xC004000000000000]),
        has: true,
        uint: 0xFA08FEF3,
    },
    ArrayPermCase {
        label: "seed1234_float64_n10",
        seed: 1234,
        input: Values::F(&[
            0xC004000000000000,
            0xBFFDC71C71C71C72,
            0xBFF38E38E38E38E4,
            0xBFE2AAAAAAAAAAAC,
            0x3FAC71C71C71C700,
            0x3FE638E38E38E38C,
            0x3FF5555555555554,
            0x3FFF8E38E38E38E0,
            0x4004E38E38E38E38,
            0x400A000000000000,
        ]),
        shape: &[10usize],
        axis: None,
        output: Values::F(&[
            0x4004E38E38E38E38,
            0x400A000000000000,
            0x3FE638E38E38E38C,
            0xC004000000000000,
            0xBFF38E38E38E38E4,
            0x3FF5555555555554,
            0x3FAC71C71C71C700,
            0x3FFF8E38E38E38E0,
            0xBFFDC71C71C71C72,
            0xBFE2AAAAAAAAAAAC,
        ]),
        has: true,
        uint: 0x1E3B3A1F,
    },
    ArrayPermCase {
        label: "seed1234_float64_n100",
        seed: 1234,
        input: Values::F(&[
            0xC004000000000000,
            0xC003890CEDE62434,
            0xC0031219DBCC4867,
            0xC0029B26C9B26C9B,
            0xC0022433B79890CF,
            0xC001AD40A57EB503,
            0xC001364D9364D936,
            0xC000BF5A814AFD6A,
            0xC00048676F31219E,
            0xBFFFA2E8BA2E8BA3,
            0xBFFEB50295FAD40A,
            0xBFFDC71C71C71C72,
            0xBFFCD9364D9364D9,
            0xBFFBEB50295FAD40,
            0xBFFAFD6A052BF5A8,
            0xBFFA0F83E0F83E10,
            0xBFF9219DBCC48677,
            0xBFF833B79890CEDE,
            0xBFF745D1745D1746,
            0xBFF657EB50295FAD,
            0xBFF56A052BF5A815,
            0xBFF47C1F07C1F07C,
            0xBFF38E38E38E38E4,
            0xBFF2A052BF5A814B,
            0xBFF1B26C9B26C9B2,
            0xBFF0C48676F3121A,
            0xBFEFAD40A57EB502,
            0xBFEDD1745D1745D2,
            0xBFEBF5A814AFD6A0,
            0xBFEA19DBCC486770,
            0xBFE83E0F83E0F83E,
            0xBFE662433B79890E,
            0xBFE48676F31219DC,
            0xBFE2AAAAAAAAAAAA,
            0xBFE0CEDE62433B7A,
            0xBFDDE62433B79890,
            0xBFDA2E8BA2E8BA30,
            0xBFD676F31219DBD0,
            0xBFD2BF5A814AFD68,
            0xBFCE0F83E0F83E10,
            0xBFC6A052BF5A8150,
            0xBFBE62433B798900,
            0xBFAF07C1F07C1F00,
            0xBF64AFD6A052C000,
            0x3FAC71C71C71C700,
            0x3FBD1745D1745D20,
            0x3FC5FAD40A57EB50,
            0x3FCD6A052BF5A810,
            0x3FD26C9B26C9B270,
            0x3FD62433B79890D0,
            0x3FD9DBCC48676F30,
            0x3FDD9364D9364D90,
            0x3FE0A57EB50295FC,
            0x3FE2814AFD6A052C,
            0x3FE45D1745D1745C,
            0x3FE638E38E38E38C,
            0x3FE814AFD6A052C0,
            0x3FE9F07C1F07C1F0,
            0x3FEBCC48676F3120,
            0x3FEDA814AFD6A054,
            0x3FEF83E0F83E0F84,
            0x3FF0AFD6A052BF5A,
            0x3FF19DBCC48676F2,
            0x3FF28BA2E8BA2E8C,
            0x3FF379890CEDE624,
            0x3FF4676F31219DBC,
            0x3FF5555555555556,
            0x3FF6433B79890CEE,
            0x3FF731219DBCC486,
            0x3FF81F07C1F07C20,
            0x3FF90CEDE62433B8,
            0x3FF9FAD40A57EB50,
            0x3FFAE8BA2E8BA2E8,
            0x3FFBD6A052BF5A80,
            0x3FFCC48676F31218,
            0x3FFDB26C9B26C9B4,
            0x3FFEA052BF5A814C,
            0x3FFF8E38E38E38E4,
            0x40003E0F83E0F83E,
            0x4000B50295FAD40A,
            0x40012BF5A814AFD6,
            0x4001A2E8BA2E8BA2,
            0x400219DBCC486770,
            0x400290CEDE62433C,
            0x400307C1F07C1F08,
            0x40037EB50295FAD4,
            0x4003F5A814AFD6A0,
            0x40046C9B26C9B26C,
            0x4004E38E38E38E38,
            0x40055A814AFD6A06,
            0x4005D1745D1745D2,
            0x400648676F31219E,
            0x4006BF5A814AFD6A,
            0x4007364D9364D936,
            0x4007AD40A57EB502,
            0x40082433B79890CE,
            0x40089B26C9B26C9C,
            0x40091219DBCC4868,
            0x4009890CEDE62434,
            0x400A000000000000,
        ]),
        shape: &[100usize],
        axis: None,
        output: Values::F(&[
            0xBFEFAD40A57EB502,
            0x4003F5A814AFD6A0,
            0x400307C1F07C1F08,
            0x3FE814AFD6A052C0,
            0x3FF5555555555556,
            0xBFC6A052BF5A8150,
            0x40055A814AFD6A06,
            0x4001A2E8BA2E8BA2,
            0x400A000000000000,
            0xBFF657EB50295FAD,
            0x40091219DBCC4868,
            0x400648676F31219E,
            0x40089B26C9B26C9C,
            0xBFAF07C1F07C1F00,
            0xBFFA0F83E0F83E10,
            0x4006BF5A814AFD6A,
            0xBFF38E38E38E38E4,
            0x3FAC71C71C71C700,
            0xBFF1B26C9B26C9B2,
            0xBFCE0F83E0F83E10,
            0x3FF9FAD40A57EB50,
            0x3FFDB26C9B26C9B4,
            0x3FEDA814AFD6A054,
            0xBFF47C1F07C1F07C,
            0x3FF6433B79890CEE,
            0xBFE2AAAAAAAAAAAA,
            0x3FF0AFD6A052BF5A,
            0xBFE48676F31219DC,
            0x4004E38E38E38E38,
            0xBFFEB50295FAD40A,
            0x3FD9DBCC48676F30,
            0xBFE0CEDE62433B7A,
            0xBFF745D1745D1746,
            0x4007AD40A57EB502,
            0xBFF0C48676F3121A,
            0x3FF81F07C1F07C20,
            0x3FFCC48676F31218,
            0xBFBE62433B798900,
            0x3FFEA052BF5A814C,
            0x3FE9F07C1F07C1F0,
            0x40003E0F83E0F83E,
            0xC001AD40A57EB503,
            0x3FF4676F31219DBC,
            0xBFE83E0F83E0F83E,
            0xBFFCD9364D9364D9,
            0xBFDDE62433B79890,
            0x4005D1745D1745D2,
            0x3FD62433B79890D0,
            0x40037EB50295FAD4,
            0xBF64AFD6A052C000,
            0x3FC5FAD40A57EB50,
            0x4000B50295FAD40A,
            0xBFFFA2E8BA2E8BA3,
            0x3FE2814AFD6A052C,
            0xBFF56A052BF5A815,
            0x3FDD9364D9364D90,
            0xBFFBEB50295FAD40,
            0x4007364D9364D936,
            0x3FF731219DBCC486,
            0x3FF28BA2E8BA2E8C,
            0x3FFBD6A052BF5A80,
            0xBFEA19DBCC486770,
            0xBFF9219DBCC48677,
            0xBFEBF5A814AFD6A0,
            0x3FE638E38E38E38C,
            0x3FCD6A052BF5A810,
            0xBFD2BF5A814AFD68,
            0xBFDA2E8BA2E8BA30,
            0x40012BF5A814AFD6,
            0xBFF2A052BF5A814B,
            0x4009890CEDE62434,
            0x3FF379890CEDE624,
            0x3FF19DBCC48676F2,
            0xC004000000000000,
            0xBFD676F31219DBD0,
            0xBFFDC71C71C71C72,
            0x3FFAE8BA2E8BA2E8,
            0x40046C9B26C9B26C,
            0x3FBD1745D1745D20,
            0xBFF833B79890CEDE,
            0x400290CEDE62433C,
            0xC0029B26C9B26C9B,
            0xC00048676F31219E,
            0x3FFF8E38E38E38E4,
            0xC0031219DBCC4867,
            0x3FD26C9B26C9B270,
            0x3FE45D1745D1745C,
            0x3FEF83E0F83E0F84,
            0xC001364D9364D936,
            0xBFEDD1745D1745D2,
            0x40082433B79890CE,
            0xC000BF5A814AFD6A,
            0xBFE662433B79890E,
            0x3FF90CEDE62433B8,
            0xC0022433B79890CF,
            0x400219DBCC486770,
            0xBFFAFD6A052BF5A8,
            0x3FE0A57EB50295FC,
            0xC003890CEDE62434,
            0x3FEBCC48676F3120,
        ]),
        has: true,
        uint: 0x73BEE7A3,
    },
];
const PERM_ARRAY_2D_CASES: &[ArrayPermCase] = &[
    ArrayPermCase {
        label: "seed0_int64_axis0",
        seed: 0,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(0isize),
        output: Values::I(&[
            8i64, 9i64, 10i64, 11i64, 0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64,
        ]),
        has: false,
        uint: 0x4510BDF8,
    },
    ArrayPermCase {
        label: "seed0_int64_axis1",
        seed: 0,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(1isize),
        output: Values::I(&[
            2i64, 0i64, 1i64, 3i64, 6i64, 4i64, 5i64, 7i64, 10i64, 8i64, 9i64, 11i64,
        ]),
        has: false,
        uint: 0x4510BDF8,
    },
    ArrayPermCase {
        label: "seed0_int64_axis-1",
        seed: 0,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(-1isize),
        output: Values::I(&[
            2i64, 0i64, 1i64, 3i64, 6i64, 4i64, 5i64, 7i64, 10i64, 8i64, 9i64, 11i64,
        ]),
        has: false,
        uint: 0x4510BDF8,
    },
    ArrayPermCase {
        label: "seed1_int64_axis0",
        seed: 1,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(0isize),
        output: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        has: false,
        uint: 0xF35196BB,
    },
    ArrayPermCase {
        label: "seed1_int64_axis1",
        seed: 1,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(1isize),
        output: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        has: false,
        uint: 0xF35196BB,
    },
    ArrayPermCase {
        label: "seed1_int64_axis-1",
        seed: 1,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(-1isize),
        output: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        has: false,
        uint: 0xF35196BB,
    },
    ArrayPermCase {
        label: "seed42_int64_axis0",
        seed: 42,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(0isize),
        output: Values::I(&[
            8i64, 9i64, 10i64, 11i64, 4i64, 5i64, 6i64, 7i64, 0i64, 1i64, 2i64, 3i64,
        ]),
        has: false,
        uint: 0xC621FBCD,
    },
    ArrayPermCase {
        label: "seed42_int64_axis1",
        seed: 42,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(1isize),
        output: Values::I(&[
            3i64, 2i64, 1i64, 0i64, 7i64, 6i64, 5i64, 4i64, 11i64, 10i64, 9i64, 8i64,
        ]),
        has: true,
        uint: 0x705A5661,
    },
    ArrayPermCase {
        label: "seed42_int64_axis-1",
        seed: 42,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(-1isize),
        output: Values::I(&[
            3i64, 2i64, 1i64, 0i64, 7i64, 6i64, 5i64, 4i64, 11i64, 10i64, 9i64, 8i64,
        ]),
        has: true,
        uint: 0x705A5661,
    },
    ArrayPermCase {
        label: "seed1234_int64_axis0",
        seed: 1234,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(0isize),
        output: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        has: false,
        uint: 0xFA08FEF3,
    },
    ArrayPermCase {
        label: "seed1234_int64_axis1",
        seed: 1234,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(1isize),
        output: Values::I(&[
            0i64, 3i64, 1i64, 2i64, 4i64, 7i64, 5i64, 6i64, 8i64, 11i64, 9i64, 10i64,
        ]),
        has: false,
        uint: 0x615481F7,
    },
    ArrayPermCase {
        label: "seed1234_int64_axis-1",
        seed: 1234,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(-1isize),
        output: Values::I(&[
            0i64, 3i64, 1i64, 2i64, 4i64, 7i64, 5i64, 6i64, 8i64, 11i64, 9i64, 10i64,
        ]),
        has: false,
        uint: 0x615481F7,
    },
    ArrayPermCase {
        label: "seed0_float64_axis0",
        seed: 0,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(0isize),
        output: Values::F(&[
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
        ]),
        has: false,
        uint: 0x4510BDF8,
    },
    ArrayPermCase {
        label: "seed0_float64_axis1",
        seed: 0,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(1isize),
        output: Values::F(&[
            0xBFF0000000000000,
            0xC008000000000000,
            0xC000000000000000,
            0x0000000000000000,
            0x4008000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4010000000000000,
            0x401C000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x4020000000000000,
        ]),
        has: false,
        uint: 0x4510BDF8,
    },
    ArrayPermCase {
        label: "seed42_float64_axis0",
        seed: 42,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(0isize),
        output: Values::F(&[
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
        ]),
        has: false,
        uint: 0xC621FBCD,
    },
    ArrayPermCase {
        label: "seed42_float64_axis1",
        seed: 42,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(1isize),
        output: Values::F(&[
            0x0000000000000000,
            0xBFF0000000000000,
            0xC000000000000000,
            0xC008000000000000,
            0x4010000000000000,
            0x4008000000000000,
            0x4000000000000000,
            0x3FF0000000000000,
            0x4020000000000000,
            0x401C000000000000,
            0x4018000000000000,
            0x4014000000000000,
        ]),
        has: true,
        uint: 0x705A5661,
    },
];

const SHUFFLE_CASES: &[ShuffleCase] = &[
    ShuffleCase {
        label: "seed0_int64_n0",
        seed: 0,
        input: Values::I(&[]),
        shape: &[0usize],
        axis: Some(0isize),
        output: Values::I(&[]),
        has: false,
        uint: 0x00000000,
    },
    ShuffleCase {
        label: "seed0_int64_n1",
        seed: 0,
        input: Values::I(&[0i64]),
        shape: &[1usize],
        axis: Some(0isize),
        output: Values::I(&[0i64]),
        has: false,
        uint: 0x00000000,
    },
    ShuffleCase {
        label: "seed0_int64_n2",
        seed: 0,
        input: Values::I(&[0i64, 1i64]),
        shape: &[2usize],
        axis: Some(0isize),
        output: Values::I(&[0i64, 1i64]),
        has: true,
        uint: 0xA30FEBCF,
    },
    ShuffleCase {
        label: "seed0_int64_n10",
        seed: 0,
        input: Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64]),
        shape: &[10usize],
        axis: Some(0isize),
        output: Values::I(&[4i64, 6i64, 2i64, 7i64, 3i64, 5i64, 9i64, 0i64, 8i64, 1i64]),
        has: false,
        uint: 0xE9AA5979,
    },
    ShuffleCase {
        label: "seed0_int64_n100",
        seed: 0,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64, 12i64, 13i64,
            14i64, 15i64, 16i64, 17i64, 18i64, 19i64, 20i64, 21i64, 22i64, 23i64, 24i64, 25i64,
            26i64, 27i64, 28i64, 29i64, 30i64, 31i64, 32i64, 33i64, 34i64, 35i64, 36i64, 37i64,
            38i64, 39i64, 40i64, 41i64, 42i64, 43i64, 44i64, 45i64, 46i64, 47i64, 48i64, 49i64,
            50i64, 51i64, 52i64, 53i64, 54i64, 55i64, 56i64, 57i64, 58i64, 59i64, 60i64, 61i64,
            62i64, 63i64, 64i64, 65i64, 66i64, 67i64, 68i64, 69i64, 70i64, 71i64, 72i64, 73i64,
            74i64, 75i64, 76i64, 77i64, 78i64, 79i64, 80i64, 81i64, 82i64, 83i64, 84i64, 85i64,
            86i64, 87i64, 88i64, 89i64, 90i64, 91i64, 92i64, 93i64, 94i64, 95i64, 96i64, 97i64,
            98i64, 99i64,
        ]),
        shape: &[100usize],
        axis: Some(0isize),
        output: Values::I(&[
            82i64, 36i64, 20i64, 5i64, 93i64, 16i64, 94i64, 52i64, 72i64, 90i64, 83i64, 13i64,
            81i64, 37i64, 11i64, 10i64, 75i64, 8i64, 27i64, 9i64, 97i64, 23i64, 22i64, 19i64,
            50i64, 98i64, 85i64, 44i64, 71i64, 4i64, 25i64, 70i64, 34i64, 39i64, 64i64, 57i64,
            65i64, 42i64, 66i64, 15i64, 30i64, 2i64, 35i64, 86i64, 43i64, 17i64, 74i64, 28i64,
            87i64, 18i64, 80i64, 3i64, 1i64, 55i64, 53i64, 24i64, 68i64, 21i64, 47i64, 0i64, 60i64,
            6i64, 62i64, 67i64, 45i64, 84i64, 26i64, 51i64, 49i64, 91i64, 92i64, 99i64, 40i64,
            61i64, 12i64, 32i64, 96i64, 46i64, 58i64, 14i64, 73i64, 38i64, 88i64, 31i64, 89i64,
            48i64, 77i64, 76i64, 7i64, 63i64, 69i64, 78i64, 59i64, 54i64, 29i64, 41i64, 56i64,
            33i64, 79i64, 95i64,
        ]),
        has: false,
        uint: 0x5D77DC28,
    },
    ShuffleCase {
        label: "seed0_int64_shape2x3_axis0",
        seed: 0,
        input: Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64]),
        shape: &[2usize, 3usize],
        axis: Some(0isize),
        output: Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64]),
        has: true,
        uint: 0xA30FEBCF,
    },
    ShuffleCase {
        label: "seed0_int64_shape2x3_axis1",
        seed: 0,
        input: Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64]),
        shape: &[2usize, 3usize],
        axis: Some(1isize),
        output: Values::I(&[2i64, 0i64, 1i64, 5i64, 3i64, 4i64]),
        has: false,
        uint: 0x4510BDF8,
    },
    ShuffleCase {
        label: "seed0_int64_shape2x3_axis-1",
        seed: 0,
        input: Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64]),
        shape: &[2usize, 3usize],
        axis: Some(-1isize),
        output: Values::I(&[2i64, 0i64, 1i64, 5i64, 3i64, 4i64]),
        has: false,
        uint: 0x4510BDF8,
    },
    ShuffleCase {
        label: "seed0_float64_n0",
        seed: 0,
        input: Values::F(&[]),
        shape: &[0usize],
        axis: Some(0isize),
        output: Values::F(&[]),
        has: false,
        uint: 0x00000000,
    },
    ShuffleCase {
        label: "seed0_float64_n1",
        seed: 0,
        input: Values::F(&[0xC004000000000000]),
        shape: &[1usize],
        axis: Some(0isize),
        output: Values::F(&[0xC004000000000000]),
        has: false,
        uint: 0x00000000,
    },
    ShuffleCase {
        label: "seed0_float64_n2",
        seed: 0,
        input: Values::F(&[0xC004000000000000, 0x400A000000000000]),
        shape: &[2usize],
        axis: Some(0isize),
        output: Values::F(&[0xC004000000000000, 0x400A000000000000]),
        has: true,
        uint: 0xA30FEBCF,
    },
    ShuffleCase {
        label: "seed0_float64_n10",
        seed: 0,
        input: Values::F(&[
            0xC004000000000000,
            0xBFFDC71C71C71C72,
            0xBFF38E38E38E38E4,
            0xBFE2AAAAAAAAAAAC,
            0x3FAC71C71C71C700,
            0x3FE638E38E38E38C,
            0x3FF5555555555554,
            0x3FFF8E38E38E38E0,
            0x4004E38E38E38E38,
            0x400A000000000000,
        ]),
        shape: &[10usize],
        axis: Some(0isize),
        output: Values::F(&[
            0x3FAC71C71C71C700,
            0x3FF5555555555554,
            0xBFF38E38E38E38E4,
            0x3FFF8E38E38E38E0,
            0xBFE2AAAAAAAAAAAC,
            0x3FE638E38E38E38C,
            0x400A000000000000,
            0xC004000000000000,
            0x4004E38E38E38E38,
            0xBFFDC71C71C71C72,
        ]),
        has: false,
        uint: 0xE9AA5979,
    },
    ShuffleCase {
        label: "seed0_float64_n100",
        seed: 0,
        input: Values::F(&[
            0xC004000000000000,
            0xC003890CEDE62434,
            0xC0031219DBCC4867,
            0xC0029B26C9B26C9B,
            0xC0022433B79890CF,
            0xC001AD40A57EB503,
            0xC001364D9364D936,
            0xC000BF5A814AFD6A,
            0xC00048676F31219E,
            0xBFFFA2E8BA2E8BA3,
            0xBFFEB50295FAD40A,
            0xBFFDC71C71C71C72,
            0xBFFCD9364D9364D9,
            0xBFFBEB50295FAD40,
            0xBFFAFD6A052BF5A8,
            0xBFFA0F83E0F83E10,
            0xBFF9219DBCC48677,
            0xBFF833B79890CEDE,
            0xBFF745D1745D1746,
            0xBFF657EB50295FAD,
            0xBFF56A052BF5A815,
            0xBFF47C1F07C1F07C,
            0xBFF38E38E38E38E4,
            0xBFF2A052BF5A814B,
            0xBFF1B26C9B26C9B2,
            0xBFF0C48676F3121A,
            0xBFEFAD40A57EB502,
            0xBFEDD1745D1745D2,
            0xBFEBF5A814AFD6A0,
            0xBFEA19DBCC486770,
            0xBFE83E0F83E0F83E,
            0xBFE662433B79890E,
            0xBFE48676F31219DC,
            0xBFE2AAAAAAAAAAAA,
            0xBFE0CEDE62433B7A,
            0xBFDDE62433B79890,
            0xBFDA2E8BA2E8BA30,
            0xBFD676F31219DBD0,
            0xBFD2BF5A814AFD68,
            0xBFCE0F83E0F83E10,
            0xBFC6A052BF5A8150,
            0xBFBE62433B798900,
            0xBFAF07C1F07C1F00,
            0xBF64AFD6A052C000,
            0x3FAC71C71C71C700,
            0x3FBD1745D1745D20,
            0x3FC5FAD40A57EB50,
            0x3FCD6A052BF5A810,
            0x3FD26C9B26C9B270,
            0x3FD62433B79890D0,
            0x3FD9DBCC48676F30,
            0x3FDD9364D9364D90,
            0x3FE0A57EB50295FC,
            0x3FE2814AFD6A052C,
            0x3FE45D1745D1745C,
            0x3FE638E38E38E38C,
            0x3FE814AFD6A052C0,
            0x3FE9F07C1F07C1F0,
            0x3FEBCC48676F3120,
            0x3FEDA814AFD6A054,
            0x3FEF83E0F83E0F84,
            0x3FF0AFD6A052BF5A,
            0x3FF19DBCC48676F2,
            0x3FF28BA2E8BA2E8C,
            0x3FF379890CEDE624,
            0x3FF4676F31219DBC,
            0x3FF5555555555556,
            0x3FF6433B79890CEE,
            0x3FF731219DBCC486,
            0x3FF81F07C1F07C20,
            0x3FF90CEDE62433B8,
            0x3FF9FAD40A57EB50,
            0x3FFAE8BA2E8BA2E8,
            0x3FFBD6A052BF5A80,
            0x3FFCC48676F31218,
            0x3FFDB26C9B26C9B4,
            0x3FFEA052BF5A814C,
            0x3FFF8E38E38E38E4,
            0x40003E0F83E0F83E,
            0x4000B50295FAD40A,
            0x40012BF5A814AFD6,
            0x4001A2E8BA2E8BA2,
            0x400219DBCC486770,
            0x400290CEDE62433C,
            0x400307C1F07C1F08,
            0x40037EB50295FAD4,
            0x4003F5A814AFD6A0,
            0x40046C9B26C9B26C,
            0x4004E38E38E38E38,
            0x40055A814AFD6A06,
            0x4005D1745D1745D2,
            0x400648676F31219E,
            0x4006BF5A814AFD6A,
            0x4007364D9364D936,
            0x4007AD40A57EB502,
            0x40082433B79890CE,
            0x40089B26C9B26C9C,
            0x40091219DBCC4868,
            0x4009890CEDE62434,
            0x400A000000000000,
        ]),
        shape: &[100usize],
        axis: Some(0isize),
        output: Values::F(&[
            0x400219DBCC486770,
            0xBFDA2E8BA2E8BA30,
            0xBFF56A052BF5A815,
            0xC001AD40A57EB503,
            0x4007364D9364D936,
            0xBFF9219DBCC48677,
            0x4007AD40A57EB502,
            0x3FE0A57EB50295FC,
            0x3FFAE8BA2E8BA2E8,
            0x4005D1745D1745D2,
            0x400290CEDE62433C,
            0xBFFBEB50295FAD40,
            0x4001A2E8BA2E8BA2,
            0xBFD676F31219DBD0,
            0xBFFDC71C71C71C72,
            0xBFFEB50295FAD40A,
            0x3FFDB26C9B26C9B4,
            0xC00048676F31219E,
            0xBFEDD1745D1745D2,
            0xBFFFA2E8BA2E8BA3,
            0x40091219DBCC4868,
            0xBFF2A052BF5A814B,
            0xBFF38E38E38E38E4,
            0xBFF657EB50295FAD,
            0x3FD9DBCC48676F30,
            0x4009890CEDE62434,
            0x40037EB50295FAD4,
            0x3FAC71C71C71C700,
            0x3FF9FAD40A57EB50,
            0xC0022433B79890CF,
            0xBFF0C48676F3121A,
            0x3FF90CEDE62433B8,
            0xBFE0CEDE62433B7A,
            0xBFCE0F83E0F83E10,
            0x3FF379890CEDE624,
            0x3FE9F07C1F07C1F0,
            0x3FF4676F31219DBC,
            0xBFAF07C1F07C1F00,
            0x3FF5555555555556,
            0xBFFA0F83E0F83E10,
            0xBFE83E0F83E0F83E,
            0xC0031219DBCC4867,
            0xBFDDE62433B79890,
            0x4003F5A814AFD6A0,
            0xBF64AFD6A052C000,
            0xBFF833B79890CEDE,
            0x3FFCC48676F31218,
            0xBFEBF5A814AFD6A0,
            0x40046C9B26C9B26C,
            0xBFF745D1745D1746,
            0x40012BF5A814AFD6,
            0xC0029B26C9B26C9B,
            0xC003890CEDE62434,
            0x3FE638E38E38E38C,
            0x3FE2814AFD6A052C,
            0xBFF1B26C9B26C9B2,
            0x3FF731219DBCC486,
            0xBFF47C1F07C1F07C,
            0x3FCD6A052BF5A810,
            0xC004000000000000,
            0x3FEF83E0F83E0F84,
            0xC001364D9364D936,
            0x3FF19DBCC48676F2,
            0x3FF6433B79890CEE,
            0x3FBD1745D1745D20,
            0x400307C1F07C1F08,
            0xBFEFAD40A57EB502,
            0x3FDD9364D9364D90,
            0x3FD62433B79890D0,
            0x400648676F31219E,
            0x4006BF5A814AFD6A,
            0x400A000000000000,
            0xBFC6A052BF5A8150,
            0x3FF0AFD6A052BF5A,
            0xBFFCD9364D9364D9,
            0xBFE48676F31219DC,
            0x40089B26C9B26C9C,
            0x3FC5FAD40A57EB50,
            0x3FEBCC48676F3120,
            0xBFFAFD6A052BF5A8,
            0x3FFBD6A052BF5A80,
            0xBFD2BF5A814AFD68,
            0x4004E38E38E38E38,
            0xBFE662433B79890E,
            0x40055A814AFD6A06,
            0x3FD26C9B26C9B270,
            0x3FFF8E38E38E38E4,
            0x3FFEA052BF5A814C,
            0xC000BF5A814AFD6A,
            0x3FF28BA2E8BA2E8C,
            0x3FF81F07C1F07C20,
            0x40003E0F83E0F83E,
            0x3FEDA814AFD6A054,
            0x3FE45D1745D1745C,
            0xBFEA19DBCC486770,
            0xBFBE62433B798900,
            0x3FE814AFD6A052C0,
            0xBFE2AAAAAAAAAAAA,
            0x4000B50295FAD40A,
            0x40082433B79890CE,
        ]),
        has: false,
        uint: 0x5D77DC28,
    },
    ShuffleCase {
        label: "seed0_float64_shape2x3_axis0",
        seed: 0,
        input: Values::F(&[
            0xC004000000000000,
            0xBFF599999999999A,
            0xBFC99999999999A0,
            0x3FEE666666666664,
            0x4000CCCCCCCCCCCC,
            0x400A000000000000,
        ]),
        shape: &[2usize, 3usize],
        axis: Some(0isize),
        output: Values::F(&[
            0xC004000000000000,
            0xBFF599999999999A,
            0xBFC99999999999A0,
            0x3FEE666666666664,
            0x4000CCCCCCCCCCCC,
            0x400A000000000000,
        ]),
        has: true,
        uint: 0xA30FEBCF,
    },
    ShuffleCase {
        label: "seed0_float64_shape2x3_axis1",
        seed: 0,
        input: Values::F(&[
            0xC004000000000000,
            0xBFF599999999999A,
            0xBFC99999999999A0,
            0x3FEE666666666664,
            0x4000CCCCCCCCCCCC,
            0x400A000000000000,
        ]),
        shape: &[2usize, 3usize],
        axis: Some(1isize),
        output: Values::F(&[
            0xBFC99999999999A0,
            0xC004000000000000,
            0xBFF599999999999A,
            0x400A000000000000,
            0x3FEE666666666664,
            0x4000CCCCCCCCCCCC,
        ]),
        has: false,
        uint: 0x4510BDF8,
    },
    ShuffleCase {
        label: "seed0_float64_shape2x3_axis-1",
        seed: 0,
        input: Values::F(&[
            0xC004000000000000,
            0xBFF599999999999A,
            0xBFC99999999999A0,
            0x3FEE666666666664,
            0x4000CCCCCCCCCCCC,
            0x400A000000000000,
        ]),
        shape: &[2usize, 3usize],
        axis: Some(-1isize),
        output: Values::F(&[
            0xBFC99999999999A0,
            0xC004000000000000,
            0xBFF599999999999A,
            0x400A000000000000,
            0x3FEE666666666664,
            0x4000CCCCCCCCCCCC,
        ]),
        has: false,
        uint: 0x4510BDF8,
    },
    ShuffleCase {
        label: "seed1_int64_n0",
        seed: 1,
        input: Values::I(&[]),
        shape: &[0usize],
        axis: Some(0isize),
        output: Values::I(&[]),
        has: false,
        uint: 0x00000000,
    },
    ShuffleCase {
        label: "seed1_int64_n1",
        seed: 1,
        input: Values::I(&[0i64]),
        shape: &[1usize],
        axis: Some(0isize),
        output: Values::I(&[0i64]),
        has: false,
        uint: 0x00000000,
    },
    ShuffleCase {
        label: "seed1_int64_n2",
        seed: 1,
        input: Values::I(&[0i64, 1i64]),
        shape: &[2usize],
        axis: Some(0isize),
        output: Values::I(&[0i64, 1i64]),
        has: true,
        uint: 0x8306BDF3,
    },
    ShuffleCase {
        label: "seed1_int64_n10",
        seed: 1,
        input: Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64]),
        shape: &[10usize],
        axis: Some(0isize),
        output: Values::I(&[8i64, 4i64, 7i64, 0i64, 1i64, 2i64, 5i64, 9i64, 6i64, 3i64]),
        has: false,
        uint: 0x6C5F1F45,
    },
    ShuffleCase {
        label: "seed1_int64_n100",
        seed: 1,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64, 12i64, 13i64,
            14i64, 15i64, 16i64, 17i64, 18i64, 19i64, 20i64, 21i64, 22i64, 23i64, 24i64, 25i64,
            26i64, 27i64, 28i64, 29i64, 30i64, 31i64, 32i64, 33i64, 34i64, 35i64, 36i64, 37i64,
            38i64, 39i64, 40i64, 41i64, 42i64, 43i64, 44i64, 45i64, 46i64, 47i64, 48i64, 49i64,
            50i64, 51i64, 52i64, 53i64, 54i64, 55i64, 56i64, 57i64, 58i64, 59i64, 60i64, 61i64,
            62i64, 63i64, 64i64, 65i64, 66i64, 67i64, 68i64, 69i64, 70i64, 71i64, 72i64, 73i64,
            74i64, 75i64, 76i64, 77i64, 78i64, 79i64, 80i64, 81i64, 82i64, 83i64, 84i64, 85i64,
            86i64, 87i64, 88i64, 89i64, 90i64, 91i64, 92i64, 93i64, 94i64, 95i64, 96i64, 97i64,
            98i64, 99i64,
        ]),
        shape: &[100usize],
        axis: Some(0isize),
        output: Values::I(&[
            48i64, 8i64, 16i64, 81i64, 6i64, 99i64, 38i64, 5i64, 55i64, 34i64, 20i64, 67i64, 56i64,
            85i64, 87i64, 17i64, 60i64, 43i64, 19i64, 80i64, 45i64, 14i64, 62i64, 70i64, 75i64,
            94i64, 54i64, 47i64, 84i64, 23i64, 30i64, 29i64, 79i64, 44i64, 71i64, 66i64, 28i64,
            61i64, 15i64, 39i64, 63i64, 73i64, 52i64, 27i64, 3i64, 68i64, 35i64, 21i64, 7i64,
            65i64, 22i64, 31i64, 64i64, 13i64, 88i64, 98i64, 24i64, 33i64, 89i64, 95i64, 86i64,
            90i64, 25i64, 9i64, 57i64, 78i64, 0i64, 49i64, 18i64, 4i64, 37i64, 1i64, 11i64, 12i64,
            83i64, 97i64, 92i64, 40i64, 10i64, 58i64, 93i64, 26i64, 91i64, 96i64, 53i64, 50i64,
            2i64, 42i64, 76i64, 74i64, 51i64, 36i64, 69i64, 72i64, 32i64, 41i64, 46i64, 82i64,
            77i64, 59i64,
        ]),
        has: true,
        uint: 0x2688CB97,
    },
    ShuffleCase {
        label: "seed1_int64_shape2x3_axis0",
        seed: 1,
        input: Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64]),
        shape: &[2usize, 3usize],
        axis: Some(0isize),
        output: Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64]),
        has: true,
        uint: 0x8306BDF3,
    },
    ShuffleCase {
        label: "seed1_int64_shape2x3_axis1",
        seed: 1,
        input: Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64]),
        shape: &[2usize, 3usize],
        axis: Some(1isize),
        output: Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64]),
        has: false,
        uint: 0xF35196BB,
    },
    ShuffleCase {
        label: "seed1_int64_shape2x3_axis-1",
        seed: 1,
        input: Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64]),
        shape: &[2usize, 3usize],
        axis: Some(-1isize),
        output: Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64]),
        has: false,
        uint: 0xF35196BB,
    },
    ShuffleCase {
        label: "seed1_float64_n0",
        seed: 1,
        input: Values::F(&[]),
        shape: &[0usize],
        axis: Some(0isize),
        output: Values::F(&[]),
        has: false,
        uint: 0x00000000,
    },
    ShuffleCase {
        label: "seed1_float64_n1",
        seed: 1,
        input: Values::F(&[0xC004000000000000]),
        shape: &[1usize],
        axis: Some(0isize),
        output: Values::F(&[0xC004000000000000]),
        has: false,
        uint: 0x00000000,
    },
    ShuffleCase {
        label: "seed1_float64_n2",
        seed: 1,
        input: Values::F(&[0xC004000000000000, 0x400A000000000000]),
        shape: &[2usize],
        axis: Some(0isize),
        output: Values::F(&[0xC004000000000000, 0x400A000000000000]),
        has: true,
        uint: 0x8306BDF3,
    },
    ShuffleCase {
        label: "seed1_float64_n10",
        seed: 1,
        input: Values::F(&[
            0xC004000000000000,
            0xBFFDC71C71C71C72,
            0xBFF38E38E38E38E4,
            0xBFE2AAAAAAAAAAAC,
            0x3FAC71C71C71C700,
            0x3FE638E38E38E38C,
            0x3FF5555555555554,
            0x3FFF8E38E38E38E0,
            0x4004E38E38E38E38,
            0x400A000000000000,
        ]),
        shape: &[10usize],
        axis: Some(0isize),
        output: Values::F(&[
            0x4004E38E38E38E38,
            0x3FAC71C71C71C700,
            0x3FFF8E38E38E38E0,
            0xC004000000000000,
            0xBFFDC71C71C71C72,
            0xBFF38E38E38E38E4,
            0x3FE638E38E38E38C,
            0x400A000000000000,
            0x3FF5555555555554,
            0xBFE2AAAAAAAAAAAC,
        ]),
        has: false,
        uint: 0x6C5F1F45,
    },
    ShuffleCase {
        label: "seed1_float64_n100",
        seed: 1,
        input: Values::F(&[
            0xC004000000000000,
            0xC003890CEDE62434,
            0xC0031219DBCC4867,
            0xC0029B26C9B26C9B,
            0xC0022433B79890CF,
            0xC001AD40A57EB503,
            0xC001364D9364D936,
            0xC000BF5A814AFD6A,
            0xC00048676F31219E,
            0xBFFFA2E8BA2E8BA3,
            0xBFFEB50295FAD40A,
            0xBFFDC71C71C71C72,
            0xBFFCD9364D9364D9,
            0xBFFBEB50295FAD40,
            0xBFFAFD6A052BF5A8,
            0xBFFA0F83E0F83E10,
            0xBFF9219DBCC48677,
            0xBFF833B79890CEDE,
            0xBFF745D1745D1746,
            0xBFF657EB50295FAD,
            0xBFF56A052BF5A815,
            0xBFF47C1F07C1F07C,
            0xBFF38E38E38E38E4,
            0xBFF2A052BF5A814B,
            0xBFF1B26C9B26C9B2,
            0xBFF0C48676F3121A,
            0xBFEFAD40A57EB502,
            0xBFEDD1745D1745D2,
            0xBFEBF5A814AFD6A0,
            0xBFEA19DBCC486770,
            0xBFE83E0F83E0F83E,
            0xBFE662433B79890E,
            0xBFE48676F31219DC,
            0xBFE2AAAAAAAAAAAA,
            0xBFE0CEDE62433B7A,
            0xBFDDE62433B79890,
            0xBFDA2E8BA2E8BA30,
            0xBFD676F31219DBD0,
            0xBFD2BF5A814AFD68,
            0xBFCE0F83E0F83E10,
            0xBFC6A052BF5A8150,
            0xBFBE62433B798900,
            0xBFAF07C1F07C1F00,
            0xBF64AFD6A052C000,
            0x3FAC71C71C71C700,
            0x3FBD1745D1745D20,
            0x3FC5FAD40A57EB50,
            0x3FCD6A052BF5A810,
            0x3FD26C9B26C9B270,
            0x3FD62433B79890D0,
            0x3FD9DBCC48676F30,
            0x3FDD9364D9364D90,
            0x3FE0A57EB50295FC,
            0x3FE2814AFD6A052C,
            0x3FE45D1745D1745C,
            0x3FE638E38E38E38C,
            0x3FE814AFD6A052C0,
            0x3FE9F07C1F07C1F0,
            0x3FEBCC48676F3120,
            0x3FEDA814AFD6A054,
            0x3FEF83E0F83E0F84,
            0x3FF0AFD6A052BF5A,
            0x3FF19DBCC48676F2,
            0x3FF28BA2E8BA2E8C,
            0x3FF379890CEDE624,
            0x3FF4676F31219DBC,
            0x3FF5555555555556,
            0x3FF6433B79890CEE,
            0x3FF731219DBCC486,
            0x3FF81F07C1F07C20,
            0x3FF90CEDE62433B8,
            0x3FF9FAD40A57EB50,
            0x3FFAE8BA2E8BA2E8,
            0x3FFBD6A052BF5A80,
            0x3FFCC48676F31218,
            0x3FFDB26C9B26C9B4,
            0x3FFEA052BF5A814C,
            0x3FFF8E38E38E38E4,
            0x40003E0F83E0F83E,
            0x4000B50295FAD40A,
            0x40012BF5A814AFD6,
            0x4001A2E8BA2E8BA2,
            0x400219DBCC486770,
            0x400290CEDE62433C,
            0x400307C1F07C1F08,
            0x40037EB50295FAD4,
            0x4003F5A814AFD6A0,
            0x40046C9B26C9B26C,
            0x4004E38E38E38E38,
            0x40055A814AFD6A06,
            0x4005D1745D1745D2,
            0x400648676F31219E,
            0x4006BF5A814AFD6A,
            0x4007364D9364D936,
            0x4007AD40A57EB502,
            0x40082433B79890CE,
            0x40089B26C9B26C9C,
            0x40091219DBCC4868,
            0x4009890CEDE62434,
            0x400A000000000000,
        ]),
        shape: &[100usize],
        axis: Some(0isize),
        output: Values::F(&[
            0x3FD26C9B26C9B270,
            0xC00048676F31219E,
            0xBFF9219DBCC48677,
            0x4001A2E8BA2E8BA2,
            0xC001364D9364D936,
            0x400A000000000000,
            0xBFD2BF5A814AFD68,
            0xC001AD40A57EB503,
            0x3FE638E38E38E38C,
            0xBFE0CEDE62433B7A,
            0xBFF56A052BF5A815,
            0x3FF6433B79890CEE,
            0x3FE814AFD6A052C0,
            0x40037EB50295FAD4,
            0x40046C9B26C9B26C,
            0xBFF833B79890CEDE,
            0x3FEF83E0F83E0F84,
            0xBF64AFD6A052C000,
            0xBFF657EB50295FAD,
            0x40012BF5A814AFD6,
            0x3FBD1745D1745D20,
            0xBFFAFD6A052BF5A8,
            0x3FF19DBCC48676F2,
            0x3FF90CEDE62433B8,
            0x3FFDB26C9B26C9B4,
            0x4007AD40A57EB502,
            0x3FE45D1745D1745C,
            0x3FCD6A052BF5A810,
            0x400307C1F07C1F08,
            0xBFF2A052BF5A814B,
            0xBFE83E0F83E0F83E,
            0xBFEA19DBCC486770,
            0x4000B50295FAD40A,
            0x3FAC71C71C71C700,
            0x3FF9FAD40A57EB50,
            0x3FF5555555555556,
            0xBFEBF5A814AFD6A0,
            0x3FF0AFD6A052BF5A,
            0xBFFA0F83E0F83E10,
            0xBFCE0F83E0F83E10,
            0x3FF28BA2E8BA2E8C,
            0x3FFBD6A052BF5A80,
            0x3FE0A57EB50295FC,
            0xBFEDD1745D1745D2,
            0xC0029B26C9B26C9B,
            0x3FF731219DBCC486,
            0xBFDDE62433B79890,
            0xBFF47C1F07C1F07C,
            0xC000BF5A814AFD6A,
            0x3FF4676F31219DBC,
            0xBFF38E38E38E38E4,
            0xBFE662433B79890E,
            0x3FF379890CEDE624,
            0xBFFBEB50295FAD40,
            0x4004E38E38E38E38,
            0x4009890CEDE62434,
            0xBFF1B26C9B26C9B2,
            0xBFE2AAAAAAAAAAAA,
            0x40055A814AFD6A06,
            0x40082433B79890CE,
            0x4003F5A814AFD6A0,
            0x4005D1745D1745D2,
            0xBFF0C48676F3121A,
            0xBFFFA2E8BA2E8BA3,
            0x3FE9F07C1F07C1F0,
            0x40003E0F83E0F83E,
            0xC004000000000000,
            0x3FD62433B79890D0,
            0xBFF745D1745D1746,
            0xC0022433B79890CF,
            0xBFD676F31219DBD0,
            0xC003890CEDE62434,
            0xBFFDC71C71C71C72,
            0xBFFCD9364D9364D9,
            0x400290CEDE62433C,
            0x40091219DBCC4868,
            0x4006BF5A814AFD6A,
            0xBFC6A052BF5A8150,
            0xBFFEB50295FAD40A,
            0x3FEBCC48676F3120,
            0x4007364D9364D936,
            0xBFEFAD40A57EB502,
            0x400648676F31219E,
            0x40089B26C9B26C9C,
            0x3FE2814AFD6A052C,
            0x3FD9DBCC48676F30,
            0xC0031219DBCC4867,
            0xBFAF07C1F07C1F00,
            0x3FFEA052BF5A814C,
            0x3FFCC48676F31218,
            0x3FDD9364D9364D90,
            0xBFDA2E8BA2E8BA30,
            0x3FF81F07C1F07C20,
            0x3FFAE8BA2E8BA2E8,
            0xBFE48676F31219DC,
            0xBFBE62433B798900,
            0x3FC5FAD40A57EB50,
            0x400219DBCC486770,
            0x3FFF8E38E38E38E4,
            0x3FEDA814AFD6A054,
        ]),
        has: true,
        uint: 0x2688CB97,
    },
    ShuffleCase {
        label: "seed1_float64_shape2x3_axis0",
        seed: 1,
        input: Values::F(&[
            0xC004000000000000,
            0xBFF599999999999A,
            0xBFC99999999999A0,
            0x3FEE666666666664,
            0x4000CCCCCCCCCCCC,
            0x400A000000000000,
        ]),
        shape: &[2usize, 3usize],
        axis: Some(0isize),
        output: Values::F(&[
            0xC004000000000000,
            0xBFF599999999999A,
            0xBFC99999999999A0,
            0x3FEE666666666664,
            0x4000CCCCCCCCCCCC,
            0x400A000000000000,
        ]),
        has: true,
        uint: 0x8306BDF3,
    },
    ShuffleCase {
        label: "seed1_float64_shape2x3_axis1",
        seed: 1,
        input: Values::F(&[
            0xC004000000000000,
            0xBFF599999999999A,
            0xBFC99999999999A0,
            0x3FEE666666666664,
            0x4000CCCCCCCCCCCC,
            0x400A000000000000,
        ]),
        shape: &[2usize, 3usize],
        axis: Some(1isize),
        output: Values::F(&[
            0xC004000000000000,
            0xBFF599999999999A,
            0xBFC99999999999A0,
            0x3FEE666666666664,
            0x4000CCCCCCCCCCCC,
            0x400A000000000000,
        ]),
        has: false,
        uint: 0xF35196BB,
    },
    ShuffleCase {
        label: "seed1_float64_shape2x3_axis-1",
        seed: 1,
        input: Values::F(&[
            0xC004000000000000,
            0xBFF599999999999A,
            0xBFC99999999999A0,
            0x3FEE666666666664,
            0x4000CCCCCCCCCCCC,
            0x400A000000000000,
        ]),
        shape: &[2usize, 3usize],
        axis: Some(-1isize),
        output: Values::F(&[
            0xC004000000000000,
            0xBFF599999999999A,
            0xBFC99999999999A0,
            0x3FEE666666666664,
            0x4000CCCCCCCCCCCC,
            0x400A000000000000,
        ]),
        has: false,
        uint: 0xF35196BB,
    },
    ShuffleCase {
        label: "seed42_int64_n0",
        seed: 42,
        input: Values::I(&[]),
        shape: &[0usize],
        axis: Some(0isize),
        output: Values::I(&[]),
        has: false,
        uint: 0x00000000,
    },
    ShuffleCase {
        label: "seed42_int64_n1",
        seed: 42,
        input: Values::I(&[0i64]),
        shape: &[1usize],
        axis: Some(0isize),
        output: Values::I(&[0i64]),
        has: false,
        uint: 0x00000000,
    },
    ShuffleCase {
        label: "seed42_int64_n2",
        seed: 42,
        input: Values::I(&[0i64, 1i64]),
        shape: &[2usize],
        axis: Some(0isize),
        output: Values::I(&[1i64, 0i64]),
        has: true,
        uint: 0xC621FBCD,
    },
    ShuffleCase {
        label: "seed42_int64_n10",
        seed: 42,
        input: Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64]),
        shape: &[10usize],
        axis: Some(0isize),
        output: Values::I(&[5i64, 6i64, 0i64, 7i64, 3i64, 2i64, 4i64, 9i64, 1i64, 8i64]),
        has: false,
        uint: 0xF9C262ED,
    },
    ShuffleCase {
        label: "seed42_int64_n100",
        seed: 42,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64, 12i64, 13i64,
            14i64, 15i64, 16i64, 17i64, 18i64, 19i64, 20i64, 21i64, 22i64, 23i64, 24i64, 25i64,
            26i64, 27i64, 28i64, 29i64, 30i64, 31i64, 32i64, 33i64, 34i64, 35i64, 36i64, 37i64,
            38i64, 39i64, 40i64, 41i64, 42i64, 43i64, 44i64, 45i64, 46i64, 47i64, 48i64, 49i64,
            50i64, 51i64, 52i64, 53i64, 54i64, 55i64, 56i64, 57i64, 58i64, 59i64, 60i64, 61i64,
            62i64, 63i64, 64i64, 65i64, 66i64, 67i64, 68i64, 69i64, 70i64, 71i64, 72i64, 73i64,
            74i64, 75i64, 76i64, 77i64, 78i64, 79i64, 80i64, 81i64, 82i64, 83i64, 84i64, 85i64,
            86i64, 87i64, 88i64, 89i64, 90i64, 91i64, 92i64, 93i64, 94i64, 95i64, 96i64, 97i64,
            98i64, 99i64,
        ]),
        shape: &[100usize],
        axis: Some(0isize),
        output: Values::I(&[
            59i64, 21i64, 56i64, 18i64, 33i64, 42i64, 50i64, 27i64, 92i64, 71i64, 2i64, 25i64,
            24i64, 52i64, 81i64, 99i64, 51i64, 61i64, 4i64, 97i64, 94i64, 37i64, 28i64, 80i64,
            7i64, 57i64, 79i64, 26i64, 76i64, 78i64, 38i64, 0i64, 86i64, 46i64, 10i64, 29i64,
            70i64, 45i64, 17i64, 39i64, 91i64, 40i64, 89i64, 5i64, 68i64, 1i64, 95i64, 84i64,
            63i64, 3i64, 83i64, 93i64, 20i64, 87i64, 43i64, 73i64, 32i64, 75i64, 23i64, 96i64,
            69i64, 15i64, 48i64, 55i64, 60i64, 9i64, 62i64, 31i64, 72i64, 16i64, 44i64, 82i64,
            67i64, 34i64, 30i64, 58i64, 74i64, 88i64, 98i64, 54i64, 49i64, 6i64, 90i64, 11i64,
            85i64, 41i64, 22i64, 19i64, 35i64, 64i64, 47i64, 12i64, 53i64, 14i64, 13i64, 66i64,
            36i64, 65i64, 77i64, 8i64,
        ]),
        has: false,
        uint: 0x07E3AD77,
    },
    ShuffleCase {
        label: "seed42_int64_shape2x3_axis0",
        seed: 42,
        input: Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64]),
        shape: &[2usize, 3usize],
        axis: Some(0isize),
        output: Values::I(&[3i64, 4i64, 5i64, 0i64, 1i64, 2i64]),
        has: true,
        uint: 0xC621FBCD,
    },
    ShuffleCase {
        label: "seed42_int64_shape2x3_axis1",
        seed: 42,
        input: Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64]),
        shape: &[2usize, 3usize],
        axis: Some(1isize),
        output: Values::I(&[2i64, 1i64, 0i64, 5i64, 4i64, 3i64]),
        has: false,
        uint: 0xC621FBCD,
    },
    ShuffleCase {
        label: "seed42_int64_shape2x3_axis-1",
        seed: 42,
        input: Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64]),
        shape: &[2usize, 3usize],
        axis: Some(-1isize),
        output: Values::I(&[2i64, 1i64, 0i64, 5i64, 4i64, 3i64]),
        has: false,
        uint: 0xC621FBCD,
    },
    ShuffleCase {
        label: "seed42_float64_n0",
        seed: 42,
        input: Values::F(&[]),
        shape: &[0usize],
        axis: Some(0isize),
        output: Values::F(&[]),
        has: false,
        uint: 0x00000000,
    },
    ShuffleCase {
        label: "seed42_float64_n1",
        seed: 42,
        input: Values::F(&[0xC004000000000000]),
        shape: &[1usize],
        axis: Some(0isize),
        output: Values::F(&[0xC004000000000000]),
        has: false,
        uint: 0x00000000,
    },
    ShuffleCase {
        label: "seed42_float64_n2",
        seed: 42,
        input: Values::F(&[0xC004000000000000, 0x400A000000000000]),
        shape: &[2usize],
        axis: Some(0isize),
        output: Values::F(&[0x400A000000000000, 0xC004000000000000]),
        has: true,
        uint: 0xC621FBCD,
    },
    ShuffleCase {
        label: "seed42_float64_n10",
        seed: 42,
        input: Values::F(&[
            0xC004000000000000,
            0xBFFDC71C71C71C72,
            0xBFF38E38E38E38E4,
            0xBFE2AAAAAAAAAAAC,
            0x3FAC71C71C71C700,
            0x3FE638E38E38E38C,
            0x3FF5555555555554,
            0x3FFF8E38E38E38E0,
            0x4004E38E38E38E38,
            0x400A000000000000,
        ]),
        shape: &[10usize],
        axis: Some(0isize),
        output: Values::F(&[
            0x3FE638E38E38E38C,
            0x3FF5555555555554,
            0xC004000000000000,
            0x3FFF8E38E38E38E0,
            0xBFE2AAAAAAAAAAAC,
            0xBFF38E38E38E38E4,
            0x3FAC71C71C71C700,
            0x400A000000000000,
            0xBFFDC71C71C71C72,
            0x4004E38E38E38E38,
        ]),
        has: false,
        uint: 0xF9C262ED,
    },
    ShuffleCase {
        label: "seed42_float64_n100",
        seed: 42,
        input: Values::F(&[
            0xC004000000000000,
            0xC003890CEDE62434,
            0xC0031219DBCC4867,
            0xC0029B26C9B26C9B,
            0xC0022433B79890CF,
            0xC001AD40A57EB503,
            0xC001364D9364D936,
            0xC000BF5A814AFD6A,
            0xC00048676F31219E,
            0xBFFFA2E8BA2E8BA3,
            0xBFFEB50295FAD40A,
            0xBFFDC71C71C71C72,
            0xBFFCD9364D9364D9,
            0xBFFBEB50295FAD40,
            0xBFFAFD6A052BF5A8,
            0xBFFA0F83E0F83E10,
            0xBFF9219DBCC48677,
            0xBFF833B79890CEDE,
            0xBFF745D1745D1746,
            0xBFF657EB50295FAD,
            0xBFF56A052BF5A815,
            0xBFF47C1F07C1F07C,
            0xBFF38E38E38E38E4,
            0xBFF2A052BF5A814B,
            0xBFF1B26C9B26C9B2,
            0xBFF0C48676F3121A,
            0xBFEFAD40A57EB502,
            0xBFEDD1745D1745D2,
            0xBFEBF5A814AFD6A0,
            0xBFEA19DBCC486770,
            0xBFE83E0F83E0F83E,
            0xBFE662433B79890E,
            0xBFE48676F31219DC,
            0xBFE2AAAAAAAAAAAA,
            0xBFE0CEDE62433B7A,
            0xBFDDE62433B79890,
            0xBFDA2E8BA2E8BA30,
            0xBFD676F31219DBD0,
            0xBFD2BF5A814AFD68,
            0xBFCE0F83E0F83E10,
            0xBFC6A052BF5A8150,
            0xBFBE62433B798900,
            0xBFAF07C1F07C1F00,
            0xBF64AFD6A052C000,
            0x3FAC71C71C71C700,
            0x3FBD1745D1745D20,
            0x3FC5FAD40A57EB50,
            0x3FCD6A052BF5A810,
            0x3FD26C9B26C9B270,
            0x3FD62433B79890D0,
            0x3FD9DBCC48676F30,
            0x3FDD9364D9364D90,
            0x3FE0A57EB50295FC,
            0x3FE2814AFD6A052C,
            0x3FE45D1745D1745C,
            0x3FE638E38E38E38C,
            0x3FE814AFD6A052C0,
            0x3FE9F07C1F07C1F0,
            0x3FEBCC48676F3120,
            0x3FEDA814AFD6A054,
            0x3FEF83E0F83E0F84,
            0x3FF0AFD6A052BF5A,
            0x3FF19DBCC48676F2,
            0x3FF28BA2E8BA2E8C,
            0x3FF379890CEDE624,
            0x3FF4676F31219DBC,
            0x3FF5555555555556,
            0x3FF6433B79890CEE,
            0x3FF731219DBCC486,
            0x3FF81F07C1F07C20,
            0x3FF90CEDE62433B8,
            0x3FF9FAD40A57EB50,
            0x3FFAE8BA2E8BA2E8,
            0x3FFBD6A052BF5A80,
            0x3FFCC48676F31218,
            0x3FFDB26C9B26C9B4,
            0x3FFEA052BF5A814C,
            0x3FFF8E38E38E38E4,
            0x40003E0F83E0F83E,
            0x4000B50295FAD40A,
            0x40012BF5A814AFD6,
            0x4001A2E8BA2E8BA2,
            0x400219DBCC486770,
            0x400290CEDE62433C,
            0x400307C1F07C1F08,
            0x40037EB50295FAD4,
            0x4003F5A814AFD6A0,
            0x40046C9B26C9B26C,
            0x4004E38E38E38E38,
            0x40055A814AFD6A06,
            0x4005D1745D1745D2,
            0x400648676F31219E,
            0x4006BF5A814AFD6A,
            0x4007364D9364D936,
            0x4007AD40A57EB502,
            0x40082433B79890CE,
            0x40089B26C9B26C9C,
            0x40091219DBCC4868,
            0x4009890CEDE62434,
            0x400A000000000000,
        ]),
        shape: &[100usize],
        axis: Some(0isize),
        output: Values::F(&[
            0x3FEDA814AFD6A054,
            0xBFF47C1F07C1F07C,
            0x3FE814AFD6A052C0,
            0xBFF745D1745D1746,
            0xBFE2AAAAAAAAAAAA,
            0xBFAF07C1F07C1F00,
            0x3FD9DBCC48676F30,
            0xBFEDD1745D1745D2,
            0x4006BF5A814AFD6A,
            0x3FF9FAD40A57EB50,
            0xC0031219DBCC4867,
            0xBFF0C48676F3121A,
            0xBFF1B26C9B26C9B2,
            0x3FE0A57EB50295FC,
            0x4001A2E8BA2E8BA2,
            0x400A000000000000,
            0x3FDD9364D9364D90,
            0x3FF0AFD6A052BF5A,
            0xC0022433B79890CF,
            0x40091219DBCC4868,
            0x4007AD40A57EB502,
            0xBFD676F31219DBD0,
            0xBFEBF5A814AFD6A0,
            0x40012BF5A814AFD6,
            0xC000BF5A814AFD6A,
            0x3FE9F07C1F07C1F0,
            0x4000B50295FAD40A,
            0xBFEFAD40A57EB502,
            0x3FFEA052BF5A814C,
            0x40003E0F83E0F83E,
            0xBFD2BF5A814AFD68,
            0xC004000000000000,
            0x4003F5A814AFD6A0,
            0x3FC5FAD40A57EB50,
            0xBFFEB50295FAD40A,
            0xBFEA19DBCC486770,
            0x3FF90CEDE62433B8,
            0x3FBD1745D1745D20,
            0xBFF833B79890CEDE,
            0xBFCE0F83E0F83E10,
            0x400648676F31219E,
            0xBFC6A052BF5A8150,
            0x40055A814AFD6A06,
            0xC001AD40A57EB503,
            0x3FF731219DBCC486,
            0xC003890CEDE62434,
            0x40082433B79890CE,
            0x400307C1F07C1F08,
            0x3FF28BA2E8BA2E8C,
            0xC0029B26C9B26C9B,
            0x400290CEDE62433C,
            0x4007364D9364D936,
            0xBFF56A052BF5A815,
            0x40046C9B26C9B26C,
            0xBF64AFD6A052C000,
            0x3FFBD6A052BF5A80,
            0xBFE48676F31219DC,
            0x3FFDB26C9B26C9B4,
            0xBFF2A052BF5A814B,
            0x40089B26C9B26C9C,
            0x3FF81F07C1F07C20,
            0xBFFA0F83E0F83E10,
            0x3FD26C9B26C9B270,
            0x3FE638E38E38E38C,
            0x3FEF83E0F83E0F84,
            0xBFFFA2E8BA2E8BA3,
            0x3FF19DBCC48676F2,
            0xBFE662433B79890E,
            0x3FFAE8BA2E8BA2E8,
            0xBFF9219DBCC48677,
            0x3FAC71C71C71C700,
            0x400219DBCC486770,
            0x3FF6433B79890CEE,
            0xBFE0CEDE62433B7A,
            0xBFE83E0F83E0F83E,
            0x3FEBCC48676F3120,
            0x3FFCC48676F31218,
            0x4004E38E38E38E38,
            0x4009890CEDE62434,
            0x3FE45D1745D1745C,
            0x3FD62433B79890D0,
            0xC001364D9364D936,
            0x4005D1745D1745D2,
            0xBFFDC71C71C71C72,
            0x40037EB50295FAD4,
            0xBFBE62433B798900,
            0xBFF38E38E38E38E4,
            0xBFF657EB50295FAD,
            0xBFDDE62433B79890,
            0x3FF379890CEDE624,
            0x3FCD6A052BF5A810,
            0xBFFCD9364D9364D9,
            0x3FE2814AFD6A052C,
            0xBFFAFD6A052BF5A8,
            0xBFFBEB50295FAD40,
            0x3FF5555555555556,
            0xBFDA2E8BA2E8BA30,
            0x3FF4676F31219DBC,
            0x3FFF8E38E38E38E4,
            0xC00048676F31219E,
        ]),
        has: false,
        uint: 0x07E3AD77,
    },
    ShuffleCase {
        label: "seed42_float64_shape2x3_axis0",
        seed: 42,
        input: Values::F(&[
            0xC004000000000000,
            0xBFF599999999999A,
            0xBFC99999999999A0,
            0x3FEE666666666664,
            0x4000CCCCCCCCCCCC,
            0x400A000000000000,
        ]),
        shape: &[2usize, 3usize],
        axis: Some(0isize),
        output: Values::F(&[
            0x3FEE666666666664,
            0x4000CCCCCCCCCCCC,
            0x400A000000000000,
            0xC004000000000000,
            0xBFF599999999999A,
            0xBFC99999999999A0,
        ]),
        has: true,
        uint: 0xC621FBCD,
    },
    ShuffleCase {
        label: "seed42_float64_shape2x3_axis1",
        seed: 42,
        input: Values::F(&[
            0xC004000000000000,
            0xBFF599999999999A,
            0xBFC99999999999A0,
            0x3FEE666666666664,
            0x4000CCCCCCCCCCCC,
            0x400A000000000000,
        ]),
        shape: &[2usize, 3usize],
        axis: Some(1isize),
        output: Values::F(&[
            0xBFC99999999999A0,
            0xBFF599999999999A,
            0xC004000000000000,
            0x400A000000000000,
            0x4000CCCCCCCCCCCC,
            0x3FEE666666666664,
        ]),
        has: false,
        uint: 0xC621FBCD,
    },
    ShuffleCase {
        label: "seed42_float64_shape2x3_axis-1",
        seed: 42,
        input: Values::F(&[
            0xC004000000000000,
            0xBFF599999999999A,
            0xBFC99999999999A0,
            0x3FEE666666666664,
            0x4000CCCCCCCCCCCC,
            0x400A000000000000,
        ]),
        shape: &[2usize, 3usize],
        axis: Some(-1isize),
        output: Values::F(&[
            0xBFC99999999999A0,
            0xBFF599999999999A,
            0xC004000000000000,
            0x400A000000000000,
            0x4000CCCCCCCCCCCC,
            0x3FEE666666666664,
        ]),
        has: false,
        uint: 0xC621FBCD,
    },
    ShuffleCase {
        label: "seed1234_int64_n0",
        seed: 1234,
        input: Values::I(&[]),
        shape: &[0usize],
        axis: Some(0isize),
        output: Values::I(&[]),
        has: false,
        uint: 0x00000000,
    },
    ShuffleCase {
        label: "seed1234_int64_n1",
        seed: 1234,
        input: Values::I(&[0i64]),
        shape: &[1usize],
        axis: Some(0isize),
        output: Values::I(&[0i64]),
        has: false,
        uint: 0x00000000,
    },
    ShuffleCase {
        label: "seed1234_int64_n2",
        seed: 1234,
        input: Values::I(&[0i64, 1i64]),
        shape: &[2usize],
        axis: Some(0isize),
        output: Values::I(&[1i64, 0i64]),
        has: true,
        uint: 0xFA08FEF3,
    },
    ShuffleCase {
        label: "seed1234_int64_n10",
        seed: 1234,
        input: Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64]),
        shape: &[10usize],
        axis: Some(0isize),
        output: Values::I(&[8i64, 9i64, 5i64, 0i64, 2i64, 6i64, 4i64, 7i64, 1i64, 3i64]),
        has: true,
        uint: 0x1E3B3A1F,
    },
    ShuffleCase {
        label: "seed1234_int64_n100",
        seed: 1234,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64, 12i64, 13i64,
            14i64, 15i64, 16i64, 17i64, 18i64, 19i64, 20i64, 21i64, 22i64, 23i64, 24i64, 25i64,
            26i64, 27i64, 28i64, 29i64, 30i64, 31i64, 32i64, 33i64, 34i64, 35i64, 36i64, 37i64,
            38i64, 39i64, 40i64, 41i64, 42i64, 43i64, 44i64, 45i64, 46i64, 47i64, 48i64, 49i64,
            50i64, 51i64, 52i64, 53i64, 54i64, 55i64, 56i64, 57i64, 58i64, 59i64, 60i64, 61i64,
            62i64, 63i64, 64i64, 65i64, 66i64, 67i64, 68i64, 69i64, 70i64, 71i64, 72i64, 73i64,
            74i64, 75i64, 76i64, 77i64, 78i64, 79i64, 80i64, 81i64, 82i64, 83i64, 84i64, 85i64,
            86i64, 87i64, 88i64, 89i64, 90i64, 91i64, 92i64, 93i64, 94i64, 95i64, 96i64, 97i64,
            98i64, 99i64,
        ]),
        shape: &[100usize],
        axis: Some(0isize),
        output: Values::I(&[
            26i64, 86i64, 84i64, 56i64, 66i64, 40i64, 89i64, 81i64, 99i64, 19i64, 97i64, 91i64,
            96i64, 42i64, 15i64, 92i64, 22i64, 44i64, 24i64, 39i64, 71i64, 75i64, 59i64, 21i64,
            67i64, 33i64, 61i64, 32i64, 88i64, 10i64, 50i64, 34i64, 18i64, 94i64, 25i64, 69i64,
            74i64, 41i64, 76i64, 57i64, 78i64, 5i64, 65i64, 30i64, 12i64, 35i64, 90i64, 49i64,
            85i64, 43i64, 46i64, 79i64, 9i64, 53i64, 20i64, 51i64, 13i64, 93i64, 68i64, 63i64,
            73i64, 29i64, 16i64, 28i64, 55i64, 47i64, 38i64, 36i64, 80i64, 23i64, 98i64, 64i64,
            62i64, 0i64, 37i64, 11i64, 72i64, 87i64, 45i64, 17i64, 83i64, 3i64, 8i64, 77i64, 2i64,
            48i64, 54i64, 60i64, 6i64, 27i64, 95i64, 7i64, 31i64, 70i64, 4i64, 82i64, 14i64, 52i64,
            1i64, 58i64,
        ]),
        has: true,
        uint: 0x73BEE7A3,
    },
    ShuffleCase {
        label: "seed1234_int64_shape2x3_axis0",
        seed: 1234,
        input: Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64]),
        shape: &[2usize, 3usize],
        axis: Some(0isize),
        output: Values::I(&[3i64, 4i64, 5i64, 0i64, 1i64, 2i64]),
        has: true,
        uint: 0xFA08FEF3,
    },
    ShuffleCase {
        label: "seed1234_int64_shape2x3_axis1",
        seed: 1234,
        input: Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64]),
        shape: &[2usize, 3usize],
        axis: Some(1isize),
        output: Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64]),
        has: false,
        uint: 0xFA08FEF3,
    },
    ShuffleCase {
        label: "seed1234_int64_shape2x3_axis-1",
        seed: 1234,
        input: Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64]),
        shape: &[2usize, 3usize],
        axis: Some(-1isize),
        output: Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64]),
        has: false,
        uint: 0xFA08FEF3,
    },
    ShuffleCase {
        label: "seed1234_float64_n0",
        seed: 1234,
        input: Values::F(&[]),
        shape: &[0usize],
        axis: Some(0isize),
        output: Values::F(&[]),
        has: false,
        uint: 0x00000000,
    },
    ShuffleCase {
        label: "seed1234_float64_n1",
        seed: 1234,
        input: Values::F(&[0xC004000000000000]),
        shape: &[1usize],
        axis: Some(0isize),
        output: Values::F(&[0xC004000000000000]),
        has: false,
        uint: 0x00000000,
    },
    ShuffleCase {
        label: "seed1234_float64_n2",
        seed: 1234,
        input: Values::F(&[0xC004000000000000, 0x400A000000000000]),
        shape: &[2usize],
        axis: Some(0isize),
        output: Values::F(&[0x400A000000000000, 0xC004000000000000]),
        has: true,
        uint: 0xFA08FEF3,
    },
    ShuffleCase {
        label: "seed1234_float64_n10",
        seed: 1234,
        input: Values::F(&[
            0xC004000000000000,
            0xBFFDC71C71C71C72,
            0xBFF38E38E38E38E4,
            0xBFE2AAAAAAAAAAAC,
            0x3FAC71C71C71C700,
            0x3FE638E38E38E38C,
            0x3FF5555555555554,
            0x3FFF8E38E38E38E0,
            0x4004E38E38E38E38,
            0x400A000000000000,
        ]),
        shape: &[10usize],
        axis: Some(0isize),
        output: Values::F(&[
            0x4004E38E38E38E38,
            0x400A000000000000,
            0x3FE638E38E38E38C,
            0xC004000000000000,
            0xBFF38E38E38E38E4,
            0x3FF5555555555554,
            0x3FAC71C71C71C700,
            0x3FFF8E38E38E38E0,
            0xBFFDC71C71C71C72,
            0xBFE2AAAAAAAAAAAC,
        ]),
        has: true,
        uint: 0x1E3B3A1F,
    },
    ShuffleCase {
        label: "seed1234_float64_n100",
        seed: 1234,
        input: Values::F(&[
            0xC004000000000000,
            0xC003890CEDE62434,
            0xC0031219DBCC4867,
            0xC0029B26C9B26C9B,
            0xC0022433B79890CF,
            0xC001AD40A57EB503,
            0xC001364D9364D936,
            0xC000BF5A814AFD6A,
            0xC00048676F31219E,
            0xBFFFA2E8BA2E8BA3,
            0xBFFEB50295FAD40A,
            0xBFFDC71C71C71C72,
            0xBFFCD9364D9364D9,
            0xBFFBEB50295FAD40,
            0xBFFAFD6A052BF5A8,
            0xBFFA0F83E0F83E10,
            0xBFF9219DBCC48677,
            0xBFF833B79890CEDE,
            0xBFF745D1745D1746,
            0xBFF657EB50295FAD,
            0xBFF56A052BF5A815,
            0xBFF47C1F07C1F07C,
            0xBFF38E38E38E38E4,
            0xBFF2A052BF5A814B,
            0xBFF1B26C9B26C9B2,
            0xBFF0C48676F3121A,
            0xBFEFAD40A57EB502,
            0xBFEDD1745D1745D2,
            0xBFEBF5A814AFD6A0,
            0xBFEA19DBCC486770,
            0xBFE83E0F83E0F83E,
            0xBFE662433B79890E,
            0xBFE48676F31219DC,
            0xBFE2AAAAAAAAAAAA,
            0xBFE0CEDE62433B7A,
            0xBFDDE62433B79890,
            0xBFDA2E8BA2E8BA30,
            0xBFD676F31219DBD0,
            0xBFD2BF5A814AFD68,
            0xBFCE0F83E0F83E10,
            0xBFC6A052BF5A8150,
            0xBFBE62433B798900,
            0xBFAF07C1F07C1F00,
            0xBF64AFD6A052C000,
            0x3FAC71C71C71C700,
            0x3FBD1745D1745D20,
            0x3FC5FAD40A57EB50,
            0x3FCD6A052BF5A810,
            0x3FD26C9B26C9B270,
            0x3FD62433B79890D0,
            0x3FD9DBCC48676F30,
            0x3FDD9364D9364D90,
            0x3FE0A57EB50295FC,
            0x3FE2814AFD6A052C,
            0x3FE45D1745D1745C,
            0x3FE638E38E38E38C,
            0x3FE814AFD6A052C0,
            0x3FE9F07C1F07C1F0,
            0x3FEBCC48676F3120,
            0x3FEDA814AFD6A054,
            0x3FEF83E0F83E0F84,
            0x3FF0AFD6A052BF5A,
            0x3FF19DBCC48676F2,
            0x3FF28BA2E8BA2E8C,
            0x3FF379890CEDE624,
            0x3FF4676F31219DBC,
            0x3FF5555555555556,
            0x3FF6433B79890CEE,
            0x3FF731219DBCC486,
            0x3FF81F07C1F07C20,
            0x3FF90CEDE62433B8,
            0x3FF9FAD40A57EB50,
            0x3FFAE8BA2E8BA2E8,
            0x3FFBD6A052BF5A80,
            0x3FFCC48676F31218,
            0x3FFDB26C9B26C9B4,
            0x3FFEA052BF5A814C,
            0x3FFF8E38E38E38E4,
            0x40003E0F83E0F83E,
            0x4000B50295FAD40A,
            0x40012BF5A814AFD6,
            0x4001A2E8BA2E8BA2,
            0x400219DBCC486770,
            0x400290CEDE62433C,
            0x400307C1F07C1F08,
            0x40037EB50295FAD4,
            0x4003F5A814AFD6A0,
            0x40046C9B26C9B26C,
            0x4004E38E38E38E38,
            0x40055A814AFD6A06,
            0x4005D1745D1745D2,
            0x400648676F31219E,
            0x4006BF5A814AFD6A,
            0x4007364D9364D936,
            0x4007AD40A57EB502,
            0x40082433B79890CE,
            0x40089B26C9B26C9C,
            0x40091219DBCC4868,
            0x4009890CEDE62434,
            0x400A000000000000,
        ]),
        shape: &[100usize],
        axis: Some(0isize),
        output: Values::F(&[
            0xBFEFAD40A57EB502,
            0x4003F5A814AFD6A0,
            0x400307C1F07C1F08,
            0x3FE814AFD6A052C0,
            0x3FF5555555555556,
            0xBFC6A052BF5A8150,
            0x40055A814AFD6A06,
            0x4001A2E8BA2E8BA2,
            0x400A000000000000,
            0xBFF657EB50295FAD,
            0x40091219DBCC4868,
            0x400648676F31219E,
            0x40089B26C9B26C9C,
            0xBFAF07C1F07C1F00,
            0xBFFA0F83E0F83E10,
            0x4006BF5A814AFD6A,
            0xBFF38E38E38E38E4,
            0x3FAC71C71C71C700,
            0xBFF1B26C9B26C9B2,
            0xBFCE0F83E0F83E10,
            0x3FF9FAD40A57EB50,
            0x3FFDB26C9B26C9B4,
            0x3FEDA814AFD6A054,
            0xBFF47C1F07C1F07C,
            0x3FF6433B79890CEE,
            0xBFE2AAAAAAAAAAAA,
            0x3FF0AFD6A052BF5A,
            0xBFE48676F31219DC,
            0x4004E38E38E38E38,
            0xBFFEB50295FAD40A,
            0x3FD9DBCC48676F30,
            0xBFE0CEDE62433B7A,
            0xBFF745D1745D1746,
            0x4007AD40A57EB502,
            0xBFF0C48676F3121A,
            0x3FF81F07C1F07C20,
            0x3FFCC48676F31218,
            0xBFBE62433B798900,
            0x3FFEA052BF5A814C,
            0x3FE9F07C1F07C1F0,
            0x40003E0F83E0F83E,
            0xC001AD40A57EB503,
            0x3FF4676F31219DBC,
            0xBFE83E0F83E0F83E,
            0xBFFCD9364D9364D9,
            0xBFDDE62433B79890,
            0x4005D1745D1745D2,
            0x3FD62433B79890D0,
            0x40037EB50295FAD4,
            0xBF64AFD6A052C000,
            0x3FC5FAD40A57EB50,
            0x4000B50295FAD40A,
            0xBFFFA2E8BA2E8BA3,
            0x3FE2814AFD6A052C,
            0xBFF56A052BF5A815,
            0x3FDD9364D9364D90,
            0xBFFBEB50295FAD40,
            0x4007364D9364D936,
            0x3FF731219DBCC486,
            0x3FF28BA2E8BA2E8C,
            0x3FFBD6A052BF5A80,
            0xBFEA19DBCC486770,
            0xBFF9219DBCC48677,
            0xBFEBF5A814AFD6A0,
            0x3FE638E38E38E38C,
            0x3FCD6A052BF5A810,
            0xBFD2BF5A814AFD68,
            0xBFDA2E8BA2E8BA30,
            0x40012BF5A814AFD6,
            0xBFF2A052BF5A814B,
            0x4009890CEDE62434,
            0x3FF379890CEDE624,
            0x3FF19DBCC48676F2,
            0xC004000000000000,
            0xBFD676F31219DBD0,
            0xBFFDC71C71C71C72,
            0x3FFAE8BA2E8BA2E8,
            0x40046C9B26C9B26C,
            0x3FBD1745D1745D20,
            0xBFF833B79890CEDE,
            0x400290CEDE62433C,
            0xC0029B26C9B26C9B,
            0xC00048676F31219E,
            0x3FFF8E38E38E38E4,
            0xC0031219DBCC4867,
            0x3FD26C9B26C9B270,
            0x3FE45D1745D1745C,
            0x3FEF83E0F83E0F84,
            0xC001364D9364D936,
            0xBFEDD1745D1745D2,
            0x40082433B79890CE,
            0xC000BF5A814AFD6A,
            0xBFE662433B79890E,
            0x3FF90CEDE62433B8,
            0xC0022433B79890CF,
            0x400219DBCC486770,
            0xBFFAFD6A052BF5A8,
            0x3FE0A57EB50295FC,
            0xC003890CEDE62434,
            0x3FEBCC48676F3120,
        ]),
        has: true,
        uint: 0x73BEE7A3,
    },
    ShuffleCase {
        label: "seed1234_float64_shape2x3_axis0",
        seed: 1234,
        input: Values::F(&[
            0xC004000000000000,
            0xBFF599999999999A,
            0xBFC99999999999A0,
            0x3FEE666666666664,
            0x4000CCCCCCCCCCCC,
            0x400A000000000000,
        ]),
        shape: &[2usize, 3usize],
        axis: Some(0isize),
        output: Values::F(&[
            0x3FEE666666666664,
            0x4000CCCCCCCCCCCC,
            0x400A000000000000,
            0xC004000000000000,
            0xBFF599999999999A,
            0xBFC99999999999A0,
        ]),
        has: true,
        uint: 0xFA08FEF3,
    },
    ShuffleCase {
        label: "seed1234_float64_shape2x3_axis1",
        seed: 1234,
        input: Values::F(&[
            0xC004000000000000,
            0xBFF599999999999A,
            0xBFC99999999999A0,
            0x3FEE666666666664,
            0x4000CCCCCCCCCCCC,
            0x400A000000000000,
        ]),
        shape: &[2usize, 3usize],
        axis: Some(1isize),
        output: Values::F(&[
            0xC004000000000000,
            0xBFF599999999999A,
            0xBFC99999999999A0,
            0x3FEE666666666664,
            0x4000CCCCCCCCCCCC,
            0x400A000000000000,
        ]),
        has: false,
        uint: 0xFA08FEF3,
    },
    ShuffleCase {
        label: "seed1234_float64_shape2x3_axis-1",
        seed: 1234,
        input: Values::F(&[
            0xC004000000000000,
            0xBFF599999999999A,
            0xBFC99999999999A0,
            0x3FEE666666666664,
            0x4000CCCCCCCCCCCC,
            0x400A000000000000,
        ]),
        shape: &[2usize, 3usize],
        axis: Some(-1isize),
        output: Values::F(&[
            0xC004000000000000,
            0xBFF599999999999A,
            0xBFC99999999999A0,
            0x3FEE666666666664,
            0x4000CCCCCCCCCCCC,
            0x400A000000000000,
        ]),
        has: false,
        uint: 0xFA08FEF3,
    },
];

const PERMUTED_CASES: &[ArrayPermCase] = &[
    ArrayPermCase {
        label: "seed0_int64_1d_n0_axis_none",
        seed: 0,
        input: Values::I(&[]),
        shape: &[0usize],
        axis: None,
        output: Values::I(&[]),
        has: false,
        uint: 0x00000000,
    },
    ArrayPermCase {
        label: "seed0_int64_1d_n1_axis_none",
        seed: 0,
        input: Values::I(&[0i64]),
        shape: &[1usize],
        axis: None,
        output: Values::I(&[0i64]),
        has: false,
        uint: 0x00000000,
    },
    ArrayPermCase {
        label: "seed0_int64_1d_n2_axis_none",
        seed: 0,
        input: Values::I(&[0i64, 1i64]),
        shape: &[2usize],
        axis: None,
        output: Values::I(&[0i64, 1i64]),
        has: true,
        uint: 0xA30FEBCF,
    },
    ArrayPermCase {
        label: "seed0_int64_1d_n10_axis_none",
        seed: 0,
        input: Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64]),
        shape: &[10usize],
        axis: None,
        output: Values::I(&[4i64, 6i64, 2i64, 7i64, 3i64, 5i64, 9i64, 0i64, 8i64, 1i64]),
        has: false,
        uint: 0xE9AA5979,
    },
    ArrayPermCase {
        label: "seed0_int64_1d_n100_axis_none",
        seed: 0,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64, 12i64, 13i64,
            14i64, 15i64, 16i64, 17i64, 18i64, 19i64, 20i64, 21i64, 22i64, 23i64, 24i64, 25i64,
            26i64, 27i64, 28i64, 29i64, 30i64, 31i64, 32i64, 33i64, 34i64, 35i64, 36i64, 37i64,
            38i64, 39i64, 40i64, 41i64, 42i64, 43i64, 44i64, 45i64, 46i64, 47i64, 48i64, 49i64,
            50i64, 51i64, 52i64, 53i64, 54i64, 55i64, 56i64, 57i64, 58i64, 59i64, 60i64, 61i64,
            62i64, 63i64, 64i64, 65i64, 66i64, 67i64, 68i64, 69i64, 70i64, 71i64, 72i64, 73i64,
            74i64, 75i64, 76i64, 77i64, 78i64, 79i64, 80i64, 81i64, 82i64, 83i64, 84i64, 85i64,
            86i64, 87i64, 88i64, 89i64, 90i64, 91i64, 92i64, 93i64, 94i64, 95i64, 96i64, 97i64,
            98i64, 99i64,
        ]),
        shape: &[100usize],
        axis: None,
        output: Values::I(&[
            82i64, 36i64, 20i64, 5i64, 93i64, 16i64, 94i64, 52i64, 72i64, 90i64, 83i64, 13i64,
            81i64, 37i64, 11i64, 10i64, 75i64, 8i64, 27i64, 9i64, 97i64, 23i64, 22i64, 19i64,
            50i64, 98i64, 85i64, 44i64, 71i64, 4i64, 25i64, 70i64, 34i64, 39i64, 64i64, 57i64,
            65i64, 42i64, 66i64, 15i64, 30i64, 2i64, 35i64, 86i64, 43i64, 17i64, 74i64, 28i64,
            87i64, 18i64, 80i64, 3i64, 1i64, 55i64, 53i64, 24i64, 68i64, 21i64, 47i64, 0i64, 60i64,
            6i64, 62i64, 67i64, 45i64, 84i64, 26i64, 51i64, 49i64, 91i64, 92i64, 99i64, 40i64,
            61i64, 12i64, 32i64, 96i64, 46i64, 58i64, 14i64, 73i64, 38i64, 88i64, 31i64, 89i64,
            48i64, 77i64, 76i64, 7i64, 63i64, 69i64, 78i64, 59i64, 54i64, 29i64, 41i64, 56i64,
            33i64, 79i64, 95i64,
        ]),
        has: false,
        uint: 0x5D77DC28,
    },
    ArrayPermCase {
        label: "seed0_float64_1d_n0_axis_none",
        seed: 0,
        input: Values::F(&[]),
        shape: &[0usize],
        axis: None,
        output: Values::F(&[]),
        has: false,
        uint: 0x00000000,
    },
    ArrayPermCase {
        label: "seed0_float64_1d_n1_axis_none",
        seed: 0,
        input: Values::F(&[0xC004000000000000]),
        shape: &[1usize],
        axis: None,
        output: Values::F(&[0xC004000000000000]),
        has: false,
        uint: 0x00000000,
    },
    ArrayPermCase {
        label: "seed0_float64_1d_n2_axis_none",
        seed: 0,
        input: Values::F(&[0xC004000000000000, 0x400A000000000000]),
        shape: &[2usize],
        axis: None,
        output: Values::F(&[0xC004000000000000, 0x400A000000000000]),
        has: true,
        uint: 0xA30FEBCF,
    },
    ArrayPermCase {
        label: "seed0_float64_1d_n10_axis_none",
        seed: 0,
        input: Values::F(&[
            0xC004000000000000,
            0xBFFDC71C71C71C72,
            0xBFF38E38E38E38E4,
            0xBFE2AAAAAAAAAAAC,
            0x3FAC71C71C71C700,
            0x3FE638E38E38E38C,
            0x3FF5555555555554,
            0x3FFF8E38E38E38E0,
            0x4004E38E38E38E38,
            0x400A000000000000,
        ]),
        shape: &[10usize],
        axis: None,
        output: Values::F(&[
            0x3FAC71C71C71C700,
            0x3FF5555555555554,
            0xBFF38E38E38E38E4,
            0x3FFF8E38E38E38E0,
            0xBFE2AAAAAAAAAAAC,
            0x3FE638E38E38E38C,
            0x400A000000000000,
            0xC004000000000000,
            0x4004E38E38E38E38,
            0xBFFDC71C71C71C72,
        ]),
        has: false,
        uint: 0xE9AA5979,
    },
    ArrayPermCase {
        label: "seed0_float64_1d_n100_axis_none",
        seed: 0,
        input: Values::F(&[
            0xC004000000000000,
            0xC003890CEDE62434,
            0xC0031219DBCC4867,
            0xC0029B26C9B26C9B,
            0xC0022433B79890CF,
            0xC001AD40A57EB503,
            0xC001364D9364D936,
            0xC000BF5A814AFD6A,
            0xC00048676F31219E,
            0xBFFFA2E8BA2E8BA3,
            0xBFFEB50295FAD40A,
            0xBFFDC71C71C71C72,
            0xBFFCD9364D9364D9,
            0xBFFBEB50295FAD40,
            0xBFFAFD6A052BF5A8,
            0xBFFA0F83E0F83E10,
            0xBFF9219DBCC48677,
            0xBFF833B79890CEDE,
            0xBFF745D1745D1746,
            0xBFF657EB50295FAD,
            0xBFF56A052BF5A815,
            0xBFF47C1F07C1F07C,
            0xBFF38E38E38E38E4,
            0xBFF2A052BF5A814B,
            0xBFF1B26C9B26C9B2,
            0xBFF0C48676F3121A,
            0xBFEFAD40A57EB502,
            0xBFEDD1745D1745D2,
            0xBFEBF5A814AFD6A0,
            0xBFEA19DBCC486770,
            0xBFE83E0F83E0F83E,
            0xBFE662433B79890E,
            0xBFE48676F31219DC,
            0xBFE2AAAAAAAAAAAA,
            0xBFE0CEDE62433B7A,
            0xBFDDE62433B79890,
            0xBFDA2E8BA2E8BA30,
            0xBFD676F31219DBD0,
            0xBFD2BF5A814AFD68,
            0xBFCE0F83E0F83E10,
            0xBFC6A052BF5A8150,
            0xBFBE62433B798900,
            0xBFAF07C1F07C1F00,
            0xBF64AFD6A052C000,
            0x3FAC71C71C71C700,
            0x3FBD1745D1745D20,
            0x3FC5FAD40A57EB50,
            0x3FCD6A052BF5A810,
            0x3FD26C9B26C9B270,
            0x3FD62433B79890D0,
            0x3FD9DBCC48676F30,
            0x3FDD9364D9364D90,
            0x3FE0A57EB50295FC,
            0x3FE2814AFD6A052C,
            0x3FE45D1745D1745C,
            0x3FE638E38E38E38C,
            0x3FE814AFD6A052C0,
            0x3FE9F07C1F07C1F0,
            0x3FEBCC48676F3120,
            0x3FEDA814AFD6A054,
            0x3FEF83E0F83E0F84,
            0x3FF0AFD6A052BF5A,
            0x3FF19DBCC48676F2,
            0x3FF28BA2E8BA2E8C,
            0x3FF379890CEDE624,
            0x3FF4676F31219DBC,
            0x3FF5555555555556,
            0x3FF6433B79890CEE,
            0x3FF731219DBCC486,
            0x3FF81F07C1F07C20,
            0x3FF90CEDE62433B8,
            0x3FF9FAD40A57EB50,
            0x3FFAE8BA2E8BA2E8,
            0x3FFBD6A052BF5A80,
            0x3FFCC48676F31218,
            0x3FFDB26C9B26C9B4,
            0x3FFEA052BF5A814C,
            0x3FFF8E38E38E38E4,
            0x40003E0F83E0F83E,
            0x4000B50295FAD40A,
            0x40012BF5A814AFD6,
            0x4001A2E8BA2E8BA2,
            0x400219DBCC486770,
            0x400290CEDE62433C,
            0x400307C1F07C1F08,
            0x40037EB50295FAD4,
            0x4003F5A814AFD6A0,
            0x40046C9B26C9B26C,
            0x4004E38E38E38E38,
            0x40055A814AFD6A06,
            0x4005D1745D1745D2,
            0x400648676F31219E,
            0x4006BF5A814AFD6A,
            0x4007364D9364D936,
            0x4007AD40A57EB502,
            0x40082433B79890CE,
            0x40089B26C9B26C9C,
            0x40091219DBCC4868,
            0x4009890CEDE62434,
            0x400A000000000000,
        ]),
        shape: &[100usize],
        axis: None,
        output: Values::F(&[
            0x400219DBCC486770,
            0xBFDA2E8BA2E8BA30,
            0xBFF56A052BF5A815,
            0xC001AD40A57EB503,
            0x4007364D9364D936,
            0xBFF9219DBCC48677,
            0x4007AD40A57EB502,
            0x3FE0A57EB50295FC,
            0x3FFAE8BA2E8BA2E8,
            0x4005D1745D1745D2,
            0x400290CEDE62433C,
            0xBFFBEB50295FAD40,
            0x4001A2E8BA2E8BA2,
            0xBFD676F31219DBD0,
            0xBFFDC71C71C71C72,
            0xBFFEB50295FAD40A,
            0x3FFDB26C9B26C9B4,
            0xC00048676F31219E,
            0xBFEDD1745D1745D2,
            0xBFFFA2E8BA2E8BA3,
            0x40091219DBCC4868,
            0xBFF2A052BF5A814B,
            0xBFF38E38E38E38E4,
            0xBFF657EB50295FAD,
            0x3FD9DBCC48676F30,
            0x4009890CEDE62434,
            0x40037EB50295FAD4,
            0x3FAC71C71C71C700,
            0x3FF9FAD40A57EB50,
            0xC0022433B79890CF,
            0xBFF0C48676F3121A,
            0x3FF90CEDE62433B8,
            0xBFE0CEDE62433B7A,
            0xBFCE0F83E0F83E10,
            0x3FF379890CEDE624,
            0x3FE9F07C1F07C1F0,
            0x3FF4676F31219DBC,
            0xBFAF07C1F07C1F00,
            0x3FF5555555555556,
            0xBFFA0F83E0F83E10,
            0xBFE83E0F83E0F83E,
            0xC0031219DBCC4867,
            0xBFDDE62433B79890,
            0x4003F5A814AFD6A0,
            0xBF64AFD6A052C000,
            0xBFF833B79890CEDE,
            0x3FFCC48676F31218,
            0xBFEBF5A814AFD6A0,
            0x40046C9B26C9B26C,
            0xBFF745D1745D1746,
            0x40012BF5A814AFD6,
            0xC0029B26C9B26C9B,
            0xC003890CEDE62434,
            0x3FE638E38E38E38C,
            0x3FE2814AFD6A052C,
            0xBFF1B26C9B26C9B2,
            0x3FF731219DBCC486,
            0xBFF47C1F07C1F07C,
            0x3FCD6A052BF5A810,
            0xC004000000000000,
            0x3FEF83E0F83E0F84,
            0xC001364D9364D936,
            0x3FF19DBCC48676F2,
            0x3FF6433B79890CEE,
            0x3FBD1745D1745D20,
            0x400307C1F07C1F08,
            0xBFEFAD40A57EB502,
            0x3FDD9364D9364D90,
            0x3FD62433B79890D0,
            0x400648676F31219E,
            0x4006BF5A814AFD6A,
            0x400A000000000000,
            0xBFC6A052BF5A8150,
            0x3FF0AFD6A052BF5A,
            0xBFFCD9364D9364D9,
            0xBFE48676F31219DC,
            0x40089B26C9B26C9C,
            0x3FC5FAD40A57EB50,
            0x3FEBCC48676F3120,
            0xBFFAFD6A052BF5A8,
            0x3FFBD6A052BF5A80,
            0xBFD2BF5A814AFD68,
            0x4004E38E38E38E38,
            0xBFE662433B79890E,
            0x40055A814AFD6A06,
            0x3FD26C9B26C9B270,
            0x3FFF8E38E38E38E4,
            0x3FFEA052BF5A814C,
            0xC000BF5A814AFD6A,
            0x3FF28BA2E8BA2E8C,
            0x3FF81F07C1F07C20,
            0x40003E0F83E0F83E,
            0x3FEDA814AFD6A054,
            0x3FE45D1745D1745C,
            0xBFEA19DBCC486770,
            0xBFBE62433B798900,
            0x3FE814AFD6A052C0,
            0xBFE2AAAAAAAAAAAA,
            0x4000B50295FAD40A,
            0x40082433B79890CE,
        ]),
        has: false,
        uint: 0x5D77DC28,
    },
    ArrayPermCase {
        label: "seed1_int64_1d_n0_axis_none",
        seed: 1,
        input: Values::I(&[]),
        shape: &[0usize],
        axis: None,
        output: Values::I(&[]),
        has: false,
        uint: 0x00000000,
    },
    ArrayPermCase {
        label: "seed1_int64_1d_n1_axis_none",
        seed: 1,
        input: Values::I(&[0i64]),
        shape: &[1usize],
        axis: None,
        output: Values::I(&[0i64]),
        has: false,
        uint: 0x00000000,
    },
    ArrayPermCase {
        label: "seed1_int64_1d_n2_axis_none",
        seed: 1,
        input: Values::I(&[0i64, 1i64]),
        shape: &[2usize],
        axis: None,
        output: Values::I(&[0i64, 1i64]),
        has: true,
        uint: 0x8306BDF3,
    },
    ArrayPermCase {
        label: "seed1_int64_1d_n10_axis_none",
        seed: 1,
        input: Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64]),
        shape: &[10usize],
        axis: None,
        output: Values::I(&[8i64, 4i64, 7i64, 0i64, 1i64, 2i64, 5i64, 9i64, 6i64, 3i64]),
        has: false,
        uint: 0x6C5F1F45,
    },
    ArrayPermCase {
        label: "seed1_int64_1d_n100_axis_none",
        seed: 1,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64, 12i64, 13i64,
            14i64, 15i64, 16i64, 17i64, 18i64, 19i64, 20i64, 21i64, 22i64, 23i64, 24i64, 25i64,
            26i64, 27i64, 28i64, 29i64, 30i64, 31i64, 32i64, 33i64, 34i64, 35i64, 36i64, 37i64,
            38i64, 39i64, 40i64, 41i64, 42i64, 43i64, 44i64, 45i64, 46i64, 47i64, 48i64, 49i64,
            50i64, 51i64, 52i64, 53i64, 54i64, 55i64, 56i64, 57i64, 58i64, 59i64, 60i64, 61i64,
            62i64, 63i64, 64i64, 65i64, 66i64, 67i64, 68i64, 69i64, 70i64, 71i64, 72i64, 73i64,
            74i64, 75i64, 76i64, 77i64, 78i64, 79i64, 80i64, 81i64, 82i64, 83i64, 84i64, 85i64,
            86i64, 87i64, 88i64, 89i64, 90i64, 91i64, 92i64, 93i64, 94i64, 95i64, 96i64, 97i64,
            98i64, 99i64,
        ]),
        shape: &[100usize],
        axis: None,
        output: Values::I(&[
            48i64, 8i64, 16i64, 81i64, 6i64, 99i64, 38i64, 5i64, 55i64, 34i64, 20i64, 67i64, 56i64,
            85i64, 87i64, 17i64, 60i64, 43i64, 19i64, 80i64, 45i64, 14i64, 62i64, 70i64, 75i64,
            94i64, 54i64, 47i64, 84i64, 23i64, 30i64, 29i64, 79i64, 44i64, 71i64, 66i64, 28i64,
            61i64, 15i64, 39i64, 63i64, 73i64, 52i64, 27i64, 3i64, 68i64, 35i64, 21i64, 7i64,
            65i64, 22i64, 31i64, 64i64, 13i64, 88i64, 98i64, 24i64, 33i64, 89i64, 95i64, 86i64,
            90i64, 25i64, 9i64, 57i64, 78i64, 0i64, 49i64, 18i64, 4i64, 37i64, 1i64, 11i64, 12i64,
            83i64, 97i64, 92i64, 40i64, 10i64, 58i64, 93i64, 26i64, 91i64, 96i64, 53i64, 50i64,
            2i64, 42i64, 76i64, 74i64, 51i64, 36i64, 69i64, 72i64, 32i64, 41i64, 46i64, 82i64,
            77i64, 59i64,
        ]),
        has: true,
        uint: 0x2688CB97,
    },
    ArrayPermCase {
        label: "seed1_float64_1d_n0_axis_none",
        seed: 1,
        input: Values::F(&[]),
        shape: &[0usize],
        axis: None,
        output: Values::F(&[]),
        has: false,
        uint: 0x00000000,
    },
    ArrayPermCase {
        label: "seed1_float64_1d_n1_axis_none",
        seed: 1,
        input: Values::F(&[0xC004000000000000]),
        shape: &[1usize],
        axis: None,
        output: Values::F(&[0xC004000000000000]),
        has: false,
        uint: 0x00000000,
    },
    ArrayPermCase {
        label: "seed1_float64_1d_n2_axis_none",
        seed: 1,
        input: Values::F(&[0xC004000000000000, 0x400A000000000000]),
        shape: &[2usize],
        axis: None,
        output: Values::F(&[0xC004000000000000, 0x400A000000000000]),
        has: true,
        uint: 0x8306BDF3,
    },
    ArrayPermCase {
        label: "seed1_float64_1d_n10_axis_none",
        seed: 1,
        input: Values::F(&[
            0xC004000000000000,
            0xBFFDC71C71C71C72,
            0xBFF38E38E38E38E4,
            0xBFE2AAAAAAAAAAAC,
            0x3FAC71C71C71C700,
            0x3FE638E38E38E38C,
            0x3FF5555555555554,
            0x3FFF8E38E38E38E0,
            0x4004E38E38E38E38,
            0x400A000000000000,
        ]),
        shape: &[10usize],
        axis: None,
        output: Values::F(&[
            0x4004E38E38E38E38,
            0x3FAC71C71C71C700,
            0x3FFF8E38E38E38E0,
            0xC004000000000000,
            0xBFFDC71C71C71C72,
            0xBFF38E38E38E38E4,
            0x3FE638E38E38E38C,
            0x400A000000000000,
            0x3FF5555555555554,
            0xBFE2AAAAAAAAAAAC,
        ]),
        has: false,
        uint: 0x6C5F1F45,
    },
    ArrayPermCase {
        label: "seed1_float64_1d_n100_axis_none",
        seed: 1,
        input: Values::F(&[
            0xC004000000000000,
            0xC003890CEDE62434,
            0xC0031219DBCC4867,
            0xC0029B26C9B26C9B,
            0xC0022433B79890CF,
            0xC001AD40A57EB503,
            0xC001364D9364D936,
            0xC000BF5A814AFD6A,
            0xC00048676F31219E,
            0xBFFFA2E8BA2E8BA3,
            0xBFFEB50295FAD40A,
            0xBFFDC71C71C71C72,
            0xBFFCD9364D9364D9,
            0xBFFBEB50295FAD40,
            0xBFFAFD6A052BF5A8,
            0xBFFA0F83E0F83E10,
            0xBFF9219DBCC48677,
            0xBFF833B79890CEDE,
            0xBFF745D1745D1746,
            0xBFF657EB50295FAD,
            0xBFF56A052BF5A815,
            0xBFF47C1F07C1F07C,
            0xBFF38E38E38E38E4,
            0xBFF2A052BF5A814B,
            0xBFF1B26C9B26C9B2,
            0xBFF0C48676F3121A,
            0xBFEFAD40A57EB502,
            0xBFEDD1745D1745D2,
            0xBFEBF5A814AFD6A0,
            0xBFEA19DBCC486770,
            0xBFE83E0F83E0F83E,
            0xBFE662433B79890E,
            0xBFE48676F31219DC,
            0xBFE2AAAAAAAAAAAA,
            0xBFE0CEDE62433B7A,
            0xBFDDE62433B79890,
            0xBFDA2E8BA2E8BA30,
            0xBFD676F31219DBD0,
            0xBFD2BF5A814AFD68,
            0xBFCE0F83E0F83E10,
            0xBFC6A052BF5A8150,
            0xBFBE62433B798900,
            0xBFAF07C1F07C1F00,
            0xBF64AFD6A052C000,
            0x3FAC71C71C71C700,
            0x3FBD1745D1745D20,
            0x3FC5FAD40A57EB50,
            0x3FCD6A052BF5A810,
            0x3FD26C9B26C9B270,
            0x3FD62433B79890D0,
            0x3FD9DBCC48676F30,
            0x3FDD9364D9364D90,
            0x3FE0A57EB50295FC,
            0x3FE2814AFD6A052C,
            0x3FE45D1745D1745C,
            0x3FE638E38E38E38C,
            0x3FE814AFD6A052C0,
            0x3FE9F07C1F07C1F0,
            0x3FEBCC48676F3120,
            0x3FEDA814AFD6A054,
            0x3FEF83E0F83E0F84,
            0x3FF0AFD6A052BF5A,
            0x3FF19DBCC48676F2,
            0x3FF28BA2E8BA2E8C,
            0x3FF379890CEDE624,
            0x3FF4676F31219DBC,
            0x3FF5555555555556,
            0x3FF6433B79890CEE,
            0x3FF731219DBCC486,
            0x3FF81F07C1F07C20,
            0x3FF90CEDE62433B8,
            0x3FF9FAD40A57EB50,
            0x3FFAE8BA2E8BA2E8,
            0x3FFBD6A052BF5A80,
            0x3FFCC48676F31218,
            0x3FFDB26C9B26C9B4,
            0x3FFEA052BF5A814C,
            0x3FFF8E38E38E38E4,
            0x40003E0F83E0F83E,
            0x4000B50295FAD40A,
            0x40012BF5A814AFD6,
            0x4001A2E8BA2E8BA2,
            0x400219DBCC486770,
            0x400290CEDE62433C,
            0x400307C1F07C1F08,
            0x40037EB50295FAD4,
            0x4003F5A814AFD6A0,
            0x40046C9B26C9B26C,
            0x4004E38E38E38E38,
            0x40055A814AFD6A06,
            0x4005D1745D1745D2,
            0x400648676F31219E,
            0x4006BF5A814AFD6A,
            0x4007364D9364D936,
            0x4007AD40A57EB502,
            0x40082433B79890CE,
            0x40089B26C9B26C9C,
            0x40091219DBCC4868,
            0x4009890CEDE62434,
            0x400A000000000000,
        ]),
        shape: &[100usize],
        axis: None,
        output: Values::F(&[
            0x3FD26C9B26C9B270,
            0xC00048676F31219E,
            0xBFF9219DBCC48677,
            0x4001A2E8BA2E8BA2,
            0xC001364D9364D936,
            0x400A000000000000,
            0xBFD2BF5A814AFD68,
            0xC001AD40A57EB503,
            0x3FE638E38E38E38C,
            0xBFE0CEDE62433B7A,
            0xBFF56A052BF5A815,
            0x3FF6433B79890CEE,
            0x3FE814AFD6A052C0,
            0x40037EB50295FAD4,
            0x40046C9B26C9B26C,
            0xBFF833B79890CEDE,
            0x3FEF83E0F83E0F84,
            0xBF64AFD6A052C000,
            0xBFF657EB50295FAD,
            0x40012BF5A814AFD6,
            0x3FBD1745D1745D20,
            0xBFFAFD6A052BF5A8,
            0x3FF19DBCC48676F2,
            0x3FF90CEDE62433B8,
            0x3FFDB26C9B26C9B4,
            0x4007AD40A57EB502,
            0x3FE45D1745D1745C,
            0x3FCD6A052BF5A810,
            0x400307C1F07C1F08,
            0xBFF2A052BF5A814B,
            0xBFE83E0F83E0F83E,
            0xBFEA19DBCC486770,
            0x4000B50295FAD40A,
            0x3FAC71C71C71C700,
            0x3FF9FAD40A57EB50,
            0x3FF5555555555556,
            0xBFEBF5A814AFD6A0,
            0x3FF0AFD6A052BF5A,
            0xBFFA0F83E0F83E10,
            0xBFCE0F83E0F83E10,
            0x3FF28BA2E8BA2E8C,
            0x3FFBD6A052BF5A80,
            0x3FE0A57EB50295FC,
            0xBFEDD1745D1745D2,
            0xC0029B26C9B26C9B,
            0x3FF731219DBCC486,
            0xBFDDE62433B79890,
            0xBFF47C1F07C1F07C,
            0xC000BF5A814AFD6A,
            0x3FF4676F31219DBC,
            0xBFF38E38E38E38E4,
            0xBFE662433B79890E,
            0x3FF379890CEDE624,
            0xBFFBEB50295FAD40,
            0x4004E38E38E38E38,
            0x4009890CEDE62434,
            0xBFF1B26C9B26C9B2,
            0xBFE2AAAAAAAAAAAA,
            0x40055A814AFD6A06,
            0x40082433B79890CE,
            0x4003F5A814AFD6A0,
            0x4005D1745D1745D2,
            0xBFF0C48676F3121A,
            0xBFFFA2E8BA2E8BA3,
            0x3FE9F07C1F07C1F0,
            0x40003E0F83E0F83E,
            0xC004000000000000,
            0x3FD62433B79890D0,
            0xBFF745D1745D1746,
            0xC0022433B79890CF,
            0xBFD676F31219DBD0,
            0xC003890CEDE62434,
            0xBFFDC71C71C71C72,
            0xBFFCD9364D9364D9,
            0x400290CEDE62433C,
            0x40091219DBCC4868,
            0x4006BF5A814AFD6A,
            0xBFC6A052BF5A8150,
            0xBFFEB50295FAD40A,
            0x3FEBCC48676F3120,
            0x4007364D9364D936,
            0xBFEFAD40A57EB502,
            0x400648676F31219E,
            0x40089B26C9B26C9C,
            0x3FE2814AFD6A052C,
            0x3FD9DBCC48676F30,
            0xC0031219DBCC4867,
            0xBFAF07C1F07C1F00,
            0x3FFEA052BF5A814C,
            0x3FFCC48676F31218,
            0x3FDD9364D9364D90,
            0xBFDA2E8BA2E8BA30,
            0x3FF81F07C1F07C20,
            0x3FFAE8BA2E8BA2E8,
            0xBFE48676F31219DC,
            0xBFBE62433B798900,
            0x3FC5FAD40A57EB50,
            0x400219DBCC486770,
            0x3FFF8E38E38E38E4,
            0x3FEDA814AFD6A054,
        ]),
        has: true,
        uint: 0x2688CB97,
    },
    ArrayPermCase {
        label: "seed42_int64_1d_n0_axis_none",
        seed: 42,
        input: Values::I(&[]),
        shape: &[0usize],
        axis: None,
        output: Values::I(&[]),
        has: false,
        uint: 0x00000000,
    },
    ArrayPermCase {
        label: "seed42_int64_1d_n1_axis_none",
        seed: 42,
        input: Values::I(&[0i64]),
        shape: &[1usize],
        axis: None,
        output: Values::I(&[0i64]),
        has: false,
        uint: 0x00000000,
    },
    ArrayPermCase {
        label: "seed42_int64_1d_n2_axis_none",
        seed: 42,
        input: Values::I(&[0i64, 1i64]),
        shape: &[2usize],
        axis: None,
        output: Values::I(&[1i64, 0i64]),
        has: true,
        uint: 0xC621FBCD,
    },
    ArrayPermCase {
        label: "seed42_int64_1d_n10_axis_none",
        seed: 42,
        input: Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64]),
        shape: &[10usize],
        axis: None,
        output: Values::I(&[5i64, 6i64, 0i64, 7i64, 3i64, 2i64, 4i64, 9i64, 1i64, 8i64]),
        has: false,
        uint: 0xF9C262ED,
    },
    ArrayPermCase {
        label: "seed42_int64_1d_n100_axis_none",
        seed: 42,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64, 12i64, 13i64,
            14i64, 15i64, 16i64, 17i64, 18i64, 19i64, 20i64, 21i64, 22i64, 23i64, 24i64, 25i64,
            26i64, 27i64, 28i64, 29i64, 30i64, 31i64, 32i64, 33i64, 34i64, 35i64, 36i64, 37i64,
            38i64, 39i64, 40i64, 41i64, 42i64, 43i64, 44i64, 45i64, 46i64, 47i64, 48i64, 49i64,
            50i64, 51i64, 52i64, 53i64, 54i64, 55i64, 56i64, 57i64, 58i64, 59i64, 60i64, 61i64,
            62i64, 63i64, 64i64, 65i64, 66i64, 67i64, 68i64, 69i64, 70i64, 71i64, 72i64, 73i64,
            74i64, 75i64, 76i64, 77i64, 78i64, 79i64, 80i64, 81i64, 82i64, 83i64, 84i64, 85i64,
            86i64, 87i64, 88i64, 89i64, 90i64, 91i64, 92i64, 93i64, 94i64, 95i64, 96i64, 97i64,
            98i64, 99i64,
        ]),
        shape: &[100usize],
        axis: None,
        output: Values::I(&[
            59i64, 21i64, 56i64, 18i64, 33i64, 42i64, 50i64, 27i64, 92i64, 71i64, 2i64, 25i64,
            24i64, 52i64, 81i64, 99i64, 51i64, 61i64, 4i64, 97i64, 94i64, 37i64, 28i64, 80i64,
            7i64, 57i64, 79i64, 26i64, 76i64, 78i64, 38i64, 0i64, 86i64, 46i64, 10i64, 29i64,
            70i64, 45i64, 17i64, 39i64, 91i64, 40i64, 89i64, 5i64, 68i64, 1i64, 95i64, 84i64,
            63i64, 3i64, 83i64, 93i64, 20i64, 87i64, 43i64, 73i64, 32i64, 75i64, 23i64, 96i64,
            69i64, 15i64, 48i64, 55i64, 60i64, 9i64, 62i64, 31i64, 72i64, 16i64, 44i64, 82i64,
            67i64, 34i64, 30i64, 58i64, 74i64, 88i64, 98i64, 54i64, 49i64, 6i64, 90i64, 11i64,
            85i64, 41i64, 22i64, 19i64, 35i64, 64i64, 47i64, 12i64, 53i64, 14i64, 13i64, 66i64,
            36i64, 65i64, 77i64, 8i64,
        ]),
        has: false,
        uint: 0x07E3AD77,
    },
    ArrayPermCase {
        label: "seed42_float64_1d_n0_axis_none",
        seed: 42,
        input: Values::F(&[]),
        shape: &[0usize],
        axis: None,
        output: Values::F(&[]),
        has: false,
        uint: 0x00000000,
    },
    ArrayPermCase {
        label: "seed42_float64_1d_n1_axis_none",
        seed: 42,
        input: Values::F(&[0xC004000000000000]),
        shape: &[1usize],
        axis: None,
        output: Values::F(&[0xC004000000000000]),
        has: false,
        uint: 0x00000000,
    },
    ArrayPermCase {
        label: "seed42_float64_1d_n2_axis_none",
        seed: 42,
        input: Values::F(&[0xC004000000000000, 0x400A000000000000]),
        shape: &[2usize],
        axis: None,
        output: Values::F(&[0x400A000000000000, 0xC004000000000000]),
        has: true,
        uint: 0xC621FBCD,
    },
    ArrayPermCase {
        label: "seed42_float64_1d_n10_axis_none",
        seed: 42,
        input: Values::F(&[
            0xC004000000000000,
            0xBFFDC71C71C71C72,
            0xBFF38E38E38E38E4,
            0xBFE2AAAAAAAAAAAC,
            0x3FAC71C71C71C700,
            0x3FE638E38E38E38C,
            0x3FF5555555555554,
            0x3FFF8E38E38E38E0,
            0x4004E38E38E38E38,
            0x400A000000000000,
        ]),
        shape: &[10usize],
        axis: None,
        output: Values::F(&[
            0x3FE638E38E38E38C,
            0x3FF5555555555554,
            0xC004000000000000,
            0x3FFF8E38E38E38E0,
            0xBFE2AAAAAAAAAAAC,
            0xBFF38E38E38E38E4,
            0x3FAC71C71C71C700,
            0x400A000000000000,
            0xBFFDC71C71C71C72,
            0x4004E38E38E38E38,
        ]),
        has: false,
        uint: 0xF9C262ED,
    },
    ArrayPermCase {
        label: "seed42_float64_1d_n100_axis_none",
        seed: 42,
        input: Values::F(&[
            0xC004000000000000,
            0xC003890CEDE62434,
            0xC0031219DBCC4867,
            0xC0029B26C9B26C9B,
            0xC0022433B79890CF,
            0xC001AD40A57EB503,
            0xC001364D9364D936,
            0xC000BF5A814AFD6A,
            0xC00048676F31219E,
            0xBFFFA2E8BA2E8BA3,
            0xBFFEB50295FAD40A,
            0xBFFDC71C71C71C72,
            0xBFFCD9364D9364D9,
            0xBFFBEB50295FAD40,
            0xBFFAFD6A052BF5A8,
            0xBFFA0F83E0F83E10,
            0xBFF9219DBCC48677,
            0xBFF833B79890CEDE,
            0xBFF745D1745D1746,
            0xBFF657EB50295FAD,
            0xBFF56A052BF5A815,
            0xBFF47C1F07C1F07C,
            0xBFF38E38E38E38E4,
            0xBFF2A052BF5A814B,
            0xBFF1B26C9B26C9B2,
            0xBFF0C48676F3121A,
            0xBFEFAD40A57EB502,
            0xBFEDD1745D1745D2,
            0xBFEBF5A814AFD6A0,
            0xBFEA19DBCC486770,
            0xBFE83E0F83E0F83E,
            0xBFE662433B79890E,
            0xBFE48676F31219DC,
            0xBFE2AAAAAAAAAAAA,
            0xBFE0CEDE62433B7A,
            0xBFDDE62433B79890,
            0xBFDA2E8BA2E8BA30,
            0xBFD676F31219DBD0,
            0xBFD2BF5A814AFD68,
            0xBFCE0F83E0F83E10,
            0xBFC6A052BF5A8150,
            0xBFBE62433B798900,
            0xBFAF07C1F07C1F00,
            0xBF64AFD6A052C000,
            0x3FAC71C71C71C700,
            0x3FBD1745D1745D20,
            0x3FC5FAD40A57EB50,
            0x3FCD6A052BF5A810,
            0x3FD26C9B26C9B270,
            0x3FD62433B79890D0,
            0x3FD9DBCC48676F30,
            0x3FDD9364D9364D90,
            0x3FE0A57EB50295FC,
            0x3FE2814AFD6A052C,
            0x3FE45D1745D1745C,
            0x3FE638E38E38E38C,
            0x3FE814AFD6A052C0,
            0x3FE9F07C1F07C1F0,
            0x3FEBCC48676F3120,
            0x3FEDA814AFD6A054,
            0x3FEF83E0F83E0F84,
            0x3FF0AFD6A052BF5A,
            0x3FF19DBCC48676F2,
            0x3FF28BA2E8BA2E8C,
            0x3FF379890CEDE624,
            0x3FF4676F31219DBC,
            0x3FF5555555555556,
            0x3FF6433B79890CEE,
            0x3FF731219DBCC486,
            0x3FF81F07C1F07C20,
            0x3FF90CEDE62433B8,
            0x3FF9FAD40A57EB50,
            0x3FFAE8BA2E8BA2E8,
            0x3FFBD6A052BF5A80,
            0x3FFCC48676F31218,
            0x3FFDB26C9B26C9B4,
            0x3FFEA052BF5A814C,
            0x3FFF8E38E38E38E4,
            0x40003E0F83E0F83E,
            0x4000B50295FAD40A,
            0x40012BF5A814AFD6,
            0x4001A2E8BA2E8BA2,
            0x400219DBCC486770,
            0x400290CEDE62433C,
            0x400307C1F07C1F08,
            0x40037EB50295FAD4,
            0x4003F5A814AFD6A0,
            0x40046C9B26C9B26C,
            0x4004E38E38E38E38,
            0x40055A814AFD6A06,
            0x4005D1745D1745D2,
            0x400648676F31219E,
            0x4006BF5A814AFD6A,
            0x4007364D9364D936,
            0x4007AD40A57EB502,
            0x40082433B79890CE,
            0x40089B26C9B26C9C,
            0x40091219DBCC4868,
            0x4009890CEDE62434,
            0x400A000000000000,
        ]),
        shape: &[100usize],
        axis: None,
        output: Values::F(&[
            0x3FEDA814AFD6A054,
            0xBFF47C1F07C1F07C,
            0x3FE814AFD6A052C0,
            0xBFF745D1745D1746,
            0xBFE2AAAAAAAAAAAA,
            0xBFAF07C1F07C1F00,
            0x3FD9DBCC48676F30,
            0xBFEDD1745D1745D2,
            0x4006BF5A814AFD6A,
            0x3FF9FAD40A57EB50,
            0xC0031219DBCC4867,
            0xBFF0C48676F3121A,
            0xBFF1B26C9B26C9B2,
            0x3FE0A57EB50295FC,
            0x4001A2E8BA2E8BA2,
            0x400A000000000000,
            0x3FDD9364D9364D90,
            0x3FF0AFD6A052BF5A,
            0xC0022433B79890CF,
            0x40091219DBCC4868,
            0x4007AD40A57EB502,
            0xBFD676F31219DBD0,
            0xBFEBF5A814AFD6A0,
            0x40012BF5A814AFD6,
            0xC000BF5A814AFD6A,
            0x3FE9F07C1F07C1F0,
            0x4000B50295FAD40A,
            0xBFEFAD40A57EB502,
            0x3FFEA052BF5A814C,
            0x40003E0F83E0F83E,
            0xBFD2BF5A814AFD68,
            0xC004000000000000,
            0x4003F5A814AFD6A0,
            0x3FC5FAD40A57EB50,
            0xBFFEB50295FAD40A,
            0xBFEA19DBCC486770,
            0x3FF90CEDE62433B8,
            0x3FBD1745D1745D20,
            0xBFF833B79890CEDE,
            0xBFCE0F83E0F83E10,
            0x400648676F31219E,
            0xBFC6A052BF5A8150,
            0x40055A814AFD6A06,
            0xC001AD40A57EB503,
            0x3FF731219DBCC486,
            0xC003890CEDE62434,
            0x40082433B79890CE,
            0x400307C1F07C1F08,
            0x3FF28BA2E8BA2E8C,
            0xC0029B26C9B26C9B,
            0x400290CEDE62433C,
            0x4007364D9364D936,
            0xBFF56A052BF5A815,
            0x40046C9B26C9B26C,
            0xBF64AFD6A052C000,
            0x3FFBD6A052BF5A80,
            0xBFE48676F31219DC,
            0x3FFDB26C9B26C9B4,
            0xBFF2A052BF5A814B,
            0x40089B26C9B26C9C,
            0x3FF81F07C1F07C20,
            0xBFFA0F83E0F83E10,
            0x3FD26C9B26C9B270,
            0x3FE638E38E38E38C,
            0x3FEF83E0F83E0F84,
            0xBFFFA2E8BA2E8BA3,
            0x3FF19DBCC48676F2,
            0xBFE662433B79890E,
            0x3FFAE8BA2E8BA2E8,
            0xBFF9219DBCC48677,
            0x3FAC71C71C71C700,
            0x400219DBCC486770,
            0x3FF6433B79890CEE,
            0xBFE0CEDE62433B7A,
            0xBFE83E0F83E0F83E,
            0x3FEBCC48676F3120,
            0x3FFCC48676F31218,
            0x4004E38E38E38E38,
            0x4009890CEDE62434,
            0x3FE45D1745D1745C,
            0x3FD62433B79890D0,
            0xC001364D9364D936,
            0x4005D1745D1745D2,
            0xBFFDC71C71C71C72,
            0x40037EB50295FAD4,
            0xBFBE62433B798900,
            0xBFF38E38E38E38E4,
            0xBFF657EB50295FAD,
            0xBFDDE62433B79890,
            0x3FF379890CEDE624,
            0x3FCD6A052BF5A810,
            0xBFFCD9364D9364D9,
            0x3FE2814AFD6A052C,
            0xBFFAFD6A052BF5A8,
            0xBFFBEB50295FAD40,
            0x3FF5555555555556,
            0xBFDA2E8BA2E8BA30,
            0x3FF4676F31219DBC,
            0x3FFF8E38E38E38E4,
            0xC00048676F31219E,
        ]),
        has: false,
        uint: 0x07E3AD77,
    },
    ArrayPermCase {
        label: "seed1234_int64_1d_n0_axis_none",
        seed: 1234,
        input: Values::I(&[]),
        shape: &[0usize],
        axis: None,
        output: Values::I(&[]),
        has: false,
        uint: 0x00000000,
    },
    ArrayPermCase {
        label: "seed1234_int64_1d_n1_axis_none",
        seed: 1234,
        input: Values::I(&[0i64]),
        shape: &[1usize],
        axis: None,
        output: Values::I(&[0i64]),
        has: false,
        uint: 0x00000000,
    },
    ArrayPermCase {
        label: "seed1234_int64_1d_n2_axis_none",
        seed: 1234,
        input: Values::I(&[0i64, 1i64]),
        shape: &[2usize],
        axis: None,
        output: Values::I(&[1i64, 0i64]),
        has: true,
        uint: 0xFA08FEF3,
    },
    ArrayPermCase {
        label: "seed1234_int64_1d_n10_axis_none",
        seed: 1234,
        input: Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64]),
        shape: &[10usize],
        axis: None,
        output: Values::I(&[8i64, 9i64, 5i64, 0i64, 2i64, 6i64, 4i64, 7i64, 1i64, 3i64]),
        has: true,
        uint: 0x1E3B3A1F,
    },
    ArrayPermCase {
        label: "seed1234_int64_1d_n100_axis_none",
        seed: 1234,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64, 12i64, 13i64,
            14i64, 15i64, 16i64, 17i64, 18i64, 19i64, 20i64, 21i64, 22i64, 23i64, 24i64, 25i64,
            26i64, 27i64, 28i64, 29i64, 30i64, 31i64, 32i64, 33i64, 34i64, 35i64, 36i64, 37i64,
            38i64, 39i64, 40i64, 41i64, 42i64, 43i64, 44i64, 45i64, 46i64, 47i64, 48i64, 49i64,
            50i64, 51i64, 52i64, 53i64, 54i64, 55i64, 56i64, 57i64, 58i64, 59i64, 60i64, 61i64,
            62i64, 63i64, 64i64, 65i64, 66i64, 67i64, 68i64, 69i64, 70i64, 71i64, 72i64, 73i64,
            74i64, 75i64, 76i64, 77i64, 78i64, 79i64, 80i64, 81i64, 82i64, 83i64, 84i64, 85i64,
            86i64, 87i64, 88i64, 89i64, 90i64, 91i64, 92i64, 93i64, 94i64, 95i64, 96i64, 97i64,
            98i64, 99i64,
        ]),
        shape: &[100usize],
        axis: None,
        output: Values::I(&[
            26i64, 86i64, 84i64, 56i64, 66i64, 40i64, 89i64, 81i64, 99i64, 19i64, 97i64, 91i64,
            96i64, 42i64, 15i64, 92i64, 22i64, 44i64, 24i64, 39i64, 71i64, 75i64, 59i64, 21i64,
            67i64, 33i64, 61i64, 32i64, 88i64, 10i64, 50i64, 34i64, 18i64, 94i64, 25i64, 69i64,
            74i64, 41i64, 76i64, 57i64, 78i64, 5i64, 65i64, 30i64, 12i64, 35i64, 90i64, 49i64,
            85i64, 43i64, 46i64, 79i64, 9i64, 53i64, 20i64, 51i64, 13i64, 93i64, 68i64, 63i64,
            73i64, 29i64, 16i64, 28i64, 55i64, 47i64, 38i64, 36i64, 80i64, 23i64, 98i64, 64i64,
            62i64, 0i64, 37i64, 11i64, 72i64, 87i64, 45i64, 17i64, 83i64, 3i64, 8i64, 77i64, 2i64,
            48i64, 54i64, 60i64, 6i64, 27i64, 95i64, 7i64, 31i64, 70i64, 4i64, 82i64, 14i64, 52i64,
            1i64, 58i64,
        ]),
        has: true,
        uint: 0x73BEE7A3,
    },
    ArrayPermCase {
        label: "seed1234_float64_1d_n0_axis_none",
        seed: 1234,
        input: Values::F(&[]),
        shape: &[0usize],
        axis: None,
        output: Values::F(&[]),
        has: false,
        uint: 0x00000000,
    },
    ArrayPermCase {
        label: "seed1234_float64_1d_n1_axis_none",
        seed: 1234,
        input: Values::F(&[0xC004000000000000]),
        shape: &[1usize],
        axis: None,
        output: Values::F(&[0xC004000000000000]),
        has: false,
        uint: 0x00000000,
    },
    ArrayPermCase {
        label: "seed1234_float64_1d_n2_axis_none",
        seed: 1234,
        input: Values::F(&[0xC004000000000000, 0x400A000000000000]),
        shape: &[2usize],
        axis: None,
        output: Values::F(&[0x400A000000000000, 0xC004000000000000]),
        has: true,
        uint: 0xFA08FEF3,
    },
    ArrayPermCase {
        label: "seed1234_float64_1d_n10_axis_none",
        seed: 1234,
        input: Values::F(&[
            0xC004000000000000,
            0xBFFDC71C71C71C72,
            0xBFF38E38E38E38E4,
            0xBFE2AAAAAAAAAAAC,
            0x3FAC71C71C71C700,
            0x3FE638E38E38E38C,
            0x3FF5555555555554,
            0x3FFF8E38E38E38E0,
            0x4004E38E38E38E38,
            0x400A000000000000,
        ]),
        shape: &[10usize],
        axis: None,
        output: Values::F(&[
            0x4004E38E38E38E38,
            0x400A000000000000,
            0x3FE638E38E38E38C,
            0xC004000000000000,
            0xBFF38E38E38E38E4,
            0x3FF5555555555554,
            0x3FAC71C71C71C700,
            0x3FFF8E38E38E38E0,
            0xBFFDC71C71C71C72,
            0xBFE2AAAAAAAAAAAC,
        ]),
        has: true,
        uint: 0x1E3B3A1F,
    },
    ArrayPermCase {
        label: "seed1234_float64_1d_n100_axis_none",
        seed: 1234,
        input: Values::F(&[
            0xC004000000000000,
            0xC003890CEDE62434,
            0xC0031219DBCC4867,
            0xC0029B26C9B26C9B,
            0xC0022433B79890CF,
            0xC001AD40A57EB503,
            0xC001364D9364D936,
            0xC000BF5A814AFD6A,
            0xC00048676F31219E,
            0xBFFFA2E8BA2E8BA3,
            0xBFFEB50295FAD40A,
            0xBFFDC71C71C71C72,
            0xBFFCD9364D9364D9,
            0xBFFBEB50295FAD40,
            0xBFFAFD6A052BF5A8,
            0xBFFA0F83E0F83E10,
            0xBFF9219DBCC48677,
            0xBFF833B79890CEDE,
            0xBFF745D1745D1746,
            0xBFF657EB50295FAD,
            0xBFF56A052BF5A815,
            0xBFF47C1F07C1F07C,
            0xBFF38E38E38E38E4,
            0xBFF2A052BF5A814B,
            0xBFF1B26C9B26C9B2,
            0xBFF0C48676F3121A,
            0xBFEFAD40A57EB502,
            0xBFEDD1745D1745D2,
            0xBFEBF5A814AFD6A0,
            0xBFEA19DBCC486770,
            0xBFE83E0F83E0F83E,
            0xBFE662433B79890E,
            0xBFE48676F31219DC,
            0xBFE2AAAAAAAAAAAA,
            0xBFE0CEDE62433B7A,
            0xBFDDE62433B79890,
            0xBFDA2E8BA2E8BA30,
            0xBFD676F31219DBD0,
            0xBFD2BF5A814AFD68,
            0xBFCE0F83E0F83E10,
            0xBFC6A052BF5A8150,
            0xBFBE62433B798900,
            0xBFAF07C1F07C1F00,
            0xBF64AFD6A052C000,
            0x3FAC71C71C71C700,
            0x3FBD1745D1745D20,
            0x3FC5FAD40A57EB50,
            0x3FCD6A052BF5A810,
            0x3FD26C9B26C9B270,
            0x3FD62433B79890D0,
            0x3FD9DBCC48676F30,
            0x3FDD9364D9364D90,
            0x3FE0A57EB50295FC,
            0x3FE2814AFD6A052C,
            0x3FE45D1745D1745C,
            0x3FE638E38E38E38C,
            0x3FE814AFD6A052C0,
            0x3FE9F07C1F07C1F0,
            0x3FEBCC48676F3120,
            0x3FEDA814AFD6A054,
            0x3FEF83E0F83E0F84,
            0x3FF0AFD6A052BF5A,
            0x3FF19DBCC48676F2,
            0x3FF28BA2E8BA2E8C,
            0x3FF379890CEDE624,
            0x3FF4676F31219DBC,
            0x3FF5555555555556,
            0x3FF6433B79890CEE,
            0x3FF731219DBCC486,
            0x3FF81F07C1F07C20,
            0x3FF90CEDE62433B8,
            0x3FF9FAD40A57EB50,
            0x3FFAE8BA2E8BA2E8,
            0x3FFBD6A052BF5A80,
            0x3FFCC48676F31218,
            0x3FFDB26C9B26C9B4,
            0x3FFEA052BF5A814C,
            0x3FFF8E38E38E38E4,
            0x40003E0F83E0F83E,
            0x4000B50295FAD40A,
            0x40012BF5A814AFD6,
            0x4001A2E8BA2E8BA2,
            0x400219DBCC486770,
            0x400290CEDE62433C,
            0x400307C1F07C1F08,
            0x40037EB50295FAD4,
            0x4003F5A814AFD6A0,
            0x40046C9B26C9B26C,
            0x4004E38E38E38E38,
            0x40055A814AFD6A06,
            0x4005D1745D1745D2,
            0x400648676F31219E,
            0x4006BF5A814AFD6A,
            0x4007364D9364D936,
            0x4007AD40A57EB502,
            0x40082433B79890CE,
            0x40089B26C9B26C9C,
            0x40091219DBCC4868,
            0x4009890CEDE62434,
            0x400A000000000000,
        ]),
        shape: &[100usize],
        axis: None,
        output: Values::F(&[
            0xBFEFAD40A57EB502,
            0x4003F5A814AFD6A0,
            0x400307C1F07C1F08,
            0x3FE814AFD6A052C0,
            0x3FF5555555555556,
            0xBFC6A052BF5A8150,
            0x40055A814AFD6A06,
            0x4001A2E8BA2E8BA2,
            0x400A000000000000,
            0xBFF657EB50295FAD,
            0x40091219DBCC4868,
            0x400648676F31219E,
            0x40089B26C9B26C9C,
            0xBFAF07C1F07C1F00,
            0xBFFA0F83E0F83E10,
            0x4006BF5A814AFD6A,
            0xBFF38E38E38E38E4,
            0x3FAC71C71C71C700,
            0xBFF1B26C9B26C9B2,
            0xBFCE0F83E0F83E10,
            0x3FF9FAD40A57EB50,
            0x3FFDB26C9B26C9B4,
            0x3FEDA814AFD6A054,
            0xBFF47C1F07C1F07C,
            0x3FF6433B79890CEE,
            0xBFE2AAAAAAAAAAAA,
            0x3FF0AFD6A052BF5A,
            0xBFE48676F31219DC,
            0x4004E38E38E38E38,
            0xBFFEB50295FAD40A,
            0x3FD9DBCC48676F30,
            0xBFE0CEDE62433B7A,
            0xBFF745D1745D1746,
            0x4007AD40A57EB502,
            0xBFF0C48676F3121A,
            0x3FF81F07C1F07C20,
            0x3FFCC48676F31218,
            0xBFBE62433B798900,
            0x3FFEA052BF5A814C,
            0x3FE9F07C1F07C1F0,
            0x40003E0F83E0F83E,
            0xC001AD40A57EB503,
            0x3FF4676F31219DBC,
            0xBFE83E0F83E0F83E,
            0xBFFCD9364D9364D9,
            0xBFDDE62433B79890,
            0x4005D1745D1745D2,
            0x3FD62433B79890D0,
            0x40037EB50295FAD4,
            0xBF64AFD6A052C000,
            0x3FC5FAD40A57EB50,
            0x4000B50295FAD40A,
            0xBFFFA2E8BA2E8BA3,
            0x3FE2814AFD6A052C,
            0xBFF56A052BF5A815,
            0x3FDD9364D9364D90,
            0xBFFBEB50295FAD40,
            0x4007364D9364D936,
            0x3FF731219DBCC486,
            0x3FF28BA2E8BA2E8C,
            0x3FFBD6A052BF5A80,
            0xBFEA19DBCC486770,
            0xBFF9219DBCC48677,
            0xBFEBF5A814AFD6A0,
            0x3FE638E38E38E38C,
            0x3FCD6A052BF5A810,
            0xBFD2BF5A814AFD68,
            0xBFDA2E8BA2E8BA30,
            0x40012BF5A814AFD6,
            0xBFF2A052BF5A814B,
            0x4009890CEDE62434,
            0x3FF379890CEDE624,
            0x3FF19DBCC48676F2,
            0xC004000000000000,
            0xBFD676F31219DBD0,
            0xBFFDC71C71C71C72,
            0x3FFAE8BA2E8BA2E8,
            0x40046C9B26C9B26C,
            0x3FBD1745D1745D20,
            0xBFF833B79890CEDE,
            0x400290CEDE62433C,
            0xC0029B26C9B26C9B,
            0xC00048676F31219E,
            0x3FFF8E38E38E38E4,
            0xC0031219DBCC4867,
            0x3FD26C9B26C9B270,
            0x3FE45D1745D1745C,
            0x3FEF83E0F83E0F84,
            0xC001364D9364D936,
            0xBFEDD1745D1745D2,
            0x40082433B79890CE,
            0xC000BF5A814AFD6A,
            0xBFE662433B79890E,
            0x3FF90CEDE62433B8,
            0xC0022433B79890CF,
            0x400219DBCC486770,
            0xBFFAFD6A052BF5A8,
            0x3FE0A57EB50295FC,
            0xC003890CEDE62434,
            0x3FEBCC48676F3120,
        ]),
        has: true,
        uint: 0x73BEE7A3,
    },
    ArrayPermCase {
        label: "seed0_int64_shape3x4_axisNone",
        seed: 0,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: None,
        output: Values::I(&[
            9i64, 2i64, 7i64, 4i64, 5i64, 11i64, 0i64, 3i64, 6i64, 10i64, 8i64, 1i64,
        ]),
        has: false,
        uint: 0xEF60E807,
    },
    ArrayPermCase {
        label: "seed0_int64_shape3x4_axis0",
        seed: 0,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(0isize),
        output: Values::I(&[
            8i64, 9i64, 10i64, 7i64, 0i64, 5i64, 2i64, 11i64, 4i64, 1i64, 6i64, 3i64,
        ]),
        has: true,
        uint: 0xE9AA5979,
    },
    ArrayPermCase {
        label: "seed0_int64_shape3x4_axis1",
        seed: 0,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(1isize),
        output: Values::I(&[
            2i64, 0i64, 1i64, 3i64, 7i64, 6i64, 5i64, 4i64, 9i64, 11i64, 8i64, 10i64,
        ]),
        has: true,
        uint: 0xE9AA5979,
    },
    ArrayPermCase {
        label: "seed0_int64_shape3x4_axis-1",
        seed: 0,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(-1isize),
        output: Values::I(&[
            2i64, 0i64, 1i64, 3i64, 7i64, 6i64, 5i64, 4i64, 9i64, 11i64, 8i64, 10i64,
        ]),
        has: true,
        uint: 0xE9AA5979,
    },
    ArrayPermCase {
        label: "seed1_int64_shape3x4_axisNone",
        seed: 1,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: None,
        output: Values::I(&[
            8i64, 11i64, 4i64, 7i64, 5i64, 0i64, 1i64, 9i64, 2i64, 10i64, 6i64, 3i64,
        ]),
        has: false,
        uint: 0xD3E45133,
    },
    ArrayPermCase {
        label: "seed1_int64_shape3x4_axis0",
        seed: 1,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(0isize),
        output: Values::I(&[
            0i64, 9i64, 6i64, 11i64, 4i64, 1i64, 2i64, 3i64, 8i64, 5i64, 10i64, 7i64,
        ]),
        has: false,
        uint: 0x4FD42FA0,
    },
    ArrayPermCase {
        label: "seed1_int64_shape3x4_axis1",
        seed: 1,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(1isize),
        output: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 7i64, 4i64, 6i64, 5i64, 11i64, 8i64, 9i64, 10i64,
        ]),
        has: false,
        uint: 0x4FD42FA0,
    },
    ArrayPermCase {
        label: "seed1_int64_shape3x4_axis-1",
        seed: 1,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(-1isize),
        output: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 7i64, 4i64, 6i64, 5i64, 11i64, 8i64, 9i64, 10i64,
        ]),
        has: false,
        uint: 0x4FD42FA0,
    },
    ArrayPermCase {
        label: "seed42_int64_shape3x4_axisNone",
        seed: 42,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: None,
        output: Values::I(&[
            0i64, 7i64, 6i64, 9i64, 11i64, 3i64, 5i64, 2i64, 4i64, 10i64, 1i64, 8i64,
        ]),
        has: false,
        uint: 0xC2DA0D2F,
    },
    ArrayPermCase {
        label: "seed42_int64_shape3x4_axis0",
        seed: 42,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(0isize),
        output: Values::I(&[
            8i64, 1i64, 6i64, 11i64, 4i64, 9i64, 10i64, 3i64, 0i64, 5i64, 2i64, 7i64,
        ]),
        has: false,
        uint: 0xB286B60E,
    },
    ArrayPermCase {
        label: "seed42_int64_shape3x4_axis1",
        seed: 42,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(1isize),
        output: Values::I(&[
            3i64, 2i64, 1i64, 0i64, 7i64, 6i64, 4i64, 5i64, 8i64, 11i64, 10i64, 9i64,
        ]),
        has: true,
        uint: 0x181C01B5,
    },
    ArrayPermCase {
        label: "seed42_int64_shape3x4_axis-1",
        seed: 42,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(-1isize),
        output: Values::I(&[
            3i64, 2i64, 1i64, 0i64, 7i64, 6i64, 4i64, 5i64, 8i64, 11i64, 10i64, 9i64,
        ]),
        has: true,
        uint: 0x181C01B5,
    },
    ArrayPermCase {
        label: "seed1234_int64_shape3x4_axisNone",
        seed: 1234,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: None,
        output: Values::I(&[
            0i64, 9i64, 11i64, 5i64, 6i64, 2i64, 8i64, 4i64, 7i64, 1i64, 3i64, 10i64,
        ]),
        has: false,
        uint: 0x1E3B3A1F,
    },
    ArrayPermCase {
        label: "seed1234_int64_shape3x4_axis0",
        seed: 1234,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(0isize),
        output: Values::I(&[
            0i64, 1i64, 6i64, 7i64, 4i64, 9i64, 10i64, 3i64, 8i64, 5i64, 2i64, 11i64,
        ]),
        has: false,
        uint: 0x42FE4652,
    },
    ArrayPermCase {
        label: "seed1234_int64_shape3x4_axis1",
        seed: 1234,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(1isize),
        output: Values::I(&[
            0i64, 3i64, 1i64, 2i64, 5i64, 6i64, 7i64, 4i64, 9i64, 11i64, 8i64, 10i64,
        ]),
        has: false,
        uint: 0x51B05846,
    },
    ArrayPermCase {
        label: "seed1234_int64_shape3x4_axis-1",
        seed: 1234,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(-1isize),
        output: Values::I(&[
            0i64, 3i64, 1i64, 2i64, 5i64, 6i64, 7i64, 4i64, 9i64, 11i64, 8i64, 10i64,
        ]),
        has: false,
        uint: 0x51B05846,
    },
    ArrayPermCase {
        label: "seed0_float64_shape3x4_axisNone",
        seed: 0,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        shape: &[3usize, 4usize],
        axis: None,
        output: Values::F(&[
            0x4018000000000000,
            0xBFF0000000000000,
            0x4010000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4020000000000000,
            0xC008000000000000,
            0x0000000000000000,
            0x4008000000000000,
            0x401C000000000000,
            0x4014000000000000,
            0xC000000000000000,
        ]),
        has: false,
        uint: 0xEF60E807,
    },
    ArrayPermCase {
        label: "seed0_float64_shape3x4_axis0",
        seed: 0,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(0isize),
        output: Values::F(&[
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4010000000000000,
            0xC008000000000000,
            0x4000000000000000,
            0xBFF0000000000000,
            0x4020000000000000,
            0x3FF0000000000000,
            0xC000000000000000,
            0x4008000000000000,
            0x0000000000000000,
        ]),
        has: true,
        uint: 0xE9AA5979,
    },
    ArrayPermCase {
        label: "seed0_float64_shape3x4_axis1",
        seed: 0,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(1isize),
        output: Values::F(&[
            0xBFF0000000000000,
            0xC008000000000000,
            0xC000000000000000,
            0x0000000000000000,
            0x4010000000000000,
            0x4008000000000000,
            0x4000000000000000,
            0x3FF0000000000000,
            0x4018000000000000,
            0x4020000000000000,
            0x4014000000000000,
            0x401C000000000000,
        ]),
        has: true,
        uint: 0xE9AA5979,
    },
    ArrayPermCase {
        label: "seed0_float64_shape3x4_axis-1",
        seed: 0,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(-1isize),
        output: Values::F(&[
            0xBFF0000000000000,
            0xC008000000000000,
            0xC000000000000000,
            0x0000000000000000,
            0x4010000000000000,
            0x4008000000000000,
            0x4000000000000000,
            0x3FF0000000000000,
            0x4018000000000000,
            0x4020000000000000,
            0x4014000000000000,
            0x401C000000000000,
        ]),
        has: true,
        uint: 0xE9AA5979,
    },
    ArrayPermCase {
        label: "seed42_float64_shape3x4_axisNone",
        seed: 42,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        shape: &[3usize, 4usize],
        axis: None,
        output: Values::F(&[
            0xC008000000000000,
            0x4010000000000000,
            0x4008000000000000,
            0x4018000000000000,
            0x4020000000000000,
            0x0000000000000000,
            0x4000000000000000,
            0xBFF0000000000000,
            0x3FF0000000000000,
            0x401C000000000000,
            0xC000000000000000,
            0x4014000000000000,
        ]),
        has: false,
        uint: 0xC2DA0D2F,
    },
    ArrayPermCase {
        label: "seed42_float64_shape3x4_axis0",
        seed: 42,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(0isize),
        output: Values::F(&[
            0x4014000000000000,
            0xC000000000000000,
            0x4008000000000000,
            0x4020000000000000,
            0x3FF0000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x0000000000000000,
            0xC008000000000000,
            0x4000000000000000,
            0xBFF0000000000000,
            0x4010000000000000,
        ]),
        has: false,
        uint: 0xB286B60E,
    },
    ArrayPermCase {
        label: "seed42_float64_shape3x4_axis1",
        seed: 42,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(1isize),
        output: Values::F(&[
            0x0000000000000000,
            0xBFF0000000000000,
            0xC000000000000000,
            0xC008000000000000,
            0x4010000000000000,
            0x4008000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4014000000000000,
            0x4020000000000000,
            0x401C000000000000,
            0x4018000000000000,
        ]),
        has: true,
        uint: 0x181C01B5,
    },
    ArrayPermCase {
        label: "seed42_float64_shape3x4_axis-1",
        seed: 42,
        input: Values::F(&[
            0xC008000000000000,
            0xC000000000000000,
            0xBFF0000000000000,
            0x0000000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x4010000000000000,
            0x4014000000000000,
            0x4018000000000000,
            0x401C000000000000,
            0x4020000000000000,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(-1isize),
        output: Values::F(&[
            0x0000000000000000,
            0xBFF0000000000000,
            0xC000000000000000,
            0xC008000000000000,
            0x4010000000000000,
            0x4008000000000000,
            0x3FF0000000000000,
            0x4000000000000000,
            0x4014000000000000,
            0x4020000000000000,
            0x401C000000000000,
            0x4018000000000000,
        ]),
        has: true,
        uint: 0x181C01B5,
    },
    ArrayPermCase {
        label: "seed0_int64_shape3x4_axisNone_out",
        seed: 0,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: None,
        output: Values::I(&[
            9i64, 2i64, 7i64, 4i64, 5i64, 11i64, 0i64, 3i64, 6i64, 10i64, 8i64, 1i64,
        ]),
        has: false,
        uint: 0xEF60E807,
    },
    ArrayPermCase {
        label: "seed0_int64_shape3x4_axis0_out",
        seed: 0,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(0isize),
        output: Values::I(&[
            8i64, 9i64, 10i64, 7i64, 0i64, 5i64, 2i64, 11i64, 4i64, 1i64, 6i64, 3i64,
        ]),
        has: true,
        uint: 0xE9AA5979,
    },
    ArrayPermCase {
        label: "seed0_int64_shape3x4_axis1_out",
        seed: 0,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(1isize),
        output: Values::I(&[
            2i64, 0i64, 1i64, 3i64, 7i64, 6i64, 5i64, 4i64, 9i64, 11i64, 8i64, 10i64,
        ]),
        has: true,
        uint: 0xE9AA5979,
    },
    ArrayPermCase {
        label: "seed1_int64_shape3x4_axisNone_out",
        seed: 1,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: None,
        output: Values::I(&[
            8i64, 11i64, 4i64, 7i64, 5i64, 0i64, 1i64, 9i64, 2i64, 10i64, 6i64, 3i64,
        ]),
        has: false,
        uint: 0xD3E45133,
    },
    ArrayPermCase {
        label: "seed1_int64_shape3x4_axis0_out",
        seed: 1,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(0isize),
        output: Values::I(&[
            0i64, 9i64, 6i64, 11i64, 4i64, 1i64, 2i64, 3i64, 8i64, 5i64, 10i64, 7i64,
        ]),
        has: false,
        uint: 0x4FD42FA0,
    },
    ArrayPermCase {
        label: "seed1_int64_shape3x4_axis1_out",
        seed: 1,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(1isize),
        output: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 7i64, 4i64, 6i64, 5i64, 11i64, 8i64, 9i64, 10i64,
        ]),
        has: false,
        uint: 0x4FD42FA0,
    },
    ArrayPermCase {
        label: "seed42_int64_shape3x4_axisNone_out",
        seed: 42,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: None,
        output: Values::I(&[
            0i64, 7i64, 6i64, 9i64, 11i64, 3i64, 5i64, 2i64, 4i64, 10i64, 1i64, 8i64,
        ]),
        has: false,
        uint: 0xC2DA0D2F,
    },
    ArrayPermCase {
        label: "seed42_int64_shape3x4_axis0_out",
        seed: 42,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(0isize),
        output: Values::I(&[
            8i64, 1i64, 6i64, 11i64, 4i64, 9i64, 10i64, 3i64, 0i64, 5i64, 2i64, 7i64,
        ]),
        has: false,
        uint: 0xB286B60E,
    },
    ArrayPermCase {
        label: "seed42_int64_shape3x4_axis1_out",
        seed: 42,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(1isize),
        output: Values::I(&[
            3i64, 2i64, 1i64, 0i64, 7i64, 6i64, 4i64, 5i64, 8i64, 11i64, 10i64, 9i64,
        ]),
        has: true,
        uint: 0x181C01B5,
    },
    ArrayPermCase {
        label: "seed1234_int64_shape3x4_axisNone_out",
        seed: 1234,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: None,
        output: Values::I(&[
            0i64, 9i64, 11i64, 5i64, 6i64, 2i64, 8i64, 4i64, 7i64, 1i64, 3i64, 10i64,
        ]),
        has: false,
        uint: 0x1E3B3A1F,
    },
    ArrayPermCase {
        label: "seed1234_int64_shape3x4_axis0_out",
        seed: 1234,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(0isize),
        output: Values::I(&[
            0i64, 1i64, 6i64, 7i64, 4i64, 9i64, 10i64, 3i64, 8i64, 5i64, 2i64, 11i64,
        ]),
        has: false,
        uint: 0x42FE4652,
    },
    ArrayPermCase {
        label: "seed1234_int64_shape3x4_axis1_out",
        seed: 1234,
        input: Values::I(&[
            0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
        ]),
        shape: &[3usize, 4usize],
        axis: Some(1isize),
        output: Values::I(&[
            0i64, 3i64, 1i64, 2i64, 5i64, 6i64, 7i64, 4i64, 9i64, 11i64, 8i64, 10i64,
        ]),
        has: false,
        uint: 0x51B05846,
    },
];

#[test]
fn sampling_choice_scalar_vectors() {
    for c in SCALAR_CHOICE_CASES {
        run_scalar_choice(c);
    }
}

#[test]
fn sampling_choice_array_1d_vectors() {
    for c in ARRAY1_CHOICE_CASES {
        run_array_choice(c, false);
    }
}

#[test]
fn sampling_choice_array_axis_vectors() {
    for c in AXIS_CHOICE_CASES {
        run_array_choice(c, true);
    }
}

#[test]
fn sampling_permutation_range_vectors() {
    for c in PERM_RANGE_CASES {
        let mut g = Generator::from_seed_u64(c.seed);
        let mut out = vec![0usize; c.expected.len()];
        g.permutation_range(c.n, &mut out).unwrap();
        assert_eq!(out, c.expected, "{}", c.label);
        assert_cache(&g, c.has, c.uint, c.label);
    }
}

#[test]
fn sampling_permutation_array_vectors() {
    for c in PERM_ARRAY_CASES {
        let mut g = Generator::from_seed_u64(c.seed);
        match (c.input, c.output) {
            (Values::I(inp), Values::I(exp)) => {
                let mut out = vec![0i64; exp.len()];
                g.permutation(inp, &mut out).unwrap();
                assert_eq!(out, exp, "{}", c.label);
            }
            (Values::F(inp), Values::F(exp)) => {
                let input = f64s(inp);
                let mut out = vec![0.0f64; exp.len()];
                g.permutation(&input, &mut out).unwrap();
                assert_eq!(bits_of(&out), exp, "{}", c.label);
            }
            _ => panic!("{}: dtype mismatch", c.label),
        }
        assert_cache(&g, c.has, c.uint, c.label);
    }
}

#[test]
fn sampling_permutation_array_2d_vectors() {
    for c in PERM_ARRAY_2D_CASES {
        let mut g = Generator::from_seed_u64(c.seed);
        match (c.input, c.output) {
            (Values::I(inp), Values::I(exp)) => {
                let mut out = vec![0i64; exp.len()];
                g.permutation_axis(inp, c.shape, c.axis.unwrap(), &mut out)
                    .unwrap();
                assert_eq!(out, exp, "{}", c.label);
            }
            (Values::F(inp), Values::F(exp)) => {
                let input = f64s(inp);
                let mut out = vec![0.0f64; exp.len()];
                g.permutation_axis(&input, c.shape, c.axis.unwrap(), &mut out)
                    .unwrap();
                assert_eq!(bits_of(&out), exp, "{}", c.label);
            }
            _ => panic!("{}: dtype mismatch", c.label),
        }
        assert_cache(&g, c.has, c.uint, c.label);
    }
}

#[test]
fn sampling_shuffle_array_vectors() {
    for c in SHUFFLE_CASES {
        let mut g = Generator::from_seed_u64(c.seed);
        match (c.input, c.output) {
            (Values::I(inp), Values::I(exp)) => {
                let mut out = inp.to_vec();
                if c.shape.len() == 1 {
                    g.shuffle(&mut out);
                } else {
                    g.shuffle_axis(&mut out, c.shape, c.axis.unwrap()).unwrap();
                }
                assert_eq!(out, exp, "{}", c.label);
            }
            (Values::F(inp), Values::F(exp)) => {
                let mut out = f64s(inp);
                if c.shape.len() == 1 {
                    g.shuffle(&mut out);
                } else {
                    g.shuffle_axis(&mut out, c.shape, c.axis.unwrap()).unwrap();
                }
                assert_eq!(bits_of(&out), exp, "{}", c.label);
            }
            _ => panic!("{}: dtype mismatch", c.label),
        }
        assert_cache(&g, c.has, c.uint, c.label);
    }
}

#[test]
fn sampling_permuted_vectors() {
    for c in PERMUTED_CASES {
        let mut g = Generator::from_seed_u64(c.seed);
        match (c.input, c.output) {
            (Values::I(inp), Values::I(exp)) => {
                let input = inp.to_vec();
                let mut out = vec![0i64; exp.len()];
                g.permuted(&input, c.shape, c.axis, &mut out).unwrap();
                assert_eq!(out, exp, "{}", c.label);
                assert_eq!(input, inp, "{}: input unchanged", c.label);
            }
            (Values::F(inp), Values::F(exp)) => {
                let input = f64s(inp);
                let mut out = vec![0.0f64; exp.len()];
                g.permuted(&input, c.shape, c.axis, &mut out).unwrap();
                assert_eq!(bits_of(&out), exp, "{}", c.label);
                assert_eq!(bits_of(&input), inp, "{}: input unchanged", c.label);
            }
            _ => panic!("{}: dtype mismatch", c.label),
        }
        assert_cache(&g, c.has, c.uint, c.label);
    }
}

#[test]
fn sampling_mixed_sequential_vectors() {
    {
        let mut g = Generator::from_seed_u64(0);

        {
            let mut out = vec![0usize; 3];
            let mut idx = vec![0usize; 3];
            let mut cdf = vec![0.0f64; 5];
            let mut tail = vec![0usize; 5];
            let p_vals: Option<Vec<f64>> = None;
            let opts = ChoiceOptions {
                replace: true,
                shuffle: true,
                probabilities: p_vals.as_deref(),
                precision: ProbabilityPrecision::Float64,
            };
            g.choice_range(
                5i128,
                &[3i64],
                opts,
                &mut out,
                ChoiceScratch::new(&mut idx, &mut cdf, &mut tail),
            )
            .unwrap();
            assert_eq!(
                out,
                vec![4usize, 3usize, 2usize],
                "choice_pop5_size3_replace"
            );
            assert_cache(&g, true, 0x4510BDF8, "choice_pop5_size3_replace");
        }
        {
            let mut out = vec![0usize; 3];
            let mut idx = vec![0usize; 3];
            let mut cdf = vec![0.0f64; 5];
            let mut tail = vec![0usize; 5];
            let p_vals: Option<Vec<f64>> = None;
            let opts = ChoiceOptions {
                replace: false,
                shuffle: true,
                probabilities: p_vals.as_deref(),
                precision: ProbabilityPrecision::Float64,
            };
            g.choice_range(
                5i128,
                &[3i64],
                opts,
                &mut out,
                ChoiceScratch::new(&mut idx, &mut cdf, &mut tail),
            )
            .unwrap();
            assert_eq!(
                out,
                vec![1usize, 4usize, 0usize],
                "choice_pop5_size3_no_replace_shuffle"
            );
            assert_cache(
                &g,
                false,
                0x043B27B6,
                "choice_pop5_size3_no_replace_shuffle",
            );
        }
        {
            let mut out = vec![0usize; 2];
            let mut idx = vec![0usize; 2];
            let mut cdf = vec![0.0f64; 5];
            let mut tail = vec![0usize; 5];
            let p_vals: Option<Vec<f64>> = Some(f64s(&[
                0x3FA999999999999A,
                0x3FA999999999999A,
                0x3FB999999999999A,
                0x3FB999999999999A,
                0x3FE6666666666666,
            ]));
            let opts = ChoiceOptions {
                replace: false,
                shuffle: true,
                probabilities: p_vals.as_deref(),
                precision: ProbabilityPrecision::Float64,
            };
            g.choice_range(
                5i128,
                &[2i64],
                opts,
                &mut out,
                ChoiceScratch::new(&mut idx, &mut cdf, &mut tail),
            )
            .unwrap();
            assert_eq!(
                out,
                vec![4usize, 2usize],
                "choice_pop5_size2_weighted_no_replace"
            );
            assert_cache(
                &g,
                false,
                0x043B27B6,
                "choice_pop5_size2_weighted_no_replace",
            );
        }
        {
            let inp = Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64]);
            let exp = Values::I(&[2i64, 1i64, 3i64, 6i64, 0i64, 8i64, 4i64, 9i64, 7i64, 5i64]);
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    g.shuffle(&mut v);
                    assert_eq!(v, e, "shuffle_len10_int64");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    g.shuffle(&mut v);
                    assert_eq!(bits_of(&v), e, "shuffle_len10_int64");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, false, 0xDB7ED8BF, "shuffle_len10_int64");
        }
        {
            let inp = &[3i64, 4i64, 5i64];
            let mut out = vec![0i64; 3];
            g.permutation(inp, &mut out).unwrap();
            assert_eq!(out, vec![3i64, 5i64, 4i64], "permutation_array_int64_len3");
            assert_cache(&g, false, 0xBACAB307, "permutation_array_int64_len3");
        }
        {
            let inp = Values::F(&[
                0x0000000000000000,
                0x3FF0000000000000,
                0x4000000000000000,
                0x4008000000000000,
                0x4010000000000000,
                0x4014000000000000,
                0x4018000000000000,
                0x401C000000000000,
                0x4020000000000000,
                0x4022000000000000,
                0x4024000000000000,
                0x4026000000000000,
            ]);
            let exp = Values::F(&[
                0x4008000000000000,
                0x0000000000000000,
                0x3FF0000000000000,
                0x4000000000000000,
                0x4010000000000000,
                0x4014000000000000,
                0x401C000000000000,
                0x4018000000000000,
                0x4024000000000000,
                0x4022000000000000,
                0x4026000000000000,
                0x4020000000000000,
            ]);
            let shape: &[usize] = &[3usize, 4usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut out = vec![0i64; e.len()];
                    g.permuted(i, shape, Some(1isize), &mut out).unwrap();
                    assert_eq!(out, e, "permuted_shape3x4_float64_axis1");
                }
                (Values::F(i), Values::F(e)) => {
                    let v = f64s(i);
                    let mut out = vec![0.0f64; e.len()];
                    g.permuted(&v, shape, Some(1isize), &mut out).unwrap();
                    assert_eq!(bits_of(&out), e, "permuted_shape3x4_float64_axis1");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, true, 0x6C353ACF, "permuted_shape3x4_float64_axis1");
        }
    }

    {
        let mut g = Generator::from_seed_u64(1);

        {
            let mut out = vec![0usize; 3];
            let mut idx = vec![0usize; 3];
            let mut cdf = vec![0.0f64; 5];
            let mut tail = vec![0usize; 5];
            let p_vals: Option<Vec<f64>> = None;
            let opts = ChoiceOptions {
                replace: true,
                shuffle: true,
                probabilities: p_vals.as_deref(),
                precision: ProbabilityPrecision::Float64,
            };
            g.choice_range(
                5i128,
                &[3i64],
                opts,
                &mut out,
                ChoiceScratch::new(&mut idx, &mut cdf, &mut tail),
            )
            .unwrap();
            assert_eq!(
                out,
                vec![2usize, 2usize, 3usize],
                "choice_pop5_size3_replace"
            );
            assert_cache(&g, true, 0xF35196BB, "choice_pop5_size3_replace");
        }
        {
            let mut out = vec![0usize; 3];
            let mut idx = vec![0usize; 3];
            let mut cdf = vec![0.0f64; 5];
            let mut tail = vec![0usize; 5];
            let p_vals: Option<Vec<f64>> = None;
            let opts = ChoiceOptions {
                replace: false,
                shuffle: true,
                probabilities: p_vals.as_deref(),
                precision: ProbabilityPrecision::Float64,
            };
            g.choice_range(
                5i128,
                &[3i64],
                opts,
                &mut out,
                ChoiceScratch::new(&mut idx, &mut cdf, &mut tail),
            )
            .unwrap();
            assert_eq!(
                out,
                vec![2usize, 0usize, 4usize],
                "choice_pop5_size3_no_replace_shuffle"
            );
            assert_cache(
                &g,
                false,
                0xF2DAB0AE,
                "choice_pop5_size3_no_replace_shuffle",
            );
        }
        {
            let mut out = vec![0usize; 2];
            let mut idx = vec![0usize; 2];
            let mut cdf = vec![0.0f64; 5];
            let mut tail = vec![0usize; 5];
            let p_vals: Option<Vec<f64>> = Some(f64s(&[
                0x3FA999999999999A,
                0x3FA999999999999A,
                0x3FB999999999999A,
                0x3FB999999999999A,
                0x3FE6666666666666,
            ]));
            let opts = ChoiceOptions {
                replace: false,
                shuffle: true,
                probabilities: p_vals.as_deref(),
                precision: ProbabilityPrecision::Float64,
            };
            g.choice_range(
                5i128,
                &[2i64],
                opts,
                &mut out,
                ChoiceScratch::new(&mut idx, &mut cdf, &mut tail),
            )
            .unwrap();
            assert_eq!(
                out,
                vec![4usize, 3usize],
                "choice_pop5_size2_weighted_no_replace"
            );
            assert_cache(
                &g,
                false,
                0xF2DAB0AE,
                "choice_pop5_size2_weighted_no_replace",
            );
        }
        {
            let inp = Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64]);
            let exp = Values::I(&[1i64, 3i64, 6i64, 0i64, 7i64, 4i64, 5i64, 8i64, 9i64, 2i64]);
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    g.shuffle(&mut v);
                    assert_eq!(v, e, "shuffle_len10_int64");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    g.shuffle(&mut v);
                    assert_eq!(bits_of(&v), e, "shuffle_len10_int64");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, true, 0xC9D676A8, "shuffle_len10_int64");
        }
        {
            let inp = &[3i64, 4i64, 5i64];
            let mut out = vec![0i64; 3];
            g.permutation(inp, &mut out).unwrap();
            assert_eq!(out, vec![5i64, 4i64, 3i64], "permutation_array_int64_len3");
            assert_cache(&g, true, 0x4D9E2D24, "permutation_array_int64_len3");
        }
        {
            let inp = Values::F(&[
                0x0000000000000000,
                0x3FF0000000000000,
                0x4000000000000000,
                0x4008000000000000,
                0x4010000000000000,
                0x4014000000000000,
                0x4018000000000000,
                0x401C000000000000,
                0x4020000000000000,
                0x4022000000000000,
                0x4024000000000000,
                0x4026000000000000,
            ]);
            let exp = Values::F(&[
                0x3FF0000000000000,
                0x4008000000000000,
                0x4000000000000000,
                0x0000000000000000,
                0x4010000000000000,
                0x4018000000000000,
                0x4014000000000000,
                0x401C000000000000,
                0x4024000000000000,
                0x4020000000000000,
                0x4026000000000000,
                0x4022000000000000,
            ]);
            let shape: &[usize] = &[3usize, 4usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut out = vec![0i64; e.len()];
                    g.permuted(i, shape, Some(1isize), &mut out).unwrap();
                    assert_eq!(out, e, "permuted_shape3x4_float64_axis1");
                }
                (Values::F(i), Values::F(e)) => {
                    let v = f64s(i);
                    let mut out = vec![0.0f64; e.len()];
                    g.permuted(&v, shape, Some(1isize), &mut out).unwrap();
                    assert_eq!(bits_of(&out), e, "permuted_shape3x4_float64_axis1");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, false, 0x3415A484, "permuted_shape3x4_float64_axis1");
        }
    }

    {
        let mut g = Generator::from_seed_u64(42);

        {
            let mut out = vec![0usize; 3];
            let mut idx = vec![0usize; 3];
            let mut cdf = vec![0.0f64; 5];
            let mut tail = vec![0usize; 5];
            let p_vals: Option<Vec<f64>> = None;
            let opts = ChoiceOptions {
                replace: true,
                shuffle: true,
                probabilities: p_vals.as_deref(),
                precision: ProbabilityPrecision::Float64,
            };
            g.choice_range(
                5i128,
                &[3i64],
                opts,
                &mut out,
                ChoiceScratch::new(&mut idx, &mut cdf, &mut tail),
            )
            .unwrap();
            assert_eq!(
                out,
                vec![0usize, 3usize, 3usize],
                "choice_pop5_size3_replace"
            );
            assert_cache(&g, true, 0x705A5661, "choice_pop5_size3_replace");
        }
        {
            let mut out = vec![0usize; 3];
            let mut idx = vec![0usize; 3];
            let mut cdf = vec![0.0f64; 5];
            let mut tail = vec![0usize; 5];
            let p_vals: Option<Vec<f64>> = None;
            let opts = ChoiceOptions {
                replace: false,
                shuffle: true,
                probabilities: p_vals.as_deref(),
                precision: ProbabilityPrecision::Float64,
            };
            g.choice_range(
                5i128,
                &[3i64],
                opts,
                &mut out,
                ChoiceScratch::new(&mut idx, &mut cdf, &mut tail),
            )
            .unwrap();
            assert_eq!(
                out,
                vec![4usize, 3usize, 1usize],
                "choice_pop5_size3_no_replace_shuffle"
            );
            assert_cache(
                &g,
                false,
                0xB286B60E,
                "choice_pop5_size3_no_replace_shuffle",
            );
        }
        {
            let mut out = vec![0usize; 2];
            let mut idx = vec![0usize; 2];
            let mut cdf = vec![0.0f64; 5];
            let mut tail = vec![0usize; 5];
            let p_vals: Option<Vec<f64>> = Some(f64s(&[
                0x3FA999999999999A,
                0x3FA999999999999A,
                0x3FB999999999999A,
                0x3FB999999999999A,
                0x3FE6666666666666,
            ]));
            let opts = ChoiceOptions {
                replace: false,
                shuffle: true,
                probabilities: p_vals.as_deref(),
                precision: ProbabilityPrecision::Float64,
            };
            g.choice_range(
                5i128,
                &[2i64],
                opts,
                &mut out,
                ChoiceScratch::new(&mut idx, &mut cdf, &mut tail),
            )
            .unwrap();
            assert_eq!(
                out,
                vec![1usize, 4usize],
                "choice_pop5_size2_weighted_no_replace"
            );
            assert_cache(
                &g,
                false,
                0xB286B60E,
                "choice_pop5_size2_weighted_no_replace",
            );
        }
        {
            let inp = Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64]);
            let exp = Values::I(&[4i64, 8i64, 2i64, 6i64, 5i64, 9i64, 7i64, 3i64, 0i64, 1i64]);
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    g.shuffle(&mut v);
                    assert_eq!(v, e, "shuffle_len10_int64");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    g.shuffle(&mut v);
                    assert_eq!(bits_of(&v), e, "shuffle_len10_int64");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, true, 0xA4D45831, "shuffle_len10_int64");
        }
        {
            let inp = &[3i64, 4i64, 5i64];
            let mut out = vec![0i64; 3];
            g.permutation(inp, &mut out).unwrap();
            assert_eq!(out, vec![5i64, 3i64, 4i64], "permutation_array_int64_len3");
            assert_cache(&g, true, 0xD2A0814D, "permutation_array_int64_len3");
        }
        {
            let inp = Values::F(&[
                0x0000000000000000,
                0x3FF0000000000000,
                0x4000000000000000,
                0x4008000000000000,
                0x4010000000000000,
                0x4014000000000000,
                0x4018000000000000,
                0x401C000000000000,
                0x4020000000000000,
                0x4022000000000000,
                0x4024000000000000,
                0x4026000000000000,
            ]);
            let exp = Values::F(&[
                0x4008000000000000,
                0x0000000000000000,
                0x4000000000000000,
                0x3FF0000000000000,
                0x4010000000000000,
                0x4014000000000000,
                0x401C000000000000,
                0x4018000000000000,
                0x4022000000000000,
                0x4020000000000000,
                0x4024000000000000,
                0x4026000000000000,
            ]);
            let shape: &[usize] = &[3usize, 4usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut out = vec![0i64; e.len()];
                    g.permuted(i, shape, Some(1isize), &mut out).unwrap();
                    assert_eq!(out, e, "permuted_shape3x4_float64_axis1");
                }
                (Values::F(i), Values::F(e)) => {
                    let v = f64s(i);
                    let mut out = vec![0.0f64; e.len()];
                    g.permuted(&v, shape, Some(1isize), &mut out).unwrap();
                    assert_eq!(bits_of(&out), e, "permuted_shape3x4_float64_axis1");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, false, 0xD3DFA2F0, "permuted_shape3x4_float64_axis1");
        }
    }

    {
        let mut g = Generator::from_seed_u64(1234);

        {
            let mut out = vec![0usize; 3];
            let mut idx = vec![0usize; 3];
            let mut cdf = vec![0.0f64; 5];
            let mut tail = vec![0usize; 5];
            let p_vals: Option<Vec<f64>> = None;
            let opts = ChoiceOptions {
                replace: true,
                shuffle: true,
                probabilities: p_vals.as_deref(),
                precision: ProbabilityPrecision::Float64,
            };
            g.choice_range(
                5i128,
                &[3i64],
                opts,
                &mut out,
                ChoiceScratch::new(&mut idx, &mut cdf, &mut tail),
            )
            .unwrap();
            assert_eq!(
                out,
                vec![4usize, 4usize, 4usize],
                "choice_pop5_size3_replace"
            );
            assert_cache(&g, true, 0x615481F7, "choice_pop5_size3_replace");
        }
        {
            let mut out = vec![0usize; 3];
            let mut idx = vec![0usize; 3];
            let mut cdf = vec![0.0f64; 5];
            let mut tail = vec![0usize; 5];
            let p_vals: Option<Vec<f64>> = None;
            let opts = ChoiceOptions {
                replace: false,
                shuffle: true,
                probabilities: p_vals.as_deref(),
                precision: ProbabilityPrecision::Float64,
            };
            g.choice_range(
                5i128,
                &[3i64],
                opts,
                &mut out,
                ChoiceScratch::new(&mut idx, &mut cdf, &mut tail),
            )
            .unwrap();
            assert_eq!(
                out,
                vec![0usize, 4usize, 1usize],
                "choice_pop5_size3_no_replace_shuffle"
            );
            assert_cache(
                &g,
                false,
                0x42FE4652,
                "choice_pop5_size3_no_replace_shuffle",
            );
        }
        {
            let mut out = vec![0usize; 2];
            let mut idx = vec![0usize; 2];
            let mut cdf = vec![0.0f64; 5];
            let mut tail = vec![0usize; 5];
            let p_vals: Option<Vec<f64>> = Some(f64s(&[
                0x3FA999999999999A,
                0x3FA999999999999A,
                0x3FB999999999999A,
                0x3FB999999999999A,
                0x3FE6666666666666,
            ]));
            let opts = ChoiceOptions {
                replace: false,
                shuffle: true,
                probabilities: p_vals.as_deref(),
                precision: ProbabilityPrecision::Float64,
            };
            g.choice_range(
                5i128,
                &[2i64],
                opts,
                &mut out,
                ChoiceScratch::new(&mut idx, &mut cdf, &mut tail),
            )
            .unwrap();
            assert_eq!(
                out,
                vec![4usize, 2usize],
                "choice_pop5_size2_weighted_no_replace"
            );
            assert_cache(
                &g,
                false,
                0x42FE4652,
                "choice_pop5_size2_weighted_no_replace",
            );
        }
        {
            let inp = Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64]);
            let exp = Values::I(&[1i64, 0i64, 8i64, 9i64, 5i64, 4i64, 6i64, 3i64, 2i64, 7i64]);
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    g.shuffle(&mut v);
                    assert_eq!(v, e, "shuffle_len10_int64");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    g.shuffle(&mut v);
                    assert_eq!(bits_of(&v), e, "shuffle_len10_int64");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, true, 0x70E5C6F7, "shuffle_len10_int64");
        }
        {
            let inp = &[3i64, 4i64, 5i64];
            let mut out = vec![0i64; 3];
            g.permutation(inp, &mut out).unwrap();
            assert_eq!(out, vec![3i64, 4i64, 5i64], "permutation_array_int64_len3");
            assert_cache(&g, false, 0x9C207E4D, "permutation_array_int64_len3");
        }
        {
            let inp = Values::F(&[
                0x0000000000000000,
                0x3FF0000000000000,
                0x4000000000000000,
                0x4008000000000000,
                0x4010000000000000,
                0x4014000000000000,
                0x4018000000000000,
                0x401C000000000000,
                0x4020000000000000,
                0x4022000000000000,
                0x4024000000000000,
                0x4026000000000000,
            ]);
            let exp = Values::F(&[
                0x4008000000000000,
                0x4000000000000000,
                0x0000000000000000,
                0x3FF0000000000000,
                0x4010000000000000,
                0x4018000000000000,
                0x4014000000000000,
                0x401C000000000000,
                0x4026000000000000,
                0x4024000000000000,
                0x4020000000000000,
                0x4022000000000000,
            ]);
            let shape: &[usize] = &[3usize, 4usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut out = vec![0i64; e.len()];
                    g.permuted(i, shape, Some(1isize), &mut out).unwrap();
                    assert_eq!(out, e, "permuted_shape3x4_float64_axis1");
                }
                (Values::F(i), Values::F(e)) => {
                    let v = f64s(i);
                    let mut out = vec![0.0f64; e.len()];
                    g.permuted(&v, shape, Some(1isize), &mut out).unwrap();
                    assert_eq!(bits_of(&out), e, "permuted_shape3x4_float64_axis1");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, false, 0xBC5A9DD4, "permuted_shape3x4_float64_axis1");
        }
    }
}

#[test]
fn sampling_shuffle_sequential_vectors() {
    {
        let mut g = Generator::from_seed_u64(0);

        {
            let inp = Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64]);
            let exp = Values::I(&[4i64, 6i64, 2i64, 7i64, 3i64, 5i64, 9i64, 0i64, 8i64, 1i64]);
            let shape: &[usize] = &[10usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(v, e, "len10_int64_axis0");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "len10_int64_axis0");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, false, 0xE9AA5979, "len10_int64_axis0");
        }
        {
            let inp = Values::I(&[0i64, 1i64]);
            let exp = Values::I(&[0i64, 1i64]);
            let shape: &[usize] = &[2usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(v, e, "len2_int64_axis0");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "len2_int64_axis0");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, true, 0x9B4C7B71, "len2_int64_axis0");
        }
        {
            let inp = Values::F(&[
                0xC004000000000000,
                0xBFF1000000000000,
                0x3FD8000000000000,
                0x3FFD000000000000,
                0x400A000000000000,
            ]);
            let exp = Values::F(&[
                0xC004000000000000,
                0x3FD8000000000000,
                0x3FFD000000000000,
                0x400A000000000000,
                0xBFF1000000000000,
            ]);
            let shape: &[usize] = &[5usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(v, e, "len5_float64_axis0");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "len5_float64_axis0");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, false, 0xEF60E807, "len5_float64_axis0");
        }
        {
            let inp = Values::I(&[]);
            let exp = Values::I(&[]);
            let shape: &[usize] = &[0usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(v, e, "len0_int64_axis0");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "len0_int64_axis0");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, false, 0xEF60E807, "len0_int64_axis0");
        }
        {
            let inp = Values::I(&[0i64]);
            let exp = Values::I(&[0i64]);
            let shape: &[usize] = &[1usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(v, e, "len1_int64_axis0");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "len1_int64_axis0");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, false, 0xEF60E807, "len1_int64_axis0");
        }
        {
            let inp = Values::I(&[
                0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
            ]);
            let exp = Values::I(&[
                8i64, 9i64, 10i64, 11i64, 4i64, 5i64, 6i64, 7i64, 0i64, 1i64, 2i64, 3i64,
            ]);
            let shape: &[usize] = &[3usize, 4usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(v, e, "shape3x4_int64_axis0");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "shape3x4_int64_axis0");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, false, 0xD0DBC74D, "shape3x4_int64_axis0");
        }
        {
            let inp = Values::F(&[
                0xC004000000000000,
                0xBFFFA2E8BA2E8BA3,
                0xBFF745D1745D1746,
                0xBFEDD1745D1745D2,
                0xBFDA2E8BA2E8BA30,
                0x3FBD1745D1745D00,
                0x3FE45D1745D1745C,
                0x3FF28BA2E8BA2E8C,
                0x3FFAE8BA2E8BA2E8,
                0x4001A2E8BA2E8BA2,
                0x4005D1745D1745D0,
                0x400A000000000000,
            ]);
            let exp = Values::F(&[
                0xBFFFA2E8BA2E8BA3,
                0xBFF745D1745D1746,
                0xBFEDD1745D1745D2,
                0xC004000000000000,
                0x3FBD1745D1745D00,
                0x3FE45D1745D1745C,
                0x3FF28BA2E8BA2E8C,
                0xBFDA2E8BA2E8BA30,
                0x4001A2E8BA2E8BA2,
                0x4005D1745D1745D0,
                0x400A000000000000,
                0x3FFAE8BA2E8BA2E8,
            ]);
            let shape: &[usize] = &[3usize, 4usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 1isize).unwrap();
                    }
                    assert_eq!(v, e, "shape3x4_float64_axis1");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 1isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "shape3x4_float64_axis1");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, true, 0xDB7ED8BF, "shape3x4_float64_axis1");
        }
        {
            let inp = Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64]);
            let exp = Values::I(&[4i64, 0i64, 6i64, 2i64, 5i64, 1i64, 3i64]);
            let shape: &[usize] = &[7usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(v, e, "len7_int64_axis0");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "len7_int64_axis0");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, true, 0x8A9D33D9, "len7_int64_axis0");
        }
        {
            let inp = Values::I(&[
                0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64, 12i64,
                13i64, 14i64, 15i64, 16i64, 17i64, 18i64, 19i64, 20i64, 21i64, 22i64, 23i64, 24i64,
                25i64, 26i64, 27i64, 28i64, 29i64, 30i64, 31i64, 32i64, 33i64, 34i64, 35i64, 36i64,
                37i64, 38i64, 39i64, 40i64, 41i64, 42i64, 43i64, 44i64, 45i64, 46i64, 47i64, 48i64,
                49i64, 50i64, 51i64, 52i64, 53i64, 54i64, 55i64, 56i64, 57i64, 58i64, 59i64, 60i64,
                61i64, 62i64, 63i64, 64i64, 65i64, 66i64, 67i64, 68i64, 69i64, 70i64, 71i64, 72i64,
                73i64, 74i64, 75i64, 76i64, 77i64, 78i64, 79i64, 80i64, 81i64, 82i64, 83i64, 84i64,
                85i64, 86i64, 87i64, 88i64, 89i64, 90i64, 91i64, 92i64, 93i64, 94i64, 95i64, 96i64,
                97i64, 98i64, 99i64,
            ]);
            let exp = Values::I(&[
                33i64, 53i64, 64i64, 34i64, 29i64, 38i64, 83i64, 78i64, 71i64, 74i64, 99i64, 37i64,
                72i64, 1i64, 13i64, 81i64, 11i64, 43i64, 16i64, 5i64, 77i64, 54i64, 7i64, 31i64,
                95i64, 39i64, 36i64, 85i64, 50i64, 75i64, 14i64, 23i64, 20i64, 92i64, 10i64, 27i64,
                52i64, 88i64, 94i64, 8i64, 93i64, 9i64, 48i64, 22i64, 19i64, 69i64, 46i64, 68i64,
                44i64, 2i64, 4i64, 25i64, 97i64, 98i64, 86i64, 55i64, 17i64, 80i64, 76i64, 3i64,
                66i64, 87i64, 42i64, 15i64, 96i64, 30i64, 35i64, 28i64, 18i64, 6i64, 67i64, 65i64,
                73i64, 24i64, 91i64, 57i64, 21i64, 84i64, 90i64, 82i64, 47i64, 0i64, 60i64, 70i64,
                62i64, 45i64, 63i64, 26i64, 51i64, 49i64, 58i64, 59i64, 41i64, 40i64, 61i64, 12i64,
                79i64, 32i64, 56i64, 89i64,
            ]);
            let shape: &[usize] = &[100usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(v, e, "len100_int64_axis0");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "len100_int64_axis0");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, true, 0x87810071, "len100_int64_axis0");
        }
    }

    {
        let mut g = Generator::from_seed_u64(1);

        {
            let inp = Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64]);
            let exp = Values::I(&[8i64, 4i64, 7i64, 0i64, 1i64, 2i64, 5i64, 9i64, 6i64, 3i64]);
            let shape: &[usize] = &[10usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(v, e, "len10_int64_axis0");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "len10_int64_axis0");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, false, 0x6C5F1F45, "len10_int64_axis0");
        }
        {
            let inp = Values::I(&[0i64, 1i64]);
            let exp = Values::I(&[1i64, 0i64]);
            let shape: &[usize] = &[2usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(v, e, "len2_int64_axis0");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "len2_int64_axis0");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, true, 0xD3E45133, "len2_int64_axis0");
        }
        {
            let inp = Values::F(&[
                0xC004000000000000,
                0xBFF1000000000000,
                0x3FD8000000000000,
                0x3FFD000000000000,
                0x400A000000000000,
            ]);
            let exp = Values::F(&[
                0xBFF1000000000000,
                0x400A000000000000,
                0xC004000000000000,
                0x3FD8000000000000,
                0x3FFD000000000000,
            ]);
            let shape: &[usize] = &[5usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(v, e, "len5_float64_axis0");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "len5_float64_axis0");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, true, 0x8CB22C02, "len5_float64_axis0");
        }
        {
            let inp = Values::I(&[]);
            let exp = Values::I(&[]);
            let shape: &[usize] = &[0usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(v, e, "len0_int64_axis0");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "len0_int64_axis0");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, true, 0x8CB22C02, "len0_int64_axis0");
        }
        {
            let inp = Values::I(&[0i64]);
            let exp = Values::I(&[0i64]);
            let shape: &[usize] = &[1usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(v, e, "len1_int64_axis0");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "len1_int64_axis0");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, true, 0x8CB22C02, "len1_int64_axis0");
        }
        {
            let inp = Values::I(&[
                0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
            ]);
            let exp = Values::I(&[
                4i64, 5i64, 6i64, 7i64, 0i64, 1i64, 2i64, 3i64, 8i64, 9i64, 10i64, 11i64,
            ]);
            let shape: &[usize] = &[3usize, 4usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(v, e, "shape3x4_int64_axis0");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "shape3x4_int64_axis0");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, true, 0x070E1D32, "shape3x4_int64_axis0");
        }
        {
            let inp = Values::F(&[
                0xC004000000000000,
                0xBFFFA2E8BA2E8BA3,
                0xBFF745D1745D1746,
                0xBFEDD1745D1745D2,
                0xBFDA2E8BA2E8BA30,
                0x3FBD1745D1745D00,
                0x3FE45D1745D1745C,
                0x3FF28BA2E8BA2E8C,
                0x3FFAE8BA2E8BA2E8,
                0x4001A2E8BA2E8BA2,
                0x4005D1745D1745D0,
                0x400A000000000000,
            ]);
            let exp = Values::F(&[
                0xBFEDD1745D1745D2,
                0xC004000000000000,
                0xBFFFA2E8BA2E8BA3,
                0xBFF745D1745D1746,
                0x3FF28BA2E8BA2E8C,
                0xBFDA2E8BA2E8BA30,
                0x3FBD1745D1745D00,
                0x3FE45D1745D1745C,
                0x400A000000000000,
                0x3FFAE8BA2E8BA2E8,
                0x4001A2E8BA2E8BA2,
                0x4005D1745D1745D0,
            ]);
            let shape: &[usize] = &[3usize, 4usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 1isize).unwrap();
                    }
                    assert_eq!(v, e, "shape3x4_float64_axis1");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 1isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "shape3x4_float64_axis1");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, false, 0xC0E63C2E, "shape3x4_float64_axis1");
        }
        {
            let inp = Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64]);
            let exp = Values::I(&[1i64, 6i64, 3i64, 5i64, 0i64, 2i64, 4i64]);
            let shape: &[usize] = &[7usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(v, e, "len7_int64_axis0");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "len7_int64_axis0");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, false, 0xC9D676A8, "len7_int64_axis0");
        }
        {
            let inp = Values::I(&[
                0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64, 12i64,
                13i64, 14i64, 15i64, 16i64, 17i64, 18i64, 19i64, 20i64, 21i64, 22i64, 23i64, 24i64,
                25i64, 26i64, 27i64, 28i64, 29i64, 30i64, 31i64, 32i64, 33i64, 34i64, 35i64, 36i64,
                37i64, 38i64, 39i64, 40i64, 41i64, 42i64, 43i64, 44i64, 45i64, 46i64, 47i64, 48i64,
                49i64, 50i64, 51i64, 52i64, 53i64, 54i64, 55i64, 56i64, 57i64, 58i64, 59i64, 60i64,
                61i64, 62i64, 63i64, 64i64, 65i64, 66i64, 67i64, 68i64, 69i64, 70i64, 71i64, 72i64,
                73i64, 74i64, 75i64, 76i64, 77i64, 78i64, 79i64, 80i64, 81i64, 82i64, 83i64, 84i64,
                85i64, 86i64, 87i64, 88i64, 89i64, 90i64, 91i64, 92i64, 93i64, 94i64, 95i64, 96i64,
                97i64, 98i64, 99i64,
            ]);
            let exp = Values::I(&[
                89i64, 43i64, 90i64, 24i64, 40i64, 64i64, 84i64, 61i64, 6i64, 20i64, 87i64, 92i64,
                72i64, 76i64, 45i64, 66i64, 27i64, 82i64, 7i64, 22i64, 5i64, 34i64, 44i64, 35i64,
                19i64, 8i64, 91i64, 13i64, 47i64, 17i64, 67i64, 26i64, 96i64, 59i64, 16i64, 78i64,
                63i64, 60i64, 95i64, 14i64, 48i64, 79i64, 32i64, 98i64, 21i64, 23i64, 30i64, 29i64,
                81i64, 38i64, 74i64, 94i64, 53i64, 55i64, 50i64, 54i64, 65i64, 83i64, 52i64, 28i64,
                88i64, 31i64, 15i64, 39i64, 80i64, 42i64, 56i64, 73i64, 3i64, 70i64, 62i64, 58i64,
                51i64, 75i64, 68i64, 33i64, 97i64, 41i64, 2i64, 25i64, 9i64, 57i64, 10i64, 0i64,
                86i64, 71i64, 77i64, 99i64, 49i64, 18i64, 4i64, 85i64, 37i64, 93i64, 1i64, 11i64,
                12i64, 46i64, 36i64, 69i64,
            ]);
            let shape: &[usize] = &[100usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(v, e, "len100_int64_axis0");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "len100_int64_axis0");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, true, 0xD4CE6D74, "len100_int64_axis0");
        }
    }

    {
        let mut g = Generator::from_seed_u64(42);

        {
            let inp = Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64]);
            let exp = Values::I(&[5i64, 6i64, 0i64, 7i64, 3i64, 2i64, 4i64, 9i64, 1i64, 8i64]);
            let shape: &[usize] = &[10usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(v, e, "len10_int64_axis0");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "len10_int64_axis0");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, false, 0xF9C262ED, "len10_int64_axis0");
        }
        {
            let inp = Values::I(&[0i64, 1i64]);
            let exp = Values::I(&[0i64, 1i64]);
            let shape: &[usize] = &[2usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(v, e, "len2_int64_axis0");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "len2_int64_axis0");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, true, 0xC2DA0D2F, "len2_int64_axis0");
        }
        {
            let inp = Values::F(&[
                0xC004000000000000,
                0xBFF1000000000000,
                0x3FD8000000000000,
                0x3FFD000000000000,
                0x400A000000000000,
            ]);
            let exp = Values::F(&[
                0xBFF1000000000000,
                0x400A000000000000,
                0x3FD8000000000000,
                0x3FFD000000000000,
                0xC004000000000000,
            ]);
            let shape: &[usize] = &[5usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(v, e, "len5_float64_axis0");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "len5_float64_axis0");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, true, 0x734C7E29, "len5_float64_axis0");
        }
        {
            let inp = Values::I(&[]);
            let exp = Values::I(&[]);
            let shape: &[usize] = &[0usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(v, e, "len0_int64_axis0");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "len0_int64_axis0");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, true, 0x734C7E29, "len0_int64_axis0");
        }
        {
            let inp = Values::I(&[0i64]);
            let exp = Values::I(&[0i64]);
            let shape: &[usize] = &[1usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(v, e, "len1_int64_axis0");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "len1_int64_axis0");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, true, 0x734C7E29, "len1_int64_axis0");
        }
        {
            let inp = Values::I(&[
                0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
            ]);
            let exp = Values::I(&[
                0i64, 1i64, 2i64, 3i64, 8i64, 9i64, 10i64, 11i64, 4i64, 5i64, 6i64, 7i64,
            ]);
            let shape: &[usize] = &[3usize, 4usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(v, e, "shape3x4_int64_axis0");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "shape3x4_int64_axis0");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, true, 0x5EEC9E8B, "shape3x4_int64_axis0");
        }
        {
            let inp = Values::F(&[
                0xC004000000000000,
                0xBFFFA2E8BA2E8BA3,
                0xBFF745D1745D1746,
                0xBFEDD1745D1745D2,
                0xBFDA2E8BA2E8BA30,
                0x3FBD1745D1745D00,
                0x3FE45D1745D1745C,
                0x3FF28BA2E8BA2E8C,
                0x3FFAE8BA2E8BA2E8,
                0x4001A2E8BA2E8BA2,
                0x4005D1745D1745D0,
                0x400A000000000000,
            ]);
            let exp = Values::F(&[
                0xBFFFA2E8BA2E8BA3,
                0xC004000000000000,
                0xBFF745D1745D1746,
                0xBFEDD1745D1745D2,
                0x3FBD1745D1745D00,
                0xBFDA2E8BA2E8BA30,
                0x3FE45D1745D1745C,
                0x3FF28BA2E8BA2E8C,
                0x4001A2E8BA2E8BA2,
                0x3FFAE8BA2E8BA2E8,
                0x4005D1745D1745D0,
                0x400A000000000000,
            ]);
            let shape: &[usize] = &[3usize, 4usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 1isize).unwrap();
                    }
                    assert_eq!(v, e, "shape3x4_float64_axis1");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 1isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "shape3x4_float64_axis1");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, true, 0xA4D45831, "shape3x4_float64_axis1");
        }
        {
            let inp = Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64]);
            let exp = Values::I(&[6i64, 0i64, 4i64, 2i64, 3i64, 5i64, 1i64]);
            let shape: &[usize] = &[7usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(v, e, "len7_int64_axis0");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "len7_int64_axis0");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, false, 0x3A2C511E, "len7_int64_axis0");
        }
        {
            let inp = Values::I(&[
                0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64, 12i64,
                13i64, 14i64, 15i64, 16i64, 17i64, 18i64, 19i64, 20i64, 21i64, 22i64, 23i64, 24i64,
                25i64, 26i64, 27i64, 28i64, 29i64, 30i64, 31i64, 32i64, 33i64, 34i64, 35i64, 36i64,
                37i64, 38i64, 39i64, 40i64, 41i64, 42i64, 43i64, 44i64, 45i64, 46i64, 47i64, 48i64,
                49i64, 50i64, 51i64, 52i64, 53i64, 54i64, 55i64, 56i64, 57i64, 58i64, 59i64, 60i64,
                61i64, 62i64, 63i64, 64i64, 65i64, 66i64, 67i64, 68i64, 69i64, 70i64, 71i64, 72i64,
                73i64, 74i64, 75i64, 76i64, 77i64, 78i64, 79i64, 80i64, 81i64, 82i64, 83i64, 84i64,
                85i64, 86i64, 87i64, 88i64, 89i64, 90i64, 91i64, 92i64, 93i64, 94i64, 95i64, 96i64,
                97i64, 98i64, 99i64,
            ]);
            let exp = Values::I(&[
                33i64, 2i64, 38i64, 77i64, 65i64, 6i64, 4i64, 3i64, 87i64, 97i64, 0i64, 82i64,
                86i64, 24i64, 88i64, 79i64, 76i64, 25i64, 20i64, 12i64, 30i64, 96i64, 54i64, 51i64,
                13i64, 89i64, 45i64, 18i64, 19i64, 28i64, 74i64, 37i64, 70i64, 8i64, 78i64, 27i64,
                91i64, 66i64, 21i64, 64i64, 59i64, 90i64, 46i64, 63i64, 35i64, 7i64, 84i64, 5i64,
                26i64, 50i64, 49i64, 81i64, 22i64, 58i64, 56i64, 71i64, 10i64, 92i64, 68i64, 29i64,
                72i64, 55i64, 52i64, 73i64, 42i64, 17i64, 39i64, 41i64, 53i64, 83i64, 40i64, 69i64,
                93i64, 1i64, 75i64, 80i64, 94i64, 11i64, 14i64, 43i64, 99i64, 32i64, 61i64, 57i64,
                85i64, 23i64, 36i64, 95i64, 15i64, 48i64, 60i64, 9i64, 62i64, 31i64, 98i64, 16i64,
                44i64, 47i64, 67i64, 34i64,
            ]);
            let shape: &[usize] = &[100usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(v, e, "len100_int64_axis0");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "len100_int64_axis0");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, true, 0x6808F827, "len100_int64_axis0");
        }
    }

    {
        let mut g = Generator::from_seed_u64(1234);

        {
            let inp = Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64]);
            let exp = Values::I(&[8i64, 9i64, 5i64, 0i64, 2i64, 6i64, 4i64, 7i64, 1i64, 3i64]);
            let shape: &[usize] = &[10usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(v, e, "len10_int64_axis0");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "len10_int64_axis0");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, true, 0x1E3B3A1F, "len10_int64_axis0");
        }
        {
            let inp = Values::I(&[0i64, 1i64]);
            let exp = Values::I(&[0i64, 1i64]);
            let shape: &[usize] = &[2usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(v, e, "len2_int64_axis0");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "len2_int64_axis0");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, false, 0x1E3B3A1F, "len2_int64_axis0");
        }
        {
            let inp = Values::F(&[
                0xC004000000000000,
                0xBFF1000000000000,
                0x3FD8000000000000,
                0x3FFD000000000000,
                0x400A000000000000,
            ]);
            let exp = Values::F(&[
                0xBFF1000000000000,
                0xC004000000000000,
                0x400A000000000000,
                0x3FFD000000000000,
                0x3FD8000000000000,
            ]);
            let shape: &[usize] = &[5usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(v, e, "len5_float64_axis0");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "len5_float64_axis0");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, true, 0xF6CDE5BC, "len5_float64_axis0");
        }
        {
            let inp = Values::I(&[]);
            let exp = Values::I(&[]);
            let shape: &[usize] = &[0usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(v, e, "len0_int64_axis0");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "len0_int64_axis0");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, true, 0xF6CDE5BC, "len0_int64_axis0");
        }
        {
            let inp = Values::I(&[0i64]);
            let exp = Values::I(&[0i64]);
            let shape: &[usize] = &[1usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(v, e, "len1_int64_axis0");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "len1_int64_axis0");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, true, 0xF6CDE5BC, "len1_int64_axis0");
        }
        {
            let inp = Values::I(&[
                0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64,
            ]);
            let exp = Values::I(&[
                8i64, 9i64, 10i64, 11i64, 4i64, 5i64, 6i64, 7i64, 0i64, 1i64, 2i64, 3i64,
            ]);
            let shape: &[usize] = &[3usize, 4usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(v, e, "shape3x4_int64_axis0");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "shape3x4_int64_axis0");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, true, 0x437E8DB6, "shape3x4_int64_axis0");
        }
        {
            let inp = Values::F(&[
                0xC004000000000000,
                0xBFFFA2E8BA2E8BA3,
                0xBFF745D1745D1746,
                0xBFEDD1745D1745D2,
                0xBFDA2E8BA2E8BA30,
                0x3FBD1745D1745D00,
                0x3FE45D1745D1745C,
                0x3FF28BA2E8BA2E8C,
                0x3FFAE8BA2E8BA2E8,
                0x4001A2E8BA2E8BA2,
                0x4005D1745D1745D0,
                0x400A000000000000,
            ]);
            let exp = Values::F(&[
                0xBFEDD1745D1745D2,
                0xBFFFA2E8BA2E8BA3,
                0xC004000000000000,
                0xBFF745D1745D1746,
                0x3FF28BA2E8BA2E8C,
                0x3FBD1745D1745D00,
                0xBFDA2E8BA2E8BA30,
                0x3FE45D1745D1745C,
                0x400A000000000000,
                0x4001A2E8BA2E8BA2,
                0x3FFAE8BA2E8BA2E8,
                0x4005D1745D1745D0,
            ]);
            let shape: &[usize] = &[3usize, 4usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 1isize).unwrap();
                    }
                    assert_eq!(v, e, "shape3x4_float64_axis1");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 1isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "shape3x4_float64_axis1");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, false, 0x70E5C6F7, "shape3x4_float64_axis1");
        }
        {
            let inp = Values::I(&[0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64]);
            let exp = Values::I(&[3i64, 6i64, 1i64, 4i64, 0i64, 5i64, 2i64]);
            let shape: &[usize] = &[7usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(v, e, "len7_int64_axis0");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "len7_int64_axis0");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, false, 0xACC50591, "len7_int64_axis0");
        }
        {
            let inp = Values::I(&[
                0i64, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64, 12i64,
                13i64, 14i64, 15i64, 16i64, 17i64, 18i64, 19i64, 20i64, 21i64, 22i64, 23i64, 24i64,
                25i64, 26i64, 27i64, 28i64, 29i64, 30i64, 31i64, 32i64, 33i64, 34i64, 35i64, 36i64,
                37i64, 38i64, 39i64, 40i64, 41i64, 42i64, 43i64, 44i64, 45i64, 46i64, 47i64, 48i64,
                49i64, 50i64, 51i64, 52i64, 53i64, 54i64, 55i64, 56i64, 57i64, 58i64, 59i64, 60i64,
                61i64, 62i64, 63i64, 64i64, 65i64, 66i64, 67i64, 68i64, 69i64, 70i64, 71i64, 72i64,
                73i64, 74i64, 75i64, 76i64, 77i64, 78i64, 79i64, 80i64, 81i64, 82i64, 83i64, 84i64,
                85i64, 86i64, 87i64, 88i64, 89i64, 90i64, 91i64, 92i64, 93i64, 94i64, 95i64, 96i64,
                97i64, 98i64, 99i64,
            ]);
            let exp = Values::I(&[
                92i64, 29i64, 17i64, 2i64, 13i64, 63i64, 30i64, 15i64, 44i64, 41i64, 34i64, 49i64,
                21i64, 91i64, 39i64, 86i64, 26i64, 27i64, 7i64, 19i64, 40i64, 69i64, 3i64, 98i64,
                46i64, 59i64, 24i64, 78i64, 50i64, 14i64, 32i64, 22i64, 6i64, 83i64, 9i64, 99i64,
                66i64, 74i64, 54i64, 12i64, 94i64, 33i64, 95i64, 58i64, 87i64, 56i64, 10i64, 81i64,
                73i64, 31i64, 42i64, 8i64, 18i64, 85i64, 68i64, 71i64, 4i64, 25i64, 70i64, 88i64,
                61i64, 82i64, 80i64, 76i64, 67i64, 5i64, 96i64, 35i64, 43i64, 57i64, 48i64, 52i64,
                90i64, 53i64, 20i64, 51i64, 89i64, 79i64, 28i64, 93i64, 16i64, 55i64, 65i64, 77i64,
                47i64, 38i64, 36i64, 97i64, 23i64, 1i64, 75i64, 64i64, 62i64, 0i64, 37i64, 11i64,
                72i64, 60i64, 84i64, 45i64,
            ]);
            let shape: &[usize] = &[100usize];
            match (inp, exp) {
                (Values::I(i), Values::I(e)) => {
                    let mut v = i.to_vec();
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(v, e, "len100_int64_axis0");
                }
                (Values::F(i), Values::F(e)) => {
                    let mut v = f64s(i);
                    if shape.len() == 1 {
                        g.shuffle(&mut v);
                    } else {
                        g.shuffle_axis(&mut v, shape, 0isize).unwrap();
                    }
                    assert_eq!(bits_of(&v), e, "len100_int64_axis0");
                }
                _ => panic!("dtype"),
            }
            assert_cache(&g, false, 0xAE618CFB, "len100_int64_axis0");
        }
    }
}

#[test]
fn sampling_error_contracts() {
    let mut idx = vec![0usize; 8];
    let mut cdf = vec![0.0f64; 8];
    let mut tail = vec![0usize; 8];
    let mut out = [0usize; 8];
    let e = Generator::from_seed_u64(0)
        .choice_range(
            0,
            &[],
            ChoiceOptions::default(),
            &mut out[..1],
            ChoiceScratch::new(&mut idx, &mut cdf, &mut tail),
        )
        .unwrap_err();
    assert_eq!(e, SamplingError::NonPositivePopulation);
    assert_eq!(
        e.to_string(),
        "a must be a positive integer unless no samples are taken"
    );
    assert_eq!(
        Generator::from_seed_u64(0)
            .choice_range(
                -1,
                &[2],
                ChoiceOptions::default(),
                &mut out[..2],
                ChoiceScratch::new(&mut idx, &mut cdf, &mut tail)
            )
            .unwrap_err(),
        SamplingError::NonPositivePopulation
    );
    assert_eq!(
        Generator::from_seed_u64(0)
            .choice_range(
                5,
                &[-1],
                ChoiceOptions::default(),
                &mut out[..1],
                ChoiceScratch::new(&mut idx, &mut cdf, &mut tail)
            )
            .unwrap_err(),
        SamplingError::NegativeDimensions
    );
    assert_eq!(
        Generator::from_seed_u64(0)
            .choice_range(
                5,
                &[6],
                ChoiceOptions {
                    replace: false,
                    ..ChoiceOptions::default()
                },
                &mut out[..6],
                ChoiceScratch::new(&mut idx, &mut cdf, &mut tail)
            )
            .unwrap_err(),
        SamplingError::SampleLargerThanPopulation
    );
    let _ = idx;
    let mut i_out = [0i64; 8];
    let mut cdf8 = vec![0.0f64; 8];
    let mut tail8 = vec![0usize; 8];
    let mut idx8 = vec![0usize; 8];
    let empty: &[i64] = &[];
    let e = Generator::from_seed_u64(0)
        .choice_array_1d(
            empty,
            &[1],
            ChoiceOptions::default(),
            &mut i_out[..1],
            ChoiceScratch::new(&mut idx8, &mut cdf8, &mut tail8),
        )
        .unwrap_err();
    assert_eq!(e, SamplingError::EmptyPopulation);
    assert_eq!(
        e.to_string(),
        "a cannot be empty unless no samples are taken"
    );
    let two_d_empty: &[i64] = &[];
    assert_eq!(
        Generator::from_seed_u64(0)
            .choice_array_2d(
                two_d_empty,
                Choice2dGeometry::new(0, 3, 0),
                &[1],
                ChoiceOptions::default(),
                &mut i_out[..3],
                ChoiceScratch::new(&mut idx8, &mut cdf8, &mut tail8)
            )
            .unwrap_err(),
        SamplingError::EmptyPopulation
    );
    assert_eq!(
        Generator::from_seed_u64(0)
            .choice_array_2d(
                two_d_empty,
                Choice2dGeometry::new(3, 0, 1),
                &[1],
                ChoiceOptions::default(),
                &mut i_out[..3],
                ChoiceScratch::new(&mut idx8, &mut cdf8, &mut tail8)
            )
            .unwrap_err(),
        SamplingError::EmptyPopulation
    );
    let arr = [0i64, 1, 2, 3, 4, 5];
    let e = Generator::from_seed_u64(0)
        .choice_array_2d(
            &arr,
            Choice2dGeometry::new(2, 3, 2),
            &[2],
            ChoiceOptions::default(),
            &mut i_out[..1],
            ChoiceScratch::new(&mut idx8, &mut cdf8, &mut tail8),
        )
        .unwrap_err();
    assert_eq!(e, SamplingError::ChoiceAxisOutOfBounds);
    assert_eq!(e.to_string(), "tuple index out of range");

    let p_half = [0.5, 0.5];
    let e =
        validate_probabilities_with_ndim(&p_half, 2, 2, ProbabilityPrecision::Float64).unwrap_err();
    assert_eq!(e, SamplingError::ProbabilitiesNot1D);
    assert_eq!(e.to_string(), "p must be 1-dimensional");
    let e = validate_probabilities(&p_half, 5, ProbabilityPrecision::Float64).unwrap_err();
    assert_eq!(e, SamplingError::PopulationProbabilityMismatch);
    assert_eq!(e.to_string(), "a and p must have same size");
    let p_empty: [f64; 0] = [];
    let e = validate_probabilities(&p_empty, 0, ProbabilityPrecision::Float64).unwrap_err();
    assert_eq!(e, SamplingError::ProbabilitiesSumNotOne);
    assert_eq!(
        e.to_string(),
        "Probabilities do not sum to 1. See Notes section of docstring for more information."
    );
    let p_nan = [0.25, f64::NAN, 0.25, 0.25];
    let e = validate_probabilities(&p_nan, 4, ProbabilityPrecision::Float64).unwrap_err();
    assert_eq!(e, SamplingError::ProbabilitiesContainNaN);
    assert_eq!(e.to_string(), "Probabilities contain NaN");
    let p_inf = [f64::INFINITY, 0.0, 0.0, 0.0, 0.0];
    assert_eq!(
        validate_probabilities(&p_inf, 5, ProbabilityPrecision::Float64).unwrap_err(),
        SamplingError::ProbabilitiesContainNaN
    );
    let p_neg_inf = [f64::NEG_INFINITY, 1.0, 0.0, 0.0, 0.0];
    assert_eq!(
        validate_probabilities(&p_neg_inf, 5, ProbabilityPrecision::Float64).unwrap_err(),
        SamplingError::ProbabilitiesContainNaN
    );
    let p_inf_single = [f64::INFINITY];
    assert_eq!(
        validate_probabilities(&p_inf_single, 1, ProbabilityPrecision::Float64).unwrap_err(),
        SamplingError::ProbabilitiesSumNotOne
    );
    let p_neg = [0.5, 0.5, -0.1, 0.1, 0.0];
    let e = validate_probabilities(&p_neg, 5, ProbabilityPrecision::Float64).unwrap_err();
    assert_eq!(e, SamplingError::ProbabilitiesNegative);
    assert_eq!(e.to_string(), "Probabilities are not non-negative");
    let p_all_zero = [0.0; 5];
    assert_eq!(
        validate_probabilities(&p_all_zero, 5, ProbabilityPrecision::Float64).unwrap_err(),
        SamplingError::ProbabilitiesSumNotOne
    );
    let p_sum_low_1e7 = [0.25, 0.25, 0.25, 0.2499999];
    assert_eq!(
        validate_probabilities(&p_sum_low_1e7, 4, ProbabilityPrecision::Float64).unwrap_err(),
        SamplingError::ProbabilitiesSumNotOne
    );
    let p_sum_high_1e7 = [0.25, 0.25, 0.25, 0.2500001];
    assert_eq!(
        validate_probabilities(&p_sum_high_1e7, 4, ProbabilityPrecision::Float64).unwrap_err(),
        SamplingError::ProbabilitiesSumNotOne
    );
    let p_sum_low_15e8 = [0.25, 0.25, 0.25, 0.25 - 1.5e-8];
    assert_eq!(
        validate_probabilities(&p_sum_low_15e8, 4, ProbabilityPrecision::Float64).unwrap_err(),
        SamplingError::ProbabilitiesSumNotOne
    );
    let p_f32_bad = [0.1f32, 0.1, 0.1, 0.1, 0.1];
    let p_f32_bad64: Vec<f64> = p_f32_bad.iter().map(|&v| v as f64).collect();
    assert_eq!(
        validate_probabilities(&p_f32_bad64, 5, ProbabilityPrecision::Float32).unwrap_err(),
        SamplingError::ProbabilitiesSumNotOne
    );
    // -0.0 is accepted as non-negative and sums to 1.
    let p_negzero = [-0.0, 0.5, 0.5];
    assert!(validate_probabilities(&p_negzero, 3, ProbabilityPrecision::Float64).is_ok());
    // Fewer non-zero entries without replacement (checked after sum validation).
    let p_fewer = [0.5, 0.5, 0.0, 0.0, 0.0];
    let e = Generator::from_seed_u64(0)
        .choice_range(
            5,
            &[3],
            ChoiceOptions {
                replace: false,
                probabilities: Some(&p_fewer),
                precision: ProbabilityPrecision::Float64,
                ..ChoiceOptions::default()
            },
            &mut out[..3],
            ChoiceScratch::new(&mut idx8, &mut cdf8, &mut tail8),
        )
        .unwrap_err();
    assert_eq!(e, SamplingError::TooFewNonZeroProbabilities);
    assert_eq!(e.to_string(), "Fewer non-zero entries in p than size");
    let p_negzero_only = [-0.0, 1.0, 0.0];
    let e = Generator::from_seed_u64(0)
        .choice_range(
            3,
            &[2],
            ChoiceOptions {
                replace: false,
                probabilities: Some(&p_negzero_only),
                precision: ProbabilityPrecision::Float64,
                ..ChoiceOptions::default()
            },
            &mut out[..2],
            ChoiceScratch::new(&mut idx8, &mut cdf8, &mut tail8),
        )
        .unwrap_err();
    assert_eq!(e, SamplingError::TooFewNonZeroProbabilities);

    let x = [1i64, 2, 3];
    let e = Generator::from_seed_u64(0)
        .permutation_axis(&x, &[3], 1, &mut x.clone())
        .unwrap_err();
    assert_eq!(e, SamplingError::AxisOutOfBounds { axis: 1, ndim: 1 });
    assert_eq!(
        e.to_string(),
        "axis 1 is out of bounds for array of dimension 1"
    );
    let mut out_i = [0i64; 3];
    let e = Generator::from_seed_u64(0)
        .permutation_axis(&x, &[], 0, &mut out_i)
        .unwrap_err();
    assert_eq!(e, SamplingError::AxisOutOfBounds { axis: 0, ndim: 0 });
    assert_eq!(
        e.to_string(),
        "axis 0 is out of bounds for array of dimension 0"
    );
    let mut grid = [0i64; 6];
    let e = Generator::from_seed_u64(0)
        .shuffle_axis(&mut grid, &[2, 3], 2)
        .unwrap_err();
    assert_eq!(e, SamplingError::AxisOutOfBounds { axis: 2, ndim: 2 });
    assert_eq!(
        e.to_string(),
        "axis 2 is out of bounds for array of dimension 2"
    );
    let e = Generator::from_seed_u64(0)
        .shuffle_axis(&mut grid[..0], &[], 0)
        .unwrap_err();
    assert_eq!(e, SamplingError::ZeroDimensional);
    assert_eq!(e.to_string(), "len() of unsized object");
    let mut grid_out = [0i64; 6];
    let e = Generator::from_seed_u64(0)
        .permuted(&grid, &[2, 3], Some(2), &mut grid_out)
        .unwrap_err();
    assert_eq!(e, SamplingError::AxisOutOfBounds { axis: 2, ndim: 2 });
    let e = Generator::from_seed_u64(0)
        .permuted(&grid, &[], None, &mut [])
        .unwrap_err();
    assert_eq!(e, SamplingError::ZeroDimensional);
    let e = Generator::from_seed_u64(0)
        .permuted(&grid, &[], Some(0), &mut [])
        .unwrap_err();
    assert_eq!(e, SamplingError::AxisOutOfBounds { axis: 0, ndim: 0 });
    // Rust shape/output buffer mismatch maps NumPy's out-shape check.
    let mut wrong = [0i64; 4];
    let e = Generator::from_seed_u64(0)
        .permuted(&grid, &[2, 3], Some(1), &mut wrong)
        .unwrap_err();
    assert_eq!(
        e,
        SamplingError::ShapeMismatch {
            expected: 6,
            actual: 4
        }
    );
    // Negative permutation N returns an empty permutation and consumes no draws.
    let mut g = Generator::from_seed_u64(0);
    g.permutation_range(-1, &mut []).unwrap();
    assert_cache(&g, false, 0, "negative permutation");
    // Empty 2-D permutation along a non-zero axis still consumes index-shuffle draws.
    let mut g = Generator::from_seed_u64(0);
    let empty2d: [i64; 0] = [];
    let mut empty_out: [i64; 0] = [];
    g.permutation_axis(&empty2d, &[0, 3], 1, &mut empty_out)
        .unwrap();
    assert_cache(&g, false, 0x4510BDF8, "empty 2d permutation");
    let _ = (&mut i_out, x);
}
