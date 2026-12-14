//! NumPy 2.5.5 bit-generator and SeedSequence-spawning vectors.
//!
//! Data source: `tools/numpy_oracle/vectors/bitgenerators.json` (schema
//! version 1), converted to exact integer/float bit patterns in
//! `tests/support/bitgenerators_vectors.rs`. Covers MT19937, Philox, SFC64,
//! PCG64DXSM, and PCG64: all seeding states, raw streams, state after draws,
//! `Generator.random` float64/float32, `Generator.integers` across vector
//! dtypes, mixed cache sequences, state restore roundtrips, advance cases,
//! and constructor contracts.
//!
//! Constructor error contract note: NumPy's runtime `ValueError`/`TypeError`
//! cases for negative integers, floats, and strings cannot be passed to the
//! typed Rust constructors (`u64`/`u128`/`SeedSequence`), so they are
//! rejected at compile time; the recorded vector table is still asserted for
//! shape/message consistency below, alongside the runtime `StateError`
//! contracts mirrored from NumPy's state setters.

use numrust::{
    BitGenerator, Generator, Integer, Philox, SeedError, SeedSequence, SpawnError, StateError,
    MT19937, PCG64, PCG64DXSM, SFC64,
};

include!("support/bitgenerators_vectors.rs");

use Bg::*;

trait TestBg: BitGenerator + Clone + PartialEq + core::fmt::Debug {
    fn seeded(seed: u64) -> Self;
    fn seeded_u128(seed: u128) -> Self;
    fn seeded_from_ss(ss: &SeedSequence<4>) -> Self;
    fn restored(&self) -> Self;
    fn check_state(&self, expected: &State);
}

impl TestBg for MT19937 {
    fn seeded(seed: u64) -> Self {
        Self::new(seed)
    }
    fn seeded_u128(seed: u128) -> Self {
        Self::new_u128(seed)
    }
    fn seeded_from_ss(ss: &SeedSequence<4>) -> Self {
        Self::from_seed_sequence(ss)
    }
    fn restored(&self) -> Self {
        Self::from_state(*self.key(), self.pos()).unwrap()
    }
    fn check_state(&self, expected: &State) {
        match expected {
            State::Mt19937 { key, pos } => {
                assert_eq!(self.pos(), *pos);
                if let Some(key) = key {
                    assert_eq!(self.key().as_slice(), *key);
                    self.key_u32();
                }
            }
            other => panic!("wrong state variant for MT19937: {other:?}"),
        }
    }
}

impl TestBg for Philox {
    fn seeded(seed: u64) -> Self {
        Self::new(seed)
    }
    fn seeded_u128(seed: u128) -> Self {
        Self::new_u128(seed)
    }
    fn seeded_from_ss(ss: &SeedSequence<4>) -> Self {
        Self::from_seed_sequence(ss)
    }
    fn restored(&self) -> Self {
        Self::from_state(
            *self.counter(),
            *self.key(),
            *self.buffer(),
            self.buffer_pos(),
            self.has_uint32(),
            self.uinteger(),
        )
        .unwrap()
    }
    fn check_state(&self, expected: &State) {
        match expected {
            State::Philox {
                counter,
                key,
                buffer,
                buffer_pos,
                has_uint32,
                uinteger,
            } => {
                assert_eq!(self.counter(), counter);
                assert_eq!(self.counter_u64(), counter);
                assert_eq!(self.key(), key);
                assert_eq!(self.key_u64(), key);
                assert_eq!(self.buffer(), buffer);
                assert_eq!(self.buffer_pos(), *buffer_pos);
                assert_eq!(self.has_uint32(), *has_uint32);
                assert_eq!(self.uinteger(), *uinteger);
            }
            other => panic!("wrong state variant for Philox: {other:?}"),
        }
    }
}

impl TestBg for SFC64 {
    fn seeded(seed: u64) -> Self {
        Self::new(seed)
    }
    fn seeded_u128(seed: u128) -> Self {
        Self::new_u128(seed)
    }
    fn seeded_from_ss(ss: &SeedSequence<4>) -> Self {
        Self::from_seed_sequence(ss)
    }
    fn restored(&self) -> Self {
        Self::from_state(*self.state(), self.has_uint32(), self.uinteger())
    }
    fn check_state(&self, expected: &State) {
        match expected {
            State::Sfc64 {
                state,
                has_uint32,
                uinteger,
            } => {
                assert_eq!(self.state(), state);
                assert_eq!(self.state_u64(), state);
                assert_eq!(self.has_uint32(), *has_uint32);
                assert_eq!(self.uinteger(), *uinteger);
            }
            other => panic!("wrong state variant for SFC64: {other:?}"),
        }
    }
}

impl TestBg for PCG64DXSM {
    fn seeded(seed: u64) -> Self {
        Self::new(seed)
    }
    fn seeded_u128(seed: u128) -> Self {
        Self::new_u128(seed)
    }
    fn seeded_from_ss(ss: &SeedSequence<4>) -> Self {
        Self::from_seed_sequence(ss)
    }
    fn restored(&self) -> Self {
        Self::from_state(self.state(), self.inc(), self.has_uint32(), self.uinteger())
    }
    fn check_state(&self, expected: &State) {
        match expected {
            State::Pcg64Dxsm {
                state,
                inc,
                has_uint32,
                uinteger,
            } => {
                assert_eq!(self.state(), *state);
                assert_eq!(self.inc(), *inc);
                assert_eq!(self.has_uint32(), *has_uint32);
                assert_eq!(self.uinteger(), *uinteger);
            }
            other => panic!("wrong state variant for PCG64DXSM: {other:?}"),
        }
    }
}

impl TestBg for PCG64 {
    fn seeded(seed: u64) -> Self {
        Self::new(seed)
    }
    fn seeded_u128(seed: u128) -> Self {
        Self::new_u128(seed)
    }
    fn seeded_from_ss(ss: &SeedSequence<4>) -> Self {
        Self::from_seed_sequence(ss)
    }
    fn restored(&self) -> Self {
        Self::from_state(self.state(), self.inc(), self.has_uint32(), self.uinteger())
    }
    fn check_state(&self, expected: &State) {
        match expected {
            State::Pcg64 {
                state,
                inc,
                has_uint32,
                uinteger,
            } => {
                assert_eq!(self.state(), *state);
                assert_eq!(self.inc(), *inc);
                assert_eq!(self.has_uint32(), *has_uint32);
                assert_eq!(self.uinteger(), *uinteger);
            }
            other => panic!("wrong state variant for PCG64: {other:?}"),
        }
    }
}

fn dispatch_seed_case<B: TestBg>(case: &SeedCase) {
    let bg = match case.input {
        SeedInput::Int(seed) => {
            if seed <= u64::MAX as u128 {
                let bg = B::seeded(seed as u64);
                B::seeded_u128(seed).check_state(&case.state);
                bg
            } else {
                B::seeded_u128(seed)
            }
        }
        SeedInput::Sequence(words) => {
            let ss = SeedSequence::<4>::from_entropy_values(words).unwrap();
            B::seeded_from_ss(&ss)
        }
        SeedInput::SeedSequence(seed) => {
            let ss = SeedSequence::<4>::from_u64(seed).unwrap();
            B::seeded_from_ss(&ss)
        }
    };
    bg.check_state(&case.state);
}

#[test]
fn seeding_states_match_numpy() {
    for case in SEEDING {
        match case.bg {
            Mt19937 => dispatch_seed_case::<MT19937>(case),
            Philox => dispatch_seed_case::<Philox>(case),
            Sfc64 => dispatch_seed_case::<SFC64>(case),
            Pcg64Dxsm => dispatch_seed_case::<PCG64DXSM>(case),
            Pcg64 => dispatch_seed_case::<PCG64>(case),
        }
    }
}

fn raw_word<B: BitGenerator>(bg: &mut B, mt: bool, width_bits: u32) -> u64 {
    if mt || width_bits == 32 {
        bg.next_u32() as u64
    } else {
        bg.next_u64()
    }
}

fn dispatch_raw_case<B: TestBg>(case: &RawCase) {
    let mut bg = B::seeded(case.seed);
    let mt = matches!(case.bg, Mt19937);
    for (i, &expected) in case.raw.iter().enumerate() {
        let got = raw_word(&mut bg, mt, case.raw_width_bits);
        assert_eq!(got, expected, "{} raw[{i}]", case.label);
    }
    bg.check_state(&case.final_state);
}

#[test]
fn raw_streams_match_numpy() {
    for case in RAW_STREAMS {
        match case.bg {
            Mt19937 => dispatch_raw_case::<MT19937>(case),
            Philox => dispatch_raw_case::<Philox>(case),
            Sfc64 => dispatch_raw_case::<SFC64>(case),
            Pcg64Dxsm => dispatch_raw_case::<PCG64DXSM>(case),
            Pcg64 => dispatch_raw_case::<PCG64>(case),
        }
    }
}

fn dispatch_draw_case<B: TestBg>(case: &DrawCase) {
    let mut gen = Generator::new(B::seeded(case.seed));
    let mt = matches!(case.bg, Mt19937);
    match case.draw {
        DrawCode::Raw { values } => {
            for (i, &expected) in values.iter().enumerate() {
                let got = if mt {
                    gen.bit_generator_mut().next_u32() as u64
                } else {
                    gen.bit_generator_mut().next_u64()
                };
                assert_eq!(got, expected, "{} raw[{i}]", case.label);
            }
        }
        DrawCode::Float64 { values } => {
            let mut out = vec![0.0f64; values.len()];
            gen.random(&mut out);
            for (i, (&expected, got)) in values.iter().zip(out.iter()).enumerate() {
                assert_eq!(got.to_bits(), expected, "{} f64[{i}]", case.label);
            }
        }
        DrawCode::Float32 { values } => {
            let mut out = vec![0.0f32; values.len()];
            gen.random_f32(&mut out);
            for (i, (&expected, got)) in values.iter().zip(out.iter()).enumerate() {
                assert_eq!(got.to_bits(), expected, "{} f32[{i}]", case.label);
            }
        }
        DrawCode::IntegersI64 { values } => {
            let mut out = vec![0i64; values.len()];
            gen.integers(0, Some(100), &mut out, false, false).unwrap();
            assert_eq!(out, values, "{} integers i64", case.label);
        }
        DrawCode::IntegersU64 { values } => {
            let mut out = vec![0u64; values.len()];
            gen.integers(0, Some(1i128 << 64), &mut out, false, false)
                .unwrap();
            assert_eq!(out, values, "{} integers u64", case.label);
        }
        DrawCode::Bytes { bytes } => {
            let mut out = vec![0u8; bytes.len()];
            gen.bytes(&mut out);
            assert_eq!(out.as_slice(), bytes, "{} bytes", case.label);
        }
    }
    gen.bit_generator().check_state(&case.final_state);
}

#[test]
fn state_after_draws_matches_numpy() {
    for case in DRAWS {
        match case.bg {
            Mt19937 => dispatch_draw_case::<MT19937>(case),
            Philox => dispatch_draw_case::<Philox>(case),
            Sfc64 => dispatch_draw_case::<SFC64>(case),
            Pcg64Dxsm => dispatch_draw_case::<PCG64DXSM>(case),
            Pcg64 => dispatch_draw_case::<PCG64>(case),
        }
    }
}

fn dispatch_float64_case<B: TestBg>(case: &FloatCase) {
    let mut gen = Generator::new(B::seeded(case.seed));
    match case.size {
        Some(n) => {
            assert_eq!(n, case.values.len(), "{}", case.label);
            let mut out = vec![0.0f64; n];
            gen.random(&mut out);
            for (i, (&expected, got)) in case.values.iter().zip(out.iter()).enumerate() {
                assert_eq!(got.to_bits(), expected, "{} f64[{i}]", case.label);
            }
        }
        None => {
            assert_eq!(case.values.len(), 1, "{}", case.label);
            let got = gen.random_one();
            assert_eq!(got.to_bits(), case.values[0], "{} scalar", case.label);
        }
    }
    gen.bit_generator().check_state(&case.final_state);
}

#[test]
fn generator_random_float64_matches_numpy() {
    for case in RANDOM_FLOAT64 {
        match case.bg {
            Mt19937 => dispatch_float64_case::<MT19937>(case),
            Philox => dispatch_float64_case::<Philox>(case),
            Sfc64 => dispatch_float64_case::<SFC64>(case),
            Pcg64Dxsm => dispatch_float64_case::<PCG64DXSM>(case),
            Pcg64 => dispatch_float64_case::<PCG64>(case),
        }
    }
}

fn dispatch_float32_case<B: TestBg>(case: &Float32Case) {
    let mut gen = Generator::new(B::seeded(case.seed));
    match case.size {
        Some(n) => {
            assert_eq!(n, case.values.len(), "{}", case.label);
            let mut out = vec![0.0f32; n];
            gen.random_f32(&mut out);
            for (i, (&expected, got)) in case.values.iter().zip(out.iter()).enumerate() {
                assert_eq!(got.to_bits(), expected, "{} f32[{i}]", case.label);
            }
        }
        None => {
            assert_eq!(case.values.len(), 1, "{}", case.label);
            let got = gen.random_f32_one();
            assert_eq!(got.to_bits(), case.values[0], "{} scalar", case.label);
        }
    }
    gen.bit_generator().check_state(&case.final_state);
}

#[test]
fn generator_random_float32_matches_numpy() {
    for case in RANDOM_FLOAT32 {
        match case.bg {
            Mt19937 => dispatch_float32_case::<MT19937>(case),
            Philox => dispatch_float32_case::<Philox>(case),
            Sfc64 => dispatch_float32_case::<SFC64>(case),
            Pcg64Dxsm => dispatch_float32_case::<PCG64DXSM>(case),
            Pcg64 => dispatch_float32_case::<PCG64>(case),
        }
    }
}

trait TestInt: Integer + PartialEq + core::fmt::Debug + Copy {
    fn test_zero() -> Self;
    fn from_i128_test(v: i128) -> Self;
}

macro_rules! impl_test_int {
    ($($t:ty),+) => {
        $(impl TestInt for $t {
            fn test_zero() -> Self { 0 }
            fn from_i128_test(v: i128) -> Self { v as $t }
        })+
    };
}

impl_test_int!(u8, u16, u32, u64, i8, i16, i32, i64);

fn run_integers_on<B: BitGenerator, T: TestInt>(
    gen: &mut Generator<B>,
    low: i128,
    high: i128,
    values: &[i128],
    scalar: bool,
) {
    let expected: Vec<T> = values.iter().map(|&v| T::from_i128_test(v)).collect();
    if scalar {
        assert_eq!(expected.len(), 1);
        let got = gen.integer::<T>(low, Some(high), false, false).unwrap();
        assert_eq!(got, expected[0]);
    } else {
        let mut out = vec![T::test_zero(); expected.len()];
        gen.integers(low, Some(high), &mut out, false, false)
            .unwrap();
        assert_eq!(out, expected);
    }
}

fn run_integer_case_typed<B: TestBg>(case: &IntegerCase) {
    let mut gen = Generator::new(B::seeded(case.seed));
    match case.dtype {
        Dtype::U8 => run_integers_on::<B, u8>(
            &mut gen,
            case.low,
            case.high,
            case.values,
            case.size.is_none(),
        ),
        Dtype::U16 => run_integers_on::<B, u16>(
            &mut gen,
            case.low,
            case.high,
            case.values,
            case.size.is_none(),
        ),
        Dtype::I32 => run_integers_on::<B, i32>(
            &mut gen,
            case.low,
            case.high,
            case.values,
            case.size.is_none(),
        ),
        Dtype::I64 => run_integers_on::<B, i64>(
            &mut gen,
            case.low,
            case.high,
            case.values,
            case.size.is_none(),
        ),
        Dtype::U64 => run_integers_on::<B, u64>(
            &mut gen,
            case.low,
            case.high,
            case.values,
            case.size.is_none(),
        ),
    }
    gen.bit_generator().check_state(&case.final_state);
}

fn dispatch_integer_case<B: TestBg>(case: &IntegerCase) {
    run_integer_case_typed::<B>(case);
}

#[test]
fn generator_integers_match_numpy() {
    for case in INTEGERS {
        match case.bg {
            Mt19937 => dispatch_integer_case::<MT19937>(case),
            Philox => dispatch_integer_case::<Philox>(case),
            Sfc64 => dispatch_integer_case::<SFC64>(case),
            Pcg64Dxsm => dispatch_integer_case::<PCG64DXSM>(case),
            Pcg64 => dispatch_integer_case::<PCG64>(case),
        }
    }
}

fn run_cache_call<B: TestBg>(gen: &mut Generator<B>, mt: bool, call: &CacheCall) {
    match call.kind {
        CacheKind::Raw { count, values } => {
            assert_eq!(count, values.len());
            for (i, &expected) in values.iter().enumerate() {
                let got = if mt {
                    gen.bit_generator_mut().next_u32() as u64
                } else {
                    gen.bit_generator_mut().next_u64()
                };
                assert_eq!(got, expected, "{} raw[{i}]", call.label);
            }
        }
        CacheKind::Float32 { values } => {
            let mut out = vec![0.0f32; values.len()];
            gen.random_f32(&mut out);
            for (i, (&expected, got)) in values.iter().zip(out.iter()).enumerate() {
                assert_eq!(got.to_bits(), expected, "{} f32[{i}]", call.label);
            }
        }
        CacheKind::Float64 { values } => {
            let mut out = vec![0.0f64; values.len()];
            gen.random(&mut out);
            for (i, (&expected, got)) in values.iter().zip(out.iter()).enumerate() {
                assert_eq!(got.to_bits(), expected, "{} f64[{i}]", call.label);
            }
        }
        CacheKind::Integers {
            low,
            high,
            dtype,
            values,
        } => match dtype {
            Dtype::U8 => run_integers_on::<B, u8>(gen, low, high, values, false),
            Dtype::U16 => run_integers_on::<B, u16>(gen, low, high, values, false),
            Dtype::I32 => run_integers_on::<B, i32>(gen, low, high, values, false),
            Dtype::I64 => run_integers_on::<B, i64>(gen, low, high, values, false),
            Dtype::U64 => run_integers_on::<B, u64>(gen, low, high, values, false),
        },
        CacheKind::Bytes { bytes } => {
            let mut out = vec![0u8; bytes.len()];
            gen.bytes(&mut out);
            assert_eq!(out.as_slice(), bytes, "{} bytes", call.label);
        }
    }
    gen.bit_generator().check_state(&call.final_state);
}

fn dispatch_cache_case<B: TestBg>(case: &CacheCase) {
    let mt = matches!(case.bg, Mt19937);
    let mut gen = Generator::new(B::seeded(case.seed));
    for call in case.calls {
        run_cache_call(&mut gen, mt, call);
    }
}

#[test]
fn mixed_cache_sequences_match_numpy() {
    for case in CACHE_SEQUENCES {
        match case.bg {
            Mt19937 => dispatch_cache_case::<MT19937>(case),
            Philox => dispatch_cache_case::<Philox>(case),
            Sfc64 => dispatch_cache_case::<SFC64>(case),
            Pcg64Dxsm => dispatch_cache_case::<PCG64DXSM>(case),
            Pcg64 => dispatch_cache_case::<PCG64>(case),
        }
    }
}

fn dispatch_roundtrip_case<B: TestBg>(case: &RoundtripCase) {
    let mt = matches!(case.bg, Mt19937);
    let mut bg = B::seeded(case.seed);
    let mut restored = bg.restored();
    assert_eq!(restored, bg, "{} restore equality", case.label);
    for (i, &expected) in case.raw_first.iter().enumerate() {
        let got = raw_word(&mut bg, mt, if mt { 32 } else { 64 });
        assert_eq!(got, expected, "{} first[{i}]", case.label);
    }
    for (i, &expected) in case.raw_after.iter().enumerate() {
        let got = raw_word(&mut restored, mt, if mt { 32 } else { 64 });
        assert_eq!(got, expected, "{} after[{i}]", case.label);
    }
    // Restoring after draws must also continue the stream identically.
    let snapshot = bg.restored();
    assert_eq!(snapshot, bg);
    let a = raw_word(&mut bg, mt, if mt { 32 } else { 64 });
    let mut snapshot = snapshot;
    let b = raw_word(&mut snapshot, mt, if mt { 32 } else { 64 });
    assert_eq!(a, b, "{} mid-stream restore", case.label);
}

#[test]
fn state_restore_roundtrips_match_numpy() {
    for case in ROUNDTRIPS {
        match case.bg {
            Mt19937 => dispatch_roundtrip_case::<MT19937>(case),
            Philox => dispatch_roundtrip_case::<Philox>(case),
            Sfc64 => dispatch_roundtrip_case::<SFC64>(case),
            Pcg64Dxsm => dispatch_roundtrip_case::<PCG64DXSM>(case),
            Pcg64 => dispatch_roundtrip_case::<PCG64>(case),
        }
    }
}

trait AdvanceBg: TestBg {
    fn apply_advance(&mut self, case: &AdvanceCase);
}

impl AdvanceBg for Philox {
    fn apply_advance(&mut self, case: &AdvanceCase) {
        assert!(self.supports_advance());
        if case.delta_is_negative {
            self.advance_u256([u64::MAX; 4]);
        } else {
            self.advance(case.delta);
        }
    }
}

impl AdvanceBg for PCG64DXSM {
    fn apply_advance(&mut self, case: &AdvanceCase) {
        assert!(self.supports_advance());
        self.advance(case.delta);
    }
}

impl AdvanceBg for PCG64 {
    fn apply_advance(&mut self, case: &AdvanceCase) {
        assert!(self.supports_advance());
        self.advance(case.delta);
    }
}

fn dispatch_advance_case<B: AdvanceBg>(case: &AdvanceCase) {
    let mut bg = B::seeded(case.seed);
    for _ in 0..case.pre_draws {
        let _ = bg.next_u64();
    }
    bg.apply_advance(case);
    bg.check_state(&case.state_after);
    for (i, &expected) in case.raw.iter().enumerate() {
        let got = bg.next_u64();
        assert_eq!(got, expected, "{} raw[{i}]", case.label);
    }
    bg.check_state(&case.final_state);
}

#[test]
fn advance_cases_match_numpy() {
    for case in ADVANCE_CASES {
        match case.bg {
            Philox => dispatch_advance_case::<Philox>(case),
            Pcg64Dxsm => dispatch_advance_case::<PCG64DXSM>(case),
            Pcg64 => dispatch_advance_case::<PCG64>(case),
            other => panic!("unexpected advance generator {other:?}"),
        }
    }
}

#[test]
fn advance_support_matches_numpy() {
    assert!(!MT19937::new(42).supports_advance());
    assert!(!SFC64::new(42).supports_advance());
    assert!(Philox::new(42).supports_advance());
    assert!(PCG64DXSM::new(42).supports_advance());
    assert!(PCG64::new(42).supports_advance());
}

#[test]
#[should_panic(expected = "advance is not supported")]
fn mt19937_trait_advance_panics() {
    let mut bg = MT19937::new(42);
    BitGenerator::advance(&mut bg, 1);
}

#[test]
#[should_panic(expected = "advance is not supported")]
fn sfc64_trait_advance_panics() {
    let mut bg = SFC64::new(42);
    BitGenerator::advance(&mut bg, 1);
}

#[test]
fn state_constructor_validation_matches_numpy_messages() {
    let key = [0u32; 624];
    assert!(MT19937::from_state(key, 624).is_ok());
    let err = MT19937::from_state(key, 625).unwrap_err();
    assert_eq!(err, StateError::Mt19937PositionOutOfRange(625));
    assert_eq!(err.to_string(), "state position must be between 0 and 624");

    for pos in 1..=4 {
        assert!(Philox::from_state([0; 4], [0; 2], [0; 4], pos, false, 0).is_ok());
    }
    for pos in [0usize, 5, usize::MAX] {
        let err = Philox::from_state([0; 4], [0; 2], [0; 4], pos, false, 0).unwrap_err();
        assert_eq!(err, StateError::PhiloxBufferPositionOutOfRange(pos));
        assert_eq!(err.to_string(), "buffer_pos must be between 1 and 4");
    }

    assert_eq!(
        SeedSequence::<3>::from_u64(0).unwrap_err(),
        SeedError::PoolTooSmall
    );
}

#[test]
fn constructor_error_vectors_documented() {
    assert_eq!(CONSTRUCTOR_ERRORS.len(), 15);
    for case in CONSTRUCTOR_ERRORS {
        assert!(!case.expected_message.is_empty());
        match case.input_label {
            "negative_int" => {
                assert_eq!(case.expected_exception, "ValueError");
                assert_eq!(case.expected_message, "expected non-negative integer");
            }
            "float" => {
                assert_eq!(case.expected_exception, "TypeError");
                assert!(case
                    .expected_message
                    .starts_with("SeedSequence expects int or sequence of ints for entropy not"));
            }
            "string" => {
                assert_eq!(case.expected_exception, "TypeError");
                assert!(case
                    .expected_message
                    .starts_with("SeedSequence expects int or sequence of ints for entropy not"));
            }
            other => panic!("unexpected input label {other}"),
        }
        // All five generators are represented in the vector table.
        assert!(matches!(
            case.bg,
            Mt19937 | Philox | Sfc64 | Pcg64Dxsm | Pcg64
        ));
    }
    // Typed Rust constructors take u64/u128/SeedSequence, so negative ints,
    // floats, and strings are compile-time rejections rather than runtime
    // errors. Extra acceptance forms still construct cleanly:
    let empty = SeedSequence::<4>::from_entropy_values(&[]).unwrap();
    assert!(empty.entropy_words().is_empty());
    let _ = MT19937::from_seed_sequence(&empty);
    let _ = Philox::from_seed_sequence(&empty);
    let _ = SFC64::from_seed_sequence(&empty);
    let _ = PCG64DXSM::from_seed_sequence(&empty);
    let _ = PCG64::from_seed_sequence(&empty);
    let big_words = [0xffff_ffffu32; 8];
    let big = SeedSequence::<4>::from_words(&big_words, &[]).unwrap();
    let _ = MT19937::from_seed_sequence(&big);
}

#[test]
fn seed_sequence_spawn_matches_numpy() {
    // SeedSequence(1234).spawn(3)[i].generate_state(4, uint64)
    const CHILDREN_1234: [[u64; 4]; 3] = [
        [
            4985326416798289662,
            9554006706359679250,
            13128309198251491049,
            7730331571151644189,
        ],
        [
            12340588001632913040,
            9079974941787446367,
            11952120459390474322,
            2387970941920996872,
        ],
        [
            11974179010659513506,
            2119229229108960448,
            12871148772667551891,
            12632461405251572736,
        ],
    ];
    let mut root = SeedSequence::<4>::from_u128(1234).unwrap();
    assert_eq!(root.pool_size(), 4);
    assert_eq!(root.entropy_words(), &[1234]);
    assert_eq!(root.spawn_key(), &[] as &[u32]);
    assert_eq!(root.n_children_spawned(), 0);

    let children: [SeedSequence<4>; 3] = root.spawn::<3>().unwrap();
    assert_eq!(root.n_children_spawned(), 3);
    for (i, child) in children.iter().enumerate() {
        assert_eq!(child.spawn_key(), &[i as u32]);
        assert_eq!(child.n_children_spawned(), 0);
        assert_eq!(child.entropy_words(), &[1234]);
        let mut out = [0u64; 4];
        child.generate_state_u64(&mut out);
        assert_eq!(out, CHILDREN_1234[i], "child {i}");
    }

    // Subsequent spawns continue from n_children_spawned.
    let next = root.spawn_one().unwrap();
    assert_eq!(root.n_children_spawned(), 4);
    assert_eq!(next.spawn_key(), &[3]);

    let zero: [SeedSequence<4>; 0] = root.spawn::<0>().unwrap();
    assert_eq!(zero.len(), 0);
    assert_eq!(root.n_children_spawned(), 4);

    let mut out_buf: [SeedSequence<4>; 4] =
        core::array::from_fn(|_| SeedSequence::<4>::from_u64(0).unwrap());
    let mut root2 = SeedSequence::<4>::from_u128(1234).unwrap();
    root2.spawn_into(&mut out_buf).unwrap();
    assert_eq!(root2.n_children_spawned(), 4);
    for (i, child) in out_buf.iter().enumerate() {
        assert_eq!(child.spawn_key(), &[i as u32]);
    }

    // Reconstruct with n_children_spawned and continue spawning.
    let mut restored = SeedSequence::<4>::from_words_with_children(&[1234], &[], 3).unwrap();
    let child = restored.spawn_one().unwrap();
    assert_eq!(child.spawn_key(), &[3]);
    assert_eq!(restored.n_children_spawned(), 4);
    let mut restored2 = SeedSequence::<4>::from_u128(1234).unwrap();
    restored2.set_n_children_spawned(3);
    let child2 = restored2.spawn_one().unwrap();
    let mut o1 = [0u64; 4];
    let mut o2 = [0u64; 4];
    child.generate_state_u64(&mut o1);
    child2.generate_state_u64(&mut o2);
    assert_eq!(o1, o2);

    // Nested spawning: SeedSequence(42).spawn(2)[1].spawn(3)[2] has
    // spawn_key (1, 2), matching vector
    // SeedSequence(42, spawn_key=(1, 2)).generate_state(4, uint64).
    let mut root = SeedSequence::<4>::from_u128(42).unwrap();
    let first_level: [SeedSequence<4>; 2] = root.spawn::<2>().unwrap();
    let mut second = first_level[1].clone();
    let second_level: [SeedSequence<4>; 3] = second.spawn::<3>().unwrap();
    assert_eq!(second.n_children_spawned(), 3);
    assert_eq!(second_level[2].spawn_key(), &[1, 2]);
    let mut out = [0u64; 4];
    second_level[2].generate_state_u64(&mut out);
    assert_eq!(
        out,
        [
            16202474290889111654,
            13220295079852840743,
            6951136323177239173,
            18128038192051100421
        ]
    );
}

#[test]
fn seed_sequence_spawn_error_contracts() {
    // Default inline entropy capacity is 32 words; longer entropy still
    // generates state but cannot spawn without larger capacities.
    let long_words = [7u32; 33];
    let mut long = SeedSequence::<4>::from_words(&long_words, &[]).unwrap();
    assert!(!long.entropy_complete());
    assert_eq!(long.spawn_one().unwrap_err(), SpawnError::EntropyTooLong);
    assert_eq!(long.n_children_spawned(), 0);
    let empty: [SeedSequence<4>; 0] = long.spawn::<0>().unwrap();
    assert_eq!(empty.len(), 0);

    // Larger inline capacities support spawning from long entropy.
    let long_big = SeedSequence::<4, 64, 16>::from_words(&long_words, &[]).unwrap();
    let mut long_big = long_big;
    let child = long_big.spawn_one().unwrap();
    assert_eq!(child.spawn_key(), &[0]);
    assert_eq!(child.entropy_words(), &long_words[..]);

    // Default spawn-key capacity is 8 words; spawning at depth 8 fails.
    let key8 = [0u32; 8];
    let mut deep = SeedSequence::<4>::from_words(&[42], &key8).unwrap();
    assert_eq!(deep.spawn_key().len(), 8);
    assert_eq!(deep.spawn_one().unwrap_err(), SpawnError::SpawnKeyTooLong);
    assert_eq!(deep.spawn::<2>().unwrap_err(), SpawnError::SpawnKeyTooLong);

    // n_children_spawned overflow is reported instead of wrapping.
    let mut full = SeedSequence::<4>::from_words_with_children(&[42], &[], u64::MAX).unwrap();
    assert_eq!(full.spawn_one().unwrap_err(), SpawnError::TooManyChildren);
    assert_eq!(full.n_children_spawned(), u64::MAX);
}
