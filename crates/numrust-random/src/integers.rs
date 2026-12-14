//! NumPy-compatible bounded integer sampling.
//!
//! Reference: NumPy 2.5.5 `numpy/random/src/distributions/distributions.c`
//! (`random_bounded_*_fill`, Lemire/masked helpers, buffered 8/16-bit draws)
//! and `numpy/random/_bounded_integers.pyx.in` (`_rand_<dtype>`).
//!
//! `Generator.integers(..., dtype=<dtype>)` selects a sampling width from the
//! output dtype:
//!
//! * `uint8`/`int8`: buffered 8-bit draws packed four per `next_u32`.
//! * `uint16`/`int16`: buffered 16-bit draws packed two per `next_u32`.
//! * `uint32`/`int32`: `next_u32` directly.
//! * `uint64`/`int64`: `random_bounded_uint64`, which falls back to 32-bit
//!   draws when the inclusive range width `rng <= u32::MAX`.
//!
//! Signed dtypes reinterpret the same raw unsigned bits as two's complement;
//! the closed-interval offset/width computation wraps at the dtype width.
//! All buffer state for 8/16-bit fills is local to one fill call, as in
//! NumPy's `random_bounded_uint{8,16}_fill`.

use crate::bit_generator::BitGenerator;
use crate::pcg64::PCG64;

/// Error returned by `integers_u64` for invalid bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundedError {
    /// `low >= high` for the half-open range `[low, high)`.
    EmptyRange,
    /// `high` exceeds `2^64`, which cannot be represented as a uint64 range
    /// endpoint for this API.
    HighTooLarge,
}

/// Error returned by [`crate::Generator::integers`] for invalid bounds.
///
/// The variants mirror the three `ValueError` conditions raised by NumPy
/// 2.5.5 when validating scalar `low`/`high` for a dtype.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntegerError {
    /// `low` is below the smallest value representable by the dtype.
    LowOutOfBounds,
    /// `high` (minus one when `endpoint` is false) is above the largest value
    /// representable by the dtype.
    HighOutOfBounds,
    /// The resulting interval is empty (e.g. `low >= high` for a half-open
    /// interval, or `low > high` for `endpoint = true`).
    EmptyRange,
}

/// Integer dtypes supported by [`crate::Generator::integers`].
///
/// Implemented for `u8`, `u16`, `u32`, `u64`, `i8`, `i16`, `i32`, and `i64`.
pub trait Integer: Copy + Sized {
    /// NumPy dtype name (`"uint8"`, `"int64"`, ...).
    const DTYPE_NAME: &'static str;

    #[doc(hidden)]
    const BITS: u32;

    #[doc(hidden)]
    const MIN_BOUND: i128;

    #[doc(hidden)]
    const MAX_BOUND: i128;

    #[doc(hidden)]
    fn from_unsigned_bits(bits: u64) -> Self;
}

macro_rules! impl_integer {
    ($t:ty, $raw:ty, $bits:expr, $min:expr, $max:expr) => {
        impl Integer for $t {
            const DTYPE_NAME: &'static str = stringify!($t);
            const BITS: u32 = $bits;
            const MIN_BOUND: i128 = $min;
            const MAX_BOUND: i128 = $max;

            #[inline]
            fn from_unsigned_bits(bits: u64) -> Self {
                bits as $raw as $t
            }
        }
    };
}

impl_integer!(u8, u8, 8, 0, u8::MAX as i128);
impl_integer!(u16, u16, 16, 0, u16::MAX as i128);
impl_integer!(u32, u32, 32, 0, u32::MAX as i128);
impl_integer!(u64, u64, 64, 0, u64::MAX as i128);
impl_integer!(i8, u8, 8, i8::MIN as i128, i8::MAX as i128);
impl_integer!(i16, u16, 16, i16::MIN as i128, i16::MAX as i128);
impl_integer!(i32, u32, 32, i32::MIN as i128, i32::MAX as i128);
impl_integer!(i64, u64, 64, i64::MIN as i128, i64::MAX as i128);

#[inline]
pub(crate) fn gen_mask(max: u64) -> u64 {
    let mut mask = max;
    mask |= mask >> 1;
    mask |= mask >> 2;
    mask |= mask >> 4;
    mask |= mask >> 8;
    mask |= mask >> 16;
    mask |= mask >> 32;
    mask
}

/// `buffered_uint16`: consume a 32-bit draw and expose two 16-bit halves
/// (low half first), tracking the local buffer count across one fill call.
#[inline]
fn buffered_u16<B: BitGenerator>(bitgen: &mut B, bcnt: &mut u32, buf: &mut u32) -> u16 {
    if *bcnt == 0 {
        *buf = bitgen.next_u32();
        *bcnt = 1;
    } else {
        *buf >>= 16;
        *bcnt -= 1;
    }
    *buf as u16
}

/// `buffered_uint8`: consume a 32-bit draw and expose four 8-bit values
/// (least-significant byte first), tracking the local count across one fill.
#[inline]
fn buffered_u8<B: BitGenerator>(bitgen: &mut B, bcnt: &mut u32, buf: &mut u32) -> u8 {
    if *bcnt == 0 {
        *buf = bitgen.next_u32();
        *bcnt = 3;
    } else {
        *buf >>= 8;
        *bcnt -= 1;
    }
    *buf as u8
}

#[inline]
fn bounded_masked_u32<B: BitGenerator>(bitgen: &mut B, rng: u32, mask: u32) -> u32 {
    loop {
        let val = bitgen.next_u32() & mask;
        if val <= rng {
            return val;
        }
    }
}

/// Lemire rejection sampling on 32-bit draws. Caller guarantees `rng != u32::MAX`.
#[inline]
fn bounded_lemire_u32<B: BitGenerator>(bitgen: &mut B, rng: u32) -> u32 {
    let rng_excl = rng as u64 + 1;
    let mut m = (bitgen.next_u32() as u64) * rng_excl;
    let mut leftover = (m & 0xFFFF_FFFF) as u32;
    if leftover < rng_excl as u32 {
        let threshold = (u32::MAX - rng) % (rng_excl as u32);
        while leftover < threshold {
            m = (bitgen.next_u32() as u64) * rng_excl;
            leftover = (m & 0xFFFF_FFFF) as u32;
        }
    }
    (m >> 32) as u32
}

#[inline]
fn bounded_masked_u64<B: BitGenerator>(bitgen: &mut B, rng: u64, mask: u64) -> u64 {
    loop {
        let val = bitgen.next_u64() & mask;
        if val <= rng {
            return val;
        }
    }
}

/// Lemire rejection sampling on 64-bit draws. Caller guarantees `rng != u64::MAX`.
#[inline]
fn bounded_lemire_u64<B: BitGenerator>(bitgen: &mut B, rng: u64) -> u64 {
    let rng_excl = rng + 1;
    let mut m = (bitgen.next_u64() as u128) * (rng_excl as u128);
    let mut leftover = m as u64;
    if leftover < rng_excl {
        let threshold = (u64::MAX - rng) % rng_excl;
        while leftover < threshold {
            m = (bitgen.next_u64() as u128) * (rng_excl as u128);
            leftover = m as u64;
        }
    }
    (m >> 64) as u64
}

#[inline]
fn masked_u8<B: BitGenerator>(
    bitgen: &mut B,
    rng: u8,
    mask: u8,
    bcnt: &mut u32,
    buf: &mut u32,
) -> u8 {
    loop {
        let val = buffered_u8(bitgen, bcnt, buf) & mask;
        if val <= rng {
            return val;
        }
    }
}

#[inline]
fn lemire_u8<B: BitGenerator>(bitgen: &mut B, rng: u8, bcnt: &mut u32, buf: &mut u32) -> u8 {
    let rng_excl = rng as u16 + 1;
    let mut m = (buffered_u8(bitgen, bcnt, buf) as u16) * rng_excl;
    let mut leftover = (m & 0xFF) as u8;
    if leftover < rng_excl as u8 {
        let threshold = (u8::MAX - rng) % (rng_excl as u8);
        while leftover < threshold {
            m = (buffered_u8(bitgen, bcnt, buf) as u16) * rng_excl;
            leftover = (m & 0xFF) as u8;
        }
    }
    (m >> 8) as u8
}

#[inline]
fn masked_u16<B: BitGenerator>(
    bitgen: &mut B,
    rng: u16,
    mask: u16,
    bcnt: &mut u32,
    buf: &mut u32,
) -> u16 {
    loop {
        let val = buffered_u16(bitgen, bcnt, buf) & mask;
        if val <= rng {
            return val;
        }
    }
}

#[inline]
fn lemire_u16<B: BitGenerator>(bitgen: &mut B, rng: u16, bcnt: &mut u32, buf: &mut u32) -> u16 {
    let rng_excl = rng as u32 + 1;
    let mut m = (buffered_u16(bitgen, bcnt, buf) as u32) * rng_excl;
    let mut leftover = (m & 0xFFFF) as u16;
    if leftover < rng_excl as u16 {
        let threshold = (u16::MAX - rng) % (rng_excl as u16);
        while leftover < threshold {
            m = (buffered_u16(bitgen, bcnt, buf) as u32) * rng_excl;
            leftover = (m & 0xFFFF) as u16;
        }
    }
    (m >> 16) as u16
}

/// One value in the inclusive interval `[off, off + rng]`, matching NumPy's
/// `random_bounded_uint64`.
pub(crate) fn next_bounded_uint64<B: BitGenerator>(
    bitgen: &mut B,
    off: u64,
    rng: u64,
    use_masked: bool,
) -> u64 {
    if rng == 0 {
        off
    } else if rng <= 0xFFFF_FFFF {
        if rng == 0xFFFF_FFFF {
            return off.wrapping_add(bitgen.next_u32() as u64);
        }
        let value = if use_masked {
            let mask = gen_mask(rng) as u32;
            bounded_masked_u32(bitgen, rng as u32, mask)
        } else {
            bounded_lemire_u32(bitgen, rng as u32)
        };
        off.wrapping_add(value as u64)
    } else if rng == u64::MAX {
        off.wrapping_add(bitgen.next_u64())
    } else if use_masked {
        let mask = gen_mask(rng);
        off.wrapping_add(bounded_masked_u64(bitgen, rng, mask))
    } else {
        off.wrapping_add(bounded_lemire_u64(bitgen, rng))
    }
}

/// Fill `out` with values in `[off, off + rng]` inclusive, matching NumPy's
/// `random_bounded_uint64_fill`.
pub(crate) fn fill_bounded_uint64<B: BitGenerator>(
    bitgen: &mut B,
    off: u64,
    rng: u64,
    out: &mut [u64],
    use_masked: bool,
) {
    if rng == 0 {
        out.fill(off);
        return;
    }
    for slot in out.iter_mut() {
        *slot = next_bounded_uint64(bitgen, off, rng, use_masked);
    }
}

/// Validate scalar bounds and return `(off, rng)` for the closed interval
/// `[off, off + rng]` at the dtype's unsigned width, mirroring
/// `_rand_<dtype>` in `_bounded_integers.pyx.in`.
fn resolve_bounds<T: Integer>(
    low: i128,
    high: Option<i128>,
    endpoint: bool,
) -> Result<(u64, u64), IntegerError> {
    let (low, high) = match high {
        None => (0i128, low),
        Some(high) => (low, high),
    };
    let closed_high = if endpoint { high } else { high - 1 };
    if low < T::MIN_BOUND {
        return Err(IntegerError::LowOutOfBounds);
    }
    if closed_high > T::MAX_BOUND {
        return Err(IntegerError::HighOutOfBounds);
    }
    if low > closed_high {
        return Err(IntegerError::EmptyRange);
    }
    let rng = (closed_high - low) as u64;
    let off = low as u64;
    Ok((off, rng))
}

fn fill_u8<B: BitGenerator, T: Integer>(
    bitgen: &mut B,
    off: u8,
    rng: u8,
    out: &mut [T],
    use_masked: bool,
) {
    if rng == 0 {
        for slot in out.iter_mut() {
            *slot = T::from_unsigned_bits(off as u64);
        }
        return;
    }
    let mut buf = 0u32;
    let mut bcnt = 0u32;
    if rng == u8::MAX {
        for slot in out.iter_mut() {
            let val = off.wrapping_add(buffered_u8(bitgen, &mut bcnt, &mut buf));
            *slot = T::from_unsigned_bits(val as u64);
        }
        return;
    }
    let mask = gen_mask(rng as u64) as u8;
    for slot in out.iter_mut() {
        let val = if use_masked {
            off.wrapping_add(masked_u8(bitgen, rng, mask, &mut bcnt, &mut buf))
        } else {
            off.wrapping_add(lemire_u8(bitgen, rng, &mut bcnt, &mut buf))
        };
        *slot = T::from_unsigned_bits(val as u64);
    }
}

fn fill_u16<B: BitGenerator, T: Integer>(
    bitgen: &mut B,
    off: u16,
    rng: u16,
    out: &mut [T],
    use_masked: bool,
) {
    if rng == 0 {
        for slot in out.iter_mut() {
            *slot = T::from_unsigned_bits(off as u64);
        }
        return;
    }
    let mut buf = 0u32;
    let mut bcnt = 0u32;
    if rng == u16::MAX {
        for slot in out.iter_mut() {
            let val = off.wrapping_add(buffered_u16(bitgen, &mut bcnt, &mut buf));
            *slot = T::from_unsigned_bits(val as u64);
        }
        return;
    }
    let mask = gen_mask(rng as u64) as u16;
    for slot in out.iter_mut() {
        let val = if use_masked {
            off.wrapping_add(masked_u16(bitgen, rng, mask, &mut bcnt, &mut buf))
        } else {
            off.wrapping_add(lemire_u16(bitgen, rng, &mut bcnt, &mut buf))
        };
        *slot = T::from_unsigned_bits(val as u64);
    }
}

fn fill_u32<B: BitGenerator, T: Integer>(
    bitgen: &mut B,
    off: u32,
    rng: u32,
    out: &mut [T],
    use_masked: bool,
) {
    if rng == 0 {
        for slot in out.iter_mut() {
            *slot = T::from_unsigned_bits(off as u64);
        }
        return;
    }
    if rng == u32::MAX {
        for slot in out.iter_mut() {
            let val = off.wrapping_add(bitgen.next_u32());
            *slot = T::from_unsigned_bits(val as u64);
        }
        return;
    }
    let mask = gen_mask(rng as u64) as u32;
    for slot in out.iter_mut() {
        let val = if use_masked {
            off.wrapping_add(bounded_masked_u32(bitgen, rng, mask))
        } else {
            off.wrapping_add(bounded_lemire_u32(bitgen, rng))
        };
        *slot = T::from_unsigned_bits(val as u64);
    }
}

fn fill_u64<B: BitGenerator, T: Integer>(
    bitgen: &mut B,
    off: u64,
    rng: u64,
    out: &mut [T],
    use_masked: bool,
) {
    if rng == 0 {
        for slot in out.iter_mut() {
            *slot = T::from_unsigned_bits(off);
        }
        return;
    }
    for slot in out.iter_mut() {
        let val = next_bounded_uint64(bitgen, off, rng, use_masked);
        *slot = T::from_unsigned_bits(val);
    }
}

/// Core dtype-dispatched bounded fill used by `Generator::integers`.
pub(crate) fn fill_bounded<T: Integer, B: BitGenerator>(
    bitgen: &mut B,
    low: i128,
    high: Option<i128>,
    out: &mut [T],
    endpoint: bool,
    use_masked: bool,
) -> Result<(), IntegerError> {
    let (off, rng) = resolve_bounds::<T>(low, high, endpoint)?;
    match T::BITS {
        8 => fill_u8(bitgen, off as u8, rng as u8, out, use_masked),
        16 => fill_u16(bitgen, off as u16, rng as u16, out, use_masked),
        32 => fill_u32(bitgen, off as u32, rng as u32, out, use_masked),
        64 => fill_u64(bitgen, off, rng, out, use_masked),
        _ => unreachable!("Integer implementations use 8, 16, 32, or 64 bits"),
    }
    Ok(())
}

impl PCG64 {
    /// One value in the inclusive interval `[off, off + rng]`, matching
    /// NumPy's `random_bounded_uint64`.
    pub fn next_bounded_u64(&mut self, off: u64, rng: u64, use_masked: bool) -> u64 {
        next_bounded_uint64(self, off, rng, use_masked)
    }

    /// Fill `out` with values in `[off, off + rng]` inclusive, matching
    /// NumPy's `random_bounded_uint64_fill`.
    pub fn fill_bounded_u64(&mut self, off: u64, rng: u64, out: &mut [u64], use_masked: bool) {
        fill_bounded_uint64(self, off, rng, out, use_masked);
    }

    /// Fill `out` like `Generator.integers(low, high, size=len(out), dtype=np.uint64)`
    /// with default `endpoint=False` and `use_masked=false`.
    ///
    /// `high_exclusive` may be up to `1 << 64`; the range is `[low, high_exclusive)`.
    pub fn integers_u64(
        &mut self,
        low: u64,
        high_exclusive: u128,
        out: &mut [u64],
        use_masked: bool,
    ) -> Result<(), BoundedError> {
        if high_exclusive > (1u128 << 64) {
            return Err(BoundedError::HighTooLarge);
        }
        if high_exclusive <= low as u128 {
            return Err(BoundedError::EmptyRange);
        }
        let closed_high = high_exclusive - 1;
        let rng = (closed_high - low as u128) as u64;
        self.fill_bounded_u64(low, rng, out, use_masked);
        Ok(())
    }

    /// Scalar form of `integers_u64`: one value in `[low, high_exclusive)`.
    pub fn integer_u64(
        &mut self,
        low: u64,
        high_exclusive: u128,
        use_masked: bool,
    ) -> Result<u64, BoundedError> {
        let mut out = [0u64; 1];
        self.integers_u64(low, high_exclusive, &mut out, use_masked)?;
        Ok(out[0])
    }
}
