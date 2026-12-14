//! NumPy-compatible bounded integer sampling for `PCG64`.
//!
//! Reference: `numpy/random/src/distributions/distributions.c`
//! (`random_bounded_uint64_fill` and its Lemire/masked helpers) and
//! `numpy/random/_bounded_integers.pyx.in` (`_rand_uint64`).
//!
//! `Generator.integers(..., dtype=np.uint64)` uses the `uint64` path with
//! `use_masked=false` (Lemire's method). For ranges whose inclusive width
//! `rng <= u32::MAX`, NumPy draws from `next_uint32` rather than `next_u64`,
//! including PCG64's low/high 32-bit cache. This module reproduces those
//! branches so the output stream matches NumPy bit-for-bit.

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

#[inline]
fn gen_mask(max: u64) -> u64 {
    let mut mask = max;
    mask |= mask >> 1;
    mask |= mask >> 2;
    mask |= mask >> 4;
    mask |= mask >> 8;
    mask |= mask >> 16;
    mask |= mask >> 32;
    mask
}

impl PCG64 {
    /// Masked rejection sampling on 32-bit draws (`buffered_bounded_masked_uint32`).
    #[inline]
    fn bounded_masked_u32(&mut self, rng: u32, mask: u32) -> u32 {
        loop {
            let val = self.next_u32() & mask;
            if val <= rng {
                return val;
            }
        }
    }

    /// Lemire rejection sampling on 32-bit draws (`buffered_bounded_lemire_uint32`).
    ///
    /// Caller guarantees `rng != u32::MAX` (that case is handled by the caller
    /// by returning `next_u32` directly).
    #[inline]
    fn bounded_lemire_u32(&mut self, rng: u32) -> u32 {
        let rng_excl = rng as u64 + 1;
        let mut m = (self.next_u32() as u64) * rng_excl;
        let mut leftover = (m & 0xFFFF_FFFF) as u32;
        if leftover < rng_excl as u32 {
            let threshold = (u32::MAX - rng) % (rng_excl as u32);
            while leftover < threshold {
                m = (self.next_u32() as u64) * rng_excl;
                leftover = (m & 0xFFFF_FFFF) as u32;
            }
        }
        (m >> 32) as u32
    }

    /// Masked rejection sampling on 64-bit draws (`bounded_masked_uint64`).
    #[inline]
    fn bounded_masked_u64(&mut self, rng: u64, mask: u64) -> u64 {
        loop {
            let val = self.next_u64() & mask;
            if val <= rng {
                return val;
            }
        }
    }

    /// Lemire rejection sampling on 64-bit draws (`bounded_lemire_uint64`).
    ///
    /// Caller guarantees `rng != u64::MAX`.
    #[inline]
    fn bounded_lemire_u64(&mut self, rng: u64) -> u64 {
        let rng_excl = rng + 1;
        let mut m = (self.next_u64() as u128) * (rng_excl as u128);
        let mut leftover = m as u64;
        if leftover < rng_excl {
            let threshold = (u64::MAX - rng) % rng_excl;
            while leftover < threshold {
                m = (self.next_u64() as u128) * (rng_excl as u128);
                leftover = m as u64;
            }
        }
        (m >> 64) as u64
    }

    /// One value in the inclusive interval `[off, off + rng]`, matching
    /// NumPy's `random_bounded_uint64`.
    pub fn next_bounded_u64(&mut self, off: u64, rng: u64, use_masked: bool) -> u64 {
        if rng == 0 {
            off
        } else if rng <= 0xFFFF_FFFF {
            if rng == 0xFFFF_FFFF {
                return off.wrapping_add(self.next_u32() as u64);
            }
            let value = if use_masked {
                let mask = gen_mask(rng) as u32;
                self.bounded_masked_u32(rng as u32, mask)
            } else {
                self.bounded_lemire_u32(rng as u32)
            };
            off.wrapping_add(value as u64)
        } else if rng == u64::MAX {
            off.wrapping_add(self.next_u64())
        } else if use_masked {
            let mask = gen_mask(rng);
            off.wrapping_add(self.bounded_masked_u64(rng, mask))
        } else {
            off.wrapping_add(self.bounded_lemire_u64(rng))
        }
    }

    /// Fill `out` with values in `[off, off + rng]` inclusive, matching
    /// NumPy's `random_bounded_uint64_fill`.
    pub fn fill_bounded_u64(&mut self, off: u64, rng: u64, out: &mut [u64], use_masked: bool) {
        if rng == 0 {
            out.fill(off);
            return;
        }
        for slot in out.iter_mut() {
            *slot = self.next_bounded_u64(off, rng, use_masked);
        }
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
