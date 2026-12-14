//! Bit generator abstraction used by `Generator`.
//!
//! Reference: NumPy 2.5.5 `numpy/random/bit_generator.pyx` (`BitGenerator`
//! and the `bitgen_t` function table in `numpy/random/src/distributions/`).
//!
//! The trait captures what NumPy's distribution layer needs from a bit
//! generator: raw 64- and 32-bit draws, the `next_double` conversion (which
//! differs for legacy MT19937), the cached-high-half fields used by the
//! 32-bit output path, and `advance` where NumPy supports it.

use core::fmt;

/// Error returned when reconstructing a bit generator from invalid raw state.
///
/// The variants mirror the `ValueError` checks in NumPy 2.5.5's state
/// setters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateError {
    /// `MT19937` state position must be between 0 and 624 (inclusive).
    Mt19937PositionOutOfRange(usize),
    /// `Philox` buffer position must be between 1 and 4 (inclusive).
    PhiloxBufferPositionOutOfRange(usize),
}

impl fmt::Display for StateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StateError::Mt19937PositionOutOfRange(_) => {
                f.write_str("state position must be between 0 and 624")
            }
            StateError::PhiloxBufferPositionOutOfRange(_) => {
                f.write_str("buffer_pos must be between 1 and 4")
            }
        }
    }
}

/// Common interface implemented by bit generators usable with
/// [`crate::Generator`].
///
/// Mirrors the function-pointer table (`bitgen_t`) NumPy's `Generator`
/// receives from a `BitGenerator`. Implementations must reproduce NumPy's
/// stream behavior, including the 32-bit cache semantics (`next_u32`
/// splitting one 64-bit draw into low then high halves, reflected by
/// `has_uint32`/`uinteger`).
///
/// `next_double` has a default matching NumPy's 64-bit
/// `((next_u64 >> 11) * 2^-53)` conversion; `MT19937` overrides it with the
/// legacy split 53-bit formula.
///
/// NumPy 2.5.5 only exposes `advance` on `PCG64`, `PCG64DXSM`, and `Philox`
/// (not `MT19937` or `SFC64`). To keep existing `BitGenerator::advance`
/// callers source-compatible, `advance` remains a trait method with the same
/// signature: generators without NumPy `advance` support leave the provided
/// default, which panics with a clear message, and report
/// `supports_advance() == false`; they also intentionally have no inherent
/// `advance` method.
pub trait BitGenerator {
    /// Next raw 64-bit output.
    fn next_u64(&mut self) -> u64;

    /// Next raw 32-bit output.
    fn next_u32(&mut self) -> u32;

    /// Whether `uinteger` currently holds a cached 32-bit half.
    fn has_uint32(&self) -> bool;

    /// Cached high 32-bit half from the preceding `next_u32` split.
    fn uinteger(&self) -> u32;

    /// Next raw double in `[0, 1)` using NumPy's `next_double` for this
    /// generator.
    #[inline]
    fn next_double(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
    }

    /// Whether this generator supports NumPy's `advance` operation.
    fn supports_advance(&self) -> bool {
        false
    }

    /// Advance the generator by `delta` steps.
    ///
    /// The default implementation panics for generators where NumPy 2.5.5
    /// has no `advance` method (`MT19937` and `SFC64`). Prefer calling the
    /// inherent `advance` method on generators that provide one, or check
    /// [`BitGenerator::supports_advance`] first.
    fn advance(&mut self, _delta: u128) {
        panic!("advance is not supported by this bit generator in NumPy 2.5.5")
    }
}
