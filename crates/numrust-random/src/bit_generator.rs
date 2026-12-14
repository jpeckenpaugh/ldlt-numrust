//! Bit generator abstraction used by `Generator`.
//!
//! Reference: NumPy 2.5.5 `numpy/random/bit_generator.pyx` (`BitGenerator`
//! and the `bitgen_t` function table in `numpy/random/src/distributions/`).
//!
//! The trait captures exactly what NumPy's distribution layer needs from a
//! bit generator: raw 64- and 32-bit draws, the cached-high-half fields used
//! by the 32-bit output path, and `advance`.

/// Common interface implemented by bit generators usable with
/// [`crate::Generator`].
///
/// Mirrors the function-pointer table (`bitgen_t`) NumPy's `Generator`
/// receives from a `BitGenerator`. Implementations must reproduce NumPy's
/// stream behavior, including the 32-bit cache semantics (`next_u32`
/// splitting one 64-bit draw into low then high halves, reflected by
/// `has_uint32`/`uinteger`).
pub trait BitGenerator {
    /// Next raw 64-bit output.
    fn next_u64(&mut self) -> u64;

    /// Next raw 32-bit output.
    fn next_u32(&mut self) -> u32;

    /// Whether `uinteger` currently holds a cached 32-bit half.
    fn has_uint32(&self) -> bool;

    /// Cached high 32-bit half from the preceding `next_u32` split.
    fn uinteger(&self) -> u32;

    /// Advance the generator by `delta` steps.
    fn advance(&mut self, delta: u128);
}
