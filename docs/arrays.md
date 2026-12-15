# Arrays, dtypes, and ufuncs

This page covers the core dtype system (`numrust-core`), array/view semantics
(`numrust-array`), and ufunc/reduction/sorting operations (`numrust-ufunc`).
All three are part of the facade's default features (`core`, `array`, `ufunc`)
and re-exported at the `numrust` root.

## Core dtypes (`numrust-core`)

Reference: NumPy 2.5.5 `numpy/_core` dtype/promotion/casting semantics and the
pinned `tools/numpy_oracle/vectors/promotion.json` oracle.

### Supported dtypes

14 dtypes are represented by `DType`:

| Kind | DTypes |
|---|---|
| Boolean | `bool` |
| Signed integers | `int8`, `int16`, `int32`, `int64` |
| Unsigned integers | `uint8`, `uint16`, `uint32`, `uint64` |
| Floating point | `float16`, `float32`, `float64` |
| Complex | `complex64`, `complex128` |

`DType` exposes `ALL` (14 entries), `name()`, `from_name()`, `kind()`,
`size()`, `alignment()`, `bits()`, predicate helpers (`is_bool`, `is_integer`,
`is_signed_int`, `is_unsigned_int`, `is_float`, `is_complex`, `is_real`),
`component_dtype()`, `int_info()`, and `float_info()`.

`IntInfo` and `FloatInfo` carry exact `iinfo`/`finfo` bounds: integer min/max,
and floating min/max/eps/epsneg/tiny/smallest_normal/smallest_subnormal/
resolution as exact IEEE values (including `float16`).

Rust scalar types map to dtypes through `Element`/`NumPyScalar`: `bool`, `i8`
… `i64`, `u8` … `u64`, `f32`, `f64`, `Float16`, and `Complex64`/`Complex128`
(`Complex<T>`). `Float16` provides software half-precision conversion; complex
types provide arithmetic helpers used by promotion and linear algebra. `Scalar`
is a dynamically typed NumPy scalar enum for value-level casting tables;
`to_scalar()`/`from_scalar()` bridge static Rust values and `Scalar`.

### Promotion and NEP 50

- **Strong binary promotion:** `promote(a, b)` matches NumPy 2.5.5
  `np.result_type(dtype(a), dtype(b))` for all 196 ordered pairs across the
  14-dtype lattice.
- **Multi-argument promotion:** `result_type(&[DType])` matches NumPy 2.5.5 for
  all 2,744 ordered triples. NumPy 2.5.5's multi-argument promotion is **not
  associative** for 14 of the 2,744 triples (for example `(int8, uint8,
  float16) -> float16`, whereas `promote(promote(int8, uint8), float16) ->
  float32`). Use `result_type` for three or more dtypes; `promote` is the exact
  binary operation. `promote3(a, b, c)` is also provided.
- **NEP 50 weak scalars:** `WeakScalar::{Bool, Int, Float, Complex}` (Python
  `int` modeled within `i128`; `Complex` is an extension beyond the oracle's
  bool/int/float records), `WeakScalarKind`, `result_type_scalar`,
  `result_type_scalar_kind`, `resolve_binary_weak_dtype`,
  `check_weak_scalar_fits`, and `min_scalar_type` families
  (`min_scalar_type_int`, `min_scalar_type_uint`, `min_scalar_type_float`).
  Python scalars never force a strong dtype upgrade by themselves: for example
  `int8` with a Python int stays `int8`, `float32` with a Python float stays
  `float32`, and `bool` with a Python int promotes to `int64`.
- **Strict scalar construction:** `convert_weak_scalar` returns `ConvertError`
  with `ErrorKind::{Overflow, Value, Type}` matching NumPy constructor errors
  (for example `IntOutOfRange` → `Python integer <n> out of bounds for <dtype>`,
  `FloatNaNToInt`, `FloatInfinityToInt`, `FloatOutOfRangeToInt`,
  `ComplexToInt`, `ComplexToFloat`). Out-of-range Python integer scalars in
  arithmetic return errors; in-range arithmetic overflow wraps modulo the dtype
  width.

### Casting and conversions

- `CastMode::{No, Equiv, Safe, SameKind, Unsafe}` with `name()`/`from_name()`
  and `ALL` in permissiveness order; `can_cast(from, to, mode)` matches all 784
  oracle `np.can_cast` checks.
- `cast_scalar(value, to) -> CastResult` implements value-level conversion for
  all 196 dtype pairs (1,204 oracle conversions). Integer narrowing wraps; float
  to integer truncates toward zero and uses the saturating contract described
  below.
- `CastResult` carries the converted `Scalar` and `CastWarnings` bits:
  `INVALID_VALUE` (`"invalid value encountered in cast"`), `OVERFLOW`
  (`"overflow encountered in cast"`), and `COMPLEX_TO_REAL`. Warning messages
  match NumPy's text as constants.
- **Float→integer contract (145 platform-specific oracle conversions):**
  NumPy's out-of-range float/complex-to-integer `astype` sentinel values and
  warnings are pinned to the canonical arm64 build and can vary across
  architectures/SIMD paths. `numrust` defines a documented saturating contract:
  truncate toward zero, NaN → 0, ±inf and out-of-range finite values saturate
  to the target min/max, with `INVALID_VALUE` warnings. All other conversions
  match the oracle exactly; unsigned-integer target pairs additionally emit
  `INVALID_VALUE` alongside the oracle's warning behavior (the four
  float/complex → unsigned integer pairs are the only warning-set divergence).

## Arrays and views (`numrust-array`)

The default build uses only `core` + `numrust-core` and never allocates.

- **`Shape`** — inline dimension list up to `MAX_RANK` = 16, with checked
  construction, `ndim`, `size`, `as_slice`, and shape-to-flat-size helpers.
- **`Strides`** — signed element strides in C or Fortran order, including
  negative, zero (broadcast), or arbitrary element strides.
- **`ArrayView` / `ArrayViewMut`** — safe borrowed views over slices with
  checked offset arithmetic, positive/negative/zero/arbitrary strides, row-major
  iterators (`ArrayViewIter`), and contiguous checks.
- **Basic indexing/slicing (`SliceSpec`)** — integer indices (negative counts
  from end), slices with optional/negative steps, `NewAxis` (`None`), and
  `Ellipsis` (`...`), for 1-D/2-D/3-D and general rank. Error messages match
  pinned NumPy contracts (out-of-bounds/too-many-indices/step-zero). Integer
  array (fancy) indexing and boolean masks are **not** implemented.
- **Broadcasting** — `broadcast_shapes`/`broadcast_shape` (right-aligned
  dimension combination, size-1 stretching, 0-d and size-0 rules with NumPy
  error messages), zero-stride broadcast views, broadcasting in-place
  assignment via `ArrayViewMut::copy_from`, and NumPy-cast assignment through
  `numrust-core` via `ArrayViewMut::assign_cast`.
- **Reshape/transpose** — non-copying reshape for contiguous C/F views,
  `transpose`, `transposed`, and `swapaxes`.
- **`ArrayD`** — owned contiguous dynamic-dimensional array, available only
  with the `alloc` feature (`numrust-array/alloc`, enabled through the facade
  `alloc` feature). Without `alloc`, use borrowed views over caller arrays.

```rust
use numrust_array::{ArrayView, ArrayViewMut};
use numrust_ufunc::add;

let a = [1i8, 2];
let b = [3i8, 4];
let mut out = [0i8; 2];
let av = ArrayView::from_slice(&a, &[2]).unwrap();
let bv = ArrayView::from_slice(&b, &[2]).unwrap();
let ov = ArrayViewMut::from_slice(&mut out, &[2]).unwrap();
add(av, bv, ov).unwrap();
assert_eq!(out, [4, 6]);
```

## Ufuncs, reductions, and sorting (`numrust-ufunc`)

Every operation writes into caller-provided buffers (`ArrayViewMut` or slices)
whose shape and dtype are validated against the NumPy result; a wrong output
dtype gives `UfuncError::OutputDtypeMismatch`, wrong shape
`OutputShapeMismatch`, short scratch `BufferTooSmall`. Generic scalar kernels
are selected through `numrust-core`'s `NumPyScalar`; the output scalar type
selects the exact NumPy result dtype.

### Ufuncs

- **Binary:** `add`, `subtract`, `multiply`, `true_divide`, `floor_divide`,
  `remainder`, `power`, `equal`, `not_equal`, `less`, `less_equal`, `greater`,
  `greater_equal`, `bitwise_and`, `bitwise_or`, `bitwise_xor`, `logical_and`,
  `logical_or`, plus generic `binary(BinaryOp::*)`.
- **Unary:** `negative`, `absolute`, `invert`, `logical_not`, plus generic
  `unary(UnaryOp::*)`.
- **Dtypes:** all unary/binary ufuncs cover `bool`, every signed/unsigned
  integer width, and `float32`/`float64`. `float16` works through
  promotion/loop selection and arithmetic via `f32` intermediates. Complex
  dtypes are supported where NumPy defines a loop in this crate (`add`,
  `subtract`, `multiply`, `true_divide`, `negative`, `absolute`, `equal`,
  `not_equal`, and logical ops); complex ordering, bitwise, floor-divide,
  remainder, and integer power return `UfuncError::UnsupportedInput`.
- **Semantics:** 0-d/1-d/2-d/3-d broadcasting, integer wraparound, bool
  subtract/negative errors, float bitwise errors, divide/remainder-by-zero
  values, negative integer powers rejected, NaN/±inf/±0.0 cases, NumPy
  conversion of 0-d results to scalar kind in the oracle.

### Reductions

`sum`, `prod`, `min`, `max`, `mean`, `var`, `std`, `argmin`, `argmax`, `any`,
`all`, `count_nonzero`, with `Axis::{All, Single(isize), Multiple(&[isize])}`
and `keepdims`.

- Reductions cover bool/integer/float dtypes; complex `sum`/`prod`/`mean` work,
  while complex `min`/`max`/`argmin`/`argmax`/`var`/`std` are rejected.
- Empty identities: `sum` → 0, `prod` → 1, `any` → false, `all` → true,
  `count_nonzero` → 0; `min`/`max` on an empty reduction raise exact messages;
  `argmin`/`argmax` raise on empty sequences and reject tuple axes with the
  NumPy `TypeError` message (`TupleAxisNotSupported`). Other reductions accept
  tuple axes (`DuplicateAxis` on duplicates, `AxisOutOfBounds` on out-of-range).
- NaN propagation: `sum`/`min`/`max`/`mean`/`var`/`std` propagate NaN;
  `argmin`/`argmax` return the first NaN index. Empty-axis reductions return
  empty arrays when the reduced axis is non-empty; `mean`/`var`/`std` return
  NaN with warnings suppressed.
- Float reductions rely on the crate's accumulation kernels rather than
  NumPy's SIMD/pairwise block ordering (see deferrals below).

### Sorting, `unique`, and `concat`/`stack`

- `sort`, `argsort`, and `SortKind::{Stable, Quicksort}`. NaN values sort to
  the end; stable kinds preserve equal/NaN order. Both kinds use a stable
  in-place insertion kernel matching pinned oracle tie/NaN vectors; NumPy's
  general introsort tie reordering is not reproduced outside the vectors.
- `unique(input, UniqueOptions { axis, equal_nan }, UniqueOutputs { values,
  index, inverse, counts, scratch }) -> UniqueResult`. Supports `axis` and
  `equal_nan` (default true), sorted values, and optional `return_index`,
  `return_inverse`, `return_counts` buffers; `scratch` is required for
  `axis=Some`.
- `concatenate` and `stack` over `ConcatOperand` slices with NumPy shape/rank
  validation and exact messages (`ConcatEmpty`, `StackEmpty`,
  `ConcatDimMismatch`, `ConcatRankMismatch`, etc.).

## NumPy comparison and deferred items

| Area | NumPy 2.5.5 behavior | numrust status / deviation |
|---|---|---|
| Fancy/boolean indexing | Integer-array and boolean-mask indexing | Deferred; only basic indexing via `SliceSpec` |
| Sort ties | `quicksort` is introsort with unstable tie ordering | Stable insertion kernel matches pinned tie/NaN vectors; general introsort tie parity deferred |
| Pairwise summation | SIMD/pairwise block summation for float reductions | Small arrays exact on canonical platform; large float `sum`/`prod`/`mean`/`var`/`std` may differ by a few ULPs; integer/bool reductions exact |
| Float→int out-of-range cast | Platform/SIMD-dependent sentinel values and warnings; pinned arm64 oracle | Saturating contract for 145 conversions (NaN→0, trunc toward zero, ±inf/out-of-range saturate target min/max) with `INVALID_VALUE` warnings; 4 float/complex→unsigned warning sets add `INVALID_VALUE` |
| RuntimeWarnings | Emits warnings for invalid/overflow/divide-by-zero/underflow | No warning channel; IEEE return values plus explicit `CastWarnings` bits in core casting |
| NaN payload/sign | Preserved through some operations | Not modeled; compare NaNs with `is_nan` |
| Scalar constructor errors vs overflow | Constructor errors raise; in-range arithmetic overflow wraps + warns | `ConvertError` with Python exception category; cast warnings as bits; arithmetic wraps |
| Complex coverage | Full complex ufunc/reduction set | Subset as listed; min/max/var/std and ordering/bitwise rejected |
| `float16` | Native half dtype | Supports promotion/loop selection and arithmetic via `f32` intermediates |
| Owned arrays | All ndarrays heap-allocated | Views by default; `ArrayD` only under `alloc` |
| Ufunc math/special catalog | Full NumPy ufunc set | Arithmetic/comparison/bitwise/logical here; math functions live in opt-in `numrust-math`, not array ufunc loops |
| Tuple `axis` for argmin/argmax | Rejected with `TypeError` | `TupleAxisNotSupported` with matching message |

See [Compatibility](compatibility.md) for the full exact/tolerance table and
[Testing](testing.md) for vector coverage and oracle checks.
