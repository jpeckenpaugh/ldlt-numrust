//! NumPy 2.5.5-compatible discrete distributions on [`crate::Generator`].
//!
//! Reference: NumPy 2.5.5
//! `numpy/random/src/distributions/distributions.c`,
//! `numpy/random/src/distributions/random_hypergeometric.c`,
//! `numpy/random/src/distributions/logfactorial.c`,
//! `numpy/random/_generator.pyx`, and `numpy/random/_common.pyx`.
//!
//! # Output type
//!
//! NumPy's `Generator.binomial`, `poisson`, `geometric`,
//! `negative_binomial`, `hypergeometric`, and `logseries` all return `int64`
//! arrays/scalars. This crate writes into a caller-provided `&mut [i64]`
//! slice with no allocation, preserving the full NumPy output range (notably
//! `geometric` can return `i64::MAX`).
//!
//! # Validation contracts
//!
//! Scalar parameter validation mirrors NumPy's scalar Cython paths, including
//! order of checks and exact `ValueError` message text via
//! [`DiscreteError`]'s `Display` implementation. Array-valued parameters and
//! their `"... contains NaNs"` messages are not represented because this API
//! takes scalar distribution parameters plus an output slice.
//!
//! # Float exactness and tolerance policy
//!
//! * Parameter validation, no-draw degenerate paths (`binomial` with `n == 0`
//!   or `p == 0`, `poisson` with `lam == 0`, `hypergeometric` with
//!   `nsample == 0` or full population), `geometric` search (`p >= 1/3`),
//!   `hypergeometric` direct `random_interval` draws, and per-branch draw
//!   counts are exact across IEEE-754 platforms.
//! * The remaining branches call NumPy's platform libm (`exp`, `log`,
//!   `log1p`, `expm1`, `pow`, `sqrt`, `floor`, `ceil`). This crate substitutes
//!   deterministic pure-Rust implementations from [`crate::math`]
//!   (`sqrt` is correctly rounded via integer arithmetic; `exp`/`log1p`/
//!   `log`/`expm1`/`pow` target a few ULP). The checked-in macOS arm64 NumPy
//!   vectors are asserted exactly for outputs and final PCG64 state on this
//!   platform; DISCRETE.md documents that near-threshold libm differences on
//!   other platforms can alter retry counts or integer floors, so those
//!   branches are same-platform-exact rather than cross-platform bit-exact.

use core::fmt;

use crate::bit_generator::BitGenerator;
use crate::continuous::{next_double, standard_exponential_f64, standard_normal_f64};
use crate::generator::Generator;
use crate::integers::gen_mask;
use crate::math::{
    abs_f64, ceil_f64, exp_f64, expm1_f64, floor_f64, log1p_f64, log_f64, pow_f64, sqrt_f64,
};

/// Error returned by the [`Generator`] discrete distributions for invalid
/// scalar parameters.
///
/// Each variant's `Display` text matches the `ValueError` message raised by
/// NumPy 2.5.5's scalar validation path for that parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiscreteError {
    /// `binomial`: `p` is negative, greater than 1, or NaN.
    BinomialInvalidP,
    /// `binomial`: `n < 0`.
    BinomialNegativeN,
    /// `poisson`: `lam < 0` or NaN.
    PoissonNegativeOrNanLam,
    /// `poisson`: `lam` exceeds `POISSON_LAM_MAX` (including `+inf`).
    PoissonLamTooLarge,
    /// `geometric` / `negative_binomial`: `p` outside `(0, 1]` or NaN.
    ProbabilityOutOfRange,
    /// `negative_binomial`: `n` is NaN.
    NegativeBinomialNanN,
    /// `negative_binomial`: `n <= 0`.
    NegativeBinomialNonPositiveN,
    /// `negative_binomial`: mean plus 10 sigma exceeds the Poisson limit.
    NegativeBinomialLamTooLarge,
    /// `hypergeometric`: `ngood` or `nbad` is at least `1_000_000_000`.
    HypergeometricGoodBadTooLarge,
    /// `hypergeometric`: `ngood + nbad < nsample`.
    HypergeometricSumTooSmall,
    /// `hypergeometric`: `ngood < 0`.
    HypergeometricNegativeNgood,
    /// `hypergeometric`: `nbad < 0`.
    HypergeometricNegativeNbad,
    /// `hypergeometric`: `nsample < 0`.
    HypergeometricNegativeNsample,
    /// `logseries`: `p < 0`, `p >= 1`, or NaN.
    LogseriesInvalidP,
}

impl fmt::Display for DiscreteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            DiscreteError::BinomialInvalidP => "p < 0, p > 1 or p is NaN",
            DiscreteError::BinomialNegativeN => "n < 0",
            DiscreteError::PoissonNegativeOrNanLam => "lam < 0 or lam is NaN",
            DiscreteError::PoissonLamTooLarge => "lam value too large",
            DiscreteError::ProbabilityOutOfRange => "p <= 0, p > 1 or p contains NaNs",
            DiscreteError::NegativeBinomialNanN => "n must not be NaN",
            DiscreteError::NegativeBinomialNonPositiveN => "n <= 0",
            DiscreteError::NegativeBinomialLamTooLarge => {
                "n too large or p too small, see Generator.negative_binomial Notes"
            }
            DiscreteError::HypergeometricGoodBadTooLarge => {
                "both ngood and nbad must be less than 1000000000"
            }
            DiscreteError::HypergeometricSumTooSmall => "ngood + nbad < nsample",
            DiscreteError::HypergeometricNegativeNgood => "ngood < 0",
            DiscreteError::HypergeometricNegativeNbad => "nbad < 0",
            DiscreteError::HypergeometricNegativeNsample => "nsample < 0",
            DiscreteError::LogseriesInvalidP => "p < 0, p >= 1 or p is NaN",
        })
    }
}

/// `POISSON_LAM_MAX` from NumPy 2.5.5 `_common.pyx`:
/// `(double)INT64_MAX - sqrt((double)INT64_MAX) * 10`.
const POISSON_LAM_MAX: f64 = 9.223372006484771e18;

/// `random_loggam` from `distributions.c` (SPECFUN coefficients).
fn loggam(x: f64) -> f64 {
    const A: [f64; 10] = [
        0.08333333333333333,
        -0.002777777777777778,
        0.0007936507936507937,
        -0.0005952380952380952,
        0.0008417508417508418,
        -0.001917526917526918,
        0.00641025641025641,
        -0.02955065359477124,
        0.1796443723688307,
        -1.3924322169059,
    ];
    if x == 1.0 || x == 2.0 {
        return 0.0;
    }
    let n = if x < 7.0 { (7.0 - x) as i64 } else { 0 };
    let mut x0 = x + n as f64;
    let x2 = (1.0 / x0) * (1.0 / x0);
    let mut gl0 = A[9];
    let mut k = 8i64;
    while k >= 0 {
        gl0 *= x2;
        gl0 += A[k as usize];
        k -= 1;
    }
    let mut gl = gl0 / x0 + 0.5 * 1.8378770664093453 + (x0 - 0.5) * log_f64(x0) - x0;
    if x < 7.0 {
        for _ in 1..=n {
            gl -= log_f64(x0 - 1.0);
            x0 -= 1.0;
        }
    }
    gl
}

/// `logfact[k] = log(k!)` for `k = 0..=125` from `logfactorial.c`.
const LOGFACT: [f64; 126] = [
    0.0,
    0.0,
    core::f64::consts::LN_2,
    1.791759469228055,
    3.1780538303479458,
    4.787491742782046,
    6.579251212010101,
    8.525161361065415,
    10.60460290274525,
    12.801827480081469,
    15.104412573075516,
    17.502307845873887,
    19.987214495661885,
    22.552163853123425,
    25.19122118273868,
    27.89927138384089,
    30.671860106080672,
    33.50507345013689,
    36.39544520803305,
    39.339884187199495,
    42.335616460753485,
    45.38013889847691,
    48.47118135183523,
    51.60667556776438,
    54.78472939811232,
    58.00360522298052,
    61.261701761002,
    64.55753862700634,
    67.88974313718154,
    71.25703896716801,
    74.65823634883016,
    78.0922235533153,
    81.55795945611504,
    85.05446701758152,
    88.58082754219768,
    92.1361756036871,
    95.7196945421432,
    99.33061245478743,
    102.96819861451381,
    106.63176026064346,
    110.32063971475739,
    114.0342117814617,
    117.77188139974507,
    121.53308151543864,
    125.3172711493569,
    129.12393363912722,
    132.95257503561632,
    136.80272263732635,
    140.67392364823425,
    144.5657439463449,
    148.47776695177302,
    152.40959258449735,
    156.3608363030788,
    160.3311282166309,
    164.32011226319517,
    168.32744544842765,
    172.3527971391628,
    176.39584840699735,
    180.45629141754378,
    184.53382886144948,
    188.6281734236716,
    192.7390472878449,
    196.86618167289,
    201.00931639928152,
    205.1681994826412,
    209.34258675253685,
    213.53224149456327,
    217.73693411395422,
    221.95644181913033,
    226.1905483237276,
    230.43904356577696,
    234.70172344281826,
    238.97838956183432,
    243.2688490029827,
    247.57291409618688,
    251.8904022097232,
    256.22113555000954,
    260.5649409718632,
    264.9216497985528,
    269.2910976510198,
    273.6731242856937,
    278.0675734403661,
    282.4742926876304,
    286.893133295427,
    291.3239500942703,
    295.76660135076065,
    300.22094864701415,
    304.6868567656687,
    309.1641935801469,
    313.65282994987905,
    318.1526396202093,
    322.66349912672615,
    327.1852877037752,
    331.7178871969285,
    336.26118197919845,
    340.815058870799,
    345.37940706226686,
    349.95411804077025,
    354.5390855194408,
    359.1342053695754,
    363.73937555556347,
    368.35449607240474,
    372.979468885689,
    377.61419787391867,
    382.25858877306,
    386.91254912321756,
    391.5759882173296,
    396.24881705179155,
    400.93094827891576,
    405.6222961611449,
    410.32277652693733,
    415.03230672824964,
    419.7508055995447,
    424.4781934182571,
    429.21439186665157,
    433.9593239950148,
    438.71291418612117,
    443.47508812091894,
    448.2457727453846,
    453.0248962384961,
    457.81238798127816,
    462.6081785268749,
    467.4121995716082,
    472.2243839269806,
    477.04466549258564,
    481.87297922988796,
];

/// `logfactorial(k)` from `logfactorial.c` (lookup table plus Stirling tail).
fn logfactorial(k: i64) -> f64 {
    if k < 126 {
        return LOGFACT[k as usize];
    }
    let kf = k as f64;
    (kf + 0.5) * log_f64(kf) - kf
        + (0.9189385332046728 + (1.0 / kf) * (1.0 / 12.0 - 1.0 / (360.0 * kf * kf)))
}

/// NumPy's `random_interval`: masked rejection over `next_uint32` up to
/// `u32::MAX` and `next_uint64` above; `maximum == 0` consumes no words.
fn random_interval<B: BitGenerator>(bitgen: &mut B, maximum: u64) -> u64 {
    if maximum == 0 {
        return 0;
    }
    let mask = gen_mask(maximum);
    if maximum <= 0xffff_ffff {
        loop {
            let value = (bitgen.next_u32() as u64) & mask;
            if value <= maximum {
                return value;
            }
        }
    } else {
        loop {
            let value = bitgen.next_u64() & mask;
            if value <= maximum {
                return value;
            }
        }
    }
}

/// NumPy's `random_standard_gamma` (double precision).
pub(crate) fn standard_gamma_f64<B: BitGenerator>(bitgen: &mut B, shape: f64) -> f64 {
    if shape == 1.0 {
        standard_exponential_f64(bitgen)
    } else if shape == 0.0 {
        0.0
    } else if shape < 1.0 {
        loop {
            let u = next_double(bitgen);
            let v = standard_exponential_f64(bitgen);
            if u <= 1.0 - shape {
                let x = pow_f64(u, 1.0 / shape);
                if x <= v {
                    return x;
                }
            } else {
                let y = -log_f64((1.0 - u) / shape);
                let x = pow_f64(1.0 - shape + shape * y, 1.0 / shape);
                if x <= v + y {
                    return x;
                }
            }
        }
    } else {
        let b = shape - 1.0 / 3.0;
        let c = 1.0 / sqrt_f64(9.0 * b);
        loop {
            let mut x;
            let mut v;
            loop {
                x = standard_normal_f64(bitgen);
                v = 1.0 + c * x;
                if v > 0.0 {
                    break;
                }
            }
            v = v * v * v;
            let u = next_double(bitgen);
            if u < 1.0 - 0.0331 * (x * x) * (x * x) {
                return b * v;
            }
            if log_f64(u) < 0.5 * x * x + b * (1.0 - v + log_f64(v)) {
                return b * v;
            }
        }
    }
}

/// `random_gamma(bitgen, shape, scale) = scale * random_standard_gamma`.
pub(crate) fn gamma_f64<B: BitGenerator>(bitgen: &mut B, shape: f64, scale: f64) -> f64 {
    scale * standard_gamma_f64(bitgen, shape)
}

/// `random_poisson_mult` (Knuth).
fn poisson_mult<B: BitGenerator>(bitgen: &mut B, lam: f64) -> i64 {
    let enlam = exp_f64(-lam);
    let mut x = 0i64;
    let mut prod = 1.0f64;
    loop {
        let u = next_double(bitgen);
        prod *= u;
        if prod > enlam {
            x += 1;
        } else {
            return x;
        }
    }
}

/// `random_poisson_ptrs` (Hoermann transformed rejection).
fn poisson_ptrs<B: BitGenerator>(bitgen: &mut B, lam: f64) -> i64 {
    let slam = sqrt_f64(lam);
    let loglam = log_f64(lam);
    let b = 0.931 + 2.53 * slam;
    let a = -0.059 + 0.02483 * b;
    let invalpha = 1.1239 + 1.1328 / (b - 3.4);
    let vr = 0.9277 - 3.6224 / (b - 2.0);
    loop {
        let u = next_double(bitgen) - 0.5;
        let v = next_double(bitgen);
        let us = 0.5 - abs_f64(u);
        let k = floor_f64((2.0 * a / us + b) * u + lam + 0.43) as i64;
        if us >= 0.07 && v <= vr {
            return k;
        }
        if k < 0 || (us < 0.013 && v > us) {
            continue;
        }
        if (log_f64(v) + log_f64(invalpha) - log_f64(a / (us * us) + b))
            <= (-lam + (k as f64) * loglam - loggam((k as f64) + 1.0))
        {
            return k;
        }
    }
}

/// NumPy's `random_poisson`.
pub(crate) fn poisson_sample<B: BitGenerator>(bitgen: &mut B, lam: f64) -> i64 {
    if lam >= 10.0 {
        poisson_ptrs(bitgen, lam)
    } else if lam == 0.0 {
        0
    } else {
        poisson_mult(bitgen, lam)
    }
}

/// `random_geometric_search` (arithmetic cumulative search).
fn geometric_search<B: BitGenerator>(bitgen: &mut B, p: f64) -> i64 {
    let mut x = 1i64;
    let mut sum = p;
    let mut prod = p;
    let q = 1.0 - p;
    let u = next_double(bitgen);
    while u > sum {
        prod *= q;
        sum += prod;
        x += 1;
    }
    x
}

/// `random_geometric_inversion` (Ziggurat exponential + `log1p`).
fn geometric_inversion<B: BitGenerator>(bitgen: &mut B, p: f64) -> i64 {
    let z = ceil_f64(-standard_exponential_f64(bitgen) / log1p_f64(-p));
    // 9.223372036854776e+18 is the smallest double larger than INT64_MAX.
    if z >= 9.223372036854776e18 {
        i64::MAX
    } else {
        z as i64
    }
}

/// NumPy's `random_geometric`.
fn geometric_sample<B: BitGenerator>(bitgen: &mut B, p: f64) -> i64 {
    if p >= 1.0 / 3.0 {
        geometric_search(bitgen, p)
    } else {
        geometric_inversion(bitgen, p)
    }
}

/// Cached parameters of `random_binomial_btpe` for fixed `(n, p)`.
struct BinomialBtpe {
    r: f64,
    q: f64,
    m: i64,
    p1: f64,
    xm: f64,
    xl: f64,
    xr: f64,
    c: f64,
    laml: f64,
    lamr: f64,
    p2: f64,
    p3: f64,
    p4: f64,
}

impl BinomialBtpe {
    fn new(n: i64, p: f64) -> Self {
        let r = p.min(1.0 - p);
        let q = 1.0 - r;
        let fm = n as f64 * r + r;
        let m = floor_f64(fm) as i64;
        let p1 = floor_f64(2.195 * sqrt_f64(n as f64 * r * q) - 4.6 * q) + 0.5;
        let xm = m as f64 + 0.5;
        let xl = xm - p1;
        let xr = xm + p1;
        let c = 0.134 + 20.5 / (15.3 + m as f64);
        let a = (fm - xl) / (fm - xl * r);
        let laml = a * (1.0 + a / 2.0);
        let a = (xr - fm) / (xr * q);
        let lamr = a * (1.0 + a / 2.0);
        let p2 = p1 * (1.0 + 2.0 * c);
        let p3 = p2 + c / laml;
        let p4 = p3 + c / lamr;
        Self {
            r,
            q,
            m,
            p1,
            xm,
            xl,
            xr,
            c,
            laml,
            lamr,
            p2,
            p3,
            p4,
        }
    }
}

/// `random_binomial_btpe` from `distributions.c`.
fn binomial_btpe<B: BitGenerator>(bitgen: &mut B, n: i64, p: f64) -> i64 {
    let params = BinomialBtpe::new(n, p);
    let BinomialBtpe {
        r,
        q,
        m,
        p1,
        xm,
        xl,
        xr,
        c,
        laml,
        lamr,
        p2,
        p3,
        p4,
    } = params;

    loop {
        let nrq = n as f64 * r * q;
        let u = next_double(bitgen) * p4;
        let mut v = next_double(bitgen);
        let mut y;

        if u <= p1 {
            // Step 10 rectangle acceptance goes directly to Step 60.
            y = floor_f64(xm - p1 * v + u) as i64;
            return if p > 0.5 { n - y } else { y };
        } else if u <= p2 {
            let x = xl + (u - p1) / c;
            v = v * c + 1.0 - abs_f64(m as f64 - x + 0.5) / p1;
            if v > 1.0 {
                continue;
            }
            y = floor_f64(x) as i64;
        } else if u <= p3 {
            y = floor_f64(xl + log_f64(v) / laml) as i64;
            if y < 0 || v == 0.0 {
                continue;
            }
            v = v * (u - p2) * laml;
        } else {
            y = floor_f64(xr - log_f64(v) / lamr) as i64;
            if y > n || v == 0.0 {
                continue;
            }
            v = v * (u - p3) * lamr;
        }

        // Step 50: squeezing / recursive acceptance.
        let k = (y - m).abs();
        if k > 20 && (k as f64) < (nrq / 2.0 - 1.0) {
            // Step 52: exact acceptance test.
            let kf = k as f64;
            let rho = (kf / nrq) * ((kf * (kf / 3.0 + 0.625) + 0.16666666666666666) / nrq + 0.5);
            let t = -kf * kf / (2.0 * nrq);
            let a = log_f64(v);
            if a < t - rho {
                // accept
            } else if a > t + rho {
                continue;
            } else {
                let x1 = y as f64 + 1.0;
                let f1 = m as f64 + 1.0;
                let z = n as f64 + 1.0 - m as f64;
                let w = n as f64 - y as f64 + 1.0;
                let x2 = x1 * x1;
                let f2 = f1 * f1;
                let z2 = z * z;
                let w2 = w * w;
                let lhs = xm * log_f64(f1 / x1)
                    + ((n - m) as f64 + 0.5) * log_f64(z / w)
                    + ((y - m) as f64) * log_f64(w * r / (x1 * q))
                    + (13860.0 - (462.0 - (132.0 - (99.0 - 140.0 / f2) / f2) / f2) / f2)
                        / f1
                        / 166320.0
                    + (13860.0 - (462.0 - (132.0 - (99.0 - 140.0 / z2) / z2) / z2) / z2)
                        / z
                        / 166320.0
                    - (13860.0 - (462.0 - (132.0 - (99.0 - 140.0 / x2) / x2) / x2) / x2)
                        / x1
                        / 166320.0
                    - (13860.0 - (462.0 - (132.0 - (99.0 - 140.0 / w2) / w2) / w2) / w2)
                        / w
                        / 166320.0;
                if a > lhs {
                    continue;
                }
            }
        } else {
            let s = r / q;
            let a = s * (n + 1) as f64;
            let mut f = 1.0f64;
            if m < y {
                for i in (m + 1)..=y {
                    f *= a / i as f64 - s;
                }
            } else if m > y {
                for i in (y + 1)..=m {
                    f /= a / i as f64 - s;
                }
            }
            if v > f {
                continue;
            }
        }

        // Step 60.
        if p > 0.5 {
            y = n - y;
        }
        return y;
    }
}

/// `random_binomial_inversion` from `distributions.c` for fixed `(n, p)`.
fn binomial_inversion<B: BitGenerator>(bitgen: &mut B, n: i64, p: f64) -> i64 {
    let q = 1.0 - p;
    let qn = exp_f64(n as f64 * log1p_f64(-p));
    let np = n as f64 * p;
    let bound = (n as f64).min(np + 10.0 * sqrt_f64(np * q + 1.0)) as i64;
    let mut x = 0i64;
    let mut px = qn;
    let mut u = next_double(bitgen);
    while u > px {
        x += 1;
        if x > bound {
            x = 0;
            px = qn;
            u = next_double(bitgen);
        } else {
            u -= px;
            px = ((n - x + 1) as f64 * p * px) / (x as f64 * q);
        }
    }
    x
}

/// NumPy's `random_binomial` with the per-generator `binomial_t` cache
/// ignored across calls (parameters are deterministic functions of `n`, `p`,
/// so recomputing them does not affect the random stream or result).
pub(crate) fn binomial_sample<B: BitGenerator>(bitgen: &mut B, n: i64, p: f64) -> i64 {
    if n == 0 || p == 0.0 {
        return 0;
    }
    if p <= 0.5 {
        if p * n as f64 <= 30.0 {
            binomial_inversion(bitgen, n, p)
        } else {
            binomial_btpe(bitgen, n, p)
        }
    } else {
        let q = 1.0 - p;
        if q * n as f64 <= 30.0 {
            n - binomial_inversion(bitgen, n, q)
        } else {
            n - binomial_btpe(bitgen, n, q)
        }
    }
}

/// `random_negative_binomial`: gamma mixing followed by Poisson.
fn negative_binomial_sample<B: BitGenerator>(bitgen: &mut B, n: f64, p: f64) -> i64 {
    let y = gamma_f64(bitgen, n, (1.0 - p) / p);
    poisson_sample(bitgen, y)
}

/// `hypergeometric_sample` (direct `random_interval` path) from
/// `random_hypergeometric.c`.
fn hypergeometric_direct<B: BitGenerator>(bitgen: &mut B, good: i64, bad: i64, sample: i64) -> i64 {
    let total = good + bad;
    let mut computed_sample = if sample > total / 2 {
        total - sample
    } else {
        sample
    };
    let mut remaining_total = total;
    let mut remaining_good = good;
    while computed_sample > 0 && remaining_good > 0 && remaining_total > remaining_good {
        remaining_total -= 1;
        if (random_interval(bitgen, remaining_total as u64) as i64) < remaining_good {
            remaining_good -= 1;
        }
        computed_sample -= 1;
    }
    if remaining_total == remaining_good {
        remaining_good -= computed_sample;
    }
    if sample > total / 2 {
        remaining_good
    } else {
        good - remaining_good
    }
}

/// `hypergeometric_hrua` (ratio-of-uniforms) from `random_hypergeometric.c`.
fn hypergeometric_hrua<B: BitGenerator>(bitgen: &mut B, good: i64, bad: i64, sample: i64) -> i64 {
    const D1: f64 = 1.7155277699214135;
    const D2: f64 = 0.8989161620588988;

    let popsize = good + bad;
    let computed_sample = sample.min(popsize - sample);
    let mingoodbad = good.min(bad);
    let maxgoodbad = good.max(bad);
    let p = mingoodbad as f64 / popsize as f64;
    let q = maxgoodbad as f64 / popsize as f64;
    let mu = computed_sample as f64 * p;
    let a = mu + 0.5;
    let var =
        (popsize - computed_sample) as f64 * computed_sample as f64 * p * q / (popsize - 1) as f64;
    let c = sqrt_f64(var + 0.5);
    let h = D1 * c + D2;
    let m = floor_f64((computed_sample + 1) as f64 * (mingoodbad + 1) as f64 / (popsize + 2) as f64)
        as i64;
    let g = logfactorial(m)
        + logfactorial(mingoodbad - m)
        + logfactorial(computed_sample - m)
        + logfactorial(maxgoodbad - computed_sample + m);
    let b = (computed_sample.min(mingoodbad) + 1).min(floor_f64(a + 16.0 * c) as i64);
    let mut k;
    loop {
        let u = next_double(bitgen);
        let v = next_double(bitgen);
        let x = a + h * (v - 0.5) / u;
        if x < 0.0 || x >= b as f64 {
            continue;
        }
        k = floor_f64(x) as i64;
        let gp = logfactorial(k)
            + logfactorial(mingoodbad - k)
            + logfactorial(computed_sample - k)
            + logfactorial(maxgoodbad - computed_sample + k);
        let t = g - gp;
        if u * (4.0 - u) - 3.0 <= t {
            break;
        }
        if u * (u - t) >= 1.0 {
            continue;
        }
        if 2.0 * log_f64(u) <= t {
            break;
        }
    }
    if good > bad {
        k = computed_sample - k;
    }
    if computed_sample < sample {
        k = good - k;
    }
    k
}

/// NumPy's `random_hypergeometric`.
fn hypergeometric_sample<B: BitGenerator>(bitgen: &mut B, good: i64, bad: i64, sample: i64) -> i64 {
    if sample >= 10 && sample <= good + bad - 10 {
        hypergeometric_hrua(bitgen, good, bad, sample)
    } else {
        hypergeometric_direct(bitgen, good, bad, sample)
    }
}

/// NumPy's `random_logseries`.
fn logseries_sample<B: BitGenerator>(bitgen: &mut B, p: f64) -> i64 {
    let r = log1p_f64(-p);
    loop {
        let v = next_double(bitgen);
        if v >= p {
            return 1;
        }
        let u = next_double(bitgen);
        let q = -expm1_f64(r * u);
        if v <= q * q {
            let result = floor_f64(1.0 + log_f64(v) / log_f64(q)) as i64;
            if result < 1 || v == 0.0 {
                continue;
            }
            return result;
        }
        if v >= q {
            return 1;
        }
        return 2;
    }
}

#[inline]
fn validate_binomial(n: i64, p: f64) -> Result<(), DiscreteError> {
    if p.is_nan() || p < 0.0 || p > 1.0 {
        return Err(DiscreteError::BinomialInvalidP);
    }
    if n < 0 {
        return Err(DiscreteError::BinomialNegativeN);
    }
    Ok(())
}

#[inline]
fn validate_poisson(lam: f64) -> Result<(), DiscreteError> {
    if lam.is_nan() || lam < 0.0 {
        return Err(DiscreteError::PoissonNegativeOrNanLam);
    }
    if lam.is_infinite() || lam > POISSON_LAM_MAX {
        return Err(DiscreteError::PoissonLamTooLarge);
    }
    Ok(())
}

#[inline]
fn validate_probability(p: f64) -> Result<(), DiscreteError> {
    if p.is_nan() || p <= 0.0 || p > 1.0 {
        return Err(DiscreteError::ProbabilityOutOfRange);
    }
    Ok(())
}

#[inline]
fn validate_negative_binomial(n: f64, p: f64) -> Result<(), DiscreteError> {
    if n.is_nan() {
        return Err(DiscreteError::NegativeBinomialNanN);
    }
    if n <= 0.0 {
        return Err(DiscreteError::NegativeBinomialNonPositiveN);
    }
    validate_probability(p)?;
    let max_lam = (1.0 - p) / p * (n + 10.0 * sqrt_f64(n));
    if max_lam > POISSON_LAM_MAX {
        return Err(DiscreteError::NegativeBinomialLamTooLarge);
    }
    Ok(())
}

#[inline]
fn validate_hypergeometric(ngood: i64, nbad: i64, nsample: i64) -> Result<(), DiscreteError> {
    const HYPERGEOM_MAX: i64 = 1_000_000_000;
    if ngood >= HYPERGEOM_MAX || nbad >= HYPERGEOM_MAX {
        return Err(DiscreteError::HypergeometricGoodBadTooLarge);
    }
    if (ngood as i128) + (nbad as i128) < nsample as i128 {
        return Err(DiscreteError::HypergeometricSumTooSmall);
    }
    if ngood < 0 {
        return Err(DiscreteError::HypergeometricNegativeNgood);
    }
    if nbad < 0 {
        return Err(DiscreteError::HypergeometricNegativeNbad);
    }
    if nsample < 0 {
        return Err(DiscreteError::HypergeometricNegativeNsample);
    }
    Ok(())
}

#[inline]
fn validate_logseries(p: f64) -> Result<(), DiscreteError> {
    if p.is_nan() || p < 0.0 || p >= 1.0 {
        return Err(DiscreteError::LogseriesInvalidP);
    }
    Ok(())
}

impl<B: BitGenerator> Generator<B> {
    /// Fill `out` like `Generator.binomial(n, p, size=len(out))`.
    ///
    /// Mirrors NumPy's inversion and BTPE paths, including the no-draw
    /// `n == 0 || p == 0` fast path and the `p == 1` one-`next_double`-per-
    /// sample inversion path. Validation checks `p` before `n`, matching
    /// NumPy's scalar `binomial`.
    pub fn binomial(&mut self, n: i64, p: f64, out: &mut [i64]) -> Result<(), DiscreteError> {
        validate_binomial(n, p)?;
        let bitgen = self.bit_generator_mut();
        for slot in out.iter_mut() {
            *slot = binomial_sample(bitgen, n, p);
        }
        Ok(())
    }

    /// Scalar form of [`Generator::binomial`].
    pub fn binomial_one(&mut self, n: i64, p: f64) -> Result<i64, DiscreteError> {
        validate_binomial(n, p)?;
        Ok(binomial_sample(self.bit_generator_mut(), n, p))
    }

    /// Fill `out` like `Generator.poisson(lam, size=len(out))`.
    ///
    /// `lam == 0` returns zero without drawing; `0 < lam < 10` uses Knuth
    /// multiplication and `lam >= 10` uses Hoermann's PTRS.
    pub fn poisson(&mut self, lam: f64, out: &mut [i64]) -> Result<(), DiscreteError> {
        validate_poisson(lam)?;
        let bitgen = self.bit_generator_mut();
        for slot in out.iter_mut() {
            *slot = poisson_sample(bitgen, lam);
        }
        Ok(())
    }

    /// Scalar form of [`Generator::poisson`].
    pub fn poisson_one(&mut self, lam: f64) -> Result<i64, DiscreteError> {
        validate_poisson(lam)?;
        Ok(poisson_sample(self.bit_generator_mut(), lam))
    }

    /// Fill `out` like `Generator.geometric(p, size=len(out))`.
    ///
    /// Uses NumPy's arithmetic cumulative search for `p >= 1/3` and
    /// `ceil(-standard_exponential / log1p(-p))` inversion otherwise,
    /// capped at `i64::MAX`.
    pub fn geometric(&mut self, p: f64, out: &mut [i64]) -> Result<(), DiscreteError> {
        validate_probability(p)?;
        let bitgen = self.bit_generator_mut();
        for slot in out.iter_mut() {
            *slot = geometric_sample(bitgen, p);
        }
        Ok(())
    }

    /// Scalar form of [`Generator::geometric`].
    pub fn geometric_one(&mut self, p: f64) -> Result<i64, DiscreteError> {
        validate_probability(p)?;
        Ok(geometric_sample(self.bit_generator_mut(), p))
    }

    /// Fill `out` like
    /// `Generator.negative_binomial(n, p, size=len(out))`.
    ///
    /// Draws `Y = gamma(n, (1-p)/p)` then `poisson(Y)` for each sample,
    /// mirroring NumPy's gamma/poisson wiring and `max_lam` validation.
    pub fn negative_binomial(
        &mut self,
        n: f64,
        p: f64,
        out: &mut [i64],
    ) -> Result<(), DiscreteError> {
        validate_negative_binomial(n, p)?;
        let bitgen = self.bit_generator_mut();
        for slot in out.iter_mut() {
            *slot = negative_binomial_sample(bitgen, n, p);
        }
        Ok(())
    }

    /// Scalar form of [`Generator::negative_binomial`].
    pub fn negative_binomial_one(&mut self, n: f64, p: f64) -> Result<i64, DiscreteError> {
        validate_negative_binomial(n, p)?;
        Ok(negative_binomial_sample(self.bit_generator_mut(), n, p))
    }

    /// Fill `out` like
    /// `Generator.hypergeometric(ngood, nbad, nsample, size=len(out))`.
    ///
    /// Uses the direct `random_interval` path when `nsample < 10` or
    /// `nsample > ngood + nbad - 10`, and the HRUA ratio-of-uniforms path
    /// otherwise.
    pub fn hypergeometric(
        &mut self,
        ngood: i64,
        nbad: i64,
        nsample: i64,
        out: &mut [i64],
    ) -> Result<(), DiscreteError> {
        validate_hypergeometric(ngood, nbad, nsample)?;
        let bitgen = self.bit_generator_mut();
        for slot in out.iter_mut() {
            *slot = hypergeometric_sample(bitgen, ngood, nbad, nsample);
        }
        Ok(())
    }

    /// Scalar form of [`Generator::hypergeometric`].
    pub fn hypergeometric_one(
        &mut self,
        ngood: i64,
        nbad: i64,
        nsample: i64,
    ) -> Result<i64, DiscreteError> {
        validate_hypergeometric(ngood, nbad, nsample)?;
        Ok(hypergeometric_sample(
            self.bit_generator_mut(),
            ngood,
            nbad,
            nsample,
        ))
    }

    /// Fill `out` like `Generator.logseries(p, size=len(out))`.
    ///
    /// `p == 0` consumes one `next_double` per sample and returns 1, matching
    /// NumPy's loop (`V >= p` before any other branch).
    pub fn logseries(&mut self, p: f64, out: &mut [i64]) -> Result<(), DiscreteError> {
        validate_logseries(p)?;
        let bitgen = self.bit_generator_mut();
        for slot in out.iter_mut() {
            *slot = logseries_sample(bitgen, p);
        }
        Ok(())
    }

    /// Scalar form of [`Generator::logseries`].
    pub fn logseries_one(&mut self, p: f64) -> Result<i64, DiscreteError> {
        validate_logseries(p)?;
        Ok(logseries_sample(self.bit_generator_mut(), p))
    }
}
