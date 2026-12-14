#!/usr/bin/env python3
"""Verify vectors/discrete.json against the pinned NumPy 2.5.5 oracle.

Checks:
- Every binomial, poisson, geometric, negative_binomial, hypergeometric,
  logseries and sequential case reproduces exactly through the public
  np.random.Generator(np.random.PCG64(seed)) API, including output int64
  values and the final PCG64 has_uint32/uinteger cache fields plus final
  state.state hex.
- Independent raw-PCG64 algorithm mirrors using NumPy 2.5.5's exact C
  algorithms:
  * binomial inversion + BTPE (rectangle/wedge/left/right/step50/step52),
  * poisson Knuth multiplication + PTRS (fast/log/reject branches),
  * geometric search (arithmetic) + inversion formula (using NumPy's public
    standard_exponential primitive on the same bit generator),
  * negative_binomial gamma/poisson wiring (using NumPy's public
    standard_gamma primitive on the same bit generator + mirrored poisson),
  * hypergeometric direct random_interval path + HRUA ratio-of-uniforms with
    NumPy's logfactorial table/Stirling approximation,
  * logseries branches.
  Sequential cases verify the same algorithms on one shared PCG64 state and
  check cache persistence across next_uint32/next_uint64 draws.
- Error contract cases reproduce exact exception type/message.

Note: math.exp/log/log1p/sqrt/floor below call the platform libm, matching
the pinned oracle platform. On other platforms, libm-dependent branches have
the caveats documented in vectors/DISCRETE.md.

Usage (from tools/numpy_oracle with the pinned .venv):
    .venv/bin/python verify_discrete.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VECTORS_DIR = HERE / "vectors"
sys.path.insert(0, str(HERE))

from generate_vectors import (  # noqa: E402
    _call_discrete_error_spec,
    _discrete_call_from_params,
    _discrete_values,
    _from_hex_float,
)

MASK32 = (1 << 32) - 1
MASK64 = (1 << 64) - 1

# Copied from NumPy 2.5.5 numpy/random/src/distributions/logfactorial.c:
# logfact[k] = log(k!) for k = 0..125.
LOGFACT = (
    0, 0, 0.69314718055994529, 1.791759469228055, 3.1780538303479458,
    4.7874917427820458, 6.5792512120101012, 8.5251613610654147,
    10.604602902745251, 12.801827480081469, 15.104412573075516,
    17.502307845873887, 19.987214495661885, 22.552163853123425,
    25.19122118273868, 27.89927138384089, 30.671860106080672,
    33.505073450136891, 36.395445208033053, 39.339884187199495,
    42.335616460753485, 45.380138898476908, 48.471181351835227,
    51.606675567764377, 54.784729398112319, 58.003605222980518,
    61.261701761002001, 64.557538627006338, 67.88974313718154,
    71.257038967168015, 74.658236348830158, 78.092223553315307,
    81.557959456115043, 85.054467017581516, 88.580827542197682,
    92.136175603687093, 95.719694542143202, 99.330612454787428,
    102.96819861451381, 106.63176026064346, 110.32063971475739,
    114.03421178146171, 117.77188139974507, 121.53308151543864,
    125.3172711493569, 129.12393363912722, 132.95257503561632,
    136.80272263732635, 140.67392364823425, 144.5657439463449,
    148.47776695177302, 152.40959258449735, 156.3608363030788,
    160.3311282166309, 164.32011226319517, 168.32744544842765,
    172.35279713916279, 176.39584840699735, 180.45629141754378,
    184.53382886144948, 188.6281734236716, 192.7390472878449,
    196.86618167289001, 201.00931639928152, 205.1681994826412,
    209.34258675253685, 213.53224149456327, 217.73693411395422,
    221.95644181913033, 226.1905483237276, 230.43904356577696,
    234.70172344281826, 238.97838956183432, 243.26884900298271,
    247.57291409618688, 251.89040220972319, 256.22113555000954,
    260.56494097186322, 264.92164979855278, 269.29109765101981,
    273.67312428569369, 278.06757344036612, 282.4742926876304,
    286.89313329542699, 291.32395009427029, 295.76660135076065,
    300.22094864701415, 304.68685676566872, 309.1641935801469,
    313.65282994987905, 318.1526396202093, 322.66349912672615,
    327.1852877037752, 331.71788719692847, 336.26118197919845,
    340.81505887079902, 345.37940706226686, 349.95411804077025,
    354.53908551944079, 359.1342053695754, 363.73937555556347,
    368.35449607240474, 372.97946888568902, 377.61419787391867,
    382.25858877306001, 386.91254912321756, 391.57598821732961,
    396.24881705179155, 400.93094827891576, 405.6222961611449,
    410.32277652693733, 415.03230672824964, 419.75080559954472,
    424.47819341825709, 429.21439186665157, 433.95932399501481,
    438.71291418612117, 443.47508812091894, 448.24577274538461,
    453.02489623849613, 457.81238798127816, 462.60817852687489,
    467.4121995716082, 472.22438392698058, 477.04466549258564,
    481.87297922988796,
)


def _slog(x: float) -> float:
    return -math.inf if x == 0.0 else math.log(x)


def _sl1p(x: float) -> float:
    return -math.inf if x == -1.0 else math.log1p(x)


def _sexp(x: float) -> float:
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def _logfactorial(k: int) -> float:
    if k < len(LOGFACT):
        return LOGFACT[k]
    return (
        (k + 0.5) * math.log(float(k))
        - k
        + (0.9189385332046728 + (1.0 / k) * (1 / 12.0 - 1 / (360.0 * k * k)))
    )


class RawPCG:
    """Raw PCG64 word stream matching NumPy 2.5.5 cache/state semantics."""

    def __init__(self, seed: int) -> None:
        self.bg = np.random.PCG64(seed)

    def next_u64(self) -> int:
        return int(self.bg.random_raw(1)[0])

    def next_u32(self) -> int:
        state = self.bg.state
        if int(state["has_uint32"]):
            return int(self.bg.ctypes.next_uint32(self.bg.ctypes.state))
        raw = self.next_u64()
        me = self.bg.state
        self.bg.state = {
            "bit_generator": "PCG64",
            "state": me["state"],
            "has_uint32": 1,
            "uinteger": (raw >> 32) & MASK32,
        }
        return raw & MASK32

    def next_double(self) -> float:
        return (self.next_u64() >> 11) * (1.0 / 9007199254740992.0)

    def random_interval(self, maximum: int) -> int:
        if maximum == 0:
            return 0
        mask = maximum
        for shift in (1, 2, 4, 8, 16, 32):
            mask |= mask >> shift
        if maximum <= MASK32:
            while True:
                value = self.next_u32() & mask
                if value <= maximum:
                    return value
        while True:
            value = self.next_u64() & mask
            if value <= maximum:
                return value


# ---------------------------------------------------------------------------
# Pure-Python mirrors of NumPy 2.5.5 distributions.c
# ---------------------------------------------------------------------------

def _mirror_binomial_inversion(
    raw: RawPCG, n: int, p: float
) -> int:
    q = 1.0 - p
    qn = _sexp(n * _sl1p(-p))
    x = 0
    np_ = n * p
    bound = int(min(n, np_ + 10.0 * math.sqrt(np_ * q + 1)))
    px = qn
    u = raw.next_double()
    while u > px:
        x += 1
        if x > bound:
            x = 0
            px = qn
            u = raw.next_double()
        else:
            u -= px
            px = ((n - x + 1) * p * px) / (x * q)
    return x


def _mirror_binomial_btpe(raw: RawPCG, n: int, p: float) -> int:
    r = min(p, 1.0 - p)
    q = 1.0 - r
    fm = n * r + r
    m = int(math.floor(fm))
    p1 = math.floor(2.195 * math.sqrt(n * r * q) - 4.6 * q) + 0.5
    xm = m + 0.5
    xl = xm - p1
    xr = xm + p1
    c = 0.134 + 20.5 / (15.3 + m)
    a = (fm - xl) / (fm - xl * r)
    laml = a * (1.0 + a / 2.0)
    a = (xr - fm) / (xr * q)
    lamr = a * (1.0 + a / 2.0)
    p2 = p1 * (1.0 + 2.0 * c)
    p3 = p2 + c / laml
    p4 = p3 + c / lamr
    while True:
        nrq = n * r * q
        u = raw.next_double() * p4
        v = raw.next_double()
        if u <= p1:
            return int(math.floor(xm - p1 * v + u))
        if u <= p2:
            x = xl + (u - p1) / c
            v = v * c + 1.0 - abs(m - x + 0.5) / p1
            if v > 1.0:
                continue
            y = int(math.floor(x))
        elif u <= p3:
            y = int(math.floor(xl + _slog(v) / laml))
            if y < 0 or v == 0.0:
                continue
            v = v * (u - p2) * laml
        else:
            y = int(math.floor(xr - _slog(v) / lamr))
            if y > n or v == 0.0:
                continue
            v = v * (u - p3) * lamr
        k = abs(y - m)
        if k > 20 and k < (nrq / 2.0 - 1):
            rho = (k / nrq) * (
                (k * (k / 3.0 + 0.625) + 0.16666666666666666) / nrq + 0.5
            )
            t = -k * k / (2 * nrq)
            acceptance = _slog(v)
            if acceptance < t - rho:
                return y
            if acceptance > t + rho:
                continue
            x1 = y + 1.0
            f1 = m + 1.0
            z = n + 1.0 - m
            w = n - y + 1.0
            x2 = x1 * x1
            f2 = f1 * f1
            z2 = z * z
            w2 = w * w
            lhs = (
                xm * math.log(f1 / x1)
                + (n - m + 0.5) * math.log(z / w)
                + (y - m) * math.log(w * r / (x1 * q))
                + (13860.0 - (462.0 - (132.0 - (99.0 - 140.0 / f2) / f2) / f2) / f2) / f1 / 166320.0
                + (13860.0 - (462.0 - (132.0 - (99.0 - 140.0 / z2) / z2) / z2) / z2) / z / 166320.0
                - (13860.0 - (462.0 - (132.0 - (99.0 - 140.0 / x2) / x2) / x2) / x2) / x1 / 166320.0
                - (13860.0 - (462.0 - (132.0 - (99.0 - 140.0 / w2) / w2) / w2) / w2) / w / 166320.0
            )
            if acceptance > lhs:
                continue
            return y
        s = r / q
        a = s * (n + 1)
        f = 1.0
        if m < y:
            for i in range(m + 1, y + 1):
                f *= a / i - s
        elif m > y:
            for i in range(y + 1, m + 1):
                f /= a / i - s
        if v > f:
            continue
        return y


def _mirror_binomial(raw: RawPCG, n: int, p: float) -> int:
    if n == 0 or p == 0.0:
        return 0
    if p <= 0.5:
        if p * n <= 30.0:
            return _mirror_binomial_inversion(raw, n, p)
        return _mirror_binomial_btpe(raw, n, p)
    q = 1.0 - p
    if q * n <= 30.0:
        return n - _mirror_binomial_inversion(raw, n, q)
    return n - _mirror_binomial_btpe(raw, n, q)


def _mirror_loggam(x: float) -> float:
    coeffs = [
        8.333333333333333e-02,
        -2.777777777777778e-03,
        7.936507936507937e-04,
        -5.952380952380952e-04,
        8.417508417508418e-04,
        -1.917526917526918e-03,
        6.410256410256410e-03,
        -2.955065359477124e-02,
        1.796443723688307e-01,
        -1.39243221690590e00,
    ]
    if x == 1.0 or x == 2.0:
        return 0.0
    n = int(7 - x) if x < 7.0 else 0
    x0 = x + n
    x2 = (1.0 / x0) * (1.0 / x0)
    gl0 = coeffs[9]
    for k in range(8, -1, -1):
        gl0 *= x2
        gl0 += coeffs[k]
    gl = gl0 / x0 + 0.5 * 1.8378770664093453 + (x0 - 0.5) * math.log(x0) - x0
    if x < 7.0:
        for _ in range(1, n + 1):
            gl -= math.log(x0 - 1.0)
            x0 -= 1.0
    return gl


def _mirror_poisson_mult(raw: RawPCG, lam: float) -> int:
    enlam = _sexp(-lam)
    x = 0
    prod = 1.0
    while True:
        prod *= raw.next_double()
        if prod > enlam:
            x += 1
        else:
            return x


def _mirror_poisson_ptrs(raw: RawPCG, lam: float) -> int:
    slam = math.sqrt(lam)
    loglam = math.log(lam)
    b = 0.931 + 2.53 * slam
    a = -0.059 + 0.02483 * b
    invalpha = 1.1239 + 1.1328 / (b - 3.4)
    vr = 0.9277 - 3.6224 / (b - 2)
    while True:
        u = raw.next_double() - 0.5
        v = raw.next_double()
        us = 0.5 - abs(u)
        k = int(math.floor((2 * a / us + b) * u + lam + 0.43))
        if us >= 0.07 and v <= vr:
            return k
        if k < 0 or (us < 0.013 and v > us):
            continue
        if (
            _slog(v) + math.log(invalpha) - math.log(a / (us * us) + b)
        ) <= (-lam + k * loglam - _mirror_loggam(k + 1.0)):
            return k


def _mirror_poisson(raw: RawPCG, lam: float) -> int:
    if lam >= 10:
        return _mirror_poisson_ptrs(raw, lam)
    if lam == 0:
        return 0
    return _mirror_poisson_mult(raw, lam)


def _mirror_geometric_search(raw: RawPCG, p: float) -> int:
    x = 1
    total = prod = p
    q = 1.0 - p
    u = raw.next_double()
    while u > total:
        prod *= q
        total += prod
        x += 1
    return x


def _mirror_negative_binomial(
    raw: RawPCG, n: float, p: float, size: int
) -> list[int]:
    scale = (1.0 - p) / p
    rng = np.random.Generator(raw.bg)
    out = []
    for _ in range(size):
        y = scale * float(rng.standard_gamma(n))
        out.append(_mirror_poisson(raw, y))
    return out


def _mirror_geometric(
    raw: RawPCG, p: float, size: int
) -> list[int]:
    if p >= 1.0 / 3.0:
        return [_mirror_geometric_search(raw, p) for _ in range(size)]
    rng = np.random.Generator(raw.bg)
    exponentials = [float(v) for v in rng.standard_exponential(size=size)]
    out = []
    for e in exponentials:
        z = math.ceil(-e / _sl1p(-p))
        out.append((1 << 63) - 1 if z >= 9.223372036854776e18 else int(z))
    return out


def _mirror_hypergeometric_sample(
    raw: RawPCG, good: int, bad: int, sample: int
) -> int:
    total = good + bad
    computed_sample = total - sample if sample > total // 2 else sample
    remaining_total = total
    remaining_good = good
    while (
        computed_sample > 0
        and remaining_good > 0
        and remaining_total > remaining_good
    ):
        remaining_total -= 1
        if raw.random_interval(remaining_total) < remaining_good:
            remaining_good -= 1
        computed_sample -= 1
    if remaining_total == remaining_good:
        remaining_good -= computed_sample
    if sample > total // 2:
        return remaining_good
    return good - remaining_good


def _mirror_hypergeometric_hrua(
    raw: RawPCG, good: int, bad: int, sample: int
) -> int:
    popsize = good + bad
    computed_sample = min(sample, popsize - sample)
    mingoodbad = min(good, bad)
    maxgoodbad = max(good, bad)
    p = float(mingoodbad) / popsize
    q = float(maxgoodbad) / popsize
    mu = computed_sample * p
    a = mu + 0.5
    var = (
        float(popsize - computed_sample)
        * computed_sample
        * p
        * q
        / (popsize - 1)
    )
    c = math.sqrt(var + 0.5)
    h = 1.7155277699214135 * c + 0.8989161620588988
    m = int(math.floor(float(computed_sample + 1) * (mingoodbad + 1) / (popsize + 2)))
    g = (
        _logfactorial(m)
        + _logfactorial(mingoodbad - m)
        + _logfactorial(computed_sample - m)
        + _logfactorial(maxgoodbad - computed_sample + m)
    )
    b = min(
        min(computed_sample, mingoodbad) + 1,
        math.floor(a + 16 * c),
    )
    while True:
        u = raw.next_double()
        v = raw.next_double()
        x = a + h * (v - 0.5) / u
        if x < 0.0 or x >= b:
            continue
        k = int(math.floor(x))
        gp = (
            _logfactorial(k)
            + _logfactorial(mingoodbad - k)
            + _logfactorial(computed_sample - k)
            + _logfactorial(maxgoodbad - computed_sample + k)
        )
        t = g - gp
        if u * (4.0 - u) - 3.0 <= t:
            break
        if u * (u - t) >= 1:
            continue
        if 2.0 * _slog(u) <= t:
            break
    if good > bad:
        k = computed_sample - k
    if computed_sample < sample:
        k = good - k
    return k


def _mirror_hypergeometric(
    raw: RawPCG, good: int, bad: int, sample: int
) -> int:
    if sample >= 10 and sample <= good + bad - 10:
        return _mirror_hypergeometric_hrua(raw, good, bad, sample)
    return _mirror_hypergeometric_sample(raw, good, bad, sample)


def _mirror_logseries(raw: RawPCG, p: float) -> int:
    r = _sl1p(-p)
    while True:
        v = raw.next_double()
        if v >= p:
            return 1
        u = raw.next_double()
        q = -math.expm1(r * u)
        if v <= q * q:
            result = int(math.floor(1 + _slog(v) / _slog(q)))
            if result < 1 or v == 0.0:
                continue
            return result
        if v >= q:
            return 1
        return 2


def _mirror_call(raw: RawPCG, rec: dict) -> list[int]:
    method = rec["method"]
    size = rec["size"]
    if method == "binomial":
        n = int(rec["n"])
        p = _from_hex_float(rec["p_hex"])
        return [_mirror_binomial(raw, n, p) for _ in range(size)]
    if method == "poisson":
        lam = _from_hex_float(rec["lam_hex"])
        return [_mirror_poisson(raw, lam) for _ in range(size)]
    if method == "geometric":
        p = _from_hex_float(rec["p_hex"])
        return _mirror_geometric(raw, p, size)
    if method == "negative_binomial":
        n = _from_hex_float(rec["n_hex"])
        p = _from_hex_float(rec["p_hex"])
        return _mirror_negative_binomial(raw, n, p, size)
    if method == "hypergeometric":
        return [
            _mirror_hypergeometric(
                raw, int(rec["ngood"]), int(rec["nbad"]), int(rec["nsample"])
            )
            for _ in range(size)
        ]
    if method == "logseries":
        p = _from_hex_float(rec["p_hex"])
        return [_mirror_logseries(raw, p) for _ in range(size)]
    raise AssertionError(f"unknown discrete method {method!r}")


def _state_fields(bg: np.random.PCG64) -> tuple[int, str, str]:
    state = bg.state
    return (
        int(state["has_uint32"]),
        f"0x{int(state['uinteger']) & MASK32:08x}",
        f"0x{int(state['state']['state']):032x}",
    )


def _assert_state(rec: dict, bg: np.random.PCG64, context: str) -> None:
    has, uint_hex, state_hex = _state_fields(bg)
    assert rec["final_has_uint32"] == has, (
        context,
        "final_has_uint32",
        rec["final_has_uint32"],
        has,
    )
    assert rec["final_uinteger_hex"] == uint_hex, (
        context,
        "final_uinteger_hex",
        rec["final_uinteger_hex"],
        uint_hex,
    )
    assert rec["final_state_hex"] == state_hex, (
        context,
        "final_state_hex",
        rec["final_state_hex"],
        state_hex,
    )


def _verify_case(rec: dict, context: str, mirror: bool = True) -> int:
    seed = int(rec["seed_u64"])
    bg = np.random.PCG64(seed)
    rng = np.random.Generator(bg)
    out = _discrete_call_from_params(rng, rec["method"], rec, rec["size"])
    values = _discrete_values(out)
    assert values == rec["values"], (
        context,
        "public API mismatch",
        rec["values"],
        values,
    )
    if rec["size"] is not None:
        assert len(values) == rec["size"], (context, "length", len(values), rec["size"])
    _assert_state(rec, bg, context)
    if mirror:
        raw = RawPCG(seed)
        mirrored = _mirror_call(raw, rec)
        assert mirrored == rec["values"], (
            context,
            "mirror mismatch",
            rec["values"],
            mirrored,
        )
        _assert_state(rec, raw.bg, f"{context}/mirror")
    return len(values)


def _verify_section(name: str, cases: list[dict]) -> int:
    total = 0
    for rec in cases:
        total += _verify_case(rec, f"{name}/{rec['label']}")
    return total


def _verify_sequential(cases: list[dict]) -> int:
    total_calls = 0
    for seq in cases:
        bg = np.random.PCG64(seq["seed_u64"])
        rng = np.random.Generator(bg)
        raw = RawPCG(seq["seed_u64"])
        for call in seq["calls"]:
            context = f"sequential/{seq['label']}/{call['label']}"
            out = _discrete_call_from_params(
                rng, call["method"], call, call["size"]
            )
            values = _discrete_values(out)
            assert values == call["values"], (
                context,
                "public API mismatch",
                call["values"],
                values,
            )
            assert len(values) == call["size"], context
            _assert_state(call, bg, context)
            mirrored = _mirror_call(raw, call)
            assert mirrored == call["values"], (
                context,
                "mirror mismatch",
                call["values"],
                mirrored,
            )
            _assert_state(call, raw.bg, f"{context}/mirror")
            total_calls += 1
    return total_calls


def main() -> int:
    if np.__version__ != "2.5.5":
        print(f"FAIL: NumPy 2.5.5 required, found {np.__version__}", file=sys.stderr)
        return 1
    data = json.loads((VECTORS_DIR / "discrete.json").read_text(encoding="utf-8"))
    assert data["numpy_version"] == np.__version__
    assert data["schema_version"] == 1
    sections = data["cases"]
    assert set(data["coverage"]) == set(sections)

    totals = {}
    for name in (
        "binomial",
        "poisson",
        "geometric",
        "negative_binomial",
        "hypergeometric",
        "logseries",
    ):
        totals[name] = _verify_section(name, sections[name])
    total_calls = _verify_sequential(sections["sequential"])

    for err in data["error_cases"]:
        try:
            _call_discrete_error_spec(err)
        except Exception as exc:  # noqa: BLE001 - verify exact contract
            assert type(exc).__name__ == err["expected_exception"], (
                err["label"],
                type(exc).__name__,
                err["expected_exception"],
            )
            assert str(exc) == err["expected_message"], (
                err["label"],
                str(exc),
                err["expected_message"],
            )
        else:
            raise AssertionError(f"expected error for {err['label']}")

    total_cases = sum(
        len(cases) for name, cases in sections.items()
    )
    print(
        "discrete verify OK: "
        f"{total_cases} cases across {len(sections)} sections "
        f"({len(data['error_cases'])} error contract cases), "
        f"{sum(totals.values())} output values, "
        f"{total_calls} sequential calls, mirrors verified"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
