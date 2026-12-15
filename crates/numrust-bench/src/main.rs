//! Local benchmark harness comparing `numrust` (release build) against Python
//! NumPy 2.5.5 (`benchmarks/numpy_bench.py`).
//!
//! The harness is a development tool, not part of the published crates. It
//! uses only `std` for timing, JSON output, and argument parsing (no external
//! dependencies), deterministic inputs, warmup iterations, and reports the
//! median ns/op over configurable repeats.

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::process::Command;
use std::time::Instant;

use numrust::fft::{fft, Norm};
use numrust::linalg::{cholesky, matmul, solve, svd, svd_scratch_len};
use numrust::math::{exp, power, sqrt};
use numrust::{
    add, promote, sort, sum, ArrayView, ArrayViewMut, Axis, Complex128, DType, Generator, SortKind,
    PCG64,
};

enum Param {
    Int(i128),
    Float(f64),
    Bool(bool),
    Str(&'static str),
}

struct Params(Vec<(&'static str, Param)>);

impl Params {
    fn new(n: usize) -> Self {
        Self(vec![("n", Param::Int(n as i128))])
    }

    fn int(mut self, key: &'static str, value: impl Into<i128>) -> Self {
        self.0.push((key, Param::Int(value.into())));
        self
    }

    fn float(mut self, key: &'static str, value: f64) -> Self {
        self.0.push((key, Param::Float(value)));
        self
    }

    fn bool(mut self, key: &'static str, value: bool) -> Self {
        self.0.push((key, Param::Bool(value)));
        self
    }

    fn string(mut self, key: &'static str, value: &'static str) -> Self {
        self.0.push((key, Param::Str(value)));
        self
    }

    fn n(&self) -> usize {
        match self.0.first() {
            Some((_, Param::Int(v))) => *v as usize,
            _ => 1,
        }
    }

    fn to_json(&self) -> String {
        let mut out = String::from("{");
        for (idx, (key, value)) in self.0.iter().enumerate() {
            if idx > 0 {
                out.push_str(", ");
            }
            out.push('"');
            out.push_str(key);
            out.push_str("\": ");
            match value {
                Param::Int(v) => {
                    let _ = write!(out, "{v}");
                }
                Param::Float(v) => write_json_float(&mut out, *v),
                Param::Bool(v) => {
                    let _ = write!(out, "{v}");
                }
                Param::Str(v) => {
                    out.push('"');
                    out.push_str(&json_escape(v));
                    out.push('"');
                }
            }
        }
        out.push('}');
        out
    }
}

fn write_json_float(out: &mut String, value: f64) {
    if value.is_finite() && value.fract() == 0.0 {
        let _ = write!(out, "{value:.1}");
    } else {
        let _ = write!(out, "{value}");
    }
}

struct Case {
    name: &'static str,
    group: &'static str,
    description: &'static str,
    params: Params,
    iterations: usize,
    warmup: usize,
    repeats: usize,
    samples_ns: Vec<f64>,
    median_ns: f64,
    min_ns: f64,
    ns_per_element: f64,
}

struct Runner {
    warmup: usize,
    repeats: usize,
    cases: Vec<Case>,
}

impl Runner {
    fn new(warmup: usize, repeats: usize) -> Self {
        Self {
            warmup,
            repeats,
            cases: Vec::new(),
        }
    }

    fn add_case<F, R>(
        &mut self,
        name: &'static str,
        group: &'static str,
        description: &'static str,
        params: Params,
        iterations: usize,
        mut f: F,
    ) where
        F: FnMut() -> R,
    {
        for _ in 0..self.warmup {
            black_box(f());
        }
        let mut samples_ns = Vec::with_capacity(self.repeats);
        for _ in 0..self.repeats {
            let start = Instant::now();
            for _ in 0..iterations {
                black_box(f());
            }
            let elapsed_ns = start.elapsed().as_nanos() as f64;
            samples_ns.push(elapsed_ns / iterations as f64);
        }
        let median_ns = median(&samples_ns);
        let min_ns = samples_ns.iter().copied().fold(f64::INFINITY, f64::min);
        let n = params.n().max(1) as f64;
        self.cases.push(Case {
            name,
            group,
            description,
            params,
            iterations,
            warmup: self.warmup,
            repeats: self.repeats,
            samples_ns,
            median_ns,
            min_ns,
            ns_per_element: median_ns / n,
        });
    }
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let len = sorted.len();
    if len == 0 {
        return f64::NAN;
    }
    if len % 2 == 1 {
        sorted[len / 2]
    } else {
        0.5 * (sorted[len / 2 - 1] + sorted[len / 2])
    }
}

/// SplitMix64 deterministic generator shared with `benchmarks/numpy_bench.py`.
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn fill_u64(n: usize, seed: u64) -> Vec<u64> {
    let mut state = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(splitmix64_next(&mut state));
    }
    out
}

fn fill_f64(n: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let u = splitmix64_next(&mut state);
        let value = ((u >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0);
        out.push(value);
    }
    out
}

/// Symmetric diagonally dominant positive-definite matrix shared with Python.
fn spd_matrix(n: usize) -> Vec<f64> {
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let v = ((i * i + j * j + 3 * i * j) % 29) as f64 / 29.0;
            a[i * n + j] = 0.01 * v
                + if i == j {
                    1.0 + (i % 7) as f64 * 0.01
                } else {
                    0.0
                };
        }
    }
    a
}

fn solve_rhs(n: usize) -> Vec<f64> {
    (0..n).map(|i| ((i * 7 + 3) % 11) as f64 - 5.0).collect()
}

fn register_rng(runner: &mut Runner) {
    let throughput_n = 262_144usize;
    let raw_n = 262_144usize;
    let shuffle_n = 4096usize;

    runner.add_case(
        "rng.pcg64_seed",
        "rng",
        "Construct PCG64 from seed 42",
        Params::new(1).int("seed", 42),
        64,
        || {
            let rng = PCG64::new(42);
            black_box(rng.state())
        },
    );

    {
        let mut rng = PCG64::new(42);
        runner.add_case(
            "rng.raw_u64",
            "rng",
            "Draw raw u64 words via PCG64::next_u64 / PCG64.random_raw(N)",
            Params::new(raw_n).int("seed", 42),
            1,
            || {
                let mut acc = 0u64;
                for _ in 0..raw_n {
                    acc ^= rng.next_u64();
                }
                acc
            },
        );
    }

    for n in [1024usize, throughput_n] {
        let name = if n == 1024 {
            "rng.integers_u64_1024"
        } else {
            "rng.integers_u64_262144"
        };
        let mut rng = PCG64::new(42);
        let mut out = vec![0u64; n];
        runner.add_case(
            name,
            "rng",
            "Generator.integers uint64 in [0, 2^64)",
            Params::new(n)
                .int("seed", 42)
                .int("low", 0)
                .int("high", 1i128 << 64),
            1,
            || {
                rng.integers_u64(0, 1u128 << 64, &mut out, false).unwrap();
                black_box(out.as_slice());
            },
        );
    }

    {
        let mut gen = Generator::from_seed_u64(42);
        let mut out = vec![0i32; throughput_n];
        runner.add_case(
            "rng.integers_i32_262144",
            "rng",
            "Generator.integers int32 in [-2^31, 2^31)",
            Params::new(throughput_n)
                .int("seed", 42)
                .int("low", -(1i128 << 31))
                .int("high", 1i128 << 31),
            1,
            || {
                gen.integers::<i32>(-(1i128 << 31), Some(1i128 << 31), &mut out, false, false)
                    .unwrap();
                black_box(out.as_slice());
            },
        );
    }

    {
        let mut gen = Generator::from_seed_u64(42);
        let mut out = vec![0.0f64; throughput_n];
        runner.add_case(
            "rng.random_f64_262144",
            "rng",
            "Generator.random float64 in [0, 1)",
            Params::new(throughput_n).int("seed", 42),
            1,
            || {
                gen.random(&mut out);
                black_box(out.as_slice());
            },
        );
    }

    {
        let mut gen = Generator::from_seed_u64(42);
        let mut out = vec![0.0f64; throughput_n];
        runner.add_case(
            "rng.standard_normal_f64_262144",
            "rng",
            "Generator.standard_normal float64 (Ziggurat)",
            Params::new(throughput_n).int("seed", 42),
            1,
            || {
                gen.standard_normal(&mut out);
                black_box(out.as_slice());
            },
        );
    }

    {
        let mut gen = Generator::from_seed_u64(42);
        let mut out = vec![0.0f64; throughput_n];
        runner.add_case(
            "rng.exponential_f64_262144",
            "rng",
            "Generator.exponential(scale=1.0) float64",
            Params::new(throughput_n)
                .int("seed", 42)
                .float("scale", 1.0),
            1,
            || {
                gen.exponential(1.0, &mut out).unwrap();
                black_box(out.as_slice());
            },
        );
    }

    {
        let mut gen = Generator::from_seed_u64(42);
        let mut values: Vec<u64> = (0..shuffle_n as u64).collect();
        runner.add_case(
            "rng.shuffle_u64_4096",
            "rng",
            "Generator.shuffle in-place on uint64 array",
            Params::new(shuffle_n).int("seed", 42),
            1,
            || {
                gen.shuffle(&mut values);
                black_box(values.as_slice());
            },
        );
    }
}

fn register_core(runner: &mut Runner) {
    runner.add_case(
        "core.promote_dtype",
        "core",
        "NEP 50 dtype promotion microbenchmark (int32, float64)",
        Params::new(1).string("dtypes", "int32,float64"),
        1024,
        || black_box(promote(DType::Int32, DType::Float64)),
    );

    let n = 1_048_576usize;

    {
        let a = fill_u64(n, 7)
            .into_iter()
            .map(|v| v & 0xffff_ffff)
            .collect::<Vec<_>>();
        let b = fill_u64(n, 8)
            .into_iter()
            .map(|v| v & 0xffff_ffff)
            .collect::<Vec<_>>();
        let mut out = vec![0u64; n];
        runner.add_case(
            "core.add_u64_1m",
            "core",
            "ufunc add on uint64 arrays (wrapping-free inputs)",
            Params::new(n).int("seed", 7),
            1,
            || {
                let av = ArrayView::from_slice(&a, &[n]).unwrap();
                let bv = ArrayView::from_slice(&b, &[n]).unwrap();
                let ov = ArrayViewMut::from_slice(&mut out, &[n]).unwrap();
                add(av, bv, ov).unwrap();
                black_box(out.as_slice());
            },
        );
    }

    {
        let a = fill_f64(n, 7);
        let b = fill_f64(n, 8);
        let mut out = vec![0.0f64; n];
        runner.add_case(
            "core.add_f64_1m",
            "core",
            "ufunc add on float64 arrays",
            Params::new(n).int("seed", 7),
            1,
            || {
                let av = ArrayView::from_slice(&a, &[n]).unwrap();
                let bv = ArrayView::from_slice(&b, &[n]).unwrap();
                let ov = ArrayViewMut::from_slice(&mut out, &[n]).unwrap();
                add(av, bv, ov).unwrap();
                black_box(out.as_slice());
            },
        );
    }

    {
        let a = fill_u64(n, 9)
            .into_iter()
            .map(|v| v & 0xffff_ffff)
            .collect::<Vec<_>>();
        let mut out = [0u64; 1];
        runner.add_case(
            "core.sum_u64_1m",
            "core",
            "ufunc sum reduction over uint64 array (no overflow)",
            Params::new(n).int("seed", 9),
            1,
            || {
                let av = ArrayView::from_slice(&a, &[n]).unwrap();
                let ov = ArrayViewMut::from_slice(&mut out, &[]).unwrap();
                sum(av, Axis::All, false, ov).unwrap();
                black_box(out[0])
            },
        );
    }

    // numrust-ufunc's sort kernel is a stable insertion sort (O(n^2)); a
    // 65,536-element random sort is not practical, so use a small array and
    // document the algorithmic mismatch in the report.
    let sort_n = 2048usize;
    {
        let a = fill_f64(sort_n, 7);
        let mut out = vec![0.0f64; sort_n];
        runner.add_case(
            "core.sort_f64_2048",
            "core",
            "sort float64 array (numrust uses stable insertion sort)",
            Params::new(sort_n).int("seed", 7),
            1,
            || {
                let av = ArrayView::from_slice(&a, &[sort_n]).unwrap();
                let ov = ArrayViewMut::from_slice(&mut out, &[sort_n]).unwrap();
                sort(av, None, SortKind::Stable, ov).unwrap();
                black_box(out.as_slice());
            },
        );
    }
}

fn register_math(runner: &mut Runner) {
    let n = 65_536usize;
    let inputs: Vec<f64> = fill_f64(n, 11)
        .into_iter()
        .map(|u| 0.25 + 4.0 * u)
        .collect();

    {
        let mut out = vec![0.0f64; n];
        runner.add_case(
            "math.exp_f64_65536",
            "math",
            "exp on float64: scalar Rust loop vs vectorized np.exp",
            Params::new(n).int("seed", 11),
            1,
            || {
                for (dst, &x) in out.iter_mut().zip(inputs.iter()) {
                    *dst = exp(x);
                }
                black_box(out.as_slice());
            },
        );
    }

    {
        let mut out = vec![0.0f64; n];
        runner.add_case(
            "math.sqrt_f64_65536",
            "math",
            "sqrt on float64: scalar Rust loop vs vectorized np.sqrt",
            Params::new(n).int("seed", 11),
            1,
            || {
                for (dst, &x) in out.iter_mut().zip(inputs.iter()) {
                    *dst = sqrt(x);
                }
                black_box(out.as_slice());
            },
        );
    }

    {
        let mut out = vec![0.0f64; n];
        runner.add_case(
            "math.pow_f64_65536",
            "math",
            "power on float64 with exponent 1.3: scalar Rust loop vs vectorized np.power",
            Params::new(n).int("seed", 11).float("exponent", 1.3),
            1,
            || {
                for (dst, &x) in out.iter_mut().zip(inputs.iter()) {
                    *dst = power(x, 1.3);
                }
                black_box(out.as_slice());
            },
        );
    }
}

fn register_fft(runner: &mut Runner) {
    for &n in &[64usize, 256, 1024, 4096] {
        let name = match n {
            64 => "fft.fft_f64_64",
            256 => "fft.fft_f64_256",
            1024 => "fft.fft_f64_1024",
            _ => "fft.fft_f64_4096",
        };
        let input = fill_f64(n, 13);
        let mut out = vec![Complex128::new(0.0, 0.0); n];
        let mut scratch = vec![Complex128::new(0.0, 0.0); 4 * n];
        runner.add_case(
            name,
            "fft",
            "1-D complex FFT of real f64 input via caller-provided out/scratch",
            Params::new(n).int("seed", 13),
            1,
            || {
                fft(
                    &input,
                    &[n],
                    None,
                    Some(-1),
                    Norm::Backward,
                    &mut out,
                    &mut scratch,
                )
                .unwrap();
                black_box(out.as_slice());
            },
        );
    }
}

fn register_linalg(runner: &mut Runner) {
    let n = 32usize;

    {
        let a = fill_f64(n * n, 17);
        let b = fill_f64(n * n, 23);
        let mut out = vec![0.0f64; n * n];
        runner.add_case(
            "linalg.matmul_f64_32",
            "linalg",
            "Dense f64 matmul (n x n) @ (n x n)",
            Params::new(n).int("seed", 17),
            1,
            || {
                matmul(&a, &[n, n], &b, &[n, n], &mut out, &[n, n]).unwrap();
                black_box(out.as_slice());
            },
        );
    }

    {
        let a = spd_matrix(n);
        let b = solve_rhs(n);
        let mut out = vec![0.0f64; n];
        let mut work = vec![0.0f64; n * n];
        runner.add_case(
            "linalg.solve_f64_32",
            "linalg",
            "Solve A x = b for dense SPD f64 matrix",
            Params::new(n),
            1,
            || {
                solve(&a, &[n, n], &b, &[n], &mut out, &mut work).unwrap();
                black_box(out.as_slice());
            },
        );
    }

    {
        let a = spd_matrix(n);
        let mut out = vec![0.0f64; n * n];
        runner.add_case(
            "linalg.cholesky_f64_32",
            "linalg",
            "Lower Cholesky factorization of SPD f64 matrix",
            Params::new(n),
            1,
            || {
                cholesky(&a, &[n, n], false, &mut out).unwrap();
                black_box(out.as_slice());
            },
        );
    }

    {
        let sn = 16usize;
        let k = sn.min(sn);
        let a = fill_f64(sn * sn, 23)
            .into_iter()
            .map(|u| u - 0.5)
            .collect::<Vec<_>>();
        let mut s = vec![0.0f64; k];
        let work_len = svd_scratch_len(sn, sn, false, false);
        let mut work = vec![0.0f64; work_len];
        runner.add_case(
            "linalg.svd_f64_16",
            "linalg",
            "Singular values only (compute_uv=false) via one-sided Jacobi SVD",
            Params::new(sn).int("seed", 23).bool("compute_uv", false),
            1,
            || {
                svd(
                    &a,
                    &[sn, sn],
                    false,
                    false,
                    &mut [],
                    &mut s,
                    &mut [],
                    &mut work,
                )
                .unwrap();
                black_box(s.as_slice());
            },
        );
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn command_output(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program).args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

fn platform_string() -> String {
    command_output("uname", &["-srm"])
        .unwrap_or_else(|| format!("{} {}", env::consts::OS, env::consts::ARCH))
}

fn cpu_info() -> String {
    if cfg!(target_os = "macos") {
        if let Some(cpu) = command_output("sysctl", &["-n", "machdep.cpu.brand_string"]) {
            if !cpu.is_empty() {
                return cpu;
            }
        }
    }
    if cfg!(target_os = "linux") {
        if let Ok(text) = fs::read_to_string("/proc/cpuinfo") {
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("model name") {
                    if let Some((_, value)) = rest.split_once(':') {
                        return value.trim().to_string();
                    }
                }
            }
        }
    }
    env::consts::ARCH.to_string()
}

fn render_json(runner: &Runner, config: &Config) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str("  \"schema_version\": 1,\n");
    out.push_str("  \"language\": \"rust\",\n");
    out.push_str("  \"runtime\": {\n");
    out.push_str("    \"name\": \"rustc\",\n");
    let rustc = command_output("rustc", &["--version"]).unwrap_or_else(|| "unknown".to_string());
    let _ = writeln!(out, "    \"version\": \"{}\",", json_escape(&rustc));
    let _ = writeln!(out, "    \"debug_assertions\": {},", cfg!(debug_assertions));
    let _ = writeln!(
        out,
        "    \"target\": \"{}-{}\"",
        env::consts::ARCH,
        env::consts::OS
    );
    out.push_str("  },\n");
    out.push_str("  \"environment\": {\n");
    let _ = writeln!(
        out,
        "    \"platform\": \"{}\",",
        json_escape(&platform_string())
    );
    let _ = writeln!(out, "    \"os\": \"{}\",", json_escape(env::consts::OS));
    let _ = writeln!(out, "    \"arch\": \"{}\",", json_escape(env::consts::ARCH));
    let _ = writeln!(out, "    \"cpu\": \"{}\"", json_escape(&cpu_info()));
    out.push_str("  },\n");
    let _ = writeln!(
        out,
        "  \"config\": {{\"quick\": {}, \"warmup\": {}, \"repeats\": {}, \"timer\": \"std::time::Instant\"}},",
        config.quick, config.warmup, config.repeats
    );
    out.push_str("  \"cases\": [\n");
    for (idx, case) in runner.cases.iter().enumerate() {
        out.push_str("    {\n");
        let _ = writeln!(out, "      \"name\": \"{}\",", json_escape(case.name));
        let _ = writeln!(out, "      \"group\": \"{}\",", json_escape(case.group));
        let _ = writeln!(
            out,
            "      \"description\": \"{}\",",
            json_escape(case.description)
        );
        let _ = writeln!(out, "      \"params\": {},", case.params.to_json());
        let _ = writeln!(out, "      \"iterations\": {},", case.iterations);
        let _ = writeln!(out, "      \"warmup\": {},", case.warmup);
        let _ = writeln!(out, "      \"repeats\": {},", case.repeats);
        out.push_str("      \"samples_ns\": [");
        for (sidx, sample) in case.samples_ns.iter().enumerate() {
            if sidx > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "{sample:.3}");
        }
        out.push_str("],\n");
        let _ = writeln!(out, "      \"median_ns\": {:.3},", case.median_ns);
        let _ = writeln!(out, "      \"min_ns\": {:.3},", case.min_ns);
        let _ = writeln!(out, "      \"ns_per_element\": {:.6}", case.ns_per_element);
        out.push_str("    }");
        if idx + 1 < runner.cases.len() {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str("  ]\n}\n");
    out
}

struct Config {
    quick: bool,
    warmup: usize,
    repeats: usize,
    json_path: Option<String>,
}

fn parse_args() -> Result<Config, String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut quick = false;
    let mut warmup = None;
    let mut repeats = None;
    let mut json_path = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--quick" => quick = true,
            "--warmup" => {
                i += 1;
                let value = args.get(i).ok_or("--warmup requires a value")?;
                warmup = Some(value.parse::<usize>().map_err(|_| "invalid --warmup")?);
            }
            "--repeats" => {
                i += 1;
                let value = args.get(i).ok_or("--repeats requires a value")?;
                repeats = Some(value.parse::<usize>().map_err(|_| "invalid --repeats")?);
            }
            "--json" => {
                i += 1;
                let value = args.get(i).ok_or("--json requires a path")?;
                json_path = Some(value.clone());
            }
            "--help" | "-h" => {
                println!(
                    "Usage: numrust-bench [--json <path>] [--quick] [--warmup N] [--repeats N]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }
    Ok(Config {
        quick,
        warmup: warmup.unwrap_or(if quick { 1 } else { 3 }),
        repeats: repeats.unwrap_or(if quick { 3 } else { 25 }),
        json_path,
    })
}

fn main() {
    let config = match parse_args() {
        Ok(config) => config,
        Err(message) => {
            eprintln!("error: {message}");
            std::process::exit(2);
        }
    };

    eprintln!(
        "numrust-bench: warmup={} repeats={} quick={}",
        config.warmup, config.repeats, config.quick
    );
    let mut runner = Runner::new(config.warmup, config.repeats);
    register_rng(&mut runner);
    register_core(&mut runner);
    register_math(&mut runner);
    register_fft(&mut runner);
    register_linalg(&mut runner);

    println!("{:<32} {:>14} {:>12}", "case", "median ns/op", "ns/element");
    for case in &runner.cases {
        println!(
            "{:<32} {:>14.3} {:>12.3}",
            case.name, case.median_ns, case.ns_per_element
        );
    }

    let json = render_json(&runner, &config);
    if let Some(path) = &config.json_path {
        if let Some(parent) = Path::new(path).parent() {
            if !parent.as_os_str().is_empty() {
                if let Err(err) = fs::create_dir_all(parent) {
                    eprintln!("error: failed to create {}: {err}", parent.display());
                    std::process::exit(1);
                }
            }
        }
        if let Err(err) = fs::write(path, json) {
            eprintln!("error: failed to write {path}: {err}");
            std::process::exit(1);
        }
        eprintln!("wrote {path}");
    }
}
