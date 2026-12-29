# didimp-rs

**Sun–Abraham Interaction-Weighted DiD, de Chaisemartin–D'Haultfoeuille $\text{DID}_M$/$\text{DID}_\ell$, and Rambachan–Roth HonestDiD Sensitivity Analysis in Pure Base Rust**

`didimp-rs` is a zero-dependency Rust workspace (`didimp-core` library + `didimp` CLI) implementing three foundational Difference-in-Differences estimators and sensitivity tools in strict IEEE-754 `f64` arithmetic:

1. **Sun & Abraham (2021, *JoE*)** interaction-weighted (IW) event-study estimator for staggered adoption with exact cohort-share aggregation, Schur-complement two-way fixed effects projection, column-pivoted Householder QR, and cluster-robust variance estimation (both plug-in CRVE and Proposition 6 full influence-function SEs).
2. **de Chaisemartin & D'Haultfoeuille (2020, *AER*; 2024, *REStat*)** $\text{DID}_M$, $\text{DID}_M^{\text{pl}}$, dynamic $\text{DID}_\ell$, and multi-horizon placebo $\text{DID}_\ell^{\text{pl}}$ estimators supporting non-staggered binary or discrete treatment switchers (joiners and leavers, including reversals), exact analytical influence-function SEs, joint placebo Wald tests, and deterministic multi-core cluster bootstrap.
3. **Rambachan & Roth (2023, *REStud*)** HonestDiD sensitivity bounds under smoothness ($\Delta^{\text{SD}}(M)$), relative magnitudes ($\Delta^{\text{RM}}(\bar{M})$), second-difference relative magnitudes ($\Delta^{\text{SDRM}}(\bar{M})$), and optional shape restrictions—computing identified sets, optimal fixed-length confidence intervals (FLCI), Conditional and Hybrid Andrews–Roth–Pakes (ARP) confidence sets, and breakdown values via an exact pure-Rust two-phase Simplex LP solver.

## Why Pure Base Rust

Modern applied microeconomics and empirical finance pipelines typically stitch together Stata/R/Python wrappers, native BLAS/LAPACK shared libraries, external LP solvers (HiGHS/GLPK/MOSEK), and C++ extensions. That stack introduces solver version drift, ABI friction, interpreter-bound LP and bootstrap loops, and non-reproducible parallel RNG streams.

- **Zero external dependencies:** [`crates/didimp-core/Cargo.toml`](crates/didimp-core/Cargo.toml) has an empty `[dependencies]` section. [`crates/didimp-cli/Cargo.toml`](crates/didimp-cli/Cargo.toml) depends solely on `didimp-core` (custom zero-dependency CLI parser, RFC-4180 CSV reader/writer, JSON serializer, linear algebra, special functions, PRNG, and two-phase Simplex LP—all in Rust `std`).
- **Safety and numerical discipline:** `#![forbid(unsafe_code)]`, zero `unwrap()`/`expect()` calls in library code (all fallible paths return `Result<T, DidimpError>`), Neumaier compensated summation, Welford variance updates, column-pivoted Householder QR, log-space truncated normal CDFs, and Bland anti-cycling with periodic LU basis refactorization in Simplex.
- **Reproducible parallelism:** Multi-core execution uses `std::thread::scope` with counter-keyed `SplitMix64` / `Xoshiro256StarStar` substreams, yielding bit-for-bit identical output regardless of thread count or CPU architecture.

---

## Live Measured Benchmarks

All timings and cross-engine figures below come directly from [`benchmarks/results.json`](benchmarks/results.json) (measured `2026-12-29T17:23:54Z`, `primary_host: ms5`) and [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json).

**Benchmark workload (`benchmarks/data/scale.csv`):** Balanced staggered panel of $N = 2{,}000$ units $\times$ $T = 20$ years (`2006–2025`, $M = 40{,}000$ rows, $G = 50$ clusters, 8 adoption cohorts anchored to KFF Medicaid expansion timing and calibrated to real CMS Medicaid SDUD `cms_medicaid_sdud_real.csv` log-reimbursement scale; see [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md)). Each run executes all three estimators end-to-end (Sun–Abraham IW event study, dCDH $\text{DID}_M$/$\text{DID}_\ell$ with 200 cluster bootstrap replicates, and HonestDiD $\Delta^{\text{SD}}$ FLCI + $\Delta^{\text{RM}}$ Hybrid ARP + breakdowns) across 1 cold run and 3 warm runs.

### End-to-End Scale Benchmark (`scale.csv`, $M = 40{,}000$, median of 3 warm runs)

| Host | Threads (Rust) | Rust Cold (ms) | Rust Median (ms) | Rust CSV Load (ms) | Reference Engine | Ref Median (ms) | Same-Host Speedup |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `ms5` | 18 | 25.32 | **22.61** | 26.50 | Python 3.12.14 (`NumPy 2.6.0 / SciPy 1.18.1 / Pandas 3.1.2 / statsmodels 0.15.0`, load 11.18 ms, peak RSS 673.09 MB) | 6,819.18 | **301.64x** |
| `m4` | 10 | 32.09 | **30.80** | 24.32 | Python 3.12.13 (`NumPy 2.6.0 / SciPy 1.18.1 / Pandas 3.1.2 / statsmodels 0.15.0`, load 14.31 ms, peak RSS 650.39 MB) | 8,617.47 | **279.81x** |
| `m5` | 10 | 30.73 | **27.08** | 29.73 | R 4.6.2 (`fixest 0.14.2`, `data.table 1.18.6.1`, load 6.00 ms) | 1,096.00 | **40.47x** |
| `mm4` | 10 | 44.06 | **48.63** | 28.42 | StataNow 19.5 SE (load 135.00 ms) | 3,096.00 | **63.67x** |
| `b1` | — | — | *Skipped* | — | — | — | *`null` in `results.json`* |

*Notes:* Python cold runs were `6,802.56 ms` (`ms5`) and `8,633.88 ms` (`m4`). On `scale.csv`, warm run ranges for Rust were `22.57–22.63 ms` (`ms5`), `26.85–27.52 ms` (`m5`), `30.45–30.96 ms` (`m4`), and `46.91–53.12 ms` (`mm4`). R warm runs were `[1,125, 1,080, 1,096] ms` and StataNow warm runs were `[3,079, 3,096, 3,225] ms`.

### Per-Estimator Component Breakdown (`scale.csv`, warm median ms & same-host speedup)

| Estimator | `ms5`: Rust vs Python 3.12.14 | `m4`: Rust vs Python 3.12.13 | `m5`: Rust vs R 4.6.2 | `mm4`: Rust vs StataNow 19.5 SE |
| --- | --- | --- | --- | --- |
| **Sun & Abraham (2021)** | 3.21 vs 125.92 (**39.20x**) | 3.82 vs 163.43 (**42.82x**) | 3.43 vs 186.00 (**54.28x**) | 8.48 vs 2,633.00 (**310.34x**) |
| **dCDH $\text{DID}_M$/$\text{DID}_\ell$ (200 boot)** | 4.18 vs 26.92 (**6.44x**) | 4.85 vs 32.35 (**6.67x**) | 4.44 vs 36.00 (**8.10x**) | 5.54 vs 75.00 (**13.53x**) |
| **HonestDiD ($\Delta^{\text{SD}}$ + $\Delta^{\text{RM}}$)** | 15.20 vs 6,665.86 (**438.54x**) | 22.10 vs 8,419.41 (**381.02x**) | 19.26 vs 860.00 (**44.66x**) | 37.33 vs 394.00 (**10.55x**) |

### Single-Core vs. Multi-Core Rust Scaling (`scale.csv`, `threads_scaling` in `results.json`)

| Host | 1-Thread Total (ms) | SA / dCDH / HonestDiD (1T ms) | Max Threads | Multi-Thread Total (ms) | Scaling Speedup |
| --- | ---: | :---: | ---: | ---: | ---: |
| `ms5` | 61.00 | `3.34 / 4.57 / 53.08` | 18 | 22.61 | **2.70x** |
| `m5` | 60.49 | `3.33 / 4.48 / 52.75` | 10 | 27.08 | **2.23x** |
| `m4` | 67.17 | `3.52 / 4.92 / 58.76` | 10 | 30.80 | **2.18x** |
| `mm4` | 80.55 | `3.95 / 5.49 / 70.84` | 10 | 48.63 | **1.66x** |

### Parity Dataset Timings (`parity.csv`, $N = 200, T = 10, M = 2{,}000$)

| Engine | Host | Recorded Elapsed / Median (ms) | Component Breakdown / Notes |
| --- | --- | ---: | --- |
| `rust_parity` (`parity` cmd, 18T) | `ms5` | **57.50** | Full 4-variant Sun–Abraham + dCDH + HonestDiD + Conditional ARP |
| `didimp bench` (`parity_summary.json`, 18T) | `ms5` | **17.00** | Cold: `18.30 ms`; `408.83x` faster than Python (`6,950.12 ms`) |
| Python 3.12.14 | `ms5` | 6,950.12 | `sun_abraham`: 2.34 ms, `dcdh`: 3.09 ms, `honest_did`: 6,944.59 ms |
| Python 3.12.13 | `m4` | 8,917.65 | `sun_abraham`: 2.71 ms, `dcdh`: 3.84 ms, `honest_did`: 8,911.03 ms |
| R 4.6.2 (`fixest 0.14.2`) | `m5` | 1,098.00 | `sun_abraham`: 14.00 ms, `dcdh`: 5.00 ms, `honest_did`: 1,079.00 ms |
| StataNow 19.5 SE | `mm4` | 528.00 | `sun_abraham`: 11.00 ms, `dcdh`: 6.00 ms, `honest_did`: 511.00 ms |

### Cross-Host Bit-for-Bit Determinism (`scale.csv` `key_estimates`)

Across all four active Rust hosts (`rust_ms5` @ 18T, `rust_m5` @ 10T, `rust_m4` @ 10T, `rust_mm4` @ 10T), `max_abs_diff = 0.000e+00` across all 8 headline estimates:

- `sun_abraham_att_overall` = `0.7097469109451269` (`SE` = `0.01638403775955013`)
- `dcdh_did_m` = `0.44522126683891633` (`SE_analytical` = `0.02494506024990474`, `SE_bootstrap` = `0.024636541697502193`)
- `honest_did_original_estimate` = `0.44653911664507795`
- `honest_did_sd_id_breakdown` = `0.4382874237428291`
- `honest_did_rm_id_breakdown` = `27.771109107753727`

---

## Real Public-Data Empirical Validation

Alongside the parity and scale benchmarks, `didimp-rs` is validated directly on federal public microdata in [`examples/real_data_analysis.py`](examples/real_data_analysis.py) and [`docs/EMPIRICAL_RESULTS.md`](docs/EMPIRICAL_RESULTS.md) using the FDIC Summary of Deposits (`fdic_sod_hhi_real.csv`, `20,000` raw rows, balanced across `N = 3,091` U.S. counties $\times$ `T = 6` years `2020–2025` = `18,546` observations, clustered across `G = 50` state clusters):

- **Design 1 (Staggered Absorbing Bank Exit, `977` treated vs `2,114` never-treated counties):** Sun–Abraham overall ATT on `log(deposits_per_branch)` is `+0.0538` (`+5.53%`, plug-in SE `0.0076`, Prop. 6 full-IF SE `0.0078`, $t = +7.07$), decomposing to `-8.02%` total deposits minus `-12.84%` branches (exact identity residual `1.26e-15`). HonestDiD breakdown values at $e = 0$ are $M^*_{\text{CI}} = 0.0331$ ($\Delta^{\text{SD}}$) and $\bar{M}^*_{\text{CI}} = 1.9192$ ($\Delta^{\text{RM}}$).
- **Design 2 (Non-Staggered Reversible DOJ/FTC `HHI >= 2500` Switching):** `didimp` detects non-staggered reversals (`sunab` guard triggers `applicable = false`) and routes directly to dCDH, yielding $\widehat{\text{DID}}_M = +0.0736$ (analytical SE `0.0143`, bootstrap SE `0.0124`, `448` county-year switchers).

---

## Mathematical Formulation & Implemented Estimators

Full derivations, edge cases, complexity bounds, and solver details are documented in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md) (and an applied walkthrough is in [`docs/PHD_GUIDE.md`](docs/PHD_GUIDE.md)).

### 1. Sun & Abraham (2021, *Journal of Econometrics*) — IW Event-Study Estimator

For absorbing binary treatment with cohort $E_i = \min\{t : D_{it} = 1\}$ (excluding always-treated units with $E_i \le t_{\min}$ and using never-treated or last-treated units as control cohort $C$), `didimp-rs` estimates the saturated two-way fixed effects regression:

$$Y_{it} = \alpha_i + \lambda_t + \sum_{(e,\ell) \in \mathcal{L}_{\text{est}}} \delta_{e,\ell}\,\mathbf{1}\{E_i = e,\; t - E_i = \ell\} + X_{it}^\top \gamma + \varepsilon_{it}$$

using exact Frisch–Waugh–Lovell projection (closed-form balanced fast path, direct Cholesky Schur-complement solve for $T_{\text{est}} \le 512$, or Jacobi-preconditioned CG for $T_{\text{est}} > 512$) followed by column-pivoted Householder QR $\tilde{Z}_w \Pi = QR$ directly on the demeaned design matrix. Empirical cohort shares and the interaction-weighted (IW) dynamic estimand are:

$$\hat{w}_{e,\ell} = \frac{W_{e,\ell}}{\sum_{e' \in \mathcal{E}_\ell} W_{e',\ell}}, \qquad \hat{\nu}_\ell = \sum_{e \in \mathcal{E}_\ell} \hat{w}_{e,\ell}\,\hat{\delta}_{e,\ell}, \qquad \hat{\nu} = W_{\text{agg}}\,\hat{\theta}_1.$$

Both canonical cluster-robust variance estimators are supported over clusters $g \in \{1,\dots,G\}$ with cluster scores $u_g = \sum_{(i,t)\in g} w_{it}\tilde{z}_{1,it}\hat{\varepsilon}_{it}$ and influence vectors $\psi_g^{(\delta)} = W_{\text{agg}} H u_g$:

- **`PlugInCluster`** (matches `fixest::sunab(..., vcov = ~cluster)`): $\widehat{\Sigma}_{\hat{\nu}}^{\text{plug-in}} = c_{\text{dof}} \sum_{g=1}^G \psi_g^{(\delta)}(\psi_g^{(\delta)})^\top$.
- **`FullInfluenceFunction`** (Sun & Abraham 2021, Proposition 6; matches Stata `eventstudyinteract`): adds the cohort-share sampling-uncertainty term $\psi_{g,\ell}^{(w)} = W_{\cdot,\ell}^{-1} \sum_{(i,t)\in g} w_{it}\mathbf{1}\{E_i \in \mathcal{E}_\ell,\, t - E_i = \ell\}(\hat{\delta}_{E_i,\ell} - \hat{\nu}_\ell)$.

Exact degrees-of-freedom adjustments (`DofAdjustment`): `NestedSmallSample` (default, matching `fixest` / `reghdfe`), `FullSmallSample`, `ClusterOnly` ($G/(G-1)$), and `Asymptotic` ($1$).

### 2. de Chaisemartin & D'Haultfoeuille (2020, *AER*; 2024, *REStat*) — $\text{DID}_M$ & $\text{DID}_\ell$

For general (non-staggered, binary or discrete ordered) treatment $D_{it}$, units sharing baseline treatment $d$ at $t_{s-1}$ are partitioned into joiners ($S_{+,d,s}$: $D_{it_s} > d$), leavers ($S_{-,d,s}$: $D_{it_s} < d$), and stayers ($S_{0,d,s}$: $D_{it_s} = d$):

$$U_+ = \sum_{s,d:\,N_{+,d,s},N_{0,d,s}>0} N_{+,d,s}\!\left(\overline{\Delta Y}_{+,d,s} - \overline{\Delta Y}_{0,d,s}\right), \qquad U_- = \sum_{s,d:\,N_{-,d,s},N_{0,d,s}>0} N_{-,d,s}\!\left(\overline{\Delta Y}_{0,d,s} - \overline{\Delta Y}_{-,d,s}\right),$$

$$\widehat{\text{DID}}_M = \frac{U_+ + U_-}{V_+ + V_-},$$

where $V_+ = \sum w_{i,s}(D_{i,t_s} - d)$ over joiners and $V_- = \sum w_{i,s}(d - D_{i,t_s})$ over leavers. The one-period placebo $\widehat{\text{DID}}_M^{\text{pl}}$ replaces $\Delta Y_{i,s}$ with the lagged difference $\Delta Y_{i,s-1}$ on units with stable lagged treatment $D_{i,t_{s-2}} = D_{i,t_{s-1}} = d$.

For multi-period intertemporal effects relative to each unit's first switch period $f_i$ and sign $S_i = \operatorname{sgn}(D_{i,t_{f_i}} - D_{i,0})$, dynamic estimates $\widehat{\text{DID}}_\ell$ compare $f_i - 1 + \ell$ against baseline $f_i - 1$ using not-yet-switched controls ($f_{i'} > f_i - 1 + \ell$):

$$\widehat{\text{DID}}_\ell = \frac{1}{N_\ell} \sum_{i \in \mathcal{S}_\ell} w_i\,S_i\!\left(\Delta_\ell Y_i - \overline{\Delta_\ell Y}_{d,f,\ell}^0\right), \qquad \widehat{\text{DID}}_\ell^{\text{norm}} = \frac{\widehat{\text{DID}}_\ell}{\overline{\Delta^D}_\ell}.$$

Baseline-anchored placebos $\widehat{\text{DID}}_\ell^{\text{pl}}$ use $\Delta_{-\ell} Y_i = Y_{i,t_{f_i-1-\ell}} - Y_{i,t_{f_i-1}}$, matching the sign convention required for direct downstream input into HonestDiD. Inference provides both closed-form analytical cluster-robust influence-function covariance (with joint $\chi^2$ Wald pre-trend test) and deterministic `std::thread::scope` cluster pairs bootstrap.

### 3. Rambachan & Roth (2023, *Review of Economic Studies*) — HonestDiD

Given an event-study vector $\hat{\beta} = (\hat{\beta}_{\text{pre}}^\top, \hat{\beta}_{\text{post}}^\top)^\top \sim \mathcal{N}(\beta, \Sigma)$ with omitted period $\delta_0 \equiv 0$, decomposition $\beta = (0^\top, \tau_{\text{post}}^\top)^\top + \delta$, and scalar target $\theta = \ell^\top \tau_{\text{post}}$, the identified set under $\delta \in \Delta$ is:

$$\mathcal{S}(\beta, \Delta) = \left[\;\ell^\top \beta_{\text{post}} - \sup_{\delta_{\text{post}}:\,(\beta_{\text{pre}},\delta_{\text{post}})\in\Delta} \ell^\top \delta_{\text{post}},\;\; \ell^\top \beta_{\text{post}} - \inf_{\delta_{\text{post}}:\,(\beta_{\text{pre}},\delta_{\text{post}})\in\Delta} \ell^\top \delta_{\text{post}}\;\right].$$

Implemented restriction families (optionally intersected with monotonicity or bias-sign shape constraints $A_{\text{shape}}\delta \le 0$):

- **Smoothness $\Delta^{\text{SD}}(M)$:** $\left|(\delta_{t+1} - \delta_t) - (\delta_t - \delta_{t-1})\right| \le M$ for all $t \in \{-\underline{T}+1,\dots,\bar{T}-1\}$, paired with optimal affine **Fixed-Length Confidence Intervals (FLCI)** solving the linear-trend cancellation condition and minimizing $\sigma(v)\,\operatorname{cv}_\alpha(\bar{b}(v; M)/\sigma(v))$.
- **Relative Magnitudes $\Delta^{\text{RM}}(\bar{M})$:** $|\delta_t - \delta_{t-1}| \le \bar{M}\max_{s\in\{-\underline{T}+1,\dots,0\}}|\delta_s - \delta_{s-1}|$ for $t \in \{1,\dots,\bar{T}\}$, encoded as a finite union of $2\underline{T}$ polyhedral cones.
- **Second-Difference Relative Magnitudes $\Delta^{\text{SDRM}}(\bar{M})$:** $|\Delta^2 \delta_t| \le \bar{M}\max_{s\in\{-\underline{T}+1,\dots,-1\}}|\Delta^2 \delta_s|$ ($\underline{T} \ge 2$).

Robust confidence sets for polyhedra and unions use the **Conditional** and **Hybrid** Andrews–Roth–Pakes (2023) moment-inequality tests ($\kappa = \alpha/10$ default for Hybrid), solved via a pure-Rust exact two-phase Simplex LP with Bland anti-cycling and periodic LU basis refactorization, plus exact breakdown values $M^*_{\text{ID}}$ and $M^*_{\text{CI}}$ for any null benchmark $\theta_0$.

### Academic Citations

- Sun, L., & Abraham, S. (2021). Estimating dynamic treatment effects in event studies with heterogeneous treatment effects. *Journal of Econometrics*, 225(2), 175–199.
- de Chaisemartin, C., & D'Haultfoeuille, X. (2020). Two-Way Fixed Effects Estimators with Heterogeneous Treatment Effects. *American Economic Review*, 110(9), 2964–2996.
- de Chaisemartin, C., & D'Haultfoeuille, X. (2024). Difference-in-Differences Estimators of Intertemporal Treatment Effects. *Review of Economics and Statistics*, 106(2).
- Rambachan, A., & Roth, J. (2023). A More Credible Approach to Parallel Trends. *Review of Economic Studies*, 90(5), 2555–2591.
- Andrews, I., Roth, J., & Pakes, A. (2023). Inference for Linear Conditional Moment Inequalities. *Review of Economic Studies*, 90(6), 2763–2791.

---

## Quick Start

### Build from Source (Zero External Dependencies)

```bash
cargo build --release
```

The release binary is written to `target/release/didimp` (or `$CARGO_TARGET_DIR/release/didimp` if configured).

### CLI Usage

```bash
# Self-contained synthetic staggered + switching DiD + HonestDiD walkthrough
didimp demo

# Run full estimator suite (Sun-Abraham, dCDH, HonestDiD) on a panel CSV
didimp estimate --input benchmarks/data/parity.csv --method all --output out.json

# Run full parity JSON dump (all 4 Sun-Abraham variance/DOF variants + dCDH + HonestDiD)
didimp parity --input benchmarks/data/parity.csv --output parity.json

# Run cold + warm multi-core timing benchmark
didimp bench --input benchmarks/data/scale.csv --runs 3 --threads 0 --bootstrap-reps 200
```

Standalone estimator subcommands are also available: `didimp sunab`, `didimp dcdh`, and `didimp honestdid` (run `didimp --help` for column-override and inference flags).

### Python, R & Stata Wrappers (Zero Extra Crates)

Applied economics and finance researchers can invoke the compiled `didimp` release binary directly from Python, R, or Stata with zero FFI/PyO3/Rcpp extensions or extra crates. Each wrapper auto-discovers `target/release/didimp`, `$CARGO_TARGET_DIR/release/didimp`, `$DIDIMP_BIN`, or `didimp` on `$PATH`, marshals panel data through a temporary CSV, and parses the structured JSON output into native arrays, data frames, or `e()`/`r()` results.

#### Python ([`wrappers/python/didimp_py.py`](wrappers/python/didimp_py.py))

Requires only Python's standard library and `numpy` (`pandas`/`polars` DataFrames, column dicts, row-dict lists, structured NumPy arrays, and CSV paths are all accepted). Returns typed dataclasses with `numpy.ndarray` estimates, standard errors, `vcov` matrices, and HonestDiD sensitivity grids:

```python
from wrappers.python import didimp_py as didimp

panel = didimp.make_example_panel(n_units=24, n_periods=8, true_att=2.0)  # or a DataFrame / CSV path
res = didimp.estimate(panel, bootstrap_reps=200, full_if=True)

res.sun_abraham.event_times, res.sun_abraham.estimates, res.sun_abraham.vcov  # NumPy arrays
res.dcdh.did_m["estimate"], res.dcdh.dynamic_estimates
res.honest_did.smoothness_sd.id_breakdown, res.honest_did.relative_magnitude_rm.ci_lower
```

Run the built-in doctests and example directly:

```bash
python3 -m doctest -v wrappers/python/didimp_py.py
python3 wrappers/python/didimp_py.py
```

#### R ([`wrappers/r/didimp.R`](wrappers/r/didimp.R))

Uses `data.table::fwrite()` for fast CSV marshaling (with `utils::write.csv()` fallback) and a built-in pure base-R JSON parser (no `jsonlite` required). Returns a tidy `didimp_result` list containing `data.frame` tables and named `vcov` matrices:

```r
source("wrappers/r/didimp.R")

panel <- didimp_example_panel(n_units = 24L, n_periods = 8L, true_att = 2.0)
res   <- didimp(panel, bootstrap_reps = 200L, full_if = TRUE)
print(res)

res$sun_abraham$event_study             # tidy data.frame (event_time, estimate, std_error, ci_lower, ci_upper, ...)
res$sun_abraham$vcov                    # named numeric vcov matrix
res$dcdh$event_study                    # combined placebos + dynamic data.frame
res$honest_did$smoothness_sd$points     # Delta^SD identified sets & FLCI CIs
```

Standalone helpers are also provided: `didimp_sunab()`, `didimp_dcdh()`, and `didimp_honestdid()`.

#### Stata ([`wrappers/stata/didimp.ado`](wrappers/stata/didimp.ado))

Wraps `didimp` via temporary full-precision CSV + `shell` and parses JSON inside pure built-in Mata (zero SSC dependencies). Posts `e(b)` and `e(V)` (compatible with `ereturn display`, `test`, `esttab`, `coefplot`), stores matrices (`e(event_study)`, `e(dcdh_placebos)`, `e(dcdh_dynamic)`, `e(honest_sd)`, `e(honest_rm)`), and exposes headline scalars in both `e()` and `r()`:

```stata
adopath ++ "wrappers/stata"

didimp outcome treatment [aw=weight], unit(unit_id) time(year) cluster(cluster_id) ///
    covariates(x1 x2) fullif bootstrap(200)

display e(att_overall) e(att_overall_se) e(did_m) e(honest_sd_bd_id) e(honest_rm_bd_id)
display r(att_overall) r(did_m)          // headline scalars mirrored in r()
matrix list e(event_study)
matrix list e(honest_sd)
```

Use `method(sunab)`, `method(dcdh)`, or `method(honestdid)` to run an individual estimator, and `binary("/path/to/didimp")` (or environment variable `DIDIMP_BIN`) to override binary discovery.

### Rust Library API Example

```rust
use didimp_core::{
    compute_honest_did, estimate_dcdh, estimate_sun_abraham, DcdhConfig, EventStudyInput,
    HonestDidConfig, PanelCsvSchema, PanelData, Result, SunAbrahamConfig,
};
use std::path::Path;

fn run(csv_path: &Path) -> Result<()> {
    let schema = PanelCsvSchema {
        unit_col: "unit_id".into(),
        time_col: "year".into(),
        outcome_col: "outcome".into(),
        treatment_col: "treatment".into(),
        cohort_col: None,
        covariate_cols: vec![],
        weight_col: None,
        cluster_col: Some("cluster_id".into()),
    };
    let panel = PanelData::from_csv(csv_path, &schema)?;

    // 1. Sun & Abraham (2021) IW event-study estimator
    let sa = estimate_sun_abraham(&panel, &SunAbrahamConfig::default())?;

    // 2. de Chaisemartin & D'Haultfoeuille (2020/2024) DID_M / DID_l
    let dcdh = estimate_dcdh(&panel, &DcdhConfig::default())?;

    // 3. Rambachan & Roth (2023) HonestDiD sensitivity (Delta^SD FLCI & Delta^RM Hybrid ARP)
    let es = EventStudyInput::from_sun_abraham(&sa)?;
    let sd = compute_honest_did(&es, &HonestDidConfig::smoothness_default(es.n_post, vec![0.0, 0.1, 0.25, 0.5]))?;
    let rm = compute_honest_did(&es, &HonestDidConfig::relative_magnitude_default(es.n_post, vec![0.0, 0.5, 1.0, 1.5, 2.0]))?;

    let _ = (dcdh, sd, rm);
    Ok(())
}
```

A complete end-to-end Rust replication script covering ACA Medicaid expansion, non-staggered reversals, and HonestDiD breakdown curves can also be run via `cargo run --release --example phd_replication`.

---

## Numerical Parity & Verification

Target deterministic parity tolerance is **`1e-9`**. All checks below are measured against independent reference implementations in [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json) and [`benchmarks/results.json`](benchmarks/results.json) (`overall_pass: true`, **0 failures** across all deterministic checks).

### Deterministic Multi-Dataset Parity (`benchmarks/parity_summary.json`, `tol = 1e-9`)

| Estimator Suite | vs Python 3.12.14 (`ms5`) | vs StataNow 19.5 SE (`mm4`) | Status |
| --- | ---: | ---: | --- |
| **Sun & Abraham (4 variants, `parity` + `scale`)** | `1.318e-11` (`5,840` checks, `0` fail) | `2.546e-11` (`5,840` checks, `0` fail) | **PASS** |
| **dCDH $\text{DID}_M$, $\text{DID}_\ell$, placebos, IF SEs, Wald** | `1.776e-15` (`321` checks, `0` fail) | `1.332e-15` (`214` checks, `0` fail) | **PASS** |
| **HonestDiD ($\Delta^{\text{SD}}$, FLCI, $\Delta^{\text{RM}}$, Cond. ARP, breakdowns)** | `3.493e-11` (`359` checks, `0` fail) | `1.513e-10` (`234` checks, `0` fail) | **PASS** |

*Worst-case keys in `benchmarks/parity_summary.json`:* `scale.sun_abraham.plug_in_asymptotic.es[10].t_stat` (Sun–Abraham), `scale.dcdh.joint_placebo_test.statistic` (dCDH), and `scale.honest_did.relative_magnitude_rm.breakdown.id` (HonestDiD).

### `parity.csv` Cross-Engine Check (`benchmarks/results.json`: `rust_parity` vs Python, R 4.6.2, StataNow 19.5 SE)

| Check Group (`parity.csv`) | vs Python 3.12.14 (`ms5`) | vs R 4.6.2 (`m5`) | vs StataNow 19.5 SE (`mm4`) | Status |
| --- | ---: | ---: | ---: | --- |
| **Sun & Abraham (4 variants, 384 scalar checks)** | — *(covered in 5,840-check sweep above)* | `1.844e-11` | `1.361e-12` | **PASS** |
| **dCDH scalar & horizon checks (22 checks)** | `5.551e-17` | `1.665e-16` | `1.110e-16` | **PASS** |
| **HonestDiD ($\Delta^{\text{SD}}$, $\Delta^{\text{RM}}$, Cond. ARP, breakdowns; 35 checks)** | `2.328e-11` | `2.758e-09`\* | `2.328e-11` | **PASS**\* |

\*On `parity.csv`, `relative_magnitude_rm.breakdown.identified_set_breakdown` differs from R 4.6.2 by `2.758e-09` because tiny upstream `fixest` precision differences propagate into the large breakdown scalar (`55.1959`). All $\Delta^{\text{SD}}$ and $\Delta^{\text{RM}}$ identified sets, FLCI intervals, and Conditional ARP intervals at $\bar{M} \in \{0.5, 1.0\}$ match Python, R, and StataNow well within `1e-9` (e.g., Conditional ARP at $\bar{M} = 0.5$: Rust `[0.3919191649665694, 0.5203683991639776]` vs R `[0.39191916496619805, 0.5203683991635477]`, Python `[0.39191916496658064, 0.5203683991639894]`, and StataNow `[0.3919191649665892, 0.5203683991640022]`).

**Monte Carlo estimators (separate RNG streams, not bit-for-bit comparable):**
- **dCDH 200-rep cluster bootstrap SE** relative difference vs Python (`benchmarks/parity_summary.json`): `5.445%` (`parity.csv`), `6.421%` (`scale.csv`), `3.645%` (`parity_switching.csv`).
- **HonestDiD $\Delta^{\text{RM}}$ Hybrid ARP CI** (500 MC draws): max endpoint difference vs Python (`benchmarks/parity_summary.json`) is `1.014e-03` on `parity.csv` ($\bar{M} = 0.5$) and `1.303e-03` ($\bar{M} = 2.0$), and `8.00e-04` on `parity_switching.csv`.

### Running Verification Locally

All CI checks are 100% local (zero `.github/workflows` files):

```bash
# Run all 4 local CI gates: no-workflows check, cargo fmt, clippy -D warnings, release tests (66 tests)
bash scripts/verify.sh

# Regenerate deterministic datasets and run Rust vs Python/Stata parity check
python3 benchmarks/generate_data.py && python3 benchmarks/compare_parity.py
```

The release test suite contains **66 passing tests**: 24 unit tests in `didimp-core`, 34 integration tests in `didimp-core/tests/integration_tests.rs`, and 8 CLI tests in `didimp-cli/tests/cli_tests.rs`.

---

## Honest Limitations & Engineering Notes

- **Where Rust wins most:** On `scale.csv` ($M = 40{,}000$), `didimp-rs` achieves **`301.64x`** end-to-end speedup over Python 3.12 (`ms5`), **`279.81x`** over Python 3.12 (`m4`), **`40.47x`** over R 4.6.2 (`m5`), and **`63.67x`** over StataNow 19.5 SE (`mm4`). HonestDiD (`10.55x–438.54x`) and Sun–Abraham (`39.20x–310.34x`) gain the most from zero-allocation Simplex LP loops, exact closed-form/Schur FWL projection, and compiled QR without interpreter dispatch; dCDH (`6.44x–13.53x`) scales through cache-friendly array passes and `std::thread::scope` bootstrap draws.
- **Single-core vs. multi-core scaling:** On `scale.csv`, parallelizing across cores improves total runtime from `61.00 ms` (1T) to `22.61 ms` (18T) on `ms5` (`2.70x`) and `60.49 ms` (1T) to `27.08 ms` (10T) on `m5` (`2.23x`), driven primarily by HonestDiD (`53.08 ms -> 15.20 ms` on `ms5`), while Sun–Abraham (`3.34 ms -> 3.21 ms`) and dCDH (`4.57 ms -> 4.18 ms`) are already single-digit-millisecond operations at $M = 40{,}000$. Estimates remain bit-for-bit identical across thread counts (`max_abs_diff = 0.000e+00`).
- **Missing host / audit artifact notes:** Benchmark host `rust_b1` was skipped (`null`) in the current [`benchmarks/results.json`](benchmarks/results.json) snapshot. `docs/AUDIT_REPORT.md` is not present in this repository snapshot; empirical audit, provenance, and parity verification evidence reside in [`benchmarks/results.json`](benchmarks/results.json), [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json), [`docs/EMPIRICAL_RESULTS.md`](docs/EMPIRICAL_RESULTS.md), [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md), and [`scripts/verify.sh`](scripts/verify.sh).
- **Memory & FE projection regimes:** Sun–Abraham dense QR uses $O(M_{\text{est}}(J + K))$ memory. The Schur-complement two-way FE projector selects an exact balanced fast path when balanced and unweighted, direct Cholesky factorization for $T_{\text{est}} \le 512$, and Jacobi-preconditioned CG for $T_{\text{est}} > 512$.
- **Empirical fleet dataset scope:** `cms_medicaid_sdud_real.csv` in `$REAL_DATA_DIR` covers only state `AK` and quarters `2026 Q1–Q2` (`20,000` rows, `8,206` positive non-suppressed). Consequently, the multi-state `scale.csv` / `parity.csv` benchmarks are deterministically generated with KFF Medicaid expansion cohort timing calibrated to that empirical CMS log-reimbursement distribution, while full multi-state/multi-county real-data empirical validation uses `fdic_sod_hhi_real.csv` (`3,091` U.S. counties $\times$ `6` years).

## License

MIT License. See [`LICENSE`](LICENSE).
