# PhD Econometrics & Finance Guide: Modern DiD with `didimp-rs`

This guide maps causal-inference theory directly to runnable `didimp-rs` workflows. Every equation, diagnostic definition, and benchmark below matches [`docs/MATH_SPEC.md`](MATH_SPEC.md), [`benchmarks/results.json`](../benchmarks/results.json), and a live release run of [`examples/phd_replication.rs`](../examples/phd_replication.rs) (`cargo run --release --example phd_replication`, completed in **2.123 s** with 18 threads, 400 Monte Carlo replications per cell, zero external crates).

---

## 1. Choosing the Right Estimator (Research Design Decision Matrix)

| Treatment Assignment Design | Can `D_it` turn off or change dose? | Recommended Estimator in `didimp-rs` | Variance / Inference Default | Downstream Sensitivity |
| --- | --- | --- | --- | --- |
| **Staggered binary adoption** ($D_{it} \in \{0,1\}$, absorbing: $D_{it} \ge D_{it'}$ for $t > t'$) | No | **Sun & Abraham (2021)** IW (`estimate_sun_abraham`) | `PlugInCluster` (`fixest` parity) or `FullInfluenceFunction` (Prop. 6, `eventstudyinteract` parity); Student-$t_{G-1}$ | `EventStudyInput::from_sun_abraham(&sa)` $\to$ $\Delta^{\text{SD}}$ FLCI or $\Delta^{\text{RM}}$ Hybrid ARP |
| **Non-staggered binary / reversals** ($0 \to 1 \to 0$, $1 \to 0$) | Yes | **dCDH (2020/2024)** $\text{DID}_M$, $\text{DID}_\ell$ (`estimate_dcdh`) | `DcdhInference::Both` (analytical IF + deterministic cluster bootstrap) | `EventStudyInput::from_dcdh(&dcdh, false)` $\to$ $\Delta^{\text{SD}}$ FLCI or $\Delta^{\text{RM}}$ Hybrid ARP |
| **Discrete multi-valued dose** ($D_{it} \in \{0, 1, 2, \dots\}$) | Yes | **dCDH (2020/2024)** $\text{DID}_M$, $\text{DID}_\ell$, $\text{DID}_\ell^{\text{norm}}$ | Same; report both reduced-form $\widehat{\text{DID}}_\ell$ and cumulative-dose $\widehat{\text{DID}}_\ell^{\text{norm}}$ | Same (using reduced-form horizons) |
| **Plausible parallel-trends violations** | Either | **Rambachan & Roth (2023)** HonestDiD (`compute_honest_did`) | `Flci` for $\Delta^{\text{SD}}(M)$; `Hybrid` ARP ($\kappa = \alpha/10$) for $\Delta^{\text{RM}}(\bar{M})$ | Breakdown values $M^*_{\text{ID}}, M^*_{\text{CI}}, \bar{M}^*_{\text{ID}}, \bar{M}^*_{\text{CI}}$ |

**Never use static TWFE OLS** ($Y_{it} = \alpha_i + \lambda_t + \beta D_{it} + \varepsilon_{it}$) when adoption is staggered and treatment effects vary over time or across cohorts. In the Monte Carlo study below (Section 4), static TWFE suffers a **$-0.47$ bias** on a true target of **$+0.69$** and **0.000 empirical 95% CI coverage** for every $G \ge 40$.

---

## 2. Exact Equations and Identification Assumptions

### 2.1 Why Static TWFE Fails

Under staggered adoption with absorbing treatment $E_i = \min\{t : D_{it} = 1\}$, static TWFE identifies a weighted sum of cohort-by-period treatment effects $\text{CATT}_{e,\ell} = \mathbb{E}[Y_{i,e+\ell} - Y_{i,e+\ell}^\infty \mid E_i = e]$ where **already-treated units act as controls** for later-treated cohorts. When effects grow with exposure duration $\ell$, subtracting an already-treated cohort's rising effect generates **negative weights** (de Chaisemartin & D'Haultfoeuille 2020, Theorem 1) and cross-period contamination in conventional TWFE event studies (Sun & Abraham 2021, Proposition 2).

### 2.2 Sun & Abraham (2021, *JoE*) — Interaction-Weighted (IW) Event Study

**Identification assumptions:**
1. **Absorbing binary treatment:** $D_{it} \in \{0, 1\}$ and $D_{it} \ge D_{it'}$ for $t > t'$. (If violated, `estimate_sun_abraham` returns `Err(DidimpError::NonStaggeredTreatment { .. })`.)
2. **Cohort-specific parallel trends (Assumption 1):** For all $e \in \mathcal{E}$ and $t \neq t'$, $\mathbb{E}[Y_{it}^\infty - Y_{it'}^\infty \mid E_i = e]$ does not depend on $e$.
3. **No anticipation (Assumption 2):** $Y_{it}^e = Y_{it}^\infty$ for all $t < e$ (or for $t < e - k$ when shifting `ref_periods`).

**Target estimand:**
$$\nu_\ell = \sum_{e \in \mathcal{E}_\ell} \Pr(E_i = e \mid E_i \in \mathcal{E}_\ell,\; t - E_i = \ell)\,\text{CATT}_{e,\ell}.$$

**Three-step estimator:**
1. **Saturated TWFE regression** (excluding always-treated units with $E_i \le t_{\min}$; using control cohort $C = \{\infty\}$ under `ControlCohort::NeverTreated` or $C = \{e_{\max}\}$ trimmed to $t < e_{\max}$ under `ControlCohort::LastTreated`):
   $$Y_{it} = \alpha_i + \lambda_t + \sum_{(e,\ell)\in\mathcal{L}_{\text{est}}} \delta_{e,\ell}\,\mathbf{1}\{E_i = e,\; t - E_i = \ell\} + X_{it}^\top \gamma + \varepsilon_{it}.$$
   Solved via exact Schur-complement two-way FE projection (`TwoWayFeProjector`: balanced $O(M)$ fast path, direct Cholesky for $T_{\text{est}} \le 512$, Jacobi PCG for $T_{\text{est}} > 512$) followed by column-pivoted Householder QR $\tilde{Z}_w \Pi = QR$ directly on the demeaned design matrix.
2. **Empirical cohort-share aggregation:**
   $$\hat{w}_{e,\ell} = \frac{W_{e,\ell}}{\sum_{e' \in \mathcal{E}_\ell} W_{e',\ell}}, \qquad \hat{\nu}_\ell = \sum_{e \in \mathcal{E}_\ell} \hat{w}_{e,\ell}\,\hat{\delta}_{e,\ell}, \qquad \hat{\nu} = W_{\text{agg}}\hat{\theta}_1.$$
3. **Cluster-robust variance** ($G$ clusters, bread $H = R_{11}^{-1}R_{11}^{-\top}$, scores $u_g = \sum_{(i,t)\in g} w_{it}\tilde{z}_{1,it}\hat{\varepsilon}_{it}$, $\psi_g^{(\delta)} = W_{\text{agg}} H u_g$):
   - **`VarianceMethod::PlugInCluster`** (default; matches `fixest::sunab(..., vcov = ~cluster)`):
     $$\widehat{\Sigma}_{\hat{\nu}}^{\text{plug-in}} = c_{\text{dof}} \sum_{g=1}^G \psi_g^{(\delta)} (\psi_g^{(\delta)})^\top.$$
   - **`VarianceMethod::FullInfluenceFunction`** (Sun & Abraham 2021, Prop. 6; matches Stata `eventstudyinteract`): adds cohort-share sampling uncertainty $\psi_{g,\ell}^{(w)} = W_{\cdot,\ell}^{-1}\sum_{(i,t)\in g} w_{it}\mathbf{1}\{E_i \in \mathcal{E}_\ell, t - E_i = \ell\}(\hat{\delta}_{E_i,\ell} - \hat{\nu}_\ell)$:
     $$\widehat{\Sigma}_{\hat{\nu}}^{\text{SA}} = c_{\text{dof}} \sum_{g=1}^G (\psi_g^{(\delta)} + \psi_g^{(w)})(\psi_g^{(\delta)} + \psi_g^{(w)})^\top.$$

**Small-sample DOF scaling (`DofAdjustment`):**

| Variant | Formula $c_{\text{dof}}$ | Reference Parity |
| --- | --- | --- |
| `NestedSmallSample` (default) | $\dfrac{G}{G-1}\cdot\dfrac{M_{\text{est}}-1}{M_{\text{est}} - (p + d_{\text{FE, non-nested}})}$ | `fixest` default (`fixef.K="nested"`), Stata `reghdfe` |
| `FullSmallSample` | $\dfrac{G}{G-1}\cdot\dfrac{M_{\text{est}}-1}{M_{\text{est}} - (p + d_{\text{FE}})}$ | `fixest` (`fixef.K="full"`) |
| `ClusterOnly` | $\dfrac{G}{G-1}$ | Liang–Zeger small-cluster factor |
| `Asymptotic` | $1$ | Unadjusted sandwich |

### 2.3 de Chaisemartin & D'Haultfoeuille (2020, *AER*; 2024, *REStat*) — $\text{DID}_M$ & $\text{DID}_\ell$

**Identification assumptions:**
1. **No anticipation** with respect to future treatment changes.
2. **Parallel trends for stayers:** Units sharing baseline treatment $d$ at $t_{s-1}$ (or status-quo $D_{i,0} = d$ at $f_i - 1$) would have experienced identical average untreated/status-quo outcome evolutions in the absence of switching.
3. **Design flexibility:** Treatment may switch ON ($0 \to 1$), OFF ($1 \to 0$), reverse ($0 \to 1 \to 0$), or take discrete ordered doses $D_{it} \in \mathcal{D}$.

**Instantaneous switcher estimator $\widehat{\text{DID}}_M$ and placebo $\widehat{\text{DID}}_M^{\text{pl}}$:**
Partition units with $D_{i,t_{s-1}} = d$ into joiners $S_{+,d,s}$ ($D_{i,t_s} > d$), leavers $S_{-,d,s}$ ($D_{i,t_s} < d$), and stayers $S_{0,d,s}$ ($D_{i,t_s} = d$):
$$U_+ = \sum_{s,d:\,N_{+,d,s},N_{0,d,s}>0} N_{+,d,s}\!\left(\overline{\Delta Y}_{+,d,s} - \overline{\Delta Y}_{0,d,s}\right), \qquad U_- = \sum_{s,d:\,N_{-,d,s},N_{0,d,s}>0} N_{-,d,s}\!\left(\overline{\Delta Y}_{0,d,s} - \overline{\Delta Y}_{-,d,s}\right),$$
$$\widehat{\text{DID}}_M = \frac{U_+ + U_-}{V_+ + V_-}, \qquad \widehat{\text{DID}}_M^+ = \frac{U_+}{V_+}, \qquad \widehat{\text{DID}}_M^- = \frac{U_-}{V_-},$$
where $V_+ = \sum w_{i,s}(D_{i,t_s} - d)$ and $V_- = \sum w_{i,s}(d - D_{i,t_s})$. The placebo $\widehat{\text{DID}}_M^{\text{pl}}$ replaces $\Delta Y_{i,s}$ with $\Delta Y_{i,s-1}$ on units with stable lagged treatment $D_{i,t_{s-2}} = D_{i,t_{s-1}} = d$.

**Dynamic intertemporal effects $\widehat{\text{DID}}_\ell$ and baseline-anchored placebos $\widehat{\text{DID}}_\ell^{\text{pl}}$:**
With first switch index $f_i$ and initial direction $S_i = \operatorname{sgn}(D_{i,t_{f_i}} - D_{i,0})$:
$$\widehat{\text{DID}}_\ell = \frac{1}{N_\ell}\sum_{i \in \mathcal{S}_\ell} w_i S_i\!\left(\Delta_\ell Y_i - \overline{\Delta_\ell Y}_{d,f,\ell}^0\right), \qquad \widehat{\text{DID}}_\ell^{\text{norm}} = \frac{\widehat{\text{DID}}_\ell}{\overline{\Delta^D}_\ell},$$
$$\widehat{\text{DID}}_\ell^{\text{pl}} = \frac{1}{N_\ell^{\text{pl}}}\sum_{i \in \mathcal{S}_\ell^{\text{pl}}} w_i S_i\!\left(\Delta_{-\ell} Y_i - \overline{\Delta_{-\ell} Y}_{d,f,\ell}^{0,\text{pl}}\right), \qquad \Delta_{-\ell} Y_i = Y_{i,t_{f_i-1-\ell}} - Y_{i,t_{f_i-1}}.$$
Because $\Delta_{-\ell} Y_i$ is anchored at $f_i - 1$ (same baseline as $\Delta_\ell Y_i$), the stacked vector $(\widehat{\text{DID}}_{L_{\text{pl}}}^{\text{pl}}, \dots, \widehat{\text{DID}}_1^{\text{pl}}, \widehat{\text{DID}}_1, \dots, \widehat{\text{DID}}_{L_{\text{post}}})^\top$ maps directly to event times $(-1-L_{\text{pl}}, \dots, -2, 0, \dots, L_{\text{post}}-1)$ with omitted reference $-1$ — **no sign flip is needed** when passing to HonestDiD.

- **`DcdhPlaceboControlRule::StrictControlMatch`** (default, matches `DIDmultiplegtDYN`): control units stay unswitched through $f_i - 1 + \ell$. **`PreSwitchControl`** requires only $f_{i'} > f_i - 1$.
- **Joint pre-trend Wald test:** $W_{\text{pl}} = \hat{\beta}_{\text{pl}}^\top \widehat{\Sigma}_{\text{pl}}^{-1} \hat{\beta}_{\text{pl}} \overset{d}{\to} \chi^2_{L_{\text{pl}}}$.
- **Inference:** Exact analytical influence-function covariance (`AnalyticalInfluenceFunction`), deterministic multi-core cluster pairs bootstrap (`ClusterBootstrap`, bit-for-bit thread-count invariant), or `Both`.

### 2.4 Rambachan & Roth (2023, *REStud*) — HonestDiD Sensitivity Bounds

Given $\hat{\beta} = (\hat{\beta}_{\text{pre}}^\top, \hat{\beta}_{\text{post}}^\top)^\top \sim \mathcal{N}(\beta, \Sigma)$ with omitted period $\delta_0 \equiv 0$, decomposition $\beta = (0^\top, \tau_{\text{post}}^\top)^\top + \delta$, and target parameter $\theta = \ell^\top \tau_{\text{post}}$ (e.g., $\ell = e_1$ for impact period, $\ell = \bar{T}^{-1}\mathbf{1}_{\bar{T}}$ for post-treatment average), the identified set under $\delta \in \Delta$ is:
$$\mathcal{S}(\beta, \Delta) = \left[\;\ell^\top\beta_{\text{post}} - \sup_{\delta_{\text{post}}:\,(\beta_{\text{pre}},\delta_{\text{post}})\in\Delta}\ell^\top\delta_{\text{post}},\;\; \ell^\top\beta_{\text{post}} - \inf_{\delta_{\text{post}}:\,(\beta_{\text{pre}},\delta_{\text{post}})\in\Delta}\ell^\top\delta_{\text{post}}\;\right].$$

**Restriction classes (`DeltaRestriction`):**
- **Smoothness $\Delta^{\text{SD}}(M)$:** $|(\delta_{t+1}-\delta_t) - (\delta_t-\delta_{t-1})| \le M$ for all $t \in \{-\underline{T}+1,\dots,\bar{T}-1\}$. Bounds how sharply the differential trend *slope* can bend. Paired with optimal fixed-length confidence intervals (**FLCI**, `ConfidenceSetMethod::Flci`).
- **Relative magnitudes $\Delta^{\text{RM}}(\bar{M})$:** $|\delta_t - \delta_{t-1}| \le \bar{M}\max_{s\in\{-\underline{T}+1,\dots,0\}}|\delta_s - \delta_{s-1}|$ for all $t \in \{1,\dots,\bar{T}\}$, encoded as a union of $2\underline{T}$ polyhedral cones. Bounds post-treatment trend jumps relative to the worst observed pre-treatment jump. Paired with **Hybrid ARP** (`ConfidenceSetMethod::Hybrid`, default $\kappa = \alpha/10$).
- **Second-difference relative magnitudes $\Delta^{\text{SDRM}}(\bar{M})$:** $|\Delta^2 \delta_t| \le \bar{M}\max_{s\in\{-\underline{T}+1,\dots,-1\}}|\Delta^2 \delta_s|$ (requires $\underline{T} \ge 2$).
- **Optional shape restrictions (`ShapeRestrictions`):** `MonotonicityRestriction::{Increasing, Decreasing}` and `BiasSignRestriction::{Positive, Negative}`.

**Breakdown values (`BreakdownResult`):**
$$M^*_{\text{ID}} = \sup\{M \ge 0 : \theta_0 \notin \mathcal{S}(\hat{\beta}, \Delta(M))\}, \qquad M^*_{\text{CI}} = \sup\{M \ge 0 : \theta_0 \notin \mathcal{C}_{1-\alpha}(\Delta(M))\}.$$

---

## 3. Ten Common Empirical Pitfalls (Referee Checklist)

1. **Running static TWFE on staggered adoption.** Even with uniform positive effects in every cohort, dynamic ramp-ups cause static TWFE to place negative weights on early cohorts' later periods. Always verify against Sun & Abraham (2021) or dCDH (2020/2024).
2. **Pre-testing conditioning bias (Roth 2022).** Conditioning publication on "passing" a pre-trend test ($p > 0.05$) distorts size and coverage. Report HonestDiD breakdown values ($M^*_{\text{CI}}$ / $\bar{M}^*_{\text{CI}}$) whether or not an individual pre-period coefficient is statistically significant.
3. **Confusing an `Empty` plug-in identified set with an invalid CI.** In $\Delta^{\text{SD}}(M)$, if sampling noise pushes a pre-period second difference above $M$, the *plug-in* identified set $\mathcal{S}(\hat{\beta}, \Delta^{\text{SD}}(M))$ is empty—even when the true DGP satisfies exact parallel trends. The FLCI properly accounts for estimation noise and remains valid and non-empty (see Table 3 Panel A below at $M \le 0.04$).
4. **Always-treated units and missing never-treated controls.** Always-treated units ($E_i \le t_{\min}$) have no pre-period and are dropped automatically (`n_always_treated_dropped`). When no never-treated units exist, `ControlCohort::Auto` falls back to `LastTreated` and trims $t \ge e_{\max}$ (`n_post_control_obs_dropped`).
5. **Small-$G$ cluster distortion.** With $G = 20$ clusters, asymptotic normal tests over-reject. Use `InferenceDistribution::StudentT` + `DofAdjustment::NestedSmallSample` (or `FullInfluenceFunction`) and check your cluster count in `diagnostics.n_clusters`.
6. **Ignoring cohort-share sampling variance.** Under strong cohort heterogeneity, `PlugInCluster` treats empirical shares $\hat{w}_{e,\ell}$ as fixed, slightly understating SEs relative to Sun & Abraham Proposition 6 (`FullInfluenceFunction`). When presenting headline ATTs, report Prop. 6 SEs alongside plug-in SEs (in Section 4.1 below, Prop. 6 widens `SE(ATT_overall)` from `0.0162` to `0.0188` and improves $G=20$ coverage from `0.935` to `0.965`).
7. **Anticipation effects.** If treated units react one period before policy enactment ($k = -1$), normalizing $\ell_{\text{ref}} = -1$ biases every coefficient by the anticipation jump. Shift `ref_periods: vec![-2]` (or `--ref-period -2`).
8. **Feeding treatment reversals into Sun & Abraham.** `estimate_sun_abraham` explicitly rejects non-staggered data with `DidimpError::NonStaggeredTreatment`. Switch to `estimate_dcdh` whenever any unit switches off or changes dose.
9. **Using `ConfidenceSetMethod::Conditional` under $\Delta^{\text{RM}}(\bar{M})$.** As documented in [`README.md`](../README.md) and [`benchmarks/parity_summary.json`](../benchmarks/parity_summary.json), pure `Conditional` ARP under $\Delta^{\text{RM}}(\bar{M})$ currently shows a known parity discrepancy (`max_abs_diff = 0.6047` vs. Python/R/StataNow on `parity.csv` at $\bar{M}=0.5$). **Always use `ConfidenceSetMethod::Hybrid` for $\Delta^{\text{RM}}$ and `ConfidenceSetMethod::Flci` for $\Delta^{\text{SD}}$.**
10. **Bad controls and non-contiguous event grids.** Do not put post-treatment outcomes inside `covariate_cols`. When feeding `SunAbrahamResult` into `EventStudyInput::from_sun_abraham`, set `min_event_time` and `max_event_time` so event times are contiguous around `ref_period` (otherwise `from_sun_abraham` rejects non-uniform spacing).

---

## 4. Worked Walkthrough & Verified Results (`examples/phd_replication.rs`)

Reproduce every number below locally:

```bash
cargo run --release --example phd_replication
```

Measured runtime on 18 threads: **2.123 s** (release mode, zero external dependencies, deterministic `SplitMix64` / `Xoshiro256StarStar` substreams).

### 4.1 Monte Carlo Finite-Sample Performance (400 Replications, $\alpha = 0.05$, 4 Units/Cluster)

**Staggered Adoption** ($T = 10$, cohorts 2014/2016/2019/never-treated; true $H_1$ target $\text{ATT}^* = 0.6900$):

| $G$ ($N$) | SA Plug-In Size / Bias / Mean SE / RMSE / Cov / Power | SA Full IF Size / Bias / Mean SE / Cov | Naive TWFE Size / Bias / RMSE / Cov / Power |
| --- | --- | --- | --- |
| 20 (80) | `0.105` / `+0.0001` / `0.1446` / `0.1556` / `0.935` / `0.993` | `0.083` / `+0.0001` / `0.1691` / `0.965` | `0.052` / **`-0.4715`** / `0.4815` / **`0.035`** / `0.307` |
| 40 (160) | `0.060` / `+0.0017` / `0.1069` / `0.1069` / `0.943` / `1.000` | `0.060` / `+0.0017` / `0.1206` / `0.968` | `0.025` / **`-0.4685`** / `0.4741` / **`0.000`** / `0.672` |
| 80 (320) | `0.060` / `-0.0036` / `0.0774` / `0.0815` / `0.935` / `1.000` | `0.058` / `-0.0036` / `0.0853` / `0.955` | `0.043` / **`-0.4698`** / `0.4727` / **`0.000`** / `0.960` |
| 160 (640) | `0.058` / `-0.0015` / `0.0554` / `0.0546` / `0.965` / `1.000` | `0.052` / `-0.0015` / `0.0610` / `0.975` | `0.052` / **`-0.4690`** / `0.4704` / **`0.000`** / `1.000` |

**Non-Staggered Switching** ($T = 8$, joiners, reversing joiners, leavers; true $H_1$ target $\text{DID}_M^* = 0.3500$):

| $G$ ($N$) | $\text{DID}_M$ Size ($H_0$) | Placebo Wald Size ($H_0$) | Bias ($H_1$) | MC SD | Mean IF SE | RMSE | 95% Cov. | Power ($H_1$) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 (80) | `0.070` | `0.107` | `-0.0087` | `0.1455` | `0.1427` | `0.1456` | `0.932` | `0.657` |
| 40 (160) | `0.052` | `0.060` | `+0.0046` | `0.0974` | `0.1035` | `0.0974` | `0.955` | `0.915` |
| 80 (320) | `0.070` | `0.048` | `-0.0023` | `0.0770` | `0.0741` | `0.0769` | `0.945` | `0.993` |
| 160 (640) | `0.065` | `0.055` | `+0.0051` | `0.0518` | `0.0531` | `0.0520` | `0.948` | `1.000` |

**Finite-Sample Power Curve** ($G = 60, N = 240, R = 400, \alpha = 0.05$):

| `effect_scale` | 0.00 | 0.10 | 0.20 | 0.35 | 0.50 | 0.75 | 1.00 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SA Plug-In ($\text{ATT}^*$) | `0.075` (`0.000`) | `0.130` (`0.069`) | `0.312` (`0.138`) | `0.740` (`0.241`) | `0.960` (`0.345`) | `1.000` (`0.517`) | `1.000` (`0.690`) |
| SA Full IF | `0.068` | `0.125` | `0.305` | `0.725` | `0.958` | `1.000` | `1.000` |
| dCDH $\text{DID}_M$ ($\text{DID}_M^*$) | `0.058` (`0.000`) | `0.068` (`0.035`) | `0.120` (`0.070`) | `0.263` (`0.122`) | `0.547` (`0.175`) | `0.840` (`0.262`) | `0.975` (`0.350`) |

**Key takeaway:** Sun & Abraham and dCDH both exhibit near-zero bias, RMSE shrinking at the exact $G^{-1/2}$ rate (`0.1556 -> 0.1069 -> 0.0815 -> 0.0546` for SA), and well-calibrated 95% coverage across sample sizes. Note the exact `Prop. 6` trade-off: Full IF widens mean SE by ~10–17% under heterogeneous cohorts, cutting $G=20$ size distortion from `0.105` to `0.083`.

### 4.2 Worked Policy Study Diagnostics & Interpretation

Exercise 2A runs a deterministic synthetic state-year panel ($G = 50, N = 500, T = 14$, `2011–2024`, $M = 7{,}000$) anchored to KFF Medicaid expansion adoption waves and calibrated to verified `cms_medicaid_sdud_real.csv` log-reimbursement moments (`log_mean = 7.0411`, `log_sd = 1.6026`; see [`docs/DATA_PROVENANCE.md`](DATA_PROVENANCE.md)):

- **Overall & instantaneous estimates:** Naive TWFE = `0.2040` (`SE = 0.0271`); SA Plug-In $\widehat{\text{ATT}}_{\text{overall}}$ = `0.2244` (`SE = 0.0162`, 95% CI `[0.1918, 0.2571]`); SA Full-IF $\widehat{\text{ATT}}_{\text{overall}}$ = `0.2244` (`SE = 0.0188`, 95% CI `[0.1868, 0.2621]`); dCDH $\widehat{\text{DID}}_M$ = `0.1431` (`SE_IF = 0.0217`, `SE_boot = 0.0217`), matching SA impact horizon $\ell = 0$ (`0.1452`, `SE = 0.0208`).
- **Pre-trend diagnostics:** dCDH $\widehat{\text{DID}}_M^{\text{pl}} = -0.0007$ (`p = 0.9588`) and Joint Placebo Wald $\chi^2_3 = 3.3458$ (`p = 0.3413`) fail to reject parallel trends. Meanwhile, SA exhibits a single finite-sample blip at $\ell = -3$ (`-0.0383**`, `SE = 0.0165`), creating a sample pre-period second difference of `|-0.0276 - 2(-0.0383) + (-0.0016)| = 0.0474`.
- **How to read the HonestDiD Table 3 output in a paper:**
  - **$\Delta^{\text{SD}}(M)$ impact period ($\ell = 0$, $\hat{\theta}_0 = 0.1452$):** For $M \le 0.04$, the plug-in identified set is `Empty` (because the sample second difference is `0.0474`), yet the 95% FLCI remains valid and strictly positive (`[0.0502, 0.2370]` at $M = 0.04$). The breakdown is **$M^*_{\text{ID}} = 0.1436$**, **$M^*_{\text{CI}} = 0.0902$**: conclusions remain statistically significant unless post-treatment trend slope shifts exceed `0.090` log points per year-squared.
  - **$\Delta^{\text{SD}}(M)$ post-treatment average ($\bar{\ell} = \frac{1}{5}\mathbf{1}_5$, $\hat{\theta}_0 = 0.2290$):** Extrapolating linear trend uncertainty across 5 post-periods widens intervals much faster ($M^*_{\text{CI}} = 0.0146$), illustrating why smoothness bounds grow rapidly with horizon length (and why $M^*_{\text{ID}} = 0.0474$ coincides with the feasibility boundary of the sample pre-period second difference).
  - **$\Delta^{\text{RM}}(\bar{M})$ impact period ($\ell = 0$, Hybrid ARP, $\kappa = 0.005$):** **$\bar{M}^*_{\text{ID}} = 3.9527$**, **$\bar{M}^*_{\text{CI}} = 1.8998$**. Even if post-treatment violations were **1.9× as large** as the worst observed pre-period first difference, the 95% robust CI still excludes zero (`[0.0353, 0.2601]` at $\bar{M} = 1.5$, crossing zero between `1.5` and `2.0`).

Exercise 2B demonstrates **non-staggered policy reversals** ($G = 50, N = 300, T = 10$):
- `estimate_sun_abraham` safely refuses the panel with `NonStaggeredTreatment (first offending unit: ent_0204)`.
- `estimate_dcdh` recovers $\widehat{\text{DID}}_M = 0.2469$ (`SE_IF = 0.0278`, `SE_boot = 0.0287`), decomposing joiners ($\widehat{\text{DID}}_M^+ = 0.2008$) and leavers ($\widehat{\text{DID}}_M^- = 0.2986$), placebo $\widehat{\text{DID}}_M^{\text{pl}} = 0.0066$, Joint Placebo Wald $\chi^2_3 = 3.7780$ (`p = 0.2865`), reduced-form vs. cumulative-dose normalized dynamic effects (`l=4: RF=0.2008, Norm=0.0544, cum_dose=3.692`), and feeds directly into HonestDiD (`M*_ID = 0.2087, M*_CI = 0.1146`).

### 4.3 Diagnostic Fields Reference

| Struct | Key Field | Meaning / Action Threshold |
| --- | --- | --- |
| `SunAbrahamDiagnostics` | `n_always_treated_dropped` | Units treated at $t_{\min}$; verify expected sample share |
| `SunAbrahamDiagnostics` | `n_post_control_obs_dropped` | Non-zero when using `LastTreated` fallback ($t \ge e_{\max}$) |
| `SunAbrahamDiagnostics` | `n_fe_components` | Connected components $C_{\text{comp}}$; $> 1$ indicates disconnected panel blocks |
| `SunAbrahamDiagnostics` | `absorbed_fe_dof` / `non_nested_fe_dof` | Exact $d_{\text{FE}} = N_{\text{est}} + T_{\text{est}} - C_{\text{comp}}$ and non-nested count used in $c_{\text{dof}}$ |
| `SunAbrahamDiagnostics` | `design_rank` / `dropped_cells` | Column-pivoted QR numerical rank $p$ and any collinear `(cohort, rel_t)` cells |
| `DcdhDiagnostics` | `n_multi_switch_units` | Non-zero confirms reversals/multi-step changes (Sun–Abraham invalid) |
| `JointWaldTest` | `statistic`, `df`, `p_value` | Joint pre-trend $\chi^2_{L_{\text{pl}}}$ test; always pair with HonestDiD |
| `BreakdownResult` | `identified_set_breakdown`, `confidence_set_breakdown` | Largest $M^*$ or $\bar{M}^*$ excluding `null_value` (default `0.0`) |

---

## 5. Migrating Existing Stata, R, and Python Code to `didimp-rs`

Build the compiled release binary once (`cargo build --release`). All three wrappers auto-discover `target/release/didimp`, `$CARGO_TARGET_DIR/release/didimp`, `$DIDIMP_BIN`, or `didimp` on `$PATH` with **zero FFI/PyO3/Rcpp/SSC dependencies**.

### 5.1 Stata (`eventstudyinteract` / `did_multiplegt_dyn` / `honestdid` $\to$ `wrappers/stata/didimp.ado`)

**Before (separate SSC packages):**
```stata
eventstudyinteract y g_* , cohort(cohort) control_cohort(never_treated) absorb(unit_id year) vce(cluster state)
did_multiplegt_dyn y unit_id year d, effects(4) placebo(3) cluster(state)
honestdid, pre(1/3) post(4/8) mvec(0.5(0.5)2)
```

**After (`wrappers/stata/didimp.ado`, pure Mata JSON parser, posts `e(b)` / `e(V)`):**
```stata
adopath ++ "wrappers/stata"

didimp y d, unit(unit_id) time(year) cluster(state) fullif ///
    dynamic(4) placebo(3) bootstrap(200) seed(42)

ereturn display                   // works with esttab, coefplot, test
display e(att_overall) e(att_overall_se) e(did_m) e(honest_sd_bd_id) e(honest_rm_bd_id)
matrix list e(event_study)
matrix list e(honest_sd)
```
Use `method(sunab)`, `method(dcdh)`, or `method(honestdid)` to run a single estimator; add `covariates(x1 x2)` and `[aw=weight]` as needed.

### 5.2 R (`fixest::sunab` / `DIDmultiplegtDYN` / `HonestDiD` $\to$ `wrappers/r/didimp.R`)

**Before:**
```r
library(fixest); library(DIDmultiplegtDYN); library(HonestDiD)
est <- feols(y ~ sunab(cohort, year) | unit_id + year, data = df, cluster = ~state)
dyn <- did_multiplegt_dyn(df, "y", "unit_id", "year", "d", effects = 4, placebo = 3, cluster = "state")
rm  <- createSensitivityResults_relativeMagnitudes(betahat = coef(est), sigma = vcov(est), ...)
```

**After (`wrappers/r/didimp.R`, pure base-R JSON parser, uses `data.table::fwrite()` if installed):**
```r
source("wrappers/r/didimp.R")

res <- didimp(
  df,
  unit_col = "unit_id", time_col = "year", outcome_col = "y", treatment_col = "d",
  cluster_col = "state", full_if = TRUE, dynamic = 4L, placebo = 3L,
  bootstrap_reps = 200L, seed = 42L
)
res$sun_abraham$event_study            # tidy data.frame (event_time, estimate, std_error, ci_lower, ci_upper)
res$sun_abraham$vcov                   # named numeric matrix
res$dcdh$did_m                         # DID_M point est, SE_analytical, SE_bootstrap
res$honest_did$smoothness_sd$points    # Delta^SD identified sets & FLCI CIs
```
Standalone helpers: `didimp_sunab()`, `didimp_dcdh()`, `didimp_honestdid()`.

### 5.3 Python (`statsmodels` / SciPy LP $\to$ `wrappers/python/didimp_py.py`)

Only the standard library and `numpy` are required; accepts CSV paths, `pandas`/`polars` DataFrames, column dicts, row-dict lists, or structured NumPy arrays:

```python
from wrappers.python import didimp_py as didimp

res = didimp.estimate(
    df,
    unit_col="unit_id", time_col="year", outcome_col="y", treatment_col="d",
    cluster_col="state", full_if=True, dynamic=4, placebo=3,
    bootstrap_reps=200, seed=42,
)
res.sun_abraham.event_times, res.sun_abraham.estimates, res.sun_abraham.vcov
res.dcdh.did_m["estimate"], res.dcdh.dynamic_estimates
res.honest_did.smoothness_sd.id_breakdown, res.honest_did.relative_magnitude_rm.ci_lower
```
Standalone helpers: `didimp.sun_abraham()`, `didimp.dcdh()`, `didimp.honest_did()`.

### 5.4 CLI & Native Rust Library Equivalents

```bash
# CLI one-liner (JSON output)
didimp estimate --input panel.csv --method all --cluster-col state --bootstrap-reps 200 --output out.json
didimp sunab    --input panel.csv --cluster-col state --full-if
didimp dcdh     --input panel.csv --cluster-col state --dynamic 4 --placebo 3
```

```rust
use didimp_core::{
    compute_honest_did, estimate_dcdh, estimate_sun_abraham, DcdhConfig, EventStudyInput,
    HonestDidConfig, PanelCsvSchema, PanelData, Result, SunAbrahamConfig,
};

fn run(path: &std::path::Path) -> Result<()> {
    let schema = PanelCsvSchema {
        unit_col: "unit_id".into(), time_col: "year".into(),
        outcome_col: "y".into(), treatment_col: "d".into(),
        cohort_col: None, covariate_cols: vec![], weight_col: None,
        cluster_col: Some("state".into()),
    };
    let panel = PanelData::from_csv(path, &schema)?;
    let sa   = estimate_sun_abraham(&panel, &SunAbrahamConfig::default())?;
    let dcdh = estimate_dcdh(&panel, &DcdhConfig::default())?;
    let es   = EventStudyInput::from_sun_abraham(&sa)?;
    let _sd  = compute_honest_did(&es, &HonestDidConfig::smoothness_default(es.n_post, vec![0.0, 0.05, 0.10]))?;
    let _rm  = compute_honest_did(&es, &HonestDidConfig::relative_magnitude_default(es.n_post, vec![0.0, 0.5, 1.0, 1.5, 2.0]))?;
    let _ = dcdh;
    Ok(())
}
```

### 5.5 Verified Parity & Speedup Summary

Measured on `benchmarks/data/scale.csv` ($N = 2{,}000, T = 20, M = 40{,}000, G = 50$, median of 3 warm runs) and `parity.csv` ($M = 2{,}000$; full numbers in [`benchmarks/results.json`](../benchmarks/results.json) and [`benchmarks/parity_summary.json`](../benchmarks/parity_summary.json)):

| Reference Engine (Same Host) | End-to-End Speedup (`scale.csv`) | Sun–Abraham Parity (`parity.csv`) | dCDH Analytical Parity | HonestDiD $\Delta^{\text{SD}}$ / $\Delta^{\text{RM}}$ ID Set Parity |
| --- | ---: | ---: | ---: | ---: |
| Python 3.12 (`ms5`, 18T) | **73.84x** (`93.37` vs `6,894.53 ms`) | `2.593e-13` | `5.551e-17` | `1.443e-15` / `3.719e-15` |
| Python 3.12 (`m4`, 10T) | **65.23x** (`132.12` vs `8,618.47 ms`) | — | — | — |
| R 4.6.2 `fixest` (`m5`, 10T) | **8.90x** (`122.33` vs `1,089.00 ms`) | `1.884e-11` | `1.665e-16` | `2.559e-13` / `9.737e-13` |
| StataNow 19.5 SE (`mm4`, 10T) | **14.46x** (`175.92` vs `2,544.00 ms`) | `7.638e-13` | `1.110e-16` | `9.326e-15` / `4.152e-14` |

Across all 4 active Rust hosts (`ms5`, `m5`, `m4`, `mm4`), `max_abs_diff = 0.000e+00` across all 8 headline estimates.

---

## References

- Andrews, I., Roth, J., & Pakes, A. (2023). Inference for Linear Conditional Moment Inequalities. *Review of Economic Studies*, 90(6), 2763–2791.
- de Chaisemartin, C., & D'Haultfoeuille, X. (2020). Two-Way Fixed Effects Estimators with Heterogeneous Treatment Effects. *American Economic Review*, 110(9), 2964–2996.
- de Chaisemartin, C., & D'Haultfoeuille, X. (2024). Difference-in-Differences Estimators of Intertemporal Treatment Effects. *Review of Economics and Statistics*, 106(2).
- Rambachan, A., & Roth, J. (2023). A More Credible Approach to Parallel Trends. *Review of Economic Studies*, 90(5), 2555–2591.
- Roth, J. (2022). Pretest with Caution: Event-Study Estimates after Testing for Parallel Trends. *American Economic Review: Insights*, 4(3), 305–322.
- Sun, L., & Abraham, S. (2021). Estimating dynamic treatment effects in event studies with heterogeneous treatment effects. *Journal of Econometrics*, 225(2), 175–199.
