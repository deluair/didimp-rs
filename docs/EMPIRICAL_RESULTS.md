# Real Public-Data Empirical Results (`didimp-rs`)

All estimates, standard errors, test statistics, confidence intervals, breakdown values, and timings in this document are computed directly by the compiled pure-Rust `didimp` CLI binary on verified Federal Deposit Insurance Corporation (FDIC) Summary of Deposits (SOD) public panel data via [`examples/real_data_analysis.py`](../examples/real_data_analysis.py). Zero synthetic outcomes or fabricated numbers appear anywhere in this report.

## 1. Agency Provenance & Dataset Selection

### Why `fdic_sod_hhi_real.csv` Was Selected from `$REAL_DATA_DIR`

An audit of all 23 real public datasets in `$REAL_DATA_DIR` confirmed that `cms_medicaid_sdud_real.csv` (20,000 rows) contains only a single state (`AK`) and two quarters (`2026 Q1–Q2`), making it suitable for outcome-scale calibration (see [`docs/DATA_PROVENANCE.md`](DATA_PROVENANCE.md)) but unusable as a multi-state, multi-year difference-in-differences panel. By contrast, **`fdic_sod_hhi_real.csv`** provides a full nationwide U.S. county-by-year banking panel (`2019–2025`, 20,000 rows) spanning 59 jurisdictions and over 3,100 counties per year—large enough to exercise all three `didimp-rs` estimators (Sun–Abraham IW, de Chaisemartin–D'Haultfoeuille $\text{DID}_M$/$\text{DID}_\ell$, and Rambachan–Roth HonestDiD) under both staggered absorbing treatment and reversible non-staggered switching.

### Exact Primary Source Provenance

| Field | Verified Value |
| --- | --- |
| **Primary Federal Agency** | Federal Deposit Insurance Corporation (FDIC) |
| **Official Dataset** | Summary of Deposits (SOD) — Annual Branch-Level Deposit Survey (County & State HHI Aggregates) |
| **Local Fleet File** | `$REAL_DATA_DIR/fdic_sod_hhi_real.csv` (`1,176,400` bytes) |
| **SHA-256 Checksum** | `06173ae40ba1ffe55ff0e8f1de89ded5422253d890b9dfabd4ff9e2be24f7c87` |
| **Dataset Vintage / Coverage** | Annual survey waves `2019–2025` (June 30 FDIC SOD snapshots) |
| **Raw Row Count** | `20,000` total data rows (`19,589` county rows + `411` state summary rows) |
| **Raw County Rows by Year** | `2019`: 398, `2020`: 3,201, `2021`: 3,201, `2022`: 3,201, `2023`: 3,199, `2024`: 3,195, `2025`: 3,194 |
| **Jurisdictions in Raw File** | `59` (50 U.S. states + DC + `8` territories/freely associated states: `AS, FM, GU, MH, MP, PR, PW, VI`) |
| **Analysis Panel Construction** | Restrict to `geo_level == county`, 50 U.S. states + DC, years `2020–2025` (`2019` covers only `398` counties in the 20k-row slice), strictly positive deposits/branches/HHI, balanced across all 6 years. |
| **Balanced Estimation Panel** | **`N = 3,091` U.S. counties × `T = 6` years (`2020–2025`) = `M = 18,546` county-year observations**, clustered at **`G = 50` state clusters** (49 states + DC). |
| **Excluded U.S. Jurisdictions / FIPS** | Connecticut (`CT`) is excluded by balanced-panel consistency (`17` FIPS codes: 8 legacy counties `09001–09015` in `2020–2022` migrated to 9 Census Planning Regions `09110–09190` starting in `2023`); `14` other county FIPS codes lacked all 6 annual waves; `1` had non-positive deposits/branches/HHI. |
| **Execution Environment** | Pure-Rust `didimp` (`--bootstrap-reps 200 --seed 42`, threads resolved = `18` on `Darwin arm64`, run `2026-12-29 17:12:14 UTC`) |

## 2. Panel Descriptive Statistics & Treatment Design

Across the balanced `2020–2025` panel (`M = 18,546` county-year rows, `N = 3,091` counties, `G = 50` states+DC):

| Variable | Mean | SD | P10 | Median | P90 | Min | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Total Deposits ($1,000s) | 5,505,902.9 | 42,260,133.8 | 121,885.0 | 589,431.5 | 5,409,064.0 | 2,279.0 | 1,774,447,976.0 |
| Bank Branches (count) | 25.26 | 63.27 | 2.00 | 10.00 | 50.00 | 1.00 | 1,698.00 |
| Unique Bank Institutions (count) | 8.18 | 8.60 | 2.00 | 6.00 | 16.00 | 1.00 | 116.00 |
| Deposits per Branch ($1,000s) | 90,618.0 | 282,639.5 | 36,603.4 | 66,214.4 | 129,910.8 | 2,279.0 | 14,370,026.9 |
| Deposit HHI (0–10,000 scale) | 3,428.7 | 2,214.9 | 1,374.6 | 2,771.1 | 6,127.4 | 509.0 | 10,000.0 |
| `log(deposits_per_branch)` | 11.1394 | 0.5669 | 10.5079 | 11.1007 | 11.7746 | 7.7315 | 16.4807 |
| `log(hhi)` | 7.9638 | 0.5838 | 7.2259 | 7.9270 | 8.7205 | 6.2324 | 9.2103 |
| `log(total_deposits)` | 13.4746 | 1.5826 | 11.7108 | 13.2869 | 15.5036 | 7.7315 | 21.2968 |
| `log(branches)` | 2.3352 | 1.2086 | 0.6931 | 2.3026 | 3.9120 | 0.0000 | 7.4372 |

### Two Real Empirical Treatment Designs

1. **Design 1 — Staggered Absorbing Local Bank Exit:** Treatment turns on permanently ($D_{it} = \mathbf{1}\{t \ge E_i\}$) in the first year $E_i \in \{2021, 2022, 2023, 2024, 2025\}$ that a county's number of distinct FDIC-insured institutions drops strictly below its `2020` baseline (`n_institutions_{i,t} < n_institutions_{i,2020}`). This yields **2,114 never-treated control counties** and **977 staggered-treated counties** across five cohorts: `2021` (375), `2022` (252), `2023` (143), `2024` (84), `2025` (123).
2. **Design 2 — Non-Staggered Reversible DOJ/FTC High-Concentration Regime:** Binary regime $D_{it} = \mathbf{1}\{\text{HHI}_{it} \ge 2500\}$ following the 2010 DOJ/FTC Horizontal Merger Guidelines "highly concentrated market" threshold. Across the `3,091` counties: `1,169` always below `2500`, `1,605` always at/above `2500`, `134` monotonic joiners (`0 -> 1`), `78` monotonic leavers (`1 -> 0`), and `105` multi-switch reversing counties (`252` county-year `0 -> 1` joiner transitions and `196` county-year `1 -> 0` leaver transitions).

## 3. Design 1 Results: Staggered Local Bank Exit (`2020–2025`)

All standard errors are clustered at the state level (`G = 50`). We report both Sun–Abraham plug-in CRVE (`fixest::sunab` convention) and Sun–Abraham Proposition 6 full influence-function SEs (`eventstudyinteract` convention, accounting for cohort-share sampling uncertainty), alongside dCDH $\text{DID}_M$, its one-period placebo $\text{DID}_M^{\text{pl}}$, the joint $\chi^2(2)$ placebo Wald test, and Rambachan–Roth HonestDiD breakdown values on the impact horizon ($e = 0$).

| Outcome | SA $\widehat{\text{ATT}}$ (% $\Delta$) | SE (Plug-In) | SE (Prop. 6 Full-IF) | $t$ (Plug-In) | dCDH $\widehat{\text{DID}}_M$ | dCDH SE (An. / Boot) | Joint Placebo $p$ | $\Delta^{\text{SD}}$ $M^*_{\text{CI}}$ | $\Delta^{\text{RM}}$ $\bar{M}^*_{\text{CI}}$ | CLI (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`log(deposits_per_branch)`** *(Primary)* | `+0.0538` (+5.53%) | 0.0076 | 0.0078 | +7.07 | `+0.0474` | 0.0079 / 0.0073 | 0.4744 | 0.0331 | 1.9192 | 28.38 |
| `log(hhi)` *(Concentration)* | `+0.1186` (+12.59%) | 0.0074 | 0.0075 | +16.13 | `+0.1148` | 0.0076 / 0.0076 | 0.0009 | 0.0944 | 4.3151 | 26.64 |
| `log(total_deposits)` *(Aggregate)* | `-0.0836` (-8.02%) | 0.0120 | 0.0122 | -6.99 | `-0.0711` | 0.0121 / 0.0119 | 0.0231 | 0.0469 | 2.7464 | 26.60 |
| `log(branches)` *(Footprint)* | `-0.1374` (-12.84%) | 0.0103 | 0.0103 | -13.38 | `-0.1185` | 0.0098 / 0.0100 | 1.03e-07 | 0.0959 | 9.9005 | 23.56 |

### Exact Economic & Algebraic Decomposition

Because $\log(\text{Deposits/Branch}) \equiv \log(\text{Total Deposits}) - \log(\text{Branches})$, Sun–Abraham and dCDH estimates satisfy the exact linear identity across every horizon:

- **Sun–Abraham overall ATT:** `-0.083619` (`log_total_deposits`, -8.02%) $-$ `(-0.137404)` (`log_branches`, -12.84%) $=$ **`+0.053785`** (`log_deposits_per_branch`, +5.53%); residual = `1.26e-15` (max across all 9 event times `e = -5..+4`: `2.44e-15`; dCDH `DID_M` residual: `3.47e-17`).
- **Economic interpretation:** Following a county's first net bank exit relative to `2020`, local deposit concentration jumps sharply (`log(HHI)` `+0.1186` log points, or `+12.59%`), aggregate county deposits fall by `-8.02%`, and physical branch counts contract more steeply (`-12.84%`), leaving surviving branches holding `+5.53%` more deposits per branch. Crucially, while total deposits and HHI exhibit mild pre-exit drift (joint placebo $p = 0.0231$ and $0.0009$), `log(deposits_per_branch)` displays flat, statistically indistinguishable pre-trends (all four pre-period Sun–Abraham coefficients have $p \ge 0.49$; dCDH joint placebo $\chi^2(2) = 1.4916$, $p = 0.4744$).

### Dynamic Event Study: Staggered Bank Exit $\to$ `log(deposits_per_branch)`

Omitted reference period is $e = -1$ (the year immediately preceding first bank exit). Sun–Abraham Prop. 6 Full-IF SEs widen the overall ATT standard error from `0.007608` to `0.007778` (`+2.23%`), illustrating cohort-share estimation uncertainty in real unbalanced-cohort data.

| Event Time ($e$) | SA IW Estimate | SE (Plug-In) | SE (Prop. 6 Full-IF) | 95% CI (Plug-In) | $p$-value | Cohorts | dCDH $\widehat{\text{DID}}_\ell$ / $\widehat{\text{DID}}_\ell^{\text{pl}}$ | dCDH SE (An. / Boot) | Switchers |
| ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `-5` | `-0.0006` | 0.0148 | 0.0148 | [-0.0302, +0.0291] | 0.9698 | 1 | — | — | — |
| `-4` | `+0.0036` | 0.0096 | 0.0096 | [-0.0156, +0.0228] | 0.7068 | 2 | — | — | — |
| `-3` | `+0.0051` | 0.0097 | 0.0096 | [-0.0143, +0.0246] | 0.5967 | 3 | `+0.0075` | 0.0122 / 0.0118 | 227 |
| `-2` | `-0.0026` | 0.0037 | 0.0037 | [-0.0101, +0.0049] | 0.4931 | 4 | `-0.0023` | 0.0036 / 0.0037 | 602 |
| `-1` *(ref)* | `0.0000` | — | — | — | — | — | `0.0000` *(base)* | — | — |
| `+0` | `+0.0480` | 0.0078 | 0.0079 | [+0.0323, +0.0637] | 1.40e-07 | 5 | `+0.0474` | 0.0079 / 0.0073 | 977 |
| `+1` | `+0.0536` | 0.0085 | 0.0087 | [+0.0365, +0.0706] | 7.88e-08 | 4 | `+0.0537` | 0.0086 / 0.0079 | 854 |
| `+2` | `+0.0501` | 0.0098 | 0.0101 | [+0.0303, +0.0698] | 5.73e-06 | 3 | `+0.0500` | 0.0101 / 0.0093 | 770 |
| `+3` | `+0.0561` | 0.0085 | 0.0087 | [+0.0390, +0.0732] | 2.83e-08 | 2 | `+0.0561` | 0.0086 / 0.0080 | 627 |
| `+4` | `+0.0732` | 0.0087 | 0.0087 | [+0.0557, +0.0907] | 4.55e-11 | 1 | — | — | — |

- **dCDH Static $\widehat{\text{DID}}_M$:** `+0.047437` (SE analytical `0.007860`, bootstrap `0.007317`, 95% CI `[+0.0331, +0.0618]`, $p = 8.99e-11$, `977` switchers); one-period placebo $\widehat{\text{DID}}_M^{\text{pl}} = +0.002340$ (SE `0.003563`, $p = 0.5317$).

## 4. Rambachan & Roth (2023) HonestDiD Sensitivity Analysis (`log(deposits_per_branch)`)

Target estimand: impact-horizon effect $\theta = \tau_{e=0}$ (`original_estimate = +0.047965`, `original_se = 0.007807`, 95% naive CI `[+0.0327, +0.0633]`), using `n_pre = 4` pre-periods (`[-5, -4, -3, -2]`) and `n_post = 4` post-periods (`[0, 1, 2, 3]`) from Sun–Abraham IW.

### Panel A: Smoothness Restrictions $\Delta^{\text{SD}}(M)$ (Optimal Affine FLCI)

Breakdown values against $H_0: \theta = 0$: **$M^*_{\text{ID}} = 0.0454$**, **$M^*_{\text{CI}} = 0.0331$**. (At $M = 0.00$, the plug-in identified set is empty because four noisy empirical pre-period estimates are not exactly collinear on a line, whereas the affine FLCI remains well-defined and strictly positive.)

| $M$ (Max Second-Difference Change) | Identified Set $\mathcal{S}(\beta, \Delta^{\text{SD}}(M))$ | 95% FLCI | Excludes 0? |
| ---: | :---: | :---: | :---: |
| `0.00` | Empty | [+0.0334, +0.0609] | Yes |
| `0.02` | [+0.0254, +0.0654] | [+0.0131, +0.0777] | Yes |
| `0.05` | [-0.0046, +0.0954] | [-0.0169, +0.1077] | No |
| `0.10` | [-0.0546, +0.1454] | [-0.0669, +0.1577] | No |
| `0.20` | [-0.1546, +0.2454] | [-0.1669, +0.2577] | No |

### Panel B: Relative Magnitudes $\Delta^{\text{RM}}(\bar{M})$ (Hybrid & Conditional ARP)

Breakdown values against $H_0: \theta = 0$: **$\bar{M}^*_{\text{ID}} = 6.2122$**, **$\bar{M}^*_{\text{CI}} = 1.9192$**. Even allowing post-exit parallel-trend violations up to **1.92× the largest pre-exit trend deviation**, the 95% Hybrid ARP confidence set strictly excludes zero.

| $\bar{M}$ | Identified Set $\mathcal{S}(\beta, \Delta^{\text{RM}}(\bar{M}))$ | 95% Hybrid ARP CI | 95% Conditional ARP CI | Hybrid Excludes 0? |
| ---: | :---: | :---: | :---: | :---: |
| `0.0` | [+0.0480, +0.0480] | [+0.0273, +0.0676] | — | Yes |
| `0.5` | [+0.0441, +0.0518] | [+0.0267, +0.0678] | [+0.0270, +0.0676] | Yes |
| `1.0` | [+0.0402, +0.0557] | [+0.0152, +0.0767] | [-0.0677, +0.1641] | Yes |
| `1.5` | [+0.0364, +0.0595] | [+0.0090, +0.0870] | — | Yes |
| `2.0` | [+0.0325, +0.0634] | [-0.0011, +0.1119] | — | No |

## 5. Design 2 Results: Non-Staggered DOJ/FTC High-Concentration Switching (`HHI >= 2500`)

Under the reversible treatment $D_{it} = \mathbf{1}\{\text{HHI}_{it} \ge 2500\}$, counties move both into (`0 -> 1` joiners) and out of (`1 -> 0` leavers) highly concentrated deposit markets.

- **Sun–Abraham Safety Guard Triggered:** `applicable = false` — `non-staggered treatment for unit '01053' at time 2025: treatment switched from 1 back to 0 (non-staggered; use dcdh)`. `didimp` refuses to run staggered IW estimation on non-absorbing treatment and routes directly to de Chaisemartin & D'Haultfoeuille.
- **dCDH $\widehat{\text{DID}}_M$ (`log(deposits_per_branch)`):** **`+0.0736`** (+7.64%; SE analytical `0.0143`, bootstrap `0.0124`, 95% CI `[+0.0493, +0.0980]`, $p = 3.14e-09$, `448` county-year switchers). Joiners (`0 -> 1`, weight `252`): `+0.0687`; leavers (`1 -> 0`, weight `196`): `+0.0800`.
- **Pre-Trend Diagnostics:** One-period placebo $\widehat{\text{DID}}_M^{\text{pl}} = +0.0164$ (SE `0.0059`, $p = 0.0079$); joint multi-horizon placebo Wald $\chi^2(2) = 3.9900$ ($p = 0.1360$, failing to reject joint pre-trends at 5%).
- **HonestDiD Sensitivity (fed directly from `source = "dcdh"`):** Smoothness $\Delta^{\text{SD}}$ breakdown $M^*_{\text{ID}} = 0.0647$, $M^*_{\text{CI}} = 0.0327$; Relative Magnitudes $\Delta^{\text{RM}}$ breakdown $\bar{M}^*_{\text{ID}} = 5.5662$, $\bar{M}^*_{\text{CI}} = 2.4117$.

| Horizon ($\ell$) | Type | dCDH Estimate | SE (Analytical) | SE (Bootstrap) | 95% CI | $p$-value | Switchers (Joiners / Leavers) |
| ---: | --- | ---: | ---: | ---: | :---: | ---: | ---: |
| `-3` | Placebo | `-0.0198` | 0.0143 | 0.0141 | [-0.0474, +0.0078] | 0.1595 | 107 (59 / 48) |
| `-2` | Placebo | `-0.0142` | 0.0067 | 0.0071 | [-0.0281, -0.0003] | 0.0458 | 219 (136 / 83) |
| `+0` | Dynamic | `+0.0788` | 0.0175 | 0.0153 | [+0.0488, +0.1089] | 2.76e-07 | 317 (195 / 122) |
| `+1` | Dynamic | `+0.0727` | 0.0192 | 0.0173 | [+0.0387, +0.1066] | 2.73e-05 | 283 (172 / 111) |
| `+2` | Dynamic | `+0.0838` | 0.0232 | 0.0206 | [+0.0434, +0.1242] | 4.82e-05 | 239 (148 / 91) |
| `+3` | Dynamic | `+0.0668` | 0.0194 | 0.0178 | [+0.0318, +0.1017] | 0.0002 | 176 (113 / 63) |

## 6. Measured Pure-Rust `didimp` CLI Runtime (`M = 18,546` Real Rows)

| Specification | `estimate` CSV Load (ms) | `estimate` Compute (ms) | `estimate` Total (ms) | `sunab --full-if` Wall (ms) | `honestdid` Compute (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1A: Staggered Bank Exit $\to$ `log(deposits_per_branch)` | 8.13 | 28.38 | 36.50 | 36.09 | 113.66 |
| 1B: Staggered Bank Exit $\to$ `log(hhi)` | 8.40 | 26.64 | 35.04 | 36.25 | 119.19 |
| 1C: Staggered Bank Exit $\to$ `log(total_deposits)` | 8.35 | 26.60 | 34.95 | 35.95 | 128.20 |
| 1D: Staggered Bank Exit $\to$ `log(branches)` | 9.14 | 23.56 | 32.71 | 31.10 | 112.72 |
| 2A: Switching `HHI >= 2500` $\to$ `log(deposits_per_branch)` | 8.30 | 15.29 | 23.59 | *(guard triggered)* | 64.77 |

## 7. Identification Caveats & Reproduction

- **Observational scope:** Local bank exits and HHI threshold crossings reflect bank mergers, branch rationalization, and local economic conditions rather than randomized assignment. Estimates above represent real empirical reduced-form event-study patterns and formal parallel-trends sensitivity bounds under Rambachan & Roth (2023), not structural causal elasticities without an exogenous merger or regulatory instrument.
- **No raw CSVs committed to git:** Raw fleet data remains in `$REAL_DATA_DIR`, temporary panel CSVs are written inside an ephemeral `tempfile.TemporaryDirectory()`, and `benchmarks/data/*.csv` remains gitignored.

### Exact Reproduction Command

```bash
cargo build --release --bin didimp
python3 examples/real_data_analysis.py
```
