# Data Provenance (`didimp-rs`)

This document records the exact empirical calibration sources and deterministic benchmark datasets used by `didimp-rs`.

## 1. Empirical Fleet Reference Data (`$REAL_DATA_DIR`)

| File | Verified Rows | Coverage Observed in File | Role in `didimp-rs` |
| --- | ---: | --- | --- |
| `cms_medicaid_sdud_real.csv` | 20,000 (8,206 positive non-suppressed rows) | State `AK`, `record_year = 2026`, `quarter` in `{1, 2}`, `utilization_type = FFSU` | Empirical outcome scale calibration (`log(medicaid_amount_reimbursed)`: mean `7.041125179698308`, sample SD `1.6025957308762175`). |
| `fdic_sod_hhi_real.csv` | 20,000 (`19,589` county + `411` state rows) | FDIC Summary of Deposits, `2019–2025`, 59 jurisdictions (`3,091` balanced U.S. counties across `50` state clusters in `2020–2025`, `M = 18,546` obs) | Direct real public-data empirical replication in [`examples/real_data_analysis.py`](../examples/real_data_analysis.py) and [`docs/EMPIRICAL_RESULTS.md`](EMPIRICAL_RESULTS.md) (staggered bank exit & non-staggered DOJ/FTC `HHI >= 2500` switching). |

Because `cms_medicaid_sdud_real.csv` in `$REAL_DATA_DIR` covers only one state (`AK`) and two quarters (`2026 Q1–Q2`), it cannot serve directly as a multi-state, multi-year policy-adoption panel. No raw real CSV files are copied into git.

## 2. Policy Adoption Timing Anchors (KFF)

Staggered adoption cohort years in `benchmarks/generate_data.py` are anchored to KFF (*Status of State Medicaid Expansion Decisions*, checked `2026-12-28`):

- **2015 wave:** Pennsylvania (Jan 1, 2015), Indiana (Feb 1, 2015), Alaska (Sep 1, 2015).
- **2016 wave:** Montana (Jan 1, 2016), Louisiana (Jul 1, 2016).
- **2019 wave:** Virginia (Jan 1, 2019), Maine (Jan 10, 2019; retroactive to Jul 2018).
- **2020 wave:** Idaho (Jan 1, 2020), Utah (Jan 1, 2020), Nebraska (Oct 1, 2020).
- **2021 wave:** Oklahoma (Jul 1, 2021), Missouri (Jul 1, 2021).
- **2023 wave:** South Dakota (Jul 1, 2023), North Carolina (Dec 1, 2023).
- **2014 wave & never-treated controls:** Representing the initial 2014 ACA expansion wave and non-expansion control group.

## 3. Deterministic Generated Benchmark Datasets (`benchmarks/data/*.csv`, gitignored)

All generated deterministically by `benchmarks/generate_data.py` with `seed = 42` (`numpy.random.default_rng(42)`), floating-point values formatted at full IEEE-754 precision (`%.17g`):

| File | Design | Units ($N$) | Periods ($T$) | Rows ($M$) | Clusters ($G$) | Columns |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `parity.csv` | Staggered binary (`2014`, `2016`, `2019`, never-treated) | 200 | 10 (`2012–2021`) | 2,000 | 50 | `unit_id,year,outcome,treatment,cluster_id,state,cohort` |
| `scale.csv` | Staggered binary (`2014`, `2015`, `2016`, `2019`, `2020`, `2021`, `2023`, never-treated) | 2,000 | 20 (`2006–2025`) | 40,000 | 50 | `unit_id,year,outcome,treatment,cluster_id,state,cohort` |
| `parity_switching.csv` | Non-staggered binary (stayers `0`/`1`, joiners `0->1`, reversing joiners `0->1->0`, leavers `1->0`) | 200 | 10 (`2012–2021`) | 2,000 | 50 | `unit_id,year,outcome,treatment,cluster_id,state` |

Outcomes are generated as `base_level + alpha_i + lambda_t + cluster_time_shock + AR(1)_noise + CATT`, where `base_level` equals the verified mean of `log(medicaid_amount_reimbursed)` from `cms_medicaid_sdud_real.csv` and `alpha_sd = 0.25 * sample_std(log(medicaid_amount_reimbursed))`.
