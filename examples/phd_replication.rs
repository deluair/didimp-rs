//! Worked PhD Empirical Replication & Monte Carlo Size/Power Study for `didimp-rs`.
//!
//! Run with:
//! ```bash
//! cargo run --release --example phd_replication
//! ```
//!
//! Zero external dependencies beyond `std` and `didimp_core`. All random draws use
//! counter-keyed `SplitMix64` / `Xoshiro256StarStar` substreams via `derive_draw_rng`,
//! guaranteeing bit-for-bit reproducibility regardless of thread count.
//!
//! Contents:
//! - Part 1A: Monte Carlo finite-sample size, bias, RMSE, mean SE, 95% CI coverage,
//!   and power for Sun & Abraham (2021) Plug-In vs. Full IF (Prop. 6) and
//!   naive static TWFE under staggered heterogeneous dynamic effects.
//! - Part 1B: Monte Carlo finite-sample performance for de Chaisemartin & D'Haultfoeuille
//!   (2020/2024) `DID_M` and joint placebo Wald test under non-staggered switching.
//! - Part 1C: Finite-sample power curve across effect sizes at `G = 60, N = 240`.
//! - Part 2A: Worked empirical-style policy study calibrated to verified CMS Medicaid SDUD
//!   log-reimbursement moments and KFF state adoption wave years (see
//!   `docs/DATA_PROVENANCE.md`), comparing Naive TWFE, Sun-Abraham, dCDH, and
//!   Rambachan & Roth (2023) HonestDiD (`Delta^SD` FLCI & `Delta^RM` Hybrid ARP).
//! - Part 2B: Non-staggered policy reversal demonstration showing Sun-Abraham's safety
//!   guard (`NonStaggeredTreatment`) and dCDH reduced-form vs. dose-normalized
//!   dynamic estimation plus HonestDiD sensitivity bounds.
//! - Part 3: Three publication-ready `booktabs` + `threeparttable` LaTeX tables.

#![forbid(unsafe_code)]

use std::thread;
use std::time::Instant;

use didimp_core::{
    compensated_dot, compensated_sum, compute_honest_did, derive_draw_rng, estimate_dcdh,
    estimate_sun_abraham, student_t_quantile, student_t_sf, ConfidenceInterval, ControlCohort,
    DcdhConfig, DcdhInference, DcdhResult, DidimpError, DofAdjustment, EventStudyInput,
    HonestDidConfig, HonestDidResult, IdentifiedSet, InferenceDistribution, PanelData,
    PanelObservation, Result, ShapeRestrictions, SunAbrahamConfig, SunAbrahamResult,
    TwoWayFeProjector, VarianceMethod,
};

const MC_REPS: usize = 400;
const ALPHA: f64 = 0.05;
const SAMPLE_SIZES_G: [usize; 4] = [20, 40, 80, 160];
const UNITS_PER_CLUSTER: usize = 4;
const POWER_CURVE_G: usize = 60;
const POWER_SCALES: [f64; 7] = [0.00, 0.10, 0.20, 0.35, 0.50, 0.75, 1.00];

// Verified empirical log-reimbursement moments from cms_medicaid_sdud_real.csv
// (documented in docs/DATA_PROVENANCE.md).
const CMS_LOG_MEAN: f64 = 7.041_125_179_698_308;
const CMS_LOG_SD: f64 = 1.602_595_730_876_217_5;

// ============================================================================
// Naive Static TWFE Baseline Estimator (for negative-weight bias comparison)
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct ScalarEstimate {
    estimate: f64,
    std_error: f64,
    p_value: f64,
    ci_lower: f64,
    ci_upper: f64,
}

fn estimate_naive_twfe(panel: &PanelData, alpha: f64) -> Result<ScalarEstimate> {
    let n_obs = panel.outcome.len();
    let n_units = panel.unit_labels.len();
    let n_periods = panel.periods.len();
    let n_clusters = panel.cluster_labels.len();
    if n_clusters < 2 {
        return Err(DidimpError::InsufficientDegreesOfFreedom {
            required: "n_clusters >= 2".to_string(),
            actual: format!("{n_clusters}"),
        });
    }

    let projector = TwoWayFeProjector::new(
        n_units,
        n_periods,
        panel.unit_idx.clone(),
        panel.time_idx.clone(),
        panel.weights.clone(),
    )?;
    let y_tilde = projector.project_vector(&panel.outcome)?;
    let d_tilde = projector.project_vector(&panel.treatment)?;

    let denom = compensated_dot(&d_tilde, &d_tilde);
    if denom <= 0.0 || !denom.is_finite() {
        return Err(DidimpError::SingularMatrix {
            context: "estimate_naive_twfe",
            detail: "treatment variation vanished after TWFE demeaning".to_string(),
        });
    }
    let numer = compensated_dot(&d_tilde, &y_tilde);
    let beta = numer / denom;

    let mut cluster_scores = vec![Vec::<f64>::new(); n_clusters];
    for i in 0..n_obs {
        let resid = y_tilde[i] - beta * d_tilde[i];
        cluster_scores[panel.cluster_idx[i]].push(d_tilde[i] * resid);
    }
    let mut sum_sq_terms = Vec::with_capacity(n_clusters);
    for scores in &cluster_scores {
        let u_g = compensated_sum(scores);
        sum_sq_terms.push(u_g * u_g);
    }
    let meat = compensated_sum(&sum_sq_terms);

    let g = n_clusters as f64;
    let m = n_obs as f64;
    let non_nested_fe = (n_periods.saturating_sub(1)) as f64;
    let denom_df = m - (1.0 + non_nested_fe);
    if denom_df <= 0.0 {
        return Err(DidimpError::InsufficientDegreesOfFreedom {
            required: format!("n_obs > {}", 1 + n_periods.saturating_sub(1)),
            actual: format!("{n_obs}"),
        });
    }
    let c_dof = (g / (g - 1.0)) * ((m - 1.0) / denom_df);
    let var = c_dof * meat / (denom * denom);
    let se = var.max(0.0).sqrt();

    let df = g - 1.0;
    let t_crit = student_t_quantile(1.0 - 0.5 * alpha, df)?;
    let p_value = if se > 0.0 {
        (2.0 * student_t_sf((beta / se).abs(), df)?).clamp(0.0, 1.0)
    } else if beta == 0.0 {
        1.0
    } else {
        0.0
    };

    Ok(ScalarEstimate {
        estimate: beta,
        std_error: se,
        p_value,
        ci_lower: beta - t_crit * se,
        ci_upper: beta + t_crit * se,
    })
}

// ============================================================================
// Data Generating Processes (DGPs)
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct StaggeredDgpParams {
    seed: u64,
    draw_idx: u64,
    n_clusters: usize,
    units_per_cluster: usize,
    effect_scale: f64,
}

fn staggered_true_att_overall(effect_scale: f64) -> f64 {
    // 2014 (35%, 8 post yrs, rel_t 0..=7): CATT = 0.30 + 0.18*l -> mean 0.93
    // 2016 (25%, 6 post yrs, rel_t 0..=5): CATT = 0.25 + 0.08*l -> mean 0.45
    // 2019 (20%, 3 post yrs, rel_t 0..=2): CATT = 0.15 + 0.02*l -> mean 0.17
    let num = 0.35 * 8.0 * 0.93 + 0.25 * 6.0 * 0.45 + 0.20 * 3.0 * 0.17;
    let den = 0.35 * 8.0 + 0.25 * 6.0 + 0.20 * 3.0;
    effect_scale * (num / den)
}

fn staggered_catt(cohort: i64, rel_t: i64, effect_scale: f64) -> f64 {
    if rel_t < 0 {
        return 0.0;
    }
    let l = rel_t as f64;
    let raw = match cohort {
        2014 => 0.30 + 0.18 * l,
        2016 => 0.25 + 0.08 * l,
        2019 => 0.15 + 0.02 * l,
        _ => 0.0,
    };
    effect_scale * raw
}

fn generate_staggered_panel(params: StaggeredDgpParams) -> Result<PanelData> {
    assert!(
        params.n_clusters.is_multiple_of(20),
        "n_clusters must be a multiple of 20"
    );
    let mut rng = derive_draw_rng(params.seed, params.draw_idx);
    let years: [i64; 10] = [2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021];

    let n_2014 = (params.n_clusters * 7) / 20;
    let n_2016 = (params.n_clusters * 5) / 20;
    let n_2019 = (params.n_clusters * 4) / 20;
    let n_never = params.n_clusters - n_2014 - n_2016 - n_2019;

    let mut cluster_cohorts = Vec::with_capacity(params.n_clusters);
    cluster_cohorts.extend(std::iter::repeat_n(Some(2014_i64), n_2014));
    cluster_cohorts.extend(std::iter::repeat_n(Some(2016_i64), n_2016));
    cluster_cohorts.extend(std::iter::repeat_n(Some(2019_i64), n_2019));
    cluster_cohorts.extend(std::iter::repeat_n(None, n_never));

    let n_units = params.n_clusters * params.units_per_cluster;
    let mut observations = Vec::with_capacity(n_units * years.len());

    let rho = 0.30_f64;
    let idio_sd = 0.55_f64;
    let alpha_sd = 0.50_f64;
    let shock_sd = 0.20_f64;

    for (c_idx, &cohort) in cluster_cohorts.iter().enumerate() {
        let cluster_label = format!("c{c_idx:03}");
        let mut cluster_shocks = [0.0_f64; 10];
        for shock in &mut cluster_shocks {
            *shock = rng.next_normal(0.0, shock_sd)?;
        }

        for u_local in 0..params.units_per_cluster {
            let u_global = c_idx * params.units_per_cluster + u_local;
            let unit_label = format!("u{u_global:04}");
            let alpha_i = rng.next_normal(0.0, alpha_sd)?;
            let mut prev_eps = rng.next_normal(0.0, idio_sd)?;

            for (t_idx, &year) in years.iter().enumerate() {
                let dt = t_idx as f64;
                let lambda_t = 0.08 * dt - 0.004 * dt * dt;
                let innov = rng.next_normal(0.0, idio_sd)?;
                let eps = if t_idx == 0 {
                    innov
                } else {
                    rho * prev_eps + innov
                };
                prev_eps = eps;

                let (d_it, tau_it) = match cohort {
                    Some(e) if year >= e => (1.0, staggered_catt(e, year - e, params.effect_scale)),
                    _ => (0.0, 0.0),
                };

                observations.push(PanelObservation {
                    unit_id: unit_label.clone(),
                    time: year,
                    outcome: 2.0 + alpha_i + lambda_t + cluster_shocks[t_idx] + eps + tau_it,
                    treatment: d_it,
                    cohort,
                    covariates: Vec::new(),
                    weight: 1.0,
                    cluster_id: Some(cluster_label.clone()),
                });
            }
        }
    }

    PanelData::from_observations(observations, Vec::new())
}

#[derive(Debug, Clone, Copy)]
struct SwitchingDgpParams {
    seed: u64,
    draw_idx: u64,
    n_clusters: usize,
    units_per_cluster: usize,
    effect_scale: f64,
}

fn switching_true_did_m(effect_scale: f64) -> f64 {
    0.35 * effect_scale
}

fn generate_switching_panel(params: SwitchingDgpParams) -> Result<PanelData> {
    assert!(
        params.n_clusters.is_multiple_of(20),
        "n_clusters must be a multiple of 20"
    );
    let mut rng = derive_draw_rng(params.seed, params.draw_idx);
    let years: [i64; 8] = [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022];

    let n_never = (params.n_clusters * 5) / 20;
    let n_always = (params.n_clusters * 5) / 20;
    let n_join = (params.n_clusters * 4) / 20;
    let n_rev = (params.n_clusters * 3) / 20;
    let n_leave = params.n_clusters - n_never - n_always - n_join - n_rev;

    #[derive(Clone, Copy)]
    enum SwitchGroup {
        Never,
        Always,
        Joiner,
        ReversingJoiner,
        Leaver,
    }

    let mut groups = Vec::with_capacity(params.n_clusters);
    groups.extend(std::iter::repeat_n(SwitchGroup::Never, n_never));
    groups.extend(std::iter::repeat_n(SwitchGroup::Always, n_always));
    groups.extend(std::iter::repeat_n(SwitchGroup::Joiner, n_join));
    groups.extend(std::iter::repeat_n(SwitchGroup::ReversingJoiner, n_rev));
    groups.extend(std::iter::repeat_n(SwitchGroup::Leaver, n_leave));

    let n_units = params.n_clusters * params.units_per_cluster;
    let mut observations = Vec::with_capacity(n_units * years.len());

    let rho = 0.25_f64;
    let idio_sd = 0.50_f64;
    let alpha_sd = 0.45_f64;
    let shock_sd = 0.18_f64;
    let tau_unit = switching_true_did_m(params.effect_scale);

    for (c_idx, &group) in groups.iter().enumerate() {
        let cluster_label = format!("s{c_idx:03}");
        let mut cluster_shocks = [0.0_f64; 8];
        for shock in &mut cluster_shocks {
            *shock = rng.next_normal(0.0, shock_sd)?;
        }

        for u_local in 0..params.units_per_cluster {
            let u_global = c_idx * params.units_per_cluster + u_local;
            let unit_label = format!("w{u_global:04}");
            let alpha_i = rng.next_normal(0.0, alpha_sd)?;
            let mut prev_eps = rng.next_normal(0.0, idio_sd)?;

            for (t_idx, &year) in years.iter().enumerate() {
                let dt = t_idx as f64;
                let lambda_t = 0.06 * dt - 0.003 * dt * dt;
                let innov = rng.next_normal(0.0, idio_sd)?;
                let eps = if t_idx == 0 {
                    innov
                } else {
                    rho * prev_eps + innov
                };
                prev_eps = eps;

                let d_it = match group {
                    SwitchGroup::Never => 0.0,
                    SwitchGroup::Always => 1.0,
                    SwitchGroup::Joiner => {
                        if year >= 2018 {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    SwitchGroup::ReversingJoiner => {
                        if (2018..2020).contains(&year) {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    SwitchGroup::Leaver => {
                        if year < 2019 {
                            1.0
                        } else {
                            0.0
                        }
                    }
                };

                observations.push(PanelObservation {
                    unit_id: unit_label.clone(),
                    time: year,
                    outcome: 3.0
                        + alpha_i
                        + lambda_t
                        + cluster_shocks[t_idx]
                        + eps
                        + tau_unit * d_it,
                    treatment: d_it,
                    cohort: None,
                    covariates: Vec::new(),
                    weight: 1.0,
                    cluster_id: Some(cluster_label.clone()),
                });
            }
        }
    }

    PanelData::from_observations(observations, Vec::new())
}

// ============================================================================
// Calibrated Empirical-Style Policy Panels (Exercises 2A & 2B)
// ============================================================================

/// Generates a deterministic synthetic state-year staggered panel anchored to KFF
/// Medicaid expansion adoption waves and calibrated to verified CMS SDUD log-reimbursement
/// moments (`CMS_LOG_MEAN = 7.0411`, `CMS_LOG_SD = 1.6026`).
fn generate_aca_calibrated_panel() -> Result<PanelData> {
    let mut rng = derive_draw_rng(20_261_229, 0);
    let years: Vec<i64> = (2011..=2024).collect();
    let units_per_cluster = 10usize;

    // 50 state clusters anchored to KFF Medicaid expansion wave timing.
    let waves: [(Option<i64>, usize); 8] = [
        (Some(2014), 16),
        (Some(2015), 4),
        (Some(2016), 3),
        (Some(2019), 3),
        (Some(2020), 4),
        (Some(2021), 3),
        (Some(2023), 3),
        (None, 14),
    ];

    let mut cluster_cohorts = Vec::with_capacity(50);
    for (cohort, count) in waves {
        cluster_cohorts.extend(std::iter::repeat_n(cohort, count));
    }

    let alpha_sd = 0.25 * CMS_LOG_SD;
    let shock_sd = 0.055;
    let idio_sd = 0.14;
    let rho = 0.25;

    let mut observations = Vec::with_capacity(50 * units_per_cluster * years.len());
    for (c_idx, &cohort) in cluster_cohorts.iter().enumerate() {
        let state = format!("state_{:02}", c_idx + 1);
        let mut shocks = Vec::with_capacity(years.len());
        for _ in 0..years.len() {
            shocks.push(rng.next_normal(0.0, shock_sd)?);
        }

        for u_local in 0..units_per_cluster {
            let u_global = c_idx * units_per_cluster + u_local;
            let unit = format!("fac_{u_global:04}");
            let alpha_i = rng.next_normal(0.0, alpha_sd)?;
            let mut prev_eps = rng.next_normal(0.0, idio_sd)?;

            for (t_idx, &year) in years.iter().enumerate() {
                let dt = t_idx as f64;
                let lambda_t = 0.042 * dt - 0.0011 * dt * dt;
                let innov = rng.next_normal(0.0, idio_sd)?;
                let eps = if t_idx == 0 {
                    innov
                } else {
                    rho * prev_eps + innov
                };
                prev_eps = eps;

                let (d_it, tau_it) = match cohort {
                    Some(e) if year >= e => {
                        let l = (year - e) as f64;
                        let effect = match e {
                            2014 => 0.18 + 0.055 * l,
                            2015 => 0.16 + 0.048 * l,
                            2016 => 0.15 + 0.042 * l,
                            2019 => 0.11 + 0.032 * l,
                            2020 => 0.10 + 0.028 * l,
                            2021 => 0.09 + 0.024 * l,
                            2023 => 0.07 + 0.018 * l,
                            _ => 0.0,
                        };
                        (1.0, effect)
                    }
                    _ => (0.0, 0.0),
                };

                observations.push(PanelObservation {
                    unit_id: unit.clone(),
                    time: year,
                    outcome: CMS_LOG_MEAN + alpha_i + lambda_t + shocks[t_idx] + eps + tau_it,
                    treatment: d_it,
                    cohort,
                    covariates: Vec::new(),
                    weight: 1.0,
                    cluster_id: Some(state.clone()),
                });
            }
        }
    }

    PanelData::from_observations(observations, Vec::new())
}

/// Generates a 50-cluster, 300-unit, 10-period non-staggered policy reversal panel
/// with joiners (0->1), reversing joiners (0->1->0), and leavers (1->0).
fn generate_policy_reversal_panel() -> Result<PanelData> {
    let mut rng = derive_draw_rng(20_261_230, 0);
    let years: Vec<i64> = (2015..=2024).collect();
    let units_per_cluster = 6usize;

    let mut observations = Vec::with_capacity(50 * units_per_cluster * years.len());
    for c_idx in 0..50usize {
        let state = format!("reg_{:02}", c_idx + 1);
        let mut shocks = Vec::with_capacity(years.len());
        for _ in 0..years.len() {
            shocks.push(rng.next_normal(0.0, 0.06)?);
        }

        for u_local in 0..units_per_cluster {
            let u_global = c_idx * units_per_cluster + u_local;
            let unit = format!("ent_{u_global:04}");
            let alpha_i = rng.next_normal(0.0, 0.35)?;
            let mut prev_eps = rng.next_normal(0.0, 0.16)?;

            for (t_idx, &year) in years.iter().enumerate() {
                let dt = t_idx as f64;
                let lambda_t = 0.035 * dt - 0.001 * dt * dt;
                let innov = rng.next_normal(0.0, 0.16)?;
                let eps = if t_idx == 0 {
                    innov
                } else {
                    0.25 * prev_eps + innov
                };
                prev_eps = eps;

                let d_it = match c_idx {
                    0..=11 => 0.0,  // never-treated stayers
                    12..=23 => 1.0, // always-treated stayers
                    24..=33 => {
                        if year >= 2019 {
                            1.0
                        } else {
                            0.0
                        }
                    } // permanent joiners
                    34..=41 => {
                        // reversing joiners
                        if (2019..2022).contains(&year) {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    _ => {
                        if year < 2020 {
                            1.0
                        } else {
                            0.0
                        }
                    } // permanent leavers
                };

                // Slight dynamic ramp-up after entry for joiners; immediate symmetrical drop for leavers.
                let tau_it = if ((24..=33).contains(&c_idx) && year >= 2019)
                    || ((34..=41).contains(&c_idx) && (2019..2022).contains(&year))
                {
                    0.22 + 0.04 * ((year - 2019) as f64)
                } else if c_idx >= 42 && d_it > 0.5 || (12..=23).contains(&c_idx) {
                    0.22
                } else {
                    0.0
                };

                observations.push(PanelObservation {
                    unit_id: unit.clone(),
                    time: year,
                    outcome: 5.0 + alpha_i + lambda_t + shocks[t_idx] + eps + tau_it,
                    treatment: d_it,
                    cohort: None,
                    covariates: Vec::new(),
                    weight: 1.0,
                    cluster_id: Some(state.clone()),
                });
            }
        }
    }

    PanelData::from_observations(observations, Vec::new())
}

// ============================================================================
// Monte Carlo Aggregation Helpers
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct McDrawRecord {
    est: f64,
    se: f64,
    covered: bool,
    rejected_zero: bool,
}

#[derive(Debug, Clone, Copy)]
struct McSummary {
    bias: f64,
    mc_sd: f64,
    mean_se: f64,
    rmse: f64,
    coverage: f64,
    reject_rate: f64,
}

fn summarize_mc(records: &[McDrawRecord], true_value: f64) -> McSummary {
    let n = records.len() as f64;
    let ests: Vec<f64> = records.iter().map(|r| r.est).collect();
    let ses: Vec<f64> = records.iter().map(|r| r.se).collect();
    let mean_est = compensated_sum(&ests) / n;
    let mean_se = compensated_sum(&ses) / n;

    let sq_dev: Vec<f64> = records.iter().map(|r| (r.est - mean_est).powi(2)).collect();
    let sq_err: Vec<f64> = records
        .iter()
        .map(|r| (r.est - true_value).powi(2))
        .collect();
    let mc_sd = (compensated_sum(&sq_dev) / (n - 1.0).max(1.0)).sqrt();
    let rmse = (compensated_sum(&sq_err) / n).sqrt();

    let covered_cnt = records.iter().filter(|r| r.covered).count() as f64;
    let reject_cnt = records.iter().filter(|r| r.rejected_zero).count() as f64;

    McSummary {
        bias: mean_est - true_value,
        mc_sd,
        mean_se,
        rmse,
        coverage: covered_cnt / n,
        reject_rate: reject_cnt / n,
    }
}

fn parallel_map<T, F>(n_items: usize, n_threads: usize, f: F) -> Result<Vec<T>>
where
    T: Send,
    F: Fn(usize) -> Result<T> + Sync,
{
    let workers = n_threads.max(1).min(n_items.max(1));
    let chunk_size = n_items.div_ceil(workers);
    let mut chunk_results: Vec<Result<Vec<T>>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for w in 0..workers {
            let start = w * chunk_size;
            let end = (start + chunk_size).min(n_items);
            if start >= end {
                continue;
            }
            let f_ref = &f;
            handles.push(scope.spawn(move || {
                let mut out = Vec::with_capacity(end - start);
                for idx in start..end {
                    out.push(f_ref(idx)?);
                }
                Ok(out)
            }));
        }
        let mut collected = Vec::with_capacity(handles.len());
        for handle in handles {
            match handle.join() {
                Ok(res) => collected.push(res),
                Err(_) => collected.push(Err(DidimpError::InvalidConfiguration {
                    parameter: "n_threads",
                    reason: "worker thread panicked in parallel_map".to_string(),
                })),
            }
        }
        collected
    });

    let mut out = Vec::with_capacity(n_items);
    for chunk in chunk_results.drain(..) {
        out.extend(chunk?);
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy)]
struct StaggeredCellResult {
    g: usize,
    n_units: usize,
    sa_plugin_h0_size: f64,
    sa_fullif_h0_size: f64,
    twfe_h0_size: f64,
    sa_plugin_h1: McSummary,
    sa_fullif_h1: McSummary,
    twfe_h1: McSummary,
}

#[derive(Debug, Clone, Copy)]
struct SwitchingCellResult {
    g: usize,
    n_units: usize,
    did_m_h0_size: f64,
    wald_pl_h0_size: f64,
    did_m_h1: McSummary,
}

#[derive(Debug, Clone, Copy)]
struct PowerCurvePoint {
    effect_scale: f64,
    true_att: f64,
    true_did_m: f64,
    sa_plugin_power: f64,
    sa_fullif_power: f64,
    dcdh_power: f64,
}

fn run_staggered_draw(
    seed: u64,
    draw_idx: usize,
    n_clusters: usize,
    effect_scale: f64,
    true_att: f64,
) -> Result<(McDrawRecord, McDrawRecord, McDrawRecord)> {
    let panel = generate_staggered_panel(StaggeredDgpParams {
        seed,
        draw_idx: draw_idx as u64,
        n_clusters,
        units_per_cluster: UNITS_PER_CLUSTER,
        effect_scale,
    })?;

    let cfg_plugin = SunAbrahamConfig {
        control_cohort: ControlCohort::NeverTreated,
        ref_periods: vec![-1],
        variance_method: VarianceMethod::PlugInCluster,
        dof_adjustment: DofAdjustment::NestedSmallSample,
        inference_distribution: InferenceDistribution::StudentT,
        alpha: ALPHA,
        n_threads: 1,
        ..SunAbrahamConfig::default()
    };
    let sa_p = estimate_sun_abraham(&panel, &cfg_plugin)?;
    let att_p = sa_p.att_overall.ok_or(DidimpError::EmptyInput {
        context: "att_overall (plug-in)",
    })?;

    let cfg_fullif = SunAbrahamConfig {
        variance_method: VarianceMethod::FullInfluenceFunction,
        ..cfg_plugin
    };
    let sa_f = estimate_sun_abraham(&panel, &cfg_fullif)?;
    let att_f = sa_f.att_overall.ok_or(DidimpError::EmptyInput {
        context: "att_overall (full IF)",
    })?;

    let twfe = estimate_naive_twfe(&panel, ALPHA)?;

    let rec_p = McDrawRecord {
        est: att_p.estimate,
        se: att_p.std_error,
        covered: att_p.ci_lower <= true_att && true_att <= att_p.ci_upper,
        rejected_zero: att_p.p_value < ALPHA,
    };
    let rec_f = McDrawRecord {
        est: att_f.estimate,
        se: att_f.std_error,
        covered: att_f.ci_lower <= true_att && true_att <= att_f.ci_upper,
        rejected_zero: att_f.p_value < ALPHA,
    };
    let rec_t = McDrawRecord {
        est: twfe.estimate,
        se: twfe.std_error,
        covered: twfe.ci_lower <= true_att && true_att <= twfe.ci_upper,
        rejected_zero: twfe.p_value < ALPHA,
    };

    Ok((rec_p, rec_f, rec_t))
}

fn run_switching_draw(
    seed: u64,
    draw_idx: usize,
    n_clusters: usize,
    effect_scale: f64,
    true_did_m: f64,
) -> Result<(McDrawRecord, bool)> {
    let panel = generate_switching_panel(SwitchingDgpParams {
        seed,
        draw_idx: draw_idx as u64,
        n_clusters,
        units_per_cluster: UNITS_PER_CLUSTER,
        effect_scale,
    })?;
    let cfg = DcdhConfig {
        n_dynamic_horizons: 2,
        n_placebo_horizons: 2,
        compute_did_m_placebo: true,
        inference: DcdhInference::AnalyticalInfluenceFunction,
        small_cluster_adj: true,
        alpha: ALPHA,
        n_threads: 1,
        ..DcdhConfig::default()
    };
    let res = estimate_dcdh(&panel, &cfg)?;
    let se = res.did_m.se_analytical.ok_or(DidimpError::EmptyInput {
        context: "did_m.se_analytical",
    })?;
    let wald_rej = res
        .joint_placebo_test
        .as_ref()
        .is_some_and(|w| w.p_value < ALPHA);

    let rec = McDrawRecord {
        est: res.did_m.estimate,
        se,
        covered: res.did_m.ci_lower <= true_did_m && true_did_m <= res.did_m.ci_upper,
        rejected_zero: res.did_m.p_value < ALPHA,
    };
    Ok((rec, wald_rej))
}

// ============================================================================
// Formatting Helpers (ASCII + Publication-Ready LaTeX)
// ============================================================================

fn sig_stars(p: f64) -> &'static str {
    if p < 0.01 {
        "***"
    } else if p < 0.05 {
        "**"
    } else if p < 0.10 {
        "*"
    } else {
        ""
    }
}

fn fmt_id_set(set: IdentifiedSet) -> String {
    match set {
        IdentifiedSet::Interval { lower, upper } => format!("[{lower:.4}, {upper:.4}]"),
        IdentifiedSet::Empty => "Empty".to_string(),
    }
}

fn fmt_ci(ci: Option<ConfidenceInterval>) -> String {
    match ci {
        Some(ConfidenceInterval::Interval { lower, upper }) => format!("[{lower:.4}, {upper:.4}]"),
        Some(ConfidenceInterval::Empty) => "Empty".to_string(),
        None => "---".to_string(),
    }
}

fn fmt_bd(val: Option<f64>) -> String {
    match val {
        Some(v) => format!("{v:.4}"),
        None => "n/a".to_string(),
    }
}

fn print_latex_table_1(staggered: &[StaggeredCellResult], switching: &[SwitchingCellResult]) {
    println!("\n% ------------------------------------------------------------------");
    println!("% TABLE 1: Monte Carlo Finite-Sample Performance");
    println!("% ------------------------------------------------------------------");
    println!(r"\begin{{table}}[htbp]");
    println!(r"\centering");
    println!(r"\begin{{threeparttable}}");
    println!(
        r"\caption{{Monte Carlo Finite-Sample Performance ({MC_REPS} Replications, $\alpha = 0.05$)}}"
    );
    println!(r"\label{{tab:mc_performance}}");
    println!(r"\small");
    println!(r"\begin{{tabular}}{{lrrrrrrr}}");
    println!(r"\toprule");
    println!(
        r"Clusters ($G$) & $N$ & Size ($H_0$) & Bias ($H_1$) & Mean SE & RMSE & 95\% Cov. & Power ($H_1$) \\"
    );
    println!(r"\midrule");
    println!(
        r"\multicolumn{{8}}{{l}}{{\textit{{Panel A: Staggered Adoption — Sun \& Abraham (2021) Plug-In CRVE (Target $\text{{ATT}}^* = 0.690$)}}}} \\"
    );
    for c in staggered {
        println!(
            r"{} & {} & {:.3} & {:+.4} & {:.4} & {:.4} & {:.3} & {:.3} \\",
            c.g,
            c.n_units,
            c.sa_plugin_h0_size,
            c.sa_plugin_h1.bias,
            c.sa_plugin_h1.mean_se,
            c.sa_plugin_h1.rmse,
            c.sa_plugin_h1.coverage,
            c.sa_plugin_h1.reject_rate
        );
    }
    println!(r"\addlinespace");
    println!(
        r"\multicolumn{{8}}{{l}}{{\textit{{Panel B: Staggered Adoption — Sun \& Abraham (2021) Full IF (Prop.\ 6)}}}} \\"
    );
    for c in staggered {
        println!(
            r"{} & {} & {:.3} & {:+.4} & {:.4} & {:.4} & {:.3} & {:.3} \\",
            c.g,
            c.n_units,
            c.sa_fullif_h0_size,
            c.sa_fullif_h1.bias,
            c.sa_fullif_h1.mean_se,
            c.sa_fullif_h1.rmse,
            c.sa_fullif_h1.coverage,
            c.sa_fullif_h1.reject_rate
        );
    }
    println!(r"\addlinespace");
    println!(
        r"\multicolumn{{8}}{{l}}{{\textit{{Panel C: Staggered Adoption — Naive Static TWFE OLS}}}} \\"
    );
    for c in staggered {
        println!(
            r"{} & {} & {:.3} & {:+.4} & {:.4} & {:.4} & {:.3} & {:.3} \\",
            c.g,
            c.n_units,
            c.twfe_h0_size,
            c.twfe_h1.bias,
            c.twfe_h1.mean_se,
            c.twfe_h1.rmse,
            c.twfe_h1.coverage,
            c.twfe_h1.reject_rate
        );
    }
    println!(r"\addlinespace");
    println!(
        r"\multicolumn{{8}}{{l}}{{\textit{{Panel D: Non-Staggered Switching — dCDH $\text{{DID}}_M$ Analytical IF (Target $\text{{DID}}_M^* = 0.350$)}}}} \\"
    );
    for c in switching {
        println!(
            r"{} & {} & {:.3} & {:+.4} & {:.4} & {:.4} & {:.3} & {:.3} \\",
            c.g,
            c.n_units,
            c.did_m_h0_size,
            c.did_m_h1.bias,
            c.did_m_h1.mean_se,
            c.did_m_h1.rmse,
            c.did_m_h1.coverage,
            c.did_m_h1.reject_rate
        );
    }
    println!(r"\bottomrule");
    println!(r"\end{{tabular}}");
    println!(r"\begin{{tablenotes}}[flushleft]");
    println!(r"\footnotesize");
    println!(
        r"\item \textit{{Notes:}} All draws use counter-keyed \texttt{{SplitMix64}}/\texttt{{Xoshiro256StarStar}} substreams with {UNITS_PER_CLUSTER} units per cluster. Panels A--C evaluate balanced staggered panels ($T=10$, cohorts 2014/2016/2019/never-treated with heterogeneous dynamic effects). Panel D evaluates balanced non-staggered switching panels ($T=8$) with never-treated stayers, always-treated stayers, permanent joiners, reversing joiners, and permanent leavers. Inference uses Student-$t_{{G-1}}$ with nested small-sample scaling in Panels A--C and small-cluster analytical IF ($G/(G-1)$) in Panel D. Joint placebo Wald test ($H_0$) empirical sizes for $G \in \{{20,40,80,160\}}$ are {:.3}, {:.3}, {:.3}, and {:.3}.",
        switching[0].wald_pl_h0_size,
        switching[1].wald_pl_h0_size,
        switching[2].wald_pl_h0_size,
        switching[3].wald_pl_h0_size
    );
    println!(r"\end{{tablenotes}}");
    println!(r"\end{{threeparttable}}");
    println!(r"\end{{table}}");
}

fn print_latex_table_2(
    twfe: ScalarEstimate,
    sa_plugin: &SunAbrahamResult,
    sa_fullif: &SunAbrahamResult,
    dcdh: &DcdhResult,
) {
    println!("\n% ------------------------------------------------------------------");
    println!("% TABLE 2: Calibrated Policy Study Event-Study Estimates");
    println!("% ------------------------------------------------------------------");
    println!(r"\begin{{table}}[htbp]");
    println!(r"\centering");
    println!(r"\begin{{threeparttable}}");
    println!(
        r"\caption{{Event-Study Estimates on Calibrated State-Year Medicaid Expansion Panel}}"
    );
    println!(r"\label{{tab:empirical_es}}");
    println!(r"\small");
    println!(r"\begin{{tabular}}{{lcccc}}");
    println!(r"\toprule");
    println!(
        r"Event Time ($\ell$) & SA Plug-In & SA Full IF (Prop.\ 6) & dCDH ($\text{{DID}}_\ell$ / $\text{{DID}}_\ell^{{\text{{pl}}}}$) & dCDH Boot.\ SE \\"
    );
    println!(r"\midrule");

    let event_times: [i64; 9] = [-4, -3, -2, -1, 0, 1, 2, 3, 4];
    for &t in &event_times {
        if t == -1 {
            println!(r"$-1$ (ref.) & 0.0000 & 0.0000 & 0.0000 & --- \\");
            continue;
        }
        let p = sa_plugin.event_study.iter().find(|e| e.event_time == t);
        let f = sa_fullif.event_study.iter().find(|e| e.event_time == t);
        let d = dcdh
            .placebos
            .iter()
            .chain(dcdh.dynamic.iter())
            .find(|e| e.event_time == t);

        let col_p = match p {
            Some(e) => format!(
                "{:.4}{} ({:.4})",
                e.estimate,
                sig_stars(e.p_value),
                e.std_error
            ),
            None => "---".to_string(),
        };
        let col_f = match f {
            Some(e) => format!(
                "{:.4}{} ({:.4})",
                e.estimate,
                sig_stars(e.p_value),
                e.std_error
            ),
            None => "---".to_string(),
        };
        let (col_d, col_db) = match d {
            Some(e) => {
                let se_a = e.se_analytical.unwrap_or(0.0);
                let se_b = e.se_bootstrap.unwrap_or(0.0);
                (
                    format!("{:.4}{} ({:.4})", e.estimate, sig_stars(e.p_value), se_a),
                    format!("({se_b:.4})"),
                )
            }
            None => ("---".to_string(), "---".to_string()),
        };

        let label = if t > 0 {
            format!("$+{t}$")
        } else {
            format!("${t}$")
        };
        println!("{label} & {col_p} & {col_f} & {col_d} & {col_db} \\\\");
    }

    println!(r"\midrule");
    println!(r"\multicolumn{{5}}{{l}}{{\textit{{Summary Estimands and Diagnostics}}}} \\");
    if let Some(att_p) = &sa_plugin.att_overall {
        let att_f = sa_fullif.att_overall.as_ref();
        let col_f = att_f
            .map(|a| {
                format!(
                    "{:.4}{} ({:.4})",
                    a.estimate,
                    sig_stars(a.p_value),
                    a.std_error
                )
            })
            .unwrap_or_else(|| "---".to_string());
        println!(
            r"Overall ATT ($\ell \ge 0$) & {:.4}{} ({:.4}) & {} & --- & --- \\",
            att_p.estimate,
            sig_stars(att_p.p_value),
            att_p.std_error,
            col_f
        );
    }
    println!(
        r"Naive Static TWFE & {:.4}{} ({:.4}) & --- & --- & --- \\",
        twfe.estimate,
        sig_stars(twfe.p_value),
        twfe.std_error
    );
    println!(
        r"dCDH $\text{{DID}}_M$ & --- & --- & {:.4}{} ({:.4}) & ({:.4}) \\",
        dcdh.did_m.estimate,
        sig_stars(dcdh.did_m.p_value),
        dcdh.did_m.se_analytical.unwrap_or(0.0),
        dcdh.did_m.se_bootstrap.unwrap_or(0.0)
    );
    if let Some(pl) = &dcdh.did_m_placebo {
        println!(
            r"dCDH $\text{{DID}}_M^{{\text{{pl}}}}$ & --- & --- & {:.4}{} ({:.4}) & ({:.4}) \\",
            pl.estimate,
            sig_stars(pl.p_value),
            pl.se_analytical.unwrap_or(0.0),
            pl.se_bootstrap.unwrap_or(0.0)
        );
    }
    if let Some(w) = &dcdh.joint_placebo_test {
        println!(
            r"Joint Placebo Wald ($\chi^2_{{{}}}$) & --- & --- & {:.3} ($p={:.3}$) & --- \\",
            w.df, w.statistic, w.p_value
        );
    }
    println!(
        r"Clusters ($G$) / Units ($N$) / Obs. & \multicolumn{{4}}{{c}}{{ {} / {} / {} }} \\",
        sa_plugin.diagnostics.n_clusters,
        sa_plugin.diagnostics.n_units,
        sa_plugin.diagnostics.n_obs
    );
    println!(r"\bottomrule");
    println!(r"\end{{tabular}}");
    println!(r"\begin{{tablenotes}}[flushleft]");
    println!(r"\footnotesize");
    println!(
        r"\item \textit{{Notes:}} Deterministic synthetic state-year panel ($T=14$, 2011--2024) anchored to KFF Medicaid expansion wave years and calibrated to verified \texttt{{cms\_medicaid\_sdud\_real.csv}} log-reimbursement moments (see \texttt{{docs/DATA\_PROVENANCE.md}}). Standard errors clustered by state appear in parentheses; dCDH bootstrap SEs use 200 deterministic cluster pairs draws (seed 2026). $^{{*}}p<0.10$, $^{{**}}p<0.05$, $^{{***}}p<0.01$."
    );
    println!(r"\end{{tablenotes}}");
    println!(r"\end{{threeparttable}}");
    println!(r"\end{{table}}");
}

fn print_latex_table_3(
    sd_impact: &HonestDidResult,
    sd_avg: &HonestDidResult,
    rm_impact: &HonestDidResult,
) {
    println!("\n% ------------------------------------------------------------------");
    println!("% TABLE 3: Rambachan & Roth (2023) HonestDiD Sensitivity Bounds");
    println!("% ------------------------------------------------------------------");
    println!(r"\begin{{table}}[htbp]");
    println!(r"\centering");
    println!(r"\begin{{threeparttable}}");
    println!(
        r"\caption{{Rambachan \& Roth (2023) HonestDiD Sensitivity Bounds (95\% Robust CIs)}}"
    );
    println!(r"\label{{tab:honestdid}}");
    println!(r"\small");
    println!(r"\begin{{tabular}}{{lcccc}}");
    println!(r"\toprule");
    println!(
        r"Restriction \& Parameter & Target $\ell$ & Identified Set & 95\% Robust CI & Breakdown \\"
    );
    println!(r"\midrule");
    println!(
        r"\multicolumn{{5}}{{l}}{{\textit{{Panel A: Smoothness $\Delta^{{\text{{SD}}}}(M)$ — Optimal FLCI (Impact $\ell = e_1$, $\hat{{\theta}}_0 = {:.4}$, $\text{{SE}} = {:.4}$)}}}} \\",
        sd_impact.original_estimate, sd_impact.original_se
    );
    let sd_bd_id = sd_impact
        .breakdown
        .as_ref()
        .and_then(|b| b.identified_set_breakdown);
    let sd_bd_ci = sd_impact
        .breakdown
        .as_ref()
        .and_then(|b| b.confidence_set_breakdown);
    for (idx, pt) in sd_impact.points.iter().enumerate() {
        let bd = if idx == 0 {
            format!(
                "$M^*_{{\\text{{ID}}}}={}$, $M^*_{{\\text{{CI}}}}={}$",
                fmt_bd(sd_bd_id),
                fmt_bd(sd_bd_ci)
            )
        } else {
            "---".to_string()
        };
        println!(
            r"$M = {:.2}$ & $\ell = 0$ & {} & {} & {} \\",
            pt.param,
            fmt_id_set(pt.identified_set),
            fmt_ci(pt.confidence_interval),
            bd
        );
    }

    println!(r"\addlinespace");
    println!(
        r"\multicolumn{{5}}{{l}}{{\textit{{Panel B: Smoothness $\Delta^{{\text{{SD}}}}(M)$ — Optimal FLCI (Post Avg.\ $\bar{{\ell}} = \frac{{1}}{{5}}\mathbf{{1}}_5$, $\hat{{\theta}}_0 = {:.4}$, $\text{{SE}} = {:.4}$)}}}} \\",
        sd_avg.original_estimate, sd_avg.original_se
    );
    let avg_bd_id = sd_avg
        .breakdown
        .as_ref()
        .and_then(|b| b.identified_set_breakdown);
    let avg_bd_ci = sd_avg
        .breakdown
        .as_ref()
        .and_then(|b| b.confidence_set_breakdown);
    for (idx, pt) in sd_avg.points.iter().enumerate() {
        let bd = if idx == 0 {
            format!(
                "$M^*_{{\\text{{ID}}}}={}$, $M^*_{{\\text{{CI}}}}={}$",
                fmt_bd(avg_bd_id),
                fmt_bd(avg_bd_ci)
            )
        } else {
            "---".to_string()
        };
        println!(
            r"$M = {:.2}$ & Post avg. & {} & {} & {} \\",
            pt.param,
            fmt_id_set(pt.identified_set),
            fmt_ci(pt.confidence_interval),
            bd
        );
    }

    println!(r"\addlinespace");
    println!(
        r"\multicolumn{{5}}{{l}}{{\textit{{Panel C: Relative Magnitudes $\Delta^{{\text{{RM}}}}(\bar{{M}})$ — Hybrid ARP (Impact $\ell = e_1$, $\kappa = 0.005$)}}}} \\"
    );
    let rm_bd_id = rm_impact
        .breakdown
        .as_ref()
        .and_then(|b| b.identified_set_breakdown);
    let rm_bd_ci = rm_impact
        .breakdown
        .as_ref()
        .and_then(|b| b.confidence_set_breakdown);
    for (idx, pt) in rm_impact.points.iter().enumerate() {
        let bd = if idx == 0 {
            format!(
                "$\\bar{{M}}^*_{{\\text{{ID}}}}={}$, $\\bar{{M}}^*_{{\\text{{CI}}}}={}$",
                fmt_bd(rm_bd_id),
                fmt_bd(rm_bd_ci)
            )
        } else {
            "---".to_string()
        };
        println!(
            r"$\bar{{M}} = {:.1}$ & $\ell = 0$ & {} & {} & {} \\",
            pt.param,
            fmt_id_set(pt.identified_set),
            fmt_ci(pt.confidence_interval),
            bd
        );
    }

    println!(r"\bottomrule");
    println!(r"\end{{tabular}}");
    println!(r"\begin{{tablenotes}}[flushleft]");
    println!(r"\footnotesize");
    println!(
        r"\item \textit{{Notes:}} Inputs come directly from the Sun \& Abraham (2021) Plug-In event study in Table~\ref{{tab:empirical_es}} ($\underline{{T}} = 3$ pre-periods $\{{-4,-3,-2\}}$, reference $-1$, $\bar{{T}} = 5$ post-periods $\{{0,1,2,3,4\}}$). Breakdown values give the largest sensitivity parameter ($M^*$ or $\bar{{M}}^*$) at which the identified set (ID) or 95\% robust CI still excludes zero. Panel C uses Hybrid ARP with 500 deterministic Monte Carlo draws (seed 2023) and 60 bracketing grid points."
    );
    println!(r"\end{{tablenotes}}");
    println!(r"\end{{threeparttable}}");
    println!(r"\end{{table}}");
}

// ============================================================================
// Main Entry Point
// ============================================================================

fn main() -> Result<()> {
    let t0 = Instant::now();
    let n_threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);

    println!("==========================================================================");
    println!("didimp-rs Deepening Pass 3: PhD Replication & Monte Carlo Power Study");
    println!("Threads: {n_threads} | MC replications/cell: {MC_REPS} | alpha: {ALPHA:.2}");
    println!("==========================================================================");

    // ------------------------------------------------------------------------
    // Part 1A: Monte Carlo — Staggered Adoption (Sun-Abraham vs. Naive TWFE)
    // ------------------------------------------------------------------------
    println!("\n[1A] Staggered Adoption Monte Carlo (T=10, 4 units/cluster, heterogeneous CATT)");
    println!(
        "     True H0 target: ATT* = 0.0000 | True H1 target: ATT* = {:.6}",
        staggered_true_att_overall(1.0)
    );
    let mut staggered_results = Vec::with_capacity(SAMPLE_SIZES_G.len());

    for &g in &SAMPLE_SIZES_G {
        let seed_h0 = 10_000 + g as u64;
        let h0_draws = parallel_map(MC_REPS, n_threads, |r| {
            run_staggered_draw(seed_h0, r, g, 0.0, 0.0)
        })?;
        let p_h0: Vec<McDrawRecord> = h0_draws.iter().map(|d| d.0).collect();
        let f_h0: Vec<McDrawRecord> = h0_draws.iter().map(|d| d.1).collect();
        let t_h0: Vec<McDrawRecord> = h0_draws.iter().map(|d| d.2).collect();

        let true_att = staggered_true_att_overall(1.0);
        let seed_h1 = 20_000 + g as u64;
        let h1_draws = parallel_map(MC_REPS, n_threads, |r| {
            run_staggered_draw(seed_h1, r, g, 1.0, true_att)
        })?;
        let p_h1: Vec<McDrawRecord> = h1_draws.iter().map(|d| d.0).collect();
        let f_h1: Vec<McDrawRecord> = h1_draws.iter().map(|d| d.1).collect();
        let t_h1: Vec<McDrawRecord> = h1_draws.iter().map(|d| d.2).collect();

        let cell = StaggeredCellResult {
            g,
            n_units: g * UNITS_PER_CLUSTER,
            sa_plugin_h0_size: summarize_mc(&p_h0, 0.0).reject_rate,
            sa_fullif_h0_size: summarize_mc(&f_h0, 0.0).reject_rate,
            twfe_h0_size: summarize_mc(&t_h0, 0.0).reject_rate,
            sa_plugin_h1: summarize_mc(&p_h1, true_att),
            sa_fullif_h1: summarize_mc(&f_h1, true_att),
            twfe_h1: summarize_mc(&t_h1, true_att),
        };
        println!(
            "  G={:>3} (N={:>3}) | SA-PlugIn: size={:.3} bias={:+.4} se={:.4} rmse={:.4} cov={:.3} pwr={:.3} | SA-FullIF: size={:.3} bias={:+.4} se={:.4} cov={:.3} | TWFE: size={:.3} bias={:+.4} cov={:.3}",
            cell.g,
            cell.n_units,
            cell.sa_plugin_h0_size,
            cell.sa_plugin_h1.bias,
            cell.sa_plugin_h1.mean_se,
            cell.sa_plugin_h1.rmse,
            cell.sa_plugin_h1.coverage,
            cell.sa_plugin_h1.reject_rate,
            cell.sa_fullif_h0_size,
            cell.sa_fullif_h1.bias,
            cell.sa_fullif_h1.mean_se,
            cell.sa_fullif_h1.coverage,
            cell.twfe_h0_size,
            cell.twfe_h1.bias,
            cell.twfe_h1.coverage
        );
        staggered_results.push(cell);
    }

    // ------------------------------------------------------------------------
    // Part 1B: Monte Carlo — Non-Staggered Switching (dCDH DID_M & Placebo Wald)
    // ------------------------------------------------------------------------
    println!("\n[1B] Non-Staggered Switching Monte Carlo (T=8, joiners/reversals/leavers)");
    println!(
        "     True H0 target: DID_M* = 0.0000 | True H1 target: DID_M* = {:.6}",
        switching_true_did_m(1.0)
    );
    let mut switching_results = Vec::with_capacity(SAMPLE_SIZES_G.len());

    for &g in &SAMPLE_SIZES_G {
        let seed_h0 = 30_000 + g as u64;
        let h0_draws = parallel_map(MC_REPS, n_threads, |r| {
            run_switching_draw(seed_h0, r, g, 0.0, 0.0)
        })?;
        let d_h0: Vec<McDrawRecord> = h0_draws.iter().map(|d| d.0).collect();
        let wald_h0_size = (h0_draws.iter().filter(|d| d.1).count() as f64) / (MC_REPS as f64);

        let true_did_m = switching_true_did_m(1.0);
        let seed_h1 = 40_000 + g as u64;
        let h1_draws = parallel_map(MC_REPS, n_threads, |r| {
            run_switching_draw(seed_h1, r, g, 1.0, true_did_m)
        })?;
        let d_h1: Vec<McDrawRecord> = h1_draws.iter().map(|d| d.0).collect();

        let cell = SwitchingCellResult {
            g,
            n_units: g * UNITS_PER_CLUSTER,
            did_m_h0_size: summarize_mc(&d_h0, 0.0).reject_rate,
            wald_pl_h0_size: wald_h0_size,
            did_m_h1: summarize_mc(&d_h1, true_did_m),
        };
        println!(
            "  G={:>3} (N={:>3}) | dCDH DID_M: size={:.3} wald_pl_size={:.3} bias={:+.4} mc_sd={:.4} mean_se={:.4} rmse={:.4} cov={:.3} pwr={:.3}",
            cell.g,
            cell.n_units,
            cell.did_m_h0_size,
            cell.wald_pl_h0_size,
            cell.did_m_h1.bias,
            cell.did_m_h1.mc_sd,
            cell.did_m_h1.mean_se,
            cell.did_m_h1.rmse,
            cell.did_m_h1.coverage,
            cell.did_m_h1.reject_rate
        );
        switching_results.push(cell);
    }

    // ------------------------------------------------------------------------
    // Part 1C: Finite-Sample Power Curve (G = 60, N = 240, R = 400)
    // ------------------------------------------------------------------------
    println!("\n[1C] Power Curve Across Effect Sizes (G={POWER_CURVE_G}, N={}, R={MC_REPS}, alpha={ALPHA:.2})", POWER_CURVE_G * UNITS_PER_CLUSTER);
    let mut power_curve = Vec::with_capacity(POWER_SCALES.len());
    for (idx, &scale) in POWER_SCALES.iter().enumerate() {
        let true_att = staggered_true_att_overall(scale);
        let true_did_m = switching_true_did_m(scale);
        let stag_draws = parallel_map(MC_REPS, n_threads, |r| {
            run_staggered_draw(50_000 + idx as u64, r, POWER_CURVE_G, scale, true_att)
        })?;
        let sw_draws = parallel_map(MC_REPS, n_threads, |r| {
            run_switching_draw(60_000 + idx as u64, r, POWER_CURVE_G, scale, true_did_m)
        })?;
        let p_rec: Vec<McDrawRecord> = stag_draws.iter().map(|d| d.0).collect();
        let f_rec: Vec<McDrawRecord> = stag_draws.iter().map(|d| d.1).collect();
        let d_rec: Vec<McDrawRecord> = sw_draws.iter().map(|d| d.0).collect();

        let pt = PowerCurvePoint {
            effect_scale: scale,
            true_att,
            true_did_m,
            sa_plugin_power: summarize_mc(&p_rec, true_att).reject_rate,
            sa_fullif_power: summarize_mc(&f_rec, true_att).reject_rate,
            dcdh_power: summarize_mc(&d_rec, true_did_m).reject_rate,
        };
        println!(
            "  scale={:.2} | ATT*={:.3} (SA-PlugIn={:.3}, SA-FullIF={:.3}) | DID_M*={:.3} (dCDH={:.3})",
            pt.effect_scale, pt.true_att, pt.sa_plugin_power, pt.sa_fullif_power, pt.true_did_m, pt.dcdh_power
        );
        power_curve.push(pt);
    }

    // ------------------------------------------------------------------------
    // Part 2A: Worked Empirical-Style Policy Study (Calibrated ACA Panel)
    // ------------------------------------------------------------------------
    println!("\n[2A] Calibrated State-Year Medicaid Expansion Policy Study");
    println!("     NOTE: Deterministic synthetic panel anchored to KFF adoption waves and");
    println!(
        "           cms_medicaid_sdud_real.csv log-reimbursement moments (see DATA_PROVENANCE.md)."
    );
    let aca_panel = generate_aca_calibrated_panel()?;
    let aca_twfe = estimate_naive_twfe(&aca_panel, ALPHA)?;

    let sa_cfg_plugin = SunAbrahamConfig {
        control_cohort: ControlCohort::NeverTreated,
        ref_periods: vec![-1],
        min_event_time: Some(-4),
        max_event_time: Some(4),
        variance_method: VarianceMethod::PlugInCluster,
        dof_adjustment: DofAdjustment::NestedSmallSample,
        inference_distribution: InferenceDistribution::StudentT,
        alpha: ALPHA,
        n_threads: 0,
        ..SunAbrahamConfig::default()
    };
    let sa_plugin = estimate_sun_abraham(&aca_panel, &sa_cfg_plugin)?;

    let sa_cfg_fullif = SunAbrahamConfig {
        variance_method: VarianceMethod::FullInfluenceFunction,
        ..sa_cfg_plugin.clone()
    };
    let sa_fullif = estimate_sun_abraham(&aca_panel, &sa_cfg_fullif)?;

    let dcdh_cfg = DcdhConfig {
        n_dynamic_horizons: 5,
        n_placebo_horizons: 3,
        compute_did_m_placebo: true,
        inference: DcdhInference::Both,
        bootstrap_reps: 200,
        bootstrap_seed: 2026,
        n_threads: 0,
        alpha: ALPHA,
        ..DcdhConfig::default()
    };
    let dcdh_aca = estimate_dcdh(&aca_panel, &dcdh_cfg)?;

    let es_aca = EventStudyInput::from_sun_abraham(&sa_plugin)?;
    let sd_grid = vec![0.00, 0.02, 0.04, 0.06, 0.08, 0.10];
    let sd_impact_cfg = HonestDidConfig::smoothness_default(es_aca.n_post, sd_grid.clone());
    let sd_impact = compute_honest_did(&es_aca, &sd_impact_cfg)?;

    let sd_avg_cfg = HonestDidConfig {
        l_vec: vec![1.0 / (es_aca.n_post as f64); es_aca.n_post],
        ..HonestDidConfig::smoothness_default(es_aca.n_post, sd_grid)
    };
    let sd_avg = compute_honest_did(&es_aca, &sd_avg_cfg)?;

    let rm_grid = vec![0.0, 0.5, 1.0, 1.5, 2.0];
    let rm_impact_cfg = HonestDidConfig {
        hybrid_mc_draws: 500,
        grid_points: 60,
        seed: 2023,
        shape: ShapeRestrictions::default(),
        ..HonestDidConfig::relative_magnitude_default(es_aca.n_post, rm_grid)
    };
    let rm_impact = compute_honest_did(&es_aca, &rm_impact_cfg)?;

    println!(
        "  Naive TWFE: {:.4} (SE={:.4}, p={:.4}, CI=[{:.4}, {:.4}])",
        aca_twfe.estimate,
        aca_twfe.std_error,
        aca_twfe.p_value,
        aca_twfe.ci_lower,
        aca_twfe.ci_upper
    );
    if let Some(att_p) = &sa_plugin.att_overall {
        println!(
            "  SA Plug-In ATT_overall: {:.4} (SE={:.4}, p={:.4}, CI=[{:.4}, {:.4}])",
            att_p.estimate, att_p.std_error, att_p.p_value, att_p.ci_lower, att_p.ci_upper
        );
    }
    if let Some(att_f) = &sa_fullif.att_overall {
        println!(
            "  SA Full-IF ATT_overall: {:.4} (SE={:.4}, p={:.4}, CI=[{:.4}, {:.4}])",
            att_f.estimate, att_f.std_error, att_f.p_value, att_f.ci_lower, att_f.ci_upper
        );
    }
    println!(
        "  SA Diagnostics: M={} N={} T={} G={} fe_comp={} fe_dof={} non_nested_dof={} rank={} c_dof={:.6}",
        sa_plugin.diagnostics.n_obs,
        sa_plugin.diagnostics.n_units,
        sa_plugin.diagnostics.n_periods,
        sa_plugin.diagnostics.n_clusters,
        sa_plugin.diagnostics.n_fe_components,
        sa_plugin.diagnostics.absorbed_fe_dof,
        sa_plugin.diagnostics.non_nested_fe_dof,
        sa_plugin.diagnostics.design_rank,
        sa_plugin.diagnostics.dof_scale_factor
    );
    println!(
        "  dCDH DID_M: {:.4} (SE_IF={:.4}, SE_boot={:.4}, p={:.4})",
        dcdh_aca.did_m.estimate,
        dcdh_aca.did_m.se_analytical.unwrap_or(0.0),
        dcdh_aca.did_m.se_bootstrap.unwrap_or(0.0),
        dcdh_aca.did_m.p_value
    );
    if let Some(pl) = &dcdh_aca.did_m_placebo {
        println!(
            "  dCDH DID_M^pl: {:.4} (SE_IF={:.4}, SE_boot={:.4}, p={:.4})",
            pl.estimate,
            pl.se_analytical.unwrap_or(0.0),
            pl.se_bootstrap.unwrap_or(0.0),
            pl.p_value
        );
    }
    if let Some(w) = &dcdh_aca.joint_placebo_test {
        println!(
            "  dCDH Joint Placebo Wald: chi2({}) = {:.4}, p = {:.4}",
            w.df, w.statistic, w.p_value
        );
    }
    if let Some(b) = &sd_impact.breakdown {
        println!(
            "  HonestDiD Delta^SD (impact l=0): orig={:.4} (SE={:.4}), M*_ID={}, M*_CI={}",
            sd_impact.original_estimate,
            sd_impact.original_se,
            fmt_bd(b.identified_set_breakdown),
            fmt_bd(b.confidence_set_breakdown)
        );
    }
    if let Some(b) = &sd_avg.breakdown {
        println!(
            "  HonestDiD Delta^SD (post avg):   orig={:.4} (SE={:.4}), M*_ID={}, M*_CI={}",
            sd_avg.original_estimate,
            sd_avg.original_se,
            fmt_bd(b.identified_set_breakdown),
            fmt_bd(b.confidence_set_breakdown)
        );
    }
    if let Some(b) = &rm_impact.breakdown {
        println!(
            "  HonestDiD Delta^RM (impact l=0): orig={:.4} (SE={:.4}), Mbar*_ID={}, Mbar*_CI={}",
            rm_impact.original_estimate,
            rm_impact.original_se,
            fmt_bd(b.identified_set_breakdown),
            fmt_bd(b.confidence_set_breakdown)
        );
    }

    // ------------------------------------------------------------------------
    // Part 2B: Non-Staggered Policy Reversal Demonstration
    // ------------------------------------------------------------------------
    println!("\n[2B] Non-Staggered Policy Reversal Demo (G=50, N=300, T=10)");
    let rev_panel = generate_policy_reversal_panel()?;
    match estimate_sun_abraham(&rev_panel, &SunAbrahamConfig::default()) {
        Err(DidimpError::NonStaggeredTreatment { unit, .. }) => {
            println!("  Sun-Abraham safety guard triggered as expected: NonStaggeredTreatment (first offending unit: {unit})");
        }
        Err(other) => return Err(other),
        Ok(_) => {
            return Err(DidimpError::InvalidConfiguration {
                parameter: "rev_panel",
                reason: "expected Sun-Abraham to reject non-staggered policy reversal panel"
                    .to_string(),
            });
        }
    }

    let dcdh_rev_cfg = DcdhConfig {
        n_dynamic_horizons: 4,
        n_placebo_horizons: 3,
        compute_did_m_placebo: true,
        inference: DcdhInference::Both,
        bootstrap_reps: 200,
        bootstrap_seed: 2027,
        n_threads: 0,
        alpha: ALPHA,
        ..DcdhConfig::default()
    };
    let dcdh_rev = estimate_dcdh(&rev_panel, &dcdh_rev_cfg)?;
    println!(
        "  dCDH DID_M={:.4} (SE_IF={:.4}, SE_boot={:.4}) | DID_M+={:.4} | DID_M-={:.4} | DID_M^pl={:.4}",
        dcdh_rev.did_m.estimate,
        dcdh_rev.did_m.se_analytical.unwrap_or(0.0),
        dcdh_rev.did_m.se_bootstrap.unwrap_or(0.0),
        dcdh_rev.did_m.joiners_estimate.unwrap_or(f64::NAN),
        dcdh_rev.did_m.leavers_estimate.unwrap_or(f64::NAN),
        dcdh_rev
            .did_m_placebo
            .as_ref()
            .map(|p| p.estimate)
            .unwrap_or(f64::NAN)
    );
    for d in &dcdh_rev.dynamic {
        println!(
            "    Dynamic l={} (k={}): RF={:.4} (SE_IF={:.4}), Norm={:.4}, cum_dose={:.3}",
            d.horizon,
            d.event_time,
            d.estimate,
            d.se_analytical.unwrap_or(0.0),
            d.normalized_estimate.unwrap_or(f64::NAN),
            d.mean_cumulative_dose
        );
    }
    if let Some(w) = &dcdh_rev.joint_placebo_test {
        println!(
            "  Joint Placebo Wald: chi2({}) = {:.4}, p = {:.4}",
            w.df, w.statistic, w.p_value
        );
    }
    let es_rev = EventStudyInput::from_dcdh(&dcdh_rev, false)?;
    let sd_rev = compute_honest_did(
        &es_rev,
        &HonestDidConfig::smoothness_default(es_rev.n_post, vec![0.0, 0.05, 0.10, 0.15]),
    )?;
    if let Some(b) = &sd_rev.breakdown {
        println!(
            "  dCDH->HonestDiD Delta^SD (k=0): orig={:.4} (SE={:.4}), M*_ID={}, M*_CI={}",
            sd_rev.original_estimate,
            sd_rev.original_se,
            fmt_bd(b.identified_set_breakdown),
            fmt_bd(b.confidence_set_breakdown)
        );
    }

    // ------------------------------------------------------------------------
    // Part 3: Publication-Ready LaTeX Tables
    // ------------------------------------------------------------------------
    print_latex_table_1(&staggered_results, &switching_results);
    print_latex_table_2(aca_twfe, &sa_plugin, &sa_fullif, &dcdh_aca);
    print_latex_table_3(&sd_impact, &sd_avg, &rm_impact);

    // Silence unused warning if power_curve is extended later; confirm monotonicity note.
    let _ = power_curve.len();

    println!("\n==========================================================================");
    println!(
        "Completed in {:.3} s | Zero external crates | Deterministic RNG",
        t0.elapsed().as_secs_f64()
    );
    println!("==========================================================================");
    Ok(())
}
