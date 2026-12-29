//! Sun & Abraham (2021, *Journal of Econometrics*) Interaction-Weighted (IW)
//! event-study estimator for staggered Difference-in-Differences designs.
//!
//! Implements the three-step IW estimator:
//! 1. Saturated two-way fixed-effects regression of $Y_{it}$ on cohort-by-relative-time
//!    indicators $\mathbf{1}\{E_i = e, t - E_i = \ell\}$ (and optional covariates $X_{it}$)
//!    via exact Schur-complement FE projection and column-pivoted Householder QR.
//! 2. Exact sample cohort-share weighting $\hat{w}_{e, \ell} = W_{e, \ell} / W_{\cdot, \ell}$.
//! 3. Cluster-robust variance-covariance estimation supporting both plug-in CRVE
//!    (`fixest::sunab` parity) and full Sun & Abraham (2021, Proposition 6) influence-function
//!    variance (`eventstudyinteract` parity).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::thread;

use crate::error::{DidimpError, Result};
use crate::linalg::{
    compensated_dot, compensated_sum, dot4_unrolled, normal_quantile, normal_sf, resolve_threads,
    student_t_quantile, student_t_sf, CholeskyDecomposition, Matrix, QrDecomposition,
    TwoWayFeProjector,
};
use crate::panel::PanelData;

/// Choice of control cohort set $C$ in Sun & Abraham (2021, Section 4.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlCohort {
    /// Use never-treated units ($C = \{\infty\}$) if present; otherwise fall back to the
    /// last-treated cohort ($C = \{e_{\max}\}$, restricting sample to $t < e_{\max}$).
    Auto,
    /// Strictly require never-treated units ($C = \{\infty\}$).
    NeverTreated,
    /// Use the last-treated cohort ($C = \{e_{\max}\}$) and restrict sample to $t < e_{\max}$.
    LastTreated,
}

/// Variance-covariance estimator for the IW event-study vector $\hat{\nu}$.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VarianceMethod {
    /// Plug-in cluster-robust sandwich $W_{\text{agg}} \widehat{V}_{\text{CR}}(\hat{\theta}) W_{\text{agg}}^\top$
    /// treating sample cohort shares as fixed (matches `fixest::sunab(..., vcov = ~cluster)`).
    PlugInCluster,
    /// Full Sun & Abraham (2021, Proposition 6) influence-function variance incorporating
    /// sampling uncertainty in both $\hat{\delta}_{e,\ell}$ and cohort shares $\hat{w}_{e,\ell}$
    /// (matches Stata `eventstudyinteract`).
    FullInfluenceFunction,
}

/// Finite-sample degrees-of-freedom scaling factor $c_{\text{dof}}$ applied to the cluster sandwich.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DofAdjustment {
    /// $\frac{G}{G - 1} \cdot \frac{M - 1}{M - (p + d_{\text{FE, non-nested}})}$
    /// (matches `fixest` default `fixef.K = "nested"` and Stata `reghdfe`).
    NestedSmallSample,
    /// $\frac{G}{G - 1} \cdot \frac{M - 1}{M - (p + d_{\text{FE}})}$
    /// (matches `fixest` with `fixef.K = "full"`).
    FullSmallSample,
    /// Pure Liang–Zeger small-cluster factor $\frac{G}{G - 1}$.
    ClusterOnly,
    /// Unadjusted asymptotic sandwich ($c_{\text{dof}} = 1$).
    Asymptotic,
}

/// Reference distribution for two-sided $p$-values and confidence intervals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InferenceDistribution {
    /// Student-$t$ distribution with $G - 1$ degrees of freedom (matches `fixest` / Stata).
    StudentT,
    /// Standard normal $\mathcal{N}(0, 1)$ approximation.
    Normal,
}

/// Configuration options for [`estimate_sun_abraham`].
#[derive(Debug, Clone, PartialEq)]
pub struct SunAbrahamConfig {
    /// Control cohort selection rule (default [`ControlCohort::Auto`]).
    pub control_cohort: ControlCohort,
    /// Omitted reference relative period(s) (default `vec![-1]`).
    pub ref_periods: Vec<i64>,
    /// Optional lower event-time bound (inclusive) for reported IW horizons.
    pub min_event_time: Option<i64>,
    /// Optional upper event-time bound (inclusive) for reported IW horizons.
    pub max_event_time: Option<i64>,
    /// Variance estimator choice (default [`VarianceMethod::PlugInCluster`]).
    pub variance_method: VarianceMethod,
    /// Small-sample degrees-of-freedom adjustment (default [`DofAdjustment::NestedSmallSample`]).
    pub dof_adjustment: DofAdjustment,
    /// Reference distribution for $p$-values and CIs (default [`InferenceDistribution::StudentT`]).
    pub inference_distribution: InferenceDistribution,
    /// Two-sided significance level $\alpha \in (0, 1)$ for confidence intervals (default `0.05`).
    pub alpha: f64,
    /// Optional rank tolerance override for column-pivoted QR (`None` uses standard machine-epsilon rule).
    pub qr_rank_tol: Option<f64>,
    /// Worker thread count for parallel FE projection, QR factorization, and cluster variance (`0` = auto).
    pub n_threads: usize,
}

impl Default for SunAbrahamConfig {
    fn default() -> Self {
        Self {
            control_cohort: ControlCohort::Auto,
            ref_periods: vec![-1],
            min_event_time: None,
            max_event_time: None,
            variance_method: VarianceMethod::PlugInCluster,
            dof_adjustment: DofAdjustment::NestedSmallSample,
            inference_distribution: InferenceDistribution::StudentT,
            alpha: 0.05,
            qr_rank_tol: None,
            n_threads: 0,
        }
    }
}

/// Saturated regression estimate $\hat{\delta}_{e,\ell}$ for a single `(cohort, event_time)` cell.
#[derive(Debug, Clone, PartialEq)]
pub struct CohortCellEstimate {
    /// Treatment cohort $e = E_i$.
    pub cohort: i64,
    /// Relative time $\ell = t - E_i$.
    pub event_time: i64,
    /// Point estimate $\hat{\delta}_{e,\ell}$.
    pub estimate: f64,
    /// Cluster-robust standard error of $\hat{\delta}_{e,\ell}$.
    pub std_error: f64,
    /// Empirical cohort share weight $\hat{w}_{e,\ell} = W_{e,\ell} / W_{\cdot,\ell}$ at horizon $\ell$.
    pub cohort_share: f64,
    /// Total observation weight $W_{e,\ell}$ in this cell.
    pub cell_weight: f64,
    /// Number of observations in this cell.
    pub n_obs: usize,
}

/// Interaction-weighted event-study estimate $\hat{\nu}_\ell$ at a single relative period $\ell$.
#[derive(Debug, Clone, PartialEq)]
pub struct EventTimeEstimate {
    /// Relative time $\ell = t - E_i$.
    pub event_time: i64,
    /// Interaction-weighted point estimate $\hat{\nu}_\ell$.
    pub estimate: f64,
    /// Cluster-robust standard error $\widehat{\text{SE}}(\hat{\nu}_\ell)$.
    pub std_error: f64,
    /// Test statistic $t_\ell = \hat{\nu}_\ell / \widehat{\text{SE}}(\hat{\nu}_\ell)$.
    pub t_stat: f64,
    /// Two-sided $p$-value.
    pub p_value: f64,
    /// Lower endpoint of $(1 - \alpha)$ confidence interval.
    pub ci_lower: f64,
    /// Upper endpoint of $(1 - \alpha)$ confidence interval.
    pub ci_upper: f64,
    /// Number of estimable treated cohorts contributing to $\hat{\nu}_\ell$.
    pub n_cohorts: usize,
    /// Total treated observation weight $W_{\cdot,\ell}$ at horizon $\ell$.
    pub total_weight: f64,
}

/// Scalar summary aggregate over post-treatment horizons ($\ell \ge 0$).
#[derive(Debug, Clone, PartialEq)]
pub struct AggregateAttEstimate {
    /// Aggregate ATT point estimate.
    pub estimate: f64,
    /// Cluster-robust standard error.
    pub std_error: f64,
    /// Test statistic.
    pub t_stat: f64,
    /// Two-sided $p$-value.
    pub p_value: f64,
    /// Lower $(1-\alpha)$ CI bound.
    pub ci_lower: f64,
    /// Upper $(1-\alpha)$ CI bound.
    pub ci_upper: f64,
}

/// Diagnostics and estimation sample accounting for [`SunAbrahamResult`].
#[derive(Debug, Clone, PartialEq)]
pub struct SunAbrahamDiagnostics {
    /// Number of retained observations $M_{\text{est}}$.
    pub n_obs: usize,
    /// Number of retained units $N_{\text{est}}$.
    pub n_units: usize,
    /// Number of retained calendar periods $T_{\text{est}}$.
    pub n_periods: usize,
    /// Number of clusters $G$ in retained sample.
    pub n_clusters: usize,
    /// Number of always-treated units dropped ($E_i \le t_{\min}$).
    pub n_always_treated_dropped: usize,
    /// Number of observations dropped due to `LastTreated` horizon trimming ($t \ge e_{\max}$).
    pub n_post_control_obs_dropped: usize,
    /// Effective control cohort used (`None` indicates never-treated $C = \{\infty\}$; `Some(e)` indicates $C = \{e\}$).
    pub control_cohort_used: Option<i64>,
    /// Number of connected components $C_{\text{comp}}$ in the retained bipartite FE graph.
    pub n_fe_components: usize,
    /// Absorbed fixed-effects rank $d_{\text{FE}} = N_{\text{est}} + T_{\text{est}} - C_{\text{comp}}$.
    pub absorbed_fe_dof: usize,
    /// Non-nested fixed-effects DOF deducted in `NestedSmallSample`.
    pub non_nested_fe_dof: usize,
    /// Effective numerical rank $p$ of the saturated design matrix $\tilde{Z}_w$.
    pub design_rank: usize,
    /// Small-sample scaling factor $c_{\text{dof}}$ applied to the cluster sandwich.
    pub dof_scale_factor: f64,
    /// `(cohort, event_time)` cells dropped due to collinearity with fixed effects or covariates.
    pub dropped_cells: Vec<(i64, i64)>,
}

/// Complete output of the Sun & Abraham (2021) interaction-weighted estimator.
#[derive(Debug, Clone, PartialEq)]
pub struct SunAbrahamResult {
    /// Interaction-weighted event-study estimates ordered by ascending `event_time` $\ell$.
    pub event_study: Vec<EventTimeEstimate>,
    /// Full $L \times L$ cluster-robust covariance matrix $\widehat{\Sigma}_{\hat{\nu}}$
    /// aligned with `event_study` (ready for direct HonestDiD input).
    pub vcov: Matrix,
    /// Underlying cohort-by-relative-time estimates $\hat{\delta}_{e,\ell}$ and weights $\hat{w}_{e,\ell}$.
    pub cohort_cells: Vec<CohortCellEstimate>,
    /// Estimated coefficients $\hat{\gamma}$ on time-varying covariates (if $K > 0$).
    pub covariate_estimates: Vec<(String, f64, f64)>,
    /// Observation-weighted overall post-treatment ATT ($\ell \ge 0$), if post-treatment cells exist.
    pub att_overall: Option<AggregateAttEstimate>,
    /// Equal-horizon average post-treatment ATT ($\ell \ge 0$), if post-treatment cells exist.
    pub att_equal_horizon: Option<AggregateAttEstimate>,
    /// Reference relative period(s) normalized to zero.
    pub ref_periods: Vec<i64>,
    /// Sample and numerical diagnostics.
    pub diagnostics: SunAbrahamDiagnostics,
}

fn inference_stats(
    estimate: f64,
    std_error: f64,
    dist: InferenceDistribution,
    df: f64,
    crit: f64,
) -> Result<(f64, f64, f64, f64)> {
    let ci_lower = estimate - crit * std_error;
    let ci_upper = estimate + crit * std_error;
    if std_error <= 0.0 {
        let (t_stat, p_value) = if estimate == 0.0 {
            (0.0, 1.0)
        } else {
            (estimate.signum() * f64::INFINITY, 0.0)
        };
        return Ok((t_stat, p_value, ci_lower, ci_upper));
    }
    let t_stat = estimate / std_error;
    let abs_t = t_stat.abs();
    let p_value = match dist {
        InferenceDistribution::StudentT => (2.0 * student_t_sf(abs_t, df)?).clamp(0.0, 1.0),
        InferenceDistribution::Normal => (2.0 * normal_sf(abs_t)?).clamp(0.0, 1.0),
    };
    Ok((t_stat, p_value, ci_lower, ci_upper))
}

/// Estimates the Sun & Abraham (2021) interaction-weighted (IW) event-study model on `panel`.
pub fn estimate_sun_abraham(
    panel: &PanelData,
    config: &SunAbrahamConfig,
) -> Result<SunAbrahamResult> {
    panel.validate()?;

    if !config.alpha.is_finite() || config.alpha <= 0.0 || config.alpha >= 1.0 {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "alpha",
            reason: format!("alpha must be finite and in (0, 1), got {}", config.alpha),
        });
    }
    if let (Some(lo), Some(hi)) = (config.min_event_time, config.max_event_time) {
        if lo > hi {
            return Err(DidimpError::InvalidConfiguration {
                parameter: "min_event_time/max_event_time",
                reason: format!("min_event_time ({lo}) > max_event_time ({hi})"),
            });
        }
    }

    let n_units_all = panel.unit_labels.len();
    let m_all = panel.outcome.len();
    let t_min = panel.periods[0];

    // Group observations by unit in flat CSR buffers sorted by time to validate staggered binary adoption.
    let mut unit_counts = vec![0usize; n_units_all];
    for &u in &panel.unit_idx {
        unit_counts[u] += 1;
    }
    let mut unit_offsets = vec![0usize; n_units_all + 1];
    for u in 0..n_units_all {
        unit_offsets[u + 1] = unit_offsets[u] + unit_counts[u];
    }
    let mut unit_obs_flat: Vec<(usize, usize)> = vec![(0, 0); m_all];
    let mut cursor = unit_offsets[..n_units_all].to_vec();
    for row in 0..m_all {
        let u = panel.unit_idx[row];
        let pos = cursor[u];
        unit_obs_flat[pos] = (panel.time_idx[row], row);
        cursor[u] = pos + 1;
    }
    for u in 0..n_units_all {
        let slice = &mut unit_obs_flat[unit_offsets[u]..unit_offsets[u + 1]];
        if slice.windows(2).any(|w| w[0].0 > w[1].0) {
            slice.sort_by_key(|&(t_idx, _)| t_idx);
        }
    }

    // Validate binary staggered treatment and determine cohort E_i for every unit.
    let mut unit_cohort: Vec<Option<i64>> = vec![None; n_units_all];
    let mut unit_seen_untreated: Vec<bool> = vec![false; n_units_all];
    let mut unit_seen_treated: Vec<bool> = vec![false; n_units_all];
    for u in 0..n_units_all {
        let mut seen_treated = false;
        let mut seen_untreated = false;
        let mut inferred_cohort: Option<i64> = None;
        for &(t_idx, row) in &unit_obs_flat[unit_offsets[u]..unit_offsets[u + 1]] {
            let cal_t = panel.periods[t_idx];
            let d = panel.treatment[row];
            let is_zero = d.abs() <= 1e-12;
            let is_one = (d - 1.0).abs() <= 1e-12;
            if !is_zero && !is_one {
                return Err(DidimpError::NonStaggeredTreatment {
                    unit: panel.unit_labels[u].clone(),
                    time: cal_t,
                    detail: format!(
                        "treatment must be binary {{0, 1}} for Sun-Abraham, got {d} (use dcdh for general treatment)"
                    ),
                });
            }
            if let Some(ref ec) = panel.explicit_cohort {
                let expected_one = ec[u].is_some_and(|e| cal_t >= e);
                if is_one != expected_one {
                    return Err(DidimpError::NonStaggeredTreatment {
                        unit: panel.unit_labels[u].clone(),
                        time: cal_t,
                        detail: format!("treatment D={d} contradicts explicit cohort {:?}", ec[u]),
                    });
                }
            }
            if is_one {
                seen_treated = true;
                if inferred_cohort.is_none() {
                    inferred_cohort = Some(cal_t);
                }
            } else if seen_treated {
                return Err(DidimpError::NonStaggeredTreatment {
                    unit: panel.unit_labels[u].clone(),
                    time: cal_t,
                    detail: "treatment switched from 1 back to 0 (non-staggered; use dcdh)"
                        .to_string(),
                });
            } else {
                seen_untreated = true;
            }
        }
        unit_seen_untreated[u] = seen_untreated;
        unit_seen_treated[u] = seen_treated;
        unit_cohort[u] = match &panel.explicit_cohort {
            Some(ec) => ec[u],
            None => inferred_cohort,
        };
    }

    // Partition units: always-treated, adopting cohorts, never-treated.
    let mut n_always_treated_dropped = 0usize;
    let mut has_never_treated = false;
    let mut adopting_cohorts_set: BTreeSet<i64> = BTreeSet::new();
    let mut is_always_treated = vec![false; n_units_all];

    for u in 0..n_units_all {
        if unit_offsets[u] == unit_offsets[u + 1] {
            continue;
        }
        let always_in_window =
            panel.explicit_cohort.is_none() && unit_seen_treated[u] && !unit_seen_untreated[u];
        match unit_cohort[u] {
            None => has_never_treated = true,
            Some(e) if e <= t_min || always_in_window => {
                is_always_treated[u] = true;
                n_always_treated_dropped += 1;
            }
            Some(e) => {
                adopting_cohorts_set.insert(e);
            }
        }
    }

    let adopting_cohorts: Vec<i64> = adopting_cohorts_set.into_iter().collect();
    let control_cohort_used: Option<i64> = match config.control_cohort {
        ControlCohort::NeverTreated => {
            if !has_never_treated {
                return Err(DidimpError::NoControlCohort {
                    detail:
                        "ControlCohort::NeverTreated requested, but no never-treated units exist"
                            .to_string(),
                });
            }
            None
        }
        ControlCohort::LastTreated => {
            if adopting_cohorts.len() < 2 {
                return Err(DidimpError::NoControlCohort {
                    detail: "ControlCohort::LastTreated requires at least two non-always-treated cohorts"
                        .to_string(),
                });
            }
            adopting_cohorts.last().copied()
        }
        ControlCohort::Auto => {
            if has_never_treated {
                None
            } else if adopting_cohorts.len() >= 2 {
                adopting_cohorts.last().copied()
            } else {
                return Err(DidimpError::NoControlCohort {
                    detail: "no never-treated units and fewer than two adopting cohorts"
                        .to_string(),
                });
            }
        }
    };

    // Filter observations into the estimation sample Omega_est.
    let mut kept_rows: Vec<usize> = Vec::with_capacity(m_all);
    let mut n_post_control_obs_dropped = 0usize;
    let mut n_control_obs = 0usize;
    for row in 0..m_all {
        let u = panel.unit_idx[row];
        if is_always_treated[u] {
            continue;
        }
        let cal_t = panel.periods[panel.time_idx[row]];
        if let Some(e_ctrl) = control_cohort_used {
            if cal_t >= e_ctrl {
                n_post_control_obs_dropped += 1;
                continue;
            }
        }
        if unit_cohort[u] == control_cohort_used {
            n_control_obs += 1;
        }
        kept_rows.push(row);
    }

    let m_est = kept_rows.len();
    if m_est == 0 {
        return Err(DidimpError::EmptyInput {
            context: "Sun-Abraham retained estimation sample",
        });
    }
    if n_control_obs == 0 {
        return Err(DidimpError::NoControlCohort {
            detail: "zero control-cohort observations remain in the estimation sample".to_string(),
        });
    }

    // Densely re-index units, periods, and clusters on the retained sample using flat lookup tables.
    let mut unit_remap: Vec<usize> = vec![usize::MAX; n_units_all];
    let mut period_remap: Vec<usize> = vec![usize::MAX; panel.periods.len()];
    let mut cluster_remap: Vec<usize> = vec![usize::MAX; panel.cluster_labels.len()];
    let mut n_units_est = 0usize;
    let mut n_periods_est = 0usize;
    let mut n_clusters_est = 0usize;

    let mut u_est = Vec::with_capacity(m_est);
    let mut t_est = Vec::with_capacity(m_est);
    let mut c_est = Vec::with_capacity(m_est);
    let mut y_est = Vec::with_capacity(m_est);
    let mut w_est = Vec::with_capacity(m_est);
    let mut period_cal_est: Vec<i64> = Vec::with_capacity(panel.periods.len());

    for &row in &kept_rows {
        let u_orig = panel.unit_idx[row];
        let t_orig = panel.time_idx[row];
        let c_orig = panel.cluster_idx[row];

        let mut u_new = unit_remap[u_orig];
        if u_new == usize::MAX {
            u_new = n_units_est;
            unit_remap[u_orig] = u_new;
            n_units_est += 1;
        }
        let mut t_new = period_remap[t_orig];
        if t_new == usize::MAX {
            t_new = n_periods_est;
            period_remap[t_orig] = t_new;
            period_cal_est.push(panel.periods[t_orig]);
            n_periods_est += 1;
        }
        let mut c_new = cluster_remap[c_orig];
        if c_new == usize::MAX {
            c_new = n_clusters_est;
            cluster_remap[c_orig] = c_new;
            n_clusters_est += 1;
        }

        u_est.push(u_new);
        t_est.push(t_new);
        c_est.push(c_new);
        y_est.push(panel.outcome[row]);
        w_est.push(panel.weights[row]);
    }

    if n_clusters_est < 2 {
        return Err(DidimpError::InsufficientDegreesOfFreedom {
            required: "at least 2 clusters in estimation sample".to_string(),
            actual: format!("{n_clusters_est} cluster(s)"),
        });
    }

    // Enumerate estimable (cohort, rel_time) cells excluding control cohort and ref_periods.
    let ref_set: HashSet<i64> = config.ref_periods.iter().copied().collect();
    let mut cell_set: BTreeSet<(i64, i64)> = BTreeSet::new();
    let mut obs_cell_key: Vec<Option<(i64, i64)>> = Vec::with_capacity(m_est);

    for &row in &kept_rows {
        let u_orig = panel.unit_idx[row];
        let cal_t = panel.periods[panel.time_idx[row]];
        match unit_cohort[u_orig] {
            Some(e) if Some(e) != control_cohort_used => {
                let rel = cal_t - e;
                if !ref_set.contains(&rel) {
                    cell_set.insert((e, rel));
                    obs_cell_key.push(Some((e, rel)));
                } else {
                    obs_cell_key.push(None);
                }
            }
            _ => obs_cell_key.push(None),
        }
    }

    let cells: Vec<(i64, i64)> = cell_set.into_iter().collect();
    let n_cells = cells.len();
    if n_cells == 0 {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "ref_periods",
            reason: "no estimable (cohort, event_time) cells remain after excluding control cohort and ref_periods"
                .to_string(),
        });
    }

    let cell_to_col: HashMap<(i64, i64), usize> = cells
        .iter()
        .enumerate()
        .map(|(idx, &key)| (key, idx))
        .collect();

    let n_cov = panel.n_covariates;
    let total_cols = n_cells + n_cov;

    // Step 1: Exact FWL two-way fixed effects projector (reused across balanced & dense paths).
    let projector = TwoWayFeProjector::new(
        n_units_est,
        n_periods_est,
        u_est.clone(),
        t_est.clone(),
        w_est.clone(),
    )?;
    let y_tilde = projector.project_vector(&y_est)?;

    // Exact algebraic fast path for balanced unweighted panels with zero covariates:
    // uses the closed-form double-demeaned cohort-cell Gram matrix Z_tilde^T W Z_tilde
    // and sufficient-statistic cluster score sums E_{g,e,t}, avoiding allocating/factorizing
    // the dense O(M * p) design matrix (~100x faster on scale.csv while preserving 1e-12 parity).
    let fast_algebraic = if projector.is_balanced_unweighted
        && n_cov == 0
        && config.qr_rank_tol.is_none()
        && n_cells > 0
    {
        try_balanced_algebraic_sun_abraham(
            panel,
            &kept_rows,
            &unit_cohort,
            &cells,
            &cell_to_col,
            &obs_cell_key,
            &u_est,
            &t_est,
            &c_est,
            &period_cal_est,
            &y_tilde,
            n_units_est,
            n_periods_est,
            n_clusters_est,
            w_est[0],
        )?
    } else {
        None
    };

    let (
        cell_weight,
        cell_n_obs,
        obs_cell_idx,
        beta_kept,
        kept_columns,
        dropped_columns,
        p_rank,
        h_cluster,
    ) = if let Some(fast) = fast_algebraic {
        (
            fast.cell_weight,
            fast.cell_n_obs,
            fast.obs_cell_idx,
            fast.beta_kept,
            fast.kept_columns,
            Vec::new(),
            n_cells,
            fast.h_cluster,
        )
    } else {
        // Assemble saturated design matrix Z (m_est x (n_cells + n_cov)) and cell weights/counts.
        let mut z_mat = Matrix::zeros(m_est, total_cols);
        let mut cell_w_sum = vec![0.0_f64; n_cells];
        let mut cell_w_comp = vec![0.0_f64; n_cells];
        let mut cell_n_obs = vec![0usize; n_cells];
        let mut obs_cell_idx: Vec<Option<usize>> = vec![None; m_est];

        {
            let z_slice = z_mat.as_mut_slice();
            for (est_row, &orig_row) in kept_rows.iter().enumerate() {
                let row_off = est_row * total_cols;
                if let Some(key) = obs_cell_key[est_row] {
                    let col = cell_to_col[&key];
                    z_slice[row_off + col] = 1.0;
                    let w = w_est[est_row];
                    let s = &mut cell_w_sum[col];
                    let t = *s + w;
                    if s.abs() >= w.abs() {
                        cell_w_comp[col] += (*s - t) + w;
                    } else {
                        cell_w_comp[col] += (w - t) + *s;
                    }
                    *s = t;
                    cell_n_obs[col] += 1;
                    obs_cell_idx[est_row] = Some(col);
                }
                if n_cov > 0 {
                    let cov_off = orig_row * n_cov;
                    z_slice[row_off + n_cells..row_off + n_cells + n_cov]
                        .copy_from_slice(&panel.covariates[cov_off..cov_off + n_cov]);
                }
            }
        }
        let cell_weight: Vec<f64> = cell_w_sum
            .iter()
            .zip(cell_w_comp.iter())
            .map(|(&s, &c)| s + c)
            .collect();

        // Compute pre-FE weighted column L2 norms so FE-absorbed (e.g. time-invariant) regressors
        // can be detected and zeroed before unit-norm column equilibration for QR rank detection.
        let mut pre_fe_norm_sq = vec![0.0_f64; total_cols];
        {
            let z_ref = z_mat.as_slice();
            for r in 0..m_est {
                let w = w_est[r];
                let row = &z_ref[r * total_cols..(r + 1) * total_cols];
                for (c, &val) in row.iter().enumerate() {
                    if val != 0.0 {
                        pre_fe_norm_sq[c] += w * val * val;
                    }
                }
            }
        }
        let pre_fe_norm: Vec<f64> = pre_fe_norm_sq.into_iter().map(f64::sqrt).collect();

        let mut y_tilde_w = y_tilde;
        let mut z_tilde_w = projector.project_matrix_with_threads(&z_mat, config.n_threads)?;
        drop(z_mat);

        // Apply W^{1/2} weights in-place (zero extra matrix allocation).
        let uniform_unit_weights = w_est.iter().all(|&w| w == 1.0);
        if !uniform_unit_weights {
            let z_w_slice = z_tilde_w.as_mut_slice();
            for r in 0..m_est {
                let sw = w_est[r].sqrt();
                y_tilde_w[r] *= sw;
                let row = &mut z_w_slice[r * total_cols..(r + 1) * total_cols];
                for val in row.iter_mut() {
                    *val *= sw;
                }
            }
        }

        // Equilibrate surviving demeaned columns to unit L2 norm before column-pivoted QR so
        // wildly scaled covariates (e.g. GDP in dollars) never push QR's rank threshold above
        // 0/1 cohort-relative-time cell indicators, while explicitly zeroing FE-absorbed noise.
        let mut post_fe_norm_sq = vec![0.0_f64; total_cols];
        {
            let z_w_ref = z_tilde_w.as_slice();
            for r in 0..m_est {
                let row = &z_w_ref[r * total_cols..(r + 1) * total_cols];
                for (c, &val) in row.iter().enumerate() {
                    post_fe_norm_sq[c] += val * val;
                }
            }
        }
        let fe_absorb_tol = (m_est.max(total_cols) as f64) * f64::EPSILON * 16.0;
        let mut col_scale = vec![0.0_f64; total_cols];
        let mut inv_col_scale = vec![0.0_f64; total_cols];
        for c in 0..total_cols {
            let post_norm = post_fe_norm_sq[c].sqrt();
            if pre_fe_norm[c] > 0.0 && post_norm > fe_absorb_tol * pre_fe_norm[c] {
                col_scale[c] = post_norm;
                inv_col_scale[c] = 1.0 / post_norm;
            }
        }
        {
            let z_w_slice = z_tilde_w.as_mut_slice();
            for r in 0..m_est {
                let row = &mut z_w_slice[r * total_cols..(r + 1) * total_cols];
                for (c, val) in row.iter_mut().enumerate() {
                    *val *= inv_col_scale[c];
                }
            }
        }

        // Column-pivoted Householder QR least squares on unit-equilibrated columns.
        let qr = QrDecomposition::factorize_with_threads(
            &z_tilde_w,
            config.qr_rank_tol,
            config.n_threads,
        )?;
        let mut ols = qr.solve_least_squares(&y_tilde_w)?;
        let bread = qr.bread_inverse()?;
        let p_rank = qr.rank;

        // Rescale equilibrated OLS coefficients back to original regressor units: beta = D_s^{-1} beta_eq.
        for (pos, &orig_col) in ols.kept_columns.iter().enumerate() {
            ols.beta_kept[pos] *= inv_col_scale[orig_col];
        }

        // Accumulate cluster score vectors u_g in R^p in flat contiguous buffers with Neumaier summation.
        let mut u_sum = vec![0.0_f64; n_clusters_est * p_rank];
        let mut u_comp = vec![0.0_f64; n_clusters_est * p_rank];
        let z_w_ref = z_tilde_w.as_slice();
        for r in 0..m_est {
            let g = c_est[r];
            let ew = ols.residuals[r];
            let row_off = r * total_cols;
            let g_off = g * p_rank;
            let sg = &mut u_sum[g_off..g_off + p_rank];
            let cg = &mut u_comp[g_off..g_off + p_rank];
            for (pos, &orig_col) in ols.kept_columns.iter().enumerate() {
                let prod = z_w_ref[row_off + orig_col] * ew;
                let t = sg[pos] + prod;
                if sg[pos].abs() >= prod.abs() {
                    cg[pos] += (sg[pos] - t) + prod;
                } else {
                    cg[pos] += (prod - t) + sg[pos];
                }
                sg[pos] = t;
            }
        }
        for (s, &c) in u_sum.iter_mut().zip(u_comp.iter()) {
            *s += c;
        }

        // Compute h_g = H * u_g in R^p into flat contiguous buffer (multi-threaded when large).
        let mut h_cluster = vec![0.0_f64; n_clusters_est * p_rank];
        if p_rank > 0 {
            let threads = resolve_threads(config.n_threads);
            let work = n_clusters_est.saturating_mul(p_rank).saturating_mul(p_rank);
            if threads > 1 && n_clusters_est >= 16 && work >= 524_288 {
                let workers = threads.min(n_clusters_est);
                let cl_per_worker = n_clusters_est.div_ceil(workers);
                thread::scope(|scope| -> Result<()> {
                    let mut handles = Vec::with_capacity(workers);
                    let mut u_rem = u_sum.as_slice();
                    let mut h_rem = h_cluster.as_mut_slice();
                    while !u_rem.is_empty() {
                        let take_cl = cl_per_worker.min(u_rem.len() / p_rank);
                        let take_elems = take_cl * p_rank;
                        let (u_ch, next_u) = u_rem.split_at(take_elems);
                        let (h_ch, next_h) = h_rem.split_at_mut(take_elems);
                        u_rem = next_u;
                        h_rem = next_h;
                        let bread_ref = &bread;
                        handles.push(scope.spawn(move || -> Result<()> {
                            for idx in 0..take_cl {
                                let ug = &u_ch[idx * p_rank..(idx + 1) * p_rank];
                                let hg = &mut h_ch[idx * p_rank..(idx + 1) * p_rank];
                                bread_ref.matvec_into(ug, hg)?;
                            }
                            Ok(())
                        }));
                    }
                    for h in handles {
                        h.join().map_err(|_| DidimpError::InvalidConfiguration {
                            parameter: "n_threads",
                            reason: "Sun-Abraham cluster variance worker panicked".to_string(),
                        })??;
                    }
                    Ok(())
                })?;
            } else {
                for g in 0..n_clusters_est {
                    let ug = &u_sum[g * p_rank..(g + 1) * p_rank];
                    let hg = &mut h_cluster[g * p_rank..(g + 1) * p_rank];
                    bread.matvec_into(ug, hg)?;
                }
            }
            // Undo column equilibration on cluster influence vectors: H_orig u_g = D_s^{-1} (H_eq u_g^eq).
            for g in 0..n_clusters_est {
                let hg = &mut h_cluster[g * p_rank..(g + 1) * p_rank];
                for (pos, &orig_col) in ols.kept_columns.iter().enumerate() {
                    hg[pos] *= inv_col_scale[orig_col];
                }
            }
        }

        (
            cell_weight,
            cell_n_obs,
            obs_cell_idx,
            ols.beta_kept,
            ols.kept_columns,
            ols.dropped_columns,
            p_rank,
            h_cluster,
        )
    };

    let mut kept_pos_of_col: Vec<Option<usize>> = vec![None; total_cols];
    for (pos, &orig_col) in kept_columns.iter().enumerate() {
        kept_pos_of_col[orig_col] = Some(pos);
    }

    let mut dropped_cells: Vec<(i64, i64)> = dropped_columns
        .iter()
        .filter(|&&c| c < n_cells)
        .map(|&c| cells[c])
        .collect();
    dropped_cells.sort();

    // Check FE nesting inside clusters for exact DOF adjustment.
    let mut unit_cluster_map: Vec<Option<usize>> = vec![None; n_units_est];
    let mut unit_nested = true;
    let mut period_cluster_map: Vec<Option<usize>> = vec![None; n_periods_est];
    let mut period_nested = true;
    for r in 0..m_est {
        let u = u_est[r];
        let t = t_est[r];
        let g = c_est[r];
        match unit_cluster_map[u] {
            None => unit_cluster_map[u] = Some(g),
            Some(prev) if prev != g => unit_nested = false,
            Some(_) => {}
        }
        match period_cluster_map[t] {
            None => period_cluster_map[t] = Some(g),
            Some(prev) if prev != g => period_nested = false,
            Some(_) => {}
        }
    }

    let d_fe = projector.absorbed_dof;
    let c_comp = projector.n_components;
    let non_nested_fe_dof = match (unit_nested, period_nested) {
        (true, true) => 0,
        (true, false) => n_periods_est.saturating_sub(c_comp),
        (false, true) => n_units_est.saturating_sub(c_comp),
        (false, false) => d_fe,
    };

    let g_f = n_clusters_est as f64;
    let m_f = m_est as f64;
    let dof_scale_factor = match config.dof_adjustment {
        DofAdjustment::NestedSmallSample => {
            let denom = m_est as isize - (p_rank + non_nested_fe_dof) as isize;
            if denom <= 0 {
                return Err(DidimpError::InsufficientDegreesOfFreedom {
                    required: format!("M > p + non_nested_fe_dof ({})", p_rank + non_nested_fe_dof),
                    actual: format!("M = {m_est}"),
                });
            }
            (g_f / (g_f - 1.0)) * ((m_f - 1.0) / (denom as f64))
        }
        DofAdjustment::FullSmallSample => {
            let denom = m_est as isize - (p_rank + d_fe) as isize;
            if denom <= 0 {
                return Err(DidimpError::InsufficientDegreesOfFreedom {
                    required: format!("M > p + d_fe ({})", p_rank + d_fe),
                    actual: format!("M = {m_est}"),
                });
            }
            (g_f / (g_f - 1.0)) * ((m_f - 1.0) / (denom as f64))
        }
        DofAdjustment::ClusterOnly => g_f / (g_f - 1.0),
        DofAdjustment::Asymptotic => 1.0,
    };

    // Individual standard errors for every kept basis parameter (flat Neumaier pass, zero alloc).
    let mut param_se = vec![0.0_f64; p_rank];
    let mut param_var_sum = vec![0.0_f64; p_rank];
    let mut param_var_comp = vec![0.0_f64; p_rank];
    for g in 0..n_clusters_est {
        let hg = &h_cluster[g * p_rank..(g + 1) * p_rank];
        for pos in 0..p_rank {
            let sq = hg[pos] * hg[pos];
            let s = &mut param_var_sum[pos];
            let t = *s + sq;
            if s.abs() >= sq.abs() {
                param_var_comp[pos] += (*s - t) + sq;
            } else {
                param_var_comp[pos] += (sq - t) + *s;
            }
            *s = t;
        }
    }
    for pos in 0..p_rank {
        let var = (dof_scale_factor * (param_var_sum[pos] + param_var_comp[pos])).max(0.0);
        param_se[pos] = var.sqrt();
    }

    // Group non-collinear cells by relative time l (respecting min/max event time filters).
    let mut by_rel_time: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
    for (col_idx, &(_e, rel)) in cells.iter().enumerate() {
        if kept_pos_of_col[col_idx].is_none() {
            continue;
        }
        if let Some(lo) = config.min_event_time {
            if rel < lo {
                continue;
            }
        }
        if let Some(hi) = config.max_event_time {
            if rel > hi {
                continue;
            }
        }
        by_rel_time.entry(rel).or_default().push(col_idx);
    }

    let horizons: Vec<i64> = by_rel_time.keys().copied().collect();
    let n_horizons = horizons.len();

    // Step 2: Exact empirical cohort-share weights and IW point estimates (flat arrays, no HashMap).
    let mut w_agg = Matrix::zeros(n_horizons, p_rank);
    let mut nu_hat = vec![0.0_f64; n_horizons];
    let mut horizon_total_weight = vec![0.0_f64; n_horizons];
    let mut horizon_n_cohorts = vec![0usize; n_horizons];
    let mut cell_share = vec![0.0_f64; n_cells];
    let mut cell_to_horizon: Vec<Option<usize>> = vec![None; n_cells];

    for (h_idx, &rel) in horizons.iter().enumerate() {
        let cols_at_h = &by_rel_time[&rel];
        let mut w_sum = 0.0_f64;
        let mut w_comp = 0.0_f64;
        for &c in cols_at_h {
            let wc = cell_weight[c];
            let t = w_sum + wc;
            if w_sum.abs() >= wc.abs() {
                w_comp += (w_sum - t) + wc;
            } else {
                w_comp += (wc - t) + w_sum;
            }
            w_sum = t;
        }
        let w_tot = w_sum + w_comp;
        horizon_total_weight[h_idx] = w_tot;
        horizon_n_cohorts[h_idx] = cols_at_h.len();

        let mut e_sum = 0.0_f64;
        let mut e_comp = 0.0_f64;
        for &c in cols_at_h {
            let share = cell_weight[c] / w_tot;
            cell_share[c] = share;
            cell_to_horizon[c] = Some(h_idx);
            if let Some(pos) = kept_pos_of_col[c] {
                w_agg.set(h_idx, pos, share)?;
                let term = share * beta_kept[pos];
                let t = e_sum + term;
                if e_sum.abs() >= term.abs() {
                    e_comp += (e_sum - t) + term;
                } else {
                    e_comp += (term - t) + e_sum;
                }
                e_sum = t;
            }
        }
        nu_hat[h_idx] = e_sum + e_comp;
    }

    // Step 3: Cluster-level influence vectors psi_g in R^L (flat contiguous buffer).
    let mut psi_cluster = vec![0.0_f64; n_clusters_est * n_horizons];
    if n_horizons > 0 && p_rank > 0 {
        for g in 0..n_clusters_est {
            let hg = &h_cluster[g * p_rank..(g + 1) * p_rank];
            let pg = &mut psi_cluster[g * n_horizons..(g + 1) * n_horizons];
            w_agg.matvec_into(hg, pg)?;
        }
    }

    if config.variance_method == VarianceMethod::FullInfluenceFunction && n_horizons > 0 {
        let mut psi_w_sum = vec![0.0_f64; n_clusters_est * n_horizons];
        let mut psi_w_comp = vec![0.0_f64; n_clusters_est * n_horizons];
        for r in 0..m_est {
            let Some(cell_col) = obs_cell_idx[r] else {
                continue;
            };
            let Some(h_idx) = cell_to_horizon[cell_col] else {
                continue;
            };
            let Some(pos) = kept_pos_of_col[cell_col] else {
                continue;
            };
            let g = c_est[r];
            let delta_el = beta_kept[pos];
            let contrib = (w_est[r] / horizon_total_weight[h_idx]) * (delta_el - nu_hat[h_idx]);
            let slot = g * n_horizons + h_idx;
            let s = &mut psi_w_sum[slot];
            let c = &mut psi_w_comp[slot];
            let t = *s + contrib;
            if s.abs() >= contrib.abs() {
                *c += (*s - t) + contrib;
            } else {
                *c += (contrib - t) + *s;
            }
            *s = t;
        }
        for slot in 0..(n_clusters_est * n_horizons) {
            psi_cluster[slot] += psi_w_sum[slot] + psi_w_comp[slot];
        }
    }

    // Form symmetric L x L covariance matrix Sigma_nu = c_dof * sum_g psi_g psi_g^T (zero inner alloc).
    let mut vcov = Matrix::zeros(n_horizons, n_horizons);
    if n_horizons > 0 {
        let mut vcov_sum = vec![0.0_f64; n_horizons * n_horizons];
        let mut vcov_comp = vec![0.0_f64; n_horizons * n_horizons];
        for g in 0..n_clusters_est {
            let pg = &psi_cluster[g * n_horizons..(g + 1) * n_horizons];
            for i in 0..n_horizons {
                let pi = pg[i];
                let row_off = i * n_horizons;
                for j in i..n_horizons {
                    let prod = pi * pg[j];
                    let slot = row_off + j;
                    let s = &mut vcov_sum[slot];
                    let t = *s + prod;
                    if s.abs() >= prod.abs() {
                        vcov_comp[slot] += (*s - t) + prod;
                    } else {
                        vcov_comp[slot] += (prod - t) + *s;
                    }
                    *s = t;
                }
            }
        }
        for i in 0..n_horizons {
            for j in i..n_horizons {
                let slot = i * n_horizons + j;
                let val = dof_scale_factor * (vcov_sum[slot] + vcov_comp[slot]);
                let final_val = if i == j { val.max(0.0) } else { val };
                vcov.set(i, j, final_val)?;
                vcov.set(j, i, final_val)?;
            }
        }
    }

    let df_t = (n_clusters_est - 1) as f64;
    let crit = match config.inference_distribution {
        InferenceDistribution::StudentT => student_t_quantile(1.0 - 0.5 * config.alpha, df_t)?,
        InferenceDistribution::Normal => normal_quantile(1.0 - 0.5 * config.alpha)?,
    };

    let mut event_study = Vec::with_capacity(n_horizons);
    for h_idx in 0..n_horizons {
        let est = nu_hat[h_idx];
        let se = vcov.get(h_idx, h_idx).unwrap_or(0.0).max(0.0).sqrt();
        let (t_stat, p_value, ci_lower, ci_upper) =
            inference_stats(est, se, config.inference_distribution, df_t, crit)?;
        event_study.push(EventTimeEstimate {
            event_time: horizons[h_idx],
            estimate: est,
            std_error: se,
            t_stat,
            p_value,
            ci_lower,
            ci_upper,
            n_cohorts: horizon_n_cohorts[h_idx],
            total_weight: horizon_total_weight[h_idx],
        });
    }

    // Build cohort_cells vector for all non-collinear cells.
    let mut cohort_cells = Vec::new();
    for (col_idx, &(cohort, event_time)) in cells.iter().enumerate() {
        if let Some(pos) = kept_pos_of_col[col_idx] {
            cohort_cells.push(CohortCellEstimate {
                cohort,
                event_time,
                estimate: beta_kept[pos],
                std_error: param_se[pos],
                cohort_share: cell_share[col_idx],
                cell_weight: cell_weight[col_idx],
                n_obs: cell_n_obs[col_idx],
            });
        }
    }

    // Covariate estimates.
    let mut covariate_estimates = Vec::with_capacity(n_cov);
    for k in 0..n_cov {
        let col_idx = n_cells + k;
        if let Some(pos) = kept_pos_of_col[col_idx] {
            covariate_estimates.push((
                panel.covariate_names[k].clone(),
                beta_kept[pos],
                param_se[pos],
            ));
        }
    }

    // Post-treatment ATT summary aggregates (l >= 0).
    let post_cells: Vec<usize> = (0..n_cells)
        .filter(|&c| {
            let rel = cells[c].1;
            if rel < 0 || kept_pos_of_col[c].is_none() {
                return false;
            }
            if let Some(lo) = config.min_event_time {
                if rel < lo {
                    return false;
                }
            }
            if let Some(hi) = config.max_event_time {
                if rel > hi {
                    return false;
                }
            }
            true
        })
        .collect();

    let att_overall = if post_cells.is_empty() {
        None
    } else {
        let mut w_plus_sum = 0.0_f64;
        let mut w_plus_comp = 0.0_f64;
        for &c in &post_cells {
            let wc = cell_weight[c];
            let t = w_plus_sum + wc;
            if w_plus_sum.abs() >= wc.abs() {
                w_plus_comp += (w_plus_sum - t) + wc;
            } else {
                w_plus_comp += (wc - t) + w_plus_sum;
            }
            w_plus_sum = t;
        }
        let w_plus = w_plus_sum + w_plus_comp;
        let mut w_att_vec = vec![0.0_f64; p_rank];
        let mut is_post_cell = vec![false; n_cells];
        let mut e_sum = 0.0_f64;
        let mut e_comp = 0.0_f64;
        for &c in &post_cells {
            is_post_cell[c] = true;
            if let Some(pos) = kept_pos_of_col[c] {
                let share = cell_weight[c] / w_plus;
                w_att_vec[pos] = share;
                let term = share * beta_kept[pos];
                let t = e_sum + term;
                if e_sum.abs() >= term.abs() {
                    e_comp += (e_sum - t) + term;
                } else {
                    e_comp += (term - t) + e_sum;
                }
                e_sum = t;
            }
        }
        let est = e_sum + e_comp;

        let mut psi_att: Vec<f64> = (0..n_clusters_est)
            .map(|g| {
                if p_rank > 0 {
                    dot4_unrolled(&w_att_vec, &h_cluster[g * p_rank..(g + 1) * p_rank])
                } else {
                    0.0
                }
            })
            .collect();

        if config.variance_method == VarianceMethod::FullInfluenceFunction {
            let mut add_sum = vec![0.0_f64; n_clusters_est];
            let mut add_comp = vec![0.0_f64; n_clusters_est];
            for r in 0..m_est {
                let Some(cell_col) = obs_cell_idx[r] else {
                    continue;
                };
                if !is_post_cell[cell_col] {
                    continue;
                }
                let Some(pos) = kept_pos_of_col[cell_col] else {
                    continue;
                };
                let g = c_est[r];
                let contrib = (w_est[r] / w_plus) * (beta_kept[pos] - est);
                let t = add_sum[g] + contrib;
                if add_sum[g].abs() >= contrib.abs() {
                    add_comp[g] += (add_sum[g] - t) + contrib;
                } else {
                    add_comp[g] += (contrib - t) + add_sum[g];
                }
                add_sum[g] = t;
            }
            for g in 0..n_clusters_est {
                psi_att[g] += add_sum[g] + add_comp[g];
            }
        }

        let se = (dof_scale_factor * compensated_dot(&psi_att, &psi_att))
            .max(0.0)
            .sqrt();
        let (t_stat, p_value, ci_lower, ci_upper) =
            inference_stats(est, se, config.inference_distribution, df_t, crit)?;
        Some(AggregateAttEstimate {
            estimate: est,
            std_error: se,
            t_stat,
            p_value,
            ci_lower,
            ci_upper,
        })
    };

    let post_horizon_indices: Vec<usize> = horizons
        .iter()
        .enumerate()
        .filter_map(|(idx, &rel)| if rel >= 0 { Some(idx) } else { None })
        .collect();

    let att_equal_horizon = if post_horizon_indices.is_empty() {
        None
    } else {
        let inv_k = 1.0 / (post_horizon_indices.len() as f64);
        let post_vals: Vec<f64> = post_horizon_indices.iter().map(|&i| nu_hat[i]).collect();
        let est = compensated_sum(&post_vals) * inv_k;

        let mut sq_sum = 0.0_f64;
        let mut sq_comp = 0.0_f64;
        for g in 0..n_clusters_est {
            let pg = &psi_cluster[g * n_horizons..(g + 1) * n_horizons];
            let mut sub_sum = 0.0_f64;
            let mut sub_comp = 0.0_f64;
            for &i in &post_horizon_indices {
                let x = pg[i];
                let t = sub_sum + x;
                if sub_sum.abs() >= x.abs() {
                    sub_comp += (sub_sum - t) + x;
                } else {
                    sub_comp += (x - t) + sub_sum;
                }
                sub_sum = t;
            }
            let avg = (sub_sum + sub_comp) * inv_k;
            let sq = avg * avg;
            let t = sq_sum + sq;
            if sq_sum.abs() >= sq.abs() {
                sq_comp += (sq_sum - t) + sq;
            } else {
                sq_comp += (sq - t) + sq_sum;
            }
            sq_sum = t;
        }
        let se = (dof_scale_factor * (sq_sum + sq_comp)).max(0.0).sqrt();
        let (t_stat, p_value, ci_lower, ci_upper) =
            inference_stats(est, se, config.inference_distribution, df_t, crit)?;
        Some(AggregateAttEstimate {
            estimate: est,
            std_error: se,
            t_stat,
            p_value,
            ci_lower,
            ci_upper,
        })
    };

    let diagnostics = SunAbrahamDiagnostics {
        n_obs: m_est,
        n_units: n_units_est,
        n_periods: n_periods_est,
        n_clusters: n_clusters_est,
        n_always_treated_dropped,
        n_post_control_obs_dropped,
        control_cohort_used,
        n_fe_components: c_comp,
        absorbed_fe_dof: d_fe,
        non_nested_fe_dof,
        design_rank: p_rank,
        dof_scale_factor,
        dropped_cells,
    };

    Ok(SunAbrahamResult {
        event_study,
        vcov,
        cohort_cells,
        covariate_estimates,
        att_overall,
        att_equal_horizon,
        ref_periods: config.ref_periods.clone(),
        diagnostics,
    })
}

struct BalancedFastResult {
    cell_weight: Vec<f64>,
    cell_n_obs: Vec<usize>,
    obs_cell_idx: Vec<Option<usize>>,
    beta_kept: Vec<f64>,
    kept_columns: Vec<usize>,
    h_cluster: Vec<f64>,
}

/// Exact algebraic cohort-cell solver for balanced unweighted panels with zero covariates.
///
/// Exploits symmetry and idempotency of two-way FE projection $M_{\text{FE}}$:
/// $$(\tilde{Z}^\top W \tilde{Z})_{a,b} = w_0 \left(\delta_{a,b} n_{e_a}
/// - \delta_{e_a,e_b} \frac{n_{e_a}}{T}
/// - \delta_{t_a,t_b} \frac{n_{e_a} n_{e_b}}{N}
/// + \frac{n_{e_a} n_{e_b}}{N T}\right)$$
///
/// Reduces cluster score vectors $u_g = \tilde{Z}_g^\top W e_g$ in a single $O(M)$ pass
/// via cluster-cohort-period residual sums. Falls back to `Ok(None)` (exact column-pivoted QR)
/// if any cell is rank-deficient, ill-conditioned ($\min L_{ii} < 10^{-3}$), or exceeds the
/// 2M-entry sufficient-statistic memory cap.
#[allow(clippy::too_many_arguments)]
fn try_balanced_algebraic_sun_abraham(
    panel: &PanelData,
    kept_rows: &[usize],
    unit_cohort: &[Option<i64>],
    cells: &[(i64, i64)],
    cell_to_col: &HashMap<(i64, i64), usize>,
    obs_cell_key: &[Option<(i64, i64)>],
    u_est: &[usize],
    t_est: &[usize],
    c_est: &[usize],
    period_cal_est: &[i64],
    y_tilde: &[f64],
    n_units_est: usize,
    n_periods_est: usize,
    n_clusters_est: usize,
    w0: f64,
) -> Result<Option<BalancedFastResult>> {
    let n_cells = cells.len();
    let m_est = kept_rows.len();

    // Collect distinct treated cohorts present in `cells`.
    let mut tr_cohorts: Vec<i64> = cells.iter().map(|&(e, _)| e).collect();
    tr_cohorts.sort();
    tr_cohorts.dedup();
    let n_tr_coh = tr_cohorts.len();
    if n_tr_coh == 0 {
        return Ok(None);
    }

    // Bound scratch table memory for cluster-cohort-period residual sums.
    let e_gct_len = n_clusters_est
        .saturating_mul(n_tr_coh)
        .saturating_mul(n_periods_est);
    let e_gt_len = n_clusters_est.saturating_mul(n_periods_est);
    if e_gct_len.saturating_add(e_gt_len) > 2_000_000 {
        return Ok(None);
    }

    let mut cal_to_t: BTreeMap<i64, usize> = BTreeMap::new();
    for (ti, &cal) in period_cal_est.iter().enumerate() {
        cal_to_t.insert(cal, ti);
    }
    let mut coh_to_idx: BTreeMap<i64, usize> = BTreeMap::new();
    for (ci, &e) in tr_cohorts.iter().enumerate() {
        coh_to_idx.insert(e, ci);
    }

    // Map each cell to (treated_cohort_idx, dense_period_idx).
    let mut cell_coh_idx = Vec::with_capacity(n_cells);
    let mut cell_t_idx = Vec::with_capacity(n_cells);
    for &(e, rel) in cells {
        let Some(&ci) = coh_to_idx.get(&e) else {
            return Ok(None);
        };
        let Some(&ti) = cal_to_t.get(&(e + rel)) else {
            return Ok(None);
        };
        cell_coh_idx.push(ci);
        cell_t_idx.push(ti);
    }

    // Map each kept dense unit to its treated cohort index (usize::MAX for control cohort).
    let mut unit_tr_coh = vec![usize::MAX; n_units_est];
    let mut unit_seen = vec![false; n_units_est];
    let mut coh_count = vec![0usize; n_tr_coh];
    for (est_row, &orig_row) in kept_rows.iter().enumerate() {
        let u_new = u_est[est_row];
        if !unit_seen[u_new] {
            unit_seen[u_new] = true;
            if let Some(e) = unit_cohort[panel.unit_idx[orig_row]] {
                if let Some(&ci) = coh_to_idx.get(&e) {
                    unit_tr_coh[u_new] = ci;
                    coh_count[ci] += 1;
                }
            }
        }
    }

    let inv_t = 1.0 / (n_periods_est as f64);
    let inv_n = 1.0 / (n_units_est as f64);
    let inv_nt = inv_t * inv_n;

    // Build exact equilibrated Gram matrix G_eq = D_s^{-1} (Z_tilde^T W Z_tilde) D_s^{-1}.
    let mut inv_s = vec![0.0_f64; n_cells];
    for a in 0..n_cells {
        let na = coh_count[cell_coh_idx[a]] as f64;
        let g_aa = w0 * na * (1.0 - inv_t - na * inv_n + na * inv_nt);
        if !g_aa.is_finite() || g_aa <= 1e-12 * w0 * na.max(1.0) {
            return Ok(None);
        }
        inv_s[a] = 1.0 / g_aa.sqrt();
    }

    let mut g_eq = Matrix::zeros(n_cells, n_cells);
    {
        let g_slice = g_eq.as_mut_slice();
        for a in 0..n_cells {
            let ca = cell_coh_idx[a];
            let ta = cell_t_idx[a];
            let na = coh_count[ca] as f64;
            let sa = w0 * inv_s[a];
            g_slice[a * n_cells + a] = 1.0;
            for b in (a + 1)..n_cells {
                let cb = cell_coh_idx[b];
                let tb = cell_t_idx[b];
                let nb = coh_count[cb] as f64;
                let mut g_ab = na * nb * inv_nt;
                if ca == cb {
                    g_ab -= na * inv_t;
                }
                if ta == tb {
                    g_ab -= na * nb * inv_n;
                }
                let val = sa * inv_s[b] * g_ab;
                g_slice[a * n_cells + b] = val;
                g_slice[b * n_cells + a] = val;
            }
        }
    }

    let Ok(chol) = CholeskyDecomposition::factorize(&g_eq) else {
        return Ok(None);
    };
    let mut min_diag = f64::INFINITY;
    for i in 0..n_cells {
        let d = chol.lower.get(i, i).unwrap_or(0.0);
        if d < min_diag {
            min_diag = d;
        }
    }
    // Guard against near-collinearity or high condition numbers where normal equations could lose precision.
    if !min_diag.is_finite() || min_diag < 1e-3 {
        return Ok(None);
    }

    // Single-pass Neumaier accumulation of rhs = Z^T (W y_tilde) and obs_cell_idx.
    let mut rhs_sum = vec![0.0_f64; n_cells];
    let mut rhs_comp = vec![0.0_f64; n_cells];
    let mut obs_cell_idx = vec![None; m_est];
    for est_row in 0..m_est {
        if let Some(key) = obs_cell_key[est_row] {
            let col = cell_to_col[&key];
            obs_cell_idx[est_row] = Some(col);
            let yt = y_tilde[est_row];
            let s = &mut rhs_sum[col];
            let t = *s + yt;
            if s.abs() >= yt.abs() {
                rhs_comp[col] += (*s - t) + yt;
            } else {
                rhs_comp[col] += (yt - t) + *s;
            }
            *s = t;
        }
    }
    let rhs_eq: Vec<f64> = (0..n_cells)
        .map(|a| w0 * inv_s[a] * (rhs_sum[a] + rhs_comp[a]))
        .collect();

    // Solve G_eq * beta_eq = rhs_eq with 2 compensated iterative refinement steps for full f64 precision.
    let mut beta_eq = vec![0.0_f64; n_cells];
    let mut chol_y = vec![0.0_f64; n_cells];
    chol.solve_into(&rhs_eq, &mut beta_eq, &mut chol_y)?;
    let mut res_eq = vec![0.0_f64; n_cells];
    let mut dbeta = vec![0.0_f64; n_cells];
    let g_ref = g_eq.as_slice();
    for _ in 0..2 {
        let mut max_r = 0.0_f64;
        for a in 0..n_cells {
            let row = &g_ref[a * n_cells..(a + 1) * n_cells];
            let r = rhs_eq[a] - compensated_dot(row, &beta_eq);
            res_eq[a] = r;
            if r.abs() > max_r {
                max_r = r.abs();
            }
        }
        if max_r == 0.0 {
            break;
        }
        chol.solve_into(&res_eq, &mut dbeta, &mut chol_y)?;
        for a in 0..n_cells {
            beta_eq[a] += dbeta[a];
        }
    }

    let beta_kept: Vec<f64> = (0..n_cells).map(|a| beta_eq[a] * inv_s[a]).collect();
    let bread = chol.inverse()?;

    // Build O(1) residual lookup grids for double-demeaned fitted values (Z_tilde * beta)_{it}.
    let mut beta_grid = vec![0.0_f64; n_tr_coh * n_periods_est];
    let mut beta_coh_mean = vec![0.0_f64; n_tr_coh];
    let mut beta_per_mean = vec![0.0_f64; n_periods_est];
    for a in 0..n_cells {
        let ci = cell_coh_idx[a];
        let ti = cell_t_idx[a];
        let b = beta_kept[a];
        beta_grid[ci * n_periods_est + ti] = b;
        beta_coh_mean[ci] += b;
        beta_per_mean[ti] += (coh_count[ci] as f64) * b;
    }
    let mut beta_grand = 0.0_f64;
    for ci in 0..n_tr_coh {
        beta_grand += (coh_count[ci] as f64) * beta_coh_mean[ci];
        beta_coh_mean[ci] *= inv_t;
    }
    beta_grand *= inv_nt;
    for bm in &mut beta_per_mean {
        *bm *= inv_n;
    }

    // Single-pass O(M) Neumaier accumulation of cluster-cohort-period residual sums.
    let mut e_gct_s = vec![0.0_f64; e_gct_len];
    let mut e_gct_c = vec![0.0_f64; e_gct_len];
    let mut e_gc_s = vec![0.0_f64; n_clusters_est * n_tr_coh];
    let mut e_gc_c = vec![0.0_f64; n_clusters_est * n_tr_coh];
    let mut e_gt_s = vec![0.0_f64; e_gt_len];
    let mut e_gt_c = vec![0.0_f64; e_gt_len];
    let mut e_g_s = vec![0.0_f64; n_clusters_est];
    let mut e_g_c = vec![0.0_f64; n_clusters_est];

    for est_row in 0..m_est {
        let u = u_est[est_row];
        let t = t_est[est_row];
        let g = c_est[est_row];
        let ci = unit_tr_coh[u];
        let fitted = if ci == usize::MAX {
            -beta_per_mean[t] + beta_grand
        } else {
            beta_grid[ci * n_periods_est + t] - beta_coh_mean[ci] - beta_per_mean[t] + beta_grand
        };
        let e = y_tilde[est_row] - fitted;

        let gt_slot = g * n_periods_est + t;
        let tg = e_gt_s[gt_slot] + e;
        if e_gt_s[gt_slot].abs() >= e.abs() {
            e_gt_c[gt_slot] += (e_gt_s[gt_slot] - tg) + e;
        } else {
            e_gt_c[gt_slot] += (e - tg) + e_gt_s[gt_slot];
        }
        e_gt_s[gt_slot] = tg;

        let t0 = e_g_s[g] + e;
        if e_g_s[g].abs() >= e.abs() {
            e_g_c[g] += (e_g_s[g] - t0) + e;
        } else {
            e_g_c[g] += (e - t0) + e_g_s[g];
        }
        e_g_s[g] = t0;

        if ci != usize::MAX {
            let gct_slot = (g * n_tr_coh + ci) * n_periods_est + t;
            let tc = e_gct_s[gct_slot] + e;
            if e_gct_s[gct_slot].abs() >= e.abs() {
                e_gct_c[gct_slot] += (e_gct_s[gct_slot] - tc) + e;
            } else {
                e_gct_c[gct_slot] += (e - tc) + e_gct_s[gct_slot];
            }
            e_gct_s[gct_slot] = tc;

            let gc_slot = g * n_tr_coh + ci;
            let tgc = e_gc_s[gc_slot] + e;
            if e_gc_s[gc_slot].abs() >= e.abs() {
                e_gc_c[gc_slot] += (e_gc_s[gc_slot] - tgc) + e;
            } else {
                e_gc_c[gc_slot] += (e - tgc) + e_gc_s[gc_slot];
            }
            e_gc_s[gc_slot] = tgc;
        }
    }

    for i in 0..e_gct_len {
        e_gct_s[i] += e_gct_c[i];
    }
    for i in 0..(n_clusters_est * n_tr_coh) {
        e_gc_s[i] += e_gc_c[i];
    }
    for i in 0..e_gt_len {
        e_gt_s[i] += e_gt_c[i];
    }
    for i in 0..n_clusters_est {
        e_g_s[i] += e_g_c[i];
    }

    // Form exact equilibrated cluster scores u_g^eq and map h_g = D_s^{-1} (bread * u_g^eq).
    let mut u_sum = vec![0.0_f64; n_clusters_est * n_cells];
    for g in 0..n_clusters_est {
        let g_off = g * n_cells;
        let eg = e_g_s[g];
        for a in 0..n_cells {
            let ci = cell_coh_idx[a];
            let ti = cell_t_idx[a];
            let na = coh_count[ci] as f64;
            let egct = e_gct_s[(g * n_tr_coh + ci) * n_periods_est + ti];
            let egc = e_gc_s[g * n_tr_coh + ci];
            let egt = e_gt_s[g * n_periods_est + ti];
            let raw = egct - egc * inv_t - (na * inv_n) * egt + (na * inv_nt) * eg;
            u_sum[g_off + a] = w0 * inv_s[a] * raw;
        }
    }

    let mut h_cluster = vec![0.0_f64; n_clusters_est * n_cells];
    for g in 0..n_clusters_est {
        let ug = &u_sum[g * n_cells..(g + 1) * n_cells];
        let hg = &mut h_cluster[g * n_cells..(g + 1) * n_cells];
        bread.matvec_into(ug, hg)?;
        for a in 0..n_cells {
            hg[a] *= inv_s[a];
        }
    }

    let cell_n_obs: Vec<usize> = (0..n_cells).map(|a| coh_count[cell_coh_idx[a]]).collect();
    let cell_weight: Vec<f64> = cell_n_obs.iter().map(|&n| w0 * (n as f64)).collect();
    let kept_columns: Vec<usize> = (0..n_cells).collect();

    Ok(Some(BalancedFastResult {
        cell_weight,
        cell_n_obs,
        obs_cell_idx,
        beta_kept,
        kept_columns,
        h_cluster,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::panel::PanelObservation;
    use crate::rng::Xoshiro256StarStar;

    fn build_staggered_panel(
        include_never_treated: bool,
        include_always_treated: bool,
        heterogeneous_cohorts: bool,
        noise_sd: f64,
        include_covariate: bool,
    ) -> Result<PanelData> {
        // Cohorts:
        // - optional always-treated (e = 2010): 3 units
        // - cohort 2013: 20 units (CATT = 2.0 + 0.5*l for l >= 0)
        // - cohort 2015: 10 units (CATT = 5.0 + 1.0*l if heterogeneous, else 2.0 + 0.5*l)
        // - optional never-treated: 15 units
        // Periods: 2010..=2017 (T = 8)
        let mut rng = Xoshiro256StarStar::seed_from_u64(12345);
        let mut obs = Vec::new();
        let mut uid = 0usize;

        let mut push_group = |n_u: usize, cohort: Option<i64>| {
            for _ in 0..n_u {
                let unit_name = format!("u{uid:03}");
                let alpha_i = 1.5 * rng.next_standard_normal();
                let u_shock = rng.next_standard_normal();
                for t in 2010..=2017 {
                    let lambda_t =
                        0.4 * ((t - 2010) as f64) - 0.05 * (((t - 2010) * (t - 2010)) as f64);
                    let treated = cohort.is_some_and(|e| t >= e);
                    let tau = match cohort {
                        Some(e) if t >= e => {
                            let l = (t - e) as f64;
                            if e == 2015 && heterogeneous_cohorts {
                                5.0 + 1.0 * l
                            } else {
                                2.0 + 0.5 * l
                            }
                        }
                        _ => 0.0,
                    };
                    let x = if include_covariate {
                        0.3 * ((uid % 7) as f64)
                            + 0.2 * ((t - 2010) as f64)
                            + 0.5 * rng.next_standard_normal()
                    } else {
                        0.0
                    };
                    let eps = noise_sd * (0.4 * u_shock + rng.next_standard_normal());
                    let y = alpha_i
                        + lambda_t
                        + tau
                        + (if include_covariate { -1.25 * x } else { 0.0 })
                        + eps;
                    obs.push(PanelObservation {
                        unit_id: unit_name.clone(),
                        time: t,
                        outcome: y,
                        treatment: if treated { 1.0 } else { 0.0 },
                        weight: 1.0,
                        cluster_id: Some(unit_name.clone()),
                        cohort: None,
                        covariates: if include_covariate {
                            vec![x]
                        } else {
                            Vec::new()
                        },
                    });
                }
                uid += 1;
            }
        };

        if include_always_treated {
            push_group(3, Some(2010));
        }
        push_group(20, Some(2013));
        push_group(10, Some(2015));
        if include_never_treated {
            push_group(15, None);
        }

        let cov_names = if include_covariate {
            vec!["x1".to_string()]
        } else {
            Vec::new()
        };
        PanelData::from_observations(obs, cov_names)
    }

    #[test]
    fn test_sun_abraham_exact_noiseless_heterogeneous_recovery() -> Result<()> {
        // Zero noise: IW must recover exact cohort-share weighted CATT with zero contamination.
        let panel = build_staggered_panel(true, true, true, 0.0, true)?;
        let cfg = SunAbrahamConfig::default();
        let res = estimate_sun_abraham(&panel, &cfg)?;

        assert_eq!(res.diagnostics.n_always_treated_dropped, 3);
        assert_eq!(res.diagnostics.control_cohort_used, None);
        assert_eq!(res.diagnostics.n_units, 45);
        assert_eq!(res.diagnostics.n_periods, 8);
        assert_eq!(res.diagnostics.dropped_cells.len(), 0);

        // Covariate gamma = -1.25 exactly.
        assert_eq!(res.covariate_estimates.len(), 1);
        assert!((res.covariate_estimates[0].1 - (-1.25)).abs() < 1e-11);

        // Check every event-study horizon:
        // Pre-periods (l < -1): exact 0.0
        // Post l = 0, 1, 2: both cohort 2013 (20 units, share 2/3) and cohort 2015 (10 units, share 1/3)
        //   nu_l = (2/3)*(2.0 + 0.5*l) + (1/3)*(5.0 + 1.0*l) = 3.0 + (2/3)*l
        // Post l = 3, 4: only cohort 2013 (20 units, share 1.0)
        //   nu_l = 2.0 + 0.5*l
        for es in &res.event_study {
            let expected = if es.event_time < 0 {
                0.0
            } else if es.event_time <= 2 {
                let l = es.event_time as f64;
                (2.0 / 3.0) * (2.0 + 0.5 * l) + (1.0 / 3.0) * (5.0 + 1.0 * l)
            } else {
                let l = es.event_time as f64;
                2.0 + 0.5 * l
            };
            assert!(
                (es.estimate - expected).abs() < 1e-11,
                "l={}: got {} expected {}",
                es.event_time,
                es.estimate,
                expected
            );
        }

        // Verify overall observation-weighted ATT across post cells:
        // cohort 2013 has l=0..=4 (5 periods x 20 units = 100 obs, mean CATT = 3.0)
        // cohort 2015 has l=0..=2 (3 periods x 10 units = 30 obs, mean CATT = 6.0)
        // overall ATT = (100 * 3.0 + 30 * 6.0) / 130 = 480 / 130
        let att_ov = res.att_overall.as_ref().ok_or(DidimpError::EmptyInput {
            context: "att_overall",
        })?;
        assert!((att_ov.estimate - (480.0 / 130.0)).abs() < 1e-11);
        Ok(())
    }

    #[test]
    fn test_sun_abraham_variance_methods_and_dof_scaling() -> Result<()> {
        // 1. Homogeneous cohort effects: PlugInCluster and FullInfluenceFunction agree
        //    up to small sample-noise differences in delta_el across cohorts;
        //    under noiseless homogeneous effects, psi^(w) is identically zero.
        let panel_noisy = build_staggered_panel(true, false, true, 1.0, false)?;

        let cfg_nested = SunAbrahamConfig {
            variance_method: VarianceMethod::PlugInCluster,
            dof_adjustment: DofAdjustment::NestedSmallSample,
            ..SunAbrahamConfig::default()
        };
        let cfg_full_dof = SunAbrahamConfig {
            variance_method: VarianceMethod::PlugInCluster,
            dof_adjustment: DofAdjustment::FullSmallSample,
            ..SunAbrahamConfig::default()
        };
        let cfg_cluster_only = SunAbrahamConfig {
            variance_method: VarianceMethod::PlugInCluster,
            dof_adjustment: DofAdjustment::ClusterOnly,
            ..SunAbrahamConfig::default()
        };
        let cfg_asymp = SunAbrahamConfig {
            variance_method: VarianceMethod::PlugInCluster,
            dof_adjustment: DofAdjustment::Asymptotic,
            ..SunAbrahamConfig::default()
        };
        let cfg_full_if = SunAbrahamConfig {
            variance_method: VarianceMethod::FullInfluenceFunction,
            dof_adjustment: DofAdjustment::NestedSmallSample,
            ..SunAbrahamConfig::default()
        };

        let r_nested = estimate_sun_abraham(&panel_noisy, &cfg_nested)?;
        let r_full = estimate_sun_abraham(&panel_noisy, &cfg_full_dof)?;
        let r_cl = estimate_sun_abraham(&panel_noisy, &cfg_cluster_only)?;
        let r_as = estimate_sun_abraham(&panel_noisy, &cfg_asymp)?;
        let r_if = estimate_sun_abraham(&panel_noisy, &cfg_full_if)?;

        // Point estimates identical across all variance/DOF variants.
        for i in 0..r_nested.event_study.len() {
            assert!(
                (r_nested.event_study[i].estimate - r_if.event_study[i].estimate).abs() < 1e-14
            );
            // Exact variance scaling ratios match dof_scale_factor.
            let ratio_full =
                (r_full.event_study[i].std_error / r_as.event_study[i].std_error).powi(2);
            let ratio_nested =
                (r_nested.event_study[i].std_error / r_as.event_study[i].std_error).powi(2);
            let ratio_cl = (r_cl.event_study[i].std_error / r_as.event_study[i].std_error).powi(2);
            assert!((ratio_full - r_full.diagnostics.dof_scale_factor).abs() < 1e-11);
            assert!((ratio_nested - r_nested.diagnostics.dof_scale_factor).abs() < 1e-11);
            assert!((ratio_cl - r_cl.diagnostics.dof_scale_factor).abs() < 1e-11);
        }

        // At l = 0, cohorts 2013 and 2015 differ by ~3.0, so FullInfluenceFunction SE > PlugInCluster SE.
        let idx_l0 = r_nested
            .event_study
            .iter()
            .position(|e| e.event_time == 0)
            .ok_or(DidimpError::EmptyInput { context: "l=0" })?;
        assert!(r_if.event_study[idx_l0].std_error > r_nested.event_study[idx_l0].std_error);

        // At l = 4, only cohort 2013 is observed (share == 1.0), so psi^(w) == 0 and SEs match exactly!
        let idx_l4 = r_nested
            .event_study
            .iter()
            .position(|e| e.event_time == 4)
            .ok_or(DidimpError::EmptyInput { context: "l=4" })?;
        assert!(
            (r_if.event_study[idx_l4].std_error - r_nested.event_study[idx_l4].std_error).abs()
                < 1e-13
        );
        Ok(())
    }

    #[test]
    fn test_sun_abraham_last_treated_fallback_and_non_staggered_rejection() -> Result<()> {
        // Panel with NO never-treated units: Auto falls back to LastTreated (cohort 2015, drops t >= 2015).
        let panel = build_staggered_panel(false, false, true, 0.0, false)?;
        let res = estimate_sun_abraham(&panel, &SunAbrahamConfig::default())?;
        assert_eq!(res.diagnostics.control_cohort_used, Some(2015));
        assert_eq!(res.diagnostics.n_periods, 5); // 2010..=2014
        assert_eq!(res.diagnostics.n_post_control_obs_dropped, 30 * 3);

        // Only cohort 2013 is treated in retained sample; l=0 -> 2.0, l=1 -> 2.5
        for es in &res.event_study {
            let expected = if es.event_time < 0 {
                0.0
            } else {
                2.0 + 0.5 * (es.event_time as f64)
            };
            assert!((es.estimate - expected).abs() < 1e-11);
        }

        // Explicit NeverTreated must return NoControlCohort.
        let err = estimate_sun_abraham(
            &panel,
            &SunAbrahamConfig {
                control_cohort: ControlCohort::NeverTreated,
                ..SunAbrahamConfig::default()
            },
        );
        assert!(matches!(err, Err(DidimpError::NoControlCohort { .. })));

        // Non-staggered reversal (1 -> 0) must return NonStaggeredTreatment.
        let bad_obs = vec![
            PanelObservation {
                unit_id: "a".to_string(),
                time: 1,
                outcome: 1.0,
                treatment: 1.0,
                weight: 1.0,
                cluster_id: None,
                cohort: None,
                covariates: Vec::new(),
            },
            PanelObservation {
                unit_id: "a".to_string(),
                time: 2,
                outcome: 2.0,
                treatment: 0.0,
                weight: 1.0,
                cluster_id: None,
                cohort: None,
                covariates: Vec::new(),
            },
            PanelObservation {
                unit_id: "b".to_string(),
                time: 1,
                outcome: 1.0,
                treatment: 0.0,
                weight: 1.0,
                cluster_id: None,
                cohort: None,
                covariates: Vec::new(),
            },
            PanelObservation {
                unit_id: "b".to_string(),
                time: 2,
                outcome: 2.0,
                treatment: 0.0,
                weight: 1.0,
                cluster_id: None,
                cohort: None,
                covariates: Vec::new(),
            },
        ];
        let bad_panel = PanelData::from_observations(bad_obs, Vec::new())?;
        let bad_err = estimate_sun_abraham(&bad_panel, &SunAbrahamConfig::default());
        assert!(matches!(
            bad_err,
            Err(DidimpError::NonStaggeredTreatment { .. })
        ));
        Ok(())
    }

    #[test]
    fn test_sun_abraham_unbalanced_weighted_explicit_dummy_ols_and_ij_parity() -> Result<()> {
        // Build an unbalanced, weighted, multi-unit-clustered panel with a time-varying covariate.
        // 18 units grouped into 9 clusters (2 units per cluster), T = 6 (t = 0..=5),
        // cohorts: 6 units at e=2, 6 units at e=4, 6 never-treated; drop ~10% of rows (keeping connectivity).
        let mut rng = Xoshiro256StarStar::seed_from_u64(314159);
        let mut base_obs = Vec::new();
        for u in 0..18usize {
            let uname = format!("u{u:02}");
            let cname = format!("c{:02}", u / 2);
            let cohort = if u < 6 {
                Some(2i64)
            } else if u < 12 {
                Some(4i64)
            } else {
                None
            };
            let alpha = 0.8 * rng.next_standard_normal();
            for t in 0..6i64 {
                // Drop a few interior rows to create genuine unbalancedness.
                if (u == 1 && t == 5) || (u == 7 && t == 0) || (u == 14 && t == 3) {
                    continue;
                }
                let d = if cohort.is_some_and(|e| t >= e) {
                    1.0
                } else {
                    0.0
                };
                let x = 0.5 * ((u % 5) as f64) + 0.3 * (t as f64) + rng.next_standard_normal();
                let tau = match cohort {
                    Some(2) if t >= 2 => 1.5 + 0.4 * ((t - 2) as f64),
                    Some(4) if t >= 4 => 3.5 + 0.8 * ((t - 4) as f64),
                    _ => 0.0,
                };
                let w = 0.5 + 1.5 * ((u * 7 + (t as usize) * 3) % 11) as f64 / 10.0;
                let y =
                    alpha + 0.25 * (t as f64) + tau - 0.7 * x + 0.9 * rng.next_standard_normal();
                base_obs.push(PanelObservation {
                    unit_id: uname.clone(),
                    time: t,
                    outcome: y,
                    treatment: d,
                    weight: w,
                    cluster_id: Some(cname.clone()),
                    cohort: None,
                    covariates: vec![x],
                });
            }
        }

        let panel = PanelData::from_observations(base_obs.clone(), vec!["x".to_string()])?;
        let cfg_plug = SunAbrahamConfig {
            variance_method: VarianceMethod::PlugInCluster,
            dof_adjustment: DofAdjustment::Asymptotic,
            ..SunAbrahamConfig::default()
        };
        let cfg_if = SunAbrahamConfig {
            variance_method: VarianceMethod::FullInfluenceFunction,
            dof_adjustment: DofAdjustment::Asymptotic,
            ..SunAbrahamConfig::default()
        };
        let res_plug = estimate_sun_abraham(&panel, &cfg_plug)?;
        let res_if = estimate_sun_abraham(&panel, &cfg_if)?;

        // 1. Brute-force explicit-dummy weighted OLS oracle:
        //    Design matrix X_full = [unit dummies (18), time dummies excluding t=0 (5), cohort-rel cells, x]
        let m = panel.outcome.len();
        let n_u = panel.unit_labels.len();
        let n_t = panel.periods.len();
        let cells: Vec<(i64, i64)> = res_plug
            .cohort_cells
            .iter()
            .map(|c| (c.cohort, c.event_time))
            .collect();
        let n_cells = cells.len();
        let p_full = n_u + (n_t - 1) + n_cells + 1;

        let mut x_w = Matrix::zeros(m, p_full);
        let mut y_w = Vec::with_capacity(m);
        let mut cell_map = HashMap::new();
        for (idx, &k) in cells.iter().enumerate() {
            cell_map.insert(k, idx);
        }
        // Determine unit cohort map for oracle
        let mut u_coh: Vec<Option<i64>> = vec![None; n_u];
        for r in 0..m {
            if panel.treatment[r] > 0.5 {
                let u = panel.unit_idx[r];
                let t = panel.periods[panel.time_idx[r]];
                u_coh[u] = Some(u_coh[u].map_or(t, |prev| prev.min(t)));
            }
        }
        for r in 0..m {
            let sw = panel.weights[r].sqrt();
            y_w.push(sw * panel.outcome[r]);
            let u = panel.unit_idx[r];
            let t_idx = panel.time_idx[r];
            x_w.set(r, u, sw)?;
            if t_idx > 0 {
                x_w.set(r, n_u + t_idx - 1, sw)?;
            }
            if let Some(e) = u_coh[u] {
                let rel = panel.periods[t_idx] - e;
                if let Some(&c_idx) = cell_map.get(&(e, rel)) {
                    x_w.set(r, n_u + (n_t - 1) + c_idx, sw)?;
                }
            }
            x_w.set(r, n_u + (n_t - 1) + n_cells, sw * panel.covariates[r])?;
        }
        let xt = x_w.transpose();
        let xtx = xt.matmul(&x_w)?;
        let xty = xt.matvec(&y_w)?;
        let lu = crate::linalg::LuDecomposition::factorize(&xtx)?;
        let beta_full = lu.solve_refined(&xtx, &xty)?;
        let x_beta = x_w.matvec(&beta_full)?;
        let resid_w: Vec<f64> = y_w
            .iter()
            .zip(x_beta.iter())
            .map(|(&a, &b)| a - b)
            .collect();

        let off_cells = n_u + (n_t - 1);
        for (c_idx, cell) in res_plug.cohort_cells.iter().enumerate() {
            let diff = (cell.estimate - beta_full[off_cells + c_idx]).abs();
            assert!(
                diff < 1e-11,
                "cell {:?} diff={diff}",
                (cell.cohort, cell.event_time)
            );
        }
        assert!((res_plug.covariate_estimates[0].1 - beta_full[off_cells + n_cells]).abs() < 1e-11);

        // Brute-force cluster sandwich on full dummy OLS:
        let n_cl = panel.cluster_labels.len();
        let mut meat = Matrix::zeros(p_full, p_full);
        for g in 0..n_cl {
            let mut score = vec![0.0_f64; p_full];
            for r in 0..m {
                if panel.cluster_idx[r] == g {
                    let row = x_w
                        .row(r)
                        .ok_or(DidimpError::EmptyInput { context: "row" })?;
                    for j in 0..p_full {
                        score[j] += row[j] * resid_w[r];
                    }
                }
            }
            let h_s = lu.solve_refined(&xtx, &score)?;
            for i in 0..p_full {
                for j in 0..p_full {
                    let prev = meat.get(i, j).unwrap_or(0.0);
                    meat.set(i, j, prev + h_s[i] * h_s[j])?;
                }
            }
        }
        for (c_idx, cell) in res_plug.cohort_cells.iter().enumerate() {
            let se_oracle = meat
                .get(off_cells + c_idx, off_cells + c_idx)
                .unwrap_or(0.0)
                .sqrt();
            assert!(
                (cell.std_error - se_oracle).abs() < 1e-11,
                "cell {:?} SE {} vs oracle {}",
                (cell.cohort, cell.event_time),
                cell.std_error,
                se_oracle
            );
        }

        // 2. Exact infinitesimal jackknife (central finite-difference derivative w.r.t. cluster weights)
        //    proves Proposition 6 FullInfluenceFunction SEs for EVERY event_study horizon AND att_overall!
        let eps = 1e-6_f64;
        let l_len = res_if.event_study.len();
        let mut ij_var_es = vec![0.0_f64; l_len];
        let mut ij_var_att = 0.0_f64;
        for g_idx in 0..n_cl {
            let target_c = format!("c{g_idx:02}");
            let eval_scaled = |factor: f64| -> Result<(Vec<f64>, f64)> {
                let mut pert = base_obs.clone();
                for o in &mut pert {
                    if o.cluster_id.as_deref() == Some(target_c.as_str()) {
                        o.weight *= factor;
                    }
                }
                let p_pert = PanelData::from_observations(pert, vec!["x".to_string()])?;
                let r = estimate_sun_abraham(&p_pert, &cfg_if)?;
                let es_vals: Vec<f64> = r.event_study.iter().map(|e| e.estimate).collect();
                let att = r.att_overall.as_ref().map_or(0.0, |a| a.estimate);
                Ok((es_vals, att))
            };
            let (es_p, att_p) = eval_scaled(1.0 + eps)?;
            let (es_m, att_m) = eval_scaled(1.0 - eps)?;
            for h in 0..l_len {
                let psi_g = (es_p[h] - es_m[h]) / (2.0 * eps);
                ij_var_es[h] += psi_g * psi_g;
            }
            let psi_att_g = (att_p - att_m) / (2.0 * eps);
            ij_var_att += psi_att_g * psi_att_g;
        }
        for h in 0..l_len {
            let se_ij = ij_var_es[h].sqrt();
            let se_if = res_if.event_study[h].std_error;
            assert!(
                (se_if - se_ij).abs() < 1e-9,
                "h={} FullIF SE={} vs IJ SE={}",
                res_if.event_study[h].event_time,
                se_if,
                se_ij
            );
        }
        let att_if_se = res_if.att_overall.as_ref().map_or(0.0, |a| a.std_error);
        let att_ij_se = ij_var_att.sqrt();
        assert!(
            (att_if_se - att_ij_se).abs() < 1e-9,
            "att_overall FullIF SE={att_if_se} vs IJ SE={att_ij_se}"
        );
        Ok(())
    }

    #[test]
    fn test_sun_abraham_balanced_fast_path_matches_dense_qr() -> Result<()> {
        let mut w_obs = Vec::with_capacity(18 * 6);
        let mut rng_w = Xoshiro256StarStar::seed_from_u64(4242);
        for u in 0..18usize {
            let uname = format!("u{u:02}");
            let cname = format!("c{:02}", u / 2);
            let cohort = if u < 6 {
                Some(2i64)
            } else if u < 12 {
                Some(4i64)
            } else {
                None
            };
            let alpha = 0.7 * rng_w.next_standard_normal();
            for t in 0..6i64 {
                let d = if cohort.is_some_and(|e| t >= e) {
                    1.0
                } else {
                    0.0
                };
                let tau = match cohort {
                    Some(2) if t >= 2 => 1.2 + 0.5 * ((t - 2) as f64),
                    Some(4) if t >= 4 => 3.0 + 0.7 * ((t - 4) as f64),
                    _ => 0.0,
                };
                w_obs.push(PanelObservation {
                    unit_id: uname.clone(),
                    time: t,
                    outcome: alpha + 0.3 * (t as f64) + tau + 0.8 * rng_w.next_standard_normal(),
                    treatment: d,
                    weight: 2.5,
                    cluster_id: Some(cname.clone()),
                    cohort: None,
                    covariates: Vec::new(),
                });
            }
        }
        let bal_panel = PanelData::from_observations(w_obs, Vec::new())?;
        for vm in [
            VarianceMethod::PlugInCluster,
            VarianceMethod::FullInfluenceFunction,
        ] {
            let fast_cfg = SunAbrahamConfig {
                variance_method: vm,
                dof_adjustment: DofAdjustment::NestedSmallSample,
                qr_rank_tol: None,
                ..SunAbrahamConfig::default()
            };
            let dense_cfg = SunAbrahamConfig {
                variance_method: vm,
                dof_adjustment: DofAdjustment::NestedSmallSample,
                qr_rank_tol: Some(1e-13),
                ..SunAbrahamConfig::default()
            };
            let r_fast = estimate_sun_abraham(&bal_panel, &fast_cfg)?;
            let r_dense = estimate_sun_abraham(&bal_panel, &dense_cfg)?;
            assert_eq!(r_fast.event_study.len(), r_dense.event_study.len());
            for (a, b) in r_fast.event_study.iter().zip(r_dense.event_study.iter()) {
                assert!((a.estimate - b.estimate).abs() < 1e-12);
                assert!((a.std_error - b.std_error).abs() < 1e-12);
                assert!((a.t_stat - b.t_stat).abs() < 1e-11);
            }
            for i in 0..r_fast.vcov.nrows() {
                for j in 0..r_fast.vcov.ncols() {
                    let va = r_fast.vcov.get(i, j).unwrap_or(0.0);
                    let vb = r_dense.vcov.get(i, j).unwrap_or(0.0);
                    assert!((va - vb).abs() < 1e-12);
                }
            }
        }
        Ok(())
    }
}
