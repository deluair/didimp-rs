//! de Chaisemartin & D'Haultfoeuille (2020, *AER*; 2024, *REStat*) non-staggered
//! Difference-in-Differences estimators: $\text{DID}_M$, $\text{DID}_M^{\text{pl}}$,
//! dynamic $\text{DID}_\ell$, and multi-horizon placebos $\text{DID}_\ell^{\text{pl}}$.
//!
//! Supports arbitrary non-staggered binary or discrete ordered treatment paths where units
//! may switch ON (joiners) and OFF (leavers) across periods. Provides both exact analytical
//! cluster-robust influence-function variance and deterministic multi-core cluster pairs
//! bootstrap via `std::thread::scope`.

use std::thread;

use crate::error::{DidimpError, Result};
use crate::linalg::{
    chi_square_sf, compensated_dot, compensated_sum, normal_quantile, normal_sf, resolve_threads,
    CholeskyDecomposition, Matrix,
};
use crate::panel::PanelData;
use crate::rng::derive_draw_rng;

/// Variance and confidence-interval inference method for dCDH estimators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DcdhInference {
    /// Exact first-order analytical cluster-robust influence-function variance (dCDH 2024 Theorem 2).
    AnalyticalInfluenceFunction,
    /// Deterministic multi-core cluster pairs bootstrap via `std::thread::scope`.
    ClusterBootstrap,
    /// Compute both analytical influence-function SEs and cluster bootstrap SEs/covariance
    /// (bootstrap covariance populates the primary `vcov` for HonestDiD unless overridden).
    Both,
}

/// Control-group eligibility rule for dynamic multi-horizon placebos $\text{DID}_\ell^{\text{pl}}$.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DcdhPlaceboControlRule {
    /// Require control units to remain unswitched through $F_g - 1 + \ell$ ($F_{g'} > F_g - 1 + \ell$),
    /// matching the exact control group of $\text{DID}_\ell$ (`DIDmultiplegtDYN` default).
    StrictControlMatch,
    /// Require control units only to remain unswitched through $F_g - 1$ ($F_{g'} > F_g - 1$).
    PreSwitchControl,
}

/// Configuration for [`estimate_dcdh`].
#[derive(Debug, Clone, PartialEq)]
pub struct DcdhConfig {
    /// Number of post-switch dynamic horizons $L_{\text{post}}$ ($\ell = 1, \dots, L_{\text{post}}$,
    /// corresponding to event times $k = 0, \dots, L_{\text{post}} - 1$). Set to `0` to compute only $\text{DID}_M$.
    pub n_dynamic_horizons: usize,
    /// Number of dynamic placebo horizons $L_{\text{pl}}$ ($\ell = 1, \dots, L_{\text{pl}}$,
    /// corresponding to event times $k = -2, \dots, -1 - L_{\text{pl}}$).
    pub n_placebo_horizons: usize,
    /// Whether to compute the dCDH (2020) one-period placebo $\text{DID}_M^{\text{pl}}$ (default `true`).
    pub compute_did_m_placebo: bool,
    /// Control-group matching rule for dynamic placebos (default [`DcdhPlaceboControlRule::StrictControlMatch`]).
    pub placebo_control_rule: DcdhPlaceboControlRule,
    /// Inference method (default [`DcdhInference::Both`]).
    pub inference: DcdhInference,
    /// Number of cluster bootstrap replicates $B$ when bootstrap is enabled (default `200`).
    pub bootstrap_reps: usize,
    /// Deterministic 64-bit RNG seed for cluster bootstrap (default `42`).
    pub bootstrap_seed: u64,
    /// Number of worker threads for `std::thread::scope` bootstrap (`0` uses available hardware parallelism).
    pub n_threads: usize,
    /// Whether to apply small-cluster factor $G / (G - 1)$ to analytical IF variance (default `true`).
    pub small_cluster_adj: bool,
    /// Two-sided significance level $\alpha \in (0, 1)$ (default `0.05`).
    pub alpha: f64,
    /// Quantization tolerance for grouping floating-point treatment values into discrete levels $d \in \mathcal{D}$ (default `1e-12`).
    pub treatment_tol: f64,
    /// Require consecutive integer time gaps ($t_s - t_{s-1} = 1$) in $\text{DID}_M$ (default `false`, uses ordered panel periods).
    pub require_consecutive_periods: bool,
}

impl Default for DcdhConfig {
    fn default() -> Self {
        Self {
            n_dynamic_horizons: 4,
            n_placebo_horizons: 3,
            compute_did_m_placebo: true,
            placebo_control_rule: DcdhPlaceboControlRule::StrictControlMatch,
            inference: DcdhInference::Both,
            bootstrap_reps: 200,
            bootstrap_seed: 42,
            n_threads: 0,
            small_cluster_adj: true,
            alpha: 0.05,
            treatment_tol: 1e-12,
            require_consecutive_periods: false,
        }
    }
}

/// Scalar point estimate, standard errors, and switcher accounting for $\text{DID}_M$ or $\text{DID}_M^{\text{pl}}$.
#[derive(Debug, Clone, PartialEq)]
pub struct DcdhStaticEstimate {
    /// Combined switcher point estimate ($\text{DID}_M$ or $\text{DID}_M^{\text{pl}}$).
    pub estimate: f64,
    /// Analytical cluster-robust influence-function standard error (if computed).
    pub se_analytical: Option<f64>,
    /// Cluster pairs bootstrap standard error (if computed).
    pub se_bootstrap: Option<f64>,
    /// Joiners-only (switchers-in) sub-estimator $\text{DID}_M^+$, if joiners exist.
    pub joiners_estimate: Option<f64>,
    /// Leavers-only (switchers-out) sub-estimator $\text{DID}_M^-$, if leavers exist.
    pub leavers_estimate: Option<f64>,
    /// Lower $(1 - \alpha)$ confidence interval bound (normal CI using primary SE).
    pub ci_lower: f64,
    /// Upper $(1 - \alpha)$ confidence interval bound (normal CI using primary SE).
    pub ci_upper: f64,
    /// Two-sided $p$-value using primary SE.
    pub p_value: f64,
    /// Empirical bootstrap percentile CI `[q_{alpha/2}, q_{1 - alpha/2}]`, if bootstrap ran.
    pub bootstrap_percentile_ci: Option<(f64, f64)>,
    /// Total matched switcher weight $N_S$.
    pub total_switcher_weight: f64,
    /// Total matched joiner weight $N_{S,+}$.
    pub joiner_weight: f64,
    /// Total matched leaver weight $N_{S,-}$.
    pub leaver_weight: f64,
    /// Total matched switcher count (observations).
    pub n_switchers: usize,
    /// Total matched control stayer count (observations).
    pub n_stayers: usize,
    /// Number of valid bootstrap draws contributing to `se_bootstrap`.
    pub n_valid_bootstrap_draws: usize,
}

/// Single horizon estimate for dynamic $\text{DID}_\ell$ ($\ell \ge 1$, $k = \ell - 1$)
/// or dynamic placebo $\text{DID}_\ell^{\text{pl}}$ ($\ell \ge 1$, $k = -1 - \ell$).
#[derive(Debug, Clone, PartialEq)]
pub struct DcdhHorizonEstimate {
    /// Positive dCDH horizon index $\ell \ge 1$.
    pub horizon: usize,
    /// Event-study relative time $k$ ($k = \ell - 1 \ge 0$ for dynamic effects; $k = -1 - \ell \le -2$ for placebos).
    pub event_time: i64,
    /// Whether this entry is a pre-treatment placebo (`true`) or post-switch dynamic effect (`false`).
    pub is_placebo: bool,
    /// Reduced-form (intent-to-treat) point estimate ($\widehat{\text{DID}}_\ell$ or $\widehat{\text{DID}}_\ell^{\text{pl}}$).
    pub estimate: f64,
    /// Cumulative-dose normalized estimate $\widehat{\text{DID}}_\ell / \overline{\Delta^D}_\ell$ (only for post-switch horizons).
    pub normalized_estimate: Option<f64>,
    /// Average instantaneous treatment dose change $\overline{\delta^D}_\ell$ at horizon $\ell$.
    pub mean_instantaneous_dose: f64,
    /// Average cumulative treatment dose change $\overline{\Delta^D}_\ell$ across $1 \dots \ell$.
    pub mean_cumulative_dose: f64,
    /// Analytical cluster-robust influence-function standard error (if computed).
    pub se_analytical: Option<f64>,
    /// Cluster pairs bootstrap standard error (if computed).
    pub se_bootstrap: Option<f64>,
    /// Lower $(1 - \alpha)$ CI bound.
    pub ci_lower: f64,
    /// Upper $(1 - \alpha)$ CI bound.
    pub ci_upper: f64,
    /// Two-sided $p$-value.
    pub p_value: f64,
    /// Empirical bootstrap percentile CI, if bootstrap ran.
    pub bootstrap_percentile_ci: Option<(f64, f64)>,
    /// Number of valid switchers contributing to this horizon.
    pub n_switchers: usize,
    /// Number of valid joiner switchers ($S_i = +1$).
    pub n_joiners: usize,
    /// Number of valid leaver switchers ($S_i = -1$).
    pub n_leavers: usize,
    /// Total valid switcher weight $N_\ell$.
    pub total_switcher_weight: f64,
    /// Number of valid bootstrap draws contributing to `se_bootstrap`.
    pub n_valid_bootstrap_draws: usize,
}

/// Joint pre-trend Wald test $W = \hat{\beta}_{\text{pl}}^\top \widehat{\Sigma}_{\text{pl}}^{-1} \hat{\beta}_{\text{pl}} \sim \chi^2_{L_{\text{pl}}}$.
#[derive(Debug, Clone, PartialEq)]
pub struct JointWaldTest {
    /// Chi-square Wald statistic.
    pub statistic: f64,
    /// Degrees of freedom ($L_{\text{pl}}$).
    pub df: usize,
    /// Upper-tail $p$-value $1 - F_{\chi^2_{\text{df}}}(W)$.
    pub p_value: f64,
}

/// Sample accounting and diagnostic metrics for [`DcdhResult`].
#[derive(Debug, Clone, PartialEq)]
pub struct DcdhDiagnostics {
    /// Total panel observations $M$.
    pub n_obs: usize,
    /// Total units $N$.
    pub n_units: usize,
    /// Total periods $T$.
    pub n_periods: usize,
    /// Total clusters $G$.
    pub n_clusters: usize,
    /// Number of distinct discrete treatment levels $|\mathcal{D}|$.
    pub n_treatment_levels: usize,
    /// Number of units that never switch away from their initial treatment ($F_i = \infty$).
    pub n_never_switchers: usize,
    /// Number of units whose first switch is upward ($S_i = +1$).
    pub n_first_switch_joiners: usize,
    /// Number of units whose first switch is downward ($S_i = -1$).
    pub n_first_switch_leavers: usize,
    /// Number of units that experience multiple switches (non-staggered reversals or multi-step changes).
    pub n_multi_switch_units: usize,
    /// Number of bootstrap replicates requested.
    pub bootstrap_reps: usize,
    /// Number of worker threads used during bootstrap.
    pub threads_used: usize,
}

/// Complete output of the de Chaisemartin & D'Haultfoeuille (2020/2024) estimators.
#[derive(Debug, Clone, PartialEq)]
pub struct DcdhResult {
    /// Instantaneous switcher estimator $\text{DID}_M$ (dCDH 2020 Theorem 4).
    pub did_m: DcdhStaticEstimate,
    /// One-period lagged placebo estimator $\text{DID}_M^{\text{pl}}$ (dCDH 2020 Section 4.3), if enabled and estimable.
    pub did_m_placebo: Option<DcdhStaticEstimate>,
    /// Multi-horizon dynamic placebos $\text{DID}_\ell^{\text{pl}}$ ordered chronologically by ascending `event_time` ($-1 - L_{\text{pl}}, \dots, -2$).
    pub placebos: Vec<DcdhHorizonEstimate>,
    /// Multi-horizon dynamic effects $\text{DID}_\ell$ ordered chronologically by ascending `event_time` ($0, \dots, L_{\text{post}} - 1$).
    pub dynamic: Vec<DcdhHorizonEstimate>,
    /// Joint analytical influence-function covariance matrix for `[placebos..., dynamic...]` (if computed).
    pub vcov_analytical: Option<Matrix>,
    /// Joint cluster bootstrap covariance matrix for `[placebos..., dynamic...]` (if computed).
    pub vcov_bootstrap: Option<Matrix>,
    /// Joint Wald test of all dynamic placebos equaling zero, if $L_{\text{pl}} \ge 1$ and $\widehat{\Sigma}_{\text{pl}}$ is positive definite.
    pub joint_placebo_test: Option<JointWaldTest>,
    /// Sample and estimation diagnostics.
    pub diagnostics: DcdhDiagnostics,
}

/// Pre-indexed panel lookup for O(1) period access and zero-copy cluster bootstrap evaluation.
struct IndexedPanel<'a> {
    panel: &'a PanelData,
    n_units: usize,
    n_periods: usize,
    n_clusters: usize,
    n_levels: usize,
    /// Dense treatment level index per observation (length M).
    obs_level: Vec<usize>,
    /// Dense grid `(u * n_periods + t) -> Option<obs_row>` when `N * T <= 4_000_000`.
    dense_grid: Option<Vec<Option<usize>>>,
    /// Fallback per-unit sorted `(t_idx, obs_row)` when grid is huge.
    sparse_rows: Vec<Vec<(usize, usize)>>,
    /// Status-quo treatment level `d0_lvl[u]` for each unit.
    d0_level: Vec<Option<usize>>,
    /// Status-quo treatment value `d0_val[u]` for each unit.
    d0_value: Vec<f64>,
    /// First switching period index `first_switch[u]` (`None` if never switches).
    first_switch: Vec<Option<usize>>,
    /// Switching direction `+1.0`, `-1.0`, or `0.0`.
    switch_sign: Vec<f64>,
    /// Number of units that never switch.
    n_never_switchers: usize,
    /// Number of first-switch joiners.
    n_first_switch_joiners: usize,
    /// Number of first-switch leavers.
    n_first_switch_leavers: usize,
    /// Number of units switching 2+ times.
    n_multi_switch_units: usize,
}

impl<'a> IndexedPanel<'a> {
    fn build(panel: &'a PanelData, treatment_tol: f64) -> Self {
        let m = panel.outcome.len();
        let n_units = panel.unit_labels.len();
        let n_periods = panel.periods.len();
        let n_clusters = panel.cluster_labels.len();

        // Cluster floating-point treatment values into sorted discrete levels.
        let mut sorted_d: Vec<f64> = panel
            .treatment
            .iter()
            .map(|&v| if v == 0.0 { 0.0 } else { v })
            .collect();
        sorted_d.sort_by(f64::total_cmp);

        let mut level_values: Vec<f64> = Vec::new();
        for d in sorted_d {
            match level_values.last() {
                None => level_values.push(d),
                Some(&last) if (d - last).abs() > treatment_tol => level_values.push(d),
                Some(_) => {}
            }
        }
        let n_levels = level_values.len();

        let mut obs_level = Vec::with_capacity(m);
        for &raw_d in &panel.treatment {
            let d = if raw_d == 0.0 { 0.0 } else { raw_d };
            // Binary search nearest level.
            let pos = level_values.partition_point(|&lv| lv < d);
            let lvl = if pos == 0 {
                0
            } else if pos >= n_levels {
                n_levels - 1
            } else if (d - level_values[pos - 1]).abs() <= (level_values[pos] - d).abs() {
                pos - 1
            } else {
                pos
            };
            obs_level.push(lvl);
        }

        let mut sparse_rows: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_units];
        for row in 0..m {
            sparse_rows[panel.unit_idx[row]].push((panel.time_idx[row], row));
        }
        for v in &mut sparse_rows {
            v.sort_by_key(|&(t, _)| t);
        }

        let grid_size = n_units.saturating_mul(n_periods);
        let dense_grid = if grid_size <= 4_000_000 {
            let mut grid = vec![None; grid_size];
            for row in 0..m {
                grid[panel.unit_idx[row] * n_periods + panel.time_idx[row]] = Some(row);
            }
            Some(grid)
        } else {
            None
        };

        let mut d0_level = vec![None; n_units];
        let mut d0_value = vec![0.0_f64; n_units];
        let mut first_switch = vec![None; n_units];
        let mut switch_sign = vec![0.0_f64; n_units];
        let mut n_never_switchers = 0usize;
        let mut n_first_switch_joiners = 0usize;
        let mut n_first_switch_leavers = 0usize;
        let mut n_multi_switch_units = 0usize;

        for u in 0..n_units {
            let rows = &sparse_rows[u];
            let Some(&(_, first_row)) = rows.first() else {
                continue;
            };
            let base_lvl = obs_level[first_row];
            let base_val = level_values[base_lvl];
            d0_level[u] = Some(base_lvl);
            d0_value[u] = base_val;

            let mut prev_lvl = base_lvl;
            let mut switches_count = 0usize;
            for &(t_idx, row) in rows.iter().skip(1) {
                let cur_lvl = obs_level[row];
                if cur_lvl != prev_lvl {
                    switches_count += 1;
                    prev_lvl = cur_lvl;
                }
                if first_switch[u].is_none() && cur_lvl != base_lvl {
                    first_switch[u] = Some(t_idx);
                    let cur_val = level_values[cur_lvl];
                    if cur_val > base_val {
                        switch_sign[u] = 1.0;
                        n_first_switch_joiners += 1;
                    } else {
                        switch_sign[u] = -1.0;
                        n_first_switch_leavers += 1;
                    }
                }
            }
            if first_switch[u].is_none() {
                n_never_switchers += 1;
            }
            if switches_count >= 2 {
                n_multi_switch_units += 1;
            }
        }

        Self {
            panel,
            n_units,
            n_periods,
            n_clusters,
            n_levels,
            obs_level,
            dense_grid,
            sparse_rows,
            d0_level,
            d0_value,
            first_switch,
            switch_sign,
            n_never_switchers,
            n_first_switch_joiners,
            n_first_switch_leavers,
            n_multi_switch_units,
        }
    }

    #[inline]
    fn obs_at(&self, u: usize, t: usize) -> Option<usize> {
        if let Some(ref grid) = self.dense_grid {
            grid[u * self.n_periods + t]
        } else {
            let rows = &self.sparse_rows[u];
            rows.binary_search_by_key(&t, |&(ti, _)| ti)
                .ok()
                .map(|idx| rows[idx].1)
        }
    }

    #[inline]
    fn eff_weight(&self, row: usize, cluster_mult: Option<&[u32]>) -> f64 {
        match cluster_mult {
            None => self.panel.weights[row],
            Some(mult) => (mult[self.panel.cluster_idx[row]] as f64) * self.panel.weights[row],
        }
    }
}

struct StaticEval {
    estimate: f64,
    joiners_estimate: Option<f64>,
    leavers_estimate: Option<f64>,
    total_switcher_weight: f64,
    joiner_weight: f64,
    leaver_weight: f64,
    n_switchers: usize,
    n_stayers: usize,
    cluster_if: Option<Vec<f64>>,
}

struct HorizonEval {
    estimate: f64,
    mean_instantaneous_dose: f64,
    mean_cumulative_dose: f64,
    n_switchers: usize,
    n_joiners: usize,
    n_leavers: usize,
    total_switcher_weight: f64,
    cluster_if: Option<Vec<f64>>,
}

#[inline]
fn kahan_add(sum: &mut f64, comp: &mut f64, val: f64) {
    let t = *sum + val;
    if sum.abs() >= val.abs() {
        *comp += (*sum - t) + val;
    } else {
        *comp += (val - t) + *sum;
    }
    *sum = t;
}

/// Pre-aggregated per-cluster transition record for O(G) zero-allocation DID_M bootstrap evaluation.
#[derive(Debug, Clone, Copy)]
struct ClusterTransitionRec {
    cluster: u32,
    d_prev: u32,
    kind: u8, // 0 = stayer, 1 = joiner, 2 = leaver
    w_sum: f64,
    w_dy_sum: f64,
    w_dd_sum: f64,
}

/// Flattened CSR table of cluster-aggregated DID_M / DID_M^pl transitions across periods.
struct PreparedDidM {
    n_levels: usize,
    period_offsets: Vec<usize>,
    recs: Vec<ClusterTransitionRec>,
}

/// Per-thread reusable scratch buffers for zero-allocation DID_M bootstrap evaluation.
struct DidMWorkspace {
    n0: Vec<f64>,
    n0_c: Vec<f64>,
    sum_dy0: Vec<f64>,
    sum_dy0_c: Vec<f64>,
    n_plus: Vec<f64>,
    n_plus_c: Vec<f64>,
    sum_dy_plus: Vec<f64>,
    sum_dy_plus_c: Vec<f64>,
    sum_dd_plus: Vec<f64>,
    sum_dd_plus_c: Vec<f64>,
    n_minus: Vec<f64>,
    n_minus_c: Vec<f64>,
    sum_dy_minus: Vec<f64>,
    sum_dy_minus_c: Vec<f64>,
    sum_dd_minus: Vec<f64>,
    sum_dd_minus_c: Vec<f64>,
}

impl DidMWorkspace {
    fn new(n_levels: usize) -> Self {
        Self {
            n0: vec![0.0; n_levels],
            n0_c: vec![0.0; n_levels],
            sum_dy0: vec![0.0; n_levels],
            sum_dy0_c: vec![0.0; n_levels],
            n_plus: vec![0.0; n_levels],
            n_plus_c: vec![0.0; n_levels],
            sum_dy_plus: vec![0.0; n_levels],
            sum_dy_plus_c: vec![0.0; n_levels],
            sum_dd_plus: vec![0.0; n_levels],
            sum_dd_plus_c: vec![0.0; n_levels],
            n_minus: vec![0.0; n_levels],
            n_minus_c: vec![0.0; n_levels],
            sum_dy_minus: vec![0.0; n_levels],
            sum_dy_minus_c: vec![0.0; n_levels],
            sum_dd_minus: vec![0.0; n_levels],
            sum_dd_minus_c: vec![0.0; n_levels],
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.n0.fill(0.0);
        self.n0_c.fill(0.0);
        self.sum_dy0.fill(0.0);
        self.sum_dy0_c.fill(0.0);
        self.n_plus.fill(0.0);
        self.n_plus_c.fill(0.0);
        self.sum_dy_plus.fill(0.0);
        self.sum_dy_plus_c.fill(0.0);
        self.sum_dd_plus.fill(0.0);
        self.sum_dd_plus_c.fill(0.0);
        self.n_minus.fill(0.0);
        self.n_minus_c.fill(0.0);
        self.sum_dy_minus.fill(0.0);
        self.sum_dy_minus_c.fill(0.0);
        self.sum_dd_minus.fill(0.0);
        self.sum_dd_minus_c.fill(0.0);
    }
}

impl PreparedDidM {
    fn build(idx: &IndexedPanel<'_>, is_placebo: bool, require_consecutive: bool) -> Self {
        let start_s = if is_placebo { 2 } else { 1 };
        let n_lvl = idx.n_levels;
        let mut period_offsets = Vec::with_capacity(idx.n_periods.saturating_sub(start_s) + 1);
        let mut recs = Vec::new();
        period_offsets.push(0);

        if idx.n_periods <= start_s {
            return Self {
                n_levels: n_lvl,
                period_offsets,
                recs,
            };
        }

        let mut has_stayer = vec![false; n_lvl];
        let mut has_switcher = vec![false; n_lvl];
        let n_cl = idx.n_clusters;
        // Per-(d_prev, kind, cluster) Neumaier accumulators for exact cluster pre-aggregation.
        let stride = n_cl * 3;
        let mut w_s = vec![0.0_f64; n_lvl * stride];
        let mut w_c = vec![0.0_f64; n_lvl * stride];
        let mut wdy_s = vec![0.0_f64; n_lvl * stride];
        let mut wdy_c = vec![0.0_f64; n_lvl * stride];
        let mut wdd_s = vec![0.0_f64; n_lvl * stride];
        let mut wdd_c = vec![0.0_f64; n_lvl * stride];
        let mut touched: Vec<usize> = Vec::with_capacity(n_cl.min(idx.n_units) * 2);
        let mut seen_slot = vec![false; n_lvl * stride];

        for s in start_s..idx.n_periods {
            if require_consecutive {
                if idx.panel.periods[s] - idx.panel.periods[s - 1] != 1 {
                    continue;
                }
                if is_placebo && idx.panel.periods[s - 1] - idx.panel.periods[s - 2] != 1 {
                    continue;
                }
            }
            has_stayer.fill(false);
            has_switcher.fill(false);
            for &slot in &touched {
                w_s[slot] = 0.0;
                w_c[slot] = 0.0;
                wdy_s[slot] = 0.0;
                wdy_c[slot] = 0.0;
                wdd_s[slot] = 0.0;
                wdd_c[slot] = 0.0;
                seen_slot[slot] = false;
            }
            touched.clear();

            for u in 0..idx.n_units {
                let Some(row_s) = idx.obs_at(u, s) else {
                    continue;
                };
                let Some(row_prev) = idx.obs_at(u, s - 1) else {
                    continue;
                };
                let d_prev = idx.obs_level[row_prev];
                let d_curr = idx.obs_level[row_s];

                let dy = if is_placebo {
                    let Some(row_prev2) = idx.obs_at(u, s - 2) else {
                        continue;
                    };
                    if idx.obs_level[row_prev2] != d_prev {
                        continue;
                    }
                    idx.panel.outcome[row_prev] - idx.panel.outcome[row_prev2]
                } else {
                    idx.panel.outcome[row_s] - idx.panel.outcome[row_prev]
                };

                let (kind, dd) = if d_curr == d_prev {
                    has_stayer[d_prev] = true;
                    (0usize, 0.0)
                } else if d_curr > d_prev {
                    has_switcher[d_prev] = true;
                    (
                        1usize,
                        idx.panel.treatment[row_s] - idx.panel.treatment[row_prev],
                    )
                } else {
                    has_switcher[d_prev] = true;
                    (
                        2usize,
                        idx.panel.treatment[row_prev] - idx.panel.treatment[row_s],
                    )
                };

                let g = idx.panel.cluster_idx[row_s];
                let w = idx.panel.weights[row_s];
                let slot = d_prev * stride + kind * n_cl + g;
                if !seen_slot[slot] {
                    seen_slot[slot] = true;
                    touched.push(slot);
                }
                kahan_add(&mut w_s[slot], &mut w_c[slot], w);
                kahan_add(&mut wdy_s[slot], &mut wdy_c[slot], w * dy);
                if kind != 0 {
                    kahan_add(&mut wdd_s[slot], &mut wdd_c[slot], w * dd);
                }
            }

            let mut pushed = false;
            for &slot in &touched {
                let d = slot / stride;
                if !has_stayer[d] || !has_switcher[d] {
                    continue;
                }
                let rem = slot % stride;
                let kind = (rem / n_cl) as u8;
                let g = (rem % n_cl) as u32;
                recs.push(ClusterTransitionRec {
                    cluster: g,
                    d_prev: d as u32,
                    kind,
                    w_sum: w_s[slot] + w_c[slot],
                    w_dy_sum: wdy_s[slot] + wdy_c[slot],
                    w_dd_sum: wdd_s[slot] + wdd_c[slot],
                });
                pushed = true;
            }
            if pushed {
                period_offsets.push(recs.len());
            }
        }

        Self {
            n_levels: n_lvl,
            period_offsets,
            recs,
        }
    }

    /// Evaluates DID_M / DID_M^pl for bootstrap cluster weights in O(G) per period with zero heap allocations.
    #[inline]
    fn eval_bootstrap(&self, cluster_mult: &[u32], ws: &mut DidMWorkspace) -> f64 {
        let n_lvl = self.n_levels;
        let mut u_plus = 0.0_f64;
        let mut u_plus_c = 0.0_f64;
        let mut v_plus = 0.0_f64;
        let mut v_plus_c = 0.0_f64;
        let mut u_minus = 0.0_f64;
        let mut u_minus_c = 0.0_f64;
        let mut v_minus = 0.0_f64;
        let mut v_minus_c = 0.0_f64;

        for win in self.period_offsets.windows(2) {
            ws.clear();
            let slice = &self.recs[win[0]..win[1]];
            for rec in slice {
                let mf = cluster_mult[rec.cluster as usize] as f64;
                if mf == 0.0 {
                    continue;
                }
                let d = rec.d_prev as usize;
                match rec.kind {
                    0 => {
                        kahan_add(&mut ws.n0[d], &mut ws.n0_c[d], mf * rec.w_sum);
                        kahan_add(&mut ws.sum_dy0[d], &mut ws.sum_dy0_c[d], mf * rec.w_dy_sum);
                    }
                    1 => {
                        kahan_add(&mut ws.n_plus[d], &mut ws.n_plus_c[d], mf * rec.w_sum);
                        kahan_add(
                            &mut ws.sum_dy_plus[d],
                            &mut ws.sum_dy_plus_c[d],
                            mf * rec.w_dy_sum,
                        );
                        kahan_add(
                            &mut ws.sum_dd_plus[d],
                            &mut ws.sum_dd_plus_c[d],
                            mf * rec.w_dd_sum,
                        );
                    }
                    _ => {
                        kahan_add(&mut ws.n_minus[d], &mut ws.n_minus_c[d], mf * rec.w_sum);
                        kahan_add(
                            &mut ws.sum_dy_minus[d],
                            &mut ws.sum_dy_minus_c[d],
                            mf * rec.w_dy_sum,
                        );
                        kahan_add(
                            &mut ws.sum_dd_minus[d],
                            &mut ws.sum_dd_minus_c[d],
                            mf * rec.w_dd_sum,
                        );
                    }
                }
            }

            for d in 0..n_lvl {
                let n0_d = ws.n0[d] + ws.n0_c[d];
                if n0_d <= 0.0 {
                    continue;
                }
                let np_d = ws.n_plus[d] + ws.n_plus_c[d];
                let ddp_d = ws.sum_dd_plus[d] + ws.sum_dd_plus_c[d];
                let nm_d = ws.n_minus[d] + ws.n_minus_c[d];
                let ddm_d = ws.sum_dd_minus[d] + ws.sum_dd_minus_c[d];
                let has_p = np_d > 0.0 && ddp_d > 0.0;
                let has_m = nm_d > 0.0 && ddm_d > 0.0;
                if !has_p && !has_m {
                    continue;
                }
                let mean_dy0 = (ws.sum_dy0[d] + ws.sum_dy0_c[d]) / n0_d;
                if has_p {
                    let mean_dy_p = (ws.sum_dy_plus[d] + ws.sum_dy_plus_c[d]) / np_d;
                    kahan_add(&mut u_plus, &mut u_plus_c, np_d * (mean_dy_p - mean_dy0));
                    kahan_add(&mut v_plus, &mut v_plus_c, ddp_d);
                }
                if has_m {
                    let mean_dy_m = (ws.sum_dy_minus[d] + ws.sum_dy_minus_c[d]) / nm_d;
                    kahan_add(&mut u_minus, &mut u_minus_c, nm_d * (mean_dy0 - mean_dy_m));
                    kahan_add(&mut v_minus, &mut v_minus_c, ddm_d);
                }
            }
        }

        let vp = v_plus + v_plus_c;
        let vm = v_minus + v_minus_c;
        let v_tot = vp + vm;
        if v_tot <= 0.0 || !v_tot.is_finite() {
            f64::NAN
        } else {
            ((u_plus + u_plus_c) + (u_minus + u_minus_c)) / v_tot
        }
    }
}

/// Pre-aggregated per-cluster control record for O(G) zero-allocation horizon bootstrap.
#[derive(Debug, Clone, Copy)]
struct HorizonCtrlRec {
    cluster: u32,
    w_sum: f64,
    w_dy_sum: f64,
}

/// Pre-aggregated per-cluster switcher record for O(G) zero-allocation horizon bootstrap.
#[derive(Debug, Clone, Copy)]
struct HorizonSwRec {
    cluster: u32,
    w_sum: f64,
    w_sign_sum: f64,
    w_sign_dy_sum: f64,
}

#[derive(Debug, Clone, Copy)]
struct HorizonCellRange {
    ct_start: usize,
    ct_end: usize,
    sw_start: usize,
    sw_end: usize,
}

/// Contiguous pre-extracted (f, d) switcher/control cells for a single dynamic or placebo horizon.
struct PreparedHorizon {
    cells: Vec<HorizonCellRange>,
    controls: Vec<HorizonCtrlRec>,
    switchers: Vec<HorizonSwRec>,
}

impl PreparedHorizon {
    fn build(
        idx: &IndexedPanel<'_>,
        horizon: usize,
        is_placebo: bool,
        placebo_rule: DcdhPlaceboControlRule,
        require_consecutive: bool,
    ) -> Self {
        let mut cells = Vec::new();
        let mut controls = Vec::new();
        let mut switchers = Vec::new();

        if horizon == 0 {
            return Self {
                cells,
                controls,
                switchers,
            };
        }
        let t_len = idx.n_periods;
        let f_start = if is_placebo { 1 + horizon } else { 1 };
        let f_end = if is_placebo && placebo_rule == DcdhPlaceboControlRule::PreSwitchControl {
            t_len
        } else if t_len > horizon {
            t_len - horizon + 1
        } else {
            return Self {
                cells,
                controls,
                switchers,
            };
        };
        if f_start >= f_end {
            return Self {
                cells,
                controls,
                switchers,
            };
        }

        let n_lvl = idx.n_levels;
        let n_cl = idx.n_clusters;
        let mut sw_w_s = vec![0.0_f64; n_lvl * n_cl];
        let mut sw_w_c = vec![0.0_f64; n_lvl * n_cl];
        let mut sw_ws_s = vec![0.0_f64; n_lvl * n_cl];
        let mut sw_ws_c = vec![0.0_f64; n_lvl * n_cl];
        let mut sw_wsdy_s = vec![0.0_f64; n_lvl * n_cl];
        let mut sw_wsdy_c = vec![0.0_f64; n_lvl * n_cl];
        let mut ct_w_s = vec![0.0_f64; n_lvl * n_cl];
        let mut ct_w_c = vec![0.0_f64; n_lvl * n_cl];
        let mut ct_wdy_s = vec![0.0_f64; n_lvl * n_cl];
        let mut ct_wdy_c = vec![0.0_f64; n_lvl * n_cl];
        let mut sw_seen = vec![false; n_lvl * n_cl];
        let mut ct_seen = vec![false; n_lvl * n_cl];
        let mut sw_touched: Vec<Vec<usize>> = vec![Vec::new(); n_lvl];
        let mut ct_touched: Vec<Vec<usize>> = vec![Vec::new(); n_lvl];

        for f in f_start..f_end {
            let base_t = f - 1;
            let target_t = if is_placebo {
                f - 1 - horizon
            } else {
                f - 1 + horizon
            };
            if require_consecutive {
                if idx.panel.periods[f] - idx.panel.periods[base_t] != 1 {
                    continue;
                }
                let expected_diff = if is_placebo {
                    -(horizon as i64)
                } else {
                    horizon as i64
                };
                if idx.panel.periods[target_t] - idx.panel.periods[base_t] != expected_diff {
                    continue;
                }
                if is_placebo
                    && placebo_rule == DcdhPlaceboControlRule::StrictControlMatch
                    && idx.panel.periods[f - 1 + horizon] - idx.panel.periods[base_t]
                        != horizon as i64
                {
                    continue;
                }
            }
            let ctrl_cutoff =
                if is_placebo && placebo_rule == DcdhPlaceboControlRule::PreSwitchControl {
                    f - 1
                } else {
                    f - 1 + horizon
                };

            for d in 0..n_lvl {
                for &slot in &sw_touched[d] {
                    sw_w_s[slot] = 0.0;
                    sw_w_c[slot] = 0.0;
                    sw_ws_s[slot] = 0.0;
                    sw_ws_c[slot] = 0.0;
                    sw_wsdy_s[slot] = 0.0;
                    sw_wsdy_c[slot] = 0.0;
                    sw_seen[slot] = false;
                }
                sw_touched[d].clear();
                for &slot in &ct_touched[d] {
                    ct_w_s[slot] = 0.0;
                    ct_w_c[slot] = 0.0;
                    ct_wdy_s[slot] = 0.0;
                    ct_wdy_c[slot] = 0.0;
                    ct_seen[slot] = false;
                }
                ct_touched[d].clear();
            }

            for u in 0..idx.n_units {
                let Some(d0) = idx.d0_level[u] else {
                    continue;
                };
                let Some(row_base) = idx.obs_at(u, base_t) else {
                    continue;
                };
                let Some(row_target) = idx.obs_at(u, target_t) else {
                    continue;
                };
                let weight_row = if is_placebo { row_base } else { row_target };
                let w = idx.panel.weights[weight_row];
                let g = idx.panel.cluster_idx[weight_row];
                let dy = idx.panel.outcome[row_target] - idx.panel.outcome[row_base];
                let slot = d0 * n_cl + g;

                match idx.first_switch[u] {
                    Some(fu) if fu == f => {
                        if is_placebo
                            && placebo_rule == DcdhPlaceboControlRule::StrictControlMatch
                            && idx.obs_at(u, f - 1 + horizon).is_none()
                        {
                            continue;
                        }
                        if !sw_seen[slot] {
                            sw_seen[slot] = true;
                            sw_touched[d0].push(slot);
                        }
                        let ws_val = w * idx.switch_sign[u];
                        kahan_add(&mut sw_w_s[slot], &mut sw_w_c[slot], w);
                        kahan_add(&mut sw_ws_s[slot], &mut sw_ws_c[slot], ws_val);
                        kahan_add(&mut sw_wsdy_s[slot], &mut sw_wsdy_c[slot], ws_val * dy);
                    }
                    None => {
                        if !ct_seen[slot] {
                            ct_seen[slot] = true;
                            ct_touched[d0].push(slot);
                        }
                        kahan_add(&mut ct_w_s[slot], &mut ct_w_c[slot], w);
                        kahan_add(&mut ct_wdy_s[slot], &mut ct_wdy_c[slot], w * dy);
                    }
                    Some(fu) if fu > ctrl_cutoff => {
                        if !ct_seen[slot] {
                            ct_seen[slot] = true;
                            ct_touched[d0].push(slot);
                        }
                        kahan_add(&mut ct_w_s[slot], &mut ct_w_c[slot], w);
                        kahan_add(&mut ct_wdy_s[slot], &mut ct_wdy_c[slot], w * dy);
                    }
                    Some(_) => {}
                }
            }

            for d in 0..n_lvl {
                if sw_touched[d].is_empty() || ct_touched[d].is_empty() {
                    continue;
                }
                let ct_start = controls.len();
                for &slot in &ct_touched[d] {
                    controls.push(HorizonCtrlRec {
                        cluster: (slot % n_cl) as u32,
                        w_sum: ct_w_s[slot] + ct_w_c[slot],
                        w_dy_sum: ct_wdy_s[slot] + ct_wdy_c[slot],
                    });
                }
                let ct_end = controls.len();
                let sw_start = switchers.len();
                for &slot in &sw_touched[d] {
                    switchers.push(HorizonSwRec {
                        cluster: (slot % n_cl) as u32,
                        w_sum: sw_w_s[slot] + sw_w_c[slot],
                        w_sign_sum: sw_ws_s[slot] + sw_ws_c[slot],
                        w_sign_dy_sum: sw_wsdy_s[slot] + sw_wsdy_c[slot],
                    });
                }
                let sw_end = switchers.len();
                cells.push(HorizonCellRange {
                    ct_start,
                    ct_end,
                    sw_start,
                    sw_end,
                });
            }
        }

        Self {
            cells,
            controls,
            switchers,
        }
    }

    /// Evaluates DID_l / DID_l^pl for bootstrap cluster weights in O(G) using branchless 4x-unrolled
    /// FMA-friendly accumulators with zero heap allocations.
    #[inline]
    fn eval_bootstrap(&self, cluster_mult: &[u32]) -> f64 {
        let mut num_sum = 0.0_f64;
        let mut num_comp = 0.0_f64;
        let mut n_ell = 0.0_f64;
        let mut n_ell_comp = 0.0_f64;

        for cell in &self.cells {
            let ct = &self.controls[cell.ct_start..cell.ct_end];
            let (ct_chunks, ct_rem) = ct.as_chunks::<4>();
            let (mut n0_0, mut n0_1, mut n0_2, mut n0_3) = (0.0, 0.0, 0.0, 0.0);
            let (mut dy0_0, mut dy0_1, mut dy0_2, mut dy0_3) = (0.0, 0.0, 0.0, 0.0);
            for ch in ct_chunks {
                let m0 = cluster_mult[ch[0].cluster as usize] as f64;
                let m1 = cluster_mult[ch[1].cluster as usize] as f64;
                let m2 = cluster_mult[ch[2].cluster as usize] as f64;
                let m3 = cluster_mult[ch[3].cluster as usize] as f64;
                n0_0 += m0 * ch[0].w_sum;
                n0_1 += m1 * ch[1].w_sum;
                n0_2 += m2 * ch[2].w_sum;
                n0_3 += m3 * ch[3].w_sum;
                dy0_0 += m0 * ch[0].w_dy_sum;
                dy0_1 += m1 * ch[1].w_dy_sum;
                dy0_2 += m2 * ch[2].w_dy_sum;
                dy0_3 += m3 * ch[3].w_dy_sum;
            }
            let mut n0_tail = 0.0_f64;
            let mut dy0_tail = 0.0_f64;
            for rec in ct_rem {
                let mf = cluster_mult[rec.cluster as usize] as f64;
                n0_tail += mf * rec.w_sum;
                dy0_tail += mf * rec.w_dy_sum;
            }
            let n0_tot = (n0_0 + n0_1) + (n0_2 + n0_3) + n0_tail;
            if n0_tot <= 0.0 {
                continue;
            }
            let mean_dy0 = ((dy0_0 + dy0_1) + (dy0_2 + dy0_3) + dy0_tail) / n0_tot;

            let sw = &self.switchers[cell.sw_start..cell.sw_end];
            let (sw_chunks, sw_rem) = sw.as_chunks::<4>();
            let (mut w_0, mut w_1, mut w_2, mut w_3) = (0.0, 0.0, 0.0, 0.0);
            let (mut ws_0, mut ws_1, mut ws_2, mut ws_3) = (0.0, 0.0, 0.0, 0.0);
            let (mut wsd_0, mut wsd_1, mut wsd_2, mut wsd_3) = (0.0, 0.0, 0.0, 0.0);
            for ch in sw_chunks {
                let m0 = cluster_mult[ch[0].cluster as usize] as f64;
                let m1 = cluster_mult[ch[1].cluster as usize] as f64;
                let m2 = cluster_mult[ch[2].cluster as usize] as f64;
                let m3 = cluster_mult[ch[3].cluster as usize] as f64;
                w_0 += m0 * ch[0].w_sum;
                w_1 += m1 * ch[1].w_sum;
                w_2 += m2 * ch[2].w_sum;
                w_3 += m3 * ch[3].w_sum;
                ws_0 += m0 * ch[0].w_sign_sum;
                ws_1 += m1 * ch[1].w_sign_sum;
                ws_2 += m2 * ch[2].w_sign_sum;
                ws_3 += m3 * ch[3].w_sign_sum;
                wsd_0 += m0 * ch[0].w_sign_dy_sum;
                wsd_1 += m1 * ch[1].w_sign_dy_sum;
                wsd_2 += m2 * ch[2].w_sign_dy_sum;
                wsd_3 += m3 * ch[3].w_sign_dy_sum;
            }
            let mut w_tail = 0.0_f64;
            let mut ws_tail = 0.0_f64;
            let mut wsd_tail = 0.0_f64;
            for rec in sw_rem {
                let mf = cluster_mult[rec.cluster as usize] as f64;
                w_tail += mf * rec.w_sum;
                ws_tail += mf * rec.w_sign_sum;
                wsd_tail += mf * rec.w_sign_dy_sum;
            }
            let cell_w = (w_0 + w_1) + (w_2 + w_3) + w_tail;
            let cell_ws = (ws_0 + ws_1) + (ws_2 + ws_3) + ws_tail;
            let cell_wsd = (wsd_0 + wsd_1) + (wsd_2 + wsd_3) + wsd_tail;
            kahan_add(&mut num_sum, &mut num_comp, cell_wsd - cell_ws * mean_dy0);
            kahan_add(&mut n_ell, &mut n_ell_comp, cell_w);
        }

        let denom = n_ell + n_ell_comp;
        if denom <= 0.0 || !denom.is_finite() {
            f64::NAN
        } else {
            (num_sum + num_comp) / denom
        }
    }
}

/// Evaluates $\text{DID}_M$ (`is_placebo = false`) or $\text{DID}_M^{\text{pl}}$ (`is_placebo = true`).
fn eval_did_m(
    idx: &IndexedPanel<'_>,
    is_placebo: bool,
    require_consecutive: bool,
    cluster_mult: Option<&[u32]>,
    compute_if: bool,
) -> Option<StaticEval> {
    let start_s = if is_placebo { 2 } else { 1 };
    if idx.n_periods <= start_s {
        return None;
    }

    let n_lvl = idx.n_levels;
    let mut u_plus_terms = Vec::new();
    let mut v_plus_terms = Vec::new();
    let mut u_minus_terms = Vec::new();
    let mut v_minus_terms = Vec::new();
    let mut w_plus_tot = 0.0_f64;
    let mut w_minus_tot = 0.0_f64;
    let mut n_switchers_tot = 0usize;
    let mut n_stayers_tot = 0usize;

    // Store per-(s, d) cell statistics when computing IF so we avoid re-scanning if not needed.
    struct CellMeta {
        s: usize,
        d: usize,
        mean_dy0: f64,
        n0: f64,
        n_plus: f64,
        n_minus: f64,
    }
    let mut valid_cells: Vec<CellMeta> = Vec::new();

    // Reusable Neumaier-compensated buffers per period s.
    let mut n0 = vec![0.0_f64; n_lvl];
    let mut n0_c = vec![0.0_f64; n_lvl];
    let mut sum_dy0 = vec![0.0_f64; n_lvl];
    let mut sum_dy0_c = vec![0.0_f64; n_lvl];
    let mut cnt0 = vec![0usize; n_lvl];

    let mut n_plus = vec![0.0_f64; n_lvl];
    let mut n_plus_c = vec![0.0_f64; n_lvl];
    let mut sum_dy_plus = vec![0.0_f64; n_lvl];
    let mut sum_dy_plus_c = vec![0.0_f64; n_lvl];
    let mut sum_dd_plus = vec![0.0_f64; n_lvl];
    let mut sum_dd_plus_c = vec![0.0_f64; n_lvl];
    let mut cnt_plus = vec![0usize; n_lvl];

    let mut n_minus = vec![0.0_f64; n_lvl];
    let mut n_minus_c = vec![0.0_f64; n_lvl];
    let mut sum_dy_minus = vec![0.0_f64; n_lvl];
    let mut sum_dy_minus_c = vec![0.0_f64; n_lvl];
    let mut sum_dd_minus = vec![0.0_f64; n_lvl];
    let mut sum_dd_minus_c = vec![0.0_f64; n_lvl];
    let mut cnt_minus = vec![0usize; n_lvl];

    for s in start_s..idx.n_periods {
        if require_consecutive {
            if idx.panel.periods[s] - idx.panel.periods[s - 1] != 1 {
                continue;
            }
            if is_placebo && idx.panel.periods[s - 1] - idx.panel.periods[s - 2] != 1 {
                continue;
            }
        }

        n0.fill(0.0);
        n0_c.fill(0.0);
        sum_dy0.fill(0.0);
        sum_dy0_c.fill(0.0);
        cnt0.fill(0);
        n_plus.fill(0.0);
        n_plus_c.fill(0.0);
        sum_dy_plus.fill(0.0);
        sum_dy_plus_c.fill(0.0);
        sum_dd_plus.fill(0.0);
        sum_dd_plus_c.fill(0.0);
        cnt_plus.fill(0);
        n_minus.fill(0.0);
        n_minus_c.fill(0.0);
        sum_dy_minus.fill(0.0);
        sum_dy_minus_c.fill(0.0);
        sum_dd_minus.fill(0.0);
        sum_dd_minus_c.fill(0.0);
        cnt_minus.fill(0);

        for u in 0..idx.n_units {
            let Some(row_s) = idx.obs_at(u, s) else {
                continue;
            };
            let Some(row_prev) = idx.obs_at(u, s - 1) else {
                continue;
            };
            let w = idx.eff_weight(row_s, cluster_mult);
            if w == 0.0 {
                continue;
            }
            let d_prev = idx.obs_level[row_prev];
            let d_curr = idx.obs_level[row_s];

            let dy = if is_placebo {
                let Some(row_prev2) = idx.obs_at(u, s - 2) else {
                    continue;
                };
                if idx.obs_level[row_prev2] != d_prev {
                    continue;
                }
                idx.panel.outcome[row_prev] - idx.panel.outcome[row_prev2]
            } else {
                idx.panel.outcome[row_s] - idx.panel.outcome[row_prev]
            };

            if d_curr == d_prev {
                kahan_add(&mut n0[d_prev], &mut n0_c[d_prev], w);
                kahan_add(&mut sum_dy0[d_prev], &mut sum_dy0_c[d_prev], w * dy);
                cnt0[d_prev] += 1;
            } else if d_curr > d_prev {
                let dd = idx.panel.treatment[row_s] - idx.panel.treatment[row_prev];
                kahan_add(&mut n_plus[d_prev], &mut n_plus_c[d_prev], w);
                kahan_add(&mut sum_dy_plus[d_prev], &mut sum_dy_plus_c[d_prev], w * dy);
                kahan_add(&mut sum_dd_plus[d_prev], &mut sum_dd_plus_c[d_prev], w * dd);
                cnt_plus[d_prev] += 1;
            } else {
                let dd = idx.panel.treatment[row_prev] - idx.panel.treatment[row_s];
                kahan_add(&mut n_minus[d_prev], &mut n_minus_c[d_prev], w);
                kahan_add(
                    &mut sum_dy_minus[d_prev],
                    &mut sum_dy_minus_c[d_prev],
                    w * dy,
                );
                kahan_add(
                    &mut sum_dd_minus[d_prev],
                    &mut sum_dd_minus_c[d_prev],
                    w * dd,
                );
                cnt_minus[d_prev] += 1;
            }
        }

        for d in 0..n_lvl {
            n0[d] += n0_c[d];
            sum_dy0[d] += sum_dy0_c[d];
            n_plus[d] += n_plus_c[d];
            sum_dy_plus[d] += sum_dy_plus_c[d];
            sum_dd_plus[d] += sum_dd_plus_c[d];
            n_minus[d] += n_minus_c[d];
            sum_dy_minus[d] += sum_dy_minus_c[d];
            sum_dd_minus[d] += sum_dd_minus_c[d];
            if n0[d] <= 0.0 {
                continue;
            }
            let has_p = n_plus[d] > 0.0 && sum_dd_plus[d] > 0.0;
            let has_m = n_minus[d] > 0.0 && sum_dd_minus[d] > 0.0;
            if !has_p && !has_m {
                continue;
            }
            let mean_dy0 = sum_dy0[d] / n0[d];
            n_stayers_tot += cnt0[d];

            if has_p {
                let mean_dy_p = sum_dy_plus[d] / n_plus[d];
                u_plus_terms.push(n_plus[d] * (mean_dy_p - mean_dy0));
                v_plus_terms.push(sum_dd_plus[d]);
                w_plus_tot += n_plus[d];
                n_switchers_tot += cnt_plus[d];
            }
            if has_m {
                let mean_dy_m = sum_dy_minus[d] / n_minus[d];
                u_minus_terms.push(n_minus[d] * (mean_dy0 - mean_dy_m));
                v_minus_terms.push(sum_dd_minus[d]);
                w_minus_tot += n_minus[d];
                n_switchers_tot += cnt_minus[d];
            }

            if compute_if {
                valid_cells.push(CellMeta {
                    s,
                    d,
                    mean_dy0,
                    n0: n0[d],
                    n_plus: if has_p { n_plus[d] } else { 0.0 },
                    n_minus: if has_m { n_minus[d] } else { 0.0 },
                });
            }
        }
    }

    let u_plus = compensated_sum(&u_plus_terms);
    let v_plus = compensated_sum(&v_plus_terms);
    let u_minus = compensated_sum(&u_minus_terms);
    let v_minus = compensated_sum(&v_minus_terms);
    let v_total = v_plus + v_minus;

    if v_total <= 0.0 || !v_total.is_finite() {
        return None;
    }

    let estimate = (u_plus + u_minus) / v_total;
    let joiners_estimate = if v_plus > 0.0 {
        Some(u_plus / v_plus)
    } else {
        None
    };
    let leavers_estimate = if v_minus > 0.0 {
        Some(u_minus / v_minus)
    } else {
        None
    };

    let cluster_if = if compute_if {
        let mut psi_sum = vec![0.0_f64; idx.n_clusters];
        let mut psi_comp = vec![0.0_f64; idx.n_clusters];

        // Index valid cells by (s, d) for fast lookup.
        let mut cell_lookup: Vec<Option<usize>> = vec![None; idx.n_periods * n_lvl];
        for (ci, cm) in valid_cells.iter().enumerate() {
            cell_lookup[cm.s * n_lvl + cm.d] = Some(ci);
        }

        for s in start_s..idx.n_periods {
            if require_consecutive {
                if idx.panel.periods[s] - idx.panel.periods[s - 1] != 1 {
                    continue;
                }
                if is_placebo && idx.panel.periods[s - 1] - idx.panel.periods[s - 2] != 1 {
                    continue;
                }
            }
            for u in 0..idx.n_units {
                let Some(row_s) = idx.obs_at(u, s) else {
                    continue;
                };
                let Some(row_prev) = idx.obs_at(u, s - 1) else {
                    continue;
                };
                let d_prev = idx.obs_level[row_prev];
                let Some(ci) = cell_lookup[s * n_lvl + d_prev] else {
                    continue;
                };
                let cm = &valid_cells[ci];
                let w = idx.eff_weight(row_s, cluster_mult);
                if w == 0.0 {
                    continue;
                }
                let dy = if is_placebo {
                    let Some(row_prev2) = idx.obs_at(u, s - 2) else {
                        continue;
                    };
                    if idx.obs_level[row_prev2] != d_prev {
                        continue;
                    }
                    idx.panel.outcome[row_prev] - idx.panel.outcome[row_prev2]
                } else {
                    idx.panel.outcome[row_s] - idx.panel.outcome[row_prev]
                };

                let d_curr = idx.obs_level[row_s];
                let contrib = if d_curr == d_prev {
                    (w / v_total) * ((cm.n_minus - cm.n_plus) / cm.n0) * (dy - cm.mean_dy0)
                } else if d_curr > d_prev && cm.n_plus > 0.0 {
                    let dd = idx.panel.treatment[row_s] - idx.panel.treatment[row_prev];
                    (w / v_total) * ((dy - cm.mean_dy0) - estimate * dd)
                } else if d_curr < d_prev && cm.n_minus > 0.0 {
                    let dd = idx.panel.treatment[row_prev] - idx.panel.treatment[row_s];
                    (w / v_total) * ((cm.mean_dy0 - dy) - estimate * dd)
                } else {
                    0.0
                };

                let g = idx.panel.cluster_idx[row_s];
                let t = psi_sum[g] + contrib;
                if psi_sum[g].abs() >= contrib.abs() {
                    psi_comp[g] += (psi_sum[g] - t) + contrib;
                } else {
                    psi_comp[g] += (contrib - t) + psi_sum[g];
                }
                psi_sum[g] = t;
            }
        }

        for g in 0..idx.n_clusters {
            psi_sum[g] += psi_comp[g];
        }
        Some(psi_sum)
    } else {
        None
    };

    Some(StaticEval {
        estimate,
        joiners_estimate,
        leavers_estimate,
        total_switcher_weight: w_plus_tot + w_minus_tot,
        joiner_weight: w_plus_tot,
        leaver_weight: w_minus_tot,
        n_switchers: n_switchers_tot,
        n_stayers: n_stayers_tot,
        cluster_if,
    })
}

/// Evaluates dynamic $\text{DID}_\ell$ (`is_placebo = false`) or dynamic placebo $\text{DID}_\ell^{\text{pl}}$ (`is_placebo = true`).
fn eval_did_horizon(
    idx: &IndexedPanel<'_>,
    horizon: usize,
    is_placebo: bool,
    placebo_rule: DcdhPlaceboControlRule,
    require_consecutive: bool,
    cluster_mult: Option<&[u32]>,
    compute_if: bool,
) -> Option<HorizonEval> {
    if horizon == 0 {
        return None;
    }
    let t_len = idx.n_periods;
    let f_start = if is_placebo { 1 + horizon } else { 1 };
    let f_end = if is_placebo && placebo_rule == DcdhPlaceboControlRule::PreSwitchControl {
        t_len
    } else if t_len > horizon {
        t_len - horizon + 1
    } else {
        return None;
    };
    if f_start >= f_end {
        return None;
    }

    let n_lvl = idx.n_levels;

    // Collect valid switcher and control contrasts per (f, d).
    let mut switcher_terms = Vec::new();
    let mut inst_dose_terms = Vec::new();
    let mut cum_dose_terms = Vec::new();
    let mut n_ell = 0.0_f64;
    let mut n_ell_comp = 0.0_f64;
    let mut n_switchers = 0usize;
    let mut n_joiners = 0usize;
    let mut n_leavers = 0usize;

    struct SwitcherRecord {
        did_i: f64,
        w: f64,
        cluster: usize,
    }
    struct ControlRecord {
        dy: f64,
        w: f64,
        cluster: usize,
        mean_dy0: f64,
        n_s_signed: f64,
        n0: f64,
    }

    let mut sw_recs: Vec<SwitcherRecord> = Vec::new();
    let mut ct_recs: Vec<ControlRecord> = Vec::new();
    let mut sw_by_d: Vec<Vec<(usize, usize, usize, f64)>> = vec![Vec::new(); n_lvl];
    let mut ct_by_d: Vec<Vec<(usize, usize, usize, f64)>> = vec![Vec::new(); n_lvl];
    let mut n0_vec: Vec<f64> = Vec::new();
    let mut dy0_vec: Vec<f64> = Vec::new();

    for f in f_start..f_end {
        let base_t = f - 1;
        let target_t = if is_placebo {
            f - 1 - horizon
        } else {
            f - 1 + horizon
        };
        if require_consecutive {
            if idx.panel.periods[f] - idx.panel.periods[base_t] != 1 {
                continue;
            }
            let expected_diff = if is_placebo {
                -(horizon as i64)
            } else {
                horizon as i64
            };
            if idx.panel.periods[target_t] - idx.panel.periods[base_t] != expected_diff {
                continue;
            }
            if is_placebo
                && placebo_rule == DcdhPlaceboControlRule::StrictControlMatch
                && idx.panel.periods[f - 1 + horizon] - idx.panel.periods[base_t] != horizon as i64
            {
                continue;
            }
        }
        let ctrl_cutoff = if is_placebo && placebo_rule == DcdhPlaceboControlRule::PreSwitchControl
        {
            f - 1
        } else {
            f - 1 + horizon
        };

        // Reuse per-level scratch vectors across f iterations.
        for v in &mut sw_by_d {
            v.clear();
        }
        for v in &mut ct_by_d {
            v.clear();
        }

        for u in 0..idx.n_units {
            let Some(d0) = idx.d0_level[u] else {
                continue;
            };
            let Some(row_base) = idx.obs_at(u, base_t) else {
                continue;
            };
            let Some(row_target) = idx.obs_at(u, target_t) else {
                continue;
            };

            let weight_row = if is_placebo { row_base } else { row_target };
            let w = idx.eff_weight(weight_row, cluster_mult);
            if w == 0.0 {
                continue;
            }

            match idx.first_switch[u] {
                Some(fu) if fu == f => {
                    if is_placebo && placebo_rule == DcdhPlaceboControlRule::StrictControlMatch {
                        // Match DIDmultiplegtDYN: switcher must also be observed at forward horizon f-1+horizon.
                        if idx.obs_at(u, f - 1 + horizon).is_none() {
                            continue;
                        }
                    }
                    sw_by_d[d0].push((u, row_base, row_target, w));
                }
                None => {
                    ct_by_d[d0].push((u, row_base, row_target, w));
                }
                Some(fu) if fu > ctrl_cutoff => {
                    ct_by_d[d0].push((u, row_base, row_target, w));
                }
                Some(_) => {}
            }
        }

        for d in 0..n_lvl {
            if sw_by_d[d].is_empty() || ct_by_d[d].is_empty() {
                continue;
            }
            n0_vec.clear();
            dy0_vec.clear();
            n0_vec.reserve(ct_by_d[d].len());
            dy0_vec.reserve(ct_by_d[d].len());
            for &(_, row_base, row_target, w) in &ct_by_d[d] {
                let dy = idx.panel.outcome[row_target] - idx.panel.outcome[row_base];
                n0_vec.push(w);
                dy0_vec.push(w * dy);
            }
            let n0 = compensated_sum(&n0_vec);
            if n0 <= 0.0 {
                continue;
            }
            let mean_dy0 = compensated_sum(&dy0_vec) / n0;

            let mut n_s_signed = 0.0_f64;
            let mut n_s_signed_comp = 0.0_f64;
            for &(u, row_base, row_target, w) in &sw_by_d[d] {
                let s_i = idx.switch_sign[u];
                let dy = idx.panel.outcome[row_target] - idx.panel.outcome[row_base];
                let did_i = s_i * (dy - mean_dy0);

                switcher_terms.push(w * did_i);
                kahan_add(&mut n_ell, &mut n_ell_comp, w);
                kahan_add(&mut n_s_signed, &mut n_s_signed_comp, w * s_i);
                n_switchers += 1;
                if s_i > 0.0 {
                    n_joiners += 1;
                } else if s_i < 0.0 {
                    n_leavers += 1;
                }

                if !is_placebo {
                    let d0_val = idx.d0_value[u];
                    let inst_d = s_i * (idx.panel.treatment[row_target] - d0_val);
                    inst_dose_terms.push(w * inst_d);

                    let mut cum_d = 0.0_f64;
                    for m in 1..=horizon {
                        if let Some(row_m) = idx.obs_at(u, f - 1 + m) {
                            cum_d += s_i * (idx.panel.treatment[row_m] - d0_val);
                        }
                    }
                    cum_dose_terms.push(w * cum_d);
                }

                if compute_if {
                    let weight_row = if is_placebo { row_base } else { row_target };
                    sw_recs.push(SwitcherRecord {
                        did_i,
                        w,
                        cluster: idx.panel.cluster_idx[weight_row],
                    });
                }
            }

            let n_s_signed_tot = n_s_signed + n_s_signed_comp;
            if compute_if {
                for &(_, row_base, row_target, w) in &ct_by_d[d] {
                    let dy = idx.panel.outcome[row_target] - idx.panel.outcome[row_base];
                    let weight_row = if is_placebo { row_base } else { row_target };
                    ct_recs.push(ControlRecord {
                        dy,
                        w,
                        cluster: idx.panel.cluster_idx[weight_row],
                        mean_dy0,
                        n_s_signed: n_s_signed_tot,
                        n0,
                    });
                }
            }
        }
    }

    let n_ell = n_ell + n_ell_comp;
    if n_ell <= 0.0 || n_switchers == 0 {
        return None;
    }

    let estimate = compensated_sum(&switcher_terms) / n_ell;
    let mean_instantaneous_dose = if is_placebo {
        0.0
    } else {
        compensated_sum(&inst_dose_terms) / n_ell
    };
    let mean_cumulative_dose = if is_placebo {
        0.0
    } else {
        compensated_sum(&cum_dose_terms) / n_ell
    };

    let cluster_if = if compute_if {
        let mut psi_sum = vec![0.0_f64; idx.n_clusters];
        let mut psi_comp = vec![0.0_f64; idx.n_clusters];

        let mut add_if = |g: usize, val: f64| {
            let t = psi_sum[g] + val;
            if psi_sum[g].abs() >= val.abs() {
                psi_comp[g] += (psi_sum[g] - t) + val;
            } else {
                psi_comp[g] += (val - t) + psi_sum[g];
            }
            psi_sum[g] = t;
        };

        for rec in &sw_recs {
            let val = (rec.w / n_ell) * (rec.did_i - estimate);
            add_if(rec.cluster, val);
        }
        for rec in &ct_recs {
            let val = -(rec.w / n_ell) * (rec.n_s_signed / rec.n0) * (rec.dy - rec.mean_dy0);
            add_if(rec.cluster, val);
        }
        for g in 0..idx.n_clusters {
            psi_sum[g] += psi_comp[g];
        }
        Some(psi_sum)
    } else {
        None
    };

    Some(HorizonEval {
        estimate,
        mean_instantaneous_dose,
        mean_cumulative_dose,
        n_switchers,
        n_joiners,
        n_leavers,
        total_switcher_weight: n_ell,
        cluster_if,
    })
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = p.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn bootstrap_scalar_stats_slice(
    draws: &[f64],
    alpha: f64,
) -> (Option<f64>, Option<(f64, f64)>, usize) {
    let mut vals: Vec<f64> = draws.iter().copied().filter(|x| x.is_finite()).collect();
    let n = vals.len();
    if n < 2 {
        return (None, None, n);
    }
    let mean = compensated_sum(&vals) / (n as f64);
    let mut sq_sum = 0.0_f64;
    let mut sq_comp = 0.0_f64;
    for &x in &vals {
        let d = x - mean;
        kahan_add(&mut sq_sum, &mut sq_comp, d * d);
    }
    let var = ((sq_sum + sq_comp) / ((n - 1) as f64)).max(0.0);
    vals.sort_by(f64::total_cmp);
    let lo = percentile_sorted(&vals, 0.5 * alpha);
    let hi = percentile_sorted(&vals, 1.0 - 0.5 * alpha);
    (Some(var.sqrt()), Some((lo, hi)), n)
}

fn normal_ci_and_p(estimate: f64, se: f64, z_crit: f64) -> Result<(f64, f64, f64)> {
    let ci_lo = estimate - z_crit * se;
    let ci_hi = estimate + z_crit * se;
    let p_val = if se <= 0.0 || !se.is_finite() {
        if estimate == 0.0 {
            1.0
        } else {
            0.0
        }
    } else {
        (2.0 * normal_sf((estimate / se).abs())?).clamp(0.0, 1.0)
    };
    Ok((ci_lo, ci_hi, p_val))
}

/// Estimates de Chaisemartin & D'Haultfoeuille's $\text{DID}_M$, $\text{DID}_M^{\text{pl}}$,
/// dynamic $\text{DID}_\ell$, and multi-horizon placebos $\text{DID}_\ell^{\text{pl}}$ on `panel`.
pub fn estimate_dcdh(panel: &PanelData, config: &DcdhConfig) -> Result<DcdhResult> {
    panel.validate()?;

    if !config.alpha.is_finite() || config.alpha <= 0.0 || config.alpha >= 1.0 {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "alpha",
            reason: format!("alpha must be finite and in (0, 1), got {}", config.alpha),
        });
    }
    if !config.treatment_tol.is_finite() || config.treatment_tol < 0.0 {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "treatment_tol",
            reason: format!(
                "treatment_tol must be finite and >= 0, got {}",
                config.treatment_tol
            ),
        });
    }

    let need_analytical = matches!(
        config.inference,
        DcdhInference::AnalyticalInfluenceFunction | DcdhInference::Both
    );
    let need_bootstrap = matches!(
        config.inference,
        DcdhInference::ClusterBootstrap | DcdhInference::Both
    );

    if need_bootstrap && config.bootstrap_reps < 2 {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "bootstrap_reps",
            reason: format!(
                "bootstrap_reps must be >= 2 when bootstrap inference is enabled, got {}",
                config.bootstrap_reps
            ),
        });
    }

    let idx = IndexedPanel::build(panel, config.treatment_tol);
    if idx.n_clusters < 2 {
        return Err(DidimpError::InsufficientDegreesOfFreedom {
            required: "at least 2 clusters for dCDH inference".to_string(),
            actual: format!("{} cluster(s)", idx.n_clusters),
        });
    }

    // Point estimates and analytical IFs.
    let did_m_eval = eval_did_m(
        &idx,
        false,
        config.require_consecutive_periods,
        None,
        need_analytical,
    )
    .ok_or_else(|| DidimpError::NoValidSwitchers {
        estimator: "DID_M",
        detail: "no matched joiners or leavers with stable stayer controls".to_string(),
    })?;

    let did_m_pl_eval = if config.compute_did_m_placebo {
        eval_did_m(
            &idx,
            true,
            config.require_consecutive_periods,
            None,
            need_analytical,
        )
    } else {
        None
    };

    // Placebos ordered chronologically: l = L_pl down to 1 -> event_time = -1 - L_pl .. -2.
    let mut placebo_horizons: Vec<usize> = Vec::new();
    let mut placebo_evals: Vec<HorizonEval> = Vec::new();
    for l in (1..=config.n_placebo_horizons).rev() {
        if let Some(ev) = eval_did_horizon(
            &idx,
            l,
            true,
            config.placebo_control_rule,
            config.require_consecutive_periods,
            None,
            need_analytical,
        ) {
            placebo_horizons.push(l);
            placebo_evals.push(ev);
        }
    }

    // Dynamic horizons ordered chronologically: l = 1..=L_post -> event_time = 0..L_post-1.
    let mut dynamic_horizons: Vec<usize> = Vec::new();
    let mut dynamic_evals: Vec<HorizonEval> = Vec::new();
    for l in 1..=config.n_dynamic_horizons {
        if let Some(ev) = eval_did_horizon(
            &idx,
            l,
            false,
            config.placebo_control_rule,
            config.require_consecutive_periods,
            None,
            need_analytical,
        ) {
            dynamic_horizons.push(l);
            dynamic_evals.push(ev);
        }
    }

    let n_pl = placebo_horizons.len();
    let n_dyn = dynamic_horizons.len();
    let q_total = n_pl + n_dyn;

    // Analytical cluster-robust variance and joint covariance matrix.
    let c_cl = if config.small_cluster_adj {
        (idx.n_clusters as f64) / ((idx.n_clusters - 1) as f64)
    } else {
        1.0
    };

    let did_m_se_ana = did_m_eval.cluster_if.as_ref().map(|psi| {
        let sq: Vec<f64> = psi.iter().map(|&v| v * v).collect();
        (c_cl * compensated_sum(&sq)).max(0.0).sqrt()
    });
    let did_m_pl_se_ana = did_m_pl_eval.as_ref().and_then(|ev| {
        ev.cluster_if.as_ref().map(|psi| {
            let sq: Vec<f64> = psi.iter().map(|&v| v * v).collect();
            (c_cl * compensated_sum(&sq)).max(0.0).sqrt()
        })
    });

    let vcov_analytical = if need_analytical {
        let mut cov = Matrix::zeros(q_total, q_total);
        let mut ifs: Vec<&[f64]> = Vec::with_capacity(q_total);
        for ev in &placebo_evals {
            if let Some(ref psi) = ev.cluster_if {
                ifs.push(psi.as_slice());
            }
        }
        for ev in &dynamic_evals {
            if let Some(ref psi) = ev.cluster_if {
                ifs.push(psi.as_slice());
            }
        }
        if ifs.len() == q_total {
            for i in 0..q_total {
                for j in i..q_total {
                    let val = c_cl * compensated_dot(ifs[i], ifs[j]);
                    let final_val = if i == j { val.max(0.0) } else { val };
                    cov.set(i, j, final_val)?;
                    cov.set(j, i, final_val)?;
                }
            }
        }
        Some(cov)
    } else {
        None
    };

    // Deterministic multi-core cluster pairs bootstrap via std::thread::scope with
    // precomputed contiguous transition/horizon tables and zero inner-loop allocations.
    let mut threads_used = 1usize;
    let b_reps = if need_bootstrap {
        config.bootstrap_reps
    } else {
        0
    };
    let mut boot_did_m: Vec<f64> = if need_bootstrap {
        vec![f64::NAN; b_reps]
    } else {
        Vec::new()
    };
    let mut boot_did_m_pl: Vec<f64> = if need_bootstrap && did_m_pl_eval.is_some() {
        vec![f64::NAN; b_reps]
    } else {
        Vec::new()
    };
    // Flat column-major [q * b_reps + draw] for contiguous covariance and percentile passes.
    let mut boot_joint: Vec<f64> = if need_bootstrap {
        vec![f64::NAN; q_total * b_reps]
    } else {
        Vec::new()
    };

    if need_bootstrap {
        threads_used = resolve_threads(config.n_threads).min(b_reps).max(1);

        let prep_did_m = PreparedDidM::build(&idx, false, config.require_consecutive_periods);
        let prep_did_m_pl = if did_m_pl_eval.is_some() {
            Some(PreparedDidM::build(
                &idx,
                true,
                config.require_consecutive_periods,
            ))
        } else {
            None
        };
        let mut prep_horizons: Vec<PreparedHorizon> = Vec::with_capacity(q_total);
        for &l in &placebo_horizons {
            prep_horizons.push(PreparedHorizon::build(
                &idx,
                l,
                true,
                config.placebo_control_rule,
                config.require_consecutive_periods,
            ));
        }
        for &l in &dynamic_horizons {
            prep_horizons.push(PreparedHorizon::build(
                &idx,
                l,
                false,
                config.placebo_control_rule,
                config.require_consecutive_periods,
            ));
        }

        let chunk_size = b_reps.div_ceil(threads_used);
        let n_clusters = idx.n_clusters;
        let n_levels = idx.n_levels;
        let seed = config.bootstrap_seed;
        let prep_dm_ref = &prep_did_m;
        let prep_dm_pl_ref = prep_did_m_pl.as_ref();
        let prep_h_ref = &prep_horizons;

        struct ChunkResult {
            start: usize,
            len: usize,
            did_m: Vec<f64>,
            did_m_pl: Vec<f64>,
            joint_flat: Vec<f64>, // [local_draw * q_total + q]
        }

        let chunk_results: Vec<ChunkResult> = thread::scope(|scope| -> Result<Vec<ChunkResult>> {
            let mut handles = Vec::with_capacity(threads_used);
            for t_i in 0..threads_used {
                let start = t_i * chunk_size;
                if start >= b_reps {
                    break;
                }
                let end = (start + chunk_size).min(b_reps);
                let handle = scope.spawn(move || {
                    let len = end - start;
                    let mut c_did_m = vec![f64::NAN; len];
                    let mut c_did_m_pl = if prep_dm_pl_ref.is_some() {
                        vec![f64::NAN; len]
                    } else {
                        Vec::new()
                    };
                    let mut c_joint = vec![f64::NAN; len * q_total];
                    let mut mult = vec![0u32; n_clusters];
                    let mut ws = DidMWorkspace::new(n_levels);

                    for local in 0..len {
                        let draw = start + local;
                        let mut rng = derive_draw_rng(seed, draw as u64);
                        mult.fill(0);
                        for _ in 0..n_clusters {
                            let g = rng.gen_range_usize(n_clusters);
                            mult[g] += 1;
                        }

                        c_did_m[local] = prep_dm_ref.eval_bootstrap(&mult, &mut ws);
                        if let Some(pl) = prep_dm_pl_ref {
                            c_did_m_pl[local] = pl.eval_bootstrap(&mult, &mut ws);
                        }
                        let row_off = local * q_total;
                        for (q, ph) in prep_h_ref.iter().enumerate() {
                            c_joint[row_off + q] = ph.eval_bootstrap(&mult);
                        }
                    }

                    ChunkResult {
                        start,
                        len,
                        did_m: c_did_m,
                        did_m_pl: c_did_m_pl,
                        joint_flat: c_joint,
                    }
                });
                handles.push(handle);
            }

            let mut collected = Vec::with_capacity(handles.len());
            for h in handles {
                let res = h.join().map_err(|_| DidimpError::InvalidConfiguration {
                    parameter: "n_threads",
                    reason: "cluster bootstrap worker thread panicked unexpectedly".to_string(),
                })?;
                collected.push(res);
            }
            Ok(collected)
        })?;

        for ch in chunk_results {
            boot_did_m[ch.start..ch.start + ch.len].copy_from_slice(&ch.did_m);
            if !ch.did_m_pl.is_empty() {
                boot_did_m_pl[ch.start..ch.start + ch.len].copy_from_slice(&ch.did_m_pl);
            }
            for local in 0..ch.len {
                let draw = ch.start + local;
                let row_off = local * q_total;
                for q in 0..q_total {
                    boot_joint[q * b_reps + draw] = ch.joint_flat[row_off + q];
                }
            }
        }
    }

    // Assemble joint bootstrap covariance matrix from flat contiguous slices (zero inner Vec alloc).
    let vcov_bootstrap = if need_bootstrap {
        let mut cov = Matrix::zeros(q_total, q_total);
        for i in 0..q_total {
            let si = &boot_joint[i * b_reps..(i + 1) * b_reps];
            for j in i..q_total {
                let sj = &boot_joint[j * b_reps..(j + 1) * b_reps];
                let mut cnt = 0usize;
                let mut sx = 0.0_f64;
                let mut sx_c = 0.0_f64;
                let mut sy = 0.0_f64;
                let mut sy_c = 0.0_f64;
                for (&va, &vb) in si.iter().zip(sj.iter()) {
                    if va.is_finite() && vb.is_finite() {
                        cnt += 1;
                        kahan_add(&mut sx, &mut sx_c, va);
                        kahan_add(&mut sy, &mut sy_c, vb);
                    }
                }
                let val = if cnt >= 2 {
                    let mx = (sx + sx_c) / (cnt as f64);
                    let my = (sy + sy_c) / (cnt as f64);
                    let mut p_sum = 0.0_f64;
                    let mut p_comp = 0.0_f64;
                    for (&va, &vb) in si.iter().zip(sj.iter()) {
                        if va.is_finite() && vb.is_finite() {
                            kahan_add(&mut p_sum, &mut p_comp, (va - mx) * (vb - my));
                        }
                    }
                    let raw = (p_sum + p_comp) / ((cnt - 1) as f64);
                    if i == j {
                        raw.max(0.0)
                    } else {
                        raw
                    }
                } else {
                    0.0
                };
                cov.set(i, j, val)?;
                cov.set(j, i, val)?;
            }
        }
        Some(cov)
    } else {
        None
    };

    let z_crit = normal_quantile(1.0 - 0.5 * config.alpha)?;

    // Assemble DcdhStaticEstimate for DID_M.
    let (did_m_se_boot, did_m_pct_ci, did_m_valid_draws) = if need_bootstrap {
        bootstrap_scalar_stats_slice(&boot_did_m, config.alpha)
    } else {
        (None, None, 0)
    };
    let did_m_primary_se = match config.inference {
        DcdhInference::AnalyticalInfluenceFunction => did_m_se_ana.unwrap_or(0.0),
        DcdhInference::ClusterBootstrap | DcdhInference::Both => {
            did_m_se_boot.or(did_m_se_ana).unwrap_or(0.0)
        }
    };
    let (dm_ci_lo, dm_ci_hi, dm_p) =
        normal_ci_and_p(did_m_eval.estimate, did_m_primary_se, z_crit)?;
    let did_m = DcdhStaticEstimate {
        estimate: did_m_eval.estimate,
        se_analytical: did_m_se_ana,
        se_bootstrap: did_m_se_boot,
        joiners_estimate: did_m_eval.joiners_estimate,
        leavers_estimate: did_m_eval.leavers_estimate,
        ci_lower: dm_ci_lo,
        ci_upper: dm_ci_hi,
        p_value: dm_p,
        bootstrap_percentile_ci: did_m_pct_ci,
        total_switcher_weight: did_m_eval.total_switcher_weight,
        joiner_weight: did_m_eval.joiner_weight,
        leaver_weight: did_m_eval.leaver_weight,
        n_switchers: did_m_eval.n_switchers,
        n_stayers: did_m_eval.n_stayers,
        n_valid_bootstrap_draws: did_m_valid_draws,
    };

    // Assemble DID_M placebo.
    let did_m_placebo = match did_m_pl_eval {
        None => None,
        Some(ev) => {
            let (se_b, pct_ci, n_valid) = if need_bootstrap {
                bootstrap_scalar_stats_slice(&boot_did_m_pl, config.alpha)
            } else {
                (None, None, 0)
            };
            let primary_se = match config.inference {
                DcdhInference::AnalyticalInfluenceFunction => did_m_pl_se_ana.unwrap_or(0.0),
                DcdhInference::ClusterBootstrap | DcdhInference::Both => {
                    se_b.or(did_m_pl_se_ana).unwrap_or(0.0)
                }
            };
            let (ci_lo, ci_hi, p_val) = normal_ci_and_p(ev.estimate, primary_se, z_crit)?;
            Some(DcdhStaticEstimate {
                estimate: ev.estimate,
                se_analytical: did_m_pl_se_ana,
                se_bootstrap: se_b,
                joiners_estimate: ev.joiners_estimate,
                leavers_estimate: ev.leavers_estimate,
                ci_lower: ci_lo,
                ci_upper: ci_hi,
                p_value: p_val,
                bootstrap_percentile_ci: pct_ci,
                total_switcher_weight: ev.total_switcher_weight,
                joiner_weight: ev.joiner_weight,
                leaver_weight: ev.leaver_weight,
                n_switchers: ev.n_switchers,
                n_stayers: ev.n_stayers,
                n_valid_bootstrap_draws: n_valid,
            })
        }
    };

    // Assemble dynamic placebos.
    let mut placebos = Vec::with_capacity(n_pl);
    for (i, (&l, ev)) in placebo_horizons
        .iter()
        .zip(placebo_evals.iter())
        .enumerate()
    {
        let se_ana = vcov_analytical
            .as_ref()
            .map(|m| m.get(i, i).unwrap_or(0.0).max(0.0).sqrt());
        let (se_boot, pct_ci, n_valid) = if need_bootstrap {
            bootstrap_scalar_stats_slice(&boot_joint[i * b_reps..(i + 1) * b_reps], config.alpha)
        } else {
            (None, None, 0)
        };
        let primary_se = match config.inference {
            DcdhInference::AnalyticalInfluenceFunction => se_ana.unwrap_or(0.0),
            DcdhInference::ClusterBootstrap | DcdhInference::Both => {
                se_boot.or(se_ana).unwrap_or(0.0)
            }
        };
        let (ci_lo, ci_hi, p_val) = normal_ci_and_p(ev.estimate, primary_se, z_crit)?;
        placebos.push(DcdhHorizonEstimate {
            horizon: l,
            event_time: -1 - (l as i64),
            is_placebo: true,
            estimate: ev.estimate,
            normalized_estimate: None,
            mean_instantaneous_dose: 0.0,
            mean_cumulative_dose: 0.0,
            se_analytical: se_ana,
            se_bootstrap: se_boot,
            ci_lower: ci_lo,
            ci_upper: ci_hi,
            p_value: p_val,
            bootstrap_percentile_ci: pct_ci,
            n_switchers: ev.n_switchers,
            n_joiners: ev.n_joiners,
            n_leavers: ev.n_leavers,
            total_switcher_weight: ev.total_switcher_weight,
            n_valid_bootstrap_draws: n_valid,
        });
    }

    // Assemble dynamic post-switch horizons.
    let mut dynamic = Vec::with_capacity(n_dyn);
    for (j, (&l, ev)) in dynamic_horizons
        .iter()
        .zip(dynamic_evals.iter())
        .enumerate()
    {
        let q_idx = n_pl + j;
        let se_ana = vcov_analytical
            .as_ref()
            .map(|m| m.get(q_idx, q_idx).unwrap_or(0.0).max(0.0).sqrt());
        let (se_boot, pct_ci, n_valid) = if need_bootstrap {
            bootstrap_scalar_stats_slice(
                &boot_joint[q_idx * b_reps..(q_idx + 1) * b_reps],
                config.alpha,
            )
        } else {
            (None, None, 0)
        };
        let primary_se = match config.inference {
            DcdhInference::AnalyticalInfluenceFunction => se_ana.unwrap_or(0.0),
            DcdhInference::ClusterBootstrap | DcdhInference::Both => {
                se_boot.or(se_ana).unwrap_or(0.0)
            }
        };
        let (ci_lo, ci_hi, p_val) = normal_ci_and_p(ev.estimate, primary_se, z_crit)?;
        let normalized_estimate = if ev.mean_cumulative_dose.abs() > 1e-12 {
            Some(ev.estimate / ev.mean_cumulative_dose)
        } else {
            None
        };
        dynamic.push(DcdhHorizonEstimate {
            horizon: l,
            event_time: (l as i64) - 1,
            is_placebo: false,
            estimate: ev.estimate,
            normalized_estimate,
            mean_instantaneous_dose: ev.mean_instantaneous_dose,
            mean_cumulative_dose: ev.mean_cumulative_dose,
            se_analytical: se_ana,
            se_bootstrap: se_boot,
            ci_lower: ci_lo,
            ci_upper: ci_hi,
            p_value: p_val,
            bootstrap_percentile_ci: pct_ci,
            n_switchers: ev.n_switchers,
            n_joiners: ev.n_joiners,
            n_leavers: ev.n_leavers,
            total_switcher_weight: ev.total_switcher_weight,
            n_valid_bootstrap_draws: n_valid,
        });
    }

    // Joint Wald test for H0: all dynamic placebos == 0.
    let joint_placebo_test = if n_pl >= 1 {
        let primary_cov = match config.inference {
            DcdhInference::AnalyticalInfluenceFunction => vcov_analytical.as_ref(),
            DcdhInference::ClusterBootstrap => vcov_bootstrap.as_ref(),
            DcdhInference::Both => vcov_bootstrap.as_ref().or(vcov_analytical.as_ref()),
        };
        primary_cov.and_then(|full_cov| {
            let mut sub = Matrix::zeros(n_pl, n_pl);
            for r in 0..n_pl {
                for c in 0..n_pl {
                    let _ = sub.set(r, c, full_cov.get(r, c).unwrap_or(0.0));
                }
            }
            let chol = CholeskyDecomposition::factorize(&sub).ok()?;
            let b_pl: Vec<f64> = placebos.iter().map(|p| p.estimate).collect();
            let sol = chol.solve(&b_pl).ok()?;
            let stat = compensated_dot(&b_pl, &sol).max(0.0);
            let p_val = chi_square_sf(stat, n_pl).ok()?;
            Some(JointWaldTest {
                statistic: stat,
                df: n_pl,
                p_value: p_val,
            })
        })
    } else {
        None
    };

    let diagnostics = DcdhDiagnostics {
        n_obs: panel.outcome.len(),
        n_units: idx.n_units,
        n_periods: idx.n_periods,
        n_clusters: idx.n_clusters,
        n_treatment_levels: idx.n_levels,
        n_never_switchers: idx.n_never_switchers,
        n_first_switch_joiners: idx.n_first_switch_joiners,
        n_first_switch_leavers: idx.n_first_switch_leavers,
        n_multi_switch_units: idx.n_multi_switch_units,
        bootstrap_reps: if need_bootstrap {
            config.bootstrap_reps
        } else {
            0
        },
        threads_used: if need_bootstrap { threads_used } else { 0 },
    };

    Ok(DcdhResult {
        did_m,
        did_m_placebo,
        placebos,
        dynamic,
        vcov_analytical,
        vcov_bootstrap,
        joint_placebo_test,
        diagnostics,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::panel::PanelObservation;
    use crate::rng::Xoshiro256StarStar;

    fn build_switching_panel(noise_sd: f64, seed: u64) -> Result<PanelData> {
        // Non-staggered binary panel (T = 8, t = 0..=7):
        // - 20 never-treated stayers (D = 0 always)
        // - 15 always-treated stayers (D = 1 always)
        // - 15 joiners switching 0 -> 1 at t = 4 and staying 1 (tau = 3.0)
        // - 10 oscillating joiners switching 0 -> 1 at t = 4, reverting 1 -> 0 at t = 6 (tau = 3.0 when D=1)
        // - 15 leavers starting at D = 1, switching 1 -> 0 at t = 5 (tau = 5.0 when D=1, so effect of switching off is -5.0; negated sign gives +5.0)
        let mut rng = Xoshiro256StarStar::seed_from_u64(seed);
        let mut obs = Vec::new();
        let mut uid = 0usize;

        let mut push_units = |n: usize, path: [f64; 8], tau_on: f64| {
            for _ in 0..n {
                let uname = format!("u{uid:03}");
                let alpha = rng.next_standard_normal();
                let u_sh = rng.next_standard_normal();
                for (t_idx, &d) in path.iter().enumerate() {
                    let t = t_idx as i64;
                    let lam = 0.6 * (t as f64) + 0.05 * ((t * t) as f64);
                    let eps = noise_sd * (0.3 * u_sh + rng.next_standard_normal());
                    let y = alpha + lam + tau_on * d + eps;
                    obs.push(PanelObservation {
                        unit_id: uname.clone(),
                        time: t,
                        outcome: y,
                        treatment: d,
                        weight: 1.0,
                        cluster_id: Some(uname.clone()),
                        cohort: None,
                        covariates: Vec::new(),
                    });
                }
                uid += 1;
            }
        };

        push_units(20, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 0.0);
        push_units(15, [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], 5.0);
        push_units(15, [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], 3.0);
        push_units(10, [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0], 3.0);
        push_units(15, [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0], 5.0);

        PanelData::from_observations(obs, Vec::new())
    }

    #[test]
    fn test_dcdh_exact_noiseless_joiners_leavers_reversals() -> Result<()> {
        let panel = build_switching_panel(0.0, 77)?;
        let cfg = DcdhConfig {
            n_dynamic_horizons: 3,
            n_placebo_horizons: 2,
            compute_did_m_placebo: true,
            inference: DcdhInference::AnalyticalInfluenceFunction,
            ..DcdhConfig::default()
        };
        let res = estimate_dcdh(&panel, &cfg)?;

        assert_eq!(res.diagnostics.n_never_switchers, 35);
        assert_eq!(res.diagnostics.n_first_switch_joiners, 25);
        assert_eq!(res.diagnostics.n_first_switch_leavers, 15);
        assert_eq!(res.diagnostics.n_multi_switch_units, 10);

        // DID_M exact accounting:
        // - t=4: 25 joiners (0->1) with effect 3.0
        // - t=5: 15 leavers (1->0) with effect 5.0
        // - t=6: 10 reversing leavers (1->0) with effect 3.0
        // Total joiners = 25 (avg 3.0)
        // Total leavers = 25 (15*5.0 + 10*3.0) / 25 = 105/25 = 4.2
        // Combined DID_M = (25*3.0 + 15*5.0 + 10*3.0) / 50 = 180/50 = 3.6
        assert!((res.did_m.estimate - 3.6).abs() < 1e-12);
        assert!((res.did_m.joiners_estimate.unwrap_or(0.0) - 3.0).abs() < 1e-12);
        assert!((res.did_m.leavers_estimate.unwrap_or(0.0) - 4.2).abs() < 1e-12);

        // DID_M placebo must be identically 0.0 under parallel trends.
        let dm_pl = res.did_m_placebo.as_ref().ok_or(DidimpError::EmptyInput {
            context: "did_m_placebo",
        })?;
        assert!(dm_pl.estimate.abs() < 1e-12);

        // Dynamic horizons:
        // l=1 (k=0): 25 joiners (t=4, effect 3.0) + 15 leavers (t=5, effect 5.0) => (75+75)/40 = 3.75
        // l=2 (k=1): 25 joiners (t=5, still D=1, effect 3.0) + 15 leavers (t=6, D=0, effect 5.0) => 3.75
        // l=3 (k=2): 15 persistent joiners (t=6, D=1, effect 3.0) + 10 reverted joiners (t=6, D=0, effect 0.0)
        //            + 15 leavers (t=7, D=0, effect 5.0) => (45 + 0 + 75)/40 = 3.0
        assert_eq!(res.dynamic.len(), 3);
        assert!((res.dynamic[0].estimate - 3.75).abs() < 1e-12);
        assert!((res.dynamic[1].estimate - 3.75).abs() < 1e-12);
        assert!((res.dynamic[2].estimate - 3.0).abs() < 1e-12);
        // Mean instantaneous dose at l=3: (15*1 + 10*0 + 15*1)/40 = 30/40 = 0.75
        assert!((res.dynamic[2].mean_instantaneous_dose - 0.75).abs() < 1e-12);

        // Dynamic placebos must all be 0.0 and ordered chronologically (-3, -2).
        assert_eq!(res.placebos.len(), 2);
        assert_eq!(res.placebos[0].event_time, -3);
        assert_eq!(res.placebos[1].event_time, -2);
        for p in &res.placebos {
            assert!(p.estimate.abs() < 1e-12);
        }
        Ok(())
    }

    #[test]
    fn test_dcdh_discrete_multivalued_dosage() -> Result<()> {
        // Multi-valued treatment D in {0, 1, 2}, linear effect 4.0 * D:
        // Unit switches 0 -> 2 (delta D = 2, delta Y = 8), so DID_M = 8 / 2 = 4.0.
        let mut obs = Vec::new();
        for u in 0..10 {
            let uname = format!("s{u}");
            for (t, d) in [(0, 0.0), (1, 0.0), (2, if u < 4 { 2.0 } else { 0.0 })] {
                obs.push(PanelObservation {
                    unit_id: uname.clone(),
                    time: t,
                    outcome: 1.5 * (t as f64) + 4.0 * d,
                    treatment: d,
                    weight: 1.0,
                    cluster_id: Some(uname.clone()),
                    cohort: None,
                    covariates: Vec::new(),
                });
            }
        }
        let panel = PanelData::from_observations(obs, Vec::new())?;
        let cfg = DcdhConfig {
            n_dynamic_horizons: 1,
            n_placebo_horizons: 1,
            compute_did_m_placebo: true,
            inference: DcdhInference::AnalyticalInfluenceFunction,
            ..DcdhConfig::default()
        };
        let res = estimate_dcdh(&panel, &cfg)?;
        assert_eq!(res.diagnostics.n_treatment_levels, 2);
        assert!((res.did_m.estimate - 4.0).abs() < 1e-12);
        // Dynamic DID_1 is reduced-form (8.0) and normalized by mean_cumulative_dose (2.0) -> 4.0!
        assert!((res.dynamic[0].estimate - 8.0).abs() < 1e-12);
        assert!((res.dynamic[0].mean_cumulative_dose - 2.0).abs() < 1e-12);
        assert!((res.dynamic[0].normalized_estimate.unwrap_or(0.0) - 4.0).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn test_dcdh_bootstrap_multicore_determinism_and_if_agreement() -> Result<()> {
        let panel = build_switching_panel(1.2, 999)?;
        let cfg_1t = DcdhConfig {
            n_dynamic_horizons: 3,
            n_placebo_horizons: 2,
            compute_did_m_placebo: true,
            inference: DcdhInference::Both,
            bootstrap_reps: 200,
            bootstrap_seed: 2024,
            n_threads: 1,
            ..DcdhConfig::default()
        };
        let cfg_4t = DcdhConfig {
            n_threads: 4,
            ..cfg_1t.clone()
        };

        let r1 = estimate_dcdh(&panel, &cfg_1t)?;
        let r4 = estimate_dcdh(&panel, &cfg_4t)?;

        // Exact bit-for-bit reproducibility between 1 thread and 4 threads.
        assert_eq!(r1.did_m.se_bootstrap, r4.did_m.se_bootstrap);
        assert_eq!(
            r1.did_m.bootstrap_percentile_ci,
            r4.did_m.bootstrap_percentile_ci
        );
        assert_eq!(r1.vcov_bootstrap, r4.vcov_bootstrap);

        // Analytical IF SE and bootstrap SE should agree closely (within 25% for G=75, B=200).
        let se_ana = r1.did_m.se_analytical.unwrap_or(0.0);
        let se_boot = r1.did_m.se_bootstrap.unwrap_or(0.0);
        assert!(se_ana > 0.0 && se_boot > 0.0);
        assert!(
            ((se_ana - se_boot) / se_ana).abs() < 0.25,
            "se_ana={se_ana} vs se_boot={se_boot}"
        );

        // Joint placebo Wald test must be well-formed with p in [0, 1].
        let wald = r1
            .joint_placebo_test
            .as_ref()
            .ok_or(DidimpError::EmptyInput {
                context: "joint_placebo_test",
            })?;
        assert_eq!(wald.df, 2);
        assert!(wald.statistic >= 0.0 && wald.p_value >= 0.0 && wald.p_value <= 1.0);
        Ok(())
    }

    #[test]
    fn test_dcdh_unbalanced_weighted_infinitesimal_jackknife_exact_if() -> Result<()> {
        // Unbalanced, weighted, non-staggered panel with multi-unit clusters (G = 12 clusters, 24 units)
        // containing joiners (0->1), leavers (1->0), oscillating units, and discrete dosage (0->2).
        // Verify EVERY analytical IF SE (DID_M, DID_M^pl, DID_l, DID_l^pl) matches the exact
        // infinitesimal jackknife (central finite-difference derivative w.r.t. cluster weights) to 1e-9!
        let mut rng = Xoshiro256StarStar::seed_from_u64(271828);
        let paths: [[f64; 7]; 6] = [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], // never-switcher at 0
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], // never-switcher at 1
            [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], // joiner at t=3
            [0.0, 0.0, 0.0, 2.0, 2.0, 0.0, 0.0], // dosage-2 joiner at t=3, reverts at t=5
            [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0], // leaver at t=4
            [1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0], // leaver at t=3, reverts at t=4
        ];

        let mut base_obs = Vec::new();
        for u in 0..24usize {
            let uname = format!("u{u:02}");
            let cname = format!("c{:02}", u / 2);
            let path = paths[u % 6];
            let alpha = rng.next_standard_normal();
            for (t_idx, &d) in path.iter().enumerate() {
                // Drop a couple of non-critical obs for unbalancedness.
                if (u == 2 && t_idx == 6) || (u == 9 && t_idx == 0) {
                    continue;
                }
                let w = 0.6 + 0.9 * (((u * 5 + t_idx * 7) % 13) as f64) / 12.0;
                let y = alpha + 0.4 * (t_idx as f64) + 2.2 * d + 0.8 * rng.next_standard_normal();
                base_obs.push(PanelObservation {
                    unit_id: uname.clone(),
                    time: t_idx as i64,
                    outcome: y,
                    treatment: d,
                    weight: w,
                    cluster_id: Some(cname.clone()),
                    cohort: None,
                    covariates: Vec::new(),
                });
            }
        }

        let panel = PanelData::from_observations(base_obs.clone(), Vec::new())?;
        let cfg = DcdhConfig {
            n_dynamic_horizons: 2,
            n_placebo_horizons: 2,
            compute_did_m_placebo: true,
            inference: DcdhInference::AnalyticalInfluenceFunction,
            small_cluster_adj: false,
            ..DcdhConfig::default()
        };
        let res = estimate_dcdh(&panel, &cfg)?;

        let eps = 1e-6_f64;
        let n_cl = panel.cluster_labels.len();
        let n_pl = res.placebos.len();
        let n_dyn = res.dynamic.len();
        assert_eq!(n_pl, 2);
        assert_eq!(n_dyn, 2);

        let mut ij_dm = 0.0_f64;
        let mut ij_dm_pl = 0.0_f64;
        let mut ij_pl = vec![0.0_f64; n_pl];
        let mut ij_dyn = vec![0.0_f64; n_dyn];

        for g in 0..n_cl {
            let target_c = format!("c{g:02}");
            let eval_factor = |factor: f64| -> Result<(f64, f64, Vec<f64>, Vec<f64>)> {
                let mut pert = base_obs.clone();
                for o in &mut pert {
                    if o.cluster_id.as_deref() == Some(target_c.as_str()) {
                        o.weight *= factor;
                    }
                }
                let p = PanelData::from_observations(pert, Vec::new())?;
                let r = estimate_dcdh(&p, &cfg)?;
                Ok((
                    r.did_m.estimate,
                    r.did_m_placebo.as_ref().map_or(0.0, |x| x.estimate),
                    r.placebos.iter().map(|x| x.estimate).collect(),
                    r.dynamic.iter().map(|x| x.estimate).collect(),
                ))
            };
            let (dm_p, dmp_p, pl_p, dyn_p) = eval_factor(1.0 + eps)?;
            let (dm_m, dmp_m, pl_m, dyn_m) = eval_factor(1.0 - eps)?;

            let g_dm = (dm_p - dm_m) / (2.0 * eps);
            let g_dmp = (dmp_p - dmp_m) / (2.0 * eps);
            ij_dm += g_dm * g_dm;
            ij_dm_pl += g_dmp * g_dmp;
            for i in 0..n_pl {
                let v = (pl_p[i] - pl_m[i]) / (2.0 * eps);
                ij_pl[i] += v * v;
            }
            for j in 0..n_dyn {
                let v = (dyn_p[j] - dyn_m[j]) / (2.0 * eps);
                ij_dyn[j] += v * v;
            }
        }

        let se_dm = res.did_m.se_analytical.unwrap_or(0.0);
        assert!(
            (se_dm - ij_dm.sqrt()).abs() < 1e-9,
            "DID_M IF={} vs IJ={}",
            se_dm,
            ij_dm.sqrt()
        );
        let se_dmp = res
            .did_m_placebo
            .as_ref()
            .and_then(|x| x.se_analytical)
            .unwrap_or(0.0);
        assert!(
            (se_dmp - ij_dm_pl.sqrt()).abs() < 1e-9,
            "DID_M^pl IF={} vs IJ={}",
            se_dmp,
            ij_dm_pl.sqrt()
        );
        for i in 0..n_pl {
            let se_i = res.placebos[i].se_analytical.unwrap_or(0.0);
            assert!(
                (se_i - ij_pl[i].sqrt()).abs() < 1e-9,
                "placebo[{}] IF={} vs IJ={}",
                i,
                se_i,
                ij_pl[i].sqrt()
            );
        }
        for j in 0..n_dyn {
            let se_j = res.dynamic[j].se_analytical.unwrap_or(0.0);
            assert!(
                (se_j - ij_dyn[j].sqrt()).abs() < 1e-9,
                "dynamic[{}] IF={} vs IJ={}",
                j,
                se_j,
                ij_dyn[j].sqrt()
            );
        }
        Ok(())
    }
}
