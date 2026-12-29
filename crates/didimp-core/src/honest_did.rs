//! Rambachan & Roth (2023, *Review of Economic Studies*) HonestDiD sensitivity
//! analysis for parallel-trends violations.
//!
//! Computes exact identified sets $\mathcal{S}(\hat{\beta}, \Delta)$, fixed-length
//! confidence intervals (FLCI) for $\Delta^{\text{SD}}(M)$, Conditional and Hybrid
//! Andrews–Roth–Pakes (ARP) confidence sets for arbitrary polyhedra and unions of
//! polyhedra ($\Delta^{\text{RM}}(\bar{M})$, $\Delta^{\text{SDRM}}(\bar{M})$, and
//! shape-restricted variants), and breakdown values $M^* / \bar{M}^*$ using the
//! pure-Rust Two-Phase Simplex LP solver in [`crate::lp`].

use std::thread;

use crate::dcdh::DcdhResult;
use crate::error::{DidimpError, Result};
use crate::linalg::{
    compensated_dot, compensated_sum, dot4_unrolled, folded_normal_quantile,
    jacobi_eigen_symmetric, normal_pdf, normal_quantile, resolve_threads, truncated_normal_cdf,
    LuDecomposition, LuWorkspace, Matrix,
};
use crate::lp::{
    solve_lp, LpConstraintSense, LpOptions, LpProblem, LpStatus, PreparedNonNegEqLp,
    SimplexWorkspace, VarBound,
};
use crate::rng::derive_draw_rng;
use crate::sun_abraham::SunAbrahamResult;

/// Event-study point estimates $\hat{\beta} = (\hat{\beta}_{\text{pre}}^\top, \hat{\beta}_{\text{post}}^\top)^\top$
/// and covariance matrix $\widehat{\Sigma}$ supplied to HonestDiD.
///
/// Follows Rambachan & Roth (2023) ordering:
/// - `beta[0..n_pre]` are chronologically ordered pre-treatment coefficients
///   corresponding to $t = -\underline{T}, \dots, -1$ immediately before the omitted baseline $\delta_0 \equiv 0$.
/// - `beta[n_pre..n_pre + n_post]` are chronologically ordered post-treatment coefficients
///   corresponding to $t = 1, \dots, \bar{T}$ immediately after the omitted baseline $\delta_0 \equiv 0$.
#[derive(Debug, Clone, PartialEq)]
pub struct EventStudyInput {
    /// Stacked event-study coefficient vector $\hat{\beta} \in \mathbb{R}^{\underline{T} + \bar{T}}$.
    pub beta: Vec<f64>,
    /// Symmetric positive-semidefinite covariance matrix $\widehat{\Sigma} \in \mathbb{R}^{(\underline{T}+\bar{T}) \times (\underline{T}+\bar{T})}$.
    pub vcov: Matrix,
    /// Number of pre-treatment periods $\underline{T} \ge 1$.
    pub n_pre: usize,
    /// Number of post-treatment periods $\bar{T} \ge 1$.
    pub n_post: usize,
    /// Optional event-time labels for reporting (length $\underline{T} + \bar{T}$).
    pub event_times: Vec<i64>,
}

impl EventStudyInput {
    /// Validates dimensions, finiteness, symmetry, and positive-semidefiniteness of `beta` and `vcov`.
    pub fn validate(&self) -> Result<()> {
        if self.n_pre == 0 || self.n_post == 0 {
            return Err(DidimpError::InvalidConfiguration {
                parameter: "n_pre/n_post",
                reason: format!(
                    "HonestDiD requires n_pre >= 1 and n_post >= 1, got ({}, {})",
                    self.n_pre, self.n_post
                ),
            });
        }
        let total = self.n_pre + self.n_post;
        if self.beta.len() != total {
            return Err(DidimpError::DimensionMismatch {
                expected: format!("beta length == {total} (n_pre + n_post)"),
                actual: format!("{}", self.beta.len()),
            });
        }
        if self.vcov.nrows() != total || self.vcov.ncols() != total {
            return Err(DidimpError::DimensionMismatch {
                expected: format!("vcov shape == {total}x{total}"),
                actual: format!("{}x{}", self.vcov.nrows(), self.vcov.ncols()),
            });
        }
        if !self.event_times.is_empty() && self.event_times.len() != total {
            return Err(DidimpError::DimensionMismatch {
                expected: format!("event_times length == {total} (or empty)"),
                actual: format!("{}", self.event_times.len()),
            });
        }
        if self.beta.iter().any(|v| !v.is_finite()) {
            return Err(DidimpError::NonFiniteValue {
                context: "EventStudyInput::beta".to_string(),
            });
        }
        if self.vcov.as_slice().iter().any(|v| !v.is_finite()) {
            return Err(DidimpError::NonFiniteValue {
                context: "EventStudyInput::vcov".to_string(),
            });
        }

        let mut max_abs = 0.0_f64;
        for &v in self.vcov.as_slice() {
            if v.abs() > max_abs {
                max_abs = v.abs();
            }
        }
        let sym_tol = if max_abs > 0.0 { 1e-8 * max_abs } else { 0.0 };
        let neg_diag_tol = 1e-10 * max_abs;
        for i in 0..total {
            let v_ii = self.vcov.get(i, i).unwrap_or(0.0);
            if v_ii < -neg_diag_tol {
                return Err(DidimpError::NotPositiveDefinite {
                    context: "EventStudyInput::vcov",
                    detail: format!("negative diagonal at ({i}, {i}): {v_ii:.3e}"),
                });
            }
            for j in (i + 1)..total {
                let v_ij = self.vcov.get(i, j).unwrap_or(0.0);
                let v_ji = self.vcov.get(j, i).unwrap_or(0.0);
                let diff = (v_ij - v_ji).abs();
                if diff > sym_tol {
                    return Err(DidimpError::NotPositiveDefinite {
                        context: "EventStudyInput::vcov",
                        detail: format!("asymmetric vcov at ({i}, {j}): diff={diff:.3e}"),
                    });
                }
                let v_jj = self.vcov.get(j, j).unwrap_or(0.0);
                let cs_bound =
                    (1.0 + 1e-6) * v_ii.max(0.0) * v_jj.max(0.0) + 1e-12 * max_abs * max_abs;
                if v_ij * v_ij > cs_bound {
                    return Err(DidimpError::NotPositiveDefinite {
                        context: "EventStudyInput::vcov",
                        detail: format!(
                            "Cauchy-Schwarz violation at ({i}, {j}): v_ij^2={} > v_ii*v_jj={}",
                            v_ij * v_ij,
                            v_ii * v_jj
                        ),
                    });
                }
            }
        }
        // Verify positive-semidefiniteness via minimum eigenvalue (catches indefinite matrices
        // that pass diagonal and pairwise Cauchy-Schwarz checks).
        if max_abs > 0.0 && total >= 3 {
            let (eigvals, _) = jacobi_eigen_symmetric(&self.vcov)?;
            let min_eig = eigvals[0];
            if min_eig < -1e-7 * max_abs {
                return Err(DidimpError::NotPositiveDefinite {
                    context: "EventStudyInput::vcov",
                    detail: format!("indefinite vcov matrix: minimum eigenvalue {min_eig:.3e} < 0"),
                });
            }
        }
        Ok(())
    }

    /// Extracts an [`EventStudyInput`] directly from a [`SunAbrahamResult`]
    /// (requires a single omitted reference period, typically `-1`, with pre/post ordering).
    pub fn from_sun_abraham(result: &SunAbrahamResult) -> Result<Self> {
        if result.ref_periods.len() != 1 {
            return Err(DidimpError::InvalidConfiguration {
                parameter: "ref_periods",
                reason: format!(
                    "EventStudyInput::from_sun_abraham requires exactly 1 omitted reference period, found {}",
                    result.ref_periods.len()
                ),
            });
        }
        let ref_t = result.ref_periods[0];
        let mut pre_idx = Vec::new();
        let mut post_idx = Vec::new();
        for (idx, est) in result.event_study.iter().enumerate() {
            if est.event_time < ref_t {
                pre_idx.push(idx);
            } else if est.event_time > ref_t {
                post_idx.push(idx);
            }
        }
        let n_pre = pre_idx.len();
        let n_post = post_idx.len();
        if n_pre == 0 || n_post == 0 {
            return Err(DidimpError::InvalidConfiguration {
                parameter: "event_study",
                reason: format!(
                    "need at least 1 pre and 1 post horizon relative to ref={ref_t}, got ({n_pre}, {n_post})"
                ),
            });
        }

        let order: Vec<usize> = pre_idx.into_iter().chain(post_idx).collect();
        let total = order.len();
        let mut beta = Vec::with_capacity(total);
        let mut event_times = Vec::with_capacity(total);
        for &idx in &order {
            beta.push(result.event_study[idx].estimate);
            event_times.push(result.event_study[idx].event_time);
        }

        // Verify uniform grid spacing across [pre_event_times..., ref_t, post_event_times...].
        let mut full_seq = Vec::with_capacity(total + 1);
        full_seq.extend_from_slice(&event_times[..n_pre]);
        full_seq.push(ref_t);
        full_seq.extend_from_slice(&event_times[n_pre..]);
        let step = full_seq[1] - full_seq[0];
        if step <= 0 || full_seq.windows(2).any(|w| w[1] - w[0] != step) {
            return Err(DidimpError::InvalidConfiguration {
                parameter: "event_study",
                reason: format!(
                    "HonestDiD requires uniformly spaced event times around ref={ref_t}, got {full_seq:?}"
                ),
            });
        }
        let mut vcov = Matrix::zeros(total, total);
        for (r, &i) in order.iter().enumerate() {
            for (c, &j) in order.iter().enumerate() {
                let val = result
                    .vcov
                    .get(i, j)
                    .ok_or_else(|| DidimpError::DimensionMismatch {
                        expected: format!("vcov containing index ({i}, {j})"),
                        actual: format!("{}x{}", result.vcov.nrows(), result.vcov.ncols()),
                    })?;
                vcov.set(r, c, val)?;
            }
        }

        let input = Self {
            beta,
            vcov,
            n_pre,
            n_post,
            event_times,
        };
        input.validate()?;
        Ok(input)
    }

    /// Extracts an [`EventStudyInput`] directly from a [`DcdhResult`]
    /// (`use_bootstrap_vcov = true` selects `vcov_bootstrap` when present; otherwise `vcov_analytical`).
    pub fn from_dcdh(result: &DcdhResult, use_bootstrap_vcov: bool) -> Result<Self> {
        let n_pre = result.placebos.len();
        let n_post = result.dynamic.len();
        if n_pre == 0 || n_post == 0 {
            return Err(DidimpError::InvalidConfiguration {
                parameter: "dcdh_result",
                reason: format!(
                    "need at least 1 placebo and 1 dynamic horizon for HonestDiD, got ({n_pre}, {n_post})"
                ),
            });
        }
        let vcov_ref = if use_bootstrap_vcov {
            result
                .vcov_bootstrap
                .as_ref()
                .or(result.vcov_analytical.as_ref())
        } else {
            result
                .vcov_analytical
                .as_ref()
                .or(result.vcov_bootstrap.as_ref())
        };
        let vcov = vcov_ref
            .ok_or_else(|| DidimpError::InvalidConfiguration {
                parameter: "vcov",
                reason: "DcdhResult does not contain a covariance matrix".to_string(),
            })?
            .clone();

        let total = n_pre + n_post;
        let mut beta = Vec::with_capacity(total);
        let mut event_times = Vec::with_capacity(total);
        for p in &result.placebos {
            beta.push(p.estimate);
            event_times.push(p.event_time);
        }
        for d in &result.dynamic {
            beta.push(d.estimate);
            event_times.push(d.event_time);
        }

        // Verify uniform grid spacing across [placebo_event_times..., -1, dynamic_event_times...].
        let mut full_seq = Vec::with_capacity(total + 1);
        full_seq.extend_from_slice(&event_times[..n_pre]);
        full_seq.push(-1);
        full_seq.extend_from_slice(&event_times[n_pre..]);
        let step = full_seq[1] - full_seq[0];
        if step <= 0 || full_seq.windows(2).any(|w| w[1] - w[0] != step) {
            return Err(DidimpError::InvalidConfiguration {
                parameter: "dcdh_result",
                reason: format!(
                    "HonestDiD requires contiguous uniformly spaced dCDH horizons around ref=-1, got {full_seq:?}"
                ),
            });
        }

        let input = Self {
            beta,
            vcov,
            n_pre,
            n_post,
            event_times,
        };
        input.validate()?;
        Ok(input)
    }
}

/// Optional monotonicity shape restriction on the trend violation vector $\delta$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MonotonicityRestriction {
    /// No monotonicity constraint.
    #[default]
    None,
    /// Increasing parallel-trends violation ($\delta_t - \delta_{t-1} \ge 0$).
    Increasing,
    /// Decreasing parallel-trends violation ($\delta_t - \delta_{t-1} \le 0$).
    Decreasing,
}

/// Optional post-treatment bias-sign restriction on $\delta_{\text{post}}$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BiasSignRestriction {
    /// No sign restriction on $\delta_{\text{post}}$.
    #[default]
    None,
    /// Positive post-treatment bias ($\delta_t \ge 0$ for $t \ge 1$).
    Positive,
    /// Negative post-treatment bias ($\delta_t \le 0$ for $t \ge 1$).
    Negative,
}

/// Additional polyhedral shape constraints intersected with $\Delta$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ShapeRestrictions {
    /// Monotonicity constraint (default `None`).
    pub monotonicity: MonotonicityRestriction,
    /// Post-treatment bias-sign constraint (default `None`).
    pub bias_sign: BiasSignRestriction,
}

/// Restriction class $\Delta$ on the vector of parallel-trends violations $\delta$.
#[derive(Debug, Clone, PartialEq)]
pub enum DeltaRestriction {
    /// Smoothness restriction $\Delta^{\text{SD}}(M)$ bounding all second differences
    /// $|(\delta_{t+1} - \delta_t) - (\delta_t - \delta_{t-1})| \le M$ (RR2023 Section 2.3.1).
    Smoothness {
        /// Smoothness bound $M \ge 0$.
        m: f64,
        /// Optional monotonicity / bias-sign restrictions.
        shape: ShapeRestrictions,
    },
    /// Relative magnitudes restriction $\Delta^{\text{RM}}(\bar{M})$ bounding post-period first differences
    /// by $\bar{M}$ times the maximum pre-period first difference (RR2023 Section 2.3.2).
    RelativeMagnitude {
        /// Relative magnitude bound $\bar{M} \ge 0$.
        m_bar: f64,
        /// Optional monotonicity / bias-sign restrictions.
        shape: ShapeRestrictions,
    },
    /// Second-difference relative magnitudes restriction $\Delta^{\text{SDRM}}(\bar{M})$
    /// requiring $\underline{T} \ge 2$ (RR2023 Section 2.3.3).
    SecondDiffRelativeMagnitude {
        /// Relative magnitude bound $\bar{M} \ge 0$.
        m_bar: f64,
        /// Optional monotonicity / bias-sign restrictions.
        shape: ShapeRestrictions,
    },
    /// General user-specified single polyhedron $\Delta = \{\delta : A \delta \le d\}$.
    Polyhedron {
        /// Constraint matrix $A \in \mathbb{R}^{m_A \times (\underline{T} + \bar{T})}$.
        a: Matrix,
        /// Upper bound vector $d \in \mathbb{R}^{m_A}$.
        d: Vec<f64>,
    },
}

/// Robust confidence set construction method in Rambachan & Roth (2023).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfidenceSetMethod {
    /// Fixed-length confidence interval (FLCI, RR2023 Section 4.1) — optimal for centrosymmetric
    /// convex $\Delta^{\text{SD}}(M)$ without asymmetric shape constraints.
    Flci,
    /// Conditional Andrews–Roth–Pakes (ARP) test inversion (RR2023 Section 3.1).
    Conditional,
    /// Hybrid ARP test inversion combining a first-stage least-favorable test of size
    /// $\kappa$ with conditional inference (RR2023 Section 3.1 default).
    Hybrid,
    /// Compute only identified-set endpoints $\mathcal{S}(\hat{\beta}, \Delta)$ via Simplex LP
    /// (skips confidence-set test inversion).
    IdentifiedSetOnly,
}

/// Configuration for HonestDiD sensitivity grid evaluation [`compute_honest_did`].
#[derive(Debug, Clone, PartialEq)]
pub struct HonestDidConfig {
    /// Target post-treatment parameter weight vector $\ell \in \mathbb{R}^{\bar{T}}$
    /// (defines $\theta = \ell^\top \tau_{\text{post}}$; e.g., `[1.0, 0.0, ...]` for impact period).
    pub l_vec: Vec<f64>,
    /// Sensitivity parameter grid ($M$ values for $\Delta^{\text{SD}}$ or $\bar{M}$ values for $\Delta^{\text{RM}}$).
    pub grid: Vec<f64>,
    /// Whether to evaluate $\Delta^{\text{SD}}(M)$ (`true`) or $\Delta^{\text{RM}}(\bar{M})$ (`false`) along `grid`.
    pub use_smoothness: bool,
    /// Optional shape restrictions applied at every grid point.
    pub shape: ShapeRestrictions,
    /// Confidence-set method (default [`ConfidenceSetMethod::Hybrid`]).
    pub ci_method: ConfidenceSetMethod,
    /// Two-sided significance level $\alpha \in (0, 1)$ (default `0.05`).
    pub alpha: f64,
    /// First-stage size $\kappa \in (0, \alpha)$ for Hybrid ARP (default `alpha / 10.0 = 0.005`).
    pub hybrid_kappa: f64,
    /// Number of deterministic Monte Carlo draws for the Hybrid first-stage cutoff $c_{\text{LF}}(\kappa)$ (default `1_000`).
    pub hybrid_mc_draws: usize,
    /// Deterministic RNG seed for Hybrid least-favorable cutoff draws (default `2023`).
    pub seed: u64,
    /// Number of grid points for initial ARP test-inversion bracketing (default `100`).
    pub grid_points: usize,
    /// Null hypothesis value $\theta_0$ for breakdown calculation (default `0.0`).
    pub breakdown_null: f64,
    /// Whether to compute exact breakdown values $M^*_{\text{ID}}$ and $M^*_{\text{CI}}$ (default `true`).
    pub compute_breakdown: bool,
    /// Worker thread count for parallel grid / polyhedron / Hybrid MC evaluation (`0` = auto).
    pub n_threads: usize,
}

impl HonestDidConfig {
    /// Creates a standard configuration targeting the first post-treatment period ($\ell = e_1$)
    /// for $\Delta^{\text{SD}}(M)$ over `m_grid`.
    pub fn smoothness_default(n_post: usize, m_grid: Vec<f64>) -> Self {
        let mut l_vec = vec![0.0; n_post];
        if let Some(first) = l_vec.first_mut() {
            *first = 1.0;
        }
        Self {
            l_vec,
            grid: m_grid,
            use_smoothness: true,
            shape: ShapeRestrictions::default(),
            ci_method: ConfidenceSetMethod::Flci,
            alpha: 0.05,
            hybrid_kappa: 0.005,
            hybrid_mc_draws: 1_000,
            seed: 2023,
            grid_points: 100,
            breakdown_null: 0.0,
            compute_breakdown: true,
            n_threads: 0,
        }
    }

    /// Creates a standard configuration targeting the first post-treatment period ($\ell = e_1$)
    /// for $\Delta^{\text{RM}}(\bar{M})$ over `m_bar_grid`.
    pub fn relative_magnitude_default(n_post: usize, m_bar_grid: Vec<f64>) -> Self {
        let mut l_vec = vec![0.0; n_post];
        if let Some(first) = l_vec.first_mut() {
            *first = 1.0;
        }
        Self {
            l_vec,
            grid: m_bar_grid,
            use_smoothness: false,
            shape: ShapeRestrictions::default(),
            ci_method: ConfidenceSetMethod::Hybrid,
            alpha: 0.05,
            hybrid_kappa: 0.005,
            hybrid_mc_draws: 1_000,
            seed: 2023,
            grid_points: 100,
            breakdown_null: 0.0,
            compute_breakdown: true,
            n_threads: 0,
        }
    }
}

/// Identified set $\mathcal{S}(\beta, \Delta) = [\theta^{\text{lb}}, \theta^{\text{ub}}]$ or empty.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum IdentifiedSet {
    /// Non-empty closed interval $[\text{lower}, \text{upper}]$.
    Interval {
        /// Lower bound $\theta^{\text{lb}}(\beta, \Delta)$.
        lower: f64,
        /// Upper bound $\theta^{\text{ub}}(\beta, \Delta)$.
        upper: f64,
    },
    /// Empty identified set (no $\delta_{\text{post}}$ satisfies $(\beta_{\text{pre}}, \delta_{\text{post}}) \in \Delta$).
    Empty,
}

/// Robust confidence interval $[\text{lower}, \text{upper}]$ (or empty set if every $\theta$ is rejected).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ConfidenceInterval {
    /// Non-empty confidence interval.
    Interval {
        /// Lower confidence bound.
        lower: f64,
        /// Upper confidence bound.
        upper: f64,
    },
    /// Empty confidence set.
    Empty,
}

/// Diagnostic details for an optimal Fixed-Length Confidence Interval (FLCI).
#[derive(Debug, Clone, PartialEq)]
pub struct FlciDetails {
    /// Optimal affine weights $v^* = (v_{\text{pre}}^{*\top}, \ell^\top)^\top \in \mathbb{R}^{\underline{T} + \bar{T}}$.
    pub optimal_weights: Vec<f64>,
    /// Affine point estimate $\hat{\theta}(v^*) = (v^*)^\top \hat{\beta}$.
    pub center: f64,
    /// Optimal half-length $\chi^*$.
    pub half_length: f64,
    /// Sampling standard deviation $\sigma(v^*) = \sqrt{(v^*)^\top \widehat{\Sigma} v^*}$.
    pub std_error: f64,
    /// Worst-case bias $\bar{b}(v^*; M)$.
    pub worst_case_bias: f64,
}

/// Sensitivity analysis results evaluated at a single parameter value ($M$ or $\bar{M}$).
#[derive(Debug, Clone, PartialEq)]
pub struct SensitivityPoint {
    /// Sensitivity parameter ($M$ for $\Delta^{\text{SD}}$ or $\bar{M}$ for $\Delta^{\text{RM}}$).
    pub param: f64,
    /// Plug-in identified set $\mathcal{S}(\hat{\beta}, \Delta)$ computed via exact Simplex LP.
    pub identified_set: IdentifiedSet,
    /// Robust $(1-\alpha)$ confidence set $\mathcal{C}_{1-\alpha}(\Delta)$, if requested.
    pub confidence_interval: Option<ConfidenceInterval>,
    /// FLCI diagnostics when [`ConfidenceSetMethod::Flci`] is used.
    pub flci_details: Option<FlciDetails>,
}

/// Breakdown values where the identified set and/or robust CI first include `null_value`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BreakdownResult {
    /// Tested null value $\theta_0$ (default `0.0`).
    pub null_value: f64,
    /// Breakdown value $M^*_{\text{ID}}$ / $\bar{M}^*_{\text{ID}}$ for the plug-in identified set
    /// (`Some(0.0)` if `null_value` is already inside the set at parameter `0`).
    pub identified_set_breakdown: Option<f64>,
    /// Breakdown value $M^*_{\text{CI}}$ / $\bar{M}^*_{\text{CI}}$ for the robust $(1 - \alpha)$ CI.
    pub confidence_set_breakdown: Option<f64>,
}

/// Complete HonestDiD sensitivity table across a parameter grid.
#[derive(Debug, Clone, PartialEq)]
pub struct HonestDidResult {
    /// Baseline point estimate $\ell^\top \hat{\beta}_{\text{post}}$ under exact parallel trends ($\delta = 0$).
    pub original_estimate: f64,
    /// Baseline standard error $\sqrt{\ell^\top \widehat{\Sigma}_{\text{post}} \ell}$.
    pub original_se: f64,
    /// Baseline $(1 - \alpha)$ normal confidence interval under exact parallel trends.
    pub original_ci: (f64, f64),
    /// Per-parameter sensitivity results ordered as in `config.grid`.
    pub points: Vec<SensitivityPoint>,
    /// Breakdown value diagnostics, if requested.
    pub breakdown: Option<BreakdownResult>,
}

/// Control options for Conditional or Hybrid Andrews–Roth–Pakes (ARP) test inversion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArpOptions {
    /// ARP test variant (`Conditional` or `Hybrid`; default [`ConfidenceSetMethod::Hybrid`]).
    pub method: ConfidenceSetMethod,
    /// Two-sided significance level $\alpha \in (0, 1)$ (default `0.05`).
    pub alpha: f64,
    /// First-stage size $\kappa \in (0, \alpha)$ for Hybrid ARP (default `0.005`).
    pub hybrid_kappa: f64,
    /// Number of deterministic Monte Carlo draws for the Hybrid cutoff $c_{\text{LF}}(\kappa)$ (default `1_000`).
    pub hybrid_mc_draws: usize,
    /// Deterministic RNG seed for Hybrid Monte Carlo draws (default `2023`).
    pub seed: u64,
    /// Number of initial grid points for test-inversion bracketing (default `100`).
    pub grid_points: usize,
    /// Worker thread count for parallel polyhedron / Hybrid MC evaluation (`0` = auto).
    pub n_threads: usize,
}

impl Default for ArpOptions {
    fn default() -> Self {
        Self {
            method: ConfidenceSetMethod::Hybrid,
            alpha: 0.05,
            hybrid_kappa: 0.005,
            hybrid_mc_draws: 1_000,
            seed: 2023,
            grid_points: 100,
            n_threads: 0,
        }
    }
}

// ============================================================================
// Polyhedral construction helpers
// ============================================================================

struct PolyhedronSpec {
    a: Matrix,
    d: Vec<f64>,
}

fn validate_l_vec(l_vec: &[f64], n_post: usize) -> Result<f64> {
    if l_vec.len() != n_post {
        return Err(DidimpError::DimensionMismatch {
            expected: format!("l_vec length == {n_post}"),
            actual: format!("{}", l_vec.len()),
        });
    }
    if l_vec.iter().any(|v| !v.is_finite()) {
        return Err(DidimpError::NonFiniteValue {
            context: "l_vec".to_string(),
        });
    }
    let norm_sq = compensated_dot(l_vec, l_vec);
    if norm_sq <= 0.0 {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "l_vec",
            reason: "l_vec must be non-zero".to_string(),
        });
    }
    Ok(norm_sq)
}

fn build_second_diff_rows(n_pre: usize, n_post: usize) -> Vec<Vec<f64>> {
    let total = n_pre + n_post;
    let n_rows = total - 1;
    let mut rows = Vec::with_capacity(n_rows);
    for r in 0..n_rows {
        let mut row = vec![0.0_f64; total];
        let entries = [(r, 1.0_f64), (r + 1, -2.0_f64), (r + 2, 1.0_f64)];
        for (full_idx, coeff) in entries {
            if full_idx < n_pre {
                row[full_idx] = coeff;
            } else if full_idx > n_pre {
                row[full_idx - 1] = coeff;
            }
            // full_idx == n_pre corresponds to delta_0 == 0 (omitted).
        }
        rows.push(row);
    }
    rows
}

fn build_first_diff_rows(n_pre: usize, n_post: usize) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let total = n_pre + n_post;
    let mut pre_diffs = Vec::with_capacity(n_pre);
    for k in 0..n_pre {
        let mut row = vec![0.0_f64; total];
        if k + 1 < n_pre {
            row[k] = -1.0;
            row[k + 1] = 1.0;
        } else {
            // delta_0 - delta_{-1} = -delta[n_pre - 1]
            row[n_pre - 1] = -1.0;
        }
        pre_diffs.push(row);
    }
    let mut post_diffs = Vec::with_capacity(n_post);
    for j in 0..n_post {
        let mut row = vec![0.0_f64; total];
        if j == 0 {
            // delta_1 - delta_0 = delta[n_pre]
            row[n_pre] = 1.0;
        } else {
            row[n_pre + j - 1] = -1.0;
            row[n_pre + j] = 1.0;
        }
        post_diffs.push(row);
    }
    (pre_diffs, post_diffs)
}

fn append_shape_rows(
    rows: &mut Vec<Vec<f64>>,
    rhs: &mut Vec<f64>,
    n_pre: usize,
    n_post: usize,
    shape: ShapeRestrictions,
) {
    let total = n_pre + n_post;
    match shape.monotonicity {
        MonotonicityRestriction::None => {}
        MonotonicityRestriction::Increasing | MonotonicityRestriction::Decreasing => {
            let sign = if shape.monotonicity == MonotonicityRestriction::Increasing {
                1.0
            } else {
                -1.0
            };
            // Consecutive pairs across full sequence (-T_pre, ..., -1, 0, 1, ..., T_post).
            for s in 0..total {
                let mut row = vec![0.0_f64; total];
                // Pair (full_idx = s, full_idx = s + 1): sign * (delta_prev - delta_curr) <= 0.
                if s < n_pre {
                    row[s] = sign;
                } else if s > n_pre {
                    row[s - 1] = sign;
                }
                let next = s + 1;
                if next < n_pre {
                    row[next] = -sign;
                } else if next > n_pre {
                    row[next - 1] = -sign;
                }
                rows.push(row);
                rhs.push(0.0);
            }
        }
    }
    match shape.bias_sign {
        BiasSignRestriction::None => {}
        BiasSignRestriction::Positive => {
            for j in 0..n_post {
                let mut row = vec![0.0_f64; total];
                row[n_pre + j] = -1.0;
                rows.push(row);
                rhs.push(0.0);
            }
        }
        BiasSignRestriction::Negative => {
            for j in 0..n_post {
                let mut row = vec![0.0_f64; total];
                row[n_pre + j] = 1.0;
                rows.push(row);
                rhs.push(0.0);
            }
        }
    }
}

fn rows_to_matrix(rows: &[Vec<f64>], ncols: usize) -> Result<Matrix> {
    let nrows = rows.len();
    let mut data = Vec::with_capacity(nrows * ncols);
    for r in rows {
        data.extend_from_slice(r);
    }
    Matrix::from_row_major(nrows, ncols, data)
}

fn build_polyhedra(
    n_pre: usize,
    n_post: usize,
    restriction: &DeltaRestriction,
) -> Result<Vec<PolyhedronSpec>> {
    let total = n_pre + n_post;
    match restriction {
        DeltaRestriction::Smoothness { m, shape } => {
            if !m.is_finite() || *m < 0.0 {
                return Err(DidimpError::InvalidConfiguration {
                    parameter: "m",
                    reason: format!("Delta^SD smoothness bound M must be finite and >= 0, got {m}"),
                });
            }
            let sd_rows = build_second_diff_rows(n_pre, n_post);
            let mut rows = Vec::with_capacity(2 * sd_rows.len() + total + n_post);
            let mut d = Vec::with_capacity(2 * sd_rows.len() + total + n_post);
            for r in &sd_rows {
                rows.push(r.clone());
                d.push(*m);
            }
            for r in &sd_rows {
                rows.push(r.iter().map(|&v| -v).collect());
                d.push(*m);
            }
            append_shape_rows(&mut rows, &mut d, n_pre, n_post, *shape);
            Ok(vec![PolyhedronSpec {
                a: rows_to_matrix(&rows, total)?,
                d,
            }])
        }
        DeltaRestriction::RelativeMagnitude { m_bar, shape } => {
            if !m_bar.is_finite() || *m_bar < 0.0 {
                return Err(DidimpError::InvalidConfiguration {
                    parameter: "m_bar",
                    reason: format!("Delta^RM bound M_bar must be finite and >= 0, got {m_bar}"),
                });
            }
            let (pre_diffs, post_diffs) = build_first_diff_rows(n_pre, n_post);
            build_relative_cone_union(&pre_diffs, &post_diffs, *m_bar, n_pre, n_post, *shape)
        }
        DeltaRestriction::SecondDiffRelativeMagnitude { m_bar, shape } => {
            if n_pre < 2 {
                return Err(DidimpError::InvalidConfiguration {
                    parameter: "n_pre",
                    reason: format!(
                        "Delta^SDRM requires n_pre >= 2 pre-treatment periods, got {n_pre}"
                    ),
                });
            }
            if !m_bar.is_finite() || *m_bar < 0.0 {
                return Err(DidimpError::InvalidConfiguration {
                    parameter: "m_bar",
                    reason: format!("Delta^SDRM bound M_bar must be finite and >= 0, got {m_bar}"),
                });
            }
            let all_sd = build_second_diff_rows(n_pre, n_post);
            let pre_sd = all_sd[..(n_pre - 1)].to_vec();
            let post_sd = all_sd[(n_pre - 1)..].to_vec();
            build_relative_cone_union(&pre_sd, &post_sd, *m_bar, n_pre, n_post, *shape)
        }
        DeltaRestriction::Polyhedron { a, d } => {
            if a.ncols() != total {
                return Err(DidimpError::DimensionMismatch {
                    expected: format!("polyhedron A columns == {total}"),
                    actual: format!("{}", a.ncols()),
                });
            }
            if a.nrows() != d.len() {
                return Err(DidimpError::DimensionMismatch {
                    expected: format!("d length == {}", a.nrows()),
                    actual: format!("{}", d.len()),
                });
            }
            if d.iter().any(|v| !v.is_finite()) || a.as_slice().iter().any(|v| !v.is_finite()) {
                return Err(DidimpError::NonFiniteValue {
                    context: "DeltaRestriction::Polyhedron".to_string(),
                });
            }
            Ok(vec![PolyhedronSpec {
                a: a.clone(),
                d: d.clone(),
            }])
        }
    }
}

fn build_relative_cone_union(
    pre_ops: &[Vec<f64>],
    post_ops: &[Vec<f64>],
    m_bar: f64,
    n_pre: usize,
    n_post: usize,
    shape: ShapeRestrictions,
) -> Result<Vec<PolyhedronSpec>> {
    let total = n_pre + n_post;
    let mut polys = Vec::with_capacity(2 * pre_ops.len());

    for s in 0..pre_ops.len() {
        for &sigma in &[1.0_f64, -1.0_f64] {
            let mut rows = Vec::new();
            let mut d = Vec::new();

            // 1. -sigma * D_pre[s] <= 0
            rows.push(pre_ops[s].iter().map(|&v| -sigma * v).collect());
            d.push(0.0);

            // 2. +/- D_pre[s'] - sigma * D_pre[s] <= 0 for all s' != s
            for (sp, op_sp) in pre_ops.iter().enumerate() {
                if sp == s {
                    continue;
                }
                let r_pos: Vec<f64> = (0..total)
                    .map(|k| op_sp[k] - sigma * pre_ops[s][k])
                    .collect();
                let r_neg: Vec<f64> = (0..total)
                    .map(|k| -op_sp[k] - sigma * pre_ops[s][k])
                    .collect();
                rows.push(r_pos);
                d.push(0.0);
                rows.push(r_neg);
                d.push(0.0);
            }

            // 3. +/- D_post[j] - m_bar * sigma * D_pre[s] <= 0 for all j
            for op_post in post_ops {
                let r_pos: Vec<f64> = (0..total)
                    .map(|k| op_post[k] - m_bar * sigma * pre_ops[s][k])
                    .collect();
                let r_neg: Vec<f64> = (0..total)
                    .map(|k| -op_post[k] - m_bar * sigma * pre_ops[s][k])
                    .collect();
                rows.push(r_pos);
                d.push(0.0);
                rows.push(r_neg);
                d.push(0.0);
            }

            append_shape_rows(&mut rows, &mut d, n_pre, n_post, shape);
            polys.push(PolyhedronSpec {
                a: rows_to_matrix(&rows, total)?,
                d,
            });
        }
    }

    Ok(polys)
}

// ============================================================================
// Identified set via exact Two-Phase Simplex LP
// ============================================================================

fn identified_set_single_poly(
    input: &EventStudyInput,
    l_vec: &[f64],
    poly: &PolyhedronSpec,
) -> Result<IdentifiedSet> {
    let n_pre = input.n_pre;
    let n_post = input.n_post;
    let m_rows = poly.a.nrows();

    let beta_pre = &input.beta[..n_pre];
    let beta_post = &input.beta[n_pre..];
    let l_beta_post = compensated_dot(l_vec, beta_post);
    let beta_pre_scale = beta_pre.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));

    // Filter rows: pure pre-period rows check feasibility directly; active post rows enter Simplex LP.
    let mut active_rows: Vec<Vec<f64>> = Vec::new();
    let mut active_rhs: Vec<f64> = Vec::new();

    for r in 0..m_rows {
        let Some(row) = poly.a.row(r) else {
            continue;
        };
        let pre_dot = compensated_dot(&row[..n_pre], beta_pre);
        let rhs_r = poly.d[r] - pre_dot;
        let post_slice = &row[n_pre..];
        let post_norm = post_slice.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        if post_norm <= 1e-15 {
            let row_scale = poly.d[r].abs().max(pre_dot.abs()).max(beta_pre_scale);
            let pre_tol = if row_scale > 0.0 {
                1e-10 * row_scale
            } else {
                1e-10
            };
            if rhs_r < -pre_tol {
                return Ok(IdentifiedSet::Empty);
            }
            continue;
        }
        active_rows.push(post_slice.to_vec());
        active_rhs.push(rhs_r);
    }

    if active_rows.is_empty() {
        return Ok(IdentifiedSet::Interval {
            lower: f64::NEG_INFINITY,
            upper: f64::INFINITY,
        });
    }

    let a_post = rows_to_matrix(&active_rows, n_post)?;
    let senses = vec![LpConstraintSense::LessEqual; active_rows.len()];
    let bounds = vec![VarBound::free(); n_post];
    let lp_opts = LpOptions::default();

    // 1. max l^T delta_post = -min (-l)^T delta_post => theta_lb = l^T beta_post - sup l^T delta_post
    let neg_l: Vec<f64> = l_vec.iter().map(|&v| -v).collect();
    let max_prob = LpProblem {
        objective: neg_l,
        constraints: a_post.clone(),
        rhs: active_rhs.clone(),
        senses: senses.clone(),
        bounds: bounds.clone(),
    };
    let max_sol = solve_lp(&max_prob, lp_opts)?;
    let lower = match max_sol.status {
        LpStatus::Infeasible => return Ok(IdentifiedSet::Empty),
        LpStatus::Unbounded => f64::NEG_INFINITY,
        LpStatus::Optimal => l_beta_post + max_sol.objective, // since max_sol.objective = -max l^T delta
        LpStatus::MaxIterations => {
            return Err(DidimpError::LpFailure {
                reason: "Simplex LP hit max iterations computing identified set lower bound"
                    .to_string(),
            });
        }
    };

    // 2. min l^T delta_post => theta_ub = l^T beta_post - inf l^T delta_post
    let min_prob = LpProblem {
        objective: l_vec.to_vec(),
        constraints: a_post,
        rhs: active_rhs,
        senses,
        bounds,
    };
    let min_sol = solve_lp(&min_prob, lp_opts)?;
    let upper = match min_sol.status {
        LpStatus::Infeasible => return Ok(IdentifiedSet::Empty),
        LpStatus::Unbounded => f64::INFINITY,
        LpStatus::Optimal => l_beta_post - min_sol.objective,
        LpStatus::MaxIterations => {
            return Err(DidimpError::LpFailure {
                reason: "Simplex LP hit max iterations computing identified set upper bound"
                    .to_string(),
            });
        }
    };

    Ok(IdentifiedSet::Interval { lower, upper })
}

/// Computes the exact identified set $\mathcal{S}(\hat{\beta}, \Delta)$ for a single [`DeltaRestriction`]
/// using the pure-Rust Two-Phase Simplex LP solver.
pub fn compute_identified_set(
    input: &EventStudyInput,
    l_vec: &[f64],
    restriction: &DeltaRestriction,
) -> Result<IdentifiedSet> {
    input.validate()?;
    validate_l_vec(l_vec, input.n_post)?;

    let polys = build_polyhedra(input.n_pre, input.n_post, restriction)?;
    let mut best_lo = f64::INFINITY;
    let mut best_hi = f64::NEG_INFINITY;
    let mut any_feasible = false;

    for poly in &polys {
        if let IdentifiedSet::Interval { lower, upper } =
            identified_set_single_poly(input, l_vec, poly)?
        {
            any_feasible = true;
            if lower < best_lo {
                best_lo = lower;
            }
            if upper > best_hi {
                best_hi = upper;
            }
        }
    }

    if !any_feasible {
        Ok(IdentifiedSet::Empty)
    } else {
        Ok(IdentifiedSet::Interval {
            lower: best_lo,
            upper: best_hi,
        })
    }
}

// ============================================================================
// Fixed-Length Confidence Interval (FLCI) for Delta^SD(M)
// ============================================================================

/// Computes the optimal $(1 - \alpha)$ Fixed-Length Confidence Interval (FLCI) for $\Delta^{\text{SD}}(M)$.
pub fn compute_flci(
    input: &EventStudyInput,
    l_vec: &[f64],
    m: f64,
    alpha: f64,
) -> Result<(ConfidenceInterval, FlciDetails)> {
    input.validate()?;
    validate_l_vec(l_vec, input.n_post)?;
    if !m.is_finite() || m < 0.0 {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "m",
            reason: format!("FLCI requires finite M >= 0, got {m}"),
        });
    }
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "alpha",
            reason: format!("FLCI requires alpha in (0, 1), got {alpha}"),
        });
    }

    let n_pre = input.n_pre;
    let n_post = input.n_post;
    let total = n_pre + n_post;

    // Linear trend constant C_l = sum_{t=1}^{T_post} t * l_t.
    let c_l: f64 = compensated_sum(
        &(0..n_post)
            .map(|j| ((j + 1) as f64) * l_vec[j])
            .collect::<Vec<_>>(),
    );

    // Post-treatment bias factor b_post(l) = sum_{k=0}^{T_post-1} |sum_{t=k+1}^{T_post} (t - k) l_t|.
    let mut b_post_sum = 0.0_f64;
    let mut b_post_comp = 0.0_f64;
    for k in 0..n_post {
        let mut inner_s = 0.0_f64;
        let mut inner_c = 0.0_f64;
        for j in k..n_post {
            let term = ((j + 1 - k) as f64) * l_vec[j];
            let t = inner_s + term;
            if inner_s.abs() >= term.abs() {
                inner_c += (inner_s - t) + term;
            } else {
                inner_c += (term - t) + inner_s;
            }
            inner_s = t;
        }
        let abs_v = (inner_s + inner_c).abs();
        let t = b_post_sum + abs_v;
        if b_post_sum.abs() >= abs_v.abs() {
            b_post_comp += (b_post_sum - t) + abs_v;
        } else {
            b_post_comp += (abs_v - t) + b_post_sum;
        }
        b_post_sum = t;
    }
    let b_post = b_post_sum + b_post_comp;

    // Base vector v0 = [0, ..., 0, C_l, l_1, ..., l_{T_post}].
    let mut v0 = vec![0.0_f64; total];
    v0[n_pre - 1] = c_l;
    v0[n_pre..(n_pre + n_post)].copy_from_slice(&l_vec[..n_post]);

    // Zero-allocation evaluation of (sd, bias, half_length) into reusable buffers v_buf and sv_buf.
    let eval_w_into =
        |w: &[f64], v_buf: &mut [f64], sv_buf: &mut [f64]| -> Result<(f64, f64, f64)> {
            v_buf.copy_from_slice(&v0);
            let d = w.len();
            if d > 0 {
                // Exact bijection: v_pre[i] = w_{i+1} - 2 w_i + w_{i-1} with w_0 = 0, w_{n_pre} = C_l.
                v_buf[0] = w[0];
                for i in 1..d {
                    let wm1 = if i >= 2 { w[i - 2] } else { 0.0 };
                    v_buf[i] = w[i] - 2.0 * w[i - 1] + wm1;
                }
                let wm2 = if d >= 2 { w[d - 2] } else { 0.0 };
                v_buf[n_pre - 1] = c_l - 2.0 * w[d - 1] + wm2;
            }
            input.vcov.matvec_into(v_buf, sv_buf)?;
            let var = dot4_unrolled(v_buf, sv_buf).max(0.0);
            let sd = var.sqrt();
            let mut w_l1 = 0.0_f64;
            for &x in w {
                w_l1 += x.abs();
            }
            let bias = m * (w_l1 + b_post);
            let half_len = if sd <= 1e-15 * bias.max(1e-300) || sd == 0.0 {
                bias
            } else {
                sd * folded_normal_quantile(bias / sd, alpha)?
            };
            Ok((sd, bias, half_len))
        };

    let mut v_buf = vec![0.0_f64; total];
    let mut sv_buf = vec![0.0_f64; total];

    if n_pre == 1 {
        let (sd, bias, half_len) = eval_w_into(&[], &mut v_buf, &mut sv_buf)?;
        let center = compensated_dot(&v_buf, &input.beta);
        let ci = ConfidenceInterval::Interval {
            lower: center - half_len,
            upper: center + half_len,
        };
        return Ok((
            ci,
            FlciDetails {
                optimal_weights: v_buf,
                center,
                half_length: half_len,
                std_error: sd,
                worst_case_bias: bias,
            },
        ));
    }

    // Build exact bijection matrix T (total x d) where d = n_pre - 1, v(w) = v0 + T w.
    let d = n_pre - 1;
    let mut t_mat = Matrix::zeros(total, d);
    for col in 0..d {
        // w_{col+1} enters v[col] with +1, v[col+1] with -2, v[col+2] (if < n_pre) with +1.
        t_mat.set(col, col, 1.0)?;
        t_mat.set(col + 1, col, -2.0)?;
        if col + 2 < n_pre {
            t_mat.set(col + 2, col, 1.0)?;
        }
    }

    // Q = T^T Sigma T (d x d), g = T^T Sigma v0 (d).
    let sigma_t = input.vcov.matmul(&t_mat)?;
    let t_trans = t_mat.transpose();
    let q_mat = t_trans.matmul(&sigma_t)?;
    let sigma_v0 = input.vcov.matvec(&v0)?;
    let g_vec = t_trans.matvec(&sigma_v0)?;

    // Minimum-norm unconstrained solution of Q w = -g via symmetric eigendecomposition (exact at lambda = 0).
    let (q_eigvals, q_eigvecs) = jacobi_eigen_symmetric(&q_mat)?;
    let q_max_eig = q_eigvals.iter().copied().fold(0.0_f64, f64::max);
    let eig_tol = 1e-13 * q_max_eig;
    let mut w_unconstrained = vec![0.0_f64; d];
    if q_max_eig > 0.0 {
        for col in 0..d {
            let lam_c = q_eigvals[col];
            if lam_c <= eig_tol {
                continue;
            }
            let mut vg = 0.0_f64;
            for r in 0..d {
                vg += q_eigvecs.get(r, col).unwrap_or(0.0) * g_vec[r];
            }
            let coeff = -vg / lam_c;
            for r in 0..d {
                w_unconstrained[r] += coeff * q_eigvecs.get(r, col).unwrap_or(0.0);
            }
        }
    }

    let q_diag_max = (0..d)
        .map(|i| q_mat.get(i, i).unwrap_or(0.0))
        .fold(0.0_f64, f64::max);
    let reg = 1e-15 * q_diag_max;
    let q_slice = q_mat.as_slice();

    // Zero-allocation in-place cyclic coordinate descent for LASSO subproblem.
    let solve_lasso_in_place = |lambda: f64, w: &mut [f64]| {
        if lambda <= 0.0 || q_diag_max == 0.0 {
            w.copy_from_slice(&w_unconstrained);
            return;
        }
        for _iter in 0..10_000 {
            let mut max_diff = 0.0_f64;
            let mut max_w = 0.0_f64;
            for j in 0..d {
                let row_j = &q_slice[j * d..(j + 1) * d];
                let q_jj_raw = row_j[j];
                let q_jj = q_jj_raw + reg;
                if q_jj <= 0.0 {
                    w[j] = 0.0;
                    continue;
                }
                let r_j = g_vec[j] + dot4_unrolled(row_j, w) - q_jj_raw * w[j];
                let neg_r = -r_j;
                let new_wj = if neg_r > lambda {
                    (neg_r - lambda) / q_jj
                } else if neg_r < -lambda {
                    (neg_r + lambda) / q_jj
                } else {
                    0.0
                };
                let diff = (new_wj - w[j]).abs();
                if diff > max_diff {
                    max_diff = diff;
                }
                w[j] = new_wj;
                if new_wj.abs() > max_w {
                    max_w = new_wj.abs();
                }
            }
            if max_diff <= 1e-15 * max_w.max(1e-30) {
                break;
            }
        }
    };

    let lambda_max = g_vec.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let l_norm = compensated_dot(l_vec, l_vec).sqrt();
    let mut best_w = vec![0.0_f64; d];

    // Special case: M == 0 => zero bias for all w, optimal solution is min-variance (lambda = 0).
    if m == 0.0 || lambda_max <= 1e-15 * q_diag_max * l_norm || q_diag_max == 0.0 {
        best_w.copy_from_slice(&w_unconstrained);
    } else {
        // Coarse grid scan over lambda in [0, lambda_max] (combining linear and log spacing).
        let mut lambdas: Vec<f64> = Vec::with_capacity(65);
        lambdas.push(0.0);
        for k in 0..32 {
            let frac = (k as f64) / 31.0;
            lambdas.push(lambda_max * (10.0_f64).powf(-6.0 + 6.0 * frac));
        }
        for k in 1..32 {
            let frac = (k as f64) / 32.0;
            lambdas.push(lambda_max * frac);
        }
        lambdas.push(lambda_max);
        lambdas.sort_by(f64::total_cmp);
        lambdas.dedup_by(|a, b| (*a - *b).abs() <= 1e-15 * lambda_max);

        let n_lam = lambdas.len();
        let mut grid_hl = vec![0.0_f64; n_lam];
        let mut warm = vec![0.0_f64; d];
        let mut best_idx = n_lam - 1;
        let mut best_hl = f64::INFINITY;

        // Sweep from lambda_max down to 0 for warm starts along the regularization path (zero inner alloc).
        for idx in (0..n_lam).rev() {
            solve_lasso_in_place(lambdas[idx], &mut warm);
            let (_, _, hl) = eval_w_into(&warm, &mut v_buf, &mut sv_buf)?;
            grid_hl[idx] = hl;
            if hl < best_hl {
                best_hl = hl;
                best_idx = idx;
                best_w.copy_from_slice(&warm);
            }
        }

        // Golden-section refinement on the bracket around best_idx (zero inner alloc).
        let mut a_lam = if best_idx > 0 {
            lambdas[best_idx - 1]
        } else {
            lambdas[0]
        };
        let mut b_lam = if best_idx + 1 < n_lam {
            lambdas[best_idx + 1]
        } else {
            lambdas[n_lam - 1]
        };

        let phi = 0.5 * (5.0_f64.sqrt() - 1.0);
        let mut c_lam = b_lam - phi * (b_lam - a_lam);
        let mut d_lam = a_lam + phi * (b_lam - a_lam);
        let mut wc = best_w.clone();
        solve_lasso_in_place(c_lam, &mut wc);
        let mut fc = eval_w_into(&wc, &mut v_buf, &mut sv_buf)?.2;
        let mut wd = best_w.clone();
        solve_lasso_in_place(d_lam, &mut wd);
        let mut fd = eval_w_into(&wd, &mut v_buf, &mut sv_buf)?.2;

        for _ in 0..55 {
            if (b_lam - a_lam) <= 1e-12 * lambda_max {
                break;
            }
            if fc < fd {
                if fc < best_hl {
                    best_hl = fc;
                    best_w.copy_from_slice(&wc);
                }
                b_lam = d_lam;
                d_lam = c_lam;
                wd.copy_from_slice(&wc);
                fd = fc;
                c_lam = b_lam - phi * (b_lam - a_lam);
                wc.copy_from_slice(&best_w);
                solve_lasso_in_place(c_lam, &mut wc);
                fc = eval_w_into(&wc, &mut v_buf, &mut sv_buf)?.2;
            } else {
                if fd < best_hl {
                    best_hl = fd;
                    best_w.copy_from_slice(&wd);
                }
                a_lam = c_lam;
                c_lam = d_lam;
                wc.copy_from_slice(&wd);
                fc = fd;
                d_lam = a_lam + phi * (b_lam - a_lam);
                wd.copy_from_slice(&best_w);
                solve_lasso_in_place(d_lam, &mut wd);
                fd = eval_w_into(&wd, &mut v_buf, &mut sv_buf)?.2;
            }
        }

        // Exact KKT first-order root polish on the bracketed optimum (RR2023 Theorem 4.1):
        // d(hl)/d(lam) has the same sign as lam - M * sd * q'(r) / (q(r) - r * q'(r)),
        // eliminating the O(sqrt(eps_mach)) flat-minimum floor on optimal weights w*.
        let kkt_residual =
            |lam: f64, w_buf: &mut [f64], vb: &mut [f64], svb: &mut [f64]| -> Result<f64> {
                solve_lasso_in_place(lam, w_buf);
                let (sd, bias, hl) = eval_w_into(w_buf, vb, svb)?;
                if sd <= 1e-15 * bias.max(1e-300) || sd == 0.0 {
                    return Ok(lam);
                }
                let r = bias / sd;
                let q = hl / sd;
                let p1 = normal_pdf(q - r);
                let p2 = normal_pdf(q + r);
                let p_sum = p1 + p2;
                if p_sum <= 1e-300 {
                    return Ok(lam);
                }
                let qp = (p1 - p2) / p_sum;
                let denom = q - r * qp;
                if denom <= 1e-15 {
                    return Ok(lam);
                }
                Ok(lam - m * sd * qp / denom)
            };
        let mut lo_kkt = 0.0_f64;
        let mut hi_kkt = lambda_max;
        let mut w_tmp = best_w.clone();
        let f_lo = kkt_residual(lo_kkt, &mut w_tmp, &mut v_buf, &mut sv_buf)?;
        w_tmp.copy_from_slice(&best_w);
        let f_hi = kkt_residual(hi_kkt, &mut w_tmp, &mut v_buf, &mut sv_buf)?;
        if f_lo.is_finite() && f_hi.is_finite() && f_lo < 0.0 && f_hi > 0.0 {
            for _ in 0..80 {
                if (hi_kkt - lo_kkt) <= 1e-15 * lambda_max {
                    break;
                }
                let mid = 0.5 * (lo_kkt + hi_kkt);
                if mid == lo_kkt || mid == hi_kkt {
                    break;
                }
                w_tmp.copy_from_slice(&best_w);
                let f_mid = kkt_residual(mid, &mut w_tmp, &mut v_buf, &mut sv_buf)?;
                if f_mid < 0.0 {
                    lo_kkt = mid;
                } else {
                    hi_kkt = mid;
                }
            }
            let lam_star = 0.5 * (lo_kkt + hi_kkt);
            w_tmp.copy_from_slice(&best_w);
            solve_lasso_in_place(lam_star, &mut w_tmp);
            let hl_star = eval_w_into(&w_tmp, &mut v_buf, &mut sv_buf)?.2;
            if hl_star <= best_hl + 1e-14 * best_hl.max(1e-300) {
                best_w.copy_from_slice(&w_tmp);
            }
        }
    }

    let (sd_opt, bias_opt, half_len_opt) = eval_w_into(&best_w, &mut v_buf, &mut sv_buf)?;
    let center = compensated_dot(&v_buf, &input.beta);
    let ci = ConfidenceInterval::Interval {
        lower: center - half_len_opt,
        upper: center + half_len_opt,
    };

    Ok((
        ci,
        FlciDetails {
            optimal_weights: v_buf,
            center,
            half_length: half_len_opt,
            std_error: sd_opt,
            worst_case_bias: bias_opt,
        },
    ))
}

// ============================================================================
// Conditional and Hybrid ARP Confidence Sets (RR2023 Section 3)
// ============================================================================

/// Builds an orthonormal basis $B_\perp \in \mathbb{R}^{k \times (k-1)}$ for $\ell^\perp$ via Householder reflection.
fn orthonormal_complement(l_vec: &[f64]) -> Result<Matrix> {
    let k = l_vec.len();
    if k <= 1 {
        return Ok(Matrix::zeros(k, 0));
    }
    let norm = compensated_dot(l_vec, l_vec).sqrt();
    let mut u: Vec<f64> = l_vec.iter().map(|&v| v / norm).collect();

    // Reflect u onto -sgn(u[0]) * e_0.
    let sign = if u[0] >= 0.0 { 1.0 } else { -1.0 };
    u[0] += sign;
    let u_norm_sq = compensated_dot(&u, &u);
    let beta = if u_norm_sq > 0.0 {
        2.0 / u_norm_sq
    } else {
        0.0
    };

    // Columns 1..k of H = I - beta * u * u^T form exact orthonormal complement of l_vec.
    let mut b_perp = Matrix::zeros(k, k - 1);
    for col in 1..k {
        for row in 0..k {
            let delta = if row == col { 1.0 } else { 0.0 };
            let val = delta - beta * u[row] * u[col];
            b_perp.set(row, col - 1, val)?;
        }
    }
    Ok(b_perp)
}

/// Computes matrix square root $L_{\text{psd}} \in \mathbb{R}^{n \times n}$ with $L_{\text{psd}} L_{\text{psd}}^\top \approx \Sigma$
/// via symmetric Jacobi eigendecomposition (handles both PD and singular PSD covariance matrices).
fn psd_sqrt(sigma: &Matrix) -> Result<Matrix> {
    let n = sigma.nrows();
    let (eigvals, eigvecs) = jacobi_eigen_symmetric(sigma)?;
    let mut out = Matrix::zeros(n, n);
    for j in 0..n {
        let s = eigvals[j].max(0.0).sqrt();
        for i in 0..n {
            let v = eigvecs.get(i, j).unwrap_or(0.0);
            out.set(i, j, v * s)?;
        }
    }
    Ok(out)
}

/// Reusable scratch workspace for zero-allocation ARP null-test evaluations.
struct ArpEvalWorkspace {
    lp_ws: SimplexWorkspace,
    primal_buf: Vec<f64>,
    basis_buf: Vec<usize>,
    basis_rows: Vec<usize>,
    y_tilde: Vec<f64>,
    neg_y: Vec<f64>,
    sig_gamma: Vec<f64>,
    c_proj: Vec<f64>,
    s_stat: Vec<f64>,
    b_dual: Matrix,
    b_lu: LuDecomposition,
    lu_ws: LuWorkspace,
    s_b: Vec<f64>,
    c_b: Vec<f64>,
    inv_s_b: Vec<f64>,
    inv_c_b: Vec<f64>,
    in_basis: Vec<bool>,
    m_j: Vec<f64>,
}

impl ArpEvalWorkspace {
    fn new(ctx: &ArpPolyContext) -> Self {
        let m_a = ctx.m_a;
        let r = ctx.n_post;
        Self {
            lp_ws: ctx.dual_lp.new_workspace(),
            primal_buf: vec![0.0; m_a],
            basis_buf: Vec::with_capacity(r),
            basis_rows: Vec::with_capacity(r),
            y_tilde: vec![0.0; m_a],
            neg_y: vec![0.0; m_a],
            sig_gamma: vec![0.0; m_a],
            c_proj: vec![0.0; m_a],
            s_stat: vec![0.0; m_a],
            b_dual: Matrix::zeros(r, r),
            b_lu: LuDecomposition::new_buffer(r.max(1)),
            lu_ws: LuWorkspace::with_capacity(r.max(1)),
            s_b: vec![0.0; r],
            c_b: vec![0.0; r],
            inv_s_b: vec![0.0; r],
            inv_c_b: vec![0.0; r],
            in_basis: vec![false; m_a],
            m_j: vec![0.0; r],
        }
    }
}

struct ArpPolyContext {
    m_a: usize,
    n_post: usize,
    /// Dimensionless outcome-scale normalization factor `1 / max_j tilde_sd[j]`
    /// ensuring scale-invariant LP conditioning, LU pivots, and truncation tolerances.
    inv_sd_scale: f64,
    a_beta_minus_d: Vec<f64>,
    a_post_l_normed: Vec<f64>,
    tilde_x: Matrix,          // m_a x (n_post - 1)
    norm_tilde_sigma: Matrix, // (tilde_sigma / sd_scale^2), m_a x m_a
    norm_tilde_sd: Vec<f64>,  // (tilde_sd / sd_scale), m_a
    /// Dual LP constraint matrix M^T = [norm_tilde_sd, tilde_x]^T of shape (n_post x m_a).
    dual_constraints: Matrix,
    /// Pre-factorized Phase-I dual LP for fast repeated Phase-II solves.
    dual_lp: PreparedNonNegEqLp,
    /// Hybrid first-stage least-favorable cutoff c_LF(kappa) (if Hybrid).
    lf_cutoff: Option<f64>,
}

impl ArpPolyContext {
    fn build(
        input: &EventStudyInput,
        l_vec: &[f64],
        l_norm_sq: f64,
        b_perp: &Matrix,
        sigma_sqrt: &Matrix,
        poly: &PolyhedronSpec,
        options: &ArpOptions,
    ) -> Result<Self> {
        let n_pre = input.n_pre;
        let n_post = input.n_post;
        let m_a = poly.a.nrows();

        let a_beta = poly.a.matvec(&input.beta)?;
        let a_beta_minus_d: Vec<f64> = a_beta
            .iter()
            .zip(poly.d.iter())
            .map(|(&ab, &di)| ab - di)
            .collect();

        // Extract A_post (m_a x n_post).
        let mut a_post = Matrix::zeros(m_a, n_post);
        for r in 0..m_a {
            for j in 0..n_post {
                a_post.set(r, j, poly.a.get(r, n_pre + j).unwrap_or(0.0))?;
            }
        }

        let l_scaled: Vec<f64> = l_vec.iter().map(|&v| v / l_norm_sq).collect();
        let a_post_l_normed = a_post.matvec(&l_scaled)?;
        let mut tilde_x = if n_post > 1 {
            a_post.matmul(b_perp)?
        } else {
            Matrix::zeros(m_a, 0)
        };
        // Normalize nuisance design matrix tilde_x to O(1) so dual_constraints, b_dual LU pivots,
        // and fallback truncation LPs remain scale-invariant for arbitrarily scaled custom polyhedra.
        if n_post > 1 {
            let x_scale = tilde_x
                .as_slice()
                .iter()
                .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            if x_scale > 0.0 {
                let inv_x = 1.0 / x_scale;
                for v in tilde_x.as_mut_slice() {
                    *v *= inv_x;
                }
            }
        }

        let a_sigma = poly.a.matmul(&input.vcov)?;
        let tilde_sigma = a_sigma.matmul(&poly.a.transpose())?;
        let mut tilde_sd = Vec::with_capacity(m_a);
        let mut sd_scale = 0.0_f64;
        for i in 0..m_a {
            let s = tilde_sigma.get(i, i).unwrap_or(0.0).max(0.0).sqrt();
            if s > sd_scale {
                sd_scale = s;
            }
            tilde_sd.push(s);
        }

        let inv_sd_scale = if sd_scale > 0.0 { 1.0 / sd_scale } else { 1.0 };
        let inv_var_scale = inv_sd_scale * inv_sd_scale;
        let norm_tilde_sd: Vec<f64> = tilde_sd.iter().map(|&s| s * inv_sd_scale).collect();
        let mut norm_tilde_sigma = tilde_sigma;
        for v in norm_tilde_sigma.as_mut_slice() {
            *v *= inv_var_scale;
        }

        // Build dimensionless dual LP constraint matrix M^T of shape (n_post x m_a) and run Phase I ONCE.
        let mut dual_constraints = Matrix::zeros(n_post, m_a);
        for j in 0..m_a {
            dual_constraints.set(0, j, norm_tilde_sd[j])?;
            for k in 0..(n_post - 1) {
                dual_constraints.set(k + 1, j, tilde_x.get(j, k).unwrap_or(0.0))?;
            }
        }
        let mut dual_rhs = vec![0.0_f64; n_post];
        dual_rhs[0] = 1.0;
        let dual_lp =
            PreparedNonNegEqLp::prepare(&dual_constraints, &dual_rhs, LpOptions::default())?;

        let mut ctx = Self {
            m_a,
            n_post,
            inv_sd_scale,
            a_beta_minus_d,
            a_post_l_normed,
            tilde_x,
            norm_tilde_sigma,
            norm_tilde_sd,
            dual_constraints,
            dual_lp,
            lf_cutoff: None,
        };

        if options.method == ConfidenceSetMethod::Hybrid {
            let cutoff = ctx.compute_lf_cutoff(&poly.a, sigma_sqrt, options)?;
            ctx.lf_cutoff = Some(cutoff);
        }

        Ok(ctx)
    }

    fn compute_lf_cutoff(
        &self,
        a_mat: &Matrix,
        sigma_sqrt: &Matrix,
        options: &ArpOptions,
    ) -> Result<f64> {
        let total = sigma_sqrt.nrows();
        let draws = options.hybrid_mc_draws;
        let mut a_sqrt = a_mat.matmul(sigma_sqrt)?;
        for v in a_sqrt.as_mut_slice() {
            *v *= self.inv_sd_scale;
        }
        let threads = resolve_threads(options.n_threads).min(draws).max(1);
        let seed = options.seed;
        let m_a = self.m_a;
        let n_post = self.n_post;

        let mut etas: Vec<f64> = if threads > 1 && n_post > 1 && draws >= 64 {
            let chunk = draws.div_ceil(threads);
            let a_sqrt_ref = &a_sqrt;
            let results = thread::scope(|scope| -> Result<Vec<Vec<f64>>> {
                let mut handles = Vec::with_capacity(threads);
                for t_i in 0..threads {
                    let start = t_i * chunk;
                    if start >= draws {
                        break;
                    }
                    let end = (start + chunk).min(draws);
                    handles.push(scope.spawn(move || -> Result<Vec<f64>> {
                        let mut local_etas = Vec::with_capacity(end - start);
                        let mut g = vec![0.0_f64; total];
                        let mut z = vec![0.0_f64; m_a];
                        let mut neg_z = vec![0.0_f64; m_a];
                        let mut lp_ws = self.dual_lp.new_workspace();
                        for draw_idx in start..end {
                            let mut rng = derive_draw_rng(seed, draw_idx as u64);
                            for val in &mut g {
                                *val = rng.next_standard_normal();
                            }
                            a_sqrt_ref.matvec_into(&g, &mut z)?;
                            for j in 0..m_a {
                                neg_z[j] = -z[j];
                            }
                            let (status, obj) =
                                self.dual_lp.solve_objective_only(&neg_z, &mut lp_ws)?;
                            if status == LpStatus::Optimal && obj.is_finite() {
                                local_etas.push(-obj);
                            }
                        }
                        Ok(local_etas)
                    }));
                }
                let mut out = Vec::with_capacity(handles.len());
                for h in handles {
                    let v = h.join().map_err(|_| DidimpError::InvalidConfiguration {
                        parameter: "n_threads",
                        reason: "HonestDiD Hybrid MC worker thread panicked".to_string(),
                    })??;
                    out.push(v);
                }
                Ok(out)
            })?;
            let mut merged = Vec::with_capacity(draws);
            for chunk_v in results {
                merged.extend(chunk_v);
            }
            merged
        } else {
            let mut local_etas = Vec::with_capacity(draws);
            let mut g = vec![0.0_f64; total];
            let mut z = vec![0.0_f64; m_a];
            let mut neg_z = vec![0.0_f64; m_a];
            let mut lp_ws = self.dual_lp.new_workspace();
            for draw_idx in 0..draws {
                let mut rng = derive_draw_rng(seed, draw_idx as u64);
                for val in &mut g {
                    *val = rng.next_standard_normal();
                }
                a_sqrt.matvec_into(&g, &mut z)?;
                if n_post == 1 {
                    let mut max_ratio = f64::NEG_INFINITY;
                    for j in 0..m_a {
                        if self.norm_tilde_sd[j] > 1e-12 {
                            let r = z[j] / self.norm_tilde_sd[j];
                            if r > max_ratio {
                                max_ratio = r;
                            }
                        }
                    }
                    if max_ratio.is_finite() {
                        local_etas.push(max_ratio);
                    }
                } else {
                    for j in 0..m_a {
                        neg_z[j] = -z[j];
                    }
                    let (status, obj) = self.dual_lp.solve_objective_only(&neg_z, &mut lp_ws)?;
                    if status == LpStatus::Optimal && obj.is_finite() {
                        local_etas.push(-obj);
                    }
                }
            }
            local_etas
        };

        if etas.is_empty() {
            return Ok(f64::INFINITY);
        }
        etas.sort_by(f64::total_cmp);
        let q = (1.0 - options.hybrid_kappa).clamp(0.0, 1.0);
        let pos = q * ((etas.len() - 1) as f64);
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let frac = pos - (lo as f64);
        Ok(etas[lo] * (1.0 - frac) + etas[hi] * frac)
    }

    /// Tests $H_0: \theta = \bar{\theta}$ under Conditional or Hybrid ARP using reusable workspace.
    /// Returns `Ok(true)` if $H_0$ is **NOT rejected** (i.e. $\bar{\theta}$ belongs to the CI).
    fn accepts_null_ws(
        &self,
        theta_bar: f64,
        options: &ArpOptions,
        ws: &mut ArpEvalWorkspace,
    ) -> Result<bool> {
        for j in 0..self.m_a {
            let yj =
                (self.a_beta_minus_d[j] - self.a_post_l_normed[j] * theta_bar) * self.inv_sd_scale;
            ws.y_tilde[j] = yj;
            ws.neg_y[j] = -yj;
        }

        let (sol_status, sol_obj) = self.dual_lp.solve_full_into(
            &ws.neg_y,
            &mut ws.lp_ws,
            &mut ws.primal_buf,
            &mut ws.basis_buf,
        )?;
        match sol_status {
            LpStatus::Infeasible => {
                // No valid dual weights satisfy gamma^T tilde_X = 0, gamma^T norm_tilde_sd = 1:
                // parameter is unidentified on this component -> cannot reject.
                return Ok(true);
            }
            LpStatus::Unbounded => {
                // Violated constraint with zero variance -> reject.
                return Ok(false);
            }
            LpStatus::MaxIterations => {
                return Ok(true);
            }
            LpStatus::Optimal => {}
        }

        let eta_hat = -sol_obj;
        let gamma = &ws.primal_buf[..self.m_a];

        // First-stage Hybrid LF rejection check.
        if options.method == ConfidenceSetMethod::Hybrid {
            if let Some(c_lf) = self.lf_cutoff {
                if eta_hat > c_lf {
                    return Ok(false);
                }
            }
        }

        // Compute dimensionless variance sigma_eta^2 = gamma^T norm_tilde_Sigma gamma.
        self.norm_tilde_sigma
            .matvec_into(gamma, &mut ws.sig_gamma)?;
        let var_eta = dot4_unrolled(gamma, &ws.sig_gamma);
        if var_eta <= 1e-24 {
            return Ok(eta_hat <= 1e-10);
        }
        let sd_eta = var_eta.sqrt();
        let inv_var = 1.0 / var_eta;

        // Projection c_proj = (norm_tilde_Sigma * gamma) / var_eta and sufficient statistic S.
        for j in 0..self.m_a {
            let cj = ws.sig_gamma[j] * inv_var;
            ws.c_proj[j] = cj;
            ws.s_stat[j] = ws.y_tilde[j] - cj * eta_hat;
        }

        // Compute exact ARP (2023, Lemma 2) polyhedral truncation interval [v_lo, v_hi]
        // characterizing {u in R : gamma* remains an optimal dual solution for S + c_proj * u}.
        let (mut v_lo, mut v_hi) = if self.n_post == 1 {
            // Exact O(m_a) closed form when there are zero nuisance parameters.
            let mut lo = f64::NEG_INFINITY;
            let mut hi = f64::INFINITY;
            let eps_b = 1e-10;
            for j in 0..self.m_a {
                let a_j = ws.s_stat[j];
                let b_j = ws.c_proj[j] - self.norm_tilde_sd[j];
                if b_j < -eps_b {
                    let bound = -a_j / b_j;
                    if bound > lo {
                        lo = bound;
                    }
                } else if b_j > eps_b {
                    let bound = -a_j / b_j;
                    if bound < hi {
                        hi = bound;
                    }
                }
            }
            (lo, hi)
        } else {
            ws.basis_rows.clear();
            for &idx in &ws.basis_buf {
                if idx < self.m_a {
                    ws.basis_rows.push(idx);
                }
            }

            let is_strictly_nondegenerate = ws.basis_rows.len() == self.n_post
                && ws.basis_rows.iter().all(|&j| gamma[j] > 1e-8);

            let fast_bounds = if is_strictly_nondegenerate {
                let r = self.n_post;
                let b_slice = ws.b_dual.as_mut_slice();
                for (row_i, &j_idx) in ws.basis_rows.iter().enumerate() {
                    let row_off = row_i * r;
                    for col_k in 0..r {
                        b_slice[row_off + col_k] =
                            self.dual_constraints.get(col_k, j_idx).unwrap_or(0.0);
                    }
                }
                if ws.b_lu.factorize_into(&ws.b_dual).is_ok() {
                    for (row_i, &j_idx) in ws.basis_rows.iter().enumerate() {
                        ws.s_b[row_i] = ws.s_stat[j_idx];
                        ws.c_b[row_i] = ws.c_proj[j_idx];
                    }
                    ws.b_lu.solve_refined_into(
                        &ws.b_dual,
                        &ws.s_b,
                        &mut ws.inv_s_b,
                        &mut ws.lu_ws,
                    )?;
                    ws.b_lu.solve_refined_into(
                        &ws.b_dual,
                        &ws.c_b,
                        &mut ws.inv_c_b,
                        &mut ws.lu_ws,
                    )?;

                    ws.in_basis.fill(false);
                    for &j in &ws.basis_rows {
                        ws.in_basis[j] = true;
                    }
                    let mut lo = f64::NEG_INFINITY;
                    let mut hi = f64::INFINITY;
                    let eps_b = 1e-10;
                    for j in 0..self.m_a {
                        if ws.in_basis[j] {
                            continue;
                        }
                        for col_k in 0..r {
                            ws.m_j[col_k] = self.dual_constraints.get(col_k, j).unwrap_or(0.0);
                        }
                        let a_j = ws.s_stat[j] - dot4_unrolled(&ws.m_j, &ws.inv_s_b);
                        let b_j = ws.c_proj[j] - dot4_unrolled(&ws.m_j, &ws.inv_c_b);
                        if b_j < -eps_b {
                            let bound = -a_j / b_j;
                            if bound > lo {
                                lo = bound;
                            }
                        } else if b_j > eps_b {
                            let bound = -a_j / b_j;
                            if bound < hi {
                                hi = bound;
                            }
                        }
                    }
                    Some((lo, hi))
                } else {
                    None
                }
            } else {
                None
            };

            match fast_bounds {
                Some(pair) => pair,
                None => self.solve_truncation_bounds_lp(&ws.s_stat, &ws.c_proj, eta_hat)?,
            }
        };

        // Guard against tiny floating-point roundoff placing eta_hat marginally outside [v_lo, v_hi].
        if v_lo > eta_hat && v_lo - eta_hat <= 1e-8 * sd_eta.max(1.0) {
            v_lo = eta_hat;
        }
        if v_hi < eta_hat && eta_hat - v_hi <= 1e-8 * sd_eta.max(1.0) {
            v_hi = eta_hat;
        }

        let (eff_hi, eff_alpha) = if options.method == ConfidenceSetMethod::Hybrid {
            let c_lf = self.lf_cutoff.unwrap_or(f64::INFINITY);
            let hi = v_hi.min(c_lf);
            let alpha_hyb = (options.alpha - options.hybrid_kappa) / (1.0 - options.hybrid_kappa);
            (hi, alpha_hyb)
        } else {
            (v_hi, options.alpha)
        };

        if v_lo >= eff_hi - 1e-12 * sd_eta {
            return Ok(true);
        }

        let cdf = truncated_normal_cdf(eta_hat, 0.0, sd_eta, v_lo, eff_hi)?;
        let p_val = (1.0 - cdf).clamp(0.0, 1.0);
        Ok(p_val > eff_alpha)
    }

    fn accepts_null(&self, theta_bar: f64, options: &ArpOptions) -> Result<bool> {
        let mut ws = ArpEvalWorkspace::new(self);
        self.accepts_null_ws(theta_bar, options, &mut ws)
    }

    fn solve_truncation_bounds_lp(
        &self,
        s_stat: &[f64],
        c_proj: &[f64],
        eta_hat: f64,
    ) -> Result<(f64, f64)> {
        let mut active_rows = Vec::with_capacity(self.m_a * self.n_post);
        let mut rhs_trunc = Vec::with_capacity(self.m_a);
        let mut m_act = 0usize;
        for j in 0..self.m_a {
            let c0 = c_proj[j] - self.norm_tilde_sd[j];
            let mut max_abs = c0.abs();
            for k in 0..(self.n_post - 1) {
                let v = (-self.tilde_x.get(j, k).unwrap_or(0.0)).abs();
                if v > max_abs {
                    max_abs = v;
                }
            }
            // Skip mathematically tautological 0 <= 0 rows (e.g. active dual constraints with
            // pure IEEE-754 cancellation noise) so Simplex never pivots on roundoff.
            if max_abs <= 1e-12 {
                continue;
            }
            active_rows.push(c0);
            for k in 0..(self.n_post - 1) {
                active_rows.push(-self.tilde_x.get(j, k).unwrap_or(0.0));
            }
            rhs_trunc.push(-s_stat[j]);
            m_act += 1;
        }
        if m_act == 0 {
            return Ok((f64::NEG_INFINITY, f64::INFINITY));
        }
        let a_trunc = Matrix::from_row_major(m_act, self.n_post, active_rows)?;
        let senses = vec![LpConstraintSense::LessEqual; m_act];
        let bounds = vec![VarBound::free(); self.n_post];
        let opts = LpOptions::default();

        let mut obj_min = vec![0.0_f64; self.n_post];
        obj_min[0] = 1.0;
        let min_sol = solve_lp(
            &LpProblem {
                objective: obj_min,
                constraints: a_trunc.clone(),
                rhs: rhs_trunc.clone(),
                senses: senses.clone(),
                bounds: bounds.clone(),
            },
            opts,
        )?;
        let v_lo = match min_sol.status {
            LpStatus::Optimal => min_sol.objective,
            LpStatus::Unbounded => f64::NEG_INFINITY,
            LpStatus::Infeasible | LpStatus::MaxIterations => eta_hat,
        };

        let mut obj_max = vec![0.0_f64; self.n_post];
        obj_max[0] = -1.0;
        let max_sol = solve_lp(
            &LpProblem {
                objective: obj_max,
                constraints: a_trunc,
                rhs: rhs_trunc,
                senses,
                bounds,
            },
            opts,
        )?;
        let v_hi = match max_sol.status {
            LpStatus::Optimal => -max_sol.objective,
            LpStatus::Unbounded => f64::INFINITY,
            LpStatus::Infeasible | LpStatus::MaxIterations => eta_hat,
        };

        Ok((v_lo, v_hi))
    }

    fn invert_ci(
        &self,
        id_set: IdentifiedSet,
        orig_est: f64,
        orig_se: f64,
        options: &ArpOptions,
    ) -> Result<ConfidenceInterval> {
        let se = if orig_se > 0.0 && orig_se.is_finite() {
            orig_se
        } else {
            orig_est.abs().max(1.0) * 1e-6
        };
        let n_grid = options.grid_points.max(25);

        let mut lo_unbounded = false;
        let mut hi_unbounded = false;
        let (mut scan_lo, mut scan_hi) = match id_set {
            IdentifiedSet::Interval { lower, upper } => {
                match (lower.is_finite(), upper.is_finite()) {
                    (false, false) => {
                        return Ok(ConfidenceInterval::Interval {
                            lower: f64::NEG_INFINITY,
                            upper: f64::INFINITY,
                        });
                    }
                    (false, true) => {
                        lo_unbounded = true;
                        (upper - 10.0 * se, upper + 10.0 * se)
                    }
                    (true, false) => {
                        hi_unbounded = true;
                        (lower - 10.0 * se, lower + 10.0 * se)
                    }
                    (true, true) => (lower - 10.0 * se, upper + 10.0 * se),
                }
            }
            IdentifiedSet::Empty => (orig_est - 15.0 * se, orig_est + 15.0 * se),
        };

        // Expand outward on each finite side if boundary points are still accepted.
        let mut ws = ArpEvalWorkspace::new(self);
        let max_expand = 1000.0 * se;
        if !lo_unbounded {
            let anchor_lo = match id_set {
                IdentifiedSet::Interval { lower, .. } if lower.is_finite() => lower,
                _ => orig_est,
            };
            while self.accepts_null_ws(scan_lo, options, &mut ws)? {
                let span = (scan_hi - scan_lo).max(se);
                scan_lo -= span;
                if anchor_lo - scan_lo > max_expand {
                    lo_unbounded = true;
                    break;
                }
            }
        }
        if !hi_unbounded {
            let anchor_hi = match id_set {
                IdentifiedSet::Interval { upper, .. } if upper.is_finite() => upper,
                _ => orig_est,
            };
            while self.accepts_null_ws(scan_hi, options, &mut ws)? {
                let span = (scan_hi - scan_lo).max(se);
                scan_hi += span;
                if scan_hi - anchor_hi > max_expand {
                    hi_unbounded = true;
                    break;
                }
            }
        }

        // Build dense sorted evaluation grid including finite identified-set endpoints and orig_est.
        let mut grid = Vec::with_capacity(n_grid + 5);
        for i in 0..=n_grid {
            let frac = (i as f64) / (n_grid as f64);
            grid.push(scan_lo + frac * (scan_hi - scan_lo));
        }
        if orig_est >= scan_lo && orig_est <= scan_hi {
            grid.push(orig_est);
        }
        if let IdentifiedSet::Interval { lower, upper } = id_set {
            if lower.is_finite() {
                grid.push(lower);
            }
            if upper.is_finite() {
                grid.push(upper);
            }
            if lower.is_finite() && upper.is_finite() {
                grid.push(0.5 * (lower + upper));
            }
        }
        grid.sort_by(f64::total_cmp);
        grid.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * se);

        let mut accepted = Vec::with_capacity(grid.len());
        for &theta in &grid {
            accepted.push(self.accepts_null_ws(theta, options, &mut ws)?);
        }

        let first_acc = accepted.iter().position(|&a| a);
        let last_acc = accepted.iter().rposition(|&a| a);
        let (Some(i_lo), Some(i_hi)) = (first_acc, last_acc) else {
            return Ok(ConfidenceInterval::Empty);
        };

        let bisect_tol = 1e-11 * se;

        let lower = if lo_unbounded {
            f64::NEG_INFINITY
        } else if i_lo == 0 {
            grid[0]
        } else {
            let mut rej = grid[i_lo - 1];
            let mut acc = grid[i_lo];
            for _ in 0..75 {
                if (acc - rej).abs() <= bisect_tol {
                    break;
                }
                let mid = 0.5 * (rej + acc);
                if mid == rej || mid == acc {
                    break;
                }
                if self.accepts_null_ws(mid, options, &mut ws)? {
                    acc = mid;
                } else {
                    rej = mid;
                }
            }
            acc
        };

        let upper = if hi_unbounded {
            f64::INFINITY
        } else if i_hi + 1 >= grid.len() {
            grid[i_hi]
        } else {
            let mut acc = grid[i_hi];
            let mut rej = grid[i_hi + 1];
            for _ in 0..75 {
                if (rej - acc).abs() <= bisect_tol {
                    break;
                }
                let mid = 0.5 * (acc + rej);
                if mid == acc || mid == rej {
                    break;
                }
                if self.accepts_null_ws(mid, options, &mut ws)? {
                    acc = mid;
                } else {
                    rej = mid;
                }
            }
            acc
        };

        Ok(ConfidenceInterval::Interval { lower, upper })
    }
}

fn validate_arp_options(options: &ArpOptions) -> Result<()> {
    if !matches!(
        options.method,
        ConfidenceSetMethod::Conditional | ConfidenceSetMethod::Hybrid
    ) {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "method",
            reason: "compute_arp_ci requires Conditional or Hybrid method".to_string(),
        });
    }
    if !options.alpha.is_finite() || options.alpha <= 0.0 || options.alpha >= 1.0 {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "alpha",
            reason: format!("alpha must be in (0, 1), got {}", options.alpha),
        });
    }
    if options.method == ConfidenceSetMethod::Hybrid {
        if !options.hybrid_kappa.is_finite()
            || options.hybrid_kappa <= 0.0
            || options.hybrid_kappa >= options.alpha
        {
            return Err(DidimpError::InvalidConfiguration {
                parameter: "hybrid_kappa",
                reason: format!(
                    "hybrid_kappa must be in (0, alpha), got {} (alpha={})",
                    options.hybrid_kappa, options.alpha
                ),
            });
        }
        if options.hybrid_mc_draws < 2 {
            return Err(DidimpError::InvalidConfiguration {
                parameter: "hybrid_mc_draws",
                reason: format!(
                    "hybrid_mc_draws must be >= 2 for Hybrid ARP, got {}",
                    options.hybrid_mc_draws
                ),
            });
        }
    }
    Ok(())
}

/// Computes a Conditional or Hybrid ARP $(1 - \alpha)$ confidence set for any [`DeltaRestriction`].
pub fn compute_arp_ci(
    input: &EventStudyInput,
    l_vec: &[f64],
    restriction: &DeltaRestriction,
    options: &ArpOptions,
) -> Result<ConfidenceInterval> {
    input.validate()?;
    let l_norm_sq = validate_l_vec(l_vec, input.n_post)?;
    validate_arp_options(options)?;

    let polys = build_polyhedra(input.n_pre, input.n_post, restriction)?;
    let b_perp = orthonormal_complement(l_vec)?;
    let sigma_sqrt = psd_sqrt(&input.vcov)?;

    let (orig_est, orig_se) = original_est_and_se(input, l_vec)?;
    let threads = resolve_threads(options.n_threads);

    let intervals: Vec<ConfidenceInterval> = if threads > 1 && polys.len() >= 2 {
        let workers = threads.min(polys.len());
        let chunk = polys.len().div_ceil(workers);
        let mut inner_opts = *options;
        inner_opts.n_threads = (threads / workers).max(1);
        let b_perp_ref = &b_perp;
        let sigma_sqrt_ref = &sigma_sqrt;

        thread::scope(|scope| -> Result<Vec<ConfidenceInterval>> {
            let mut handles = Vec::with_capacity(workers);
            for poly_chunk in polys.chunks(chunk) {
                handles.push(scope.spawn(move || -> Result<Vec<ConfidenceInterval>> {
                    let mut out = Vec::with_capacity(poly_chunk.len());
                    for poly in poly_chunk {
                        let id_set = identified_set_single_poly(input, l_vec, poly)?;
                        let ctx = ArpPolyContext::build(
                            input,
                            l_vec,
                            l_norm_sq,
                            b_perp_ref,
                            sigma_sqrt_ref,
                            poly,
                            &inner_opts,
                        )?;
                        out.push(ctx.invert_ci(id_set, orig_est, orig_se, &inner_opts)?);
                    }
                    Ok(out)
                }));
            }
            let mut merged = Vec::with_capacity(polys.len());
            for h in handles {
                let v = h.join().map_err(|_| DidimpError::InvalidConfiguration {
                    parameter: "n_threads",
                    reason: "HonestDiD ARP polyhedron worker thread panicked".to_string(),
                })??;
                merged.extend(v);
            }
            Ok(merged)
        })?
    } else {
        let mut out = Vec::with_capacity(polys.len());
        for poly in &polys {
            let id_set = identified_set_single_poly(input, l_vec, poly)?;
            let ctx = ArpPolyContext::build(
                input,
                l_vec,
                l_norm_sq,
                &b_perp,
                &sigma_sqrt,
                poly,
                options,
            )?;
            out.push(ctx.invert_ci(id_set, orig_est, orig_se, options)?);
        }
        out
    };

    let mut union_lo = f64::INFINITY;
    let mut union_hi = f64::NEG_INFINITY;
    let mut any_non_empty = false;
    for ci in intervals {
        if let ConfidenceInterval::Interval { lower, upper } = ci {
            any_non_empty = true;
            if lower < union_lo {
                union_lo = lower;
            }
            if upper > union_hi {
                union_hi = upper;
            }
        }
    }

    if !any_non_empty {
        Ok(ConfidenceInterval::Empty)
    } else {
        Ok(ConfidenceInterval::Interval {
            lower: union_lo,
            upper: union_hi,
        })
    }
}

/// Tests directly whether `null_value` lies in the Conditional/Hybrid ARP confidence set
/// for `restriction` without performing full interval inversion (100x faster for breakdown search).
#[allow(clippy::too_many_arguments)]
fn arp_ci_contains_null(
    input: &EventStudyInput,
    l_vec: &[f64],
    l_norm_sq: f64,
    b_perp: &Matrix,
    sigma_sqrt: &Matrix,
    restriction: &DeltaRestriction,
    options: &ArpOptions,
    null_value: f64,
) -> Result<bool> {
    let polys = build_polyhedra(input.n_pre, input.n_post, restriction)?;
    for poly in &polys {
        let ctx =
            ArpPolyContext::build(input, l_vec, l_norm_sq, b_perp, sigma_sqrt, poly, options)?;
        if ctx.accepts_null(null_value, options)? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn original_est_and_se(input: &EventStudyInput, l_vec: &[f64]) -> Result<(f64, f64)> {
    let n_pre = input.n_pre;
    let n_post = input.n_post;
    let beta_post = &input.beta[n_pre..];
    let est = compensated_dot(l_vec, beta_post);

    let mut var_terms = Vec::with_capacity(n_post * n_post);
    for i in 0..n_post {
        for j in 0..n_post {
            var_terms
                .push(l_vec[i] * input.vcov.get(n_pre + i, n_pre + j).unwrap_or(0.0) * l_vec[j]);
        }
    }
    let se = compensated_sum(&var_terms).max(0.0).sqrt();
    Ok((est, se))
}

fn restriction_for_param(config: &HonestDidConfig, param: f64) -> DeltaRestriction {
    if config.use_smoothness {
        DeltaRestriction::Smoothness {
            m: param,
            shape: config.shape,
        }
    } else {
        DeltaRestriction::RelativeMagnitude {
            m_bar: param,
            shape: config.shape,
        }
    }
}

/// Computes exact breakdown values $M^*_{\text{ID}}$ / $\bar{M}^*_{\text{ID}}$ and
/// $M^*_{\text{CI}}$ / $\bar{M}^*_{\text{CI}}$ relative to `config.breakdown_null`.
pub fn compute_breakdown(
    input: &EventStudyInput,
    config: &HonestDidConfig,
) -> Result<BreakdownResult> {
    input.validate()?;
    let l_norm_sq = validate_l_vec(&config.l_vec, input.n_post)?;
    if !config.breakdown_null.is_finite() {
        return Err(DidimpError::NonFiniteValue {
            context: "HonestDidConfig::breakdown_null".to_string(),
        });
    }
    let null_val = config.breakdown_null;
    let (orig_est, orig_se) = original_est_and_se(input, &config.l_vec)?;
    let param_scale = if config.use_smoothness {
        (orig_est - null_val).abs().max(orig_se).max(1e-12)
    } else {
        1.0
    };

    let id_contains = |param: f64| -> Result<bool> {
        let restr = restriction_for_param(config, param);
        match compute_identified_set(input, &config.l_vec, &restr)? {
            IdentifiedSet::Empty => Ok(false),
            IdentifiedSet::Interval { lower, upper } => Ok(lower <= null_val && null_val <= upper),
        }
    };

    // 1. Identified-set breakdown value.
    let id_breakdown = find_monotone_breakdown(id_contains, param_scale)?;

    // 2. Robust confidence-set breakdown value.
    let ci_breakdown = match config.ci_method {
        ConfidenceSetMethod::IdentifiedSetOnly => None,
        ConfidenceSetMethod::Flci => {
            if !config.use_smoothness
                || config.shape.monotonicity != MonotonicityRestriction::None
                || config.shape.bias_sign != BiasSignRestriction::None
            {
                return Err(DidimpError::InvalidConfiguration {
                    parameter: "ci_method",
                    reason:
                        "FLCI requires Smoothness restriction without asymmetric shape constraints"
                            .to_string(),
                });
            }
            let flci_contains = |param: f64| -> Result<bool> {
                let (ci, _) = compute_flci(input, &config.l_vec, param, config.alpha)?;
                Ok(match ci {
                    ConfidenceInterval::Empty => false,
                    ConfidenceInterval::Interval { lower, upper } => {
                        lower <= null_val && null_val <= upper
                    }
                })
            };
            find_monotone_breakdown(flci_contains, param_scale)?
        }
        ConfidenceSetMethod::Conditional | ConfidenceSetMethod::Hybrid => {
            let arp_opts = ArpOptions {
                method: config.ci_method,
                alpha: config.alpha,
                hybrid_kappa: config.hybrid_kappa,
                hybrid_mc_draws: config.hybrid_mc_draws,
                seed: config.seed,
                grid_points: config.grid_points,
                n_threads: config.n_threads,
            };
            validate_arp_options(&arp_opts)?;
            let b_perp = orthonormal_complement(&config.l_vec)?;
            let sigma_sqrt = psd_sqrt(&input.vcov)?;

            let arp_contains = |param: f64| -> Result<bool> {
                let restr = restriction_for_param(config, param);
                arp_ci_contains_null(
                    input,
                    &config.l_vec,
                    l_norm_sq,
                    &b_perp,
                    &sigma_sqrt,
                    &restr,
                    &arp_opts,
                    null_val,
                )
            };
            find_monotone_breakdown(arp_contains, param_scale)?
        }
    };

    Ok(BreakdownResult {
        null_value: null_val,
        identified_set_breakdown: id_breakdown,
        confidence_set_breakdown: ci_breakdown,
    })
}

fn find_monotone_breakdown<F>(mut contains_null: F, scale: f64) -> Result<Option<f64>>
where
    F: FnMut(f64) -> Result<bool>,
{
    if contains_null(0.0)? {
        return Ok(Some(0.0));
    }

    // Exponentially bracket an upper bound hi where contains_null(hi) == true.
    let s = if scale > 0.0 && scale.is_finite() {
        scale
    } else {
        1.0
    };
    let mut lo = 0.0_f64;
    let mut hi = 0.05_f64 * s;
    let max_param = 1e6_f64 * s;
    let mut found = false;

    while hi <= max_param {
        if contains_null(hi)? {
            found = true;
            break;
        }
        lo = hi;
        hi *= 2.0;
    }

    if !found {
        return Ok(None);
    }

    for _ in 0..80 {
        if (hi - lo) <= 1e-12 * (s + hi) {
            break;
        }
        let mid = 0.5 * (lo + hi);
        if contains_null(mid)? {
            hi = mid;
        } else {
            lo = mid;
        }
    }

    Ok(Some(0.5 * (lo + hi)))
}

/// Runs the full HonestDiD sensitivity grid analysis for [`EventStudyInput`].
pub fn compute_honest_did(
    input: &EventStudyInput,
    config: &HonestDidConfig,
) -> Result<HonestDidResult> {
    input.validate()?;
    validate_l_vec(&config.l_vec, input.n_post)?;

    if !config.alpha.is_finite() || config.alpha <= 0.0 || config.alpha >= 1.0 {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "alpha",
            reason: format!("alpha must be in (0, 1), got {}", config.alpha),
        });
    }
    if config.ci_method == ConfidenceSetMethod::Flci
        && (!config.use_smoothness
            || config.shape.monotonicity != MonotonicityRestriction::None
            || config.shape.bias_sign != BiasSignRestriction::None)
    {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "ci_method",
            reason:
                "FLCI is only valid for Smoothness (Delta^SD) without asymmetric shape restrictions"
                    .to_string(),
        });
    }

    let (orig_est, orig_se) = original_est_and_se(input, &config.l_vec)?;
    let z_crit = normal_quantile(1.0 - 0.5 * config.alpha)?;
    let original_ci = (orig_est - z_crit * orig_se, orig_est + z_crit * orig_se);

    let threads = resolve_threads(config.n_threads);
    let arp_opts = ArpOptions {
        method: config.ci_method,
        alpha: config.alpha,
        hybrid_kappa: config.hybrid_kappa,
        hybrid_mc_draws: config.hybrid_mc_draws,
        seed: config.seed,
        grid_points: config.grid_points,
        n_threads: 1,
    };

    let points: Vec<SensitivityPoint> = if matches!(
        config.ci_method,
        ConfidenceSetMethod::Conditional | ConfidenceSetMethod::Hybrid
    ) && threads > 1
        && !config.grid.is_empty()
    {
        // Flatten (grid_idx, poly_idx) across a single thread::scope so all CPU cores stay balanced
        // without nested thread-team spawning overhead.
        let l_norm_sq = validate_l_vec(&config.l_vec, input.n_post)?;
        validate_arp_options(&arp_opts)?;
        let b_perp = orthonormal_complement(&config.l_vec)?;
        let sigma_sqrt = psd_sqrt(&input.vcov)?;
        let n_grid = config.grid.len();

        let mut all_polys: Vec<Vec<PolyhedronSpec>> = Vec::with_capacity(n_grid);
        let mut work_items: Vec<(usize, usize)> = Vec::new();
        for (gi, &param) in config.grid.iter().enumerate() {
            let restr = restriction_for_param(config, param);
            let polys = build_polyhedra(input.n_pre, input.n_post, &restr)?;
            for pi in 0..polys.len() {
                work_items.push((gi, pi));
            }
            all_polys.push(polys);
        }

        let n_items = work_items.len();
        let workers = threads.min(n_items).max(1);
        let chunk = n_items.div_ceil(workers);
        let b_perp_ref = &b_perp;
        let sigma_sqrt_ref = &sigma_sqrt;
        let all_polys_ref = &all_polys;

        let item_results: Vec<(usize, IdentifiedSet, ConfidenceInterval)> = thread::scope(
            |scope| -> Result<Vec<(usize, IdentifiedSet, ConfidenceInterval)>> {
                let mut handles = Vec::with_capacity(workers);
                for items_chunk in work_items.chunks(chunk) {
                    handles.push(scope.spawn(
                        move || -> Result<Vec<(usize, IdentifiedSet, ConfidenceInterval)>> {
                            let mut out = Vec::with_capacity(items_chunk.len());
                            for &(gi, pi) in items_chunk {
                                let poly = &all_polys_ref[gi][pi];
                                let id_set =
                                    identified_set_single_poly(input, &config.l_vec, poly)?;
                                let ctx = ArpPolyContext::build(
                                    input,
                                    &config.l_vec,
                                    l_norm_sq,
                                    b_perp_ref,
                                    sigma_sqrt_ref,
                                    poly,
                                    &arp_opts,
                                )?;
                                let ci = ctx.invert_ci(id_set, orig_est, orig_se, &arp_opts)?;
                                out.push((gi, id_set, ci));
                            }
                            Ok(out)
                        },
                    ));
                }
                let mut merged = Vec::with_capacity(n_items);
                for h in handles {
                    let v = h.join().map_err(|_| DidimpError::InvalidConfiguration {
                        parameter: "n_threads",
                        reason: "HonestDiD flat ARP worker thread panicked".to_string(),
                    })??;
                    merged.extend(v);
                }
                Ok(merged)
            },
        )?;

        let mut id_lo = vec![f64::INFINITY; n_grid];
        let mut id_hi = vec![f64::NEG_INFINITY; n_grid];
        let mut id_any = vec![false; n_grid];
        let mut ci_lo = vec![f64::INFINITY; n_grid];
        let mut ci_hi = vec![f64::NEG_INFINITY; n_grid];
        let mut ci_any = vec![false; n_grid];

        for (gi, id_s, ci_s) in item_results {
            if let IdentifiedSet::Interval { lower, upper } = id_s {
                id_any[gi] = true;
                if lower < id_lo[gi] {
                    id_lo[gi] = lower;
                }
                if upper > id_hi[gi] {
                    id_hi[gi] = upper;
                }
            }
            if let ConfidenceInterval::Interval { lower, upper } = ci_s {
                ci_any[gi] = true;
                if lower < ci_lo[gi] {
                    ci_lo[gi] = lower;
                }
                if upper > ci_hi[gi] {
                    ci_hi[gi] = upper;
                }
            }
        }

        (0..n_grid)
            .map(|gi| SensitivityPoint {
                param: config.grid[gi],
                identified_set: if id_any[gi] {
                    IdentifiedSet::Interval {
                        lower: id_lo[gi],
                        upper: id_hi[gi],
                    }
                } else {
                    IdentifiedSet::Empty
                },
                confidence_interval: Some(if ci_any[gi] {
                    ConfidenceInterval::Interval {
                        lower: ci_lo[gi],
                        upper: ci_hi[gi],
                    }
                } else {
                    ConfidenceInterval::Empty
                }),
                flci_details: None,
            })
            .collect()
    } else if threads > 1 && config.grid.len() >= 2 {
        let mut local_arp_opts = arp_opts;
        local_arp_opts.n_threads = (threads / config.grid.len()).max(1);
        let workers = threads.min(config.grid.len());
        let chunk = config.grid.len().div_ceil(workers);
        thread::scope(|scope| -> Result<Vec<SensitivityPoint>> {
            let mut handles = Vec::with_capacity(workers);
            for param_chunk in config.grid.chunks(chunk) {
                handles.push(scope.spawn(move || -> Result<Vec<SensitivityPoint>> {
                    let mut local = Vec::with_capacity(param_chunk.len());
                    for &param in param_chunk {
                        let restr = restriction_for_param(config, param);
                        let id_set = compute_identified_set(input, &config.l_vec, &restr)?;
                        let (ci, flci_details) = match config.ci_method {
                            ConfidenceSetMethod::IdentifiedSetOnly => (None, None),
                            ConfidenceSetMethod::Flci => {
                                let (c, det) =
                                    compute_flci(input, &config.l_vec, param, config.alpha)?;
                                (Some(c), Some(det))
                            }
                            ConfidenceSetMethod::Conditional | ConfidenceSetMethod::Hybrid => {
                                let c =
                                    compute_arp_ci(input, &config.l_vec, &restr, &local_arp_opts)?;
                                (Some(c), None)
                            }
                        };
                        local.push(SensitivityPoint {
                            param,
                            identified_set: id_set,
                            confidence_interval: ci,
                            flci_details,
                        });
                    }
                    Ok(local)
                }));
            }
            let mut merged = Vec::with_capacity(config.grid.len());
            for h in handles {
                let v = h.join().map_err(|_| DidimpError::InvalidConfiguration {
                    parameter: "n_threads",
                    reason: "HonestDiD sensitivity grid worker thread panicked".to_string(),
                })??;
                merged.extend(v);
            }
            Ok(merged)
        })?
    } else {
        let mut local_arp_opts = arp_opts;
        local_arp_opts.n_threads = threads;
        let mut pts = Vec::with_capacity(config.grid.len());
        for &param in &config.grid {
            let restr = restriction_for_param(config, param);
            let id_set = compute_identified_set(input, &config.l_vec, &restr)?;
            let (ci, flci_details) = match config.ci_method {
                ConfidenceSetMethod::IdentifiedSetOnly => (None, None),
                ConfidenceSetMethod::Flci => {
                    let (c, det) = compute_flci(input, &config.l_vec, param, config.alpha)?;
                    (Some(c), Some(det))
                }
                ConfidenceSetMethod::Conditional | ConfidenceSetMethod::Hybrid => {
                    let c = compute_arp_ci(input, &config.l_vec, &restr, &local_arp_opts)?;
                    (Some(c), None)
                }
            };
            pts.push(SensitivityPoint {
                param,
                identified_set: id_set,
                confidence_interval: ci,
                flci_details,
            });
        }
        pts
    };

    let breakdown = if config.compute_breakdown {
        Some(compute_breakdown(input, config)?)
    } else {
        None
    };

    Ok(HonestDidResult {
        original_estimate: orig_est,
        original_se: orig_se,
        original_ci,
        points,
        breakdown,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dcdh::{estimate_dcdh, DcdhConfig, DcdhInference};
    use crate::panel::{PanelData, PanelObservation};
    use crate::rng::Xoshiro256StarStar;
    use crate::sun_abraham::{estimate_sun_abraham, SunAbrahamConfig};

    fn sample_event_study_input() -> Result<EventStudyInput> {
        // n_pre = 3 (t = -3, -2, -1), n_post = 3 (t = 1, 2, 3)
        let beta = vec![0.04, -0.02, 0.03, 0.45, 0.60, 0.55];
        let n = 6;
        let mut cov = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..n {
                let d = (i as isize - j as isize).unsigned_abs() as f64;
                cov[i * n + j] = 0.01 * (0.35_f64).powf(d);
            }
        }
        Ok(EventStudyInput {
            beta,
            vcov: Matrix::from_row_major(n, n, cov)?,
            n_pre: 3,
            n_post: 3,
            event_times: vec![-4, -3, -2, 0, 1, 2],
        })
    }

    #[test]
    fn test_identified_set_exact_analytical_oracle_sd_and_rm() -> Result<()> {
        let input = sample_event_study_input()?;
        let weight_cases: Vec<Vec<f64>> = vec![
            vec![1.0, 0.0, 0.0],
            vec![0.0, 0.0, 1.0],
            vec![1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            vec![0.5, -0.25, 0.75],
        ];

        // Pre-period second differences of beta_pre = [0.04, -0.02, 0.03], beta_0 = 0:
        // t = -2: beta_{-3} - 2*beta_{-2} + beta_{-1} = 0.04 + 0.04 + 0.03 = 0.11
        // t = -1: beta_{-2} - 2*beta_{-1} + 0 = -0.02 - 0.06 = -0.08
        // => M_min = 0.11. Below 0.11, Delta^SD(M) identified set is Empty!
        let empty_sd = compute_identified_set(
            &input,
            &weight_cases[0],
            &DeltaRestriction::Smoothness {
                m: 0.05,
                shape: ShapeRestrictions::default(),
            },
        )?;
        assert_eq!(empty_sd, IdentifiedSet::Empty);

        // Above M_min = 0.11, Simplex LP must match MATH_SPEC Section 4.3.1 closed-form oracle to 1e-12!
        let m_val = 0.15;
        for l_vec in &weight_cases {
            let id_sd = compute_identified_set(
                &input,
                l_vec,
                &DeltaRestriction::Smoothness {
                    m: m_val,
                    shape: ShapeRestrictions::default(),
                },
            )?;
            let l_beta_post = compensated_dot(l_vec, &input.beta[3..6]);
            let linear_term: f64 =
                (0..3).map(|j| ((j + 1) as f64) * l_vec[j]).sum::<f64>() * input.beta[2];
            let radius: f64 = m_val
                * (1..=3usize)
                    .map(|k| {
                        (k..=3usize)
                            .map(|t| ((t - k + 1) as f64) * l_vec[t - 1])
                            .sum::<f64>()
                            .abs()
                    })
                    .sum::<f64>();
            let exp_lo = l_beta_post + linear_term - radius;
            let exp_hi = l_beta_post + linear_term + radius;
            match id_sd {
                IdentifiedSet::Interval { lower, upper } => {
                    assert!(
                        (lower - exp_lo).abs() < 1e-12,
                        "SD lower {lower} vs {exp_lo}"
                    );
                    assert!(
                        (upper - exp_hi).abs() < 1e-12,
                        "SD upper {upper} vs {exp_hi}"
                    );
                }
                IdentifiedSet::Empty => panic!("expected non-empty SD identified set"),
            }
        }

        // Delta^RM(M_bar): pre-period first diffs of [0.04, -0.02, 0.03, 0]:
        // |-0.02 - 0.04| = 0.06, |0.03 - (-0.02)| = 0.05, |0 - 0.03| = 0.03 => M_pre = 0.06.
        // Simplex LP over union of 2*3 = 6 polyhedral cones must match MATH_SPEC Section 4.3.2 oracle to 1e-12!
        let m_pre = 0.06_f64;
        for &m_bar in &[0.0, 0.5, 1.25, 2.0] {
            for l_vec in &weight_cases {
                let id_rm = compute_identified_set(
                    &input,
                    l_vec,
                    &DeltaRestriction::RelativeMagnitude {
                        m_bar,
                        shape: ShapeRestrictions::default(),
                    },
                )?;
                let l_beta_post = compensated_dot(l_vec, &input.beta[3..6]);
                let radius: f64 = m_bar
                    * m_pre
                    * (1..=3usize)
                        .map(|k| (k..=3usize).map(|t| l_vec[t - 1]).sum::<f64>().abs())
                        .sum::<f64>();
                let exp_lo = l_beta_post - radius;
                let exp_hi = l_beta_post + radius;
                match id_rm {
                    IdentifiedSet::Interval { lower, upper } => {
                        assert!(
                            (lower - exp_lo).abs() < 1e-12,
                            "RM lower {lower} vs {exp_lo}"
                        );
                        assert!(
                            (upper - exp_hi).abs() < 1e-12,
                            "RM upper {upper} vs {exp_hi}"
                        );
                    }
                    IdentifiedSet::Empty => panic!("expected non-empty RM identified set"),
                }
            }
        }

        // Shape restriction (Positive bias: delta_post >= 0) tightens upper bound to l^T beta_post.
        let id_pos = compute_identified_set(
            &input,
            &[1.0, 0.0, 0.0],
            &DeltaRestriction::RelativeMagnitude {
                m_bar: 1.0,
                shape: ShapeRestrictions {
                    monotonicity: MonotonicityRestriction::None,
                    bias_sign: BiasSignRestriction::Positive,
                },
            },
        )?;
        match id_pos {
            IdentifiedSet::Interval { lower, upper } => {
                assert!((lower - (0.45 - 0.06)).abs() < 1e-12);
                assert!((upper - 0.45).abs() < 1e-12);
            }
            IdentifiedSet::Empty => panic!("expected non-empty RM+Positive set"),
        }

        // Delta^SDRM(M_bar = 1.0) has M_sd_pre = max(|0.11|, |-0.08|) = 0.11,
        // so it must match Delta^SD(M = 0.11) identically!
        let id_sdrm = compute_identified_set(
            &input,
            &[1.0, 0.0, 0.0],
            &DeltaRestriction::SecondDiffRelativeMagnitude {
                m_bar: 1.0,
                shape: ShapeRestrictions::default(),
            },
        )?;
        let id_sd_match = compute_identified_set(
            &input,
            &[1.0, 0.0, 0.0],
            &DeltaRestriction::Smoothness {
                m: 0.11,
                shape: ShapeRestrictions::default(),
            },
        )?;
        match (id_sdrm, id_sd_match) {
            (
                IdentifiedSet::Interval {
                    lower: l1,
                    upper: u1,
                },
                IdentifiedSet::Interval {
                    lower: l2,
                    upper: u2,
                },
            ) => {
                assert!((l1 - l2).abs() < 1e-11);
                assert!((u1 - u2).abs() < 1e-11);
            }
            _ => panic!("expected matching SDRM and SD intervals"),
        }
        Ok(())
    }

    #[test]
    fn test_flci_linear_trend_cancellation_and_monotonicity() -> Result<()> {
        let input = sample_event_study_input()?;
        let l_vec = vec![0.5, 0.5, 0.0];

        let mut prev_hl = 0.0_f64;
        for &m in &[0.0, 0.02, 0.05, 0.10, 0.25] {
            let (ci, det) = compute_flci(&input, &l_vec, m, 0.05)?;
            // Exact linear trend cancellation: sum_{t=-3}^{-1} t v_t + sum_{t=1}^3 t l_t == 0
            let pre_lin = -3.0 * det.optimal_weights[0]
                - 2.0 * det.optimal_weights[1]
                - 1.0 * det.optimal_weights[2];
            let post_lin = 1.0 * l_vec[0] + 2.0 * l_vec[1] + 3.0 * l_vec[2];
            assert!((pre_lin + post_lin).abs() < 1e-12);
            assert!(det.half_length >= prev_hl - 1e-12);
            prev_hl = det.half_length;

            if let ConfidenceInterval::Interval { lower, upper } = ci {
                assert!((lower - (det.center - det.half_length)).abs() < 1e-12);
                assert!((upper - (det.center + det.half_length)).abs() < 1e-12);
            } else {
                panic!("FLCI should never be empty");
            }
        }
        Ok(())
    }

    #[test]
    fn test_arp_conditional_hybrid_and_breakdown() -> Result<()> {
        // Test both n_post = 1 (zero nuisance) and n_post = 2 (with nuisance parameter).
        let input_1 = EventStudyInput {
            beta: vec![0.02, -0.01, 0.50],
            vcov: Matrix::from_row_major(
                3,
                3,
                vec![0.01, 0.002, 0.001, 0.002, 0.01, 0.002, 0.001, 0.002, 0.01],
            )?,
            n_pre: 2,
            n_post: 1,
            event_times: vec![-3, -2, 0],
        };

        let cfg_rm = HonestDidConfig {
            l_vec: vec![1.0],
            grid: vec![0.0, 0.5, 1.0],
            use_smoothness: false,
            shape: ShapeRestrictions::default(),
            ci_method: ConfidenceSetMethod::Hybrid,
            alpha: 0.05,
            hybrid_kappa: 0.005,
            hybrid_mc_draws: 400,
            seed: 2023,
            grid_points: 60,
            breakdown_null: 0.0,
            compute_breakdown: true,
            n_threads: 0,
        };
        let res_rm = compute_honest_did(&input_1, &cfg_rm)?;
        assert_eq!(res_rm.points.len(), 3);
        // Every ARP CI must contain its plug-in identified set.
        for pt in &res_rm.points {
            if let (
                IdentifiedSet::Interval {
                    lower: id_lo,
                    upper: id_hi,
                },
                Some(ConfidenceInterval::Interval {
                    lower: ci_lo,
                    upper: ci_hi,
                }),
            ) = (pt.identified_set, pt.confidence_interval)
            {
                assert!(ci_lo <= id_lo + 1e-6, "ci_lo={ci_lo} > id_lo={id_lo}");
                assert!(ci_hi >= id_hi - 1e-6, "ci_hi={ci_hi} < id_hi={id_hi}");
            } else {
                panic!("expected non-empty RM identified set and Hybrid CI");
            }
        }
        // Analytical RM identified-set breakdown:
        // M_pre = max(|-0.01 - 0.02|, |0 - (-0.01)|) = 0.03.
        // 0.50 - M_bar * 0.03 = 0 => M_bar*_ID = 50/3 = 16.6666666667.
        let bd = res_rm.breakdown.ok_or(DidimpError::EmptyInput {
            context: "breakdown",
        })?;
        let id_bd = bd
            .identified_set_breakdown
            .ok_or(DidimpError::EmptyInput { context: "id_bd" })?;
        assert!((id_bd - (0.50 / 0.03)).abs() < 1e-7);
        let ci_bd = bd
            .confidence_set_breakdown
            .ok_or(DidimpError::EmptyInput { context: "ci_bd" })?;
        assert!(ci_bd > 0.0 && ci_bd < id_bd);

        // Multi-post-period (n_post = 2) Conditional ARP test.
        let input_2 = EventStudyInput {
            beta: vec![0.01, -0.01, 0.40, 0.55],
            vcov: Matrix::from_row_major(
                4,
                4,
                vec![
                    0.01, 0.002, 0.001, 0.001, 0.002, 0.01, 0.002, 0.001, 0.001, 0.002, 0.01,
                    0.003, 0.001, 0.001, 0.003, 0.01,
                ],
            )?,
            n_pre: 2,
            n_post: 2,
            event_times: vec![-3, -2, 0, 1],
        };
        let arp_cond = compute_arp_ci(
            &input_2,
            &[1.0, 0.0],
            &DeltaRestriction::RelativeMagnitude {
                m_bar: 1.0,
                shape: ShapeRestrictions::default(),
            },
            &ArpOptions {
                method: ConfidenceSetMethod::Conditional,
                grid_points: 50,
                ..ArpOptions::default()
            },
        )?;
        match arp_cond {
            ConfidenceInterval::Interval { lower, upper } => {
                assert!(lower < 0.40 && upper > 0.40);
            }
            ConfidenceInterval::Empty => panic!("expected non-empty Conditional ARP CI"),
        }
        Ok(())
    }

    #[test]
    fn test_end_to_end_sunab_and_dcdh_into_honest_did() -> Result<()> {
        // Build a small staggered panel, estimate both Sun-Abraham and dCDH,
        // and pass both into HonestDiD seamlessly.
        let mut rng = Xoshiro256StarStar::seed_from_u64(54321);
        let mut obs = Vec::new();
        for u in 0..40 {
            let uname = format!("u{u:02}");
            let cohort = if u < 15 {
                Some(4i64)
            } else if u < 25 {
                Some(5i64)
            } else {
                None
            };
            let alpha = rng.next_standard_normal();
            for t in 0..=7i64 {
                let d = if cohort.is_some_and(|e| t >= e) {
                    1.0
                } else {
                    0.0
                };
                let y = alpha + 0.3 * (t as f64) + 2.5 * d + 0.4 * rng.next_standard_normal();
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
        }
        let panel = PanelData::from_observations(obs, Vec::new())?;

        // 1. Sun-Abraham -> EventStudyInput -> HonestDiD FLCI
        let sa_cfg = SunAbrahamConfig {
            min_event_time: Some(-3),
            max_event_time: Some(2),
            ..SunAbrahamConfig::default()
        };
        let sa_res = estimate_sun_abraham(&panel, &sa_cfg)?;
        let es_sa = EventStudyInput::from_sun_abraham(&sa_res)?;
        assert_eq!(es_sa.n_pre, 2); // -3, -2
        assert_eq!(es_sa.n_post, 3); // 0, 1, 2
        let hd_sa = compute_honest_did(
            &es_sa,
            &HonestDidConfig::smoothness_default(es_sa.n_post, vec![0.0, 0.1, 0.2]),
        )?;
        assert!((hd_sa.original_estimate - 2.5).abs() < 0.5);
        assert!(
            hd_sa
                .breakdown
                .and_then(|b| b.identified_set_breakdown)
                .unwrap_or(0.0)
                > 1.0
        );

        // 2. dCDH -> EventStudyInput -> HonestDiD RM
        let dcdh_cfg = DcdhConfig {
            n_dynamic_horizons: 2,
            n_placebo_horizons: 2,
            inference: DcdhInference::AnalyticalInfluenceFunction,
            ..DcdhConfig::default()
        };
        let dcdh_res = estimate_dcdh(&panel, &dcdh_cfg)?;
        let es_dcdh = EventStudyInput::from_dcdh(&dcdh_res, false)?;
        assert_eq!(es_dcdh.n_pre, 2);
        assert_eq!(es_dcdh.n_post, 2);
        let mut hd_cfg =
            HonestDidConfig::relative_magnitude_default(es_dcdh.n_post, vec![0.0, 0.5, 1.0]);
        hd_cfg.hybrid_mc_draws = 300;
        hd_cfg.grid_points = 50;
        let hd_dcdh = compute_honest_did(&es_dcdh, &hd_cfg)?;
        assert!((hd_dcdh.original_estimate - 2.5).abs() < 0.5);
        assert_eq!(hd_dcdh.points.len(), 3);

        // Validate that Hybrid ARP rejects hybrid_mc_draws < 2 explicitly rather than clamping silently.
        let bad_arp = compute_arp_ci(
            &es_dcdh,
            &[1.0, 0.0],
            &DeltaRestriction::RelativeMagnitude {
                m_bar: 1.0,
                shape: ShapeRestrictions::default(),
            },
            &ArpOptions {
                method: ConfidenceSetMethod::Hybrid,
                hybrid_mc_draws: 1,
                ..ArpOptions::default()
            },
        );
        assert!(matches!(
            bad_arp,
            Err(DidimpError::InvalidConfiguration {
                parameter: "hybrid_mc_draws",
                ..
            })
        ));
        Ok(())
    }
}
