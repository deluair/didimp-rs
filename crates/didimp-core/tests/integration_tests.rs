//! Comprehensive integration and property test suite for `didimp-core`.
//!
//! Covers:
//! 1. Exact closed-form analytical solutions (checked to 1e-10..1e-12).
//! 2. Finite-difference verification of analytical derivatives, influence functions, and LP duals.
//! 3. Monte Carlo unbiasedness and 95% CI coverage on synthetic DGPs.
//! 4. Numerical invariance (scaling, row permutation, relabeling, multi-thread determinism).
//! 5. Edge-case & error-handling robustness (NaN/Inf, collinearity, rank deficiency, tiny N, zero panics).

use std::collections::BTreeSet;

use didimp_core::{
    chi_square_cdf, chi_square_sf, compute_arp_ci, compute_breakdown, compute_flci,
    compute_honest_did, compute_identified_set, estimate_dcdh, estimate_sun_abraham,
    folded_normal_quantile, normal_cdf, normal_pdf, normal_quantile, read_csv_str, solve_lp,
    student_t_cdf, student_t_pdf, truncated_normal_cdf, ArpOptions, BiasSignRestriction,
    ConfidenceInterval, ConfidenceSetMethod, ControlCohort, CsvReadOptions, DcdhConfig,
    DcdhInference, DcdhPlaceboControlRule, DeltaRestriction, DidimpError, DofAdjustment,
    EventStudyInput, HonestDidConfig, IdentifiedSet, LpConstraintSense, LpOptions, LpProblem,
    LpStatus, LuDecomposition, Matrix, MonotonicityRestriction, PanelData, PanelObservation,
    QrDecomposition, Result, ShapeRestrictions, SunAbrahamConfig, TwoWayFeProjector, VarBound,
    VarianceMethod, Xoshiro256StarStar,
};

// ============================================================================
// Test helpers (zero unwrap/expect)
// ============================================================================

fn obs(
    unit: &str,
    time: i64,
    outcome: f64,
    treatment: f64,
    covariates: Vec<f64>,
    weight: f64,
    cluster: Option<&str>,
) -> PanelObservation {
    PanelObservation {
        unit_id: unit.to_string(),
        time,
        outcome,
        treatment,
        cohort: None,
        covariates,
        weight,
        cluster_id: cluster.map(str::to_string),
    }
}

fn make_sample_es_input() -> Result<EventStudyInput> {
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

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: actual={actual:.15e}, expected={expected:.15e}, diff={diff:.3e} > tol={tol:.3e}"
    );
}

// ============================================================================
// 1. Exact Closed-Form Analytical Solutions (checked to <= 1e-10)
// ============================================================================

#[test]
fn exact_sun_abraham_2x2_canonical_did_closed_form() -> Result<()> {
    // 2 periods (t=0, 1), 2 treated units (cohort 1) and 2 never-treated units.
    // Exact DiD = (mean Y_treat,1 - mean Y_treat,0) - (mean Y_ctrl,1 - mean Y_ctrl,0).
    let observations = vec![
        obs("u1", 0, 10.0, 0.0, vec![], 1.0, Some("u1")),
        obs("u1", 1, 15.0, 1.0, vec![], 1.0, Some("u1")),
        obs("u2", 0, 14.0, 0.0, vec![], 1.0, Some("u2")),
        obs("u2", 1, 21.0, 1.0, vec![], 1.0, Some("u2")),
        obs("u3", 0, 5.0, 0.0, vec![], 1.0, Some("u3")),
        obs("u3", 1, 7.0, 0.0, vec![], 1.0, Some("u3")),
        obs("u4", 0, 9.0, 0.0, vec![], 1.0, Some("u4")),
        obs("u4", 1, 11.0, 0.0, vec![], 1.0, Some("u4")),
    ];
    let panel = PanelData::from_observations(observations, vec![])?;
    let res = estimate_sun_abraham(&panel, &SunAbrahamConfig::default())?;

    // Treated diffs: (15-10)=5 and (21-14)=7 => mean 6.0. Control diffs: 2 and 2 => mean 2.0.
    // Exact ATT at rel_t = 0 is 6.0 - 2.0 = 4.0.
    assert_eq!(res.event_study.len(), 1);
    assert_eq!(res.event_study[0].event_time, 0);
    assert_close(res.event_study[0].estimate, 4.0, 1e-12, "2x2 DiD estimate");
    let att = res.att_overall.as_ref().ok_or(DidimpError::EmptyInput {
        context: "att_overall",
    })?;
    assert_close(att.estimate, 4.0, 1e-12, "2x2 att_overall");
    Ok(())
}

#[test]
fn exact_sun_abraham_heterogeneous_cohorts_and_overall_att() -> Result<()> {
    // Noiseless staggered panel with unequal cohort sizes:
    // Cohort 2014: 10 units, CATT(2014, l) = 2.0 + 0.5*l
    // Cohort 2016: 20 units, CATT(2016, l) = 5.0 - 0.25*l
    // Never-treated: 15 units
    // Periods: 2012..=2018 (7 periods)
    let mut observations = Vec::new();
    for u in 0..45usize {
        let uname = format!("u{u:02}");
        let cohort = if u < 10 {
            Some(2014i64)
        } else if u < 30 {
            Some(2016i64)
        } else {
            None
        };
        let alpha = 3.0 + 0.2 * (u as f64);
        for t in 2012..=2018i64 {
            let dt = (t - 2012) as f64;
            let lambda = 0.4 * dt + 0.05 * dt * dt;
            let d = if cohort.is_some_and(|e| t >= e) {
                1.0
            } else {
                0.0
            };
            let tau = match cohort {
                Some(2014) if t >= 2014 => 2.0 + 0.5 * ((t - 2014) as f64),
                Some(2016) if t >= 2016 => 5.0 - 0.25 * ((t - 2016) as f64),
                _ => 0.0,
            };
            observations.push(obs(
                &uname,
                t,
                alpha + lambda + tau,
                d,
                vec![],
                1.0,
                Some(&uname),
            ));
        }
    }
    let panel = PanelData::from_observations(observations, vec![])?;
    let res = estimate_sun_abraham(&panel, &SunAbrahamConfig::default())?;

    // Check exact cohort-weighted event-study horizons:
    // l = 0: both cohorts (10 and 20) => (10*2.0 + 20*5.0)/30 = 4.0
    // l = 1: both cohorts => (10*2.5 + 20*4.75)/30 = 4.0
    // l = 2: both cohorts => (10*3.0 + 20*4.5)/30 = 4.0
    // l = 3: only cohort 2014 (t=2017) => 3.5
    // l = 4: only cohort 2014 (t=2018) => 4.0
    let find_est = |rel: i64| -> Result<f64> {
        res.event_study
            .iter()
            .find(|e| e.event_time == rel)
            .map(|e| e.estimate)
            .ok_or(DidimpError::EmptyInput {
                context: "event_time",
            })
    };
    for &pre in &[-4, -3, -2] {
        assert_close(find_est(pre)?, 0.0, 1e-12, &format!("pre {pre}"));
    }
    assert_close(find_est(0)?, 4.0, 1e-12, "rel 0");
    assert_close(find_est(1)?, 4.0, 1e-12, "rel 1");
    assert_close(find_est(2)?, 4.0, 1e-12, "rel 2");
    assert_close(find_est(3)?, 3.5, 1e-12, "rel 3");
    assert_close(find_est(4)?, 4.0, 1e-12, "rel 4");

    // Equal horizon average over l in 0..=4: (4+4+4+3.5+4)/5 = 3.9
    let att_eq = res
        .att_equal_horizon
        .as_ref()
        .ok_or(DidimpError::EmptyInput { context: "att_eq" })?;
    assert_close(att_eq.estimate, 3.9, 1e-12, "att_equal_horizon");

    // Observation-weighted overall ATT:
    // Cohort 2014 has 50 post obs (10 units * 5 periods: 2.0,2.5,3.0,3.5,4.0 -> mean 3.0, sum 150)
    // Cohort 2016 has 60 post obs (20 units * 3 periods: 5.0,4.75,4.5 -> mean 4.75, sum 285)
    // Total = (150 + 285) / 110 = 435 / 110
    let att_ov = res
        .att_overall
        .as_ref()
        .ok_or(DidimpError::EmptyInput { context: "att_ov" })?;
    assert_close(att_ov.estimate, 435.0 / 110.0, 1e-12, "att_overall");
    Ok(())
}

#[test]
fn exact_sun_abraham_with_covariates_and_weights() -> Result<()> {
    // Weighted unbalanced panel with deterministic covariate gamma_1 = -1.75, gamma_2 = 0.6.
    let mut observations = Vec::new();
    for u in 0..18usize {
        let uname = format!("s{u:02}");
        let cohort = if u < 6 {
            Some(3i64)
        } else if u < 12 {
            Some(4i64)
        } else {
            None
        };
        let alpha = 2.0 + 0.5 * (u as f64);
        for t in 0..=5i64 {
            // Drop two non-collinear observations for unbalancedness.
            if (u == 1 && t == 5) || (u == 14 && t == 0) {
                continue;
            }
            let d = if cohort.is_some_and(|e| t >= e) {
                1.0
            } else {
                0.0
            };
            let x1 = ((u as f64) * 0.7 + (t as f64) * 1.1).sin();
            let x2 = ((u as f64) * 0.3 - (t as f64) * 0.9).cos();
            let w = 0.5 + ((u + (t as usize)) % 5) as f64 * 0.4;
            let tau = match cohort {
                Some(3) if t >= 3 => 3.0 + 1.0 * ((t - 3) as f64),
                Some(4) if t >= 4 => 1.5 + 0.5 * ((t - 4) as f64),
                _ => 0.0,
            };
            let y = alpha + 0.4 * (t as f64) + tau - 1.75 * x1 + 0.6 * x2;
            observations.push(obs(
                &uname,
                t,
                y,
                d,
                vec![x1, x2],
                w,
                Some(&format!("c{}", u / 2)),
            ));
        }
    }
    let panel = PanelData::from_observations(observations, vec!["x1".into(), "x2".into()])?;
    let res = estimate_sun_abraham(&panel, &SunAbrahamConfig::default())?;

    assert_close(res.covariate_estimates[0].1, -1.75, 1e-11, "gamma_1");
    assert_close(res.covariate_estimates[1].1, 0.6, 1e-11, "gamma_2");
    for cell in &res.cohort_cells {
        let expected = match (cell.cohort, cell.event_time) {
            (3, l) if l >= 0 => 3.0 + (l as f64),
            (4, l) if l >= 0 => 1.5 + 0.5 * (l as f64),
            _ => 0.0,
        };
        assert_close(
            cell.estimate,
            expected,
            1e-11,
            &format!("cell({}, {})", cell.cohort, cell.event_time),
        );
    }
    Ok(())
}

#[test]
fn exact_dcdh_binary_joiners_and_leavers_closed_form() -> Result<()> {
    // 5 periods (t = 0..=4), 6 units:
    // u0, u1: always 0 (stayers)
    // u2: joiner 0->1 at t=2 (tau = 2.0)
    // u3: joiner 0->1 at t=2, reverts 1->0 at t=4 (tau = 4.0)
    // u4: always 1 (stayer)
    // u5: leaver 1->0 at t=3 (tau = 6.0)
    let mut observations = Vec::new();
    let specs: [(&str, [f64; 5], f64, f64); 6] = [
        ("u0", [0.0, 0.0, 0.0, 0.0, 0.0], 1.0, 0.0),
        ("u1", [0.0, 0.0, 0.0, 0.0, 0.0], 2.0, 0.0),
        ("u2", [0.0, 0.0, 1.0, 1.0, 1.0], 3.0, 2.0),
        ("u3", [0.0, 0.0, 1.0, 1.0, 0.0], 4.0, 4.0),
        ("u4", [1.0, 1.0, 1.0, 1.0, 1.0], 5.0, 1.0),
        ("u5", [1.0, 1.0, 1.0, 0.0, 0.0], 6.0, 6.0),
    ];
    for &(uname, path, alpha, tau) in &specs {
        for (t_idx, &d) in path.iter().enumerate() {
            let lambda = 0.5 * (t_idx as f64) + 0.1 * ((t_idx * t_idx) as f64);
            observations.push(obs(
                uname,
                t_idx as i64,
                alpha + lambda + tau * d,
                d,
                vec![],
                1.0,
                Some(uname),
            ));
        }
    }
    let panel = PanelData::from_observations(observations, vec![])?;
    let cfg = DcdhConfig {
        n_dynamic_horizons: 2,
        n_placebo_horizons: 1,
        compute_did_m_placebo: true,
        inference: DcdhInference::AnalyticalInfluenceFunction,
        ..DcdhConfig::default()
    };
    let res = estimate_dcdh(&panel, &cfg)?;

    // Joiners in DID_M:
    // t=1->2: u2 (+2.0), u3 (+4.0) vs stayers {u0, u1} => cell diff = 3.0, weight = 2
    // Leavers in DID_M:
    // t=2->3: u5 (0 - (-6.0) = +6.0) vs stayer {u4} => cell diff = 6.0, weight = 1
    // t=3->4: u3 switches 1->0, vs stayers {u2, u4} => cell diff = 4.0, weight = 1
    // => DID_M^+ = 3.0, DID_M^- = (6.0 + 4.0)/2 = 5.0, DID_M = (2*3.0 + 6.0 + 4.0)/4 = 4.0
    assert_close(
        res.did_m.joiners_estimate.unwrap_or(f64::NAN),
        3.0,
        1e-12,
        "DID_M^+",
    );
    assert_close(
        res.did_m.leavers_estimate.unwrap_or(f64::NAN),
        5.0,
        1e-12,
        "DID_M^-",
    );
    assert_close(res.did_m.estimate, 4.0, 1e-12, "DID_M");
    assert_close(
        res.did_m_placebo.as_ref().map_or(f64::NAN, |p| p.estimate),
        0.0,
        1e-12,
        "DID_M^pl",
    );

    // Dynamic horizons:
    // k=0 (l=1): u2 (+2), u3 (+4), u5 (+6) => mean = 4.0
    // k=1 (l=2): u2 (+2), u3 (at t=3 still 1 -> +4), u5 (at t=4 still 0 -> +6) => mean = 4.0
    assert_close(res.dynamic[0].estimate, 4.0, 1e-12, "DID_1");
    assert_close(res.dynamic[1].estimate, 4.0, 1e-12, "DID_2");
    assert_close(res.placebos[0].estimate, 0.0, 1e-12, "DID_1^pl");
    Ok(())
}

#[test]
fn exact_dcdh_multivalued_dosage_and_normalized_att() -> Result<()> {
    // Homogeneous linear dose effect Y = alpha_i + lambda_t + 2.5 * D_{it}
    // with discrete dosages D in {0, 1, 3}.
    let paths: [[f64; 5]; 6] = [
        [0.0, 0.0, 0.0, 0.0, 0.0], // stayer 0
        [0.0, 0.0, 2.0, 2.0, 2.0], // joiner +2 at t=2
        [0.0, 0.0, 3.0, 1.0, 1.0], // joiner +3 at t=2, drops to +1 at t=3
        [3.0, 3.0, 3.0, 3.0, 3.0], // stayer 3
        [3.0, 3.0, 3.0, 1.0, 1.0], // leaver -2 at t=3
        [3.0, 3.0, 3.0, 0.0, 0.0], // leaver -3 at t=3
    ];
    let mut observations = Vec::new();
    for (u, path) in paths.iter().enumerate() {
        let uname = format!("u{u}");
        for (t, &d) in path.iter().enumerate() {
            let y = 5.0 + 0.3 * (u as f64) + 0.7 * (t as f64) + 2.5 * d;
            observations.push(obs(&uname, t as i64, y, d, vec![], 1.0, Some(&uname)));
        }
    }
    let panel = PanelData::from_observations(observations, vec![])?;
    let cfg = DcdhConfig {
        n_dynamic_horizons: 2,
        n_placebo_horizons: 1,
        compute_did_m_placebo: true,
        inference: DcdhInference::AnalyticalInfluenceFunction,
        ..DcdhConfig::default()
    };
    let res = estimate_dcdh(&panel, &cfg)?;

    assert_close(res.did_m.estimate, 2.5, 1e-12, "dosage DID_M");
    // Dynamic l=1: switchers u1 (+2), u2 (+3), u4 (|-2|=2), u5 (|-3|=3) -> mean dose = 2.5
    // Reduced form = 2.5 * 2.5 = 6.25, normalized = 2.5
    assert_close(
        res.dynamic[0].mean_instantaneous_dose,
        2.5,
        1e-12,
        "dose l=1",
    );
    assert_close(res.dynamic[0].estimate, 6.25, 1e-12, "DID_1 reduced form");
    assert_close(
        res.dynamic[0].normalized_estimate.unwrap_or(f64::NAN),
        2.5,
        1e-12,
        "DID_1 normalized",
    );
    Ok(())
}

#[test]
fn exact_honest_did_delta_sd_closed_form_oracle() -> Result<()> {
    let input = make_sample_es_input()?;
    let l_vecs = vec![
        vec![1.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0],
        vec![0.2, 0.5, 0.3],
    ];
    // Pre-period max |Delta^2 beta| = 0.11
    for l_vec in &l_vecs {
        let empty = compute_identified_set(
            &input,
            l_vec,
            &DeltaRestriction::Smoothness {
                m: 0.109,
                shape: ShapeRestrictions::default(),
            },
        )?;
        assert_eq!(empty, IdentifiedSet::Empty);

        for &m in &[0.11, 0.15, 0.35] {
            let id = compute_identified_set(
                &input,
                l_vec,
                &DeltaRestriction::Smoothness {
                    m,
                    shape: ShapeRestrictions::default(),
                },
            )?;
            let l_beta: f64 = l_vec
                .iter()
                .zip(&input.beta[3..6])
                .map(|(a, b)| a * b)
                .sum();
            let lin: f64 = (0..3).map(|j| ((j + 1) as f64) * l_vec[j]).sum::<f64>() * input.beta[2];
            let rad: f64 = m
                * (1..=3usize)
                    .map(|k| {
                        (k..=3usize)
                            .map(|t| ((t - k + 1) as f64) * l_vec[t - 1])
                            .sum::<f64>()
                            .abs()
                    })
                    .sum::<f64>();
            match id {
                IdentifiedSet::Interval { lower, upper } => {
                    assert_close(lower, l_beta + lin - rad, 1e-12, "SD lower");
                    assert_close(upper, l_beta + lin + rad, 1e-12, "SD upper");
                }
                IdentifiedSet::Empty => panic!("expected non-empty SD set at M={m}"),
            }
        }
    }
    Ok(())
}

#[test]
fn exact_honest_did_delta_rm_and_sdrm_closed_form_oracle() -> Result<()> {
    let input = make_sample_es_input()?;
    // M_pre = 0.06, M_sd_pre = 0.11
    let l_vec = [0.25, 0.5, 0.25];
    let l_beta: f64 = l_vec
        .iter()
        .zip(&input.beta[3..6])
        .map(|(a, b)| a * b)
        .sum();

    for &m_bar in &[0.0, 0.75, 1.0, 1.5, 2.0] {
        let id_rm = compute_identified_set(
            &input,
            &l_vec,
            &DeltaRestriction::RelativeMagnitude {
                m_bar,
                shape: ShapeRestrictions::default(),
            },
        )?;
        let rm_rad = m_bar
            * 0.06
            * (1..=3usize)
                .map(|k| (k..=3usize).map(|t| l_vec[t - 1]).sum::<f64>().abs())
                .sum::<f64>();
        match id_rm {
            IdentifiedSet::Interval { lower, upper } => {
                assert_close(lower, l_beta - rm_rad, 1e-11, "RM lower");
                assert_close(upper, l_beta + rm_rad, 1e-11, "RM upper");
            }
            IdentifiedSet::Empty => panic!("expected non-empty RM set"),
        }

        let id_sdrm = compute_identified_set(
            &input,
            &l_vec,
            &DeltaRestriction::SecondDiffRelativeMagnitude {
                m_bar,
                shape: ShapeRestrictions::default(),
            },
        )?;
        let id_sd = compute_identified_set(
            &input,
            &l_vec,
            &DeltaRestriction::Smoothness {
                m: m_bar * 0.11,
                shape: ShapeRestrictions::default(),
            },
        )?;
        let m_sd = m_bar * 0.11;
        let lin: f64 = (0..3).map(|j| ((j + 1) as f64) * l_vec[j]).sum::<f64>() * input.beta[2];
        let sd_rad: f64 = m_sd
            * (1..=3usize)
                .map(|k| {
                    (k..=3usize)
                        .map(|t| ((t - k + 1) as f64) * l_vec[t - 1])
                        .sum::<f64>()
                        .abs()
                })
                .sum::<f64>();
        match id_sdrm {
            IdentifiedSet::Interval { lower, upper } => {
                assert_close(lower, l_beta + lin - sd_rad, 1e-11, "SDRM oracle lower");
                assert_close(upper, l_beta + lin + sd_rad, 1e-11, "SDRM oracle upper");
            }
            IdentifiedSet::Empty => panic!("SDRM should always be feasible for m_bar={m_bar}"),
        }

        if m_bar < 1.0 {
            assert_eq!(id_sd, IdentifiedSet::Empty);
        } else {
            match (id_sdrm, id_sd) {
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
                    assert_close(l1, l2, 1e-11, "SDRM vs SD lower");
                    assert_close(u1, u2, 1e-11, "SDRM vs SD upper");
                }
                _ => panic!("expected non-empty SDRM and SD sets for m_bar={m_bar}"),
            }
        }
    }
    Ok(())
}

#[test]
fn exact_honest_did_breakdown_analytical() -> Result<()> {
    // 1 pre-period (beta_{-1} = 0.05), 1 post-period (beta_1 = 0.40):
    // Under Delta^RM(M_bar), M_pre = 0.05, ID set = [0.40 - 0.05*M_bar, 0.40 + 0.05*M_bar].
    // Null = 0.0 => exact M_bar*_ID = 0.40 / 0.05 = 8.0.
    // Under Delta^SD(M), ID set = [0.40 + 0.05 - M, 0.40 + 0.05 + M] = [0.45 - M, 0.45 + M].
    // Null = 0.0 => exact M*_ID = 0.45.
    let input = EventStudyInput {
        beta: vec![0.05, 0.40],
        vcov: Matrix::from_row_major(2, 2, vec![0.0025, 0.0, 0.0, 0.0025])?,
        n_pre: 1,
        n_post: 1,
        event_times: vec![-2, 0],
    };

    let cfg_rm = HonestDidConfig {
        ci_method: ConfidenceSetMethod::IdentifiedSetOnly,
        ..HonestDidConfig::relative_magnitude_default(1, vec![0.0, 1.0])
    };
    let bd_rm = compute_breakdown(&input, &cfg_rm)?;
    assert_close(
        bd_rm.identified_set_breakdown.unwrap_or(f64::NAN),
        8.0,
        1e-10,
        "RM breakdown",
    );

    let cfg_sd = HonestDidConfig {
        ci_method: ConfidenceSetMethod::IdentifiedSetOnly,
        ..HonestDidConfig::smoothness_default(1, vec![0.0, 0.2])
    };
    let bd_sd = compute_breakdown(&input, &cfg_sd)?;
    assert_close(
        bd_sd.identified_set_breakdown.unwrap_or(f64::NAN),
        0.45,
        1e-10,
        "SD breakdown",
    );
    Ok(())
}

#[test]
fn exact_simplex_lp_primal_dual_strong_duality() -> Result<()> {
    // min  2 x0 - 3 x1 + x2
    // s.t. x0 + x1 + x2 = 10
    //      x0 - x1      <= 4
    //           x1 + 2x2 >= 6
    // x0 in [-1, 5], x1 >= 0, x2 free.
    // Optimal occurs at x0 = -1, x1 = 11 => violates x0 <= 5? No, x0=-1, x1=11, x2=0:
    // obj = -2 - 33 + 0 = -35. Check constraints: -1+11+0=10; -1-11=-12<=4; 11+0>=6.
    // Can x1 be even larger with x2 < 0? x2 = 10 - x0 - x1, x1 + 2(10 - x0 - x1) = 20 - 2x0 - x1 >= 6 => x1 <= 14 - 2x0.
    // At x0 = -1: x1 <= 16, x2 = 10 - (-1) - 16 = -5 => obj = 2(-1) - 3(16) + (-5) = -55!
    // Check x0 = 5: x1 <= 4, not better. So x* = (-1, 16, -5), obj* = -55.
    let problem = LpProblem {
        objective: vec![2.0, -3.0, 1.0],
        constraints: Matrix::from_row_major(
            3,
            3,
            vec![1.0, 1.0, 1.0, 1.0, -1.0, 0.0, 0.0, 1.0, 2.0],
        )?,
        rhs: vec![10.0, 4.0, 6.0],
        senses: vec![
            LpConstraintSense::Equal,
            LpConstraintSense::LessEqual,
            LpConstraintSense::GreaterEqual,
        ],
        bounds: vec![
            VarBound::boxed(-1.0, 5.0),
            VarBound::non_negative(),
            VarBound::free(),
        ],
    };
    let sol = solve_lp(&problem, LpOptions::default())?;
    assert_eq!(sol.status, LpStatus::Optimal);
    assert_close(sol.objective, -55.0, 1e-11, "LP objective");
    assert_close(sol.primal[0], -1.0, 1e-11, "x0");
    assert_close(sol.primal[1], 16.0, 1e-11, "x1");
    assert_close(sol.primal[2], -5.0, 1e-11, "x2");
    assert!(sol.primal_residual < 1e-10);
    assert!(sol.dual_residual < 1e-10);
    Ok(())
}

#[test]
fn exact_twoway_fe_and_qr_orthogonal_projection() -> Result<()> {
    // Unbalanced weighted 4x4 panel projected via Schur-complement TwoWayFeProjector.
    let unit_idx = vec![0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3];
    let time_idx = vec![0, 1, 2, 0, 2, 3, 1, 2, 3, 0, 1, 3];
    let weights = vec![1.2, 0.8, 1.5, 2.0, 0.7, 1.1, 1.3, 0.9, 1.4, 0.6, 1.8, 1.0];
    let projector =
        TwoWayFeProjector::new(4, 4, unit_idx.clone(), time_idx.clone(), weights.clone())?;
    assert_eq!(projector.n_components, 1);
    assert_eq!(projector.absorbed_dof, 4 + 4 - 1);

    let v: Vec<f64> = (0..12)
        .map(|i| 1.5 * ((i as f64) + 0.3).sin() + 0.4 * (i as f64))
        .collect();
    let v_tilde = projector.project_vector(&v)?;

    // Exact orthogonality: sum_{t} w_it v_tilde_it == 0 for every unit i and every period t.
    for u in 0..4 {
        let s: f64 = (0..12)
            .filter(|&r| unit_idx[r] == u)
            .map(|r| weights[r] * v_tilde[r])
            .sum();
        assert_close(s, 0.0, 1e-13, &format!("unit {u} weighted residual sum"));
    }
    for t in 0..4 {
        let s: f64 = (0..12)
            .filter(|&r| time_idx[r] == t)
            .map(|r| weights[r] * v_tilde[r])
            .sum();
        assert_close(s, 0.0, 1e-13, &format!("time {t} weighted residual sum"));
    }

    // QR decomposition + bread inverse check: H * (X_perm^T X_perm) == I
    let x = Matrix::from_row_major(
        6,
        3,
        vec![
            1.0, 2.0, -1.0, 1.0, -1.0, 3.0, 1.0, 0.5, 1.5, 1.0, 3.0, 0.2, 1.0, -2.0, -0.5, 1.0,
            1.2, 2.1,
        ],
    )?;
    let qr = QrDecomposition::factorize(&x, None)?;
    assert_eq!(qr.rank, 3);
    let h = qr.bread_inverse()?;
    let mut x_perm_data = vec![0.0_f64; 6 * 3];
    for r in 0..6 {
        for (c_new, &c_orig) in qr.perm.iter().enumerate() {
            x_perm_data[r * 3 + c_new] = x.get(r, c_orig).unwrap_or(0.0);
        }
    }
    let x_perm = Matrix::from_row_major(6, 3, x_perm_data)?;
    let xtx = x_perm.transpose().matmul(&x_perm)?;
    let prod = h.matmul(&xtx)?;
    for i in 0..3 {
        for j in 0..3 {
            let target = if i == j { 1.0 } else { 0.0 };
            assert_close(
                prod.get(i, j).unwrap_or(f64::NAN),
                target,
                1e-12,
                &format!("H*(X_perm^T X_perm)[{i},{j}]"),
            );
        }
    }
    Ok(())
}

// ============================================================================
// 2. Finite-Difference Verification of Derivatives, Influence Functions & Duals
// ============================================================================

#[test]
fn finite_diff_normal_and_student_t_cdf_to_pdf() -> Result<()> {
    // 4th-order central difference at h = 1e-5: O(h^4) truncation error (~1e-20) and
    // low rounding-error amplification (~3e-11 for 2-ULP f64 evaluations).
    let h = 1e-5_f64;
    for &x in &[-4.5, -1.75, 0.0, 0.85, 3.25] {
        let deriv_norm = (-normal_cdf(x + 2.0 * h)? + 8.0 * normal_cdf(x + h)?
            - 8.0 * normal_cdf(x - h)?
            + normal_cdf(x - 2.0 * h)?)
            / (12.0 * h);
        let pdf_norm = normal_pdf(x);
        assert_close(deriv_norm, pdf_norm, 1e-10, &format!("normal_cdf'({x})"));

        for &df in &[2.5, 7.0, 30.0] {
            let deriv_t = (-student_t_cdf(x + 2.0 * h, df)? + 8.0 * student_t_cdf(x + h, df)?
                - 8.0 * student_t_cdf(x - h, df)?
                + student_t_cdf(x - 2.0 * h, df)?)
                / (12.0 * h);
            let pdf_t = student_t_pdf(x, df)?;
            assert_close(deriv_t, pdf_t, 1e-10, &format!("t_cdf'({x}, df={df})"));
        }
    }
    Ok(())
}

#[test]
fn finite_diff_truncated_normal_cdf_derivative() -> Result<()> {
    let h = 1e-6_f64;
    // Test both central and extreme tail regimes (where Mills-ratio / erfcx log-diff activates).
    let cases = [
        (0.0, 1.5, -2.0, 3.0, 0.7),
        (0.0, 1.0, 6.0, 9.0, 7.2),
        (0.0, 1.0, -9.0, -6.0, -7.4),
    ];
    for &(mean, sd, lo, hi, x) in &cases {
        let denom = normal_cdf((hi - mean) / sd)? - normal_cdf((lo - mean) / sd)?;
        let num_deriv = (truncated_normal_cdf(x + h, mean, sd, lo, hi)?
            - truncated_normal_cdf(x - h, mean, sd, lo, hi)?)
            / (2.0 * h);
        // For extreme tails, check relative error against exact analytical truncated density
        let pdf_exact = normal_pdf((x - mean) / sd) / (sd * denom.max(1e-300));
        if denom > 1e-6 {
            assert_close(num_deriv, pdf_exact, 1e-9, &format!("TN_cdf'({x})"));
        } else {
            // In extreme tail, verify log-space monotonicity and positive finite-diff
            let f_lo = truncated_normal_cdf(lo, mean, sd, lo, hi)?;
            let f_x = truncated_normal_cdf(x, mean, sd, lo, hi)?;
            let f_hi = truncated_normal_cdf(hi, mean, sd, lo, hi)?;
            assert_close(f_lo, 0.0, 1e-12, "TN lower endpoint");
            assert_close(f_hi, 1.0, 1e-12, "TN upper endpoint");
            assert!(f_x > 0.0 && f_x < 1.0 && num_deriv > 0.0);
        }
    }
    Ok(())
}

#[test]
fn finite_diff_folded_normal_quantile_implicit_derivative() -> Result<()> {
    let alpha = 0.05;
    let h = 1e-6_f64;
    for &t in &[0.05, 0.5, 1.5, 3.0] {
        let c = folded_normal_quantile(t, alpha)?;
        let mass = normal_cdf(c - t)? - normal_cdf(-c - t)?;
        assert_close(mass, 1.0 - alpha, 1e-12, &format!("folded norm root t={t}"));

        // Implicit differentiation: dc/dt = (phi(c-t) - phi(-c-t)) / (phi(c-t) + phi(-c-t))
        let dc_dt_fd = (folded_normal_quantile(t + h, alpha)?
            - folded_normal_quantile(t - h, alpha)?)
            / (2.0 * h);
        let p1 = normal_pdf(c - t);
        let p2 = normal_pdf(-c - t);
        let dc_dt_exact = (p1 - p2) / (p1 + p2);
        assert_close(dc_dt_fd, dc_dt_exact, 1e-9, &format!("dc/dt at t={t}"));
    }
    Ok(())
}

#[test]
fn finite_diff_sun_abraham_full_if_infinitesimal_jackknife() -> Result<()> {
    let mut rng = Xoshiro256StarStar::seed_from_u64(13579);
    let mut base_obs = Vec::new();
    for u in 0..24usize {
        let uname = format!("u{u:02}");
        let cname = format!("c{:02}", u / 2); // 12 clusters
        let cohort = if u < 8 {
            Some(2i64)
        } else if u < 16 {
            Some(4i64)
        } else {
            None
        };
        let alpha = rng.next_standard_normal();
        for t in 0..=5i64 {
            let d = if cohort.is_some_and(|e| t >= e) {
                1.0
            } else {
                0.0
            };
            let w = 0.7 + 0.5 * ((u + t as usize) % 3) as f64;
            let tau = match cohort {
                Some(2) if t >= 2 => 1.8 + 0.3 * ((t - 2) as f64),
                Some(4) if t >= 4 => 2.7 + 0.2 * ((t - 4) as f64),
                _ => 0.0,
            };
            let y = alpha + 0.2 * (t as f64) + tau + 0.6 * rng.next_standard_normal();
            base_obs.push(obs(&uname, t, y, d, vec![], w, Some(&cname)));
        }
    }

    let panel = PanelData::from_observations(base_obs.clone(), vec![])?;
    let cfg = SunAbrahamConfig {
        variance_method: VarianceMethod::FullInfluenceFunction,
        dof_adjustment: DofAdjustment::Asymptotic,
        ..SunAbrahamConfig::default()
    };
    let res = estimate_sun_abraham(&panel, &cfg)?;
    let l_len = res.event_study.len();

    let eps = 1e-6_f64;
    let mut ij_cov = Matrix::zeros(l_len, l_len);
    let mut psi_g = vec![0.0_f64; l_len];

    for g in 0..12usize {
        let cname = format!("c{g:02}");
        let eval_w = |factor: f64| -> Result<Vec<f64>> {
            let mut pert = base_obs.clone();
            for o in &mut pert {
                if o.cluster_id.as_deref() == Some(cname.as_str()) {
                    o.weight *= factor;
                }
            }
            let p = PanelData::from_observations(pert, vec![])?;
            let r = estimate_sun_abraham(&p, &cfg)?;
            Ok(r.event_study.iter().map(|e| e.estimate).collect())
        };
        let ep = eval_w(1.0 + eps)?;
        let em = eval_w(1.0 - eps)?;
        for h in 0..l_len {
            psi_g[h] = (ep[h] - em[h]) / (2.0 * eps);
        }
        for i in 0..l_len {
            for j in i..l_len {
                let prev = ij_cov.get(i, j).unwrap_or(0.0);
                let val = prev + psi_g[i] * psi_g[j];
                ij_cov.set(i, j, val)?;
                ij_cov.set(j, i, val)?;
            }
        }
    }

    for i in 0..l_len {
        for j in 0..l_len {
            assert_close(
                res.vcov.get(i, j).unwrap_or(f64::NAN),
                ij_cov.get(i, j).unwrap_or(f64::NAN),
                1e-9,
                &format!("SA FullIF vcov[{i},{j}] vs IJ"),
            );
        }
    }
    Ok(())
}

#[test]
fn finite_diff_dcdh_analytical_if_infinitesimal_jackknife() -> Result<()> {
    let mut rng = Xoshiro256StarStar::seed_from_u64(97531);
    let paths: [[f64; 6]; 5] = [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 2.0, 2.0, 2.0],
        [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
    ];
    let mut base_obs = Vec::new();
    for u in 0..20usize {
        let uname = format!("u{u:02}");
        let cname = format!("cl{:02}", u / 2); // 10 clusters
        let alpha = rng.next_standard_normal();
        for (t, &d) in paths[u % 5].iter().enumerate() {
            let w = 0.8 + 0.4 * ((u + t) % 3) as f64;
            let y = alpha + 0.3 * (t as f64) + 2.0 * d + 0.5 * rng.next_standard_normal();
            base_obs.push(obs(&uname, t as i64, y, d, vec![], w, Some(&cname)));
        }
    }
    let panel = PanelData::from_observations(base_obs.clone(), vec![])?;
    let cfg = DcdhConfig {
        n_dynamic_horizons: 2,
        n_placebo_horizons: 1,
        compute_did_m_placebo: true,
        inference: DcdhInference::AnalyticalInfluenceFunction,
        small_cluster_adj: false,
        ..DcdhConfig::default()
    };
    let res = estimate_dcdh(&panel, &cfg)?;
    let vcov_ana = res
        .vcov_analytical
        .as_ref()
        .ok_or(DidimpError::EmptyInput {
            context: "vcov_ana",
        })?;
    let q = vcov_ana.nrows();
    assert_eq!(q, 3);

    let eps = 1e-6_f64;
    let mut ij_cov = Matrix::zeros(q, q);
    let mut ij_dm = 0.0_f64;
    for g in 0..10usize {
        let cname = format!("cl{g:02}");
        let eval_w = |factor: f64| -> Result<(f64, Vec<f64>)> {
            let mut pert = base_obs.clone();
            for o in &mut pert {
                if o.cluster_id.as_deref() == Some(cname.as_str()) {
                    o.weight *= factor;
                }
            }
            let p = PanelData::from_observations(pert, vec![])?;
            let r = estimate_dcdh(&p, &cfg)?;
            let vec_q: Vec<f64> = r
                .placebos
                .iter()
                .chain(r.dynamic.iter())
                .map(|h| h.estimate)
                .collect();
            Ok((r.did_m.estimate, vec_q))
        };
        let (dm_p, vp) = eval_w(1.0 + eps)?;
        let (dm_m, vm) = eval_w(1.0 - eps)?;
        let g_dm = (dm_p - dm_m) / (2.0 * eps);
        ij_dm += g_dm * g_dm;
        for i in 0..q {
            let gi = (vp[i] - vm[i]) / (2.0 * eps);
            for j in i..q {
                let gj = (vp[j] - vm[j]) / (2.0 * eps);
                let val = ij_cov.get(i, j).unwrap_or(0.0) + gi * gj;
                ij_cov.set(i, j, val)?;
                ij_cov.set(j, i, val)?;
            }
        }
    }

    assert_close(
        res.did_m.se_analytical.unwrap_or(f64::NAN),
        ij_dm.sqrt(),
        1e-9,
        "DID_M SE vs IJ",
    );
    for i in 0..q {
        for j in 0..q {
            assert_close(
                vcov_ana.get(i, j).unwrap_or(f64::NAN),
                ij_cov.get(i, j).unwrap_or(f64::NAN),
                1e-9,
                &format!("dCDH vcov[{i},{j}] vs IJ"),
            );
        }
    }
    Ok(())
}

#[test]
fn finite_diff_lp_shadow_prices_rhs_sensitivity() -> Result<()> {
    // Non-degenerate LP where every dual variable is uniquely determined by active constraints.
    // min  3 x0 + 5 x1
    // s.t. 2 x0 + x1 >= 10
    //      x0 + 3 x1 >= 12
    //      x0, x1 >= 0
    // Optimal basis uses both constraints: x0 = 18/5 = 3.6, x1 = 14/5 = 2.8, obj = 24.8.
    let base_rhs = vec![10.0, 12.0];
    let make_prob = |rhs: Vec<f64>| -> Result<LpProblem> {
        Ok(LpProblem {
            objective: vec![3.0, 5.0],
            constraints: Matrix::from_row_major(2, 2, vec![2.0, 1.0, 1.0, 3.0])?,
            rhs,
            senses: vec![
                LpConstraintSense::GreaterEqual,
                LpConstraintSense::GreaterEqual,
            ],
            bounds: vec![VarBound::non_negative(), VarBound::non_negative()],
        })
    };
    let sol = solve_lp(&make_prob(base_rhs.clone())?, LpOptions::default())?;
    assert_eq!(sol.status, LpStatus::Optimal);

    let eps = 1e-4_f64;
    for i in 0..2 {
        let mut r_p = base_rhs.clone();
        let mut r_m = base_rhs.clone();
        r_p[i] += eps;
        r_m[i] -= eps;
        let sp = solve_lp(&make_prob(r_p)?, LpOptions::default())?;
        let sm = solve_lp(&make_prob(r_m)?, LpOptions::default())?;
        let dz_dbi = (sp.objective - sm.objective) / (2.0 * eps);
        assert_close(
            sol.dual[i],
            dz_dbi,
            1e-10,
            &format!("LP shadow price dual[{i}] vs d(obj)/db[{i}]"),
        );
    }
    Ok(())
}

// ============================================================================
// 3. Monte Carlo Unbiasedness & Confidence-Interval Coverage
// ============================================================================

#[test]
fn monte_carlo_sun_abraham_unbiasedness_and_coverage() -> Result<()> {
    // DGP: N = 60 units (60 clusters), T = 7 (0..=6).
    // Cohort 2 (20 units, tau=2.0), Cohort 4 (20 units, tau=4.0), Never (20 units).
    // At l=0: true nu_0 = 0.5*2.0 + 0.5*4.0 = 3.0.
    let reps = 150usize;
    let true_nu0 = 3.0_f64;
    let mut rng = Xoshiro256StarStar::seed_from_u64(202601);
    let mut sum_est = 0.0_f64;
    let mut covered = 0usize;

    let cfg = SunAbrahamConfig {
        min_event_time: Some(-2),
        max_event_time: Some(2),
        variance_method: VarianceMethod::FullInfluenceFunction,
        ..SunAbrahamConfig::default()
    };

    for _ in 0..reps {
        let mut observations = Vec::with_capacity(60 * 7);
        for u in 0..60usize {
            let uname = format!("u{u:02}");
            let cohort = if u < 20 {
                Some(2i64)
            } else if u < 40 {
                Some(4i64)
            } else {
                None
            };
            let alpha = rng.next_standard_normal();
            let cluster_shock = 0.4 * rng.next_standard_normal();
            for t in 0..=6i64 {
                let d = if cohort.is_some_and(|e| t >= e) {
                    1.0
                } else {
                    0.0
                };
                let tau = match cohort {
                    Some(2) if t >= 2 => 2.0,
                    Some(4) if t >= 4 => 4.0,
                    _ => 0.0,
                };
                let eps = cluster_shock + 0.8 * rng.next_standard_normal();
                let y = alpha + 0.3 * (t as f64) + tau + eps;
                observations.push(obs(&uname, t, y, d, vec![], 1.0, Some(&uname)));
            }
        }
        let panel = PanelData::from_observations(observations, vec![])?;
        let res = estimate_sun_abraham(&panel, &cfg)?;
        let e0 = res
            .event_study
            .iter()
            .find(|e| e.event_time == 0)
            .ok_or(DidimpError::EmptyInput { context: "rel 0" })?;
        sum_est += e0.estimate;
        if e0.ci_lower <= true_nu0 && true_nu0 <= e0.ci_upper {
            covered += 1;
        }
    }

    let mean_est = sum_est / (reps as f64);
    let cov_rate = (covered as f64) / (reps as f64);
    assert!(
        (mean_est - true_nu0).abs() < 0.12,
        "MC SA mean_est={mean_est:.4} too far from {true_nu0}"
    );
    assert!(
        (0.88..=0.99).contains(&cov_rate),
        "MC SA 95% coverage={cov_rate:.3} out of [0.88, 0.99]"
    );
    Ok(())
}

#[test]
fn monte_carlo_dcdh_switching_unbiasedness_and_coverage() -> Result<()> {
    // Non-staggered DGP with joiners and leavers, homogeneous effect tau = 2.5, zero pre-trend.
    let reps = 150usize;
    let true_tau = 2.5_f64;
    let mut rng = Xoshiro256StarStar::seed_from_u64(202602);
    let mut sum_dm = 0.0_f64;
    let mut sum_pl = 0.0_f64;
    let mut cov_dm = 0usize;

    let cfg = DcdhConfig {
        n_dynamic_horizons: 1,
        n_placebo_horizons: 1,
        compute_did_m_placebo: true,
        inference: DcdhInference::AnalyticalInfluenceFunction,
        ..DcdhConfig::default()
    };

    for _ in 0..reps {
        let mut observations = Vec::with_capacity(60 * 6);
        for u in 0..60usize {
            let uname = format!("u{u:02}");
            let group = u % 4;
            let alpha = rng.next_standard_normal();
            for t in 0..6i64 {
                let d = match group {
                    0 => 0.0,
                    1 => 1.0,
                    2 => {
                        if (2..=3).contains(&t) {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    _ => {
                        if t >= 3 {
                            0.0
                        } else {
                            1.0
                        }
                    }
                };
                let y = alpha + 0.25 * (t as f64) + true_tau * d + 0.8 * rng.next_standard_normal();
                observations.push(obs(&uname, t, y, d, vec![], 1.0, Some(&uname)));
            }
        }
        let panel = PanelData::from_observations(observations, vec![])?;
        let res = estimate_dcdh(&panel, &cfg)?;
        sum_dm += res.did_m.estimate;
        sum_pl += res.did_m_placebo.as_ref().map_or(0.0, |p| p.estimate);
        if res.did_m.ci_lower <= true_tau && true_tau <= res.did_m.ci_upper {
            cov_dm += 1;
        }
    }

    let mean_dm = sum_dm / (reps as f64);
    let mean_pl = sum_pl / (reps as f64);
    let cov_rate = (cov_dm as f64) / (reps as f64);
    assert!(
        (mean_dm - true_tau).abs() < 0.12,
        "MC dCDH mean_dm={mean_dm:.4} vs {true_tau}"
    );
    assert!(
        mean_pl.abs() < 0.12,
        "MC dCDH mean_pl={mean_pl:.4} should be ~0"
    );
    assert!(
        (0.88..=0.99).contains(&cov_rate),
        "MC dCDH 95% coverage={cov_rate:.3} out of [0.88, 0.99]"
    );
    Ok(())
}

#[test]
fn monte_carlo_honest_did_flci_and_hybrid_arp_coverage() -> Result<()> {
    // True event study: n_pre = 2, n_post = 1, tau_1 = 2.0.
    // Adversarial linear-to-kink parallel-trends violation delta = [-0.04, -0.02, 0.10]:
    // Second diffs: delta_{-2} - 2*delta_{-1} + 0 = -0.04 + 0.04 = 0.0;
    //               delta_{-1} + delta_1 = -0.02 + 0.10 = 0.08 <= M = 0.10 (lies inside Delta^SD(0.10)).
    // Also |delta_1| = 0.10 <= 2.5 * max(|-0.02 - (-0.04)|, |0 - (-0.02)|) = 2.5 * 0.02 = 0.05? Wait:
    // Use delta = [-0.08, -0.04, 0.08]: pre diffs are 0.04, 0.04; post diff = 0.08 <= 2.0 * 0.04 (lies inside Delta^RM(2.0)).
    // Second diffs: -0.08 + 0.08 = 0.0; -0.04 + 0.08 = 0.04 <= M = 0.05 (lies inside Delta^SD(0.05)).
    let true_theta = 2.0_f64;
    let delta = [-0.08_f64, -0.04, 0.08];
    let beta_true = [delta[0], delta[1], true_theta + delta[2]];
    let sd_vec = [0.25_f64, 0.25, 0.30];
    let vcov = Matrix::from_row_major(
        3,
        3,
        vec![
            sd_vec[0] * sd_vec[0],
            0.0,
            0.0,
            0.0,
            sd_vec[1] * sd_vec[1],
            0.0,
            0.0,
            0.0,
            sd_vec[2] * sd_vec[2],
        ],
    )?;

    let reps = 120usize;
    let mut rng = Xoshiro256StarStar::seed_from_u64(202603);
    let mut flci_cov = 0usize;
    let mut arp_cov = 0usize;

    let arp_opts = ArpOptions {
        method: ConfidenceSetMethod::Hybrid,
        alpha: 0.05,
        hybrid_kappa: 0.005,
        hybrid_mc_draws: 200,
        seed: 2023,
        grid_points: 40,
        n_threads: 1,
    };
    let rm_restr = DeltaRestriction::RelativeMagnitude {
        m_bar: 2.0,
        shape: ShapeRestrictions::default(),
    };

    for _ in 0..reps {
        let beta = vec![
            beta_true[0] + sd_vec[0] * rng.next_standard_normal(),
            beta_true[1] + sd_vec[1] * rng.next_standard_normal(),
            beta_true[2] + sd_vec[2] * rng.next_standard_normal(),
        ];
        let input = EventStudyInput {
            beta,
            vcov: vcov.clone(),
            n_pre: 2,
            n_post: 1,
            event_times: vec![-3, -2, 0],
        };
        if let (ConfidenceInterval::Interval { lower, upper }, _) =
            compute_flci(&input, &[1.0], 0.05, 0.05)?
        {
            if lower <= true_theta && true_theta <= upper {
                flci_cov += 1;
            }
        }
        if let ConfidenceInterval::Interval { lower, upper } =
            compute_arp_ci(&input, &[1.0], &rm_restr, &arp_opts)?
        {
            if lower <= true_theta && true_theta <= upper {
                arp_cov += 1;
            }
        }
    }

    let flci_rate = (flci_cov as f64) / (reps as f64);
    let arp_rate = (arp_cov as f64) / (reps as f64);
    assert!(flci_rate >= 0.88, "MC FLCI coverage={flci_rate:.3} < 0.88");
    assert!(
        arp_rate >= 0.88,
        "MC Hybrid ARP coverage={arp_rate:.3} < 0.88"
    );
    Ok(())
}

// ============================================================================
// 4. Numerical Invariance & Multi-Thread Determinism Tests
// ============================================================================

#[test]
fn invariance_sun_abraham_outcome_and_weight_scaling() -> Result<()> {
    let mut rng = Xoshiro256StarStar::seed_from_u64(31415);
    let mut base_obs = Vec::new();
    for u in 0..30usize {
        let uname = format!("u{u:02}");
        let cohort = if u < 10 {
            Some(3i64)
        } else if u < 20 {
            Some(4i64)
        } else {
            None
        };
        let alpha = rng.next_standard_normal();
        for t in 0..=5i64 {
            let d = if cohort.is_some_and(|e| t >= e) {
                1.0
            } else {
                0.0
            };
            let w = 0.5 + ((u + t as usize) % 4) as f64 * 0.5;
            let y = alpha + 0.3 * (t as f64) + 2.2 * d + 0.7 * rng.next_standard_normal();
            base_obs.push(obs(&uname, t, y, d, vec![], w, Some(&uname)));
        }
    }

    let c_y = 3.75_f64;
    let c_w = 17.5_f64;
    let scaled_y: Vec<PanelObservation> = base_obs
        .iter()
        .map(|o| PanelObservation {
            outcome: o.outcome * c_y,
            ..o.clone()
        })
        .collect();
    let scaled_w: Vec<PanelObservation> = base_obs
        .iter()
        .map(|o| PanelObservation {
            weight: o.weight * c_w,
            ..o.clone()
        })
        .collect();

    let cfg = SunAbrahamConfig::default();
    let r0 = estimate_sun_abraham(&PanelData::from_observations(base_obs, vec![])?, &cfg)?;
    let ry = estimate_sun_abraham(&PanelData::from_observations(scaled_y, vec![])?, &cfg)?;
    let rw = estimate_sun_abraham(&PanelData::from_observations(scaled_w, vec![])?, &cfg)?;

    for ((e0, ey), ew) in r0
        .event_study
        .iter()
        .zip(&ry.event_study)
        .zip(&rw.event_study)
    {
        assert_close(ey.estimate, c_y * e0.estimate, 1e-11, "Y-scaled est");
        assert_close(ey.std_error, c_y * e0.std_error, 1e-11, "Y-scaled se");
        assert_close(ey.t_stat, e0.t_stat, 1e-11, "Y-scaled t");
        assert_close(ew.estimate, e0.estimate, 1e-12, "W-scaled est");
        assert_close(ew.std_error, e0.std_error, 1e-12, "W-scaled se");
    }
    Ok(())
}

#[test]
fn invariance_sun_abraham_row_permutation_and_thread_determinism() -> Result<()> {
    let mut rng = Xoshiro256StarStar::seed_from_u64(424242);
    let mut base_obs = Vec::new();
    for u in 0..40usize {
        let uname = format!("u{u:02}");
        let cohort = if u < 12 {
            Some(2i64)
        } else if u < 26 {
            Some(4i64)
        } else {
            None
        };
        let alpha = rng.next_standard_normal();
        for t in 0..=6i64 {
            let d = if cohort.is_some_and(|e| t >= e) {
                1.0
            } else {
                0.0
            };
            let x = 0.4 * (t as f64) + rng.next_standard_normal();
            let y = alpha + 2.0 * d - 0.8 * x + 0.5 * rng.next_standard_normal();
            base_obs.push(obs(&uname, t, y, d, vec![x], 1.0, Some(&uname)));
        }
    }

    // Deterministic Fisher-Yates shuffle of rows
    let mut perm_obs = base_obs.clone();
    for i in (1..perm_obs.len()).rev() {
        let j = rng.gen_range_usize(i + 1);
        perm_obs.swap(i, j);
    }

    let p0 = PanelData::from_observations(base_obs, vec!["x".into()])?;
    let p_perm = PanelData::from_observations(perm_obs, vec!["x".into()])?;

    let r_1t = estimate_sun_abraham(
        &p0,
        &SunAbrahamConfig {
            n_threads: 1,
            variance_method: VarianceMethod::FullInfluenceFunction,
            ..SunAbrahamConfig::default()
        },
    )?;
    let r_4t = estimate_sun_abraham(
        &p_perm,
        &SunAbrahamConfig {
            n_threads: 4,
            variance_method: VarianceMethod::FullInfluenceFunction,
            ..SunAbrahamConfig::default()
        },
    )?;

    for (a, b) in r_1t.event_study.iter().zip(&r_4t.event_study) {
        assert_eq!(a.event_time, b.event_time);
        assert_close(a.estimate, b.estimate, 1e-12, "SA perm+threads est");
        assert_close(a.std_error, b.std_error, 1e-12, "SA perm+threads se");
    }
    for i in 0..r_1t.vcov.nrows() {
        for j in 0..r_1t.vcov.ncols() {
            assert_close(
                r_1t.vcov.get(i, j).unwrap_or(f64::NAN),
                r_4t.vcov.get(i, j).unwrap_or(f64::NAN),
                1e-12,
                &format!("SA vcov[{i},{j}]"),
            );
        }
    }
    Ok(())
}

#[test]
fn invariance_dcdh_scaling_permutation_and_bootstrap_thread_determinism() -> Result<()> {
    let mut rng = Xoshiro256StarStar::seed_from_u64(555666);
    let mut base_obs = Vec::new();
    for u in 0..32usize {
        let uname = format!("u{u:02}");
        let cname = format!("c{:02}", u / 2);
        let group = u % 4;
        let alpha = rng.next_standard_normal();
        for t in 0..6i64 {
            let d = match group {
                0 => 0.0,
                1 => 1.0,
                2 => {
                    if (2..=3).contains(&t) {
                        1.0
                    } else {
                        0.0
                    }
                }
                _ => {
                    if t >= 3 {
                        0.0
                    } else {
                        1.0
                    }
                }
            };
            let w = 0.7 + ((u + t as usize) % 3) as f64 * 0.3;
            let y = alpha + 0.3 * (t as f64) + 2.1 * d + 0.6 * rng.next_standard_normal();
            base_obs.push(obs(&uname, t, y, d, vec![], w, Some(&cname)));
        }
    }

    let mut perm_obs = base_obs.clone();
    for i in (1..perm_obs.len()).rev() {
        let j = rng.gen_range_usize(i + 1);
        perm_obs.swap(i, j);
    }

    let p0 = PanelData::from_observations(base_obs.clone(), vec![])?;
    let p_perm = PanelData::from_observations(perm_obs, vec![])?;
    let p_scaled_y = PanelData::from_observations(
        base_obs
            .iter()
            .map(|o| PanelObservation {
                outcome: o.outcome * 2.5,
                ..o.clone()
            })
            .collect(),
        vec![],
    )?;

    let cfg_1t = DcdhConfig {
        n_dynamic_horizons: 2,
        n_placebo_horizons: 1,
        bootstrap_reps: 80,
        bootstrap_seed: 99,
        n_threads: 1,
        ..DcdhConfig::default()
    };
    let cfg_4t = DcdhConfig {
        n_threads: 4,
        ..cfg_1t.clone()
    };

    let r1 = estimate_dcdh(&p0, &cfg_1t)?;
    let r4 = estimate_dcdh(&p_perm, &cfg_4t)?;
    let ry = estimate_dcdh(&p_scaled_y, &cfg_1t)?;

    // Exact bit-for-bit equality across 1 thread vs 4 threads + shuffled input!
    assert_eq!(r1.did_m.estimate.to_bits(), r4.did_m.estimate.to_bits());
    assert_eq!(
        r1.did_m.se_bootstrap.map(f64::to_bits),
        r4.did_m.se_bootstrap.map(f64::to_bits)
    );
    assert_eq!(
        r1.did_m.se_analytical.map(f64::to_bits),
        r4.did_m.se_analytical.map(f64::to_bits)
    );
    for (a, b) in r1.dynamic.iter().zip(&r4.dynamic) {
        assert_eq!(a.estimate.to_bits(), b.estimate.to_bits());
        assert_eq!(
            a.se_bootstrap.map(f64::to_bits),
            b.se_bootstrap.map(f64::to_bits)
        );
    }

    // Outcome scaling by 2.5 scales estimates and SEs by 2.5.
    assert_close(
        ry.did_m.estimate,
        2.5 * r1.did_m.estimate,
        1e-12,
        "dCDH Y-scale",
    );
    assert_close(
        ry.did_m.se_analytical.unwrap_or(f64::NAN),
        2.5 * r1.did_m.se_analytical.unwrap_or(f64::NAN),
        1e-12,
        "dCDH SE Y-scale",
    );
    Ok(())
}

#[test]
fn invariance_honest_did_scale_equivariance_and_thread_determinism() -> Result<()> {
    let input = make_sample_es_input()?;
    let scale = 4.0_f64;
    let scaled_input = EventStudyInput {
        beta: input.beta.iter().map(|&b| b * scale).collect(),
        vcov: Matrix::from_row_major(
            input.vcov.nrows(),
            input.vcov.ncols(),
            input
                .vcov
                .as_slice()
                .iter()
                .map(|&v| v * scale * scale)
                .collect(),
        )?,
        ..input.clone()
    };

    let cfg_1t = HonestDidConfig {
        n_threads: 1,
        hybrid_mc_draws: 200,
        grid_points: 40,
        ..HonestDidConfig::relative_magnitude_default(3, vec![0.5, 1.0])
    };
    let cfg_4t = HonestDidConfig {
        n_threads: 4,
        ..cfg_1t.clone()
    };

    let r1 = compute_honest_did(&input, &cfg_1t)?;
    let r4 = compute_honest_did(&input, &cfg_4t)?;
    let rs = compute_honest_did(&scaled_input, &cfg_1t)?;

    // Thread determinism
    for (p1, p4) in r1.points.iter().zip(&r4.points) {
        assert_eq!(p1.identified_set, p4.identified_set);
        assert_eq!(p1.confidence_interval, p4.confidence_interval);
    }

    // Scale equivariance under Delta^RM(M_bar)
    for (p1, ps) in r1.points.iter().zip(&rs.points) {
        if let (
            IdentifiedSet::Interval {
                lower: l1,
                upper: u1,
            },
            IdentifiedSet::Interval {
                lower: ls,
                upper: us,
            },
        ) = (p1.identified_set, ps.identified_set)
        {
            assert_close(ls, scale * l1, 1e-11, "scaled RM id lower");
            assert_close(us, scale * u1, 1e-11, "scaled RM id upper");
        }
        if let (
            Some(ConfidenceInterval::Interval {
                lower: l1,
                upper: u1,
            }),
            Some(ConfidenceInterval::Interval {
                lower: ls,
                upper: us,
            }),
        ) = (p1.confidence_interval, ps.confidence_interval)
        {
            assert_close(ls, scale * l1, 1e-5, "scaled RM ci lower");
            assert_close(us, scale * u1, 1e-5, "scaled RM ci upper");
        }
    }
    Ok(())
}

#[test]
fn invariance_panel_unit_label_relabeling() -> Result<()> {
    let mut rng = Xoshiro256StarStar::seed_from_u64(777888);
    let mut obs_a = Vec::new();
    let mut obs_b = Vec::new();
    for u in 0..20usize {
        let name_a = format!("A_{u:02}");
        let name_b = format!("Z_{:02}", 99 - u); // reverses lexicographic ordering
        let cohort = if u < 7 {
            Some(2i64)
        } else if u < 14 {
            Some(4i64)
        } else {
            None
        };
        for t in 0..5i64 {
            let d = if cohort.is_some_and(|e| t >= e) {
                1.0
            } else {
                0.0
            };
            let y =
                (u as f64) * 0.4 + (t as f64) * 0.3 + 1.5 * d + 0.3 * rng.next_standard_normal();
            obs_a.push(obs(&name_a, t, y, d, vec![], 1.0, Some(&name_a)));
            obs_b.push(obs(&name_b, t, y, d, vec![], 1.0, Some(&name_b)));
        }
    }

    let pa = PanelData::from_observations(obs_a, vec![])?;
    let pb = PanelData::from_observations(obs_b, vec![])?;
    let ra = estimate_sun_abraham(&pa, &SunAbrahamConfig::default())?;
    let rb = estimate_sun_abraham(&pb, &SunAbrahamConfig::default())?;
    for (ea, eb) in ra.event_study.iter().zip(&rb.event_study) {
        assert_close(ea.estimate, eb.estimate, 1e-12, "relabel SA est");
        assert_close(ea.std_error, eb.std_error, 1e-12, "relabel SA se");
    }

    let dcdh_cfg = DcdhConfig {
        n_dynamic_horizons: 1,
        n_placebo_horizons: 1,
        inference: DcdhInference::AnalyticalInfluenceFunction,
        ..DcdhConfig::default()
    };
    let da = estimate_dcdh(&pa, &dcdh_cfg)?;
    let db = estimate_dcdh(&pb, &dcdh_cfg)?;
    assert_close(da.did_m.estimate, db.did_m.estimate, 1e-12, "relabel DID_M");
    assert_close(
        da.did_m.se_analytical.unwrap_or(f64::NAN),
        db.did_m.se_analytical.unwrap_or(f64::NAN),
        1e-12,
        "relabel DID_M se",
    );
    Ok(())
}

// ============================================================================
// 5. Edge Cases & Robustness (Zero Panics, Clean Errors)
// ============================================================================

#[test]
fn edge_reject_nan_inf_and_invalid_weights() -> Result<()> {
    assert!(matches!(
        PanelData::from_observations(vec![obs("u", 0, f64::NAN, 0.0, vec![], 1.0, None)], vec![]),
        Err(DidimpError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        PanelData::from_observations(
            vec![obs("u", 0, 1.0, f64::INFINITY, vec![], 1.0, None)],
            vec![]
        ),
        Err(DidimpError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        PanelData::from_observations(
            vec![obs("u", 0, 1.0, 0.0, vec![f64::NEG_INFINITY], 1.0, None)],
            vec!["x".into()]
        ),
        Err(DidimpError::NonFiniteValue { .. })
    ));
    for bad_w in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            PanelData::from_observations(vec![obs("u", 0, 1.0, 0.0, vec![], bad_w, None)], vec![]),
            Err(DidimpError::InvalidWeight { .. })
        ));
    }

    let mut es = make_sample_es_input()?;
    es.beta[0] = f64::NAN;
    assert!(matches!(
        es.validate(),
        Err(DidimpError::NonFiniteValue { .. })
    ));

    let mut es2 = make_sample_es_input()?;
    es2.vcov.set(0, 0, f64::INFINITY)?;
    assert!(matches!(
        es2.validate(),
        Err(DidimpError::NonFiniteValue { .. })
    ));
    Ok(())
}

#[test]
fn edge_reject_empty_and_mismatched_dimensions() -> Result<()> {
    assert!(matches!(
        PanelData::from_observations(vec![], vec![]),
        Err(DidimpError::EmptyInput { .. })
    ));
    assert!(matches!(
        PanelData::from_observations(
            vec![obs("u", 0, 1.0, 0.0, vec![1.0, 2.0], 1.0, None)],
            vec!["x".into()]
        ),
        Err(DidimpError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        PanelData::from_observations(
            vec![
                obs("u", 0, 1.0, 0.0, vec![], 1.0, None),
                obs("u", 0, 2.0, 0.0, vec![], 1.0, None),
            ],
            vec![]
        ),
        Err(DidimpError::DuplicatePanelKey { .. })
    ));
    assert!(matches!(
        Matrix::from_row_major(2, 2, vec![1.0, 2.0, 3.0]),
        Err(DidimpError::DimensionMismatch { .. })
    ));
    Ok(())
}

#[test]
fn edge_sun_abraham_collinear_and_rank_deficient_cells() -> Result<()> {
    // Include perfectly collinear covariates (x2 = 2 * x1) and verify QR drops collinear column cleanly.
    let mut observations = Vec::new();
    for u in 0..16usize {
        let uname = format!("u{u:02}");
        let cohort = if u < 8 { Some(2i64) } else { None };
        for t in 0..5i64 {
            let d = if cohort.is_some_and(|e| t >= e) {
                1.0
            } else {
                0.0
            };
            let x1 = ((u as f64) * 0.3 + (t as f64) * 0.7).cos();
            let x2 = 2.0 * x1; // perfectly collinear!
            let y = (u as f64) + 0.5 * (t as f64) + 3.0 * d + 1.5 * x1;
            observations.push(obs(&uname, t, y, d, vec![x1, x2], 1.0, Some(&uname)));
        }
    }
    let panel = PanelData::from_observations(observations, vec!["x1".into(), "x2".into()])?;
    let res = estimate_sun_abraham(&panel, &SunAbrahamConfig::default())?;
    for e in &res.event_study {
        let target = if e.event_time >= 0 { 3.0 } else { 0.0 };
        assert_close(e.estimate, target, 1e-11, "collinear cov SA estimate");
    }

    // Rank-deficient QR directly drops duplicate column cleanly without panic,
    // while LU on the singular Gram matrix returns SingularMatrix.
    let mat = Matrix::from_row_major(4, 2, vec![1.0, 2.0, 2.0, 4.0, 3.0, 6.0, 4.0, 8.0])?;
    let qr = QrDecomposition::factorize(&mat, None)?;
    assert_eq!(qr.rank, 1);
    let h1 = qr.bread_inverse()?;
    assert_eq!(h1.nrows(), 1);
    let xtx = mat.transpose().matmul(&mat)?;
    assert!(matches!(
        LuDecomposition::factorize(&xtx),
        Err(DidimpError::SingularMatrix { .. })
    ));
    Ok(())
}

#[test]
fn edge_sun_abraham_non_staggered_and_missing_control_errors() -> Result<()> {
    // Switching 1 -> 0 rejected by Sun-Abraham.
    let rev_obs = vec![
        obs("u0", 0, 1.0, 0.0, vec![], 1.0, None),
        obs("u0", 1, 2.0, 1.0, vec![], 1.0, None),
        obs("u0", 2, 1.0, 0.0, vec![], 1.0, None),
        obs("u1", 0, 1.0, 0.0, vec![], 1.0, None),
        obs("u1", 1, 1.5, 0.0, vec![], 1.0, None),
        obs("u1", 2, 2.0, 0.0, vec![], 1.0, None),
    ];
    let p_rev = PanelData::from_observations(rev_obs, vec![])?;
    assert!(matches!(
        estimate_sun_abraham(&p_rev, &SunAbrahamConfig::default()),
        Err(DidimpError::NonStaggeredTreatment { .. })
    ));

    // No never-treated units: NeverTreated errors cleanly, Auto falls back to LastTreated.
    let mut no_never_obs = Vec::new();
    for u in 0..10usize {
        let uname = format!("u{u:02}");
        let cohort = if u < 5 { 2i64 } else { 4i64 };
        for t in 0..6i64 {
            let d = if t >= cohort { 1.0 } else { 0.0 };
            no_never_obs.push(obs(
                &uname,
                t,
                (u as f64) + 0.2 * (t as f64) + 2.0 * d,
                d,
                vec![],
                1.0,
                Some(&uname),
            ));
        }
    }
    let p_nn = PanelData::from_observations(no_never_obs, vec![])?;
    assert!(matches!(
        estimate_sun_abraham(
            &p_nn,
            &SunAbrahamConfig {
                control_cohort: ControlCohort::NeverTreated,
                ..SunAbrahamConfig::default()
            }
        ),
        Err(DidimpError::NoControlCohort { .. })
    ));
    let res_auto = estimate_sun_abraham(&p_nn, &SunAbrahamConfig::default())?;
    assert_eq!(res_auto.diagnostics.control_cohort_used, Some(4));
    Ok(())
}

#[test]
fn edge_sun_abraham_insufficient_dof_and_bad_config() -> Result<()> {
    let mut observations = Vec::new();
    for u in 0..4usize {
        let uname = format!("u{u}");
        let d_fn = |t: i64| if u < 2 && t >= 2 { 1.0 } else { 0.0 };
        for t in 0..4i64 {
            observations.push(obs(
                &uname,
                t,
                (t as f64) + 2.0 * d_fn(t),
                d_fn(t),
                vec![],
                1.0,
                Some("single_cluster"),
            ));
        }
    }
    let panel = PanelData::from_observations(observations, vec![])?;
    assert!(matches!(
        estimate_sun_abraham(&panel, &SunAbrahamConfig::default()),
        Err(DidimpError::InsufficientDegreesOfFreedom { .. })
    ));

    for bad_alpha in [0.0, 1.0, -0.1, f64::NAN] {
        assert!(matches!(
            estimate_sun_abraham(
                &panel,
                &SunAbrahamConfig {
                    alpha: bad_alpha,
                    ..SunAbrahamConfig::default()
                }
            ),
            Err(DidimpError::InvalidConfiguration { .. })
        ));
    }
    assert!(matches!(
        estimate_sun_abraham(
            &panel,
            &SunAbrahamConfig {
                min_event_time: Some(2),
                max_event_time: Some(-1),
                ..SunAbrahamConfig::default()
            }
        ),
        Err(DidimpError::InvalidConfiguration { .. })
    ));
    Ok(())
}

#[test]
fn edge_dcdh_no_valid_switchers_and_single_cluster() -> Result<()> {
    // Pure stayers -> NoValidSwitchers
    let stayer_obs = vec![
        obs("u0", 0, 1.0, 0.0, vec![], 1.0, Some("c0")),
        obs("u0", 1, 2.0, 0.0, vec![], 1.0, Some("c0")),
        obs("u1", 0, 3.0, 1.0, vec![], 1.0, Some("c1")),
        obs("u1", 1, 4.0, 1.0, vec![], 1.0, Some("c1")),
    ];
    let p_stayer = PanelData::from_observations(stayer_obs, vec![])?;
    assert!(matches!(
        estimate_dcdh(
            &p_stayer,
            &DcdhConfig {
                inference: DcdhInference::AnalyticalInfluenceFunction,
                ..DcdhConfig::default()
            }
        ),
        Err(DidimpError::NoValidSwitchers { .. })
    ));

    // Single cluster -> InsufficientDegreesOfFreedom
    let single_cl_obs = vec![
        obs("u0", 0, 1.0, 0.0, vec![], 1.0, Some("same")),
        obs("u0", 1, 3.0, 1.0, vec![], 1.0, Some("same")),
        obs("u1", 0, 2.0, 0.0, vec![], 1.0, Some("same")),
        obs("u1", 1, 2.5, 0.0, vec![], 1.0, Some("same")),
    ];
    let p_cl = PanelData::from_observations(single_cl_obs, vec![])?;
    assert!(matches!(
        estimate_dcdh(
            &p_cl,
            &DcdhConfig {
                inference: DcdhInference::AnalyticalInfluenceFunction,
                ..DcdhConfig::default()
            }
        ),
        Err(DidimpError::InsufficientDegreesOfFreedom { .. })
    ));

    // bootstrap_reps = 1 with bootstrap enabled -> InvalidConfiguration
    assert!(matches!(
        estimate_dcdh(
            &p_stayer,
            &DcdhConfig {
                bootstrap_reps: 1,
                inference: DcdhInference::ClusterBootstrap,
                ..DcdhConfig::default()
            }
        ),
        Err(DidimpError::InvalidConfiguration { .. })
    ));

    // StrictControlMatch vs PreSwitchControl option exercised cleanly
    let mut sw_obs = Vec::new();
    for u in 0..12usize {
        let uname = format!("u{u:02}");
        let d_fn = |t: i64| if u < 4 && t >= 3 { 1.0 } else { 0.0 };
        for t in 0..6i64 {
            sw_obs.push(obs(
                &uname,
                t,
                (u as f64) + 0.2 * (t as f64) + 2.0 * d_fn(t),
                d_fn(t),
                vec![],
                1.0,
                Some(&uname),
            ));
        }
    }
    let p_sw = PanelData::from_observations(sw_obs, vec![])?;
    let r_strict = estimate_dcdh(
        &p_sw,
        &DcdhConfig {
            placebo_control_rule: DcdhPlaceboControlRule::StrictControlMatch,
            inference: DcdhInference::AnalyticalInfluenceFunction,
            ..DcdhConfig::default()
        },
    )?;
    let r_pre = estimate_dcdh(
        &p_sw,
        &DcdhConfig {
            placebo_control_rule: DcdhPlaceboControlRule::PreSwitchControl,
            inference: DcdhInference::AnalyticalInfluenceFunction,
            ..DcdhConfig::default()
        },
    )?;
    assert_close(
        r_strict.did_m.estimate,
        r_pre.did_m.estimate,
        1e-12,
        "DID_M rule",
    );
    Ok(())
}

#[test]
fn edge_honest_did_boundary_and_invalid_inputs() -> Result<()> {
    let input = make_sample_es_input()?;

    // Zero l_vec rejected
    assert!(matches!(
        compute_identified_set(
            &input,
            &[0.0, 0.0, 0.0],
            &DeltaRestriction::RelativeMagnitude {
                m_bar: 1.0,
                shape: ShapeRestrictions::default(),
            }
        ),
        Err(DidimpError::InvalidConfiguration { .. })
    ));

    // Negative M / M_bar rejected
    assert!(matches!(
        compute_identified_set(
            &input,
            &[1.0, 0.0, 0.0],
            &DeltaRestriction::Smoothness {
                m: -0.01,
                shape: ShapeRestrictions::default(),
            }
        ),
        Err(DidimpError::InvalidConfiguration { .. })
    ));

    // FLCI rejected with RelativeMagnitude or asymmetric shape restrictions
    assert!(matches!(
        compute_honest_did(
            &input,
            &HonestDidConfig {
                ci_method: ConfidenceSetMethod::Flci,
                ..HonestDidConfig::relative_magnitude_default(3, vec![1.0])
            }
        ),
        Err(DidimpError::InvalidConfiguration { .. })
    ));
    assert!(matches!(
        compute_honest_did(
            &input,
            &HonestDidConfig {
                shape: ShapeRestrictions {
                    monotonicity: MonotonicityRestriction::Increasing,
                    bias_sign: BiasSignRestriction::None,
                },
                ..HonestDidConfig::smoothness_default(3, vec![0.1])
            }
        ),
        Err(DidimpError::InvalidConfiguration { .. })
    ));

    // Boundary M_bar = 0 gives point identified set [beta_post, beta_post]
    let id0 = compute_identified_set(
        &input,
        &[1.0, 0.0, 0.0],
        &DeltaRestriction::RelativeMagnitude {
            m_bar: 0.0,
            shape: ShapeRestrictions::default(),
        },
    )?;
    match id0 {
        IdentifiedSet::Interval { lower, upper } => {
            assert_close(lower, 0.45, 1e-12, "M_bar=0 lower");
            assert_close(upper, 0.45, 1e-12, "M_bar=0 upper");
        }
        IdentifiedSet::Empty => panic!("M_bar=0 should be non-empty"),
    }

    // Asymmetric vcov rejected cleanly
    let mut bad_es = input;
    bad_es.vcov.set(0, 1, 0.99)?;
    assert!(matches!(
        bad_es.validate(),
        Err(DidimpError::NotPositiveDefinite { .. })
    ));
    Ok(())
}

#[test]
fn edge_lp_infeasible_unbounded_and_degenerate() -> Result<()> {
    // Infeasible LP: x >= 5 and x <= 2
    let inf_prob = LpProblem {
        objective: vec![1.0],
        constraints: Matrix::from_row_major(2, 1, vec![1.0, 1.0])?,
        rhs: vec![5.0, 2.0],
        senses: vec![
            LpConstraintSense::GreaterEqual,
            LpConstraintSense::LessEqual,
        ],
        bounds: vec![VarBound::non_negative()],
    };
    let s_inf = solve_lp(&inf_prob, LpOptions::default())?;
    assert_eq!(s_inf.status, LpStatus::Infeasible);

    // Unbounded LP: min -x0 - x1 s.t. x0 - x1 <= 1, x0, x1 >= 0 (ray (1, 1) feasible & improving)
    let unb_prob = LpProblem {
        objective: vec![-1.0, -1.0],
        constraints: Matrix::from_row_major(1, 2, vec![1.0, -1.0])?,
        rhs: vec![1.0],
        senses: vec![LpConstraintSense::LessEqual],
        bounds: vec![VarBound::non_negative(), VarBound::non_negative()],
    };
    let s_unb = solve_lp(&unb_prob, LpOptions::default())?;
    assert_eq!(s_unb.status, LpStatus::Unbounded);

    // Inverted bound lower > upper returns Infeasible; NaN/infinite bound returns InvalidConfiguration.
    let inverted_bound = LpProblem {
        objective: vec![1.0],
        constraints: Matrix::from_row_major(1, 1, vec![1.0])?,
        rhs: vec![1.0],
        senses: vec![LpConstraintSense::LessEqual],
        bounds: vec![VarBound::boxed(5.0, 2.0)],
    };
    let s_inv = solve_lp(&inverted_bound, LpOptions::default())?;
    assert_eq!(s_inv.status, LpStatus::Infeasible);

    let nan_bound = LpProblem {
        objective: vec![1.0],
        constraints: Matrix::from_row_major(1, 1, vec![1.0])?,
        rhs: vec![1.0],
        senses: vec![LpConstraintSense::LessEqual],
        bounds: vec![VarBound::boxed(f64::NAN, 2.0)],
    };
    assert!(matches!(
        solve_lp(&nan_bound, LpOptions::default()),
        Err(DidimpError::InvalidConfiguration { .. })
    ));
    Ok(())
}

#[test]
fn edge_csv_malformed_and_missing_columns() -> Result<()> {
    // Unterminated quote
    assert!(matches!(
        read_csv_str("a,b\n\"unterminated,1\n", CsvReadOptions::default()),
        Err(DidimpError::ParseError { .. })
    ));
    // Column count mismatch
    assert!(matches!(
        read_csv_str("a,b\n1,2\n3\n", CsvReadOptions::default()),
        Err(DidimpError::ParseError { .. })
    ));
    // Missing column lookup
    let tbl = read_csv_str("unit,year,y\nu1,2020,1.5\n", CsvReadOptions::default())?;
    assert!(matches!(
        tbl.column_f64("missing_col"),
        Err(DidimpError::ParseError { .. })
    ));
    assert!(matches!(
        tbl.column_i64("y"),
        Err(DidimpError::ParseError { .. })
    ));
    Ok(())
}

#[test]
fn edge_tiny_n_and_extreme_parameter_scales() -> Result<()> {
    // Tiny N=2 units, T=3 periods for dCDH and Sun-Abraham.
    let tiny_obs = vec![
        obs("u0", 0, 10.0, 0.0, vec![], 1.0, Some("u0")),
        obs("u0", 1, 11.0, 0.0, vec![], 1.0, Some("u0")),
        obs("u0", 2, 15.0, 1.0, vec![], 1.0, Some("u0")),
        obs("u1", 0, 20.0, 0.0, vec![], 1.0, Some("u1")),
        obs("u1", 1, 21.0, 0.0, vec![], 1.0, Some("u1")),
        obs("u1", 2, 22.0, 0.0, vec![], 1.0, Some("u1")),
    ];
    let panel = PanelData::from_observations(tiny_obs, vec![])?;
    let sa_tiny = estimate_sun_abraham(&panel, &SunAbrahamConfig::default())?;
    // Treated diff (15-11)=4, ctrl diff (22-21)=1 => rel_t=0 est = 3.0
    let e0 = sa_tiny
        .event_study
        .iter()
        .find(|e| e.event_time == 0)
        .ok_or(DidimpError::EmptyInput { context: "rel 0" })?;
    assert_close(e0.estimate, 3.0, 1e-12, "tiny SA rel 0");

    let dc_tiny = estimate_dcdh(
        &panel,
        &DcdhConfig {
            n_dynamic_horizons: 1,
            n_placebo_horizons: 1,
            inference: DcdhInference::AnalyticalInfluenceFunction,
            ..DcdhConfig::default()
        },
    )?;
    assert_close(dc_tiny.did_m.estimate, 3.0, 1e-12, "tiny dCDH DID_M");

    // Extreme tail checks on normal/chi2 special functions (no NaN/Inf/panic)
    for &x in &[-30.0, -10.0, 10.0, 30.0] {
        let c = normal_cdf(x)?;
        assert!(c.is_finite() && (0.0..=1.0).contains(&c));
    }
    let q = normal_quantile(1e-12)?;
    assert!(q.is_finite() && q < -6.0);
    let sf = chi_square_sf(50.0, 3)?;
    let cdf = chi_square_cdf(50.0, 3)?;
    assert_close(sf + cdf, 1.0, 1e-12, "chi2 sf + cdf == 1");

    // Verify Sun-Abraham event times stay strictly ascending and unique across cohorts.
    let times: BTreeSet<i64> = sa_tiny.event_study.iter().map(|e| e.event_time).collect();
    assert_eq!(times.len(), sa_tiny.event_study.len());
    Ok(())
}
