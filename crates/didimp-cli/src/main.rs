//! Zero-dependency production CLI for `didimp-rs`.
//!
//! Provides complete command-line access to:
//! - Sun & Abraham (2021) interaction-weighted (IW) event-study estimator
//! - de Chaisemartin & D'Haultfoeuille (2020/2024) `DID_M`, `DID_M^pl`, `DID_l`, and `DID_l^pl`
//! - Rambachan & Roth (2023) HonestDiD sensitivity bounds (`Delta^SD`, `Delta^RM`, FLCI, ARP)
//!
//! Subcommands:
//! - `estimate`  Run main estimator suite on a panel CSV and emit JSON + elapsed timing
//! - `parity`    Run full reference-parity suite on a parity CSV and emit machine-readable JSON
//! - `bench`     Run cold + warm end-to-end benchmark timings with multi-core `--threads N`
//! - `demo`      Run self-contained synthetic staggered + switching DiD + HonestDiD demo
//! - `sunab`     Run Sun & Abraham (2021) IW event-study estimator
//! - `dcdh`      Run de Chaisemartin & D'Haultfoeuille (2020/2024) estimator
//! - `honestdid` Run Rambachan & Roth (2023) HonestDiD sensitivity analysis

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::thread;
use std::time::Instant;

use didimp_core::{
    compute_arp_ci, compute_breakdown, compute_honest_did, estimate_dcdh, estimate_sun_abraham,
    read_csv, to_json_pretty, AggregateAttEstimate, ArpOptions, BreakdownResult,
    ConfidenceInterval, ConfidenceSetMethod, ControlCohort, CsvReadOptions, DcdhConfig,
    DcdhHorizonEstimate, DcdhInference, DcdhResult, DcdhStaticEstimate, DeltaRestriction,
    DidimpError, DofAdjustment, EventStudyInput, FlciDetails, HonestDidConfig, HonestDidResult,
    IdentifiedSet, InferenceDistribution, JsonValue, Matrix, PanelCsvSchema, PanelData,
    PanelObservation, Result, SensitivityPoint, ShapeRestrictions, SunAbrahamConfig,
    SunAbrahamResult, VarianceMethod, Xoshiro256StarStar,
};

fn print_usage() {
    println!(
        "didimp {} — Pure-Rust Sun-Abraham, dCDH & HonestDiD CLI\n\
         \n\
         USAGE:\n\
         \tdidimp <COMMAND> [OPTIONS]\n\
         \n\
         COMMANDS:\n\
         \testimate    Run estimators on panel CSV and output JSON with elapsed_ms\n\
         \tparity      Run exact parity suite (Sun-Abraham, dCDH, HonestDiD) to JSON\n\
         \tbench       Run cold + warm multi-run timing benchmark and emit median ms\n\
         \tdemo        Run self-contained synthetic staggered & switching example\n\
         \tsunab       Run Sun & Abraham (2021) IW event-study estimator\n\
         \tdcdh        Run de Chaisemartin & D'Haultfoeuille (2020/2024) DID_M / DID_l\n\
         \thonestdid   Run Rambachan & Roth (2023) HonestDiD sensitivity bounds\n\
         \t--help      Print this help message\n\
         \t--version   Print version information\n\
         \n\
         COMMON OPTIONS:\n\
         \t--input <path>             Input panel CSV path\n\
         \t--output <path>            Output JSON path (also prints JSON to stdout)\n\
         \t--threads <N>              Worker threads (0 = hardware parallelism)\n\
         \t--runs <R>                 Warm benchmark runs for `bench` (default: 3)\n\
         \t--method <all|sunab|dcdh>  Estimator selection for estimate/bench (default: all)\n\
         \t--bootstrap-reps <B>       dCDH cluster bootstrap draws (default: 200)\n\
         \t--seed <u64>               Deterministic RNG seed (default: 42)\n\
         \t--alpha <f64>              Significance level in (0, 1) (default: 0.05)\n\
         \t--dynamic <L>              dCDH post-switch dynamic horizons (default: 4)\n\
         \t--placebo <P>              dCDH pre-switch placebo horizons (default: 3)\n\
         \t--ref-period <i64>         Sun-Abraham omitted reference period (default: -1)\n\
         \t--unit-col <name>          Override unit column name\n\
         \t--time-col <name>          Override time column name\n\
         \t--outcome-col <name>       Override outcome column name\n\
         \t--treatment-col <name>     Override treatment column name\n\
         \t--cohort-col <name>        Explicit staggered cohort column name\n\
         \t--weight-col <name>        Observation weight column name\n\
         \t--cluster-col <name>       Variance cluster column name\n\
         \t--covariates <c1,c2,...>   Comma-separated covariate column names",
        env!("CARGO_PKG_VERSION")
    );
}

#[derive(Debug, Clone)]
struct CliOptions {
    input: Option<PathBuf>,
    output: Option<PathBuf>,
    threads: usize,
    runs: usize,
    method: String,
    bootstrap_reps: usize,
    seed: u64,
    alpha: f64,
    n_dynamic: usize,
    n_placebo: usize,
    ref_period: i64,
    mc_draws: usize,
    grid_points: usize,
    unit_col: Option<String>,
    time_col: Option<String>,
    outcome_col: Option<String>,
    treatment_col: Option<String>,
    cohort_col: Option<String>,
    weight_col: Option<String>,
    cluster_col: Option<String>,
    covariates: Vec<String>,
    variance_full_if: bool,
    no_bootstrap: bool,
}

impl Default for CliOptions {
    fn default() -> Self {
        Self {
            input: None,
            output: None,
            threads: 0,
            runs: 3,
            method: "all".to_string(),
            bootstrap_reps: 200,
            seed: 42,
            alpha: 0.05,
            n_dynamic: 4,
            n_placebo: 3,
            ref_period: -1,
            mc_draws: 500,
            grid_points: 60,
            unit_col: None,
            time_col: None,
            outcome_col: None,
            treatment_col: None,
            cohort_col: None,
            weight_col: None,
            cluster_col: None,
            covariates: Vec::new(),
            variance_full_if: false,
            no_bootstrap: false,
        }
    }
}

fn parse_options(args: &[String]) -> Result<CliOptions> {
    let mut opts = CliOptions::default();
    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let next_val = |idx: &mut usize, name: &'static str| -> Result<String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| DidimpError::InvalidConfiguration {
                    parameter: name,
                    reason: format!("missing value for option '--{name}'"),
                })
        };

        match flag {
            "--input" | "-i" => {
                opts.input = Some(PathBuf::from(next_val(&mut i, "input")?));
            }
            "--output" | "-o" => {
                opts.output = Some(PathBuf::from(next_val(&mut i, "output")?));
            }
            "--threads" | "-t" => {
                let raw = next_val(&mut i, "threads")?;
                opts.threads =
                    raw.parse::<usize>()
                        .map_err(|_| DidimpError::InvalidConfiguration {
                            parameter: "threads",
                            reason: format!(
                                "expected non-negative integer for --threads, got '{raw}'"
                            ),
                        })?;
            }
            "--runs" | "-r" => {
                let raw = next_val(&mut i, "runs")?;
                opts.runs =
                    raw.parse::<usize>()
                        .map_err(|_| DidimpError::InvalidConfiguration {
                            parameter: "runs",
                            reason: format!("expected positive integer for --runs, got '{raw}'"),
                        })?;
                if opts.runs == 0 {
                    return Err(DidimpError::InvalidConfiguration {
                        parameter: "runs",
                        reason: "--runs must be >= 1".to_string(),
                    });
                }
            }
            "--method" | "-m" => {
                opts.method = next_val(&mut i, "method")?.to_ascii_lowercase();
            }
            "--bootstrap-reps" | "-b" => {
                let raw = next_val(&mut i, "bootstrap-reps")?;
                opts.bootstrap_reps =
                    raw.parse::<usize>()
                        .map_err(|_| DidimpError::InvalidConfiguration {
                            parameter: "bootstrap-reps",
                            reason: format!("expected integer for --bootstrap-reps, got '{raw}'"),
                        })?;
            }
            "--seed" => {
                let raw = next_val(&mut i, "seed")?;
                opts.seed = raw
                    .parse::<u64>()
                    .map_err(|_| DidimpError::InvalidConfiguration {
                        parameter: "seed",
                        reason: format!("expected u64 for --seed, got '{raw}'"),
                    })?;
            }
            "--alpha" => {
                let raw = next_val(&mut i, "alpha")?;
                opts.alpha = raw
                    .parse::<f64>()
                    .map_err(|_| DidimpError::InvalidConfiguration {
                        parameter: "alpha",
                        reason: format!("expected float for --alpha, got '{raw}'"),
                    })?;
            }
            "--dynamic" => {
                let raw = next_val(&mut i, "dynamic")?;
                opts.n_dynamic =
                    raw.parse::<usize>()
                        .map_err(|_| DidimpError::InvalidConfiguration {
                            parameter: "dynamic",
                            reason: format!("expected integer for --dynamic, got '{raw}'"),
                        })?;
            }
            "--placebo" => {
                let raw = next_val(&mut i, "placebo")?;
                opts.n_placebo =
                    raw.parse::<usize>()
                        .map_err(|_| DidimpError::InvalidConfiguration {
                            parameter: "placebo",
                            reason: format!("expected integer for --placebo, got '{raw}'"),
                        })?;
            }
            "--ref-period" => {
                let raw = next_val(&mut i, "ref-period")?;
                opts.ref_period =
                    raw.parse::<i64>()
                        .map_err(|_| DidimpError::InvalidConfiguration {
                            parameter: "ref-period",
                            reason: format!("expected integer for --ref-period, got '{raw}'"),
                        })?;
            }
            "--mc-draws" => {
                let raw = next_val(&mut i, "mc-draws")?;
                opts.mc_draws =
                    raw.parse::<usize>()
                        .map_err(|_| DidimpError::InvalidConfiguration {
                            parameter: "mc-draws",
                            reason: format!("expected integer for --mc-draws, got '{raw}'"),
                        })?;
            }
            "--grid-points" => {
                let raw = next_val(&mut i, "grid-points")?;
                opts.grid_points =
                    raw.parse::<usize>()
                        .map_err(|_| DidimpError::InvalidConfiguration {
                            parameter: "grid-points",
                            reason: format!("expected integer for --grid-points, got '{raw}'"),
                        })?;
            }
            "--unit-col" => opts.unit_col = Some(next_val(&mut i, "unit-col")?),
            "--time-col" => opts.time_col = Some(next_val(&mut i, "time-col")?),
            "--outcome-col" => opts.outcome_col = Some(next_val(&mut i, "outcome-col")?),
            "--treatment-col" => opts.treatment_col = Some(next_val(&mut i, "treatment-col")?),
            "--cohort-col" => opts.cohort_col = Some(next_val(&mut i, "cohort-col")?),
            "--weight-col" => opts.weight_col = Some(next_val(&mut i, "weight-col")?),
            "--cluster-col" => opts.cluster_col = Some(next_val(&mut i, "cluster-col")?),
            "--covariates" => {
                let raw = next_val(&mut i, "covariates")?;
                opts.covariates = raw
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
            }
            "--full-if" => opts.variance_full_if = true,
            "--no-bootstrap" => opts.no_bootstrap = true,
            other => {
                return Err(DidimpError::InvalidConfiguration {
                    parameter: "option",
                    reason: format!("unrecognized option '{other}' (run `didimp --help`)"),
                });
            }
        }
        i += 1;
    }
    Ok(opts)
}

fn resolved_thread_count(requested: usize) -> usize {
    if requested > 0 {
        requested
    } else {
        thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    }
}

fn find_header(
    headers: &[String],
    override_name: &Option<String>,
    candidates: &[&str],
) -> Option<String> {
    if let Some(name) = override_name {
        return Some(name.clone());
    }
    for &cand in candidates {
        if let Some(h) = headers.iter().find(|h| h.eq_ignore_ascii_case(cand)) {
            return Some(h.clone());
        }
    }
    None
}

fn load_panel_auto(path: &Path, opts: &CliOptions) -> Result<(PanelData, PanelCsvSchema)> {
    let table = read_csv(path, CsvReadOptions::default())?;
    let headers = &table.headers;
    if headers.is_empty() {
        return Err(DidimpError::ParseError {
            line: Some(1),
            message: format!("CSV '{}' has no header row", path.display()),
        });
    }

    let unit_col = find_header(
        headers,
        &opts.unit_col,
        &[
            "unit", "unit_id", "id", "state", "state_id", "entity", "firm", "i",
        ],
    )
    .ok_or_else(|| DidimpError::ParseError {
        line: Some(1),
        message: format!("could not infer unit column from headers {headers:?}; pass --unit-col"),
    })?;

    let time_col = find_header(
        headers,
        &opts.time_col,
        &["time", "year", "period", "t", "quarter", "record_year"],
    )
    .ok_or_else(|| DidimpError::ParseError {
        line: Some(1),
        message: format!("could not infer time column from headers {headers:?}; pass --time-col"),
    })?;

    let outcome_col = find_header(
        headers,
        &opts.outcome_col,
        &[
            "outcome",
            "y",
            "depvar",
            "value",
            "log_outcome",
            "log_spend",
            "medicaid_amount_reimbursed",
            "total_amount_reimbursed",
        ],
    )
    .ok_or_else(|| DidimpError::ParseError {
        line: Some(1),
        message: format!(
            "could not infer outcome column from headers {headers:?}; pass --outcome-col"
        ),
    })?;

    let treatment_col = find_header(
        headers,
        &opts.treatment_col,
        &[
            "treatment",
            "d",
            "treated",
            "treat",
            "post_treat",
            "policy",
            "expanded",
        ],
    )
    .ok_or_else(|| DidimpError::ParseError {
        line: Some(1),
        message: format!(
            "could not infer treatment column from headers {headers:?}; pass --treatment-col"
        ),
    })?;

    let weight_col = find_header(headers, &opts.weight_col, &["weight", "weights", "w"]);
    let cluster_col = find_header(headers, &opts.cluster_col, &["cluster", "cluster_id", "cl"]);

    let schema = PanelCsvSchema {
        unit_col,
        time_col,
        outcome_col,
        treatment_col,
        cohort_col: opts.cohort_col.clone(),
        covariate_cols: opts.covariates.clone(),
        weight_col,
        cluster_col,
    };

    let panel = PanelData::from_csv_table(&table, &schema)?;
    Ok((panel, schema))
}

fn write_json_output(output_path: Option<&Path>, value: &JsonValue) -> Result<()> {
    let pretty = to_json_pretty(value, 2);
    if let Some(path) = output_path {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(path, format!("{pretty}\n"))?;
    }
    println!("{pretty}");
    Ok(())
}

// ============================================================================
// JSON serialization helpers (zero external dependencies)
// ============================================================================

fn opt_f64(v: Option<f64>) -> JsonValue {
    match v {
        Some(x) if x.is_finite() => JsonValue::Float(x),
        _ => JsonValue::Null,
    }
}

fn opt_i64(v: Option<i64>) -> JsonValue {
    match v {
        Some(x) => JsonValue::Int(x),
        None => JsonValue::Null,
    }
}

fn matrix_to_json(m: &Matrix) -> JsonValue {
    let mut rows = Vec::with_capacity(m.nrows());
    for r in 0..m.nrows() {
        let mut row_vals = Vec::with_capacity(m.ncols());
        for c in 0..m.ncols() {
            row_vals.push(JsonValue::Float(m.get(r, c).unwrap_or(0.0)));
        }
        rows.push(JsonValue::Array(row_vals));
    }
    JsonValue::Array(rows)
}

fn panel_meta_to_json(panel: &PanelData, schema: Option<&PanelCsvSchema>) -> JsonValue {
    let meta = panel.metadata();
    let mut fields = vec![
        ("n_obs".to_string(), JsonValue::Int(meta.n_obs as i64)),
        ("n_units".to_string(), JsonValue::Int(meta.n_units as i64)),
        (
            "n_periods".to_string(),
            JsonValue::Int(meta.n_periods as i64),
        ),
        (
            "n_clusters".to_string(),
            JsonValue::Int(meta.n_clusters as i64),
        ),
        (
            "n_covariates".to_string(),
            JsonValue::Int(meta.n_covariates as i64),
        ),
        ("is_balanced".to_string(), JsonValue::Bool(meta.is_balanced)),
        (
            "is_unweighted".to_string(),
            JsonValue::Bool(meta.is_unweighted),
        ),
        ("min_time".to_string(), JsonValue::Int(meta.min_time)),
        ("max_time".to_string(), JsonValue::Int(meta.max_time)),
    ];
    if let Some(s) = schema {
        fields.push((
            "schema".to_string(),
            JsonValue::Object(vec![
                (
                    "unit_col".to_string(),
                    JsonValue::String(s.unit_col.clone()),
                ),
                (
                    "time_col".to_string(),
                    JsonValue::String(s.time_col.clone()),
                ),
                (
                    "outcome_col".to_string(),
                    JsonValue::String(s.outcome_col.clone()),
                ),
                (
                    "treatment_col".to_string(),
                    JsonValue::String(s.treatment_col.clone()),
                ),
            ]),
        ));
    }
    JsonValue::Object(fields)
}

fn agg_att_to_json(att: Option<&AggregateAttEstimate>) -> JsonValue {
    match att {
        None => JsonValue::Null,
        Some(a) => JsonValue::Object(vec![
            ("estimate".to_string(), JsonValue::Float(a.estimate)),
            ("std_error".to_string(), JsonValue::Float(a.std_error)),
            ("t_stat".to_string(), JsonValue::Float(a.t_stat)),
            ("p_value".to_string(), JsonValue::Float(a.p_value)),
            ("ci_lower".to_string(), JsonValue::Float(a.ci_lower)),
            ("ci_upper".to_string(), JsonValue::Float(a.ci_upper)),
        ]),
    }
}

fn sunab_to_json(res: &SunAbrahamResult, include_cells: bool) -> JsonValue {
    let es: Vec<JsonValue> = res
        .event_study
        .iter()
        .map(|e| {
            JsonValue::Object(vec![
                ("event_time".to_string(), JsonValue::Int(e.event_time)),
                ("estimate".to_string(), JsonValue::Float(e.estimate)),
                ("std_error".to_string(), JsonValue::Float(e.std_error)),
                ("t_stat".to_string(), JsonValue::Float(e.t_stat)),
                ("p_value".to_string(), JsonValue::Float(e.p_value)),
                ("ci_lower".to_string(), JsonValue::Float(e.ci_lower)),
                ("ci_upper".to_string(), JsonValue::Float(e.ci_upper)),
                ("n_cohorts".to_string(), JsonValue::Int(e.n_cohorts as i64)),
                ("total_weight".to_string(), JsonValue::Float(e.total_weight)),
            ])
        })
        .collect();

    let covs: Vec<JsonValue> = res
        .covariate_estimates
        .iter()
        .map(|(name, est, se)| {
            JsonValue::Object(vec![
                ("name".to_string(), JsonValue::String(name.clone())),
                ("estimate".to_string(), JsonValue::Float(*est)),
                ("std_error".to_string(), JsonValue::Float(*se)),
            ])
        })
        .collect();

    let d = &res.diagnostics;
    let diag = JsonValue::Object(vec![
        ("n_obs".to_string(), JsonValue::Int(d.n_obs as i64)),
        ("n_units".to_string(), JsonValue::Int(d.n_units as i64)),
        ("n_periods".to_string(), JsonValue::Int(d.n_periods as i64)),
        (
            "n_clusters".to_string(),
            JsonValue::Int(d.n_clusters as i64),
        ),
        (
            "n_always_treated_dropped".to_string(),
            JsonValue::Int(d.n_always_treated_dropped as i64),
        ),
        (
            "n_post_control_obs_dropped".to_string(),
            JsonValue::Int(d.n_post_control_obs_dropped as i64),
        ),
        (
            "control_cohort_used".to_string(),
            opt_i64(d.control_cohort_used),
        ),
        (
            "n_fe_components".to_string(),
            JsonValue::Int(d.n_fe_components as i64),
        ),
        (
            "absorbed_fe_dof".to_string(),
            JsonValue::Int(d.absorbed_fe_dof as i64),
        ),
        (
            "non_nested_fe_dof".to_string(),
            JsonValue::Int(d.non_nested_fe_dof as i64),
        ),
        (
            "design_rank".to_string(),
            JsonValue::Int(d.design_rank as i64),
        ),
        (
            "dof_scale_factor".to_string(),
            JsonValue::Float(d.dof_scale_factor),
        ),
        (
            "n_dropped_cells".to_string(),
            JsonValue::Int(d.dropped_cells.len() as i64),
        ),
    ]);

    let mut fields = vec![
        ("applicable".to_string(), JsonValue::Bool(true)),
        (
            "ref_periods".to_string(),
            JsonValue::Array(res.ref_periods.iter().map(|&r| JsonValue::Int(r)).collect()),
        ),
        (
            "att_overall".to_string(),
            agg_att_to_json(res.att_overall.as_ref()),
        ),
        (
            "att_equal_horizon".to_string(),
            agg_att_to_json(res.att_equal_horizon.as_ref()),
        ),
        ("event_study".to_string(), JsonValue::Array(es)),
        ("covariate_estimates".to_string(), JsonValue::Array(covs)),
        ("vcov".to_string(), matrix_to_json(&res.vcov)),
        ("diagnostics".to_string(), diag),
    ];

    if include_cells {
        let cells: Vec<JsonValue> = res
            .cohort_cells
            .iter()
            .map(|c| {
                JsonValue::Object(vec![
                    ("cohort".to_string(), JsonValue::Int(c.cohort)),
                    ("event_time".to_string(), JsonValue::Int(c.event_time)),
                    ("estimate".to_string(), JsonValue::Float(c.estimate)),
                    ("std_error".to_string(), JsonValue::Float(c.std_error)),
                    ("cohort_share".to_string(), JsonValue::Float(c.cohort_share)),
                    ("cell_weight".to_string(), JsonValue::Float(c.cell_weight)),
                    ("n_obs".to_string(), JsonValue::Int(c.n_obs as i64)),
                ])
            })
            .collect();
        fields.push(("cohort_cells".to_string(), JsonValue::Array(cells)));
    }

    JsonValue::Object(fields)
}

fn dcdh_static_to_json(s: &DcdhStaticEstimate) -> JsonValue {
    let pct = match s.bootstrap_percentile_ci {
        Some((lo, hi)) => JsonValue::Array(vec![JsonValue::Float(lo), JsonValue::Float(hi)]),
        None => JsonValue::Null,
    };
    JsonValue::Object(vec![
        ("estimate".to_string(), JsonValue::Float(s.estimate)),
        ("se_analytical".to_string(), opt_f64(s.se_analytical)),
        ("se_bootstrap".to_string(), opt_f64(s.se_bootstrap)),
        ("joiners_estimate".to_string(), opt_f64(s.joiners_estimate)),
        ("leavers_estimate".to_string(), opt_f64(s.leavers_estimate)),
        ("ci_lower".to_string(), JsonValue::Float(s.ci_lower)),
        ("ci_upper".to_string(), JsonValue::Float(s.ci_upper)),
        ("p_value".to_string(), JsonValue::Float(s.p_value)),
        ("bootstrap_percentile_ci".to_string(), pct),
        (
            "total_switcher_weight".to_string(),
            JsonValue::Float(s.total_switcher_weight),
        ),
        (
            "joiner_weight".to_string(),
            JsonValue::Float(s.joiner_weight),
        ),
        (
            "leaver_weight".to_string(),
            JsonValue::Float(s.leaver_weight),
        ),
        (
            "n_switchers".to_string(),
            JsonValue::Int(s.n_switchers as i64),
        ),
        ("n_stayers".to_string(), JsonValue::Int(s.n_stayers as i64)),
        (
            "n_valid_bootstrap_draws".to_string(),
            JsonValue::Int(s.n_valid_bootstrap_draws as i64),
        ),
    ])
}

fn dcdh_horizon_to_json(h: &DcdhHorizonEstimate) -> JsonValue {
    let pct = match h.bootstrap_percentile_ci {
        Some((lo, hi)) => JsonValue::Array(vec![JsonValue::Float(lo), JsonValue::Float(hi)]),
        None => JsonValue::Null,
    };
    JsonValue::Object(vec![
        ("horizon".to_string(), JsonValue::Int(h.horizon as i64)),
        ("event_time".to_string(), JsonValue::Int(h.event_time)),
        ("is_placebo".to_string(), JsonValue::Bool(h.is_placebo)),
        ("estimate".to_string(), JsonValue::Float(h.estimate)),
        (
            "normalized_estimate".to_string(),
            opt_f64(h.normalized_estimate),
        ),
        (
            "mean_instantaneous_dose".to_string(),
            JsonValue::Float(h.mean_instantaneous_dose),
        ),
        (
            "mean_cumulative_dose".to_string(),
            JsonValue::Float(h.mean_cumulative_dose),
        ),
        ("se_analytical".to_string(), opt_f64(h.se_analytical)),
        ("se_bootstrap".to_string(), opt_f64(h.se_bootstrap)),
        ("ci_lower".to_string(), JsonValue::Float(h.ci_lower)),
        ("ci_upper".to_string(), JsonValue::Float(h.ci_upper)),
        ("p_value".to_string(), JsonValue::Float(h.p_value)),
        ("bootstrap_percentile_ci".to_string(), pct),
        (
            "n_switchers".to_string(),
            JsonValue::Int(h.n_switchers as i64),
        ),
        ("n_joiners".to_string(), JsonValue::Int(h.n_joiners as i64)),
        ("n_leavers".to_string(), JsonValue::Int(h.n_leavers as i64)),
        (
            "total_switcher_weight".to_string(),
            JsonValue::Float(h.total_switcher_weight),
        ),
        (
            "n_valid_bootstrap_draws".to_string(),
            JsonValue::Int(h.n_valid_bootstrap_draws as i64),
        ),
    ])
}

fn dcdh_to_json(res: &DcdhResult) -> JsonValue {
    let d = &res.diagnostics;
    let wald = match &res.joint_placebo_test {
        Some(w) => JsonValue::Object(vec![
            ("statistic".to_string(), JsonValue::Float(w.statistic)),
            ("df".to_string(), JsonValue::Int(w.df as i64)),
            ("p_value".to_string(), JsonValue::Float(w.p_value)),
        ]),
        None => JsonValue::Null,
    };
    JsonValue::Object(vec![
        ("applicable".to_string(), JsonValue::Bool(true)),
        ("did_m".to_string(), dcdh_static_to_json(&res.did_m)),
        (
            "did_m_placebo".to_string(),
            match &res.did_m_placebo {
                Some(p) => dcdh_static_to_json(p),
                None => JsonValue::Null,
            },
        ),
        (
            "placebos".to_string(),
            JsonValue::Array(res.placebos.iter().map(dcdh_horizon_to_json).collect()),
        ),
        (
            "dynamic".to_string(),
            JsonValue::Array(res.dynamic.iter().map(dcdh_horizon_to_json).collect()),
        ),
        ("joint_placebo_test".to_string(), wald),
        (
            "vcov_analytical".to_string(),
            match &res.vcov_analytical {
                Some(m) => matrix_to_json(m),
                None => JsonValue::Null,
            },
        ),
        (
            "vcov_bootstrap".to_string(),
            match &res.vcov_bootstrap {
                Some(m) => matrix_to_json(m),
                None => JsonValue::Null,
            },
        ),
        (
            "diagnostics".to_string(),
            JsonValue::Object(vec![
                ("n_obs".to_string(), JsonValue::Int(d.n_obs as i64)),
                ("n_units".to_string(), JsonValue::Int(d.n_units as i64)),
                ("n_periods".to_string(), JsonValue::Int(d.n_periods as i64)),
                (
                    "n_clusters".to_string(),
                    JsonValue::Int(d.n_clusters as i64),
                ),
                (
                    "n_treatment_levels".to_string(),
                    JsonValue::Int(d.n_treatment_levels as i64),
                ),
                (
                    "n_never_switchers".to_string(),
                    JsonValue::Int(d.n_never_switchers as i64),
                ),
                (
                    "n_first_switch_joiners".to_string(),
                    JsonValue::Int(d.n_first_switch_joiners as i64),
                ),
                (
                    "n_first_switch_leavers".to_string(),
                    JsonValue::Int(d.n_first_switch_leavers as i64),
                ),
                (
                    "n_multi_switch_units".to_string(),
                    JsonValue::Int(d.n_multi_switch_units as i64),
                ),
                (
                    "bootstrap_reps".to_string(),
                    JsonValue::Int(d.bootstrap_reps as i64),
                ),
                (
                    "threads_used".to_string(),
                    JsonValue::Int(d.threads_used as i64),
                ),
            ]),
        ),
    ])
}

fn id_set_to_json(id_set: IdentifiedSet) -> JsonValue {
    match id_set {
        IdentifiedSet::Empty => {
            JsonValue::Object(vec![("empty".to_string(), JsonValue::Bool(true))])
        }
        IdentifiedSet::Interval { lower, upper } => JsonValue::Object(vec![
            ("empty".to_string(), JsonValue::Bool(false)),
            ("lower".to_string(), JsonValue::Float(lower)),
            ("upper".to_string(), JsonValue::Float(upper)),
        ]),
    }
}

fn ci_to_json(ci: Option<ConfidenceInterval>) -> JsonValue {
    match ci {
        None => JsonValue::Null,
        Some(ConfidenceInterval::Empty) => {
            JsonValue::Object(vec![("empty".to_string(), JsonValue::Bool(true))])
        }
        Some(ConfidenceInterval::Interval { lower, upper }) => JsonValue::Object(vec![
            ("empty".to_string(), JsonValue::Bool(false)),
            ("lower".to_string(), JsonValue::Float(lower)),
            ("upper".to_string(), JsonValue::Float(upper)),
        ]),
    }
}

fn flci_to_json(det: Option<&FlciDetails>) -> JsonValue {
    match det {
        None => JsonValue::Null,
        Some(f) => JsonValue::Object(vec![
            ("center".to_string(), JsonValue::Float(f.center)),
            ("half_length".to_string(), JsonValue::Float(f.half_length)),
            ("std_error".to_string(), JsonValue::Float(f.std_error)),
            (
                "worst_case_bias".to_string(),
                JsonValue::Float(f.worst_case_bias),
            ),
            (
                "optimal_weights".to_string(),
                JsonValue::Array(
                    f.optimal_weights
                        .iter()
                        .map(|&v| JsonValue::Float(v))
                        .collect(),
                ),
            ),
        ]),
    }
}

fn breakdown_to_json(bd: Option<BreakdownResult>) -> JsonValue {
    match bd {
        None => JsonValue::Null,
        Some(b) => JsonValue::Object(vec![
            ("null_value".to_string(), JsonValue::Float(b.null_value)),
            (
                "identified_set_breakdown".to_string(),
                opt_f64(b.identified_set_breakdown),
            ),
            (
                "confidence_set_breakdown".to_string(),
                opt_f64(b.confidence_set_breakdown),
            ),
        ]),
    }
}

fn sensitivity_point_to_json(p: &SensitivityPoint) -> JsonValue {
    JsonValue::Object(vec![
        ("param".to_string(), JsonValue::Float(p.param)),
        (
            "identified_set".to_string(),
            id_set_to_json(p.identified_set),
        ),
        (
            "confidence_interval".to_string(),
            ci_to_json(p.confidence_interval),
        ),
        (
            "flci_details".to_string(),
            flci_to_json(p.flci_details.as_ref()),
        ),
    ])
}

fn honest_did_to_json(res: &HonestDidResult) -> JsonValue {
    JsonValue::Object(vec![
        (
            "original_estimate".to_string(),
            JsonValue::Float(res.original_estimate),
        ),
        ("original_se".to_string(), JsonValue::Float(res.original_se)),
        (
            "original_ci".to_string(),
            JsonValue::Array(vec![
                JsonValue::Float(res.original_ci.0),
                JsonValue::Float(res.original_ci.1),
            ]),
        ),
        (
            "points".to_string(),
            JsonValue::Array(res.points.iter().map(sensitivity_point_to_json).collect()),
        ),
        ("breakdown".to_string(), breakdown_to_json(res.breakdown)),
    ])
}

/// Extracts a clean uniformly-spaced contiguous EventStudyInput window around `ref_t`
/// (capped to `max_pre` pre-periods and `max_post` post-periods) from a `SunAbrahamResult`.
fn extract_honest_window_from_sunab(
    res: &SunAbrahamResult,
    max_pre: usize,
    max_post: usize,
) -> Option<EventStudyInput> {
    if res.ref_periods.len() != 1 {
        return None;
    }
    let ref_t = res.ref_periods[0];
    let mut pre_indices: Vec<usize> = Vec::new();
    let mut post_indices: Vec<usize> = Vec::new();

    // Collect contiguous pre periods going backwards from ref_t - 1.
    let mut expected_t = ref_t - 1;
    while pre_indices.len() < max_pre {
        if let Some(pos) = res
            .event_study
            .iter()
            .position(|e| e.event_time == expected_t)
        {
            pre_indices.push(pos);
            expected_t -= 1;
        } else {
            break;
        }
    }
    pre_indices.reverse();

    // Collect contiguous post periods going forwards from ref_t + 1.
    let mut expected_t = ref_t + 1;
    while post_indices.len() < max_post {
        if let Some(pos) = res
            .event_study
            .iter()
            .position(|e| e.event_time == expected_t)
        {
            post_indices.push(pos);
            expected_t += 1;
        } else {
            break;
        }
    }

    if pre_indices.is_empty() || post_indices.is_empty() {
        return None;
    }

    let n_pre = pre_indices.len();
    let n_post = post_indices.len();
    let order: Vec<usize> = pre_indices.into_iter().chain(post_indices).collect();
    let total = order.len();
    let mut beta = Vec::with_capacity(total);
    let mut event_times = Vec::with_capacity(total);
    for &idx in &order {
        beta.push(res.event_study[idx].estimate);
        event_times.push(res.event_study[idx].event_time);
    }
    let mut vcov = Matrix::zeros(total, total);
    for (r, &i) in order.iter().enumerate() {
        for (c, &j) in order.iter().enumerate() {
            let val = res.vcov.get(i, j).unwrap_or(0.0);
            let _ = vcov.set(r, c, val);
        }
    }
    let input = EventStudyInput {
        beta,
        vcov,
        n_pre,
        n_post,
        event_times,
    };
    input.validate().ok().map(|()| input)
}

struct HonestSuiteOutput {
    sd: HonestDidResult,
    rm: HonestDidResult,
    cond_cis: Option<Vec<(f64, ConfidenceInterval)>>,
}

#[allow(clippy::too_many_arguments)]
fn run_honest_suite_on_input(
    input: &EventStudyInput,
    alpha: f64,
    mc_draws: usize,
    grid_points: usize,
    seed: u64,
    n_threads: usize,
    include_conditional: bool,
    include_rm_ci_breakdown: bool,
) -> Result<HonestSuiteOutput> {
    let mut sd_cfg =
        HonestDidConfig::smoothness_default(input.n_post, vec![0.0, 0.02, 0.05, 0.10, 0.20]);
    sd_cfg.alpha = alpha;
    sd_cfg.seed = seed;
    sd_cfg.n_threads = n_threads;
    let sd_res = compute_honest_did(input, &sd_cfg)?;

    let mut rm_cfg =
        HonestDidConfig::relative_magnitude_default(input.n_post, vec![0.0, 0.5, 1.0, 1.5, 2.0]);
    rm_cfg.alpha = alpha;
    rm_cfg.hybrid_kappa = alpha / 10.0;
    rm_cfg.hybrid_mc_draws = mc_draws;
    rm_cfg.grid_points = grid_points;
    rm_cfg.seed = seed;
    rm_cfg.n_threads = n_threads;
    rm_cfg.compute_breakdown = include_rm_ci_breakdown;
    let mut rm_res = compute_honest_did(input, &rm_cfg)?;
    if !include_rm_ci_breakdown {
        let mut rm_bd_cfg = rm_cfg.clone();
        rm_bd_cfg.ci_method = ConfidenceSetMethod::IdentifiedSetOnly;
        rm_res.breakdown = Some(compute_breakdown(input, &rm_bd_cfg)?);
    }

    let cond_cis = if include_conditional {
        let arp_cond = ArpOptions {
            method: ConfidenceSetMethod::Conditional,
            alpha,
            hybrid_kappa: alpha / 10.0,
            hybrid_mc_draws: mc_draws,
            seed,
            grid_points,
            n_threads,
        };
        let mut out = Vec::new();
        for &m_bar in &[0.5, 1.0] {
            let ci = compute_arp_ci(
                input,
                &rm_cfg.l_vec,
                &DeltaRestriction::RelativeMagnitude {
                    m_bar,
                    shape: ShapeRestrictions::default(),
                },
                &arp_cond,
            )?;
            out.push((m_bar, ci));
        }
        Some(out)
    } else {
        None
    };

    Ok(HonestSuiteOutput {
        sd: sd_res,
        rm: rm_res,
        cond_cis,
    })
}

struct PipelineRun {
    sun_abraham: Option<SunAbrahamResult>,
    sun_abraham_note: Option<String>,
    sun_abraham_ms: f64,
    dcdh: Option<DcdhResult>,
    dcdh_note: Option<String>,
    dcdh_ms: f64,
    honest_source: Option<String>,
    honest_sd: Option<HonestDidResult>,
    honest_rm: Option<HonestDidResult>,
    honest_ms: f64,
    elapsed_ms: f64,
}

fn run_pipeline(panel: &PanelData, opts: &CliOptions) -> Result<PipelineRun> {
    let t_total = Instant::now();
    let run_sa = opts.method == "all" || opts.method == "sunab";
    let run_dcdh = opts.method == "all" || opts.method == "dcdh";

    let mut sun_abraham = None;
    let mut sun_abraham_note = None;
    let mut sun_abraham_ms = 0.0_f64;

    if run_sa {
        let t0 = Instant::now();
        let sa_cfg = SunAbrahamConfig {
            control_cohort: ControlCohort::Auto,
            ref_periods: vec![opts.ref_period],
            variance_method: if opts.variance_full_if {
                VarianceMethod::FullInfluenceFunction
            } else {
                VarianceMethod::PlugInCluster
            },
            dof_adjustment: DofAdjustment::NestedSmallSample,
            inference_distribution: InferenceDistribution::StudentT,
            alpha: opts.alpha,
            n_threads: opts.threads,
            ..SunAbrahamConfig::default()
        };
        match estimate_sun_abraham(panel, &sa_cfg) {
            Ok(res) => sun_abraham = Some(res),
            Err(err) if opts.method == "all" => {
                sun_abraham_note = Some(err.to_string());
            }
            Err(err) => return Err(err),
        }
        sun_abraham_ms = t0.elapsed().as_secs_f64() * 1000.0;
    }

    let mut dcdh = None;
    let mut dcdh_note = None;
    let mut dcdh_ms = 0.0_f64;

    if run_dcdh {
        let t0 = Instant::now();
        let inference = if opts.no_bootstrap || opts.bootstrap_reps < 2 {
            DcdhInference::AnalyticalInfluenceFunction
        } else {
            DcdhInference::Both
        };
        let dcdh_cfg = DcdhConfig {
            n_dynamic_horizons: opts.n_dynamic,
            n_placebo_horizons: opts.n_placebo,
            compute_did_m_placebo: true,
            inference,
            bootstrap_reps: opts.bootstrap_reps,
            bootstrap_seed: opts.seed,
            n_threads: opts.threads,
            alpha: opts.alpha,
            ..DcdhConfig::default()
        };
        match estimate_dcdh(panel, &dcdh_cfg) {
            Ok(res) => dcdh = Some(res),
            Err(err) if opts.method == "all" && sun_abraham.is_some() => {
                dcdh_note = Some(err.to_string());
            }
            Err(err) => return Err(err),
        }
        dcdh_ms = t0.elapsed().as_secs_f64() * 1000.0;
    }

    let mut honest_source = None;
    let mut honest_sd = None;
    let mut honest_rm = None;
    let mut honest_ms = 0.0_f64;

    let es_input = if let Some(ref sa) = sun_abraham {
        extract_honest_window_from_sunab(sa, 3, 3).map(|es| ("sun_abraham".to_string(), es))
    } else if let Some(ref dc) = dcdh {
        EventStudyInput::from_dcdh(dc, false)
            .ok()
            .map(|es| ("dcdh".to_string(), es))
    } else {
        None
    };

    if let Some((src, es)) = es_input {
        let t0 = Instant::now();
        let suite = run_honest_suite_on_input(
            &es,
            opts.alpha,
            opts.mc_draws,
            opts.grid_points,
            opts.seed,
            opts.threads,
            false,
            false,
        )?;
        honest_ms = t0.elapsed().as_secs_f64() * 1000.0;
        honest_source = Some(src);
        honest_sd = Some(suite.sd);
        honest_rm = Some(suite.rm);
    }

    let elapsed_ms = t_total.elapsed().as_secs_f64() * 1000.0;
    Ok(PipelineRun {
        sun_abraham,
        sun_abraham_note,
        sun_abraham_ms,
        dcdh,
        dcdh_note,
        dcdh_ms,
        honest_source,
        honest_sd,
        honest_rm,
        honest_ms,
        elapsed_ms,
    })
}

// ============================================================================
// Subcommand implementations
// ============================================================================

fn cmd_estimate(args: &[String], forced_method: Option<&str>) -> Result<()> {
    let mut opts = parse_options(args)?;
    if let Some(m) = forced_method {
        opts.method = m.to_string();
    }
    let input_path = opts
        .input
        .clone()
        .ok_or_else(|| DidimpError::InvalidConfiguration {
            parameter: "input",
            reason: "estimate requires --input <csv>".to_string(),
        })?;

    let t_load = Instant::now();
    let (panel, schema) = load_panel_auto(&input_path, &opts)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let run = run_pipeline(&panel, &opts)?;
    let total_ms = load_ms + run.elapsed_ms;

    let sa_json = match &run.sun_abraham {
        Some(res) => sunab_to_json(res, false),
        None => JsonValue::Object(vec![
            ("applicable".to_string(), JsonValue::Bool(false)),
            (
                "reason".to_string(),
                JsonValue::String(
                    run.sun_abraham_note
                        .unwrap_or_else(|| "not requested".to_string()),
                ),
            ),
        ]),
    };

    let dcdh_json = match &run.dcdh {
        Some(res) => dcdh_to_json(res),
        None => JsonValue::Object(vec![
            ("applicable".to_string(), JsonValue::Bool(false)),
            (
                "reason".to_string(),
                JsonValue::String(run.dcdh_note.unwrap_or_else(|| "not requested".to_string())),
            ),
        ]),
    };

    let honest_json = match (&run.honest_source, &run.honest_sd, &run.honest_rm) {
        (Some(src), Some(sd), Some(rm)) => JsonValue::Object(vec![
            ("source".to_string(), JsonValue::String(src.clone())),
            ("smoothness_sd".to_string(), honest_did_to_json(sd)),
            ("relative_magnitude_rm".to_string(), honest_did_to_json(rm)),
        ]),
        _ => JsonValue::Null,
    };

    let payload = JsonValue::Object(vec![
        (
            "command".to_string(),
            JsonValue::String(forced_method.unwrap_or("estimate").to_string()),
        ),
        (
            "input".to_string(),
            JsonValue::String(input_path.display().to_string()),
        ),
        (
            "threads_requested".to_string(),
            JsonValue::Int(opts.threads as i64),
        ),
        (
            "threads_resolved".to_string(),
            JsonValue::Int(resolved_thread_count(opts.threads) as i64),
        ),
        (
            "panel".to_string(),
            panel_meta_to_json(&panel, Some(&schema)),
        ),
        ("load_ms".to_string(), JsonValue::Float(load_ms)),
        ("elapsed_ms".to_string(), JsonValue::Float(run.elapsed_ms)),
        ("total_ms".to_string(), JsonValue::Float(total_ms)),
        (
            "component_ms".to_string(),
            JsonValue::Object(vec![
                (
                    "sun_abraham".to_string(),
                    JsonValue::Float(run.sun_abraham_ms),
                ),
                ("dcdh".to_string(), JsonValue::Float(run.dcdh_ms)),
                ("honest_did".to_string(), JsonValue::Float(run.honest_ms)),
            ]),
        ),
        ("sun_abraham".to_string(), sa_json),
        ("dcdh".to_string(), dcdh_json),
        ("honest_did".to_string(), honest_json),
    ]);

    write_json_output(opts.output.as_deref(), &payload)
}

fn cmd_honestdid(args: &[String]) -> Result<()> {
    let opts = parse_options(args)?;
    let input_path = opts
        .input
        .clone()
        .ok_or_else(|| DidimpError::InvalidConfiguration {
            parameter: "input",
            reason: "honestdid requires --input <csv>".to_string(),
        })?;

    let t0 = Instant::now();
    let (panel, schema) = load_panel_auto(&input_path, &opts)?;

    // Build EventStudyInput from Sun-Abraham (if staggered) or fall back to dCDH.
    let sa_cfg = SunAbrahamConfig {
        ref_periods: vec![opts.ref_period],
        alpha: opts.alpha,
        n_threads: opts.threads,
        ..SunAbrahamConfig::default()
    };
    let (source, es) = match estimate_sun_abraham(&panel, &sa_cfg) {
        Ok(sa) => {
            let es = extract_honest_window_from_sunab(&sa, 4, 4).ok_or_else(|| {
                DidimpError::InvalidConfiguration {
                    parameter: "event_study",
                    reason: "Sun-Abraham produced fewer than 1 pre and 1 post contiguous horizon"
                        .to_string(),
                }
            })?;
            ("sun_abraham".to_string(), es)
        }
        Err(_) => {
            let dcdh_cfg = DcdhConfig {
                n_dynamic_horizons: opts.n_dynamic,
                n_placebo_horizons: opts.n_placebo,
                inference: DcdhInference::AnalyticalInfluenceFunction,
                n_threads: opts.threads,
                alpha: opts.alpha,
                ..DcdhConfig::default()
            };
            let dc = estimate_dcdh(&panel, &dcdh_cfg)?;
            let es = EventStudyInput::from_dcdh(&dc, false)?;
            ("dcdh".to_string(), es)
        }
    };

    let suite = run_honest_suite_on_input(
        &es,
        opts.alpha,
        opts.mc_draws,
        opts.grid_points,
        opts.seed,
        opts.threads,
        true,
        true,
    )?;
    let (sd_res, rm_res, cond_cis) = (suite.sd, suite.rm, suite.cond_cis);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let cond_json = match cond_cis {
        Some(list) => JsonValue::Array(
            list.into_iter()
                .map(|(m_bar, ci)| {
                    JsonValue::Object(vec![
                        ("m_bar".to_string(), JsonValue::Float(m_bar)),
                        ("confidence_interval".to_string(), ci_to_json(Some(ci))),
                    ])
                })
                .collect(),
        ),
        None => JsonValue::Null,
    };

    let payload = JsonValue::Object(vec![
        (
            "command".to_string(),
            JsonValue::String("honestdid".to_string()),
        ),
        (
            "input".to_string(),
            JsonValue::String(input_path.display().to_string()),
        ),
        ("source".to_string(), JsonValue::String(source)),
        (
            "panel".to_string(),
            panel_meta_to_json(&panel, Some(&schema)),
        ),
        (
            "event_study_input".to_string(),
            JsonValue::Object(vec![
                ("n_pre".to_string(), JsonValue::Int(es.n_pre as i64)),
                ("n_post".to_string(), JsonValue::Int(es.n_post as i64)),
                (
                    "event_times".to_string(),
                    JsonValue::Array(es.event_times.iter().map(|&t| JsonValue::Int(t)).collect()),
                ),
                (
                    "beta".to_string(),
                    JsonValue::Array(es.beta.iter().map(|&b| JsonValue::Float(b)).collect()),
                ),
                ("vcov".to_string(), matrix_to_json(&es.vcov)),
            ]),
        ),
        ("elapsed_ms".to_string(), JsonValue::Float(elapsed_ms)),
        ("smoothness_sd".to_string(), honest_did_to_json(&sd_res)),
        (
            "relative_magnitude_rm".to_string(),
            honest_did_to_json(&rm_res),
        ),
        ("conditional_arp_rm".to_string(), cond_json),
    ]);

    write_json_output(opts.output.as_deref(), &payload)
}

fn cmd_parity(args: &[String]) -> Result<()> {
    let opts = parse_options(args)?;
    let input_path = opts
        .input
        .clone()
        .ok_or_else(|| DidimpError::InvalidConfiguration {
            parameter: "input",
            reason: "parity requires --input <csv>".to_string(),
        })?;

    let t_total = Instant::now();
    let (panel, schema) = load_panel_auto(&input_path, &opts)?;

    // 1. Sun & Abraham (2021) parity suite across DOF & variance conventions.
    let sa_base = SunAbrahamConfig {
        control_cohort: ControlCohort::Auto,
        ref_periods: vec![opts.ref_period],
        alpha: opts.alpha,
        n_threads: opts.threads,
        ..SunAbrahamConfig::default()
    };
    let sa_plug_nested = estimate_sun_abraham(
        &panel,
        &SunAbrahamConfig {
            variance_method: VarianceMethod::PlugInCluster,
            dof_adjustment: DofAdjustment::NestedSmallSample,
            ..sa_base.clone()
        },
    );

    let (sa_json, es_from_sa) = match sa_plug_nested {
        Ok(res_pn) => {
            let res_pf = estimate_sun_abraham(
                &panel,
                &SunAbrahamConfig {
                    variance_method: VarianceMethod::PlugInCluster,
                    dof_adjustment: DofAdjustment::FullSmallSample,
                    ..sa_base.clone()
                },
            )?;
            let res_if = estimate_sun_abraham(
                &panel,
                &SunAbrahamConfig {
                    variance_method: VarianceMethod::FullInfluenceFunction,
                    dof_adjustment: DofAdjustment::NestedSmallSample,
                    ..sa_base.clone()
                },
            )?;
            let res_asym = estimate_sun_abraham(
                &panel,
                &SunAbrahamConfig {
                    variance_method: VarianceMethod::PlugInCluster,
                    dof_adjustment: DofAdjustment::Asymptotic,
                    ..sa_base
                },
            )?;
            let es = extract_honest_window_from_sunab(&res_pn, 3, 3);
            let json = JsonValue::Object(vec![
                ("applicable".to_string(), JsonValue::Bool(true)),
                ("plug_in_nested".to_string(), sunab_to_json(&res_pn, true)),
                ("plug_in_full".to_string(), sunab_to_json(&res_pf, false)),
                ("full_if_nested".to_string(), sunab_to_json(&res_if, false)),
                (
                    "plug_in_asymptotic".to_string(),
                    sunab_to_json(&res_asym, false),
                ),
            ]);
            (json, es)
        }
        Err(err) => (
            JsonValue::Object(vec![
                ("applicable".to_string(), JsonValue::Bool(false)),
                ("reason".to_string(), JsonValue::String(err.to_string())),
            ]),
            None,
        ),
    };

    // 2. de Chaisemartin & D'Haultfoeuille (2020/2024) parity suite.
    let dcdh_cfg = DcdhConfig {
        n_dynamic_horizons: opts.n_dynamic,
        n_placebo_horizons: opts.n_placebo,
        compute_did_m_placebo: true,
        inference: if opts.no_bootstrap || opts.bootstrap_reps < 2 {
            DcdhInference::AnalyticalInfluenceFunction
        } else {
            DcdhInference::Both
        },
        bootstrap_reps: opts.bootstrap_reps,
        bootstrap_seed: opts.seed,
        n_threads: opts.threads,
        alpha: opts.alpha,
        ..DcdhConfig::default()
    };
    let dcdh_res = estimate_dcdh(&panel, &dcdh_cfg)?;
    let dcdh_json = dcdh_to_json(&dcdh_res);

    // 3. Rambachan & Roth (2023) HonestDiD parity suite on the panel event study.
    let (honest_source, es_input) = if let Some(es) = es_from_sa {
        ("sun_abraham_plug_in_nested".to_string(), Some(es))
    } else {
        (
            "dcdh_analytical".to_string(),
            EventStudyInput::from_dcdh(&dcdh_res, false).ok(),
        )
    };

    let honest_json = match es_input {
        Some(es) => {
            let suite = run_honest_suite_on_input(
                &es,
                opts.alpha,
                opts.mc_draws,
                opts.grid_points,
                opts.seed,
                opts.threads,
                true,
                false,
            )?;
            let (sd_res, rm_res, cond_cis) = (suite.sd, suite.rm, suite.cond_cis);
            let cond_json = match cond_cis {
                Some(list) => JsonValue::Array(
                    list.into_iter()
                        .map(|(m_bar, ci)| {
                            JsonValue::Object(vec![
                                ("m_bar".to_string(), JsonValue::Float(m_bar)),
                                ("confidence_interval".to_string(), ci_to_json(Some(ci))),
                            ])
                        })
                        .collect(),
                ),
                None => JsonValue::Null,
            };
            JsonValue::Object(vec![
                ("source".to_string(), JsonValue::String(honest_source)),
                ("n_pre".to_string(), JsonValue::Int(es.n_pre as i64)),
                ("n_post".to_string(), JsonValue::Int(es.n_post as i64)),
                (
                    "event_times".to_string(),
                    JsonValue::Array(es.event_times.iter().map(|&t| JsonValue::Int(t)).collect()),
                ),
                (
                    "beta".to_string(),
                    JsonValue::Array(es.beta.iter().map(|&b| JsonValue::Float(b)).collect()),
                ),
                ("smoothness_sd".to_string(), honest_did_to_json(&sd_res)),
                (
                    "relative_magnitude_rm".to_string(),
                    honest_did_to_json(&rm_res),
                ),
                ("conditional_arp_rm".to_string(), cond_json),
            ])
        }
        None => JsonValue::Null,
    };

    let elapsed_ms = t_total.elapsed().as_secs_f64() * 1000.0;
    let payload = JsonValue::Object(vec![
        (
            "command".to_string(),
            JsonValue::String("parity".to_string()),
        ),
        (
            "input".to_string(),
            JsonValue::String(input_path.display().to_string()),
        ),
        (
            "threads_resolved".to_string(),
            JsonValue::Int(resolved_thread_count(opts.threads) as i64),
        ),
        (
            "panel".to_string(),
            panel_meta_to_json(&panel, Some(&schema)),
        ),
        ("elapsed_ms".to_string(), JsonValue::Float(elapsed_ms)),
        ("sun_abraham".to_string(), sa_json),
        ("dcdh".to_string(), dcdh_json),
        ("honest_did".to_string(), honest_json),
    ]);

    write_json_output(opts.output.as_deref(), &payload)
}

fn median_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    }
}

fn cmd_bench(args: &[String]) -> Result<()> {
    let opts = parse_options(args)?;
    let input_path = opts
        .input
        .clone()
        .ok_or_else(|| DidimpError::InvalidConfiguration {
            parameter: "input",
            reason: "bench requires --input <csv>".to_string(),
        })?;

    let t_load = Instant::now();
    let (panel, schema) = load_panel_auto(&input_path, &opts)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    // Cold run
    let cold = run_pipeline(&panel, &opts)?;

    // Warm runs
    let mut warm_totals = Vec::with_capacity(opts.runs);
    let mut warm_sa = Vec::with_capacity(opts.runs);
    let mut warm_dcdh = Vec::with_capacity(opts.runs);
    let mut warm_honest = Vec::with_capacity(opts.runs);
    let mut last_run = cold;
    let cold_ms = last_run.elapsed_ms;
    let cold_sa_ms = last_run.sun_abraham_ms;
    let cold_dcdh_ms = last_run.dcdh_ms;
    let cold_honest_ms = last_run.honest_ms;

    for _ in 0..opts.runs {
        let r = run_pipeline(&panel, &opts)?;
        warm_totals.push(r.elapsed_ms);
        warm_sa.push(r.sun_abraham_ms);
        warm_dcdh.push(r.dcdh_ms);
        warm_honest.push(r.honest_ms);
        last_run = r;
    }

    let median_ms = median_f64(&warm_totals);
    let min_ms = warm_totals.iter().copied().fold(f64::INFINITY, f64::min);
    let max_ms = warm_totals
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mean_ms = warm_totals.iter().sum::<f64>() / (warm_totals.len() as f64);
    let median_sa_ms = median_f64(&warm_sa);
    let median_dcdh_ms = median_f64(&warm_dcdh);
    let median_honest_ms = median_f64(&warm_honest);

    // Measure 1-thread vs N-thread scaling on the exact same panel and pipeline settings.
    let resolved_n = resolved_thread_count(opts.threads);
    let (threads_1_ms, threads_1_sa_ms, threads_1_dcdh_ms, threads_1_honest_ms) = if resolved_n > 1
    {
        let mut opts_1 = opts.clone();
        opts_1.threads = 1;
        let _cold_1 = run_pipeline(&panel, &opts_1)?;
        let mut w1_tot = Vec::with_capacity(opts.runs);
        let mut w1_sa = Vec::with_capacity(opts.runs);
        let mut w1_dc = Vec::with_capacity(opts.runs);
        let mut w1_hd = Vec::with_capacity(opts.runs);
        for _ in 0..opts.runs {
            let r1 = run_pipeline(&panel, &opts_1)?;
            w1_tot.push(r1.elapsed_ms);
            w1_sa.push(r1.sun_abraham_ms);
            w1_dc.push(r1.dcdh_ms);
            w1_hd.push(r1.honest_ms);
        }
        (
            median_f64(&w1_tot),
            median_f64(&w1_sa),
            median_f64(&w1_dc),
            median_f64(&w1_hd),
        )
    } else {
        (median_ms, median_sa_ms, median_dcdh_ms, median_honest_ms)
    };
    let scaling_speedup = threads_1_ms / median_ms.max(1e-6);

    let key_estimates = JsonValue::Object(vec![
        (
            "sun_abraham_att_overall".to_string(),
            opt_f64(
                last_run
                    .sun_abraham
                    .as_ref()
                    .and_then(|s| s.att_overall.as_ref())
                    .map(|a| a.estimate),
            ),
        ),
        (
            "sun_abraham_att_se".to_string(),
            opt_f64(
                last_run
                    .sun_abraham
                    .as_ref()
                    .and_then(|s| s.att_overall.as_ref())
                    .map(|a| a.std_error),
            ),
        ),
        (
            "dcdh_did_m".to_string(),
            opt_f64(last_run.dcdh.as_ref().map(|d| d.did_m.estimate)),
        ),
        (
            "dcdh_did_m_se_analytical".to_string(),
            opt_f64(last_run.dcdh.as_ref().and_then(|d| d.did_m.se_analytical)),
        ),
        (
            "dcdh_did_m_se_bootstrap".to_string(),
            opt_f64(last_run.dcdh.as_ref().and_then(|d| d.did_m.se_bootstrap)),
        ),
        (
            "honest_did_original_estimate".to_string(),
            opt_f64(last_run.honest_sd.as_ref().map(|h| h.original_estimate)),
        ),
        (
            "honest_did_sd_id_breakdown".to_string(),
            opt_f64(
                last_run
                    .honest_sd
                    .as_ref()
                    .and_then(|h| h.breakdown)
                    .and_then(|b| b.identified_set_breakdown),
            ),
        ),
        (
            "honest_did_rm_id_breakdown".to_string(),
            opt_f64(
                last_run
                    .honest_rm
                    .as_ref()
                    .and_then(|h| h.breakdown)
                    .and_then(|b| b.identified_set_breakdown),
            ),
        ),
    ]);

    let payload = JsonValue::Object(vec![
        (
            "command".to_string(),
            JsonValue::String("bench".to_string()),
        ),
        (
            "input".to_string(),
            JsonValue::String(input_path.display().to_string()),
        ),
        ("method".to_string(), JsonValue::String(opts.method)),
        ("runs".to_string(), JsonValue::Int(opts.runs as i64)),
        (
            "threads_requested".to_string(),
            JsonValue::Int(opts.threads as i64),
        ),
        (
            "threads_resolved".to_string(),
            JsonValue::Int(resolved_n as i64),
        ),
        (
            "bootstrap_reps".to_string(),
            JsonValue::Int(if opts.no_bootstrap {
                0
            } else {
                opts.bootstrap_reps as i64
            }),
        ),
        (
            "panel".to_string(),
            panel_meta_to_json(&panel, Some(&schema)),
        ),
        ("csv_load_ms".to_string(), JsonValue::Float(load_ms)),
        ("cold_ms".to_string(), JsonValue::Float(cold_ms)),
        ("median_ms".to_string(), JsonValue::Float(median_ms)),
        ("scale_ms_median".to_string(), JsonValue::Float(median_ms)),
        ("min_ms".to_string(), JsonValue::Float(min_ms)),
        ("max_ms".to_string(), JsonValue::Float(max_ms)),
        ("mean_ms".to_string(), JsonValue::Float(mean_ms)),
        (
            "threads_scaling".to_string(),
            JsonValue::Object(vec![
                ("threads_1".to_string(), JsonValue::Int(1)),
                ("threads_1_ms".to_string(), JsonValue::Float(threads_1_ms)),
                ("threads_n".to_string(), JsonValue::Int(resolved_n as i64)),
                ("threads_n_ms".to_string(), JsonValue::Float(median_ms)),
                ("speedup_x".to_string(), JsonValue::Float(scaling_speedup)),
                (
                    "threads_1_component_ms".to_string(),
                    JsonValue::Object(vec![
                        ("sun_abraham".to_string(), JsonValue::Float(threads_1_sa_ms)),
                        ("dcdh".to_string(), JsonValue::Float(threads_1_dcdh_ms)),
                        (
                            "honest_did".to_string(),
                            JsonValue::Float(threads_1_honest_ms),
                        ),
                    ]),
                ),
            ]),
        ),
        (
            "warm_runs_ms".to_string(),
            JsonValue::Array(warm_totals.into_iter().map(JsonValue::Float).collect()),
        ),
        (
            "cold_component_ms".to_string(),
            JsonValue::Object(vec![
                ("sun_abraham".to_string(), JsonValue::Float(cold_sa_ms)),
                ("dcdh".to_string(), JsonValue::Float(cold_dcdh_ms)),
                ("honest_did".to_string(), JsonValue::Float(cold_honest_ms)),
            ]),
        ),
        (
            "median_component_ms".to_string(),
            JsonValue::Object(vec![
                ("sun_abraham".to_string(), JsonValue::Float(median_sa_ms)),
                ("dcdh".to_string(), JsonValue::Float(median_dcdh_ms)),
                ("honest_did".to_string(), JsonValue::Float(median_honest_ms)),
            ]),
        ),
        ("key_estimates".to_string(), key_estimates),
    ]);

    write_json_output(opts.output.as_deref(), &payload)
}

fn generate_demo_staggered_panel() -> Result<PanelData> {
    // Synthetic Medicaid/ACA-style staggered expansion panel: N = 200 units, T = 10 years (2010..=2019).
    // Cohorts: 2014 (60 units, CATT = 1.8 + 0.35*l), 2016 (45 units, CATT = 2.6 + 0.50*l),
    //          2018 (35 units, CATT = 3.2 + 0.40*l), Never-treated (60 units).
    let mut rng = Xoshiro256StarStar::seed_from_u64(202604);
    let mut obs = Vec::with_capacity(200 * 10);
    for u in 0..200usize {
        let uname = format!("state_{u:03}");
        let cohort = if u < 60 {
            Some(2014i64)
        } else if u < 105 {
            Some(2016i64)
        } else if u < 140 {
            Some(2018i64)
        } else {
            None
        };
        let alpha_i = 1.2 * rng.next_standard_normal();
        let u_shock = rng.next_standard_normal();
        for t in 2010..=2019i64 {
            let dt = (t - 2010) as f64;
            let lambda_t = 0.25 * dt - 0.015 * dt * dt;
            let treated = cohort.is_some_and(|e| t >= e);
            let tau = match cohort {
                Some(2014) if t >= 2014 => 1.8 + 0.35 * ((t - 2014) as f64),
                Some(2016) if t >= 2016 => 2.6 + 0.50 * ((t - 2016) as f64),
                Some(2018) if t >= 2018 => 3.2 + 0.40 * ((t - 2018) as f64),
                _ => 0.0,
            };
            let eps = 0.65 * (0.35 * u_shock + rng.next_standard_normal());
            let y = 10.0 + alpha_i + lambda_t + tau + eps;
            obs.push(PanelObservation {
                unit_id: uname.clone(),
                time: t,
                outcome: y,
                treatment: if treated { 1.0 } else { 0.0 },
                cohort: None,
                covariates: Vec::new(),
                weight: 1.0,
                cluster_id: Some(uname.clone()),
            });
        }
    }
    PanelData::from_observations(obs, Vec::new())
}

fn generate_demo_switching_panel() -> Result<PanelData> {
    // Non-staggered policy panel with joiners, leavers, and reversals (N = 200, T = 10).
    let mut rng = Xoshiro256StarStar::seed_from_u64(202605);
    let mut obs = Vec::with_capacity(200 * 10);
    for u in 0..200usize {
        let uname = format!("unit_{u:03}");
        let alpha_i = 1.0 * rng.next_standard_normal();
        let u_shock = rng.next_standard_normal();
        let group = u % 5;
        for t in 2010..=2019i64 {
            let dt = (t - 2010) as f64;
            let d = match group {
                0 => 0.0, // never treated stayer
                1 => 1.0, // always treated stayer
                2 => {
                    if t >= 2014 {
                        1.0
                    } else {
                        0.0
                    }
                } // persistent joiner
                3 => {
                    if (2014..=2016).contains(&t) {
                        1.0
                    } else {
                        0.0
                    }
                } // joiner that reverses off
                _ => {
                    if t >= 2015 {
                        0.0
                    } else {
                        1.0
                    }
                } // leaver (1 -> 0)
            };
            let tau = if group == 4 { 2.8 } else { 2.2 };
            let eps = 0.60 * (0.30 * u_shock + rng.next_standard_normal());
            let y = 8.0 + alpha_i + 0.30 * dt + tau * d + eps;
            obs.push(PanelObservation {
                unit_id: uname.clone(),
                time: t,
                outcome: y,
                treatment: d,
                cohort: None,
                covariates: Vec::new(),
                weight: 1.0,
                cluster_id: Some(uname.clone()),
            });
        }
    }
    PanelData::from_observations(obs, Vec::new())
}

fn cmd_demo(args: &[String]) -> Result<()> {
    let opts = parse_options(args)?;
    let threads = resolved_thread_count(opts.threads);

    println!("========================================================================");
    println!(
        "didimp {} — Pure Base Rust Heterogeneous DiD & HonestDiD Demo",
        env!("CARGO_PKG_VERSION")
    );
    println!("Hardware threads resolved: {threads}");
    println!("========================================================================\n");

    // Part 1: Sun & Abraham (2021) + HonestDiD (2023)
    let t0 = Instant::now();
    let stag_panel = generate_demo_staggered_panel()?;
    let sa_cfg = SunAbrahamConfig {
        ref_periods: vec![-1],
        min_event_time: Some(-4),
        max_event_time: Some(3),
        n_threads: opts.threads,
        ..SunAbrahamConfig::default()
    };
    let sa_res = estimate_sun_abraham(&stag_panel, &sa_cfg)?;
    let sa_ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!(
        "[1] Sun & Abraham (2021) IW Event Study (N={}, T={}, M={}, elapsed={:.2} ms)",
        sa_res.diagnostics.n_units, sa_res.diagnostics.n_periods, sa_res.diagnostics.n_obs, sa_ms
    );
    println!(
        "    {:>6}  {:>10}  {:>10}  {:>10}  {:>23}  {:>7}",
        "rel_t", "estimate", "std_err", "p_value", "95% CI", "cohorts"
    );
    for e in &sa_res.event_study {
        println!(
            "    {:>6}  {:>10.4}  {:>10.4}  {:>10.4}  [{:>9.4}, {:>9.4}]  {:>7}",
            e.event_time, e.estimate, e.std_error, e.p_value, e.ci_lower, e.ci_upper, e.n_cohorts
        );
    }
    if let Some(ref att) = sa_res.att_overall {
        println!(
            "    Overall ATT (l >= 0): {:.4} (SE {:.4}, 95% CI [{:.4}, {:.4}])\n",
            att.estimate, att.std_error, att.ci_lower, att.ci_upper
        );
    }

    // Part 2: Rambachan & Roth (2023) HonestDiD on Sun-Abraham output
    let t1 = Instant::now();
    let es_in = EventStudyInput::from_sun_abraham(&sa_res)?;
    let suite = run_honest_suite_on_input(
        &es_in,
        opts.alpha,
        opts.mc_draws,
        opts.grid_points,
        opts.seed,
        opts.threads,
        false,
        true,
    )?;
    let (hd_sd, hd_rm) = (suite.sd, suite.rm);
    let hd_ms = t1.elapsed().as_secs_f64() * 1000.0;

    println!(
        "[2] Rambachan & Roth (2023) HonestDiD Sensitivity on Impact Horizon l=0 (elapsed={:.2} ms)",
        hd_ms
    );
    println!(
        "    Baseline (delta = 0): {:.4} (SE {:.4}, 95% CI [{:.4}, {:.4}])",
        hd_sd.original_estimate, hd_sd.original_se, hd_sd.original_ci.0, hd_sd.original_ci.1
    );
    println!("    Delta^SD(M) Smoothness (Exact Simplex LP Identified Set + FLCI):");
    for p in &hd_sd.points {
        let id_str = match p.identified_set {
            IdentifiedSet::Empty => "empty".to_string(),
            IdentifiedSet::Interval { lower, upper } => format!("[{lower:>7.4}, {upper:>7.4}]"),
        };
        let ci_str = match p.confidence_interval {
            Some(ConfidenceInterval::Interval { lower, upper }) => {
                format!("[{lower:>7.4}, {upper:>7.4}]")
            }
            _ => "empty".to_string(),
        };
        println!(
            "      M = {:>4.2}  ID = {:<20}  95% FLCI = {}",
            p.param, id_str, ci_str
        );
    }
    if let Some(bd) = hd_sd.breakdown {
        println!(
            "      Breakdown vs 0: M*_ID = {:.4}, M*_FLCI = {:.4}",
            bd.identified_set_breakdown.unwrap_or(f64::NAN),
            bd.confidence_set_breakdown.unwrap_or(f64::NAN)
        );
    }
    println!("    Delta^RM(M_bar) Relative Magnitudes (Exact Simplex LP + Hybrid ARP CI):");
    for p in &hd_rm.points {
        let id_str = match p.identified_set {
            IdentifiedSet::Empty => "empty".to_string(),
            IdentifiedSet::Interval { lower, upper } => format!("[{lower:>7.4}, {upper:>7.4}]"),
        };
        let ci_str = match p.confidence_interval {
            Some(ConfidenceInterval::Interval { lower, upper }) => {
                format!("[{lower:>7.4}, {upper:>7.4}]")
            }
            _ => "empty".to_string(),
        };
        println!(
            "      M_bar = {:>4.2}  ID = {:<20}  95% Hybrid CI = {}",
            p.param, id_str, ci_str
        );
    }
    if let Some(bd) = hd_rm.breakdown {
        println!(
            "      Breakdown vs 0: M_bar*_ID = {:.4}, M_bar*_Hybrid = {:.4}\n",
            bd.identified_set_breakdown.unwrap_or(f64::NAN),
            bd.confidence_set_breakdown.unwrap_or(f64::NAN)
        );
    }

    // Part 3: de Chaisemartin & D'Haultfoeuille (2020/2024) on Non-Staggered Switchers
    let t2 = Instant::now();
    let sw_panel = generate_demo_switching_panel()?;
    let dcdh_cfg = DcdhConfig {
        n_dynamic_horizons: 4,
        n_placebo_horizons: 3,
        compute_did_m_placebo: true,
        inference: DcdhInference::Both,
        bootstrap_reps: opts.bootstrap_reps,
        bootstrap_seed: opts.seed,
        n_threads: opts.threads,
        ..DcdhConfig::default()
    };
    let dc_res = estimate_dcdh(&sw_panel, &dcdh_cfg)?;
    let dc_ms = t2.elapsed().as_secs_f64() * 1000.0;

    println!(
        "[3] de Chaisemartin & D'Haultfoeuille (2020/2024) Non-Staggered Switchers (B={}, threads={}, elapsed={:.2} ms)",
        dc_res.diagnostics.bootstrap_reps, dc_res.diagnostics.threads_used, dc_ms
    );
    println!(
        "    DID_M         = {:>8.4}  (SE_IF = {:.4}, SE_boot = {:.4}, joiners = {:.4}, leavers = {:.4})",
        dc_res.did_m.estimate,
        dc_res.did_m.se_analytical.unwrap_or(f64::NAN),
        dc_res.did_m.se_bootstrap.unwrap_or(f64::NAN),
        dc_res.did_m.joiners_estimate.unwrap_or(f64::NAN),
        dc_res.did_m.leavers_estimate.unwrap_or(f64::NAN),
    );
    if let Some(ref pl) = dc_res.did_m_placebo {
        println!(
            "    DID_M Placebo = {:>8.4}  (SE_IF = {:.4}, SE_boot = {:.4}, p = {:.4})",
            pl.estimate,
            pl.se_analytical.unwrap_or(f64::NAN),
            pl.se_bootstrap.unwrap_or(f64::NAN),
            pl.p_value
        );
    }
    println!(
        "    {:>6}  {:>8}  {:>10}  {:>10}  {:>10}  {:>10}",
        "event", "type", "estimate", "se_if", "se_boot", "switchers"
    );
    for h in dc_res.placebos.iter().chain(dc_res.dynamic.iter()) {
        let kind = if h.is_placebo { "placebo" } else { "dynamic" };
        println!(
            "    {:>6}  {:>8}  {:>10.4}  {:>10.4}  {:>10.4}  {:>10}",
            h.event_time,
            kind,
            h.estimate,
            h.se_analytical.unwrap_or(f64::NAN),
            h.se_bootstrap.unwrap_or(f64::NAN),
            h.n_switchers
        );
    }
    if let Some(ref w) = dc_res.joint_placebo_test {
        println!(
            "    Joint Placebo Wald Test: chi2({}) = {:.4}, p = {:.4}",
            w.df, w.statistic, w.p_value
        );
    }
    println!("\nTotal demo elapsed: {:.2} ms", sa_ms + hd_ms + dc_ms);

    Ok(())
}

fn run() -> Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        print_usage();
        return Ok(());
    };
    let rest = &args[1..];

    match cmd {
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        "-V" | "--version" | "version" => {
            println!("didimp {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "estimate" => cmd_estimate(rest, None),
        "parity" => cmd_parity(rest),
        "bench" => cmd_bench(rest),
        "demo" => cmd_demo(rest),
        "sunab" => cmd_estimate(rest, Some("sunab")),
        "dcdh" => cmd_estimate(rest, Some("dcdh")),
        "honestdid" => cmd_honestdid(rest),
        other => Err(DidimpError::InvalidConfiguration {
            parameter: "command",
            reason: format!("unknown subcommand '{other}' (run `didimp --help` for usage)"),
        }),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
