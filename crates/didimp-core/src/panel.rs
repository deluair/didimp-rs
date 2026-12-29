//! Structured panel data representation, validation, and CSV ingestion helpers.
//!
//! Supports balanced and unbalanced panels with arbitrary string unit/cluster identifiers,
//! integer calendar periods, binary or discrete treatment paths, optional covariates, and
//! optional positive observation weights.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::Path;

use crate::error::{DidimpError, Result};
use crate::io::{read_csv, CsvReadOptions, CsvTable};

/// Single panel observation $(i, t, Y_{it}, D_{it}, X_{it}, w_{it}, c_{it})$.
#[derive(Debug, Clone, PartialEq)]
pub struct PanelObservation {
    /// Cross-sectional unit identifier (e.g. state code, firm ID, hospital ID).
    pub unit_id: String,
    /// Integer calendar period (e.g. year or quarter index).
    pub time: i64,
    /// Scalar outcome $Y_{it}$.
    pub outcome: f64,
    /// Treatment indicator or discrete treatment dose $D_{it}$.
    pub treatment: f64,
    /// Optional explicit staggered adoption cohort $E_i$ (`None` if never-treated or derived from `treatment`).
    pub cohort: Option<i64>,
    /// Time-varying covariates $X_{it} \in \mathbb{R}^K$ (must have uniform length across rows).
    pub covariates: Vec<f64>,
    /// Positive observation weight $w_{it} > 0$ (defaults to `1.0`).
    pub weight: f64,
    /// Optional variance-estimation cluster identifier (`None` defaults to `unit_id`).
    pub cluster_id: Option<String>,
}

/// Column mapping schema for loading a [`PanelData`] instance from CSV.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PanelCsvSchema {
    /// Column name for unit identifier.
    pub unit_col: String,
    /// Column name for integer time period.
    pub time_col: String,
    /// Column name for outcome $Y_{it}$.
    pub outcome_col: String,
    /// Column name for treatment $D_{it}$.
    pub treatment_col: String,
    /// Optional column name for explicit cohort $E_i$ (empty / `"NA"` / `"Inf"` / `<= 0` parsed as never-treated when specified).
    pub cohort_col: Option<String>,
    /// Optional column names for time-varying covariates $X_{it}$.
    pub covariate_cols: Vec<String>,
    /// Optional column name for observation weights $w_{it}$.
    pub weight_col: Option<String>,
    /// Optional column name for cluster identifier $c(i, t)$.
    pub cluster_col: Option<String>,
}

/// Summary metadata describing a validated panel dataset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PanelMetadata {
    /// Total number of observations $M$.
    pub n_obs: usize,
    /// Number of unique units $N$.
    pub n_units: usize,
    /// Number of unique calendar periods $T$.
    pub n_periods: usize,
    /// Number of unique variance clusters $G$.
    pub n_clusters: usize,
    /// Number of time-varying covariates $K$.
    pub n_covariates: usize,
    /// Whether the panel is balanced ($M = N \cdot T$).
    pub is_balanced: bool,
    /// Whether all observation weights are uniform.
    pub is_unweighted: bool,
    /// Minimum observed calendar period.
    pub min_time: i64,
    /// Maximum observed calendar period.
    pub max_time: i64,
}

/// Validated, densely indexed panel dataset shared by all `didimp` estimators.
///
/// Observations are stored in canonical `(unit_idx, time_idx)` column-oriented layout
/// for cache-friendly linear algebra, fixed-effects projection, and zero-copy bootstrap weighting.
#[derive(Debug, Clone, PartialEq)]
pub struct PanelData {
    /// Original string labels for dense unit indices `0..N`.
    pub unit_labels: Vec<String>,
    /// Strictly ascending distinct calendar time values for dense period indices `0..T`.
    pub periods: Vec<i64>,
    /// Original string labels for dense cluster indices `0..G`.
    pub cluster_labels: Vec<String>,
    /// Names of time-varying covariates (length $K$).
    pub covariate_names: Vec<String>,
    /// Dense unit index per observation (length $M$).
    pub unit_idx: Vec<usize>,
    /// Dense period index per observation (length $M$).
    pub time_idx: Vec<usize>,
    /// Dense cluster index per observation (length $M$).
    pub cluster_idx: Vec<usize>,
    /// Outcomes $Y_{it}$ (length $M$).
    pub outcome: Vec<f64>,
    /// Treatments $D_{it}$ (length $M$).
    pub treatment: Vec<f64>,
    /// Positive observation weights $w_{it}$ (length $M$).
    pub weights: Vec<f64>,
    /// Optional explicit cohort $E_i$ per unit (length $N$; `None` means never-treated or unprovided).
    pub explicit_cohort: Option<Vec<Option<i64>>>,
    /// Flattened row-major covariate matrix of shape `(M, K)`.
    pub covariates: Vec<f64>,
    /// Number of covariates $K$.
    pub n_covariates: usize,
}

impl PanelData {
    /// Builds and validates a [`PanelData`] from a sequence of [`PanelObservation`] records.
    pub fn from_observations(
        observations: Vec<PanelObservation>,
        covariate_names: Vec<String>,
    ) -> Result<Self> {
        if observations.is_empty() {
            return Err(DidimpError::EmptyInput {
                context: "PanelData::from_observations",
            });
        }

        let n_covariates = covariate_names.len();
        let mut unit_set: BTreeSet<String> = BTreeSet::new();
        let mut period_set: BTreeSet<i64> = BTreeSet::new();
        let mut cluster_set: BTreeSet<String> = BTreeSet::new();
        let mut any_explicit_cohort = false;

        for (row_idx, obs) in observations.iter().enumerate() {
            if !obs.outcome.is_finite() {
                return Err(DidimpError::NonFiniteValue {
                    context: format!("outcome at row {row_idx}"),
                });
            }
            if !obs.treatment.is_finite() {
                return Err(DidimpError::NonFiniteValue {
                    context: format!("treatment at row {row_idx}"),
                });
            }
            if !obs.weight.is_finite() || obs.weight <= 0.0 {
                return Err(DidimpError::InvalidWeight {
                    row: row_idx,
                    value: obs.weight,
                });
            }
            if obs.covariates.len() != n_covariates {
                return Err(DidimpError::DimensionMismatch {
                    expected: format!("{n_covariates} covariates at row {row_idx}"),
                    actual: format!("{} covariates", obs.covariates.len()),
                });
            }
            for (k, &x) in obs.covariates.iter().enumerate() {
                if !x.is_finite() {
                    return Err(DidimpError::NonFiniteValue {
                        context: format!("covariate[{k}] at row {row_idx}"),
                    });
                }
            }
            if obs.cohort.is_some() {
                any_explicit_cohort = true;
            }
            unit_set.insert(obs.unit_id.clone());
            period_set.insert(obs.time);
            match &obs.cluster_id {
                Some(c) => {
                    cluster_set.insert(c.clone());
                }
                None => {
                    cluster_set.insert(obs.unit_id.clone());
                }
            }
        }

        let unit_labels: Vec<String> = unit_set.into_iter().collect();
        let periods: Vec<i64> = period_set.into_iter().collect();
        let cluster_labels: Vec<String> = cluster_set.into_iter().collect();

        let unit_map: BTreeMap<&str, usize> = unit_labels
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i))
            .collect();
        let period_map: BTreeMap<i64, usize> =
            periods.iter().enumerate().map(|(i, &t)| (t, i)).collect();
        let cluster_map: BTreeMap<&str, usize> = cluster_labels
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i))
            .collect();

        let n_obs = observations.len();
        let n_units = unit_labels.len();

        // Build indexed entries and sort canonically by (unit_idx, time_idx).
        let mut indexed: Vec<(usize, usize, usize, PanelObservation)> = Vec::with_capacity(n_obs);
        for obs in observations {
            let u_idx = *unit_map.get(obs.unit_id.as_str()).ok_or_else(|| {
                DidimpError::InvalidConfiguration {
                    parameter: "unit_id",
                    reason: format!("internal lookup failed for unit '{}'", obs.unit_id),
                }
            })?;
            let t_idx =
                *period_map
                    .get(&obs.time)
                    .ok_or_else(|| DidimpError::InvalidConfiguration {
                        parameter: "time",
                        reason: format!("internal lookup failed for period {}", obs.time),
                    })?;
            let c_str = obs.cluster_id.as_deref().unwrap_or(obs.unit_id.as_str());
            let c_idx =
                *cluster_map
                    .get(c_str)
                    .ok_or_else(|| DidimpError::InvalidConfiguration {
                        parameter: "cluster_id",
                        reason: format!("internal lookup failed for cluster '{c_str}'"),
                    })?;
            indexed.push((u_idx, t_idx, c_idx, obs));
        }

        indexed.sort_by_key(|(u, t, _, _)| (*u, *t));

        let mut unit_idx = Vec::with_capacity(n_obs);
        let mut time_idx = Vec::with_capacity(n_obs);
        let mut cluster_idx = Vec::with_capacity(n_obs);
        let mut outcome = Vec::with_capacity(n_obs);
        let mut treatment = Vec::with_capacity(n_obs);
        let mut weights = Vec::with_capacity(n_obs);
        let mut covariates = Vec::with_capacity(n_obs.saturating_mul(n_covariates));

        let mut explicit_cohort_vec: Option<Vec<Option<i64>>> = if any_explicit_cohort {
            Some(vec![None; n_units])
        } else {
            None
        };
        let mut cohort_seen: Vec<bool> = vec![false; n_units];

        let mut prev_key: Option<(usize, usize)> = None;
        for (u, t, c, obs) in indexed {
            if prev_key == Some((u, t)) {
                return Err(DidimpError::DuplicatePanelKey {
                    unit: unit_labels[u].clone(),
                    time: periods[t],
                });
            }
            prev_key = Some((u, t));

            if let Some(ref mut ec) = explicit_cohort_vec {
                if cohort_seen[u] && ec[u] != obs.cohort {
                    return Err(DidimpError::InvalidConfiguration {
                        parameter: "cohort",
                        reason: format!(
                            "inconsistent explicit cohort for unit '{}': {:?} vs {:?}",
                            unit_labels[u], ec[u], obs.cohort
                        ),
                    });
                }
                ec[u] = obs.cohort;
                cohort_seen[u] = true;
            }

            unit_idx.push(u);
            time_idx.push(t);
            cluster_idx.push(c);
            outcome.push(obs.outcome);
            treatment.push(obs.treatment);
            weights.push(obs.weight);
            covariates.extend_from_slice(&obs.covariates);
        }

        let panel = Self {
            unit_labels,
            periods,
            cluster_labels,
            covariate_names,
            unit_idx,
            time_idx,
            cluster_idx,
            outcome,
            treatment,
            weights,
            explicit_cohort: explicit_cohort_vec,
            covariates,
            n_covariates,
        };
        panel.validate()?;
        Ok(panel)
    }

    /// Loads and validates a [`PanelData`] directly from a CSV file.
    pub fn from_csv(
        path: &Path,
        schema: &PanelCsvSchema,
        csv_options: CsvReadOptions,
    ) -> Result<Self> {
        let table = read_csv(path, csv_options)?;
        Self::from_csv_table(&table, schema)
    }

    /// Builds and validates a [`PanelData`] from an already-parsed [`CsvTable`] (avoids double-reading CSVs).
    pub fn from_csv_table(table: &CsvTable, schema: &PanelCsvSchema) -> Result<Self> {
        if table.headers.is_empty() {
            return Err(DidimpError::ParseError {
                line: Some(1),
                message: "CSV must include a header row when loading with PanelCsvSchema"
                    .to_string(),
            });
        }

        let require_col = |name: &str| -> Result<usize> {
            table
                .column_index(name)
                .ok_or_else(|| DidimpError::ParseError {
                    line: Some(1),
                    message: format!("required column '{name}' not found in CSV header"),
                })
        };

        let unit_c = require_col(&schema.unit_col)?;
        let time_c = require_col(&schema.time_col)?;
        let outcome_c = require_col(&schema.outcome_col)?;
        let treatment_c = require_col(&schema.treatment_col)?;
        let cohort_c = match &schema.cohort_col {
            Some(name) => Some(require_col(name)?),
            None => None,
        };
        let weight_c = match &schema.weight_col {
            Some(name) => Some(require_col(name)?),
            None => None,
        };
        let cluster_c = match &schema.cluster_col {
            Some(name) => Some(require_col(name)?),
            None => None,
        };
        let mut cov_cols = Vec::with_capacity(schema.covariate_cols.len());
        for name in &schema.covariate_cols {
            cov_cols.push(require_col(name)?);
        }

        let mut observations = Vec::with_capacity(table.rows.len());
        for (idx, row) in table.rows.iter().enumerate() {
            let line_no = idx + 2;
            let unit_id = row[unit_c].clone();
            if unit_id.is_empty() {
                return Err(DidimpError::ParseError {
                    line: Some(line_no),
                    message: "empty unit identifier".to_string(),
                });
            }
            let time = parse_i64_flexible(&row[time_c], line_no, &schema.time_col)?;
            let outcome = parse_f64_strict(&row[outcome_c], line_no, &schema.outcome_col)?;
            let treatment = parse_f64_strict(&row[treatment_c], line_no, &schema.treatment_col)?;
            let cohort = match cohort_c {
                Some(c) => parse_optional_cohort(&row[c], line_no)?,
                None => None,
            };
            let weight = match weight_c {
                Some(c) => parse_f64_strict(&row[c], line_no, "weight")?,
                None => 1.0,
            };
            let cluster_id = match cluster_c {
                Some(c) => {
                    if row[c].is_empty() {
                        return Err(DidimpError::ParseError {
                            line: Some(line_no),
                            message: "empty cluster identifier".to_string(),
                        });
                    }
                    Some(row[c].clone())
                }
                None => None,
            };
            let mut covariates = Vec::with_capacity(cov_cols.len());
            for (k, &c) in cov_cols.iter().enumerate() {
                covariates.push(parse_f64_strict(
                    &row[c],
                    line_no,
                    &schema.covariate_cols[k],
                )?);
            }
            observations.push(PanelObservation {
                unit_id,
                time,
                outcome,
                treatment,
                cohort,
                covariates,
                weight,
                cluster_id,
            });
        }

        Self::from_observations(observations, schema.covariate_cols.clone())
    }

    /// Validates internal invariants (finite values, positive weights, unique `(unit, time)` keys).
    pub fn validate(&self) -> Result<()> {
        let m = self.outcome.len();
        if m == 0 {
            return Err(DidimpError::EmptyInput {
                context: "PanelData::validate",
            });
        }
        let n_units = self.unit_labels.len();
        let n_periods = self.periods.len();
        let n_clusters = self.cluster_labels.len();

        if n_units == 0 || n_periods == 0 || n_clusters == 0 {
            return Err(DidimpError::EmptyInput {
                context: "PanelData labels/periods",
            });
        }
        if self.unit_idx.len() != m
            || self.time_idx.len() != m
            || self.cluster_idx.len() != m
            || self.treatment.len() != m
            || self.weights.len() != m
        {
            return Err(DidimpError::DimensionMismatch {
                expected: format!("all observation columns of length {m}"),
                actual: format!(
                    "unit_idx={}, time_idx={}, cluster_idx={}, treatment={}, weights={}",
                    self.unit_idx.len(),
                    self.time_idx.len(),
                    self.cluster_idx.len(),
                    self.treatment.len(),
                    self.weights.len()
                ),
            });
        }
        if self.covariate_names.len() != self.n_covariates {
            return Err(DidimpError::DimensionMismatch {
                expected: format!("{} covariate names", self.n_covariates),
                actual: format!("{} covariate names", self.covariate_names.len()),
            });
        }
        let expected_cov_len =
            m.checked_mul(self.n_covariates)
                .ok_or_else(|| DidimpError::DimensionMismatch {
                    expected: "non-overflowing covariate buffer".to_string(),
                    actual: format!("{m} * {}", self.n_covariates),
                })?;
        if self.covariates.len() != expected_cov_len {
            return Err(DidimpError::DimensionMismatch {
                expected: format!("{expected_cov_len} covariate entries"),
                actual: format!("{} entries", self.covariates.len()),
            });
        }
        if let Some(ref ec) = self.explicit_cohort {
            if ec.len() != n_units {
                return Err(DidimpError::DimensionMismatch {
                    expected: format!("explicit_cohort length == {n_units}"),
                    actual: format!("length {}", ec.len()),
                });
            }
        }
        for w in self.periods.windows(2) {
            if w[0] >= w[1] {
                return Err(DidimpError::InvalidConfiguration {
                    parameter: "periods",
                    reason: format!("periods must be strictly ascending: {} >= {}", w[0], w[1]),
                });
            }
        }

        let mut seen: HashSet<(usize, usize)> = HashSet::with_capacity(m);
        for row in 0..m {
            let u = self.unit_idx[row];
            let t = self.time_idx[row];
            let c = self.cluster_idx[row];
            if u >= n_units || t >= n_periods || c >= n_clusters {
                return Err(DidimpError::DimensionMismatch {
                    expected: format!(
                        "indices within (units<{n_units}, periods<{n_periods}, clusters<{n_clusters})"
                    ),
                    actual: format!("({u}, {t}, {c}) at row {row}"),
                });
            }
            if !seen.insert((u, t)) {
                return Err(DidimpError::DuplicatePanelKey {
                    unit: self.unit_labels[u].clone(),
                    time: self.periods[t],
                });
            }
            if !self.outcome[row].is_finite() {
                return Err(DidimpError::NonFiniteValue {
                    context: format!("outcome[{row}]"),
                });
            }
            if !self.treatment[row].is_finite() {
                return Err(DidimpError::NonFiniteValue {
                    context: format!("treatment[{row}]"),
                });
            }
            let w = self.weights[row];
            if !w.is_finite() || w <= 0.0 {
                return Err(DidimpError::InvalidWeight { row, value: w });
            }
        }
        for (idx, &x) in self.covariates.iter().enumerate() {
            if !x.is_finite() {
                return Err(DidimpError::NonFiniteValue {
                    context: format!("covariates[{idx}]"),
                });
            }
        }

        Ok(())
    }

    /// Returns summary metadata for this panel dataset.
    pub fn metadata(&self) -> PanelMetadata {
        let n_obs = self.outcome.len();
        let n_units = self.unit_labels.len();
        let n_periods = self.periods.len();
        let n_clusters = self.cluster_labels.len();
        let is_balanced =
            n_units > 0 && n_periods > 0 && n_obs == n_units.saturating_mul(n_periods);
        let is_unweighted = self
            .weights
            .first()
            .is_none_or(|&w0| self.weights.iter().all(|&w| (w - w0).abs() == 0.0));
        let min_time = self.periods.first().copied().unwrap_or(0);
        let max_time = self.periods.last().copied().unwrap_or(0);
        PanelMetadata {
            n_obs,
            n_units,
            n_periods,
            n_clusters,
            n_covariates: self.n_covariates,
            is_balanced,
            is_unweighted,
            min_time,
            max_time,
        }
    }
}

fn parse_f64_strict(raw: &str, line: usize, col: &str) -> Result<f64> {
    let val = raw.parse::<f64>().map_err(|_| DidimpError::ParseError {
        line: Some(line),
        message: format!("failed to parse float in column '{col}': '{raw}'"),
    })?;
    if !val.is_finite() {
        return Err(DidimpError::NonFiniteValue {
            context: format!("column '{col}' at line {line}"),
        });
    }
    Ok(val)
}

fn parse_i64_flexible(raw: &str, line: usize, col: &str) -> Result<i64> {
    if let Ok(v) = raw.parse::<i64>() {
        return Ok(v);
    }
    if let Ok(f) = raw.parse::<f64>() {
        if f.is_finite() && f.fract() == 0.0 && f >= (i64::MIN as f64) && f <= (i64::MAX as f64) {
            return Ok(f as i64);
        }
    }
    Err(DidimpError::ParseError {
        line: Some(line),
        message: format!("failed to parse integer in column '{col}': '{raw}'"),
    })
}

fn parse_optional_cohort(raw: &str, line: usize) -> Result<Option<i64>> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("na")
        || trimmed.eq_ignore_ascii_case("nan")
        || trimmed.eq_ignore_ascii_case("inf")
        || trimmed.eq_ignore_ascii_case("+inf")
        || trimmed.eq_ignore_ascii_case("infinity")
        || trimmed.eq_ignore_ascii_case("null")
        || trimmed.eq_ignore_ascii_case("none")
    {
        return Ok(None);
    }
    let val = parse_i64_flexible(trimmed, line, "cohort")?;
    if val <= 0 {
        Ok(None)
    } else {
        Ok(Some(val))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_panel_validation_sorting_and_errors() -> Result<()> {
        let obs = vec![
            PanelObservation {
                unit_id: "B".to_string(),
                time: 2012,
                outcome: 2.0,
                treatment: 1.0,
                cohort: None,
                covariates: vec![0.5],
                weight: 1.0,
                cluster_id: None,
            },
            PanelObservation {
                unit_id: "A".to_string(),
                time: 2011,
                outcome: 1.0,
                treatment: 0.0,
                cohort: None,
                covariates: vec![0.2],
                weight: 1.0,
                cluster_id: None,
            },
        ];
        let panel = PanelData::from_observations(obs.clone(), vec!["x1".to_string()])?;
        assert_eq!(panel.unit_labels, vec!["A", "B"]);
        assert_eq!(panel.periods, vec![2011, 2012]);
        let meta = panel.metadata();
        assert_eq!(meta.n_obs, 2);
        assert!(!meta.is_balanced);
        assert!(meta.is_unweighted);

        // Duplicate key detection
        let mut dup = obs;
        dup.push(dup[0].clone());
        assert!(matches!(
            PanelData::from_observations(dup, vec!["x1".to_string()]),
            Err(DidimpError::DuplicatePanelKey { .. })
        ));
        Ok(())
    }
}
