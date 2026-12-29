#!/usr/bin/env python3
"""Deterministic panel dataset generator for didimp-rs parity and scale benchmarks.

Generates CSV datasets into benchmarks/data/ using fixed seed = 42:
  1. parity.csv (N=200, T=10 -> 2,000 rows):
     Staggered state-year policy panel anchored to KFF-verified ACA Medicaid expansion
     implementation years (2014, 2016, 2019, never-treated) and calibrated to the
     empirical log-spending scale of $REAL_DATA_DIR/cms_medicaid_sdud_real.csv.
     Runs Sun-Abraham IW, dCDH (DID_M, DID_M^pl, DID_l, DID_l^pl), and HonestDiD together.
  2. scale.csv (N=2,000, T=20 -> 40,000 rows):
     Staggered state-year policy panel across 50 state clusters and 7 KFF-verified ACA
     expansion waves (2014, 2015, 2016, 2019, 2020, 2021, 2023, never-treated).
  3. parity_switching.csv (N=200, T=10 -> 2,000 rows):
     Non-staggered policy panel with joiners (0->1), leavers (1->0), and treatment
     reversals (0->1->0) to verify dCDH ON/OFF switching and HonestDiD parity.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SEED = 42
DATA_DIR = Path(__file__).resolve().parent / "data"


def load_cms_sdud_calibration() -> dict[str, Any]:
    """Read empirical log(medicaid_amount_reimbursed) moments from REAL_DATA_DIR if present."""
    real_dir = os.environ.get("REAL_DATA_DIR", "")
    sdud_path = Path(real_dir) / "cms_medicaid_sdud_real.csv" if real_dir else None
    if sdud_path and sdud_path.is_file():
        df = pd.read_csv(sdud_path, usecols=["medicaid_amount_reimbursed", "state", "record_year", "quarter"])
        pos = df["medicaid_amount_reimbursed"].dropna()
        pos = pos[pos > 0.0]
        log_vals = np.log(pos.to_numpy(dtype=np.float64))
        return {
            "source": str(sdud_path.name),
            "total_rows": len(df),
            "positive_rows": len(log_vals),
            "log_mean": float(np.mean(log_vals)),
            "log_std": float(np.std(log_vals, ddof=1)),
        }
    # Deterministic fallback calibrated from the verified cms_medicaid_sdud_real.csv snapshot.
    return {
        "source": "cms_medicaid_sdud_real.csv (recorded moments; REAL_DATA_DIR unset)",
        "total_rows": 20000,
        "positive_rows": 8206,
        "log_mean": 7.041125179698308,
        "log_std": 1.6025957308762175,
    }


def generate_staggered_panel(
    rng: np.random.Generator,
    years: np.ndarray,
    cohort_cluster_counts: list[tuple[int, int]],
    units_per_cluster: int,
    catt_params: dict[int, tuple[float, float]],
    base_level: float,
    alpha_sd: float,
    cluster_shock_sd: float,
    idio_sd: float,
) -> pd.DataFrame:
    """Generate a balanced staggered adoption state-year panel with heterogeneous cohorts."""
    n_periods = len(years)
    cluster_cohorts: list[int] = []
    for cohort_year, n_cl in cohort_cluster_counts:
        cluster_cohorts.extend([cohort_year] * n_cl)
    n_clusters = len(cluster_cohorts)
    n_units = n_clusters * units_per_cluster

    state_labels = [f"state_{c + 1:02d}" for c in range(n_clusters)]
    dt = (years - years[0]).astype(np.float64)
    lambda_t = 0.045 * dt - 0.0012 * (dt ** 2)

    # Pre-allocate full arrays in deterministic (unit, year) order.
    unit_ids = np.repeat([f"unit_{u:04d}" for u in range(n_units)], n_periods)
    year_col = np.tile(years, n_units)
    cluster_idx = np.repeat(np.arange(n_clusters), units_per_cluster * n_periods)
    cluster_col = np.asarray(state_labels, dtype=object)[cluster_idx]
    cohort_per_unit = np.repeat(np.asarray(cluster_cohorts, dtype=np.int64), units_per_cluster)
    cohort_col = np.repeat(cohort_per_unit, n_periods)

    # Treatment indicator: absorbing D_it = 1{E_i > 0 and t >= E_i}.
    treatment = ((cohort_col > 0) & (year_col >= cohort_col)).astype(np.int64)

    # Heterogeneous cohort-specific dynamic treatment effects: CATT(e, l) = intercept + slope * l.
    tau = np.zeros(n_units * n_periods, dtype=np.float64)
    for cohort_year, (intercept, slope) in catt_params.items():
        mask = (cohort_col == cohort_year) & (year_col >= cohort_year)
        rel_t = (year_col[mask] - cohort_year).astype(np.float64)
        tau[mask] = intercept + slope * rel_t

    alpha_i = rng.normal(0.0, alpha_sd, size=n_units)
    unit_ar_init = rng.normal(0.0, 1.0, size=n_units)
    cluster_time_shocks = rng.normal(0.0, cluster_shock_sd, size=(n_clusters, n_periods))
    eps_raw = rng.normal(0.0, idio_sd, size=(n_units, n_periods))

    # Mild within-unit AR(1) serial correlation (rho = 0.25) so cluster-robust SEs matter.
    eps = np.empty_like(eps_raw)
    eps[:, 0] = 0.25 * idio_sd * unit_ar_init + eps_raw[:, 0]
    for s in range(1, n_periods):
        eps[:, s] = 0.25 * eps[:, s - 1] + eps_raw[:, s]

    # Map cluster-time shocks onto each unit row.
    unit_cluster = np.repeat(np.arange(n_clusters), units_per_cluster)
    y_mat = (
        base_level
        + alpha_i[:, None]
        + lambda_t[None, :]
        + cluster_time_shocks[unit_cluster, :]
        + eps
    )
    outcome = y_mat.ravel() + tau

    return pd.DataFrame(
        {
            "unit_id": unit_ids,
            "year": year_col,
            "outcome": outcome,
            "treatment": treatment,
            "cluster_id": cluster_col,
            "state": cluster_col,
            "cohort": cohort_col,
        }
    )


def generate_switching_panel(
    rng: np.random.Generator,
    years: np.ndarray,
    n_clusters: int,
    units_per_cluster: int,
    base_level: float,
    alpha_sd: float,
    cluster_shock_sd: float,
    idio_sd: float,
) -> pd.DataFrame:
    """Generate a balanced non-staggered policy panel with joiners, leavers, and reversals."""
    n_periods = len(years)
    n_units = n_clusters * units_per_cluster
    state_labels = [f"state_{c + 1:02d}" for c in range(n_clusters)]
    dt = (years - years[0]).astype(np.float64)
    lambda_t = 0.04 * dt - 0.001 * (dt ** 2)

    # 5 cluster types (10 clusters each for N=200, units_per_cluster=4, G=50):
    #   0: never-treated stayer (D=0 all years)
    #   1: always-treated stayer (D=1 all years)
    #   2: persistent joiner (0 -> 1 in 2015)
    #   3: reversing joiner (0 -> 1 in 2016, reverts 1 -> 0 in 2019)
    #   4: leaver (1 -> 0 in 2017)
    d_mat = np.zeros((n_units, n_periods), dtype=np.int64)
    tau_mat = np.zeros((n_units, n_periods), dtype=np.float64)
    unit_cluster = np.repeat(np.arange(n_clusters), units_per_cluster)
    for u in range(n_units):
        grp = unit_cluster[u] % 5
        if grp == 0:
            d_mat[u, :] = 0
        elif grp == 1:
            d_mat[u, :] = 1
            tau_mat[u, :] = 0.45
        elif grp == 2:
            on = years >= 2015
            d_mat[u, on] = 1
            tau_mat[u, on] = 0.38 + 0.05 * (years[on] - 2015)
        elif grp == 3:
            on = (years >= 2016) & (years <= 2018)
            d_mat[u, on] = 1
            tau_mat[u, on] = 0.42 + 0.04 * (years[on] - 2016)
        else:
            on = years < 2017
            d_mat[u, on] = 1
            tau_mat[u, on] = 0.52

    alpha_i = rng.normal(0.0, alpha_sd, size=n_units)
    cluster_time_shocks = rng.normal(0.0, cluster_shock_sd, size=(n_clusters, n_periods))
    eps_raw = rng.normal(0.0, idio_sd, size=(n_units, n_periods))
    eps = np.empty_like(eps_raw)
    eps[:, 0] = eps_raw[:, 0]
    for s in range(1, n_periods):
        eps[:, s] = 0.20 * eps[:, s - 1] + eps_raw[:, s]

    y_mat = (
        base_level
        + alpha_i[:, None]
        + lambda_t[None, :]
        + cluster_time_shocks[unit_cluster, :]
        + eps
        + tau_mat
    )

    unit_ids = np.repeat([f"sw_{u:04d}" for u in range(n_units)], n_periods)
    year_col = np.tile(years, n_units)
    cluster_col = np.asarray(state_labels, dtype=object)[np.repeat(unit_cluster, n_periods)]
    return pd.DataFrame(
        {
            "unit_id": unit_ids,
            "year": year_col,
            "outcome": y_mat.ravel(),
            "treatment": d_mat.ravel(),
            "cluster_id": cluster_col,
            "state": cluster_col,
        }
    )


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    calib = load_cms_sdud_calibration()
    base_level = calib["log_mean"]
    # Anchor unit FE dispersion to a scaled fraction of CMS SDUD log-reimbursement SD.
    alpha_sd = 0.25 * calib["log_std"]

    rng = np.random.default_rng(SEED)

    # (a) parity.csv: N=200 units, T=10 years (2012..=2021) -> 2,000 rows, 50 state clusters.
    parity_years = np.arange(2012, 2022, dtype=np.int64)
    parity_cohorts = [
        (2014, 18),  # 72 units (early ACA wave)
        (2016, 10),  # 40 units (MT/LA wave)
        (2019, 7),   # 28 units (VA/ME wave)
        (0, 15),     # 60 units (non-expansion controls)
    ]
    parity_catt = {
        2014: (0.35, 0.08),
        2016: (0.50, 0.12),
        2019: (0.62, 0.10),
    }
    parity_df = generate_staggered_panel(
        rng=rng,
        years=parity_years,
        cohort_cluster_counts=parity_cohorts,
        units_per_cluster=4,
        catt_params=parity_catt,
        base_level=base_level,
        alpha_sd=alpha_sd,
        cluster_shock_sd=0.04,
        idio_sd=0.14,
    )
    parity_path = DATA_DIR / "parity.csv"
    parity_df.to_csv(parity_path, index=False, float_format="%.17g")

    # (b) scale.csv: N=2,000 units, T=20 years (2006..=2025) -> 40,000 rows, 50 state clusters.
    # Cohort waves anchored to KFF-verified ACA Medicaid expansion implementation years.
    scale_years = np.arange(2006, 2026, dtype=np.int64)
    scale_cohorts = [
        (2014, 18),  # 720 units
        (2015, 5),   # 200 units (PA/IN/AK wave)
        (2016, 4),   # 160 units (MT/LA wave)
        (2019, 3),   # 120 units (VA/ME wave)
        (2020, 4),   # 160 units (ID/UT/NE wave)
        (2021, 3),   # 120 units (OK/MO wave)
        (2023, 3),   # 120 units (SD/NC wave)
        (0, 10),     # 400 units (never-treated controls)
    ]
    scale_catt = {
        2014: (0.32, 0.06),
        2015: (0.40, 0.08),
        2016: (0.48, 0.09),
        2019: (0.55, 0.07),
        2020: (0.58, 0.06),
        2021: (0.62, 0.05),
        2023: (0.68, 0.04),
    }
    scale_df = generate_staggered_panel(
        rng=rng,
        years=scale_years,
        cohort_cluster_counts=scale_cohorts,
        units_per_cluster=40,
        catt_params=scale_catt,
        base_level=base_level,
        alpha_sd=alpha_sd,
        cluster_shock_sd=0.05,
        idio_sd=0.18,
    )
    scale_path = DATA_DIR / "scale.csv"
    scale_df.to_csv(scale_path, index=False, float_format="%.17g")

    # (c) parity_switching.csv: N=200 units, T=10 years (2012..=2021) -> 2,000 rows, ON/OFF switchers.
    switching_df = generate_switching_panel(
        rng=rng,
        years=parity_years,
        n_clusters=50,
        units_per_cluster=4,
        base_level=base_level,
        alpha_sd=alpha_sd,
        cluster_shock_sd=0.04,
        idio_sd=0.14,
    )
    switching_path = DATA_DIR / "parity_switching.csv"
    switching_df.to_csv(switching_path, index=False, float_format="%.17g")

    manifest = {
        "seed": SEED,
        "calibration": calib,
        "datasets": {
            "parity": {
                "path": str(parity_path.relative_to(Path(__file__).resolve().parent.parent)),
                "rows": len(parity_df),
                "n_units": int(parity_df["unit_id"].nunique()),
                "n_periods": int(parity_df["year"].nunique()),
                "n_clusters": int(parity_df["cluster_id"].nunique()),
                "size_bytes": int(parity_path.stat().st_size),
                "design": "staggered_binary",
            },
            "scale": {
                "path": str(scale_path.relative_to(Path(__file__).resolve().parent.parent)),
                "rows": len(scale_df),
                "n_units": int(scale_df["unit_id"].nunique()),
                "n_periods": int(scale_df["year"].nunique()),
                "n_clusters": int(scale_df["cluster_id"].nunique()),
                "size_bytes": int(scale_path.stat().st_size),
                "design": "staggered_binary",
            },
            "parity_switching": {
                "path": str(switching_path.relative_to(Path(__file__).resolve().parent.parent)),
                "rows": len(switching_df),
                "n_units": int(switching_df["unit_id"].nunique()),
                "n_periods": int(switching_df["year"].nunique()),
                "n_clusters": int(switching_df["cluster_id"].nunique()),
                "size_bytes": int(switching_path.stat().st_size),
                "design": "non_staggered_switching",
            },
        },
    }
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
