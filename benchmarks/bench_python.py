"""Independent vectorized Python reference & benchmark oracle for didimp-rs.

Implements:
  1. Sun & Abraham (2021) interaction-weighted (IW) event-study estimator via
     exact two-way FE projection (balanced fast path + Schur Cholesky fallback),
     rank-revealing QR / statsmodels OLS, exact cohort-share aggregation, and all
     four variance/DOF conventions (plug_in_nested, plug_in_full, full_if_nested,
     plug_in_asymptotic).
  2. de Chaisemartin & D'Haultfoeuille (2020/2024) DID_M, DID_M^pl, dynamic DID_l,
     and placebo DID_l^pl for binary or discrete ordered treatment with joiners,
     leavers, and reversals, plus analytical IF covariance, joint Wald test, and
     vectorized cluster pairs bootstrap.
  3. Rambachan & Roth (2023) HonestDiD sensitivity bounds (Delta^SD smoothness and
     Delta^RM relative magnitudes) via scipy.optimize.linprog (HiGHS), exact FLCI,
     Conditional and Hybrid ARP confidence sets, and breakdown values.

Writes JSON results to benchmarks/python_results.json.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import scipy.linalg as la
import scipy.optimize as opt
import scipy.sparse as sp
import statsmodels.api as sm
from scipy import special, stats

BENCH_DIR = Path(__file__).resolve().parent
DATA_DIR = BENCH_DIR / "data"
RESULTS_PATH = BENCH_DIR / "python_results.json"


def peak_rss_mb() -> float:
    """Return process peak RSS in MiB (handles macOS bytes vs Linux KiB)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024.0 * 1024.0)
    return float(rss) / 1024.0


def load_panel(path: Path) -> dict[str, Any]:
    """Load CSV panel using the same canonical (unit, time) indexing as didimp-core."""
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}

    def pick(candidates: list[str], required: bool = True) -> str | None:
        for cand in candidates:
            if cand in cols:
                return cols[cand]
        if required:
            raise ValueError(f"Could not find column from {candidates} in {list(df.columns)}")
        return None

    unit_col = pick(["unit", "unit_id", "id", "state", "state_id", "entity", "firm", "i"])
    time_col = pick(["time", "year", "period", "t", "quarter", "record_year"])
    outcome_col = pick(["outcome", "y", "depvar", "value", "log_outcome", "log_spend"])
    treat_col = pick(["treatment", "d", "treated", "treat", "post_treat", "policy", "expanded"])
    weight_col = pick(["weight", "weights", "w"], required=False)
    cluster_col = pick(["cluster", "cluster_id", "cl"], required=False)

    assert unit_col and time_col and outcome_col and treat_col
    units_raw = df[unit_col].astype(str).to_numpy()
    times_raw = df[time_col].to_numpy(dtype=np.int64)
    y_raw = df[outcome_col].to_numpy(dtype=np.float64)
    d_raw = df[treat_col].to_numpy(dtype=np.float64)
    w_raw = df[weight_col].to_numpy(dtype=np.float64) if weight_col else np.ones(len(df), dtype=np.float64)
    c_raw = df[cluster_col].astype(str).to_numpy() if cluster_col else units_raw

    unit_labels = sorted(set(units_raw.tolist()))
    periods = np.array(sorted(set(times_raw.tolist())), dtype=np.int64)
    cluster_labels = sorted(set(c_raw.tolist()))

    u_map = {s: i for i, s in enumerate(unit_labels)}
    t_map = {int(t): i for i, t in enumerate(periods.tolist())}
    c_map = {s: i for i, s in enumerate(cluster_labels)}

    u_idx = np.fromiter((u_map[s] for s in units_raw), dtype=np.int64, count=len(df))
    t_idx = np.fromiter((t_map[int(t)] for t in times_raw), dtype=np.int64, count=len(df))
    c_idx = np.fromiter((c_map[s] for s in c_raw), dtype=np.int64, count=len(df))

    order = np.lexsort((t_idx, u_idx))
    u_idx = u_idx[order]
    t_idx = t_idx[order]
    c_idx = c_idx[order]
    y = y_raw[order]
    d = d_raw[order]
    w = w_raw[order]

    n_units = len(unit_labels)
    n_periods = len(periods)
    is_balanced = len(y) == n_units * n_periods
    is_unweighted = bool(np.all(w == w[0]))

    return {
        "unit_labels": unit_labels,
        "periods": periods,
        "cluster_labels": cluster_labels,
        "unit_idx": u_idx,
        "time_idx": t_idx,
        "cluster_idx": c_idx,
        "outcome": y,
        "treatment": d,
        "weights": w,
        "n_obs": len(y),
        "n_units": n_units,
        "n_periods": n_periods,
        "n_clusters": len(cluster_labels),
        "is_balanced": is_balanced,
        "is_unweighted": is_unweighted,
        "min_time": int(periods[0]),
        "max_time": int(periods[-1]),
    }


# ============================================================================
# 1. Sun & Abraham (2021) Interaction-Weighted (IW) Event-Study Estimator
# ============================================================================


def count_bipartite_components(n_units: int, n_periods: int, u_idx: np.ndarray, t_idx: np.ndarray) -> int:
    """Count connected components in the unit-period bipartite graph via CSR BFS."""
    if len(u_idx) == 0:
        return 0
    adj_u: list[list[int]] = [[] for _ in range(n_units)]
    adj_t: list[list[int]] = [[] for _ in range(n_periods)]
    for u, t in zip(u_idx.tolist(), t_idx.tolist(), strict=True):
        adj_u[u].append(t)
        adj_t[t].append(u)
    vis_u = [False] * n_units
    vis_t = [False] * n_periods
    comps = 0
    for u0 in range(n_units):
        if vis_u[u0] or not adj_u[u0]:
            continue
        comps += 1
        stack: list[tuple[bool, int]] = [(True, u0)]
        vis_u[u0] = True
        while stack:
            is_u, node = stack.pop()
            if is_u:
                for t in adj_u[node]:
                    if not vis_t[t]:
                        vis_t[t] = True
                        stack.append((False, t))
            else:
                for u in adj_t[node]:
                    if not vis_u[u]:
                        vis_u[u] = True
                        stack.append((True, u))
    return comps


def project_twoway_fe(
    values: np.ndarray,
    n_units: int,
    n_periods: int,
    u_idx: np.ndarray,
    t_idx: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Exact weighted two-way FE projection for vector or 2D matrix."""
    is_1d = values.ndim == 1
    mat = values[:, None] if is_1d else values
    m, k = mat.shape
    is_bal = m == n_units * n_periods
    is_unw = bool(np.all(weights == weights[0]))

    if is_bal and is_unw:
        # Balanced unweighted exact O(M*K) fast path.
        order = np.lexsort((t_idx, u_idx))
        inv_order = np.empty_like(order)
        inv_order[order] = np.arange(m)
        arr = mat[order].reshape(n_units, n_periods, k)
        u_mean = arr.mean(axis=1, keepdims=True)
        t_mean = arr.mean(axis=0, keepdims=True)
        g_mean = arr.mean(axis=(0, 1), keepdims=True)
        out = (arr - u_mean - t_mean + g_mean).reshape(m, k)[inv_order]
        return (out[:, 0] if is_1d else out), 1

    # General unbalanced / weighted exact Schur-complement Cholesky.
    w_u = np.bincount(u_idx, weights=weights, minlength=n_units)
    w_t = np.bincount(t_idx, weights=weights, minlength=n_periods)
    b_sp = sp.csr_matrix((weights, (u_idx, t_idx)), shape=(n_units, n_periods))
    inv_wu_b = sp.diags(np.where(w_u > 0.0, 1.0 / w_u, 0.0)) @ b_sp
    s_mat = np.diag(w_t) - (b_sp.T @ inv_wu_b).toarray()

    # Connected components & anchor period per component.
    n_comp = count_bipartite_components(n_units, n_periods, u_idx, t_idx)
    adj_u: list[list[int]] = [[] for _ in range(n_units)]
    adj_t: list[list[int]] = [[] for _ in range(n_periods)]
    for u, t in zip(u_idx.tolist(), t_idx.tolist(), strict=True):
        adj_u[u].append(t)
        adj_t[t].append(u)
    vis_u = [False] * n_units
    vis_t = [False] * n_periods
    anchors: set[int] = set()
    for t0 in range(n_periods):
        if vis_t[t0] or not adj_t[t0]:
            continue
        anchors.add(t0)
        stack: list[tuple[bool, int]] = [(False, t0)]
        vis_t[t0] = True
        while stack:
            is_u, node = stack.pop()
            if is_u:
                for t in adj_u[node]:
                    if not vis_t[t]:
                        vis_t[t] = True
                        stack.append((False, t))
            else:
                for u in adj_t[node]:
                    if not vis_u[u]:
                        vis_u[u] = True
                        stack.append((True, u))
    free_t = np.array([t for t in range(n_periods) if t not in anchors], dtype=np.int64)

    wv = mat * weights[:, None]
    u_sp = sp.csr_matrix((np.ones(m), (u_idx, np.arange(m))), shape=(n_units, m))
    t_sp = sp.csr_matrix((np.ones(m), (t_idx, np.arange(m))), shape=(n_periods, m))
    b_n = u_sp @ wv
    b_t = t_sp @ wv
    rhs = b_t - (b_sp.T @ (b_n / w_u[:, None]))
    lam = np.zeros((n_periods, k), dtype=np.float64)
    if len(free_t) > 0:
        s_red = s_mat[np.ix_(free_t, free_t)]
        chol = la.cho_factor(s_red, lower=True)
        lam[free_t] = la.cho_solve(chol, rhs[free_t])
    alpha = (b_n - (b_sp @ lam)) / w_u[:, None]
    out = mat - alpha[u_idx] - lam[t_idx]
    return (out[:, 0] if is_1d else out), n_comp


def _infer_stats(est: float, se: float, df_t: float, crit: float) -> dict[str, float]:
    ci_lo = est - crit * se
    ci_hi = est + crit * se
    if se <= 0.0:
        t_stat = 0.0 if est == 0.0 else math.copysign(math.inf, est)
        p_val = 1.0 if est == 0.0 else 0.0
    else:
        t_stat = est / se
        p_val = float(np.clip(2.0 * stats.t.sf(abs(t_stat), df_t), 0.0, 1.0))
    return {
        "estimate": float(est),
        "std_error": float(se),
        "t_stat": float(t_stat),
        "p_value": p_val,
        "ci_lower": float(ci_lo),
        "ci_upper": float(ci_hi),
    }


def estimate_sun_abraham(
    panel: dict[str, Any],
    ref_period: int = -1,
    alpha: float = 0.05,
    verify_statsmodels: bool = False,
    single_variant: bool = False,
) -> dict[str, Any]:
    """Compute Sun & Abraham (2021) IW estimator (single plug_in_nested or all 4 variants)."""
    n_u_all = panel["n_units"]
    periods = panel["periods"]
    u_all = panel["unit_idx"]
    t_all = panel["time_idx"]
    c_all = panel["cluster_idx"]
    y_all = panel["outcome"]
    d_all = panel["treatment"]
    w_all = panel["weights"]
    t_min = panel["min_time"]

    # Validate binary staggered adoption & determine cohort E_i per unit.
    if not (np.all((np.abs(d_all) <= 1e-12) | (np.abs(d_all - 1.0) <= 1e-12))):
        return {"applicable": False, "reason": "non-binary treatment (use dcdh)"}

    # Canonical order is already (unit_idx, time_idx).
    d_bin = (np.abs(d_all - 1.0) <= 1e-12)
    unit_cohort: list[int | None] = [None] * n_u_all
    is_always = np.zeros(n_u_all, dtype=bool)
    has_never = False
    adopting: set[int] = set()

    # Slice per unit via searchsorted/boundaries (fast O(M)).
    split_idx = np.flatnonzero(np.diff(u_all)) + 1
    starts = np.concatenate(([0], split_idx))
    ends = np.concatenate((split_idx, [len(u_all)]))
    for u, s, e in zip(u_all[starts].tolist(), starts.tolist(), ends.tolist(), strict=True):
        du = d_bin[s:e]
        tu = periods[t_all[s:e]]
        if np.any(np.diff(du.astype(np.int8)) < 0):
            return {"applicable": False, "reason": f"non-staggered reversal at unit {panel['unit_labels'][u]}"}
        if np.all(du):
            unit_cohort[u] = int(tu[0])
            is_always[u] = True
        elif not np.any(du):
            unit_cohort[u] = None
            has_never = True
        else:
            coh = int(tu[np.argmax(du)])
            unit_cohort[u] = coh
            if coh <= t_min:
                is_always[u] = True
            else:
                adopting.add(coh)

    adopting_sorted = sorted(adopting)
    n_always_dropped = int(np.sum(is_always))
    if has_never:
        ctrl_coh: int | None = None
    elif len(adopting_sorted) >= 2:
        ctrl_coh = adopting_sorted[-1]
    else:
        return {"applicable": False, "reason": "no control cohort available"}

    keep = ~is_always[u_all]
    n_post_ctrl_dropped = 0
    if ctrl_coh is not None:
        cal_t_all = periods[t_all]
        drop_post = keep & (cal_t_all >= ctrl_coh)
        n_post_ctrl_dropped = int(np.sum(drop_post))
        keep = keep & (cal_t_all < ctrl_coh)

    u_kept = u_all[keep]
    t_kept = t_all[keep]
    c_kept = c_all[keep]
    y_est = y_all[keep]
    w_est = w_all[keep]
    m_est = len(y_est)

    _, u_est = np.unique(u_kept, return_inverse=True)
    _, t_est = np.unique(t_kept, return_inverse=True)
    _, c_est = np.unique(c_kept, return_inverse=True)
    n_units_est = int(u_est.max()) + 1
    n_periods_est = int(t_est.max()) + 1
    n_clusters_est = int(c_est.max()) + 1

    # Enumerate estimable (cohort, rel_time) cells.
    obs_coh = np.array([-1 if unit_cohort[u] is None else unit_cohort[u] for u in u_kept], dtype=np.int64)
    obs_cal_t = periods[t_kept]
    is_treated_coh = (obs_coh > 0) & (obs_coh != (-1 if ctrl_coh is None else ctrl_coh))
    obs_rel = obs_cal_t - obs_coh
    valid_cell_mask = is_treated_coh & (obs_rel != ref_period)

    cell_pairs = sorted(
        set(zip(obs_coh[valid_cell_mask].tolist(), obs_rel[valid_cell_mask].tolist(), strict=True))
    )
    n_cells = len(cell_pairs)
    cell_to_col = {pair: idx for idx, pair in enumerate(cell_pairs)}

    z_mat = np.zeros((m_est, n_cells), dtype=np.float64)
    obs_cell_idx = np.full(m_est, -1, dtype=np.int64)
    valid_rows = np.flatnonzero(valid_cell_mask)
    for r in valid_rows.tolist():
        col = cell_to_col[(int(obs_coh[r]), int(obs_rel[r]))]
        z_mat[r, col] = 1.0
        obs_cell_idx[r] = col

    cell_weight = np.bincount(obs_cell_idx[valid_rows], weights=w_est[valid_rows], minlength=n_cells)
    cell_n_obs = np.bincount(obs_cell_idx[valid_rows], minlength=n_cells)

    # Exact FWL two-way fixed effects projection.
    stacked = np.column_stack([y_est, z_mat])
    proj, n_comp = project_twoway_fe(stacked, n_units_est, n_periods_est, u_est, t_est, w_est)
    sw = np.sqrt(w_est)
    y_tilde_w = proj[:, 0] * sw
    z_tilde_w = proj[:, 1:] * sw[:, None]

    # Column-pivoted Householder QR for exact rank revelation and well-conditioned bread inverse.
    q_mat, r_mat, piv = la.qr(z_tilde_w, mode="economic", pivoting=True)
    diag_abs = np.abs(np.diag(r_mat))
    tol = max(m_est, n_cells) * np.finfo(np.float64).eps * (diag_abs[0] if len(diag_abs) > 0 else 0.0)
    rank = int(np.sum(diag_abs > tol))
    kept_cols = piv[:rank]
    dropped_cols = piv[rank:]

    q1 = q_mat[:, :rank]
    r11 = r_mat[:rank, :rank]
    beta_kept = la.solve_triangular(r11, q1.T @ y_tilde_w, lower=False)
    z_kept = z_tilde_w[:, kept_cols]
    resid_w = y_tilde_w - z_kept @ beta_kept
    r11_inv = la.solve_triangular(r11, np.eye(rank), lower=False)
    bread = r11_inv @ r11_inv.T

    # Cross-check against statsmodels.api.OLS on parity datasets to confirm independent library parity.
    if verify_statsmodels and rank > 0:
        sm_res = sm.OLS(y_tilde_w, z_kept).fit()
        sm_diff = float(np.max(np.abs(sm_res.params - beta_kept)))
        if sm_diff > 1e-10:
            raise RuntimeError(f"statsmodels.OLS vs SciPy QR mismatch: {sm_diff:.3e}")

    kept_pos_of_col: dict[int, int] = {int(c): pos for pos, c in enumerate(kept_cols.tolist())}

    # Check FE nesting inside clusters.
    u_cl = np.full(n_units_est, -1, dtype=np.int64)
    t_cl = np.full(n_periods_est, -1, dtype=np.int64)
    unit_nested = True
    period_nested = True
    for r in range(m_est):
        u, t, g = int(u_est[r]), int(t_est[r]), int(c_est[r])
        if u_cl[u] == -1:
            u_cl[u] = g
        elif u_cl[u] != g:
            unit_nested = False
        if t_cl[t] == -1:
            t_cl[t] = g
        elif t_cl[t] != g:
            period_nested = False

    d_fe = n_units_est + n_periods_est - n_comp
    if unit_nested and period_nested:
        non_nested_fe_dof = 0
    elif unit_nested:
        non_nested_fe_dof = max(n_periods_est - n_comp, 0)
    elif period_nested:
        non_nested_fe_dof = max(n_units_est - n_comp, 0)
    else:
        non_nested_fe_dof = d_fe

    # Sparse cluster score aggregation: u_g = sum_{(i,t) in g} z_{kept,it} * e_{w,it}.
    cl_sp = sp.csr_matrix((np.ones(m_est), (c_est, np.arange(m_est))), shape=(n_clusters_est, m_est))
    u_scores = cl_sp @ (z_kept * resid_w[:, None])  # (G, p)
    h_cluster = u_scores @ bread.T  # (G, p)
    param_var_raw = np.sum(h_cluster ** 2, axis=0)

    # Group kept cells by relative time l.
    by_rel: dict[int, list[int]] = {}
    for col_idx, (_e, rel) in enumerate(cell_pairs):
        if col_idx in kept_pos_of_col:
            by_rel.setdefault(rel, []).append(col_idx)
    horizons = sorted(by_rel.keys())
    n_h = len(horizons)

    w_agg = np.zeros((n_h, rank), dtype=np.float64)
    nu_hat = np.zeros(n_h, dtype=np.float64)
    h_tot_w = np.zeros(n_h, dtype=np.float64)
    h_n_coh = np.zeros(n_h, dtype=np.int64)
    cell_share = np.zeros(n_cells, dtype=np.float64)
    cell_to_h = np.full(n_cells, -1, dtype=np.int64)

    for h_idx, rel in enumerate(horizons):
        cols_h = by_rel[rel]
        w_tot = float(np.sum(cell_weight[cols_h]))
        h_tot_w[h_idx] = w_tot
        h_n_coh[h_idx] = len(cols_h)
        acc = 0.0
        for col in cols_h:
            share = float(cell_weight[col]) / w_tot
            cell_share[col] = share
            cell_to_h[col] = h_idx
            pos = kept_pos_of_col[col]
            w_agg[h_idx, pos] = share
            acc += share * float(beta_kept[pos])
        nu_hat[h_idx] = acc

    psi_delta = h_cluster @ w_agg.T  # (G, L)

    # Overall post-treatment ATT (l >= 0) weights.
    post_cells = [c for c, (_e, rel) in enumerate(cell_pairs) if rel >= 0 and c in kept_pos_of_col]
    w_plus = float(np.sum(cell_weight[post_cells])) if post_cells else 0.0
    w_att = np.zeros(rank, dtype=np.float64)
    post_set = set(post_cells)
    att_overall_est = 0.0
    for c in post_cells:
        share = float(cell_weight[c]) / w_plus
        pos = kept_pos_of_col[c]
        w_att[pos] = share
        att_overall_est += share * float(beta_kept[pos])
    psi_att_delta = h_cluster @ w_att

    if not single_variant:
        # Proposition 6 cohort-share influence term psi^(w) (only needed for full_if_nested).
        psi_w = np.zeros((n_clusters_est, n_h), dtype=np.float64)
        for r in valid_rows.tolist():
            col = int(obs_cell_idx[r])
            h_idx = int(cell_to_h[col])
            if h_idx < 0:
                continue
            pos = kept_pos_of_col[col]
            contrib = (float(w_est[r]) / h_tot_w[h_idx]) * (float(beta_kept[pos]) - nu_hat[h_idx])
            psi_w[int(c_est[r]), h_idx] += contrib
        psi_full = psi_delta + psi_w

        psi_att_w = np.zeros(n_clusters_est, dtype=np.float64)
        if post_cells:
            for r in valid_rows.tolist():
                col = int(obs_cell_idx[r])
                if col not in post_set:
                    continue
                pos = kept_pos_of_col[col]
                psi_att_w[int(c_est[r])] += (float(w_est[r]) / w_plus) * (float(beta_kept[pos]) - att_overall_est)
        psi_att_full = psi_att_delta + psi_att_w
    else:
        psi_full = psi_delta
        psi_att_full = psi_att_delta

    post_h_idx = [i for i, rel in enumerate(horizons) if rel >= 0]
    df_t = float(n_clusters_est - 1)
    crit = float(stats.t.ppf(1.0 - 0.5 * alpha, df_t))

    def build_variant(psi: np.ndarray, psi_att: np.ndarray, dof_mode: str, include_cells: bool) -> dict[str, Any]:
        g_f = float(n_clusters_est)
        m_f = float(m_est)
        if dof_mode == "nested":
            c_dof = (g_f / (g_f - 1.0)) * ((m_f - 1.0) / (m_f - (rank + non_nested_fe_dof)))
        elif dof_mode == "full":
            c_dof = (g_f / (g_f - 1.0)) * ((m_f - 1.0) / (m_f - (rank + d_fe)))
        elif dof_mode == "cluster":
            c_dof = g_f / (g_f - 1.0)
        else:
            c_dof = 1.0

        vcov = c_dof * (psi.T @ psi)
        vcov = 0.5 * (vcov + vcov.T)
        np.fill_diagonal(vcov, np.maximum(np.diag(vcov), 0.0))

        es_list = []
        for h_idx, rel in enumerate(horizons):
            se = math.sqrt(max(float(vcov[h_idx, h_idx]), 0.0))
            st = _infer_stats(float(nu_hat[h_idx]), se, df_t, crit)
            st["event_time"] = int(rel)
            st["n_cohorts"] = int(h_n_coh[h_idx])
            st["total_weight"] = float(h_tot_w[h_idx])
            es_list.append(st)

        att_ov = None
        if post_cells:
            se_ov = math.sqrt(max(c_dof * float(np.dot(psi_att, psi_att)), 0.0))
            att_ov = _infer_stats(att_overall_est, se_ov, df_t, crit)

        att_eq = None
        if post_h_idx:
            est_eq = float(np.mean(nu_hat[post_h_idx]))
            psi_eq = np.mean(psi[:, post_h_idx], axis=1)
            se_eq = math.sqrt(max(c_dof * float(np.dot(psi_eq, psi_eq)), 0.0))
            att_eq = _infer_stats(est_eq, se_eq, df_t, crit)

        out: dict[str, Any] = {
            "applicable": True,
            "ref_periods": [ref_period],
            "att_overall": att_ov,
            "att_equal_horizon": att_eq,
            "event_study": es_list,
            "vcov": vcov.tolist(),
            "diagnostics": {
                "n_obs": m_est,
                "n_units": n_units_est,
                "n_periods": n_periods_est,
                "n_clusters": n_clusters_est,
                "n_always_treated_dropped": n_always_dropped,
                "n_post_control_obs_dropped": n_post_ctrl_dropped,
                "control_cohort_used": ctrl_coh,
                "n_fe_components": n_comp,
                "absorbed_fe_dof": d_fe,
                "non_nested_fe_dof": non_nested_fe_dof,
                "design_rank": rank,
                "dof_scale_factor": float(c_dof),
                "n_dropped_cells": len(dropped_cols),
            },
        }
        if include_cells:
            param_se = np.sqrt(np.maximum(c_dof * param_var_raw, 0.0))
            cells_out = []
            for col_idx, (coh, rel) in enumerate(cell_pairs):
                if col_idx in kept_pos_of_col:
                    pos = kept_pos_of_col[col_idx]
                    cells_out.append(
                        {
                            "cohort": int(coh),
                            "event_time": int(rel),
                            "estimate": float(beta_kept[pos]),
                            "std_error": float(param_se[pos]),
                            "cohort_share": float(cell_share[col_idx]),
                            "cell_weight": float(cell_weight[col_idx]),
                            "n_obs": int(cell_n_obs[col_idx]),
                        }
                    )
            out["cohort_cells"] = cells_out
        return out

    if single_variant:
        return {
            "applicable": True,
            "plug_in_nested": build_variant(psi_delta, psi_att_delta, "nested", False),
        }

    return {
        "applicable": True,
        "plug_in_nested": build_variant(psi_delta, psi_att_delta, "nested", True),
        "plug_in_full": build_variant(psi_delta, psi_att_delta, "full", False),
        "full_if_nested": build_variant(psi_full, psi_att_full, "nested", False),
        "plug_in_asymptotic": build_variant(psi_delta, psi_att_delta, "asym", False),
    }


# ============================================================================
# 2. de Chaisemartin & D'Haultfoeuille (2020/2024) DID_M & DID_l
# ============================================================================


def _build_dcdh_grid(panel: dict[str, Any], tol: float = 1e-12) -> dict[str, Any]:
    n_u = panel["n_units"]
    n_t = panel["n_periods"]
    u_idx = panel["unit_idx"]
    t_idx = panel["time_idx"]
    d_raw = panel["treatment"]

    sorted_d = np.sort(np.where(d_raw == 0.0, 0.0, d_raw))
    levels: list[float] = []
    for val in sorted_d.tolist():
        if not levels or abs(val - levels[-1]) > tol:
            levels.append(val)
    level_arr = np.asarray(levels, dtype=np.float64)
    n_lvl = len(level_arr)

    obs_lvl = np.empty(len(d_raw), dtype=np.int64)
    d_norm = np.where(d_raw == 0.0, 0.0, d_raw)
    pos = np.searchsorted(level_arr, d_norm, side="left")
    for i in range(len(d_norm)):
        p = int(pos[i])
        if p == 0:
            obs_lvl[i] = 0
        elif p >= n_lvl:
            obs_lvl[i] = n_lvl - 1
        elif abs(d_norm[i] - level_arr[p - 1]) <= abs(level_arr[p] - d_norm[i]):
            obs_lvl[i] = p - 1
        else:
            obs_lvl[i] = p

    obs_mask = np.zeros((n_u, n_t), dtype=bool)
    y_grid = np.zeros((n_u, n_t), dtype=np.float64)
    d_val_grid = np.zeros((n_u, n_t), dtype=np.float64)
    d_lvl_grid = np.full((n_u, n_t), -1, dtype=np.int64)
    w_grid = np.zeros((n_u, n_t), dtype=np.float64)
    c_grid = np.full((n_u, n_t), -1, dtype=np.int64)

    obs_mask[u_idx, t_idx] = True
    y_grid[u_idx, t_idx] = panel["outcome"]
    d_val_grid[u_idx, t_idx] = d_raw
    d_lvl_grid[u_idx, t_idx] = obs_lvl
    w_grid[u_idx, t_idx] = panel["weights"]
    c_grid[u_idx, t_idx] = panel["cluster_idx"]

    d0_lvl = np.full(n_u, -1, dtype=np.int64)
    d0_val = np.zeros(n_u, dtype=np.float64)
    first_sw = np.full(n_u, n_t + 10, dtype=np.int64)  # sentinel > n_t means never switches
    sw_sign = np.zeros(n_u, dtype=np.float64)
    n_multi = 0

    for u in range(n_u):
        ts = np.flatnonzero(obs_mask[u])
        if len(ts) == 0:
            continue
        base_lvl = int(d_lvl_grid[u, ts[0]])
        base_val = float(level_arr[base_lvl])
        d0_lvl[u] = base_lvl
        d0_val[u] = base_val
        prev_lvl = base_lvl
        switches = 0
        for t in ts[1:].tolist():
            cur = int(d_lvl_grid[u, t])
            if cur != prev_lvl:
                switches += 1
                prev_lvl = cur
            if first_sw[u] > n_t and cur != base_lvl:
                first_sw[u] = t
                sw_sign[u] = 1.0 if level_arr[cur] > base_val else -1.0
        if switches >= 2:
            n_multi += 1

    return {
        "n_units": n_u,
        "n_periods": n_t,
        "n_clusters": panel["n_clusters"],
        "n_levels": n_lvl,
        "obs": obs_mask,
        "y": y_grid,
        "d_val": d_val_grid,
        "d_lvl": d_lvl_grid,
        "w": w_grid,
        "c": c_grid,
        "d0_lvl": d0_lvl,
        "d0_val": d0_val,
        "first_sw": first_sw,
        "sw_sign": sw_sign,
        "n_never": int(np.sum(first_sw > n_t)),
        "n_join": int(np.sum(sw_sign > 0.0)),
        "n_leave": int(np.sum(sw_sign < 0.0)),
        "n_multi": n_multi,
    }


def _normal_ci_p(est: float, se: float, z_crit: float) -> tuple[float, float, float]:
    ci_lo = est - z_crit * se
    ci_hi = est + z_crit * se
    if se <= 0.0 or not math.isfinite(se):
        p_val = 1.0 if est == 0.0 else 0.0
    else:
        p_val = float(np.clip(2.0 * special.ndtr(-abs(est / se)), 0.0, 1.0))
    return float(ci_lo), float(ci_hi), p_val


def _eval_did_m_grid(grid: dict[str, Any], is_placebo: bool) -> dict[str, Any] | None:
    n_t = grid["n_periods"]
    n_lvl = grid["n_levels"]
    n_cl = grid["n_clusters"]
    start_s = 2 if is_placebo else 1
    if n_t <= start_s:
        return None

    obs = grid["obs"]
    y = grid["y"]
    d_lvl = grid["d_lvl"]
    d_val = grid["d_val"]
    w = grid["w"]
    c = grid["c"]

    u_plus = 0.0
    v_plus = 0.0
    u_minus = 0.0
    v_minus = 0.0
    w_plus_tot = 0.0
    w_minus_tot = 0.0
    n_sw_tot = 0
    n_st_tot = 0

    cell_records: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float, float]] = []

    for s in range(start_s, n_t):
        valid = obs[:, s] & obs[:, s - 1]
        if is_placebo:
            valid = valid & obs[:, s - 2] & (d_lvl[:, s - 2] == d_lvl[:, s - 1])
            dy = y[:, s - 1] - y[:, s - 2]
        else:
            dy = y[:, s] - y[:, s - 1]
        if not np.any(valid):
            continue

        dp = d_lvl[:, s - 1]
        dc = d_lvl[:, s]
        ws = w[:, s]
        cs = c[:, s]
        dd_raw = d_val[:, s] - d_val[:, s - 1]

        for d in range(n_lvl):
            in_d = valid & (dp == d)
            if not np.any(in_d):
                continue
            m0 = in_d & (dc == d)
            mp = in_d & (dc > d)
            mm = in_d & (dc < d)
            n0 = float(np.sum(ws[m0]))
            if n0 <= 0.0:
                continue
            np_d = float(np.sum(ws[mp]))
            ddp_d = float(np.sum(ws[mp] * dd_raw[mp]))
            nm_d = float(np.sum(ws[mm]))
            ddm_d = float(np.sum(ws[mm] * (-dd_raw[mm])))
            has_p = np_d > 0.0 and ddp_d > 0.0
            has_m = nm_d > 0.0 and ddm_d > 0.0
            if not has_p and not has_m:
                continue
            mean_dy0 = float(np.sum(ws[m0] * dy[m0])) / n0
            n_st_tot += int(np.sum(m0))
            if has_p:
                mean_dyp = float(np.sum(ws[mp] * dy[mp])) / np_d
                u_plus += np_d * (mean_dyp - mean_dy0)
                v_plus += ddp_d
                w_plus_tot += np_d
                n_sw_tot += int(np.sum(mp))
            if has_m:
                mean_dym = float(np.sum(ws[mm] * dy[mm])) / nm_d
                u_minus += nm_d * (mean_dy0 - mean_dym)
                v_minus += ddm_d
                w_minus_tot += nm_d
                n_sw_tot += int(np.sum(mm))
            cell_records.append(
                (
                    np.flatnonzero(m0),
                    np.flatnonzero(mp) if has_p else np.empty(0, dtype=np.int64),
                    np.flatnonzero(mm) if has_m else np.empty(0, dtype=np.int64),
                    dy,
                    dd_raw,
                    mean_dy0,
                    n0,
                    np_d if has_p else 0.0,
                    nm_d if has_m else 0.0,
                )
            )
            # Store period s index via closures below
            cell_records[-1] = (*cell_records[-1], ws, cs)  # type: ignore[assignment]

    v_tot = v_plus + v_minus
    if v_tot <= 0.0:
        return None
    est = (u_plus + u_minus) / v_tot
    j_est = u_plus / v_plus if v_plus > 0.0 else None
    l_est = u_minus / v_minus if v_minus > 0.0 else None

    psi = np.zeros(n_cl, dtype=np.float64)
    prep_cells = []
    for rec in cell_records:
        idx0, idxp, idxm, dy, dd_raw, mean_dy0, n0, np_d, nm_d, ws, cs = rec  # type: ignore[misc]
        if len(idx0) > 0:
            c0 = (ws[idx0] / v_tot) * ((nm_d - np_d) / n0) * (dy[idx0] - mean_dy0)
            np.add.at(psi, cs[idx0], c0)
        if len(idxp) > 0:
            cp = (ws[idxp] / v_tot) * ((dy[idxp] - mean_dy0) - est * dd_raw[idxp])
            np.add.at(psi, cs[idxp], cp)
        if len(idxm) > 0:
            cm = (ws[idxm] / v_tot) * ((mean_dy0 - dy[idxm]) - est * (-dd_raw[idxm]))
            np.add.at(psi, cs[idxm], cm)
        prep_cells.append(
            {
                "c0": cs[idx0],
                "w0": ws[idx0],
                "dy0": dy[idx0],
                "cp": cs[idxp],
                "wp": ws[idxp],
                "dyp": dy[idxp],
                "ddp": dd_raw[idxp],
                "cm": cs[idxm],
                "wm": ws[idxm],
                "dym": dy[idxm],
                "ddm": -dd_raw[idxm],
            }
        )

    return {
        "estimate": float(est),
        "joiners_estimate": float(j_est) if j_est is not None else None,
        "leavers_estimate": float(l_est) if l_est is not None else None,
        "total_switcher_weight": float(w_plus_tot + w_minus_tot),
        "joiner_weight": float(w_plus_tot),
        "leaver_weight": float(w_minus_tot),
        "n_switchers": n_sw_tot,
        "n_stayers": n_st_tot,
        "psi": psi,
        "prep_cells": prep_cells,
    }


def _eval_did_horizon_grid(grid: dict[str, Any], horizon: int, is_placebo: bool) -> dict[str, Any] | None:
    n_t = grid["n_periods"]
    n_lvl = grid["n_levels"]
    n_cl = grid["n_clusters"]
    if horizon == 0 or n_t <= horizon:
        return None
    f_start = 1 + horizon if is_placebo else 1
    f_end = n_t - horizon + 1
    if f_start >= f_end:
        return None

    obs = grid["obs"]
    y = grid["y"]
    w = grid["w"]
    c = grid["c"]
    d_val = grid["d_val"]
    d0_lvl = grid["d0_lvl"]
    d0_val = grid["d0_val"]
    first_sw = grid["first_sw"]
    sw_sign = grid["sw_sign"]

    sw_num = 0.0
    n_ell = 0.0
    inst_sum = 0.0
    cum_sum = 0.0
    n_sw = 0
    n_join = 0
    n_leave = 0

    prep_cells = []
    sw_chunks = []
    ct_chunks = []

    for f in range(f_start, f_end):
        base_t = f - 1
        target_t = (f - 1 - horizon) if is_placebo else (f - 1 + horizon)
        ctrl_cutoff = f - 1 + horizon
        wt_t = base_t if is_placebo else target_t

        valid = obs[:, base_t] & obs[:, target_t] & (d0_lvl >= 0)
        is_sw = valid & (first_sw == f)
        if is_placebo:
            is_sw = is_sw & obs[:, f - 1 + horizon]
        is_ct = valid & (first_sw > ctrl_cutoff)

        dy = y[:, target_t] - y[:, base_t]
        wf = w[:, wt_t]
        cf = c[:, wt_t]

        for d in range(n_lvl):
            msw = np.flatnonzero(is_sw & (d0_lvl == d))
            mct = np.flatnonzero(is_ct & (d0_lvl == d))
            if len(msw) == 0 or len(mct) == 0:
                continue
            n0 = float(np.sum(wf[mct]))
            if n0 <= 0.0:
                continue
            mean_dy0 = float(np.sum(wf[mct] * dy[mct])) / n0
            signs = sw_sign[msw]
            w_sw = wf[msw]
            dy_sw = dy[msw]
            did_i = signs * (dy_sw - mean_dy0)

            sw_num += float(np.sum(w_sw * did_i))
            n_ell += float(np.sum(w_sw))
            n_s_signed = float(np.sum(w_sw * signs))
            n_sw += len(msw)
            n_join += int(np.sum(signs > 0.0))
            n_leave += int(np.sum(signs < 0.0))

            if not is_placebo:
                inst_d = signs * (d_val[msw, target_t] - d0_val[msw])
                inst_sum += float(np.sum(w_sw * inst_d))
                cum_d = np.zeros(len(msw), dtype=np.float64)
                for m_step in range(1, horizon + 1):
                    t_m = f - 1 + m_step
                    present = obs[msw, t_m]
                    cum_d[present] += signs[present] * (d_val[msw[present], t_m] - d0_val[msw[present]])
                cum_sum += float(np.sum(w_sw * cum_d))

            sw_chunks.append((cf[msw], w_sw, did_i))
            ct_chunks.append((cf[mct], wf[mct], dy[mct], mean_dy0, n_s_signed, n0))
            prep_cells.append(
                {
                    "c_ct": cf[mct],
                    "w_ct": wf[mct],
                    "dy_ct": dy[mct],
                    "c_sw": cf[msw],
                    "w_sw": w_sw,
                    "dy_sw": dy_sw,
                    "s_sw": signs,
                }
            )

    if n_ell <= 0.0 or n_sw == 0:
        return None
    est = sw_num / n_ell
    psi = np.zeros(n_cl, dtype=np.float64)
    for cl_s, ws_s, did_i in sw_chunks:
        np.add.at(psi, cl_s, (ws_s / n_ell) * (did_i - est))
    for cl_c, ws_c, dy_c, mean_dy0, n_s_signed, n0 in ct_chunks:
        np.add.at(psi, cl_c, -(ws_c / n_ell) * (n_s_signed / n0) * (dy_c - mean_dy0))

    return {
        "horizon": horizon,
        "event_time": (-1 - horizon) if is_placebo else (horizon - 1),
        "is_placebo": is_placebo,
        "estimate": float(est),
        "mean_instantaneous_dose": float(inst_sum / n_ell) if not is_placebo else 0.0,
        "mean_cumulative_dose": float(cum_sum / n_ell) if not is_placebo else 0.0,
        "n_switchers": n_sw,
        "n_joiners": n_join,
        "n_leavers": n_leave,
        "total_switcher_weight": float(n_ell),
        "psi": psi,
        "prep_cells": prep_cells,
    }


def _boot_did_m_vectorized(prep_cells: list[dict[str, np.ndarray]], mult_mat: np.ndarray) -> np.ndarray:
    """Evaluate DID_M across B bootstrap cluster-multiplicity columns (G x B)."""
    b_reps = mult_mat.shape[1]
    u_tot = np.zeros(b_reps, dtype=np.float64)
    v_tot = np.zeros(b_reps, dtype=np.float64)
    for cell in prep_cells:
        w0_b = mult_mat[cell["c0"]] * cell["w0"][:, None]
        n0 = w0_b.sum(axis=0)
        dy0_sum = (w0_b * cell["dy0"][:, None]).sum(axis=0)
        ok0 = n0 > 0.0
        mean_dy0 = np.zeros(b_reps, dtype=np.float64)
        mean_dy0[ok0] = dy0_sum[ok0] / n0[ok0]
        if len(cell["cp"]) > 0:
            wp_b = mult_mat[cell["cp"]] * cell["wp"][:, None]
            np_b = wp_b.sum(axis=0)
            ddp_b = (wp_b * cell["ddp"][:, None]).sum(axis=0)
            dyp_b = (wp_b * cell["dyp"][:, None]).sum(axis=0)
            okp = ok0 & (np_b > 0.0) & (ddp_b > 0.0)
            u_tot[okp] += np_b[okp] * (dyp_b[okp] / np_b[okp] - mean_dy0[okp])
            v_tot[okp] += ddp_b[okp]
        if len(cell["cm"]) > 0:
            wm_b = mult_mat[cell["cm"]] * cell["wm"][:, None]
            nm_b = wm_b.sum(axis=0)
            ddm_b = (wm_b * cell["ddm"][:, None]).sum(axis=0)
            dym_b = (wm_b * cell["dym"][:, None]).sum(axis=0)
            okm = ok0 & (nm_b > 0.0) & (ddm_b > 0.0)
            u_tot[okm] += nm_b[okm] * (mean_dy0[okm] - dym_b[okm] / nm_b[okm])
            v_tot[okm] += ddm_b[okm]
    out = np.full(b_reps, np.nan, dtype=np.float64)
    ok = v_tot > 0.0
    out[ok] = u_tot[ok] / v_tot[ok]
    return out


def _boot_horizon_vectorized(prep_cells: list[dict[str, np.ndarray]], mult_mat: np.ndarray) -> np.ndarray:
    """Evaluate DID_l / DID_l^pl across B bootstrap cluster-multiplicity columns (G x B)."""
    b_reps = mult_mat.shape[1]
    num = np.zeros(b_reps, dtype=np.float64)
    den = np.zeros(b_reps, dtype=np.float64)
    for cell in prep_cells:
        wct_b = mult_mat[cell["c_ct"]] * cell["w_ct"][:, None]
        n0 = wct_b.sum(axis=0)
        ok = n0 > 0.0
        mean_dy0 = np.zeros(b_reps, dtype=np.float64)
        mean_dy0[ok] = (wct_b * cell["dy_ct"][:, None]).sum(axis=0)[ok] / n0[ok]

        wsw_b = mult_mat[cell["c_sw"]] * cell["w_sw"][:, None]
        # Sum over switchers: w_sw * s_sw * (dy_sw - mean_dy0)
        ws_b = wsw_b * cell["s_sw"][:, None]
        term1 = (ws_b * cell["dy_sw"][:, None]).sum(axis=0)
        term2 = ws_b.sum(axis=0) * mean_dy0
        num[ok] += term1[ok] - term2[ok]
        den[ok] += wsw_b.sum(axis=0)[ok]
    out = np.full(b_reps, np.nan, dtype=np.float64)
    ok = den > 0.0
    out[ok] = num[ok] / den[ok]
    return out


def estimate_dcdh(
    panel: dict[str, Any],
    n_dynamic: int = 4,
    n_placebo: int = 3,
    bootstrap_reps: int = 200,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute dCDH (2020/2024) DID_M, DID_M^pl, DID_l, DID_l^pl, IF & bootstrap inference."""
    grid = _build_dcdh_grid(panel)
    n_cl = grid["n_clusters"]
    c_cl = float(n_cl) / float(n_cl - 1)
    z_crit = float(stats.norm.ppf(1.0 - 0.5 * alpha))

    dm = _eval_did_m_grid(grid, False)
    if dm is None:
        raise ValueError("No valid matched switchers for DID_M")
    dm_pl = _eval_did_m_grid(grid, True)

    placebos = []
    for h in range(n_placebo, 0, -1):
        ev = _eval_did_horizon_grid(grid, h, True)
        if ev is not None:
            placebos.append(ev)
    dynamics = []
    for h in range(1, n_dynamic + 1):
        ev = _eval_did_horizon_grid(grid, h, False)
        if ev is not None:
            dynamics.append(ev)

    all_h = placebos + dynamics
    n_pl = len(placebos)
    q_tot = len(all_h)
    psi_mat = np.column_stack([e["psi"] for e in all_h]) if q_tot > 0 else np.zeros((n_cl, 0))
    vcov_ana = c_cl * (psi_mat.T @ psi_mat)
    vcov_ana = 0.5 * (vcov_ana + vcov_ana.T)
    np.fill_diagonal(vcov_ana, np.maximum(np.diag(vcov_ana), 0.0))

    run_boot = bootstrap_reps >= 2
    boot_dm = np.empty(0)
    boot_dm_pl = np.empty(0)
    boot_joint = np.empty((q_tot, 0))
    vcov_boot = None

    if run_boot:
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, n_cl, size=(bootstrap_reps, n_cl))
        mult_mat = np.zeros((n_cl, bootstrap_reps), dtype=np.float64)
        for b in range(bootstrap_reps):
            mult_mat[:, b] = np.bincount(draws[b], minlength=n_cl)
        boot_dm = _boot_did_m_vectorized(dm["prep_cells"], mult_mat)
        if dm_pl is not None:
            boot_dm_pl = _boot_did_m_vectorized(dm_pl["prep_cells"], mult_mat)
        boot_joint = np.empty((q_tot, bootstrap_reps), dtype=np.float64)
        for q, ev in enumerate(all_h):
            boot_joint[q] = _boot_horizon_vectorized(ev["prep_cells"], mult_mat)

        vcov_boot = np.zeros((q_tot, q_tot), dtype=np.float64)
        for i in range(q_tot):
            for j in range(i, q_tot):
                ok = np.isfinite(boot_joint[i]) & np.isfinite(boot_joint[j])
                if np.sum(ok) >= 2:
                    cov_ij = float(np.cov(boot_joint[i, ok], boot_joint[j, ok], ddof=1)[0, 1])
                    if i == j:
                        cov_ij = max(cov_ij, 0.0)
                    vcov_boot[i, j] = cov_ij
                    vcov_boot[j, i] = cov_ij

    def boot_stats(arr: np.ndarray) -> tuple[float | None, list[float] | None, int]:
        vals = arr[np.isfinite(arr)]
        n_v = len(vals)
        if n_v < 2:
            return None, None, n_v
        se_b = float(np.std(vals, ddof=1))
        lo = float(np.quantile(vals, 0.5 * alpha))
        hi = float(np.quantile(vals, 1.0 - 0.5 * alpha))
        return se_b, [lo, hi], n_v

    def pack_static(ev: dict[str, Any], b_arr: np.ndarray) -> dict[str, Any]:
        se_ana = math.sqrt(max(c_cl * float(np.dot(ev["psi"], ev["psi"])), 0.0))
        se_boot, pct_ci, n_valid = boot_stats(b_arr) if run_boot else (None, None, 0)
        primary_se = se_boot if (run_boot and se_boot is not None) else se_ana
        ci_lo, ci_hi, p_val = _normal_ci_p(ev["estimate"], primary_se, z_crit)
        return {
            "estimate": ev["estimate"],
            "se_analytical": se_ana,
            "se_bootstrap": se_boot,
            "joiners_estimate": ev["joiners_estimate"],
            "leavers_estimate": ev["leavers_estimate"],
            "ci_lower": ci_lo,
            "ci_upper": ci_hi,
            "p_value": p_val,
            "bootstrap_percentile_ci": pct_ci,
            "total_switcher_weight": ev["total_switcher_weight"],
            "joiner_weight": ev["joiner_weight"],
            "leaver_weight": ev["leaver_weight"],
            "n_switchers": ev["n_switchers"],
            "n_stayers": ev["n_stayers"],
            "n_valid_bootstrap_draws": n_valid,
        }

    def pack_horizon(q_idx: int, ev: dict[str, Any]) -> dict[str, Any]:
        se_ana = math.sqrt(max(float(vcov_ana[q_idx, q_idx]), 0.0))
        se_boot, pct_ci, n_valid = boot_stats(boot_joint[q_idx]) if run_boot else (None, None, 0)
        primary_se = se_boot if (run_boot and se_boot is not None) else se_ana
        ci_lo, ci_hi, p_val = _normal_ci_p(ev["estimate"], primary_se, z_crit)
        norm_est = None
        if not ev["is_placebo"] and abs(ev["mean_cumulative_dose"]) > 1e-12:
            norm_est = ev["estimate"] / ev["mean_cumulative_dose"]
        return {
            "horizon": ev["horizon"],
            "event_time": ev["event_time"],
            "is_placebo": ev["is_placebo"],
            "estimate": ev["estimate"],
            "normalized_estimate": norm_est,
            "mean_instantaneous_dose": ev["mean_instantaneous_dose"],
            "mean_cumulative_dose": ev["mean_cumulative_dose"],
            "se_analytical": se_ana,
            "se_bootstrap": se_boot,
            "ci_lower": ci_lo,
            "ci_upper": ci_hi,
            "p_value": p_val,
            "bootstrap_percentile_ci": pct_ci,
            "n_switchers": ev["n_switchers"],
            "n_joiners": ev["n_joiners"],
            "n_leavers": ev["n_leavers"],
            "total_switcher_weight": ev["total_switcher_weight"],
            "n_valid_bootstrap_draws": n_valid,
        }

    wald_ana = None
    if n_pl >= 1:
        b_pl = np.array([e["estimate"] for e in placebos], dtype=np.float64)
        sub_ana = vcov_ana[:n_pl, :n_pl]
        try:
            sol = la.solve(sub_ana, b_pl, assume_a="pos")
            stat_w = max(float(np.dot(b_pl, sol)), 0.0)
            wald_ana = {"statistic": stat_w, "df": n_pl, "p_value": float(stats.chi2.sf(stat_w, n_pl))}
        except la.LinAlgError:
            wald_ana = None

    return {
        "applicable": True,
        "did_m": pack_static(dm, boot_dm),
        "did_m_placebo": pack_static(dm_pl, boot_dm_pl) if dm_pl is not None else None,
        "placebos": [pack_horizon(i, ev) for i, ev in enumerate(placebos)],
        "dynamic": [pack_horizon(n_pl + j, ev) for j, ev in enumerate(dynamics)],
        "joint_placebo_test_analytical": wald_ana,
        "vcov_analytical": vcov_ana.tolist(),
        "vcov_bootstrap": vcov_boot.tolist() if vcov_boot is not None else None,
        "diagnostics": {
            "n_obs": panel["n_obs"],
            "n_units": grid["n_units"],
            "n_periods": grid["n_periods"],
            "n_clusters": grid["n_clusters"],
            "n_treatment_levels": grid["n_levels"],
            "n_never_switchers": grid["n_never"],
            "n_first_switch_joiners": grid["n_join"],
            "n_first_switch_leavers": grid["n_leave"],
            "n_multi_switch_units": grid["n_multi"],
            "bootstrap_reps": bootstrap_reps if run_boot else 0,
        },
    }


# ============================================================================
# 3. Rambachan & Roth (2023) HonestDiD via scipy.optimize.linprog (HiGHS)
# ============================================================================


def extract_honest_window_from_sunab(sa_variant: dict[str, Any], max_pre: int = 3, max_post: int = 3) -> dict[str, Any]:
    """Mirror didimp-cli extract_honest_window_from_sunab."""
    ref_t = sa_variant["ref_periods"][0]
    es = sa_variant["event_study"]
    by_t = {row["event_time"]: idx for idx, row in enumerate(es)}
    pre_idx = []
    t = ref_t - 1
    while len(pre_idx) < max_pre and t in by_t:
        pre_idx.append(by_t[t])
        t -= 1
    pre_idx.reverse()
    post_idx = []
    t = ref_t + 1
    while len(post_idx) < max_post and t in by_t:
        post_idx.append(by_t[t])
        t += 1
    order = pre_idx + post_idx
    vcov_full = np.asarray(sa_variant["vcov"], dtype=np.float64)
    return {
        "beta": np.array([es[i]["estimate"] for i in order], dtype=np.float64),
        "vcov": vcov_full[np.ix_(order, order)],
        "n_pre": len(pre_idx),
        "n_post": len(post_idx),
        "event_times": [es[i]["event_time"] for i in order],
    }


def extract_honest_from_dcdh(dcdh_res: dict[str, Any]) -> dict[str, Any]:
    pls = dcdh_res["placebos"]
    dyns = dcdh_res["dynamic"]
    return {
        "beta": np.array([e["estimate"] for e in pls + dyns], dtype=np.float64),
        "vcov": np.asarray(dcdh_res["vcov_analytical"], dtype=np.float64),
        "n_pre": len(pls),
        "n_post": len(dyns),
        "event_times": [e["event_time"] for e in pls + dyns],
    }


def _second_diff_matrix(n_pre: int, n_post: int) -> np.ndarray:
    total = n_pre + n_post
    n_rows = total - 1
    mat = np.zeros((n_rows, total), dtype=np.float64)
    for r in range(n_rows):
        for full_idx, coeff in ((r, 1.0), (r + 1, -2.0), (r + 2, 1.0)):
            if full_idx < n_pre:
                mat[r, full_idx] = coeff
            elif full_idx > n_pre:
                mat[r, full_idx - 1] = coeff
    return mat


def _first_diff_matrices(n_pre: int, n_post: int) -> tuple[np.ndarray, np.ndarray]:
    total = n_pre + n_post
    pre = np.zeros((n_pre, total), dtype=np.float64)
    for k in range(n_pre):
        if k + 1 < n_pre:
            pre[k, k] = -1.0
            pre[k, k + 1] = 1.0
        else:
            pre[k, n_pre - 1] = -1.0
    post = np.zeros((n_post, total), dtype=np.float64)
    for j in range(n_post):
        if j == 0:
            post[j, n_pre] = 1.0
        else:
            post[j, n_pre + j - 1] = -1.0
            post[j, n_pre + j] = 1.0
    return pre, post


def _build_polyhedra(n_pre: int, n_post: int, kind: str, param: float) -> list[tuple[np.ndarray, np.ndarray]]:
    if kind == "sd":
        sd = _second_diff_matrix(n_pre, n_post)
        a_mat = np.vstack([sd, -sd])
        d_vec = np.full(a_mat.shape[0], param, dtype=np.float64)
        return [(a_mat, d_vec)]
    if kind == "rm":
        pre_d, post_d = _first_diff_matrices(n_pre, n_post)
        polys = []
        for s in range(n_pre):
            for sigma in (1.0, -1.0):
                rows = [-sigma * pre_d[s]]
                for sp_i in range(n_pre):
                    if sp_i == s:
                        continue
                    rows.append(pre_d[sp_i] - sigma * pre_d[s])
                    rows.append(-pre_d[sp_i] - sigma * pre_d[s])
                for j in range(n_post):
                    rows.append(post_d[j] - param * sigma * pre_d[s])
                    rows.append(-post_d[j] - param * sigma * pre_d[s])
                a_mat = np.vstack(rows)
                d_vec = np.zeros(a_mat.shape[0], dtype=np.float64)
                polys.append((a_mat, d_vec))
        return polys
    raise ValueError(f"Unknown restriction kind: {kind}")


def _id_set_single_poly(
    beta: np.ndarray,
    n_pre: int,
    n_post: int,
    l_vec: np.ndarray,
    a_mat: np.ndarray,
    d_vec: np.ndarray,
) -> dict[str, Any]:
    beta_pre = beta[:n_pre]
    beta_post = beta[n_pre:]
    l_beta_post = float(np.dot(l_vec, beta_post))

    rhs_all = d_vec - a_mat[:, :n_pre] @ beta_pre
    post_all = a_mat[:, n_pre:]
    post_norm = np.max(np.abs(post_all), axis=1)
    pure_pre = post_norm <= 1e-15
    if np.any(rhs_all[pure_pre] < -1e-10):
        return {"empty": True}

    active = ~pure_pre
    if not np.any(active):
        return {"empty": False, "lower": -math.inf, "upper": math.inf}

    a_post = post_all[active]
    b_ub = rhs_all[active]
    bounds = [(None, None)] * n_post

    # lower = l^T beta_post - max l^T delta_post = l^T beta_post + min (-l)^T delta_post
    res_lo = opt.linprog(-l_vec, A_ub=a_post, b_ub=b_ub, bounds=bounds, method="highs")
    if res_lo.status == 2:
        return {"empty": True}
    if res_lo.status == 3:
        lo = -math.inf
    elif res_lo.status == 0:
        lo = l_beta_post + float(res_lo.fun)
    else:
        raise RuntimeError(f"HiGHS lower LP failed: status={res_lo.status} ({res_lo.message})")

    # upper = l^T beta_post - min l^T delta_post
    res_hi = opt.linprog(l_vec, A_ub=a_post, b_ub=b_ub, bounds=bounds, method="highs")
    if res_hi.status == 2:
        return {"empty": True}
    if res_hi.status == 3:
        hi = math.inf
    elif res_hi.status == 0:
        hi = l_beta_post - float(res_hi.fun)
    else:
        raise RuntimeError(f"HiGHS upper LP failed: status={res_hi.status} ({res_hi.message})")

    return {"empty": False, "lower": float(lo), "upper": float(hi)}


def compute_identified_set(
    es: dict[str, Any], l_vec: np.ndarray, kind: str, param: float
) -> dict[str, Any]:
    polys = _build_polyhedra(es["n_pre"], es["n_post"], kind, param)
    best_lo = math.inf
    best_hi = -math.inf
    found = False
    for a_mat, d_vec in polys:
        res = _id_set_single_poly(es["beta"], es["n_pre"], es["n_post"], l_vec, a_mat, d_vec)
        if not res["empty"]:
            found = True
            best_lo = min(best_lo, res["lower"])
            best_hi = max(best_hi, res["upper"])
    if not found:
        return {"empty": True}
    return {"empty": False, "lower": float(best_lo), "upper": float(best_hi)}


def _folded_normal_quantile(mean_abs: float, alpha: float) -> float:
    """Quantile of |N(mean_abs, 1)| at level (1 - alpha)."""
    return float(stats.foldnorm.ppf(1.0 - alpha, c=abs(mean_abs)))


def compute_flci(es: dict[str, Any], l_vec: np.ndarray, m: float, alpha: float = 0.05) -> tuple[dict[str, Any], dict[str, Any]]:
    beta = es["beta"]
    vcov = es["vcov"]
    n_pre = es["n_pre"]
    n_post = es["n_post"]
    total = n_pre + n_post

    c_l = float(np.sum((np.arange(1, n_post + 1, dtype=np.float64)) * l_vec))
    b_post = sum(
        abs(float(np.sum((np.arange(1, n_post - k + 1, dtype=np.float64)) * l_vec[k:])))
        for k in range(n_post)
    )
    v0 = np.zeros(total, dtype=np.float64)
    v0[n_pre - 1] = c_l
    v0[n_pre:] = l_vec

    if n_pre == 1:
        sd = math.sqrt(max(float(v0 @ vcov @ v0), 0.0))
        bias = m * b_post
        hl = bias if sd <= 1e-15 else sd * _folded_normal_quantile(bias / sd, alpha)
        center = float(np.dot(v0, beta))
        return (
            {"empty": False, "lower": center - hl, "upper": center + hl},
            {
                "center": center,
                "half_length": hl,
                "std_error": sd,
                "worst_case_bias": bias,
                "optimal_weights": v0.tolist(),
            },
        )

    d = n_pre - 1
    t_mat = np.zeros((total, d), dtype=np.float64)
    for col in range(d):
        t_mat[col, col] = 1.0
        t_mat[col + 1, col] = -2.0
        if col + 2 < n_pre:
            t_mat[col + 2, col] = 1.0
    q_mat = t_mat.T @ vcov @ t_mat
    g_vec = t_mat.T @ vcov @ v0

    def eval_w(w: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        v = v0 + t_mat @ w
        sd = math.sqrt(max(float(v @ vcov @ v), 0.0))
        bias = m * (float(np.sum(np.abs(w))) + b_post)
        hl = bias if sd <= 1e-15 else sd * _folded_normal_quantile(bias / sd, alpha)
        return v, sd, bias, hl

    eigvals, eigvecs = la.eigh(q_mat)
    q_max_eig = float(np.max(eigvals))
    eig_tol = 1e-13 * q_max_eig if q_max_eig > 0.0 else 0.0
    w_unc = np.zeros(d, dtype=np.float64)
    if q_max_eig > 0.0:
        for c in range(d):
            if eigvals[c] > eig_tol:
                w_unc += (-float(np.dot(eigvecs[:, c], g_vec)) / float(eigvals[c])) * eigvecs[:, c]

    q_diag_max = float(np.max(np.diag(q_mat)))
    reg = 1e-15 * q_diag_max

    def solve_lasso(lam: float, w_init: np.ndarray) -> np.ndarray:
        if lam <= 0.0:
            return w_unc.copy()
        w = w_init.copy()
        for _ in range(10000):
            max_diff = 0.0
            for j in range(d):
                q_jj = q_mat[j, j] + reg
                r_j = g_vec[j] + float(np.dot(q_mat[j], w)) - q_mat[j, j] * w[j]
                neg_r = -r_j
                if neg_r > lam:
                    nw = (neg_r - lam) / q_jj
                elif neg_r < -lam:
                    nw = (neg_r + lam) / q_jj
                else:
                    nw = 0.0
                max_diff = max(max_diff, abs(nw - w[j]))
                w[j] = nw
            if max_diff <= 1e-15 * (1.0 + float(np.max(np.abs(w)))):
                break
        return w

    lam_max = float(np.max(np.abs(g_vec)))
    if m == 0.0 or lam_max <= 1e-15:
        best_w = w_unc
    else:
        lambdas = sorted(
            {
                0.0,
                *(lam_max * (10.0 ** (-6.0 + 6.0 * k / 31.0)) for k in range(32)),
                *(lam_max * k / 32.0 for k in range(1, 32)),
                lam_max,
            }
        )
        warm = np.zeros(d, dtype=np.float64)
        hl_vals = np.empty(len(lambdas), dtype=np.float64)
        w_path: list[np.ndarray] = [np.zeros(d) for _ in lambdas]
        for idx in range(len(lambdas) - 1, -1, -1):
            warm = solve_lasso(lambdas[idx], warm)
            w_path[idx] = warm.copy()
            hl_vals[idx] = eval_w(warm)[3]
        best_idx = int(np.argmin(hl_vals))
        a_lam = lambdas[max(best_idx - 1, 0)]
        b_lam = lambdas[min(best_idx + 1, len(lambdas) - 1)]
        best_w = w_path[best_idx]
        best_hl = float(hl_vals[best_idx])

        def obj(lam: float) -> float:
            nonlocal best_hl, best_w
            w_l = solve_lasso(lam, best_w)
            hl_l = eval_w(w_l)[3]
            if hl_l < best_hl:
                best_hl = hl_l
                best_w = w_l.copy()
            return hl_l

        if b_lam > a_lam:
            opt.minimize_scalar(obj, bounds=(a_lam, b_lam), method="bounded", options={"xatol": 1e-12 * max(lam_max, 1.0)})

        # Exact KKT first-order root polish on the bracketed optimum (RR2023 Theorem 4.1).
        def kkt_res(lam: float) -> float:
            w_l = solve_lasso(lam, best_w)
            _, sd_l, bias_l, hl_l = eval_w(w_l)
            if sd_l <= 1e-15:
                return lam
            r_l = bias_l / sd_l
            q_l = hl_l / sd_l
            p1 = float(stats.norm.pdf(q_l - r_l))
            p2 = float(stats.norm.pdf(q_l + r_l))
            p_sum = p1 + p2
            if p_sum <= 1e-300:
                return lam
            qp = (p1 - p2) / p_sum
            denom = q_l - r_l * qp
            if denom <= 1e-15:
                return lam
            return lam - m * sd_l * qp / denom

        lo_k, hi_k = 0.0, lam_max
        f_lo, f_hi = kkt_res(lo_k), kkt_res(hi_k)
        if math.isfinite(f_lo) and math.isfinite(f_hi) and f_lo < 0.0 < f_hi:
            for _ in range(80):
                if hi_k - lo_k <= 1e-15 * max(lam_max, 1.0):
                    break
                mid = 0.5 * (lo_k + hi_k)
                if mid in (lo_k, hi_k):
                    break
                if kkt_res(mid) < 0.0:
                    lo_k = mid
                else:
                    hi_k = mid
            w_star = solve_lasso(0.5 * (lo_k + hi_k), best_w)
            if eval_w(w_star)[3] <= best_hl + 1e-14 * max(best_hl, 1.0):
                best_w = w_star

    v_opt, sd_opt, bias_opt, hl_opt = eval_w(best_w)
    center = float(np.dot(v_opt, beta))
    return (
        {"empty": False, "lower": center - hl_opt, "upper": center + hl_opt},
        {
            "center": center,
            "half_length": hl_opt,
            "std_error": sd_opt,
            "worst_case_bias": bias_opt,
            "optimal_weights": v_opt.tolist(),
        },
    )


def _orthonormal_complement(l_vec: np.ndarray) -> np.ndarray:
    k = len(l_vec)
    if k <= 1:
        return np.zeros((k, 0), dtype=np.float64)
    u = l_vec / la.norm(l_vec)
    sign = 1.0 if u[0] >= 0.0 else -1.0
    u[0] += sign
    beta = 2.0 / float(np.dot(u, u))
    h_mat = np.eye(k) - beta * np.outer(u, u)
    return h_mat[:, 1:]


def _truncnorm_cdf_safe(x: float, sd: float, lo: float, hi: float) -> float:
    a = (lo - 0.0) / sd if math.isfinite(lo) else -math.inf
    b = (hi - 0.0) / sd if math.isfinite(hi) else math.inf
    z = x / sd
    if z <= a:
        return 0.0
    if z >= b:
        return 1.0
    log_num = special.log_ndtr(z)
    # Use tail symmetry when both a, b > 0 to avoid catastrophic cancellation.
    if a > 0.0:
        p_hi = special.ndtr(-b) if math.isfinite(b) else 0.0
        p_lo = special.ndtr(-a)
        p_z = special.ndtr(-z)
        denom = p_lo - p_hi
        if denom <= 0.0:
            return 0.5
        return float(np.clip((p_lo - p_z) / denom, 0.0, 1.0))
    if b < 0.0:
        p_hi = math.exp(special.log_ndtr(b))
        p_lo = math.exp(special.log_ndtr(a)) if math.isfinite(a) else 0.0
        p_z = math.exp(log_num)
        denom = p_hi - p_lo
        if denom <= 0.0:
            return 0.5
        return float(np.clip((p_z - p_lo) / denom, 0.0, 1.0))
    p_hi = special.ndtr(b) if math.isfinite(b) else 1.0
    p_lo = special.ndtr(a) if math.isfinite(a) else 0.0
    p_z = special.ndtr(z)
    denom = p_hi - p_lo
    if denom <= 0.0:
        return 0.5
    return float(np.clip((p_z - p_lo) / denom, 0.0, 1.0))


def _arp_poly_accepts(
    theta_bar: float,
    a_beta_minus_d: np.ndarray,
    a_post_l: np.ndarray,
    tilde_x: np.ndarray,
    tilde_sigma: np.ndarray,
    tilde_sd: np.ndarray,
    dual_eq: np.ndarray,
    dual_rhs: np.ndarray,
    n_post: int,
    method: str,
    alpha: float,
    kappa: float,
    lf_cutoff: float | None,
) -> bool:
    y_tilde = a_beta_minus_d - a_post_l * theta_bar
    res = opt.linprog(-y_tilde, A_eq=dual_eq, b_eq=dual_rhs, bounds=(0.0, None), method="highs")
    if res.status == 2:
        return True
    if res.status == 3:
        return False
    if res.status != 0:
        return True
    eta_hat = -float(res.fun)
    gamma = res.x
    if method == "hybrid" and lf_cutoff is not None and eta_hat > lf_cutoff:
        return False

    sig_gamma = tilde_sigma @ gamma
    var_eta = float(np.dot(gamma, sig_gamma))
    if var_eta <= 1e-24:
        return eta_hat <= 1e-10
    sd_eta = math.sqrt(var_eta)
    c_proj = sig_gamma / var_eta
    s_stat = y_tilde - c_proj * eta_hat

    if n_post == 1:
        b = c_proj - tilde_sd
        lo = -math.inf
        hi = math.inf
        neg_m = b < -1e-10
        pos_m = b > 1e-10
        if np.any(neg_m):
            lo = float(np.max(-s_stat[neg_m] / b[neg_m]))
        if np.any(pos_m):
            hi = float(np.min(-s_stat[pos_m] / b[pos_m]))
    else:
        # Exact ARP (2023, Lemma 2) O(r^3) non-degenerate dual-basis truncation interval,
        # matching didimp-core's exact algorithm with fallback to 2 HiGHS LPs on degeneracy.
        basis_rows = np.flatnonzero(gamma > 1e-8)
        fast_done = False
        if len(basis_rows) == n_post:
            b_dual = dual_eq[:, basis_rows].T  # (n_post, n_post)
            try:
                inv_sc = la.solve(b_dual, np.column_stack([s_stat[basis_rows], c_proj[basis_rows]]))
                in_b = np.zeros(len(gamma), dtype=bool)
                in_b[basis_rows] = True
                nb = ~in_b
                m_nb = dual_eq[:, nb].T  # (m_nb, n_post)
                a_nb = s_stat[nb] - m_nb @ inv_sc[:, 0]
                b_nb = c_proj[nb] - m_nb @ inv_sc[:, 1]
                lo = -math.inf
                hi = math.inf
                neg_m = b_nb < -1e-10
                pos_m = b_nb > 1e-10
                if np.any(neg_m):
                    lo = float(np.max(-a_nb[neg_m] / b_nb[neg_m]))
                if np.any(pos_m):
                    hi = float(np.min(-a_nb[pos_m] / b_nb[pos_m]))
                fast_done = True
            except la.LinAlgError:
                fast_done = False

        if not fast_done:
            a_trunc = np.column_stack([c_proj - tilde_sd, -tilde_x])
            rhs_trunc = -s_stat
            obj_min = np.zeros(n_post, dtype=np.float64)
            obj_min[0] = 1.0
            r_lo = opt.linprog(obj_min, A_ub=a_trunc, b_ub=rhs_trunc, bounds=[(None, None)] * n_post, method="highs")
            if r_lo.status == 0:
                lo = float(r_lo.fun)
            elif r_lo.status == 3:
                lo = -math.inf
            else:
                lo = eta_hat
            r_hi = opt.linprog(-obj_min, A_ub=a_trunc, b_ub=rhs_trunc, bounds=[(None, None)] * n_post, method="highs")
            if r_hi.status == 0:
                hi = -float(r_hi.fun)
            elif r_hi.status == 3:
                hi = math.inf
            else:
                hi = eta_hat

    if lo > eta_hat and lo - eta_hat <= 1e-8 * max(sd_eta, 1.0):
        lo = eta_hat
    if hi < eta_hat and eta_hat - hi <= 1e-8 * max(sd_eta, 1.0):
        hi = eta_hat

    if method == "hybrid":
        eff_hi = min(hi, lf_cutoff if lf_cutoff is not None else math.inf)
        eff_alpha = (alpha - kappa) / (1.0 - kappa)
    else:
        eff_hi = hi
        eff_alpha = alpha

    if lo >= eff_hi - 1e-12 * sd_eta:
        return True
    cdf = _truncnorm_cdf_safe(eta_hat, sd_eta, lo, eff_hi)
    return (1.0 - cdf) > eff_alpha


def compute_arp_ci(
    es: dict[str, Any],
    l_vec: np.ndarray,
    kind: str,
    param: float,
    method: str = "conditional",
    alpha: float = 0.05,
    kappa: float = 0.005,
    mc_draws: int = 500,
    seed: int = 42,
    grid_points: int = 60,
) -> dict[str, Any]:
    beta = es["beta"]
    vcov = es["vcov"]
    n_pre = es["n_pre"]
    n_post = es["n_post"]
    orig_est = float(np.dot(l_vec, beta[n_pre:]))
    orig_se = max(math.sqrt(max(float(l_vec @ vcov[n_pre:, n_pre:] @ l_vec), 0.0)), 1e-6)
    l_norm_sq = float(np.dot(l_vec, l_vec))
    l_scaled = l_vec / l_norm_sq
    b_perp = _orthonormal_complement(l_vec)
    eigvals, eigvecs = la.eigh(vcov)
    sigma_sqrt = eigvecs * np.sqrt(np.maximum(eigvals, 0.0))[None, :]

    polys = _build_polyhedra(n_pre, n_post, kind, param)
    rng = np.random.default_rng(seed)
    union_lo = math.inf
    union_hi = -math.inf
    any_non_empty = False

    for a_mat, d_vec in polys:
        id_set = _id_set_single_poly(beta, n_pre, n_post, l_vec, a_mat, d_vec)
        m_a = a_mat.shape[0]
        a_beta_minus_d = a_mat @ beta - d_vec
        a_post = a_mat[:, n_pre:]
        a_post_l = a_post @ l_scaled
        tilde_x = a_post @ b_perp if n_post > 1 else np.zeros((m_a, 0), dtype=np.float64)
        tilde_sigma = a_mat @ vcov @ a_mat.T
        tilde_sd = np.sqrt(np.maximum(np.diag(tilde_sigma), 0.0))
        dual_eq = np.vstack([tilde_sd[None, :], tilde_x.T])
        dual_rhs = np.zeros(n_post, dtype=np.float64)
        dual_rhs[0] = 1.0

        lf_cutoff = None
        if method == "hybrid":
            a_sqrt = a_mat @ sigma_sqrt
            g_draws = rng.standard_normal((mc_draws, len(beta)))
            z_draws = g_draws @ a_sqrt.T
            etas = []
            for idx in range(mc_draws):
                z = z_draws[idx]
                if n_post == 1:
                    ok = tilde_sd > 1e-12
                    if np.any(ok):
                        etas.append(float(np.max(z[ok] / tilde_sd[ok])))
                else:
                    r_mc = opt.linprog(-z, A_eq=dual_eq, b_eq=dual_rhs, bounds=(0.0, None), method="highs")
                    if r_mc.status == 0:
                        etas.append(-float(r_mc.fun))
            lf_cutoff = float(np.quantile(etas, 1.0 - kappa)) if etas else math.inf

        def acc(
            th: float,
            _ab: np.ndarray = a_beta_minus_d,
            _al: np.ndarray = a_post_l,
            _tx: np.ndarray = tilde_x,
            _ts: np.ndarray = tilde_sigma,
            _td: np.ndarray = tilde_sd,
            _de: np.ndarray = dual_eq,
            _dr: np.ndarray = dual_rhs,
            _lf: float | None = lf_cutoff,
        ) -> bool:
            return _arp_poly_accepts(
                th, _ab, _al, _tx, _ts, _td, _de, _dr, n_post, method, alpha, kappa, _lf,
            )

        lo_unb = False
        hi_unb = False
        if not id_set["empty"]:
            lo_fin = math.isfinite(id_set["lower"])
            hi_fin = math.isfinite(id_set["upper"])
            if not lo_fin and not hi_fin:
                return {"empty": False, "lower": -math.inf, "upper": math.inf}
            if not lo_fin:
                lo_unb = True
                lo_s = id_set["upper"] - 10.0 * orig_se
                hi_s = id_set["upper"] + 10.0 * orig_se
            elif not hi_fin:
                hi_unb = True
                lo_s = id_set["lower"] - 10.0 * orig_se
                hi_s = id_set["lower"] + 10.0 * orig_se
            else:
                lo_s = id_set["lower"] - 10.0 * orig_se
                hi_s = id_set["upper"] + 10.0 * orig_se
        else:
            lo_s = orig_est - 15.0 * orig_se
            hi_s = orig_est + 15.0 * orig_se

        max_exp = 1000.0 * orig_se
        if not lo_unb:
            anchor_lo = id_set["lower"] if (not id_set["empty"] and math.isfinite(id_set["lower"])) else orig_est
            while acc(lo_s):
                lo_s -= max(hi_s - lo_s, orig_se)
                if anchor_lo - lo_s > max_exp:
                    lo_unb = True
                    break
        if not hi_unb:
            anchor_hi = id_set["upper"] if (not id_set["empty"] and math.isfinite(id_set["upper"])) else orig_est
            while acc(hi_s):
                hi_s += max(hi_s - lo_s, orig_se)
                if hi_s - anchor_hi > max_exp:
                    hi_unb = True
                    break

        pts = np.linspace(lo_s, hi_s, max(grid_points, 25) + 1).tolist()
        if lo_s <= orig_est <= hi_s:
            pts.append(orig_est)
        if not id_set["empty"]:
            if math.isfinite(id_set["lower"]):
                pts.append(id_set["lower"])
            if math.isfinite(id_set["upper"]):
                pts.append(id_set["upper"])
            if math.isfinite(id_set["lower"]) and math.isfinite(id_set["upper"]):
                pts.append(0.5 * (id_set["lower"] + id_set["upper"]))
        pts.sort()
        dedup: list[float] = []
        for p in pts:
            if not dedup or abs(p - dedup[-1]) > 1e-12 * orig_se:
                dedup.append(p)
        flags = [acc(p) for p in dedup]
        if not any(flags):
            continue
        i_lo = flags.index(True)
        i_hi = len(flags) - 1 - flags[::-1].index(True)
        btol = 1e-11 * orig_se
        if lo_unb:
            lo_val = -math.inf
        elif i_lo == 0:
            lo_val = dedup[0]
        else:
            rej, ac = dedup[i_lo - 1], dedup[i_lo]
            for _ in range(75):
                if abs(ac - rej) <= btol:
                    break
                mid = 0.5 * (rej + ac)
                if acc(mid):
                    ac = mid
                else:
                    rej = mid
            lo_val = ac

        if hi_unb:
            hi_val = math.inf
        elif i_hi + 1 >= len(dedup):
            hi_val = dedup[i_hi]
        else:
            ac, rej = dedup[i_hi], dedup[i_hi + 1]
            for _ in range(75):
                if abs(rej - ac) <= btol:
                    break
                mid = 0.5 * (ac + rej)
                if acc(mid):
                    ac = mid
                else:
                    rej = mid
            hi_val = ac

        any_non_empty = True
        union_lo = min(union_lo, lo_val)
        union_hi = max(union_hi, hi_val)

    if not any_non_empty:
        return {"empty": True}
    return {"empty": False, "lower": float(union_lo), "upper": float(union_hi)}


def _find_breakdown(contains_null_fn: Any) -> float | None:
    if contains_null_fn(0.0):
        return 0.0
    lo = 0.0
    hi = 0.05
    found = False
    while hi <= 1e6:
        if contains_null_fn(hi):
            found = True
            break
        lo = hi
        hi *= 2.0
    if not found:
        return None
    for _ in range(64):
        if hi - lo <= 1e-11 * (1.0 + hi):
            break
        mid = 0.5 * (lo + hi)
        if contains_null_fn(mid):
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def run_honest_suite(
    es: dict[str, Any],
    alpha: float = 0.05,
    mc_draws: int = 500,
    grid_points: int = 60,
    seed: int = 42,
    include_conditional: bool = True,
) -> dict[str, Any]:
    n_pre = es["n_pre"]
    n_post = es["n_post"]
    l_vec = np.zeros(n_post, dtype=np.float64)
    l_vec[0] = 1.0
    orig_est = float(np.dot(l_vec, es["beta"][n_pre:]))
    orig_se = math.sqrt(max(float(l_vec @ es["vcov"][n_pre:, n_pre:] @ l_vec), 0.0))
    z_crit = float(stats.norm.ppf(1.0 - 0.5 * alpha))
    orig_ci = [orig_est - z_crit * orig_se, orig_est + z_crit * orig_se]

    # Delta^SD smoothness + FLCI
    sd_grid = [0.0, 0.02, 0.05, 0.10, 0.20]
    sd_pts = []
    for m in sd_grid:
        id_s = compute_identified_set(es, l_vec, "sd", m)
        ci_s, det_s = compute_flci(es, l_vec, m, alpha)
        sd_pts.append(
            {
                "param": m,
                "identified_set": id_s,
                "confidence_interval": ci_s,
                "flci_details": det_s,
            }
        )
    def _iv_contains_zero(iv: dict[str, Any]) -> bool:
        return (not iv["empty"]) and iv["lower"] <= 0.0 <= iv["upper"]

    sd_bd_id = _find_breakdown(lambda m: _iv_contains_zero(compute_identified_set(es, l_vec, "sd", m)))
    sd_bd_ci = _find_breakdown(lambda m: _iv_contains_zero(compute_flci(es, l_vec, m, alpha)[0]))

    # Delta^RM relative magnitude + Hybrid ARP
    rm_grid = [0.0, 0.5, 1.0, 1.5, 2.0]
    rm_pts = []
    for mb in rm_grid:
        id_s = compute_identified_set(es, l_vec, "rm", mb)
        ci_s = compute_arp_ci(es, l_vec, "rm", mb, method="hybrid", alpha=alpha, kappa=alpha / 10.0, mc_draws=mc_draws, seed=seed, grid_points=grid_points)
        rm_pts.append(
            {
                "param": mb,
                "identified_set": id_s,
                "confidence_interval": ci_s,
                "flci_details": None,
            }
        )
    rm_bd_id = _find_breakdown(lambda mb: _iv_contains_zero(compute_identified_set(es, l_vec, "rm", mb)))

    cond_out = None
    if include_conditional:
        cond_out = [
            {
                "m_bar": mb,
                "confidence_interval": compute_arp_ci(
                    es, l_vec, "rm", mb, method="conditional", alpha=alpha, kappa=alpha / 10.0, mc_draws=mc_draws, seed=seed, grid_points=grid_points
                ),
            }
            for mb in (0.5, 1.0)
        ]

    return {
        "n_pre": n_pre,
        "n_post": n_post,
        "event_times": es["event_times"],
        "beta": es["beta"].tolist(),
        "smoothness_sd": {
            "original_estimate": orig_est,
            "original_se": orig_se,
            "original_ci": orig_ci,
            "points": sd_pts,
            "breakdown": {
                "null_value": 0.0,
                "identified_set_breakdown": sd_bd_id,
                "confidence_set_breakdown": sd_bd_ci,
            },
        },
        "relative_magnitude_rm": {
            "original_estimate": orig_est,
            "original_se": orig_se,
            "original_ci": orig_ci,
            "points": rm_pts,
            "breakdown": {
                "null_value": 0.0,
                "identified_set_breakdown": rm_bd_id,
                "confidence_set_breakdown": None,
            },
        },
        "conditional_arp_rm": cond_out,
    }


def run_dataset(
    csv_path: Path,
    n_dynamic: int = 4,
    n_placebo: int = 3,
    bootstrap_reps: int = 200,
    seed: int = 42,
    alpha: float = 0.05,
    mc_draws: int = 500,
    grid_points: int = 60,
    runs: int = 3,
    include_conditional: bool = True,
    verify_statsmodels: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    panel = load_panel(csv_path)
    load_ms = (time.perf_counter() - t0) * 1000.0

    # Untimed full-parity oracle pass (all 4 SA variants + optional statsmodels check + Conditional ARP).
    sa_parity = estimate_sun_abraham(
        panel, alpha=alpha, verify_statsmodels=verify_statsmodels, single_variant=False
    )
    dcdh_parity = estimate_dcdh(
        panel, n_dynamic=n_dynamic, n_placebo=n_placebo, bootstrap_reps=bootstrap_reps, seed=seed, alpha=alpha
    )
    if sa_parity["applicable"]:
        hd_src = "sun_abraham_plug_in_nested"
        es_parity = extract_honest_window_from_sunab(sa_parity["plug_in_nested"], 3, 3)
    else:
        hd_src = "dcdh_analytical"
        es_parity = extract_honest_from_dcdh(dcdh_parity)
    hd_parity = run_honest_suite(
        es_parity,
        alpha=alpha,
        mc_draws=mc_draws,
        grid_points=grid_points,
        seed=seed,
        include_conditional=include_conditional,
    )
    hd_parity["source"] = hd_src

    # Fair cold + warm timed benchmark passes matching didimp bench 1-for-1:
    # 1 SA plug_in_nested variant + dCDH (B=200) + HonestDiD (SD+FLCI & RM+Hybrid, no extra Conditional ARP).
    def _timed_once() -> tuple[float, float, float]:
        tsa = time.perf_counter()
        sa_b = estimate_sun_abraham(panel, alpha=alpha, verify_statsmodels=False, single_variant=True)
        sa_ms = (time.perf_counter() - tsa) * 1000.0

        tdc = time.perf_counter()
        dc_b = estimate_dcdh(
            panel, n_dynamic=n_dynamic, n_placebo=n_placebo, bootstrap_reps=bootstrap_reps, seed=seed, alpha=alpha
        )
        dc_ms = (time.perf_counter() - tdc) * 1000.0

        thd = time.perf_counter()
        if sa_b["applicable"]:
            es_b = extract_honest_window_from_sunab(sa_b["plug_in_nested"], 3, 3)
        else:
            es_b = extract_honest_from_dcdh(dc_b)
        run_honest_suite(
            es_b,
            alpha=alpha,
            mc_draws=mc_draws,
            grid_points=grid_points,
            seed=seed,
            include_conditional=False,
        )
        hd_ms = (time.perf_counter() - thd) * 1000.0
        return sa_ms, dc_ms, hd_ms

    cold_sa, cold_dc, cold_hd = _timed_once()
    cold_ms = cold_sa + cold_dc + cold_hd

    warm_totals = []
    warm_sa = []
    warm_dcdh = []
    warm_hd = []
    for _ in range(runs):
        sa_ms, dc_ms, hd_ms = _timed_once()
        warm_sa.append(sa_ms)
        warm_dcdh.append(dc_ms)
        warm_hd.append(hd_ms)
        warm_totals.append(sa_ms + dc_ms + hd_ms)

    return {
        "input": str(csv_path),
        "panel": {
            "n_obs": panel["n_obs"],
            "n_units": panel["n_units"],
            "n_periods": panel["n_periods"],
            "n_clusters": panel["n_clusters"],
            "is_balanced": panel["is_balanced"],
            "is_unweighted": panel["is_unweighted"],
        },
        "load_ms": load_ms,
        "cold_ms": cold_ms,
        "runs": runs,
        "runs_ms": warm_totals,
        "median_ms": float(np.median(warm_totals)),
        "component_median_ms": {
            "sun_abraham": float(np.median(warm_sa)),
            "dcdh": float(np.median(warm_dcdh)),
            "honest_did": float(np.median(warm_hd)),
        },
        "sun_abraham": sa_parity,
        "dcdh": dcdh_parity,
        "honest_did": hd_parity,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Python benchmark/parity oracle for didimp-rs")
    parser.add_argument("--parity-csv", type=Path, default=DATA_DIR / "parity.csv")
    parser.add_argument("--scale-csv", type=Path, default=DATA_DIR / "scale.csv")
    parser.add_argument("--switching-csv", type=Path, default=DATA_DIR / "parity_switching.csv")
    parser.add_argument("--output", type=Path, default=RESULTS_PATH)
    parser.add_argument("--scale-runs", type=int, default=3)
    parser.add_argument("--bootstrap-reps", type=int, default=200)
    args = parser.parse_args()

    out: dict[str, Any] = {
        "meta": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "statsmodels": sm.__version__,
            "bootstrap_reps": args.bootstrap_reps,
            "scale_runs": args.scale_runs,
        },
        "parity": run_dataset(
            args.parity_csv,
            bootstrap_reps=args.bootstrap_reps,
            runs=args.scale_runs,
            include_conditional=True,
            verify_statsmodels=True,
        ),
        "scale": run_dataset(
            args.scale_csv,
            bootstrap_reps=args.bootstrap_reps,
            runs=args.scale_runs,
            include_conditional=False,
            verify_statsmodels=True,
        ),
    }
    if args.switching_csv.is_file():
        out["parity_switching"] = run_dataset(
            args.switching_csv,
            bootstrap_reps=args.bootstrap_reps,
            runs=1,
            include_conditional=True,
            verify_statsmodels=False,
        )
    out["meta"]["peak_rss_mb"] = peak_rss_mb()
    out["scale_ms_median"] = float(out["scale"]["median_ms"])

    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    summary = {
        "output": str(args.output),
        "peak_rss_mb": round(out["meta"]["peak_rss_mb"], 2),
        "scale_ms_median": out["scale_ms_median"],
        "parity_median_ms": round(out["parity"]["median_ms"], 2),
        "parity_components_ms": {k: round(v, 2) for k, v in out["parity"]["component_median_ms"].items()},
        "scale_components_ms": {k: round(v, 2) for k, v in out["scale"]["component_median_ms"].items()},
    }
    if "parity_switching" in out:
        summary["switching_median_ms"] = round(out["parity_switching"]["median_ms"], 2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
