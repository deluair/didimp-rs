* Independent StataNow 19.5 SE Reference Oracle & Benchmark for didimp-rs.
*
* Uses ONLY built-in Stata commands (areg) and Mata (zero SSC packages such as
* reghdfe or eventstudyinteract).
*
* Implements:
*   1. Sun & Abraham (2021) interaction-weighted (IW) event-study estimator:
*      areg saturated cohort-relative-time TWFE regression + Mata exact FWL
*      projection, column-pivoted Householder QR, cohort-share aggregation,
*      and all 4 variance/DOF conventions (plug_in_nested, plug_in_full,
*      full_if_nested, plug_in_asymptotic).
*   2. de Chaisemartin & D'Haultfoeuille (2020/2024) DID_M, DID_M^pl, dynamic
*      DID_l, and placebo DID_l^pl supporting non-staggered ON/OFF switchers,
*      analytical IF covariance, joint Wald test, and O(G*B) cluster bootstrap.
*   3. Rambachan & Roth (2023) HonestDiD sensitivity bounds (Delta^SD smoothness
*      and Delta^RM relative magnitudes) via a pure-Mata two-phase Simplex LP,
*      exact FLCI, Conditional & Hybrid ARP confidence sets, and breakdowns.
*
* Writes clean valid JSON to benchmarks/stata_results.json matching the exact
* parity_metrics schema of benchmarks/python_results.json.

clear all
set more off
set linesize 255
set type double
set seed 42
timer clear

* ============================================================================
* Mata Numerical Kernels: JSON Writer, Linear Algebra, SA, dCDH, Simplex LP,
* and HonestDiD
* ============================================================================

mata:
mata set matastrict on

// ----------------------------------------------------------------------------
// 0. Zero-Dependency Buffered JSON Writer (via Stata file handle)
// ----------------------------------------------------------------------------

struct JsonWriter {
    string scalar fh_name
    string scalar buf
    real scalar indent
}

void jw_flush(struct JsonWriter scalar jw)
{
    if (strlen(jw.buf) > 0) {
        st_strscalar("_jbuf", jw.buf)
        stata("file write " + jw.fh_name + " (_jbuf)")
        jw.buf = ""
    }
}

void jw_raw(struct JsonWriter scalar jw, string scalar s)
{
    jw.buf = jw.buf + s
    if (strlen(jw.buf) >= 16384) {
        jw_flush(jw)
    }
}

void jw_line(struct JsonWriter scalar jw, string scalar s)
{
    string scalar pad
    pad = ""
    if (jw.indent > 0) {
        pad = " " * (2 * jw.indent)
    }
    jw_raw(jw, pad + s + char(10))
}

string scalar j_escape(string scalar s)
{
    string scalar out
    out = subinstr(s, "\", "\\", .)
    out = subinstr(out, `"""', `"\""', .)
    out = subinstr(out, char(10), "\n", .)
    out = subinstr(out, char(13), "\r", .)
    out = subinstr(out, char(9), "\t", .)
    return(`"""' + out + `"""')
}

string scalar j_num(real scalar x)
{
    string scalar s
    if (missing(x)) return("null")
    if (x == 0) return("0")
    s = strtrim(strofreal(x, "%24.17g"))
    if (substr(s, 1, 1) == ".") {
        s = "0" + s
    } else if (substr(s, 1, 2) == "-.") {
        s = "-0." + substr(s, 3, .)
    }
    s = subinstr(s, ".e", ".0e", .)
    s = subinstr(s, ".E", ".0E", .)
    if (substr(s, strlen(s), 1) == ".") {
        s = s + "0"
    }
    return(s)
}

string scalar j_int(real scalar x)
{
    if (missing(x)) return("null")
    return(strtrim(strofreal(round(x), "%21.0f")))
}

string scalar j_bool(real scalar b)
{
    return(b ? "true" : "false")
}

string scalar j_vec(real colvector v)
{
    real scalar i, n
    string scalar s
    n = length(v)
    if (n == 0) return("[]")
    s = "["
    for (i = 1; i <= n; i++) {
        if (i > 1) s = s + ", "
        s = s + j_num(v[i])
    }
    return(s + "]")
}

string scalar j_ivec(real colvector v)
{
    real scalar i, n
    string scalar s
    n = length(v)
    if (n == 0) return("[]")
    s = "["
    for (i = 1; i <= n; i++) {
        if (i > 1) s = s + ", "
        s = s + j_int(v[i])
    }
    return(s + "]")
}

void jw_write_mat(struct JsonWriter scalar jw, string scalar key, real matrix M, real scalar trailing_comma)
{
    real scalar r, c, nr, nc
    string scalar row_s, comma
    comma = trailing_comma ? "," : ""
    nr = rows(M)
    nc = cols(M)
    if (nr == 0) {
        jw_line(jw, j_escape(key) + ": []" + comma)
        return
    }
    jw_line(jw, j_escape(key) + ": [")
    jw.indent = jw.indent + 1
    for (r = 1; r <= nr; r++) {
        row_s = "["
        for (c = 1; c <= nc; c++) {
            if (c > 1) row_s = row_s + ", "
            row_s = row_s + j_num(M[r, c])
        }
        row_s = row_s + (r < nr ? "]," : "]")
        jw_line(jw, row_s)
    }
    jw.indent = jw.indent - 1
    jw_line(jw, "]" + comma)
}

// ----------------------------------------------------------------------------
// 1. Panel Struct & Linear Algebra Helpers
// ----------------------------------------------------------------------------

struct PanelData {
    real scalar n_obs
    real scalar n_units
    real scalar n_periods
    real scalar n_clusters
    real scalar is_balanced
    real scalar is_unweighted
    real scalar min_time
    real scalar max_time
    real colvector periods
    real colvector unit_idx
    real colvector time_idx
    real colvector cluster_idx
    real colvector outcome
    real colvector treatment
    real colvector weights
}

struct PanelData scalar load_panel_from_stata()
{
    struct PanelData scalar p
    real colvector u_raw, t_raw, c_raw, y_raw, d_raw, w_raw, ord
    real scalar i, has_w

    u_raw = st_data(., "_u_id")
    t_raw = st_data(., "_t_id")
    c_raw = st_data(., "_cl_id")
    y_raw = st_data(., "outcome")
    d_raw = st_data(., "treatment")
    has_w = 0
    for (i = 1; i <= st_nvar(); i++) {
        if (st_varname(i) == "weight") {
            has_w = 1
            break
        }
    }
    if (has_w) {
        w_raw = st_data(., "weight")
    } else {
        w_raw = J(rows(y_raw), 1, 1)
    }
    p.periods = st_matrix("_periods")'
    p.n_obs = rows(y_raw)
    p.n_units = max(u_raw)
    p.n_periods = rows(p.periods)
    p.n_clusters = max(c_raw)

    ord = order((u_raw, t_raw), (1, 2))
    p.unit_idx = u_raw[ord]
    p.time_idx = t_raw[ord]
    p.cluster_idx = c_raw[ord]
    p.outcome = y_raw[ord]
    p.treatment = d_raw[ord]
    p.weights = w_raw[ord]

    p.is_balanced = (p.n_obs == p.n_units * p.n_periods)
    p.is_unweighted = all(p.weights :== p.weights[1])
    p.min_time = p.periods[1]
    p.max_time = p.periods[p.n_periods]
    return(p)
}

real scalar quantile_type7(real colvector x_in, real scalar q)
{
    real colvector xs
    real scalar n, h, lo, hi, frac
    n = length(x_in)
    if (n == 0) return(.)
    xs = sort(x_in, 1)
    if (n == 1) return(xs[1])
    h = q * (n - 1) + 1
    lo = floor(h)
    hi = ceil(h)
    if (lo < 1) lo = 1
    if (hi > n) hi = n
    frac = h - lo
    return(xs[lo] * (1 - frac) + xs[hi] * frac)
}

real colvector unique_sorted_vec(real colvector x)
{
    real colvector s, keep
    real scalar n, i
    n = length(x)
    if (n == 0) return(J(0, 1, 0))
    s = sort(x, 1)
    if (n == 1) return(s)
    keep = (1 \ (s[2..n] :!= s[1..(n-1)]))
    return(select(s, keep))
}

real colvector agg_by_group(real colvector vals, real colvector grp, real scalar n_grp)
{
    real colvector out
    real scalar i, n
    out = J(n_grp, 1, 0)
    n = length(vals)
    for (i = 1; i <= n; i++) {
        out[grp[i]] = out[grp[i]] + vals[i]
    }
    return(out)
}

real matrix agg_mat_by_group(real matrix M, real colvector grp, real scalar n_grp)
{
    real matrix out
    real scalar i, n
    out = J(n_grp, cols(M), 0)
    n = rows(M)
    for (i = 1; i <= n; i++) {
        out[grp[i], .] = out[grp[i], .] + M[i, .]
    }
    return(out)
}

// Bipartite connected components & anchor periods for general TWFE Schur projection
real colvector find_bipartite_anchors(real scalar n_u, real scalar n_t,
                                      real colvector u_idx, real colvector t_idx,
                                      real scalar n_comp)
{
    real colvector vis_u, vis_t, anchors, stack_is_u, stack_node
    real matrix adj_u_rows, adj_t_rows
    real scalar m, t0, top, is_u, node, k, r, u, t
    real colvector u_deg, t_deg, u_off, t_off, u_flat, t_flat, u_cur, t_cur

    m = length(u_idx)
    u_deg = J(n_u, 1, 0)
    t_deg = J(n_t, 1, 0)
    for (r = 1; r <= m; r++) {
        u_deg[u_idx[r]] = u_deg[u_idx[r]] + 1
        t_deg[t_idx[r]] = t_deg[t_idx[r]] + 1
    }
    u_off = J(n_u + 1, 1, 1)
    t_off = J(n_t + 1, 1, 1)
    for (u = 1; u <= n_u; u++) u_off[u + 1] = u_off[u] + u_deg[u]
    for (t = 1; t <= n_t; t++) t_off[t + 1] = t_off[t] + t_deg[t]

    u_flat = J(m, 1, 0)
    t_flat = J(m, 1, 0)
    u_cur = u_off[1..n_u]
    t_cur = t_off[1..n_t]
    for (r = 1; r <= m; r++) {
        u = u_idx[r]
        t = t_idx[r]
        u_flat[u_cur[u]] = t
        u_cur[u] = u_cur[u] + 1
        t_flat[t_cur[t]] = u
        t_cur[t] = t_cur[t] + 1
    }

    vis_u = J(n_u, 1, 0)
    vis_t = J(n_t, 1, 0)
    anchors = J(n_t, 1, 0)
    stack_is_u = J(n_u + n_t, 1, 0)
    stack_node = J(n_u + n_t, 1, 0)
    n_comp = 0

    for (t0 = 1; t0 <= n_t; t0++) {
        if (vis_t[t0] | t_deg[t0] == 0) continue
        n_comp = n_comp + 1
        anchors[t0] = 1
        vis_t[t0] = 1
        top = 1
        stack_is_u[1] = 0
        stack_node[1] = t0
        while (top > 0) {
            is_u = stack_is_u[top]
            node = stack_node[top]
            top = top - 1
            if (is_u) {
                for (k = u_off[node]; k < u_off[node + 1]; k++) {
                    t = u_flat[k]
                    if (!vis_t[t]) {
                        vis_t[t] = 1
                        top = top + 1
                        stack_is_u[top] = 0
                        stack_node[top] = t
                    }
                }
            } else {
                for (k = t_off[node]; k < t_off[node + 1]; k++) {
                    u = t_flat[k]
                    if (!vis_u[u]) {
                        vis_u[u] = 1
                        top = top + 1
                        stack_is_u[top] = 1
                        stack_node[top] = u
                    }
                }
            }
        }
    }
    return(anchors)
}

// Exact weighted two-way FE projection for matrix M x K
real matrix project_twoway_fe(real matrix V, real scalar n_u, real scalar n_t,
                              real colvector u_idx, real colvector t_idx,
                              real colvector w, real scalar n_comp)
{
    real scalar m, k, is_bal, is_unw, r
    real matrix u_sum, t_sum, out, wv, b_n, b_t, B, S, S_red, rhs, lam, alpha
    real rowvector g_mean
    real colvector w_u, w_t, anchors, free_t, inv_wu

    m = rows(V)
    k = cols(V)
    is_bal = (m == n_u * n_t)
    is_unw = all(w :== w[1])

    if (is_bal & is_unw) {
        n_comp = 1
        u_sum = agg_mat_by_group(V, u_idx, n_u) :/ n_t
        t_sum = agg_mat_by_group(V, t_idx, n_t) :/ n_u
        g_mean = colsum(V) :/ m
        out = V - u_sum[u_idx, .] - t_sum[t_idx, .] :+ g_mean
        return(out)
    }

    w_u = agg_by_group(w, u_idx, n_u)
    w_t = agg_by_group(w, t_idx, n_t)
    B = J(n_u, n_t, 0)
    for (r = 1; r <= m; r++) {
        B[u_idx[r], t_idx[r]] = B[u_idx[r], t_idx[r]] + w[r]
    }
    inv_wu = (w_u :> 0) :* (1 :/ editvalue(w_u, 0, 1))
    S = diag(w_t) - cross(B, inv_wu :* B)
    S = 0.5 * (S + S')

    n_comp = 0
    anchors = find_bipartite_anchors(n_u, n_t, u_idx, t_idx, n_comp)
    free_t = selectindex(anchors :== 0)

    wv = V :* w
    b_n = agg_mat_by_group(wv, u_idx, n_u)
    b_t = agg_mat_by_group(wv, t_idx, n_t)
    rhs = b_t - cross(B, inv_wu :* b_n)
    lam = J(n_t, k, 0)
    if (length(free_t) > 0) {
        S_red = S[free_t, free_t]
        lam[free_t, .] = cholsolve(S_red, rhs[free_t, .])
    }
    alpha = inv_wu :* (b_n - B * lam)
    out = V - alpha[u_idx, .] - lam[t_idx, .]
    return(out)
}

// Column-pivoted Householder QR for exact rank revelation
struct QrRes {
    real scalar rank
    real colvector kept_cols
    real colvector dropped_cols
    real colvector beta
    real matrix R11_inv
    real matrix bread
    real matrix resid_w
    real matrix Z_kept
}

struct QrRes scalar pivoted_qr_ols(real matrix Z_in, real colvector y_in)
{
    struct QrRes scalar res
    real scalar m, n, j, k, piv_idx, tmp_i, norm_x, s, v0, beta_h, diag_max, tol
    real matrix A, R, R11
    real colvector y, col_norms, piv, v, qty, u, r11_inv_col

    m = rows(Z_in)
    n = cols(Z_in)
    A = Z_in
    y = y_in
    piv = (1::n)

    if (n == 0) {
        res.rank = 0
        res.kept_cols = J(0, 1, 0)
        res.dropped_cols = J(0, 1, 0)
        res.beta = J(0, 1, 0)
        res.R11_inv = J(0, 0, 0)
        res.bread = J(0, 0, 0)
        res.resid_w = y
        res.Z_kept = J(m, 0, 0)
        return(res)
    }

    col_norms = colsum(A :* A)'
    for (j = 1; j <= n; j++) {
        // Choose remaining column with max remaining norm
        piv_idx = j
        for (k = j + 1; k <= n; k++) {
            if (col_norms[k] > col_norms[piv_idx]) piv_idx = k
        }
        if (piv_idx != j) {
            A[., (j, piv_idx)] = A[., (piv_idx, j)]
            tmp_i = piv[j]; piv[j] = piv[piv_idx]; piv[piv_idx] = tmp_i
            tmp_i = col_norms[j]; col_norms[j] = col_norms[piv_idx]; col_norms[piv_idx] = tmp_i
        }

        v = A[j..m, j]
        norm_x = sqrt(quadcross(v, v))
        if (norm_x > 0) {
            s = (v[1] >= 0 ? -norm_x : norm_x)
            v0 = v[1] - s
            v[1] = v0
            beta_h = 2 / quadcross(v, v)
            A[j, j] = s
            if (j < m) {
                A[(j + 1)..m, j] = J(m - j, 1, 0)
            }
            if (j < n) {
                A[j..m, (j + 1)..n] = A[j..m, (j + 1)..n] - v * (beta_h * cross(v, A[j..m, (j + 1)..n]))
                for (k = j + 1; k <= n; k++) {
                    col_norms[k] = col_norms[k] - A[j, k]^2
                }
            }
            y[j..m] = y[j..m] - v * (beta_h * quadcross(v, y[j..m]))
        }
    }

    diag_max = abs(A[1, 1])
    tol = max((m, n)) * epsilon(1) * diag_max
    res.rank = 0
    for (j = 1; j <= n; j++) {
        if (abs(A[j, j]) > tol) {
            res.rank = j
        } else {
            break
        }
    }

    if (res.rank == 0) {
        res.kept_cols = J(0, 1, 0)
        res.dropped_cols = piv
        res.beta = J(0, 1, 0)
        res.R11_inv = J(0, 0, 0)
        res.bread = J(0, 0, 0)
        res.resid_w = y_in
        res.Z_kept = J(m, 0, 0)
        return(res)
    }

    res.kept_cols = piv[1..res.rank]
    res.dropped_cols = (res.rank < n ? piv[(res.rank + 1)..n] : J(0, 1, 0))
    R11 = uppertriangle(A[1..res.rank, 1..res.rank])
    qty = y[1..res.rank]
    res.beta = solveupper(R11, qty)
    res.R11_inv = solveupper(R11, I(res.rank))
    res.bread = res.R11_inv * res.R11_inv'
    res.Z_kept = Z_in[., res.kept_cols]
    res.resid_w = y_in - res.Z_kept * res.beta
    return(res)
}

// ----------------------------------------------------------------------------
// 2. Sun & Abraham (2021) IW Estimator (using Stata areg + Mata IW/CRVE/IF)
// ----------------------------------------------------------------------------

struct InferStat {
    real scalar valid
    real scalar estimate
    real scalar std_error
    real scalar t_stat
    real scalar p_value
    real scalar ci_lower
    real scalar ci_upper
}

struct EsRow {
    struct InferStat scalar st
    real scalar event_time
    real scalar n_cohorts
    real scalar total_weight
}

struct CohortCell {
    real scalar cohort
    real scalar event_time
    real scalar estimate
    real scalar std_error
    real scalar cohort_share
    real scalar cell_weight
    real scalar n_obs
}

struct SaVariant {
    real scalar applicable
    real scalar ref_period
    struct InferStat scalar att_overall
    struct InferStat scalar att_equal_horizon
    struct EsRow colvector event_study
    real matrix vcov
    // diagnostics
    real scalar n_obs
    real scalar n_units
    real scalar n_periods
    real scalar n_clusters
    real scalar n_always_treated_dropped
    real scalar n_post_control_obs_dropped
    real scalar has_ctrl_cohort
    real scalar control_cohort_used
    real scalar n_fe_components
    real scalar absorbed_fe_dof
    real scalar non_nested_fe_dof
    real scalar design_rank
    real scalar dof_scale_factor
    real scalar n_dropped_cells
    real scalar include_cells
    struct CohortCell colvector cohort_cells
}

struct SaResult {
    real scalar applicable
    struct SaVariant scalar plug_in_nested
    struct SaVariant scalar plug_in_full
    struct SaVariant scalar full_if_nested
    struct SaVariant scalar plug_in_asymptotic
}

struct InferStat scalar make_infer_stat(real scalar est, real scalar se, real scalar df_t, real scalar crit)
{
    struct InferStat scalar s
    s.valid = 1
    s.estimate = est
    s.std_error = se
    s.ci_lower = est - crit * se
    s.ci_upper = est + crit * se
    if (se <= 0) {
        s.t_stat = (est == 0 ? 0 : .)
        s.p_value = (est == 0 ? 1 : 0)
    } else {
        s.t_stat = est / se
        s.p_value = min((1, max((0, 2 * ttail(df_t, abs(s.t_stat))))))
    }
    return(s)
}

struct SaVariant scalar build_sa_variant(
    real matrix psi, real colvector psi_att, string scalar dof_mode, real scalar include_cells,
    real scalar n_clusters_est, real scalar m_est, real scalar n_units_est, real scalar n_periods_est,
    real scalar n_always_dropped, real scalar n_post_ctrl_dropped, real scalar has_ctrl_coh, real scalar ctrl_coh,
    real scalar n_comp, real scalar d_fe, real scalar non_nested_fe_dof, real scalar rank, real scalar n_dropped,
    real scalar ref_period, real colvector horizons, real colvector nu_hat, real colvector h_tot_w,
    real colvector h_n_coh, real scalar has_post_cells, real scalar att_overall_est, real colvector post_h_idx,
    real colvector param_var_raw, real matrix cell_pairs, real colvector kept_pos_of_col,
    real colvector cell_share, real colvector cell_weight, real colvector cell_n_obs,
    real scalar df_t, real scalar crit)
{
    struct SaVariant scalar v
    real scalar c_dof, n_h, h_idx, se, se_ov, est_eq, se_eq, n_cells, col_idx, pos, k_idx
    real matrix vcov
    real colvector psi_eq, param_se

    if (dof_mode == "nested") {
        c_dof = (n_clusters_est / (n_clusters_est - 1)) * ((m_est - 1) / (m_est - (rank + non_nested_fe_dof)))
    } else if (dof_mode == "full") {
        c_dof = (n_clusters_est / (n_clusters_est - 1)) * ((m_est - 1) / (m_est - (rank + d_fe)))
    } else if (dof_mode == "cluster") {
        c_dof = n_clusters_est / (n_clusters_est - 1)
    } else {
        c_dof = 1
    }

    vcov = c_dof * cross(psi, psi)
    vcov = 0.5 * (vcov + vcov')
    n_h = length(horizons)
    for (h_idx = 1; h_idx <= n_h; h_idx++) {
        if (vcov[h_idx, h_idx] < 0) vcov[h_idx, h_idx] = 0
    }

    v.applicable = 1
    v.ref_period = ref_period
    v.vcov = vcov
    v.event_study = EsRow(n_h, 1)
    for (h_idx = 1; h_idx <= n_h; h_idx++) {
        se = sqrt(max((vcov[h_idx, h_idx], 0)))
        v.event_study[h_idx].st = make_infer_stat(nu_hat[h_idx], se, df_t, crit)
        v.event_study[h_idx].event_time = horizons[h_idx]
        v.event_study[h_idx].n_cohorts = h_n_coh[h_idx]
        v.event_study[h_idx].total_weight = h_tot_w[h_idx]
    }

    if (has_post_cells) {
        se_ov = sqrt(max((c_dof * quadcross(psi_att, psi_att), 0)))
        v.att_overall = make_infer_stat(att_overall_est, se_ov, df_t, crit)
    } else {
        v.att_overall.valid = 0
    }

    if (length(post_h_idx) > 0) {
        est_eq = mean(nu_hat[post_h_idx])
        psi_eq = rowsum(psi[., post_h_idx]) :/ length(post_h_idx)
        se_eq = sqrt(max((c_dof * quadcross(psi_eq, psi_eq), 0)))
        v.att_equal_horizon = make_infer_stat(est_eq, se_eq, df_t, crit)
    } else {
        v.att_equal_horizon.valid = 0
    }

    v.n_obs = m_est
    v.n_units = n_units_est
    v.n_periods = n_periods_est
    v.n_clusters = n_clusters_est
    v.n_always_treated_dropped = n_always_dropped
    v.n_post_control_obs_dropped = n_post_ctrl_dropped
    v.has_ctrl_cohort = has_ctrl_coh
    v.control_cohort_used = ctrl_coh
    v.n_fe_components = n_comp
    v.absorbed_fe_dof = d_fe
    v.non_nested_fe_dof = non_nested_fe_dof
    v.design_rank = rank
    v.dof_scale_factor = c_dof
    v.n_dropped_cells = n_dropped
    v.include_cells = include_cells

    if (include_cells) {
        param_se = sqrt(rowmax((c_dof * param_var_raw, J(rank, 1, 0))))
        n_cells = rows(cell_pairs)
        v.cohort_cells = CohortCell(rank, 1)
        k_idx = 0
        for (col_idx = 1; col_idx <= n_cells; col_idx++) {
            pos = kept_pos_of_col[col_idx]
            if (pos > 0) {
                k_idx = k_idx + 1
                v.cohort_cells[k_idx].cohort = cell_pairs[col_idx, 1]
                v.cohort_cells[k_idx].event_time = cell_pairs[col_idx, 2]
                v.cohort_cells[k_idx].estimate = . // filled by caller
                v.cohort_cells[k_idx].std_error = param_se[pos]
                v.cohort_cells[k_idx].cohort_share = cell_share[col_idx]
                v.cohort_cells[k_idx].cell_weight = cell_weight[col_idx]
                v.cohort_cells[k_idx].n_obs = cell_n_obs[col_idx]
            }
        }
    } else {
        v.cohort_cells = CohortCell(0, 1)
    }
    return(v)
}

struct SaResult scalar estimate_sun_abraham_with_areg(
    struct PanelData scalar p, real scalar ref_period, real scalar alpha,
    real colvector b_areg_cells, real matrix V_areg_cells)
{
    struct SaResult scalar out
    struct QrRes scalar qr
    real scalar n_u_all, i, r, u, s_i, e_i, has_never, n_always_dropped, has_ctrl_coh, ctrl_coh
    real scalar n_post_ctrl_dropped, m_est, n_units_est, n_periods_est, n_clusters_est, n_cells
    real scalar n_comp, d_fe, unit_nested, period_nested, non_nested_fe_dof, rank
    real scalar n_h, h_idx, w_tot, acc, share, pos, col_idx, w_plus, att_overall_est, df_t, crit
    real scalar max_b_diff, max_v_diff, c_full_check, g
    real colvector is_always, unit_coh, split_start, split_end, du, tu, adopting, keep
    real colvector u_kept, t_kept, c_kept, y_est, w_est, u_est, t_est, c_est
    real colvector u_vals, t_vals, c_vals, obs_coh, obs_cal_t, is_tr_coh, obs_rel, valid_mask
    real colvector cell_weight, cell_n_obs, obs_cell_idx, valid_rows, sw, y_tilde_w, beta_kept
    real colvector resid_w, param_var_raw, kept_pos_of_col, u_cl, t_cl, horizons, nu_hat, h_tot_w, h_n_coh
    real colvector cell_share, cell_to_h, post_cells, post_mask, w_att, psi_att_delta, psi_att_w
    real colvector psi_att_full, post_h_idx, col_mask
    real matrix cell_pairs, z_mat, stacked, proj, z_tilde_w, u_scores, h_cluster, w_agg
    real matrix psi_delta, psi_w, psi_full, vcov_full_cells

    n_u_all = p.n_units
    if (!all((abs(p.treatment) :<= 1e-12) :| (abs(p.treatment :- 1) :<= 1e-12))) {
        out.applicable = 0
        return(out)
    }

    is_always = J(n_u_all, 1, 0)
    unit_coh = J(n_u_all, 1, .)
    has_never = 0
    adopting = J(n_u_all, 1, .)

    // Panel is sorted by (unit_idx, time_idx)
    r = 1
    while (r <= p.n_obs) {
        u = p.unit_idx[r]
        s_i = r
        while (r <= p.n_obs) {
            if (p.unit_idx[r] != u) break
            r = r + 1
        }
        e_i = r - 1
        du = (abs(p.treatment[s_i..e_i] :- 1) :<= 1e-12)
        tu = p.periods[p.time_idx[s_i..e_i]]
        if (length(du) > 1) {
            if (any((du[2..length(du)] - du[1..(length(du) - 1)]) :< 0)) {
                out.applicable = 0
                return(out)
            }
        }
        if (all(du)) {
            unit_coh[u] = tu[1]
            is_always[u] = 1
        } else if (!any(du)) {
            unit_coh[u] = .
            has_never = 1
        } else {
            for (i = 1; i <= length(du); i++) {
                if (du[i]) {
                    unit_coh[u] = tu[i]
                    break
                }
            }
            if (unit_coh[u] <= p.min_time) {
                is_always[u] = 1
            } else {
                adopting[u] = unit_coh[u]
            }
        }
    }

    adopting = unique_sorted_vec(select(adopting, adopting :!= .))
    n_always_dropped = sum(is_always)
    if (has_never) {
        has_ctrl_coh = 0
        ctrl_coh = .
    } else if (length(adopting) >= 2) {
        has_ctrl_coh = 1
        ctrl_coh = adopting[length(adopting)]
    } else {
        out.applicable = 0
        return(out)
    }

    keep = !is_always[p.unit_idx]
    n_post_ctrl_dropped = 0
    if (has_ctrl_coh) {
        n_post_ctrl_dropped = sum(keep :& (p.periods[p.time_idx] :>= ctrl_coh))
        keep = keep :& (p.periods[p.time_idx] :< ctrl_coh)
    }

    u_kept = select(p.unit_idx, keep)
    t_kept = select(p.time_idx, keep)
    c_kept = select(p.cluster_idx, keep)
    y_est = select(p.outcome, keep)
    w_est = select(p.weights, keep)
    m_est = length(y_est)

    // Dense 1..K re-indexing
    u_vals = unique_sorted_vec(u_kept)
    t_vals = unique_sorted_vec(t_kept)
    c_vals = unique_sorted_vec(c_kept)
    n_units_est = length(u_vals)
    n_periods_est = length(t_vals)
    n_clusters_est = length(c_vals)

    u_est = J(m_est, 1, 0)
    t_est = J(m_est, 1, 0)
    c_est = J(m_est, 1, 0)
    // Map dense indices (u_vals, t_vals, c_vals are sorted)
    for (r = 1; r <= m_est; r++) {
        // Binary search or direct map if unchanged
        u_est[r] = (n_units_est == p.n_units ? u_kept[r] : sum(u_vals :<= u_kept[r]))
        t_est[r] = (n_periods_est == p.n_periods ? t_kept[r] : sum(t_vals :<= t_kept[r]))
        c_est[r] = (n_clusters_est == p.n_clusters ? c_kept[r] : sum(c_vals :<= c_kept[r]))
    }

    obs_coh = unit_coh[u_kept]
    obs_cal_t = p.periods[t_kept]
    is_tr_coh = (obs_coh :!= .) :& (has_ctrl_coh ? (obs_coh :!= ctrl_coh) : J(m_est, 1, 1))
    obs_rel = obs_cal_t - obs_coh
    valid_mask = is_tr_coh :& (obs_rel :!= ref_period)
    valid_rows = selectindex(valid_mask)

    // Enumerate unique (cohort, rel_time) pairs in lexicographical order
    cell_pairs = uniqrows((obs_coh[valid_rows], obs_rel[valid_rows]))
    cell_pairs = sort(cell_pairs, (1, 2))
    n_cells = rows(cell_pairs)

    z_mat = J(m_est, n_cells, 0)
    obs_cell_idx = J(m_est, 1, 0)
    cell_weight = J(n_cells, 1, 0)
    cell_n_obs = J(n_cells, 1, 0)

    for (i = 1; i <= length(valid_rows); i++) {
        r = valid_rows[i]
        // Lookup (obs_coh[r], obs_rel[r])
        for (col_idx = 1; col_idx <= n_cells; col_idx++) {
            if (cell_pairs[col_idx, 1] == obs_coh[r] & cell_pairs[col_idx, 2] == obs_rel[r]) {
                z_mat[r, col_idx] = 1
                obs_cell_idx[r] = col_idx
                cell_weight[col_idx] = cell_weight[col_idx] + w_est[r]
                cell_n_obs[col_idx] = cell_n_obs[col_idx] + 1
                break
            }
        }
    }

    stacked = (y_est, z_mat)
    n_comp = 0
    proj = project_twoway_fe(stacked, n_units_est, n_periods_est, u_est, t_est, w_est, n_comp)
    sw = sqrt(w_est)
    y_tilde_w = proj[., 1] :* sw
    z_tilde_w = proj[., 2..(n_cells + 1)] :* sw

    qr = pivoted_qr_ols(z_tilde_w, y_tilde_w)
    rank = qr.rank
    beta_kept = qr.beta
    resid_w = qr.resid_w

    kept_pos_of_col = J(n_cells, 1, 0)
    for (pos = 1; pos <= rank; pos++) {
        kept_pos_of_col[qr.kept_cols[pos]] = pos
    }

    // Check FE nesting inside clusters
    u_cl = J(n_units_est, 1, 0)
    t_cl = J(n_periods_est, 1, 0)
    unit_nested = 1
    period_nested = 1
    for (r = 1; r <= m_est; r++) {
        u = u_est[r]; i = t_est[r]; g = c_est[r]
        if (u_cl[u] == 0) u_cl[u] = g
        else if (u_cl[u] != g) unit_nested = 0
        if (t_cl[i] == 0) t_cl[i] = g
        else if (t_cl[i] != g) period_nested = 0
    }
    d_fe = n_units_est + n_periods_est - n_comp
    if (unit_nested & period_nested) {
        non_nested_fe_dof = 0
    } else if (unit_nested) {
        non_nested_fe_dof = max((n_periods_est - n_comp, 0))
    } else if (period_nested) {
        non_nested_fe_dof = max((n_units_est - n_comp, 0))
    } else {
        non_nested_fe_dof = d_fe
    }

    // Cluster scores u_g = sum_{(i,t) in g} z_kept * resid_w
    u_scores = agg_mat_by_group(qr.Z_kept :* resid_w, c_est, n_clusters_est)
    h_cluster = u_scores * qr.bread'
    param_var_raw = colsum(h_cluster :* h_cluster)'

    // Verify Stata areg parity when zero cells dropped
    if (length(b_areg_cells) == rank & rank == n_cells) {
        // Reorder beta_kept to canonical cell order
        max_b_diff = max(abs(beta_kept[kept_pos_of_col] - b_areg_cells))
        c_full_check = (n_clusters_est / (n_clusters_est - 1)) * ((m_est - 1) / (m_est - (rank + d_fe)))
        vcov_full_cells = c_full_check * cross(h_cluster, h_cluster)
        vcov_full_cells = vcov_full_cells[kept_pos_of_col, kept_pos_of_col]
        max_v_diff = max(abs(vcov_full_cells - V_areg_cells))
        if (max_b_diff > 1e-10 | max_v_diff > 1e-10) {
            errprintf("areg parity check failed: max_b_diff=%g, max_v_diff=%g\n", max_b_diff, max_v_diff)
            exit(error(498))
        }
    }

    // Group kept cells by relative time
    horizons = unique_sorted_vec(select(cell_pairs[., 2], kept_pos_of_col :> 0))
    n_h = length(horizons)
    w_agg = J(n_h, rank, 0)
    nu_hat = J(n_h, 1, 0)
    h_tot_w = J(n_h, 1, 0)
    h_n_coh = J(n_h, 1, 0)
    cell_share = J(n_cells, 1, 0)
    cell_to_h = J(n_cells, 1, 0)

    for (h_idx = 1; h_idx <= n_h; h_idx++) {
        col_mask = (cell_pairs[., 2] :== horizons[h_idx]) :& (kept_pos_of_col :> 0)
        w_tot = sum(select(cell_weight, col_mask))
        h_tot_w[h_idx] = w_tot
        h_n_coh[h_idx] = sum(col_mask)
        acc = 0
        for (col_idx = 1; col_idx <= n_cells; col_idx++) {
            if (col_mask[col_idx]) {
                share = cell_weight[col_idx] / w_tot
                cell_share[col_idx] = share
                cell_to_h[col_idx] = h_idx
                pos = kept_pos_of_col[col_idx]
                w_agg[h_idx, pos] = share
                acc = acc + share * beta_kept[pos]
            }
        }
        nu_hat[h_idx] = acc
    }

    psi_delta = h_cluster * w_agg'
    psi_w = J(n_clusters_est, n_h, 0)
    for (i = 1; i <= length(valid_rows); i++) {
        r = valid_rows[i]
        col_idx = obs_cell_idx[r]
        h_idx = cell_to_h[col_idx]
        if (h_idx <= 0) continue
        pos = kept_pos_of_col[col_idx]
        psi_w[c_est[r], h_idx] = psi_w[c_est[r], h_idx] + (w_est[r] / h_tot_w[h_idx]) * (beta_kept[pos] - nu_hat[h_idx])
    }
    psi_full = psi_delta + psi_w

    post_mask = (cell_pairs[., 2] :>= 0) :& (kept_pos_of_col :> 0)
    post_cells = selectindex(post_mask)
    w_att = J(rank, 1, 0)
    att_overall_est = 0
    if (length(post_cells) > 0) {
        w_plus = sum(cell_weight[post_cells])
        for (i = 1; i <= length(post_cells); i++) {
            col_idx = post_cells[i]
            share = cell_weight[col_idx] / w_plus
            pos = kept_pos_of_col[col_idx]
            w_att[pos] = share
            att_overall_est = att_overall_est + share * beta_kept[pos]
        }
    }
    psi_att_delta = h_cluster * w_att
    psi_att_w = J(n_clusters_est, 1, 0)
    if (length(post_cells) > 0) {
        for (i = 1; i <= length(valid_rows); i++) {
            r = valid_rows[i]
            col_idx = obs_cell_idx[r]
            if (post_mask[col_idx]) {
                pos = kept_pos_of_col[col_idx]
                psi_att_w[c_est[r]] = psi_att_w[c_est[r]] + (w_est[r] / w_plus) * (beta_kept[pos] - att_overall_est)
            }
        }
    }
    psi_att_full = psi_att_delta + psi_att_w

    post_h_idx = selectindex(horizons :>= 0)
    df_t = n_clusters_est - 1
    crit = invttail(df_t, 0.5 * alpha)

    out.applicable = 1
    out.plug_in_nested = build_sa_variant(
        psi_delta, psi_att_delta, "nested", 1,
        n_clusters_est, m_est, n_units_est, n_periods_est,
        n_always_dropped, n_post_ctrl_dropped, has_ctrl_coh, ctrl_coh,
        n_comp, d_fe, non_nested_fe_dof, rank, length(qr.dropped_cols),
        ref_period, horizons, nu_hat, h_tot_w, h_n_coh, length(post_cells) > 0, att_overall_est, post_h_idx,
        param_var_raw, cell_pairs, kept_pos_of_col, cell_share, cell_weight, cell_n_obs, df_t, crit)

    // Fill cohort_cells estimate values
    r = 0
    for (col_idx = 1; col_idx <= n_cells; col_idx++) {
        pos = kept_pos_of_col[col_idx]
        if (pos > 0) {
            r = r + 1
            out.plug_in_nested.cohort_cells[r].estimate = beta_kept[pos]
        }
    }

    out.plug_in_full = build_sa_variant(
        psi_delta, psi_att_delta, "full", 0,
        n_clusters_est, m_est, n_units_est, n_periods_est,
        n_always_dropped, n_post_ctrl_dropped, has_ctrl_coh, ctrl_coh,
        n_comp, d_fe, non_nested_fe_dof, rank, length(qr.dropped_cols),
        ref_period, horizons, nu_hat, h_tot_w, h_n_coh, length(post_cells) > 0, att_overall_est, post_h_idx,
        param_var_raw, cell_pairs, kept_pos_of_col, cell_share, cell_weight, cell_n_obs, df_t, crit)

    out.full_if_nested = build_sa_variant(
        psi_full, psi_att_full, "nested", 0,
        n_clusters_est, m_est, n_units_est, n_periods_est,
        n_always_dropped, n_post_ctrl_dropped, has_ctrl_coh, ctrl_coh,
        n_comp, d_fe, non_nested_fe_dof, rank, length(qr.dropped_cols),
        ref_period, horizons, nu_hat, h_tot_w, h_n_coh, length(post_cells) > 0, att_overall_est, post_h_idx,
        param_var_raw, cell_pairs, kept_pos_of_col, cell_share, cell_weight, cell_n_obs, df_t, crit)

    out.plug_in_asymptotic = build_sa_variant(
        psi_delta, psi_att_delta, "asym", 0,
        n_clusters_est, m_est, n_units_est, n_periods_est,
        n_always_dropped, n_post_ctrl_dropped, has_ctrl_coh, ctrl_coh,
        n_comp, d_fe, non_nested_fe_dof, rank, length(qr.dropped_cols),
        ref_period, horizons, nu_hat, h_tot_w, h_n_coh, length(post_cells) > 0, att_overall_est, post_h_idx,
        param_var_raw, cell_pairs, kept_pos_of_col, cell_share, cell_weight, cell_n_obs, df_t, crit)

    return(out)
}

// ----------------------------------------------------------------------------
// 3. de Chaisemartin & D'Haultfoeuille (2020/2024) DID_M & DID_l
// ----------------------------------------------------------------------------

struct DcdhGrid {
    real scalar n_units
    real scalar n_periods
    real scalar n_clusters
    real scalar n_levels
    real matrix obs
    real matrix y
    real matrix d_val
    real matrix d_lvl
    real matrix w
    real matrix c
    real colvector d0_lvl
    real colvector d0_val
    real colvector first_sw
    real colvector sw_sign
    real scalar n_never
    real scalar n_join
    real scalar n_leave
    real scalar n_multi
}

struct DcdhGrid scalar build_dcdh_grid(struct PanelData scalar p, real scalar tol)
{
    struct DcdhGrid scalar g
    real colvector d_norm, sd, lvls, ts
    real scalar n_lvl, i, u, t, base_lvl, base_val, prev_lvl, cur, switches, r, best_l, best_d, l_i, dist

    g.n_units = p.n_units
    g.n_periods = p.n_periods
    g.n_clusters = p.n_clusters

    d_norm = editvalue(p.treatment, 0, 0)
    sd = sort(d_norm, 1)
    lvls = J(length(sd), 1, 0)
    n_lvl = 0
    for (i = 1; i <= length(sd); i++) {
        if (n_lvl == 0) {
            n_lvl = 1; lvls[1] = sd[i]
        } else if (abs(sd[i] - lvls[n_lvl]) > tol) {
            n_lvl = n_lvl + 1; lvls[n_lvl] = sd[i]
        }
    }
    lvls = lvls[1..n_lvl]
    g.n_levels = n_lvl

    g.obs = J(g.n_units, g.n_periods, 0)
    g.y = J(g.n_units, g.n_periods, 0)
    g.d_val = J(g.n_units, g.n_periods, 0)
    g.d_lvl = J(g.n_units, g.n_periods, 0)
    g.w = J(g.n_units, g.n_periods, 0)
    g.c = J(g.n_units, g.n_periods, 0)

    for (r = 1; r <= p.n_obs; r++) {
        u = p.unit_idx[r]
        t = p.time_idx[r]
        g.obs[u, t] = 1
        g.y[u, t] = p.outcome[r]
        g.d_val[u, t] = p.treatment[r]
        g.w[u, t] = p.weights[r]
        g.c[u, t] = p.cluster_idx[r]
        // Closest treatment level
        best_l = 1
        best_d = abs(d_norm[r] - lvls[1])
        for (l_i = 2; l_i <= n_lvl; l_i++) {
            dist = abs(d_norm[r] - lvls[l_i])
            if (dist < best_d) {
                best_d = dist
                best_l = l_i
            }
        }
        g.d_lvl[u, t] = best_l
    }

    g.d0_lvl = J(g.n_units, 1, 0)
    g.d0_val = J(g.n_units, 1, 0)
    g.first_sw = J(g.n_units, 1, g.n_periods + 10)
    g.sw_sign = J(g.n_units, 1, 0)
    g.n_multi = 0

    for (u = 1; u <= g.n_units; u++) {
        ts = selectindex(g.obs[u, .]')
        if (length(ts) == 0) continue
        base_lvl = g.d_lvl[u, ts[1]]
        base_val = lvls[base_lvl]
        g.d0_lvl[u] = base_lvl
        g.d0_val[u] = base_val
        prev_lvl = base_lvl
        switches = 0
        for (i = 2; i <= length(ts); i++) {
            t = ts[i]
            cur = g.d_lvl[u, t]
            if (cur != prev_lvl) {
                switches = switches + 1
                prev_lvl = cur
            }
            if (g.first_sw[u] > g.n_periods & cur != base_lvl) {
                g.first_sw[u] = t
                g.sw_sign[u] = (lvls[cur] > base_val ? 1 : -1)
            }
        }
        if (switches >= 2) g.n_multi = g.n_multi + 1
    }
    g.n_never = sum(g.first_sw :> g.n_periods)
    g.n_join = sum(g.sw_sign :> 0)
    g.n_leave = sum(g.sw_sign :< 0)
    return(g)
}

struct DidMPrepCell {
    real scalar has_p
    real scalar has_m
    real colvector gw0
    real colvector gdy0
    real colvector gwp
    real colvector gddp
    real colvector gdyp
    real colvector gwm
    real colvector gddm
    real colvector gdym
}

struct DidMRes {
    real scalar valid
    real scalar estimate
    real scalar has_j
    real scalar joiners_estimate
    real scalar has_l
    real scalar leavers_estimate
    real scalar total_switcher_weight
    real scalar joiner_weight
    real scalar leaver_weight
    real scalar n_switchers
    real scalar n_stayers
    real colvector psi
    struct DidMPrepCell colvector prep_cells
}

struct DidMRes scalar eval_did_m_grid(struct DcdhGrid scalar g, real scalar is_placebo)
{
    struct DidMRes scalar out
    struct DidMPrepCell colvector buf
    real scalar start_s, s, d, n_cells, n0, np_d, nm_d, ddp_d, ddm_d, has_p, has_m
    real scalar mean_dy0, mean_dyp, mean_dym, u_plus, v_plus, u_minus, v_minus
    real scalar w_plus_tot, w_minus_tot, n_sw_tot, n_st_tot, v_tot
    real colvector valid_v, dy, dp, dc, ws, cs, dd_raw, in_d, m0, mp, mm
    real colvector idx0, idxp, idxm, c0, cp, cm
    pointer(real colvector) matrix cell_vecs
    real matrix cell_scalars

    start_s = (is_placebo ? 3 : 2)
    if (g.n_periods < start_s) {
        out.valid = 0
        return(out)
    }

    u_plus = 0; v_plus = 0; u_minus = 0; v_minus = 0
    w_plus_tot = 0; w_minus_tot = 0; n_sw_tot = 0; n_st_tot = 0
    buf = DidMPrepCell(g.n_periods * g.n_levels, 1)
    n_cells = 0

    // Pre-allocate psi
    out.psi = J(g.n_clusters, 1, 0)

    // Store cell raw pieces for psi after est is known
    cell_vecs = J(g.n_periods * g.n_levels, 10, NULL)
    cell_scalars = J(g.n_periods * g.n_levels, 4, 0)

    for (s = start_s; s <= g.n_periods; s++) {
        valid_v = g.obs[., s] :& g.obs[., s - 1]
        if (is_placebo) {
            valid_v = valid_v :& g.obs[., s - 2] :& (g.d_lvl[., s - 2] :== g.d_lvl[., s - 1])
            dy = g.y[., s - 1] - g.y[., s - 2]
        } else {
            dy = g.y[., s] - g.y[., s - 1]
        }
        if (!any(valid_v)) continue

        dp = g.d_lvl[., s - 1]
        dc = g.d_lvl[., s]
        ws = g.w[., s]
        cs = g.c[., s]
        dd_raw = g.d_val[., s] - g.d_val[., s - 1]

        for (d = 1; d <= g.n_levels; d++) {
            in_d = valid_v :& (dp :== d)
            if (!any(in_d)) continue
            m0 = in_d :& (dc :== d)
            mp = in_d :& (dc :> d)
            mm = in_d :& (dc :< d)
            n0 = sum(select(ws, m0))
            if (n0 <= 0) continue

            np_d = sum(select(ws, mp))
            ddp_d = sum(select(ws :* dd_raw, mp))
            nm_d = sum(select(ws, mm))
            ddm_d = sum(select(ws :* (-dd_raw), mm))
            has_p = (np_d > 0 & ddp_d > 0)
            has_m = (nm_d > 0 & ddm_d > 0)
            if (!has_p & !has_m) continue

            idx0 = selectindex(m0)
            mean_dy0 = quadcross(ws[idx0], dy[idx0]) / n0
            n_st_tot = n_st_tot + length(idx0)

            idxp = (has_p ? selectindex(mp) : J(0, 1, 0))
            idxm = (has_m ? selectindex(mm) : J(0, 1, 0))

            if (has_p) {
                mean_dyp = quadcross(ws[idxp], dy[idxp]) / np_d
                u_plus = u_plus + np_d * (mean_dyp - mean_dy0)
                v_plus = v_plus + ddp_d
                w_plus_tot = w_plus_tot + np_d
                n_sw_tot = n_sw_tot + length(idxp)
            }
            if (has_m) {
                mean_dym = quadcross(ws[idxm], dy[idxm]) / nm_d
                u_minus = u_minus + nm_d * (mean_dy0 - mean_dym)
                v_minus = v_minus + ddm_d
                w_minus_tot = w_minus_tot + nm_d
                n_sw_tot = n_sw_tot + length(idxm)
            }

            n_cells = n_cells + 1
            buf[n_cells].has_p = has_p
            buf[n_cells].has_m = has_m
            buf[n_cells].gw0 = agg_by_group(ws[idx0], cs[idx0], g.n_clusters)
            buf[n_cells].gdy0 = agg_by_group(ws[idx0] :* dy[idx0], cs[idx0], g.n_clusters)
            if (has_p) {
                buf[n_cells].gwp = agg_by_group(ws[idxp], cs[idxp], g.n_clusters)
                buf[n_cells].gddp = agg_by_group(ws[idxp] :* dd_raw[idxp], cs[idxp], g.n_clusters)
                buf[n_cells].gdyp = agg_by_group(ws[idxp] :* dy[idxp], cs[idxp], g.n_clusters)
            }
            if (has_m) {
                buf[n_cells].gwm = agg_by_group(ws[idxm], cs[idxm], g.n_clusters)
                buf[n_cells].gddm = agg_by_group(ws[idxm] :* (-dd_raw[idxm]), cs[idxm], g.n_clusters)
                buf[n_cells].gdym = agg_by_group(ws[idxm] :* dy[idxm], cs[idxm], g.n_clusters)
            }

            // Save raw arrays for IF pass
            cell_scalars[n_cells, 1] = mean_dy0
            cell_scalars[n_cells, 2] = n0
            cell_scalars[n_cells, 3] = (has_p ? np_d : 0)
            cell_scalars[n_cells, 4] = (has_m ? nm_d : 0)
            cell_vecs[n_cells, 1] = &(cs[idx0])
            cell_vecs[n_cells, 2] = &(ws[idx0])
            cell_vecs[n_cells, 3] = &(dy[idx0])
            if (has_p) {
                cell_vecs[n_cells, 4] = &(cs[idxp])
                cell_vecs[n_cells, 5] = &(ws[idxp])
                cell_vecs[n_cells, 6] = &(dy[idxp])
                cell_vecs[n_cells, 7] = &(dd_raw[idxp])
            }
            if (has_m) {
                cell_vecs[n_cells, 8] = &(cs[idxm])
                cell_vecs[n_cells, 9] = &(ws[idxm])
                cell_vecs[n_cells, 10] = &(dy[idxm])
                // store -dd_raw via agg directly below using ws and dd
            }
        }
    }

    v_tot = v_plus + v_minus
    if (v_tot <= 0) {
        out.valid = 0
        return(out)
    }

    out.valid = 1
    out.estimate = (u_plus + u_minus) / v_tot
    out.has_j = (v_plus > 0)
    out.joiners_estimate = (v_plus > 0 ? u_plus / v_plus : .)
    out.has_l = (v_minus > 0)
    out.leavers_estimate = (v_minus > 0 ? u_minus / v_minus : .)
    out.total_switcher_weight = w_plus_tot + w_minus_tot
    out.joiner_weight = w_plus_tot
    out.leaver_weight = w_minus_tot
    out.n_switchers = n_sw_tot
    out.n_stayers = n_st_tot
    out.prep_cells = buf[1..n_cells]

    // Accumulate analytical influence function psi
    for (s = 1; s <= n_cells; s++) {
        mean_dy0 = cell_scalars[s, 1]
        n0 = cell_scalars[s, 2]
        np_d = cell_scalars[s, 3]
        nm_d = cell_scalars[s, 4]
        c0 = *cell_vecs[s, 1]
        if (length(c0) > 0) {
            out.psi = out.psi + agg_by_group(
                ((*cell_vecs[s, 2]) :/ v_tot) :* ((nm_d - np_d) / n0) :* ((*cell_vecs[s, 3]) :- mean_dy0),
                c0, g.n_clusters)
        }
        if (buf[s].has_p) {
            cp = *cell_vecs[s, 4]
            out.psi = out.psi + agg_by_group(
                ((*cell_vecs[s, 5]) :/ v_tot) :* (((*cell_vecs[s, 6]) :- mean_dy0) :- out.estimate :* (*cell_vecs[s, 7])),
                cp, g.n_clusters)
        }
        if (buf[s].has_m) {
            // Re-use gwm, gddm, gdym!
            // Note sum_{(i,t) in cell, cl=g} w * ((mean_dy0 - dy) - est * (-dd)) / v_tot
            // = (mean_dy0 * gwm - gdym - est * gddm) / v_tot !
            out.psi = out.psi + (mean_dy0 :* buf[s].gwm - buf[s].gdym - out.estimate :* buf[s].gddm) :/ v_tot
        }
    }
    return(out)
}

struct HorPrepCell {
    real colvector gw_ct
    real colvector gdy_ct
    real colvector gwsdy_sw
    real colvector gws_sw
    real colvector gw_sw
}

struct DidHorRes {
    real scalar valid
    real scalar horizon
    real scalar event_time
    real scalar is_placebo
    real scalar estimate
    real scalar mean_instantaneous_dose
    real scalar mean_cumulative_dose
    real scalar n_switchers
    real scalar n_joiners
    real scalar n_leavers
    real scalar total_switcher_weight
    real colvector psi
    struct HorPrepCell colvector prep_cells
}

struct DidHorRes scalar eval_did_horizon_grid(struct DcdhGrid scalar g, real scalar horizon, real scalar is_placebo)
{
    struct DidHorRes scalar out
    struct HorPrepCell colvector buf
    real scalar f_start, f_end, f, base_t, target_t, ctrl_cutoff, wt_t, d, n_cells
    real scalar sw_num, n_ell, inst_sum, cum_sum, n_sw, n_join, n_leave, n0, mean_dy0, n_s_signed, est
    real scalar m_step, t_m, k, idx_i
    real colvector valid_v, is_sw, is_ct, dy, wf, cf, msw, mct, signs, w_sw, dy_sw, did_i, inst_d, cum_d
    real matrix cell_psi_sw, cell_psi_ct, cell_w_sw

    if (horizon == 0 | g.n_periods <= horizon) {
        out.valid = 0; return(out)
    }
    f_start = (is_placebo ? 2 + horizon : 2)
    f_end = g.n_periods - horizon + 1
    if (f_start > f_end) {
        out.valid = 0; return(out)
    }

    sw_num = 0; n_ell = 0; inst_sum = 0; cum_sum = 0
    n_sw = 0; n_join = 0; n_leave = 0
    buf = HorPrepCell(g.n_periods * g.n_levels, 1)
    n_cells = 0
    out.psi = J(g.n_clusters, 1, 0)

    // Store cell contributions to psi to finish once est is known
    cell_psi_sw = J(g.n_clusters, g.n_periods * g.n_levels, 0)
    cell_psi_ct = J(g.n_clusters, g.n_periods * g.n_levels, 0)
    cell_w_sw = J(g.n_clusters, g.n_periods * g.n_levels, 0)

    for (f = f_start; f <= f_end; f++) {
        base_t = f - 1
        target_t = (is_placebo ? f - 1 - horizon : f - 1 + horizon)
        ctrl_cutoff = f - 1 + horizon
        wt_t = (is_placebo ? base_t : target_t)

        valid_v = g.obs[., base_t] :& g.obs[., target_t] :& (g.d0_lvl :> 0)
        is_sw = valid_v :& (g.first_sw :== f)
        if (is_placebo) {
            is_sw = is_sw :& g.obs[., f - 1 + horizon]
        }
        is_ct = valid_v :& (g.first_sw :> ctrl_cutoff)
        dy = g.y[., target_t] - g.y[., base_t]
        wf = g.w[., wt_t]
        cf = g.c[., wt_t]

        for (d = 1; d <= g.n_levels; d++) {
            msw = selectindex(is_sw :& (g.d0_lvl :== d))
            mct = selectindex(is_ct :& (g.d0_lvl :== d))
            if (length(msw) == 0 | length(mct) == 0) continue
            n0 = sum(wf[mct])
            if (n0 <= 0) continue

            mean_dy0 = quadcross(wf[mct], dy[mct]) / n0
            signs = g.sw_sign[msw]
            w_sw = wf[msw]
            dy_sw = dy[msw]
            did_i = signs :* (dy_sw :- mean_dy0)

            sw_num = sw_num + quadcross(w_sw, did_i)
            n_ell = n_ell + sum(w_sw)
            n_s_signed = quadcross(w_sw, signs)
            n_sw = n_sw + length(msw)
            n_join = n_join + sum(signs :> 0)
            n_leave = n_leave + sum(signs :< 0)

            if (!is_placebo) {
                inst_d = signs :* (g.d_val[msw, target_t] - g.d0_val[msw])
                inst_sum = inst_sum + quadcross(w_sw, inst_d)
                cum_d = J(length(msw), 1, 0)
                for (m_step = 1; m_step <= horizon; m_step++) {
                    t_m = f - 1 + m_step
                    for (k = 1; k <= length(msw); k++) {
                        idx_i = msw[k]
                        if (g.obs[idx_i, t_m]) {
                            cum_d[k] = cum_d[k] + signs[k] * (g.d_val[idx_i, t_m] - g.d0_val[idx_i])
                        }
                    }
                }
                cum_sum = cum_sum + quadcross(w_sw, cum_d)
            }

            n_cells = n_cells + 1
            buf[n_cells].gw_ct = agg_by_group(wf[mct], cf[mct], g.n_clusters)
            buf[n_cells].gdy_ct = agg_by_group(wf[mct] :* dy[mct], cf[mct], g.n_clusters)
            buf[n_cells].gwsdy_sw = agg_by_group(w_sw :* signs :* dy_sw, cf[msw], g.n_clusters)
            buf[n_cells].gws_sw = agg_by_group(w_sw :* signs, cf[msw], g.n_clusters)
            buf[n_cells].gw_sw = agg_by_group(w_sw, cf[msw], g.n_clusters)

            cell_psi_sw[., n_cells] = agg_by_group(w_sw :* did_i, cf[msw], g.n_clusters)
            cell_w_sw[., n_cells] = buf[n_cells].gw_sw
            cell_psi_ct[., n_cells] = agg_by_group(-(wf[mct] :* (n_s_signed / n0) :* (dy[mct] :- mean_dy0)), cf[mct], g.n_clusters)
        }
    }

    if (n_ell <= 0 | n_sw == 0) {
        out.valid = 0; return(out)
    }

    est = sw_num / n_ell
    for (k = 1; k <= n_cells; k++) {
        out.psi = out.psi + (cell_psi_sw[., k] - est :* cell_w_sw[., k] + cell_psi_ct[., k]) :/ n_ell
    }

    out.valid = 1
    out.horizon = horizon
    out.event_time = (is_placebo ? (-1 - horizon) : (horizon - 1))
    out.is_placebo = is_placebo
    out.estimate = est
    out.mean_instantaneous_dose = (is_placebo ? 0 : inst_sum / n_ell)
    out.mean_cumulative_dose = (is_placebo ? 0 : cum_sum / n_ell)
    out.n_switchers = n_sw
    out.n_joiners = n_join
    out.n_leavers = n_leave
    out.total_switcher_weight = n_ell
    out.prep_cells = buf[1..n_cells]
    return(out)
}

real rowvector boot_did_m_vec(struct DidMPrepCell colvector cells, real matrix mult_mat)
{
    real scalar b_reps, i
    real rowvector u_tot, v_tot, n0, dy0_sum, mean_dy0, ok0, np_b, ddp_b, dyp_b, okp, nm_b, ddm_b, dym_b, okm, out
    b_reps = cols(mult_mat)
    u_tot = J(1, b_reps, 0)
    v_tot = J(1, b_reps, 0)
    for (i = 1; i <= length(cells); i++) {
        n0 = cross(cells[i].gw0, mult_mat)
        dy0_sum = cross(cells[i].gdy0, mult_mat)
        ok0 = (n0 :> 0)
        mean_dy0 = dy0_sum :/ editvalue(n0, 0, 1)
        if (cells[i].has_p) {
            np_b = cross(cells[i].gwp, mult_mat)
            ddp_b = cross(cells[i].gddp, mult_mat)
            dyp_b = cross(cells[i].gdyp, mult_mat)
            okp = ok0 :& (np_b :> 0) :& (ddp_b :> 0)
            u_tot = u_tot + okp :* (np_b :* (dyp_b :/ editvalue(np_b, 0, 1) - mean_dy0))
            v_tot = v_tot + okp :* ddp_b
        }
        if (cells[i].has_m) {
            nm_b = cross(cells[i].gwm, mult_mat)
            ddm_b = cross(cells[i].gddm, mult_mat)
            dym_b = cross(cells[i].gdym, mult_mat)
            okm = ok0 :& (nm_b :> 0) :& (ddm_b :> 0)
            u_tot = u_tot + okm :* (nm_b :* (mean_dy0 - dym_b :/ editvalue(nm_b, 0, 1)))
            v_tot = v_tot + okm :* ddm_b
        }
    }
    out = J(1, b_reps, .)
    for (i = 1; i <= b_reps; i++) {
        if (v_tot[i] > 0) out[i] = u_tot[i] / v_tot[i]
    }
    return(out)
}

real rowvector boot_horizon_vec(struct HorPrepCell colvector cells, real matrix mult_mat)
{
    real scalar b_reps, i
    real rowvector num, den, n0, ok, mean_dy0, t1, t2, out
    b_reps = cols(mult_mat)
    num = J(1, b_reps, 0)
    den = J(1, b_reps, 0)
    for (i = 1; i <= length(cells); i++) {
        n0 = cross(cells[i].gw_ct, mult_mat)
        ok = (n0 :> 0)
        mean_dy0 = ok :* (cross(cells[i].gdy_ct, mult_mat) :/ editvalue(n0, 0, 1))
        t1 = cross(cells[i].gwsdy_sw, mult_mat)
        t2 = cross(cells[i].gws_sw, mult_mat) :* mean_dy0
        num = num + ok :* (t1 - t2)
        den = den + ok :* cross(cells[i].gw_sw, mult_mat)
    }
    out = J(1, b_reps, .)
    for (i = 1; i <= b_reps; i++) {
        if (den[i] > 0) out[i] = num[i] / den[i]
    }
    return(out)
}

struct DcdhStaticOut {
    real scalar valid
    real scalar estimate
    real scalar se_analytical
    real scalar has_boot
    real scalar se_bootstrap
    real scalar has_j
    real scalar joiners_estimate
    real scalar has_l
    real scalar leavers_estimate
    real scalar ci_lower
    real scalar ci_upper
    real scalar p_value
    real colvector boot_pct_ci
    real scalar total_switcher_weight
    real scalar joiner_weight
    real scalar leaver_weight
    real scalar n_switchers
    real scalar n_stayers
    real scalar n_valid_boot
}

struct DcdhHorOut {
    real scalar horizon
    real scalar event_time
    real scalar is_placebo
    real scalar estimate
    real scalar has_norm
    real scalar normalized_estimate
    real scalar mean_instantaneous_dose
    real scalar mean_cumulative_dose
    real scalar se_analytical
    real scalar has_boot
    real scalar se_bootstrap
    real scalar ci_lower
    real scalar ci_upper
    real scalar p_value
    real colvector boot_pct_ci
    real scalar n_switchers
    real scalar n_joiners
    real scalar n_leavers
    real scalar total_switcher_weight
    real scalar n_valid_boot
}

struct DcdhResult {
    real scalar applicable
    struct DcdhStaticOut scalar did_m
    struct DcdhStaticOut scalar did_m_placebo
    struct DcdhHorOut colvector placebos
    struct DcdhHorOut colvector dynamic
    real scalar has_wald
    real scalar wald_stat
    real scalar wald_df
    real scalar wald_p
    real matrix vcov_analytical
    real scalar has_vcov_boot
    real matrix vcov_bootstrap
    // diagnostics
    real scalar n_obs
    real scalar n_units
    real scalar n_periods
    real scalar n_clusters
    real scalar n_levels
    real scalar n_never
    real scalar n_join
    real scalar n_leave
    real scalar n_multi
    real scalar bootstrap_reps
}

struct DcdhStaticOut scalar pack_dcdh_static(struct DidMRes scalar ev, real rowvector b_arr,
    real scalar c_cl, real scalar run_boot, real scalar z_crit, real scalar alpha)
{
    struct DcdhStaticOut scalar s
    real colvector vals
    real scalar primary_se, n_v

    if (!ev.valid) {
        s.valid = 0; return(s)
    }
    s.valid = 1
    s.estimate = ev.estimate
    s.se_analytical = sqrt(max((c_cl * quadcross(ev.psi, ev.psi), 0)))
    s.has_j = ev.has_j
    s.joiners_estimate = ev.joiners_estimate
    s.has_l = ev.has_l
    s.leavers_estimate = ev.leavers_estimate
    s.total_switcher_weight = ev.total_switcher_weight
    s.joiner_weight = ev.joiner_weight
    s.leaver_weight = ev.leaver_weight
    s.n_switchers = ev.n_switchers
    s.n_stayers = ev.n_stayers

    s.has_boot = 0
    s.se_bootstrap = .
    s.boot_pct_ci = J(0, 1, 0)
    s.n_valid_boot = 0
    if (run_boot) {
        vals = select(b_arr', b_arr' :!= .)
        n_v = length(vals)
        s.n_valid_boot = n_v
        if (n_v >= 2) {
            s.has_boot = 1
            s.se_bootstrap = sqrt(variance(vals))
            s.boot_pct_ci = (quantile_type7(vals, 0.5 * alpha) \ quantile_type7(vals, 1 - 0.5 * alpha))
        }
    }
    primary_se = (s.has_boot ? s.se_bootstrap : s.se_analytical)
    s.ci_lower = s.estimate - z_crit * primary_se
    s.ci_upper = s.estimate + z_crit * primary_se
    s.p_value = (primary_se <= 0 ? (s.estimate == 0 ? 1 : 0) : min((1, max((0, 2 * normal(-abs(s.estimate / primary_se)))))))
    return(s)
}

struct DcdhHorOut scalar pack_dcdh_hor(struct DidHorRes scalar ev, real scalar se_ana, real rowvector b_arr,
    real scalar run_boot, real scalar z_crit, real scalar alpha)
{
    struct DcdhHorOut scalar h
    real colvector vals
    real scalar primary_se, n_v

    h.horizon = ev.horizon
    h.event_time = ev.event_time
    h.is_placebo = ev.is_placebo
    h.estimate = ev.estimate
    h.has_norm = (!ev.is_placebo & abs(ev.mean_cumulative_dose) > 1e-12)
    h.normalized_estimate = (h.has_norm ? ev.estimate / ev.mean_cumulative_dose : .)
    h.mean_instantaneous_dose = ev.mean_instantaneous_dose
    h.mean_cumulative_dose = ev.mean_cumulative_dose
    h.se_analytical = se_ana
    h.n_switchers = ev.n_switchers
    h.n_joiners = ev.n_joiners
    h.n_leavers = ev.n_leavers
    h.total_switcher_weight = ev.total_switcher_weight

    h.has_boot = 0
    h.se_bootstrap = .
    h.boot_pct_ci = J(0, 1, 0)
    h.n_valid_boot = 0
    if (run_boot) {
        vals = select(b_arr', b_arr' :!= .)
        n_v = length(vals)
        h.n_valid_boot = n_v
        if (n_v >= 2) {
            h.has_boot = 1
            h.se_bootstrap = sqrt(variance(vals))
            h.boot_pct_ci = (quantile_type7(vals, 0.5 * alpha) \ quantile_type7(vals, 1 - 0.5 * alpha))
        }
    }
    primary_se = (h.has_boot ? h.se_bootstrap : h.se_analytical)
    h.ci_lower = h.estimate - z_crit * primary_se
    h.ci_upper = h.estimate + z_crit * primary_se
    h.p_value = (primary_se <= 0 ? (h.estimate == 0 ? 1 : 0) : min((1, max((0, 2 * normal(-abs(h.estimate / primary_se)))))))
    return(h)
}

struct DcdhResult scalar estimate_dcdh(struct PanelData scalar p, real scalar n_dynamic, real scalar n_placebo,
    real scalar bootstrap_reps, real scalar seed, real scalar alpha)
{
    struct DcdhResult scalar out
    struct DcdhGrid scalar g
    struct DidMRes scalar dm, dm_pl
    struct DidHorRes colvector pls, dyns, all_h
    struct DidHorRes scalar ev
    real scalar n_cl, c_cl, z_crit, n_pl, n_dy, q_tot, h, i, j, b, run_boot, k, cov_ij
    real matrix psi_mat, vcov_ana, mult_mat, boot_joint, vcov_boot, sub_ana
    real rowvector boot_dm, boot_dm_pl
    real colvector draws, ok_i, ok_both, xi, xj, b_pl, sol

    g = build_dcdh_grid(p, 1e-12)
    n_cl = g.n_clusters
    c_cl = n_cl / (n_cl - 1)
    z_crit = invnormal(1 - 0.5 * alpha)

    dm = eval_did_m_grid(g, 0)
    if (!dm.valid) {
        errprintf("No valid matched switchers for DID_M\n")
        exit(error(498))
    }
    dm_pl = eval_did_m_grid(g, 1)

    pls = DidHorRes(n_placebo, 1)
    n_pl = 0
    for (h = n_placebo; h >= 1; h--) {
        ev = eval_did_horizon_grid(g, h, 1)
        if (ev.valid) {
            n_pl = n_pl + 1
            pls[n_pl] = ev
        }
    }
    pls = (n_pl > 0 ? pls[1..n_pl] : DidHorRes(0, 1))

    dyns = DidHorRes(n_dynamic, 1)
    n_dy = 0
    for (h = 1; h <= n_dynamic; h++) {
        ev = eval_did_horizon_grid(g, h, 0)
        if (ev.valid) {
            n_dy = n_dy + 1
            dyns[n_dy] = ev
        }
    }
    dyns = (n_dy > 0 ? dyns[1..n_dy] : DidHorRes(0, 1))

    q_tot = n_pl + n_dy
    all_h = DidHorRes(q_tot, 1)
    psi_mat = J(n_cl, q_tot, 0)
    for (i = 1; i <= n_pl; i++) {
        all_h[i] = pls[i]
        psi_mat[., i] = pls[i].psi
    }
    for (j = 1; j <= n_dy; j++) {
        all_h[n_pl + j] = dyns[j]
        psi_mat[., n_pl + j] = dyns[j].psi
    }

    vcov_ana = c_cl * cross(psi_mat, psi_mat)
    vcov_ana = 0.5 * (vcov_ana + vcov_ana')
    for (i = 1; i <= q_tot; i++) {
        if (vcov_ana[i, i] < 0) vcov_ana[i, i] = 0
    }

    run_boot = (bootstrap_reps >= 2)
    boot_dm = J(1, 0, 0)
    boot_dm_pl = J(1, 0, 0)
    boot_joint = J(q_tot, 0, 0)
    vcov_boot = J(0, 0, 0)

    if (run_boot) {
        rseed(seed)
        mult_mat = J(n_cl, bootstrap_reps, 0)
        for (b = 1; b <= bootstrap_reps; b++) {
            draws = ceil(runiform(n_cl, 1) :* n_cl)
            for (i = 1; i <= n_cl; i++) {
                k = draws[i]
                mult_mat[k, b] = mult_mat[k, b] + 1
            }
        }
        boot_dm = boot_did_m_vec(dm.prep_cells, mult_mat)
        if (dm_pl.valid) boot_dm_pl = boot_did_m_vec(dm_pl.prep_cells, mult_mat)
        boot_joint = J(q_tot, bootstrap_reps, .)
        for (i = 1; i <= q_tot; i++) {
            boot_joint[i, .] = boot_horizon_vec(all_h[i].prep_cells, mult_mat)
        }
        vcov_boot = J(q_tot, q_tot, 0)
        for (i = 1; i <= q_tot; i++) {
            for (j = i; j <= q_tot; j++) {
                ok_both = (boot_joint[i, .] :!= .) :& (boot_joint[j, .] :!= .)
                if (sum(ok_both) >= 2) {
                    xi = select(boot_joint[i, .]', ok_both')
                    xj = select(boot_joint[j, .]', ok_both')
                    cov_ij = quadcross(xi :- mean(xi), xj :- mean(xj)) / (length(xi) - 1)
                    if (i == j & cov_ij < 0) cov_ij = 0
                    vcov_boot[i, j] = cov_ij
                    vcov_boot[j, i] = cov_ij
                }
            }
        }
    }

    out.applicable = 1
    out.did_m = pack_dcdh_static(dm, boot_dm, c_cl, run_boot, z_crit, alpha)
    out.did_m_placebo = pack_dcdh_static(dm_pl, boot_dm_pl, c_cl, run_boot, z_crit, alpha)

    out.placebos = DcdhHorOut(n_pl, 1)
    for (i = 1; i <= n_pl; i++) {
        out.placebos[i] = pack_dcdh_hor(pls[i], sqrt(max((vcov_ana[i, i], 0))),
            (run_boot ? boot_joint[i, .] : J(1, 0, 0)), run_boot, z_crit, alpha)
    }
    out.dynamic = DcdhHorOut(n_dy, 1)
    for (j = 1; j <= n_dy; j++) {
        out.dynamic[j] = pack_dcdh_hor(dyns[j], sqrt(max((vcov_ana[n_pl + j, n_pl + j], 0))),
            (run_boot ? boot_joint[n_pl + j, .] : J(1, 0, 0)), run_boot, z_crit, alpha)
    }

    out.has_wald = 0
    if (n_pl >= 1) {
        b_pl = J(n_pl, 1, 0)
        for (i = 1; i <= n_pl; i++) b_pl[i] = pls[i].estimate
        sub_ana = vcov_ana[1..n_pl, 1..n_pl]
        sol = cholsolve(sub_ana, b_pl)
        if (!missing(sol[1])) {
            out.has_wald = 1
            out.wald_stat = max((quadcross(b_pl, sol), 0))
            out.wald_df = n_pl
            out.wald_p = chi2tail(n_pl, out.wald_stat)
        }
    }

    out.vcov_analytical = vcov_ana
    out.has_vcov_boot = run_boot
    out.vcov_bootstrap = vcov_boot
    out.n_obs = p.n_obs
    out.n_units = g.n_units
    out.n_periods = g.n_periods
    out.n_clusters = g.n_clusters
    out.n_levels = g.n_levels
    out.n_never = g.n_never
    out.n_join = g.n_join
    out.n_leave = g.n_leave
    out.n_multi = g.n_multi
    out.bootstrap_reps = (run_boot ? bootstrap_reps : 0)
    return(out)
}

// ----------------------------------------------------------------------------
// 4. Pure-Mata Two-Phase Simplex LP Solver (Zero External Packages)
// ----------------------------------------------------------------------------

struct LpFeas {
    real scalar feasible
    real matrix tab
    real colvector basis
}

struct LpOut {
    real scalar status   // 0=optimal, 2=infeasible, 3=unbounded
    real colvector x
    real scalar fun
}

real scalar simplex_phase_loop(real matrix tab, real colvector basis, real scalar n_vars,
                               real scalar max_iter, real scalar tol)
{
    real scalar m, rhs_col, obj_row, deg_count, use_bland, iter, q, p, k
    real scalar min_rc, min_r, piv_val, thresh
    real rowvector rc, piv_row
    real colvector neg, col_q, piv_rows, ratios, col_vec, nz, tied

    m = rows(tab) - 1
    rhs_col = cols(tab)
    obj_row = m + 1
    deg_count = 0
    use_bland = 0

    for (iter = 1; iter <= max_iter; iter++) {
        rc = tab[obj_row, 1..n_vars]
        neg = selectindex(rc' :< -tol)
        if (length(neg) == 0) return(0)

        if (use_bland) {
            q = neg[1]
        } else {
            q = neg[1]
            min_rc = rc[q]
            for (k = 2; k <= length(neg); k++) {
                if (rc[neg[k]] < min_rc) {
                    min_rc = rc[neg[k]]
                    q = neg[k]
                }
            }
        }

        col_q = tab[1..m, q]
        piv_rows = selectindex(col_q :> 1e-11)
        if (length(piv_rows) == 0) return(3)

        ratios = rowmax((tab[piv_rows, rhs_col], J(length(piv_rows), 1, 0))) :/ col_q[piv_rows]
        min_r = min(ratios)
        if (min_r <= 1e-13) {
            deg_count = deg_count + 1
            if (deg_count >= 8) use_bland = 1
        } else {
            deg_count = 0
        }

        if (use_bland) {
            thresh = min_r + 1e-12 * max((1, abs(min_r)))
            tied = select(piv_rows, ratios :<= thresh)
            p = tied[1]
            for (k = 2; k <= length(tied); k++) {
                if (basis[tied[k]] < basis[p]) p = tied[k]
            }
        } else {
            p = piv_rows[1]
            min_r = ratios[1]
            for (k = 2; k <= length(piv_rows); k++) {
                if (ratios[k] < min_r) {
                    min_r = ratios[k]
                    p = piv_rows[k]
                }
            }
        }

        piv_val = tab[p, q]
        piv_row = tab[p, .] :/ piv_val
        tab[p, .] = piv_row
        col_vec = tab[., q]
        col_vec[p] = 0
        nz = selectindex(abs(col_vec) :> 0)
        if (length(nz) > 0) {
            tab[nz, .] = tab[nz, .] - col_vec[nz] * piv_row
        }
        tab[p, q] = 1
        if (length(nz) > 0) tab[nz, q] = J(length(nz), 1, 0)
        basis[p] = q
    }
    errprintf("Two-phase simplex exceeded maximum iterations\n")
    exit(error(498))
}

struct LpFeas scalar std_lp_build_feasible_basis(real matrix A, real colvector b, real scalar feas_tol)
{
    struct LpFeas scalar res
    real scalar m, n, i, rscale, st, rhs_col, w_opt, p, q, k, m2
    real matrix A_s, tab1
    real colvector b_s, basis, keep_mask, cand, keep_rows, col_vec, nz
    real rowvector piv_row

    m = rows(A)
    n = cols(A)
    if (m == 0) {
        res.feasible = 1
        res.tab = J(0, n + 1, 0)
        res.basis = J(0, 1, 0)
        return(res)
    }

    A_s = A
    b_s = b
    for (i = 1; i <= m; i++) {
        if (b_s[i] < 0) {
            A_s[i, .] = -A_s[i, .]
            b_s[i] = -b_s[i]
        }
        rscale = max(abs(A_s[i, .]))
        if (rscale > 0) {
            A_s[i, .] = A_s[i, .] :/ rscale
            b_s[i] = b_s[i] / rscale
        }
    }

    tab1 = J(m + 1, n + m + 1, 0)
    tab1[1..m, 1..n] = A_s
    for (i = 1; i <= m; i++) tab1[i, n + i] = 1
    tab1[1..m, n + m + 1] = b_s
    tab1[m + 1, 1..n] = -colsum(A_s)
    tab1[m + 1, n + m + 1] = -sum(b_s)
    basis = ((n + 1)::(n + m))

    st = simplex_phase_loop(tab1, basis, n + m, 2000, 1e-11)
    if (st != 0) {
        res.feasible = 0; return(res)
    }
    rhs_col = n + m + 1
    w_opt = -tab1[m + 1, rhs_col]
    if (w_opt > feas_tol * (1 + max(abs(b_s)))) {
        res.feasible = 0; return(res)
    }

    keep_mask = J(m, 1, 1)
    for (p = 1; p <= m; p++) {
        if (basis[p] > n) {
            cand = selectindex(abs(tab1[p, 1..n])' :> 1e-10)
            if (length(cand) > 0) {
                q = cand[1]
                for (k = 2; k <= length(cand); k++) {
                    if (abs(tab1[p, cand[k]]) > abs(tab1[p, q])) q = cand[k]
                }
                piv_row = tab1[p, .] :/ tab1[p, q]
                tab1[p, .] = piv_row
                col_vec = tab1[., q]
                col_vec[p] = 0
                nz = selectindex(abs(col_vec) :> 0)
                if (length(nz) > 0) tab1[nz, .] = tab1[nz, .] - col_vec[nz] * piv_row
                tab1[p, q] = 1
                if (length(nz) > 0) tab1[nz, q] = J(length(nz), 1, 0)
                basis[p] = q
            } else {
                keep_mask[p] = 0
            }
        }
    }

    keep_rows = selectindex(keep_mask)
    m2 = length(keep_rows)
    res.feasible = 1
    res.tab = J(m2, n + 1, 0)
    if (m2 > 0) {
        res.tab[., 1..n] = tab1[keep_rows, 1..n]
        res.tab[., n + 1] = rowmax((tab1[keep_rows, rhs_col], J(m2, 1, 0)))
        res.basis = basis[keep_rows]
    } else {
        res.basis = J(0, 1, 0)
    }
    return(res)
}

struct LpOut scalar std_lp_solve_from_basis(struct LpFeas scalar feas, real colvector cost)
{
    struct LpOut scalar out
    real scalar n, m2, c_scale, p, q, cq, st
    real colvector c_s, basis, x
    real rowvector obj_row
    real matrix tab2

    if (!feas.feasible) {
        out.status = 2; return(out)
    }
    n = length(cost)
    m2 = rows(feas.tab)
    if (m2 == 0) {
        if (any(cost :< -1e-12)) {
            out.status = 3; return(out)
        }
        out.status = 0; out.x = J(n, 1, 0); out.fun = 0
        return(out)
    }

    c_scale = max(abs(cost))
    c_s = (c_scale > 0 ? cost :/ c_scale : cost)
    tab2 = J(m2 + 1, n + 1, 0)
    tab2[1..m2, .] = feas.tab
    obj_row = (c_s', 0)
    basis = feas.basis
    for (p = 1; p <= m2; p++) {
        q = basis[p]
        cq = obj_row[q]
        if (abs(cq) > 0) obj_row = obj_row - cq * tab2[p, .]
    }
    tab2[m2 + 1, .] = obj_row

    st = simplex_phase_loop(tab2, basis, n, 2000, 1e-11)
    if (st != 0) {
        out.status = st; return(out)
    }

    x = J(n, 1, 0)
    x[basis] = rowmax((tab2[1..m2, n + 1], J(m2, 1, 0)))
    out.status = 0
    out.x = x
    out.fun = quadcross(cost, x)
    return(out)
}

struct LpOut scalar std_lp_min(real colvector cost, real matrix A, real colvector b, real scalar feas_tol)
{
    struct LpFeas scalar feas
    feas = std_lp_build_feasible_basis(A, b, feas_tol)
    return(std_lp_solve_from_basis(feas, cost))
}

struct LpOut scalar primal_ineq_lp_min(real colvector c_vec, real matrix A_ub, real colvector b_ub, real scalar assume_feasible)
{
    struct LpOut scalar dual_res, out
    struct LpFeas scalar f_res
    real scalar m
    real matrix A_feas

    dual_res = std_lp_min(b_ub, A_ub', -c_vec, 1e-9)
    if (dual_res.status == 0) {
        out.status = 0; out.fun = -dual_res.fun; return(out)
    }
    if (dual_res.status == 3) {
        out.status = 2; return(out)
    }
    if (assume_feasible) {
        out.status = 3; return(out)
    }
    m = rows(A_ub)
    A_feas = (A_ub, -A_ub, I(m))
    f_res = std_lp_build_feasible_basis(A_feas, b_ub, 1e-9)
    out.status = (f_res.feasible ? 3 : 2)
    return(out)
}

// ----------------------------------------------------------------------------
// 5. Rambachan & Roth (2023) HonestDiD Sensitivity Analysis
// ----------------------------------------------------------------------------

struct HonestIn {
    real scalar n_pre
    real scalar n_post
    real colvector event_times
    real colvector beta
    real matrix vcov
}

struct HonestIn scalar extract_honest_from_sunab(struct SaVariant scalar sv, real scalar max_pre, real scalar max_post)
{
    struct HonestIn scalar es
    real scalar n_es, i, tt, hit, n_pre, n_post
    real colvector ev_times, pre_idx, post_idx, ord

    n_es = length(sv.event_study)
    ev_times = J(n_es, 1, 0)
    for (i = 1; i <= n_es; i++) ev_times[i] = sv.event_study[i].event_time

    pre_idx = J(max_pre, 1, 0)
    n_pre = 0
    tt = sv.ref_period - 1
    while (n_pre < max_pre) {
        hit = 0
        for (i = 1; i <= n_es; i++) {
            if (ev_times[i] == tt) {
                hit = i
                break
            }
        }
        if (hit == 0) break
        n_pre = n_pre + 1
        pre_idx[n_pre] = hit
        tt = tt - 1
    }
    pre_idx = (n_pre > 0 ? pre_idx[n_pre..1] : J(0, 1, 0))

    post_idx = J(max_post, 1, 0)
    n_post = 0
    tt = sv.ref_period + 1
    while (n_post < max_post) {
        hit = 0
        for (i = 1; i <= n_es; i++) {
            if (ev_times[i] == tt) {
                hit = i
                break
            }
        }
        if (hit == 0) break
        n_post = n_post + 1
        post_idx[n_post] = hit
        tt = tt + 1
    }
    post_idx = (n_post > 0 ? post_idx[1..n_post] : J(0, 1, 0))

    ord = (pre_idx \ post_idx)
    es.n_pre = n_pre
    es.n_post = n_post
    es.event_times = ev_times[ord]
    es.beta = J(length(ord), 1, 0)
    for (i = 1; i <= length(ord); i++) es.beta[i] = sv.event_study[ord[i]].st.estimate
    es.vcov = sv.vcov[ord, ord]
    return(es)
}

struct PolyPair {
    real matrix A
    real colvector d
}

real matrix second_diff_matrix(real scalar n_pre, real scalar n_post)
{
    real scalar total, n_rows, r, k, fi
    real matrix mat
    real rowvector idxs, coeffs

    total = n_pre + n_post
    n_rows = total - 1
    mat = J(n_rows, total, 0)
    coeffs = (1, -2, 1)
    for (r = 1; r <= n_rows; r++) {
        idxs = (r - 1, r, r + 1)
        for (k = 1; k <= 3; k++) {
            fi = idxs[k]
            if (fi < n_pre) {
                mat[r, fi + 1] = coeffs[k]
            } else if (fi > n_pre) {
                mat[r, fi] = coeffs[k]
            }
        }
    }
    return(mat)
}

struct PolyPair colvector build_polyhedra(real scalar n_pre, real scalar n_post, string scalar kind, real scalar param)
{
    struct PolyPair colvector polys
    real matrix sd_m, pre_d, post_d, rows_m
    real scalar total, k, j, s, sig, sp_i, r_idx, idx_p

    if (kind == "sd") {
        sd_m = second_diff_matrix(n_pre, n_post)
        polys = PolyPair(1, 1)
        polys[1].A = (sd_m \ -sd_m)
        polys[1].d = J(rows(polys[1].A), 1, param)
        return(polys)
    }

    total = n_pre + n_post
    pre_d = J(n_pre, total, 0)
    for (k = 1; k <= n_pre; k++) {
        if (k < n_pre) {
            pre_d[k, k] = -1; pre_d[k, k + 1] = 1
        } else {
            pre_d[k, n_pre] = -1
        }
    }
    post_d = J(n_post, total, 0)
    for (j = 1; j <= n_post; j++) {
        if (j == 1) {
            post_d[j, n_pre + 1] = 1
        } else {
            post_d[j, n_pre + j - 1] = -1; post_d[j, n_pre + j] = 1
        }
    }

    polys = PolyPair(2 * n_pre, 1)
    idx_p = 0
    for (s = 1; s <= n_pre; s++) {
        for (sig = 1; sig >= -1; sig = sig - 2) {
            idx_p = idx_p + 1
            rows_m = J(1 + 2 * (n_pre - 1) + 2 * n_post, total, 0)
            r_idx = 1
            rows_m[r_idx, .] = -sig * pre_d[s, .]
            for (sp_i = 1; sp_i <= n_pre; sp_i++) {
                if (sp_i == s) continue
                r_idx = r_idx + 1; rows_m[r_idx, .] = pre_d[sp_i, .] - sig * pre_d[s, .]
                r_idx = r_idx + 1; rows_m[r_idx, .] = -pre_d[sp_i, .] - sig * pre_d[s, .]
            }
            for (j = 1; j <= n_post; j++) {
                r_idx = r_idx + 1; rows_m[r_idx, .] = post_d[j, .] - param * sig * pre_d[s, .]
                r_idx = r_idx + 1; rows_m[r_idx, .] = -post_d[j, .] - param * sig * pre_d[s, .]
            }
            polys[idx_p].A = rows_m
            polys[idx_p].d = J(rows(rows_m), 1, 0)
        }
    }
    return(polys)
}

struct IntervalOut {
    real scalar empty
    real scalar lower   // .a = -Inf, .b = +Inf if unbounded (helper converts)
    real scalar upper
    real scalar lo_inf  // -1 = -Inf, 0 = finite
    real scalar hi_inf  // +1 = +Inf, 0 = finite
}

struct IntervalOut scalar id_set_single_poly(real colvector beta, real scalar n_pre, real scalar n_post,
    real colvector l_vec, real matrix a_mat, real colvector d_vec)
{
    struct IntervalOut scalar iv
    struct LpOut scalar res_lo, res_hi
    real colvector beta_pre, beta_post, rhs_all, post_norm, pure_pre, active, b_ub
    real matrix post_all, a_post
    real scalar l_beta_post

    beta_pre = beta[1..n_pre]
    beta_post = beta[(n_pre + 1)..(n_pre + n_post)]
    l_beta_post = quadcross(l_vec, beta_post)

    rhs_all = d_vec - a_mat[., 1..n_pre] * beta_pre
    post_all = a_mat[., (n_pre + 1)..(n_pre + n_post)]
    post_norm = rowmax(abs(post_all))
    pure_pre = (post_norm :<= 1e-15)
    if (any(pure_pre)) {
        if (any(select(rhs_all, pure_pre) :< -1e-10)) {
            iv.empty = 1; return(iv)
        }
    }
    active = selectindex(!pure_pre)
    if (length(active) == 0) {
        iv.empty = 0; iv.lo_inf = -1; iv.hi_inf = 1; iv.lower = .; iv.upper = .
        return(iv)
    }

    a_post = post_all[active, .]
    b_ub = rhs_all[active]

    res_lo = primal_ineq_lp_min(-l_vec, a_post, b_ub, 0)
    if (res_lo.status == 2) {
        iv.empty = 1
        return(iv)
    }
    if (res_lo.status == 3) {
        iv.lo_inf = -1; iv.lower = .
    } else {
        iv.lo_inf = 0; iv.lower = l_beta_post + res_lo.fun
    }

    res_hi = primal_ineq_lp_min(l_vec, a_post, b_ub, 0)
    if (res_hi.status == 2) {
        iv.empty = 1
        return(iv)
    }
    if (res_hi.status == 3) {
        iv.hi_inf = 1; iv.upper = .
    } else {
        iv.hi_inf = 0; iv.upper = l_beta_post - res_hi.fun
    }
    iv.empty = 0
    return(iv)
}

struct IntervalOut scalar compute_identified_set(struct HonestIn scalar es, real colvector l_vec,
    string scalar kind, real scalar param)
{
    struct PolyPair colvector polys
    struct IntervalOut scalar out, res
    real scalar k, found

    polys = build_polyhedra(es.n_pre, es.n_post, kind, param)
    found = 0
    out.empty = 1; out.lo_inf = 0; out.hi_inf = 0; out.lower = 0; out.upper = 0
    for (k = 1; k <= length(polys); k++) {
        res = id_set_single_poly(es.beta, es.n_pre, es.n_post, l_vec, polys[k].A, polys[k].d)
        if (!res.empty) {
            if (!found) {
                out = res; found = 1
            } else {
                if (res.lo_inf == -1 | out.lo_inf == -1) {
                    out.lo_inf = -1; out.lower = .
                } else {
                    out.lower = min((out.lower, res.lower))
                }
                if (res.hi_inf == 1 | out.hi_inf == 1) {
                    out.hi_inf = 1; out.upper = .
                } else {
                    out.upper = max((out.upper, res.upper))
                }
            }
        }
    }
    return(out)
}

real scalar folded_normal_quantile(real scalar mean_abs, real scalar alpha)
{
    real scalar mu, target, lo, hi, mid, f_mid, iter
    mu = abs(mean_abs)
    target = 1 - alpha
    lo = 0
    hi = max((mu + 12, 12))
    while (normal(hi - mu) + normal(hi + mu) - 1 - target < 0) hi = hi * 2
    for (iter = 1; iter <= 100; iter++) {
        if (hi - lo <= 1e-15 * max((1, hi))) break
        mid = 0.5 * (lo + hi)
        if (mid == lo | mid == hi) break
        f_mid = normal(mid - mu) + normal(mid + mu) - 1 - target
        if (f_mid < 0) lo = mid
        else hi = mid
    }
    return(0.5 * (lo + hi))
}

struct FlciRes {
    struct IntervalOut scalar ci
    real scalar center
    real scalar half_length
    real scalar std_error
    real scalar worst_case_bias
    real colvector optimal_weights
}

real colvector solve_lasso_cd(real matrix q_mat, real colvector g_vec, real scalar reg,
                              real colvector w_unc, real scalar lam, real colvector w_init)
{
    real scalar d, iter, max_diff, j, q_jj, r_j, neg_r, nw
    real colvector w
    if (lam <= 0) return(w_unc)
    d = length(g_vec)
    w = w_init
    for (iter = 1; iter <= 10000; iter++) {
        max_diff = 0
        for (j = 1; j <= d; j++) {
            q_jj = q_mat[j, j] + reg
            r_j = g_vec[j] + quadcross(q_mat[j, .]', w) - q_mat[j, j] * w[j]
            neg_r = -r_j
            if (neg_r > lam) nw = (neg_r - lam) / q_jj
            else if (neg_r < -lam) nw = (neg_r + lam) / q_jj
            else nw = 0
            if (abs(nw - w[j]) > max_diff) max_diff = abs(nw - w[j])
            w[j] = nw
        }
        if (max_diff <= 1e-15 * (1 + max(abs(w)))) break
    }
    return(w)
}

real scalar eval_flci_hl(real colvector v0, real matrix t_mat, real matrix vcov, real scalar b_post,
                         real scalar m, real scalar alpha, real colvector w,
                         real colvector v_out, real scalar sd_out, real scalar bias_out)
{
    real scalar hl
    v_out = v0 + t_mat * w
    sd_out = sqrt(max((quadcross(v_out, vcov * v_out), 0)))
    bias_out = m * (sum(abs(w)) + b_post)
    hl = (sd_out <= 1e-15 ? bias_out : sd_out * folded_normal_quantile(bias_out / sd_out, alpha))
    return(hl)
}

struct FlciRes scalar compute_flci(struct HonestIn scalar es, real colvector l_vec, real scalar m, real scalar alpha)
{
    struct FlciRes scalar res
    real scalar n_pre, n_post, total, c_l, b_post, k, d, col, c_i, eig_tol, reg, lam_max
    real scalar n_lam, idx, best_idx, a_lam, b_lam, best_hl, gr_a, gr_b, phi_r, x1, x2, f1, f2
    real scalar lo_k, hi_k, f_lo, f_hi, mid, hl_star, center, sd_l, bias_l, hl_l, r_l, q_l, p1, p2, p_sum, qp, denom, kkt_v
    real colvector v0, g_vec, w_unc, lambdas, log_g, lin_g, hl_vals, warm, best_w, w_tmp, v_tmp, w_star
    real matrix t_mat, q_mat, eig_V, w_path
    real rowvector eig_L

    n_pre = es.n_pre
    n_post = es.n_post
    total = n_pre + n_post
    c_l = quadcross((1::n_post), l_vec)
    b_post = 0
    for (k = 1; k <= n_post; k++) {
        b_post = b_post + abs(quadcross((1::(n_post - k + 1)), l_vec[k..n_post]))
    }
    v0 = J(total, 1, 0)
    v0[n_pre] = c_l
    v0[(n_pre + 1)..total] = l_vec

    if (n_pre == 1) {
        res.std_error = sqrt(max((quadcross(v0, es.vcov * v0), 0)))
        res.worst_case_bias = m * b_post
        res.half_length = (res.std_error <= 1e-15 ? res.worst_case_bias :
                           res.std_error * folded_normal_quantile(res.worst_case_bias / res.std_error, alpha))
        res.center = quadcross(v0, es.beta)
        res.optimal_weights = v0
        res.ci.empty = 0; res.ci.lo_inf = 0; res.ci.hi_inf = 0
        res.ci.lower = res.center - res.half_length
        res.ci.upper = res.center + res.half_length
        return(res)
    }

    d = n_pre - 1
    t_mat = J(total, d, 0)
    for (col = 1; col <= d; col++) {
        t_mat[col, col] = 1
        t_mat[col + 1, col] = -2
        if (col + 2 <= n_pre) t_mat[col + 2, col] = 1
    }
    q_mat = t_mat' * es.vcov * t_mat
    q_mat = 0.5 * (q_mat + q_mat')
    g_vec = t_mat' * (es.vcov * v0)

    symeigensystem(q_mat, eig_V = ., eig_L = .)
    eig_tol = (max(eig_L) > 0 ? 1e-13 * max(eig_L) : 0)
    w_unc = J(d, 1, 0)
    if (max(eig_L) > 0) {
        for (c_i = 1; c_i <= d; c_i++) {
            if (eig_L[c_i] > eig_tol) {
                w_unc = w_unc + (-quadcross(eig_V[., c_i], g_vec) / eig_L[c_i]) * eig_V[., c_i]
            }
        }
    }

    reg = 1e-15 * max(diagonal(q_mat))
    lam_max = max(abs(g_vec))
    if (m == 0 | lam_max <= 1e-15) {
        best_w = w_unc
    } else {
        log_g = lam_max * (10 :^ (-6 :+ 6 * (0::31) :/ 31))
        lin_g = lam_max * ((1::31) :/ 32)
        lambdas = unique_sorted_vec((0 \ log_g \ lin_g \ lam_max))
        n_lam = length(lambdas)
        warm = J(d, 1, 0)
        hl_vals = J(n_lam, 1, 0)
        w_path = J(d, n_lam, 0)
        sd_l = 0; bias_l = 0; v_tmp = J(total, 1, 0)
        for (idx = n_lam; idx >= 1; idx--) {
            warm = solve_lasso_cd(q_mat, g_vec, reg, w_unc, lambdas[idx], warm)
            w_path[., idx] = warm
            hl_vals[idx] = eval_flci_hl(v0, t_mat, es.vcov, b_post, m, alpha, warm, v_tmp, sd_l, bias_l)
        }
        best_idx = 1
        for (idx = 2; idx <= n_lam; idx++) {
            if (hl_vals[idx] < hl_vals[best_idx]) best_idx = idx
        }
        a_lam = lambdas[max((best_idx - 1, 1))]
        b_lam = lambdas[min((best_idx + 1, n_lam))]
        best_w = w_path[., best_idx]
        best_hl = hl_vals[best_idx]

        // Golden-section search on [a_lam, b_lam]
        if (b_lam > a_lam) {
            phi_r = 0.5 * (sqrt(5) - 1)
            gr_a = a_lam; gr_b = b_lam
            x1 = gr_b - phi_r * (gr_b - gr_a)
            x2 = gr_a + phi_r * (gr_b - gr_a)
            w_tmp = solve_lasso_cd(q_mat, g_vec, reg, w_unc, x1, best_w)
            f1 = eval_flci_hl(v0, t_mat, es.vcov, b_post, m, alpha, w_tmp, v_tmp, sd_l, bias_l)
            if (f1 < best_hl) {
                best_hl = f1
                best_w = w_tmp
            }
            w_tmp = solve_lasso_cd(q_mat, g_vec, reg, w_unc, x2, best_w)
            f2 = eval_flci_hl(v0, t_mat, es.vcov, b_post, m, alpha, w_tmp, v_tmp, sd_l, bias_l)
            if (f2 < best_hl) {
                best_hl = f2
                best_w = w_tmp
            }
            for (idx = 1; idx <= 65; idx++) {
                if (gr_b - gr_a <= 1e-12 * max((lam_max, 1))) break
                if (f1 <= f2) {
                    gr_b = x2; x2 = x1; f2 = f1
                    x1 = gr_b - phi_r * (gr_b - gr_a)
                    w_tmp = solve_lasso_cd(q_mat, g_vec, reg, w_unc, x1, best_w)
                    f1 = eval_flci_hl(v0, t_mat, es.vcov, b_post, m, alpha, w_tmp, v_tmp, sd_l, bias_l)
                    if (f1 < best_hl) {
                        best_hl = f1
                        best_w = w_tmp
                    }
                } else {
                    gr_a = x1; x1 = x2; f1 = f2
                    x2 = gr_a + phi_r * (gr_b - gr_a)
                    w_tmp = solve_lasso_cd(q_mat, g_vec, reg, w_unc, x2, best_w)
                    f2 = eval_flci_hl(v0, t_mat, es.vcov, b_post, m, alpha, w_tmp, v_tmp, sd_l, bias_l)
                    if (f2 < best_hl) {
                        best_hl = f2
                        best_w = w_tmp
                    }
                }
            }
        }

        // Exact KKT first-order root polish
        lo_k = 0; hi_k = lam_max
        // Check endpoints
        w_tmp = solve_lasso_cd(q_mat, g_vec, reg, w_unc, lo_k, best_w)
        hl_l = eval_flci_hl(v0, t_mat, es.vcov, b_post, m, alpha, w_tmp, v_tmp, sd_l, bias_l)
        if (sd_l <= 1e-15) f_lo = lo_k
        else {
            r_l = bias_l / sd_l; q_l = hl_l / sd_l
            p1 = normalden(q_l - r_l); p2 = normalden(q_l + r_l); p_sum = p1 + p2
            if (p_sum <= 1e-300) f_lo = lo_k
            else {
                qp = (p1 - p2) / p_sum; denom = q_l - r_l * qp
                f_lo = (denom <= 1e-15 ? lo_k : lo_k - m * sd_l * qp / denom)
            }
        }

        w_tmp = solve_lasso_cd(q_mat, g_vec, reg, w_unc, hi_k, best_w)
        hl_l = eval_flci_hl(v0, t_mat, es.vcov, b_post, m, alpha, w_tmp, v_tmp, sd_l, bias_l)
        if (sd_l <= 1e-15) f_hi = hi_k
        else {
            r_l = bias_l / sd_l; q_l = hl_l / sd_l
            p1 = normalden(q_l - r_l); p2 = normalden(q_l + r_l); p_sum = p1 + p2
            if (p_sum <= 1e-300) f_hi = hi_k
            else {
                qp = (p1 - p2) / p_sum; denom = q_l - r_l * qp
                f_hi = (denom <= 1e-15 ? hi_k : hi_k - m * sd_l * qp / denom)
            }
        }

        if (!missing(f_lo) & !missing(f_hi) & f_lo < 0 & f_hi > 0) {
            for (idx = 1; idx <= 80; idx++) {
                if (hi_k - lo_k <= 1e-15 * max((lam_max, 1))) break
                mid = 0.5 * (lo_k + hi_k)
                if (mid == lo_k | mid == hi_k) break
                w_tmp = solve_lasso_cd(q_mat, g_vec, reg, w_unc, mid, best_w)
                hl_l = eval_flci_hl(v0, t_mat, es.vcov, b_post, m, alpha, w_tmp, v_tmp, sd_l, bias_l)
                if (sd_l <= 1e-15) kkt_v = mid
                else {
                    r_l = bias_l / sd_l; q_l = hl_l / sd_l
                    p1 = normalden(q_l - r_l); p2 = normalden(q_l + r_l); p_sum = p1 + p2
                    if (p_sum <= 1e-300) kkt_v = mid
                    else {
                        qp = (p1 - p2) / p_sum; denom = q_l - r_l * qp
                        kkt_v = (denom <= 1e-15 ? mid : mid - m * sd_l * qp / denom)
                    }
                }
                if (kkt_v < 0) lo_k = mid
                else hi_k = mid
            }
            w_star = solve_lasso_cd(q_mat, g_vec, reg, w_unc, 0.5 * (lo_k + hi_k), best_w)
            hl_star = eval_flci_hl(v0, t_mat, es.vcov, b_post, m, alpha, w_star, v_tmp, sd_l, bias_l)
            if (hl_star <= best_hl + 1e-14 * max((best_hl, 1))) {
                best_w = w_star
            }
        }
    }

    res.optimal_weights = J(total, 1, 0)
    res.std_error = 0; res.worst_case_bias = 0
    res.half_length = eval_flci_hl(v0, t_mat, es.vcov, b_post, m, alpha, best_w,
                                   res.optimal_weights, res.std_error, res.worst_case_bias)
    res.center = quadcross(res.optimal_weights, es.beta)
    res.ci.empty = 0; res.ci.lo_inf = 0; res.ci.hi_inf = 0
    res.ci.lower = res.center - res.half_length
    res.ci.upper = res.center + res.half_length
    return(res)
}

real matrix orthonormal_complement(real colvector l_vec)
{
    real scalar k, sgn, beta_h
    real colvector u
    real matrix h_mat
    k = length(l_vec)
    if (k <= 1) return(J(k, 0, 0))
    u = l_vec :/ sqrt(quadcross(l_vec, l_vec))
    sgn = (u[1] >= 0 ? 1 : -1)
    u[1] = u[1] + sgn
    beta_h = 2 / quadcross(u, u)
    h_mat = I(k) - beta_h * (u * u')
    return(h_mat[., 2..k])
}

real scalar truncnorm_cdf_safe(real scalar x, real scalar sd_val, real scalar lo_inf, real scalar lo,
                               real scalar hi_inf, real scalar hi)
{
    real scalar a, b, z, p_hi, p_lo, p_z, denom
    z = x / sd_val
    if (lo_inf == 0) {
        a = lo / sd_val
        if (z <= a) return(0)
    }
    if (hi_inf == 0) {
        b = hi / sd_val
        if (z >= b) return(1)
    }
    if (lo_inf == 0) {
        if (a > 0) {
            p_hi = (hi_inf == 0 ? normal(-b) : 0)
            p_lo = normal(-a)
            p_z = normal(-z)
            denom = p_lo - p_hi
            if (denom <= 0) return(0.5)
            return(min((1, max((0, (p_lo - p_z) / denom)))))
        }
    }
    if (hi_inf == 0) {
        if (b < 0) {
            p_hi = exp(lnnormal(b))
            p_lo = (lo_inf == 0 ? exp(lnnormal(a)) : 0)
            p_z = exp(lnnormal(z))
            denom = p_hi - p_lo
            if (denom <= 0) return(0.5)
            return(min((1, max((0, (p_z - p_lo) / denom)))))
        }
    }
    p_hi = (hi_inf == 0 ? normal(b) : 1)
    p_lo = (lo_inf == 0 ? normal(a) : 0)
    p_z = normal(z)
    denom = p_hi - p_lo
    if (denom <= 0) return(0.5)
    return(min((1, max((0, (p_z - p_lo) / denom)))))
}

real scalar arp_poly_accepts(real scalar theta_bar, real colvector a_beta_minus_d, real colvector a_post_l,
                             real matrix tilde_x, real matrix tilde_sigma, real colvector tilde_sd,
                             struct LpFeas scalar dual_feas, real scalar n_post, string scalar method,
                             real scalar alpha, real scalar kappa, real scalar has_lf, real scalar lf_cutoff)
{
    struct LpOut scalar res, r_lo, r_hi
    real colvector y_tilde, gamma, sig_gamma, c_proj, s_stat, b, obj_min, rhs_trunc, neg_m, pos_m
    real matrix a_trunc
    real scalar eta_hat, var_eta, sd_eta, lo_inf, lo, hi_inf, hi, eff_hi_inf, eff_hi, eff_alpha, cdf_val

    y_tilde = a_beta_minus_d - a_post_l * theta_bar
    res = std_lp_solve_from_basis(dual_feas, -y_tilde)
    if (res.status == 2) return(1)
    if (res.status == 3) return(0)
    if (res.status != 0) return(1)

    eta_hat = -res.fun
    gamma = res.x
    if (method == "hybrid" & has_lf & eta_hat > lf_cutoff) return(0)

    sig_gamma = tilde_sigma * gamma
    var_eta = quadcross(gamma, sig_gamma)
    if (var_eta <= 1e-24) return(eta_hat <= 1e-10)

    sd_eta = sqrt(var_eta)
    c_proj = sig_gamma :/ var_eta
    s_stat = y_tilde - c_proj * eta_hat

    lo_inf = -1; lo = .
    hi_inf = 1; hi = .
    if (n_post == 1) {
        b = c_proj - tilde_sd
        neg_m = selectindex(b :< -1e-10)
        pos_m = selectindex(b :> 1e-10)
        if (length(neg_m) > 0) {
            lo_inf = 0; lo = max(-s_stat[neg_m] :/ b[neg_m])
        }
        if (length(pos_m) > 0) {
            hi_inf = 0; hi = min(-s_stat[pos_m] :/ b[pos_m])
        }
    } else {
        a_trunc = (c_proj - tilde_sd, -tilde_x)
        rhs_trunc = -s_stat
        obj_min = J(n_post, 1, 0); obj_min[1] = 1
        r_lo = primal_ineq_lp_min(obj_min, a_trunc, rhs_trunc, 1)
        if (r_lo.status == 0) {
            lo_inf = 0
            lo = r_lo.fun
        } else if (r_lo.status == 3) {
            lo_inf = -1
            lo = .
        } else {
            lo_inf = 0
            lo = eta_hat
        }

        r_hi = primal_ineq_lp_min(-obj_min, a_trunc, rhs_trunc, 1)
        if (r_hi.status == 0) {
            hi_inf = 0
            hi = -r_hi.fun
        } else if (r_hi.status == 3) {
            hi_inf = 1
            hi = .
        } else {
            hi_inf = 0
            hi = eta_hat
        }
    }

    if (lo_inf == 0) {
        if (lo > eta_hat & lo - eta_hat <= 1e-8 * max((sd_eta, 1))) lo = eta_hat
    }
    if (hi_inf == 0) {
        if (hi < eta_hat & eta_hat - hi <= 1e-8 * max((sd_eta, 1))) hi = eta_hat
    }

    if (method == "hybrid") {
        if (has_lf) {
            if (hi_inf == 0) {
                eff_hi_inf = 0; eff_hi = min((hi, lf_cutoff))
            } else {
                eff_hi_inf = 0; eff_hi = lf_cutoff
            }
        } else {
            eff_hi_inf = hi_inf; eff_hi = hi
        }
        eff_alpha = (alpha - kappa) / (1 - kappa)
    } else {
        eff_hi_inf = hi_inf; eff_hi = hi
        eff_alpha = alpha
    }

    if (lo_inf == 0 & eff_hi_inf == 0) {
        if (lo >= eff_hi - 1e-12 * sd_eta) return(1)
    }
    cdf_val = truncnorm_cdf_safe(eta_hat, sd_eta, lo_inf, lo, eff_hi_inf, eff_hi)
    return((1 - cdf_val) > eff_alpha)
}

struct IntervalOut scalar compute_arp_ci(struct HonestIn scalar es, real colvector l_vec, string scalar kind,
    real scalar param, string scalar method, real scalar alpha, real scalar kappa, real scalar mc_draws,
    real scalar seed, real scalar grid_points)
{
    struct PolyPair colvector polys
    struct IntervalOut scalar out, id_set
    struct LpFeas scalar dual_feas
    struct LpOut scalar r_mc
    real scalar n_pre, n_post, orig_est, orig_se, union_lo, union_hi, any_non_empty
    real scalar k, m_a, has_lf, lf_cutoff, idx, n_ok, lo_s, hi_s, max_exp, lo_unb, hi_unb
    real scalar n_grid, n_dedup, i, i_lo, i_hi, btol, lo_val, hi_val, rej, ac, mid, iter
    real colvector l_scaled, a_beta_minus_d, a_post_l, tilde_sd, dual_rhs, etas_buf, pts, dedup, flags
    real colvector d_vec, ok_sd
    real matrix v_post, b_perp, eig_V, sigma_sqrt, a_mat, a_post, tilde_x, tilde_sigma, dual_eq
    real matrix a_sqrt, g_draws, z_draws
    real rowvector eig_L

    n_pre = es.n_pre; n_post = es.n_post
    orig_est = quadcross(l_vec, es.beta[(n_pre + 1)..(n_pre + n_post)])
    v_post = es.vcov[(n_pre + 1)..(n_pre + n_post), (n_pre + 1)..(n_pre + n_post)]
    orig_se = max((sqrt(max((quadcross(l_vec, v_post * l_vec), 0))), 1e-6))
    l_scaled = l_vec :/ quadcross(l_vec, l_vec)
    b_perp = orthonormal_complement(l_vec)

    symeigensystem(es.vcov, eig_V = ., eig_L = .)
    sigma_sqrt = eig_V :* sqrt(colmax((eig_L \ J(1, length(eig_L), 0))))

    polys = build_polyhedra(n_pre, n_post, kind, param)
    rseed(seed)
    union_lo = .; union_hi = .; any_non_empty = 0

    for (k = 1; k <= length(polys); k++) {
        a_mat = polys[k].A
        d_vec = polys[k].d
        id_set = id_set_single_poly(es.beta, n_pre, n_post, l_vec, a_mat, d_vec)
        m_a = rows(a_mat)
        a_beta_minus_d = a_mat * es.beta - d_vec
        a_post = a_mat[., (n_pre + 1)..(n_pre + n_post)]
        a_post_l = a_post * l_scaled
        tilde_x = (n_post > 1 ? a_post * b_perp : J(m_a, 0, 0))
        tilde_sigma = a_mat * es.vcov * a_mat'
        tilde_sd = sqrt(rowmax((diagonal(tilde_sigma), J(m_a, 1, 0))))
        dual_eq = (tilde_sd' \ tilde_x')
        dual_rhs = J(n_post, 1, 0); dual_rhs[1] = 1
        dual_feas = std_lp_build_feasible_basis(dual_eq, dual_rhs, 1e-9)

        has_lf = 0; lf_cutoff = .
        if (method == "hybrid") {
            a_sqrt = a_mat * sigma_sqrt
            g_draws = invnormal(runiform(mc_draws, length(es.beta)))
            z_draws = g_draws * a_sqrt'
            etas_buf = J(mc_draws, 1, 0)
            n_ok = 0
            if (n_post == 1) {
                ok_sd = selectindex(tilde_sd :> 1e-12)
                if (length(ok_sd) > 0) {
                    etas_buf = rowmax(z_draws[., ok_sd] :/ tilde_sd[ok_sd]')
                    n_ok = mc_draws
                }
            } else {
                for (idx = 1; idx <= mc_draws; idx++) {
                    r_mc = std_lp_solve_from_basis(dual_feas, -z_draws[idx, .]')
                    if (r_mc.status == 0) {
                        n_ok = n_ok + 1
                        etas_buf[n_ok] = -r_mc.fun
                    }
                }
            }
            if (n_ok > 0) {
                has_lf = 1
                lf_cutoff = quantile_type7(etas_buf[1..n_ok], 1 - kappa)
            }
        }

        if (!id_set.empty) {
            if (id_set.lo_inf == -1 | id_set.hi_inf == 1) {
                out.empty = 0; out.lo_inf = id_set.lo_inf; out.hi_inf = id_set.hi_inf
                out.lower = id_set.lower; out.upper = id_set.upper
                return(out)
            }
            lo_s = id_set.lower - 10 * orig_se
            hi_s = id_set.upper + 10 * orig_se
        } else {
            lo_s = orig_est - 15 * orig_se
            hi_s = orig_est + 15 * orig_se
        }

        max_exp = 1000 * orig_se
        lo_unb = 0; hi_unb = 0
        while (arp_poly_accepts(lo_s, a_beta_minus_d, a_post_l, tilde_x, tilde_sigma, tilde_sd,
                                dual_feas, n_post, method, alpha, kappa, has_lf, lf_cutoff)) {
            lo_s = lo_s - max((hi_s - lo_s, orig_se))
            if (orig_est - lo_s > max_exp) {
                lo_unb = 1
                break
            }
        }
        while (arp_poly_accepts(hi_s, a_beta_minus_d, a_post_l, tilde_x, tilde_sigma, tilde_sd,
                                dual_feas, n_post, method, alpha, kappa, has_lf, lf_cutoff)) {
            hi_s = hi_s + max((hi_s - lo_s, orig_se))
            if (hi_s - orig_est > max_exp) {
                hi_unb = 1
                break
            }
        }

        n_grid = max((grid_points, 25)) + 1
        pts = J(n_grid, 1, 0)
        for (i = 1; i <= n_grid; i++) pts[i] = lo_s + (hi_s - lo_s) * (i - 1) / (n_grid - 1)
        pts = (pts \ orig_est)
        if (!id_set.empty) {
            pts = (pts \ id_set.lower \ id_set.upper \ 0.5 * (id_set.lower + id_set.upper))
        }
        pts = sort(pts, 1)
        dedup = J(length(pts), 1, 0)
        n_dedup = 0
        for (i = 1; i <= length(pts); i++) {
            if (n_dedup == 0) {
                n_dedup = 1; dedup[1] = pts[i]
            } else if (abs(pts[i] - dedup[n_dedup]) > 1e-12 * orig_se) {
                n_dedup = n_dedup + 1; dedup[n_dedup] = pts[i]
            }
        }
        dedup = dedup[1..n_dedup]
        flags = J(n_dedup, 1, 0)
        for (i = 1; i <= n_dedup; i++) {
            flags[i] = arp_poly_accepts(dedup[i], a_beta_minus_d, a_post_l, tilde_x, tilde_sigma, tilde_sd,
                                        dual_feas, n_post, method, alpha, kappa, has_lf, lf_cutoff)
        }
        if (!any(flags)) continue

        i_lo = 0; i_hi = 0
        for (i = 1; i <= n_dedup; i++) {
            if (flags[i]) {
                if (i_lo == 0) i_lo = i
                i_hi = i
            }
        }
        btol = 1e-11 * orig_se

        if (lo_unb) {
            lo_val = .
        } else if (i_lo == 1) {
            lo_val = dedup[1]
        } else {
            rej = dedup[i_lo - 1]; ac = dedup[i_lo]
            for (iter = 1; iter <= 75; iter++) {
                if (abs(ac - rej) <= btol) break
                mid = 0.5 * (rej + ac)
                if (arp_poly_accepts(mid, a_beta_minus_d, a_post_l, tilde_x, tilde_sigma, tilde_sd,
                                     dual_feas, n_post, method, alpha, kappa, has_lf, lf_cutoff)) {
                    ac = mid
                } else {
                    rej = mid
                }
            }
            lo_val = ac
        }

        if (hi_unb) {
            hi_val = .
        } else if (i_hi >= n_dedup) {
            hi_val = dedup[i_hi]
        } else {
            ac = dedup[i_hi]; rej = dedup[i_hi + 1]
            for (iter = 1; iter <= 75; iter++) {
                if (abs(rej - ac) <= btol) break
                mid = 0.5 * (ac + rej)
                if (arp_poly_accepts(mid, a_beta_minus_d, a_post_l, tilde_x, tilde_sigma, tilde_sd,
                                     dual_feas, n_post, method, alpha, kappa, has_lf, lf_cutoff)) {
                    ac = mid
                } else {
                    rej = mid
                }
            }
            hi_val = ac
        }

        if (!any_non_empty) {
            any_non_empty = 1
            out.lo_inf = (lo_unb ? -1 : 0); out.lower = lo_val
            out.hi_inf = (hi_unb ? 1 : 0); out.upper = hi_val
        } else {
            if (lo_unb | out.lo_inf == -1) {
                out.lo_inf = -1; out.lower = .
            } else {
                out.lower = min((out.lower, lo_val))
            }
            if (hi_unb | out.hi_inf == 1) {
                out.hi_inf = 1; out.upper = .
            } else {
                out.upper = max((out.upper, hi_val))
            }
        }
    }

    if (!any_non_empty) {
        out.empty = 1; return(out)
    }
    out.empty = 0
    return(out)
}

real scalar iv_contains_zero(struct IntervalOut scalar iv)
{
    real scalar ok_lo, ok_hi
    if (iv.empty) return(0)
    ok_lo = (iv.lo_inf == -1 ? 1 : iv.lower <= 0)
    ok_hi = (iv.hi_inf == 1 ? 1 : iv.upper >= 0)
    return(ok_lo & ok_hi)
}

real scalar find_breakdown_id(struct HonestIn scalar es, real colvector l_vec, string scalar kind)
{
    real scalar lo, hi, found, iter, mid
    if (iv_contains_zero(compute_identified_set(es, l_vec, kind, 0))) return(0)
    lo = 0; hi = 0.05; found = 0
    while (hi <= 1e6) {
        if (iv_contains_zero(compute_identified_set(es, l_vec, kind, hi))) {
            found = 1
            break
        }
        lo = hi; hi = hi * 2
    }
    if (!found) return(.)
    for (iter = 1; iter <= 64; iter++) {
        if (hi - lo <= 1e-11 * (1 + hi)) break
        mid = 0.5 * (lo + hi)
        if (iv_contains_zero(compute_identified_set(es, l_vec, kind, mid))) hi = mid
        else lo = mid
    }
    return(0.5 * (lo + hi))
}

real scalar find_breakdown_flci(struct HonestIn scalar es, real colvector l_vec, real scalar alpha)
{
    real scalar lo, hi, found, iter, mid
    struct FlciRes scalar fr
    fr = compute_flci(es, l_vec, 0, alpha)
    if (iv_contains_zero(fr.ci)) return(0)
    lo = 0; hi = 0.05; found = 0
    while (hi <= 1e6) {
        fr = compute_flci(es, l_vec, hi, alpha)
        if (iv_contains_zero(fr.ci)) {
            found = 1
            break
        }
        lo = hi; hi = hi * 2
    }
    if (!found) return(.)
    for (iter = 1; iter <= 64; iter++) {
        if (hi - lo <= 1e-11 * (1 + hi)) break
        mid = 0.5 * (lo + hi)
        fr = compute_flci(es, l_vec, mid, alpha)
        if (iv_contains_zero(fr.ci)) hi = mid
        else lo = mid
    }
    return(0.5 * (lo + hi))
}

struct HonestPt {
    real scalar param
    struct IntervalOut scalar identified_set
    struct IntervalOut scalar confidence_interval
    real scalar has_flci
    struct FlciRes scalar flci
}

struct HonestResult {
    real scalar n_pre
    real scalar n_post
    real colvector event_times
    real colvector beta
    real scalar orig_est
    real scalar orig_se
    real colvector orig_ci
    struct HonestPt colvector sd_pts
    real scalar sd_bd_id
    real scalar sd_bd_ci
    struct HonestPt colvector rm_pts
    real scalar rm_bd_id
    real scalar include_cond
    real colvector cond_mbars
    struct IntervalOut colvector cond_cis
    string scalar source
}

struct HonestResult scalar run_honest_suite(struct HonestIn scalar es, real scalar alpha, real scalar mc_draws,
    real scalar grid_points, real scalar seed, real scalar include_conditional, string scalar source)
{
    struct HonestResult scalar hr
    real colvector l_vec, sd_grid, rm_grid
    real scalar z_crit, i

    hr.n_pre = es.n_pre
    hr.n_post = es.n_post
    hr.event_times = es.event_times
    hr.beta = es.beta
    hr.source = source

    l_vec = J(es.n_post, 1, 0); l_vec[1] = 1
    hr.orig_est = quadcross(l_vec, es.beta[(es.n_pre + 1)..(es.n_pre + es.n_post)])
    hr.orig_se = sqrt(max((quadcross(l_vec, es.vcov[(es.n_pre + 1)..(es.n_pre + es.n_post), (es.n_pre + 1)..(es.n_pre + es.n_post)] * l_vec), 0)))
    z_crit = invnormal(1 - 0.5 * alpha)
    hr.orig_ci = (hr.orig_est - z_crit * hr.orig_se \ hr.orig_est + z_crit * hr.orig_se)

    sd_grid = (0 \ 0.02 \ 0.05 \ 0.10 \ 0.20)
    hr.sd_pts = HonestPt(length(sd_grid), 1)
    for (i = 1; i <= length(sd_grid); i++) {
        hr.sd_pts[i].param = sd_grid[i]
        hr.sd_pts[i].identified_set = compute_identified_set(es, l_vec, "sd", sd_grid[i])
        hr.sd_pts[i].flci = compute_flci(es, l_vec, sd_grid[i], alpha)
        hr.sd_pts[i].confidence_interval = hr.sd_pts[i].flci.ci
        hr.sd_pts[i].has_flci = 1
    }
    hr.sd_bd_id = find_breakdown_id(es, l_vec, "sd")
    hr.sd_bd_ci = find_breakdown_flci(es, l_vec, alpha)

    rm_grid = (0 \ 0.5 \ 1.0 \ 1.5 \ 2.0)
    hr.rm_pts = HonestPt(length(rm_grid), 1)
    for (i = 1; i <= length(rm_grid); i++) {
        hr.rm_pts[i].param = rm_grid[i]
        hr.rm_pts[i].identified_set = compute_identified_set(es, l_vec, "rm", rm_grid[i])
        hr.rm_pts[i].confidence_interval = compute_arp_ci(es, l_vec, "rm", rm_grid[i], "hybrid",
                                                          alpha, alpha / 10, mc_draws, seed, grid_points)
        hr.rm_pts[i].has_flci = 0
    }
    hr.rm_bd_id = find_breakdown_id(es, l_vec, "rm")

    hr.include_cond = include_conditional
    if (include_conditional) {
        hr.cond_mbars = (0.5 \ 1.0)
        hr.cond_cis = IntervalOut(2, 1)
        for (i = 1; i <= 2; i++) {
            hr.cond_cis[i] = compute_arp_ci(es, l_vec, "rm", hr.cond_mbars[i], "conditional",
                                            alpha, alpha / 10, mc_draws, seed, grid_points)
        }
    } else {
        hr.cond_mbars = J(0, 1, 0)
        hr.cond_cis = IntervalOut(0, 1)
    }
    return(hr)
}

// ----------------------------------------------------------------------------
// 6. JSON Serialization for Full Dataset Metrics
// ----------------------------------------------------------------------------

struct DatasetMetrics {
    string scalar input_path
    struct PanelData scalar panel
    real scalar load_ms
    real scalar runs
    real colvector runs_ms
    real scalar median_ms
    real scalar sa_median_ms
    real scalar dcdh_median_ms
    real scalar hd_median_ms
    struct SaResult scalar sa
    struct DcdhResult scalar dcdh
    struct HonestResult scalar hd
}

void jw_write_infer_stat(struct JsonWriter scalar jw, string scalar key, struct InferStat scalar s, real scalar trailing)
{
    string scalar comma
    comma = trailing ? "," : ""
    if (!s.valid) {
        jw_line(jw, j_escape(key) + ": null" + comma)
        return
    }
    jw_line(jw, j_escape(key) + ": {")
    jw.indent = jw.indent + 1
    jw_line(jw, `""estimate": "' + j_num(s.estimate) + ",")
    jw_line(jw, `""std_error": "' + j_num(s.std_error) + ",")
    jw_line(jw, `""t_stat": "' + j_num(s.t_stat) + ",")
    jw_line(jw, `""p_value": "' + j_num(s.p_value) + ",")
    jw_line(jw, `""ci_lower": "' + j_num(s.ci_lower) + ",")
    jw_line(jw, `""ci_upper": "' + j_num(s.ci_upper))
    jw.indent = jw.indent - 1
    jw_line(jw, "}" + comma)
}

void jw_write_sa_variant(struct JsonWriter scalar jw, string scalar key, struct SaVariant scalar v, real scalar trailing)
{
    real scalar i, n
    string scalar comma
    comma = trailing ? "," : ""
    jw_line(jw, j_escape(key) + ": {")
    jw.indent = jw.indent + 1
    jw_line(jw, `""applicable": "' + j_bool(v.applicable) + ",")
    jw_line(jw, `""ref_periods": ["' + j_int(v.ref_period) + "],")
    jw_write_infer_stat(jw, "att_overall", v.att_overall, 1)
    jw_write_infer_stat(jw, "att_equal_horizon", v.att_equal_horizon, 1)

    n = length(v.event_study)
    jw_line(jw, `""event_study": ["')
    jw.indent = jw.indent + 1
    for (i = 1; i <= n; i++) {
        jw_line(jw, "{")
        jw.indent = jw.indent + 1
        jw_line(jw, `""estimate": "' + j_num(v.event_study[i].st.estimate) + ",")
        jw_line(jw, `""std_error": "' + j_num(v.event_study[i].st.std_error) + ",")
        jw_line(jw, `""t_stat": "' + j_num(v.event_study[i].st.t_stat) + ",")
        jw_line(jw, `""p_value": "' + j_num(v.event_study[i].st.p_value) + ",")
        jw_line(jw, `""ci_lower": "' + j_num(v.event_study[i].st.ci_lower) + ",")
        jw_line(jw, `""ci_upper": "' + j_num(v.event_study[i].st.ci_upper) + ",")
        jw_line(jw, `""event_time": "' + j_int(v.event_study[i].event_time) + ",")
        jw_line(jw, `""n_cohorts": "' + j_int(v.event_study[i].n_cohorts) + ",")
        jw_line(jw, `""total_weight": "' + j_num(v.event_study[i].total_weight))
        jw.indent = jw.indent - 1
        jw_line(jw, i < n ? "}," : "}")
    }
    jw.indent = jw.indent - 1
    jw_line(jw, "],")

    jw_write_mat(jw, "vcov", v.vcov, 1)

    jw_line(jw, `""diagnostics": {"')
    jw.indent = jw.indent + 1
    jw_line(jw, `""n_obs": "' + j_int(v.n_obs) + ",")
    jw_line(jw, `""n_units": "' + j_int(v.n_units) + ",")
    jw_line(jw, `""n_periods": "' + j_int(v.n_periods) + ",")
    jw_line(jw, `""n_clusters": "' + j_int(v.n_clusters) + ",")
    jw_line(jw, `""n_always_treated_dropped": "' + j_int(v.n_always_treated_dropped) + ",")
    jw_line(jw, `""n_post_control_obs_dropped": "' + j_int(v.n_post_control_obs_dropped) + ",")
    jw_line(jw, `""control_cohort_used": "' + (v.has_ctrl_cohort ? j_int(v.control_cohort_used) : "null") + ",")
    jw_line(jw, `""n_fe_components": "' + j_int(v.n_fe_components) + ",")
    jw_line(jw, `""absorbed_fe_dof": "' + j_int(v.absorbed_fe_dof) + ",")
    jw_line(jw, `""non_nested_fe_dof": "' + j_int(v.non_nested_fe_dof) + ",")
    jw_line(jw, `""design_rank": "' + j_int(v.design_rank) + ",")
    jw_line(jw, `""dof_scale_factor": "' + j_num(v.dof_scale_factor) + ",")
    jw_line(jw, `""n_dropped_cells": "' + j_int(v.n_dropped_cells))
    jw.indent = jw.indent - 1
    jw_line(jw, v.include_cells ? "}," : "}")

    if (v.include_cells) {
        n = length(v.cohort_cells)
        jw_line(jw, `""cohort_cells": ["')
        jw.indent = jw.indent + 1
        for (i = 1; i <= n; i++) {
            jw_line(jw, "{")
            jw.indent = jw.indent + 1
            jw_line(jw, `""cohort": "' + j_int(v.cohort_cells[i].cohort) + ",")
            jw_line(jw, `""event_time": "' + j_int(v.cohort_cells[i].event_time) + ",")
            jw_line(jw, `""estimate": "' + j_num(v.cohort_cells[i].estimate) + ",")
            jw_line(jw, `""std_error": "' + j_num(v.cohort_cells[i].std_error) + ",")
            jw_line(jw, `""cohort_share": "' + j_num(v.cohort_cells[i].cohort_share) + ",")
            jw_line(jw, `""cell_weight": "' + j_num(v.cohort_cells[i].cell_weight) + ",")
            jw_line(jw, `""n_obs": "' + j_int(v.cohort_cells[i].n_obs))
            jw.indent = jw.indent - 1
            jw_line(jw, i < n ? "}," : "}")
        }
        jw.indent = jw.indent - 1
        jw_line(jw, "]")
    }
    jw.indent = jw.indent - 1
    jw_line(jw, "}" + comma)
}

void jw_write_dcdh_static(struct JsonWriter scalar jw, string scalar key, struct DcdhStaticOut scalar s, real scalar trailing)
{
    string scalar comma
    comma = trailing ? "," : ""
    if (!s.valid) {
        jw_line(jw, j_escape(key) + ": null" + comma)
        return
    }
    jw_line(jw, j_escape(key) + ": {")
    jw.indent = jw.indent + 1
    jw_line(jw, `""estimate": "' + j_num(s.estimate) + ",")
    jw_line(jw, `""se_analytical": "' + j_num(s.se_analytical) + ",")
    jw_line(jw, `""se_bootstrap": "' + (s.has_boot ? j_num(s.se_bootstrap) : "null") + ",")
    jw_line(jw, `""joiners_estimate": "' + (s.has_j ? j_num(s.joiners_estimate) : "null") + ",")
    jw_line(jw, `""leavers_estimate": "' + (s.has_l ? j_num(s.leavers_estimate) : "null") + ",")
    jw_line(jw, `""ci_lower": "' + j_num(s.ci_lower) + ",")
    jw_line(jw, `""ci_upper": "' + j_num(s.ci_upper) + ",")
    jw_line(jw, `""p_value": "' + j_num(s.p_value) + ",")
    jw_line(jw, `""bootstrap_percentile_ci": "' + (s.has_boot ? j_vec(s.boot_pct_ci) : "null") + ",")
    jw_line(jw, `""total_switcher_weight": "' + j_num(s.total_switcher_weight) + ",")
    jw_line(jw, `""joiner_weight": "' + j_num(s.joiner_weight) + ",")
    jw_line(jw, `""leaver_weight": "' + j_num(s.leaver_weight) + ",")
    jw_line(jw, `""n_switchers": "' + j_int(s.n_switchers) + ",")
    jw_line(jw, `""n_stayers": "' + j_int(s.n_stayers) + ",")
    jw_line(jw, `""n_valid_bootstrap_draws": "' + j_int(s.n_valid_boot))
    jw.indent = jw.indent - 1
    jw_line(jw, "}" + comma)
}

void jw_write_dcdh_hor_arr(struct JsonWriter scalar jw, string scalar key, struct DcdhHorOut colvector arr, real scalar trailing)
{
    real scalar i, n
    string scalar comma
    comma = trailing ? "," : ""
    n = length(arr)
    jw_line(jw, j_escape(key) + ": [")
    jw.indent = jw.indent + 1
    for (i = 1; i <= n; i++) {
        jw_line(jw, "{")
        jw.indent = jw.indent + 1
        jw_line(jw, `""horizon": "' + j_int(arr[i].horizon) + ",")
        jw_line(jw, `""event_time": "' + j_int(arr[i].event_time) + ",")
        jw_line(jw, `""is_placebo": "' + j_bool(arr[i].is_placebo) + ",")
        jw_line(jw, `""estimate": "' + j_num(arr[i].estimate) + ",")
        jw_line(jw, `""normalized_estimate": "' + (arr[i].has_norm ? j_num(arr[i].normalized_estimate) : "null") + ",")
        jw_line(jw, `""mean_instantaneous_dose": "' + j_num(arr[i].mean_instantaneous_dose) + ",")
        jw_line(jw, `""mean_cumulative_dose": "' + j_num(arr[i].mean_cumulative_dose) + ",")
        jw_line(jw, `""se_analytical": "' + j_num(arr[i].se_analytical) + ",")
        jw_line(jw, `""se_bootstrap": "' + (arr[i].has_boot ? j_num(arr[i].se_bootstrap) : "null") + ",")
        jw_line(jw, `""ci_lower": "' + j_num(arr[i].ci_lower) + ",")
        jw_line(jw, `""ci_upper": "' + j_num(arr[i].ci_upper) + ",")
        jw_line(jw, `""p_value": "' + j_num(arr[i].p_value) + ",")
        jw_line(jw, `""bootstrap_percentile_ci": "' + (arr[i].has_boot ? j_vec(arr[i].boot_pct_ci) : "null") + ",")
        jw_line(jw, `""n_switchers": "' + j_int(arr[i].n_switchers) + ",")
        jw_line(jw, `""n_joiners": "' + j_int(arr[i].n_joiners) + ",")
        jw_line(jw, `""n_leavers": "' + j_int(arr[i].n_leavers) + ",")
        jw_line(jw, `""total_switcher_weight": "' + j_num(arr[i].total_switcher_weight) + ",")
        jw_line(jw, `""n_valid_bootstrap_draws": "' + j_int(arr[i].n_valid_boot))
        jw.indent = jw.indent - 1
        jw_line(jw, i < n ? "}," : "}")
    }
    jw.indent = jw.indent - 1
    jw_line(jw, "]" + comma)
}

void jw_write_interval(struct JsonWriter scalar jw, string scalar key, struct IntervalOut scalar iv, real scalar trailing)
{
    string scalar comma
    comma = trailing ? "," : ""
    if (iv.empty) {
        jw_line(jw, j_escape(key) + `": {"empty": true}"' + comma)
        return
    }
    jw_line(jw, j_escape(key) + `": {"empty": false, "lower": "' +
            (iv.lo_inf == -1 ? "null" : j_num(iv.lower)) + `", "upper": "' +
            (iv.hi_inf == 1 ? "null" : j_num(iv.upper)) + "}" + comma)
}

void jw_write_honest_pts(struct JsonWriter scalar jw, struct HonestPt colvector pts, real scalar trailing)
{
    real scalar i, n
    string scalar comma
    comma = trailing ? "," : ""
    n = length(pts)
    jw_line(jw, `""points": ["')
    jw.indent = jw.indent + 1
    for (i = 1; i <= n; i++) {
        jw_line(jw, "{")
        jw.indent = jw.indent + 1
        jw_line(jw, `""param": "' + j_num(pts[i].param) + ",")
        jw_write_interval(jw, "identified_set", pts[i].identified_set, 1)
        jw_write_interval(jw, "confidence_interval", pts[i].confidence_interval, 1)
        if (pts[i].has_flci) {
            jw_line(jw, `""flci_details": {"')
            jw.indent = jw.indent + 1
            jw_line(jw, `""center": "' + j_num(pts[i].flci.center) + ",")
            jw_line(jw, `""half_length": "' + j_num(pts[i].flci.half_length) + ",")
            jw_line(jw, `""std_error": "' + j_num(pts[i].flci.std_error) + ",")
            jw_line(jw, `""worst_case_bias": "' + j_num(pts[i].flci.worst_case_bias) + ",")
            jw_line(jw, `""optimal_weights": "' + j_vec(pts[i].flci.optimal_weights))
            jw.indent = jw.indent - 1
            jw_line(jw, "}")
        } else {
            jw_line(jw, `""flci_details": null"')
        }
        jw.indent = jw.indent - 1
        jw_line(jw, i < n ? "}," : "}")
    }
    jw.indent = jw.indent - 1
    jw_line(jw, "]" + comma)
}

void jw_write_dataset(struct JsonWriter scalar jw, string scalar key, struct DatasetMetrics scalar dm, real scalar trailing)
{
    string scalar comma
    real scalar i
    comma = trailing ? "," : ""
    jw_line(jw, j_escape(key) + ": {")
    jw.indent = jw.indent + 1
    jw_line(jw, `""input": "' + j_escape(dm.input_path) + ",")
    jw_line(jw, `""panel": {"')
    jw.indent = jw.indent + 1
    jw_line(jw, `""n_obs": "' + j_int(dm.panel.n_obs) + ",")
    jw_line(jw, `""n_units": "' + j_int(dm.panel.n_units) + ",")
    jw_line(jw, `""n_periods": "' + j_int(dm.panel.n_periods) + ",")
    jw_line(jw, `""n_clusters": "' + j_int(dm.panel.n_clusters) + ",")
    jw_line(jw, `""is_balanced": "' + j_bool(dm.panel.is_balanced) + ",")
    jw_line(jw, `""is_unweighted": "' + j_bool(dm.panel.is_unweighted))
    jw.indent = jw.indent - 1
    jw_line(jw, "},")
    jw_line(jw, `""load_ms": "' + j_num(dm.load_ms) + ",")
    jw_line(jw, `""runs": "' + j_int(dm.runs) + ",")
    jw_line(jw, `""runs_ms": "' + j_vec(dm.runs_ms) + ",")
    jw_line(jw, `""median_ms": "' + j_num(dm.median_ms) + ",")
    jw_line(jw, `""component_median_ms": {"')
    jw.indent = jw.indent + 1
    jw_line(jw, `""sun_abraham": "' + j_num(dm.sa_median_ms) + ",")
    jw_line(jw, `""dcdh": "' + j_num(dm.dcdh_median_ms) + ",")
    jw_line(jw, `""honest_did": "' + j_num(dm.hd_median_ms))
    jw.indent = jw.indent - 1
    jw_line(jw, "},")

    // sun_abraham
    jw_line(jw, `""sun_abraham": {"')
    jw.indent = jw.indent + 1
    jw_line(jw, `""applicable": "' + j_bool(dm.sa.applicable) + ",")
    jw_write_sa_variant(jw, "plug_in_nested", dm.sa.plug_in_nested, 1)
    jw_write_sa_variant(jw, "plug_in_full", dm.sa.plug_in_full, 1)
    jw_write_sa_variant(jw, "full_if_nested", dm.sa.full_if_nested, 1)
    jw_write_sa_variant(jw, "plug_in_asymptotic", dm.sa.plug_in_asymptotic, 0)
    jw.indent = jw.indent - 1
    jw_line(jw, "},")

    // dcdh
    jw_line(jw, `""dcdh": {"')
    jw.indent = jw.indent + 1
    jw_line(jw, `""applicable": "' + j_bool(dm.dcdh.applicable) + ",")
    jw_write_dcdh_static(jw, "did_m", dm.dcdh.did_m, 1)
    jw_write_dcdh_static(jw, "did_m_placebo", dm.dcdh.did_m_placebo, 1)
    jw_write_dcdh_hor_arr(jw, "placebos", dm.dcdh.placebos, 1)
    jw_write_dcdh_hor_arr(jw, "dynamic", dm.dcdh.dynamic, 1)
    if (dm.dcdh.has_wald) {
        jw_line(jw, `""joint_placebo_test_analytical": {"statistic": "' + j_num(dm.dcdh.wald_stat) +
                `", "df": "' + j_int(dm.dcdh.wald_df) + `", "p_value": "' + j_num(dm.dcdh.wald_p) + "},")
    } else {
        jw_line(jw, `""joint_placebo_test_analytical": null,"')
    }
    jw_write_mat(jw, "vcov_analytical", dm.dcdh.vcov_analytical, 1)
    if (dm.dcdh.has_vcov_boot) {
        jw_write_mat(jw, "vcov_bootstrap", dm.dcdh.vcov_bootstrap, 1)
    } else {
        jw_line(jw, `""vcov_bootstrap": null,"')
    }
    jw_line(jw, `""diagnostics": {"')
    jw.indent = jw.indent + 1
    jw_line(jw, `""n_obs": "' + j_int(dm.dcdh.n_obs) + ",")
    jw_line(jw, `""n_units": "' + j_int(dm.dcdh.n_units) + ",")
    jw_line(jw, `""n_periods": "' + j_int(dm.dcdh.n_periods) + ",")
    jw_line(jw, `""n_clusters": "' + j_int(dm.dcdh.n_clusters) + ",")
    jw_line(jw, `""n_treatment_levels": "' + j_int(dm.dcdh.n_levels) + ",")
    jw_line(jw, `""n_never_switchers": "' + j_int(dm.dcdh.n_never) + ",")
    jw_line(jw, `""n_first_switch_joiners": "' + j_int(dm.dcdh.n_join) + ",")
    jw_line(jw, `""n_first_switch_leavers": "' + j_int(dm.dcdh.n_leave) + ",")
    jw_line(jw, `""n_multi_switch_units": "' + j_int(dm.dcdh.n_multi) + ",")
    jw_line(jw, `""bootstrap_reps": "' + j_int(dm.dcdh.bootstrap_reps))
    jw.indent = jw.indent - 1
    jw_line(jw, "}")
    jw.indent = jw.indent - 1
    jw_line(jw, "},")

    // honest_did
    jw_line(jw, `""honest_did": {"')
    jw.indent = jw.indent + 1
    jw_line(jw, `""n_pre": "' + j_int(dm.hd.n_pre) + ",")
    jw_line(jw, `""n_post": "' + j_int(dm.hd.n_post) + ",")
    jw_line(jw, `""event_times": "' + j_ivec(dm.hd.event_times) + ",")
    jw_line(jw, `""beta": "' + j_vec(dm.hd.beta) + ",")

    jw_line(jw, `""smoothness_sd": {"')
    jw.indent = jw.indent + 1
    jw_line(jw, `""original_estimate": "' + j_num(dm.hd.orig_est) + ",")
    jw_line(jw, `""original_se": "' + j_num(dm.hd.orig_se) + ",")
    jw_line(jw, `""original_ci": "' + j_vec(dm.hd.orig_ci) + ",")
    jw_write_honest_pts(jw, dm.hd.sd_pts, 1)
    jw_line(jw, `""breakdown": {"null_value": 0, "identified_set_breakdown": "' + j_num(dm.hd.sd_bd_id) +
            `", "confidence_set_breakdown": "' + j_num(dm.hd.sd_bd_ci) + "}")
    jw.indent = jw.indent - 1
    jw_line(jw, "},")

    jw_line(jw, `""relative_magnitude_rm": {"')
    jw.indent = jw.indent + 1
    jw_line(jw, `""original_estimate": "' + j_num(dm.hd.orig_est) + ",")
    jw_line(jw, `""original_se": "' + j_num(dm.hd.orig_se) + ",")
    jw_line(jw, `""original_ci": "' + j_vec(dm.hd.orig_ci) + ",")
    jw_write_honest_pts(jw, dm.hd.rm_pts, 1)
    jw_line(jw, `""breakdown": {"null_value": 0, "identified_set_breakdown": "' + j_num(dm.hd.rm_bd_id) +
            `", "confidence_set_breakdown": null}"')
    jw.indent = jw.indent - 1
    jw_line(jw, "},")

    if (dm.hd.include_cond) {
        jw_line(jw, `""conditional_arp_rm": ["')
        jw.indent = jw.indent + 1
        for (i = 1; i <= length(dm.hd.cond_mbars); i++) {
            jw_line(jw, "{")
            jw.indent = jw.indent + 1
            jw_line(jw, `""m_bar": "' + j_num(dm.hd.cond_mbars[i]) + ",")
            jw_write_interval(jw, "confidence_interval", dm.hd.cond_cis[i], 0)
            jw.indent = jw.indent - 1
            jw_line(jw, i < length(dm.hd.cond_mbars) ? "}," : "}")
        }
        jw.indent = jw.indent - 1
        jw_line(jw, "],")
    } else {
        jw_line(jw, `""conditional_arp_rm": null,"')
    }
    jw_line(jw, `""source": "' + j_escape(dm.hd.source))
    jw.indent = jw.indent - 1
    jw_line(jw, "}")

    jw.indent = jw.indent - 1
    jw_line(jw, "}" + comma)
}

real scalar record_scale_run(
    real scalar r_idx, real scalar max_runs,
    real scalar sc_areg_ms, real scalar sa_mata_ms, real scalar dcdh_ms, real scalar hd_ms, real scalar sc_run_ms,
    real colvector sc_sa_ms, real colvector sc_dcdh_ms, real colvector sc_hd_ms, real colvector sc_runs_ms,
    real scalar sc_total_sec, real scalar has_scale_note, string scalar scale_note)
{
    sc_sa_ms = (sc_sa_ms \ (sc_areg_ms + sa_mata_ms))
    sc_dcdh_ms = (sc_dcdh_ms \ dcdh_ms)
    sc_hd_ms = (sc_hd_ms \ hd_ms)
    sc_runs_ms = (sc_runs_ms \ sc_run_ms)
    sc_total_sec = sc_total_sec + sc_run_ms / 1000.0
    if (r_idx < max_runs) {
        if ((sc_run_ms / 1000.0 > 18.0) | ((sc_total_sec + sc_run_ms / 1000.0) > 50.0)) {
            has_scale_note = 1
            scale_note = "Capped scale runs at " + strofreal(r_idx) + " iterations to keep total runtime under 60s timeout."
            return(1)
        }
    }
    return(0)
}

end

* ============================================================================
* Stata Helper Program: Prepare Canonical Panel & Cohort-Relative-Time Dummies
* ============================================================================

capture program drop didimp_prep_panel
program define didimp_prep_panel, rclass
    syntax
    sort unit_id year
    egen long _u_id = group(unit_id)
    egen long _t_id = group(year)
    egen long _cl_id = group(cluster_id)
    quietly levelsof year, local(yrs)
    local n_yrs : word count `yrs'
    matrix _periods = J(1, `n_yrs', .)
    local idx = 1
    foreach y of local yrs {
        matrix _periods[1, `idx'] = `y'
        local idx = `idx' + 1
    }
    return scalar min_year = _periods[1, 1]
    return scalar n_yrs = `n_yrs'
end

capture program drop didimp_run_sa_areg
program define didimp_run_sa_areg, rclass
    syntax
    capture drop _d_*
    capture drop _rel
    gen long _rel = year - cohort if cohort > 0
    local cellvars ""
    quietly levelsof cohort if cohort > 0, local(cohs)
    foreach c of local cohs {
        quietly levelsof _rel if cohort == `c' & _rel != -1, local(rels)
        foreach r of local rels {
            local rtag = cond(`r' < 0, "m" + string(abs(`r')), "p" + string(`r'))
            local vname "_d_`c'_`rtag'"
            gen byte `vname' = (cohort == `c' & _rel == `r')
            local cellvars "`cellvars' `vname'"
        }
    }
    local n_cells : word count `cellvars'
    quietly areg outcome `cellvars' i._t_id, absorb(_u_id) vce(cluster _cl_id)
    matrix _b_full = e(b)
    matrix _V_full = e(V)
    matrix _b_cells = _b_full[1, 1..`n_cells']
    matrix _V_cells = _V_full[1..`n_cells', 1..`n_cells']
    return scalar n_cells = `n_cells'
end

* ============================================================================
* 1. Parity Dataset (benchmarks/data/parity.csv)
* ============================================================================

local bench_dir "benchmarks"
capture confirm file "`bench_dir'/data/parity.csv"
if _rc != 0 {
    capture confirm file "data/parity.csv"
    if _rc == 0 {
        local bench_dir "."
    }
}
local parity_csv "`bench_dir'/data/parity.csv"
local scale_csv "`bench_dir'/data/scale.csv"
local out_json "`bench_dir'/stata_results.json"

timer clear 1
timer on 1
import delimited using "`parity_csv'", clear
didimp_prep_panel
timer off 1
quietly timer list 1
local parity_load_ms = r(t1) * 1000.0

* Untimed Stata areg parity verification once, then clean timed Mata SA + dCDH + HonestDiD
didimp_run_sa_areg
mata:
    p_par = load_panel_from_stata()
    b_par = st_matrix("_b_cells")'
    V_par = st_matrix("_V_cells")
    sa_par_chk = estimate_sun_abraham_with_areg(p_par, -1, 0.05, b_par, V_par)
end

timer clear 1
timer on 1
mata:
    timer_clear(10)
    timer_on(10)
    sa_par = estimate_sun_abraham_with_areg(p_par, -1, 0.05, J(0, 1, 0), J(0, 0, 0))
    timer_off(10)
    sa_par_mata_ms = timer_value(10)[1] * 1000.0

    timer_clear(11)
    timer_on(11)
    dcdh_par = estimate_dcdh(p_par, 4, 3, 200, 42, 0.05)
    timer_off(11)
    dcdh_par_ms = timer_value(11)[1] * 1000.0

    timer_clear(12)
    timer_on(12)
    es_par = extract_honest_from_sunab(sa_par.plug_in_nested, 3, 3)
    hd_par = run_honest_suite(es_par, 0.05, 500, 60, 42, 0, "sun_abraham_plug_in_nested")
    timer_off(12)
    hd_par_ms = timer_value(12)[1] * 1000.0
end
timer off 1
quietly timer list 1
local parity_ms = r(t1) * 1000.0

// Compute full parity suite with Conditional ARP untimed for JSON output
mata:
    hd_par = run_honest_suite(es_par, 0.05, 500, 60, 42, 1, "sun_abraham_plug_in_nested")
    dm_par = DatasetMetrics()
    dm_par.input_path = st_local("parity_csv")
    dm_par.panel = p_par
    dm_par.load_ms = strtoreal(st_local("parity_load_ms"))
    dm_par.runs = 1
    dm_par.sa_median_ms = sa_par_mata_ms
    dm_par.dcdh_median_ms = dcdh_par_ms
    dm_par.hd_median_ms = hd_par_ms
    dm_par.runs_ms = (dm_par.sa_median_ms + dm_par.dcdh_median_ms + dm_par.hd_median_ms)
    dm_par.median_ms = strtoreal(st_local("parity_ms"))
    dm_par.sa = sa_par_chk
    dm_par.dcdh = dcdh_par
    dm_par.hd = hd_par
end

* ============================================================================
* 2. Scale Dataset (benchmarks/data/scale.csv)
* ============================================================================

timer clear 2
timer on 2
import delimited using "`scale_csv'", clear
didimp_prep_panel
timer off 2
quietly timer list 2
local scale_load_ms = r(t2) * 1000.0

mata:
    p_sc = load_panel_from_stata()
    sc_runs_ms = J(0, 1, 0)
    sc_sa_ms = J(0, 1, 0)
    sc_dcdh_ms = J(0, 1, 0)
    sc_hd_ms = J(0, 1, 0)
    sc_total_sec = 0
    has_scale_note = 0
    scale_note = ""
end

// Run Untimed areg parity check once, then time clean single-pass Mata SA + dCDH + HonestDiD
didimp_run_sa_areg
mata: b_sc_chk = st_matrix("_b_cells")'; V_sc_chk = st_matrix("_V_cells")
mata: sa_sc_parity = estimate_sun_abraham_with_areg(p_sc, -1, 0.05, b_sc_chk, V_sc_chk)

local max_scale_runs = 3
local stop_scale = 0
forvalues r_idx = 1/`max_scale_runs' {
    if (`stop_scale' == 0) {
        timer clear 2
        timer on 2
        mata: timer_clear(20); timer_on(20); sa_sc = estimate_sun_abraham_with_areg(p_sc, -1, 0.05, J(0, 1, 0), J(0, 0, 0)); timer_off(20); sa_sc_mata_ms = timer_value(20)[1] * 1000.0
        mata: timer_clear(21); timer_on(21); dcdh_sc = estimate_dcdh(p_sc, 4, 3, 200, 42, 0.05); timer_off(21); dcdh_sc_ms = timer_value(21)[1] * 1000.0
        mata: timer_clear(22); timer_on(22); es_sc = extract_honest_from_sunab(sa_sc.plug_in_nested, 3, 3); hd_sc = run_honest_suite(es_sc, 0.05, 500, 60, 42, 0, "sun_abraham_plug_in_nested"); timer_off(22); hd_sc_ms = timer_value(22)[1] * 1000.0
        timer off 2
        quietly timer list 2
        local sc_run_ms = r(t2) * 1000.0

        mata: st_local("stop_scale", strofreal(record_scale_run(`r_idx', `max_scale_runs', 0, sa_sc_mata_ms, dcdh_sc_ms, hd_sc_ms, strtoreal(st_local("sc_run_ms")), sc_sa_ms, sc_dcdh_ms, sc_hd_ms, sc_runs_ms, sc_total_sec, has_scale_note, scale_note)))
    }
}

mata:
    dm_sc = DatasetMetrics()
    dm_sc.input_path = st_local("scale_csv")
    dm_sc.panel = p_sc
    dm_sc.load_ms = strtoreal(st_local("scale_load_ms"))
    dm_sc.runs = length(sc_runs_ms)
    dm_sc.runs_ms = sc_runs_ms
    dm_sc.median_ms = quantile_type7(sc_runs_ms, 0.5)
    dm_sc.sa_median_ms = quantile_type7(sc_sa_ms, 0.5)
    dm_sc.dcdh_median_ms = quantile_type7(sc_dcdh_ms, 0.5)
    dm_sc.hd_median_ms = quantile_type7(sc_hd_ms, 0.5)
    dm_sc.sa = sa_sc
    dm_sc.dcdh = dcdh_sc
    dm_sc.hd = hd_sc
end

* ============================================================================
* 3. Write Valid JSON to benchmarks/stata_results.json
* ============================================================================

capture file close fh
file open fh using "`out_json'", write replace
mata:
    jw = JsonWriter()
    jw.fh_name = "fh"
    jw.buf = ""
    jw.indent = 0

    jw_line(jw, "{")
    jw.indent = 1
    jw_line(jw, `""engine": "StataNow 19.5 SE","')
    jw_line(jw, `""stata_version": "' + j_escape(strofreal(c("stata_version"))) + ",")
    jw_write_dataset(jw, "parity_metrics", dm_par, 1)
    jw_line(jw, `""parity_ms": "' + j_num(dm_par.median_ms) + ",")
    jw_line(jw, `""scale_ms_median": "' + j_num(dm_sc.median_ms) + ",")
    jw_line(jw, `""scale_runs_ms": "' + j_vec(dm_sc.runs_ms) + ",")
    jw_line(jw, `""scale_n": "' + j_int(dm_sc.panel.n_obs) + ",")
    if (has_scale_note) {
        jw_line(jw, `""scale_note": "' + j_escape(scale_note) + ",")
    } else {
        jw_line(jw, `""scale_note": null,"')
    }
    jw_line(jw, `""scale_component_median_ms": {"')
    jw.indent = 2
    jw_line(jw, `""sun_abraham": "' + j_num(dm_sc.sa_median_ms) + ",")
    jw_line(jw, `""dcdh": "' + j_num(dm_sc.dcdh_median_ms) + ",")
    jw_line(jw, `""honest_did": "' + j_num(dm_sc.hd_median_ms))
    jw.indent = 1
    jw_line(jw, "},")
    jw_write_dataset(jw, "scale_metrics", dm_sc, 0)
    jw.indent = 0
    jw_line(jw, "}")
    jw_flush(jw)

    printf(`"{"output":"%s","engine":"StataNow 19.5 SE","parity_ms":%s,"scale_runs":%s,"scale_ms_median":%s,"scale_n":%s}\n"',
           st_local("out_json"), j_num(dm_par.median_ms), j_int(dm_sc.runs), j_num(dm_sc.median_ms), j_int(dm_sc.panel.n_obs))
end
file close fh

exit, clear
