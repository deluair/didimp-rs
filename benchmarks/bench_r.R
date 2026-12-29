#!/usr/bin/env Rscript
# Independent R reference oracle & benchmark for didimp-rs.
#
# Uses ONLY preinstalled packages on the R benchmark host:
#   base, stats, utils, methods, Matrix, MASS, data.table, fixest
# (Zero install.packages() calls; zero jsonlite/lpSolve dependencies.)
#
# Implements:
#   1. Sun & Abraham (2021) interaction-weighted (IW) event-study estimator via
#      fixest::feols(sunab(...)) with all four variance/DOF conventions
#      (plug_in_nested, plug_in_full, full_if_nested, plug_in_asymptotic).
#   2. de Chaisemartin & D'Haultfoeuille (2020/2024) DID_M, DID_M^pl, dynamic
#      DID_l, and placebo DID_l^pl supporting non-staggered ON/OFF switchers,
#      analytical influence-function covariance, joint Wald test, and vectorized
#      cluster pairs bootstrap.
#   3. Rambachan & Roth (2023) HonestDiD sensitivity bounds (Delta^SD smoothness
#      and Delta^RM relative magnitudes) via a pure-R two-phase Simplex LP,
#      exact FLCI, Conditional and Hybrid ARP confidence sets, and breakdowns.
#
# Writes valid JSON to benchmarks/r_results.json matching the exact parity_metrics
# schema of benchmarks/python_results.json for automated Rust vs Python vs R checks.

suppressWarnings(invisible(Sys.setlocale("LC_COLLATE", "C")))
options(scipen = 999, digits = 17)

suppressPackageStartupMessages({
  library(data.table)
  library(fixest)
})

# ============================================================================
# CLI Args & Path Resolution
# ============================================================================

resolve_bench_dir <- function() {
  if (file.exists(file.path("benchmarks", "data", "parity.csv"))) {
    return("benchmarks")
  }
  if (file.exists(file.path("data", "parity.csv"))) {
    return(".")
  }
  full_args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", full_args, value = TRUE)
  if (length(file_arg) > 0L) {
    script_dir <- dirname(normalizePath(sub("^--file=", "", file_arg[[1L]]), mustWork = FALSE))
    if (file.exists(file.path(script_dir, "data", "parity.csv"))) {
      return(script_dir)
    }
  }
  "benchmarks"
}

parse_args <- function() {
  args <- commandArgs(trailingOnly = TRUE)
  bench_dir <- resolve_bench_dir()
  cfg <- list(
    parity_csv = file.path(bench_dir, "data", "parity.csv"),
    scale_csv = file.path(bench_dir, "data", "scale.csv"),
    output = file.path(bench_dir, "r_results.json"),
    scale_runs = 3L,
    bootstrap_reps = 200L,
    seed = 42L,
    mc_draws = 500L,
    grid_points = 60L,
    max_single_run_sec = 15.0,
    max_total_sec = 50.0
  )
  i <- 1L
  while (i <= length(args)) {
    key <- args[[i]]
    if (i < length(args)) {
      val <- args[[i + 1L]]
      if (key == "--parity-csv") {
        cfg$parity_csv <- val; i <- i + 2L; next
      } else if (key == "--scale-csv") {
        cfg$scale_csv <- val; i <- i + 2L; next
      } else if (key == "--output") {
        cfg$output <- val; i <- i + 2L; next
      } else if (key == "--scale-runs") {
        cfg$scale_runs <- as.integer(val); i <- i + 2L; next
      } else if (key == "--bootstrap-reps") {
        cfg$bootstrap_reps <- as.integer(val); i <- i + 2L; next
      } else if (key == "--seed") {
        cfg$seed <- as.integer(val); i <- i + 2L; next
      } else if (key == "--mc-draws") {
        cfg$mc_draws <- as.integer(val); i <- i + 2L; next
      } else if (key == "--grid-points") {
        cfg$grid_points <- as.integer(val); i <- i + 2L; next
      }
    }
    stop(sprintf("Unknown or incomplete argument: %s", key))
  }
  cfg
}

# ============================================================================
# Zero-Dependency Base R JSON Serializer (Full IEEE-754 f64 Precision)
# ============================================================================

json_escape_str <- function(s) {
  s <- gsub("\\", "\\\\", s, fixed = TRUE)
  s <- gsub("\"", "\\\"", s, fixed = TRUE)
  s <- gsub("\n", "\\n", s, fixed = TRUE)
  s <- gsub("\r", "\\r", s, fixed = TRUE)
  s <- gsub("\t", "\\t", s, fixed = TRUE)
  paste0("\"", s, "\"")
}

json_scalar <- function(x) {
  if (is.null(x)) return("null")
  if (is.logical(x)) {
    if (is.na(x)) return("null")
    return(if (x) "true" else "false")
  }
  if (is.integer(x)) {
    if (is.na(x)) return("null")
    return(sprintf("%d", x))
  }
  if (is.numeric(x)) {
    if (is.na(x) || !is.finite(x)) return("null")
    if (x == 0.0) return("0.0")
    s <- sprintf("%.17g", x)
    # Normalize exponent formatting for strict JSON compatibility
    s <- sub("e\\+0?([0-9]+)$", "e\\1", s)
    return(s)
  }
  if (is.character(x)) {
    if (is.na(x)) return("null")
    return(json_escape_str(x))
  }
  stop(sprintf("Unsupported JSON scalar class: %s", paste(class(x), collapse = ",")))
}

# Helper to mark a list explicitly as a JSON array (even length 0 or 1).
jarr <- function(x) {
  structure(x, class = c("json_array", "list"))
}

to_json <- function(x) {
  if (is.null(x)) return("null")
  if (inherits(x, "json_array")) {
    if (length(x) == 0L) return("[]")
    items <- vapply(x, to_json, character(1L), USE.NAMES = FALSE)
    return(paste0("[", paste(items, collapse = ","), "]"))
  }
  if (is.matrix(x)) {
    nr <- nrow(x)
    if (nr == 0L) return("[]")
    rows <- vapply(seq_len(nr), function(r) {
      vals <- vapply(x[r, ], json_scalar, character(1L), USE.NAMES = FALSE)
      paste0("[", paste(vals, collapse = ","), "]")
    }, character(1L), USE.NAMES = FALSE)
    return(paste0("[", paste(rows, collapse = ","), "]"))
  }
  if (is.list(x)) {
    nms <- names(x)
    if (is.null(nms)) {
      if (length(x) == 0L) return("[]")
      items <- vapply(x, to_json, character(1L), USE.NAMES = FALSE)
      return(paste0("[", paste(items, collapse = ","), "]"))
    }
    if (length(x) == 0L) return("{}")
    pairs <- vapply(seq_along(x), function(i) {
      paste0(json_escape_str(nms[[i]]), ":", to_json(x[[i]]))
    }, character(1L), USE.NAMES = FALSE)
    return(paste0("{", paste(pairs, collapse = ","), "}"))
  }
  if (is.atomic(x)) {
    if (length(x) == 0L) return("[]")
    if (length(x) == 1L) return(json_scalar(x))
    vals <- vapply(x, json_scalar, character(1L), USE.NAMES = FALSE)
    return(paste0("[", paste(vals, collapse = ","), "]"))
  }
  stop(sprintf("Unsupported JSON object class: %s", paste(class(x), collapse = ",")))
}

# Wrap a numeric/integer vector so it always serializes as a JSON array.
jvec <- function(x) {
  if (is.null(x)) return(NULL)
  jarr(as.list(unname(x)))
}

# ============================================================================
# Panel Loading (Canonical Unit/Period/Cluster Indexing)
# ============================================================================

load_panel <- function(path) {
  if (!file.exists(path)) {
    stop(sprintf("Dataset not found: %s", path))
  }
  dt <- fread(path, showProgress = FALSE)
  cols_lc <- tolower(names(dt))

  pick_col <- function(cands, required = TRUE) {
    for (cand in cands) {
      idx <- which(cols_lc == cand)
      if (length(idx) > 0L) return(names(dt)[[idx[[1L]]]])
    }
    if (required) {
      stop(sprintf("Could not find column from [%s] in [%s]",
                   paste(cands, collapse = ", "), paste(names(dt), collapse = ", ")))
    }
    NULL
  }

  unit_col <- pick_col(c("unit", "unit_id", "id", "state", "state_id", "entity", "firm", "i"))
  time_col <- pick_col(c("time", "year", "period", "t", "quarter", "record_year"))
  outcome_col <- pick_col(c("outcome", "y", "depvar", "value", "log_outcome", "log_spend"))
  treat_col <- pick_col(c("treatment", "d", "treated", "treat", "post_treat", "policy", "expanded"))
  weight_col <- pick_col(c("weight", "weights", "w"), required = FALSE)
  cluster_col <- pick_col(c("cluster", "cluster_id", "cl"), required = FALSE)

  units_raw <- as.character(dt[[unit_col]])
  times_raw <- as.integer(dt[[time_col]])
  y_raw <- as.numeric(dt[[outcome_col]])
  d_raw <- as.numeric(dt[[treat_col]])
  w_raw <- if (!is.null(weight_col)) as.numeric(dt[[weight_col]]) else rep(1.0, nrow(dt))
  c_raw <- if (!is.null(cluster_col)) as.character(dt[[cluster_col]]) else units_raw

  unit_labels <- sort(unique(units_raw), method = "radix")
  periods <- sort(unique(times_raw), method = "radix")
  cluster_labels <- sort(unique(c_raw), method = "radix")

  u_idx <- match(units_raw, unit_labels)
  t_idx <- match(times_raw, periods)
  c_idx <- match(c_raw, cluster_labels)

  ord <- order(u_idx, t_idx)
  u_idx <- u_idx[ord]
  t_idx <- t_idx[ord]
  c_idx <- c_idx[ord]
  y <- y_raw[ord]
  d <- d_raw[ord]
  w <- w_raw[ord]

  n_units <- length(unit_labels)
  n_periods <- length(periods)
  n_obs <- length(y)
  is_balanced <- (n_obs == n_units * n_periods)
  is_unweighted <- all(w == w[[1L]])

  list(
    unit_labels = unit_labels,
    periods = periods,
    cluster_labels = cluster_labels,
    unit_idx = u_idx,
    time_idx = t_idx,
    cluster_idx = c_idx,
    outcome = y,
    treatment = d,
    weights = w,
    n_obs = as.integer(n_obs),
    n_units = as.integer(n_units),
    n_periods = as.integer(n_periods),
    n_clusters = as.integer(length(cluster_labels)),
    is_balanced = is_balanced,
    is_unweighted = is_unweighted,
    min_time = as.integer(periods[[1L]]),
    max_time = as.integer(periods[[n_periods]])
  )
}

# ============================================================================
# Bipartite Connected Components (for Exact Absorbed FE DOF)
# ============================================================================

count_bipartite_components <- function(n_units, n_periods, u_idx, t_idx) {
  m <- length(u_idx)
  if (m == 0L) return(0L)
  if (m == n_units * n_periods) return(1L)

  adj_u <- split(t_idx, factor(u_idx, levels = seq_len(n_units)))
  adj_t <- split(u_idx, factor(t_idx, levels = seq_len(n_periods)))
  vis_u <- logical(n_units)
  vis_t <- logical(n_periods)
  comps <- 0L

  for (u0 in seq_len(n_units)) {
    if (vis_u[[u0]] || length(adj_u[[u0]]) == 0L) next
    comps <- comps + 1L
    stack_u <- u0
    stack_t <- integer(0L)
    vis_u[[u0]] <- TRUE
    while (length(stack_u) > 0L || length(stack_t) > 0L) {
      if (length(stack_u) > 0L) {
        u <- stack_u[[length(stack_u)]]
        stack_u <- stack_u[-length(stack_u)]
        nbs <- adj_u[[u]]
        new_t <- nbs[!vis_t[nbs]]
        if (length(new_t) > 0L) {
          vis_t[new_t] <- TRUE
          stack_t <- c(stack_t, new_t)
        }
      } else {
        tt <- stack_t[[length(stack_t)]]
        stack_t <- stack_t[-length(stack_t)]
        nbs <- adj_t[[tt]]
        new_u <- nbs[!vis_u[nbs]]
        if (length(new_u) > 0L) {
          vis_u[new_u] <- TRUE
          stack_u <- c(stack_u, new_u)
        }
      }
    }
  }
  comps
}

# ============================================================================
# 1. Sun & Abraham (2021) IW Event-Study via fixest::feols(sunab(...))
# ============================================================================

make_fixest_ssc <- function(mode) {
  args <- names(formals(fixest::ssc))
  if ("K.adj" %in% args) {
    has_k_exact <- "K.exact" %in% args
    if (mode == "nested") {
      if (has_k_exact) {
        return(fixest::ssc(K.adj = TRUE, K.fixef = "nonnested", K.exact = TRUE, G.adj = TRUE, G.df = "min", t.df = "min"))
      }
      return(fixest::ssc(K.adj = TRUE, K.fixef = "nonnested", G.adj = TRUE, G.df = "min", t.df = "min"))
    }
    if (mode == "full") {
      if (has_k_exact) {
        return(fixest::ssc(K.adj = TRUE, K.fixef = "full", K.exact = TRUE, G.adj = TRUE, G.df = "min", t.df = "min"))
      }
      return(fixest::ssc(K.adj = TRUE, K.fixef = "full", G.adj = TRUE, G.df = "min", t.df = "min"))
    }
    return(fixest::ssc(K.adj = FALSE, G.adj = FALSE, t.df = "min"))
  } else {
    has_f_exact <- "fixef.force_exact" %in% args
    if (mode == "nested") {
      if (has_f_exact) {
        return(fixest::ssc(adj = TRUE, fixef.K = "nested", fixef.force_exact = TRUE, cluster.adj = TRUE, cluster.df = "min", t.df = "min"))
      }
      return(fixest::ssc(adj = TRUE, fixef.K = "nested", cluster.adj = TRUE, cluster.df = "min", t.df = "min"))
    }
    if (mode == "full") {
      if (has_f_exact) {
        return(fixest::ssc(adj = TRUE, fixef.K = "full", fixef.force_exact = TRUE, cluster.adj = TRUE, cluster.df = "min", t.df = "min"))
      }
      return(fixest::ssc(adj = TRUE, fixef.K = "full", cluster.adj = TRUE, cluster.df = "min", t.df = "min"))
    }
    return(fixest::ssc(adj = FALSE, cluster.adj = FALSE, t.df = "min"))
  }
}

rowsum_vec_full <- function(x, g, n_groups) {
  out <- numeric(n_groups)
  if (length(x) > 0L) {
    g_int <- as.integer(g)
    u_g <- sort(unique(g_int))
    rs <- rowsum(x, g_int, reorder = TRUE)
    out[u_g] <- as.numeric(rs[, 1L])
  }
  out
}

rowsum_mat_full <- function(mat, g, n_groups) {
  out <- matrix(0.0, nrow = n_groups, ncol = ncol(mat))
  if (nrow(mat) > 0L) {
    g_int <- as.integer(g)
    u_g <- sort(unique(g_int))
    rs <- rowsum(mat, g_int, reorder = TRUE)
    out[u_g, ] <- rs
  }
  out
}

parse_sunab_coef_name <- function(nm) {
  # Handles fixest::sunab naming across versions:
  #   "year::<rel>:cohort::<coh>" or "cohort::<coh>:year::<rel>"
  #   (and fallback "cohort_sa::<coh>")
  m_yr <- regexec("(?:^|:)year::(-?[0-9]+)(?:$|:)", nm, perl = TRUE)
  g_yr <- regmatches(nm, m_yr)[[1L]]
  m_ch <- regexec("(?:^|:)cohort(?:_sa)?::(-?[0-9]+)(?:$|:)", nm, perl = TRUE)
  g_ch <- regmatches(nm, m_ch)[[1L]]
  if (length(g_yr) >= 2L && length(g_ch) >= 2L) {
    return(list(cohort = as.integer(g_ch[[2L]]), event_time = as.integer(g_yr[[2L]])))
  }
  stop(sprintf("Could not parse fixest sunab coefficient name: %s", nm))
}

infer_stats_t <- function(est, se, df_t, crit) {
  ci_lo <- est - crit * se
  ci_hi <- est + crit * se
  if (se <= 0.0) {
    t_stat <- if (est == 0.0) 0.0 else if (est > 0.0) Inf else -Inf
    p_val <- if (est == 0.0) 1.0 else 0.0
  } else {
    t_stat <- est / se
    p_val <- min(max(2.0 * pt(abs(t_stat), df = df_t, lower.tail = FALSE), 0.0), 1.0)
  }
  list(
    estimate = as.numeric(est),
    std_error = as.numeric(se),
    t_stat = as.numeric(t_stat),
    p_value = as.numeric(p_val),
    ci_lower = as.numeric(ci_lo),
    ci_upper = as.numeric(ci_hi)
  )
}

demean_twoway_exact <- function(mat, u_est, t_est, n_u, n_t, w_est, is_bal, is_unw) {
  if (is_bal && is_unw) {
    # Exact O(M*K) balanced unweighted two-way projection.
    u_means <- rowsum_mat_full(mat, u_est, n_u) / as.numeric(n_t)
    t_means <- rowsum_mat_full(mat, t_est, n_t) / as.numeric(n_u)
    g_means <- colMeans(mat)
    out <- mat - u_means[u_est, , drop = FALSE] - t_means[t_est, , drop = FALSE]
    out <- sweep(out, 2L, g_means, "+")
    return(out)
  }
  # Unbalanced / weighted fallback via fixest's C++ exact demeaning.
  fixest::demean(mat, f = list(u_est, t_est), weights = if (is_unw) NULL else w_est, tol = 1e-13)
}

estimate_sun_abraham <- function(panel, ref_period = -1L, alpha = 0.05, single_variant = FALSE) {
  n_u_all <- panel$n_units
  periods <- panel$periods
  u_all <- panel$unit_idx
  t_all <- panel$time_idx
  c_all <- panel$cluster_idx
  y_all <- panel$outcome
  d_all <- panel$treatment
  w_all <- panel$weights
  t_min <- panel$min_time

  if (!all((abs(d_all) <= 1e-12) | (abs(d_all - 1.0) <= 1e-12))) {
    return(list(applicable = FALSE, reason = "non-binary treatment (use dcdh)"))
  }

  # Canonical order is already (unit_idx, time_idx).
  d_bin <- abs(d_all - 1.0) <= 1e-12
  n_obs_all <- length(y_all)
  diffs <- which(diff(u_all) != 0L)
  starts <- c(1L, diffs + 1L)
  ends <- c(diffs, n_obs_all)

  unit_cohort <- rep(NA_integer_, n_u_all)
  is_always <- logical(n_u_all)
  has_never <- FALSE
  adopting <- integer(0L)

  for (idx in seq_along(starts)) {
    s <- starts[[idx]]
    e <- ends[[idx]]
    u <- u_all[[s]]
    du <- d_bin[s:e]
    tu <- periods[t_all[s:e]]
    if (length(du) >= 2L && any(diff(as.integer(du)) < 0L)) {
      return(list(applicable = FALSE,
                  reason = sprintf("non-staggered reversal at unit %s", panel$unit_labels[[u]])))
    }
    if (all(du)) {
      unit_cohort[[u]] <- as.integer(tu[[1L]])
      is_always[[u]] <- TRUE
    } else if (!any(du)) {
      unit_cohort[[u]] <- NA_integer_
      has_never <- TRUE
    } else {
      coh <- as.integer(tu[[which.max(du)]])
      unit_cohort[[u]] <- coh
      if (coh <= t_min) {
        is_always[[u]] <- TRUE
      } else {
        adopting <- c(adopting, coh)
      }
    }
  }

  adopting_sorted <- sort(unique(adopting))
  n_always_dropped <- as.integer(sum(is_always))
  if (has_never) {
    ctrl_coh <- NULL
  } else if (length(adopting_sorted) >= 2L) {
    ctrl_coh <- adopting_sorted[[length(adopting_sorted)]]
  } else {
    return(list(applicable = FALSE, reason = "no control cohort available"))
  }

  keep <- !is_always[u_all]
  n_post_ctrl_dropped <- 0L
  if (!is.null(ctrl_coh)) {
    cal_t_all <- periods[t_all]
    drop_post <- keep & (cal_t_all >= ctrl_coh)
    n_post_ctrl_dropped <- as.integer(sum(drop_post))
    keep <- keep & (cal_t_all < ctrl_coh)
  }

  u_kept <- u_all[keep]
  t_kept <- t_all[keep]
  c_kept <- c_all[keep]
  y_est <- y_all[keep]
  w_est <- w_all[keep]
  m_est <- length(y_est)

  u_vals <- sort(unique(u_kept))
  t_vals <- sort(unique(t_kept))
  c_vals <- sort(unique(c_kept))
  u_est <- match(u_kept, u_vals)
  t_est <- match(t_kept, t_vals)
  c_est <- match(c_kept, c_vals)
  n_units_est <- length(u_vals)
  n_periods_est <- length(t_vals)
  n_clusters_est <- length(c_vals)
  is_bal_est <- (m_est == n_units_est * n_periods_est)
  is_unw_est <- all(w_est == w_est[[1L]])

  obs_cal_t <- periods[t_kept]
  obs_coh_raw <- unit_cohort[u_kept]
  # Sentinel strictly above max period for never-treated control cohort.
  ref_c_val <- if (is.null(ctrl_coh)) as.integer(panel$max_time + 1000L) else as.integer(ctrl_coh)
  cohort_sa <- ifelse(is.na(obs_coh_raw), ref_c_val, obs_coh_raw)

  dt_est <- data.table(
    unit_id = u_est,
    year = obs_cal_t,
    outcome = y_est,
    cluster_id = c_est,
    cohort_sa = cohort_sa,
    w_est = w_est
  )

  ssc_asym <- make_fixest_ssc("asym")
  if (is_unw_est) {
    mod <- eval(bquote(
      fixest::feols(
        outcome ~ sunab(cohort_sa, year, ref.p = .(as.integer(ref_period)), ref.c = .(ref_c_val), no_agg = TRUE) | unit_id + year,
        data = dt_est,
        cluster = ~cluster_id,
        ssc = ssc_asym,
        fixef.tol = 1e-11,
        notes = FALSE
      )
    ))
  } else {
    mod <- eval(bquote(
      fixest::feols(
        outcome ~ sunab(cohort_sa, year, ref.p = .(as.integer(ref_period)), ref.c = .(ref_c_val), no_agg = TRUE) | unit_id + year,
        data = dt_est,
        weights = ~w_est,
        cluster = ~cluster_id,
        ssc = ssc_asym,
        fixef.tol = 1e-11,
        notes = FALSE
      )
    ))
  }

  # Extract raw (cohort, event_time) coefficients directly from fixest::feols(sunab(...)).
  beta_raw <- stats::coef(mod)
  coef_names <- names(beta_raw)
  n_kept <- length(beta_raw)

  # Enumerate all candidate (cohort, event_time) cells present in sample.
  is_tr_obs <- (cohort_sa != ref_c_val)
  obs_rel <- obs_cal_t - cohort_sa
  valid_obs <- is_tr_obs & (obs_rel != ref_period)
  all_pair_keys <- unique(data.table(coh = cohort_sa[valid_obs], rel = obs_rel[valid_obs]))
  setorder(all_pair_keys, coh, rel)
  n_cells_all <- nrow(all_pair_keys)
  n_dropped_cells <- as.integer(n_cells_all - n_kept)

  parsed_list <- lapply(coef_names, parse_sunab_coef_name)
  cell_coh <- vapply(parsed_list, function(p) p$cohort, integer(1L))
  cell_rel <- vapply(parsed_list, function(p) p$event_time, integer(1L))
  cell_ord <- order(cell_coh, cell_rel)

  cell_coh <- cell_coh[cell_ord]
  cell_rel <- cell_rel[cell_ord]
  beta_kept <- as.numeric(beta_raw[cell_ord])
  # Unadjusted cluster-robust sandwich covariance directly from stats::vcov
  # (S3 dispatch to fixest:::vcov.fixest; vcov_fix = FALSE preserves exact sandwich
  # without eigenvalue clipping when G < K). Scaling by exact c_dof avoids a
  # fixest 0.14.x K.exact=TRUE bug that ignores unit-in-cluster nesting.
  v_raw_fixest_asym <- stats::vcov(mod, vcov = ~cluster_id, ssc = ssc_asym, vcov_fix = FALSE)
  v_raw_fixest_asym <- v_raw_fixest_asym[cell_ord, cell_ord, drop = FALSE]

  # Build indicator matrix Z for the kept (cohort, event_time) cells to compute
  # exact cohort-share weights (and Proposition 6 psi^(w) only when all 4 variants requested).
  kept_key <- paste(cell_coh, cell_rel, sep = "_")
  obs_key <- paste(cohort_sa, obs_rel, sep = "_")
  obs_kept_col <- match(obs_key, kept_key)
  obs_kept_col[!valid_obs] <- NA_integer_
  valid_rows <- which(!is.na(obs_kept_col))

  cell_weight <- rowsum_vec_full(w_est[valid_rows], obs_kept_col[valid_rows], n_kept)
  cell_n_obs <- as.integer(tabulate(obs_kept_col[valid_rows], nbins = n_kept))

  h_cluster <- NULL
  if (!single_variant) {
    z_kept_raw <- matrix(0.0, nrow = m_est, ncol = n_kept)
    z_kept_raw[cbind(valid_rows, obs_kept_col[valid_rows])] <- 1.0
    resid_mod <- as.numeric(stats::residuals(mod))
    sw <- sqrt(w_est)
    z_tilde_w <- demean_twoway_exact(z_kept_raw, u_est, t_est, n_units_est, n_periods_est,
                                     w_est, is_bal_est, is_unw_est) * sw
    resid_w <- resid_mod * sw
    qr_z <- qr(z_tilde_w)
    r_mat <- qr.R(qr_z)
    r_inv <- backsolve(r_mat, diag(1.0, nrow = n_kept))
    piv <- qr_z$pivot
    bread_piv <- tcrossprod(r_inv)
    inv_piv <- order(piv)
    bread <- bread_piv[inv_piv, inv_piv, drop = FALSE]
    u_scores <- rowsum_mat_full(z_tilde_w * resid_w, c_est, n_clusters_est)
    h_cluster <- u_scores %*% t(bread)
  }

  # Check FE nesting inside clusters.
  unit_nested <- all(dt_est[, .(n = uniqueN(cluster_id)), by = unit_id]$n == 1L)
  period_nested <- all(dt_est[, .(n = uniqueN(cluster_id)), by = year]$n == 1L)

  n_comp <- count_bipartite_components(n_units_est, n_periods_est, u_est, t_est)
  d_fe <- as.integer(n_units_est + n_periods_est - n_comp)
  if (unit_nested && period_nested) {
    non_nested_fe_dof <- 0L
  } else if (unit_nested) {
    non_nested_fe_dof <- as.integer(max(n_periods_est - n_comp, 0L))
  } else if (period_nested) {
    non_nested_fe_dof <- as.integer(max(n_units_est - n_comp, 0L))
  } else {
    non_nested_fe_dof <- d_fe
  }

  # Exact cohort-share aggregation matrix W_agg (L x p).
  horizons <- sort(unique(cell_rel))
  n_h <- length(horizons)
  w_agg <- matrix(0.0, nrow = n_h, ncol = n_kept)
  nu_hat <- numeric(n_h)
  h_tot_w <- numeric(n_h)
  h_n_coh <- integer(n_h)
  cell_share <- numeric(n_kept)
  cell_to_h <- match(cell_rel, horizons)

  for (h_idx in seq_len(n_h)) {
    cols_h <- which(cell_to_h == h_idx)
    w_tot <- sum(cell_weight[cols_h])
    h_tot_w[[h_idx]] <- w_tot
    h_n_coh[[h_idx]] <- as.integer(length(cols_h))
    shares <- cell_weight[cols_h] / w_tot
    cell_share[cols_h] <- shares
    w_agg[h_idx, cols_h] <- shares
    nu_hat[[h_idx]] <- sum(shares * beta_kept[cols_h])
  }

  # Cluster-level influence vectors for Proposition 6 (full_if_nested, skipped in single_variant benchmark).
  psi_full <- NULL
  psi_att_full <- NULL
  post_cols <- which(cell_rel >= 0L)
  w_att <- numeric(n_kept)
  att_overall_est <- 0.0
  if (length(post_cols) > 0L) {
    w_plus <- sum(cell_weight[post_cols])
    w_att[post_cols] <- cell_weight[post_cols] / w_plus
    att_overall_est <- sum(w_att * beta_kept)
  }
  if (!single_variant) {
    psi_delta <- h_cluster %*% t(w_agg)
    psi_w <- matrix(0.0, nrow = n_clusters_est, ncol = n_h)
    vr_col <- obs_kept_col[valid_rows]
    vr_h <- cell_to_h[vr_col]
    vr_cl <- c_est[valid_rows]
    vr_contrib <- (w_est[valid_rows] / h_tot_w[vr_h]) * (beta_kept[vr_col] - nu_hat[vr_h])
    for (h_idx in seq_len(n_h)) {
      sel <- which(vr_h == h_idx)
      if (length(sel) > 0L) {
        psi_w[, h_idx] <- rowsum_vec_full(vr_contrib[sel], vr_cl[sel], n_clusters_est)
      }
    }
    psi_full <- psi_delta + psi_w

    psi_att_delta <- numeric(n_clusters_est)
    psi_att_w <- numeric(n_clusters_est)
    if (length(post_cols) > 0L) {
      w_plus <- sum(cell_weight[post_cols])
      psi_att_delta <- as.numeric(h_cluster %*% w_att)
      is_post_vr <- cell_rel[vr_col] >= 0L
      sel_p <- which(is_post_vr)
      if (length(sel_p) > 0L) {
        pc_vr <- vr_col[sel_p]
        contrib_p <- (w_est[valid_rows[sel_p]] / w_plus) * (beta_kept[pc_vr] - att_overall_est)
        psi_att_w <- rowsum_vec_full(contrib_p, vr_cl[sel_p], n_clusters_est)
      }
    }
    psi_att_full <- psi_att_delta + psi_att_w
  }
  post_h_idx <- which(horizons >= 0L)

  df_t <- as.numeric(n_clusters_est - 1L)
  crit <- qt(1.0 - 0.5 * alpha, df = df_t)

  build_variant <- function(dof_mode, use_full_if, include_cells) {
    g_f <- as.numeric(n_clusters_est)
    m_f <- as.numeric(m_est)
    if (dof_mode == "nested") {
      c_dof <- (g_f / (g_f - 1.0)) * ((m_f - 1.0) / (m_f - (n_kept + non_nested_fe_dof)))
    } else if (dof_mode == "full") {
      c_dof <- (g_f / (g_f - 1.0)) * ((m_f - 1.0) / (m_f - (n_kept + d_fe)))
    } else {
      c_dof <- 1.0
    }
    v_raw <- c_dof * v_raw_fixest_asym

    if (!use_full_if) {
      # Directly aggregate fixest::feols(sunab) cluster-robust vcov.
      vcov_mat <- w_agg %*% v_raw %*% t(w_agg)
    } else {
      vcov_mat <- c_dof * crossprod(psi_full)
    }
    vcov_mat <- 0.5 * (vcov_mat + t(vcov_mat))
    diag(vcov_mat) <- pmax(diag(vcov_mat), 0.0)

    es_list <- vector("list", n_h)
    for (h_idx in seq_len(n_h)) {
      se_h <- sqrt(max(vcov_mat[h_idx, h_idx], 0.0))
      st <- infer_stats_t(nu_hat[[h_idx]], se_h, df_t, crit)
      st$event_time <- as.integer(horizons[[h_idx]])
      st$n_cohorts <- as.integer(h_n_coh[[h_idx]])
      st$total_weight <- as.numeric(h_tot_w[[h_idx]])
      es_list[[h_idx]] <- st
    }

    att_ov <- NULL
    if (length(post_cols) > 0L) {
      if (!use_full_if) {
        var_ov <- as.numeric(crossprod(w_att, v_raw %*% w_att))
        se_ov <- sqrt(max(var_ov, 0.0))
      } else {
        se_ov <- sqrt(max(c_dof * sum(psi_att_full^2), 0.0))
      }
      att_ov <- infer_stats_t(att_overall_est, se_ov, df_t, crit)
    }

    att_eq <- NULL
    if (length(post_h_idx) > 0L) {
      est_eq <- mean(nu_hat[post_h_idx])
      if (!use_full_if) {
        w_eq <- numeric(n_h)
        w_eq[post_h_idx] <- 1.0 / length(post_h_idx)
        se_eq <- sqrt(max(as.numeric(crossprod(w_eq, vcov_mat %*% w_eq)), 0.0))
      } else {
        psi_eq <- rowMeans(psi_full[, post_h_idx, drop = FALSE])
        se_eq <- sqrt(max(c_dof * sum(psi_eq^2), 0.0))
      }
      att_eq <- infer_stats_t(est_eq, se_eq, df_t, crit)
    }

    out <- list(
      applicable = TRUE,
      ref_periods = jvec(as.integer(ref_period)),
      att_overall = att_ov,
      att_equal_horizon = att_eq,
      event_study = jarr(es_list),
      vcov = vcov_mat,
      diagnostics = list(
        n_obs = as.integer(m_est),
        n_units = as.integer(n_units_est),
        n_periods = as.integer(n_periods_est),
        n_clusters = as.integer(n_clusters_est),
        n_always_treated_dropped = n_always_dropped,
        n_post_control_obs_dropped = n_post_ctrl_dropped,
        control_cohort_used = if (is.null(ctrl_coh)) NULL else as.integer(ctrl_coh),
        n_fe_components = as.integer(n_comp),
        absorbed_fe_dof = d_fe,
        non_nested_fe_dof = non_nested_fe_dof,
        design_rank = as.integer(n_kept),
        dof_scale_factor = as.numeric(c_dof),
        n_dropped_cells = n_dropped_cells
      )
    )

    if (include_cells) {
      param_se <- sqrt(pmax(diag(v_raw), 0.0))
      cells_out <- vector("list", n_kept)
      for (k_i in seq_len(n_kept)) {
        cells_out[[k_i]] <- list(
          cohort = as.integer(cell_coh[[k_i]]),
          event_time = as.integer(cell_rel[[k_i]]),
          estimate = as.numeric(beta_kept[[k_i]]),
          std_error = as.numeric(param_se[[k_i]]),
          cohort_share = as.numeric(cell_share[[k_i]]),
          cell_weight = as.numeric(cell_weight[[k_i]]),
          n_obs = as.integer(cell_n_obs[[k_i]])
        )
      }
      out$cohort_cells <- jarr(cells_out)
    }
    out
  }

  if (single_variant) {
    return(list(
      applicable = TRUE,
      plug_in_nested = build_variant("nested", FALSE, FALSE)
    ))
  }

  list(
    applicable = TRUE,
    plug_in_nested = build_variant("nested", FALSE, TRUE),
    plug_in_full = build_variant("full", FALSE, FALSE),
    full_if_nested = build_variant("nested", TRUE, FALSE),
    plug_in_asymptotic = build_variant("asym", FALSE, FALSE)
  )
}

# ============================================================================
# 2. de Chaisemartin & D'Haultfoeuille (2020/2024) DID_M & DID_l
# ============================================================================

build_dcdh_grid <- function(panel, tol = 1e-12) {
  n_u <- panel$n_units
  n_t <- panel$n_periods
  u_idx <- panel$unit_idx
  t_idx <- panel$time_idx
  d_raw <- panel$treatment
  d_norm <- ifelse(d_raw == 0.0, 0.0, d_raw)

  sorted_d <- sort(d_norm)
  levels <- numeric(0L)
  for (val in sorted_d) {
    if (length(levels) == 0L || abs(val - levels[[length(levels)]]) > tol) {
      levels <- c(levels, val)
    }
  }
  n_lvl <- length(levels)

  obs_lvl <- integer(length(d_norm))
  for (i in seq_along(d_norm)) {
    diffs <- abs(d_norm[[i]] - levels)
    obs_lvl[[i]] <- which.min(diffs)
  }

  obs_mask <- matrix(FALSE, nrow = n_u, ncol = n_t)
  y_grid <- matrix(0.0, nrow = n_u, ncol = n_t)
  d_val_grid <- matrix(0.0, nrow = n_u, ncol = n_t)
  d_lvl_grid <- matrix(-1L, nrow = n_u, ncol = n_t)
  w_grid <- matrix(0.0, nrow = n_u, ncol = n_t)
  c_grid <- matrix(-1L, nrow = n_u, ncol = n_t)

  idx_mat <- cbind(u_idx, t_idx)
  obs_mask[idx_mat] <- TRUE
  y_grid[idx_mat] <- panel$outcome
  d_val_grid[idx_mat] <- d_raw
  d_lvl_grid[idx_mat] <- obs_lvl
  w_grid[idx_mat] <- panel$weights
  c_grid[idx_mat] <- panel$cluster_idx

  d0_lvl <- rep(-1L, n_u)
  d0_val <- numeric(n_u)
  first_sw <- rep(as.integer(n_t + 10L), n_u)
  sw_sign <- numeric(n_u)
  n_multi <- 0L

  for (u in seq_len(n_u)) {
    ts <- which(obs_mask[u, ])
    if (length(ts) == 0L) next
    base_lvl <- d_lvl_grid[u, ts[[1L]]]
    base_val <- levels[[base_lvl]]
    d0_lvl[[u]] <- base_lvl
    d0_val[[u]] <- base_val
    prev_lvl <- base_lvl
    switches <- 0L
    if (length(ts) >= 2L) {
      for (tt in ts[-1L]) {
        cur <- d_lvl_grid[u, tt]
        if (cur != prev_lvl) {
          switches <- switches + 1L
          prev_lvl <- cur
        }
        if (first_sw[[u]] > n_t && cur != base_lvl) {
          first_sw[[u]] <- as.integer(tt)
          sw_sign[[u]] <- if (levels[[cur]] > base_val) 1.0 else -1.0
        }
      }
    }
    if (switches >= 2L) n_multi <- n_multi + 1L
  }

  list(
    n_units = n_u,
    n_periods = n_t,
    n_clusters = panel$n_clusters,
    n_levels = as.integer(n_lvl),
    obs = obs_mask,
    y = y_grid,
    d_val = d_val_grid,
    d_lvl = d_lvl_grid,
    w = w_grid,
    c = c_grid,
    d0_lvl = d0_lvl,
    d0_val = d0_val,
    first_sw = first_sw,
    sw_sign = sw_sign,
    n_never = as.integer(sum(first_sw > n_t)),
    n_join = as.integer(sum(sw_sign > 0.0)),
    n_leave = as.integer(sum(sw_sign < 0.0)),
    n_multi = as.integer(n_multi)
  )
}

normal_ci_p <- function(est, se, z_crit) {
  ci_lo <- est - z_crit * se
  ci_hi <- est + z_crit * se
  if (se <= 0.0 || !is.finite(se)) {
    p_val <- if (est == 0.0) 1.0 else 0.0
  } else {
    p_val <- min(max(2.0 * pnorm(-abs(est / se)), 0.0), 1.0)
  }
  list(ci_lo = as.numeric(ci_lo), ci_hi = as.numeric(ci_hi), p_val = as.numeric(p_val))
}

agg_by_cluster <- function(vals, cl, n_cl) {
  rowsum_vec_full(vals, cl, n_cl)
}

eval_did_m_grid <- function(grid, is_placebo) {
  n_t <- grid$n_periods
  n_lvl <- grid$n_levels
  n_cl <- grid$n_clusters
  start_s <- if (is_placebo) 3L else 2L
  if (n_t < start_s) return(NULL)

  obs <- grid$obs
  y <- grid$y
  d_lvl <- grid$d_lvl
  d_val <- grid$d_val
  w <- grid$w
  cl_mat <- grid$c

  u_plus <- 0.0; v_plus <- 0.0
  u_minus <- 0.0; v_minus <- 0.0
  w_plus_tot <- 0.0; w_minus_tot <- 0.0
  n_sw_tot <- 0L; n_st_tot <- 0L
  cell_records <- list()

  for (s in start_s:n_t) {
    valid <- obs[, s] & obs[, s - 1L]
    if (is_placebo) {
      valid <- valid & obs[, s - 2L] & (d_lvl[, s - 2L] == d_lvl[, s - 1L])
      dy <- y[, s - 1L] - y[, s - 2L]
    } else {
      dy <- y[, s] - y[, s - 1L]
    }
    if (!any(valid)) next

    dp <- d_lvl[, s - 1L]
    dc <- d_lvl[, s]
    ws <- w[, s]
    cs <- cl_mat[, s]
    dd_raw <- d_val[, s] - d_val[, s - 1L]

    for (d in seq_len(n_lvl)) {
      in_d <- valid & (dp == d)
      if (!any(in_d)) next
      m0 <- in_d & (dc == d)
      mp <- in_d & (dc > d)
      mm <- in_d & (dc < d)
      n0 <- sum(ws[m0])
      if (n0 <= 0.0) next
      np_d <- sum(ws[mp])
      ddp_d <- sum(ws[mp] * dd_raw[mp])
      nm_d <- sum(ws[mm])
      ddm_d <- sum(ws[mm] * (-dd_raw[mm]))
      has_p <- (np_d > 0.0) && (ddp_d > 0.0)
      has_m <- (nm_d > 0.0) && (ddm_d > 0.0)
      if (!has_p && !has_m) next

      mean_dy0 <- sum(ws[m0] * dy[m0]) / n0
      n_st_tot <- n_st_tot + sum(m0)
      if (has_p) {
        mean_dyp <- sum(ws[mp] * dy[mp]) / np_d
        u_plus <- u_plus + np_d * (mean_dyp - mean_dy0)
        v_plus <- v_plus + ddp_d
        w_plus_tot <- w_plus_tot + np_d
        n_sw_tot <- n_sw_tot + sum(mp)
      }
      if (has_m) {
        mean_dym <- sum(ws[mm] * dy[mm]) / nm_d
        u_minus <- u_minus + nm_d * (mean_dy0 - mean_dym)
        v_minus <- v_minus + ddm_d
        w_minus_tot <- w_minus_tot + nm_d
        n_sw_tot <- n_sw_tot + sum(mm)
      }
      cell_records[[length(cell_records) + 1L]] <- list(
        idx0 = which(m0),
        idxp = if (has_p) which(mp) else integer(0L),
        idxm = if (has_m) which(mm) else integer(0L),
        dy = dy,
        dd_raw = dd_raw,
        mean_dy0 = mean_dy0,
        n0 = n0,
        np_d = if (has_p) np_d else 0.0,
        nm_d = if (has_m) nm_d else 0.0,
        ws = ws,
        cs = cs
      )
    }
  }

  v_tot <- v_plus + v_minus
  if (v_tot <= 0.0) return(NULL)
  est <- (u_plus + u_minus) / v_tot
  j_est <- if (v_plus > 0.0) u_plus / v_plus else NULL
  l_est <- if (v_minus > 0.0) u_minus / v_minus else NULL

  psi <- numeric(n_cl)
  prep_cells <- vector("list", length(cell_records))
  for (k in seq_along(cell_records)) {
    rec <- cell_records[[k]]
    idx0 <- rec$idx0; idxp <- rec$idxp; idxm <- rec$idxm
    ws <- rec$ws; cs <- rec$cs; dy <- rec$dy; dd_raw <- rec$dd_raw
    if (length(idx0) > 0L) {
      c0 <- (ws[idx0] / v_tot) * ((rec$nm_d - rec$np_d) / rec$n0) * (dy[idx0] - rec$mean_dy0)
      psi <- psi + agg_by_cluster(c0, cs[idx0], n_cl)
    }
    if (length(idxp) > 0L) {
      cp <- (ws[idxp] / v_tot) * ((dy[idxp] - rec$mean_dy0) - est * dd_raw[idxp])
      psi <- psi + agg_by_cluster(cp, cs[idxp], n_cl)
    }
    if (length(idxm) > 0L) {
      cm <- (ws[idxm] / v_tot) * ((rec$mean_dy0 - dy[idxm]) - est * (-dd_raw[idxm]))
      psi <- psi + agg_by_cluster(cm, cs[idxm], n_cl)
    }
    # Pre-aggregate per-cluster sufficient stats for O(G*B) bootstrap!
    prep_cells[[k]] <- list(
      gw0 = agg_by_cluster(ws[idx0], cs[idx0], n_cl),
      gdy0 = agg_by_cluster(ws[idx0] * dy[idx0], cs[idx0], n_cl),
      has_p = length(idxp) > 0L,
      gwp = if (length(idxp) > 0L) agg_by_cluster(ws[idxp], cs[idxp], n_cl) else NULL,
      gdyp = if (length(idxp) > 0L) agg_by_cluster(ws[idxp] * dy[idxp], cs[idxp], n_cl) else NULL,
      gddp = if (length(idxp) > 0L) agg_by_cluster(ws[idxp] * dd_raw[idxp], cs[idxp], n_cl) else NULL,
      has_m = length(idxm) > 0L,
      gwm = if (length(idxm) > 0L) agg_by_cluster(ws[idxm], cs[idxm], n_cl) else NULL,
      gdym = if (length(idxm) > 0L) agg_by_cluster(ws[idxm] * dy[idxm], cs[idxm], n_cl) else NULL,
      gddm = if (length(idxm) > 0L) agg_by_cluster(ws[idxm] * (-dd_raw[idxm]), cs[idxm], n_cl) else NULL
    )
  }

  list(
    estimate = as.numeric(est),
    joiners_estimate = if (is.null(j_est)) NULL else as.numeric(j_est),
    leavers_estimate = if (is.null(l_est)) NULL else as.numeric(l_est),
    total_switcher_weight = as.numeric(w_plus_tot + w_minus_tot),
    joiner_weight = as.numeric(w_plus_tot),
    leaver_weight = as.numeric(w_minus_tot),
    n_switchers = as.integer(n_sw_tot),
    n_stayers = as.integer(n_st_tot),
    psi = psi,
    prep_cells = prep_cells
  )
}

eval_did_horizon_grid <- function(grid, horizon, is_placebo) {
  n_t <- grid$n_periods
  n_lvl <- grid$n_levels
  n_cl <- grid$n_clusters
  if (horizon == 0L || n_t <= horizon) return(NULL)
  f_start <- if (is_placebo) as.integer(2L + horizon) else 2L
  f_end <- as.integer(n_t - horizon + 1L)
  if (f_start > f_end) return(NULL)

  obs <- grid$obs
  y <- grid$y
  w <- grid$w
  cl_mat <- grid$c
  d_val <- grid$d_val
  d0_lvl <- grid$d0_lvl
  d0_val <- grid$d0_val
  first_sw <- grid$first_sw
  sw_sign <- grid$sw_sign

  sw_num <- 0.0; n_ell <- 0.0
  inst_sum <- 0.0; cum_sum <- 0.0
  n_sw <- 0L; n_join <- 0L; n_leave <- 0L
  prep_cells <- list()
  sw_chunks <- list()
  ct_chunks <- list()

  for (f in f_start:f_end) {
    base_t <- f - 1L
    target_t <- if (is_placebo) (f - 1L - horizon) else (f - 1L + horizon)
    ctrl_cutoff <- f - 1L + horizon
    wt_t <- if (is_placebo) base_t else target_t

    valid <- obs[, base_t] & obs[, target_t] & (d0_lvl >= 1L)
    is_sw <- valid & (first_sw == f)
    if (is_placebo) {
      is_sw <- is_sw & obs[, f - 1L + horizon]
    }
    is_ct <- valid & (first_sw > ctrl_cutoff)

    dy <- y[, target_t] - y[, base_t]
    wf <- w[, wt_t]
    cf <- cl_mat[, wt_t]

    for (d in seq_len(n_lvl)) {
      msw <- which(is_sw & (d0_lvl == d))
      mct <- which(is_ct & (d0_lvl == d))
      if (length(msw) == 0L || length(mct) == 0L) next
      n0 <- sum(wf[mct])
      if (n0 <= 0.0) next
      mean_dy0 <- sum(wf[mct] * dy[mct]) / n0
      signs <- sw_sign[msw]
      w_sw <- wf[msw]
      dy_sw <- dy[msw]
      did_i <- signs * (dy_sw - mean_dy0)

      sw_num <- sw_num + sum(w_sw * did_i)
      n_ell <- n_ell + sum(w_sw)
      n_s_signed <- sum(w_sw * signs)
      n_sw <- n_sw + length(msw)
      n_join <- n_join + sum(signs > 0.0)
      n_leave <- n_leave + sum(signs < 0.0)

      if (!is_placebo) {
        inst_d <- signs * (d_val[msw, target_t] - d0_val[msw])
        inst_sum <- inst_sum + sum(w_sw * inst_d)
        cum_d <- numeric(length(msw))
        for (m_step in seq_len(horizon)) {
          t_m <- f - 1L + m_step
          pres <- obs[msw, t_m]
          if (any(pres)) {
            cum_d[pres] <- cum_d[pres] + signs[pres] * (d_val[msw[pres], t_m] - d0_val[msw[pres]])
          }
        }
        cum_sum <- cum_sum + sum(w_sw * cum_d)
      }

      idx_k <- length(prep_cells) + 1L
      sw_chunks[[idx_k]] <- list(cl = cf[msw], w = w_sw, did = did_i)
      ct_chunks[[idx_k]] <- list(cl = cf[mct], w = wf[mct], dy = dy[mct],
                                 mean_dy0 = mean_dy0, n_s_signed = n_s_signed, n0 = n0)
      prep_cells[[idx_k]] <- list(
        gw_ct = agg_by_cluster(wf[mct], cf[mct], n_cl),
        gdy_ct = agg_by_cluster(wf[mct] * dy[mct], cf[mct], n_cl),
        gw_sw = agg_by_cluster(w_sw, cf[msw], n_cl),
        gws_sw = agg_by_cluster(w_sw * signs, cf[msw], n_cl),
        gwsdy_sw = agg_by_cluster(w_sw * signs * dy_sw, cf[msw], n_cl)
      )
    }
  }

  if (n_ell <= 0.0 || n_sw == 0L) return(NULL)
  est <- sw_num / n_ell
  psi <- numeric(n_cl)
  for (k in seq_along(sw_chunks)) {
    sc <- sw_chunks[[k]]
    cc <- ct_chunks[[k]]
    psi <- psi + agg_by_cluster((sc$w / n_ell) * (sc$did - est), sc$cl, n_cl)
    psi <- psi + agg_by_cluster(-(cc$w / n_ell) * (cc$n_s_signed / cc$n0) * (cc$dy - cc$mean_dy0),
                                cc$cl, n_cl)
  }

  list(
    horizon = as.integer(horizon),
    event_time = as.integer(if (is_placebo) (-1L - horizon) else (horizon - 1L)),
    is_placebo = is_placebo,
    estimate = as.numeric(est),
    mean_instantaneous_dose = if (!is_placebo) as.numeric(inst_sum / n_ell) else 0.0,
    mean_cumulative_dose = if (!is_placebo) as.numeric(cum_sum / n_ell) else 0.0,
    n_switchers = as.integer(n_sw),
    n_joiners = as.integer(n_join),
    n_leavers = as.integer(n_leave),
    total_switcher_weight = as.numeric(n_ell),
    psi = psi,
    prep_cells = prep_cells
  )
}

boot_did_m_vec <- function(prep_cells, mult_mat) {
  b_reps <- ncol(mult_mat)
  u_tot <- numeric(b_reps)
  v_tot <- numeric(b_reps)
  for (cell in prep_cells) {
    n0 <- as.numeric(crossprod(mult_mat, cell$gw0))
    dy0_sum <- as.numeric(crossprod(mult_mat, cell$gdy0))
    ok0 <- n0 > 0.0
    mean_dy0 <- numeric(b_reps)
    mean_dy0[ok0] <- dy0_sum[ok0] / n0[ok0]
    if (cell$has_p) {
      np_b <- as.numeric(crossprod(mult_mat, cell$gwp))
      ddp_b <- as.numeric(crossprod(mult_mat, cell$gddp))
      dyp_b <- as.numeric(crossprod(mult_mat, cell$gdyp))
      okp <- ok0 & (np_b > 0.0) & (ddp_b > 0.0)
      u_tot[okp] <- u_tot[okp] + np_b[okp] * (dyp_b[okp] / np_b[okp] - mean_dy0[okp])
      v_tot[okp] <- v_tot[okp] + ddp_b[okp]
    }
    if (cell$has_m) {
      nm_b <- as.numeric(crossprod(mult_mat, cell$gwm))
      ddm_b <- as.numeric(crossprod(mult_mat, cell$gddm))
      dym_b <- as.numeric(crossprod(mult_mat, cell$gdym))
      okm <- ok0 & (nm_b > 0.0) & (ddm_b > 0.0)
      u_tot[okm] <- u_tot[okm] + nm_b[okm] * (mean_dy0[okm] - dym_b[okm] / nm_b[okm])
      v_tot[okm] <- v_tot[okm] + ddm_b[okm]
    }
  }
  out <- rep(NA_real_, b_reps)
  ok <- v_tot > 0.0
  out[ok] <- u_tot[ok] / v_tot[ok]
  out
}

boot_horizon_vec <- function(prep_cells, mult_mat) {
  b_reps <- ncol(mult_mat)
  num <- numeric(b_reps)
  den <- numeric(b_reps)
  for (cell in prep_cells) {
    n0 <- as.numeric(crossprod(mult_mat, cell$gw_ct))
    ok <- n0 > 0.0
    mean_dy0 <- numeric(b_reps)
    mean_dy0[ok] <- as.numeric(crossprod(mult_mat, cell$gdy_ct))[ok] / n0[ok]
    t1 <- as.numeric(crossprod(mult_mat, cell$gwsdy_sw))
    t2 <- as.numeric(crossprod(mult_mat, cell$gws_sw)) * mean_dy0
    num[ok] <- num[ok] + (t1[ok] - t2[ok])
    den[ok] <- den[ok] + as.numeric(crossprod(mult_mat, cell$gw_sw))[ok]
  }
  out <- rep(NA_real_, b_reps)
  ok <- den > 0.0
  out[ok] <- num[ok] / den[ok]
  out
}

estimate_dcdh <- function(panel, n_dynamic = 4L, n_placebo = 3L,
                          bootstrap_reps = 200L, seed = 42L, alpha = 0.05) {
  grid <- build_dcdh_grid(panel)
  n_cl <- grid$n_clusters
  c_cl <- as.numeric(n_cl) / as.numeric(n_cl - 1L)
  z_crit <- qnorm(1.0 - 0.5 * alpha)

  dm <- eval_did_m_grid(grid, FALSE)
  if (is.null(dm)) stop("No valid matched switchers for DID_M")
  dm_pl <- eval_did_m_grid(grid, TRUE)

  placebos <- list()
  for (h in seq.int(n_placebo, 1L, by = -1L)) {
    ev <- eval_did_horizon_grid(grid, as.integer(h), TRUE)
    if (!is.null(ev)) placebos[[length(placebos) + 1L]] <- ev
  }
  dynamics <- list()
  for (h in seq_len(n_dynamic)) {
    ev <- eval_did_horizon_grid(grid, as.integer(h), FALSE)
    if (!is.null(ev)) dynamics[[length(dynamics) + 1L]] <- ev
  }

  all_h <- c(placebos, dynamics)
  n_pl <- length(placebos)
  q_tot <- length(all_h)
  psi_mat <- if (q_tot > 0L) {
    do.call(cbind, lapply(all_h, function(e) e$psi))
  } else {
    matrix(0.0, nrow = n_cl, ncol = 0L)
  }
  vcov_ana <- c_cl * crossprod(psi_mat)
  vcov_ana <- 0.5 * (vcov_ana + t(vcov_ana))
  if (q_tot > 0L) diag(vcov_ana) <- pmax(diag(vcov_ana), 0.0)

  run_boot <- bootstrap_reps >= 2L
  boot_dm <- numeric(0L)
  boot_dm_pl <- numeric(0L)
  boot_joint <- matrix(NA_real_, nrow = q_tot, ncol = 0L)
  vcov_boot <- NULL

  if (run_boot) {
    set.seed(seed)
    mult_mat <- matrix(0.0, nrow = n_cl, ncol = bootstrap_reps)
    for (b in seq_len(bootstrap_reps)) {
      draws <- sample.int(n_cl, n_cl, replace = TRUE)
      mult_mat[, b] <- as.numeric(tabulate(draws, nbins = n_cl))
    }
    boot_dm <- boot_did_m_vec(dm$prep_cells, mult_mat)
    if (!is.null(dm_pl)) boot_dm_pl <- boot_did_m_vec(dm_pl$prep_cells, mult_mat)
    boot_joint <- matrix(NA_real_, nrow = q_tot, ncol = bootstrap_reps)
    for (q in seq_len(q_tot)) {
      boot_joint[q, ] <- boot_horizon_vec(all_h[[q]]$prep_cells, mult_mat)
    }
    vcov_boot <- matrix(0.0, nrow = q_tot, ncol = q_tot)
    for (i in seq_len(q_tot)) {
      for (j in i:q_tot) {
        ok <- is.finite(boot_joint[i, ]) & is.finite(boot_joint[j, ])
        if (sum(ok) >= 2L) {
          cov_ij <- cov(boot_joint[i, ok], boot_joint[j, ok])
          if (i == j) cov_ij <- max(cov_ij, 0.0)
          vcov_boot[i, j] <- cov_ij
          vcov_boot[j, i] <- cov_ij
        }
      }
    }
  }

  boot_stats <- function(arr) {
    vals <- arr[is.finite(arr)]
    n_v <- length(vals)
    if (n_v < 2L) return(list(se = NULL, pci = NULL, n_valid = as.integer(n_v)))
    se_b <- as.numeric(sd(vals))
    lo <- as.numeric(quantile(vals, probs = 0.5 * alpha, type = 7, names = FALSE))
    hi <- as.numeric(quantile(vals, probs = 1.0 - 0.5 * alpha, type = 7, names = FALSE))
    list(se = se_b, pci = jvec(c(lo, hi)), n_valid = as.integer(n_v))
  }

  pack_static <- function(ev, b_arr) {
    se_ana <- sqrt(max(c_cl * sum(ev$psi^2), 0.0))
    bs <- if (run_boot) boot_stats(b_arr) else list(se = NULL, pci = NULL, n_valid = 0L)
    primary_se <- if (run_boot && !is.null(bs$se)) bs$se else se_ana
    ci <- normal_ci_p(ev$estimate, primary_se, z_crit)
    list(
      estimate = ev$estimate,
      se_analytical = as.numeric(se_ana),
      se_bootstrap = bs$se,
      joiners_estimate = ev$joiners_estimate,
      leavers_estimate = ev$leavers_estimate,
      ci_lower = ci$ci_lo,
      ci_upper = ci$ci_hi,
      p_value = ci$p_val,
      bootstrap_percentile_ci = bs$pci,
      total_switcher_weight = ev$total_switcher_weight,
      joiner_weight = ev$joiner_weight,
      leaver_weight = ev$leaver_weight,
      n_switchers = ev$n_switchers,
      n_stayers = ev$n_stayers,
      n_valid_bootstrap_draws = bs$n_valid
    )
  }

  pack_horizon <- function(q_idx, ev) {
    se_ana <- sqrt(max(vcov_ana[q_idx, q_idx], 0.0))
    bs <- if (run_boot) boot_stats(boot_joint[q_idx, ]) else list(se = NULL, pci = NULL, n_valid = 0L)
    primary_se <- if (run_boot && !is.null(bs$se)) bs$se else se_ana
    ci <- normal_ci_p(ev$estimate, primary_se, z_crit)
    norm_est <- if (!ev$is_placebo && abs(ev$mean_cumulative_dose) > 1e-12) {
      as.numeric(ev$estimate / ev$mean_cumulative_dose)
    } else {
      NULL
    }
    list(
      horizon = ev$horizon,
      event_time = ev$event_time,
      is_placebo = ev$is_placebo,
      estimate = ev$estimate,
      normalized_estimate = norm_est,
      mean_instantaneous_dose = ev$mean_instantaneous_dose,
      mean_cumulative_dose = ev$mean_cumulative_dose,
      se_analytical = as.numeric(se_ana),
      se_bootstrap = bs$se,
      ci_lower = ci$ci_lo,
      ci_upper = ci$ci_hi,
      p_value = ci$p_val,
      bootstrap_percentile_ci = bs$pci,
      n_switchers = ev$n_switchers,
      n_joiners = ev$n_joiners,
      n_leavers = ev$n_leavers,
      total_switcher_weight = ev$total_switcher_weight,
      n_valid_bootstrap_draws = bs$n_valid
    )
  }

  wald_ana <- NULL
  if (n_pl >= 1L) {
    b_pl <- vapply(placebos, function(e) e$estimate, numeric(1L))
    sub_ana <- vcov_ana[seq_len(n_pl), seq_len(n_pl), drop = FALSE]
    ch <- tryCatch(chol(sub_ana), error = function(e) NULL)
    if (!is.null(ch)) {
      z_w <- backsolve(ch, b_pl, transpose = TRUE)
      stat_w <- max(sum(z_w^2), 0.0)
      wald_ana <- list(
        statistic = as.numeric(stat_w),
        df = as.integer(n_pl),
        p_value = as.numeric(pchisq(stat_w, df = n_pl, lower.tail = FALSE))
      )
    }
  }

  pl_out <- lapply(seq_len(n_pl), function(i) pack_horizon(i, placebos[[i]]))
  dy_out <- lapply(seq_along(dynamics), function(j) pack_horizon(n_pl + j, dynamics[[j]]))

  list(
    applicable = TRUE,
    did_m = pack_static(dm, boot_dm),
    did_m_placebo = if (!is.null(dm_pl)) pack_static(dm_pl, boot_dm_pl) else NULL,
    placebos = jarr(pl_out),
    dynamic = jarr(dy_out),
    joint_placebo_test_analytical = wald_ana,
    vcov_analytical = vcov_ana,
    vcov_bootstrap = vcov_boot,
    diagnostics = list(
      n_obs = panel$n_obs,
      n_units = grid$n_units,
      n_periods = grid$n_periods,
      n_clusters = grid$n_clusters,
      n_treatment_levels = grid$n_levels,
      n_never_switchers = grid$n_never,
      n_first_switch_joiners = grid$n_join,
      n_first_switch_leavers = grid$n_leave,
      n_multi_switch_units = grid$n_multi,
      bootstrap_reps = as.integer(if (run_boot) bootstrap_reps else 0L)
    )
  )
}

# ============================================================================
# 3. Pure-R Two-Phase Simplex LP Solver (Zero External LP Packages)
# ============================================================================
#
# Solves standard-form LP:
#   min_{x >= 0} c^T x  subject to  A x = b
# Returns list(status, x, fun):
#   status = 0L (optimal), 2L (infeasible), 3L (unbounded)

simplex_phase_loop <- function(tab, basis, n_vars, max_iter = 2000L, tol = 1e-11) {
  m <- nrow(tab) - 1L
  rhs_col <- ncol(tab)
  obj_row <- m + 1L
  deg_count <- 0L
  use_bland <- FALSE

  for (iter in seq_len(max_iter)) {
    rc <- tab[obj_row, seq_len(n_vars)]
    neg <- which(rc < -tol)
    if (length(neg) == 0L) {
      return(list(status = 0L, tab = tab, basis = basis))
    }
    if (use_bland) {
      q <- neg[[1L]]
    } else {
      q <- neg[[which.min(rc[neg])]]
    }
    col_q <- tab[seq_len(m), q]
    piv_rows <- which(col_q > 1e-11)
    if (length(piv_rows) == 0L) {
      return(list(status = 3L, tab = tab, basis = basis))
    }
    ratios <- pmax(tab[piv_rows, rhs_col], 0.0) / col_q[piv_rows]
    min_r <- min(ratios)
    if (min_r <= 1e-13) {
      deg_count <- deg_count + 1L
      if (deg_count >= 8L) use_bland <- TRUE
    } else {
      deg_count <- 0L
    }
    if (use_bland) {
      tied <- piv_rows[ratios <= min_r + 1e-12 * max(1.0, abs(min_r))]
      p <- tied[[which.min(basis[tied])]]
    } else {
      p <- piv_rows[[which.min(ratios)]]
    }

    piv_val <- tab[p, q]
    piv_row <- tab[p, ] / piv_val
    tab[p, ] <- piv_row
    col_vec <- tab[, q]
    col_vec[p] <- 0.0
    nz <- which(abs(col_vec) > 0.0)
    if (length(nz) > 0L) {
      tab[nz, ] <- tab[nz, , drop = FALSE] - outer(col_vec[nz], piv_row)
    }
    tab[p, q] <- 1.0
    tab[nz, q] <- 0.0
    basis[[p]] <- q
  }
  stop("Two-phase simplex exceeded maximum iterations")
}

# Build a Phase I feasible basis for A x = b, x >= 0 once so repeated solves
# (e.g. ARP MC draws and bisection grid) jump straight into Phase II.
std_lp_build_feasible_basis <- function(A, b, feas_tol = 1e-9) {
  m <- nrow(A)
  n <- ncol(A)
  if (m == 0L) {
    return(list(feasible = TRUE, tab = matrix(0.0, 0L, n + 1L), basis = integer(0L)))
  }

  A_s <- A
  b_s <- b
  for (i in seq_len(m)) {
    if (b_s[[i]] < 0.0) {
      A_s[i, ] <- -A_s[i, ]
      b_s[[i]] <- -b_s[[i]]
    }
    rscale <- max(abs(A_s[i, ]))
    if (rscale > 0.0) {
      A_s[i, ] <- A_s[i, ] / rscale
      b_s[[i]] <- b_s[[i]] / rscale
    }
  }

  # Phase I tableau: [A_s | I_m | b_s] with objective row minimizing sum(artificials).
  tab1 <- matrix(0.0, nrow = m + 1L, ncol = n + m + 1L)
  tab1[seq_len(m), seq_len(n)] <- A_s
  tab1[cbind(seq_len(m), n + seq_len(m))] <- 1.0
  tab1[seq_len(m), n + m + 1L] <- b_s
  tab1[m + 1L, seq_len(n)] <- -colSums(A_s)
  tab1[m + 1L, n + m + 1L] <- -sum(b_s)
  basis <- as.integer(n + seq_len(m))

  p1 <- simplex_phase_loop(tab1, basis, n + m, max_iter = 2000L, tol = 1e-11)
  if (p1$status != 0L) return(list(feasible = FALSE))
  tab1 <- p1$tab
  basis <- p1$basis
  rhs_col <- n + m + 1L
  w_opt <- -tab1[m + 1L, rhs_col]
  if (w_opt > feas_tol * (1.0 + max(abs(b_s)))) {
    return(list(feasible = FALSE))
  }

  # Drive out remaining artificial variables or drop linearly dependent rows.
  keep_rows <- seq_len(m)
  art_rows <- which(basis > n)
  drop_rows <- integer(0L)
  for (p in art_rows) {
    cand <- which(abs(tab1[p, seq_len(n)]) > 1e-10)
    if (length(cand) > 0L) {
      q <- cand[[which.max(abs(tab1[p, cand]))]]
      piv_row <- tab1[p, ] / tab1[p, q]
      tab1[p, ] <- piv_row
      col_vec <- tab1[, q]
      col_vec[p] <- 0.0
      nz <- which(abs(col_vec) > 0.0)
      if (length(nz) > 0L) {
        tab1[nz, ] <- tab1[nz, , drop = FALSE] - outer(col_vec[nz], piv_row)
      }
      tab1[p, q] <- 1.0
      tab1[nz, q] <- 0.0
      basis[[p]] <- q
    } else {
      drop_rows <- c(drop_rows, p)
    }
  }
  if (length(drop_rows) > 0L) {
    keep_rows <- setdiff(keep_rows, drop_rows)
  }

  m2 <- length(keep_rows)
  tab2_base <- matrix(0.0, nrow = m2, ncol = n + 1L)
  if (m2 > 0L) {
    tab2_base[, seq_len(n)] <- tab1[keep_rows, seq_len(n), drop = FALSE]
    tab2_base[, n + 1L] <- pmax(tab1[keep_rows, rhs_col], 0.0)
  }
  list(feasible = TRUE, tab = tab2_base, basis = basis[keep_rows])
}

std_lp_solve_from_basis <- function(feas_obj, cost) {
  if (!feas_obj$feasible) return(list(status = 2L))
  n <- length(cost)
  m2 <- nrow(feas_obj$tab)
  if (m2 == 0L) {
    if (any(cost < -1e-12)) return(list(status = 3L))
    return(list(status = 0L, x = numeric(n), fun = 0.0))
  }

  c_scale <- max(abs(cost))
  c_s <- if (c_scale > 0.0) cost / c_scale else cost

  tab2 <- matrix(0.0, nrow = m2 + 1L, ncol = n + 1L)
  tab2[seq_len(m2), ] <- feas_obj$tab
  obj_row <- c(c_s, 0.0)
  basis <- feas_obj$basis
  for (p in seq_len(m2)) {
    q <- basis[[p]]
    cq <- obj_row[[q]]
    if (abs(cq) > 0.0) {
      obj_row <- obj_row - cq * tab2[p, ]
    }
  }
  tab2[m2 + 1L, ] <- obj_row

  p2 <- simplex_phase_loop(tab2, basis, n, max_iter = 2000L, tol = 1e-11)
  if (p2$status != 0L) return(list(status = p2$status))

  x <- numeric(n)
  x[p2$basis] <- pmax(p2$tab[seq_len(m2), n + 1L], 0.0)
  list(status = 0L, x = x, fun = sum(cost * x))
}

std_lp_min <- function(cost, A, b, feas_tol = 1e-9) {
  feas <- std_lp_build_feasible_basis(A, b, feas_tol = feas_tol)
  std_lp_solve_from_basis(feas, cost)
}

# Solve free-variable inequality LP:
#   min_{x in R^d} c^T x  subject to  A_ub x <= b_ub
# Uses the compact dual standard form (d equality rows, m non-negative vars):
#   min_{u >= 0} b_ub^T u  subject to  A_ub^T u = -c
primal_ineq_lp_min <- function(c_vec, A_ub, b_ub, assume_feasible = FALSE) {
  dual_res <- std_lp_min(cost = b_ub, A = t(A_ub), b = -c_vec)
  if (dual_res$status == 0L) {
    return(list(status = 0L, fun = -dual_res$fun))
  }
  if (dual_res$status == 3L) {
    # Dual unbounded => primal infeasible.
    return(list(status = 2L))
  }
  # Dual infeasible => primal is either unbounded (if feasible) or infeasible.
  if (assume_feasible) {
    return(list(status = 3L))
  }
  d <- length(c_vec)
  m <- nrow(A_ub)
  A_feas <- cbind(A_ub, -A_ub, diag(1.0, nrow = m))
  f_res <- std_lp_build_feasible_basis(A_feas, b_ub)
  if (f_res$feasible) list(status = 3L) else list(status = 2L)
}

# ============================================================================
# 4. Rambachan & Roth (2023) HonestDiD Sensitivity Analysis
# ============================================================================

extract_honest_window_from_sunab <- function(sa_variant, max_pre = 3L, max_post = 3L) {
  ref_t <- as.integer(sa_variant$ref_periods[[1L]])
  es <- sa_variant$event_study
  ev_times <- vapply(es, function(r) r$event_time, integer(1L))
  pre_idx <- integer(0L)
  tt <- ref_t - 1L
  while (length(pre_idx) < max_pre) {
    hit <- which(ev_times == tt)
    if (length(hit) == 0L) break
    pre_idx <- c(pre_idx, hit[[1L]])
    tt <- tt - 1L
  }
  pre_idx <- rev(pre_idx)

  post_idx <- integer(0L)
  tt <- ref_t + 1L
  while (length(post_idx) < max_post) {
    hit <- which(ev_times == tt)
    if (length(hit) == 0L) break
    post_idx <- c(post_idx, hit[[1L]])
    tt <- tt + 1L
  }

  ord <- c(pre_idx, post_idx)
  list(
    beta = vapply(es[ord], function(r) r$estimate, numeric(1L)),
    vcov = sa_variant$vcov[ord, ord, drop = FALSE],
    n_pre = as.integer(length(pre_idx)),
    n_post = as.integer(length(post_idx)),
    event_times = as.integer(ev_times[ord])
  )
}

extract_honest_from_dcdh <- function(dcdh_res) {
  pls <- dcdh_res$placebos
  dyns <- dcdh_res$dynamic
  all_h <- c(pls, dyns)
  list(
    beta = vapply(all_h, function(r) r$estimate, numeric(1L)),
    vcov = dcdh_res$vcov_analytical,
    n_pre = as.integer(length(pls)),
    n_post = as.integer(length(dyns)),
    event_times = as.integer(vapply(all_h, function(r) r$event_time, integer(1L)))
  )
}

second_diff_matrix <- function(n_pre, n_post) {
  total <- n_pre + n_post
  n_rows <- total - 1L
  mat <- matrix(0.0, nrow = n_rows, ncol = total)
  for (r in seq_len(n_rows)) {
    # 0-based indices (r-1, r, r+1) matching omitted delta_0 at index n_pre
    idxs <- c(r - 1L, r, r + 1L)
    coeffs <- c(1.0, -2.0, 1.0)
    for (k in seq_len(3L)) {
      fi <- idxs[[k]]
      if (fi < n_pre) {
        mat[r, fi + 1L] <- coeffs[[k]]
      } else if (fi > n_pre) {
        mat[r, fi] <- coeffs[[k]]
      }
    }
  }
  mat
}

first_diff_matrices <- function(n_pre, n_post) {
  total <- n_pre + n_post
  pre <- matrix(0.0, nrow = n_pre, ncol = total)
  for (k in seq_len(n_pre)) {
    if (k < n_pre) {
      pre[k, k] <- -1.0
      pre[k, k + 1L] <- 1.0
    } else {
      pre[k, n_pre] <- -1.0
    }
  }
  post <- matrix(0.0, nrow = n_post, ncol = total)
  for (j in seq_len(n_post)) {
    if (j == 1L) {
      post[j, n_pre + 1L] <- 1.0
    } else {
      post[j, n_pre + j - 1L] <- -1.0
      post[j, n_pre + j] <- 1.0
    }
  }
  list(pre = pre, post = post)
}

build_polyhedra <- function(n_pre, n_post, kind, param) {
  if (kind == "sd") {
    sd_m <- second_diff_matrix(n_pre, n_post)
    a_mat <- rbind(sd_m, -sd_m)
    d_vec <- rep(param, nrow(a_mat))
    return(list(list(A = a_mat, d = d_vec)))
  }
  if (kind == "rm") {
    fd <- first_diff_matrices(n_pre, n_post)
    pre_d <- fd$pre
    post_d <- fd$post
    polys <- list()
    for (s in seq_len(n_pre)) {
      for (sigma in c(1.0, -1.0)) {
        rows <- list(-sigma * pre_d[s, ])
        for (sp_i in seq_len(n_pre)) {
          if (sp_i == s) next
          rows[[length(rows) + 1L]] <- pre_d[sp_i, ] - sigma * pre_d[s, ]
          rows[[length(rows) + 1L]] <- -pre_d[sp_i, ] - sigma * pre_d[s, ]
        }
        for (j in seq_len(n_post)) {
          rows[[length(rows) + 1L]] <- post_d[j, ] - param * sigma * pre_d[s, ]
          rows[[length(rows) + 1L]] <- -post_d[j, ] - param * sigma * pre_d[s, ]
        }
        a_mat <- do.call(rbind, rows)
        d_vec <- numeric(nrow(a_mat))
        polys[[length(polys) + 1L]] <- list(A = a_mat, d = d_vec)
      }
    }
    return(polys)
  }
  stop(sprintf("Unknown restriction kind: %s", kind))
}

id_set_single_poly <- function(beta, n_pre, n_post, l_vec, a_mat, d_vec) {
  beta_pre <- beta[seq_len(n_pre)]
  beta_post <- beta[seq.int(n_pre + 1L, n_pre + n_post)]
  l_beta_post <- sum(l_vec * beta_post)

  rhs_all <- as.numeric(d_vec - a_mat[, seq_len(n_pre), drop = FALSE] %*% beta_pre)
  post_all <- a_mat[, seq.int(n_pre + 1L, n_pre + n_post), drop = FALSE]
  post_norm <- apply(abs(post_all), 1L, max)
  pure_pre <- post_norm <= 1e-15
  if (any(rhs_all[pure_pre] < -1e-10)) {
    return(list(empty = TRUE))
  }
  active <- !pure_pre
  if (!any(active)) {
    return(list(empty = FALSE, lower = -Inf, upper = Inf))
  }

  a_post <- post_all[active, , drop = FALSE]
  b_ub <- rhs_all[active]

  # lower = l^T beta_post - max l^T delta_post = l^T beta_post + min (-l)^T delta_post
  res_lo <- primal_ineq_lp_min(-l_vec, a_post, b_ub)
  if (res_lo$status == 2L) return(list(empty = TRUE))
  lo <- if (res_lo$status == 3L) -Inf else (l_beta_post + res_lo$fun)

  # upper = l^T beta_post - min l^T delta_post
  res_hi <- primal_ineq_lp_min(l_vec, a_post, b_ub)
  if (res_hi$status == 2L) return(list(empty = TRUE))
  hi <- if (res_hi$status == 3L) Inf else (l_beta_post - res_hi$fun)

  list(empty = FALSE, lower = as.numeric(lo), upper = as.numeric(hi))
}

compute_identified_set <- function(es, l_vec, kind, param) {
  polys <- build_polyhedra(es$n_pre, es$n_post, kind, param)
  best_lo <- Inf
  best_hi <- -Inf
  found <- FALSE
  for (poly in polys) {
    res <- id_set_single_poly(es$beta, es$n_pre, es$n_post, l_vec, poly$A, poly$d)
    if (!res$empty) {
      found <- TRUE
      best_lo <- min(best_lo, res$lower)
      best_hi <- max(best_hi, res$upper)
    }
  }
  if (!found) return(list(empty = TRUE))
  list(empty = FALSE, lower = as.numeric(best_lo), upper = as.numeric(best_hi))
}

folded_normal_quantile <- function(mean_abs, alpha) {
  mu <- abs(mean_abs)
  target <- 1.0 - alpha
  cdf_fn <- function(q) pnorm(q - mu) + pnorm(q + mu) - 1.0 - target
  hi <- max(mu + 12.0, 12.0)
  while (cdf_fn(hi) < 0.0) hi <- hi * 2.0
  uniroot(cdf_fn, interval = c(0.0, hi), tol = 1e-15, maxiter = 1000L)$root
}

compute_flci <- function(es, l_vec, m, alpha = 0.05) {
  beta <- es$beta
  vcov <- es$vcov
  n_pre <- es$n_pre
  n_post <- es$n_post
  total <- n_pre + n_post

  c_l <- sum(seq_len(n_post) * l_vec)
  b_post <- 0.0
  for (k in seq_len(n_post)) {
    b_post <- b_post + abs(sum(seq_len(n_post - k + 1L) * l_vec[k:n_post]))
  }
  v0 <- numeric(total)
  v0[[n_pre]] <- c_l
  v0[seq.int(n_pre + 1L, total)] <- l_vec

  if (n_pre == 1L) {
    sd_val <- sqrt(max(as.numeric(crossprod(v0, vcov %*% v0)), 0.0))
    bias <- m * b_post
    hl <- if (sd_val <= 1e-15) bias else sd_val * folded_normal_quantile(bias / sd_val, alpha)
    center <- sum(v0 * beta)
    return(list(
      ci = list(empty = FALSE, lower = as.numeric(center - hl), upper = as.numeric(center + hl)),
      details = list(
        center = as.numeric(center),
        half_length = as.numeric(hl),
        std_error = as.numeric(sd_val),
        worst_case_bias = as.numeric(bias),
        optimal_weights = jvec(v0)
      )
    ))
  }

  d <- n_pre - 1L
  t_mat <- matrix(0.0, nrow = total, ncol = d)
  for (col in seq_len(d)) {
    t_mat[col, col] <- 1.0
    t_mat[col + 1L, col] <- -2.0
    if (col + 2L <= n_pre) {
      t_mat[col + 2L, col] <- 1.0
    }
  }
  q_mat <- t(t_mat) %*% vcov %*% t_mat
  q_mat <- 0.5 * (q_mat + t(q_mat))
  g_vec <- as.numeric(t(t_mat) %*% (vcov %*% v0))

  eval_w <- function(w) {
    v <- as.numeric(v0 + t_mat %*% w)
    sd_val <- sqrt(max(as.numeric(crossprod(v, vcov %*% v)), 0.0))
    bias <- m * (sum(abs(w)) + b_post)
    hl <- if (sd_val <= 1e-15) bias else sd_val * folded_normal_quantile(bias / sd_val, alpha)
    list(v = v, sd = sd_val, bias = bias, hl = hl)
  }

  eig <- eigen(q_mat, symmetric = TRUE)
  q_max_eig <- max(eig$values)
  eig_tol <- if (q_max_eig > 0.0) 1e-13 * q_max_eig else 0.0
  w_unc <- numeric(d)
  if (q_max_eig > 0.0) {
    for (c_i in seq_len(d)) {
      if (eig$values[[c_i]] > eig_tol) {
        ev <- eig$vectors[, c_i]
        w_unc <- w_unc + (-sum(ev * g_vec) / eig$values[[c_i]]) * ev
      }
    }
  }

  reg <- 1e-15 * max(diag(q_mat))
  solve_lasso <- function(lam, w_init) {
    if (lam <= 0.0) return(w_unc)
    w <- w_init
    for (iter in seq_len(10000L)) {
      max_diff <- 0.0
      for (j in seq_len(d)) {
        q_jj <- q_mat[j, j] + reg
        r_j <- g_vec[[j]] + sum(q_mat[j, ] * w) - q_mat[j, j] * w[[j]]
        neg_r <- -r_j
        if (neg_r > lam) {
          nw <- (neg_r - lam) / q_jj
        } else if (neg_r < -lam) {
          nw <- (neg_r + lam) / q_jj
        } else {
          nw <- 0.0
        }
        max_diff <- max(max_diff, abs(nw - w[[j]]))
        w[[j]] <- nw
      }
      if (max_diff <= 1e-15 * (1.0 + max(abs(w)))) break
    }
    w
  }

  lam_max <- max(abs(g_vec))
  if (m == 0.0 || lam_max <= 1e-15) {
    best_w <- w_unc
  } else {
    log_grid <- lam_max * (10.0 ^ (-6.0 + 6.0 * (0:31) / 31.0))
    lin_grid <- lam_max * (1:31) / 32.0
    lambdas <- sort(unique(c(0.0, log_grid, lin_grid, lam_max)))
    n_lam <- length(lambdas)
    warm <- numeric(d)
    hl_vals <- numeric(n_lam)
    w_path <- vector("list", n_lam)
    for (idx in seq.int(n_lam, 1L, by = -1L)) {
      warm <- solve_lasso(lambdas[[idx]], warm)
      w_path[[idx]] <- warm
      hl_vals[[idx]] <- eval_w(warm)$hl
    }
    best_idx <- which.min(hl_vals)
    a_lam <- lambdas[[max(best_idx - 1L, 1L)]]
    b_lam <- lambdas[[min(best_idx + 1L, n_lam)]]
    best_w <- w_path[[best_idx]]
    best_hl <- hl_vals[[best_idx]]

    obj_fn <- function(lam) {
      w_l <- solve_lasso(lam, best_w)
      hl_l <- eval_w(w_l)$hl
      if (hl_l < best_hl) {
        best_hl <<- hl_l
        best_w <<- w_l
      }
      hl_l
    }
    if (b_lam > a_lam) {
      optimize(obj_fn, interval = c(a_lam, b_lam), tol = 1e-12 * max(lam_max, 1.0))
    }

    # Exact KKT first-order root polish (RR2023 Theorem 4.1).
    kkt_res <- function(lam) {
      w_l <- solve_lasso(lam, best_w)
      ev <- eval_w(w_l)
      if (ev$sd <= 1e-15) return(lam)
      r_l <- ev$bias / ev$sd
      q_l <- ev$hl / ev$sd
      p1 <- dnorm(q_l - r_l)
      p2 <- dnorm(q_l + r_l)
      p_sum <- p1 + p2
      if (p_sum <= 1e-300) return(lam)
      qp <- (p1 - p2) / p_sum
      denom <- q_l - r_l * qp
      if (denom <= 1e-15) return(lam)
      lam - m * ev$sd * qp / denom
    }
    lo_k <- 0.0
    hi_k <- lam_max
    f_lo <- kkt_res(lo_k)
    f_hi <- kkt_res(hi_k)
    if (is.finite(f_lo) && is.finite(f_hi) && f_lo < 0.0 && f_hi > 0.0) {
      for (iter in seq_len(80L)) {
        if (hi_k - lo_k <= 1e-15 * max(lam_max, 1.0)) break
        mid <- 0.5 * (lo_k + hi_k)
        if (mid == lo_k || mid == hi_k) break
        if (kkt_res(mid) < 0.0) lo_k <- mid else hi_k <- mid
      }
      w_star <- solve_lasso(0.5 * (lo_k + hi_k), best_w)
      if (eval_w(w_star)$hl <= best_hl + 1e-14 * max(best_hl, 1.0)) {
        best_w <- w_star
      }
    }
  }

  opt_ev <- eval_w(best_w)
  center <- sum(opt_ev$v * beta)
  list(
    ci = list(empty = FALSE, lower = as.numeric(center - opt_ev$hl), upper = as.numeric(center + opt_ev$hl)),
    details = list(
      center = as.numeric(center),
      half_length = as.numeric(opt_ev$hl),
      std_error = as.numeric(opt_ev$sd),
      worst_case_bias = as.numeric(opt_ev$bias),
      optimal_weights = jvec(opt_ev$v)
    )
  )
}

orthonormal_complement <- function(l_vec) {
  k <- length(l_vec)
  if (k <= 1L) return(matrix(0.0, nrow = k, ncol = 0L))
  u <- l_vec / sqrt(sum(l_vec^2))
  sgn <- if (u[[1L]] >= 0.0) 1.0 else -1.0
  u[[1L]] <- u[[1L]] + sgn
  beta_h <- 2.0 / sum(u^2)
  h_mat <- diag(1.0, nrow = k) - beta_h * tcrossprod(u)
  h_mat[, -1L, drop = FALSE]
}

truncnorm_cdf_safe <- function(x, sd_val, lo, hi) {
  a <- if (is.finite(lo)) lo / sd_val else -Inf
  b <- if (is.finite(hi)) hi / sd_val else Inf
  z <- x / sd_val
  if (z <= a) return(0.0)
  if (z >= b) return(1.0)
  if (a > 0.0) {
    p_hi <- if (is.finite(b)) pnorm(-b) else 0.0
    p_lo <- pnorm(-a)
    p_z <- pnorm(-z)
    denom <- p_lo - p_hi
    if (denom <= 0.0) return(0.5)
    return(min(max((p_lo - p_z) / denom, 0.0), 1.0))
  }
  if (b < 0.0) {
    p_hi <- exp(pnorm(b, log.p = TRUE))
    p_lo <- if (is.finite(a)) exp(pnorm(a, log.p = TRUE)) else 0.0
    p_z <- exp(pnorm(z, log.p = TRUE))
    denom <- p_hi - p_lo
    if (denom <= 0.0) return(0.5)
    return(min(max((p_z - p_lo) / denom, 0.0), 1.0))
  }
  p_hi <- if (is.finite(b)) pnorm(b) else 1.0
  p_lo <- if (is.finite(a)) pnorm(a) else 0.0
  p_z <- pnorm(z)
  denom <- p_hi - p_lo
  if (denom <= 0.0) return(0.5)
  min(max((p_z - p_lo) / denom, 0.0), 1.0)
}

arp_poly_accepts <- function(theta_bar, a_beta_minus_d, a_post_l, tilde_x, tilde_sigma,
                             tilde_sd, dual_feas, n_post, method, alpha, kappa, lf_cutoff) {
  y_tilde <- a_beta_minus_d - a_post_l * theta_bar
  res <- std_lp_solve_from_basis(dual_feas, -y_tilde)
  if (res$status == 2L) return(TRUE)
  if (res$status == 3L) return(FALSE)
  if (res$status != 0L) return(TRUE)

  eta_hat <- -res$fun
  gamma <- res$x
  if (method == "hybrid" && !is.null(lf_cutoff) && eta_hat > lf_cutoff) {
    return(FALSE)
  }

  sig_gamma <- as.numeric(tilde_sigma %*% gamma)
  var_eta <- sum(gamma * sig_gamma)
  if (var_eta <= 1e-24) {
    return(eta_hat <= 1e-10)
  }
  sd_eta <- sqrt(var_eta)
  c_proj <- sig_gamma / var_eta
  s_stat <- y_tilde - c_proj * eta_hat

  if (n_post == 1L) {
    b <- c_proj - tilde_sd
    lo <- -Inf; hi <- Inf
    neg_m <- which(b < -1e-10)
    pos_m <- which(b > 1e-10)
    if (length(neg_m) > 0L) lo <- max(-s_stat[neg_m] / b[neg_m])
    if (length(pos_m) > 0L) hi <- min(-s_stat[pos_m] / b[pos_m])
  } else {
    # Exact ARP (2023, Lemma 2) O(r^3) non-degenerate dual-basis truncation interval,
    # matching didimp-core's exact algorithm with fallback to 2 Simplex LPs on degeneracy.
    basis_rows <- which(gamma > 1e-8)
    fast_done <- FALSE
    if (length(basis_rows) == n_post) {
      m_full <- cbind(tilde_sd, tilde_x)
      b_dual <- m_full[basis_rows, , drop = FALSE]
      inv_sc <- tryCatch(
        solve(b_dual, cbind(s_stat[basis_rows], c_proj[basis_rows])),
        error = function(e) NULL
      )
      if (!is.null(inv_sc)) {
        nb <- setdiff(seq_along(gamma), basis_rows)
        m_nb <- m_full[nb, , drop = FALSE]
        a_nb <- s_stat[nb] - as.numeric(m_nb %*% inv_sc[, 1L])
        b_nb <- c_proj[nb] - as.numeric(m_nb %*% inv_sc[, 2L])
        lo <- -Inf; hi <- Inf
        neg_m <- which(b_nb < -1e-10)
        pos_m <- which(b_nb > 1e-10)
        if (length(neg_m) > 0L) lo <- max(-a_nb[neg_m] / b_nb[neg_m])
        if (length(pos_m) > 0L) hi <- min(-a_nb[pos_m] / b_nb[pos_m])
        fast_done <- TRUE
      }
    }
    if (!fast_done) {
      a_trunc <- cbind(c_proj - tilde_sd, -tilde_x)
      rhs_trunc <- -s_stat
      obj_min <- numeric(n_post)
      obj_min[[1L]] <- 1.0
      # Truncation primal is always feasible at eta_hat; dual infeasible => unbounded.
      r_lo <- primal_ineq_lp_min(obj_min, a_trunc, rhs_trunc, assume_feasible = TRUE)
      lo <- if (r_lo$status == 0L) r_lo$fun else if (r_lo$status == 3L) -Inf else eta_hat
      r_hi <- primal_ineq_lp_min(-obj_min, a_trunc, rhs_trunc, assume_feasible = TRUE)
      hi <- if (r_hi$status == 0L) (-r_hi$fun) else if (r_hi$status == 3L) Inf else eta_hat
    }
  }

  if (lo > eta_hat && lo - eta_hat <= 1e-8 * max(sd_eta, 1.0)) lo <- eta_hat
  if (hi < eta_hat && eta_hat - hi <= 1e-8 * max(sd_eta, 1.0)) hi <- eta_hat

  if (method == "hybrid") {
    eff_hi <- min(hi, if (!is.null(lf_cutoff)) lf_cutoff else Inf)
    eff_alpha <- (alpha - kappa) / (1.0 - kappa)
  } else {
    eff_hi <- hi
    eff_alpha <- alpha
  }

  if (lo >= eff_hi - 1e-12 * sd_eta) return(TRUE)
  cdf_val <- truncnorm_cdf_safe(eta_hat, sd_eta, lo, eff_hi)
  (1.0 - cdf_val) > eff_alpha
}

compute_arp_ci <- function(es, l_vec, kind, param, method = "conditional",
                           alpha = 0.05, kappa = 0.005, mc_draws = 500L,
                           seed = 42L, grid_points = 60L) {
  beta <- es$beta
  vcov <- es$vcov
  n_pre <- es$n_pre
  n_post <- es$n_post
  orig_est <- sum(l_vec * beta[seq.int(n_pre + 1L, n_pre + n_post)])
  v_post <- vcov[seq.int(n_pre + 1L, n_pre + n_post), seq.int(n_pre + 1L, n_pre + n_post), drop = FALSE]
  orig_se <- max(sqrt(max(as.numeric(crossprod(l_vec, v_post %*% l_vec)), 0.0)), 1e-6)
  l_scaled <- l_vec / sum(l_vec^2)
  b_perp <- orthonormal_complement(l_vec)
  eig <- eigen(vcov, symmetric = TRUE)
  sigma_sqrt <- sweep(eig$vectors, 2L, sqrt(pmax(eig$values, 0.0)), "*")

  polys <- build_polyhedra(n_pre, n_post, kind, param)
  set.seed(seed)
  union_lo <- Inf
  union_hi <- -Inf
  any_non_empty <- FALSE

  for (poly in polys) {
    a_mat <- poly$A
    d_vec <- poly$d
    id_set <- id_set_single_poly(beta, n_pre, n_post, l_vec, a_mat, d_vec)
    m_a <- nrow(a_mat)
    a_beta_minus_d <- as.numeric(a_mat %*% beta - d_vec)
    a_post <- a_mat[, seq.int(n_pre + 1L, n_pre + n_post), drop = FALSE]
    a_post_l <- as.numeric(a_post %*% l_scaled)
    tilde_x <- if (n_post > 1L) a_post %*% b_perp else matrix(0.0, nrow = m_a, ncol = 0L)
    tilde_sigma <- a_mat %*% vcov %*% t(a_mat)
    tilde_sd <- sqrt(pmax(diag(tilde_sigma), 0.0))
    dual_eq <- rbind(tilde_sd, t(tilde_x))
    dual_rhs <- numeric(n_post)
    dual_rhs[[1L]] <- 1.0
    dual_feas <- std_lp_build_feasible_basis(dual_eq, dual_rhs)

    lf_cutoff <- NULL
    if (method == "hybrid") {
      a_sqrt <- a_mat %*% sigma_sqrt
      g_draws <- matrix(rnorm(mc_draws * length(beta)), nrow = mc_draws, ncol = length(beta))
      z_draws <- g_draws %*% t(a_sqrt)
      etas <- numeric(0L)
      if (n_post == 1L) {
        ok <- which(tilde_sd > 1e-12)
        if (length(ok) > 0L) {
          etas <- apply(sweep(z_draws[, ok, drop = FALSE], 2L, tilde_sd[ok], "/"), 1L, max)
        }
      } else {
        etas_buf <- numeric(mc_draws)
        n_ok <- 0L
        for (idx in seq_len(mc_draws)) {
          r_mc <- std_lp_solve_from_basis(dual_feas, -z_draws[idx, ])
          if (r_mc$status == 0L) {
            n_ok <- n_ok + 1L
            etas_buf[[n_ok]] <- -r_mc$fun
          }
        }
        if (n_ok > 0L) etas <- etas_buf[seq_len(n_ok)]
      }
      lf_cutoff <- if (length(etas) > 0L) {
        as.numeric(quantile(etas, probs = 1.0 - kappa, type = 7, names = FALSE))
      } else {
        Inf
      }
    }

    acc <- function(th) {
      arp_poly_accepts(th, a_beta_minus_d, a_post_l, tilde_x, tilde_sigma,
                       tilde_sd, dual_feas, n_post, method, alpha, kappa, lf_cutoff)
    }

    lo_unb <- FALSE
    hi_unb <- FALSE
    if (!id_set$empty) {
      lo_fin <- is.finite(id_set$lower)
      hi_fin <- is.finite(id_set$upper)
      if (!lo_fin && !hi_fin) {
        return(list(empty = FALSE, lower = -Inf, upper = Inf))
      } else if (!lo_fin) {
        lo_unb <- TRUE
        lo_s <- id_set$upper - 10.0 * orig_se
        hi_s <- id_set$upper + 10.0 * orig_se
      } else if (!hi_fin) {
        hi_unb <- TRUE
        lo_s <- id_set$lower - 10.0 * orig_se
        hi_s <- id_set$lower + 10.0 * orig_se
      } else {
        lo_s <- id_set$lower - 10.0 * orig_se
        hi_s <- id_set$upper + 10.0 * orig_se
      }
    } else {
      lo_s <- orig_est - 15.0 * orig_se
      hi_s <- orig_est + 15.0 * orig_se
    }

    max_exp <- 1000.0 * orig_se
    if (!lo_unb) {
      anchor_lo <- if (!id_set$empty && is.finite(id_set$lower)) id_set$lower else orig_est
      while (acc(lo_s)) {
        lo_s <- lo_s - max(hi_s - lo_s, orig_se)
        if (anchor_lo - lo_s > max_exp) { lo_unb <- TRUE; break }
      }
    }
    if (!hi_unb) {
      anchor_hi <- if (!id_set$empty && is.finite(id_set$upper)) id_set$upper else orig_est
      while (acc(hi_s)) {
        hi_s <- hi_s + max(hi_s - lo_s, orig_se)
        if (hi_s - anchor_hi > max_exp) { hi_unb <- TRUE; break }
      }
    }

    pts <- seq(lo_s, hi_s, length.out = max(grid_points, 25L) + 1L)
    if (orig_est >= lo_s && orig_est <= hi_s) pts <- c(pts, orig_est)
    if (!id_set$empty) {
      if (is.finite(id_set$lower)) pts <- c(pts, id_set$lower)
      if (is.finite(id_set$upper)) pts <- c(pts, id_set$upper)
      if (is.finite(id_set$lower) && is.finite(id_set$upper)) {
        pts <- c(pts, 0.5 * (id_set$lower + id_set$upper))
      }
    }
    pts <- sort(pts)
    dedup <- numeric(0L)
    for (p in pts) {
      if (length(dedup) == 0L || abs(p - dedup[[length(dedup)]]) > 1e-12 * orig_se) {
        dedup <- c(dedup, p)
      }
    }
    flags <- vapply(dedup, acc, logical(1L))
    if (!any(flags)) next

    true_idx <- which(flags)
    i_lo <- true_idx[[1L]]
    i_hi <- true_idx[[length(true_idx)]]
    btol <- 1e-11 * orig_se

    if (lo_unb) {
      lo_val <- -Inf
    } else if (i_lo == 1L) {
      lo_val <- dedup[[1L]]
    } else {
      rej <- dedup[[i_lo - 1L]]
      ac <- dedup[[i_lo]]
      for (iter in seq_len(75L)) {
        if (abs(ac - rej) <= btol) break
        mid <- 0.5 * (rej + ac)
        if (acc(mid)) ac <- mid else rej <- mid
      }
      lo_val <- ac
    }

    if (hi_unb) {
      hi_val <- Inf
    } else if (i_hi >= length(dedup)) {
      hi_val <- dedup[[i_hi]]
    } else {
      ac <- dedup[[i_hi]]
      rej <- dedup[[i_hi + 1L]]
      for (iter in seq_len(75L)) {
        if (abs(rej - ac) <= btol) break
        mid <- 0.5 * (ac + rej)
        if (acc(mid)) ac <- mid else rej <- mid
      }
      hi_val <- ac
    }

    any_non_empty <- TRUE
    union_lo <- min(union_lo, lo_val)
    union_hi <- max(union_hi, hi_val)
  }

  if (!any_non_empty) return(list(empty = TRUE))
  list(empty = FALSE, lower = as.numeric(union_lo), upper = as.numeric(union_hi))
}

find_breakdown <- function(contains_null_fn) {
  if (contains_null_fn(0.0)) return(0.0)
  lo <- 0.0
  hi <- 0.05
  found <- FALSE
  while (hi <= 1e6) {
    if (contains_null_fn(hi)) {
      found <- TRUE
      break
    }
    lo <- hi
    hi <- hi * 2.0
  }
  if (!found) return(NULL)
  for (iter in seq_len(64L)) {
    if (hi - lo <= 1e-13 * (1.0 + hi)) break
    mid <- 0.5 * (lo + hi)
    if (contains_null_fn(mid)) hi <- mid else lo <- mid
  }
  as.numeric(0.5 * (lo + hi))
}

run_honest_suite <- function(es, alpha = 0.05, mc_draws = 500L, grid_points = 60L,
                             seed = 42L, include_conditional = TRUE) {
  n_pre <- es$n_pre
  n_post <- es$n_post
  l_vec <- numeric(n_post)
  l_vec[[1L]] <- 1.0

  orig_est <- sum(l_vec * es$beta[seq.int(n_pre + 1L, n_pre + n_post)])
  v_post <- es$vcov[seq.int(n_pre + 1L, n_pre + n_post), seq.int(n_pre + 1L, n_pre + n_post), drop = FALSE]
  orig_se <- sqrt(max(as.numeric(crossprod(l_vec, v_post %*% l_vec)), 0.0))
  z_crit <- qnorm(1.0 - 0.5 * alpha)
  orig_ci <- jvec(c(orig_est - z_crit * orig_se, orig_est + z_crit * orig_se))

  # Delta^SD smoothness + FLCI
  sd_grid <- c(0.0, 0.02, 0.05, 0.10, 0.20)
  sd_pts <- vector("list", length(sd_grid))
  for (idx in seq_along(sd_grid)) {
    m <- sd_grid[[idx]]
    id_s <- compute_identified_set(es, l_vec, "sd", m)
    fl <- compute_flci(es, l_vec, m, alpha)
    sd_pts[[idx]] <- list(
      param = m,
      identified_set = id_s,
      confidence_interval = fl$ci,
      flci_details = fl$details
    )
  }
  sd_bd_id <- find_breakdown(function(m) {
    s <- compute_identified_set(es, l_vec, "sd", m)
    (!s$empty) && (s$lower <= 0.0) && (0.0 <= s$upper)
  })
  sd_bd_ci <- find_breakdown(function(m) {
    c_iv <- compute_flci(es, l_vec, m, alpha)$ci
    (!c_iv$empty) && (c_iv$lower <= 0.0) && (0.0 <= c_iv$upper)
  })

  # Delta^RM relative magnitude + Hybrid ARP
  rm_grid <- c(0.0, 0.5, 1.0, 1.5, 2.0)
  rm_pts <- vector("list", length(rm_grid))
  for (idx in seq_along(rm_grid)) {
    mb <- rm_grid[[idx]]
    id_s <- compute_identified_set(es, l_vec, "rm", mb)
    ci_s <- compute_arp_ci(es, l_vec, "rm", mb, method = "hybrid", alpha = alpha,
                           kappa = alpha / 10.0, mc_draws = mc_draws, seed = seed,
                           grid_points = grid_points)
    rm_pts[[idx]] <- list(
      param = mb,
      identified_set = id_s,
      confidence_interval = ci_s,
      flci_details = NULL
    )
  }
  rm_bd_id <- find_breakdown(function(mb) {
    s <- compute_identified_set(es, l_vec, "rm", mb)
    (!s$empty) && (s$lower <= 0.0) && (0.0 <= s$upper)
  })

  cond_out <- NULL
  if (include_conditional) {
    cond_grid <- c(0.5, 1.0)
    cond_out <- jarr(lapply(cond_grid, function(mb) {
      list(
        m_bar = mb,
        confidence_interval = compute_arp_ci(es, l_vec, "rm", mb, method = "conditional",
                                             alpha = alpha, kappa = alpha / 10.0,
                                             mc_draws = mc_draws, seed = seed,
                                             grid_points = grid_points)
      )
    }))
  }

  list(
    n_pre = as.integer(n_pre),
    n_post = as.integer(n_post),
    event_times = jvec(es$event_times),
    beta = jvec(es$beta),
    smoothness_sd = list(
      original_estimate = as.numeric(orig_est),
      original_se = as.numeric(orig_se),
      original_ci = orig_ci,
      points = jarr(sd_pts),
      breakdown = list(
        null_value = 0.0,
        identified_set_breakdown = sd_bd_id,
        confidence_set_breakdown = sd_bd_ci
      )
    ),
    relative_magnitude_rm = list(
      original_estimate = as.numeric(orig_est),
      original_se = as.numeric(orig_se),
      original_ci = orig_ci,
      points = jarr(rm_pts),
      breakdown = list(
        null_value = 0.0,
        identified_set_breakdown = rm_bd_id,
        confidence_set_breakdown = NULL
      )
    ),
    conditional_arp_rm = cond_out
  )
}

# ============================================================================
# Dataset Runner & Benchmark Orchestrator
# ============================================================================

run_dataset <- function(csv_path, n_dynamic = 4L, n_placebo = 3L,
                        bootstrap_reps = 200L, seed = 42L, alpha = 0.05,
                        mc_draws = 500L, grid_points = 60L, runs = 1L,
                        include_conditional = TRUE,
                        max_single_run_sec = 15.0, max_total_sec = 50.0,
                        elapsed_so_far_sec = 0.0) {
  t_load0 <- proc.time()[["elapsed"]]
  panel <- load_panel(csv_path)
  load_ms <- (proc.time()[["elapsed"]] - t_load0) * 1000.0

  # Untimed full-parity oracle pass (all 4 SA variants + optional Conditional ARP).
  sa_res <- estimate_sun_abraham(panel, alpha = alpha, single_variant = FALSE)
  dcdh_res <- estimate_dcdh(panel, n_dynamic = n_dynamic, n_placebo = n_placebo,
                            bootstrap_reps = bootstrap_reps, seed = seed, alpha = alpha)
  if (isTRUE(sa_res$applicable)) {
    hd_src <- "sun_abraham_plug_in_nested"
    es_par <- extract_honest_window_from_sunab(sa_res$plug_in_nested, 3L, 3L)
  } else {
    hd_src <- "dcdh_analytical"
    es_par <- extract_honest_from_dcdh(dcdh_res)
  }
  hd_res <- run_honest_suite(es_par, alpha = alpha, mc_draws = mc_draws,
                             grid_points = grid_points, seed = seed,
                             include_conditional = include_conditional)
  hd_res$source <- hd_src

  # Fair timed benchmark passes matching didimp bench 1-for-1:
  # 1 SA plug_in_nested variant + dCDH (B=200) + HonestDiD (SD+FLCI & RM+Hybrid, no extra Conditional ARP).
  warm_totals <- numeric(0L)
  warm_sa <- numeric(0L)
  warm_dcdh <- numeric(0L)
  warm_hd <- numeric(0L)

  for (run_i in seq_len(runs)) {
    t_sa0 <- proc.time()[["elapsed"]]
    sa_b <- estimate_sun_abraham(panel, alpha = alpha, single_variant = TRUE)
    sa_ms <- (proc.time()[["elapsed"]] - t_sa0) * 1000.0

    t_dc0 <- proc.time()[["elapsed"]]
    dc_b <- estimate_dcdh(panel, n_dynamic = n_dynamic, n_placebo = n_placebo,
                          bootstrap_reps = bootstrap_reps, seed = seed, alpha = alpha)
    dc_ms <- (proc.time()[["elapsed"]] - t_dc0) * 1000.0

    t_hd0 <- proc.time()[["elapsed"]]
    if (isTRUE(sa_b$applicable)) {
      es_b <- extract_honest_window_from_sunab(sa_b$plug_in_nested, 3L, 3L)
    } else {
      es_b <- extract_honest_from_dcdh(dc_b)
    }
    run_honest_suite(es_b, alpha = alpha, mc_draws = mc_draws,
                     grid_points = grid_points, seed = seed,
                     include_conditional = FALSE)
    hd_ms <- (proc.time()[["elapsed"]] - t_hd0) * 1000.0

    tot_ms <- sa_ms + dc_ms + hd_ms
    warm_sa <- c(warm_sa, sa_ms)
    warm_dcdh <- c(warm_dcdh, dc_ms)
    warm_hd <- c(warm_hd, hd_ms)
    warm_totals <- c(warm_totals, tot_ms)

    # Runtime safety cap: keep total R execution < 60s.
    if (run_i < runs) {
      single_sec <- tot_ms / 1000.0
      elapsed_now <- elapsed_so_far_sec + sum(warm_totals) / 1000.0
      if (single_sec > max_single_run_sec || (elapsed_now + single_sec) > max_total_sec) {
        break
      }
    }
  }

  list(
    input = as.character(csv_path),
    panel = list(
      n_obs = panel$n_obs,
      n_units = panel$n_units,
      n_periods = panel$n_periods,
      n_clusters = panel$n_clusters,
      is_balanced = panel$is_balanced,
      is_unweighted = panel$is_unweighted
    ),
    load_ms = as.numeric(load_ms),
    runs = as.integer(length(warm_totals)),
    runs_ms = jvec(warm_totals),
    median_ms = as.numeric(median(warm_totals)),
    component_median_ms = list(
      sun_abraham = as.numeric(median(warm_sa)),
      dcdh = as.numeric(median(warm_dcdh)),
      honest_did = as.numeric(median(warm_hd))
    ),
    sun_abraham = sa_res,
    dcdh = dcdh_res,
    honest_did = hd_res
  )
}

main <- function() {
  t_all0 <- proc.time()[["elapsed"]]
  cfg <- parse_args()

  parity_res <- run_dataset(
    csv_path = cfg$parity_csv,
    bootstrap_reps = cfg$bootstrap_reps,
    seed = cfg$seed,
    mc_draws = cfg$mc_draws,
    grid_points = cfg$grid_points,
    runs = 1L,
    include_conditional = TRUE,
    max_single_run_sec = cfg$max_single_run_sec,
    max_total_sec = cfg$max_total_sec,
    elapsed_so_far_sec = 0.0
  )

  elapsed_after_parity <- proc.time()[["elapsed"]] - t_all0
  scale_res <- run_dataset(
    csv_path = cfg$scale_csv,
    bootstrap_reps = cfg$bootstrap_reps,
    seed = cfg$seed,
    mc_draws = cfg$mc_draws,
    grid_points = cfg$grid_points,
    runs = cfg$scale_runs,
    include_conditional = FALSE,
    max_single_run_sec = cfg$max_single_run_sec,
    max_total_sec = cfg$max_total_sec,
    elapsed_so_far_sec = elapsed_after_parity
  )

  out <- list(
    engine = "R",
    r_version = R.version.string,
    packages = list(
      data_table = as.character(utils::packageVersion("data.table")),
      fixest = as.character(utils::packageVersion("fixest"))
    ),
    parity_metrics = parity_res,
    parity_ms = as.numeric(parity_res$median_ms),
    scale_ms_median = as.numeric(scale_res$median_ms),
    scale_runs_ms = scale_res$runs_ms,
    scale_n = as.integer(scale_res$panel$n_obs),
    scale_component_median_ms = scale_res$component_median_ms,
    scale_metrics = scale_res
  )

  out_dir <- dirname(cfg$output)
  if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  json_text <- to_json(out)
  writeLines(json_text, con = cfg$output, useBytes = TRUE)

  total_elapsed_ms <- (proc.time()[["elapsed"]] - t_all0) * 1000.0
  cat(sprintf(
    "{\"output\":\"%s\",\"r_version\":\"%s\",\"parity_ms\":%.3f,\"scale_runs\":%d,\"scale_ms_median\":%.3f,\"scale_n\":%d,\"total_elapsed_ms\":%.3f}\n",
    cfg$output, R.version.string, parity_res$median_ms, scale_res$runs,
    scale_res$median_ms, scale_res$panel$n_obs, total_elapsed_ms
  ))
}

main()
