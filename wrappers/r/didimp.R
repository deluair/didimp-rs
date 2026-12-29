# Zero-dependency R wrapper for the compiled `didimp` pure-Rust CLI binary.
#
# Marshals in-memory data.frames / data.tables via `data.table::fwrite()` and
# parses the structured JSON output using a built-in pure base-R RFC-8259 JSON
# parser (no jsonlite, Rcpp, or Rust toolchain needed at call time).
#
# Quick Example:
#   source("wrappers/r/didimp.R")
#   panel <- didimp_example_panel()
#   res   <- didimp(panel, bootstrap_reps = 50, mc_draws = 100, grid_points = 30)
#   print(res)
#   head(res$sun_abraham$event_study)
#   res$dcdh$did_m
#   res$honest_did$smoothness_sd$points

.didimp_detect_script_dir <- function() {
  for (i in rev(seq_len(sys.nframe()))) {
    ofile <- tryCatch(sys.frame(i)$ofile, error = function(e) NULL)
    if (!is.null(ofile) && is.character(ofile) && nzchar(ofile)) {
      return(dirname(normalizePath(ofile, mustWork = FALSE)))
    }
  }
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  if (length(file_arg) > 0L) {
    return(dirname(normalizePath(sub("^--file=", "", file_arg[[1L]]), mustWork = FALSE)))
  }
  getwd()
}

.DIDIMP_WRAPPER_DIR <- .didimp_detect_script_dir()

# ----------------------------------------------------------------------------
# Binary Discovery
# ----------------------------------------------------------------------------

find_didimp_binary <- function(binary = NULL) {
  is_win <- identical(.Platform$OS.type, "windows")
  ext <- if (is_win) ".exe" else ""
  names_try <- paste0(c("didimp", "didimp-cli"), ext)

  check_file <- function(path) {
    if (!is.null(path) && nzchar(path) && file.exists(path) && !dir.exists(path)) {
      return(normalizePath(path, mustWork = TRUE))
    }
    NULL
  }

  if (!is.null(binary)) {
    hit <- check_file(binary)
    if (!is.null(hit)) return(hit)
    stop(sprintf("Explicit didimp binary not found: %s", binary), call. = FALSE)
  }

  env_bin <- Sys.getenv("DIDIMP_BIN", unset = "")
  if (nzchar(env_bin)) {
    hit <- check_file(env_bin)
    if (!is.null(hit)) return(hit)
    stop(sprintf("DIDIMP_BIN does not point to an existing file: %s", env_bin), call. = FALSE)
  }

  repo_root <- normalizePath(file.path(.DIDIMP_WRAPPER_DIR, "..", ".."), mustWork = FALSE)
  search_dirs <- c(
    file.path(repo_root, "target", "release"),
    file.path(repo_root, "target", "debug"),
    file.path(getwd(), "target", "release"),
    file.path(getwd(), "target", "debug")
  )
  cargo_target <- Sys.getenv("CARGO_TARGET_DIR", unset = "")
  if (nzchar(cargo_target)) {
    search_dirs <- c(
      search_dirs,
      file.path(cargo_target, "release"),
      file.path(cargo_target, "debug")
    )
  }

  for (d in unique(search_dirs)) {
    for (nm in names_try) {
      hit <- check_file(file.path(d, nm))
      if (!is.null(hit)) return(hit)
    }
  }

  for (nm in c("didimp", "didimp-cli")) {
    hit <- unname(Sys.which(nm))
    if (nzchar(hit)) return(hit)
  }

  stop(
    paste0(
      "Could not locate compiled `didimp` binary. Build it with ",
      "`cargo build --release` in didimp-rs or set Sys.setenv(DIDIMP_BIN = '/path/to/didimp')."
    ),
    call. = FALSE
  )
}

# ----------------------------------------------------------------------------
# Pure Base-R RFC-8259 JSON Parser (Zero External CRAN Dependencies)
# ----------------------------------------------------------------------------

.didimp_unescape_json_str <- function(tok) {
  inner <- substr(tok, 2L, nchar(tok) - 1L)
  if (!grepl("\\", inner, fixed = TRUE)) {
    return(inner)
  }
  chars <- strsplit(inner, "", fixed = TRUE)[[1L]]
  n <- length(chars)
  out <- character(n)
  k <- 0L
  i <- 1L
  while (i <= n) {
    ch <- chars[[i]]
    if (ch == "\\" && i < n) {
      nxt <- chars[[i + 1L]]
      k <- k + 1L
      if (nxt == '"') {
        out[[k]] <- '"'
        i <- i + 2L
      } else if (nxt == "\\") {
        out[[k]] <- "\\"
        i <- i + 2L
      } else if (nxt == "/") {
        out[[k]] <- "/"
        i <- i + 2L
      } else if (nxt == "b") {
        out[[k]] <- "\b"
        i <- i + 2L
      } else if (nxt == "f") {
        out[[k]] <- "\f"
        i <- i + 2L
      } else if (nxt == "n") {
        out[[k]] <- "\n"
        i <- i + 2L
      } else if (nxt == "r") {
        out[[k]] <- "\r"
        i <- i + 2L
      } else if (nxt == "t") {
        out[[k]] <- "\t"
        i <- i + 2L
      } else if (nxt == "u" && (i + 5L) <= n) {
        hex <- paste0(chars[(i + 2L):(i + 5L)], collapse = "")
        out[[k]] <- intToUtf8(strtoi(hex, 16L))
        i <- i + 6L
      } else {
        out[[k]] <- nxt
        i <- i + 2L
      }
    } else {
      k <- k + 1L
      out[[k]] <- ch
      i <- i + 1L
    }
  }
  paste0(out[seq_len(k)], collapse = "")
}

.didimp_parse_json <- function(text) {
  pattern <- paste0(
    '"(?:[^"\\\\]|\\\\.)*"',
    '|-?(?:0|[1-9][0-9]*)(?:\\.[0-9]+)?(?:[eE][+-]?[0-9]+)?',
    '|true|false|null',
    '|[\\{\\}\\[\\]:,]'
  )
  matches <- gregexpr(pattern, text, perl = TRUE)
  tokens <- regmatches(text, matches)[[1L]]
  n_tok <- length(tokens)
  if (n_tok == 0L) {
    stop("Empty JSON output received from `didimp`.", call. = FALSE)
  }

  state <- new.env(parent = emptyenv())
  state$pos <- 1L

  parse_value <- function() {
    if (state$pos > n_tok) {
      stop("Unexpected end of JSON input.", call. = FALSE)
    }
    tok <- tokens[[state$pos]]
    if (tok == "{") {
      return(parse_object())
    }
    if (tok == "[") {
      return(parse_array())
    }
    state$pos <- state$pos + 1L
    if (startsWith(tok, '"')) {
      return(.didimp_unescape_json_str(tok))
    }
    if (tok == "true") return(TRUE)
    if (tok == "false") return(FALSE)
    if (tok == "null") return(NULL)
    as.numeric(tok)
  }

  parse_object <- function() {
    state$pos <- state$pos + 1L # consume '{'
    if (state$pos <= n_tok && tokens[[state$pos]] == "}") {
      state$pos <- state$pos + 1L
      return(setNames(list(), character(0L)))
    }
    cap <- 16L
    vals <- vector("list", cap)
    keys <- character(cap)
    k <- 0L
    repeat {
      key_tok <- tokens[[state$pos]]
      state$pos <- state$pos + 1L
      key <- .didimp_unescape_json_str(key_tok)
      if (tokens[[state$pos]] != ":") {
        stop(sprintf("Expected ':' after JSON key '%s'.", key), call. = FALSE)
      }
      state$pos <- state$pos + 1L
      val <- parse_value()
      k <- k + 1L
      if (k > cap) {
        cap <- cap * 2L
        length(vals) <- cap
        length(keys) <- cap
      }
      keys[[k]] <- key
      if (!is.null(val)) {
        vals[[k]] <- val
      }
      sep <- tokens[[state$pos]]
      if (sep == ",") {
        state$pos <- state$pos + 1L
      } else if (sep == "}") {
        state$pos <- state$pos + 1L
        break
      } else {
        stop(sprintf("Unexpected JSON token '%s' inside object.", sep), call. = FALSE)
      }
    }
    vals <- vals[seq_len(k)]
    names(vals) <- keys[seq_len(k)]
    vals
  }

  parse_array <- function() {
    state$pos <- state$pos + 1L # consume '['
    if (state$pos <= n_tok && tokens[[state$pos]] == "]") {
      state$pos <- state$pos + 1L
      return(list())
    }
    cap <- 16L
    vals <- vector("list", cap)
    k <- 0L
    repeat {
      val <- parse_value()
      k <- k + 1L
      if (k > cap) {
        cap <- cap * 2L
        length(vals) <- cap
      }
      if (!is.null(val)) {
        vals[[k]] <- val
      }
      sep <- tokens[[state$pos]]
      if (sep == ",") {
        state$pos <- state$pos + 1L
      } else if (sep == "]") {
        state$pos <- state$pos + 1L
        break
      } else {
        stop(sprintf("Unexpected JSON token '%s' inside array.", sep), call. = FALSE)
      }
    }
    vals[seq_len(k)]
  }

  parse_value()
}

# ----------------------------------------------------------------------------
# Tidy Conversion Helpers (Lists -> data.frame & Numeric Matrices)
# ----------------------------------------------------------------------------

.num_or_na <- function(x) {
  if (is.null(x)) NA_real_ else as.numeric(x)
}

.int_or_na <- function(x) {
  if (is.null(x)) NA_integer_ else as.integer(x)
}

.lgl_or_na <- function(x) {
  if (is.null(x)) NA else isTRUE(x)
}

.to_matrix <- function(rows_list, dim_names = NULL) {
  if (is.null(rows_list)) return(NULL)
  nr <- length(rows_list)
  if (nr == 0L) return(matrix(numeric(0L), nrow = 0L, ncol = 0L))
  nc <- length(rows_list[[1L]])
  mat <- matrix(
    vapply(rows_list, function(r) vapply(r, .num_or_na, numeric(1L)), numeric(nc)),
    nrow = nc,
    ncol = nr
  )
  mat <- t(mat)
  if (!is.null(dim_names) && length(dim_names) == nr && length(dim_names) == nc) {
    nm <- as.character(dim_names)
    dimnames(mat) <- list(nm, nm)
  }
  mat
}

.tidy_att_row <- function(obj) {
  if (is.null(obj)) return(NULL)
  data.frame(
    estimate = .num_or_na(obj$estimate),
    std_error = .num_or_na(obj$std_error),
    t_stat = .num_or_na(obj$t_stat),
    p_value = .num_or_na(obj$p_value),
    ci_lower = .num_or_na(obj$ci_lower),
    ci_upper = .num_or_na(obj$ci_upper),
    stringsAsFactors = FALSE
  )
}

.tidy_sun_abraham <- function(obj) {
  if (is.null(obj)) return(NULL)
  if (!isTRUE(obj$applicable)) {
    return(list(applicable = FALSE, reason = obj$reason))
  }
  es <- obj$event_study
  if (length(es) == 0L) {
    es_df <- data.frame(
      event_time = integer(0L), estimate = numeric(0L), std_error = numeric(0L),
      t_stat = numeric(0L), p_value = numeric(0L), ci_lower = numeric(0L),
      ci_upper = numeric(0L), n_cohorts = integer(0L), total_weight = numeric(0L),
      stringsAsFactors = FALSE
    )
  } else {
    es_df <- data.frame(
      event_time = vapply(es, function(r) .int_or_na(r$event_time), integer(1L)),
      estimate = vapply(es, function(r) .num_or_na(r$estimate), numeric(1L)),
      std_error = vapply(es, function(r) .num_or_na(r$std_error), numeric(1L)),
      t_stat = vapply(es, function(r) .num_or_na(r$t_stat), numeric(1L)),
      p_value = vapply(es, function(r) .num_or_na(r$p_value), numeric(1L)),
      ci_lower = vapply(es, function(r) .num_or_na(r$ci_lower), numeric(1L)),
      ci_upper = vapply(es, function(r) .num_or_na(r$ci_upper), numeric(1L)),
      n_cohorts = vapply(es, function(r) .int_or_na(r$n_cohorts), integer(1L)),
      total_weight = vapply(es, function(r) .num_or_na(r$total_weight), numeric(1L)),
      stringsAsFactors = FALSE
    )
  }

  covs <- obj$covariate_estimates
  if (length(covs) == 0L) {
    cov_df <- data.frame(
      name = character(0L), estimate = numeric(0L), std_error = numeric(0L),
      stringsAsFactors = FALSE
    )
  } else {
    cov_df <- data.frame(
      name = vapply(covs, function(r) as.character(r$name), character(1L)),
      estimate = vapply(covs, function(r) .num_or_na(r$estimate), numeric(1L)),
      std_error = vapply(covs, function(r) .num_or_na(r$std_error), numeric(1L)),
      stringsAsFactors = FALSE
    )
  }

  list(
    applicable = TRUE,
    ref_periods = as.integer(unlist(obj$ref_periods)),
    att_overall = .tidy_att_row(obj$att_overall),
    att_equal_horizon = .tidy_att_row(obj$att_equal_horizon),
    event_study = es_df,
    covariates = cov_df,
    vcov = .to_matrix(obj$vcov, dim_names = es_df$event_time),
    diagnostics = obj$diagnostics
  )
}

.tidy_dcdh_static <- function(obj) {
  if (is.null(obj)) return(NULL)
  bci <- obj$bootstrap_percentile_ci
  data.frame(
    estimate = .num_or_na(obj$estimate),
    se_analytical = .num_or_na(obj$se_analytical),
    se_bootstrap = .num_or_na(obj$se_bootstrap),
    joiners_estimate = .num_or_na(obj$joiners_estimate),
    leavers_estimate = .num_or_na(obj$leavers_estimate),
    ci_lower = .num_or_na(obj$ci_lower),
    ci_upper = .num_or_na(obj$ci_upper),
    p_value = .num_or_na(obj$p_value),
    boot_ci_lower = if (is.null(bci)) NA_real_ else .num_or_na(bci[[1L]]),
    boot_ci_upper = if (is.null(bci)) NA_real_ else .num_or_na(bci[[2L]]),
    n_switchers = .int_or_na(obj$n_switchers),
    n_stayers = .int_or_na(obj$n_stayers),
    stringsAsFactors = FALSE
  )
}

.tidy_dcdh_horizons <- function(items) {
  if (length(items) == 0L) {
    return(data.frame(
      horizon = integer(0L), event_time = integer(0L), is_placebo = logical(0L),
      estimate = numeric(0L), normalized_estimate = numeric(0L),
      se_analytical = numeric(0L), se_bootstrap = numeric(0L),
      ci_lower = numeric(0L), ci_upper = numeric(0L), p_value = numeric(0L),
      n_switchers = integer(0L), n_joiners = integer(0L), n_leavers = integer(0L),
      stringsAsFactors = FALSE
    ))
  }
  data.frame(
    horizon = vapply(items, function(r) .int_or_na(r$horizon), integer(1L)),
    event_time = vapply(items, function(r) .int_or_na(r$event_time), integer(1L)),
    is_placebo = vapply(items, function(r) .lgl_or_na(r$is_placebo), logical(1L)),
    estimate = vapply(items, function(r) .num_or_na(r$estimate), numeric(1L)),
    normalized_estimate = vapply(items, function(r) .num_or_na(r$normalized_estimate), numeric(1L)),
    se_analytical = vapply(items, function(r) .num_or_na(r$se_analytical), numeric(1L)),
    se_bootstrap = vapply(items, function(r) .num_or_na(r$se_bootstrap), numeric(1L)),
    ci_lower = vapply(items, function(r) .num_or_na(r$ci_lower), numeric(1L)),
    ci_upper = vapply(items, function(r) .num_or_na(r$ci_upper), numeric(1L)),
    p_value = vapply(items, function(r) .num_or_na(r$p_value), numeric(1L)),
    n_switchers = vapply(items, function(r) .int_or_na(r$n_switchers), integer(1L)),
    n_joiners = vapply(items, function(r) .int_or_na(r$n_joiners), integer(1L)),
    n_leavers = vapply(items, function(r) .int_or_na(r$n_leavers), integer(1L)),
    stringsAsFactors = FALSE
  )
}

.tidy_dcdh <- function(obj) {
  if (is.null(obj)) return(NULL)
  if (!isTRUE(obj$applicable)) {
    return(list(applicable = FALSE, reason = obj$reason))
  }
  pl_df <- .tidy_dcdh_horizons(obj$placebos)
  dy_df <- .tidy_dcdh_horizons(obj$dynamic)
  es_df <- rbind(pl_df, dy_df)
  rownames(es_df) <- NULL
  list(
    applicable = TRUE,
    did_m = .tidy_dcdh_static(obj$did_m),
    did_m_placebo = .tidy_dcdh_static(obj$did_m_placebo),
    placebos = pl_df,
    dynamic = dy_df,
    event_study = es_df,
    joint_placebo_test = obj$joint_placebo_test,
    vcov_analytical = .to_matrix(obj$vcov_analytical, dim_names = es_df$event_time),
    vcov_bootstrap = .to_matrix(obj$vcov_bootstrap, dim_names = es_df$event_time),
    diagnostics = obj$diagnostics
  )
}

.tidy_honest_family <- function(obj) {
  if (is.null(obj)) return(NULL)
  pts <- obj$points
  if (length(pts) == 0L) {
    pts_df <- data.frame(
      param = numeric(0L), id_lower = numeric(0L), id_upper = numeric(0L),
      ci_lower = numeric(0L), ci_upper = numeric(0L),
      flci_center = numeric(0L), flci_half_length = numeric(0L),
      stringsAsFactors = FALSE
    )
  } else {
    pts_df <- data.frame(
      param = vapply(pts, function(p) .num_or_na(p$param), numeric(1L)),
      id_lower = vapply(pts, function(p) {
        if (!is.null(p$identified_set) && !isTRUE(p$identified_set$empty)) {
          .num_or_na(p$identified_set$lower)
        } else {
          NA_real_
        }
      }, numeric(1L)),
      id_upper = vapply(pts, function(p) {
        if (!is.null(p$identified_set) && !isTRUE(p$identified_set$empty)) {
          .num_or_na(p$identified_set$upper)
        } else {
          NA_real_
        }
      }, numeric(1L)),
      ci_lower = vapply(pts, function(p) {
        if (!is.null(p$confidence_interval) && !isTRUE(p$confidence_interval$empty)) {
          .num_or_na(p$confidence_interval$lower)
        } else {
          NA_real_
        }
      }, numeric(1L)),
      ci_upper = vapply(pts, function(p) {
        if (!is.null(p$confidence_interval) && !isTRUE(p$confidence_interval$empty)) {
          .num_or_na(p$confidence_interval$upper)
        } else {
          NA_real_
        }
      }, numeric(1L)),
      flci_center = vapply(pts, function(p) {
        if (!is.null(p$flci_details)) .num_or_na(p$flci_details$center) else NA_real_
      }, numeric(1L)),
      flci_half_length = vapply(pts, function(p) {
        if (!is.null(p$flci_details)) .num_or_na(p$flci_details$half_length) else NA_real_
      }, numeric(1L)),
      stringsAsFactors = FALSE
    )
  }
  bd <- obj$breakdown
  list(
    original_estimate = .num_or_na(obj$original_estimate),
    original_se = .num_or_na(obj$original_se),
    original_ci = c(.num_or_na(obj$original_ci[[1L]]), .num_or_na(obj$original_ci[[2L]])),
    points = pts_df,
    breakdown = if (is.null(bd)) NULL else list(
      null_value = .num_or_na(bd$null_value),
      identified_set_breakdown = .num_or_na(bd$identified_set_breakdown),
      confidence_set_breakdown = .num_or_na(bd$confidence_set_breakdown)
    )
  )
}

.tidy_honest_did <- function(obj) {
  if (is.null(obj)) return(NULL)
  cond_df <- NULL
  if (!is.null(obj$conditional_arp_rm)) {
    items <- obj$conditional_arp_rm
    cond_df <- data.frame(
      m_bar = vapply(items, function(x) .num_or_na(x$m_bar), numeric(1L)),
      ci_lower = vapply(items, function(x) {
        if (!is.null(x$confidence_interval) && !isTRUE(x$confidence_interval$empty)) {
          .num_or_na(x$confidence_interval$lower)
        } else {
          NA_real_
        }
      }, numeric(1L)),
      ci_upper = vapply(items, function(x) {
        if (!is.null(x$confidence_interval) && !isTRUE(x$confidence_interval$empty)) {
          .num_or_na(x$confidence_interval$upper)
        } else {
          NA_real_
        }
      }, numeric(1L)),
      stringsAsFactors = FALSE
    )
  }
  out <- list(
    source = as.character(obj$source),
    smoothness_sd = .tidy_honest_family(obj$smoothness_sd),
    relative_magnitude_rm = .tidy_honest_family(obj$relative_magnitude_rm)
  )
  if (!is.null(cond_df)) {
    out$conditional_arp_rm <- cond_df
  }
  if (!is.null(obj$event_study_input)) {
    esi <- obj$event_study_input
    et <- as.integer(unlist(esi$event_times))
    out$event_study_input <- list(
      n_pre = .int_or_na(esi$n_pre),
      n_post = .int_or_na(esi$n_post),
      event_times = et,
      beta = as.numeric(unlist(esi$beta)),
      vcov = .to_matrix(esi$vcov, dim_names = et)
    )
  }
  out
}

# ----------------------------------------------------------------------------
# Public R Wrapper Functions
# ----------------------------------------------------------------------------

didimp <- function(
  data,
  method = c("all", "sunab", "dcdh", "honestdid"),
  unit_col = NULL,
  time_col = NULL,
  outcome_col = NULL,
  treatment_col = NULL,
  cohort_col = NULL,
  weight_col = NULL,
  cluster_col = NULL,
  covariates = NULL,
  ref_period = -1L,
  dynamic = 4L,
  placebo = 3L,
  bootstrap_reps = 200L,
  no_bootstrap = FALSE,
  full_if = FALSE,
  alpha = 0.05,
  seed = 42L,
  threads = 0L,
  mc_draws = 500L,
  grid_points = 60L,
  binary = NULL
) {
  method <- match.arg(method)
  bin_path <- find_didimp_binary(binary)

  tmp_dir <- tempfile("didimp_r_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE, force = TRUE), add = TRUE)

  if (is.character(data) && length(data) == 1L) {
    if (!file.exists(data)) {
      stop(sprintf("Input CSV file not found: %s", data), call. = FALSE)
    }
    csv_path <- normalizePath(data, mustWork = TRUE)
  } else if (is.data.frame(data)) {
    csv_path <- file.path(tmp_dir, "input.csv")
    old_scipen <- getOption("scipen")
    on.exit(options(scipen = old_scipen), add = TRUE)
    options(scipen = 999L)
    if (requireNamespace("data.table", quietly = TRUE)) {
      data.table::fwrite(data, file = csv_path)
    } else {
      utils::write.csv(data, file = csv_path, row.names = FALSE)
    }
  } else {
    stop("`data` must be a data.frame / data.table or a CSV file path.", call. = FALSE)
  }

  json_path <- file.path(tmp_dir, "output.json")
  err_path <- file.path(tmp_dir, "stderr.log")

  subcmd <- if (method == "all") "estimate" else method
  cli_args <- c(
    subcmd,
    "--input", csv_path,
    "--output", json_path,
    "--ref-period", as.character(as.integer(ref_period)),
    "--dynamic", as.character(as.integer(dynamic)),
    "--placebo", as.character(as.integer(placebo)),
    "--bootstrap-reps", as.character(as.integer(bootstrap_reps)),
    "--alpha", formatC(as.numeric(alpha), digits = 17L, format = "g"),
    "--seed", as.character(as.integer(seed)),
    "--threads", as.character(as.integer(threads)),
    "--mc-draws", as.character(as.integer(mc_draws)),
    "--grid-points", as.character(as.integer(grid_points))
  )

  if (method == "all") {
    cli_args <- c(cli_args, "--method", "all")
  }
  if (!is.null(unit_col)) cli_args <- c(cli_args, "--unit-col", as.character(unit_col))
  if (!is.null(time_col)) cli_args <- c(cli_args, "--time-col", as.character(time_col))
  if (!is.null(outcome_col)) cli_args <- c(cli_args, "--outcome-col", as.character(outcome_col))
  if (!is.null(treatment_col)) cli_args <- c(cli_args, "--treatment-col", as.character(treatment_col))
  if (!is.null(cohort_col)) cli_args <- c(cli_args, "--cohort-col", as.character(cohort_col))
  if (!is.null(weight_col)) cli_args <- c(cli_args, "--weight-col", as.character(weight_col))
  if (!is.null(cluster_col)) cli_args <- c(cli_args, "--cluster-col", as.character(cluster_col))
  if (!is.null(covariates) && length(covariates) > 0L) {
    cli_args <- c(cli_args, "--covariates", paste(as.character(covariates), collapse = ","))
  }
  if (isTRUE(full_if)) cli_args <- c(cli_args, "--full-if")
  if (isTRUE(no_bootstrap)) cli_args <- c(cli_args, "--no-bootstrap")

  status <- system2(bin_path, args = cli_args, stdout = FALSE, stderr = err_path)
  if (!identical(status, 0L)) {
    err_txt <- if (file.exists(err_path)) paste(readLines(err_path, warn = FALSE), collapse = "\n") else ""
    stop(sprintf("`didimp %s` exited with status %d: %s", subcmd, status, err_txt), call. = FALSE)
  }

  raw_text <- paste(readLines(json_path, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
  raw <- .didimp_parse_json(raw_text)

  if (method == "honestdid") {
    res <- list(
      command = as.character(raw$command),
      panel = raw$panel,
      timing = list(elapsed_ms = .num_or_na(raw$elapsed_ms)),
      honest_did = .tidy_honest_did(raw),
      raw = raw
    )
    return(structure(res, class = "didimp_result"))
  }

  res <- list(
    command = as.character(raw$command),
    panel = raw$panel,
    threads_resolved = .int_or_na(raw$threads_resolved),
    timing = list(
      load_ms = .num_or_na(raw$load_ms),
      elapsed_ms = .num_or_na(raw$elapsed_ms),
      total_ms = .num_or_na(raw$total_ms),
      component_ms = raw$component_ms
    ),
    sun_abraham = .tidy_sun_abraham(raw$sun_abraham),
    dcdh = .tidy_dcdh(raw$dcdh),
    honest_did = .tidy_honest_did(raw$honest_did),
    raw = raw
  )
  structure(res, class = "didimp_result")
}

didimp_sunab <- function(data, ...) {
  didimp(data, method = "sunab", ...)
}

didimp_dcdh <- function(data, ...) {
  didimp(data, method = "dcdh", ...)
}

didimp_honestdid <- function(data, ...) {
  didimp(data, method = "honestdid", ...)
}

print.didimp_result <- function(x, ...) {
  cat(sprintf(
    "didimp (%s) | N=%d, units=%d, periods=%d, clusters=%d | elapsed=%.2f ms\n",
    x$command,
    as.integer(x$panel$n_obs),
    as.integer(x$panel$n_units),
    as.integer(x$panel$n_periods),
    as.integer(x$panel$n_clusters),
    as.numeric(x$timing$elapsed_ms)
  ))
  if (!is.null(x$sun_abraham) && isTRUE(x$sun_abraham$applicable)) {
    att <- x$sun_abraham$att_overall
    if (!is.null(att)) {
      cat(sprintf(
        "  Sun-Abraham ATT (overall): %.4f (SE = %.4f, 95%% CI [%.4f, %.4f])\n",
        att$estimate, att$std_error, att$ci_lower, att$ci_upper
      ))
    }
  }
  if (!is.null(x$dcdh) && isTRUE(x$dcdh$applicable)) {
    dm <- x$dcdh$did_m
    cat(sprintf(
      "  dCDH DID_M:                %.4f (SE_IF = %.4f, SE_boot = %.4f, switchers = %d)\n",
      dm$estimate, dm$se_analytical, dm$se_bootstrap, dm$n_switchers
    ))
  }
  if (!is.null(x$honest_did)) {
    sd_bd <- x$honest_did$smoothness_sd$breakdown$identified_set_breakdown
    rm_bd <- x$honest_did$relative_magnitude_rm$breakdown$identified_set_breakdown
    cat(sprintf(
      "  HonestDiD (%s):  M*_ID(SD) = %.4f, M_bar*_ID(RM) = %.4f\n",
      x$honest_did$source, sd_bd, rm_bd
    ))
  }
  invisible(x)
}

didimp_example_panel <- function(n_units = 24L, n_periods = 8L, true_att = 2.0) {
  n_units <- as.integer(n_units)
  n_periods <- as.integer(n_periods)
  t0 <- 2011L
  c1 <- t0 + max(2L, n_periods %/% 3L)
  c2 <- t0 + max(3L, (2L * n_periods) %/% 3L)

  u_seq <- rep(seq.int(0L, n_units - 1L), each = n_periods)
  dt_seq <- rep(seq.int(0L, n_periods - 1L), times = n_units)
  years <- t0 + dt_seq
  cohorts <- ifelse(u_seq < (n_units %/% 3L), c1,
                    ifelse(u_seq < ((2L * n_units) %/% 3L), c2, NA_integer_))
  treated <- as.integer(!is.na(cohorts) & years >= cohorts)
  noise <- (((u_seq * 13L + years * 7L) %% 11L) - 5.0) * 0.03
  outcome <- 5.0 + 0.25 * u_seq + 0.20 * dt_seq + true_att * treated + noise

  data.frame(
    unit_id = sprintf("u%03d", u_seq),
    year = years,
    outcome = outcome,
    treatment = treated,
    cluster_id = sprintf("c%03d", u_seq %/% 2L),
    stringsAsFactors = FALSE
  )
}
