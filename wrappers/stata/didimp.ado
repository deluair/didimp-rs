*! version 0.1.0  29dec2026
*! Zero-dependency Stata wrapper for the pure-Rust `didimp` CLI engine.
*! Implements Sun & Abraham (2021), de Chaisemartin & D'Haultfoeuille (2020/2024),
*! and Rambachan & Roth (2023) HonestDiD via temporary CSV + `shell` + pure Mata JSON parsing.

program define didimp, eclass
    version 14.0

    syntax varlist(min=2 max=2 numeric) [if] [in] [aw pw fw], ///
        Unit(varname) Time(varname numeric) ///
        [Method(string) CLuster(varname) COhort(varname numeric) ///
         COVariates(varlist numeric) ///
         REFperiod(integer -1) DYNamic(integer 4) PLAcebo(integer 3) ///
         BOOTstrap(integer 200) NOBootstrap FULLif ///
         ALpha(real 0.05) SEEd(integer 42) THReads(integer 0) ///
         MCDraws(integer 500) GRIDpoints(integer 60) ///
         BINary(string) SAvejson(string) NOHeader]

    gettoken depvar rest : varlist
    gettoken treatvar : rest

    // Normalize method option
    if "`method'" == "" local method "all"
    local method = strlower(strtrim("`method'"))
    if !inlist("`method'", "all", "sunab", "dcdh", "honestdid") {
        display as error "method() must be one of: all, sunab, dcdh, honestdid"
        exit 198
    }
    if `alpha' <= 0 | `alpha' >= 1 {
        display as error "alpha() must lie strictly in (0, 1)"
        exit 198
    }

    // Mark estimation sample
    marksample touse
    markout `touse' `unit' `time' `cluster' `cohort' `covariates', strok
    local wvar ""
    if "`weight'" != "" {
        tempvar _didimp_w
        quietly generate double `_didimp_w' `exp' if `touse'
        markout `touse' `_didimp_w'
        local wvar "`_didimp_w'"
    }
    quietly count if `touse'
    if r(N) == 0 {
        display as error "no observations"
        exit 2000
    }

    // Resolve compiled `didimp` binary
    _didimp_find_binary, binary(`binary')
    local bin_path "`r(binary)'"

    // Export minimal full-precision temporary CSV
    tempfile tmp_csv tmp_json tmp_err
    preserve
        quietly keep if `touse'
        local keepvars "`unit' `time' `depvar' `treatvar'"
        foreach v in `cluster' `cohort' `covariates' `wvar' {
            local in_list : list v in keepvars
            if !`in_list' local keepvars "`keepvars' `v'"
        }
        quietly keep `keepvars'

        // Preserve full IEEE-754 double precision and avoid scientific notation on IDs/years
        capture confirm numeric variable `unit'
        if _rc == 0 format `unit' %20.0g
        format `time' %20.0f
        if "`cohort'" != "" format `cohort' %20.0f
        if "`cluster'" != "" {
            capture confirm numeric variable `cluster'
            if _rc == 0 format `cluster' %20.0g
        }
        foreach v in `depvar' `treatvar' `covariates' `wvar' {
            format `v' %21.15g
        }
        quietly export delimited using "`tmp_csv'", replace
    restore

    // Assemble CLI invocation
    local subcmd = cond("`method'" == "all", "estimate", "`method'")
    local cli_args `"`subcmd' --input "`tmp_csv'" --output "`tmp_json'""'
    if "`method'" == "all" {
        local cli_args `"`cli_args' --method all"'
    }
    local cli_args `"`cli_args' --unit-col "`unit'" --time-col "`time'""'
    local cli_args `"`cli_args' --outcome-col "`depvar'" --treatment-col "`treatvar'""'
    if "`cluster'" != "" {
        local cli_args `"`cli_args' --cluster-col "`cluster'""'
    }
    if "`cohort'" != "" {
        local cli_args `"`cli_args' --cohort-col "`cohort'""'
    }
    if "`wvar'" != "" {
        local cli_args `"`cli_args' --weight-col "`wvar'""'
    }
    if "`covariates'" != "" {
        local cov_csv : subinstr local covariates " " ",", all
        local cli_args `"`cli_args' --covariates "`cov_csv'""'
    }
    local cli_args `"`cli_args' --ref-period `refperiod' --dynamic `dynamic' --placebo `placebo'"'
    local cli_args `"`cli_args' --bootstrap-reps `bootstrap' --alpha `alpha' --seed `seed'"'
    local cli_args `"`cli_args' --threads `threads' --mc-draws `mcdraws' --grid-points `gridpoints'"'
    if "`fullif'" != "" {
        local cli_args `"`cli_args' --full-if"'
    }
    if "`nobootstrap'" != "" {
        local cli_args `"`cli_args' --no-bootstrap"'
    }

    // Invoke Rust binary via `shell`
    if "`c(os)'" == "Windows" {
        quietly shell "`bin_path'" `cli_args' > NUL 2> "`tmp_err'"
    }
    else {
        quietly shell "`bin_path'" `cli_args' > /dev/null 2> "`tmp_err'"
    }

    // Confirm JSON output exists and is non-empty
    local json_ok 0
    capture confirm file "`tmp_json'"
    if _rc == 0 {
        mata: _didimp_check_nonempty("`tmp_json'", "json_ok")
    }
    if `json_ok' == 0 {
        display as error "didimp CLI failed (binary: `bin_path')."
        capture confirm file "`tmp_err'"
        if _rc == 0 {
            type "`tmp_err'"
        }
        exit 198
    }

    if "`savejson'" != "" {
        quietly copy "`tmp_json'" "`savejson'", replace
    }

    // Parse JSON output in pure Mata into temp matrices and locals
    tempname b_mat V_mat m_es m_dc_pl m_dc_dy m_hd_sd m_hd_rm
    mata: _didimp_extract_all("`tmp_json'", "`method'", ///
        "`b_mat'", "`V_mat'", "`m_es'", "`m_dc_pl'", "`m_dc_dy'", "`m_hd_sd'", "`m_hd_rm'")

    // Post e(b) and e(V) to e()
    local n_obs_val = cond("`_di_N'" != "", real("`_di_N'"), .)
    if "`_di_has_bV'" == "1" {
        if "`_di_N_clust'" != "" & real("`_di_N_clust'") > 1 & "`_di_bV_source'" == "sun_abraham" {
            local dof_val = real("`_di_N_clust'") - 1
            ereturn post `b_mat' `V_mat', esample(`touse') depname(`depvar') obs(`n_obs_val') dof(`dof_val')
        }
        else {
            ereturn post `b_mat' `V_mat', esample(`touse') depname(`depvar') obs(`n_obs_val')
        }
    }
    else {
        ereturn post, esample(`touse') depname(`depvar') obs(`n_obs_val')
    }

    // Store e() metadata macros
    ereturn local cmd           "didimp"
    ereturn local method        "`method'"
    ereturn local bV_source     "`_di_bV_source'"
    ereturn local depvar        "`depvar'"
    ereturn local treatvar      "`treatvar'"
    ereturn local unitvar       "`unit'"
    ereturn local timevar       "`time'"
    if "`cluster'" != "" ereturn local clustvar "`cluster'"
    if "`_di_honest_source'" != "" ereturn local honest_source "`_di_honest_source'"
    ereturn local binary        "`bin_path'"

    // Store e() scalars
    local scalar_names ///
        N_units N_periods N_clust threads load_ms elapsed_ms total_ms ///
        sa_applicable att_overall att_overall_se att_overall_t att_overall_p ///
        att_overall_lb att_overall_ub att_eq_horizon att_eq_horizon_se ///
        sa_rank sa_dof_scale ///
        dcdh_applicable did_m did_m_se did_m_se_boot did_m_p did_m_lb did_m_ub ///
        did_m_joiners did_m_leavers did_m_switchers did_m_stayers ///
        did_m_pl did_m_pl_se did_m_pl_p ///
        placebo_wald placebo_wald_df placebo_wald_p ///
        honest_orig honest_orig_se honest_sd_bd_id honest_sd_bd_ci ///
        honest_rm_bd_id honest_rm_bd_ci

    foreach s of local scalar_names {
        if "`_di_`s''" != "" {
            ereturn scalar `s' = real("`_di_`s''")
        }
    }

    // Store e() summary matrices
    if "`_di_has_es'" == "1"     ereturn matrix event_study   = `m_es'
    if "`_di_has_dc_pl'" == "1"  ereturn matrix dcdh_placebos = `m_dc_pl'
    if "`_di_has_dc_dy'" == "1"  ereturn matrix dcdh_dynamic  = `m_dc_dy'
    if "`_di_has_hd_sd'" == "1"  ereturn matrix honest_sd     = `m_hd_sd'
    if "`_di_has_hd_rm'" == "1"  ereturn matrix honest_rm     = `m_hd_rm'

    // Display concise estimation summary
    if "`noheader'" == "" {
        display as text ""
        display as text "{hline 78}"
        display as result "didimp" as text " (pure-Rust engine) | method: " as result "`method'" ///
            as text " | elapsed: " as result %9.2f e(elapsed_ms) as text " ms"
        display as text "  Panel: N = " as result e(N) ///
            as text ", units = " as result e(N_units) ///
            as text ", periods = " as result e(N_periods) ///
            as text ", clusters = " as result e(N_clust)
        display as text "{hline 78}"
        if "`_di_has_bV'" == "1" {
            local level_pct = 100 * (1 - `alpha')
            ereturn display, level(`level_pct')
        }
        if "`_di_att_overall'" != "" {
            display as text "  Sun-Abraham ATT (overall): " ///
                as result %10.4f e(att_overall) ///
                as text "  (SE = " as result %8.4f e(att_overall_se) ///
                as text ", p = " as result %6.4f e(att_overall_p) as text ")"
        }
        if "`_di_did_m'" != "" {
            display as text "  dCDH DID_M:                " ///
                as result %10.4f e(did_m) ///
                as text "  (SE_IF = " as result %8.4f e(did_m_se) ///
                as text ", switchers = " as result e(did_m_switchers) as text ")"
        }
        if "`_di_placebo_wald'" != "" {
            display as text "  dCDH Joint Placebo Wald:   chi2(" ///
                as result e(placebo_wald_df) as text ") = " ///
                as result %8.4f e(placebo_wald) ///
                as text "  (p = " as result %6.4f e(placebo_wald_p) as text ")"
        }
        if "`_di_honest_sd_bd_id'" != "" | "`_di_honest_rm_bd_id'" != "" {
            display as text "  HonestDiD Breakdowns:      M*_ID(SD) = " ///
                as result %8.4f e(honest_sd_bd_id) ///
                as text ", M_bar*_ID(RM) = " as result %8.4f e(honest_rm_bd_id)
        }
        display as text "{hline 78}"
    }

    // Mirror headline scalars into r() so both e() and r() consumers work seamlessly
    _didimp_mirror_r, names("`scalar_names'") nobs(`n_obs_val') method("`method'")
end

// ----------------------------------------------------------------------------
// Helper: Mirror e() scalars into r()
// ----------------------------------------------------------------------------
program define _didimp_mirror_r, rclass
    syntax, names(string) nobs(real) method(string)
    return scalar N = `nobs'
    return local method "`method'"
    foreach s of local names {
        capture confirm scalar e(`s')
        if _rc == 0 {
            return scalar `s' = e(`s')
        }
    }
end

// ----------------------------------------------------------------------------
// Helper: Locate compiled `didimp` executable
// ----------------------------------------------------------------------------
program define _didimp_find_binary, rclass
    syntax [, binary(string)]
    local ext = cond("`c(os)'" == "Windows", ".exe", "")

    if "`binary'" != "" {
        capture confirm file "`binary'"
        if _rc != 0 {
            display as error "Specified binary() not found: `binary'"
            exit 601
        }
        return local binary "`binary'"
        exit
    }

    local env_bin : env DIDIMP_BIN
    if "`env_bin'" != "" {
        capture confirm file "`env_bin'"
        if _rc != 0 {
            display as error "DIDIMP_BIN not found: `env_bin'"
            exit 601
        }
        return local binary "`env_bin'"
        exit
    }

    local cand_dirs ""
    capture findfile didimp.ado
    if _rc == 0 {
        local ado_path "`r(fn)'"
        mata: _didimp_repo_root_from_ado("`ado_path'", "repo_root")
        if "`repo_root'" != "" {
            local cand_dirs `"`cand_dirs' "`repo_root'/target/release" "`repo_root'/target/debug""'
        }
    }
    local cargo_target : env CARGO_TARGET_DIR
    if "`cargo_target'" != "" {
        local cand_dirs `"`cand_dirs' "`cargo_target'/release" "`cargo_target'/debug""'
    }
    local cand_dirs `"`cand_dirs' "`c(pwd)'/target/release" "`c(pwd)'/target/debug""'

    foreach d of local cand_dirs {
        foreach nm in didimp didimp-cli {
            local probe "`d'/`nm'`ext'"
            capture confirm file "`probe'"
            if _rc == 0 {
                return local binary "`probe'"
                exit
            }
        }
    }

    // Fall back to executable on PATH
    return local binary "didimp`ext'"
end

// ============================================================================
// Pure-Mata Zero-Dependency RFC-8259 JSON Parser & Result Extractor
// ============================================================================

mata:
mata set matastrict on

void _didimp_check_nonempty(string scalar path, string scalar local_out)
{
    real scalar fh, sz
    fh = _fopen(path, "r")
    if (fh < 0) {
        st_local(local_out, "0")
        return
    }
    fseek(fh, 0, 1)
    sz = ftell(fh)
    fclose(fh)
    st_local(local_out, sz > 0 ? "1" : "0")
}

string scalar _didimp_dirname(string scalar p)
{
    real scalar n, i
    n = strlen(p)
    while (n > 1 & substr(p, n, 1) == "/") {
        n = n - 1
    }
    for (i = n; i >= 1; i--) {
        if (substr(p, i, 1) == "/") {
            return(i == 1 ? "/" : substr(p, 1, i - 1))
        }
    }
    return("")
}

void _didimp_repo_root_from_ado(string scalar ado_path, string scalar local_out)
{
    string scalar p, d1, d2, d3
    p = subinstr(ado_path, char(92), "/", .)
    d1 = _didimp_dirname(p)
    d2 = _didimp_dirname(d1)
    d3 = _didimp_dirname(d2)
    st_local(local_out, d3)
}

// Flat arena JSON tree (zero pointers; O(1) indexed access)
struct _didimp_jdoc {
    string scalar src
    real rowvector bytes
    real scalar len
    real scalar pos
    real scalar n
    real scalar cap
    real colvector ntype       // 1=null 2=bool 3=num 4=str 5=array 6=object
    real colvector nval
    string colvector sval
    string colvector kname
    real colvector first_child
    real colvector next_sib
}

void _didimp_jdoc_init(struct _didimp_jdoc scalar d, string scalar text)
{
    d.src = text
    d.bytes = ascii(text)
    d.len = cols(d.bytes)
    d.pos = 1
    d.n = 0
    d.cap = 1024
    d.ntype = J(d.cap, 1, 0)
    d.nval = J(d.cap, 1, .)
    d.sval = J(d.cap, 1, "")
    d.kname = J(d.cap, 1, "")
    d.first_child = J(d.cap, 1, 0)
    d.next_sib = J(d.cap, 1, 0)
}

real scalar _didimp_jdoc_alloc(struct _didimp_jdoc scalar d, real scalar kind)
{
    real scalar extra
    d.n = d.n + 1
    if (d.n > d.cap) {
        extra = d.cap
        d.cap = d.cap * 2
        d.ntype = d.ntype \ J(extra, 1, 0)
        d.nval = d.nval \ J(extra, 1, .)
        d.sval = d.sval \ J(extra, 1, "")
        d.kname = d.kname \ J(extra, 1, "")
        d.first_child = d.first_child \ J(extra, 1, 0)
        d.next_sib = d.next_sib \ J(extra, 1, 0)
    }
    d.ntype[d.n] = kind
    return(d.n)
}

void _didimp_jp_ws(struct _didimp_jdoc scalar d)
{
    real scalar b
    while (d.pos <= d.len) {
        b = d.bytes[d.pos]
        if (b == 32 | b == 9 | b == 10 | b == 13) {
            d.pos = d.pos + 1
        }
        else {
            break
        }
    }
}

string scalar _didimp_jp_str_raw(struct _didimp_jdoc scalar d)
{
    real scalar start, has_esc, b, nxt
    string scalar out
    d.pos = d.pos + 1 // skip opening quote
    start = d.pos
    has_esc = 0
    while (d.pos <= d.len) {
        b = d.bytes[d.pos]
        if (b == 34) {
            if (!has_esc) {
                out = substr(d.src, start, d.pos - start)
                d.pos = d.pos + 1
                return(out)
            }
            break
        }
        if (b == 92) {
            has_esc = 1
            d.pos = d.pos + 2
        }
        else {
            d.pos = d.pos + 1
        }
    }
    // Slow path for escaped strings
    d.pos = start
    out = ""
    while (d.pos <= d.len) {
        b = d.bytes[d.pos]
        if (b == 34) {
            d.pos = d.pos + 1
            return(out)
        }
        if (b == 92 & d.pos < d.len) {
            nxt = d.bytes[d.pos + 1]
            if (nxt == 34) {
                out = out + char(34)
                d.pos = d.pos + 2
            }
            else if (nxt == 92) {
                out = out + char(92)
                d.pos = d.pos + 2
            }
            else if (nxt == 47) {
                out = out + "/"
                d.pos = d.pos + 2
            }
            else if (nxt == 98) {
                out = out + char(8)
                d.pos = d.pos + 2
            }
            else if (nxt == 102) {
                out = out + char(12)
                d.pos = d.pos + 2
            }
            else if (nxt == 110) {
                out = out + char(10)
                d.pos = d.pos + 2
            }
            else if (nxt == 114) {
                out = out + char(13)
                d.pos = d.pos + 2
            }
            else if (nxt == 116) {
                out = out + char(9)
                d.pos = d.pos + 2
            }
            else if (nxt == 117 & d.pos + 5 <= d.len) {
                out = out + substr(d.src, d.pos, 6)
                d.pos = d.pos + 6
            }
            else {
                out = out + char(nxt)
                d.pos = d.pos + 2
            }
        }
        else {
            out = out + substr(d.src, d.pos, 1)
            d.pos = d.pos + 1
        }
    }
    return(out)
}

real scalar _didimp_jp_val(struct _didimp_jdoc scalar d)
{
    real scalar b, idx, start, child, last_child
    string scalar key

    _didimp_jp_ws(d)
    if (d.pos > d.len) _error(3498, "Unexpected end of JSON output")
    b = d.bytes[d.pos]

    // Object '{'
    if (b == 123) {
        idx = _didimp_jdoc_alloc(d, 6)
        d.pos = d.pos + 1
        _didimp_jp_ws(d)
        if (d.pos <= d.len & d.bytes[d.pos] == 125) {
            d.pos = d.pos + 1
            return(idx)
        }
        last_child = 0
        while (d.pos <= d.len) {
            _didimp_jp_ws(d)
            key = _didimp_jp_str_raw(d)
            _didimp_jp_ws(d)
            d.pos = d.pos + 1 // skip ':'
            child = _didimp_jp_val(d)
            d.kname[child] = key
            if (last_child == 0) d.first_child[idx] = child
            else d.next_sib[last_child] = child
            last_child = child
            _didimp_jp_ws(d)
            if (d.pos <= d.len & d.bytes[d.pos] == 44) {
                d.pos = d.pos + 1
            }
            else if (d.pos <= d.len & d.bytes[d.pos] == 125) {
                d.pos = d.pos + 1
                break
            }
            else {
                _error(3498, "Malformed JSON object")
            }
        }
        return(idx)
    }

    // Array '['
    if (b == 91) {
        idx = _didimp_jdoc_alloc(d, 5)
        d.pos = d.pos + 1
        _didimp_jp_ws(d)
        if (d.pos <= d.len & d.bytes[d.pos] == 93) {
            d.pos = d.pos + 1
            return(idx)
        }
        last_child = 0
        while (d.pos <= d.len) {
            child = _didimp_jp_val(d)
            if (last_child == 0) d.first_child[idx] = child
            else d.next_sib[last_child] = child
            last_child = child
            _didimp_jp_ws(d)
            if (d.pos <= d.len & d.bytes[d.pos] == 44) {
                d.pos = d.pos + 1
            }
            else if (d.pos <= d.len & d.bytes[d.pos] == 93) {
                d.pos = d.pos + 1
                break
            }
            else {
                _error(3498, "Malformed JSON array")
            }
        }
        return(idx)
    }

    // String '"'
    if (b == 34) {
        idx = _didimp_jdoc_alloc(d, 4)
        d.sval[idx] = _didimp_jp_str_raw(d)
        return(idx)
    }

    // true
    if (b == 116) {
        idx = _didimp_jdoc_alloc(d, 2)
        d.nval[idx] = 1
        d.pos = d.pos + 4
        return(idx)
    }

    // false
    if (b == 102) {
        idx = _didimp_jdoc_alloc(d, 2)
        d.nval[idx] = 0
        d.pos = d.pos + 5
        return(idx)
    }

    // null
    if (b == 110) {
        idx = _didimp_jdoc_alloc(d, 1)
        d.nval[idx] = .
        d.pos = d.pos + 4
        return(idx)
    }

    // Number
    idx = _didimp_jdoc_alloc(d, 3)
    start = d.pos
    while (d.pos <= d.len) {
        b = d.bytes[d.pos]
        if ((b >= 48 & b <= 57) | b == 45 | b == 43 | b == 46 | b == 101 | b == 69) {
            d.pos = d.pos + 1
        }
        else {
            break
        }
    }
    d.nval[idx] = strtoreal(substr(d.src, start, d.pos - start))
    return(idx)
}

// JSON Navigation Helpers
real scalar _didimp_jget(struct _didimp_jdoc scalar d, real scalar obj_idx, string scalar key)
{
    real scalar c
    if (obj_idx <= 0) return(0)
    if (d.ntype[obj_idx] != 6) return(0)
    c = d.first_child[obj_idx]
    while (c > 0) {
        if (d.kname[c] == key) return(c)
        c = d.next_sib[c]
    }
    return(0)
}

real scalar _didimp_jnum(struct _didimp_jdoc scalar d, real scalar idx)
{
    if (idx <= 0) return(.)
    if (d.ntype[idx] == 3 | d.ntype[idx] == 2) return(d.nval[idx])
    return(.)
}

string scalar _didimp_jstr(struct _didimp_jdoc scalar d, real scalar idx)
{
    if (idx <= 0) return("")
    if (d.ntype[idx] == 4) return(d.sval[idx])
    return("")
}

real colvector _didimp_jchildren(struct _didimp_jdoc scalar d, real scalar idx)
{
    real scalar c, cnt
    real colvector out
    if (idx <= 0) return(J(0, 1, 0))
    if (d.ntype[idx] != 5 & d.ntype[idx] != 6) return(J(0, 1, 0))
    cnt = 0
    c = d.first_child[idx]
    while (c > 0) {
        cnt = cnt + 1
        c = d.next_sib[c]
    }
    if (cnt == 0) return(J(0, 1, 0))
    out = J(cnt, 1, 0)
    c = d.first_child[idx]
    cnt = 0
    while (c > 0) {
        cnt = cnt + 1
        out[cnt] = c
        c = d.next_sib[c]
    }
    return(out)
}

real matrix _didimp_jmat(struct _didimp_jdoc scalar d, real scalar idx)
{
    real colvector rnodes, cnodes
    real scalar nr, nc, r, c
    real matrix M
    if (idx <= 0) return(J(0, 0, 0))
    if (d.ntype[idx] != 5) return(J(0, 0, 0))
    rnodes = _didimp_jchildren(d, idx)
    nr = rows(rnodes)
    if (nr == 0) return(J(0, 0, 0))
    cnodes = _didimp_jchildren(d, rnodes[1])
    nc = rows(cnodes)
    M = J(nr, nc, .)
    for (r = 1; r <= nr; r++) {
        cnodes = _didimp_jchildren(d, rnodes[r])
        for (c = 1; c <= nc; c++) {
            M[r, c] = _didimp_jnum(d, cnodes[c])
        }
    }
    return(M)
}

void _didimp_set_local_num(string scalar key, real scalar val)
{
    if (!missing(val)) {
        st_local("_di_" + key, strtrim(strofreal(val, "%24.17g")))
    }
}

string scalar _didimp_ev_label(string scalar prefix, real scalar t)
{
    if (t < 0) return(prefix + "_m" + strtrim(strofreal(abs(t), "%20.0f")))
    return(prefix + "_" + strtrim(strofreal(t, "%20.0f")))
}

real matrix _didimp_parse_dcdh_horizons(struct _didimp_jdoc scalar d, real scalar arr_idx)
{
    real colvector items
    real scalar n, i, it
    real matrix M
    items = _didimp_jchildren(d, arr_idx)
    n = rows(items)
    if (n == 0) return(J(0, 8, 0))
    M = J(n, 8, .)
    for (i = 1; i <= n; i++) {
        it = items[i]
        M[i, 1] = _didimp_jnum(d, _didimp_jget(d, it, "event_time"))
        M[i, 2] = _didimp_jnum(d, _didimp_jget(d, it, "estimate"))
        M[i, 3] = _didimp_jnum(d, _didimp_jget(d, it, "se_analytical"))
        M[i, 4] = _didimp_jnum(d, _didimp_jget(d, it, "se_bootstrap"))
        M[i, 5] = _didimp_jnum(d, _didimp_jget(d, it, "ci_lower"))
        M[i, 6] = _didimp_jnum(d, _didimp_jget(d, it, "ci_upper"))
        M[i, 7] = _didimp_jnum(d, _didimp_jget(d, it, "p_value"))
        M[i, 8] = _didimp_jnum(d, _didimp_jget(d, it, "n_switchers"))
    }
    return(M)
}

real matrix _didimp_parse_honest_points(struct _didimp_jdoc scalar d, real scalar fam_idx)
{
    real colvector pts
    real scalar n, i, pt, idn, cin
    real matrix M
    pts = _didimp_jchildren(d, _didimp_jget(d, fam_idx, "points"))
    n = rows(pts)
    if (n == 0) return(J(0, 5, 0))
    M = J(n, 5, .)
    for (i = 1; i <= n; i++) {
        pt = pts[i]
        M[i, 1] = _didimp_jnum(d, _didimp_jget(d, pt, "param"))
        idn = _didimp_jget(d, pt, "identified_set")
        if (idn > 0 & _didimp_jnum(d, _didimp_jget(d, idn, "empty")) == 0) {
            M[i, 2] = _didimp_jnum(d, _didimp_jget(d, idn, "lower"))
            M[i, 3] = _didimp_jnum(d, _didimp_jget(d, idn, "upper"))
        }
        cin = _didimp_jget(d, pt, "confidence_interval")
        if (cin > 0 & _didimp_jnum(d, _didimp_jget(d, cin, "empty")) == 0) {
            M[i, 4] = _didimp_jnum(d, _didimp_jget(d, cin, "lower"))
            M[i, 5] = _didimp_jnum(d, _didimp_jget(d, cin, "upper"))
        }
    }
    return(M)
}

void _didimp_extract_all(
    string scalar json_path, string scalar method,
    string scalar b_name, string scalar V_name,
    string scalar es_name, string scalar dc_pl_name, string scalar dc_dy_name,
    string scalar hd_sd_name, string scalar hd_rm_name)
{
    real scalar fh, sz, root, panel, sa, att, att_eq, diag, dc, dm, dmp, wald, hd, hsd, hrm, bd
    real scalar esi, i, n_es, n_pl, n_dy, k_bV
    string scalar text
    struct _didimp_jdoc scalar d
    real colvector items, et_nodes, beta_nodes
    real rowvector b_vec
    real matrix V_mat, M_es, M_pl, M_dy, M_sd, M_rm
    string matrix stripe, rstripe

    fh = fopen(json_path, "r")
    fseek(fh, 0, 1)
    sz = ftell(fh)
    fseek(fh, 0, -1)
    text = fread(fh, sz)
    fclose(fh)

    _didimp_jdoc_init(d, text)
    root = _didimp_jp_val(d)

    // Panel & timing metadata
    panel = _didimp_jget(d, root, "panel")
    _didimp_set_local_num("N",         _didimp_jnum(d, _didimp_jget(d, panel, "n_obs")))
    _didimp_set_local_num("N_units",   _didimp_jnum(d, _didimp_jget(d, panel, "n_units")))
    _didimp_set_local_num("N_periods", _didimp_jnum(d, _didimp_jget(d, panel, "n_periods")))
    _didimp_set_local_num("N_clust",   _didimp_jnum(d, _didimp_jget(d, panel, "n_clusters")))
    _didimp_set_local_num("threads",   _didimp_jnum(d, _didimp_jget(d, root, "threads_resolved")))
    _didimp_set_local_num("load_ms",   _didimp_jnum(d, _didimp_jget(d, root, "load_ms")))
    _didimp_set_local_num("elapsed_ms",_didimp_jnum(d, _didimp_jget(d, root, "elapsed_ms")))
    _didimp_set_local_num("total_ms",  _didimp_jnum(d, _didimp_jget(d, root, "total_ms")))

    st_local("_di_has_bV", "0")
    st_local("_di_has_es", "0")
    st_local("_di_has_dc_pl", "0")
    st_local("_di_has_dc_dy", "0")
    st_local("_di_has_hd_sd", "0")
    st_local("_di_has_hd_rm", "0")
    st_local("_di_bV_source", "")

    // 1. Sun & Abraham (2021)
    sa = _didimp_jget(d, root, "sun_abraham")
    if (sa > 0) {
        _didimp_set_local_num("sa_applicable", _didimp_jnum(d, _didimp_jget(d, sa, "applicable")))
        if (_didimp_jnum(d, _didimp_jget(d, sa, "applicable")) == 1) {
            att = _didimp_jget(d, sa, "att_overall")
            _didimp_set_local_num("att_overall",    _didimp_jnum(d, _didimp_jget(d, att, "estimate")))
            _didimp_set_local_num("att_overall_se", _didimp_jnum(d, _didimp_jget(d, att, "std_error")))
            _didimp_set_local_num("att_overall_t",  _didimp_jnum(d, _didimp_jget(d, att, "t_stat")))
            _didimp_set_local_num("att_overall_p",  _didimp_jnum(d, _didimp_jget(d, att, "p_value")))
            _didimp_set_local_num("att_overall_lb", _didimp_jnum(d, _didimp_jget(d, att, "ci_lower")))
            _didimp_set_local_num("att_overall_ub", _didimp_jnum(d, _didimp_jget(d, att, "ci_upper")))

            att_eq = _didimp_jget(d, sa, "att_equal_horizon")
            _didimp_set_local_num("att_eq_horizon",    _didimp_jnum(d, _didimp_jget(d, att_eq, "estimate")))
            _didimp_set_local_num("att_eq_horizon_se", _didimp_jnum(d, _didimp_jget(d, att_eq, "std_error")))

            diag = _didimp_jget(d, sa, "diagnostics")
            _didimp_set_local_num("sa_rank",      _didimp_jnum(d, _didimp_jget(d, diag, "design_rank")))
            _didimp_set_local_num("sa_dof_scale", _didimp_jnum(d, _didimp_jget(d, diag, "dof_scale_factor")))

            items = _didimp_jchildren(d, _didimp_jget(d, sa, "event_study"))
            n_es = rows(items)
            if (n_es > 0) {
                M_es = J(n_es, 9, .)
                rstripe = J(n_es, 2, "")
                for (i = 1; i <= n_es; i++) {
                    M_es[i, 1] = _didimp_jnum(d, _didimp_jget(d, items[i], "event_time"))
                    M_es[i, 2] = _didimp_jnum(d, _didimp_jget(d, items[i], "estimate"))
                    M_es[i, 3] = _didimp_jnum(d, _didimp_jget(d, items[i], "std_error"))
                    M_es[i, 4] = _didimp_jnum(d, _didimp_jget(d, items[i], "t_stat"))
                    M_es[i, 5] = _didimp_jnum(d, _didimp_jget(d, items[i], "p_value"))
                    M_es[i, 6] = _didimp_jnum(d, _didimp_jget(d, items[i], "ci_lower"))
                    M_es[i, 7] = _didimp_jnum(d, _didimp_jget(d, items[i], "ci_upper"))
                    M_es[i, 8] = _didimp_jnum(d, _didimp_jget(d, items[i], "n_cohorts"))
                    M_es[i, 9] = _didimp_jnum(d, _didimp_jget(d, items[i], "total_weight"))
                    rstripe[i, 2] = _didimp_ev_label("ev", M_es[i, 1])
                }
                st_matrix(es_name, M_es)
                st_matrixrowstripe(es_name, rstripe)
                st_matrixcolstripe(es_name, (J(9, 1, ""),
                    ("event_time" \ "estimate" \ "std_error" \ "t_stat" \ "p_value" \
                     "ci_lower" \ "ci_upper" \ "n_cohorts" \ "total_weight")))
                st_local("_di_has_es", "1")

                V_mat = _didimp_jmat(d, _didimp_jget(d, sa, "vcov"))
                if (rows(V_mat) == n_es & cols(V_mat) == n_es) {
                    b_vec = M_es[., 2]'
                    V_mat = 0.5 * (V_mat + V_mat')
                    st_matrix(b_name, b_vec)
                    st_matrix(V_name, V_mat)
                    st_matrixcolstripe(b_name, rstripe)
                    st_matrixrowstripe(V_name, rstripe)
                    st_matrixcolstripe(V_name, rstripe)
                    st_local("_di_has_bV", "1")
                    st_local("_di_bV_source", "sun_abraham")
                }
            }
        }
    }

    // 2. de Chaisemartin & D'Haultfoeuille (2020/2024)
    dc = _didimp_jget(d, root, "dcdh")
    if (dc > 0) {
        _didimp_set_local_num("dcdh_applicable", _didimp_jnum(d, _didimp_jget(d, dc, "applicable")))
        if (_didimp_jnum(d, _didimp_jget(d, dc, "applicable")) == 1) {
            dm = _didimp_jget(d, dc, "did_m")
            _didimp_set_local_num("did_m",           _didimp_jnum(d, _didimp_jget(d, dm, "estimate")))
            _didimp_set_local_num("did_m_se",        _didimp_jnum(d, _didimp_jget(d, dm, "se_analytical")))
            _didimp_set_local_num("did_m_se_boot",   _didimp_jnum(d, _didimp_jget(d, dm, "se_bootstrap")))
            _didimp_set_local_num("did_m_p",         _didimp_jnum(d, _didimp_jget(d, dm, "p_value")))
            _didimp_set_local_num("did_m_lb",        _didimp_jnum(d, _didimp_jget(d, dm, "ci_lower")))
            _didimp_set_local_num("did_m_ub",        _didimp_jnum(d, _didimp_jget(d, dm, "ci_upper")))
            _didimp_set_local_num("did_m_joiners",   _didimp_jnum(d, _didimp_jget(d, dm, "joiners_estimate")))
            _didimp_set_local_num("did_m_leavers",   _didimp_jnum(d, _didimp_jget(d, dm, "leavers_estimate")))
            _didimp_set_local_num("did_m_switchers", _didimp_jnum(d, _didimp_jget(d, dm, "n_switchers")))
            _didimp_set_local_num("did_m_stayers",   _didimp_jnum(d, _didimp_jget(d, dm, "n_stayers")))

            dmp = _didimp_jget(d, dc, "did_m_placebo")
            _didimp_set_local_num("did_m_pl",    _didimp_jnum(d, _didimp_jget(d, dmp, "estimate")))
            _didimp_set_local_num("did_m_pl_se", _didimp_jnum(d, _didimp_jget(d, dmp, "se_analytical")))
            _didimp_set_local_num("did_m_pl_p",  _didimp_jnum(d, _didimp_jget(d, dmp, "p_value")))

            wald = _didimp_jget(d, dc, "joint_placebo_test")
            _didimp_set_local_num("placebo_wald",    _didimp_jnum(d, _didimp_jget(d, wald, "statistic")))
            _didimp_set_local_num("placebo_wald_df", _didimp_jnum(d, _didimp_jget(d, wald, "df")))
            _didimp_set_local_num("placebo_wald_p",  _didimp_jnum(d, _didimp_jget(d, wald, "p_value")))

            M_pl = _didimp_parse_dcdh_horizons(d, _didimp_jget(d, dc, "placebos"))
            M_dy = _didimp_parse_dcdh_horizons(d, _didimp_jget(d, dc, "dynamic"))
            n_pl = rows(M_pl)
            n_dy = rows(M_dy)

            stripe = (J(8, 1, ""),
                ("event_time" \ "estimate" \ "se_analytical" \ "se_bootstrap" \
                 "ci_lower" \ "ci_upper" \ "p_value" \ "n_switchers"))

            if (n_pl > 0) {
                rstripe = J(n_pl, 2, "")
                for (i = 1; i <= n_pl; i++) rstripe[i, 2] = _didimp_ev_label("pl", M_pl[i, 1])
                st_matrix(dc_pl_name, M_pl)
                st_matrixrowstripe(dc_pl_name, rstripe)
                st_matrixcolstripe(dc_pl_name, stripe)
                st_local("_di_has_dc_pl", "1")
            }
            if (n_dy > 0) {
                rstripe = J(n_dy, 2, "")
                for (i = 1; i <= n_dy; i++) rstripe[i, 2] = _didimp_ev_label("dy", M_dy[i, 1])
                st_matrix(dc_dy_name, M_dy)
                st_matrixrowstripe(dc_dy_name, rstripe)
                st_matrixcolstripe(dc_dy_name, stripe)
                st_local("_di_has_dc_dy", "1")
            }

            // If e(b), e(V) not already posted from Sun-Abraham, post dCDH event-study (or DID_M)
            if (st_local("_di_has_bV") == "0") {
                k_bV = n_pl + n_dy
                V_mat = _didimp_jmat(d, _didimp_jget(d, dc, "vcov_analytical"))
                if (rows(V_mat) == 0) V_mat = _didimp_jmat(d, _didimp_jget(d, dc, "vcov_bootstrap"))
                if (k_bV > 0 & rows(V_mat) == k_bV & cols(V_mat) == k_bV) {
                    b_vec = J(1, k_bV, .)
                    rstripe = J(k_bV, 2, "")
                    for (i = 1; i <= n_pl; i++) {
                        b_vec[1, i] = M_pl[i, 2]
                        rstripe[i, 2] = _didimp_ev_label("pl", M_pl[i, 1])
                    }
                    for (i = 1; i <= n_dy; i++) {
                        b_vec[1, n_pl + i] = M_dy[i, 2]
                        rstripe[n_pl + i, 2] = _didimp_ev_label("dy", M_dy[i, 1])
                    }
                    V_mat = 0.5 * (V_mat + V_mat')
                    st_matrix(b_name, b_vec)
                    st_matrix(V_name, V_mat)
                    st_matrixcolstripe(b_name, rstripe)
                    st_matrixrowstripe(V_name, rstripe)
                    st_matrixcolstripe(V_name, rstripe)
                    st_local("_di_has_bV", "1")
                    st_local("_di_bV_source", "dcdh")
                }
                else if (!missing(_didimp_jnum(d, _didimp_jget(d, dm, "estimate")))) {
                    b_vec = J(1, 1, _didimp_jnum(d, _didimp_jget(d, dm, "estimate")))
                    V_mat = J(1, 1, _didimp_jnum(d, _didimp_jget(d, dm, "se_analytical"))^2)
                    if (missing(V_mat[1, 1])) {
                        V_mat[1, 1] = _didimp_jnum(d, _didimp_jget(d, dm, "se_bootstrap"))^2
                    }
                    if (!missing(V_mat[1, 1])) {
                        rstripe = ("", "did_m")
                        st_matrix(b_name, b_vec)
                        st_matrix(V_name, V_mat)
                        st_matrixcolstripe(b_name, rstripe)
                        st_matrixrowstripe(V_name, rstripe)
                        st_matrixcolstripe(V_name, rstripe)
                        st_local("_di_has_bV", "1")
                        st_local("_di_bV_source", "dcdh_did_m")
                    }
                }
            }
        }
    }

    // 3. Rambachan & Roth (2023) HonestDiD (nested under `honest_did` or top-level for `honestdid`)
    hd = (method == "honestdid") ? root : _didimp_jget(d, root, "honest_did")
    if (hd > 0 & d.ntype[hd] == 6) {
        st_local("_di_honest_source", _didimp_jstr(d, _didimp_jget(d, hd, "source")))
        hsd = _didimp_jget(d, hd, "smoothness_sd")
        hrm = _didimp_jget(d, hd, "relative_magnitude_rm")

        if (hsd > 0 & d.ntype[hsd] == 6) {
            _didimp_set_local_num("honest_orig",    _didimp_jnum(d, _didimp_jget(d, hsd, "original_estimate")))
            _didimp_set_local_num("honest_orig_se", _didimp_jnum(d, _didimp_jget(d, hsd, "original_se")))
            bd = _didimp_jget(d, hsd, "breakdown")
            _didimp_set_local_num("honest_sd_bd_id", _didimp_jnum(d, _didimp_jget(d, bd, "identified_set_breakdown")))
            _didimp_set_local_num("honest_sd_bd_ci", _didimp_jnum(d, _didimp_jget(d, bd, "confidence_set_breakdown")))

            M_sd = _didimp_parse_honest_points(d, hsd)
            if (rows(M_sd) > 0) {
                st_matrix(hd_sd_name, M_sd)
                st_matrixcolstripe(hd_sd_name, (J(5, 1, ""),
                    ("M" \ "id_lower" \ "id_upper" \ "ci_lower" \ "ci_upper")))
                st_local("_di_has_hd_sd", "1")
            }
        }

        if (hrm > 0 & d.ntype[hrm] == 6) {
            bd = _didimp_jget(d, hrm, "breakdown")
            _didimp_set_local_num("honest_rm_bd_id", _didimp_jnum(d, _didimp_jget(d, bd, "identified_set_breakdown")))
            _didimp_set_local_num("honest_rm_bd_ci", _didimp_jnum(d, _didimp_jget(d, bd, "confidence_set_breakdown")))

            M_rm = _didimp_parse_honest_points(d, hrm)
            if (rows(M_rm) > 0) {
                st_matrix(hd_rm_name, M_rm)
                st_matrixcolstripe(hd_rm_name, (J(5, 1, ""),
                    ("M_bar" \ "id_lower" \ "id_upper" \ "ci_lower" \ "ci_upper")))
                st_local("_di_has_hd_rm", "1")
            }
        }

        if (method == "honestdid" & st_local("_di_has_bV") == "0") {
            esi = _didimp_jget(d, hd, "event_study_input")
            et_nodes = _didimp_jchildren(d, _didimp_jget(d, esi, "event_times"))
            beta_nodes = _didimp_jchildren(d, _didimp_jget(d, esi, "beta"))
            V_mat = _didimp_jmat(d, _didimp_jget(d, esi, "vcov"))
            k_bV = rows(beta_nodes)
            if (k_bV > 0 & rows(et_nodes) == k_bV & rows(V_mat) == k_bV & cols(V_mat) == k_bV) {
                b_vec = J(1, k_bV, .)
                rstripe = J(k_bV, 2, "")
                for (i = 1; i <= k_bV; i++) {
                    b_vec[1, i] = _didimp_jnum(d, beta_nodes[i])
                    rstripe[i, 2] = _didimp_ev_label("ev", _didimp_jnum(d, et_nodes[i]))
                }
                V_mat = 0.5 * (V_mat + V_mat')
                st_matrix(b_name, b_vec)
                st_matrix(V_name, V_mat)
                st_matrixcolstripe(b_name, rstripe)
                st_matrixrowstripe(V_name, rstripe)
                st_matrixcolstripe(V_name, rstripe)
                st_local("_di_has_bV", "1")
                st_local("_di_bV_source", "honestdid")
            }
        }
    }
}

end
