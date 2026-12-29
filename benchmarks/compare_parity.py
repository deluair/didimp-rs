"""Compare Rust release CLI (didimp) against independent Python oracle on parity and scale datasets.

Verifies every deterministic numerical output to tolerance 1e-9:
  - Sun & Abraham (2021) IW event-study betas, SEs, t-stats, p-values, CIs, vcov,
    cohort cells, and overall/equal-horizon ATT across all 4 variance/DOF variants.
  - de Chaisemartin & D'Haultfoeuille (2020/2024) DID_M, DID_M^+, DID_M^-, DID_M^pl,
    dynamic DID_l, placebo DID_l^pl, normalized doses, analytical IF SEs, full
    analytical covariance matrix, and analytical joint placebo Wald test.
  - Rambachan & Roth (2023) HonestDiD identified-set endpoints (Delta^SD and Delta^RM),
    FLCI weights/center/half-length/SE/bias/CIs, identified-set and FLCI breakdowns,
    and deterministic Conditional ARP CIs.

Also reports MC-comparable metrics (dCDH bootstrap SEs and Hybrid ARP CIs) and
prints a clean JSON parity + wall-clock speedup summary.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
DATA_DIR = BENCH_DIR / "data"
REPO_ROOT = BENCH_DIR.parent
TOL = 1e-9


def find_rust_bin() -> Path:
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    candidates = []
    if cargo_target:
        candidates.append(Path(cargo_target) / "release" / "didimp")
    candidates.append(REPO_ROOT / "target" / "release" / "didimp")
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(f"Could not find compiled didimp release binary in {candidates}")


def run_cmd_json(cmd: list[str], out_path: Path) -> tuple[dict[str, Any], float]:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if out_path.is_file():
        return json.loads(out_path.read_text(encoding="utf-8")), wall_ms
    return json.loads(proc.stdout), wall_ms


class DiffTracker:
    def __init__(self, tol: float = TOL) -> None:
        self.tol = tol
        self.max_diff = 0.0
        self.n_checked = 0
        self.failures: list[dict[str, Any]] = []
        self.worst_key = ""

    def check_scalar(self, key: str, r_val: float | None, p_val: float | None) -> None:
        if r_val is None and p_val is None:
            self.n_checked += 1
            return
        if r_val is None or p_val is None:
            self.failures.append({"key": key, "rust": r_val, "python": p_val, "diff": math.inf})
            return
        diff = abs(float(r_val) - float(p_val))
        self.n_checked += 1
        if diff > self.max_diff:
            self.max_diff = diff
            self.worst_key = key
        if not math.isfinite(diff) or diff > self.tol:
            self.failures.append({"key": key, "rust": r_val, "python": p_val, "diff": diff})

    def check_matrix(self, prefix: str, r_mat: list[list[float]], p_mat: list[list[float]]) -> None:
        if len(r_mat) != len(p_mat):
            self.failures.append({"key": prefix, "rust": len(r_mat), "python": len(p_mat), "diff": math.inf})
            return
        for i, (r_row, p_row) in enumerate(zip(r_mat, p_mat, strict=True)):
            if len(r_row) != len(p_row):
                self.failures.append({"key": f"{prefix}[{i}]", "rust": len(r_row), "python": len(p_row), "diff": math.inf})
                return
            for j, (rv, pv) in enumerate(zip(r_row, p_row, strict=True)):
                self.check_scalar(f"{prefix}[{i},{j}]", rv, pv)

    def check_interval(self, prefix: str, r_iv: dict[str, Any] | None, p_iv: dict[str, Any] | None) -> None:
        if r_iv is None and p_iv is None:
            self.n_checked += 1
            return
        if r_iv is None or p_iv is None:
            self.failures.append({"key": prefix, "rust": r_iv, "python": p_iv, "diff": math.inf})
            return
        if bool(r_iv.get("empty")) != bool(p_iv.get("empty")):
            self.failures.append({"key": f"{prefix}.empty", "rust": r_iv, "python": p_iv, "diff": math.inf})
            return
        self.n_checked += 1
        if not r_iv.get("empty"):
            self.check_scalar(f"{prefix}.lower", r_iv["lower"], p_iv["lower"])
            self.check_scalar(f"{prefix}.upper", r_iv["upper"], p_iv["upper"])

    def summary(self) -> dict[str, Any]:
        return {
            "pass": len(self.failures) == 0,
            "tolerance": self.tol,
            "n_checked": self.n_checked,
            "max_abs_diff": self.max_diff,
            "worst_key": self.worst_key,
            "n_failures": len(self.failures),
            "sample_failures": self.failures[:10],
        }


def compare_sunab(prefix: str, r_sa: dict[str, Any], p_sa: dict[str, Any], tr: DiffTracker) -> None:
    if bool(r_sa.get("applicable")) != bool(p_sa.get("applicable")):
        tr.failures.append({"key": f"{prefix}.applicable", "rust": r_sa.get("applicable"), "python": p_sa.get("applicable"), "diff": math.inf})
        return
    if not r_sa.get("applicable"):
        return
    for variant in ("plug_in_nested", "plug_in_full", "full_if_nested", "plug_in_asymptotic"):
        rv = r_sa[variant]
        pv = p_sa[variant]
        vp = f"{prefix}.{variant}"
        tr.check_scalar(f"{vp}.dof_scale_factor", rv["diagnostics"]["dof_scale_factor"], pv["diagnostics"]["dof_scale_factor"])
        for att_key in ("att_overall", "att_equal_horizon"):
            ra, pa = rv.get(att_key), pv.get(att_key)
            if ra is None or pa is None:
                tr.check_scalar(f"{vp}.{att_key}", None if ra is None else 1.0, None if pa is None else 1.0)
            else:
                for field in ("estimate", "std_error", "t_stat", "p_value", "ci_lower", "ci_upper"):
                    tr.check_scalar(f"{vp}.{att_key}.{field}", ra[field], pa[field])
        r_es, p_es = rv["event_study"], pv["event_study"]
        if len(r_es) != len(p_es):
            tr.failures.append({"key": f"{vp}.event_study.len", "rust": len(r_es), "python": len(p_es), "diff": math.inf})
            continue
        for re_row, pe_row in zip(r_es, p_es, strict=True):
            et = re_row["event_time"]
            if et != pe_row["event_time"]:
                tr.failures.append({"key": f"{vp}.event_time", "rust": et, "python": pe_row["event_time"], "diff": math.inf})
                continue
            for field in ("estimate", "std_error", "t_stat", "p_value", "ci_lower", "ci_upper", "total_weight"):
                tr.check_scalar(f"{vp}.es[{et}].{field}", re_row[field], pe_row[field])
        tr.check_matrix(f"{vp}.vcov", rv["vcov"], pv["vcov"])
        if "cohort_cells" in rv and "cohort_cells" in pv:
            rc, pc = rv["cohort_cells"], pv["cohort_cells"]
            if len(rc) != len(pc):
                tr.failures.append({"key": f"{vp}.cohort_cells.len", "rust": len(rc), "python": len(pc), "diff": math.inf})
            else:
                for r_cell, p_cell in zip(rc, pc, strict=True):
                    tag = f"{vp}.cell({r_cell['cohort']},{r_cell['event_time']})"
                    for field in ("estimate", "std_error", "cohort_share", "cell_weight"):
                        tr.check_scalar(f"{tag}.{field}", r_cell[field], p_cell[field])


def compare_dcdh(
    prefix: str,
    r_dc: dict[str, Any],
    p_dc: dict[str, Any],
    r_dc_noboot: dict[str, Any] | None,
    tr: DiffTracker,
) -> dict[str, Any]:
    mc_notes: dict[str, Any] = {}
    for skey in ("did_m", "did_m_placebo"):
        rs, ps = r_dc.get(skey), p_dc.get(skey)
        if rs is None or ps is None:
            tr.check_scalar(f"{prefix}.{skey}", None if rs is None else 1.0, None if ps is None else 1.0)
            continue
        for field in ("estimate", "se_analytical", "joiners_estimate", "leavers_estimate", "total_switcher_weight", "joiner_weight", "leaver_weight"):
            tr.check_scalar(f"{prefix}.{skey}.{field}", rs[field], ps[field])
        if rs.get("se_bootstrap") is not None and ps.get("se_bootstrap") is not None:
            rel = abs(rs["se_bootstrap"] - ps["se_bootstrap"]) / max(ps["se_bootstrap"], 1e-12)
            mc_notes[f"{skey}_se_boot_rel_diff"] = round(rel, 5)
            mc_notes[f"{skey}_se_boot_rust"] = rs["se_bootstrap"]
            mc_notes[f"{skey}_se_boot_python"] = ps["se_bootstrap"]

    for hkey in ("placebos", "dynamic"):
        rh, ph = r_dc[hkey], p_dc[hkey]
        if len(rh) != len(ph):
            tr.failures.append({"key": f"{prefix}.{hkey}.len", "rust": len(rh), "python": len(ph), "diff": math.inf})
            continue
        for rr, pp in zip(rh, ph, strict=True):
            et = rr["event_time"]
            for field in ("estimate", "se_analytical", "normalized_estimate", "mean_instantaneous_dose", "mean_cumulative_dose", "total_switcher_weight"):
                tr.check_scalar(f"{prefix}.{hkey}[{et}].{field}", rr[field], pp[field])

    tr.check_matrix(f"{prefix}.vcov_analytical", r_dc["vcov_analytical"], p_dc["vcov_analytical"])
    if r_dc_noboot is not None and p_dc.get("joint_placebo_test_analytical") is not None:
        rw = r_dc_noboot.get("joint_placebo_test")
        pw = p_dc["joint_placebo_test_analytical"]
        if rw is None:
            tr.failures.append({"key": f"{prefix}.joint_placebo_test", "rust": None, "python": pw, "diff": math.inf})
        else:
            tr.check_scalar(f"{prefix}.joint_placebo_test.statistic", rw["statistic"], pw["statistic"])
            tr.check_scalar(f"{prefix}.joint_placebo_test.p_value", rw["p_value"], pw["p_value"])
    return mc_notes


def compare_honest(prefix: str, r_hd: dict[str, Any], p_hd: dict[str, Any], tr: DiffTracker) -> dict[str, Any]:
    mc_notes: dict[str, Any] = {}
    for key in ("smoothness_sd", "relative_magnitude_rm"):
        rh, ph = r_hd[key], p_hd[key]
        hp = f"{prefix}.{key}"
        tr.check_scalar(f"{hp}.original_estimate", rh["original_estimate"], ph["original_estimate"])
        tr.check_scalar(f"{hp}.original_se", rh["original_se"], ph["original_se"])
        tr.check_scalar(f"{hp}.original_ci[0]", rh["original_ci"][0], ph["original_ci"][0])
        tr.check_scalar(f"{hp}.original_ci[1]", rh["original_ci"][1], ph["original_ci"][1])

        for rp, pp in zip(rh["points"], ph["points"], strict=True):
            param = rp["param"]
            tr.check_scalar(f"{hp}[{param}].param", param, pp["param"])
            tr.check_interval(f"{hp}[{param}].identified_set", rp["identified_set"], pp["identified_set"])
            if key == "smoothness_sd":
                tr.check_interval(f"{hp}[{param}].flci_ci", rp["confidence_interval"], pp["confidence_interval"])
                rf, pf = rp["flci_details"], pp["flci_details"]
                for field in ("center", "half_length", "std_error", "worst_case_bias"):
                    tr.check_scalar(f"{hp}[{param}].flci.{field}", rf[field], pf[field])
                for wi, (rw, pw) in enumerate(zip(rf["optimal_weights"], pf["optimal_weights"], strict=True)):
                    tr.check_scalar(f"{hp}[{param}].flci.w[{wi}]", rw, pw)
            else:
                # Hybrid ARP uses separate RNG streams for MC cutoff c_LF(kappa); report as MC note.
                rc, pc = rp["confidence_interval"], pp["confidence_interval"]
                if rc and pc and not rc.get("empty") and not pc.get("empty"):
                    mc_notes[f"rm_hybrid_{param}_diff"] = {
                        "lower_abs_diff": round(abs(rc["lower"] - pc["lower"]), 6),
                        "upper_abs_diff": round(abs(rc["upper"] - pc["upper"]), 6),
                    }

        rb, pb = rh["breakdown"], ph["breakdown"]
        tr.check_scalar(f"{hp}.breakdown.id", rb["identified_set_breakdown"], pb["identified_set_breakdown"])
        if key == "smoothness_sd":
            tr.check_scalar(f"{hp}.breakdown.flci", rb["confidence_set_breakdown"], pb["confidence_set_breakdown"])

    if r_hd.get("conditional_arp_rm") and p_hd.get("conditional_arp_rm"):
        for rc, pc in zip(r_hd["conditional_arp_rm"], p_hd["conditional_arp_rm"], strict=True):
            mb = rc["m_bar"]
            tr.check_interval(f"{prefix}.cond_arp_rm[{mb}]", rc["confidence_interval"], pc["confidence_interval"])
    return mc_notes


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Rust vs Python parity and report speedup summary")
    parser.add_argument("--parity-csv", type=Path, default=DATA_DIR / "parity.csv")
    parser.add_argument("--scale-csv", type=Path, default=DATA_DIR / "scale.csv")
    parser.add_argument("--switching-csv", type=Path, default=DATA_DIR / "parity_switching.csv")
    parser.add_argument("--python-json", type=Path, default=BENCH_DIR / "python_results.json")
    parser.add_argument("--out-json", type=Path, default=BENCH_DIR / "parity_summary.json")
    parser.add_argument("--bootstrap-reps", type=int, default=200)
    parser.add_argument("--scale-runs", type=int, default=3)
    parser.add_argument("--skip-python", action="store_true")
    args = parser.parse_args()

    rust_bin = find_rust_bin()
    if not args.skip_python:
        subprocess.run(
            [
                sys.executable,
                str(BENCH_DIR / "bench_python.py"),
                "--parity-csv", str(args.parity_csv),
                "--scale-csv", str(args.scale_csv),
                "--switching-csv", str(args.switching_csv),
                "--output", str(args.python_json),
                "--bootstrap-reps", str(args.bootstrap_reps),
                "--scale-runs", str(args.scale_runs),
            ],
            check=True,
        )

    py_data = json.loads(args.python_json.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        r_par_path = tmp_dir / "rust_parity.json"
        r_par, _ = run_cmd_json(
            [str(rust_bin), "parity", "--input", str(args.parity_csv), "--output", str(r_par_path),
             "--bootstrap-reps", str(args.bootstrap_reps), "--seed", "42"],
            r_par_path,
        )
        r_par_nb_path = tmp_dir / "rust_parity_noboot.json"
        r_par_nb, _ = run_cmd_json(
            [str(rust_bin), "parity", "--input", str(args.parity_csv), "--output", str(r_par_nb_path), "--no-bootstrap"],
            r_par_nb_path,
        )

        r_sw_data = None
        r_sw_nb = None
        if args.switching_csv.is_file() and "parity_switching" in py_data:
            r_sw_path = tmp_dir / "rust_switching.json"
            r_sw_data, _ = run_cmd_json(
                [str(rust_bin), "parity", "--input", str(args.switching_csv), "--output", str(r_sw_path),
                 "--bootstrap-reps", str(args.bootstrap_reps), "--seed", "42"],
                r_sw_path,
            )
            r_sw_nb_path = tmp_dir / "rust_switching_noboot.json"
            r_sw_nb, _ = run_cmd_json(
                [str(rust_bin), "parity", "--input", str(args.switching_csv), "--output", str(r_sw_nb_path), "--no-bootstrap"],
                r_sw_nb_path,
            )

        # Rust parity on scale.csv (exact numerical comparison too!)
        r_sc_par_path = tmp_dir / "rust_scale_parity.json"
        r_sc_par, _ = run_cmd_json(
            [str(rust_bin), "parity", "--input", str(args.scale_csv), "--output", str(r_sc_par_path),
             "--bootstrap-reps", str(args.bootstrap_reps), "--seed", "42"],
            r_sc_par_path,
        )
        r_sc_nb_path = tmp_dir / "rust_scale_noboot.json"
        r_sc_nb, _ = run_cmd_json(
            [str(rust_bin), "parity", "--input", str(args.scale_csv), "--output", str(r_sc_nb_path), "--no-bootstrap"],
            r_sc_nb_path,
        )

        # Rust cold + warm median benchmarks on parity.csv and scale.csv
        r_bp_path = tmp_dir / "rust_bench_parity.json"
        r_bp, _ = run_cmd_json(
            [str(rust_bin), "bench", "--input", str(args.parity_csv), "--output", str(r_bp_path),
             "--runs", str(args.scale_runs), "--bootstrap-reps", str(args.bootstrap_reps), "--seed", "42"],
            r_bp_path,
        )
        r_bs_path = tmp_dir / "rust_bench_scale.json"
        r_bs, _ = run_cmd_json(
            [str(rust_bin), "bench", "--input", str(args.scale_csv), "--output", str(r_bs_path),
             "--runs", str(args.scale_runs), "--bootstrap-reps", str(args.bootstrap_reps), "--seed", "42"],
            r_bs_path,
        )

    tr_sa = DiffTracker(TOL)
    tr_dc = DiffTracker(TOL)
    tr_hd = DiffTracker(TOL)
    mc_notes: dict[str, Any] = {}

    compare_sunab("parity.sun_abraham", r_par["sun_abraham"], py_data["parity"]["sun_abraham"], tr_sa)
    mc_notes["parity_dcdh"] = compare_dcdh("parity.dcdh", r_par["dcdh"], py_data["parity"]["dcdh"], r_par_nb["dcdh"], tr_dc)
    mc_notes["parity_honest"] = compare_honest("parity.honest_did", r_par["honest_did"], py_data["parity"]["honest_did"], tr_hd)

    compare_sunab("scale.sun_abraham", r_sc_par["sun_abraham"], py_data["scale"]["sun_abraham"], tr_sa)
    mc_notes["scale_dcdh"] = compare_dcdh("scale.dcdh", r_sc_par["dcdh"], py_data["scale"]["dcdh"], r_sc_nb["dcdh"], tr_dc)
    compare_honest("scale.honest_did", r_sc_par["honest_did"], py_data["scale"]["honest_did"], tr_hd)

    if r_sw_data is not None and r_sw_nb is not None:
        compare_sunab("switching.sun_abraham", r_sw_data["sun_abraham"], py_data["parity_switching"]["sun_abraham"], tr_sa)
        mc_notes["switching_dcdh"] = compare_dcdh(
            "switching.dcdh", r_sw_data["dcdh"], py_data["parity_switching"]["dcdh"], r_sw_nb["dcdh"], tr_dc
        )
        mc_notes["switching_honest"] = compare_honest(
            "switching.honest_did", r_sw_data["honest_did"], py_data["parity_switching"]["honest_did"], tr_hd
        )

    py_par_ms = float(py_data["parity"]["median_ms"])
    py_sc_ms = float(py_data["scale"]["median_ms"])
    ru_par_ms = float(r_bp["median_ms"])
    ru_sc_ms = float(r_bs["median_ms"])

    py_sc_comp = py_data["scale"]["component_median_ms"]
    ru_sc_comp = r_bs["median_component_ms"]
    overall_pass = tr_sa.summary()["pass"] and tr_dc.summary()["pass"] and tr_hd.summary()["pass"]

    summary = {
        "overall_pass": overall_pass,
        "rust_binary": str(rust_bin),
        "tolerance": TOL,
        "parity": {
            "sun_abraham": tr_sa.summary(),
            "dcdh": tr_dc.summary(),
            "honest_did": tr_hd.summary(),
        },
        "mc_comparison_notes": mc_notes,
        "timings_and_speedup": {
            "parity_csv": {
                "rust_cold_ms": round(float(r_bp["cold_ms"]), 3),
                "rust_median_ms": round(ru_par_ms, 3),
                "python_cold_ms": round(float(py_data["parity"].get("cold_ms", py_par_ms)), 3),
                "python_median_ms": round(py_par_ms, 3),
                "speedup_x": round(py_par_ms / max(ru_par_ms, 1e-6), 2),
            },
            "scale_csv": {
                "rust_cold_ms": round(float(r_bs["cold_ms"]), 3),
                "rust_median_ms": round(ru_sc_ms, 3),
                "rust_csv_load_ms": round(float(r_bs["csv_load_ms"]), 3),
                "python_cold_ms": round(float(py_data["scale"].get("cold_ms", py_sc_ms)), 3),
                "python_median_ms": round(py_sc_ms, 3),
                "python_csv_load_ms": round(float(py_data["scale"]["load_ms"]), 3),
                "speedup_x": round(py_sc_ms / max(ru_sc_ms, 1e-6), 2),
                "components_ms": {
                    k: {
                        "rust_ms": round(float(ru_sc_comp[k]), 3),
                        "python_ms": round(float(py_sc_comp[k]), 3),
                        "speedup_x": round(float(py_sc_comp[k]) / max(float(ru_sc_comp[k]), 1e-6), 2),
                    }
                    for k in ("sun_abraham", "dcdh", "honest_did")
                },
            },
            "python_peak_rss_mb": round(float(py_data["meta"]["peak_rss_mb"]), 2),
        },
    }

    stata_json_path = BENCH_DIR / "stata_results.json"
    if stata_json_path.is_file():
        st_data = json.loads(stata_json_path.read_text(encoding="utf-8"))
        tr_st_sa = DiffTracker(TOL)
        tr_st_dc = DiffTracker(TOL)
        tr_st_hd = DiffTracker(TOL)
        compare_sunab("parity.sun_abraham", r_par["sun_abraham"], st_data["parity_metrics"]["sun_abraham"], tr_st_sa)
        compare_sunab("scale.sun_abraham", r_sc_par["sun_abraham"], st_data["scale_metrics"]["sun_abraham"], tr_st_sa)
        compare_dcdh("parity.dcdh", r_par["dcdh"], st_data["parity_metrics"]["dcdh"], r_par_nb["dcdh"], tr_st_dc)
        compare_dcdh("scale.dcdh", r_sc_par["dcdh"], st_data["scale_metrics"]["dcdh"], r_sc_nb["dcdh"], tr_st_dc)
        compare_honest("parity.honest_did", r_par["honest_did"], st_data["parity_metrics"]["honest_did"], tr_st_hd)
        compare_honest("scale.honest_did", r_sc_par["honest_did"], st_data["scale_metrics"]["honest_did"], tr_st_hd)
        st_pass = tr_st_sa.summary()["pass"] and tr_st_dc.summary()["pass"] and tr_st_hd.summary()["pass"]
        summary["stata_parity"] = {
            "pass": st_pass,
            "sun_abraham": tr_st_sa.summary(),
            "dcdh": tr_st_dc.summary(),
            "honest_did": tr_st_hd.summary(),
        }
        summary["overall_pass"] = bool(summary["overall_pass"] and st_pass)
        overall_pass = summary["overall_pass"]

    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not overall_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
