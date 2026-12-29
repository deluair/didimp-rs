"""Zero-dependency Python wrapper for the compiled ``didimp`` pure-Rust CLI binary.

Provides ergonomic access to all three econometric engines in ``didimp-rs``
without PyO3, CFFI, or compiled Python extension wheels:

1. **Sun & Abraham (2021)** interaction-weighted (IW) event-study estimator.
2. **de Chaisemartin & D'Haultfoeuille (2020, 2024)** ``DID_M``, ``DID_M^pl``,
   dynamic ``DID_l``, and placebo ``DID_l^pl`` estimators for staggered or
   non-staggered switching treatments.
3. **Rambachan & Roth (2023)** HonestDiD sensitivity analysis (``Delta^SD``
   FLCI, ``Delta^RM`` Hybrid/Conditional ARP, and breakdown values).

Only the Python standard library and :mod:`numpy` are required. Input panels
may be passed as a CSV path, a ``pandas.DataFrame`` (duck-typed; pandas is
optional), a column-oriented ``dict`` of 1D arrays/lists, a list of row dicts,
or a structured NumPy array.

Quick Doctest Example
---------------------
>>> panel = make_example_panel(n_units=24, n_periods=8, true_att=2.0)
>>> res = estimate(panel, bootstrap_reps=20, mc_draws=40, grid_points=20, threads=2)
>>> res.sun_abraham.applicable
True
>>> isinstance(res.sun_abraham.estimates, np.ndarray)
True
>>> res.sun_abraham.vcov.shape == (len(res.sun_abraham.event_times),) * 2
True
>>> round(float(res.sun_abraham.att_overall["estimate"]), 1)
2.0
>>> round(float(res.dcdh.did_m["estimate"]), 1)
2.0
>>> res.honest_did.smoothness_sd.params.dtype == np.float64
True
>>> float(res.honest_did.smoothness_sd.id_breakdown) > 0.0
True
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "DcdhResult",
    "DidimpError",
    "DidimpEstimateResult",
    "DidimpNotFoundError",
    "HonestDidFamilyResult",
    "HonestDidResult",
    "SunAbrahamResult",
    "dcdh",
    "estimate",
    "find_didimp_binary",
    "honest_did",
    "make_example_panel",
    "sun_abraham",
]


class DidimpError(RuntimeError):
    """Raised when the ``didimp`` binary returns a non-zero exit status."""


class DidimpNotFoundError(FileNotFoundError):
    """Raised when the compiled ``didimp`` binary cannot be located."""


def find_didimp_binary(binary: str | os.PathLike[str] | None = None) -> Path:
    """Locate the compiled ``didimp`` (or ``didimp-cli``) executable.

    Resolution order:
      1. Explicit ``binary`` argument.
      2. ``DIDIMP_BIN`` environment variable.
      3. Local workspace ``target/release`` and ``target/debug`` directories.
      4. ``$CARGO_TARGET_DIR/release`` and ``$CARGO_TARGET_DIR/debug``.
      5. ``didimp`` or ``didimp-cli`` on ``$PATH``.
    """
    exe_suffix = ".exe" if os.name == "nt" else ""
    names = (f"didimp{exe_suffix}", f"didimp-cli{exe_suffix}")

    if binary is not None:
        p = Path(binary).expanduser().resolve()
        if p.is_file() and os.access(p, os.X_OK):
            return p
        raise DidimpNotFoundError(f"Explicit didimp binary not executable: {p}")

    env_bin = os.environ.get("DIDIMP_BIN")
    if env_bin:
        p = Path(env_bin).expanduser().resolve()
        if p.is_file() and os.access(p, os.X_OK):
            return p
        raise DidimpNotFoundError(f"DIDIMP_BIN points to non-executable path: {p}")

    repo_root = Path(__file__).resolve().parents[2]
    search_dirs: list[Path] = [
        repo_root / "target" / "release",
        repo_root / "target" / "debug",
    ]
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        ct = Path(cargo_target).expanduser()
        search_dirs.extend([ct / "release", ct / "debug"])

    for directory in search_dirs:
        for name in names:
            candidate = directory / name
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate

    for name in ("didimp", "didimp-cli"):
        found = shutil.which(name)
        if found:
            return Path(found)

    raise DidimpNotFoundError(
        "Could not locate compiled `didimp` binary. Build it with "
        "`cargo build --release` in the didimp-rs repository or set DIDIMP_BIN."
    )


# ---------------------------------------------------------------------------
# Typed NumPy Result Containers
# ---------------------------------------------------------------------------


def _opt_float(val: Any) -> float:
    return float("nan") if val is None else float(val)


def _float_array(items: Sequence[Mapping[str, Any]], key: str) -> np.ndarray:
    return np.asarray([_opt_float(row.get(key)) for row in items], dtype=np.float64)


def _int_array(items: Sequence[Mapping[str, Any]], key: str) -> np.ndarray:
    return np.asarray([int(row[key]) for row in items], dtype=np.int64)


def _matrix_array(raw: Any) -> np.ndarray | None:
    if raw is None:
        return None
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 1 and arr.size == 0:
        return arr.reshape((0, 0))
    return arr


@dataclass(frozen=True)
class SunAbrahamResult:
    """Sun & Abraham (2021) interaction-weighted event-study estimates."""

    applicable: bool
    reason: str | None
    ref_periods: np.ndarray
    event_times: np.ndarray
    estimates: np.ndarray
    std_errors: np.ndarray
    t_stats: np.ndarray
    p_values: np.ndarray
    ci_lower: np.ndarray
    ci_upper: np.ndarray
    n_cohorts: np.ndarray
    total_weights: np.ndarray
    vcov: np.ndarray
    att_overall: dict[str, float] | None
    att_equal_horizon: dict[str, float] | None
    covariates: dict[str, dict[str, float]]
    diagnostics: dict[str, Any]

    def to_columns(self) -> dict[str, np.ndarray]:
        """Return event-study results as a column dictionary of NumPy arrays."""
        return {
            "event_time": self.event_times,
            "estimate": self.estimates,
            "std_error": self.std_errors,
            "t_stat": self.t_stats,
            "p_value": self.p_values,
            "ci_lower": self.ci_lower,
            "ci_upper": self.ci_upper,
            "n_cohorts": self.n_cohorts,
            "total_weight": self.total_weights,
        }


@dataclass(frozen=True)
class DcdhResult:
    """de Chaisemartin & D'Haultfoeuille (2020/2024) DID_M & DID_l estimates."""

    applicable: bool
    reason: str | None
    did_m: dict[str, Any] | None
    did_m_placebo: dict[str, Any] | None
    placebo_event_times: np.ndarray
    placebo_estimates: np.ndarray
    placebo_se_analytical: np.ndarray
    placebo_se_bootstrap: np.ndarray
    placebo_ci_lower: np.ndarray
    placebo_ci_upper: np.ndarray
    placebo_p_values: np.ndarray
    placebo_n_switchers: np.ndarray
    dynamic_event_times: np.ndarray
    dynamic_estimates: np.ndarray
    dynamic_normalized: np.ndarray
    dynamic_se_analytical: np.ndarray
    dynamic_se_bootstrap: np.ndarray
    dynamic_ci_lower: np.ndarray
    dynamic_ci_upper: np.ndarray
    dynamic_p_values: np.ndarray
    dynamic_n_switchers: np.ndarray
    joint_placebo_test: dict[str, float] | None
    vcov_analytical: np.ndarray | None
    vcov_bootstrap: np.ndarray | None
    diagnostics: dict[str, Any]

    def event_study_columns(self) -> dict[str, np.ndarray]:
        """Concatenate placebo and dynamic horizons into one event-study dict."""
        return {
            "event_time": np.concatenate([self.placebo_event_times, self.dynamic_event_times]),
            "is_placebo": np.concatenate(
                [
                    np.ones(self.placebo_event_times.size, dtype=bool),
                    np.zeros(self.dynamic_event_times.size, dtype=bool),
                ]
            ),
            "estimate": np.concatenate([self.placebo_estimates, self.dynamic_estimates]),
            "se_analytical": np.concatenate(
                [self.placebo_se_analytical, self.dynamic_se_analytical]
            ),
            "se_bootstrap": np.concatenate(
                [self.placebo_se_bootstrap, self.dynamic_se_bootstrap]
            ),
            "ci_lower": np.concatenate([self.placebo_ci_lower, self.dynamic_ci_lower]),
            "ci_upper": np.concatenate([self.placebo_ci_upper, self.dynamic_ci_upper]),
            "p_value": np.concatenate([self.placebo_p_values, self.dynamic_p_values]),
            "n_switchers": np.concatenate(
                [self.placebo_n_switchers, self.dynamic_n_switchers]
            ),
        }


@dataclass(frozen=True)
class HonestDidFamilyResult:
    """HonestDiD identified sets, robust CIs, and breakdown values for one family."""

    original_estimate: float
    original_se: float
    original_ci: np.ndarray
    params: np.ndarray
    id_lower: np.ndarray
    id_upper: np.ndarray
    ci_lower: np.ndarray
    ci_upper: np.ndarray
    flci_centers: np.ndarray
    flci_half_lengths: np.ndarray
    breakdown_null: float | None
    id_breakdown: float | None
    ci_breakdown: float | None


@dataclass(frozen=True)
class HonestDidResult:
    """Rambachan & Roth (2023) HonestDiD sensitivity bounds (Delta^SD & Delta^RM)."""

    source: str
    smoothness_sd: HonestDidFamilyResult
    relative_magnitude_rm: HonestDidFamilyResult
    conditional_arp_rm: dict[float, np.ndarray] | None = None
    event_times: np.ndarray | None = None
    beta: np.ndarray | None = None
    vcov: np.ndarray | None = None
    elapsed_ms: float | None = None
    raw: dict[str, Any] | None = None


@dataclass(frozen=True)
class DidimpEstimateResult:
    """Full structured output from ``didimp estimate``, ``sunab``, or ``dcdh``."""

    command: str
    panel: dict[str, Any]
    threads_resolved: int
    load_ms: float
    elapsed_ms: float
    total_ms: float
    component_ms: dict[str, float]
    sun_abraham: SunAbrahamResult | None
    dcdh: DcdhResult | None
    honest_did: HonestDidResult | None
    raw: dict[str, Any]


# ---------------------------------------------------------------------------
# JSON Deserializers -> NumPy Structs
# ---------------------------------------------------------------------------


def _parse_sun_abraham(obj: Mapping[str, Any] | None) -> SunAbrahamResult | None:
    if obj is None:
        return None
    if not obj.get("applicable", False):
        empty_f = np.empty(0, dtype=np.float64)
        empty_i = np.empty(0, dtype=np.int64)
        return SunAbrahamResult(
            applicable=False,
            reason=obj.get("reason"),
            ref_periods=empty_i,
            event_times=empty_i,
            estimates=empty_f,
            std_errors=empty_f,
            t_stats=empty_f,
            p_values=empty_f,
            ci_lower=empty_f,
            ci_upper=empty_f,
            n_cohorts=empty_i,
            total_weights=empty_f,
            vcov=np.empty((0, 0), dtype=np.float64),
            att_overall=None,
            att_equal_horizon=None,
            covariates={},
            diagnostics={},
        )

    es = obj.get("event_study", [])
    covs = {
        c["name"]: {"estimate": float(c["estimate"]), "std_error": float(c["std_error"])}
        for c in obj.get("covariate_estimates", [])
    }
    vcov = _matrix_array(obj.get("vcov"))
    if vcov is None:
        vcov = np.empty((0, 0), dtype=np.float64)

    return SunAbrahamResult(
        applicable=True,
        reason=None,
        ref_periods=np.asarray(obj.get("ref_periods", []), dtype=np.int64),
        event_times=_int_array(es, "event_time"),
        estimates=_float_array(es, "estimate"),
        std_errors=_float_array(es, "std_error"),
        t_stats=_float_array(es, "t_stat"),
        p_values=_float_array(es, "p_value"),
        ci_lower=_float_array(es, "ci_lower"),
        ci_upper=_float_array(es, "ci_upper"),
        n_cohorts=_int_array(es, "n_cohorts"),
        total_weights=_float_array(es, "total_weight"),
        vcov=vcov,
        att_overall=dict(obj["att_overall"]) if obj.get("att_overall") else None,
        att_equal_horizon=(
            dict(obj["att_equal_horizon"]) if obj.get("att_equal_horizon") else None
        ),
        covariates=covs,
        diagnostics=dict(obj.get("diagnostics", {})),
    )


def _parse_dcdh(obj: Mapping[str, Any] | None) -> DcdhResult | None:
    if obj is None:
        return None
    if not obj.get("applicable", False):
        empty_f = np.empty(0, dtype=np.float64)
        empty_i = np.empty(0, dtype=np.int64)
        return DcdhResult(
            applicable=False,
            reason=obj.get("reason"),
            did_m=None,
            did_m_placebo=None,
            placebo_event_times=empty_i,
            placebo_estimates=empty_f,
            placebo_se_analytical=empty_f,
            placebo_se_bootstrap=empty_f,
            placebo_ci_lower=empty_f,
            placebo_ci_upper=empty_f,
            placebo_p_values=empty_f,
            placebo_n_switchers=empty_i,
            dynamic_event_times=empty_i,
            dynamic_estimates=empty_f,
            dynamic_normalized=empty_f,
            dynamic_se_analytical=empty_f,
            dynamic_se_bootstrap=empty_f,
            dynamic_ci_lower=empty_f,
            dynamic_ci_upper=empty_f,
            dynamic_p_values=empty_f,
            dynamic_n_switchers=empty_i,
            joint_placebo_test=None,
            vcov_analytical=None,
            vcov_bootstrap=None,
            diagnostics={},
        )

    placebos = obj.get("placebos", [])
    dynamic = obj.get("dynamic", [])
    return DcdhResult(
        applicable=True,
        reason=None,
        did_m=dict(obj["did_m"]) if obj.get("did_m") else None,
        did_m_placebo=dict(obj["did_m_placebo"]) if obj.get("did_m_placebo") else None,
        placebo_event_times=_int_array(placebos, "event_time"),
        placebo_estimates=_float_array(placebos, "estimate"),
        placebo_se_analytical=_float_array(placebos, "se_analytical"),
        placebo_se_bootstrap=_float_array(placebos, "se_bootstrap"),
        placebo_ci_lower=_float_array(placebos, "ci_lower"),
        placebo_ci_upper=_float_array(placebos, "ci_upper"),
        placebo_p_values=_float_array(placebos, "p_value"),
        placebo_n_switchers=_int_array(placebos, "n_switchers"),
        dynamic_event_times=_int_array(dynamic, "event_time"),
        dynamic_estimates=_float_array(dynamic, "estimate"),
        dynamic_normalized=_float_array(dynamic, "normalized_estimate"),
        dynamic_se_analytical=_float_array(dynamic, "se_analytical"),
        dynamic_se_bootstrap=_float_array(dynamic, "se_bootstrap"),
        dynamic_ci_lower=_float_array(dynamic, "ci_lower"),
        dynamic_ci_upper=_float_array(dynamic, "ci_upper"),
        dynamic_p_values=_float_array(dynamic, "p_value"),
        dynamic_n_switchers=_int_array(dynamic, "n_switchers"),
        joint_placebo_test=(
            dict(obj["joint_placebo_test"]) if obj.get("joint_placebo_test") else None
        ),
        vcov_analytical=_matrix_array(obj.get("vcov_analytical")),
        vcov_bootstrap=_matrix_array(obj.get("vcov_bootstrap")),
        diagnostics=dict(obj.get("diagnostics", {})),
    )


def _parse_honest_family(obj: Mapping[str, Any]) -> HonestDidFamilyResult:
    pts = obj.get("points", [])
    n = len(pts)
    params = np.empty(n, dtype=np.float64)
    id_lo = np.full(n, np.nan, dtype=np.float64)
    id_hi = np.full(n, np.nan, dtype=np.float64)
    ci_lo = np.full(n, np.nan, dtype=np.float64)
    ci_hi = np.full(n, np.nan, dtype=np.float64)
    flci_c = np.full(n, np.nan, dtype=np.float64)
    flci_h = np.full(n, np.nan, dtype=np.float64)

    for idx, p in enumerate(pts):
        params[idx] = _opt_float(p.get("param"))
        id_set = p.get("identified_set")
        if id_set and not id_set.get("empty", True):
            id_lo[idx] = _opt_float(id_set.get("lower"))
            id_hi[idx] = _opt_float(id_set.get("upper"))
        ci = p.get("confidence_interval")
        if ci and not ci.get("empty", True):
            ci_lo[idx] = _opt_float(ci.get("lower"))
            ci_hi[idx] = _opt_float(ci.get("upper"))
        flci = p.get("flci_details")
        if flci:
            flci_c[idx] = _opt_float(flci.get("center"))
            flci_h[idx] = _opt_float(flci.get("half_length"))

    bd = obj.get("breakdown")
    orig_ci_raw = obj.get("original_ci") or [None, None]
    return HonestDidFamilyResult(
        original_estimate=_opt_float(obj.get("original_estimate")),
        original_se=_opt_float(obj.get("original_se")),
        original_ci=np.asarray([_opt_float(x) for x in orig_ci_raw], dtype=np.float64),
        params=params,
        id_lower=id_lo,
        id_upper=id_hi,
        ci_lower=ci_lo,
        ci_upper=ci_hi,
        flci_centers=flci_c,
        flci_half_lengths=flci_h,
        breakdown_null=float(bd["null_value"]) if bd and bd.get("null_value") is not None else None,
        id_breakdown=(
            float(bd["identified_set_breakdown"])
            if bd and bd.get("identified_set_breakdown") is not None
            else None
        ),
        ci_breakdown=(
            float(bd["confidence_set_breakdown"])
            if bd and bd.get("confidence_set_breakdown") is not None
            else None
        ),
    )


def _parse_honest_did(
    obj: Mapping[str, Any] | None,
    *,
    raw: dict[str, Any] | None = None,
) -> HonestDidResult | None:
    if obj is None:
        return None
    cond_raw = obj.get("conditional_arp_rm")
    cond_map: dict[float, np.ndarray] | None = None
    if cond_raw is not None:
        cond_map = {}
        for item in cond_raw:
            ci = item.get("confidence_interval")
            if ci and not ci.get("empty", True):
                cond_map[float(item["m_bar"])] = np.asarray(
                    [_opt_float(ci.get("lower")), _opt_float(ci.get("upper"))],
                    dtype=np.float64,
                )
            else:
                cond_map[float(item["m_bar"])] = np.asarray([np.nan, np.nan], dtype=np.float64)

    es_in = obj.get("event_study_input")
    return HonestDidResult(
        source=str(obj["source"]),
        smoothness_sd=_parse_honest_family(obj["smoothness_sd"]),
        relative_magnitude_rm=_parse_honest_family(obj["relative_magnitude_rm"]),
        conditional_arp_rm=cond_map,
        event_times=(
            np.asarray(es_in["event_times"], dtype=np.int64) if es_in else None
        ),
        beta=np.asarray(es_in["beta"], dtype=np.float64) if es_in else None,
        vcov=_matrix_array(es_in["vcov"]) if es_in else None,
        elapsed_ms=float(obj["elapsed_ms"]) if "elapsed_ms" in obj else None,
        raw=raw,
    )


# ---------------------------------------------------------------------------
# Automatic CSV Marshaling (Zero Mandatory DataFrame Dependency)
# ---------------------------------------------------------------------------


def _format_cell(val: Any) -> str:
    if isinstance(val, np.generic):
        val = val.item()
    if isinstance(val, bool):
        return "1" if val else "0"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite value ({val!r}) encountered in input panel.")
        return repr(val)
    if val is None:
        raise ValueError("Missing/None value encountered in input panel.")
    return str(val)


def _write_panel_csv(data: Any, csv_path: Path) -> None:
    """Serialize supported Python tabular inputs to an RFC-4180 CSV file."""
    # Duck-typed pandas / polars DataFrame
    if hasattr(data, "to_csv") and hasattr(data, "columns"):
        data.to_csv(csv_path, index=False)
        return
    if hasattr(data, "write_csv") and hasattr(data, "columns"):
        data.write_csv(csv_path)
        return

    # Column-oriented dict of 1D sequences / NumPy arrays
    if isinstance(data, Mapping):
        headers = list(data.keys())
        if not headers:
            raise ValueError("Input mapping has no columns.")
        cols = [
            col.tolist() if isinstance(col, np.ndarray) else list(col)
            for col in data.values()
        ]
        n_rows = len(cols[0])
        if any(len(c) != n_rows for c in cols):
            raise ValueError("All columns in input mapping must have identical length.")
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(headers)
            for r in range(n_rows):
                writer.writerow([_format_cell(c[r]) for c in cols])
        return

    # NumPy structured array (named fields)
    if isinstance(data, np.ndarray) and data.dtype.names is not None:
        headers = list(data.dtype.names)
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(headers)
            for row in data:
                writer.writerow([_format_cell(row[name]) for name in headers])
        return

    # Sequence of row dicts
    if isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
        if len(data) == 0:
            raise ValueError("Input row sequence is empty.")
        if isinstance(data[0], Mapping):
            headers = list(data[0].keys())
            with csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(headers)
                for row in data:
                    writer.writerow([_format_cell(row[h]) for h in headers])
            return

    raise TypeError(
        "Unsupported `data` type. Pass a CSV path, pandas/polars DataFrame, "
        "dict of 1D arrays/lists, list of row dicts, or structured NumPy array."
    )


def _build_cli_args(
    subcommand: str,
    csv_path: Path,
    json_path: Path,
    *,
    method: str | None = None,
    unit_col: str | None = None,
    time_col: str | None = None,
    outcome_col: str | None = None,
    treatment_col: str | None = None,
    cohort_col: str | None = None,
    weight_col: str | None = None,
    cluster_col: str | None = None,
    covariates: Sequence[str] | None = None,
    ref_period: int = -1,
    dynamic: int = 4,
    placebo: int = 3,
    bootstrap_reps: int = 200,
    no_bootstrap: bool = False,
    full_if: bool = False,
    alpha: float = 0.05,
    seed: int = 42,
    threads: int = 0,
    mc_draws: int = 500,
    grid_points: int = 60,
) -> list[str]:
    args: list[str] = [
        subcommand,
        "--input",
        str(csv_path),
        "--output",
        str(json_path),
        "--ref-period",
        str(int(ref_period)),
        "--dynamic",
        str(int(dynamic)),
        "--placebo",
        str(int(placebo)),
        "--bootstrap-reps",
        str(int(bootstrap_reps)),
        "--alpha",
        repr(float(alpha)),
        "--seed",
        str(int(seed)),
        "--threads",
        str(int(threads)),
        "--mc-draws",
        str(int(mc_draws)),
        "--grid-points",
        str(int(grid_points)),
    ]
    if method is not None:
        args.extend(["--method", method])
    if unit_col is not None:
        args.extend(["--unit-col", unit_col])
    if time_col is not None:
        args.extend(["--time-col", time_col])
    if outcome_col is not None:
        args.extend(["--outcome-col", outcome_col])
    if treatment_col is not None:
        args.extend(["--treatment-col", treatment_col])
    if cohort_col is not None:
        args.extend(["--cohort-col", cohort_col])
    if weight_col is not None:
        args.extend(["--weight-col", weight_col])
    if cluster_col is not None:
        args.extend(["--cluster-col", cluster_col])
    if covariates:
        args.extend(["--covariates", ",".join(covariates)])
    if full_if:
        args.append("--full-if")
    if no_bootstrap:
        args.append("--no-bootstrap")
    return args


def _invoke_didimp(
    subcommand: str,
    data: Any,
    *,
    binary: str | os.PathLike[str] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    bin_path = find_didimp_binary(binary)
    with tempfile.TemporaryDirectory(prefix="didimp_py_") as tmpdir:
        tmp = Path(tmpdir)
        json_path = tmp / "output.json"
        if isinstance(data, (str, os.PathLike)):
            csv_path = Path(data)
            if not csv_path.is_file():
                raise FileNotFoundError(f"Input CSV file not found: {csv_path}")
        else:
            csv_path = tmp / "input.csv"
            _write_panel_csv(data, csv_path)

        cmd = [str(bin_path), *_build_cli_args(subcommand, csv_path, json_path, **kwargs)]
        proc = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            stderr = proc.stderr.strip() or "(no stderr output)"
            raise DidimpError(
                f"`didimp {subcommand}` exited with code {proc.returncode}: {stderr}"
            )
        return json.loads(json_path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Public Ergonomic Estimation API
# ---------------------------------------------------------------------------


def estimate(
    data: Any,
    *,
    method: str = "all",
    unit_col: str | None = None,
    time_col: str | None = None,
    outcome_col: str | None = None,
    treatment_col: str | None = None,
    cohort_col: str | None = None,
    weight_col: str | None = None,
    cluster_col: str | None = None,
    covariates: Sequence[str] | None = None,
    ref_period: int = -1,
    dynamic: int = 4,
    placebo: int = 3,
    bootstrap_reps: int = 200,
    no_bootstrap: bool = False,
    full_if: bool = False,
    alpha: float = 0.05,
    seed: int = 42,
    threads: int = 0,
    mc_draws: int = 500,
    grid_points: int = 60,
    binary: str | os.PathLike[str] | None = None,
) -> DidimpEstimateResult:
    """Run ``didimp estimate`` on a panel and return typed NumPy results.

    Parameters
    ----------
    data:
        CSV file path, ``pandas.DataFrame``, column ``dict`` of arrays/lists,
        list of row dicts, or structured NumPy array.
    method:
        ``"all"`` (default), ``"sunab"``, or ``"dcdh"``.
    unit_col, time_col, outcome_col, treatment_col:
        Optional explicit column names (auto-inferred when omitted).
    cohort_col, weight_col, cluster_col, covariates:
        Optional cohort, observation weight, cluster, and covariate columns.
    full_if:
        If ``True``, use Sun & Abraham (2021) Proposition 6 full influence-function SEs.
    no_bootstrap:
        If ``True``, skip dCDH cluster pairs bootstrap and return analytical IF SEs only.
    binary:
        Optional path to the compiled ``didimp`` executable.
    """
    method_norm = method.lower()
    if method_norm not in {"all", "sunab", "dcdh"}:
        raise ValueError("`method` must be one of 'all', 'sunab', or 'dcdh'.")

    payload = _invoke_didimp(
        "estimate",
        data,
        binary=binary,
        method=method_norm,
        unit_col=unit_col,
        time_col=time_col,
        outcome_col=outcome_col,
        treatment_col=treatment_col,
        cohort_col=cohort_col,
        weight_col=weight_col,
        cluster_col=cluster_col,
        covariates=covariates,
        ref_period=ref_period,
        dynamic=dynamic,
        placebo=placebo,
        bootstrap_reps=bootstrap_reps,
        no_bootstrap=no_bootstrap,
        full_if=full_if,
        alpha=alpha,
        seed=seed,
        threads=threads,
        mc_draws=mc_draws,
        grid_points=grid_points,
    )
    return DidimpEstimateResult(
        command=str(payload["command"]),
        panel=dict(payload["panel"]),
        threads_resolved=int(payload["threads_resolved"]),
        load_ms=float(payload["load_ms"]),
        elapsed_ms=float(payload["elapsed_ms"]),
        total_ms=float(payload["total_ms"]),
        component_ms={k: float(v) for k, v in payload["component_ms"].items()},
        sun_abraham=_parse_sun_abraham(payload.get("sun_abraham")),
        dcdh=_parse_dcdh(payload.get("dcdh")),
        honest_did=_parse_honest_did(payload.get("honest_did")),
        raw=payload,
    )


def sun_abraham(data: Any, **kwargs: Any) -> SunAbrahamResult:
    """Run Sun & Abraham (2021) IW event-study estimator (``didimp sunab``)."""
    kwargs.pop("method", None)
    payload = _invoke_didimp("sunab", data, **kwargs)
    res = _parse_sun_abraham(payload.get("sun_abraham"))
    assert res is not None
    return res


def dcdh(data: Any, **kwargs: Any) -> DcdhResult:
    """Run de Chaisemartin & D'Haultfoeuille (2020/2024) estimator (``didimp dcdh``)."""
    kwargs.pop("method", None)
    payload = _invoke_didimp("dcdh", data, **kwargs)
    res = _parse_dcdh(payload.get("dcdh"))
    assert res is not None
    return res


def honest_did(data: Any, **kwargs: Any) -> HonestDidResult:
    """Run Rambachan & Roth (2023) HonestDiD sensitivity suite (``didimp honestdid``)."""
    kwargs.pop("method", None)
    payload = _invoke_didimp("honestdid", data, **kwargs)
    res = _parse_honest_did(payload, raw=payload)
    assert res is not None
    return res


def make_example_panel(
    n_units: int = 24,
    n_periods: int = 8,
    true_att: float = 2.0,
) -> dict[str, np.ndarray]:
    """Generate a small deterministic staggered-adoption panel for demos and doctests.

    >>> p = make_example_panel(n_units=18, n_periods=6, true_att=1.5)
    >>> len(p["outcome"])
    108
    """
    n_obs = n_units * n_periods
    unit_ids: list[str] = []
    cluster_ids: list[str] = []
    years = np.empty(n_obs, dtype=np.int64)
    outcomes = np.empty(n_obs, dtype=np.float64)
    treatments = np.empty(n_obs, dtype=np.int64)

    t0 = 2011
    c1 = t0 + max(2, n_periods // 3)
    c2 = t0 + max(3, (2 * n_periods) // 3)
    idx = 0
    for u in range(n_units):
        cohort = c1 if u < n_units // 3 else (c2 if u < (2 * n_units) // 3 else None)
        uname = f"u{u:03d}"
        cname = f"c{u // 2:03d}"
        for dt in range(n_periods):
            t = t0 + dt
            d = 1 if (cohort is not None and t >= cohort) else 0
            noise = (((u * 13 + t * 7) % 11) - 5.0) * 0.03
            y = 5.0 + 0.25 * u + 0.20 * dt + true_att * d + noise
            unit_ids.append(uname)
            cluster_ids.append(cname)
            years[idx] = t
            outcomes[idx] = y
            treatments[idx] = d
            idx += 1

    return {
        "unit_id": np.asarray(unit_ids),
        "year": years,
        "outcome": outcomes,
        "treatment": treatments,
        "cluster_id": np.asarray(cluster_ids),
    }


def _run_example() -> None:
    panel = make_example_panel(n_units=24, n_periods=8, true_att=2.0)
    res = estimate(panel, bootstrap_reps=50, mc_draws=100, grid_points=30)
    print(f"didimp-py elapsed: {res.elapsed_ms:.2f} ms (total {res.total_ms:.2f} ms)")
    if res.sun_abraham and res.sun_abraham.applicable and res.sun_abraham.att_overall:
        att = res.sun_abraham.att_overall
        print(
            f"Sun-Abraham Overall ATT: {att['estimate']:.4f} "
            f"(SE = {att['std_error']:.4f}, 95% CI [{att['ci_lower']:.4f}, {att['ci_upper']:.4f}])"
        )
    if res.dcdh and res.dcdh.applicable and res.dcdh.did_m:
        dm = res.dcdh.did_m
        print(
            f"dCDH DID_M:              {dm['estimate']:.4f} "
            f"(SE_IF = {dm['se_analytical']:.4f}, SE_boot = {dm['se_bootstrap']:.4f})"
        )
    if res.honest_did:
        sd_bd = res.honest_did.smoothness_sd.id_breakdown
        rm_bd = res.honest_did.relative_magnitude_rm.id_breakdown
        print(f"HonestDiD Breakdowns:    M*_ID(SD) = {sd_bd:.4f}, M_bar*_ID(RM) = {rm_bd:.4f}")


if __name__ == "__main__":
    import doctest

    failures, tests = doctest.testmod(verbose=False)
    if failures > 0:
        raise SystemExit(1)
    print(f"Doctests passed ({tests} checks).")
    _run_example()
