//! End-to-end CLI integration tests for the `didimp` binary.
//!
//! Tests `demo`, `estimate`, `parity`, `bench`, `sunab`, `dcdh`, `honestdid`,
//! help/version flags, and invalid-argument / malformed-input non-zero exit codes.

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_didimp")
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> std::io::Result<Self> {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("didimp_cli_test_{prefix}_{pid}_{id}"));
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn run_cli(args: &[&str]) -> std::io::Result<Output> {
    Command::new(bin_path()).args(args).output()
}

fn write_staggered_csv(path: &std::path::Path) -> std::io::Result<()> {
    // Balanced staggered panel: N = 18 units (6 cohort 2014, 6 cohort 2016, 6 never-treated),
    // T = 8 years (2011..=2018), deterministic outcomes with known CATT = 2.0.
    let mut csv = String::from("unit_id,year,outcome,treatment,cluster_id\n");
    for u in 0..18usize {
        let cohort = if u < 6 {
            Some(2014i64)
        } else if u < 12 {
            Some(2016i64)
        } else {
            None
        };
        for t in 2011..=2018i64 {
            let d = if cohort.is_some_and(|e| t >= e) { 1 } else { 0 };
            let noise = (((u * 13 + (t as usize) * 7) % 11) as f64 - 5.0) * 0.04;
            let y = 5.0 + 0.3 * (u as f64) + 0.25 * ((t - 2011) as f64) + 2.0 * (d as f64) + noise;
            csv.push_str(&format!("u{u:02},{t},{y:.12},{d},c{:02}\n", u / 2));
        }
    }
    fs::write(path, csv)
}

fn write_switching_csv(path: &std::path::Path) -> std::io::Result<()> {
    // Non-staggered panel with joiners, reversals, and leavers (N = 16, T = 7).
    let mut csv = String::from("unit_id,year,outcome,treatment,cluster_id\n");
    for u in 0..16usize {
        let group = u % 4;
        for t in 2012..=2018i64 {
            let d = match group {
                0 => 0,
                1 => 1,
                2 => {
                    if (2014..=2016).contains(&t) {
                        1
                    } else {
                        0
                    }
                }
                _ => {
                    if t >= 2016 {
                        0
                    } else {
                        1
                    }
                }
            };
            let noise = (((u * 17 + (t as usize) * 5) % 9) as f64 - 4.0) * 0.03;
            let y = 4.0 + 0.2 * (u as f64) + 0.3 * ((t - 2012) as f64) + 1.8 * (d as f64) + noise;
            csv.push_str(&format!("sw{u:02},{t},{y:.12},{d},cl{:02}\n", u / 2));
        }
    }
    fs::write(path, csv)
}

#[test]
fn cli_help_and_version_exit_zero() -> std::io::Result<()> {
    for flag in ["--help", "-h", "help"] {
        let out = run_cli(&[flag])?;
        assert!(out.status.success(), "flag {flag} failed");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("USAGE:"));
        assert!(stdout.contains("estimate"));
        assert!(stdout.contains("parity"));
        assert!(stdout.contains("bench"));
        assert!(stdout.contains("demo"));
    }

    for flag in ["--version", "-V", "version"] {
        let out = run_cli(&[flag])?;
        assert!(out.status.success(), "flag {flag} failed");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("didimp"));
    }

    // No args prints usage and exits 0.
    let out_empty = run_cli(&[])?;
    assert!(out_empty.status.success());
    Ok(())
}

#[test]
fn cli_demo_exits_zero_and_prints_all_sections() -> std::io::Result<()> {
    let out = run_cli(&[
        "demo",
        "--bootstrap-reps",
        "20",
        "--mc-draws",
        "40",
        "--grid-points",
        "20",
        "--threads",
        "2",
    ])?;
    assert!(
        out.status.success(),
        "demo failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("[1] Sun & Abraham (2021)"));
    assert!(stdout.contains("[2] Rambachan & Roth (2023) HonestDiD"));
    assert!(stdout.contains("[3] de Chaisemartin & D'Haultfoeuille"));
    assert!(stdout.contains("DID_M"));
    assert!(stdout.contains("Total demo elapsed:"));
    Ok(())
}

#[test]
fn cli_estimate_staggered_csv_to_stdout_and_file() -> std::io::Result<()> {
    let dir = TempDir::new("estimate_stag")?;
    let csv_path = dir.path.join("staggered.csv");
    let json_path = dir.path.join("out/estimate.json");
    write_staggered_csv(&csv_path)?;

    let out = run_cli(&[
        "estimate",
        "--input",
        &csv_path.to_string_lossy(),
        "--output",
        &json_path.to_string_lossy(),
        "--bootstrap-reps",
        "20",
        "--mc-draws",
        "40",
        "--grid-points",
        "20",
        "--threads",
        "2",
    ])?;
    assert!(
        out.status.success(),
        "estimate failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );

    let stdout = String::from_utf8_lossy(&out.stdout);
    let file_json = fs::read_to_string(&json_path)?;
    assert_eq!(stdout.trim(), file_json.trim());
    assert!(stdout.contains("\"command\": \"estimate\""));
    assert!(stdout.contains("\"elapsed_ms\":"));
    assert!(stdout.contains("\"sun_abraham\":"));
    assert!(stdout.contains("\"dcdh\":"));
    assert!(stdout.contains("\"honest_did\":"));
    assert!(stdout.contains("\"applicable\": true"));
    Ok(())
}

#[test]
fn cli_estimate_switching_csv_method_dcdh() -> std::io::Result<()> {
    let dir = TempDir::new("estimate_switch")?;
    let csv_path = dir.path.join("switching.csv");
    write_switching_csv(&csv_path)?;

    let out = run_cli(&[
        "estimate",
        "--method",
        "dcdh",
        "--input",
        &csv_path.to_string_lossy(),
        "--bootstrap-reps",
        "20",
        "--mc-draws",
        "40",
        "--grid-points",
        "20",
        "--threads",
        "2",
    ])?;
    assert!(
        out.status.success(),
        "estimate --method dcdh failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("\"did_m\":"));
    assert!(stdout.contains("\"did_m_placebo\":"));
    assert!(stdout.contains("\"joint_placebo_test\":"));
    Ok(())
}

#[test]
fn cli_parity_subcommand_outputs_json() -> std::io::Result<()> {
    let dir = TempDir::new("parity")?;
    let csv_path = dir.path.join("staggered.csv");
    let json_path = dir.path.join("parity.json");
    write_staggered_csv(&csv_path)?;

    let out = run_cli(&[
        "parity",
        "--input",
        &csv_path.to_string_lossy(),
        "--output",
        &json_path.to_string_lossy(),
        "--bootstrap-reps",
        "20",
        "--mc-draws",
        "40",
        "--grid-points",
        "20",
        "--threads",
        "2",
    ])?;
    assert!(
        out.status.success(),
        "parity failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let file_json = fs::read_to_string(&json_path)?;
    assert!(file_json.contains("\"command\": \"parity\""));
    assert!(file_json.contains("\"plug_in_nested\":"));
    assert!(file_json.contains("\"plug_in_full\":"));
    assert!(file_json.contains("\"full_if_nested\":"));
    assert!(file_json.contains("\"plug_in_asymptotic\":"));
    assert!(file_json.contains("\"dcdh\":"));
    assert!(file_json.contains("\"honest_did\":"));
    assert!(file_json.contains("\"conditional_arp_rm\":"));
    Ok(())
}

#[test]
fn cli_bench_subcommand_outputs_cold_and_warm_timings() -> std::io::Result<()> {
    let dir = TempDir::new("bench")?;
    let csv_path = dir.path.join("staggered.csv");
    write_staggered_csv(&csv_path)?;

    let out = run_cli(&[
        "bench",
        "--input",
        &csv_path.to_string_lossy(),
        "--runs",
        "2",
        "--bootstrap-reps",
        "10",
        "--mc-draws",
        "25",
        "--grid-points",
        "15",
        "--threads",
        "2",
    ])?;
    assert!(
        out.status.success(),
        "bench failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("\"command\": \"bench\""));
    assert!(stdout.contains("\"cold_ms\":"));
    assert!(stdout.contains("\"median_ms\":"));
    assert!(stdout.contains("\"scale_ms_median\":"));
    assert!(stdout.contains("\"threads_scaling\":"));
    assert!(stdout.contains("\"warm_runs_ms\":"));
    assert!(stdout.contains("\"key_estimates\":"));
    Ok(())
}

#[test]
fn cli_sunab_dcdh_honestdid_subcommands() -> std::io::Result<()> {
    let dir = TempDir::new("subcmds")?;
    let stag_csv = dir.path.join("stag.csv");
    let sw_csv = dir.path.join("sw.csv");
    write_staggered_csv(&stag_csv)?;
    write_switching_csv(&sw_csv)?;

    let out_sa = run_cli(&["sunab", "--input", &stag_csv.to_string_lossy(), "--full-if"])?;
    assert!(out_sa.status.success());
    assert!(String::from_utf8_lossy(&out_sa.stdout).contains("\"command\": \"sunab\""));

    let out_dc = run_cli(&[
        "dcdh",
        "--input",
        &sw_csv.to_string_lossy(),
        "--no-bootstrap",
    ])?;
    assert!(out_dc.status.success());
    assert!(String::from_utf8_lossy(&out_dc.stdout).contains("\"command\": \"dcdh\""));

    let out_hd = run_cli(&[
        "honestdid",
        "--input",
        &stag_csv.to_string_lossy(),
        "--mc-draws",
        "40",
        "--grid-points",
        "20",
    ])?;
    assert!(out_hd.status.success());
    assert!(String::from_utf8_lossy(&out_hd.stdout).contains("\"command\": \"honestdid\""));
    Ok(())
}

#[test]
fn cli_invalid_arguments_and_missing_files_exit_nonzero() -> std::io::Result<()> {
    let dir = TempDir::new("errors")?;
    let bad_csv = dir.path.join("malformed.csv");
    fs::write(
        &bad_csv,
        "unit,year,outcome,treatment\nu1,not_a_year,1.0,0\n",
    )?;

    let sw_csv = dir.path.join("switching.csv");
    write_switching_csv(&sw_csv)?;

    let bad_cases: Vec<Vec<String>> = vec![
        vec!["unknown_cmd".into()],
        vec!["demo".into(), "--bogus-flag".into()],
        vec!["estimate".into()],
        vec!["estimate".into(), "--input".into()],
        vec![
            "bench".into(),
            "--input".into(),
            sw_csv.to_string_lossy().into_owned(),
            "--runs".into(),
            "0".into(),
        ],
        vec![
            "parity".into(),
            "--input".into(),
            "/nonexistent/didimp/missing.csv".into(),
        ],
        vec![
            "estimate".into(),
            "--input".into(),
            bad_csv.to_string_lossy().into_owned(),
        ],
        vec![
            "sunab".into(),
            "--input".into(),
            sw_csv.to_string_lossy().into_owned(),
        ],
    ];

    for args in &bad_cases {
        let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
        let out = run_cli(&arg_refs)?;
        assert!(
            !out.status.success(),
            "expected non-zero exit for args={arg_refs:?}, got success"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("error:"),
            "expected 'error:' on stderr for args={arg_refs:?}, got '{stderr}'"
        );
    }
    Ok(())
}
