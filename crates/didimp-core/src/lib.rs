//! # `didimp-core`
//!
//! Pure base Rust implementation (zero external dependencies) of modern heterogeneous
//! Difference-in-Differences (DiD) estimators and sensitivity analysis:
//!
//! - [`sun_abraham`]: Sun & Abraham (2021, *Journal of Econometrics*) interaction-weighted
//!   (IW) event-study estimator with exact Schur-complement two-way fixed effects projection,
//!   column-pivoted Householder QR least squares, exact cohort-share aggregation, and both
//!   plug-in CRVE and full Proposition 6 influence-function covariance matrices.
//! - [`dcdh`]: de Chaisemartin & D'Haultfoeuille (2020, *AER*; 2024, *REStat*)
//!   $\text{DID}_M$, $\text{DID}_M^{\text{pl}}$, dynamic $\text{DID}_\ell$, and multi-horizon
//!   placebo $\text{DID}_\ell^{\text{pl}}$ estimators supporting non-staggered binary or discrete
//!   treatment switchers (joiners and leavers), with analytical influence-function SEs and
//!   deterministic multi-core cluster pairs bootstrap via `std::thread::scope`.
//! - [`honest_did`]: Rambachan & Roth (2023, *Review of Economic Studies*) HonestDiD
//!   sensitivity analysis ($\Delta^{\text{SD}}(M)$ smoothness, $\Delta^{\text{RM}}(\bar{M})$
//!   relative magnitudes, $\Delta^{\text{SDRM}}(\bar{M})$, and optional shape restrictions),
//!   computing exact identified sets, fixed-length confidence intervals (FLCI), Conditional and
//!   Hybrid Andrews–Roth–Pakes (ARP) confidence sets, and breakdown values via an exact
//!   pure-Rust two-phase Simplex LP solver ([`lp`]).
//!
//! All computations use strict IEEE-754 `f64` arithmetic, return `Result<T, DidimpError>`
//! without panicking (`unwrap()`/`expect()` are forbidden in library code), and rely solely
//! on the Rust standard library.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![allow(clippy::needless_range_loop)]

pub mod dcdh;
pub mod error;
pub mod honest_did;
pub mod io;
pub mod linalg;
pub mod lp;
pub mod panel;
pub mod rng;
pub mod sun_abraham;

pub use dcdh::{
    estimate_dcdh, DcdhConfig, DcdhDiagnostics, DcdhHorizonEstimate, DcdhInference,
    DcdhPlaceboControlRule, DcdhResult, DcdhStaticEstimate, JointWaldTest,
};
pub use error::{DidimpError, Result};
pub use honest_did::{
    compute_arp_ci, compute_breakdown, compute_flci, compute_honest_did, compute_identified_set,
    ArpOptions, BiasSignRestriction, BreakdownResult, ConfidenceInterval, ConfidenceSetMethod,
    DeltaRestriction, EventStudyInput, FlciDetails, HonestDidConfig, HonestDidResult,
    IdentifiedSet, MonotonicityRestriction, SensitivityPoint, ShapeRestrictions,
};
pub use io::{
    read_csv, read_csv_str, stream_csv, to_json_pretty, to_json_string, write_csv, CsvReadOptions,
    CsvTable, JsonValue,
};
pub use linalg::{
    chi_square_cdf, chi_square_quantile, chi_square_sf, compensated_dot, compensated_sum, f_cdf,
    f_quantile, f_sf, folded_normal_quantile, jacobi_eigen_symmetric, ln_gamma, normal_cdf,
    normal_pdf, normal_quantile, normal_sf, regularized_incomplete_beta, student_t_cdf,
    student_t_pdf, student_t_quantile, student_t_sf, truncated_normal_cdf, CholeskyDecomposition,
    LuDecomposition, Matrix, OlsSolution, QrDecomposition, TwoWayFeProjector, WelfordStats,
};
pub use lp::{solve_lp, LpConstraintSense, LpOptions, LpProblem, LpSolution, LpStatus, VarBound};
pub use panel::{PanelCsvSchema, PanelData, PanelMetadata, PanelObservation};
pub use rng::{derive_draw_rng, SplitMix64, Xoshiro256StarStar};
pub use sun_abraham::{
    estimate_sun_abraham, AggregateAttEstimate, CohortCellEstimate, ControlCohort, DofAdjustment,
    EventTimeEstimate, InferenceDistribution, SunAbrahamConfig, SunAbrahamDiagnostics,
    SunAbrahamResult, VarianceMethod,
};
