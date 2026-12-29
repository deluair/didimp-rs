//! Structured error types for `didimp-core`.
//!
//! Every fallible operation in the library returns [`Result<T>`] (`std::result::Result<T, DidimpError>`).
//! Library code never panics via `unwrap()` or `expect()`.

use std::fmt;

/// Convenience result alias parameterized by [`DidimpError`].
pub type Result<T> = std::result::Result<T, DidimpError>;

/// Comprehensive error enumeration covering validation, numerical linear algebra,
/// linear programming, econometric identification, and I/O failures.
#[derive(Debug, Clone, PartialEq)]
pub enum DidimpError {
    /// Input dataset or vector is empty where non-empty input is required.
    EmptyInput {
        /// Human-readable context describing the empty input.
        context: &'static str,
    },
    /// Dimension mismatch between matrices, vectors, or panel columns.
    DimensionMismatch {
        /// Description of expected dimensions or shape.
        expected: String,
        /// Description of actual observed dimensions or shape.
        actual: String,
    },
    /// Encountered a `NaN` or infinite `f64` where finite values are required.
    NonFiniteValue {
        /// Field or column name where the non-finite value appeared.
        context: String,
    },
    /// Invalid observation weight (must be strictly positive and finite).
    InvalidWeight {
        /// Row index where the invalid weight occurred.
        row: usize,
        /// Offending weight value.
        value: f64,
    },
    /// Duplicate `(unit, time)` observation key in a panel dataset.
    DuplicatePanelKey {
        /// Unit identifier string.
        unit: String,
        /// Calendar time period.
        time: i64,
    },
    /// Invalid configuration or hyperparameter value.
    InvalidConfiguration {
        /// Parameter name.
        parameter: &'static str,
        /// Explanation of why the value is invalid.
        reason: String,
    },
    /// Treatment path is not binary staggered (absorbing) as required by Sun & Abraham (2021).
    NonStaggeredTreatment {
        /// Unit identifier exhibiting non-staggered or non-binary treatment.
        unit: String,
        /// Calendar period where the violation occurred.
        time: i64,
        /// Detailed diagnostic message.
        detail: String,
    },
    /// No valid control cohort (never-treated or last-treated) is available for identification.
    NoControlCohort {
        /// Explanation of the missing control cohort.
        detail: String,
    },
    /// No valid treatment switchers matched to stable control stayers (dCDH).
    NoValidSwitchers {
        /// Estimator component (e.g., `"DID_M"`, `"DID_l"`).
        estimator: &'static str,
        /// Additional detail.
        detail: String,
    },
    /// Insufficient clusters or residual degrees of freedom for variance estimation.
    InsufficientDegreesOfFreedom {
        /// Required minimum count or condition.
        required: String,
        /// Actual observed count.
        actual: String,
    },
    /// Singular or rank-deficient matrix encountered where full rank is required.
    SingularMatrix {
        /// Routine or factorization name.
        context: &'static str,
        /// Diagnostic detail (e.g., pivot index and magnitude).
        detail: String,
    },
    /// Matrix failed symmetry or positive-definiteness check.
    NotPositiveDefinite {
        /// Routine or factorization name.
        context: &'static str,
        /// Diagnostic detail.
        detail: String,
    },
    /// Iterative numerical solver failed to converge within tolerance and iteration budget.
    ConvergenceFailure {
        /// Algorithm name.
        algorithm: &'static str,
        /// Number of iterations executed.
        iterations: usize,
        /// Last achieved residual or tolerance error.
        residual: f64,
    },
    /// Linear program failure or unexpected solver termination status.
    LpFailure {
        /// Detailed LP failure reason.
        reason: String,
    },
    /// CSV or JSON parsing error.
    ParseError {
        /// Line number (1-indexed) if applicable.
        line: Option<usize>,
        /// Description of the malformed input.
        message: String,
    },
    /// Filesystem or stream I/O error (stored as message string for `Clone + PartialEq`).
    IoError {
        /// Underlying I/O error message.
        message: String,
    },
    /// Placeholder error for scaffolded routines not yet implemented in Stage 1.
    NotImplemented {
        /// Function or component identifier.
        item: &'static str,
    },
}

impl fmt::Display for DidimpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput { context } => write!(f, "empty input: {context}"),
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "dimension mismatch: expected {expected}, got {actual}")
            }
            Self::NonFiniteValue { context } => {
                write!(f, "non-finite floating-point value in {context}")
            }
            Self::InvalidWeight { row, value } => {
                write!(
                    f,
                    "invalid observation weight at row {row}: {value} (must be finite and > 0)"
                )
            }
            Self::DuplicatePanelKey { unit, time } => {
                write!(
                    f,
                    "duplicate panel observation for unit '{unit}' at time {time}"
                )
            }
            Self::InvalidConfiguration { parameter, reason } => {
                write!(f, "invalid configuration for '{parameter}': {reason}")
            }
            Self::NonStaggeredTreatment { unit, time, detail } => {
                write!(
                    f,
                    "non-staggered treatment for unit '{unit}' at time {time}: {detail}"
                )
            }
            Self::NoControlCohort { detail } => {
                write!(f, "no valid control cohort available: {detail}")
            }
            Self::NoValidSwitchers { estimator, detail } => {
                write!(f, "no valid switchers for {estimator}: {detail}")
            }
            Self::InsufficientDegreesOfFreedom { required, actual } => {
                write!(
                    f,
                    "insufficient degrees of freedom: required {required}, actual {actual}"
                )
            }
            Self::SingularMatrix { context, detail } => {
                write!(f, "singular matrix in {context}: {detail}")
            }
            Self::NotPositiveDefinite { context, detail } => {
                write!(f, "matrix is not positive definite in {context}: {detail}")
            }
            Self::ConvergenceFailure {
                algorithm,
                iterations,
                residual,
            } => {
                write!(
                    f,
                    "{algorithm} failed to converge after {iterations} iterations (residual={residual:.3e})"
                )
            }
            Self::LpFailure { reason } => write!(f, "linear program failure: {reason}"),
            Self::ParseError { line, message } => match line {
                Some(ln) => write!(f, "parse error at line {ln}: {message}"),
                None => write!(f, "parse error: {message}"),
            },
            Self::IoError { message } => write!(f, "I/O error: {message}"),
            Self::NotImplemented { item } => write!(f, "not yet implemented: {item}"),
        }
    }
}

impl std::error::Error for DidimpError {}

impl From<std::io::Error> for DidimpError {
    fn from(err: std::io::Error) -> Self {
        Self::IoError {
            message: err.to_string(),
        }
    }
}
