//! Pure-Rust exact Two-Phase Simplex linear programming solver.
//!
//! Solves general linear programs with inequality constraints, equality constraints, and
//! free, one-sided, or boxed decision variables using Phase I feasibility, Dantzig/Bland
//! anti-cycling pivoting, Harris-stabilized ratio testing, and periodic explicit LU basis
//! refactorization with Product-Form-of-Inverse (PFI) eta updates. Returns exact primal
//! solutions, dual shadow prices, and the optimal basis required by Rambachan & Roth (2023)
//! HonestDiD identified sets and ARP conditioning.

use crate::error::{DidimpError, Result};
use crate::linalg::{
    axpy4_neg_unrolled, compensated_dot, dot4_unrolled, LuDecomposition, LuWorkspace, Matrix,
};

/// Linear constraint relation sense.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LpConstraintSense {
    /// $a^\top x \le b$.
    LessEqual,
    /// $a^\top x = b$.
    Equal,
    /// $a^\top x \ge b$.
    GreaterEqual,
}

/// Lower and upper bounds on a single decision variable $x_j \in [l_j, u_j]$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VarBound {
    /// Lower bound (`f64::NEG_INFINITY` if unbounded below).
    pub lower: f64,
    /// Upper bound (`f64::INFINITY` if unbounded above).
    pub upper: f64,
}

impl VarBound {
    /// Unbounded (free) variable $x_j \in (-\infty, +\infty)$.
    pub const fn free() -> Self {
        Self {
            lower: f64::NEG_INFINITY,
            upper: f64::INFINITY,
        }
    }

    /// Standard non-negative variable $x_j \ge 0$.
    pub const fn non_negative() -> Self {
        Self {
            lower: 0.0,
            upper: f64::INFINITY,
        }
    }

    /// Box-constrained variable $x_j \in [\text{lower}, \text{upper}]$.
    pub const fn boxed(lower: f64, upper: f64) -> Self {
        Self { lower, upper }
    }
}

/// General linear program in minimization form:
///
/// $$\min_{x \in \mathbb{R}^n} c^\top x \quad \text{s.t.} \quad A_i x \lesseqgtr b_i,\ l_j \le x_j \le u_j.$$
#[derive(Debug, Clone, PartialEq)]
pub struct LpProblem {
    /// Objective vector $c \in \mathbb{R}^n$.
    pub objective: Vec<f64>,
    /// Constraint matrix $A \in \mathbb{R}^{m \times n}$.
    pub constraints: Matrix,
    /// Right-hand-side vector $b \in \mathbb{R}^m$.
    pub rhs: Vec<f64>,
    /// Constraint senses (length $m$).
    pub senses: Vec<LpConstraintSense>,
    /// Variable bounds (length $n$).
    pub bounds: Vec<VarBound>,
}

/// Numerical tolerances and control options for the pure-Rust Simplex solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LpOptions {
    /// Primal feasibility tolerance (default `1e-10`).
    pub feasibility_tol: f64,
    /// Dual optimality (reduced-cost) tolerance (default `1e-11`).
    pub optimality_tol: f64,
    /// Pivot magnitude tolerance (default `1e-10`).
    pub pivot_tol: f64,
    /// Maximum number of Simplex pivots across Phase I + Phase II (default `10_000`).
    pub max_iterations: usize,
    /// Number of consecutive degenerate pivots before switching to Bland's anti-cycling rule (default `5`).
    pub bland_trigger: usize,
    /// Refactorize the explicit basis LU from original columns every `refactor_interval` pivots (default `25`).
    pub refactor_interval: usize,
}

impl Default for LpOptions {
    fn default() -> Self {
        Self {
            feasibility_tol: 1e-10,
            optimality_tol: 1e-11,
            pivot_tol: 1e-10,
            max_iterations: 10_000,
            bland_trigger: 5,
            refactor_interval: 25,
        }
    }
}

/// Termination status of the Simplex LP solver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LpStatus {
    /// Provably optimal primal-dual solution found within tolerances.
    Optimal,
    /// Feasible region is empty (Phase I objective strictly positive).
    Infeasible,
    /// Objective is unbounded below along an improving extreme ray.
    Unbounded,
    /// Exceeded `max_iterations` without reaching optimality.
    MaxIterations,
}

/// Complete output of [`solve_lp`], including primal vector, dual multipliers, and optimal basis.
#[derive(Debug, Clone, PartialEq)]
pub struct LpSolution {
    /// Solver termination status.
    pub status: LpStatus,
    /// Optimal objective value $c^\top x^*$ (`f64::NAN` if infeasible/unbounded).
    pub objective: f64,
    /// Optimal primal decision vector $x^* \in \mathbb{R}^n$ (empty if not optimal).
    pub primal: Vec<f64>,
    /// Dual shadow prices corresponding to each original constraint row (length $m$).
    pub dual: Vec<f64>,
    /// Active basis column indices in the canonical standard form (used for ARP conditioning).
    pub basis: Vec<usize>,
    /// Total Simplex iterations performed across Phase I and Phase II.
    pub iterations: usize,
    /// Maximum primal constraint violation $\|\text{violation}\|_\infty$.
    pub primal_residual: f64,
    /// Maximum dual reduced-cost violation.
    pub dual_residual: f64,
}

#[derive(Debug, Clone, Copy)]
enum VarTransform {
    Fixed(f64),
    LowerShifted { lower: f64, col: usize },
    UpperFlipped { upper: f64, col: usize },
    FreeSplit { pos_col: usize, neg_col: usize },
}

/// Contiguous column-major matrix storage for zero-indirection Simplex pricing and basis assembly.
#[derive(Debug, Clone)]
pub(crate) struct ColMatrix {
    nrows: usize,
    ncols: usize,
    data: Vec<f64>,
}

impl ColMatrix {
    fn with_capacity(nrows: usize, col_cap: usize) -> Self {
        Self {
            nrows,
            ncols: 0,
            data: Vec::with_capacity(nrows * col_cap),
        }
    }

    #[inline]
    fn nrows(&self) -> usize {
        self.nrows
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.ncols
    }

    #[inline]
    fn col(&self, j: usize) -> &[f64] {
        &self.data[j * self.nrows..(j + 1) * self.nrows]
    }

    #[inline]
    fn col_mut(&mut self, j: usize) -> &mut [f64] {
        &mut self.data[j * self.nrows..(j + 1) * self.nrows]
    }

    fn push_zero_col(&mut self) -> usize {
        let idx = self.ncols;
        self.data.resize((idx + 1) * self.nrows, 0.0);
        self.ncols += 1;
        idx
    }

    fn extract_rows(&self, active_rows: &[usize]) -> Self {
        let m_act = active_rows.len();
        let mut data = Vec::with_capacity(m_act * self.ncols);
        for j in 0..self.ncols {
            let src = self.col(j);
            for &r in active_rows {
                data.push(src[r]);
            }
        }
        Self {
            nrows: m_act,
            ncols: self.ncols,
            data,
        }
    }
}

/// Reusable workspace for zero-allocation Simplex pivots, LU basis refactorization, and PFI eta updates.
#[derive(Debug, Clone)]
pub(crate) struct SimplexWorkspace {
    b_mat: Matrix,
    lu: LuDecomposition,
    lu_ws: LuWorkspace,
    /// Flat contiguous eta vectors (`eta_rows.len() * m`).
    eta_cols: Vec<f64>,
    eta_rows: Vec<usize>,
    is_basic: Vec<bool>,
    basis: Vec<usize>,
    x_b: Vec<f64>,
    c_b: Vec<f64>,
    y: Vec<f64>,
    y_fresh: Vec<f64>,
    d: Vec<f64>,
    u_tmp: Vec<f64>,
}

impl SimplexWorkspace {
    pub(crate) fn new(m: usize, n: usize, refactor_interval: usize) -> Self {
        let cap_etas = refactor_interval.max(1);
        Self {
            b_mat: Matrix::zeros(m, m),
            lu: LuDecomposition::new_buffer(m.max(1)),
            lu_ws: LuWorkspace::with_capacity(m.max(1)),
            eta_cols: Vec::with_capacity(cap_etas * m),
            eta_rows: Vec::with_capacity(cap_etas),
            is_basic: vec![false; n],
            basis: vec![0; m],
            x_b: vec![0.0; m],
            c_b: vec![0.0; m],
            y: vec![0.0; m],
            y_fresh: vec![0.0; m],
            d: vec![0.0; m],
            u_tmp: vec![0.0; m],
        }
    }

    fn ensure_dims(&mut self, m: usize, n: usize) {
        if self.b_mat.nrows() != m || self.b_mat.ncols() != m {
            self.b_mat = Matrix::zeros(m, m);
        }
        if self.is_basic.len() < n {
            self.is_basic.resize(n, false);
        }
        if self.basis.len() != m {
            self.basis.resize(m, 0);
        }
        if self.x_b.len() != m {
            self.x_b.resize(m, 0.0);
            self.c_b.resize(m, 0.0);
            self.y.resize(m, 0.0);
            self.y_fresh.resize(m, 0.0);
            self.d.resize(m, 0.0);
            self.u_tmp.resize(m, 0.0);
        }
    }

    fn load_cached_basis(
        &mut self,
        b_mat: &Matrix,
        lu: &LuDecomposition,
        init_is_basic: &[bool],
        init_basis: &[usize],
        init_x_b: &[f64],
    ) {
        let m = init_basis.len();
        self.b_mat.as_mut_slice().copy_from_slice(b_mat.as_slice());
        self.lu.n = lu.n;
        self.lu.lu.as_mut_slice().copy_from_slice(lu.lu.as_slice());
        self.lu.piv.copy_from_slice(&lu.piv);
        self.lu.piv_sign = lu.piv_sign;
        self.eta_cols.clear();
        self.eta_rows.clear();
        self.is_basic[..init_is_basic.len()].copy_from_slice(init_is_basic);
        self.basis[..m].copy_from_slice(init_basis);
        self.x_b[..m].copy_from_slice(init_x_b);
    }

    fn refactorize(&mut self, cols: &ColMatrix, basis: &[usize], m: usize) -> Result<()> {
        let b_slice = self.b_mat.as_mut_slice();
        for (col_pos, &var_idx) in basis.iter().enumerate() {
            let col = cols.col(var_idx);
            for row in 0..m {
                b_slice[row * m + col_pos] = col[row];
            }
        }
        self.lu.factorize_into(&self.b_mat)?;
        self.eta_cols.clear();
        self.eta_rows.clear();
        Ok(())
    }

    #[inline]
    fn ftran_into(&mut self, rhs: &[f64], out: &mut [f64], m: usize) -> Result<()> {
        self.lu
            .solve_refined_into(&self.b_mat, rhs, out, &mut self.lu_ws)?;
        for (idx, &p) in self.eta_rows.iter().enumerate() {
            let eta_col = &self.eta_cols[idx * m..(idx + 1) * m];
            let dp = eta_col[p];
            let vp = out[p] / dp;
            axpy4_neg_unrolled(&mut out[..p], vp, &eta_col[..p]);
            axpy4_neg_unrolled(&mut out[p + 1..m], vp, &eta_col[p + 1..m]);
            out[p] = vp;
        }
        Ok(())
    }

    #[inline]
    fn btran_into(&mut self, rhs: &[f64], out: &mut [f64], m: usize) -> Result<()> {
        self.u_tmp.copy_from_slice(rhs);
        for (idx, &p) in self.eta_rows.iter().enumerate().rev() {
            let eta_col = &self.eta_cols[idx * m..(idx + 1) * m];
            let dp = eta_col[p];
            let sum = self.u_tmp[p]
                - dot4_unrolled(&eta_col[..p], &self.u_tmp[..p])
                - dot4_unrolled(&eta_col[p + 1..m], &self.u_tmp[p + 1..m]);
            self.u_tmp[p] = sum / dp;
        }
        self.lu
            .solve_transpose_refined_into(&self.b_mat, &self.u_tmp, out, &mut self.lu_ws)
    }

    #[inline]
    fn push_eta(&mut self, pivot_row: usize, d: &[f64]) {
        self.eta_rows.push(pivot_row);
        self.eta_cols.extend_from_slice(d);
    }
}

enum PhaseOutcome {
    Optimal {
        basis: Vec<usize>,
        x_b: Vec<f64>,
        y: Vec<f64>,
        dual_residual: f64,
        iterations: usize,
    },
    Unbounded {
        iterations: usize,
    },
    MaxIterations {
        iterations: usize,
    },
}

fn run_simplex_phase(
    cols: &ColMatrix,
    costs: &[f64],
    rhs: &[f64],
    mut basis: Vec<usize>,
    options: LpOptions,
    max_iters: usize,
    ws: &mut SimplexWorkspace,
) -> Result<PhaseOutcome> {
    let m = rhs.len();
    let n = cols.ncols();
    let c_scale = costs.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let b_scale = rhs.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let opt_tol = if c_scale > 0.0 {
        options.optimality_tol * c_scale
    } else {
        options.optimality_tol
    };
    let feas_tol = if b_scale > 0.0 {
        options.feasibility_tol * b_scale
    } else {
        options.feasibility_tol
    };
    if m == 0 {
        let mut dual_res = 0.0_f64;
        for &c in costs {
            if c < -opt_tol {
                return Ok(PhaseOutcome::Unbounded { iterations: 0 });
            }
            if -c > dual_res {
                dual_res = -c;
            }
        }
        return Ok(PhaseOutcome::Optimal {
            basis: Vec::new(),
            x_b: Vec::new(),
            y: Vec::new(),
            dual_residual: dual_res,
            iterations: 0,
        });
    }

    ws.ensure_dims(m, n);
    ws.is_basic[..n].fill(false);
    for &b in &basis {
        ws.is_basic[b] = true;
    }

    ws.refactorize(cols, &basis, m)?;
    let mut x_b_buf = std::mem::take(&mut ws.x_b);
    let mut y_buf = std::mem::take(&mut ws.y);
    let mut y_fresh_buf = std::mem::take(&mut ws.y_fresh);
    let mut d_buf = std::mem::take(&mut ws.d);

    let run_res = (|| -> Result<PhaseOutcome> {
        ws.ftran_into(rhs, &mut x_b_buf, m)?;
        for v in &mut x_b_buf {
            if *v < 0.0 && *v > -feas_tol {
                *v = 0.0;
            }
        }
        if c_scale == 0.0 {
            return Ok(PhaseOutcome::Optimal {
                basis,
                x_b: x_b_buf.clone(),
                y: vec![0.0_f64; m],
                dual_residual: 0.0,
                iterations: 0,
            });
        }

        let mut iters = 0usize;
        let mut consecutive_degenerate = 0usize;
        let refactor_interval = options.refactor_interval.max(1);

        loop {
            if iters >= max_iters {
                return Ok(PhaseOutcome::MaxIterations { iterations: iters });
            }

            for (i, &var_idx) in basis.iter().enumerate() {
                ws.c_b[i] = costs[var_idx];
            }
            let c_b_copy_ptr = &ws.c_b;
            // Copy c_b into u_tmp inside btran_into safely by passing slice via temporary borrow split:
            y_fresh_buf.copy_from_slice(c_b_copy_ptr);
            ws.btran_into(&y_fresh_buf, &mut y_buf, m)?;

            let use_bland = consecutive_degenerate >= options.bland_trigger;
            let mut enter_col: Option<usize> = None;
            let mut best_rc = -opt_tol;
            let mut max_dual_viol = 0.0_f64;

            for j in 0..n {
                if ws.is_basic[j] {
                    continue;
                }
                let rc = costs[j] - dot4_unrolled(&y_buf, cols.col(j));
                if -rc > max_dual_viol {
                    max_dual_viol = -rc;
                }
                if use_bland {
                    if rc < -opt_tol {
                        enter_col = Some(j);
                        break;
                    }
                } else if rc < best_rc {
                    best_rc = rc;
                    enter_col = Some(j);
                }
            }

            let Some(q) = enter_col else {
                if !ws.eta_rows.is_empty() {
                    ws.refactorize(cols, &basis, m)?;
                    ws.ftran_into(rhs, &mut x_b_buf, m)?;
                    for v in &mut x_b_buf {
                        if *v < 0.0 && *v > -feas_tol {
                            *v = 0.0;
                        }
                    }
                    y_buf.copy_from_slice(&ws.c_b);
                    ws.btran_into(&y_buf, &mut y_fresh_buf, m)?;
                    let mut re_viol = 0.0_f64;
                    let mut still_improving = false;
                    for j in 0..n {
                        if ws.is_basic[j] {
                            continue;
                        }
                        let rc = costs[j] - dot4_unrolled(&y_fresh_buf, cols.col(j));
                        if -rc > re_viol {
                            re_viol = -rc;
                        }
                        if rc < -opt_tol {
                            still_improving = true;
                        }
                    }
                    if still_improving {
                        continue;
                    }
                    return Ok(PhaseOutcome::Optimal {
                        basis,
                        x_b: x_b_buf.clone(),
                        y: y_fresh_buf.clone(),
                        dual_residual: re_viol,
                        iterations: iters,
                    });
                }

                return Ok(PhaseOutcome::Optimal {
                    basis,
                    x_b: x_b_buf.clone(),
                    y: y_buf.clone(),
                    dual_residual: max_dual_viol,
                    iterations: iters,
                });
            };

            ws.ftran_into(cols.col(q), &mut d_buf, m)?;

            let mut has_pos_piv = d_buf.iter().any(|&di| di > options.pivot_tol);
            if !has_pos_piv && !ws.eta_rows.is_empty() {
                ws.refactorize(cols, &basis, m)?;
                ws.ftran_into(rhs, &mut x_b_buf, m)?;
                ws.ftran_into(cols.col(q), &mut d_buf, m)?;
                has_pos_piv = d_buf.iter().any(|&di| di > options.pivot_tol);
            }
            if !has_pos_piv {
                return Ok(PhaseOutcome::Unbounded { iterations: iters });
            }

            let leave_row = if use_bland {
                let mut best_row: Option<usize> = None;
                let mut best_ratio = f64::INFINITY;
                for i in 0..m {
                    if d_buf[i] > options.pivot_tol {
                        let numer = if x_b_buf[i] <= feas_tol {
                            0.0
                        } else {
                            x_b_buf[i]
                        };
                        let ratio = numer / d_buf[i];
                        let better = match best_row {
                            None => true,
                            Some(br) => {
                                if ratio < best_ratio - 1e-12 * (1.0 + best_ratio) {
                                    true
                                } else if (ratio - best_ratio).abs() <= 1e-12 * (1.0 + best_ratio) {
                                    basis[i] < basis[br]
                                } else {
                                    false
                                }
                            }
                        };
                        if better {
                            best_ratio = ratio;
                            best_row = Some(i);
                        }
                    }
                }
                best_row
            } else {
                let harris_eps = 0.5 * feas_tol;
                let mut theta_max = f64::INFINITY;
                for i in 0..m {
                    if d_buf[i] > options.pivot_tol {
                        let bound = (x_b_buf[i].max(0.0) + harris_eps) / d_buf[i];
                        if bound < theta_max {
                            theta_max = bound;
                        }
                    }
                }
                let mut best_row: Option<usize> = None;
                let mut best_piv = 0.0_f64;
                for i in 0..m {
                    if d_buf[i] > options.pivot_tol {
                        let ratio = x_b_buf[i].max(0.0) / d_buf[i];
                        if ratio <= theta_max + 1e-14 * (1.0 + theta_max) && d_buf[i] > best_piv {
                            best_piv = d_buf[i];
                            best_row = Some(i);
                        }
                    }
                }
                best_row
            };

            let Some(p) = leave_row else {
                return Ok(PhaseOutcome::Unbounded { iterations: iters });
            };

            let step = (x_b_buf[p] / d_buf[p]).max(0.0);
            let rc_q = costs[q] - dot4_unrolled(&y_buf, cols.col(q));
            let obj_drop = step * (-rc_q).max(0.0);
            if step <= feas_tol || obj_drop <= feas_tol * c_scale {
                consecutive_degenerate += 1;
            } else {
                consecutive_degenerate = 0;
            }

            let mut neg_drift = false;
            for i in 0..m {
                x_b_buf[i] -= step * d_buf[i];
                if x_b_buf[i] < -feas_tol {
                    neg_drift = true;
                } else if x_b_buf[i] < 0.0 {
                    x_b_buf[i] = 0.0;
                }
            }
            x_b_buf[p] = step;

            let old_var = basis[p];
            ws.is_basic[old_var] = false;
            basis[p] = q;
            ws.is_basic[q] = true;
            iters += 1;

            let need_refactor = ws.eta_rows.len() + 1 >= refactor_interval
                || d_buf[p].abs() < 1e-5
                || neg_drift
                || consecutive_degenerate == options.bland_trigger;
            if need_refactor {
                ws.refactorize(cols, &basis, m)?;
                ws.ftran_into(rhs, &mut x_b_buf, m)?;
                for v in &mut x_b_buf {
                    if *v < 0.0 && *v > -feas_tol {
                        *v = 0.0;
                    }
                }
            } else {
                ws.push_eta(p, &d_buf[..m]);
            }
        }
    })();

    ws.x_b = x_b_buf;
    ws.y = y_buf;
    ws.y_fresh = y_fresh_buf;
    ws.d = d_buf;
    run_res
}

/// Status-only termination result from a zero-allocation Simplex phase using workspace buffers.
enum PhaseStatus {
    Optimal,
    Unbounded,
    MaxIterations,
}

/// Runs a Simplex phase completely in-place inside `ws` with zero heap allocations.
/// On `PhaseStatus::Optimal`, `ws.basis`, `ws.x_b`, and `ws.y` hold the optimal solution.
fn run_simplex_phase_in_place(
    cols: &ColMatrix,
    costs: &[f64],
    rhs: &[f64],
    options: LpOptions,
    max_iters: usize,
    preloaded_lu: bool,
    ws: &mut SimplexWorkspace,
) -> Result<PhaseStatus> {
    let m = rhs.len();
    let n = cols.ncols();
    let c_scale = costs.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let b_scale = rhs.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let opt_tol = if c_scale > 0.0 {
        options.optimality_tol * c_scale
    } else {
        options.optimality_tol
    };
    let feas_tol = if b_scale > 0.0 {
        options.feasibility_tol * b_scale
    } else {
        options.feasibility_tol
    };
    if m == 0 {
        for &c in costs {
            if c < -opt_tol {
                return Ok(PhaseStatus::Unbounded);
            }
        }
        return Ok(PhaseStatus::Optimal);
    }

    let mut basis_buf = std::mem::take(&mut ws.basis);
    let mut x_b_buf = std::mem::take(&mut ws.x_b);
    let mut y_buf = std::mem::take(&mut ws.y);
    let mut y_fresh_buf = std::mem::take(&mut ws.y_fresh);
    let mut d_buf = std::mem::take(&mut ws.d);

    let run_res = (|| -> Result<PhaseStatus> {
        if !preloaded_lu {
            ws.is_basic[..n].fill(false);
            for &b in &basis_buf[..m] {
                ws.is_basic[b] = true;
            }
            ws.refactorize(cols, &basis_buf[..m], m)?;
            ws.ftran_into(rhs, &mut x_b_buf[..m], m)?;
            for v in &mut x_b_buf[..m] {
                if *v < 0.0 && *v > -feas_tol {
                    *v = 0.0;
                }
            }
        }
        if c_scale == 0.0 {
            y_buf[..m].fill(0.0);
            return Ok(PhaseStatus::Optimal);
        }

        let mut iters = 0usize;
        let mut consecutive_degenerate = 0usize;
        let refactor_interval = options.refactor_interval.max(1);

        loop {
            if iters >= max_iters {
                return Ok(PhaseStatus::MaxIterations);
            }

            for (i, &var_idx) in basis_buf[..m].iter().enumerate() {
                ws.c_b[i] = costs[var_idx];
            }
            y_fresh_buf[..m].copy_from_slice(&ws.c_b[..m]);
            ws.btran_into(&y_fresh_buf[..m], &mut y_buf[..m], m)?;

            let use_bland = consecutive_degenerate >= options.bland_trigger;
            let mut enter_col: Option<usize> = None;
            let mut best_rc = -opt_tol;

            for j in 0..n {
                if ws.is_basic[j] {
                    continue;
                }
                let rc = costs[j] - dot4_unrolled(&y_buf[..m], cols.col(j));
                if use_bland {
                    if rc < -opt_tol {
                        enter_col = Some(j);
                        break;
                    }
                } else if rc < best_rc {
                    best_rc = rc;
                    enter_col = Some(j);
                }
            }

            let Some(q) = enter_col else {
                if !ws.eta_rows.is_empty() {
                    ws.refactorize(cols, &basis_buf[..m], m)?;
                    ws.ftran_into(rhs, &mut x_b_buf[..m], m)?;
                    for v in &mut x_b_buf[..m] {
                        if *v < 0.0 && *v > -feas_tol {
                            *v = 0.0;
                        }
                    }
                    y_buf[..m].copy_from_slice(&ws.c_b[..m]);
                    ws.btran_into(&y_buf[..m], &mut y_fresh_buf[..m], m)?;
                    let mut still_improving = false;
                    for j in 0..n {
                        if ws.is_basic[j] {
                            continue;
                        }
                        let rc = costs[j] - dot4_unrolled(&y_fresh_buf[..m], cols.col(j));
                        if rc < -opt_tol {
                            still_improving = true;
                            break;
                        }
                    }
                    if still_improving {
                        continue;
                    }
                    y_buf[..m].copy_from_slice(&y_fresh_buf[..m]);
                    return Ok(PhaseStatus::Optimal);
                }

                return Ok(PhaseStatus::Optimal);
            };

            ws.ftran_into(cols.col(q), &mut d_buf[..m], m)?;

            let mut has_pos_piv = d_buf[..m].iter().any(|&di| di > options.pivot_tol);
            if !has_pos_piv && !ws.eta_rows.is_empty() {
                ws.refactorize(cols, &basis_buf[..m], m)?;
                ws.ftran_into(rhs, &mut x_b_buf[..m], m)?;
                ws.ftran_into(cols.col(q), &mut d_buf[..m], m)?;
                has_pos_piv = d_buf[..m].iter().any(|&di| di > options.pivot_tol);
            }
            if !has_pos_piv {
                return Ok(PhaseStatus::Unbounded);
            }

            let leave_row = if use_bland {
                let mut best_row: Option<usize> = None;
                let mut best_ratio = f64::INFINITY;
                for i in 0..m {
                    if d_buf[i] > options.pivot_tol {
                        let numer = if x_b_buf[i] <= feas_tol {
                            0.0
                        } else {
                            x_b_buf[i]
                        };
                        let ratio = numer / d_buf[i];
                        let better = match best_row {
                            None => true,
                            Some(br) => {
                                if ratio < best_ratio - 1e-12 * (1.0 + best_ratio) {
                                    true
                                } else if (ratio - best_ratio).abs() <= 1e-12 * (1.0 + best_ratio) {
                                    basis_buf[i] < basis_buf[br]
                                } else {
                                    false
                                }
                            }
                        };
                        if better {
                            best_ratio = ratio;
                            best_row = Some(i);
                        }
                    }
                }
                best_row
            } else {
                let harris_eps = 0.5 * feas_tol;
                let mut theta_max = f64::INFINITY;
                for i in 0..m {
                    if d_buf[i] > options.pivot_tol {
                        let bound = (x_b_buf[i].max(0.0) + harris_eps) / d_buf[i];
                        if bound < theta_max {
                            theta_max = bound;
                        }
                    }
                }
                let mut best_row: Option<usize> = None;
                let mut best_piv = 0.0_f64;
                for i in 0..m {
                    if d_buf[i] > options.pivot_tol {
                        let ratio = x_b_buf[i].max(0.0) / d_buf[i];
                        if ratio <= theta_max + 1e-14 * (1.0 + theta_max) && d_buf[i] > best_piv {
                            best_piv = d_buf[i];
                            best_row = Some(i);
                        }
                    }
                }
                best_row
            };

            let Some(p) = leave_row else {
                return Ok(PhaseStatus::Unbounded);
            };

            let step = (x_b_buf[p] / d_buf[p]).max(0.0);
            let rc_q = costs[q] - dot4_unrolled(&y_buf[..m], cols.col(q));
            let obj_drop = step * (-rc_q).max(0.0);
            if step <= feas_tol || obj_drop <= feas_tol * c_scale {
                consecutive_degenerate += 1;
            } else {
                consecutive_degenerate = 0;
            }

            let mut neg_drift = false;
            for i in 0..m {
                x_b_buf[i] -= step * d_buf[i];
                if x_b_buf[i] < -feas_tol {
                    neg_drift = true;
                } else if x_b_buf[i] < 0.0 {
                    x_b_buf[i] = 0.0;
                }
            }
            x_b_buf[p] = step;

            let old_var = basis_buf[p];
            ws.is_basic[old_var] = false;
            basis_buf[p] = q;
            ws.is_basic[q] = true;
            iters += 1;

            let need_refactor = ws.eta_rows.len() + 1 >= refactor_interval
                || d_buf[p].abs() < 1e-5
                || neg_drift
                || consecutive_degenerate == options.bland_trigger;
            if need_refactor {
                ws.refactorize(cols, &basis_buf[..m], m)?;
                ws.ftran_into(rhs, &mut x_b_buf[..m], m)?;
                for v in &mut x_b_buf[..m] {
                    if *v < 0.0 && *v > -feas_tol {
                        *v = 0.0;
                    }
                }
            } else {
                ws.push_eta(p, &d_buf[..m]);
            }
        }
    })();

    ws.basis = basis_buf;
    ws.x_b = x_b_buf;
    ws.y = y_buf;
    ws.y_fresh = y_fresh_buf;
    ws.d = d_buf;
    run_res
}

/// Pre-standardized equality LP $\{x \ge 0 : A x = b\}$ with cached Phase-I feasible basis
/// and pre-factorized initial basis LU for zero-allocation repeated Phase-II solves (HonestDiD ARP).
#[derive(Debug, Clone)]
pub(crate) struct PreparedNonNegEqLp {
    n_vars: usize,
    is_infeasible: bool,
    act_cols: ColMatrix,
    act_rhs: Vec<f64>,
    phase2_basis: Vec<usize>,
    init_is_basic: Vec<bool>,
    init_b_mat: Matrix,
    init_lu: LuDecomposition,
    init_x_b: Vec<f64>,
    phase1_iters: usize,
    options: LpOptions,
}

impl PreparedNonNegEqLp {
    /// Builds and runs Phase I once for $\min c^\top x$ s.t. $A x = b, x \ge 0$.
    pub(crate) fn prepare(constraints: &Matrix, rhs: &[f64], options: LpOptions) -> Result<Self> {
        let m_std = constraints.nrows();
        let n_real = constraints.ncols();
        if rhs.len() != m_std {
            return Err(DidimpError::DimensionMismatch {
                expected: format!("rhs length == {m_std}"),
                actual: format!("{}", rhs.len()),
            });
        }
        let mut b_std = rhs.to_vec();
        let mut cols = ColMatrix::with_capacity(m_std, n_real + m_std);
        for j in 0..n_real {
            let idx = cols.push_zero_col();
            let dst = cols.col_mut(idx);
            for i in 0..m_std {
                dst[i] = constraints.get(i, j).unwrap_or(0.0);
            }
        }
        let mut global_max = 0.0_f64;
        for r in 0..m_std {
            for j in 0..n_real {
                let a = cols.col(j)[r].abs();
                if a > global_max {
                    global_max = a;
                }
            }
        }
        let min_scale_row = 1e-14 * global_max;
        for r in 0..m_std {
            if b_std[r] < 0.0 {
                b_std[r] = -b_std[r];
                for j in 0..n_real {
                    cols.col_mut(j)[r] = -cols.col(j)[r];
                }
            }
            // Row infinity-norm equilibration keeps mixed-scale equality bases well-conditioned,
            // while skipping pure-roundoff rows (<= 1e-14 * global_max).
            let mut row_max = 0.0_f64;
            for j in 0..n_real {
                let a = cols.col(j)[r].abs();
                if a > row_max {
                    row_max = a;
                }
            }
            if row_max > min_scale_row {
                let inv = 1.0 / row_max;
                b_std[r] *= inv;
                for j in 0..n_real {
                    cols.col_mut(j)[r] *= inv;
                }
            }
        }

        if m_std == 0 {
            return Ok(Self {
                n_vars: n_real,
                is_infeasible: false,
                act_cols: cols,
                act_rhs: Vec::new(),
                phase2_basis: Vec::new(),
                init_is_basic: vec![false; n_real],
                init_b_mat: Matrix::zeros(0, 0),
                init_lu: LuDecomposition::new_buffer(1),
                init_x_b: Vec::new(),
                phase1_iters: 0,
                options,
            });
        }

        let mut p1_cols = cols.clone();
        let mut p1_costs = vec![0.0_f64; n_real + m_std];
        let mut init_basis = vec![0usize; m_std];
        for r in 0..m_std {
            let art_idx = p1_cols.push_zero_col();
            p1_cols.col_mut(art_idx)[r] = 1.0;
            p1_costs[art_idx] = 1.0;
            init_basis[r] = art_idx;
        }

        let mut ws = SimplexWorkspace::new(m_std, p1_cols.ncols(), options.refactor_interval);
        match run_simplex_phase(
            &p1_cols,
            &p1_costs,
            &b_std,
            init_basis,
            options,
            options.max_iterations,
            &mut ws,
        )? {
            PhaseOutcome::MaxIterations { .. } | PhaseOutcome::Unbounded { .. } => Ok(Self {
                n_vars: n_real,
                is_infeasible: true,
                act_cols: ColMatrix::with_capacity(0, 0),
                act_rhs: Vec::new(),
                phase2_basis: Vec::new(),
                init_is_basic: Vec::new(),
                init_b_mat: Matrix::zeros(0, 0),
                init_lu: LuDecomposition::new_buffer(1),
                init_x_b: Vec::new(),
                phase1_iters: 0,
                options,
            }),
            PhaseOutcome::Optimal {
                basis,
                x_b,
                iterations,
                ..
            } => {
                let mut art_sum = 0.0_f64;
                for (i, &var_idx) in basis.iter().enumerate() {
                    if var_idx >= n_real {
                        art_sum += x_b[i].max(0.0);
                    }
                }
                let b_scale = b_std.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
                let art_tol = if b_scale > 0.0 {
                    options.feasibility_tol * b_scale * 10.0
                } else {
                    options.feasibility_tol * 10.0
                };
                if art_sum > art_tol {
                    return Ok(Self {
                        n_vars: n_real,
                        is_infeasible: true,
                        act_cols: ColMatrix::with_capacity(0, 0),
                        act_rhs: Vec::new(),
                        phase2_basis: Vec::new(),
                        init_is_basic: Vec::new(),
                        init_b_mat: Matrix::zeros(0, 0),
                        init_lu: LuDecomposition::new_buffer(1),
                        init_x_b: Vec::new(),
                        phase1_iters: iterations,
                        options,
                    });
                }

                let mut cur_basis = basis;
                let mut cur_is_basic = vec![false; p1_cols.ncols()];
                for &v in &cur_basis {
                    cur_is_basic[v] = true;
                }
                let mut redundant_basis_positions: Vec<usize> = Vec::new();
                ws.refactorize(&p1_cols, &cur_basis, m_std)?;
                let mut ep = vec![0.0_f64; m_std];
                let mut w_buf = vec![0.0_f64; m_std];

                for p in 0..m_std {
                    if cur_basis[p] < n_real {
                        continue;
                    }
                    ep.fill(0.0);
                    ep[p] = 1.0;
                    ws.btran_into(&ep, &mut w_buf, m_std)?;
                    let mut best_j: Option<usize> = None;
                    let mut best_abs = options.pivot_tol;
                    for j in 0..n_real {
                        if cur_is_basic[j] {
                            continue;
                        }
                        let val = dot4_unrolled(&w_buf, p1_cols.col(j)).abs();
                        if val > best_abs {
                            best_abs = val;
                            best_j = Some(j);
                        }
                    }
                    if let Some(j) = best_j {
                        let old_art = cur_basis[p];
                        cur_is_basic[old_art] = false;
                        cur_basis[p] = j;
                        cur_is_basic[j] = true;
                        ws.refactorize(&p1_cols, &cur_basis, m_std)?;
                    } else {
                        redundant_basis_positions.push(p);
                    }
                }

                let (active_rows, phase2_basis) = if redundant_basis_positions.is_empty() {
                    ((0..m_std).collect::<Vec<_>>(), cur_basis)
                } else {
                    let mut drop_row = vec![false; m_std];
                    let mut new_basis = Vec::with_capacity(m_std - redundant_basis_positions.len());
                    for (p, &var_idx) in cur_basis.iter().enumerate() {
                        if redundant_basis_positions.contains(&p) {
                            if let Some(row_pos) = p1_cols
                                .col(var_idx)
                                .iter()
                                .position(|&v| (v - 1.0).abs() < 0.5)
                            {
                                drop_row[row_pos] = true;
                            }
                        } else {
                            new_basis.push(var_idx);
                        }
                    }
                    let act: Vec<usize> = (0..m_std).filter(|&r| !drop_row[r]).collect();
                    (act, new_basis)
                };

                let act_cols = if active_rows.len() == m_std {
                    cols
                } else {
                    cols.extract_rows(&active_rows)
                };
                let act_rhs: Vec<f64> = active_rows.iter().map(|&r| b_std[r]).collect();
                let m_act = active_rows.len();
                let mut init_is_basic = vec![false; n_real];
                for &v in &phase2_basis {
                    init_is_basic[v] = true;
                }
                let mut init_b_mat = Matrix::zeros(m_act, m_act);
                let mut init_lu = LuDecomposition::new_buffer(m_act.max(1));
                let mut init_x_b = vec![0.0_f64; m_act];
                if m_act > 0 {
                    let b_slice = init_b_mat.as_mut_slice();
                    for (col_pos, &var_idx) in phase2_basis.iter().enumerate() {
                        let col = act_cols.col(var_idx);
                        for row in 0..m_act {
                            b_slice[row * m_act + col_pos] = col[row];
                        }
                    }
                    init_lu.factorize_into(&init_b_mat)?;
                    let mut lu_ws = LuWorkspace::with_capacity(m_act);
                    init_lu.solve_refined_into(&init_b_mat, &act_rhs, &mut init_x_b, &mut lu_ws)?;
                    let b_scale = act_rhs.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
                    let feas_tol = if b_scale > 0.0 {
                        options.feasibility_tol * b_scale
                    } else {
                        options.feasibility_tol
                    };
                    for v in &mut init_x_b {
                        if *v < 0.0 && *v > -feas_tol {
                            *v = 0.0;
                        }
                    }
                }

                Ok(Self {
                    n_vars: n_real,
                    is_infeasible: false,
                    act_cols,
                    act_rhs,
                    phase2_basis,
                    init_is_basic,
                    init_b_mat,
                    init_lu,
                    init_x_b,
                    phase1_iters: iterations,
                    options,
                })
            }
        }
    }

    pub(crate) fn new_workspace(&self) -> SimplexWorkspace {
        SimplexWorkspace::new(
            self.act_cols.nrows(),
            self.n_vars,
            self.options.refactor_interval,
        )
    }

    /// Solves only the optimal objective value (and status) using the cached initial LU and `ws`
    /// with ZERO heap allocations (fast path for Hybrid ARP Monte Carlo draws).
    pub(crate) fn solve_objective_only(
        &self,
        costs: &[f64],
        ws: &mut SimplexWorkspace,
    ) -> Result<(LpStatus, f64)> {
        if self.is_infeasible {
            return Ok((LpStatus::Infeasible, f64::NAN));
        }
        let m = self.act_rhs.len();
        ws.ensure_dims(m, self.n_vars);
        let preloaded = if m > 0 {
            ws.load_cached_basis(
                &self.init_b_mat,
                &self.init_lu,
                &self.init_is_basic,
                &self.phase2_basis,
                &self.init_x_b,
            );
            true
        } else {
            false
        };
        let rem = self
            .options
            .max_iterations
            .saturating_sub(self.phase1_iters);
        match run_simplex_phase_in_place(
            &self.act_cols,
            costs,
            &self.act_rhs,
            self.options,
            rem,
            preloaded,
            ws,
        )? {
            PhaseStatus::Unbounded => Ok((LpStatus::Unbounded, f64::NEG_INFINITY)),
            PhaseStatus::MaxIterations => Ok((LpStatus::MaxIterations, f64::NAN)),
            PhaseStatus::Optimal => {
                let mut obj = 0.0_f64;
                for (pos, &var_idx) in ws.basis[..m].iter().enumerate() {
                    obj += costs[var_idx] * ws.x_b[pos].max(0.0);
                }
                Ok((LpStatus::Optimal, obj))
            }
        }
    }

    /// Solves Phase II into caller-owned `primal_out` and `basis_out` using cached initial LU
    /// with ZERO heap allocations.
    pub(crate) fn solve_full_into(
        &self,
        costs: &[f64],
        ws: &mut SimplexWorkspace,
        primal_out: &mut [f64],
        basis_out: &mut Vec<usize>,
    ) -> Result<(LpStatus, f64)> {
        if self.is_infeasible {
            basis_out.clear();
            return Ok((LpStatus::Infeasible, f64::NAN));
        }
        let m = self.act_rhs.len();
        ws.ensure_dims(m, self.n_vars);
        let preloaded = if m > 0 {
            ws.load_cached_basis(
                &self.init_b_mat,
                &self.init_lu,
                &self.init_is_basic,
                &self.phase2_basis,
                &self.init_x_b,
            );
            true
        } else {
            false
        };
        let rem = self
            .options
            .max_iterations
            .saturating_sub(self.phase1_iters);
        match run_simplex_phase_in_place(
            &self.act_cols,
            costs,
            &self.act_rhs,
            self.options,
            rem,
            preloaded,
            ws,
        )? {
            PhaseStatus::Unbounded => {
                basis_out.clear();
                Ok((LpStatus::Unbounded, f64::NEG_INFINITY))
            }
            PhaseStatus::MaxIterations => {
                basis_out.clear();
                Ok((LpStatus::MaxIterations, f64::NAN))
            }
            PhaseStatus::Optimal => {
                primal_out[..self.n_vars].fill(0.0);
                for (pos, &var_idx) in ws.basis[..m].iter().enumerate() {
                    primal_out[var_idx] = ws.x_b[pos].max(0.0);
                }
                basis_out.clear();
                basis_out.extend_from_slice(&ws.basis[..m]);
                let objective = dot4_unrolled(costs, &primal_out[..self.n_vars]);
                Ok((LpStatus::Optimal, objective))
            }
        }
    }
}

/// Solves a general linear program [`LpProblem`] via the exact pure-Rust Two-Phase Simplex algorithm.
pub fn solve_lp(problem: &LpProblem, options: LpOptions) -> Result<LpSolution> {
    let n_orig = problem.objective.len();
    let m_orig = problem.constraints.nrows();

    if problem.constraints.ncols() != n_orig {
        return Err(DidimpError::DimensionMismatch {
            expected: format!("constraint columns == {n_orig}"),
            actual: format!("{}", problem.constraints.ncols()),
        });
    }
    if problem.rhs.len() != m_orig || problem.senses.len() != m_orig {
        return Err(DidimpError::DimensionMismatch {
            expected: format!("rhs and senses length == {m_orig}"),
            actual: format!("rhs={}, senses={}", problem.rhs.len(), problem.senses.len()),
        });
    }
    if problem.bounds.len() != n_orig {
        return Err(DidimpError::DimensionMismatch {
            expected: format!("bounds length == {n_orig}"),
            actual: format!("{}", problem.bounds.len()),
        });
    }
    if problem.objective.iter().any(|v| !v.is_finite())
        || problem.rhs.iter().any(|v| !v.is_finite())
        || problem
            .constraints
            .as_slice()
            .iter()
            .any(|v| !v.is_finite())
    {
        return Err(DidimpError::NonFiniteValue {
            context: "LpProblem inputs".to_string(),
        });
    }

    // Validate variable bounds upfront; inverted bounds imply immediate infeasibility.
    for (j, bnd) in problem.bounds.iter().enumerate() {
        if bnd.lower.is_nan()
            || bnd.upper.is_nan()
            || bnd.lower == f64::INFINITY
            || bnd.upper == f64::NEG_INFINITY
        {
            return Err(DidimpError::InvalidConfiguration {
                parameter: "bounds",
                reason: format!(
                    "invalid bound on variable {j}: [{}, {}]",
                    bnd.lower, bnd.upper
                ),
            });
        }
        if bnd.lower > bnd.upper + options.feasibility_tol {
            return Ok(LpSolution {
                status: LpStatus::Infeasible,
                objective: f64::NAN,
                primal: Vec::new(),
                dual: Vec::new(),
                basis: Vec::new(),
                iterations: 0,
                primal_residual: f64::INFINITY,
                dual_residual: 0.0,
            });
        }
    }

    // Count extra upper-bound rows needed for boxed variables (finite lower < finite upper).
    let mut boxed_vars: Vec<(usize, f64, f64)> = Vec::new();
    for (j, bnd) in problem.bounds.iter().enumerate() {
        if bnd.lower.is_finite()
            && bnd.upper.is_finite()
            && (bnd.upper - bnd.lower) > options.feasibility_tol
        {
            boxed_vars.push((j, bnd.lower, bnd.upper));
        }
    }

    let m_std = m_orig + boxed_vars.len();
    let mut b_std = vec![0.0_f64; m_std];
    b_std[..m_orig].copy_from_slice(&problem.rhs[..m_orig]);

    // Transform original variables into non-negative standard columns in flat ColMatrix.
    let mut transforms: Vec<VarTransform> = Vec::with_capacity(n_orig);
    let mut cols = ColMatrix::with_capacity(m_std, 2 * n_orig + m_std);
    let mut costs: Vec<f64> = Vec::with_capacity(2 * n_orig + m_std);
    let mut const_obj = 0.0_f64;

    let mut boxed_row_for_var: Vec<Option<usize>> = vec![None; n_orig];
    for (idx, &(j, lo, hi)) in boxed_vars.iter().enumerate() {
        let r = m_orig + idx;
        boxed_row_for_var[j] = Some(r);
        b_std[r] = hi - lo;
    }

    for j in 0..n_orig {
        let bnd = problem.bounds[j];
        let cj = problem.objective[j];

        if bnd.lower.is_finite()
            && bnd.upper.is_finite()
            && (bnd.upper - bnd.lower).abs() <= options.feasibility_tol
        {
            let fixed_val = 0.5 * (bnd.lower + bnd.upper);
            const_obj += cj * fixed_val;
            for i in 0..m_orig {
                let aij = problem.constraints.get(i, j).unwrap_or(0.0);
                b_std[i] -= aij * fixed_val;
            }
            transforms.push(VarTransform::Fixed(fixed_val));
        } else if bnd.lower.is_finite() {
            const_obj += cj * bnd.lower;
            let col_idx = cols.push_zero_col();
            let col = cols.col_mut(col_idx);
            for i in 0..m_orig {
                let aij = problem.constraints.get(i, j).unwrap_or(0.0);
                b_std[i] -= aij * bnd.lower;
                col[i] = aij;
            }
            if let Some(br) = boxed_row_for_var[j] {
                col[br] = 1.0;
            }
            costs.push(cj);
            transforms.push(VarTransform::LowerShifted {
                lower: bnd.lower,
                col: col_idx,
            });
        } else if bnd.upper.is_finite() {
            const_obj += cj * bnd.upper;
            let col_idx = cols.push_zero_col();
            let col = cols.col_mut(col_idx);
            for i in 0..m_orig {
                let aij = problem.constraints.get(i, j).unwrap_or(0.0);
                b_std[i] -= aij * bnd.upper;
                col[i] = -aij;
            }
            costs.push(-cj);
            transforms.push(VarTransform::UpperFlipped {
                upper: bnd.upper,
                col: col_idx,
            });
        } else {
            let pos_col = cols.push_zero_col();
            let neg_col = cols.push_zero_col();
            for i in 0..m_orig {
                let aij = problem.constraints.get(i, j).unwrap_or(0.0);
                cols.col_mut(pos_col)[i] = aij;
                cols.col_mut(neg_col)[i] = -aij;
            }
            costs.push(cj);
            costs.push(-cj);
            transforms.push(VarTransform::FreeSplit { pos_col, neg_col });
        }
    }

    // Row infinity-norm equilibration on original constraint rows BEFORE adding unit slacks,
    // preventing tiny-coefficient rows from triggering false Unbounded via pivot_tol.
    // Skip pure-roundoff rows (<= 1e-14 * global_max) so numerical zeros are never magnified to O(1).
    let n_structural = cols.ncols();
    let mut global_max = 0.0_f64;
    for r in 0..m_orig {
        for j in 0..n_structural {
            let a = cols.col(j)[r].abs();
            if a > global_max {
                global_max = a;
            }
        }
    }
    let min_scale_row = 1e-14 * global_max;
    let mut row_scale = vec![1.0_f64; m_std];
    for r in 0..m_orig {
        let mut row_max = 0.0_f64;
        for j in 0..n_structural {
            let a = cols.col(j)[r].abs();
            if a > row_max {
                row_max = a;
            }
        }
        if row_max > min_scale_row {
            let inv = 1.0 / row_max;
            row_scale[r] = inv;
            b_std[r] *= inv;
            for j in 0..n_structural {
                cols.col_mut(j)[r] *= inv;
            }
        }
    }

    let mut row_slack_col: Vec<Option<(usize, f64)>> = vec![None; m_std];
    for i in 0..m_orig {
        match problem.senses[i] {
            LpConstraintSense::LessEqual => {
                let idx = cols.push_zero_col();
                cols.col_mut(idx)[i] = 1.0;
                costs.push(0.0);
                row_slack_col[i] = Some((idx, 1.0));
            }
            LpConstraintSense::GreaterEqual => {
                let idx = cols.push_zero_col();
                cols.col_mut(idx)[i] = -1.0;
                costs.push(0.0);
                row_slack_col[i] = Some((idx, -1.0));
            }
            LpConstraintSense::Equal => {}
        }
    }
    for r in m_orig..m_std {
        let idx = cols.push_zero_col();
        cols.col_mut(idx)[r] = 1.0;
        costs.push(0.0);
        row_slack_col[r] = Some((idx, 1.0));
    }

    let n_real = cols.ncols();
    let mut row_sign = vec![1.0_f64; m_std];
    for r in 0..m_std {
        if b_std[r] < 0.0 {
            b_std[r] = -b_std[r];
            row_sign[r] = -1.0;
            for j in 0..n_real {
                cols.col_mut(j)[r] = -cols.col(j)[r];
            }
            if let Some((_, ref mut sgn)) = row_slack_col[r] {
                *sgn = -*sgn;
            }
        }
    }

    if m_std == 0 {
        let c_scale = costs.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let opt_tol = if c_scale > 0.0 {
            options.optimality_tol * c_scale
        } else {
            options.optimality_tol
        };
        for &c in &costs {
            if c < -opt_tol {
                return Ok(LpSolution {
                    status: LpStatus::Unbounded,
                    objective: f64::NEG_INFINITY,
                    primal: Vec::new(),
                    dual: Vec::new(),
                    basis: Vec::new(),
                    iterations: 0,
                    primal_residual: 0.0,
                    dual_residual: 0.0,
                });
            }
        }
        let primal = reconstruct_primal(&transforms, &vec![0.0; n_real]);
        let obj = compensated_dot(&problem.objective, &primal);
        return Ok(LpSolution {
            status: LpStatus::Optimal,
            objective: obj,
            primal,
            dual: Vec::new(),
            basis: Vec::new(),
            iterations: 0,
            primal_residual: 0.0,
            dual_residual: 0.0,
        });
    }

    let mut p1_cols = cols.clone();
    let mut p1_costs = vec![0.0_f64; n_real];
    let mut init_basis = vec![0usize; m_std];
    let mut need_phase1 = false;

    for r in 0..m_std {
        if let Some((slack_idx, sgn)) = row_slack_col[r] {
            if sgn > 0.0 {
                init_basis[r] = slack_idx;
                continue;
            }
        }
        need_phase1 = true;
        let art_idx = p1_cols.push_zero_col();
        p1_cols.col_mut(art_idx)[r] = 1.0;
        p1_costs.push(1.0);
        init_basis[r] = art_idx;
    }

    let mut ws = SimplexWorkspace::new(m_std, p1_cols.ncols(), options.refactor_interval);
    let mut total_iters = 0usize;
    let mut active_rows: Vec<usize> = (0..m_std).collect();
    let mut phase2_basis = init_basis;

    if need_phase1 {
        match run_simplex_phase(
            &p1_cols,
            &p1_costs,
            &b_std,
            phase2_basis,
            options,
            options.max_iterations,
            &mut ws,
        )? {
            PhaseOutcome::MaxIterations { iterations } => {
                return Ok(LpSolution {
                    status: LpStatus::MaxIterations,
                    objective: f64::NAN,
                    primal: Vec::new(),
                    dual: Vec::new(),
                    basis: Vec::new(),
                    iterations,
                    primal_residual: f64::INFINITY,
                    dual_residual: f64::INFINITY,
                });
            }
            PhaseOutcome::Unbounded { iterations } => {
                return Err(DidimpError::LpFailure {
                    reason: format!("Phase I unexpectedly unbounded after {iterations} iterations"),
                });
            }
            PhaseOutcome::Optimal {
                basis,
                x_b,
                iterations,
                ..
            } => {
                total_iters += iterations;
                let mut art_sum = 0.0_f64;
                for (i, &var_idx) in basis.iter().enumerate() {
                    if var_idx >= n_real {
                        art_sum += x_b[i].max(0.0);
                    }
                }
                let b_scale = b_std.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
                let art_tol = if b_scale > 0.0 {
                    options.feasibility_tol * b_scale * 10.0
                } else {
                    options.feasibility_tol * 10.0
                };
                if art_sum > art_tol {
                    return Ok(LpSolution {
                        status: LpStatus::Infeasible,
                        objective: f64::NAN,
                        primal: Vec::new(),
                        dual: Vec::new(),
                        basis: Vec::new(),
                        iterations: total_iters,
                        primal_residual: art_sum,
                        dual_residual: 0.0,
                    });
                }

                let mut cur_basis = basis;
                let mut cur_is_basic = vec![false; p1_cols.ncols()];
                for &v in &cur_basis {
                    cur_is_basic[v] = true;
                }
                let mut redundant_basis_positions: Vec<usize> = Vec::new();
                ws.refactorize(&p1_cols, &cur_basis, m_std)?;
                let mut ep = vec![0.0_f64; m_std];
                let mut w_buf = vec![0.0_f64; m_std];

                for p in 0..m_std {
                    if cur_basis[p] < n_real {
                        continue;
                    }
                    ep.fill(0.0);
                    ep[p] = 1.0;
                    ws.btran_into(&ep, &mut w_buf, m_std)?;
                    let mut best_j: Option<usize> = None;
                    let mut best_abs = options.pivot_tol;
                    for j in 0..n_real {
                        if cur_is_basic[j] {
                            continue;
                        }
                        let val = dot4_unrolled(&w_buf, p1_cols.col(j)).abs();
                        if val > best_abs {
                            best_abs = val;
                            best_j = Some(j);
                        }
                    }
                    if let Some(j) = best_j {
                        let old_art = cur_basis[p];
                        cur_is_basic[old_art] = false;
                        cur_basis[p] = j;
                        cur_is_basic[j] = true;
                        ws.refactorize(&p1_cols, &cur_basis, m_std)?;
                    } else {
                        redundant_basis_positions.push(p);
                    }
                }

                if redundant_basis_positions.is_empty() {
                    phase2_basis = cur_basis;
                } else {
                    let mut drop_row = vec![false; m_std];
                    let mut new_basis = Vec::with_capacity(m_std - redundant_basis_positions.len());
                    for (p, &var_idx) in cur_basis.iter().enumerate() {
                        if redundant_basis_positions.contains(&p) {
                            if let Some(row_pos) = p1_cols
                                .col(var_idx)
                                .iter()
                                .position(|&v| (v - 1.0).abs() < 0.5)
                            {
                                drop_row[row_pos] = true;
                            }
                        } else {
                            new_basis.push(var_idx);
                        }
                    }
                    active_rows = (0..m_std).filter(|&r| !drop_row[r]).collect();
                    phase2_basis = new_basis;
                }
            }
        }
    }

    let m_act = active_rows.len();
    let act_cols = if m_act == m_std {
        cols
    } else {
        cols.extract_rows(&active_rows)
    };
    let act_rhs: Vec<f64> = active_rows.iter().map(|&r| b_std[r]).collect();

    let remaining_iters = options.max_iterations.saturating_sub(total_iters);
    match run_simplex_phase(
        &act_cols,
        &costs,
        &act_rhs,
        phase2_basis,
        options,
        remaining_iters,
        &mut ws,
    )? {
        PhaseOutcome::Unbounded { iterations } => Ok(LpSolution {
            status: LpStatus::Unbounded,
            objective: f64::NEG_INFINITY,
            primal: Vec::new(),
            dual: Vec::new(),
            basis: Vec::new(),
            iterations: total_iters + iterations,
            primal_residual: 0.0,
            dual_residual: 0.0,
        }),
        PhaseOutcome::MaxIterations { iterations } => Ok(LpSolution {
            status: LpStatus::MaxIterations,
            objective: f64::NAN,
            primal: Vec::new(),
            dual: Vec::new(),
            basis: Vec::new(),
            iterations: total_iters + iterations,
            primal_residual: f64::INFINITY,
            dual_residual: f64::INFINITY,
        }),
        PhaseOutcome::Optimal {
            basis,
            x_b,
            y,
            dual_residual,
            iterations,
        } => {
            total_iters += iterations;
            let mut x_std = vec![0.0_f64; n_real];
            for (pos, &var_idx) in basis.iter().enumerate() {
                x_std[var_idx] = x_b[pos].max(0.0);
            }

            let primal = reconstruct_primal(&transforms, &x_std);
            let objective = compensated_dot(&problem.objective, &primal);
            let _ = const_obj;

            // Map dual multipliers back to the original m_orig constraints (undoing row equilibration & sign flip).
            let mut dual = vec![0.0_f64; m_orig];
            for (act_pos, &orig_std_row) in active_rows.iter().enumerate() {
                if orig_std_row < m_orig {
                    dual[orig_std_row] =
                        row_sign[orig_std_row] * row_scale[orig_std_row] * y[act_pos];
                }
            }

            // Compute exact primal residual on original problem.
            let ax = problem.constraints.matvec(&primal)?;
            let mut primal_residual = 0.0_f64;
            for i in 0..m_orig {
                let viol = match problem.senses[i] {
                    LpConstraintSense::LessEqual => (ax[i] - problem.rhs[i]).max(0.0),
                    LpConstraintSense::GreaterEqual => (problem.rhs[i] - ax[i]).max(0.0),
                    LpConstraintSense::Equal => (ax[i] - problem.rhs[i]).abs(),
                };
                if viol > primal_residual {
                    primal_residual = viol;
                }
            }
            for (j, bnd) in problem.bounds.iter().enumerate() {
                if bnd.lower.is_finite() {
                    primal_residual = primal_residual.max((bnd.lower - primal[j]).max(0.0));
                }
                if bnd.upper.is_finite() {
                    primal_residual = primal_residual.max((primal[j] - bnd.upper).max(0.0));
                }
            }

            Ok(LpSolution {
                status: LpStatus::Optimal,
                objective,
                primal,
                dual,
                basis,
                iterations: total_iters,
                primal_residual,
                dual_residual,
            })
        }
    }
}

fn reconstruct_primal(transforms: &[VarTransform], x_std: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(transforms.len());
    for tr in transforms {
        let val = match *tr {
            VarTransform::Fixed(v) => v,
            VarTransform::LowerShifted { lower, col } => lower + x_std[col],
            VarTransform::UpperFlipped { upper, col } => upper - x_std[col],
            VarTransform::FreeSplit { pos_col, neg_col } => x_std[pos_col] - x_std[neg_col],
        };
        out.push(val);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lp_mixed_constraints_boxed_and_free_vars() -> Result<()> {
        // Minimize -3 x0 + 2 x1 - x2
        // s.t.  x0 + x1 <= 4
        //       x0 - x2 == 1
        //       2 x1 + x2 >= 2
        //       0 <= x0 <= 3, -1 <= x1 <= 5, x2 free
        // Since x2 = x0 - 1:
        //   obj = -3 x0 + 2 x1 - (x0 - 1) = -4 x0 + 2 x1 + 1 (want x0 large, x1 small)
        //   2 x1 + x0 - 1 >= 2 => 2 x1 >= 3 - x0.
        //   At x0 = 3: 2 x1 >= 0 => x1 = 0 (satisfies x0 + x1 = 3 <= 4, x1 in [-1, 5]), x2 = 2.
        //   Minimum objective = -4(3) + 2(0) + 1 = -11.
        let a = Matrix::from_row_major(
            3,
            3,
            vec![
                1.0, 1.0, 0.0, // <= 4
                1.0, 0.0, -1.0, // == 1
                0.0, 2.0, 1.0, // >= 2
            ],
        )?;
        let prob = LpProblem {
            objective: vec![-3.0, 2.0, -1.0],
            constraints: a,
            rhs: vec![4.0, 1.0, 2.0],
            senses: vec![
                LpConstraintSense::LessEqual,
                LpConstraintSense::Equal,
                LpConstraintSense::GreaterEqual,
            ],
            bounds: vec![
                VarBound::boxed(0.0, 3.0),
                VarBound::boxed(-1.0, 5.0),
                VarBound::free(),
            ],
        };
        let sol = solve_lp(&prob, LpOptions::default())?;
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!((sol.objective - (-11.0)).abs() < 1e-11);
        assert!((sol.primal[0] - 3.0).abs() < 1e-11);
        assert!((sol.primal[1] - 0.0).abs() < 1e-11);
        assert!((sol.primal[2] - 2.0).abs() < 1e-11);
        assert!(sol.primal_residual < 1e-11);
        assert!(sol.dual_residual < 1e-11);
        Ok(())
    }

    #[test]
    fn test_lp_redundant_equalities_and_strong_duality() -> Result<()> {
        // Minimize 2 x0 + 3 x1 + x2
        // s.t. x0 + x1 + x2 == 4
        //      2 x0 + 2 x1 + 2 x2 == 8  (exact duplicate row!)
        //      x0 - x1 == 0
        //      x >= 0
        // Feasible: x0 = x1 = t, x2 = 4 - 2t (0 <= t <= 2).
        // Obj = 5t + (4 - 2t) = 4 + 3t => min at t = 0 => x = [0, 0, 4], obj = 4.
        let a = Matrix::from_row_major(3, 3, vec![1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 1.0, -1.0, 0.0])?;
        let rhs = vec![4.0, 8.0, 0.0];
        let prob = LpProblem {
            objective: vec![2.0, 3.0, 1.0],
            constraints: a,
            rhs: rhs.clone(),
            senses: vec![LpConstraintSense::Equal; 3],
            bounds: vec![VarBound::non_negative(); 3],
        };
        let sol = solve_lp(&prob, LpOptions::default())?;
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!((sol.objective - 4.0).abs() < 1e-12);
        assert!((sol.primal[2] - 4.0).abs() < 1e-12);
        let dual_obj = compensated_dot(&rhs, &sol.dual);
        assert!((dual_obj - sol.objective).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn test_lp_beale_degeneracy_and_infeasible_unbounded() -> Result<()> {
        // Classic Beale (1955) cycling test LP:
        // Minimize -0.75 x0 + 20 x1 - 0.5 x2 + 6 x3
        // s.t.  0.25 x0 - 8 x1 - x2 + 9 x3 <= 0
        //       0.50 x0 - 12 x1 - 0.5 x2 + 3 x3 <= 0
        //       x2 <= 1
        //       x >= 0
        // Unique optimum at x = [1, 0, 1, 0], objective = -1.25.
        let a = Matrix::from_row_major(
            3,
            4,
            vec![
                0.25, -8.0, -1.0, 9.0, 0.50, -12.0, -0.5, 3.0, 0.0, 0.0, 1.0, 0.0,
            ],
        )?;
        let beale = LpProblem {
            objective: vec![-0.75, 20.0, -0.5, 6.0],
            constraints: a,
            rhs: vec![0.0, 0.0, 1.0],
            senses: vec![LpConstraintSense::LessEqual; 3],
            bounds: vec![VarBound::non_negative(); 4],
        };
        let sol = solve_lp(&beale, LpOptions::default())?;
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!((sol.objective - (-1.25)).abs() < 1e-12);

        // Infeasible LP: x0 + x1 <= 1 and x0 + x1 >= 3, x >= 0
        let a_inf = Matrix::from_row_major(2, 2, vec![1.0, 1.0, 1.0, 1.0])?;
        let inf_prob = LpProblem {
            objective: vec![1.0, 1.0],
            constraints: a_inf,
            rhs: vec![1.0, 3.0],
            senses: vec![
                LpConstraintSense::LessEqual,
                LpConstraintSense::GreaterEqual,
            ],
            bounds: vec![VarBound::non_negative(); 2],
        };
        assert_eq!(
            solve_lp(&inf_prob, LpOptions::default())?.status,
            LpStatus::Infeasible
        );

        // Unbounded LP: min -x0 - x1 s.t. x0 - x1 <= 1, x >= 0
        let a_unb = Matrix::from_row_major(1, 2, vec![1.0, -1.0])?;
        let unb_prob = LpProblem {
            objective: vec![-1.0, -1.0],
            constraints: a_unb,
            rhs: vec![1.0],
            senses: vec![LpConstraintSense::LessEqual],
            bounds: vec![VarBound::non_negative(); 2],
        };
        assert_eq!(
            solve_lp(&unb_prob, LpOptions::default())?.status,
            LpStatus::Unbounded
        );
        Ok(())
    }
}
