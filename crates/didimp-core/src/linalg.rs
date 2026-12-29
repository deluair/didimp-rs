//! Pure-Rust dense linear algebra, exact two-way fixed effects projection,
//! compensated accumulation, symmetric eigensolver, and statistical special functions.
//!
//! All decompositions operate in IEEE-754 `f64` with explicit pivoting and
//! rank detection to support $10^{-9}$ econometric parity targets without
//! external crates.

use std::collections::VecDeque;
use std::thread;

use crate::error::{DidimpError, Result};

/// Resolves an explicit thread count (`0` means auto-detect via `available_parallelism()`).
#[inline]
pub(crate) fn resolve_threads(n_threads: usize) -> usize {
    if n_threads > 0 {
        n_threads
    } else {
        thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    }
}

/// 4x-unrolled dot product for LLVM NEON / AVX2 auto-vectorization without `unsafe`.
#[inline]
pub(crate) fn dot4_unrolled(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a_chunks, a_rem) = a[..n].as_chunks::<4>();
    let (b_chunks, b_rem) = b[..n].as_chunks::<4>();
    let mut acc0 = 0.0_f64;
    let mut acc1 = 0.0_f64;
    let mut acc2 = 0.0_f64;
    let mut acc3 = 0.0_f64;
    for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
        acc0 += ac[0] * bc[0];
        acc1 += ac[1] * bc[1];
        acc2 += ac[2] * bc[2];
        acc3 += ac[3] * bc[3];
    }
    let mut tail = 0.0_f64;
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        tail += x * y;
    }
    (acc0 + acc1) + (acc2 + acc3) + tail
}

/// 4x-unrolled `dst[i] -= scale * src[i]` update for LLVM NEON / AVX2 FMA auto-vectorization.
#[inline]
pub(crate) fn axpy4_neg_unrolled(dst: &mut [f64], scale: f64, src: &[f64]) {
    let n = dst.len().min(src.len());
    let (d_chunks, d_rem) = dst[..n].as_chunks_mut::<4>();
    let (s_chunks, s_rem) = src[..n].as_chunks::<4>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks.iter()) {
        dc[0] -= scale * sc[0];
        dc[1] -= scale * sc[1];
        dc[2] -= scale * sc[2];
        dc[3] -= scale * sc[3];
    }
    for (d, &s) in d_rem.iter_mut().zip(s_rem.iter()) {
        *d -= scale * s;
    }
}

/// 4x-unrolled `dst[i] += scale * src[i]` update for LLVM NEON / AVX2 FMA auto-vectorization.
#[inline]
pub(crate) fn axpy4_pos_unrolled(dst: &mut [f64], scale: f64, src: &[f64]) {
    let n = dst.len().min(src.len());
    let (d_chunks, d_rem) = dst[..n].as_chunks_mut::<4>();
    let (s_chunks, s_rem) = src[..n].as_chunks::<4>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks.iter()) {
        dc[0] += scale * sc[0];
        dc[1] += scale * sc[1];
        dc[2] += scale * sc[2];
        dc[3] += scale * sc[3];
    }
    for (d, &s) in d_rem.iter_mut().zip(s_rem.iter()) {
        *d += scale * s;
    }
}

/// Dense row-major matrix of IEEE-754 `f64` values.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    /// Number of rows.
    rows: usize,
    /// Number of columns.
    cols: usize,
    /// Contiguous row-major storage of length `rows * cols`.
    data: Vec<f64>,
}

impl Matrix {
    /// Creates a new zero-initialized matrix of shape `(rows, cols)`.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows.saturating_mul(cols)],
        }
    }

    /// Creates a new `n x n` identity matrix.
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.data[i * n + i] = 1.0;
        }
        m
    }

    /// Constructs a matrix from a row-major buffer, validating exact length and finiteness.
    pub fn from_row_major(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        let expected = rows
            .checked_mul(cols)
            .ok_or_else(|| DidimpError::DimensionMismatch {
                expected: format!("{rows} * {cols} (overflow)"),
                actual: data.len().to_string(),
            })?;
        if data.len() != expected {
            return Err(DidimpError::DimensionMismatch {
                expected: format!("{rows}x{cols} ({expected} elements)"),
                actual: format!("{} elements", data.len()),
            });
        }
        if data.iter().any(|v| !v.is_finite()) {
            return Err(DidimpError::NonFiniteValue {
                context: "Matrix::from_row_major".to_string(),
            });
        }
        Ok(Self { rows, cols, data })
    }

    /// Returns the number of rows.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.rows
    }

    /// Returns the number of columns.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.cols
    }

    /// Returns an immutable slice of the underlying row-major storage.
    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Returns a mutable slice of the underlying row-major storage.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Returns entry `(r, c)` if in bounds, or `None`.
    #[inline]
    pub fn get(&self, r: usize, c: usize) -> Option<f64> {
        if r < self.rows && c < self.cols {
            Some(self.data[r * self.cols + c])
        } else {
            None
        }
    }

    /// Sets entry `(r, c)` to `val`, returning an error on out-of-bounds access.
    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: f64) -> Result<()> {
        if r >= self.rows || c >= self.cols {
            return Err(DidimpError::DimensionMismatch {
                expected: format!("index within {}x{}", self.rows, self.cols),
                actual: format!("({r}, {c})"),
            });
        }
        self.data[r * self.cols + c] = val;
        Ok(())
    }

    /// Returns the transpose of this matrix using cache-friendly 32x32 tiled blocking.
    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        const TILE: usize = 32;
        for r0 in (0..self.rows).step_by(TILE) {
            let r_end = (r0 + TILE).min(self.rows);
            for c0 in (0..self.cols).step_by(TILE) {
                let c_end = (c0 + TILE).min(self.cols);
                for r in r0..r_end {
                    let src_row = &self.data[r * self.cols..r * self.cols + c_end];
                    for (c, &val) in src_row.iter().enumerate().skip(c0) {
                        out.data[c * self.rows + r] = val;
                    }
                }
            }
        }
        out
    }

    /// Matrix-matrix product `self * rhs` using L1/L2 cache-blocked tiling (32x32x32)
    /// and 4x-unrolled FMA-friendly row accumulation.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        if self.cols != rhs.rows {
            return Err(DidimpError::DimensionMismatch {
                expected: format!("rhs rows == {}", self.cols),
                actual: format!("{}x{}", rhs.rows, rhs.cols),
            });
        }
        let m = self.rows;
        let k_dim = self.cols;
        let n = rhs.cols;
        let mut out = Self::zeros(m, n);
        const BM: usize = 32;
        const BK: usize = 32;
        const BN: usize = 64;
        for i0 in (0..m).step_by(BM) {
            let i_end = (i0 + BM).min(m);
            for k0 in (0..k_dim).step_by(BK) {
                let k_end = (k0 + BK).min(k_dim);
                for j0 in (0..n).step_by(BN) {
                    let j_end = (j0 + BN).min(n);
                    for i in i0..i_end {
                        let out_ij = &mut out.data[i * n + j0..i * n + j_end];
                        let a_row = &self.data[i * k_dim..i * k_dim + k_end];
                        for (k, &a_ik) in a_row.iter().enumerate().skip(k0) {
                            if a_ik == 0.0 {
                                continue;
                            }
                            let rhs_kj = &rhs.data[k * n + j0..k * n + j_end];
                            axpy4_pos_unrolled(out_ij, a_ik, rhs_kj);
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Matrix-vector product `self * x` into a pre-allocated output slice `out` (zero allocation).
    pub fn matvec_into(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        if self.cols != x.len() {
            return Err(DidimpError::DimensionMismatch {
                expected: format!("vector length == {}", self.cols),
                actual: format!("length {}", x.len()),
            });
        }
        if self.rows != out.len() {
            return Err(DidimpError::DimensionMismatch {
                expected: format!("output length == {}", self.rows),
                actual: format!("length {}", out.len()),
            });
        }
        for (i, dst) in out.iter_mut().enumerate() {
            let row = &self.data[i * self.cols..(i + 1) * self.cols];
            *dst = dot4_unrolled(row, x);
        }
        Ok(())
    }

    /// Matrix-vector product `self * x`.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if self.cols != x.len() {
            return Err(DidimpError::DimensionMismatch {
                expected: format!("vector length == {}", self.cols),
                actual: format!("length {}", x.len()),
            });
        }
        let mut out = vec![0.0; self.rows];
        for (i, dst) in out.iter_mut().enumerate() {
            let row = &self.data[i * self.cols..(i + 1) * self.cols];
            *dst = compensated_dot(row, x);
        }
        Ok(out)
    }

    /// Extracts a row slice if `r < nrows()`.
    #[inline]
    pub fn row(&self, r: usize) -> Option<&[f64]> {
        if r < self.rows {
            Some(&self.data[r * self.cols..(r + 1) * self.cols])
        } else {
            None
        }
    }

    /// Extracts column `c` as a newly allocated `Vec<f64>`.
    pub fn column(&self, c: usize) -> Result<Vec<f64>> {
        if c >= self.cols {
            return Err(DidimpError::DimensionMismatch {
                expected: format!("column index < {}", self.cols),
                actual: format!("{c}"),
            });
        }
        let mut col = Vec::with_capacity(self.rows);
        for r in 0..self.rows {
            col.push(self.data[r * self.cols + c]);
        }
        Ok(col)
    }
}

/// Computes the Neumaier (improved Kahan–Babuška) compensated sum of a slice.
pub fn compensated_sum(values: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for &x in values {
        let t = sum + x;
        if sum.abs() >= x.abs() {
            comp += (sum - t) + x;
        } else {
            comp += (x - t) + sum;
        }
        sum = t;
    }
    sum + comp
}

/// Computes the Neumaier-compensated inner product of two equally sized slices.
pub fn compensated_dot(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let prod = x * y;
        let t = sum + prod;
        if sum.abs() >= prod.abs() {
            comp += (sum - t) + prod;
        } else {
            comp += (prod - t) + sum;
        }
        sum = t;
    }
    sum + comp
}

/// Online Welford accumulator for numerically stable mean and sample variance.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WelfordStats {
    count: u64,
    mean: f64,
    m2: f64,
}

impl WelfordStats {
    /// Creates an empty accumulator.
    pub fn new() -> Self {
        Self::default()
    }

    /// Incorporates a finite observation `x`.
    pub fn push(&mut self, x: f64) {
        self.count += 1;
        let delta = x - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = x - self.mean;
        self.m2 += delta * delta2;
    }

    /// Returns the number of accumulated samples.
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Returns the sample mean, or `None` if empty.
    pub fn mean(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.mean)
        }
    }

    /// Returns the unbiased sample variance (`ddof = 1`), or `None` if `count < 2`.
    pub fn sample_variance(&self) -> Option<f64> {
        if self.count < 2 {
            None
        } else {
            Some(self.m2 / ((self.count - 1) as f64))
        }
    }

    /// Returns the unbiased sample standard deviation (`ddof = 1`), or `None` if `count < 2`.
    pub fn sample_std(&self) -> Option<f64> {
        self.sample_variance().map(f64::sqrt)
    }
}

/// Column-pivoted Householder QR decomposition $A \Pi = Q R$ with explicit numerical rank.
#[derive(Debug, Clone)]
pub struct QrDecomposition {
    /// Original number of rows $m$.
    pub nrows: usize,
    /// Original number of columns $n$.
    pub ncols: usize,
    /// Numerical rank $p \le \min(m, n)$ determined by tolerance $\tau$.
    pub rank: usize,
    /// Column permutation mapping pivoted column `j` to original column `perm[j]`.
    pub perm: Vec<usize>,
    /// Upper-triangular factor $R \in \mathbb{R}^{k \times n}$ ($k = \min(m, n)$).
    pub r: Matrix,
    /// Compact Householder reflector matrix (lower triangle) and scaling factors `tau`.
    pub reflectors: Matrix,
    /// Householder scalar factors $\beta_j = 2 / \|v_j\|_2^2$.
    pub tau: Vec<f64>,
    /// Contiguous column-major Householder reflector vectors (`k * m`) for fast `Q` / `Q^T` application.
    refl_cols: Vec<f64>,
}

fn scaled_l2_norm(slice: &[f64]) -> f64 {
    let mut max_abs = 0.0_f64;
    for &v in slice {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0.0 {
        return 0.0;
    }
    let inv = 1.0 / max_abs;
    let mut acc0 = 0.0_f64;
    let mut acc1 = 0.0_f64;
    let mut acc2 = 0.0_f64;
    let mut acc3 = 0.0_f64;
    let (chunks, rem) = slice.as_chunks::<4>();
    for ch in chunks {
        let s0 = ch[0] * inv;
        let s1 = ch[1] * inv;
        let s2 = ch[2] * inv;
        let s3 = ch[3] * inv;
        acc0 += s0 * s0;
        acc1 += s1 * s1;
        acc2 += s2 * s2;
        acc3 += s3 * s3;
    }
    let mut tail = 0.0_f64;
    for &v in rem {
        let s = v * inv;
        tail += s * s;
    }
    max_abs * ((acc0 + acc1) + (acc2 + acc3) + tail).sqrt()
}

impl QrDecomposition {
    /// Computes the column-pivoted Householder QR factorization of `a`.
    pub fn factorize(a: &Matrix, rank_tol: Option<f64>) -> Result<Self> {
        Self::factorize_with_threads(a, rank_tol, 0)
    }

    /// Computes the column-pivoted Householder QR factorization of `a`, parallelizing
    /// large trailing-matrix Householder updates across `n_threads` (`0` = auto).
    pub fn factorize_with_threads(
        a: &Matrix,
        rank_tol: Option<f64>,
        n_threads: usize,
    ) -> Result<Self> {
        let m = a.nrows();
        let n = a.ncols();
        if m == 0 || n == 0 {
            return Err(DidimpError::EmptyInput {
                context: "QrDecomposition::factorize",
            });
        }
        if a.as_slice().iter().any(|v| !v.is_finite()) {
            return Err(DidimpError::NonFiniteValue {
                context: "QrDecomposition::factorize".to_string(),
            });
        }
        if let Some(tol) = rank_tol {
            if !tol.is_finite() || tol < 0.0 {
                return Err(DidimpError::InvalidConfiguration {
                    parameter: "rank_tol",
                    reason: format!("rank_tol must be finite and >= 0, got {tol}"),
                });
            }
        }

        let k = m.min(n);
        let threads = resolve_threads(n_threads);

        // Single contiguous flat column-major buffer of shape (n, m) via tiled transpose.
        let mut col_data = vec![0.0_f64; n * m];
        const TILE: usize = 32;
        for r0 in (0..m).step_by(TILE) {
            let r_end = (r0 + TILE).min(m);
            for c0 in (0..n).step_by(TILE) {
                let c_end = (c0 + TILE).min(n);
                for r in r0..r_end {
                    let src_row = &a.data[r * n..r * n + c_end];
                    for (c, &val) in src_row.iter().enumerate().skip(c0) {
                        col_data[c * m + r] = val;
                    }
                }
            }
        }

        let mut perm: Vec<usize> = (0..n).collect();
        let mut col_norms: Vec<f64> = (0..n)
            .map(|c| scaled_l2_norm(&col_data[c * m..(c + 1) * m]))
            .collect();
        let mut orig_norms = col_norms.clone();
        let mut tau = vec![0.0_f64; k];

        for j in 0..k {
            // Pick pivot column with maximum remaining Euclidean norm.
            let mut piv_col = j;
            let mut max_norm = col_norms[j];
            for (c, &cn) in col_norms.iter().enumerate().skip(j + 1) {
                if cn > max_norm {
                    max_norm = cn;
                    piv_col = c;
                }
            }
            if piv_col != j {
                let (left, right) = col_data.split_at_mut(piv_col * m);
                left[j * m..(j + 1) * m].swap_with_slice(&mut right[..m]);
                perm.swap(j, piv_col);
                col_norms.swap(j, piv_col);
                orig_norms.swap(j, piv_col);
            }

            // Compute Householder vector for col j on rows j..m.
            let col_j_start = j * m;
            let x_norm = scaled_l2_norm(&col_data[col_j_start + j..col_j_start + m]);
            if x_norm == 0.0 {
                tau[j] = 0.0;
                continue;
            }

            let x0 = col_data[col_j_start + j];
            let mut sub_nonzero = false;
            for &val in &col_data[col_j_start + j + 1..col_j_start + m] {
                if val != 0.0 {
                    sub_nonzero = true;
                    break;
                }
            }
            if !sub_nonzero {
                tau[j] = 0.0;
                // Row j is eliminated from the trailing submatrix even when no reflector is applied;
                // downdate trailing column norms so pivoting never selects a stale-norm zero column.
                for c in (j + 1)..n {
                    let old_n = col_norms[c];
                    if old_n > 0.0 {
                        let col_slice = &col_data[c * m..(c + 1) * m];
                        let ratio = col_slice[j].abs() / old_n;
                        let temp = (1.0 - ratio) * (1.0 + ratio);
                        if temp <= 0.0 || (old_n * temp.sqrt()) < 1e-3 * orig_norms[c] {
                            let exact = scaled_l2_norm(&col_slice[j + 1..m]);
                            col_norms[c] = exact;
                            orig_norms[c] = exact;
                        } else {
                            col_norms[c] = old_n * temp.sqrt();
                        }
                    }
                }
                continue;
            }

            let alpha = if x0 >= 0.0 { -x_norm } else { x_norm };
            let v0 = x0 - alpha;
            let beta = -v0 / alpha; // Strictly in [1, 2].
            tau[j] = beta;
            col_data[col_j_start + j] = alpha;

            let inv_v0 = 1.0 / v0;
            for val in &mut col_data[col_j_start + j + 1..col_j_start + m] {
                *val *= inv_v0;
            }

            // Apply reflector I - beta * v * v^T to trailing columns j+1..n.
            let n_rem = n - (j + 1);
            if n_rem == 0 {
                continue;
            }
            let (left_cols, right_cols) = col_data.split_at_mut((j + 1) * m);
            let v_tail = &left_cols[col_j_start + j + 1..col_j_start + m];
            let (_, right_norms) = col_norms.split_at_mut(j + 1);
            let (_, right_orig) = orig_norms.split_at_mut(j + 1);

            let rem_work = n_rem * (m - j);
            if threads > 1 && n_rem >= 8 && rem_work >= 131_072 {
                let workers = threads.min(n_rem);
                let cols_per_worker = n_rem.div_ceil(workers);
                thread::scope(|scope| {
                    let mut rem_data = right_cols;
                    let mut rem_cn = right_norms;
                    let mut rem_on = right_orig;
                    while !rem_cn.is_empty() {
                        let take = cols_per_worker.min(rem_cn.len());
                        let (chunk_data, next_data) = rem_data.split_at_mut(take * m);
                        let (chunk_cn, next_cn) = rem_cn.split_at_mut(take);
                        let (chunk_on, next_on) = rem_on.split_at_mut(take);
                        rem_data = next_data;
                        rem_cn = next_cn;
                        rem_on = next_on;

                        scope.spawn(move || {
                            for loc in 0..take {
                                let target = &mut chunk_data[loc * m..(loc + 1) * m];
                                let dot = target[j] + dot4_unrolled(v_tail, &target[j + 1..m]);
                                let scale = beta * dot;
                                target[j] -= scale;
                                axpy4_neg_unrolled(&mut target[j + 1..m], scale, v_tail);

                                let old_n = chunk_cn[loc];
                                if old_n > 0.0 {
                                    let ratio = target[j].abs() / old_n;
                                    let temp = (1.0 - ratio) * (1.0 + ratio);
                                    if temp <= 0.0 || (old_n * temp.sqrt()) < 1e-3 * chunk_on[loc] {
                                        let exact = scaled_l2_norm(&target[j + 1..m]);
                                        chunk_cn[loc] = exact;
                                        chunk_on[loc] = exact;
                                    } else {
                                        chunk_cn[loc] = old_n * temp.sqrt();
                                    }
                                }
                            }
                        });
                    }
                });
            } else {
                for offset in 0..n_rem {
                    let target = &mut right_cols[offset * m..(offset + 1) * m];
                    let dot = target[j] + dot4_unrolled(v_tail, &target[j + 1..m]);
                    let scale = beta * dot;
                    target[j] -= scale;
                    axpy4_neg_unrolled(&mut target[j + 1..m], scale, v_tail);

                    let old_n = right_norms[offset];
                    if old_n > 0.0 {
                        let ratio = target[j].abs() / old_n;
                        let temp = (1.0 - ratio) * (1.0 + ratio);
                        if temp <= 0.0 || (old_n * temp.sqrt()) < 1e-3 * right_orig[offset] {
                            let exact = scaled_l2_norm(&target[j + 1..m]);
                            right_norms[offset] = exact;
                            right_orig[offset] = exact;
                        } else {
                            right_norms[offset] = old_n * temp.sqrt();
                        }
                    }
                }
            }
        }

        // Pack R (k x n), public row-major reflectors (m x k), and fast column-major refl_cols (k * m).
        let mut r_mat = Matrix::zeros(k, n);
        let mut refl_mat = Matrix::zeros(m, k);
        let mut refl_cols = vec![0.0_f64; k * m];
        for c in 0..n {
            let max_r = (c + 1).min(k);
            let col_c = &col_data[c * m..c * m + max_r];
            for (row, &val) in col_c.iter().enumerate() {
                r_mat.data[row * n + c] = val;
            }
        }
        for j in 0..k {
            refl_mat.data[j * k + j] = 1.0;
            refl_cols[j * m + j] = 1.0;
            let src = &col_data[j * m + j + 1..(j + 1) * m];
            refl_cols[j * m + j + 1..(j + 1) * m].copy_from_slice(src);
            for (offset, &val) in src.iter().enumerate() {
                refl_mat.data[(j + 1 + offset) * k + j] = val;
            }
        }

        let r00 = r_mat.data[0].abs();
        let rank = if r00 == 0.0 {
            0
        } else {
            let tol = rank_tol.unwrap_or_else(|| (m.max(n) as f64) * f64::EPSILON * r00);
            let mut r_count = 0usize;
            for j in 0..k {
                if r_mat.data[j * n + j].abs() > tol {
                    r_count = j + 1;
                } else {
                    break;
                }
            }
            r_count
        };

        Ok(Self {
            nrows: m,
            ncols: n,
            rank,
            perm,
            r: r_mat,
            reflectors: refl_mat,
            tau,
            refl_cols,
        })
    }

    /// Applies $Q^\top y$ in-place to a vector of length `self.nrows` using contiguous reflector columns.
    pub fn apply_qt_in_place(&self, y: &mut [f64]) -> Result<()> {
        if y.len() != self.nrows {
            return Err(DidimpError::DimensionMismatch {
                expected: format!("vector length == {}", self.nrows),
                actual: format!("length {}", y.len()),
            });
        }
        let k = self.tau.len();
        let m = self.nrows;
        for j in 0..k {
            let beta = self.tau[j];
            if beta == 0.0 {
                continue;
            }
            let v_tail = &self.refl_cols[j * m + j + 1..(j + 1) * m];
            let dot = y[j] + dot4_unrolled(v_tail, &y[j + 1..m]);
            let scale = beta * dot;
            y[j] -= scale;
            axpy4_neg_unrolled(&mut y[j + 1..m], scale, v_tail);
        }
        Ok(())
    }

    /// Applies $Q y$ in-place to a vector of length `self.nrows` using contiguous reflector columns.
    pub fn apply_q_in_place(&self, y: &mut [f64]) -> Result<()> {
        if y.len() != self.nrows {
            return Err(DidimpError::DimensionMismatch {
                expected: format!("vector length == {}", self.nrows),
                actual: format!("length {}", y.len()),
            });
        }
        let k = self.tau.len();
        let m = self.nrows;
        for j in (0..k).rev() {
            let beta = self.tau[j];
            if beta == 0.0 {
                continue;
            }
            let v_tail = &self.refl_cols[j * m + j + 1..(j + 1) * m];
            let dot = y[j] + dot4_unrolled(v_tail, &y[j + 1..m]);
            let scale = beta * dot;
            y[j] -= scale;
            axpy4_neg_unrolled(&mut y[j + 1..m], scale, v_tail);
        }
        Ok(())
    }

    /// Solves the minimum-norm least-squares problem $\min_x \|A x - b\|_2$ on the estimable basis.
    pub fn solve_least_squares(&self, b: &[f64]) -> Result<OlsSolution> {
        if b.len() != self.nrows {
            return Err(DidimpError::DimensionMismatch {
                expected: format!("rhs length == {}", self.nrows),
                actual: format!("length {}", b.len()),
            });
        }
        if b.iter().any(|v| !v.is_finite()) {
            return Err(DidimpError::NonFiniteValue {
                context: "QrDecomposition::solve_least_squares".to_string(),
            });
        }

        let mut qtb = b.to_vec();
        self.apply_qt_in_place(&mut qtb)?;

        let p = self.rank;
        let n = self.ncols;
        let mut beta_kept = vec![0.0_f64; p];
        for i in (0..p).rev() {
            let rhs = qtb[i]
                - dot4_unrolled(&self.r.data[i * n + i + 1..i * n + p], &beta_kept[i + 1..p]);
            let diag = self.r.data[i * n + i];
            if diag == 0.0 || !diag.is_finite() {
                return Err(DidimpError::SingularMatrix {
                    context: "QrDecomposition::solve_least_squares",
                    detail: format!("zero diagonal at R[{i}, {i}]"),
                });
            }
            beta_kept[i] = rhs / diag;
        }

        // Exact residual e = Q * [0_p; (Q^T b)_{p..m}].
        let mut residuals = qtb;
        for val in residuals.iter_mut().take(p) {
            *val = 0.0;
        }
        self.apply_q_in_place(&mut residuals)?;

        let kept_columns = self.perm[..p].to_vec();
        let dropped_columns = self.perm[p..].to_vec();

        Ok(OlsSolution {
            beta_kept,
            kept_columns,
            dropped_columns,
            residuals,
        })
    }

    /// Forms the inverse Gram matrix $(A_1^\top A_1)^{-1} = R_{11}^{-1} R_{11}^{-\top}$
    /// on the `rank`-dimensional non-collinear column basis.
    pub fn bread_inverse(&self) -> Result<Matrix> {
        let p = self.rank;
        let n = self.ncols;
        if p == 0 {
            return Ok(Matrix::zeros(0, 0));
        }
        // Compute upper-triangular R11^{-1}.
        let mut r_inv = Matrix::zeros(p, p);
        for col in 0..p {
            let diag = self.r.data[col * n + col];
            if diag == 0.0 || !diag.is_finite() {
                return Err(DidimpError::SingularMatrix {
                    context: "QrDecomposition::bread_inverse",
                    detail: format!("zero diagonal at R[{col}, {col}]"),
                });
            }
            r_inv.data[col * p + col] = 1.0 / diag;
            for row in (0..col).rev() {
                let mut sum = 0.0_f64;
                for k in (row + 1)..=col {
                    sum += self.r.data[row * n + k] * r_inv.data[k * p + col];
                }
                r_inv.data[row * p + col] = -sum / self.r.data[row * n + row];
            }
        }

        // Form symmetric H = R11^{-1} * (R11^{-1})^T using 4x-unrolled row dot products.
        let mut h = Matrix::zeros(p, p);
        for i in 0..p {
            for j in i..p {
                let start = j;
                let row_i = &r_inv.data[i * p + start..i * p + p];
                let row_j = &r_inv.data[j * p + start..j * p + p];
                let val = dot4_unrolled(row_i, row_j);
                h.data[i * p + j] = val;
                h.data[j * p + i] = val;
            }
        }
        Ok(h)
    }
}

/// Output of a rank-revealing QR ordinary least-squares solve.
#[derive(Debug, Clone)]
pub struct OlsSolution {
    /// Coefficient vector on the `rank`-dimensional non-collinear basis (ordered by `kept_columns`).
    pub beta_kept: Vec<f64>,
    /// Original column indices retained in the full-rank basis.
    pub kept_columns: Vec<usize>,
    /// Original column indices dropped due to exact or numerical collinearity.
    pub dropped_columns: Vec<usize>,
    /// Residual vector $e = b - A_1 \hat{\beta}_1$.
    pub residuals: Vec<f64>,
}

/// Partial-pivoted LU decomposition $P A = L U$ for square linear systems (e.g., Simplex basis).
#[derive(Debug, Clone)]
pub struct LuDecomposition {
    /// Matrix dimension $n$.
    pub n: usize,
    /// Combined unit-lower-triangular $L$ and upper-triangular $U$ storage.
    pub lu: Matrix,
    /// Row permutation vector (row `i` of `P A` equals row `piv[i]` of `A`).
    pub piv: Vec<usize>,
    /// Sign of the row permutation (`+1` or `-1`).
    pub piv_sign: i8,
}

impl LuDecomposition {
    /// Computes the partial-pivoted LU decomposition of a square matrix `a`.
    pub fn factorize(a: &Matrix) -> Result<Self> {
        let n = a.nrows();
        if n == 0 || a.ncols() != n {
            return Err(DidimpError::DimensionMismatch {
                expected: format!("non-empty square matrix ({n}x{n})"),
                actual: format!("{}x{}", a.nrows(), a.ncols()),
            });
        }
        if a.as_slice().iter().any(|v| !v.is_finite()) {
            return Err(DidimpError::NonFiniteValue {
                context: "LuDecomposition::factorize".to_string(),
            });
        }

        let mut lu = a.clone();
        let mut piv: Vec<usize> = (0..n).collect();
        let mut piv_sign: i8 = 1;

        let mut max_entry = 0.0_f64;
        for &v in a.as_slice() {
            let av = v.abs();
            if av > max_entry {
                max_entry = av;
            }
        }
        if max_entry == 0.0 {
            return Err(DidimpError::SingularMatrix {
                context: "LuDecomposition::factorize",
                detail: "matrix is identically zero".to_string(),
            });
        }
        let sing_tol = (n as f64) * f64::EPSILON * max_entry * 1e-2;

        for k in 0..n {
            // Find largest pivot in column k across rows k..n.
            let mut p_row = k;
            let mut max_piv = lu.data[k * n + k].abs();
            for r in (k + 1)..n {
                let v = lu.data[r * n + k].abs();
                if v > max_piv {
                    max_piv = v;
                    p_row = r;
                }
            }
            if max_piv <= sing_tol {
                return Err(DidimpError::SingularMatrix {
                    context: "LuDecomposition::factorize",
                    detail: format!("near-zero pivot at column {k}: {max_piv:.3e}"),
                });
            }
            if p_row != k {
                for c in 0..n {
                    lu.data.swap(k * n + c, p_row * n + c);
                }
                piv.swap(k, p_row);
                piv_sign = -piv_sign;
            }

            let pivot = lu.data[k * n + k];
            let (top_rows, bot_rows) = lu.data.split_at_mut((k + 1) * n);
            let piv_tail = &top_rows[k * n + k + 1..(k + 1) * n];
            for i_off in 0..(n - (k + 1)) {
                let row_i = &mut bot_rows[i_off * n..(i_off + 1) * n];
                let factor = row_i[k] / pivot;
                row_i[k] = factor;
                axpy4_neg_unrolled(&mut row_i[k + 1..n], factor, piv_tail);
            }
        }

        Ok(Self {
            n,
            lu,
            piv,
            piv_sign,
        })
    }

    /// Creates a pre-allocated `LuDecomposition` buffer of dimension `n` for zero-allocation refactorization.
    pub(crate) fn new_buffer(n: usize) -> Self {
        Self {
            n,
            lu: Matrix::zeros(n, n),
            piv: vec![0; n],
            piv_sign: 1,
        }
    }

    /// Factorizes square matrix `a` into `self` without heap allocations when `self.n == a.nrows()`.
    pub(crate) fn factorize_into(&mut self, a: &Matrix) -> Result<()> {
        let n = a.nrows();
        if n == 0 || a.ncols() != n {
            return Err(DidimpError::DimensionMismatch {
                expected: format!("non-empty square matrix ({n}x{n})"),
                actual: format!("{}x{}", a.nrows(), a.ncols()),
            });
        }
        if a.as_slice().iter().any(|v| !v.is_finite()) {
            return Err(DidimpError::NonFiniteValue {
                context: "LuDecomposition::factorize_into".to_string(),
            });
        }

        if self.n != n || self.lu.data.len() != n * n {
            self.n = n;
            self.lu = a.clone();
            self.piv.resize(n, 0);
        } else {
            self.lu.rows = n;
            self.lu.cols = n;
            self.lu.data.copy_from_slice(&a.data);
        }
        for (i, p) in self.piv.iter_mut().enumerate() {
            *p = i;
        }
        self.piv_sign = 1;

        let mut max_entry = 0.0_f64;
        for &v in a.as_slice() {
            let av = v.abs();
            if av > max_entry {
                max_entry = av;
            }
        }
        if max_entry == 0.0 {
            return Err(DidimpError::SingularMatrix {
                context: "LuDecomposition::factorize_into",
                detail: "matrix is identically zero".to_string(),
            });
        }
        let sing_tol = (n as f64) * f64::EPSILON * max_entry * 1e-2;

        for k in 0..n {
            let mut p_row = k;
            let mut max_piv = self.lu.data[k * n + k].abs();
            for r in (k + 1)..n {
                let v = self.lu.data[r * n + k].abs();
                if v > max_piv {
                    max_piv = v;
                    p_row = r;
                }
            }
            if max_piv <= sing_tol {
                return Err(DidimpError::SingularMatrix {
                    context: "LuDecomposition::factorize_into",
                    detail: format!("near-zero pivot at column {k}: {max_piv:.3e}"),
                });
            }
            if p_row != k {
                for c in 0..n {
                    self.lu.data.swap(k * n + c, p_row * n + c);
                }
                self.piv.swap(k, p_row);
                self.piv_sign = -self.piv_sign;
            }

            let pivot = self.lu.data[k * n + k];
            let (top_rows, bot_rows) = self.lu.data.split_at_mut((k + 1) * n);
            let piv_tail = &top_rows[k * n + k + 1..(k + 1) * n];
            for i_off in 0..(n - (k + 1)) {
                let row_i = &mut bot_rows[i_off * n..(i_off + 1) * n];
                let factor = row_i[k] / pivot;
                row_i[k] = factor;
                axpy4_neg_unrolled(&mut row_i[k + 1..n], factor, piv_tail);
            }
        }
        Ok(())
    }

    /// Solves $A x = b$ into pre-allocated `x` (zero allocation).
    pub(crate) fn solve_into(&self, b: &[f64], x: &mut [f64]) -> Result<()> {
        let n = self.n;
        if b.len() != n || x.len() != n {
            return Err(DidimpError::DimensionMismatch {
                expected: format!("rhs and output length == {n}"),
                actual: format!("b={}, x={}", b.len(), x.len()),
            });
        }
        for i in 0..n {
            x[i] = b[self.piv[i]];
        }
        for i in 1..n {
            let row_off = i * n;
            x[i] -= dot4_unrolled(&self.lu.data[row_off..row_off + i], &x[..i]);
        }
        for i in (0..n).rev() {
            let row_off = i * n;
            let sum =
                x[i] - dot4_unrolled(&self.lu.data[row_off + i + 1..row_off + n], &x[i + 1..n]);
            let diag = self.lu.data[row_off + i];
            if diag == 0.0 || !diag.is_finite() {
                return Err(DidimpError::SingularMatrix {
                    context: "LuDecomposition::solve_into",
                    detail: format!("zero diagonal at U[{i}, {i}]"),
                });
            }
            x[i] = sum / diag;
        }
        Ok(())
    }

    /// Solves $A^\top y = c$ into pre-allocated `y` using scratch `z` (zero allocation).
    ///
    /// Uses row-oriented `axpy4_neg_unrolled` sweeps so `lu.data` is traversed contiguously.
    pub(crate) fn solve_transpose_into(
        &self,
        c: &[f64],
        y: &mut [f64],
        z: &mut [f64],
    ) -> Result<()> {
        let n = self.n;
        if c.len() != n || y.len() != n || z.len() != n {
            return Err(DidimpError::DimensionMismatch {
                expected: format!("c, y, z length == {n}"),
                actual: format!("c={}, y={}, z={}", c.len(), y.len(), z.len()),
            });
        }
        z.copy_from_slice(c);
        // Forward substitution for U^T w = c in contiguous row order.
        for i in 0..n {
            let row_off = i * n;
            let diag = self.lu.data[row_off + i];
            if diag == 0.0 || !diag.is_finite() {
                return Err(DidimpError::SingularMatrix {
                    context: "LuDecomposition::solve_transpose_into",
                    detail: format!("zero diagonal at U[{i}, {i}]"),
                });
            }
            let wi = z[i] / diag;
            z[i] = wi;
            if i + 1 < n {
                axpy4_neg_unrolled(
                    &mut z[i + 1..n],
                    wi,
                    &self.lu.data[row_off + i + 1..row_off + n],
                );
            }
        }
        // Backward substitution for L^T v = w in contiguous row order (L has unit diagonal).
        for i in (0..n).rev() {
            if i > 0 {
                let row_off = i * n;
                let vi = z[i];
                axpy4_neg_unrolled(&mut z[..i], vi, &self.lu.data[row_off..row_off + i]);
            }
        }
        for i in 0..n {
            y[self.piv[i]] = z[i];
        }
        Ok(())
    }

    /// Solves $A x = b$ with iterative refinement into `x` using reusable `LuWorkspace` (zero allocation).
    pub(crate) fn solve_refined_into(
        &self,
        a: &Matrix,
        b: &[f64],
        x: &mut [f64],
        ws: &mut LuWorkspace,
    ) -> Result<()> {
        ws.ensure_size(self.n);
        self.solve_into(b, x)?;
        if a.nrows() != self.n || a.ncols() != self.n {
            return Ok(());
        }
        let mut best_res = f64::INFINITY;
        for _ in 0..2 {
            let mut max_r = 0.0_f64;
            for i in 0..self.n {
                let row = &a.data[i * self.n..(i + 1) * self.n];
                let diff = b[i] - compensated_dot(row, x);
                ws.r[i] = diff;
                if diff.abs() > max_r {
                    max_r = diff.abs();
                }
            }
            if max_r == 0.0 || max_r >= best_res {
                break;
            }
            self.solve_into(&ws.r, &mut ws.dx)?;
            for i in 0..self.n {
                ws.cand[i] = x[i] + ws.dx[i];
            }
            let mut cand_max_r = 0.0_f64;
            for (i, &bi) in b.iter().enumerate() {
                let row = &a.data[i * self.n..(i + 1) * self.n];
                let diff = (bi - compensated_dot(row, &ws.cand)).abs();
                if !diff.is_finite() {
                    cand_max_r = f64::INFINITY;
                    break;
                }
                if diff > cand_max_r {
                    cand_max_r = diff;
                }
            }
            if cand_max_r.is_finite() && cand_max_r < max_r {
                x.copy_from_slice(&ws.cand);
                best_res = cand_max_r;
            } else {
                break;
            }
        }
        Ok(())
    }

    /// Solves $A^\top y = c$ with iterative refinement into `y` using reusable `LuWorkspace` (zero allocation).
    pub(crate) fn solve_transpose_refined_into(
        &self,
        a: &Matrix,
        c: &[f64],
        y: &mut [f64],
        ws: &mut LuWorkspace,
    ) -> Result<()> {
        ws.ensure_size(self.n);
        self.solve_transpose_into(c, y, &mut ws.z)?;
        if a.nrows() != self.n || a.ncols() != self.n {
            return Ok(());
        }
        let mut best_res = f64::INFINITY;
        for _ in 0..2 {
            let mut max_r = 0.0_f64;
            for j in 0..self.n {
                let mut sum = 0.0_f64;
                let mut comp = 0.0_f64;
                for i in 0..self.n {
                    let prod = a.data[i * self.n + j] * y[i];
                    let t = sum + prod;
                    if sum.abs() >= prod.abs() {
                        comp += (sum - t) + prod;
                    } else {
                        comp += (prod - t) + sum;
                    }
                    sum = t;
                }
                let diff = c[j] - (sum + comp);
                ws.r[j] = diff;
                if diff.abs() > max_r {
                    max_r = diff.abs();
                }
            }
            if max_r == 0.0 || max_r >= best_res {
                break;
            }
            self.solve_transpose_into(&ws.r, &mut ws.dx, &mut ws.z)?;
            for j in 0..self.n {
                ws.cand[j] = y[j] + ws.dx[j];
            }
            let mut cand_max_r = 0.0_f64;
            for (j, &cj) in c.iter().enumerate() {
                let mut sum = 0.0_f64;
                let mut comp = 0.0_f64;
                for (i, &cyi) in ws.cand.iter().enumerate() {
                    let prod = a.data[i * self.n + j] * cyi;
                    let t = sum + prod;
                    if sum.abs() >= prod.abs() {
                        comp += (sum - t) + prod;
                    } else {
                        comp += (prod - t) + sum;
                    }
                    sum = t;
                }
                let diff = (cj - (sum + comp)).abs();
                if !diff.is_finite() {
                    cand_max_r = f64::INFINITY;
                    break;
                }
                if diff > cand_max_r {
                    cand_max_r = diff;
                }
            }
            if cand_max_r.is_finite() && cand_max_r < max_r {
                y.copy_from_slice(&ws.cand);
                best_res = cand_max_r;
            } else {
                break;
            }
        }
        Ok(())
    }

    /// Solves $A x = b$ for $x$.
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        let n = self.n;
        if b.len() != n {
            return Err(DidimpError::DimensionMismatch {
                expected: format!("rhs length == {n}"),
                actual: format!("length {}", b.len()),
            });
        }
        let mut x = vec![0.0_f64; n];
        for i in 0..n {
            x[i] = b[self.piv[i]];
        }
        // Forward substitution: L y = P b.
        for i in 1..n {
            let mut sum = x[i];
            let row_off = i * n;
            for j in 0..i {
                sum -= self.lu.data[row_off + j] * x[j];
            }
            x[i] = sum;
        }
        // Backward substitution: U x = y.
        for i in (0..n).rev() {
            let mut sum = x[i];
            let row_off = i * n;
            for j in (i + 1)..n {
                sum -= self.lu.data[row_off + j] * x[j];
            }
            let diag = self.lu.data[row_off + i];
            if diag == 0.0 || !diag.is_finite() {
                return Err(DidimpError::SingularMatrix {
                    context: "LuDecomposition::solve",
                    detail: format!("zero diagonal at U[{i}, {i}]"),
                });
            }
            x[i] = sum / diag;
        }
        Ok(x)
    }

    /// Solves the transposed system $A^\top y = c$ for $y$ (used for Simplex dual prices).
    pub fn solve_transpose(&self, c: &[f64]) -> Result<Vec<f64>> {
        let n = self.n;
        if c.len() != n {
            return Err(DidimpError::DimensionMismatch {
                expected: format!("rhs length == {n}"),
                actual: format!("length {}", c.len()),
            });
        }
        // Solve U^T z = c (forward substitution since U^T is lower triangular).
        let mut z = c.to_vec();
        for i in 0..n {
            let mut sum = z[i];
            for j in 0..i {
                sum -= self.lu.data[j * n + i] * z[j];
            }
            let diag = self.lu.data[i * n + i];
            if diag == 0.0 || !diag.is_finite() {
                return Err(DidimpError::SingularMatrix {
                    context: "LuDecomposition::solve_transpose",
                    detail: format!("zero diagonal at U[{i}, {i}]"),
                });
            }
            z[i] = sum / diag;
        }
        // Solve L^T w = z (backward substitution since L^T is unit upper triangular).
        for i in (0..n).rev() {
            let mut sum = z[i];
            for j in (i + 1)..n {
                sum -= self.lu.data[j * n + i] * z[j];
            }
            z[i] = sum;
        }
        // Unpermute: y = P^T w => y[piv[i]] = w[i].
        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            y[self.piv[i]] = z[i];
        }
        Ok(y)
    }

    /// Solves $A x = b$ with up to two steps of compensated-residual iterative refinement.
    pub fn solve_refined(&self, a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
        let mut x = self.solve(b)?;
        if a.nrows() != self.n || a.ncols() != self.n {
            return Ok(x);
        }
        let mut best_res = f64::INFINITY;
        for _ in 0..2 {
            let mut r = vec![0.0_f64; self.n];
            let mut max_r = 0.0_f64;
            for (i, ri) in r.iter_mut().enumerate() {
                let row = &a.data[i * self.n..(i + 1) * self.n];
                let ax_i = compensated_dot(row, &x);
                let diff = b[i] - ax_i;
                *ri = diff;
                if diff.abs() > max_r {
                    max_r = diff.abs();
                }
            }
            if max_r == 0.0 || max_r >= best_res {
                break;
            }
            let dx = self.solve(&r)?;
            let cand: Vec<f64> = x
                .iter()
                .zip(dx.iter())
                .map(|(&xi, &dxi)| xi + dxi)
                .collect();
            let mut cand_max_r = 0.0_f64;
            for (i, &bi) in b.iter().enumerate() {
                let row = &a.data[i * self.n..(i + 1) * self.n];
                let diff = (bi - compensated_dot(row, &cand)).abs();
                if !diff.is_finite() {
                    cand_max_r = f64::INFINITY;
                    break;
                }
                if diff > cand_max_r {
                    cand_max_r = diff;
                }
            }
            if cand_max_r.is_finite() && cand_max_r < max_r {
                x = cand;
                best_res = cand_max_r;
            } else {
                break;
            }
        }
        Ok(x)
    }

    /// Solves $A^\top y = c$ with up to two steps of compensated-residual iterative refinement.
    pub fn solve_transpose_refined(&self, a: &Matrix, c: &[f64]) -> Result<Vec<f64>> {
        let mut y = self.solve_transpose(c)?;
        if a.nrows() != self.n || a.ncols() != self.n {
            return Ok(y);
        }
        let mut best_res = f64::INFINITY;
        for _ in 0..2 {
            let mut r = vec![0.0_f64; self.n];
            let mut max_r = 0.0_f64;
            for j in 0..self.n {
                let mut sum = 0.0_f64;
                let mut comp = 0.0_f64;
                for i in 0..self.n {
                    let prod = a.data[i * self.n + j] * y[i];
                    let t = sum + prod;
                    if sum.abs() >= prod.abs() {
                        comp += (sum - t) + prod;
                    } else {
                        comp += (prod - t) + sum;
                    }
                    sum = t;
                }
                let diff = c[j] - (sum + comp);
                r[j] = diff;
                if diff.abs() > max_r {
                    max_r = diff.abs();
                }
            }
            if max_r == 0.0 || max_r >= best_res {
                break;
            }
            let dy = self.solve_transpose(&r)?;
            let cand: Vec<f64> = y
                .iter()
                .zip(dy.iter())
                .map(|(&yi, &dyi)| yi + dyi)
                .collect();
            let mut cand_max_r = 0.0_f64;
            for (j, &cj) in c.iter().enumerate() {
                let mut sum = 0.0_f64;
                let mut comp = 0.0_f64;
                for (i, &cyi) in cand.iter().enumerate() {
                    let prod = a.data[i * self.n + j] * cyi;
                    let t = sum + prod;
                    if sum.abs() >= prod.abs() {
                        comp += (sum - t) + prod;
                    } else {
                        comp += (prod - t) + sum;
                    }
                    sum = t;
                }
                let diff = (cj - (sum + comp)).abs();
                if !diff.is_finite() {
                    cand_max_r = f64::INFINITY;
                    break;
                }
                if diff > cand_max_r {
                    cand_max_r = diff;
                }
            }
            if cand_max_r.is_finite() && cand_max_r < max_r {
                y = cand;
                best_res = cand_max_r;
            } else {
                break;
            }
        }
        Ok(y)
    }
}

/// Reusable scratch buffers for zero-allocation LU solves and iterative refinement.
#[derive(Debug, Clone, Default)]
pub(crate) struct LuWorkspace {
    r: Vec<f64>,
    dx: Vec<f64>,
    cand: Vec<f64>,
    z: Vec<f64>,
}

impl LuWorkspace {
    pub(crate) fn with_capacity(n: usize) -> Self {
        Self {
            r: vec![0.0; n],
            dx: vec![0.0; n],
            cand: vec![0.0; n],
            z: vec![0.0; n],
        }
    }

    #[inline]
    fn ensure_size(&mut self, n: usize) {
        if self.r.len() != n {
            self.r.resize(n, 0.0);
            self.dx.resize(n, 0.0);
            self.cand.resize(n, 0.0);
            self.z.resize(n, 0.0);
        }
    }
}

/// Lower-triangular Cholesky decomposition $A = L L^\top$ for symmetric positive-definite matrices.
#[derive(Debug, Clone)]
pub struct CholeskyDecomposition {
    /// Matrix dimension $n$.
    pub n: usize,
    /// Lower-triangular factor $L$.
    pub lower: Matrix,
}

impl CholeskyDecomposition {
    /// Computes the Cholesky factorization of symmetric positive-definite matrix `a`.
    pub fn factorize(a: &Matrix) -> Result<Self> {
        let n = a.nrows();
        if n == 0 || a.ncols() != n {
            return Err(DidimpError::DimensionMismatch {
                expected: format!("non-empty square matrix ({n}x{n})"),
                actual: format!("{}x{}", a.nrows(), a.ncols()),
            });
        }
        if a.as_slice().iter().any(|v| !v.is_finite()) {
            return Err(DidimpError::NonFiniteValue {
                context: "CholeskyDecomposition::factorize".to_string(),
            });
        }

        let mut max_abs = 0.0_f64;
        for &v in a.as_slice() {
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
        }
        let sym_tol = if max_abs > 0.0 { 1e-8 * max_abs } else { 0.0 };
        for i in 0..n {
            for j in (i + 1)..n {
                let diff = (a.data[i * n + j] - a.data[j * n + i]).abs();
                if diff > sym_tol {
                    return Err(DidimpError::NotPositiveDefinite {
                        context: "CholeskyDecomposition::factorize",
                        detail: format!("asymmetry at ({i}, {j}): diff={diff:.3e}"),
                    });
                }
            }
        }

        let mut lower = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let row_i = &lower.data[i * n..i * n + j];
                let row_j = &lower.data[j * n..j * n + j];
                let dot = compensated_dot(row_i, row_j);
                let sym_entry = 0.5 * (a.data[i * n + j] + a.data[j * n + i]);
                if i == j {
                    let diag = sym_entry - dot;
                    if !diag.is_finite() || diag <= 0.0 {
                        return Err(DidimpError::NotPositiveDefinite {
                            context: "CholeskyDecomposition::factorize",
                            detail: format!("non-positive pivot at ({i}, {i}): {diag:.3e}"),
                        });
                    }
                    lower.data[i * n + i] = diag.sqrt();
                } else {
                    let l_jj = lower.data[j * n + j];
                    lower.data[i * n + j] = (sym_entry - dot) / l_jj;
                }
            }
        }

        Ok(Self { n, lower })
    }

    /// Solves $A x = b$ via forward and backward triangular substitution.
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        let n = self.n;
        if b.len() != n {
            return Err(DidimpError::DimensionMismatch {
                expected: format!("rhs length == {n}"),
                actual: format!("length {}", b.len()),
            });
        }
        // Forward substitution: L y = b.
        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            let dot = compensated_dot(&self.lower.data[i * n..i * n + i], &y[..i]);
            y[i] = (b[i] - dot) / self.lower.data[i * n + i];
        }
        // Backward substitution: L^T x = y.
        let mut x = y;
        for i in (0..n).rev() {
            let mut sum = 0.0_f64;
            let mut comp = 0.0_f64;
            for k in (i + 1)..n {
                let prod = self.lower.data[k * n + i] * x[k];
                let t = sum + prod;
                if sum.abs() >= prod.abs() {
                    comp += (sum - t) + prod;
                } else {
                    comp += (prod - t) + sum;
                }
                sum = t;
            }
            x[i] = (x[i] - (sum + comp)) / self.lower.data[i * n + i];
        }
        Ok(x)
    }

    /// Solves $A x = b$ into pre-allocated `x` using scratch `y` (zero allocation).
    pub(crate) fn solve_into(&self, b: &[f64], x: &mut [f64], y: &mut [f64]) -> Result<()> {
        let n = self.n;
        if b.len() != n || x.len() != n || y.len() != n {
            return Err(DidimpError::DimensionMismatch {
                expected: format!("b, x, y length == {n}"),
                actual: format!("b={}, x={}, y={}", b.len(), x.len(), y.len()),
            });
        }
        // Forward substitution: L y = b.
        for i in 0..n {
            let row_off = i * n;
            let dot = dot4_unrolled(&self.lower.data[row_off..row_off + i], &y[..i]);
            y[i] = (b[i] - dot) / self.lower.data[row_off + i];
        }
        // Row-oriented backward substitution: L^T x = y (contiguous access).
        x.copy_from_slice(y);
        for i in (0..n).rev() {
            let row_off = i * n;
            let xi = x[i] / self.lower.data[row_off + i];
            x[i] = xi;
            if i > 0 {
                axpy4_neg_unrolled(&mut x[..i], xi, &self.lower.data[row_off..row_off + i]);
            }
        }
        Ok(())
    }

    /// Computes $A^{-1} = L^{-\top} L^{-1}$ from $L$ using contiguous row-oriented inversion.
    pub fn inverse(&self) -> Result<Matrix> {
        let n = self.n;
        // Build L^{-1} row by row using contiguous axpy4 updates (no strided reads).
        let mut l_inv_t = Matrix::zeros(n, n); // stores (L^{-1})^T so column j of L^{-1} is contiguous row j.
        for j in 0..n {
            let row_j = &mut l_inv_t.data[j * n..(j + 1) * n];
            row_j[j] = 1.0 / self.lower.data[j * n + j];
            for i in (j + 1)..n {
                let l_row = &self.lower.data[i * n + j..i * n + i];
                let dot = dot4_unrolled(l_row, &row_j[j..i]);
                row_j[i] = -dot / self.lower.data[i * n + i];
            }
        }
        // Form symmetric A^{-1} = (L^{-1})^T * L^{-1} using contiguous row dot products.
        let mut inv = Matrix::zeros(n, n);
        for i in 0..n {
            for j in i..n {
                let row_i = &l_inv_t.data[i * n + j..i * n + n];
                let row_j = &l_inv_t.data[j * n + j..j * n + n];
                let val = dot4_unrolled(row_i, row_j);
                inv.data[i * n + j] = val;
                inv.data[j * n + i] = val;
            }
        }
        Ok(inv)
    }
}

/// Cyclic Jacobi eigensolver for a real symmetric matrix $A = V \operatorname{diag}(\lambda) V^\top$.
///
/// Returns `(eigenvalues, eigenvectors)` sorted in ascending order of eigenvalues,
/// where column `j` of `eigenvectors` corresponds to `eigenvalues[j]`.
pub fn jacobi_eigen_symmetric(a: &Matrix) -> Result<(Vec<f64>, Matrix)> {
    let n = a.nrows();
    if n == 0 || a.ncols() != n {
        return Err(DidimpError::DimensionMismatch {
            expected: format!("non-empty square matrix ({n}x{n})"),
            actual: format!("{}x{}", a.nrows(), a.ncols()),
        });
    }
    if a.as_slice().iter().any(|v| !v.is_finite()) {
        return Err(DidimpError::NonFiniteValue {
            context: "jacobi_eigen_symmetric".to_string(),
        });
    }

    let mut mat = Matrix::zeros(n, n);
    let mut scale = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            let v = 0.5 * (a.data[i * n + j] + a.data[j * n + i]);
            mat.data[i * n + j] = v;
            if v.abs() > scale {
                scale = v.abs();
            }
        }
    }
    let mut vecs = Matrix::identity(n);
    if n == 1 || scale == 0.0 {
        let vals = (0..n).map(|i| mat.data[i * n + i]).collect();
        return Ok((vals, vecs));
    }

    let tol = 1e-14 * scale;
    let max_sweeps = 100usize;
    let mut converged = false;
    let mut last_max_off = 0.0_f64;

    for _sweep in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = mat.data[p * n + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq <= tol {
                    continue;
                }
                let app = mat.data[p * n + p];
                let aqq = mat.data[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let hyp = tau.hypot(1.0);
                let t = if tau >= 0.0 {
                    1.0 / (tau + hyp)
                } else {
                    -1.0 / (-tau + hyp)
                };
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;

                mat.data[p * n + p] = app - t * apq;
                mat.data[q * n + q] = aqq + t * apq;
                mat.data[p * n + q] = 0.0;
                mat.data[q * n + p] = 0.0;

                for r in 0..n {
                    if r != p && r != q {
                        let arp = mat.data[r * n + p];
                        let arq = mat.data[r * n + q];
                        let new_rp = c * arp - s * arq;
                        let new_rq = s * arp + c * arq;
                        mat.data[r * n + p] = new_rp;
                        mat.data[p * n + r] = new_rp;
                        mat.data[r * n + q] = new_rq;
                        mat.data[q * n + r] = new_rq;
                    }
                }
                for r in 0..n {
                    let vrp = vecs.data[r * n + p];
                    let vrq = vecs.data[r * n + q];
                    vecs.data[r * n + p] = c * vrp - s * vrq;
                    vecs.data[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
        last_max_off = max_off;
        if max_off <= tol {
            converged = true;
            break;
        }
    }

    if !converged {
        return Err(DidimpError::ConvergenceFailure {
            algorithm: "jacobi_eigen_symmetric",
            iterations: max_sweeps,
            residual: last_max_off,
        });
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| mat.data[i * n + i].total_cmp(&mat.data[j * n + j]));

    let mut sorted_vals = Vec::with_capacity(n);
    let mut sorted_vecs = Matrix::zeros(n, n);
    for (new_c, &old_c) in order.iter().enumerate() {
        sorted_vals.push(mat.data[old_c * n + old_c]);
        for r in 0..n {
            sorted_vecs.data[r * n + new_c] = vecs.data[r * n + old_c];
        }
    }

    Ok((sorted_vals, sorted_vecs))
}

#[derive(Debug, Clone)]
enum SchurSolver {
    BalancedUnweighted,
    TrivialMinor,
    DirectCholesky { chol: CholeskyDecomposition },
    JacobiPcg { inv_diag: Vec<f64> },
}

#[derive(Debug, Clone)]
struct SchurInternal {
    swap_axes: bool,
    n_major: usize,
    n_minor: usize,
    w_major: Vec<f64>,
    w_minor: Vec<f64>,
    /// CSR offsets per major vertex into `obs_by_major`.
    major_offsets: Vec<usize>,
    /// Observation indices grouped by major vertex.
    obs_by_major: Vec<usize>,
    /// Map from reduced index `0..n_red` back to minor index.
    red_to_minor: Vec<usize>,
    solver: SchurSolver,
}

/// Reusable per-thread workspace for zero-allocation two-way fixed-effects projection.
#[derive(Debug, Clone)]
pub(crate) struct ProjectorWorkspace {
    u_sum: Vec<f64>,
    u_comp: Vec<f64>,
    t_sum: Vec<f64>,
    t_comp: Vec<f64>,
    b_major: Vec<f64>,
    b_major_comp: Vec<f64>,
    b_minor: Vec<f64>,
    b_minor_comp: Vec<f64>,
    rhs_minor: Vec<f64>,
    rhs_red: Vec<f64>,
    lambda_red: Vec<f64>,
    lambda_full: Vec<f64>,
    alpha: Vec<f64>,
    chol_y: Vec<f64>,
    pcg_r: Vec<f64>,
    pcg_z: Vec<f64>,
    pcg_p: Vec<f64>,
    pcg_ap: Vec<f64>,
    pcg_x_full: Vec<f64>,
    pcg_bx_major: Vec<f64>,
    pcg_y_minor: Vec<f64>,
}

impl ProjectorWorkspace {
    fn new(proj: &TwoWayFeProjector) -> Self {
        let int = &proj.internal;
        let n_red = int.red_to_minor.len();
        Self {
            u_sum: vec![0.0; proj.n_units],
            u_comp: vec![0.0; proj.n_units],
            t_sum: vec![0.0; proj.n_periods],
            t_comp: vec![0.0; proj.n_periods],
            b_major: vec![0.0; int.n_major],
            b_major_comp: vec![0.0; int.n_major],
            b_minor: vec![0.0; int.n_minor],
            b_minor_comp: vec![0.0; int.n_minor],
            rhs_minor: vec![0.0; int.n_minor],
            rhs_red: vec![0.0; n_red],
            lambda_red: vec![0.0; n_red],
            lambda_full: vec![0.0; int.n_minor],
            alpha: vec![0.0; int.n_major],
            chol_y: vec![0.0; n_red],
            pcg_r: vec![0.0; n_red],
            pcg_z: vec![0.0; n_red],
            pcg_p: vec![0.0; n_red],
            pcg_ap: vec![0.0; n_red],
            pcg_x_full: vec![0.0; int.n_minor],
            pcg_bx_major: vec![0.0; int.n_major],
            pcg_y_minor: vec![0.0; int.n_minor],
        }
    }
}

/// Exact two-way fixed-effects projection operator $M_{\text{FE}}$ using a balanced fast path,
/// direct Schur-complement Cholesky ($\min(N, T) \le 512$), or Jacobi-preconditioned CG.
#[derive(Debug, Clone)]
pub struct TwoWayFeProjector {
    /// Number of units $N$.
    pub n_units: usize,
    /// Number of periods $T$.
    pub n_periods: usize,
    /// Number of observations $M$.
    pub n_obs: usize,
    /// Number of connected components $C_{\text{comp}}$ of the bipartite unit-time graph.
    pub n_components: usize,
    /// Exact absorbed fixed-effects rank $N + T - C_{\text{comp}}$ (over active vertices).
    pub absorbed_dof: usize,
    /// Whether the panel is balanced and unweighted (enabling single-pass double-demeaning).
    pub is_balanced_unweighted: bool,
    /// Dense unit index per observation (length $M$).
    pub unit_idx: Vec<usize>,
    /// Dense period index per observation (length $M$).
    pub time_idx: Vec<usize>,
    /// Positive observation weights (length $M$).
    pub weights: Vec<f64>,
    internal: SchurInternal,
}

impl TwoWayFeProjector {
    /// Builds a reusable two-way fixed-effects projector for a panel incidence structure.
    pub fn new(
        n_units: usize,
        n_periods: usize,
        unit_idx: Vec<usize>,
        time_idx: Vec<usize>,
        weights: Vec<f64>,
    ) -> Result<Self> {
        let n_obs = unit_idx.len();
        if n_obs == 0 || n_units == 0 || n_periods == 0 {
            return Err(DidimpError::EmptyInput {
                context: "TwoWayFeProjector::new",
            });
        }
        if time_idx.len() != n_obs || weights.len() != n_obs {
            return Err(DidimpError::DimensionMismatch {
                expected: format!("unit_idx, time_idx, weights all length {n_obs}"),
                actual: format!(
                    "unit={}, time={}, weights={}",
                    unit_idx.len(),
                    time_idx.len(),
                    weights.len()
                ),
            });
        }
        for (row, &w) in weights.iter().enumerate() {
            if !w.is_finite() || w <= 0.0 {
                return Err(DidimpError::InvalidWeight { row, value: w });
            }
        }
        for row in 0..n_obs {
            if unit_idx[row] >= n_units || time_idx[row] >= n_periods {
                return Err(DidimpError::DimensionMismatch {
                    expected: format!("unit < {n_units} and time < {n_periods}"),
                    actual: format!("({}, {}) at row {row}", unit_idx[row], time_idx[row]),
                });
            }
        }

        // Build bipartite adjacency lists to compute connected components.
        let mut adj_u: Vec<Vec<usize>> = vec![Vec::new(); n_units];
        let mut adj_t: Vec<Vec<usize>> = vec![Vec::new(); n_periods];
        for row in 0..n_obs {
            let u = unit_idx[row];
            let t = time_idx[row];
            adj_u[u].push(t);
            adj_t[t].push(u);
        }

        let active_units = adj_u.iter().filter(|v| !v.is_empty()).count();
        let active_periods = adj_t.iter().filter(|v| !v.is_empty()).count();

        let swap_axes = n_units < n_periods;
        let n_major = if swap_axes { n_periods } else { n_units };
        let n_minor = if swap_axes { n_units } else { n_periods };

        let mut visited_u = vec![false; n_units];
        let mut visited_t = vec![false; n_periods];
        let mut n_components = 0usize;
        let mut anchor_minor: Vec<usize> = Vec::new();
        let mut queue: VecDeque<(bool, usize)> = VecDeque::new();

        for start_t in 0..n_periods {
            if visited_t[start_t] || adj_t[start_t].is_empty() {
                continue;
            }
            n_components += 1;
            visited_t[start_t] = true;
            queue.push_back((false, start_t));
            let mut min_minor_in_comp: Option<usize> = None;

            while let Some((is_u, idx)) = queue.pop_front() {
                if is_u {
                    if swap_axes {
                        min_minor_in_comp = Some(match min_minor_in_comp {
                            Some(cur) => cur.min(idx),
                            None => idx,
                        });
                    }
                    for &t in &adj_u[idx] {
                        if !visited_t[t] {
                            visited_t[t] = true;
                            queue.push_back((false, t));
                        }
                    }
                } else {
                    if !swap_axes {
                        min_minor_in_comp = Some(match min_minor_in_comp {
                            Some(cur) => cur.min(idx),
                            None => idx,
                        });
                    }
                    for &u in &adj_t[idx] {
                        if !visited_u[u] {
                            visited_u[u] = true;
                            queue.push_back((true, u));
                        }
                    }
                }
            }
            if let Some(a) = min_minor_in_comp {
                anchor_minor.push(a);
            }
        }

        let absorbed_dof = active_units + active_periods - n_components;

        let w0 = weights[0];
        let is_unweighted = weights.iter().all(|&w| (w - w0).abs() == 0.0);
        // Verify genuine 1-to-1 balance (every unit has exactly n_periods distinct period observations)
        // so duplicate (unit, time) keys passed directly to TwoWayFeProjector never trigger the fast path.
        let mut is_balanced = n_obs == n_units.saturating_mul(n_periods)
            && active_units == n_units
            && active_periods == n_periods
            && n_components == 1
            && adj_u.iter().all(|ts| ts.len() == n_periods)
            && adj_t.iter().all(|us| us.len() == n_units);
        if is_balanced {
            let mut seen_t = vec![usize::MAX; n_periods];
            for (u, ts) in adj_u.iter().enumerate() {
                for &t in ts {
                    if seen_t[t] == u {
                        is_balanced = false;
                        break;
                    }
                    seen_t[t] = u;
                }
                if !is_balanced {
                    break;
                }
            }
        }
        let is_balanced_unweighted = is_balanced && is_unweighted;

        // Build major/minor weight sums and CSR grouping by major axis.
        let mut w_major = vec![0.0_f64; n_major];
        let mut w_minor = vec![0.0_f64; n_minor];
        let mut major_counts = vec![0usize; n_major];
        for row in 0..n_obs {
            let maj = if swap_axes {
                time_idx[row]
            } else {
                unit_idx[row]
            };
            let min = if swap_axes {
                unit_idx[row]
            } else {
                time_idx[row]
            };
            w_major[maj] += weights[row];
            w_minor[min] += weights[row];
            major_counts[maj] += 1;
        }

        let mut major_offsets = vec![0usize; n_major + 1];
        for i in 0..n_major {
            major_offsets[i + 1] = major_offsets[i] + major_counts[i];
        }
        let mut obs_by_major = vec![0usize; n_obs];
        let mut cursor = major_offsets[..n_major].to_vec();
        for row in 0..n_obs {
            let maj = if swap_axes {
                time_idx[row]
            } else {
                unit_idx[row]
            };
            obs_by_major[cursor[maj]] = row;
            cursor[maj] += 1;
        }

        let mut is_anchor = vec![false; n_minor];
        for a in anchor_minor {
            is_anchor[a] = true;
        }
        let mut minor_to_red = vec![None; n_minor];
        let mut red_to_minor = Vec::new();
        for m in 0..n_minor {
            if w_minor[m] > 0.0 && !is_anchor[m] {
                minor_to_red[m] = Some(red_to_minor.len());
                red_to_minor.push(m);
            }
        }
        let n_red = red_to_minor.len();

        let solver = if is_balanced_unweighted {
            SchurSolver::BalancedUnweighted
        } else if n_red == 0 {
            SchurSolver::TrivialMinor
        } else if n_red <= 512 {
            // Assemble exact SPD reduced Schur complement S_red = D_minor - B^T D_major^{-1} B.
            let mut s_red = Matrix::zeros(n_red, n_red);
            for (r, &m) in red_to_minor.iter().enumerate() {
                s_red.data[r * n_red + r] = w_minor[m];
            }
            for maj in 0..n_major {
                let wm = w_major[maj];
                if wm == 0.0 {
                    continue;
                }
                let inv_wm = 1.0 / wm;
                let obs_slice = &obs_by_major[major_offsets[maj]..major_offsets[maj + 1]];
                for &obs_a in obs_slice {
                    let min_a = if swap_axes {
                        unit_idx[obs_a]
                    } else {
                        time_idx[obs_a]
                    };
                    let Some(ra) = minor_to_red[min_a] else {
                        continue;
                    };
                    let wa = weights[obs_a];
                    for &obs_b in obs_slice {
                        let min_b = if swap_axes {
                            unit_idx[obs_b]
                        } else {
                            time_idx[obs_b]
                        };
                        let Some(rb) = minor_to_red[min_b] else {
                            continue;
                        };
                        let wb = weights[obs_b];
                        s_red.data[ra * n_red + rb] -= wa * wb * inv_wm;
                    }
                }
            }
            let chol = CholeskyDecomposition::factorize(&s_red)?;
            SchurSolver::DirectCholesky { chol }
        } else {
            // Precompute exact diagonal of S_red for Jacobi PCG.
            let mut diag = vec![0.0_f64; n_red];
            for (r, &m) in red_to_minor.iter().enumerate() {
                diag[r] = w_minor[m];
            }
            for maj in 0..n_major {
                let wm = w_major[maj];
                if wm == 0.0 {
                    continue;
                }
                let inv_wm = 1.0 / wm;
                let obs_slice = &obs_by_major[major_offsets[maj]..major_offsets[maj + 1]];
                for &obs_a in obs_slice {
                    let min_a = if swap_axes {
                        unit_idx[obs_a]
                    } else {
                        time_idx[obs_a]
                    };
                    if let Some(ra) = minor_to_red[min_a] {
                        let wa = weights[obs_a];
                        diag[ra] -= wa * wa * inv_wm;
                    }
                }
            }
            let inv_diag = diag
                .iter()
                .map(|&d| if d > 1e-300 { 1.0 / d } else { 1.0 })
                .collect();
            SchurSolver::JacobiPcg { inv_diag }
        };

        let internal = SchurInternal {
            swap_axes,
            n_major,
            n_minor,
            w_major,
            w_minor,
            major_offsets,
            obs_by_major,
            red_to_minor,
            solver,
        };

        Ok(Self {
            n_units,
            n_periods,
            n_obs,
            n_components,
            absorbed_dof,
            is_balanced_unweighted,
            unit_idx,
            time_idx,
            weights,
            internal,
        })
    }

    fn apply_schur_red_ws(
        &self,
        x_red: &[f64],
        out: &mut [f64],
        x_full: &mut [f64],
        bx_major: &mut [f64],
        y_minor: &mut [f64],
    ) {
        let int = &self.internal;
        x_full.fill(0.0);
        for (r, &m) in int.red_to_minor.iter().enumerate() {
            x_full[m] = x_red[r];
        }
        bx_major.fill(0.0);
        for maj in 0..int.n_major {
            let wm = int.w_major[maj];
            if wm == 0.0 {
                continue;
            }
            let obs_slice = &int.obs_by_major[int.major_offsets[maj]..int.major_offsets[maj + 1]];
            let mut sum = 0.0_f64;
            for &row in obs_slice {
                let min = if int.swap_axes {
                    self.unit_idx[row]
                } else {
                    self.time_idx[row]
                };
                sum += self.weights[row] * x_full[min];
            }
            bx_major[maj] = sum / wm;
        }
        for m in 0..int.n_minor {
            y_minor[m] = int.w_minor[m] * x_full[m];
        }
        for row in 0..self.n_obs {
            let maj = if int.swap_axes {
                self.time_idx[row]
            } else {
                self.unit_idx[row]
            };
            let min = if int.swap_axes {
                self.unit_idx[row]
            } else {
                self.time_idx[row]
            };
            y_minor[min] -= self.weights[row] * bx_major[maj];
        }
        for (r, &m) in int.red_to_minor.iter().enumerate() {
            out[r] = y_minor[m];
        }
    }

    fn solve_pcg_ws(&self, inv_diag: &[f64], ws: &mut ProjectorWorkspace) -> Result<()> {
        let n = ws.rhs_red.len();
        ws.lambda_red.fill(0.0);
        ws.pcg_r.copy_from_slice(&ws.rhs_red);
        let rhs_norm = scaled_l2_norm(&ws.rhs_red);
        if rhs_norm == 0.0 {
            return Ok(());
        }
        for i in 0..n {
            ws.pcg_z[i] = ws.pcg_r[i] * inv_diag[i];
            ws.pcg_p[i] = ws.pcg_z[i];
        }
        let mut rz_old = dot4_unrolled(&ws.pcg_r, &ws.pcg_z);

        let max_iter = (n * 4).max(2000);
        let tol = 1e-13 * rhs_norm;
        let mut last_res = rhs_norm;

        for _iter in 0..max_iter {
            self.apply_schur_red_ws(
                &ws.pcg_p,
                &mut ws.pcg_ap,
                &mut ws.pcg_x_full,
                &mut ws.pcg_bx_major,
                &mut ws.pcg_y_minor,
            );
            let pap = dot4_unrolled(&ws.pcg_p, &ws.pcg_ap);
            if pap <= 0.0 || !pap.is_finite() {
                break;
            }
            let alpha = rz_old / pap;
            axpy4_pos_unrolled(&mut ws.lambda_red, alpha, &ws.pcg_p);
            axpy4_neg_unrolled(&mut ws.pcg_r, alpha, &ws.pcg_ap);
            last_res = scaled_l2_norm(&ws.pcg_r);
            if last_res <= tol {
                return Ok(());
            }
            for i in 0..n {
                ws.pcg_z[i] = ws.pcg_r[i] * inv_diag[i];
            }
            let rz_new = dot4_unrolled(&ws.pcg_r, &ws.pcg_z);
            if rz_old <= 0.0 || !rz_old.is_finite() {
                break;
            }
            let beta = rz_new / rz_old;
            for i in 0..n {
                ws.pcg_p[i] = ws.pcg_z[i] + beta * ws.pcg_p[i];
            }
            rz_old = rz_new;
        }

        if last_res <= 1e-11 * rhs_norm {
            return Ok(());
        }
        Err(DidimpError::ConvergenceFailure {
            algorithm: "TwoWayFeProjector::JacobiPcg",
            iterations: max_iter,
            residual: last_res / rhs_norm,
        })
    }

    fn project_vector_ws(
        &self,
        v: &[f64],
        out: &mut [f64],
        ws: &mut ProjectorWorkspace,
    ) -> Result<()> {
        if v.len() != self.n_obs || out.len() != self.n_obs {
            return Err(DidimpError::DimensionMismatch {
                expected: format!("vector and output length == {}", self.n_obs),
                actual: format!("v={}, out={}", v.len(), out.len()),
            });
        }
        if v.iter().any(|x| !x.is_finite()) {
            return Err(DidimpError::NonFiniteValue {
                context: "TwoWayFeProjector::project_vector".to_string(),
            });
        }

        match &self.internal.solver {
            SchurSolver::BalancedUnweighted => {
                ws.u_sum.fill(0.0);
                ws.u_comp.fill(0.0);
                ws.t_sum.fill(0.0);
                ws.t_comp.fill(0.0);
                let mut g_sum = 0.0_f64;
                let mut g_comp = 0.0_f64;

                for row in 0..self.n_obs {
                    let x = v[row];
                    let u = self.unit_idx[row];
                    let t = self.time_idx[row];

                    let tu = ws.u_sum[u] + x;
                    if ws.u_sum[u].abs() >= x.abs() {
                        ws.u_comp[u] += (ws.u_sum[u] - tu) + x;
                    } else {
                        ws.u_comp[u] += (x - tu) + ws.u_sum[u];
                    }
                    ws.u_sum[u] = tu;

                    let tt = ws.t_sum[t] + x;
                    if ws.t_sum[t].abs() >= x.abs() {
                        ws.t_comp[t] += (ws.t_sum[t] - tt) + x;
                    } else {
                        ws.t_comp[t] += (x - tt) + ws.t_sum[t];
                    }
                    ws.t_sum[t] = tt;

                    let tg = g_sum + x;
                    if g_sum.abs() >= x.abs() {
                        g_comp += (g_sum - tg) + x;
                    } else {
                        g_comp += (x - tg) + g_sum;
                    }
                    g_sum = tg;
                }

                let inv_t = 1.0 / (self.n_periods as f64);
                let inv_u = 1.0 / (self.n_units as f64);
                let grand_mean = (g_sum + g_comp) / (self.n_obs as f64);

                for u in 0..self.n_units {
                    ws.u_sum[u] = (ws.u_sum[u] + ws.u_comp[u]) * inv_t;
                }
                for t in 0..self.n_periods {
                    ws.t_sum[t] = (ws.t_sum[t] + ws.t_comp[t]) * inv_u;
                }
                for row in 0..self.n_obs {
                    out[row] = v[row] - ws.u_sum[self.unit_idx[row]] - ws.t_sum[self.time_idx[row]]
                        + grand_mean;
                }
                Ok(())
            }
            SchurSolver::TrivialMinor
            | SchurSolver::DirectCholesky { .. }
            | SchurSolver::JacobiPcg { .. } => {
                let int = &self.internal;
                ws.b_major.fill(0.0);
                ws.b_major_comp.fill(0.0);
                ws.b_minor.fill(0.0);
                ws.b_minor_comp.fill(0.0);

                for row in 0..self.n_obs {
                    let wx = self.weights[row] * v[row];
                    let maj = if int.swap_axes {
                        self.time_idx[row]
                    } else {
                        self.unit_idx[row]
                    };
                    let min = if int.swap_axes {
                        self.unit_idx[row]
                    } else {
                        self.time_idx[row]
                    };

                    let tm = ws.b_major[maj] + wx;
                    if ws.b_major[maj].abs() >= wx.abs() {
                        ws.b_major_comp[maj] += (ws.b_major[maj] - tm) + wx;
                    } else {
                        ws.b_major_comp[maj] += (wx - tm) + ws.b_major[maj];
                    }
                    ws.b_major[maj] = tm;

                    let tn = ws.b_minor[min] + wx;
                    if ws.b_minor[min].abs() >= wx.abs() {
                        ws.b_minor_comp[min] += (ws.b_minor[min] - tn) + wx;
                    } else {
                        ws.b_minor_comp[min] += (wx - tn) + ws.b_minor[min];
                    }
                    ws.b_minor[min] = tn;
                }
                for i in 0..int.n_major {
                    ws.b_major[i] += ws.b_major_comp[i];
                }
                for m in 0..int.n_minor {
                    ws.b_minor[m] += ws.b_minor_comp[m];
                }

                ws.lambda_full.fill(0.0);
                let n_red = int.red_to_minor.len();
                if n_red > 0 {
                    ws.rhs_minor.copy_from_slice(&ws.b_minor);
                    for row in 0..self.n_obs {
                        let maj = if int.swap_axes {
                            self.time_idx[row]
                        } else {
                            self.unit_idx[row]
                        };
                        let min = if int.swap_axes {
                            self.unit_idx[row]
                        } else {
                            self.time_idx[row]
                        };
                        ws.rhs_minor[min] -=
                            self.weights[row] * (ws.b_major[maj] / int.w_major[maj]);
                    }
                    for (r, &m) in int.red_to_minor.iter().enumerate() {
                        ws.rhs_red[r] = ws.rhs_minor[m];
                    }
                    match &int.solver {
                        SchurSolver::DirectCholesky { chol } => {
                            let n = chol.n;
                            for i in 0..n {
                                let row_off = i * n;
                                let dot = dot4_unrolled(
                                    &chol.lower.data[row_off..row_off + i],
                                    &ws.chol_y[..i],
                                );
                                ws.chol_y[i] = (ws.rhs_red[i] - dot) / chol.lower.data[row_off + i];
                            }
                            ws.lambda_red.copy_from_slice(&ws.chol_y);
                            // Row-oriented contiguous backward substitution for L^T x = y.
                            for i in (0..n).rev() {
                                let row_off = i * n;
                                let xi = ws.lambda_red[i] / chol.lower.data[row_off + i];
                                ws.lambda_red[i] = xi;
                                if i > 0 {
                                    axpy4_neg_unrolled(
                                        &mut ws.lambda_red[..i],
                                        xi,
                                        &chol.lower.data[row_off..row_off + i],
                                    );
                                }
                            }
                        }
                        SchurSolver::JacobiPcg { inv_diag } => {
                            self.solve_pcg_ws(inv_diag, ws)?;
                        }
                        SchurSolver::BalancedUnweighted | SchurSolver::TrivialMinor => {
                            ws.lambda_red.fill(0.0);
                        }
                    }
                    for (r, &m) in int.red_to_minor.iter().enumerate() {
                        ws.lambda_full[m] = ws.lambda_red[r];
                    }
                }

                ws.alpha.fill(0.0);
                for maj in 0..int.n_major {
                    let wm = int.w_major[maj];
                    if wm == 0.0 {
                        continue;
                    }
                    let obs_slice =
                        &int.obs_by_major[int.major_offsets[maj]..int.major_offsets[maj + 1]];
                    let mut lam_sum = 0.0_f64;
                    let mut lam_comp = 0.0_f64;
                    for &row in obs_slice {
                        let min = if int.swap_axes {
                            self.unit_idx[row]
                        } else {
                            self.time_idx[row]
                        };
                        let term = self.weights[row] * ws.lambda_full[min];
                        let t = lam_sum + term;
                        if lam_sum.abs() >= term.abs() {
                            lam_comp += (lam_sum - t) + term;
                        } else {
                            lam_comp += (term - t) + lam_sum;
                        }
                        lam_sum = t;
                    }
                    ws.alpha[maj] = (ws.b_major[maj] - (lam_sum + lam_comp)) / wm;
                }

                for row in 0..self.n_obs {
                    let maj = if int.swap_axes {
                        self.time_idx[row]
                    } else {
                        self.unit_idx[row]
                    };
                    let min = if int.swap_axes {
                        self.unit_idx[row]
                    } else {
                        self.time_idx[row]
                    };
                    out[row] = v[row] - ws.alpha[maj] - ws.lambda_full[min];
                }
                Ok(())
            }
        }
    }

    /// Projects a single vector $v \in \mathbb{R}^M$ orthogonally to unit and time fixed effects.
    pub fn project_vector(&self, v: &[f64]) -> Result<Vec<f64>> {
        let mut ws = ProjectorWorkspace::new(self);
        let mut out = vec![0.0_f64; self.n_obs];
        self.project_vector_ws(v, &mut out, &mut ws)?;
        Ok(out)
    }

    /// Projects all columns of $Z \in \mathbb{R}^{M \times p}$ in batch.
    pub fn project_matrix(&self, z: &Matrix) -> Result<Matrix> {
        self.project_matrix_with_threads(z, 0)
    }

    /// Projects all columns of $Z \in \mathbb{R}^{M \times p}$ in parallel across `n_threads` (`0` = auto),
    /// reusing per-thread flat workspaces with zero inner-loop heap allocations.
    pub fn project_matrix_with_threads(&self, z: &Matrix, n_threads: usize) -> Result<Matrix> {
        if z.nrows() != self.n_obs {
            return Err(DidimpError::DimensionMismatch {
                expected: format!("matrix rows == {}", self.n_obs),
                actual: format!("{}x{}", z.nrows(), z.ncols()),
            });
        }
        let p = z.ncols();
        if p == 0 {
            return Ok(Matrix::zeros(self.n_obs, 0));
        }

        // Tiled transpose to column-major (p x n_obs), project columns in parallel, tiled transpose back.
        let z_t = z.transpose();
        let mut proj_t = Matrix::zeros(p, self.n_obs);
        let threads = resolve_threads(n_threads);

        if threads > 1 && p >= 4 && self.n_obs.saturating_mul(p) >= 16_384 {
            let workers = threads.min(p);
            let cols_per_worker = p.div_ceil(workers);
            thread::scope(|scope| -> Result<()> {
                let mut handles = Vec::with_capacity(workers);
                let mut in_rem = z_t.as_slice();
                let mut out_rem = proj_t.as_mut_slice();
                while !in_rem.is_empty() {
                    let take_elems = (cols_per_worker * self.n_obs).min(in_rem.len());
                    let take_cols = take_elems / self.n_obs;
                    let (in_chunk, next_in) = in_rem.split_at(take_elems);
                    let (out_chunk, next_out) = out_rem.split_at_mut(take_elems);
                    in_rem = next_in;
                    out_rem = next_out;

                    handles.push(scope.spawn(move || -> Result<()> {
                        let mut ws = ProjectorWorkspace::new(self);
                        for c in 0..take_cols {
                            let src = &in_chunk[c * self.n_obs..(c + 1) * self.n_obs];
                            let dst = &mut out_chunk[c * self.n_obs..(c + 1) * self.n_obs];
                            self.project_vector_ws(src, dst, &mut ws)?;
                        }
                        Ok(())
                    }));
                }
                for h in handles {
                    h.join().map_err(|_| DidimpError::InvalidConfiguration {
                        parameter: "n_threads",
                        reason: "FE projection worker thread panicked".to_string(),
                    })??;
                }
                Ok(())
            })?;
        } else {
            let mut ws = ProjectorWorkspace::new(self);
            let in_slice = z_t.as_slice();
            let out_slice = proj_t.as_mut_slice();
            for c in 0..p {
                let src = &in_slice[c * self.n_obs..(c + 1) * self.n_obs];
                let dst = &mut out_slice[c * self.n_obs..(c + 1) * self.n_obs];
                self.project_vector_ws(src, dst, &mut ws)?;
            }
        }

        Ok(proj_t.transpose())
    }
}

// ============================================================================
// Statistical special functions (pure std, <= 1e-13 accuracy)
// ============================================================================

/// Standard normal probability density function $\phi(x)$.
pub fn normal_pdf(x: f64) -> f64 {
    const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
    INV_SQRT_2PI * (-0.5 * x * x).exp()
}

/// Scaled complementary error function $\operatorname{erfcx}(x) = e^{x^2}\operatorname{erfc}(x)$
/// for $x \ge 0$, using Cody's (1969) Chebyshev rational approximations accurate to $\le 10^{-15}$.
#[allow(clippy::excessive_precision)]
pub fn erfcx_nonneg(x: f64) -> f64 {
    const SQRT_PI_INV: f64 = 0.564_189_583_547_756_3;

    if x <= 0.46875 {
        const A: [f64; 5] = [
            3.161_123_743_870_565_6e00,
            1.138_641_541_510_501_6e02,
            3.774_852_376_853_020_2e02,
            3.209_377_589_138_469_5e03,
            1.857_777_061_846_031_5e-1,
        ];
        const B: [f64; 4] = [
            2.360_129_095_234_412_1e01,
            2.440_246_379_344_441_7e02,
            1.282_616_526_077_372_3e03,
            2.844_236_833_439_170_6e03,
        ];
        let ysq = x * x;
        let xnum = (((A[4] * ysq + A[0]) * ysq + A[1]) * ysq + A[2]) * ysq + A[3];
        let xden = (((ysq + B[0]) * ysq + B[1]) * ysq + B[2]) * ysq + B[3];
        let erf_x = x * (xnum / xden);
        (1.0 - erf_x) * ysq.exp()
    } else if x <= 4.0 {
        const C: [f64; 9] = [
            5.641_884_969_886_700_9e-1,
            8.883_149_794_388_375_9e00,
            6.611_919_063_714_162_9e01,
            2.986_351_381_974_001_3e02,
            8.819_522_212_417_690_9e02,
            1.712_047_612_634_070_6e03,
            2.051_078_377_826_071_5e03,
            1.230_339_354_797_997_3e03,
            2.153_115_354_744_038_5e-8,
        ];
        const D: [f64; 8] = [
            1.574_492_611_070_983_5e01,
            1.176_939_508_913_124_9e02,
            5.371_811_018_620_098_6e02,
            1.621_389_574_566_690_2e03,
            3.290_799_235_733_459_6e03,
            4.362_619_090_143_247_2e03,
            3.439_367_674_143_721_6e03,
            1.230_339_354_803_749_4e03,
        ];
        let mut xnum = C[8] * x;
        let mut xden = x;
        for i in 0..7 {
            xnum = (xnum + C[i]) * x;
            xden = (xden + D[i]) * x;
        }
        (xnum + C[7]) / (xden + D[7])
    } else {
        const P: [f64; 6] = [
            3.053_266_349_612_323_4e-1,
            3.603_448_999_498_044_4e-1,
            1.257_817_261_112_292_5e-1,
            1.608_378_514_874_227_7e-2,
            6.587_491_615_298_378_0e-4,
            1.631_538_713_730_209_8e-2,
        ];
        const Q: [f64; 5] = [
            2.568_520_192_289_822_4e00,
            1.872_952_849_923_460_5e00,
            5.279_051_029_514_284_1e-1,
            6.051_834_131_244_131_9e-2,
            2.335_204_976_268_691_9e-3,
        ];
        let inv_x2 = 1.0 / (x * x);
        let mut xnum = P[5] * inv_x2;
        let mut xden = inv_x2;
        for i in 0..4 {
            xnum = (xnum + P[i]) * inv_x2;
            xden = (xden + Q[i]) * inv_x2;
        }
        let corr = inv_x2 * (xnum + P[4]) / (xden + Q[4]);
        (SQRT_PI_INV - corr) / x
    }
}

/// Complementary error function $\operatorname{erfc}(x)$ using Cody's (1969) rational approximation.
#[allow(clippy::excessive_precision)]
pub fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    if x == f64::NEG_INFINITY {
        return 2.0;
    }
    let ax = x.abs();
    let res = if ax <= 0.46875 {
        const A: [f64; 5] = [
            3.161_123_743_870_565_6e00,
            1.138_641_541_510_501_6e02,
            3.774_852_376_853_020_2e02,
            3.209_377_589_138_469_5e03,
            1.857_777_061_846_031_5e-1,
        ];
        const B: [f64; 4] = [
            2.360_129_095_234_412_1e01,
            2.440_246_379_344_441_7e02,
            1.282_616_526_077_372_3e03,
            2.844_236_833_439_170_6e03,
        ];
        let ysq = ax * ax;
        let xnum = (((A[4] * ysq + A[0]) * ysq + A[1]) * ysq + A[2]) * ysq + A[3];
        let xden = (((ysq + B[0]) * ysq + B[1]) * ysq + B[2]) * ysq + B[3];
        1.0 - ax * (xnum / xden)
    } else if ax > 27.3 {
        0.0
    } else {
        let ex = erfcx_nonneg(ax);
        let ysq = (ax * 16.0).floor() / 16.0;
        let del = (ax - ysq) * (ax + ysq);
        (-ysq * ysq).exp() * (-del).exp() * ex
    };

    if x < 0.0 {
        2.0 - res
    } else {
        res
    }
}

/// Standard normal cumulative distribution function $\Phi(x)$.
pub fn normal_cdf(x: f64) -> Result<f64> {
    if x.is_nan() {
        return Err(DidimpError::NonFiniteValue {
            context: "normal_cdf".to_string(),
        });
    }
    if x == f64::NEG_INFINITY {
        return Ok(0.0);
    }
    if x == f64::INFINITY {
        return Ok(1.0);
    }
    const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
    let val = 0.5 * erfc(-x * INV_SQRT_2);
    Ok(val.clamp(0.0, 1.0))
}

/// Standard normal upper-tail survival function $1 - \Phi(x) = \Phi(-x)$,
/// avoiding catastrophic cancellation in $1 - \Phi(x)$ for large positive $x$.
pub fn normal_sf(x: f64) -> Result<f64> {
    if x.is_nan() {
        return Err(DidimpError::NonFiniteValue {
            context: "normal_sf".to_string(),
        });
    }
    if x == f64::NEG_INFINITY {
        return Ok(1.0);
    }
    if x == f64::INFINITY {
        return Ok(0.0);
    }
    const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
    let val = 0.5 * erfc(x * INV_SQRT_2);
    Ok(val.clamp(0.0, 1.0))
}

/// Logarithm of the standard normal CDF $\ln \Phi(x)$ accurate even deep in the left tail ($x \ll -10$).
pub fn log_normal_cdf(x: f64) -> f64 {
    const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
    if x == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    if x <= -1.0 {
        let z = -x * INV_SQRT_2;
        -std::f64::consts::LN_2 - 0.5 * x * x + erfcx_nonneg(z).ln()
    } else if x >= 0.0 {
        (-0.5 * erfc(x * INV_SQRT_2)).ln_1p()
    } else {
        (0.5 * erfc(-x * INV_SQRT_2)).ln()
    }
}

/// Standard normal quantile (inverse CDF) $\Phi^{-1}(p)$ for $p \in (0, 1)$.
#[allow(clippy::excessive_precision)]
pub fn normal_quantile(p: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "p",
            reason: format!("normal_quantile requires p in (0, 1), got {p}"),
        });
    }

    // Acklam's minimax rational approximation.
    const A: [f64; 6] = [
        -3.969_683_028_665_376e+01,
        2.209_460_984_245_205e+02,
        -2.759_285_104_469_687e+02,
        1.383_577_518_672_690e+02,
        -3.066_479_806_614_716e+01,
        2.506_628_277_459_239e+00,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e+01,
        1.615_858_368_580_409e+02,
        -1.556_989_798_598_866e+02,
        6.680_131_188_771_972e+01,
        -1.328_068_155_288_572e+01,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-03,
        -3.223_964_580_411_365e-01,
        -2.400_758_277_161_838e+00,
        -2.549_732_539_343_734e+00,
        4.374_664_141_464_968e+00,
        2.938_163_982_698_783e+00,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-03,
        3.224_671_290_700_398e-01,
        2.445_134_137_142_996e+00,
        3.754_408_661_907_416e+00,
    ];

    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // Two Halley refinement steps using cancellation-free CDF/SF for machine precision.
    for _ in 0..2 {
        let err = if p <= 0.5 {
            normal_cdf(x)? - p
        } else {
            (1.0 - p) - normal_sf(x)?
        };
        let pdf = normal_pdf(x);
        if pdf == 0.0 {
            break;
        }
        let u = err / pdf;
        x -= u / (1.0 + 0.5 * x * u);
    }

    Ok(x)
}

/// Logarithm of the Gamma function $\ln \Gamma(x)$ for $x > 0$ using Lanczos ($g = 7$, 9 terms).
pub fn ln_gamma(x: f64) -> Result<f64> {
    if !x.is_finite() || x <= 0.0 {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "x",
            reason: format!("ln_gamma requires finite x > 0, got {x}"),
        });
    }
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    const G: f64 = 7.0;
    const HALF_LN_2PI: f64 = 0.918_938_533_204_672_8;

    if x < 0.5 {
        let sin_val = (std::f64::consts::PI * x).sin();
        return Ok(std::f64::consts::PI.ln() - sin_val.ln() - ln_gamma(1.0 - x)?);
    }

    let z = x - 1.0;
    let mut ag = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        ag += c / (z + i as f64);
    }
    let t = z + G + 0.5;
    Ok(HALF_LN_2PI + (z + 0.5) * t.ln() - t + ag.ln())
}

/// Regularized incomplete beta function $I_x(a, b)$ for $x \in [0, 1]$, $a > 0$, $b > 0$.
pub fn regularized_incomplete_beta(x: f64, a: f64, b: f64) -> Result<f64> {
    if !x.is_finite() || !(0.0..=1.0).contains(&x) {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "x",
            reason: format!("regularized_incomplete_beta requires x in [0, 1], got {x}"),
        });
    }
    if !a.is_finite() || a <= 0.0 || !b.is_finite() || b <= 0.0 {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "a,b",
            reason: format!("beta shape parameters must be > 0, got ({a}, {b})"),
        });
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if x == 1.0 {
        return Ok(1.0);
    }

    let ln_bt = ln_gamma(a + b)? - ln_gamma(a)? - ln_gamma(b)? + a * x.ln() + b * (-x).ln_1p();
    let bt = ln_bt.exp();

    if x < (a + 1.0) / (a + b + 2.0) {
        let cf = beta_continued_fraction(x, a, b)?;
        Ok((bt * cf / a).clamp(0.0, 1.0))
    } else {
        let cf = beta_continued_fraction(1.0 - x, b, a)?;
        Ok((1.0 - bt * cf / b).clamp(0.0, 1.0))
    }
}

fn beta_continued_fraction(x: f64, a: f64, b: f64) -> Result<f64> {
    const MAX_ITER: usize = 2000;
    const EPS: f64 = f64::EPSILON;
    const FPMIN: f64 = 1.0e-300;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;

    let mut c = 1.0_f64;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=MAX_ITER {
        let mf = m as f64;
        let m2 = 2.0 * mf;

        // Even step.
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        // Odd step.
        let aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;

        if (del - 1.0).abs() <= EPS {
            return Ok(h);
        }
    }

    Err(DidimpError::ConvergenceFailure {
        algorithm: "beta_continued_fraction",
        iterations: MAX_ITER,
        residual: EPS,
    })
}

/// Student-$t$ probability density function $f_{t_\nu}(x)$ for $\nu > 0$.
pub fn student_t_pdf(x: f64, df: f64) -> Result<f64> {
    if !x.is_finite() {
        return Err(DidimpError::NonFiniteValue {
            context: "student_t_pdf".to_string(),
        });
    }
    if !df.is_finite() || df <= 0.0 {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "df",
            reason: format!("Student-t df must be finite and > 0, got {df}"),
        });
    }
    let ln_c =
        ln_gamma(0.5 * (df + 1.0))? - ln_gamma(0.5 * df)? - 0.5 * (df * std::f64::consts::PI).ln();
    let ratio = x / df.sqrt();
    let ln_kernel = -0.5 * (df + 1.0) * (ratio * ratio).ln_1p();
    Ok((ln_c + ln_kernel).exp())
}

/// Student-$t$ upper-tail survival function $1 - F_{t_\nu}(x) = P(T_\nu > x)$ for $\nu > 0$,
/// avoiding catastrophic cancellation in $1 - F_{t_\nu}(x)$ for large positive $x$.
pub fn student_t_sf(x: f64, df: f64) -> Result<f64> {
    if x.is_nan() {
        return Err(DidimpError::NonFiniteValue {
            context: "student_t_sf".to_string(),
        });
    }
    if !df.is_finite() || df <= 0.0 {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "df",
            reason: format!("Student-t df must be finite and > 0, got {df}"),
        });
    }
    if x == f64::NEG_INFINITY {
        return Ok(1.0);
    }
    if x == f64::INFINITY {
        return Ok(0.0);
    }
    if x == 0.0 {
        return Ok(0.5);
    }
    if df > 1e12 {
        return normal_sf(x);
    }
    let abs_x = x.abs();
    let r = abs_x / df.sqrt();
    if r < 1.0 {
        let r2 = r * r;
        let w = r2 / (1.0 + r2);
        let ib = regularized_incomplete_beta(w, 0.5, 0.5 * df)?;
        let val = if x > 0.0 {
            0.5 - 0.5 * ib
        } else {
            0.5 + 0.5 * ib
        };
        return Ok(val.clamp(0.0, 1.0));
    }
    let inv_r = df.sqrt() / abs_x;
    let inv_r2 = inv_r * inv_r;
    let u = inv_r2 / (1.0 + inv_r2);
    let ib = regularized_incomplete_beta(u, 0.5 * df, 0.5)?;
    let tail = 0.5 * ib;
    if x > 0.0 {
        Ok(tail.clamp(0.0, 1.0))
    } else {
        Ok((1.0 - tail).clamp(0.0, 1.0))
    }
}

/// Student-$t$ cumulative distribution function $F_{t_\nu}(x)$ for $\nu > 0$.
pub fn student_t_cdf(x: f64, df: f64) -> Result<f64> {
    if x.is_nan() {
        return Err(DidimpError::NonFiniteValue {
            context: "student_t_cdf".to_string(),
        });
    }
    student_t_sf(-x, df)
}

/// Student-$t$ quantile $F_{t_\nu}^{-1}(p)$ for $p \in (0, 1)$ and $\nu > 0$.
pub fn student_t_quantile(p: f64, df: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "p",
            reason: format!("student_t_quantile requires p in (0, 1), got {p}"),
        });
    }
    if !df.is_finite() || df <= 0.0 {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "df",
            reason: format!("student_t_quantile requires df > 0, got {df}"),
        });
    }
    if (p - 0.5).abs() == 0.0 {
        return Ok(0.0);
    }
    // Exact closed forms for df == 1 (Cauchy) and df == 2.
    if (df - 1.0).abs() == 0.0 {
        return Ok((std::f64::consts::PI * (p - 0.5)).tan());
    }
    if (df - 2.0).abs() == 0.0 {
        let a = 2.0 * p - 1.0;
        return Ok(a * (2.0 / (1.0 - a * a)).sqrt());
    }
    if df > 1e12 {
        return normal_quantile(p);
    }

    // Use symmetry: solve for upper-tail probability tail_p = min(p, 1 - p) in (0, 0.5),
    // eliminating catastrophic cancellation in `1 - cdf(x)` for extreme quantiles.
    let sign = if p < 0.5 { -1.0 } else { 1.0 };
    let tail_p = if p < 0.5 { p } else { 1.0 - p };
    let q = 1.0 - tail_p;

    // Cornish-Fisher initial guess for x >= 0.
    let z = normal_quantile(q)?;
    let z2 = z * z;
    let g1 = (z2 * z + z) / (4.0 * df);
    let g2 = ((5.0 * z2 + 16.0) * z2 + 3.0) * z / (96.0 * df * df);
    let mut x = (z + g1 + g2).max(0.0);

    // Bracket root safely in [lo, hi] where sf(hi) <= tail_p <= sf(lo).
    let mut lo = 0.0_f64;
    let mut hi = x.max(1.0);
    while student_t_sf(hi, df)? > tail_p {
        lo = hi;
        hi *= 2.0;
        if hi > 1e150 {
            return Err(DidimpError::ConvergenceFailure {
                algorithm: "student_t_quantile",
                iterations: 500,
                residual: 1.0,
            });
        }
    }
    if x < lo || x > hi {
        x = 0.5 * (lo + hi);
    }

    for _ in 0..80 {
        // err = F(x) - q = tail_p - sf(x), strictly increasing in x.
        let err = tail_p - student_t_sf(x, df)?;
        if err < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        if err.abs() <= 1e-14 * tail_p.max(1e-300) || (hi - lo) <= 1e-14 * (1.0 + x.abs()) {
            return Ok(sign * x);
        }
        let pdf = student_t_pdf(x, df)?;
        let next = if pdf > 1e-300 {
            x - err / pdf
        } else {
            0.5 * (lo + hi)
        };
        if next > lo && next < hi {
            x = next;
        } else {
            x = 0.5 * (lo + hi);
        }
    }

    Ok(sign * x)
}

/// Regularized upper incomplete gamma function $Q(a, z) = \Gamma(a, z) / \Gamma(a)$
/// for $a > 0$ and $z \ge 0$.
pub fn regularized_gamma_q(a: f64, z: f64) -> Result<f64> {
    if !a.is_finite() || a <= 0.0 {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "a",
            reason: format!("regularized_gamma_q requires a > 0, got {a}"),
        });
    }
    if !z.is_finite() || z < 0.0 {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "z",
            reason: format!("regularized_gamma_q requires z >= 0, got {z}"),
        });
    }
    if z == 0.0 {
        return Ok(1.0);
    }

    let gln = ln_gamma(a)?;
    if z < a + 1.0 {
        // Series representation for P(a, z), then Q = 1 - P.
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut del = sum;
        for _ in 0..2000 {
            ap += 1.0;
            del *= z / ap;
            sum += del;
            if del.abs() <= sum.abs() * f64::EPSILON {
                let p = sum * (-z + a * z.ln() - gln).exp();
                return Ok((1.0 - p).clamp(0.0, 1.0));
            }
        }
        Err(DidimpError::ConvergenceFailure {
            algorithm: "regularized_gamma_q(series)",
            iterations: 2000,
            residual: del.abs(),
        })
    } else {
        // Lentz's modified continued fraction for Q(a, z).
        const FPMIN: f64 = 1.0e-300;
        let mut b = z + 1.0 - a;
        let mut c = 1.0 / FPMIN;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..=2000 {
            let fi = i as f64;
            let an = -fi * (fi - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < FPMIN {
                d = FPMIN;
            }
            c = b + an / c;
            if c.abs() < FPMIN {
                c = FPMIN;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= f64::EPSILON {
                let q = (-z + a * z.ln() - gln).exp() * h;
                return Ok(q.clamp(0.0, 1.0));
            }
        }
        Err(DidimpError::ConvergenceFailure {
            algorithm: "regularized_gamma_q(cf)",
            iterations: 2000,
            residual: 1e-15,
        })
    }
}

/// Upper-tail survival function $1 - F_{\chi^2_k}(x)$ for the $\chi^2_k$ distribution.
pub fn chi_square_sf(x: f64, df: usize) -> Result<f64> {
    if df == 0 {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "df",
            reason: "chi_square_sf requires df >= 1".to_string(),
        });
    }
    if x.is_nan() {
        return Err(DidimpError::NonFiniteValue {
            context: "chi_square_sf".to_string(),
        });
    }
    if x <= 0.0 {
        return Ok(1.0);
    }
    if x == f64::INFINITY {
        return Ok(0.0);
    }
    regularized_gamma_q(0.5 * (df as f64), 0.5 * x)
}

/// Regularized lower incomplete gamma function $P(a, z) = \gamma(a, z) / \Gamma(a)$
/// for $a > 0$ and $z \ge 0$.
pub fn regularized_gamma_p(a: f64, z: f64) -> Result<f64> {
    if !a.is_finite() || a <= 0.0 {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "a",
            reason: format!("regularized_gamma_p requires a > 0, got {a}"),
        });
    }
    if !z.is_finite() || z < 0.0 {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "z",
            reason: format!("regularized_gamma_p requires z >= 0, got {z}"),
        });
    }
    if z == 0.0 {
        return Ok(0.0);
    }
    let gln = ln_gamma(a)?;
    if z < a + 1.0 {
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut del = sum;
        for _ in 0..2000 {
            ap += 1.0;
            del *= z / ap;
            sum += del;
            if del.abs() <= sum.abs() * f64::EPSILON {
                let p = sum * (-z + a * z.ln() - gln).exp();
                return Ok(p.clamp(0.0, 1.0));
            }
        }
        Err(DidimpError::ConvergenceFailure {
            algorithm: "regularized_gamma_p(series)",
            iterations: 2000,
            residual: del.abs(),
        })
    } else {
        Ok((1.0 - regularized_gamma_q(a, z)?).clamp(0.0, 1.0))
    }
}

/// Cumulative distribution function $F_{\chi^2_k}(x)$ for the $\chi^2_k$ distribution.
pub fn chi_square_cdf(x: f64, df: usize) -> Result<f64> {
    if df == 0 {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "df",
            reason: "chi_square_cdf requires df >= 1".to_string(),
        });
    }
    if x.is_nan() {
        return Err(DidimpError::NonFiniteValue {
            context: "chi_square_cdf".to_string(),
        });
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    if x == f64::INFINITY {
        return Ok(1.0);
    }
    regularized_gamma_p(0.5 * (df as f64), 0.5 * x)
}

/// Quantile (inverse CDF) $F_{\chi^2_k}^{-1}(p)$ for $p \in (0, 1)$ and $k \ge 1$.
pub fn chi_square_quantile(p: f64, df: usize) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "p",
            reason: format!("chi_square_quantile requires p in (0, 1), got {p}"),
        });
    }
    if df == 0 {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "df",
            reason: "chi_square_quantile requires df >= 1".to_string(),
        });
    }
    if df == 2 {
        return Ok(-2.0 * (-p).ln_1p());
    }
    if df == 1 {
        let z = normal_quantile(0.5 * (1.0 + p))?;
        return Ok(z * z);
    }

    let k = df as f64;
    let a = 0.5 * k;
    let gln = ln_gamma(a)?;

    // Wilson-Hilferty cube-root normal approximation for initial guess.
    let z = normal_quantile(p)?;
    let wh = 1.0 - 2.0 / (9.0 * k) + z * (2.0 / (9.0 * k)).sqrt();
    let mut x = if wh > 0.0 {
        k * wh * wh * wh
    } else {
        // Compute (p * Gamma(a) * 2^a * a)^(1/a) in log-space to avoid overflow for large df.
        ((p.ln() + gln + a * std::f64::consts::LN_2 + a.ln()) / a)
            .exp()
            .max(1e-12)
    };

    // Bracket root safely in [lo, hi].
    let mut lo = 0.0_f64;
    let mut hi = x.max(1.0);
    while chi_square_cdf(hi, df)? < p {
        lo = hi;
        hi *= 2.0;
        if hi > 1e150 {
            return Err(DidimpError::ConvergenceFailure {
                algorithm: "chi_square_quantile",
                iterations: 500,
                residual: 1.0,
            });
        }
    }
    if x <= lo || x >= hi {
        x = 0.5 * (lo + hi);
    }

    for _ in 0..80 {
        let err = if p <= 0.5 {
            chi_square_cdf(x, df)? - p
        } else {
            (1.0 - p) - chi_square_sf(x, df)?
        };
        if err < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        if err.abs() <= 1e-14 * p.min(1.0 - p).max(1e-15) || (hi - lo) <= 1e-14 * (1.0 + x) {
            return Ok(x);
        }
        let ln_pdf = (a - 1.0) * x.ln() - 0.5 * x - a * std::f64::consts::LN_2 - gln;
        let pdf = ln_pdf.exp();
        let next = if pdf > 1e-300 {
            x - err / pdf
        } else {
            0.5 * (lo + hi)
        };
        if next > lo && next < hi {
            x = next;
        } else {
            x = 0.5 * (lo + hi);
        }
    }
    Ok(0.5 * (lo + hi))
}

/// Cumulative distribution function $F_{F(d_1, d_2)}(x)$ of Snedecor's $F$-distribution.
pub fn f_cdf(x: f64, df1: f64, df2: f64) -> Result<f64> {
    if x.is_nan() {
        return Err(DidimpError::NonFiniteValue {
            context: "f_cdf".to_string(),
        });
    }
    if !df1.is_finite() || df1 <= 0.0 || !df2.is_finite() || df2 <= 0.0 {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "df1,df2",
            reason: format!("F distribution requires df1 > 0 and df2 > 0, got ({df1}, {df2})"),
        });
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    if x == f64::INFINITY {
        return Ok(1.0);
    }
    let df1_x = df1 * x;
    if !df1_x.is_finite() {
        return Ok(1.0);
    }
    let u = df1_x / (df1_x + df2);
    regularized_incomplete_beta(u, 0.5 * df1, 0.5 * df2)
}

/// Upper-tail survival function $1 - F_{F(d_1, d_2)}(x)$ of Snedecor's $F$-distribution.
pub fn f_sf(x: f64, df1: f64, df2: f64) -> Result<f64> {
    if x.is_nan() {
        return Err(DidimpError::NonFiniteValue {
            context: "f_sf".to_string(),
        });
    }
    if !df1.is_finite() || df1 <= 0.0 || !df2.is_finite() || df2 <= 0.0 {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "df1,df2",
            reason: format!("F distribution requires df1 > 0 and df2 > 0, got ({df1}, {df2})"),
        });
    }
    if x <= 0.0 {
        return Ok(1.0);
    }
    if x == f64::INFINITY {
        return Ok(0.0);
    }
    let df1_x = df1 * x;
    if !df1_x.is_finite() {
        return Ok(0.0);
    }
    let v = df2 / (df1_x + df2);
    regularized_incomplete_beta(v, 0.5 * df2, 0.5 * df1)
}

/// Quantile (inverse CDF) $F_{F(d_1, d_2)}^{-1}(p)$ of Snedecor's $F$-distribution.
pub fn f_quantile(p: f64, df1: f64, df2: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "p",
            reason: format!("f_quantile requires p in (0, 1), got {p}"),
        });
    }
    if !df1.is_finite() || df1 <= 0.0 || !df2.is_finite() || df2 <= 0.0 {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "df1,df2",
            reason: format!("f_quantile requires df1 > 0 and df2 > 0, got ({df1}, {df2})"),
        });
    }
    let a = 0.5 * df1;
    let b = 0.5 * df2;
    let ln_beta = ln_gamma(a)? + ln_gamma(b)? - ln_gamma(a + b)?;

    // Solve I_u(a, b) = p for u in (0, 1) via safeguarded Newton-Raphson, then x = (df2 * u) / (df1 * (1 - u)).
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let mut u = a / (a + b);

    for _ in 0..100 {
        let err = if p <= 0.5 {
            regularized_incomplete_beta(u, a, b)? - p
        } else {
            (1.0 - p) - regularized_incomplete_beta(1.0 - u, b, a)?
        };
        if err < 0.0 {
            lo = u;
        } else {
            hi = u;
        }
        if err.abs() <= 1e-14 * p.min(1.0 - p).max(1e-15) || (hi - lo) <= 1e-15 {
            break;
        }
        let ln_pdf = (a - 1.0) * u.ln() + (b - 1.0) * (-u).ln_1p() - ln_beta;
        let pdf = ln_pdf.exp();
        let next = if pdf > 1e-300 {
            u - err / pdf
        } else {
            0.5 * (lo + hi)
        };
        if next > lo && next < hi {
            u = next;
        } else {
            u = 0.5 * (lo + hi);
        }
    }
    Ok((df2 * u) / (df1 * (1.0 - u)))
}

/// $(1 - \alpha)$-quantile $\operatorname{cv}_\alpha(t)$ of the folded normal $|\mathcal{N}(t, 1)|$.
pub fn folded_normal_quantile(noncentrality: f64, alpha: f64) -> Result<f64> {
    if !noncentrality.is_finite() {
        return Err(DidimpError::NonFiniteValue {
            context: "folded_normal_quantile::noncentrality".to_string(),
        });
    }
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "alpha",
            reason: format!("folded_normal_quantile requires alpha in (0, 1), got {alpha}"),
        });
    }

    let t = noncentrality.abs();
    let target = 1.0 - alpha;
    let z_two_sided = normal_quantile(1.0 - 0.5 * alpha)?;
    if t == 0.0 {
        return Ok(z_two_sided);
    }

    let z_one_sided = normal_quantile(target)?;
    let mut lo = (t + z_one_sided).max(0.0);
    let mut hi = t + z_two_sided;

    // Safeguarded Newton-Raphson starting from midpoint / asymptotic one-sided value.
    let mut c = if t > 4.0 {
        (t + z_one_sided).max(0.5 * (lo + hi))
    } else {
        0.5 * (lo + hi)
    };
    if c <= lo || c >= hi {
        c = 0.5 * (lo + hi);
    }

    let g_tol = 1e-14 * alpha.min(target).max(1e-300);
    for _ in 0..80 {
        // Cancellation-free root equation: alpha - (sf(c - t) + sf(c + t)) = 0
        // (equivalent to Phi(c - t) - Phi(-c - t) - (1 - alpha) = 0, without 1 - alpha cancellation).
        let g = alpha - (normal_sf(c - t)? + normal_sf(c + t)?);
        if g < 0.0 {
            lo = c;
        } else {
            hi = c;
        }
        if g.abs() <= g_tol || (hi - lo) <= 1e-14 * (1.0 + c) {
            return Ok(c);
        }
        let dg = normal_pdf(c - t) + normal_pdf(c + t);
        let next = if dg > 1e-300 {
            c - g / dg
        } else {
            0.5 * (lo + hi)
        };
        if next > lo && next < hi {
            c = next;
        } else {
            c = 0.5 * (lo + hi);
        }
    }

    Ok(0.5 * (lo + hi))
}

/// Cancellation-free log ratio $\ln(\Phi(u) / \Phi(v))$ for $u \le v \le 0$.
///
/// Uses $\Phi(u) = \frac{1}{2} e^{-u^2/2} \operatorname{erfcx}(-u / \sqrt{2})$ so
/// $\ln(\Phi(u)/\Phi(v)) = \frac{1}{2}(v - u)(v + u) + \ln(\operatorname{erfcx}(-u/\sqrt{2}) / \operatorname{erfcx}(-v/\sqrt{2}))$,
/// eliminating catastrophic $v^2 - u^2$ cancellation and overflow in extreme tails.
#[inline]
fn log_normal_cdf_ratio_nonpos(u: f64, v: f64) -> f64 {
    const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
    if u == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    if u == v {
        return 0.0;
    }
    let half_sq = 0.5 * (v - u) * (v + u);
    if !half_sq.is_finite() || half_sq < -750.0 {
        return f64::NEG_INFINITY;
    }
    let eu = erfcx_nonneg(-u * INV_SQRT_2);
    let ev = erfcx_nonneg(-v * INV_SQRT_2);
    let ratio_log = if eu > 0.0 && ev > 0.0 && eu.is_finite() && ev.is_finite() {
        (eu / ev).ln()
    } else {
        (v / u).ln()
    };
    half_sq + ratio_log
}

/// Numerically stable CDF of the truncated normal $\mathcal{TN}(\mu, \sigma^2; [a, b])$ at `x`.
pub fn truncated_normal_cdf(x: f64, mean: f64, sd: f64, lower: f64, upper: f64) -> Result<f64> {
    if x.is_nan() || !mean.is_finite() || !sd.is_finite() || lower.is_nan() || upper.is_nan() {
        return Err(DidimpError::NonFiniteValue {
            context: "truncated_normal_cdf".to_string(),
        });
    }
    if sd <= 0.0 {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "sd",
            reason: format!("truncated_normal_cdf requires sd > 0, got {sd}"),
        });
    }
    if lower > upper {
        return Err(DidimpError::InvalidConfiguration {
            parameter: "bounds",
            reason: format!("truncated_normal_cdf requires lower <= upper, got [{lower}, {upper}]"),
        });
    }
    if x <= lower {
        return Ok(0.0);
    }
    if x >= upper {
        return Ok(1.0);
    }

    let z = (x - mean) / sd;
    let a = if lower == f64::NEG_INFINITY {
        f64::NEG_INFINITY
    } else {
        (lower - mean) / sd
    };
    let b = if upper == f64::INFINITY {
        f64::INFINITY
    } else {
        (upper - mean) / sd
    };

    if a == f64::NEG_INFINITY && b == f64::INFINITY {
        return normal_cdf(z);
    }

    // Left-tail regime: both endpoints <= -2 (or narrow interval in left half-line).
    if b <= -2.0 || (b <= 0.0 && (b - a) < 1e-3) {
        let diff_zb = log_normal_cdf_ratio_nonpos(z, b);
        if a == f64::NEG_INFINITY {
            return Ok(diff_zb.exp().clamp(0.0, 1.0));
        }
        let diff_az = log_normal_cdf_ratio_nonpos(a, z);
        let diff_ab = log_normal_cdf_ratio_nonpos(a, b);
        let num = diff_zb.exp() * (-diff_az.exp_m1());
        let den = -diff_ab.exp_m1();
        if den <= 0.0 || !den.is_finite() || !num.is_finite() {
            return Ok(((z - a) / (b - a)).clamp(0.0, 1.0));
        }
        return Ok((num / den).clamp(0.0, 1.0));
    }

    // Right-tail regime: both endpoints >= 2 (or narrow interval in right half-line).
    if a >= 2.0 || (a >= 0.0 && (b - a) < 1e-3) {
        // By symmetry: sf(z)/sf(a) = Phi(-z)/Phi(-a) with -z < -a <= 0.
        let diff_za = log_normal_cdf_ratio_nonpos(-z, -a);
        if b == f64::INFINITY {
            return Ok((-diff_za.exp_m1()).clamp(0.0, 1.0));
        }
        let diff_ba = log_normal_cdf_ratio_nonpos(-b, -a);
        let num = -diff_za.exp_m1();
        let den = -diff_ba.exp_m1();
        if den <= 0.0 || !den.is_finite() || !num.is_finite() {
            return Ok(((z - a) / (b - a)).clamp(0.0, 1.0));
        }
        return Ok((num / den).clamp(0.0, 1.0));
    }

    // Narrow interval straddling zero: 5-point Gauss-Legendre quadrature of exp(-0.5 t^2)
    // avoids 0.5-offset cancellation in Phi(b) - Phi(a) to full f64 precision.
    if a.is_finite() && b.is_finite() && a < 0.0 && b > 0.0 && (b - a) < 1e-4 {
        const GL5_X: [f64; 5] = [
            -0.906_179_845_938_664,
            -0.538_469_310_105_683_1,
            0.0,
            0.538_469_310_105_683_1,
            0.906_179_845_938_664,
        ];
        const GL5_W: [f64; 5] = [
            0.236_926_885_056_189_1,
            0.478_628_670_499_366_5,
            0.568_888_888_888_888_9,
            0.478_628_670_499_366_5,
            0.236_926_885_056_189_1,
        ];
        let gl_int = |lo: f64, hi: f64| -> f64 {
            let mid = 0.5 * (lo + hi);
            let half = 0.5 * (hi - lo);
            let mut s = 0.0_f64;
            for k in 0..5 {
                let t = mid + half * GL5_X[k];
                s += GL5_W[k] * (-0.5 * t * t).exp();
            }
            half * s
        };
        let num = gl_int(a, z);
        let den = num + gl_int(z, b);
        if den <= 0.0 {
            return Ok(((z - a) / (b - a)).clamp(0.0, 1.0));
        }
        return Ok((num / den).clamp(0.0, 1.0));
    }

    // Bulk regime: direct CDF difference has full precision.
    let fa = if a == f64::NEG_INFINITY {
        0.0
    } else {
        normal_cdf(a)?
    };
    let fb = if b == f64::INFINITY {
        1.0
    } else {
        normal_cdf(b)?
    };
    let fz = normal_cdf(z)?;
    let denom = fb - fa;
    if denom <= 0.0 {
        return Ok(((z - a) / (b - a)).clamp(0.0, 1.0));
    }
    Ok(((fz - fa) / denom).clamp(0.0, 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compensated_sum_and_welford_stability() {
        let vals = [1.0, 1.0e16, 1.0, -1.0e16];
        assert!((compensated_sum(&vals) - 2.0).abs() < 1e-15);

        let a = [1.0, 1.0e8, 1.0, -1.0e8];
        let b = [1.0, 1.0e8, 1.0, 1.0e8];
        assert!((compensated_dot(&a, &b) - 2.0).abs() < 1e-15);

        let mut w = WelfordStats::new();
        for x in [1.0e9 + 4.0, 1.0e9 + 7.0, 1.0e9 + 13.0, 1.0e9 + 16.0] {
            w.push(x);
        }
        assert_eq!(w.count(), 4);
        assert!((w.mean().unwrap_or(0.0) - (1.0e9 + 10.0)).abs() < 1e-7);
        // Variance of [4, 7, 13, 16] with ddof=1 is (36 + 9 + 9 + 36) / 3 = 30.0
        assert!((w.sample_variance().unwrap_or(0.0) - 30.0).abs() < 1e-7);
    }

    #[test]
    fn test_qr_rank_deficient_ols_and_bread() -> Result<()> {
        // Columns: c0 = [1, 1, 1, 1], c1 = [0, 1, 2, 3], c2 = 2*c0 - 0.5*c1 (exact collinear), c3 = [1, 0, 1, 0]
        let rows = 6;
        let cols = 4;
        let mut data = Vec::with_capacity(rows * cols);
        let mut y = Vec::with_capacity(rows);
        for r in 0..rows {
            let c0 = 1.0;
            let c1 = r as f64;
            let c2 = 2.0 * c0 - 0.5 * c1;
            let c3 = if r % 2 == 0 { 1.0 } else { -1.0 };
            data.extend_from_slice(&[c0, c1, c2, c3]);
            y.push(3.0 * c0 + 1.5 * c1 - 0.75 * c3 + 0.1 * ((r as f64) - 2.5).sin());
        }
        let a = Matrix::from_row_major(rows, cols, data)?;
        let qr = QrDecomposition::factorize(&a, None)?;
        assert_eq!(qr.rank, 3);
        let sol = qr.solve_least_squares(&y)?;
        assert_eq!(sol.kept_columns.len(), 3);
        assert_eq!(sol.dropped_columns.len(), 1);

        // Verify residuals are orthogonal to EVERY column of A to machine precision.
        for c in 0..cols {
            let col = a.column(c)?;
            assert!(compensated_dot(&col, &sol.residuals).abs() < 1e-13);
        }

        // Verify bread_inverse equals (A_1^T A_1)^{-1}.
        let h = qr.bread_inverse()?;
        let mut a1_data = Vec::with_capacity(rows * 3);
        for r in 0..rows {
            for &kc in &sol.kept_columns {
                a1_data.push(a.get(r, kc).unwrap_or(0.0));
            }
        }
        let a1 = Matrix::from_row_major(rows, 3, a1_data)?;
        let gram = a1.transpose().matmul(&a1)?;
        let prod = gram.matmul(&h)?;
        for i in 0..3 {
            for j in 0..3 {
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((prod.get(i, j).unwrap_or(0.0) - target).abs() < 1e-13);
            }
        }
        Ok(())
    }

    #[test]
    fn test_lu_cholesky_and_jacobi_eigen() -> Result<()> {
        // 4x4 Hilbert-shifted SPD matrix
        let n = 4;
        let mut data = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                data[i * n + j] = 1.0 / ((i + j + 1) as f64);
            }
            data[i * n + i] += 1e-3;
        }
        let a = Matrix::from_row_major(n, n, data)?;
        let b = [1.0, -2.0, 0.5, 3.0];

        let lu = LuDecomposition::factorize(&a)?;
        let x_lu = lu.solve_refined(&a, &b)?;
        let ax = a.matvec(&x_lu)?;
        for i in 0..n {
            assert!((ax[i] - b[i]).abs() < 1e-13);
        }
        let xt = lu.solve_transpose_refined(&a, &b)?;
        let atx = a.transpose().matvec(&xt)?;
        for i in 0..n {
            assert!((atx[i] - b[i]).abs() < 1e-13);
        }

        let chol = CholeskyDecomposition::factorize(&a)?;
        let x_chol = chol.solve(&b)?;
        let ax_chol = a.matvec(&x_chol)?;
        for i in 0..n {
            assert!((ax_chol[i] - b[i]).abs() < 1e-12);
            assert!(
                (x_chol[i] - x_lu[i]).abs() <= 1e-12 * x_lu[i].abs().max(1.0),
                "x_chol[{i}]={} vs x_lu[{i}]={}",
                x_chol[i],
                x_lu[i]
            );
        }
        let inv = chol.inverse()?;
        let id = a.matmul(&inv)?;
        for i in 0..n {
            for j in 0..n {
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((id.get(i, j).unwrap_or(0.0) - target).abs() < 1e-11);
            }
        }

        let (vals, vecs) = jacobi_eigen_symmetric(&a)?;
        for w in vals.windows(2) {
            assert!(w[0] <= w[1]);
        }
        // Check V * diag(vals) * V^T == A and V^T * V == I
        let vt_v = vecs.transpose().matmul(&vecs)?;
        let mut v_lam = vecs.clone();
        for r in 0..n {
            for c in 0..n {
                let v = v_lam.get(r, c).unwrap_or(0.0);
                v_lam.set(r, c, v * vals[c])?;
            }
        }
        let recon = v_lam.matmul(&vecs.transpose())?;
        for i in 0..n {
            for j in 0..n {
                let id_target = if i == j { 1.0 } else { 0.0 };
                assert!((vt_v.get(i, j).unwrap_or(0.0) - id_target).abs() < 1e-13);
                assert!(
                    (recon.get(i, j).unwrap_or(0.0) - a.get(i, j).unwrap_or(0.0)).abs() < 1e-13
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_twoway_fe_projector_balanced_unbalanced_disconnected_and_pcg() -> Result<()> {
        // 1. Balanced unweighted fast path vs weighted Schur path (with uniform weights + uneven weights)
        let n_u = 5;
        let n_t = 4;
        let mut u_idx = Vec::new();
        let mut t_idx = Vec::new();
        let mut w_unif = Vec::new();
        let mut v = Vec::new();
        for u in 0..n_u {
            for t in 0..n_t {
                u_idx.push(u);
                t_idx.push(t);
                w_unif.push(1.0);
                v.push(((u * 3 + t * 5) as f64).sin() + 2.0 * (u as f64) - 1.5 * (t as f64));
            }
        }
        let proj_bal = TwoWayFeProjector::new(n_u, n_t, u_idx.clone(), t_idx.clone(), w_unif)?;
        assert!(proj_bal.is_balanced_unweighted);
        assert_eq!(proj_bal.n_components, 1);
        assert_eq!(proj_bal.absorbed_dof, n_u + n_t - 1);
        let pv = proj_bal.project_vector(&v)?;
        for u in 0..n_u {
            let s: f64 = (0..n_t).map(|t| pv[u * n_t + t]).sum();
            assert!(s.abs() < 1e-14);
        }
        for t in 0..n_t {
            let s: f64 = (0..n_u).map(|u| pv[u * n_t + t]).sum();
            assert!(s.abs() < 1e-14);
        }

        // 2. Disconnected 2-component weighted unbalanced graph with N < T (exercises swap_axes = true)
        let mut u2 = Vec::new();
        let mut t2 = Vec::new();
        let mut w2 = Vec::new();
        let mut v2 = Vec::new();
        // Component 1: units 0,1 x periods 0,1,2 (dropping (1, 2))
        for &(u, t) in &[(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)] {
            u2.push(u);
            t2.push(t);
            w2.push(1.0 + 0.3 * ((u + t) as f64));
            v2.push(1.7 * (u as f64) - 0.8 * (t as f64) + ((u + 2 * t) as f64).cos());
        }
        // Component 2: units 2,3 x periods 3,4,5
        for &(u, t) in &[(2, 3), (2, 4), (2, 5), (3, 3), (3, 4), (3, 5)] {
            u2.push(u);
            t2.push(t);
            w2.push(0.7 + 0.4 * ((u * t) as f64));
            v2.push(-0.5 * (u as f64) + 1.2 * (t as f64) + ((3 * u + t) as f64).sin());
        }
        let proj_disc = TwoWayFeProjector::new(4, 6, u2.clone(), t2.clone(), w2.clone())?;
        assert_eq!(proj_disc.n_components, 2);
        assert_eq!(proj_disc.absorbed_dof, 4 + 6 - 2);
        let pv2 = proj_disc.project_vector(&v2)?;
        // Check weighted orthogonality F^T W pv2 == 0 for every unit and every period
        for target_u in 0..4 {
            let s: f64 = (0..pv2.len())
                .filter(|&r| u2[r] == target_u)
                .map(|r| w2[r] * pv2[r])
                .sum();
            assert!(s.abs() < 1e-13);
        }
        for target_t in 0..6 {
            let s: f64 = (0..pv2.len())
                .filter(|&r| t2[r] == target_t)
                .map(|r| w2[r] * pv2[r])
                .sum();
            assert!(s.abs() < 1e-13);
        }

        // 3. Large minor dimension (> 512) weighted panel exercising JacobiPcg
        let n_big = 520;
        let t_big = 520;
        let mut ub = Vec::with_capacity(n_big * 3);
        let mut tb = Vec::with_capacity(n_big * 3);
        let mut wb = Vec::with_capacity(n_big * 3);
        let mut vb = Vec::with_capacity(n_big * 3);
        for i in 0..n_big {
            for offset in 0..4 {
                let t = (i + offset) % t_big;
                ub.push(i);
                tb.push(t);
                wb.push(1.0 + 0.1 * (offset as f64));
                vb.push(((i + 3 * t) as f64).sin());
            }
        }
        let proj_pcg = TwoWayFeProjector::new(n_big, t_big, ub.clone(), tb.clone(), wb.clone())?;
        let pvb = proj_pcg.project_vector(&vb)?;
        let mut max_orth_err = 0.0_f64;
        let mut u_orth = vec![0.0_f64; n_big];
        let mut t_orth = vec![0.0_f64; t_big];
        for r in 0..pvb.len() {
            u_orth[ub[r]] += wb[r] * pvb[r];
            t_orth[tb[r]] += wb[r] * pvb[r];
        }
        for &e in u_orth.iter().chain(t_orth.iter()) {
            max_orth_err = max_orth_err.max(e.abs());
        }
        assert!(max_orth_err < 1e-11);
        Ok(())
    }

    #[test]
    fn test_special_functions_1e12_precision() -> Result<()> {
        // Standard normal CDF & quantile oracle checks
        assert!((normal_cdf(0.0)? - 0.5).abs() < 1e-15);
        assert!((normal_cdf(1.959_963_984_540_054)? - 0.975).abs() < 1e-14);
        assert!((normal_cdf(-8.0)? - 6.220_960_574_271_82e-16).abs() < 1e-28);
        // Exact value via asymptotic series: -0.5*25^2 - ln(25) - 0.5*ln(2*pi) + ln(1 - 1/625 + ...)
        assert!((log_normal_cdf(-25.0) - (-316.639_408_008_020_2)).abs() < 1e-11);

        for &p in &[1e-12, 1e-6, 0.025, 0.25, 0.5, 0.975, 1.0 - 1e-9] {
            let z = normal_quantile(p)?;
            let p_back = normal_cdf(z)?;
            assert!((p_back - p).abs() <= 1e-13);
        }

        // Student-t CDF & quantile oracle checks
        assert!((student_t_cdf(2.228_138_851_964_938_5, 10.0)? - 0.975).abs() < 1e-12);
        assert!((student_t_cdf(1.812_461_122_810_733_5, 10.0)? - 0.95).abs() < 1e-12);
        for &df in &[1.0, 2.0, 5.0, 18.0, 150.0] {
            for &p in &[0.005, 0.025, 0.1, 0.5, 0.975, 0.995] {
                let q = student_t_quantile(p, df)?;
                let p_back = student_t_cdf(q, df)?;
                assert!((p_back - p).abs() < 1e-12);
            }
        }

        // Chi-square & F distribution oracle & round-trip checks
        assert!((chi_square_sf(9.487_729_036_781_154, 4)? - 0.05).abs() < 1e-12);
        for &df in &[1usize, 2, 4, 15] {
            for &p in &[0.01, 0.05, 0.5, 0.95, 0.99] {
                let q = chi_square_quantile(p, df)?;
                assert!((chi_square_cdf(q, df)? - p).abs() < 1e-12);
                assert!((chi_square_sf(q, df)? - (1.0 - p)).abs() < 1e-12);
            }
        }

        // Identity: if T ~ t_nu, P(|T| <= x) = F_{F(1, nu)}(x^2)
        for &nu in &[3.0, 10.0, 45.0] {
            let x = 1.85;
            let t_prob = 2.0 * student_t_cdf(x, nu)? - 1.0;
            let f_prob = f_cdf(x * x, 1.0, nu)?;
            assert!((t_prob - f_prob).abs() < 1e-13);
            let fq = f_quantile(f_prob, 1.0, nu)?;
            assert!((fq - x * x).abs() < 1e-12);
            assert!((f_sf(fq, 1.0, nu)? - (1.0 - f_prob)).abs() < 1e-12);
        }

        // Folded normal quantile check: Phi(c - t) - Phi(-c - t) == 1 - alpha
        for &t in &[0.0, 0.35, 1.8, 6.5] {
            let c = folded_normal_quantile(t, 0.05)?;
            let cov = normal_cdf(c - t)? - normal_cdf(-c - t)?;
            assert!((cov - 0.95).abs() < 1e-13);
        }

        // Truncated normal CDF in extreme right tail [10.0, 12.0] where naive Phi(a) == Phi(b) == 1.0
        let tn_mid = truncated_normal_cdf(10.1, 0.0, 1.0, 10.0, 12.0)?;
        // Verify against 4000-panel composite Simpson quadrature of exp(-0.5*(z^2 - 100)) on [10, 12]
        let simpson = |lo: f64, hi: f64| -> f64 {
            let n = 4000usize; // even
            let h = (hi - lo) / (n as f64);
            let f = |z: f64| (-0.5 * (z * z - 100.0)).exp();
            let mut s = f(lo) + f(hi);
            for k in 1..n {
                let w = if k % 2 == 0 { 2.0 } else { 4.0 };
                s += w * f(lo + (k as f64) * h);
            }
            s * h / 3.0
        };
        let exact_tn = simpson(10.0, 10.1) / simpson(10.0, 12.0);
        assert!((tn_mid - exact_tn).abs() < 1e-11);
        let tn_left = truncated_normal_cdf(-10.1, 0.0, 1.0, -12.0, -10.0)?;
        assert!((tn_left - (1.0 - tn_mid)).abs() < 1e-12);

        // Deep-tail truncated normal (|z| = 500) where z^2 - b^2 cancellation would lose ~6 digits
        // without the (b - z)*(b + z) identity: verify symmetry and exact exponential asymptotics.
        let tn_deep_r = truncated_normal_cdf(500.001, 0.0, 1.0, 500.0, 500.01)?;
        let tn_deep_l = truncated_normal_cdf(-500.001, 0.0, 1.0, -500.01, -500.0)?;
        assert!((tn_deep_r + tn_deep_l - 1.0).abs() < 1e-12);
        // On [500, 500.01], density ~ exp(-500*(z - 500)), so F(500.001) ~ (1 - exp(-0.5)) / (1 - exp(-5)).
        let approx_deep = (1.0 - (-0.5_f64).exp()) / (1.0 - (-5.0_f64).exp());
        assert!((tn_deep_r - approx_deep).abs() < 2e-5);

        // High-DOF chi-square survival function convergence (df = 10_000, z near a).
        let sf_hi = chi_square_sf(9990.0, 10_000)?;
        assert!(sf_hi > 0.5 && sf_hi < 0.55);
        Ok(())
    }
}
