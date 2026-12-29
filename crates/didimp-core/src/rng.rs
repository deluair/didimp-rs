//! Deterministic, zero-dependency pseudorandom number generators for
//! thread-count-invariant cluster bootstrap resampling and Monte Carlo cutoffs.
//!
//! Uses `SplitMix64` for state seeding and counter-keyed draw derivation alongside
//! `Xoshiro256StarStar` (Blackman & Vigna 2021) for fast high-quality variates,
//! plus exact standard-library samplers for Normal, Gamma (Marsaglia–Tsang),
//! Beta, Dirichlet, and Student-$t$ distributions.

use crate::error::{DidimpError, Result};

/// SplitMix64 generator used for seeding and deterministic per-draw substream keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Initializes a `SplitMix64` generator from a 64-bit seed.
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Advances state and returns the next 64-bit pseudorandom word.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Xoshiro256** pseudorandom number generator (256-bit state, period $2^{256} - 1$).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Xoshiro256StarStar {
    s: [u64; 4],
}

impl Xoshiro256StarStar {
    /// Creates a new `Xoshiro256StarStar` seeded via `SplitMix64`.
    pub fn seed_from_u64(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        // Guard against the degenerate all-zero state.
        if s == [0, 0, 0, 0] {
            Self {
                s: [
                    1,
                    0x9E37_79B9_7F4A_7C15,
                    0xBF58_476D_1CE4_E5B9,
                    0x94D0_49BB_1331_11EB,
                ],
            }
        } else {
            Self { s }
        }
    }

    /// Generates the next 64-bit pseudorandom unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Generates a uniform `f64` in $[0, 1)$ with 53 bits of significand precision.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    /// Generates a uniform `f64` strictly in $(0, 1)$ by mapping the midpoint of each grid interval.
    #[inline]
    pub fn next_open01(&mut self) -> f64 {
        (((self.next_u64() >> 11) as f64) + 0.5) * (1.0 / ((1_u64 << 53) as f64))
    }

    /// Unbiased uniform integer in `0..bound` using Lemire's rejection method.
    ///
    /// Returns `0` if `bound <= 1`.
    #[inline]
    pub fn gen_range_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        let b = bound as u64;
        let mut m = (self.next_u64() as u128) * (b as u128);
        let mut l = m as u64;
        if l < b {
            let threshold = b.wrapping_neg() % b;
            while l < threshold {
                m = (self.next_u64() as u128) * (b as u128);
                l = m as u64;
            }
        }
        (m >> 64) as usize
    }

    /// Draws an independent standard normal $\mathcal{N}(0, 1)$ variate via Marsaglia polar method.
    pub fn next_standard_normal(&mut self) -> f64 {
        loop {
            let u = 2.0 * self.next_f64() - 1.0;
            let v = 2.0 * self.next_f64() - 1.0;
            let s = u * u + v * v;
            if s > 0.0 && s < 1.0 {
                let scale = (-2.0 * s.ln() / s).sqrt();
                return u * scale;
            }
        }
    }

    /// Draws a normal $\mathcal{N}(\text{mean}, \text{sd}^2)$ variate.
    pub fn next_normal(&mut self, mean: f64, sd: f64) -> Result<f64> {
        if !mean.is_finite() || !sd.is_finite() || sd < 0.0 {
            return Err(DidimpError::InvalidConfiguration {
                parameter: "normal_params",
                reason: format!("invalid normal parameters: mean={mean}, sd={sd}"),
            });
        }
        Ok(mean + sd * self.next_standard_normal())
    }

    /// Draws a Gamma variate $\text{Gamma}(\text{shape}, \text{scale})$ using
    /// Marsaglia & Tsang (2000) with shape-boosting for $\text{shape} < 1$.
    pub fn next_gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        if !shape.is_finite() || shape <= 0.0 {
            return Err(DidimpError::InvalidConfiguration {
                parameter: "shape",
                reason: format!("Gamma shape must be finite and > 0, got {shape}"),
            });
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(DidimpError::InvalidConfiguration {
                parameter: "scale",
                reason: format!("Gamma scale must be finite and > 0, got {scale}"),
            });
        }
        if shape < 1.0 {
            let g = self.sample_gamma_ge_one(shape + 1.0);
            let u = self.next_open01();
            return Ok(g * u.powf(1.0 / shape) * scale);
        }
        Ok(self.sample_gamma_ge_one(shape) * scale)
    }

    fn sample_gamma_ge_one(&mut self, shape: f64) -> f64 {
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.next_standard_normal();
            let v_root = 1.0 + c * x;
            if v_root <= 0.0 {
                continue;
            }
            let v = v_root * v_root * v_root;
            let u = self.next_open01();
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return d * v;
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
                return d * v;
            }
        }
    }

    fn sample_log_gamma_unit_scale(&mut self, shape: f64) -> f64 {
        if shape < 1.0 {
            let g = self.sample_gamma_ge_one(shape + 1.0);
            let u = self.next_open01();
            g.ln() + u.ln() / shape
        } else {
            self.sample_gamma_ge_one(shape).ln()
        }
    }

    /// Draws a Beta variate $\text{Beta}(\alpha, \beta)$ via log-space Gamma variates
    /// (prevents underflow infinite loops when $\alpha, \beta \ll 1$).
    pub fn next_beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        if !alpha.is_finite() || alpha <= 0.0 || !beta.is_finite() || beta <= 0.0 {
            return Err(DidimpError::InvalidConfiguration {
                parameter: "beta_params",
                reason: format!("Beta parameters must be finite and > 0, got ({alpha}, {beta})"),
            });
        }
        let lx = self.sample_log_gamma_unit_scale(alpha);
        let ly = self.sample_log_gamma_unit_scale(beta);
        let m = lx.max(ly);
        let ex = (lx - m).exp();
        let ey = (ly - m).exp();
        Ok(ex / (ex + ey))
    }

    /// Draws a Dirichlet variate $\text{Dirichlet}(\alpha_1, \dots, \alpha_k)$ on the simplex
    /// via log-space Gamma variates with log-sum-exp normalization.
    pub fn next_dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        if alphas.is_empty() {
            return Err(DidimpError::EmptyInput {
                context: "Xoshiro256StarStar::next_dirichlet",
            });
        }
        for (idx, &a) in alphas.iter().enumerate() {
            if !a.is_finite() || a <= 0.0 {
                return Err(DidimpError::InvalidConfiguration {
                    parameter: "alphas",
                    reason: format!("Dirichlet alpha[{idx}] must be finite and > 0, got {a}"),
                });
            }
        }
        let mut logs = Vec::with_capacity(alphas.len());
        let mut max_log = f64::NEG_INFINITY;
        for &a in alphas {
            let lg = self.sample_log_gamma_unit_scale(a);
            if lg > max_log {
                max_log = lg;
            }
            logs.push(lg);
        }
        let mut draw = Vec::with_capacity(alphas.len());
        let mut sum = 0.0;
        for lg in logs {
            let ex = (lg - max_log).exp();
            sum += ex;
            draw.push(ex);
        }
        for x in &mut draw {
            *x /= sum;
        }
        Ok(draw)
    }

    /// Draws a Student-$t$ variate with `df > 0` degrees of freedom.
    pub fn next_student_t(&mut self, df: f64) -> Result<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(DidimpError::InvalidConfiguration {
                parameter: "df",
                reason: format!("Student-t df must be finite and > 0, got {df}"),
            });
        }
        let z = self.next_standard_normal();
        let log_chi2 = self.sample_log_gamma_unit_scale(0.5 * df) + std::f64::consts::LN_2;
        Ok(z * (0.5 * (df.ln() - log_chi2)).exp())
    }
}

/// Derives an independent, deterministic `Xoshiro256StarStar` substream for a given
/// `(base_seed, draw_index)` pair, ensuring identical bootstrap results regardless of thread count.
pub fn derive_draw_rng(base_seed: u64, draw_index: u64) -> Xoshiro256StarStar {
    let mixed = base_seed ^ draw_index.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut sm = SplitMix64::new(mixed);
    Xoshiro256StarStar::seed_from_u64(sm.next_u64())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rng_determinism_and_distribution_moments() -> Result<()> {
        let mut r1 = derive_draw_rng(12345, 7);
        let mut r2 = derive_draw_rng(12345, 7);
        let mut r3 = derive_draw_rng(12345, 8);
        for _ in 0..32 {
            let a = r1.next_u64();
            let b = r2.next_u64();
            assert_eq!(a, b);
        }
        assert_ne!(r1.next_u64(), r3.next_u64());

        let mut rng = Xoshiro256StarStar::seed_from_u64(2026);
        let n = 20_000;
        let mut norm_sum = 0.0;
        let mut gamma_sum = 0.0;
        let mut beta_sum = 0.0;
        for _ in 0..n {
            let u = rng.gen_range_usize(17);
            assert!(u < 17);
            norm_sum += rng.next_normal(2.5, 1.5)?;
            gamma_sum += rng.next_gamma(0.6, 2.0)?; // exercises shape < 1 boost
            beta_sum += rng.next_beta(2.0, 6.0)?;
            let dir = rng.next_dirichlet(&[1.5, 2.5, 4.0])?;
            assert_eq!(dir.len(), 3);
            assert!((dir.iter().sum::<f64>() - 1.0).abs() < 1e-14);
            let t_val = rng.next_student_t(5.0)?;
            assert!(t_val.is_finite());
        }
        assert!((norm_sum / (n as f64) - 2.5).abs() < 0.05);
        assert!((gamma_sum / (n as f64) - 1.2).abs() < 0.05);
        assert!((beta_sum / (n as f64) - 0.25).abs() < 0.02);
        Ok(())
    }
}
