# Mathematical Specification: `didimp-rs`

**Title:** Sun–Abraham Interaction-Weighted DiD, de Chaisemartin–D'Haultfoeuille $\text{DID}_M$ / $\text{DID}_\ell$, and Rambachan–Roth HonestDiD Sensitivity Analysis in Pure Base Rust  
**Crate Prefix:** `didimp` (`didimp-core`, `didimp-cli`)  
**Precision Standard:** IEEE-754 `f64` throughout; target parity tolerance $\le 10^{-9}$ against canonical econometric reference implementations (`fixest::sunab`, Stata `eventstudyinteract`, `DIDmultiplegt` / `DIDmultiplegtDYN`, `HonestDiD`).

---

## 1. Panel Data Model and Common Notation

Let a panel dataset consist of $M = |\Omega|$ observations indexed by unit-period pairs $(i, t) \in \Omega \subseteq \{1, \dots, N\} \times \mathcal{T}$, where:

- $i \in \{1, \dots, N\}$ indexes cross-sectional units (mapped internally to dense indices $0, \dots, N-1$).
- $t \in \mathcal{T} = \{t_0 < t_1 < \dots < t_{T-1}\} \subset \mathbb{Z}$ indexes strictly ordered calendar time periods ($T = |\mathcal{T}|$). Denote the dense period index by $s(t) \in \{0, \dots, T-1\}$.
- $Y_{it} \in \mathbb{R}$ is a finite scalar outcome.
- $D_{it} \in \mathbb{R}$ is the observed treatment status (binary $\{0,1\}$ for staggered adoption; binary or general discrete ordered $D_{it} \in \mathcal{D} \subset \mathbb{R}$ for non-staggered switching designs).
- $X_{it} \in \mathbb{R}^K$ ($K \ge 0$) is an optional vector of time-varying covariates.
- $w_{it} > 0$ is an optional positive observation weight (default $w_{it} = 1$).
- $c(i, t) \in \{1, \dots, G\}$ indexes variance-estimation clusters (default $c(i,t) = i$, so $G = N$; higher-level clustering such as state-level clustering is supported).

### 1.1 Panel Graph Structure and Exact Absorbed Degrees of Freedom

The observation index set $\Omega$ defines a bipartite graph $\mathcal{G} = (\mathcal{U} \sqcup \mathcal{T}, \Omega)$ with $|\mathcal{U}| = N$ unit vertices, $|\mathcal{T}| = T$ time vertices, and $M = |\Omega|$ edges. Let $C_{\text{comp}} \ge 1$ be the number of connected components of $\mathcal{G}$ (computed via breadth-first search in $O(N + T + M)$ time). The design matrix of unit and time fixed effects $F \in \mathbb{R}^{M \times (N+T)}$ has exact rank:

$$d_{\text{FE}} = \operatorname{rank}(F) = N + T - C_{\text{comp}}.$$

A panel is **balanced** if and only if $M = N \cdot T$ (which implies $C_{\text{comp}} = 1$ and $d_{\text{FE}} = N + T - 1$).

### 1.2 Treatment Timing Definitions

- **Staggered cohort ($E_i$, Sun & Abraham 2021):** Under absorbing binary treatment ($D_{it} \in \{0, 1\}$ and $D_{i,t} \ge D_{i,t'}$ for $t > t'$), each unit's cohort is
  $$E_i = \min \{t \in \mathcal{T}_i : D_{it} = 1\},$$
  with $E_i = +\infty$ for never-treated units ($D_{it} = 0$ for all $t \in \mathcal{T}_i$), where $\mathcal{T}_i = \{t : (i, t) \in \Omega\}$. Units with $E_i \le \min \mathcal{T}$ (treated in every period of the sample) are **always-treated**.
- **First switching period ($F_i$, de Chaisemartin & D'Haultfoeuille 2024):** Without requiring staggered adoption, let $t_{i,0} = \min \mathcal{T}_i$ be unit $i$'s initial observed period and $D_{i,0} = D_{i, t_{i,0}}$ its status-quo treatment. Define:
  $$F_i = \min \{t \in \mathcal{T}_i : t > t_{i,0} \text{ and } D_{it} \neq D_{i,0}\},$$
  with $F_i = +\infty$ if unit $i$ never switches away from $D_{i,0}$. For switchers ($F_i < \infty$), define the initial switching direction:
  $$S_i = \operatorname{sgn}(D_{i, F_i} - D_{i,0}) \in \{+1, -1\}.$$

---

## 2. Estimator 1: Sun & Abraham (2021) Interaction-Weighted (IW) Event-Study Estimator

Reference: Sun, L., & Abraham, S. (2021). *Estimating dynamic treatment effects in event studies with heterogeneous treatment effects*. Journal of Econometrics, 225(2), 175–199.

### 2.1 Target Estimand and Identification

For unit $i$ with potential outcomes $Y_{it}^{e}$ (if first treated at period $e$) and $Y_{it}^{\infty}$ (if never treated), the cohort-specific average treatment effect on the treated at relative period $\ell = t - e$ is:

$$\text{CATT}_{e, \ell} = \mathbb{E}\left[ Y_{i, e + \ell} - Y_{i, e + \ell}^{\infty} \mid E_i = e \right].$$

Under Cohort-Specific Parallel Trends (Assumption 1 of Sun & Abraham 2021) and No Anticipation (Assumption 2, or limited anticipation up to horizon $\ell_{\text{ref}}$), the interaction-weighted (IW) dynamic estimand at relative time $\ell$ over the set of treated cohorts $\mathcal{E}_\ell$ is:

$$\nu_\ell = \sum_{e \in \mathcal{E}_\ell} \Pr(E_i = e \mid E_i \in \mathcal{E}_\ell, t - E_i = \ell) \cdot \text{CATT}_{e, \ell}.$$

Unlike canonical two-way fixed-effects (TWFE) event-study regressions, which suffer from cross-period contamination weights under treatment effect heterogeneity across cohorts (Proposition 2 of Sun & Abraham 2021), the IW estimator has strictly non-negative convex weights summing to one at every relative period $\ell$ and zero contamination from other horizons $\ell' \neq \ell$.

### 2.2 Control Cohort Selection and Sample Construction

Let $\mathcal{E} = \{e < \infty : \exists i \text{ with } E_i = e \text{ and } e > t_{\min}\}$ be the set of non-always-treated adopting cohorts.

1. **Always-treated exclusion:** Units with $E_i \le t_{\min}$ (where $t_{\min} = \min \mathcal{T}$) are excluded from the estimation sample (matching Sun & Abraham 2021 Section 4.1 and `fixest::sunab`); their count is recorded in diagnostics.
2. **Control cohort set $C$:**
   - `ControlCohort::NeverTreated` (default when never-treated units exist): $C = \{\infty\}$. All periods $t \in \mathcal{T}$ are retained.
   - `ControlCohort::LastTreated` (used when no never-treated units exist or explicitly requested): $C = \{e_{\max}\}$ where $e_{\max} = \max \mathcal{E}$, and observations with $t \ge e_{\max}$ are dropped so the control cohort remains untreated throughout the retained sample.
3. **Reference period(s):** Exclude a reference relative period $\ell_{\text{ref}}$ (default $\ell_{\text{ref}} = -1$; optionally a user-specified set $\mathcal{L}_{\text{ref}}$).
4. **Estimable cohort-relative-time cells:** Let
   $$\mathcal{L}_{\text{est}} = \left\{ (e, \ell) : e \in \mathcal{E} \setminus C,\ \ell \notin \mathcal{L}_{\text{ref}},\ \exists (i, t) \in \Omega_{\text{est}} \text{ with } E_i = e,\ t - e = \ell \right\},$$
   ordered lexicographically by $(e, \ell)$, with cardinality $J = |\mathcal{L}_{\text{est}}|$.

### 2.3 Step 1: Saturated TWFE Regression via Exact FWL Projection

Estimate the saturated linear regression on the retained sample $\Omega_{\text{est}}$ ($M_{\text{est}} = |\Omega_{\text{est}}|$ observations, $N_{\text{est}}$ units, $T_{\text{est}}$ periods):

$$Y_{it} = \alpha_i + \lambda_t + \sum_{(e, \ell) \in \mathcal{L}_{\text{est}}} \delta_{e, \ell} \cdot \mathbf{1}\{E_i = e,\ t - E_i = \ell\} + X_{it}^\top \gamma + \varepsilon_{it}.$$

Stack the cohort-relative-time indicators and covariates into $Z \in \mathbb{R}^{M_{\text{est}} \times (J + K)}$, let $\theta = (\delta^\top, \gamma^\top)^\top \in \mathbb{R}^{J+K}$, and let $W = \operatorname{diag}(w_{it}) \in \mathbb{R}^{M_{\text{est}} \times M_{\text{est}}}$.

#### Exact Two-Way Fixed-Effects Projection ($M_{\text{FE}}$)

For any column vector $v \in \mathbb{R}^{M_{\text{est}}}$, the weighted least-squares fixed-effects projection $\tilde{v} = v - F \hat{\phi}$ minimizes

$$\min_{\alpha \in \mathbb{R}^{N_{\text{est}}},\ \lambda \in \mathbb{R}^{T_{\text{est}}}} \sum_{(i, t) \in \Omega_{\text{est}}} w_{it} \left( v_{it} - \alpha_i - \lambda_t \right)^2.$$

Define $W_{i\cdot} = \sum_{t:(i,t)\in\Omega_{\text{est}}} w_{it}$, $W_{\cdot t} = \sum_{i:(i,t)\in\Omega_{\text{est}}} w_{it}$, $D_N = \operatorname{diag}(W_{i\cdot})$, $D_T = \operatorname{diag}(W_{\cdot t})$, and the bipartite incidence-weight matrix $B \in \mathbb{R}^{N_{\text{est}} \times T_{\text{est}}}$ with $B_{it} = w_{it}\mathbf{1}\{(i,t)\in\Omega_{\text{est}}\}$.

1. **Balanced unweighted fast path** ($M_{\text{est}} = N_{\text{est}} T_{\text{est}}$ and $w_{it} \equiv c$):
   $$\tilde{v}_{it} = v_{it} - \bar{v}_{i\cdot} - \bar{v}_{\cdot t} + \bar{v}_{\cdot\cdot},$$
   computed with Neumaier compensated summation in $O(M_{\text{est}})$ time, exact to machine precision.
2. **General unbalanced / weighted exact Schur-complement path:**
   Assume without loss of generality $T_{\text{est}} \le N_{\text{est}}$ (otherwise swap the roles of units and periods so the reduced system always has dimension $d_{\min} = \min(N_{\text{est}}, T_{\text{est}})$).
   From the first-order condition in $\alpha_i$,
   $$\alpha_i(\lambda) = \frac{1}{W_{i\cdot}} \sum_{t: (i,t)\in\Omega_{\text{est}}} w_{it} (v_{it} - \lambda_t).$$
   Substituting into the normal equations for $\lambda$ yields the symmetric positive semidefinite **weighted graph Laplacian** Schur-complement system:
   $$S \lambda = r, \qquad S = D_T - B^\top D_N^{-1} B \in \mathbb{R}^{T_{\text{est}} \times T_{\text{est}}}, \qquad r = b_T - B^\top D_N^{-1} b_N,$$
   where $(b_T)_t = \sum_{i} w_{it} v_{it}$ and $(b_N)_i = \sum_{t} w_{it} v_{it}$.
   Because $S$ has a $C_{\text{comp}}$-dimensional nullspace spanned by component indicator vectors, we pin $\lambda_{t_c} = 0$ for one anchor period $t_c$ per connected component $c \in \{1, \dots, C_{\text{comp}}\}$. The resulting reduced matrix $S_{\text{red}} \in \mathbb{R}^{(T_{\text{est}} - C_{\text{comp}}) \times (T_{\text{est}} - C_{\text{comp}})}$ is **strictly symmetric positive definite**.
   - **Direct Cholesky regime ($T_{\text{est}} \le 512$):** Factor $S_{\text{red}} = L L^\top$ once in $O(T_{\text{est}}^3 / 3)$ flops (after assembling $S$ in $O(\sum_i T_i^2)$). Project ALL $1 + J + K$ columns $(Y, Z)$ simultaneously via forward/backward triangular solves in $O((1 + J + K) T_{\text{est}}^2)$ flops — achieving machine-precision ($< 10^{-14}$) orthogonality $F^\top W \tilde{v} = 0$ with zero iterative convergence error.
   - **Matrix-free Preconditioned Conjugate Gradient (PCG) regime ($T_{\text{est}} > 512$):** Apply $S x = D_T x - B^\top (D_N^{-1} (B x))$ in $O(M_{\text{est}})$ per iteration with Jacobi preconditioner $\operatorname{diag}(S_{\text{red}})^{-1}$, converging to $\|r^{(k)}\|_2 / \|r^{(0)}\|_2 \le 10^{-13}$.

#### Rank-Revealing QR Least Squares

Form the weighted demeaned matrices $\tilde{Y}_w = W^{1/2} \tilde{Y} \in \mathbb{R}^{M_{\text{est}}}$ and $\tilde{Z}_w = W^{1/2} \tilde{Z} \in \mathbb{R}^{M_{\text{est}} \times (J + K)}$.
Compute the **column-pivoted Householder QR decomposition**:

$$\tilde{Z}_w \Pi = Q R, \qquad Q \in \mathbb{R}^{M_{\text{est}} \times (J+K)},\quad R \in \mathbb{R}^{(J+K) \times (J+K)},$$

where $\Pi$ is a permutation matrix choosing the column with maximum remaining Euclidean norm at each step. Determine numerical rank $p$ as the largest index satisfying

$$|R_{jj}| > \tau = \max(M_{\text{est}}, J + K) \cdot \epsilon_{\text{mach}} \cdot |R_{00}|, \qquad \epsilon_{\text{mach}} = 2^{-52} \approx 2.22 \times 10^{-16}.$$

Columns $p, \dots, J+K-1$ in the pivoted order are flagged as collinear/dropped (never included in cohort-share denominators). On the $p$-dimensional estimable basis (let $\tilde{Z}_{w,1} = \tilde{Z}_w \Pi_1 = Q_1 R_{11}$):

$$\hat{\theta}_1 = R_{11}^{-1} Q_1^\top \tilde{Y}_w \in \mathbb{R}^{p}, \qquad \hat{e}_w = \tilde{Y}_w - \tilde{Z}_{w,1} \hat{\theta}_1 \in \mathbb{R}^{M_{\text{est}}}.$$

The bread matrix inverse is formed directly from $R_{11}^{-1}$ without squaring the condition number:

$$H = (\tilde{Z}_{w,1}^\top \tilde{Z}_{w,1})^{-1} = R_{11}^{-1} R_{11}^{-\top} \in \mathbb{R}^{p \times p}.$$

Note on conditioning: QR operates directly on $\tilde{Z}_w$ (condition number $\kappa$) rather than $\tilde{Z}_w^\top \tilde{Z}_w$ (condition number $\kappa^2$), preserving accuracy to $10^{-12}$–$10^{-14}$ even with many cohorts and covariates.

### 2.4 Step 2 & Step 3: Exact Cohort-Share Weights and IW Aggregation

For each target relative period $\ell \in \mathcal{L} = \{\ell_1 < \dots < \ell_L\}$ ($\ell \notin \mathcal{L}_{\text{ref}}$), let $\mathcal{E}_\ell \subseteq \mathcal{E} \setminus C$ be the set of non-collinear estimable cohorts observed at relative period $\ell$. Define the cohort-cell observation weight sums:

$$W_{e, \ell} = \sum_{(i, t) \in \Omega_{\text{est}}} w_{it} \mathbf{1}\{E_i = e,\ t - E_i = \ell\}, \qquad W_{\cdot, \ell} = \sum_{e \in \mathcal{E}_\ell} W_{e, \ell}.$$

The exact empirical cohort-share weights are:

$$\hat{w}_{e, \ell} = \frac{W_{e, \ell}}{W_{\cdot, \ell}}, \qquad \sum_{e \in \mathcal{E}_\ell} \hat{w}_{e, \ell} = 1.$$

The IW event-study estimator at horizon $\ell$ is:

$$\hat{\nu}_\ell = \sum_{e \in \mathcal{E}_\ell} \hat{w}_{e, \ell} \hat{\delta}_{e, \ell}.$$

Stacking all $L$ relative periods into the aggregation matrix $W_{\text{agg}} \in \mathbb{R}^{L \times p}$ (row $r$ places $\hat{w}_{e, \ell_r}$ in the column corresponding to $(e, \ell_r)$ and $0$ in all other cohort-relative-time and covariate columns):

$$\hat{\nu} = W_{\text{agg}} \hat{\theta}_1 \in \mathbb{R}^{L}.$$

#### Overall Post-Treatment ATT Aggregate

For post-treatment cells $\mathcal{L}_+ = \{(e, \ell) \in \mathcal{L}_{\text{est}}^{\text{non-collinear}} : \ell \ge 0\}$, `didimp-rs` computes two summary aggregates (matching `fixest::summary(..., agg = "att")` and equal-horizon averaging):

1. **Observation-weighted overall ATT (`att_overall`):**
   $$\widehat{\text{ATT}}_{\text{overall}} = \sum_{(e, \ell) \in \mathcal{L}_+} \frac{W_{e, \ell}}{W_+} \hat{\delta}_{e, \ell}, \qquad W_+ = \sum_{(e, \ell) \in \mathcal{L}_+} W_{e, \ell}.$$
2. **Equal-horizon post-treatment average (`att_equal_horizon`):**
   $$\widehat{\text{ATT}}_{\text{eq}} = \frac{1}{|\{\ell \in \mathcal{L} : \ell \ge 0\}|} \sum_{\ell \in \mathcal{L} : \ell \ge 0} \hat{\nu}_\ell.$$

### 2.5 Step 4: Cluster-Robust Variance-Covariance Estimation and Exact DOF Corrections

Partition $\Omega_{\text{est}}$ into $G$ non-empty clusters indexed by $g \in \{1, \dots, G\}$. For each cluster $g$, form the score vector in $\mathbb{R}^{p}$:

$$u_g = \sum_{(i, t) \in g} \tilde{z}_{w,1,it} \hat{e}_{w,it} = \sum_{(i, t) \in g} w_{it} \tilde{z}_{1,it} \hat{\varepsilon}_{it} \in \mathbb{R}^{p},$$

accumulated using compensated summation. Notice $\sum_{g=1}^G u_g = \tilde{Z}_{w,1}^\top \hat{e}_w = 0$ up to machine precision. Define the cluster-level regression influence vector for the $L$ event-study horizons:

$$\psi_g^{(\delta)} = W_{\text{agg}} H u_g \in \mathbb{R}^{L}.$$

We support **both** canonical variance estimators in the literature:

1. **Plug-in Cluster-Robust Variance (`VarianceMethod::PlugInCluster`, exact parity with `fixest::sunab(..., vcov = ~cluster)`):**
   Treats sample cohort shares $\hat{w}_{e,\ell}$ as fixed conditioning weights:
   $$\widehat{\Sigma}_{\hat{\nu}}^{\text{plug-in}} = c_{\text{dof}} \cdot W_{\text{agg}} H \left( \sum_{g=1}^{G} u_g u_g^\top \right) H W_{\text{agg}}^\top = c_{\text{dof}} \sum_{g=1}^{G} \psi_g^{(\delta)} \left(\psi_g^{(\delta)}\right)^\top \in \mathbb{R}^{L \times L}.$$

2. **Full Influence-Function Variance (`VarianceMethod::FullInfluenceFunction`, Sun & Abraham 2021 Proposition 6; exact parity with Stata `eventstudyinteract`):**
   Accounts for sampling uncertainty in the estimated cohort shares $\hat{w}_{e,\ell} = W_{e,\ell} / W_{\cdot,\ell}$. By a first-order Taylor expansion of $\hat{\nu}_\ell = \sum_e \hat{w}_{e,\ell} \hat{\delta}_{e,\ell}$:
   $$\hat{\nu}_\ell - \nu_\ell = \sum_{e \in \mathcal{E}_\ell} w_{e,\ell} (\hat{\delta}_{e,\ell} - \delta_{e,\ell}) + \frac{1}{W_{\cdot,\ell}} \sum_{g=1}^G \sum_{(i,t)\in g} w_{it} \mathbf{1}\{E_i \in \mathcal{E}_\ell,\ t - E_i = \ell\} \left(\delta_{E_i,\ell} - \nu_\ell\right) + o_p(G^{-1/2}).$$
   Define the cluster-level cohort-share influence component $\psi_g^{(w)} \in \mathbb{R}^L$:
   $$\psi_{g, \ell}^{(w)} = \frac{1}{W_{\cdot, \ell}} \sum_{(i, t) \in g} w_{it} \mathbf{1}\{E_i \in \mathcal{E}_\ell,\ t - E_i = \ell\} \left( \hat{\delta}_{E_i, \ell} - \hat{\nu}_\ell \right).$$
   Observe that $\sum_{g=1}^G \psi_{g, \ell}^{(w)} = \frac{1}{W_{\cdot,\ell}} \sum_{e \in \mathcal{E}_\ell} W_{e,\ell} (\hat{\delta}_{e,\ell} - \hat{\nu}_\ell) = 0$ identically, and under homogeneous cohort effects ($\hat{\delta}_{e,\ell} = \hat{\nu}_\ell$ for all $e$) $\psi_g^{(w)} \equiv 0$. Combining both components yields $\psi_g = \psi_g^{(\delta)} + \psi_g^{(w)} \in \mathbb{R}^L$ and:
   $$\widehat{\Sigma}_{\hat{\nu}}^{\text{SA}} = c_{\text{dof}} \sum_{g=1}^{G} \psi_g \psi_g^\top \in \mathbb{R}^{L \times L}.$$
   The exact same total influence vector applies to $\widehat{\text{ATT}}_{\text{overall}}$ (using $W_+$ and $\hat{\delta}_{E_i,\ell} - \widehat{\text{ATT}}_{\text{overall}}$ over $\ell \ge 0$).

#### Exact Small-Sample Degrees-of-Freedom Adjustments (`DofAdjustment`)

Let $d_{\text{FE, nested}}$ denote the number of fixed-effect parameters nested inside clusters (for standard unit-level or state-level clustering where each unit belongs to a single cluster, unit FEs are nested and $d_{\text{FE, non-nested}} = T_{\text{est}} - C_{\text{comp}}$; if time FEs are also nested inside clusters, $d_{\text{FE, non-nested}} = 0$; if neither is nested, $d_{\text{FE, non-nested}} = d_{\text{FE}}$).

| Variant | Scaling Factor $c_{\text{dof}}$ | Reference Convention |
|---|---|---|
| `NestedSmallSample` (default) | $\dfrac{G}{G - 1} \cdot \dfrac{M_{\text{est}} - 1}{M_{\text{est}} - (p + d_{\text{FE, non-nested}})}$ | `fixest` default (`ssc(adj=TRUE, fixef.K="nested", cluster.adj=TRUE)`), Stata `reghdfe` |
| `FullSmallSample` | $\dfrac{G}{G - 1} \cdot \dfrac{M_{\text{est}} - 1}{M_{\text{est}} - (p + d_{\text{FE}})}$ | `fixest` with `fixef.K="full"` |
| `ClusterOnly` | $\dfrac{G}{G - 1}$ | Liang–Zeger small-cluster factor |
| `Asymptotic` | $1$ | Unadjusted asymptotic sandwich |

Require $G \ge 2$ and $M_{\text{est}} > p + d_{\text{FE, non-nested}}$ (or $p + d_{\text{FE}}$ under `FullSmallSample`); otherwise return `DidimpError::InsufficientDegreesOfFreedom`. Standard errors are $\widehat{\text{SE}}(\hat{\nu}_\ell) = \sqrt{(\widehat{\Sigma}_{\hat{\nu}})_{\ell,\ell}}$. Two-sided $p$-values and $(1-\alpha)$ confidence intervals use Student-$t_{G-1}$ critical values (default, matching `fixest` / Stata) or standard normal $z_{1-\alpha/2}$ when configured.

### 2.6 Edge Cases and Algorithmic Complexity (Sun & Abraham)

- **No never-treated units:** Automatically falls back to `LastTreated` only when configured via `ControlCohort::Auto`; if `NeverTreated` is explicitly required, returns `DidimpError::NoControlCohort`.
- **Non-staggered treatment input:** Validated upfront; if any unit has $D_{i,t} < D_{i,t'}$ for $t > t'$ or $D_{it} \notin \{0, 1\}$, returns `DidimpError::NonStaggeredTreatment` (directing users to `dcdh`).
- **Single-observation or collinear $(e, \ell)$ cells:** Detected via column-pivoted QR rank criterion; excluded cleanly from $\mathcal{E}_\ell$ and reported in `dropped_cells`.
- **Complexity:**
  - Schur FE projection: $O(\sum_i T_i^2 + T_{\text{est}}^3 + (J + K) M_{\text{est}})$ for $T_{\text{est}} \le 512$, or $O(M_{\text{est}})$ for balanced unweighted panels.
  - Column-pivoted Householder QR: $O(M_{\text{est}} (J + K)^2)$.
  - CRVE / IF variance: $O(M_{\text{est}} p + G L^2 + L p^2)$.
  - Memory: $O(M_{\text{est}} (J + K) + T_{\text{est}}^2)$.

---

## 3. Estimator 2: de Chaisemartin & D'Haultfoeuille (2020, AER; 2024, REStat) — $\text{DID}_M$, $\text{DID}_\ell$, and Placebos

References:
- de Chaisemartin, C., & D'Haultfoeuille, X. (2020). *Two-Way Fixed Effects Estimators with Heterogeneous Treatment Effects*. American Economic Review, 110(9), 2964–2996.
- de Chaisemartin, C., & D'Haultfoeuille, X. (2024). *Difference-in-Differences Estimators of Intertemporal Treatment Effects*. Review of Economics and Statistics (forthcoming / early access, `DIDmultiplegtDYN`).

Unlike Sun & Abraham (2021), de Chaisemartin & D'Haultfoeuille's estimators **do not require staggered adoption**: treatment may switch ON ($D$ increases), switch OFF ($D$ decreases), oscillate repeatedly, and take binary or discrete multi-valued dosage levels $D_{it} \in \mathcal{D} \subset \mathbb{R}$.

### 3.1 Instantaneous Switcher Estimator $\text{DID}_M$ (dCDH 2020, Theorem 4)

For consecutive calendar periods $(t_{s-1}, t_s)$ ($s = 1, \dots, T-1$) — enforcing strictly consecutive time spacing when `require_consecutive_periods = true` or ordered observed periods otherwise — consider all units $i$ observed at both $t_{s-1}$ and $t_s$. Let:

$$\Delta Y_{i,s} = Y_{i, t_s} - Y_{i, t_{s-1}}, \qquad \Delta D_{i,s} = D_{i, t_s} - D_{i, t_{s-1}}, \qquad w_{i,s} = w_{i, t_s}.$$

For each baseline treatment level $d \in \mathcal{D}$ observed at $t_{s-1}$, partition units with $D_{i, t_{s-1}} = d$ into three disjoint sets:

1. **Joiners (switchers-in):** $S_{+, d, s} = \{i : D_{i, t_{s-1}} = d,\ D_{i, t_s} > d\}$, with total weight $N_{+, d, s} = \sum_{i \in S_{+, d, s}} w_{i,s}$.
2. **Leavers (switchers-out):** $S_{-, d, s} = \{i : D_{i, t_{s-1}} = d,\ D_{i, t_s} < d\}$, with total weight $N_{-, d, s} = \sum_{i \in S_{-, d, s}} w_{i,s}$.
3. **Stayers (stable controls):** $S_{0, d, s} = \{i : D_{i, t_{s-1}} = d,\ D_{i, t_s} = d\}$, with total weight $N_{0, d, s} = \sum_{i \in S_{0, d, s}} w_{i,s}$.

A cell $(d, s)$ is valid for joiners iff $N_{+, d, s} > 0$ and $N_{0, d, s} > 0$; valid for leavers iff $N_{-, d, s} > 0$ and $N_{0, d, s} > 0$. Define the cell-weighted average outcome changes:

$$\overline{\Delta Y}_{0, d, s} = \frac{1}{N_{0, d, s}} \sum_{i \in S_{0, d, s}} w_{i,s} \Delta Y_{i,s}, \quad \overline{\Delta Y}_{+, d, s} = \frac{1}{N_{+, d, s}} \sum_{i \in S_{+, d, s}} w_{i,s} \Delta Y_{i,s}, \quad \overline{\Delta Y}_{-, d, s} = \frac{1}{N_{-, d, s}} \sum_{i \in S_{-, d, s}} w_{i,s} \Delta Y_{i,s}.$$

Define the joiner-only ($\text{DID}_M^+$), leaver-only ($\text{DID}_M^-$), and combined ($\text{DID}_M$) estimators for general discrete treatment (dCDH 2020 Web Appendix Section 3.1):

$$U_+ = \sum_{s, d:\ N_{+,d,s}>0,\ N_{0,d,s}>0} N_{+, d, s} \left(\overline{\Delta Y}_{+, d, s} - \overline{\Delta Y}_{0, d, s}\right), \qquad V_+ = \sum_{s, d:\ N_{+,d,s}>0,\ N_{0,d,s}>0} \sum_{i \in S_{+, d, s}} w_{i,s} (D_{i, t_s} - d),$$

$$U_- = \sum_{s, d:\ N_{-,d,s}>0,\ N_{0,d,s}>0} N_{-, d, s} \left(\overline{\Delta Y}_{0, d, s} - \overline{\Delta Y}_{-, d, s}\right), \qquad V_- = \sum_{s, d:\ N_{-,d,s}>0,\ N_{0,d,s}>0} \sum_{i \in S_{-, d, s}} w_{i,s} (d - D_{i, t_s}),$$

$$\widehat{\text{DID}}_M^+ = \frac{U_+}{V_+}, \qquad \widehat{\text{DID}}_M^- = \frac{U_-}{V_-}, \qquad \widehat{\text{DID}}_M = \frac{U_+ + U_-}{V_+ + V_-}.$$

**Binary-treatment specialization ($D_{it} \in \{0, 1\}$):** When $D_{it} \in \{0,1\}$, $D_{i,t_s} - d = 1$ for joiners ($d=0 \to 1$) and $d - D_{i,t_s} = 1$ for leavers ($d=1 \to 0$), so $V_+ = \sum_s N_{+,0,s}\mathbf{1}\{N_{0,0,s}>0\}$, $V_- = \sum_s N_{-,1,s}\mathbf{1}\{N_{0,1,s}>0\}$, $N_S = V_+ + V_-$, and $\widehat{\text{DID}}_M$ reduces identically to Theorem 4 of dCDH (2020):

$$\widehat{\text{DID}}_M = \frac{1}{N_S} \sum_{s=1}^{T-1} \left[ N_{+,0,s}\mathbf{1}\{N_{0,0,s}>0\} \left(\overline{\Delta Y}_{+,0,s} - \overline{\Delta Y}_{0,0,s}\right) + N_{-,1,s}\mathbf{1}\{N_{0,1,s}>0\} \left(\overline{\Delta Y}_{0,1,s} - \overline{\Delta Y}_{-,1,s}\right) \right].$$

### 3.2 Instantaneous Placebo Estimator $\text{DID}_M^{\text{pl}}$ (dCDH 2020, Section 4.3)

For $s = 2, \dots, T-1$ (requiring observations at $t_{s-2}, t_{s-1}, t_s$), restrict to units with stable lagged treatment $D_{i, t_{s-2}} = D_{i, t_{s-1}} = d$:

$$S_{+, d, s}^{\text{pl}} = \{i : D_{i, t_{s-2}} = D_{i, t_{s-1}} = d,\ D_{i, t_s} > d\},$$
$$S_{-, d, s}^{\text{pl}} = \{i : D_{i, t_{s-2}} = D_{i, t_{s-1}} = d,\ D_{i, t_s} < d\},$$
$$S_{0, d, s}^{\text{pl}} = \{i : D_{i, t_{s-2}} = D_{i, t_{s-1}} = D_{i, t_s} = d\}.$$

Replacing $\Delta Y_{i,s}$ with the lagged outcome difference $\Delta Y_{i,s-1} = Y_{i, t_{s-1}} - Y_{i, t_{s-2}}$ (with observation weight $w_{i, t_s}$):

$$\widehat{\text{DID}}_M^{\text{pl}} = \frac{U_+^{\text{pl}} + U_-^{\text{pl}}}{V_+^{\text{pl}} + V_-^{\text{pl}}},$$

where $U_\pm^{\text{pl}}$ and $V_\pm^{\text{pl}}$ mirror $U_\pm$ and $V_\pm$ on $S_{\pm, d, s}^{\text{pl}}, S_{0, d, s}^{\text{pl}}$ using $\Delta Y_{i, s-1}$. Under parallel trends prior to switching, $\mathbb{E}[\widehat{\text{DID}}_M^{\text{pl}}] = 0$.

### 3.3 Multi-Period Dynamic Event-Study Estimators $\text{DID}_\ell$ and Placebos $\text{DID}_\ell^{\text{pl}}$ (dCDH 2024, REStat)

Let each unit $i$ have initial observed period index $s_{i,0}$, status-quo treatment $D_{i,0} = D_{i, t_{s_{i,0}}}$, first switching period index $f_i = \min \{s > s_{i,0} : D_{i, t_s} \neq D_{i,0}\}$ (with $f_i = \infty$ if unit $i$ never switches), and switching sign $S_i = \operatorname{sgn}(D_{i, t_{f_i}} - D_{i,0}) \in \{+1, -1\}$. Post-switch treatment $D_{i, t_s}$ for $s > f_i$ is completely unrestricted (may revert to status quo or change further).

#### Dynamic Horizon Effects $\text{DID}_\ell$ ($\ell = 1, \dots, L_{\text{post}}$)

Note the indexing convention: horizon $\ell \ge 1$ compares $f_i - 1 + \ell$ against baseline $f_i - 1$, corresponding to **event time** $k = \ell - 1 \ge 0$ (so $\ell = 1 \iff k = 0$ is the initial switching period $f_i$, and $k = -1$ at $f_i - 1$ is the omitted reference period).

For a given horizon $\ell \ge 1$ and cell $(d, f)$ ($d \in \mathcal{D}$, $f \in \{1, \dots, T - \ell\}$):

- **Valid switchers:**
  $$\mathcal{S}_{d, f, \ell} = \{i : D_{i,0} = d,\ f_i = f,\ \text{unit } i \text{ observed at } f - 1 \text{ and } f - 1 + \ell\},$$
  with unit weight $w_i$ (defined as $w_{i, t_{f - 1 + \ell}}$; equal to $1$ in unweighted panels).
- **Not-yet-switched controls sharing status-quo $d$:**
  $$\mathcal{C}_{d, f, \ell} = \{i' : D_{i', 0} = d,\ f_{i'} > f - 1 + \ell,\ \text{unit } i' \text{ observed at } f - 1 \text{ and } f - 1 + \ell\},$$
  with total control weight $N_{d, f, \ell}^0 = \sum_{i' \in \mathcal{C}_{d, f, \ell}} w_{i'}$.

A cell $(d, f)$ is valid iff $|\mathcal{S}_{d, f, \ell}| > 0$ and $N_{d, f, \ell}^0 > 0$. Let $\mathcal{S}_\ell = \bigcup_{(d, f)\text{ valid}} \mathcal{S}_{d, f, \ell}$ and $N_\ell = \sum_{i \in \mathcal{S}_\ell} w_i$.

For each valid switcher $i \in \mathcal{S}_{d, f, \ell}$, define the long-difference outcome $\Delta_\ell Y_i = Y_{i, t_{f - 1 + \ell}} - Y_{i, t_{f - 1}}$, the control average $\overline{\Delta_\ell Y}_{d, f, \ell}^0 = (N_{d, f, \ell}^0)^{-1} \sum_{i' \in \mathcal{C}_{d, f, \ell}} w_{i'} (Y_{i', t_{f - 1 + \ell}} - Y_{i', t_{f - 1}})$, and the unit-level contrast:

$$\text{DID}_{i, \ell} = S_i \left( \Delta_\ell Y_i - \overline{\Delta_\ell Y}_{d, f, \ell}^0 \right).$$

The multi-period reduced-form (intent-to-treat) dynamic estimator is:

$$\widehat{\text{DID}}_\ell = \frac{1}{N_\ell} \sum_{i \in \mathcal{S}_\ell} w_i \cdot \text{DID}_{i, \ell}.$$

To normalize by the actual treatment path (dCDH 2024 Section 3.2), define the average instantaneous dose change at horizon $\ell$ and cumulative dose change across $m = 1, \dots, \ell$:

$$\overline{\delta^D}_\ell = \frac{1}{N_\ell} \sum_{i \in \mathcal{S}_\ell} w_i S_i \left(D_{i, t_{f_i - 1 + \ell}} - D_{i,0}\right), \qquad \overline{\Delta^D}_\ell = \frac{1}{N_\ell} \sum_{i \in \mathcal{S}_\ell} w_i \sum_{m=1}^{\ell} S_i \left(D_{i, t_{f_i - 1 + m}} - D_{i,0}\right),$$

yielding the cumulative-dose normalized effect $\widehat{\text{DID}}_\ell^{\text{norm}} = \widehat{\text{DID}}_\ell / \overline{\Delta^D}_\ell$ (when $\overline{\Delta^D}_\ell > 0$).

#### Multi-Horizon Dynamic Placebos $\text{DID}_\ell^{\text{pl}}$ ($\ell = 1, \dots, L_{\text{pl}}$)

Following dCDH (2024, Section 3.3, Eq. (6) / `DIDmultiplegtDYN`), placebo horizon $\ell \ge 1$ tests parallel trends between $f_i - 1 - \ell$ and the baseline $f_i - 1$, corresponding to **event time** $k = -1 - \ell \le -2$ (normalized relative to $k = -1$):

- Valid placebo switchers $\mathcal{S}_{d, f, \ell}^{\text{pl}}$ satisfy $D_{i,0} = d$, $f_i = f$, $f - 1 - \ell \ge s_{i,0}$, unit $i$ observed at $f - 1 - \ell$ and $f - 1$, and (by default matching `DIDmultiplegtDYN` `same_switchers_pl`) $i$ also has a valid forward horizon $\ell$ or at minimum $f + \ell - 1 < T$ so the control group matches $\mathcal{C}_{d, f, \ell}$:
  $$\mathcal{C}_{d, f, \ell}^{\text{pl}} = \{i' : D_{i', 0} = d,\ f_{i'} > f - 1 + \ell,\ \text{unit } i' \text{ observed at } f - 1 - \ell \text{ and } f - 1\}$$
  (with configurable option `StrictControlMatch` requiring $f_{i'} > f - 1 + \ell$ as in `DIDmultiplegtDYN`, vs `PreSwitchControl` requiring $f_{i'} > f - 1$).
- Using the baseline-anchored difference $\Delta_{-\ell} Y_i = Y_{i, t_{f - 1 - \ell}} - Y_{i, t_{f - 1}}$:
  $$\text{DID}_{i, \ell}^{\text{pl}} = S_i \left( \Delta_{-\ell} Y_i - \overline{\Delta_{-\ell} Y}_{d, f, \ell}^{0,\text{pl}} \right), \qquad \widehat{\text{DID}}_\ell^{\text{pl}} = \frac{1}{N_\ell^{\text{pl}}} \sum_{i \in \mathcal{S}_\ell^{\text{pl}}} w_i \cdot \text{DID}_{i, \ell}^{\text{pl}}.$$

**Sign convention note (critical for HonestDiD integration):** Because $\Delta_{-\ell} Y_i = Y_{i, f_i - 1 - \ell} - Y_{i, f_i - 1}$ is anchored at $f_i - 1$ (identical to $\Delta_\ell Y_i = Y_{i, f_i - 1 + \ell} - Y_{i, f_i - 1}$), the chronologically ordered vector

$$\hat{\beta}_{\text{dCDH}} = \left(\widehat{\text{DID}}_{L_{\text{pl}}}^{\text{pl}},\ \dots,\ \widehat{\text{DID}}_1^{\text{pl}},\ \widehat{\text{DID}}_1,\ \dots,\ \widehat{\text{DID}}_{L_{\text{post}}}\right)^\top \in \mathbb{R}^{L_{\text{pl}} + L_{\text{post}}}$$

has exact omitted baseline $\delta_0 = 0$ at $k = -1$ ($f_i - 1$), feeding directly into Rambachan & Roth's HonestDiD (§4) without sign flipping. In contrast, the single-period $\text{DID}_M^{\text{pl}}$ of dCDH (2020) uses the forward lagged first difference $Y_{t-1} - Y_{t-2}$.

### 3.4 Inference: Analytical Influence Function AND Parallelized Cluster Bootstrap

#### 3.4.1 Exact Analytical Cluster-Robust Influence Function

Because $\widehat{\text{DID}}_M$, $\widehat{\text{DID}}_M^{\text{pl}}$, $\widehat{\text{DID}}_\ell$, and $\widehat{\text{DID}}_\ell^{\text{pl}}$ are smooth ratios of empirical cluster sums, their exact first-order influence functions exist in closed form (dCDH 2024 Theorem 2):

1. **For $\widehat{\text{DID}}_M = U / V$ (with $U = U_+ + U_-$, $V = V_+ + V_-$):**
   For each valid cell $(d, s)$ with $N_{0, d, s} > 0$, accumulate unit-level contributions $u_i^{\text{M}}$:
   - If $i \in S_{+, d, s}$:
     $$u_i^{\text{M}} \mathrel{+}= \frac{w_{i,s}}{V} \left[ \left(\Delta Y_{i,s} - \overline{\Delta Y}_{0, d, s}\right) - \widehat{\text{DID}}_M \cdot (D_{i, t_s} - d) \right].$$
   - If $i \in S_{-, d, s}$:
     $$u_i^{\text{M}} \mathrel{+}= \frac{w_{i,s}}{V} \left[ \left(\overline{\Delta Y}_{0, d, s} - \Delta Y_{i,s}\right) - \widehat{\text{DID}}_M \cdot (d - D_{i, t_s}) \right].$$
   - If $i \in S_{0, d, s}$:
     $$u_i^{\text{M}} \mathrel{+}= \frac{w_{i,s}}{V} \cdot \frac{N_{-, d, s} \mathbf{1}\{N_{-,d,s}>0\} - N_{+, d, s} \mathbf{1}\{N_{+,d,s}>0\}}{N_{0, d, s}} \left( \Delta Y_{i,s} - \overline{\Delta Y}_{0, d, s} \right).$$
   By construction, $\sum_{i=1}^N u_i^{\text{M}} = 0$ identically. The identical formula applies to $\widehat{\text{DID}}_M^{\text{pl}}$ using $\Delta Y_{i, s-1}$ and $S_{\pm, d, s}^{\text{pl}}, S_{0, d, s}^{\text{pl}}$.

2. **For $\widehat{\text{DID}}_\ell$ (and identically $\widehat{\text{DID}}_\ell^{\text{pl}}$ with $\Delta_{-\ell} Y$):**
   For each valid cell $(d, f)$, let $\tilde{N}_{d, f, \ell}^S = \sum_{i \in \mathcal{S}_{d, f, \ell}} w_i S_i$. Accumulate unit-level contributions $u_{i, \ell}$:
   - If $i \in \mathcal{S}_{d, f, \ell}$:
     $$u_{i, \ell} \mathrel{+}= \frac{w_i}{N_\ell} \left( \text{DID}_{i, \ell} - \widehat{\text{DID}}_\ell \right).$$
   - If $i \in \mathcal{C}_{d, f, \ell}$:
     $$u_{i, \ell} \mathrel{+}= -\frac{w_i}{N_\ell} \cdot \frac{\tilde{N}_{d, f, \ell}^S}{N_{d, f, \ell}^0} \left( \Delta_\ell Y_{i, f} - \overline{\Delta_\ell Y}_{d, f, \ell}^0 \right).$$
   Again, $\sum_{i=1}^N u_{i, \ell} = 0$ identically.

Aggregating unit influence vectors $u_i \in \mathbb{R}^{Q}$ ($Q = L_{\text{pl}} + L_{\text{post}}$ for the dynamic vector, or scalar for $\text{DID}_M$) within clusters $g \in \{1, \dots, G\}$ via $\psi_g = \sum_{i \in g} u_i$:

$$\widehat{\Sigma}_{\text{dCDH}}^{\text{IF}} = c_{\text{cl}} \sum_{g=1}^{G} \psi_g \psi_g^\top, \qquad c_{\text{cl}} = \begin{cases} \dfrac{G}{G - 1} & \text{(small-cluster adjusted, default)} \\[6pt] 1 & \text{(asymptotic)} \end{cases}$$

#### 3.4.2 Deterministic Multi-Core Cluster Pairs Bootstrap

For $b = 1, \dots, B$ bootstrap draws (parallelized via `std::thread::scope`):

1. Seed draw $b$ deterministically via `SplitMix64(base_seed ^ (b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))` so results are **bit-for-bit invariant** to thread count.
2. Sample $G$ cluster indices uniformly with replacement using Lemire's unbiased integer sampling, producing integer cluster multiplicities $m^{(b)} = (m_1^{(b)}, \dots, m_G^{(b)}) \in \mathbb{Z}_{\ge 0}^G$ with $\sum_{g=1}^G m_g^{(b)} = G$.
3. Evaluate $\hat{\theta}^{(b)}$ directly using scaled weights $w_{it}^{(b)} = m_{c(i,t)}^{(b)} \cdot w_{it}$ in a single zero-copy pass over pre-indexed panel arrays.
4. For any draw where a coordinate's denominator vanishes (zero valid switchers or controls in that draw), mark that coordinate unavailable for draw $b$ and record `n_valid_draws`.
5. Compute the joint bootstrap covariance matrix $\widehat{\Sigma}_{\text{boot}}$ over valid draws via two-pass compensated summation (or Welford's algorithm):
   $$\widehat{\Sigma}_{\text{boot}, jk} = \frac{1}{B_{jk} - 1} \sum_{b \in \mathcal{B}_{jk}} \left(\hat{\theta}_j^{(b)} - \bar{\theta}_j\right)\left(\hat{\theta}_k^{(b)} - \bar{\theta}_k\right),$$
   alongside standard errors $\sqrt{\widehat{\Sigma}_{\text{boot}, jj}}$, normal CIs, and empirical percentile CIs $[q_{\alpha/2}, q_{1-\alpha/2}]$.

#### 3.4.3 Joint Pre-Trend Placebo Test

Given the placebo subvector $\hat{\beta}_{\text{pl}} = (\widehat{\text{DID}}_{L_{\text{pl}}}^{\text{pl}}, \dots, \widehat{\text{DID}}_1^{\text{pl}})^\top \in \mathbb{R}^{L_{\text{pl}}}$ and its covariance submatrix $\widehat{\Sigma}_{\text{pl}} \in \mathbb{R}^{L_{\text{pl}} \times L_{\text{pl}}}$ (invertible via Cholesky / pivoted LDLT), the joint Wald statistic for $H_0: \beta_{\text{pl}} = 0$ is:

$$W_{\text{pl}} = \hat{\beta}_{\text{pl}}^\top \widehat{\Sigma}_{\text{pl}}^{-1} \hat{\beta}_{\text{pl}} \overset{d}{\longrightarrow} \chi^2_{L_{\text{pl}}}, \qquad p_{\text{pl}} = 1 - F_{\chi^2_{L_{\text{pl}}}}(W_{\text{pl}}).$$

### 3.5 Edge Cases and Algorithmic Complexity (dCDH)

- **Zero matched switchers:** If $V_+ + V_- = 0$ (no switcher has a valid stayer control with matching $d$), return `DidimpError::NoValidSwitchers`.
- **Floating-point treatment levels:** Continuous/float $D_{it}$ are quantized with configurable tolerance (default exact bit/integer rounding or `treatment_tol = 1e-12`) to form clean discrete level keys.
- **Unbalanced panels & gaps:** Each pair $(t_{s-1}, t_s)$ or $(f_i - 1, f_i - 1 + \ell)$ checks that BOTH endpoints exist for each unit before entering switcher or control sums.
- **Complexity:**
  - Single-pass point estimation ($\text{DID}_M$, $\text{DID}_M^{\text{pl}}$, all $\text{DID}_\ell$, $\text{DID}_\ell^{\text{pl}}$): $O(M + N \cdot (L_{\text{post}} + L_{\text{pl}}))$.
  - Analytical IF variance: $O(M + N \cdot (L_{\text{post}} + L_{\text{pl}}) + G (L_{\text{post}} + L_{\text{pl}})^2)$.
  - Cluster bootstrap ($B$ draws on $P$ cores): $O\left(\frac{B}{P} (M + N (L_{\text{post}} + L_{\text{pl}}))\right)$.

---

## 4. Estimator 3: Rambachan & Roth (2023) HonestDiD Sensitivity Analysis

Reference: Rambachan, A., & Roth, J. (2023). *A More Credible Approach to Parallel Trends*. Review of Economic Studies, 90(5), 2555–2591.

### 4.1 Event-Study Setup and Decomposition

Take as input an estimated event-study coefficient vector $\hat{\beta}$ and its positive semidefinite asymptotic covariance matrix $\widehat{\Sigma}$ (produced by Sun & Abraham §2, dCDH §3, or any external event-study estimator):

$$\hat{\beta} = \begin{pmatrix} \hat{\beta}_{\text{pre}} \\ \hat{\beta}_{\text{post}} \end{pmatrix} \in \mathbb{R}^{\underline{T} + \bar{T}}, \qquad \widehat{\Sigma} = \begin{pmatrix} \widehat{\Sigma}_{\text{pre}} & \widehat{\Sigma}_{\text{pre,post}} \\ \widehat{\Sigma}_{\text{post,pre}} & \widehat{\Sigma}_{\text{post}} \end{pmatrix} \in \mathbb{R}^{(\underline{T}+\bar{T}) \times (\underline{T}+\bar{T})},$$

where $\underline{T} \ge 1$ is the number of pre-treatment periods indexed $t \in \{-\underline{T}, \dots, -1\}$, period $t = 0$ is the omitted normalized reference period with $\delta_0 \equiv 0$, and $\bar{T} \ge 1$ is the number of post-treatment periods indexed $t \in \{1, \dots, \bar{T}\}$. (In $-1$-normalized event studies where treatment begins at $k=0$, RR's $t=0$ corresponds to $k=-1$, RR's $t = -\underline{T}, \dots, -1$ correspond to $k = -\underline{T}-1, \dots, -2$, and RR's $t = 1, \dots, \bar{T}$ correspond to $k = 0, \dots, \bar{T}-1$.)

Under the asymptotic normal model $\hat{\beta} \sim \mathcal{N}(\beta, \Sigma)$:

$$\beta = \begin{pmatrix} \beta_{\text{pre}} \\ \beta_{\text{post}} \end{pmatrix} = \begin{pmatrix} 0_{\underline{T}} \\ \tau_{\text{post}} \end{pmatrix} + \begin{pmatrix} \delta_{\text{pre}} \\ \delta_{\text{post}} \end{pmatrix}, \qquad \delta = \begin{pmatrix} \delta_{\text{pre}} \\ \delta_{\text{post}} \end{pmatrix} \in \Delta \subseteq \mathbb{R}^{\underline{T} + \bar{T}}.$$

The scalar target parameter is $\theta = \ell^\top \tau_{\text{post}}$ for a non-zero weight vector $\ell \in \mathbb{R}^{\bar{T}}$ (e.g. $\ell = e_1$ for impact-period effect or $\ell = \bar{T}^{-1} \mathbf{1}_{\bar{T}}$ for average post-treatment effect).

### 4.2 Identified Set $\mathcal{S}(\beta, \Delta)$ (Rambachan & Roth 2023, Lemma 2.1)

For any restriction set $\Delta$ and fixed population parameter $\beta$:

$$\mathcal{S}(\beta, \Delta) = \left[ \theta^{\text{lb}}(\beta, \Delta),\ \theta^{\text{ub}}(\beta, \Delta) \right],$$

where

$$\theta^{\text{lb}}(\beta, \Delta) = \ell^\top \beta_{\text{post}} - \sup_{\delta_{\text{post}}:\ (\beta_{\text{pre}}, \delta_{\text{post}}) \in \Delta} \ell^\top \delta_{\text{post}}, \qquad \theta^{\text{ub}}(\beta, \Delta) = \ell^\top \beta_{\text{post}} - \inf_{\delta_{\text{post}}:\ (\beta_{\text{pre}}, \delta_{\text{post}}) \in \Delta} \ell^\top \delta_{\text{post}}.$$

If $\{\delta_{\text{post}} : (\beta_{\text{pre}}, \delta_{\text{post}}) \in \Delta\} = \emptyset$, then $\mathcal{S}(\beta, \Delta) = \emptyset$.

### 4.3 Polyhedral and Union-of-Polyhedra Restriction Classes

#### 4.3.1 Smoothness Restrictions $\Delta^{\text{SD}}(M)$ (RR2023 Section 2.3.1)

$$\Delta^{\text{SD}}(M) = \left\{ \delta \in \mathbb{R}^{\underline{T} + \bar{T}} : \left| (\delta_{t+1} - \delta_t) - (\delta_t - \delta_{t-1}) \right| \le M \quad \forall t \in \{-\underline{T}+1, \dots, \bar{T}-1\} \right\}, \quad \delta_0 \equiv 0.$$

Let $\tilde{A}_{\text{SD}} \in \mathbb{R}^{(\underline{T} + \bar{T} - 1) \times (\underline{T} + \bar{T})}$ be constructed by forming the $(\underline{T} + \bar{T} - 1) \times (\underline{T} + \bar{T} + 1)$ second-difference Toeplitz matrix (row $r$ has entries $[1, -2, 1]$ at columns $r, r+1, r+2$) and deleting column $\underline{T}$ (which multiplies $\delta_0 \equiv 0$). Specifically:

- For $t \in \{-\underline{T}+1, \dots, -2\}$ (when $\underline{T} \ge 3$): $\delta_{t-1} - 2\delta_t + \delta_{t+1} \in [-M, M]$.
- For $t = -1$ (when $\underline{T} \ge 2$): $\delta_{-2} - 2\delta_{-1} \in [-M, M]$.
- For $t = 0$ (always present): $\delta_{-1} + \delta_1 \in [-M, M]$.
- For $t = 1$ (when $\bar{T} \ge 2$): $-2\delta_1 + \delta_2 \in [-M, M]$.
- For $t \in \{2, \dots, \bar{T}-1\}$ (when $\bar{T} \ge 3$): $\delta_{t-1} - 2\delta_t + \delta_{t+1} \in [-M, M]$.

Then $\Delta^{\text{SD}}(M) = \{\delta : A_{\text{SD}} \delta \le d_{\text{SD}}\}$ is a single polyhedron with:

$$A_{\text{SD}} = \begin{pmatrix} \tilde{A}_{\text{SD}} \\ -\tilde{A}_{\text{SD}} \end{pmatrix} \in \mathbb{R}^{2(\underline{T}+\bar{T}-1) \times (\underline{T}+\bar{T})}, \qquad d_{\text{SD}} = M \cdot \mathbf{1}_{2(\underline{T}+\bar{T}-1)}.$$

**Closed-form verification oracle (pure $\Delta^{\text{SD}}(M)$ without extra shape constraints):**
Provided $\beta_{\text{pre}}$ satisfies the pre-period rows ($\max_{t \in \{-\underline{T}+1,\dots,-1\}} |\Delta^2 \beta_t| \le M$, vacuous if $\underline{T}=1$), telescoping $\delta_t = -t \beta_{-1} + \sum_{k=1}^t (t - k + 1) \eta_k$ with $\eta_k \in [-M, M]$ gives:

$$\theta^{\text{lb}/\text{ub}}\left(\beta, \Delta^{\text{SD}}(M)\right) = \ell^\top \beta_{\text{post}} + \left(\sum_{t=1}^{\bar{T}} t \ell_t\right) \beta_{-1} \mp M \sum_{k=1}^{\bar{T}} \left| \sum_{t=k}^{\bar{T}} (t - k + 1) \ell_t \right|.$$

Our Simplex LP solver computes the general polyhedral identified set $A_{\text{post}} \delta_{\text{post}} \le d - A_{\text{pre}} \beta_{\text{pre}}$ (which also handles any shape restrictions below), and this closed-form theorem provides an exact $10^{-15}$ analytical verification oracle for pure $\Delta^{\text{SD}}(M)$.

#### 4.3.2 Relative Magnitudes Restrictions $\Delta^{\text{RM}}(\bar{M})$ (RR2023 Section 2.3.2)

$$\Delta^{\text{RM}}(\bar{M}) = \left\{ \delta \in \mathbb{R}^{\underline{T} + \bar{T}} : \forall t \in \{1, \dots, \bar{T}\},\ |\delta_t - \delta_{t-1}| \le \bar{M} \cdot \max_{s \in \{-\underline{T}+1, \dots, 0\}} |\delta_s - \delta_{s-1}| \right\}, \quad \delta_0 \equiv 0.$$

Let $D_{\text{pre}, s}(\delta) = \delta_s - \delta_{s-1}$ for $s \in \{-\underline{T}+1, \dots, 0\}$ (there are $\underline{T}$ pre-period first differences, with $D_{\text{pre}, 0}(\delta) = -\delta_{-1}$) and $D_{\text{post}, t}(\delta) = \delta_t - \delta_{t-1}$ for $t \in \{1, \dots, \bar{T}\}$ (with $D_{\text{post}, 1}(\delta) = \delta_1$).

$\Delta^{\text{RM}}(\bar{M})$ is a **finite union of $2 \underline{T}$ polyhedral cones** (RR2023 Lemma 2.2):

$$\Delta^{\text{RM}}(\bar{M}) = \bigcup_{s = -\underline{T}+1}^{0} \bigcup_{\sigma \in \{+1, -1\}} \Delta^{\text{RM}}_{s, \sigma}(\bar{M}),$$

where $\Delta^{\text{RM}}_{s, \sigma}(\bar{M}) = \{\delta : A^{\text{RM}}_{s,\sigma}(\bar{M}) \delta \le 0\}$ encodes the linear inequalities:

1. $-\sigma D_{\text{pre}, s}(\delta) \le 0$ (non-negativity of the active pre-period difference),
2. $\pm D_{\text{pre}, s'}(\delta) - \sigma D_{\text{pre}, s}(\delta) \le 0$ for every $s' \in \{-\underline{T}+1, \dots, 0\} \setminus \{s\}$,
3. $\pm D_{\text{post}, t}(\delta) - \bar{M} \sigma D_{\text{pre}, s}(\delta) \le 0$ for every $t \in \{1, \dots, \bar{T}\}$.

Each component polyhedron has $m_{s,\sigma} = 1 + 2(\underline{T} - 1) + 2\bar{T} = 2(\underline{T} + \bar{T}) - 1$ rows and right-hand side $d = 0$.

**Identified set and closed-form verification oracle (pure $\Delta^{\text{RM}}(\bar{M})$):**
Let $M_{\text{pre}}(\beta) = \max_{s \in \{-\underline{T}+1, \dots, 0\}} |\beta_s - \beta_{s-1}|$. Then $\Delta^{\text{RM}}(\bar{M})$ is always feasible for any $\beta_{\text{pre}}$ and $\bar{M} \ge 0$, with post-period linear constraints $|\delta_1| \le \bar{M} M_{\text{pre}}(\beta)$ and $|\delta_t - \delta_{t-1}| \le \bar{M} M_{\text{pre}}(\beta)$ ($t = 2, \dots, \bar{T}$). Without extra shape restrictions, telescoping $\delta_t = \sum_{k=1}^t \xi_k$ ($|\xi_k| \le \bar{M} M_{\text{pre}}(\beta)$) yields the exact verification oracle:

$$\theta^{\text{lb}/\text{ub}}\left(\beta, \Delta^{\text{RM}}(\bar{M})\right) = \ell^\top \beta_{\text{post}} \mp \bar{M} M_{\text{pre}}(\beta) \sum_{k=1}^{\bar{T}} \left| \sum_{t=k}^{\bar{T}} \ell_t \right|.$$

#### 4.3.3 Second-Difference Relative Magnitudes $\Delta^{\text{SDRM}}(\bar{M})$ (RR2023 Section 2.3.3, $\underline{T} \ge 2$)

$$\Delta^{\text{SDRM}}(\bar{M}) = \left\{ \delta \in \mathbb{R}^{\underline{T} + \bar{T}} : \forall t \in \{0, \dots, \bar{T}-1\},\ |\Delta^2 \delta_t| \le \bar{M} \cdot \max_{s \in \{-\underline{T}+1, \dots, -1\}} |\Delta^2 \delta_s| \right\},$$

represented identically as a union of $2(\underline{T} - 1)$ polyhedral cones $\Delta^{\text{SDRM}}_{s,\sigma}(\bar{M})$.

#### 4.3.4 Optional Polyhedral Shape Restrictions

Any restriction above may be intersected with linear shape constraints $A_{\text{shape}} \delta \le 0$:

- **Increasing trend (`Monotonicity::Increasing`):** $\delta_{t-1} - \delta_t \le 0$ for $t \in \{-\underline{T}+1, \dots, \bar{T}\}$ (with $\delta_0 \equiv 0$).
- **Decreasing trend (`Monotonicity::Decreasing`):** $\delta_t - \delta_{t-1} \le 0$ for $t \in \{-\underline{T}+1, \dots, \bar{T}\}$.
- **Positive post-treatment bias (`BiasSign::Positive`):** $-\delta_t \le 0$ for $t \in \{1, \dots, \bar{T}\}$.
- **Negative post-treatment bias (`BiasSign::Negative`):** $\delta_t \le 0$ for $t \in \{1, \dots, \bar{T}\}$.

For a union of polyhedra $\Delta = \bigcup_{k=1}^{K_{\text{poly}}} \Delta_k$ (each possibly intersected with $A_{\text{shape}} \delta \le 0$), the identified set endpoints are the hull over non-empty components:

$$\theta^{\text{lb}}(\beta, \Delta) = \min_{k: \mathcal{S}(\beta, \Delta_k) \neq \emptyset} \theta^{\text{lb}}(\beta, \Delta_k), \qquad \theta^{\text{ub}}(\beta, \Delta) = \max_{k: \mathcal{S}(\beta, \Delta_k) \neq \emptyset} \theta^{\text{ub}}(\beta, \Delta_k).$$

### 4.4 Robust Confidence Sets (Rambachan & Roth 2023, Sections 3 & 4)

#### 4.4.1 Fixed-Length Confidence Intervals (FLCI) for $\Delta^{\text{SD}}(M)$ (Section 4.1)

Because $\Delta^{\text{SD}}(M)$ is convex and centrosymmetric, consider affine estimators $\hat{\theta}(v) = v_{\text{pre}}^\top \hat{\beta}_{\text{pre}} + \ell^\top \hat{\beta}_{\text{post}}$ with $v = (v_{\text{pre}}^\top, \ell^\top)^\top \in \mathbb{R}^{\underline{T} + \bar{T}}$.

1. **Finite-bias linear-trend cancellation condition:** Since linear trends $\delta_t = c \cdot t$ lie in $\Delta^{\text{SD}}(0) \subseteq \Delta^{\text{SD}}(M)$, bounded worst-case bias requires:
   $$\sum_{t=-\underline{T}}^{-1} t \cdot v_{\text{pre}, t} + \sum_{t=1}^{\bar{T}} t \cdot \ell_t = 0.$$
2. **Exact worst-case bias:** Expressing any $\delta \in \Delta^{\text{SD}}(M)$ via slope $c = -\delta_{-1}$ and second differences $\eta_k \in [-M, M]$ ($k = -\underline{T}+1, \dots, \bar{T}-1$), the linear-trend term cancels and the worst-case bias is:
   $$\bar{b}(v; M) = M \left( \underbrace{\sum_{k=-\underline{T}+1}^{-1} \left| \sum_{t=-\underline{T}}^{k-1} (k - t) v_{\text{pre}, t} \right|}_{b_{\text{pre}}(v_{\text{pre}})} + \underbrace{\sum_{k=0}^{\bar{T}-1} \left| \sum_{t=k+1}^{\bar{T}} (t - k) \ell_t \right|}_{b_{\text{post}}(\ell)} \right).$$
3. **Sampling standard deviation:** $\sigma(v) = \sqrt{v^\top \widehat{\Sigma} v}$.
4. **Optimal half-length for a $(1-\alpha)$ FLCI:**
   $$\chi(v; M, \alpha) = \sigma(v) \cdot \operatorname{cv}_\alpha\!\left(\frac{\bar{b}(v; M)}{\sigma(v)}\right),$$
   where $\operatorname{cv}_\alpha(t) > 0$ is the unique root of the folded-normal equation
   $$\Phi(c - t) - \Phi(-c - t) = 1 - \alpha,$$
   solved to $\le 10^{-14}$ by safeguarded Newton–Raphson with derivative $\phi(c - t) + \phi(c + t) > 0$.
5. **Global optimization of $v_{\text{pre}}$:**
   - When $\underline{T} = 1$: the linear-trend constraint uniquely fixes $v_{\text{pre}, -1} = \sum_{t=1}^{\bar{T}} t \ell_t$ ($b_{\text{pre}} = 0$).
   - When $\underline{T} \ge 2$: Parameterize the bias-variance frontier via the scalar parameter $h > 0$ minimizing the convex objective $\min_{v_{\text{pre}}} \frac{1}{2} v^\top \widehat{\Sigma} v$ subject to $\sum_t t v_{\text{pre}, t} = -\sum_t t \ell_t$ and $b_{\text{pre}}(v_{\text{pre}}) \le \tilde{b}$ (equivalently minimizing $h^2 \sigma^2(v) + \bar{b}(v; M)^2$ or optimizing $\chi(v^*(\tilde{b}))$ over $\tilde{b} \in [0, \tilde{b}_{\max}]$ via golden-section search, where each inner problem is a tiny strictly convex QP in $2\underline{T} - 1$ variables solved via pure-Rust dual active-set / projected Newton to KKT residual $< 10^{-12}$).
   - Output: $\mathcal{C}_{\text{FLCI}} = [\hat{\theta}(v^*) - \chi^*, \hat{\theta}(v^*) + \chi^*]$.

#### 4.4.2 Conditional and Hybrid ARP Confidence Sets for Polyhedra and Unions (Section 3)

For any single polyhedron $\Delta_k = \{\delta : A \delta \le d\}$ ($A \in \mathbb{R}^{m_A \times (\underline{T}+\bar{T})}$) and null hypothesis $H_0: \theta = \bar{\theta}$:

1. **Nuisance reparameterization:** Let $B_\perp \in \mathbb{R}^{\bar{T} \times (\bar{T} - 1)}$ be an orthonormal basis for $\ell^\perp$ (computed via Householder QR of $\ell$). Write $\tau_{\text{post}} = \frac{\ell}{\|\ell\|_2^2} \bar{\theta} + B_\perp \tilde{\tau}$ ($\tilde{\tau} \in \mathbb{R}^{\bar{T}-1}$). Partition $A = [A_{\text{pre}}, A_{\text{post}}]$ and define:
   $$\tilde{Y}(\bar{\theta}) = A \hat{\beta} - d - A_{\text{post}} \frac{\ell}{\|\ell\|_2^2} \bar{\theta} \in \mathbb{R}^{m_A}, \qquad \tilde{X} = A_{\text{post}} B_\perp \in \mathbb{R}^{m_A \times (\bar{T}-1)}, \qquad \tilde{\Sigma} = A \widehat{\Sigma} A^\top, \qquad \tilde{\sigma}_j = \sqrt{\tilde{\Sigma}_{jj}}.$$
2. **Moment-inequality Simplex LP (RR2023 Eq. (11)):**
   $$\hat{\eta}(\bar{\theta}) = \min_{\eta \in \mathbb{R},\ \tilde{\tau} \in \mathbb{R}^{\bar{T}-1}} \eta \quad \text{s.t.} \quad \tilde{Y}(\bar{\theta}) - \tilde{X} \tilde{\tau} - \tilde{\sigma} \eta \le 0,$$
   with dual LP:
   $$\hat{\eta}(\bar{\theta}) = \max_{\gamma \in \mathbb{R}_{\ge 0}^{m_A}} \gamma^\top \tilde{Y}(\bar{\theta}) \quad \text{s.t.} \quad \gamma^\top \tilde{\sigma} = 1,\quad \gamma^\top \tilde{X} = 0.$$
3. **Polyhedral truncation interval $[v_{\text{lo}}, v_{\text{hi}}]$ (Andrews, Roth & Pakes 2023, Proposition 3):**
   Let $\gamma^* \ge 0$ be the optimal dual vertex from our exact Simplex LP, with variance $\sigma_\eta^2 = (\gamma^*)^\top \tilde{\Sigma} \gamma^*$. Define the projection $c_{\text{proj}} = \tilde{\Sigma} \gamma^* / \sigma_\eta^2 \in \mathbb{R}^{m_A}$ and sufficient statistic $S = (I - c_{\text{proj}} (\gamma^*)^\top) \tilde{Y}(\bar{\theta})$ (independent of $\hat{\eta} = (\gamma^*)^\top \tilde{Y}(\bar{\theta})$ under $\hat{\beta} \sim \mathcal{N}(\beta, \Sigma)$).
   Decompose $\tilde{Y}(\bar{\theta}) = S + c_{\text{proj}} \hat{\eta}$. From the optimal dual Simplex basis $B_{\text{dual}}$ (rows indexed by the active constraints $I_B$), optimality of vertex $\gamma^*$ holds iff every non-basic reduced cost is non-positive:
   $$r_j(\eta) = a_j + b_j \eta \le 0 \qquad \forall j \notin I_B,$$
   where $a_j = S_j - (\tilde{M}_j^\top B_{\text{dual}}^{-1} S_B)$ and $b_j = c_{\text{proj}, j} - (\tilde{M}_j^\top B_{\text{dual}}^{-1} c_{\text{proj}, B})$ ($\tilde{M} = [\tilde{\sigma}, \tilde{X}]$). Therefore:
   $$v_{\text{lo}} = \max_{\{j \notin I_B:\ b_j < -\epsilon\}} \left(-\frac{a_j}{b_j}\right), \qquad v_{\text{hi}} = \min_{\{j \notin I_B:\ b_j > \epsilon\}} \left(-\frac{a_j}{b_j}\right).$$
   (When the optimal dual basis is degenerate, vertex-perturbation or Lee et al. conditioning checks feasibility and gracefully handles exact ties.)
4. **Conditional and Hybrid test decision:**
   - **Conditional test (`ConfidenceSetMethod::Conditional`):** Reject $H_0: \theta = \bar{\theta}$ at size $\alpha$ iff
     $$p_{\text{cond}}(\bar{\theta}) = 1 - F_{\mathcal{TN}(0, \sigma_\eta^2;\ [v_{\text{lo}}, v_{\text{hi}}])}(\hat{\eta}(\bar{\theta})) \le \alpha.$$
   - **Hybrid test (`ConfidenceSetMethod::Hybrid`, RR2023 default, $\kappa = \alpha / 10$):**
     Compute the first-stage least-favorable cutoff $c_{\text{LF}}(\kappa)$ such that $\Pr_{Z \sim \mathcal{N}(0, \tilde{\Sigma})}(\eta(Z) > c_{\text{LF}}(\kappa)) = \kappa$ (evaluated via deterministic Sobol/normal Monte Carlo draws through the dual LP or max-t bound when $\bar{T} = 1$). Reject immediately if $\hat{\eta}(\bar{\theta}) > c_{\text{LF}}(\kappa)$; otherwise set $v_{\text{hi}}^{\text{hyb}} = \min(v_{\text{hi}}, c_{\text{LF}}(\kappa))$ and reject iff
     $$1 - F_{\mathcal{TN}(0, \sigma_\eta^2;\ [v_{\text{lo}}, v_{\text{hi}}^{\text{hyb}}])}(\hat{\eta}(\bar{\theta})) \le \frac{\alpha - \kappa}{1 - \kappa}.$$
5. **Union-of-polyhedra confidence set:**
   For $\Delta = \bigcup_{k=1}^{K_{\text{poly}}} \Delta_k$ (including $\Delta^{\text{RM}}(\bar{M})$ and $\Delta^{\text{SDRM}}(\bar{M})$), by the intersection-union principle (RR2023 Section 3.2):
   $$\mathcal{C}_{1-\alpha}(\Delta) = \bigcup_{k=1}^{K_{\text{poly}}} \mathcal{C}_{1-\alpha}(\Delta_k).$$
   We locate the lower and upper endpoints $[\theta_{\text{ci}}^{\text{lb}}, \theta_{\text{ci}}^{\text{ub}}]$ of each component via coarse grid scan around the identified set followed by bisection to tolerance $\epsilon_\theta = 10^{-8} \cdot \max(1, \operatorname{SE}(\ell^\top \hat{\beta}_{\text{post}}))$.

#### 4.4.3 Breakdown Value ($M^*$ / $\bar{M}^*$)

Given a null benchmark $\theta_0$ (default $\theta_0 = 0$), the **breakdown value** is the supremum of $M$ (or $\bar{M}$) for which the identified set (or robust $(1-\alpha)$ confidence set) still excludes $\theta_0$:

$$M^*_{\text{ID}} = \sup \{ M \ge 0 : \theta_0 \notin \mathcal{S}(\hat{\beta}, \Delta(M)) \}, \qquad M^*_{\text{CI}} = \sup \{ M \ge 0 : \theta_0 \notin \mathcal{C}_{1-\alpha}(\Delta(M)) \},$$

computed via monotonic bracketing and bisection to tolerance $10^{-9}$.

---

## 5. Pure-Rust Numerical Engines (`lp.rs`, `linalg.rs`, `rng.rs`)

### 5.1 Exact Two-Phase Simplex Linear Programming Solver (`lp.rs`)

Solves general bounded/free-variable LPs:

$$\min_{x \in \mathbb{R}^n} c^\top x \quad \text{s.t.} \quad A_{\text{ub}} x \le b_{\text{ub}},\quad A_{\text{eq}} x = b_{\text{eq}},\quad l_j \le x_j \le u_j,$$

where $l_j \in \mathbb{R} \cup \{-\infty\}$ and $u_j \in \mathbb{R} \cup \{+\infty\}$.

1. **Canonical Standard Form Conversion:**
   - Shift lower-bounded variables $x_j \in [l_j, \infty)$ via $z_j = x_j - l_j \ge 0$.
   - Flip upper-bounded variables $x_j \in (-\infty, u_j]$ via $z_j = u_j - x_j \ge 0$.
   - Split free variables $x_j \in (-\infty, \infty)$ via $x_j = x_j^+ - x_j^-$ ($x_j^+, x_j^- \ge 0$).
   - Boxed variables $l_j \le x_j \le u_j$ become $z_j = x_j - l_j \ge 0$ plus row $z_j + s_j^{\text{ub}} = u_j - l_j$.
   - Add non-negative slacks $s \ge 0$ to inequalities and flip any row with $\tilde{b}_i < 0$, yielding:
     $$\min \tilde{c}^\top \tilde{x} \quad \text{s.t.} \quad \tilde{A} \tilde{x} = \tilde{b},\quad \tilde{x} \ge 0,\quad \tilde{b} \ge 0.$$
2. **Phase I (Feasibility):** Introduce artificial variables $a_i \ge 0$ for rows without an identity slack column; minimize $\sum a_i$.
   - If optimal Phase I value $> \epsilon_{\text{feas}}$ ($10^{-10}$), return `LpStatus::Infeasible`.
   - Drive remaining zero-valued artificials out of the basis by pivoting on any non-zero non-artificial entry in their row; drop any linearly redundant constraint row (identically zero in $B^{-1}\tilde{A}$).
3. **Phase II (Optimality) with Anti-Cycling & Refactorization:**
   - Pricing: Dantzig's steepest negative reduced cost $r_j = \tilde{c}_j - y^\top \tilde{A}_{\cdot j} < -\epsilon_{\text{opt}}$ ($10^{-11}$) during non-degenerate steps; switch automatically to **Bland's Rule** (minimum variable index entering and leaving) upon detecting consecutive degenerate pivots, guaranteeing finite termination.
   - Ratio test: Two-pass Harris-stabilized ratio test (pivot tolerance $\epsilon_{\text{piv}} = 10^{-10}$) choosing the largest pivot magnitude within the feasibility tolerance band (falling back to Bland's index rule during anti-cycling).
   - Basis refactorization: Maintain explicit pivoted LU factorization of basis matrix $B = \tilde{A}_{\cdot, \mathcal{B}}$; refactor directly from original $\tilde{A}_{\cdot, \mathcal{B}}$ every 25 pivots or when primal/dual residual exceeds $10^{-11}$, eliminating accumulated floating-point drift.
   - Exact primal/dual residuals verified before returning `LpStatus::Optimal`:
     $$r_{\text{primal}} = \|\tilde{A}\tilde{x} - \tilde{b}\|_\infty \le 10^{-10}, \qquad r_{\text{dual}} = \max_{j} \max(0, -r_j) \le 10^{-10}.$$

### 5.2 Numerical Stability & Special Functions (`linalg.rs`)

- **Compensated summation:** Neumaier's improved Kahan–Babuška summation for all panel means, FE projections, dot products, and bootstrap aggregates.
- **Online variance/covariance:** Welford's algorithm (and two-pass centered sums) to avoid catastrophic cancellation in $\sum x^2 - (\sum x)^2 / n$.
- **Linear algebra:**
  - Column-pivoted Householder QR (`QrDecomposition`) with exact Householder reflectors $\beta = 2 / \|v\|_2^2$ and sign choice $-\operatorname{sgn}(x_0)\|x\|_2$ avoiding cancellation.
  - Partial-pivoted LU (`LuDecomposition`) with iterative refinement for Simplex basis solves.
  - Dense Cholesky (`CholeskyDecomposition`) with symmetry verification and positive-definiteness check ($L_{ii}^2 > \epsilon$).
- **Exact statistical distributions (zero external crates, accuracy $\le 10^{-13}$):**
  - Standard normal PDF $\phi(x)$, CDF $\Phi(x) = \frac{1}{2}\operatorname{erfc}(-x/\sqrt{2})$ via Cody's minimax rational approximation to $\operatorname{erfc}$ (and scaled $\operatorname{erfcx}(x) = e^{x^2}\operatorname{erfc}(x)$ for extreme tails).
  - Standard normal quantile $\Phi^{-1}(p)$ via Acklam's rational approximation + 2 Halley refinement steps (exact to $10^{-15}$ across $p \in [10^{-300}, 1 - 10^{-16}]$).
  - Regularized incomplete beta function $I_x(a, b)$ via Lentz's modified continued fraction + log-gamma (`ln_gamma` via Lanczos $g=7$, 9-term coefficients accurate to $10^{-15}$), powering exact Student-$t$ CDF/quantile and $\chi^2$ / regularized gamma $p$-values (for the dCDH joint pre-trend Wald test).
  - **Log-space truncated normal CDF** $F_{\mathcal{TN}(\mu, \sigma^2; [a, b])}(x)$: Computes
    $$\frac{\Phi(z_x) - \Phi(z_a)}{\Phi(z_b) - \Phi(z_a)}$$
    using Mills-ratio / $\operatorname{erfcx}$ log-difference identities whenever $z_a > 5$ or $z_b < -5$, preventing $0/0$ underflow/cancellation in ARP conditional/hybrid tests!

### 5.3 Deterministic Thread-Safe PRNG (`rng.rs`)

- `SplitMix64` (stateful and stateless counter-mixing) + `Xoshiro256StarStar` (256-bit state, period $2^{256}-1$, passes BigCrush).
- Unbiased bounded integer sampling via Lemire's multiply-high rejection method (zero modulo bias in cluster bootstrap resampling).
- Standard normal variates via Marsaglia polar / Box–Muller transform.
- Counter-keyed per-draw substream derivation ensures identical bootstrap output across $1, 2, 4, 8, \dots$ threads in `std::thread::scope`.

---

## 6. Empirical Validation, Benchmarks, and Parity Plan

1. **Deterministic parity benchmark ($N = 200, T = 10$, 2,000 rows):**
   - Staggered adoption DGP with heterogeneous cohort-by-horizon treatment effects $\text{CATT}_{e,\ell}$ and clustered errors: verify Sun & Abraham IW $\hat{\nu}_\ell$, $\widehat{\text{SE}}(\hat{\nu}_\ell)$, $\widehat{\Sigma}_{\hat{\nu}}$, and $\widehat{\text{ATT}}_{\text{overall}}$ to $\le 10^{-9}$ against independent reference oracle (`fixest::sunab` / exact numpy+scipy matrix oracle).
   - Non-staggered switching DGP (both joiners $0 \to 1$ and leavers $1 \to 0$, plus multi-period reversals): verify $\text{DID}_M$, $\text{DID}_M^+$, $\text{DID}_M^-$, $\text{DID}_M^{\text{pl}}$, $\text{DID}_\ell$, $\text{DID}_\ell^{\text{pl}}$, and analytical IF SEs to $\le 10^{-9}$ against independent reference oracle.
   - HonestDiD sensitivity: verify $\Delta^{\text{SD}}(M)$ and $\Delta^{\text{RM}}(\bar{M})$ identified-set endpoints to $\le 10^{-9}$ against both the closed-form analytical theorems (§4.3.1–4.3.2) and independent SciPy/HiGHS LP & `HonestDiD` reference implementations, plus FLCI and ARP CI parity.
2. **Scale performance benchmark ($N = 2,000, T = 20$, 40,000 rows):**
   - Staggered & switching state-year policy panel anchored to CMS Medicaid / ACA expansion & state health policy timing; measures wall-clock latency, throughput, and multi-core `std::thread::scope` bootstrap scaling.
3. **Real empirical data validation:**
   - Clean numeric slice derived from real federal CMS administrative panel datasets in `$REAL_DATA_DIR` (documented with exact agency provenance, URL/source, row counts, and preprocessing in `docs/DATA_PROVENANCE.md` during the benchmark stage).

---

## 7. Academic References

1. **Sun, L., & Abraham, S. (2021).** *Estimating dynamic treatment effects in event studies with heterogeneous treatment effects*. Journal of Econometrics, 225(2), 175–199. https://doi.org/10.1016/j.jeconom.2020.09.006
2. **de Chaisemartin, C., & D'Haultfoeuille, X. (2020).** *Two-Way Fixed Effects Estimators with Heterogeneous Treatment Effects*. American Economic Review, 110(9), 2964–2996. https://doi.org/10.1257/aer.20181169
3. **de Chaisemartin, C., & D'Haultfoeuille, X. (2024).** *Difference-in-Differences Estimators of Intertemporal Treatment Effects*. Review of Economics and Statistics, 106(2). (arXiv:2007.04267; companion package `DIDmultiplegtDYN`.)
4. **Rambachan, A., & Roth, J. (2023).** *A More Credible Approach to Parallel Trends*. Review of Economic Studies, 90(5), 2555–2591. https://doi.org/10.1093/restud/rdad018
5. **Andrews, I., Roth, J., & Pakes, A. (2023).** *Inference for Linear Conditional Moment Inequalities*. Review of Economic Studies, 90(6), 2763–2791.
6. **Armstrong, T. B., & Kolesár, M. (2018).** *Optimal Inference in a Class of Regression Models*. Econometrica, 86(2), 655–683.
7. **Liang, K.-Y., & Zeger, S. L. (1986).** *Longitudinal data analysis using generalized linear models*. Biometrika, 73(1), 13–22.
8. **Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2011).** *Robust inference with multiway clustering*. Journal of Business & Economic Statistics, 29(2), 238–249.
9. **Bland, R. G. (1977).** *New finite pivoting rules for the simplex method*. Mathematics of Operations Research, 2(2), 103–107.
10. **Blackman, D., & Vigna, S. (2021).** *Scrambled linear pseudorandom number generators*. ACM Transactions on Mathematical Software, 47(4), 1–32.
