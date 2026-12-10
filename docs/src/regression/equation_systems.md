# [Simultaneous Equation Systems](@id equation_systems)

Estimates multi-equation linear regression systems with contemporaneously correlated disturbances by Seemingly Unrelated Regressions (SUR), iterated SUR (Gaussian maximum likelihood), linearly restricted SUR, and Three-Stage Least Squares (3SLS) using block-wise feasible generalized least squares without materializing Kronecker products.

## Syntax

```julia
# Seemingly Unrelated Regressions (SUR), iterated SUR, and restricted SUR
m_sur = estimate_sur(eqs; iterate=false, tol=1e-8, max_iter=100,
                     restrict=nothing, eqnames=nothing)

# Three-Stage Least Squares (3SLS) with common or per-equation instruments
m_3sls = estimate_3sls(eqs, Z; instruments=:common, eqnames=nothing)
```

Each entry in `eqs` is a tuple `(y_j, X_j)` or `(y_j, X_j, varnames_j)` sharing a common sample length ``T``.

## Quick Start

```@setup sys_ex
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(20260506)
pd_g = load_example(:grunfeld)
ge = group_data(pd_g, "General Electric")
wh = group_data(pd_g, "Westinghouse")
X_ge = hcat(ones(20), ge.data[:, 2], ge.data[:, 3])
X_wh = hcat(ones(20), wh.data[:, 2], wh.data[:, 3])
eqs_g = [(ge.data[:, 1], X_ge, ["const", "value", "capital"]),
         (wh.data[:, 1], X_wh, ["const", "value", "capital"])]
```

Estimate the classic two-firm Grunfeld [grunfeld1958](@cite) investment system (General Electric and Westinghouse, 1935–1954) by two-step SUR ([`estimate_sur`](@ref)):

```@example sys_ex
m_sur = estimate_sur(eqs_g; eqnames=["GE", "Westinghouse"])
report(m_sur)
```

Estimate the same two-equation investment system by Three-Stage Least Squares ([`estimate_3sls`](@ref)) using predetermined capital stocks and firm market values as system instruments:

```@example sys_ex
Z_g = hcat(ones(20), ge.data[:, 3], wh.data[:, 3], wh.data[:, 2])
m_3sls = estimate_3sls(eqs_g, Z_g; eqnames=["GE", "Westinghouse"])
report(m_3sls)
```

## Model Specification

Consider an ``M``-equation linear system over ``T`` shared observations where equation ``j \in \{1, \dots, M\}`` has ``k_j`` regressors (total parameters ``K = \sum_{j=1}^M k_j``) and contemporaneously correlated disturbances ``\operatorname{Cov}(u_i, u_j) = \Sigma_{ij} I_T`` [zellner1962](@cite), [zellner_theil1962](@cite):

```math
y_j = X_j \beta_j + u_j \quad (j = 1, \dots, M), \qquad
\hat{\beta}_{\text{sys}} = \left[\hat{X}' (\hat{\Sigma}^{-1} \otimes I_T) \hat{X}\right]^{-1} \hat{X}' (\hat{\Sigma}^{-1} \otimes I_T) y
```

where:
- ``\hat{X} = \operatorname{blkdiag}(\hat{X}_1, \dots, \hat{X}_M) \in \mathbb{R}^{MT \times K}`` equals ``\operatorname{blkdiag}(X_1, \dots, X_M)`` for SUR and ``\operatorname{blkdiag}(P_{Z_1} X_1, \dots, P_{Z_M} X_M)`` with ``P_{Z_j} = Z_j (Z_j' Z_j)^{-1} Z_j'`` for 3SLS,
- ``\hat{\Sigma} \in \mathbb{R}^{M \times M}`` has entries ``\hat{\Sigma}_{ij} = T^{-1} \hat{u}_i' \hat{u}_j`` constructed from first-stage equation-by-equation OLS residuals (SUR) or 2SLS residuals (3SLS),
- linear cross-equation restrictions ``R \beta = r`` (`restrict = (R, r)`) are imposed in SUR by exact Lagrange-multiplier projection ``\hat{\beta}_R = \hat{\beta} + \hat{A} R' (R \hat{A} R')^{-1} (r - R \hat{\beta})`` where ``\hat{A} = [\hat{X}'(\hat{\Sigma}^{-1} \otimes I_T)\hat{X}]^{-1}``.

Efficiency gains of SUR over single-equation OLS grow with the cross-equation error correlation ``\rho_{ij} = \Sigma_{ij}/\sqrt{\Sigma_{ii}\Sigma_{jj}}`` and with differences across the design matrices ``X_j``. When every equation shares an identical regressor matrix ``X_1 = \dots = X_M``, SUR reduces identically to equation-by-equation OLS by Kruskal's theorem [kruskal1968](@cite).

## Empirical Usage

### Iterated SUR Estimation

On the [grunfeld1958](@cite) investment system for General Electric and Westinghouse, firm-level investment shocks are positively correlated across electrical-equipment manufacturers, allowing SUR to reduce standard errors relative to single-equation OLS. Setting `iterate = true` repeats FGLS updates of ``\hat{\Sigma}`` and ``\hat{\beta}`` until convergence, coinciding with full-information Gaussian maximum likelihood [oberhofer_kmenta1974](@cite):

```@example sys_ex
m_isur = estimate_sur(eqs_g; iterate=true, eqnames=["GE", "Westinghouse"])
report(m_isur)
```

Test or impose homogeneous investment responses to firm market value (`value`) across GE and Westinghouse by supplying a restriction matrix ``R \in \mathbb{R}^{1 \times 6}`` targeting positions `2` (`GE: value`) and `5` (`Westinghouse: value`):

```@example sys_ex
R_eq = [0.0 1.0 0.0 0.0 -1.0 0.0]
r_eq = [0.0]
m_sur_r = estimate_sur(eqs_g; restrict=(R_eq, r_eq), eqnames=["GE", "Westinghouse"])
report(m_sur_r)
```

Imposing equal market-value slopes pools information across both firms while updating the restricted covariance matrix ``\hat{A}_R = \hat{A} - \hat{A} R' (R \hat{A} R')^{-1} R \hat{A}``.

### Simultaneous Market Equilibrium via 3SLS

When endogenous outcomes appear as right-hand-side regressors across equations, OLS and SUR are inconsistent. Consider a calibrated simultaneous supply–demand system over ``T = 200`` markets where price ``p_t`` and quantity ``q_t`` are jointly determined, with cost shifter ``w_t`` excluded from demand and income shifter ``z_t`` excluded from supply, plus correlated structural disturbances ``\operatorname{Corr}(\varepsilon_d, \varepsilon_s) = 0.45``:

```@example sys_ex
T_sd = 200
w_cost = randn(rng, T_sd)
z_inc  = randn(rng, T_sd)
u_raw  = randn(rng, T_sd, 2) * cholesky([1.0 0.45; 0.45 1.0]).U
u_d, u_s = u_raw[:, 1], u_raw[:, 2]
# Demand: q = 2.0 - 0.8 p + 0.7 z + u_d
# Supply: q = 0.5 + 1.1 p - 0.6 w + u_s
p_eq = ((2.0 - 0.5) .+ 0.7 .* z_inc .+ 0.6 .* w_cost .+ (u_d .- u_s)) ./ (0.8 + 1.1)
q_eq = 2.0 .- 0.8 .* p_eq .+ 0.7 .* z_inc .+ u_d

eqs_sd = [(q_eq, hcat(ones(T_sd), p_eq, z_inc), ["const", "price", "income"]),
          (q_eq, hcat(ones(T_sd), p_eq, w_cost), ["const", "price", "cost"])]
Z_sd = hcat(ones(T_sd), z_inc, w_cost)
m_sd_3sls = estimate_3sls(eqs_sd, Z_sd; eqnames=["Demand", "Supply"])
report(m_sd_3sls)
```

Three-stage least squares recovers both the downward-sloping demand elasticity (``\approx -0.8``) and upward-sloping supply elasticity (``\approx 1.1``) while exploiting the cross-equation error covariance for asymptotic efficiency [zellner_theil1962](@cite), [henningsen_hamann2007](@cite).

## Options

### `estimate_sur` Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `iterate` | `Bool` | `false` | Iterate FGLS updates of ``\hat{\Sigma}`` and ``\hat{\beta}`` to convergence (Gaussian MLE). |
| `tol` | `Real` | `1e-8` | Convergence tolerance (`default_abstol(Float64)`) on relative parameter change when `iterate = true`. |
| `max_iter` | `Int` | `100` | Maximum outer FGLS iterations when `iterate = true`. |
| `restrict` | `Union{Nothing,Tuple}` | `nothing` | Linear cross-equation restrictions `(R, r)` enforcing ``R \beta = r``. |
| `eqnames` | `Union{Nothing,AbstractVector}` | `nothing` | Equation labels (defaults to `["Eq 1", "Eq 2", ...]`). |

### `estimate_3sls` Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `instruments` | `Symbol` | `:common` | Instrument specification: `:common` (single matrix `Z` shared across all equations) or `:perequation` (vector of matrices `[Z_1, ..., Z_M]`). |
| `eqnames` | `Union{Nothing,AbstractVector}` | `nothing` | Equation labels (defaults to `["Eq 1", "Eq 2", ...]`). |

## Stored Results

| Result Type | Key Fields | Accessors and Verbs |
|---|---|---|
| `SURModel{T}` | `eqnames`, `varnames`, `betas`, `ses`, `vcov_mat`, `Sigma`, `residuals`, `fitted`, `nobs`, `det_sigma`, `mcelroy_r2`, `loglik`, `iterations`, `iterated`, `restricted` | `report`, `coef`, `vcov`, `stderror`, `confint`, `residuals`, `fitted`, `nobs`, `loglikelihood` |
| `ThreeSLSModel{T}` | `eqnames`, `varnames`, `betas`, `ses`, `vcov_mat`, `Sigma`, `residuals`, `fitted`, `nobs`, `det_sigma`, `mcelroy_r2`, `n_instruments` | `report`, `coef`, `vcov`, `stderror`, `confint`, `residuals`, `fitted`, `nobs` |

## Methodology

### Block-Wise Normal Equations

Naively constructing ``\hat{\Sigma}^{-1} \otimes I_T`` requires ``O(M^2 T^2)`` memory. [`estimate_sur`](@ref) and [`estimate_3sls`](@ref) instead assemble the ``K \times K`` system normal matrix block-by-block using the identity:

```math
\left[\hat{X}' (\hat{\Sigma}^{-1} \otimes I_T) \hat{X}\right]_{ij} = (\hat{\Sigma}^{-1})_{ij} \, (\hat{X}_i' \hat{X}_j), \qquad
\left[\hat{X}' (\hat{\Sigma}^{-1} \otimes I_T) y\right]_i = \sum_{j=1}^{M} (\hat{\Sigma}^{-1})_{ij} \, (\hat{X}_i' y_j)
```

where:
- ``(\hat{\Sigma}^{-1})_{ij}`` is the ``(i, j)`` scalar entry of the inverted ``M \times M`` error covariance matrix,
- ``\hat{X}_i = X_i`` for SUR and ``\hat{X}_i = Q_{Z_i}(Q_{Z_i}' X_i)`` via QR orthonormal basis ``Q_{Z_i}`` of ``Z_i`` for 3SLS, avoiding squaring the condition number of the instrument matrix [greene2018](@cite).

### System Fit Metric

Both `SURModel` and `ThreeSLSModel` report McElroy's [mcelroy1977](@cite) generalized system coefficient of determination:

```math
R_{\text{McElroy}}^2 = 1 - \frac{\hat{u}' (\hat{\Sigma}^{-1} \otimes I_T) \hat{u}}{y^{*\prime} (\hat{\Sigma}^{-1} \otimes I_T) y^*}
```

where:
- ``\hat{u} = [\hat{u}_1', \dots, \hat{u}_M']'`` stacks the system residuals,
- ``y^* = [(y_1 - \bar{y}_1 \mathbf{1}_T)', \dots, (y_M - \bar{y}_M \mathbf{1}_T)']'`` stacks the mean-centered outcomes, ensuring ``R_{\text{McElroy}}^2`` is invariant to linear rescaling of equations and reduces to conventional ``R^2`` for ``M = 1``.

### Error Diagnostics

- `ArgumentError`: thrown when `eqs` is empty, equation sample sizes differ across equations, `length(eqnames) != M`, `restrict` matrices have incompatible dimensions (`size(R, 2) != K` or `size(R, 1) != length(r)`), `instruments` is not in `(:common, :perequation)`, instrument row counts mismatch ``T``, or any equation violates the order condition ``\text{ncol}(Z_j) \ge \text{ncol}(X_j)``.
- `IdentificationError`: thrown by `estimate_3sls` when the projected first-stage design ``P_{Z_j} X_j`` or the joint 3SLS system normal matrix is rank-deficient.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Least Squares Regression](@ref ols_wls), [Instrumental Variables Regression](@ref instrumental_variables), [Static Linear Panel Models](@ref static_panel), [Generalized Method of Moments](@ref gmm), [Regression Econometrics API](@ref api_regression).
