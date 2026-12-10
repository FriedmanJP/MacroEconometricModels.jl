# [Quantile Regression](@id quantile_regression)

Estimates conditional quantile functions across single or multiple quantile levels using the Portnoy–Koenker primal–dual interior-point method or iteratively reweighted least squares, with Hall–Sheather sparsity, Powell kernel sandwich, and xy-pair bootstrap covariance estimators.

## Syntax

```julia
# Single or multi-quantile estimation (matrix or CrossSectionData)
m_qr = estimate_qreg(y, X, tau=0.5; cov_type=:iid, solver=:ipm,
                     varnames=nothing, n_boot=500, seed=nothing,
                     rng=Random.default_rng(), conf_level=DEFAULT_CI_MICRO,
                     max_iter=nothing)
m_qr = estimate_qreg(cs, depvar, indepvars, tau=0.5; intercept=true,
                     cov_type=:iid, solver=:ipm, n_boot=500, seed=nothing,
                     rng=Random.default_rng(), conf_level=DEFAULT_CI_MICRO,
                     max_iter=nothing)
```

## Quick Start

```@setup qreg_ex
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(20260503)
mroz = load_example(:mroz)
mroz_w = keeprows(mroz, mroz[:, "inlf"] .== 1.0)
educ_c = mroz_w[:, "educ"] .- 12.0
exper_c = (mroz_w[:, "exper"] .- mean(mroz_w[:, "exper"])) ./ 10.0
mroz_qr = CrossSectionData(
    hcat(mroz_w[:, "lwage"], educ_c, exper_c, exper_c .^ 2, mroz_w[:, "city"]);
    varnames=["lwage", "educ_c", "exper_dec", "exper_dec2", "city"],
)
```

Estimate conditional log-wage quantiles at the 25th, 50th, and 75th percentiles on the Mroz [mroz1987](@cite) working-women sample (with schooling centered at 12 years and experience scaled in centered decades for numerical conditioning) using heteroskedasticity-robust Powell sandwich standard errors:

```@example qreg_ex
m_qr = estimate_qreg(mroz_qr, :lwage, [:educ_c, :exper_dec, :exper_dec2, :city],
                     [0.25, 0.50, 0.75]; cov_type=:sandwich)
report(m_qr)
```

Estimate median regression (`tau = 0.5`) with xy-pair bootstrap standard errors (`cov_type = :bootstrap`):

```@example qreg_ex
m_med = estimate_qreg(mroz_qr, :lwage, [:educ_c, :exper_dec, :exper_dec2, :city], 0.5;
                      cov_type=:bootstrap, n_boot=200, rng=rng)
report(m_med)
```

## Model Specification

For quantile level ``\tau \in (0, 1)``, conditional quantile regression [koenker_bassett1978](@cite) models ``Q_\tau(y_i \mid x_i) = x_i' \beta(\tau)`` by minimizing the asymmetric piecewise-linear check loss:

```math
\hat{\beta}(\tau) = \arg\min_{\beta \in \mathbb{R}^k} \sum_{i=1}^{n} \rho_\tau(y_i - x_i' \beta), \qquad
\rho_\tau(u) = u \bigl(\tau - \mathbf{1}\{u < 0\}\bigr)
```

where:
- ``y_i \in \mathbb{R}`` is the scalar outcome and ``x_i \in \mathbb{R}^k`` is the covariate vector for observation ``i = 1, \dots, n``,
- ``\rho_\tau(u)`` weights positive residuals by ``\tau`` and negative residuals by ``1 - \tau``, reducing to least absolute deviations (LAD) median regression at ``\tau = 0.5``,
- ``\beta(\tau) \in \mathbb{R}^k`` measures the marginal effect of covariates on the ``\tau``-th conditional quantile of ``y`` given ``x``.

Unlike conditional mean regression, quantile regression allows covariate effects to vary across the lower, middle, and upper tails of the outcome distribution—capturing heteroskedastic scale effects and distributional heterogeneity—and remains invariant to monotone transformations of ``y`` (``Q_\tau(g(y) \mid x) = g(Q_\tau(y \mid x))`` for strictly increasing ``g``) [cameron_trivedi2005](@cite).

## Empirical Usage

### Heterogeneous Wage Returns Across the Distribution

Estimating a five-quantile grid (`[0.10, 0.25, 0.50, 0.75, 0.90]`) on the [mroz1987](@cite) working-women sample reveals how returns to schooling, experience, and urban location vary across the conditional wage distribution:

```@example qreg_ex
m_grid = estimate_qreg(mroz_qr, :lwage, [:educ_c, :exper_dec, :exper_dec2, :city],
                       [0.10, 0.25, 0.50, 0.75, 0.90]; cov_type=:sandwich)
report(m_grid)
```

Schooling exhibits positive returns throughout the distribution, with wider confidence intervals in the extreme tails where conditional density ``f_{u \mid x}(0)`` is lower. Each quantile column reports the Koenker–Machado pseudo-``R^2`` comparing the check-loss objective against an intercept-only quantile fit.

### Comparing Covariance Estimators Under Location-Scale Heteroskedasticity

When error variance depends on covariates (location-scale shifts ``y_i = \beta_0 + \beta_1 x_i + (1 + \gamma x_i)\varepsilon_i``), the true quantile slope ``\beta_1(\tau) = \beta_1 + \gamma F_\varepsilon^{-1}(\tau)`` varies systematically with ``\tau``, and homoskedastic sparsity standard errors (`:iid`) misstate tail precision. Compare `:iid`, `:sandwich`, and `:bootstrap` inference on a heteroskedastic cross-section:

```@example qreg_ex
d_qr = dgp_cross_section(rng; kind=:qreg, beta=[1.0, 1.2], N=240)
m_q_iid = estimate_qreg(d_qr.y, d_qr.X, [0.25, 0.50, 0.75];
                        cov_type=:iid, varnames=["const", "x1"])
m_q_sw  = estimate_qreg(d_qr.y, d_qr.X, [0.25, 0.50, 0.75];
                        cov_type=:sandwich, varnames=["const", "x1"])
report(m_q_sw)
```

### Interior-Point Solver Comparison

[`estimate_qreg`](@ref) defaults to the Portnoy–Koenker primal–dual interior-point method (`solver = :ipm`) for exact linear-programming optimality. Smoothed iteratively reweighted least squares (`solver = :irls`) is also available for cross-checking or smooth warm starts:

```@example qreg_ex
m_irls = estimate_qreg(mroz_qr, :lwage, [:educ_c, :exper_dec, :exper_dec2, :city], 0.5;
                       solver=:irls, cov_type=:sandwich)
report(m_irls)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `cov_type` | `Symbol` | `:iid` | Standard error estimator: `:iid` (Hall–Sheather sparsity), `:sandwich` (Powell kernel sandwich), or `:bootstrap` (xy-pair bootstrap). |
| `solver` | `Symbol` | `:ipm` | Optimization algorithm: `:ipm` (Portnoy–Koenker Mehrotra interior point) or `:irls` (smoothed IRLS). |
| `varnames` | `Union{Nothing,Vector{String}}` | `nothing` | Regressor labels matching the columns of `X`. |
| `n_boot` | `Int` | `500` | Number of xy-pair bootstrap replications when `cov_type = :bootstrap`. |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional integer seed overriding `rng` and recorded in `manifest`. |
| `rng` | `AbstractRNG` | `Random.default_rng()` | Random number generator for bootstrap replications. |
| `conf_level` | `Real` | `0.90` | Nominal confidence level (`DEFAULT_CI_MICRO`) for `confint` and `report`. |
| `max_iter` | `Union{Nothing,Int}` | `nothing` | Solver iteration cap (`nothing` selects solver-specific defaults). |
| `intercept` | `Bool` | `true` | Prepend a constant column when calling the `CrossSectionData` method. |

## Stored Results

| Field | Type | Description |
|---|---|---|
| `y`, `X` | `Vector{T}`, `Matrix{T}` | Outcome vector and regressor design matrix. |
| `taus` | `Vector{T}` | Vector of estimated quantile levels in ``(0, 1)``. |
| `beta` | `Matrix{T}` | Coefficient matrix (`k × n_tau`), one column per quantile. |
| `vcov_mats` | `Vector{Matrix{T}}` | Per-quantile ``k \times k`` asymptotic covariance matrices. |
| `stderr` | `Matrix{T}` | Per-quantile standard errors (`k × n_tau`). |
| `residuals`, `fitted` | `Matrix{T}` | Per-quantile residuals and fitted conditional quantiles (`n × n_tau`). |
| `objective` | `Vector{T}` | Minimized check-loss value at each quantile. |
| `pseudo_r2` | `Vector{T}` | Koenker–Machado ``1 - \hat{V}(\tau)/\hat{V}_0(\tau)`` pseudo-``R^2`` per quantile. |
| `varnames` | `Vector{String}` | Regressor column labels. |
| `se_type` | `Symbol` | Covariance estimator used (`:iid`, `:sandwich`, or `:bootstrap`). |
| `n_obs` | `Int` | Number of observations. |
| `converged` | `Vector{Bool}` | Per-quantile solver convergence indicator. |
| `alpha` | `T` | Significance level ``1 - \texttt{conf\_level}``. |
| `manifest` | `Union{ReproManifest,Nothing}` | Reproducibility manifest recording RNG metadata for bootstrap fits. |

Supported `StatsAPI` and reporting accessors on `QuantileRegModel{T}`: `report`, `coef`, `vcov`, `stderror`, `confint`, `residuals`, `fitted`, `predict`, `nobs`, `dof`, `dof_residual`.

## Methodology

### Primal–Dual Interior-Point Algorithm

The check-loss minimization is cast as a bounded-variable linear program with dual variable ``a \in [0, 1]^n`` solving ``\max_a y' a`` subject to ``X' a = (1 - \tau) X' \mathbf{1}_n`` and ``0 \le a_i \le 1``. [`estimate_qreg`](@ref) solves the KKT system via the Portnoy–Koenker [portnoy_koenker1997](@cite) Mehrotra predictor–corrector primal–dual interior-point method, achieving superlinear convergence in ``O(n k^2)`` work per iteration and returning dual-exact optimal solutions even with ties or mass points.

### Asymptotic Covariance Estimators

Under regularity conditions on the conditional error density ``f_i(0) = f_{u \mid x}(0 \mid x_i)`` [koenker_bassett1978](@cite), [wooldridge2010](@cite), the limiting distribution is:

```math
\sqrt{n}\bigl(\hat{\beta}(\tau) - \beta(\tau)\bigr) \xrightarrow{d} \mathcal{N}\!\left(0,\; \tau(1 - \tau)\, H(\tau)^{-1} J H(\tau)^{-1}\right), \qquad
H(\tau) = \lim_{n\to\infty} \frac{1}{n} \sum_{i=1}^{n} f_i(0)\, x_i x_i'
```

where:
- ``J = \lim_{n\to\infty} n^{-1} X' X`` is the regressor second-moment matrix,
- under `cov_type = :iid`, ``f_i(0) = f(0)`` is assumed constant and estimated via the Hall–Sheather quantile-difference sparsity bandwidth ``\hat{s}(\tau) = 1/\hat{f}(0)``,
- under `cov_type = :sandwich`, Powell's Gaussian kernel estimator approximates ``H(\tau)`` directly from scaled residuals ``\hat{u}_i / h_n``, remaining valid under arbitrary heteroskedasticity,
- under `cov_type = :bootstrap`, threaded xy-pair resampling with thread-count-invariant `Xoshiro` per-draw seeds estimates the full covariance matrix without density estimation.

Note that unrestricted quantile curves estimated independently across ``\tau`` can cross in sparse regions of covariate space; see [chernozhukov_fernandez_val_galichon2010](@cite) for rearrangement theory.

### Error Diagnostics

- `ArgumentError`: thrown when `size(X, 1) != length(y)`, `n <= k`, `tau` is empty or contains values outside ``(0, 1)``, `cov_type` is not in `(:iid, :sandwich, :bootstrap)`, `solver` is not in `(:ipm, :irls)`, `n_boot <= 0`, `max_iter < 1`, or `length(varnames) != k`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Least Squares Regression](@ref ols_wls), [Outlier-Robust Regression](@ref robust_regression), [Penalized Regression](@ref penalized_regression), [Quantile Factors](@ref quantile_factors), [Regression Econometrics API](@ref api_regression).
