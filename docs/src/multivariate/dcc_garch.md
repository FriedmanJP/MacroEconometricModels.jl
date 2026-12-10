# [Conditional Correlation GARCH](@id dcc_garch)

Conditional Correlation Multivariate GARCH models factor the time-varying ``n \times n`` conditional covariance matrix ``H_t`` into univariate conditional volatility margins and a conditional correlation matrix, guaranteeing positive semidefiniteness with only two dynamic correlation parameters regardless of dimension [bollerslev1990](@cite), [engle2002dcc](@cite). In `MacroEconometricModels.jl`, [`estimate_ccc`](@ref) fits Bollerslev's Constant Conditional Correlation model and [`estimate_dcc`](@ref) fits both Engle's Dynamic Conditional Correlation (`correction=:none`) and Aielli's consistency-corrected cDCC (`correction=:aielli`, [aielli2013](@cite)), paired with [`covariances`](@ref), [`correlations`](@ref), [`variances`](@ref), and multi-step [`forecast`](@ref).

## Syntax

```julia
# Constant Conditional Correlation (CCC) and Dynamic Conditional Correlation (DCC / cDCC)
m_ccc  = estimate_ccc(Y, p=1, q=1)
m_dcc  = estimate_dcc(Y, p=1, q=1; correction=:none, max_iter=2000)
m_cdcc = estimate_dcc(Y, p=1, q=1; correction=:aielli, max_iter=2000)

# Conditional covariance, correlation, and variance path accessors
H = covariances(m_dcc)     # n × n × T conditional covariance matrices
R = correlations(m_dcc)    # n × n × T conditional correlation matrices
V = variances(m_dcc)       # T × n conditional variance matrix

# Multi-step conditional covariance forecasting
fc = forecast(m_dcc, h)
```

`estimate_ccc` and `estimate_dcc` accept both `AbstractMatrix` and multi-column `TimeSeriesData` inputs directly.

## Quick Start

```@setup mgarch_dcc
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(202636)

# Post-Bretton Woods monthly FX log-returns (JPY/USD, USD/GBP, CHF/USD) from FRED-MD
md = load_example(:fred_md)
fx_raw = md.data[181:720, [87, 88, 86]]   # EXJPUSx, EXUSUKx, EXSZUSx (1974-2018)
Y_fx = 100.0 .* diff(log.(fx_raw); dims=1)
```

Estimate Bollerslev's Constant Conditional Correlation `CCC-GARCH(1,1)` model on the trivariate monthly exchange-rate return panel:

```@example mgarch_dcc
m_ccc = estimate_ccc(Y_fx)
report(m_ccc)
```

Estimate Engle's Dynamic Conditional Correlation `DCC-GARCH(1,1)` model on the same exchange-rate returns:

```@example mgarch_dcc
m_dcc = estimate_dcc(Y_fx; correction=:none, max_iter=2000)
report(m_dcc)
```

## Model Specification

Given demeaned multivariate return innovations ``\varepsilon_t = y_t - \hat{\mu} \in \mathbb{R}^n``, correlation-decomposed MGARCH models ([bollerslev1990](@cite), [engle2002dcc](@cite), [aielli2013](@cite)) factor the conditional covariance matrix ``H_t = \mathbb{E}_{t-1}[\varepsilon_t \varepsilon_t']`` into univariate GARCH(``p, q``) standard deviations [bollerslev1986](@cite) and a conditional correlation matrix ``R_t``:

```math
H_t = D_t R_t D_t, \qquad
D_t = \operatorname{diag}\bigl(\sigma_{1,t}, \dots, \sigma_{n,t}\bigr), \qquad
z_t = D_t^{-1} \varepsilon_t
```

```math
Q_t = (1 - a - b)\bar{Q} + a \, u_{t-1} u_{t-1}' + b \, Q_{t-1}, \qquad
R_t = \operatorname{diag}(Q_t)^{-1/2} Q_t \operatorname{diag}(Q_t)^{-1/2}
```

where:
- ``\sigma_{i,t}^2`` is estimated per series via univariate `estimate_garch(Y[:, i], p, q)` [engle1982](@cite), [bollerslev1986](@cite) and stored in `m.margins`,
- ``\bar{Q} = T^{-1} \sum_{t=1}^{T} z_t z_t'`` is the correlation-targeting matrix of standardized residuals,
- `CCC` (`estimate_ccc`) fixes ``R_t \equiv R = \operatorname{diag}(\bar{Q})^{-1/2} \bar{Q} \operatorname{diag}(\bar{Q})^{-1/2}``, nesting inside DCC at ``a = b = 0``,
- standard `DCC` (`correction=:none`) sets ``u_t = z_t`` with ``a, b \ge 0`` and ``a + b < 1``,
- consistent `cDCC` (`correction=:aielli`) sets ``u_t = q_t^* = \operatorname{diag}(Q_t)^{1/2} z_t``, ensuring ``\mathbb{E}[q_t^* q_t^{*\prime} \mid \mathcal{F}_{t-1}] = Q_t`` so correlation targeting is consistent [aielli2013](@cite).

## Empirical Usage

### Consistency-Corrected Dynamic Correlations (cDCC)

In standard DCC, ``\mathbb{E}[z_t z_t' \mid \mathcal{F}_{t-1}] = R_t \ne Q_t``, introducing a small asymptotic bias in the correlation-targeting intercept whenever correlations fluctuate widely. Setting `correction=:aielli` resolves this martingale-difference discrepancy cleanly:

```@example mgarch_dcc
m_cdcc = estimate_dcc(Y_fx; correction=:aielli, max_iter=2000)
report(m_cdcc)
```

Because DCC nests CCC at ``a = b = 0``, the joint quasi-log-likelihood of `m_dcc` dominates `m_ccc` whenever exchange-rate co-movement varies over time, while every covariance matrix ``H_t`` along `covariances(m_dcc)` remains strictly positive definite and every pairwise entry of `correlations(m_dcc)` remains strictly inside ``[-1, 1]``.

### Multi-Step Conditional Covariance Forecasting

Calling [`forecast`](@ref) projects both univariate GARCH margins and the quasi-correlation matrix ``h`` steps ahead via closed-form deterministic recursions:

```math
\hat{Q}_{T+k} = \bigl(1 - (a + b)^{k-1}\bigr)\bar{R} + (a + b)^{k-1} Q_{T+1}, \qquad
\hat{H}_{T+k} = \hat{D}_{T+k} \hat{R}_{T+k} \hat{D}_{T+k}
```

where:
- ``\hat{D}_{T+k} = \operatorname{diag}(\sqrt{\hat{h}_{1,T+k}}, \dots, \sqrt{\hat{h}_{n,T+k}})`` collects exact multi-step univariate GARCH(``p, q``) variance forecasts across the ``n`` margins,
- ``Q_{T+1}`` updates from the terminal standardized residual ``z_T`` (with Aielli rescaling under `correction=:aielli`) and ``\hat{R}_{T+k} = \operatorname{diag}(\hat{Q}_{T+k})^{-1/2} \hat{Q}_{T+k} \operatorname{diag}(\hat{Q}_{T+k})^{-1/2}`` reverts geometrically toward ``\bar{R}`` at rate ``a + b``.

```@example mgarch_dcc
fc_dcc = forecast(m_dcc, 6)
report(fc_dcc)
```

Pairwise time-varying correlation trajectories and date-``t`` covariance heatmaps can be plotted via `plot_result(m_dcc; view=:correlations)` and `plot_result(m_dcc; view=:covariance_heatmap, at=size(Y_fx, 1))`.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `p` | `Int` | `1` | Positional optional GARCH persistence order passed to each univariate margin (`estimate_ccc`, `estimate_dcc`). |
| `q` | `Int` | `1` | Positional optional ARCH innovation order passed to each univariate margin (`estimate_ccc`, `estimate_dcc`). |
| `correction` | `Symbol` | `:none` | Correlation recursion in `estimate_dcc`: `:none` (Engle DCC) or `:aielli` (Aielli cDCC). |
| `max_iter` | `Int` | `2000` | Maximum second-stage Nelder–Mead iterations in `estimate_dcc`. |

## Stored Results

| Result Type | Key Fields | Accessors and Post-Estimation Verbs |
|---|---|---|
| `MGARCHModel{T}` | `Y` (`T×n`), `mu`, `margins` (`Vector{GARCHModel{T}}`), `H` (`n×n×T`), `R` (`Matrix{T}` for CCC; `Array{T,3}` for DCC), `Rbar`, `params`, `param_names`, `param_vcov`, `loglik`, `aic`, `bic`, `kind`, `correction`, `bekk_kind`, `converged`, `n` | `report`, `covariances`, `correlations`, `variances`, `coef`, `stderror`, `predict`, `loglikelihood`, `aic`, `bic`, `nobs`, `dof`, `islinear`, `forecast`, `plot_result` |
| `MGARCHForecast{T}` | `covariance` (`n×n×h`), `horizon`, `kind`, `n` | `report`, `point_forecast`, `point_estimate`, `has_uncertainty` |

## Methodology

Estimation proceeds in two QMLE stages [engle2002dcc](@cite). Stage 1 fits independent univariate `GARCH(p, q)` models to each column of `Y` via [`estimate_garch`](@ref) and extracts standardized residuals ``z_t = D_t^{-1} \varepsilon_t``. Stage 2 holds the margins fixed and maximizes the correlation quasi-log-likelihood:

```math
\ell_c(a, b) = -\frac{1}{2} \sum_{t=1}^{T} \left( \ln |R_t| + z_t' R_t^{-1} z_t \right)
```

where:
- unconstrained optimizer coordinates ``\theta \in \mathbb{R}^2`` map smoothly onto the stationarity simplex via ``s = \sigma(\theta_1) = a + b \in (0, 1)``, ``\lambda = \sigma(\theta_2)``, ``a = s\lambda``, ``b = s(1 - \lambda)``, enforcing ``a > 0, b > 0, a + b < 1`` automatically,
- two-pass Nelder–Mead optimization locates the global correlation QMLE without gradient blow-ups near the simplex boundary.

Second-stage standard errors returned by `stderror(m)` evaluate the Bollerslev–Wooldridge QML sandwich ``\hat{V} = \hat{H}^{-1} (\hat{S}' \hat{S}) \hat{H}^{-1}`` using a numerical observed-information Hessian ``\hat{H}`` and exact `ForwardDiff` per-observation score matrix ``\hat{S}`` in natural parameter space. Univariate margin standard errors remain directly accessible via `stderror(m.margins[i])`.

### Error Diagnostics

- `ArgumentError`: thrown when `Y` has fewer than 2 columns (`n < 2`), fewer than 2 rows (`T < 2`), contains `NaN` or `Inf`, receives an unrecognized `correction` symbol, `max_iter < 1`, or forecast horizon `h < 1`.
- Non-convergence warning: emitted if either a margin fit or the second-stage optimizer fails to converge (`m.converged == false`); increase `max_iter` on noisy or near-integrated correlation processes.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [BEKK Covariance GARCH](@ref bekk_garch), [ARCH and GARCH Models](@ref arch_garch), [Asymmetric GARCH Models](@ref asymmetric_garch), [Stochastic Volatility Models](@ref stochastic_volatility), [Multivariate Time Series API](@ref api_multivariate).
