# [BEKK Covariance GARCH](@id bekk_garch)

BEKK Multivariate GARCH models parameterize the conditional covariance matrix ``H_t \in \mathbb{R}^{n \times n}`` directly as a quadratic recursion in lagged return outer products and lagged covariances, guaranteeing symmetric positive semidefiniteness by algebraic construction without separating univariate margins [engle_kroner1995](@cite). In `MacroEconometricModels.jl`, [`estimate_bekk`](@ref) implements one-step Gaussian QMLE for variance-targeted scalar and diagonal `BEKK(1,1)` models with Bollerslev–Wooldridge sandwich standard errors, covariance path accessors ([`covariances`](@ref), [`variances`](@ref), [`correlations`](@ref)), and multi-step covariance [`forecast`](@ref).

## Syntax

```julia
# Variance-targeted scalar and diagonal BEKK(1,1)
m_scalar = estimate_bekk(Y; kind=:scalar, max_iter=nothing)
m_diag   = estimate_bekk(Y; kind=:diagonal, max_iter=nothing)

# Conditional covariance, variance, and unconditional correlation accessors
H = covariances(m_diag)    # n × n × T conditional covariance matrices
V = variances(m_diag)      # T × n conditional variance matrix
R = correlations(m_diag)   # n × n × T broadcast unconditional targeting correlation

# Multi-step conditional covariance forecasting
fc = forecast(m_diag, h)
```

`estimate_bekk` also accepts multi-column `TimeSeriesData` containers directly.

## Quick Start

```@setup mgarch_bekk
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(202637)

# Post-Bretton Woods monthly FX log-returns (JPY/USD and USD/GBP) from FRED-MD
md = load_example(:fred_md)
fx_raw = md.data[181:720, [87, 88]]       # EXJPUSx, EXUSUKx (1974-2018)
Y_fx = 100.0 .* diff(log.(fx_raw); dims=1)
```

Estimate a variance-targeted scalar `BEKK(1,1)` model directly on the bivariate exchange-rate return covariance path:

```@example mgarch_bekk
m_scalar = estimate_bekk(Y_fx; kind=:scalar)
report(m_scalar)
```

Estimate a variance-targeted diagonal `BEKK(1,1)` model allowing series-specific news and persistence dynamics:

```@example mgarch_bekk
m_diag = estimate_bekk(Y_fx; kind=:diagonal)
report(m_diag)
```

## Model Specification

Unlike two-step correlation-decomposed models ([bollerslev1990](@cite), [engle2002dcc](@cite)), BEKK(1,1) ([engle_kroner1995](@cite)) estimates the joint conditional covariance dynamics of demeaned returns ``\varepsilon_t = y_t - \hat{\mu} \in \mathbb{R}^n`` in a single Gaussian quasi-maximum-likelihood step (`m.margins` is empty). Variance targeting fixes the constant intercept matrix so the unconditional covariance equals the sample covariance ``\bar{\Sigma} = T^{-1} \sum_{t=1}^{T} \varepsilon_t \varepsilon_t'``:

```math
\begin{aligned}
\text{Scalar BEKK}: \quad & H_t = (1 - a - b)\bar{\Sigma} + a \, \varepsilon_{t-1}\varepsilon_{t-1}' + b \, H_{t-1} \\
\text{Diagonal BEKK}: \quad & H_t = \tilde{C} + A \, \varepsilon_{t-1}\varepsilon_{t-1}' A + B \, H_{t-1} B, \qquad \tilde{C} = \bar{\Sigma} \odot \bigl(\mathbf{1}\mathbf{1}' - a a' - b b'\bigr)
\end{aligned}
```

where:
- ``a, b \ge 0`` with ``a + b < 1`` govern common news response and persistence in scalar BEKK (`kind=:scalar`), requiring only 2 dynamic parameters in any dimension ``n``,
- ``A = \operatorname{diag}(a_1, \dots, a_n)`` and ``B = \operatorname{diag}(b_1, \dots, b_n)`` satisfy ``a_i^2 + b_i^2 < 1`` for every ``i = 1, \dots, n`` in diagonal BEKK (`kind=:diagonal`), yielding ``2n`` dynamic parameters,
- ``\odot`` denotes the Hadamard elementwise product; because ``\bar{\Sigma}`` is positive definite and ``\mathbf{1}\mathbf{1}' - a a' - b b'`` is positive semidefinite whenever ``a_i^2 + b_i^2 < 1``, every ``H_t`` is positive definite by the Schur product theorem.

## Empirical Usage

### Scalar Versus Diagonal Covariance Persistence

Scalar BEKK imposes identical news and persistence decay ``(a, b)`` on every variance and covariance entry, providing a parsimonious benchmark in high dimensions. Diagonal BEKK relaxes that restriction so each series has its own shock sensitivity ``a_i`` and persistence ``b_i``, while covariance entry ``(i, j)`` evolves with cross-impact ``a_i a_j`` and cross-persistence ``b_i b_j``. Note that for BEKK models, `correlations(m)` returns the constant unconditional targeting correlation matrix ``\bar{R}``, whereas time-varying implied conditional correlations are recovered directly from ``H_{ij,t} / \sqrt{H_{ii,t} H_{jj,t}}`` via `covariances(m)` and `variances(m)`.

### Multi-Step Conditional Covariance Forecasting

Calling [`forecast`](@ref) iterates the BEKK conditional expectation analytically ``h`` steps forward toward the unconditional covariance ``\bar{\Sigma}``:

```math
\begin{aligned}
\text{Scalar BEKK}: \quad & \hat{H}_{T+k} = (1 - a - b)\bar{\Sigma} + (a + b)\hat{H}_{T+k-1} \qquad (k \ge 2) \\
\text{Diagonal BEKK}: \quad & \hat{H}_{T+k} = \tilde{C} + \bigl(a a' + b b'\bigr) \odot \hat{H}_{T+k-1} \qquad (k \ge 2)
\end{aligned}
```

where:
- ``\hat{H}_{T+1}`` is initialized from the realized terminal return outer product ``\varepsilon_T \varepsilon_T'`` and terminal covariance ``H_T``,
- for ``k \ge 2``, replacing ``\varepsilon_{T+k-1}\varepsilon_{T+k-1}'`` by ``\hat{H}_{T+k-1}`` delivers exact analytical covariance forecasts converging geometrically to ``\bar{\Sigma}``.

```@example mgarch_bekk
fc_bekk = forecast(m_diag, 6)
report(fc_bekk)
```

For synthetic Monte Carlo benchmarks, `dgp_mgarch(rng; kind=:bekk, n_vars=2, T=500, burn=100)` simulates stationary BEKK covariance paths with known ground-truth parameters.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `kind` | `Symbol` | `:scalar` | BEKK parameterization: `:scalar` (2 parameters) or `:diagonal` (`2n` parameters). |
| `max_iter` | `Union{Int,Nothing}` | `nothing` | Nelder–Mead iteration cap (`nothing` defaults to `3000` for `:scalar` and `5000` for `:diagonal`). |

## Stored Results

| Result Type | Key Fields | Accessors and Post-Estimation Verbs |
|---|---|---|
| `MGARCHModel{T}` | `Y` (`T×n`), `mu`, `margins` (empty for BEKK), `H` (`n×n×T`), `R` (unconditional `Matrix{T}`), `Rbar`, `params`, `param_names`, `param_vcov`, `loglik`, `aic`, `bic`, `kind` (`:bekk`), `correction` (`:none`), `bekk_kind` (`:scalar` or `:diagonal`), `converged`, `n` | `report`, `covariances`, `correlations`, `variances`, `coef`, `stderror`, `predict`, `loglikelihood`, `aic`, `bic`, `nobs`, `dof`, `islinear`, `forecast`, `plot_result` |
| `MGARCHForecast{T}` | `covariance` (`n×n×h`), `horizon`, `kind`, `n` | `report`, `point_forecast`, `point_estimate`, `has_uncertainty` |

## Methodology

One-step Gaussian QMLE maximizes the full multivariate conditional log-likelihood [engle_kroner1995](@cite), [bollerslev1986](@cite):

```math
\ell(\theta) = -\frac{1}{2} \sum_{t=1}^{T} \left( n \ln(2\pi) + \ln |H_t| + \varepsilon_t' H_t^{-1} \varepsilon_t \right)
```

where:
- under `kind=:scalar`, unconstrained parameters map to ``s = \sigma(\theta_1) = a + b \in (0, 1)``, ``a = s \sigma(\theta_2)``, ``b = s(1 - \sigma(\theta_2))``,
- under `kind=:diagonal`, per-series unconstrained pairs map to ``s_i = \sigma(\theta_{i,1}) = a_i^2 + b_i^2 \in (0, 1)``, ``a_i = \sqrt{s_i \sigma(\theta_{i,2})}``, ``b_i = \sqrt{s_i (1 - \sigma(\theta_{i,2}))}``, guaranteeing covariance stationarity and strict positive definiteness at every optimizer evaluation,
- two-pass Nelder–Mead finds the global QMLE without requiring constrained interior-point barriers.

Standard errors (`stderror(m)`) compute the Bollerslev–Wooldridge QML sandwich ``\hat{V} = \hat{H}^{-1} (\hat{S}' \hat{S}) \hat{H}^{-1}`` using the numerical observed-information Hessian ``\hat{H}`` and exact `ForwardDiff` per-observation score matrix ``\hat{S}`` in natural parameter space [engle1982](@cite).

### Error Diagnostics

- `ArgumentError`: thrown when `Y` has fewer than 2 series (`n < 2`), fewer than 2 observations (`T < 2`), contains `NaN` or `Inf`, receives an invalid `kind` (must be `:scalar` or `:diagonal`), `max_iter < 1`, or forecast horizon `h < 1`.
- Non-convergence warning: emitted whenever Nelder–Mead exhausts `max_iter` without certifying convergence (`m.converged == false`); pass a larger `max_iter` on high-dimensional or persistent return panels.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Conditional Correlation GARCH](@ref dcc_garch), [ARCH and GARCH Models](@ref arch_garch), [Asymmetric GARCH Models](@ref asymmetric_garch), [Long-Memory Volatility Models](@ref long_memory_garch), [Multivariate Time Series API](@ref api_multivariate).
