# [ARIMA Models](@id arima)

Autoregressive integrated moving-average models characterize short-memory persistence, stochastic trends, and multi-step forecasts in univariate macroeconomic series. This page documents [`estimate_ar`](@ref), [`estimate_ma`](@ref), [`estimate_arma`](@ref), [`estimate_arima`](@ref), automatic order selection ([`select_arima_order`](@ref), [`auto_arima`](@ref), [`ic_table`](@ref)), and multi-step forecasting ([`forecast`](@ref)).

## Syntax

```julia
# AR, MA, ARMA, and ARIMA estimators
m_ar    = estimate_ar(y, p; method=:ols, include_intercept=true, max_iter=500, dates=nothing)
m_ma    = estimate_ma(y, q; method=:css_mle, include_intercept=true, max_iter=500, dates=nothing)
m_arma  = estimate_arma(y, p, q; method=:css_mle, include_intercept=true, max_iter=500, dates=nothing)
m_arima = estimate_arima(y, p, d, q; method=:css_mle, include_intercept=true, max_iter=500, dates=nothing)

# Information-criterion order selection
sel     = select_arima_order(y, max_p, max_q; criterion=:bic, d=0, method=:css_mle, include_intercept=true)
m_auto  = auto_arima(y; max_p=5, max_q=5, max_d=2, criterion=:bic, method=:css_mle, include_intercept=true, stepwise=true)
tbl     = ic_table(sel; criterion=:bic)

# Multi-step forecasting
fc      = forecast(model, h; conf_level=DEFAULT_CI_MACRO)
```

All four estimation functions accept real `AbstractVector` inputs or single-variable [`TimeSeriesData`](@ref) containers and preserve date strings when provided.

## Quick Start

Estimate an `ARMA(1, 1)` model on quarterly U.S. CPI inflation (`CPIAUCSL` from `:fred_qd`, percentage log-difference) and generate an eight-quarter-ahead forecast with analytical prediction intervals:

```@example arima_mod
using MacroEconometricModels

qd = load_example(:fred_qd)
y_inf = 100.0 .* diff(log.(filter(isfinite, qd[:, "CPIAUCSL"])))

m_arma = estimate_arma(y_inf, 1, 1)
report(m_arma)

fc_arma = forecast(m_arma, 8)
report(fc_arma)
```

## Model Specification

An ``\operatorname{ARIMA}(p, d, q)`` process [box_jenkins1970](@cite), [hamilton1994](@cite) models the ``d``-times differenced series ``w_t = (1 - L)^d y_t`` as a stationary, invertible ``\operatorname{ARMA}(p, q)`` process:

```math
\phi(L)(1 - L)^d y_t = c + \theta(L)\varepsilon_t, \qquad \varepsilon_t \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma^2)
```

where:
- ``\phi(L) = 1 - \phi_1 L - \cdots - \phi_p L^p`` is the autoregressive lag polynomial with all roots strictly outside the unit circle
- ``\theta(L) = 1 + \theta_1 L + \cdots + \theta_q L^q`` is the moving-average lag polynomial with all roots strictly outside the unit circle
- ``d \in \mathbb{Z}_{\ge 0}`` is the regular differencing order (`0` for stationary `AR`/`MA`/`ARMA` models)
- ``c`` is the intercept on the differenced series, related to the stationary process mean ``\mu`` by ``c = \mu\bigl(1 - \sum_{i=1}^p \phi_i\bigr)``, and ``\sigma^2`` is the innovation variance

Multi-step forecasts project the conditional expectation recursively and compute ``h``-step forecast-error variances from the infinite moving-average ``\psi``-weights of the full non-differenced operator ``\phi^*(L) = \phi(L)(1 - L)^d``:

```math
\operatorname{Var}(y_{T+h} \mid \mathcal{F}_T) = \sigma^2 \sum_{j=0}^{h-1} \psi_j^2, \qquad \psi_0 = 1
```

where:
- ``\psi_j`` are the coefficients of ``\psi(L) = \theta(L) / \phi^*(L)``
- For stationary models (``d = 0``), forecast variances converge monotonically to the unconditional variance; for integrated models (``d \ge 1``), forecast intervals widen without bound as ``h \to \infty``

## Empirical Usage

### Autoregressive Estimation

For pure autoregressive processes, [`estimate_ar`](@ref) defaults to closed-form OLS (`method=:ols`, with `:mle` available for exact Gaussian Kalman likelihood). Fitting an `AR(2)` model to quarterly U.S. CPI inflation and projecting eight quarters ahead illustrates mean-reverting inflation forecasts with bounded uncertainty bands:

```@example arima_mod
m_ar = estimate_ar(y_inf, 2)
report(m_ar)

fc_ar = forecast(m_ar, 8)
fig_ar = plot_result(fc_ar; history=y_inf, n_history=30)
fig_arma = plot_result(fc_arma; history=y_inf, n_history=30)
report(fc_ar)
```

![AR(2) multi-step forecast with prediction intervals](../assets/plots/forecast_ar.svg)
![AR(2) multi-step forecast with prediction intervals (dark)](../assets/plots/forecast_ar_dark.svg)

![ARMA(2,1) multi-step forecast with prediction intervals](../assets/plots/forecast_arma.svg)
![ARMA(2,1) multi-step forecast with prediction intervals (dark)](../assets/plots/forecast_arma_dark.svg)

### Integrated Levels Forecasting

Modeling log U.S. industrial production (`INDPRO`, ``100 \times \ln(\text{INDPRO})``) directly in levels via [`estimate_arima`](@ref) with ``d = 1`` integrates drift and short-run dynamics automatically when constructing level forecasts and expanding prediction intervals:

```@example arima_mod
y_ip = 100.0 .* log.(filter(isfinite, qd[:, "INDPRO"]))

m_arima = estimate_arima(y_ip, 1, 1, 1)
report(m_arima)

fc_arima = forecast(m_arima, 8)
fig_arima = plot_result(fc_arima; history=y_ip, n_history=30)
report(fc_arima)
```

![ARIMA(1,1,0) integrated multi-step forecast with prediction intervals](../assets/plots/forecast_arima.svg)
![ARIMA(1,1,0) integrated multi-step forecast with prediction intervals (dark)](../assets/plots/forecast_arima_dark.svg)

### Automatic Order Selection

[`select_arima_order`](@ref) evaluates every ``(p, q)`` pair over a fixed conditioning window so AIC and BIC values are strictly comparable across candidate orders, while [`auto_arima`](@ref) determines ``d`` via iterated Augmented Dickey-Fuller unit-root tests [dickey_fuller1979](@cite) and searches ``(p, q)`` via the Hyndman-Khandakar stepwise procedure [hyndman_khandakar2008](@cite):

```@example arima_mod
sel_inf = select_arima_order(y_inf, 2, 2; criterion=:bic, method=:css)
report(sel_inf)

m_auto = auto_arima(y_inf; max_p=3, max_q=2, max_d=1, criterion=:bic, method=:css)
report(m_auto)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:ols` (`estimate_ar`), `:css_mle` (`ma`, `arma`, `arima`, selection) | Estimation backend: `:ols` (`estimate_ar` only), `:css`, `:mle`, or `:css_mle` |
| `include_intercept` | `Bool` | `true` | Include constant term ``c`` on the differenced series |
| `max_iter` | `Int` | `500` | Maximum L-BFGS iterations for `:css`, `:mle`, and `:css_mle` |
| `dates` | `Union{Nothing,Vector{String}}` | `nothing` | Optional observation date labels forwarded to model and forecast structs |
| `criterion` | `Symbol` | `:bic` | Information criterion in `select_arima_order`, `auto_arima`, and `ic_table`: `:aic` or `:bic` |
| `d` | `Int` | `0` | Regular differencing order in `select_arima_order` |
| `max_p` | `Int` | `5` | Upper bound on AR lag order in `auto_arima` |
| `max_q` | `Int` | `5` | Upper bound on MA lag order in `auto_arima` |
| `max_d` | `Int` | `2` | Maximum regular differencing order tested by `auto_arima` |
| `stepwise` | `Bool` | `true` | Use Hyndman-Khandakar stepwise neighborhood search (`true`) or exhaustive grid (`false`) in `auto_arima` |
| `conf_level` | `Real` | `DEFAULT_CI_MACRO` (`0.68`) | Prediction-interval coverage probability in `(0, 1)` for `forecast` |

## Stored Results

All four fitted models subtype [`AbstractARIMAModel`](@ref) and implement the full `StatsAPI` interface (`coef`, `stderror`, `vcov`, `confint`, `residuals`, `fitted`, `predict`, `loglikelihood`, `aic`, `bic`, `nobs`, `dof`, `dof_residual`, `r2`, `islinear`), order accessors (`ar_order`, `ma_order`, `diff_order`), [`forecast`](@ref), [`report`](@ref), and `Tables.jl` extraction.

| Type | Fields | Accessors |
|---|---|---|
| [`ARModel`](@ref)`{T}` / [`MAModel`](@ref)`{T}` / [`ARMAModel`](@ref)`{T}` | `y::Vector{T}`, `p::Int`, `q::Int`, `c::T`, `phi::Vector{T}`, `theta::Vector{T}`, `sigma2::T`, `residuals::Vector{T}`, `fitted::Vector{T}`, `loglik::T`, `aic::T`, `bic::T`, `method::Symbol`, `converged::Bool`, `iterations::Int`, `dates::Union{Nothing,Vector{String}}` | Full `StatsAPI`, `ar_order`, `ma_order`, `diff_order`, `forecast`, `report`, `plot_result` |
| [`ARIMAModel`](@ref)`{T}` | Same plus `y_diff::Vector{T}` and `d::Int` | Full `StatsAPI`, `ar_order`, `ma_order`, `diff_order`, `forecast`, `report`, `plot_result` |
| [`ARIMAForecast`](@ref)`{T}` | `forecast::Vector{T}`, `ci_lower::Vector{T}`, `ci_upper::Vector{T}`, `se::Vector{T}`, `horizon::Int`, `conf_level::T`, `dates::Union{Nothing,Vector{String}}` | `point_forecast`, `lower_bound`, `upper_bound`, `forecast_horizon`, `report`, `plot_result` |
| [`ARIMAOrderSelection`](@ref)`{T,M}` | `best_p_aic`, `best_q_aic`, `best_p_bic`, `best_q_bic`, `aic_matrix`, `bic_matrix`, `best_model_aic`, `best_model_bic` | `ic_table`, `report` |

## Methodology

### Exact Kalman State-Space Likelihood

Under `method=:css_mle` and `method=:mle`, [`estimate_ma`](@ref), [`estimate_arma`](@ref), and [`estimate_arima`](@ref) represent the stationary ``\operatorname{ARMA}(p, q)`` block in Harvey's companion state space [harvey1989](@cite) of dimension ``r = \max(p, q + 1)`` with observation vector ``Z = [1, \theta_1, \ldots, \theta_{r-1}]``, state-shock loading ``R = [1, 0, \ldots, 0]'``, and zero observation noise ``H = 0``. Starting from conditional sum-of-squares (`:css`) warm-start estimates, L-BFGS maximizes the exact Gaussian prediction-error log-likelihood while maintaining stationary AR and invertible MA polynomials. Because the Kalman likelihood centers observations around the process mean ``\mu``, the stored intercept is recovered post-estimation via ``c = \mu(1 - \sum_{i=1}^p \phi_i)`` so recursive predictions remain unbiased on non-zero-mean series.

### Common-Sample Information Criteria

In [`select_arima_order`](@ref) under `method=:css`, every candidate ``(p, q)`` on ``0 \le p \le \text{max\_p}, \; 0 \le q \le \text{max\_q}`` is scored on the identical conditioning window ``t = \max(\text{max\_p}, \text{max\_q}) + 1, \ldots, n`` so lag-dependent sample loss never biases AIC or BIC rankings. Standard errors for `:mle` and `:css_mle` are derived from the numerical Hessian of the negative log-likelihood at the optimum.

### Error Diagnostics

- `ArgumentError`: thrown if `length(y) < 10`, orders `p`, `d`, or `q` are negative, `method` or `criterion` is unrecognized, `h < 1`, or `conf_level` lies outside `(0, 1)`.
- `DataValidationError`: thrown if `y` contains non-finite (`NaN` or `Inf`) observations.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Seasonal ARIMA Models](@ref sarima), [Fractional Integration Models](@ref arfima), [Unobserved Components Models](@ref unobserved_components), [Autocorrelation Analysis](@ref autocorrelation), [Classical Unit Root Tests](@ref classical_unit_root), [Univariate Time Series API](@ref api_timeseries).
