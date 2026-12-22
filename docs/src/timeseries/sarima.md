# [Seasonal ARIMA Models](@id sarima)

Multiplicative seasonal autoregressive integrated moving-average models capture both short-run serial correlation and recurring within-year seasonality at quarterly or monthly frequencies. This page documents [`estimate_sarima`](@ref), automatic seasonal order identification via [`auto_sarima`](@ref), and multi-step seasonal forecasting via [`forecast`](@ref).

```@setup sarima_mod
using MacroEconometricModels, Statistics

# US Census monthly NSA retail sales (2011M01–2025M12) and BEA quarterly NSA Real GDP (2002Q1–2025Q4)
nsa_m     = load_example(:us_nsa)
nsa_q     = load_example(:us_nsa_q)
rsx_15y   = nsa_m["2011M01" => "2025M12", ["RSXFSN"]]
log_rsx   = 100.0 .* log.(rsx_15y[:, "RSXFSN"])
rsx_dts   = string.(dates(rsx_15y))
gdp_q     = nsa_q[:, ["ND000334Q"]]
log_gdp_q = 100.0 .* log.(gdp_q[:, "ND000334Q"])
gdp_dts   = string.(dates(gdp_q))
```

## Syntax

```julia
# Multiplicative SARIMA(p, d, q)(P, D, Q)_s estimation
m = estimate_sarima(y, p, d, q, P, D, Q, s;
                    method=:css_mle, include_intercept=true,
                    max_iter=500, dates=nothing)

# Automatic seasonal differencing and order selection
m_auto = auto_sarima(y, s; d=nothing, D=nothing,
                     max_p=2, max_q=2, max_P=1, max_Q=1,
                     criterion=:aic, method=:css_mle,
                     include_intercept=true, dates=nothing)

# Multi-step seasonal forecasting
fc = forecast(m, h; conf_level=DEFAULT_CI_MACRO)
```

Both [`estimate_sarima`](@ref) and [`auto_sarima`](@ref) accept real `AbstractVector` inputs or single-variable [`TimeSeriesData`](@ref) containers.

## Quick Start

Estimate the classic Box-Jenkins multiplicative airline model ``\operatorname{SARIMA}(0, 1, 1)(0, 1, 1)_{12}`` on US Census monthly NSA Advance Retail Sales (`100 * log(RSXFSN)`, 2011M01–2025M12) [census_bea_nsa](@cite):

```@example sarima_mod
m_ret = estimate_sarima(log_rsx, 0, 1, 1, 0, 1, 1, 12;
                        include_intercept=false, dates=rsx_dts)
report(m_ret)
```

Forecast twelve monthly periods ahead, propagating both regular trend momentum and the repeating 12-month holiday retail cycle:

```@example sarima_mod
fc_ret = forecast(m_ret, 12)
report(fc_ret)
```

## Model Specification

A multiplicative ``\operatorname{SARIMA}(p, d, q)(P, D, Q)_s`` process [box_jenkins1970](@cite), [hamilton1994](@cite) combines regular lag polynomials in ``L`` with seasonal lag polynomials in ``L^s`` at seasonal period ``s \ge 2`` (`4` for quarterly data, `12` for monthly data):

```math
\Phi_P(L^s)\,\phi_p(L)\,(1 - L)^d (1 - L^s)^D y_t = c + \Theta_Q(L^s)\,\theta_q(L)\,\varepsilon_t, \qquad \varepsilon_t \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma^2)
```

where:
- ``\phi_p(L) = 1 - \phi_1 L - \cdots - \phi_p L^p`` and ``\theta_q(L) = 1 + \theta_1 L + \cdots + \theta_q L^q`` are the non-seasonal AR and MA polynomials
- ``\Phi_P(L^s) = 1 - \Phi_1 L^s - \cdots - \Phi_P L^{Ps}`` and ``\Theta_Q(L^s) = 1 + \Theta_1 L^s + \cdots + \Theta_Q L^{Qs}`` are the seasonal AR and MA polynomials
- ``(1 - L)^d (1 - L^s)^D`` applies ``d`` regular differences and ``D`` seasonal differences to produce a stationary working series ``w_t``
- ``c`` is the intercept on ``w_t`` (typically omitted when ``d + D \ge 2`` to avoid imposing a quadratic trend) and ``\sigma^2`` is the Gaussian innovation variance

Expanding the multiplicative products yields effective AR and MA polynomials of orders ``p_{\text{eff}} = p + P s`` and ``q_{\text{eff}} = q + Q s``:

```math
\phi^*(L) = \phi_p(L)\,\Phi_P(L^s), \qquad \theta^*(L) = \theta_q(L)\,\Theta_Q(L^s)
```

where:
- ``\phi^*(L)`` and ``\theta^*(L)`` enforce parsimonious multiplicative cross-restrictions (for example, in the airline model ``(0,1,1)(0,1,1)_{12}``, only two free parameters ``(\theta_1, \Theta_1)`` generate lag-1, lag-12, and lag-13 moving-average terms ``\theta_1 \Theta_1``)
- Both the factored parameters (`phi`, `Phi`, `theta`, `Theta`) and the expanded polynomials (`phi_expanded`, `theta_expanded`) are stored directly on [`SARIMAModel`](@ref)

## Empirical Usage

### Quarterly Real GDP Seasonality

Fitting a doubly differenced quarterly ``\operatorname{SARIMA}(1, 1, 0)(1, 1, 0)_4`` model to BEA NIPA Table 8.1.6 NSA Real GDP (`100 * log(ND000334Q)`, 2002Q1–2025Q4) [census_bea_nsa](@cite) captures both adjacent-quarter growth persistence and four-quarter seasonal autoregression without imposing a quadratic drift (`include_intercept=false`) or an over-parameterized seasonal moving-average unit root:

```@example sarima_mod
m_qtr = estimate_sarima(log_gdp_q, 1, 1, 0, 1, 1, 0, 4;
                        include_intercept=false, dates=gdp_dts)
report(m_qtr)
```

### Automatic Seasonal Order Selection

When the appropriate regular and seasonal orders are unknown, [`auto_sarima`](@ref) tests for seasonal unit roots via the HEGY procedure [hegy1990](@cite), [beaulieu_miron1993](@cite) to choose ``D \in \{0, 1\}``, selects ``d \in \{0, 1\}`` via the KPSS stationarity test [kpss1992](@cite), screens candidate ``(p, q, P, Q)`` combinations rapidly under `:css`, and refits the information-criterion winner with `method`. On near-deterministic quarterly NSA Real GDP, fixing `D=1` and `max_Q=0` prevents seasonal MA unit-root cancellation:

```@example sarima_mod
m_auto_q = auto_sarima(log_gdp_q, 4; D=1, max_p=2, max_q=1, max_P=1, max_Q=0,
                       criterion=:bic, method=:css, dates=gdp_dts)
report(m_auto_q)
```

### Multi-Step Quarterly Forecasting

Calling [`forecast`](@ref) on the fitted quarterly seasonal model propagates the full multiplicative operator forward, capturing both adjacent-quarter autocorrelation and four-quarter seasonal echoes inside the point forecast and prediction-interval standard errors:

```@example sarima_mod
fc_qtr = forecast(m_qtr, 8)
report(fc_qtr)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:css_mle` | Estimation method: `:css`, `:mle`, or `:css_mle` |
| `include_intercept` | `Bool` | `true` | Include constant term ``c`` on the differenced series |
| `max_iter` | `Int` | `500` | Maximum L-BFGS optimizer iterations in `estimate_sarima` |
| `dates` | `Union{Nothing,Vector{String}}` | `nothing` | Optional observation date labels stored on model and forecast structs |
| `d` | `Union{Nothing,Int}` | `nothing` | Regular differencing order in `auto_sarima` (`nothing` selects automatically via KPSS) |
| `D` | `Union{Nothing,Int}` | `nothing` | Seasonal differencing order in `auto_sarima` (`nothing` selects automatically via HEGY) |
| `max_p` | `Int` | `2` | Maximum non-seasonal AR order searched by `auto_sarima` |
| `max_q` | `Int` | `2` | Maximum non-seasonal MA order searched by `auto_sarima` |
| `max_P` | `Int` | `1` | Maximum seasonal AR order searched by `auto_sarima` |
| `max_Q` | `Int` | `1` | Maximum seasonal MA order searched by `auto_sarima` |
| `criterion` | `Symbol` | `:aic` | Information criterion in `auto_sarima`: `:aic`, `:aicc`, or `:bic` |
| `conf_level` | `Real` | `DEFAULT_CI_MACRO` (`0.68`) | Prediction-interval coverage probability in `(0, 1)` for `forecast` |

## Stored Results

`SARIMAModel` subtypes [`AbstractARIMAModel`](@ref) and implements the full `StatsAPI` suite, order accessors (`ar_order`, `ma_order`, `diff_order`), [`forecast`](@ref), [`report`](@ref), and `Tables.jl` extraction.

| Type | Fields | Accessors |
|---|---|---|
| [`SARIMAModel`](@ref)`{T}` | `y::Vector{T}`, `y_diff::Vector{T}`, `p`, `d`, `q`, `P`, `D`, `Q`, `s` (`Int`), `c::T`, `phi`, `theta`, `Phi`, `Theta`, `phi_expanded`, `theta_expanded` (`Vector{T}`), `sigma2::T`, `residuals`, `fitted`, `loglik`, `aic`, `bic`, `method::Symbol`, `converged::Bool`, `iterations::Int`, `dates` | Full `StatsAPI`, `ar_order`, `ma_order`, `diff_order`, `forecast`, `report`, `plot_result` |
| [`ARIMAForecast`](@ref)`{T}` | `forecast::Vector{T}`, `ci_lower::Vector{T}`, `ci_upper::Vector{T}`, `se::Vector{T}`, `horizon::Int`, `conf_level::T`, `dates` | `point_forecast`, `lower_bound`, `upper_bound`, `forecast_horizon`, `report`, `plot_result` |

## Methodology

### Multiplicative State-Space Likelihood

During estimation, [`estimate_sarima`](@ref) optimizes directly over the compact factored parameter vector ``(\phi_1, \ldots, \phi_p, \theta_1, \ldots, \theta_q, \Phi_1, \ldots, \Phi_P, \Theta_1, \ldots, \Theta_Q)`` rather than unconstrained lag-``s`` polynomials, expanding ``\phi^*(L)`` and ``\theta^*(L)`` inside each objective evaluation before evaluating Harvey's exact Kalman prediction-error likelihood [harvey1989](@cite). Optimizing in factored coordinates reduces parameter dimensionality dramatically (from ``2 + s`` or more down to ``p + q + P + Q``) and enforces exact multiplicative cross-restrictions automatically.

### Full-Operator Forecast Variance

For multi-step level forecasts when ``d > 0`` or ``D > 0``, [`forecast`](@ref) expands the entire non-differenced autoregressive operator ``\phi_p(L)\Phi_P(L^s)(1 - L)^d(1 - L^s)^D`` before inverting for the ``\psi``-weights. This preserves every seasonal-regular cross term in the ``h``-step forecast variance ``\sigma^2 \sum_{j=0}^{h-1}\psi_j^2``, producing accurate widening intervals across seasonal cycles. For extracting explicit trend-cycle and seasonally adjusted series rather than forecasting raw seasonal data, see [Seasonal Adjustment](@ref seasonal_adjustment).

### Error Diagnostics

- `ArgumentError`: thrown if `s < 2`, any order `(p, d, q, P, D, Q)` is negative, `length(y)` is too short after regular and seasonal differencing, `method` is not `:css`, `:mle`, or `:css_mle`, `criterion` is not `:aic`, `:aicc`, or `:bic`, or `h < 1`.
- `DataValidationError`: thrown if `y` contains `NaN` or `Inf` values.
- `ConvergenceError`: thrown by [`auto_sarima`](@ref) if no candidate seasonal specification yields a finite converged fit.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [ARIMA Models](@ref arima), [Seasonal Adjustment](@ref seasonal_adjustment), [Fractional Integration Models](@ref arfima), [Classical Unit Root Tests](@ref classical_unit_root), [Macroeconomic Benchmark Datasets](@ref macroeconomic_datasets), [Univariate Time Series API](@ref api_timeseries).
