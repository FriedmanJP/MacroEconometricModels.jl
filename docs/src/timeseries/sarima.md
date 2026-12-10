# [Seasonal ARIMA Models](@id sarima)

Multiplicative seasonal autoregressive integrated moving-average models capture both short-run serial correlation and recurring within-year seasonality at quarterly or monthly frequencies. This page documents [`estimate_sarima`](@ref), automatic seasonal order identification via [`auto_sarima`](@ref), and multi-step seasonal forecasting via [`forecast`](@ref).

```@setup sarima_mod
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(2026)

# Box-Jenkins monthly international airline passengers (1949–1960, log × 100)
airline = Float64[
    112,118,132,129,121,135,148,148,136,119,104,118,
    115,126,141,135,125,149,170,170,158,133,114,140,
    145,150,178,163,172,178,199,199,184,162,146,166,
    171,180,193,181,183,218,230,242,209,191,172,194,
    196,196,236,235,229,243,264,272,237,211,180,201,
    204,188,235,227,234,264,302,293,259,229,203,229,
    242,233,267,269,270,315,364,347,312,274,237,278,
    284,277,317,313,318,374,413,405,355,306,271,306,
    315,301,356,348,355,422,465,467,404,347,305,336,
    340,318,362,348,363,435,491,505,404,359,310,337,
    360,342,406,396,420,472,548,559,463,407,362,405,
    417,391,419,461,472,535,622,606,508,461,390,432]
log_air = 100.0 .* log.(airline)

# Quarterly stationary seasonal AR(1)(1)₄ benchmark (160 quarters)
y_qseas = dgp_arima(rng; phi=[0.45], Phi=[0.50], s=4, sigma=0.5, T=160).y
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

Estimate the classic Box-Jenkins multiplicative airline model ``\operatorname{SARIMA}(0, 1, 1)(0, 1, 1)_{12}`` on monthly log airline passengers (`100 * log(airline)`):

```@example sarima_mod
m_air = estimate_sarima(log_air, 0, 1, 1, 0, 1, 1, 12; include_intercept=false)
report(m_air)
```

Forecast twelve monthly periods ahead, propagating both regular trend drift and the repeating 12-month seasonal wave:

```@example sarima_mod
fc_air = forecast(m_air, 12)
report(fc_air)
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

### Quarterly Seasonal Autoregression

Fitting a stationary quarterly ``\operatorname{SARIMA}(1, 0, 0)(1, 0, 0)_4`` model on `y_qseas` recovers both the quarter-to-quarter persistence ``\phi_1 \approx 0.45`` and the four-quarter seasonal persistence ``\Phi_1 \approx 0.50`` cleanly:

```@example sarima_mod
m_qtr = estimate_sarima(y_qseas, 1, 0, 0, 1, 0, 0, 4)
report(m_qtr)
```

### Automatic Seasonal Order Selection

When the appropriate regular and seasonal orders are unknown, [`auto_sarima`](@ref) tests for seasonal unit roots via the HEGY procedure [hegy1990](@cite), [beaulieu_miron1993](@cite) to choose ``D \in \{0, 1\}``, selects ``d \in \{0, 1\}`` via the KPSS stationarity test [kpss1992](@cite), screens candidate ``(p, q, P, Q)`` combinations rapidly under `:css`, and refits the information-criterion winner with `method`:

```@example sarima_mod
m_auto_q = auto_sarima(y_qseas, 4; max_p=2, max_q=1, max_P=1, max_Q=1,
                       criterion=:bic, method=:css)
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
| `criterion` | `Symbol` | `:aic` | Information criterion in `auto_sarima`: `:aic` or `:bic` |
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

- `ArgumentError`: thrown if `s < 2`, any order `(p, d, q, P, D, Q)` is negative, `length(y)` is too short after regular and seasonal differencing, `method` is not `:css`, `:mle`, or `:css_mle`, `criterion` is not `:aic` or `:bic`, or `h < 1`.
- `DataValidationError`: thrown if `y` contains `NaN` or `Inf` values.
- `ConvergenceError`: thrown by [`auto_sarima`](@ref) if no candidate seasonal specification yields a finite converged fit.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [ARIMA Models](@ref arima), [Seasonal Adjustment](@ref seasonal_adjustment), [Fractional Integration Models](@ref arfima), [Classical Unit Root Tests](@ref classical_unit_root), [Univariate Time Series API](@ref api_timeseries).
