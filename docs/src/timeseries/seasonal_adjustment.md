# [Seasonal Adjustment](@id seasonal_adjustment)

Seasonal adjustment removes recurring calendar and within-year fluctuations from monthly and quarterly macroeconomic series so underlying trend-cycle movements and irregular shocks can be interpreted cleanly. This page documents [`filter_x13`](@ref), a pure-Julia implementation of the X-13ARIMA-SEATS framework supporting automatic regARIMA modeling, outlier adjustment, calendar regressors, canonical SEATS signal extraction, and iterative X-11 moving-average decomposition.

```@setup x13_sa
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(2026)

# Box-Jenkins monthly international airline passengers (1949–1960, 144 obs.)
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

# Quarterly macroeconomic series with drift, seasonal pattern, and irregular noise (120 qtrs)
T_q = 120
t_q = collect(1.0:T_q)
seas_q = [-3.2, 1.4, 4.1, -2.3]
y_qtr = 100.0 .+ 0.35 .* t_q .+ [seas_q[mod1(t, 4)] for t in 1:T_q] .+ 0.8 .* randn(rng, T_q)
```

## Syntax

```julia
# Pure-Julia X-13ARIMA-SEATS seasonal adjustment (SEATS or X-11)
r = filter_x13(y; frequency=12, method=:seats, start=(1, 1), transform=:auto,
               model=:auto, trading_day=false, easter=false, easter_window=8,
               outliers=true, critical_value=0.0, dates=nothing)

# Container-level filtering
d_sa = apply_filter(d::TimeSeriesData, :x13; component=:trend, frequency=12, method=:seats)

# Unified component accessors
tau = trend(r)       # trend-cycle component T_t
s   = seasonal(r)    # seasonal component S_t
ir  = cycle(r)       # irregular component I_t (same as r.irregular)
sa  = adjusted(r)    # seasonally adjusted series
```

[`filter_x13`](@ref) accepts any real `AbstractVector` or univariate [`TimeSeriesData`](@ref) container and requires zero external binaries.

## Quick Start

Seasonally adjust the 144-month Box-Jenkins airline passengers series using canonical SEATS decomposition under a multiplicative log transformation:

```@example x13_sa
r_seats = filter_x13(airline; frequency=12, method=:seats, transform=:log)
report(r_seats)
```

Run the nonparametric iterative X-11 decomposition on the same monthly series:

```@example x13_sa
r_x11 = filter_x13(airline; frequency=12, method=:x11, transform=:log)
report(r_x11)
```

## Model Specification

X-13ARIMA-SEATS [findley1998](@cite), [gomez_maravall1996](@cite), [dagum_bianconcini2016](@cite) operates in two stages. First, a seasonal regARIMA model removes deterministic calendar effects and outliers from the pre-transformed series ``z_t = g(y_t)`` (where ``g(y) = y`` for additive and ``g(y) = \ln y`` for multiplicative decomposition):

```math
\Phi_P(L^s)\,\phi_p(L)\,(1 - L)^d (1 - L^s)^D \bigl(z_t - x_t'\beta\bigr) = \Theta_Q(L^s)\,\theta_q(L)\,\varepsilon_t
```

where:
- ``s \in \{4, 12\}`` is the seasonal frequency (`frequency`)
- ``(p, d, q)(P, D, Q)_s`` are the regular and seasonal ARIMA orders selected automatically (`model=:auto`) or supplied explicitly
- ``x_t'\beta`` collects optional trading-day contrasts (`trading_day`), moving Easter holiday effects (`easter`), and automatically detected additive outliers (AO), level shifts (LS), and temporary changes (TC) (`outliers=true`)
- ``\varepsilon_t \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma^2)`` is the regARIMA innovation

Second, the outlier- and calendar-adjusted series is extended forward and backward by one seasonal cycle using regARIMA forecasts and backcasts and decomposed into three orthogonal components:

```math
y_t = T_t + S_t + I_t \quad (\text{additive}), \qquad y_t = T_t \cdot S_t \cdot I_t \quad (\text{multiplicative})
```

where:
- ``T_t`` is the smooth trend-cycle component (`trend(r)`)
- ``S_t`` is the within-year seasonal component (`seasonal(r)`), summing to zero over a year in additive mode and centering around unity in multiplicative mode
- ``I_t`` is the high-frequency irregular component (`r.irregular`, also returned by `cycle(r)`)
- The seasonally adjusted series `adjusted(r)` equals ``T_t + I_t`` (additive) or ``y_t / S_t`` (multiplicative)

## Empirical Usage

### Automatic SEATS Signal Extraction

Leaving `transform=:auto` compares level and log specifications via Jacobian-adjusted AICC, automatically selecting the multiplicative log transform on the growing-amplitude Box-Jenkins airline passengers series [box_jenkins1970](@cite) before running TRAMO-style model identification and SEATS spectral factorization:

```@example x13_sa
r_auto = filter_x13(airline; frequency=12, method=:seats, transform=:auto)
report(r_auto)
```

![X-13ARIMA-SEATS decomposition of Box-Jenkins airline passengers](../assets/plots/x13_decomp.svg)
![X-13ARIMA-SEATS decomposition of Box-Jenkins airline passengers (dark)](../assets/plots/x13_decomp_dark.svg)

### Explicit Airline Model Under X-11

When institutional conventions fix the seasonal ARIMA order—such as the canonical airline model ``(0, 1, 1)(0, 1, 1)_{12}``—passing `model=(0, 1, 1, 0, 1, 1)` bypasses automatic order search while retaining outlier adjustment and iterative X-11 Henderson/seasonal moving-average filtering:

```@example x13_sa
r_x11_fixed = filter_x13(airline; frequency=12, method=:x11,
                         transform=:log, model=(0, 1, 1, 0, 1, 1))
report(r_x11_fixed)
```

### Quarterly Additive Adjustment

For quarterly macroeconomic series with constant-amplitude seasonality (`frequency=4`), setting `transform=:none` fits an additive decomposition whose seasonal factors oscillate around zero:

```@example x13_sa
r_qtr = filter_x13(y_qtr; frequency=4, method=:seats, transform=:none)
report(r_qtr)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `frequency` | `Int` | `12` | Seasonal frequency: `12` (monthly) or `4` (quarterly); requires ``T \ge 3 \times \text{frequency}`` |
| `method` | `Symbol` | `:seats` | Reported decomposition backend: `:seats` (canonical ARIMA signal extraction) or `:x11` (iterative moving averages) |
| `start` | `Tuple{Int,Int}` | `(1, 1)` | Calendar start date `(year, period)` used when building trading-day and Easter regressors |
| `transform` | `Symbol` | `:auto` | Pre-transformation: `:auto` (Jacobian-adjusted AICC test), `:log` (multiplicative), or `:none` (additive) |
| `model` | `Union{Symbol,NTuple{6,Int}}` | `:auto` | `:auto` for TRAMO-style automatic identification or explicit `(p, d, q, P, D, Q)` tuple |
| `trading_day` | `Bool` | `false` | Include six weekday-contrast trading-day regressors in the regARIMA stage |
| `easter` | `Bool` | `false` | Include moving Easter holiday regressor in the regARIMA stage |
| `easter_window` | `Int` | `8` | Pre-Easter holiday window length in days when `easter=true` |
| `outliers` | `Bool` | `true` | Automatically detect and adjust AO, LS, and TC outliers |
| `critical_value` | `Float64` | `0.0` | Outlier ``t``-statistic threshold (`0.0` uses the sample-size-adaptive default) |
| `dates` | `Union{Nothing,Vector{String}}` | `nothing` | Optional observation date labels stored on `X13FilterResult` |

## Stored Results

`X13FilterResult` subtypes [`AbstractFilterResult`](@ref) and implements [`trend`](@ref), [`seasonal`](@ref), [`adjusted`](@ref), [`cycle`](@ref) (returning `irregular`), [`report`](@ref), [`plot_result`](@ref), and `Tables.jl` extraction.

| Type | Fields | Accessors |
|---|---|---|
| [`X13FilterResult`](@ref)`{T}` | `trend::Vector{T}`, `seasonal::Vector{T}`, `irregular::Vector{T}`, `adjusted::Vector{T}`, `original::Vector{T}`, `method::Symbol`, `arima_order::NTuple{6,Int}`, `frequency::Int`, `transform::Symbol`, `sigma2::T`, `aic::T`, `n_outliers::Int`, `T_obs::Int`, `dates::Union{Nothing,Vector{String}}` | `trend`, `seasonal`, `adjusted`, `cycle`, `report`, `plot_result`, `Tables.columns` |

## Methodology

### Pure-Julia X-13 Pipeline

Inside the module-public `MacroEconometricModels.X13` engine, [`filter_x13`](@ref) executes the complete statistical pipeline natively in Julia: (1) Jacobian-adjusted AICC transformation test between levels and logs (requiring strictly positive observations for `:log`); (2) unit-root and seasonal-differencing checks followed by Levenberg-Marquardt exact regARIMA estimation and iterative AO/LS/TC outlier detection; (3) one-year ahead forecasting and backcasting to control boundary filter bias; and (4) component extraction via either **SEATS** or **X-11** [findley1998](@cite), [gomez_maravall1996](@cite), [dagum_bianconcini2016](@cite).

### Canonical Spectral Factorization

Under `method=:seats`, the estimated seasonal ARIMA spectrum is factored by partial fractions into trend-cycle, seasonal, and irregular sub-spectra allocating maximum canonical variance to the white-noise irregular component, and symmetric Wiener-Kolmogorov filters extract minimum-MSE component estimates. Under `method=:x11`, iterative Henderson trend filters and ``3 \times 3`` / ``3 \times 5`` seasonal moving averages alternate with sigma-limit extreme-value downweighting until the decomposition stabilizes.

### Error Diagnostics

- `ArgumentError`: thrown if `frequency ∉ (4, 12)`, `length(y) < 3 * frequency`, `method ∉ (:seats, :x11)`, `transform ∉ (:auto, :log, :none)`, `transform=:log` is requested on non-positive data, `model` is neither `:auto` nor a valid 6-tuple, or `easter_window < 1`.
- `ConvergenceError`: thrown if neither the SEATS nor the X-11 stage produces a valid decomposition on the supplied series.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Hodrick-Prescott Filtering](@ref hp_filter), [Band-Pass Filtering](@ref bandpass_filters), [Seasonal ARIMA Models](@ref sarima), [Unobserved Components Models](@ref unobserved_components), [Univariate Time Series API](@ref api_timeseries).
