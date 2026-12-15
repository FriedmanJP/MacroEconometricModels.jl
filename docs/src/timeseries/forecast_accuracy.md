# [Point Forecast Accuracy](@id forecast_accuracy)

Model-agnostic point forecast evaluation (`forecast_evaluate`) scores one or more competing forecast vectors against realized outcomes using scale-dependent errors, percentage errors, scale-free relative metrics, and Theil's three-way mean squared error decomposition. Because `forecast_evaluate` consumes plain vectors and matrices, it evaluates outputs uniformly across ARIMA, VAR, BVAR, state-space, MIDAS, and external forecast benchmarks. For probabilistic density scoring (CRPS and PIT calibration), see `growth_at_risk` in [Quantile Factor Models](@ref quantile_factors).

```@setup fcacc
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(2026)

# Quarterly US real GDP growth (FRED-QD GDPC1, percent log-diff through 2019Q4)
qd  = load_example(:fred_qd)
gdp = vec(to_matrix(apply_tcode(qd[:, ["GDPC1"]]))) .* 100
gdp = gdp[1:243]

# Expanding-window 1-step-ahead pseudo-out-of-sample race (80 quarters)
f_ar2, f_ar1, f_rw, f_mean = Float64[], Float64[], Float64[], Float64[]
for t in (length(gdp) - 79):length(gdp)
    train = gdp[1:t - 1]
    push!(f_ar2,  forecast(estimate_ar(train, 2), 1).forecast[1])
    push!(f_ar1,  forecast(estimate_ar(train, 1), 1).forecast[1])
    push!(f_rw,   train[end])
    push!(f_mean, mean(train))
end
actual       = gdp[end - 79:end]
insample_gdp = gdp[1:end - 80]
F            = hcat(f_ar2, f_ar1, f_rw, f_mean)
models       = ["AR(2)", "AR(1)", "Random walk", "Historical mean"]
```

## Syntax

```julia
# Single-model or multi-model point accuracy table and Theil MSE decomposition
ev = forecast_evaluate(actual, fc; seasonal_period=1, insample=nothing,
                       model_names=nothing)
```

`fc` may be an `AbstractVector` for a single candidate model or a ``T \times M`` `AbstractMatrix` whose columns store competing forecasts aligned with `actual`.

## Quick Start

Evaluate four expanding-window U.S. real GDP growth forecasts (`AR(2)`, `AR(1)`, no-change random walk, and expanding historical mean) constructed from [mccracken_ng2020](@citet) (`load_example(:fred_qd)`):

```@example fcacc
ev = forecast_evaluate(actual, F; insample=insample_gdp, model_names=models)
report(ev)
```

Score a single forecast vector with quarterly seasonal naive scaling (`seasonal_period=4`):

```@example fcacc
ev_ar2 = forecast_evaluate(actual, f_ar2; seasonal_period=4,
                           insample=insample_gdp, model_names=["AR(2)"])
report(ev_ar2)
```

## Model Specification

Let ``y_1, \dots, y_T`` denote realized values and ``\hat{y}_1, \dots, \hat{y}_T`` a candidate forecast series with forecast errors ``e_t = y_t - \hat{y}_t``. `forecast_evaluate` computes eight standard accuracy metrics [theil1966](@cite), [hyndman_koehler2006](@cite):

```math
\begin{aligned}
\mathrm{ME} &= \frac{1}{T}\sum_{t=1}^{T} e_t, \qquad
\mathrm{MAE} = \frac{1}{T}\sum_{t=1}^{T} |e_t|, \qquad
\mathrm{RMSE} = \sqrt{\frac{1}{T}\sum_{t=1}^{T} e_t^2} \\
\mathrm{MASE} &= \frac{\mathrm{MAE}}{\frac{1}{n - m}\sum_{t=m+1}^{n} |y_t^{\text{base}} - y_{t-m}^{\text{base}}|}, \qquad
U_1 = \frac{\mathrm{RMSE}}{\sqrt{\overline{y^2}} + \sqrt{\overline{\hat{y}^2}}}, \qquad
U_2 = \sqrt{\frac{\sum_{t=2}^{T}\bigl((\hat{y}_t - y_t)/y_{t-1}\bigr)^2}{\sum_{t=2}^{T}\bigl((y_t - y_{t-1})/y_{t-1}\bigr)^2}}
\end{aligned}
```

where:
- ``y_t^{\text{base}}`` of length ``n`` is `insample` when provided or `actual` otherwise, and ``m`` is `seasonal_period`
- ``\mathrm{MAPE} = \frac{100}{T_+}\sum_{|y_t| > \tau} |e_t / y_t|`` and ``\mathrm{sMAPE} = \frac{100}{T_s}\sum_{|y_t|+|\hat{y}_t| > \tau} \frac{2|e_t|}{|y_t| + |\hat{y}_t|}`` omit near-zero denominators (``\tau = \sqrt{\epsilon_T}``)
- ``U_1 \in [0, 1]`` measures overall discrepancy (`0` for a perfect forecast), while ``U_2`` benchmarks relative error against the one-step random walk (`U_2 = 1` identically for ``\hat{y}_t = y_{t-1}``, and ``U_2 < 1`` beats the naive benchmark)

Alongside the point metrics, [theil1966](@citet) decomposes mean squared error into three proportions summing identically to unity:

```math
\mathrm{MSE} = \underbrace{(\bar{\hat{y}} - \bar{y})^2}_{\text{Bias}} + \underbrace{(s_{\hat{y}} - s_y)^2}_{\text{Variance}} + \underbrace{2(1 - \rho)\, s_{\hat{y}} s_y}_{\text{Covariance}}
```

where:
- ``\bar{\hat{y}}, \bar{y}`` are sample means and ``s_{\hat{y}}, s_y`` are population (``\div T``) standard deviations of forecasts and realizations
- ``\rho`` is the sample correlation between ``\hat{y}_t`` and ``y_t``
- Dividing each term by ``\mathrm{MSE}`` yields the Bias, Variance, and Covariance proportions stored in `ev.decomp`

## Empirical Usage

### Multi-Horizon Evaluation

Comparing one-step-ahead accuracy (`ev`) against four-quarter-ahead (`h=4`) direct expanding-window forecasts illustrates how autoregressive predictability decays at longer horizons while variance proportions rise as forecasts revert toward the unconditional growth mean:

```@example fcacc
f4_ar2, f4_rw, f4_mean = Float64[], Float64[], Float64[]
for t in (length(gdp) - 79):length(gdp)
    train = gdp[1:t - 4]
    push!(f4_ar2,  forecast(estimate_ar(train, 2), 4).forecast[4])
    push!(f4_rw,   train[end])
    push!(f4_mean, mean(train))
end
ev_h4 = forecast_evaluate(actual, hcat(f4_ar2, f4_rw, f4_mean);
                          insample=insample_gdp,
                          model_names=["AR(2) h=4", "Random walk h=4", "Mean h=4"])
report(ev_h4)
```

At `h = 1`, `AR(2)` achieves the lowest RMSE and MASE with ``U_2 < 1``, whereas the random walk confirms ``U_2 = 1`` identically and places nearly all error in unsystematic covariance noise. At `h = 4`, forecast errors widen across all specifications and `AR(2)` moves closer to the expanding historical mean as short-run persistence dissipates.

Visualizing the competing point-forecast RMSE bars:

```julia
plot_result(ev)
```

![Point forecast RMSE comparison across competing models](../assets/plots/fceval_rmse.svg)
![Point forecast RMSE comparison across competing models (dark)](../assets/plots/fceval_rmse_dark.svg)

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `seasonal_period` | `Int` | `1` | Seasonal lag ``m`` for the naive-forecast denominator in `MASE` |
| `insample` | `Union{Nothing,AbstractVector}` | `nothing` | Optional in-sample realization vector used to compute the `MASE` scaling denominator (`nothing` uses `actual`) |
| `model_names` | `Union{Nothing,AbstractVector{<:AbstractString}}` | `nothing` | Model labels for each forecast column (`nothing` assigns `"Model 1"`, ..., `"Model M"`) |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `ForecastEvaluation{T}` | `models::Vector{String}`, `metrics::Vector{String}` (`["ME", "MAE", "RMSE", "MAPE", "sMAPE", "MASE", "U1", "U2"]`), `values::Matrix{T}` (``M \times 8``), `decomp::Matrix{T}` (``M \times 3``: Bias, Variance, Covariance), `n::Int` | `report`, `plot_result` |

## Methodology

### Metric Normalization

Forecast errors follow the realization-minus-forecast convention ``e_t = y_t - \hat{y}_t``, so negative `ME` indicates systematic over-prediction. In macroeconomic growth-rate evaluations where realized series cross zero, naive percentage-error formulas explode; `forecast_evaluate` skips periods with ``|y_t| \le \sqrt{\epsilon_T}`` in `MAPE`, periods with ``|y_t| + |\hat{y}_t| \le \sqrt{\epsilon_T}`` in `sMAPE`, and lagged zeros ``|y_{t-1}| \le \sqrt{\epsilon_T}`` in Theil's ``U_2``, returning `NaN` only if every observation is excluded.

For `MASE`, supplying the training sample via `insample` implements the exact scale-invariant benchmark of [hyndman_koehler2006](@citet), keeping the denominator constant across alternative evaluation windows or forecast horizons. Theil's MSE decomposition uses population (``\div T``) variances and covariance so that the three stored proportions sum identically to `1.0` whenever ``\mathrm{MSE} > \sqrt{\epsilon_T}``.

### Error Diagnostics

- `DimensionMismatch`: raised when `length(actual)` differs from `length(fc)` (vector input) or `size(fc, 1)` (matrix input).
- `ArgumentError`: raised when fewer than two evaluation observations are provided (`n < 2`) or when `length(model_names)` does not match the number of forecast columns `M`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Predictive Accuracy Comparison](@ref predictive_ability_tests), [Forecast Calibration](@ref forecast_calibration), [Forecast Combination](@ref forecast_combination), [ARIMA Models](@ref arima), [MIDAS Regression](@ref midas), [Univariate Time Series API](@ref api_timeseries).
