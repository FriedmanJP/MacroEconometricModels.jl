# [Forecast Calibration](@id forecast_calibration)

Regression-based forecast calibration diagnostics test whether point forecasts are unbiased, weakly efficient, and informationally complete relative to competing forecasts. This page covers the Mincer–Zarnowitz efficiency regression (`test_mincer_zarnowitz`) and the Harvey–Leybourne–Newbold forecast encompassing test (`test_encompassing`) with heteroskedasticity- and autocorrelation-consistent inference; probabilistic density calibration (CRPS and PIT histograms) is provided via `growth_at_risk` in [Quantile Factor Models](@ref quantile_factors).

```@setup fccal
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(2026)

# Quarterly US real GDP growth (FRED-QD GDPC1, percent log-diff through 2019Q4)
qd  = load_example(:fred_qd)
gdp = vec(to_matrix(apply_tcode(qd[:, ["GDPC1"]]))) .* 100
gdp = gdp[1:243]

# Expanding-window 1-step-ahead forecasts (80 quarters)
f_ar2, f_rw, f_mean = Float64[], Float64[], Float64[]
for t in (length(gdp) - 79):length(gdp)
    train = gdp[1:t - 1]
    push!(f_ar2,  forecast(estimate_ar(train, 2), 1).forecast[1])
    push!(f_rw,   train[end])
    push!(f_mean, mean(train))
end
actual = gdp[end - 79:end]

# Synthetic biased and noisy benchmark illustrating Mincer-Zarnowitz rejection
y_syn  = randn(rng, 100)
fc_syn = 0.25 .+ 0.75 .* y_syn .+ 0.40 .* randn(rng, 100)
```

## Syntax

```julia
# Mincer-Zarnowitz unbiasedness and weak-efficiency regression
mz  = test_mincer_zarnowitz(actual, fc; lags=0, kernel=:bartlett)

# Harvey-Leybourne-Newbold regression-based forecast encompassing test
enc = test_encompassing(actual, fc1, fc2; lags=0, kernel=:bartlett)
```

## Quick Start

Run the Mincer–Zarnowitz efficiency regression on the expanding-window `AR(2)` forecasts of U.S. real GDP growth [mccracken_ng2020](@cite):

```@example fccal
mz_ar = test_mincer_zarnowitz(actual, f_ar2; lags=0)
report(mz_ar)
```

Test whether the `AR(2)` forecast encompasses all predictive information contained in the no-change random walk using `test_encompassing`:

```@example fccal
enc_ar_rw = test_encompassing(actual, f_ar2, f_rw; lags=0)
report(enc_ar_rw)
```

## Model Specification

### Mincer–Zarnowitz Efficiency Regression

[mincer_zarnowitz1969](@citet) assess weak forecast rationality by regressing realizations linearly on point forecasts:

```math
y_t = a + b \, \hat{y}_t + u_t, \qquad H_0: \; a = 0 \;\text{ and }\; b = 1
```

where:
- ``y_t`` is the realized outcome and ``\hat{y}_t`` is the forecast series over ``t = 1, \dots, T``
- ``a = 0`` corresponds to zero unconditional bias and ``b = 1`` requires forecast revisions to translate one-for-one into realized outcomes
- The joint Wald statistic ``W = [\hat{a},\, \hat{b} - 1]\, \hat{V}^{-1} [\hat{a},\, \hat{b} - 1]' \sim \chi^2(2)`` and finite-sample ``F = W / 2 \sim F(2, T - 2)`` evaluate the joint null using a HAC covariance matrix ``\hat{V}`` [white1980](@cite), [newey_west1987](@cite)

### Forecast Encompassing Regression

[harvey_leybourne_newbold1998](@citet) test whether forecast 1 conditionally encompasses forecast 2 via the bivariate combination regression:

```math
y_t = a + b_1 \, \hat{y}_{1,t} + b_2 \, \hat{y}_{2,t} + u_t, \qquad H_0: \; b_2 = 0
```

where:
- ``b_2`` measures the incremental predictive weight attached to forecast 2 after conditioning on forecast 1
- Non-rejection of ``H_0: b_2 = 0`` via the two-sided HAC ``t``-statistic ``t = \hat{b}_2 / \operatorname{SE}_{\text{HAC}}(\hat{b}_2)`` (referenced to ``t_{T-3}``) indicates that forecast 1 encompasses forecast 2
- Testing both directions (`test_encompassing(y, fc1, fc2)` and `test_encompassing(y, fc2, fc1)`) distinguishes one-way dominance from mutual complementarity where combining both forecasts adds value

## Empirical Usage

### Bias Testing

When a forecast carries both a constant level bias and attenuation slope (``a \ne 0, b \ne 1``), `test_mincer_zarnowitz` strongly rejects weak efficiency:

```@example fccal
mz_syn = test_mincer_zarnowitz(y_syn, fc_syn; lags=0)
report(mz_syn)
```

For multi-step forecasts whose errors follow an ``\mathrm{MA}(h-1)`` process, setting `lags = h - 1` (for example `lags=3` on quarterly four-step forecasts) applies the Newey–West HAC sandwich estimator [newey_west1987](@cite) with the chosen `kernel`:

```@example fccal
mz_hac = test_mincer_zarnowitz(actual, f_ar2; lags=3, kernel=:bartlett)
report(mz_hac)
```

### Bidirectional Encompassing

Reversing the order of forecasts checks whether the simpler historical mean encompasses `AR(2)`:

```@example fccal
enc_mean_ar = test_encompassing(actual, f_mean, f_ar2; lags=0)
report(enc_mean_ar)
```

Whereas `AR(2)` encompasses the random walk (`enc_ar_rw` fails to reject ``b_2 = 0``), the historical mean decisively fails to encompass `AR(2)` (`enc_mean_ar` rejects ``b_2 = 0``), confirming that autoregressive dynamics contribute statistically significant predictive content beyond the expanding mean.

Visualizing the Mincer–Zarnowitz regression line against the 45-degree perfect-calibration benchmark:

```julia
plot_result(mz_ar, actual, f_ar2)
```

![Mincer-Zarnowitz forecast efficiency regression diagnostic](../assets/plots/mincer_zarnowitz.svg)
![Mincer-Zarnowitz forecast efficiency regression diagnostic (dark)](../assets/plots/mincer_zarnowitz_dark.svg)

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `lags` | `Int` | `0` | Newey–West HAC truncation lag (`0` uses White HC0 heteroskedasticity-robust covariance; ``\ge 1`` uses HAC) |
| `kernel` | `Symbol` | `:bartlett` | HAC kernel validated for all `lags >= 0`: `:bartlett`, `:parzen`, `:qs`, or `:tukey_hanning` |

## Stored Results

Both result structs subtype `StatsAPI.HypothesisTest` and implement `StatsAPI.pvalue`.

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `MincerZarnowitzResult{T}` | `a::T`, `b::T`, `se::Vector{T}`, `wald::T`, `pvalue_wald::T`, `fstat::T`, `pvalue_f::T`, `lags::Int`, `kernel::Symbol`, `T_obs::Int` | `report`, `StatsAPI.pvalue` (returns `pvalue_wald`), `plot_result` |
| `ForecastEncompassingResult{T}` | `b1::T`, `b2::T`, `se_b2::T`, `tstat::T`, `pvalue::T`, `lags::Int`, `kernel::Symbol`, `T_obs::Int` | `report`, `StatsAPI.pvalue` |

## Methodology

### HAC Covariance Estimation

For `lags == 0`, both `test_mincer_zarnowitz` and `test_encompassing` compute the White HC0 sandwich ``\hat{V} = (X'X)^{-1} (\sum_t \hat{u}_t^2 x_t x_t') (X'X)^{-1}`` [white1980](@cite). For `lags >= 1`, both delegate to `newey_west(X, u; bandwidth=lags, kernel=kernel)` [newey_west1987](@cite). The `kernel` symbol is validated strictly even when `lags == 0` so typos never fall back silently.

Before inverting normal equations in `test_encompassing`, rank-revealing collinearity detection inspects `[1, fc1, fc2]` so identical, constant, or linearly dependent forecast vectors fail cleanly with a typed `SingularSystemError` rather than producing unstable standard errors.

### Error Diagnostics

- `DimensionMismatch`: raised when `actual` and `fc` (or `fc1`, `fc2`) have unequal lengths.
- `ArgumentError`: raised when `lags < 0` or `kernel` is unrecognized.
- `DataValidationError`: raised on `NaN`/`Inf` entries or zero-variance constant forecasts (`fc`, `fc1`, `fc2`, or `fc2 - fc1`).
- `SingularSystemError`: raised when the regression design matrix ``X'X`` is singular or when `fc1` and `fc2` are collinear.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Point Forecast Accuracy](@ref forecast_accuracy), [Predictive Accuracy Comparison](@ref predictive_ability_tests), [Forecast Combination](@ref forecast_combination), [Heteroskedasticity Tests](@ref heteroskedasticity_tests), [Univariate Time Series API](@ref api_timeseries).
