# [Forecast Evaluation & Combination](@id forecast_evaluation)

Model-agnostic forecast evaluation scores competing point forecasts, tests equal predictive ability across non-nested and nested specifications, checks forecast unbiasedness and informational encompassing, and combines multiple forecasts into an optimal consensus. Every entry point accepts plain vectors and matrices of realized values and forecasts—making [`forecast_evaluate`](@ref), [`test_diebold_mariano`](@ref), [`test_clark_west`](@ref), [`test_mincer_zarnowitz`](@ref), [`test_encompassing`](@ref), and [`combine_forecasts`](@ref) uniformly compatible with ARIMA, VAR, BVAR, state-space, MIDAS, and external forecast series.

```@setup fceval_grp
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(2026)

# Quarterly U.S. real GDP growth (FRED-QD GDPC1, percent log-diff through 2019Q4)
qd  = load_example(:fred_qd)
gdp = vec(to_matrix(apply_tcode(qd[:, ["GDPC1"]]))) .* 100
gdp = gdp[1:243]

# Expanding-window 1-step-ahead pseudo-out-of-sample race (80 quarters)
f_ar, f_rw, f_mean = Float64[], Float64[], Float64[]
for t in (length(gdp) - 79):length(gdp)
    train = gdp[1:t-1]
    push!(f_ar, forecast(estimate_ar(train, 2), 1).forecast[1])
    push!(f_rw, train[end])
    push!(f_mean, mean(train))
end
actual = gdp[end-79:end]
insample_gdp = gdp[1:end-80]
F = hcat(f_ar, f_rw, f_mean)
models = ["AR(2)", "Random walk", "Mean"]

# Synthetic biased-forecast benchmark for Mincer–Zarnowitz illustration
y_syn  = randn(rng, 80)
fc_syn = 0.25 .+ 0.75 .* y_syn .+ 0.4 .* randn(rng, 80)
```

## Syntax

```julia
# Point accuracy metrics & Theil MSE decomposition
ev = forecast_evaluate(actual, fc; seasonal_period=1, insample=nothing, model_names=nothing)

# Equal predictive accuracy (non-nested: Diebold–Mariano; nested: Clark–West)
dm = test_diebold_mariano(e1, e2; h=1, loss=:se, hln=true, kernel=:rectangular, alternative=:two_sided)
dm = test_diebold_mariano(actual, fc1, fc2; h=1, loss=:se, hln=true, kernel=:rectangular, alternative=:two_sided)

cw = test_clark_west(e_small, e_big; h=1, kernel=:rectangular, alternative=:greater)
cw = test_clark_west(actual, fc_small, fc_big; h=1, kernel=:rectangular, alternative=:greater)

# Forecast efficiency & encompassing regressions (HAC covariance)
mz  = test_mincer_zarnowitz(actual, fc; lags=0, kernel=:bartlett)
enc = test_encompassing(actual, fc1, fc2; lags=0, kernel=:bartlett)

# Forecast combination (:equal, :bates_granger, :granger_ramanathan)
comb = combine_forecasts(actual, F; method=:equal, model_names=nothing)
```

## Quick Start

Score the three expanding-window U.S. GDP growth forecasts simultaneously with [`forecast_evaluate`](@ref):

```@example fceval_grp
ev = forecast_evaluate(actual, F; insample=insample_gdp, model_names=models)
report(ev)
```

Test whether the `AR(2)` forecast achieves lower squared forecast error than the no-change random walk using [`test_diebold_mariano`](@ref):

```@example fceval_grp
dm = test_diebold_mariano(actual, f_ar, f_rw; h=1, loss=:se)
report(dm)
```

Combine the three competing forecasts via Granger–Ramanathan constrained least squares:

```@example fceval_grp
comb_gr = combine_forecasts(actual, F; method=:granger_ramanathan, model_names=models)
report(comb_gr)
```

## Specification & Usage

### Point Accuracy Metrics & Theil MSE Decomposition

Forecast errors follow the standard convention ``e_t = y_t - \hat{y}_t``. [`forecast_evaluate`](@ref) computes eight scale-dependent and scale-free accuracy statistics (`ME`, `MAE`, `RMSE`, `MAPE`, `sMAPE`, `MASE`, `U1`, `U2`) alongside Theil's three-way MSE decomposition [theil1966](@cite), [hyndman_koehler2006](@cite):

```math
\operatorname{RMSE} = \sqrt{\frac{1}{T}\sum_{t=1}^{T} e_t^2}, \qquad \operatorname{MASE} = \frac{\operatorname{MAE}}{\frac{1}{n-m}\sum_{t=m+1}^{n}|y_t - y_{t-m}|}, \qquad U_2 = \sqrt{\frac{\sum_{t=2}^{T}\bigl((\hat{y}_t - y_t)/y_{t-1}\bigr)^2}{\sum_{t=2}^{T}\bigl((y_t - y_{t-1})/y_{t-1}\bigr)^2}}
```

where:
- ``y_t`` and ``\hat{y}_t`` are realized and forecast values over ``T \ge 2`` evaluation periods
- ``m`` is `seasonal_period`, scaling the naive benchmark in ``\operatorname{MASE}`` over `insample` (or `actual` when `insample=nothing`)
- ``U_1 = \operatorname{RMSE} / (\sqrt{\overline{y^2}} + \sqrt{\overline{\hat{y}^2}}) \in [0, 1]`` and ``U_2`` benchmarks relative error against the one-step no-change forecast (``U_2 = 1`` identically for ``\hat{y}_t = y_{t-1}``)
- Theil's MSE identity ``\operatorname{MSE} = (\bar{\hat{y}} - \bar{y})^2 + (s_{\hat{y}} - s_y)^2 + 2(1 - \rho) s_{\hat{y}} s_y`` partitions total MSE into bias, variance, and covariance proportions summing to `1`

```@example fceval_grp
(rmse = round.(ev.values[:, 3]; digits=4),
 mase = round.(ev.values[:, 6]; digits=4),
 u2   = round.(ev.values[:, 8]; digits=4),
 decomp_sums = round.(vec(sum(ev.decomp; dims=2)); digits=6))
```

The `AR(2)` model delivers the lowest RMSE (`0.5669`) and MASE (`0.5036`), while the random walk confirms ``U_2 = 1`` identically and places virtually all error in the unsystematic covariance share. By contrast, `AR(2)` and `Mean` carry large variance proportions because mean-reverting forecasts are smoother than realized GDP growth.

![Point forecast RMSE comparison across competing models](assets/plots/fceval_rmse.svg)
![Point forecast RMSE comparison across competing models (dark)](assets/plots/fceval_rmse_dark.svg)

### Equal Predictive Accuracy: Diebold–Mariano & Clark–West

For **non-nested** models, [`test_diebold_mariano`](@ref) tests equal expected loss ``H_0: \mathbb{E}[d_t] = 0`` for loss differential ``d_t = g(e_{1,t}) - g(e_{2,t})`` [diebold_mariano1995](@cite) with the Harvey–Leybourne–Newbold small-sample adjustment (`hln=true`) [harvey_leybourne_newbold1997](@cite). When a restricted model is **nested** inside an unrestricted competitor, the raw squared-error differential degenerates under the null; [`test_clark_west`](@ref) restores asymptotic standard normality by adding the parameter-estimation noise adjustment [clark_west2007](@cite):

```math
\mathrm{DM}_{\mathrm{HLN}} = \sqrt{\frac{T + 1 - 2h + h(h-1)/T}{T}} \cdot \frac{\bar{d}}{\sqrt{\hat{V}_d / T}}, \qquad \hat{f}_t = e_{\text{small},t}^2 - \Bigl(e_{\text{big},t}^2 - (\hat{y}_{\text{small},t} - \hat{y}_{\text{big},t})^2\Bigr)
```

where:
- ``g(e)`` is squared error (`loss=:se`), absolute error (`loss=:ad`), or any custom unary function ``e \mapsto g(e)`` (positive `DM` means model 1 has higher loss than model 2)
- ``\hat{V}_d`` is the truncated HAC long-run variance at lag ``h - 1`` (matching the ``\operatorname{MA}(h-1)`` serial correlation of optimal ``h``-step errors)
- ``\mathrm{DM}_{\mathrm{HLN}}`` is referenced to ``t_{T-1}`` (`hln=true`) or ``\mathcal{N}(0, 1)`` (`hln=false`), while ``\mathrm{CW} = \bar{f} / \sqrt{\hat{V}_f / T}`` tests ``H_0: \mathbb{E}[\hat{f}_t] \le 0`` against the one-sided `:greater` alternative using ``\mathcal{N}(0, 1)``

```@example fceval_grp
dm_abs  = test_diebold_mariano(actual, f_ar, f_rw; h=1, loss=:ad)
dm_linx = test_diebold_mariano(actual, f_ar, f_rw; loss=e -> exp(0.5 * e) - 0.5 * e - 1)
cw_nest = test_clark_west(actual, f_mean, f_ar; h=1)
report(cw_nest)
```

```@example fceval_grp
(dm_se_stat = round(dm.statistic; digits=3),   dm_se_p = round(dm.pvalue; digits=4),
 dm_ad_stat = round(dm_abs.statistic; digits=3), dm_ad_p = round(dm_abs.pvalue; digits=4),
 dm_linex_p = round(dm_linx.pvalue; digits=4),
 cw_stat = round(cw_nest.statistic; digits=3),  cw_p = round(cw_nest.pvalue; digits=4))
```

Because the historical mean is nested inside `AR(2)` (setting ``\phi_1 = \phi_2 = 0``), [`test_clark_west`](@ref) is the valid hypothesis test and confirms that the autoregressive terms significantly improve out-of-sample MSPE beyond the nested constant-mean benchmark. For multi-step forecasts (``h > 1``), pass `h` to `test_diebold_mariano` and `test_clark_west` so the HAC estimator accounts for ``\operatorname{MA}(h-1)`` serial correlation, and switch to `kernel=:bartlett` if the rectangular long-run variance estimate turns negative in short samples.

### Efficiency & Encompassing: Mincer–Zarnowitz & HLN Encompassing

[`test_mincer_zarnowitz`](@ref) tests weak forecast efficiency via the linear regression of realizations on forecasts [mincer_zarnowitz1969](@cite), while [`test_encompassing`](@ref) tests whether forecast 1 encompasses all predictive content of forecast 2 [harvey_leybourne_newbold1998](@cite):

```math
y_t = a + b \hat{y}_t + u_t \quad \bigl(H_0:\; a = 0,\; b = 1\bigr), \qquad y_t = a + b_1 \hat{y}_{1,t} + b_2 \hat{y}_{2,t} + u_t \quad \bigl(H_0:\; b_2 = 0\bigr)
```

where:
- Both regressions use a Newey–West HAC covariance matrix at lag `lags` (`lags=0` gives the White HC0 heteroskedasticity-robust sandwich) [newey_west1987](@cite)
- `test_mincer_zarnowitz` reports both the joint Wald statistic ``W \sim \chi^2(2)`` and the finite-sample ``F = W/2 \sim F(2, T-2)``
- `test_encompassing` evaluates the two-sided ``t = \hat{b}_2 / \operatorname{SE}_{\text{HAC}}(\hat{b}_2)`` against ``t_{T-3}``; non-rejection indicates forecast 1 encompasses forecast 2

```@example fceval_grp
mz_ar  = test_mincer_zarnowitz(actual, f_ar; lags=0)
mz_syn = test_mincer_zarnowitz(y_syn, fc_syn; lags=0)
enc_ar_rw   = test_encompassing(actual, f_ar, f_rw; lags=0)
enc_mean_ar = test_encompassing(actual, f_mean, f_ar; lags=0)
report(mz_ar)
```

```@example fceval_grp
(ar_mz_p = round(mz_ar.pvalue_wald; digits=4),
 syn_mz_p = round(mz_syn.pvalue_wald; digits=4),
 ar_encompasses_rw_p = round(enc_ar_rw.pvalue; digits=4),
 mean_encompasses_ar_p = round(enc_mean_ar.pvalue; digits=4))
```

`AR(2)` rejects joint Mincer–Zarnowitz efficiency at 5% (`ar_mz_p = 0.0112`) because expanding-window forecasts over-predicted post-2000 GDP growth (`ME = -0.1650`), and the biased synthetic forecast `fc_syn` is strongly rejected (`syn_mz_p = 0.0`). In the encompassing tests, `AR(2)` encompasses the random walk (`ar_encompasses_rw_p = 0.6043`), whereas the historical mean fails to encompass `AR(2)` (`mean_encompasses_ar_p < 0.01`, confirming that autoregressive dynamics add significant predictive information).

![Mincer-Zarnowitz forecast efficiency regression diagnostic](assets/plots/mincer_zarnowitz.svg)
![Mincer-Zarnowitz forecast efficiency regression diagnostic (dark)](assets/plots/mincer_zarnowitz_dark.svg)

### Optimal Forecast Combination

[`combine_forecasts`](@ref) pools a ``T \times M`` forecast matrix ``F`` against realized values ``y`` under three weighting rules: equal averaging (`:equal`), Bates–Granger inverse-MSE weighting (`:bates_granger`) [bates_granger1969](@cite), and Granger–Ramanathan sum-to-one constrained least squares (`:granger_ramanathan`) [granger_ramanathan1984](@cite):

```math
w_j^{\text{BG}} = \frac{\operatorname{MSE}_j^{-1}}{\sum_{k=1}^{M} \operatorname{MSE}_k^{-1}}, \qquad w^{\text{GR}} = \arg\min_{\mathbf{1}'w = 1} \|y - F w\|_2^2 = \Sigma^{-1} c + \Sigma^{-1}\mathbf{1}\frac{1 - \mathbf{1}'\Sigma^{-1} c}{\mathbf{1}'\Sigma^{-1}\mathbf{1}}
```

where:
- ``\operatorname{MSE}_j = T^{-1}\sum_{t=1}^T (y_t - F_{tj})^2`` is model ``j``'s mean squared forecast error
- ``\Sigma = F'F`` and ``c = F'y`` define the closed-form KKT solution for `:granger_ramanathan`, whose weights sum to `1` and may take negative values to cancel correlated errors across models

```@example fceval_grp
comb_eq = combine_forecasts(actual, F; method=:equal, model_names=models)
comb_bg = combine_forecasts(actual, F; method=:bates_granger, model_names=models)
ev_comb = forecast_evaluate(actual, hcat(f_ar, comb_eq.combined, comb_bg.combined, comb_gr.combined);
                            model_names=["AR(2)", "Equal", "Bates-Granger", "Granger-Ramanathan"])
(bg_weights = round.(comb_bg.weights; digits=3),
 gr_weights = round.(comb_gr.weights; digits=3),
 rmse_all = round.(ev_comb.values[:, 3]; digits=4))
```

Inverse-MSE weighting downweights the noisier random walk relative to equal averaging, while constrained least squares adjusts weights further for cross-model error correlation.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `seasonal_period` | `Int` | `1` | Seasonal lag ``m`` for naive-forecast MASE denominator in `forecast_evaluate` |
| `insample` | `Union{Nothing,AbstractVector}` | `nothing` | Optional in-sample realization vector for MASE scaling (`nothing` uses `actual`) |
| `model_names` | `Union{Nothing,AbstractVector{<:AbstractString}}` | `nothing` | Model labels for `forecast_evaluate` and `combine_forecasts` (`nothing` uses `"Model j"`) |
| `h` | `Int` | `1` | Forecast horizon in `test_diebold_mariano` and `test_clark_west` (sets HAC truncation lag ``h - 1``) |
| `loss` | `Union{Symbol,Function}` | `:se` (untyped default) | Loss function in `test_diebold_mariano`: `:se` (squared), `:ad` (absolute), or callable `e -> g(e)` |
| `hln` | `Bool` | `true` | Apply Harvey–Leybourne–Newbold small-sample scaling and ``t_{T-1}`` reference distribution |
| `kernel` | `Symbol` | `:rectangular` (`DM`/`CW`), `:bartlett` (`MZ`/`encompassing`) | HAC kernel: `:rectangular` or `:bartlett` in DM/CW; any `lrvar` kernel in MZ/encompassing |
| `alternative` | `Symbol` | `:two_sided` (`DM`), `:greater` (`CW`) | Alternative hypothesis: `:two_sided`, `:less`, or `:greater` |
| `lags` | `Int` | `0` | Newey–West truncation lag in `test_mincer_zarnowitz` and `test_encompassing` (`0` = White HC0) |
| `method` | `Symbol` | `:equal` | Weighting rule in `combine_forecasts`: `:equal`, `:bates_granger`, or `:granger_ramanathan` |

## Stored Results

All result types support `report`; hypothesis test types subtype `StatsAPI.HypothesisTest` and implement `StatsAPI.pvalue`.

| Type | Key Fields | Accessors & Reporting |
|---|---|---|
| `ForecastEvaluation{T}` | `models::Vector{String}`, `metrics::Vector{String}`, `values::Matrix{T}` (`M × 8`), `decomp::Matrix{T}` (`M × 3`: bias, variance, covariance), `n::Int` | `report`, `plot_result` |
| `DMTestResult{T}` | `statistic::T`, `pvalue::T`, `dbar::T`, `lrvar::T`, `h::Int`, `loss::Symbol`, `hln::Bool`, `alternative::Symbol`, `T_obs::Int` | `StatsAPI.pvalue`, `report` |
| `ClarkWestResult{T}` | `statistic::T`, `pvalue::T`, `fbar::T`, `lrvar::T`, `h::Int`, `alternative::Symbol`, `T_obs::Int` | `StatsAPI.pvalue`, `report` |
| `MincerZarnowitzResult{T}` | `a::T`, `b::T`, `se::Vector{T}`, `wald::T`, `pvalue_wald::T`, `fstat::T`, `pvalue_f::T`, `lags::Int`, `kernel::Symbol`, `T_obs::Int` | `StatsAPI.pvalue` (returns `pvalue_wald`), `report`, `plot_result` |
| `ForecastEncompassingResult{T}` | `b1::T`, `b2::T`, `se_b2::T`, `tstat::T`, `pvalue::T`, `lags::Int`, `kernel::Symbol`, `T_obs::Int` | `StatsAPI.pvalue`, `report` |
| `ForecastCombination{T}` | `weights::Vector{T}`, `combined::Vector{T}`, `method::Symbol`, `mse::Vector{T}`, `models::Vector{String}` | `report` |

## Methods & Formulas

### Nested vs. Non-Nested Asymptotics & Truncated HAC Variance

When two forecasting models are non-nested, the loss differential ``d_t = g(e_{1,t}) - g(e_{2,t})`` has strictly positive asymptotic variance under the equal-accuracy null, and [`test_diebold_mariano`](@ref) is asymptotically normal (or ``t_{T-1}`` after Harvey–Leybourne–Newbold scaling) [diebold_mariano1995](@cite), [harvey_leybourne_newbold1997](@cite). When a restricted model is nested inside an unrestricted competitor, population forecast errors coincide under the null (``e_{\text{small},t} = e_{\text{big},t}``), causing the raw squared-error differential to become degenerate while finite-sample estimation noise inflates ``\hat{e}_{\text{big},t}^2``. Subtracting the squared forecast difference ``(\hat{y}_{\text{small},t} - \hat{y}_{\text{big},t})^2 = (e_{\text{big},t} - e_{\text{small},t})^2`` inside [`test_clark_west`](@ref) centers the statistic at zero under the null and restores standard-normal inference [clark_west2007](@cite).

In both [`test_diebold_mariano`](@ref) and [`test_clark_west`](@ref), the scalar long-run variance uses the ``\div T`` sample autocovariance convention ``\hat{V} = \hat{\gamma}_0 + 2 \sum_{j=1}^{h-1} w_j \hat{\gamma}_j`` with rectangular weights ``w_j = 1`` (`kernel=:rectangular`) or Bartlett weights ``w_j = 1 - j/h`` (`kernel=:bartlett`), which guarantees ``\hat{V} > 0`` whenever the rectangular estimator turns negative at long horizons. Both [`test_mincer_zarnowitz`](@ref) and [`test_encompassing`](@ref) validate `kernel` strictly even when `lags == 0`, delegating to `newey_west` for ``L \ge 1`` and the White HC0 sandwich for ``L = 0``.

In [`forecast_evaluate`](@ref), `MAPE` skips periods where ``|y_t| \le \sqrt{\epsilon_T}`` and `sMAPE` skips periods where ``|y_t| + |\hat{y}_t| \le \sqrt{\epsilon_T}`` (returning `NaN` if all observations are skipped), preventing division-by-zero blowups on growth rates crossing zero. In [`test_encompassing`](@ref), rank-revealing collinearity detection checks `[1, fc1, fc2]` prior to solving normal equations so duplicate or linearly dependent forecast columns fail cleanly rather than producing spurious standard errors.

### Typed Error Diagnostics

- `DimensionMismatch`: raised when `actual`, `fc`, `e1`/`e2`, or `F` rows have mismatched lengths.
- `ArgumentError`: raised for `n < 2`, `h < 1`, `lags < 0`, unrecognized `loss`/`kernel`/`alternative`/`method` tokens, mismatched `model_names` length, non-positive HAC long-run variance ``\hat{V} \le 0`` in DM/CW (e.g., identical forecast series), or zero MSE in `:bates_granger`.
- `DataValidationError`: raised by `test_mincer_zarnowitz` and `test_encompassing` on `NaN`/`Inf` entries or zero-variance constant forecasts (`fc`, `fc1`, `fc2`, or `fc2 - fc1`).
- `SingularSystemError`: raised by `test_mincer_zarnowitz` and `test_encompassing` when the regression design matrix ``X'X`` is numerically singular or forecasts are linearly collinear.

## References

- [bates_granger1969](@cite)
- [clark_west2007](@cite)
- [diebold_mariano1995](@cite)
- [granger_ramanathan1984](@cite)
- [harvey_leybourne_newbold1997](@cite)
- [harvey_leybourne_newbold1998](@cite)
- [hyndman_koehler2006](@cite)
- [mincer_zarnowitz1969](@cite)
- [newey_west1987](@cite)
- [theil1966](@cite)

**See also:** [ARIMA & Structural State-Space Models](@ref arima_statespace), [VAR & Bayesian VAR](@ref var_bvar), [ARDL, MIDAS & Cointegrating Regressions](@ref ardl_midas_cointreg), [Nowcasting](@ref nowcasting), [Reporting & Tables](@ref reporting_tables), [Visualization](@ref visualization), [API Reference](@ref api_page).
