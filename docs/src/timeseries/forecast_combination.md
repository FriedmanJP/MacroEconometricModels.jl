# [Forecast Combination](@id forecast_combination)

Forecast combination (`combine_forecasts`) pools competing point forecasts into a single consensus series to diversify idiosyncratic model misspecification and estimation variance. This page documents equal-weight averaging (`:equal`), Bates–Granger inverse-MSE weighting (`:bates_granger`), and Granger–Ramanathan sum-to-one constrained least squares (`:granger_ramanathan`).

```@setup fccomb
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(2026)

# Quarterly US real GDP growth (FRED-QD GDPC1, percent log-diff through 2019Q4)
qd  = load_example(:fred_qd)
gdp = vec(to_matrix(apply_tcode(qd[:, ["GDPC1"]]))) .* 100
gdp = gdp[1:243]

# Expanding-window 1-step-ahead forecasts (80 quarters)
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
F            = hcat(f_ar2, f_rw, f_mean)
models       = ["AR(2)", "Random walk", "Historical mean"]
```

## Syntax

```julia
# Combine T x M forecast matrix F against realized target series actual
comb = combine_forecasts(actual, F; method=:equal, model_names=nothing)
```

## Quick Start

Combine three expanding-window U.S. real GDP growth forecasts [mccracken_ng2020](@cite) using Bates–Granger inverse-MSE weights (`method=:bates_granger`):

```@example fccomb
comb_bg = combine_forecasts(actual, F; method=:bates_granger, model_names=models)
report(comb_bg)
```

Compute constrained least squares combination weights via Granger–Ramanathan (`method=:granger_ramanathan`):

```@example fccomb
comb_gr = combine_forecasts(actual, F; method=:granger_ramanathan, model_names=models)
report(comb_gr)
```

## Model Specification

Given realized series ``y \in \mathbb{R}^T`` and a ``T \times M`` matrix ``F`` of competing point forecasts, a linear combination forms ``\hat{y}_c = F w`` with weights satisfying ``\mathbf{1}'w = 1``. `combine_forecasts` implements three classical weighting rules [bates_granger1969](@cite), [granger_ramanathan1984](@cite):

```math
\begin{aligned}
\text{Equal}\;(\texttt{:equal}): \quad & w_j^{\text{eq}} = \frac{1}{M} \\
\text{Bates–Granger}\;(\texttt{:bates\_granger}): \quad & w_j^{\text{BG}} = \frac{\mathrm{MSE}_j^{-1}}{\sum_{k=1}^{M} \mathrm{MSE}_k^{-1}}, \qquad \mathrm{MSE}_j = \frac{1}{T}\sum_{t=1}^{T} (y_t - F_{tj})^2 \\
\text{Granger–Ramanathan}\;(\texttt{:granger\_ramanathan}): \quad & w^{\text{GR}} = \arg\min_{\mathbf{1}'w = 1} \|y - F w\|_2^2 = \Sigma^{-1} c + \Sigma^{-1}\mathbf{1}\frac{1 - \mathbf{1}'\Sigma^{-1} c}{\mathbf{1}'\Sigma^{-1}\mathbf{1}}
\end{aligned}
```

where:
- ``\mathrm{MSE}_j`` is model ``j``'s mean squared forecast error against `actual`
- ``\Sigma = F'F`` and ``c = F'y`` define the closed-form Karush–Kuhn–Tucker (KKT) solution for `:granger_ramanathan`
- Equal and Bates–Granger weights are strictly positive and sum to `1`, whereas Granger–Ramanathan weights sum to `1` without sign restrictions and may take negative values to cancel positively correlated forecast errors across models

## Empirical Usage

### Comparing Combination Schemes

Benchmarking equal averaging, inverse-MSE weighting, and constrained least squares directly against the best individual model (`AR(2)`) via `forecast_evaluate` quantifies the accuracy gains of pooling:

```@example fccomb
comb_eq = combine_forecasts(actual, F; method=:equal, model_names=models)
report(comb_eq)
```

```@example fccomb
F_bench = hcat(f_ar2, f_rw, f_mean, comb_eq.combined, comb_bg.combined, comb_gr.combined)
ev_comb = forecast_evaluate(actual, F_bench; insample=insample_gdp,
                            model_names=["AR(2)", "Random walk", "Mean",
                                         "Equal", "Bates-Granger", "Granger-Ramanathan"])
report(ev_comb)
```

Inverse-MSE weighting sharply downweights the high-MSE random walk relative to simple equal averaging, bringing RMSE close to the top individual model. Constrained least squares (`:granger_ramanathan`) achieves the lowest in-sample evaluation RMSE by exploiting error covariance across forecasts.

### Out-of-Sample Weight Estimation

Because `:bates_granger` and `:granger_ramanathan` estimate weights using realized outcomes `actual`, evaluating genuine out-of-sample combination accuracy requires fitting weights on an initial training window and applying `F_test * comb.weights` to subsequent realizations:

```@example fccomb
split_idx = 40
F_train, y_train = F[1:split_idx, :], actual[1:split_idx]
F_test,  y_test  = F[(split_idx + 1):end, :], actual[(split_idx + 1):end]

w_eq = combine_forecasts(y_train, F_train; method=:equal).weights
w_bg = combine_forecasts(y_train, F_train; method=:bates_granger).weights
w_gr = combine_forecasts(y_train, F_train; method=:granger_ramanathan).weights

ev_oos = forecast_evaluate(y_test, hcat(F_test[:, 1], F_test * w_eq, F_test * w_bg, F_test * w_gr);
                           insample=insample_gdp,
                           model_names=["AR(2)", "OOS Equal", "OOS Bates-Granger", "OOS Granger-Ramanathan"])
report(ev_oos)
```

Splitting the evaluation sample demonstrates the well-known forecast-combination puzzle: simple equal and inverse-MSE weights often hold up strongly out of sample when estimation error in unconstrained regression weights offsets their in-sample MSE advantage.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:equal` | Weighting scheme: `:equal`, `:bates_granger`, or `:granger_ramanathan` |
| `model_names` | `Union{Nothing,AbstractVector{<:AbstractString}}` | `nothing` | Labels for the ``M`` forecast columns (`nothing` assigns `"Model 1"`, ..., `"Model M"`) |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `ForecastCombination{T}` | `weights::Vector{T}`, `combined::Vector{T}` (`F * weights`), `method::Symbol`, `mse::Vector{T}`, `models::Vector{String}` | `report` |

## Methodology

### Constrained Least Squares Formulation

[bates_granger1969](@citet) derive optimal variance-minimizing combination weights under uncorrelated forecast errors, simplifying to inverse-MSE weights ``w_j \propto \mathrm{MSE}_j^{-1}`` without estimating an ``M \times M`` error covariance matrix. [granger_ramanathan1984](@citet) formulate combination directly as constrained least squares minimizing ``\|y - F w\|_2^2`` subject to ``\mathbf{1}'w = 1`` (their Specification B), solved analytically via the saddle-point KKT system:

```math
\begin{bmatrix} F'F & \mathbf{1} \\ \mathbf{1}' & 0 \end{bmatrix} \begin{bmatrix} w \\ \lambda \end{bmatrix} = \begin{bmatrix} F'y \\ 1 \end{bmatrix}
```

where:
- ``\lambda`` is the scalar Lagrange multiplier enforcing ``\mathbf{1}'w = 1``
- `combine_forecasts` inverts ``\Sigma = F'F`` via `robust_inv` so near-collinear forecast pools remain numerically stable

### Error Diagnostics

- `DimensionMismatch`: raised when `size(F, 1)` does not match `length(actual)`.
- `ArgumentError`: raised when `F` has zero columns (`M < 1`), `method` is not `:equal`, `:bates_granger`, or `:granger_ramanathan`, `length(model_names)` does not equal `M`, or any individual forecast has zero MSE under `method=:bates_granger` (division by zero).

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Point Forecast Accuracy](@ref forecast_accuracy), [Predictive Accuracy Comparison](@ref predictive_ability_tests), [Forecast Calibration](@ref forecast_calibration), [Univariate Time Series API](@ref api_timeseries).
