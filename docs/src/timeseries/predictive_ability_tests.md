# [Predictive Accuracy Comparison](@id predictive_ability_tests)

Equal predictive accuracy tests determine whether observed differences in out-of-sample forecast loss between two competing models reflect genuine predictive gains rather than sampling noise. This page documents the Diebold–Mariano test with Harvey–Leybourne–Newbold small-sample adjustment (`test_diebold_mariano`) for non-nested models and the Clark–West adjusted-MSPE test (`test_clark_west`) for nested models.

```@setup fctest
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(2026)

# Quarterly US real GDP growth (FRED-QD GDPC1, percent log-diff through 2019Q4)
qd  = load_example(:fred_qd)
gdp = vec(to_matrix(apply_tcode(qd[:, ["GDPC1"]]))) .* 100
gdp = gdp[1:243]

# Expanding-window 1-step and 4-step pseudo-out-of-sample forecasts (80 quarters)
f1_ar2, f1_rw, f1_mean = Float64[], Float64[], Float64[]
f4_ar2, f4_rw, f4_mean = Float64[], Float64[], Float64[]
for t in (length(gdp) - 79):length(gdp)
    tr1 = gdp[1:t - 1]
    push!(f1_ar2,  forecast(estimate_ar(tr1, 2), 1).forecast[1])
    push!(f1_rw,   tr1[end])
    push!(f1_mean, mean(tr1))

    tr4 = gdp[1:t - 4]
    push!(f4_ar2,  forecast(estimate_ar(tr4, 2), 4).forecast[4])
    push!(f4_rw,   tr4[end])
    push!(f4_mean, mean(tr4))
end
actual = gdp[end - 79:end]
```

## Syntax

```julia
# Non-nested equal predictive accuracy: Diebold-Mariano with optional HLN adjustment
dm = test_diebold_mariano(e1, e2; h=1, loss=:se, hln=true,
                          kernel=:rectangular, alternative=:two_sided)
dm = test_diebold_mariano(actual, fc1, fc2; h=1, loss=:se, hln=true,
                          kernel=:rectangular, alternative=:two_sided)

# Nested equal predictive accuracy: Clark-West adjusted MSPE test
cw = test_clark_west(e_small, e_big; h=1, kernel=:rectangular,
                     alternative=:greater)
cw = test_clark_west(actual, fc_small, fc_big; h=1, kernel=:rectangular,
                     alternative=:greater)
```

Both functions accept either precomputed forecast error vectors `(e1, e2)` (following ``e_t = y_t - \hat{y}_t``) or raw `(actual, fc1, fc2)` series directly.

## Quick Start

Test whether the expanding-window `AR(2)` forecast achieves different squared forecast error than the non-nested no-change random walk on U.S. real GDP growth [mccracken_ng2020](@cite):

```@example fctest
dm_se = test_diebold_mariano(actual, f1_ar2, f1_rw; h=1, loss=:se)
report(dm_se)
```

Test whether `AR(2)` improves mean squared prediction error over the **nested** expanding historical mean (where ``\phi_1 = \phi_2 = 0``) using `test_clark_west`:

```@example fctest
cw_1 = test_clark_west(actual, f1_mean, f1_ar2; h=1)
report(cw_1)
```

## Model Specification

### Diebold–Mariano Non-Nested Test

Given two non-nested forecast error series ``e_{1,t} = y_t - \hat{y}_{1,t}`` and ``e_{2,t} = y_t - \hat{y}_{2,t}`` evaluated under loss function ``g(\cdot)``, define the period-``t`` loss differential ``d_t = g(e_{1,t}) - g(e_{2,t})``. [diebold_mariano1995](@citet) test ``H_0: \mathbb{E}[d_t] = 0`` with the HAC-standardized mean differential, refined for finite samples by [harvey_leybourne_newbold1997](@citet):

```math
\mathrm{DM} = \frac{\bar{d}}{\sqrt{\hat{V}_d / T}}, \qquad \mathrm{DM}_{\mathrm{HLN}} = \sqrt{\frac{T + 1 - 2h + h(h - 1)/T}{T}} \cdot \mathrm{DM}
```

where:
- ``\bar{d} = T^{-1}\sum_{t=1}^{T} d_t`` is the average loss differential (positive values indicate model 1 incurs higher loss than model 2)
- ``g(e)`` is squared error (`loss=:se`), absolute error (`loss=:ad`), or any custom unary function ``e \mapsto g(e)``
- ``\hat{V}_d = \hat{\gamma}_0 + 2\sum_{j=1}^{h-1} w_j \hat{\gamma}_j`` is the truncated HAC long-run variance at lag ``h - 1`` accounting for the ``\mathrm{MA}(h-1)`` serial correlation of optimal ``h``-step errors
- ``\mathrm{DM}_{\mathrm{HLN}}`` is referenced to ``t_{T-1}`` (`hln=true`), whereas the unadjusted ``\mathrm{DM}`` (`hln=false`) is referenced to ``\mathcal{N}(0, 1)``

### Clark–West Nested Test

When the smaller (parsimonious) model is **nested** inside the larger model, population errors coincide under the null (``e_{\text{small},t} = e_{\text{big},t}``), causing the raw squared-error differential to become degenerate while estimation noise inflates ``\hat{e}_{\text{big},t}^2``. [clark_west2007](@citet) adjust the MSPE differential to recenter the statistic at zero under the null:

```math
\hat{f}_t = e_{\text{small},t}^2 - \Bigl(e_{\text{big},t}^2 - \bigl(\hat{y}_{\text{small},t} - \hat{y}_{\text{big},t}\bigr)^2\Bigr), \qquad \mathrm{CW} = \frac{\bar{f}}{\sqrt{\hat{V}_f / T}}
```

where:
- ``\hat{y}_{\text{small},t} - \hat{y}_{\text{big},t} = e_{\text{big},t} - e_{\text{small},t}`` removes the finite-sample variance penalty paid by the larger model for estimating zero parameters under ``H_0``
- ``\hat{V}_f`` is the truncated HAC long-run variance of ``\hat{f}_t`` at lag ``h - 1``
- ``\mathrm{CW}`` tests ``H_0: \mathbb{E}[\hat{f}_t] \le 0`` against the one-sided `:greater` alternative (the larger model lowers MSPE) using standard normal critical values

## Empirical Usage

### Alternative Loss Functions

`test_diebold_mariano` accepts `loss=:ad` (absolute error) or any custom asymmetric loss function such as linex ``g(e) = \exp(a e) - a e - 1``, enabling robustness checks when policymakers penalize under-prediction and over-prediction differently:

```@example fctest
dm_ad = test_diebold_mariano(actual, f1_ar2, f1_rw; h=1, loss=:ad)
report(dm_ad)
```

```@example fctest
dm_linex = test_diebold_mariano(actual, f1_ar2, f1_rw; h=1,
                                loss=e -> exp(0.5 * e) - 0.5 * e - 1)
report(dm_linex)
```

### Multi-Step Horizon Inference

At horizon ``h = 4``, overlapping quarterly forecast errors exhibit up to ``\mathrm{MA}(3)`` autocorrelation. Passing `h=4` automatically sets the HAC truncation lag to ``h - 1 = 3``, and choosing `kernel=:bartlett` guarantees a strictly positive long-run variance estimate in moderate evaluation samples:

```@example fctest
dm_h4 = test_diebold_mariano(actual, f4_ar2, f4_rw; h=4, loss=:se, kernel=:bartlett)
report(dm_h4)
```

```@example fctest
cw_h4 = test_clark_west(actual, f4_mean, f4_ar2; h=4, kernel=:bartlett)
report(cw_h4)
```

At one-quarter horizon, `AR(2)` significantly outperforms both the random walk (negative DM statistic under squared, absolute, and linex losses) and the nested expanding mean (significant positive CW statistic). At four-quarter horizon, the evidence weakens substantially, reflecting limited medium-horizon predictability in quarterly real GDP growth.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `h` | `Int` | `1` | Forecast horizon (sets HAC truncation lag to ``h - 1``) |
| `loss` | `Union{Symbol,Function}` | `:se` (untyped default) | Loss function in `test_diebold_mariano`: `:se` (squared), `:ad` (absolute), or callable `e -> g(e)` |
| `hln` | `Bool` | `true` | Apply Harvey–Leybourne–Newbold small-sample scaling and ``t_{T-1}`` reference distribution in `test_diebold_mariano` |
| `kernel` | `Symbol` | `:rectangular` | Truncated HAC kernel: `:rectangular` (``w_j = 1``) or `:bartlett` (``w_j = 1 - j/h``) |
| `alternative` | `Symbol` | `:two_sided` (`DM`), `:greater` (`CW`) | Alternative hypothesis: `:two_sided`, `:less`, or `:greater` |

## Stored Results

Both result structs subtype `StatsAPI.HypothesisTest` and implement `StatsAPI.pvalue`.

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `DMTestResult{T}` | `statistic::T`, `pvalue::T`, `dbar::T`, `lrvar::T`, `h::Int`, `loss::Symbol`, `hln::Bool`, `alternative::Symbol`, `T_obs::Int` | `report`, `StatsAPI.pvalue` |
| `ClarkWestResult{T}` | `statistic::T`, `pvalue::T`, `fbar::T`, `lrvar::T`, `h::Int`, `alternative::Symbol`, `T_obs::Int` | `report`, `StatsAPI.pvalue` |

## Methodology

### Truncated Long-Run Variance

Both `test_diebold_mariano` and `test_clark_west` compute the scalar long-run variance using the ``\div T`` sample autocovariance convention:

```math
\hat{V} = \hat{\gamma}_0 + 2 \sum_{j=1}^{h-1} w_j \, \hat{\gamma}_j, \qquad \hat{\gamma}_j = \frac{1}{T}\sum_{t=1}^{T-j} (x_t - \bar{x})(x_{t+j} - \bar{x})
```

where:
- ``w_j = 1`` under `kernel=:rectangular` (the exact truncated periodogram estimator of [diebold_mariano1995](@citet))
- ``w_j = 1 - j / h`` under `kernel=:bartlett`, which guarantees positive semi-definiteness when negative sample autocovariances make the rectangular estimate non-positive at multi-step horizons
- The small-sample factor ``\sqrt{(T + 1 - 2h + h(h - 1)/T)/T}`` of [harvey_leybourne_newbold1997](@citet) corrects downward finite-sample bias in ``\hat{V}_d`` and shifts inference from ``\mathcal{N}(0, 1)`` to ``t_{T-1}``

### Error Diagnostics

- `DimensionMismatch`: raised when `(e1, e2)` or `(actual, fc1, fc2)` do not share identical lengths.
- `ArgumentError`: raised when `h < 1`, `loss` is not `:se`, `:ad`, or callable, `kernel` is not `:rectangular` or `:bartlett`, `alternative` is not `:two_sided`, `:less`, or `:greater`, or the estimated long-run variance satisfies ``\hat{V} \le 0`` (e.g., identical forecasts or negative rectangular variance at large `h`; switch to `kernel=:bartlett`).

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Point Forecast Accuracy](@ref forecast_accuracy), [Forecast Calibration](@ref forecast_calibration), [Forecast Combination](@ref forecast_combination), [Univariate Time Series API](@ref api_timeseries).
