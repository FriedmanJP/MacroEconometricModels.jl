# [Asymmetric GARCH Models](@id asymmetric_garch)

Asymmetric conditional heteroskedasticity models capture the leverage effect—the empirical regularity that negative return shocks increase future volatility more sharply than positive shocks of equal magnitude. This page documents exponential GARCH ([`estimate_egarch`](@ref)), Glosten-Jagannathan-Runkle threshold GARCH ([`estimate_gjr_garch`](@ref)), asymmetric power ARCH ([`estimate_aparch`](@ref)), news impact curve evaluation ([`news_impact_curve`](@ref)), and sign-bias testing ([`test_sign_bias`](@ref)).

```@setup asym_garch
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(2026)

# Calibrated leverage-effect return series (omega=0.08, alpha=0.15, gamma=0.20, beta=0.65)
y_lev = dgp_garch_family(rng; kind=:gjr, omega=0.08, alpha=0.15, gamma=0.20,
                         beta=0.65, T=600, burn=100).y

# Fat-tailed asymmetric return series (Student-t, nu=6.0)
y_lev_t = dgp_garch_family(rng; kind=:gjr, omega=0.08, alpha=0.15, gamma=0.20,
                           beta=0.65, dist=:student_t, nu=6.0, T=600, burn=100).y
```

## Syntax

```julia
# Asymmetric volatility estimators
m_gjr = estimate_gjr_garch(y, p=1, q=1; method=:mle, dist=:normal, max_iter=1000)
m_eg  = estimate_egarch(y, p=1, q=1; method=:mle, dist=:normal, max_iter=1000)
m_ap  = estimate_aparch(y, p=1, q=1; fix_delta=nothing, fix_gamma=nothing,
                        method=:mle, max_iter=1500)

# News impact curve, forecasting, and sign-bias diagnostic
nic   = news_impact_curve(m_gjr; range=(-3.0, 3.0), n_points=200)
fc    = forecast(m_gjr, h; conf_level=DEFAULT_CI_MACRO, n_sim=10000,
                 rng=Random.default_rng(), seed=nothing)
sb    = test_sign_bias(m_gjr)
```

All three estimators accept real `AbstractVector` inputs or single-column [`TimeSeriesData`](@ref) containers.

## Quick Start

Estimate a `GJR-GARCH(1, 1)` model on the asymmetric return series `y_lev` and verify the positive leverage coefficient ``\hat{\gamma}_1 > 0``:

```@example asym_garch
m_gjr = estimate_gjr_garch(y_lev, 1, 1)
report(m_gjr)
```

Estimate an exponential `EGARCH(1, 1)` model on the same return series, where negative ``\hat{\gamma}_1 < 0`` captures higher volatility after negative news:

```@example asym_garch
m_eg = estimate_egarch(y_lev, 1, 1)
report(m_eg)
```

## Model Specification

Let ``y_t = \mu + \varepsilon_t`` with ``\varepsilon_t = \sigma_t z_t`` and unit-variance standardized innovations ``z_t``. Three canonical asymmetric recursions generalize symmetric GARCH [bollerslev1986](@cite) by differentiating negative and positive lagged shocks [glosten_jagannathan_runkle1993](@cite), [nelson1991](@cite), [ding_granger_engle1993](@cite):

```math
\begin{aligned}
\text{GJR-GARCH}(p, q): \quad & \sigma_t^2 = \omega + \sum_{i=1}^{q} \bigl(\alpha_i + \gamma_i \mathbf{1}\{\varepsilon_{t-i} < 0\}\bigr)\varepsilon_{t-i}^2 + \sum_{j=1}^{p} \beta_j \sigma_{t-j}^2 \\
\text{EGARCH}(p, q): \quad & \ln \sigma_t^2 = \omega + \sum_{i=1}^{q} \Bigl(\alpha_i \bigl(|z_{t-i}| - \sqrt{2/\pi}\bigr) + \gamma_i z_{t-i}\Bigr) + \sum_{j=1}^{p} \beta_j \ln \sigma_{t-j}^2 \\
\text{APARCH}(p, q): \quad & \sigma_t^\delta = \omega + \sum_{i=1}^{q} \alpha_i \bigl(|\varepsilon_{t-i}| - \gamma_i \varepsilon_{t-i}\bigr)^\delta + \sum_{j=1}^{p} \beta_j \sigma_{t-j}^\delta
\end{aligned}
```

where:
- ``\gamma_i`` governs leverage asymmetry: a leverage effect corresponds to ``\gamma_i > 0`` in GJR-GARCH and APARCH (with ``|\gamma_i| < 1`` in APARCH), and ``\gamma_i < 0`` in EGARCH
- In GJR-GARCH, stationarity under symmetric ``z_t`` requires ``\sum_{i=1}^q (\alpha_i + \tfrac{1}{2}\gamma_i) + \sum_{j=1}^p \beta_j < 1``
- In EGARCH, modeling ``\ln\sigma_t^2`` guarantees strictly positive conditional variance without sign restrictions on ``\omega, \alpha_i, \gamma_i``, and stationarity requires ``\sum_{j=1}^p |\beta_j| < 1``
- In APARCH, the Box-Cox power ``\delta > 0`` nests symmetric GARCH (`fix_delta=2.0, fix_gamma=0.0`), GJR-GARCH (`fix_delta=2.0`), and threshold standard-deviation ARCH (`fix_delta=1.0`)

## Empirical Usage

### Fat-Tailed Asymmetric Estimation

Combining leverage with heavy-tailed conditional shocks via `dist=:student_t` (or `dist=:ged`) prevents extreme negative outliers from biasing the leverage slope upward:

```@example asym_garch
m_gjr_t = estimate_gjr_garch(y_lev_t, 1, 1; dist=:student_t)
report(m_gjr_t)
```

### Asymmetric Power ARCH

[`estimate_aparch`](@ref) estimates the power exponent ``\delta`` jointly with ``\gamma`` or pins either parameter through `fix_delta` / `fix_gamma`. Fitting threshold volatility (`fix_delta=1.0`) models conditional standard deviation directly [ding_granger_engle1993](@cite):

```@example asym_garch
m_ap = estimate_aparch(y_lev, 1, 1; fix_delta=1.0)
report(m_ap)
```

### Sign-Bias Verification

Engle and Ng [engle_ng1993](@cite) visualize leverage asymmetry through the news impact curve mapping lagged shock ``\varepsilon_{t-1}`` to ``\sigma_t^2`` holding ``\sigma_{t-1}^2`` at unconditional variance. Running [`test_sign_bias`](@ref) on the standardized residuals of `m_gjr` verifies that adding the asymmetric term removes residual sign and negative-size bias:

```@example asym_garch
nic_gjr = news_impact_curve(m_gjr; range=(-3.0, 3.0), n_points=100)
sb_gjr  = test_sign_bias(m_gjr)
report(sb_gjr)
```

![GARCH news impact curve](../assets/plots/news_impact_curve.svg)
![GARCH news impact curve (dark)](../assets/plots/news_impact_curve_dark.svg)

### Asymmetric Variance Forecasting

Generating multi-step variance forecasts via [`forecast`](@ref) simulates forward through the estimated asymmetric recursion so the shock-sign distribution enters the predictive variance fan accurately:

```@example asym_garch
fc_gjr = forecast(m_gjr, 10; n_sim=1000, rng=Xoshiro(205))
report(fc_gjr)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:mle` | Estimation method for `estimate_egarch`, `estimate_gjr_garch`, and `estimate_aparch` (must be `:mle`) |
| `dist` | `Symbol` | `:normal` | Innovation density in `estimate_egarch` and `estimate_gjr_garch`: `:normal`, `:student_t`, or `:ged` |
| `fix_delta` | `Union{Nothing,Real}` | `nothing` | Pin APARCH power ``\delta > 0`` (`nothing` estimates ``\delta`` freely; `1.0` gives threshold ARCH, `2.0` gives GJR-GARCH) |
| `fix_gamma` | `Union{Nothing,Real}` | `nothing` | Pin APARCH leverage ``\gamma \in (-1, 1)`` across lags (`nothing` estimates freely) |
| `max_iter` | `Int` | `1000` (`egarch`, `gjr_garch`), `1500` (`aparch`) | Maximum L-BFGS optimizer iterations |
| `cov_type` | `Symbol` | `:robust` | Standard-error covariance in `stderror`: `:robust` (Bollerslev-Wooldridge QML sandwich) or `:hessian` |
| `conf_level` | `Real` | `DEFAULT_CI_MACRO` (`0.68`) | Coverage probability in `(0, 1)` for `forecast` quantiles and `confint` |
| `n_sim` | `Int` | `10000` | Monte Carlo simulation paths for multi-step variance forecast bands |
| `range` | `Tuple{Real,Real}` | `(-3.0, 3.0)` | Shock range in standard-deviation units for `news_impact_curve` |
| `n_points` | `Int` | `200` | Grid size for `news_impact_curve` |
| `rng` / `seed` | `AbstractRNG` / `Union{Integer,Nothing}` | `Random.default_rng()` / `nothing` | Reproducible RNG controls for simulation-based `forecast` |

## Stored Results

All three model types subtype [`AbstractVolatilityModel`](@ref) and support the full `StatsAPI` interface, volatility accessors (`arch_order`, `garch_order`, `persistence`, `halflife`, `unconditional_variance`), [`news_impact_curve`](@ref), [`test_sign_bias`](@ref), [`test_nyblom`](@ref), [`forecast`](@ref), [`report`](@ref), and `Tables.jl` extraction.

| Type | Fields | Accessors |
|---|---|---|
| [`GJRGARCHModel`](@ref)`{T}` | `y`, `p`, `q`, `mu`, `omega`, `alpha`, `gamma`, `beta`, `conditional_variance`, `standardized_residuals`, `residuals`, `fitted`, `loglik`, `aic`, `bic`, `method`, `converged`, `iterations`, `param_vcov`, `dist`, `shape` | `StatsAPI`, `persistence`, `halflife`, `unconditional_variance`, `news_impact_curve`, `forecast`, `report`, `plot_result` |
| [`EGARCHModel`](@ref)`{T}` | Same fields as `GJRGARCHModel{T}` with log-variance intercept `omega` and signed leverage `gamma` | `StatsAPI`, `persistence`, `halflife`, `unconditional_variance`, `news_impact_curve`, `forecast`, `report`, `plot_result` |
| [`APARCHModel`](@ref)`{T}` | `y`, `p`, `q`, `mu`, `omega`, `alpha`, `gamma`, `beta`, `delta`, `sigma_delta`, `conditional_variance`, `standardized_residuals`, `residuals`, `fitted`, `loglik`, `aic`, `bic`, `fixed_delta`, `fixed_gamma`, `n_params`, `method`, `converged`, `iterations`, `param_vcov` | `StatsAPI`, `persistence`, `halflife`, `unconditional_variance`, `news_impact_curve`, `forecast`, `report`, `plot_result` |
| [`VolatilityForecast`](@ref)`{T}` | `forecast::Vector{T}`, `ci_lower::Vector{T}`, `ci_upper::Vector{T}`, `se::Vector{T}`, `horizon::Int`, `conf_level::T`, `model_type::Symbol` | `point_forecast`, `report`, `plot_result` |

## Methodology

### Quasi-Maximum Likelihood Inference

All three asymmetric estimators map constrained volatility parameters smoothly onto unconstrained coordinates (log transforms for positive scale and power terms, ``\tanh`` mapping for APARCH leverage ``\gamma \in (-1, 1)``, and shifted exponential transforms for Student-``t`` and GED shape parameters). A scaled Nelder-Mead warm-start feeds into L-BFGS optimization, after which `ForwardDiff` per-observation scores and the observed Hessian construct the Bollerslev-Wooldridge QML sandwich covariance ``\hat{V}_{\text{QMLE}} = \hat{H}^{-1}(\hat{S}'\hat{S})\hat{H}^{-1}`` projected back to natural coordinates by the delta method.

### News Impact Evaluation

[`news_impact_curve`](@ref) evaluates one-step conditional variance ``\sigma_t^2(\varepsilon)`` over `n_points` evenly spaced shocks ``\varepsilon`` across `range` (measured in unconditional standard deviations) while holding lagged variance fixed at the model's unconditional level ``\bar{\sigma}^2`` [engle_ng1993](@cite). For GJR-GARCH and APARCH, the curve exhibits a steeper slope for ``\varepsilon < 0`` than for ``\varepsilon > 0``; for EGARCH, the curve grows exponentially with distinct left and right curvatures.

### Error Diagnostics

- `ArgumentError`: thrown if `q < 1`, `p < 0`, `length(y) < 20`, `method != :mle`, `dist ∉ (:normal, :student_t, :ged)`, `fix_delta <= 0`, `abs(fix_gamma) >= 1`, `cov_type ∉ (:robust, :hessian)`, or `h < 1`.
- `DataValidationError`: thrown if `y` contains non-finite (`NaN` or `Inf`) observations.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Standard GARCH Models](@ref arch_garch), [Long-Memory Volatility Models](@ref long_memory_garch), [GARCH-MIDAS Models](@ref garch_midas), [Stochastic Volatility Models](@ref stochastic_volatility), [Univariate Time Series API](@ref api_timeseries).
