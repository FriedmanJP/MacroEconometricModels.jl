# [Standard GARCH Models](@id arch_garch)

Autoregressive conditional heteroskedasticity (ARCH) and generalized ARCH (GARCH) models capture volatility clustering, time-varying return variance, and fat-tailed conditional shock distributions in financial and macroeconomic return series. This page documents [`estimate_arch`](@ref), [`estimate_garch`](@ref), multi-step variance forecasting ([`forecast`](@ref)), news impact evaluation ([`news_impact_curve`](@ref)), and volatility adequacy diagnostics ([`test_sign_bias`](@ref), [`test_nyblom`](@ref), [`test_arch_lm`](@ref), [`test_ljung_box_squared`](@ref)).

```@setup std_garch
using MacroEconometricModels, Random, Statistics

# Federal Reserve Board H.10 daily spot FX rates, 2019-01-02 to 2025-12-31
frb = load_example(:frb_daily)
r_dts = dates(frb)[2:end]
r_eur = 100.0 .* diff(log.(frb[:, "DEXUSEU"]))   # USD/EUR daily log returns (%)
r_jpy = 100.0 .* diff(log.(frb[:, "DEXJPUS"]))   # JPY/USD daily log returns (%)
```

## Syntax

```julia
# ARCH(q) and GARCH(p, q) maximum likelihood estimation
m_arch  = estimate_arch(y, q; method=:mle, max_iter=500, dates=nothing)
m_garch = estimate_garch(y, p=1, q=1; method=:mle, dist=:normal, max_iter=1000,
                         dates=nothing)

# Variance forecasting, news impact, and persistence summaries
fc      = forecast(m_garch, h; conf_level=DEFAULT_CI_MACRO, n_sim=10000,
                   rng=Random.default_rng(), seed=nothing)
nic     = news_impact_curve(m_garch; range=(-3.0, 3.0), n_points=200)
pers    = persistence(m_garch)
hl      = halflife(m_garch)
uvar    = unconditional_variance(m_garch)

# Residual and parameter-stability diagnostics
sb      = test_sign_bias(m_garch)
ny      = test_nyblom(m_garch)
alm     = test_arch_lm(m_garch, q=5)
lbs     = test_ljung_box_squared(m_garch; lags=10)
```

Both [`estimate_arch`](@ref) and [`estimate_garch`](@ref) accept any real `AbstractVector` or single-column [`TimeSeriesData`](@ref) container.

## Quick Start

Estimate a Gaussian `GARCH(1, 1)` model on daily USD/EUR spot log returns from the Federal Reserve Board H.10 release [frb_h10_h15](@cite) and display its parameter table, Bollerslev-Wooldridge QML standard errors, persistence, and half-life:

```@example std_garch
g11 = estimate_garch(r_eur, 1, 1; dates=r_dts)
report(g11)
```

Generate a 10-step-ahead conditional variance forecast fan using reproducible Monte Carlo paths:

```@example std_garch
fc_g11 = forecast(g11, 10; n_sim=1000, rng=Xoshiro(102))
report(fc_g11)
```

## Model Specification

Standard conditional variance models decompose an observed return series into a constant conditional mean and a conditionally heteroskedastic innovation ``y_t = \mu + \varepsilon_t`` with ``\varepsilon_t = \sigma_t z_t``, where standardized shocks ``z_t`` are i.i.d. with mean zero and unit variance [engle1982](@cite), [bollerslev1986](@cite):

```math
\sigma_t^2 = \omega + \sum_{i=1}^{q} \alpha_i \varepsilon_{t-i}^2 + \sum_{j=1}^{p} \beta_j \sigma_{t-j}^2
```

where:
- ``\sigma_t^2 > 0`` is the conditional variance at period ``t``
- ``\omega > 0`` is the variance intercept
- ``\alpha_i \ge 0`` (`i = 1, ..., q`) measures the immediate ARCH reaction to lagged squared shocks; setting ``p = 0`` yields the pure ``\operatorname{ARCH}(q)`` model [engle1982](@cite)
- ``\beta_j \ge 0`` (`j = 1, ..., p`) measures autoregressive volatility persistence
- Covariance stationarity requires ``\sum_{i=1}^q \alpha_i + \sum_{j=1}^p \beta_j < 1``, yielding unconditional variance ``\bar{\sigma}^2 = \omega / \bigl(1 - \sum \alpha_i - \sum \beta_j\bigr)`` and volatility shock half-life ``\ln(0.5) / \ln\bigl(\sum \alpha_i + \sum \beta_j\bigr)``

Under [`estimate_garch`](@ref), the standardized innovation density ``z_t`` may be standard normal (`dist=:normal`), standardized Student-``t`` (`dist=:student_t`, estimating degrees of freedom ``\nu > 2``), or standardized Generalized Error Distribution (`dist=:ged`, estimating shape ``\nu > 0``).

## Empirical Usage

### Pure ARCH Estimation

Fitting an `ARCH(1)` specification via [`estimate_arch`](@ref) on daily USD/EUR returns illustrates the short-memory baseline before introducing autoregressive variance lags:

```@example std_garch
m_arch = estimate_arch(r_eur, 1; dates=r_dts)
report(m_arch)
```

![GARCH conditional volatility and standardized residuals](../assets/plots/model_garch.svg)
![GARCH conditional volatility and standardized residuals (dark)](../assets/plots/model_garch_dark.svg)

### Fat-Tailed Innovation Densities

Major exchange-rate returns routinely exhibit excess kurtosis even after accounting for GARCH clustering—the daily JPY/USD series in `:frb_daily` displays sharp carry-trade unwinds and intervention episodes. Fitting [`estimate_garch`](@ref) with `dist=:student_t` on `r_jpy` estimates the degrees-of-freedom parameter ``\nu`` jointly with ``(\mu, \omega, \alpha, \beta)``:

```@example std_garch
g11_t = estimate_garch(r_jpy, 1, 1; dist=:student_t, dates=r_dts)
report(g11_t)
```

![Conditional variance forecast fan with history](../assets/plots/forecast_volatility.svg)
![Conditional variance forecast fan with history (dark)](../assets/plots/forecast_volatility_dark.svg)

### Specification Diagnostics

After estimating `g11`, Engle-Ng sign-bias testing ([`test_sign_bias`](@ref)) [engle_ng1993](@cite) checks whether negative and positive shocks exert asymmetric volatility effects missed by symmetric GARCH, while Nyblom-Hansen score testing ([`test_nyblom`](@ref)) [nyblom1989](@cite), [hansen1992_instability](@cite) evaluates parameter stability over the sample:

```@example std_garch
sb_res = test_sign_bias(g11)
report(sb_res)
```

```@example std_garch
ny_res = test_nyblom(g11)
report(ny_res)
```

Non-rejection in `test_sign_bias` supports symmetric variance reactions to currency appreciations and depreciations, whereas a rejection motivates the leverage specifications in [Asymmetric GARCH Models](@ref asymmetric_garch). Significant Nyblom statistics signal parameter drift across volatility regimes such as the 2020 pandemic shock and the 2022 tightening cycle.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:mle` | Estimation method for `estimate_arch` and `estimate_garch` (must be `:mle`) |
| `dist` | `Symbol` | `:normal` | Standardized innovation density in `estimate_garch`: `:normal`, `:student_t`, or `:ged` |
| `max_iter` | `Int` | `500` (`estimate_arch`), `1000` (`estimate_garch`) | Maximum L-BFGS optimizer iterations |
| `cov_type` | `Symbol` | `:robust` | Standard-error covariance in `stderror(::GARCHModel)`: `:robust` (Bollerslev-Wooldridge QML sandwich) or `:hessian` |
| `conf_level` | `Real` | `DEFAULT_CI_MACRO` (`0.68`) | Coverage probability in `(0, 1)` for `forecast` quantiles and `confint` |
| `n_sim` | `Int` | `10000` | Monte Carlo simulation paths for multi-step variance forecast bands |
| `range` | `Tuple{Real,Real}` | `(-3.0, 3.0)` | Shock range in standard-deviation units for `news_impact_curve` |
| `n_points` | `Int` | `200` | Evaluation grid size for `news_impact_curve` |
| `dates` | `Union{Nothing,AbstractVector}` | `nothing` | Optional calendar date labels matching `length(y)` (populated automatically for `TimeSeriesData`) |
| `rng` / `seed` | `AbstractRNG` / `Union{Integer,Nothing}` | `Random.default_rng()` / `nothing` | Reproducible RNG controls for simulation-based `forecast` |

## Stored Results

Both model structs subtype [`AbstractVolatilityModel`](@ref) and support the full `StatsAPI` interface, volatility accessors (`arch_order`, `garch_order`, `persistence`, `halflife`, `unconditional_variance`), [`forecast`](@ref), [`report`](@ref), and `Tables.jl` extraction.

| Type | Fields | Accessors |
|---|---|---|
| [`ARCHModel`](@ref)`{T}` | `y`, `q`, `mu`, `omega`, `alpha`, `conditional_variance`, `standardized_residuals`, `residuals`, `fitted`, `loglik`, `aic`, `bic`, `method`, `converged`, `iterations` | `StatsAPI`, `arch_order`, `persistence`, `halflife`, `unconditional_variance`, `forecast`, `report`, `plot_result` |
| [`GARCHModel`](@ref)`{T}` | `y`, `p`, `q`, `mu`, `omega`, `alpha`, `beta`, `conditional_variance`, `standardized_residuals`, `residuals`, `fitted`, `loglik`, `aic`, `bic`, `method`, `converged`, `iterations`, `param_vcov`, `dist`, `shape` | `StatsAPI` (`stderror(; cov_type)`), `arch_order`, `garch_order`, `persistence`, `halflife`, `unconditional_variance`, `news_impact_curve`, `test_sign_bias`, `test_nyblom`, `forecast`, `report`, `plot_result` |
| [`VolatilityForecast`](@ref)`{T}` | `forecast::Vector{T}`, `ci_lower::Vector{T}`, `ci_upper::Vector{T}`, `se::Vector{T}`, `horizon::Int`, `conf_level::T`, `model_type::Symbol` | `point_forecast`, `report`, `plot_result` |
| [`SignBiasTestResult`](@ref)`{T}` | `sign_bias`, `sign_bias_t`, `sign_bias_p`, `neg_size_t`, `neg_size_p`, `pos_size_t`, `pos_size_p`, `joint_statistic`, `joint_pvalue`, `dof` | `StatsAPI.pvalue`, `StatsAPI.dof`, `report` |
| [`NyblomTestResult`](@ref)`{T}` | `individual`, `joint`, `k`, `cv_individual`, `cv_joint`, `param_names` | `report` |

## Methodology

### Two-Stage Quasi-Maximum Likelihood

[`estimate_arch`](@ref) and [`estimate_garch`](@ref) enforce variance positivity and stationarity strictly via smooth unconstrained reparameterizations (log transforms for ``\omega, \alpha, \beta``, plus ``\nu = 2 + e^x`` for Student-``t`` and ``\nu = e^x`` for GED). Estimation runs a Nelder-Mead global warm-start followed by L-BFGS refinement to locate the maximum likelihood estimate reliably.

### Bollerslev-Wooldridge Sandwich Inference

Even when true conditional innovations are non-Gaussian, Gaussian QML remains consistent provided the conditional variance equation is correctly specified. [`estimate_garch`](@ref) caches the Bollerslev-Wooldridge sandwich covariance ``\hat{V}_{\text{QMLE}} = \hat{H}^{-1}(\hat{S}'\hat{S})\hat{H}^{-1}`` computed from the observed negative log-likelihood Hessian ``\hat{H}`` and the ``T \times k`` per-observation `ForwardDiff` score matrix ``\hat{S}``, mapping standard errors back to natural parameter coordinates via the delta method (`cov_type=:robust`; pass `cov_type=:hessian` for inverse-Hessian errors).

### Error Diagnostics

- `ArgumentError`: thrown if `q < 1`, `p < 0`, `length(y) < 20`, `method != :mle`, `dist ∉ (:normal, :student_t, :ged)`, `cov_type ∉ (:robust, :hessian)`, or `h < 1`.
- `DataValidationError`: thrown if `y` contains `NaN` or `Inf` values.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Asymmetric GARCH Models](@ref asymmetric_garch), [Long-Memory Volatility Models](@ref long_memory_garch), [GARCH-MIDAS Models](@ref garch_midas), [Stochastic Volatility Models](@ref stochastic_volatility), [Conditional Correlation GARCH](@ref dcc_garch), [Macroeconomic Benchmark Datasets](@ref macroeconomic_datasets), [Univariate Time Series API](@ref api_timeseries).
