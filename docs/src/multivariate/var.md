# [Reduced-Form Vector Autoregression](@id var)

Reduced-form vector autoregressions model the joint linear dynamics of an ``n``-dimensional macroeconomic system as a function of its own lags and serially uncorrelated innovations [sims1980, lutkepohl2005](@cite). This entry documents common-sample information-criterion lag selection (`select_lag_order`), equation-by-equation ordinary least squares estimation (`estimate_var`), and multi-step unconditional forecasting with Kilian bootstrap-B or analytic error bands (`forecast`).

## Syntax

```julia
p_opt = select_lag_order(Y, max_p; criterion=:bic)

model = estimate_var(Y, p; check_stability=true, varnames=nothing, dates=nothing)
model = estimate_var(d::TimeSeriesData, p; check_stability=true)

fc    = forecast(model, h; ci_method=:bootstrap, n_boot=500, conf_level=0.68,
                 stationary_only=false, rng=Random.default_rng(), seed=nothing)
```

## Quick Start

```@setup var_page
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(20260401)
qd = load_example(:fred_qd)
us_qd = dropna(apply_tcode(qd[:, ["GDPC1", "CPIAUCSL", "FEDFUNDS"]]))
Y_qd = to_matrix(us_qd)

mp = load_example(:mp_shocks)
us_mp = dropna(mp[:, ["ygap", "infl", "ffr"]])
```

Select the lag order on stationary quarterly US real GDP growth, inflation acceleration, and federal funds rate changes from FRED-QD [mccracken_ng2020](@cite), fit the reduced-form VAR, and display its estimation table:

```@example var_page
p_bic = select_lag_order(Y_qd, 4; criterion=:bic)
var_fit = estimate_var(us_qd, p_bic)
report(var_fit)
```

## Model Specification

A ``p``-lag reduced-form vector autoregression relates the ``n \times 1`` vector of endogenous observables ``y_t`` to an intercept and ``p`` autoregressive lags [lutkepohl2005, kilian_lutkepohl2017](@cite):

```math
y_t = c + \sum_{\ell=1}^{p} A_\ell y_{t-\ell} + u_t, \qquad \mathbb{E}[u_t] = 0, \qquad \mathbb{E}[u_t u_t'] = \Sigma_u, \qquad \mathbb{E}[u_t u_s'] = 0 \;\; (t \neq s)
```

where:
- ``y_t \in \mathbb{R}^n`` is the vector of stationary endogenous variables observed at period ``t = 1, \ldots, T``,
- ``c \in \mathbb{R}^n`` is the vector of equation intercepts and ``A_1, \ldots, A_p \in \mathbb{R}^{n \times n}`` are autoregressive lag coefficient matrices,
- ``u_t \in \mathbb{R}^n`` is the reduced-form innovation vector with symmetric positive-definite covariance matrix ``\Sigma_u``.

Stacking the ``T_{\mathrm{eff}} = T - p`` effective observations row-by-row yields the multivariate regression form ``Y_{\mathrm{eff}} = X B + U``, whose equation-by-equation ordinary least squares estimator coincides with Gaussian maximum likelihood:

```math
\hat{B} = (X' X)^{-1} X' Y_{\mathrm{eff}}, \qquad \hat{\Sigma}_u = \frac{1}{T_{\mathrm{eff}}} \hat{U}' \hat{U}, \qquad \widehat{\operatorname{Var}}\!\left(\operatorname{vec}(\hat{B})\right) = \hat{\Sigma}_{\mathrm{dof}} \otimes (X' X)^{-1}
```

where:
- ``X \in \mathbb{R}^{T_{\mathrm{eff}} \times k}`` stacks a leading column of ones and the lagged blocks ``[Y_{t-1}, \ldots, Y_{t-p}]`` with ``k = 1 + n p`` regressors per equation,
- ``\hat{B} \in \mathbb{R}^{k \times n}`` collects the intercept in row ``1`` and the transposed lag matrices ``A_\ell'`` in subsequent ``n``-row blocks,
- ``\hat{\Sigma}_u`` is the maximum-likelihood covariance used for information criteria and Gaussian log-likelihood, whereas ``\hat{\Sigma}_{\mathrm{dof}} = \hat{U}'\hat{U} / (T_{\mathrm{eff}} - k)`` provides finite-sample degree-of-freedom adjustment inside `vcov` and `stderror`.

Dynamic stability requires all eigenvalues of the ``np \times np`` companion matrix ``F`` to lie strictly inside the unit circle (``\max_j |\lambda_j(F)| < 1``). When `check_stability=true`, `estimate_var` inspects the companion spectrum automatically after fitting.

## Empirical Usage

### Lag Order Selection

Information criteria balance in-sample fit against the full system parameter count ``k_{\mathrm{sys}} = n(1 + np)`` over the common effective sample ``t = p_{\max} + 1, \ldots, T`` so all candidate lag lengths are evaluated on identical observations [lutkepohl2005](@cite). Comparing `p_bic` against an Akaike specification on the US monetary block from [mckay_wolf2023](@citet) illustrates how richer lag dynamics affect residual covariance and information criteria:

```@example var_page
p_mp = select_lag_order(to_matrix(us_mp), 4; criterion=:aic)
var_mp = estimate_var(us_mp, p_mp)
report(var_mp)
```

The monetary block (`ygap`, `infl`, `ffr`) spans 1969Q1–2015Q3 in intuitive percentage units, making autoregressive persistence and cross-variable predictability directly interpretable across equations.

### Bootstrap Unconditional Forecasting

Iterating the estimated recursion ``\hat{y}_{T+h \mid T} = \hat{c} + \sum_{\ell=1}^{p} \hat{A}_\ell \hat{y}_{T+h-\ell \mid T}`` yields multi-step point forecasts. With `ci_method=:bootstrap` (default), `forecast` implements the bootstrap-B procedure of [kilian1998](@citet), resampling reduced-form residuals to generate pseudo-samples, re-estimating ``\hat{B}^*`` on each replication, and simulating future paths from the actual terminal state with fresh resampled innovations so intervals reflect both parameter estimation uncertainty and future shock uncertainty:

```@example var_page
fc_boot = forecast(var_mp, 8; ci_method=:bootstrap, n_boot=200,
                   conf_level=0.68, rng=rng)
report(fc_boot)
```

![VAR multi-step unconditional forecast with confidence bands](../assets/plots/forecast_var.svg)
![VAR multi-step unconditional forecast with confidence bands (dark)](../assets/plots/forecast_var_dark.svg)

Point forecasts in `fc_boot` coincide with `predict(var_mp, 8)`, while the 68 percent bootstrap-B intervals widen smoothly with horizon as future innovations and coefficient sampling variation compound.

### Analytic Forecast Uncertainty

When rapid evaluation is needed or coefficient uncertainty is treated as secondary, setting `ci_method=:analytic` constructs symmetric Gaussian intervals directly from the closed-form moving-average forecast-error covariance ``\Omega_h = \sum_{s=0}^{h-1} \Phi_s \hat{\Sigma}_u \Phi_s'``:

```@example var_page
fc_analytic = forecast(var_mp, 8; ci_method=:analytic, conf_level=0.68)
report(fc_analytic)
```

Analytic intervals are slightly narrower than bootstrap-B intervals at medium and long horizons because they condition on known autoregressive matrices ``\hat{A}_\ell`` rather than propagating estimation variance in ``\hat{B}``.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `criterion` | `Symbol` | `:bic` | Information criterion in `select_lag_order` (`:aic`, `:bic`, or `:hqic`). |
| `check_stability` | `Bool` | `true` | Emit a stability warning in `estimate_var` when the companion maximum eigenvalue modulus is ``\ge 1``. |
| `varnames` | `Union{Vector{String},Nothing}` | `nothing` | Optional length-`n` variable labels (`nothing` defaults to `["y1", ..., "yn"]`; inherited from `TimeSeriesData`). |
| `dates` | `Union{Nothing,Vector{String}}` | `nothing` | Optional length-`T` date labels attached to the fitted `VARModel` (inherited from `TimeSeriesData`). |
| `ci_method` | `Symbol` | `:bootstrap` | Forecast interval estimator in `forecast` (`:bootstrap` Kilian bootstrap-B, `:analytic` asymptotic MSE, or `:none`). |
| `n_boot` | `Int` | `500` | Number of bootstrap replications when `ci_method=:bootstrap`. |
| `conf_level` | `Real` | `0.68` | Nominal forecast interval coverage probability (`DEFAULT_CI_MACRO`). |
| `stationary_only` | `Bool` | `false` | Reject explosive bootstrap re-estimates with companion spectral radius ``\ge 1`` inside `forecast`. |
| `rng` | `AbstractRNG` | `Random.default_rng()` | Random number generator for reproducible bootstrap draws. |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional integer seed overriding `rng` via deterministic `Xoshiro` initialization. |

## Stored Results

| Result Type | Key Fields | Accessors and Verbs |
|---|---|---|
| `VARModel{T}` | `Y`, `p`, `B`, `U`, `Sigma`, `aic`, `bic`, `hqic`, `varnames`, `dates` | `coef`, `residuals`, `vcov`, `stderror`, `confint`, `predict`, `r2`, `loglikelihood`, `aic`, `bic`, `nobs`, `dof`, `dof_residual`, `nvars`, `nlags`, `ncoefs`, `effective_nobs`, `is_stationary`, `companion_matrix`, `forecast`, `conditional_forecast`, `irf`, `fevd`, `historical_decomposition`, `report` |
| `VARForecast{T}` | `forecast`, `ci_lower`, `ci_upper`, `horizon`, `ci_method`, `conf_level`, `varnames`, `dates` | `point_forecast`, `lower_bound`, `upper_bound`, `forecast_horizon`, `point_estimate`, `has_uncertainty`, `uncertainty_bounds`, `report`, `plot_result` |

## Methodology

### Information Criterion Scoring

Equation-by-equation OLS solves the normal equations ``(X' X) \hat{B} = X' Y_{\mathrm{eff}}`` using the stabilized matrix inverse `robust_inv`. Information criteria follow [lutkepohl2005](@citet) using the Gaussian ML determinant ``\log |\hat{\Sigma}_u|`` and system parameter count ``k_{\mathrm{sys}} = n(1 + np)``:

```math
\mathrm{AIC}(p) = \log |\hat{\Sigma}_u| + \frac{2 k_{\mathrm{sys}}}{T_{\mathrm{eff}}}, \qquad \mathrm{BIC}(p) = \log |\hat{\Sigma}_u| + \frac{k_{\mathrm{sys}} \log T_{\mathrm{eff}}}{T_{\mathrm{eff}}}, \qquad \mathrm{HQIC}(p) = \log |\hat{\Sigma}_u| + \frac{2 k_{\mathrm{sys}} \log \log T_{\mathrm{eff}}}{T_{\mathrm{eff}}}
```

where:
- ``\hat{\Sigma}_u = T_{\mathrm{eff}}^{-1} \hat{U}' \hat{U}`` is evaluated on the common sample ``t = p_{\max} + 1, \ldots, T`` inside `select_lag_order`,
- ``k_{\mathrm{sys}} = n(1 + np)`` counts every intercept and lag coefficient across all ``n`` equations so lag selection does not under-penalize larger systems.

### Error Diagnostics

- Non-finite observations (`NaN`, `Inf`) in `Y`, non-positive lag order `p < 1`, or insufficient sample length `T <= p + n * p + 1` throw `ArgumentError` before matrix inversion.
- Length mismatches in `varnames` or `dates` throw `ArgumentError`; mismatched dimensions inside manual `VARModel` construction throw `DimensionMismatch`.
- Unknown `criterion` or `ci_method` tokens, non-positive forecast horizons `h < 1`, or `conf_level` outside ``(0, 1)`` throw `ArgumentError`.
- Non-stationary OLS estimates with companion spectral radius ``\ge 1`` emit a diagnostic warning when `check_stability=true`, recommending stationarity transformations or a cointegrated VECM.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Bayesian Vector Autoregression](@ref bvar), [Conditional VAR Forecasting](@ref conditional_forecasting), [Vector Error Correction Models](@ref vecm), [Zero-Restriction SVAR](@ref svar_zero_restrictions), [Impulse Response Analysis](@ref impulse_responses), [Multivariate Time Series API](@ref api_multivariate).
