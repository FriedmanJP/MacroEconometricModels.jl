# [Linear Local Projections](@id lp_standard)

Linear Local Projections estimate impulse response functions directly at each forecast horizon ``h = 0, 1, \dots, H`` by regressing future outcomes ``y_{t+h}`` on the contemporaneous impulse and lagged controls, avoiding the dynamic misspecification bias of iterated VAR recursion [jorda2005](@cite). In `MacroEconometricModels.jl`, [`estimate_lp`](@ref) pairs horizon-aware Newey–West HAC and lag-augmented White inference with unified [`irf`](@ref), [`cumulative_irf`](@ref), and [`forecast`](@ref) verbs.

## Syntax

```julia
# Estimate horizon-by-horizon linear local projections
lp = estimate_lp(Y, shock_var, horizon;
                 lags=4, response_vars=collect(1:size(Y, 2)),
                 cov_type=:newey_west, bandwidth=0, conf_level=0.68,
                 varnames=["y$i" for i in 1:size(Y, 2)])

# Extract analytical or fixed-design bootstrap impulse responses
ir   = irf(lp; conf_level=0.68, ci_method=:analytical, bootstrap=:wild,
           block_length=0, wild_dist=:rademacher, dof_adjust=true, n_boot=500,
           rng=Random.default_rng(), seed=nothing)
ir_c = cumulative_irf(ir)

# Direct multi-step conditional forecast along a shock path
fc   = forecast(lp, shock_path; ci_method=:analytical, conf_level=0.68,
                n_boot=500, rng=Random.default_rng(), seed=nothing)

# Multi-shock and Cholesky convenience wrappers
lps  = estimate_lp_multi(Y, shock_vars, horizon; lags=4, cov_type=:newey_west)
lp_c = estimate_lp_cholesky(Y, horizon; lags=4, cov_type=:newey_west)
```

## Quick Start

Estimate linear local projections of the quarterly US output gap, inflation, federal funds rate, and commodity prices onto a federal funds rate innovation (`shock_var = 3`) over 12 quarters using horizon-aware Newey–West HAC standard errors, and extract the impulse response table with 68% analytical confidence bands:

```@example lp_std
using MacroEconometricModels

mp = load_example(:mp_shocks)
Y_us = mp.data[37:192, 1:4]
var_names = ["ygap", "infl", "ffr", "lpcom"]

lp_nw = estimate_lp(Y_us, 3, 12; lags=4, cov_type=:newey_west, varnames=var_names)
report(lp_nw)

ir_nw = irf(lp_nw)
fig_irf_lp = plot_result(ir_nw)
report(ir_nw)
```

## Model Specification

For each horizon ``h = 0, 1, \dots, H``, the linear local projection fits a direct multivariate OLS regression of ``y_{t+h}`` on the date-``t`` impulse ``x_t`` and ``p`` predetermined lags of the system vector [jorda2005](@cite):

```math
y_{t+h} = \alpha_h + \beta_h \, x_t + \sum_{\ell=1}^{p} \Gamma_{h,\ell} \, y_{t-\ell} + u_{t+h}, \qquad t = p + 1, \dots, T - h
```

where:
- ``y_{t+h} \in \mathbb{R}^{n_{\text{resp}}}`` collects the selected response variables ``h`` periods ahead,
- ``x_t = y_{t,\text{shock}}`` is the impulse variable at horizon origin ``t``,
- ``\alpha_h \in \mathbb{R}^{n_{\text{resp}}}`` and ``\Gamma_{h,\ell} \in \mathbb{R}^{n_{\text{resp}} \times n}`` are horizon-specific intercepts and lag-control coefficient matrices,
- ``\beta_h \in \mathbb{R}^{n_{\text{resp}}}`` is the ``h``-step impulse response vector stored in row 2 of `B[h + 1]`,
- ``u_{t+h}`` is a composite forecast error exhibiting ``\mathrm{MA}(h - 1)`` serial correlation across overlapping horizons.

Because overlapping forecast errors induce serial correlation of order ``h - 1``, valid inference requires either HAC variance estimation [newey_west1987](@cite) with truncation lag at least ``h + 1`` or lag-augmented heteroskedasticity-robust inference [montiel_olea_plagborg_moller2019](@cite) using Eicker–Huber–White standard errors [white1980](@cite).

## Empirical Usage

### Newey–West HAC Inference

Under `cov_type=:newey_west` with automatic bandwidth (`bandwidth=0`), `estimate_lp` sets the Bartlett lag truncation to ``m_h = \max(\hat{m}_{\text{Andrews}}, h + 1)`` [andrews1991](@cite), ensuring that overlapping forecast errors never understate long-horizon standard errors.

![Local projection impulse responses with HAC confidence intervals](../assets/plots/irf_lp.svg)
![Local projection impulse responses with HAC confidence intervals (dark)](../assets/plots/irf_lp_dark.svg)

### Lag-Augmented White Inference

Following [montiel_olea_plagborg_moller2019](@citet), including extra lags of the system controls in the local projection renders the score sequence asymptotically serially uncorrelated even under persistent or near-unit-root dynamics, allowing standard heteroskedasticity-robust inference (`cov_type=:white`) without tuning a HAC bandwidth.

```@example lp_std
lp_la = estimate_lp(Y_us, 3, 12; lags=5, cov_type=:white, varnames=var_names)
ir_la = irf(lp_la)
report(ir_la)
```

Comparing `ir_la` against `ir_nw` confirms closely aligned point estimates across horizons while avoiding finite-sample HAC bandwidth sensitivity at long lags.

### Fixed-Design Bootstrap Inference

Passing `ci_method=:bootstrap` to [`irf`](@ref) constructs fixed-design residual bootstrap bands (`:wild`, `:block`, or `:iid`) holding the projection design fixed across resamples:

```@example lp_std
ir_bt = irf(lp_nw; ci_method=:bootstrap, bootstrap=:wild,
            wild_dist=:rademacher, n_boot=50, seed=101)
report(ir_bt)
```

### Cumulative Impulse Responses

Calling [`cumulative_irf`](@ref) accumulates period-by-period local projection impulse responses into cumulative level paths:

```@example lp_std
ir_cum = cumulative_irf(ir_nw)
report(ir_cum)
```

### Direct Multi-Step Conditional Forecasting

Calling [`forecast`](@ref) on a fitted `LPModel` projects response paths conditional on a user-specified future impulse trajectory `shock_path` directly from each horizon's regression coefficients `B[h + 1]` without iterating a VAR forward:

```@example lp_std
fc_lp = forecast(lp_nw, [1.0; zeros(11)]; ci_method=:analytical, conf_level=0.68)
fig_fc_lp = plot_result(fc_lp)
report(fc_lp)
```

![Direct multi-step local projection forecast conditional on a shock path](../assets/plots/forecast_lp.svg)
![Direct multi-step local projection forecast conditional on a shock path (dark)](../assets/plots/forecast_lp_dark.svg)

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `lags` | `Int` | `4` | Number of lagged system control blocks ``y_{t-1}, \dots, y_{t-\text{lags}}``. |
| `response_vars` | `Vector{Int}` | `collect(1:size(Y, 2))` | Column indices of response variables to project. |
| `cov_type` | `Symbol` | `:newey_west` | Covariance estimator: `:newey_west` (horizon-aware HAC), `:white` (lag-augmented HC0), or `:driscoll_kraay`. |
| `bandwidth` | `Int` | `0` | Fixed HAC lag truncation (`0` selects `max(optimal_bandwidth_andrews, h + 1)`). |
| `conf_level` | `Real` | `0.68` | Nominal confidence level for analytical and bootstrap bands (`DEFAULT_CI_MACRO`). |
| `varnames` | `Vector{String}` | `["y$i" for i in 1:size(Y, 2)]` | Variable labels attached to tables and plots. |
| `ci_method` | `Symbol` | `:analytical` | Uncertainty band method in `irf` and `forecast` (`:analytical`, `:bootstrap`, or `:none`). |
| `bootstrap` | `Symbol` | `:wild` | Fixed-design bootstrap resampling scheme in `irf(::LPModel)` (`:wild`, `:block`, or `:iid`). |
| `block_length` | `Int` | `0` | Moving-block length when `bootstrap === :block` (`0` selects automatic block length). |
| `wild_dist` | `Symbol` | `:rademacher` | Wild multiplier distribution (`:rademacher` or `:mammen`). |
| `dof_adjust` | `Bool` | `true` | Center horizon residuals and apply Stine (1987) `sqrt(T_h / (T_h - k_h))` degrees-of-freedom rescaling before resampling in `irf(::LPModel)`. |
| `n_boot` | `Int` | `500` | Number of bootstrap replications for LP IRFs and forecasts. |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Deterministic integer seed for bootstrap reproducibility. |

## Stored Results

| Result Type | Key Fields | Accessors and Post-Estimation Verbs |
|---|---|---|
| `LPModel{T}` | `Y`, `shock_var`, `response_vars`, `horizon`, `lags`, `B`, `residuals`, `vcov`, `T_eff`, `cov_estimator`, `varnames` | `report`, `irf`, `forecast`, `coef`, `residuals`, `vcov`, `predict`, `nobs`, `dof`, `islinear` |
| `LPImpulseResponse{T}` | `values` (`(H+1)×n_resp`), `ci_lower`, `ci_upper`, `se`, `horizon`, `response_vars`, `shock_var`, `cov_type`, `conf_level` | `report`, `plot_result`, `cumulative_irf`, `point_estimate`, `has_uncertainty`, `uncertainty_bounds`, `long_table`, `save_model` |
| `LPForecast{T}` | `forecast` (`H×n_resp`), `ci_lower`, `ci_upper`, `se`, `horizon`, `response_vars`, `shock_var`, `shock_path`, `conf_level`, `ci_method`, `varnames` | `report`, `plot_result`, `point_forecast`, `lower_bound`, `upper_bound`, `forecast_horizon`, `save_model` |

## Methodology

Because the regressor design matrix ``X_h`` at horizon ``h`` drops only its final observation relative to ``X_{h-1}``, `estimate_lp` updates the Gram matrix ``X_h' X_h`` in place via rank-1 downdating ``X_h' X_h = X_{h-1}' X_{h-1} - x_{\text{last}} x_{\text{last}}'``. Block-robust sandwich covariances ``(X_h' X_h)^{-1} \hat{\Omega}_h (X_h' X_h)^{-1}`` are computed jointly across all response equations at each horizon [plagborg_moller_wolf2021](@cite).

Under `ci_method=:bootstrap`, fixed-design resampling holds the regressor matrix ``X_h`` fixed and draws horizon-specific wild or moving-block residual replicates, avoiding the parametric VAR simulation step required by iterated VAR bootstraps.

### Error Diagnostics

- `SpecificationError`: thrown when the effective sample size is insufficient for the requested lag order and horizon (`T_obs <= lags + horizon + 1`).
- `ArgumentError`: thrown when `shock_var` or `response_vars` fall outside `1:size(Y, 2)`, `horizon < 0`, `lags < 0`, or `cov_type` is unrecognized.
- `DimensionMismatch`: thrown when `varnames` length does not match `size(Y, 2)` or `length(shock_path)` does not equal `lp.horizon`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Instrumental Variable Local Projections](@ref lp_iv), [State-Dependent Local Projections](@ref lp_state_dependent), [Smooth Local Projections](@ref lp_smooth), [Propensity-Score Local Projections](@ref lp_propensity), [Structural Local Projections](@ref lp_structural), [Impulse Response Analysis](@ref impulse_responses), [Multivariate Time Series API](@ref api_multivariate).
