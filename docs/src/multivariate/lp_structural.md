# [Structural Local Projections](@id lp_structural)

Structural Local Projections combine structural shock identification from an auxiliary VAR with horizon-by-horizon local projections to estimate full multi-shock impulse response systems, variance decompositions, historical decompositions, and conditional scenario forecasts without imposing VAR dynamics at long horizons [plagborg_moller_wolf2021](@cite). In `MacroEconometricModels.jl`, [`estimate_structural_lp`](@ref) bridges all SVAR identification schemes into unified [`irf`](@ref), [`fevd`](@ref) ([gorodnichenko_lee2020](@cite)), [`historical_decomposition`](@ref), and [`forecast`](@ref) verbs.

## Syntax

```julia
# Estimate multi-shock structural local projections
slp = estimate_structural_lp(Y, horizon;
                             method=:cholesky, lags=4, var_lags=nothing,
                             cov_type=:newey_west, conf_level=0.68,
                             ci_method=:analytical, n_boot=200,
                             check_func=nothing, narrative_check=nothing,
                             max_draws=1000, varnames=["y$i" for i in 1:size(Y, 2)],
                             shock_names=nothing, seed=nothing,
                             rng=Random.default_rng())

# Unified structural innovation accounting and direct scenario forecasting
ir_s  = irf(slp, horizon)
fv_lp = fevd(slp, horizon; method=:r2, bias_correct=true, n_boot=500,
             conf_level=0.68, var_lags=nothing, seed=nothing)
hd_lp = historical_decomposition(slp, T_hd=effective_nobs(slp.var_model);
                                 shock_names=nothing)
fc_s  = forecast(slp, shock_idx, shock_path;
                 ci_method=:analytical, conf_level=0.68, n_boot=500, seed=nothing)
```

## Quick Start

```@setup lp_struct
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(202626)

mp = load_example(:mp_shocks)
Y_us = mp.data[37:192, 1:3]
var_names = ["ygap", "infl", "ffr"]
```

Estimate a Cholesky-identified three-variable Structural Local Projection on the quarterly US monetary sample (1969Q1–2007Q4):

```@example lp_struct
slp = estimate_structural_lp(Y_us, 8;
                             method=:cholesky, lags=2,
                             varnames=var_names,
                             shock_names=["demand", "supply", "monetary"])
report(slp)
```

Compute the Gorodnichenko–Lee ``R^2``-based local projection forecast error variance decomposition with VAR-bootstrap finite-sample bias correction:

```@example lp_struct
fv_lp = fevd(slp, 8; method=:r2, bias_correct=true, n_boot=30, seed=303)
report(fv_lp)
```

## Model Specification

Following [plagborg_moller_wolf2021](@citet), let an auxiliary reduced-form VAR(``p_{\text{var}}``) produce reduced-form residuals ``\hat{u}_t`` with covariance ``\hat{\Sigma} = L L'`` and an identified orthogonal rotation ``Q`` (from recursive Cholesky, long-run zero, sign, narrative, or statistical identification [sims1980](@cite)). The recovered structural shock series ``\hat{\varepsilon}_t = Q' L^{-1} \hat{u}_t`` is then projected directly onto future observables ``y_{t+h}`` for each shock ``j = 1, \dots, n`` and horizon ``h = 0, \dots, H``:

```math
\hat{\varepsilon}_t = Q' L^{-1} \hat{u}_t, \qquad
y_{t+h} = \alpha_{h,j} + \beta_{h,j} \, \hat{\varepsilon}_{j,t} + \sum_{\ell=1}^{p} \Gamma_{h,j,\ell} \, y_{t-\ell} + e_{t+h,j}
```

where:
- ``\hat{\varepsilon}_{j,t}`` is the identified unit-variance structural innovation to shock ``j`` at date ``t``,
- ``\beta_{h,j} \in \mathbb{R}^n`` collects the ``h``-step structural local projection impulse responses across all ``n`` variables to shock ``j``, assembled into `slp.irf.values[h + 1, :, j]`,
- ``e_{t+h,j}`` is the horizon-``h`` projection residual whose overlapping serial correlation is handled by horizon-aware Newey–West HAC standard errors [newey_west1987](@cite).

For variance decomposition at horizon ``h``, [gorodnichenko_lee2020](@citet) regress the ``h``-step local-projection forecast error ``\hat{f}_{t+h \mid t-1}`` on future and contemporaneous realizations of structural shock ``j``:

```math
\hat{f}_{i,t+h \mid t-1} = c + \sum_{s=0}^{h} \psi_{i,j,s} \, \hat{\varepsilon}_{j,t+h-s} + \nu_{i,t+h}, \qquad
\widehat{\mathrm{FEVD}}_{ij}^{R^2}(h) = R^2_{i,j,h}
```

where:
- ``\hat{f}_{i,t+h \mid t-1}`` is the residual from regressing ``y_{i,t+h}`` on lags ``y_{t-1}, \dots, y_{t-p}``,
- ``R^2_{i,j,h}`` measures the share of horizon-``h`` forecast-error variance of variable ``i`` explained by shock ``j`` over horizons ``0`` through ``h``.

## Empirical Usage

### Multi-Shock Structural Impulse Responses

`estimate_structural_lp` packages the complete ``(H + 1) \times n \times n`` system of direct impulse responses alongside horizon-aware HAC standard errors into a [`StructuralLP`](@ref), sharing the exact axis convention `(horizon, variable, shock)` used by VAR [`ImpulseResponse`](@ref) objects.

![Structural local projection impulse responses across all identified shocks](../assets/plots/irf_structural_lp.svg)
![Structural local projection impulse responses across all identified shocks (dark)](../assets/plots/irf_structural_lp_dark.svg)

### Bias-Corrected LP-FEVD Estimators

In finite samples, the unrestricted ``R^2`` regression over ``h + 1`` shock leads suffers upward bias as ``h`` grows. Setting `bias_correct=true` in `fevd(slp, horizon; method=:r2)` simulates bootstrap data from an auxiliary VAR to estimate and subtract finite-sample bias while reporting bootstrap standard errors and confidence bands [gorodnichenko_lee2020](@cite). Two alternative estimators are also available: `method=:lp_a` ratios cumulative squared LP IRFs against total forecast-error variance, while `method=:lp_b` normalizes by explained plus residual variance.

```@example lp_struct
fv_lpb = fevd(slp, 8; method=:lp_b, bias_correct=false, n_boot=30, seed=304)
report(fv_lpb)
```

![Local projection forecast error variance decomposition with bootstrap bias correction](../assets/plots/fevd_lp.svg)
![Local projection forecast error variance decomposition with bootstrap bias correction (dark)](../assets/plots/fevd_lp_dark.svg)

### Historical Shock Decomposition

Calling [`historical_decomposition`](@ref) on a `StructuralLP` convolves the estimated LP impulse responses with the recovered structural shocks ``\hat{\varepsilon}_t``:

```@example lp_struct
hd_lp = historical_decomposition(slp, 40)
@assert verify_decomposition(hd_lp)
report(hd_lp)
```

### Direct Conditional Scenario Forecasting

Calling [`forecast`](@ref) projects conditional paths for a specified shock index and trajectory `shock_path` directly from the structural LP coefficients:

```@example lp_struct
fc_mon = forecast(slp, 3, [1.0; zeros(7)]; ci_method=:analytical, conf_level=0.68)
report(fc_mon)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:cholesky` | Structural identification rule in `estimate_structural_lp`; variance share estimator (`:r2`, `:lp_a`, `:lp_b`) in `fevd(::StructuralLP)`. |
| `lags` | `Int` | `4` | Number of lagged control blocks in each horizon-wise local projection. |
| `var_lags` | `Union{Nothing,Int}` | `nothing` | Lag order of the auxiliary shock-extraction VAR (`nothing` matches `lags`) or FEVD bias bootstrap (`nothing` selects by HQIC). |
| `cov_type` | `Symbol` | `:newey_west` | Robust covariance estimator for structural LP standard errors (`:newey_west`, `:white`, `:driscoll_kraay`). |
| `conf_level` | `Real` | `0.68` | Nominal confidence level for IRF, FEVD, and forecast bands (`DEFAULT_CI_MACRO`). |
| `ci_method` | `Symbol` | `:analytical` | Uncertainty band construction in `estimate_structural_lp` and `forecast` (`:analytical`, `:bootstrap`, `:none`). |
| `n_boot` | `Int` | `200` | Bootstrap replications in `estimate_structural_lp` (`500` in `fevd` and `forecast`). |
| `bias_correct` | `Bool` | `true` | Apply parametric VAR-bootstrap bias correction inside `fevd(::StructuralLP)`. |
| `max_draws` | `Int` | `1000` | Maximum orthogonal rotation draws when `method` is set-identified (`:sign`, `:narrative`). |
| `varnames` | `Vector{String}` | `["y$i" for i in 1:size(Y, 2)]` | Variable labels attached to tables and plots. |
| `shock_names` | `Union{Nothing,Vector{String}}` | `nothing` | Custom labels for the identified structural shocks. |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Deterministic integer seed recorded in `ReproManifest`. |

## Stored Results

| Result Type | Key Fields | Accessors and Post-Estimation Verbs |
|---|---|---|
| `StructuralLP{T}` | `irf`, `structural_shocks`, `var_model`, `Q`, `method`, `lags`, `cov_type`, `se`, `lp_models`, `n_requested`, `n_effective`, `n_failed`, `manifest` | `report`, `irf`, `fevd`, `historical_decomposition`, `forecast`, `plot_result`, `point_estimate`, `has_uncertainty`, `uncertainty_bounds`, `nvars` |
| `LPFEVD{T}` | `proportions` (`n×n×H`), `bias_corrected`, `se`, `ci_lower`, `ci_upper`, `method`, `horizon`, `n_boot`, `conf_level`, `bias_correction`, `variables`, `shocks`, `n_requested`, `n_effective`, `n_failed` | `report`, `plot_result`, `long_table`, `save_model` |
| `LPForecast{T}` | `forecast`, `ci_lower`, `ci_upper`, `se`, `horizon`, `response_vars`, `shock_var`, `shock_path`, `conf_level`, `ci_method`, `varnames` | `report`, `plot_result`, `point_forecast`, `lower_bound`, `upper_bound`, `forecast_horizon` |

## Methodology

Because structural shocks ``\hat{\varepsilon}_t`` are extracted from a ``p_{\text{var}}``-lag auxiliary VAR while downstream impulse paths are estimated directly at each horizon ``h`` by local projection [jorda2005](@cite), [plagborg_moller_wolf2021](@cite), `estimate_structural_lp` coincides with SVAR impulse responses in population under an invertible linear DGP while mitigating long-horizon misspecification bias when dynamics are richer than a finite-order VAR [kilian_lutkepohl2017](@cite).

In `fevd(::StructuralLP)`, the VAR bootstrap simulates `n_boot` artificial samples from the fitted auxiliary VAR, computes the empirical bootstrap mean ``\overline{\mathrm{FEVD}}^*`` alongside the analytical VAR truth ``\mathrm{FEVD}^{\text{VAR}}``, subtracts the estimated finite-sample bias ``\overline{\mathrm{FEVD}}^* - \mathrm{FEVD}^{\text{VAR}}``, and clamps bias-corrected variance shares to ``[0, 1]`` [gorodnichenko_lee2020](@cite).

### Error Diagnostics

- `SpecificationError`: thrown when `T_obs` is too short to estimate both the auxiliary VAR(`var_lags`) and horizon-`horizon` local projections.
- `IdentificationError`: thrown when set-identified rotation draws find zero valid matrices within `max_draws`.
- `ArgumentError`: thrown when `method` is unrecognized, `shock_idx` falls outside `1:nvars(slp)`, `shock_path` length exceeds `horizon`, or `horizon < 1`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Linear Local Projections](@ref lp_standard), [Instrumental Variable Local Projections](@ref lp_iv), [Impulse Response Analysis](@ref impulse_responses), [Forecast Error Variance Decomposition](@ref variance_decomposition), [Historical Shock Decomposition](@ref historical_decomposition), [Multivariate Time Series API](@ref api_multivariate).
