# [Dynamic Panel VAR](@id panel_var)

Dynamic Panel VARs (PVARs) estimate multivariate autoregressive dynamics across cross-sectional panels with unobserved unit-specific fixed effects using Arellano–Bond first-difference GMM, Blundell–Bond system GMM, forward orthogonal deviations, and Windmeijer-corrected robust inference [holtz_eakin1988, arellano_bond1991, blundell_bond1998, windmeijer2005](@cite). This entry documents panel GMM and fixed-effects OLS estimation (`estimate_pvar`, `estimate_pvar_feols`), instrument and lag diagnostics (`test_hansen_j`, `select_gmm_mmsc`, `select_pvar_lags`, `check_stability`), and panel innovation accounting (`irf`, `fevd`).

## Syntax

```julia
pvar  = estimate_pvar(pd, p; dependent_vars=nothing, predet_vars=String[],
                      exog_vars=String[], transformation=:fd, steps=:two_step,
                      system_instruments=false, system_constant=true,
                      min_lag_endo=nothing, max_lag_endo=99, collapse=false,
                      pca_instruments=false, pca_max_components=0, max_iter=100)

p_fe  = estimate_pvar_feols(pd, p; dependent_vars=nothing, predet_vars=String[],
                            exog_vars=String[])

hj    = test_hansen_j(pvar)
mmsc  = select_gmm_mmsc(pvar; hq_criterion=2.1)
lsel  = select_pvar_lags(pd, max_p; dependent_vars=nothing, collapse=true)
stab  = check_stability(pvar)

ir_p  = irf(pvar, horizon; method=:oirf, ci_method=:none, n_boot=500,
            conf_level=0.68, seed=nothing, rng=Random.default_rng())
fv_p  = fevd(pvar, horizon)
```

## Quick Start

Estimate a two-step forward-orthogonal-deviations Panel VAR(1) on annual real GDP growth and employment growth across 38 OECD countries from Penn World Table 10.01 [feenstra_etal2015](@cite) with collapsed GMM instruments and inspect the fitted model:

```@example pvar_page
using MacroEconometricModels, DataFrames, Random

rng = Xoshiro(20260409)
pwt = load_example(:pwt)
rows_id = String[]; rows_t = Int[]; d_gdp = Float64[]; d_emp = Float64[]
for g in groups(pwt)
    ts = group_data(pwt, g)
    Y_g = to_matrix(ts[46:74, ["rgdpna", "emp"]])
    for t in 2:size(Y_g, 1)
        push!(rows_id, g)
        push!(rows_t, 1994 + t)
        push!(d_gdp, 100.0 * log(Y_g[t, 1] / Y_g[t - 1, 1]))
        push!(d_emp, 100.0 * log(Y_g[t, 2] / Y_g[t - 1, 2]))
    end
end
pd_oecd = PanelData(DataFrame(id=rows_id, year=rows_t,
                              gdp_growth=d_gdp, emp_growth=d_emp), :id, :year)
pvar_fod = estimate_pvar(pd_oecd, 1; transformation=:fod, steps=:two_step,
                         max_lag_endo=5, collapse=true)
report(pvar_fod)
```

## Model Specification

A ``p``-lag Dynamic Panel VAR models an ``m``-dimensional endogenous vector ``y_{i,t}`` across cross-sectional units ``i = 1, \ldots, N`` over periods ``t = 1, \ldots, T_i`` with unobserved time-invariant heterogeneity ``\mu_i`` [holtz_eakin1988, arellano_bond1991](@cite):

```math
y_{i,t} = \sum_{\ell=1}^{p} A_\ell y_{i,t-\ell} + B_x x_{i,t} + \mu_i + \varepsilon_{i,t}, \qquad \hat{\Phi}_{\mathrm{GMM}} = \left(\sum_{i=1}^{N} X_i' Z_i \, W \, Z_i' X_i\right)^{-1} \left(\sum_{i=1}^{N} X_i' Z_i \, W \, Z_i' Y_i\right)
```

where:
- ``y_{i,t} \in \mathbb{R}^m`` are endogenous panel outcomes, ``x_{i,t}`` collects optional predetermined (`predet_vars`) and strictly exogenous (`exog_vars`) covariates, and ``\mu_i \in \mathbb{R}^m`` are unit fixed effects,
- ``(Y_i, X_i)`` are transformed observations eliminating ``\mu_i`` either by first-differencing (`transformation=:fd`) or by forward orthogonal deviations (`transformation=:fod`), which subtract the forward mean of future observations and preserve orthogonality with lagged levels,
- ``Z_i`` collects valid GMM instruments: lagged levels ``y_{i,t-s}`` (``s \ge \text{min\_lag\_endo}``) for transformed equations under Difference GMM (`system_instruments=false`), augmented by lagged differences for level equations under System GMM (`system_instruments=true`) [blundell_bond1998](@cite),
- ``W`` is the GMM weighting matrix under one-step (`:one_step`), optimal two-step (`:two_step` with Windmeijer finite-sample standard errors [windmeijer2005](@cite)), or iterated (`:m_step`) estimation.

## Empirical Usage

### Blundell–Bond System GMM

When endogenous series are persistent, lagged levels become weak instruments for first differences; augmenting the moment conditions with level equations (`system_instruments=true`) improves efficiency [blundell_bond1998](@cite):

```@example pvar_page
pvar_sys = estimate_pvar(pd_oecd, 1; transformation=:fod, steps=:two_step,
                         system_instruments=true, max_lag_endo=4, collapse=true)
report(pvar_sys)
```

### Within Fixed-Effects OLS

For moderate-``T`` macro panels, comparing System GMM against within-demeaned fixed-effects OLS (`estimate_pvar_feols`) shows the magnitude of finite-``T`` Nickell bias:

```@example pvar_page
pvar_fe = estimate_pvar_feols(pd_oecd, 1)
report(pvar_fe)
```

### Overidentification Testing

Instrument validity is tested via Hansen's ``J``-test of overidentifying restrictions (`test_hansen_j` [hansen1982](@cite)):

```@example pvar_page
hj_res = test_hansen_j(pvar_fod)
report(hj_res)
```

### Companion Stability Diagnostics

Companion-matrix eigenvalue stability is verified via `check_stability`:

```@example pvar_page
stab_res = check_stability(pvar_fod)
fig_stab = plot_result(pvar_fod; view=:stability)
report(stab_res)
```

![Panel VAR companion eigenvalue stability circle](../assets/plots/pvar_stability.svg)
![Panel VAR companion eigenvalue stability circle (dark)](../assets/plots/pvar_stability_dark.svg)

Collapsing the instrument set (`collapse=true`) and capping `max_lag_endo` keeps the instrument count strictly below ``N = 38`` OECD countries, preventing instrument proliferation and preserving the finite-sample size of Hansen's ``J``-test and [andrews_lu2001](@citet) MMSC lag selection (`select_gmm_mmsc`, `select_pvar_lags`).

### Panel Impulse Responses

Calling generic `irf` on `PVARModel` computes Cholesky orthogonalized (`method=:oirf`) or ordering-invariant generalized impulse responses (`method=:girf` [pesaran_shin1998](@cite)):

```@example pvar_page
ir_pvar = irf(pvar_fod, 8; method=:oirf, ci_method=:bootstrap,
              n_boot=100, conf_level=0.68, rng=rng)
fig_pvar_irf = plot_result(pvar_fod; view=:oirf, horizon=8, show_bands=ir_pvar)
report(ir_pvar)
```

![Panel VAR orthogonalized impulse responses](../assets/plots/pvar_irf.svg)
![Panel VAR orthogonalized impulse responses (dark)](../assets/plots/pvar_irf_dark.svg)

### Panel Variance Decomposition

Passing the fitted `PVARModel` to `fevd` computes multi-horizon forecast-error variance shares across shocks:

```@example pvar_page
fv_pvar = fevd(pvar_fod, 8)
report(fv_pvar)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `dependent_vars` | `Union{Vector{String},Nothing}` | `nothing` | Subset of endogenous panel columns (`nothing` uses all panel variables). |
| `predet_vars` | `Vector{String}` | `String[]` | Predetermined covariates instrumented from lag 1 onward. |
| `exog_vars` | `Vector{String}` | `String[]` | Strictly exogenous covariates included directly in the instrument set. |
| `transformation` | `Symbol` | `:fd` | Fixed-effect elimination transform (`:fd` first differences or `:fod` forward orthogonal deviations). |
| `steps` | `Symbol` | `:two_step` | GMM weighting schedule (`:one_step`, `:two_step` with Windmeijer SEs, or `:m_step` iterated). |
| `system_instruments` | `Bool` | `false` | Add Blundell–Bond level-equation moment conditions using lagged differences. |
| `system_constant` | `Bool` | `true` | Include a constant intercept in the System GMM level equations. |
| `min_lag_endo` | `Union{Int,Nothing}` | `nothing` | Earliest lag depth of endogenous levels used as instruments (`nothing` defaults to `1` for `transformation=:fod` and `2` for `transformation=:fd`). |
| `max_lag_endo` | `Int` | `99` | Maximum lag depth of endogenous instruments (`99` uses all available lags). |
| `collapse` | `Bool` | `false` | Collapse instrument columns across time periods to curb instrument proliferation. |
| `pca_instruments` | `Bool` | `false` | Compress the GMM instrument matrix via principal components. |
| `pca_max_components` | `Int` | `0` | Cap on retained instrument principal components (`0` chooses automatically). |
| `max_iter` | `Int` | `100` | Maximum weighting iterations when `steps=:m_step`. |
| `hq_criterion` | `Real` | `2.1` | Penalty multiplier ``Q > 2`` for MMSC-HQIC in `select_gmm_mmsc`. |
| `method` | `Symbol` | `:oirf` | Impulse response identification on `irf(::PVARModel)` (`:oirf` orthogonalized or `:girf` generalized). |
| `ci_method` | `Symbol` | `:none` | Confidence band method on `irf(::PVARModel)` (`:none` or `:bootstrap`). |
| `n_boot` | `Int` | `500` | Cross-sectional unit-resampled bootstrap replications for `irf(::PVARModel)`. |
| `conf_level` | `Real` | `0.68` | Confidence interval coverage probability (`DEFAULT_CI_MACRO`). |
| `rng` | `AbstractRNG` | `Random.default_rng()` | Random number generator for bootstrap draws. |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional integer seed stored in `manifest` for reproducible draws. |

## Stored Results

| Result Type | Key Fields | Accessors and Verbs |
|---|---|---|
| `PVARModel{T}` | `Phi`, `Sigma`, `se`, `pvalues`, `m`, `p`, `n_predet`, `n_exog`, `varnames`, `method`, `transformation`, `steps`, `n_groups`, `n_periods`, `n_obs`, `n_instruments`, `instruments`, `residuals_transformed`, `weighting_matrix`, `coef_vcov`, `manifest` | `coef`, `vcov`, `stderror`, `confint`, `nobs`, `dof`, `test_hansen_j`, `select_gmm_mmsc`, `check_stability`, `is_stationary`, `irf`, `fevd`, `report` |
| `PVARStability{T}` | `eigenvalues`, `moduli`, `is_stable` | `report`, `plot_result` |
| `PVARTestResult{T}` | `test_name`, `statistic`, `pvalue`, `df`, `n_instruments`, `n_params` | `pvalue`, `report` |

## Methodology

### Two-Step Windmeijer Correction

One-step FD-GMM sets the initial weighting matrix to the Arellano–Bond tridiagonal covariance ``H`` (`2` on the main diagonal and `-1` on immediate off-diagonals), whereas FOD uses the identity matrix because orthogonal deviations preserve spherical disturbances. Two-step GMM forms the cluster-robust optimal weighting matrix from first-step residuals and applies the finite-sample variance correction of [windmeijer2005](@citet) to eliminate downward bias in asymptotic two-step standard errors. `select_gmm_mmsc` evaluates the moment-and-model selection criteria of [andrews_lu2001](@citet) from Hansen's ``J``-statistic (`MMSC-BIC`, `MMSC-AIC`, `MMSC-HQIC`) across candidate lag specifications.

### Error Diagnostics

- Non-positive lag order `p < 1`, unknown `transformation`, `steps`, `method`, or `ci_method` tokens, or variable names absent from `PanelData` throw `ArgumentError`.
- Calling `test_hansen_j` or `select_gmm_mmsc` on an FE-OLS model (`estimate_pvar_feols`) throws `ArgumentError` because FE-OLS is exactly identified with zero overidentifying restrictions.
- `estimate_pvar` emits a warning whenever `n_instruments > n_groups` (instrument proliferation) or when the estimated companion spectral radius is ``\ge 0.999``; enable `collapse=true` or bound `max_lag_endo` to maintain valid finite-sample inference.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Reduced-Form Vector Autoregression](@ref var), [Dynamic Panel GMM](@ref dynamic_panel_gmm), [Static Linear Panel Models](@ref static_panel), [Panel Data Containers](@ref panel_data), [Multivariate Time Series API](@ref api_multivariate).
