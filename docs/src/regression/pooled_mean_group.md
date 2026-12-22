# [Pooled Mean Group Models](@id pooled_mean_group)

When macro or regional panels span both a moderate cross-section ``N`` and a long time horizon ``T``, imposing identical short-run dynamics across heterogeneous units biases dynamic slopes even as ``T`` grows. `MacroEconometricModels.jl` implements dynamic heterogeneous-panel ARDL estimation via [`estimate_pmg`](@ref), providing the Pesaran–Shin–Smith Pooled Mean Group (`:pmg`), Mean Group (`:mg`), and Dynamic Fixed Effects (`:dfe`) estimators together with the generalized Hausman test of long-run slope homogeneity (`test_hausman(m_pmg, m_mg)`).

## Syntax

```julia
# PanelData container entry point (method ∈ {:pmg, :mg, :dfe})
m = estimate_pmg(pd, y, x1, x2;
                 p=1, q=1, method=:pmg, trend=:constant,
                 max_iter=100, tol=default_abstol(T))

# Raw array entry point
m = estimate_pmg(y, X, id, time;
                 xnames=nothing, yname="y",
                 p=1, q=1, method=:pmg, trend=:constant,
                 max_iter=100, tol=default_abstol(T))

# Hausman test of long-run slope homogeneity (efficient PMG vs consistent MG)
ht = test_hausman(m_pmg, m_mg)
```

## Quick Start

```@setup pmg_panel
using MacroEconometricModels, DataFrames, LinearAlgebra, Statistics

pwt = load_example(:pwt)
pd_oecd = let df_pwt = DataFrame(country=pwt.group_names[pwt.group_id],
                                 year=pwt.time_id,
                                 rconna=pwt.data[:, findfirst(==("rconna"), pwt.varnames)],
                                 rgdpna=pwt.data[:, findfirst(==("rgdpna"), pwt.varnames)])
    df_oecd = filter(r -> 1970 <= r.year <= 2019 &&
                          !isnan(r.rconna) && !isnan(r.rgdpna) &&
                          r.rconna > 0 && r.rgdpna > 0, df_pwt)
    cnts = combine(groupby(df_oecd, :country), nrow => :n_t)
    keep_c = Set(cnts.country[cnts.n_t .== 50])
    df_c = filter(r -> r.country in keep_c, df_oecd)
    df_c.ln_c = log.(df_c.rconna)
    df_c.ln_y = log.(df_c.rgdpna)
    transform!(groupby(df_c, :country),
               :ln_c => (x -> x .- mean(x)) => :ln_c,
               :ln_y => (x -> x .- mean(x)) => :ln_y)
    xtset(df_c, :country, :year)
end
```

Fit Pooled Mean Group (`method=:pmg`) and Mean Group (`method=:mg`) error-correction ARDL(1, 1) models relating log real consumption (`ln_c`) to log real GDP (`ln_y`) across 32 OECD economies from the Penn World Table 10.01 (`load_example(:pwt)`, 1970–2019; [feenstra_etal2015](@cite)), then test long-run slope homogeneity with `test_hausman`:

```@example pmg_panel
m_pmg = estimate_pmg(pd_oecd, :ln_c, :ln_y; p=1, q=1, method=:pmg, max_iter=300)
m_mg  = estimate_pmg(pd_oecd, :ln_c, :ln_y; p=1, q=1, method=:mg)
report(m_pmg)
report(test_hausman(m_pmg, m_mg))
```

## Model Specification

For each cross-sectional unit ``i = 1, \dots, N`` observed over ``t = 1, \dots, T_i``, the panel ARDL(``p, q``) model is parameterized in conditional error-correction form ([pesaran_shin_smith1999](@cite); [blackburne_frank2007](@cite)):

```math
\Delta y_{it} = \varphi_i \bigl(y_{i,t-1} - \theta_i' x_{i,t-1}\bigr)
+ \sum_{j=1}^{p-1} \xi_{ij}\,\Delta y_{i,t-j}
+ \sum_{j=0}^{q-1} \psi_{ij}'\,\Delta x_{i,t-j}
+ \mu_i + \varepsilon_{it}
```

where:
- ``y_{it}`` is the dependent variable and ``x_{it} \in \mathbb{R}^k`` collects the long-run forcing regressors.
- ``\theta_i \in \mathbb{R}^k`` is unit ``i``'s vector of long-run equilibrium multipliers.
- ``\varphi_i < 0`` is unit ``i``'s error-correction speed of adjustment governing mean reversion toward ``y_{i,t-1} = \theta_i' x_{i,t-1}``.
- ``\xi_{ij}`` and ``\psi_{ij}`` are unit-specific short-run lag coefficients on differenced outcomes and regressors.
- ``\mu_i`` denotes deterministic terms selected by `trend` (`:none`, `:constant`, or `:trend`) and ``\varepsilon_{it} \sim (0, \sigma_i^2)`` has unit-specific variance.

The three estimators place progressively stricter pooling restrictions across entities:
- **Mean Group (`:mg`)**: estimates an unrestricted ARDL(``p, q``) separately for each unit ``i`` and reports cross-sectional averages ``\hat{\theta}_{\mathrm{MG}} = N^{-1}\sum_{i=1}^N \hat{\theta}_i`` and ``\hat{\varphi}_{\mathrm{MG}} = N^{-1}\sum_{i=1}^N \hat{\varphi}_i`` ([pesaran_smith1995](@cite)).
- **Pooled Mean Group (`:pmg`)**: constrains the long-run cointegrating vector to be identical across all units (``\theta_i = \theta``) while leaving ``\varphi_i``, short-run slopes, intercepts, and variances ``\sigma_i^2`` freely heterogeneous ([pesaran_shin_smith1999](@cite)).
- **Dynamic Fixed Effects (`:dfe`)**: pools both long-run and short-run slopes across all units while allowing unit fixed intercepts and entity-clustered standard errors ([blackburne_frank2007](@cite)).

## Empirical Usage

### Comparing Mean Group and Dynamic Fixed Effects

Demeaning each country's log levels around its sample mean leaves all long-run and short-run slopes invariant under `trend=:constant` while orthogonalizing the alternating profile-likelihood updates in `:pmg`. Compare the unrestricted Mean Group (`:mg`) and fully pooled Dynamic Fixed Effects (`:dfe`) estimates on the same 32-country OECD consumption panel from 1970–2019:

```@example pmg_panel
m_oecd_dfe = estimate_pmg(pd_oecd, :ln_c, :ln_y; p=1, q=1, method=:dfe)
report(m_mg)
report(m_oecd_dfe)
```

Across OECD economies, all three estimators deliver a negative error-correction speed ``\hat{\varphi} < 0`` and a long-run income elasticity of consumption close to unity, reflecting permanent-income cointegration, while `:pmg` narrows the standard error on ``\hat{\theta}`` relative to `:mg` by pooling the common long-run elasticity without restricting country-specific short-run adjustment speeds.

### Output and Capital Stock Across 38 OECD Economies

Under long-run slope homogeneity (``H_0: \theta_1 = \dots = \theta_N = \theta``), both `:pmg` and `:mg` are consistent while `:pmg` is asymptotically efficient; under slope heterogeneity, `:mg` remains consistent whereas `:pmg` is inconsistent ([pesaran_shin_smith1999](@cite)). Examine the long-run elasticity between log real GDP (`rgdpna`) and log real capital stock (`rnna`) over 1995–2019, where all 38 OECD economies—including post-transition Central and Eastern European members—have complete 25-year series:

```@example pmg_panel
pd_cap = let df_pwt = DataFrame(country=pwt.group_names[pwt.group_id],
                                year=pwt.time_id,
                                rgdpna=pwt.data[:, findfirst(==("rgdpna"), pwt.varnames)],
                                rnna=pwt.data[:, findfirst(==("rnna"), pwt.varnames)])
    df_sub = filter(r -> 1995 <= r.year <= 2019 &&
                         !isnan(r.rgdpna) && !isnan(r.rnna) &&
                         r.rgdpna > 0 && r.rnna > 0, df_pwt)
    df_sub.ln_gdp = log.(df_sub.rgdpna)
    df_sub.ln_k = log.(df_sub.rnna)
    transform!(groupby(df_sub, :country),
               :ln_gdp => (x -> x .- mean(x)) => :ln_gdp,
               :ln_k => (x -> x .- mean(x)) => :ln_k)
    xtset(df_sub, :country, :year)
end

m_cap_pmg = estimate_pmg(pd_cap, :ln_gdp, :ln_k; p=1, q=1, method=:pmg, max_iter=500)
m_cap_mg  = estimate_pmg(pd_cap, :ln_gdp, :ln_k; p=1, q=1, method=:mg)
report(m_cap_pmg)
report(m_cap_mg)
report(test_hausman(m_cap_pmg, m_cap_mg))
```

Comparing `m_cap_pmg` and `m_cap_mg` via `test_hausman` assesses directly whether the long-run output–capital elasticity can be pooled across mature and catching-up economies or whether diverse growth regimes call for the unrestricted Mean Group estimate.

## Options

| Keyword | Type | Default | Description |
|:--------|:-----|:--------|:------------|
| `p` | `Int` | `1` | Autoregressive lag order (``p \ge 1``). |
| `q` | `Int` | `1` | Distributed-lag order on long-run regressors (``q \ge 0``). |
| `method` | `Symbol` | `:pmg` | Estimator: `:pmg` (Pooled Mean Group), `:mg` (Mean Group), or `:dfe` (Dynamic Fixed Effects). |
| `trend` | `Symbol` | `:constant` | Short-run deterministic specification: `:none`, `:constant`, or `:trend`. |
| `max_iter` | `Int` | `100` | Maximum outer block-coordinate-ascent iterations for `:pmg`. |
| `tol` | `Real` | `default_abstol(T)` | Convergence tolerance ``\|\Delta \theta\|_\infty < \text{tol}`` for `:pmg`. |
| `xnames` | `Union{Nothing,Vector{String}}` | `nothing` | Regressor display labels for the raw-array `(y, X, id, time)` signature. |
| `yname` | `AbstractString` | `"y"` | Dependent variable label for the raw-array signature. |

## Stored Results

`PMGModel{T}` implements `StatsAPI.RegressionModel` (`coef`, `vcov`, `stderror`, `confint`, `nobs`, `dof`, `loglikelihood`) with default 68% macroeconomic confidence intervals (`DEFAULT_CI_MACRO`), plus `report`.

| Field | Type | Description |
|:------|:-----|:------------|
| `method` | `Symbol` | Estimator used (`:pmg`, `:mg`, or `:dfe`). |
| `theta`, `theta_se`, `theta_vcov` | `Vector{T}`, `Vector{T}`, `Matrix{T}` | Long-run equilibrium vector, standard errors, and covariance matrix. |
| `theta_i` | `Matrix{T}` | Per-unit long-run estimates (``N \times k`` under `:mg`; common under `:pmg`/`:dfe`). |
| `phi`, `phi_se`, `phi_i` | `T`, `T`, `Vector{T}` | Cross-sectional mean error-correction speed, its standard error, and per-unit ``\hat{\varphi}_i``. |
| `sr`, `sr_se`, `sr_i` | `Vector{T}`, `Vector{T}`, `Matrix{T}` | Averaged short-run coefficients, standard errors, and per-unit short-run estimates. |
| `sigma2_i`, `loglik` | `Vector{T}`, `T` | Unit-specific residual variances and concentrated Gaussian log-likelihood. |
| `N`, `T_i`, `p`, `q` | `Int`, `Vector{Int}`, `Int`, `Int` | Cross-sectional group count, per-unit lengths, and ARDL orders. |
| `n_nonconv`, `converged`, `iters` | `Int`, `Bool`, `Int` | Count of degenerate units, PMG convergence status, and iteration count. |

## Methodology

### Concentrated Profile Likelihood

Under `:pmg`, maximizing the Gaussian panel log-likelihood subject to ``\theta_i = \theta`` concentrates out all unit-specific nuisance parameters ``(\varphi_i, \gamma_i, \sigma_i^2)`` by alternating closed-form block updates ([pesaran_shin_smith1999](@cite)):

```math
\hat{\theta}^{(m+1)} =
\left(\sum_{i=1}^{N} \frac{(\hat{\varphi}_i^{(m)})^2}{\hat{\sigma}_i^{2(m)}} X_{i,-1}' X_{i,-1}\right)^{-1}
\left(\sum_{i=1}^{N} \frac{-\hat{\varphi}_i^{(m)}}{\hat{\sigma}_i^{2(m)}} X_{i,-1}' r_i^{(m)}\right),
\qquad r_i^{(m)} = \Delta y_i - W_i \hat{\gamma}_i^{(m)} - \hat{\varphi}_i^{(m)} y_{i,-1}
```

where:
- ``W_i`` holds unit ``i``'s short-run design matrix (deterministic terms, ``\Delta y_{i,t-1}, \dots, \Delta y_{i,t-p+1}``, and ``\Delta x_{i,t}, \dots, \Delta x_{i,t-q+1}``).
- ``X_{i,-1}`` and ``y_{i,-1}`` are the lagged level regressors and outcome over the effective sample ``t = \max(p, q) + 1, \dots, T_i``.
- Given ``\hat{\theta}^{(m)}``, each unit's ``(\hat{\varphi}_i^{(m)}, \hat{\gamma}_i^{(m)}, \hat{\sigma}_i^{2(m)})`` is updated by exact OLS on ``[y_{i,-1} - X_{i,-1}\hat{\theta}^{(m)},\, W_i]``.
- At convergence, the asymptotic covariance of ``\hat{\theta}`` is obtained from the inverse concentrated Fisher information matrix, while cross-sectional averages ``\hat{\varphi}`` and ``\hat{\gamma}`` carry nonparametric Mean Group dispersion standard errors.

### Mean Group Covariance

For `:mg`, non-parametric cross-unit dispersion covariance ``\widehat{V}_{\mathrm{MG}} = [N(N-1)]^{-1}\sum_{i=1}^N (\hat{\theta}_i - \bar{\theta})(\hat{\theta}_i - \bar{\theta})'`` remains valid under arbitrary slope heterogeneity ([pesaran_smith1995](@cite)). Comparing `:pmg` and `:mg` via `test_hausman(m_pmg, m_mg)` evaluates ``H = (\hat{\theta}_{\mathrm{MG}} - \hat{\theta}_{\mathrm{PMG}})'(\widehat{V}_{\mathrm{MG}} - \widehat{V}_{\mathrm{PMG}})^{+}(\hat{\theta}_{\mathrm{MG}} - \hat{\theta}_{\mathrm{PMG}}) \sim \chi^2_r`` using the Moore–Penrose generalized inverse.

### Error Diagnostics

- `ArgumentError`: thrown if no long-run regressors are supplied; if `p < 1` or `q < 0`; if `method` is not `:pmg`, `:mg`, or `:dfe`; if `trend` is not `:none`, `:constant`, or `:trend`; if any variable name is missing from `pd`; or if `test_hausman` is called on models with mismatched long-run regressor dimensions.
- Non-convergence warning: `estimate_pmg` warns if the outer coordinate-ascent loop reaches `max_iter` before ``\|\Delta \theta\|_\infty < \text{tol}``; increase `max_iter` or check for non-cointegrated units with ``\varphi_i \approx 0``.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Static Linear Panel Models](@ref static_panel), [Dynamic Panel GMM](@ref dynamic_panel_gmm), [Autoregressive Distributed Lag Models](@ref ardl), [Single-Equation Cointegrating Regression](@ref cointegrating_regression), [Regression Econometrics API](@ref api_regression), [API Reference](@ref api_page).
