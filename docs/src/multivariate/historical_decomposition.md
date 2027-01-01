# [Historical Shock Decomposition](@id historical_decomposition)

Historical decomposition attributes the realized path of every endogenous variable across the estimation sample into the cumulative contributions of individual structural shocks plus deterministic initial conditions. In `MacroEconometricModels.jl`, [`historical_decomposition`](@ref) dispatches across frequentist and Bayesian VARs, set-identified SVARs, VECMs, Structural Local Projections, Structural DFMs, and Generalized Dynamic Factor Models, paired with [`verify_decomposition`](@ref), [`contribution`](@ref), and [`total_shock_contribution`](@ref).

## Syntax

```julia
# Frequentist VAR and set-identified historical decomposition
hd   = historical_decomposition(model::VARModel, horizon=effective_nobs(model);
                                method=:cholesky, max_draws=1000,
                                shock_names=nothing, normalize=nothing,
                                shock_size=nothing, rng=Random.default_rng(),
                                seed=nothing)

# Bayesian VAR posterior historical decomposition
hd_b = historical_decomposition(post::BVARPosterior, horizon=0;
                                method=:cholesky, quantiles=[0.16, 0.5, 0.84],
                                point_estimate=:mean, shock_names=nothing,
                                max_draws=1000, threaded=true, seed=nothing)

# Cross-model dispatch (SVAR, VECM, Structural LP, Structural DFM, GDFM)
hd_svar = historical_decomposition(svar::SVARModel, horizon=effective_nobs(svar.model);
                                   ci_method=:none, n_boot=200, bootstrap=:iid,
                                   dof_adjust=true)
hd_vecm = historical_decomposition(vecm::VECMModel, horizon=effective_nobs(vecm); method=:svec)
hd_slp  = historical_decomposition(slp::StructuralLP, T_hd=effective_nobs(slp.var_model))
hd_sdfm = historical_decomposition(sdfm::StructuralDFM, horizon=effective_nobs(sdfm.factor_var);
                                   space=:panel, include_idiosyncratic=true)
hd_gdfm = historical_decomposition(gdfm::GeneralizedDynamicFactorModel; by=:dynamic_pc)

# Verification and series extraction
ok      = verify_decomposition(hd; tol=1e-10)
c_ij    = contribution(hd, var, shock)
c_total = total_shock_contribution(hd, var)
```

## Quick Start

Compute a Cholesky historical decomposition over the final 40 quarters of the US monetary VAR(4) and verify exact accounting additivity:

```@example hd_ex
using MacroEconometricModels, Random

rng = Xoshiro(202620)
mp = load_example(:mp_shocks)
Y_us = mp.data[37:192, 1:3]
var_names = ["ygap", "infl", "ffr"]
m_var = estimate_var(Y_us, 4; varnames=var_names)

hd_var = historical_decomposition(m_var, 40; method=:cholesky)
@assert verify_decomposition(hd_var)
report(hd_var)
```

Compute the Bayesian posterior historical decomposition with credible intervals across parameter draws:

```@example hd_ex
post_bvar = estimate_bvar(Y_us, 4; n_draws=60, prior=:minnesota,
                          hyper=MinnesotaHyperparameters(; tau=2.0),
                          varnames=var_names, rng=rng)

hd_bvar = historical_decomposition(post_bvar, 40; method=:cholesky, seed=202)
@assert verify_decomposition(hd_bvar)
fig_hd_freq = plot_result(hd_var)
report(hd_bvar)
```

## Model Specification

By iterating the companion representation of a VAR(``p``) forward from pre-sample initial conditions ``\mathbf{y}_0 = [y_0', y_{-1}', \dots, y_{1-p}']'``, every observation ``y_t`` (``t = 1, \dots, T_{\text{eff}}``) splits exactly into the sum of structural shock convolutions and the deterministic-plus-initial baseline [sims1980](@cite), [kilian_lutkepohl2017](@cite):

```math
y_t = \sum_{j=1}^{n} \underbrace{\sum_{s=0}^{t-1} \Theta_{s,\cdot j}\, \varepsilon_{j,t-s}}_{c_{t,\cdot,j}} + y_t^{\text{init}}, \qquad
\varepsilon_t = B_0^{-1} u_t
```

where:
- ``\Theta_{s,\cdot j} \in \mathbb{R}^n`` is column ``j`` of the ``s``-step structural moving-average matrix ``\Theta_s = \Phi_s B_0``,
- ``\varepsilon_{j,t-s}`` is the realized structural innovation to shock ``j`` at date ``t - s``,
- ``c_{t,\cdot,j}`` (`contributions[t, :, j]`) is the cumulative historical contribution of shock ``j`` to the observables at period ``t``,
- ``y_t^{\text{init}}`` (`initial_conditions[t, :]`) propagates the constant intercept and pre-sample lags forward via powers of the companion matrix, guaranteeing ``\sum_{j=1}^{n} c_{t,i,j} + y_{t,i}^{\text{init}} = y_{t,i}`` at every date ``t`` and variable ``i``.

## Empirical Usage

### Frequentist Historical Decomposition

In the US monetary VAR (`ygap`, `infl`, `ffr`), the reported summary table lists the sample variance share and standard deviation of each shock's historical contribution alongside the initial-condition component. Individual series are extracted by name or index via `contribution(hd_var, "ygap", "ffr")` and `total_shock_contribution(hd_var, "ygap")`.

![Frequentist historical shock decomposition over the estimation sample](../assets/plots/hd_freq.svg)
![Frequentist historical shock decomposition over the estimation sample (dark)](../assets/plots/hd_freq_dark.svg)

### Bayesian Posterior Decomposition

On a [`BVARPosterior`](@ref), `historical_decomposition` evaluates the exact additive convolution inside every posterior draw and aggregates draws into `point_estimate` (mean or median) and `quantiles` across `(time, variable, shock)`.

```@example hd_ex
hd_bvar_med = historical_decomposition(post_bvar, 40; method=:cholesky,
                                       point_estimate=:median,
                                       quantiles=[0.05, 0.5, 0.95], seed=203)
fig_hd_bvar = plot_result(hd_bvar_med; stat=:median)
report(hd_bvar_med)
```

![Bayesian historical shock decomposition with posterior bands](../assets/plots/hd_bayesian.svg)
![Bayesian historical shock decomposition with posterior bands (dark)](../assets/plots/hd_bayesian_dark.svg)

When `point_estimate=:mean`, linearity of expectation preserves the exact additive identity ``\sum_j \bar{c}_{t,i,j} + \bar{y}_{t,i}^{\text{init}} = y_{t,i}`` to numerical precision, so `verify_decomposition(hd_bvar)` returns `true`. Under `point_estimate=:median` or set-identified median summaries [fry_pagan2011](@cite), pointwise medians need not sum identically to `actual`.

### Structural VECM Decomposition

Passing a [`VECMModel`](@ref) with `method=:svec` decomposes cointegrated series into permanent and transitory historical shock paths:

```@example hd_ex
dk = load_example(:denmark)
m_vecm = estimate_vecm(dk.data[:, 1:3], 2; rank=1, varnames=["LRM", "LRY", "LPY"])

hd_vecm = historical_decomposition(m_vecm, 40; method=:svec)
@assert verify_decomposition(hd_vecm)
report(hd_vecm)
```

### Structural Local Projection Decomposition

The same [`historical_decomposition`](@ref) verb dispatches directly onto [`StructuralLP`](@ref) (as well as [`StructuralDFM`](@ref) with `space=:panel` and `include_idiosyncratic=true`):

```@example hd_ex
slp = estimate_structural_lp(Y_us, 6; lags=2, varnames=var_names)
hd_slp = historical_decomposition(slp, 40)
@assert verify_decomposition(hd_slp)
report(hd_slp)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:cholesky` | Identification scheme (`:cholesky`, `:sign`, `:narrative`, `:long_run`, `:proxy`, `:ab`, `:max_share`, `:arias`, `:svec`). |
| `max_draws` | `Int` | `1000` | Maximum orthogonal rotation draws for set-identified methods. |
| `quantiles` | `Vector{<:Real}` | `[0.16, 0.5, 0.84]` | Posterior credible quantile levels stored in `BayesianHistoricalDecomposition`. |
| `point_estimate` | `Symbol` | `:mean` | Posterior central tendency (`:mean` or `:median`) on `BVARPosterior`. |
| `threaded` | `Bool` | `true` | Parallelize posterior draw convolutions with thread-count-invariant `Xoshiro` seeds. |
| `shock_names` | `Union{Nothing,Vector{String}}` | `nothing` | Custom shock labels for reporting and plotting. |
| `normalize` | `Union{Nothing,Symbol}` | `nothing` | Shock scaling (`:unit_variance` default, or `:unit_effect` paired with `shock_size`). |
| `shock_size` | `Union{Nothing,Pair}` | `nothing` | Target `variable => value` impact scaling when `normalize === :unit_effect`. |
| `space` | `Symbol` | `:panel` | Output space on `StructuralDFM` (`:panel` or `:factor`). |
| `include_idiosyncratic` | `Bool` | `true` | Include panel idiosyncratic residuals as an explicit column on `StructuralDFM` HD. |
| `by` | `Symbol` | `:dynamic_pc` | Decomposition basis on `GeneralizedDynamicFactorModel` (`:dynamic_pc` or `:common_idio`). |
| `tol` | `Real` | `1e-10` | Maximum absolute reconstruction tolerance in `verify_decomposition` (`1e-6` on Bayesian HD). |
| `dof_adjust` | `Bool` | `true` | Center residuals and apply Stine (1987) `sqrt(T_eff / (T_eff - k))` degrees-of-freedom rescaling before bootstrap resampling on `SVARModel`. |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Deterministic integer seed recorded in `ReproManifest`. |

## Stored Results

| Result Type | Key Fields | Accessors and Post-Estimation Verbs |
|---|---|---|
| `HistoricalDecomposition{T}` | `contributions` (`T_eff×n×n`), `initial_conditions`, `actual`, `shocks`, `T_eff`, `variables`, `shock_names`, `method`, `n_effective`, `dates` | `report`, `plot_result`, `contribution`, `total_shock_contribution`, `verify_decomposition`, `point_estimate`, `long_table`, `save_model` |
| `BayesianHistoricalDecomposition{T}` | `quantiles` (`T_eff×n×n×q`), `point_estimate`, `initial_quantiles`, `initial_point_estimate`, `shocks_point_estimate`, `actual`, `T_eff`, `variables`, `shock_names`, `quantile_levels`, `method`, `n_requested`, `n_effective`, `n_failed`, `dates`, `manifest` | `report`, `plot_result`, `contribution`, `total_shock_contribution`, `verify_decomposition`, `point_estimate`, `has_uncertainty`, `uncertainty_bounds`, `long_table`, `save_model` |

All historical decomposition tensors use axis order `(time, variable, shock)`. Calling `contribution(hd_bvar, var, shock; stat=:mean)` accepts `:mean`, `:median`, or an integer quantile index.

## Methodology

For a point-identified VAR(``p``), the algorithm extracts reduced-form residuals ``\hat{u}_t = y_t - \hat{c} - \sum_{\ell=1}^{p} \hat{A}_\ell y_{t-\ell}``, recovers structural shocks ``\hat{\varepsilon}_t = B_0^{-1} \hat{u}_t``, evaluates moving-average matrices ``\Theta_s = \Phi_s B_0`` for ``s = 0, \dots, T_{\text{eff}} - 1``, and accumulates ``c_{t,\cdot,j} = \sum_{s=0}^{t-1} \Theta_{s,\cdot j} \hat{\varepsilon}_{j,t-s}``. The initial-condition vector is computed directly by residual identity ``y_t^{\text{init}} = y_t - \sum_{j=1}^{n} c_{t,\cdot,j}``, matching the analytical companion recursion [lutkepohl2005](@cite).

Under set-identified schemes ([uhlig2005](@cite), [arias_rubio_ramirez_waggoner2018](@cite)), the full historical convolution is evaluated inside every accepted rotation draw before extracting importance-weighted posterior quantiles across draws, preserving structural coherence within each draw [fry_pagan2011](@cite).

### Error Diagnostics

- `ArgumentError`: thrown when `horizon` exceeds `effective_nobs(model)`, `horizon < 1`, variable or shock names passed to `contribution` or `total_shock_contribution` are not found, or `shock_names` mismatches the system dimension.
- `IdentificationError`: thrown when zero accepted rotations exist under sign or narrative restrictions.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Impulse Response Analysis](@ref impulse_responses), [Forecast Error Variance Decomposition](@ref variance_decomposition), [Reduced-Form VAR](@ref var), [Bayesian VAR](@ref bvar), [Vector Error Correction Models](@ref vecm), [Structural Local Projections](@ref lp_structural), [Multivariate Time Series API](@ref api_multivariate).
