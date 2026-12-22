# [Missing Data Imputation](@id missing_data_imputation)

**MacroEconometricModels.jl** provides an end-to-end missing-data workflow: taxonomy diagnostics ([`diagnose_missing`](@ref)), Little's (1988) global MCAR test ([`test_mcar`](@ref)), a unified four-family single-imputation interface ([`impute_data`](@ref) returning [`ImputationResult`](@ref)), the Durbin–Koopman (2002) state-space simulation smoother ([`kalman_simulation_smoother`](@ref)), thread-deterministic multiple imputation ([`impute_multiple`](@ref)), universal Rubin–Barnard–Rubin inference pooling ([`pool_mi`](@ref)), and Li–Raghunathan–Rubin joint Wald testing ([`test_wald_mi`](@ref)). Classic helpers [`diagnose`](@ref), [`fix`](@ref), [`dropna`](@ref), [`balance_series`](@ref), and [`balance_panel`](@ref) remain available.

```@setup miss_imp
using MacroEconometricModels, DataFrames, Statistics, Random
rng = Xoshiro(2026)

md = load_example(:fred_md)
ddcg = load_example(:ddcg)
mroz = load_example(:mroz)
nile = load_example(:nile)
md_blk = md[end-119:end, ["INDPRO", "PAYEMS", "CPIAUCSL", "UNRATE", "FEDFUNDS", "HOUST"]]
```

## Syntax

```julia
# Missingness taxonomy and Little's (1988) global MCAR chi-squared test
dg_m = diagnose_missing(d)
mcar = test_mcar(d; max_iter=500, tol=1e-8, ridge=1e-8)

# Unified 4-family single imputation (returns container D or ImputationResult{D,T})
ir   = impute_data(d; method=:auto, vars=nothing, max_gap=nothing, fill_edges=false,
                   preserve_domain=true, return_result=true, r=nothing, k=5,
                   k_donors=5, max_cycles=10, lambda=nothing, tcode_transform=true, seed=nothing)

# Exact Durbin-Koopman (2002) state-space simulation smoother
sim  = kalman_simulation_smoother(ssm; n_draws=20, draw_obs=true, antithetic=true, seed=2026)

# Multiple imputation, Rubin/Barnard-Rubin pooling, and LRR D1 Wald test
mi     = impute_multiple(d; M=20, method=:auto, vars=nothing, max_cycles=10,
                         k_donors=5, continuous_method=:pmm, preserve_domain=true,
                         fill_edges=true, seed=nothing, threaded=true)
pooled = pool_mi(mi) do d_m
    estimate_reg(d_m, :lwage, [:educ, :exper, :expersq, :age, :kidslt6])
end
w      = test_wald_mi(pooled, [3, 4])

# Classic deterministic repair and balancing helpers
dc = fix(d; method=:listwise)                 # :listwise, :interpolate, :mean
tb = balance_series(ts; method=:dfm, r=3, p=2)
pb = balance_panel(pd; method=:dfm, scope=:global, r=3, p=2)
```

## Quick Start

Decompose missing observations on the **Acemoglu et al. (2019)** democracy-and-growth panel (`:ddcg` [acemoglu_naidu_restrepo_robinson2019](@cite)) into leading, interior, max-gap, trailing, and pattern classifications:

```@example miss_imp
report(diagnose_missing(ddcg))
```

Test whether missing wages in **Mroz (1987)** [mroz1987](@cite) are Missing Completely at Random using Little's (1988) multivariate chi-squared test [little1988](@cite):

```@example miss_imp
report(test_mcar(mroz[:, [:lwage, :educ, :exper, :age, :kidslt6]]))
```

## Model Specification

Little's (1988) MCAR statistic [little1988](@cite) compares pattern-specific observed means against the Gaussian EM maximum-likelihood mean and covariance ``(\hat{\mu}, \hat{\Sigma})`` across ``P`` distinct missingness patterns:

```math
d^2 = \sum_{p=1}^{P} m_p (\bar{y}_{\text{obs},p} - \hat{\mu}_{\text{obs},p})' \hat{\Sigma}_{\text{obs},p}^{-1} (\bar{y}_{\text{obs},p} - \hat{\mu}_{\text{obs},p}),
\qquad
\text{df} = \sum_{p=1}^{P} k_p - K
```

where:
- ``m_p`` is the observation count in pattern ``p`` and ``k_p`` is the number of observed variables in pattern ``p``
- ``K`` is the total number of tested variables (`n_vars >= 2`)

Given ``M \ge 2`` completed datasets with parameter estimates ``\hat{\theta}^{(m)}`` and within-imputation covariances ``\hat{W}^{(m)}``, [`pool_mi`](@ref) applies Rubin's (1987) combination rules [rubin1987](@cite) with Barnard–Rubin (1999) small-sample degrees of freedom [barnard_rubin1999](@cite):

```math
\bar{\theta}_M = \frac{1}{M}\sum_{m=1}^{M} \hat{\theta}^{(m)},
\qquad
B = \frac{1}{M-1}\sum_{m=1}^{M}(\hat{\theta}^{(m)} - \bar{\theta}_M)(\hat{\theta}^{(m)} - \bar{\theta}_M)',
\qquad
V_{\text{total}} = \bar{W} + \bigl(1 + M^{-1}\bigr)B
```

where:
- ``\bar{W} = M^{-1}\sum_{m=1}^{M}\hat{W}^{(m)}`` is the average within-imputation covariance
- ``r_j = (1 + M^{-1}) B_{jj} / \bar{W}_{jj}`` is the Relative Increase in Variance (`riv`) and ``\tilde{\nu}_j`` adjusts for finite ``\nu_{\text{com}}``

### Four-Family Imputation Taxonomy

| Family | Container Scope | Supported `method` Tokens |
|---|---|---|
| **A: Univariate TS** | `TimeSeriesData`, within-entity `PanelData` | `:locf`, `:nocb`, `:linear`, `:pchip`, `:cubic_spline`, `:akima`, `:moving_median`, `:moving_mean`, `:kalman_level`, `:kalman_trend`, `:kalman_bsm`, `:kalman_arima` |
| **B: Multivariate TS** | `TimeSeriesData` | `:dfm` (tcode-aware [banbura_modugno2014](@cite)), `:em_pca` [stock_watson2002](@cite), `:gdfm`, `:fhlz` |
| **C: Cross-Section** | `CrossSectionData`, `PanelData`, `TimeSeriesData` | `:mean`, `:median`, `:group_mean`, `:group_median`, `:hot_deck`, `:knn`, `:em_mvn`, `:pmm`, `:mice` [van_buuren_groothuis_oudshoorn2011](@cite) |
| **D: Panel Completion** | `PanelData` | `:panel_em_pca`, `:mc_nnm` (two-way FE nuclear-norm completion [athey_etal2021](@cite)) |

## Empirical Usage

### Macroeconomic Ragged-Edge Single Imputation

Recent **FRED-MD** releases exhibit interior gaps (`CPIAUCSL` and `UNRATE` in October 2025) alongside trailing ragged edges (`HOUST` in November–December 2025). Setting `return_result=true` returns an [`ImputationResult`](@ref) preserving exact observed cells and imputation masks across `:dfm` and `:em_pca`:

```@example miss_imp
res_dfm = impute_data(md_blk; method=:dfm, r=2, fill_edges=true, return_result=true)
report(res_dfm)
```

```@example miss_imp
res_pca = impute_data(md_blk; method=:em_pca, r=2, fill_edges=true, return_result=true)
report(res_pca)
```

### Cross-Sectional PMM, MICE, and Panel Matrix Completion

Domain projection (`preserve_domain=true`) keeps imputed `mroz` wages strictly positive and empirical-support-preserving under `:pmm` and `:mice`, while Athey et al. (2021) nuclear-norm matrix completion (`:mc_nnm` [athey_etal2021](@cite)) completes `:ddcg` with binary democracy indicators strictly in `{0, 1}`:

```@example miss_imp
res_pmm = impute_data(mroz; method=:pmm, seed=505, return_result=true)
report(res_pmm)
```

```@example miss_imp
res_mice = impute_data(mroz; method=:mice, max_cycles=5, seed=606, return_result=true)
report(res_mice)
```

```@example miss_imp
res_mc = impute_data(ddcg; method=:mc_nnm, return_result=true)
report(res_mc)
```

### Durbin–Koopman Simulation Smoother

`kalman_simulation_smoother` draws exact posterior state and completed-observation trajectories from any fitted `StateSpaceModel` (or `NowcastDFM`) via the Durbin–Koopman mean-correction recursion [durbin_koopman2002](@cite), [durbin_koopman2012](@cite) with antithetic variance reduction:

```@example miss_imp
nile_gap = copy(to_vector(nile, :Nile))
nile_gap[40:42] .= NaN
ssm_nile = estimate_local_level(nile_gap)
sim = kalman_simulation_smoother(ssm_nile; n_draws=20, draw_obs=true, antithetic=true, seed=2026)
nile_post = TimeSeriesData(dropdims(mean(sim.obs; dims=3); dims=3);
                           varnames=["Nile_DK_mean"], frequency=Yearly)
report(describe_data(nile_post))
```

### Multiple Imputation, Pooling, and Joint Wald Test

`impute_multiple` generates ``M`` stochastic completed datasets with bit-exact single-thread versus multi-thread reproducibility when `seed` is fixed. `pool_mi` pools any `StatsAPI`-conforming estimator, and `test_wald_mi` executes the Li–Raghunathan–Rubin ``D_1`` joint ``F``-test [li_raghunathan_rubin1991](@cite):

```@example miss_imp
mi_mroz = impute_multiple(mroz; M=5, method=:mice, max_cycles=4, seed=2026)
report(mi_mroz)
```

```@example miss_imp
pooled = pool_mi(mi_mroz) do d_m
    estimate_reg(d_m, :lwage, [:educ, :exper, :expersq, :age, :kidslt6])
end
report(pooled)
```

```@example miss_imp
report(test_wald_mi(pooled, [4, 5]))
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:auto` | `:auto` picks `:kalman_bsm`/`:kalman_trend` (univariate TS), `:dfm` (multivariate TS), `:pmm` (`:mice` in MI) on cross-sections, or `:mc_nnm` (`:mc_nnm_boot` in MI) on panels |
| `max_iter` / `tol` / `ridge` | `Int` / `Real` / `Real` | `500` / `1e-8` / `1e-8` | Gaussian EM controls in `test_mcar` |
| `max_gap` | `Union{Nothing,Int}` | `nothing` | Maximum contiguous interior run filled on time-ordered data |
| `fill_edges` | `Bool` | `false` / `true` | Fill leading/trailing edges (`false` default in `impute_data`; `true` in `impute_multiple`) |
| `preserve_domain` | `Bool` | `true` | Enforce `{0, 1}` binary, integer, and positive log-code domains |
| `return_result` | `Bool` | `false` | Return `ImputationResult{D,T}` provenance wrapper instead of bare container `D` |
| `r` / `k` / `k_donors` | `Int?` / `Int` / `Int` | `nothing` / `5` / `5` | Factor rank, `:knn` neighbors, and Type-1 PMM donor pool size |
| `max_cycles` / `lambda` | `Int` / `Real?` | `10` / `nothing` | Chained-equations sweeps and `:mc_nnm` nuclear-norm penalty (CV if `nothing`) |
| `tcode_transform` | `Bool` | `true` | Stationarize `tcode ∈ 2:7` columns inside `:dfm` before smoothing and invert levels |
| `M` | `Int` | `20` | Number of stochastic imputations (`>= 2`) in `impute_multiple` |
| `continuous_method` | `Symbol` | `:pmm` | Continuous conditional draw model in `:mice` MI (`:pmm` or `:bayes_linear`) |
| `n_draws` / `draw_obs` / `antithetic` | `Int` / `Bool` / `Bool` | `1` / `false` / `false` | Posterior trajectory controls in `kalman_simulation_smoother` |
| `seed` / `threaded` | `Integer?` / `Bool` | `nothing` / `true` | Pre-drawn `UInt64` sub-seed reproducibility (`1T == NT`) |
| `conf_level` / `dof_complete` | `Real?` / `Real?` | `nothing` / `nothing` | Confidence level and complete-data residual degrees of freedom in `pool_mi` |

## Stored Results

| Type | Key Fields | Accessors and Protocols |
|---|---|---|
| `MissingDiagnostic{T}` | `n_leading`, `n_interior`, `max_interior_gap`, `n_trailing`, `n_total_missing`, `pct_missing`, `patterns`, `overall_pattern`, `co_missing`, `missing_mask` | `report`, `Tables.columns`, `DataFrame`, `plot_result` |
| `MCARTestResult{T}` | `statistic`, `df`, `pvalue`, `n_patterns`, `pattern_counts`, `mu_hat`, `sigma_hat`, `converged`, `iterations` | `report`, `pvalue`, `dof` |
| `ImputationResult{D,T}` | `data`, `original_data`, `imputed_mask`, `n_imputed`, `n_remaining_nan`, `method`, `converged`, `iterations` | `report`, `plot_result` |
| `MultipleImputationData{D,T}` | `datasets`, `original_data`, `imputed_mask`, `m`, `method`, `varnames`, `converged`, `manifest` | `report`, `getindex`, `reproduce` |
| `MIPooledModel{T}` | `beta`, `vcov_total`, `vcov_within`, `vcov_between`, `se`, `t_stats`, `dof_mi`, `pvalues`, `ci_lower`, `ci_upper`, `riv`, `fmi` | `report`, `coef`, `vcov`, `confint`, `Tables.columns`, `DataFrame` |
| `MIWaldTestResult{T}` | `statistic`, `df1`, `df2`, `pvalue`, `riv_bar`, `R`, `r`, `m` | `report`, `pvalue`, `dof` |

## Methodology

### Bit-Exact Reproducibility and Rank-Deficient Covariance Handling

In `kalman_simulation_smoother` and `impute_multiple`, one `UInt64` sub-seed is drawn sequentially per trajectory before entering parallel regions, ensuring bit-exact agreement between single-threaded and multi-threaded runs. Covariance square roots use Cholesky factorization with symmetric eigendecomposition fallback, allowing noiseless observation equations (`H = 0`) and rank-deficient state noise (`RQR'`) cleanly without `PosDefException`. In `test_mcar`, Gaussian EM executes in standardized coordinates for exact affine and scale invariance.

### Error Diagnostics

- `DataValidationError`: raised when `test_mcar` receives fewer than 2 variables or an all-missing column, when `fix`/`dropna` leaves zero rows, or when `pool_mi` extracts non-finite estimates.
- `ArgumentError`: raised on incompatible container/method pairs (e.g., `:dfm` or `:mc_nnm` on `CrossSectionData`), `M < 2`, `n_draws < 1`, rank-deficient restriction matrix `R` in `test_wald_mi`, or invalid hyperparameters.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Stationarity Transformations](@ref stationarity_transforms), [Time Series Containers](@ref time_series_data), [Panel Data Containers](@ref panel_data), [Cross-Section Containers](@ref cross_section_data), [Tabular Interoperability](@ref tables_interoperability), [Dynamic Factor Nowcasting](@ref nowcast_dfm), [Data Architecture API](@ref api_data).
