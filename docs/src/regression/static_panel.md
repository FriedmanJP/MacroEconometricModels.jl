# [Static Linear Panel Models](@id static_panel)

Static linear panel regression estimates slope parameters from repeated cross-sectional units observed over time while accounting for unobserved unit heterogeneity, multi-way categorical fixed effects, serial error correlation, and clustered or cross-sectionally dependent disturbances. `MacroEconometricModels.jl` unifies within fixed effects (`:fe`), Swamy–Arora random effects (`:re`), first differences (`:fd`), between (`:between`), and Mundlak correlated random effects (`:cre`) inside [`estimate_panel_reg`](@ref), alongside standalone high-dimensional fixed-effect residualization ([`absorb_fe`](@ref)) and six panel specification tests.

## Syntax

```julia
# Static linear panel estimation (FE, RE, FD, Between, CRE, HDFE, Prais–Winsten AR(1))
m = estimate_panel_reg(pd, depvar, indepvars;
                       model=:fe, twoway=false, absorb=Symbol[],
                       hdfe_tol=1e-8, hdfe_maxiter=1000, hdfe_accel=true,
                       collinearity=:omit, drop_singletons=true,
                       cov_type=:cluster, bandwidth=nothing,
                       pcse_unbalanced=:casewise, ar1=:none)

# Standalone Irons–Tuck alternating-projections fixed-effect absorption
res = absorb_fe(y, X, fe_groups;
                tol=default_abstol(T), max_iter=1000,
                accel=true, drop_singletons=true)

# Panel specification and residual diagnostic tests
test_hausman(m_fe, m_re)             # Consistency of RE against FE
test_breusch_pagan_lm(m_re)          # Presence of random-effects variance
test_fixed_effects(m_fe)             # Joint significance of entity fixed effects
test_pesaran_cd(m_fe)                # Cross-sectional error dependence
test_wooldridge_ar(m_fe)             # First-order serial correlation in FE residuals
test_modified_wald(m_fe)             # Groupwise heteroskedasticity in FE residuals
```

## Quick Start

```@setup static_panel
using MacroEconometricModels, DataFrames, LinearAlgebra, Random, Statistics
rng = Xoshiro(20260504)
pd_grun = load_example(:grunfeld)
```

Load the canonical Grunfeld corporate investment panel (`load_example(:grunfeld)`: 10 major US corporations observed annually from 1935 to 1954; [grunfeld1958](@cite)), fit one-way fixed effects and random effects, and display the within estimates with `report`:

```@example static_panel
m_fe = estimate_panel_reg(pd_grun, :invest, [:value, :capital];
                          model=:fe, cov_type=:cluster)
m_re = estimate_panel_reg(pd_grun, :invest, [:value, :capital];
                          model=:re, cov_type=:cluster)
report(m_fe)
```

Evaluate the classical Hausman specification test under homoskedastic covariance to compare fixed effects against random effects, and test for entity-level heterogeneity:

```@example static_panel
m_fe_ols = estimate_panel_reg(pd_grun, :invest, [:value, :capital];
                              model=:fe, cov_type=:ols)
m_re_ols = estimate_panel_reg(pd_grun, :invest, [:value, :capital];
                              model=:re, cov_type=:ols)
report(test_hausman(m_fe_ols, m_re_ols))
report(test_fixed_effects(m_fe))
```

## Model Specification

The static linear error-components model relates an outcome ``y_{it}`` to ``k`` time-varying or time-invariant covariates ``x_{it}`` across entities ``i = 1, \dots, N`` and periods ``t = 1, \dots, T_i`` ([baltagi2021](@cite); [wooldridge2010](@cite)):

```math
y_{it} = x_{it}'\beta + \alpha_i + \gamma_t + \varepsilon_{it}, \qquad
\mathbb{E}[\varepsilon_{it} \mid X_i, \alpha_i, \gamma_t] = 0
```

where:
- ``y_{it}`` is the scalar dependent variable for unit ``i`` at period ``t``.
- ``x_{it} \in \mathbb{R}^k`` is the vector of observed regressors with common slope vector ``\beta \in \mathbb{R}^k``.
- ``\alpha_i`` is the unobserved time-invariant entity effect, optionally accompanied by calendar-time fixed effects ``\gamma_t`` (`twoway=true`) or arbitrary multi-way categorical fixed effects ``\sum_{d=1}^{D} \delta_{d, g_d(i,t)}`` (`absorb`).
- ``\varepsilon_{it}`` is the idiosyncratic disturbance with variance ``\sigma_{\varepsilon}^2``, which may exhibit within-entity clustering, AR(1) serial correlation ``\varepsilon_{it} = \rho_i \varepsilon_{i,t-1} + \eta_{it}``, or cross-sectional dependence.

Identification differs across the five static estimators selected by `model`:
- **Fixed effects (`:fe`)**: allows arbitrary correlation ``\mathrm{Cov}(x_{it}, \alpha_i) \neq 0`` by projecting out ``\alpha_i`` (and any absorbed categorical dimensions) via within-group demeaning; time-invariant regressors are absorbed and omitted.
- **Random effects (`:re`)**: assumes orthogonality ``\mathbb{E}[\alpha_i \mid X_i] = 0`` with ``\mathrm{Var}(\alpha_i) = \sigma_u^2``, achieving generalized least squares efficiency through Swamy–Arora quasi-demeaning.
- **First differences (`:fd`)**: eliminates ``\alpha_i`` by differencing adjacent periods ``\Delta y_{it} = \Delta x_{it}'\beta + \Delta \varepsilon_{it}``, which is more efficient than `:fe` when ``\varepsilon_{it}`` is close to a random walk.
- **Between (`:between`)**: regresses entity time means ``\bar{y}_i`` on ``\bar{x}_i`` across the ``N`` cross-sectional units, recovering long-run cross-sectional slopes under random-effects orthogonality.
- **Correlated random effects (`:cre`)**: augments random effects with entity-level regressor means ``\bar{x}_i`` ([mundlak1978](@cite)), matching fixed-effects slopes on time-varying regressors while permitting estimation of time-invariant covariates.

## Empirical Usage

### Cross-Country Output Panel

Estimate a two-way fixed-effects aggregate production function on the Penn World Table 10.01 OECD panel (`load_example(:pwt)`: 38 OECD countries over 1950–2023; [feenstra_etal2015](@cite)), regressing log real GDP per worker on log capital per worker, human capital, and the investment share while controlling for both country and year fixed effects:

```@example static_panel
pwt = load_example(:pwt)
df_pwt = DataFrame(pwt.data, pwt.varnames)
df_pwt.country = pwt.group_names[pwt.group_id]
df_pwt.year = pwt.time_id
mask = .!isnan.(df_pwt.rgdpna) .& .!isnan.(df_pwt.rnna) .&
       .!isnan.(df_pwt.emp) .& .!isnan.(df_pwt.hc) .& .!isnan.(df_pwt.csh_i) .&
       (df_pwt.rgdpna .> 0) .& (df_pwt.rnna .> 0) .& (df_pwt.emp .> 0)
df_prod = df_pwt[mask, [:country, :year]]
df_prod.ln_y = log.(df_pwt.rgdpna[mask] ./ df_pwt.emp[mask])
df_prod.ln_k = log.(df_pwt.rnna[mask] ./ df_pwt.emp[mask])
df_prod.hc = df_pwt.hc[mask]
df_prod.csh_i = df_pwt.csh_i[mask]

pd_prod = xtset(df_prod, :country, :year)
m_twfe = estimate_panel_reg(pd_prod, :ln_y, [:ln_k, :hc, :csh_i];
                            model=:fe, twoway=true, cov_type=:twoway)
report(m_twfe)
```

With two-way country and year fixed effects and Cameron–Gelbach–Miller two-way clustered standard errors ([cameron_gelbach_miller2011](@cite)), the within-country elasticity of output per worker with respect to capital per worker lies near standard Cobb–Douglas shares while controlling for common OECD productivity trends. Calling `plot_result(m_twfe)` produces a coefficient-interval chart of the estimated panel slopes:

![Panel fixed-effects coefficient estimates for Penn World Table output per capita](../assets/plots/panel_reg_coef.svg)
![Panel fixed-effects coefficient estimates for Penn World Table output per capita (dark)](../assets/plots/panel_reg_coef_dark.svg)

### Correlated Random Effects

Compare Mundlak correlated random effects (`:cre`), first differences (`:fd`), and the between estimator (`:between` with `cov_type=:ols`) on the Grunfeld investment panel:

```@example static_panel
m_cre = estimate_panel_reg(pd_grun, :invest, [:value, :capital];
                           model=:cre, cov_type=:cluster)
m_fd  = estimate_panel_reg(pd_grun, :invest, [:value, :capital];
                           model=:fd, cov_type=:cluster)
m_be  = estimate_panel_reg(pd_grun, :invest, [:value, :capital];
                           model=:between, cov_type=:ols)
report(m_cre)
report(m_fd)
```

In the `:cre` output, the within slopes on `value` and `capital` match the fixed-effects coefficients while the coefficients on `mean_value` and `mean_capital` test directly for correlation between firm fixed effects and regressors ([mundlak1978](@cite)).

### Multi-Way Fixed-Effect Absorption

For non-nested multi-way categorical fixed effects (such as country, year, and macro-region), pass `absorb` under `model=:fe` to residualize variables via Irons–Tuck-accelerated alternating projections without forming dummy matrices. Standalone [`absorb_fe`](@ref) returns residualized `(y, X)` vectors directly for custom second-stage regressions:

```@example static_panel
df_hdfe = copy(df_prod)
df_hdfe.bloc = Float64.(mod.(pd_prod.group_id .- 1, 4) .+ 1)
pd_hdfe = xtset(df_hdfe, :country, :year)

m_hdfe = estimate_panel_reg(pd_hdfe, :ln_y, [:ln_k, :hc, :csh_i];
                            model=:fe, absorb=[:entity, :time, :bloc],
                            cov_type=:twoway)
report(m_hdfe)

abs_res = absorb_fe(df_hdfe.ln_y, hcat(df_hdfe.ln_k, df_hdfe.hc, df_hdfe.csh_i),
                    [pd_hdfe.group_id, pd_hdfe.time_id])
m_abs = estimate_reg(abs_res.y, abs_res.X; cov_type=:cluster,
                     clusters=pd_hdfe.group_id[abs_res.keep_mask],
                     varnames=["ln_k", "hc", "csh_i"])
report(m_abs)
```

### Serial Correlation Adjustment

When panel time dimensions exceed the cross-section (``T > N``), apply Prais–Winsten AR(1) feasible GLS (`ar1=:common` or `:panel_specific`; [prais_winsten1954](@cite)) combined with Beck–Katz panel-corrected standard errors (`cov_type=:pcse`; [beck_katz1995](@cite)) or Driscoll–Kraay spatial-temporal HAC covariance (`cov_type=:driscoll_kraay`; [driscoll_kraay1998](@cite)):

```@example static_panel
m_pw = estimate_panel_reg(pd_grun, :invest, [:value, :capital];
                          model=:fe, ar1=:common, cov_type=:pcse)
m_dk = estimate_panel_reg(pd_grun, :invest, [:value, :capital];
                          model=:fe, cov_type=:driscoll_kraay)
report(m_pw)
report(m_dk)
```

### Specification Diagnostics

Screen for random-effects variance ([breusch_pagan1980](@cite)), cross-sectional error dependence ([pesaran2007](@cite)), idiosyncratic AR(1) serial correlation ([wooldridge2010](@cite)), and groupwise heteroskedasticity ([greene2018](@cite)):

```@example static_panel
report(test_breusch_pagan_lm(m_re))
report(test_pesaran_cd(m_fe))
report(test_wooldridge_ar(m_fe))
report(test_modified_wald(m_fe))
```

## Options

### `estimate_panel_reg` Static Keywords

| Keyword | Type | Default | Description |
|:--------|:-----|:--------|:------------|
| `model` | `Symbol` | `:fe` | Static estimator: `:fe`, `:re`, `:fd`, `:between`, or `:cre` (dynamic `:ab` and `:bb` documented in [Dynamic Panel GMM](@ref dynamic_panel_gmm)). |
| `twoway` | `Bool` | `false` | Add calendar-time fixed effects under `model=:fe` via alternating projections (exact on unbalanced panels). |
| `absorb` | `AbstractVector` | `Symbol[]` | Multi-way categorical dimensions absorbed under `model=:fe` (`:entity`, `:time`, `:cohort`, or panel column names); mutually exclusive with `twoway=true`. |
| `hdfe_tol` | `Real` | `1e-8` | Relative step convergence tolerance for HDFE alternating projections. |
| `hdfe_maxiter` | `Int` | `1000` | Maximum alternating-projections iterations for HDFE absorption. |
| `hdfe_accel` | `Bool` | `true` | Enable Irons–Tuck acceleration with monotone norm safeguard. |
| `collinearity` | `Symbol` | `:omit` | Handling of collinear regressors after demeaning: `:omit` or `:error`. |
| `drop_singletons` | `Bool` | `true` | Iteratively remove singleton fixed-effect observations prior to HDFE estimation. |
| `cov_type` | `Symbol` | `:cluster` | Covariance estimator: `:ols`, `:cluster`, `:twoway`, `:driscoll_kraay`, or `:pcse`. |
| `bandwidth` | `Union{Nothing,Int}` | `nothing` | Lag truncation for `:driscoll_kraay` (`nothing` selects automatic bandwidth). |
| `pcse_unbalanced` | `Symbol` | `:casewise` | Contemporaneous error covariance method for unbalanced `:pcse` panels: `:casewise` or `:pairwise`. |
| `ar1` | `Symbol` | `:none` | Prais–Winsten AR(1) FGLS correction: `:none`, `:common`, or `:panel_specific` (`:fe`, `:re`, `:cre`). |

### `absorb_fe` Keywords

| Keyword | Type | Default | Description |
|:--------|:-----|:--------|:------------|
| `tol` | `Real` | `default_abstol(T)` | Convergence tolerance on the standardized projection residual norm. |
| `max_iter` | `Int` | `1000` | Maximum alternating-projections iterations. |
| `accel` | `Bool` | `true` | Enable Irons–Tuck acceleration with norm-decreasing merit guard. |
| `drop_singletons` | `Bool` | `true` | Iteratively prune singleton groups across all fixed-effect dimensions. |

## Stored Results

`PanelRegModel{T}` implements `StatsAPI.RegressionModel` (`coef`, `vcov`, `stderror`, `confint`, `residuals`, `predict`, `nobs`, `dof`, `dof_residual`, `loglikelihood`, `aic`, `bic`, `r2`, `islinear`) with default 90% confidence intervals (`DEFAULT_CI_MICRO`), plus `report` and `plot_result`. `PanelTestResult{T}` subtypes `StatsAPI.HypothesisTest` and supports `report`.

| Struct | Key Fields | Description |
|:-------|:-----------|:------------|
| `PanelRegModel{T}` | `beta`, `vcov_mat`, `residuals`, `fitted`, `y`, `X` | Coefficient estimates, covariance matrix, residuals, fitted values, and design arrays. |
| `PanelRegModel{T}` | `r2_within`, `r2_between`, `r2_overall`, `f_stat`, `f_pval` | Within, between, and overall ``R^2`` decompositions and joint Wald ``F``-test. |
| `PanelRegModel{T}` | `sigma_u`, `sigma_e`, `rho`, `theta`, `group_effects` | Variance components (``\hat{\sigma}_u, \hat{\sigma}_\varepsilon, \hat{\rho}``), Swamy–Arora ``\hat{\theta}``, and estimated ``\hat{\alpha}_i``. |
| `PanelRegModel{T}` | `hdfe`, `ar1_rho`, `omitted`, `twoway`, `cov_type`, `method` | HDFE convergence and mobility-group diagnostics, Prais–Winsten ``\hat{\rho}``, and collinearity flags. |
| `PanelTestResult{T}` | `test_name`, `statistic`, `pvalue`, `df`, `description` | Test identifier, test statistic, tail probability, degrees of freedom, and summary note. |

Standalone `absorb_fe` returns a `NamedTuple` containing residualized `y` and `X`, exact `n_absorbed` rank count, per-dimension `n_levels`, connected-component `n_components`, `marginal` degrees of freedom, `converged`, `iterations`, `sweeps`, `change`, `keep_mask`, and `n_singletons_dropped`.

## Methodology

### Within Transformation

For one-way fixed effects, subtracting entity time means ``\bar{y}_i = T_i^{-1}\sum_t y_{it}`` and ``\bar{x}_i = T_i^{-1}\sum_t x_{it}`` eliminates ``\alpha_i`` exactly; under Swamy–Arora random effects, quasi-demeaning weights each unit by ``\hat{\theta}_i`` ([baltagi2021](@cite)):

```math
\hat{\beta}_{\mathrm{FE}} = \left(\sum_{i=1}^{N}\sum_{t=1}^{T_i} \tilde{x}_{it}\tilde{x}_{it}'\right)^{-1}
\left(\sum_{i=1}^{N}\sum_{t=1}^{T_i} \tilde{x}_{it}\tilde{y}_{it}\right), \qquad
\hat{\theta}_i = 1 - \sqrt{\frac{\hat{\sigma}_{\varepsilon}^2}{T_i \hat{\sigma}_u^2 + \hat{\sigma}_{\varepsilon}^2}}
```

where:
- ``\tilde{y}_{it} = y_{it} - \bar{y}_i`` and ``\tilde{x}_{it} = x_{it} - \bar{x}_i`` are within-demeaned observations.
- ``\hat{\sigma}_{\varepsilon}^2`` is the within residual variance adjusted for absorbed fixed-effect degrees of freedom.
- ``\hat{\sigma}_u^2 = \max(\hat{\sigma}_{\mathrm{between}}^2 - \hat{\sigma}_{\varepsilon}^2 / \bar{T}_h, 0)`` is the Swamy–Arora between-entity variance component using harmonic mean panel length ``\bar{T}_h``.
- ``\hat{\theta}_i \in [0, 1]`` interpolates continuously between pooled OLS (``\hat{\theta}_i = 0``) and within FE (``\hat{\theta}_i \to 1``).

### Alternating Projections

When `twoway=true` or `absorb` specifies ``D \ge 2`` categorical dimensions, the additive two-way demean identity is exact only on balanced panels. `absorb_fe` computes the exact orthogonal projection ``M = I - D(D'D)^{-}D'`` without forming dummy matrices by cycling single-dimension demeaning operators ``M_D \cdots M_1`` (Guimarães and Portugal 2010; Correia 2016) with Irons–Tuck acceleration guarded by a monotone ``L_2`` norm check. Exact absorbed degrees of freedom are computed from bipartite connected-component (mobility-group) counts, and cluster-robust degrees of freedom charge only fixed-effect dimensions not nested within the cluster variable.

### Specification Statistics

The generalized Hausman statistic contrasts a consistent estimator against an estimator efficient under the null, while Pesaran's CD statistic aggregates standardized pairwise residual correlations across entities ([pesaran2007](@cite)):

```math
H = (\hat{\beta}_{\mathrm{FE}} - \hat{\beta}_{\mathrm{RE}})'
\left(\widehat{V}_{\mathrm{FE}} - \widehat{V}_{\mathrm{RE}}\right)^{+}
(\hat{\beta}_{\mathrm{FE}} - \hat{\beta}_{\mathrm{RE}}) \;\xrightarrow{d}\; \chi^2_r,
\qquad
\mathrm{CD} = \sqrt{\frac{2}{N(N-1)}} \sum_{i=1}^{N-1}\sum_{j=i+1}^{N} \sqrt{T_{ij}}\,\hat{\rho}_{ij} \;\xrightarrow{d}\; \mathcal{N}(0, 1)
```

where:
- ``(\widehat{V}_{\mathrm{FE}} - \widehat{V}_{\mathrm{RE}})^{+}`` is the Moore–Penrose pseudoinverse of rank ``r``.
- ``\hat{\rho}_{ij}`` is the sample residual correlation between units ``i`` and ``j`` over their ``T_{ij}`` overlapping periods.

### Error Diagnostics

- `ArgumentError`: thrown for unrecognized `model`, `cov_type`, `collinearity`, `pcse_unbalanced`, or `ar1` symbols; passing `absorb` with `model != :fe` or simultaneously with `twoway=true`; duplicate or unknown variable/absorption names; `NaN` values inside fixed-effect grouping columns; or calling `test_fixed_effects`, `test_wooldridge_ar`, or `test_modified_wald` on a non-FE model (or `test_breusch_pagan_lm` on a non-RE model).
- Non-convergence or rank-deficiency diagnostics: `estimate_panel_reg` warns if `cov_type=:pcse` has fewer common periods than entities (``T < N``), if `model=:between` is passed a non-`:ols` `cov_type`, or if `absorb_fe` hits `hdfe_maxiter` without reaching `hdfe_tol`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Panel Instrumental Variables](@ref panel_iv), [Dynamic Panel GMM](@ref dynamic_panel_gmm), [Pooled Mean Group Models](@ref pooled_mean_group), [Panel Binary Choice Models](@ref panel_binary_choice), [Linear OLS and WLS Regression](@ref ols_wls), [Regression Econometrics API](@ref api_regression), [API Reference](@ref api_page).
