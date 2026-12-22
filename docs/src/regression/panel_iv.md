# [Panel Instrumental Variables](@id panel_iv)

Panel instrumental-variables estimation addresses endogeneity of time-varying or time-invariant regressors in the presence of unobserved unit heterogeneity. `MacroEconometricModels.jl` implements Fixed-Effects 2SLS (`:fe`), Baltagi Error-Components 2SLS (`:re`), First-Difference IV (`:fd`), and the Hausman–Taylor estimator (`:hausman_taylor`) through [`estimate_panel_iv`](@ref), paired with weak-instrument diagnostics and Anderson–Rubin weak-IV-robust inference ([`test_anderson_rubin`](@ref), [`anderson_rubin_ci`](@ref)).

## Syntax

```julia
# Panel IV estimation (FE-IV, EC2SLS, FD-IV, Hausman–Taylor)
m = estimate_panel_iv(pd, depvar, exog, endog, instruments=Symbol[];
                      model=:fe, cov_type=:cluster,
                      time_invariant_exog=Symbol[],
                      time_invariant_endog=Symbol[])

# Weak-instrument-robust Anderson–Rubin test and confidence set
ar_test = test_anderson_rubin(m, beta0; cov_type=nothing, clusters=nothing)
ar_ci   = anderson_rubin_ci(m; conf_level=0.90, n_grid=1001, span=20,
                            grid=nothing, cov_type=nothing, clusters=nothing)
```

## Quick Start

```@setup panel_iv
using MacroEconometricModels, LinearAlgebra, Statistics
nls = load_example(:nls_wages)
```

Estimate an overidentified fixed-effects IV wage equation (`model=:fe`) on the balanced BLS National Longitudinal Survey of Young Women panel (`320` workers across `6` waves, 1980–1988; [bls_nls_yw](@cite)), instrumenting employer tenure (`tenure`) with respondent age (`age`) and total labor-market experience (`exper`):

```@example panel_iv
m_feiv = estimate_panel_iv(nls, :lwage, [:union, :south, :married], [:tenure],
                           [:age, :exper]; model=:fe, cov_type=:cluster)
report(m_feiv)
```

Test ``H_0: \beta_{\mathrm{tenure}} = 0.05`` with the worker-clustered Anderson–Rubin statistic and invert the test to compute the weak-IV-robust confidence set:

```@example panel_iv
ar_t = test_anderson_rubin(m_feiv, 0.05; clusters=m_feiv.data.group_id)
ar_s = anderson_rubin_ci(m_feiv; clusters=m_feiv.data.group_id)
report(ar_t)
report(ar_s)
```

## Model Specification

Consider a linear structural panel equation containing time-varying exogenous regressors ``X_{1,it}``, time-varying endogenous regressors ``X_{2,it}``, time-invariant exogenous variables ``W_{1,i}``, and time-invariant endogenous variables ``W_{2,i}`` ([baltagi2021](@cite); [hausman_taylor1981](@cite)):

```math
y_{it} = X_{1,it}'\beta_1 + X_{2,it}'\beta_2 + W_{1,i}'\gamma_1 + W_{2,i}'\gamma_2 + \alpha_i + \varepsilon_{it}
```

where:
- ``y_{it}`` is the outcome for unit ``i = 1, \dots, N`` in period ``t = 1, \dots, T_i``.
- ``X_{1,it} \in \mathbb{R}^{k_1}`` and ``W_{1,i} \in \mathbb{R}^{g_1}`` are exogenous regressors orthogonal to ``\varepsilon_{it}`` (and, under `:re` or `:hausman_taylor`, orthogonal to ``\alpha_i``).
- ``X_{2,it} \in \mathbb{R}^{k_2}`` is correlated with ``\varepsilon_{it}`` (and possibly ``\alpha_i``), requiring excluded time-varying instruments ``Z_{it} \in \mathbb{R}^{m}`` satisfying ``\mathbb{E}[Z_{it}\varepsilon_{it} \mid \alpha_i] = 0`` with ``m \ge k_2`` for `:fe`, `:re`, and `:fd`.
- ``W_{2,i} \in \mathbb{R}^{g_2}`` is time-invariant and correlated with ``\alpha_i`` (such as schooling correlated with unobserved individual ability), identified in Hausman–Taylor estimation without external instruments provided ``k_1 \ge g_2``.

Each panel IV estimator applies a transformation to control for ``\alpha_i`` prior to two-stage least squares:
- **FE-IV (`:fe`)**: within-demeans ``(y, X, Z)`` before 2SLS, allowing arbitrary correlation between ``\alpha_i`` and all regressors and instruments.
- **EC2SLS (`:re`)**: applies Swamy–Arora quasi-demeaning and instruments the transformed design using both within deviations ``\tilde{Z}_{it}`` and between means ``\bar{Z}_i`` (Baltagi 1981; [baltagi2021](@cite)).
- **FD-IV (`:fd`)**: first-differences ``(y, X, Z)`` before 2SLS, consistent under sequential exogeneity when idiosyncratic shocks are persistent.
- **Hausman–Taylor (`:hausman_taylor`)**: exploits within-unit deviations ``\tilde{X}_{1,it}``, ``\tilde{X}_{2,it}`` alongside entity means ``\bar{X}_{1,i}`` and ``W_{1,i}`` as internal instruments in a random-effects GLS-IV step ([hausman_taylor1981](@cite)).

## Empirical Usage

### Comparing Panel IV Estimators

Compare Baltagi's EC2SLS (`model=:re`), which combines within and between variation under orthogonality of entity effects ``\alpha_i`` using `age` to instrument `tenure`, against first-difference IV (`model=:fd`), which removes ``\alpha_i`` by differencing consecutive survey waves and uses `exper` because wave-to-wave changes in `age` advance almost uniformly across respondents on `:nls_wages`:

```@example panel_iv
m_reiv = estimate_panel_iv(nls, :lwage, [:union, :south, :married], [:tenure],
                           [:age]; model=:re, cov_type=:cluster)
m_fdiv = estimate_panel_iv(nls, :lwage, [:union, :south, :married], [:tenure],
                           [:exper]; model=:fd, cov_type=:cluster)
report(m_reiv)
report(m_fdiv)
```

All three estimators recover a positive tenure return alongside a union wage premium and negative Southern regional differential. Every `PanelIVModel` table reports the excluded-instrument partial first-stage ``F``-statistic, Cragg–Donald ``F``, Kleibergen–Paap ``rk`` Wald ``F``, Stock–Yogo 10% maximal-bias critical value ([staiger_stock1997](@cite)), and the Sargan or entity-clustered Hansen ``J`` overidentification test.

### Hausman–Taylor Estimation of Time-Invariant Returns

In longitudinal wage equations, within fixed effects absorb time-invariant completed schooling (`educ`), while standard random effects suffer from ability bias when schooling correlates with unobserved worker heterogeneity ``\alpha_i``. Following [hausman_taylor1981](@citet), classify time-varying `exper`, `hours`, `south`, and `married` as exogenous (`X_1`), time-varying `tenure` and `union` as endogenous (`X_2`), demographic indicator `black` as time-invariant exogenous (`W_1`), and `educ` as time-invariant endogenous (`W_2`):

```@example panel_iv
m_ht = estimate_panel_iv(nls, :lwage,
                         [:exper, :hours, :south, :married],
                         [:tenure, :union];
                         model=:hausman_taylor,
                         time_invariant_exog=[:black],
                         time_invariant_endog=[:educ],
                         cov_type=:cluster)
report(m_ht)
```

Because four time-varying exogenous regressors (`k_1 = 4`) exceed the single time-invariant endogenous variable (`g_2 = 1`), the Hausman–Taylor order condition is satisfied with strong internal instruments (first-stage ``F > 10``) and identifies a positive, economically plausible return to schooling without external instruments.

### Anderson–Rubin Confidence Sets Across Specifications

To assess sensitivity to the exclusion restriction and overidentification, compare the worker-clustered Anderson–Rubin test of ``H_0: \beta_{\mathrm{tenure}} = 0.0`` and inverted confidence set ([anderson_rubin1949](@cite)) for the just-identified FE-IV model (`instruments=[:age]`) against the overidentified specification (`instruments=[:age, :exper]`):

```@example panel_iv
m_feiv_just = estimate_panel_iv(nls, :lwage, [:union, :south, :married], [:tenure],
                                [:age]; model=:fe, cov_type=:cluster)
ar_zero = test_anderson_rubin(m_feiv_just, 0.0; clusters=m_feiv_just.data.group_id)
ar_ci_just = anderson_rubin_ci(m_feiv_just; clusters=m_feiv_just.data.group_id)
report(ar_zero)
report(ar_ci_just)
```

Both the just-identified and overidentified Anderson–Rubin sets exclude zero cleanly and closely track the 2SLS Wald interval because `age` and `exper` provide strong within-worker variation in tenure.

## Options

### `estimate_panel_iv` Keywords

| Keyword | Type | Default | Description |
|:--------|:-----|:--------|:------------|
| `model` | `Symbol` | `:fe` | Panel IV estimator: `:fe` (FE-IV), `:re` (EC2SLS), `:fd` (FD-IV), or `:hausman_taylor`. |
| `cov_type` | `Symbol` | `:cluster` | Covariance estimator: `:ols`, `:cluster`, `:twoway`, or `:driscoll_kraay`. |
| `time_invariant_exog` | `AbstractVector` | `Symbol[]` | Time-invariant exogenous variables ``W_{1,i}`` (`model=:hausman_taylor` only). |
| `time_invariant_endog` | `AbstractVector` | `Symbol[]` | Time-invariant endogenous variables ``W_{2,i}`` (`model=:hausman_taylor` only). |

### Anderson–Rubin Inference Keywords

| Keyword | Type | Default | Description |
|:--------|:-----|:--------|:------------|
| `cov_type` | `Union{Nothing,Symbol}` | `nothing` | Covariance type (`:ols`, `:hc0`–`:hc3`, or `:cluster`); `nothing` inherits from the model. |
| `clusters` | `Union{Nothing,AbstractVector}` | `nothing` | Cluster identifier vector required when `cov_type=:cluster`. |
| `conf_level` | `Real` | `0.90` | Nominal coverage probability for `anderson_rubin_ci` (`DEFAULT_CI_MICRO`). |
| `n_grid` | `Int` | `1001` | Number of grid points searched by `anderson_rubin_ci`. |
| `span` | `Real` | `20` | Half-width of the default search interval in multiples of the 2SLS standard error. |
| `grid` | `Union{Nothing,AbstractVector}` | `nothing` | Explicit grid overriding `span` and `n_grid` in `anderson_rubin_ci`. |

## Stored Results

`PanelIVModel{T}` implements `StatsAPI.RegressionModel` (`coef`, `vcov`, `stderror`, `confint`, `residuals`, `predict`, `nobs`, `dof`, `dof_residual`, `r2`, `islinear`) with 90% default confidence intervals (`DEFAULT_CI_MICRO`), plus `report` and `plot_result`.

| Struct | Key Fields | Description |
|:-------|:-----------|:------------|
| `PanelIVModel{T}` | `beta`, `vcov_mat`, `residuals`, `fitted`, `y`, `X`, `Z` | 2SLS estimates, covariance, transformed data, and transformed instrument matrix. |
| `PanelIVModel{T}` | `r2_within`, `r2_between`, `r2_overall`, `sigma_u`, `sigma_e`, `rho` | Goodness-of-fit decompositions and random/idiosyncratic error standard deviations. |
| `PanelIVModel{T}` | `first_stage_f`, `cragg_donald_f`, `kleibergen_paap_f`, `stock_yogo_10pct` | Partial first-stage ``F``, Cragg–Donald ``F``, Kleibergen–Paap ``rk`` ``F``, and Stock–Yogo 10% critical value. |
| `PanelIVModel{T}` | `sargan_stat`, `sargan_pval`, `endog_names`, `instrument_names`, `method` | Overidentification test statistic and p-value, variable metadata, and estimator tag (`:fe_iv`, `:re_iv`, `:fd_iv`, `:hausman_taylor`). |
| `AndersonRubinTest{T}` | `beta0`, `statistic`, `p_value`, `df1`, `df2`, `distribution`, `cov_type` | Tested null vector, AR statistic, tail p-value, degrees of freedom, and reference distribution (`:F` or `:chisq`). |
| `AndersonRubinCI{T}` | `intervals`, `is_empty`, `is_whole_line`, `bounded`, `level`, `wald_lower`, `wald_upper` | Connected AR confidence set components, topology indicators, and 2SLS Wald comparison bounds. |

## Methodology

### Transformed Two-Stage Least Squares

Let ``\widetilde{y}, \widetilde{X}, \widetilde{Z}`` denote the panel-transformed outcome, regressor matrix, and full instrument matrix (within-demeaned for `:fe`, first-differenced for `:fd`, or Swamy–Arora quasi-demeaned with stacked ``[\tilde{Z}, \bar{Z}]`` instruments for `:re`). Panel 2SLS and the Sargan–Hansen overidentification test satisfy ([baltagi2021](@cite); [wooldridge2010](@cite)):

```math
\hat{\beta}_{\mathrm{IV}} = \left(\widetilde{X}' P_{\widetilde{Z}} \widetilde{X}\right)^{-1}
\widetilde{X}' P_{\widetilde{Z}} \widetilde{y}, \qquad
J = \hat{g}' \widehat{\Omega}^{-1} \hat{g} \;\xrightarrow{d}\; \chi^2_{m - k}
```

where:
- ``P_{\widetilde{Z}} = \widetilde{Z}(\widetilde{Z}'\widetilde{Z})^{-1}\widetilde{Z}'`` is the orthogonal projection onto the transformed instrument space.
- ``\hat{g} = \widetilde{Z}' \hat{e}`` is the sample moment vector constructed from transformed 2SLS residuals ``\hat{e} = \widetilde{y} - \widetilde{X}\hat{\beta}_{\mathrm{IV}}``.
- ``\widehat{\Omega} = \hat{\sigma}^2 \widetilde{Z}'\widetilde{Z}`` yields the homoskedastic Sargan statistic under `cov_type=:ols`, while ``\widehat{\Omega} = \sum_{g=1}^N (\widetilde{Z}_g'\hat{e}_g)(\widetilde{Z}_g'\hat{e}_g)'`` yields the entity-clustered Hansen ``J`` statistic under robust covariance types.

### Hausman–Taylor Variance Components

Hausman–Taylor estimation proceeds in three stages ([hausman_taylor1981](@cite)):
1. Estimate ``\hat{\beta}_{\mathrm{W}}`` on time-varying regressors ``[X_1, X_2]`` by within-FE to obtain consistent within residuals and ``\hat{\sigma}_{\varepsilon}^2``.
2. Regress the entity-averaged within residuals ``\bar{d}_i = \bar{y}_i - \bar{X}_i'\hat{\beta}_{\mathrm{W}}`` on ``[W_{1,i}, W_{2,i}]`` by 2SLS using ``[X_{1,it}, W_{1,i}]`` (via group means ``\bar{X}_{1,i}`` and ``W_{1,i}``) as instruments to recover ``\hat{\sigma}_u^2`` and quasi-demeaning weight ``\hat{\theta}_i``.
3. Perform 2SLS on the quasi-demeaned equation with instrument matrix ``[\tilde{X}_1, \tilde{X}_2, \bar{X}_1, W_1]``.

### Anderson–Rubin Weak-IV Inference

Under ``H_0: \beta_{\mathrm{endog}} = \beta_0``, the adjusted transformed outcome ``\tilde{y}(\beta_0) = \widetilde{y} - \widetilde{X}_{\mathrm{endog}}\beta_0`` is orthogonal to the excluded instruments regardless of first-stage instrument strength ([anderson_rubin1949](@cite)). Letting ``Z_{\perp}`` be an orthonormal basis for the excluded instruments after partialling out included exogenous regressors, `test_anderson_rubin` evaluates the Wald statistic for ``\gamma = 0`` in the auxiliary regression of ``\tilde{y}(\beta_0)`` on ``Z_{\perp}``, and `anderson_rubin_ci` inverts this test over a refined grid so unbounded, disjoint, or empty confidence sets are preserved faithfully.

### Error Diagnostics

- `ArgumentError`: thrown for unknown `model` or `cov_type` symbols; empty `instruments` or `endog` in `:fe`/`:re`/`:fd`; order-condition violations (fewer instruments than endogenous variables, or ``k_1 < g_2`` in Hausman–Taylor); missing column names; invoking `anderson_rubin_ci` on models with more than one endogenous regressor; or omitting `clusters` when `cov_type=:cluster` in `test_anderson_rubin`.
- Weak-instrument warning: `estimate_panel_iv` emits a diagnostic warning whenever `first_stage_f < 10` ([staiger_stock1997](@cite)).

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Static Linear Panel Models](@ref static_panel), [Dynamic Panel GMM](@ref dynamic_panel_gmm), [Instrumental Variables Regression](@ref instrumental_variables), [Generalized Method of Moments](@ref gmm), [Regression Econometrics API](@ref api_regression), [API Reference](@ref api_page).
