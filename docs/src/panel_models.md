# [Panel Regression Models](@id panel_models)

MacroEconometricModels.jl estimates static, dynamic, instrumental-variable, heterogeneous-slope, and binary-choice panel regressions from a single [`PanelData`](@ref data_containers) container. Static linear estimators (`:fe`, `:re`, `:fd`, `:between`, `:cre`) support multi-way high-dimensional fixed-effect absorption, Prais–Winsten AR(1) serial-correlation adjustments, and entity-clustered, two-way clustered, Driscoll–Kraay, or panel-corrected standard errors. Dynamic short-horizon panels use Arellano–Bond and Blundell–Bond two-step GMM with Windmeijer finite-sample corrections, while long-horizon dynamic panels support Pesaran–Shin–Smith Pooled Mean Group (PMG), Mean Group (MG), and Dynamic Fixed Effects (DFE). Panel IV covers FE-IV, EC2SLS, FD-IV, and Hausman–Taylor, and binary panel models cover pooled, conditional fixed-effects (Chamberlain), random-effects, and Mundlak CRE logit and probit.

## Syntax

```julia
# Static, HDFE, Prais–Winsten, and dynamic short-T linear panels
m = estimate_panel_reg(pd, depvar, indepvars;
                       model=:fe, twoway=false, absorb=Symbol[],
                       hdfe_tol=1e-8, hdfe_maxiter=1000, hdfe_accel=true,
                       collinearity=:omit, drop_singletons=true,
                       cov_type=:cluster, bandwidth=nothing,
                       pcse_unbalanced=:casewise, ar1=:none,
                       collapse=false, min_lag_endo=2, max_lag_endo=99,
                       pca_instruments=false, pca_max_components=0)

# Standalone alternating-projections HDFE residualization
res = absorb_fe(y, X, fe_groups; tol=default_abstol(T), max_iter=1000,
                accel=true, drop_singletons=true)

# Panel instrumental variables (FE-IV, EC2SLS, FD-IV, Hausman–Taylor)
m_iv = estimate_panel_iv(pd, depvar, exog, endog, instruments=Symbol[];
                         model=:fe, cov_type=:cluster,
                         time_invariant_exog=Symbol[],
                         time_invariant_endog=Symbol[])

# Dynamic heterogeneous macro panels (PMG / MG / DFE)
m_pmg = estimate_pmg(pd, depvar, x1, x2;
                     p=1, q=1, method=:pmg, trend=:constant,
                     max_iter=100, tol=default_abstol(T))

# Panel binary choice (logit & probit) and average marginal effects
m_plogit  = estimate_panel_logit(pd, depvar, indepvars;
                                 model=:pooled, cov_type=:cluster,
                                 max_iter=2000, tol=default_abstol(T), n_quadrature=12)
m_pprobit = estimate_panel_probit(pd, depvar, indepvars;
                                  model=:pooled, cov_type=:cluster,
                                  max_iter=200, tol=default_abstol(T), n_quadrature=12)
me = marginal_effects(m_plogit; conf_level=0.90, n_quadrature=12)

# Specification and residual diagnostic tests
test_hausman(m_fe, m_re)             # FE vs RE (or PMG vs MG via test_hausman(m_pmg, m_mg))
test_breusch_pagan_lm(m_re)          # Pooled OLS vs RE
test_fixed_effects(m_fe)             # Joint F-test of entity fixed effects
test_pesaran_cd(m_fe)                # Cross-sectional dependence
test_wooldridge_ar(m_fe)             # First-order serial correlation in FE residuals
test_modified_wald(m_fe)             # Groupwise heteroskedasticity in FE residuals
```

## Quick Start

```@setup panel_mod
using MacroEconometricModels, DataFrames, LinearAlgebra, Random, Statistics
rng = Xoshiro(20260503)
```

Simulate a correlated-effects panel, wrap the long `DataFrame` in `PanelData`, fit fixed-effects (`:fe`) and random-effects (`:re`) models, and run the Hausman test:

```@example panel_mod
N_qs, T_qs = 50, 12
id_qs = repeat(1:N_qs, inner=T_qs)
t_qs  = repeat(1:T_qs, outer=N_qs)
z1_qs = repeat(randn(rng, N_qs), inner=T_qs)
z2_qs = repeat(randn(rng, N_qs), inner=T_qs)
alpha_qs = 0.35 .* z1_qs .- 0.35 .* z2_qs .+ 0.7 .* repeat(randn(rng, N_qs), inner=T_qs)
x1_qs = z1_qs .+ randn(rng, N_qs * T_qs)
x2_qs = z2_qs .+ randn(rng, N_qs * T_qs)
y_qs  = alpha_qs .+ 1.2 .* x1_qs .- 0.7 .* x2_qs .+ 0.8 .* randn(rng, N_qs * T_qs)
df_qs = DataFrame(id=id_qs, time=t_qs, y=y_qs, x1=x1_qs, x2=x2_qs)
pd = PanelData(df_qs, :id, :time)

m_fe = estimate_panel_reg(pd, :y, [:x1, :x2]; model=:fe, cov_type=:cluster)
m_re = estimate_panel_reg(pd, :y, [:x1, :x2]; model=:re, cov_type=:cluster)
report(m_fe)
report(test_hausman(m_fe, m_re))
```

Because unobserved entity effects correlate with both regressors through `(z1_qs, z2_qs)`, the Hausman test rejects random-effects consistency and favors the within estimator. Calling `plot_result(m_fe)` renders a coefficient-interval chart of the estimated panel slopes (see [Visualization](@ref visualization)):

![Panel fixed-effects coefficient estimates for Penn World Table output per capita](assets/plots/panel_reg_coef.svg)
![Panel fixed-effects coefficient estimates for Penn World Table output per capita (dark)](assets/plots/panel_reg_coef_dark.svg)

## Specification & Usage

### Static Linear Panels, Multi-Way HDFE & Robust Covariance

`estimate_panel_reg` unifies five static panel estimators via `model`:

- `:fe` (within): removes entity fixed effects (`twoway=true` adds time effects via alternating projections so unbalanced panels remain exact).
- `:re` (Swamy–Arora GLS): quasi-demeans by the estimated variance-component weight `theta` [baltagi2021](@cite).
- `:fd` (first differences): removes entity effects by differencing consecutive periods.
- `:between`: OLS on entity time means; estimates cross-sectional long-run relationships.
- `:cre` (Mundlak correlated random effects): augments RE with entity regressor means so within slopes match FE while retaining time-invariant regressors [mundlak1978](@cite).

For non-nested multi-way fixed effects (such as entity, time, and region), pass `absorb=[:entity, :time, :region]` under `model=:fe` without forming dummy matrices. `absorb` uses Irons–Tuck-accelerated alternating projections, drops singleton groups iteratively when `drop_singletons=true`, and computes exact degrees of freedom via connected-component graph counts. Use `ar1=:common` or `ar1=:panel_specific` for Prais–Winsten AR(1) feasible GLS [prais_winsten1954](@cite), and choose `cov_type` among `:ols`, `:cluster`, `:twoway` [cameron_gelbach_miller2011](@cite), `:driscoll_kraay` [driscoll_kraay1998](@cite), or `:pcse` [beck_katz1995](@cite). When the number of clusters is small, `wild_cluster_bootstrap(m_fe, :x1)` provides finite-sample cluster inference on FE and HDFE models (see [Linear, IV, Quantile, Penalized & System Regression](@ref linear_iv_systems)).

```@example panel_mod
df_hdfe = copy(df_qs)
df_hdfe.region = Float64.(mod.(df_hdfe.id .- 1, 5) .+ 1)
pd_hdfe = PanelData(df_hdfe, :id, :time)

m_hdfe = estimate_panel_reg(pd_hdfe, :y, [:x1, :x2];
                            model=:fe, absorb=[:entity, :time, :region],
                            cov_type=:twoway)
m_cre  = estimate_panel_reg(pd, :y, [:x1, :x2]; model=:cre, cov_type=:cluster)
m_dk   = estimate_panel_reg(pd, :y, [:x1, :x2]; model=:fe, cov_type=:driscoll_kraay)

# Macro panel (T > N) for Prais–Winsten AR(1) FGLS with Beck–Katz PCSE
mac = dgp_panel(rng; N=8, T=24, beta=[1.0, -0.5], rho_ar=0.4,
                sigma_u=0.8, sigma_e=0.7)
m_pw = estimate_panel_reg(PanelData(mac.df, :id, :time), :y, [:x1, :x2];
                          model=:fe, ar1=:common, cov_type=:pcse)
report(m_hdfe)
```

For custom two-step or nonlinear workflows that only need multi-way residualized arrays, call `absorb_fe(y, X, fe_groups)` directly; it returns residualized `(y, X)`, `n_absorbed`, `n_components`, `n_singletons_dropped`, and convergence diagnostics.

### Dynamic Panels: Arellano–Bond, Blundell–Bond & PMG / MG / DFE

Short-horizon dynamic panels with lagged dependent variables suffer from Nickell bias under within-FE. `estimate_panel_reg` implements two-step Difference GMM (`model=:ab`, [arellano_bond1991](@cite)) and System GMM (`model=:bb`, [blundell_bond1998](@cite)) with Windmeijer finite-sample standard errors [windmeijer2005](@cite), storing Arellano–Bond AR(1)/AR(2) autocorrelation tests and the Hansen J test in `m.dynamic_diagnostics`. Always guard against instrument proliferation when the number of instruments approaches or exceeds the group count by enabling `collapse=true`, bounding `max_lag_endo`, or using `pca_instruments=true`. For multivariate panel VARs, see [VECM & Panel VAR](@ref vecm_pvar).

```@example panel_mod
dyn = dgp_panel(rng; N=40, T=8, beta=[0.8], dynamic_rho=0.5,
                sigma_u=0.8, sigma_e=0.7)
pd_dyn = PanelData(dyn.df, :id, :time)
m_bb = estimate_panel_reg(pd_dyn, :y, [:x1]; model=:bb,
                          collapse=true, max_lag_endo=4)
report(m_bb)
```

When both cross-sectional and time dimensions are moderate to large, `estimate_pmg` fits a dynamic heterogeneous-panel ARDL in conditional error-correction form [pesaran_shin_smith1999](@cite), [pesaran_smith1995](@cite), [blackburne_frank2007](@cite):

- `method=:pmg`: constrains the long-run cointegrating vector to be common across units while allowing heterogeneous adjustment speeds, short-run dynamics, and error variances.
- `method=:mg`: estimates an unrestricted ARDL per unit and averages long-run and short-run parameters across groups.
- `method=:dfe`: pools both long-run and short-run slopes with entity fixed effects and entity-clustered standard errors.

Compare `:pmg` against `:mg` with `test_hausman(m_pmg, m_mg)` to test long-run slope homogeneity. For single-series ARDL bounds tests and panel FMOLS/DOLS cointegrating regressions (`estimate_panel_cointreg`), see [ARDL, MIDAS & Cointegrating Regression](@ref ardl_midas_cointreg).

```@example panel_mod
pmg_sim = dgp_pmg(rng; theta=1.5, N=12, T=28, homogeneous=true)
df_pmg = DataFrame(id=pmg_sim.id, t=repeat(1:28, outer=12),
                   y=pmg_sim.Y, x=pmg_sim.X)
pd_pmg = PanelData(df_pmg, :id, :t)

m_pmg = estimate_pmg(pd_pmg, :y, :x; p=1, q=1, method=:pmg)
m_mg  = estimate_pmg(pd_pmg, :y, :x; p=1, q=1, method=:mg)
report(m_pmg)
report(test_hausman(m_pmg, m_mg))
```

### Panel Instrumental Variables & Hausman–Taylor

`estimate_panel_iv` addresses time-varying regressor endogeneity across four estimators: FE-IV (`model=:fe`), Baltagi EC2SLS (`model=:re`), FD-IV (`model=:fd`), and Hausman–Taylor (`model=:hausman_taylor`, [hausman_taylor1981](@cite)). Every fit computes the partial first-stage F-statistic on the transformed design, Cragg–Donald and Kleibergen–Paap weak-instrument F-statistics, Stock–Yogo 10% critical values, and Sargan–Hansen overidentification statistics when overidentified. Hausman–Taylor identifies time-invariant endogenous regressors (`time_invariant_endog`) without external instruments by using within-entity deviations of time-varying exogenous regressors as instruments, requiring at least as many time-varying exogenous variables as time-invariant endogenous variables. Weak-IV-robust inference is available via `test_anderson_rubin(m_iv, beta0; clusters=m_iv.data.group_id)` and `anderson_rubin_ci` [anderson_rubin1949](@cite).

```@example panel_mod
N_iv, T_iv = 40, 10
n_iv = N_iv * T_iv
id_iv = repeat(1:N_iv, inner=T_iv)
t_iv  = repeat(1:T_iv, outer=N_iv)
alpha_iv = repeat(randn(rng, N_iv), inner=T_iv)
x_ex = randn(rng, n_iv)
z1   = randn(rng, n_iv)
z2   = randn(rng, n_iv)
eps_iv = randn(rng, n_iv)
x_en = 0.7 .* z1 .- 0.5 .* z2 .+ 0.6 .* eps_iv .+ 0.5 .* randn(rng, n_iv)
y_iv = alpha_iv .+ 1.0 .* x_ex .+ 1.5 .* x_en .+ eps_iv

pd_iv = PanelData(DataFrame(id=id_iv, t=t_iv, y=y_iv, x=x_ex,
                            x_en=x_en, z1=z1, z2=z2), :id, :t)
m_feiv = estimate_panel_iv(pd_iv, :y, [:x], [:x_en], [:z1, :z2];
                           model=:fe, cov_type=:cluster)
m_reiv = estimate_panel_iv(pd_iv, :y, [:x], [:x_en], [:z1, :z2];
                           model=:re, cov_type=:cluster)
report(m_feiv)
```

### Panel Binary Choice Models

`estimate_panel_logit` estimates binary panel outcomes via pooled logit (`:pooled`), Chamberlain conditional fixed-effects logit (`:fe`, [chamberlain1980](@cite)) using an exact log-space forward–backward dynamic program over within-entity outcome sums, random-effects logit (`:re`) via adaptive Gauss–Hermite quadrature with Louis observed-information covariance, and Mundlak correlated random effects (`:cre`, [wooldridge2010](@cite)). `estimate_panel_probit` supports `:pooled`, `:re`, and `:cre` (fixed-effects probit is omitted because no sufficient statistic eliminates the incidental parameters problem). Average marginal effects integrating over the random-effect distribution are computed with `marginal_effects`. For cross-sectional binary, ordered, multinomial, censored, and count models, see [Discrete Choice, Limited Dependent Variables & Count Models](@ref discrete_ldv).

```@example panel_mod
bin = dgp_panel(rng; N=40, T=6, beta=[0.9, -0.6], sigma_u=1.0, kind=:logit)
pd_bin = PanelData(bin.df, :id, :time)

m_plogit_fe = estimate_panel_logit(pd_bin, :y, [:x1, :x2]; model=:fe)
m_plogit_re = estimate_panel_logit(pd_bin, :y, [:x1, :x2];
                                   model=:re, n_quadrature=8)
m_pprobit   = estimate_panel_probit(pd_bin, :y, [:x1, :x2];
                                    model=:re, n_quadrature=8)
me_panel    = marginal_effects(m_plogit_re; n_quadrature=8)
report(m_plogit_fe)
report(me_panel)
```

### Panel Specification & Residual Diagnostics

Six specification tests return a [`PanelTestResult`](@ref panel_models) formatted by `report`:

- `test_hausman(fe, re)`: generalized-inverse Hausman test of RE consistency against FE (and `test_hausman(m_pmg, m_mg)` for long-run slope homogeneity in PMG/MG).
- `test_breusch_pagan_lm(re)`: Breusch–Pagan Lagrange multiplier test of zero random-effects variance against pooled OLS [breusch_pagan1980](@cite).
- `test_fixed_effects(fe)`: joint F-test that all entity fixed effects are zero [baltagi2021](@cite).
- `test_pesaran_cd(m)`: Pesaran CD test for cross-sectional error dependence [pesaran2007](@cite).
- `test_wooldridge_ar(fe)`: Wooldridge test for first-order serial correlation in idiosyncratic FE errors [wooldridge2010](@cite).
- `test_modified_wald(fe)`: Greene modified Wald test for groupwise heteroskedasticity in FE residuals [greene2018](@cite).

For panel unit-root and cointegration tests, see [Panel Unit Root & Cointegration Tests](@ref panel_tests). For staggered difference-in-differences and event-study panel estimators, see [Causal Inference & Treatment Effects](@ref causal_inference).

```@example panel_mod
report(test_breusch_pagan_lm(m_re))
report(test_pesaran_cd(m_fe))
report(test_wooldridge_ar(m_fe))
report(test_modified_wald(m_fe))
```

## Options

### `estimate_panel_reg` Keywords

| Keyword | Type | Default | Description |
|:--------|:-----|:--------|:------------|
| `model` | `Symbol` | `:fe` | `:fe`, `:re`, `:fd`, `:between`, `:cre`, `:ab`, or `:bb` |
| `twoway` | `Bool` | `false` | Add time fixed effects under `model=:fe` (exact on unbalanced panels) |
| `absorb` | `AbstractVector` | `Symbol[]` | Multi-way HDFE dimensions (`:entity`, `:time`, `:cohort`, or panel variable names) |
| `hdfe_tol` | `Real` | `1e-8` | Alternating-projections convergence tolerance |
| `hdfe_maxiter` | `Int` | `1000` | Maximum alternating-projections iterations |
| `hdfe_accel` | `Bool` | `true` | Enable Irons–Tuck acceleration with monotone norm guard |
| `collinearity` | `Symbol` | `:omit` | Handling of rank-deficient regressors after absorption |
| `drop_singletons` | `Bool` | `true` | Iteratively drop singleton fixed-effect observations |
| `cov_type` | `Symbol` | `:cluster` | `:ols`, `:cluster`, `:twoway`, `:driscoll_kraay`, or `:pcse` |
| `bandwidth` | `Union{Nothing,Int}` | `nothing` | Lag truncation for `:driscoll_kraay` (`nothing` uses automatic bandwidth) |
| `pcse_unbalanced` | `Symbol` | `:casewise` | Unbalanced-panel error covariance option for `:pcse` (`:casewise` or `:pairwise`) |
| `ar1` | `Symbol` | `:none` | Prais–Winsten AR(1) FGLS (`:none`, `:common`, or `:panel_specific`; FE/RE/CRE) |
| `collapse` | `Bool` | `false` | Collapse GMM instrument matrix (`:ab`/`:bb` only) |
| `min_lag_endo` | `Int` | `2` | Minimum lag depth for endogenous GMM instruments (`:ab`/`:bb`) |
| `max_lag_endo` | `Int` | `99` | Maximum lag depth for endogenous GMM instruments (`:ab`/`:bb`) |
| `pca_instruments` | `Bool` | `false` | Replace GMM instruments by leading principal components (`:ab`/`:bb`) |
| `pca_max_components` | `Int` | `0` | Cap on retained PCA instrument components (`0` = automatic) |

### `estimate_panel_iv`, `estimate_pmg` & Binary Panel Keywords

| Function | Keyword | Default | Description |
|:---------|:--------|:--------|:------------|
| `estimate_panel_iv` | `model` | `:fe` | `:fe` (FE-IV), `:re` (EC2SLS), `:fd` (FD-IV), or `:hausman_taylor` |
| `estimate_panel_iv` | `cov_type` | `:cluster` | `:ols`, `:cluster`, `:twoway`, or `:driscoll_kraay` |
| `estimate_panel_iv` | `time_invariant_exog` | `Symbol[]` | Time-invariant exogenous variables (Hausman–Taylor only) |
| `estimate_panel_iv` | `time_invariant_endog` | `Symbol[]` | Time-invariant endogenous variables (Hausman–Taylor only) |
| `estimate_pmg` | `p`, `q` | `1`, `1` | ARDL autoregressive (`p >= 1`) and distributed-lag (`q >= 0`) orders |
| `estimate_pmg` | `method` | `:pmg` | `:pmg` (Pooled Mean Group), `:mg` (Mean Group), or `:dfe` (Dynamic FE) |
| `estimate_pmg` | `trend` | `:constant` | Short-run deterministic component (`:none`, `:constant`, or `:trend`) |
| `estimate_pmg` | `max_iter` | `100` | Maximum outer coordinate-ascent iterations for `:pmg` |
| `estimate_panel_logit` / `probit` | `model` | `:pooled` | `:pooled`, `:fe` (logit only), `:re`, or `:cre` |
| `estimate_panel_logit` / `probit` | `n_quadrature` | `12` | Gauss–Hermite quadrature nodes for `:re` and `:cre` |

## Stored Results

All panel estimators implement the `StatsAPI` interface (`coef`, `vcov`, `stderror`, `confint`, `nobs`, `loglikelihood`, `report`). Linear, IV, and binary panel models default to 90% confidence intervals (`DEFAULT_CI_MICRO`), while `PMGModel` uses 68% macroeconomic intervals (`DEFAULT_CI_MACRO`); override via `confint(m; level=0.95)`. See [Reporting & Tables](@ref reporting_tables) and [API Reference](@ref api_page) for full field listings.

### `PanelRegModel{T}` & `PanelIVModel{T}`

| Field | Applies To | Description |
|:------|:-----------|:------------|
| `beta`, `vcov_mat` | Both | Estimated coefficient vector and covariance matrix |
| `residuals`, `fitted` | Both | Model residuals and fitted values |
| `r2_within`, `r2_between`, `r2_overall` | Both | Within, between, and overall R-squared decompositions |
| `sigma_u`, `sigma_e`, `rho` | Both | Entity-effect SD, idiosyncratic SD, and variance share |
| `theta`, `group_effects` | `PanelRegModel` | Quasi-demeaning weight (`:re`) and estimated entity effects (`:fe`) |
| `hdfe`, `ar1_rho`, `omitted` | `PanelRegModel` | HDFE absorption diagnostics, Prais–Winsten rho, and collinearity flags |
| `dynamic_diagnostics` | `PanelRegModel` | NamedTuple with `ar1`, `ar2`, `hansen`, `hansen_df`, `hansen_p`, `n_instruments` (`:ab`/`:bb`) |
| `first_stage_f`, `cragg_donald_f`, `kleibergen_paap_f` | `PanelIVModel` | Excluded-instrument partial F and weak-IV F statistics |
| `stock_yogo_10pct`, `sargan_stat`, `sargan_pval` | `PanelIVModel` | Stock–Yogo 10% critical value and Sargan–Hansen overidentification test |

### `PMGModel{T}`, `PanelLogitModel{T}`, `PanelProbitModel{T}` & `PanelTestResult{T}`

| Struct | Key Fields | Description |
|:-------|:-----------|:------------|
| `PMGModel{T}` | `theta`, `theta_se`, `theta_vcov`, `theta_i` | Long-run vector, SEs, covariance, and per-unit estimates (`:mg`) |
| `PMGModel{T}` | `phi`, `phi_se`, `phi_i`, `sr`, `sr_se`, `sr_i`, `n_nonconv` | Speed of adjustment, short-run block, and non-converging unit count |
| `PanelLogitModel{T}` / `PanelProbitModel{T}` | `beta`, `vcov_mat`, `fitted`, `loglik`, `pseudo_r2`, `sigma_u`, `rho`, `converged` | Binary coefficients, probabilities, fit statistics, and RE variance share |
| `PanelTestResult{T}` | `test_name`, `statistic`, `pvalue`, `df`, `description` | Specification test statistic, p-value, degrees of freedom, and verdict |

## Methods & Formulas

### Error-Components Model, Multi-Way Absorption & Random-Effects GLS

The baseline linear error-components panel specification decomposes unobserved heterogeneity into unit-specific effects and idiosyncratic disturbances [baltagi2021](@cite), [wooldridge2010](@cite):

```math
y_{it} = x_{it}'\beta + \alpha_i + \varepsilon_{it}, \qquad
\hat{\beta}_{\text{FE}} = \left(\sum_{i=1}^{N}\sum_{t=1}^{T_i}\tilde{x}_{it}\tilde{x}_{it}'\right)^{-1}
\left(\sum_{i=1}^{N}\sum_{t=1}^{T_i}\tilde{x}_{it}\tilde{y}_{it}\right), \qquad
\hat{\theta}_i = 1 - \sqrt{\frac{\hat{\sigma}_{\varepsilon}^2}{T_i \hat{\sigma}_u^2 + \hat{\sigma}_{\varepsilon}^2}}
```

where:
- ``y_{it}`` and ``x_{it}`` are the outcome and ``k``-vector of regressors for entity ``i = 1, \ldots, N`` in period ``t = 1, \ldots, T_i``.
- ``\alpha_i`` is the time-invariant entity effect and ``\varepsilon_{it}`` is the idiosyncratic error with variance ``\sigma_{\varepsilon}^2``.
- ``\tilde{y}_{it} = y_{it} - \bar{y}_i`` and ``\tilde{x}_{it} = x_{it} - \bar{x}_i`` are within-demeaned variables (generalized to alternating projections ``M_D \cdots M_1`` onto the orthogonal complement of ``D`` categorical dummy spans when `absorb` or `twoway=true` is active).
- ``\hat{\theta}_i`` is the Swamy–Arora quasi-demeaning weight for random-effects GLS using between variance ``\hat{\sigma}_u^2`` and within variance ``\hat{\sigma}_{\varepsilon}^2``.

### Dynamic Panels & Pooled Mean Group Error-Correction Form

Dynamic heterogeneous panels (`estimate_pmg`) write each entity's ARDL(``p, q``) in conditional error-correction form [pesaran_shin_smith1999](@cite):

```math
\Delta y_{it} = \varphi_i \bigl(y_{i,t-1} - \theta' x_{i,t-1}\bigr)
+ \sum_{j=1}^{p-1} \xi_{ij}\,\Delta y_{i,t-j}
+ \sum_{j=0}^{q-1} \psi_{ij}'\,\Delta x_{i,t-j}
+ \mu_i + \varepsilon_{it}
```

where:
- ``\theta`` is the ``k``-vector of long-run equilibrium multipliers (common across entities under `:pmg` and `:dfe`, unit-specific ``\theta_i`` averaged as ``\bar{\theta} = N^{-1}\sum_i \theta_i`` under `:mg`).
- ``\varphi_i < 0`` is unit ``i``'s error-correction speed of adjustment back to long-run equilibrium.
- ``\xi_{ij}`` and ``\psi_{ij}`` are short-run lag coefficients on differenced outcomes and regressors.
- ``\mu_i`` denotes unit-specific deterministic terms (intercept and optional linear trend) and ``\varepsilon_{it}`` has unit variance ``\sigma_i^2``.

### Conditional Fixed-Effects & Random-Effects Panel Binary Choice

For binary panel outcomes ``y_{it} \in \{0, 1\}``, Chamberlain's conditional logit conditions on each unit's sufficient statistic ``s_i = \sum_{t=1}^{T_i} y_{it}`` to eliminate ``\alpha_i`` completely [chamberlain1980](@cite), while random-effects logit and probit integrate Gaussian entity heterogeneity via Gauss–Hermite quadrature:

```math
\Pr\!\left(y_i \,\middle|\, X_i, s_i\right) =
\frac{\exp\!\left(\sum_{t=1}^{T_i} y_{it} x_{it}'\beta\right)}
{\sum_{d \in \mathcal{B}_i(s_i)} \exp\!\left(\sum_{t=1}^{T_i} d_t x_{it}'\beta\right)},
\qquad
\mathcal{L}_i^{\text{RE}}(\beta, \sigma_u) =
\int_{-\infty}^{\infty} \prod_{t=1}^{T_i} F\!\left((2y_{it}-1)(x_{it}'\beta + \sigma_u z)\right)\phi(z)\,dz
```

where:
- ``\mathcal{B}_i(s_i) = \{d \in \{0,1\}^{T_i} : \sum_t d_t = s_i\}`` is the set of binary sequences matching unit ``i``'s observed sum ``s_i``, summed in ``O(T_i s_i)`` via log-space forward–backward dynamic programming.
- ``F(\cdot)`` is the logistic CDF ``\Lambda(\cdot)`` for logit or standard normal CDF ``\Phi(\cdot)`` for probit, and ``\phi(z)`` is the standard normal density.
- ``\sigma_u`` is the random-effect standard deviation, yielding intraclass variance share ``\rho = \sigma_u^2 / (\sigma_u^2 + \sigma_e^2)`` with ``\sigma_e^2 = \pi^2 / 3`` (logit) or ``\sigma_e^2 = 1`` (probit).

### Panel Specification Tests

The Hausman test contrasts a consistent estimator against an estimator efficient under the null (FE vs. RE, or MG vs. PMG), and Pesaran's CD statistic aggregates pairwise residual correlations across cross-sectional units [pesaran2007](@cite):

```math
H = (\hat{\beta}_1 - \hat{\beta}_0)' \left(\widehat{V}_1 - \widehat{V}_0\right)^{+} (\hat{\beta}_1 - \hat{\beta}_0) \;\xrightarrow{d}\; \chi^2_r,
\qquad
\text{CD} = \sqrt{\frac{2}{N(N-1)}} \sum_{i=1}^{N-1}\sum_{j=i+1}^{N} \sqrt{T_{ij}}\,\hat{\rho}_{ij} \;\xrightarrow{d}\; \mathcal{N}(0, 1)
```

where:
- ``\hat{\beta}_1`` and ``\hat{\beta}_0`` are the consistent and null-efficient coefficient vectors with covariance matrices ``\widehat{V}_1`` and ``\widehat{V}_0``.
- ``(\widehat{V}_1 - \widehat{V}_0)^{+}`` is the Moore–Penrose generalized inverse with rank ``r``, handling finite-sample singularity without masking indefinite differences.
- ``\hat{\rho}_{ij}`` is the sample correlation of residuals for entities ``i`` and ``j`` over their ``T_{ij}`` overlapping periods.

## References

- Anderson, T. W., & Rubin, H. (1949). Estimation of the parameters of a single equation in a complete system of stochastic equations. *Annals of Mathematical Statistics*, 20(1), 46–63. [anderson_rubin1949](@cite)
- Arellano, M., & Bond, S. (1991). Some tests of specification for panel data: Monte Carlo evidence and an application to employment equations. *Review of Economic Studies*, 58(2), 277–297. [arellano_bond1991](@cite)
- Baltagi, B. H. (2021). *Econometric Analysis of Panel Data* (6th ed.). Springer. [baltagi2021](@cite)
- Beck, N., & Katz, J. N. (1995). What to do (and not to do) with time-series cross-section data. *American Political Science Review*, 89(3), 634–647. [beck_katz1995](@cite)
- Blackburne, E. F., & Frank, M. W. (2007). Estimation of nonstationary heterogeneous panels. *The Stata Journal*, 7(2), 197–208. [blackburne_frank2007](@cite)
- Blundell, R., & Bond, S. (1998). Initial conditions and moment restrictions in dynamic panel data models. *Journal of Econometrics*, 87(1), 115–143. [blundell_bond1998](@cite)
- Breusch, T. S., & Pagan, A. R. (1980). The Lagrange multiplier test and its applications to model specification in econometrics. *Review of Economic Studies*, 47(1), 239–253. [breusch_pagan1980](@cite)
- Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2011). Robust inference with multiway clustering. *Journal of Business & Economic Statistics*, 29(2), 238–249. [cameron_gelbach_miller2011](@cite)
- Chamberlain, G. (1980). Analysis of covariance with qualitative data. *Review of Economic Studies*, 47(1), 225–238. [chamberlain1980](@cite)
- Driscoll, J. C., & Kraay, A. C. (1998). Consistent covariance matrix estimation with spatially dependent panel data. *Review of Economics and Statistics*, 80(4), 549–560. [driscoll_kraay1998](@cite)
- Greene, W. H. (2018). *Econometric Analysis* (8th ed.). Pearson. [greene2018](@cite)
- Hausman, J. A., & Taylor, W. E. (1981). Panel data and unobservable individual effects. *Econometrica*, 49(6), 1377–1398. [hausman_taylor1981](@cite)
- Mundlak, Y. (1978). On the pooling of time series and cross section data. *Econometrica*, 46(1), 69–85. [mundlak1978](@cite)
- Pesaran, M. H. (2007). A simple panel unit root test in the presence of cross-section dependence. *Journal of Applied Econometrics*, 22(2), 265–312. [pesaran2007](@cite)
- Pesaran, M. H., Shin, Y., & Smith, R. P. (1999). Pooled mean group estimation of dynamic heterogeneous panels. *Journal of the American Statistical Association*, 94(446), 621–634. [pesaran_shin_smith1999](@cite)
- Pesaran, M. H., & Smith, R. (1995). Estimating long-run relationships from dynamic heterogeneous panels. *Journal of Econometrics*, 68(1), 79–113. [pesaran_smith1995](@cite)
- Prais, S. J., & Winsten, C. B. (1954). Trend estimators and serial correlation. Cowles Commission Discussion Paper No. 383. [prais_winsten1954](@cite)
- Windmeijer, F. (2005). A finite sample correction for the variance of linear efficient two-step GMM estimators. *Journal of Econometrics*, 126(1), 25–51. [windmeijer2005](@cite)
- Wooldridge, J. M. (2010). *Econometric Analysis of Cross Section and Panel Data* (2nd ed.). MIT Press. [wooldridge2010](@cite)
