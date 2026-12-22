# [Panel Regression Diagnostics](@id panel_dependence_diagnostics)

Valid inference in static and dynamic panel regressions depends on choosing between pooled OLS, random effects, and fixed effects, checking for cross-sectional dependence, serial correlation, and groupwise heteroskedasticity, and verifying moment validity in GMM estimators. This page documents static panel specification tests (`test_fixed_effects`, `test_breusch_pagan_lm`, `test_hausman`, `test_pesaran_cd`, `test_wooldridge_ar`, `test_modified_wald`) and dynamic panel GMM tests (`test_arellano_bond_ar`, `test_hansen_j`).

```@setup panel_dependence_diagnostics
using MacroEconometricModels, Statistics

# Empirical Grunfeld (1958) corporate investment panel (10 firms x 20 years, 1935..1954)
grun = load_example(:grunfeld)
m_fe_grun = estimate_panel_reg(grun, :invest, [:value, :capital]; model=:fe)
m_re_grun = estimate_panel_reg(grun, :invest, [:value, :capital]; model=:re)

# Balanced Penn World Table 10.01 OECD macro panel (38 countries x 29 years, 1995..2023)
pwt = load_example(:pwt)
pwt_sub = subset_data(pwt, 1995 => 2023; vars=["rgdpna", "rnna", "emp", "pop"])
pwt_lvl = with_vars(pwt_sub,
                    "ly" => log.(pwt_sub[:, "rgdpna"]),
                    "lk" => log.(pwt_sub[:, "rnna"]),
                    "le" => log.(pwt_sub[:, "emp"]))
m_fe_pwt = estimate_panel_reg(pwt_lvl, :ly, [:lk, :le]; model=:fe)
m_re_pwt = estimate_panel_reg(pwt_lvl, :ly, [:lk, :le]; model=:re)

# Stationary annual log growth rates (38 OECD countries x 28 years, 1996..2023)
pwt_g = compute_growth(pwt_sub; kind=:log, vars=["rgdpna", "rnna", "emp"], drop_na=true)
m_ab = estimate_panel_reg(pwt_g, :rgdpna, [:rnna, :emp]; model=:ab, collapse=true, max_lag_endo=3)
m_pvar = estimate_pvar(pwt_g, 1; dependent_vars=["rgdpna", "rnna"], collapse=true,
                       max_lag_endo=3, steps=:two_step)
```

## Syntax

```julia
# Static panel effects and specification tests (PanelRegModel)
r_fe   = test_fixed_effects(fe::PanelRegModel)
r_bp   = test_breusch_pagan_lm(re::PanelRegModel)
r_hau  = test_hausman(fe::PanelRegModel, re::PanelRegModel)   # also (eff::PMGModel, con::PMGModel)

# Residual cross-sectional dependence, autocorrelation, and groupwise heteroskedasticity
r_cd   = test_pesaran_cd(m::PanelRegModel)
r_wool = test_wooldridge_ar(fe::PanelRegModel)
r_mw   = test_modified_wald(fe::PanelRegModel)

# Dynamic panel GMM serial-correlation and overidentification tests
r_ab   = test_arellano_bond_ar(m::PanelRegModel; order=2)
r_hj   = test_hansen_j(model::PVARModel)
```

## Quick Start

Test whether unobserved firm fixed effects are jointly significant in the Grunfeld (1958) investment panel [grunfeld1958](@cite) using `test_fixed_effects` and `test_breusch_pagan_lm`:

```@example panel_dependence_diagnostics
report(test_fixed_effects(m_fe_grun))
```

```@example panel_dependence_diagnostics
report(test_breusch_pagan_lm(m_re_grun))
```

Compare fixed effects against random effects on the Grunfeld panel with `test_hausman`:

```@example panel_dependence_diagnostics
report(test_hausman(m_fe_grun, m_re_grun))
```

## Model Specification

In the static one-way error-components model ``y_{it} = x_{it}'\beta + \alpha_i + \varepsilon_{it}`` [baltagi2021](@cite), `test_fixed_effects` evaluates ``H_0\colon \alpha_1 = \dots = \alpha_N = 0`` via an exact ``F``-test against pooled OLS, `test_breusch_pagan_lm` [breusch_pagan1980](@cite) tests ``H_0\colon \sigma_\alpha^2 = 0`` via a one-degree-of-freedom Lagrange multiplier statistic, and `test_hausman` tests ``H_0\colon \operatorname{Cov}(\alpha_i, x_{it}) = 0`` via the quadratic contrast between within and random-effects estimators:

```math
H = (\hat{\beta}_{\text{FE}} - \hat{\beta}_{\text{RE}})' (\hat{V}_{\text{FE}} - \hat{V}_{\text{RE}})^{+} (\hat{\beta}_{\text{FE}} - \hat{\beta}_{\text{RE}}) \sim \chi^2(r), \qquad \text{CD} = \sqrt{\frac{2}{N(N-1)}}\sum_{i=1}^{N-1}\sum_{j=i+1}^{N}\sqrt{T_{ij}}\,\hat{\rho}_{ij}
```

where:
- ``(\hat{V}_{\text{FE}} - \hat{V}_{\text{RE}})^{+}`` is the Moore–Penrose generalized inverse with degrees of freedom ``r = \operatorname{rank}^+(\hat{V}_{\text{FE}} - \hat{V}_{\text{RE}})``
- ``\hat{\rho}_{ij}`` is the pairwise sample correlation between residuals of units ``i`` and ``j`` across their ``T_{ij}`` overlapping periods
- ``\text{CD} \xrightarrow{d} \mathcal{N}(0, 1)`` under the null of weak or zero cross-sectional dependence [pesaran2007](@cite)

To diagnose residual serial correlation and unit-varying variances in fixed-effects models, `test_wooldridge_ar` [wooldridge2010](@cite) regresses first-differenced FE residuals ``\Delta\hat{e}_{it}`` on ``\Delta\hat{e}_{i,t-1}`` and tests ``H_0\colon \rho = -0.5`` with cluster-robust standard errors, while `test_modified_wald` [greene2018](@cite) tests ``H_0\colon \sigma_i^2 = \sigma^2\ \forall i``:

```math
W_{\text{MW}} = \sum_{i=1}^{N}\frac{(\hat{\sigma}_i^2 - \hat{\sigma}^2)^2}{\widehat{\operatorname{Var}}(\hat{\sigma}_i^2)} \sim \chi^2(N), \qquad m_j = \frac{\Delta \hat{e}_{-j}' \Delta \hat{e}}{\sqrt{\widehat{\operatorname{Var}}(\Delta \hat{e}_{-j}' \Delta \hat{e})}} \sim \mathcal{N}(0, 1)
```

where:
- ``\hat{\sigma}_i^2 = T_i^{-1}\sum_t \hat{e}_{it}^2`` is the unit-``i`` residual variance and ``\widehat{\operatorname{Var}}(\hat{\sigma}_i^2)`` uses fourth moments to remain robust under non-normality
- ``m_j`` is the Arellano–Bond [arellano_bond1991](@cite) order-``j`` autocorrelation test on first-differenced GMM residuals (``m_1`` is expected to reject while ``m_2`` must not reject for second-lag instruments to remain valid)

## Empirical Usage

### Cross-Sectional Dependence on Grunfeld

Before selecting standard errors (`:cluster`, `:twoway`, `:driscoll_kraay`, or `:pcse`) on the Grunfeld investment fixed-effects model `m_fe_grun`, test for contemporaneous cross-firm correlation with `test_pesaran_cd`:

```@example panel_dependence_diagnostics
report(test_pesaran_cd(m_fe_grun))
```

### Residual Serial Correlation

Check for idiosyncratic AR(1) serial correlation in the fixed-effects residuals using `test_wooldridge_ar`:

```@example panel_dependence_diagnostics
report(test_wooldridge_ar(m_fe_grun))
```

### Groupwise Heteroskedasticity

Test whether residual error variance differs across the ten Grunfeld corporations using `test_modified_wald`:

```@example panel_dependence_diagnostics
report(test_modified_wald(m_fe_grun))
```

The Wooldridge and Modified Wald diagnostics strongly detect both serial correlation and firm-level heteroskedasticity across the ten Grunfeld corporations, motivating cluster-robust or Driscoll–Kraay covariance estimation ([Static Linear Panel Models](@ref static_panel)).

### OECD Macro Panel Specification Diagnostics

On the balanced 38-country Penn World Table 10.01 OECD panel (`:pwt` [feenstra_etal2015](@cite), 1995–2023), running `test_hausman`, `test_pesaran_cd`, and `test_wooldridge_ar` on a log-output production regression (`ly ~ lk + le`) illustrates correlated unobserved country effects, global business-cycle dependence, and persistent macro shocks. When `test_hausman` rejects random effects, either fixed effects or Mundlak correlated random effects (`model=:cre` via `add_mundlak_means`) is required:

```@example panel_dependence_diagnostics
report(test_hausman(m_fe_pwt, m_re_pwt))
```

```@example panel_dependence_diagnostics
report(test_pesaran_cd(m_fe_pwt))
```

```@example panel_dependence_diagnostics
report(test_wooldridge_ar(m_fe_pwt))
```

### Dynamic Panel GMM Validity Checks

In Arellano–Bond (`model=:ab`) and Blundell–Bond (`model=:bb`) dynamic panels [arellano_bond1991](@cite), lagged level instruments are valid only if idiosyncratic level errors ``\varepsilon_{it}`` are serially uncorrelated, which implies negative first-order autocorrelation (`order=1`) and zero second-order autocorrelation (`order=2`) in first-differenced residuals ``\Delta\varepsilon_{it}``:

```@example panel_dependence_diagnostics
report(test_arellano_bond_ar(m_ab; order=1))
```

```@example panel_dependence_diagnostics
report(test_arellano_bond_ar(m_ab; order=2))
```

For multivariate dynamic Panel VARs ([Dynamic Panel VAR](@ref panel_var)), `test_hansen_j` [hansen1982](@cite) tests the joint validity of all overidentifying GMM moment conditions:

```@example panel_dependence_diagnostics
report(test_hansen_j(m_pvar))
```

On the OECD growth panel (`1996–2023`), strong negative `order=1` autocorrelation in first-differenced residuals is expected mechanically, while `test_arellano_bond_ar(...; order=2)` and two-step `test_hansen_j` assess whether lagged level instruments remain valid with collapsed lag depth (`collapse=true, max_lag_endo=3`).

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `order` | `Int` | `2` | Autocorrelation lag order (`1` or `2`) tested on first-differenced GMM residuals in `test_arellano_bond_ar`. |

## Stored Results

| Result Type | Key Fields | Accessors |
|---|---|---|
| `PanelTestResult{T}` | `test_name::String`, `statistic::T`, `pvalue::T`, `df::Union{Int,Tuple{Int,Int}}`, `description::String` | `report`, `plot_result`, `pvalue` |
| `ArellanoBondARTestResult{T}` | `statistic::T`, `pvalue::T`, `order::Int` | `report`, `pvalue` |
| `PVARTestResult{T}` | `test_name::String`, `statistic::T`, `pvalue::T`, `df::Int`, `n_instruments::Int`, `n_params::Int` | `report`, `plot_result`, `pvalue` |

## Methodology

### Generalized Hausman Form

Under classical spherical errors (`cov_type=:ols`), ``\hat{V}_{\text{FE}} - \hat{V}_{\text{RE}}`` is asymptotically positive semidefinite because random effects is efficient under the null [baltagi2021](@cite). In finite samples or under heteroskedastic/clustered covariances, ``\hat{V}_{\text{FE}} - \hat{V}_{\text{RE}}`` can become indefinite; `test_hausman` detects negative eigenvalues, issues an explicit diagnostic warning, and computes the Moore–Penrose generalized quadratic form with ``\text{df} = \operatorname{rank}^+(\hat{V}_{\text{FE}} - \hat{V}_{\text{RE}})`` rather than returning a negative statistic. `test_hausman` also dispatches on `(eff::PMGModel, con::PMGModel)` to test long-run slope homogeneity in Pooled Mean Group panels ([Pooled Mean Group Models](@ref pooled_mean_group)).

### Instrument Proliferation Hygiene

When computing `test_hansen_j` or `test_arellano_bond_ar`, excess GMM instruments relative to cross-sectional units ``N`` weaken overidentification power toward unity; always restrict instrument counts via `collapse=true` or `max_lag_endo` during dynamic estimation ([Dynamic Panel GMM](@ref dynamic_panel_gmm)).

### Error Diagnostics

- `ArgumentError`: raised when passing a mismatched panel estimator type (`test_fixed_effects`, `test_wooldridge_ar`, and `test_modified_wald` require `model=:fe`; `test_breusch_pagan_lm` requires `model=:re`; `test_arellano_bond_ar` requires `model=:ab` or `:bb`; `test_hansen_j` rejects `:fe_ols`), passing an unsupported `order` (`∉ (1, 2)`), or supplying panels with too few units or time periods.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Panel Unit Root Tests](@ref panel_unit_root), [Panel Cointegration Tests](@ref panel_cointegration), [Static Linear Panel Models](@ref static_panel), [Dynamic Panel GMM](@ref dynamic_panel_gmm), [Dynamic Panel VAR](@ref panel_var), [Hypothesis Testing API](@ref api_teststat).
