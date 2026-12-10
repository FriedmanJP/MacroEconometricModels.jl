# [Cross-Sectional Causal Generators](@id dgp_cross_sectional)

The microeconometric and causal simulation suite generates reproducible datasets with exact planted slopes, average marginal effects, correlated fixed effects, treatment-effect heterogeneity, and moment overidentification across cross-sections ([`dgp_cross_section`](@ref)), linear and binary panels ([`dgp_panel`](@ref)), staggered difference-in-differences ([`dgp_staggered_did`](@ref)), confounded binary treatments ([`dgp_propensity`](@ref)), serial-correlation HAC designs ([`dgp_hac`](@ref)), and linear IV/GMM designs ([`dgp_gmm`](@ref)), paired with [`true_logit_ame`](@ref) and [`true_probit_ame`](@ref).

```@setup dgp_cs
using MacroEconometricModels, Random
rng = Xoshiro(2026)
```

## Syntax

```julia
# Cross-section (15 designs), panel, staggered DiD, propensity, HAC, and GMM
dgp_cross_section(rng; kind=:ols, beta=[1.0, 0.5], N=1000, hetero=false,
                  cluster_rho=0.5, G=50, endog_rho=0.6, pi1=1.0, overid_k=2,
                  invalid_k=0, cutpoints=[-0.5, 0.5, 1.5], dispersion=1.5,
                  censor=0.0, select_rho=0.5, iia_rho=0.0, seed=nothing)

dgp_panel(rng; N=200, T=20, beta=[1.0, 0.5], sigma_u=1.0, sigma_e=1.0,
          corr_alpha_x=0.0, rho_ar=0.0, common_shock=false, hetero=false,
          dynamic_rho=0.0, kind=:linear, seed=nothing)

dgp_staggered_did(rng; cohorts=[6, 11, 16], tau, never_treated_share=0.3, N=300,
                  T=25, violate_pt=0.0, covariate_effect=0.0, cluster_rho=0.0,
                  seed=nothing)

dgp_propensity(rng; beta_ps=[0.5, 0.3], tau=1.0, gamma_y=[0.7, -0.4],
               confounding=true, N=2000, seed=nothing)
dgp_hac(rng; rho=0.5, T=2000, k=1, x_first=false, seed=nothing)
dgp_gmm(rng; kind=:iv, beta=[1.0, 0.5], N=1000, hetero=true, overid_k=2,
        invalid_k=0, pi1=1.0, seed=nothing)

# Closed-form binary-choice average marginal effects
true_logit_ame(X, beta);  true_probit_ame(X, beta)
```

## Quick Start

Simulate a binary-choice logit sample (`beta = [0.2, 0.8, -0.5]`, `N = 800`) via `dgp_cross_section`, fit `estimate_logit`, and compare estimated average marginal effects against the exact closed-form `true_logit_ame(cs.X, cs.beta)`:

```@example dgp_cs
cs_log = dgp_cross_section(rng; kind=:logit, beta=[0.2, 0.8, -0.5], N=800)
fit_log = estimate_logit(cs_log.y, cs_log.X; varnames=["(Intercept)", "x1", "x2"])
report(fit_log)
```

```@example dgp_cs
report(marginal_effects(fit_log))
```

## Model Specification

Panel and staggered-adoption causal simulators embed Mundlak correlated unit effects [mundlak1978](@cite) and cohort-by-event-time heterogeneous treatment effects [callaway_santanna2021](@cite):

```math
y_{it} = \alpha_i + \lambda_t + \tau(g_i, t - g_i)\,\mathbf{1}\{t \ge g_i\} + \delta_{\text{pt}}(t - g_i)\,\mathbf{1}\{t < g_i\} + \varepsilon_{it},
\qquad
\alpha_i = \bar{x}_i'\xi + u_i
```

where:
- ``\alpha_i`` and ``\lambda_t`` are unit and time fixed effects in `dgp_staggered_did` and `dgp_panel`
- ``\tau(g_i, e)`` is the cohort- and event-time-specific treatment effect for adoption cohort ``g_i`` at event time ``e = t - g_i`` (`0` for never-treated units)
- ``\delta_{\text{pt}}`` (`violate_pt`) injects a controlled linear pre-trend violation for pre-trend power studies
- ``\xi`` (`corr_alpha_x`) scales Mundlak correlation between unit effects and entity regressor means ``\bar{x}_i`` in `dgp_panel` (setting `dynamic_rho > 0` adds a lagged dependent variable for dynamic panel GMM benchmarks)

`dgp_cross_section` supports 15 microeconometric designs (`:ols`, `:hc`, `:cluster`, `:iv`, `:logit`, `:probit`, `:ordered`, `:mlogit`, `:poisson`, `:nb`, `:tobit` [tobin1958](@cite), `:truncreg`, `:heckman` [heckman1979](@cite), `:qreg` [koenker_bassett1978](@cite), `:rdd`), complemented by `dgp_propensity` [angrist_jorda_kuersteiner2018](@cite), `dgp_hac` [newey_west1987](@cite), and `dgp_gmm` [hansen1982](@cite).

## Empirical Usage

### Correlated-Effects Panel Design

Setting `corr_alpha_x > 0` in `dgp_panel` creates unit effects correlated with covariate means so pooled OLS and random effects are biased while fixed effects (`model=:fe`) cleanly recovers `beta = [1.0, 0.5]`:

```@example dgp_cs
pan = dgp_panel(rng; N=80, T=12, beta=[1.0, 0.5], corr_alpha_x=0.6)
pd_pan = xtset(pan.df, :id, :time)
fe_fit = estimate_panel_reg(pd_pan, :y, [:x1, :x2]; model=:fe)
report(fe_fit)
```

### Staggered Difference-in-Differences Design

`dgp_staggered_did` returns a ready-to-register `DataFrame` together with exact population group-time and event-time ATTs (`att_by_event_time`, `att_by_cohort`, `overall_att`). Here we simulate two treated cohorts (`cohorts = [6, 10]`) alongside never-treated controls and estimate dynamic treatment effects via Callaway–Sant'Anna:

```@example dgp_cs
did_sim = dgp_staggered_did(rng; N=180, T=15, cohorts=[6, 10], never_treated_share=0.35)
pd_did  = xtset(did_sim.df, :id, :time)
cs_did  = estimate_did(pd_did, :y, :cohort; method=:callaway_santanna, leads=2, horizon=4, rng=rng)
report(cs_did)
```

### Overidentified IV Design

`dgp_gmm` constructs overidentified heteroskedastic linear IV designs with `overid_k` excluded instruments (and optional `invalid_k > 0` endogenous instruments to benchmark Hansen's ``J``-test power):

```@example dgp_cs
gmm_sim = dgp_gmm(rng; kind=:iv, beta=[1.0, 0.5], N=600, hetero=true, overid_k=2, invalid_k=0)
iv_fit  = estimate_iv(gmm_sim.y, gmm_sim.X, gmm_sim.Z;
                      endogenous=[2], varnames=["(Intercept)", "x_endog"], cov_type=:hc3)
report(iv_fit)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional integer seed overriding positional `rng` via `Xoshiro(seed)` |
| `N` | `Int` | `1000` (`dgp_cross_section`/`dgp_gmm`), `200` (`dgp_panel`), `300` (`dgp_staggered_did`), `2000` (`dgp_propensity`) | Cross-sectional sample size or number of panel entities |
| `T` | `Int` | `20` (`dgp_panel`), `25` (`dgp_staggered_did`), `2000` (`dgp_hac`) | Time periods per entity or series length |
| `kind` | `Symbol` | `:ols` (`dgp_cross_section`), `:linear` (`dgp_panel`), `:iv` (`dgp_gmm`) | Sub-model specification selector |
| `hetero` | `Bool` | `false` (`dgp_cross_section`/`dgp_panel`), `true` (`dgp_gmm`) | Enable covariate-dependent heteroskedasticity `0.5 + \|x_1\|` |
| `overid_k` | `Int` | `2` | Number of excluded instruments beyond the intercept |
| `invalid_k` | `Int` | `0` | Number of endogenous (invalid) excluded instruments |
| `corr_alpha_x` | `Float64` | `0.0` | Mundlak unit-effect loading ``\xi`` in `dgp_panel` |
| `dynamic_rho` | `Float64` | `0.0` | Lagged dependent variable persistence in `dgp_panel` |
| `never_treated_share` | `Float64` | `0.3` | Probability a unit is never treated (`cohort = 0`) in `dgp_staggered_did` |
| `violate_pt` | `Float64` | `0.0` | Pre-treatment linear trend slope injected when ``e < 0`` |

## Stored Results

| Generator / Helper | Returned Fields |
|---|---|
| `dgp_cross_section` | `(y, X, beta, ...)` plus design-specific truth (`clust`, `Z`, `ame`, `cutpoints`, `dispersion`, `censor`, `selected`, `cutoff`, `tau`, `r`) |
| `dgp_panel` | `(df, beta, sigma_u, sigma_e, alpha, mundlak, rho_ar, dynamic_rho)` |
| `dgp_staggered_did` | `(df, att_by_event_time, att_by_cohort, overall_att, cohort_of)` |
| `dgp_propensity` | `(Y, D, X, tau, beta_ps, att, ps)` |
| `dgp_hac` | `(X, u, rho, lrv)` with exact long-run variance ``1 / (1 - \rho)^2`` |
| `dgp_gmm` | `(y, X, Z, beta, pi1)` |
| `true_logit_ame` / `true_probit_ame` | `Vector{Float64}` closed-form average marginal effects |

## Methodology

### Population Benchmark Formulas

The analytic microeconometric helpers evaluate closed-form population quantities directly from design matrices and parameters:

```math
\text{AME}_{\text{logit}} = \left[\frac{1}{N}\sum_{i=1}^{N} \Lambda(x_i'\beta)\bigl(1 - \Lambda(x_i'\beta)\bigr)\right]\beta,
\qquad
\text{AME}_{\text{probit}} = \left[\frac{1}{N}\sum_{i=1}^{N} \phi(x_i'\beta)\right]\beta,
\qquad
\Omega_{\text{HAC}} = \frac{1}{(1 - \rho)^2}
```

where:
- ``\Lambda(z) = (1 + e^{-z})^{-1}`` is the logistic CDF and ``\phi(z)`` is the standard normal PDF
- ``\Omega_{\text{HAC}}`` (`lrv`) is the exact long-run variance of the unit-innovation AR(1) error process ``u_t = \rho u_{t-1} + \varepsilon_t`` in `dgp_hac`

### Error Diagnostics

- `ArgumentError`: raised on unrecognized `kind` tokens in `dgp_cross_section` or `dgp_gmm`.
- `DataValidationError`: raised downstream if simulated `DataFrame` outputs are passed to `xtset` with mismatched key columns or empty numeric variables.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Time Series Data Generators](@ref dgp_time_series), [Multivariate System Generators](@ref dgp_multivariate), [Binary Choice Models](@ref binary_choice), [Static Linear Panel Models](@ref static_panel), [Staggered Difference-in-Differences](@ref difference_in_differences), [Generalized Method of Moments](@ref gmm), [Data Architecture API](@ref api_data).
