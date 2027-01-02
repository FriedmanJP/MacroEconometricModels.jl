# [Staggered Difference-in-Differences](@id difference_in_differences)

Staggered policy adoption breaks conventional two-way fixed-effects (TWFE) difference-in-differences whenever treatment effects vary across cohorts or evolve dynamically after adoption. `MacroEconometricModels.jl` implements five panel DiD estimators under the unified [`estimate_did`](@ref) entry point (`:twfe`, `:callaway_santanna`, `:sun_abraham`, `:bjs`, and `:did_multiplegt`), alongside Goodman–Bacon decomposition ([`bacon_decomposition`](@ref)), covariance-aware joint pre-trend testing ([`test_pretrend`](@ref)), negative-weight screening ([`test_negative_weights`](@ref)), and Rambachan–Roth parallel-trends sensitivity bounds ([`sensitivity_honest_did`](@ref)).

## Syntax

```julia
# Staggered difference-in-differences (method ∈ {:twfe, :callaway_santanna,
# :sun_abraham, :bjs, :did_multiplegt})
res = estimate_did(pd, outcome, treatment;
                   method=:twfe, leads=0, horizon=5,
                   covariates=String[], control_group=:never_treated,
                   cluster=:unit, conf_level=0.90, n_boot=200,
                   base_period=:varying,
                   cband=(method === :callaway_santanna),
                   collinearity=:omit,
                   seed=nothing, rng=Random.default_rng())

# Group-time ATT aggregations (Callaway-Sant'Anna Table 1)
agg = aggte(res; type=:dynamic, cband=(res.band_type === :uniform),
            conf_level=res.conf_level, n_boot=1000,
            balance_e=nothing, min_e=-Inf, max_e=Inf,
            rng=nothing, seed=nothing)

# Diagnostics and parallel-trends sensitivity
bd  = bacon_decomposition(pd, outcome, treatment)
pt  = test_pretrend(res)
nw  = test_negative_weights(pd, treatment)
hd  = sensitivity_honest_did(res; restriction=:rm, Mbar=1.0, M=0.0, conf_level=0.90)
hd0 = sensitivity_honest_did(betahat, sigma; num_pre=p, num_post=q,
                             restriction=:rm, Mbar=1.0, M=0.0,
                             l_vec=nothing, conf_level=0.90)
```

## Quick Start

Load the Callaway–Sant'Anna US county minimum-wage panel (`load_example(:mpdta)`: 500 counties observed annually from 2003 to 2007 with staggered adoption cohorts in 2004, 2006, and 2007; [callaway_santanna2021](@cite)), estimate dynamic teen-employment effects with `:callaway_santanna` using universal base period ``g - 1`` (with simultaneous sup-``t`` uniform confidence bands by default and cohort-size-weighted `overall_att`), and inspect the event-study table:

```@example did_stag
using MacroEconometricModels, Random
rng = Xoshiro(20260509)
mpdta = load_example(:mpdta)
did_cs = estimate_did(mpdta, :lemp, :first_treat;
                      method=:callaway_santanna,
                      leads=3, horizon=3,
                      control_group=:never_treated,
                      base_period=:universal)
report(did_cs)
```

Evaluate the joint pre-trend Wald test and Rambachan–Roth relative-magnitudes sensitivity analysis directly on `did_cs`:

```@example did_stag
report(test_pretrend(did_cs))
report(sensitivity_honest_did(did_cs; restriction=:rm, Mbar=1.0))
```

## Model Specification

In a staggered adoption panel, unit ``i = 1, \dots, N`` observed in periods ``t = 1, \dots, T`` enters absorbing treatment at cohort date ``G_i \in \mathcal{G}`` (with ``G_i = 0`` denoting never-treated units). The fundamental building blocks are cohort-time average treatment effects on the treated and their cohort-share-weighted event-study aggregations ([callaway_santanna2021](@cite); [sun_abraham2021](@cite)):

```math
\mathrm{ATT}(g, t) = \mathbb{E}\!\left[Y_{it}(g) - Y_{it}(\infty) \mid G_i = g\right],
\qquad
\theta_{\mathrm{es}}(e) = \sum_{g \in \mathcal{G}_e} w_{g,e}\,\mathrm{ATT}(g, g + e)
```

where:
- ``Y_{it}(g)`` is the potential outcome at calendar date ``t`` if unit ``i`` adopts treatment at cohort ``g``, and ``Y_{it}(\infty)`` is the never-treated potential outcome.
- ``G_i`` is the unit's first treatment period encoded in the `treatment` column of `pd::PanelData`.
- ``e = t - g`` is relative event time, spaced by the panel calendar step ``\Delta t`` and normalized to zero at `reference_period = -Δt` (equals `-1` on annual panels).
- ``w_{g,e} = n_g / \sum_{g' \in \mathcal{G}_e} n_{g'}`` are cohort-size weights across the set ``\mathcal{G}_e`` of cohorts observed at event time ``e``.

Identification rests on two design assumptions:
1. **No anticipation**: ``\mathbb{E}[Y_{it}(g) - Y_{it}(\infty) \mid G_i = g] = 0`` for all ``t < g``.
2. **Parallel trends**: untreated potential outcomes evolve identically in expectation across treated cohorts and the chosen comparison pool (`:never_treated` or `:not_yet_treated`): ``\mathbb{E}[Y_{it}(\infty) - Y_{i,t-1}(\infty) \mid G_i = g] = \mathbb{E}[Y_{it}(\infty) - Y_{i,t-1}(\infty) \mid G_i \in \mathcal{C}_t]``.

## Empirical Usage

### Heterogeneity-Robust Estimators on Minimum Wage Panel

Compare Callaway–Sant'Anna (`:callaway_santanna`), Sun–Abraham interaction-weighted estimation (`:sun_abraham`; [sun_abraham2021](@cite)), Borusyak–Jaravel–Spiess untreated-subsample imputation (`:bjs`; [borusyak_jaravel_spiess2024](@cite)), and de Chaisemartin–D'Haultfoeuille cohort switching (`:did_multiplegt`; [dechaisemartin_dhaultfoeuille2020](@cite)) on the county minimum-wage panel (`:mpdta`):

```@example did_stag
did_sa  = estimate_did(mpdta, :lemp, :first_treat;
                       method=:sun_abraham, leads=3, horizon=3)
did_bjs = estimate_did(mpdta, :lemp, :first_treat;
                       method=:bjs, leads=3, horizon=3)
did_dcdh = estimate_did(mpdta, :lemp, :first_treat;
                        method=:did_multiplegt, leads=3, horizon=3,
                        n_boot=80, rng=rng)
fig_es = plot_result(did_cs)
report(did_sa)
report(did_bjs)
report(did_dcdh)
```

All four heterogeneity-robust estimators agree on a negative post-adoption teen-employment response that deepens over horizons ``e = 0, 1, 2, 3``, with small, statistically insignificant pre-treatment leads. Calling `plot_result(did_cs)` renders the dynamic event-study trajectory with simultaneous confidence bands:

![Event-study dynamic ATT estimates with confidence bands](../assets/plots/did_event_study.svg)
![Event-study dynamic ATT estimates with confidence bands (dark)](../assets/plots/did_event_study_dark.svg)

### Group-Time ATT Aggregations

Use [`aggte`](@ref) to aggregate stored `(g, t)` estimates and unit-level doubly-robust influence functions into the four Callaway–Sant'Anna summary schemes (`:simple`, `:group`, `:calendar`, and `:dynamic`), optionally toggling `cband=false` for pointwise intervals:

```@example did_stag
agg_simple = aggte(did_cs; type=:simple, seed=42)
agg_group  = aggte(did_cs; type=:group, seed=42)
agg_cal    = aggte(did_cs; type=:calendar, seed=42)
report(agg_simple)
report(agg_group)
report(agg_cal)
```

### Two-Way Fixed-Effects Decomposition

Under heterogeneous dynamic effects, static TWFE aggregates all ``2 \times 2`` cohort comparisons—including forbidden comparisons using already-treated units as controls—which can induce negative weights on some cohort-time cells ([goodman_bacon2021](@cite); [dechaisemartin_dhaultfoeuille2020](@cite)). Diagnose TWFE contamination directly with [`bacon_decomposition`](@ref) and [`test_negative_weights`](@ref):

```@example did_stag
did_twfe = estimate_did(mpdta, :lemp, :first_treat;
                        method=:twfe, leads=3, horizon=3)
bd = bacon_decomposition(mpdta, :lemp, :first_treat)
nw = test_negative_weights(mpdta, :first_treat)
fig_bacon = plot_result(bd)
report(did_twfe)
report(bd)
report(nw)
```

Inspecting `bd` separates clean treated-versus-never-treated pairs from timing-only comparisons, while `nw` reports the exact count and total weight of negatively weighted cohort-time cells:

![Goodman-Bacon 2x2 decomposition of static TWFE weights and estimates](../assets/plots/did_bacon.svg)
![Goodman-Bacon 2x2 decomposition of static TWFE weights and estimates (dark)](../assets/plots/did_bacon_dark.svg)

### Parallel-Trends Sensitivity Analysis

Because pre-trend tests can lack power against smooth post-treatment confounding trends, [rambachan_roth2023](@citet) construct robust confidence sets allowing post-treatment parallel-trends violations ``\delta_{\mathrm{post}}`` bounded by either relative magnitudes (`restriction=:rm`) or second-difference smoothness (`restriction=:sd`, using fixed-length confidence intervals from [armstrong_kolesar2018](@cite)):

```@example did_stag
hd_rm = sensitivity_honest_did(did_cs; restriction=:rm, Mbar=0.5)
hd_sd = sensitivity_honest_did(did_cs; restriction=:sd, M=0.02)
fig_hd = plot_result(hd_rm)
report(hd_rm)
report(hd_sd)
```

The `breakdown_value` summarizes robustness in a single threshold: the smallest trend-violation parameter ``\bar{M}`` (or ``M``) at which the robust confidence interval for a post-treatment effect first crosses zero:

![Rambachan-Roth honest DiD robust versus conventional confidence intervals](../assets/plots/did_honest.svg)
![Rambachan-Roth honest DiD robust versus conventional confidence intervals (dark)](../assets/plots/did_honest_dark.svg)

## Options

### `estimate_did` Keywords

| Keyword | Type | Default | Description |
|:--------|:-----|:--------|:------------|
| `method` | `Symbol` | `:twfe` | Estimator: `:twfe`, `:callaway_santanna`, `:sun_abraham`, `:bjs`, or `:did_multiplegt`. |
| `leads` | `Int` | `0` | Number of pre-treatment event-time leads included before ``e = 0``. |
| `horizon` | `Int` | `5` | Maximum post-treatment event-time horizon ``e \ge 0``. |
| `covariates` | `AbstractVector` | `String[]` | Additional control column names (used in `:twfe` and doubly robust `:callaway_santanna`). |
| `control_group` | `Symbol` | `:never_treated` | Comparison pool: `:never_treated` or `:not_yet_treated`. |
| `cluster` | `Symbol` | `:unit` | Standard error clustering: `:unit`, `:time`, or `:twoway` ([cameron_gelbach_miller2011](@cite)). |
| `conf_level` | `Real` | `0.90` | Confidence interval coverage probability (`DEFAULT_CI_MICRO`). |
| `n_boot` | `Int` | `200` | Bootstrap replications for `method=:did_multiplegt` (unit-level block bootstrap) and `method=:callaway_santanna` with `cband=true` (Mammen multiplier bootstrap). |
| `base_period` | `Symbol` | `:varying` | Pre-period baseline for `:callaway_santanna`: `:varying` (adjacent) or `:universal` (``g - 1``). |
| `cband` | `Bool` | `(method === :callaway_santanna)` | Simultaneous uniform sup-``t`` bands via the multiplier bootstrap of [mammen1993](@cite) (`:callaway_santanna` only); `false` yields pointwise intervals. |
| `collinearity` | `Symbol` | `:omit` | Handling of collinear event-time indicators in `:twfe`: `:omit` or `:error`. |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional integer seed recorded in `manifest` for `:did_multiplegt` and `:callaway_santanna` (`cband=true`). |
| `rng` | `AbstractRNG` | `Random.default_rng()` | Random number generator for bootstrap resampling (`:did_multiplegt` and `:callaway_santanna` with `cband=true`). |

### `aggte` Keywords

| Keyword | Type | Default | Description |
|:--------|:-----|:--------|:------------|
| `type` | `Symbol` | `:dynamic` | Aggregation scheme: `:simple`, `:group`, `:calendar`, or `:dynamic`. |
| `cband` | `Bool` | `(r.band_type === :uniform)` | Simultaneous uniform sup-``t`` bands via the multiplier bootstrap of [mammen1993](@cite) when at least two active coordinates exist; `false` yields pointwise normal intervals. |
| `conf_level` | `Real` | `r.conf_level` | Confidence interval coverage probability in `(0, 1)`. |
| `n_boot` | `Int` | `1000` | Number of multiplier-bootstrap draws for simultaneous bands (`>= 1`). |
| `balance_e` | `Union{Nothing,Int}` | `nothing` | For `:dynamic`, keep only cohorts observed across `0:dt:balance_e` and cap event time at `balance_e`. |
| `min_e` | `Real` | `-Inf` | Lower event-time bound for `:dynamic`. |
| `max_e` | `Real` | `Inf` | Upper event-time bound for `:dynamic`. |
| `rng` | `Union{Nothing,AbstractRNG}` | `nothing` | Optional random number generator for bootstrap draws. |
| `seed` | `Union{Nothing,Integer}` | `nothing` | Optional integer seed overriding `rng`. |

### `sensitivity_honest_did` Keywords

| Keyword | Type | Default | Description |
|:--------|:-----|:--------|:------------|
| `restriction` | `Symbol` | `:rm` | Trend-violation restriction class: `:rm` (relative magnitudes) or `:sd` (smoothness). |
| `Mbar` | `Real` | `1.0` | Dimensionless bound ``\bar{M}`` on post-period trend changes relative to maximal pre-period drift. |
| `M` | `Real` | `0.0` | Smoothness bound ``M`` on second differences ``|\delta_{t+1} - 2\delta_t + \delta_{t-1}| \le M``. |
| `l_vec` | `Union{Nothing,AbstractVector}` | `nothing` | Target post-period linear combination vector for the low-level `(betahat, sigma)` method. |
| `conf_level` | `Real` | `0.90` | Coverage probability (`DEFAULT_CI_MICRO`). |

## Stored Results

`DIDResult{T}` implements `StatsAPI` accessors (`coef`, `stderror`, `confint`, `vcov`, `nobs`), `report`, `plot_result`, `test_pretrend`, and `sensitivity_honest_did`. All diagnostic structs support `report` and `plot_result`.

| Result Type | Key Fields | Description |
|:------------|:-----------|:------------|
| `DIDResult{T}` | `att`, `se`, `ci_lower`, `ci_upper`, `event_times`, `reference_period` | Dynamic event-study estimates, standard errors, intervals, and relative horizons. |
| `DIDResult{T}` | `group_time_att`, `cohorts`, `group_time_axis`, `all_times`, `group_time_se`, `cell_ng`, `cell_infl`, `overall_att`, `overall_se`, `att_vcov` | Calendar-indexed ``(g, t)`` matrix (`group_time_axis == :calendar`), cohort/time grids, cell SEs, weights, unit-level influence functions, aggregate ATT, and full cross-horizon covariance. |
| `DIDResult{T}` | `method`, `control_group`, `base_period`, `cluster`, `band_type`, `crit_value`, `conf_level`, `omitted`, `n_obs`, `n_groups`, `n_treated`, `n_control`, `manifest` | Specification metadata, uniform/pointwise band descriptor and critical value, sample counts, collinearity flags, and reproducibility manifest. |
| `DIDAggResult{T}` | `type`, `overall_att`, `overall_se`, `overall_ci_lower`, `overall_ci_upper`, `att`, `se`, `ci_lower`, `ci_upper`, `coords`, `vcov_mat`, `band_type`, `crit_value`, `conf_level`, `n_obs`, `n_groups`, `method`, `outcome_var`, `treatment_var`, `manifest` | Summary aggregation from [`aggte`](@ref) with component estimates, covariance matrix, simultaneous/pointwise band metadata, and `StatsAPI`/`Tables.jl` accessors. |
| `BaconDecomposition{T}` | `estimates`, `weights`, `comparison_type`, `cohort_i`, `cohort_j`, `overall_att` | Pairwise ``2 \times 2`` DiD estimates, variance weights, pair labels, and static TWFE average. |
| `PretrendTestResult{T}` | `statistic`, `pvalue`, `df`, `pre_coefficients`, `pre_se`, `test_type` | Joint covariance-aware Wald test of zero pre-treatment coefficients (`<: StatsAPI.HypothesisTest`). |
| `NegativeWeightResult{T}` | `has_negative_weights`, `n_negative`, `total_negative_weight`, `weights`, `cohort_time_pairs` | TWFE cell weights and negative-weight summary. |
| `HonestDiDResult{T}` | `Mbar`, `M`, `robust_ci_lower`, `robust_ci_upper`, `original_ci_lower`, `original_ci_upper`, `breakdown_value`, `post_event_times`, `post_att`, `restriction`, `method` | Robust versus conventional post-period confidence bounds and breakdown threshold. |

## Methodology

### Estimator Mechanics

Each heterogeneity-robust estimator prevents already-treated units from acting as controls ([callaway_santanna2021](@cite); [sun_abraham2021](@cite); [borusyak_jaravel_spiess2024](@cite); [dechaisemartin_dhaultfoeuille2020](@cite)):
- **Callaway–Sant'Anna (`:callaway_santanna`)**: computes ``\widehat{\mathrm{ATT}}(g, t)`` from clean ``2 \times 2`` differences against `:never_treated` or `:not_yet_treated` units, stores unit-level doubly-robust influence functions (including covariate adjustment and cohort-share weight uncertainty) in `cell_infl`, computes cohort-size-weighted post-treatment `overall_att`/`overall_se`, forms simultaneous uniform sup-``t`` bands via the two-point multiplier bootstrap of [mammen1993](@cite) when `cband=true`, flags unobserved event-time horizons in `omitted` with `NaN` estimates and bounds (preserving `reference_period` under `base_period=:universal`), and exposes full cross-horizon covariance `att_vcov`.
- **Sun–Abraham (`:sun_abraham`)**: estimates a single saturated TWFE model with cohort-by-event-time indicators, maps `group_time_att` onto the unified sorted `:calendar` `all_times` grid (marking unobserved cells `NaN`), and propagates the full clustered covariance ``V`` through cohort-share aggregation weights ``\Omega`` (`att_vcov = Ω V Ω'`).
- **Borusyak–Jaravel–Spiess (`:bjs`)**: fits unit and time fixed effects solely on untreated observations, imputes ``\hat{Y}_{it}(0) = \hat{\alpha}_i + \hat{\gamma}_t`` for treated cells, and aggregates treated-cell residuals with clustered influence-function covariances on the same `:calendar` `all_times` grid.
- **de Chaisemartin–D'Haultfoeuille (`:did_multiplegt`)**: aggregates cohort-switching differences against clean controls using unit-level block bootstrap (`n_boot`) for full cross-horizon covariance and maps `group_time_att` onto the unified `:calendar` `all_times` grid.

### Sensitivity Bounds

Given the stacked event-study estimator ``\hat{\beta} \sim \mathcal{N}(\tau + \delta, \Sigma)`` with ``\tau_{\mathrm{pre}} = 0``, [`test_pretrend`](@ref) evaluates the full covariance-aware Wald statistic and [`sensitivity_honest_did`](@ref) bounds post-period identification under ``\Delta^{\mathrm{RM}}(\bar{M})`` or ``\Delta^{\mathrm{SD}}(M)`` ([rambachan_roth2023](@cite)):

```math
W_{\mathrm{pre}} = \hat{\beta}_{\mathrm{pre}}'\,\hat{\Sigma}_{\mathrm{pre}}^{-1}\,\hat{\beta}_{\mathrm{pre}} \;\xrightarrow{d}\; \chi^2_{K_{\mathrm{pre}}},
\qquad
\Delta^{\mathrm{RM}}(\bar{M}) = \left\{\delta : |\delta_{t+1} - \delta_t| \le \bar{M} \max_{s < 0} |\delta_{s+1} - \delta_s| \;\forall\, t \ge 0\right\}
```

where:
- ``\hat{\beta}_{\mathrm{pre}}`` and ``\hat{\Sigma}_{\mathrm{pre}}`` are the pre-treatment event-study estimates and their ``K_{\mathrm{pre}} \times K_{\mathrm{pre}}`` covariance submatrix extracted from `att_vcov`.
- ``\delta`` is the vector of differential trend deviations across pre- and post-treatment horizons.
- Under `:rm`, identified-set endpoints are computed in closed form (matching the union-of-polyhedra LP bounds) and widened with delta-method standard errors (`method=:delta_id`), serving as a documented pointwise-coverage interim approximation to the Andrews–Roth–Pakes conditional moment-inequality confidence set; under `:sd`, optimal affine weights produce exact Armstrong–Kolesár fixed-length confidence intervals (`method=:flci`; [armstrong_kolesar2018](@cite)), and bisection determines `breakdown_value`.

### Error Diagnostics

- `ArgumentError`: thrown for unrecognized `method`, `control_group`, `cluster`, `base_period`, `collinearity`, `restriction`, or `aggte` `type` tokens; `cband=true` with a non-`:callaway_santanna` estimator; calling `aggte` on a `DIDResult` without `group_time_att` and `cell_infl`; negative `leads` or `horizon`; missing `outcome`/`treatment` columns; `n_boot < 1`; or calling `sensitivity_honest_did` without at least one pre-treatment and one post-treatment horizon.
- Specification warnings: `sensitivity_honest_did` warns when applied to `base_period=:varying` (where the adjacent-period ``e = -1`` placebo differs from universal normalization) or when `att_vcov === nothing`; use `base_period=:universal` with `:callaway_santanna` prior to sensitivity analysis.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Event-Study Local Projections](@ref event_study_lp), [Regression Discontinuity Designs](@ref regression_discontinuity), [Static Linear Panel Models](@ref static_panel), [Regression Econometrics API](@ref api_regression), [API Reference](@ref api_page).
