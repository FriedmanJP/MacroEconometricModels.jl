# [Event-Study Local Projections](@id event_study_lp)

Event-study local projections estimate dynamic causal impulse responses in panel data by regressing horizon-specific long differences ``Y_{i,t+h} - Y_{i,t-1}`` on treatment-switching indicators ``\Delta D_{it}`` with calendar-time fixed effects and clean control samples. `MacroEconometricModels.jl` provides [`estimate_did_event_study`](@ref) for dynamic event-study local projections with lagged outcome controls and [`estimate_did_lp`](@ref) for the full Dube–Girardi–Jordà–Taylor LP-DiD framework supporting clean controls, pre-mean differencing, inverse-propensity reweighting, balanced sample composition, non-absorbing or one-off treatments, and pooled horizon averages.

## Syntax

```julia
# Event-study local projections with lagged outcome controls
es = estimate_did_event_study(pd, outcome, treatment;
                              horizon=5, leads=3, lags=4,
                              covariates=String[], cluster=:unit,
                              conf_level=0.90)

# LP-DiD clean-control local projections (absorbing, non-absorbing, one-off)
lp = estimate_did_lp(pd, outcome, treatment;
                     horizon=5, leads=3, y_lags=0, dy_lags=0,
                     covariates=String[], control_group=:all,
                     treatment_type=:absorbing, stabilization_window=nothing,
                     first_treat_only=false, pre_mean_diff=nothing,
                     reweight=false, balanced_composition=false,
                     cluster=:unit, conf_level=0.90, output=:both,
                     post_pooled=nothing, pre_pooled=nothing)
```

## Quick Start

```@setup eslp_did
using MacroEconometricModels, DataFrames, LinearAlgebra, Random, Statistics
rng = Xoshiro(20260510)
ddcg = load_example(:ddcg)
```

Load the Acemoglu, Naidu, Restrepo, and Robinson (2019) democracy–GDP panel (`load_example(:ddcg)`: 184 countries observed from 1960 to 2010 with log GDP per capita `y` and binary democracy status `dem`; [acemoglu_naidu_restrepo_robinson2019](@cite)), and estimate the dynamic effect of democratization with LP-DiD ([dube_girardi_jorda_taylor2023](@cite)) including pooled post-treatment aggregation:

```@example eslp_did
lp_dem = estimate_did_lp(ddcg, :y, :dem;
                         leads=4, horizon=6, y_lags=2,
                         post_pooled=(0, 6))
report(lp_dem)
```

Estimate the companion event-study local projection with four lagged outcome controls via [`estimate_did_event_study`](@ref) and inspect the joint pre-trend diagnostic:

```@example eslp_did
es_dem = estimate_did_event_study(ddcg, :y, :dem;
                                  leads=4, horizon=6, lags=4)
report(es_dem)
report(test_pretrend(es_dem))
```

## Model Specification

For each relative horizon ``h \in \{-L_{\mathrm{pre}}, \dots, -2, 0, 1, \dots, H\}`` (normalized to zero at ``h = -1``), event-study local projections and LP-DiD fit a separate long-differenced cross-sectional panel regression restricted to the horizon-``h`` clean control sample ``\mathrm{CCS}_h`` ([jorda2005](@cite); [dube_girardi_jorda_taylor2023](@cite)):

```math
Y_{i,t+h} - Y_{i,t-1} = \gamma_t^h + \beta_h\,\Delta D_{it} + X_{it}' \delta^h + \varepsilon_{i,t+h},
\qquad (i, t) \in \mathrm{CCS}_h
```

where:
- ``Y_{i,t+h} - Y_{i,t-1}`` is the ``(h + 1)``-period long difference from baseline ``t - 1`` (eliminating additive time-invariant unit fixed effects ``\alpha_i`` without within-panel Nickell bias), replaced by ``Y_{i,t+h} - \bar{Y}_{i, \mathrm{pre}}`` when `pre_mean_diff` is enabled.
- ``\Delta D_{it} = D_{it} - D_{i,t-1}`` equals ``1`` at treatment onset and ``0`` for untreated comparison units.
- ``\gamma_t^h`` is a horizon-specific calendar-time fixed effect absorbing aggregate macro shocks.
- ``X_{it}`` collects optional covariates (`covariates`), lagged outcome levels (`lags` or `y_lags`), and lagged outcome differences (`dy_lags`).
- ``\mathrm{CCS}_h`` is the clean control sample excluding already-treated units (and units switching status inside the horizon window), ensuring positive variance weights even under staggered adoption and dynamic treatment heterogeneity.

## Empirical Usage

### Inverse-Propensity Reweighting

Under staggered adoption, ordinary least squares on ``\mathrm{CCS}_h`` weights cohorts proportionally to conditional treatment variance. Passing `reweight=true` applies inverse-propensity-score weights so ``\hat{\beta}_h`` targets the equally weighted average treatment effect on the treated across cohorts, while `balanced_composition=true` fixes the estimation sample across all horizons ``h`` so dynamic paths are not distorted by changing cohort composition ([dube_girardi_jorda_taylor2023](@cite)):

```@example eslp_did
lp_rw = estimate_did_lp(ddcg, :y, :dem;
                        leads=3, horizon=5, y_lags=2,
                        reweight=true, balanced_composition=true,
                        pre_pooled=(-3, -2), post_pooled=(0, 5))
report(lp_rw)
```

Calling `plot_result` on an `EventStudyLP` or `LPDiDResult` draws the dynamic pre- and post-treatment impulse path with horizon-by-horizon confidence bands:

![Event-study local projection impulse path across pre- and post-treatment horizons](../assets/plots/eslp_event_study.svg)
![Event-study local projection impulse path across pre- and post-treatment horizons (dark)](../assets/plots/eslp_event_study_dark.svg)

### Non-Absorbing Transitions

In long macroeconomic panels where countries can transition into and out of democracy, `treatment_type=:non_absorbing` with `stabilization_window=L` restricts clean controls and treated switchers to units whose treatment status remained stable for at least ``L`` pre-event periods. Setting `pre_mean_diff=3` averages ``Y_{i,t-3}, Y_{i,t-2}, Y_{i,t-1}`` as the pre-treatment baseline to reduce transitory noise at ``t - 1``:

```@example eslp_did
lp_na = estimate_did_lp(ddcg, :y, :dem;
                        leads=3, horizon=5,
                        treatment_type=:non_absorbing,
                        stabilization_window=4,
                        pre_mean_diff=3,
                        post_pooled=(1, 5))
report(lp_na)
```

### Lagged Outcome Controls

Comparing specifications with outcome-level lags (`y_lags`) versus first-difference lags (`dy_lags`) diagnoses whether pre-treatment dips (Ashenfelter-style dynamics prior to regime transitions; [acemoglu_naidu_restrepo_robinson2019](@cite)) drive the estimated long-run effect of democratization on GDP per capita:

```@example eslp_did
lp_dyn = estimate_did_lp(ddcg, :y, :dem;
                         leads=4, horizon=6,
                         y_lags=1, dy_lags=2,
                         control_group=:not_yet_treated,
                         cluster=:unit,
                         post_pooled=(0, 6))
report(lp_dyn)
```

Controlling for pre-transition GDP levels and growth dynamics attenuates pre-event leads toward zero while preserving the gradual positive growth trajectory following democratization.

## Options

### `estimate_did_event_study` Keywords

| Keyword | Type | Default | Description |
|:--------|:-----|:--------|:------------|
| `horizon` | `Int` | `5` | Maximum post-treatment impulse horizon ``H \ge 0``. |
| `leads` | `Int` | `3` | Number of pre-treatment leads included before ``h = 0``. |
| `lags` | `Int` | `4` | Number of lagged outcome controls ``Y_{i,t-1}, \dots, Y_{i,t-\ell}``. |
| `covariates` | `AbstractVector` | `String[]` | Additional covariate column names in `pd`. |
| `cluster` | `Symbol` | `:unit` | Standard-error clustering level: `:unit`, `:time`, or `:twoway` ([cameron_gelbach_miller2011](@cite)). |
| `conf_level` | `Real` | `0.90` | Confidence interval coverage probability (`DEFAULT_CI_MICRO`). |

### `estimate_did_lp` Keywords

| Keyword | Type | Default | Description |
|:--------|:-----|:--------|:------------|
| `horizon` | `Int` | `5` | Maximum post-treatment horizon ``H \ge 0``. |
| `leads` | `Int` | `3` | Number of pre-treatment leads included for pre-trend diagnostics. |
| `y_lags` | `Int` | `0` | Number of lagged outcome level controls ``Y_{i,t-\ell}``. |
| `dy_lags` | `Int` | `0` | Number of lagged outcome difference controls ``\Delta Y_{i,t-\ell}``. |
| `covariates` | `AbstractVector` | `String[]` | Additional covariate column names included at each horizon. |
| `control_group` | `Symbol` | `:all` | Clean control pool: `:all`, `:never_treated`, or `:not_yet_treated`. |
| `treatment_type` | `Symbol` | `:absorbing` | Treatment regime: `:absorbing`, `:non_absorbing`, or `:one_off`. |
| `stabilization_window` | `Union{Nothing,Int}` | `nothing` | Pre-treatment stabilization length ``L \ge 1`` (required for `:non_absorbing` and `:one_off`). |
| `first_treat_only` | `Bool` | `false` | Restrict treated events to each unit's initial adoption episode. |
| `pre_mean_diff` | `Union{Nothing,Symbol,Int}` | `nothing` | Pre-mean differencing baseline: `nothing` (``Y_{i,t-1}``), `:max`, or integer window `k`. |
| `reweight` | `Bool` | `false` | Apply inverse-propensity reweighting for equally weighted ATT aggregation. |
| `balanced_composition` | `Bool` | `false` | Hold the estimation sample constant across all horizons. |
| `cluster` | `Symbol` | `:unit` | Standard-error clustering level: `:unit`, `:time`, or `:twoway`. |
| `conf_level` | `Real` | `0.90` | Confidence interval coverage probability (`DEFAULT_CI_MICRO`). |
| `output` | `Symbol` | `:both` | Compute `:both` event-study and pooled estimates, `:event` only, or `:pooled` only. |
| `post_pooled` | `Union{Nothing,Tuple{Int,Int}}` | `nothing` | Post-treatment horizon window `(h_start, h_end)` for pooled average estimation. |
| `pre_pooled` | `Union{Nothing,Tuple{Int,Int}}` | `nothing` | Pre-treatment window `(k_start, k_end)` for pooled pre-trend estimation. |

## Stored Results

Both `EventStudyLP{T}` and `LPDiDResult{T}` subtype `AbstractFrequentistResult`, support `coef`, `stderror`, `confint`, `nobs`, `report`, and `plot_result`, and default to 90% confidence intervals (`DEFAULT_CI_MICRO`). `EventStudyLP{T}` also supports `test_pretrend` and `sensitivity_honest_did`.

| Struct | Key Fields | Description |
|:-------|:-----------|:------------|
| `EventStudyLP{T}` | `coefficients`, `se`, `ci_lower`, `ci_upper`, `event_times`, `reference_period` | Dynamic impulse coefficients, standard errors, intervals, and horizon index. |
| `EventStudyLP{T}` | `B`, `residuals_per_h`, `vcov`, `T_eff`, `lags`, `leads`, `horizon`, `clean_controls` | Per-horizon regression vectors, residuals, covariances, and effective observation counts. |
| `LPDiDResult{T}` | `coefficients`, `se`, `ci_lower`, `ci_upper`, `event_times`, `reference_period`, `nobs_per_horizon` | Event-study impulse path, standard errors, confidence bounds, and per-horizon sample sizes. |
| `LPDiDResult{T}` | `pooled_post`, `pooled_pre`, `vcov`, `specification`, `pmd`, `reweight`, `nocomp`, `ylags`, `dylags` | Pooled window summaries (`NamedTuple` with `coef`, `se`, `ci_lower`, `ci_upper`, `nobs`) and specification flags. |

## Methodology

### Clean Control Identification

For absorbing staggered adoption, an observation ``(i, t)`` belongs to the clean control sample ``\mathrm{CCS}_h`` at horizon ``h \ge 0`` if unit ``i`` either transitions into treatment at date ``t`` (``\Delta D_{it} = 1``) or remains strictly untreated throughout ``[t, t + h]`` (``D_{i, t+h} = 0``), excluding all previously treated units from entering as controls ([dube_girardi_jorda_taylor2023](@cite)). For pooled post-treatment estimation over window ``[h_1, h_2]``, LP-DiD replaces the single-horizon dependent variable with the window average:

```math
\bar{Y}_{i, t + [h_1, h_2]} - Y_{i, t-1}
= \frac{1}{h_2 - h_1 + 1}\sum_{h=h_1}^{h_2} Y_{i, t+h} - Y_{i, t-1}
= \gamma_t^{\mathrm{pool}} + \beta_{\mathrm{pool}}\,\Delta D_{it} + X_{it}'\delta^{\mathrm{pool}} + u_{it}
```

where:
- ``\bar{Y}_{i, t + [h_1, h_2]}`` averages the outcome over horizons ``h_1 \le h \le h_2`` within the clean control sample for ``h_2``.
- ``\beta_{\mathrm{pool}}`` estimates the average dynamic treatment effect across the post-treatment window with a single clustered regression, avoiding cross-horizon covariance approximation.
- When `reweight=true`, each treated observation receives weight ``w_{it} = 1`` and each clean control receives ``w_{it} = \hat{p}_t / (1 - \hat{p}_t)`` based on the period-``t`` empirical switching propensity ``\hat{p}_t``, matching equally weighted ATT aggregation across cohorts.

### Clustered Inference

Because horizon-``h`` long differences overlap across consecutive dates within the same entity, standard errors default to entity-level clustering (`cluster=:unit`), with optional time clustering (`:time`) or Cameron–Gelbach–Miller two-way clustering (`:twoway`; [cameron_gelbach_miller2011](@cite)).

### Error Diagnostics

- `ArgumentError`: thrown for negative `horizon`, `leads`, `lags`, `y_lags`, or `dy_lags`; invalid `control_group`, `treatment_type`, `output`, or `cluster` symbols; setting `stabilization_window` under `treatment_type=:absorbing` or omitting `stabilization_window >= 1` under `:non_absorbing` or `:one_off`; or referencing missing column names in `pd`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Staggered Difference-in-Differences](@ref difference_in_differences), [Regression Discontinuity Designs](@ref regression_discontinuity), [Static Linear Panel Models](@ref static_panel), [Regression Econometrics API](@ref api_regression), [API Reference](@ref api_page).
