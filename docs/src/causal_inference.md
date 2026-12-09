# [Difference-in-Differences, Event Studies & RDD](@id causal_inference)

`MacroEconometricModels.jl` implements design-based causal inference for panel and cross-sectional data: heterogeneity-robust staggered Difference-in-Differences ([`estimate_did`](@ref)), Goodman–Bacon and negative-weight diagnostics ([`bacon_decomposition`](@ref), [`test_pretrend`](@ref), [`test_negative_weights`](@ref)), Rambachan–Roth parallel-trends sensitivity analysis ([`sensitivity_honest_did`](@ref)), event-study local projections and LP-DiD ([`estimate_did_event_study`](@ref), [`estimate_did_lp`](@ref)), and sharp or fuzzy local-polynomial Regression Discontinuity Designs ([`estimate_rdd`](@ref)). All DiD estimators return a unified [`DIDResult`](@ref) carrying full cross-horizon covariances for joint pre-trend testing and honest sensitivity bands.

## Syntax

```julia
# 1. Staggered Difference-in-Differences (5 estimators)
res = estimate_did(pd, outcome, treatment;
                   method=:twfe, leads=0, horizon=5, covariates=String[],
                   control_group=:never_treated, cluster=:unit,
                   conf_level=0.90, n_boot=200, base_period=:varying,
                   collinearity=:omit, seed=nothing, rng=Random.default_rng())
# method ∈ {:twfe, :callaway_santanna, :sun_abraham, :bjs, :did_multiplegt}

# 2. Parallel-trends diagnostics & Rambachan–Roth sensitivity
bd  = bacon_decomposition(pd, outcome, treatment)
pt  = test_pretrend(res)
nw  = test_negative_weights(pd, treatment)
hd  = sensitivity_honest_did(res; restriction=:rm, Mbar=1.0, M=0.0, conf_level=0.90)
hd0 = sensitivity_honest_did(betahat, sigma; num_pre=p, num_post=q,
                             restriction=:rm, Mbar=1.0, M=0.0, l_vec=nothing,
                             conf_level=0.90)

# 3. Event-study local projections & LP-DiD
es  = estimate_did_event_study(pd, outcome, treatment;
                               horizon=5, leads=3, lags=4,
                               covariates=String[], cluster=:unit, conf_level=0.90)
lp  = estimate_did_lp(pd, outcome, treatment;
                      horizon=5, leads=3, y_lags=0, dy_lags=0,
                      covariates=String[], control_group=:all,
                      treatment_type=:absorbing, stabilization_window=nothing,
                      first_treat_only=false, pre_mean_diff=nothing,
                      reweight=false, balanced_composition=false,
                      cluster=:unit, conf_level=0.90, output=:both,
                      post_pooled=nothing, pre_pooled=nothing)

# 4. Sharp & fuzzy Regression Discontinuity Design
rd  = estimate_rdd(y, running;
                   cutoff=0.0, fuzzy=nothing, kernel=:triangular, p=1,
                   h=nothing, b=nothing, conf_level=0.90)
```

## Quick Start

```@setup causal
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(2026)

sim_did = dgp_staggered_did(rng; cohorts=[6, 10, 14], N=90, T=18,
                            never_treated_share=0.35)
pd_did = xtset(sim_did.df, :id, :time)

n_rd = 600
x_rd = 2.0 .* rand(rng, n_rd) .- 1.0
y_rd = 0.5 .+ 1.2 .* x_rd .- 0.4 .* x_rd .^ 2 .+ 1.5 .* (x_rd .>= 0.0) .+
       0.4 .* randn(rng, n_rd)
d_fuz = Float64.(rand(rng, n_rd) .< (0.2 .+ 0.55 .* (x_rd .>= 0.0)))
y_fuz = 0.3 .+ 0.8 .* x_rd .+ 2.0 .* d_fuz .+ 0.4 .* randn(rng, n_rd)
```

Estimate staggered dynamic treatment effects with Callaway–Sant'Anna (`method=:callaway_santanna`) on a panel created with [`xtset`](@ref) and inspect the event-study and aggregate ATT table:

```@example causal
did_cs = estimate_did(pd_did, :y, :cohort;
                      method=:callaway_santanna, leads=3, horizon=4,
                      base_period=:universal)
report(did_cs)
```

Run an LP-DiD clean-control event study with pooled post-treatment aggregation ([`estimate_did_lp`](@ref)):

```@example causal
lpdid = estimate_did_lp(pd_did, :y, :cohort;
                        leads=3, horizon=4, control_group=:not_yet_treated,
                        post_pooled=(0, 4))
report(lpdid)
```

Estimate a sharp Regression Discontinuity jump at ``c = 0`` with MSE-optimal bandwidth selection and Calonico–Cattaneo–Titiunik robust bias-corrected inference ([`estimate_rdd`](@ref)):

```@example causal
rd_sharp = estimate_rdd(y_rd, x_rd; cutoff=0.0)
report(rd_sharp)
```

## Specification & Usage

### Staggered Difference-in-Differences & Diagnostics

Under staggered adoption, unit ``i`` first enters absorbing treatment at cohort date ``G_i \in \mathcal{G}`` (with ``G_i = 0`` or `NaN` denoting never-treated units). The target estimands are cohort-time average treatment effects on the treated and their cohort-size-weighted event-time aggregations:

```math
\mathrm{ATT}(g, t) = \mathbb{E}\!\left[Y_{it}(g) - Y_{it}(\infty) \mid G_i = g\right], \qquad \theta_{\mathrm{es}}(e) = \sum_{g \in \mathcal{G}} w_{g,e}\,\mathrm{ATT}(g, g + e)
```

where:
- ``Y_{it}(g)`` is the potential outcome at period ``t`` if unit ``i`` adopts treatment at date ``g``, and ``Y_{it}(\infty)`` is the never-treated potential outcome,
- ``G_i`` is the treatment adoption cohort encoded in the `treatment` column of `pd::PanelData`,
- ``e = t - g`` is relative event time, normalized at `reference_period = -1` under `:universal` base periods,
- ``w_{g,e} = n_g / \sum_{g' \in \mathcal{G}_e} n_{g'}`` are cohort-size weights over cohorts observed at event time ``e``.

Five estimators share the unified [`estimate_did`](@ref) entry point: `:twfe` (dynamic two-way fixed effects), `:callaway_santanna` ([callaway_santanna2021](@cite)), `:sun_abraham` (saturated cohort-by-event-time interaction weights, [sun_abraham2021](@cite)), `:bjs` (untreated-subsample fixed-effects imputation, [borusyak_jaravel_spiess2024](@cite)), and `:did_multiplegt` (cohort-switching estimator with unit block bootstrap, [dechaisemartin_dhaultfoeuille2020](@cite)). Compare estimators and run the joint pre-trend Wald test, Goodman–Bacon decomposition, and Rambachan–Roth sensitivity check:

```@example causal
did_sa  = estimate_did(pd_did, :y, :cohort; method=:sun_abraham, leads=3, horizon=4)
did_bjs = estimate_did(pd_did, :y, :cohort; method=:bjs, leads=3, horizon=4)
bd = bacon_decomposition(pd_did, :y, :cohort)
pt = test_pretrend(did_cs)
nw = test_negative_weights(pd_did, :cohort)
hd = sensitivity_honest_did(did_cs; restriction=:rm, Mbar=1.0)

(overall_cs = round(did_cs.overall_att; digits=3),
 overall_sa = round(did_sa.overall_att; digits=3),
 overall_bjs = round(did_bjs.overall_att; digits=3),
 true_att = round(sim_did.overall_att; digits=3),
 pretrend_p = round(pt.pvalue; digits=3),
 neg_weights = nw.n_negative,
 breakdown_Mbar = round(hd.breakdown_value; digits=3))
```

All three heterogeneity-robust estimators track the true heterogeneous ATT closely (`overall_cs`, `overall_sa`, `overall_bjs` vs. `true_att`), while the joint covariance-aware pre-trend test (`test_pretrend`) fails to reject parallel trends. Inspecting `bacon_decomposition` and `sensitivity_honest_did` quantifies how much static TWFE relies on forbidden already-treated comparisons and how large post-treatment trend violations (`breakdown_Mbar`) would have to be to overturn significance.

![Event-study dynamic ATT estimates with confidence bands](assets/plots/did_event_study.svg)
![Event-study dynamic ATT estimates with confidence bands (dark)](assets/plots/did_event_study_dark.svg)

![Goodman-Bacon 2x2 decomposition of static TWFE weights and estimates](assets/plots/did_bacon.svg)
![Goodman-Bacon 2x2 decomposition of static TWFE weights and estimates (dark)](assets/plots/did_bacon_dark.svg)

![Rambachan-Roth honest DiD robust versus conventional confidence intervals](assets/plots/did_honest.svg)
![Rambachan-Roth honest DiD robust versus conventional confidence intervals (dark)](assets/plots/did_honest_dark.svg)

### Event Study Local Projections & LP-DiD

[`estimate_did_event_study`](@ref) ([jorda2005](@cite), [acemoglu_naidu_restrepo_robinson2019](@cite)) and [`estimate_did_lp`](@ref) ([dube_girardi_jorda_taylor2023](@cite)) estimate dynamic impulse paths by running separate long-differenced horizon regressions on the treatment-switching indicator ``\Delta D_{it} = D_{it} - D_{i,t-1}`` with time fixed effects (long differencing eliminates additive unit fixed effects):

```math
Y_{i,t+h} - Y_{i,t-1} = \gamma_t^h + \beta_h \Delta D_{it} + X_{it}' \delta^h + \varepsilon_{i,t+h}, \qquad (i,t) \in \mathrm{CCS}_h
```

where:
- ``Y_{i,t+h} - Y_{i,t-1}`` is the long difference from base period ``t - 1`` (or from a pre-mean baseline when `pre_mean_diff` is set in `estimate_did_lp`),
- ``\Delta D_{it}`` equals ``1`` at treatment onset and ``0`` for clean controls,
- ``\gamma_t^h`` is a horizon-specific calendar-time fixed effect,
- ``X_{it}`` collects optional covariates, lagged outcomes (`lags` or `y_lags`), and lagged outcome differences (`dy_lags`),
- ``\mathrm{CCS}_h`` is the clean control sample excluding already-treated units (and, in `estimate_did_lp`, units switching within the post horizon ``h`` or stabilization window ``L``).

```@example causal
eslp = estimate_did_event_study(pd_did, :y, :cohort; leads=3, horizon=4, lags=2)
report(eslp)
```

`estimate_did_event_study` reports per-horizon dynamic coefficients with unit-clustered standard errors, while `estimate_did_lp` adds absorbing, non-absorbing, and one-off treatment designs, pre-mean differencing (`pre_mean_diff`), IPW reweighting (`reweight=true`), balanced composition (`balanced_composition=true`), and pooled pre/post windows (`pre_pooled`, `post_pooled`).

![Event-study local projection impulse path across pre- and post-treatment horizons](assets/plots/eslp_event_study.svg)
![Event-study local projection impulse path across pre- and post-treatment horizons (dark)](assets/plots/eslp_event_study_dark.svg)

### Sharp & Fuzzy Regression Discontinuity

When treatment assignment changes discontinuously at a known cutoff ``c`` in a continuous running variable ``X_i``, [`estimate_rdd`](@ref) identifies the local average treatment effect at ``X_i = c`` via one-sided kernel-weighted local polynomials of order ``p``:

```math
\tau_{\mathrm{sharp}} = \lim_{x \downarrow c} \mathbb{E}[Y_i \mid X_i = x] - \lim_{x \uparrow c} \mathbb{E}[Y_i \mid X_i = x], \qquad \tau_{\mathrm{fuzzy}} = \frac{\lim_{x \downarrow c} \mathbb{E}[Y_i \mid X_i = x] - \lim_{x \uparrow c} \mathbb{E}[Y_i \mid X_i = x]}{\lim_{x \downarrow c} \mathbb{E}[D_i \mid X_i = x] - \lim_{x \uparrow c} \mathbb{E}[D_i \mid X_i = x]}
```

where:
- ``Y_i`` is the scalar outcome, ``X_i`` is the continuous running variable, and ``c`` is the policy threshold (`cutoff`),
- ``D_i`` is the realized treatment indicator supplied via `fuzzy` in a fuzzy RD design (identifying the complier LATE at ``c`` as a local Wald ratio),
- ``\tau_{\mathrm{sharp}}`` and ``\tau_{\mathrm{fuzzy}}`` are estimated conventionally at bandwidth ``h`` and bias-corrected using an order-``(p+1)`` pilot polynomial at bandwidth ``b``.

```@example causal
rd_fuzzy = estimate_rdd(y_fuz, x_rd; cutoff=0.0, fuzzy=d_fuz, kernel=:triangular, p=1)
(sharp_bc = round(rd_sharp.tau_bias_corrected; digits=3),
 sharp_ci_robust = round.(rd_sharp.ci_robust; digits=3),
 fuzzy_bc = round(rd_fuzzy.tau_bias_corrected; digits=3),
 fuzzy_first_stage = round(rd_fuzzy.first_stage; digits=3),
 n_window = (rd_sharp.n_left, rd_sharp.n_right))
```

Always report `tau_bias_corrected`, `se_robust`, and `ci_robust` rather than the conventional interval: at the MSE-optimal bandwidth `h`, leading smoothing bias is non-negligible and conventional intervals under-cover. Continuity of the running-variable density across `cutoff` can be screened visually via [`estimate_kde`](@ref) ([Binscatter, Kernel & Series Nonparametrics](@ref nonparametric)) alongside the effective left/right counts `(n_left, n_right)`.

## Options

### Staggered DiD & Honest Sensitivity

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:twfe` | DiD estimator: `:twfe`, `:callaway_santanna`, `:sun_abraham`, `:bjs`, or `:did_multiplegt`. |
| `leads` | `Int` | `0` (`3` in LP) | Number of pre-treatment event-time leads included before period `0`. |
| `horizon` | `Int` | `5` | Maximum post-treatment event-time horizon. |
| `covariates` | `AbstractVector` | `String[]` | Additional control column names (used in `:twfe`, event-study LP, and LP-DiD). |
| `control_group` | `Symbol` | `:never_treated` (`:all` in `estimate_did_lp`) | Comparison units: `:never_treated`, `:not_yet_treated`, or `:all` (LP-DiD). |
| `cluster` | `Symbol` | `:unit` | Standard error clustering: `:unit`, `:time`, or `:twoway` ([cameron_gelbach_miller2011](@cite)). |
| `conf_level` | `Real` | `0.90` | Confidence interval coverage probability (`DEFAULT_CI_MICRO`). |
| `n_boot` | `Int` | `200` | Unit-level block bootstrap replications for `method=:did_multiplegt`. |
| `base_period` | `Symbol` | `:varying` | Pre-period baseline for `:callaway_santanna`: `:varying` (adjacent) or `:universal` (`g - 1`). |
| `collinearity` | `Symbol` | `:omit` | Handling of collinear event-time indicators in `:twfe`: `:omit` or `:error`. |
| `restriction` | `Symbol` | `:rm` | Rambachan–Roth trend class in `sensitivity_honest_did`: `:rm` (relative magnitudes) or `:sd` (smoothness). |
| `Mbar` | `Real` | `1.0` | Dimensionless relative-magnitude bound ``\bar{M}`` for `restriction=:rm`. |
| `M` | `Real` | `0.0` | Second-difference smoothness bound ``M`` (outcome units per period squared) for `restriction=:sd`. |
| `l_vec` | `Union{Nothing,AbstractVector}` | `nothing` | Target post-period linear combination weights in low-level `sensitivity_honest_did` (`e_1` when `nothing`). |

### Event Study LP & LP-DiD

| Keyword | Type | Default | Description |
|---|---|---|---|
| `lags` | `Int` | `4` | Lagged outcome controls ``Y_{i,t-\ell}`` in `estimate_did_event_study`. |
| `y_lags` | `Int` | `0` | Lagged outcome levels included as controls in `estimate_did_lp`. |
| `dy_lags` | `Int` | `0` | Lagged outcome differences ``\Delta Y_{i,t-\ell}`` included in `estimate_did_lp`. |
| `treatment_type` | `Symbol` | `:absorbing` | Treatment dynamics in `estimate_did_lp`: `:absorbing`, `:non_absorbing`, or `:one_off`. |
| `stabilization_window` | `Union{Nothing,Int}` | `nothing` | Stabilization length ``L \ge 1`` required when `treatment_type` is `:non_absorbing` or `:one_off`. |
| `first_treat_only` | `Bool` | `false` | Restrict `estimate_did_lp` to the first treatment onset per unit. |
| `pre_mean_diff` | `Union{Nothing,Symbol,Int}` | `nothing` | Pre-mean differencing baseline: `nothing` (``Y_{i,t-1}``), `:max` (all pre-periods), or integer window `k`. |
| `reweight` | `Bool` | `false` | Apply inverse-propensity reweighting for equally weighted ATE in `estimate_did_lp`. |
| `balanced_composition` | `Bool` | `false` | Restrict `estimate_did_lp` to observations present in the clean control sample at every horizon. |
| `output` | `Symbol` | `:both` | Compute `:both` event-study and pooled estimates, `:event` only, or `:pooled` only. |
| `post_pooled` | `Union{Nothing,Tuple{Int,Int}}` | `nothing` | Horizon window `(h_start, h_end)` for pooled post-treatment estimation. |
| `pre_pooled` | `Union{Nothing,Tuple{Int,Int}}` | `nothing` | Pre-treatment window `(k_start, k_end)` for pooled pre-trend estimation. |

### Regression Discontinuity

| Keyword | Type | Default | Description |
|---|---|---|---|
| `cutoff` | `Real` | `0.0` | Threshold ``c`` in the running variable. |
| `fuzzy` | `Union{Nothing,AbstractVector}` | `nothing` | Realized treatment vector for fuzzy RD (`nothing` estimates sharp RD). |
| `kernel` | `Symbol` | `:triangular` | Boundary kernel: `:triangular` (MSE-optimal), `:epanechnikov`, or `:uniform`. |
| `p` | `Int` | `1` | Local-polynomial order on each side of `cutoff` (`1` = local linear). |
| `h` | `Union{Nothing,Real}` | `nothing` | Main bandwidth (`nothing` uses MSE-optimal plug-in rule). |
| `b` | `Union{Nothing,Real}` | `nothing` | Pilot bandwidth for order-``(p+1)`` bias estimation (`nothing` selects plug-in pilot ``b \ge h``). |

## Stored Results

| Result Type | Key Fields | Accessors & Verbs |
|---|---|---|
| `DIDResult{T}` | `att`, `se`, `ci_lower`, `ci_upper`, `event_times`, `reference_period`, `group_time_att`, `cohorts`, `overall_att`, `overall_se`, `att_vcov`, `method`, `control_group`, `base_period`, `cluster`, `conf_level`, `omitted`, `n_obs`, `n_groups`, `n_treated`, `n_control`, `manifest` | `coef`, `stderror`, `confint`, `vcov`, `nobs`, `report`, `plot_result`, `test_pretrend`, `sensitivity_honest_did` |
| `EventStudyLP{T}` | `coefficients`, `se`, `ci_lower`, `ci_upper`, `event_times`, `reference_period`, `B`, `residuals_per_h`, `vcov`, `T_eff`, `lags`, `leads`, `horizon`, `clean_controls`, `cluster`, `conf_level`, `data` | `coef`, `stderror`, `confint`, `nobs`, `report`, `plot_result`, `test_pretrend`, `sensitivity_honest_did` |
| `LPDiDResult{T}` | `coefficients`, `se`, `ci_lower`, `ci_upper`, `event_times`, `reference_period`, `nobs_per_horizon`, `pooled_post`, `pooled_pre`, `vcov`, `specification`, `pmd`, `reweight`, `nocomp`, `ylags`, `dylags`, `pre_window`, `post_window`, `cluster`, `conf_level`, `data` | `coef`, `stderror`, `confint`, `nobs`, `report`, `plot_result` |
| `BaconDecomposition{T}` | `estimates`, `weights`, `comparison_type`, `cohort_i`, `cohort_j`, `overall_att` | `report`, `plot_result` |
| `PretrendTestResult{T}` | `statistic`, `pvalue`, `df`, `pre_coefficients`, `pre_se`, `test_type` | `pvalue`, `report`, `plot_result` |
| `NegativeWeightResult{T}` | `has_negative_weights`, `n_negative`, `total_negative_weight`, `weights`, `cohort_time_pairs` | `report`, `plot_result` |
| `HonestDiDResult{T}` | `Mbar`, `M`, `robust_ci_lower`, `robust_ci_upper`, `original_ci_lower`, `original_ci_upper`, `breakdown_value`, `post_event_times`, `post_att`, `conf_level`, `restriction`, `method` | `report`, `plot_result` |
| `RDDResult{T}` | `tau_conventional`, `tau_bias_corrected`, `se_conventional`, `se_robust`, `ci_conventional`, `ci_robust`, `pvalue_robust`, `z_robust`, `h`, `b`, `n_left`, `n_right`, `cutoff`, `p`, `kernel`, `level`, `design`, `first_stage` | `confint`, `report`, `plot_result` |

## Methods & Formulas

### Heterogeneity-Robust Staggered DiD & Negative Weights

Static TWFE averages all ``2 \times 2`` cohort pairs with variance weights ([goodman_bacon2021](@cite)), placing weight on forbidden later-versus-already-treated comparisons that subtract earlier cohorts' dynamic treatment evolution and can induce negative weights on group-time ATTs ([dechaisemartin_dhaultfoeuille2020](@cite)). Each heterogeneity-robust estimator eliminates forbidden comparisons differently:
- **Callaway–Sant'Anna** (`:callaway_santanna`): estimates ``\widehat{\mathrm{ATT}}(g,t)`` from ``2 \times 2`` long differences against clean controls (`:never_treated` or `:not_yet_treated`) with analytical influence-function covariance `att_vcov = Φ'Φ`. Under `base_period=:varying`, pre-treatment cells compare adjacent periods ``Y_t - Y_{t-1}``; under `:universal`, all cells share base ``g - 1``.
- **Sun–Abraham** (`:sun_abraham`): estimates one joint saturated TWFE regression with cohort-by-relative-period interactions and propagates the full clustered covariance ``V`` through cohort-share aggregation weights ``\Omega`` (`att_vcov = Ω V Ω'`).
- **Borusyak–Jaravel–Spiess** (`:bjs`): fits unit and time fixed effects strictly on untreated observations, imputes ``\hat{Y}_{it}(0) = \hat{\alpha}_i + \hat{\gamma}_t`` for treated cells, and forms unit-clustered influence-function covariances across horizons.
- **de Chaisemartin–D'Haultfoeuille** (`:did_multiplegt`): computes cohort-switching differences against clean controls with unit-level block bootstrap covariance (`n_boot`, reproducible via `rng`/`seed`).

When `att_vcov` is available (all five `estimate_did` estimators), [`test_pretrend`](@ref) evaluates the full covariance-aware joint Wald statistic ``W = \hat{\beta}_{\mathrm{pre}}' \hat{\Sigma}_{\mathrm{pre}}^{-1} \hat{\beta}_{\mathrm{pre}} \sim \chi^2(K_{\mathrm{pre}})`` rather than an uncorrelated diagonal sum.

### Sensitivity to Parallel-Trends Violations

[`sensitivity_honest_did`](@ref) models the stacked event-study vector ``\hat{\beta} \sim \mathcal{N}(\tau + \delta, \Sigma)`` with ``\tau_{\mathrm{pre}} = 0`` ([rambachan_roth2023](@cite)). Under relative magnitudes ``\Delta^{\mathrm{RM}}(\bar{M})``, post-period trend differences are bounded by ``\bar{M}`` times the largest observed pre-period first difference ``c = \max_s |\Delta \delta_s^{\mathrm{pre}}|``, yielding closed-form identified-set bounds widened by delta-method standard errors (`method=:delta_id`). Under second-difference smoothness ``\Delta^{\mathrm{SD}}(M)`` (``|\delta_{t+1} - 2\delta_t + \delta_{t-1}| \le M``), inference constructs the Armstrong–Kolesár fixed-length confidence interval (`method=:flci`, [armstrong_kolesar2018](@cite)) by optimizing affine pre-period weights via SLSQP and golden-section search. Bisection locates `breakdown_value`, the smallest ``\bar{M}`` or ``M`` at which any post-period robust CI covers zero.

### Local-Polynomial RDD & Bias-Corrected Robust Inference

Writing each one-sided local-polynomial intercept linearly in the outcome vector makes robust variance accounting exact. For side ``s \in \{-, +\}`` at main bandwidth ``h`` (order ``p``) and pilot bandwidth ``b`` (order ``q = p + 1``):

```math
\hat{\mu}_{s,\mathrm{bc}}(c) = w_{s,\mathrm{bc}}' y, \qquad w_{s,\mathrm{bc}}' = e_1' \Gamma_{s,p}^{-1}\!\left(X_{s,p}' W_{s,p} - \Lambda_{s,p}\, e_{p+2}' \Gamma_{s,q}^{-1} X_{s,q}' W_{s,q}\right)
```

where:
- ``X_{s,p}`` and ``W_{s,p}`` are the one-sided polynomial design matrix ``[1, x_i - c, \dots, (x_i - c)^p]`` and diagonal kernel weight matrix within ``|x_i - c| \le h``,
- ``\Gamma_{s,p} = X_{s,p}' W_{s,p} X_{s,p}`` and ``\Lambda_{s,p} = X_{s,p}' W_{s,p} (x - c)^{p+1}`` capture the local Gram matrix and leading bias moment,
- ``w_{\mathrm{bc}} = w_{+,\mathrm{bc}} - w_{-,\mathrm{bc}}`` gives ``\hat{\tau}_{\mathrm{bc}} = w_{\mathrm{bc}}' y`` and exact heteroskedasticity-robust variance ``\widehat{\mathrm{Var}}(\hat{\tau}_{\mathrm{bc}}) = \sum_i w_{\mathrm{bc},i}^2 \hat{\sigma}_i^2``, automatically incorporating estimation uncertainty of the bias correction.

The plug-in MSE-optimal bandwidth balances variance ``O((nh)^{-1})`` against squared bias ``O(h^{2(p+1)})`` via ``h_{\mathrm{MSE}} \propto [(2p+1)\hat{V} / (2(p+1)n\hat{B}^2)]^{1/(2p+3)}``, using global order-``(p+2)`` curvature pre-fits clamped to the observed support. In fuzzy designs, the delta method propagates numerator, denominator, and cross-term uncertainty of the local Wald ratio.

### Typed Error Diagnostics

- `ArgumentError`: thrown for invalid `method`, `control_group`, `cluster`, `collinearity`, `restriction`, `treatment_type`, or `kernel` tokens; negative `leads`/`horizon`/`lags`; missing `stabilization_window >= 1` for `:non_absorbing`/`:one_off` LP-DiD; zero observations on either side of `cutoff`; numerically zero fuzzy first-stage jump (``|\hat{\tau}_D| \le 10^{-10}``); or missing pre-/post-treatment periods in `sensitivity_honest_did`.
- Warnings: `estimate_rdd` warns if the pilot window is too thin for bias correction (falling back to conventional weights), and `sensitivity_honest_did` warns when called on `base_period=:varying` (excluding the adjacent-period ``e=-1`` placebo) or when `att_vcov === nothing` (falling back to a diagonal covariance).

## References

- [acemoglu_naidu_restrepo_robinson2019](@cite)
- [armstrong_kolesar2018](@cite)
- [borusyak_jaravel_spiess2024](@cite)
- [callaway_santanna2021](@cite)
- Calonico, S., Cattaneo, M. D., & Titiunik, R. (2014). Robust Nonparametric Confidence Intervals for Regression-Discontinuity Designs. *Econometrica*, 82(6), 2295–2326.
- [cameron_gelbach_miller2011](@cite)
- [dechaisemartin_dhaultfoeuille2020](@cite)
- [dube_girardi_jorda_taylor2023](@cite)
- [goodman_bacon2021](@cite)
- [jorda2005](@cite)
- [rambachan_roth2023](@cite)
- [sun_abraham2021](@cite)

**See also**: [Panel Regression Models](@ref panel_models), [Linear, IV & Systems Regression](@ref linear_iv_systems), [Local Projections](@ref local_projections), [Binscatter, Kernel & Series Nonparametrics](@ref nonparametric), [Reporting & Publication Tables](@ref reporting_tables), [Visualization](@ref visualization), [API Reference](@ref api_page).
