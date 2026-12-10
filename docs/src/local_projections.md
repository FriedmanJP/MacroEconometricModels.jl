# [Local Projections](@id local_projections)

Local Projections ([jorda2005](@cite)) estimate impulse response functions directly at each horizon ``h = 0, \dots, H`` by regressing ``y_{t+h}`` on the impulse variable and lagged controls, avoiding the dynamic misspecification bias of iterated VAR recursion. `MacroEconometricModels.jl` provides linear, lag-augmented, instrumental-variable ([`estimate_lp_iv`](@ref)), B-spline smoothed ([`estimate_smooth_lp`](@ref)), state-dependent ([`estimate_state_lp`](@ref)), inverse-propensity and doubly robust ([`estimate_propensity_lp`](@ref), [`estimate_doubly_robust_lp`](@ref)), and multi-shock structural ([`estimate_structural_lp`](@ref)) estimators wired into the unified [`irf`](@ref), [`fevd`](@ref), [`historical_decomposition`](@ref), and [`forecast`](@ref) verbs.

## Syntax

```julia
# 1. Core linear & lag-augmented LP (Newey-West HAC or lag-augmented White)
lp    = estimate_lp(Y, shock_var, horizon; lags=4, response_vars=collect(1:size(Y, 2)),
                    cov_type=:newey_west, bandwidth=0, conf_level=0.68)
ir    = irf(lp; conf_level=0.68, ci_method=:analytical, bootstrap=:wild,
            block_length=0, wild_dist=:rademacher, n_boot=500, rng=Random.default_rng(), seed=nothing)
ir_c  = cumulative_irf(ir)

# 2. Instrumental-variable LP (LP-IV) & weak-instrument-robust inference
lp_iv = estimate_lp_iv(Y, shock_var, instruments, horizon; lags=4,
                       response_vars=collect(1:size(Y, 2)), cov_type=:newey_west, bandwidth=0)
mop   = montiel_olea_pflueger_f(lp_iv; tau=0.10, bandwidth=0)
ar_b  = lp_iv_ar_band(lp_iv; conf_level=0.68, n_grid=401, span=20, bandwidth=0, responses=nothing)
wk    = test_weak_instruments(lp_iv; threshold=10.0)
sg    = test_sargan(lp_iv, h)

# 3. Smooth B-spline LP, State-Dependent LP & Propensity / Doubly-Robust LP
sm_lp = estimate_smooth_lp(Y, shock_var, horizon; degree=3, n_knots=4, lambda=0.0,
                           lags=4, response_vars=collect(1:size(Y, 2)), cov_type=:newey_west, bandwidth=0)
lam   = cross_validate_lambda(Y, shock_var, horizon; lambda_grid=10.0 .^ (-4:0.5:2), k_folds=5)

st_lp = estimate_state_lp(Y, shock_var, state_var, horizon; gamma=:estimate, threshold=:estimate,
                          lags=4, response_vars=collect(1:size(Y, 2)), cov_type=:newey_west, bandwidth=0)
st_ir = irf(st_lp, horizon; regime=:both, conf_level=0.68)
diff  = test_regime_difference(st_lp; h=nothing)

ps_lp = estimate_propensity_lp(Y, treatment, covariates, horizon; ps_method=:logit,
                               trimming=(0.01, 0.99), lags=4, cov_type=:newey_west, bandwidth=0)
dr_lp = estimate_doubly_robust_lp(Y, treatment, covariates, horizon; ps_method=:logit,
                                  trimming=(0.01, 0.99), lags=4, cov_type=:newey_west, bandwidth=0)
diag  = propensity_diagnostics(ps_lp)

# 4. Structural LP, LP-FEVD & Direct Multi-Step LP Forecasting
slp   = estimate_structural_lp(Y, horizon; method=:cholesky, lags=4, var_lags=nothing,
                               cov_type=:newey_west, conf_level=0.68, ci_method=:analytical, n_boot=200)
ir_s  = irf(slp, horizon)
fv_lp = fevd(slp, horizon; method=:r2, bias_correct=true, n_boot=500, conf_level=0.68, var_lags=nothing)
hd_lp = historical_decomposition(slp, T_hd)
fc_lp = forecast(lp, shock_path; ci_method=:analytical, conf_level=0.68, n_boot=500)
fc_s  = forecast(slp, shock_idx, shock_path; ci_method=:analytical, conf_level=0.68, n_boot=500)
```

## Quick Start

```@setup lp
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(202605)

sim_v = dgp_var(rng; T=140, burn=50)
Y_lp = sim_v.Y

sim_iv = dgp_lp_iv(rng; T=160, pi1=1.5, theta=1.0)
sim_st = dgp_state_dependent_var(rng; T=180, burn=50)
sim_ps = dgp_propensity(rng; N=160, tau=1.0)
Y_ps = hcat(sim_ps.Y, 0.4 .* sim_ps.Y .+ 0.5 .* randn(rng, 160))
```

Estimate horizon-by-horizon local projections with horizon-aware Newey–West HAC standard errors and extract the impulse response table:

```@example lp
lp_nw = estimate_lp(Y_lp, 1, 8; lags=2, cov_type=:newey_west,
                    varnames=["output", "inflation", "rate"])
ir_nw = irf(lp_nw)
report(ir_nw)
```

Compare Newey–West HAC bands against lag-augmented White inference (`cov_type=:white`, valid under persistent or near-unit-root dynamics) and fixed-design wild-bootstrap bands:

```@example lp
lp_la = estimate_lp(Y_lp, 1, 8; lags=3, cov_type=:white,
                    varnames=["output", "inflation", "rate"])
ir_la = irf(lp_la)
ir_bt = irf(lp_nw; ci_method=:bootstrap, bootstrap=:wild, n_boot=20, seed=101)
(h1_nw_se = round(ir_nw.se[2, 2]; digits=4),
 h1_la_se = round(ir_la.se[2, 2]; digits=4),
 h1_boot_band = (round(ir_bt.ci_lower[2, 2]; digits=4), round(ir_bt.ci_upper[2, 2]; digits=4)))
```

## Specification & Usage

For each horizon ``h = 0, 1, \dots, H``, the linear local projection estimates a separate OLS regression of ``y_{t+h}`` on the date-``t`` impulse ``x_t`` and ``p`` predetermined lags of the system vector ``y_{t-1}, \dots, y_{t-p}``:

```math
y_{t+h} = \alpha_h + \beta_h \, x_t + \sum_{\ell=1}^{p} \Gamma_{h,\ell} \, y_{t-\ell} + u_{t+h}, \qquad t = p+1, \dots, T - h
```

where:
- ``y_{t+h} \in \mathbb{R}^{n_{\text{resp}}}`` is the vector of response variables ``h`` periods ahead,
- ``x_t = y_{t,\text{shock}}`` is the impulse variable at horizon origin ``t``,
- ``\beta_h`` is the ``h``-step impulse response estimate (`B[h+1][2, :]`),
- ``u_{t+h}`` is a composite forecast error carrying ``\mathrm{MA}(h-1)`` serial correlation across overlapping horizons.

Under `cov_type=:newey_west` with automatic bandwidth (`bandwidth=0`), `estimate_lp` enforces a horizon-aware truncation floor ``m_h = \max(\hat{m}_{\text{Andrews}}, h + 1)`` so overlapping forecast errors never understate variance [newey_west1987](@cite), [andrews1991](@cite). Alternatively, augmenting the regression with additional lags of the system and setting `cov_type=:white` yields heteroskedasticity-robust lag-augmented inference [white1980](@cite) without HAC bandwidth tuning.

![Local projection impulse responses with HAC confidence intervals](assets/plots/irf_lp.svg)
![Local projection impulse responses with HAC confidence intervals (dark)](assets/plots/irf_lp_dark.svg)

### Instrumental Variables (LP-IV) & Weak-Instrument Diagnostics

When ``x_t`` is endogenous, [`estimate_lp_iv`](@ref) replaces OLS with horizon-wise 2SLS using external instruments ``Z_t`` [stock_watson2018](@cite). Because macro instruments are frequently weak, [`montiel_olea_pflueger_f`](@ref) computes the HAR-robust effective first-stage ``F`` statistic and [`lp_iv_ar_band`](@ref) inverts the horizon-wise Anderson–Rubin test [anderson_rubin1949](@cite) with horizon-scaled HAC lags ``\max(\hat{m}, h + 1)`` to obtain weak-IV-valid confidence sets (detecting unbounded horizons explicitly instead of reporting misleadingly narrow Wald intervals):

```@example lp
lp_iv = estimate_lp_iv(sim_iv.Y, 1, sim_iv.Z, 6; lags=2,
                       varnames=["shock", "output", "prices"])
mop = montiel_olea_pflueger_f(lp_iv; tau=0.10)
ar_b = lp_iv_ar_band(lp_iv; n_grid=81, responses=[2])
(effective_F = round(mop.f_effective; digits=2),
 mop_crit_10pct = round(mop.critical_value; digits=2),
 weak_iv = mop.weak,
 ar_h0_band = (round(ar_b.lower[1, 1]; digits=3), round(ar_b.upper[1, 1]; digits=3)),
 all_bounded = all(ar_b.bounded))
```

Here `effective_F` exceeds the 10% worst-case relative-bias critical value (`weak_iv = false`), all Anderson–Rubin cells are bounded, and the impact confidence interval cleanly covers the true response ``\theta = 1.0``.

### Smooth B-Spline & State-Dependent Local Projections

Unrestricted horizon-by-horizon LP estimates trade low bias for higher variance at long horizons. [`estimate_smooth_lp`](@ref) projects the per-horizon LP impulse response onto a penalized cubic B-spline basis ``\beta(h) = \sum_{j=1}^{K} \theta_j B_j(h)`` with second-derivative roughness penalty ``\lambda R`` [barnichon_brownlees2019](@cite), propagating the **full cross-horizon overlapping-HAC covariance** ``\Sigma_{\hat{\beta}}`` into `vcov_theta` and `irf_se` (tune ``\lambda`` via [`cross_validate_lambda`](@ref)).

To capture regime-dependent transmission (such as fiscal or monetary multipliers in recessions versus expansions), [`estimate_state_lp`](@ref) interacts the entire regressor block with a predetermined smooth transition weight ``F(z_{t-1}) = (1 + \exp(-\gamma(z_{t-1} - c)))^{-1}`` [auerbach_gorodnichenko2012](@cite):

```math
y_{t+h} = F(z_{t-1})\!\left(\alpha_h^E + \beta_h^E x_t + \Gamma_h^E w_t\right) + \bigl(1 - F(z_{t-1})\bigr)\!\left(\alpha_h^R + \beta_h^R x_t + \Gamma_h^R w_t\right) + u_{t+h}
```

where:
- ``z_{t-1}`` is the predetermined state indicator (lagged one period to preserve exogeneity to the date-``t`` shock),
- ``\gamma > 0`` controls transition sharpness and ``c`` is the regime threshold (either fixed or estimated jointly by nonlinear least squares via [`estimate_transition_params`](@ref)),
- ``\beta_h^E`` and ``\beta_h^R`` are expansion (``F \to 1``) and recession (``F \to 0``) impulse responses, tested for equality via [`test_regime_difference`](@ref).

```@example lp
sm_lp = estimate_smooth_lp(Y_lp, 1, 8; degree=3, n_knots=3, lambda=1.0, lags=2,
                           varnames=["output", "inflation", "rate"])
st_lp = estimate_state_lp(sim_st.Y, 1, sim_st.z, 8; gamma=3.0, threshold=0.0, lags=2,
                          varnames=["output", "spread"])
st_ir = irf(st_lp; regime=:both)
rd = test_regime_difference(st_lp; h=1)
(smooth_mean_se_ratio = round(mean(sm_lp.irf_se) / mean(ir_nw.se); digits=3),
 exp_h1_output = round(st_ir.expansion.values[2, 1]; digits=3),
 rec_h1_output = round(st_ir.recession.values[2, 1]; digits=3),
 diff_p_h1 = round(rd.p_values[1]; digits=4))
```

![State-dependent local projection impulse responses across expansion and recession regimes](assets/plots/state_lp.svg)
![State-dependent local projection impulse responses across expansion and recession regimes (dark)](assets/plots/state_lp_dark.svg)

Smoothing shrinks average standard errors relative to unrestricted LP while preserving the dynamic shape, and the state-dependent model cleanly separates the more persistent expansion response from the faster-decaying recession dynamics.

### Propensity-Score & Doubly-Robust Local Projections

For discrete policy interventions ``D_t \in \{0, 1\}`` driven by observable confounders ``X_t``, [`estimate_propensity_lp`](@ref) estimates the average treatment effect path via trimmed inverse propensity weighting (`ps_method = :logit` or `:probit`) while [`estimate_doubly_robust_lp`](@ref) combines propensity weighting with regime-specific outcome regressions so the estimator remains consistent if either the propensity model or the outcome model is correctly specified [angrist_jorda_kuersteiner2018](@cite):

```@example lp
ps_lp = estimate_propensity_lp(Y_ps, sim_ps.D, sim_ps.X, 4; lags=1,
                               varnames=["y1", "y2"])
dr_lp = estimate_doubly_robust_lp(Y_ps, sim_ps.D, sim_ps.X, 4; lags=1,
                                  varnames=["y1", "y2"])
diag_ps = propensity_diagnostics(ps_lp)
(ate_h0_ipw = round(ps_lp.ate[1, 1]; digits=3),
 ate_h0_dr = round(dr_lp.ate[1, 1]; digits=3),
 max_smd_raw = round(diag_ps.balance.max_raw; digits=3),
 max_smd_weighted = round(diag_ps.balance.max_weighted; digits=3))
```

Inverse propensity weighting reduces covariate standardized mean differences (`max_smd_weighted < max_smd_raw`), and both IPW and doubly robust estimators recover the true impact treatment effect ``\tau = 1.0``.

### Structural LP, LP-FEVD & Direct Multi-Step Forecasting

Following [plagborg_moller_wolf2021](@cite), [`estimate_structural_lp`](@ref) extracts orthogonalized structural shocks ``\hat{\varepsilon}_t = Q' L^{-1} \hat{u}_t`` from an auxiliary VAR(``p``) under any supported identification `method`, estimates horizon-by-horizon LPs on each shock, and packages the full ``H \times n \times n`` system into a [`StructuralLP`](@ref). Calling [`fevd`](@ref) on a `StructuralLP` computes the Gorodnichenko–Lee ``R^2``-based (`:r2`), `:lp_a`, or `:lp_b` variance decomposition with VAR-bootstrap bias correction and confidence intervals [gorodnichenko_lee2020](@cite), while [`forecast`](@ref) produces direct multi-step scenario paths conditional on a shock trajectory without iterating a VAR forward:

```@example lp
slp = estimate_structural_lp(Y_lp, 6; method=:cholesky, lags=2,
                             varnames=["output", "inflation", "rate"])
fv_lp = fevd(slp, 6; method=:r2, bias_correct=true, n_boot=15, seed=303)
report(fv_lp)
```

![Structural local projection impulse responses across all identified shocks](assets/plots/irf_structural_lp.svg)
![Structural local projection impulse responses across all identified shocks (dark)](assets/plots/irf_structural_lp_dark.svg)

![Local projection forecast error variance decomposition with bootstrap bias correction](assets/plots/fevd_lp.svg)
![Local projection forecast error variance decomposition with bootstrap bias correction (dark)](assets/plots/fevd_lp_dark.svg)

```@example lp
fc_lp = forecast(slp, 1, [1.0; zeros(5)]; ci_method=:analytical)
report(fc_lp)
```

![Direct multi-step local projection forecast conditional on a shock path](assets/plots/forecast_lp.svg)
![Direct multi-step local projection forecast conditional on a shock path (dark)](assets/plots/forecast_lp_dark.svg)

Direct LP forecasts compute each horizon directly from its own regression matrix `B[h+1]`, pairing naturally with scenario shock paths (`shock_path`) and analytical HAC or residual-bootstrap bands.

## Options

### Core, IV, Smooth, State & Propensity LP Estimators

| Keyword | Type | Default | Description |
|---|---|---|---|
| `lags` | `Int` | `4` | Number of lagged system control blocks ``y_{t-1}, \dots, y_{t-\text{lags}}``. |
| `response_vars` | `Vector{Int}` | `collect(1:size(Y, 2))` | Column indices of response variables to project. |
| `cov_type` | `Symbol` | `:newey_west` | Covariance estimator: `:newey_west` (horizon-aware HAC), `:white` (lag-augmented HC), or `:driscoll_kraay`. |
| `bandwidth` | `Int` | `0` | Fixed HAC lag truncation (`0` selects `max(optimal_bandwidth_andrews, h + 1)`). |
| `conf_level` | `Real` | `0.68` | Confidence level for analytical, bootstrap, and AR bands (`DEFAULT_CI_MACRO`). |
| `ci_method` | `Symbol` | `:analytical` (`:none` on `StructuralLP`) | Interval method (`:analytical`, `:bootstrap`, or `:none`). |
| `bootstrap` | `Symbol` | `:wild` | Fixed-design LP bootstrap resampling scheme (`:wild`, `:block`, or `:iid`). |
| `n_boot` | `Int` | `500` (`200` on `StructuralLP`) | Number of bootstrap replications for LP IRFs, forecasts, or `LPFEVD`. |
| `degree` | `Int` | `3` | B-spline polynomial degree in `estimate_smooth_lp` (cubic by default). |
| `n_knots` | `Int` | `4` | Number of interior B-spline knots in `estimate_smooth_lp`. |
| `lambda` | `Real` | `0.0` | Second-derivative roughness penalty in `estimate_smooth_lp` (`0.0` = unpenalized spline). |
| `k_folds` | `Int` | `5` | Number of contiguous held-out folds in `cross_validate_lambda`. |
| `gamma` | `Union{Real,Symbol}` | `:estimate` | Smooth-transition sharpness ``\gamma > 0`` in `estimate_state_lp` (`:estimate` runs NLLS). |
| `threshold` | `Union{Real,Symbol}` | `:estimate` | Regime threshold ``c`` (`:estimate`, `:median`, `:mean`, or fixed scalar). |
| `regime` | `Symbol` | `:both` | Output selector in `irf(::StateLPModel)`: `:both`, `:expansion`, `:recession`, or `:difference`. |
| `ps_method` | `Symbol` | `:logit` | Binary propensity-score link (`:logit` or `:probit`). |
| `trimming` | `Tuple{Real,Real}` | `(0.01, 0.99)` | Overlap clamping bounds on estimated propensity scores ``\hat{p}(X_t)``. |

### Weak-IV Diagnostics, Structural LP & LP-FEVD

| Keyword | Type | Default | Description |
|---|---|---|---|
| `tau` | `Real` | `0.10` | Worst-case 2SLS relative-bias target in `montiel_olea_pflueger_f` (`0.05`, `0.10`, `0.20`, `0.30`). |
| `n_grid` | `Int` | `401` | Grid resolution per `(horizon, response)` cell for Anderson–Rubin test inversion (`lp_iv_ar_band`). |
| `span` | `Real` | `20` | Half-width of AR search range in 2SLS standard errors (sets hitting edges report unbounded). |
| `method` | `Symbol` | `:cholesky` (`:r2` on `LPFEVD`) | Identification scheme on `estimate_structural_lp`; FEVD estimator (`:r2`, `:lp_a`, `:lp_b`) on `fevd(::StructuralLP)`. |
| `var_lags` | `Union{Nothing,Int}` | `nothing` | Auxiliary VAR lag order for shock identification (`nothing` matches `lags`) or FEVD bias bootstrap (`nothing` uses HQIC). |
| `bias_correct` | `Bool` | `true` | Apply VAR-bootstrap finite-sample bias correction in `fevd(::StructuralLP)`. |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Integer seed for thread-invariant bootstrap reproducibility. |

## Stored Results

| Result Type | Key Fields | Accessors & Post-Estimation Verbs |
|---|---|---|
| `LPModel{T}` | `Y`, `shock_var`, `response_vars`, `horizon`, `lags`, `B`, `residuals`, `vcov`, `T_eff`, `cov_estimator`, `varnames` | `irf`, `forecast`, `coef`, `residuals`, `vcov`, `predict`, `nobs`, `dof`, `islinear` |
| `LPIVModel{T}` | `Y`, `shock_var`, `response_vars`, `instruments`, `horizon`, `lags`, `B`, `residuals`, `vcov`, `first_stage_F`, `first_stage_coef`, `T_eff` | `irf`, `montiel_olea_pflueger_f`, `lp_iv_ar_band`, `test_weak_instruments`, `test_sargan`, `coef`, `residuals`, `predict` |
| `SmoothLPModel{T}` | `Y`, `shock_var`, `response_vars`, `horizon`, `lags`, `spline_basis`, `theta`, `vcov_theta`, `lambda`, `irf_values`, `irf_se`, `residuals`, `T_eff` | `irf`, `coef`, `vcov`, `residuals`, `predict`, `nobs` |
| `StateLPModel{T}` | `Y`, `shock_var`, `response_vars`, `horizon`, `lags`, `state`, `B_expansion`, `B_recession`, `vcov_expansion`, `vcov_recession`, `vcov_diff`, `T_eff` | `irf`, `test_regime_difference`, `residuals`, `predict`, `nobs` |
| `PropensityLPModel{T}` | `Y`, `treatment`, `response_vars`, `covariates`, `horizon`, `propensity_scores`, `ipw_weights`, `ate`, `ate_se`, `config`, `estimator` | `irf`, `propensity_diagnostics`, `coef`, `vcov`, `residuals`, `predict` |
| `StructuralLP{T}` | `irf`, `structural_shocks`, `var_model`, `Q`, `method`, `lags`, `cov_type`, `se`, `lp_models`, `n_requested`, `n_effective`, `n_failed`, `manifest` | `irf`, `fevd`, `historical_decomposition`, `forecast`, `report`, `plot_result`, `nvars` |
| `LPImpulseResponse{T}` | `values` (`(H+1)×n_resp`), `ci_lower`, `ci_upper`, `se`, `horizon`, `response_vars`, `shock_var`, `cov_type`, `conf_level` | `report`, `plot_result`, `cumulative_irf`, `long_table`, `save_model` |
| `LPFEVD{T}` | `proportions` (`n×n×H`), `bias_corrected`, `se`, `ci_lower`, `ci_upper`, `method`, `horizon`, `n_boot`, `conf_level`, `bias_correction`, `variables`, `shocks` | `report`, `plot_result`, `long_table`, `save_model` |
| `LPForecast{T}` | `forecast` (`H×n_resp`), `ci_lower`, `ci_upper`, `se`, `horizon`, `response_vars`, `shock_var`, `shock_path`, `conf_level`, `ci_method`, `varnames` | `report`, `plot_result`, `point_forecast`, `lower_bound`, `upper_bound`, `forecast_horizon` |
| `MontielOleaPfluegerF{T}` / `LPIVARBand{T}` | `f_effective`, `critical_value`, `tau`, `weak`, `f_naive` / `lower`, `upper`, `sets`, `bounded`, `is_empty`, `wald_lower`, `wald_upper`, `bandwidths` | `show` (tables highlighting weak horizons and unbounded AR cells) |

## Methods & Formulas

- **Rank-1 Gram downdating**: Because the regressor design ``X_h`` in `estimate_lp` drops only its final row as ``h`` increases by one, `X_h' X_h` is updated in place via rank-1 subtraction `X_{h-1}' X_{h-1} - x_{\text{last}} x_{\text{last}}'`, avoiding redundant ``O(T k^2)`` matrix multiplications across horizons.
- **Cross-horizon Smooth LP inference**: Rather than treating per-horizon LP estimates as independent, `estimate_smooth_lp` forms the full ``(H+1) \times (H+1)`` Bartlett-HAC covariance matrix ``\Sigma_{\hat{\beta}}`` of the horizon-aligned shock influence functions ``\psi_{h,t} = ((X_h' X_h)^{-1}_{2,\cdot} x_{h,t}) u_{h,t}`` and propagates ``(B' W B + \lambda R)^{-1} B' W \Sigma_{\hat{\beta}} W B (B' W B + \lambda R)^{-1}`` into spline-smoothed bands.
- **LP-FEVD estimators**: Under `method=:r2`, horizon-``h`` LP forecast errors ``\hat{f}_{t+h \mid t-1}`` are regressed on shock leads ``[1, z_{t+h}, \dots, z_t]`` and ``R^2`` measures the variance share; `:lp_a` computes ``(\sum_{i=0}^{h} \hat{\beta}_i^2 \hat{\sigma}_z^2) / \widehat{\mathrm{Var}}(\hat{f}_{t+h \mid t-1})`` directly from LP IRFs; `:lp_b` replaces the denominator with the sum of explained variance and ``R^2``-regression residual variance [gorodnichenko_lee2020](@cite). Finite-sample upward bias in ``R^2`` is removed via parametric VAR bootstrap (`bias_correct=true`).
- **Typed diagnostics & guards**: Insufficient sample size (`T_obs <= lags + horizon + 1`) throws `SpecificationError`; supplying zero instruments in `estimate_lp_iv` throws `IdentificationError`; mismatched matrix dimensions or shock/response/horizon bounds throw `DimensionMismatch` or `ArgumentError`; first-stage ``F < 10`` emits an explicit weak-instrument warning recommending [`montiel_olea_pflueger_f`](@ref) and [`lp_iv_ar_band`](@ref).

## References

- [anderson_rubin1949](@cite)
- [andrews1991](@cite)
- [angrist_jorda_kuersteiner2018](@cite)
- [auerbach_gorodnichenko2012](@cite)
- [barnichon_brownlees2019](@cite)
- [gorodnichenko_lee2020](@cite)
- [jorda2005](@cite)
- [newey_west1987](@cite)
- [plagborg_moller_wolf2021](@cite)
- [stock_watson2018](@cite)
- [white1980](@cite)

**See also**: [VAR & Bayesian VAR](@ref var_bvar), [Structural Identification](@ref svar_identification), [Impulse Responses, FEVD & Historical Decomposition](@ref innovation_accounting), [Causal Inference & DiD](@ref causal_inference), [Forecast Evaluation & Combination](@ref forecast_evaluation), [API Reference](@ref api_page).
