# [Propensity-Score Local Projections](@id lp_propensity)

Propensity-Score Local Projections estimate dynamic average treatment effects of discrete policy interventions ``D_t \in \{0, 1\}``—such as central bank rate hikes or fiscal regime changes—under selection on observables using trimmed inverse propensity weighting (IPW) and augmented inverse propensity weighting (AIPW / doubly robust estimation) [angrist_jorda_kuersteiner2018](@cite). In `MacroEconometricModels.jl`, [`estimate_propensity_lp`](@ref) and [`estimate_doubly_robust_lp`](@ref) pair binary logit or probit propensity models with influence-function HAC inference and covariate-balance diagnostics ([`propensity_diagnostics`](@ref)).

## Syntax

```julia
# Inverse-propensity-weighted (IPW) local projections
ps_lp = estimate_propensity_lp(Y, treatment, covariates, horizon;
                               ps_method=:logit, trimming=(0.01, 0.99),
                               lags=4, response_vars=collect(1:size(Y, 2)),
                               cov_type=:newey_west, bandwidth=0,
                               varnames=["y$i" for i in 1:size(Y, 2)])

# Doubly robust (AIPW) local projections
dr_lp = estimate_doubly_robust_lp(Y, treatment, covariates, horizon;
                                  ps_method=:logit, trimming=(0.01, 0.99),
                                  lags=4, response_vars=collect(1:size(Y, 2)),
                                  cov_type=:newey_west, bandwidth=0,
                                  varnames=["y$i" for i in 1:size(Y, 2)])

# Propensity helpers, diagnostics, and IRF extraction
p_hat = estimate_propensity_score(treatment, covariates; method=:logit)
w_ipw = inverse_propensity_weights(treatment, p_hat; trimming=(0.01, 0.99), normalize=true)
diag  = propensity_diagnostics(ps_lp)
ir_dr = irf(dr_lp; conf_level=0.68)
```

## Quick Start

```@setup lp_prop
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(202625)

sim_ps = dgp_propensity(rng; N=220, tau=1.0, beta_ps=[0.5, 0.3], gamma_y=[0.7, -0.4])
# Construct a bivariate macro outcome panel driven by the discrete policy treatment
Y_ps = hcat(sim_ps.Y, 0.5 .* sim_ps.Y .+ 0.4 .* randn(rng, length(sim_ps.Y)))
var_names = ["output_growth", "credit_growth"]
```

Estimate dynamic average treatment effects via trimmed inverse propensity weighting with a logit policy-choice model:

```@example lp_prop
ps_lp = estimate_propensity_lp(Y_ps, sim_ps.D, sim_ps.X, 6;
                               ps_method=:logit, trimming=(0.02, 0.98),
                               lags=2, varnames=var_names)
report(ps_lp)
```

Estimate the doubly robust AIPW local projection on the same policy intervention sample:

```@example lp_prop
dr_lp = estimate_doubly_robust_lp(Y_ps, sim_ps.D, sim_ps.X, 6;
                                  ps_method=:logit, trimming=(0.02, 0.98),
                                  lags=2, varnames=var_names)
report(dr_lp)
```

## Model Specification

Let ``D_t \in \{0, 1\}`` indicate a discrete policy action at date ``t``, ``X_t \in \mathbb{R}^{k}`` collect observable pre-treatment confounders, and ``Y_{t+h}(1), Y_{t+h}(0)`` denote potential future outcomes at horizon ``h = 0, 1, \dots, H`` [angrist_jorda_kuersteiner2018](@cite). Under conditional unconfoundedness ``(Y_{t+h}(1), Y_{t+h}(0)) \perp D_t \mid X_t, \mathcal{F}_{t-1}`` and strict overlap ``0 < p(X_t) = \mathbb{P}(D_t = 1 \mid X_t) < 1``, the Horvitz–Thompson / Hájek IPW and augmented doubly robust AIPW estimators of ``\theta_h = \mathbb{E}[Y_{t+h}(1) - Y_{t+h}(0)]`` are:

```math
\begin{aligned}
\hat{\theta}_h^{\text{IPW}} &= \frac{1}{T_h} \sum_{t} \left( \frac{D_t \, y_{t+h}}{\hat{p}_t} - \frac{(1 - D_t) \, y_{t+h}}{1 - \hat{p}_t} \right) \\
\hat{\theta}_h^{\text{DR}}  &= \frac{1}{T_h} \sum_{t} \left[ \hat{\mu}_{1,h}(W_t) - \hat{\mu}_{0,h}(W_t) + \frac{D_t \bigl(y_{t+h} - \hat{\mu}_{1,h}(W_t)\bigr)}{\hat{p}_t} - \frac{(1 - D_t) \bigl(y_{t+h} - \hat{\mu}_{0,h}(W_t)\bigr)}{1 - \hat{p}_t} \right]
\end{aligned}
```

where:
- ``\hat{p}_t = \mathrm{clamp}(\hat{p}(X_t), \tau_{\min}, \tau_{\max})`` is the trimmed logit or probit propensity score,
- ``W_t = [1, y_{t-1}', \dots, y_{t-p}', X_t']'`` gathers lagged system outcomes and pre-treatment covariates,
- ``\hat{\mu}_{1,h}(W_t)`` and ``\hat{\mu}_{0,h}(W_t)`` are regime-specific linear outcome regressions estimated separately on treated (``D_t = 1``) and control (``D_t = 0``) observations at horizon ``h``.

## Empirical Usage

### Doubly Robust AIPW Efficiency

While IPW relies entirely on correct specification of the binary policy-choice model ``\hat{p}(X_t)``, the doubly robust estimator [`estimate_doubly_robust_lp`](@ref) achieves consistency whenever **either** the propensity model ``\hat{p}(X_t)`` **or** the conditional outcome models ``\hat{\mu}_{d,h}(W_t)`` are correctly specified, and typically exhibits markedly smaller asymptotic variance when covariates predict outcomes strongly [angrist_jorda_kuersteiner2018](@cite).

```@example lp_prop
ir_dr = irf(dr_lp; conf_level=0.68)
report(ir_dr)
```

On the calibrated policy design (`tau = 1.0`), both IPW and doubly robust estimators recover the unit impact treatment effect on `output_growth`, with tighter standard errors under AIPW.

### Probit Propensity Link Sensitivity

Switching `ps_method=:probit` replaces the logistic link with a standard normal probit link, while adjusting `trimming=(0.05, 0.95)` bounds extreme weights when covariate overlap is narrow. Calling `propensity_diagnostics(ps_lp)` returns treated and control propensity-score quantiles, common-support coverage fractions, and raw versus IPW-weighted standardized mean differences (`balance.max_weighted < balance.max_raw`) to audit covariate balance before interpreting dynamic ATEs.

```@example lp_prop
dr_probit = estimate_doubly_robust_lp(Y_ps, sim_ps.D, sim_ps.X, 6;
                                      ps_method=:probit, trimming=(0.05, 0.95),
                                      lags=2, varnames=var_names)
report(dr_probit)
```

Inspect the stored propensity configuration directly via `report(dr_probit.config)`:

```@example lp_prop
report(dr_probit.config)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `ps_method` | `Symbol` | `:logit` | Binary propensity-score link in `estimate_propensity_lp` and `estimate_doubly_robust_lp` (`:logit` or `:probit`). |
| `trimming` | `Tuple{Real,Real}` | `(0.01, 0.99)` | Lower and upper clamping bounds applied to estimated propensity scores ``\hat{p}(X_t)``. |
| `lags` | `Int` | `4` | Number of lagged outcome control blocks included in projections and outcome models. |
| `response_vars` | `Vector{Int}` | `collect(1:size(Y, 2))` | Column indices of response variables to evaluate. |
| `cov_type` | `Symbol` | `:newey_west` | Robust covariance estimator for influence-function standard errors (`:newey_west`, `:white`, `:driscoll_kraay`). |
| `bandwidth` | `Int` | `0` | Fixed HAC lag truncation (`0` selects horizon-aware automatic bandwidth [newey_west1987](@cite)). |
| `varnames` | `Vector{String}` | `["y$i" for i in 1:size(Y, 2)]` | Variable names attached to reporting tables and plots. |
| `method` | `Symbol` | `:logit` | Binary link in standalone `estimate_propensity_score` (`:logit` or `:probit`). |
| `normalize` | `Bool` | `true` | Apply Hájek weight normalization inside treated and control groups in `inverse_propensity_weights`. |
| `conf_level` | `Real` | `0.68` | Nominal interval coverage in `irf(::PropensityLPModel)` (`DEFAULT_CI_MACRO`). |

## Stored Results

| Result Type | Key Fields | Accessors and Post-Estimation Verbs |
|---|---|---|
| `PropensityLPModel{T}` | `Y`, `treatment`, `response_vars`, `covariates`, `horizon`, `propensity_scores`, `ipw_weights`, `B`, `residuals`, `vcov`, `ate`, `ate_se`, `config`, `T_eff`, `cov_estimator`, `varnames`, `estimator` | `report`, `irf`, `propensity_diagnostics`, `coef`, `vcov`, `residuals`, `predict`, `nobs`, `n_treated`, `n_control` |
| `PropensityScoreConfig{T}` | `method`, `trimming`, `normalize` | `report` |
| `LPImpulseResponse{T}` | `values`, `ci_lower`, `ci_upper`, `se`, `horizon`, `response_vars`, `shock_var`, `cov_type`, `conf_level` | `report`, `plot_result`, `cumulative_irf`, `long_table`, `save_model` |

## Methodology

First-stage propensity scores ``\hat{p}(X_t)`` are estimated by maximum likelihood logit or probit regression (`estimate_propensity_score`) and clamped to `trimming`. Under `estimate_propensity_lp`, Hájek-normalized inverse propensity weights rebalance treated and control observations prior to weighted local projection regression [jorda2005](@cite).

Under `estimate_doubly_robust_lp`, horizon-specific treated and control outcome regressions ``\hat{\mu}_{1,h}(W_t)`` and ``\hat{\mu}_{0,h}(W_t)`` are combined with IPW residual adjustments to form per-observation AIPW influence scores ``\psi_{t,h}``. Asymptotic variance is estimated from the sample HAC or heteroskedasticity-robust variance of centered influence scores ``\psi_{t,h} - \hat{\theta}_h^{\text{DR}}`` [newey_west1987](@cite), [white1980](@cite), naturally accounting for overlapping forecast-error serial correlation across horizons.

### Error Diagnostics

- `DimensionMismatch`: thrown when `length(treatment) != size(Y, 1)` or `size(covariates, 1) != size(Y, 1)`.
- `SpecificationError`: thrown when `T_obs <= lags + horizon + 1` or when either treated or control groups lack sufficient observations to fit outcome regressions.
- `ArgumentError`: thrown when `ps_method` is not `:logit` or `:probit`, `trimming` violates ``0 < \tau_{\min} < \tau_{\max} < 1``, or `treatment` is constant (all `true` or all `false`).

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Linear Local Projections](@ref lp_standard), [State-Dependent Local Projections](@ref lp_state_dependent), [Instrumental Variable Local Projections](@ref lp_iv), [Structural Local Projections](@ref lp_structural), [Staggered Difference-in-Differences](@ref difference_in_differences), [Event-Study Local Projections](@ref event_study_lp), [Multivariate Time Series API](@ref api_multivariate).
