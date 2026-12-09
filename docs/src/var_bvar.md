# [VAR, Bayesian VAR, TVP-VAR & Quantile VAR](@id var_bvar)

Reduced-form and state-space vector autoregressions form the core empirical toolkit for dynamic macroeconomic modeling and forecasting [sims1980, lutkepohl2005, kilian_lutkepohl2017](@cite). This page documents frequentist OLS VAR (`estimate_var`, `select_lag_order`), conjugate Normal–Inverse-Wishart Bayesian VAR with Minnesota, sum-of-coefficients (SOC), and single-unit-root (SUR / dummy-initial-observation) priors (`estimate_bvar`, `optimize_hyperparameters_glp`), time-varying-parameter VAR with stochastic volatility (`estimate_tvpvar`), mixed-frequency Bayesian VAR (`estimate_mfvar`), recursive Quantile VAR (`estimate_qvar`), and unconditional or Waggoner–Zha conditional forecasting (`forecast`, `conditional_forecast`). For structural shock identification see [Structural VAR Identification](@ref svar_identification) and [Non-Gaussian, Heteroskedastic & SVARMA Identification](@ref statistical_identification); for heteroskedasticity- and autocorrelation-consistent (HAC) covariance estimators see [Linear, IV & Equation Systems](@ref linear_iv_systems).

## Syntax

```julia
# Frequentist VAR, lag selection, and unconditional/conditional forecasts
p_opt = select_lag_order(Y, max_p; criterion=:bic)
model = estimate_var(Y, p; check_stability=true, varnames=nothing, dates=nothing)
fc    = forecast(model, h; ci_method=:bootstrap, n_boot=500, conf_level=0.68,
                 stationary_only=false, rng=Random.default_rng(), seed=nothing)
cfc   = conditional_forecast(model, conditions, h; Q=nothing, n_sim=1000,
                             conf_level=0.68, seed=nothing, rng=Random.default_rng())

# Bayesian VAR (conjugate NIW, Minnesota / SOC / SUR dummies, GLP selection)
hyper = MinnesotaHyperparameters(; tau=3.0, decay=0.5, lambda=5.0, mu=2.0, omega=1.0)
glp   = optimize_hyperparameters_glp(Y, p; decay=0.5, omega=1.0, starts=4,
                                     max_iter=500, f_reltol=1e-8, verbose=true)
post  = estimate_bvar(Y, p; n_draws=1000, sampler=:direct, burnin=0, thin=1,
                      prior=:diffuse, hyper=nothing, hyperopt=:glp,
                      varnames=nothing, seed=nothing, rng=Random.default_rng())
bfc   = forecast(post, h; n_draws=nothing, conf_level=0.68, point_estimate=:mean,
                 store_draws=false, rng=Random.default_rng(), seed=nothing)

# Time-varying-parameter VAR with stochastic volatility (TVP-VAR-SV)
tvp   = estimate_tvpvar(Y, p; tvp=true, sv=true, n_draws=2000, burnin=1000, thin=1,
                        n_train=0, k_Q=0.01, k_S=0.1, k_W=0.01,
                        varnames=String[], seed=nothing, rng=Random.default_rng())
vol_m, vol_q = volatility_path(tvp; quantiles=[0.16, 0.5, 0.84])
tvp_irf = irf(tvp, horizon; t=tvp.T_eff, n_draws=500, quantiles=[0.16, 0.5, 0.84],
              stationary_only=true)

# Mixed-frequency Bayesian VAR (MF-VAR)
mf    = estimate_mfvar(data, p; low_freq=Int[], freq_ratio=3, aggregation=:growth,
                       n_draws=1000, burnin=500, prior=:minnesota, hyper=nothing,
                       varnames=String[], seed=nothing, rng=Random.default_rng())
z_m, z_q = latent_path(mf; quantiles=[0.16, 0.5, 0.84])

# Recursive Quantile VAR (QVAR) and Quantile IRFs
qvar  = estimate_qvar(Y, p, [0.10, 0.50, 0.90]; ordering=1:size(Y, 2),
                      cov_type=:asymptotic, n_boot=199, varnames=nothing,
                      rng=Random.default_rng(), seed=nothing)
qirf  = irf(qvar, H; shock=nothing, shock_size=1.0, tau_profile=0.10,
            baseline_tau=0.50, method=:analytical, ci_method=:none, n_boot=199,
            conf_level=0.68, rng=Random.default_rng(), seed=nothing)
```

## Quick Start

```@setup var_bvar
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(202604)
sim = dgp_var(rng; T=120, burn=80)
Y = sim.Y
vnames = ["GDP", "CPI", "FFR"]
```

Select the lag order on a common sample, fit the frequentist VAR(2), and inspect its summary table:

```@example var_bvar
p_bic = select_lag_order(Y, 4; criterion=:bic)
var_fit = estimate_var(Y, p_bic; varnames=vnames)
report(var_fit)
```

Fit a conjugate Minnesota BVAR with Giannone–Lenza–Primiceri hyperparameter selection and compute a 6-step posterior forecast:

```@example var_bvar
bvar_post = estimate_bvar(Y, p_bic; prior=:minnesota, hyperopt=:glp,
                          n_draws=60, varnames=vnames, rng=rng)
bvar_fc = forecast(bvar_post, 6; rng=rng)
(p_bic=p_bic, n_draws=bvar_post.n_draws,
 h1_gdp=round(bvar_fc.forecast[1, 1]; digits=4),
 h6_gdp=round(bvar_fc.forecast[6, 1]; digits=4))
```

## Specification & Usage

### Reduced-Form VAR and Lag Selection

A ``p``-lag reduced-form vector autoregression models an ``n \times 1`` vector ``y_t`` as a linear function of its own lags and serially uncorrelated reduced-form innovations [lutkepohl2005](@cite):

```math
y_t = c + \sum_{\ell=1}^{p} A_\ell y_{t-\ell} + u_t, \qquad u_t \sim (0, \Sigma_u), \qquad \hat{B} = (X' X)^{-1} X' Y_{\mathrm{eff}}, \qquad \hat{\Sigma}_u = \frac{1}{T_{\mathrm{eff}}} \hat{U}' \hat{U}
```

where:
- ``y_t \in \mathbb{R}^n`` is the vector of endogenous variables at date ``t`` and ``c \in \mathbb{R}^n`` is the intercept,
- ``A_1, \ldots, A_p \in \mathbb{R}^{n \times n}`` are autoregressive lag matrices stacked in `B` of dimension ``(1 + n p) \times n``,
- ``u_t \in \mathbb{R}^n`` is the reduced-form innovation with ML covariance ``\hat{\Sigma}_u`` over ``T_{\mathrm{eff}} = T - p`` effective observations,
- ``\mathrm{AIC}, \mathrm{BIC}, \mathrm{HQIC}`` penalize the full system parameter count ``n(1 + np)`` over the common sample ``t = p_{\max}+1, \ldots, T`` inside `select_lag_order`.

Unconditional forecasting iterates the estimated recursion forward with Kilian bootstrap-B intervals (`ci_method=:bootstrap`) that re-estimate coefficients on resampled pseudo-samples to capture both parameter and shock uncertainty [kilian1998](@cite), or analytic known-coefficient MSE bands (`ci_method=:analytic`):

```@example var_bvar
fc_var = forecast(var_fit, 6; ci_method=:bootstrap, n_boot=19, rng=rng)
report(fc_var)
```

![VAR multi-step unconditional forecast with confidence bands](assets/plots/forecast_var.svg)
![VAR multi-step unconditional forecast with confidence bands (dark)](assets/plots/forecast_var_dark.svg)

Point estimates match `predict(var_fit, 6)` identically, while the bootstrap-B intervals widen smoothly with horizon as both future innovations and coefficient uncertainty compound.

### Bayesian VAR, Minnesota/SOC/SUR Priors, and Samplers

The conjugate Normal–Inverse-Wishart BVAR pairs the Gaussian VAR likelihood with a matrix-normal/inverse-Wishart prior augmented by dummy observations encoding Minnesota shrinkage, sum-of-coefficients (SOC), and single-unit-root (SUR / dummy-initial-observation) beliefs [litterman1986, kadiyala_karlsson1997, sims_zha1995, banbura2023](@cite):

```math
\operatorname{vec}(B) \mid \Sigma \sim \mathcal{N}\!\left(\operatorname{vec}(B_0),\, \Sigma \otimes V_0\right), \qquad \Sigma \sim \mathcal{IW}(\nu_0, S_0), \qquad \hat{\gamma}_{\mathrm{GLP}} = \arg\max_{\gamma} \left[\log p(Y \mid \gamma) + \log p(\gamma)\right]
```

where:
- ``(B_0, V_0, \nu_0, S_0)`` are the conjugate Normal–Inverse-Wishart prior hyperparameters updated analytically via augmented regressions `(Y_aug, X_aug)`,
- ``\gamma = (\tau, \lambda, \mu)`` collects inverse overall tightness ``\tau`` (larger implies looser prior), SOC weight ``\lambda`` (shrinking ``\sum_\ell A_\ell \to I_n``), and SUR / co-persistence weight ``\mu`` (shrinking all variables jointly toward initial means),
- ``p(Y \mid \gamma)`` is the closed-form conjugate marginal likelihood (`log_marginal_likelihood`) combined with Gamma hyperpriors ``p(\gamma)`` in `optimize_hyperparameters_glp` [giannone_lenza_primiceri2015](@cite).

Setting `sampler=:direct` (default) draws exact i.i.d. samples from the conjugate posterior with zero autocorrelation; `sampler=:gibbs` runs the two-block Gibbs sampler (`B | \Sigma, Y` and `\Sigma | B, Y`) with `burnin` and `thin` for diagnostic comparisons:

```@example var_bvar
glp = optimize_hyperparameters_glp(Y, p_bic; starts=2, max_iter=80, verbose=false)
post_gibbs = estimate_bvar(Y, p_bic; prior=:minnesota, hyper=glp.hyper,
                           sampler=:gibbs, n_draws=60, burnin=20, thin=1,
                           varnames=vnames, rng=rng)
mean_mod = posterior_mean_model(post_gibbs)
(glp_tau=round(glp.hyper.tau; digits=3), glp_log_ml=round(glp.log_ml; digits=2),
 gibbs_draws=post_gibbs.n_draws, mean_aic=round(mean_mod.aic; digits=3))
```

![Bayesian VAR forecast with posterior credible intervals](assets/plots/forecast_bvar.svg)
![Bayesian VAR forecast with posterior credible intervals (dark)](assets/plots/forecast_bvar_dark.svg)

![MCMC trace diagnostics for Bayesian VAR Gibbs draws](assets/plots/mcmc_trace.svg)
![MCMC trace diagnostics for Bayesian VAR Gibbs draws (dark)](assets/plots/mcmc_trace_dark.svg)

The closed-form marginal likelihood lets `optimize_hyperparameters_glp` balance overall shrinkage ``\tau`` against SOC ``\lambda`` and SUR ``\mu`` jointly rather than fixing non-overall weights at arbitrary defaults.

### Conditional Forecasting (Waggoner–Zha)

Given hard (`sd = 0`) or soft (`sd > 0`) path constraints stacked as ``R \varepsilon = r`` over future structural shocks ``\varepsilon = (\varepsilon_{T+1}', \ldots, \varepsilon_{T+h}')'``, `conditional_forecast` samples from the exact conditional Gaussian shock distribution [waggoner_zha1999, antolin_diaz_petrella_rubio_ramirez2021](@cite):

```math
y_{T+s} = \hat{y}_{T+s} + \sum_{j=1}^{s} \Psi_{s-j} \varepsilon_{T+j}, \qquad \varepsilon \mid (R\varepsilon = r) \sim \mathcal{N}\!\left(R'(RR' + \Omega)^{-1} r,\; I - R'(RR' + \Omega)^{-1} R\right)
```

where:
- ``\hat{y}_{T+s}`` is the unconditional forecast and ``\Psi_s = \Phi_s P`` are the structural moving-average matrices for impact factor ``P = \operatorname{chol}(\Sigma) Q``,
- ``R`` stacks the relevant rows of ``\Psi_{k-j}`` for every `ForecastCondition`, ``r`` stores target-minus-unconditional discrepancies, and ``\Omega = \operatorname{diag}(\mathrm{sd}_m^2)`` encodes soft-condition variances.

```@example var_bvar
conds = [forecast_condition("FFR", 1, 0.25),
         forecast_condition("FFR", 2, 0.25; sd=0.05)]
cfc = conditional_forecast(bvar_post, conds, 4; rng=rng)
(h1_ffr_cond=round(cfc.forecast[1, 3]; digits=4),
 h1_gdp_cond=round(cfc.forecast[1, 1]; digits=4),
 h1_gdp_uncond=round(cfc.unconditional[1, 1]; digits=4))
```

Hard conditions hit the constrained observable path up to machine precision while leaving unconstrained shock directions stochastic; calling `conditional_forecast` on `BVARPosterior` propagates both parameter and shock uncertainty across stationary posterior draws.

### Time-Varying-Parameter VAR with Stochastic Volatility (TVP-VAR-SV)

When transmission dynamics or shock variances evolve over time, `estimate_tvpvar` implements the random-walk TVP-VAR with stochastic volatility using Carter–Kohn forward-filtering backward-sampling (FFBS) and the Kim–Shephard–Chib 10-component log-``\chi^2`` mixture in the corrected indicator-first Gibbs ordering [kim_shephard_chib1998, korobilis_schroder2025](@cite):

```math
y_t = X_t' B_t + A_t^{-1} \Sigma_t \varepsilon_t, \qquad B_t = B_{t-1} + \nu_t, \qquad a_t = a_{t-1} + \zeta_t, \qquad h_{i,t} = h_{i,t-1} + \eta_{i,t}
```

where:
- ``B_t`` stacks time-varying intercepts and lag slopes evolving with state covariance ``Q``,
- ``A_t`` is unit lower-triangular with free elements ``a_t`` evolving with block-diagonal covariance ``S``,
- ``\Sigma_t = \operatorname{diag}(\exp(h_{1,t}/2), \ldots, \exp(h_{n,t}/2))`` carries random-walk log-variances ``h_{i,t} = \log \sigma_{i,t}^2`` with innovation variances ``W_i``.

Setting `tvp=false` fixes ``(B_t, A_t)`` to obtain a constant-coefficient stochastic-volatility BVAR. Date-specific structural IRFs are computed via `irf(tvp_post, H; t=date)`, and posterior volatility trajectories via `volatility_path`:

```@example var_bvar
tvp_post = estimate_tvpvar(Y[1:70, 1:2], 1; n_draws=25, burnin=15,
                           n_train=20, varnames=["GDP", "CPI"], rng=rng)
vol_mean, _ = volatility_path(tvp_post)
irf_t1 = irf(tvp_post, 6; t=1, n_draws=25)
irf_tT = irf(tvp_post, 6; t=tvp_post.T_eff, n_draws=25)
(T_eff=tvp_post.T_eff, sigma_start=round.(vol_mean[1, :]; digits=3),
 sigma_end=round.(vol_mean[end, :]; digits=3),
 impact_diff=round(irf_tT.point_estimate[1, 2, 1] - irf_t1.point_estimate[1, 2, 1]; digits=4))
```

![TVP-VAR posterior stochastic volatility paths](assets/plots/tvpvar_volatility.svg)
![TVP-VAR posterior stochastic volatility paths (dark)](assets/plots/tvpvar_volatility_dark.svg)

Comparing `irf(tvp_post, H; t=t1)` against `irf(tvp_post, H; t=t2)` isolates changes in shock propagation from shifts in shock volatility ``\sigma_{i,t}``.

### Mixed-Frequency Bayesian VAR (MF-VAR)

To combine high-frequency (e.g., monthly) indicators with low-frequency (e.g., quarterly) aggregates marked as `NaN` between reference dates, `estimate_mfvar` casts the VAR at the high frequency and alternates conjugate NIW parameter draws with Durbin–Koopman simulation smoothing [durbin_koopman2012, cimadomo2022](@cite):

```math
y_{i,t}^{\mathrm{lo}} = \sum_{j=1}^{L_i} w_j z_{i,t-j+1}, \qquad z_t = c + \sum_{\ell=1}^{p} A_\ell z_{t-\ell} + u_t
```

where:
- ``z_t \in \mathbb{R}^n`` is the latent high-frequency vector equal to observed data for high-frequency series,
- ``w_j`` are deterministic temporal-aggregation weights selected by `aggregation` (`:stock`, `:flow`, `:average`, or `:growth` triangular Mariano–Murasawa weights over ``2m - 1`` lags for frequency ratio ``m``).

```@example var_bvar
Y_mf = copy(Y[1:60, 1:2])
for t in 1:60
    t % 3 != 0 && (Y_mf[t, 2] = NaN)
end
mf_post = estimate_mfvar(Y_mf, 2; low_freq=[2], freq_ratio=3,
                         aggregation=:average, n_draws=25, burnin=15,
                         varnames=["MonthlyIP", "QuarterlyCPI"], rng=rng)
z_mean, _ = latent_path(mf_post)
mf_fc = forecast(mf_post, 4; rng=rng)
(T_hf=mf_post.T_hf, interp_last=round(z_mean[end, 2]; digits=4),
 fc_h1=round.(mf_fc.forecast[1, :]; digits=4))
```

Because the Durbin–Koopman smoother enforces noiseless aggregation rows identically at every observed low-frequency date, `latent_path` matches the temporal aggregate exactly while preserving high-frequency cross-variable dynamics for `irf` and `forecast`.

### Recursive Quantile VAR (QVAR)

To capture asymmetric tail transmission and growth-at-risk dynamics, `estimate_qvar` estimates a recursive structural Quantile VAR across quantile levels ``\tau \in (0, 1)`` via interior-point quantile regression [koenker_bassett1978, chavleishvili_manganelli2024](@cite):

```math
A_0(\tau)\, y_t = c(\tau) + \sum_{\ell=1}^{p} A_\ell(\tau)\, y_{t-\ell} + u_t(\tau), \qquad Q_\tau\!\left(u_{i,t}(\tau) \mid \mathcal{F}_{i,t}\right) = 0
```

where:
- ``A_0(\tau)`` is unit lower-triangular in `ordering` coordinates with contemporaneous causal feedback from predecessor variables,
- ``c(\tau), A_\ell(\tau)`` are quantile-specific structural intercepts and lag matrices with Powell sandwich (`cov_type=:asymptotic`) or moving-block bootstrap (`cov_type=:bootstrap`) standard errors,
- `irf(qvar, H; tau_profile=...)` propagates tail shocks analytically along a horizon-varying quantile path (`method=:analytical`) or via paired forward quantile simulation (`method=:simulation`).

```@example var_bvar
qvar = estimate_qvar(Y, 1, [0.10, 0.50, 0.90]; cov_type=:asymptotic,
                     varnames=vnames, rng=rng)
qirf_tail = irf(qvar, 6; shock=3, tau_profile=0.10, method=:analytical)
qirf_med  = irf(qvar, 6; shock=3, tau_profile=0.50, method=:analytical)
(taus=qvar.taus,
 gdp_impact_q10=round(qirf_tail.values[1, 1, 1]; digits=4),
 gdp_impact_q50=round(qirf_med.values[1, 1, 1]; digits=4))
```

![Quantile VAR coefficient profiles across quantile levels](assets/plots/qvar_coefficients.svg)
![Quantile VAR coefficient profiles across quantile levels (dark)](assets/plots/qvar_coefficients_dark.svg)

Comparing responses at ``\tau = 0.10`` versus ``\tau = 0.50`` reveals whether adverse shocks amplify downside macroeconomic risk more strongly than median fluctuations.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `check_stability` | `Bool` | `true` | Warn in `estimate_var` if companion maximum eigenvalue modulus ``\ge 1``. |
| `criterion` | `Symbol` | `:bic` | Information criterion in `select_lag_order` (`:aic`, `:bic`, or `:hqic`). |
| `ci_method` | `Symbol` | `:bootstrap` | VAR forecast interval method (`:bootstrap`, `:analytic`, or `:none`; defaults to `:none` on `irf(::QuantileVARModel)`). |
| `n_boot` | `Int` | `500` | Bootstrap replications on `forecast(::VARModel)` (`199` on `estimate_qvar` / `irf(::QuantileVARModel)`). |
| `conf_level` | `Real` | `0.68` | Confidence or credible band coverage (`DEFAULT_CI_MACRO`). |
| `stationary_only` | `Bool` | `false` | Reject explosive bootstrap re-estimates in `forecast(::VARModel)` (`true` on `irf(::TVPVARPosterior)`). |
| `sampler` | `Symbol` | `:direct` | Conjugate BVAR posterior sampler (`:direct` i.i.d. or `:gibbs` two-block MCMC). |
| `prior` | `Symbol` | `:diffuse` | BVAR prior (`:diffuse` or `:minnesota`; defaults to `:minnesota` on `estimate_mfvar`). |
| `hyper` | `Union{Nothing,MinnesotaHyperparameters}` | `nothing` | Fixed `MinnesotaHyperparameters`; `nothing` triggers automatic selection. |
| `hyperopt` | `Symbol` | `:glp` | Automatic Minnesota selection (`:glp` joint marginal-likelihood MAP or `:grid` over `tau`). |
| `tau` | `Real` | `3.0` | Inverse overall Minnesota shrinkage in `MinnesotaHyperparameters` (larger is looser). |
| `decay` | `Real` | `0.5` | Minnesota lag-decay exponent ``\ell^{\mathrm{decay}}``. |
| `lambda` | `Real` | `5.0` | Sum-of-coefficients (SOC) dummy-observation weight. |
| `mu` | `Real` | `2.0` | Single-unit-root (SUR / dummy-initial-observation) co-persistence weight. |
| `omega` | `Real` | `1.0` | Residual-covariance dummy replication weight (`<= 0` omits block). |
| `tvp` | `Bool` | `true` | Enable drifting VAR coefficients and ``A_t`` in `estimate_tvpvar` (`false` for constant-coefficient SV-BVAR). |
| `sv` | `Bool` | `true` | Enable stochastic volatility in `estimate_tvpvar`. |
| `n_train` | `Int` | `0` | Training-sample length for `estimate_tvpvar` (`0` uses ``\max(4p+n+2, \lfloor T/4 \rfloor)``). |
| `k_Q` | `Real` | `0.01` | Prior scale multiplier on coefficient random-walk covariance ``Q``. |
| `k_S` | `Real` | `0.1` | Prior scale multiplier on contemporaneous ``A_t`` random-walk covariance ``S``. |
| `k_W` | `Real` | `0.01` | Prior scale multiplier on log-volatility innovation variances ``W``. |
| `freq_ratio` | `Int` | `3` | High-frequency periods per low-frequency period in `estimate_mfvar` (`3` for monthly/quarterly). |
| `aggregation` | `Union{Symbol,Vector{Symbol}}` | `:growth` | Temporal aggregation rule (`:growth`, `:flow`, `:average`, or `:stock`). |
| `cov_type` | `Symbol` | `:asymptotic` | QVAR standard error estimator (`:asymptotic` Powell sandwich, `:bootstrap`, or `:none`). |
| `tau_profile` | `Union{Real,AbstractVector}` | `0.10` | Horizon quantile level(s) for `irf(::QuantileVARModel)`. |
| `baseline_tau` | `Real` | `0.50` | Reference baseline quantile for initial conditions and padding in QVAR IRFs. |

## Stored Results

| Result Type | Key Fields | Accessors / Verbs |
|---|---|---|
| `VARModel{T}` | `Y`, `p`, `B`, `U`, `Sigma`, `aic`, `bic`, `hqic`, `varnames`, `dates` | `coef`, `residuals`, `vcov`, `stderror`, `confint`, `predict`, `r2`, `loglikelihood`, `nvars`, `nlags`, `effective_nobs`, `forecast`, `conditional_forecast`, `report` |
| `VARForecast{T}` | `forecast`, `ci_lower`, `ci_upper`, `horizon`, `ci_method`, `conf_level`, `varnames`, `dates` | `point_forecast`, `lower_bound`, `upper_bound`, `forecast_horizon`, `report`, `plot_result` |
| `BVARPosterior{T}` | `B_draws`, `Sigma_draws`, `n_draws`, `p`, `n`, `data`, `prior`, `sampler`, `varnames`, `manifest` | `posterior_mean_model`, `posterior_median_model`, `forecast`, `conditional_forecast`, `irf`, `fevd`, `historical_decomposition`, `reproduce`, `report` |
| `GLPHyperparameters{T}` | `hyper`, `log_ml`, `log_posterior`, `converged`, `at_bound`, `iterations`, `log_ml_default` | `report` |
| `BVARForecast{T}` | `forecast`, `ci_lower`, `ci_upper`, `horizon`, `conf_level`, `point_estimate`, `varnames` | `point_forecast`, `lower_bound`, `upper_bound`, `report`, `plot_result` |
| `ConditionalForecast{T}` | `forecast`, `ci_lower`, `ci_upper`, `horizon`, `conf_level`, `varnames`, `conditions`, `unconditional`, `shocks`, `identification`, `n_draws`, `manifest` | `point_forecast`, `lower_bound`, `upper_bound`, `report`, `plot_result` |
| `TVPVARPosterior{T}` | `B_draws`, `A_draws`, `H_draws`, `Q_draws`, `S_draws`, `W_draws`, `Y`, `p`, `n`, `T_eff`, `n_train`, `tvp`, `sv`, `varnames`, `manifest` | `volatility_path`, `irf`, `report`, `plot_result` |
| `MFVARPosterior{T}` | `B_draws`, `Sigma_draws`, `Z_draws`, `data`, `p`, `n`, `T_hf`, `low_freq`, `freq_ratio`, `aggregation`, `varnames`, `manifest` | `latent_path`, `irf`, `forecast`, `report`, `plot_result` |
| `QuantileVARModel{T}` | `A0_list`, `B_list`, `resid_list`, `se_list`, `taus`, `ordering`, `Y`, `p`, `varnames`, `manifest` | `coef`, `stderror`, `vcov`, `confint`, `residuals`, `nvars`, `nlags`, `irf`, `report`, `plot_result` |
| `QuantileImpulseResponse{T}` | `values`, `ci_lower`, `ci_upper`, `horizon`, `tau_profile`, `baseline_tau`, `shock_size`, `method`, `ci_type`, `conf_level`, `variables`, `shocks` | `point_estimate`, `has_uncertainty`, `uncertainty_bounds`, `report`, `plot_result` |

## Methods & Formulas

- **Conjugate NIW dummy augmentation**: `gen_dummy_obs` stacks ``np`` own-lag Minnesota rows, ``n`` SOC rows (`lambda > 0`), one SUR co-persistence row (`mu > 0`), and `max(1, round(Int, omega))` covariance blocks scaled by univariate AR(1) residual standard deviations ``\hat{\sigma}_i`` so the prior is scale-invariant across series measured in levels or log-differences. `log_marginal_likelihood` retains the exact multivariate Gamma ratio ``\Gamma_n(\nu_{\mathrm{post}}/2) / \Gamma_n(\nu_{\mathrm{prior}}/2)`` and ``-(T_{\mathrm{eff}} n / 2)\log\pi`` constant for valid cross-model comparison.
- **TVP-VAR and MF-VAR state-space samplers**: `estimate_tvpvar` calibrates initial-state priors from the leading `n_train` observations, draws ``B_{1:T}`` and equation-wise ``a_{1:T}`` via PSD-stabilized Carter–Kohn FFBS, and updates log-volatility indicators before log-variances to preserve exact target invariance. `estimate_mfvar` runs Durbin–Koopman perturbation smoothing on the singular ``nL``-dimensional companion state (`L = max(p, max_i length(w_i))`), ensuring zero aggregation error at low-frequency observation dates.
- **QVAR check-loss solver**: Each recursive equation minimizes the Koenker–Bassett check loss ``\sum_t \rho_\tau(y_{i,t} - z_{i,t}'\theta)`` via a primal-dual interior-point solver. When `irf` is called with `tau_profile` values between fitted grid points, `(A_0(\tau), B(\tau))` are linearly interpolated across sorted `taus`.
- **Diagnostics and error conditions**: Non-finite inputs, insufficient observations (`T <= p + n*p + 1`), invalid quantile bounds outside ``(0, 1)``, invalid `ordering` permutations, or missing observations in high-frequency `estimate_mfvar` columns throw `ArgumentError` or `DimensionMismatch`. Explosive posterior ensembles where every draw has companion modulus ``\ge 1`` throw `ConvergenceError` in `forecast` / `conditional_forecast` / `irf`, while non-converged or boundary-pinned GLP searches set `converged = false` and `at_bound = true`.

## References

- Antolín-Díaz, Petrella & Rubio-Ramírez (2021): [antolin_diaz_petrella_rubio_ramirez2021](@cite)
- Bańbura, Giannone & Lenza (2023): [banbura2023](@cite)
- Chavleishvili & Manganelli (2024): [chavleishvili_manganelli2024](@cite)
- Cimadomo, Giannone, Lenza, Monti & Sokol (2022): [cimadomo2022](@cite)
- Durbin & Koopman (2012): [durbin_koopman2012](@cite)
- Giannone, Lenza & Primiceri (2015): [giannone_lenza_primiceri2015](@cite)
- Kadiyala & Karlsson (1997): [kadiyala_karlsson1997](@cite)
- Kilian (1998): [kilian1998](@cite)
- Kilian & Lütkepohl (2017): [kilian_lutkepohl2017](@cite)
- Kim, Shephard & Chib (1998): [kim_shephard_chib1998](@cite)
- Koenker & Bassett (1978): [koenker_bassett1978](@cite)
- Korobilis & Schröder (2025): [korobilis_schroder2025](@cite)
- Litterman (1986): [litterman1986](@cite)
- Lütkepohl (2005): [lutkepohl2005](@cite)
- Sims (1980): [sims1980](@cite)
- Sims & Zha (1995): [sims_zha1995](@cite)
- Waggoner & Zha (1999): [waggoner_zha1999](@cite)

**See also:** [VECM & Dynamic Panel VAR](@ref vecm_pvar), [Structural VAR Identification](@ref svar_identification), [Non-Gaussian, Heteroskedastic & SVARMA Identification](@ref statistical_identification), [Innovation Accounting](@ref innovation_accounting), [Local Projections](@ref local_projections), [Linear, IV & Equation Systems](@ref linear_iv_systems), [Forecast Evaluation](@ref forecast_evaluation), [API Reference](@ref api_page).
