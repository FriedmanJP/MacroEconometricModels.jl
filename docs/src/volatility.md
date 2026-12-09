# [Univariate Volatility & Stochastic Volatility](@id volatility)

Univariate conditional heteroskedasticity and latent-volatility models estimate time-varying return variance, asymmetric news responses, long-memory persistence, mixed-frequency macro-volatility linkages, and multi-step variance forecasts. This page covers `estimate_arch`, `estimate_garch`, `estimate_egarch`, `estimate_gjr_garch`, `estimate_aparch`, `estimate_igarch`, `estimate_cgarch`, `estimate_figarch`, `estimate_fiegarch`, `estimate_garch_midas`, and Bayesian stochastic volatility (`estimate_sv`), together with `news_impact_curve`, `forecast`, `component_variances`, and residual diagnostics (`test_arch_lm`, `test_ljung_box_squared`, `test_sign_bias`, `test_nyblom`). Multivariate covariance models live on [Multivariate GARCH Models](@ref mgarch).

```@setup vol
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(2026)

y_garch = dgp_garch_family(rng; kind=:garch, omega=0.04, alpha=0.10, beta=0.82,
                           T=140, burn=40).y
y_gjr   = dgp_garch_family(rng; kind=:gjr, omega=0.04, alpha=0.05, gamma=0.14,
                           beta=0.78, T=140, burn=40).y
y_sv    = dgp_sv(rng; mu=-0.5, phi=0.90, sigma_eta=0.25, T=90, burn=30).y

n_blk = 20
m_hf  = 5
x_lf  = 0.6 .* randn(rng, n_blk)
r_hf  = vcat([sqrt(exp(-0.5 + 0.8 * x_lf[b])) .* randn(rng, m_hf) for b in 1:n_blk]...)
```

## Syntax

```julia
# Core ARCH / GARCH / asymmetric / power / integrated / component models
m = estimate_arch(y, q; method=:mle, max_iter=500)
m = estimate_garch(y, p=1, q=1; method=:mle, dist=:normal, max_iter=1000)
m = estimate_egarch(y, p=1, q=1; method=:mle, dist=:normal, max_iter=1000)
m = estimate_gjr_garch(y, p=1, q=1; method=:mle, dist=:normal, max_iter=1000)
m = estimate_aparch(y, p=1, q=1; fix_delta=nothing, fix_gamma=nothing,
                    method=:mle, max_iter=1500)
m = estimate_igarch(y, p=1, q=1; method=:mle, max_iter=1000)
m = estimate_cgarch(y; method=:mle, max_iter=1000)

# Long-memory and mixed-frequency GARCH models
m = estimate_figarch(r, p=1, q=1; d0=0.4, trunc_lag=1000, dist=:normal, max_iter=1000)
m = estimate_fiegarch(r, p=1, q=1; d0=0.4, trunc_lag=1000, dist=:normal, max_iter=1000)
m = estimate_garch_midas(r, x_lf; K=12, m, rv=:macro, span=:fixed, max_iter=1000)
m = estimate_garch_midas(r; K=12, m, rv=:realized, span=:fixed, max_iter=1000)

# Bayesian stochastic volatility (Gibbs sampler)
sv = estimate_sv(y; n_draws=2000, burnin=1000, dist=:normal, leverage=false,
                 quantiles=DEFAULT_QUANTILES_MACRO, seed=nothing, rng=Random.default_rng())

# Analysis, diagnostics, forecasting, and DGPs
nic = news_impact_curve(m; range=(-3.0, 3.0), n_points=200)
fc  = forecast(m, h; conf_level=DEFAULT_CI_MACRO, n_sim=10000, rng=Random.default_rng(), seed=nothing)
fc  = forecast(m::GARCHMIDASModel, h)
fc  = forecast(sv::SVModel, h; conf_level=DEFAULT_CI_MACRO, rng=Random.default_rng(), seed=nothing)
cv  = component_variances(m::CGARCHModel)
sb  = test_sign_bias(m)
ny  = test_nyblom(m)
alm = test_arch_lm(y_or_m, q=5)
lbs = test_ljung_box_squared(y_or_m; lags=10)
sim = dgp_garch_family(rng; kind=:garch, omega=0.02, alpha=0.08, beta=0.88, T=3000, burn=500)
sim = dgp_sv(rng; mu=-0.5, phi=0.95, sigma_eta=0.2, rho_lev=0.0, nu=Inf, T=1500, burn=200)
```

Every `estimate_*` function above also accepts a single-column `TimeSeriesData` container directly.

## Quick Start

Estimate a Gaussian `GARCH(1,1)` model and inspect its parameter table, persistence, and unconditional variance:

```@example vol
g11 = estimate_garch(y_garch, 1, 1; max_iter=30)
report(g11)
```

Fit an asymmetric `GJR-GARCH(1,1)` with standardized Student-``t`` innovations and check its shape parameter and half-life:

```@example vol
gjr_t = estimate_gjr_garch(y_gjr, 1, 1; dist=:student_t, max_iter=30)
(dist = gjr_t.dist, shape = round(gjr_t.shape; digits=2),
 gamma = round(gjr_t.gamma[1]; digits=4),
 persistence = round(persistence(gjr_t); digits=4),
 halflife = round(halflife(gjr_t); digits=2))
```

Estimate a Bayesian Stochastic Volatility model via the Kim–Shephard–Chib Gibbs sampler:

```@example vol
sv_norm = estimate_sv(y_sv; n_draws=50, burnin=15, rng=Xoshiro(101))
report(sv_norm)
```

## Specification & Usage

### ARCH, GARCH, Asymmetric & Power Volatility Models

Conditional variance models write demeaned returns as ``y_t = \mu + \varepsilon_t`` with ``\varepsilon_t = \sigma_t z_t``, where standardized innovations ``z_t`` have zero mean and unit variance. The core conditional-variance recursions [engle1982](@cite), [bollerslev1986](@cite), [nelson1991](@cite), [glosten_jagannathan_runkle1993](@cite), [ding_granger_engle1993](@cite) are:

```math
\begin{aligned}
\text{GARCH}(p,q): \quad & \sigma_t^2 = \omega + \sum_{i=1}^{q} \alpha_i \varepsilon_{t-i}^2 + \sum_{j=1}^{p} \beta_j \sigma_{t-j}^2 \\
\text{GJR-GARCH}(p,q): \quad & \sigma_t^2 = \omega + \sum_{i=1}^{q} \bigl(\alpha_i + \gamma_i \mathbf{1}\{\varepsilon_{t-i} < 0\}\bigr)\varepsilon_{t-i}^2 + \sum_{j=1}^{p} \beta_j \sigma_{t-j}^2 \\
\text{EGARCH}(p,q): \quad & \ln \sigma_t^2 = \omega + \sum_{i=1}^{q}\Bigl(\alpha_i \bigl(|z_{t-i}| - \sqrt{2/\pi}\bigr) + \gamma_i z_{t-i}\Bigr) + \sum_{j=1}^{p} \beta_j \ln \sigma_{t-j}^2 \\
\text{APARCH}(p,q): \quad & \sigma_t^\delta = \omega + \sum_{i=1}^{q} \alpha_i \bigl(|\varepsilon_{t-i}| - \gamma_i \varepsilon_{t-i}\bigr)^\delta + \sum_{j=1}^{p} \beta_j \sigma_{t-j}^\delta
\end{aligned}
```

where:
- ``\sigma_t^2`` is the conditional variance at date ``t`` and ``z_t = \varepsilon_t / \sigma_t`` is the standardized shock
- ``\omega`` is the variance intercept (positive for level recursions; unconstrained in log-variance EGARCH)
- ``\alpha_i`` and ``\beta_j`` govern ARCH shock sensitivity and GARCH variance persistence (`ARCH(q)` sets ``p = 0``)
- ``\gamma_i`` measures leverage asymmetry (``\gamma_i > 0`` in GJR-GARCH and APARCH, ``\gamma_i < 0`` in EGARCH, when negative shocks raise volatility more)
- ``\delta > 0`` is the APARCH Box–Cox power parameter nesting GARCH (`fix_delta=2.0, fix_gamma=0.0`), GJR-GARCH (`fix_delta=2.0`), and threshold ARCH (`fix_delta=1.0`)

For `estimate_garch`, `estimate_egarch`, and `estimate_gjr_garch`, setting `dist=:student_t` (``\nu > 2``) or `dist=:ged` (generalized error distribution, ``\nu > 0``) estimates a unit-variance fat-tailed innovation density jointly with the variance recursion and stores the estimated shape in `m.shape`. News impact curves [engle_ng1993](@cite), sign/size bias diagnostics (`test_sign_bias`), and parameter-stability tests (`test_nyblom`) [nyblom1989](@cite), [hansen1992_instability](@cite) evaluate specification adequacy:

```@example vol
m_arch  = estimate_arch(y_garch, 1; max_iter=30)
m_eg    = estimate_egarch(y_gjr, 1, 1; dist=:ged, max_iter=30)
m_ap    = estimate_aparch(y_gjr, 1, 1; fix_delta=1.0, max_iter=60)
nic_gjr = news_impact_curve(gjr_t; n_points=50)
sb_res  = test_sign_bias(g11)
ny_res  = test_nyblom(g11)
report(sb_res)
```

```@example vol
(arch_aic = round(aic(m_arch); digits=2), egarch_shape = round(m_eg.shape; digits=2),
 aparch_delta = m_ap.delta, aparch_gamma = round(m_ap.gamma[1]; digits=4),
 nic_neg_vs_pos = round(nic_gjr.variance[1] / nic_gjr.variance[end]; digits=3),
 nyblom_joint = round(ny_res.joint; digits=3), nyblom_cv5 = ny_res.cv_joint)
```

The sign-bias diagnostic checks whether lagged shock signs or magnitudes still predict squared standardized residuals after filtering, while `nic_gjr.variance[1] / nic_gjr.variance[end] > 1` confirms the steeper left wing of the asymmetric news impact curve under negative shocks. Visualizing fitted volatility and the news impact curve:

```julia
plot_result(g11)
plot_result(g11; view=:news_impact)
```

![GARCH conditional volatility and standardized residuals](assets/plots/model_garch.svg)
![GARCH conditional volatility and standardized residuals (dark)](assets/plots/model_garch_dark.svg)

![GARCH news impact curve](assets/plots/news_impact_curve.svg)
![GARCH news impact curve (dark)](assets/plots/news_impact_curve_dark.svg)

### Integrated, Component, Long-Memory & GARCH-MIDAS Models

When volatility shocks exhibit unit persistence, dual permanent–transitory dynamics, hyperbolic decay, or low-frequency macroeconomic drivers, the package provides `estimate_igarch` [engle_bollerslev1986](@cite), `estimate_cgarch` [engle_lee1999](@cite), `estimate_figarch` [baillie_bollerslev_mikkelsen1996](@cite), `estimate_fiegarch` [bollerslev_mikkelsen1996](@cite), and `estimate_garch_midas` [engle_ghysels_sohn2013](@cite):

```math
\begin{aligned}
\text{CGARCH}(1,1): \quad & \sigma_t^2 = q_t + \alpha(\varepsilon_{t-1}^2 - q_{t-1}) + \beta(\sigma_{t-1}^2 - q_{t-1}), \quad q_t = \omega + \rho(q_{t-1} - \omega) + \phi(\varepsilon_{t-1}^2 - \sigma_{t-1}^2) \\
\text{FIGARCH}(p,d,q): \quad & \sigma_t^2 = \frac{\omega}{1 - \beta(1)} + \Bigl[1 - \bigl(1 - \beta(L)\bigr)^{-1}\phi(L)(1 - L)^d\Bigr]\varepsilon_t^2 = \omega^* + \sum_{i=1}^{K} \lambda_i \varepsilon_{t-i}^2 \\
\text{FIEGARCH}(p,d,q): \quad & \ln \sigma_t^2 = \omega + \sum_{j=0}^{K} \psi_j \bigl(\theta z_{t-1-j} + \gamma(|z_{t-1-j}| - \sqrt{2/\pi})\bigr) \\
\text{GARCH-MIDAS}: \quad & \sigma_{i,t}^2 = \tau_t g_{i,t}, \quad g_{i,t} = (1 - \alpha - \beta) + \alpha \frac{(r_{i-1,t} - \mu)^2}{\tau_{i-1}} + \beta g_{i-1,t}, \quad \tau_t = \exp\!\Bigl(m + \theta \sum_{k=1}^{K} \varphi_k(w) X_{t-k}\Bigr)
\end{aligned}
```

where:
- ``q_t`` is the permanent volatility trend in Component-GARCH with persistence ``\rho > \alpha + \beta`` and long-run level ``\omega``
- ``d \in (0, 1)`` is the fractional-integration order producing hyperbolic lag decay ``\lambda_i \propto i^{-1-d}`` truncated at `trunc_lag` (``K``)
- ``\psi_j`` are the truncated ``(1 - \beta(L))^{-1}\phi(L)(1 - L)^{-d}`` MA(``\infty``) weights for FIEGARCH log-variance
- ``\tau_t`` is the slowly varying MIDAS long-run variance driven by `K` low-frequency lags ``X_{t-k}`` with monotone Beta weights ``\varphi_k(w)`` (``w > 1``), and ``g_{i,t}`` is the unit-mean high-frequency GARCH(1,1) component

`estimate_igarch` imposes ``\sum \alpha_i + \sum \beta_j = 1`` exactly via a multinomial-logit simplex, so `persistence(m) == 1` and `unconditional_variance(m) == Inf`. Multi-step variance forecasts (`forecast`) return `VolatilityForecast` with empirical simulation quantiles (or `GARCHMIDASForecast` decomposing total, long-run, and short-run forecasts):

```@example vol
m_ig   = estimate_igarch(y_garch, 1, 1; max_iter=30)
m_cg   = estimate_cgarch(y_garch; max_iter=30)
fc_vol = forecast(g11, 6; n_sim=100, rng=Xoshiro(102))
report(fc_vol)
```

```@example vol
m_fi  = estimate_figarch(y_garch, 1, 1; trunc_lag=15, max_iter=60)
m_fie = estimate_fiegarch(y_garch, 1, 1; trunc_lag=15, max_iter=30)
m_gm  = estimate_garch_midas(r_hf, x_lf; K=4, m=m_hf, max_iter=60)
cv    = component_variances(m_cg)
(igarch_pers = round(persistence(m_ig); digits=6),
 cgarch_rho = round(m_cg.rho; digits=4), cgarch_perm_mean = round(mean(cv.permanent); digits=4),
 figarch_d = round(m_fi.d; digits=4), figarch_neg_lam = m_fi.n_neg_lambda,
 fiegarch_d = round(m_fie.d; digits=4), garch_midas_vr = round(m_gm.variance_ratio; digits=4))
```

In `GARCHMIDASModel`, `variance_ratio` measures ``\operatorname{Var}(\ln \tau_t) / \operatorname{Var}(\ln \sigma_t^2)``, quantifying the share of total log-variance variation attributable to the low-frequency driver, while `m_fi.n_neg_lambda` reports any violations of the Baillie–Bollerslev–Mikkelsen non-negativity conditions on the truncated ``\lambda``-weights. Plotting the variance forecast fan:

```julia
plot_result(fc_vol; history=g11.conditional_variance)
```

![Conditional variance forecast fan with history](assets/plots/forecast_volatility.svg)
![Conditional variance forecast fan with history (dark)](assets/plots/forecast_volatility_dark.svg)

### Stochastic Volatility (SV)

Unlike GARCH models where ``\sigma_t^2`` is deterministic given past returns, stochastic volatility [taylor1986](@cite) assigns an independent latent AR(1) process to log-variance ``h_t = \ln \sigma_t^2``:

```math
y_t = \exp(h_t / 2)\,\varepsilon_t, \qquad h_t = \mu + \phi (h_{t-1} - \mu) + \rho \sigma_\eta z_{t-1} + \sigma_\eta \sqrt{1 - \rho^2}\,\eta_t
```

where:
- ``h_t`` is the unobserved log-variance state with unconditional mean ``\mu``, persistence ``|\phi| < 1``, and volatility-of-volatility ``\sigma_\eta > 0``
- ``\varepsilon_t`` is the return innovation, either standard normal (`dist=:normal`) or Student-``t`` (`dist=:student_t`) represented as a Gamma scale mixture ``\lambda_t`` with Metropolis–Hastings updates for degrees of freedom ``\nu > 2``
- ``\rho \in (-1, 1)`` is the leverage correlation estimated when `leverage=true` (zero when `leverage=false`) and ``\eta_t \sim \mathcal{N}(0, 1)``

`estimate_sv` supports `dist=:normal` and `dist=:student_t` (with optional `leverage=true` for return-volatility asymmetry; a separate skew-``t`` SV density is not implemented). Posterior predictive variance forecasts simulate forward from every stored posterior draw ``(\mu^{(s)}, \phi^{(s)}, \sigma_\eta^{(s)}, h_T^{(s)})``:

```@example vol
sv_t = estimate_sv(y_sv; n_draws=50, burnin=15, dist=:student_t, leverage=true, rng=Xoshiro(103))
fc_sv = forecast(sv_t, 5; rng=Xoshiro(104))
(dist = sv_t.dist, leverage = sv_t.leverage,
 mu = round(mean(sv_t.mu_post); digits=3), phi = round(mean(sv_t.phi_post); digits=3),
 fc_h1 = round(fc_sv.forecast[1]; digits=4), fc_h5 = round(fc_sv.forecast[5]; digits=4))
```

```julia
plot_result(sv_t)
```

![Stochastic volatility posterior mean and credible band](assets/plots/model_sv.svg)
![Stochastic volatility posterior mean and credible band (dark)](assets/plots/model_sv_dark.svg)

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:mle` | Estimation method for `estimate_arch` through `estimate_aparch` (must be `:mle`) |
| `dist` | `Symbol` | `:normal` | Innovation density: `:normal`, `:student_t`, or `:ged` (GARCH/EGARCH/GJR); `:normal` or `:student_t` (`estimate_sv`); `:normal` (FIGARCH/FIEGARCH) |
| `max_iter` | `Int` | `500` (`arch`), `1000` (GARCH family), `1500` (`aparch`) | Optimizer iteration cap for L-BFGS (and scaled Nelder–Mead warm-start) |
| `fix_delta` | `Union{Nothing,Real}` | `nothing` | Pin APARCH power ``\delta > 0`` (`2.0` for GARCH/GJR, `1.0` for threshold ARCH) |
| `fix_gamma` | `Union{Nothing,Real}` | `nothing` | Pin APARCH leverage ``\gamma \in (-1, 1)`` across all lags |
| `d0` | `Real` | `0.4` | Initial fractional-integration order ``d \in (0, 1)`` for FIGARCH/FIEGARCH |
| `trunc_lag` | `Int` | `1000` | Truncation lag ``K`` for FIGARCH ARCH(``\infty``) and FIEGARCH MA(``\infty``) weights |
| `K` | `Int` | `12` | Number of low-frequency MIDAS lags in `estimate_garch_midas` (``K \ge 2``) |
| `m` | `Int` | required | High-to-low frequency ratio (HF observations per LF block) in `estimate_garch_midas` |
| `rv` | `Symbol` | `:macro` (`x_lf` given), `:realized` (omitted) | Long-run driver in `estimate_garch_midas`: exogenous `:macro` or block `:realized` variance |
| `span` | `Symbol` | `:fixed` | GARCH-MIDAS long-run sampling window: calendar-block `:fixed` or `:rolling` RV |
| `n_draws` | `Int` | `2000` | Retained post-burn-in MCMC draws in `estimate_sv` |
| `burnin` | `Int` | `1000` | Discarded initial Gibbs iterations in `estimate_sv` |
| `leverage` | `Bool` | `false` | Estimate return–volatility innovation correlation ``\rho`` in `estimate_sv` |
| `quantiles` | `Vector{<:Real}` | `DEFAULT_QUANTILES_MACRO` | Posterior volatility quantile levels (`[0.16, 0.5, 0.84]`) stored in `SVModel` |
| `cov_type` | `Symbol` | `:robust` | Standard-error covariance in `stderror`: `:robust` (QMLE sandwich) or `:hessian` |
| `conf_level` | `Real` | `DEFAULT_CI_MACRO` | Coverage probability (`0.68`) for `forecast` intervals and `confint` |
| `n_sim` | `Int` | `10000` | Monte Carlo paths used to build variance forecast quantiles (ARCH/GARCH family) |
| `range` | `Tuple{Real,Real}` | `(-3.0, 3.0)` | Shock grid bounds in standard-deviation units for `news_impact_curve` |
| `n_points` | `Int` | `200` | Number of evaluation grid points in `news_impact_curve` |
| `seed` / `rng` | `Union{Integer,Nothing}` / `AbstractRNG` | `nothing` / `Random.default_rng()` | Reproducible RNG controls for `estimate_sv` and simulation-based `forecast` |

## Stored Results

| Type | Key Fields | Accessors & Reporting |
|---|---|---|
| `ARCHModel{T}` | `y`, `q`, `mu`, `omega`, `alpha`, `conditional_variance`, `standardized_residuals`, `residuals`, `fitted`, `loglik`, `aic`, `bic`, `converged`, `iterations` | `report`, `coef`, `stderror`, `vcov`, `confint`, `predict`, `residuals`, `loglikelihood`, `aic`, `bic`, `nobs`, `dof`, `arch_order`, `persistence`, `halflife`, `unconditional_variance`, `forecast` |
| `GARCHModel{T}`, `EGARCHModel{T}`, `GJRGARCHModel{T}` | `y`, `p`, `q`, `mu`, `omega`, `alpha`, (`gamma`), `beta`, `conditional_variance`, `standardized_residuals`, `residuals`, `param_vcov`, `dist`, `shape`, `loglik`, `aic`, `bic`, `converged` | `report`, `StatsAPI` suite (`stderror(; cov_type)`), `arch_order`, `garch_order`, `persistence`, `halflife`, `unconditional_variance`, `news_impact_curve`, `test_sign_bias`, `test_nyblom`, `forecast` |
| `APARCHModel{T}`, `IGARCHModel{T}`, `CGARCHModel{T}` | Power `delta` and `sigma_delta` (`APARCHModel`); unit-sum `alpha`, `beta` (`IGARCHModel`); `rho`, `phi`, `permanent`, `transitory` (`CGARCHModel`); `param_vcov`, `conditional_variance` | `report`, `StatsAPI` suite, `persistence`, `halflife`, `unconditional_variance`, `component_variances` (`CGARCHModel`), `news_impact_curve`, `test_sign_bias`, `test_nyblom`, `forecast` |
| `FIGARCHModel{T}`, `FIEGARCHModel{T}` | `p`, `q`, `mu`, `omega`, `phi`, `beta`, `d`, `lambda` / `psi`, `truncation`, (`n_neg_lambda`, `theta`, `gamma`), `conditional_variance`, `param_vcov` | `report`, `StatsAPI` suite, `arch_order`, `garch_order`, `persistence` (`== d`), `news_impact_curve`, `test_sign_bias`, `test_nyblom`, `forecast` |
| `GARCHMIDASModel{T}` | `y`, `x_lf`, `mu`, `alpha`, `beta`, `m_const`, `theta`, `w`, `weights`, `tau`, `g`, `conditional_variance`, `ret_idx`, `variance_ratio`, `K`, `m`, `n_blocks`, `rv`, `span`, `param_vcov` | `report`, `StatsAPI` suite, `persistence`, `halflife`, `test_sign_bias`, `test_nyblom`, `forecast` |
| `SVModel{T}` | `y`, `h_draws` (``n_{\text{draws}} \times T``), `mu_post`, `phi_post`, `sigma_eta_post`, `volatility_mean`, `volatility_quantiles`, `quantile_levels`, `dist`, `leverage`, `n_samples`, `manifest` | `report`, `coef`, `stderror`, `predict`, `residuals`, `nobs`, `persistence`, `unconditional_variance`, `test_sign_bias`, `forecast`, `reproduce` |
| `VolatilityForecast{T}` / `GARCHMIDASForecast{T}` | `forecast`, `ci_lower`, `ci_upper`, `se`, `horizon`, `conf_level`, `model_type` (`VolatilityForecast`); `forecast`, `long_run`, `short_run`, `horizon` (`GARCHMIDASForecast`) | `report`, `point_forecast`, `plot_result` |
| `SignBiasTestResult{T}` / `NyblomTestResult{T}` | `sign_bias`, `sign_bias_t`, `neg_size_t`, `pos_size_t`, `joint_statistic`, `joint_pvalue`, `dof` (`SignBiasTestResult`); `individual`, `joint`, `k`, `cv_individual`, `cv_joint`, `param_names` (`NyblomTestResult`) | `report`, `pvalue` (`SignBiasTestResult`), `dof` |

## Methods & Formulas

### Two-Stage QMLE & Bollerslev–Wooldridge Sandwich Inference

Frequentist volatility estimators enforce positivity and stationarity in unconstrained optimization coordinates (log transforms for ``\omega, \alpha, \beta, \delta``, logit transforms for ``\rho, d, \phi``, multinomial-logit simplex for IGARCH, ``\tanh`` for APARCH ``\gamma``, and ``\nu = 2 + e^x`` or ``e^x`` for standardized Student-``t`` and GED shapes). Optimization proceeds in two stages—Nelder–Mead global warm-start followed by L-BFGS refinement—and caches the Bollerslev–Wooldridge QML sandwich covariance ``\hat{V}_{\text{QMLE}} = \hat{H}^{-1}(\hat{S}'\hat{S})\hat{H}^{-1}`` in optimization space, where ``\hat{H}`` is the numerical observed-information Hessian of the negative log-likelihood and ``\hat{S}`` is the ``T \times k`` per-observation score matrix (`ForwardDiff` for short-memory models; central finite differences for fractional recursions). `stderror(m; cov_type=:robust)` maps ``\hat{V}_{\text{QMLE}}`` to natural parameter space via the delta method; `cov_type=:hessian` substitutes ``\hat{H}^{-1}``.

### Kim–Shephard–Chib Gibbs Sampler for Stochastic Volatility

`estimate_sv` linearizes the observation equation via ``y_t^* = \ln(y_t^2 + 10^{-5}) = h_t + \ln \varepsilon_t^2`` and approximates the non-Gaussian ``\ln \chi_1^2`` innovation by the 10-component normal mixture of [omori2007](@cite). Each Gibbs sweep draws mixture indicators ``s_{1:T}``, samples the full latent path ``h_{1:T}`` jointly via Forward-Filtering Backward-Sampling (FFBS) [kim_shephard_chib1998](@cite), updates ``\sigma_\eta^2`` from a conjugate Inverse-Gamma posterior, draws ``(\mu, \phi)`` via random-walk Metropolis–Hastings under ``\mathcal{N}(0, 10^2)`` and shifted ``\operatorname{Beta}(20, 1.5)`` priors, and (when enabled) updates leverage ``\rho`` on the ``\operatorname{atanh}`` scale and Student-``t`` scale mixtures ``(\lambda_{1:T}, \nu)``.

### Diagnostics & Error Conditions

- `DataValidationError` / `ArgumentError`: raised on `NaN`/`Inf` inputs, series shorter than 20 observations, invalid lag orders (``q < 1``, ``p < 0``, or ``p < 1`` for IGARCH), unsupported `dist` or `cov_type` tokens, invalid `fix_delta <= 0` or `|fix_gamma| >= 1`, or calling `test_nyblom` on a Bayesian `SVModel` (which has no MLE score matrix).
- Non-convergence warnings: emitted when the optimizer reaches `max_iter` without certifying gradient convergence; inspect `m.converged` and increase `max_iter` if needed. For FIGARCH, negative truncated ``\lambda``-weights emit a warning rather than throwing and record their count in `m.n_neg_lambda`.

## References

- [baillie_bollerslev_mikkelsen1996](@cite)
- [bollerslev1986](@cite)
- [bollerslev_mikkelsen1996](@cite)
- [ding_granger_engle1993](@cite)
- [engle1982](@cite)
- [engle_bollerslev1986](@cite)
- [engle_ghysels_sohn2013](@cite)
- [engle_lee1999](@cite)
- [engle_ng1993](@cite)
- [glosten_jagannathan_runkle1993](@cite)
- [hansen1992_instability](@cite)
- [kim_shephard_chib1998](@cite)
- [nelson1991](@cite)
- [nyblom1989](@cite)
- [omori2007](@cite)
- [taylor1986](@cite)

**See also:** [Multivariate GARCH Models](@ref mgarch), [ARIMA & State-Space Models](@ref arima_statespace), [ARDL, MIDAS & Cointegrating Regression](@ref ardl_midas_cointreg), [Specification & Residual Diagnostics](@ref specification_diagnostics), [Forecast Evaluation & Combination](@ref forecast_evaluation), [Simulation & DGPs](@ref simulation_dgp), [API Reference](@ref api_page).
