# [ARDL, MIDAS & Cointegrating Regression](@id ardl_midas_cointreg)

Single-equation dynamic regressions for long-run equilibrium and mixed-frequency inference span autoregressive distributed-lag models with mixed ``I(0)/I(1)`` regressors, asymmetric partial-sum adjustments, mixed-data sampling regressions, and efficient cointegrating vector estimators. This page covers `estimate_ardl`, `test_bounds`, `long_run`, `ecm_form`, `estimate_nardl`, `test_symmetry`, and `dynamic_multipliers`; mixed-frequency `estimate_midas`, `midas_weights`, `forecast`, and `dgp_midas`; and single-equation cointegrating regressions via `estimate_cointreg` (`method=:fmols`, `:dols`, or `:ccr`). Panel extensions (`estimate_pmg`, `estimate_panel_cointreg`) are covered alongside [Panel Models](@ref panel_models).

```@setup amc
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(2026)

n = 120
x1 = cumsum(randn(rng, n))
x2 = cumsum(randn(rng, n))
y_coint = zeros(n)
y_coint[1] = 1.5 * x1[1] - 0.8 * x2[1]
for t in 2:n
    dx1 = x1[t] - x1[t - 1]
    ec  = y_coint[t - 1] - (1.5 * x1[t - 1] - 0.8 * x2[t - 1])
    y_coint[t] = y_coint[t - 1] - 0.35 * ec + 0.4 * dx1 + 0.3 * randn(rng)
end
X_coint = hcat(x1, x2)

x_asym = cumsum(randn(rng, n))
xp = zeros(n); xn = zeros(n)
for t in 2:n
    dx = x_asym[t] - x_asym[t - 1]
    xp[t] = xp[t - 1] + max(dx, 0.0)
    xn[t] = xn[t - 1] + min(dx, 0.0)
end
y_nardl = zeros(n)
for t in 2:n
    ec = y_nardl[t - 1] - (1.8 * xp[t - 1] + 0.6 * xn[t - 1])
    y_nardl[t] = y_nardl[t - 1] - 0.4 * ec + 0.3 * randn(rng)
end

md_sim = dgp_midas(rng; m=3, K=6, T=80, theta=[-0.4, -0.05],
                   kind=:expalmon, beta=1.5, sigma=0.3)
```

## Syntax

```julia
# ARDL, long-run multipliers, ECM form, and PSS bounds test
m  = estimate_ardl(y, X; p=:auto, q=:auto, max_p=4, max_q=4, ic=:aic,
                   case=3, xnames=nothing, yname="y",
                   collinearity=:omit, dates=nothing)
lr = long_run(m)
ec = ecm_form(m)
bt = test_bounds(m; case=m.case, alpha=0.05, cv_source=:pss)

# Nonlinear (asymmetric) ARDL, symmetry Wald tests, and dynamic multipliers
nm = estimate_nardl(y, X; asymmetric=:all, p=:auto, q=:auto, max_p=4, max_q=4,
                    ic=:aic, case=3, xnames=nothing, yname="y")
st = test_symmetry(nm)
dm = dynamic_multipliers(nm, H; bootstrap=true, n_boot=500,
                         conf_level=DEFAULT_CI_MACRO, seed=nothing,
                         rng=Random.default_rng())

# MIDAS, ADL-MIDAS, U-MIDAS, weights, forecasting, and DGP
mm  = estimate_midas(y_lf, X_hf; m, K, weights=:expalmon, p_ar=0,
                     poly_degree=2, h=1, max_iter=500, dates=nothing)
w   = midas_weights(mm)
w   = midas_weights(theta, K; kind=:expalmon)
fc  = forecast(mm, X_new; y_lags=nothing, conf_level=DEFAULT_CI_MACRO)
sim = dgp_midas(rng; m=3, K=12, T=200, theta=[-0.5], kind=:expalmon, beta=1.0, rho=0.5, sigma=0.5)

# Single-equation cointegrating regressions (FMOLS, DOLS, CCR)
cr = estimate_cointreg(y, X; method=:fmols, trend=:const, kernel=:bartlett,
                       bandwidth=:andrews, leads=:auto, lags=:auto,
                       ic=:aic, dols_se=:lrv)
```

All four estimators (`estimate_ardl`, `estimate_nardl`, `estimate_midas`, `estimate_cointreg`) also accept `TimeSeriesData` inputs and forward variable names and date spans automatically.

## Quick Start

Estimate an IC-selected `ARDL(p; q₁, q₂)` model and run the Pesaran–Shin–Smith bounds test for a long-run level relationship:

```@example amc
m_ardl = estimate_ardl(y_coint, X_coint; p=:auto, q=:auto, max_p=2, max_q=2,
                       ic=:bic, xnames=["x1", "x2"])
bt = test_bounds(m_ardl)
report(bt)
```

Fit an exponential-Almon `MIDAS` regression linking low-frequency target `y` to six high-frequency lags (`m=3` sub-periods per low-frequency observation):

```@example amc
m_midas = estimate_midas(md_sim.y, md_sim.x_hf; m=3, K=6, weights=:expalmon, max_iter=30)
report(m_midas)
```

Estimate the long-run cointegrating vector by Phillips–Hansen Fully-Modified OLS (`method=:fmols`):

```@example amc
m_fmols = estimate_cointreg(y_coint, X_coint; method=:fmols)
report(m_fmols)
```

## Specification & Usage

### ARDL, Bounds Testing & Nonlinear ARDL (NARDL)

An autoregressive distributed-lag model `ARDL(p; q₁, …, q_k)` [pesaran_shin1999](@cite), [pesaran_shin_smith2001](@cite) estimates levels dynamics by OLS and recovers long-run multipliers and the conditional error-correction speed of adjustment without requiring all regressors to share the same integration order (``I(0)`` or ``I(1)``):

```math
y_t = c + \delta t + \sum_{i=1}^{p} \varphi_i y_{t-i} + \sum_{j=1}^{k} \sum_{\ell=0}^{q_j} \beta_{j\ell} x_{j,t-\ell} + u_t, \qquad \theta_j = \frac{\sum_{\ell=0}^{q_j} \beta_{j\ell}}{1 - \sum_{i=1}^{p} \varphi_i}, \qquad \alpha = \sum_{i=1}^{p} \varphi_i - 1
```

where:
- ``c, \delta t`` enter according to Pesaran–Shin–Smith deterministic `case` ``\in \{1, 2, 3, 4, 5\}`` (I: none; II: restricted intercept; III: unrestricted intercept; IV: unrestricted intercept + restricted trend; V: unrestricted intercept + trend)
- ``\theta_j`` are the long-run level multipliers returned with delta-method standard errors by `long_run(m)`
- ``\alpha = \sum \varphi_i - 1 < 0`` is the error-correction speed of adjustment returned by `ecm_form(m)`
- `test_bounds(m)` evaluates the joint Wald ``F``-statistic that all level terms vanish (``\alpha = 0`` and ``\sum_\ell \beta_{j\ell} = 0``, plus the restricted deterministic in Cases II/IV) and the Dickey–Fuller-type ``t``-ratio on ``\alpha``, comparing both to tabulated ``I(0)/I(1)`` bounds (no p-value is defined because the null is non-standard)

Nonlinear ARDL [shin_yu_greenwood_nimmo2014](@cite) splits each regressor selected by `asymmetric` into cumulated positive and negative partial sums ``x_{j,t}^+ = \sum_{s \le t} \max(\Delta x_{j,s}, 0)`` and ``x_{j,t}^- = \sum_{s \le t} \min(\Delta x_{j,s}, 0)`` and fits the enlarged ARDL design. `test_symmetry` tests long-run (``H_0: \theta_j^+ = \theta_j^-``) and short-run (``H_0: \sum \pi_{j\ell}^+ = \sum \pi_{j\ell}^-``) equality via Wald statistics, while `dynamic_multipliers` traces cumulative step responses ``m_{j,h}^+`` and ``m_{j,h}^-`` toward ``(\theta_j^+, \theta_j^-)``:

```@example amc
m_nardl = estimate_nardl(y_nardl, x_asym; p=1, q=1, xnames=["x"])
st = test_symmetry(m_nardl)
dm = dynamic_multipliers(m_nardl, 8; bootstrap=true, n_boot=20, rng=Xoshiro(21))
report(st)
```

```@example amc
ec = ecm_form(m_ardl)
(ardl_alpha = round(ec.alpha; digits=3),
 ardl_lr = round.(ec.longrun.theta; digits=3),
 nardl_k_bounds = test_bounds(m_nardl).k,
 nardl_f_decision = test_bounds(m_nardl).f_decision,
 dm_h0_diff = round(dm.m_diff[1, 1]; digits=3),
 dm_h8_pos = round(dm.m_pos[1, end]; digits=3),
 dm_h8_neg = round(dm.m_neg[1, end]; digits=3))
```

In `NARDLModel`, each asymmetric regressor contributes two columns to the bounds-table dimension `k` (`nardl_k_bounds == 2` for one split regressor); both the ``F``-test and ``t``-test should agree to rule out degenerate cointegration. As the horizon advances, `dm.m_pos` and `dm.m_neg` converge cleanly toward the distinct long-run multipliers ``\hat{\theta}^+`` and ``\hat{\theta}^-``.

### MIDAS, ADL-MIDAS & U-MIDAS

Mixed-Data Sampling regressions [ghysels2007](@cite), [andreou2010](@cite), [foroni2015](@cite) project a low-frequency target ``y_{t+h-1}`` directly onto ``K`` high-frequency lags aggregated through parsimonious normalized weights ``w_k(\theta)`` (or unrestricted lag slopes under `:umidas`), optionally augmented with ``p_{\text{ar}}`` own lags:

```math
y_{t+h-1} = \beta_0 + \beta_1 \sum_{k=1}^{K} w_k(\theta)\, x_{t,k} + \sum_{j=1}^{p_{\text{ar}}} \rho_j y_{t-j} + u_t, \qquad \sum_{k=1}^{K} w_k(\theta) = 1
```

where:
- ``x_{t,k}`` is the ``k``-th high-frequency lag (most-recent-first) aligned to low-frequency date ``t`` with frequency ratio `m`
- ``h \ge 1`` is the direct forecast horizon (`h = 1` nowcasts ``y_t``; ``h > 1`` directly predicts ``y_{t+h-1}``)
- ``w_k(\theta)`` follows `:expalmon` ``\propto \exp(\theta_1 k + \theta_2 k^2)``, `:beta2` ``\propto x_k^{\theta_1 - 1}(1 - x_k)^{\theta_2 - 1}``, `:beta3` (adding a nonnegative floor ``\max(\theta_3, 0)``), `:almon` (normalized polynomial of degree `poly_degree`), or `:umidas` (unrestricted OLS)

`forecast(mm, X_new)` takes the most recent `K` high-frequency observations (most-recent-first) and computes a Gaussian NLS prediction interval combining residual variance and Gauss–Newton parameter uncertainty:

```@example amc
m_beta   = estimate_midas(md_sim.y, md_sim.x_hf; m=3, K=6, weights=:beta2, max_iter=40)
m_beta3  = estimate_midas(md_sim.y, md_sim.x_hf; m=3, K=6, weights=:beta3, max_iter=40)
m_umidas = estimate_midas(md_sim.y, md_sim.x_hf; m=3, K=6, weights=:umidas, p_ar=1)
fc_midas = forecast(m_midas, reverse(md_sim.x_hf[end - 5:end]))
report(fc_midas)
```

```@example amc
(expalmon_w = round.(midas_weights(m_midas); digits=3),
 beta2_aic = round(aic(m_beta); digits=2),
 beta3_aic = round(aic(m_beta3); digits=2),
 umidas_r2 = round(r2(m_umidas); digits=3))
```

Restricted MIDAS schemes save degrees of freedom relative to `:umidas` when `K` is large, while `midas_weights(m_midas)` reveals the declining lag profile across high-frequency sub-periods. Plotting the fitted weight curve:

```julia
plot_result(m_midas; view=:weights)
```

![MIDAS exponential-Almon lag weight curve](assets/plots/midas_weights.svg)
![MIDAS exponential-Almon lag weight curve (dark)](assets/plots/midas_weights_dark.svg)

### Single-Equation Cointegrating Regressions (FMOLS, DOLS & CCR)

Plain OLS on cointegrated ``I(1)`` levels is super-consistent yet suffers from second-order endogeneity and serial-correlation bias that invalidates standard ``t``/Wald inference. `estimate_cointreg` implements Phillips–Hansen FMOLS [phillips_hansen1990](@cite), Park CCR [park1992](@cite), and Saikkonen / Stock–Watson DOLS [saikkonen1991](@cite), [stock_watson1993](@cite) on the levels system ``y_t = D_t'\delta + x_t'\beta + u_t``:

```math
\begin{aligned}
\text{FMOLS}: \quad & y_t^+ = y_t - \hat{\Omega}_{u\Delta x}\hat{\Omega}_{\Delta x \Delta x}^{-1}\Delta x_t, \qquad \hat{\theta}_{\text{FM}} = (Z'Z)^{-1}\!\Bigl(Z'y^+ - \begin{bmatrix}0_d \\ T \hat{\Delta}_{\Delta x u}^+\end{bmatrix}\Bigr) \\
\text{CCR}: \quad & x_t^* = x_t - (\hat{\Sigma}^{-1}\hat{\Lambda}_2)'\xi_t, \qquad y_t^* = y_t - \bigl(\hat{\Sigma}^{-1}\hat{\Lambda}_2\hat{\beta}_{\text{OLS}} + [0;\,\hat{\Omega}_{\Delta x\Delta x}^{-1}\hat{\Omega}_{\Delta x u}]\bigr)'\xi_t \\
\text{DOLS}: \quad & y_t = D_t'\delta + x_t'\beta + \sum_{j=-p_{\text{lag}}}^{p_{\text{lead}}} \Delta x_{t-j}'\gamma_j + v_t
\end{aligned}
```

where:
- ``\xi_t = (u_t, \Delta x_t')'`` is the stacked first-stage residual and differenced regressor vector with contemporaneous covariance ``\hat{\Sigma}``, two-sided HAC long-run covariance ``\hat{\Omega}``, and one-sided long-run covariance ``\hat{\Lambda} = \sum_{j \ge 0} \hat{\Gamma}_j``
- ``\hat{\omega}_{u \cdot \Delta x} = \hat{\Omega}_{uu} - \hat{\Omega}_{u\Delta x}\hat{\Omega}_{\Delta x\Delta x}^{-1}\hat{\Omega}_{\Delta x u}`` is the conditional long-run variance scaling the mixed-normal asymptotic covariance matrix
- ``p_{\text{lag}}`` (`lags`) and ``p_{\text{lead}}`` (`leads`) augment the DOLS regression with leads and lags of ``\Delta x_t`` (selected automatically via AIC/BIC when `:auto`)

Comparing all three single-equation cointegrating estimators side by side:

```@example amc
m_dols = estimate_cointreg(y_coint, X_coint; method=:dols, leads=:auto, lags=:auto, ic=:bic)
m_ccr  = estimate_cointreg(y_coint, X_coint; method=:ccr, kernel=:parzen, bandwidth=:nw94)
(fmols_beta = round.(coef(m_fmols)[2:3]; digits=3),
 dols_beta  = round.(coef(m_dols)[2:3]; digits=3),
 dols_ll    = (leads = m_dols.leads, lags = m_dols.lags),
 ccr_beta   = round.(coef(m_ccr)[2:3]; digits=3),
 omega_uv   = round.([m_fmols.omega_uv, m_dols.omega_uv, m_ccr.omega_uv]; digits=4))
```

All three estimators recover the true cointegrating vector ``(1.5, -0.8)`` closely with comparable conditional long-run variance estimates `omega_uv`; fitted `CointRegModel` objects feed directly into `test_hansen_instability` and `test_park_added` on [Cointegration Tests](@ref cointegration_tests).

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `p` / `q` | `Union{Symbol,Integer,AbstractVector}` | `:auto` | ARDL/NARDL AR lag `p` and regressor lag order(s) `q` (`:auto`, scalar `Int`, or per-regressor vector for `q`) |
| `max_p` / `max_q` | `Int` | `4` | Grid upper bounds for `:auto` ARDL/NARDL lag selection on a common sample |
| `ic` | `Symbol` | `:aic` | Lag/lead selection criterion (`:aic` or `:bic`) in `estimate_ardl`, `estimate_nardl`, and DOLS |
| `case` | `Int` | `3` | PSS (2001) deterministic case ``\in 1:5`` controlling deterministics and bounds tables |
| `collinearity` | `Symbol` | `:omit` | Collinear design-column handling in `estimate_ardl`: `:omit` or `:error` |
| `asymmetric` | `Union{Symbol,AbstractVector{<:Integer}}` | `:all` | Columns split into ``(x^+, x^-)`` partial sums in `estimate_nardl` |
| `alpha` | `Real` | `0.05` | Bounds-test decision significance level in `test_bounds` (`0.10`, `0.05`, `0.025`, `0.01`) |
| `cv_source` | `Symbol` | `:pss` | Critical-value table source in `test_bounds` (`:pss` asymptotic tables) |
| `bootstrap` | `Bool` | `true` | Compute recursive-design residual bootstrap bands in `dynamic_multipliers` |
| `n_boot` | `Int` | `500` | Bootstrap replications in `dynamic_multipliers` |
| `conf_level` | `Real` | `DEFAULT_CI_MACRO` | Coverage probability (`0.68`) for `dynamic_multipliers`, `forecast(::MIDASModel)`, and `confint` |
| `m` / `K` | `Int` | required | High-to-low frequency ratio `m` and high-frequency lag count `K` in `estimate_midas` |
| `weights` | `Symbol` | `:expalmon` | MIDAS lag scheme: `:expalmon`, `:beta2`, `:beta3`, `:almon`, or `:umidas` |
| `p_ar` | `Int` | `0` | Own autoregressive lags in ADL-MIDAS |
| `poly_degree` | `Int` | `2` | Polynomial degree when `weights=:almon` |
| `h` | `Int` | `1` | Direct forecast horizon in `estimate_midas` (`1` = nowcast) |
| `max_iter` | `Int` | `500` | L-BFGS iteration cap per starting point in `estimate_midas` |
| `y_lags` | `Union{Nothing,AbstractVector}` | `nothing` | Optional most-recent-first AR target lags for `forecast(::MIDASModel)` |
| `method` | `Symbol` | `:fmols` | Cointegrating regression estimator in `estimate_cointreg`: `:fmols`, `:dols`, or `:ccr` |
| `trend` | `Symbol` | `:const` | Deterministics in `estimate_cointreg`: `:none`, `:const`, or `:linear` |
| `kernel` | `Symbol` | `:bartlett` | HAC kernel for long-run covariance (`:bartlett`, `:parzen`, `:qs`, `:tukey_hanning`) |
| `bandwidth` | `Union{Symbol,Real}` | `:andrews` | HAC bandwidth selector (`:andrews`, `:nw94`, or fixed numeric truncation lag) |
| `leads` / `lags` | `Union{Symbol,Int}` | `:auto` | DOLS lead and lag counts of ``\Delta x_t`` (`:auto` selects independently via `ic`) |
| `dols_se` | `Symbol` | `:lrv` | DOLS covariance estimator: `:lrv` (long-run variance scaled OLS) or `:robust` (Newey–West) |

## Stored Results

| Type | Key Fields | Accessors & Reporting |
|---|---|---|
| `ARDLModel{T}` | `y`, `X`, `coef`, `vcov`, `residuals`, `fitted`, `p`, `q`, `case`, `trend`, `ssr`, `sigma2`, `loglik`, `aic`, `bic`, `n`, `K`, `ar_idx`, `x_idx`, `det_idx`, `longrun`, `omitted` | `report`, `coef`, `vcov`, `stderror`, `confint`, `residuals`, `predict`, `nobs`, `dof`, `dof_residual`, `loglikelihood`, `aic`, `bic`, `long_run`, `ecm_form`, `test_bounds`, `plot_result` |
| `ARDLLongRun{T}` | `theta`, `se`, `denom`, `varnames` | `show`, `confint`, `plot_result` |
| `ARDLBoundsTest{T}` | `fstat`, `tstat`, `k`, `case`, `cv_source`, `levels`, `f_lower`, `f_upper`, `t_lower`, `t_upper`, `level`, `f_decision`, `t_decision`, `n` | `report`, `plot_result` |
| `NARDLModel{T}` | `ardl`, `bounds`, `y`, `X`, `Xsplit`, `asym`, `meta`, `k_orig`, `k`, `xnames`, `enames`, `yname` | `report`, `StatsAPI` passthroughs, `long_run`, `test_bounds`, `test_symmetry`, `dynamic_multipliers`, `plot_result` |
| `NARDLSymmetryTest{T}` | `reg_index`, `reg_names`, `lr_stat`, `lr_p_chi2`, `lr_p_f`, `sr_stat`, `sr_p_chi2`, `sr_p_f`, `theta_pos`, `theta_neg`, `df`, `dof_resid` | `report`, `plot_result` |
| `NARDLMultipliers{T}` | `horizons`, `reg_index`, `reg_names`, `m_pos`, `m_neg`, `m_diff`, `m_pos_lo/hi`, `m_neg_lo/hi`, `m_diff_lo/hi`, `theta_pos`, `theta_neg`, `nreps`, `level`, `manifest` | `report`, `plot_result`, `reproduce` |
| `MIDASModel{T}` | `y`, `Xlags`, `Wlin`, `theta`, `beta`, `vcov_mat`, `weights_kind`, `m`, `K`, `p_ar`, `poly_degree`, `h`, `w`, `fitted`, `residuals`, `ssr`, `sigma2`, `r2`, `adj_r2`, `loglik`, `aic`, `bic`, `converged` | `report`, `coef`, `vcov`, `stderror`, `confint`, `fitted`, `predict`, `residuals`, `r2`, `nobs`, `dof`, `aic`, `bic`, `midas_weights`, `forecast`, `plot_result` |
| `MIDASForecast{T}` | `forecast`, `ci_lower`, `ci_upper`, `se`, `horizon`, `conf_level` | `report`, `point_forecast`, `plot_result` |
| `CointRegModel{T}` | `y`, `X`, `method`, `trend`, `kernel`, `bandwidth`, `coef`, `vcov`, `residuals`, `fitted`, `varnames`, `nobs`, `leads`, `lags`, `Omega`, `Lambda`, `Sigma`, `omega_uv`, `d`, `k` | `report`, `coef`, `vcov`, `stderror`, `confint`, `coefnames`, `fitted`, `predict`, `residuals`, `nobs`, `dof`, `dof_residual`, `plot_result` |

## Methods & Formulas

### Common-Sample Lag Selection, Bounds Tables & Profiled NLS

`estimate_ardl` evaluates every ``(p, q_1, \dots, q_k)`` candidate over the common effective sample starting at ``\max(\text{max\_p}, \text{max\_q}) + 1`` so AIC/BIC values are strictly comparable, then refits the winning order on its own full sample ``\max(p, \max_j q_j) + 1 \dots N``. `test_bounds` embeds the exact Pesaran–Shin–Smith (2001) Tables CI(i)–CI(v) and CII(i)/CII(iii)/CII(v) for ``k \in 1:10``; Cases II and IV leave `t_decision == :undefined`. For restricted MIDAS, `estimate_midas` profiles out the linear block ``(\beta_0, \beta_1, \rho)`` by OLS at each ``\theta``, minimizes the concentrated SSR from a multi-start grid via L-BFGS with analytic weight Jacobians (`ForwardDiff` fallback for `:almon`), and computes Gauss–Newton covariance ``\hat{\sigma}^2 (J'J)^{-1}`` over `[β; θ]`; `:umidas` runs closed-form OLS.

### Stacked HAC Long-Run Covariance & Diagnostics

`estimate_cointreg` aligns the first-stage OLS residuals and ``\Delta x_t`` over ``t = 2 \dots T`` and computes two-sided ``\hat{\Omega}`` (`lrcov`), one-sided ``\hat{\Lambda}`` (`lrcov_oneside`), and contemporaneous ``\hat{\Sigma}`` using Andrews (1991) AR(1) plug-in or Newey–West (1994) automatic bandwidth selection [andrews1991](@cite), [newey_west1994](@cite). For DOLS, `:auto` searches `(lags, leads)` independently over ``0:\lfloor 4(T/100)^{1/4}\rfloor``.

- `SingularSystemError`: raised by `estimate_ardl` when all design columns are collinear (or under `collinearity=:error`).
- `ConvergenceError`: raised by `estimate_midas` if every NLS starting value fails to yield a finite SSR.
- `ArgumentError` / `DimensionMismatch`: raised on invalid `case`, `ic`, `method`, `trend`, `weights`, `alpha`, `cv_source=:narayan`, empty `asymmetric`, insufficient high-frequency observations before a target period, or mismatched sample lengths.

## References

- [andreou2010](@cite)
- [andrews1991](@cite)
- [foroni2015](@cite)
- [ghysels2007](@cite)
- [newey_west1994](@cite)
- [park1992](@cite)
- [pesaran_shin1999](@cite)
- [pesaran_shin_smith2001](@cite)
- [phillips_hansen1990](@cite)
- [saikkonen1991](@cite)
- [shin_yu_greenwood_nimmo2014](@cite)
- [stock_watson1993](@cite)

**See also:** [Cointegration Tests](@ref cointegration_tests), [VECM & Panel VAR](@ref vecm_pvar), [Panel Models](@ref panel_models), [Univariate Volatility & Stochastic Volatility](@ref volatility), [Nowcasting & News Decomposition](@ref nowcasting), [Forecast Evaluation & Combination](@ref forecast_evaluation), [API Reference](@ref api_page).
