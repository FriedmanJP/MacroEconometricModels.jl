# [Threshold, Smooth-Transition & Markov-Switching TS](@id nonlinear_ts)

Regime-switching time series models allow intercepts, slopes, autoregressive persistence, or shock variances to vary across observable thresholds, smooth transition indices, or unobserved Markov states. This page covers two-regime threshold regression and self-exciting threshold autoregression (`estimate_threshold`, `estimate_setar`), Hansen's fixed-regressor bootstrap linearity test (`test_hansen_linearity`), smooth-transition autoregression (`estimate_star`, `test_star_linearity`), and Markov-switching regression and mean-switching autoregression (`estimate_ms`, `estimate_ms_ar`), along with multi-step regime-dependent forecasting (`forecast`).

```@setup nlts
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(2026)

y_setar = dgp_regime_switching(rng; kind=:setar, phi_lo=0.75, phi_hi=-0.35,
                               c=0.0, d=1, sigma=0.4, T=120, burn=40).y
y_star  = dgp_regime_switching(rng; kind=:lstar, phi_lo=0.75, phi_hi=0.15,
                               c_lo=0.7, c_hi=-0.7, gamma=5.0, c=0.0,
                               d=1, sigma=0.3, T=120, burn=40).y

gnp   = load_example(:gnp_hamilton)
y_gnp = vec(gnp.data)

n_tar = 100
q_tar = randn(rng, n_tar)
x_tar = randn(rng, n_tar)
X_tar = hcat(ones(n_tar), x_tar)
y_tar = [q_tar[t] <= 0.0 ? 0.5 + 0.8 * x_tar[t] : -0.4 - 0.6 * x_tar[t] for t in 1:n_tar] .+
        0.35 .* randn(rng, n_tar)
```

## Syntax

```julia
# Two-regime threshold regression (TAR) and SETAR
m = estimate_threshold(y, X, q; trim=0.15, linearity=true, n_boot=1000,
                       conf_level=DEFAULT_CI_MACRO, het=false,
                       rng=Random.default_rng(), seed=nothing,
                       xnames=nothing, qname="q")
m = estimate_setar(y, p; d=1, trim=0.15, linearity=true, n_boot=1000,
                   conf_level=DEFAULT_CI_MACRO, het=false,
                   seed=nothing, rng=Random.default_rng())
t = test_hansen_linearity(y, X, q; trim=0.15, n_boot=1000,
                          seed=nothing, rng=Random.default_rng())

# Smooth-transition autoregression (STAR: :lstr1, :lstr2, :estr, :auto)
m = estimate_star(y, p; s=nothing, d=1, type=:auto,
                  n_gamma=15, n_c=15, max_iter=1000)
t = test_star_linearity(y, p; s=nothing, d=1)

# Markov-switching regression and Hamilton mean-switching AR(p)
m = estimate_ms(y, X; k_regimes=2, switching_variance=true,
                max_iter=1000, tol=nothing, xnames=nothing)
m = estimate_ms(y; k_regimes=2, switching_variance=true, max_iter=1000, tol=nothing)
m = estimate_ms_ar(y, p; k_regimes=2, switching_variance=true,
                   max_iter=1000, tol=nothing, yname="y")

# In-sample means, multi-step forecasts, and synthetic DGPs
yhat_sm = fitted(m::MSModel)
yhat_fl = predict(m::MSModel; probs=:filtered)
fc      = forecast(m::ThresholdModel, h; n_sim=1000, conf_level=DEFAULT_CI_MACRO, seed=nothing, rng=Random.default_rng())
fc      = forecast(m::STARModel, h; n_sim=1000, conf_level=DEFAULT_CI_MACRO, seed=nothing, rng=Random.default_rng())
fc      = forecast(m::MSModel, h; n_sim=1000, conf_level=DEFAULT_CI_MACRO, seed=nothing, rng=Random.default_rng())
fc      = forecast(m::MSModel, X_new; n_sim=1000, conf_level=DEFAULT_CI_MACRO, seed=nothing, rng=Random.default_rng())
sim     = dgp_regime_switching(rng; kind=:ms, T=600, burn=100)
```

All five `estimate_*` entry points also accept `TimeSeriesData` containers directly and preserve date labels when present.

## Quick Start

Estimate a two-regime `SETAR(2; 1, 1)` with Hansen's threshold confidence interval and bootstrap linearity test:

```@example nlts
m_setar = estimate_setar(y_setar, 1; d=1, n_boot=20, rng=Xoshiro(11))
report(m_setar)
```

Estimate a logistic smooth-transition autoregression (`type=:lstr1`) and inspect its scaled slope, location, and LM3 test:

```@example nlts
m_lstr = estimate_star(y_star, 1; d=1, type=:lstr1, n_gamma=6, n_c=6, max_iter=80)
(type = m_lstr.trans_type, gamma = round(m_lstr.gamma; digits=3),
 c = round.(m_lstr.c; digits=3), lm3_f = round(m_lstr.lm3_fstat; digits=2),
 lm3_fp = round(m_lstr.lm3_fpvalue; digits=4))
```

Replicate the Hamilton (1989) two-regime mean-switching `MS-AR(2)` on quarterly US real GNP growth (`load_example(:gnp_hamilton)`, 1951Q2–1984Q4) with homoskedastic variance (`switching_variance=false`):

```@example nlts
m_gnp = estimate_ms_ar(y_gnp, 2; switching_variance=false, max_iter=15, yname="GNP")
(mu = round.(m_gnp.mu; digits=3), diag_P = round.([m_gnp.P[1, 1], m_gnp.P[2, 2]]; digits=3),
 durations = round.(m_gnp.expected_durations; digits=2), converged = m_gnp.converged)
```

## Specification & Usage

### Threshold Regression (TAR) & SETAR

Two-regime threshold least squares [tong1990](@cite), [hansen2000](@cite) partitions observations sharply at an unknown threshold ``\gamma`` of an observable trigger variable ``q_t``:

```math
y_t = X_t'\beta_1\,\mathbf{1}\{q_t \le \gamma\} + X_t'\beta_2\,\mathbf{1}\{q_t > \gamma\} + u_t
```

where:
- ``y_t`` is the scalar dependent variable and ``X_t \in \mathbb{R}^k`` is the regressor vector (including an intercept column)
- ``q_t`` is the observable threshold variable (`q_t = y_{t-d}` in `estimate_setar`, with delay `d` fixed or chosen over a range / `:auto`)
- ``\gamma`` is the threshold parameter estimated by minimizing the concentrated sum of squared residuals ``S(\gamma) = \text{SSR}_1(\gamma) + \text{SSR}_2(\gamma)`` over trimmed order statistics of ``q``
- ``\beta_1, \beta_2`` are the lower-regime (``q_t \le \gamma``) and upper-regime (``q_t > \gamma``) coefficient vectors estimated by per-regime OLS

Because ``\gamma`` is unidentified under the linear null ``H_0: \beta_1 = \beta_2`` (the Davies problem), `test_hansen_linearity` computes heteroskedasticity-robust sup-LM and sup-Wald statistics with fixed-regressor bootstrap p-values [hansen1996](@cite). Setting `het=true` scales the Hansen (2000) likelihood-ratio confidence interval for ``\gamma`` by a Gaussian-kernel heteroskedasticity ratio at ``\hat{\gamma}``. Multi-step `forecast` for SETAR models resamples residuals within the realized regime along each simulated path:

```@example nlts
m_tar    = estimate_threshold(y_tar, X_tar, q_tar; het=true, n_boot=20,
                              xnames=["const", "x"], qname="q", rng=Xoshiro(12))
fc_setar = forecast(m_setar, 5; n_sim=100, rng=Xoshiro(13))
report(fc_setar)
```

```@example nlts
(gamma_hat = round(m_tar.gamma; digits=3),
 gamma_ci = round.(m_tar.gamma_ci; digits=3),
 beta1 = round.(m_tar.beta1; digits=3), beta2 = round.(m_tar.beta2; digits=3),
 sup_lm_p = round(m_tar.linearity.pvalue_lm; digits=3))
```

In the threshold regression, `estimate_threshold` separates the positive slope in Regime 1 (``q \le \hat{\gamma}``) from the negative slope in Regime 2 (``q > \hat{\gamma}``), brackets the true threshold ``\gamma = 0`` inside `gamma_ci`, and rejects linearity via `m_tar.linearity`. Visualizing regimes:

```julia
plot_result(m_setar; view=:regimes)
```

![SETAR two-regime classification and threshold split](assets/plots/nonlinear_regimes.svg)
![SETAR two-regime classification and threshold split (dark)](assets/plots/nonlinear_regimes_dark.svg)

### Smooth-Transition Autoregression (STAR)

Smooth-transition autoregressions [terasvirta1994](@cite) replace the indicator split with a continuous weight ``G(s_t; \gamma, c) \in [0, 1]`` blending two linear AR(``p``) regimes:

```math
y_t = \phi_1' z_t \bigl(1 - G(s_t; \gamma, c)\bigr) + \phi_2' z_t \, G(s_t; \gamma, c) + u_t, \qquad z_t = [1, y_{t-1}, \dots, y_{t-p}]'
```

where:
- ``s_t`` is the transition variable (`y_{t-d}` when `s=nothing`, or an external vector aligned with `y`)
- ``G(s_t; \gamma, c)`` is `:lstr1` ``\bigl(1 + \exp(-(\gamma/\hat{\sigma}_s)(s_t - c))\bigr)^{-1}``, `:lstr2` ``\bigl(1 + \exp(-(\gamma/\hat{\sigma}_s^2)(s_t - c_1)(s_t - c_2))\bigr)^{-1}``, or `:estr` ``1 - \exp\bigl(-(\gamma/\hat{\sigma}_s^2)(s_t - c)^2\bigr)``
- ``\gamma > 0`` is the dimensionless transition speed scaled by ``1 / \hat{\sigma}_s`` (or ``1 / \hat{\sigma}_s^2`` for quadratic transitions) so optimization does not stall on flat regions of ``G``
- ``c`` is the location threshold (scalar for `:lstr1` and `:estr`; ordered pair ``c_1 < c_2`` for `:lstr2`)

`test_star_linearity` implements the third-order Taylor auxiliary-regression LM3 test of [luukkonen1988](@cite) in both ``\chi^2(3p)`` and finite-sample ``F(3p, n - 4p - 1)`` forms. Under `type=:auto`, `estimate_star` runs Teräsvirta's sequential F-test hierarchy (`H₀₄`, `H₀₃`, `H₀₂`) to select between symmetric `:estr` and asymmetric `:lstr1` and stores the three p-values in `m.sel_pvalues`:

```@example nlts
lm3 = test_star_linearity(y_star, 1; d=1)
m_auto = estimate_star(y_star, 1; d=1, type=:auto, n_gamma=6, n_c=6, max_iter=80)
m_estr = estimate_star(y_star, 1; d=1, type=:estr, n_gamma=6, n_c=6, max_iter=80)
fc_star = forecast(m_auto, 5; n_sim=100, rng=Xoshiro(14))
report(lm3)
```

```@example nlts
(selected = m_auto.trans_type, sel_pvals = round.(m_auto.sel_pvalues; digits=4),
 lstr_aic = round(aic(m_lstr); digits=2), estr_aic = round(aic(m_estr); digits=2),
 fc_h1 = round(fc_star.forecast[1]; digits=3), fc_h5 = round(fc_star.forecast[5]; digits=3))
```

The LM3 test detects nonlinearity strongly, while `m_auto` automatically selects `:lstr1` and achieves a lower AIC than the symmetric `:estr` alternative on the asymmetric logistic DGP. Plotting the fitted transition curve ``G(s_t; \hat{\gamma}, \hat{c})``:

```julia
plot_result(m_lstr; view=:transition)
```

![STAR fitted smooth transition weight function](assets/plots/nonlinear_star_transition.svg)
![STAR fitted smooth transition weight function (dark)](assets/plots/nonlinear_star_transition_dark.svg)

### Markov-Switching Regression & Mean-Switching AR

When regimes are governed by an unobserved ``K``-state first-order Markov chain ``s_t \in \{1, \dots, K\}`` with row-stochastic transition matrix ``P`` (``P_{ij} = \Pr(s_t = j \mid s_{t-1} = i)``), the package provides two distinct specifications [hamilton1989](@cite), [kim1994](@cite), [hamilton1994](@cite):

```math
\begin{aligned}
\text{MS Regression}: \quad & y_t = x_t'\beta_{s_t} + \varepsilon_t, \qquad \varepsilon_t \sim \mathcal{N}(0, \sigma_{s_t}^2) \\
\text{MS-AR}(p): \quad & (y_t - \mu_{s_t}) = \sum_{j=1}^{p} \phi_j (y_{t-j} - \mu_{s_{t-j}}) + \varepsilon_t, \qquad \varepsilon_t \sim \mathcal{N}(0, \sigma_{s_t}^2)
\end{aligned}
```

where:
- ``s_t`` follows a stationary Markov chain with ergodic distribution ``\pi' P = \pi'`` and expected regime durations ``D_k = (1 - P_{kk})^{-1}``
- ``\beta_{s_t}`` switches all regression slopes across regimes in `estimate_ms`, whereas `estimate_ms_ar` switches the level ``\mu_{s_t}`` around common autoregressive roots ``\phi_1, \dots, \phi_p``
- ``\sigma_{s_t}^2`` switches across regimes by default (`switching_variance=true`) or is pooled (`switching_variance=false`)

Regimes are sorted deterministically by increasing conditional mean (Regime 1 is the recession / low-growth state; Regime ``K`` is the expansion / high-growth state), preventing label switching across runs. `fitted(m)` returns the smoothed-probability weighted mean (satisfying `y - fitted(m) == residuals(m)`), while `predict(m; probs=:filtered)` returns the real-time filtered-probability analogue. `forecast(m, h)` computes the exact analytic mean path and propagates regime probabilities ``\xi_{T+h \mid T} = (P')^h \xi_{T \mid T}``:

```@example nlts
report(m_gnp)
```

```@example nlts
m_msreg = estimate_ms(y_gnp; k_regimes=2, switching_variance=true, max_iter=12)
fc_gnp  = forecast(m_gnp, 4; n_sim=40, rng=Xoshiro(15))
(max_sm_vs_fl = round(maximum(abs, fitted(m_gnp) .- predict(m_gnp; probs=:filtered)); digits=3),
 reg_sigma2 = round.(m_msreg.sigma2; digits=3),
 fc_mean = round.(fc_gnp.forecast; digits=3),
 fc_p_recess = round.(fc_gnp.regime_prob[:, 1]; digits=3))
```

On the Hamilton (1989) US GNP sample, Regime 1 captures negative recessionary growth (``\hat{\mu}_1 < 0``) with shorter expected duration, while Regime 2 captures persistent expansionary growth (``\hat{\mu}_2 > 0``); `fc_gnp.regime_prob` converges monotonically toward `m_gnp.ergodic` as the horizon lengthens. Plotting filtered and smoothed recession probabilities:

```julia
plot_result(m_gnp; view=:probabilities)
```

![Markov-switching AR(4) filtered and smoothed regime probabilities on Hamilton GNP](assets/plots/nonlinear_ms_probabilities.svg)
![Markov-switching AR(4) filtered and smoothed regime probabilities on Hamilton GNP (dark)](assets/plots/nonlinear_ms_probabilities_dark.svg)

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `trim` | `Real` | `0.15` | Tail trimming fraction (``0 < \text{trim} < 0.5``) excluding extreme `q` values from threshold grid |
| `linearity` | `Bool` | `true` | Run `test_hansen_linearity` automatically inside `estimate_threshold` / `estimate_setar` |
| `n_boot` | `Int` | `1000` | Fixed-regressor bootstrap replications for `test_hansen_linearity` |
| `conf_level` | `Real` | `DEFAULT_CI_MACRO` | Coverage level (`0.68`) for Hansen (2000) threshold CI and forecast bands |
| `het` | `Bool` | `false` | Apply Gaussian-kernel heteroskedasticity scaling ``\hat{\eta}^2`` to the Hansen (2000) threshold CI |
| `d` | `Union{Int,AbstractRange,Symbol}` | `1` | Self-exciting delay (`Int`, range, or `:auto` for `1:p` in `estimate_setar`; `Int` in `estimate_star`) |
| `s` | `Union{Nothing,AbstractVector}` | `nothing` | External transition variable aligned with `y` for `estimate_star` / `test_star_linearity` |
| `type` | `Symbol` | `:auto` | STAR transition family: `:auto` (Teräsvirta selection), `:lstr1`, `:lstr2`, or `:estr` |
| `n_gamma` | `Int` | `15` | Log-spaced ``\gamma \in [0.5, 50]`` starting-grid points for `estimate_star` |
| `n_c` | `Int` | `15` | Sample-quantile location starting-grid points for `estimate_star` |
| `k_regimes` | `Int` | `2` | Number of latent Markov regimes ``K \ge 2`` in `estimate_ms` / `estimate_ms_ar` |
| `switching_variance` | `Bool` | `true` | Allow regime-specific error variance ``\sigma_k^2`` (`false` recovers homoskedastic Hamilton 1989) |
| `max_iter` | `Int` | `1000` | Iteration cap for STAR L-BFGS, MS EM loop, or MS-AR L-BFGS |
| `tol` | `Union{Nothing,Real}` | `nothing` | Relative convergence tolerance (`default_abstol(T)` in `estimate_ms`; `1e-7` in `estimate_ms_ar`) |
| `probs` | `Symbol` | `:smoothed` | Regime-probability weighting in `predict(::MSModel)`: `:smoothed` or `:filtered` |
| `n_sim` | `Int` | `1000` | Simulated bootstrap or mixture paths for `forecast` bands on SETAR, STAR, and MS models |
| `xnames` / `qname` / `yname` | `Vector{String}` / `String` | `nothing` / `"q"` / `"y"` | Display labels for regressors, threshold variable, and dependent variable |
| `seed` / `rng` | `Union{Integer,Nothing}` / `AbstractRNG` | `nothing` / `Random.default_rng()` | Reproducible RNG controls for bootstrap tests and simulation forecasts |

## Stored Results

| Type | Key Fields | Accessors & Reporting |
|---|---|---|
| `ThresholdModel{T}` | `y`, `X`, `q`, `gamma`, `gamma_ci`, `gamma_ci_level`, `beta1`, `beta2`, `se1`, `se2`, `regime`, `ssr1`, `ssr2`, `ssr`, `sigma2`, `residuals`, `n`, `k`, `n1`, `n2`, `p`, `d`, `is_setar`, `aic`, `bic`, `linearity`, `manifest` | `report`, `coef`, `residuals`, `confint`, `nobs`, `dof`, `aic`, `bic`, `forecast` (SETAR only), `plot_result`, `reproduce` |
| `HansenLinearityTest{T}` | `sup_lm`, `sup_wald`, `pvalue_lm`, `pvalue_wald`, `gamma_sup`, `reps`, `trim`, `n_grid`, `manifest` | `report`, `pvalue` (`== pvalue_lm`) |
| `STARModel{T}` | `y`, `z`, `s`, `phi1`, `phi2`, `se_phi1`, `se_phi2`, `gamma`, `c`, `se_gamma`, `se_c`, `G`, `trans_type`, `residuals`, `ssr`, `sigma2`, `sigma_s`, `aic`, `bic`, `lm3_stat`, `lm3_pvalue`, `lm3_fstat`, `lm3_fpvalue`, `sel_pvalues`, `converged`, `manifest` | `report`, `coef`, `residuals`, `confint`, `nobs`, `dof`, `aic`, `bic`, `forecast` (self-exciting), `plot_result` |
| `STARLinearityTest{T}` | `stat`, `pvalue`, `fstat`, `fpvalue`, `df` | `report`, `pvalue`, `dof` |
| `MSModel{T}` | `model_type` (`:regression`/`:ms_ar`), `k_regimes`, `p`, `mu`, `coefs`, `se_coefs`, `ar`, `se_ar`, `sigma2`, `se_sigma2`, `P`, `ergodic`, `expected_durations`, `filtered_prob`, `smoothed_prob`, `fitted`, `fitted_filtered`, `residuals`, `loglik`, `aic`, `bic`, `switching_var`, `converged`, `iterations` | `report`, `coef`, `fitted`, `predict(; probs)`, `residuals`, `confint`, `loglikelihood`, `aic`, `bic`, `nobs`, `dof`, `forecast`, `plot_result` |
| `ThresholdForecast{T}`, `STARForecast{T}`, `MSForecast{T}` | `forecast`, `ci_lower`, `ci_upper`, `se`, `horizon`, `conf_level`, `reps`, (`regime_prob` on `MSForecast`), `manifest` | `report`, `point_forecast`, `plot_result` |

## Methods & Formulas

### Threshold Grid Search, LR-Inversion CI & STAR Profiled NLS

`estimate_threshold` evaluates the exact concentrated SSR at every unique order statistic of ``q`` between its `trim` and `1 - trim` quantiles leaving at least ``k + 1`` observations per regime. The Hansen (2000) confidence set inverts ``\text{LR}(\gamma) = n(S(\gamma) - S(\hat{\gamma})) / (S(\hat{\gamma}) \hat{\eta}^2) \le c(\alpha)`` with exact quantile ``c(\alpha) = -2\ln(1 - \sqrt{\alpha})`` [hansen2000](@cite). `estimate_star` concentrates ``(\phi_1, \phi_2)`` by OLS over a 2-D ``(\gamma, c)`` starting grid (ordered pairs ``c_1 < c_2`` for `:lstr2`), refines ``[\phi_1; \phi_2; \ln \gamma; c]`` via `ForwardDiff` L-BFGS, guards against flat-ridge regressions by retaining the better objective, and computes Gauss–Newton delta-method standard errors from ``\hat{\sigma}^2 (J'J)^{-1}``.

### Hamilton Expanded-State Filter, Kim Smoother & Exact MS Forecasts

`estimate_ms` initializes from quantile bins of ``y``, runs Baum–Welch EM using the scaled Hamilton forward filter and Kim (1994) backward smoother, and polishes the exact log-likelihood via `ForwardDiff` L-BFGS over unconstrained ``[\operatorname{vec}(B); \ln \sigma^2; \text{row logits of } P]``. For `estimate_ms_ar`, the conditional density depends on the regime path ``(s_t, \dots, s_{t-p})``, so the filter runs on the ``M = K^{p+1}`` expanded state space and marginalizes back to ``s_t``; standard errors apply the delta method ``\sqrt{\operatorname{diag}(J H^{-1} J')}`` to the `ForwardDiff` Hessian. `forecast(::MSModel, h)` evaluates the exact conditional mean recursively using ``z_t = y_t - \mu_{s_t}`` and simulates mixture paths solely for uncertainty bands.

### Error Conditions & Diagnostics

- `ArgumentError` / `DimensionMismatch`: raised when `trim` is outside `(0, 0.5)`, `p < 1`, `d < 1`, `k_regimes < 2`, a sample is too short for the requested lag/regime count, transition variable `s` has zero variance, or `forecast` is invoked with mismatched signature (e.g., `forecast(::ThresholdModel, h)` on a non-SETAR model, `forecast(::STARModel, h)` on an external-`s` STAR model, or `forecast(::MSModel, h)` on a `:regression` model instead of `forecast(m, X_new)`).
- Non-convergence warnings: emitted if STAR or MS optimization hits `max_iter` without certifying convergence; increase `max_iter` or refine the starting grid (`n_gamma`, `n_c`).

## References

- [hamilton1989](@cite)
- [hamilton1994](@cite)
- [hansen1996](@cite)
- [hansen2000](@cite)
- [kim1994](@cite)
- [luukkonen1988](@cite)
- [terasvirta1994](@cite)
- [tong1990](@cite)

**See also:** [ARIMA & State-Space Models](@ref arima_statespace), [Univariate Volatility & Stochastic Volatility](@ref volatility), [Structural Break Tests](@ref structural_breaks), [Local Projections](@ref local_projections), [Simulation & DGPs](@ref simulation_dgp), [API Reference](@ref api_page).
