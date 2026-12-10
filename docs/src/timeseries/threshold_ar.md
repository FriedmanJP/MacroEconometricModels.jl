# [Threshold Autoregression](@id threshold_ar)

Two-regime threshold regression (`estimate_threshold`) and self-exciting threshold autoregression (`estimate_setar`) partition time series dynamics sharply across an unknown cut-point of an observable trigger variable. This page covers conditional least squares threshold estimation, Hansen's likelihood-ratio threshold confidence interval, fixed-regressor bootstrap linearity testing (`test_hansen_linearity`), and regime-dependent bootstrap forecasting (`forecast`).

```@setup targrp
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(2026)

# Calibrated two-regime SETAR(2; 1, 1) capturing asymmetric business-cycle dynamics
y_setar = dgp_regime_switching(rng; kind=:setar, phi_lo=0.75, phi_hi=-0.35,
                               c=0.0, d=1, sigma=0.4, T=180, burn=60).y

# Two-regime threshold regression with exogenous trigger variable
n_tar = 160
q_tar = randn(rng, n_tar)
x_tar = randn(rng, n_tar)
X_tar = hcat(ones(n_tar), x_tar)
y_tar = [q_tar[t] <= 0.0 ? 0.5 + 0.8 * x_tar[t] : -0.4 - 0.6 * x_tar[t] for t in 1:n_tar] .+
        0.35 .* randn(rng, n_tar)
```

## Syntax

```julia
# General two-regime threshold regression
m = estimate_threshold(y, X, q; trim=0.15, linearity=true, n_boot=1000,
                       conf_level=DEFAULT_CI_MACRO, het=false,
                       rng=Random.default_rng(), seed=nothing,
                       xnames=nothing, qname="q")

# Self-exciting threshold autoregression SETAR(2; p, p)
m = estimate_setar(y, p; d=1, trim=0.15, linearity=true, n_boot=1000,
                   conf_level=DEFAULT_CI_MACRO, het=false,
                   seed=nothing, rng=Random.default_rng())

# Standalone Hansen (1996) fixed-regressor bootstrap linearity test
t = test_hansen_linearity(y, X, q; trim=0.15, n_boot=1000,
                          seed=nothing, rng=Random.default_rng())

# Multi-step bootstrap forecast for SETAR models
fc = forecast(m, h; n_sim=1000, conf_level=DEFAULT_CI_MACRO,
              seed=nothing, rng=Random.default_rng())
```

Both `estimate_threshold` and `estimate_setar` accept `TimeSeriesData` containers directly and carry date labels onto the returned `ThresholdModel`.

## Quick Start

Estimate a two-regime `SETAR(2; 1, 1)` model with Hansen's threshold confidence interval and bootstrap linearity test:

```@example targrp
m_setar = estimate_setar(y_setar, 1; d=1, n_boot=100, rng=Xoshiro(11))
report(m_setar)
```

Compute a six-step-ahead bootstrap forecast resampling residuals within the realized regime at every horizon:

```@example targrp
fc_setar = forecast(m_setar, 6; n_sim=500, rng=Xoshiro(12))
report(fc_setar)
```

## Model Specification

In the two-regime threshold regression framework of [tong1990](@citet) and [hansen2000](@citet), observations split into two linear regimes according to whether an observable threshold variable ``q_t`` lies at or below an unknown cut-point ``\gamma``:

```math
y_t = X_t'\beta_1\,\mathbf{1}\{q_t \le \gamma\} + X_t'\beta_2\,\mathbf{1}\{q_t > \gamma\} + u_t
```

where:
- ``y_t`` is the scalar dependent variable over the effective sample ``t = 1, \dots, n``
- ``X_t \in \mathbb{R}^k`` is the regressor vector (including an intercept column)
- ``q_t`` is the observable threshold trigger; in `estimate_setar`, ``X_t = [1, y_{t-1}, \dots, y_{t-p}]'`` and ``q_t = y_{t-d}`` with delay ``d \ge 1``
- ``\gamma`` is the threshold parameter minimizing the concentrated sum of squared residuals ``S(\gamma) = \mathrm{SSR}_1(\gamma) + \mathrm{SSR}_2(\gamma)`` across trimmed order statistics of ``q``
- ``\beta_1`` and ``\beta_2`` are the lower-regime (``q_t \le \gamma``) and upper-regime (``q_t > \gamma``) parameter vectors estimated by per-regime OLS

Because ``\gamma`` is unidentified under the linear null ``H_0: \beta_1 = \beta_2`` (the Davies nuisance-parameter problem), standard ``\chi^2`` critical values are invalid. [hansen1996](@citet) evaluates supremum statistics over the trimmed threshold grid ``\Gamma``:

```math
\sup_{\gamma \in \Gamma} \mathrm{LM}(\gamma) = \sup_{\gamma \in \Gamma} S(\gamma)' V(\gamma)^{-1} S(\gamma), \qquad \sup_{\gamma \in \Gamma} W(\gamma) = \sup_{\gamma \in \Gamma} \frac{n\bigl(S_0 - S(\gamma)\bigr)}{S(\gamma)}
```

where:
- ``S(\gamma) = Z(\gamma)'\hat{u}`` is the score of the regime-interaction block ``Z(\gamma) = X \odot \mathbf{1}\{q \le \gamma\}`` evaluated at the restricted linear OLS residuals ``\hat{u}``
- ``V(\gamma)`` is the White heteroskedasticity-robust score covariance matrix formed from orthogonalized interactions ``M_X Z(\gamma)``
- ``S_0`` is the restricted linear-model sum of squared residuals

## Empirical Usage

### General Threshold Regression with Heteroskedasticity Scaling

When regime shifts are triggered by an external indicator ``q_t`` rather than lagged ``y_t``, `estimate_threshold` estimates regime-specific slopes and applies Gaussian-kernel heteroskedasticity scaling (`het=true`) to the Hansen (2000) likelihood-ratio confidence interval for ``\gamma``:

```@example targrp
m_tar = estimate_threshold(y_tar, X_tar, q_tar; het=true, n_boot=100,
                           xnames=["const", "x"], qname="q", rng=Xoshiro(13))
report(m_tar)
```

The estimated regime slopes cleanly separate the positive lower-regime slope from the negative upper-regime slope, while the threshold confidence interval brackets the true cut-point ``\gamma = 0``.

### Automatic Delay Selection

Passing `d=:auto` (or a range such as `d=1:2`) to `estimate_setar` searches jointly over `(d, \gamma)` on a common effective sample ``t > \max(p, d_{\max})`` so concentrated SSRs are strictly comparable across candidate delays:

```@example targrp
m_auto_d = estimate_setar(y_setar, 2; d=:auto, n_boot=100, rng=Xoshiro(14))
report(m_auto_d)
```

### Standalone Linearity Testing

To test linearity before committing to a threshold model, call `test_hansen_linearity` directly:

```@example targrp
lin_test = test_hansen_linearity(y_tar, X_tar, q_tar; trim=0.15, n_boot=150, rng=Xoshiro(15))
report(lin_test)
```

Both the heteroskedasticity-robust `sup-LM` and `sup-Wald` fixed-regressor bootstrap p-values strongly reject the linear null ``H_0: \beta_1 = \beta_2``. Visualizing regime assignments and the estimated cut-point:

```julia
plot_result(m_setar; view=:regimes)
```

![SETAR two-regime classification and threshold split](../assets/plots/nonlinear_regimes.svg)
![SETAR two-regime classification and threshold split (dark)](../assets/plots/nonlinear_regimes_dark.svg)

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `trim` | `Real` | `0.15` | Tail trimming fraction (``0 < \text{trim} < 0.5``) excluding extreme order statistics of `q` |
| `linearity` | `Bool` | `true` | Run `test_hansen_linearity` automatically inside `estimate_threshold` and `estimate_setar` |
| `n_boot` | `Int` | `1000` | Fixed-regressor bootstrap replications for `test_hansen_linearity` |
| `conf_level` | `Real` | `DEFAULT_CI_MACRO` | Nominal coverage (`0.68`) for the Hansen (2000) threshold CI and SETAR forecast bands |
| `het` | `Bool` | `false` | Scale the threshold likelihood-ratio statistic by a Gaussian-kernel heteroskedasticity ratio ``\hat{\eta}^2`` |
| `d` | `Union{Int,AbstractRange,Symbol}` | `1` | SETAR delay lag (`Int`, range, or `:auto` searching `1:p`) |
| `n_sim` | `Int` | `1000` | Simulated bootstrap paths in `forecast` |
| `xnames` | `Union{Nothing,Vector{String}}` | `nothing` | Regressor labels in `estimate_threshold` (defaults to `["x1", ..., "xk"]`) |
| `qname` | `String` | `"q"` | Display label for the threshold trigger variable |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional integer seed recorded in `manifest` for reproducible bootstrap draws |
| `rng` | `AbstractRNG` | `Random.default_rng()` | Random number generator for bootstrap linearity testing and forecasting |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `ThresholdModel{T}` | `y`, `X`, `q`, `gamma`, `gamma_ci`, `gamma_ci_level`, `beta1`, `beta2`, `se1`, `se2`, `regime`, `ssr1`, `ssr2`, `ssr`, `sigma2`, `residuals`, `n`, `k`, `n1`, `n2`, `p`, `d`, `is_setar`, `aic`, `bic`, `xnames`, `qname`, `trim`, `linearity`, `dates`, `manifest` | `report`, `coef`, `residuals`, `confint`, `nobs`, `dof`, `aic`, `bic`, `forecast` (SETAR), `plot_result`, `reproduce` |
| `HansenLinearityTest{T}` | `sup_lm`, `sup_wald`, `pvalue_lm`, `pvalue_wald`, `gamma_sup`, `reps`, `trim`, `n_grid`, `manifest` | `report`, `pvalue` (`== pvalue_lm`), `reproduce` |
| `ThresholdForecast{T}` | `forecast`, `ci_lower`, `ci_upper`, `se`, `horizon`, `conf_level`, `reps`, `manifest` | `report`, `point_forecast`, `point_estimate`, `uncertainty_bounds`, `plot_result`, `reproduce` |

## Methodology

### Threshold Grid Search

`estimate_threshold` evaluates the exact concentrated objective ``S(\gamma)`` at every unique order statistic of ``q`` inside the `[trim, 1 - trim]` quantile interval leaving at least ``k + 1`` observations in both regimes, guaranteeing the global conditional least squares optimum without local minima.

The threshold confidence interval of [hansen2000](@citet) collects all grid points ``\gamma`` whose scaled likelihood-ratio statistic does not exceed the exact asymptotic quantile:

```math
\mathrm{LR}(\gamma) = \frac{n\bigl(S(\gamma) - S(\hat{\gamma})\bigr)}{S(\hat{\gamma})\,\hat{\eta}^2} \le c(\alpha) = -2 \ln\!\bigl(1 - \sqrt{\alpha}\bigr)
```

where:
- ``\alpha`` is `conf_level` (`c(0.68) \approx 3.49`, `c(0.90) \approx 5.94`, `c(0.95) \approx 7.36`)
- ``\hat{\eta}^2 = 1`` when `het=false`, or the Gaussian-kernel estimate of ``(\delta'V_1\delta)/(\sigma^2 \delta'V\delta)`` at ``\hat{\gamma}`` using Silverman's bandwidth when `het=true`

In `test_hansen_linearity`, each fixed-regressor bootstrap draw multiplies the linear residuals ``\hat{u}`` by i.i.d. standard normal weights ``e_t^*``, holding ``X``, ``q``, and ``V(\gamma)^{-1}`` fixed while computing the empirical exceedance frequencies of ``\sup \mathrm{LM}^*`` and ``\sup W^*`` across `n_boot` replications [hansen1996](@cite).

### Error Diagnostics

- `DimensionMismatch`: raised when `y`, the row count of `X`, and `q` have different lengths.
- `ArgumentError`: raised when `trim` lies outside `(0, 0.5)`, `p < 1`, `d < 1`, the sample is too short to form two regimes of at least `k + 1` observations, no trimmed split is full rank, `h < 1` in `forecast`, or `forecast` is invoked on a non-SETAR `ThresholdModel` (which would require future exogenous `X` and `q`).

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Smooth-Transition Autoregression](@ref smooth_transition_ar), [Markov-Switching Autoregression](@ref markov_switching), [Parameter Stability Tests](@ref parameter_stability), [Multiple Break Dating](@ref multiple_break_dating), [Time Series Data Generators](@ref dgp_time_series), [Univariate Time Series API](@ref api_timeseries).
