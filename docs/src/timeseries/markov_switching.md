# [Markov-Switching Autoregression](@id markov_switching)

Markov-switching time series models allow conditional means, regression slopes, or innovation variances to shift across unobserved discrete states governed by a first-order Markov chain. This page documents switching regression (`estimate_ms`), Hamilton's mean-switching autoregression (`estimate_ms_ar`), filtered versus smoothed in-sample predictions (`fitted`, `predict`), and exact multi-step regime-mixture forecasting (`forecast`).

```@setup msgrp
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(2026)

# Hamilton (1989) quarterly US real GNP growth, 1951Q2-1984Q4
gnp   = load_example(:gnp_hamilton)
y_gnp = vec(gnp.data)
```

## Syntax

```julia
# K-state Markov-switching regression (all slopes switch; optional intercept-only form)
m = estimate_ms(y, X; k_regimes=2, switching_variance=true,
                max_iter=1000, tol=nothing, xnames=nothing)
m = estimate_ms(y; k_regimes=2, switching_variance=true,
                max_iter=1000, tol=nothing)

# Hamilton (1989) mean-switching autoregression MS-AR(p)
m = estimate_ms_ar(y, p; k_regimes=2, switching_variance=true,
                   max_iter=1000, tol=nothing, yname="y")

# In-sample conditional means (smoothed vs real-time filtered)
yhat_sm = fitted(m)
yhat_fl = predict(m; probs=:filtered)

# Exact multi-step forecast mean and simulated mixture bands
fc = forecast(m, h; n_sim=1000, conf_level=DEFAULT_CI_MACRO,
              seed=nothing, rng=Random.default_rng())
fc = forecast(m, X_new; n_sim=1000, conf_level=DEFAULT_CI_MACRO,
              seed=nothing, rng=Random.default_rng())
```

Both `estimate_ms` and `estimate_ms_ar` accept `TimeSeriesData` containers directly and carry date spans onto the returned `MSModel`.

## Quick Start

Replicate the two-regime homoskedastic mean-switching `MS-AR(4)` model of [hamilton1989](@citet) on quarterly U.S. real GNP growth (`load_example(:gnp_hamilton)`, 1951Q2–1984Q4):

```@example msgrp
m_gnp = estimate_ms_ar(gnp, 4; switching_variance=false, max_iter=500)
report(m_gnp)
```

Propagate the final filtered regime probabilities forward eight quarters to compute the exact analytic mean forecast and simulated Gaussian-mixture uncertainty bands:

```@example msgrp
fc_gnp = forecast(m_gnp, 8; n_sim=500, rng=Xoshiro(31))
report(fc_gnp)
```

## Model Specification

Let ``s_t \in \{1, \dots, K\}`` follow a first-order ``K``-state homogeneous Markov chain with row-stochastic transition matrix ``P`` whose entries are ``P_{ij} = \Pr(s_t = j \mid s_{t-1} = i)``, stationary ergodic distribution ``\pi' P = \pi'``, and expected regime durations ``D_k = (1 - P_{kk})^{-1}``. Two specifications share the `MSModel` type [hamilton1989](@cite), [hamilton1994](@cite):

```math
\begin{aligned}
\text{MS Regression}: \quad & y_t = x_t'\beta_{s_t} + \varepsilon_t, \qquad \varepsilon_t \sim \mathcal{N}\bigl(0, \sigma_{s_t}^2\bigr) \\
\text{MS-AR}(p): \quad & (y_t - \mu_{s_t}) = \sum_{j=1}^{p} \phi_j \bigl(y_{t-j} - \mu_{s_{t-j}}\bigr) + \varepsilon_t, \qquad \varepsilon_t \sim \mathcal{N}\bigl(0, \sigma_{s_t}^2\bigr)
\end{aligned}
```

where:
- ``\beta_{s_t} \in \mathbb{R}^{k_x}`` switches all regression coefficients across latent states in `estimate_ms` (`model_type == :regression`)
- ``\mu_{s_t}`` switches only the unconditional mean level around common autoregressive dynamics ``\phi_1, \dots, \phi_p`` in `estimate_ms_ar` (`model_type == :ms_ar`)
- ``\sigma_{s_t}^2`` switches across regimes by default (`switching_variance=true`) or is constrained equal across regimes (`switching_variance=false`)
- Regimes are ordered deterministically by increasing conditional mean (Regime 1 is the low-growth or recession state; Regime ``K`` is the high-growth or expansion state), eliminating label-switching ambiguity across runs

## Empirical Usage

### Heteroskedastic Switching Regression

Calling the single-argument form `estimate_ms(gnp; k_regimes=2, switching_variance=true)` fits a two-state switching mean and variance model without autoregressive lags, illustrating both regime-dependent output volatility and the Hamilton–Kim regime probability separation:

```@example msgrp
m_msreg = estimate_ms(gnp; k_regimes=2, switching_variance=true, max_iter=500)
report(m_msreg)
```

On the postwar U.S. GNP series, `m_gnp` isolates a negative-growth recession regime (``\hat{\mu}_1 < 0``) with shorter expected duration alongside a persistent expansion regime (``\hat{\mu}_2 > 0``) with high stay probability ``\hat{P}_{22}``, whereas `m_msreg` additionally captures higher conditional variance during economic contractions.

### Filtered State Predictions

`fitted(m_gnp)` returns the full-sample Kim-smoothed conditional mean satisfying `m_gnp.y .- fitted(m_gnp) == residuals(m_gnp)` identically, whereas `predict(m_gnp; probs=:filtered)` uses only real-time information ``\mathcal{F}_t`` available at date ``t``. For a switching regression with future covariates `X_new`, `forecast(m_msreg, X_new)` projects the mixture mean and predictive bands across the supplied design rows:

```@example msgrp
X_future = ones(6, 1)
fc_reg = forecast(m_msreg, X_future; n_sim=500, rng=Xoshiro(32))
report(fc_reg)
```

Visualizing the filtered and Kim-smoothed recession probabilities on U.S. real GNP growth:

```julia
plot_result(m_gnp; view=:probabilities)
```

![Markov-switching AR(4) filtered and smoothed regime probabilities on Hamilton GNP](../assets/plots/nonlinear_ms_probabilities.svg)
![Markov-switching AR(4) filtered and smoothed regime probabilities on Hamilton GNP (dark)](../assets/plots/nonlinear_ms_probabilities_dark.svg)

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `k_regimes` | `Int` | `2` | Number of latent Markov regimes (``K \ge 2``) |
| `switching_variance` | `Bool` | `true` | Allow regime-specific variances ``\sigma_k^2`` (`false` imposes homoskedastic variance) |
| `max_iter` | `Int` | `1000` | Maximum EM iterations (`estimate_ms`) or L-BFGS iterations (`estimate_ms_ar`) |
| `tol` | `Union{Nothing,Real}` | `nothing` | Convergence tolerance (`default_abstol(T)` in `estimate_ms`; `1e-7` in `estimate_ms_ar`) |
| `xnames` | `Union{Nothing,Vector{String}}` | `nothing` | Regressor labels in `estimate_ms` |
| `yname` | `String` | `"y"` | Dependent-variable label in `estimate_ms_ar` |
| `probs` | `Symbol` | `:smoothed` | Probability weighting in `predict(::MSModel)`: `:smoothed` or `:filtered` |
| `n_sim` | `Int` | `1000` | Simulated Gaussian-mixture paths for uncertainty bands in `forecast` |
| `conf_level` | `Real` | `DEFAULT_CI_MACRO` | Coverage probability (`0.68`) for simulated forecast bands |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional integer seed recorded in `manifest` for forecast simulation |
| `rng` | `AbstractRNG` | `Random.default_rng()` | Random number generator for predictive mixture simulation |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `MSModel{T}` | `model_type`, `y`, `X`, `k_regimes`, `p`, `mu`, `coefs`, `se_coefs`, `ar`, `se_ar`, `sigma2`, `se_sigma2`, `P`, `ergodic`, `expected_durations`, `filtered_prob`, `smoothed_prob`, `residuals`, `loglik`, `aic`, `bic`, `n`, `n_params`, `switching_var`, `switching_ar`, `converged`, `iterations`, `xnames`, `yname`, `fitted`, `fitted_filtered`, `dates` | `report`, `coef`, `fitted`, `predict(; probs)`, `residuals`, `confint`, `loglikelihood`, `aic`, `bic`, `nobs`, `dof`, `forecast`, `plot_result` |
| `MSForecast{T}` | `forecast`, `ci_lower`, `ci_upper`, `se`, `regime_prob`, `horizon`, `conf_level`, `reps`, `manifest` | `report`, `point_forecast`, `point_estimate`, `uncertainty_bounds`, `plot_result`, `reproduce` |

## Methodology

### Hamilton Filter Estimation

Given state-conditional Gaussian densities ``\eta_{t,m} = f(y_t \mid s_t = m, \mathcal{F}_{t-1})`` and initial ergodic probabilities ``\xi_{1 \mid 0}``, the scaled forward filter of [hamilton1989](@citet) recursively updates filtered probabilities and accumulates the exact log-likelihood ``\sum_t \ln(\xi_{t \mid t-1}' \eta_t)``. The fixed-interval backward smoother of [kim1994](@citet) recovers full-sample regime probabilities via ``\xi_{t \mid T} = \xi_{t \mid t} \odot P'(\xi_{t+1 \mid T} \oslash \xi_{t+1 \mid t})``.

- `estimate_ms` initializes regimes from quantile bins of `y`, runs Baum–Welch EM with weighted least squares M-steps, and polishes the exact log-likelihood via forward-mode L-BFGS over unconstrained coordinates ``[\operatorname{vec}(B); \ln \sigma^2; \text{row logits of } P]``.
- `estimate_ms_ar` evaluates the conditional density over the ``M = K^{p+1}`` expanded state space of regime histories ``(s_t, s_{t-1}, \dots, s_{t-p})``, maximizes the exact log-likelihood directly via forward-mode L-BFGS initialized from linear AR(``p``) estimates, and marginalizes filtered and smoothed probabilities back to the ``K`` current states ``s_t``.

Standard errors apply the delta method ``\sqrt{\operatorname{diag}(J H^{-1} J')}`` to the automatic-differentiation Hessian ``H`` of the negative log-likelihood. In `forecast`, predicted regime probabilities follow ``\xi_{T+h \mid T} = (P')^h \xi_{T \mid T}`` and point forecasts compute the exact analytic conditional expectation, while simulation paths generate finite-sample Gaussian-mixture credible bands.

### Error Diagnostics

- `DimensionMismatch`: raised by `estimate_ms` when `length(y)` differs from `size(X, 1)`.
- `ArgumentError`: raised when `k_regimes < 2`, `p < 1`, the sample is too short for the parameter count, `probs` is not `:smoothed` or `:filtered`, `h < 1`, `X_new` has mismatched column count, or the wrong `forecast` signature is invoked (`forecast(m, h)` requires `:ms_ar`; `forecast(m, X_new)` requires `:regression`).
- Non-convergence warning: emitted if EM or L-BFGS hits `max_iter` without meeting tolerance; increase `max_iter` or simplify `p` / `k_regimes`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Threshold Autoregression](@ref threshold_ar), [Smooth-Transition Autoregression](@ref smooth_transition_ar), [Macroeconomic Benchmark Datasets](@ref macroeconomic_datasets), [Multiple Break Dating](@ref multiple_break_dating), [Time Series Data Generators](@ref dgp_time_series), [Univariate Time Series API](@ref api_timeseries).
