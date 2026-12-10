# [Long-Memory Volatility Models](@id long_memory_garch)

Long-memory and multi-component conditional heteroskedasticity models capture volatility shocks that decay far more slowly than the exponential rate of standard GARCH recursions. This page documents integrated GARCH (`estimate_igarch`), permanent-transitory component GARCH (`estimate_cgarch`, `component_variances`), fractionally integrated GARCH (`estimate_figarch`), fractionally integrated exponential GARCH (`estimate_fiegarch`), and multi-step simulation forecasting (`forecast`).

```@setup lmgarch
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(2026)

y_ig = dgp_garch_family(rng; kind=:garch, omega=0.04, alpha=0.14, beta=0.84,
                        T=450, burn=100).y

# Strictly identified Engle-Lee CGARCH(1,1): 0 < phi < beta and alpha + beta < rho < 1
y_cg = let T_tot = 750, omega = 0.60, rho = 0.96, phi = 0.06, alpha = 0.10, beta = 0.72
    q_c = omega; h_c = omega; e2_prev = omega
    out = Vector{Float64}(undef, T_tot)
    for t in 1:T_tot
        q_new = omega + rho * (q_c - omega) + phi * (e2_prev - h_c)
        h_new = max(q_new + alpha * (e2_prev - q_c) + beta * (h_c - q_c), 1e-6)
        yt = sqrt(h_new) * randn(rng)
        out[t] = yt
        q_c = max(q_new, 1e-6); h_c = h_new; e2_prev = yt^2
    end
    out[151:end]
end

# Strictly interior FIGARCH(1, d, 1) satisfying BBM non-negativity (all lambda_k > 0)
y_fi = let T_tot = 600, K = 50, omega_s = 0.15, d = 0.45, phi = 0.22, beta = 0.48
    delta = ones(K + 1)
    for k in 1:K
        delta[k + 1] = delta[k] * (k - 1 - d) / k
    end
    g = [k == 0 ? 1.0 : delta[k + 1] - phi * delta[k] for k in 0:K]
    c = ones(K + 1)
    for k in 1:K
        c[k + 1] = g[k + 1] + beta * c[k]
    end
    lam = [-c[k + 1] for k in 1:K]
    rsq = fill(omega_s / (1.0 - sum(lam)), T_tot)
    out = Vector{Float64}(undef, T_tot)
    for t in 1:T_tot
        ht = omega_s
        for k in 1:K
            ht += lam[k] * (t > k ? rsq[t - k] : rsq[1])
        end
        yt = sqrt(max(ht, 1e-6)) * randn(rng)
        out[t] = yt; rsq[t] = yt^2
    end
    out[101:end]
end

# Strictly interior FIEGARCH(1, d, 1) with leverage theta < 0 and separated MA/AR roots
y_fie = let rng_fie = Xoshiro(2026), T_tot = 750, K = 50, omega = -0.20, theta = -0.22, gamma = 0.32, phi = 0.72, beta = 0.25, d = 0.42
    delta = ones(K + 1)
    for k in 1:K
        delta[k + 1] = delta[k] * (k - 1 + d) / k
    end
    hh = [k == 0 ? 1.0 : delta[k + 1] - phi * delta[k] for k in 0:K]
    psi = ones(K + 1)
    for k in 1:K
        psi[k + 1] = hh[k + 1] + beta * psi[k]
    end
    E_abs = sqrt(2.0 / pi)
    gz = zeros(T_tot)
    out = Vector{Float64}(undef, T_tot)
    for t in 1:T_tot
        lh = omega
        for j in 0:K
            idx = t - 1 - j
            idx >= 1 && (lh += psi[j + 1] * gz[idx])
        end
        zt = randn(rng_fie)
        out[t] = exp(0.5 * clamp(lh, -10.0, 10.0)) * zt
        gz[t] = theta * zt + gamma * (abs(zt) - E_abs)
    end
    out[151:end]
end
```

## Syntax

```julia
# Integrated and component GARCH
m_ig = estimate_igarch(y, p=1, q=1; method=:mle, max_iter=1000)
m_cg = estimate_cgarch(y; method=:mle, max_iter=1000)
cv   = component_variances(m_cg)

# Fractionally integrated GARCH and EGARCH
m_fi  = estimate_figarch(r, p=1, q=1; d0=0.4, trunc_lag=1000, dist=:normal, max_iter=1000)
m_fie = estimate_fiegarch(r, p=1, q=1; d0=0.4, trunc_lag=1000, dist=:normal, max_iter=1000)

# Post-estimation inference, diagnostics, and forecasting
se  = stderror(m_fi; cov_type=:robust)
nic = news_impact_curve(m_fie; range=(-3.0, 3.0), n_points=200)
fc  = forecast(m_cg, h; conf_level=DEFAULT_CI_MACRO, n_sim=10000,
               rng=Random.default_rng(), seed=nothing)
```

All four estimators also accept a single-column `TimeSeriesData` container directly.

## Quick Start

Estimate a unit-persistence `IGARCH(1,1)` model where ``\alpha_1 + \beta_1 = 1`` holds identically:

```@example lmgarch
m_ig = estimate_igarch(y_ig, 1, 1; max_iter=500)
report(m_ig)
```

Decompose volatility into permanent and transitory variance components with `estimate_cgarch`:

```@example lmgarch
m_cg = estimate_cgarch(y_cg; max_iter=500)
report(m_cg)
```

Estimate hyperbolic volatility persistence with a fractionally integrated `FIGARCH(1,d,1)` specification:

```@example lmgarch
m_fi = estimate_figarch(y_fi, 1, 1; trunc_lag=35, max_iter=500)
report(m_fi)
```

## Model Specification

Let demeaned returns satisfy ``y_t = \mu + \varepsilon_t`` with ``\varepsilon_t = \sigma_t z_t`` and unit-variance standardized innovations ``z_t``. Standard stationary GARCH shocks decay geometrically at rate ``(\alpha + \beta)^k``, whereas empirical financial and macroeconomic volatilities frequently exhibit near-unit or hyperbolic persistence.

### Integrated GARCH

[engle_bollerslev1986](@citet) impose exact unit persistence on the GARCH(``p, q``) recursion:

```math
\sigma_t^2 = \omega + \sum_{i=1}^{q} \alpha_i \varepsilon_{t-i}^2 + \sum_{j=1}^{p} \beta_j \sigma_{t-j}^2, \qquad \sum_{i=1}^{q} \alpha_i + \sum_{j=1}^{p} \beta_j = 1
```

where:
- ``\sigma_t^2`` is the conditional variance at period ``t`` and ``\varepsilon_t = y_t - \mu`` is the demeaned return residual
- ``\omega > 0`` is the variance drift intercept (setting ``\omega = 0`` yields exponentially weighted moving-average variance)
- ``\alpha_i > 0`` and ``\beta_j > 0`` lie on the unit simplex, implying `persistence(m) == 1` and divergent `unconditional_variance(m) == Inf`

### Component GARCH

[engle_lee1999](@citet) separate conditional variance into a slowly mean-reverting permanent trend ``q_t`` and a faster transitory cycle ``\sigma_t^2 - q_t``:

```math
\begin{aligned}
\sigma_t^2 &= q_t + \alpha\bigl(\varepsilon_{t-1}^2 - q_{t-1}\bigr) + \beta\bigl(\sigma_{t-1}^2 - q_{t-1}\bigr) \\
q_t &= \omega + \rho\bigl(q_{t-1} - \omega\bigr) + \phi\bigl(\varepsilon_{t-1}^2 - \sigma_{t-1}^2\bigr)
\end{aligned}
```

where:
- ``q_t`` is the permanent volatility level reverting toward unconditional variance ``\omega > 0`` at rate ``\rho \in (0, 1)``
- ``\phi`` measures the sensitivity of the permanent trend to volatility forecast errors ``\varepsilon_{t-1}^2 - \sigma_{t-1}^2``
- ``\alpha`` and ``\beta`` govern transitory shock impact and persistence, identified by the ordering restriction ``0 < \alpha + \beta < \rho < 1`` and ``0 \le \phi < \beta``

### Fractionally Integrated GARCH

[baillie_bollerslev_mikkelsen1996](@citet) interpolate smoothly between stationary GARCH (``d = 0``) and integrated IGARCH (``d = 1``) using the fractional differencing operator ``(1 - L)^d``:

```math
\sigma_t^2 = \frac{\omega}{1 - \beta(1)} + \Bigl[1 - \bigl(1 - \beta(L)\bigr)^{-1}\phi(L)(1 - L)^d\Bigr]\varepsilon_t^2 = \omega^* + \sum_{i=1}^{K} \lambda_i \varepsilon_{t-i}^2
```

where:
- ``d \in (0, 1)`` is the fractional integration order generating hyperbolic ARCH(``\infty``) lag decay ``\lambda_i \propto i^{-1-d}``
- ``\phi(L) = 1 - \sum_{i=1}^{q} \phi_i L^i`` and ``\beta(L) = \sum_{j=1}^{p} \beta_j L^j`` govern short-run variance dynamics
- ``K`` (`trunc_lag`) truncates the infinite lag polynomial, with pre-sample squared residuals initialized at their sample mean

### Fractionally Integrated EGARCH

[bollerslev_mikkelsen1996](@citet) combine hyperbolic long memory with asymmetric log-variance dynamics so conditional variance remains strictly positive without parameter inequality constraints:

```math
\ln \sigma_t^2 = \omega + \sum_{j=0}^{K} \psi_j \, g(z_{t-1-j}), \qquad g(z) = \theta z + \gamma\bigl(|z| - \sqrt{2/\pi}\bigr)
```

where:
- ``\psi_j`` are the coefficients of ``(1 - \beta(L))^{-1}\phi(L)(1 - L)^{-d}`` truncated at `trunc_lag` (``K``)
- ``\theta`` captures asymmetric sign (leverage) effects and ``\gamma`` measures symmetric magnitude responses of standardized shocks ``z_t = \varepsilon_t / \sigma_t``
- ``\omega`` is the unconditional log-variance level

## Empirical Usage

### Component Variance Decomposition

Calling `component_variances(m_cg)` extracts the aligned `(permanent, transitory, total)` variance paths from a fitted `CGARCHModel`. Both `IGARCHModel` and `CGARCHModel` support multi-step simulation forecasts through `forecast`; IGARCH forecasts grow linearly with drift ``\omega``, whereas CGARCH forecasts mean-revert across both time scales toward ``\hat{\omega}``:

```@example lmgarch
cv = component_variances(m_cg)
fc_cg = forecast(m_cg, 8; n_sim=1000, rng=Xoshiro(41))
report(fc_cg)
```

Comparing the multi-step CGARCH forecast against the unit-persistence IGARCH horizon profile highlights the distinction between stationary two-component reversion and permanent variance drift:

```@example lmgarch
fc_ig = forecast(m_ig, 8; n_sim=1000, rng=Xoshiro(42))
report(fc_ig)
```

### Asymmetric Long-Memory Dynamics

When negative shocks raise persistent volatility more sharply than positive shocks of equal size, `estimate_fiegarch` avoids the Baillie–Bollerslev–Mikkelsen positivity inequalities required by FIGARCH while estimating both fractional memory ``d`` and the sign parameter ``\theta``:

```@example lmgarch
m_fie = estimate_fiegarch(y_fie, 1, 1; trunc_lag=35, max_iter=500)
report(m_fie)
```

### Multi-Step Long-Memory Forecasting

Forecasting a fitted `FIGARCHModel` iterates the truncated ARCH(``\infty``) recursion forward across simulated Gaussian shock paths, propagating the realized squared-residual tail through the hyperbolic ``\lambda_i`` weights:

```@example lmgarch
fc_fi = forecast(m_fi, 8; n_sim=500, rng=Xoshiro(43))
report(fc_fi)
```

Residual sign-bias diagnostics [engle_ng1993](@cite) and parameter-stability tests [nyblom1989](@cite) apply directly to all four fitted model types:

```@example lmgarch
sb_fi = test_sign_bias(m_fi)
report(sb_fi)
```

Visualizing a multi-step conditional variance forecast fan alongside the in-sample history:

```julia
plot_result(fc_fi; history=m_fi.conditional_variance)
```

![Conditional variance forecast fan with history](../assets/plots/forecast_volatility.svg)
![Conditional variance forecast fan with history (dark)](../assets/plots/forecast_volatility_dark.svg)

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:mle` | Estimation method for `estimate_igarch` and `estimate_cgarch` (must be `:mle`) |
| `d0` | `Real` | `0.4` | Initial fractional-integration order ``d \in (0, 1)`` for `estimate_figarch` and `estimate_fiegarch` |
| `trunc_lag` | `Int` | `1000` | Truncation lag ``K`` for FIGARCH ARCH(``\infty``) and FIEGARCH MA(``\infty``) polynomials (capped at ``T - 1``) |
| `dist` | `Symbol` | `:normal` | Innovation distribution for `estimate_figarch` and `estimate_fiegarch` (`:normal` Gaussian QMLE) |
| `max_iter` | `Int` | `1000` | Maximum L-BFGS optimizer iterations following the Nelder–Mead warm-start |
| `cov_type` | `Symbol` | `:robust` | Covariance estimator in `stderror`: `:robust` (Bollerslev–Wooldridge sandwich) or `:hessian` |
| `conf_level` | `Real` | `DEFAULT_CI_MACRO` | Coverage probability (`0.68`) for simulated variance forecast bands |
| `n_sim` | `Int` | `10000` | Number of simulated shock paths in `forecast` |
| `range` | `Tuple{Real,Real}` | `(-3.0, 3.0)` | Shock grid bounds in standard-deviation units for `news_impact_curve` |
| `n_points` | `Int` | `200` | Grid point count for `news_impact_curve` |
| `rng` | `AbstractRNG` | `Random.default_rng()` | Random number generator for simulation forecasting |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional integer seed overriding `rng` in `forecast` |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `IGARCHModel{T}` | `y`, `p`, `q`, `mu`, `omega`, `alpha`, `beta`, `conditional_variance`, `standardized_residuals`, `residuals`, `fitted`, `loglik`, `aic`, `bic`, `converged`, `iterations`, `param_vcov` | `report`, `coef`, `stderror`, `predict`, `residuals`, `loglikelihood`, `aic`, `bic`, `nobs`, `dof`, `arch_order`, `garch_order`, `persistence` (`== 1`), `unconditional_variance` (`== Inf`), `news_impact_curve`, `forecast` |
| `CGARCHModel{T}` | `y`, `mu`, `omega`, `rho`, `phi`, `alpha`, `beta`, `permanent`, `transitory`, `conditional_variance`, `standardized_residuals`, `residuals`, `fitted`, `loglik`, `aic`, `bic`, `converged`, `iterations`, `param_vcov` | `report`, `coef`, `stderror`, `predict`, `residuals`, `loglikelihood`, `aic`, `bic`, `nobs`, `dof`, `persistence` (`== rho`), `halflife`, `unconditional_variance` (`== omega`), `component_variances`, `news_impact_curve`, `forecast` |
| `FIGARCHModel{T}` | `y`, `p`, `q`, `mu`, `omega`, `phi`, `beta`, `d`, `lambda`, `conditional_variance`, `standardized_residuals`, `residuals`, `fitted`, `loglik`, `aic`, `bic`, `truncation`, `n_neg_lambda`, `converged`, `iterations`, `param_vcov` | `report`, `coef`, `stderror`, `d_stderror`, `predict`, `residuals`, `loglikelihood`, `aic`, `bic`, `nobs`, `dof`, `arch_order`, `garch_order`, `persistence` (`== d`), `frac_order`, `news_impact_curve`, `forecast` |
| `FIEGARCHModel{T}` | `y`, `p`, `q`, `mu`, `omega`, `theta`, `gamma`, `phi`, `beta`, `d`, `psi`, `conditional_variance`, `standardized_residuals`, `residuals`, `fitted`, `loglik`, `aic`, `bic`, `truncation`, `converged`, `iterations`, `param_vcov` | `report`, `coef`, `stderror`, `d_stderror`, `predict`, `residuals`, `loglikelihood`, `aic`, `bic`, `nobs`, `dof`, `arch_order`, `garch_order`, `persistence` (`== d`), `frac_order`, `news_impact_curve`, `forecast` |
| `VolatilityForecast{T}` | `forecast`, `ci_lower`, `ci_upper`, `se`, `horizon`, `conf_level`, `model_type` | `report`, `point_forecast`, `point_estimate`, `uncertainty_bounds`, `plot_result` |

## Methodology

### Quasi-Maximum Likelihood Inference

All four estimators optimize the Gaussian quasi-log-likelihood in unconstrained coordinates via a Nelder–Mead global warm-start followed by L-BFGS refinement:

- `estimate_igarch` maps ``q + p - 1`` free logits through a multinomial-logit simplex so ``\sum_i \alpha_i + \sum_j \beta_j = 1`` holds up to machine precision without penalty walls.
- `estimate_cgarch` uses log transforms for ``(\omega, \phi, \alpha, \beta)`` and a logistic map for ``\rho \in (0, 1)``, imposing ``\alpha + \beta < \rho`` and ``\phi < \beta`` inside the objective.
- `estimate_figarch` and `estimate_fiegarch` apply logistic transforms to ``\phi``, ``\beta``, and ``d \in (0, 1)`` and construct the truncated fractional lag weights recursively from the binomial expansion of ``(1 - L)^{\pm d}``.

Robust standard errors propagate the cached Bollerslev–Wooldridge sandwich covariance ``\hat{V}_{\text{QMLE}} = \hat{H}^{-1}(\hat{S}'\hat{S})\hat{H}^{-1}`` back to natural coordinates by the delta method, using automatic differentiation for IGARCH/CGARCH score matrices and central finite differences for fractional filters.

### Error Diagnostics

- `ArgumentError`: raised on series shorter than 20 observations, `NaN`/`Inf` values, invalid lag orders (`p < 1` in `estimate_igarch`, `q < 1`, `trunc_lag < 1`), `d0` outside `(0, 1)`, unsupported `method`, `dist`, or `cov_type` symbols, or forecast horizon `h < 1`.
- Non-negativity and convergence diagnostics: `estimate_figarch` checks every truncated weight ``\lambda_i`` after optimization, records violations of the Baillie–Bollerslev–Mikkelsen non-negativity inequalities in `m.n_neg_lambda`, and emits a warning if any weight is negative. If optimization hits `max_iter` without certifying gradient convergence, increase `max_iter` or adjust `d0`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Standard GARCH Models](@ref arch_garch), [Asymmetric GARCH Models](@ref asymmetric_garch), [GARCH-MIDAS Models](@ref garch_midas), [Stochastic Volatility Models](@ref stochastic_volatility), [Fractional Integration Models](@ref arfima), [Time Series Data Generators](@ref dgp_time_series), [Univariate Time Series API](@ref api_timeseries).
