# [Long-Memory Volatility Models](@id long_memory_garch)

Long-memory and multi-component conditional heteroskedasticity models capture volatility shocks that decay far more slowly than the exponential rate of standard GARCH recursions. This page documents integrated GARCH (`estimate_igarch`), permanent-transitory component GARCH (`estimate_cgarch`, `component_variances`), fractionally integrated GARCH (`estimate_figarch`), fractionally integrated exponential GARCH (`estimate_fiegarch`), and multi-step simulation forecasting (`forecast`).

```@setup lmgarch
using MacroEconometricModels, Random, Statistics

# Federal Reserve Board H.10 daily spot FX rates, 2019-01-02 to 2025-12-31
frb = load_example(:frb_daily)
r_dts = dates(frb)[2:end]
r_eur = 100.0 .* diff(log.(frb[:, "DEXUSEU"]))   # USD/EUR daily log returns (%)

# Pre-pandemic monthly US industrial production growth (%), 1959M02–2019M12
md     = load_example(:fred_md)
ip_sub = md["1959M01" => "2019M12", ["INDPRO"]]
r_ip   = 100.0 .* diff(log.(ip_sub[:, 1]))
ip_dts = dates(ip_sub)[2:end]
```

## Syntax

```julia
# Integrated and component GARCH
m_ig = estimate_igarch(y, p=1, q=1; method=:mle, max_iter=1000, dates=nothing)
m_cg = estimate_cgarch(y; method=:mle, max_iter=1000, dates=nothing)
cv   = component_variances(m_cg)

# Fractionally integrated GARCH and EGARCH
m_fi  = estimate_figarch(r, p=1, q=1; d0=0.4, trunc_lag=1000, dist=:normal,
                         max_iter=1000, dates=nothing)
m_fie = estimate_fiegarch(r, p=1, q=1; d0=0.4, trunc_lag=1000, dist=:normal,
                          max_iter=1000, dates=nothing)

# Post-estimation inference, diagnostics, and forecasting
se  = stderror(m_fi; cov_type=:robust)
nic = news_impact_curve(m_fie; range=(-3.0, 3.0), n_points=200)
fc  = forecast(m_cg, h; conf_level=DEFAULT_CI_MACRO, n_sim=10000,
               rng=Random.default_rng(), seed=nothing)
```

All four estimators also accept a single-column `TimeSeriesData` container directly.

## Quick Start

Following the daily exchange-rate volatility application of [baillie_bollerslev_mikkelsen1996](@citet), estimate a unit-persistence `IGARCH(1,1)` model on USD/EUR spot log returns from the Federal Reserve Board H.10 release [frb_h10_h15](@cite):

```@example lmgarch
m_ig = estimate_igarch(r_eur, 1, 1; max_iter=500, dates=r_dts)
report(m_ig)
```

Decompose daily USD/EUR volatility into permanent and transitory variance components with `estimate_cgarch`:

```@example lmgarch
m_cg = estimate_cgarch(r_eur; max_iter=500, dates=r_dts)
report(m_cg)
```

Estimate hyperbolic volatility persistence on daily USD/EUR returns with a fractionally integrated `FIGARCH(1,d,1)` specification:

```@example lmgarch
m_fi = estimate_figarch(r_eur, 1, 1; trunc_lag=60, max_iter=500, dates=r_dts)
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

When negative shocks raise persistent volatility differently from positive shocks of equal size, `estimate_fiegarch` avoids the Baillie–Bollerslev–Mikkelsen positivity inequalities required by FIGARCH while estimating both fractional memory ``d \in (0, 0.5)`` and the sign parameter ``\theta``. On pre-pandemic monthly US industrial production growth (`1959M02–2019M12`) from FRED-MD [mccracken_ng2016](@cite), estimation recovers an interior covariance-stationary fractional order capturing persistent recessionary volatility:

```@example lmgarch
m_fie = estimate_fiegarch(r_ip, 1, 1; d0=0.25, trunc_lag=60, max_iter=500, dates=ip_dts)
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
| `d0` | `Real` | `0.4` | Initial fractional-integration order: ``d_0 \in (0, 1)`` for `estimate_figarch`, ``d_0 \in (0, 0.5)`` for stationary `estimate_fiegarch` |
| `trunc_lag` | `Int` | `1000` | Truncation lag ``K`` for FIGARCH ARCH(``\infty``) and FIEGARCH MA(``\infty``) polynomials (honored directly via suffix-sum backcasting) |
| `dist` | `Symbol` | `:normal` | Innovation distribution for `estimate_figarch` and `estimate_fiegarch` (`:normal` Gaussian QMLE) |
| `max_iter` | `Int` | `1000` | Maximum L-BFGS optimizer iterations following the Nelder–Mead warm-start |
| `dates` | `Union{Nothing,AbstractVector}` | `nothing` | Optional calendar date labels matching `length(y)` (populated automatically for `TimeSeriesData`) |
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
- `estimate_figarch` applies logistic transforms to ``\phi``, ``\beta``, and ``d \in (0, 1)``, whereas `estimate_fiegarch` restricts ``d \in (0, 0.5)`` via ``\operatorname{logit}(2d)`` for covariance stationarity; both construct truncated fractional lag weights recursively from the binomial expansion of ``(1 - L)^{\pm d}``.

Robust standard errors propagate the cached Bollerslev–Wooldridge sandwich covariance ``\hat{V}_{\text{QMLE}} = \hat{H}^{-1}(\hat{S}'\hat{S})\hat{H}^{-1}`` back to natural coordinates by the delta method, using automatic differentiation for IGARCH/CGARCH score matrices and central finite differences for fractional filters.

### Error Diagnostics

- `ArgumentError`: raised on series shorter than 20 observations, `NaN`/`Inf` values, invalid lag orders (`p < 1` in `estimate_igarch`, `q < 0` or `p < 0` in `estimate_figarch`/`estimate_fiegarch`, `trunc_lag < 1`), `d0` outside `(0, 1)` for `estimate_figarch` or `(0, 0.5)` for `estimate_fiegarch`, unsupported `method`, `dist`, or `cov_type` symbols, or forecast horizon `h < 1`.
- Non-negativity and convergence diagnostics: `estimate_figarch` checks every truncated weight ``\lambda_i`` after optimization, records violations of the Baillie–Bollerslev–Mikkelsen non-negativity inequalities in `m.n_neg_lambda`, and emits a warning if any weight is negative. If optimization hits `max_iter` without certifying gradient convergence, increase `max_iter` or adjust `d0`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Standard GARCH Models](@ref arch_garch), [Asymmetric GARCH Models](@ref asymmetric_garch), [GARCH-MIDAS Models](@ref garch_midas), [Stochastic Volatility Models](@ref stochastic_volatility), [Fractional Integration Models](@ref arfima), [Macroeconomic Benchmark Datasets](@ref macroeconomic_datasets), [Univariate Time Series API](@ref api_timeseries).
