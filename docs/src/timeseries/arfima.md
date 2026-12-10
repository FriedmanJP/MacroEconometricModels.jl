# [Fractional Integration Models](@id arfima)

Fractionally integrated time series models allow a continuous differencing order ``d \in (-0.5, 0.5)``, bridging the discrete boundary between short-memory ``I(0)`` processes and unit-root ``I(1)`` processes when sample autocorrelations decay hyperbolically rather than exponentially. This page documents parametric [`estimate_arfima`](@ref) (exact maximum likelihood and conditional sum of squares), semiparametric frequency-domain estimators ([`test_gph`](@ref) and [`test_local_whittle`](@ref)), and long-memory forecasting ([`forecast`](@ref)).

```@setup arfima_mod
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(2026)

# Annual Nile river flow at Aswan (1871–1970, canonical long-memory series)
y_nile = vec(to_matrix(load_example(:nile)))
y_nile_std = (y_nile .- mean(y_nile)) ./ std(y_nile)

# Quarterly U.S. real GDP growth (demeaned stationary macroeconomic benchmark)
qd = load_example(:fred_qd)
y_gdp_g = 100.0 .* diff(log.(filter(isfinite, qd[:, "GDPC1"])))
y_gdp_dm = y_gdp_g .- mean(y_gdp_g)

# Stationary ARFIMA(1, 0.25, 0) benchmark (interior d = 0.25, phi = 0.45, T = 240)
y_arf10 = let T_tot = 340, d = 0.25, phi = 0.45, K = 120
    w = ones(K + 1)
    for k in 1:K
        w[k + 1] = w[k] * (k - 1 + d) / k
    end
    eps = randn(rng, T_tot + K)
    # Fractional noise u_t = (1 - L)^{-d} eps_t, then AR(1) filter (1 - phi L) y_t = u_t
    u = [sum(w[k + 1] * eps[t + K - k] for k in 0:K) for t in 1:T_tot]
    y = zeros(T_tot)
    y[1] = u[1]
    for t in 2:T_tot
        y[t] = phi * y[t - 1] + u[t]
    end
    y[101:end]
end
```

## Syntax

```julia
# Parametric ARFIMA(p, d, q) estimation (:css or :mle)
m_arf = estimate_arfima(y, p, q; method=:css, d0=nothing,
                        trunc_lag=200, max_iter=500, dates=nothing)

# Semiparametric frequency-domain long-memory tests
r_gph = test_gph(y; m=:default, trim=0)
r_lw  = test_local_whittle(y; m=:default, max_iter=1000)

# Multi-step AR(∞) forecasting
fc    = forecast(m_arf, h; conf_level=DEFAULT_CI_MACRO, trunc_lag=200)
```

[`estimate_arfima`](@ref), [`test_gph`](@ref), and [`test_local_whittle`](@ref) accept real `AbstractVector` inputs or single-variable [`TimeSeriesData`](@ref) containers.

## Quick Start

Estimate an exact-ML fractional noise model ``\operatorname{ARFIMA}(0, d, 0)`` on the standardized annual Nile river flow series (`load_example(:nile)`):

```@example arfima_mod
m_nile = estimate_arfima(y_nile_std, 0, 0; method=:mle)
report(m_nile)
```

Cross-check the long-memory parameter semiparametrically via Robinson's Gaussian local Whittle estimator without imposing short-memory ``(p, q)`` orders:

```@example arfima_mod
r_lw_nile = test_local_whittle(y_nile_std)
report(r_lw_nile)
```

## Model Specification

An ``\operatorname{ARFIMA}(p, d, q)`` process [hosking1981](@cite), [sowell1992](@cite) generalizes Box-Jenkins ARMA models by allowing the differencing exponent ``d`` to take any real value in the stationary, invertible interval ``(-0.5, 0.5)``:

```math
\phi(L)(1 - L)^d (y_t - \mu) = \theta(L)\varepsilon_t, \qquad (1 - L)^d = \sum_{k=0}^{\infty} \pi_k L^k, \qquad \pi_k = \pi_{k-1}\frac{k - 1 - d}{k}
```

where:
- ``\pi_0 = 1`` and ``\pi_k`` are the binomial expansion coefficients of the fractional differencing operator ``(1 - L)^d``
- ``d \in (0, 0.5)`` produces stationary long memory with hyperbolically decaying autocorrelations ``\rho(k) \propto k^{2d - 1}`` and a spectral pole ``f(\omega) \sim G\omega^{-2d}`` as ``\omega \to 0``
- ``d = 0`` collapses to a short-memory ``\operatorname{ARMA}(p, q)`` process, whereas ``d \in (-0.5, 0)`` yields antipersistent (intermediate-memory) dynamics
- ``\phi(L) = 1 - \sum_{i=1}^p \phi_i L^i`` and ``\theta(L) = 1 + \sum_{j=1}^q \theta_j L^j`` capture short-run stationary and invertible dynamics driven by ``\varepsilon_t \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma^2)``

Semiparametric frequency-domain estimators isolate ``d`` directly from the power-law behavior of the periodogram ``I(\omega_j)`` across the lowest ``m`` Fourier frequencies ``\omega_j = 2\pi j / T`` without specifying ``(p, q)`` [geweke_porter_hudak1983](@cite), [robinson1995](@cite):

```math
\ln I(\omega_j) = c - d \ln\!\bigl(4\sin^2(\omega_j / 2)\bigr) + u_j \quad (\text{GPH}), \qquad R(d) = \ln\!\left(\frac{1}{m}\sum_{j=1}^{m} \omega_j^{2d} I(\omega_j)\right) - \frac{2d}{m}\sum_{j=1}^{m} \ln \omega_j \quad (\text{Local Whittle})
```

where:
- ``\hat{d}_{\text{GPH}}`` is the OLS slope of the log-periodogram regression over ``j = \text{trim} + 1, \ldots, m`` with asymptotic variance ``\pi^2 / (6 \sum_j (x_j - \bar{x})^2)``
- ``\hat{d}_{\text{LW}} = \arg\min_{d \in (-0.5, 0.5)} R(d)`` achieves the tighter asymptotic standard error ``(2\sqrt{m})^{-1}`` under Gaussianity

## Empirical Usage

### Semiparametric Long-Memory Pre-Testing

Applying the Geweke-Porter-Hudak log-periodogram regression [`test_gph`](@ref) to the Nile flow series confirms statistically significant positive fractional integration consistent with the local Whittle estimate ``\hat{d} \approx 0.4``:

```@example arfima_mod
r_gph_nile = test_gph(y_nile_std)
report(r_gph_nile)
```

Applying [`test_local_whittle`](@ref) to demeaned postwar quarterly U.S. real GDP growth (`GDPC1` from `:fred_qd`) contrasts a mildly persistent stationary growth rate against the strong long memory of the Nile series:

```@example arfima_mod
r_lw_gdp = test_local_whittle(y_gdp_dm)
report(r_lw_gdp)
```

### Parametric Short-Run Dynamics

Estimating ``\operatorname{ARFIMA}(1, d, 0)`` on the calibrated stationary long-memory autoregressive benchmark (`y_arf10`, true ``d = 0.25, \phi_1 = 0.45``) compares exact Durbin-Levinson maximum likelihood (`method=:mle`) against fast conditional sum of squares (`method=:css`) when both hyperbolic memory ``d`` and short-run autoregressive persistence ``\phi_1`` are jointly active:

```@example arfima_mod
m_arf_mle = estimate_arfima(y_arf10, 1, 0; method=:mle)
report(m_arf_mle)
```

```@example arfima_mod
m_arf_css = estimate_arfima(y_arf10, 1, 0; method=:css, trunc_lag=150)
report(m_arf_css)
```

When using `method=:css` on a series whose sample mean is far from zero, always demean first (or prefer `method=:mle`, which concentrates out ``\mu`` cleanly) so pre-sample zero padding in the truncated filter ``(1 - L)^d`` does not distort early residuals.

### Long-Memory Multi-Step Forecasting

Unlike short-memory ARMA models whose forecasts snap back exponentially to the sample mean, [`forecast`](@ref) on an [`ARFIMAModel`](@ref) computes truncated ``\operatorname{AR}(\infty)`` and ``\operatorname{MA}(\infty)`` expansions up to `trunc_lag`, generating slowly decaying hyperbolic forecast paths:

```@example arfima_mod
fc_nile = forecast(m_nile, 8)
report(fc_nile)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:css` | Estimation backend in `estimate_arfima`: `:css` (conditional sum of squares) or `:mle` (exact Durbin-Levinson Gaussian MLE) |
| `d0` | `Union{Nothing,Real}` | `nothing` | Starting value for fractional order ``d \in (-0.5, 0.5)`` (`nothing` initializes from `test_gph`) |
| `trunc_lag` | `Int` | `200` | Truncation lag for fractional filtering, exact autocovariance summation, and `AR(∞)` forecasting |
| `max_iter` | `Int` | `500` (`estimate_arfima`), `1000` (`test_local_whittle`) | Maximum optimizer iterations |
| `dates` | `Union{Nothing,Vector{String}}` | `nothing` | Optional observation date labels stored on `ARFIMAModel` and `ARIMAForecast` |
| `m` | `Union{Symbol,Int}` | `:default` | Number of lowest Fourier frequencies used in `test_gph` and `test_local_whittle` (`:default` sets ``\lfloor\sqrt{T}\rfloor``) |
| `trim` | `Int` | `0` | Number of lowest Fourier frequencies trimmed from the start of the GPH regression |
| `conf_level` | `Real` | `DEFAULT_CI_MACRO` (`0.68`) | Prediction-interval coverage probability in `(0, 1)` for `forecast` |

## Stored Results

`ARFIMAModel` subtypes [`AbstractARIMAModel`](@ref) and supports the full `StatsAPI` interface (`coef` ordered `[c, d, φ..., θ...]`, `stderror`, `vcov`, `confint`, `residuals`, `fitted`, `loglikelihood`, `aic`, `bic`, `nobs`, `dof`, `dof_residual`). Both semiparametric test structs subtype `StatsAPI.HypothesisTest` and support `StatsAPI.pvalue`, `StatsAPI.nobs`, and [`report`](@ref).

| Type | Fields | Accessors |
|---|---|---|
| [`ARFIMAModel`](@ref)`{T}` | `y::Vector{T}`, `p::Int`, `d::T`, `q::Int`, `c::T`, `phi::Vector{T}`, `theta::Vector{T}`, `sigma2::T`, `d_se::T`, `residuals`, `fitted`, `loglik`, `aic`, `bic`, `method::Symbol`, `converged::Bool`, `iterations::Int`, `dates` | Full `StatsAPI`, `ar_order`, `ma_order`, `diff_order`, `forecast`, `report`, `plot_result` |
| [`GPHResult`](@ref)`{T}` | `d::T`, `se::T`, `tstat::T`, `pval::T`, `m::Int`, `n::Int`, `trim::Int` | `StatsAPI.pvalue`, `StatsAPI.nobs`, `report` |
| [`LocalWhittleResult`](@ref)`{T}` | `d::T`, `se::T`, `tstat::T`, `pval::T`, `m::Int`, `n::Int`, `objective::T` | `StatsAPI.pvalue`, `StatsAPI.nobs`, `report` |
| [`ARIMAForecast`](@ref)`{T}` | `forecast::Vector{T}`, `ci_lower::Vector{T}`, `ci_upper::Vector{T}`, `se::Vector{T}`, `horizon::Int`, `conf_level::T`, `dates` | `point_forecast`, `lower_bound`, `upper_bound`, `forecast_horizon`, `report`, `plot_result` |

## Methodology

### Logit Fractional Reparameterization

[`estimate_arfima`](@ref) maps unconstrained optimization coordinates ``\xi \in \mathbb{R}`` onto the stationary invertible interval ``(-0.5, 0.5)`` via ``d(\xi) = -0.5 + (1 + e^{-\xi})^{-1}``, preventing boundary escapes during L-BFGS optimization. Standard error `d_se` applies the delta-method Jacobian ``\mathrm{d}d/\mathrm{d}\xi = (d + 0.5)(0.5 - d)`` to the numerical Hessian inverse. For `method=:css`, fractional differencing of long series uses the ``O(T \log T)`` FFT convolution algorithm of [jensen_nielsen2014](@cite).

### Durbin-Levinson Exact Gaussian Likelihood

Under `method=:mle`, [`estimate_arfima`](@ref) evaluates the theoretical autocovariance sequence ``\gamma(0), \ldots, \gamma(T - 1)`` from the closed-form Hosking/Sowell hypergeometric formulas [hosking1981](@cite), [sowell1992](@cite) and computes the exact concentrated Gaussian log-likelihood and one-step innovations in ``O(T^2)`` operations via Durbin-Levinson recursion without inverting a dense ``T \times T`` Toeplitz matrix.

### Error Diagnostics

- `ArgumentError`: thrown if `length(y) < 10` in `estimate_arfima` or `< 8` in `test_gph`/`test_local_whittle`, `p < 0` or `q < 0`, `method ∉ (:css, :mle)`, `d0` lies outside `(-0.5, 0.5)`, `trunc_lag < 1`, `trim < 0`, `m` leaves fewer than 2 usable frequencies, or `h < 1`.
- `DataValidationError`: thrown if `y` contains `NaN` or `Inf` values.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [ARIMA Models](@ref arima), [Seasonal ARIMA Models](@ref sarima), [Long-Memory Volatility Models](@ref long_memory_garch), [Spectral Density Estimation](@ref spectral_density), [Univariate Time Series API](@ref api_timeseries).
