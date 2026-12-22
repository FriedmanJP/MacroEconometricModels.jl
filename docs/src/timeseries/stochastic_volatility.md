# [Stochastic Volatility Models](@id stochastic_volatility)

Bayesian stochastic volatility models (`estimate_sv`) treat log-conditional variance as an unobserved autoregressive latent state driven by its own innovation process, decoupling volatility shocks from past return realizations. This page documents Gaussian, leverage-augmented, and Student-``t`` stochastic volatility estimation via the Kim–Shephard–Chib Gibbs sampler alongside posterior predictive variance forecasting (`forecast`).

```@setup svgrp
using MacroEconometricModels, Random, Statistics

# Pre-pandemic quarterly US GDP deflator inflation changes, 1960Q3–2019Q4 (FRED-QD GDPCTPI)
qd = load_example(:fred_qd)
qd_p = qd["1960Q1" => "2019Q4", ["GDPCTPI"]]
pi_q = 400.0 .* diff(log.(qd_p[:, 1]))    # Annualized q/q inflation (%, 239 obs.)
dpi  = diff(pi_q)                          # Inflation changes (238 obs.)
dpi_dts = dates(qd_p)[3:end]
```

## Syntax

```julia
# Bayesian stochastic volatility (Gaussian, Student-t, and leverage variants)
sv = estimate_sv(y; n_draws=2000, burnin=1000, dist=:normal, leverage=false,
                 quantiles=DEFAULT_QUANTILES_MACRO, dates=nothing,
                 seed=nothing, rng=Random.default_rng())

# Posterior predictive variance forecast
fc = forecast(sv, h; conf_level=DEFAULT_CI_MACRO,
              rng=Random.default_rng(), seed=nothing)

# Residual asymmetry diagnostic
sb = test_sign_bias(sv)
```

`estimate_sv` also accepts a single-column `TimeSeriesData` container directly.

## Quick Start

Estimate a canonical Gaussian stochastic volatility model on pre-pandemic postwar US quarterly GDP deflator inflation changes (`1960Q3–2019Q4`) from FRED-QD [mccracken_ng2020](@cite)—a zero-mean innovation proxy capturing the Great Inflation volatility surge and the Great Moderation—and print the posterior parameter summary:

```@example svgrp
sv_norm = estimate_sv(dpi; n_draws=26000, burnin=3000, dates=dpi_dts, rng=Xoshiro(101))
report(sv_norm)
```

Generate a six-step-ahead posterior predictive conditional variance forecast with 68% credible intervals:

```@example svgrp
fc_sv = forecast(sv_norm, 6; rng=Xoshiro(102))
report(fc_sv)
```

## Model Specification

In the discrete-time stochastic volatility model of [taylor1986](@citet), conditional variance evolves stochastically through a latent AR(1) log-variance process ``h_t = \ln \sigma_t^2``:

```math
\begin{aligned}
y_t &= \exp(h_t / 2)\, \varepsilon_t \\
h_t &= \mu + \phi\,(h_{t-1} - \mu) + \rho \sigma_\eta z_{t-1} + \sigma_\eta \sqrt{1 - \rho^2}\, \eta_t, \qquad \eta_t \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1)
\end{aligned}
```

where:
- ``h_t`` is the unobserved log-variance state initialized from its stationary distribution ``h_1 \sim \mathcal{N}(\mu, \sigma_\eta^2 / (1 - \phi^2))``
- ``\mu \in \mathbb{R}`` is the unconditional mean of log-variance, implying unconditional level ``\exp(\mu)``
- ``\phi \in (-1, 1)`` is the volatility persistence parameter governing the decay of log-variance shocks
- ``\sigma_\eta > 0`` is the volatility-of-volatility scale governing how rapidly latent variance fluctuates
- ``\rho \in (-1, 1)`` is the return–volatility leverage correlation estimated when `leverage=true` (fixed at ``\rho = 0`` when `leverage=false`), with standardized return ``z_{t-1} = y_{t-1} \exp(-h_{t-1}/2)``
- ``\varepsilon_t`` is either standard normal (`dist=:normal`) or Student-``t`` (`dist=:student_t`) represented via Gamma scale mixtures ``\varepsilon_t = \tilde{\varepsilon}_t / \sqrt{\lambda_t}`` with ``\lambda_t \sim \operatorname{Gamma}(\nu/2, \nu/2)`` and ``\tilde{\varepsilon}_t \sim \mathcal{N}(0, 1)``

## Empirical Usage

### Student-t Innovations with Leverage

Macroeconomic and financial innovation series frequently exhibit both heavy tails (for instance, the 1973–1981 oil shocks and disinflation) and correlation between lagged shocks and subsequent volatility. Enabling `dist=:student_t` augments each Gibbs sweep with scale-mixture variables ``\lambda_{1:T}`` and a Metropolis–Hastings update for degrees of freedom ``\nu > 2``, while `leverage=true` activates the correlated-innovation state equation:

```@example svgrp
sv_t = estimate_sv(dpi; n_draws=24000, burnin=3000, dist=:student_t,
                   leverage=true, dates=dpi_dts, rng=Xoshiro(103))
report(sv_t)
```

Comparing `sv_norm` and `sv_t` shows how Student-``t`` innovations absorb isolated inflation jumps without forcing the latent volatility state ``h_t`` to spike sharply, moderating the estimated volatility-of-volatility ``\hat{\sigma}_\eta``.

### Residual Diagnostics

The `conf_level` keyword of `report` adjusts the displayed parameter credible intervals on demand without re-running MCMC, and `test_sign_bias` [engle_ng1993](@cite) evaluates standardized residuals ``y_t / \sqrt{\bar{\sigma}_t^2}`` for unmodeled asymmetric news effects:

```@example svgrp
report(sv_norm; conf_level=0.90)
```

```@example svgrp
sb_sv = test_sign_bias(sv_norm)
report(sb_sv)
```

Visualizing the smoothed posterior mean volatility path and credible band:

```julia
plot_result(sv_norm)
```

![Stochastic volatility posterior mean and credible band](../assets/plots/model_sv.svg)
![Stochastic volatility posterior mean and credible band (dark)](../assets/plots/model_sv_dark.svg)

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `n_draws` | `Int` | `2000` | Number of post-burn-in MCMC draws retained in the posterior sample |
| `burnin` | `Int` | `1000` | Number of initial Gibbs iterations discarded prior to storage |
| `dist` | `Symbol` | `:normal` | Return innovation distribution: `:normal` or `:student_t` |
| `leverage` | `Bool` | `false` | Estimate return–volatility innovation correlation ``\rho \in (-1, 1)`` |
| `quantiles` | `Vector{<:Real}` | `DEFAULT_QUANTILES_MACRO` | Posterior quantile levels (`[0.16, 0.5, 0.84]`) stored in `volatility_quantiles` |
| `conf_level` | `Real` | `DEFAULT_CI_MACRO` | Credible band coverage (`0.68`) in `forecast` and `report` |
| `dates` | `Union{Nothing,AbstractVector}` | `nothing` | Optional calendar date labels matching `length(y)` (populated automatically for `TimeSeriesData`) |
| `repro` | `Bool` | `false` | Append reproducibility manifest footer in `report` when `seed` was supplied |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional integer seed recorded in `manifest` for exact `reproduce(sv)` replay |
| `rng` | `AbstractRNG` | `Random.default_rng()` | Random number generator for Gibbs sampling and predictive simulation |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `SVModel{T}` | `y`, `h_draws` (``n_{\text{draws}} \times T``), `mu_post`, `phi_post`, `sigma_eta_post`, `volatility_mean`, `volatility_quantiles`, `quantile_levels`, `dist`, `leverage`, `n_samples`, `rho_post`, `nu_post`, `dates`, `manifest` | `report`, `coef`, `stderror`, `predict`, `residuals`, `nobs`, `persistence` (`== mean(phi_post)`), `unconditional_variance` (`== exp(μ̄ + σ̄_η² / (2(1 - φ̄²)))`), `test_sign_bias`, `forecast`, `plot_result`, `reproduce` |
| `VolatilityForecast{T}` | `forecast`, `ci_lower`, `ci_upper`, `se`, `horizon`, `conf_level`, `model_type` (`:sv`) | `report`, `point_forecast`, `point_estimate`, `uncertainty_bounds`, `plot_result` |

## Methodology

### Kim–Shephard–Chib Gibbs Sampler

Squaring and log-transforming the observation equation yields a linear non-Gaussian state-space representation [kim_shephard_chib1998](@cite):

```math
y_t^* = \ln\bigl(y_t^2 + c\bigr) = h_t + \xi_t, \qquad \xi_t \approx \sum_{k=1}^{10} p_k \, \mathcal{N}(m_k, v_k^2)
```

where:
- ``c = 10^{-5}`` is the offset constant preventing numerical underflow at near-zero returns
- ``\xi_t = \ln \varepsilon_t^2`` follows a ``\ln \chi_1^2`` distribution approximated by the 10-component normal mixture ``\{(p_k, m_k, v_k^2)\}_{k=1}^{10}`` of [omori2007](@cite)
- Conditional on discrete component indicators ``s_{1:T} \in \{1, \dots, 10\}^T``, the observation equation is conditionally linear and Gaussian

Each MCMC iteration cycles through five blocks:
1. Sample mixture indicators ``s_t \mid h_t, y_t^*`` independently from their 10-category discrete full conditionals.
2. Draw the entire latent log-volatility trajectory ``h_{1:T} \mid y_{1:T}^*, s_{1:T}, \mu, \phi, \sigma_\eta`` jointly via Forward-Filtering Backward-Sampling (FFBS).
3. Update ``\sigma_\eta^2`` from its conjugate Inverse-Gamma posterior under prior ``\operatorname{IG}(2.5, 0.025)``, and update ``(\mu, \phi)`` jointly by random-walk Metropolis–Hastings on ``(\mu, \operatorname{logit}((\phi+1)/2))`` under priors ``\mu \sim \mathcal{N}(0, 10^2)`` and ``(\phi + 1)/2 \sim \operatorname{Beta}(20, 1.5)``.
4. When `leverage=true`, update ``\rho`` via random-walk Metropolis–Hastings on ``\operatorname{atanh}(\rho)`` under a uniform prior on ``(-1, 1)``.
5. When `dist=:student_t`, draw scale mixtures ``\lambda_t`` from their conjugate Gamma full conditionals and update ``\nu > 2`` via log-normal Metropolis–Hastings under an ``\operatorname{Exponential}(0.1)`` prior truncated to ``(2, \infty)``.

After burn-in, `estimate_sv` runs split-``\hat{R}`` and effective sample size diagnostics on ``(\mu, \phi, \sigma_\eta)`` to verify chain convergence. Posterior predictive forecasts iterate ``h_{T+k}^{(s)} = \mu^{(s)} + \phi^{(s)}(h_{T+k-1}^{(s)} - \mu^{(s)}) + \sigma_\eta^{(s)} \eta_{T+k}^{(s)}`` forward from every stored draw ``s`` and summarize ``\exp(h_{T+k}^{(s)})``.

### Error Diagnostics

- `ArgumentError` / `DataValidationError`: raised when `y` contains `NaN`/`Inf`, has fewer than 20 observations, `dist` is not `:normal` or `:student_t`, `quantiles` are outside `(0, 1)`, `h < 1` in `forecast`, or `test_nyblom` is called on a Bayesian `SVModel` (which has no frequentist MLE score matrix).
- Convergence warnings: emitted automatically if split-``\hat{R}`` exceeds threshold or effective sample size is low across retained draws; increase `n_draws` and `burnin` when modeling persistent or short return samples.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Standard GARCH Models](@ref arch_garch), [Asymmetric GARCH Models](@ref asymmetric_garch), [Long-Memory Volatility Models](@ref long_memory_garch), [GARCH-MIDAS Models](@ref garch_midas), [Macroeconomic Benchmark Datasets](@ref macroeconomic_datasets), [Reproducibility Provenance](@ref reproducibility_provenance), [Univariate Time Series API](@ref api_timeseries).
