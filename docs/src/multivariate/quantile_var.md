# [Quantile Vector Autoregression](@id quantile_var)

Recursive quantile vector autoregressions (QVARs) model the conditional quantile dynamics of multivariate macroeconomic systems, capturing asymmetric downside risk and state-dependent shock transmission across the conditional distribution [koenker_bassett1978, adrian_boyarchenko_giannone2019, chavleishvili_manganelli2024](@cite). This entry documents equation-by-equation interior-point QVAR estimation (`estimate_qvar`) and quantile impulse response analysis (`irf`).

## Syntax

```julia
qvar = estimate_qvar(Y, p, taus=[0.10, 0.50, 0.90]; ordering=1:size(Y, 2),
                     cov_type=:asymptotic, n_boot=199, varnames=nothing,
                     rng=Random.default_rng(), seed=nothing)
qvar = estimate_qvar(d::TimeSeriesData, p, taus=[0.10, 0.50, 0.90]; kwargs...)

qirf = irf(qvar, H; shock=nothing, shock_size=1.0, tau_profile=0.10,
           baseline_tau=0.50, method=:analytical, ci_method=:none, n_boot=199,
           conf_level=0.68, rng=Random.default_rng(), seed=nothing)
```

## Quick Start

```@setup qvar_page
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(20260406)
mp = load_example(:mp_shocks)
us_mp = dropna(mp[:, ["ygap", "infl", "ffr"]])
```

Estimate a 2-lag recursive Quantile VAR at the 10th, 50th, and 90th conditional percentiles on the quarterly US monetary block (`ygap`, `infl`, `ffr`) from [mckay_wolf2023](@citet) and display the estimated quantile system:

```@example qvar_page
qvar_fit = estimate_qvar(us_mp, 2, [0.10, 0.50, 0.90];
                         cov_type=:asymptotic, rng=rng)
report(qvar_fit)
```

## Model Specification

In the recursive structural specification of [chavleishvili_manganelli2024](@citet), each ordered equation ``i = 1, \ldots, n`` models the ``\tau``-th conditional quantile of ``y_{i,t}`` given contemporaneous predecessor variables and ``p`` lags of the full system:

```math
A_0(\tau)\, y_t = c(\tau) + \sum_{\ell=1}^{p} A_\ell(\tau)\, y_{t-\ell} + u_t(\tau), \qquad Q_\tau\!\left(u_{i,t}(\tau) \mid y_{1:(i-1), t},\, \mathcal{F}_{t-1}\right) = 0
```

where:
- ``A_0(\tau) \in \mathbb{R}^{n \times n}`` is unit lower-triangular in `ordering` coordinates, encoding recursive contemporaneous feedback from variables ordered earlier onto variable ``i``,
- ``c(\tau) \in \mathbb{R}^n`` and ``A_1(\tau), \ldots, A_p(\tau) \in \mathbb{R}^{n \times n}`` are quantile-specific structural intercepts and autoregressive lag matrices estimated by minimizing the check-loss objective of [koenker_bassett1978](@citet),
- ``Q_\tau(\cdot \mid \cdot)`` denotes the conditional ``\tau``-quantile operator for ``\tau \in (0, 1)``.

Given a horizon quantile path ``\boldsymbol{\tau} = (\tau_0, \tau_1, \ldots, \tau_{H-1})``, the analytical quantile impulse response propagates a shock of size ``\delta`` to equation ``j`` relative to a `baseline_tau` reference path by iterating the quantile recursion forward:

```math
\mathrm{QIRF}_h(j;\, \boldsymbol{\tau}) = \tilde{y}_h^{(\mathrm{shock})}(\boldsymbol{\tau}) - \tilde{y}_h^{(\mathrm{base})}(\boldsymbol{\tau}), \qquad \tilde{y}_h = A_0(\tau_h)^{-1}\!\left[c(\tau_h) + \sum_{\ell=1}^{p} A_\ell(\tau_h) \tilde{y}_{h-\ell} + \delta \mathbf{1}_{h=0} e_j\right]
```

where:
- ``\tilde{y}_h^{(\mathrm{shock})}`` and ``\tilde{y}_h^{(\mathrm{base})}`` share identical initial conditions and baseline quantiles except for the impact impulse ``\delta e_j`` at ``h = 0``,
- choosing ``\tau_h = 0.10`` evaluates downside growth-at-risk amplification, whereas ``\tau_h = 0.50`` recovers median transmission.

## Empirical Usage

### Asymmetric Coefficient Profiles

Inspecting `qvar_fit` across ``\tau \in \{0.10, 0.50, 0.90\}`` reveals how autoregressive persistence and contemporaneous pass-through vary between economic downturns (lower tail) and expansions (upper tail).

![Quantile VAR coefficient profiles across quantile levels](../assets/plots/qvar_coefficients.svg)
![Quantile VAR coefficient profiles across quantile levels (dark)](../assets/plots/qvar_coefficients_dark.svg)

### Downside Tail Impulse Responses

Evaluating a contractionary federal funds rate shock (`shock=3`) along the 10th-percentile downside profile (`tau_profile=0.10`) with bootstrap uncertainty quantifies how monetary tightening shifts left-tail output risk:

```@example qvar_page
qirf_tail = irf(qvar_fit, 8; shock=3, shock_size=1.0, tau_profile=0.10,
                baseline_tau=0.50, method=:analytical,
                ci_method=:bootstrap, n_boot=50, conf_level=0.68, rng=rng)
report(qirf_tail)
```

### Median Baseline Comparison

Comparing the downside-tail response against the median transmission path (`tau_profile=0.50`) isolates tail asymmetry from average linear VAR dynamics:

```@example qvar_page
qirf_med = irf(qvar_fit, 8; shock=3, shock_size=1.0, tau_profile=0.50,
               baseline_tau=0.50, method=:analytical,
               ci_method=:none, rng=rng)
report(qirf_med)
```

When transmission is nonlinear across states, the left-tail output-gap decline at ``\tau = 0.10`` differs markedly in magnitude and persistence from the median response at ``\tau = 0.50``, complementing quantile factor growth-at-risk analysis [adrian_boyarchenko_giannone2019](@cite).

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `ordering` | `AbstractVector{<:Integer}` | `1:size(Y, 2)` | Recursive causal permutation defining the lower-triangular structure of ``A_0(\tau)``. |
| `cov_type` | `Symbol` | `:asymptotic` | Standard error estimator in `estimate_qvar` (`:asymptotic` Powell kernel sandwich, `:bootstrap` moving-block bootstrap, or `:none`). |
| `n_boot` | `Int` | `199` | Bootstrap replications in `estimate_qvar` (`cov_type=:bootstrap`) and `irf` (`ci_method=:bootstrap`). |
| `varnames` | `Union{Nothing,AbstractVector{<:AbstractString}}` | `nothing` | Optional variable names (inherited from `TimeSeriesData`). |
| `shock` | `Union{Int,Nothing}` | `nothing` | Structural shock index in `irf` (`nothing` computes responses for all `n` shocks). |
| `shock_size` | `Real` | `1.0` | Shock impulse magnitude in units of the recursive innovation. |
| `tau_profile` | `Union{Real,AbstractVector{<:Real}}` | `0.10` | Constant or horizon-varying target quantile path ``(\tau_0, \ldots, \tau_{H-1})`` for `irf`. |
| `baseline_tau` | `Real` | `0.50` | Reference quantile for steady-state initial conditions and horizon padding in `irf`. |
| `method` | `Symbol` | `:analytical` | Quantile IRF propagation method (`:analytical` deterministic recursion or `:simulation` paired Monte Carlo paths). |
| `ci_method` | `Symbol` | `:none` | Confidence band estimator in `irf(::QuantileVARModel)` (`:none` or `:bootstrap`). |
| `conf_level` | `Real` | `0.68` | Confidence interval coverage probability (`DEFAULT_CI_MACRO`). |
| `rng` | `AbstractRNG` | `Random.default_rng()` | Random number generator for bootstrap and simulation draws. |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional integer seed stored in `manifest` for reproducible draws. |

## Stored Results

| Result Type | Key Fields | Accessors and Verbs |
|---|---|---|
| `QuantileVARModel{T}` | `A0_list`, `B_list`, `resid_list`, `se_list`, `taus`, `ordering`, `Y`, `p`, `varnames`, `manifest` | `coef`, `stderror`, `vcov`, `confint`, `residuals`, `nvars`, `nlags`, `ncoefs`, `effective_nobs`, `varnames`, `irf`, `report`, `plot_result` |
| `QuantileImpulseResponse{T}` | `values`, `ci_lower`, `ci_upper`, `horizon`, `tau_profile`, `baseline_tau`, `shock_size`, `method`, `ci_type`, `conf_level`, `variables`, `shocks` | `point_estimate`, `has_uncertainty`, `uncertainty_bounds`, `report`, `plot_result` |

## Methodology

### Interior-Point Check-Loss Estimation

Each recursive equation ``i`` at quantile ``\tau`` minimizes the piecewise-linear check loss ``\sum_{t=p+1}^T \rho_\tau(y_{i,t} - z_{i,t}' \theta_i(\tau))`` via a primal-dual interior-point linear program. Asymptotic standard errors (`cov_type=:asymptotic`) use the Powell kernel sandwich estimator for conditional residual density at zero, whereas `cov_type=:bootstrap` resamples contiguous blocks to preserve serial dependence. When `irf` requests a quantile level in `tau_profile` lying between estimated grid points in `qvar.taus`, `(A_0(\tau), B(\tau))` are linearly interpolated across sorted fitted quantiles [chavleishvili_manganelli2024](@cite).

### Error Diagnostics

- Quantile levels outside ``(0, 1)``, empty `taus`, non-permutation `ordering`, non-finite observations, or insufficient sample length `T <= p + n * p + 1` throw `ArgumentError`.
- Invalid `cov_type`, `method`, or `ci_method` symbols, non-positive `H < 1`, or `shock` indices outside `1:n` throw `ArgumentError`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Reduced-Form Vector Autoregression](@ref var), [Quantile Factor Models](@ref quantile_factors), [Quantile Regression](@ref quantile_regression), [Impulse Response Analysis](@ref impulse_responses), [Multivariate Time Series API](@ref api_multivariate).
