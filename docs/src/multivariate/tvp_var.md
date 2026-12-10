# [Time-Varying Parameter VAR](@id tvp_var)

Time-varying parameter vector autoregressions with stochastic volatility (TVP-VAR-SV) allow both autoregressive transmission coefficients and innovation covariance matrices to drift gradually across macroeconomic regimes [kim_shephard_chib1998, korobilis_schroder2025](@cite). This entry documents Gibbs state-space estimation (`estimate_tvpvar`), posterior stochastic volatility extraction (`volatility_path`), and date-specific structural impulse response analysis (`irf`).

## Syntax

```julia
tvp = estimate_tvpvar(Y, p; tvp=true, sv=true, n_draws=2000, burnin=1000, thin=1,
                      n_train=0, k_Q=0.01, k_S=0.1, k_W=0.01,
                      varnames=String[], seed=nothing, rng=Random.default_rng())
tvp = estimate_tvpvar(d::TimeSeriesData, p; kwargs...)

vol_mean, vol_q = volatility_path(tvp; quantiles=[0.16, 0.5, 0.84])
tvp_irf         = irf(tvp, horizon; t=tvp.T_eff, n_draws=500,
                      quantiles=[0.16, 0.5, 0.84], stationary_only=true)
```

## Quick Start

```@setup tvpvar_page
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(20260404)
mp = load_example(:mp_shocks)
us_tvp = dropna(mp[:, ["infl", "ffr"]])[105:156, :]
```

Estimate a 1-lag drifting-coefficient TVP-VAR (`tvp=true, sv=false`) on quarterly US GDP-deflator inflation and the federal funds rate during the Great Moderation (1986Q1–1998Q4) from [mckay_wolf2023](@citet) and display the posterior summary:

```@example tvpvar_page
tvp_post = estimate_tvpvar(us_tvp, 1; tvp=true, sv=false,
                           n_draws=4200, burnin=500, thin=1,
                           n_train=20, k_Q=0.08, k_S=0.15, rng=Xoshiro(11))
report(tvp_post)
```

## Model Specification

The random-walk TVP-VAR-SV specifies time-varying reduced-form slopes ``B_t``, contemporaneous lower-triangular interactions ``A_t``, and stochastic log-volatilities ``h_{i,t} = \log \sigma_{i,t}^2`` evolving as independent Gaussian random walks [kim_shephard_chib1998, korobilis_schroder2025](@cite):

```math
y_t = X_t' B_t + A_t^{-1} \Sigma_t \varepsilon_t, \qquad B_t = B_{t-1} + \nu_t, \qquad a_t = a_{t-1} + \zeta_t, \qquad h_{i,t} = h_{i,t-1} + \eta_{i,t}
```

where:
- ``y_t \in \mathbb{R}^n`` is the vector of endogenous observables and ``X_t = I_n \otimes [1, y_{t-1}', \ldots, y_{t-p}']'`` stacks the per-equation regressors,
- ``B_t \in \mathbb{R}^{n(1+np)}`` evolves with state-innovation covariance ``\nu_t \sim \mathcal{N}(0, Q)`` whose inverse-Wishart prior is scaled by ``k_Q^2`` relative to training-sample OLS variance,
- ``A_t`` is unit lower-triangular with free below-diagonal elements ``a_t`` evolving with block-diagonal covariance ``\zeta_t \sim \mathcal{N}(0, S)`` scaled by ``k_S^2``,
- ``\Sigma_t = \operatorname{diag}(\exp(h_{1,t}/2), \ldots, \exp(h_{n,t}/2))`` carries shock volatilities driven by ``\eta_{i,t} \sim \mathcal{N}(0, W_i)`` scaled by ``k_W^2``, and ``\varepsilon_t \sim \mathcal{N}(0, I_n)``.

Setting `tvp=false` freezes ``(B_t, A_t)`` at constant values while retaining time-varying shock variances ``\Sigma_t``, nesting a constant-coefficient stochastic-volatility Bayesian VAR (`SV-BVAR`).

## Empirical Usage

### Stochastic Volatility Evolution

Estimating the companion stochastic-volatility BVAR (`tvp=false, sv=true`) isolates time-varying shock variances during the Great Moderation from drifting systematic coefficients (setting both `tvp=true` and `sv=true` enables the full joint TVP-VAR-SV specification):

```@example tvpvar_page
sv_bvar = estimate_tvpvar(us_tvp, 1; tvp=false, sv=true,
                          n_draws=5500, burnin=800, thin=1,
                          n_train=20, k_W=0.15, rng=Xoshiro(22))
report(sv_bvar)
```

![TVP-VAR posterior stochastic volatility paths](../assets/plots/tvpvar_volatility.svg)
![TVP-VAR posterior stochastic volatility paths (dark)](../assets/plots/tvpvar_volatility_dark.svg)

Calling `volatility_path(sv_bvar)` returns the posterior mean ``T_{\mathrm{eff}} \times n`` matrix of shock standard deviations ``\sigma_{i,t} = \exp(h_{i,t}/2)`` alongside the ``T_{\mathrm{eff}} \times n \times n_q`` credible-band array.

### Date-Specific Structural Impulse Responses

At any effective date ``t \in \{1, \ldots, T_{\mathrm{eff}}\}``, each posterior draw defines a local companion matrix from ``B_t`` and a local recursive structural impact matrix ``A_t^{-1} \Sigma_t``. Evaluating `irf(tvp_post, H; t=...)` at an early high-volatility regime versus the end of the sample contrasts policy transmission across monetary eras:

```@example tvpvar_page
irf_early = irf(tvp_post, 8; t=10, n_draws=200, stationary_only=true)
report(irf_early)
```

```@example tvpvar_page
irf_late = irf(tvp_post, 8; t=tvp_post.T_eff, n_draws=200, stationary_only=true)
report(irf_late)
```

Setting `stationary_only=true` (the default) screens out locally explosive posterior draws at date ``t`` so multi-horizon credible intervals remain bounded and economically interpretable.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `tvp` | `Bool` | `true` | Allow VAR coefficients ``B_t`` and contemporaneous parameters ``A_t`` to evolve over time (`false` fits a constant-coefficient SV-BVAR). |
| `sv` | `Bool` | `true` | Enable stochastic volatility ``\Sigma_t`` (`false` fixes innovation variances constant over time). |
| `n_draws` | `Int` | `2000` | Retained posterior Gibbs draws in `estimate_tvpvar` (`500` in `irf(::TVPVARPosterior)`). |
| `burnin` | `Int` | `1000` | Initial Gibbs iterations discarded before collecting posterior samples. |
| `thin` | `Int` | `1` | Gibbs thinning interval (`1` retains every post-burn-in draw). |
| `n_train` | `Int` | `0` | Leading training-sample length calibrating initial-state priors (`0` selects ``\max(4p + n + 2, \lfloor T/4 \rfloor)``). |
| `k_Q` | `Real` | `0.01` | Prior scale multiplier on coefficient state-innovation covariance ``Q``. |
| `k_S` | `Real` | `0.1` | Prior scale multiplier on contemporaneous ``A_t`` state-innovation covariance ``S``. |
| `k_W` | `Real` | `0.01` | Prior scale multiplier on log-volatility innovation variances ``W_i``. |
| `varnames` | `Vector{String}` | `String[]` | Optional variable names (empty defaults to `["y1", ..., "yn"]`; inherited from `TimeSeriesData`). |
| `t` | `Int` | `post.T_eff` | Effective date index ``t \in 1:T_{\mathrm{eff}}`` for date-specific `irf`. |
| `quantiles` | `Vector{<:Real}` | `[0.16, 0.5, 0.84]` | Credible band quantiles in `volatility_path` and `irf` (`DEFAULT_QUANTILES_MACRO`). |
| `stationary_only` | `Bool` | `true` | Discard posterior draws whose local companion matrix at date ``t`` has spectral radius ``\ge 1``. |
| `rng` | `AbstractRNG` | `Random.default_rng()` | Random number generator for Gibbs sampling. |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional integer seed stored in `manifest` for reproducible draws. |

## Stored Results

| Result Type | Key Fields | Accessors and Verbs |
|---|---|---|
| `TVPVARPosterior{T}` | `B_draws`, `A_draws`, `H_draws`, `Q_draws`, `S_draws`, `W_draws`, `Y`, `p`, `n`, `T_eff`, `n_train`, `tvp`, `sv`, `varnames`, `manifest` | `n_draws`, `volatility_path`, `irf`, `report`, `plot_result` |
| `BayesianImpulseResponse{T}` | `point_estimate`, `quantiles`, `quantile_levels`, `horizon`, `variables`, `shocks` | `point_estimate`, `has_uncertainty`, `uncertainty_bounds`, `report`, `plot_result` |

## Methodology

### Corrected Gibbs State-Space Sampler

`estimate_tvpvar` calibrates initial-state priors from an OLS estimate over the leading `n_train` observations, then iterates five conditional blocks:
1. Forward-filtering backward-sampling (FFBS) of ``B_{1:T_{\mathrm{eff}}}`` with positive-definite stabilization.
2. Equation-by-equation FFBS of the free lower-triangular rows of ``A_{1:T_{\mathrm{eff}}}``.
3. Indicator-first sampling of the 10-component Gaussian mixture indicators approximating ``\log \chi_1^2`` innovations [kim_shephard_chib1998](@cite), preserving exact target invariance before updating the log-volatility states.
4. Univariate FFBS of each log-volatility path ``h_{i,1:T_{\mathrm{eff}}}``.
5. Conjugate inverse-Wishart and inverse-Gamma updates of ``(Q, S, W)``.

### Error Diagnostics

- Fewer than two variables (`n < 2`), lag order `p < 1`, non-positive `n_draws`, negative `burnin`, `thin < 1`, or insufficient post-training observations throw `ArgumentError`.
- Requesting date `t` outside `1:tvp.T_eff` or `horizon < 1` in `irf` throws `ArgumentError`.
- If every retained posterior draw at date ``t`` is explosive under `stationary_only=true`, `irf` throws `ConvergenceError`; inspect prior tightness `k_Q` or increase `n_train` to stabilize the initial state.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Bayesian Vector Autoregression](@ref bvar), [Mixed-Frequency Bayesian VAR](@ref mf_var), [Heteroskedasticity-Based SVAR](@ref svar_heteroskedastic), [Impulse Response Analysis](@ref impulse_responses), [Multivariate Time Series API](@ref api_multivariate).
