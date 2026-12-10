# [Mixed-Frequency BVAR Nowcasting](@id nowcast_bvar)

Mixed-Frequency Bayesian Vector Autoregression nowcasting combines a large monthly-frequency Bayesian VAR with empirical-Bayes marginal-likelihood hyperparameter selection and a missing-data companion-form Kalman smoother to forecast low-frequency quarterly targets alongside asynchronous monthly indicators [cimadomo2022](@cite), [giannone_lenza_primiceri2015](@cite). In `MacroEconometricModels.jl`, [`estimate_nowcast_bvar`](@ref) supports both the conjugate GLP Normal-Inverse-Wishart dummy-observation prior (`prior=:conjugate`) and the fixed-covariance Litterman prior (`prior=:litterman`, [litterman1986](@cite)), dispatching uniformly to [`nowcast`](@ref), [`forecast`](@ref), and [`nowcast_news`](@ref).

## Syntax

```julia
# Mixed-frequency Large BVAR (first nM cols monthly, last nQ cols quarterly)
m_bvar = estimate_nowcast_bvar(Y, nM, nQ;
                               lags=5, tol=nothing, max_iter=nothing,
                               lambda0=0.2, theta0=1.0, miu0=1.0, alpha0=2.0,
                               prior=:conjugate, theta_cross0=nothing,
                               dates=nothing)

# Current-quarter nowcast and multi-step monthly forecast
nc     = nowcast(m_bvar; target_var=nothing)
fc     = forecast(m_bvar, h; target_var=nothing)
```

## Quick Start

```@setup nc_bvar
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(202633)

# Construct a demean-standardized persistent macro growth panel (4 monthly indicators + 1 target)
# with spectral radius 0.95 and a realistic two-quarter real-time ragged edge
Y_mf = let T_m = 120
    B1 = 0.55 * Matrix{Float64}(I, 5, 5) .+ 0.08 * ones(5, 5)
    Y_obs = zeros(T_m, 5)
    for t in 2:T_m
        Y_obs[t, :] = B1 * Y_obs[t - 1, :] + 0.20 * randn(rng, 5)
    end
    Y_obs[(end - 5):end, end] .= NaN
    Y_obs[(end - 1):end, 4] .= NaN
    Y_obs[end, 3] = NaN
    Y_obs
end
```

Estimate a mixed-frequency Large BVAR on demean-standardized growth indicators and target GDP growth with empirical-Bayes GLP conjugate prior optimization across 4 monthly indicators and 1 quarterly target:

```@example nc_bvar
m_bvar = estimate_nowcast_bvar(Y_mf, 4, 1; lags=2, prior=:conjugate,
                               max_iter=1000, tol=1e-4)
report(m_bvar)
```

Extract the current-quarter nowcast and next-quarter forecast from the smoothed companion state:

```@example nc_bvar
nc_bvar = nowcast(m_bvar)
report(nc_bvar)
```

## Model Specification

Let ``y_t \in \mathbb{R}^{N}`` stack ``n_M`` monthly indicators and ``n_Q`` quarterly series (with `NaN` in non-quarter months and along the ragged edge) inside a monthly VAR(``p``) with Minnesota, sum-of-coefficients, and co-persistence dummy-observation priors [cimadomo2022](@cite), [giannone_lenza_primiceri2015](@cite):

```math
y_t = c + \sum_{\ell=1}^{p} B_\ell y_{t-\ell} + u_t, \qquad
u_t \sim \mathcal{N}(0, \Sigma), \qquad
\operatorname{vec}(B) \mid \Sigma \sim \mathcal{N}\!\bigl(\operatorname{vec}(B_0),\, \Sigma \otimes \Omega(\psi)\bigr)
```

where:
- ``\psi = (\lambda, \theta, \mu, \alpha)`` collects the overall shrinkage tightness ``\lambda``, lag-decay exponent ``\theta``, sum-of-coefficients weight ``\mu``, and co-persistence dummy-initial-observation weight ``\alpha``,
- under `prior=:conjugate`, the Normal-Inverse-Wishart structure integrates out both ``B`` and ``\Sigma`` analytically so marginal likelihood maximization selects ``\psi`` via empirical Bayes [giannone_lenza_primiceri2015](@cite),
- under `prior=:litterman` ([litterman1986](@cite)), ``\Sigma`` is fixed at ``\mathrm{diag}(\hat{\sigma}_1^2, \dots, \hat{\sigma}_N^2)``, admitting an independent cross-variable relative tightness hyperparameter ``\theta_{\text{cross}}`` (`theta_cross0`) that shrinks cross-equation lags separately from own lags [kadiyala_karlsson1997](@cite).

Once the posterior mode ``(\hat{B}, \hat{\Sigma})`` is obtained at the optimal hyperparameters, the monthly VAR is cast into companion state-space form and passed through the missing-data Kalman smoother [durbin_koopman2012](@cite) to fill non-quarter months and asynchronous ragged-edge entries in `X_sm`.

## Empirical Usage

### Conjugate GLP Empirical-Bayes Prior

Under `prior=:conjugate`, Nelder–Mead optimization over ``\log \psi \in [-5, 5]^4`` maximizes the closed-form log marginal likelihood. Because dummy-observation conjugacy implies ``\mathrm{Var}(\operatorname{vec}(B)) = \Sigma \otimes (X_d' X_d)^{-1}``, own-versus-cross prior standard deviation ratios are tied to ``\sqrt{\Sigma_{mm} / \Sigma_{jj}}`` and `theta_cross0` is excluded by design.

```@example nc_bvar
fc_bvar = forecast(m_bvar, 6; target_var=5)
report(fc_bvar)
```

### Non-Conjugate Litterman Prior with Cross-Variable Shrinkage

When panel cross-dynamics are weaker than own-lag persistence, switching to `prior=:litterman` unlocks a fifth hyperparameter `theta_cross0` governing relative cross-variable tightness. Because `:conjugate` integrates out ``\Sigma`` while `:litterman` holds ``\Sigma`` fixed, marginal log-likelihood values (`loglik`) are comparable across lag orders within the same prior family rather than across priors [kadiyala_karlsson1997](@cite).

```@example nc_bvar
m_lit = estimate_nowcast_bvar(Y_mf, 4, 1;
                              lags=2, prior=:litterman, theta_cross0=0.5,
                              max_iter=2000, tol=1e-4)
report(m_lit)
```

```@example nc_bvar
report(nowcast(m_lit))
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `lags` | `Int` | `5` | Monthly VAR lag order ``p``. |
| `tol` | `Union{Nothing,Real}` | `nothing` | Nelder–Mead optimization tolerance (`nothing` defaults to `1e-6`). |
| `max_iter` | `Union{Int,Nothing}` | `nothing` | Maximum Nelder–Mead iterations (`nothing` defaults to `200` for `:conjugate` and `2000` for `:litterman`). |
| `lambda0` | `Real` | `0.2` | Initial overall Minnesota tightness hyperparameter. |
| `theta0` | `Real` | `1.0` | Initial lag-decay exponent (larger values shrink distant lags more strongly). |
| `miu0` | `Real` | `1.0` | Initial sum-of-coefficients prior weight. |
| `alpha0` | `Real` | `2.0` | Initial co-persistence (dummy-initial-observation) prior weight. |
| `prior` | `Symbol` | `:conjugate` | Prior family: `:conjugate` (GLP Normal-Inverse-Wishart) or `:litterman` (fixed diagonal ``\Sigma``). |
| `theta_cross0` | `Union{Real,Nothing}` | `nothing` | Initial cross-variable relative tightness (`:litterman` only; passing under `:conjugate` throws). |
| `dates` | `Union{Nothing,Vector{String}}` | `nothing` | Optional observation date labels attached to the result. |
| `target_var` | `Union{Int,Nothing}` | `nothing` | Target column index in `nowcast` (last column if `nothing`) and `forecast` (all columns if `nothing`). |

## Stored Results

| Result Type | Key Fields | Accessors and Post-Estimation Verbs |
|---|---|---|
| `NowcastBVAR{T}` | `X_sm`, `beta`, `sigma`, `lambda`, `theta`, `miu`, `alpha`, `theta_cross`, `prior`, `lags`, `loglik`, `nM`, `nQ`, `data`, `converged`, `dates` | `report`, `nowcast`, `forecast`, `nowcast_news`, `predict`, `loglikelihood`, `nobs`, `save_model` |
| `NowcastResult{T}` | `model`, `X_sm`, `target_index`, `nowcast`, `forecast`, `method`, `dates` | `report`, `plot_result`, `save_model` |
| `NowcastForecast{T}` | `values`, `h`, `target_var`, `varnames` | `report`, `point_forecast`, `lower_bound`, `upper_bound`, `forecast_horizon` |

## Methodology

Hyperparameter optimization transforms positive hyperparameters onto ``\log`` coordinates constrained to ``[-5, 5]`` so Nelder–Mead searches smoothly over ``[\exp(-5), \exp(5)]``. The `converged` flag verifies that the optimizer achieved an interior optimum away from the box boundary; hitting the boundary signals that the marginal likelihood continued rising monotonically toward degenerate shrinkage and prints a diagnostic note in `report(m_bvar)` [giannone_lenza_primiceri2015](@cite).

Given posterior mode matrices ``\hat{B}`` and ``\hat{\Sigma}``, the companion-form state vector ``s_t = [y_t', y_{t-1}', \dots, y_{t-p+1}']'`` is smoothed across the full sample including ragged-edge `NaN` entries via the missing-data Rauch–Tung–Striebel smoother [durbin_koopman2012](@cite), preserving all observed cells in `X_sm` and updating unobserved cells using full cross-variable correlations [cimadomo2022](@cite).

### Error Diagnostics

- `ArgumentError`: thrown when `nM + nQ != size(Y, 2)`, `lags < 1`, `prior` is neither `:conjugate` nor `:litterman`, `theta_cross0 !== nothing` is passed under `prior=:conjugate`, or `h < 1` in `forecast`.
- Boundary-truncation banner: displayed by `report(m_bvar)` whenever `!m_bvar.converged` because a hyperparameter reached ``\exp(\pm 5)``.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Dynamic Factor Nowcasting](@ref nowcast_dfm), [Bridge Equation Nowcasting](@ref nowcast_bridge), [Nowcast News Decomposition](@ref nowcast_news), [Bayesian VAR](@ref bvar), [Mixed-Frequency VAR](@ref mf_var), [Multivariate Time Series API](@ref api_multivariate).
