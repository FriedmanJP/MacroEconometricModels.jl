# [Heteroskedasticity-Based SVAR](@id svar_heteroskedastic)

Heteroskedasticity-based structural VAR identification exploits independent changes in structural shock variances across volatility regimes, GARCH dynamics, smooth transitions, or stochastic volatility to point-identify ``B_0`` even when innovations are conditionally Gaussian [rigobon2003, sentana_fiorentini2001, lanne_lutkepohl2008, lewis2021, bertsche_braun2022](@cite). This entry documents external-regime (`identify_external_volatility`), Markov-switching (`identify_markov_switching`), GARCH (`identify_garch`), smooth-transition (`identify_smooth_transition`), model-free time-varying volatility GMM (`identify_lewis_tvv`), and frequentist stochastic-volatility Monte Carlo EM (`identify_sv_svar`, `estimate_sv_svar`) estimators alongside variance-distinctness and restriction tests.

## Syntax

```julia
r_ext = identify_external_volatility(model, regime_indicator; regimes=2)
r_ms  = identify_markov_switching(model; n_regimes=2, max_iter=500, tol=1e-6,
                                  n_starts=5, rng=Random.default_rng(), seed=nothing)
r_gar = identify_garch(model; max_iter=500, tol=1e-6)
r_st  = identify_smooth_transition(model, transition_var; max_iter=500, tol=1e-6)
r_tvv = identify_lewis_tvv(model; K=5, lags=1:K, weighting=:two_step, hac=true,
                           bandwidth=0, n_starts=10, max_iter=100,
                           tol=default_abstol(T), rng=Random.default_rng(), seed=nothing)
r_sv  = identify_sv_svar(model; hetero=trues(n), smoother=:ksc, max_iter=500,
                         tol=1e-3, b_iter=5, gibbs_burn=5, gibbs_draws=100,
                         init=:ols_chol, phi_init=0.9, s_init=0.2, theta_grid=12,
                         c=1e-5, rng=Random.default_rng(), seed=nothing)

lam_t = test_lambda_distinct(result; pairs=:all)
res_t = test_restrictions(result, zero_mask)
```

## Quick Start

```@setup svar_het_page
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(20260416)
A_h = [0.50 0.10; 0.12 0.45]
B_h = [1.0 0.35; -0.40 1.0]

# Two-regime heteroskedastic VAR (e.g., Great Inflation vs Great Moderation)
ext_sim = dgp_heteroskedastic_var(rng; A=A_h, B0=B_h, kind=:external,
                                  Lambda=diagm([1.0, 5.0]), T=120, burn=40)
var_ext = estimate_var(ext_sim.Y, 1; varnames=["Output", "Inflation"])
reg_ind = ext_sim.path[2:end]

# Markov-switching volatility VAR
ms_sim = dgp_heteroskedastic_var(rng; A=A_h, B0=B_h, kind=:markov,
                                 Lambda=diagm([1.0, 5.5]), P=[0.96 0.04; 0.04 0.96],
                                 T=160, burn=40)
var_ms = estimate_var(ms_sim.Y, 1; varnames=["Output", "Inflation"])

# GARCH-volatility VAR
gar_sim = dgp_heteroskedastic_var(rng; A=A_h, B0=B_h, kind=:garch,
                                  garch_a=0.14, garch_b=0.80, T=200, burn=50)
var_gar = estimate_var(gar_sim.Y, 1; varnames=["Output", "Inflation"])

# Smooth-transition volatility VAR with interior logistic speed gamma = 2.0
Y_st, s_st = let T_st = 220, burn_st = 40, ntot = T_st + burn_st + 1
    s_all = randn(rng, ntot)
    sig_s = std(s_all)
    G_all = @. 1.0 / (1.0 + exp(-2.0 * s_all / sig_s))
    eps_st = randn(rng, ntot, 2)
    Y_all = zeros(ntot, 2)
    Lam_st = [1.0, 5.0]
    for t in 2:ntot
        sc = sqrt.(1.0 .+ G_all[t] .* (Lam_st .- 1.0))
        Y_all[t, :] = A_h * Y_all[t - 1, :] + B_h * (sc .* eps_st[t, :])
    end
    Y_all[(end - T_st + 1):end, :], s_all[(end - T_st + 2):end]
end
var_st = estimate_var(Y_st, 1; varnames=["Output", "Inflation"])
```

Identify ``B_0`` from known volatility regimes following [rigobon2003](@citet) and [lanne_lutkepohl2008](@citet), then test whether the relative shock variance ratios are statistically distinct across regimes:

```@example svar_het_page
ext_res = identify_external_volatility(var_ext, reg_ind; regimes=2)
report(ext_res)
```

## Model Specification

When structural shocks ``\varepsilon_t`` remain mutually uncorrelated with time-varying conditional covariance ``\Lambda_t = \operatorname{diag}(\lambda_{1,t}, \ldots, \lambda_{n,t})``, the reduced-form innovation covariance factors across dates or volatility regimes as [rigobon2003, lewis2025](@cite):

```math
u_t = B_0 \varepsilon_t, \qquad \operatorname{Var}(\varepsilon_t \mid \mathcal{F}_{t-1}) = \Lambda_t, \qquad \Sigma_t = B_0 \Lambda_t B_0'
```

where:
- ``B_0 \in \mathbb{R}^{n \times n}`` is time-invariant across volatility regimes, normalized with ``\Lambda_1 = I_n`` in regime models so ``\Sigma_1 = B_0 B_0'`` and ``\Sigma_k = B_0 \Lambda_k B_0'`` for ``k = 2, \ldots, K``,
- global identification up to signed column permutations holds whenever the relative variance ratios ``\lambda_{j,k}`` are pairwise distinct across at least one regime or volatility transition (``\lambda_{i,k} \neq \lambda_{j,k}`` for every pair ``i \neq j``),
- **External regimes** (`identify_external_volatility` [rigobon2003, lanne_lutkepohl2008](@cite)) and **Markov switching** (`identify_markov_switching` [lanne_lutkepohl2010](@cite)) diagonalize regime covariances with observed or latent Hamilton-filtered states ``s_t \in \{1, \ldots, K\}``,
- **GARCH** (`identify_garch` [normandin_phaneuf2004](@cite)) and **smooth transition** (`identify_smooth_transition` [lutkepohl_netsunajev2017](@cite)) specify ``\lambda_{j,t}`` via GARCH(1, 1) recursions or a logistic transition ``G(s_t) = [1 + \exp(-\gamma(s_t - c) / \sigma_s)]^{-1}``,
- **Time-varying volatility GMM** (`identify_lewis_tvv` [lewis2021](@cite)) requires no parametric variance law, exploiting lagged volatility-weighted shock cross-moments ``\mathbb{E}[\varepsilon_{i,t}\varepsilon_{j,t}(\varepsilon_{i,t-k}^2 - 1)] = 0`` (``i \neq j``) stacked with cross-product autocovariances ``\mathbb{E}[\varepsilon_{i,t}\varepsilon_{j,t}\varepsilon_{i,t-k}\varepsilon_{j,t-k}] = 0`` (``i < j, k \ge 1``), while **SV-SVAR** (`identify_sv_svar`, `estimate_sv_svar` [bertsche_braun2022](@cite)) computes frequentist point maximum-likelihood estimates of ``(B_0, A, h_{1:T})`` via Monte Carlo EM with a KSC-mixture Gibbs E-step (rather than a Bayesian posterior sampler over structural parameters).

## Empirical Usage

### Regime-Distinctness Testing

Before interpreting impulse responses from a regime-based heteroskedastic SVAR, verify pairwise distinctness of relative variances via `test_lambda_distinct`:

```@example svar_het_page
lam_test = test_lambda_distinct(ext_res)
report(lam_test)
```

### Markov-Switching Identification

When regime transition dates are unobserved, `identify_markov_switching` jointly estimates ``B_0``, regime variance ratios ``\Lambda_k``, transition probabilities, and smoothed regime probabilities via EM:

```@example svar_het_page
ms_res = identify_markov_switching(var_ms; n_regimes=2, n_starts=3,
                                   max_iter=200, rng=rng)
report(ms_res)
```

![Markov-switching SVAR smoothed volatility regime probabilities](../assets/plots/ms_regime_probs.svg)
![Markov-switching SVAR smoothed volatility regime probabilities (dark)](../assets/plots/ms_regime_probs_dark.svg)

### Conditional GARCH Identification

When volatility evolves continuously rather than jumping between discrete regimes, `identify_garch` estimates univariate GARCH(1, 1) conditional variances jointly with ``B_0`` [normandin_phaneuf2004](@cite):

```@example svar_het_page
gar_res = identify_garch(var_gar; max_iter=200)
report(gar_res)
```

### Time-Varying Volatility GMM

As a distribution-free alternative requiring no parametric volatility law, `identify_lewis_tvv` exploits lagged volatility-weighted shock cross-moments alongside an explicit weak-identification diagnostic [lewis2021](@cite):

```@example svar_het_page
tvv_res = identify_lewis_tvv(var_ms; K=4, n_starts=4, max_iter=100, rng=rng)
report(tvv_res)
```

Inspect `tvv_res.weak_id` and `tvv_res.id_strength`: strong variance persistence across regimes yields `weak_id = false`, validating Wald tests of economic zero restrictions (`test_restrictions`).

### Smooth-Transition Volatility Identification

When volatility shifts gradually along an observable transition variable ``s_t`` (such as calendar time or a financial stress index), `identify_smooth_transition` estimates the logistic speed ``\gamma``, threshold ``c``, and regime variance ratios ``\Lambda_2`` simultaneously with ``B_0`` [lutkepohl_netsunajev2017](@cite):

```@example svar_het_page
st_res = identify_smooth_transition(var_st, s_st; max_iter=500)
report(st_res)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `regimes` | `Int` | `2` | Number of externally labeled volatility regimes in `identify_external_volatility`. |
| `n_regimes` | `Int` | `2` | Number of latent Markov regimes in `identify_markov_switching`. |
| `max_iter` | `Int` | `500` | Maximum EM or quasi-ML iterations (`500` in Markov, GARCH, smooth-transition, and SV-SVAR; `100` in `identify_lewis_tvv`). |
| `tol` | `Real` | `1e-6` | Convergence tolerance (`1e-6` in Markov/GARCH/smooth-transition, `1e-3` in SV-SVAR). |
| `n_starts` | `Int` | `5` | Multi-start initializations in `identify_markov_switching` (`10` in `identify_lewis_tvv`). |
| `K` | `Int` | `5` | Default lag horizon (`lags = 1:K`) for time-varying volatility cross-moments in `identify_lewis_tvv`. |
| `weighting` | `Symbol` | `:two_step` | GMM weighting matrix in `identify_lewis_tvv` (`:one_step`, `:two_step`, or `:cue`). |
| `hac` | `Bool` | `true` | Apply Newey–West HAC variance weighting in `identify_lewis_tvv`. |
| `bandwidth` | `Int` | `0` | HAC lag truncation in `identify_lewis_tvv` (`0` selects automatically). |
| `smoother` | `Symbol` | `:ksc` | Log-volatility E-step smoother in `identify_sv_svar` (`:ksc` 10-component KSC mixture). |
| `b_iter` | `Int` | `5` | Inner Givens rotation updates per EM iteration in `identify_sv_svar`. |
| `gibbs_burn` | `Int` | `5` | KSC-mixture Gibbs burn-in sweeps inside each E-step of `identify_sv_svar`. |
| `gibbs_draws` | `Int` | `100` | KSC-mixture Gibbs draws per E-step of `identify_sv_svar`. |
| `init` | `Symbol` | `:ols_chol` | Initial rotation choice in `identify_sv_svar` (`:ols_chol` or `:haar`). |
| `phi_init` | `Real` | `0.9` | Initial AR(1) persistence of latent log-volatility in `identify_sv_svar`. |
| `s_init` | `Real` | `0.2` | Initial log-volatility innovation standard deviation in `identify_sv_svar`. |
| `theta_grid` | `Int` | `12` | Initial Givens rotation grid resolution in `identify_sv_svar`. |
| `pairs` | `Symbol` | `:all` | Regime variance-ratio pairs tested in `test_lambda_distinct` (`:all` or vector of `(i, j)` tuples). |
| `rng` | `AbstractRNG` | `Random.default_rng()` | Random number generator for multi-start initializations and E-step sampling. |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional integer seed for reproducible estimation. |

## Stored Results

| Result Type | Key Fields | Accessors and Verbs |
|---|---|---|
| `ExternalVolatilitySVARResult{T}` | `B0`, `Q`, `Sigma_regimes`, `Lambda`, `regime_indices`, `loglik`, `se`, `vcov`, `shocks`, `shock_names` | `test_lambda_distinct`, `test_restrictions`, `test_overidentification`, `report` |
| `MarkovSwitchingSVARResult{T}` | `B0`, `Q`, `Sigma_regimes`, `Lambda`, `regime_probs`, `transition_matrix`, `loglik`, `converged`, `iterations`, `n_regimes`, `se`, `vcov`, `classification_quality`, `shocks`, `shock_names` | `test_lambda_distinct`, `test_restrictions`, `report`, `plot_result` |
| `GARCHSVARResult{T}` | `B0`, `Q`, `garch_params`, `cond_var`, `shocks`, `loglik`, `converged`, `iterations`, `se`, `vcov`, `shock_names` | `test_restrictions`, `test_shock_independence`, `report` |
| `SmoothTransitionSVARResult{T}` | `B0`, `Q`, `Sigma_regimes`, `Lambda`, `gamma`, `threshold`, `transition_var`, `G_values`, `loglik`, `converged`, `iterations`, `se`, `vcov`, `residuals`, `shock_names` | `test_lambda_distinct`, `test_restrictions`, `report` |
| `LewisTVVResult{T}` | `B0`, `Q`, `theta`, `vcov`, `se`, `J`, `J_pvalue`, `K`, `lags`, `weighting`, `converged`, `iters`, `weak_id`, `id_strength`, `message`, `shocks`, `varnames`, `shock_names` | `test_overidentification`, `report` |
| `SVSVARResult{T}` | `B`, `A`, `c`, `mus`, `rhos`, `sigmas`, `hetero`, `H_smooth`, `loglik`, `converged`, `iters`, `message`, `varnames`, `shock_names` | `report` |

## Methodology

### Joint Covariance Diagonalization

In two-regime external volatility models, ``B_0`` is obtained directly from the generalized eigendecomposition of ``\hat{\Sigma}_2`` with respect to ``\hat{\Sigma}_1`` [rigobon2003](@cite), while ``K \ge 3`` regimes and Markov-switching models iterate quasi-Newton/EM updates enforcing positive diagonal variance ratios ``\Lambda_k`` sorted in canonical order [lanne_lutkepohl2010](@cite). For stochastic volatility, `identify_sv_svar` (`estimate_sv_svar`) runs a frequentist Monte Carlo EM algorithm combining an exact 10-component KSC-mixture FFBS Gibbs E-step (`smoother=:ksc`) with Givens rotation optimization and equation-by-equation WLS VAR slope updates [bertsche_braun2022](@cite).

### Error Diagnostics

- Regimes containing fewer than ``n + 1`` observations in `identify_external_volatility`, zero-variance `transition_var` in `identify_smooth_transition`, or fewer than `100` usable observations in `identify_lewis_tvv` and `identify_sv_svar` throw `ArgumentError`.
- Insufficient moment lags in `identify_lewis_tvv` (`q < n(n - 1)/2`), `n_regimes < 2`, or unsupported `smoother` / `weighting` tokens throw `ArgumentError`.
- Failure to reject equal variance ratios in `test_lambda_distinct` (`identified = false`) or `weak_id = true` on `LewisTVVResult` warns that variance heterogeneity is too weak to identify ``B_0`` reliably.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Non-Gaussian SVAR](@ref svar_nongaussian), [Non-Fundamental SVARMA](@ref svarma), [Time-Varying Parameter VAR](@ref tvp_var), [Conditional Correlation GARCH](@ref dcc_garch), [Multivariate Time Series API](@ref api_multivariate).
