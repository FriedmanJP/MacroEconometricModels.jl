# [Sequential Monte Carlo Estimation](@id sequential_monte_carlo)

Full-information Bayesian estimation of structural macroeconomic models explores irregular, multimodal, and high-dimensional posteriors while estimating the marginal data density required for formal model comparison [an_schorfheide2007, herbst_schorfheide2014, herbst_schorfheide2015](@cite). `MacroEconometricModels.jl` provides adaptive tempered Sequential Monte Carlo (`SMC`), nonlinear particle-filter `SMC2` with single-solve delayed acceptance and post-exchange PMMH rejuvenation [chopin_jacob_papaspiliopoulos2013, christen_fox2005](@cite), multi-chain adaptive Random-Walk Metropolis–Hastings (`RWMH`), and a complete suite of Bayesian diagnostics (`marginal_likelihood`, `bayes_factor`, `prior_posterior_overlap`, `mcmc_diagnostics`, `posterior_predictive`, `posterior_predictive_check`).

## Syntax

```julia
# Typed Bayesian estimators on EstimationProblem
fit_smc  = estimate(prob, SMC(; n_smc=500, n_mh_steps=1, ess_target=0.5,
                              n_blocks=1, max_stages=500, min_dphi=1e-10);
                    rng=rng, seed=nothing, parallel=:threads, workers=nothing)
fit_smc2 = estimate(prob_nl, SMC2(; n_smc=200, n_particles=200, n_mh_steps=1,
                                  ess_target=0.5, n_blocks=1,
                                  delayed_acceptance=false, n_screen=nothing,
                                  max_stages=500, min_dphi=1e-10);
                    rng=rng, seed=nothing, parallel=:threads, workers=nothing)
fit_mh   = estimate(prob, RWMH(; n_draws=2000, burnin=500, n_chains=1,
                               keep_burnin=false, proposal=:adaptive,
                               proposal_scale=0.05, adapt_interval=100,
                               transform=true);
                    rng=rng, seed=nothing, parallel=:threads, workers=nothing)

# Direct compiled-spec Bayesian entry point
fit_dir  = estimate_dsge_bayes(spec, data, theta0; priors=priors_dict,
                               method=nothing, n_particles=500, ess_target=0.5)

# Post-estimation marginal likelihoods, convergence, and predictive checks
lml  = marginal_likelihood(fit_smc; method=:stored, proposal=:normal, df=5)
bf   = bayes_factor(fit_smc, fit_alt)
diag = mcmc_diagnostics(fit_mh)
ppo  = prior_posterior_overlap(fit_smc)
ppc  = posterior_predictive_check(fit_smc; data=nothing, n_draws=200, rng=rng)
ir_p = irf(fit_smc, 16; n_draws=200, rng=rng)
fc_p = forecast(fit_smc, 12; n_draws=200, rng=rng)
```

## Quick Start

```@setup smc_est
using MacroEconometricModels, Distributions, LinearAlgebra, Random, Statistics
rng = Xoshiro(202608)

nk_econ = @model SMCNK begin
    @parameters begin
        beta = 0.99
        kappa = 0.15
        phi_pi = 1.5
        rho_a = 0.80
        sigma_a = 0.015
    end
    @variables y, pi, r, a
    @shocks eps_a ~ Normal(0, sigma_a)
    @equations begin
        :is     => y[t] = 𝔼[y[t + 1]] - (r[t] - 𝔼[pi[t + 1]]) + a[t]
        :nkpc   => pi[t] = beta * 𝔼[pi[t + 1]] + kappa * y[t]
        :taylor => r[t] = phi_pi * pi[t]
        :tfp    => a[t] = rho_a * a[t - 1] + eps_a[t]
    end
    @steady_state begin
        y = 0.0
        pi = 0.0
        r = 0.0
        a = 0.0
    end
end

sol_true = solve(nk_econ, Perturbation(; order=1))
T_sim = 50
sim_raw = simulate(sol_true, T_sim + 1; rng=rng)
G1_pi = sol_true.G1[2, :]
dy_obs = [100.0 * (sim_raw[t, 1] - sim_raw[t - 1, 1]) + 0.5 + 0.60 * randn(rng) for t in 2:(T_sim + 1)]
pi_obs = [400.0 * sim_raw[t, 2] + 0.60 * randn(rng) for t in 2:(T_sim + 1)]
pi_exp = [400.0 * dot(G1_pi, sim_raw[t, :]) + 0.60 * randn(rng) for t in 2:(T_sim + 1)]
data_nk = TimeSeriesData(hcat(dy_obs, pi_obs, pi_exp);
                         varnames=["y", "pi", "r"])

obs_nk = @observe NKObs begin
    @parameters begin
        mu_y = 0.5
        sigma_me = 0.60
    end
    y[t]  ~ 100.0 * (y[t] - y[t - 1]) + mu_y + Normal(0, sigma_me)
    pi[t] ~ 400.0 * pi[t] + Normal(0, sigma_me)
    r[t]  ~ 400.0 * 𝔼[pi[t + 1]] + Normal(0, sigma_me)
end

pr_nk = @priors begin
    rho_a   ~ truncated(Normal(0.65, 0.15), 0.05, 0.95)
    sigma_a ~ InvGamma1MS(0.03, 0.015)
    mu_y    ~ NormalMS(0.20, 0.40)
end

prob_nk = EstimationProblem(nk_econ, obs_nk, data_nk; priors=pr_nk)
```

Estimate the New Keynesian structural posterior using adaptive tempered Sequential Monte Carlo (`SMC`) and print the prior-to-posterior summary together with the log marginal data density:

```@example smc_est
fit_smc = estimate(prob_nk, SMC(; n_smc=64, n_mh_steps=1); rng=Xoshiro(101))
report(fit_smc)
```

Propagate posterior parameter uncertainty directly into structural impulse response credible bands via `irf(fit_smc, H)`:

```@example smc_est
ir_smc = irf(fit_smc, 12; n_draws=48, rng=Xoshiro(202))
report(ir_smc)
```

## Model Specification

Given a structural prior density ``p(\theta)`` and state-space likelihood ``p(Y \mid \theta)``, tempered Sequential Monte Carlo constructs a sequence of bridge densities ``\pi_n(\theta) \propto p(Y \mid \theta)^{\phi_n} p(\theta)`` along an adaptive tempering schedule ``0 = \phi_0 < \phi_1 < \dots < \phi_P = 1`` [herbst_schorfheide2014, herbst_schorfheide2015](@cite). At each stage ``n``, particle weights update multiplicatively and yield an unbiased estimator of the marginal data density:

```math
\tilde{w}_n^{(j)} \propto \tilde{w}_{n-1}^{(j)} \exp\!\Bigl((\phi_n - \phi_{n-1}) \log \hat{L}\bigl(\theta_{n-1}^{(j)}\bigr)\Bigr),
\qquad
\log \hat{p}(Y) = \sum_{n=1}^{P} \log\!\left(\sum_{j=1}^{N} \tilde{w}_{n-1}^{(j)} \exp\!\Bigl((\phi_n - \phi_{n-1}) \log \hat{L}\bigl(\theta_{n-1}^{(j)}\bigr)\Bigr)\right),
```

where:
- ``\theta_{n-1}^{(j)}`` (`j = 1, \dots, N`) are the outer parameter particles with normalized weights ``\tilde{w}_{n-1}^{(j)}`` (equal to ``1/N`` after systematic resampling),
- ``\phi_n \in (\phi_{n-1}, 1]`` is chosen by bisection so that the effective sample size satisfies ``\mathrm{ESS}(\phi_n) = 1 / \sum_j (\tilde{w}_n^{(j)})^2 = \tau N`` (`ess_target`),
- ``\log \hat{L}(\theta)`` is the exact Kalman log-likelihood in `SMC`, or the unbiased bootstrap particle-filter likelihood estimate with ``N_x`` state particles in nonlinear `SMC2` [andrieu_doucet_holenstein2010, chopin_jacob_papaspiliopoulos2013](@cite).

In nonlinear second- or third-order perturbation and global projection models, `SMC2` nests an ``N_x``-particle bootstrap state filter inside each of the ``N`` parameter particles, preserving exact posterior targeting via Particle Marginal Metropolis–Hastings (PMMH) rejuvenation steps without requiring Gaussian transition approximations.

## Empirical Usage

### Posterior Identification Overlap

Comparing marginal prior and posterior densities via [`prior_posterior_overlap`](@ref) diagnoses whether the observed sample sharply updates structural beliefs or leaves parameters weakly identified near their prior distributions:

```@example smc_est
ppo_nk = prior_posterior_overlap(fit_smc; n_grid=40)
report(ppo_nk)
```

![Prior and posterior overlap identification diagnostic across structural parameters](../assets/plots/prior_posterior.svg)
![Prior and posterior overlap identification diagnostic across structural parameters (dark)](../assets/plots/prior_posterior_dark.svg)

![Bayesian structural impulse responses propagating posterior parameter uncertainty](../assets/plots/dsge_bayes_irf.svg)
![Bayesian structural impulse responses propagating posterior parameter uncertainty (dark)](../assets/plots/dsge_bayes_irf_dark.svg)

### Mode-Anchored Metropolis-Hastings

For unimodal regular posteriors, `RWMH(; proposal=:mode)` initializes the random-walk proposal covariance directly from the `ForwardDiff` inverse Hessian at the Laplace posterior mode (`estimate_mode`), accelerating burn-in relative to uncalibrated random walks:

```@example smc_est
fit_rwmh = estimate(prob_nk, RWMH(; n_draws=5000, burnin=600, n_chains=2,
                                    adapt_interval=50, proposal=:mode);
                    rng=Xoshiro(303))
report(fit_rwmh)
```

![MCMC trace diagnostics across posterior parameter draws](../assets/plots/mcmc_trace.svg)
![MCMC trace diagnostics across posterior parameter draws (dark)](../assets/plots/mcmc_trace_dark.svg)

### Posterior Predictive Fit

[`posterior_predictive_check`](@ref) simulates replicated datasets across posterior draws and compares sample moments (means, standard deviations, and autocorrelations) against the observed series to flag structural misspecification:

```@example smc_est
ppc_nk = posterior_predictive_check(fit_smc; n_draws=40, rng=Xoshiro(404))
report(ppc_nk)
```

Posterior predictive ``p``-values near ``0.5`` indicate that the estimated New Keynesian state space accurately reproduces the empirical volatilities and persistence of output growth, inflation, and survey expectations.

## Options

### Tempered Particle Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `n_smc` | `Int` | `500` (`200` in `SMC2`) | Number of outer parameter particles ``N``. |
| `n_particles` | `Int` | `200` (`500` in `estimate_dsge_bayes`) | Inner bootstrap particle-filter count ``N_x`` in `SMC2`. |
| `n_mh_steps` | `Int` | `1` | Metropolis–Hastings or PMMH mutation sweeps per tempering stage. |
| `ess_target` | `Real` | `0.5` | Target ESS fraction ``\tau \in (0, 1)`` controlling adaptive tempering increments. |
| `n_blocks` | `Int` | `1` | Randomized parameter blocks per mutation sweep. |
| `delayed_acceptance` | `Bool` | `false` | Enable single-solve two-stage delayed acceptance screening in `SMC2`. |
| `n_screen` | `Union{Nothing,Int}` | `nothing` | Screening particle count under `delayed_acceptance=true` (`nothing` auto-sizes). |
| `max_stages` | `Int` | `500` | Maximum tempering stages permitted before termination. |
| `min_dphi` | `Real` | `1e-10` | Minimum tempering step guard in adaptive ESS bisection. |

### Metropolis-Hastings Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `n_draws` | `Int` | `2000` | Total MCMC draws per chain in `RWMH` (`200` in `posterior_predictive_check`). |
| `burnin` | `Int` | `500` | Initial draws discarded per chain unless `keep_burnin=true`. |
| `n_chains` | `Int` | `1` | Number of independent parallel MCMC chains in `RWMH`. |
| `keep_burnin` | `Bool` | `false` | Retain burn-in draws in `BayesianDSGE.theta_draws`. |
| `proposal` | `Symbol` | `:adaptive` | Proposal covariance scheme in `RWMH` (`:adaptive` or `:mode`); `:normal` or `:student_t` in `marginal_likelihood`. |
| `proposal_scale` | `Real` | `0.05` | Initial random-walk step scale under `proposal=:adaptive`. |
| `adapt_interval` | `Int` | `100` | Iterations between proposal covariance updates during burn-in. |
| `transform` | `Bool` | `true` | Sample in unconstrained transformed parameter space with exact log-Jacobian. |
| `method` | `Symbol` | `:stored` | Log marginal likelihood estimator in `marginal_likelihood` (`:stored`, `:geweke`, `:bridge`, or `:laplace`). |
| `df` | `Real` | `5` | Student-``t`` degrees of freedom for `marginal_likelihood(...; proposal=:student_t)`. |
| `parallel` | `Symbol` | `:threads` | Execution backend for `estimate` (`:threads`, `:distributed`, or `:auto` when `Distributed` workers are active). |
| `workers` | `Union{Nothing,AbstractVector{Int}}` | `nothing` | Optional explicit worker process IDs used when `parallel` resolves to `:distributed`. |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `BayesianDSGE{T}` | `theta_draws`, `log_posterior`, `param_names`, `priors`, `log_marginal_likelihood`, `method`, `acceptance_rate`, `ess_history`, `phi_schedule`, `spec`, `solution`, `state_space`, `n_failed_draws`, `n_lik_evals`, `solved_at`, `prefilter`, `n_chains`, `manifest` | `report(fit)`, `coef`, `posterior_summary`, `prior_posterior_table`, `marginal_likelihood`, `bayes_factor`, `posterior_predictive`, `posterior_predictive_check`, `irf`, `fevd`, `forecast`, `simulate`, `reproduce` |
| `MCMCDiagnostics{T}` | `param_names`, `rhat`, `ess_bulk`, `ess_tail`, `geweke_z`, `geweke_p`, `n_chains`, `n_draws` | `report(diag)`, `mcmc_trace(fit, param)` |
| `PriorPosteriorOverlap{T}` | `param_names`, `overlap`, `flagged`, `threshold` | `report(ppo)` |
| `PosteriorPredictiveCheck{T}` | `stat_names`, `observed`, `replicated`, `p_values`, `n_draws`, `n_effective` | `report(ppc)` |

## Methodology

### Nonlinear Particle Filtering

Under [`SMC2`](@ref) for nonlinear perturbation or Chebyshev projection models [chopin_jacob_papaspiliopoulos2013](@cite), two algorithmic invariants preserve exactness while keeping runtime tractable:

1. **Single-solve two-stage delayed acceptance** (`delayed_acceptance=true`, [christen_fox2005](@cite)): Each PMMH mutation proposal solves the nonlinear structural model at most once, evaluates a fast screening bootstrap particle filter (`n_screen` particles) on that solved state space to reject poor proposals early, and runs the full ``N_x``-particle filter on the identical solved state space only when Stage 1 accepts, preserving detailed balance with respect to the exact target posterior.
2. **Adaptive ``N_x`` exchange with post-exchange PMMH rejuvenation**: Whenever mutation acceptance degrades and the estimated variance of ``\log \hat{L}(\theta)`` exceeds target thresholds, ``N_x`` doubles, the screening workspace pool resizes consistently, an exact exchange step refreshes stored particle log-likelihoods in a single model solve per parameter particle, and a mandatory post-exchange PMMH rejuvenation sweep restores particle diversity before advancing ``\phi_n``.

### Marginal Likelihood Estimators

While `SMC` and `SMC2` produce an unbiased sequential log marginal likelihood directly (`method = :stored`), `RWMH` posteriors support Geweke modified harmonic mean (`method = :geweke`, [geweke1999](@cite)), iterative bridge sampling (`method = :bridge`), and Laplace approximation (`method = :laplace`), enabling coherent `bayes_factor(r1, r2)` model comparison across linear and nonlinear structural specifications. For multi-core OpenBLAS, hybrid performance-core thread capping (`ENV["MEM_QZ_MAX_THREADS"]`), and multi-process `Distributed` worker budgeting (`parallel = :distributed`), see [Installation](@ref installation).

### Error Diagnostics

- `ArgumentError`: thrown when calling `SMC`, `SMC2`, or `RWMH` on an `EstimationProblem` without `priors`, when `ess_target` lies outside `(0, 1)`, when `burnin >= n_draws`, or when `SMC2` receives a singular measurement-error covariance ``H``.
- `SpecificationError`: thrown when invoking `SMC2` on an unsupported multi-block heterogeneous-agent economy rather than a nonlinear perturbation or projection model.
- `DSGESolveError`: parameter proposals producing indeterminacy, non-existence, or non-converged steady states are safely caught per draw, assigned log-likelihood ``-\infty``, and tallied in `fit.n_failed_draws` without aborting sampling.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Installation](@ref installation), [State-Space Likelihood Estimation](@ref state_space_likelihood), [DSGE-VAR Prior Estimation](@ref dsge_var), [Impulse-Response Minimum-Distance Estimation](@ref impulse_response_matching), [Higher-Order Pruned Perturbation](@ref higher_order_perturbation), [Structural Macroeconomics API](@ref api_structural).
