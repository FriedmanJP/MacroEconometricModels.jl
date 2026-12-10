# [State-Space Likelihood Estimation](@id state_space_likelihood)

Structural macroeconomic estimation separates economic theory ([`Economy`](@ref)) from empirical measurement ([`@observe`](@ref) and [`ObservationModel`](@ref)), prior beliefs ([`@priors`](@ref) and [`PriorSpec`](@ref)), and likelihood-based inference ([`EstimationProblem`](@ref)) [an_schorfheide2007, smets_wouters2007, herbst_schorfheide2015](@cite). `MacroEconometricModels.jl` compiles solved representative-agent, heterogeneous-agent, and rational-inattention models into exact linear Gaussian state spaces [durbin_koopman2012, harvey1989](@cite) with static parameter partitioning (`PartitionedLikelihood`), exact forward-mode automatic differentiation for maximum likelihood (`MLE`) and Laplace posterior modes (`estimate_mode`), local rank identification (`identify`), Rauch–Tung–Striebel Kalman smoothing (`smoother`), and historical shock decomposition (`historical_decomposition`).

## Syntax

```julia
# 1. Orthogonal observation equations and data binding
obs = @observe NKObs begin
    @parameters begin
        mu_y = 0.4
        sigma_me = 0.05
    end
    @prefilter :none
    dy_obs[t]     ~ 100.0 * (y[t] - y[t - 1]) + mu_y + Normal(0, sigma_me)
    pi_obs[t]     ~ 400.0 * pi[t] + Normal(0, sigma_me)
    pi_exp_obs[t] ~ 400.0 * 𝔼[pi[t + 1] | :firms] + Normal(0, sigma_me)
end
obs_prog = ObservationModel(observables; measurement_error=nothing, trends=nothing,
                            prefilter=:none, hp_lambda=1600.0, name=:obs)
bound    = bind_data(obs, data; prefilter=obs.prefilter, hp_lambda=obs.hp_lambda)
comp     = compile_observation(obs, sol, theta_obs; T_obs=0, econ=nothing, data=nothing)

# 2. Moment-matched univariate and joint priors
priors = @priors begin
    rho_a   ~ BetaMS(0.70, 0.10)
    sigma_a ~ InvGamma1MS(0.01, 0.01)
    mu_y    ~ NormalMS(0.40, 0.20)
    (a, b)  ~ MvNormal([0.5, 0.5], [0.04 0.01; 0.01 0.04]) in (0.0, 0.99)
end

# 3. Unified estimation container, likelihood optimization, smoothing, and diagnostics
prob = EstimationProblem(econ, obs, data; priors=priors, moments=nothing,
                         prefilter=nothing, hp_lambda=1600.0, solver=nothing,
                         theta0=nothing, param_names=nothing, measurement_error=nothing)
pl   = PartitionedLikelihood(prob)
pm   = estimate_mode(prob; optimizer=:lbfgs, transform=true, f_reltol=1e-8, max_iter=500)
fit  = estimate(prob, MLE(; optimizer=:lbfgs, transform=true, f_reltol=1e-8, max_iter=500))
idd  = identify(prob; theta=prob.theta0, n_lags=5, tol_rel=1e-6)
sm   = smoother(prob; theta=pm.mode)
hd   = historical_decomposition(prob; theta=pm.mode)
```

## Quick Start

```@setup ss_lik
using MacroEconometricModels, Distributions, LinearAlgebra, Random, Statistics
rng = Xoshiro(202607)

nk_econ = @model LikNK begin
    @parameters begin
        beta = 0.99
        kappa = 0.15
        phi_pi = 1.5
        rho_a = 0.75
        sigma_a = 0.01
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
T_sim = 120
sim_raw = simulate(sol_true, T_sim + 1; rng=rng)
G1_pi = sol_true.G1[2, :]
dy_obs = [100.0 * (sim_raw[t, 1] - sim_raw[t - 1, 1]) + 0.4 + 0.05 * randn(rng) for t in 2:(T_sim + 1)]
pi_obs = [400.0 * sim_raw[t, 2] + 0.05 * randn(rng) for t in 2:(T_sim + 1)]
pi_exp = [400.0 * dot(G1_pi, sim_raw[t, :]) + 0.05 * randn(rng) for t in 2:(T_sim + 1)]
data_nk = TimeSeriesData(hcat(dy_obs, pi_obs, pi_exp);
                         varnames=["dy_obs", "pi_obs", "pi_exp_obs"])
```

Declare an orthogonal [`@observe`](@ref) measurement block linking first-differenced output growth, annualized inflation, and one-step-ahead survey expectations to the compiled New Keynesian [`Economy`](@ref), then assemble [`EstimationProblem`](@ref) and compute the exact `ForwardDiff` Laplace posterior mode via [`estimate_mode`](@ref):

```@example ss_lik
obs_nk = @observe NKObs begin
    @parameters begin
        mu_y = 0.4
        sigma_me = 0.05
    end
    dy_obs[t]     ~ 100.0 * (y[t] - y[t - 1]) + mu_y + Normal(0, sigma_me)
    pi_obs[t]     ~ 400.0 * pi[t] + Normal(0, sigma_me)
    pi_exp_obs[t] ~ 400.0 * 𝔼[pi[t + 1] | :firms] + Normal(0, sigma_me)
end

pr_nk = @priors begin
    rho_a   ~ BetaMS(0.70, 0.10)
    sigma_a ~ InvGamma1MS(0.01, 0.01)
    mu_y    ~ NormalMS(0.40, 0.20)
end

prob_nk = EstimationProblem(nk_econ, obs_nk, data_nk; priors=pr_nk)
pm_nk = estimate_mode(prob_nk)
report(pm_nk)
```

Evaluate the Rauch–Tung–Striebel Kalman smoother at the posterior mode to extract latent states, structural shocks, and the prediction-error log-likelihood:

```@example ss_lik
sm_nk = smoother(prob_nk; theta=pm_nk.mode)
report(sm_nk)
```

## Model Specification

Given a solved first-order structural model and an [`ObservationModel`](@ref), [`compile_observation`](@ref) constructs an observation-augmented linear Gaussian state space whose parameter vector partitions statically into four disjoint blocks ``\theta = (\theta_{\text{ss}}, \theta_{\text{dyn}}, \theta_{\text{shock}}, \theta_{\text{obs}})``:

```math
\begin{aligned}
\tilde{x}_t &= \tilde{G}_1(\theta_{\text{ss}}, \theta_{\text{dyn}}) \, \tilde{x}_{t-1} + \tilde{B}(\theta_{\text{ss}}, \theta_{\text{dyn}}, \theta_{\text{shock}}) \, \varepsilon_t,
\qquad \varepsilon_t \sim \mathcal{N}\!\bigl(0,\, Q(\theta_{\text{shock}})\bigr), \\
y_t^{\text{obs}} &= d(\theta_{\text{ss}}, \theta_{\text{obs}}) + \tau_t(\theta_{\text{obs}}) + Z(\theta_{\text{ss}}, \theta_{\text{dyn}}, \theta_{\text{obs}}) \, \tilde{x}_t + v_t,
\qquad v_t \sim \mathcal{N}\!\bigl(0,\, H(\theta_{\text{obs}})\bigr),
\end{aligned}
```

where:
- ``\tilde{x}_t`` is the observation-augmented state vector (core structural states plus observation-side lag states ``s_{t-k}``, impact feed-through states, or channel-conditioned expectation states created without mutating `Economy`),
- ``\tilde{G}_1`` and ``\tilde{B}`` are the state transition and shock-impact matrices with structural innovation covariance ``Q(\theta_{\text{shock}})``,
- ``y_t^{\text{obs}} \in \mathbb{R}^{n_{\text{obs}}}`` is the observed data vector matched by series name when binding a [`TimeSeriesData`](@ref) (handling `NaN` missing entries via partial Kalman updates [durbin_koopman2012](@cite)),
- ``d(\theta_{\text{ss}}, \theta_{\text{obs}})`` collects steady-state offsets and constant drift terms while ``\tau_t(\theta_{\text{obs}})`` represents optional linear or quadratic deterministic trends,
- ``Z(\theta_{\text{ss}}, \theta_{\text{dyn}}, \theta_{\text{obs}})`` maps latent states, lags, and survey expectations ``\mathbb{E}[x_{t+h} \mid \text{channel}, t-k]`` to observables, and ``H(\theta_{\text{obs}}) \succeq 0`` is the measurement-error covariance.

The Kalman prediction-error decomposition yields the exact Gaussian log-likelihood

```math
\log L(\theta \mid Y) = -\frac{1}{2} \sum_{t=1}^{T} \left[ n_t \ln(2\pi) + \ln \lvert F_t(\theta) \rvert + \nu_t(\theta)' F_t(\theta)^{-1} \nu_t(\theta) \right],
```

where:
- ``\nu_t(\theta) = y_t^{\text{obs}} - d - \tau_t - Z \tilde{x}_{t|t-1}`` is the date-``t`` forecast error over the ``n_t`` non-missing observables,
- ``F_t(\theta) = Z P_{t|t-1} Z' + H`` is the one-step-ahead innovation covariance initialized at the discrete Lyapunov stationary covariance ``P_{1|0}``.

## Empirical Usage

### Orthogonal Measurement Specification

Because measurement equations reside exclusively inside [`@observe`](@ref), changing growth definitions, switching from diagonal `+ Normal(0, sigma_me)` errors to a correlated `@covariance cholesky [l11 0.0; l21 l22]` matrix, or swapping the estimated parameter list never recompiles `nk_econ`. Six moment-matched prior constructors (`NormalMS`, `BetaMS`, `GammaMS`, `InvGamma1MS`, `InvGamma2MS`, `UniformMS`) plus multivariate [`JointPrior`](@ref) entries compile into [`PriorSpec`](@ref) with exact truncated log-normalizing constants when bounded by `in (lo, hi)`:

```@example ss_lik
report(prob_nk)
```

### Pure Maximum Likelihood

Omitting `priors` in [`EstimationProblem`](@ref) estimates parameters by frequentist maximum likelihood using `MLE()`, returning the exact Hessian-based inverse Fisher covariance alongside the maximized Kalman log-likelihood:

```@example ss_lik
prob_mle = EstimationProblem(nk_econ, obs_nk, data_nk;
                             param_names=[:rho_a, :sigma_a, :mu_y],
                             theta0=[0.70, 0.012, 0.35])
fit_mle = estimate(prob_mle, MLE(; optimizer=:lbfgs, transform=true))
report(fit_mle)
```

Both the frequentist MLE (`fit_mle`) and the penalized posterior mode (`pm_nk`) closely recover the data-generating values ``(\rho_a, \sigma_a, \mu_y) = (0.75, 0.01, 0.40)`` with clean L-BFGS convergence.

### Local Identification Rank Test

Before sampling a posterior, [`identify`](@ref) evaluates the local-identification rank criterion on the Jacobian of analytical observable means and autocovariances ``m(\theta)`` up to lag `n_lags` via exact `ForwardDiff` differentiation:

```@example ss_lik
pr_id = @priors begin
    kappa   ~ GammaMS(0.15, 0.05)
    rho_a   ~ BetaMS(0.70, 0.10)
    sigma_a ~ InvGamma1MS(0.01, 0.01)
end
prob_id = EstimationProblem(nk_econ, obs_nk, data_nk; priors=pr_id)
idd = identify(prob_id; n_lags=2)
report(idd)
```

Full column rank (`rank == 3`, `identified == true`) confirms that `(kappa, rho_a, sigma_a)` are locally identified from the joint second moments of output growth, inflation, and expected inflation.

### Historical Shock Decomposition

Evaluating [`historical_decomposition`](@ref) at the posterior mode propagates the RTS-smoothed structural innovations forward through the state-space transition to attribute observed fluctuations period by period to each shock and initial condition:

```@example ss_lik
hd_nk = historical_decomposition(prob_nk; theta=pm_nk.mode)
report(hd_nk)
```

![Historical shock decomposition attributing observed fluctuations to structural shocks](../assets/plots/dsge_hd.svg)
![Historical shock decomposition attributing observed fluctuations to structural shocks (dark)](../assets/plots/dsge_hd_dark.svg)

## Options

### Problem Specification Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `priors` | `Union{Nothing,PriorSpec,DSGEPrior,AbstractDict}` | `nothing` | Prior specification activating posterior-mode optimization and Bayesian estimation. |
| `prefilter` | `Union{Nothing,Symbol}` | `nothing` | Reversible observation prefilter (`:none`, `:demean`, `:first_diff`, `:hp`, `:hamilton`, `:bk`). |
| `hp_lambda` | `Real` | `1600.0` | Hodrick–Prescott smoothing parameter when `prefilter === :hp`. |
| `solver` | `Union{Nothing,AbstractSolver}` | `nothing` | Structural solver (auto-selects `Perturbation(; order=1)`, `SSJ()`, or `RationalInattention()`). |
| `theta0` | `Union{Nothing,AbstractVector,AbstractDict,NamedTuple}` | `nothing` | Starting parameter vector (order-independent when supplied as `Dict` or `NamedTuple`). |
| `param_names` | `Union{Nothing,AbstractVector{Symbol}}` | `nothing` | Explicit list of estimated parameters when `priors === nothing`. |
| `measurement_error` | `Any` | `nothing` | Optional measurement-error standard deviations or covariance matrix when constructing `ObservationModel`. |

### Mode Optimization Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `optimizer` | `Symbol` | `:lbfgs` | Optimization algorithm in `MLE` and `estimate_mode` (`:lbfgs`, `:bfgs`, or `:nelder_mead`). |
| `transform` | `Bool` | `true` | Optimize bounded parameters in unconstrained space via `ParameterTransform` with exact log-Jacobian. |
| `f_reltol` | `Real` | `1e-8` | Relative objective-change convergence tolerance in `MLE` and `estimate_mode`. |
| `max_iter` | `Int` | `500` | Maximum optimization iterations in `MLE` and `estimate_mode`. |
| `n_lags` | `Int` | `5` | Autocovariance lags differentiated in `identify(prob)` (`2` in `identification_diagnostics(spec, ...)`). |
| `tol_rel` | `Real` | `1e-6` | Relative singular-value threshold for numerical column rank in `identify(prob)`. |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `ObservationModel{T}` | `name`, `equations`, `obs_names`, `params`, `cov_mode`, `cov_exprs`, `cov_is_cholesky`, `prefilter`, `hp_lambda` | `report(obs)`, `length`, `observation_param_defaults`, `bind_data`, `compile_observation` |
| `PriorSpec{T}` | `param_names`, `marginals`, `joints`, `joint_indices`, `lower`, `upper`, `transform` | `report(priors)`, `length`, `logprior`, `sample_prior`, `prior_mean` |
| `EstimationProblem` | `model`, `observation`, `data`, `raw_data`, `dates`, `priors`, `moments`, `prefilter`, `solver`, `theta0`, `param_names`, `partition` | `report(prob)`, `PartitionedLikelihood`, `estimate`, `estimate_mode`, `identify`, `smoother`, `historical_decomposition` |
| `PosteriorMode{T}` | `mode`, `inv_hessian`, `hessian`, `log_posterior`, `log_likelihood`, `laplace_log_ml`, `param_names`, `converged`, `n_iterations` | `report(pm)` |
| `KalmanSmootherResult{T}` | `smoothed_states`, `smoothed_covariances`, `smoothed_shocks`, `filtered_states`, `filtered_covariances`, `predicted_states`, `predicted_covariances`, `log_likelihood` | `report(sm)` |
| `HistoricalDecomposition{T}` | `contributions`, `initial_conditions`, `actual`, `shocks`, `T_eff`, `variables`, `shock_names`, `method`, `dates` | `report(hd)`, `plot_result(hd)`, `verify_decomposition(hd)` |
| `IdentificationDiagnostics{T}` | `param_names`, `theta`, `rank`, `n_params`, `n_moments`, `n_lags`, `singular_values`, `tol`, `null_space`, `identified` | `report(idd)` |

## Methodology

### Implicit Perturbation Differentiation

On flat first-order representative-agent economies, [`PartitionedLikelihood`](@ref) caches both steady-state and rational-expectations solutions across static parameter partitions `(ss_idx, dyn_idx, shock_idx, obs_idx)`: updates touching only ``\theta_{\text{obs}}`` or ``\theta_{\text{shock}}`` skip both steady-state and RE solves, while updates touching ``\theta_{\text{dyn}}`` skip steady-state solves. To evaluate exact `ForwardDiff` gradients without differentiating a complex QZ eigensolver, implicit differentiation solves two linear systems per directional tangent:

```math
\begin{aligned}
\bigl(J_{\text{lead}} + J_{\text{cur}} + J_{\text{lag}}\bigr)\, \mathrm{d}y^* &= -J_\theta \, \mathrm{d}\theta, \\
\bigl(J_{\text{lead}} G_1 + J_{\text{cur}}\bigr)\, \mathrm{d}G_1 + J_{\text{lead}}\, \mathrm{d}G_1\, G_1 &= -\bigl(\mathrm{d}J_{\text{lead}}\, G_1^2 + \mathrm{d}J_{\text{cur}}\, G_1 + \mathrm{d}J_{\text{lag}}\bigr),
\end{aligned}
```

where:
- ``J_{\text{lead}}, J_{\text{cur}}, J_{\text{lag}}`` are exact residual Jacobians with respect to ``y_{t+1}, y_t, y_{t-1}`` evaluated at ``(y^*, \theta)``,
- ``\mathrm{d}J_{\text{lead}}, \mathrm{d}J_{\text{cur}}, \mathrm{d}J_{\text{lag}}`` are total directional derivatives along ``(\mathrm{d}y^*, \mathrm{d}\theta)``,
- the generalized Sylvester equation for ``\mathrm{d}G_1`` is solved by Kronecker LU for ``n \le 24`` and complex Schur back-substitution for larger systems, feeding machine-precision dual state-space matrices directly into the Kalman recursion and Laplace Hessian [an_schorfheide2007](@cite).

### Error Diagnostics

- `StochasticSingularityError`: thrown when `n_obs > n_shocks` with zero measurement-error covariance ``H = 0`` (remedy: add measurement errors inside `@observe` or reduce observables).
- `SpecificationError`: thrown on malformed `@observe` or `@priors` syntax, unknown observable symbols, or nonlinear products of endogenous variables in linear measurement equations.
- `ArgumentError`: thrown by `bind_data` when a declared observable column is absent from `TimeSeriesData`, or by `identify` when the model fails to admit a determinate solution at `theta`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Sequential Monte Carlo Estimation](@ref sequential_monte_carlo), [DSGE-VAR Prior Estimation](@ref dsge_var), [Impulse-Response Minimum-Distance Estimation](@ref impulse_response_matching), [First-Order Linear Perturbation](@ref first_order_perturbation), [Structural Macroeconomics API](@ref api_structural).
