# [State-Space Likelihood Estimation](@id state_space_likelihood)

Structural macroeconomic estimation separates economic theory ([`Economy`](@ref)) from empirical measurement ([`@observe`](@ref) and [`ObservationModel`](@ref)), prior beliefs ([`@priors`](@ref) and [`PriorSpec`](@ref)), and likelihood-based inference ([`EstimationProblem`](@ref)) [an_schorfheide2007, smets_wouters2007, herbst_schorfheide2015](@cite). `MacroEconometricModels.jl` compiles solved representative-agent, heterogeneous-agent, and rational-inattention models into exact linear Gaussian state spaces [durbin_koopman2012, harvey1989](@cite) with static parameter partitioning (`PartitionedLikelihood`), exact forward-mode automatic differentiation for maximum likelihood (`MLE`) and Laplace posterior modes (`estimate_mode`), local rank identification (`identify`), Rauch–Tung–Striebel state smoothing (`smoother`), and dated shock decompositions (`historical_decomposition`).

## Syntax

```julia
# 1. Orthogonal observation equations and data binding
obs = @observe AnSchorfheideObs begin
    @parameters begin
        gamma_q  = 0.80
        pi_A     = 2.45
        r_A      = 2.85
        sigma_me = 0.05
    end
    @prefilter :none
    dy_obs[t]  ~ (y[t] - y[t - 1]) + z[t] + gamma_q + Normal(0, sigma_me)
    pi_obs[t]  ~ 4.0 * pi[t] + pi_A + Normal(0, sigma_me)
    ffr_obs[t] ~ 4.0 * R[t] + pi_A + r_A + Normal(0, sigma_me)
end
obs_prog = ObservationModel(observables; measurement_error=nothing, trends=nothing,
                            prefilter=:none, hp_lambda=1600.0, name=:obs)
bound    = bind_data(obs, data; prefilter=obs.prefilter, hp_lambda=obs.hp_lambda)
comp     = compile_observation(obs, sol, theta_obs; T_obs=0, econ=nothing, data=nothing)

# 2. Moment-matched univariate priors with optional truncation bounds
priors = @priors begin
    tau     ~ GammaMS(2.0, 0.5)
    kappa   ~ GammaMS(0.33, 0.15)
    psi1    ~ NormalMS(1.50, 0.25) in (1.15, 4.0)
    rho_r   ~ BetaMS(0.75, 0.10; lower=0.05, upper=0.95)
    sigma_r ~ InvGamma1MS(0.15, 0.10)
    mu_y    ~ NormalMS(0.80, 0.20)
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
using MacroEconometricModels

as_nk = @model AS2007NK begin
    @parameters begin
        beta  = 0.99
        tau   = 2.0
        kappa = 0.33
        psi1  = 1.50
        psi2  = 0.125
        rho_r   = 0.75
        rho_g   = 0.85
        rho_z   = 0.65
        sigma_r = 0.15
        sigma_g = 0.50
        sigma_z = 0.40
    end
    @variables y, pi, R, g, z
    @shocks begin
        eps_r ~ Normal(0, sigma_r)
        eps_g ~ Normal(0, sigma_g)
        eps_z ~ Normal(0, sigma_z)
    end
    @equations begin
        :is     => y[t] = 𝔼[y[t + 1]] - (1.0 / tau) * (R[t] - 𝔼[pi[t + 1]] - 𝔼[z[t + 1]]) + g[t] - 𝔼[g[t + 1]]
        :nkpc   => pi[t] = beta * 𝔼[pi[t + 1]] + kappa * (y[t] - g[t])
        :taylor => R[t] = rho_r * R[t - 1] + (1.0 - rho_r) * (psi1 * pi[t] + psi2 * y[t]) + eps_r[t]
        :gov    => g[t] = rho_g * g[t - 1] + eps_g[t]
        :tech   => z[t] = rho_z * z[t - 1] + eps_z[t]
    end
    @steady_state begin
        y = 0.0
        pi = 0.0
        R = 0.0
        g = 0.0
        z = 0.0
    end
end

qd_all = load_example(:fred_qd)
qd_raw = qd_all["1983Q4" => "2007Q4", ["GDPC1", "GDPCTPI", "FEDFUNDS"]]
X_raw  = to_matrix(qd_raw)
Y_us   = hcat(100.0 .* diff(log.(X_raw[:, 1])),
              400.0 .* diff(log.(X_raw[:, 2])),
              X_raw[2:end, 3])
data_us = TimeSeriesData(Y_us;
                         varnames=["dy_obs", "pi_obs", "ffr_obs"],
                         dates=string.(qd_raw.dates[2:end]),
                         frequency=Quarterly)
```

Declare an orthogonal [`@observe`](@ref) measurement block linking US quarterly real GDP growth (`GDPC1`), annualized GDP-deflator inflation (`GDPCTPI`), and the effective federal funds rate (`FEDFUNDS`) over the Great Moderation (1984Q1–2007Q4, 96 quarters) to the three-shock An and Schorfheide (2007) New Keynesian [`Economy`](@ref), then compute the exact `ForwardDiff` Laplace posterior mode via [`estimate_mode`](@ref):

```@example ss_lik
obs_as = @observe AnSchorfheideObs begin
    @parameters begin
        gamma_q  = 0.80
        pi_A     = 2.45
        r_A      = 2.85
        sigma_me = 0.05
    end
    dy_obs[t]  ~ (y[t] - y[t - 1]) + z[t] + gamma_q + Normal(0, sigma_me)
    pi_obs[t]  ~ 4.0 * pi[t] + pi_A + Normal(0, sigma_me)
    ffr_obs[t] ~ 4.0 * R[t] + pi_A + r_A + Normal(0, sigma_me)
end

pr_as = @priors begin
    tau     ~ GammaMS(2.0, 0.5)
    kappa   ~ GammaMS(0.33, 0.15)
    psi1    ~ NormalMS(1.50, 0.25) in (1.15, 4.0)
    rho_r   ~ BetaMS(0.75, 0.10; lower=0.05, upper=0.95)
    rho_g   ~ BetaMS(0.80, 0.10; lower=0.05, upper=0.95)
    rho_z   ~ BetaMS(0.65, 0.12; lower=0.05, upper=0.95)
    sigma_r ~ InvGamma1MS(0.15, 0.10)
    sigma_g ~ InvGamma1MS(0.50, 0.30)
    sigma_z ~ InvGamma1MS(0.40, 0.25)
end

prob_as = EstimationProblem(as_nk, obs_as, data_us; priors=pr_as)
pm_as = estimate_mode(prob_as)
report(pm_as)
```

Evaluate the Rauch–Tung–Striebel Kalman smoother at the posterior mode to extract latent states, structural shocks, and the prediction-error log-likelihood:

```@example ss_lik
sm_as = smoother(prob_as; theta=pm_as.mode)
report(sm_as)
```

## Model Specification

In the three-shock New Keynesian economy of [an_schorfheide2007](@citet), deviations of output ``\hat{y}_t``, quarterly inflation ``\hat{\pi}_t``, and the quarterly nominal policy rate ``\hat{R}_t`` from their balanced-growth steady state evolve under monetary-policy (``\varepsilon_{r,t}``), government-demand (``\varepsilon_{g,t}``), and technology-growth (``\varepsilon_{z,t}``) innovations:

```math
\begin{aligned}
\hat{y}_t &= \mathbb{E}_t[\hat{y}_{t+1}] - \frac{1}{\tau}\bigl(\hat{R}_t - \mathbb{E}_t[\hat{\pi}_{t+1}] - \mathbb{E}_t[\hat{z}_{t+1}]\bigr) + \hat{g}_t - \mathbb{E}_t[\hat{g}_{t+1}], \\
\hat{\pi}_t &= \beta \mathbb{E}_t[\hat{\pi}_{t+1}] + \kappa(\hat{y}_t - \hat{g}_t), \\
\hat{R}_t &= \rho_r \hat{R}_{t-1} + (1 - \rho_r)(\psi_1 \hat{\pi}_t + \psi_2 \hat{y}_t) + \varepsilon_{r,t},
\end{aligned}
```

where:
- ``\tau > 0`` is the inverse intertemporal elasticity of substitution and ``\beta \in (0, 1)`` is the household discount factor,
- ``\kappa > 0`` is the New Keynesian Phillips curve slope linking inflation to marginal cost ``\hat{y}_t - \hat{g}_t``,
- ``\rho_r \in [0, 1)``, ``\psi_1 > 1``, and ``\psi_2 \ge 0`` govern interest-rate smoothing and Taylor-rule responses to inflation and output,
- ``\hat{g}_t = \rho_g \hat{g}_{t-1} + \varepsilon_{g,t}`` and ``\hat{z}_t = \rho_z \hat{z}_{t-1} + \varepsilon_{z,t}`` follow stationary AR(1) processes driven by i.i.d. Gaussian innovations with standard deviations ``(\sigma_r, \sigma_g, \sigma_z)``.

Given a solved first-order model and [`ObservationModel`](@ref), [`compile_observation`](@ref) constructs an observation-augmented linear Gaussian state space whose parameter vector partitions statically into four disjoint blocks ``\theta = (\theta_{\text{ss}}, \theta_{\text{dyn}}, \theta_{\text{shock}}, \theta_{\text{obs}})``:

```math
\begin{aligned}
\tilde{x}_t &= \tilde{G}_1(\theta_{\text{ss}}, \theta_{\text{dyn}}) \, \tilde{x}_{t-1} + \tilde{B}(\theta_{\text{ss}}, \theta_{\text{dyn}}, \theta_{\text{shock}}) \, \varepsilon_t,
\qquad \varepsilon_t \sim \mathcal{N}\!\bigl(0,\, Q(\theta_{\text{shock}})\bigr), \\
y_t^{\text{obs}} &= d(\theta_{\text{ss}}, \theta_{\text{obs}}) + \tau_t(\theta_{\text{obs}}) + Z(\theta_{\text{ss}}, \theta_{\text{dyn}}, \theta_{\text{obs}}) \, \tilde{x}_t + v_t,
\qquad v_t \sim \mathcal{N}\!\bigl(0,\, H(\theta_{\text{obs}})\bigr),
\end{aligned}
```

where:
- ``\tilde{x}_t`` is the observation-augmented state vector (core structural states plus observation-side lag states such as ``\hat{y}_{t-1}`` created without mutating `Economy`),
- ``\tilde{G}_1`` and ``\tilde{B}`` are the state transition and shock-impact matrices with structural innovation covariance ``Q(\theta_{\text{shock}})``,
- ``y_t^{\text{obs}} \in \mathbb{R}^{n_{\text{obs}}}`` holds the observed US series matched by name (`dy_obs`, `pi_obs`, `ffr_obs`), handling `NaN` missing entries via partial Kalman updates [durbin_koopman2012](@cite),
- ``d(\theta_{\text{ss}}, \theta_{\text{obs}}) = (\gamma_q, \pi_A, \pi_A + r_A)'`` collects steady-state growth, inflation, and nominal-rate offsets while ``\tau_t(\theta_{\text{obs}})`` represents optional deterministic trends,
- ``Z(\theta_{\text{ss}}, \theta_{\text{dyn}}, \theta_{\text{obs}})`` maps latent states, lags, and expectations to observables, and ``H(\theta_{\text{obs}}) \succeq 0`` is the measurement-error covariance.

The Kalman prediction-error decomposition yields the exact Gaussian log-likelihood

```math
\log L(\theta \mid Y) = -\frac{1}{2} \sum_{t=1}^{T} \left[ n_t \ln(2\pi) + \ln \lvert F_t(\theta) \rvert + \nu_t(\theta)' F_t(\theta)^{-1} \nu_t(\theta) \right],
```

where:
- ``\nu_t(\theta) = y_t^{\text{obs}} - d - \tau_t - Z \tilde{x}_{t|t-1}`` is the date-``t`` forecast error over the ``n_t`` non-missing observables,
- ``F_t(\theta) = Z P_{t|t-1} Z' + H`` is the one-step-ahead innovation covariance initialized at the discrete Lyapunov stationary covariance ``P_{1|0}``.

## Empirical Usage

### Orthogonal Measurement Specification

Because measurement equations reside exclusively inside [`@observe`](@ref), changing growth definitions, switching from diagonal `+ Normal(0, sigma_me)` errors to a correlated `@covariance cholesky [l11 0.0; l21 l22]` matrix, or changing the estimated parameter list never recompiles `as_nk`. Six native moment-matched prior constructors (`NormalMS`, `BetaMS`, `GammaMS`, `InvGamma1MS`, `InvGamma2MS`, `UniformMS`) compile directly into [`PriorSpec`](@ref) with exact truncated log-normalizing constants when bounded by `in (lo, hi)`:

```@example ss_lik
report(prob_as)
```

### Pure Maximum Likelihood

Omitting `priors` in [`EstimationProblem`](@ref) estimates the persistence and shock-scale parameters by frequentist maximum likelihood using `MLE()`, returning the exact Hessian-based inverse Fisher covariance alongside the maximized Kalman log-likelihood while fixing the weakly curved structural slopes ``(\tau, \kappa, \psi_1)`` at their baseline calibration:

```@example ss_lik
prob_mle = EstimationProblem(as_nk, obs_as, data_us;
                             param_names=[:rho_r, :rho_g, :rho_z, :sigma_r, :sigma_g, :sigma_z],
                             theta0=[0.75, 0.80, 0.65, 0.15, 0.50, 0.40])
fit_mle = estimate(prob_mle, MLE(; optimizer=:lbfgs, transform=true))
report(fit_mle)
```

The estimated Great Moderation sample exhibits strong monetary-policy inertia (``\hat{\rho}_r``), persistent demand shocks (``\hat{\rho}_g``), and moderate quarterly productivity-growth persistence (``\hat{\rho}_z``), matching the empirical findings of [an_schorfheide2007](@citet).

### Local Identification Rank Test

Before sampling a posterior, [`identify`](@ref) evaluates the local-identification rank criterion on the Jacobian of analytical observable means and autocovariances ``m(\theta)`` up to lag `n_lags` via exact `ForwardDiff` differentiation:

```@example ss_lik
pr_id = @priors begin
    rho_r   ~ BetaMS(0.75, 0.10; lower=0.05, upper=0.95)
    rho_g   ~ BetaMS(0.80, 0.10; lower=0.05, upper=0.95)
    rho_z   ~ BetaMS(0.65, 0.12; lower=0.05, upper=0.95)
    sigma_r ~ InvGamma1MS(0.15, 0.10)
    sigma_g ~ InvGamma1MS(0.50, 0.30)
    sigma_z ~ InvGamma1MS(0.40, 0.25)
end
prob_id = EstimationProblem(as_nk, obs_as, data_us; priors=pr_id)
idd = identify(prob_id; n_lags=4)
report(idd)
```

Full column rank confirms that all six persistence and volatility parameters are locally identified from the joint autocovariances of US output growth, inflation, and the federal funds rate.

### Dated Historical Shock Decomposition

Evaluating [`historical_decomposition`](@ref) at the posterior mode propagates the RTS-smoothed monetary, demand, and technology innovations forward along the calendar-dated Great Moderation window (`1984-03-01` through `2007-12-01`) to attribute US output growth, inflation, and interest-rate movements period by period:

```@example ss_lik
hd_as = historical_decomposition(prob_as; theta=pm_as.mode)
report(hd_as)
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
| `n_lags` | `Int` | `5` | Autocovariance lags differentiated in `identify(prob)`. |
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
- the generalized Sylvester equation for ``\mathrm{d}G_1`` is solved by Kronecker LU for ``n \le 24`` and real Bartels–Stewart Schur back-substitution for larger systems, feeding machine-precision dual state-space matrices directly into the Kalman recursion and Laplace Hessian [an_schorfheide2007](@cite).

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
