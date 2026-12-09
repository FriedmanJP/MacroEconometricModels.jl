# [Structural Estimation & Filtering](@id structural_estimation)

`MacroEconometricModels.jl` separates structural economic theory ([`Economy`](@ref)) from empirical measurement ([`@observe`](@ref) / [`ObservationModel`](@ref)), prior beliefs ([`@priors`](@ref) / [`PriorSpec`](@ref)), and estimation algorithms ([`EstimationProblem`](@ref) + [`estimate`](@ref)). Swapping observables, growth transformations, survey expectations, measurement errors, or priors never mutates or recompiles the underlying `Economy`, and every likelihood, filter, smoother, and diagnostic shares one unified state-space pipeline across representative-agent, heterogeneous-agent, and rational-inattention models.

## Syntax

```julia
# 1. Orthogonal observation equations & data binding
obs = @observe [Name] begin
    @parameters begin
        mu_y = 0.4
        sigma_me = 0.05
    end
    @prefilter :none
    @covariance cholesky [l11 0.0; l21 l22]   # optional full PSD H(θ_obs)
    dy_obs[t] ~ 100.0 * (y[t] - y[t - 1]) + mu_y + Normal(0, sigma_me)
    pi_exp[t] ~ 𝔼[pi[t + 1] | :firms] + Normal(0, sigma_me)
end

obs = ObservationModel(observables; measurement_error=nothing, trends=nothing,
                       prefilter=:none, hp_lambda=1600.0, name=:obs)
bound = bind_data(obs, data; prefilter=obs.prefilter, hp_lambda=obs.hp_lambda)
comp  = compile_observation(obs, sol, theta_obs; T_obs=0, econ=nothing, data=nothing)

# 2. Declarative priors & moment-matched constructors
priors = @priors begin
    rho    ~ BetaMS(0.7, 0.1)
    phi_pi ~ NormalMS(1.5, 0.25) in (1.01, 5.0)
    sigma  ~ InvGamma1MS(0.01, 0.05)
    (a, b) ~ MvNormal([0.5, 0.5], [0.04 0.01; 0.01 0.04]) in (0.0, 0.99)
end
# Constructors: NormalMS, BetaMS, GammaMS, InvGamma1MS, InvGamma2MS, UniformMS, JointPrior

# 3. Unified estimation container & typed estimators
prob = EstimationProblem(model, obs, data;
                         priors=nothing, moments=nothing, prefilter=nothing,
                         hp_lambda=1600.0, solver=nothing, theta0=nothing,
                         param_names=nothing, measurement_error=nothing,
                         ri_param_builder=nothing, ri_estimate_param=:capacity)

pm  = estimate_mode(prob; optimizer=:lbfgs, transform=true, f_reltol=1e-8, max_iter=500)
res = estimate(prob, algo; rng=Random.default_rng(), seed=nothing)
# algo ∈ {MLE(), SMC(), SMC2(), RWMH(), DSGEVAR(), IRFMatching(), SMM(), AnalyticalGMM()}

# 4. Direct convenience estimators & post-estimation filtering / diagnostics
res_freq  = estimate_dsge(spec, data, param_names; method=:irf_matching)
res_bayes = estimate_dsge_bayes(spec, data, theta0; priors=priors_dict, method=nothing)
res_dvar  = estimate_dsge_var(sol_or_spec, Y, p; lambda=:auto)

sm   = smoother(prob; theta=prob.theta0)
hd   = historical_decomposition(prob; theta=prob.theta0)
lml  = marginal_likelihood(res_bayes; method=:stored, proposal=:normal, df=5)
ppc  = posterior_predictive_check(res_bayes; data=nothing, n_draws=200)
pp   = posterior_predictive(res_bayes; n_draws=100, h=0)
idd  = identify(prob; theta=prob.theta0, n_lags=5, tol_rel=1e-6)
```

## Quick Start

```@setup est
using MacroEconometricModels, Distributions, LinearAlgebra, Random, Statistics
rng = Xoshiro(2026)

nk_econ = @model EstNK begin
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
T_sim = 40
sim_raw = simulate(sol_true, T_sim + 1; rng=rng)
G1_pi = sol_true.G1[2, :]

dy_obs = [100.0 * (sim_raw[t, 1] - sim_raw[t - 1, 1]) + 0.4 + 0.05 * randn(rng) for t in 2:(T_sim + 1)]
pi_obs = [400.0 * sim_raw[t, 2] + 0.05 * randn(rng) for t in 2:(T_sim + 1)]
pi_exp = [400.0 * dot(G1_pi, sim_raw[t, :]) + 0.05 * randn(rng) for t in 2:(T_sim + 1)]

data_nk = TimeSeriesData(hcat(dy_obs, pi_obs, pi_exp);
                         varnames=["dy_obs", "pi_obs", "pi_exp_obs"])
```

Given a structural New Keynesian [`Economy`](@ref) (`nk_econ`) and a [`TimeSeriesData`](@ref) panel (`data_nk`) containing first-differenced output growth (`dy_obs`), annualized inflation (`pi_obs`), and one-step-ahead survey expectations (`pi_exp_obs`), declare orthogonal [`@observe`](@ref) and [`@priors`](@ref) blocks and confirm [`PartitionedLikelihood`](@ref) skips redundant steady-state and rational-expectations solves across parameter blocks:

```@example est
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
(n_obs = length(obs_nk.equations), n_priors = length(pr_nk.param_names))
```

```@example est
prob_nk = EstimationProblem(nk_econ, obs_nk, data_nk; priors=pr_nk)
pl = PartitionedLikelihood(prob_nk)
ll_base = pl([0.75, 0.01, 0.40])
ll_obs  = pl([0.75, 0.01, 0.45])   # θ_obs only: skips both SS and RE solves
ll_shk  = pl([0.75, 0.015, 0.45])  # θ_shock only: skips both SS and RE solves
ll_dyn  = pl([0.70, 0.015, 0.45])  # θ_dyn: skips SS solve
(ss_solves = pl.ss_solves[], dyn_solves = pl.dyn_solves[], loglik = round(ll_base; digits=2))
```

Compute the exact `ForwardDiff` Laplace posterior mode ([`estimate_mode`](@ref)):

```@example est
pm_nk = estimate_mode(prob_nk)
pm_nk
```

Sample the full posterior by tempered Sequential Monte Carlo ([`SMC`](@ref)) and inspect the prior-to-posterior summary and log marginal likelihood:

```@example est
fit_smc = estimate(prob_nk, SMC(; n_smc=32, n_mh_steps=1); rng=Xoshiro(101))
report(fit_smc)
```

Run the Rauch–Tung–Striebel Kalman smoother and historical shock decomposition at the posterior mode:

```@example est
sm_nk = smoother(prob_nk; theta=pm_nk.mode)
hd_nk = historical_decomposition(prob_nk; theta=pm_nk.mode)
report(sm_nk)
```

## Specification & Usage

Every solved structural model (first-order perturbation, sequence-space Jacobian, or rational-inattention Kalman system) compiles together with an [`ObservationModel`](@ref) into a linear Gaussian state space with an explicit static parameter partition ``\theta = (\theta_{\text{ss}}, \theta_{\text{dyn}}, \theta_{\text{shock}}, \theta_{\text{obs}})``:

```math
\begin{aligned}
\tilde{x}_t &= \tilde{G}_1(\theta_{\text{ss}}, \theta_{\text{dyn}}) \, \tilde{x}_{t-1} + \tilde{B}(\theta_{\text{ss}}, \theta_{\text{dyn}}, \theta_{\text{shock}}) \, \varepsilon_t, \qquad \varepsilon_t \sim \mathcal{N}\!\bigl(0,\, Q(\theta_{\text{shock}})\bigr) \\
y_t^{\text{obs}} &= d(\theta_{\text{ss}}, \theta_{\text{obs}}) + \tau_t(\theta_{\text{obs}}) + Z(\theta_{\text{ss}}, \theta_{\text{dyn}}, \theta_{\text{obs}}) \, \tilde{x}_t + v_t, \qquad v_t \sim \mathcal{N}\!\bigl(0,\, H(\theta_{\text{obs}})\bigr)
\end{aligned}
```

where:
- ``\tilde{x}_t`` is the observation-augmented state vector (core model states plus any observation-only lags ``s_{t-k}``, impact feed-through states, or sticky-information consensus forecast states created inside `compile_observation`),
- ``\tilde{G}_1`` and ``\tilde{B}`` are the state transition and structural shock-impact matrices, with structural innovation covariance ``Q(\theta_{\text{shock}})``,
- ``y_t^{\text{obs}} \in \mathbb{R}^{n_{\text{obs}}}`` is the vector of observed series matched by column name when binding a [`TimeSeriesData`](@ref) (preserving `NaN` missing values during Kalman updates),
- ``d(\theta_{\text{ss}}, \theta_{\text{obs}})`` collects steady-state offsets and constant drift intercepts, while ``\tau_t(\theta_{\text{obs}})`` carries deterministic linear (``t``) or quadratic (``t^2``) trends,
- ``Z(\theta_{\text{ss}}, \theta_{\text{dyn}}, \theta_{\text{obs}})`` maps states, lags, and survey expectations (``\mathbb{E}[x_{t+h} \mid \text{channel}, t-k]``) to observables, and ``H(\theta_{\text{obs}}) \succeq 0`` is the measurement-error covariance.

### Orthogonal Observation Models (`@observe`)

Measurement equations belong strictly inside [`@observe`](@ref), never inside `@model`:
- **Growth rates and lags**: Expressions such as `100.0 * (y[t] - y[t - 1]) + mu_y` augment only the observation-side state vector inside [`compile_observation`](@ref), leaving `nk_econ` unchanged (`prob1.model === prob2.model`).
- **Survey expectations and revisions**: Terms `𝔼[pi[t + 1] | :firms]` and lagged revisions `𝔼[pi[t + 1] | :firms, t - 1]` (or `𝔼[pi[t + 1] | firms[t - 1]]`) resolve automatically across `FullInformation`, `CognitiveDiscounting`, `StickyInformation`, and `Shannon` rational inattention.
- **Measurement covariance and prefilters**: Additive `+ Normal(0, sigma_me)` builds diagonal ``H(\theta_{\text{obs}})``, `@covariance cholesky [l11 0.0; l21 l22]` enforces positive semidefiniteness via ``H = L L'``, and `@prefilter :demean` (or `:first_diff`, `:hp`, `:hamilton`, `:bk`) attaches a reversible `PrefilterSpec` inverted automatically by `forecast` and `posterior_predictive`.

### Moment-Matched & Joint Priors (`@priors`)

The [`@priors`](@ref) macro compiles univariate and multivariate priors into an immutable [`PriorSpec`](@ref) carrying exact `Distributions.truncated` log-normalizing constants whenever explicit bounds `in (lo, hi)` or `∈ (lo, hi)` narrow natural support. Six moment-matched `(mean, std)` constructors simplify specification:
- `NormalMS(mean, std; lower=-Inf, upper=Inf)` — Normal (truncated when finite bounds are supplied).
- `BetaMS(mean, std; lower=0.0, upper=1.0)` — Beta on `(0, 1)` or generalized shifted/scaled Beta on `(lower, upper)`.
- `GammaMS(mean, std; lower=0.0, upper=Inf)` — Gamma on `(0, ∞)` with optional truncation.
- `InvGamma1MS(mean, std)` — type-1 Inverse-Gamma (`InverseGamma1`) on a **standard deviation** ``\sigma``.
- `InvGamma2MS(mean, std)` — type-2 Inverse-Gamma (`InverseGamma`) on a **variance** ``\sigma^2``.
- `UniformMS(lower, upper)` or `UniformMS(; mean, std)` — Uniform on `(lower, upper)`.

Multivariate prior blocks use tuple targets `(p1, p2) ~ MvNormal(mu, Sigma) in (lo, hi)` stored as [`JointPrior`](@ref) entries. Pairwise prior-to-posterior overlap diagnostics (`prior_posterior_overlap`) flag parameters whose posteriors remain driven by the prior:

![Prior and posterior overlap identification diagnostic across structural parameters](assets/plots/prior_posterior.svg)
![Prior and posterior overlap identification diagnostic across structural parameters (dark)](assets/plots/prior_posterior_dark.svg)

### Partitioned Likelihoods, Estimators & Diagnostics

[`PartitionedLikelihood`](@ref) inspects the static partition `(ss_idx, dyn_idx, shock_idx, obs_idx)` so evaluations that move only ``\theta_{\text{obs}}`` or ``\theta_{\text{shock}}`` skip both steady-state and rational-expectations solves, while evaluations moving ``\theta_{\text{dyn}}`` skip steady-state solves. The same `EstimationProblem` dispatches cleanly across frequentist (`MLE`, `AnalyticalGMM`, `IRFMatching`, `SMM`), Bayesian (`SMC`, `SMC2`, `RWMH`, `DSGEVAR`), identification (`identify`), and post-estimation (`smoother`, `marginal_likelihood`, `posterior_predictive_check`) verbs:

```@example est
pr_id = @priors begin
    kappa   ~ GammaMS(0.15, 0.05)
    rho_a   ~ BetaMS(0.70, 0.10)
    sigma_a ~ InvGamma1MS(0.01, 0.01)
end
prob_id = EstimationProblem(nk_econ, obs_nk, data_nk; priors=pr_id)
idd = identify(prob_id; n_lags=2)

(same_economy = prob_id.model === nk_econ,
 rank = idd.rank,
 identified = idd.identified,
 lml_smc = round(fit_smc.log_marginal_likelihood; digits=2),
 sm_loglik = round(sm_nk.log_likelihood; digits=2),
 hd_periods = hd_nk.T_eff)
```

Swapping the parameter list into `prob_id` reuses the exact same compiled `Economy` instance (`same_economy = true`) with zero recompilation. Local identification (`identify`) confirms full column rank (`rank = 3`, `identified = true`) across the three structural parameters using exact `ForwardDiff` moment Jacobians, while `smoother` and `historical_decomposition` recover the forward-pass log-likelihood and period-by-period shock contributions (and [`posterior_predictive`](@ref) / [`posterior_predictive_check`](@ref) evaluate predictive fit on replicated data).

Posterior parameter draws propagate directly into structural impulse response bands via `irf(fit_smc, H)` and into historical shock decompositions via `historical_decomposition`:

![Bayesian structural impulse responses propagating posterior parameter uncertainty](assets/plots/dsge_bayes_irf.svg)
![Bayesian structural impulse responses propagating posterior parameter uncertainty (dark)](assets/plots/dsge_bayes_irf_dark.svg)

![Historical shock decomposition attributing observed fluctuations to structural shocks](assets/plots/dsge_hd.svg)
![Historical shock decomposition attributing observed fluctuations to structural shocks (dark)](assets/plots/dsge_hd_dark.svg)

## Options

### `EstimationProblem` & `MLE` / `estimate_mode`

| Keyword | Type | Default | Description |
|---|---|---|---|
| `priors` | `Union{Nothing,PriorSpec,DSGEPrior,AbstractDict}` | `nothing` | Prior specification required by Bayesian estimators (`SMC`, `SMC2`, `RWMH`, `DSGEVAR`). |
| `prefilter` | `Union{Nothing,Symbol}` | `nothing` | Override observation prefilter (`:none`, `:demean`, `:first_diff`, `:hp`, `:hamilton`, `:bk`). |
| `hp_lambda` | `Real` | `1600.0` | Hodrick–Prescott smoothing parameter when `prefilter === :hp`. |
| `solver` | `Union{Nothing,AbstractSolver}` | `nothing` | Structural solver (auto-selects `Perturbation(; order=1)`, `SSJ()`, or `RationalInattention()`). |
| `theta0` | `Union{Nothing,AbstractVector,AbstractDict,NamedTuple}` | `nothing` | Starting parameter vector (order-independent when passed as `Dict` or `NamedTuple`). |
| `optimizer` | `Symbol` | `:lbfgs` | Mode optimizer (`:lbfgs`, `:bfgs`, or `:nelder_mead`). |
| `transform` | `Bool` | `true` | Map bounded parameters to unconstrained space via `ParameterTransform` with log-Jacobian. |
| `f_reltol` | `Real` | `1e-8` | Relative objective convergence tolerance in `MLE` and `estimate_mode`. |
| `max_iter` | `Int` | `500` | Maximum optimization iterations for `MLE`, `IRFMatching`, `SMM`, and `AnalyticalGMM`. |

### Bayesian (`SMC`, `SMC2`, `RWMH`, `DSGEVAR`) & Moment Estimators

| Keyword | Type | Default | Description |
|---|---|---|---|
| `n_smc` | `Int` | `500` (`200` in `SMC2`) | Number of outer parameter particles in `SMC` / `SMC2`. |
| `n_particles` | `Int` | `200` (`500` in `estimate_dsge_bayes`) | Inner bootstrap particle filter count ``N_x`` in `SMC2` (or SMC count in `DSGEVAR`). |
| `n_mh_steps` | `Int` | `1` | Metropolis–Hastings mutation steps per tempering stage in `SMC` / `SMC2`. |
| `ess_target` | `Real` | `0.5` | Target ESS fraction ``\tau \in (0, 1)`` governing adaptive tempering and resampling. |
| `n_blocks` | `Int` | `1` | Random parameter blocks per mutation sweep in `SMC` / `SMC2`. |
| `delayed_acceptance` | `Bool` | `false` | Enable single-solve two-stage delayed acceptance in `SMC2` (`Christen & Fox 2005`). |
| `n_screen` | `Union{Nothing,Int}` | `nothing` | Screening PF particle count under `delayed_acceptance=true` (`nothing` auto-sizes). |
| `max_stages` | `Int` | `500` | Maximum tempering stages before terminating `SMC` / `SMC2`. |
| `min_dphi` | `Real` | `1e-10` | Minimum tempering increment ``\Delta\phi`` guard in adaptive bisection. |
| `n_draws` | `Int` | `2000` (`400` in `DSGEVAR`) | Total MCMC draws per chain in `RWMH` (or posterior draws in `DSGEVAR`). |
| `burnin` | `Int` | `500` (`150` in `DSGEVAR`) | Initial adaptation/burn-in draws discarded unless `keep_burnin=true`. |
| `n_chains` | `Int` | `1` | Number of independent parallel MCMC chains in `RWMH`. |
| `keep_burnin` | `Bool` | `false` | Retain burn-in draws in `BayesianDSGE.theta_draws`. |
| `proposal` | `Symbol` | `:adaptive` | RWMH covariance scheme: `:adaptive` (rolling covariance) or `:mode` (Laplace inverse Hessian). |
| `proposal_scale` | `Real` | `0.05` | Initial random-walk proposal standard deviation when `proposal === :adaptive`. |
| `adapt_interval` | `Int` | `100` | Iterations between proposal covariance and step-scale updates during burn-in. |
| `p` | `Int` | `4` | VAR lag order in `DSGEVAR`. |
| `lambda` | `Union{Symbol,Real}` | `1.0` (`:auto` in `estimate_dsge_var`) | DSGE prior tightness ``\lambda`` (`:auto` maximizes marginal data density). |
| `include_intercept` | `Bool` | `true` | Include constant intercept in `DSGEVAR` reduced-form equations. |
| `measurement_jitter` | `Real` | `1e-8` | Diagonal jitter ensuring positive-definite theoretical autocovariance matrices in `DSGEVAR`. |
| `horizon` | `Int` | `20` | Impulse response matching horizon in `IRFMatching`. |
| `n_sim` | `Int` | `5` | Common-random-number simulation paths averaged per objective evaluation in `SMM`. |
| `T_sim` | `Int` | `500` | Simulation sample length per path in `SMM`. |
| `n_lags` | `Int` | `2` (`5` in `identify`) | Autocovariance lags matched in `AnalyticalGMM` / `SMM` or differentiated in `identify`. |

## Stored Results

| Type | Key Fields | Accessors & Post-Estimation Verbs |
|---|---|---|
| `ObservationModel{T}` | `name`, `equations`, `obs_names`, `params`, `cov_mode`, `cov_exprs`, `cov_is_cholesky`, `prefilter`, `hp_lambda` | `length`, `observation_param_defaults`, `bind_data`, `compile_observation` |
| `PriorSpec{T}` | `param_names`, `marginals`, `joints`, `joint_indices`, `lower`, `upper`, `transform` | `length`, `logprior`, `sample_prior`, `prior_mean` |
| `EstimationProblem` | `model`, `observation`, `data`, `raw_data`, `dates`, `priors`, `moments`, `prefilter`, `solver`, `theta0`, `param_names`, `partition` | `PartitionedLikelihood`, `estimate`, `estimate_mode`, `identify`, `to_abcd`, `check_invertibility`, `smoother`, `historical_decomposition` |
| `PosteriorMode{T}` | `mode`, `inv_hessian`, `hessian`, `log_posterior`, `log_likelihood`, `laplace_log_ml`, `param_names`, `converged`, `n_iterations` | `show` (renders Laplace mode & standard-error table) |
| `BayesianDSGE{T}` | `theta_draws`, `log_posterior`, `param_names`, `priors`, `log_marginal_likelihood`, `method`, `acceptance_rate`, `ess_history`, `phi_schedule`, `spec`, `solution`, `state_space`, `n_failed_draws`, `n_lik_evals`, `solved_at`, `prefilter`, `n_chains`, `manifest` | `StatsAPI.coef`, `StatsAPI.islinear`, `posterior_summary`, `prior_posterior_table`, `marginal_likelihood`, `bayes_factor`, `posterior_predictive`, `posterior_predictive_check`, `forecast`, `irf`, `report` |
| `DSGEVARPosterior{T}` | `B_draws`, `Sigma_draws`, `B0_draws`, `lambda`, `log_marginal_likelihood`, `n_draws`, `p`, `n`, `method`, `theta_draws`, `param_names`, `acceptance_rate`, `dsge_prior`, `manifest` | `report`, `marginal_likelihood` |
| `DSGEEstimation{T}` | `theta`, `vcov`, `param_names`, `method`, `J_stat`, `J_pvalue`, `solution`, `converged` | `StatsAPI.coef`, `StatsAPI.vcov`, `StatsAPI.stderror`, `StatsAPI.dof`, `StatsAPI.islinear`, `report` |
| `KalmanSmootherResult{T}` | `smoothed_states`, `smoothed_covariances`, `smoothed_shocks`, `filtered_states`, `predicted_states`, `log_likelihood` | `report` (for RI models, `smoother(prob)` returns `(smoother, latent_states, beliefs, ri_noise)`) |
| `HistoricalDecomposition{T}` | `contributions`, `initial_conditions`, `actual`, `shocks`, `T_eff`, `variables`, `shock_names`, `method`, `dates` | `report`, `plot_result`, `verify_decomposition` |
| `PosteriorPredictiveCheck{T}` | `stat_names`, `observed`, `replicated`, `p_values`, `n_draws`, `n_effective` | `show` (compares observed vs replicated summary moments) |
| `IdentificationDiagnostics{T}` | `param_names`, `theta`, `rank`, `n_params`, `n_moments`, `n_lags`, `singular_values`, `tol`, `nullspace`, `identified` | `show` (reports local rank and unidentifiable directions) |

## Methods & Formulas

### Partitioned Exact-AD Kalman Likelihood & Implicit Differentiation

On flat first-order representative-agent `Economy` models, [`PartitionedLikelihood`](@ref) propagates `ForwardDiff.Dual` parameter vectors analytically through the compiled `TapeKernel` without differentiating an eigensolver. Differentiating the steady-state residual ``F(y^*, y^*, y^*, 0, \theta) = 0`` and the first-order equilibrium condition ``(J_{\text{lead}} G_1 + J_{\text{cur}}) G_1 + J_{\text{lag}} = 0`` yields two linear matrix equations solved per directional derivative:

```math
\begin{aligned}
\bigl(J_{\text{lead}} + J_{\text{cur}} + J_{\text{lag}}\bigr)\, dy^* &= -J_\theta \, d\theta \\
\bigl(J_{\text{lead}} G_1 + J_{\text{cur}}\bigr)\, dG_1 + J_{\text{lead}}\, dG_1\, G_1 &= -\bigl(dJ_{\text{lead}}\, G_1^2 + dJ_{\text{cur}}\, G_1 + dJ_{\text{lag}}\bigr)
\end{aligned}
```

where:
- ``J_{\text{lead}}, J_{\text{cur}}, J_{\text{lag}}`` are the exact Jacobian blocks of the structural residual with respect to ``y_{t+1}``, ``y_t``, and ``y_{t-1}`` evaluated at ``(y^*, \theta)``,
- ``dJ_{\text{lead}}, dJ_{\text{cur}}, dJ_{\text{lag}}`` are their total directional derivatives along ``(dy^*, d\theta)`` computed via nested forward-mode AD,
- ``G_1`` is the primal rational-expectations transition matrix, and the generalized Sylvester system for ``dG_1`` is solved by Kronecker LU for ``n \le 24`` and complex Schur back-substitution for larger systems.

The resulting dual state-space matrices feed directly into the prediction-error Kalman filter, supplying machine-precision gradients and Hessians to [`estimate_mode`](@ref) (Laplace marginal likelihood) and [`identify`](@ref) (Iskrev local rank test) while eliminating finite-difference step-size noise.

### Tempered SMC, SMC² Delayed Acceptance & Post-Exchange Rejuvenation

[`SMC`](@ref) bridges from the prior (``\phi_0 = 0``) to the posterior (``\phi_P = 1``) along an adaptive tempering schedule chosen so that effective sample size satisfies ``\mathrm{ESS}(\phi_n) = \tau N`` ([herbst_schorfheide2014](@cite), [herbst_schorfheide2015](@cite)), yielding an unbiased estimate of the log marginal data density:

```math
\log \hat{p}(Y) = \sum_{n=1}^{P} \log\!\left(\sum_{j=1}^{N} \tilde{w}_{n-1}^{(j)} \exp\!\Bigl((\phi_n - \phi_{n-1}) \log \hat{L}\bigl(\theta_{n-1}^{(j)}\bigr)\Bigr)\right)
```

where:
- ``\tilde{w}_{n-1}^{(j)}`` are the normalized particle weights at the end of stage ``n-1`` (equal to ``1/N`` after systematic resampling),
- ``\phi_n \in [0, 1]`` is the tempering exponent at stage ``n`` found by bisection subject to `min_dphi`,
- ``\log \hat{L}(\theta)`` is the exact Kalman log-likelihood in `SMC`, or the unbiased bootstrap particle-filter estimate with ``N_x`` state particles in nonlinear `SMC2`.

Under [`SMC2`](@ref) ([chopin_jacob_papaspiliopoulos2013](@cite)), two invariants govern efficiency and posterior exactness:
1. **Single-solve two-stage delayed acceptance** (`delayed_acceptance=true`, [christen_fox2005](@cite)): Each mutation proposal solves the nonlinear perturbation or projection model at most once, runs a cheap screening particle filter (`n_screen` particles) on that state space to reject poor proposals early, and evaluates the full ``N_x``-particle filter on the identical solved state space only for proposals surviving Stage 1, preserving exact detailed balance.
2. **Adaptive ``N_x`` exchange step with post-exchange PMMH rejuvenation**: Whenever mutation acceptance drops and probed particle-filter log-likelihood variance exceeds target bounds, ``N_x`` doubles, the screening workspace pool resizes consistently, an exact exchange step refreshes all stored ``\log \hat{L}(\theta^{(j)})`` (and screening likelihoods in a single solve per particle), and a mandatory post-exchange PMMH rejuvenation pass restores particle diversity after exchange reweighting.

### DSGE-VAR(``\lambda``) & Model Diagnostics

[`DSGEVAR`](@ref) ([del_negro_schorfheide2004](@cite), [del_negro_etal2007](@cite)) forms a conjugate Normal-Inverse-Wishart dummy-observation prior centered at the population autocovariances of the solved structural economy (RA, HA, or RI via `to_abcd`) scaled by tightness ``\lambda``. Profiling ``\log p(Y \mid \lambda)`` (`lambda=:auto`) quantifies model misspecification relative to an unrestricted VAR. On rational-inattention problems (`RationalInattentionProblem`), `estimate(prob, MLE())` additionally reports the exact boundary-mixture ``\tfrac{1}{2}\chi^2(0) + \tfrac{1}{2}\chi^2(1)`` likelihood-ratio test against full-information rational expectations.

### Typed Error Diagnostics

- `StochasticSingularityError`: raised when `n_obs > n_shocks` with zero measurement error ``H = 0``.
- `SpecificationError`: raised on malformed `@observe` / `@priors` syntax, unknown observable symbols, nonlinear products of model variables in measurement equations, or calling `SMC2` on an unsupported multi-block model.
- `ArgumentError`: raised when `bind_data` encounters a missing `TimeSeriesData` column, when `SMC2` receives non-positive-definite ``H``, or when a Bayesian estimator is called without `priors`.
- `DSGESolveError` / `ConvergenceError`: caught per parameter draw inside likelihood evaluations (counted in `n_failed_draws` and assigned log-likelihood ``-\infty``), or raised if neither the posterior mean nor the highest-posterior draw admits a determinate solution.

## References

- [an_schorfheide2007](@cite)
- [chopin_jacob_papaspiliopoulos2013](@cite)
- [christen_fox2005](@cite)
- [del_negro_schorfheide2004](@cite)
- [del_negro_etal2007](@cite)
- [fernandez_villaverde_rubio_ramirez_sargent_watson2007](@cite)
- [geweke1999](@cite)
- [herbst_schorfheide2014](@cite)
- [herbst_schorfheide2015](@cite)

**See also**: [DSL Overview](@ref dsl_overview), [Perturbation Solvers](@ref solvers_perturbation), [Global Solvers & Constraints](@ref solvers_global), [Heterogeneous Agents](@ref heterogeneous_agents), [Rational Inattention](@ref rational_inattention), [Structural Macro v1 to v2 Migration Cookbook](@ref dsge_migration_v2).
