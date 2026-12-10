# [Impulse-Response Minimum-Distance Estimation](@id impulse_response_matching)

Limited-information structural estimation matches selected model-implied dynamic statistics—empirical impulse responses, analytical autocovariances, simulated moments, or Euler-equation orthogonality conditions—without requiring a fully specified likelihood over every macroeconomic shock [christiano_eichenbaum_evans2005, hansen1982, hansen_singleton1982, duffie_singleton1993](@cite). `MacroEconometricModels.jl` supports limited-information estimation through both the unified [`EstimationProblem`](@ref) pipeline (`IRFMatching`, `AnalyticalGMM`, `SMM`) and the direct [`estimate_dsge`](@ref) interface (`:irf_matching`, `:analytical_gmm`, `:smm`, `:euler_gmm`), returning [`DSGEEstimation`](@ref) objects with sandwich standard errors and Hansen overidentification ``J``-tests.

## Syntax

```julia
# Unified EstimationProblem frequentist moment estimators
fit_irf  = estimate(prob, IRFMatching(; horizon=20, weighting=:diagonal,
                                      optimizer=:lbfgs, max_iter=500))
fit_agmm = estimate(prob, AnalyticalGMM(; n_lags=2, weighting=:identity,
                                        optimizer=:lbfgs, max_iter=500))
fit_smm  = estimate(prob, SMM(; n_sim=5, T_sim=500, n_lags=2,
                              weighting=:two_step, optimizer=:nelder_mead,
                              max_iter=500); rng=rng)

# Direct compiled-spec GMM / IRF-matching estimator
res_irf = estimate_dsge(spec, data, param_names; method=:irf_matching,
                        target_irfs=nothing, var_lags=4, irf_horizon=20,
                        weighting=nothing, n_boot=200, rng=rng)
res_gmm = estimate_dsge(spec, data, param_names; method=:analytical_gmm,
                        lags=1, solve_method=:gensys, solve_order=1)
res_smm = estimate_dsge(spec, data, param_names; method=:smm,
                        sim_ratio=5, burn=100, weighting=:two_step, rng=rng)
res_eul = estimate_dsge(spec, data, param_names; method=:euler_gmm,
                        n_lags_instruments=4, weighting=:two_step)
```

## Quick Start

```@setup irf_match
using MacroEconometricModels, Distributions, LinearAlgebra, Random, Statistics
rng = Xoshiro(202610)

nk_md = @model MDNK begin
    @parameters begin
        beta = 0.99
        kappa = 0.15
        phi_pi = 1.5
        phi_y = 0.25
        rho_d = 0.70
        rho_u = 0.50
        rho_i = 0.40
        sigma_d = 0.01
        sigma_u = 0.008
        sigma_i = 0.005
    end
    @variables y, pi, i, d, u, m
    @shocks begin
        eps_d ~ Normal(0, sigma_d)
        eps_u ~ Normal(0, sigma_u)
        eps_i ~ Normal(0, sigma_i)
    end
    @equations begin
        :is     => y[t] = 𝔼[y[t + 1]] - (i[t] - 𝔼[pi[t + 1]]) + d[t]
        :nkpc   => pi[t] = beta * 𝔼[pi[t + 1]] + kappa * y[t] + u[t]
        :taylor => i[t] = phi_pi * pi[t] + phi_y * y[t] + m[t]
        :dem    => d[t] = rho_d * d[t - 1] + eps_d[t]
        :cost   => u[t] = rho_u * u[t - 1] + eps_u[t]
        :mon    => m[t] = rho_i * m[t - 1] + eps_i[t]
    end
    @steady_state begin
        y = 0.0; pi = 0.0; i = 0.0; d = 0.0; u = 0.0; m = 0.0
    end
end

sol_md = solve(nk_md, Perturbation(; order=1))
sim_md = simulate(sol_md, 160; rng=rng)
Y_md = sim_md[:, 1:3]
data_md = TimeSeriesData(Y_md; varnames=["y_obs", "pi_obs", "i_obs"])
obs_md = @observe MDObs begin
    y_obs[t]  ~ y[t]
    pi_obs[t] ~ pi[t]
    i_obs[t]  ~ i[t]
end
```

Match theoretical impulse responses of a calibrated three-equation New Keynesian [`Economy`](@ref) to a target impulse-response profile via `IRFMatching` inside [`EstimationProblem`](@ref), then report parameter estimates, standard errors, and solution stability:

```@example irf_match
ir_target = irf(sol_md, 10)
target_obs = ir_target.values[:, 1:3, :]
prob_irf = EstimationProblem(nk_md, obs_md, data_md;
                             moments=target_obs,
                             param_names=[:kappa, :rho_d, :rho_u],
                             theta0=[0.11, 0.62, 0.42])
fit_irf = estimate(prob_irf, IRFMatching(; horizon=10, weighting=:diagonal,
                                         optimizer=:lbfgs, max_iter=200))
report(fit_irf)
```

Estimate the same structural parameters from observed sample autocovariances using exact Lyapunov moments via `AnalyticalGMM`:

```@example irf_match
prob_gmm = EstimationProblem(nk_md, obs_md, data_md;
                             param_names=[:rho_d, :rho_u, :sigma_d],
                             theta0=[0.62, 0.42, 0.012])
fit_agmm = estimate(prob_gmm, AnalyticalGMM(; n_lags=2, weighting=:identity,
                                            optimizer=:lbfgs, max_iter=200))
report(fit_agmm)
```

## Model Specification

In the impulse-response minimum-distance estimator of [christiano_eichenbaum_evans2005](@citet), let ``\hat{\Psi} \in \mathbb{R}^{q}`` denote the stacked vector of empirical impulse responses (for example from an identified structural VAR or local projection over horizons ``h = 1, \dots, H``) with sampling covariance ``\Omega = \operatorname{Var}(\hat{\Psi})``, and let ``\Psi(\theta) \in \mathbb{R}^{q}`` denote the corresponding model-implied responses at deep parameter vector ``\theta \in \mathbb{R}^{k}`` (``q \ge k``). The minimum-distance estimator minimizes the weighted quadratic criterion

```math
\hat{\theta} = \arg\min_{\theta \in \Theta} \; g(\theta)' W g(\theta),
\qquad
g(\theta) = \Psi(\theta) - \hat{\Psi},
```

where:
- ``g(\theta)`` is the ``q \times 1`` vector of impulse-response discrepancies (or autocovariance moment gaps ``m(\theta) - \hat{m}_T`` under `AnalyticalGMM` and `SMM`),
- ``W \succ 0`` is a ``q \times q`` symmetric weighting matrix: diagonal inverse-variance ``W = \operatorname{diag}(\hat{\Omega})^{-1}`` (`:diagonal`, following [christiano_eichenbaum_evans2005](@cite)), efficient ``W = \hat{\Omega}^{-1}`` (`:optimal` / `:two_step`), or identity ``W = I_q`` (`:identity`),
- ``\Theta`` is the determinacy-preserving parameter domain (enforced via `ParameterTransform` bounds or penalty barriers).

Asymptotic inference follows the classical minimum-distance sandwich covariance and Hansen overidentification test [hansen1982](@cite):

```math
\widehat{\operatorname{Var}}(\hat{\theta}) = (G' W G)^{-1} G' W \hat{\Omega} W G (G' W G)^{-1},
\qquad
J = g(\hat{\theta})' \hat{\Omega}^{-1} g(\hat{\theta}) \xrightarrow{d} \chi^2(q - k),
```

where:
- ``G = \partial \Psi(\hat{\theta}) / \partial \theta'`` is the ``q \times k`` Jacobian of model-implied moments evaluated at ``\hat{\theta}``,
- ``\hat{\Omega}`` is the empirical bootstrap covariance of ``\hat{\Psi}`` (under efficient weighting ``W = \hat{\Omega}^{-1}``, the sandwich simplifies to ``(G' \hat{\Omega}^{-1} G)^{-1}`` and ``J`` tests the ``q - k`` overidentifying restrictions).

## Empirical Usage

### Exact Moment Recovery via IRF Matching

In `fit_irf` (Quick Start), starting well away from the true deep parameters `(kappa = 0.15, rho_d = 0.70, rho_u = 0.50)` at `[0.11, 0.62, 0.42]`, `IRFMatching` converges smoothly to the exact data-generating parameters while verifying Blanchard–Kahn determinacy at every optimizer step. For empirical targets estimated from a VAR with bootstrap uncertainty, passing `target_irfs = irf(var_fit, H; method=:cholesky, ci_method=:bootstrap, n_boot=200)` supplies both ``\hat{\Psi}`` and the bootstrap draws used to construct ``\hat{\Omega}`` [christiano_trabandt_walentin2010](@cite).

![Impulse response matching between structural model and empirical dynamics](../assets/plots/dsge_irf.svg)
![Impulse response matching between structural model and empirical dynamics (dark)](../assets/plots/dsge_irf_dark.svg)

### Simulated Method of Moments with Common Random Numbers

When analytical Lyapunov moments are unavailable or a custom nonlinear moment vector is desired, `SMM` evaluates the model across `n_sim` simulated trajectories of length `T_sim` driven by fixed common random numbers (CRNs) so the objective surface remains smooth across candidate ``\theta`` draws [duffie_singleton1993](@cite):

```@example irf_match
fit_smm = estimate(prob_gmm, SMM(; n_sim=4, T_sim=250, n_lags=2,
                                 weighting=:two_step, optimizer=:nelder_mead,
                                 max_iter=200);
                   rng=Xoshiro(606))
report(fit_smm)
```

![Moment fit comparison between empirical targets and structural model predictions](../assets/plots/gmm_moment_fit.svg)
![Moment fit comparison between empirical targets and structural model predictions (dark)](../assets/plots/gmm_moment_fit_dark.svg)

Comparing `fit_agmm` against `fit_smm` illustrates the efficiency advantage of exact Lyapunov moments on linear state spaces: `AnalyticalGMM` eliminates Monte Carlo simulation error completely, while `SMM` extends seamlessly to nonlinear dynamics and custom moment mappings. For quasi-Bayesian multi-model IRF matching across competing policy menus, see [Multi-Model Robust Counterfactuals](@ref model_bank_counterfactuals).

## Options

### Unified Estimator Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `horizon` | `Int` | `20` | Impulse-response matching horizon ``H`` in `IRFMatching`. |
| `weighting` | `Symbol` | `:diagonal` | Weighting matrix scheme (`:diagonal` in `IRFMatching`, `:identity` in `AnalyticalGMM`, `:two_step` in `SMM`). |
| `optimizer` | `Symbol` | `:lbfgs` | Optimization algorithm (`:lbfgs`, `:bfgs`, or `:nelder_mead`; defaults to `:nelder_mead` in `SMM`). |
| `max_iter` | `Int` | `500` | Maximum optimization iterations across all three estimators. |
| `n_lags` | `Int` | `2` | Number of autocovariance lags included in `AnalyticalGMM` and `SMM`. |
| `n_sim` | `Int` | `5` | Number of CRN simulation paths averaged per objective evaluation in `SMM`. |
| `T_sim` | `Int` | `500` | Length of each simulated trajectory in `SMM`. |

### Direct `estimate_dsge` Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:irf_matching` | Estimator selection (`:irf_matching`, `:analytical_gmm`, `:smm`, or `:euler_gmm`). |
| `target_irfs` | `Union{Nothing,ImpulseResponse}` | `nothing` | Pre-computed empirical target IRFs (estimated via VAR-Cholesky when `nothing`). |
| `var_lags` | `Int` | `4` | VAR lag order when constructing empirical target IRFs internally. |
| `irf_horizon` | `Int` | `20` | Horizon for empirical and model IRFs in `estimate_dsge(...; method=:irf_matching)`. |
| `n_boot` | `Int` | `200` | Bootstrap replications used to estimate target IRF covariance ``\hat{\Omega}``. |
| `n_lags_instruments` | `Int` | `4` | Lagged instrument horizon for `:euler_gmm` [hansen_singleton1982](@cite). |
| `sim_ratio` | `Int` | `5` | Ratio of simulated sample size to observed sample length in `:smm`. |
| `burn` | `Int` | `100` | Burn-in periods discarded per simulation in `:smm`. |
| `lags` | `Int` | `1` | Autocovariance lag order in `:analytical_gmm`. |
| `solve_method` | `Symbol` | `:gensys` | Structural solver (`:gensys` or `:perturbation`) in `:analytical_gmm`. |
| `solve_order` | `Int` | `1` | Perturbation order (`1`, `2`, or `3`) for nonlinear analytical moments. |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `DSGEEstimation{T}` | `theta`, `vcov`, `param_names`, `method`, `J_stat`, `J_pvalue`, `solution`, `converged`, `spec` | `report(fit)`, `StatsAPI.coef`, `StatsAPI.vcov`, `StatsAPI.stderror`, `StatsAPI.dof`, `StatsAPI.islinear` |

## Methodology

### Moment Computation

Under `AnalyticalGMM`, [`estimate`](@ref) solves the discrete Lyapunov equation ``\Sigma = \tilde{G}_1 \Sigma \tilde{G}_1' + \tilde{B} Q \tilde{B}'`` at each candidate ``\theta`` and stacks the exact observable contemporaneous covariance ``Z \Sigma Z' + H`` together with lag-``\ell`` autocovariances ``Z \tilde{G}_1^{\ell} \Sigma Z'`` for ``\ell = 1, \dots, n_{\text{lags}}``. Under `IRFMatching`, impulse trajectories ``Z \tilde{G}_1^{h-1} \tilde{B}`` are computed directly across ``h = 1, \dots, H``. Under `SMM`, structural shock and measurement-error draws are pre-generated once from the caller's seeded `rng` (common random numbers) so the simulated moment vector varies smoothly with ``\theta`` [duffie_singleton1993](@cite). When target bootstrap covariances ``\hat{\Omega}`` are near-singular at long horizons, `:irf_matching` degrades cleanly from efficient weighting to diagonal inverse-variance weighting [christiano_eichenbaum_evans2005](@cite) while suppressing the invalid full-rank ``\chi^2`` ``J``-statistic.

### Error Diagnostics

- `DimensionMismatch`: thrown eagerly by `:irf_matching` when the stacked model IRF dimension (`H × n_endog × n_shocks`) does not match the target IRF dimension (align shock and observable subsets via `target_irfs` or `@observe`).
- `ArgumentError`: thrown for unsupported `method`, `weighting`, or `optimizer` tokens, non-positive `horizon`, `n_sim < 1`, or `T_sim < 10`.
- Determinacy barriers: candidate parameter vectors violating Blanchard–Kahn determinacy return a large finite penalty during optimization so the search stays inside the determinate region.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [State-Space Likelihood Estimation](@ref state_space_likelihood), [Sequential Monte Carlo Estimation](@ref sequential_monte_carlo), [DSGE-VAR Prior Estimation](@ref dsge_var), [Multi-Model Robust Counterfactuals](@ref model_bank_counterfactuals), [Structural Macroeconomics API](@ref api_structural).
