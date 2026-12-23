# [Impulse-Response Minimum-Distance Estimation](@id impulse_response_matching)

Limited-information structural estimation matches selected model-implied dynamic statistics—empirical impulse responses, analytical autocovariances, simulated moments, or Euler-equation orthogonality conditions—without requiring a fully specified likelihood over every macroeconomic shock [christiano_eichenbaum_evans2005, hansen1982, hansen_singleton1982, duffie_singleton1993](@cite). `MacroEconometricModels.jl` supports limited-information estimation through both the unified [`EstimationProblem`](@ref) pipeline (`IRFMatching`, `AnalyticalGMM`, `SMM`) and the direct [`estimate_dsge`](@ref) interface (`:irf_matching`, `:analytical_gmm`, `:smm`, `:euler_gmm`), returning [`DSGEEstimation`](@ref) objects with sandwich standard errors and Hansen overidentification tests.

## Syntax

```julia
# Unified EstimationProblem frequentist moment estimators
fit_irf  = estimate(prob, IRFMatching(; horizon=20, weighting=:diagonal,
                                      optimizer=:lbfgs, max_iter=500))
fit_agmm = estimate(prob, AnalyticalGMM(; n_lags=2, weighting=:identity,
                                        optimizer=:lbfgs, max_iter=500))
fit_smm  = estimate(prob, SMM(; n_sim=5, T_sim=500, n_lags=2, burn=100,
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

Match theoretical impulse responses of a habit-and-indexation hybrid New Keynesian [`Economy`](@ref) to empirical US monetary impulse responses identified via the Romer and Romer (2004) narrative instrument (`load_example(:mp_shocks)`, 1969Q1–2007Q4, 156 quarters) [romer_romer2004, wieland_yang2020, christiano_eichenbaum_evans2005](@cite), and compare the structural minimum-distance match against the underlying narrative LP-IV response:

```@example irf_match
using MacroEconometricModels, Random

mp   = load_example(:mp_shocks)
win  = mp["1969Q1" => "2007Q4", ["ygap", "infl", "ffr", "lpcom", "rr"]]
Y_us = to_matrix(win[:, 1:4])
Z_rr = reshape(win[:, "rr"], :, 1)

lp_iv = estimate_lp_iv(Y_us, 3, Z_rr, 12; lags=2, response_vars=[1, 2, 3],
                       varnames=["ygap", "infl", "ffr", "lpcom"])
ir_emp = irf(lp_iv)
data_us = TimeSeriesData(Y_us[:, 1:3]; varnames=["ygap", "infl", "ffr"],
                         dates=string.(win.dates), frequency=Quarterly)

hybrid_nk = @model HybridNKCEE begin
    @parameters begin
        β   = 0.99
        σ   = 1.0
        h   = 0.75
        γ_p = 0.65
        κ   = 0.04
        φ_π = 1.50
        φ_y = 0.15
        ρ_i = 0.82
        ρ_m = 0.25
        σ_m = 0.25
    end
    @variables y, π, i, m
    @shocks ε_m ~ Normal(0, σ_m)
    @equations begin
        :is     => y[t] = (1.0 / (1.0 + h)) * 𝔼[y[t + 1]] + (h / (1.0 + h)) * y[t - 1] -
                          ((1.0 - h) / (σ * (1.0 + h))) * (i[t - 1] - 𝔼[π[t]])
        :nkpc   => π[t] = (β / (1.0 + β * γ_p)) * 𝔼[π[t + 1]] +
                          (γ_p / (1.0 + β * γ_p)) * π[t - 1] + (κ / (1.0 + β * γ_p)) * y[t]
        :taylor => i[t] = ρ_i * i[t - 1] + (1.0 - ρ_i) * (φ_π * π[t] + φ_y * y[t]) + m[t]
        :mon    => m[t] = ρ_m * m[t - 1] + ε_m[t]
    end
    @steady_state begin
        y = 0.0; π = 0.0; i = 0.0; m = 0.0
    end
end

obs_us = @observe USMonetaryObs begin
    ygap[t] ~ y[t]
    infl[t] ~ 4.0 * π[t]
    ffr[t]  ~ 4.0 * i[t]
end

bounds_pr = @priors begin
    h   ~ BetaMS(0.75, 0.10)
    γ_p ~ BetaMS(0.65, 0.15)
    κ   ~ GammaMS(0.04, 0.03)
    ρ_i ~ BetaMS(0.80, 0.08)
    ρ_m ~ BetaMS(0.30, 0.15)
    σ_m ~ GammaMS(0.25, 0.12)
end

prob_irf = EstimationProblem(hybrid_nk, obs_us, data_us;
                             priors=bounds_pr, moments=ir_emp,
                             theta0=[0.75, 0.65, 0.03, 0.82, 0.25, 0.25])
fit_irf = estimate(prob_irf, IRFMatching(; horizon=13, weighting=:two_step,
                                         optimizer=:lbfgs, max_iter=400))
fig_irf = plot_result(irf(fit_irf.solution, 13))
report(fit_irf)
report(lp_iv)
```

## Model Specification

In the impulse-response minimum-distance estimator of [christiano_eichenbaum_evans2005](@citet), let ``\hat{\Psi} \in \mathbb{R}^{q}`` denote the stacked vector of empirical impulse responses (here from the Romer–Romer narrative LP-IV over horizons ``h = 0, \dots, 12``) with sampling covariance ``\Omega = \operatorname{Var}(\hat{\Psi})``, and let ``\Psi(\theta) \in \mathbb{R}^{q}`` denote the corresponding model-implied responses at deep parameter vector ``\theta \in \mathbb{R}^{k}`` (``q \ge k``). The estimator minimizes the weighted quadratic criterion

```math
\hat{\theta} = \arg\min_{\theta \in \Theta} \; g(\theta)' W g(\theta),
\qquad
g(\theta) = \Psi(\theta) - \hat{\Psi},
```

where:
- ``g(\theta)`` is the ``q \times 1`` vector of impulse-response discrepancies (or autocovariance moment gaps ``m(\theta) - \hat{m}_T`` under `AnalyticalGMM` and `SMM`),
- ``W \succ 0`` is a ``q \times q`` symmetric weighting matrix: diagonal inverse-variance ``W = \operatorname{diag}(\hat{\Omega})^{-1}`` (`:diagonal`, following [christiano_eichenbaum_evans2005](@cite)), efficient ``W = \hat{\Omega}^{-1}`` (`:optimal` / `:two_step`), or identity ``W = I_q`` (`:identity`),
- ``\Theta`` is the determinacy-preserving parameter domain enforced via `ParameterTransform` bounds and penalty barriers.

Asymptotic inference follows the classical minimum-distance sandwich covariance and Hansen overidentification test [hansen1982](@cite):

```math
\widehat{\operatorname{Var}}(\hat{\theta}) = (G' W G)^{-1} G' W \hat{\Omega} W G (G' W G)^{-1},
\qquad
J = g(\hat{\theta})' \hat{\Omega}^{-1} g(\hat{\theta}) \xrightarrow{d} \chi^2(q - k),
```

where:
- ``G = \partial \Psi(\hat{\theta}) / \partial \theta'`` is the ``q \times k`` Jacobian of model-implied moments evaluated at ``\hat{\theta}``,
- ``\hat{\Omega}`` is the empirical sampling covariance of ``\hat{\Psi}`` (under efficient weighting ``W = \hat{\Omega}^{-1}``, the sandwich simplifies to ``(G' \hat{\Omega}^{-1} G)^{-1}`` and ``J`` tests the ``q - k`` overidentifying restrictions).

## Empirical Usage

### Empirical Monetary Response Fit

In `fit_irf`, habit formation (`h`), inflation indexation (`γ_p`), the Phillips curve slope (`κ`), and policy-rule inertia (`ρ_i`) are estimated directly against the empirical hump-shaped US output-gap, inflation, and federal-funds-rate responses to a Romer–Romer tightening shock [romer_romer2004, christiano_eichenbaum_evans2005](@cite). The Hansen ``J``-test evaluates the overidentifying restrictions across all 39 stacked response moments (`13` horizons across `3` observables).

![Impulse response matching between structural model and empirical dynamics](../assets/plots/dsge_irf.svg)
![Impulse response matching between structural model and empirical dynamics (dark)](../assets/plots/dsge_irf_dark.svg)

### Analytical Autocovariance GMM

To match the full `3 × 3` sample autocovariance structure of US output gap, demeaned inflation, and demeaned federal funds rate simultaneously, augment the hybrid New Keynesian model with demand (`ε_d`) and cost-push (`ε_u`) shocks and apply `@prefilter :demean` inside [`@observe`](@ref). `AnalyticalGMM` solves the exact discrete Lyapunov equation at every candidate parameter vector without Monte Carlo simulation error:

```@example irf_match
nk_gmm = @model HybridNK3Shock begin
    @parameters begin
        β   = 0.99
        σ   = 1.0
        h   = 0.65
        γ_p = 0.50
        κ   = 0.05
        φ_π = 1.50
        φ_y = 0.15
        ρ_i = 0.80
        ρ_d     = 0.75
        ρ_u     = 0.60
        sigma_m = 0.10
        sigma_d = 0.08
        sigma_u = 0.08
    end
    @variables y, π, i, d, u
    @shocks begin
        ε_m ~ Normal(0, sigma_m)
        ε_d ~ Normal(0, sigma_d)
        ε_u ~ Normal(0, sigma_u)
    end
    @equations begin
        :is     => y[t] = (1.0 / (1.0 + h)) * 𝔼[y[t + 1]] + (h / (1.0 + h)) * y[t - 1] -
                          ((1.0 - h) / (σ * (1.0 + h))) * (i[t] - 𝔼[π[t + 1]]) + d[t]
        :nkpc   => π[t] = (β / (1.0 + β * γ_p)) * 𝔼[π[t + 1]] +
                          (γ_p / (1.0 + β * γ_p)) * π[t - 1] + (κ / (1.0 + β * γ_p)) * y[t] + u[t]
        :taylor => i[t] = ρ_i * i[t - 1] + (1.0 - ρ_i) * (φ_π * π[t] + φ_y * y[t]) + ε_m[t]
        :dem    => d[t] = ρ_d * d[t - 1] + ε_d[t]
        :cost   => u[t] = ρ_u * u[t - 1] + ε_u[t]
    end
    @steady_state begin
        y = 0.0; π = 0.0; i = 0.0; d = 0.0; u = 0.0
    end
end

obs_gmm = @observe USMonetaryDemeanedObs begin
    @prefilter :demean
    ygap[t] ~ y[t]
    infl[t] ~ 4.0 * π[t]
    ffr[t]  ~ 4.0 * i[t]
end

pr_gmm = @priors begin
    sigma_m ~ InvGamma1MS(0.10, 0.08)
    sigma_d ~ InvGamma1MS(0.08, 0.05)
    sigma_u ~ InvGamma1MS(0.08, 0.05)
end
prob_gmm = EstimationProblem(nk_gmm, obs_gmm, data_us;
                             priors=pr_gmm,
                             theta0=[0.10, 0.08, 0.08])
fit_agmm = estimate(prob_gmm, AnalyticalGMM(; n_lags=2, weighting=:two_step,
                                            optimizer=:nelder_mead, max_iter=300))
report(fit_agmm)
```

### Simulated Method of Moments with Common Random Numbers

When analytical Lyapunov moments are unavailable or a custom nonlinear moment vector is desired, `SMM` evaluates the model across `n_sim` simulated trajectories of length `T_sim` driven by fixed common random numbers (CRNs) so the objective surface remains smooth across candidate ``\theta`` draws [duffie_singleton1993](@cite):

```@example irf_match
fit_smm = estimate(prob_gmm, SMM(; n_sim=4, T_sim=250, n_lags=2,
                                 weighting=:two_step, optimizer=:nelder_mead,
                                 max_iter=300);
                   rng=Xoshiro(606))
fig_gmm = plot_result(fit_smm)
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
| `burn` | `Int` | `100` | Burn-in periods used in `SMM` when stationary Lyapunov initialization is unavailable. |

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
| `lags` | `Int` | `1` | Autocovariance lag order in `:analytical_gmm`. |
| `solve_method` | `Symbol` | `:gensys` | Structural solver (`:gensys` or `:perturbation`) in `:analytical_gmm`. |
| `solve_order` | `Int` | `1` | Perturbation order (`1`, `2`, or `3`) for nonlinear analytical moments. |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `DSGEEstimation{T}` | `theta`, `vcov`, `param_names`, `method`, `J_stat`, `J_pvalue`, `solution`, `converged`, `spec` | `report(fit)`, `StatsAPI.coef`, `StatsAPI.vcov`, `StatsAPI.stderror`, `StatsAPI.dof`, `StatsAPI.islinear` |

## Methodology

### Moment Computation

Under `AnalyticalGMM`, [`estimate`](@ref) solves the discrete Lyapunov equation ``\Sigma = \tilde{G}_1 \Sigma \tilde{G}_1' + \tilde{B} Q \tilde{B}'`` at each candidate ``\theta`` and stacks the exact observable contemporaneous covariance ``Z \Sigma Z' + H`` together with lag-``\ell`` autocovariances ``Z \tilde{G}_1^{\ell} \Sigma Z'`` for ``\ell = 1, \dots, n_{\text{lags}}``. Under `IRFMatching`, impulse trajectories ``Z \tilde{G}_1^{h-1} \tilde{B}`` are computed directly across ``h = 1, \dots, H`` [christiano_trabandt_walentin2010](@cite). Under `SMM`, structural shock and measurement-error draws are pre-generated once from the caller's seeded `rng` (common random numbers) so the simulated moment vector varies smoothly with ``\theta`` [duffie_singleton1993](@cite).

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
