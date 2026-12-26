# [Multi-Model Robust Counterfactuals](@id model_bank_counterfactuals)

When empirically identified policy shocks do not fully span a counterfactual policy rule, extrapolation relies on structural models whose specification—rational expectations versus behavioral discounting, sticky expectations, or two-agent Keynesian-cross amplification—is itself uncertain [caravello_mckay_wolf2025](@cite). `MacroEconometricModels.jl` implements the Caravello–McKay–Wolf quasi-Bayesian model-bank pipeline: ``O(T^2)`` behavioral expectation operators (`cognitive_discounting`, `sticky_expectations`, `rational_inattention_jacobian`, `apply_behavioral`), stacked empirical IRF targets (`stacked_irf_target`), Christiano–Trabandt–Walentin triangular-kernel covariance regularization (`ctw_covariance`), restricted-GLS quasi-Bayesian IRF matching (`estimate_irf_matching`), posterior model probabilities (`posterior_model_probs`), and pooled model averaging (`model_average`).

## Syntax

```julia
# 1. Behavioral expectation operators on Jacobians and square news menus
J_cd   = cognitive_discounting(J, m)
J_st   = sticky_expectations(J, theta)
J_ri   = rational_inattention_jacobian(J, G; mode=:gain, rho_news=0.8, units=:bits)
ce_beh = apply_behavioral(ce; m=1.0, theta=0.0, ri_gain=nothing, ri_rho=0.8)
ce_inf = apply_behavioral(ce, Shannon(; capacity=0.5, rho_news=0.8))

# 2. Stacked empirical IRF target and CTW kernel-damped covariance
tgt   = stacked_irf_target(ce_emp; order=:shock_major,
                           scale=Dict{Symbol,Float64}(), drop=[], inflate=[])
V_ctw = ctw_covariance(tgt.V_bar, block_len; bandwidth=8, eta=1.0)

# 3. Limited-information quasi-Bayesian model bank and pooling
mem    = estimate_irf_matching(menu_builder, target, priors, param_names;
                               name="model", H_news=25, n_adapt=20_000,
                               burnin=10_000, n_keep=20_000, thin=20,
                               init=nothing, proposal_scale=0.36,
                               T_store=0, rng=rng, seed=nothing)
probs  = posterior_model_probs(members;
                               prior=fill(1 / length(members), length(members)))
pooled = model_average(members, probs; n_pool=1000, subset=nothing,
                       rng=rng, seed=nothing)
```

## Quick Start

Construct a three-model structural bank—a rational-expectations New Keynesian model (`RE-NK`), a cognitively discounted and sticky-expectations behavioral variant (`Behavioral-NK`), and a two-agent New Keynesian model with hand-to-mouth households (`TANK`)—match all three against the CTW-regularized US Romer and Romer (2004) empirical impulse responses from `load_example(:mp_shocks)` (`1969Q1–2007Q4`, impact responses of inflation and output gap inflated following [caravello_mckay_wolf2025](@citet)), and compare all three specifications by posterior model probabilities:

```@example mb_cf
using MacroEconometricModels, Random

H_b = 16
mp = load_example(:mp_shocks)
win = mp["1969Q1" => "2007Q4", ["ygap", "infl", "ffr", "lpcom", "rr"]]
lp_rr = estimate_lp_iv(to_matrix(win[:, 1:4]), 3, reshape(win[:, "rr"], :, 1),
                       H_b - 1; lags=4, response_vars=[1, 2, 3],
                       varnames=["ygap", "infl", "ffr", "lpcom"])
ce_emp = policy_causal_effects(lp_rr, [:infl => "infl", :ygap => "ygap"],
                               [:rate => "ffr"]; H=H_b, n_draws=200,
                               rng=Xoshiro(202613))
tgt_raw = stacked_irf_target(ce_emp; order=:shock_major,
                             inflate=[(:infl, 1, 1), (:ygap, 1, 1)])
V_ctw = ctw_covariance(tgt_raw.V_bar, H_b; bandwidth=8, eta=1.0)
tgt_b = (theta_hat=tgt_raw.theta_hat, V_bar=V_ctw.V, index=tgt_raw.index)

nk_re = @model BankRENK begin
    @parameters β = 0.99 κ = 0.05 σ = 1.0 φπ = 1.5 ρd = 0.70
    @variables π, y, i, d
    @shocks begin
        eps_i ~ Normal(0, 1.0)
        eps_d ~ Normal(0, 1.0)
    end
    @equations begin
        :nkpc => π[t] = β * 𝔼[π[t + 1]] + 4.0 * κ * y[t]
        :is   => y[t] = 𝔼[y[t + 1]] - (1.0 / (4.0 * σ)) * (i[t] - 𝔼[π[t + 1]]) + d[t]
        :tr   => i[t] = φπ * π[t] + eps_i[t]
        :dem  => d[t] = ρd * d[t - 1] + eps_d[t]
    end
    @steady_state begin
        π = 0.0; y = 0.0; i = 0.0; d = 0.0
    end
end

nk_tank = @model BankTANK begin
    @parameters β = 0.99 κ = 0.05 σ = 1.0 φπ = 1.5 ρd = 0.70 λ_h = 0.35 χ_w = 1.35
    @variables π, y, c_s, c_h, i, d
    @shocks begin
        eps_i ~ Normal(0, 1.0)
        eps_d ~ Normal(0, 1.0)
    end
    @equations begin
        :nkpc  => π[t] = β * 𝔼[π[t + 1]] + 4.0 * κ * y[t]
        :euler => c_s[t] = 𝔼[c_s[t + 1]] - (1.0 / (4.0 * σ)) * (i[t] - 𝔼[π[t + 1]]) + d[t]
        :htm   => c_h[t] = χ_w * y[t]
        :agg   => y[t] = (1.0 - λ_h) * c_s[t] + λ_h * c_h[t]
        :tr    => i[t] = φπ * π[t] + eps_i[t]
        :dem   => d[t] = ρd * d[t - 1] + eps_d[t]
    end
    @steady_state begin
        π = 0.0; y = 0.0; c_s = 0.0; c_h = 0.0; i = 0.0; d = 0.0
    end
end

menu_re(psi)   = policy_news_matrix(update_params(nk_re, :κ => psi[1]), :eps_i,
                                    [:infl => :π, :ygap => :y], [:rate => :i]; H=H_b)
menu_beh(psi)  = apply_behavioral(menu_re(psi); m=0.65, theta=0.20)
menu_tank(psi) = policy_news_matrix(update_params(nk_tank, :κ => psi[1]), :eps_i,
                                    [:infl => :π, :ygap => :y], [:rate => :i]; H=H_b)

priors_b = [GammaMS(0.05, 0.03; lower=0.005, upper=0.40)]
m_re = estimate_irf_matching(menu_re, tgt_b, priors_b, [:kappa];
                             name="RE-NK", H_news=3, n_adapt=160, burnin=80,
                             n_keep=240, thin=6, proposal_scale=5.66,
                             rng=Xoshiro(101))
report(m_re)

m_beh = estimate_irf_matching(menu_beh, tgt_b, priors_b, [:kappa];
                              name="Behavioral-NK", H_news=3, n_adapt=160, burnin=80,
                              n_keep=240, thin=6, proposal_scale=5.66,
                              rng=Xoshiro(102))
m_tank = estimate_irf_matching(menu_tank, tgt_b, priors_b, [:kappa];
                               name="TANK", H_news=3, n_adapt=160, burnin=80,
                               n_keep=240, thin=6, proposal_scale=5.66,
                               rng=Xoshiro(103))
report([m_re, m_beh, m_tank])
```

## Model Specification

In the limited-information quasi-Bayesian model-bank framework of [caravello_mckay_wolf2025](@citet), let ``\hat{\theta} \in \mathbb{R}^{m}`` denote the stacked empirical US impulse responses to identified Romer–Romer monetary shocks [romer_romer2004, wieland_yang2020](@cite) with non-diagonal regularized sampling covariance ``V \succ 0`` constructed by [`ctw_covariance`](@ref) [christiano_trabandt_walentin2010](@cite). For candidate structural model ``\mathcal{M}_j`` parameterized by non-policy parameters ``\psi`` (rule parameters are omitted by rule immateriality), let ``\Phi_{H_{\text{news}}}(\psi)`` extract the leading ``H_{\text{news}}`` policy-news columns of the model's square causal menu. Profiling out the shock-loading vector ``\tilde{\nu}`` by restricted GLS defines the Gaussian quasi-log-likelihood:

```math
\log \mathcal{L}_j(\psi \mid \hat{\theta}, V)
= -\frac{1}{2} \bigl(\hat{\theta} - \Phi_{H_{\text{news}}}(\psi)\,\tilde{\nu}^{*}(\psi)\bigr)' V^{-1} \bigl(\hat{\theta} - \Phi_{H_{\text{news}}}(\psi)\,\tilde{\nu}^{*}(\psi)\bigr)
- \frac{1}{2}\ln\lvert V \rvert - \frac{m}{2}\ln(2\pi),
```

where:
- ``\tilde{\nu}^{*}(\psi) = \bigl(\Phi_{H_{\text{news}}}(\psi)' V^{-1} \Phi_{H_{\text{news}}}(\psi)\bigr)^{-1} \Phi_{H_{\text{news}}}(\psi)' V^{-1} \hat{\theta}`` is the restricted-GLS news combination per empirical shock block,
- ``H_{\text{news}}`` caps the news-horizon degree of freedom to prevent overfitting empirical IRFs,
- retaining the exact normalizing constant ``-\tfrac{1}{2}\ln\lvert V \rvert - \tfrac{m}{2}\ln(2\pi)`` ensures Geweke modified-harmonic-mean log marginal likelihoods ``\log \hat{p}(\hat{\theta} \mid \mathcal{M}_j)`` [geweke1999](@cite) are comparable across models.

Behavioral departures transform rational-expectations sequence-space Jacobians ``J`` along the anticipation dimension ``s > 1`` without altering unanticipated impact (``s = 1``) [gabaix2020, auclert_rognlie_straub2020](@cite):

```math
F[t, s] = J[t, s] - J[t-1, s-1], \qquad
F_{\text{CD}}[t, s] = m^{s-1} F[t, s], \qquad
J_{\text{ST}}[t, s] = \theta\, J_{\text{ST}}[t-1, s-1] + (1 - \theta)\, J[t, s],
```

where:
- ``F`` is the fake-news matrix of [auclert_etal2021](@citet) inverted back to ``J_{\text{CD}}`` via ``J_{\text{CD}}[t, s] = J_{\text{CD}}[t-1, s-1] + F_{\text{CD}}[t, s]``,
- ``m \in [0, 1]`` is the Gabaix cognitive-discounting factor (`m = 1` recovers full rational expectations; `m = 0` eliminates all anticipation),
- ``\theta \in [0, 1]`` is the sticky-expectations non-update probability (`\theta = 0` recovers full rational expectations).

In the `TANK` bank member, a share ``\lambda_h = 0.35`` of hand-to-mouth households consumes ``c_{h,t} = \chi_w y_t`` (``\chi_w = 1.35``) while unconstrained savers satisfy the Euler equation ``c_{s,t} = \mathbb{E}_t[c_{s,t+1}] - (4\sigma)^{-1}(i_t - \mathbb{E}_t[\pi_{t+1}]) + d_t``, amplifying the real-rate slope of aggregate demand relative to `RE-NK`.

## Empirical Usage

### Behavioral Menu Transformation

[`apply_behavioral`](@ref) applies cognitive discounting (`m`), sticky expectations (`theta`), or rational inattention (`ri_gain` / `Shannon`) directly to a square `PolicyCausalEffects` container (and any stored posterior draws) while decoupling the policy rule so open-loop transmission stays rule-invariant:

```@example mb_cf
ce_beh_demo = apply_behavioral(menu_re([0.05]); m=0.65, theta=0.20)
report(ce_beh_demo)
```

Applying behavioral operators to private-sector block Jacobians (`cognitive_discounting`, `sticky_expectations`) prior to general-equilibrium closure is exact; applying `apply_behavioral` to a GE-closed menu provides a fast reduced-form behavioral sensitivity benchmark. By default (`decouple=true`), `apply_behavioral` discounts the open-loop instrument transmission Jacobian ``J_{\text{open}} = \Theta_x \Theta_z^{-1}`` and post-multiplies by the **undiscounted** policy-instrument announcement map ``\Theta_z`` (``\tilde{\Theta}_x = \mathcal{B}(\Theta_x \Theta_z^{-1})\Theta_z``) so McKay–Wolf baseline-rule immateriality is preserved. Because ``\Theta_z`` itself is not discounted under `decouple=true`, long-horizon columns of ``\tilde{\Theta}_x`` for ``m < 1`` can reverse sign and grow in magnitude at large forward-guidance horizons ``k``; pass `decouple=false` (or apply `cognitive_discounting` directly to private-sector blocks before GE closure) when direct monotonic attenuation of menu columns is intended.

### Model-Averaged Counterfactuals

[`posterior_model_probs`](@ref) converts member log marginal likelihoods into normalized posterior model weights, and [`model_average`](@ref) draws `(model, parameter)` pairs into a pooled `PolicyCausalEffects` (`source = :pooled`) whose draws propagate both within-model parameter uncertainty and across-model specification uncertainty straight into [`counterfactual_rule`](@ref) and [`optimal_policy`](@ref):

```@example mb_cf
probs = posterior_model_probs([m_re, m_beh, m_tank])
pooled = model_average([m_re, m_beh, m_tank], probs; n_pool=60, rng=Xoshiro(202))
sol_mb = solve(nk_re)
base_mb = baseline_path(sol_mb, :eps_d, [:infl => :π, :ygap => :y],
                        [:rate => :i]; H=H_b)
pc_pool = counterfactual_rule(base_mb, pooled, rate_peg_rule(H_b))
report(pc_pool)
```

Because `pooled` mixes draws across `RE-NK`, `Behavioral-NK`, and `TANK` weighted by their quasi-Bayesian fit to US monetary shocks, the resulting rate-peg credible bands reflect both deep-parameter uncertainty and structural-model uncertainty [mckay_wolf2023, caravello_mckay_wolf2025](@cite).

## Options

### Expectation Operator Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `m` | `Real` | `1.0` | Cognitive-discounting factor in `[0, 1]` on `apply_behavioral`. |
| `theta` | `Real` | `0.0` | Sticky-expectations non-update probability in `[0, 1]` on `apply_behavioral`. |
| `ri_gain` | `Union{Real,Nothing}` | `nothing` | Optional scalar Kalman gain activating sequence-space RI attenuation on `apply_behavioral`. |
| `ri_rho` | `Real` | `0.8` | News-anticipation decay parameter in `[0, 1]` when `ri_gain !== nothing`. |
| `order` | `Symbol` | `:shock_major` | Target stacking layout in `stacked_irf_target` (`:shock_major` or `:variable_major`). |
| `scale` | `AbstractDict` | `Dict{Symbol,Float64}()` | Per-variable multiplicative scaling factors in `stacked_irf_target`. |
| `drop` | `AbstractVector` | `Tuple{Symbol,Int,Int}[]` | `(var, shock, horizon)` entries excluded from the stacked target. |
| `inflate` | `AbstractVector` | `Tuple{Symbol,Int,Int}[]` | Entries assigned variance `1e6` (zero off-diagonals) to ignore impact restrictions cleanly. |
| `bandwidth` | `Int` | `8` | Triangular kernel cutoff in `ctw_covariance` (zeroes covariances with ``|i_h - j_h| \ge \text{bandwidth}``). |
| `eta` | `Real` | `1.0` | Decay exponent on the triangular weight ``(1 - d / \text{bandwidth})^\eta`` in `ctw_covariance`. |

### Model-Bank Sampling Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `name` | `AbstractString` | `"model"` | Model identifier stored on `ModelBankMember`. |
| `H_news` | `Int` | `25` | Leading policy-news columns fit by restricted GLS per shock block in `estimate_irf_matching`. |
| `n_adapt` | `Int` | `20_000` | Adaptive RWMH proposal-tuning iterations in `estimate_irf_matching`. |
| `burnin` | `Int` | `10_000` | Frozen-proposal burn-in draws discarded prior to sampling. |
| `n_keep` | `Int` | `20_000` | Post-burn-in RWMH draws generated before thinning. |
| `thin` | `Int` | `20` | Thinning stride applied to post-burn-in draws. |
| `init` | `Union{Nothing,AbstractVector}` | `nothing` | Optional starting parameter vector (`nothing` initializes at prior medians). |
| `proposal_scale` | `Real` | `0.36` | Multiplier scaling the adapted RWMH proposal covariance. |
| `T_store` | `Int` | `0` | Optional horizon truncation for stored posterior menus (`0` keeps full `H`). |
| `prior` | `AbstractVector` | `fill(1 / length(members), length(members))` | Prior model weights in `posterior_model_probs`. |
| `n_pool` | `Int` | `1000` | Total `(model, draw)` samples pooled by `model_average`. |
| `subset` | `Union{Nothing,AbstractVector{Int}}` | `nothing` | Optional member index subset with renormalized probabilities in `model_average`. |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `ModelBankMember{T}` | `name`, `param_names`, `theta_draws`, `log_post`, `log_marglik`, `menu_draws`, `acceptance_rate`, `H_news`, `manifest` | `report(mem)`, `report(members)`, `posterior_model_probs`, `model_average` |
| `PolicyCausalEffects{T}` | `outcomes`, `instruments`, `Theta_x`, `Theta_z`, `Theta_x_draws`, `Theta_z_draws`, `H`, `shock_labels`, `source`, `manifest` | `report(pooled)`, `counterfactual_rule`, `optimal_policy`, `save_model` |

## Methodology

### Triangular-Kernel Covariance Regularization

Sample draw covariances ``\bar{V}`` of stacked impulse responses can be noisy or rank-deficient when ``m`` is large relative to the number of draws. [`ctw_covariance`](@ref) leaves diagonal variances and same-horizon cross-variable covariances untouched while damping every off-diagonal element at horizon distance ``d = |i_h - j_h|`` by ``\max(0, 1 - d / \text{bandwidth})^\eta`` [christiano_trabandt_walentin2010](@cite). Because kernel damping does not automatically preserve positive semidefiniteness, [`ctw_covariance`](@ref) symmetrizes and eigen-clips small negative eigenvalues, recording the maximum applied shift in `repair` before computing both ``V^{-1}`` and ``\ln \lvert V \rvert`` from a single Cholesky factorization.

### Quasi-Posterior Sampling

[`estimate_irf_matching`](@ref) runs `n_adapt` adaptive Metropolis–Hastings steps updating the empirical proposal covariance every 200 iterations, freezes the Cholesky proposal factor before `burnin` to preserve Markov invariance, retains `n_keep ÷ thin` thinned draws, and evaluates the log marginal likelihood via Geweke's modified harmonic mean [geweke1999](@cite). Using a non-diagonal regularized covariance ``V`` is essential: a diagonal weighting matrix ignores cross-horizon serial correlation in empirical IRFs and renders posterior model probabilities artificially extreme [caravello_mckay_wolf2025](@cite).

### Error Diagnostics

- `ArgumentError`: thrown by `estimate_irf_matching` when `menu_builder` returns a non-square menu, when `H_news` exceeds `n_shocks`, when target variables are missing from the menu, or when the initial point has zero posterior density; thrown by `model_average` when pooled members disagree on `H`, `outcomes`, or `instruments`.
- `ArgumentError`: thrown by `ctw_covariance` when `V_bar` is not square or its dimension is not a multiple of `block_len`, and by `cognitive_discounting` / `sticky_expectations` when `m` or `theta` lies outside `[0, 1]`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Sequence-Space Policy Counterfactuals](@ref sequence_space_counterfactuals), [Optimal Policy Perturbations](@ref optimal_policy_perturbations), [Dynamic Rational Inattention](@ref dynamic_attention), [Impulse-Response Minimum-Distance Estimation](@ref impulse_response_matching), [Structural Macroeconomics API](@ref api_structural).
