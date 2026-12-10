# [Multi-Model Robust Counterfactuals](@id model_bank_counterfactuals)

When empirically identified policy shocks do not fully span a counterfactual policy rule, extrapolation relies on structural models whose specification—rational expectations versus behavioral discounting, sticky expectations, or heterogeneous-agent propagation—is itself uncertain [caravello_mckay_wolf2025](@cite). `MacroEconometricModels.jl` implements the Caravello–McKay–Wolf quasi-Bayesian model-bank pipeline: ``O(T^2)`` behavioral expectation operators (`cognitive_discounting`, `sticky_expectations`, `rational_inattention_jacobian`, `apply_behavioral`), stacked empirical IRF targets (`stacked_irf_target`), Christiano–Trabandt–Walentin triangular-kernel covariance regularization (`ctw_covariance`), restricted-GLS quasi-Bayesian IRF matching (`estimate_irf_matching`), Geweke modified-harmonic-mean posterior model probabilities (`posterior_model_probs`), and cross-model menu pooling (`model_average`).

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

```@setup mb_cf
using MacroEconometricModels, LinearAlgebra, Random, Distributions, Statistics
rng = Xoshiro(202613)
H_b = 6
nk_mb = @model BankNK begin
    @parameters β = 0.99 κ = 0.12 σ = 1.0 φπ = 1.5 ρd = 0.6
    @variables π, y, i, d
    @shocks begin
        eps_i ~ Normal(0, 1.0)
        eps_d ~ Normal(0, 1.0)
    end
    @equations begin
        :nkpc => π[t] = β * 𝔼[π[t + 1]] + κ * y[t]
        :is   => y[t] = 𝔼[y[t + 1]] - σ * (i[t] - 𝔼[π[t + 1]]) + d[t]
        :tr   => i[t] = φπ * π[t] + eps_i[t]
        :dem  => d[t] = ρd * d[t - 1] + eps_d[t]
    end
end
```

Define two competing structural menu builders—a rational-expectations New Keynesian model (`RE`) and a cognitively discounted behavioral variant (`Behavioral`, ``m = 0.35``)—construct a CTW-regularized non-diagonal empirical IRF target, and estimate both bank members via [`estimate_irf_matching`](@ref):

```@example mb_cf
menu_re(psi)  = policy_news_matrix(update_params(nk_mb, :κ => psi[1]), :eps_i,
                                   [:infl => :π, :ygap => :y], [:rate => :i]; H=H_b)
menu_beh(psi) = apply_behavioral(menu_re(psi); m=0.35)

ce_true = menu_re([0.12])
nu_true = [0.5, -0.2, 0.1]
th_hat = vcat(ce_true.Theta_x[1][:, 1:3] * nu_true,
              ce_true.Theta_x[2][:, 1:3] * nu_true)
V_raw = [5e-6 * 0.9^abs(a - b) for a in 1:(2 * H_b), b in 1:(2 * H_b)]
V_ctw = ctw_covariance(V_raw, H_b; bandwidth=4)
idx_b = vcat([(var=:infl, shock=1, h=h) for h in 1:H_b],
             [(var=:ygap, shock=1, h=h) for h in 1:H_b])
tgt_b = (theta_hat=th_hat, V_bar=V_ctw.V, index=idx_b)
priors_b = [truncated(Normal(0.12, 0.05), 0.02, 0.40)]

m_re = estimate_irf_matching(menu_re, tgt_b, priors_b, [:kappa];
                             name="RE", H_news=3, n_adapt=80, burnin=40,
                             n_keep=120, thin=4, proposal_scale=5.66, rng=rng)
report(m_re)
```

Estimate the competing behavioral model against the identical empirical target and compare both members by their posterior model probabilities:

```@example mb_cf
m_beh = estimate_irf_matching(menu_beh, tgt_b, priors_b, [:kappa];
                              name="Behavioral", H_news=3, n_adapt=80, burnin=40,
                              n_keep=120, thin=4, proposal_scale=5.66, rng=rng)
report([m_re, m_beh])
```

## Model Specification

In the limited-information quasi-Bayesian model-bank framework of [caravello_mckay_wolf2025](@citet), let ``\hat{\theta} \in \mathbb{R}^{m}`` denote the stacked empirical impulse responses to identified policy shocks with non-diagonal regularized sampling covariance ``V \succ 0`` constructed by [`ctw_covariance`](@ref) [christiano_trabandt_walentin2010](@cite). For candidate structural model ``\mathcal{M}_j`` parameterized by non-policy parameters ``\psi`` (rule parameters are omitted by rule immateriality), let ``\Phi_{H_{\text{news}}}(\psi)`` extract the leading ``H_{\text{news}}`` policy-news columns of the model's square causal menu. Profiling out the shock-loading vector ``\tilde{\nu}`` by restricted GLS defines the Gaussian quasi-log-likelihood:

```math
\log \mathcal{L}_j(\psi \mid \hat{\theta}, V)
= -\frac{1}{2} \bigl(\hat{\theta} - \Phi_{H_{\text{news}}}(\psi)\,\tilde{\nu}^{*}(\psi)\bigr)' V^{-1} \bigl(\hat{\theta} - \Phi_{H_{\text{news}}}(\psi)\,\tilde{\nu}^{*}(\psi)\bigr)
- \frac{1}{2}\ln\lvert V \rvert - \frac{m}{2}\ln(2\pi),
```

where:
- ``\tilde{\nu}^{*}(\psi) = \bigl(\Phi_{H_{\text{news}}}(\psi)' V^{-1} \Phi_{H_{\text{news}}}(\psi)\bigr)^{-1} \Phi_{H_{\text{news}}}(\psi)' V^{-1} \hat{\theta}`` is the restricted-GLS news combination per empirical shock block,
- ``H_{\text{news}}`` caps the news-horizon degree of freedom to prevent overfitting empirical IRFs,
- retaining the exact normalizing constant ``-\tfrac{1}{2}\ln\lvert V \rvert - \tfrac{m}{2}\ln(2\pi)`` ensures Geweke modified-harmonic-mean log marginal likelihoods ``\log \hat{p}(\hat{\theta} \mid \mathcal{M}_j)`` [geweke1999](@cite) are comparable across models.

Behavioral departures transform rational-expectations sequence-space Jacobians ``J`` along the anticipation dimension ``s > 1`` without altering unanticipated impact (`s = 1`) [gabaix2020, auclert_rognlie_straub2020](@cite):

```math
F[t, s] = J[t, s] - J[t-1, s-1], \qquad
F_{\text{CD}}[t, s] = m^{s-1} F[t, s], \qquad
J_{\text{ST}}[t, s] = \theta\, J_{\text{ST}}[t-1, s-1] + (1 - \theta)\, J[t, s],
```

where:
- ``F`` is the fake-news matrix of [auclert_etal2021](@citet) inverted back to ``J_{\text{CD}}`` via ``J_{\text{CD}}[t, s] = J_{\text{CD}}[t-1, s-1] + F_{\text{CD}}[t, s]``,
- ``m \in [0, 1]`` is the Gabaix cognitive-discounting factor (`m = 1` recovers full rational expectations; `m = 0` eliminates all anticipation),
- ``\theta \in [0, 1]`` is the sticky-expectations non-update probability (`\theta = 0` recovers full rational expectations).

## Empirical Usage

### Behavioral Menu Transformation

[`apply_behavioral`](@ref) applies cognitive discounting (`m`), sticky expectations (`theta`), or rational inattention (`ri_gain` / `Shannon`) directly to a square `PolicyCausalEffects` container (and any stored posterior draws):

```@example mb_cf
ce_beh_demo = apply_behavioral(ce_true; m=0.75, theta=0.25)
report(ce_beh_demo)
```

Applying behavioral operators to private-sector block Jacobians (`cognitive_discounting`, `sticky_expectations`) prior to general-equilibrium closure is exact; applying `apply_behavioral` to a GE-closed menu provides a fast reduced-form behavioral sensitivity benchmark.

### Model-Averaged Counterfactuals

[`posterior_model_probs`](@ref) converts member log marginal likelihoods into normalized posterior model weights, and [`model_average`](@ref) draws `(model, parameter)` pairs into a pooled `PolicyCausalEffects` (`source = :pooled`) whose draws propagate both within-model parameter uncertainty and across-model specification uncertainty straight into [`counterfactual_rule`](@ref) and [`optimal_policy`](@ref):

```@example mb_cf
probs = posterior_model_probs([m_re, m_beh])
pooled = model_average([m_re, m_beh], probs; n_pool=40, rng=rng)
sol_mb = solve(nk_mb)
ir_mb = irf(sol_mb, H_b)
base_mb = baseline_path(ir_mb, "eps_d", [:infl => "π", :ygap => "y"],
                        [:rate => "i"]; H=H_b)
pc_pool = counterfactual_rule(base_mb, pooled, rate_peg_rule(H_b))
report(pc_pool)
```

Because the empirical target was generated by the rational-expectations menu, `m_re` receives nearly all posterior probability mass over the misspecified behavioral member (`m_beh`), and the pooled rate-peg counterfactual carries exact credible bands reflecting posterior parameter and model uncertainty [mckay_wolf2023, caravello_mckay_wolf2025](@cite).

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
