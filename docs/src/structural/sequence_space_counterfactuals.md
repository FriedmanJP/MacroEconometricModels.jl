# [Sequence-Space Policy Counterfactuals](@id sequence_space_counterfactuals)

Evaluating how macroeconomic outcomes would evolve under an alternative monetary or fiscal rule does not require re-solving the full private sector whenever the dynamic causal effects of current and anticipated policy shocks are known [mckay_wolf2023](@cite). `MacroEconometricModels.jl` implements the McKay–Wolf sufficient-statistics counterfactual framework across linear structural economies (`policy_news_matrix`), heterogeneous-agent sequence-space Jacobians (`policy_causal_effects`, [auclert_etal2021](@cite)), and empirical VAR/BVAR/LP impulse responses, supporting alternative rules (`counterfactual_rule`), optimal policy (`optimal_policy`, `optimal_rule`), forecast and historical counterfactuals (`counterfactual_forecast`, `counterfactual_history`), second-moment counterfactuals (`counterfactual_moments`), and spanning or invertibility diagnostics (`spanning_diagnostic`, `forecast_sufficiency`).

## Syntax

```julia
# 1. Sequence-space causal menus (linear Economy, HA steady state, empirical IRFs)
ce_dsge = policy_news_matrix(econ, policy_shock, outcomes, instruments=[];
                             H=100, solver=:gensys, chunk=0)
ce_ha   = policy_causal_effects(spec, ss; outcomes, instruments=[:rate => :r],
                                H=100, T_horizon=300, rule_closure=:administered, dx=1e-4)
ce_emp  = policy_causal_effects(ir, shocks, outcomes, instruments=[];
                                H=ir.horizon, normalize=:none, source=:var)

# 2. Baseline paths and policy-rule templates
base = baseline_path(ir, shock, outcomes, instruments=[]; H=ir.horizon)
# Templates: rate_peg_rule, rate_target_rule, inflation_target_rule,
#            output_gap_rule, ngdp_rule, taylor_rule, custom_rule

# 3. Rule, optimal-policy, forecast, historical, and moment counterfactuals
pc   = counterfactual_rule(base, ce, rule; method=:auto, draws=:auto,
                           baseline_draws=:fixed, quantiles=(0.16, 0.5, 0.84),
                           spanned_tol=0.05)
po   = optimal_policy(base, ce, loss; z_wedge=nothing, draws=:auto,
                      baseline_draws=:fixed, quantiles=(0.16, 0.5, 0.84))
rule_opt = optimal_rule(ce, loss; z_wedge=nothing)
cf   = counterfactual_forecast(m, data_through_tstar, ce, policy; outcomes,
                               instruments=[], H=ce.H, wedge_init=nothing,
                               draws=:auto, add_back=:forecast)
ch   = counterfactual_history(m, data, t_range, ce, policy; outcomes,
                              instruments=[], H=ce.H, dates=nothing,
                              wedge_builder=nothing, draws=:auto,
                              quantiles=(0.16, 0.5, 0.84))
cm   = counterfactual_moments(wold, ce, policy; outcomes, instruments=[],
                              draws=:auto, draw_source=:ce,
                              quantiles=(0.16, 0.5, 0.84), frequencies=:none,
                              warn_invertibility=true)

# 4. Spanning and forecast-sufficiency diagnostics
sd   = spanning_diagnostic(base, ce_emp, ce_full, policy; draws=:auto,
                           tol=0.1, n_sim=200, quantiles=(0.16, 0.5, 0.84))
fs   = forecast_sufficiency(sol, observables; H=40)
```

## Quick Start

```@setup seq_cf
using MacroEconometricModels, LinearAlgebra, Random, Distributions, Statistics
rng = Xoshiro(202611)
H = 20
nk = @model CounterfactualNK begin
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
sol_nk = solve(nk)
ir_nk = irf(sol_nk, H)
base = baseline_path(ir_nk, "eps_d", [:infl => "π", :ygap => "y"], [:rate => "i"]; H=H)
```

Assemble the full square ``H \times H`` policy-news menu from the calibrated New Keynesian [`Economy`](@ref) using `policy_news_matrix`, then compute an exact rate-peg counterfactual (`rate_peg_rule`) to a demand shock:

```@example seq_cf
ce = policy_news_matrix(nk, :eps_i, [:infl => :π, :ygap => :y], [:rate => :i]; H=H)
report(ce)
```

```@example seq_cf
pc = counterfactual_rule(base, ce, rate_peg_rule(H))
report(pc)
```

## Model Specification

In a linearized macroeconomic economy with private-sector sequence-space equilibrium mapping ``\mathcal{H}_x x + \mathcal{H}_z z + \mathcal{H}_\varepsilon \varepsilon = 0``, [mckay_wolf2023](@citet) prove that the causal effects of current and anticipated monetary policy news shocks ``\Theta_x[i], \Theta_z[k] \in \mathbb{R}^{H \times n_s}`` constitute sufficient statistics for any alternative linear policy rule ``\sum_i A_x[i] x_i + \sum_k A_z[k] z_k = \text{wedge}``. Enforcing the counterfactual rule without re-solving the private sector reduces to finding the date-0 policy-shock vector ``\nu^{*} \in \mathbb{R}^{n_s}`` solving

```math
\nu^{*} = \arg\min_{\nu \in \mathbb{R}^{n_s}} \; \lVert M \nu + b \rVert_2^2,
\qquad
M = \sum_{i=1}^{n_x} A_x[i] \Theta_x[i] + \sum_{k=1}^{n_z} A_z[k] \Theta_z[k],
\qquad
b = \sum_{i=1}^{n_x} A_x[i] x_i^{\text{base}} + \sum_{k=1}^{n_z} A_z[k] z_k^{\text{base}} - \text{wedge},
```

where:
- ``x_i^{\text{base}}, z_k^{\text{base}} \in \mathbb{R}^H`` are baseline outcome and instrument impulse paths under the status-quo rule,
- ``\Theta_x[i], \Theta_z[k]`` store the ``H \times n_s`` causal effects of ``n_s`` identified policy shocks (square `n_s == H` for model-implied news menus; thin `n_s < H` for empirical VAR/LP shock sets),
- ``x_i^{\text{cf}} = x_i^{\text{base}} + \Theta_x[i]\nu^{*}`` and ``z_k^{\text{cf}} = z_k^{\text{base}} + \Theta_z[k]\nu^{*}`` are the counterfactual equilibrium trajectories,
- ``e = M \nu^{*} + b`` is the rule implementation-error path (`error_path`) whose relative norm `rel_residual` diagnoses enforceability.

Minimizing a quadratic `PolicyLoss` functional ``L = \sum_i x_i' W_x[i] x_i + \sum_k z_k' W_z[k] z_k`` yields an optimal counterfactual path that coincides identically with imposing its implied targeting rule [`optimal_rule`](@ref):

```math
\nu_{\text{opt}}^{*} = -\left(\sum_i \Theta_x[i]' W_x[i] \Theta_x[i] + \sum_k \Theta_z[k]' W_z[k] \Theta_z[k]\right)^{-1}
\left(\sum_i \Theta_x[i]' W_x[i] x_i^{\text{base}} + \sum_k \Theta_z[k]' W_z[k] z_k^{\text{base}}\right),
```

where:
- ``W_x[i], W_z[k] \in \mathbb{R}^{H \times H}`` fold discounting ``\beta^h`` and relative weights ``\lambda_i`` (or average-inflation-targeting and interest-rate smoothing penalties via [`ait_loss`](@ref) and [`smoothing_penalty`](@ref)) into positive semidefinite matrices,
- first-order optimality holds when the gradient norm `foc_norm` vanishes.

## Empirical Usage

### Optimal Policy Counterfactuals

Comparing the rate-peg counterfactual (`pc`, Quick Start) against optimal commitment policy under dual-mandate quadratic loss (`policy_loss`) demonstrates how aggressive interest-rate stabilization eliminates demand-driven inflation and output fluctuations:

```@example seq_cf
loss = policy_loss([:infl, :ygap], H; lambda=[1.0, 0.25], beta=0.99)
po = optimal_policy(base, ce, loss)
report(po)
```

![Rate-peg counterfactual on a New Keynesian news menu](../assets/plots/cf_counterfactual.svg)
![Rate-peg counterfactual on a New Keynesian news menu (dark)](../assets/plots/cf_counterfactual_dark.svg)

Under the square news menu (`n_s == H`), both the rate peg (`rel_residual = 0.0`) and optimal policy (`foc_norm = 0.0`) are implemented exactly within the news span.

### Second-Moment Counterfactuals

Under forecast-sufficiency (invertibility) of the observed variables [caravello_mckay_wolf2025](@cite), [`counterfactual_moments`](@ref) applies the alternative rule column by column to the orthonormalized Wold moving-average representation to compute counterfactual standard deviations ``\Sigma^{\text{cf}} = \sum_{h=1}^{H} \tilde{\Theta}_h \tilde{\Theta}_h'`` (optionally band-limited via `frequencies = :business_cycle`):

```@example seq_cf
T_hist = 24
E_hist = zeros(T_hist, 2)
E_hist[4:20, 2] = randn(rng, 17)
Y_hist = let x_st = zeros(4)
    Y = zeros(T_hist, 3)
    for t in 1:T_hist
        x_st = sol_nk.G1 * x_st + sol_nk.impact * E_hist[t, :]
        Y[t, :] = x_st[1:3]
    end
    Y
end
G_obs = sol_nk.G1[1:3, 1:3]
Sig_obs = sol_nk.impact[1:3, :] * sol_nk.impact[1:3, :]' + 1e-8 * I
m_var = VARModel(Y_hist, 1, vcat(zeros(1, 3), Matrix(G_obs')), zeros(T_hist - 1, 3),
                 Matrix(Sig_obs), 0.0, 0.0, 0.0, ["π", "y", "i"])
wold_nk = wold_representation(m_var; H=H)
rule_hawk = taylor_rule(H; rho=0.0, phi_pi=3.0, phi_y=0.0,
                        outcomes=[:infl, :ygap], instruments=[:rate])
cm = counterfactual_moments(wold_nk, ce, rule_hawk;
                            outcomes=[:infl => "π", :ygap => "y"],
                            instruments=[:rate => "i"], warn_invertibility=false)
report(cm)
```

![Counterfactual volatility under an alternative policy rule](../assets/plots/cf_moments.svg)
![Counterfactual volatility under an alternative policy rule (dark)](../assets/plots/cf_moments_dark.svg)

### Historical Counterfactuals

[`counterfactual_history`](@ref) rolls forward one-step reduced-form forecast revisions ``(\mathbb{E}_t - \mathbb{E}_{t-1})[y_{t+h}]`` across a historical window without identifying non-policy shocks, applying the counterfactual rule to each date's news revision:

```@example seq_cf
ch = counterfactual_history(m_var, Y_hist, 4:14, ce, rule_hawk;
                            outcomes=[:infl => "π", :ygap => "y"],
                            instruments=[:rate => "i"], H=H)
report(ch)
```

### Spanning Diagnostics

Two diagnostics test whether empirical shocks and observables suffice without structural extrapolation [caravello_mckay_wolf2025](@cite). [`spanning_diagnostic`](@ref) quantifies what share of the full-menu policy perturbation (`loading_inside`) lies inside a thin empirical shock span, while [`forecast_sufficiency`](@ref) compares Wold-innovations forecast-error variances against full-information variances across horizons:

```@example seq_cf
ce_thin = PolicyCausalEffects(outcomes=[:infl, :ygap], instruments=[:rate],
                              Theta_x=[ce.Theta_x[1][:, 1:2], ce.Theta_x[2][:, 1:2]],
                              Theta_z=[ce.Theta_z[1][:, 1:2]],
                              shock_labels=["level", "slope"], source=:var)
sd = spanning_diagnostic(base, ce_thin, ce, loss)
report(sd)
```

![Empirical versus model-extrapolated counterfactual spanning diagnostic](../assets/plots/cf_spanning.svg)
![Empirical versus model-extrapolated counterfactual spanning diagnostic (dark)](../assets/plots/cf_spanning_dark.svg)

```@example seq_cf
fs = forecast_sufficiency(sol_nk, [:π, :y]; H=12)
report(fs)
```

![Wold versus full-information forecast-error variance ratios](../assets/plots/cf_sufficiency.svg)
![Wold versus full-information forecast-error variance ratios (dark)](../assets/plots/cf_sufficiency_dark.svg)

## Options

### Causal Menu Construction Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `H` | `Int` | `100` | Truncation horizon in `policy_news_matrix` and HA `policy_causal_effects` (`40` in `forecast_sufficiency`). |
| `solver` | `Symbol` | `:gensys` | Linear rational-expectations solver in `policy_news_matrix` (`:gensys`, `:klein`, or `:blanchard_kahn`). |
| `chunk` | `Int` | `0` | News-horizon chunk size in `policy_news_matrix` (`0` solves all ``H`` columns in one augmented pass). |
| `T_horizon` | `Int` | `300` | Internal sequence-space Jacobian horizon in HA `policy_causal_effects` (keep `T_horizon >= H + 50`). |
| `rule_closure` | `Symbol` | `:administered` | HA rate closure (`:administered` for any one-asset model; `:market` for Huggett). |
| `dx` | `Real` | `1e-4` | Finite-difference perturbation step for HA backward EGM derivatives. |

### Counterfactual Execution Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:auto` | Projection solver in `counterfactual_rule` (`:auto`, `:ls`, or `:exact`). |
| `draws` | `Symbol` | `:auto` | Uncertainty draw propagation mode (`:auto`, `:on`, or `:off`). |
| `baseline_draws` | `Symbol` | `:fixed` | Baseline draw handling (`:fixed` holds point baseline; `:match` pairs draws from one posterior). |
| `quantiles` | `Tuple` | `(0.16, 0.5, 0.84)` | Credible band quantiles computed across draws. |
| `spanned_tol` | `Real` | `0.05` | Relative implementation-error threshold setting `PolicyCounterfactual.spanned`. |
| `add_back` | `Symbol` | `:forecast` | In `counterfactual_forecast`, `:forecast` adds back the baseline path while `:none` returns pure revisions. |
| `draw_source` | `Symbol` | `:ce` | Uncertainty source in `counterfactual_moments` (`:ce`, `:wold`, or `:both`). |
| `frequencies` | `Any` | `:none` | Frequency band in `counterfactual_moments` (`:none`, `:business_cycle`, or `(ω_lo, ω_hi)`). |
| `warn_invertibility` | `Bool` | `true` | Emit reminder that `counterfactual_moments` relies on forecast sufficiency. |
| `tol` | `Real` | `0.1` | Relative gap threshold for `SpanningDiagnostic.spanned`. |
| `n_sim` | `Int` | `200` | Resampling draws in `spanning_diagnostic` when both containers carry draws. |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `PolicyCausalEffects{T}` | `outcomes`, `instruments`, `Theta_x`, `Theta_z`, `Theta_x_draws`, `Theta_z_draws`, `H`, `shock_labels`, `source`, `manifest` | `report(ce)`, `is_square`, `apply_behavioral`, `stacked_irf_target`, `save_model` |
| `PolicyCounterfactual{T}` | `outcomes`, `instruments`, `x_base`, `z_base`, `x_cf`, `z_cf`, `x_bands`, `z_bands`, `nu`, `error_path`, `rel_residual`, `spanned`, `loss_base`, `loss_cf`, `foc_norm` | `report(pc)`, `plot_result(pc)`, `save_model` |
| `CounterfactualHistory{T}` | `dates`, `varnames`, `realized`, `cf`, `cf_bands`, `nu`, `rel_residual`, `policy_name`, `H`, `n_draws_used`, `n_draws_failed` | `report(ch)`, `plot_result(ch)`, `save_model` |
| `CounterfactualMoments{T}` | `varnames`, `Sigma_base`, `Sigma_cf`, `sd_base`, `sd_cf`, `corr_base`, `corr_cf`, `sd_cf_bands`, `Theta_cf`, `tail_share`, `freq_band` | `report(cm)`, `plot_result(cm)`, `save_model` |
| `SpanningDiagnostic{T}` | `gap`, `gap_rel`, `loading_inside`, `rel_residual_emp`, `spanned`, `outcomes`, `x_cf_emp`, `x_cf_full`, `bands_gap`, `manifest` | `report(sd)`, `plot_result(sd)` |
| `ForecastSufficiency{T}` | `observables`, `fev_ratio`, `one_step_ratio`, `invertible`, `H` | `report(fs)`, `plot_result(fs)` |

## Methodology

### Shared News Pipeline

[`policy_news_matrix`](@ref) appends a shared ``(H - 1)``-register news pipeline ``q_i[t] = q_{i+1}[t-1] + \nu_i[t]`` (`i = 1, \dots, H-1`) to the compiled residual equations of a linear `Economy` without reparsing or runtime `eval`, so augmented state dimension grows linearly in ``H`` rather than quadratically [sims2002, mckay_wolf2023](@cite). Although individual news columns depend on the baseline closure rule, counterfactual paths constructed via `counterfactual_rule` and `optimal_policy` are invariant across any determinacy-inducing closure rule.

### Weighted Projection Kernel

Both rule enforcement and optimal policy minimize quadratic objectives ``(M\nu + b)' W (M\nu + b) + 2 c'\nu`` through a unified column-pivoted QR solver with minimum-norm SVD fallback on rank-deficient shock matrices and eigendecomposition whitening for PSD-singular average-inflation-targeting weights. Square well-conditioned menus solve ``\nu^{*} = -M^{-1} b`` directly (`:exact`), while thin empirical menus surface `error_path` and `rel_residual` explicitly.

### Error Diagnostics

- `ArgumentError`: thrown for mismatched horizons or variable symbols across `base`, `ce`, and `rule`/`loss`, missing uncertainty draws when `draws = :on`, non-square menus passed to `optimal_rule`, indeterminate baseline rules in `policy_news_matrix`, or `T_horizon < H` in HA `policy_causal_effects`.
- Enforceability and tail warnings: non-enforceable thin-menu rules (`rel_residual >= spanned_tol`) flag `pc.spanned == false`, and slowly decaying Wold tails (`tail_share > 0.01`) warn to increase `H`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Optimal Policy Perturbations](@ref optimal_policy_perturbations), [Multi-Model Robust Counterfactuals](@ref model_bank_counterfactuals), [Sequence-Space General Equilibrium](@ref sequence_space_jacobian), [ABCD Representation and Invertibility](@ref abcd_invertibility), [Structural Macroeconomics API](@ref api_structural).
