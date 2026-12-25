# [Sequence-Space Policy Counterfactuals](@id sequence_space_counterfactuals)

Evaluating how macroeconomic outcomes would evolve under an alternative monetary or fiscal rule does not require re-solving the full private sector whenever the dynamic causal effects of current and anticipated policy shocks are known [mckay_wolf2023](@cite). `MacroEconometricModels.jl` implements the McKay–Wolf sufficient-statistics counterfactual framework across linear structural economies (`policy_news_matrix`), heterogeneous-agent sequence-space Jacobians (`policy_causal_effects`, [auclert_etal2021](@cite)), and empirical VAR/BVAR/LP impulse responses, supporting alternative rules (`counterfactual_rule`), optimal policy (`optimal_policy`, `optimal_rule`), forecast and historical counterfactuals (`counterfactual_forecast`, `counterfactual_history`), second-moment counterfactuals (`counterfactual_moments`), modesty and anticipation-wedge diagnostics (`test_modesty`, `lucas_wedge_decomposition`), and spanning tests (`spanning_diagnostic`, `forecast_sufficiency`).

## Syntax

```julia
# 1. Sequence-space causal menus (linear Economy, HA steady state, empirical IRFs)
ce_dsge = policy_news_matrix(econ, policy_shock, outcomes, instruments=[];
                             H=100, solver=:gensys, chunk=0)
ce_ha   = policy_causal_effects(spec, ss; outcomes, instruments=[:rate => :r],
                                H=100, T_horizon=300, closure=:administered, dx=1e-4)
ce_emp  = policy_causal_effects(lp_iv, outcomes, instruments=[];
                                H=size(irf(lp_iv).values, 1), normalize=:none,
                                n_draws=500, rng=rng)

# 2. Baseline paths and policy-rule templates
base = baseline_path(sol, nonpolicy_shock, outcomes, instruments=[]; H=H)
# Templates: rate_peg_rule, rate_target_rule, inflation_target_rule,
#            output_gap_rule, ngdp_rule, taylor_rule, custom_rule

# 3. Rule, optimal-policy, forecast, historical, and moment counterfactuals
pc   = counterfactual_rule(base, ce, rule; method=:auto, mode=:news, floor=nothing,
                           ridge=0.0, draws=:auto, baseline_draws=:fixed,
                           quantiles=(0.16, 0.5, 0.84), spanned_tol=0.05)
po   = optimal_policy(base, ce, loss; z_wedge=nothing, mode=:news, floor=nothing,
                      ridge=0.0, draws=:auto, baseline_draws=:fixed,
                      quantiles=(0.16, 0.5, 0.84))
ch   = counterfactual_history(m, data, t_range, ce, policy; outcomes,
                              instruments=[], H=ce.H, dates=nothing,
                              wedge_builder=nothing, floor=nothing, draws=:auto,
                              var_boot=0, quantiles=(0.16, 0.5, 0.84))
cm   = counterfactual_moments(wold, ce, policy; outcomes, instruments=[],
                              draws=:auto, draw_source=:ce,
                              quantiles=(0.16, 0.5, 0.84), frequencies=:none,
                              warn_invertibility=true)

# 4. Modesty, Lucas-wedge, spanning, and forecast-sufficiency diagnostics
md   = test_modesty(pc, benchmark; threshold=2.0, shock_cov=nothing, var_map=nothing)
lw   = lucas_wedge_decomposition(base, ce, rule; floor=nothing, method=:auto)
sd   = spanning_diagnostic(base, ce_emp, ce_full, policy; draws=:auto,
                           tol=0.1, n_sim=200, quantiles=(0.16, 0.5, 0.84))
fs   = forecast_sufficiency(sol, observables; H=40)
```

## Quick Start

Assemble the square ``H \times H`` policy-news menu from the annualized-unit New Keynesian [`Economy`](@ref) using `policy_news_matrix`, then compute an exact rate-peg counterfactual (`rate_peg_rule`) to a demand shock:

```@example seq_cf
using MacroEconometricModels, Random

H = 16
H_mom = 200
mp = load_example(:mp_shocks)
win = mp["1969Q1" => "2007Q4", ["ygap", "infl", "ffr", "lpcom", "rr"]]
Y_us = to_matrix(win[:, 1:3])
m_var = estimate_var(Y_us, 4; varnames=["ygap", "infl", "ffr"])
lp_rr = estimate_lp_iv(to_matrix(win[:, 1:4]), 3, reshape(win[:, "rr"], :, 1),
                       H - 1; lags=4, response_vars=[1, 2, 3],
                       varnames=["ygap", "infl", "ffr", "lpcom"])
ce_emp = policy_causal_effects(lp_rr, [:infl => "infl", :ygap => "ygap"],
                               [:rate => "ffr"]; H=H, n_draws=200,
                               rng=Xoshiro(202611))

nk = @model CounterfactualNK begin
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
sol_nk = solve(nk)
base = baseline_path(sol_nk, :eps_d, [:infl => :π, :ygap => :y], [:rate => :i]; H=H)

ce = policy_news_matrix(nk, :eps_i, [:infl => :π, :ygap => :y], [:rate => :i]; H=H)
report(ce)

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
fig_cf = plot_result(pc)
report(po)
```

![Rate-peg counterfactual on a New Keynesian news menu](../assets/plots/cf_counterfactual.svg)
![Rate-peg counterfactual on a New Keynesian news menu (dark)](../assets/plots/cf_counterfactual_dark.svg)

Under the square news menu (`n_s == H`), both the rate peg (`rel_residual = 0.0`) and optimal policy (`foc_norm = 0.0`) are implemented exactly within the news span.

### Second-Moment Counterfactuals

Under forecast-sufficiency (invertibility) of the observed US macro series [caravello_mckay_wolf2025](@cite), [`counterfactual_moments`](@ref) applies a hawkish Taylor rule column by column to the orthonormalized Wold moving-average representation of the empirical `:mp_shocks` VAR(4) (`1969Q1–2007Q4`) at horizon `H_mom = 200` so the finite VMA tail converges well below 1%:

```@example seq_cf
ce_mom = policy_news_matrix(nk, :eps_i, [:infl => :π, :ygap => :y], [:rate => :i]; H=H_mom)
wold_us = wold_representation(m_var; H=H_mom)
rule_hawk = taylor_rule(H_mom; rho=0.0, phi_pi=2.5, phi_y=0.0,
                        outcomes=[:infl, :ygap], instruments=[:rate])
cm = counterfactual_moments(wold_us, ce_mom, rule_hawk;
                            outcomes=[:infl => "infl", :ygap => "ygap"],
                            instruments=[:rate => "ffr"], warn_invertibility=false)
fig_cm = plot_result(cm)
report(cm)
```

![Counterfactual volatility under an alternative policy rule](../assets/plots/cf_moments.svg)
![Counterfactual volatility under an alternative policy rule (dark)](../assets/plots/cf_moments_dark.svg)

### Historical Counterfactuals

[`counterfactual_history`](@ref) rolls forward one-step reduced-form forecast revisions ``(\mathbb{E}_t - \mathbb{E}_{t-1})[y_{t+h}]`` across the 2005Q1–2007Q4 US tightening cycle (`rows 145:156` of `win`) without identifying non-policy shocks, applying a more aggressive inflation-focused Taylor rule to each quarter's news revision:

```@example seq_cf
rule_h16 = taylor_rule(H; rho=0.0, phi_pi=2.5, phi_y=0.0,
                       outcomes=[:infl, :ygap], instruments=[:rate])
ch = counterfactual_history(m_var, win[:, 1:3], 145:156, ce, rule_h16;
                            outcomes=[:infl => "infl", :ygap => "ygap"],
                            instruments=[:rate => "ffr"], H=H)
report(ch)
```

### Modesty and Lucas-Wedge Diagnostics

Two diagnostics evaluate expectation-regime robustness. [`test_modesty`](@ref) checks the Leeper and Zha (2003) modesty threshold (``|\eta_{h,v}| \le 2`` forecast standard errors) against the empirical US `:mp_shocks` VAR(4) uncertainty benchmark, while [`lucas_wedge_decomposition`](@ref) decomposes the rate-peg counterfactual into an unanticipated surprise path (`mode = :surprise`) and the rational-expectations anticipation wedge (`news − surprise`):

```@example seq_cf
md = test_modesty(pc, m_var; threshold=2.0,
                  var_map=[:infl => "infl", :ygap => "ygap", :rate => "ffr"])
report(md)

lw = lucas_wedge_decomposition(base, ce, rate_peg_rule(H))
report(lw)
```

### Spanning Diagnostics

[`spanning_diagnostic`](@ref) compares the counterfactual implied by the single empirical Romer–Romer narrative monetary shock (`ce_emp`, estimated from `load_example(:mp_shocks)`) [romer_romer2004, wieland_yang2020](@cite) against the full square model news menu (`ce`), while [`forecast_sufficiency`](@ref) evaluates Wold-versus-full-information forecast-error variance ratios [caravello_mckay_wolf2025](@cite):

```@example seq_cf
sd = spanning_diagnostic(base, ce_emp, ce, loss)
report(sd)

fs = forecast_sufficiency(sol_nk, [:π, :y]; H=12)
fig_span = plot_result(sd)
fig_suff = plot_result(fs)
report(fs)
```

![Empirical versus model-extrapolated counterfactual spanning diagnostic](../assets/plots/cf_spanning.svg)
![Empirical versus model-extrapolated counterfactual spanning diagnostic (dark)](../assets/plots/cf_spanning_dark.svg)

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
| `closure` | `Symbol` | `:default` | HA rate closure (`:default`, `:administered`, or `:market`). |
| `dx` | `Real` | `1e-4` | Finite-difference perturbation step for HA backward EGM derivatives. |

### Counterfactual Execution Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:auto` | Projection solver in `counterfactual_rule` (`:auto`, `:ls`, or `:exact`). |
| `mode` | `Symbol` | `:news` | Expectation regime (`:news` for anticipated McKay–Wolf news; `:surprise` for unanticipated shocks). |
| `floor` | `Any` | `nothing` | Optional scalar or length-`H` lower-bound floor enforced via active-set LCP/QP. |
| `ridge` | `Real` | `0.0` | Non-negative ridge regularization scalar stabilizing ill-conditioned projections. |
| `draws` | `Symbol` | `:auto` | Uncertainty draw propagation mode (`:auto`, `:on`, or `:off`). |
| `baseline_draws` | `Symbol` | `:fixed` | Baseline draw handling (`:fixed` holds point baseline; `:match` pairs draws from one posterior). |
| `quantiles` | `Tuple` | `(0.16, 0.5, 0.84)` | Credible band quantiles computed across draws. |
| `spanned_tol` | `Real` | `0.05` | Relative implementation-error threshold setting `PolicyCounterfactual.spanned`. |
| `add_back` | `Symbol` | `:forecast` | In `counterfactual_forecast`, `:forecast` adds back the baseline path while `:none` returns pure revisions. |
| `draw_source` | `Symbol` | `:ce` | Uncertainty source in `counterfactual_moments` (`:ce`, `:wold`, or `:both`). |
| `frequencies` | `Any` | `:none` | Frequency band in `counterfactual_moments` (`:none`, `:business_cycle`, or `(ω_lo, ω_hi)`). |
| `warn_invertibility` | `Bool` | `true` | Emit reminder that `counterfactual_moments` relies on forecast sufficiency. |
| `threshold` | `Real` | `2.0` | Leeper–Zha (2003) modesty cutoff in `test_modesty`. |
| `tol` | `Real` | `0.1` | Relative gap threshold for `SpanningDiagnostic.spanned`. |
| `n_sim` | `Int` | `200` | Resampling draws in `spanning_diagnostic` when both containers carry draws. |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `PolicyCausalEffects{T}` | `outcomes`, `instruments`, `Theta_x`, `Theta_z`, `Theta_x_draws`, `Theta_z_draws`, `H`, `shock_labels`, `source`, `manifest` | `report(ce)`, `is_square`, `apply_behavioral`, `stacked_irf_target`, `save_model` |
| `PolicyCounterfactual{T}` | `outcomes`, `instruments`, `x_base`, `z_base`, `x_cf`, `z_cf`, `x_bands`, `z_bands`, `nu`, `error_path`, `rel_residual`, `spanned`, `loss_base`, `loss_cf`, `foc_norm` | `report(pc)`, `plot_result(pc)`, `save_model` |
| `CounterfactualHistory{T}` | `dates`, `varnames`, `realized`, `cf`, `cf_bands`, `nu`, `rel_residual`, `policy_name`, `H`, `n_draws_used`, `n_draws_failed` | `report(ch)`, `plot_result(ch)`, `save_model` |
| `CounterfactualMoments{T}` | `varnames`, `Sigma_base`, `Sigma_cf`, `sd_base`, `sd_cf`, `corr_base`, `corr_cf`, `sd_cf_bands`, `Theta_cf`, `tail_share`, `freq_band` | `report(cm)`, `plot_result(cm)`, `save_model` |
| `ModestyDiagnostic{T}` | `outcomes`, `instruments`, `varnames`, `eta`, `max_abs_eta`, `overall_max_eta`, `threshold`, `modest`, `mahalanobis`, `mahalanobis_pvalue` | `report(md)` |
| `LucasWedgeDecomposition{T}` | `outcomes`, `instruments`, `x_base`, `x_news`, `x_surprise`, `x_wedge`, `z_wedge`, `wedge_l2_share`, `rule_name`, `H` | `report(lw)` |
| `SpanningDiagnostic{T}` | `gap`, `gap_rel`, `loading_inside`, `rel_residual_emp`, `spanned`, `outcomes`, `x_cf_emp`, `x_cf_full`, `bands_gap`, `manifest` | `report(sd)`, `plot_result(sd)` |
| `ForecastSufficiency{T}` | `observables`, `fev_ratio`, `one_step_ratio`, `invertible`, `H` | `report(fs)`, `plot_result(fs)` |

## Methodology

### Shared News Pipeline

[`policy_news_matrix`](@ref) computes the full square policy-news menu in ``O(n^3 + n^2 H)`` operations via the compiled forward-operator recursion ``F_{\text{fwd}} = -(f_0 + f_{\text{lead}} G_1)^{-1} f_{\text{lead}}`` and fake-news accumulation without reparsing or runtime `eval` [sims2002, mckay_wolf2023](@cite). Although individual news columns depend on the baseline closure rule, counterfactual paths constructed via `counterfactual_rule` and `optimal_policy` are invariant across any determinacy-inducing closure rule.

### Weighted Projection Kernel and Loss Convention

Both rule enforcement and optimal policy minimize quadratic objectives ``L(\nu) = \tfrac{1}{2}(M\nu + b)' W (M\nu + b) + c'\nu`` through a unified column-pivoted QR solver with minimum-norm SVD fallback on rank-deficient shock matrices, active-set LCP/QP enforcement when `floor` is active, and eigendecomposition whitening for PSD-singular average-inflation-targeting or zero-weighted outcome blocks (`lambda = [1.0, 0.0]` drops zero-weighted outcomes cleanly). Note the **half-quadratic loss convention**: `PolicyCounterfactual.loss_base` and `PolicyCounterfactual.loss_cf` equal ``\tfrac{1}{2}\sum_{h=1}^H \beta^{h-1}(\sum_i \lambda_i x_{i,h}^2 + \dots)``, half the unscaled discounted sum of squares, so the analytical gradient matches `foc_norm` directly without a factor of 2. Square well-conditioned menus solve ``\nu^{*} = -M^{-1} b`` directly (`:exact`), while thin empirical menus surface `error_path` and `rel_residual` explicitly.

### Horizon-Edge Truncation

Finite-horizon sequence-space projections truncate future news shocks beyond ``h = H``, so forward-looking counterfactual paths can exhibit small boundary distortions in the final 2–3 periods (`h = H - 2, \dots, H`) even when interior horizons (`h \le H - 4`) match infinite-horizon closed forms to machine precision. Pad `H` comfortably beyond the reporting horizon of interest (e.g., solve with `H = 40`–`60` when reporting the first 16–24 quarters) to keep truncation effects negligible across the displayed window.

### Error Diagnostics

- `ArgumentError`: thrown for mismatched horizons or variable symbols across `base`, `ce`, and `rule`/`loss`, missing uncertainty draws when `draws = :on`, non-square menus passed to `optimal_rule`, indeterminate baseline rules in `policy_news_matrix`, or `T_horizon < H` in HA `policy_causal_effects`.
- Enforceability and tail warnings: non-enforceable thin-menu rules (`rel_residual >= spanned_tol`) flag `pc.spanned == false`, and slowly decaying Wold tails (`tail_share > 0.01`) warn to increase `H`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Optimal Policy Perturbations](@ref optimal_policy_perturbations), [Multi-Model Robust Counterfactuals](@ref model_bank_counterfactuals), [Sequence-Space General Equilibrium](@ref sequence_space_jacobian), [ABCD Representation and Invertibility](@ref abcd_invertibility), [Structural Macroeconomics API](@ref api_structural).
