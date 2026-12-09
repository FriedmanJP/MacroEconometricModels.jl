# [Policy Counterfactuals & Optimal Perturbations](@id policy_counterfactuals)

Implements the sufficient-statistics toolkit for Lucas-robust monetary and macroeconomic policy counterfactuals across linear structural economies, heterogeneous-agent sequence-space blocks, and empirical VAR/BVAR/LP estimates. Unifies sequence-space causal menus (`PolicyCausalEffects`, `policy_news_matrix`, `policy_causal_effects`), McKay–Wolf rule, historical, forecast, and second-moment counterfactuals (`counterfactual_rule`, `counterfactual_history`, `counterfactual_forecast`, `counterfactual_moments`, `spanning_diagnostic`, `forecast_sufficiency`), Barnichon–Mesters Optimal Policy Perturbations (`opp`, `estimate_opp`, `constrained_opp`, `opp_sequence`, `opp_sensitivity`, `policy_loss`), and Caravello–McKay–Wolf quasi-Bayes model banks with behavioral discounting (`apply_behavioral`, `cognitive_discounting`, `sticky_expectations`, `ctw_covariance`, `estimate_irf_matching`).

## Syntax

```julia
# Sequence-space causal menus (linear Economy, HA steady state, and empirical IRFs)
ce_dsge = policy_news_matrix(econ, policy_shock, outcomes, instruments=[];
                             H=100, solver=:gensys, chunk=0)
ce_ha   = policy_causal_effects(spec, ss; outcomes, instruments=[:rate => :r],
                                H=100, T_horizon=300, rule_closure=:administered, dx=1e-4)
ce_emp  = policy_causal_effects(ir, shocks, outcomes, instruments=[];
                                H=ir.horizon, normalize=:none, source=:var)

# McKay-Wolf rule, optimal-policy, forecast, historical, and moment counterfactuals
pc   = counterfactual_rule(base, ce, rule; method=:auto, draws=:auto,
                           baseline_draws=:fixed, quantiles=(0.16, 0.5, 0.84), spanned_tol=0.05)
po   = optimal_policy(base, ce, loss; z_wedge=nothing, draws=:auto, baseline_draws=:fixed)
cf   = counterfactual_forecast(m, data_through_tstar, ce, policy; outcomes, instruments=[],
                               H=ce.H, wedge_init=nothing, draws=:auto, add_back=:forecast)
ch   = counterfactual_history(m, data, t_range, ce, policy; outcomes, instruments=[],
                              H=ce.H, dates=nothing, wedge_builder=nothing, draws=:auto)
cm   = counterfactual_moments(wold, ce, policy; outcomes, instruments=[], draws=:auto,
                              draw_source=:ce, frequencies=:none, warn_invertibility=true)
sd   = spanning_diagnostic(base, ce_emp, ce_full, policy; draws=:auto, tol=0.1, n_sim=200)
fs   = forecast_sufficiency(sol, observables; H=40)

# Barnichon-Mesters Optimal Policy Perturbations (OPP)
loss = policy_loss(outcomes, H; lambda, beta=1.0, instruments=Symbol[], W_z=nothing)
r    = opp(fc, ce, loss; instrument_path=nothing, z_wedge=nothing)
r_ci = estimate_opp(fc, ce, loss; instrument_path=nothing, independent=true,
                    levels=(0.60, 0.75, 0.90), n_sim=2000, rng=Random.default_rng())
rc   = constrained_opp(fc, ce, loss, constraints; instrument_path, method=:auto, multistart=1)
sq   = opp_sequence(forecasts, ce, loss; dates=nothing, ce_by_date=nothing, n_sim=0)
seqs = opp_sensitivity(forecasts, ce, H; lambda_grid, build_loss)

# Caravello-McKay-Wolf behavioral operators, CTW covariance, and model bank
J_cd   = cognitive_discounting(J, m)
J_st   = sticky_expectations(J, theta)
ce_beh = apply_behavioral(ce; m=1.0, theta=0.0, ri_gain=nothing, ri_rho=0.8)
V_ctw  = ctw_covariance(V_bar, block_len; bandwidth=8, eta=1.0)
mem    = estimate_irf_matching(menu_builder, target, priors, param_names;
                               name="model", H_news=25, n_adapt=20_000, burnin=10_000,
                               n_keep=20_000, thin=20, proposal_scale=0.36, T_store=0)
probs  = posterior_model_probs(members; prior=fill(1 / length(members), length(members)))
pooled = model_average(members, probs; n_pool=1000, subset=nothing)
```

## Quick Start

```@setup cf
using MacroEconometricModels, LinearAlgebra, Random, Distributions, Statistics
rng = Xoshiro(202602)
H = 12
nk = @model CounterfactualNK begin
    @parameters β = 0.99 κ = 0.1 σ = 1.0 φπ = 1.5
    @variables π, y, i
    @shocks begin
        eps_i ~ Normal(0, 1.0)
        eps_d ~ Normal(0, 1.0)
    end
    @equations begin
        :nkpc => π[t] = β * 𝔼[π[t + 1]] + κ * y[t]
        :is   => y[t] = 𝔼[y[t + 1]] - σ * (i[t] - 𝔼[π[t + 1]]) + eps_d[t]
        :tr   => i[t] = φπ * π[t] + eps_i[t]
    end
end
```

Solve the linear `Economy` and extract the baseline impulse response to a non-policy demand disturbance:

```@example cf
sol_nk = solve(nk)
ir_nk = irf(sol_nk, H)
base = baseline_path(ir_nk, "eps_d", [:infl => "π", :ygap => "y"], [:rate => "i"]; H=H)
(impact_infl=round(base.x[1][1]; digits=4),
 impact_ygap=round(base.x[2][1]; digits=4),
 impact_rate=round(base.z[1][1]; digits=4))
```

Extract the impact (`H = 1`) policy-shock response first, then assemble the full square ``H \times H`` news menu with `policy_news_matrix`:

```@example cf
ce_impact = policy_news_matrix(nk, :eps_i, [:infl => :π, :ygap => :y], [:rate => :i]; H=1)
(infl_s0=round(ce_impact.Theta_x[1][1, 1]; digits=4),
 ygap_s0=round(ce_impact.Theta_x[2][1, 1]; digits=4),
 rate_s0=round(ce_impact.Theta_z[1][1, 1]; digits=4))
```

```@example cf
ce = policy_news_matrix(nk, :eps_i, [:infl => :π, :ygap => :y], [:rate => :i]; H=H)
(square=is_square(ce), H=ce.H, antic_infl_s3=round(ce.Theta_x[1][1, 3]; digits=4))
```

## Specification & Usage

### Sequence-Space Causal Menus and Behavioral Operators

Every engine consumes a `PolicyCausalEffects` container holding ``H \times n_s`` matrices ``\Theta_x[i]`` and ``\Theta_z[k]`` of outcome and instrument responses to ``n_s`` identified policy shocks. Square menus (`n_s == H`, built from linear `Economy` models via `policy_news_matrix` or one-asset heterogeneous-agent economies via `policy_causal_effects` / `sequence_jacobian` / `block_jacobian` [auclert_etal2021](@cite)) span every horizon announcement and enforce counterfactual rules exactly; thin containers (`n_s < H`, extracted from VAR/BVAR/LP/sign-set IRFs via `policy_causal_effects`) yield least-squares projections with explicit implementation-error diagnostics.

For heterogeneous-agent economies (`Presets.huggett` with compact asset grid `n_a = 25`), `block_steady_state` and `block_jacobian` compute the fake-news Jacobian ``J[t, s] = \partial C_t / \partial r_s`` directly; `cognitive_discounting` [gabaix2020](@cite) and `sticky_expectations` attenuate forward anticipation entries ``t < s`` in ``O(T^2)`` time, while `apply_behavioral` transforms entire square menus (and all stored draws):

```@example cf
hug = Presets.huggett(; credit_limit=-2.0, a_max=8.0, n_a=25)
hh = hug.blocks[1]
pe_ha = block_steady_state(hh, Dict(:r => -0.0134, :w => 1.0), block_parameters(hh))
(C_ss=round(pe_ha[:C]; digits=4), A_ss=round(pe_ha[:A]; digits=4))
```

```@example cf
J_ha = block_jacobian(hh, 16; inputs=Dict(:r => -0.0134, :w => 1.0))
J_Cr = J_ha[(:C, :r)]
ce_ha = PolicyCausalEffects(outcomes=[:cons], instruments=[:rate],
                            Theta_x=[J_Cr[1:H, 1:H]],
                            Theta_z=[Matrix{Float64}(I, H, H)], source=:hank)
J_cd = cognitive_discounting(J_Cr, 0.75)
J_st = sticky_expectations(J_Cr, 0.75)
ce_beh = apply_behavioral(ce; m=0.75)
(ha_impact=round(J_Cr[1, 1]; digits=4), ha_antic_h4=round(J_Cr[1, 4]; digits=4),
 cd_antic_h4=round(J_cd[1, 4]; digits=4), st_antic_h4=round(J_st[1, 4]; digits=4),
 nk_beh_ratio=round(ce_beh.Theta_x[1][1, 3] / ce.Theta_x[1][1, 3]; digits=4))
```

Notice that an anticipated future rate hike (`s = 4`) depresses date-1 consumption under FIRE (`ha_antic_h4 < 0`), while cognitive discounting (`m = 0.75`) and sticky expectations (`theta = 0.75`) attenuate the anticipatory response without distorting unanticipated impact (`s = 1`). For compiled one-asset HA specifications with an `HASteadyState`, `policy_causal_effects(spec, ss; outcomes, instruments=[:rate => :r], rule_closure=:administered)` wraps this sequence-space pipeline directly (supporting `:market` zero-net-supply closure on Huggett economies).

### McKay–Wolf Rule, Moment, Forecast, and Historical Counterfactuals

Writing an alternative stabilization rule over stacked ``H``-period paths as ``\sum_i A_x[i] x_i + \sum_k A_z[k] z_k = \text{wedge}``, McKay & Wolf [mckay_wolf2023](@cite) solve for the unique date-0 policy-shock vector ``\nu^{*}`` enforcing the rule without re-solving the private sector:

```math
\nu^{*} = \arg\min_{\nu} \, \lVert M \nu + b \rVert_2^2, \qquad M = \sum_i A_x[i] \Theta_x[i] + \sum_k A_z[k] \Theta_z[k], \qquad b = \sum_i A_x[i] x^{\text{base}}_i + \sum_k A_z[k] z^{\text{base}}_k - \text{wedge},
```

where:
- ``\nu^{*} \in \mathbb{R}^{n_s}`` is the date-0 policy-shock vector applied once to form ``x^{\text{cf}}_i = x^{\text{base}}_i + \Theta_x[i]\nu^{*}`` and ``z^{\text{cf}}_k = z^{\text{base}}_k + \Theta_z[k]\nu^{*}``,
- ``M`` maps policy shocks into rule discrepancies and ``b`` is the baseline rule discrepancy,
- ``e = M\nu^{*} + b`` is the implementation-error path (`error_path`) whose relative norm `rel_residual` measures enforceability.

```@example cf
pc = counterfactual_rule(base, ce, rate_peg_rule(H))
report(pc)
```

![Rate-peg counterfactual on a New Keynesian news menu](assets/plots/cf_counterfactual.svg)
![Rate-peg counterfactual on a New Keynesian news menu (dark)](assets/plots/cf_counterfactual_dark.svg)

Under a square news menu, the rate peg (`rate_peg_rule`) holds exactly (`rel_residual = 0.0`). Rule templates include `rate_peg_rule`, `rate_target_rule`, `inflation_target_rule`, `output_gap_rule`, `ngdp_rule`, `taylor_rule`, and `custom_rule`. Minimizing a quadratic `PolicyLoss` (`policy_loss`, `ait_loss`, `smoothing_penalty`) via `optimal_policy` produces paths identical to enforcing its implied targeting rule `optimal_rule(ce, loss)`:

```@example cf
loss = policy_loss([:infl, :ygap], H; lambda=[1.0, 0.25], beta=0.99)
po = optimal_policy(base, ce, loss)
pc_opt = counterfactual_rule(base, ce, optimal_rule(ce, loss))
(loss_base=round(po.loss_base; digits=5), loss_cf=round(po.loss_cf; digits=5),
 foc_norm=round(po.foc_norm; digits=8),
 targeting_gap=round(maximum(abs, pc_opt.x_cf[1] .- po.x_cf[1]); digits=10))
```

Under forecast-sufficiency (invertibility), `counterfactual_moments` re-solves every orthonormalized Wold column to compute counterfactual variances ``\Sigma^{\text{cf}} = \sum_{h=1}^{H} \tilde{\Theta}_h \tilde{\Theta}_h'`` (optionally band-limited via `frequencies = :business_cycle`), while `counterfactual_history` and `counterfactual_forecast` roll forward re-solved forecast revisions ``(\mathbb{E}_t - \mathbb{E}_{t-1})[y_{t+h}]`` without identifying non-policy shocks:

```@example cf
T_hist = 16
E_hist = zeros(T_hist, 2); E_hist[4:12, 2] = randn(rng, 9)
Y_hist = zeros(T_hist, 3)
for t in 1:T_hist
    Y_hist[t, :] = sol_nk.G1 * (t == 1 ? zeros(3) : Y_hist[t - 1, :]) + sol_nk.impact * E_hist[t, :]
end
m_var = VARModel(Y_hist, 1, vcat(zeros(1, 3), Matrix(sol_nk.G1')), zeros(T_hist - 1, 3),
                 Matrix(sol_nk.impact * sol_nk.impact' + 1e-10 * I), 0.0, 0.0, 0.0, ["π", "y", "i"])
wold_nk = wold_representation(m_var; H=H)
rule_hawk = taylor_rule(H; rho=0.0, phi_pi=3.0, phi_y=0.0,
                        outcomes=[:infl, :ygap], instruments=[:rate])
cm = counterfactual_moments(wold_nk, ce, rule_hawk;
                            outcomes=[:infl => "π", :ygap => "y"],
                            instruments=[:rate => "i"], warn_invertibility=false)
report(cm)
```

![Counterfactual volatility under an alternative policy rule](assets/plots/cf_moments.svg)
![Counterfactual volatility under an alternative policy rule (dark)](assets/plots/cf_moments_dark.svg)

```@example cf
ch = counterfactual_history(m_var, Y_hist, 4:10, ce, rule_hawk;
                            outcomes=[:infl => "π", :ygap => "y"],
                            instruments=[:rate => "i"], H=H)
cf_one = counterfactual_forecast(m_var, Y_hist[1:10, :], ce, rule_hawk;
                                 outcomes=[:infl => "π", :ygap => "y"],
                                 instruments=[:rate => "i"], H=H)
(hist_infl_gap=round(maximum(abs, ch.cf[:, 1] .- ch.realized[:, 1]); digits=4),
 fc_infl_h1=round(cf_one.x_cf[1][1]; digits=4),
 max_rel_res=round(maximum(ch.rel_residual); digits=8))
```

### Spanning and Forecast-Sufficiency Diagnostics

Two diagnostics evaluate when empirical shocks and observables suffice [caravello_mckay_wolf2025](@cite). `spanning_diagnostic` compares a thin empirical projection (`ce_emp`) against a square model menu (`ce_full`) and computes the share `loading_inside` of the exact instrument perturbation lying inside the empirical span; `forecast_sufficiency` evaluates the population ratio of Wold-innovations forecast-error variances to full-information forecast-error variances:

```@example cf
ce_thin = PolicyCausalEffects(outcomes=[:infl, :ygap], instruments=[:rate],
                              Theta_x=[ce.Theta_x[1][:, 1:2], ce.Theta_x[2][:, 1:2]],
                              Theta_z=[ce.Theta_z[1][:, 1:2]],
                              shock_labels=["level", "slope"], source=:var)
sd = spanning_diagnostic(base, ce_thin, ce, loss)
report(sd)
```

![Empirical versus model-extrapolated counterfactual spanning diagnostic](assets/plots/cf_spanning.svg)
![Empirical versus model-extrapolated counterfactual spanning diagnostic (dark)](assets/plots/cf_spanning_dark.svg)

```@example cf
fs = forecast_sufficiency(sol_nk, [:π, :y]; H=12)
report(fs)
```

![Wold versus full-information forecast-error variance ratios](assets/plots/cf_sufficiency.svg)
![Wold versus full-information forecast-error variance ratios (dark)](assets/plots/cf_sufficiency_dark.svg)

### Barnichon–Mesters Optimal Policy Perturbations (OPP)

Given a baseline forecast of objective **gaps** ``\mathbb{E}_t Y^0`` (`PolicyForecast`, never levels) and policy-shock responses ``R_y``, Barnichon & Mesters [barnichon_mesters2023](@cite) test whether announced policy is optimal and compute the loss-minimizing adjustment:

```math
\delta^{*} = -\left(R_y' W R_y\right)^{-1} R_y' W \, \mathbb{E}_t Y^0, \qquad \delta_t - \delta_{t-1} = \underbrace{D_t (\mathbb{E}_t Y - \mathbb{E}_{t-1 \to t} Y)}_{\text{news}} + \underbrace{(D_t - D_{t-1}) \mathbb{E}_{t-1 \to t} Y}_{\text{preference}} + \underbrace{D_{t-1} (\mathbb{E}_{t-1 \to t} Y - \mathbb{E}_{t-1} Y)}_{\text{aging}},
```

where:
- ``\delta^{*} \in \mathbb{R}^{n_s}`` is the optimal policy perturbation (minus the WLS coefficient of gap forecasts on IRFs),
- ``R_y`` stacks outcome responses to the identified shock subset and ``W`` is the block-diagonal `PolicyLoss` weight matrix,
- ``D_t = -(R_{y,t}' W_t R_{y,t})^{-1} R_{y,t}' W_t`` is the date-``t`` OPP projection operator and ``\mathbb{E}_{t-1 \to t} Y`` is the prior forecast rolled forward one period.

`opp` computes the plug-in statistic, `estimate_opp` propagates two-source IRF and forecast uncertainty with reversed-polarity 60/75/90% credible bands (rejecting at lower levels is conservative against running non-optimal policy), `constrained_opp` imposes linear floor (`zlb_constraint`) or nonlinear `FunctionConstraint` pledges via SLSQP, and `opp_sequence` / `opp_sensitivity` track revisions and preference robustness over decision dates:

```@example cf
fc = policy_forecast([:infl, :ygap], [-base.x[1] .- 0.25, -base.x[2] .- 0.30];
                     sd=[fill(0.25, H), fill(0.25, H)], n_draws=60, rng=rng, origin="2025Q1")
p_ann = fill(0.25, H)
r_opp = opp(fc, ce_thin, loss; instrument_path=[:rate => p_ann])
r_est = estimate_opp(fc, ce_thin, loss; instrument_path=[:rate => p_ann],
                     n_sim=150, rng=rng)
report(r_est)
```

```@example cf
out_zlb = constrained_opp(fc, ce_thin, loss, [zlb_constraint(; floor=0.0)];
                          instrument_path=[:rate => p_ann])
(delta_unconstrained=round.(r_opp.delta; digits=4),
 delta_zlb=round.(out_zlb.result.delta; digits=4),
 min_rate_zlb=round(minimum(out_zlb.result.P_opp[1]); digits=4),
 kkt_res=round(out_zlb.kkt_residual; digits=6),
 warm_feasible=out_zlb.warm_start_feasible)
```

```@example cf
fcs_seq = [policy_forecast([:infl, :ygap], [0.4 .* randn(rng, H), 0.4 .* randn(rng, H)];
                           sd=[fill(0.25, H), fill(0.25, H)], n_draws=40, rng=rng,
                           origin="Q$q") for q in 1:6]
sq = opp_sequence(fcs_seq, ce_thin, loss;
                  dates=["2024Q1", "2024Q2", "2024Q3", "2024Q4", "2025Q1", "2025Q2"])
seqs = opp_sensitivity(fcs_seq, ce_thin, H; lambda_grid=[0.5, 1.0, 2.0],
                       build_loss=l -> policy_loss([:infl, :ygap], H; lambda=[1.0, l], beta=0.99))
report(sq)
```

![OPP decision-date sequence with 60/75/90% credible fans](assets/plots/cf_opp_sequence.svg)
![OPP decision-date sequence with 60/75/90% credible fans (dark)](assets/plots/cf_opp_sequence_dark.svg)

### Caravello–McKay–Wolf Quasi-Bayes Model Bank

To discipline structural extrapolation with empirical policy-shock IRFs [caravello_mckay_wolf2025](@cite), `stacked_irf_target` and `ctw_covariance` construct a non-diagonal triangular-kernel-damped target covariance ``V``, `estimate_irf_matching` samples the restricted-GLS quasi-posterior over non-policy parameters (rule coefficients are unidentified by rule immateriality), `posterior_model_probs` converts Geweke modified-harmonic-mean marginal likelihoods into model weights, and `model_average` pools menus across models and parameter draws:

```@example cf
H_b = 6
menu_re(psi) = policy_news_matrix(update_params(nk, :κ => psi[1]), :eps_i,
                                  [:infl => :π, :ygap => :y]; H=H_b)
menu_beh(psi) = apply_behavioral(menu_re(psi); m=0.35)
ce0_b = menu_re([0.1])
nu_true = [0.5, -0.2, 0.1]
th_hat = vcat(ce0_b.Theta_x[1][:, 1:3] * nu_true, ce0_b.Theta_x[2][:, 1:3] * nu_true)
V_raw = [5e-6 * 0.9^abs(a - b) for a in 1:(2 * H_b), b in 1:(2 * H_b)]
V_ctw = ctw_covariance(V_raw, H_b; bandwidth=4)
idx_b = vcat([(var=:infl, shock=1, h=h) for h in 1:H_b],
             [(var=:ygap, shock=1, h=h) for h in 1:H_b])
tgt_b = (theta_hat=th_hat, V_bar=V_ctw.V, index=idx_b)
priors_b = [truncated(Normal(0.1, 0.05), 0.01, 0.5)]
(target_dim=length(th_hat), psd_repair=V_ctw.repair)
```

```@example cf
m_re = estimate_irf_matching(menu_re, tgt_b, priors_b, [:kappa];
                             name="RE", H_news=3, n_adapt=80, burnin=40,
                             n_keep=120, thin=4, proposal_scale=5.66, rng=rng)
(model=m_re.name, log_ml=round(m_re.log_marglik; digits=2),
 kappa_med=round(median(m_re.theta_draws[:, 1]); digits=4))
```

```@example cf
m_beh = estimate_irf_matching(menu_beh, tgt_b, priors_b, [:kappa];
                              name="Behavioral", H_news=3, n_adapt=80, burnin=40,
                              n_keep=120, thin=4, proposal_scale=5.66, rng=rng)
probs = posterior_model_probs([m_re, m_beh])
pooled = model_average([m_re, m_beh], probs; n_pool=30, rng=rng)
report([m_re, m_beh])
```

The well-specified rational-expectations member dominates the posterior model probabilities over the distorted behavioral variant, and `pooled` propagates both parameter and model uncertainty into downstream `counterfactual_rule` and `optimal_policy` bands.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `H` | `Int` | `100` | Truncation horizon for `policy_news_matrix` and HA `policy_causal_effects` (`40` on `forecast_sufficiency`). |
| `solver` | `Symbol` | `:gensys` | Linear DSGE solver for `policy_news_matrix` (`:gensys`, `:klein`, or `:blanchard_kahn`). |
| `chunk` | `Int` | `0` | News-horizon chunk size for `policy_news_matrix` (`0` builds monotonically in one solve). |
| `T_horizon` | `Int` | `300` | Internal HA sequence-space Jacobian horizon (`T_horizon >= H + 50` avoids edge bias). |
| `rule_closure` | `Symbol` | `:administered` | HA rate-wedge closure (`:administered` for any one-asset model; `:market` for Huggett). |
| `dx` | `Real` | `1e-4` | Finite-difference step for HA backward EGM derivatives in `sequence_jacobian` / `policy_causal_effects`. |
| `method` | `Symbol` | `:auto` | Projection kernel (`:auto`, `:ls`, `:exact`) on `counterfactual_rule`; `:auto`/`:slsqp`/`:projection` on `constrained_opp`. |
| `draws` | `Symbol` | `:auto` | Uncertainty draw propagation mode (`:auto`, `:on`, or `:off`). |
| `baseline_draws` | `Symbol` | `:fixed` | Baseline draw handling (`:fixed` holds point baseline; `:match` pairs draws from one posterior). |
| `spanned_tol` | `Real` | `0.05` | Relative implementation-error threshold for `PolicyCounterfactual.spanned`. |
| `add_back` | `Symbol` | `:forecast` | `counterfactual_forecast` mode (`:forecast` adds back pre-existing path; `:none` returns pure revision). |
| `draw_source` | `Symbol` | `:ce` | Uncertainty source for `counterfactual_moments` (`:ce`, `:wold`, or `:both`). |
| `frequencies` | `Any` | `:none` | Frequency band for `counterfactual_moments` (`:none`, `:business_cycle`, or `(ω_lo, ω_hi)`). |
| `warn_invertibility` | `Bool` | `true` | Emit reminder that `counterfactual_moments` requires Wold forecast-sufficiency. |
| `independent` | `Bool` | `true` | Independent two-source resampling (`true`) vs matched joint-posterior pairing (`false`) in `estimate_opp`. |
| `levels` | `Tuple` | `(0.60, 0.75, 0.90)` | Reversed-polarity OPP credible band levels in `estimate_opp` / `opp_sequence`. |
| `n_sim` | `Int` | `2000` | Two-source simulation draws in `estimate_opp` (`200` on `spanning_diagnostic`, `0` on `constrained_opp` / `opp_sequence`). |
| `multistart` | `Int` | `1` | Perturbed SLSQP starting points in `constrained_opp` (use `> 1` for nonconvex pledges). |
| `m` | `Real` | `1.0` | Gabaix cognitive-discounting factor in `[0, 1]` on `apply_behavioral`. |
| `theta` | `Real` | `0.0` | Sticky-expectations non-update probability in `[0, 1]` on `apply_behavioral`. |
| `bandwidth` | `Int` | `8` | Triangular kernel cutoff in `ctw_covariance` (zeroes off-diagonals with ``|i_h - j_h| \ge \text{bandwidth}``). |
| `eta` | `Real` | `1.0` | Triangular kernel decay exponent in `ctw_covariance`. |
| `H_news` | `Int` | `25` | Number of leading news columns fit by restricted GLS per shock block in `estimate_irf_matching`. |
| `proposal_scale` | `Real` | `0.36` | Adaptive RWMH proposal covariance multiplier in `estimate_irf_matching`. |
| `T_store` | `Int` | `0` | Stored posterior menu horizon truncation in `estimate_irf_matching` (`0` keeps full `H`). |
| `n_pool` | `Int` | `1000` | Pooled `(model, draw)` samples drawn by `model_average`. |

## Stored Results

| Result Type | Key Fields | Accessors / Verbs |
|---|---|---|
| `PolicyCausalEffects{T}` | `outcomes`, `instruments`, `Theta_x`, `Theta_z`, `Theta_x_draws`, `Theta_z_draws`, `H`, `shock_labels`, `source`, `manifest` | `report`, `is_square`, `apply_behavioral`, `stacked_irf_target`, `save_model` |
| `PolicyCounterfactual{T}` | `outcomes`, `instruments`, `x_base`, `z_base`, `x_cf`, `z_cf`, `x_bands`, `z_bands`, `nu`, `error_path`, `rel_residual`, `spanned`, `loss_base`, `loss_cf`, `foc_norm` | `report`, `plot_result`, `save_model` |
| `CounterfactualHistory{T}` | `dates`, `varnames`, `realized`, `cf`, `cf_bands`, `nu`, `rel_residual`, `policy_name`, `H`, `n_draws_used`, `n_draws_failed` | `report`, `plot_result`, `save_model` |
| `CounterfactualMoments{T}` | `varnames`, `Sigma_base`, `Sigma_cf`, `sd_base`, `sd_cf`, `corr_base`, `corr_cf`, `sd_cf_bands`, `Theta_cf`, `tail_share`, `freq_band` | `report`, `plot_result`, `save_model` |
| `SpanningDiagnostic{T}` | `gap`, `gap_rel`, `loading_inside`, `rel_residual_emp`, `spanned`, `outcomes`, `x_cf_emp`, `x_cf_full`, `bands_gap`, `manifest` | `report`, `plot_result` |
| `ForecastSufficiency{T}` | `observables`, `fev_ratio`, `one_step_ratio`, `invertible`, `H` | `report`, `plot_result` |
| `OPPResult{T}` | `delta`, `delta_plugin`, `shock_labels`, `gradient`, `loss_base`, `loss_opp`, `Y_base`, `Y_opp`, `P_base`, `P_opp`, `delta_draws`, `bands`, `reject`, `n_failed`, `manifest` | `report`, `plot_result` |
| `OPPSequence{T}` | `dates`, `delta`, `delta_tc`, `news_part`, `pref_part`, `aging_part`, `bands`, `reject`, `shock_labels`, `loss_name`, `manifest` | `report`, `plot_result` |
| `ModelBankMember{T}` | `name`, `param_names`, `theta_draws`, `log_post`, `log_marglik`, `menu_draws`, `acceptance_rate`, `H_news`, `manifest` | `report`, `posterior_model_probs`, `model_average` |

## Methods & Formulas

- **Unified weighted projection kernel**: Rule counterfactuals, optimal policy, OPP, and restricted-GLS IRF matching all reduce to minimizing ``(M\nu + b)' W (M\nu + b) + 2 c'\nu`` via whitened column-pivoted QR (with SVD minimum-norm fallback on collinear shock columns and eigendecomposition whitening for PSD-singular AIT weights). Square well-conditioned menus use exact linear solves ``\nu^{*} = -M^{-1} b``; thin containers surface `error_path` and `rel_residual` directly [mckay_wolf2023](@cite).
- **Shared news pipeline & rule immateriality**: `policy_news_matrix` appends an ``(H - 1)``-register Laseen–Svensson news pipeline to a linear `Economy` so state dimension grows linearly in ``H`` rather than quadratically. While ``\Theta_\nu`` depends on the baseline closure rule, counterfactuals constructed from it are invariant across any determinacy-inducing closure.
- **Historical & moment assumptions**: Level counterfactuals (`counterfactual_rule`, `opp`) never require invertibility. `counterfactual_moments` (VMA sum or 512-point Riemann band-limited spectral integral) and `counterfactual_history` (rolled forecast revisions) require forecast-sufficiency of observables, diagnosed in population by `forecast_sufficiency` via the steady-state Kalman DARE [caravello_mckay_wolf2025](@cite).
- **Diagnostics & error conditions**: Horizon or symbol mismatches, missing draws under `draws = :on`, non-square menus passed to `optimal_rule` / `apply_behavioral` / `estimate_irf_matching`, indeterminate closures in `policy_news_matrix`, two-asset specs in HA `policy_causal_effects`, and infeasible constraint sets in `constrained_opp` throw descriptive `ArgumentError`s; rank-deficient shock matrices, non-enforceable rules (`rel_residual >= spanned_tol`), and unconverged VMA tails (`tail_share > 0.01`) emit explicit warnings.

## References

- Auclert, Bardóczy, Rognlie & Straub (2021): [auclert_etal2021](@cite)
- Barnichon & Mesters (2023): [barnichon_mesters2023](@cite)
- Caravello, McKay & Wolf (2025): [caravello_mckay_wolf2025](@cite)
- Gabaix (2020): [gabaix2020](@cite)
- McKay & Wolf (2023): [mckay_wolf2023](@cite)

**See also:** [Structural DSL Overview](@ref dsl_overview), [Perturbation Solvers](@ref solvers_perturbation), [Heterogeneous Agents & Sequence-Space Jacobians](@ref heterogeneous_agents), [Structural Estimation](@ref structural_estimation), [Rational Inattention & Information Frictions](@ref rational_inattention), [Extending Blocks & Traits](@ref extending_blocks).
