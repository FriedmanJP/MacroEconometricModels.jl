# [Optimal Policy Perturbations](@id optimal_policy_perturbations)

Evaluating whether an announced macroeconomic policy path is optimal—and quantifying the welfare-improving adjustment without committing to a single structural model—requires only baseline forecasts of objective gaps and the causal effects of identified policy shocks [barnichon_mesters2023](@cite). `MacroEconometricModels.jl` implements the Barnichon–Mesters Optimal Policy Perturbation (OPP) toolkit: gap-typed forecast containers (`policy_forecast`, `PolicyForecast`), quadratic loss builders (`policy_loss`, `ait_loss`, `smoothing_penalty`), plug-in OPP statistics (`opp`), two-source uncertainty inference with reversed-polarity credible bands (`estimate_opp`), constrained lower-bound and pledge optimization (`constrained_opp`, `zlb_constraint`, `FunctionConstraint`), decision-date revision sequences (`opp_sequence`), preference sensitivity (`opp_sensitivity`), and robust-weights extraction (`robust_weights`).

## Syntax

```julia
# 1. Gap-typed forecast and quadratic loss specification
fc   = policy_forecast(outcomes, values; sd=nothing, rho=0.9, n_draws=1000,
                       rng=rng, seed=nothing, H=length(first(values)),
                       cross_corr=:independent, min_sd=0.0, origin="")
fc_v = policy_forecast(var_or_bvar_fc, outcomes; targets=[], H=fc.horizon, origin="")
loss = policy_loss(outcomes, H; lambda, beta=1.0, instruments=Symbol[],
                   W_z=nothing, name="discounted diagonal")
ait  = ait_loss(Float64, H; beta=1/1.01, lambda_avg=0.6, lambda_t=0.4, lambda_y=1.0)

# 2. Unconstrained plug-in OPP and two-source uncertainty inference
r_opp = opp(fc, ce, loss; instrument_path=nothing, z_wedge=nothing)
r_est = estimate_opp(fc, ce, loss; instrument_path=nothing, z_wedge=nothing,
                     independent=true, levels=(0.60, 0.75, 0.90),
                     n_sim=2000, rng=rng, seed=nothing)

# 3. Constrained OPP (ZLB floors and state-contingent pledges)
c_zlb = zlb_constraint(; floor=0.0, instrument=:rate, horizons=1:typemax(Int))
c_fn  = FunctionConstraint(g, n_out, "liftoff pledge")
out_c = constrained_opp(fc, ce, loss, [c_zlb]; instrument_path=[:rate => p_ann],
                        z_wedge=nothing, method=:auto, delta0=nothing,
                        multistart=1, n_sim=0, levels=(0.6, 0.75, 0.9),
                        independent=true, rng=rng)

# 4. Historical decision-date sequences, sensitivity, and robust weights
sq   = opp_sequence(forecasts, ce, loss; dates=nothing, ce_by_date=nothing,
                    instrument_paths=nothing, constraints=OPPConstraint[],
                    z_wedge=nothing, n_sim=0, levels=(0.6, 0.75, 0.9),
                    independent=true, rng=rng)
seqs = opp_sensitivity(forecasts, ce, H; lambda_grid, build_loss)
rw   = robust_weights(seq_builder, theta_grid)
```

## Quick Start

```@setup opp_cf
using MacroEconometricModels, LinearAlgebra, Random, Distributions, Statistics
rng = Xoshiro(202612)
H = 12
nk_opp = @model OPPNK begin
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
sol_opp = solve(nk_opp)
ir_opp = irf(sol_opp, H)
base = baseline_path(ir_opp, "eps_d", [:infl => "π", :ygap => "y"], [:rate => "i"]; H=H)
ce_full = policy_news_matrix(nk_opp, :eps_i, [:infl => :π, :ygap => :y], [:rate => :i]; H=H)
ce_thin = PolicyCausalEffects(outcomes=[:infl, :ygap], instruments=[:rate],
                              Theta_x=[ce_full.Theta_x[1][:, 1:2], ce_full.Theta_x[2][:, 1:2]],
                              Theta_z=[ce_full.Theta_z[1][:, 1:2]],
                              shock_labels=["level", "slope"], source=:var)
loss = policy_loss([:infl, :ygap], H; lambda=[1.0, 0.5], beta=0.99)
```

Evaluate a baseline macroeconomic gap forecast (`policy_forecast`) against a two-shock thin causal-effect menu (`ce_thin`), running both plug-in [`opp`](@ref) and two-source uncertainty inference via [`estimate_opp`](@ref):

```@example opp_cf
fc = policy_forecast([:infl, :ygap], [-base.x[1] .- 0.25, -base.x[2] .- 0.30];
                     sd=[fill(0.25, H), fill(0.25, H)], n_draws=80,
                     rng=rng, origin="2025Q1")
p_ann = fill(0.25, H)
r_est = estimate_opp(fc, ce_thin, loss; instrument_path=[:rate => p_ann],
                     n_sim=200, rng=rng)
report(r_est)
```

Enforce a zero lower bound (`zlb_constraint`) on the recommended policy-rate path via [`constrained_opp`](@ref) and display the constrained perturbation result:

```@example opp_cf
out_zlb = constrained_opp(fc, ce_thin, loss, [zlb_constraint(; floor=0.0)];
                          instrument_path=[:rate => p_ann])
report(out_zlb.result)
```

## Model Specification

Let ``\mathbb{E}_t Y^0 \in \mathbb{R}^{n_x H}`` denote the stacked baseline forecast of policy objective **gaps** (deviations from target levels, enforced by [`PolicyForecast`](@ref)) under the announced policy path ``P^0``, and let ``R_y \in \mathbb{R}^{n_x H \times n_s}`` stack the dynamic causal responses of those outcomes to ``n_s < H`` empirically identified policy shocks [barnichon_mesters2023](@cite). Under quadratic loss ``L = (\mathbb{E}_t Y^0 + R_y \delta)' W (\mathbb{E}_t Y^0 + R_y \delta)`` with weight matrix ``W \succeq 0``, the Optimal Policy Perturbation minimizes quadratic loss along the identified shock directions:

```math
\delta^{*} = -\left(R_y' W R_y\right)^{-1} R_y' W \, \mathbb{E}_t Y^0,
\qquad
\nabla L(0) = R_y' W \, \mathbb{E}_t Y^0,
```

where:
- ``\delta^{*} \in \mathbb{R}^{n_s}`` is the optimal policy perturbation—identically minus the weighted least-squares regression coefficient of gap forecasts on policy-shock impulse responses,
- ``R_y`` stacks outcome responses to the identified shock subset (e.g., level and slope monetary policy shocks) and ``W`` is the block-diagonal `PolicyLoss` weight matrix,
- ``\nabla L(0) = 0 \iff \delta^{*} = 0`` tests the model-free targeting condition that forecasts must be orthogonal to policy-shock impulse responses at an optimal policy path.

Even when ``n_s < H`` (a thin empirical shock subset), rejecting ``\delta^{*} = 0`` rejects global optimality of the announced path, and moving by ``\delta^{*}`` strictly lowers quadratic loss along the spanned directions. Across consecutive decision dates ``t``, finite-horizon OPP revisions decompose identically into three components:

```math
\delta_t - \delta_{t-1} =
\underbrace{D_t \bigl(\mathbb{E}_t Y - \mathbb{E}_{t-1 \to t} Y\bigr)}_{\text{news}}
+ \underbrace{(D_t - D_{t-1}) \mathbb{E}_{t-1 \to t} Y}_{\text{preference / operator}}
+ \underbrace{D_{t-1} \bigl(\mathbb{E}_{t-1 \to t} Y - \mathbb{E}_{t-1} Y\bigr)}_{\text{aging}},
```

where:
- ``D_t = -(R_{y,t}' W_t R_{y,t})^{-1} R_{y,t}' W_t`` is the date-``t`` linear OPP projection operator,
- ``\mathbb{E}_{t-1 \to t} Y`` is the date-``(t-1)`` forecast shifted one period forward onto date ``t``'s calendar,
- ``\delta_t^{\text{tc}} = \delta_t - \text{pref}_t`` tracks time-consistent revisions driven purely by news and horizon roll.

## Empirical Usage

### Reversed-Polarity Credible Bands

In `r_est` (Quick Start), [`estimate_opp`](@ref) propagates uncertainty from both the empirical forecast distribution (`fc.draws`) and policy-shock IRF uncertainty (`ce.Theta_x_draws`) across `n_sim` resampling draws. Following [barnichon_mesters2023](@citet), credible intervals default to `(0.60, 0.75, 0.90)` with reversed decision polarity: for a policymaker averse to maintaining a suboptimal policy stance, rejecting optimality at lower credible levels (`60%`) is conservative because the null hypothesis asserts that the status-quo path is already optimal.

### Effective Lower Bound Constraints

When an unconstrained OPP recommends cutting the policy instrument below its effective lower bound, [`constrained_opp`](@ref) solves the inequality-constrained quadratic program ``\min_\delta L(\delta)`` subject to ``P^0 + R_p \delta \ge \text{floor}`` (`PathFloorConstraint` via `zlb_constraint`) or arbitrary `ForwardDiff`-differentiable nonlinear state-contingent liftoff pledges (`FunctionConstraint`) using NLopt SLSQP warm-started at the unconstrained OPP. Comparing `r_est` against `out_zlb.result` shows the optimal perturbation compressed onto the binding zero lower bound while keeping the KKT residual near machine precision.

### Decision-Date Revision Sequences

Running [`opp_sequence`](@ref) across a sequence of quarterly forecasts produces a full historical evaluation record along with the exact news, preference, and aging decomposition, while [`opp_sensitivity`](@ref) sweeps across alternative output-gap loss weights ``\lambda``:

```@example opp_cf
fcs_seq = [policy_forecast([:infl, :ygap],
                           [0.35 .* randn(rng, H), 0.35 .* randn(rng, H)];
                           sd=[fill(0.25, H), fill(0.25, H)],
                           n_draws=40, rng=rng, origin="Q$q") for q in 1:6]
dates_seq = ["2024Q1", "2024Q2", "2024Q3", "2024Q4", "2025Q1", "2025Q2"]
sq = opp_sequence(fcs_seq, ce_thin, loss; dates=dates_seq, n_sim=60, rng=rng)
report(sq)
```

```@example opp_cf
seqs = opp_sensitivity(fcs_seq, ce_thin, H; lambda_grid=[0.25, 0.5, 1.5],
                       build_loss=l -> policy_loss([:infl, :ygap], H;
                                                   lambda=[1.0, l], beta=0.99),
                       dates=dates_seq)
report(seqs[end])
```

![OPP decision-date sequence with 60/75/90% credible fans](../assets/plots/cf_opp_sequence.svg)
![OPP decision-date sequence with 60/75/90% credible fans (dark)](../assets/plots/cf_opp_sequence_dark.svg)

## Options

### Unconstrained OPP Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `rho` | `Real` | `0.9` | AR(1) cross-horizon error correlation when drawing synthetic forecast uncertainty in `policy_forecast`. |
| `n_draws` | `Int` | `1000` | Number of forecast uncertainty draws generated by `policy_forecast`. |
| `cross_corr` | `Union{Symbol,AbstractMatrix}` | `:independent` | Cross-variable forecast error correlation (`:independent` or correlation matrix). |
| `min_sd` | `Real` | `0.0` | Floor applied to forecast standard deviations in `policy_forecast`. |
| `beta` | `Real` | `1.0` | Discount factor in ``(0, 1]`` for `policy_loss`. |
| `instrument_path` | `Union{Nothing,AbstractVector}` | `nothing` | Announced baseline instrument paths (`[:rate => P0]`); required for recommendations and constraints. |
| `z_wedge` | `Union{Nothing,AbstractVector}` | `nothing` | Optional instrument target wedges entering quadratic loss. |
| `independent` | `Bool` | `true` | Independent two-source resampling (`true`) versus matched joint-posterior pairing (`false`). |
| `levels` | `Tuple` | `(0.60, 0.75, 0.90)` | Reversed-polarity OPP credible band levels in `estimate_opp`, `constrained_opp`, and `opp_sequence`. |
| `n_sim` | `Int` | `2000` | Two-source resampling draws in `estimate_opp` (`0` disables bands in `constrained_opp` and `opp_sequence`). |

### Constrained OPP Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `floor` | `Real` | `0.0` | Lower bound enforced on the instrument path by `zlb_constraint`. |
| `instrument` | `Symbol` | `:rate` | Instrument symbol constrained by `zlb_constraint`. |
| `method` | `Symbol` | `:auto` | Constrained solver in `constrained_opp` (`:auto` or `:slsqp` for NLopt SLSQP; `:projection` floor heuristic). |
| `delta0` | `Union{Nothing,AbstractVector}` | `nothing` | Optional custom starting vector overriding the unconstrained OPP warm start. |
| `multistart` | `Int` | `1` | Number of perturbed SLSQP restarts (set `> 1` for nonconvex `FunctionConstraint` pledges). |
| `dates` | `Union{Nothing,AbstractVector}` | `nothing` | Date labels matching `forecasts` in `opp_sequence`. |
| `ce_by_date` | `Union{Nothing,AbstractVector}` | `nothing` | Optional time-varying per-date `PolicyCausalEffects` containers in `opp_sequence`. |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `PolicyForecast{T}` | `outcomes`, `values`, `draws`, `H`, `origin` | `report(fc)` |
| `PolicyLoss{T}` | `outcomes`, `instruments`, `W_x`, `W_z`, `lambda`, `beta`, `name` | `opp`, `estimate_opp`, `constrained_opp`, `optimal_policy` |
| `OPPResult{T}` | `delta`, `delta_plugin`, `shock_labels`, `gradient`, `loss_base`, `loss_opp`, `Y_base`, `Y_opp`, `P_base`, `P_opp`, `delta_draws`, `bands`, `reject`, `n_failed`, `origin`, `H`, `manifest` | `report(r)`, `plot_result(r)` |
| `OPPSequence{T}` | `dates`, `delta`, `delta_tc`, `news_part`, `pref_part`, `aging_part`, `bands`, `reject`, `shock_labels`, `loss_name`, `manifest` | `report(sq)`, `plot_result(sq)` |

## Methodology

### Equivalence with Optimal Policy Projection

[`opp`](@ref) shares the exact weighted projection kernel `_optimal_projection` with [`optimal_policy`](@ref) [mckay_wolf2023, barnichon_mesters2023](@cite), replacing an impulse-response baseline path with a gap forecast ``\mathbb{E}_t Y^0``. For constrained problems, [`constrained_opp`](@ref) feeds analytic objective gradients ``R' W (\mathbb{E}_t Y^0 + R \delta)`` and exact `ForwardDiff` constraint Jacobians into NLopt SLSQP, verifies active-set KKT residuals ``\|\nabla L(\delta^*) - A_a' \max(\lambda, 0)\|``, and reports `binding` constraints alongside `warm_start_feasible`.

### Error Diagnostics

- `ArgumentError`: thrown for horizon or outcome mismatches across `fc`, `ce`, and `loss`, missing `instrument_path` when constraints or instrument penalties are active, empty `constraints` in `constrained_opp`, or infeasible constraint sets (the error names the most-violated constraint).
- Square-menu warning: passing a full square menu (`n_s == H`) to `opp` emits a warning because full-horizon OPP regression becomes ill-posed as shock columns grow; select a thin subset of empirically identified shocks.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Sequence-Space Policy Counterfactuals](@ref sequence_space_counterfactuals), [Multi-Model Robust Counterfactuals](@ref model_bank_counterfactuals), [Impulse-Response Minimum-Distance Estimation](@ref impulse_response_matching), [Structural Macroeconomics API](@ref api_structural).
