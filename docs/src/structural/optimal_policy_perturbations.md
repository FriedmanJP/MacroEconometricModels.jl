# [Optimal Policy Perturbations](@id optimal_policy_perturbations)

Evaluating whether an announced macroeconomic policy path is optimal—and quantifying the welfare-improving adjustment without committing to a single structural model—requires only baseline forecasts of objective gaps and the causal effects of identified policy shocks [barnichon_mesters2023](@cite). `MacroEconometricModels.jl` implements the Barnichon–Mesters Optimal Policy Perturbation (OPP) toolkit: gap-typed forecast containers (`policy_forecast`, `PolicyForecast`), quadratic loss builders (`policy_loss`, `ait_loss`, `smoothing_penalty`), plug-in OPP statistics (`opp`), two-source uncertainty inference with reversed-polarity credible bands (`estimate_opp`), constrained lower-bound and pledge optimization (`constrained_opp`, `zlb_constraint`, `FunctionConstraint`), decision-date revision sequences (`opp_sequence`), and preference-weight sensitivity (`opp_sensitivity`, `robust_weights`).

## Syntax

```julia
# 1. Gap-typed forecast and quadratic loss specification
fc_v = policy_forecast(m_or_fc, outcomes; targets=[], H=12, origin="",
                       ci_method=:none, n_boot=500, rng=rng)
fc   = policy_forecast(outcomes, values; sd=nothing, rho=0.9, n_draws=1000,
                       rng=rng, seed=nothing, H=length(first(values)),
                       cross_corr=:independent, min_sd=0.0, origin="")
loss = policy_loss(outcomes, H; lambda, beta=1.0, instruments=Symbol[],
                   W_z=nothing, name="discounted diagonal")
ait  = ait_loss(Float64, H; beta=1/1.01, lambda_avg=0.6, lambda_t=0.4, lambda_y=1.0)

# 2. Unconstrained plug-in OPP and two-source uncertainty inference
r_opp = opp(fc, ce, loss; instrument_path=nothing, z_wedge=nothing,
            ridge=0.0, ridge_weights=nothing)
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

Evaluate the 2009Q2 Great Recession US macroeconomic gap forecast (`ygap = -2.79%`, `infl = -0.67%`, federal funds rate `0.18%` in `load_example(:mp_shocks)`) against the empirical Romer and Romer (2004) narrative monetary causal effect (`ce_rr`) [romer_romer2004, wieland_yang2020, barnichon_mesters2023](@cite), then enforce the effective zero lower bound (`zlb_constraint(; floor=0.0)`) via [`constrained_opp`](@ref):

```@example opp_cf
using MacroEconometricModels, Random

rng = Xoshiro(202612)
H = 12
mp = load_example(:mp_shocks)
win = mp["1969Q1" => "2007Q4", ["ygap", "infl", "ffr", "lpcom", "rr"]]
lp_rr = estimate_lp_iv(to_matrix(win[:, 1:4]), 3, reshape(win[:, "rr"], :, 1),
                       H - 1; lags=2, response_vars=[1, 2, 3],
                       varnames=["ygap", "infl", "ffr", "lpcom"])
ce_rr = policy_causal_effects(lp_rr, [:infl => "infl", :ygap => "ygap"],
                              [:rate => "ffr"]; H=H, n_draws=120, rng=rng)

dates_seq = ["2008Q3", "2008Q4", "2009Q1", "2009Q2", "2009Q3", "2009Q4"]
fcs_seq = map(dates_seq) do dt
    sub = to_matrix(mp["1969Q1" => dt, ["ygap", "infl", "ffr"]])
    m_t = estimate_var(sub, 2; varnames=["ygap", "infl", "ffr"])
    policy_forecast(m_t, [:infl => "infl", :ygap => "ygap"]; H=H,
                    targets=[:infl => 2.0, :ygap => 0.0],
                    origin=dt, ci_method=:bootstrap, n_boot=60, rng=rng)
end

loss = policy_loss([:infl, :ygap], H; lambda=[1.0, 0.25], beta=0.99)
fc_09 = fcs_seq[4]
p_ann = fill(0.18, H)

r_est = estimate_opp(fc_09, ce_rr, loss; instrument_path=[:rate => p_ann],
                     n_sim=150, rng=Xoshiro(2026))
report(r_est)

out_zlb = constrained_opp(fc_09, ce_rr, loss, [zlb_constraint(; floor=0.0)];
                          instrument_path=[:rate => p_ann])
report(out_zlb)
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
- ``R_y`` stacks outcome responses to the identified empirical shock subset (here the narrative Romer–Romer monetary policy shock) and ``W`` is the block-diagonal `PolicyLoss` weight matrix,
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

In `r_est` (Quick Start), [`estimate_opp`](@ref) propagates uncertainty from both the expanding-window US VAR(2) forecast distribution (`fc_09.draws`) and the Romer–Romer narrative LP-IV impulse-response covariance (`ce_rr.Theta_x_draws`) across `n_sim` resampling draws. Following [barnichon_mesters2023](@citet), credible intervals default to `(0.60, 0.75, 0.90)` with reversed decision polarity: for a policymaker averse to maintaining a suboptimal policy stance, rejecting optimality at lower credible levels (`60%`) is conservative because the null hypothesis asserts that the status-quo path is already optimal.

### Effective Lower Bound Constraints

At the 2009Q2 Great Recession trough, inflation (`-0.67%`) fell well below the `2.0%` target while the output gap dropped to `-2.79%`, so the unconstrained OPP prescribes easing well below the prevailing `0.18%` federal funds rate into negative nominal territory. Passing `zlb_constraint(; floor=0.0)` to [`constrained_opp`](@ref) solves the inequality-constrained quadratic program ``\min_\delta L(\delta)`` subject to ``P^0 + R_p \delta \ge 0`` (or arbitrary `ForwardDiff`-differentiable nonlinear state-contingent liftoff pledges via `FunctionConstraint`) using NLopt SLSQP warm-started at the unconstrained OPP, pinning the active lower bound with KKT residual near machine precision.

### Great Recession Decision-Date Sequence

Running [`opp_sequence`](@ref) across the six consecutive expanding-window US decision dates `2008Q3–2009Q4` produces the historical revision record and exact news, preference, and aging decomposition, while [`opp_sensitivity`](@ref) sweeps across alternative output-gap loss weights ``\lambda``:

```@example opp_cf
sq = opp_sequence(fcs_seq, ce_rr, loss; dates=dates_seq, n_sim=80, rng=Xoshiro(303))
report(sq)

seqs = opp_sensitivity(fcs_seq, ce_rr, H; lambda_grid=[0.25, 0.5, 1.5],
                       build_loss=l -> policy_loss([:infl, :ygap], H;
                                                   lambda=[1.0, l], beta=0.99),
                       dates=dates_seq)
fig_opp = plot_result(sq; view=:fan)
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
| `ConstrainedOPPResult{T}` | `result`, `method_used`, `warm_start_feasible`, `binding`, `kkt_residual`, `manifest` | `report(out_c)` |
| `OPPSequence{T}` | `dates`, `delta`, `delta_tc`, `news_part`, `pref_part`, `aging_part`, `bands`, `reject`, `shock_labels`, `loss_name`, `manifest` | `report(sq)`, `plot_result(sq)` |

## Methodology

### Equivalence with Optimal Policy Projection

[`opp`](@ref) shares the exact weighted projection kernel `_optimal_projection` with [`optimal_policy`](@ref) [mckay_wolf2023, barnichon_mesters2023](@cite), replacing an impulse-response baseline path with a gap forecast ``\mathbb{E}_t Y^0``. Both containers report quadratic losses under the **half-quadratic** convention ``L = \tfrac{1}{2}\sum_{h=1}^H \beta^{h-1}\bigl(\sum_i \lambda_i x_{i,h}^2 + \dots\bigr)`` (so `loss_base` and `loss_opp` equal half the unscaled discounted sum of squares, matching first-order condition gradients ``\nabla L = R' W (\mathbb{E}_t Y^0 + R \delta)`` without an extra factor of 2). For constrained problems, [`constrained_opp`](@ref) feeds analytic objective gradients ``R' W (\mathbb{E}_t Y^0 + R \delta)`` and exact `ForwardDiff` constraint Jacobians into NLopt SLSQP, verifies active-set KKT residuals ``\|\nabla L(\delta^*) - A_a' \max(\lambda, 0)\|``, and reports `binding` constraints alongside `warm_start_feasible`.

### Error Diagnostics

- `ArgumentError`: thrown for horizon or outcome mismatches across `fc`, `ce`, and `loss`, missing `instrument_path` when constraints or instrument penalties are active, empty `constraints` in `constrained_opp`, or infeasible constraint sets (the error names the most-violated constraint).
- Square-menu warning: passing a full square menu (`n_s == H`) to `opp` emits a warning because full-horizon OPP regression becomes ill-posed as shock columns grow; select a thin subset of empirically identified shocks.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Sequence-Space Policy Counterfactuals](@ref sequence_space_counterfactuals), [Multi-Model Robust Counterfactuals](@ref model_bank_counterfactuals), [Impulse-Response Minimum-Distance Estimation](@ref impulse_response_matching), [Structural Macroeconomics API](@ref api_structural).
