# [Dynamic Rational Inattention](@id dynamic_attention)

When prior uncertainty starts away from its stationary fixed point—such as after an aggregate volatility spike—or when attention costs and capacity constraints vary over time, optimal information acquisition follows a non-stationary dynamic transition [afrouzi_yang2021](@cite). In sequence-space general-equilibrium models, rational inattention and behavioral expectation frictions also attenuate private-sector anticipation Jacobians prior to market clearing [auclert_rognlie_straub2020, gabaix2020, mankiw_reis2002](@cite). `MacroEconometricModels.jl` solves finite-horizon Afrouzi–Yang dynamic attention transitions directly on `@model` / `Economy` specifications (`solve_ri_transition`, `transition`, `simulate`) alongside ``O(T^2)`` pre-GE sequence-space information decoration (`with_information`, `apply_information`, `apply_behavioral`, `rational_inattention_jacobian`).

## Syntax

```julia
# Finite-horizon Afrouzi-Yang dynamic RI transition directly on Economy
dyn = solve_ri_transition(econ, Sigma_init; ss=nothing, n_periods=100,
                          omega_path=nothing, capacity_path=nothing,
                          tol=1e-10, max_iter=500, damping=0.7)
dyn = transition(econ, Sigma_init; ss=nothing, n_periods=100,
                 omega_path=nothing, capacity_path=nothing,
                 tol=1e-10, max_iter=500, damping=0.7)
sim = simulate(dyn; observables=:actions, rng=rng)

# Pre-GE sequence-space block decoration and Jacobian operators
blk_ri  = with_information(blk, Shannon(capacity=0.5))
econ_ri = with_information(econ, :household => Shannon(capacity=0.5))
J_ri    = apply_information(J, Shannon(capacity=0.5))
J_ri2   = rational_inattention_jacobian(J, 0.5; mode=:capacity, rho_news=0.8, units=:bits)
```

Direct matrix-level `solve_ri_transition(prob::RationalInattentionProblem, Sigma_init; ...)` remains available for programmatic workflows outside `@model`.

## Quick Start

```@setup dyn_ri
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(202603)
```

Declare a two-state, two-action dynamic rational inattention pricing economy with marginal attention cost ``\omega = 0.45`` nats in `@model`, then solve the transition from elevated initial prior uncertainty (`4.0 * sol_ss.Sigma_prior`) directly via `solve_ri_transition`:

```@example dyn_ri
dyn_om = @model AfrouziYangCost begin
    @parameters beta = 0.96 om = 0.45 sig_d = 1.0 sig_s = 0.70
    @variables y, mc, p, w
    @shocks begin
        eps_d ~ Normal(0, sig_d)
        eps_s ~ Normal(0, sig_s)
    end
    @equations begin
        :output => y[t]  = 0.85 * y[t - 1] + 0.10 * mc[t - 1] + eps_d[t]
        :cost   => mc[t] = 0.70 * mc[t - 1] + eps_s[t]
    end
    @optimize begin
        @information Shannon(cost=om, units=:nats)
        @objective discount=beta flow=(-(
            (p[t] - (y[t] + 0.35 * mc[t]))^2 +
            (w[t] - (0.25 * y[t] + 0.90 * mc[t]))^2))
        @choose p, w
    end
end
sol_ss = solve(dyn_om)
dyn_unc = solve_ri_transition(dyn_om, 4.0 * sol_ss.Sigma_prior;
                              n_periods=40, tol=1e-9)
report(dyn_unc)
```

Apply a temporary attention-cost surge (`omega_path`) starting from the stationary prior covariance using the unified `transition` verb:

```@example dyn_ri
omega_surge = [t <= 6 ? 1.20 : 0.45 for t in 1:35]
dyn_cost = transition(dyn_om, sol_ss.Sigma_prior;
                      n_periods=35, omega_path=omega_surge, tol=1e-9)
report(dyn_cost)
```

## Model Specification

In the dynamic rational inattention framework of [afrouzi_yang2021](@citet), an agent enters period ``t = 1`` with an arbitrary symmetric positive-definite prior state error covariance ``\Sigma_{1|0} = \Sigma_{\text{init}}`` and faces a deterministic path of either marginal information costs ``\{\omega_t\}_{t=1}^{T_{\text{path}}}`` or Shannon capacity bounds ``\{\kappa_t\}_{t=1}^{T_{\text{path}}}``. Optimal dynamic filtering satisfies a coupled forward–backward boundary-value system anchored at the terminal regime's steady-state continuation value ``\Xi_{T_{\text{path}}+1} = \Xi_{\text{ss}}``:

```math
\Sigma_{t+1|t} = A \Sigma_{t|t} A' + B B',
\qquad
\Omega_{\text{eff},t} = \Omega_{\text{base}} + \beta A' \Xi_{t+1} A,
```

where:
- ``\Sigma_{t|t-1}`` and ``\Sigma_{t|t}`` are the date-``t`` prior and posterior state error covariance matrices,
- ``\Omega_{\text{base}}`` is the static quadratic tracking benefit (or Miao–Wu–Young LQR benefit when ``B_u \neq 0``),
- ``\Xi_{t+1} \succeq 0`` is the date-``(t+1)`` continuation shadow value of reducing uncertainty, which depends forward-lookingly on future information costs ``\omega_{t+1}, \omega_{t+2}, \dots`` and future signal ranks.

At each period ``t``, whitened water-filling maps ``(\Sigma_{t|t-1}, \Omega_{\text{eff},t})`` into optimal date-``t`` posterior covariance ``\Sigma_{t|t}``, endogenous signal loadings ``Y_t``, Kalman gain ``K_t``, signal noise ``\Sigma_{\psi,t}``, and updated shadow value ``\Xi_t``.

In sequence-space general-equilibrium models, [`rational_inattention_jacobian`](@ref) and [`apply_information`](@ref) implement the cohort-filtered expectation operator of [auclert_rognlie_straub2020](@citet) directly on any ``T \times T`` rational-expectations block Jacobian ``J``:

```math
J_{\text{RI}}[t, s] = \sum_{\tau = 1}^{\min(t, s)} \Delta w(\tau, s) \, J[t - \tau + 1,\, s - \tau + 1],
\qquad
w(\tau, s) =
\begin{cases}
1, & \tau \ge s \\
\bigl(1 - (1 - G)^\tau\bigr)\bigl(G + (1 - G)\rho_{\text{news}}^{s - \tau}\bigr), & 1 \le \tau < s
\end{cases}
```

where:
- ``G \in [0, 1]`` is the steady-state scalar Kalman gain (`mode = :gain`) or ``G = 1 - 2^{-2\kappa}`` (`mode = :capacity`),
- ``\rho_{\text{news}} \in [0, 1]`` governs anticipation predictability across distant horizons ``s - \tau`` (`rho_news = 1.0` nests sticky expectations with non-update probability ``\theta = 1 - G``),
- ``\Delta w(\tau, s) = w(\tau, s) - w(\tau - 1, s)`` with ``w(0, s) = 0`` is the marginal consensus expectation weight updated at cohort date ``\tau``.

## Empirical Usage

### Uncertainty Shock Attention Spike

In `dyn_unc` (Quick Start), starting from an elevated initial uncertainty matrix `4.0 * sol_ss.Sigma_prior` causes information acquisition to jump well above steady state at ``t = 1`` as the agent allocates extra signals to resolve heightened uncertainty. As both state uncertainty and marginal information benefits subside together, information flow decays smoothly back to its stationary bit allocation and active signal rank.

### Time-Varying Capacity Regimes

Passing `capacity_path` on a capacity-constrained `@model` traces an anticipated regime shift—here a temporary attention bottleneck (`0.5` bits for eight periods) followed by a permanent capacity expansion (`1.4` bits)—while automatically anchoring ``\Xi_{\text{ss}}`` at the terminal regime:

```@example dyn_ri
dyn_cap_model = @model AfrouziYangCap begin
    @parameters beta = 0.96 kap = 1.0 sig_d = 1.0 sig_s = 0.70
    @variables y, mc, p, w
    @shocks begin
        eps_d ~ Normal(0, sig_d)
        eps_s ~ Normal(0, sig_s)
    end
    @equations begin
        :output => y[t]  = 0.85 * y[t - 1] + 0.10 * mc[t - 1] + eps_d[t]
        :cost   => mc[t] = 0.70 * mc[t - 1] + eps_s[t]
    end
    @optimize begin
        @information Shannon(capacity=kap, units=:bits)
        @objective discount=beta flow=(-(
            (p[t] - (y[t] + 0.35 * mc[t]))^2 +
            (w[t] - (0.25 * y[t] + 0.90 * mc[t]))^2))
        @choose p, w
    end
end
sol_cap_ss = solve(dyn_cap_model)
cap_regime = [t <= 8 ? 0.5 : 1.4 for t in 1:35]
dyn_cap = solve_ri_transition(dyn_cap_model, sol_cap_ss.Sigma_prior;
                              n_periods=35, capacity_path=cap_regime, tol=1e-9)
report(dyn_cap)
```

During the constrained periods ``t = 1, \dots, 8``, shadow attention cost ``\omega_t`` spikes sharply as posterior uncertainty accumulates; once capacity expands to `1.4` bits at ``t = 9``, shadow cost falls below its initial steady-state level as uncertainty unwinds toward the tighter terminal posterior covariance.

### Forward-Guidance Attention Attenuation

Wrapping a forward-looking structural block with [`with_information`](@ref) (or transforming a policy news menu with [`apply_behavioral`](@ref) / [`apply_information`](@ref)) leaves contemporaneous impact responses intact while attenuating forward news columns ``t < s`` in ``O(T^2)`` time prior to general-equilibrium closure:

```@example dyn_ri
nk_dyn = @model DynRINK begin
    @parameters beta = 0.99 kappa = 0.10 sigma = 1.0 phi_pi = 1.5
    @variables pi, y, i
    @shocks begin
        eps_i ~ Normal(0, 1.0)
        eps_d ~ Normal(0, 1.0)
    end
    @equations begin
        :nkpc => pi[t] = beta * 𝔼[pi[t + 1]] + kappa * y[t]
        :is   => y[t]  = 𝔼[y[t + 1]] - sigma * (i[t] - 𝔼[pi[t + 1]]) + eps_d[t]
        :tr   => i[t]  = phi_pi * pi[t] + eps_i[t]
    end
end
ce_fire = policy_news_matrix(nk_dyn, :eps_i, [:infl => :pi, :ygap => :y], [:rate => :i]; H=12)
ce_ri = apply_behavioral(ce_fire, Shannon(; capacity=0.5, rho_news=0.8))
report(ce_ri)
```

Compared to full-information expectations (`ce_fire`), unanticipated impact responses (`s = 1`) are invariant, while forward-guidance anticipation dampens monotonically with horizon distance—resolving the forward-guidance puzzle while preserving exact deterministic steady-state certainty equivalence [auclert_rognlie_straub2020](@cite).

## Options

### Transition Solver Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `ss` | `Any` | `nothing` | Optional precomputed `EconomySteadyState` when passing an `Economy`. |
| `n_periods` | `Int` | `100` | Finite transition horizon ``T_{\text{path}} \ge 1`` in `solve_ri_transition` and `transition`. |
| `omega_path` | `Union{Nothing,Real,AbstractVector}` | `nothing` | Optional length-`n_periods` trajectory of shadow costs ``\omega_t`` (exclusive with `capacity_path`). |
| `capacity_path` | `Union{Nothing,Real,AbstractVector}` | `nothing` | Optional length-`n_periods` trajectory of capacities ``\kappa_t`` (exclusive with `omega_path`). |
| `tol` | `Real` | `1e-10` | Sup-norm fixed-point convergence tolerance along the transition path. |
| `max_iter` | `Int` | `500` | Maximum forward–backward shooting iterations. |
| `damping` | `Real` | `0.7` | Relaxation weight in ``(0, 1]`` applied to path updates. |

### Sequence-Space Operator Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `mode` | `Symbol` | `:gain` | Parameterization in `rational_inattention_jacobian` (`:gain` for ``G \in [0, 1]`` or `:capacity` for ``\kappa \ge 0``). |
| `rho_news` | `Real` | `0.8` | News-anticipation persistence in ``[0, 1]`` (`1.0` nests sticky expectations). |
| `units` | `Symbol` | `:bits` | Information units when `mode === :capacity` (`:bits` or `:nats`). |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `DynamicRISolution{T}` | `problem`, `Sigma_prior_path`, `Sigma_post_path`, `Xi_path`, `K_gain_path`, `Y_path`, `K_path`, `Sigma_psi_path`, `Y_terminal`, `Sigma_psi_terminal`, `omega_path`, `capacity_bits_path`, `capacity_nats_path`, `signal_rank_path`, `Sigma_init`, `T_path`, `converged`, `iterations`, `residual`, `state_names`, `action_names`, `shock_names` | `report(dyn)`, `simulate(dyn; observables, rng)` |
| `InformationDecoratedBlock` | `block`, `info` | `with_information`, `block_steady_state`, `block_jacobian` |

## Methodology

### Forward-Backward Shooting Algorithm

[`solve_ri_transition`](@ref) first solves the terminal steady-state problem corresponding to the final-period regime (``\omega_{T_{\text{path}}}`` or ``\kappa_{T_{\text{path}}}``) using [`solve_ri_kalman`](@ref) to anchor ``\Xi_{T_{\text{path}}+1} = \Xi_{\text{ss}}`` [afrouzi_yang2021](@cite). Each outer iteration sweeps forward from ``\Sigma_{1|0} = \Sigma_{\text{init}}`` through ``t = 1, \dots, T_{\text{path}}``, applying single-period whitened water-filling [miao_wu_young2022](@cite) to compute ``\Sigma_{t|t}``, ``\Sigma_{t+1|t}``, and optimal signal matrices ``(Y_t, K_t, \Sigma_{\psi,t})``, then sweeps backward from ``t = T_{\text{path}}`` to ``1`` to update the continuation shadow values ``\{\Xi_t\}``. Safeguarded Anderson acceleration with relaxation `damping` converges the coupled path to `tol`.

### Pre-GE Block Decoration

[`with_information`](@ref) wraps any `AbstractBlock` (or target block inside an `Economy`) in an `InformationDecoratedBlock`. Because first-order certainty equivalence leaves deterministic steady states invariant to information frictions, `block_steady_state` delegates transparently to the underlying block, while `block_jacobian` applies [`apply_information`](@ref) to every output–input Jacobian matrix before general-equilibrium market clearing solves ``H_U \mathrm{d}U + H_Z \mathrm{d}Z = 0``.

### Error Diagnostics

- `SpecificationError`: thrown by `solve_ri_transition(::Economy, ...)` when the supplied economy is not a single-channel LQG RI `@model` (for example, a multi-block equilibrium attention economy).
- `ArgumentError`: thrown when `Sigma_init` is not square symmetric positive semidefinite matching state dimension ``n``, when both `omega_path` and `capacity_path` are supplied simultaneously, when path lengths mismatch `n_periods`, or when `damping` lies outside `(0, 1]`; also thrown by `rational_inattention_jacobian` on non-square `J`, invalid `mode`, or out-of-bounds `rho_news`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Linear-Quadratic-Gaussian Attention](@ref lqg_rational_inattention), [General-Equilibrium Attention](@ref equilibrium_attention), [Sequence-Space General Equilibrium](@ref sequence_space_jacobian), [Multi-Model Robust Counterfactuals](@ref model_bank_counterfactuals), [Structural Macroeconomics API](@ref api_structural).
