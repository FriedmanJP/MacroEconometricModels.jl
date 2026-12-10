# [Sequence-Space General Equilibrium](@id sequence_space_jacobian)

Sequence-space perturbation computes exact first-order general-equilibrium aggregate dynamics of heterogeneous-agent economies with arbitrary block DAGs in milliseconds by exploiting the fake-news algorithm [auclert_etal2021](@cite). **MacroEconometricModels.jl** solves multi-block `Economy` DAGs—combining `@agent` populations, `@block` aggregate equations, and external custom blocks—via `solve(econ, SSJ(...))`, `economy_ssj_jacobian`, and `combine_blocks`, building a Ho–Kalman minimal state-space realization (`SSJEconomySolution`) for `irf`, `fevd`, and `simulate` alongside full nonlinear MIT-shock shooting (`transition`).

```@setup ssj_ge
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(2026)

econ_ks = Presets.krusell_smith(; n_a=24, n_e=2, a_max=800.0)
ss_ks = steady_state(econ_ks; unknowns=[:K], targets=[:asset_mkt],
                     bounds=(1.0, 80.0), tol=1e-4, max_iter=35)
```

## Syntax

```julia
# Sequence-space general equilibrium on Economy
sol = solve(econ::Economy, SSJ(; T_horizon=300, n_reduced=30, eps=1e-4); ss=ss)
sol = solve(econ::Economy; method=:ssj, T_horizon=300, n_reduced=30, ss=ss)
ge  = economy_ssj_jacobian(econ::Economy, T_horizon::Int;
                           unknowns=..., targets=..., shocks=...,
                           exogenous=..., ss=nothing, eps=1e-4)

# Post-solution dynamics and nonlinear MIT transitions
ir  = irf(sol::SSJEconomySolution, horizon)
fv  = fevd(sol::SSJEconomySolution, horizon)
sim = simulate(sol::SSJEconomySolution, T_periods; rng=Random.default_rng())
tr  = transition(econ::Economy, shock_path; ss=ss, tol=1e-5, max_iter=15)

# Lower-level SimpleBlock / HetBlock sequence-space assembly
mod = combine_blocks(blocks::AbstractSSJBlock...; name=:ssj_model, ss_tol=1e-6)
```

## Quick Start

Solve the first-order sequence-space general-equilibrium dynamics of the Krusell–Smith incomplete-markets economy and display the reduced state-space summary:

```@example ssj_ge
sol_ssj = solve(econ_ks, SSJ(; T_horizon=12, n_reduced=4); ss=ss_ks)
report(sol_ssj)
```

Compute and display the general-equilibrium impulse responses of aggregate capital, output, consumption, and factor prices to a total factor productivity shock:

```@example ssj_ge
ir_ssj = irf(sol_ssj, 10)
report(ir_ssj)
```

## Model Specification

In sequence space [auclert_etal2021](@cite), aggregate equilibrium over a truncation horizon ``T`` is represented as a directed acyclic graph (DAG) of blocks mapping exogenous aggregate shock sequences ``Z \in \mathbb{R}^{n_Z T}`` and unknown price or aggregate sequences ``U \in \mathbb{R}^{n_U T}`` to market-clearing target sequences ``H(U, Z) = 0 \in \mathbb{R}^{n_U T}``. Differentiating around the stationary equilibrium ``(U_{\text{ss}}, Z_{\text{ss}})`` gives the linear sequence-space system:

```math
H_U \, \mathrm{d}U + H_Z \, \mathrm{d}Z = 0 \implies \mathrm{d}U = G_U \, \mathrm{d}Z, \qquad G_U = -H_U^{-1} H_Z
```

where:
- ``\mathrm{d}U \in \mathbb{R}^{n_U T}`` and ``\mathrm{d}Z \in \mathbb{R}^{n_Z T}`` stack horizon-``T`` paths of aggregate unknowns and exogenous shocks,
- ``H_U = \partial H / \partial U`` and ``H_Z = \partial H / \partial Z`` are assembled automatically by forward chain-rule composition of each block's ``T \times T`` Jacobian ``\mathcal{J}^{o,i}`` in Kahn topological order,
- ``G_U = -H_U^{-1} H_Z`` maps any linear shock path (unanticipated, persistent AR(1), or news shock) directly onto general-equilibrium responses of all endogenous outputs.

For smooth heterogeneous-agent blocks (`HasFakeNewsSSJ`), computing the ``T \times T`` Jacobian ``\mathcal{J}^{o,i}`` via naive forward shooting requires ``O(T^2)`` household solves. The fake-news algorithm reduces this to a single backward sweep of length ``T`` [auclert_etal2021](@cite):

```math
\mathcal{F}_{t,s} = \mathcal{Y}_0^{\top} (\Lambda_{\text{ss}})^t \mathcal{D}_s, \qquad \mathcal{J}_{t,s} = \mathcal{J}_{t-1,s-1} + \mathcal{F}_{t,s} \quad (t, s \ge 1), \qquad \mathcal{J}_{0,s} = \mathcal{Y}_s^{\top} \mu_{\text{ss}}
```

where:
- ``\mathcal{Y}_s`` and ``\mathcal{D}_s`` are the date-0 policy and transition-matrix responses to a unit price perturbation anticipated ``s`` periods ahead,
- ``\Lambda_{\text{ss}}`` and ``\mu_{\text{ss}}`` are the stationary Young transition matrix and wealth distribution,
- ``\mathcal{F}_{t,s}`` is the fake-news matrix capturing the date-``t`` distributional effect of a surprise reversion at date ``s``.

## Empirical Usage

### One-Asset HANK Monetary Dynamics

Solve a one-asset Heterogeneous-Agent New Keynesian (`Presets.one_asset_hank`) economy with sticky nominal prices and monetary policy shocks via `SSJ` [kaplan_moll_violante2018, auclert_etal2021](@cite):

```@example ssj_ge
econ_hank = Presets.one_asset_hank(; n_a=24, n_e=2)
ss_hank = steady_state(econ_hank; tol=1e-4, max_iter=35)
sol_hank = solve(econ_hank, SSJ(; T_horizon=12, n_reduced=4); ss=ss_hank)
report(sol_hank)
```

### Nonlinear MIT Transitions

When shocks are large or nonlinear price-distribution feedback matters beyond first-order certainty equivalence, `transition` solves the exact nonlinear deterministic equilibrium path ``H(U, Z) = 0`` directly across the block DAG via quasi-Newton shooting initialized at the stationary equilibrium:

```@example ssj_ge
z_mit = [1.0 + 0.01 * 0.85^(t - 1) for t in 1:8]
tr_ks = transition(econ_ks, z_mit; ss=ss_ks, tol=1e-4, max_iter=12)
report(tr_ks)
```

### Multi-Population Economy Closure

Because `Economy` validates and composes arbitrary mixtures of heterogeneous populations (`HasFakeNewsSSJ`, `HasMitSSJ`) and aggregate `@block`s (`HasFlatResiduals`), researchers can close multi-population models—for example, combining heterogeneous households, lumpy-investment plants (`Presets.khan_thomas(; block_only=true)`), and financial intermediaries (`Presets.bewley_banks(; block_only=true)`)—by declaring vector `:ge_unknowns`, `:ge_targets`, and `:ge_shocks` and invoking the identical `steady_state` and `solve(mixed_econ, SSJ(...))` pipeline. Furthermore, `with_information` wraps any block to apply information frictions (`StickyInformation`, `CognitiveDiscounting`, `Shannon`) to ``\mathcal{J}^{o,i}`` **before** general-equilibrium inversion [auclert_rognlie_straub2020](@cite).

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `T_horizon` | `Int` | `300` | Sequence-space truncation horizon ``T`` in `SSJ` |
| `n_reduced` | `Int` | `30` | Retained state dimension in the Ho–Kalman minimal state-space realization |
| `eps` | `Real` | `1e-4` | Central-difference step size for block Jacobian differentiation |
| `unknowns` | `AbstractVector{Symbol}` | `Symbol[]` | Explicit general-equilibrium unknown port symbols (defaults to `:ge_unknowns` metadata) |
| `targets` | `AbstractVector{Symbol}` | `Symbol[]` | Explicit market-clearing target symbols (defaults to `:ge_targets` metadata) |
| `shocks` | `AbstractVector{Symbol}` | `Symbol[]` | Explicit exogenous shock symbols (defaults to `:ge_shocks` metadata) |
| `ss` | `Union{Nothing,MultiBlockSteadyState}` | `nothing` | Precomputed stationary equilibrium reused by `solve` and `transition` |
| `ss_tol` | `Real` | `1e-6` | Steady-state market-clearing tolerance in `combine_blocks` |
| `tol` | `Real` | `1e-5` | Residual convergence tolerance in nonlinear `transition` |
| `max_iter` | `Int` | `15` | Maximum quasi-Newton iterations in nonlinear `transition` |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `SSJEconomySolution{T,E}` | `economy`, `steady_state`, `unknowns`, `targets`, `shocks`, `T_horizon`, `H_U`, `H_Z`, `G_U`, `total_J`, `G1`, `impact`, `C_obs`, `D_obs`, `obs_names`, `shock_names`, `eigenvalues`, `eu`, `explained_variance`, `irf_paths` | `report`, `irf`, `fevd`, `simulate`, `nvars`, `nshocks`, `is_determined`, `is_stable` |
| `SSJGEJacobian{T}` / `SSJImpulseResponse{T}` | `H_U`, `H_Z`, `G_U`, `total_J` (`SSJGEJacobian`); horizon-``T`` IRF dictionary (`SSJImpulseResponse`) | `report` |
| `SSJModel{T}` | Topologically sorted `AbstractSSJBlock` DAG constructed by `combine_blocks` | `report` |
| `EconomyTransition{T,E}` | `economy`, `steady_state`, `paths`, `shocks`, `T_periods`, `max_residual`, `converged`, `native` | `report`, `tr.paths[:K]` |

## Methodology

### Topological Chain-Rule Accumulation

Given a validated block DAG, `economy_ssj_jacobian` computes each block's ``T \times T`` partial Jacobians ``\mathcal{J}_b^{o,i}`` (via the ``O(T)`` fake-news algorithm for `HasFakeNewsSSJ` blocks, exact `ForwardDiff` banded matrices for `EquationBlock`s, or central-difference MIT perturbations for `HasMitSSJ` blocks) and propagates total derivatives in topological order. Solving ``H_U G_U = -H_Z`` yields the exact impulse-response tensor for every aggregate output.

### Ho–Kalman State-Space Realization

To integrate seamlessly with `irf`, `fevd`, `simulate`, and Kalman likelihood estimation, `SSJ` constructs a block-Hankel matrix from the impulse tensor and extracts a minimal ``n_{\text{reduced}}``-dimensional linear state space ``(G_1, B, C_{\text{obs}}, D_{\text{obs}})`` via Ho–Kalman SVD factorization, reporting the captured Hankel singular-value energy in `explained_variance`.

### Error Diagnostics

- **`SpecificationError`**: raised when calling `solve(econ, SSJ())` on a block lacking `HasFakeNewsSSJ`, `HasMitSSJ`, and `HasFlatResiduals` (such as discrete-choice `Presets.dcegm_retirement`), when the block DAG contains a cycle or duplicate output producer, or when `:ge_unknowns` / `:ge_targets` / `:ge_shocks` metadata are missing.
- **`SingularSystemError`**: raised if the market-clearing Jacobian ``H_U`` is singular (for example, an indeterminate fiscal or monetary closure).
- **`ArgumentError`**: raised for non-positive `T_horizon`, `n_reduced`, or `horizon`, or mismatched element types across `combine_blocks`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Idiosyncratic Agent Problems](@ref idiosyncratic_agent_blocks), [Parametric Distribution Dynamics](@ref parametric_density_dynamics), [Continuous-Time HJB-KFE Economies](@ref continuous_time_ha), [Sequence-Space Policy Counterfactuals](@ref sequence_space_counterfactuals), [Custom Model Extensions](@ref extending_blocks), [Structural Macroeconomics API](@ref api_structural).
