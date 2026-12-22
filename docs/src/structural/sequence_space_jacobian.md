# [Sequence-Space General Equilibrium](@id sequence_space_jacobian)

Sequence-space perturbation computes exact first-order general-equilibrium aggregate dynamics of heterogeneous-agent economies with arbitrary block DAGs in milliseconds by exploiting the fake-news algorithm [auclert_etal2021](@cite). **MacroEconometricModels.jl** solves multi-block `@agent` and `@block` `Economy` DAGs via `solve(econ, SSJ(...))`, `economy_ssj_jacobian`, and `combine_blocks`, building a Ho–Kalman minimal state-space realization (`SSJEconomySolution`) for `irf`, `fevd`, and `simulate` alongside full nonlinear MIT-shock shooting (`transition`).

```@setup ssj_ge
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(2026)
```

## Syntax

```julia
# Sequence-space general equilibrium on Economy
sol = solve(econ::Economy, SSJ(; T_horizon=300, n_reduced=30, eps=1e-4); ss=ss)
sol = solve(econ::Economy; method=:ssj, T_horizon=300, n_reduced=30, ss=ss)
ge  = economy_ssj_jacobian(econ::Economy, T_horizon::Int;
                           unknowns=..., targets=..., shocks=...,
                           exogenous=..., eps=1e-5)

# Post-solution dynamics and nonlinear MIT transitions
ir  = irf(sol::SSJEconomySolution, horizon)
fv  = fevd(sol::SSJEconomySolution, horizon)
sim = simulate(sol::SSJEconomySolution, T_periods; rng=Random.default_rng())
tr  = transition(econ::Economy, shock_paths::AbstractDict; ss=ss, tol=1e-5, max_iter=15)

# Lower-level SimpleBlock / HetBlock sequence-space assembly
mod = combine_blocks(blocks::AbstractSSJBlock...; name=:ssj_model, ss_tol=1e-6)
```

## Quick Start

Declare a calibrated incomplete-markets production economy [aiyagari1994, krusell_smith1998](@cite) in `@agent` and `@block`, solve its stationary equilibrium, and compute the first-order sequence-space solution:

```@example ssj_ge
hh_ks = @agent SSJKSHousehold begin
    @time discrete infinite
    @inputs r, w
    @outputs A, C
    @parameters begin
        beta  = 0.98
        sigma = 1.0
    end
    @states begin
        @state a ∈ [0.0, 600.0] grid=GeometricGrid(60)
    end
    @shocks begin
        e ~ Rouwenhorst(0.90, 0.20, 5; sigma_is=:unconditional)
    end
    @controls c
    @objective discount=beta flow=log(c)
    @transition begin
        a' = (1.0 + r) * a + w * e - c
    end
    @aggregate begin
        A := ∫(a)
        C := ∫(c)
    end
end

firms_ks = @block SSJKSFirms begin
    @inputs K, Z
    @outputs r, w, Y
    @parameters begin
        alpha = 0.36
        delta = 0.025
    end
    @equations begin
        :r => r[t] = alpha * Z[t] * K[t - 1]^(alpha - 1.0) - delta
        :w => w[t] = (1.0 - alpha) * Z[t] * K[t - 1]^alpha
        :Y => Y[t] = Z[t] * K[t - 1]^alpha
    end
end

mkt_ks = @block SSJKSAssetMkt begin
    @inputs A, K
    @outputs asset_mkt
    @equations begin
        :asset_mkt => asset_mkt[t] = A[t] - K[t]
    end
end

econ_ks = Economy(firms_ks, hh_ks, mkt_ks;
    name=:ks_ssj,
    metadata=Pair{Symbol,Any}[
        :ge_unknowns  => [:K],
        :ge_targets   => [:asset_mkt],
        :ge_shocks    => [:Z],
        :ge_exogenous => Dict(:Z => 1.0),
        :ge_bounds    => (5.0, 80.0),
        :shock_rho    => 0.95,
        :shock_sigma  => 0.007,
    ])
ss_ks = steady_state(econ_ks; tol=1e-9, max_iter=80)
sol_ssj = solve(econ_ks, SSJ(; T_horizon=40, n_reduced=8); ss=ss_ks)
report(sol_ssj)
```

Compute and display the general-equilibrium impulse responses of aggregate capital, output, consumption, and factor prices to a total factor productivity shock:

```@example ssj_ge
ir_ssj = irf(sol_ssj, 12)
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

### Sticky-Wage Monetary-Fiscal HANK

Build a transparent one-asset Heterogeneous-Agent New Keynesian (HANK) economy following [auclert_etal2021](@citet) with nominal wage rigidity, an active Taylor monetary policy rule, a Fisher real-rate relation, a balanced-budget government issuing real liquid bonds ``\bar{B} = 2.5`` financed by lump-sum taxes ``\tau_t = G_t + r_t \bar{B}``, and three aggregate shocks (nominal monetary policy ``\varepsilon^m_t``, government spending ``G_t``, and productivity ``Z_t``). First declare the household `@agent` block and pin down the exact steady-state real interest rate ``r^*`` clearing the liquid bond market at ``Y = 1``, ``G = 0.20``:

```@example ssj_ge
hh_hank = @agent ABRSHousehold begin
    @time discrete infinite
    @inputs r, w
    @outputs A, C
    @parameters begin
        beta  = 0.98
        sigma = 1.0
    end
    @states begin
        @state a ∈ [0.0, 120.0] grid=GeometricGrid(60)
    end
    @shocks begin
        e ~ Rouwenhorst(0.90, 0.20, 5; sigma_is=:unconditional)
    end
    @controls c
    @objective discount=beta flow=log(c)
    @transition begin
        a' = (1.0 + r) * a + w * e - c
    end
    @aggregate begin
        A := ∫(a)
        C := ∫(c)
    end
end

tax_init = @block NetIncomeInit begin
    @inputs r, G
    @outputs w
    @parameters begin
        B_bar = 2.5
    end
    @equations begin
        :w => w[t] = 1.0 - G[t] - r[t] * B_bar
    end
end

mkt_init = @block BondMarketInit begin
    @inputs A
    @outputs bond_res
    @parameters begin
        B_bar = 2.5
    end
    @equations begin
        :bond_res => bond_res[t] = A[t] - B_bar
    end
end

econ_init = Economy(tax_init, hh_hank, mkt_init;
    name=:hank_bond_init,
    metadata=Pair{Symbol,Any}[
        :ge_unknowns  => [:r],
        :ge_targets   => [:bond_res],
        :ge_shocks    => [:G],
        :ge_exogenous => Dict(:G => 0.20),
        :ge_bounds    => (-0.02, 0.0195),
    ])
ss_init = steady_state(econ_init; tol=1e-9, max_iter=80)
r_star = ss_init[:r]
chi_star = 1.0 / (1.2 * ss_init[:C])
report(ss_init)
```

Now close the sticky-wage New Keynesian policy, fiscal, and Phillips-curve blocks around `(r_star, chi_star)` and solve the full two-unknown (`Y`, `pi`), three-shock (`eps_m`, `G`, `Z`) sequence-space general equilibrium:

```@example ssj_ge
hank_policy = @block HankPolicy begin
    @inputs Y, pi, G, eps_m, Z
    @outputs i_nom, r, N, tau, w
    @parameters begin
        r_ss   = r_star
        B_bar  = 2.5
        phi_pi = 1.5
        phi_y  = 0.125
        Y_ss   = 1.0
    end
    @equations begin
        :i_nom => i_nom[t] = r_ss + phi_pi * pi[t] + phi_y * (Y[t] - Y_ss) + eps_m[t]
        :r     => r[t] = i_nom[t] - pi[t + 1]
        :N     => N[t] = Y[t] / Z[t]
        :tau   => tau[t] = G[t] + r[t] * B_bar
        :w     => w[t] = Y[t] - tau[t]
    end
end

hank_clear = @block HankClearing begin
    @inputs A, C, N, Z, pi
    @outputs bond_mkt, nkpc_res
    @parameters begin
        B_bar   = 2.5
        beta_f  = 0.98
        kappa_w = 0.08
        varphi  = 2.0
        mu_w    = 1.2
        chi_n   = chi_star
    end
    @equations begin
        :bond_mkt => bond_mkt[t] = A[t] - B_bar
        :nkpc_res => nkpc_res[t] = pi[t] - beta_f * pi[t + 1] - kappa_w * (chi_n * N[t]^varphi - Z[t] / (mu_w * C[t]))
    end
end

econ_hank = Economy(hank_policy, hh_hank, hank_clear;
    name=:abrs_hank,
    metadata=Pair{Symbol,Any}[
        :ge_unknowns  => [:Y, :pi],
        :ge_targets   => [:bond_mkt, :nkpc_res],
        :ge_shocks    => [:eps_m, :G, :Z],
        :ge_exogenous => Dict(:eps_m => 0.0, :G => 0.20, :Z => 1.0),
        :ge_guess     => [1.0, 0.0],
        :shock_rho    => 0.75,
        :shock_sigma  => 0.0025,
    ])
ss_hank = steady_state(econ_hank; tol=1e-8, max_iter=60)
sol_hank = solve(econ_hank, SSJ(; T_horizon=60, n_reduced=12); ss=ss_hank)
report(sol_hank)
```

Compute the impulse responses across all nine endogenous observables (`Y`, `pi`, `i_nom`, `r`, `N`, `tau`, `w`, `A`, `C`) and inspect the monetary-policy tightening (`eps_m`), fiscal-spending (`G`), and productivity (`Z`) transmission channels:

```@example ssj_ge
ir_hank = irf(sol_hank, 16)
report(ir_hank)
```

Under a positive 25-basis-point nominal monetary shock ``\varepsilon^m_0 = 0.0025``, the active Taylor principle raises the real interest rate ``r_t``, inducing saving and depressing aggregate demand ``C_t``, output ``Y_t``, hours ``N_t``, and wage inflation ``\pi_t``. Under a balanced-budget spending hike ``G_t``, higher lump-sum taxes ``\tau_t`` reduce disposable income ``w_t = Y_t - \tau_t`` and crowd out consumption most strongly among borrowing-constrained high-MPC households, dampening the fiscal multiplier relative to deficit finance [auclert_etal2021](@cite).

### Nonlinear MIT Transitions

When shocks are large or nonlinear price-distribution feedback matters beyond first-order certainty equivalence, `transition` solves the exact nonlinear deterministic equilibrium path ``H(U, Z) = 0`` directly across the block DAG via quasi-Newton shooting initialized at the stationary equilibrium:

```@example ssj_ge
z_mit = [1.0 + 0.01 * 0.85^(t - 1) for t in 1:8]
tr_ks = transition(econ_ks, Dict(:Z => z_mit); ss=ss_ks, tol=1e-4, max_iter=12)
report(tr_ks)
```

### Multi-Population Economy Closure

Because `Economy` validates and composes arbitrary mixtures of heterogeneous populations (`HasFakeNewsSSJ`, `HasMitSSJ`) and aggregate `@block`s (`HasFlatResiduals`), researchers can close multi-population models—combining distinct `@agent` household, firm, and financial intermediary blocks—by declaring vector `:ge_unknowns`, `:ge_targets`, and `:ge_shocks` and invoking the identical `steady_state` and `solve(mixed_econ, SSJ(...))` pipeline. Furthermore, `with_information` wraps any block to apply information frictions (`StickyInformation`, `CognitiveDiscounting`, `Shannon`) to ``\mathcal{J}^{o,i}`` **before** general-equilibrium inversion [auclert_rognlie_straub2020](@cite).

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `T_horizon` | `Int` | `300` | Sequence-space truncation horizon ``T`` in `SSJ` |
| `n_reduced` | `Int` | `30` | Retained state dimension in the Ho–Kalman minimal state-space realization |
| `eps` | `Real` | `1e-4` (`SSJ`), `1e-5` (`economy_ssj_jacobian`) | Central-difference step size for block Jacobian differentiation |
| `unknowns` | `AbstractVector{Symbol}` | `Symbol[]` | Explicit general-equilibrium unknown port symbols (defaults to `:ge_unknowns` metadata) |
| `targets` | `AbstractVector{Symbol}` | `Symbol[]` | Explicit market-clearing target symbols (defaults to `:ge_targets` metadata) |
| `shocks` | `AbstractVector{Symbol}` | `Symbol[]` | Explicit exogenous shock symbols (defaults to `:ge_shocks` metadata) |
| `endogenous_gain` | `Bool` | `true` | Iterate the endogenous-gain fixed point when a block carries `Shannon` |
| `ri_tol` / `ri_max_iter` | `Real` / `Int` | `1e-6` / `25` | Tolerance and iteration cap for the endogenous-gain outer loop |
| `ss` | `Union{Nothing,MultiBlockSteadyState}` | `nothing` | Precomputed stationary equilibrium reused by `solve` and `transition` |
| `ss_tol` | `Real` | `1e-6` | Steady-state market-clearing tolerance in `combine_blocks` |
| `tol` | `Real` | `1e-5` | Residual convergence tolerance in nonlinear `transition` |
| `max_iter` | `Int` | `15` | Maximum quasi-Newton iterations in nonlinear `transition` |
| `damping` | `Real` | `0.7` | Damping factor for quasi-Newton updates in `transition` |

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

- **`SpecificationError`**: raised when calling `solve(econ, SSJ())` on a block lacking `HasFakeNewsSSJ`, `HasMitSSJ`, and `HasFlatResiduals`, when the block DAG contains a cycle or duplicate output producer, or when `:ge_unknowns` / `:ge_targets` / `:ge_shocks` metadata are missing.
- **`SingularSystemError`**: raised if the market-clearing Jacobian ``H_U`` is singular (for example, an indeterminate fiscal or monetary closure).
- **`ArgumentError`**: raised for non-positive `T_horizon`, `n_reduced`, or `horizon`, or mismatched element types across `combine_blocks`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Idiosyncratic Agent Problems](@ref idiosyncratic_agent_blocks), [Parametric Distribution Dynamics](@ref parametric_density_dynamics), [Continuous-Time HJB-KFE Economies](@ref continuous_time_ha), [Sequence-Space Policy Counterfactuals](@ref sequence_space_counterfactuals), [Custom Model Extensions](@ref extending_blocks), [Structural Macroeconomics API](@ref api_structural).
