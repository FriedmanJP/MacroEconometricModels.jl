# [Idiosyncratic Agent Problems](@id idiosyncratic_agent_blocks)

Heterogeneous-agent macroeconomies model populations of households facing uninsurable idiosyncratic income risk alongside borrowing constraints, generating an endogenous cross-sectional wealth distribution [aiyagari1994, huggett1993, krusell_smith1998](@cite). **MacroEconometricModels.jl** expresses discrete-time incomplete-markets population problems transparently through `@agent`, `@block`, and `Economy`, pairing closed-form endogenous-grid-method (EGM) stationary solvers with Young non-stochastic histogram iteration, exact grid-truncation diagnostics (`ha_grid_diagnostics`), approximate aggregation (`Reiter`, `KrusellSmith`), and micro-panel simulation (`simulate_panel`).

```@setup ha_blocks
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(2026)
```

## Syntax

```julia
# Declarative heterogeneous population block
hh = @agent Name begin
    @time discrete infinite
    @inputs  r, w
    @outputs A, C
    @parameters begin
        beta  = 0.96
        sigma = 1.0
    end
    @states begin
        @state a ∈ [0.0, 200.0] grid=GeometricGrid(60)
    end
    @shocks begin
        e ~ Rouwenhorst(0.90, 0.40, 5; sigma_is=:unconditional)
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

# Compose with @block aggregate equations and close inside Economy
econ = Economy(firms, hh, market; name=:aiyagari, metadata=meta)

# Stationary equilibrium, grid diagnostics, panel simulation, and dynamics
ss    = steady_state(econ; tol=1e-6, max_iter=60)
gd    = ha_grid_diagnostics(ss; ceiling_mass_tol=1e-6, residual_tol=1e-6)
panel = simulate_panel(ss; N_agents=1000, n_periods=100, rng=rng)
sol_r = solve(econ, Reiter(; n_reduced=30, distribution=:young); ss=ss)
sol_k = solve(econ, KrusellSmith(; T_sim=11000, T_burn=1000, max_outer=20, seed=1234); ss=ss)
```

Pre-packaged convenience constructors are also available in `Presets` for rapid prototyping of canonical household, lumpy-plant, and leveraged-intermediary blocks returning compatible `AbstractAgentBlock` and `Economy` objects.

## Quick Start

Declare a calibrated incomplete-markets production economy [aiyagari1994, krusell_smith1998](@cite) directly in `@agent` and `@block`, solve for its stationary general equilibrium, and report the household state-space summary:

```@example ha_blocks
hh_ks = @agent KSHousehold begin
    @time discrete infinite
    @inputs r, w
    @outputs A, C
    @parameters begin
        beta  = 0.96
        sigma = 1.0
    end
    @states begin
        @state a ∈ [0.0, 200.0] grid=GeometricGrid(60)
    end
    @shocks begin
        e ~ Rouwenhorst(0.90, 0.40, 5; sigma_is=:unconditional)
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

firms_ks = @block KSFirms begin
    @inputs K, Z
    @outputs r, w, Y
    @parameters begin
        alpha = 0.36
        delta = 0.08
    end
    @equations begin
        :r => r[t] = alpha * Z[t] * K[t - 1]^(alpha - 1.0) - delta
        :w => w[t] = (1.0 - alpha) * Z[t] * K[t - 1]^alpha
        :Y => Y[t] = Z[t] * K[t - 1]^alpha
    end
end

mkt_ks = @block KSAssetMarket begin
    @inputs A, K
    @outputs asset_mkt
    @equations begin
        :asset_mkt => asset_mkt[t] = A[t] - K[t]
    end
end

econ_ks = Economy(firms_ks, hh_ks, mkt_ks;
    name=:krusell_smith_aiyagari,
    metadata=Pair{Symbol,Any}[
        :ge_unknowns  => [:K],
        :ge_targets   => [:asset_mkt],
        :ge_shocks    => [:Z],
        :ge_exogenous => Dict(:Z => 1.0),
        :ge_bounds    => (5.5, 16.0),
        :shock_rho    => 0.95,
        :shock_sigma  => 0.007,
    ])
ss_ks = steady_state(econ_ks; tol=1e-9, max_iter=80)
report(ss_ks.block_states[:KSHousehold])
```

Audit the stationary wealth grid for upper-ceiling truncation mass and clamping residuals using `ha_grid_diagnostics` directly on the `MultiBlockSteadyState`:

```@example ha_blocks
gd_ks = ha_grid_diagnostics(ss_ks)
report(gd_ks)
```

## Model Specification

Each discrete-time infinite-horizon heterogeneous agent chooses consumption ``c`` and next-period assets ``a' \ge \underline{a}`` given current wealth ``a \in [\underline{a}, \bar{a}]``, Markov idiosyncratic productivity ``e`` with transition kernel ``\Pi``, and aggregate prices ``p_t`` [aiyagari1994, huggett1993](@cite):

```math
V_t(a, e) = \max_{c,\, a' \ge \underline{a}} \; u(c, e) + \beta \, \mathbb{E}\!\left[V_{t+1}(a', e') \mid e\right], \qquad a' = g(a, e, c; p_t), \qquad X_t = \int x_t(a, e)\, \mathrm{d}\mu_t(a, e)
```

where:
- ``V_t(a, e)`` is the household value function at date ``t``,
- ``\beta \in (0, 1)`` is the discount factor and ``u(\cdot)`` is the flow payoff declared in `@objective`,
- ``g(\cdot)`` is the asset transition law declared in `@transition` subject to the state lower bound ``\underline{a}`` or explicit `@constraints`,
- ``\mu_t`` is the cross-sectional distribution propagated on the discrete state grid via the Young non-stochastic linear-interpolation transition matrix ``\mu_{t+1} = \Lambda_t \mu_t``,
- ``X_t`` is any aggregate output declared via `@aggregate Out := ∫(expr)` and wired into downstream `@block` equations.

Clamping savings ``a'`` to ``[\underline{a}, \bar{a}]`` inside the Young histogram transition preserves total probability mass exactly while destroying or creating assets whenever policy rules hit the boundary. For any stationary distribution ``\mu``, `ha_grid_diagnostics` checks the exact asset-conservation identity:

```math
\int a'\,\mathrm{d}\mu - \int a\,\mathrm{d}\mu = \int \max(a' - \bar{a}, 0)\,\mathrm{d}\mu - \int \max(\underline{a} - a', 0)\,\mathrm{d}\mu
```

where:
- ``\int a\,\mathrm{d}\mu`` (`assets_held`) is the clamped stock evaluated on the grid,
- ``\int a'\,\mathrm{d}\mu`` (`assets_desired`) is the policy-implied desired aggregate saving,
- any nonzero `clearing_residual` signals grid truncation requiring a wider upper bound ``\bar{a}`` or steeper curved spacing (`DoubleExpGrid`, `GeometricGrid`).

## Empirical Usage

### Pure-Exchange Huggett Bond Market

Declare the calibrated [huggett1993](@citet) two-state endowment economy with borrowing limit ``\underline{a} = -2.0``, curved `DoubleExpGrid` bond spacing, and an explicit two-state `DiscreteMarkov` income process, then clear the zero-net-supply bond market for the equilibrium risk-free rate ``r``:

```@example ha_blocks
hh_hug = @agent HuggettHousehold begin
    @time discrete infinite
    @inputs r, w
    @outputs A, C
    @parameters begin
        beta  = 0.99322
        sigma = 1.5
    end
    @states begin
        @state a ∈ [-2.0, 6.0] grid=DoubleExpGrid(60)
    end
    @shocks begin
        e ~ DiscreteMarkov([1.0, 0.1], [0.925 0.075; 0.5 0.5])
    end
    @controls c
    @objective discount=beta flow=(c^(1.0 - sigma) / (1.0 - sigma))
    @transition begin
        a' = (1.0 + r) * a + w * e - c
    end
    @aggregate begin
        A := ∫(a)
        C := ∫(c)
    end
end

mkt_hug = @block BondMarket begin
    @inputs A
    @outputs bond_mkt
    @equations begin
        :bond_mkt => bond_mkt[t] = A[t]
    end
end

econ_hug = Economy(hh_hug, mkt_hug;
    name=:huggett_exchange,
    metadata=Pair{Symbol,Any}[
        :ge_unknowns  => [:r],
        :ge_targets   => [:bond_mkt],
        :ge_shocks    => [:w],
        :ge_exogenous => Dict(:w => 1.0),
        :shock_rho    => 0.90,
        :shock_sigma  => 0.01,
    ])
ss_hug = steady_state(econ_hug; tol=1e-9, max_iter=80)
report(ss_hug)
```

Because idiosyncratic endowment shocks are uninsurable and agents cannot borrow below ``-2.0``, precautionary saving depresses the equilibrium risk-free rate strictly below the representative-agent rate ``1/\beta - 1 \approx 0.0068`` [huggett1993](@cite).

### Reiter Perturbation and Micro-Panel Simulation

Aggregate-risk perturbation and synthetic micro-panel simulation dispatch directly on the `@agent`-backed `Economy` and `MultiBlockSteadyState`. Solve the Krusell–Smith economy via Reiter's histogram projection [reiter2009](@cite) and summarize a simulated household wealth panel in `CrossSectionData`:

```@example ha_blocks
sol_reit = solve(econ_ks, Reiter(; n_reduced=12, distribution=:young); ss=ss_ks)
report(sol_reit)
```

```@example ha_blocks
panel = simulate_panel(ss_ks; N_agents=400, n_periods=24, rng=rng)
cs_panel = CrossSectionData(panel[:, [1, 12, 24]];
    varnames=["assets_t1", "assets_t12", "assets_t24"],
    desc="Simulated household wealth panel")
report(cs_panel)
```

### Krusell-Smith Law of Motion

For global aggregate-risk dynamics without local linearization around steady state, solve the log-linear perceived law of motion ``\log K_{t+1} = b_0 + b_1 \log K_t + b_2 z_t`` directly against non-stochastic cross-sectional simulation [krusell_smith1998](@cite):

```@example ha_blocks
sol_kss = solve(econ_ks, KrusellSmith(; T_sim=400, T_burn=80, max_outer=30, seed=2026);
                ss=ss_ks, n_K=5)
report(sol_kss)
```

Notice that the equilibrium capital stock is driven closely by lagged aggregate capital and TFP, with near-unit ``R^2`` confirming approximate aggregation in the baseline incomplete-markets production economy [krusell_smith1998](@cite).

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `rho` | `Real` | `0.966` (`Rouwenhorst`), `0.95` (`Tauchen`) | AR(1) persistence of idiosyncratic log productivity |
| `sigma` | `Real` | `0.5` (`Rouwenhorst`), `0.2` (`Tauchen`) | Log-productivity standard deviation |
| `n` | `Int` | `7` | Number of discrete idiosyncratic productivity states |
| `m` | `Real` | `3.0` (`Tauchen`) | Grid width multiplier in standard deviations |
| `sigma_is` | `Symbol` | `:unconditional` | Interpret `sigma` as `:unconditional` or `:innovation` standard deviation |
| `normalize_mean` | `Bool` | `true` | Normalize discretized income levels to unit mean [rouwenhorst1995, tauchen1986](@cite) |
| `tol` | `Real` | `1e-6` (`steady_state`) | Market-clearing residual tolerance |
| `max_iter` | `Int` | `60` (`steady_state`) | Maximum equilibrium root-finding iterations |
| `ceiling_mass_tol` | `Real` | `1e-6` | Upper-bound probability mass threshold in `ha_grid_diagnostics` |
| `residual_tol` | `Real` | `1e-6` | Relative asset-clearing residual tolerance in `ha_grid_diagnostics` |
| `N_agents` | `Int` | `1000` | Number of simulated agents in `simulate_panel` |
| `n_periods` | `Int` | `100` | Number of simulated periods in `simulate_panel` |
| `n_reduced` | `Int` | `30` (`Reiter`) | Retained SVD distribution modes |
| `distribution` | `Symbol` | `:young` (`Reiter`) | Distribution backend (`:young` histogram or `:winberry` density) |
| `T_sim` / `T_burn` | `Int` | `11000` / `1000` (`KrusellSmith`) | Total and discarded burn-in periods in PLM simulation |
| `max_outer` | `Int` | `20` (`KrusellSmith`) | Maximum outer fixed-point iterations on PLM coefficients |
| `seed` | `Int` | `1234` (`KrusellSmith`) | Deterministic PRNG seed for aggregate shock draws |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `MultiBlockSteadyState{T,E}` | `aggregates`, `prices`, `block_states`, `params`, `residual_norm`, `converged`, `economy` | `report`, `ss[:K]`, `ss[:r]`, `ha_grid_diagnostics`, `simulate_panel` |
| `HASteadyState{T}` | `policies`, `distribution`, `value_fn`, `prices`, `aggregates`, `grid`, `income`, `converged`, `euler_error`, `excess_demand`, `parametric`, `euler` | `report`, `plot_result`, `ha_grid_diagnostics`, `simulate_panel` |
| `HAGridDiagnostics{T}` | `a_min`, `a_max`, `ceiling_mass`, `floor_mass`, `n_cells_above`, `truncation_flux_up`, `assets_held`, `assets_desired`, `clearing_residual`, `relative_residual`, `adequate` | `report` |
| `HADSGESolution{T}` | `steady_state`, `linear_solution`, `method`, `reduction_basis`, `n_full_states`, `n_reduced`, `explained_variance`, `jacobians`, `C_obs`, `D_obs`, `obs_names` | `report`, `irf`, `fevd`, `simulate`, `distribution_irf`, `inequality_irf` |
| `KrusellSmithSolution{T}` | `steady_state`, `plm_coefficients`, `r_squared`, `converged`, `iterations`, `manifest` | `report`, `test_den_haan` |

## Methodology

### Endogenous Grid Method

When a discrete infinite-horizon one-asset `@agent` block specifies CRRA or logarithmic flow utility in a single consumption control and an affine asset transition ``a' = (1 + r) a + w e - c``, the compiler lowers the block automatically to the closed-form endogenous grid method (EGM). Rather than inverting the Euler equation numerically at every exogenous grid point, EGM maps tomorrow's asset grid backward through inverse marginal utility ``c_t = (u')^{-1}(\beta (1 + r) \mathbb{E}[u'(c_{t+1})])`` and interpolates onto the curved grid (`DoubleExpGrid` or `GeometricGrid`), concentrating nodes near the borrowing constraint where curvature is steepest. The resulting `HASteadyState` is stored inside `ss.block_states[block_name]` so `ha_grid_diagnostics`, `simulate_panel`, `estimate_winberry`, `Reiter()`, and `KrusellSmith()` operate identically on `@agent` declarations. For discrete-continuous choices with non-convex kinks, upper-envelope DCEGM [iskhakov_etal2017](@cite) eliminates dominated branches.

### Non-Stochastic Histogram Iteration

Given the savings policy ``a'(a, e)``, the stationary distribution ``\mu`` solves ``\Lambda \mu = \mu`` via sparse non-stochastic Young lottery iteration with linear interpolation weights—eliminating Monte Carlo sampling noise in both steady state and sequence-space Jacobians.

### Error Diagnostics

- **`SpecificationError`**: raised for malformed `@agent` directives, undeclared state or parameter symbols, invoking `Reiter()` or `KrusellSmith()` on multi-population or non-CRRA economies, or calling linear `SSJ()` on MIT-only discrete-choice blocks.
- **`ConvergenceError`**: raised when equilibrium root finding fails to clear excess demand within `max_iter`.
- **`ArgumentError`**: raised for invalid discretization parameters (``|\rho| \ge 1``, ``n < 2``, non-increasing bounds), `T_sim <= T_burn`, or unsupported two-asset calls to `ha_grid_diagnostics` and `simulate_panel`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Sequence-Space General Equilibrium](@ref sequence_space_jacobian), [Parametric Distribution Dynamics](@ref parametric_density_dynamics), [Continuous-Time HJB-KFE Economies](@ref continuous_time_ha), [Macro Modeling Language](@ref dsl_overview), [Custom Model Extensions](@ref extending_blocks), [Structural Macroeconomics API](@ref api_structural).
