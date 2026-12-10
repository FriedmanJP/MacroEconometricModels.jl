# [Idiosyncratic Agent Problems](@id idiosyncratic_agent_blocks)

Heterogeneous-agent macroeconomies model populations of households, firms, or financial intermediaries facing uninsurable idiosyncratic income or productivity risk alongside borrowing or adjustment constraints, generating an endogenous cross-sectional wealth distribution [aiyagari1994, huggett1993, krusell_smith1998](@cite). **MacroEconometricModels.jl** unifies discrete-time incomplete-markets population problems inside the declarative `@agent` macro and seven calibrated `Presets` archetypes, pairing fast endogenous-grid-method (EGM) stationary solvers with Young non-stochastic histogram iteration, exact grid-adequacy truncation checks (`ha_grid_diagnostics`), and synthetic micro-panel simulation (`simulate_panel`).

```@setup ha_blocks
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(2026)
```

## Syntax

```julia
# Declarative heterogeneous population block
blk = @agent Name begin
    @time discrete infinite
    @inputs  r, w
    @outputs A, C
    @parameters begin
        beta  = 0.96
        sigma = 2.0
    end
    @states begin
        @state a ∈ [0.0, 20.0] grid=DoubleExpGrid(40)
    end
    @shocks begin
        e ~ Rouwenhorst(0.85, 0.3, 5)
    end
    @controls c
    @objective discount=beta flow=(c^(1.0 - sigma) / (1.0 - sigma))
    @transition begin
        a' = (1.0 + r) * a + w * e - c
    end
    @constraints begin
        a >= 0.0
    end
    @aggregate begin
        A := ∫(a)
        C := ∫(c)
    end
end

# Canonical Presets archetypes (pass block_only=true for multi-population DAGs)
econ = Presets.krusell_smith(; n_a=200, n_e=7, distribution=:young)
econ = Presets.huggett(; credit_limit=-2.0, a_max=4.0, n_a=300)
econ = Presets.one_asset_hank(; a_min=-2.0, n_a=200, n_e=7)
econ = Presets.two_asset_hank(; n_liquid=50, n_illiquid=50, n_e=7, B_supply=2.0)
econ = Presets.khan_thomas(; n_k=16, n_eps=3)
econ = Presets.bewley_banks(; n_n=25, n_xi=3)
econ = Presets.dcegm_retirement(; n_a=100, n_periods=20, taste_scale=0.0)

# Stationary equilibrium, grid diagnostics, and micro-panel simulation
ss    = steady_state(econ; tol=1e-6, max_iter=60)
gd    = ha_grid_diagnostics(ss.block_states[:household];
                            ceiling_mass_tol=1e-6, residual_tol=1e-6)
panel = simulate_panel(ss.block_states[:household];
                       N_agents=1000, n_periods=100, rng=rng)
```

## Quick Start

Solve a calibrated Krusell–Smith incomplete-markets production economy and report its stationary general equilibrium:

```@example ha_blocks
econ_ks = Presets.krusell_smith(; n_a=30, n_e=3, a_max=800.0)
ss_ks = steady_state(econ_ks; tol=1e-4, max_iter=40)
report(ss_ks.block_states[:household])
```

Audit the stationary wealth grid for upper-ceiling truncation mass and clamping residuals using `ha_grid_diagnostics`:

```@example ha_blocks
gd_ks = ha_grid_diagnostics(ss_ks.block_states[:household])
report(gd_ks)
```

## Model Specification

Each discrete-time infinite-horizon heterogeneous agent chooses consumption ``c`` and next-period assets ``a' \ge \underline{a}`` given current wealth ``a \in [\underline{a}, \bar{a}]``, Markov idiosyncratic productivity ``e`` with transition kernel ``\Pi``, and aggregate prices ``p_t`` [aiyagari1994, huggett1993](@cite):

```math
V_t(a, e) = \max_{c,\, a' \ge \underline{a}} \; u(c, e) + \beta \, \mathbb{E}\!\left[V_{t+1}(a', e') \mid e\right], \qquad a' = g(a, e, c; p_t), \qquad X_t = \int x_t(a, e)\, \mathrm{d}\mu_t(a, e)
```

where:
- ``V_t(a, e)`` is the household, firm, or intermediary value function at date ``t``,
- ``\beta \in (0, 1)`` is the discount factor and ``u(\cdot)`` is the flow payoff declared in `@objective`,
- ``g(\cdot)`` is the state transition law declared in `@transition` subject to `@constraints`,
- ``\mu_t`` is the cross-sectional distribution propagated on the discrete state grid via the Young non-stochastic linear-interpolation transition matrix ``\mu_{t+1} = \Lambda_t \mu_t``,
- ``X_t`` is any aggregate output declared via `@aggregate Out := ∫(expr)` and wired into downstream `@block` equations.

Clamping savings ``a'`` to ``[\underline{a}, \bar{a}]`` inside the Young histogram transition preserves total probability mass exactly while destroying or creating assets whenever policy rules hit the boundary. For any stationary distribution ``\mu``, `ha_grid_diagnostics` verifies the exact asset-conservation identity:

```math
\int a'\,\mathrm{d}\mu - \int a\,\mathrm{d}\mu = \int \max(a' - \bar{a}, 0)\,\mathrm{d}\mu - \int \max(\underline{a} - a', 0)\,\mathrm{d}\mu
```

where:
- ``\int a\,\mathrm{d}\mu`` (`assets_held`) is the clamped stock evaluated on the grid,
- ``\int a'\,\mathrm{d}\mu`` (`assets_desired`) is the policy-implied desired aggregate saving,
- any nonzero `clearing_residual` signals grid truncation requiring a wider `a_max` or steeper curved spacing (`DoubleExpGrid`, `GeometricGrid`).

## Empirical Usage

### Declarative Agent Composition

Author a custom incomplete-markets household block directly in `@agent` with curved `DoubleExpGrid` asset spacing and a `Rouwenhorst` income chain [rouwenhorst1995](@cite), wire it with Cobb–Douglas firm and asset-clearing `@block`s inside `Economy`, and solve for the stationary equilibrium:

```@example ha_blocks
hh_1d = @agent Household1D begin
    @time discrete infinite
    @inputs r, w
    @outputs A, C
    @parameters begin
        beta = 0.96
        sigma = 2.0
    end
    @states begin
        @state a ∈ [0.0, 25.0] grid=DoubleExpGrid(25)
    end
    @shocks begin
        e ~ Rouwenhorst(0.85, 0.3, 3)
    end
    @controls c
    @objective discount=beta flow=(c^(1.0 - sigma) / (1.0 - sigma))
    @transition begin
        a' = (1.0 + r) * a + w * e - c
    end
    @constraints begin
        a >= 0.0
    end
    @aggregate begin
        A := ∫(a)
        C := ∫(c)
    end
end

firms_1d = @block Firms1D begin
    @inputs K, Z
    @outputs r, w, Y
    @parameters begin
        alpha = 0.36
        delta = 0.06
    end
    @equations begin
        :r => r[t] = alpha * Z[t] * K[t - 1]^(alpha - 1.0) - delta
        :w => w[t] = (1.0 - alpha) * Z[t] * K[t - 1]^alpha
        :Y => Y[t] = Z[t] * K[t - 1]^alpha
    end
end

mkt_1d = @block AssetMkt1D begin
    @inputs A, K
    @outputs asset_mkt
    @equations begin
        :asset_mkt => asset_mkt[t] = A[t] - K[t]
    end
end

econ_1d = Economy(firms_1d, hh_1d, mkt_1d;
    name=:agent_aiyagari,
    metadata=Pair{Symbol,Any}[
        :ge_unknowns  => [:K],
        :ge_targets   => [:asset_mkt],
        :ge_shocks    => [:Z],
        :ge_exogenous => Dict(:Z => 1.0),
        :ge_bounds    => (0.5, 12.0),
        :shock_rho    => 0.85,
        :shock_sigma  => 0.01,
    ])
ss_1d = steady_state(econ_1d; tol=1e-3, max_iter=25)
report(ss_1d)
```

### Pure-Exchange Bond Equilibrium

Beyond the standard production economy, `Presets` provides ready-to-solve pure-exchange [huggett1993](@cite), one- and two-asset HANK [kaplan_moll_violante2018](@cite), lumpy-investment firms (`Presets.khan_thomas`), leverage-constrained financial intermediaries (`Presets.bewley_banks`), and discrete-continuous retirement households (`Presets.dcegm_retirement` [iskhakov_etal2017](@cite)). Solve the pure-exchange risk-free bond economy directly:

```@example ha_blocks
econ_hug = Presets.huggett(; n_a=35, a_max=6.0)
ss_hug = steady_state(econ_hug; tol=1e-4, max_iter=40)
report(ss_hug)
```

### Financial Intermediary Equilibrium

Solve the Bewley financial intermediary economy with leverage constraints and credit-market clearing:

```@example ha_blocks
econ_bk = Presets.bewley_banks(; n_n=14, n_xi=2)
ss_bk = steady_state(econ_bk; tol=5e-3, max_iter=20)
report(ss_bk.block_states[:banks])
```

Passing `block_only=true` to any preset returns the standalone `AbstractAgentBlock` so households, lumpy plants, and leveraged intermediaries can be composed simultaneously inside one multi-population `Economy` DAG.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `n_a` | `Int` | `200` (`krusell_smith`/`one_asset_hank`), `300` (`huggett`) | Asset grid node count |
| `n_e` | `Int` | `7` | Discrete idiosyncratic productivity states |
| `sd_log_e` | `Real` | `0.5` | Unconditional log-productivity standard deviation |
| `credit_limit` | `Real` | `-2.0` (`huggett`) | Exogenous borrowing limit ``\underline{a}`` |
| `n_liquid` / `n_illiquid` | `Int` | `50` / `50` | Liquid and illiquid asset nodes in `Presets.two_asset_hank` |
| `n_k` / `n_eps` | `Int` | `16` / `3` | Plant capital and productivity nodes in `Presets.khan_thomas` |
| `n_n` / `n_xi` | `Int` | `25` / `3` | Intermediary net-worth and shock nodes in `Presets.bewley_banks` |
| `taste_scale` | `Real` | `0.0` | Extreme-value taste-shock smoothing scale in `Presets.dcegm_retirement` |
| `normalize_mean` | `Bool` | `true` | Normalize `Rouwenhorst` / `Tauchen` income levels to unit mean [rouwenhorst1995, tauchen1986](@cite) |
| `block_only` | `Bool` | `false` | Return standalone `AbstractAgentBlock` instead of a closed `Economy` |
| `ceiling_mass_tol` | `Real` | `1e-6` | Upper-bound probability mass threshold in `ha_grid_diagnostics` |
| `residual_tol` | `Real` | `1e-6` | Relative asset-clearing residual tolerance in `ha_grid_diagnostics` |
| `N_agents` | `Int` | `1000` | Number of simulated agents in `simulate_panel` |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `MultiBlockSteadyState{T,E}` | `aggregates`, `prices`, `block_states`, `params`, `residual_norm`, `converged`, `economy` | `report`, `ss[:K]`, `ss[:r]` |
| `HASteadyState{T}` | `policies`, `distribution`, `value_fn`, `prices`, `aggregates`, `grid`, `income`, `converged`, `euler_error`, `excess_demand`, `parametric`, `euler` | `report`, `plot_result`, `ha_grid_diagnostics`, `simulate_panel` |
| `HAGridDiagnostics{T}` | `a_min`, `a_max`, `ceiling_mass`, `floor_mass`, `n_cells_above`, `truncation_flux_up`, `assets_held`, `assets_desired`, `clearing_residual`, `relative_residual`, `adequate` | `report` |
| `KhanThomasSteadyState{T}` / `IntermediarySteadyState{T}` | Population policy matrices, stationary distribution, aggregates, and clearing residuals | `report` |
| `DCEGMSolution{T}` / `DCEGMEquilibrium{T}` | Age-indexed discrete-continuous value/policy arrays and stationary aggregates | `report` |

## Methodology

### Endogenous Grid Method

For smooth one-asset continuous-choice blocks, stationary policies are solved via the endogenous grid method (EGM): rather than inverting the Euler equation numerically at every exogenous grid point, EGM maps tomorrow's asset grid backward through the closed-form inverse marginal utility ``c_t = (u')^{-1}(\beta (1 + r) \mathbb{E}[u'(c_{t+1})])`` and interpolates back onto the exogenous curved grid (`DoubleExpGrid` or `GeometricGrid`), concentrating grid nodes near the borrowing constraint where the marginal propensity to consume is steepest. For discrete-continuous problems with non-convex kinks (`Presets.dcegm_retirement`), upper-envelope DCEGM [iskhakov_etal2017](@cite) eliminates dominated suboptimal branches at each age.

### Non-Stochastic Histogram Iteration

Given the savings policy ``a'(a, e)``, the stationary distribution ``\mu`` solves ``\Lambda \mu = \mu`` via sparse non-stochastic Young lottery iteration—zero Monte Carlo simulation noise.

### Error Diagnostics

- **`SpecificationError`**: raised for malformed `@agent` directives, undeclared state or parameter symbols, or invoking linear `SSJ` solvers on non-differentiable MIT-only discrete-choice blocks (`Presets.dcegm_retirement`).
- **`ConvergenceError`**: raised when interest-rate bisection fails to bracket a market-clearing rate inside ``r < 1/\beta - 1`` within `max_iter`.
- **`ArgumentError`**: raised for invalid discretization parameters (``|\rho| \ge 1``, ``n < 2``, non-increasing bounds) or non-positive productivity states.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Sequence-Space General Equilibrium](@ref sequence_space_jacobian), [Parametric Distribution Dynamics](@ref parametric_density_dynamics), [Continuous-Time HJB-KFE Economies](@ref continuous_time_ha), [Macro Modeling Language](@ref dsl_overview), [Custom Model Extensions](@ref extending_blocks), [Structural Macroeconomics API](@ref api_structural).
