# [Occasionally Binding Constraints](@id occbin)

Piecewise-linear perturbation solves rational-expectations models subject to occasionally binding inequality constraints—such as the effective lower bound on nominal interest rates, collateral borrowing limits, or irreversible investment—by stitching together first-order linear decision rules across unconstrained and binding regimes [guerrieri_iacoviello2015](@cite). **MacroEconometricModels.jl** lowers declarative `@constraints` complementarity conditions directly into the OccBin backward recursion (`occbin_solve`, `irf`, `occbin_irf`), supporting one or two simultaneous constraints, cycle-damping retrenchment (`curb_retrench`), and automatic horizon extension.

```@setup occbin_pg
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(2026)

nk_zlb = @model OccBinNKZLB begin
    @parameters begin
        β = 0.99
        κ = 0.15
        φ_π = 1.5
        φ_y = 0.125
        ρ_d = 0.75
        i_min = -0.01
    end
    @variables y, π_inf, i_nom, d
    @shocks ε_d ~ Normal(0, 0.01)
    @equations begin
        :is     => y[t] = 𝔼[y[t + 1]] - (i_nom[t] - 𝔼[π_inf[t + 1]]) + d[t]
        :pc     => π_inf[t] = β * 𝔼[π_inf[t + 1]] + κ * y[t]
        :taylor => i_nom[t] = φ_π * π_inf[t] + φ_y * y[t]
        :demand => d[t] = ρ_d * d[t - 1] + ε_d[t]
    end
    @constraints begin
        :zlb => (i_nom[t] >= i_min) ⟂ :taylor
    end
end
```

## Syntax

```julia
# Declarative @constraints complementarity workflow on Economy
ob   = occbin_solve(econ::Economy, shock_path; ss=nothing,
                    n_periods=size(shock_path, 1), max_iter=100, curb_retrench=false)
oirf = irf(ob::OccBinSolution, horizon; shock=1, shock_size=1.0, max_iter=100)

# Explicit OccBinConstraint and alternative-regime overloads
ob   = occbin_solve(econ::Economy, constraint::OccBinConstraint;
                    shock_path=..., n_periods=size(shock_path, 1), max_iter=100)
ob   = occbin_solve(econ::Economy, c1::OccBinConstraint, c2::OccBinConstraint;
                    shock_path=..., n_periods=size(shock_path, 1), max_iter=100,
                    curb_retrench=false)
oirf = occbin_irf(econ::Economy, constraint, shock, horizon;
                  shock_size=1.0, max_iter=100)
```

## Quick Start

Simulate a large contractionary demand shock (`-3.0` standard deviations) in the New Keynesian economy with the effective lower bound `:zlb => (i_nom[t] >= i_min) ⟂ :taylor` and report the piecewise-linear solution:

```@example occbin_pg
sh_zlb = zeros(50, 1)
sh_zlb[1, 1] = -3.0
ob = occbin_solve(nk_zlb, sh_zlb)
report(ob)
```

Compute the corresponding linear versus piecewise-linear impulse response comparison over a 25-quarter horizon:

```@example occbin_pg
oirf = irf(ob, 25; shock=:ε_d, shock_size=-3.0)
report(oirf)
```

## Model Specification

Following [guerrieri_iacoviello2015](@citet), an occasionally binding constraint partitions equilibrium dynamics into a reference (unconstrained) regime ``r = 0``—which must satisfy Blanchard–Kahn determinacy around the steady state ``\bar{y}``—and an alternative (binding) regime ``r = 1`` obtained by replacing the complementary equation (such as the Taylor rule `:taylor`) with the binding inequality at equality (``i_{\text{nom},t} = i_{\min}``). Linearizing each regime around ``\bar{y}`` produces the piecewise-linear rational-expectations system:

```math
A_r \hat{y}_{t-1} + B_r \hat{y}_t + C_r \mathbb{E}_t[\hat{y}_{t+1}] + D_r \varepsilon_t + d_r = 0, \qquad r \in \{0, 1\}
```

where:
- ``\hat{y}_t = y_t - \bar{y}`` is the ``n \times 1`` vector of endogenous variable deviations from the unconstrained steady state,
- ``(A_0, B_0, C_0, D_0)`` with ``d_0 = 0`` are the linearized reference-regime matrices whose unique stable solution satisfies ``\hat{y}_t = P \hat{y}_{t-1} + Q \varepsilon_t``,
- ``(A_1, B_1, C_1, D_1, d_1)`` are the linearized alternative-regime matrices with nonzero steady-state residual offset ``d_1`` reflecting the distance from steady state to the binding boundary,
- for two simultaneous constraints, ``r \in \{(0,0), (1,0), (0,1), (1,1)\}`` indexes all four regime combinations.

Given a conjectured binary regime sequence ``\{r_t\}_{t=1}^{T}`` with last binding period ``T_{\max}``, agents expect the economy to remain in the unconstrained regime for all ``t > T_{\max}``. Backward recursion from ``P_{T_{\max}+1} = P`` and ``D_{T_{\max}+1} = 0`` yields time-varying decision rules:

```math
\hat{y}_t = P_t \hat{y}_{t-1} + D_t, \qquad P_t = -(B_{r_t} + C_{r_t} P_{t+1})^{-1} A_{r_t}, \qquad D_t = -(B_{r_t} + C_{r_t} P_{t+1})^{-1}\!\left(D_{r_t}^{\text{sh}} \varepsilon_t + d_{r_t} + C_{r_t} D_{t+1}\right)
```

where:
- ``P_t`` and ``D_t`` are the period-``t`` time-varying slope and intercept matrices incorporating exact anticipation of future binding spells up to ``T_{\max}``,
- ``D_{r_t}^{\text{sh}}`` is the shock loading in active regime ``r_t``.

## Empirical Usage

### Asymmetric Demand Shock Transmission

Because the effective lower bound binds only on the downside, contractionary and expansionary demand shocks produce sharply asymmetric macroeconomic dynamics. Under a `-3.0` standard-deviation negative demand shock, the nominal rate hits `i_min = -0.01`, preventing monetary easing and deepening the output drop and deflation; under a `+3.0` standard-deviation positive demand shock, the constraint stays slack everywhere and piecewise-linear responses match the linear benchmark identically:

```@example occbin_pg
oirf_pos = irf(ob, 25; shock=:ε_d, shock_size=3.0)
report(oirf_pos)
```

```julia
plot_result(ob)
plot_result(oirf)
```

![OccBin piecewise-linear solution path](../assets/plots/occbin_solution.svg)
![OccBin piecewise-linear solution path (dark)](../assets/plots/occbin_solution_dark.svg)

![OccBin linear versus piecewise-linear impulse response](../assets/plots/occbin_irf.svg)
![OccBin linear versus piecewise-linear impulse response (dark)](../assets/plots/occbin_irf_dark.svg)

### Two Simultaneous Constraints

When an economy carries two distinct complementarity rules in `@constraints` (for example, an effective lower bound paired with a collateral borrowing limit), `occbin_solve` automatically constructs all four regime linearizations `(0, 0)`, `(1, 0)`, `(0, 1)`, and `(1, 1)` provided the two constraints replace distinct defining equations. Setting `curb_retrench=true` damps regime updates to relax at most one binding period per guess-and-verify iteration, eliminating two-cycle oscillations when constraints interact strongly.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `ss` | `Union{Nothing,EconomySteadyState}` | `nothing` | Precomputed steady state reused to linearize the reference and alternative regimes |
| `n_periods` | `Int` | `size(shock_path, 1)` | Simulation horizon ``T`` (extended automatically if a constraint still binds at ``T``) |
| `max_iter` | `Int` | `100` | Maximum guess-and-verify regime fixed-point iterations |
| `curb_retrench` | `Bool` | `false` | Restrict two-constraint regime relaxation to one period per iteration to prevent cycling |
| `shock` | `Union{Int,Symbol,String}` | `1` | Structural shock index or name perturbed in `irf(::OccBinSolution, ...)` |
| `shock_size` | `Real` | `1.0` | Impulse magnitude in structural shock standard deviations |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `OccBinSolution{T}` | `linear_path::Matrix{T}`, `piecewise_path::Matrix{T}`, `steady_state::Vector{T}`, `regime_history::Matrix{Int}`, `converged::Bool`, `iterations::Int`, `varnames::Vector{String}`, `constraints::Vector{OccBinConstraint{T}}` | `report`, `irf`, `plot_result`, `Tables.jl` |
| `OccBinIRF{T}` | `linear::Matrix{T}`, `piecewise::Matrix{T}`, `regime_history::Matrix{Int}`, `varnames::Vector{String}`, `shock_name::String` | `report`, `plot_result`, `Tables.jl` |
| `OccBinConstraint{T}` | `variable::Symbol`, `bound::T`, `direction::Symbol`, `expr` | Constructed automatically from `@constraints` or `parse_constraint` |

## Methodology

### Regime Fixed-Point Iteration

Starting from the unconstrained linear simulation, OccBin checks violation conditions at every period to form an initial regime history, runs the backward recursion from ``T_{\max}`` to obtain ``(P_t, D_t)``, simulates forward with the piecewise-linear rules, and updates the violation schedule until consecutive regime histories match identically [guerrieri_iacoviello2015](@cite). If the constraint remains binding at the terminal simulation period ``T``, the solver automatically extends the internal working horizon up to 2,000 periods so agents accurately anticipate eventual liftoff back to the reference regime.

### Error Diagnostics

- **`ConvergenceError`**: raised if the backward recursion diverges (``\max|P_t| > 10^{10}``), indicating an unstable alternative regime under an excessively persistent shock, or if the regime guess fails to settle within `max_iter`.
- **`SpecificationError`**: raised when `occbin_solve(econ, shock_path)` is called on an `Economy` whose `@constraints` block declares no complementarity or box constraint, or when two constraints replace the same defining equation without an explicit four-regime dictionary.
- **`ArgumentError`**: raised for invalid shock names or non-positive horizons.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Deterministic Perfect Foresight](@ref perfect_foresight), [First-Order Linear Perturbation](@ref first_order_perturbation), [Macro Modeling Language](@ref dsl_overview), [Sequence-Space General Equilibrium](@ref sequence_space_jacobian), [Structural Macroeconomics API](@ref api_structural).
