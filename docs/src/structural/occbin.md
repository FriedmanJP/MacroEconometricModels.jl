# [Occasionally Binding Constraints](@id occbin)

Piecewise-linear perturbation solves rational-expectations models subject to occasionally binding inequality constraints—such as the effective lower bound on nominal interest rates, credit caps, or irreversible investment—by stitching together first-order linear decision rules across unconstrained and binding regimes [guerrieri_iacoviello2015](@cite). **MacroEconometricModels.jl** lowers declarative `@constraints` complementarity conditions directly into the OccBin backward recursion (`occbin_solve`, `irf`, `occbin_irf`), supporting one or two simultaneous constraints, cycle-damping retrenchment (`curb_retrench`), and automatic horizon extension.

## Syntax

```julia
# Declarative @constraints complementarity workflow on Economy
ob   = occbin_solve(econ::Economy, shock_path; ss=nothing,
                    n_periods=size(shock_path, 1), max_iter=100,
                    curb_retrench=false, anticipated=false)
oirf = irf(ob::OccBinSolution, horizon; shock=1, shock_size=1.0,
           max_iter=100, curb_retrench=false, anticipated=false)

# Explicit OccBinConstraint and alternative-regime overloads
ob   = occbin_solve(econ::Economy, constraint::OccBinConstraint;
                    shock_path=..., n_periods=size(shock_path, 1), max_iter=100,
                    curb_retrench=false, anticipated=false)
ob   = occbin_solve(econ::Economy, c1::OccBinConstraint, c2::OccBinConstraint;
                    shock_path=..., n_periods=size(shock_path, 1), max_iter=100,
                    curb_retrench=false, anticipated=false)
oirf = occbin_irf(econ::Economy, constraint, shock, horizon;
                  shock_size=1.0, max_iter=100, curb_retrench=false,
                  anticipated=false)
```

## Quick Start

Simulate a contractionary demand shock (`-2.0` standard deviations) pushing the New Keynesian policy rate to the effective lower bound `:zlb => (i_nom[t] >= i_min) ⟂ :taylor`, and compute the corresponding linear versus piecewise-linear impulse response comparison over 25 quarters:

```@example occbin_pg
using MacroEconometricModels

nk_zlb = @model OccBinNKZLB begin
    @parameters begin
        β = 0.99
        σ_c = 1.0
        η_y = 1.0
        κ = 0.10
        φ_π = 1.5
        φ_y = 0.125
        ρ_d = 0.85
        ρ_g = 0.80
        i_min = -0.01
    end
    @variables y, c, π_inf, i_nom, d, g
    @shocks begin
        ε_d ~ Normal(0, 0.01)
        ε_g ~ Normal(0, 0.01)
    end
    @equations begin
        :is     => c[t] = 𝔼[c[t + 1]] - (1 / σ_c) * (i_nom[t] - 𝔼[π_inf[t + 1]]) + d[t]
        :res    => y[t] = c[t] + g[t]
        :pc     => π_inf[t] = β * 𝔼[π_inf[t + 1]] + κ * (σ_c * c[t] + η_y * y[t])
        :taylor => i_nom[t] = φ_π * π_inf[t] + φ_y * y[t]
        :demand => d[t] = ρ_d * d[t - 1] + ε_d[t]
        :gov    => g[t] = ρ_g * g[t - 1] + ε_g[t]
    end
    @constraints begin
        :zlb => (i_nom[t] >= i_min) ⟂ :taylor
    end
end

sh_zlb = zeros(60, 2)
sh_zlb[1, 1] = -2.0
ob_zlb = occbin_solve(nk_zlb, sh_zlb)
report(ob_zlb)

oirf_neg = irf(ob_zlb, 25; shock=:ε_d, shock_size=-2.0)
report(oirf_neg)
```

## Model Specification

Following [guerrieri_iacoviello2015](@citet), an occasionally binding constraint partitions equilibrium dynamics into a reference (unconstrained) regime ``r = 0``—which must satisfy Blanchard–Kahn determinacy around the steady state ``\bar{y}`` [blanchard_kahn1980](@cite)—and an alternative (binding) regime ``r = 1`` formed by replacing the complementary equation (`:taylor`) with the binding boundary (``i_{\text{nom},t} = i_{\min}``). Linearizing each regime around ``\bar{y}`` yields:

```math
A_r \hat{y}_{t-1} + B_r \hat{y}_t + C_r \mathbb{E}_t[\hat{y}_{t+1}] + D_r \varepsilon_t + d_r = 0, \qquad r \in \{0, 1\}
```

where:
- ``\hat{y}_t = y_t - \bar{y}`` is the ``n \times 1`` vector of endogenous deviations from the unconstrained steady state,
- ``(A_0, B_0, C_0, D_0)`` with ``d_0 = 0`` are the reference-regime Jacobians whose unique stable solution obeys ``\hat{y}_t = P \hat{y}_{t-1} + Q \varepsilon_t``,
- ``(A_1, B_1, C_1, D_1, d_1)`` are the binding-regime Jacobians with nonzero steady-state residual offset ``d_1`` measuring distance from steady state to the boundary,
- for two simultaneous constraints, ``r \in \{(0,0), (1,0), (0,1), (1,1)\}`` indexes all four regime combinations.

Given a conjectured binary regime sequence ``\{r_t\}_{t=1}^{T}`` with last binding period ``T_{\max}``, agents expect the economy to stay in the unconstrained regime for all ``t > T_{\max}``. Backward recursion from ``P_{T_{\max}+1} = P`` and ``D_{T_{\max}+1} = 0`` produces time-varying decision rules:

```math
\hat{y}_t = P_t \hat{y}_{t-1} + D_t, \qquad P_t = -(B_{r_t} + C_{r_t} P_{t+1})^{-1} A_{r_t}, \qquad D_t = -(B_{r_t} + C_{r_t} P_{t+1})^{-1}\!\left(D_{r_t} \varepsilon_t + d_{r_t} + C_{r_t} D_{t+1}\right)
```

where:
- ``P_t`` and ``D_t`` capture exact forward anticipation of future binding spells through ``T_{\max}``,
- ``D_{r_t}`` is the shock loading matrix in active regime ``r_t``.

## Empirical Usage

### Asymmetric Demand Shock Transmission

Because the effective lower bound binds strictly on the downside, contractionary and expansionary shocks generate asymmetric dynamics. A `-2.0` standard-deviation demand shock pins `i_nom` at `i_min = -0.01` for nine quarters, amplifying output loss and deflation; under a `+2.0` standard-deviation shock, the lower bound remains slack everywhere and piecewise-linear responses coincide with the linear benchmark:

```@example occbin_pg
oirf_pos = irf(ob_zlb, 25; shock=:ε_d, shock_size=2.0)
fig_sol = plot_result(ob_zlb)
fig_irf = plot_result(oirf_neg)
report(oirf_pos)
```

![OccBin piecewise-linear solution path](../assets/plots/occbin_solution.svg)
![OccBin piecewise-linear solution path (dark)](../assets/plots/occbin_solution_dark.svg)

![OccBin linear versus piecewise-linear impulse response](../assets/plots/occbin_irf.svg)
![OccBin linear versus piecewise-linear impulse response (dark)](../assets/plots/occbin_irf_dark.svg)

### Fiscal Multipliers at the Effective Lower Bound

In normal times, monetary tightening leans against government spending shocks via the Taylor rule, keeping the impact multiplier well below unity. When the economy is pinned at the effective lower bound, higher spending raises expected inflation while the nominal rate stays fixed, depressing the real interest rate and crowding in private consumption:

```@example occbin_pg
sh_g_norm = zeros(60, 2)
sh_g_norm[1, 2] = 0.5
ob_norm = occbin_solve(nk_zlb, sh_g_norm)
report(ob_norm)

sh_dg = zeros(60, 2)
sh_dg[1, 1] = -2.0
sh_dg[1, 2] = 0.5
ob_dg = occbin_solve(nk_zlb, sh_dg)
report(ob_dg)
```

Comparing the incremental output response per unit of government spending (`(ob_dg.piecewise_path[1, 1] - ob_zlb.piecewise_path[1, 1]) / (ob_dg.piecewise_path[1, 6] - ob_zlb.piecewise_path[1, 6])`) confirms the state-dependent multiplier: normal-times impact stimulus lies near `0.54`, whereas the impact multiplier at the effective lower bound exceeds `2.2`.

### Two Simultaneous Constraints

Pairing the effective lower bound (`:zlb` replacing `:taylor`) with a countercyclical borrowing cap (`:borrow` replacing `:credit`) creates four distinct regime combinations `(0, 0)`, `(1, 0)`, `(0, 1)`, and `(1, 1)`. Enabling `curb_retrench=true` damps regime relaxation to one period per iteration, preventing cycling when both constraints interact strongly:

```@example occbin_pg
nk_two = @model OccBinTwoConstraint begin
    @parameters begin
        β = 0.99
        κ = 0.08
        φ_π = 1.5
        φ_y = 0.125
        ρ_d = 0.80
        ρ_b = 0.80
        ψ_b = 0.50
        ω_b = 0.35
        i_min = -0.01
        b_max = 0.02
    end
    @variables y, π_inf, i_nom, b, d
    @shocks ε_d ~ Normal(0, 0.01)
    @equations begin
        :is     => y[t] = 𝔼[y[t + 1]] - (i_nom[t] - 𝔼[π_inf[t + 1]]) +
                          ω_b * (b[t] - ρ_b * b[t - 1]) + d[t]
        :pc     => π_inf[t] = β * 𝔼[π_inf[t + 1]] + κ * y[t]
        :taylor => i_nom[t] = φ_π * π_inf[t] + φ_y * y[t]
        :credit => b[t] = ρ_b * b[t - 1] - ψ_b * y[t]
        :demand => d[t] = ρ_d * d[t - 1] + ε_d[t]
    end
    @constraints begin
        :zlb    => (i_nom[t] >= i_min) ⟂ :taylor
        :borrow => (b[t] <= b_max) ⟂ :credit
    end
end

sh_two = zeros(50, 1)
sh_two[1, 1] = -2.5
ob_two = occbin_solve(nk_two, sh_two; curb_retrench=true)
report(ob_two)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `ss` | `Union{Nothing,EconomySteadyState}` | `nothing` | Precomputed steady state reused to linearize the reference and alternative regimes |
| `n_periods` | `Int` | `size(shock_path, 1)` | Simulation horizon ``T`` (extended automatically if a constraint still binds at ``T``); `shock_path` entries are in **units of each shock's declared standard deviation** (`1.0` = `1σ` for `ε ~ Normal(0, σ)`) |
| `max_iter` | `Int` | `100` | Maximum guess-and-verify regime fixed-point iterations |
| `curb_retrench` | `Bool` | `false` | Restrict regime relaxation to one period per iteration to prevent cycling |
| `anticipated` | `Bool` | `false` | Treat the full multi-period `shock_path` as perfectly anticipated at ``t = 1`` |
| `shock` | `Union{Int,Symbol,String}` | `1` | Structural shock index or name perturbed in `irf(::OccBinSolution, ...)` |
| `shock_size` | `Real` | `1.0` | Impulse magnitude in structural shock standard deviations |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `OccBinSolution{T}` | `linear_path::Matrix{T}`, `piecewise_path::Matrix{T}`, `steady_state::Vector{T}`, `regime_history::Matrix{Int}`, `converged::Bool`, `iterations::Int`, `varnames::Vector{String}`, `constraints::Vector{OccBinConstraint{T}}` | `report`, `irf`, `plot_result`, `Tables.jl` |
| `OccBinIRF{T}` | `linear::Matrix{T}`, `piecewise::Matrix{T}`, `regime_history::Matrix{Int}`, `varnames::Vector{String}`, `shock_name::String` | `report`, `plot_result`, `Tables.jl` |
| `OccBinConstraint{T}` | `expr::Expr`, `variable::Symbol`, `bound::T`, `direction::Symbol`, `bind_expr::Expr` | Constructed automatically from `@constraints` or `parse_constraint` |

## Methodology

### Regime Fixed-Point Iteration

Starting from the unconstrained linear simulation, OccBin checks violation conditions at every period—using single-release alternative regimes when two constraints interact—executes the backward recursion from ``T_{\max}``, simulates forward under ``(P_t, D_t)``, and repeats until consecutive regime histories match identically [guerrieri_iacoviello2015](@cite). If a constraint still binds at ``T``, the solver extends the working horizon automatically (up to 2,000 periods) so agents anticipate eventual liftoff.

### Error Diagnostics

- **`ConvergenceError`**: raised if backward recursion diverges (``\max|P_t| > 10^{10}``), signaling an unstable binding regime under overly persistent shocks.
- **`SpecificationError`**: raised when `occbin_solve(econ, shock_path)` receives an `Economy` without complementarity or box rules in `@constraints`.
- **`ArgumentError`**: raised when two constraints replace the same defining equation without an explicit four-regime `Dict`, or for invalid shock names or horizons.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Deterministic Perfect Foresight](@ref perfect_foresight), [First-Order Linear Perturbation](@ref first_order_perturbation), [Macro Modeling Language](@ref dsl_overview), [Sequence-Space General Equilibrium](@ref sequence_space_jacobian), [Structural Macroeconomics API](@ref api_structural).
