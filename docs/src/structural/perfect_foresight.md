# [Deterministic Perfect Foresight](@id perfect_foresight)

Deterministic perfect-foresight solvers compute the exact nonlinear equilibrium transition path of a dynamic general equilibrium model following unanticipated or pre-announced sequences of structural shocks, without linearizing equilibrium conditions or restricting deviations to small neighborhoods of steady state. **MacroEconometricModels.jl** solves stacked two-point boundary-value problems via `transition` and `perfect_foresight`, automatically escalating from an ``O(T n^3)`` block-tridiagonal Thomas damped Newton solver on unconstrained economies, to semismooth min-map projected Newton on binding box bounds, to the built-in GPL-compatible `MadNLPCore` interior-point solver with SuiteSparse `UmfpackSolver` on general nonlinear inequality constraints.

```@setup pf_solv
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(2026)

rbc_pf = @model PerfectForesightRBC begin
    @parameters begin
        β = 0.99
        α = 0.36
        δ = 0.025
        ρ = 0.9
        σ = 0.01
    end
    @variables Y, C, K, A
    @shocks ε_A ~ Normal(0, σ)
    @equations begin
        :prod  => Y[t] = A[t] * K[t - 1]^α
        :res   => C[t] + K[t] = Y[t] + (1 - δ) * K[t - 1]
        :euler => 1 = β * 𝔼[(C[t] / C[t + 1]) * (α * A[t + 1] * K[t]^(α - 1) + 1 - δ)]
        :tfp   => A[t] = A[t - 1]^ρ * exp(ε_A[t])
    end
    @steady_state begin
        A = 1.0
        K = (α * β / (1 - β * (1 - δ)))^(1 / (1 - α))
        Y = K^α
        C = Y - δ * K
    end
end

nk_zlb = @model PFNewKeynesianZLB begin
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
# Canonical transition verb on Economy
pf = transition(econ::Economy, shock_path; ss=nothing,
                n_periods=size(shock_path, 1), solver=nothing, kwargs...)

# Direct perfect-foresight boundary-value solver
pf = perfect_foresight(econ::Economy; n_periods=100, shock_path=nothing,
                       max_iter=100, tol=1e-8, abstol=tol, constraints=DSGEConstraint[],
                       solver=nothing, algorithm=nothing, linear_solver=nothing,
                       sparsity=:auto)
```

## Quick Start

Compute the exact nonlinear transition of the neoclassical growth economy following an unanticipated productivity innovation and display the solved path summary:

```@example pf_solv
sh_tfp = zeros(400, 1)
sh_tfp[1, 1] = 0.05
pf_rbc = transition(rbc_pf, sh_tfp)
report(pf_rbc)
```

Compute a box-constrained transition under the New Keynesian effective lower bound using the same `Economy` and `@constraints` specification:

```@example pf_solv
sh_zlb = zeros(60, 1)
sh_zlb[1, 1] = -3.0
pf_zlb = transition(nk_zlb, sh_zlb)
report(pf_zlb)
```

## Model Specification

Given a deterministic shock sequence ``\{\varepsilon_t\}_{t=1}^{T}`` with terminal return to the stationary steady state ``\bar{y}``, perfect foresight replaces conditional expectations by realized future values ``\mathbb{E}_t[y_{t+1}] = y_{t+1}`` and stacks all ``T`` periods into a single ``T n``-dimensional nonlinear two-point boundary-value system [judd1998, nocedal_wright2006](@cite):

```math
F\!\left(y_t,\, y_{t-1},\, y_{t+1},\, \varepsilon_t;\, \theta\right) = 0 \qquad (t = 1, \dots, T), \qquad y_0 = \bar{y}, \quad y_{T+1} = \bar{y}
```

where:
- ``y_t \in \mathbb{R}^n`` is the vector of endogenous variables in period ``t`` stacked into ``Y = [y_1; \dots; y_T] \in \mathbb{R}^{Tn}``,
- ``\varepsilon_t \in \mathbb{R}^{n_\varepsilon}`` is row ``t`` of `shock_path`, which may place innovations at ``t = 1`` (unanticipated MIT shocks) or at future dates ``t > 1`` (pre-announced news shocks),
- ``y_0 = \bar{y}`` and ``y_{T+1} = \bar{y}`` pin the predetermined initial condition and terminal steady-state boundary.

When equilibrium constraints ``\underline{y} \le y_t \le \bar{y}`` or nonlinear inequalities ``g(y_t, y_{t-1}, y_{t+1}, \varepsilon_t; \theta) \le 0`` are declared in `@constraints`, the stacked boundary-value problem becomes a mixed complementarity or nonlinear feasibility program enforcing both equilibrium residuals and constraint admissibility at every period ``t = 1, \dots, T``:

```math
\min\!\left(y_t - \underline{y},\, F_t(Y)\right) = 0, \qquad g\!\left(y_t,\, y_{t-1},\, y_{t+1},\, \varepsilon_t;\, \theta\right) \le 0 \qquad (t = 1, \dots, T)
```

where:
- the Fischer–Burmeister / min-map condition ``\min(y_t - \underline{y}, F_t(Y)) = 0`` enforces complementarity on box bounds during projected Newton,
- ``g(\cdot) \le 0`` collects general nonlinear inequalities lowered from `@constraints` or `nonlinear_constraint` and enforced via interior-point barriers.

## Empirical Usage

### Pre-Announced News Shocks

Unlike unanticipated impulses at ``t = 1``, placing a productivity innovation at ``t = 5`` lets forward-looking households adjust consumption and investment immediately in periods ``1 \dots 4`` in anticipation of higher future returns:

```@example pf_solv
sh_news = zeros(400, 1)
sh_news[5, 1] = 0.05
pf_news = transition(rbc_pf, sh_news)
report(pf_news)
```

### Nonlinear Collateral Constraints via `MadNLPCore`

When a model combines variable bounds with nonlinear inequalities such as a collateral limit ``b_t \le m k_t``, `transition` and `steady_state` automatically route to the built-in GPL-compatible `MadNLPCore` interior-point backend (`solver=:madnlp`) powered by SuiteSparse `MadNLPCore.UmfpackSolver` with exact sparse `ForwardDiff` Jacobians and Hessians—requiring zero external weak dependencies:

```@example pf_solv
con_econ = @model CollateralPF begin
    @parameters begin
        ρ = 0.8
        m = 0.5
        D_max = 2.0
    end
    @variables k, b
    @shocks ε_k ~ Normal(0, 0.05)
    @equations begin
        :cap  => k[t] = (1 - ρ) * 1.0 + ρ * k[t - 1] + ε_k[t]
        :debt => b[t] = 0.4 * k[t]
    end
    @constraints begin
        :box_b      => b[t] <= D_max
        :collateral => b[t] <= m * k[t]
    end
end

ss_con = steady_state(con_econ; solver=:madnlp)
sh_con = zeros(60, 1)
sh_con[1, 1] = -0.15
pf_mad = transition(con_econ, sh_con; ss=ss_con, solver=:madnlp)
report(pf_mad)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `n_periods` | `Int` | `100` (`perfect_foresight`), `size(shock_path, 1)` (`transition`) | Transition horizon ``T`` before returning to terminal steady state |
| `shock_path` | `Union{Nothing,AbstractMatrix}` | `nothing` | ``T \times n_\varepsilon`` deterministic shock sequence (`zeros(T, n_ε)` when `nothing`) |
| `ss` | `Union{Nothing,EconomySteadyState}` | `nothing` | Precomputed steady state providing boundary values ``y_0 = y_{T+1} = \bar{y}`` |
| `max_iter` | `Int` | `100` | Maximum damped Newton or interior-point iterations |
| `tol` | `Real` | `1e-8` | Residual convergence tolerance (`default_abstol(Float64)`) |
| `abstol` | `Real` | `tol` | Explicit absolute residual tolerance alias |
| `constraints` | `Vector` | `DSGEConstraint[]` | Additional programmatic `VariableBound` or `NonlinearConstraint` objects |
| `solver` | `Union{Nothing,Symbol}` | `nothing` | Backend selector: `nothing` (auto-dispatch), `:native`, `:madnlp`, `:nlopt`, `:optim`, or optional extensions `:nonlinearsolve`, `:ipopt`, `:path` |
| `sparsity` | `Symbol` | `:auto` | Stacked Jacobian assembly mode: `:auto` (colored block-tridiagonal) or `:dense` |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `PerfectForesightPath{T}` | `path::Matrix{T}` (``T \times n`` levels), `deviations::Matrix{T}` (``T \times n`` deviations from steady state), `converged::Bool`, `iterations::Int`, `spec` | `report`, `plot_result`, `Tables.jl` |
| `VariableBound{T}` | `var_name::Symbol`, `lower`, `upper` | Constructed via `variable_bound` or lowered from `@constraints` |
| `NonlinearConstraint{T,F}` | `fn::F`, `label::String` | Constructed via `nonlinear_constraint` or lowered from `@constraints` |

## Methodology

### Block-Tridiagonal Thomas Newton Factorization

Because period-``t`` equilibrium equations couple only ``(y_{t-1}, y_t, y_{t+1})``, the stacked ``T n \times T n`` Jacobian ``J(Y)`` is strictly block-tridiagonal with ``n \times n`` sub-diagonal, diagonal, and super-diagonal blocks ``(L_t, D_t, U_t)`` evaluated directly via `ForwardDiff` over the compiled `TapeKernel`. Solving ``J(Y) \Delta Y = -F(Y)`` by forward block-LU elimination and back-substitution scales linearly in horizon as ``O(T n^3)`` rather than ``O(T^3 n^3)``, with automatic fallback to sparse CSC LU if a diagonal pivot becomes ill-conditioned [nocedal_wright2006](@cite).

### Semismooth Projected Newton

When `@constraints` contains box bounds, the native solver monitors complementarity via the min-map ``\min(y_t - \underline{y}, F_t(Y))`` and replaces active-set rows with identity projections so the Newton step enforces bounds exactly without oscillation.

### Sparse Interior-Point Escalation

When general nonlinear inequalities are present, automatic backend selection escalates to `solver=:madnlp`, wrapping the stacked horizon problem as a sparse `NLPModels.AbstractNLPModel` with exact colored block-tridiagonal constraint Jacobians and block-pentadiagonal Lagrangian Hessians solved by SuiteSparse `MadNLPCore.UmfpackSolver`.

### Error Diagnostics

- **`ArgumentError`**: raised for invalid `sparsity` tokens (`:auto` or `:dense` required), mismatched `shock_path` column counts, or requesting an unloaded optional weak dependency (`:ipopt`, `:path`, `:nonlinearsolve`).
- **`DSGESolveError`**: raised if the boundary steady state fails to converge before constructing the transition problem.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Occasionally Binding Constraints](@ref occbin), [Spectral Projection Solvers](@ref spectral_projection), [Discrete Dynamic Programming](@ref discrete_dynamic_programming), [Sequence-Space General Equilibrium](@ref sequence_space_jacobian), [Structural Macroeconomics API](@ref api_structural).
