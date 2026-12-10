# [Discrete Dynamic Programming](@id discrete_dynamic_programming)

Iterative dynamic programming solvers compute global nonlinear policy and value functions sequentially without forming a global simultaneous collocation Jacobian. **MacroEconometricModels.jl** provides two complementary recursive solvers returning the unified `ProjectionSolution` container: Coleman time iteration / Policy Function Iteration (`pfi_solver`, `PFI`) with Type-II Anderson acceleration and Coleman–Howard inner passes, and Bellman Value Function Iteration (`vfi_solver`, `VFI`) lowered directly from declarative `@optimize` specifications with Howard policy improvement.

```@setup ddp
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(2026)

rbc_pfi = @model PFIRBC begin
    @parameters begin
        β = 0.99
        α = 0.36
        δ = 0.025
        ρ = 0.95
        σ = 0.007
    end
    @variables c, k, a
    @shocks ε ~ Normal(0, σ)
    @equations begin
        :euler => 1 / c[t] = β * 𝔼[(1 / c[t + 1]) * (α * exp(a[t + 1]) * k[t]^(α - 1) + 1 - δ)]
        :res   => c[t] + k[t] = exp(a[t]) * k[t - 1]^α + (1 - δ) * k[t - 1]
        :tfp   => a[t] = ρ * a[t - 1] + ε[t]
    end
end

rbc_opt = @model OptRBC begin
    @parameters begin
        α = 0.36
        β = 0.88
        δ = 0.10
        σ = 0.02
    end
    @variables C, K
    @shocks ε ~ Normal(0, σ)
    @optimize begin
        @objective discount=β flow=log(C[t])
        @choose C, K
        @subject_to begin
            :budget => C[t] + K[t] = exp(ε[t]) * K[t - 1]^α + (1 - δ) * K[t - 1]
        end
    end
end
ss_opt = steady_state(rbc_opt)
```

## Syntax

```julia
# Policy Function Iteration (Coleman time iteration)
pfi = solve(econ::Economy, PFI(; degree=5, damping=1.0, max_iter=500, tol=1e-8); kwargs...)
pfi = pfi_solver(econ::Economy; ss=nothing, degree=5, grid=:auto, smolyak_mu=3,
                 quadrature=:auto, n_quad=5, scale=3.0, tol=1e-8, max_iter=500,
                 damping=1.0, anderson_m=0, howard_steps=0, next_state=:linear,
                 threaded=true, verbose=false, initial_coeffs=nothing)

# Bellman Value Function Iteration (lowered from @optimize)
vfi = solve(econ::Economy, VFI(; max_iter=500, tol=1e-8, howard_steps=20); kwargs...)
vfi = vfi_solver(econ::Economy; ss=nothing, utility=nothing, beta=nothing,
                 transition=nothing, control_bounds=nothing, next_state=:auto,
                 constraints=Any[], consumption=nothing, controls=nothing,
                 outcome=nothing, degree=5, n_grid=12, grid=:auto, smolyak_mu=2,
                 quadrature=:auto, n_quad=5, n_choice=41, optimizer=:auto,
                 optimizer_opts=(;), scale=3.0, tol=1e-8, max_iter=500,
                 damping=1.0, howard_steps=20, threaded=true, verbose=false,
                 initial_coeffs=nothing)

# Policy, value, and Euler accuracy evaluation
y_x = evaluate_policy(sol::ProjectionSolution, x_state)
v_x = evaluate_value(vfi::ProjectionSolution, x_state)
pts = physical_nodes(sol::ProjectionSolution)
err = max_euler_error(sol::ProjectionSolution; n_test=1000, rng=Random.default_rng())
```

## Quick Start

Solve the nonlinear stochastic growth economy via Policy Function Iteration accelerated with Type-II Anderson mixing (`anderson_m=3`) and display the equilibrium summary:

```@example ddp
ss_pfi = steady_state(rbc_pfi)
pfi = pfi_solver(rbc_pfi; ss=ss_pfi, degree=3, n_quad=3, damping=0.7,
                 anderson_m=3, tol=1e-5, max_iter=200)
report(pfi)
```

Solve the `@optimize`-declared neoclassical growth economy via Bellman Value Function Iteration (`:vfi`), automatically extracting its discount factor, zero-`eval` reward kernel, controls, and state transition:

```@example ddp
vfi = solve(rbc_opt; ss=ss_opt, method=:vfi, degree=3, n_grid=5, n_quad=3,
            n_choice=15, howard_steps=15, max_iter=60, tol=1e-4)
report(vfi)
```

## Model Specification

Policy Function Iteration (Coleman time iteration) [coleman1990](@cite) treats tomorrow's policy function ``y^{(m)}(\cdot)`` as known and solves for today's decision rule ``y^{(m+1)}(x)`` independently at every collocation node ``x_j``:

```math
F\!\left(y^{(m+1)}(x_j),\, x_j,\, \mathbb{E}_t\!\left[y^{(m)}\!\big(x'(x_j, \varepsilon')\big)\right],\, 0;\, \theta\right) = 0 \qquad (j = 1, \dots, n_b)
```

where:
- ``y^{(m)}`` is the period-``m`` Chebyshev policy approximation on either a tensor or Smolyak grid,
- ``x'(x_j, \varepsilon')`` is the next-period state law (`next_state=:linear`, `:policy`, or `:nonlinear`),
- ``F(\cdot) = 0`` is solved locally at each node ``x_j`` via a small ``n \times n`` nonlinear root finder before projecting ``\{y^{(m+1)}(x_j)\}`` back onto the Chebyshev basis.

Bellman Value Function Iteration [howard1960, stokey_lucas_prescott1989](@cite) solves the recursive dynamic program directly for the value function ``V(x)`` and optimal control policy ``a^*(x)``:

```math
V(x) = \max_{a \in \mathcal{A}(x)} \left\{ u(x, a) + \beta \, \mathbb{E}_t\!\left[V\!\big(x'(x, a, \varepsilon')\big)\right] \right\}
```

where:
- ``u(x, a)`` is the flow utility compiled from `@objective flow=...` into a zero-`eval` `TapeKernel` (or passed explicitly via `utility=`),
- ``\beta \in (0, 1)`` is the subjective discount factor extracted from `@objective discount=...` (or passed via `beta=`),
- ``\mathcal{A}(x)`` is the feasible control box for choice vector ``a`` (tightened by any box `VariableBound` constraints in `@constraints`),
- ``V(x)`` is the fixed-point Bellman value function stored in `value_fn` and `value_coefficients` and queried at any interior state via `evaluate_value`.

## Empirical Usage

### Anderson-Accelerated Time Iteration

On economies where simultaneous collocation Newton is sensitive to initial conditions, `pfi_solver` contracts monotonically from the linearized initial guess. Setting `anderson_m=3` activates Type-II Anderson acceleration [walker_ni2011](@cite), combining the last three Chebyshev coefficient residuals to cut iteration counts sharply without assembling a global Jacobian. Comparing the converged policy against steady-state dynamics confirms smooth global behavior:

```@example ddp
girf_pfi = irf(pfi, 10; n_draws=30)
report(girf_pfi)
```

### Declarative Bellman Optimization

!!! important "VFI lowers from `@optimize`, not `@constraints`"
    `vfi_solver` and `solve(econ; method=:vfi)` construct the Bellman problem from **`@optimize`** metadata (`@objective discount=... flow=...`, `@choose ...`, `@subject_to ...`): the discount factor, zero-`eval` reward kernel, control list, and direct non-FOC state transition all lower automatically while `OptimizeFOCPass` still supplies Euler equations for steady states and perturbation. Calling `vfi_solver` on an Euler-only `@model` without `@optimize` (or explicit `utility=` and `beta=` keywords) throws an `ArgumentError` directing you to `pfi_solver`.

With `howard_steps=15`, every Bellman maximization sweep is followed by 15 fixed-policy value updates [howard1960](@cite), dramatically accelerating convergence when ``\beta`` is close to unity. The resulting `ProjectionSolution` stores both the Chebyshev policy representation (for `evaluate_policy`, `irf`, and `simulate`) and the Bellman value surface (`evaluate_value`).

```@example ddp
girf_vfi = irf(vfi, 10; n_draws=30)
report(girf_vfi)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `degree` | `Int` | `5` | Chebyshev polynomial degree per state (PFI grid and VFI policy export) |
| `grid` | `Symbol` | `:auto` | Grid family: `:auto` (`:tensor` for ``n_x \le 3``, `:smolyak` for ``n_x \ge 4``), `:tensor`, or `:smolyak` |
| `smolyak_mu` | `Union{Integer,AbstractVector{<:Integer}}` | `3` (`pfi_solver`), `2` (`vfi_solver`) | Isotropic or anisotropic Smolyak approximation level |
| `quadrature` | `Symbol` | `:auto` | Shock integration rule (`:auto`, `:gauss_hermite`, `:monomial`) |
| `n_quad` | `Int` | `5` | Gauss–Hermite nodes per shock dimension |
| `scale` | `Real` | `3.0` | Half-width of state approximation box in first-order Lyapunov standard deviations |
| `damping` | `Real` | `1.0` | Relaxation weight on policy or value updates (`1.0` = undamped) |
| `anderson_m` | `Int` | `0` | Type-II Anderson acceleration history depth in `pfi_solver` (`0` = disabled) |
| `howard_steps` | `Int` | `0` (`pfi_solver`), `20` (`vfi_solver`) | Inner fixed-policy evaluation steps per outer iteration |
| `next_state` | `Symbol` | `:linear` (`pfi_solver`), `:auto` (`vfi_solver`) | State transition map: `:linear`, `:policy`, `:nonlinear` (`pfi_solver`); `:auto`, `:linear`, `:residual` (`vfi_solver`) |
| `n_grid` | `Int` | `12` | Uniform tensor grid points per state in `vfi_solver` |
| `n_choice` | `Int` | `41` | Grid search points on the 1-D control box under `optimizer=:grid1d` |
| `optimizer` | `Symbol` | `:auto` | Bellman maximizer in `vfi_solver`: `:auto`, `:grid1d`, `:fminbox_nm`, or `:fminbox_lbfgs` |
| `max_iter` | `Int` | `500` | Maximum outer time-iteration or Bellman-iteration steps |
| `tol` | `Real` | `1e-8` | Sup-norm fixed-point convergence tolerance |
| `threaded` | `Bool` | `true` | Parallelize per-node root finding and Bellman maximizations across threads |
| `verbose` | `Bool` | `false` | Print per-iteration convergence residuals |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `ProjectionSolution{T}` | `coefficients::Matrix{T}`, `state_bounds::Matrix{T}`, `grid_type::Symbol`, `degree::Int`, `collocation_nodes::Matrix{T}`, `residual_norm::T`, `n_basis::Int`, `multi_indices::Matrix{Int}`, `quadrature::Symbol`, `impact::Matrix{T}`, `steady_state::Vector{T}`, `state_indices`, `control_indices`, `converged::Bool`, `iterations::Int`, `method::Symbol`, `euler_error::T`, `value_fn::Matrix{T}`, `value_coefficients::Vector{T}` | `report`, `evaluate_policy`, `evaluate_value`, `physical_nodes`, `max_euler_error`, `irf`, `simulate`, `nvars`, `nstates`, `ncontrols`, `nshocks` |

## Methodology

### Type-II Anderson Mixing

In `pfi_solver`, setting `anderson_m = m > 0` stores the most recent ``m`` coefficient iterates and residuals ``r_k = g(c_k) - c_k``, then solves the constrained least-squares problem ``\min_\alpha \|\sum_i \alpha_i r_i\|_2^2`` subject to ``\sum_i \alpha_i = 1`` via QR factorization [walker_ni2011](@cite). The accelerated iterate ``c_{k+1} = (1 - \lambda)\sum_i \alpha_i c_i + \lambda \sum_i \alpha_i g(c_i)`` achieves superlinear local contraction at negligible linear-algebra cost per step.

### Howard Policy Improvement

In `vfi_solver`, standard Bellman iteration converges linearly at rate ``\beta`` [stokey_lucas_prescott1989](@cite). Interleaving `howard_steps` fixed-policy value updates between maximizations approximates Newton's method on the Bellman operator and yields rapid quadratic convergence [howard1960](@cite).

### Smolyak Value Interpolation

For ``n_x \le 3``, `grid=:tensor` pairs uniform state grids with multilinear value interpolation and exact 1-D grid/Brent or multi-control box optimization (`:fminbox_nm`, `:fminbox_lbfgs`); for ``n_x \ge 4``, `grid=:smolyak` automatically switches to sparse Smolyak Chebyshev value interpolation to avoid exponential state-grid growth.

### Error Diagnostics

- **`ArgumentError`**: raised when `vfi_solver` is invoked on an `@model` lacking `@optimize` metadata and explicit `utility`/`beta` arguments, when `next_state` or `optimizer` is invalid, or when `howard_steps < 0`.
- **`SpecificationError`**: raised if an `@optimize` block omits `@objective` or `@choose`, or references undeclared symbols.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Spectral Projection Solvers](@ref spectral_projection), [Macro Modeling Language](@ref dsl_overview), [Occasionally Binding Constraints](@ref occbin), [Deterministic Perfect Foresight](@ref perfect_foresight), [Structural Macroeconomics API](@ref api_structural).
