# [Discrete Dynamic Programming](@id discrete_dynamic_programming)

Iterative dynamic programming solvers compute global nonlinear policy and value functions recursively without assembling a simultaneous collocation Jacobian. **MacroEconometricModels.jl** provides two complementary recursive solvers returning the unified `ProjectionSolution` container: Coleman time iteration / Policy Function Iteration (`pfi_solver`, `PFI`) with Type-II Anderson acceleration, and Bellman Value Function Iteration (`vfi_solver`, `VFI`) lowered directly from declarative `@optimize` specifications with Howard policy improvement.

## Syntax

```julia
# Policy Function Iteration (Coleman time iteration)
pfi = solve(econ::Economy, PFI(; degree=5, damping=1.0, max_iter=500, tol=1e-8); kwargs...)
pfi = pfi_solver(econ::Economy; ss=nothing, degree=5, grid=:auto, smolyak_mu=3,
                 quadrature=:auto, n_quad=5, scale=3.0, tol=1e-8, max_iter=500,
                 damping=1.0, anderson_m=0, howard_steps=0, next_state=:nonlinear,
                 threaded=true, verbose=false, allow_indeterminate=false,
                 initial_coeffs=nothing)

# Bellman Value Function Iteration (lowered from @optimize)
vfi = solve(econ::Economy, VFI(; max_iter=500, tol=1e-8, howard_steps=20); kwargs...)
vfi = vfi_solver(econ::Economy; ss=nothing, utility=nothing, beta=nothing,
                 transition=nothing, control_bounds=nothing, state_bounds=nothing,
                 next_state=:auto, constraints=Any[], consumption=nothing,
                 controls=nothing, outcome=nothing, degree=5, n_grid=12,
                 grid=:auto, smolyak_mu=2, quadrature=:auto, n_quad=5,
                 n_choice=41, optimizer=:auto, optimizer_opts=(;), scale=3.0,
                 tol=1e-8, max_iter=500, damping=1.0, anderson_m=0,
                 howard_steps=20, threaded=true, verbose=false,
                 allow_indeterminate=false, initial_coeffs=nothing)

# Policy, value, and Euler accuracy evaluation
y_x = evaluate_policy(sol::ProjectionSolution, x_state; timing=:native)
v_x = evaluate_value(vfi::ProjectionSolution, x_state)
pts = physical_nodes(sol::ProjectionSolution)
err = max_euler_error(sol::ProjectionSolution; n_test=1000, rng=Random.default_rng())
```

## Quick Start

Solve the calibrated quarterly neoclassical growth model (`β = 0.99`, `α = 0.36`, `δ = 0.025`) both via Coleman Policy Function Iteration accelerated with Type-II Anderson mixing (`anderson_m=3`) and via Bellman Value Function Iteration (`method=:vfi`), which automatically extracts the discount factor, zero-`eval` reward kernel, control list, and resource transition from `@optimize`:

```@example ddp
using MacroEconometricModels

rbc_opt = @model QuarterlyOptRBC begin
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
        :tfp => a[t] = ρ * a[t - 1] + ε[t]
    end
    @optimize begin
        @objective discount=β flow=log(c[t])
        @choose c, k
        @subject_to begin
            :budget => c[t] + k[t] = exp(a[t]) * k[t - 1]^α + (1 - δ) * k[t - 1]
        end
    end
end
ss_rbc = steady_state(rbc_opt)

pfi = pfi_solver(rbc_opt; ss=ss_rbc, degree=3, n_quad=3, damping=0.7,
                 anderson_m=3, tol=1e-5, max_iter=200)
report(pfi)

vfi = solve(rbc_opt; ss=ss_rbc, method=:vfi, degree=3, n_grid=7, n_quad=3,
            n_choice=17, howard_steps=15, max_iter=200, tol=1e-4)
report(vfi)
```

## Model Specification

Both recursive solvers operate on the same calibrated quarterly stochastic growth economy with state vector ``x_t = (k_{t-1}, a_t)``:

```math
\max_{\{c_t, k_t\}_{t=0}^\infty} \; \mathbb{E}_0 \sum_{t=0}^{\infty} \beta^t \log(c_t) \quad \text{s.t.} \quad c_t + k_t = e^{a_t} k_{t-1}^\alpha + (1 - \delta) k_{t-1}, \quad a_t = \rho a_{t-1} + \varepsilon_t
```

where:
- ``\beta = 0.99`` is the quarterly subjective discount factor,
- ``\alpha = 0.36`` is the capital income share and ``\delta = 0.025`` is quarterly capital depreciation,
- ``\rho = 0.95`` and ``\sigma = 0.007`` govern persistence and volatility of log total factor productivity ``a_t``.

Policy Function Iteration (Coleman time iteration) [coleman1990](@cite) takes tomorrow's decision rule ``y^{(m)}(\cdot)`` as given and solves the automatically synthesized Euler system for today's policy ``y^{(m+1)}(x_j)`` independently at each collocation node:

```math
F\!\left(y^{(m+1)}(x_j),\, x_j,\, \mathbb{E}_t\!\left[y^{(m)}\!\big(x'(x_j, \varepsilon')\big)\right],\, 0;\, \theta\right) = 0 \qquad (j = 1, \dots, n_b)
```

where:
- ``y^{(m)}`` is the period-``m`` Chebyshev policy approximation on a tensor or Smolyak grid,
- ``x'(x_j, \varepsilon')`` is the next-period state law determined by `next_state` (`:nonlinear`, `:linear`, or `:policy`),
- ``F(\cdot) = 0`` is solved locally at each node ``x_j`` via a small ``n \times n`` nonlinear root finder before projecting ``\{y^{(m+1)}(x_j)\}`` back onto the Chebyshev basis.

Bellman Value Function Iteration [howard1960, stokey_lucas_prescott1989](@cite) solves the recursive functional equation directly for the value function ``V(x)`` and optimal control policy ``a^*(x)``:

```math
V(x) = \max_{a \in \mathcal{A}(x)} \left\{ u(x, a) + \beta \, \mathbb{E}_t\!\left[V\!\big(x'(x, a, \varepsilon')\big)\right] \right\}
```

where:
- ``u(x, a)`` is the flow utility compiled from `@objective flow=...` into a zero-`eval` `TapeKernel` (or supplied via `utility=`),
- ``\beta \in (0, 1)`` is the discount factor extracted from `@objective discount=...` (or supplied via `beta=`),
- ``\mathcal{A}(x)`` is the feasible control box for choice vector ``a`` (tightened by any box `VariableBound` entries in `@constraints`),
- ``V(x)`` is the fixed-point Bellman value function stored in `value_fn` and `value_coefficients` and queried via `evaluate_value`.

## Empirical Usage

### Anderson-Accelerated Time Iteration

On models where simultaneous collocation Newton is sensitive to initial guesses, `pfi_solver` contracts steadily from the linearized starting rule. Setting `anderson_m=3` enables Type-II Anderson acceleration [walker_ni2011](@cite), blending the last three Chebyshev coefficient residuals to cut iteration counts substantially without forming a global Jacobian:

```@example ddp
girf_pfi = irf(pfi, 10; n_draws=30)
report(girf_pfi)
```

### Declarative Bellman Optimization

!!! important "VFI lowers from `@optimize`, not `@constraints`"
    `vfi_solver` and `solve(econ; method=:vfi)` construct the Bellman problem from **`@optimize`** metadata (`@objective discount=... flow=...`, `@choose ...`, `@subject_to ...`): the discount factor, zero-`eval` reward kernel, control list, and direct non-FOC state transition all lower automatically while the symbolic FOC compiler supplies Euler equations for `steady_state`, perturbation, and `pfi_solver`. Calling `vfi_solver` on an Euler-only `@model` without `@optimize` (or explicit `utility=` and `beta=` keywords) throws an `ArgumentError` directing you to `pfi_solver`.

With `howard_steps=15`, each Bellman maximization sweep is followed by 15 fixed-policy value evaluations [howard1960](@cite), dramatically speeding convergence at the quarterly discount factor ``\beta = 0.99``. The unified `ProjectionSolution` stores both the Chebyshev policy surface (`irf`, `simulate`, `evaluate_policy`) and the Bellman value surface (`evaluate_value`):

```@example ddp
girf_vfi = irf(vfi, 10; n_draws=30)
report(girf_vfi)
```

### Cross-Method Policy Verification

Because both `pfi` and `vfi` solve the exact same calibrated quarterly economy, reporting both unified `ProjectionSolution` objects side by side confirms consistent convergence, residual norms, and Euler accuracy between Euler-based time iteration and Bellman optimization. Note the state-timing convention recorded in `sol.state_timing`: `Projection` and `PFI` represent policies on **pre-shock** states (`state_timing === :pre_shock`, where endogenous states enter as ``k_{t-1}`` and exogenous states enter before the current innovation), whereas Bellman `VFI` solves the decision rule on **post-shock** states (`state_timing === :post_shock`, where the current exogenous shock has already realized). Pass `timing=:pre_shock` to `evaluate_policy(vfi, x_ss; timing=:pre_shock)` to integrate over the current-period shock distribution and compare pointwise against `evaluate_policy(pfi, x_ss)` on the same state vector `x_ss = ss_rbc.values[pfi.state_indices]`:

```@example ddp
report(pfi)
report(vfi)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `degree` | `Int` | `5` | Chebyshev polynomial degree per state (PFI grid and VFI policy export) |
| `grid` | `Symbol` | `:auto` | Grid family: `:auto` (`:tensor` for ``n_x \le 4`` in PFI and ``n_x \le 3`` in VFI, `:smolyak` otherwise), `:tensor`, or `:smolyak` |
| `smolyak_mu` | `Union{Integer,AbstractVector{<:Integer}}` | `3` (`pfi_solver`), `2` (`vfi_solver`) | Isotropic or anisotropic Smolyak approximation level |
| `quadrature` | `Symbol` | `:auto` | Shock integration rule (`:auto`, `:gauss_hermite`, `:monomial`) |
| `n_quad` | `Int` | `5` | Gauss–Hermite nodes per shock dimension |
| `scale` | `Real` | `3.0` | Half-width of state approximation box in first-order Lyapunov standard deviations |
| `damping` | `Real` | `1.0` | Relaxation weight on policy or value updates (`(0, 1]`) |
| `anderson_m` | `Int` | `0` | Safeguarded Type-II Anderson acceleration history depth (`0` = disabled) |
| `howard_steps` | `Int` | `0` (`pfi_solver`), `20` (`vfi_solver`) | Inner fixed-policy evaluation steps per outer iteration |
| `next_state` | `Symbol` | `:nonlinear` (`pfi_solver`), `:auto` (`vfi_solver`) | State transition map: `:nonlinear`, `:linear`, `:policy` (`pfi_solver`); `:auto`, `:linear`, `:residual` (`vfi_solver`) |
| `n_grid` | `Int` | `12` | Uniform tensor grid points per state in `vfi_solver` |
| `n_choice` | `Int` | `41` | Grid search points on the 1-D control box under `optimizer=:grid1d` |
| `optimizer` | `Symbol` | `:auto` | Bellman maximizer in `vfi_solver`: `:auto`, `:grid1d`, `:fminbox_nm`, or `:fminbox_lbfgs` |
| `max_iter` | `Int` | `500` | Maximum outer time-iteration or Bellman-iteration steps |
| `tol` | `Real` | `1e-8` | Sup-norm fixed-point convergence tolerance |
| `allow_indeterminate` | `Bool` | `false` | Bypass first-order Blanchard–Kahn determinacy guard during setup |
| `threaded` | `Bool` | `true` | Parallelize per-node root finding and Bellman maximizations across threads |
| `verbose` | `Bool` | `false` | Print per-iteration convergence residuals |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `ProjectionSolution{T}` | `coefficients::Matrix{T}`, `state_bounds::Matrix{T}`, `grid_type::Symbol`, `degree::Int`, `collocation_nodes::Matrix{T}`, `residual_norm::T`, `n_basis::Int`, `multi_indices::Matrix{Int}`, `quadrature::Symbol`, `impact::Matrix{T}`, `steady_state::Vector{T}`, `state_indices`, `control_indices`, `converged::Bool`, `iterations::Int`, `method::Symbol`, `euler_error::T`, `value_fn::Matrix{T}`, `value_coefficients::Vector{T}`, `state_timing::Symbol` | `report`, `evaluate_policy`, `evaluate_value`, `physical_nodes`, `max_euler_error`, `irf`, `simulate`, `nvars`, `nstates`, `ncontrols`, `nshocks`, `is_determined`, `is_stable` |

## Methodology

### Type-II Anderson Mixing

In `pfi_solver`, setting `anderson_m = m > 0` stores the most recent ``m`` coefficient iterates and residuals ``r_k = g(c_k) - c_k`` and solves the constrained least-squares problem ``\min_\alpha \|\sum_i \alpha_i r_i\|_2^2`` subject to ``\sum_i \alpha_i = 1`` via thin QR factorization [walker_ni2011](@cite). The mixed update achieves superlinear local contraction at negligible linear-algebra cost.

### Howard Policy Improvement

Plain Bellman contraction converges linearly at rate ``\beta`` [stokey_lucas_prescott1989](@cite), which is slow at quarterly calibration ``\beta = 0.99``. Interleaving `howard_steps` fixed-policy value updates between maximizations approximates Newton iteration on the Bellman operator and accelerates convergence sharply [howard1960](@cite).

### Smooth Cubic B-Spline and Smolyak Value Interpolation

For ``n_x \le 3``, `grid=:tensor` pairs uniform grids with separable ``C^2`` not-a-knot cubic B-spline value interpolation and 1-D grid/Brent or box-constrained optimization (`:fminbox_nm`, `:fminbox_lbfgs`), solving static FOC/multiplier equations directly during policy export. For ``n_x \ge 4``, `grid=:smolyak` automatically switches to sparse Smolyak Chebyshev value interpolation to control exponential state-grid growth.

### Error Diagnostics

- **`ArgumentError`**: raised when `vfi_solver` is invoked on an `@model` lacking `@optimize` metadata and explicit `utility`/`beta` arguments, when `next_state` or `optimizer` is invalid, or when `damping` lies outside `(0, 1]`.
- **`SpecificationError`**: raised if an `@optimize` block omits `@objective` or `@choose`, or references undeclared variables.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Spectral Projection Solvers](@ref spectral_projection), [Macro Modeling Language](@ref dsl_overview), [Occasionally Binding Constraints](@ref occbin), [Deterministic Perfect Foresight](@ref perfect_foresight), [Structural Macroeconomics API](@ref api_structural).
