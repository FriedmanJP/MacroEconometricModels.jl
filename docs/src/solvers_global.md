# [Global, Constrained & Perfect-Foresight Solvers](@id solvers_global)

Global nonlinear, regime-switching, and deterministic boundary-value solvers relax the local smoothness and unconstrained assumptions of perturbation methods. This page covers Chebyshev and anisotropic/adaptive Smolyak collocation (`:projection`), Policy Function Iteration with Anderson acceleration (`:pfi`), Bellman Value Function Iteration driven by `@optimize` metadata (`:vfi`), occasionally binding constraints via piecewise-linear OccBin (`@constraints` + `occbin_solve`, `irf`), and deterministic nonlinear transition paths (`transition`, `:perfect_foresight`) via block-tridiagonal sparse Newton and built-in `MadNLPCore` `UmfpackSolver`.

```@setup solv_glob
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(2026)

rbc_glob = @model GlobalRBC begin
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
        :euler => 1 / c[t] = β * (1 / c[t + 1]) * (α * exp(a[t + 1]) * k[t]^(α - 1) + 1 - δ)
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

nk_zlb = @model GlobalNKZLB begin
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
# Global Chebyshev / Smolyak projection, PFI, and Bellman VFI
proj = solve(econ::Economy; method=:projection, degree=5, grid=:auto, smolyak_mu=3,
             adaptive=false, euler_tol=1e-6, kwargs...)
proj = collocation_solver(econ::Economy; ss=nothing, degree=5, grid=:auto,
                          smolyak_mu=3, quadrature=:auto, n_quad=5, scale=3.0,
                          tol=1e-8, max_iter=100, adaptive=false, kwargs...)
pfi  = pfi_solver(econ::Economy; ss=nothing, degree=5, grid=:auto, smolyak_mu=3,
                  damping=1.0, anderson_m=0, howard_steps=0, next_state=:linear, kwargs...)
vfi  = vfi_solver(econ::Economy; ss=nothing, utility=nothing, beta=nothing,
                  controls=nothing, transition=nothing, n_grid=12, grid=:auto,
                  smolyak_mu=2, optimizer=:auto, howard_steps=20, kwargs...)

# Typed solver dispatch on Economy
sol  = solve(econ, Projection(; degree=5, max_iter=500, tol=1e-8); kwargs...)
sol  = solve(econ, PFI(; degree=5, damping=1.0, max_iter=500, tol=1e-8); kwargs...)
sol  = solve(econ, VFI(; max_iter=500, tol=1e-8, howard_steps=20); kwargs...)

# Global policy/value evaluation and accuracy diagnostics
y_x  = evaluate_policy(sol::ProjectionSolution, x_state)
v_x  = evaluate_value(vfi::ProjectionSolution, x_state)
pts  = physical_nodes(sol::ProjectionSolution)
err  = max_euler_error(sol::ProjectionSolution; n_test=1000, rng=Random.default_rng())

# Occasionally binding constraints (OccBin)
ob   = occbin_solve(econ::Economy, shock_path; ss=nothing, n_periods=size(shock_path, 1), max_iter=100)
ob   = occbin_solve(econ::Economy, constraint; shock_path, n_periods, max_iter=100, curb_retrench=false)
oirf = irf(ob::OccBinSolution, horizon; shock=1, shock_size=1.0, max_iter=100)
oirf = occbin_irf(econ::Economy, constraint, shock, horizon; shock_size=1.0, max_iter=100)

# Deterministic perfect foresight & constrained transitions
pf   = transition(econ::Economy, shock_path; ss=nothing, n_periods=size(shock_path, 1), solver=nothing, kwargs...)
pf   = perfect_foresight(econ::Economy; n_periods=100, shock_path=nothing,
                         max_iter=100, tol=1e-8, constraints=nothing,
                         solver=nothing, sparsity=:auto)
```

## Quick Start

Solve the nonlinear stochastic growth economy globally via Chebyshev collocation and report its convergence and maximum Euler error:

```@example solv_glob
proj = collocation_solver(rbc_glob; degree=4, grid=:tensor, n_quad=3)
report(proj)
```

Solve the `@optimize`-declared RBC economy via Bellman Value Function Iteration (`:vfi`), automatically extracting its discount factor, zero-`eval` reward kernel, controls, and non-FOC state transition:

```@example solv_glob
vfi = solve(rbc_opt; ss=ss_opt, method=:vfi, degree=3, n_grid=4, n_quad=3,
            n_choice=9, howard_steps=10, max_iter=30, tol=1e-3)
x_ss_opt = ss_opt.values[vfi.state_indices]
(converged = vfi.converged, V_ss = round(evaluate_value(vfi, x_ss_opt); digits=3),
 C_pol = round(evaluate_policy(vfi, x_ss_opt)[1]; digits=4),
 C_ss = round(ss_opt.original[1]; digits=4))
```

Enforce the zero lower bound declared in `@constraints` under a large negative demand shock using both piecewise-linear `occbin_solve` and deterministic `transition`:

```@example solv_glob
sh_zlb = zeros(50, 1)
sh_zlb[1, 1] = -3.0
ob = occbin_solve(nk_zlb, sh_zlb)
report(ob)
```

## Specification & Usage

### Chebyshev & Anisotropic Smolyak Projection

Global collocation approximates the equilibrium policy function ``\hat{y}(x)`` as a weighted sum of multivariate Chebyshev polynomials over an affine rescaling of the state box ``\prod_{d=1}^{n_x} [a_d, b_d]`` to ``[-1, 1]^{n_x}`` [judd1992](@cite), [judd1998](@cite). To mitigate the curse of dimensionality for ``n_x \ge 3``, `grid=:smolyak` builds a sparse unisolvent Clenshaw–Curtis grid governed by the isotropic (``\mu \in \mathbb{N}_0``) or anisotropic Gerstner–Griebel (``\mu \in \mathbb{N}_0^{n_x}``) level rule [judd_maliar_maliar_valero2014](@cite):

```math
\hat{y}(x) = \bar{y} + \sum_{k=1}^{n_b} c_k \prod_{d=1}^{n_x} T_{\alpha_{k,d}}\!\left(\frac{2(x_d - a_d)}{b_d - a_d} - 1\right), \qquad \sum_{d=1}^{n_x} \frac{l_d}{\mu_d} \le 1
```

where:
- ``\bar{y}`` is the deterministic steady state and ``c_k \in \mathbb{R}^n`` are the Chebyshev policy coefficients stored in `coefficients`
- ``T_{\alpha_{k,d}}`` is the univariate Chebyshev polynomial of degree ``\alpha_{k,d}`` from `multi_indices`
- ``[a_d, b_d]`` are the physical state domain bounds (``\bar{x}_d \pm \text{scale}\cdot\sigma_{x_d}``) stored in `state_bounds`
- ``l_d \in \mathbb{N}_0`` is the one-dimensional Clenshaw–Curtis level in state ``d`` (``1`` midpoint at ``l_d=0``, ``2^{l_d}+1`` nested extrema for ``l_d \ge 1``) and ``\mu_d`` is the per-dimension approximation budget (`smolyak_mu`)

Setting `adaptive=true` grows the downward-closed Smolyak level set one admissible neighbor block at a time, scoring candidates by the maximum Euler residual at their newly introduced nodes and warm-starting Newton by exact zero-padding of prior coefficients.

```@example solv_glob
smol_aniso = collocation_solver(rbc_glob; grid=:smolyak, smolyak_mu=[2, 1], n_quad=3)
smol_adapt = collocation_solver(rbc_glob; grid=:smolyak, smolyak_mu=1, n_quad=3,
                                adaptive=true, euler_tol=1e-3, max_refinements=3,
                                n_euler_test=80, rng=rng)
(tensor_err = round(max_euler_error(proj; n_test=100, rng=rng); sigdigits=3),
 aniso_nodes = size(smol_aniso.collocation_nodes, 1),
 aniso_levels = vec(maximum(smol_aniso.smolyak_levels; dims=1)),
 adapt_nodes = size(smol_adapt.collocation_nodes, 1),
 adapt_refinements = smol_adapt.refinements,
 adapt_err = round(smol_adapt.euler_error; sigdigits=3))
```

Anisotropic `smolyak_mu=[2, 1]` concentrates polynomial resolution along capital while keeping the exogenous productivity dimension lean, whereas `adaptive=true` automatically discovers which state directions require refinement until `euler_error <= euler_tol` or the `max_nodes` budget is reached.

### Policy Function Iteration & Bellman Value Function Iteration

When simultaneous collocation Newton is sensitive to initial guesses, time iteration (`:pfi`) [coleman1990](@cite) updates the policy function sequentially at every grid node while Bellman Value Function Iteration (`:vfi`) [howard1960](@cite) solves the recursive dynamic program directly:

```math
F\!\left(y^{(m+1)}(x),\, x,\, \mathbb{E}_t\!\left[y^{(m)}\!\big(x'(x,\varepsilon')\big)\right],\, 0,\, \theta\right) = 0, \qquad V(x) = \max_{a \in \mathcal{A}(x)} \left\{ u(x, a) + \beta\, \mathbb{E}_t\!\left[V\!\big(x'(x, a, \varepsilon')\big)\right] \right\}
```

where:
- ``y^{(m)}`` is the period-``m`` policy iterate represented on the Chebyshev or Smolyak grid
- ``x'(x, \varepsilon')`` is the next-period state map (`next_state=:linear`, `:policy`, or `:nonlinear` in `pfi_solver`)
- ``u(x, a)`` is the flow utility, ``\beta \in (0, 1)`` is the discount factor, and ``\mathcal{A}(x)`` is the feasible control box for choice vector ``a``
- ``V(x)`` is the Bellman value function stored in `value_fn` and `value_coefficients` (queried via `evaluate_value`)

!!! important "VFI uses `@optimize`, NOT `@constraints`"
    `vfi_solver` and `solve(econ; method=:vfi)` construct the Bellman problem from **`@optimize`** metadata (`@objective discount=... flow=...`, `@choose ...`, `@subject_to ...`): the discount factor, zero-`eval` `TapeKernel` reward function, control list, and direct non-FOC state transition all lower from `@optimize`. Equilibrium constraints declared in **`@constraints`** govern OccBin, constrained steady states, and constrained perfect foresight (at most supplying box `VariableBound`s to tighten `control_bounds`). Calling `vfi_solver` on an Euler-only `@model` without `@optimize` (or explicit `utility=` and `beta=` keywords) throws an `ArgumentError` directing you to `pfi_solver`.

`pfi_solver` accelerates slow fixed-point contractions via Type-II Anderson mixing (`anderson_m > 0`), optional inner Coleman–Howard passes (`howard_steps`), and policy damping (`damping < 1`). `vfi_solver` supports both uniform tensor grids with multilinear value interpolation (`grid=:tensor`, default for ``n_x \le 3``) and sparse Smolyak Chebyshev value interpolation (`grid=:smolyak`, default for ``n_x \ge 4``), paired with Howard policy evaluation (`howard_steps=20`) and multi-control box optimizers (`:grid1d`, `:fminbox_nm`, `:fminbox_lbfgs`).

```@example solv_glob
ss_g = steady_state(rbc_glob)
pfi_and = pfi_solver(rbc_glob; ss=ss_g, degree=3, n_quad=3, damping=0.7,
                     anderson_m=3, tol=1e-5, max_iter=200)
x_ss_g = ss_g.values[pfi_and.state_indices]
(pfi_converged = pfi_and.converged, pfi_iters = pfi_and.iterations,
 pfi_c_ss = round(evaluate_policy(pfi_and, x_ss_g)[1]; digits=4),
 true_c_ss = round(ss_g.original[1]; digits=4),
 vfi_nodes = size(physical_nodes(vfi), 1))
```

Anderson mixing (`anderson_m=3`) accelerates PFI convergence on the nonlinear growth model, converging in under 50 iterations and matching the steady-state consumption level closely (with the small residual gap reflecting precautionary curvature on a degree-3 grid). Meanwhile, `vfi_solver` returns the same `ProjectionSolution` container populated with `value_fn` and `value_coefficients` for direct welfare evaluation via `evaluate_value`.

### Occasionally Binding Constraints (OccBin) & Perfect Foresight

Two complementary workflows enforce inequality constraints and nonlinear transition paths directly from unified `@constraints` declarations—piecewise-linear OccBin [guerrieri_iacoviello2015](@cite) and fully nonlinear stacked perfect foresight:

```math
A_r \hat{y}_{t-1} + B_r \hat{y}_t + C_r \mathbb{E}_t[\hat{y}_{t+1}] + D_r \varepsilon_t + d_r = 0, \qquad F\!\left(y_t, y_{t-1}, y_{t+1}, \varepsilon_t, \theta\right) = 0 \quad (t = 1, \dots, T)
```

where:
- ``(A_r, B_r, C_r, D_r, d_r)`` are the linearized OccBin regime matrices and steady-state residual offset for regime ``r \in \{\text{slack}, \text{binding}\}`` (four regimes for two simultaneous constraints)
- ``F(y_t, y_{t-1}, y_{t+1}, \varepsilon_t, \theta) = 0`` is the stacked ``T n \times T n`` nonlinear two-point boundary-value system with ``y_0 = \bar{y}`` and ``y_{T+1} = \bar{y}``

Declaring a complementarity rule `:zlb => (i_nom[t] >= i_min) ⟂ :taylor` inside `@constraints` automatically binds the defining equation `:taylor` in `occbin_solve(econ, shock_path)` (supporting one or two constraints, optional `curb_retrench=true` damping, and automatic horizon extension up to 2,000 periods when a constraint binds at ``T``). The exact same `Economy` runs in `transition(econ, shock_path)` (`perfect_foresight`), which uses the built-in pure-Julia damped Newton solver with an ``O(T n^3)`` block-tridiagonal Thomas factorization, automatically escalates to semismooth min-map projected Newton on binding box bounds, and routes general nonlinear inequalities (`b[t] <= m * k[t]`) through the built-in GPL-compatible `MadNLPCore` interior-point solver with SuiteSparse `MadNLPCore.UmfpackSolver` (zero optional weak dependencies required).

```@example solv_glob
oirf = irf(ob, 25; shock=:ε_d, shock_size=-3.0)
pf_zlb = transition(nk_zlb, sh_zlb)
report(oirf)
```

```@example solv_glob
(ob_binding = sum(ob.regime_history[:, 1]),
 ob_min_i = round(minimum(ob.piecewise_path[:, 3]); digits=4),
 pf_zlb_converged = pf_zlb.converged,
 pf_zlb_min_i = round(minimum(pf_zlb.path[:, 3]); digits=4),
 linear_min_i = round(minimum(ob.linear_path[:, 3]); digits=4))
```

Under the negative demand shock, the unconstrained linear policy rate drops well below `i_min = -0.01`, whereas both OccBin and projected-Newton perfect foresight respect the floor throughout the binding spell. For models carrying nonlinear inequalities alongside box bounds, pass `solver=:madnlp` (or let `_select_solver` auto-select `MadNLPCore` with SuiteSparse `UmfpackSolver` and exact `ForwardDiff` block-tridiagonal Jacobians and block-pentadiagonal Lagrangian Hessians):

```julia
con_econ = @model CollateralPF begin
    @parameters ρ = 0.8 m = 0.5 D_max = 2.0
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
pf_mad = transition(con_econ, zeros(40, 1); ss=ss_con, solver=:madnlp)
plot_result(ob)
plot_result(oirf)
```

![OccBin piecewise-linear solution path](assets/plots/occbin_solution.svg)
![OccBin piecewise-linear solution path (dark)](assets/plots/occbin_solution_dark.svg)

![OccBin linear vs. piecewise-linear impulse response](assets/plots/occbin_irf.svg)
![OccBin linear vs. piecewise-linear impulse response (dark)](assets/plots/occbin_irf_dark.svg)

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `degree` | `Int` | `5` | Chebyshev polynomial degree per state (tensor grids; VFI policy export) |
| `grid` | `Symbol` | `:auto` | Grid family: `:auto` (`:tensor` for small ``n_x``, `:smolyak` otherwise), `:tensor`, or `:smolyak` |
| `smolyak_mu` | `Union{Integer,AbstractVector{<:Integer}}` | `3` (`:projection`/`:pfi`), `2` (`:vfi`) | Scalar isotropic level ``\|l\|_1 \le \mu`` or length-``n_x`` anisotropic vector ``\sum l_d/\mu_d \le 1`` |
| `quadrature` | `Symbol` | `:auto` | Expectation quadrature: `:auto` (`:gauss_hermite` for ``n_\varepsilon \le 2``, `:monomial` otherwise), `:gauss_hermite`, `:monomial` |
| `n_quad` | `Int` | `5` | Gauss–Hermite nodes per shock dimension |
| `scale` | `Real` | `3.0` | Half-width of state approximation domain in Lyapunov standard deviations (``\bar{x} \pm \text{scale}\cdot\sigma``) |
| `adaptive` | `Bool` | `false` | Enable dimension-adaptive Smolyak refinement in `collocation_solver` |
| `euler_tol` | `Real` | `1e-6` | Target maximum Euler residual for adaptive Smolyak refinement |
| `max_nodes` | `Int` | `1000` | Node budget cap during adaptive Smolyak refinement |
| `max_refinements` | `Int` | `10` | Maximum adaptive refinement rounds |
| `n_euler_test` | `Int` | `200` | Random interior test points used to evaluate adaptive Euler accuracy |
| `damping` | `Real` | `1.0` | Relaxation weight in `pfi_solver` and `vfi_solver` (`1.0` = undamped) |
| `anderson_m` | `Int` | `0` | Type-II Anderson acceleration history depth in `pfi_solver` (`0` = disabled) |
| `howard_steps` | `Int` | `0` (`:pfi`), `20` (`:vfi`) | Inner policy-evaluation / Euler-update steps per outer iteration |
| `next_state` | `Symbol` | `:linear` (`:pfi`), `:auto` (`:vfi`) | State transition rule: `:linear`, `:policy`, `:nonlinear` (`:pfi`); `:auto`, `:residual`, `:linear` (`:vfi`) |
| `n_grid` | `Int` | `12` | Uniform tensor grid points per state in `vfi_solver` |
| `n_choice` | `Int` | `41` | Line-search points on the 1-D control box in `vfi_solver` (`:grid1d`) |
| `optimizer` | `Symbol` | `:auto` | VFI Bellman maximizer: `:auto` (`:grid1d` for 1 control, `:fminbox_nm` for multi-control), `:grid1d`, `:fminbox_nm`, `:fminbox_lbfgs` |
| `curb_retrench` | `Bool` | `false` | Limit two-constraint OccBin relaxation to one period per iteration to prevent cycling |
| `n_periods` | `Int` | `100` (`perfect_foresight`) | Transition horizon ``T`` (defaults to `size(shock_path, 1)` in `transition` and `occbin_solve`) |
| `solver` | `Union{Nothing,Symbol}` | `nothing` | Constrained backend: `:native` (damped/projected Newton), `:madnlp` (`MadNLPCore` `UmfpackSolver`, default for nonlinear inequalities), `:nlopt`, `:optim`, or optional extensions `:nonlinearsolve`, `:ipopt`, `:path` |
| `sparsity` | `Symbol` | `:auto` | Jacobian sparsity mode in `perfect_foresight`: `:auto` (colored block-tridiagonal) or `:dense` |
| `tol` | `Real` | `1e-8` | Residual or sup-norm convergence tolerance |
| `max_iter` | `Int` | `100` (`:projection`/`occbin`/`perfect_foresight`), `500` (`:pfi`/`:vfi`) | Maximum solver iterations |
| `threaded` | `Bool` | `true` | Parallelize per-node Jacobian, Euler, and Bellman evaluations across threads |

## Stored Results

| Type | Key Fields | Accessors & Reporting |
|---|---|---|
| `ProjectionSolution{T}` | `coefficients::Matrix{T}`, `state_bounds::Matrix{T}`, `grid_type::Symbol`, `degree::Int`, `collocation_nodes::Matrix{T}` (on ``[-1,1]``), `residual_norm::T`, `n_basis::Int`, `multi_indices::Matrix{Int}`, `quadrature::Symbol`, `impact::Matrix{T}`, `steady_state::Vector{T}`, `state_indices`, `control_indices`, `converged::Bool`, `iterations::Int`, `method::Symbol`, `euler_error::T`, `smolyak_levels::Matrix{Int}`, `refinements::Int`, `value_fn::Matrix{T}`, `value_coefficients::Vector{T}` | `report`, `evaluate_policy`, `evaluate_value`, `physical_nodes`, `max_euler_error`, `irf` (GIRF), `simulate`, `nvars`, `nstates`, `ncontrols`, `nshocks`, `is_determined`, `is_stable` |
| `OccBinSolution{T}` | `linear_path::Matrix{T}`, `piecewise_path::Matrix{T}`, `steady_state::Vector{T}`, `regime_history::Matrix{Int}`, `converged::Bool`, `iterations::Int`, `varnames::Vector{String}`, `constraints::Vector{OccBinConstraint{T}}` | `report`, `irf(ob, H; shock=..., shock_size=...)` |
| `OccBinIRF{T}` | `linear::Matrix{T}`, `piecewise::Matrix{T}`, `regime_history::Matrix{Int}`, `varnames::Vector{String}`, `shock_name::String` | `report` |
| `PerfectForesightPath{T}` | `path::Matrix{T}` (levels), `deviations::Matrix{T}`, `converged::Bool`, `iterations::Int`, `spec` | `report` |
| `VariableBound{T}` / `NonlinearConstraint{T,F}` | `var_name::Symbol`, `lower`, `upper` (`VariableBound`); `fn::F`, `label::String` (`NonlinearConstraint`) | Constructed via `variable_bound` and `nonlinear_constraint` or lowered automatically from `@constraints` |

## Methods & Formulas

### Collocation, Smolyak Unisolvence & Anderson Acceleration

Smolyak grids generate both collocation nodes and polynomial multi-indices from the same downward-closed level set ``\mathcal{L}``, guaranteeing unisolvence of the Chebyshev basis matrix. Gauss–Hermite quadrature integrates shocks exactly up to polynomial degree ``2 n_q - 1`` for ``n_\varepsilon \le 2``, while Judd–Maliar–Maliar monomial rules scale linearly as ``2 n_\varepsilon + 1`` nodes in higher shock dimensions. In `pfi_solver`, `anderson_m > 0` solves the constrained least-squares mixing problem ``\min_\alpha \|\sum_i \alpha_i r_i\|_2^2`` subject to ``\sum_i \alpha_i = 1`` over the last ``m`` coefficient residuals to accelerate contraction without forming a global Jacobian.

### OccBin Backward Recursion & Constrained Perfect-Foresight Backends

Given a candidate violation indicator sequence with last binding period ``T_{\max}``, OccBin iterates backward from the unconstrained decision rule ``P_{T_{\max}+1} = P`` using ``P_t = -(B_t + C_t P_{t+1})^{-1} A_t`` and ``D_t = -(B_t + C_t P_{t+1})^{-1}(D_t^{\text{sh}} \varepsilon_t + d_t + C_t D_{t+1})``, simulates forward, and updates the violation schedule until fixed-point convergence.

In `transition` and `perfect_foresight`, unconstrained paths solve the ``T n \times T n`` stacked system by damped Newton with an ``O(T n^3)`` block-tridiagonal Thomas factorization (sparse CSC LU fallback). When box bounds bind, the solver escalates automatically to semismooth min-map projected Newton, replacing active-set rows identified by ``x_j - F_j`` with identity rows so complementarity holds without stalling. When nonlinear inequalities are present, `_select_solver` routes automatically to `solver=:madnlp`, wrapping the problem directly as a sparse `NLPModels.AbstractNLPModel` with exact `ForwardDiff` block-tridiagonal Jacobians and block-pentadiagonal Lagrangian Hessians solved by `MadNLPCore.UmfpackSolver`.

### Typed Error Diagnostics

- `ConvergenceError`: thrown by OccBin if backward iteration diverges (``\max|P_t| > 10^{10}``), signaling an indeterminate alternative regime or excessive shock magnitude.
- `SpecificationError`: thrown by `occbin_solve(econ, shock_path)` when `@constraints` contains no complementarity or box constraint, or when `@optimize` omits `@objective` or `@choose`.
- `ArgumentError`: thrown when calling `vfi_solver` without `@optimize` or explicit `utility`/`beta` (pointing to `pfi_solver`), when `adaptive=true` is paired with `grid=:tensor`, or when requesting an unloaded optional weak dependency (`:ipopt`, `:path`, `:nonlinearsolve`).

## References

- [coleman1990](@cite)
- [guerrieri_iacoviello2015](@cite)
- [howard1960](@cite)
- [judd1992](@cite)
- [judd1998](@cite)
- [judd_maliar_maliar_valero2014](@cite)

**See also:** [DSL & Model Specification](@ref dsl_overview), [Perturbation & Linear Solvers](@ref solvers_perturbation), [Heterogeneous-Agent Models](@ref heterogeneous_agents), [OLG & Continuous-Time Models](@ref olg_continuous_time), [Structural Estimation & Bayesian DSGE](@ref structural_estimation), [Migration Guide (v2.0)](@ref dsge_migration_v2).
