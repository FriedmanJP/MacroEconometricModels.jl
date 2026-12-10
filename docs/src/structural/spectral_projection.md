# [Spectral Projection Solvers](@id spectral_projection)

Spectral projection solves nonlinear dynamic stochastic general equilibrium models globally across a bounded state domain using multivariate Chebyshev polynomial collocation. **MacroEconometricModels.jl** implements both full tensor-product Chebyshev grids and isotropic, anisotropic, and dimension-adaptive Gerstner–Griebel Smolyak sparse grids (`collocation_solver`, `Projection`), integrated against Gauss–Hermite or monomial quadrature and evaluated via exact post-solution Euler-equation accuracy diagnostics (`max_euler_error`).

```@setup spec_proj
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(2026)

rbc_glob = @model SpectralRBC begin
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
```

## Syntax

```julia
# Global Chebyshev tensor and Smolyak collocation
proj = solve(econ::Economy; method=:projection, degree=5, grid=:auto, smolyak_mu=3,
             adaptive=false, euler_tol=1e-6, kwargs...)
proj = solve(econ::Economy, Projection(; degree=5, max_iter=500, tol=1e-8); kwargs...)
proj = collocation_solver(econ::Economy; ss=nothing, degree=5, grid=:auto,
                          smolyak_mu=3, quadrature=:auto, n_quad=5, scale=3.0,
                          tol=1e-8, max_iter=100, threaded=true, verbose=false,
                          initial_coeffs=nothing, adaptive=false, euler_tol=1e-6,
                          max_nodes=1000, max_refinements=10, n_euler_test=200,
                          rng=Random.default_rng(), seed=nothing)

# Policy evaluation, physical collocation nodes, and Euler accuracy
y_x  = evaluate_policy(proj::ProjectionSolution, x_state)
pts  = physical_nodes(proj::ProjectionSolution)
err  = max_euler_error(proj::ProjectionSolution; n_test=1000,
                       rng=Random.default_rng(), seed=nothing)
gir  = irf(proj::ProjectionSolution, horizon; n_draws=200, shock_size=1.0)
sim  = simulate(proj::ProjectionSolution, T_periods; rng=Random.default_rng())
```

## Quick Start

Solve the nonlinear stochastic neoclassical growth model globally on a tensor Chebyshev grid and report convergence and Euler accuracy:

```@example spec_proj
proj = collocation_solver(rbc_glob; degree=4, grid=:tensor, n_quad=3)
report(proj)
```

Solve the identical model on an anisotropic Smolyak sparse grid that concentrates polynomial order along capital while keeping the exogenous productivity dimension lean:

```@example spec_proj
smol_aniso = collocation_solver(rbc_glob; grid=:smolyak, smolyak_mu=[2, 1], n_quad=3)
report(smol_aniso)
```

## Model Specification

Global spectral collocation approximates the equilibrium policy vector ``\hat{y}(x) \in \mathbb{R}^n`` over the bounded state hyper-rectangle ``\mathcal{X} = \prod_{d=1}^{n_x} [a_d, b_d]`` by an affine mapping to ``[-1, 1]^{n_x}`` and a multivariate Chebyshev expansion [judd1992, judd1998](@cite):

```math
\hat{y}(x) = \bar{y} + \sum_{k=1}^{n_b} c_k \prod_{d=1}^{n_x} T_{\alpha_{k,d}}\!\left(\frac{2(x_d - a_d)}{b_d - a_d} - 1\right), \qquad \sum_{d=1}^{n_x} \frac{l_d}{\mu_d} \le 1
```

where:
- ``\bar{y} \in \mathbb{R}^n`` is the deterministic steady state and ``c_k \in \mathbb{R}^n`` are the Chebyshev policy coefficients stored in `coefficients`,
- ``T_{\alpha_{k,d}}(\xi) = \cos(\alpha_{k,d}\arccos \xi)`` is the univariate Chebyshev polynomial of degree ``\alpha_{k,d}`` indexed by `multi_indices`,
- ``[a_d, b_d]`` are the physical domain bounds (``\bar{x}_d \pm \text{scale}\cdot\sigma_{x_d}``) stored in `state_bounds`,
- ``l_d \in \mathbb{N}_0`` is the one-dimensional nested Clenshaw–Curtis level in state ``d`` (``1`` midpoint at ``l_d = 0``, ``2^{l_d} + 1`` extrema for ``l_d \ge 1``) and ``\mu_d`` is the isotropic or anisotropic Smolyak budget (`smolyak_mu`) [judd_maliar_maliar_valero2014](@cite).

At each collocation node ``x_j \in \mathcal{X}``, the conditional expectation inside the equilibrium system ``F(y(x_j), x_j, \mathbb{E}[y(x'(x_j, \varepsilon'))], 0; \theta) = 0`` is integrated numerically against quadrature nodes and weights ``\{(\varepsilon_q, \omega_q)\}_{q=1}^{n_Q}``:

```math
R_j(C) = \sum_{q=1}^{n_Q} \omega_q \, F\!\left(\hat{y}(x_j; C),\, x_j,\, \hat{y}\!\big(x'(x_j, \varepsilon_q; C); C\big),\, 0;\, \theta\right) = 0 \qquad (j = 1, \dots, n_b)
```

where:
- ``C = [c_1, \dots, c_{n_b}]`` stacks all ``n \times n_b`` polynomial coefficients solved jointly by damped Newton iteration,
- ``\{(\varepsilon_q, \omega_q)\}`` are Gauss–Hermite tensor weights for ``n_\varepsilon \le 2`` or Judd–Maliar–Maliar monomial rules for higher shock dimensions,
- ``R_j(C)`` is the exact collocation residual at node ``j`` driven to zero up to `tol`.

## Empirical Usage

### Tensor versus Anisotropic Smolyak Collocation

On a two-state growth model, full tensor collocation (`grid=:tensor`, `degree=4`) places ``(4 + 1)^2 = 25`` Chebyshev extrema over ``(k, a)``, achieving near-machine Euler residuals across the ``\pm 3\sigma`` ergodic domain. When curvature is concentrated along endogenous capital rather than exogenous productivity, anisotropic Smolyak collocation (`smolyak_mu=[2, 1]`) achieves high accuracy with fewer nodes by assigning higher polynomial degree selectively to capital.

### Dimension-Adaptive Smolyak Refinement

Setting `adaptive=true` starts from a coarse isotropic level (`smolyak_mu=1`) and iteratively expands the downward-closed Gerstner–Griebel level set by admitting the neighboring index block with the largest Euler residual at its newly introduced nodes, warm-starting Newton via exact zero-padding of existing coefficients:

```@example spec_proj
smol_adapt = collocation_solver(rbc_glob; grid=:smolyak, smolyak_mu=1, n_quad=3,
                                adaptive=true, euler_tol=1e-3, max_refinements=3,
                                n_euler_test=80, rng=rng)
report(smol_adapt)
```

Adaptive refinement automatically discovers which state directions exhibit strongest policy curvature and halts as soon as the out-of-sample maximum Euler residual satisfies `euler_error <= euler_tol` or the `max_nodes` budget is reached.

### Nonlinear Impulse Responses

Any `ProjectionSolution` integrates directly with global Monte Carlo generalized impulse responses (`irf`) and nonlinear simulation (`simulate`) over the full Chebyshev policy surface:

```@example spec_proj
girf_proj = irf(proj, 12; n_draws=30, shock_size=1.0)
report(girf_proj)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `degree` | `Int` | `5` | Chebyshev polynomial degree per state on tensor grids |
| `grid` | `Symbol` | `:auto` | Grid family: `:auto` (`:tensor` for small ``n_x``, `:smolyak` otherwise), `:tensor`, or `:smolyak` |
| `smolyak_mu` | `Union{Integer,AbstractVector{<:Integer}}` | `3` | Scalar isotropic Smolyak level ``\|l\|_1 \le \mu`` or length-``n_x`` anisotropic vector ``\sum l_d/\mu_d \le 1`` |
| `quadrature` | `Symbol` | `:auto` | Expectation quadrature: `:auto` (`:gauss_hermite` for ``n_\varepsilon \le 2``, `:monomial` otherwise), `:gauss_hermite`, or `:monomial` |
| `n_quad` | `Int` | `5` | Gauss–Hermite quadrature nodes per shock dimension |
| `scale` | `Real` | `3.0` | Half-width of state approximation box in first-order Lyapunov standard deviations |
| `tol` | `Real` | `1e-8` | Newton residual convergence tolerance |
| `max_iter` | `Int` | `100` | Maximum simultaneous Newton iterations in `collocation_solver` |
| `adaptive` | `Bool` | `false` | Enable dimension-adaptive Gerstner–Griebel Smolyak refinement |
| `euler_tol` | `Real` | `1e-6` | Target maximum Euler residual stopping criterion under `adaptive=true` |
| `max_nodes` | `Int` | `1000` | Upper cap on collocation nodes during adaptive refinement |
| `max_refinements` | `Int` | `10` | Maximum number of adaptive Smolyak refinement rounds |
| `n_euler_test` | `Int` | `200` | Random interior test points used to score Euler accuracy during adaptive refinement |
| `n_test` | `Int` | `1000` | Random interior test points evaluated in `max_euler_error` |
| `initial_coeffs` | `Union{Nothing,AbstractMatrix{<:Real}}` | `nothing` | Optional warm-start Chebyshev coefficient matrix |
| `threaded` | `Bool` | `true` | Parallelize collocation residual and Jacobian assembly across threads |
| `verbose` | `Bool` | `false` | Print Newton and adaptive refinement iteration diagnostics |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `ProjectionSolution{T}` | `coefficients::Matrix{T}`, `state_bounds::Matrix{T}`, `grid_type::Symbol`, `degree::Int`, `collocation_nodes::Matrix{T}`, `residual_norm::T`, `n_basis::Int`, `multi_indices::Matrix{Int}`, `quadrature::Symbol`, `impact::Matrix{T}`, `steady_state::Vector{T}`, `state_indices`, `control_indices`, `converged::Bool`, `iterations::Int`, `method::Symbol`, `euler_error::T`, `smolyak_levels::Matrix{Int}`, `refinements::Int` | `report`, `evaluate_policy`, `physical_nodes`, `max_euler_error`, `irf`, `simulate`, `nvars`, `nstates`, `ncontrols`, `nshocks`, `is_determined`, `is_stable` |

## Methodology

### Smolyak Unisolvence

Both isotropic and anisotropic Smolyak constructions build collocation nodes and Chebyshev polynomial multi-indices from the same downward-closed level set ``\mathcal{L}`` [judd_maliar_maliar_valero2014](@cite). This exact pairing guarantees a square, unisolvent Chebyshev Vandermonde matrix with low Lebesgue constant even in higher-dimensional state spaces where tensor grids grow exponentially as ``(d+1)^{n_x}``.

### Quadrature Scaling

For expectations, Gauss–Hermite quadrature integrates Gaussian innovations exactly up to degree ``2 n_q - 1`` when ``n_\varepsilon \le 2``, while Judd–Maliar–Maliar monomial rules scale linearly as ``2 n_\varepsilon + 1`` nodes for larger shock vectors.

### Warm-Started Damped Newton

`collocation_solver` initializes the polynomial coefficients from the first-order perturbation solution evaluated on the collocation grid (or from `initial_coeffs`), ensuring the starting guess lies inside the basin of attraction of the global equilibrium. Each Newton iteration assembles the block residual Jacobian across nodes in parallel and performs backtracking line search to safeguard positivity of consumption and capital. Out-of-sample accuracy is verified by `max_euler_error`, which evaluates the maximum absolute Euler residual over `n_test` random interior states integrating next-period shocks against the full policy rule.

### Error Diagnostics

- **`ArgumentError`**: raised when `adaptive=true` is paired with `grid=:tensor`, when `smolyak_mu` has non-positive entries or wrong length, when an unknown `grid` or `quadrature` symbol is passed, or when the model lacks a valid steady state.
- **`DSGESolveError`**: raised if the initial first-order linearization fails determinacy when constructing the state domain and initial coefficient guess.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Discrete Dynamic Programming](@ref discrete_dynamic_programming), [Higher-Order Pruned Perturbation](@ref higher_order_perturbation), [Occasionally Binding Constraints](@ref occbin), [Deterministic Perfect Foresight](@ref perfect_foresight), [Structural Macroeconomics API](@ref api_structural).
