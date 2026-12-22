# [Spectral Projection Solvers](@id spectral_projection)

Spectral projection solves nonlinear dynamic stochastic general equilibrium models globally across a bounded state domain using multivariate Chebyshev polynomial collocation. **MacroEconometricModels.jl** implements both full tensor-product Chebyshev grids and isotropic, anisotropic, and dimension-adaptive Gerstner–Griebel Smolyak sparse grids (`collocation_solver`, `Projection`), integrated against Gauss–Hermite or monomial quadrature and evaluated via exact out-of-sample Euler-equation residuals (`max_euler_error`).

```@setup spec_proj
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(2026)

ghh_rbc = @model GHHRBC3State begin
    @parameters begin
        β = 0.99
        α = 0.36
        δ = 0.025
        ν = 1.0
        γ = 2.0
        ψ = 7.1118
        g_bar = 0.20
        ρ_a = 0.90
        σ_a = 0.007
        ρ_g = 0.85
        σ_g = 0.005
    end
    @variables c, n, k, y, a, g
    @shocks begin
        ε_a ~ Normal(0, σ_a)
        ε_g ~ Normal(0, σ_g)
    end
    @equations begin
        :euler => 1 = β * 𝔼[((c[t + 1] - ψ * n[t + 1]^(1 + ν) / (1 + ν)) /
                             (c[t] - ψ * n[t]^(1 + ν) / (1 + ν)))^(-γ) *
                            (α * exp(a[t + 1]) * k[t]^(α - 1) * n[t + 1]^(1 - α) + 1 - δ)]
        :labor => 1 = (1 - α) * exp(a[t]) * k[t - 1]^α * n[t]^(-(α + ν)) / ψ
        :prod  => y[t] = exp(a[t]) * k[t - 1]^α * n[t]^(1 - α)
        :res   => c[t] + k[t] + g[t] = y[t] + (1 - δ) * k[t - 1]
        :tfp   => a[t] = ρ_a * a[t - 1] + ε_a[t]
        :gov   => g[t] = (1 - ρ_g) * g_bar + ρ_g * g[t - 1] + ε_g[t]
    end
    @steady_state begin
        local r_k = 1 / β - 1 + δ
        local kn = (α / r_k)^(1 / (1 - α))
        n = ((1 - α) * kn^α / ψ)^(1 / ν)
        k = kn * n
        y = k^α * n^(1 - α)
        g = g_bar
        a = 0.0
        c = y - δ * k - g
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
                          tol=1e-8, max_iter=100, next_state=:nonlinear,
                          threaded=true, verbose=false, initial_coeffs=nothing,
                          adaptive=false, euler_tol=1e-6, max_nodes=1000,
                          max_refinements=10, n_euler_test=200,
                          allow_indeterminate=false, rng=Random.default_rng(),
                          seed=nothing)

# Policy evaluation, physical collocation nodes, and Euler accuracy
y_x  = evaluate_policy(proj::ProjectionSolution, x_state)
pts  = physical_nodes(proj::ProjectionSolution)
err  = max_euler_error(proj::ProjectionSolution; n_test=1000,
                       rng=Random.default_rng(), seed=nothing)
gir  = irf(proj::ProjectionSolution, horizon; n_draws=200, shock_size=1.0)
sim  = simulate(proj::ProjectionSolution, T_periods; rng=Random.default_rng())
```

## Quick Start

Solve the three-state Greenwood–Hercowitz–Huffman real business cycle economy globally on an isotropic Smolyak sparse grid (`smolyak_mu=2`, 25 nodes versus 64 on a degree-3 tensor grid):

```@example spec_proj
proj_smol = collocation_solver(ghh_rbc; grid=:smolyak, smolyak_mu=2, n_quad=3)
report(proj_smol)
```

Compare against a full three-dimensional tensor Chebyshev grid (`degree=2`, 27 nodes) at the same quadrature rule:

```@example spec_proj
proj_tens = collocation_solver(ghh_rbc; grid=:tensor, degree=2, n_quad=3)
report(proj_tens)
```

## Model Specification

The three-state benchmark pairs capital accumulation ``k_{t-1}``, total factor productivity ``a_t``, and exogenous government spending ``g_t`` with Greenwood–Hercowitz–Huffman preferences eliminating wealth effects on labor supply:

```math
u(c_t, n_t) = \frac{\left(c_t - \psi \frac{n_t^{1+\nu}}{1+\nu}\right)^{1-\gamma}}{1-\gamma}, \qquad \psi n_t^\nu = (1-\alpha) e^{a_t} k_{t-1}^\alpha n_t^{-\alpha}
```

where:
- ``c_t``, ``n_t``, and ``k_t`` are consumption, hours worked, and end-of-period capital,
- ``\gamma = 2.0`` governs intertemporal curvature, ``\nu = 1.0`` is the inverse Frisch labor-supply elasticity, and ``\psi = 7.1118`` targets steady-state hours ``\bar{n} \approx 1/3``,
- ``a_t`` and ``g_t`` follow persistent AR(1) laws with innovations ``\varepsilon_{a,t}`` and ``\varepsilon_{g,t}``.

Global spectral collocation approximates the equilibrium policy vector ``\hat{y}(x) \in \mathbb{R}^n`` over the bounded state domain ``\mathcal{X} = \prod_{d=1}^{n_x} [a_d, b_d]`` via an affine map onto ``[-1, 1]^{n_x}`` and a multivariate Chebyshev expansion [judd1992, judd1998](@cite):

```math
\hat{y}(x) = \bar{y} + \sum_{k=1}^{n_b} c_k \prod_{d=1}^{n_x} T_{\alpha_{k,d}}\!\left(\frac{2(x_d - a_d)}{b_d - a_d} - 1\right), \qquad \sum_{d=1}^{n_x} \frac{l_d}{\mu_d} \le 1
```

where:
- ``\bar{y} \in \mathbb{R}^n`` is the deterministic steady state and ``c_k \in \mathbb{R}^n`` are the Chebyshev coefficients stored in `coefficients`,
- ``T_{\alpha_{k,d}}(\xi) = \cos(\alpha_{k,d}\arccos \xi)`` is the degree-``\alpha_{k,d}`` Chebyshev polynomial indexed by `multi_indices`,
- ``[a_d, b_d]`` are physical domain bounds (``\bar{x}_d \pm \text{scale}\cdot\sigma_{x_d}``) stored in `state_bounds`,
- ``l_d \in \mathbb{N}_0`` is the nested Clenshaw–Curtis level in state ``d`` (``1`` node at ``l_d = 0``, ``2^{l_d} + 1`` extrema for ``l_d \ge 1``) constrained by scalar or vector budget ``\mu_d`` (`smolyak_mu`) [judd_maliar_maliar_valero2014](@cite).

At every collocation node ``x_j \in \mathcal{X}``, conditional expectations in ``F(y(x_j), x_j, \mathbb{E}[y(x'(x_j, \varepsilon'))], 0; \theta) = 0`` are evaluated against quadrature nodes and weights ``\{(\varepsilon_q, \omega_q)\}_{q=1}^{n_Q}``:

```math
R_j(C) = \sum_{q=1}^{n_Q} \omega_q \, F\!\left(\hat{y}(x_j; C),\, x_j,\, \hat{y}\!\big(x'(x_j, \varepsilon_q; C); C\big),\, 0;\, \theta\right) = 0 \qquad (j = 1, \dots, n_b)
```

where:
- ``C = [c_1, \dots, c_{n_b}]`` stacks all ``n \times n_b`` polynomial coefficients solved jointly by damped Newton iteration,
- ``\{(\varepsilon_q, \omega_q)\}`` are Gauss–Hermite tensor weights when ``n_\varepsilon \le 2`` or Judd–Maliar–Maliar monomial rules for higher shock dimensions,
- ``R_j(C)`` is the collocation residual vector at node ``j`` driven below `tol`.

## Empirical Usage

### Anisotropic Smolyak Sparse Grids

Because policy curvature in the three-state GHH economy concentrates along capital ``k_{t-1}`` rather than the nearly linear exogenous spending state ``g_t``, passing a vector budget `smolyak_mu=[2, 1, 1]` assigns level-2 Chebyshev resolution selectively to capital while placing 3 nodes each along productivity and government spending (9 total nodes versus 27 on the tensor grid and 25 on the isotropic level-2 grid):

```@example spec_proj
smol_aniso = collocation_solver(ghh_rbc; grid=:smolyak, smolyak_mu=[2, 1, 1], n_quad=3)
report(smol_aniso)
```

### Dimension-Adaptive Smolyak Refinement

Setting `adaptive=true` starts from a coarse isotropic grid (`smolyak_mu=1`, 7 nodes) and iteratively adds the downward-closed Gerstner–Griebel forward neighbor with the largest Euler residual at its newly introduced nodes, warm-starting Newton by exact zero-padding of prior coefficients:

```@example spec_proj
smol_adapt = collocation_solver(ghh_rbc; grid=:smolyak, smolyak_mu=1, n_quad=3,
                                adaptive=true, euler_tol=1.5e-2, max_refinements=6,
                                max_nodes=150, n_euler_test=60, rng=rng)
report(smol_adapt)
```

Refinement halts automatically once the out-of-sample maximum Euler residual satisfies `euler_error <= euler_tol`, placing additional basis functions exclusively in state directions that drive nonlinear curvature.

### Global Out-of-Sample Accuracy and Impulse Responses

`max_euler_error` measures the worst-case absolute Euler residual across interior states drawn uniformly from `state_bounds`, while `irf` computes Monte Carlo generalized impulse responses over the full nonlinear Chebyshev policy surface:

```@example spec_proj
girf_proj = irf(proj_smol, 12; n_draws=25, shock_size=1.0)
report(girf_proj)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `degree` | `Int` | `5` | Chebyshev polynomial degree per state on tensor grids |
| `grid` | `Symbol` | `:auto` | Grid family: `:auto` (`:tensor` for ``n_x \le 4`` without adaptivity, `:smolyak` otherwise), `:tensor`, or `:smolyak` |
| `smolyak_mu` | `Union{Integer,AbstractVector{<:Integer}}` | `3` | Scalar isotropic Smolyak level ``\|l\|_1 \le \mu`` or length-``n_x`` anisotropic vector ``\sum l_d/\mu_d \le 1`` |
| `quadrature` | `Symbol` | `:auto` | Expectation quadrature: `:auto` (`:gauss_hermite` for ``n_\varepsilon \le 2``, `:monomial` otherwise), `:gauss_hermite`, or `:monomial` |
| `n_quad` | `Int` | `5` | Gauss–Hermite quadrature nodes per shock dimension |
| `scale` | `Real` | `3.0` | Half-width of state approximation box in first-order Lyapunov standard deviations |
| `tol` | `Real` | `1e-8` | Newton residual convergence tolerance |
| `max_iter` | `Int` | `100` | Maximum simultaneous Newton iterations in `collocation_solver` |
| `next_state` | `Symbol` | `:nonlinear` | Period-(``t+1``) shock convention: `:nonlinear`, `:linear`, or `:policy` |
| `adaptive` | `Bool` | `false` | Enable dimension-adaptive Gerstner–Griebel Smolyak refinement |
| `euler_tol` | `Real` | `1e-6` | Target maximum Euler residual stopping criterion under `adaptive=true` |
| `max_nodes` | `Int` | `1000` | Upper cap on collocation nodes during adaptive refinement |
| `max_refinements` | `Int` | `10` | Maximum number of adaptive Smolyak refinement rounds |
| `n_euler_test` | `Int` | `200` | Random interior test points used to score Euler accuracy during adaptive refinement |
| `n_test` | `Int` | `1000` | Random interior test points evaluated in `max_euler_error` |
| `initial_coeffs` | `Union{Nothing,AbstractMatrix{<:Real}}` | `nothing` | Optional warm-start Chebyshev coefficient matrix |
| `allow_indeterminate` | `Bool` | `false` | Bypass first-order Blanchard–Kahn determinacy guard during setup |
| `threaded` | `Bool` | `true` | Parallelize collocation residual and Jacobian assembly across threads |
| `verbose` | `Bool` | `false` | Print Newton and adaptive refinement iteration diagnostics |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `ProjectionSolution{T}` | `coefficients::Matrix{T}`, `state_bounds::Matrix{T}`, `grid_type::Symbol`, `degree::Int`, `collocation_nodes::Matrix{T}`, `residual_norm::T`, `n_basis::Int`, `multi_indices::Matrix{Int}`, `quadrature::Symbol`, `impact::Matrix{T}`, `steady_state::Vector{T}`, `state_indices`, `control_indices`, `converged::Bool`, `iterations::Int`, `method::Symbol`, `euler_error::T`, `smolyak_levels::Matrix{Int}`, `refinements::Int` | `report`, `evaluate_policy`, `physical_nodes`, `max_euler_error`, `irf`, `simulate`, `nvars`, `nstates`, `ncontrols`, `nshocks`, `is_determined`, `is_stable` |

## Methodology

### Smolyak Unisolvence

Both isotropic and anisotropic Smolyak constructions build collocation nodes and Chebyshev polynomial multi-indices from the same downward-closed level set ``\mathcal{L}`` [judd_maliar_maliar_valero2014](@cite). This pairing guarantees a square, unisolvent Chebyshev Vandermonde matrix with low Lebesgue constant even when tensor grids grow exponentially as ``(d+1)^{n_x}``.

### Quadrature Scaling

Gauss–Hermite quadrature integrates Gaussian innovations exactly up to polynomial degree ``2 n_q - 1`` for ``n_\varepsilon \le 2``, while Judd–Maliar–Maliar monomial rules scale linearly as ``2 n_\varepsilon + 1`` nodes for larger shock vectors.

### Warm-Started Damped Newton

`collocation_solver` initializes polynomial coefficients from the first-order perturbation rule evaluated on the collocation grid (or from `initial_coeffs`), placing the iterate inside the basin of attraction of the global equilibrium. Each Newton step assembles the block Jacobian across nodes in parallel with backtracking line search preserving strict positivity of the GHH utility argument and capital stock.

### Error Diagnostics

- **`ArgumentError`**: raised when `adaptive=true` is paired with `grid=:tensor`, when `smolyak_mu` has negative entries or wrong length, when an invalid `grid`, `quadrature`, or `next_state` symbol is passed, or when the model has no state variables.
- **`DSGESolveError`**: raised if the first-order linearization fails determinacy when building the ergodic state box and initial coefficient guess.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Discrete Dynamic Programming](@ref discrete_dynamic_programming), [Higher-Order Pruned Perturbation](@ref higher_order_perturbation), [Occasionally Binding Constraints](@ref occbin), [Deterministic Perfect Foresight](@ref perfect_foresight), [Structural Macroeconomics API](@ref api_structural).
