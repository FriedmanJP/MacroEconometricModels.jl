# [First-Order Linear Perturbation](@id first_order_perturbation)

First-order perturbation approximates the equilibrium policy functions of a nonlinear rational-expectations `Economy` around its deterministic steady state as a linear Gaussian state-space law of motion. **MacroEconometricModels.jl** pairs exact single-pass automatic-differentiation linearization (`linearize`) with three canonical linear rational-expectations solvers (`:gensys`, `:blanchard_kahn`, `:klein`), Implicit Function Theorem steady-state sensitivities (`steady_state_sensitivity`), post-solution innovation accounting (`irf`, `fevd`, `historical_decomposition`, `simulate`), and multi-threaded parameter determinacy sweeps (`determinacy_region`).

```@setup pert1
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(2026)

rbc = @model PertRBC begin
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

nk = @model PertNK linear=true begin
    @parameters begin
        β = 0.99
        σ_c = 1.0
        κ = 0.3
        φ_π = 1.5
        φ_y = 0.5
        ρ_d = 0.8
        σ_d = 0.01
    end
    @variables y, π_inf, R, d
    @shocks ε_d ~ Normal(0, σ_d)
    @equations begin
        :is   => y[t] = 𝔼[y[t + 1]] - (1 / σ_c) * (R[t] - 𝔼[π_inf[t + 1]]) + d[t]
        :tr   => R[t] = φ_π * π_inf[t] + φ_y * y[t]
        :nkpc => π_inf[t] = β * 𝔼[π_inf[t + 1]] + κ * y[t]
        :dem  => d[t] = ρ_d * d[t - 1] + ε_d[t]
    end
end
```

## Syntax

```julia
# Steady state, exact IFT sensitivities, and AD linearization
ss  = steady_state(econ::Economy; initial_guess=nothing, solver=nothing,
                   constraints=nothing, algorithm=nothing, validate=true, tol=1e-10)
S_θ = steady_state_sensitivity(econ::Economy, ss=steady_state(econ))
ld  = linearize(econ::Economy; ss=nothing)

# First-order rational-expectations solvers
sol = solve(econ::Economy; method=:auto, order=1, ss=nothing, kwargs...)
sol = solve(econ::Economy, Perturbation(; order=1, method=:gensys); ss=nothing, kwargs...)
res = gensys(Gamma0, Gamma1, C, Psi, Pi; div=1.0 + 1e-8, cluster_tol=1e-6, rank_rtol=1e-8)
sol = blanchard_kahn(ld::LinearDSGE, econ::Economy; div=1.0 + 1e-8, cluster_tol=1e-6, sparse=:auto)
sol = klein(ld::LinearDSGE, econ::Economy; div=1.0 + 1e-8, cluster_tol=1e-6, sparse=:auto)

# Post-solution dynamics and determinacy sweeps
ir  = irf(sol::DSGESolution, horizon; shock_size=1.0)
fv  = fevd(sol::DSGESolution, horizon)
hd  = historical_decomposition(sol::DSGESolution, data, observables;
                               states=:observables, measurement_error=nothing)
sim = simulate(sol::DSGESolution, T_periods; shock_draws=nothing, seed=nothing,
               rng=Random.default_rng())
dm  = determinacy_region(econ::Economy; params, grids, div=1.0 + 1e-8,
                         method=:gensys, threaded=true, verbose=false,
                         parallel=:threads, workers=nothing)
```

## Quick Start

Solve the calibrated real business cycle `Economy` to first order via Sims's `:gensys` solver and display its equilibrium summary:

```@example pert1
sol = solve(rbc; method=:gensys)
report(sol)
```

Inspect the model-implied impulse responses and forecast error variance decomposition over a 12-quarter horizon:

```@example pert1
ir_rbc = irf(sol, 12)
report(ir_rbc)
```

```@example pert1
fv_rbc = fevd(sol, 12)
report(fv_rbc)
```

## Model Specification

Given a compiled nonlinear rational-expectations economy ``f(y_t, y_{t-1}, \mathbb{E}_t[y_{t+1}], \varepsilon_t; \theta) = 0`` with shock covariance ``\Sigma_\varepsilon(\theta) = L_\varepsilon L_\varepsilon'``, `steady_state` computes the deterministic fixed point ``f(\bar{y}, \bar{y}, \bar{y}, 0; \theta) = 0``. Expanding ``f`` to first order around ``\bar{y}`` in a single `ForwardDiff` pass over the zero-`eval` `TapeKernel` yields the canonical Sims linear system [sims2002](@cite):

```math
\Gamma_0 \, \hat{y}_t = \Gamma_1 \, \hat{y}_{t-1} + C + \Psi \, \varepsilon_t + \Pi \, \eta_t
```

where:
- ``\hat{y}_t = y_t - \bar{y}`` is the ``n \times 1`` vector of endogenous variable deviations from steady state (or levels when `linear=true`),
- ``\Gamma_0 = J_{\text{cur}}`` and ``\Gamma_1 = -J_{\text{lag}}`` are the ``n \times n`` contemporaneous and lagged Jacobians,
- ``C`` is the ``n \times 1`` constant intercept (identically zero around a nonlinear steady state and ``-f(\bar{y},\bar{y},\bar{y},0;\theta)`` for pre-linearized models with drift),
- ``\Psi = -J_{\text{shock}} L_\varepsilon`` is the ``n \times n_\varepsilon`` shock impact matrix incorporating `@shocks` standard deviations and `corr(...)` factors,
- ``\Pi = -J_{\text{lead}, \text{fwd}}`` is the ``n \times n_\eta`` expectation-error loading restricted to the ``n_\eta`` forward-looking variables, with ``\eta_t = y_{\text{fwd}, t} - \mathbb{E}_{t-1}[y_{\text{fwd}, t}]``.

When the generalized eigenvalue conditions for existence and uniqueness hold [blanchard_kahn1980, klein2000, sims2002](@cite), the unique bounded rational-expectations equilibrium reduces to the linear Markov transition:

```math
\hat{y}_t = C_{\text{sol}} + G_1 \, \hat{y}_{t-1} + \text{impact} \cdot \varepsilon_t, \qquad \Sigma_y = G_1 \Sigma_y G_1' + \text{impact} \cdot \text{impact}'
```

where:
- ``G_1 \in \mathbb{R}^{n \times n}`` is the stable equilibrium transition matrix with spectral radius ``\rho(G_1) < \text{div}``,
- ``\text{impact} \in \mathbb{R}^{n \times n_\varepsilon}`` maps unit-variance structural innovations ``\varepsilon_t`` onto contemporaneous endogenous responses,
- ``C_{\text{sol}} \in \mathbb{R}^{n}`` is the equilibrium constant drift vector,
- ``\Sigma_y \in \mathbb{R}^{n \times n}`` is the unconditional model covariance matrix solved via the discrete Lyapunov equation and exposed as `sol.Sigma`.

## Empirical Usage

### Steady-State Linearization

Evaluate the validated steady state, inspect the linearized canonical system matrices via `linearize`, and verify solver equivalence across `:gensys`, `:klein`, and `:blanchard_kahn`:

```@example pert1
ss_rbc = steady_state(rbc)
ld_rbc = linearize(rbc; ss=ss_rbc)
report(ld_rbc)
```

```@example pert1
sol_k = solve(rbc; ss=ss_rbc, method=:klein)
report(sol_k)
```

All three linear rational-expectations solvers (`:gensys`, `:klein`, and `:blanchard_kahn`) recover identical transition matrices ``G_1`` and shock loadings to machine precision on determinate economies, while `steady_state_sensitivity(rbc, ss_rbc)` computes exact analytical parameter derivatives ``\partial \bar{y} / \partial \theta`` via the Implicit Function Theorem without finite differences.

```julia
plot_result(irf(sol, 40))
plot_result(fevd(sol, 40))
```

![DSGE first-order impulse responses](../assets/plots/dsge_irf.svg)
![DSGE first-order impulse responses (dark)](../assets/plots/dsge_irf_dark.svg)

![DSGE forecast error variance decomposition](../assets/plots/dsge_fevd.svg)
![DSGE forecast error variance decomposition (dark)](../assets/plots/dsge_fevd_dark.svg)

### Medium-Scale New Keynesian Dynamics

Solve the 40-variable, 7-shock medium-scale New Keynesian benchmark of [smets_wouters2007](@citet) directly from `Presets.smets_wouters_2007()`:

```@example pert1
sw = Presets.smets_wouters_2007()
sw_sol = solve(sw; method=:gensys)
report(sw_sol)
```

The medium-scale economy satisfies Blanchard–Kahn existence and uniqueness cleanly across all 40 endogenous variables and 7 structural shocks, yielding a stationary state-space system ready for policy analysis, invertibility testing, and likelihood-based estimation.

### Historical Decomposition

Simulate an 80-quarter sample from the RBC solution and pass the observed output series to `historical_decomposition`, which runs the exact Kalman smoother to recover structural shock realizations and decompose every observation into initial-condition and shock contributions:

```@example pert1
sim_rbc = simulate(sol, 80; rng=rng)
hd_rbc = historical_decomposition(sol, sim_rbc, [:Y])
report(hd_rbc)
```

![DSGE historical shock decomposition](../assets/plots/dsge_hd.svg)
![DSGE historical shock decomposition (dark)](../assets/plots/dsge_hd_dark.svg)

### Determinacy Region Mapping

Map equilibrium determinacy of the three-equation New Keynesian model across the inflation feedback coefficient ``\phi_\pi \in [0.4, 2.0]`` using `determinacy_region`:

```@example pert1
dm = determinacy_region(nk; params=:φ_π, grids=range(0.4, 2.0; length=17))
report(dm)
```

The sweep locates the Taylor-principle determinacy threshold near ``\phi_\pi \approx 1``: values below unity yield sunspot indeterminacy (`eu == [1, 0]`), whereas active monetary policy above unity delivers a unique stable equilibrium (`eu == [1, 1]`).

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:auto` | Linear solver in `solve`: `:auto` (`:gensys` at `order=1`), `:gensys`, `:blanchard_kahn`, `:klein` |
| `order` | `Int` | `1` | Perturbation order in `solve` (`1` for linear first-order perturbation) |
| `ss` | `Union{Nothing,EconomySteadyState}` | `nothing` | Precomputed deterministic steady state reused across `linearize` and `solve` |
| `initial_guess` | `Union{Nothing,AbstractVector}` | `nothing` | Optional initial steady-state vector passed to `steady_state` |
| `validate` | `Bool` | `true` | Validate analytical and numerical steady-state residuals against `SS_RESIDUAL_TOL` |
| `tol` | `Real` | `1e-10` | Residual convergence tolerance in `steady_state` |
| `div` | `Real` | `1.0 + 1e-8` | Stable/unstable generalized eigenvalue modulus boundary |
| `cluster_tol` | `Real` | `1e-6` | Warning threshold for eigenvalues clustering near the unit circle |
| `rank_rtol` | `Real` | `1e-8` | Scale-relative SVD tolerance for Sims existence and uniqueness rank tests |
| `sparse` | `Union{Bool,Symbol}` | `:auto` | Sparse Newton-GMRES Klein routing (`:auto` activates when post-elimination dynamic pencil size ``n_d + n_{\text{fwd}} \ge 600`` and density ``\le 0.05``) |
| `shock_size` | `Real` | `1.0` | Impulse size in structural shock standard deviations for `irf` |
| `states` | `Symbol` | `:observables` | Series decomposed in `historical_decomposition`: `:observables` or `:all` |
| `measurement_error` | `Union{Nothing,Symbol,AbstractVector}` | `nothing` | Observation noise SDs, `:auto` (10% of series variance), or `nothing` |
| `threaded` | `Bool` | `true` | Parallelize parameter grid points across threads in `determinacy_region` |
| `verbose` | `Bool` | `false` | Emit diagnostic progress messages during `determinacy_region` sweeps |
| `parallel` | `Symbol` | `:threads` | Execution backend in `determinacy_region` (`:threads`, `:distributed`, or `:auto`) |
| `workers` | `Union{Nothing,AbstractVector{Int}}` | `nothing` | Optional explicit worker process IDs when `parallel` resolves to `:distributed` |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `EconomySteadyState{T}` | `values::Vector{T}`, `original::Vector{T}`, `params::Vector{T}`, `residual_norm::T`, `converged::Bool`, `economy::Economy` | `report`, `linearize(ss)`, `solve(ss)` |
| `LinearDSGE{T}` | `Gamma0::Matrix{T}`, `Gamma1::Matrix{T}`, `C::Vector{T}`, `Psi::Matrix{T}`, `Pi::Matrix{T}`, `spec` | `report`, `blanchard_kahn`, `klein` |
| `DSGESolution{T}` | `G1::Matrix{T}`, `impact::Matrix{T}`, `C_sol::Vector{T}`, `eu::Vector{Int}`, `method::Symbol`, `eigenvalues::Vector{ComplexF64}`, `linear::LinearDSGE{T}` | `report`, `sol.Sigma`, `nvars`, `nshocks`, `is_determined`, `is_stable`, `irf`, `fevd`, `simulate`, `historical_decomposition`, `to_abcd` |
| `DeterminacyMap{T}` | `params::Vector{Symbol}`, `axes::Vector{Vector{T}}`, `verdict::Matrix{Int}`, `eu::Array{Int,3}`, `failures::Dict`, `div::Float64`, `method::Symbol` | `report`, `determinacy_boundary`, `determinacy_label`, `DETERMINACY_CODES` |

## Methodology

### Companion-QZ Reduction

All three linear solvers recast ``f_{\text{lead}} \mathbb{E}_t[\hat{y}_{t+1}] + f_0 \hat{y}_t + f_1 \hat{y}_{t-1} + f_\varepsilon \varepsilon_t = 0`` as the quadratic matrix equation ``f_{\text{lead}} G^2 + f_0 G + f_1 = 0`` and solve its reduced Sims canonical pencil via pivoted QR static-variable elimination and a single real generalized Schur (QZ) decomposition [klein2000, sims2002](@cite). Under `:gensys`, the QZ core certifies both determinacy and the stable solvent first; the undetermined-coefficients fixed-point iteration ``G_{k+1} = -(f_0 + f_{\text{lead}} G_k)^{-1} f_1`` runs only as a fallback when QZ fails to certify a determinate (`eu == [1, 1]`) equilibrium and never runs on indeterminate (`eu == [1, 0]`) or non-existent (`eu[1] == 0`) points. For large sparse models (post-elimination dynamic pencil size ``n_d + n_{\text{fwd}} \ge 600``, density ``\le 0.05``), `sparse=:auto` solves the quadratic matrix equation via preconditioned Newton-GMRES before checking stability. Parameter sweeps in `determinacy_region` reuse the baseline steady state whenever dynamic-only parameters leave steady-state residuals within tolerance, warm-start otherwise, and evaluate QZ existence and uniqueness directly; see [Installation](@ref installation) for OpenBLAS, hybrid performance-core thread capping, custom user-loop BLAS guards, and multi-process `Distributed` worker tuning.

### Sims Existence and Uniqueness Conditions

Rather than relying solely on root counting [blanchard_kahn1980](@cite), determinacy `eu = [exist, unique]` is verified directly on the ordered QZ subspaces of the Sims canonical pencil [sims2002](@cite). Existence requires ``\operatorname{col}(Q_2 \Psi) \subseteq \operatorname{col}(Q_2 \Pi)`` so unstable roots can be suppressed by endogenous forecast errors, while uniqueness requires ``\operatorname{row}(Q_1 \Pi) \subseteq \operatorname{row}(Q_2 \Pi)`` so no sunspot equilibria survive. Both subspace inclusions are evaluated via singular-value principal angles at tolerance `rank_rtol`.

### Error Diagnostics

- **`DSGESolveError`**: raised when `steady_state` fails to converge, when an analytical `@steady_state` override violates `SS_RESIDUAL_TOL`, or when a likelihood evaluation encounters an indeterminate or explosive parameter draw.
- **`SpecificationError`**: raised when equation and endogenous variable counts mismatch or when a `@calibrate` target does not reference a free parameter.
- **`StochasticSingularityError`**: raised by `historical_decomposition` when ``n_{\text{obs}} > n_\varepsilon`` with `measurement_error=nothing`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Installation](@ref installation), [Macro Modeling Language](@ref dsl_overview), [Higher-Order Pruned Perturbation](@ref higher_order_perturbation), [State-Space Invertibility Diagnostics](@ref abcd_invertibility), [Spectral Projection Solvers](@ref spectral_projection), [State-Space Likelihood Estimation](@ref state_space_likelihood), [Structural Macroeconomics API](@ref api_structural).
