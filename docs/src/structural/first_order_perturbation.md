# [First-Order Linear Perturbation](@id first_order_perturbation)

First-order perturbation approximates the equilibrium policy functions of a nonlinear rational-expectations `Economy` around its deterministic steady state as a linear Gaussian state-space law of motion. **MacroEconometricModels.jl** pairs exact single-pass automatic-differentiation linearization (`linearize`) with three canonical linear rational-expectations solvers (`:gensys`, `:blanchard_kahn`, `:klein`), Implicit Function Theorem steady-state sensitivities (`steady_state_sensitivity`), post-solution innovation accounting (`irf`, `fevd`, `historical_decomposition`, `simulate`), and multi-threaded parameter determinacy sweeps (`determinacy_region`).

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

Solve the transparent medium-scale New Keynesian `Economy` (capital accumulation, external habit formation, investment adjustment costs, Rotemberg sticky prices, and four structural shocks) to first order via Sims's `:gensys` solver, then inspect its equilibrium summary, impulse responses, and multi-shock forecast error variance decomposition across technology (`ε_a`), demand (`ε_d`), cost-push markup (`ε_p`), and monetary policy (`ε_r`) innovations:

```@example pert1
using MacroEconometricModels, Statistics

nk_ms = @model MediumScaleNK begin
    @parameters begin
        β = 0.99
        α = 0.36
        δ = 0.025
        h_hab = 0.60
        κ_i = 4.0
        σ_c = 1.0
        φ_l = 1.0
        θ_p = 6.0
        φ_p = 60.0
        ρ_i = 0.75
        φ_π = 1.50
        φ_y = 0.125
        ρ_a = 0.90
        σ_a = 0.007
        ρ_d = 0.80
        σ_d = 0.020
        ρ_p = 0.60
        σ_p = 0.003
        σ_r = 0.004
        mc_ss := (θ_p - 1.0) / θ_p
        rk_ss := 1.0 / β - 1.0 + δ
        R_ss  := 1.0 / β
        kl_ss := (α * mc_ss / rk_ss)^(1.0 / (1.0 - α))
        w_ss  := (1.0 - α) * mc_ss * kl_ss^α
        L_ss  := 1.0 / 3.0
        K_ss  := kl_ss * L_ss
        Y_ss  := K_ss^α * L_ss^(1.0 - α)
        I_ss  := δ * K_ss
        C_ss  := Y_ss - I_ss
        χ_l   := w_ss * (C_ss * (1.0 - h_hab))^(-σ_c) * L_ss^(-φ_l)
    end
    @variables Y, C, I, K, L, w, rk, q, pi, R, a, d, u_p, m_pol, dY, pi_net, R_net
    @shocks begin
        ε_a ~ Normal(0, σ_a)
        ε_d ~ Normal(0, σ_d)
        ε_p ~ Normal(0, σ_p)
        ε_r ~ Normal(0, σ_r)
    end
    @equations begin
        :prod   => Y[t] = exp(a[t]) * K[t - 1]^α * L[t]^(1.0 - α)
        :res    => C[t] + I[t] + 0.5 * φ_p * (pi[t] - 1.0)^2 * Y[t] = Y[t]
        :kacc   => K[t] = (1.0 - δ) * K[t - 1] + (1.0 - 0.5 * κ_i * (I[t] / I[t - 1] - 1.0)^2) * I[t]
        :euler  => 1.0 = β * 𝔼[(exp(d[t + 1]) / exp(d[t])) * ((C[t + 1] - h_hab * C[t]) / (C[t] - h_hab * C[t - 1]))^(-σ_c) * (R[t] / pi[t + 1])]
        :labor  => χ_l * L[t]^φ_l = w[t] * exp(d[t]) * (C[t] - h_hab * C[t - 1])^(-σ_c)
        :mrts   => rk[t] / w[t] = (α / (1.0 - α)) * (L[t] / K[t - 1])
        :invfoc => q[t] * (1.0 - 0.5 * κ_i * (I[t] / I[t - 1] - 1.0)^2 - κ_i * (I[t] / I[t - 1] - 1.0) * (I[t] / I[t - 1])) + β * 𝔼[(exp(d[t + 1]) / exp(d[t])) * ((C[t + 1] - h_hab * C[t]) / (C[t] - h_hab * C[t - 1]))^(-σ_c) * q[t + 1] * κ_i * (I[t + 1] / I[t] - 1.0) * (I[t + 1] / I[t])^2] = 1.0
        :tobinq => q[t] = β * 𝔼[(exp(d[t + 1]) / exp(d[t])) * ((C[t + 1] - h_hab * C[t]) / (C[t] - h_hab * C[t - 1]))^(-σ_c) * (rk[t + 1] + q[t + 1] * (1.0 - δ))]
        :nkpc   => (1.0 - θ_p) + θ_p * ((rk[t] / α)^α * (w[t] / (1.0 - α))^(1.0 - α) / exp(a[t])) + φ_p * u_p[t] - φ_p * (pi[t] - 1.0) * pi[t] + φ_p * β * 𝔼[(exp(d[t + 1]) / exp(d[t])) * ((C[t + 1] - h_hab * C[t]) / (C[t] - h_hab * C[t - 1]))^(-σ_c) * (pi[t + 1] - 1.0) * pi[t + 1] * (Y[t + 1] / Y[t])] = 0.0
        :taylor => log(R[t] / R_ss) = ρ_i * log(R[t - 1] / R_ss) + (1.0 - ρ_i) * (φ_π * log(pi[t]) + φ_y * log(Y[t] / Y_ss)) + m_pol[t]
        :tfp    => a[t] = ρ_a * a[t - 1] + ε_a[t]
        :demand => d[t] = ρ_d * d[t - 1] + ε_d[t]
        :markup => u_p[t] = ρ_p * u_p[t - 1] + ε_p[t]
        :monpol => m_pol[t] = ε_r[t]
        :dy_obs => dY[t] = log(Y[t] / Y[t - 1])
        :pi_obs => pi_net[t] = log(pi[t])
        :rn_obs => R_net[t] = log(R[t] / R_ss)
    end
    @steady_state begin
        Y = Y_ss; C = C_ss; I = I_ss; K = K_ss; L = L_ss
        w = w_ss; rk = rk_ss; q = 1.0; pi = 1.0; R = R_ss
        a = 0.0; d = 0.0; u_p = 0.0; m_pol = 0.0
        dY = 0.0; pi_net = 0.0; R_net = 0.0
    end
end

sol = solve(nk_ms; method=:gensys)
report(sol)

ir_nk = irf(sol, 12)
report(ir_nk)

fv_nk = fevd(sol, 20)
report(fv_nk)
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

In the medium-scale New Keynesian benchmark [christiano_eichenbaum_evans2005, smets_wouters2007](@cite) defined in `## Quick Start`, every structural friction appears explicitly in `@equations`: external habit ``h_{\text{hab}} = 0.60``, quadratic investment adjustment cost ``\kappa_i = 4.0``, Rotemberg price rigidity ``\phi_p = 60.0``, interest-rate smoothing ``\rho_i = 0.75``, and four distinct structural shocks (`ε_a`, `ε_d`, `ε_p`, `ε_r`).

## Empirical Usage

### Steady-State Linearization

Evaluate the validated steady state, inspect the linearized canonical system matrices via `linearize`, and verify solver equivalence across `:gensys`, `:klein`, and `:blanchard_kahn`:

```@example pert1
ss_nk = steady_state(nk_ms)
ld_nk = linearize(nk_ms; ss=ss_nk)
report(ld_nk)

sol_k = solve(nk_ms; ss=ss_nk, method=:klein)
fig_irf = plot_result(ir_nk)
fig_fevd = plot_result(fv_nk)
report(sol_k)
```

All three linear rational-expectations solvers (`:gensys`, `:klein`, and `:blanchard_kahn`) recover identical transition matrices ``G_1`` and shock loadings to machine precision on determinate economies, while `steady_state_sensitivity(nk_ms, ss_nk)` computes exact analytical parameter derivatives ``\partial \bar{y} / \partial \theta`` via the Implicit Function Theorem without finite differences. Larger pre-packaged specifications remain available as convenience library builders such as `Presets.smets_wouters_2007()`.

![DSGE first-order impulse responses](../assets/plots/dsge_irf.svg)
![DSGE first-order impulse responses (dark)](../assets/plots/dsge_irf_dark.svg)

![DSGE forecast error variance decomposition](../assets/plots/dsge_fevd.svg)
![DSGE forecast error variance decomposition (dark)](../assets/plots/dsge_fevd_dark.svg)

### Historical Decomposition

Extract quarterly postwar US real GDP (`GDPC1`), the GDP deflator (`GDPCTPI`), and the effective federal funds rate (`FEDFUNDS`) from `load_example(:fred_qd)` [mccracken_ng2020](@cite) over `1984Q1–2024Q4`. Because the four-shock economy exceeds the three observables, the Kalman smoother recovers exact structural innovations with zero measurement error and attributes each historical quarter to technology, demand, markup, and monetary policy shocks:

```@example pert1
qd = load_example(:fred_qd)["1984Q1" => "2024Q4", ["GDPC1", "GDPCTPI", "FEDFUNDS"]]
dy = diff(log.(qd[:, "GDPC1"]))
dpi = diff(log.(qd[:, "GDPCTPI"]))
rn = qd[2:end, "FEDFUNDS"] ./ 400.0
obs_mat = hcat(dy .- mean(dy), dpi .- mean(dpi), rn .- mean(rn))
qd_obs = TimeSeriesData(obs_mat; varnames=["dY", "pi_net", "R_net"],
                        frequency=Quarterly, dates=qd.dates[2:end])
hd_us = historical_decomposition(sol, qd_obs, [:dY, :pi_net, :R_net])
fig_hd = plot_result(hd_us)
report(hd_us)
```

![DSGE historical shock decomposition](../assets/plots/dsge_hd.svg)
![DSGE historical shock decomposition (dark)](../assets/plots/dsge_hd_dark.svg)

### Determinacy Region Mapping

Map equilibrium determinacy across both the inflation feedback coefficient ``\phi_\pi \in [0.6, 1.8]`` and the output response coefficient ``\phi_y \in [0.0, 0.6]`` using a two-dimensional `determinacy_region` sweep:

```@example pert1
dm = determinacy_region(nk_ms;
    params=[:φ_π, :φ_y],
    grids=[range(0.6, 1.8; length=13), range(0.0, 0.6; length=7)])
report(dm)
```

The two-dimensional grid traces the generalized Taylor-principle frontier: passive rules with ``\phi_\pi < 0.98`` and weak output feedback admit sunspot indeterminacy (`eu == [1, 0]`), whereas stronger inflation or output stabilization restores a unique bounded equilibrium (`eu == [1, 1]`).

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
| `shock_size` | `Real` | `1.0` | Impulse size in structural shock standard deviations (`1.0` = `1σ`) for `irf` |
| `shock_draws` | `Union{Nothing,AbstractMatrix}` | `nothing` | Pre-drawn ``T \times n_\varepsilon`` innovations in **unit-variance (`1σ`) units** (`Z ~ N(0, 1)`) for `simulate`, because `sol.impact` already incorporates declared shock standard deviations ``\sigma`` |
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
