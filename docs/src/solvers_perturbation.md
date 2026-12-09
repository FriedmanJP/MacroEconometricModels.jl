# [Perturbation & Linear Solvers](@id solvers_perturbation)

First-order linear rational expectations solvers and higher-order pruned perturbation methods compute local approximations to the equilibrium policy functions of compiled `Economy` models around their deterministic steady state. This page covers steady-state computation and Implicit Function Theorem sensitivities (`steady_state`, `steady_state_sensitivity`), single-pass automatic-differentiation linearization (`linearize`), first-order solvers (`:gensys`, `:blanchard_kahn`, `:klein`), second- and third-order pruned perturbation (`:perturbation`), canonical ABCD state-space conversion and invertibility diagnostics (`to_abcd`, `check_invertibility`, `to_dsge_state_space`, `to_state_space`), and post-solution analysis (`irf`, `fevd`, `historical_decomposition`, `simulate`, `determinacy_region`).

```@setup solv_pert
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
# Steady state, exact sensitivities, and AD linearization
ss   = steady_state(econ::Economy; initial_guess=nothing, solver=nothing,
                    constraints=nothing, algorithm=nothing, validate=true, tol=1e-10)
S_θ  = steady_state_sensitivity(econ::Economy, ss=steady_state(econ))
ld   = linearize(econ::Economy; ss=nothing)

# First-order and higher-order perturbation solvers
sol  = solve(econ::Economy; method=:auto, order=1, ss=nothing, kwargs...)
sol  = solve(econ::Economy, Perturbation(; order=1, method=:gensys); ss=nothing, kwargs...)
psol = perturbation_solver(econ::Economy; order=2, method=:gensys,
                           sylvester_method=:auto, sylvester_tol=1e-8,
                           gmres_tol=1e-8, gmres_max_outer=20)
pss  = pruned_state_space(psol::PerturbationSolution)

# Direct matrix-level first-order solvers
res  = gensys(Gamma0, Gamma1, C, Psi, Pi; div=1.0+1e-8, cluster_tol=1e-6, rank_rtol=1e-8)
sol  = blanchard_kahn(ld::LinearDSGE, econ::Economy; div=1.0+1e-8, cluster_tol=1e-6, sparse=:auto)
sol  = klein(ld::LinearDSGE, econ::Economy; div=1.0+1e-8, cluster_tol=1e-6, sparse=:auto)

# Canonical ABCD state-space, invertibility, and StateSpaceModel bridge
abcd = to_abcd(sol, observables=Symbol[]; measurement_error=nothing,
               reduction=:predetermined, tol=1e-10)
invr = check_invertibility(abcd::ABCDSystem; tol=1e-8, max_var_lags=50)
ssm  = to_state_space(to_dsge_state_space(abcd; d=nothing, H=nothing, Q=nothing))

# Post-solution dynamics and determinacy mapping
ir   = irf(sol, horizon; irf_type=:analytical, n_draws=500, shock_size=1.0)
fv   = fevd(sol, horizon; unconditional=false)
hd   = historical_decomposition(sol, data, observables; states=:observables,
                                measurement_error=nothing)
sim  = simulate(sol, T_periods; shock_draws=nothing, rng=Random.default_rng(), antithetic=false)
dm   = determinacy_region(econ::Economy; params, grids, method=:gensys, div=1.0+1e-8)
```

## Quick Start

Solve the compiled real business cycle `Economy` to first order using Sims's `:gensys` solver and display its equilibrium summary:

```@example solv_pert
sol = solve(rbc; method=:gensys)
report(sol)
```

Compute a second-order pruned perturbation solution and inspect its precautionary variance corrections (`hσσ`, `gσσ`):

```@example solv_pert
psol2 = solve(rbc, Perturbation(; order=2))
(order = psol2.order, determined = is_determined(psol2),
 h_ss = round.(psol2.hσσ; digits=4), g_ss = round.(psol2.gσσ; digits=4))
```

Solve the medium-scale New Keynesian preset `Presets.smets_wouters_2007()` and verify determinacy across all 40 endogenous variables and 7 structural shocks:

```@example solv_pert
sw = Presets.smets_wouters_2007()
sw_sol = solve(sw; method=:gensys)
(n_vars = nvars(sw_sol), n_shocks = nshocks(sw_sol),
 determined = is_determined(sw_sol), stable = is_stable(sw_sol),
 max_eig = round(maximum(abs, sw_sol.eigenvalues); digits=4))
```

## Specification & Usage

### Steady State, Linearization & First-Order Solvers

Given a nonlinear rational expectations system ``f(y_t, y_{t-1}, \mathbb{E}_t[y_{t+1}], \varepsilon_t; \theta) = 0`` with shock covariance ``\Sigma_\varepsilon(\theta) = L_\varepsilon L_\varepsilon'``, `steady_state` solves ``f(\bar{y}, \bar{y}, \bar{y}, 0; \theta) = 0`` via analytical `@steady_state` evaluation (validated against `SS_RESIDUAL_TOL = 1e-6`), joint `@calibrate` targeting, or the built-in pure-Julia Powell Dogleg Trust-Region solver with exact `ForwardDiff` Jacobians. Expanding around ``\bar{y}`` in a single `ForwardDiff` pass over the compiled `TapeKernel`, `linearize` produces the Sims canonical form [sims2002](@cite):

```math
\Gamma_0 \, \hat{y}_t = \Gamma_1 \, \hat{y}_{t-1} + C + \Psi \, \varepsilon_t + \Pi \, \eta_t
```

where:
- ``\hat{y}_t = y_t - \bar{y}`` is the ``n \times 1`` vector of endogenous variable deviations (or levels when `linear=true`)
- ``\Gamma_0 = J_{\text{cur}}`` and ``\Gamma_1 = -J_{\text{lag}}`` are the ``n \times n`` contemporaneous and lagged Jacobians
- ``C`` is the ``n \times 1`` constant vector (zero around a nonlinear steady state; ``-f(\bar{y},\bar{y},\bar{y},0;\theta)`` for pre-linearized models with drift)
- ``\Psi = -J_{\text{shock}} L_\varepsilon`` is the ``n \times n_\varepsilon`` shock loading incorporating `@shocks` standard deviations and `corr(...)` factors
- ``\Pi = -J_{\text{lead}, \text{fwd}}`` is the ``n \times n_\eta`` expectation-error loading restricted to the ``n_\eta`` distinct lead variables, with ``\eta_t = y_{\text{fwd}, t} - \mathbb{E}_{t-1}[y_{\text{fwd}, t}]``

First-order solvers reduce the canonical system to the stable state-space law of motion ``\hat{y}_t = G_1 \hat{y}_{t-1} + C_{\text{sol}} + \text{impact} \cdot \varepsilon_t`` using `:gensys` [sims2002](@cite), `:blanchard_kahn` [blanchard_kahn1980](@cite), or `:klein` [klein2000](@cite). All three agree to machine precision on determinate systems and feed directly into `irf`, `fevd`, `simulate`, and Kalman-smoother `historical_decomposition`.

```@example solv_pert
ss_rbc = steady_state(rbc)
S_theta = steady_state_sensitivity(rbc, ss_rbc)
sol_g = solve(rbc; ss=ss_rbc, method=:gensys)
sol_k = solve(rbc; ss=ss_rbc, method=:klein)
sol_b = solve(rbc; ss=ss_rbc, method=:blanchard_kahn)
(max_diff_klein = maximum(abs, sol_g.G1 .- sol_k.G1),
 max_diff_bk = maximum(abs, sol_g.G1 .- sol_b.G1),
 dK_dbeta = round(S_theta[3, 1]; digits=2),
 uncond_std = round.(sqrt.(diag(sol_g.Sigma)); digits=4))
```

All three first-order solvers recover identical transition matrices ``G_1`` and shock impacts, while `steady_state_sensitivity` differentiates steady-state capital with respect to ``\beta`` directly via the Implicit Function Theorem without finite differences, and `sol.Sigma` evaluates the unconditional covariance from the discrete Lyapunov equation ``\Sigma_y = G_1 \Sigma_y G_1' + \text{impact}\cdot\text{impact}'``. Passing a simulated sample to `historical_decomposition` extracts smoothed structural shocks via the Kalman smoother and verifies exact additivity:

```@example solv_pert
sim_rbc = simulate(sol_g, 80; rng=rng)
hd_rbc = historical_decomposition(sol_g, sim_rbc, [:Y])
(hd_method = hd_rbc.method,
 hd_exact = verify_decomposition(hd_rbc),
 irf_y_impact = round(irf(sol_g, 20).values[1, 1, 1]; digits=4))
```

```julia
plot_result(irf(sol_g, 40))
plot_result(fevd(sol_g, 40))
```

![DSGE first-order impulse responses](assets/plots/dsge_irf.svg)
![DSGE first-order impulse responses (dark)](assets/plots/dsge_irf_dark.svg)

![DSGE forecast error variance decomposition](assets/plots/dsge_fevd.svg)
![DSGE forecast error variance decomposition (dark)](assets/plots/dsge_fevd_dark.svg)

### Higher-Order Pruned Perturbation

First-order approximations impose certainty equivalence, zeroing out precautionary savings, risk premia, and state-dependent volatility responses. Setting `method=:perturbation` with `order=2` or `order=3` (or `solve(econ, Perturbation(; order=3))`) computes the Taylor expansion in the innovations vector ``v_t = [\hat{x}_{t-1}; \varepsilon_t]`` around the deterministic steady state [schmitt_grohe_uribe2004](@cite), [andreasen_etal2018](@cite):

```math
z_t = \bar{z} + f_v v_t + \tfrac{1}{2} f_{vv} (v_t \otimes v_t) + \tfrac{1}{2} f_{\sigma\sigma} \sigma^2 + \tfrac{1}{6} f_{vvv} (v_t \otimes v_t \otimes v_t) + \tfrac{1}{2} f_{\sigma\sigma v} \sigma^2 v_t + \tfrac{1}{6} f_{\sigma\sigma\sigma} \sigma^3
```

where:
- ``z_t`` is the stacked vector of predetermined states ``x_t`` (coefficients ``h_x, h_{xx}, h_{\sigma\sigma}, h_{xxx}, h_{\sigma\sigma x}, h_{\sigma\sigma\sigma}``) and jump controls ``y_t`` (coefficients ``g_x, g_{xx}, g_{\sigma\sigma}, g_{xxx}, g_{\sigma\sigma x}, g_{\sigma\sigma\sigma}``)
- ``v_t = [\hat{x}_{t-1}; \varepsilon_t]`` stacks lagged state deviations and unit-variance structural shocks (dimension ``n_v = n_x + n_\varepsilon``)
- ``f_{vv}`` (``n \times n_v^2``) and ``f_{vvv}`` (``n \times n_v^3``) are flattened quadratic and cubic Kronecker-product policy tensors
- ``f_{\sigma\sigma}`` shifts the stochastic steady state (precautionary savings), ``f_{\sigma\sigma v}`` captures state-dependent risk adjustments at order 3, and ``f_{\sigma\sigma\sigma} = 0`` under symmetric Gaussian shocks

Unpruned simulation of order-2 and order-3 polynomial rules introduces spurious explosive higher-order fixed points. `pruned_state_space` constructs the canonical pruned recursion [kim_kim_schaumburg_sims2008](@cite), [andreasen_etal2018](@cite) shared by `simulate`, Monte Carlo generalized impulse responses (`irf(...; irf_type=:girf)`), analytical moments, and asymptotic second-order `fevd(...; unconditional=true)`.

```@example solv_pert
pss2 = pruned_state_space(psol2)
girf2 = irf(psol2, 20; irf_type=:girf, n_draws=40)
sim2 = simulate(psol2, 200; antithetic=true, rng=rng)
report(pss2)
```

In the RBC economy, second-order uncertainty induces a positive precautionary shift in capital (``h_{\sigma\sigma} > 0``) and a matching reduction in steady-state consumption (``g_{\sigma\sigma} < 0``), while order-3 tensors (`hxxx`, `gxxx`, `hσσx`, `gσσx`) capture asymmetric responses to large shocks and state-dependent volatility effects. Because `simulate` steps through `pruned_state_space`, simulated paths remain globally bounded even over long horizons. For third-order solutions and plotting:

```julia
psol3 = perturbation_solver(rbc; order=3, sylvester_method=:kamenik)
girf3 = irf(psol3, 20; irf_type=:girf, n_draws=200)
plot_result(girf3)
```

![Higher-order generalized impulse responses](assets/plots/dsge_girf.svg)
![Higher-order generalized impulse responses (dark)](assets/plots/dsge_girf_dark.svg)

### ABCD State-Space, Invertibility & Medium-Scale Models

To test whether structural shocks are recoverable from current and past histories of a chosen observable vector—the prerequisite for structural VAR identification—`to_abcd` extracts the canonical state-space form of [fernandez_villaverde_rubio_ramirez_sargent_watson2007](@cite):

```math
x_{t+1} = c_{\text{state}} + A x_t + B w_{t+1}, \qquad y_{t+1} = d_{\text{obs}} + C x_t + D w_{t+1}, \qquad M = A - B D^{-1} C
```

where:
- ``x_t`` is the ``n \times 1`` minimal or predetermined state vector (`reduction=:predetermined`, `:minimal`, or `:none`)
- ``y_{t+1}`` is the ``k \times 1`` vector of selected observables and ``w_{t+1}`` is the ``m \times 1`` vector of unit-variance shocks (augmented with measurement errors if supplied)
- ``A, B, C, D`` are the state transition, state shock-impact, observation loading, and contemporaneous observable impact matrices
- ``M = A - B D^{-1} C`` is the square-system state-error feedback matrix whose eigenvalues govern the Poor Man's Invertibility Condition (``\max_i |\lambda_i(M)| < 1``)

For tall systems (``k > m`` with full column rank ``D``) or delayed-impact news-shock systems (`rank(D) < m`), `check_invertibility` computes the invariant transmission zeros of the Rosenbrock pencil ``P(z) = [A - zI_n \;\; B;\; C \;\; D]`` via orthogonal staircase deflation [komunjer_ng2011](@cite). Converting an `ABCDSystem` through `to_dsge_state_space` and `to_state_space` yields a standard `StateSpaceModel` compatible with the package's Kalman filter and smoother.

```@example solv_pert
sw_lvl_obs = [:y, :c, :inve, :w, :pinf, :r, :lab]
sw_grw_obs = [:dy, :dc, :dinve, :dw, :pinfobs, :robs, :labobs]
sw_abcd = to_abcd(sw_sol, sw_lvl_obs; reduction=:minimal)
sw_inv_lvl = check_invertibility(sw_abcd)
sw_inv_grw = check_invertibility(sw_sol, sw_grw_obs)
sw_ssm = to_state_space(to_dsge_state_space(sw_abcd))
report(sw_inv_lvl)
```

```@example solv_pert
(minimal_states = nstates(sw_abcd), square = is_square(sw_abcd),
 level_status = sw_inv_lvl.status, level_max_mod = round(sw_inv_lvl.max_modulus; digits=4),
 growth_status = sw_inv_grw.status, growth_max_mod = round(sw_inv_grw.max_modulus; digits=4),
 ssm_type = typeof(sw_ssm))
```

In `Presets.smets_wouters_2007()` [smets_wouters2007](@cite), the 40-variable model (33 core structural equations when `include_observables=false`) driven by 7 structural shocks compresses cleanly under `reduction=:minimal` while preserving exact impulse responses and population autocovariances. On the seven level observables `sw_lvl_obs`, Poor Man's Invertibility holds strictly (``|\lambda_{\max}(M)| \approx 0.977 < 1``), whereas first-differenced growth observables `sw_grw_obs` place a transmission zero on the unit circle (`:borderline_unit_circle`, ``|\lambda_{\max}| = 1``). Piping through `to_dsge_state_space` and `to_state_space` exposes the identical linear Gaussian system as a `StateSpaceModel`.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:auto` | Solver in `solve`: `:auto` (`:gensys` at `order=1`, `:perturbation` at `order > 1`), `:gensys`, `:blanchard_kahn`, `:klein`, `:perturbation` |
| `order` | `Int` | `1` (`solve`), `2` (`perturbation_solver`) | Perturbation expansion order (`1`, `2`, or `3`) |
| `ss` | `Union{Nothing,EconomySteadyState}` | `nothing` | Precomputed steady state reused across solves and linearizations |
| `initial_guess` | `Union{Nothing,AbstractVector}` | `nothing` | Initial steady-state vector passed to `steady_state` |
| `validate` | `Bool` | `true` | Validate `@steady_state` and solved steady-state residuals against `SS_RESIDUAL_TOL` |
| `tol` | `Real` | `1e-10` (`steady_state`/`to_abcd`), `1e-8` (`check_invertibility`) | Residual convergence tolerance or numerical rank cutoff |
| `div` | `Real` | `1.0 + 1e-8` | Stable/unstable eigenvalue modulus boundary (Sims unit-root convention) |
| `cluster_tol` | `Real` | `1e-6` | Warning threshold when multiple eigenvalues cluster near the unit circle |
| `rank_rtol` | `Real` | `1e-8` | Scale-relative SVD tolerance for Sims existence and uniqueness rank tests |
| `sparse` | `Union{Bool,Symbol}` | `:auto` | Sparse Newton-GMRES Klein routing (`:auto` activates for ``n \ge 400`` and density ``\le 0.05``) |
| `sylvester_method` | `Symbol` | `:auto` | Order-2/3 Kronecker-Sylvester solver (`:auto`, `:kamenik`, `:dense`, `:gmres`) |
| `sylvester_tol` | `Real` | `1e-8` | Relative residual certification gate for generalized-Schur Sylvester solves |
| `gmres_tol` | `Real` | `1e-8` | Relative tolerance for matrix-free GMRES Sylvester fallback |
| `gmres_max_outer` | `Int` | `20` | Maximum outer GMRES restarts on the fallback path |
| `irf_type` | `Symbol` | `:analytical` | IRF mode for `PerturbationSolution`: `:analytical` (first-order) or `:girf` (Monte Carlo) |
| `n_draws` | `Int` | `500` | Monte Carlo replications for perturbation GIRFs |
| `shock_size` | `Real` | `1.0` | Impulse magnitude in structural shock standard deviations |
| `unconditional` | `Bool` | `false` | Compute asymptotic order-2 pruned FEVD via augmented Lyapunov when `true` |
| `antithetic` | `Bool` | `false` | Use antithetic shock variates in `simulate(::PerturbationSolution, ...)` |
| `reduction` | `Symbol` | `:predetermined` | State reduction in `to_abcd`: `:predetermined`, `:minimal` (Kalman staircase), or `:none` |
| `max_var_lags` | `Int` | `50` | Number of convergent `VAR(∞)` lag matrices ``\Pi_j = C M^{j-1} B D^{-1}`` computed when invertible |
| `states` | `Symbol` | `:observables` | Target series in `historical_decomposition`: `:observables` or `:all` |
| `measurement_error` | `Union{Nothing,Symbol,AbstractVector}` | `nothing` | Observation noise SDs, `:auto` (10% of series variance), or `nothing` (requires ``n_{\text{obs}} \le n_\varepsilon``) |

## Stored Results

| Type | Key Fields | Accessors & Reporting |
|---|---|---|
| `EconomySteadyState{T,E}` | `values::Vector{T}` (solver scale), `original::Vector{T}` (user levels), `params::Vector{T}` (solved `@calibrate` free parameters), `residual_norm::T`, `converged::Bool`, `economy::E` | `show`, `linearize(ss)`, `solve(ss)` |
| `LinearDSGE{T}` | `Gamma0::Matrix{T}`, `Gamma1::Matrix{T}`, `C::Vector{T}`, `Psi::Matrix{T}`, `Pi::Matrix{T}`, `spec` | `show`, `blanchard_kahn(ld, econ)`, `klein(ld, econ)` |
| `DSGESolution{T}` | `G1::Matrix{T}`, `impact::Matrix{T}`, `C_sol::Vector{T}`, `eu::Vector{Int}`, `method::Symbol`, `eigenvalues::Vector{ComplexF64}`, `linear::LinearDSGE{T}` | `report`, `sol.Sigma` (Lyapunov covariance), `nvars`, `nshocks`, `is_determined`, `is_stable`, `irf`, `fevd`, `simulate`, `historical_decomposition`, `to_abcd` |
| `PerturbationSolution{T}` | `order::Int`, `gx`, `hx`, `gxx`, `hxx`, `gσσ`, `hσσ`, `gxxx`, `hxxx`, `gσσx`, `hσσx`, `gσσσ`, `hσσσ`, `eta`, `steady_state`, `state_indices`, `control_indices`, `eu` | `report`, `nvars`, `nstates`, `ncontrols`, `nshocks`, `is_determined`, `is_stable`, `pruned_state_space`, `irf`, `fevd`, `simulate`, `analytical_moments`, `to_abcd` |
| `PrunedStateSpace{T}` | `order`, `nx`, `ny`, `n_eps`, `hx_state`, `eta_x`, `gx_state`, `eta_y`, `hxx`, `gxx`, `hss`, `gss`, `hxxx`, `gxxx`, `hssx`, `gssx`, `hsss`, `gsss`, `steady_state` | `report` |
| `ABCDSystem{T}` | `A`, `B`, `C`, `D`, `c_state`, `d_obs`, `state_names`, `obs_names`, `shock_names` | `report`, `nstates`, `nobservables`, `nshocks`, `nvars`, `is_square`, `is_stable`, `irf`, `fevd`, `analytical_moments`, `check_invertibility`, `to_dsge_state_space` |
| `InvertibilityResult{T}` | `invertible::Bool`, `status::Symbol`, `max_modulus::T`, `zero_re`, `zero_im`, `n_unstable`, `n_infinite_zeros`, `M`, `Omega`, `var_lag_matrices`, `rank_D` | `report`, `is_invertible`, `StatsAPI.pvalue`, dynamic properties `.eigenvalues`, `.transmission_zeros`, `.rho`, `.Pi` |
| `DeterminacyMap{T}` | `params::Vector{Symbol}`, `axes::Vector{Vector{T}}`, `verdict::Matrix{Int}`, `eu::Array{Int,3}`, `failures::Dict`, `div::Float64`, `method::Symbol` | `report`, `determinacy_boundary`, `determinacy_label`, `DETERMINACY_CODES` |

## Methods & Formulas

### Companion-QZ Core & Sims Rank Conditions

All three linear solvers recast ``f_{\text{lead}} \mathbb{E}_t[\hat{y}_{t+1}] + f_0 \hat{y}_t + f_1 \hat{y}_{t-1} + f_\varepsilon \varepsilon_t = 0`` as the quadratic matrix equation ``f_{\text{lead}} G^2 + f_0 G + f_1 = 0`` and solve its ``2n \times 2n`` companion pencil via ordered generalized Schur (QZ) decomposition. `:gensys` first runs an undetermined-coefficients fixed-point iteration ``G_{k+1} = -(f_0 + f_{\text{lead}} G_k)^{-1} f_1`` (robust to many static equations) and accepts it only when both the quadratic residual and spectral radius certify (`max|eig(G)| < div`); otherwise it takes the companion-QZ solvent directly. For large sparse systems (``n \ge 400``, density ``\le 0.05``), `sparse=:auto` routes the solvent through quadratic Newton with matrix-free GMRES before verifying stability.

Determinacy `eu = [exist, unique]` is tested directly on the Sims augmented canonical pencil rather than by naive Blanchard–Kahn root counting: existence requires ``\text{col span}(Q_2 \Psi) \subseteq \text{col span}(Q_2 \Pi)`` and uniqueness requires ``\text{row span}(Q_1 \Pi) \subseteq \text{row span}(Q_2 \Pi)``, evaluated via principal angles at relative tolerance `rank_rtol`.

### Exact Nested-AD Higher-Order Tensors & Pruned Recursion

Order-2 Hessians and order-3 derivative tensors are evaluated via nested `ForwardDiff` over the stacked residual map (zero finite-difference truncation error). The resulting generalized Sylvester equations ``f_c X + f_f X M^{\otimes d} = -\text{RHS}_d`` (``d = 2, 3``) are solved via complex generalized-Schur triangular back-substitution [kamenik2005](@cite), falling back to dense LU or matrix-free GMRES when `sylvester_tol` is not certified. Pruning decomposes the state deviation into ``\hat{x}_t = x_t^f + x_t^s + x_t^{rd}`` with shocks entering only the first-order component ``v_t^f = [x_{t-1}^f; \varepsilon_t]``, and evaluates controls on the lagged pruned blocks so orders 2 and 3 reproduce order 1 identically on linear economies.

### Determinacy Sweeps & Typed Error Diagnostics

`determinacy_region` sweeps one or two policy parameters in parallel across threads and classifies every grid point as determinate (`1`, `eu == [1, 1]`), indeterminate (`0`, `eu == [1, 0]`), no stable solution (`-1`, `eu[1] == 0`), or failed (`-2`). Solver failures raise typed subtypes of `MacroModelError`:

- `DSGESolveError`: raised when `steady_state` fails to converge, when an analytical `@steady_state` override violates `SS_RESIDUAL_TOL`, or during Bayesian likelihood evaluations at non-determinate draws.
- `SpecificationError`: raised when equation and endogenous variable counts mismatch, or when a `@calibrate` target is not a free parameter.
- `StochasticSingularityError`: raised in `historical_decomposition` when ``n_{\text{obs}} > n_\varepsilon`` with `measurement_error=nothing`.

```@example solv_pert
dm = determinacy_region(nk; params=:φ_π, grids=range(0.4, 2.0; length=17))
infeasible = @model InfeasibleSS begin
    @parameters c0 = 1.0
    @variables y
    @shocks ε
    @equations begin
        :eq => y[t] = y[t - 1] + c0 + ε[t]
    end
end
caught_err = try
    steady_state(infeasible)
    nothing
catch e
    typeof(e)
end
(boundary = round.(determinacy_boundary(dm); digits=3),
 caught = caught_err)
```

In the New Keynesian economy, `determinacy_boundary(dm)` locates the Taylor-principle threshold near ``\phi_\pi \approx 1`` (up to half a grid step), while attempting to solve a steady-state system with an inconsistent drift raises a catchable `DSGESolveError`.

## References

- [andreasen_etal2018](@cite)
- [blanchard_kahn1980](@cite)
- [fernandez_villaverde_rubio_ramirez_sargent_watson2007](@cite)
- [kamenik2005](@cite)
- [kim_kim_schaumburg_sims2008](@cite)
- [klein2000](@cite)
- [komunjer_ng2011](@cite)
- [schmitt_grohe_uribe2004](@cite)
- [sims2002](@cite)
- [smets_wouters2007](@cite)

**See also:** [DSL & Model Specification](@ref dsl_overview), [Global, Constrained & Perfect-Foresight Solvers](@ref solvers_global), [Structural Estimation & Bayesian DSGE](@ref structural_estimation), [Policy Counterfactuals](@ref policy_counterfactuals), [Heterogeneous-Agent Models](@ref heterogeneous_agents), [Migration Guide (v2.0)](@ref dsge_migration_v2).
