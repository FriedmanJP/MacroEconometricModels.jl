# [State-Space Invertibility Diagnostics](@id abcd_invertibility)

Structural VAR identification assumes that the econometrician can recover the structural shocks of a dynamic stochastic general equilibrium model from current and past histories of a finite set of observables. **MacroEconometricModels.jl** maps linear perturbation and heterogeneous-agent solutions into canonical ABCD state-space form (`to_abcd`), tests Poor Man's Invertibility and Rosenbrock transmission zeros (`check_invertibility`), constructs the steady-state Kalman innovations representation (`innovations_representation`), evaluates finite-horizon shock recoverability (`shock_recoverability`), decomposes finite-lag SVAR truncation distortions (`compare_dsge_svar_irf`), and searches candidate observable subsets for invertible combinations (`search_invertible_observables`).

```@setup abcd_inv
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(2026)

sw = Presets.smets_wouters_2007()
sw_sol = solve(sw; method=:gensys)
sw_lvl_obs = [:y, :c, :inve, :w, :pinf, :r, :lab]
sw_grw_obs = [:dy, :dc, :dinve, :dw, :pinfobs, :robs, :labobs]
```

## Syntax

```julia
# Canonical ABCD extraction and StateSpaceModel bridge
abcd  = to_abcd(sol, observables=Symbol[]; measurement_error=nothing,
                reduction=:predetermined, tol=1e-10)
ssm   = to_state_space(to_dsge_state_space(abcd; d=nothing, H=nothing, Q=nothing))

# Invertibility, innovations representation, and recoverability
invr  = check_invertibility(abcd::ABCDSystem; tol=1e-8, max_var_lags=50)
invr  = check_invertibility(sol, observables=Symbol[]; measurement_error=nothing,
                            reduction=:predetermined, abcd_tol=1e-10, tol=1e-8, max_var_lags=50)
ok    = is_invertible(abcd::ABCDSystem; tol=1e-8)
innov = innovations_representation(abcd::ABCDSystem; rcond_tol=1e-12)
rec   = shock_recoverability(abcd::ABCDSystem; max_lead=12, rcond_tol=1e-12)

# Population VAR projection, IRF distortion audit, and observable search
pvar  = population_var(abcd::ABCDSystem, p::Int; n_obs_effective=1000, unit_root_damping=1e-5)
audit = compare_dsge_svar_irf(abcd::ABCDSystem, p::Int=4, horizon::Int=20;
                              identification=:best_rotation, n_obs_effective=1000,
                              unit_root_damping=1e-5, rcond_tol=1e-12)
srch  = search_invertible_observables(sol, k; candidates=..., must_include=Symbol[],
                                      target_shocks=1:nshocks(sol), max_combinations=2000,
                                      reduction=:minimal, abcd_tol=1e-10, tol=1e-8, rcond_tol=1e-12)
```

## Quick Start

Extract the minimal ABCD state-space representation of the medium-scale New Keynesian model of [smets_wouters2007](@citet) on its seven level macroeconomic observables and report the system dimensions:

```@example abcd_inv
sw_abcd = to_abcd(sw_sol, sw_lvl_obs; reduction=:minimal)
report(sw_abcd)
```

Test whether structural shocks are recoverable from current and past histories of those seven level series:

```@example abcd_inv
sw_inv_lvl = check_invertibility(sw_abcd)
report(sw_inv_lvl)
```

## Model Specification

Following [fernandez_villaverde_rubio_ramirez_sargent_watson2007](@citet), any linear equilibrium solution paired with a ``k \times 1`` observable selection ``y_t`` driven by ``m`` unit-variance structural shocks ``w_t`` (augmented by measurement errors when supplied) takes the canonical ABCD state-space form:

```math
x_{t+1} = c_{\text{state}} + A x_t + B w_{t+1}, \qquad y_{t+1} = d_{\text{obs}} + C x_t + D w_{t+1}, \qquad \mathbb{E}[w_t w_t'] = I_m
```

where:
- ``x_t \in \mathbb{R}^{n}`` is the predetermined or minimal controllable-observable state vector (`reduction=:predetermined`, `:minimal`, or `:none`),
- ``A \in \mathbb{R}^{n \times n}`` and ``B \in \mathbb{R}^{n \times m}`` govern state persistence and shock propagation,
- ``C \in \mathbb{R}^{k \times n}`` and ``D \in \mathbb{R}^{k \times m}`` map states and contemporaneous innovations onto the observable vector ``y_{t+1}``,
- ``c_{\text{state}}`` and ``d_{\text{obs}}`` are the constant state and observable intercepts.

When the system is square (``k = m``) and ``D`` is nonsingular, solving ``w_{t+1} = D^{-1}(y_{t+1} - d_{\text{obs}} - C x_t)`` yields the state-error feedback recursion ``x_{t+1} = M x_t + B D^{-1} y_{t+1}`` and the Poor Man's Invertibility Condition [fernandez_villaverde_rubio_ramirez_sargent_watson2007](@cite):

```math
M = A - B D^{-1} C, \qquad \rho(M) = \max_i |\lambda_i(M)| < 1 \iff y_t = \sum_{j=1}^{\infty} \Pi_j y_{t-j} + D w_t, \quad \Pi_j = C M^{j-1} B D^{-1}
```

where:
- ``M`` is the ``n \times n`` state-error transition matrix governing whether past observables reconstruct the latent state ``x_t``,
- ``\rho(M) < 1`` guarantees convergence of the infinite-order ``\text{VAR}(\infty)`` lag polynomial ``\{\Pi_j\}_{j \ge 1}`` and exact recoverability of ``w_t`` from current and lagged ``y_t``.

For tall systems (``k > m``) or news-shock economies where ``D`` is rank-deficient, invertibility is governed by the finite invariant transmission zeros of the Rosenbrock system pencil [komunjer_ng2011](@cite) and quantified continuously by the Kalman-smoother shock recoverability metric of [sims2012_news](@citet):

```math
P(z) = \begin{bmatrix} A - z I_n & B \\ C & D \end{bmatrix}, \qquad R_j^2(h) = \operatorname{Var}\!\left(\mathbb{E}\!\left[w_{j,t} \mid y^{t+h}\right]\right) \in [0, 1]
```

where:
- ``P(z)`` is the ``(n + k) \times (n + m)`` Rosenbrock matrix pencil whose finite generalized eigenvalues strictly inside the unit circle certify invertibility,
- ``R_j^2(0)`` measures contemporaneous shock recoverability from current and past data ``y^t`` (``R_j^2(0) = 1`` under fundamentalness), while ``R_j^2(h)`` for ``h > 0`` quantifies information gained from ``h`` future leads [giannone_reichlin2006, sims2012_news](@cite).

## Empirical Usage

### Level versus First-Differenced Observables

While the seven level observables of [smets_wouters2007](@citet) satisfy Poor Man's Invertibility strictly (``\rho(M) < 1``), replacing levels with first-differenced growth rates (`dy`, `dc`, `dinve`, `dw`) places a transmission zero on the unit circle, rendering the growth-rate representation borderline non-invertible:

```@example abcd_inv
sw_inv_grw = check_invertibility(sw_sol, sw_grw_obs)
report(sw_inv_grw)
```

### Innovations Representation

Solving the steady-state discrete algebraic Riccati equation via `innovations_representation` maps any `ABCDSystem` (invertible or non-invertible) to its unique Wold innovations state space:

```@example abcd_inv
sw_innov = innovations_representation(sw_abcd)
report(sw_innov)
```

### Shock Recoverability

Evaluating `shock_recoverability` reports the Kalman-smoother ``R_j^2(h)`` profile across structural shocks and future observation leads:

```@example abcd_inv
sw_rec = shock_recoverability(sw_abcd; max_lead=8)
report(sw_rec)
```

### Finite-Lag SVAR Distortion Audit

Even when an economy is strictly invertible, estimating a finite-lag ``\text{VAR}(p)`` introduces lag-truncation bias relative to the population ``\text{VAR}(\infty)`` [ravenna2007](@cite). Run `compare_dsge_svar_irf` to separate non-invertibility error (DSGE versus Wold innovations), finite-lag truncation error (Wold versus population ``\text{VAR}(p)``), and total impulse-response distortion:

```@example abcd_inv
sw_audit = compare_dsge_svar_irf(sw_abcd, 4, 16)
report(sw_audit)
```

### Observable Subset Search

When designing an empirical SVAR, `search_invertible_observables` ranks candidate size-``k`` observable combinations by invertibility status, worst-case contemporaneous recoverability ``\min_j R_j^2(0)``, spectral radius ``\rho``, and conditioning of ``D``:

```@example abcd_inv
cands = [:y, :c, :inve, :w, :pinf, :r, :lab, :k]
srch = search_invertible_observables(sw_sol, 7; candidates=cands, max_combinations=20)
report(srch; max_rows=8)
```

Converting `sw_abcd` via `to_state_space(to_dsge_state_space(sw_abcd))` produces a standard `StateSpaceModel` compatible with Kalman filtering, smoothing, and log-likelihood evaluation.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `reduction` | `Symbol` | `:predetermined` (`to_abcd`/`check_invertibility`), `:minimal` (`shock_recoverability`/`search_invertible_observables`) | State-dimension reduction: `:predetermined`, `:minimal` (Kalman staircase), or `:none` |
| `measurement_error` | `Union{Nothing,Real,AbstractVector,AbstractMatrix}` | `nothing` | Measurement error standard deviation(s) or covariance appended as auxiliary innovations |
| `tol` | `Real` | `1e-10` (`to_abcd`), `1e-8` (`check_invertibility`/`search_invertible_observables`) | Rank cutoff or unit-circle invertibility boundary tolerance |
| `abcd_tol` | `Real` | `1e-10` | Predetermined-state and Kalman-staircase SVD tolerance in wrapper entry points |
| `max_var_lags` | `Int` | `50` | Number of `VAR(∞)` lag matrices ``\Pi_j = C M^{j-1} B D^{-1}`` stored when invertible |
| `rcond_tol` | `Real` | `1e-12` | Conditioning tolerance for symmetric Moore–Penrose pseudoinverses in Riccati and recoverability routines |
| `max_lead` | `Int` | `12` | Maximum lead horizon ``h`` evaluated in `shock_recoverability` |
| `n_obs_effective` | `Int` | `1000` | Effective sample size attached to the `VARModel` returned by `population_var` |
| `unit_root_damping` | `Real` | `1e-5` | Mild radial damping applied to unit-root states before solving Lyapunov autocovariances |
| `identification` | `Symbol` | `:best_rotation` | SVAR rotation scheme in `compare_dsge_svar_irf` (`:best_rotation`, `:cholesky`, `:sign`) |
| `must_include` | `AbstractVector` | `Symbol[]` | Observables required in every candidate subset during `search_invertible_observables` |
| `max_combinations` | `Int` | `2000` | Combinatorial cap before `search_invertible_observables` switches to beam/greedy search |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `ABCDSystem{T}` | `A`, `B`, `C`, `D`, `c_state`, `d_obs`, `state_names`, `obs_names`, `shock_names` | `report`, `nstates`, `nobservables`, `nshocks`, `nvars`, `is_square`, `is_stable`, `irf`, `fevd`, `analytical_moments`, `check_invertibility`, `to_dsge_state_space` |
| `InvertibilityResult{T}` | `invertible::Bool`, `status::Symbol`, `max_modulus::T`, `zero_re`, `zero_im`, `n_unstable`, `n_infinite_zeros`, `M`, `Omega`, `var_lag_matrices`, `rank_D` | `report`, `is_invertible`, `StatsAPI.pvalue`, `.eigenvalues`, `.transmission_zeros`, `.rho`, `.Pi` |
| `InnovationsRepresentation{T}` | `A`, `K`, `C`, `Sigma_u`, `P`, `abcd`, `converged` | `report`, `irf` |
| `ShockRecoverabilityResult{T}` | `R2_by_lead::Matrix{T}`, `R2_contemp::Vector{T}`, `shock_names`, `max_lead`, `is_invertible` | `report` |
| `DSGEVARIRFAudit{T}` | `p`, `horizon`, `total_l2`, `noninvert_l2`, `truncation_l2`, `max_abs_error`, `irf_dsge`, `irf_wold`, `irf_var` | `report` |
| `ObservableSearchResult{T}` | `observables`, `is_invertible`, `rho`, `min_R2`, `mean_R2`, `cond_D`, `status`, `k`, `n_evaluated`, `total_combinations`, `used_greedy` | `report`, `Tables.jl` / `DataFrame(srch)` |

## Methodology

### Kalman Staircase Minimal Realization

When `reduction=:minimal`, `to_abcd` applies orthogonal Householder–SVD staircase deflation to eliminate uncontrollable modes (states unaffected by ``B``) and unobservable modes (states invisible through ``C``). The resulting minimal state space preserves every population autocovariance, transfer function, and impulse response identically while removing redundant static equations and auxiliary identities that would otherwise inflate the dimension of ``M`` or introduce spurious pencil zeros.

### Rosenbrock Pencil Deflation

For square systems with full-rank ``D``, `check_invertibility` computes the Schur eigenvalues of ``M = A - B D^{-1} C`` directly. For tall systems (``k > m``) or news-shock models where ``D`` is rank-deficient, it deflates infinite transmission zeros from the Rosenbrock pencil ``P(z)`` using orthogonal staircase transformations before extracting finite generalized eigenvalues via QZ decomposition [komunjer_ng2011](@cite).

### Riccati Innovations Filtering

Independently of invertibility, `innovations_representation` solves the discrete algebraic Riccati equation ``P = A P A' + B B' - (A P C' + B D')(C P C' + D D')^{-1}(C P A' + D B')`` to obtain the unique minimum-phase Kalman gain ``K`` and Wold innovation covariance ``\Sigma_u``, which then drive the Kalman-smoother shock recoverability recursion of [sims2012_news](@citet) and the Yule–Walker population ``\text{VAR}(p)`` projection of [ravenna2007](@citet).

### Error Diagnostics

- **`ArgumentError`**: raised for mismatched matrix dimensions in `ABCDSystem`, unknown observable names, invalid `reduction` tokens, non-positive `rcond_tol` or `max_combinations`, or explosive ``A`` matrices (spectral radius exceeding ``1 + 10^{-4}``) in population autocovariance computations.
- **`SingularSystemError`**: raised if a degenerate observation system yields a singular innovation covariance or non-convergent Riccati iteration.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [First-Order Linear Perturbation](@ref first_order_perturbation), [Higher-Order Pruned Perturbation](@ref higher_order_perturbation), [DSGE-VAR Prior Estimation](@ref dsge_var), [State-Space Likelihood Estimation](@ref state_space_likelihood), [Structural Macroeconomics API](@ref api_structural).
