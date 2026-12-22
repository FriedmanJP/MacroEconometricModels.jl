# [State-Space Invertibility Diagnostics](@id abcd_invertibility)

Structural VAR identification assumes that the econometrician can recover the structural shocks of a dynamic stochastic general equilibrium model from current and past histories of a finite set of observables. **MacroEconometricModels.jl** maps linear perturbation and heterogeneous-agent solutions into canonical ABCD state-space form (`to_abcd`), tests Poor Man's Invertibility and Rosenbrock transmission zeros (`check_invertibility`), constructs the steady-state Kalman innovations representation (`innovations_representation`), evaluates finite-horizon shock recoverability (`shock_recoverability`), decomposes finite-lag SVAR truncation distortions (`compare_dsge_svar_irf`), and searches candidate observable subsets for invertible combinations (`search_invertible_observables`).

```@setup abcd_inv
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(2026)

lwy = @model LeeperWalkerYangFF linear=true begin
    @parameters begin
        rho_y   = 0.75
        rho_tau = 0.60
        phi_tau = 0.35
        rho_c   = 0.70
        psi_cy  = 0.55
        psi_ct  = 0.15
        beta_b  = 0.95
        theta_q = 0.80
        psi_y   = 0.30
    end
    @variables y, tau, c, q_b
    @shocks eps_y, eps_news
    @equations begin
        :tax    => tau[t] = rho_tau * tau[t - 1] + eps_news[t - 4]
        :output => y[t]   = rho_y * y[t - 1] - phi_tau * tau[t] + eps_y[t]
        :consum => c[t]   = rho_c * c[t - 1] + psi_cy * y[t] - psi_ct * tau[t]
        :bond   => q_b[t] = beta_b * 𝔼[q_b[t + 1]] - theta_q * tau[t] + psi_y * y[t]
    end
end
lwy_sol = solve(lwy; method=:gensys)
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
srch  = search_invertible_observables(sol, k; candidates=cand_list, must_include=Symbol[],
                                      target_shocks=1:nshocks(sol), max_combinations=2000,
                                      reduction=:minimal, abcd_tol=1e-10, tol=1e-8, rcond_tol=1e-12)
```

## Quick Start

Extract the minimal ABCD state-space representation of the 4-quarter fiscal-foresight DSGE economy of [leeper_walker_yang2013](@citet) observing output and tax rates (`[:y, :tau]`), where `CanonicalLagLeadPass` automatically augments the anticipated shock `eps_news[t - 4]` into a four-state news chain:

```@example abcd_inv
lwy_abcd = to_abcd(lwy_sol, [:y, :tau]; reduction=:minimal)
report(lwy_abcd)
```

Test whether structural shocks are recoverable from current and past histories of output and taxes alone:

```@example abcd_inv
lwy_inv = check_invertibility(lwy_abcd)
report(lwy_inv)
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

### Forward-Looking Asset Prices Restore Invertibility

Because taxes move only four quarters after the legislative news shock `eps_news`, neither output nor consumption nor current tax rates react on impact, leaving ``D`` rank-deficient (`:non_invertible_singular_D`). Replacing `tau` with the forward-looking bond price `q_b` (which discounts the entire expected future tax stream) restores full rank and strict invertibility (``\rho(M) < 1``):

```@example abcd_inv
lwy_inv_qb = check_invertibility(lwy_sol, [:y, :q_b]; reduction=:minimal)
report(lwy_inv_qb)
```

### Innovations Representation

Solving the steady-state discrete algebraic Riccati equation via `innovations_representation` maps the non-invertible fiscal-foresight `ABCDSystem` to its unique minimum-phase Wold innovations state space:

```@example abcd_inv
lwy_innov = innovations_representation(lwy_abcd)
report(lwy_innov)
```

### Shock Recoverability

Evaluating `shock_recoverability` reports the Kalman-smoother ``R_j^2(h)`` profile across structural shocks and future observation leads: for `[:y, :tau]`, the contemporaneous recoverability of `eps_news` is ``R^2(0) = 0`` through lead ``h = 3`` and jumps cleanly to ``R^2(4) = 1`` once tax realizations arrive four quarters later:

```@example abcd_inv
lwy_rec = shock_recoverability(lwy_abcd; max_lead=6)
report(lwy_rec)
```

### Finite-Lag SVAR Distortion Audit

Even after accounting for Wold innovations, estimating a finite-lag ``\text{VAR}(p)`` introduces lag-truncation bias relative to the population ``\text{VAR}(\infty)`` [ravenna2007](@cite). Run `compare_dsge_svar_irf` to separate non-invertibility error (DSGE versus Wold innovations), finite-lag truncation error (Wold versus population ``\text{VAR}(p)``), and total impulse-response distortion:

```@example abcd_inv
lwy_audit = compare_dsge_svar_irf(lwy_abcd, 4, 16)
report(lwy_audit)
```

### Observable Subset Search

When designing an empirical SVAR, `search_invertible_observables` ranks candidate size-``k`` observable combinations by invertibility status, worst-case contemporaneous recoverability ``\min_j R_j^2(0)``, spectral radius ``\rho``, and conditioning of ``D``. Holding output fixed (`must_include=[:y]`), the search ranks `[:y, :q_b]` first as the unique invertible pair:

```@example abcd_inv
srch = search_invertible_observables(lwy_sol, 2;
    candidates=[:y, :tau, :c, :q_b],
    must_include=[:y])
report(srch)
```

Converting `lwy_abcd` via `to_state_space(to_dsge_state_space(lwy_abcd))` produces a standard `StateSpaceModel` compatible with Kalman filtering, smoothing, and log-likelihood evaluation. For larger medium-scale New Keynesian invertibility comparisons (for example, levels versus first-differenced growth rates), pre-packaged specifications such as `Presets.smets_wouters_2007()` follow the identical workflow.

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
