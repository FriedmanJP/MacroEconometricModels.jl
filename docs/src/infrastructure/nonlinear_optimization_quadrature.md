# [Nonlinear Numerical Solvers](@id nonlinear_optimization_quadrature)

Zero-weakdep pure-Julia numerical solvers for smooth optimization, constrained parameter reparameterization, trust-region root finding, Gaussian quadrature, and fixed-point acceleration power every nonlinear estimator and structural equilibrium model in **MacroEconometricModels.jl** [nocedal_wright2006](@cite), [judd1998](@cite). This page documents `ParameterTransform` (`to_unconstrained`, `to_constrained`, `transform_jacobian`, `log_jacobian`) alongside the internal numerical engines in `src/math/`: the unified optimization facade (`optimize.jl`), Powell Dogleg Trust-Region root finder (`nonlinear_solve.jl`), Golub–Welsch and monomial quadrature (`quadrature.jl`), and Anderson fixed-point acceleration (`ri_utils.jl`).

```@setup inf_nonlin
using MacroEconometricModels, DataFrames, LinearAlgebra, Statistics

# US quarterly consumption growth & real 3-month Treasury bill return (FRED-QD, 1980Q1-2007Q4)
# Pre-ZLB window avoiding the post-2008 zero lower bound for Hansen-Singleton CRRA Euler GMM
qd_eu = load_example(:fred_qd)[85:196, :]
gc_raw = qd_eu[2:end, "PCECC96"] ./ qd_eu[1:(end - 1), "PCECC96"]
pi_raw = qd_eu[2:end, "PCECTPI"] ./ qd_eu[1:(end - 1), "PCECTPI"]
R_raw = (1.0 .+ qd_eu[1:(end - 1), "TB3MS"] ./ 400.0) ./ pi_raw
Z_eu = hcat(ones(length(gc_raw) - 2), gc_raw[2:(end - 1)],
            R_raw[2:(end - 1)], gc_raw[1:(end - 2)])
euler_data = (gc_lead = gc_raw[3:end], R_lead = R_raw[3:end], Z = Z_eu)

function euler_moments(theta, d)
    beta, gamma = theta
    u = 100.0 .* (beta .* (d.gc_lead .^ (-gamma)) .* d.R_lead .- 1.0)
    return u .* d.Z
end

# Compact nonlinear RBC model exercising Powell Dogleg Trust-Region steady_state + perturbation
rbc_model = @model MathRBC begin
    @parameters begin
        α = 0.36
        β = 0.99
        δ = 0.025
        ρ = 0.90
        σ = 0.01
    end
    @variables y, c, k, a
    @shocks ε ~ Normal(0, σ)
    @equations begin
        :prod  => y[t] = exp(a[t]) * k[t - 1]^α
        :res   => k[t] = (1 - δ) * k[t - 1] + y[t] - c[t]
        :euler => 1 / c[t] = β * 𝔼[(1 / c[t + 1]) * (α * exp(a[t + 1]) * k[t]^(α - 1) + 1 - δ)]
        :tfp   => a[t] = ρ * a[t - 1] + ε[t]
    end
end
```

## Syntax

```julia
# Smooth constrained-to-unconstrained parameter bijections (exported)
pt    = ParameterTransform(lower::AbstractVector, upper::AbstractVector)
phi   = to_unconstrained(pt, theta)
theta = to_constrained(pt, phi)
J     = transform_jacobian(pt, phi)
lj    = log_jacobian(pt, phi)

# Exported econometric and structural entry points invoking src/math/ solvers
gmm_m = estimate_gmm(moment_fn, theta0, data; weighting=:two_step,
                     bounds=pt, max_iter=100, tol=default_abstol(Float64))
ss    = steady_state(rbc_model)
sol   = solve(rbc_model)
```

## Quick Start

Estimate a bounded Hansen–Singleton CRRA consumption Euler equation [hansen_singleton1982](@cite) with ``\beta \in (0.80, 1.0)`` and ``\gamma \in (0.0, 10.0)`` on quarterly US consumption (`PCECC96`, `PCECTPI`) and 3-month Treasury bills (`TB3MS`) from `:fred_qd` [mccracken_ng2020](@cite), exercising `ParameterTransform` and the unified `ForwardDiff` + `DiffResults` L-BFGS optimization facade (`src/math/optimize.jl`):

```@example inf_nonlin
pt_eu = ParameterTransform([0.80, 0.0], [1.0, 10.0])
gmm_fit = estimate_gmm(euler_moments, [0.99, 0.5], euler_data;
                       weighting=:two_step, hac=true, bounds=pt_eu, max_iter=200)
report(gmm_fit)
```

Solve the nonlinear neoclassical RBC steady state and first-order equilibrium via the pure-Julia Powell Dogleg Trust-Region root finder (`src/math/nonlinear_solve.jl`):

```@example inf_nonlin
sol_rbc = solve(rbc_model)
report(sol_rbc)
```

Verify exact round-trip invertibility and Jacobian consistency on `ParameterTransform` across unbounded, one-sided, and two-sided box intervals:

```@example inf_nonlin
pt_mix = ParameterTransform([-Inf, 0.0, 0.5], [Inf, Inf, 1.0])
theta_in = [1.25, 0.80, 0.96]
phi = to_unconstrained(pt_mix, theta_in)
theta_rt = to_constrained(pt_mix, phi)
J_pt = transform_jacobian(pt_mix, phi)
DataFrame(Parameter = ["Unbounded (-Inf, Inf)", "Positive (0, Inf)", "Bounded (0.5, 1.0)"],
          Original = theta_in,
          Unconstrained_phi = round.(phi; digits=4),
          RoundTrip_Error = round.(abs.(theta_rt .- theta_in); sigdigits=3),
          Jacobian_Diag = round.(diag(J_pt); digits=4))
```

## Model Specification

### Smooth Box Reparameterizations

`ParameterTransform` maps constrained parameter vectors ``\theta \in \prod_i (l_i, u_i)`` bijectively onto ``\phi \in \mathbb{R}^p`` so unconstrained quasi-Newton optimizers and MCMC samplers operate smoothly without boundary violations [nocedal_wright2006](@cite):

```math
\theta_i(\phi_i) = \begin{cases} \phi_i & (-\infty, \infty), \\ l_i + e^{\phi_i} & (l_i, \infty), \\ u_i - e^{-\phi_i} & (-\infty, u_i), \\ l_i + (u_i - l_i)\,\sigma(\phi_i) & (l_i, u_i), \end{cases} \qquad \log\!\left|\det \frac{\partial \theta}{\partial \phi}\right| = \sum_{i=1}^{p} \log\!\left|\frac{\mathrm{d}\theta_i}{\mathrm{d}\phi_i}\right|
```

where:
- ``\sigma(\phi) = (1 + e^{-\phi})^{-1}`` is the logistic sigmoid function mapping ``\mathbb{R} \to (0, 1)``,
- ``\partial \theta / \partial \phi`` (`transform_jacobian`) is the diagonal Jacobian matrix used for delta-method covariance transformation,
- ``\log |\det(\partial\theta / \partial\phi)|`` (`log_jacobian`) supplies the exact change-of-variables correction for Bayesian log-posterior evaluation.

### Trust-Region Root Finding and Quadrature

To solve nonlinear steady-state and equilibrium systems ``F(x) = 0`` without proprietary linear algebra, `_solve_nonlinear_dogleg` applies Moré diagonal column scaling ``D_k = \operatorname{diag}(\|J_{:,j}\|_2)`` and traces the piecewise-linear Powell dogleg trajectory in scaled coordinates ``\hat{J} = J D_k^{-1}`` [nocedal_wright2006](@cite), [golub_vanloan2013](@cite):

```math
\hat{p}(\tau) = p_U + \tau(p_N - p_U), \qquad \|\hat{p}(\tau)\|_2 = \Delta \quad \bigl(\|p_U\|_2 < \Delta < \|p_N\|_2\bigr)
```

where:
- ``p_U = -(\|\hat{g}\|_2^2 / \|\hat{J}\hat{g}\|_2^2)\hat{g}`` is the steepest-descent Cauchy step for scaled gradient ``\hat{g} = \hat{J}' F(x)``,
- ``p_N = -\hat{J}^{-1} F(x)`` is the Newton step solved via OpenBLAS column-pivoted QR (`ColumnNorm()`), switching automatically to stacked ``2n \times n`` Levenberg–Marquardt regularization whenever ``\hat{J}`` is rank-deficient,
- ``\Delta`` is the trust-region radius expanded when actual-to-predicted reduction ``\rho > 0.75`` and contracted when ``\rho < 0.25`` or on domain errors.

Expected-value integrals in nonlinear DSGE projection, rational inattention, and frequency-domain SVAR identification rely on Golub–Welsch Gauss–Hermite, Gauss–Legendre, and degree-3 Judd–Maliar–Maliar monomial rules [judd1998](@cite):

```math
\int_{\mathbb{R}^d} f(z)\,\phi(z; 0, \Sigma)\,\mathrm{d}z \approx \frac{1}{\pi^{d/2}} \sum_{m=1}^{n^d} w_m\, f\!\left(\sqrt{2}\,L x_m\right), \qquad \int_{-1}^{1} g(x)\,\mathrm{d}x \approx \sum_{i=1}^{n} \omega_i\, g(\xi_i)
```

where:
- ``\phi(z; 0, \Sigma)`` is the ``d``-variate Gaussian density with Cholesky factor ``\Sigma = L L'``,
- ``(x_m, w_m)`` are tensor-product Gauss–Hermite nodes and weights from the tridiagonal Jacobi matrix with off-diagonal entries ``\beta_i = \sqrt{i/2}``,
- ``(\xi_i, \omega_i)`` are ``n``-point Gauss–Legendre nodes and weights from the Jacobi matrix with off-diagonal entries ``\beta_i = i / \sqrt{4i^2 - 1}``.

## Empirical Usage

### Architecture of Internal `src/math/` Solvers

All pure-Julia numerical primitives in `src/math/` ship with zero optional `[weakdeps]` and are invoked transparently by exported estimators and structural solvers:

| Module (`src/math/`) | Algorithms Implemented | Primary Package Callers |
|---|---|---|
| `optimize.jl` | `:lbfgs`, `:bfgs`, `:nelder_mead`, `:lbfgsb`, `:fminbox_lbfgs`, `:fminbox_nm`, 1D Brent; single-pass `ForwardDiff` + `DiffResults` `(f, ∇f)` with automatic finite-difference fallback (`ad = :auto`) | `estimate_garch`, `estimate_arima`, `estimate_gmm`, `estimate_statespace`, `estimate_mode`, `estimate_star` |
| `nonlinear_solve.jl` | Powell Dogleg Trust-Region, Moré column scaling, column-pivoted QR, stacked ``2n \times n`` Levenberg–Marquardt fallback, domain-safe finite-difference Jacobians | `steady_state`, `perfect_foresight`, `collocation_solver`, `pfi_solver` |
| `quadrature.jl` | Thread-safe `Base.Lockable`-cached Gauss–Hermite, Cholesky-scaled multivariate Gaussian, adaptive Liu–Pierce, Gauss–Legendre on `[a, b]`, and ``2d + 1`` degree-3 monomial rules | `collocation_solver`, `pfi_solver`, `identify_max_share`, `estimate_winberry` |
| `ri_utils.jl` | Type-II Anderson acceleration [walker_ni2011](@cite), 1D Brent root bracketing, PSD eigenvalue projection, discounted control DARE | `solve_ri_kalman`, `solve_ri_discrete`, `solve_ri_dynamic`, `solve_ha_ss` |

### Verifying Exactness of Gauss–Hermite and Gauss–Legendre Rules

Inspecting quadrature accuracy on exact polynomial moments confirms machine-precision integration for ``\mathbb{E}[Z^4] = 3 \sigma^4`` under ``\mathcal{N}(0, \sigma^2)`` and ``\int_0^1 x^6\,\mathrm{d}x = 1/7``:

```@example inf_nonlin
gh_nodes, gh_w = MacroEconometricModels._gauss_hermite_scaled(5, reshape([4.0], 1, 1))
gl_nodes, gl_w = MacroEconometricModels._gauss_legendre_interval(5, 0.0, 1.0)
mono_nodes, mono_w = MacroEconometricModels._monomial_nodes_weights(3)

gh_m4   = sum(gh_w .* (vec(gh_nodes) .^ 4))
gl_int  = sum(gl_w .* (gl_nodes .^ 6))
mono_m2 = sum(mono_w .* (mono_nodes[:, 1] .^ 2))

DataFrame(Rule = ["5-pt Gauss-Hermite E[Z^4], Z~N(0,4)",
                  "5-pt Gauss-Legendre ∫_0^1 x^6 dx",
                  "Degree-3 Monomial E[Z_1^2] (d=3)"],
          Quadrature = [round(gh_m4; digits=10), round(gl_int; digits=10), round(mono_m2; digits=10)],
          Exact = [48.0, round(1 / 7; digits=10), 1.0],
          Abs_Error = [round(abs(gh_m4 - 48.0); sigdigits=2),
                       round(abs(gl_int - 1 / 7); sigdigits=2),
                       round(abs(mono_m2 - 1.0); sigdigits=2)])
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `bounds` | `Union{Nothing,ParameterTransform}` | `nothing` | Optional smooth box reparameterization passed to `estimate_gmm`. |
| `weighting` | `Symbol` | `:two_step` | GMM weighting scheme (`:identity`, `:optimal`, `:two_step`, `:iterated`, `:cue`). |
| `max_iter` | `Int` | `100` | Maximum outer iterations in `estimate_gmm` (solver-specific defaults apply across callers). |
| `tol` | `Real` | `default_abstol(T)` | Convergence tolerance scaling generically with floating-point precision ``T``. |

## Stored Results

| Type / Function | Key Fields / Return Value | Accessors |
|---|---|---|
| `ParameterTransform{T}` | `lower::Vector{T}`, `upper::Vector{T}` | `to_unconstrained`, `to_constrained`, `transform_jacobian`, `log_jacobian`, `save_model` |
| `GMMModel{T}` | `theta`, `vcov`, `n_moments`, `n_params`, `W`, `g_bar`, `J_stat`, `J_pvalue`, `converged`, `iterations` | `report`, `coef`, `stderror`, `Tables.jl`, `save_model` |
| `DSGESolution{T}` | `G1`, `impact`, `C_sol`, `eu`, `method`, `eigenvalues`, `spec`, `linear` | `report`, `is_determined`, `irf`, `fevd`, `simulate`, `save_model` |

## Methodology

### Thread-Safe Automatic Differentiation and Acceleration

Single-pass `ForwardDiff` + `DiffResults` gradient callbacks in `src/math/optimize.jl` allocate per-call `GradientConfig` and `DiffResults.GradientResult` buffers (never shared across threads) and probe `ForwardDiff.Dual` compatibility once under `ad = :auto` before seamlessly falling back to finite differences on non-differentiable objectives. In `src/math/nonlinear_solve.jl`, any `DomainError`, `InexactError`, or non-finite residual triggers trust-region contraction and one-sided finite-difference Jacobian evaluation so boundary constraints such as ``k > 0`` in CRRA models never abort iteration prematurely. Slow contraction mappings in rational-inattention and heterogeneous-agent solvers accelerate convergence using safeguarded Anderson mixing of depth ``m`` [walker_ni2011](@cite).

### Error Diagnostics

- `ParameterTransform` throws `DimensionMismatch` if `length(lower) != length(upper)` and `ArgumentError` if any finite bound violates `lower[i] < upper[i]`.
- `to_unconstrained` throws `ArgumentError` if an initial parameter vector lies outside its open bound interval `(lower[i], upper[i])`.
- Internal optimization, quadrature, and root-finding kernels throw `ArgumentError` on unrecognized optimizer symbols, non-positive quadrature node counts (`n < 1`), inverted integration intervals (`b <= a`), or same-sign Brent brackets.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Linear Algebra Kernels](@ref linear_kalman_kernels), [Error Taxonomy](@ref error_diagnostics), [Generalized Method of Moments](@ref gmm), [Numerical Kernels API](@ref api_math), [Core Infrastructure API](@ref api_core).
