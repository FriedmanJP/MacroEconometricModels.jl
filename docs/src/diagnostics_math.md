# [Diagnostics, Scoped Logging & Math Kernels](@id diagnostics_math)

Typed error handling, concurrency-safe structured logging, precision-generic convergence tolerances, GPL-3.0-only license notices, and pure-Julia numerical kernels form the shared foundation beneath every estimator and structural solver in **MacroEconometricModels.jl**. This page documents the `MacroModelError` exception hierarchy (`DataValidationError`, `SpecificationError`, `ConvergenceError`, `IdentificationError`, `DSGESolveError`, `SerializationError`, `SingularSystemError`, `StochasticSingularityError`), package-local scoped logging (`get_log_level`, `set_log_level`, `with_log_level`), tolerance defaults (`default_abstol`, `default_reltol`), license notices (`warranty`, `conditions`), hardened linear algebra (`robust_inv`, `safe_cholesky`, `safe_cholesky_jitter`), and the internal numerical engines in `src/math/` (optimization, Powell Dogleg trust-region root finding, Kalman filtering, and quadrature).

```@setup diag_math
using MacroEconometricModels, LinearAlgebra, Logging, Random, Statistics
rng = Xoshiro(2026)

# Well-conditioned and near-singular test matrices
A_ill = [1.0 1.0; 1.0 1.0 + 1e-12]
S_psd = [1.0 1.0; 1.0 1.0]                # rank-1 PSD covariance (needs jitter)
S_pd  = [2.0 0.6; 0.6 1.5]                # strictly PD covariance

# Collinear cross-sectional regression design for typed error demo
n_obs = 60
x1 = randn(rng, n_obs)
X_col = hcat(ones(n_obs), x1, 2.0 .* x1)
y_col = 1.0 .+ 0.5 .* x1 .+ 0.2 .* randn(rng, n_obs)
```

## Syntax

```julia
# Typed MacroModelError hierarchy (abstract root: MacroModelError <: Exception)
ConvergenceError(msg; iters=nothing, max_iter=nothing, residual=nothing, tol=nothing)
IdentificationError(msg; rank=nothing, required_rank=nothing)
SingularSystemError(msg; cond=nothing, collinear_vars=nothing)
SerializationError(msg)
SpecificationError(msg; context=nothing)
DataValidationError(msg; n_missing=nothing, columns=nothing)
DSGESolveError(msg)
StochasticSingularityError(msg)

# Package-local structured logging (Base.ScopedValues; never mutates global_logger)
get_log_level() -> Logging.LogLevel
set_log_level(level::Union{Symbol,Logging.LogLevel}) -> Logging.LogLevel
with_log_level(f, level::Union{Symbol,Logging.LogLevel})

# Precision-generic convergence tolerances & GPL-3.0-only license notices
default_abstol(::Type{T}=Float64) -> T
default_reltol(::Type{T}=Float64) -> T
warranty(io::IO=stdout) -> Nothing
conditions(io::IO=stdout) -> Nothing

# Hardened matrix kernels (ForwardDiff.Dual-preserving)
robust_inv(A; silent=false, rcond_tol=sqrt(eps(T)))
safe_cholesky(A; rel_jitter=1e-10, silent=false)
safe_cholesky_jitter(A; rel_jitter=1e-10, silent=false) -> (L, applied_jitter)
```

## Quick Start

Catch typed `MacroModelError` failures directly and inspect their structured diagnostic fields instead of parsing strings:

```@example diag_math
err_col = try
    estimate_reg(y_col, X_col; varnames=["const", "x1", "x2"], collinearity=:error)
    nothing
catch e
    e
end
err_nan = try
    Y_bad = copy(X_col[:, 2:3]); Y_bad[5, 1] = NaN
    estimate_var(Y_bad, 1)
    nothing
catch e
    e
end
err_iv = try
    X_iv = hcat(ones(n_obs), x1)
    Z_zero = hcat(ones(n_obs), zeros(n_obs))
    estimate_iv(y_col, X_iv, Z_zero; endogenous=[2])
    nothing
catch e
    e
end
(col_type = typeof(err_col), col_vars = err_col.collinear_vars,
 nan_type = typeof(err_nan), nan_count = err_nan.n_missing,
 iv_type = typeof(err_iv), iv_ranks = (err_iv.rank, err_iv.required_rank))
```

Control package log verbosity safely inside a scoped block without mutating `Logging.global_logger()`, and query precision-generic tolerances:

```@example diag_math
lvl_before = get_log_level()
lvl_inside = with_log_level(:error) do
    get_log_level()
end
(before = lvl_before, inside = lvl_inside, restored = get_log_level(),
 abstol_f64 = default_abstol(Float64), abstol_f32 = round(default_abstol(Float32); sigdigits=3),
 reltol_f64 = round(default_reltol(Float64); sigdigits=3))
```

Factor a rank-deficient covariance matrix with scale-relative ridge escalation and invert a near-singular matrix safely via pseudo-inverse fallback:

```@example diag_math
L_pd, j_pd = safe_cholesky_jitter(S_pd; silent=true)
L_psd, j_psd = safe_cholesky_jitter(S_psd; silent=true)
A_pinv = robust_inv(A_ill; silent=true)
(pd_jitter = j_pd, psd_jitter = j_psd,
 recon_err = round(norm(L_psd * L_psd' - (S_psd + j_psd * I)); sigdigits=3),
 pinv_proj_err = round(norm(A_ill * A_pinv * A_ill - A_ill); sigdigits=3))
```

## Specification & Usage

### Typed Error Hierarchy, Scoped Logging & License Notices

Every runtime failure across the package raises a concrete typed exception—never bare `error(...)` or `@assert` for API validation—following a three-part diagnostic format: `<public_function>: <observed failure/values> — <econometric cause & actionable fix>.` All domain exceptions subtype `MacroModelError <: Exception`, cleanly partitioning failures into **per-draw recoverable numerical failures** (`ConvergenceError`, `SingularSystemError`, `IdentificationError`, `DSGESolveError`) that bootstrap, Monte Carlo, and Bayesian resampling loops may reject and redraw, versus **structural or data errors** (`DataValidationError`, `SpecificationError`, `StochasticSingularityError`, `SerializationError`) that propagate immediately without being swallowed.

All library diagnostics flow through Julia's `Logging` stdlib governed by a package-local hybrid `Ref` + `Base.ScopedValues.ScopedValue` (`src/core/logging.jl`):

| Level | Symbol Token | Runtime Role & Filtering Policy |
|---|---|---|
| `@debug` | `:debug` | Per-iteration solver traces, residual progress, and EGM/VFI diagnostics; quiet by default |
| `@info` | `:info` | Default threshold; non-fatal notes such as listwise `NaN` exclusions, collinear omissions, or dropped singletons |
| `@warn` | `:warn` | Recoverable econometric or numerical alerts (non-convergence, weak instruments, near-unit roots, MCMC ``\hat{R} > 1.05`` / ESS ``< 100``, Cholesky jitter); never uses `maxlog` traps |
| `@error` / Exception | `:error` | Always surfaced by `with_log_level(..., :error)` via `_MinLevelLogger`; never swallowed as in `NullLogger` |

Calling `set_log_level(:debug)` or `with_log_level(f, :error)` updates only the package-local threshold without touching `Logging.global_logger()`, leaving host IDE, notebook, and sibling-package loggers completely intact.

The package is distributed under `GPL-3.0-only`. In interactive REPL sessions, startup prints the standard short notice (suppressible via `ENV["MACROECONOMETRICMODELS_QUIET"] = "1"`), and `warranty()` / `conditions()` print the full GNU GPL-3.0 Sections 15–16 and 4–5 notices to any `IO`.

```@example diag_math
w_txt = sprint(warranty)
c_txt = sprint(conditions)
col_msg = sprint(showerror, err_col)
(warranty_sec15 = occursin("15. Disclaimer of Warranty", w_txt),
 conditions_sec4 = occursin("4. Conveying Verbatim Copies", c_txt),
 formatted_diag = occursin("collinear=x2", col_msg),
 is_supertype = all(T -> T <: MacroModelError,
     (DataValidationError, SpecificationError, ConvergenceError, IdentificationError,
      DSGESolveError, SerializationError, SingularSystemError, StochasticSingularityError)))
```

### Hardened Matrix Kernels (`robust_inv`, `safe_cholesky`, `safe_cholesky_jitter`)

Econometric covariance estimators, VAR companion inversions, and Kalman innovation updates routinely encounter near-collinear or borderline semi-definite matrices. `robust_inv` computes `inv(A)` and evaluates an ``O(n^2)`` 1-norm condition guard; whenever the matrix is singular or violates the reciprocal condition cutoff, it falls back cleanly to an SVD pseudo-inverse [golub_vanloan2013](@cite). `safe_cholesky_jitter` attempts exact `cholesky(Hermitian(A))` first and, on failure, escalates a scale-relative diagonal ridge proportional to the mean diagonal ``\bar{d} = \operatorname{tr}(A) / n`` across six powers of ten before throwing `SingularSystemError`:

```math
\kappa_1(A) = \|A\|_1 \|A^{-1}\|_1 > \frac{1}{\tau_{\mathrm{rcond}}}, \qquad \tilde{A}_k = A + \left(10^k \, \eta_{\mathrm{rel}} \, \frac{\operatorname{tr}(A)}{n}\right) I_n, \quad k \in \{0, 1, \dots, 5\}
```

where:
- ``\kappa_1(A)`` is the 1-norm condition-number estimate reusing ``A^{-1}`` in ``O(n^2)`` work
- ``\tau_{\mathrm{rcond}}`` is `rcond_tol` (default ``\sqrt{\varepsilon_T}``; pass `0` to disable the near-singularity check in hot loops)
- ``\eta_{\mathrm{rel}}`` is `rel_jitter` (default ``10^{-10}``) scaled by ``\operatorname{tr}(A)/n`` (or falling back to absolute ``\eta_{\mathrm{rel}}`` if ``\operatorname{tr}(A) \le 0``)
- ``k`` is the smallest integer escalation step in ``0, \dots, 5`` for which ``\tilde{A}_k`` admits a Cholesky factorization ``L L'``

Both `robust_inv` and `safe_cholesky` carry dedicated `ForwardDiff.Dual` overloads so automatic differentiation through likelihoods, steady states, and policy functions preserves exact partial derivatives rather than stripping dual tags.

```@example diag_math
S_indef = [1.0 0.0; 0.0 -5.0]
indef_err = try
    safe_cholesky(S_indef; silent=true)
    nothing
catch e
    (type = typeof(e), has_cond = e.cond !== nothing)
end
L_only = safe_cholesky(S_pd; silent=true)
L_f32, j_f32 = safe_cholesky_jitter(Float32.(S_pd); silent=true)
(L_matches = L_only == L_pd,
 f32_eltype = eltype(L_f32),
 f32_jitter = j_f32,
 indef_caught = indef_err)
```

### Optimization, Trust-Region Root Finding & Quadrature Kernels

Pillar 2 (`src/math/`) supplies zero-weakdep pure-Julia numerical solvers shared across all econometric estimators and structural equilibrium solvers:

- **Unified optimization facade** (`src/math/optimize.jl`): Consolidates unconstrained (`:lbfgs`, `:bfgs`, `:nelder_mead`), box-constrained (`:lbfgsb`, `:fminbox_lbfgs`, `:fminbox_nm`), and 1D bounded Brent minimization behind single-pass `ForwardDiff` + `DiffResults` `(f, \nabla f)` callbacks (`ad=:auto` probes `Dual` compatibility once and falls back cleanly to finite differences when an objective is non-differentiable) [nocedal_wright2006](@cite).
- **Powell Dogleg Trust-Region root finder** (`src/math/nonlinear_solve.jl`): Solves nonlinear equilibrium systems ``F(x) = 0`` using Moré diagonal column scaling ``D_k = \operatorname{diag}(\|J_{:,j}\|_2)``, OpenBLAS column-pivoted QR (`qr!(..., ColumnNorm())`), domain-error trust-region shrinking, and a stacked ``2n \times n`` Levenberg–Marquardt fallback for rank-deficient Jacobians [nocedal_wright2006](@cite), [golub_vanloan2013](@cite).
- **Quadrature & sparse grids** (`src/math/quadrature.jl`, `src/structural/dsge/projection.jl`): Provides thread-safe cached Gauss–Hermite (standard, multivariate ``\mathcal{N}(0, \Sigma)`` Cholesky-scaled, and adaptive Liu–Pierce), Gauss–Legendre (arbitrary interval ``[a, b]``), degree-3 Judd–Maliar–Maliar monomial rules (``2d+1`` nodes), and Chebyshev / anisotropic Smolyak sparse grids for high-dimensional projection [judd1998](@cite):

```math
\int_{\mathbb{R}^d} f(z)\, \phi(z; 0, \Sigma)\, dz \approx \frac{1}{\pi^{d/2}} \sum_{m=1}^{n^d} w_m \, f\!\left(\sqrt{2}\, L x_m\right), \qquad \int_{-1}^{1} g(x)\, dx \approx \sum_{i=1}^{n} \omega_i \, g(\xi_i)
```

where:
- ``\phi(z; 0, \Sigma)`` is the ``d``-variate zero-mean Gaussian density with Cholesky factor ``\Sigma = L L'``
- ``(x_m, w_m)`` are tensor-product Gauss–Hermite nodes and weights computed via Golub–Welsch eigendecomposition of the symmetric tridiagonal Jacobi matrix with off-diagonal entries ``\beta_i = \sqrt{i / 2}``
- ``(\xi_i, \omega_i)`` are ``n``-point Gauss–Legendre nodes and weights computed from the Jacobi matrix with off-diagonal entries ``\beta_i = i / \sqrt{4 i^2 - 1}``

These `src/math/` routines are internal package primitives (`_`-prefixed) invoked transparently by exported estimators (`estimate_garch`, `estimate_arima`, `estimate_gmm`, `estimate_statespace`) and structural solvers (`steady_state`, `collocation_solver`, `pfi_solver`, `solve_ri_kalman`).

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `silent` | `Bool` | `false` | Suppress `@warn` diagnostics on pseudo-inverse fallback (`robust_inv`) or Cholesky jitter escalation (`safe_cholesky`, `safe_cholesky_jitter`) |
| `rcond_tol` | `Real` | `sqrt(eps(T))` | Reciprocal 1-norm condition threshold in `robust_inv` (`0` disables the near-singularity check) |
| `rel_jitter` | `Real` | `1e-10` | Scale-relative diagonal jitter coefficient (multiplied by ``\operatorname{tr}(A)/n``) in `safe_cholesky` and `safe_cholesky_jitter` |
| `iters` | `Union{Integer,Nothing}` | `nothing` | Iteration count attached to `ConvergenceError` |
| `max_iter` | `Union{Integer,Nothing}` | `nothing` | Iteration budget attached to `ConvergenceError` |
| `residual` | `Union{Real,Nothing}` | `nothing` | Final residual norm attached to `ConvergenceError` |
| `tol` | `Union{Real,Nothing}` | `nothing` | Target tolerance attached to `ConvergenceError` |
| `rank` | `Union{Integer,Nothing}` | `nothing` | Observed numerical rank attached to `IdentificationError` |
| `required_rank` | `Union{Integer,Nothing}` | `nothing` | Required identification rank attached to `IdentificationError` |
| `cond` | `Union{Real,Nothing}` | `nothing` | Estimated condition number attached to `SingularSystemError` |
| `collinear_vars` | `Union{AbstractVector{<:AbstractString},Nothing}` | `nothing` | Collinear variable names attached to `SingularSystemError` |
| `context` | `Union{AbstractString,Nothing}` | `nothing` | Optional specification context string attached to `SpecificationError` |
| `n_missing` | `Union{Integer,Nothing}` | `nothing` | Count of missing or non-finite entries attached to `DataValidationError` |
| `columns` | `Union{AbstractVector{<:AbstractString},Nothing}` | `nothing` | Affected column names attached to `DataValidationError` |

## Stored Results

| Type / Function | Structured Fields / Return Value | MC / Bootstrap Recoverable? |
|---|---|---|
| `DataValidationError` | `msg::String`, `n_missing::Union{Int,Nothing}`, `columns::Union{Vector{String},Nothing}` | No (propagates immediately) |
| `SpecificationError` | `msg::String`, `context::Union{String,Nothing}` | No (propagates immediately) |
| `StochasticSingularityError` | `msg::String` | No (propagates immediately) |
| `SerializationError` | `msg::String` | No (propagates immediately) |
| `ConvergenceError` | `msg::String`, `iters`, `max_iter`, `residual`, `tol` | Yes (per-draw numerical failure) |
| `SingularSystemError` | `msg::String`, `cond::Union{Float64,Nothing}`, `collinear_vars::Union{Vector{String},Nothing}` | Yes (per-draw numerical failure) |
| `IdentificationError` | `msg::String`, `rank::Union{Int,Nothing}`, `required_rank::Union{Int,Nothing}` | Yes (per-draw numerical failure) |
| `DSGESolveError` | `msg::String` | Yes (zero posterior mass at candidate ``\theta``) |
| `get_log_level` / `set_log_level` | `Logging.LogLevel` (`Debug`, `Info`, `Warn`, or `Error`; initial default `Logging.Info`) | — |
| `default_abstol` / `default_reltol` | `T` (`1e-8` for `default_abstol(Float64)`; ``\sqrt{\varepsilon_T}`` otherwise) | — |
| `robust_inv` / `safe_cholesky` / `safe_cholesky_jitter` | Inverse/pseudo-inverse matrix; lower `Cholesky` factor `L`; tuple `(L, applied_jitter)` | — |

## Methods & Formulas

### Powell Dogleg Trust-Region Step & Consolidated Kalman Kernel

In the pure-Julia nonlinear root finder (`src/math/nonlinear_solve.jl`), scaled coordinates ``\hat{J} = J D_k^{-1}`` combine the steepest-descent Cauchy step ``p_U`` with the column-pivoted QR Newton step ``p_N`` along the piecewise-linear dogleg path inside trust-region radius ``\Delta`` [nocedal_wright2006](@cite):

```math
\hat{p}(\tau) = p_U + \tau (p_N - p_U), \qquad \|\hat{p}(\tau)\|_2 = \Delta \quad (\|p_U\|_2 < \Delta < \|p_N\|_2)
```

where:
- ``p_U = -(\|\hat{g}\|_2^2 / \|\hat{J}\hat{g}\|_2^2)\hat{g}`` is the unconstrained Cauchy step for scaled gradient ``\hat{g} = \hat{J}' F(x)``
- ``p_N = -\hat{J}^{-1} F(x)`` is the Newton step solved via OpenBLAS column-pivoted QR (`ColumnNorm()`), switching to stacked ``2n \times n`` Levenberg–Marquardt regularization whenever ``\hat{J}`` is rank-deficient
- ``\tau \in [0, 1]`` is the unique positive root placing ``\hat{p}(\tau)`` on the boundary of the trust region of radius ``\Delta``, expanded when actual-to-predicted reduction ``\rho > 0.75`` and contracted when ``\rho < 0.25``

Pillar 2 also provides the consolidated parametric Kalman filter and Rauch–Tung–Striebel smoother (`src/math/kalman.jl`, `src/math/kalman_kernel.jl`) shared by ARIMA, Beveridge–Nelson, dynamic factor, and nowcasting estimators [durbin_koopman2012](@cite), [harvey1989](@cite). Filtering supports `:explicit`, `:stationary` (doubling + Bartels–Stewart Lyapunov [bartels_stewart1972](@cite)), `:diffuse`, and `:kappa` initializations, handles missing observations via per-step row dropping, computes gain and log-determinant from the same `safe_cholesky` factor, and maintains symmetric positive semi-definiteness via the Joseph-form covariance update:

```math
P_{t|t} = (I - K_t Z) P_{t|t-1} (I - K_t Z)' + K_t H K_t'
```

where:
- ``P_{t|t-1}`` and ``P_{t|t}`` are the predicted and filtered state error covariance matrices
- ``K_t = P_{t|t-1} Z' F_t^{-1}`` is the Kalman gain solved via triangular back-substitution on the Cholesky factor of innovation covariance ``F_t = Z P_{t|t-1} Z' + H``
- ``Z`` and ``H`` are the observation loading matrix and measurement-error covariance matrix

Shared fixed-point utilities (`src/math/ri_utils.jl`) further supply PSD eigenvalue projection, 1D Brent root bracketing, Anderson acceleration for slow contraction mappings [walker_ni2011](@cite), and discounted discrete algebraic Riccati solvers.

### Collinearity Detection, IV Rank Checks & Precision Scaling

Order-preserving two-pass modified Gram–Schmidt orthogonalization (`_detect_collinear_columns` in `src/core/utils.jl`) detects rank-deficient regressors sequentially in user order—preserving leading intercepts and primary controls while flagging trailing redundant columns for `:omit` (`@info`) or `:error` (`SingularSystemError`). Instrumental-variables rank verification (`_check_iv_rank`) projects endogenous regressors onto the partialed-out instrument space via SVD and raises `IdentificationError` with exact `(rank, required_rank)` whenever numerical rank falls short. Default tolerances scale generically with ``\sqrt{\varepsilon_T}`` through `default_abstol` and `default_reltol` so `Float32` and `BigFloat` computations remain well-calibrated without hardcoding double-precision constants.

## References

- [bartels_stewart1972](@cite)
- [durbin_koopman2012](@cite)
- [golub_vanloan2013](@cite)
- [harvey1989](@cite)
- [judd1998](@cite)
- [nocedal_wright2006](@cite)
- [walker_ni2011](@cite)

**See also:** [Serialization v2 & Reproducibility Provenance](@ref serialization_repro), [Reporting, Tables & Bibliographic Output](@ref reporting_tables), [Global, Constrained & Perfect-Foresight Solvers](@ref solvers_global), [Perturbation & Linear Solvers](@ref solvers_perturbation), [API Reference](@ref api_page).
