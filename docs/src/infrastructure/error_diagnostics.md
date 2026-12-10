# [Error Taxonomy](@id error_diagnostics)

Typed diagnostic exceptions, concurrency-safe package-local logging, precision-generic convergence tolerances, and GPL-3.0-only license notices provide a predictable error-handling contract across every estimator and solver in **MacroEconometricModels.jl** [greene2018](@cite), [golub_vanloan2013](@cite). This page documents the `MacroModelError` exception hierarchy, scoped logging controls (`get_log_level`, `set_log_level`, `with_log_level`), tolerance defaults (`default_abstol`, `default_reltol`), and license notices (`warranty`, `conditions`).

```@setup inf_diag
using MacroEconometricModels, DataFrames, LinearAlgebra, Logging, Random
rng = Xoshiro(202620)

# Empirical Grunfeld panel augmented with an exact collinear regressor for SingularSystemError demo
grun = load_example(:grunfeld)
n_obs = size(grun.data, 1)
X_col = hcat(ones(n_obs), grun.data[:, 2], grun.data[:, 3], 2.0 .* grun.data[:, 2])
y_col = grun.data[:, 1]

# Empirical Danish money-demand matrix with an injected NaN for DataValidationError demo
den = load_example(:denmark)
Y_nan = copy(den.data[:, 1:2])
Y_nan[5, 1] = NaN

# Under-identified IV design (zero instrument column) for IdentificationError demo
X_iv = hcat(ones(n_obs), grun.data[:, 2])
Z_zero = hcat(ones(n_obs), zeros(n_obs))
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

# Precision-generic convergence tolerances and GPL-3.0-only license notices
default_abstol(::Type{T}=Float64) -> T
default_reltol(::Type{T}=Float64) -> T
warranty(io::IO=stdout) -> Nothing
conditions(io::IO=stdout) -> Nothing
```

## Quick Start

Catch typed `MacroModelError` failures programmatically and inspect their structured diagnostic fields instead of parsing free-text error strings:

```@example inf_diag
err_col = try
    estimate_reg(y_col, X_col; varnames=["const", "value", "capital", "value_dup"],
                 collinearity=:error)
    nothing
catch e
    e
end
err_nan = try
    estimate_var(Y_nan, 1)
    nothing
catch e
    e
end
err_iv = try
    estimate_iv(y_col, X_iv, Z_zero; endogenous=[2])
    nothing
catch e
    e
end
DataFrame(Failure = ["Collinear regressor", "NaN in VAR panel", "Rank-deficient IV"],
          Exception_Type = [string(typeof(err_col)), string(typeof(err_nan)), string(typeof(err_iv))],
          Structured_Field = ["collinear_vars = $(err_col.collinear_vars)",
                              "n_missing = $(err_nan.n_missing)",
                              "rank = $(err_iv.rank) / $(err_iv.required_rank)"])
```

Control package log verbosity safely inside a task-scoped block without touching `Logging.global_logger()`:

```@example inf_diag
# lint: allow-warn
lvl_before = get_log_level()
lvl_inside = with_log_level(:error) do
    get_log_level()
end
DataFrame(Stage = ["Before scope", "Inside with_log_level(:error)", "After scope restored"],
          Active_Level = [string(lvl_before), string(lvl_inside), string(get_log_level())])
```

Query precision-generic absolute and relative solver tolerances across floating-point precisions:

```@example inf_diag
DataFrame(Type = ["Float64", "Float32", "BigFloat (256-bit)"],
          default_abstol = [string(default_abstol(Float64)),
                            string(round(default_abstol(Float32); sigdigits=3)),
                            string(round(Float64(default_abstol(BigFloat)); sigdigits=3))],
          default_reltol = [string(round(default_reltol(Float64); sigdigits=3)),
                            string(round(default_reltol(Float32); sigdigits=3)),
                            string(round(Float64(default_reltol(BigFloat)); sigdigits=3))])
```

## Model Specification

Every runtime failure in the package throws a concrete typed exception—never bare `error(...)` or `@assert` for API validation—following a three-part diagnostic structure (`<public_function>: <observed values> — <econometric cause and fix>`). Precision-generic convergence gates scale automatically with machine epsilon ``\varepsilon_T`` so `Float32` and `BigFloat` callers avoid double-precision floor stalls [golub_vanloan2013](@cite):

```math
\tau_{\text{abs}}(T) = \begin{cases} 10^{-8} & T = \text{Float64}, \\ \sqrt{\varepsilon_T} & \text{otherwise}, \end{cases} \qquad \tau_{\text{rel}}(T) = \sqrt{\varepsilon_T}
```

where:
- ``\tau_{\text{abs}}(T)`` (`default_abstol(T)`) is the central default absolute convergence tolerance,
- ``\tau_{\text{rel}}(T)`` (`default_reltol(T)`) is the central default relative step/function tolerance,
- ``\varepsilon_T = \operatorname{eps}(T)`` is unit roundoff for floating-point type ``T``.

## Empirical Usage

### Draw-Recovery Partition in Monte Carlo and Bootstrap Loops

Subtypes of `MacroModelError` partition cleanly into **per-draw recoverable numerical failures** (`ConvergenceError`, `SingularSystemError`, `IdentificationError`, `DSGESolveError`) that bootstrap, Monte Carlo, and Bayesian resampling loops may reject and redraw, versus **structural or data errors** (`DataValidationError`, `SpecificationError`, `StochasticSingularityError`, `SerializationError`) that propagate immediately without being swallowed [wooldridge2010](@cite):

```@example inf_diag
subtypes_list = [DataValidationError, SpecificationError, StochasticSingularityError,
                 SerializationError, ConvergenceError, SingularSystemError,
                 IdentificationError, DSGESolveError]
DataFrame(Exception = string.(subtypes_list),
          Subtypes_MacroModelError = [T <: MacroModelError for T in subtypes_list],
          Draw_Recoverable = [false, false, false, false, true, true, true, true])
```

### Package-Local Scoped Logging Levels

All diagnostic messages route through Julia's `Logging` stdlib governed by a package-local hybrid `Ref` + `Base.ScopedValues.ScopedValue` (`src/core/logging.jl`), leaving host IDE, notebook, and sibling-package loggers completely untouched:

| Level | Symbol Token | Runtime Role and Filtering Policy |
|---|---|---|
| `@debug` | `:debug` | Per-iteration solver traces, residual progress, and EGM/VFI diagnostics (quiet by default) |
| `@info` | `:info` | Default threshold; non-fatal notes such as listwise `NaN` exclusions, collinear omissions, or dropped singletons |
| `@warn` | `:warn` | Recoverable econometric or numerical alerts (non-convergence, weak instruments, near-unit roots, Cholesky jitter); zero session-muting `maxlog` traps |
| `@error` | `:error` | Always surfaced by `with_log_level(..., :error)` via `_MinLevelLogger`; never silently discarded |

### GPL-3.0-Only License Notices

**MacroEconometricModels.jl** is licensed under `GPL-3.0-only`. Interactive REPL startup displays a concise license notice (suppressible via `ENV["MACROECONOMETRICMODELS_QUIET"] = "1"`), and `warranty([io])` and `conditions([io])` print the full GNU GPL-3.0 Sections 15–16 and 4–5 notices to any `IO` stream:

```@example inf_diag
w_txt = sprint(warranty)
c_txt = sprint(conditions)
col_msg = sprint(showerror, err_col)
DataFrame(Check = ["warranty() includes Section 15",
                   "conditions() includes Section 4",
                   "SingularSystemError formats collinear_vars"],
          Verified = [occursin("15. Disclaimer of Warranty", w_txt),
                      occursin("4. Conveying Verbatim Copies", c_txt),
                      occursin("collinear=value_dup", col_msg)])
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `iters` | `Union{Integer,Nothing}` | `nothing` | Completed iteration count attached to `ConvergenceError`. |
| `max_iter` | `Union{Integer,Nothing}` | `nothing` | Configured iteration budget attached to `ConvergenceError`. |
| `residual` | `Union{Real,Nothing}` | `nothing` | Final residual or step norm attached to `ConvergenceError`. |
| `tol` | `Union{Real,Nothing}` | `nothing` | Unsatisfied target tolerance attached to `ConvergenceError`. |
| `rank` | `Union{Integer,Nothing}` | `nothing` | Observed numerical rank attached to `IdentificationError`. |
| `required_rank` | `Union{Integer,Nothing}` | `nothing` | Minimum identification rank attached to `IdentificationError`. |
| `cond` | `Union{Real,Nothing}` | `nothing` | Estimated matrix condition number attached to `SingularSystemError`. |
| `collinear_vars` | `Union{AbstractVector{<:AbstractString},Nothing}` | `nothing` | Detected collinear regressor labels attached to `SingularSystemError`. |
| `context` | `Union{AbstractString,Nothing}` | `nothing` | Optional DSL block, equation, or estimator context attached to `SpecificationError`. |
| `n_missing` | `Union{Integer,Nothing}` | `nothing` | Count of missing or non-finite entries attached to `DataValidationError`. |
| `columns` | `Union{AbstractVector{<:AbstractString},Nothing}` | `nothing` | Affected column names attached to `DataValidationError`. |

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
| `DSGESolveError` | `msg::String` | Yes (zero posterior mass at candidate parameter) |
| `get_log_level` / `set_log_level` | `Logging.LogLevel` (`Debug`, `Info`, `Warn`, or `Error`; default `Logging.Info`) | — |
| `default_abstol` / `default_reltol` | `T` (`1e-8` for `default_abstol(Float64)`; ``\sqrt{\varepsilon_T}`` otherwise) | — |

## Methodology

### Order-Preserving Collinearity and IV Rank Verification

Linear regression estimators detect rank deficiency via two-pass modified Gram–Schmidt orthogonalization in user column order (`_detect_collinear_columns`), preserving leading intercepts and primary controls while flagging trailing redundant regressors for `:omit` (`@info`) or `:error` (`SingularSystemError`). Instrumental-variables estimators project endogenous regressors onto the partialed-out instrument space via SVD (`_check_iv_rank`) and raise `IdentificationError` populated with exact `(rank, required_rank)` whenever numerical rank falls short of the order and rank conditions [greene2018](@cite).

### Error Diagnostics

- `set_log_level` and `with_log_level` throw `ArgumentError` if passed a `Symbol` outside `(:debug, :info, :warn, :error)`.
- All eight concrete subtypes of `MacroModelError` implement custom `Base.showerror` methods formatting non-`nothing` structured fields consistently in parentheses after `e.msg`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Linear Algebra Kernels](@ref linear_kalman_kernels), [Nonlinear Numerical Solvers](@ref nonlinear_optimization_quadrature), [Model Serialization](@ref model_serialization), [Formatted Estimation Tables](@ref estimation_reporting), [Core Infrastructure API](@ref api_core).
