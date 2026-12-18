# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# =============================================================================
# Exception Hierarchy (T146 / #245, DIAG-01 / #978)
# =============================================================================
# Typed exception hierarchy so callers can dispatch on failure kind
# (`try ...; catch e; e isa MacroModelError`) instead of string-matching bare
# `ErrorException` messages. `MacroModelError` is the abstract root.

"""
    MacroModelError <: Exception

Abstract root of the package's typed error hierarchy. Catch it to handle any
model-level failure (`ConvergenceError`, `IdentificationError`,
`SingularSystemError`, `SerializationError`, `SpecificationError`,
`DataValidationError`, `DSGESolveError`, `StochasticSingularityError`) uniformly:

```julia
try
    identify_arias(model, restrictions, H)
catch e
    e isa MacroModelError && @warn "identification failed" e
end
```
"""
abstract type MacroModelError <: Exception end

"""
    ConvergenceError(msg; iters=nothing, max_iter=nothing, residual=nothing, tol=nothing) <: MacroModelError

Typed exception raised when an iterative numerical solver fails to converge.

# Fields
- `msg::String`: human-readable failure description.
- `iters::Union{Int,Nothing}`: iteration count completed before termination.
- `max_iter::Union{Int,Nothing}`: configured iteration budget.
- `residual::Union{Float64,Nothing}`: final convergence criterion or residual norm.
- `tol::Union{Float64,Nothing}`: target convergence tolerance.

# Keyword Arguments
- `iters::Union{Integer,Nothing}=nothing`: iteration count reached before stopping.
- `max_iter::Union{Integer,Nothing}=nothing`: maximum allowed iterations.
- `residual::Union{Real,Nothing}=nothing`: final residual or step norm at termination.
- `tol::Union{Real,Nothing}=nothing`: convergence tolerance that was not satisfied.

# See Also
[`MacroModelError`](@ref), [`DSGESolveError`](@ref)
"""
struct ConvergenceError <: MacroModelError
    msg::String
    iters::Union{Int,Nothing}
    max_iter::Union{Int,Nothing}
    residual::Union{Float64,Nothing}
    tol::Union{Float64,Nothing}
end
ConvergenceError(msg::AbstractString;
                 iters::Union{Integer,Nothing}=nothing,
                 max_iter::Union{Integer,Nothing}=nothing,
                 residual::Union{Real,Nothing}=nothing,
                 tol::Union{Real,Nothing}=nothing) =
    ConvergenceError(
        String(msg),
        iters === nothing ? nothing : Int(iters),
        max_iter === nothing ? nothing : Int(max_iter),
        residual === nothing ? nothing : Float64(residual),
        tol === nothing ? nothing : Float64(tol),
    )
ConvergenceError(msg::AbstractString, iters, residual) =
    ConvergenceError(msg; iters=iters, residual=residual)

"""
    IdentificationError(msg; rank=nothing, required_rank=nothing) <: MacroModelError

Typed exception raised when a structural model, IV/GMM system, or identification scheme is
not identified — no rotation satisfies the sign or zero restrictions, restrictions
over-constrain the system, or rank/order conditions fail.

# Fields
- `msg::String`: human-readable failure description.
- `rank::Union{Int,Nothing}`: observed numerical rank of the identifying Jacobian or system.
- `required_rank::Union{Int,Nothing}`: minimum rank required for identification.

# Keyword Arguments
- `rank::Union{Integer,Nothing}=nothing`: observed numerical rank of the system.
- `required_rank::Union{Integer,Nothing}=nothing`: required rank for identification.

# See Also
[`MacroModelError`](@ref), [`SingularSystemError`](@ref)
"""
struct IdentificationError <: MacroModelError
    msg::String
    rank::Union{Int,Nothing}
    required_rank::Union{Int,Nothing}
end
IdentificationError(msg::AbstractString;
                    rank::Union{Integer,Nothing}=nothing,
                    required_rank::Union{Integer,Nothing}=nothing) =
    IdentificationError(
        String(msg),
        rank === nothing ? nothing : Int(rank),
        required_rank === nothing ? nothing : Int(required_rank),
    )

"""
    SingularSystemError(msg; cond=nothing, collinear_vars=nothing) <: MacroModelError

Typed exception raised when a linear system or matrix factorization is numerically singular.

# Fields
- `msg::String`: human-readable failure description.
- `cond::Union{Float64,Nothing}`: estimated condition number of the singular matrix.
- `collinear_vars::Union{Vector{String},Nothing}`: names of detected collinear variables, if known.

# Keyword Arguments
- `cond::Union{Real,Nothing}=nothing`: estimated condition number of the system matrix.
- `collinear_vars::Union{AbstractVector{<:AbstractString},Nothing}=nothing`: variable names
  implicated in collinearity.

# See Also
[`MacroModelError`](@ref), [`IdentificationError`](@ref)
"""
struct SingularSystemError <: MacroModelError
    msg::String
    cond::Union{Float64,Nothing}
    collinear_vars::Union{Vector{String},Nothing}
end
SingularSystemError(msg::AbstractString;
                    cond::Union{Real,Nothing}=nothing,
                    collinear_vars::Union{AbstractVector{<:AbstractString},Nothing}=nothing) =
    SingularSystemError(
        String(msg),
        cond === nothing ? nothing : Float64(cond),
        collinear_vars === nothing ? nothing : String[String(v) for v in collinear_vars],
    )
SingularSystemError(msg::AbstractString, cond) =
    SingularSystemError(msg; cond=cond)

"""
    SerializationError(msg) <: MacroModelError

Typed exception raised when a saved model container cannot be serialized or read back —
for example, an unrecognized on-disk `format_version`, an unknown or unsupported result type,
or a corrupted or missing container.

Raised by [`save_model`](@ref), [`load_model`](@ref), and [`model_info`](@ref); the
message names the expected versus found version so an upgrade path is discoverable.

# Fields
- `msg::String`: human-readable serialization or version-mismatch description.

# See Also
[`MacroModelError`](@ref), [`save_model`](@ref), [`load_model`](@ref)
"""
struct SerializationError <: MacroModelError
    msg::String
end
SerializationError(msg::AbstractString) = SerializationError(String(msg))

"""
    SpecificationError(msg; context=nothing) <: MacroModelError

Typed exception raised when a model specification is structurally invalid — malformed
`@model` or `@agent` DSL syntax, incompatible estimator options, or insufficient effective
degrees of freedom (`T_eff <= k`).

# Fields
- `msg::String`: human-readable specification error description.
- `context::Union{String,Nothing}`: optional DSL block, equation, or estimator context string.

# Keyword Arguments
- `context::Union{AbstractString,Nothing}=nothing`: optional context identifying where the
  invalid specification occurred.

# See Also
[`MacroModelError`](@ref), [`DataValidationError`](@ref)
"""
struct SpecificationError <: MacroModelError
    msg::String
    context::Union{String,Nothing}
end
SpecificationError(msg::AbstractString;
                   context::Union{AbstractString,Nothing}=nothing) =
    SpecificationError(String(msg), context === nothing ? nothing : String(context))

"""
    DataValidationError(msg; n_missing=nothing, columns=nothing) <: MacroModelError

Typed exception raised when input data fail validation — non-finite (`NaN`/`Inf`) entries,
an empty sample after filtering or lag trimming, constant series where variation is required,
or an invalid panel `(id, time)` structure.

# Fields
- `msg::String`: human-readable validation failure description.
- `n_missing::Union{Int,Nothing}`: count of missing or non-finite entries detected.
- `columns::Union{Vector{String},Nothing}`: names of columns failing validation.

# Keyword Arguments
- `n_missing::Union{Integer,Nothing}=nothing`: number of missing or non-finite values found.
- `columns::Union{AbstractVector{<:AbstractString},Nothing}=nothing`: column names involved
  in the validation failure.

# See Also
[`MacroModelError`](@ref), [`SpecificationError`](@ref)
"""
struct DataValidationError <: MacroModelError
    msg::String
    n_missing::Union{Int,Nothing}
    columns::Union{Vector{String},Nothing}
end
DataValidationError(msg::AbstractString;
                    n_missing::Union{Integer,Nothing}=nothing,
                    columns::Union{AbstractVector{<:AbstractString},Nothing}=nothing) =
    DataValidationError(
        String(msg),
        n_missing === nothing ? nothing : Int(n_missing),
        columns === nothing ? nothing : String[String(c) for c in columns],
    )

"""
    DSGESolveError(msg) <: MacroModelError

Typed exception raised on a DSGE solve or steady-state failure that implies zero posterior
mass during sampling (indeterminacy, no-solution, or steady-state non-convergence), as
opposed to a code bug or structural misspecification.

# Fields
- `msg::String`: human-readable description of the DSGE solution failure.

# See Also
[`MacroModelError`](@ref), [`StochasticSingularityError`](@ref), [`ConvergenceError`](@ref)
"""
struct DSGESolveError <: MacroModelError
    msg::String
end
DSGESolveError(msg::AbstractString) = DSGESolveError(String(msg))

"""
    StochasticSingularityError(msg) <: MacroModelError

Typed exception raised when a DSGE observation equation is stochastically singular — more
observables than structural shocks (`n_obs > n_shocks`) with no measurement error — so the
model-implied observation covariance is singular and the likelihood is ill-defined.

Distinct from a per-parameter numeric failure: it indicates a model/data misspecification
that the caller must fix (add measurement error or reduce observables), so it is not
swallowed by resampling loops.

# Fields
- `msg::String`: human-readable description of the stochastic singularity condition.

# See Also
[`MacroModelError`](@ref), [`DSGESolveError`](@ref)
"""
struct StochasticSingularityError <: MacroModelError
    msg::String
end
StochasticSingularityError(msg::AbstractString) = StochasticSingularityError(String(msg))

function Base.showerror(io::IO, e::ConvergenceError)
    print(io, "ConvergenceError: ", e.msg)
    if e.iters !== nothing
        if e.max_iter === nothing
            print(io, " (iters=", e.iters, ")")
        else
            print(io, " (iters=", e.iters, "/", e.max_iter, ")")
        end
    elseif e.max_iter !== nothing
        print(io, " (max_iter=", e.max_iter, ")")
    end
    e.residual === nothing || print(io, " (residual=", e.residual, ")")
    e.tol === nothing || print(io, " (tol=", e.tol, ")")
end

function Base.showerror(io::IO, e::IdentificationError)
    print(io, "IdentificationError: ", e.msg)
    if e.rank !== nothing && e.required_rank !== nothing
        print(io, " (rank=", e.rank, "/", e.required_rank, ")")
    elseif e.rank !== nothing
        print(io, " (rank=", e.rank, ")")
    elseif e.required_rank !== nothing
        print(io, " (required_rank=", e.required_rank, ")")
    end
end

function Base.showerror(io::IO, e::SingularSystemError)
    print(io, "SingularSystemError: ", e.msg)
    e.cond === nothing || print(io, " (cond≈", e.cond, ")")
    if e.collinear_vars !== nothing && !isempty(e.collinear_vars)
        print(io, " (collinear=", join(e.collinear_vars, ", "), ")")
    end
end

Base.showerror(io::IO, e::SerializationError) =
    print(io, "SerializationError: ", e.msg)

function Base.showerror(io::IO, e::SpecificationError)
    print(io, "SpecificationError: ", e.msg)
    e.context === nothing || print(io, " (context=", e.context, ")")
end

function Base.showerror(io::IO, e::DataValidationError)
    print(io, "DataValidationError: ", e.msg)
    e.n_missing === nothing || print(io, " (n_missing=", e.n_missing, ")")
    if e.columns !== nothing && !isempty(e.columns)
        print(io, " (columns=", join(e.columns, ", "), ")")
    end
end

Base.showerror(io::IO, e::DSGESolveError) =
    print(io, "DSGESolveError: ", e.msg)

Base.showerror(io::IO, e::StochasticSingularityError) =
    print(io, "StochasticSingularityError: ", e.msg)

"""
    _is_recoverable_draw_error(e) -> Bool

True for per-draw numerical failures that legitimately arise during a single
Monte-Carlo / bootstrap / posterior draw (`ConvergenceError`,
`SingularSystemError`, `IdentificationError`, `DSGESolveError`,
`LinearAlgebra.SingularException`, `LinearAlgebra.PosDefException`,
`LinearAlgebra.LAPACKException`, `DomainError`). Model/data misspecifications
(`StochasticSingularityError`, `SpecificationError`, `DataValidationError`), I/O
container failures (`SerializationError`), and programming errors (`MethodError`,
`BoundsError`, `UndefVarError`, …) return `false` and propagate immediately.
"""
_is_recoverable_draw_error(e) =
    e isa ConvergenceError ||
    e isa SingularSystemError ||
    e isa IdentificationError ||
    e isa DSGESolveError ||
    e isa LinearAlgebra.SingularException ||
    e isa LinearAlgebra.PosDefException ||
    e isa LinearAlgebra.LAPACKException ||
    e isa DomainError

"""
    _is_numerical_fallback_error(e) -> Bool

True for genuine numerical, linear-algebra, or domain failures that warrant a
fallback (such as jitter escalation, pseudo-inverse, NaN covariance/SE reporting,
or retrying an alternate solver): `SingularException`, `PosDefException`,
`LAPACKException`, `ZeroPivotException`, `DomainError`, `InexactError`,
`OverflowError`, `DivideError`, `ConvergenceError`, `SingularSystemError`,
`IdentificationError`, and `DSGESolveError`. Programming errors (`MethodError`,
`UndefVarError`, `BoundsError`, `TypeError`, `FieldError`, `DimensionMismatch`,
`InterruptException`, `StackOverflowError`) always return `false` and propagate.
"""
_is_numerical_fallback_error(e) =
    e isa LinearAlgebra.SingularException ||
    e isa LinearAlgebra.PosDefException ||
    e isa LinearAlgebra.LAPACKException ||
    e isa LinearAlgebra.ZeroPivotException ||
    e isa DomainError ||
    e isa InexactError ||
    e isa OverflowError ||
    e isa DivideError ||
    e isa ConvergenceError ||
    e isa SingularSystemError ||
    e isa IdentificationError ||
    e isa DSGESolveError ||
    (e isa ArgumentError && (occursin("Infs or NaNs", e.msg) || occursin("LAPACK", e.msg)))

"""
    _is_optimizer_fallback_error(e) -> Bool

True for expected numerical/domain failures (`_is_numerical_fallback_error`) plus
`ArgumentError` and `ErrorException` emitted by external numerical optimizers
(`Optim`, `LineSearches`, `NLopt`) on ill-posed multi-start trials. Programming
errors (`MethodError`, `UndefVarError`, `BoundsError`, `TypeError`, `FieldError`,
`DimensionMismatch`, `InterruptException`, `StackOverflowError`) return `false`
and always propagate immediately.
"""
_is_optimizer_fallback_error(e) =
    _is_numerical_fallback_error(e) ||
    e isa ArgumentError ||
    e isa ErrorException
