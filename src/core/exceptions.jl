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

An iterative solver failed to converge. Optional `iters`, `max_iter`,
`residual`, and `tol` carry the stopping diagnostics.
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

A structural model, IV/GMM system, or identification scheme is not identified —
no rotation satisfies the sign or zero restrictions, the restrictions
over-constrain the system, or rank/order conditions fail.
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

A linear system or matrix factorization is (numerically) singular. Optional
`cond` carries the estimated condition number and `collinear_vars` lists any
identified collinear variable names.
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

A model file cannot be read back — an unrecognized on-disk `format_version`, an
unknown or unsupported result type, or a corrupted/missing container. Raised by
[`save_model`](@ref), [`load_model`](@ref), and [`model_info`](@ref); the
message names the expected versus found version so an upgrade path is
discoverable.
"""
struct SerializationError <: MacroModelError
    msg::String
end
SerializationError(msg::AbstractString) = SerializationError(String(msg))

"""
    SpecificationError(msg; context=nothing) <: MacroModelError

A model specification is structurally invalid — malformed `@model` or `@agent`
DSL syntax, incompatible estimator options, or insufficient effective degrees of
freedom (`T_eff <= k`).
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

Input data failed validation — non-finite (`NaN`/`Inf`) entries, empty sample
after filtering or lag trimming, constant series where variation is required, or
invalid panel `(id, time)` structure.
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

DSGE solve or steady-state failure that implies zero posterior mass during
sampling (indeterminacy, no-solution, or steady-state non-convergence), as
opposed to a code bug or structural misspecification.
"""
struct DSGESolveError <: MacroModelError
    msg::String
end
DSGESolveError(msg::AbstractString) = DSGESolveError(String(msg))

"""
    StochasticSingularityError(msg) <: MacroModelError

Raised when a DSGE observation equation is stochastically singular — more
observables than structural shocks (`n_obs > n_shocks`) with no measurement
error — so the model-implied observation covariance is singular and the
likelihood is ill-defined. Distinct from a per-θ numeric failure: it is a
model/data misspecification the user must fix (add measurement error or reduce
observables), so it is NOT swallowed by resampling loops.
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
