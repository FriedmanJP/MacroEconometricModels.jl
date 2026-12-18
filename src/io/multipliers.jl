# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# multipliers.jl — output/income/employment multipliers (open & household-closed)

"""
    IOMultipliers{T<:AbstractFloat} <: AbstractIOResult

Container for sectoral Input-Output multipliers computed by [`io_multipliers`](@ref).

# Fields
- `values::Vector{T}`: length-`n` vector of sectoral multiplier values.
- `kind::Symbol`: multiplier type (`:output`, `:income`, or `:employment`).
- `type::Symbol`: model closure (`:open` for Type I or `:closed` for household-closed Type II).
- `sectors::Vector{String}`: sector labels corresponding to `values`.

# See Also
[`io_multipliers`](@ref), [`AbstractIOResult`](@ref)
"""
struct IOMultipliers{T<:AbstractFloat} <: AbstractIOResult
    values::Vector{T}
    kind::Symbol
    type::Symbol
    sectors::Vector{String}
end

# Direct per-unit-output coefficient row for the requested kind.
function _household_coeffs(io::IOData{T}, kind::Symbol) where {T<:AbstractFloat}
    invx = _invdiag(io.x)
    if kind == :output
        return ones(T, length(io.x))
    elseif kind == :income
        size(io.va, 1) >= 1 || throw(ArgumentError(
            "io.va must have at least one value-added row for :income multipliers"))
        return Vector{T}(vec(io.va[1, :]) .* invx)                   # household/labor income / output
    elseif kind == :employment
        haskey(io.extensions, "employment") ||
            throw(ArgumentError("no 'employment' extension; add one with add_extension!"))
        F = io.extensions["employment"].F
        return Vector{T}(vec(sum(F, dims=1)) .* invx)
    else
        throw(ArgumentError("kind must be :output, :income, or :employment"))
    end
end

"""
    io_multipliers(io; kind=:output, closed=false) -> IOMultipliers{T}

Sectoral multipliers. `kind` selects `:output` (column sums of `L`), `:income`
(household/labor compensation weighted using row 1 of `io.va`), or `:employment`
(jobs-weighted, needs an `employment` extension). `closed=true` closes the model
with respect to households (Type II), requiring at least 2 value-added rows so
non-household leakage keeps ``I - \\bar{A}`` nonsingular.
"""
function io_multipliers(io::IOData{T}; kind::Symbol=:output, closed::Bool=false) where {T<:AbstractFloat}
    L = leontief_inverse(io)
    h = _household_coeffs(io, kind)
    if !closed
        vals = kind == :output ? vec(sum(L, dims=1)) : vec(L' * h)
        type_sym = :open
    else
        n = length(io.x)
        L2 = _closed_leontief(io)            # income-closed (n+1)×(n+1) inverse
        if kind == :output
            vals = vec(sum(view(L2, 1:n, 1:n), dims=1))   # production column sums
        elseif kind == :income
            vals = collect(view(L2, n + 1, 1:n))          # induced household-income row
        else  # employment (or other): induced effects via production rows
            vals = vec(transpose(view(L2, 1:n, 1:n)) * h)
        end
        type_sym = :closed
    end
    IOMultipliers{T}(Vector{T}(vals), kind, type_sym, copy(io.sectors))
end

# Build the household-closed (n+1)×(n+1) coefficient matrix Abar and validate
# both open productivity (ρ(A) < 1) and Schur-complement leakage (hinc' L hc < 1).
function _closed_Abar(io::IOData{T}; check_productive::Bool=true) where {T<:AbstractFloat}
    size(io.va, 1) >= 2 || throw(ArgumentError(
        "closed household Leontief model requires at least 2 value-added rows " *
        "(row 1 = household compensation, remaining rows = non-household leakage); " *
        "got size(io.va, 1) = $(size(io.va, 1))"))
    A = technical_coefficients(io)
    n = size(A, 1)
    invx = _invdiag(io.x)
    hinc = vec(io.va[1, :]) .* invx          # compensation per unit output
    y = vec(sum(io.Y, dims=2))
    ysum = sum(y)
    ysum > zero(T) || throw(ArgumentError(
        "closed household Leontief model requires positive total final demand; got $ysum"))
    hc = y ./ ysum                           # household consumption column shares
    # Schur-complement productivity check: det(I - Abar) = det(I - A) * (1 - hinc' L hc).
    # Non-household leakage requires feedback s = hinc' L hc < 1 strictly.
    L = _checked_io_inverse(A, "A"; check_productive=check_productive)
    s = dot(hinc, L * hc)
    tol_s = T === Float64 ? T(1e-10) : T(1e-5)
    (isfinite(s) && s < one(T) - tol_s) || throw(ArgumentError(
        "closed household Leontief matrix (I - Abar) is singular or non-productive " *
        "(household feedback hinc' L hc = $(Float64(s)) >= 1); ensure row 1 of io.va " *
        "is strictly smaller than total value added to preserve non-household leakage"))
    return Matrix{T}([A hc; reshape(Vector{T}(hinc), 1, n) zero(T)])
end

# Close the model w.r.t. households: append a household-income row (the first
# value-added category, i.e. compensation, so the model retains leakage) and a
# household-consumption column (final-demand shares) to A, then invert.
function _closed_leontief(io::IOData{T}; check_productive::Bool=true) where {T<:AbstractFloat}
    Abar = _closed_Abar(io; check_productive=check_productive)
    _checked_io_inverse(Abar, "Abar"; check_productive=check_productive)
end
