# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# impact.jl — final-demand impact / scenario API (open, closed, mixed)

"""
    ImpactResult{T<:AbstractFloat} <: AbstractIOResult

Output of [`io_impact`](@ref): total and per-sector impacts of a final-demand
scenario through the Leontief inverse (optionally household-closed or mixed).

# Fields
- `total` — economy-wide impact (sum of `by_sector` for `:output`; weighted sum otherwise)
- `by_sector` — ``n \\times 1`` impact by producing sector
- `dy` — ``n \\times 1`` final-demand change used
- `kind` — quantity impacted (`:output`, `:va`, `:income`, `:employment`, or an extension name)
- `type` — `:open`, `:closed` (household-closed), `:mixed` (open mixed when `fix` is nonempty),
  or `:closed_mixed` (household-closed mixed when `closed=true` and `fix` is nonempty)
- `sectors` — sector labels
- `fixed` — indices of output-exogenous sectors (mixed model); empty for the pure demand model
"""
struct ImpactResult{T<:AbstractFloat} <: AbstractIOResult
    total::T
    by_sector::Vector{T}
    dy::Vector{T}
    kind::Symbol
    type::Symbol
    sectors::Vector{String}
    fixed::Vector{Int}
end

"""
    io_impact(io, dy; kind=:output, closed=false, fix=Dict(), check_productive=true) -> ImpactResult{T}

Scenario wrapper for classical impact analysis (column orientation).

Given a final-demand change ``\\Delta y`` (length-``n`` vector or
`Dict(sector => Δ)`), returns the production programme

```math
\\Delta x = L\\,\\Delta y
```

and the associated impact of `kind` through ``L`` (or the household-closed inverse
when `closed=true`).

# Arguments
- `dy` — length-``n`` final-demand change, or a `Dict` of sector index/name → change
- `kind` — `:output` (default), `:va` (total value-added weighted),
  `:income` (household/labor compensation weighted via row 1 of `io.va`,
  matching [`io_multipliers`](@ref)), `:employment` (needs an `employment`
  extension), or a `Symbol`/`String` naming any satellite extension (uses the
  first stressor row as the intensity)
- `closed` — `false` (open model, default) or `true` (household-closed). When combined
  with a nonempty `fix`, solves the household-closed mixed endogenous/exogenous model
  (returning `type === :closed_mixed`).
- `fix` — `Dict(sector => x̄)` of **exogenous outputs** for the mixed model
  (Miller & Blair ch. 13). Endogenous sectors (and households when `closed=true`) still
  respond to demand; exogenous sectors' outputs are held at `x̄` and their residual final
  demand is implied.
- `check_productive::Bool=true` — validate Hawkins–Simon productivity (`ρ(A) < 1`) before
  inverting the Leontief or mixed-model system.

# Orientation
Column orientation: ``A = Z\\hat{x}^{-1}``, ``x = L y``, ``A_{ij}`` = input of
``i`` per unit output of ``j``.
"""
function io_impact(io::IOData{T}, dy;
                   kind=:output, closed::Bool=false, fix=Dict(),
                   check_productive::Bool=true) where {T<:AbstractFloat}
    n = length(io.x)
    dyv = _impact_dy(io, dy, n)
    kind_sym = kind isa Symbol ? kind : Symbol(kind)

    fixed_idx = Int[]
    if !(fix isa AbstractDict) || !isempty(fix)
        fix isa AbstractDict || throw(ArgumentError("fix must be a Dict(sector => x̄)"))
        for (k, _) in fix
            append!(fixed_idx, _sector_indices(io, k))
        end
        unique!(sort!(fixed_idx))
    end

    if !isempty(fixed_idx)
        x_new = _mixed_model_output(io, dyv, fix;
                                    closed=closed, check_productive=check_productive)
        dx = x_new .- io.x
        by_sec, total = _impact_from_dx(io, dx, kind_sym)
        type_sym = closed ? :closed_mixed : :mixed
        return ImpactResult{T}(total, by_sec, dyv, kind_sym, type_sym,
                               copy(io.sectors), fixed_idx)
    end

    if !closed
        L = leontief_inverse(io; check_productive=check_productive)
        dx = L * dyv
        type_sym = :open
    else
        L2 = _closed_leontief(io; check_productive=check_productive)
        # Household-closed: augment dy with a zero household-exogenous entry and take
        # the production block of the response.
        dy2 = vcat(dyv, zero(T))
        dx2 = L2 * dy2
        dx = dx2[1:n]
        type_sym = :closed
    end

    by_sec, total = _impact_from_dx(io, dx, kind_sym)
    ImpactResult{T}(total, by_sec, dyv, kind_sym, type_sym, copy(io.sectors), Int[])
end

function _impact_dy(io::IOData{T}, dy, n::Int) where {T<:AbstractFloat}
    if dy isa AbstractDict
        v = zeros(T, n)
        for (k, val) in dy
            idx = _sector_indices(io, k)
            length(idx) == 1 || throw(ArgumentError(
                "dy key must identify a single sector; got $k → $idx"))
            v[idx[1]] = T(val)
        end
        return v
    end
    v = T.(vec(collect(dy)))
    length(v) == n || throw(ArgumentError(
        "dy length $(length(v)) must equal n=$n"))
    return v
end

# Map a production change Δx into the requested impact metric.
function _impact_from_dx(io::IOData{T}, dx::AbstractVector, kind::Symbol) where {T<:AbstractFloat}
    h = _impact_coeffs(io, kind)
    by_sec = kind === :output ? Vector{T}(dx) : Vector{T}(h .* dx)
    total = sum(by_sec)
    return by_sec, T(total)
end

function _impact_coeffs(io::IOData{T}, kind::Symbol) where {T<:AbstractFloat}
    invx = _invdiag(io.x)
    if kind === :output
        return ones(T, length(io.x))
    elseif kind === :va
        return Vector{T}(vec(sum(io.va, dims=1)) .* invx)
    elseif kind === :income
        size(io.va, 1) >= 1 || throw(ArgumentError(
            "io.va must have at least one value-added row for :income impacts"))
        return Vector{T}(vec(io.va[1, :]) .* invx)
    elseif kind === :employment
        haskey(io.extensions, "employment") ||
            throw(ArgumentError("no 'employment' extension; add one with add_extension!"))
        F = io.extensions["employment"].F
        return Vector{T}(vec(sum(F, dims=1)) .* invx)
    else
        # Treat as satellite-extension name (first stressor row).
        name = String(kind)
        haskey(io.extensions, name) || throw(ArgumentError(
            "kind must be :output, :va, :income, :employment, or an extension name; " *
            "got :$kind (available extensions: $(collect(keys(io.extensions))))"))
        S = io.extensions[name].S
        return Vector{T}(vec(S[1, :]))
    end
end

# Miller & Blair ch. 13 mixed endogenous/exogenous model (open or household-closed).
# Sectors in `fix` have exogenous gross output; remaining sectors (and households when
# `closed=true`) are demand-driven. Returns the full output vector x under the scenario.
function _mixed_model_output(io::IOData{T}, dy::AbstractVector, fix::AbstractDict;
                             closed::Bool=false,
                             check_productive::Bool=true) where {T<:AbstractFloat}
    n = length(io.x)
    y0 = vec(sum(io.Y, dims=2))
    y = y0 .+ dy

    fixed = Int[]
    x_fix = zeros(T, n)
    for (k, val) in fix
        idx = _sector_indices(io, k)
        length(idx) == 1 || throw(ArgumentError(
            "fix key must identify a single sector; got $k → $idx"))
        i = idx[1]
        push!(fixed, i)
        x_fix[i] = T(val)
    end
    unique!(sort!(fixed))
    endo = setdiff(collect(1:n), fixed)

    if !closed
        isempty(endo) && return Vector{T}(x_fix)
        A = technical_coefficients(io)
        # Partition: x_U = (I − A_UU)⁻¹ (y_U + A_UK x_K)
        A_UU = A[endo, endo]
        A_UK = isempty(fixed) ? zeros(T, length(endo), 0) : A[endo, fixed]
        x_K = x_fix[fixed]
        rhs = y[endo] .+ A_UK * x_K
        L_UU = _checked_io_inverse(A_UU, "A_UU"; check_productive=check_productive)
        x_U = L_UU * rhs

        x = zeros(T, n)
        x[endo] = x_U
        x[fixed] = x_K
        return x
    end

    # Household-closed mixed model: validate household closure (requires >=2 VA rows and
    # household feedback < 1), then treat endogenous production sectors + household (n+1)
    # jointly in changes: Δx_Ũ = (I − Abar_ŨŨ)⁻¹ ([Δy_U; 0] + Abar_ŨK Δx_K).
    Abar = _closed_Abar(io; check_productive=check_productive)
    isempty(endo) && return Vector{T}(x_fix)

    endo_aug = vcat(endo, n + 1)
    dx_K = x_fix[fixed] .- io.x[fixed]
    Abar_UU = Abar[endo_aug, endo_aug]
    Abar_UK = Abar[endo_aug, fixed]
    dy_aug = vcat(Vector{T}(dy[endo]), zero(T))
    rhs_aug = dy_aug .+ Abar_UK * dx_K
    Lbar_UU = _checked_io_inverse(Abar_UU, "Abar_UU"; check_productive=check_productive)
    dx_aug = Lbar_UU * rhs_aug

    x = copy(io.x)
    x[endo] .+= dx_aug[1:length(endo)]
    x[fixed] = x_fix[fixed]
    return x
end
