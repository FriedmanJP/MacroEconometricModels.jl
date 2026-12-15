# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# environmental.jl — satellite accounts, intensities, multipliers, footprints

"""
    FootprintResult{T<:AbstractFloat} <: AbstractIOResult

Container for consumption-based environmental or satellite footprint accounts returned by
[`io_footprint`](@ref) when `by=:sector`.

# Fields
- `total::Matrix{T}`: total consumption-based footprint matrix (`n_stressor × n_fd`).
- `by_sector::Matrix{T}`: per-sector footprint contribution matrix (`n_stressor × n`).
- `stressors::Vector{String}`: stressor row labels from the extension account.
- `name::String`: name of the satellite extension account.

# See Also
[`io_footprint`](@ref), [`IOExtension`](@ref), [`add_extension!`](@ref)
"""
struct FootprintResult{T<:AbstractFloat} <: AbstractIOResult
    total::Matrix{T}              # stressor × fd_cat (consumption-based)
    by_sector::Matrix{T}          # stressor × sector
    stressors::Vector{String}
    name::String
end

"""
    add_extension!(io, name, F; stressors, unit, F_Y=nothing)

Attach a satellite account `name` with stressor flows `F` (`n_stressor × n`) to
`io`, computing intensities `S = F x̂⁻¹`. `F_Y` (`n_stressor × n_fd`) gives
direct stressor flows in final demand (defaults to zeros).

`unit` accepts a single string (applied to every stressor row) or a vector with
one entry per row; `stressors` accepts a vector of names, or a single string
when `F` has one row.
"""
function add_extension!(io::IOData{T}, name::AbstractString, F::AbstractMatrix;
                        stressors, unit, F_Y=nothing) where {T}
    Fm = Matrix{T}(F)
    n_s = size(Fm, 1)
    size(Fm, 2) == length(io.x) ||
        throw(ArgumentError("F cols ($(size(Fm, 2))) must equal n=$(length(io.x))"))
    S = Fm * Diagonal(_invdiag(io.x))
    FYm = if F_Y === nothing
        zeros(T, n_s, size(io.Y, 2))
    else
        m = Matrix{T}(F_Y)
        size(m) == (n_s, size(io.Y, 2)) || throw(ArgumentError(
            "F_Y must have size ($n_s, $(size(io.Y, 2))) matching (n_stressor, n_fd); got $(size(m))"))
        m
    end
    # Accept a scalar unit string (broadcast to all stressors) or a per-row vector.
    # A bare `String` used to be iterated character-by-character → Char MethodError (#520).
    unit_vec = if unit isa AbstractString
        fill(String(unit), n_s)
    else
        u = collect(String.(unit))
        length(u) == n_s || throw(ArgumentError(
            "unit must be a string or a vector of $n_s strings (one per extension row); got length $(length(u))"))
        u
    end
    # Same scalar-vs-vector trap as `unit` (#520): a bare String broadcasts
    # character-by-character, so handle it explicitly.
    stress_vec = if stressors isa AbstractString
        n_s == 1 || throw(ArgumentError(
            "stressors must be a vector of $n_s names (one per extension row); " *
            "got the single string $(repr(stressors))"))
        [String(stressors)]
    else
        s = collect(String.(stressors))
        length(s) == n_s || throw(ArgumentError(
            "stressors must have length $n_s (one per extension row); got $(length(s))"))
        s
    end
    io.extensions[String(name)] =
        IOExtension{T}(Fm, FYm, S, stress_vec, unit_vec)
    io
end

_get_ext(io, name) = haskey(io.extensions, name) ? io.extensions[name] :
    throw(ArgumentError("no extension '$name'; available: $(collect(keys(io.extensions)))"))

"""
    intensities(io::IOData, name::AbstractString) -> Matrix

Return the direct per-unit-output stressor intensity matrix ``S = F \\hat{x}^{-1}`` for
satellite extension `name` attached to `io`.

# Arguments
- `io::IOData`: Input-Output table containing the named extension.
- `name::AbstractString`: key of the extension in `io.extensions`.

# Returns
- `Matrix`: `n_stressor × n` direct intensity matrix `S`.

# Throws
- `ArgumentError`: if extension `name` is not registered on `io`.

# See Also
[`add_extension!`](@ref), [`emission_multipliers`](@ref), [`io_footprint`](@ref)
"""
intensities(io::IOData, name::AbstractString) = _get_ext(io, name).S

"""
    emission_multipliers(io::IOData, name::AbstractString) -> Matrix

Compute the total (direct plus indirect) consumption-based stressor multiplier matrix
``M = S L`` for satellite extension `name`, where `S` is the intensity matrix and `L` is
the Leontief inverse.

# Arguments
- `io::IOData`: Input-Output table containing the named extension.
- `name::AbstractString`: key of the extension in `io.extensions`.

# Returns
- `Matrix`: `n_stressor × n` total multiplier matrix `M`.

# Throws
- `ArgumentError`: if extension `name` is not registered on `io`.

# See Also
[`intensities`](@ref), [`leontief_inverse`](@ref), [`io_footprint`](@ref)
"""
emission_multipliers(io::IOData, name::AbstractString) =
    _get_ext(io, name).S * leontief_inverse(io)

"""
    io_footprint(io, name; by=:sector) -> FootprintResult{T}
    io_footprint(io, name; by=:region) -> RegionalFootprintResult{T}

Consumption-based account of extension `name`.

- `by=:sector` (default) — `total = M·Y + F_Y` (stressor × final-demand category)
  and `by_sector = M ⊙ y'` (stressor × sector), where `M = S·L` and `y` is total
  final demand. Returns [`FootprintResult`](@ref).
- `by=:region` — production-based vs consumption-based totals per region. Returns
  [`RegionalFootprintResult`](@ref) (defined in the MRIO trade-accounting layer).
"""
function io_footprint(io::IOData{T}, name::AbstractString; by::Symbol=:sector) where {T<:AbstractFloat}
    if by === :region
        return _footprint_by_region(io, name)
    elseif by !== :sector
        throw(ArgumentError("by must be :sector or :region; got :$by"))
    end
    ext = _get_ext(io, name)
    L = leontief_inverse(io)
    M = ext.S * L                                  # stressor × sector
    total = Matrix{T}(M * io.Y .+ ext.F_Y)         # stressor × fd_cat
    y = vec(sum(io.Y, dims=2))
    by_sector = Matrix{T}(M .* reshape(y, 1, :))   # stressor × sector contribution
    FootprintResult{T}(total, by_sector, ext.stressors, String(name))
end
