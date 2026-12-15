# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# types.jl — Input-Output data container & metadata

"""
    AbstractIOResult

Abstract supertype for Input-Output and multi-regional Input-Output (MRIO) analysis
result containers.

Subtypes hold multipliers, linkage indices, environmental footprints, structural
decomposition analyses, and trade value-added decompositions.

# See Also
[`IOMultipliers`](@ref), [`LinkageResult`](@ref), [`FootprintResult`](@ref), [`SDAResult`](@ref)
"""
abstract type AbstractIOResult end

"""
    IOExtension{T<:AbstractFloat}

Satellite or environmental extension account attached to an [`IOData`](@ref) table, such as
greenhouse gas emissions, energy use, or employment.

# Fields
- `F::Matrix{T}`: stressor flows matrix (`n_stressor × n`).
- `F_Y::Matrix{T}`: direct stressor flows in final demand (`n_stressor × n_fd`; may be zero or empty).
- `S::Matrix{T}`: per-unit-output stressor intensity matrix ``S = F \\hat{x}^{-1}`` (`n_stressor × n`).
- `stressors::Vector{String}`: labels for each stressor row.
- `unit::Vector{String}`: measurement unit strings for each stressor row.

# See Also
[`IOData`](@ref), [`add_extension!`](@ref), [`intensities`](@ref), [`io_footprint`](@ref)
"""
struct IOExtension{T<:AbstractFloat}
    F::Matrix{T}            # stressor flows           (n_stressor × n)
    F_Y::Matrix{T}          # stressor in final demand (n_stressor × n_fd), may be empty
    S::Matrix{T}            # intensities S = F x̂⁻¹    (n_stressor × n)
    stressors::Vector{String}
    unit::Vector{String}
end

"""
    IOMetadata
    IOMetadata(; source="", version="")

Provenance and download log metadata attached to an [`IOData`](@ref) table.

# Fields
- `source::String`: upstream dataset or registry identifier (e.g. `"ICIO"`, `"WIOD"`).
- `version::String`: release or vintage string of the source table.
- `history::Vector{String}`: timestamped provenance and transformation log entries.
- `files::Vector{Pair{String,String}}`: mapping of source `url => local_filename` pairs.

# Keyword Arguments
- `source::AbstractString=""`: upstream dataset identifier.
- `version::AbstractString=""`: release or vintage identifier.

# See Also
[`IOData`](@ref), [`list_io_sources`](@ref)
"""
mutable struct IOMetadata
    source::String
    version::String
    history::Vector{String}
    files::Vector{Pair{String,String}}   # url => local filename
end
IOMetadata(; source="", version="") =
    IOMetadata(source, version, String[], Pair{String,String}[])

"""
    IOData{T<:AbstractFloat} <: AbstractMacroData
    IOData(Z, Y, va; sectors=String[], regions=["total"], fd_cats=String[], va_cats=String[], unit="", year=nothing, source="", meta=IOMetadata(), check=true)
    IOData(Z, Y, x::AbstractVector; va=nothing, sectors=String[], regions=["total"], fd_cats=String[], va_cats=String[], unit="", year=nothing, source="", meta=IOMetadata(), check=true)

Input-Output and multi-regional Input-Output (MRIO) table container storing intermediate
flows, final demand, value added, gross output, labels, and satellite accounts.

The first constructor computes gross output `x` from the row balance
``x = Z \\mathbf{1} + Y \\mathbf{1}``; the second takes `x` directly and derives a single
value-added row when `va` is not supplied.

# Fields
- `Z::Matrix{T}`: `n × n` intermediate-flow matrix (`n = nregions * nsectors`).
- `Y::Matrix{T}`: `n × n_fd` final-demand matrix.
- `va::Matrix{T}`: `n_va × n` value-added matrix.
- `x::Vector{T}`: length-`n` gross output vector.
- `sectors::Vector{String}`: length-`n` sector (or region-sector) labels.
- `regions::Vector{String}`: region labels (length `1` for a single-region table).
- `fd_cats::Vector{String}`: final-demand category labels (`length == size(Y, 2)`).
- `va_cats::Vector{String}`: value-added category labels (`length == size(va, 1)`).
- `extensions::Dict{String,IOExtension{T}}`: named satellite/environmental extension accounts.
- `unit::String`: monetary or physical unit description for flow matrices.
- `year::Union{Int,Nothing}`: reference calendar year of the table, if applicable.
- `source::String`: dataset source identifier.
- `meta::IOMetadata`: provenance and download metadata record.

# Keyword Arguments
- `va=nothing`: optional `n_va × n` value-added matrix (for the `(Z, Y, x)` constructor;
  defaults to a single residual row `x' - colsum(Z)`).
- `sectors=String[]`: sector labels (auto-generated as `"sector1"`, … when empty).
- `regions=["total"]`: region names for single-region or MRIO tables.
- `fd_cats=String[]`: final-demand category labels (auto-generated when empty).
- `va_cats=String[]`: value-added category labels (auto-generated when empty).
- `unit=""`: monetary unit label for the table.
- `year=nothing`: optional integer reference year.
- `source=""`: dataset source name.
- `meta=IOMetadata()`: provenance metadata container.
- `check::Bool=true`: validate row and column accounting balance identities on construction.

# See Also
[`IOMetadata`](@ref), [`IOExtension`](@ref), [`leontief`](@ref), [`ghosh`](@ref)
"""
struct IOData{T<:AbstractFloat} <: AbstractMacroData
    Z::Matrix{T}
    Y::Matrix{T}
    va::Matrix{T}
    x::Vector{T}
    sectors::Vector{String}
    regions::Vector{String}
    fd_cats::Vector{String}
    va_cats::Vector{String}
    extensions::Dict{String,IOExtension{T}}
    unit::String
    year::Union{Int,Nothing}
    source::String
    meta::IOMetadata
end

"Guarded reciprocal of a vector (`0 ↦ 0`), used to form `x̂⁻¹`."
_invdiag(x::AbstractVector{T}) where {T} = T[xi == zero(T) ? zero(T) : one(T) / xi for xi in x]

function IOData(Z::AbstractMatrix, Y::AbstractMatrix, va::AbstractMatrix;
                sectors=String[], regions=["total"],
                fd_cats=String[], va_cats=String[],
                unit="", year=nothing, source="", meta=IOMetadata(),
                check::Bool=true)
    T = promote_type(float(eltype(Z)), float(eltype(Y)), float(eltype(va)))
    Zm = Matrix{T}(Z); Ym = Matrix{T}(Y); Vm = Matrix{T}(va)
    x = vec(sum(Zm, dims=2)) .+ vec(sum(Ym, dims=2))
    _build_iodata(Zm, Ym, Vm, x, sectors, regions, fd_cats, va_cats,
                  unit, year, source, meta, check)
end

function IOData(Z::AbstractMatrix, Y::AbstractMatrix, x::AbstractVector;
                va=nothing, sectors=String[], regions=["total"],
                fd_cats=String[], va_cats=String[],
                unit="", year=nothing, source="", meta=IOMetadata(),
                check::Bool=true)
    T = promote_type(float(eltype(Z)), float(eltype(Y)), float(eltype(x)))
    Zm = Matrix{T}(Z); Ym = Matrix{T}(Y); xv = Vector{T}(x)
    Vm = va === nothing ? reshape(xv .- vec(sum(Zm, dims=1)), 1, length(xv)) : Matrix{T}(va)
    _build_iodata(Zm, Ym, Vm, xv, sectors, regions, fd_cats, va_cats,
                  unit, year, source, meta, check)
end

function _build_iodata(Zm::Matrix{T}, Ym, Vm, x, sectors, regions, fd_cats, va_cats,
                       unit, year, source, meta, check) where {T}
    n = size(Zm, 1)
    size(Zm, 2) == n || throw(ArgumentError("Z must be square; got $(size(Zm))"))
    size(Ym, 1) == n || throw(ArgumentError("Y rows ($(size(Ym, 1))) must equal n=$n"))
    size(Vm, 2) == n || throw(ArgumentError("va cols ($(size(Vm, 2))) must equal n=$n"))
    secs = isempty(sectors) ? ["sector$(i)" for i in 1:n] : collect(String.(sectors))
    length(secs) == n || throw(ArgumentError(
        "sectors length ($(length(secs))) must equal n=$n"))
    fds  = isempty(fd_cats) ? ["fd$(j)" for j in 1:size(Ym, 2)] : collect(String.(fd_cats))
    length(fds) == size(Ym, 2) || throw(ArgumentError(
        "fd_cats length ($(length(fds))) must equal size(Y, 2)=$(size(Ym, 2))"))
    vas  = isempty(va_cats) ? ["va$(j)" for j in 1:size(Vm, 1)] : collect(String.(va_cats))
    length(vas) == size(Vm, 1) || throw(ArgumentError(
        "va_cats length ($(length(vas))) must equal size(va, 1)=$(size(Vm, 1))"))
    if check
        tol_c = T === Float64 ? T(1e-6) : T(1e-4)
        rowbal = vec(sum(Zm, dims=2)) .+ vec(sum(Ym, dims=2))
        colbal = vec(sum(Zm, dims=1)) .+ vec(sum(Vm, dims=1))
        all(abs.(rowbal .- x) .<= tol_c .* max.(one(T), abs.(x))) ||
            throw(ArgumentError("row balance violated: x ≠ rowsum(Z)+rowsum(Y)"))
        all(abs.(colbal .- x) .<= tol_c .* max.(one(T), abs.(x))) ||
            throw(ArgumentError("column balance violated: x ≠ colsum(Z)+colsum(va)"))
    end
    IOData{T}(Zm, Ym, Vm, x, secs, collect(String.(regions)), fds, vas,
              Dict{String,IOExtension{T}}(), unit, year, source, meta)
end

"""
    nsectors(io::IOData) -> Int

Return the number of sectors per region in `io` (`length(io.sectors) ÷ max(1, length(io.regions))`).

# Arguments
- `io::IOData`: single-region or multi-regional Input-Output table.

# Returns
- `Int`: number of distinct sectors per region.

# See Also
[`nregions`](@ref), [`labels`](@ref), [`IOData`](@ref)
"""
nsectors(io::IOData) = length(io.sectors) ÷ max(1, length(io.regions))

"""
    nregions(io::IOData) -> Int

Return the number of regions represented in `io` (`1` for a single-region Input-Output table).

# Arguments
- `io::IOData`: single-region or multi-regional Input-Output table.

# Returns
- `Int`: count of regions in `io.regions`.

# See Also
[`nsectors`](@ref), [`labels`](@ref), [`IOData`](@ref)
"""
nregions(io::IOData) = length(io.regions)

"""
    labels(io::IOData) -> Vector{String}

Return the sector (or region-sector) labels stored on `io`.

# Arguments
- `io::IOData`: single-region or multi-regional Input-Output table.

# Returns
- `Vector{String}`: vector of row/column sector identifiers `io.sectors`.

# See Also
[`nsectors`](@ref), [`nregions`](@ref), [`IOData`](@ref)
"""
labels(io::IOData) = io.sectors
Base.size(io::IOData) = (length(io.x), size(io.Y, 2))
StatsAPI.nobs(io::IOData) = length(io.x)
nvars(io::IOData) = length(io.sectors)
varnames(io::IOData) = io.sectors
