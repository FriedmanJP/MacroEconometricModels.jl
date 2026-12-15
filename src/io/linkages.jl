# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# linkages.jl — backward/forward linkages, Rasmussen indices, key sectors

"""
    LinkageResult{T<:AbstractFloat} <: AbstractIOResult

Container for backward/forward linkage indices, Rasmussen dispersion indices, and
key-sector classifications computed by [`io_linkages`](@ref).

# Fields
- `backward::Vector{T}`: length-`n` vector of raw backward linkages (column sums of `L`).
- `forward::Vector{T}`: length-`n` vector of raw forward linkages (row sums of `G` or `L`).
- `Ui::Vector{T}`: Rasmussen power-of-dispersion index (normalized backward linkages).
- `Uj::Vector{T}`: Rasmussen sensitivity-of-dispersion index (normalized forward linkages).
- `classification::Vector{Symbol}`: per-sector quadrant label (`:key`, `:backward`, `:forward`, or `:weak`).
- `sectors::Vector{String}`: sector labels corresponding to each index entry.

# See Also
[`io_linkages`](@ref), [`key_sectors`](@ref), [`AbstractIOResult`](@ref)
"""
struct LinkageResult{T<:AbstractFloat} <: AbstractIOResult
    backward::Vector{T}
    forward::Vector{T}
    Ui::Vector{T}                  # power of dispersion (backward, normalized)
    Uj::Vector{T}                  # sensitivity of dispersion (forward, normalized)
    classification::Vector{Symbol}
    sectors::Vector{String}
end

"""
    io_linkages(io; forward=:ghosh) -> LinkageResult{T}

Backward linkages (column sums of `L`) and forward linkages (row sums of the
Ghosh inverse `G` by default, or of `L` with `forward=:leontief`). Rasmussen
power-of-dispersion (`Ui`) and sensitivity-of-dispersion (`Uj`) indices are the
linkages normalized by their overall average, and the per-sector
classification follows the `(Ui, Uj)` quadrants.
"""
function io_linkages(io::IOData{T}; forward::Symbol=:ghosh) where {T<:AbstractFloat}
    L = leontief_inverse(io)
    n = size(L, 1)
    backward = Vector{T}(vec(sum(L, dims=1)))           # column sums of L
    fwd = if forward == :ghosh
        Vector{T}(vec(sum(ghosh_inverse(io), dims=2)))  # row sums of G
    elseif forward == :leontief
        Vector{T}(vec(sum(L, dims=2)))                  # row sums of L (Leontief forward linkage)
    else
        throw(ArgumentError("forward must be :ghosh or :leontief"))
    end
    Ui = Vector{T}(backward ./ (sum(backward) / n))
    Uj = Vector{T}(fwd ./ (sum(fwd) / n))
    classification = [_classify(Ui[i], Uj[i]) for i in 1:n]
    LinkageResult{T}(backward, fwd, Ui, Uj, classification, copy(io.sectors))
end

_classify(ui, uj) = ui > 1 && uj > 1 ? :key :
                    ui > 1 && uj <= 1 ? :backward :
                    ui <= 1 && uj > 1 ? :forward : :weak

"""
    key_sectors(io::IOData; forward::Symbol=:ghosh) -> Vector{Symbol}

Classify each sector of an Input-Output table into its Rasmussen linkage quadrant
(`:key`, `:backward`, `:forward`, or `:weak`).

# Arguments
- `io::IOData`: balanced Input-Output table container.

# Keyword Arguments
- `forward::Symbol=:ghosh`: forward-linkage basis passed to [`io_linkages`](@ref)
  (`:ghosh` for row sums of `G`, or `:leontief` for row sums of `L`).

# Returns
- `Vector{Symbol}`: length-`n` vector of quadrant classifications from [`io_linkages`](@ref).

# See Also
[`io_linkages`](@ref), [`LinkageResult`](@ref)
"""
key_sectors(io::IOData; forward::Symbol=:ghosh) = io_linkages(io; forward=forward).classification
