# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# linkages.jl — backward/forward linkages, Rasmussen indices, key sectors

"Linkage indices and key-sector classification for an IO table."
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
        Vector{T}(vec(sum(L, dims=2)))                  # row sums of L (Chenery-Watanabe)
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

"Per-sector key-sector classification (`:key`/`:forward`/`:backward`/`:weak`)."
key_sectors(io::IOData) = io_linkages(io).classification
