# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# coefficients.jl — technical/allocation coefficients & Leontief/Ghosh inverses

"""
    LeontiefModel{T<:AbstractFloat} <: StatsAPI.StatisticalModel

Demand-driven Leontief representation of an Input-Output table linking final demand to
gross output via ``x = (I - A)^{-1} y``.

# Fields
- `A::Matrix{T}`: `n × n` technical-coefficients matrix ``A = Z \\hat{x}^{-1}``.
- `L::Matrix{T}`: `n × n` Leontief inverse (total requirements) matrix ``L = (I - A)^{-1}``.
- `x::Vector{T}`: length-`n` baseline gross output vector.
- `io::IOData{T}`: underlying [`IOData`](@ref) table container.

# See Also
[`leontief`](@ref), [`technical_coefficients`](@ref), [`leontief_inverse`](@ref), [`GhoshModel`](@ref)
"""
struct LeontiefModel{T<:AbstractFloat} <: StatsAPI.StatisticalModel
    A::Matrix{T}
    L::Matrix{T}
    x::Vector{T}
    io::IOData{T}
end

"""
    GhoshModel{T<:AbstractFloat} <: StatsAPI.StatisticalModel

Supply-driven Ghosh representation of an Input-Output table linking primary inputs (value
added) to gross output via ``x' = v' (I - B)^{-1}``.

# Fields
- `B::Matrix{T}`: `n × n` allocation-coefficients matrix ``B = \\hat{x}^{-1} Z``.
- `G::Matrix{T}`: `n × n` Ghosh inverse (output-allocation) matrix ``G = (I - B)^{-1}``.
- `x::Vector{T}`: length-`n` baseline gross output vector.
- `io::IOData{T}`: underlying [`IOData`](@ref) table container.

# See Also
[`ghosh`](@ref), [`allocation_coefficients`](@ref), [`ghosh_inverse`](@ref), [`LeontiefModel`](@ref)
"""
struct GhoshModel{T<:AbstractFloat} <: StatsAPI.StatisticalModel
    B::Matrix{T}
    G::Matrix{T}
    x::Vector{T}
    io::IOData{T}
end

"""
    technical_coefficients(io::IOData) -> Matrix

Compute the direct input technical-coefficients matrix ``A = Z \\hat{x}^{-1}``, where
entry ``A_{ij}`` is the intermediate input from sector `i` required per unit of gross
output in sector `j`.

# Arguments
- `io::IOData`: balanced Input-Output table container.

# Returns
- `Matrix`: `n × n` technical-coefficients matrix `A`.

# See Also
[`leontief_inverse`](@ref), [`leontief`](@ref), [`allocation_coefficients`](@ref)
"""
technical_coefficients(io::IOData) = io.Z * Diagonal(_invdiag(io.x))

"""
    leontief_inverse(io::IOData) -> Matrix

Compute the Leontief inverse (total requirements) matrix ``L = (I - A)^{-1}``, where
entry ``L_{ij}`` gives total direct and indirect output of sector `i` required per unit
of final demand for sector `j`.

# Arguments
- `io::IOData`: balanced Input-Output table container.

# Returns
- `Matrix`: `n × n` Leontief inverse matrix `L`.

# See Also
[`technical_coefficients`](@ref), [`leontief`](@ref), [`ghosh_inverse`](@ref)
"""
function leontief_inverse(io::IOData{T}) where {T}
    A = technical_coefficients(io)
    Matrix{T}(inv(I - A))
end

"""
    allocation_coefficients(io::IOData) -> Matrix

Compute the supply-side allocation-coefficients matrix ``B = \\hat{x}^{-1} Z``, where
entry ``B_{ij}`` is the share of sector `i`'s gross output sold as intermediate input to
sector `j`.

# Arguments
- `io::IOData`: balanced Input-Output table container.

# Returns
- `Matrix`: `n × n` allocation-coefficients matrix `B`.

# See Also
[`ghosh_inverse`](@ref), [`ghosh`](@ref), [`technical_coefficients`](@ref)
"""
allocation_coefficients(io::IOData) = Diagonal(_invdiag(io.x)) * io.Z

"""
    ghosh_inverse(io::IOData) -> Matrix

Compute the supply-side Ghosh inverse (output-allocation requirements) matrix
``G = (I - B)^{-1}``, where entry ``G_{ij}`` gives total output generated in sector `j`
per unit of primary value-added input entering sector `i`.

# Arguments
- `io::IOData`: balanced Input-Output table container.

# Returns
- `Matrix`: `n × n` Ghosh inverse matrix `G`.

# See Also
[`allocation_coefficients`](@ref), [`ghosh`](@ref), [`leontief_inverse`](@ref)
"""
function ghosh_inverse(io::IOData{T}) where {T}
    B = allocation_coefficients(io)
    Matrix{T}(inv(I - B))
end

"""
    leontief(io::IOData) -> LeontiefModel

Construct the demand-driven [`LeontiefModel`](@ref) representation of `io`, precomputing
both the technical-coefficients matrix `A` and Leontief inverse `L`.

# Arguments
- `io::IOData`: balanced Input-Output table container.

# Returns
- `LeontiefModel{T}`: fitted demand-driven Leontief model object.

# See Also
[`LeontiefModel`](@ref), [`technical_coefficients`](@ref), [`leontief_inverse`](@ref), [`ghosh`](@ref)
"""
function leontief(io::IOData{T}) where {T}
    A = technical_coefficients(io)
    L = Matrix{T}(inv(I - A))
    LeontiefModel{T}(A, L, copy(io.x), io)
end

"""
    ghosh(io::IOData) -> GhoshModel

Construct the supply-driven [`GhoshModel`](@ref) representation of `io`, precomputing both
the allocation-coefficients matrix `B` and Ghosh inverse `G`.

# Arguments
- `io::IOData`: balanced Input-Output table container.

# Returns
- `GhoshModel{T}`: fitted supply-driven Ghosh model object.

# See Also
[`GhoshModel`](@ref), [`allocation_coefficients`](@ref), [`ghosh_inverse`](@ref), [`leontief`](@ref)
"""
function ghosh(io::IOData{T}) where {T}
    B = allocation_coefficients(io)
    G = Matrix{T}(inv(I - B))
    GhoshModel{T}(B, G, copy(io.x), io)
end
