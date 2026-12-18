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
Validate Hawkins–Simon productivity (`ρ(M) < 1`) and invert `I - M` via LU
factorization without silent Moore–Penrose `pinv` fallback.

When `check_productive=true` (default), verifies:
1. All entries of `M` are finite.
2. Spectral radius `ρ(M) < 1 - tol_rho` (fast `O(n²)` check via `min(‖M‖₁, ‖M‖∞)`
   before falling back to `eigvals`).
3. `(I - M)` is nonsingular under LU factorization with finite inverse `L = (I - M)⁻¹`.
4. For non-negative `M`, all entries of `L` are non-negative within numerical tolerance.

When `check_productive=false`, bypasses the productivity and non-negativity checks
while still throwing `ArgumentError` if `(I - M)` is singular or numerically rank-deficient.
"""
function _checked_io_inverse(M::AbstractMatrix{T}, name::AbstractString;
                             check_productive::Bool=true) where {T<:AbstractFloat}
    n = size(M, 1)
    size(M, 2) == n || throw(ArgumentError(
        "matrix $name must be square; got $(size(M))"))
    all(isfinite, M) || throw(ArgumentError(
        "matrix $name contains non-finite (NaN/Inf) entries; cannot form (I - $name)^(-1)"))
    n == 0 && return zeros(T, 0, 0)

    tol_rho = T === Float64 ? T(1e-12) : T(1e-5)
    tol_neg = T === Float64 ? T(1e-10) : T(1e-4)

    if check_productive
        # Fast O(n²) sufficient bound: ρ(M) ≤ min(‖M‖₁, ‖M‖∞).
        norm1 = opnorm(M, 1)
        norminf = opnorm(M, Inf)
        if !(norm1 < one(T) - tol_rho || norminf < one(T) - tol_rho)
            ρ = T(maximum(abs, eigvals(Matrix{Float64}(M))))
            (isfinite(ρ) && ρ < one(T) - tol_rho) || throw(ArgumentError(
                "Input-Output system violates Hawkins-Simon productivity condition: " *
                "spectral radius ρ($name) = $(Float64(ρ)) >= 1 (requires ρ($name) < 1). " *
                "Pass check_productive=false to bypass productivity validation."))
        end
    end

    ImM = Matrix{T}(I - M)
    F = lu(ImM; check=false)
    issuccess(F) || throw(ArgumentError(
        "Input-Output matrix (I - $name) is singular and cannot be inverted."))
    # Catch numerically singular factors (e.g. exact-1 eigenvalue rounded to ~eps in U).
    u_diag_min = minimum(abs, diag(F.U))
    u_scale = max(one(T), opnorm(ImM, Inf))
    u_diag_min > eps(T) * u_scale * T(max(1, n)) || throw(ArgumentError(
        "Input-Output matrix (I - $name) is singular or numerically rank-deficient " *
        "(min |diag(U)| = $(Float64(u_diag_min)))."))

    L = Matrix{T}(inv(F))
    all(isfinite, L) || throw(ArgumentError(
        "Input-Output inverse (I - $name)^(-1) contains non-finite entries (system is singular)."))

    if check_productive && all(x -> x >= -tol_neg, M)
        scale = max(one(T), maximum(abs, L))
        min_L = minimum(L)
        min_L >= -tol_neg * scale || throw(ArgumentError(
            "Input-Output system violates Hawkins-Simon non-negativity condition: " *
            "min((I - $name)^(-1)) = $(Float64(min_L)) < 0 for non-negative $name. " *
            "Pass check_productive=false to bypass productivity validation."))
    end
    return L
end

"""
    leontief_inverse(io::IOData; check_productive=true) -> Matrix

Compute the Leontief inverse (total requirements) matrix ``L = (I - A)^{-1}``, where
entry ``L_{ij}`` gives total direct and indirect output of sector `i` required per unit
of final demand for sector `j`.

# Arguments
- `io::IOData`: balanced Input-Output table container.

# Keyword Arguments
- `check_productive::Bool=true`: validate Hawkins–Simon productivity (``\\rho(A) < 1`` and
  non-negative inverse for non-negative `A`). Throws `ArgumentError` on non-productive or
  singular systems.

# Returns
- `Matrix`: `n × n` Leontief inverse matrix `L`.

# See Also
[`technical_coefficients`](@ref), [`leontief`](@ref), [`ghosh_inverse`](@ref)
"""
function leontief_inverse(io::IOData{T}; check_productive::Bool=true) where {T}
    A = technical_coefficients(io)
    _checked_io_inverse(A, "A"; check_productive=check_productive)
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
    ghosh_inverse(io::IOData; check_productive=true) -> Matrix

Compute the supply-side Ghosh inverse (output-allocation requirements) matrix
``G = (I - B)^{-1}``, where entry ``G_{ij}`` gives total output generated in sector `j`
per unit of primary value-added input entering sector `i`.

# Arguments
- `io::IOData`: balanced Input-Output table container.

# Keyword Arguments
- `check_productive::Bool=true`: validate Hawkins–Simon productivity (``\\rho(B) < 1`` and
  non-negative inverse for non-negative `B`). Throws `ArgumentError` on non-productive or
  singular systems.

# Returns
- `Matrix`: `n × n` Ghosh inverse matrix `G`.

# See Also
[`allocation_coefficients`](@ref), [`ghosh`](@ref), [`leontief_inverse`](@ref)
"""
function ghosh_inverse(io::IOData{T}; check_productive::Bool=true) where {T}
    B = allocation_coefficients(io)
    _checked_io_inverse(B, "B"; check_productive=check_productive)
end

"""
    leontief(io::IOData; check_productive=true) -> LeontiefModel

Construct the demand-driven [`LeontiefModel`](@ref) representation of `io`, precomputing
both the technical-coefficients matrix `A` and Leontief inverse `L`.

# Arguments
- `io::IOData`: balanced Input-Output table container.

# Keyword Arguments
- `check_productive::Bool=true`: validate Hawkins–Simon productivity (``\\rho(A) < 1``).

# Returns
- `LeontiefModel{T}`: fitted demand-driven Leontief model object.

# See Also
[`LeontiefModel`](@ref), [`technical_coefficients`](@ref), [`leontief_inverse`](@ref), [`ghosh`](@ref)
"""
function leontief(io::IOData{T}; check_productive::Bool=true) where {T}
    A = technical_coefficients(io)
    L = _checked_io_inverse(A, "A"; check_productive=check_productive)
    LeontiefModel{T}(A, L, copy(io.x), io)
end

"""
    ghosh(io::IOData; check_productive=true) -> GhoshModel

Construct the supply-driven [`GhoshModel`](@ref) representation of `io`, precomputing both
the allocation-coefficients matrix `B` and Ghosh inverse `G`.

# Arguments
- `io::IOData`: balanced Input-Output table container.

# Keyword Arguments
- `check_productive::Bool=true`: validate Hawkins–Simon productivity (``\\rho(B) < 1``).

# Returns
- `GhoshModel{T}`: fitted supply-driven Ghosh model object.

# See Also
[`GhoshModel`](@ref), [`allocation_coefficients`](@ref), [`ghosh_inverse`](@ref), [`leontief`](@ref)
"""
function ghosh(io::IOData{T}; check_productive::Bool=true) where {T}
    B = allocation_coefficients(io)
    G = _checked_io_inverse(B, "B"; check_productive=check_productive)
    GhoshModel{T}(B, G, copy(io.x), io)
end
