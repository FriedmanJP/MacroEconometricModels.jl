# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# network.jl — network / granularity statistics for IO tables

"""
    NetworkStatsResult{T<:AbstractFloat} <: AbstractIOResult

Output of [`io_network_stats`](@ref): concentration, multiplier dispersion, average
propagation lengths, and degree structure of an IO table.

# Fields
- `domar` — Domar weights ``\\lambda_i = x_i / \\mathrm{GDP}``
- `herfindahl` — Herfindahl index of Domar weights ``\\sum_i \\lambda_i^2``
  (Gabaix granular-residual concentration ingredient)
- `multipliers` — Open output multipliers (column sums of ``L``)
- `multiplier_dispersion` — standard deviation of output multipliers
- `apl` — ``n \\times n`` average-propagation-length matrix (Dietzenbacher et al. 2005)
- `in_degree` — weighted in-degrees of ``A`` (row sums: intermediate sales intensity)
- `out_degree` — weighted out-degrees of ``A`` (column sums: intermediate purchase intensity)
- `upstreamness` — Antràs et al. (2012) upstreamness ``\\sum_j G_{ij}`` (row sums of Ghosh inverse ``G = (I - B)^{-1}``)
- `downstreamness` — column sums of ``L`` (equals output multipliers under open model)
- `sectors` — sector labels
"""
struct NetworkStatsResult{T<:AbstractFloat} <: AbstractIOResult
    domar::Vector{T}
    herfindahl::T
    multipliers::Vector{T}
    multiplier_dispersion::T
    apl::Matrix{T}
    in_degree::Vector{T}
    out_degree::Vector{T}
    upstreamness::Vector{T}
    downstreamness::Vector{T}
    sectors::Vector{String}
end

"""
    io_network_stats(io) -> NetworkStatsResult{T}

Network and granularity statistics for a classical IO table (column orientation).

Computes:
1. **Domar weights** and their **Herfindahl** concentration
   ``H = \\sum_i \\lambda_i^2`` — the key ingredient of the Gabaix (2011)
   granular residual (idiosyncratic shocks reweighted by Domar shares).
2. **Output-multiplier dispersion** (std of column sums of ``L``).
3. **Average propagation length (APL)** matrix of Dietzenbacher, Romero &
   Bosma (2005):

```math
H = L(L - I), \\qquad
v_{ij} = \\frac{H_{ij}}{L_{ij} - \\delta_{ij}}
\\quad (0 \\text{ when the denominator vanishes})
```

4. Weighted **in/out-degree** of the technical-coefficients matrix ``A``.
5. **Upstreamness / downstreamness** — Antràs et al. (2012) upstreamness
   ``U = G\\mathbf{1} = (I - B)^{-1}\\mathbf{1}`` (row sums of the Ghosh inverse
   ``G``) and downstreamness ``D = L'\\mathbf{1}`` (column sums of ``L``).

# Orientation
Column orientation: ``A = Z\\hat{x}^{-1}``, ``L = (I - A)^{-1}``.
APL is identical under the Ghosh dual (Dietzenbacher et al. 2005, §3).
"""
function io_network_stats(io::IOData{T}) where {T<:AbstractFloat}
    λ = Vector{T}(domar_weights(io))
    HHI = T(sum(abs2, λ))

    L = leontief_inverse(io)
    mult = Vector{T}(vec(sum(L, dims=1)))          # Open output multipliers
    mult_sd = length(mult) > 1 ? T(std(mult; corrected=true)) : zero(T)

    apl = _apl_matrix(L)

    A = technical_coefficients(io)
    in_deg = Vector{T}(vec(sum(A, dims=2)))        # intermediate sales intensity
    out_deg = Vector{T}(vec(sum(A, dims=1)))       # intermediate purchase intensity

    # Antràs et al. (2012) upstreamness: row sums of Ghosh inverse G = (I - B)⁻¹.
    G = ghosh_inverse(io)
    up = Vector{T}(vec(sum(G, dims=2)))
    down = Vector{T}(vec(sum(L, dims=1)))

    NetworkStatsResult{T}(λ, HHI, mult, mult_sd,
                          apl, in_deg, out_deg,
                          up, down, copy(io.sectors))
end

"""
    _apl_matrix(L) -> Matrix

Average propagation length matrix from a Leontief inverse
``V_{ij} = [L(L-I)]_{ij} / (L_{ij} - \\delta_{ij})``
(Dietzenbacher, Romero & Bosma 2005). Zero when the linkage is null.
"""
function _apl_matrix(L::AbstractMatrix{<:Real})
    T = float(eltype(L))
    n = size(L, 1)
    Lf = Matrix{T}(L)
    H = Lf * (Lf - I)                              # Σ_k k A^k = L(L − I)
    V = zeros(T, n, n)
    tol_d = T === Float64 ? T(1e-14) : T(10) * eps(T)
    @inbounds for j in 1:n, i in 1:n
        denom = Lf[i, j] - (i == j ? one(T) : zero(T))
        V[i, j] = abs(denom) > tol_d ? H[i, j] / denom : zero(T)
    end
    return V
end
