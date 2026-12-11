# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# MacroEconometricModels.jl — Smolyak grid + Chebyshev-collocation interpolant for VFI
#
# Private building blocks for Smolyak value-function iteration (issues #817, #819,
# parent #620 §2; optimized zero-alloc evaluation in #1059).
#
# Design:
# - Reuse `src/structural/dsge/projection.jl` (`_smolyak_admissible_levels`,
#   `_smolyak_grid_from_levels`, `_chebyshev_basis_multi`, `_chebyshev_basis_point!`,
#   `_scale_to_unit`) with the SAME helper calls as PFI's Smolyak path so node sets
#   are identical for the same bounds/μ.
# - The basis factorization is built ONCE per solve (`VFISmolyakCache`) and reused
#   every iteration; the value interpolant is rebuilt immutably per outer VFI
#   iteration BEFORE the threaded node loop (never mutated inside it).
# - Out-of-box evaluation clamps + applies the same linear penalty as
#   `_vfi_multilinear_scalar` — never silent extrapolation, never `NaN`/throw.
#
# References:
#   Judd-Maliar-Maliar-Valero (2014), Smolyak Method for Nonlinear Dynamic Models
#   Krueger-Kubler (2004), Computing Equilibrium in OLG Models with Production

"""
    VFISmolyakCache{T}

Read-only Smolyak collocation cache for VFI, built ONCE per solve by
`_vfi_build_smolyak_grid` and read-only thereafter.

# Fields
- `nodes` — `N × nx` physical collocation nodes
- `multi_indices` — `N × nx` unisolvent Chebyshev multi-index set
- `F` — LU factorization of the `N × N` collocation basis matrix, reused for every
  per-iteration `coeffs = F \\ Vvals` refit
- `levels` — `n_blocks × nx` admissible level set (fills
  `ProjectionSolution.smolyak_levels`)
- `state_bounds` — `nx × 2` physical state box
- `max_deg` — maximum 1-D Chebyshev degree in `multi_indices`
"""
struct VFISmolyakCache{T<:AbstractFloat}
    nodes::Matrix{T}
    multi_indices::Matrix{Int}
    F::LU{T,Matrix{T}}
    levels::Matrix{Int}
    state_bounds::Matrix{T}
    max_deg::Int
    function VFISmolyakCache{T}(nodes::Matrix{T}, multi_indices::Matrix{Int},
                                F::LU{T,Matrix{T}}, levels::Matrix{Int},
                                state_bounds::Matrix{T}) where {T<:AbstractFloat}
        max_deg = isempty(multi_indices) ? 0 : maximum(multi_indices)
        new{T}(nodes, multi_indices, F, levels, state_bounds, max_deg)
    end
end

"""
    _vfi_build_smolyak_grid(state_bounds, nx, smolyak_mu) -> VFISmolyakCache

Build the Smolyak collocation cache for VFI over `state_bounds` (`nx × 2`).
`smolyak_mu` is a scalar (isotropic `|l|₁ ≤ μ`) or an `nx`-vector (anisotropic
`Σ l_k/μ_k ≤ 1`); both go through `_smolyak_level_vector` /
`_smolyak_admissible_levels` / `_smolyak_grid_from_levels`, i.e. the identical
construction PFI uses, so node sets match PFI's for the same bounds/μ.
"""
function _vfi_build_smolyak_grid(state_bounds::AbstractMatrix{T}, nx::Integer,
                                 smolyak_mu) where {T<:AbstractFloat}
    nx >= 1 || throw(ArgumentError("_vfi_build_smolyak_grid: nx must be ≥ 1, got $nx"))
    size(state_bounds, 1) == nx || throw(ArgumentError(
        "_vfi_build_smolyak_grid: state_bounds has $(size(state_bounds, 1)) rows, nx = $nx"))
    mu_vec = _smolyak_level_vector(Int(nx), smolyak_mu)
    level_list = _smolyak_admissible_levels(mu_vec)
    nodes_unit, multi_indices = _smolyak_grid_from_levels(level_list)
    nodes_phys = Matrix{T}(_scale_from_unit(Matrix{Float64}(nodes_unit),
                                            Matrix{Float64}(state_bounds)))
    basis_matrix = Matrix{T}(_chebyshev_basis_multi(nodes_unit, multi_indices))
    size(basis_matrix, 1) == size(basis_matrix, 2) || throw(ArgumentError(
        "_vfi_build_smolyak_grid: collocation system is not square " *
        "($(size(basis_matrix, 1)) nodes × $(size(basis_matrix, 2)) basis)"))
    F = lu(basis_matrix)
    levels = zeros(Int, length(level_list), Int(nx))
    for (i, l) in enumerate(level_list)
        levels[i, :] = l
    end
    return VFISmolyakCache{T}(nodes_phys, multi_indices, F, levels,
                              Matrix{T}(state_bounds))
end

"""
    VSmolyakInterpolant{T}

Immutable Chebyshev-collocation interpolant of the value function on a Smolyak
grid. Rebuilt once per outer VFI iteration via `build_V_interpolant` BEFORE the
threaded node loop; calling it is pure (no mutation of struct fields), so sharing
one interpolant across threads is safe.

Out-of-box evaluation clamps to the state box and subtracts the same linear
penalty `_vfi_multilinear_scalar` applies (`50 × distance/span` per dimension):
no `NaN`, no throw. Uses single-point recurrence evaluation without allocating
per-dimension matrices or `1 × n_basis` temporaries (#1059).
"""
struct VSmolyakInterpolant{T<:AbstractFloat}
    state_bounds::Matrix{T}
    multi_indices::Matrix{Int}
    coeffs::Vector{T}
    max_deg::Int
    inv_half_span::Vector{T}
    midpoint::Vector{T}
    function VSmolyakInterpolant{T}(state_bounds::Matrix{T},
                                    multi_indices::Matrix{Int},
                                    coeffs::Vector{T}) where {T<:AbstractFloat}
        nx = size(state_bounds, 1)
        max_deg = isempty(multi_indices) ? 0 : maximum(multi_indices)
        inv_half = Vector{T}(undef, nx)
        mid = Vector{T}(undef, nx)
        @inbounds for d in 1:nx
            lo = state_bounds[d, 1]
            hi = state_bounds[d, 2]
            span = hi - lo
            inv_half[d] = span > zero(T) ? T(2) / span : zero(T)
            mid[d] = T(0.5) * (lo + hi)
        end
        new{T}(state_bounds, multi_indices, coeffs, max_deg, inv_half, mid)
    end
end

"""
    build_V_interpolant(cache::VFISmolyakCache{T}, Vvals::AbstractVector) -> VSmolyakInterpolant{T}

Collocation refit `coeffs = cache.F \\ Vvals` reusing the cached factorization.
`Vvals` holds the value function over the cache nodes in order.
"""
function build_V_interpolant(cache::VFISmolyakCache{T},
                             Vvals::AbstractVector) where {T<:AbstractFloat}
    n = size(cache.nodes, 1)
    length(Vvals) == n || throw(ArgumentError(
        "build_V_interpolant: got $(length(Vvals)) values for $n Smolyak nodes"))
    coeffs = Vector{T}(cache.F \ Vector{T}(Vvals))
    return VSmolyakInterpolant{T}(cache.state_bounds, cache.multi_indices, coeffs)
end

"""
    (itp::VSmolyakInterpolant{T})(s::AbstractVector, t_buf::AbstractMatrix{T}) -> T

Zero-allocation evaluation of `VSmolyakInterpolant` at state `s`, reusing caller-owned
per-task scratch matrix `t_buf` of size `(itp.max_deg + 1) × nx` (#1059).
"""
function (itp::VSmolyakInterpolant{T})(s::AbstractVector,
                                       t_buf::AbstractMatrix{T}) where {T<:AbstractFloat}
    sb = itp.state_bounds
    nx = size(sb, 1)
    length(s) == nx || throw(ArgumentError(
        "VSmolyakInterpolant: got $(length(s)) states for an $nx-state grid"))
    max_deg = itp.max_deg
    pen = zero(T)
    @inbounds for d in 1:nx
        lo = sb[d, 1]
        hi = sb[d, 2]
        xd = T(s[d])
        if xd < lo
            span = hi - lo
            pen += T(50) * (lo - xd) / max(span, eps(T))
            zd = T(-1)
        elseif xd > hi
            span = hi - lo
            pen += T(50) * (xd - hi) / max(span, eps(T))
            zd = one(T)
        else
            zd = clamp((xd - itp.midpoint[d]) * itp.inv_half_span[d], T(-1), one(T))
        end
        t_buf[1, d] = one(T)
        if max_deg >= 1
            t_buf[2, d] = zd
        end
        two_z = T(2) * zd
        for k in 2:max_deg
            t_buf[k + 1, d] = two_z * t_buf[k, d] - t_buf[k - 1, d]
        end
    end

    mi = itp.multi_indices
    coeffs = itp.coeffs
    n_basis = length(coeffs)
    val = zero(T)
    @inbounds for k in 1:n_basis
        acc = coeffs[k]
        for d in 1:nx
            acc *= t_buf[mi[k, d] + 1, d]
        end
        val += acc
    end
    return val - pen
end

function (itp::VSmolyakInterpolant{T})(s::AbstractVector) where {T<:AbstractFloat}
    nx = size(itp.state_bounds, 1)
    t_buf = Matrix{T}(undef, itp.max_deg + 1, nx)
    return itp(s, t_buf)
end

"""
    _smolyak_basis_and_penalty!(b_out, t_buf, cache, s) -> pen::T

Evaluate the Smolyak Chebyshev basis row `b_out` and out-of-box linear penalty `pen`
at physical state `s` into caller-owned scratch buffers (used to precompute fixed-policy
Howard evaluation operators once per outer VFI sweep; #1059).
"""
function _smolyak_basis_and_penalty!(b_out::AbstractVector{T},
                                     t_buf::AbstractMatrix{T},
                                     cache::VFISmolyakCache{T},
                                     s::AbstractVector) where {T<:AbstractFloat}
    sb = cache.state_bounds
    nx = size(sb, 1)
    max_deg = cache.max_deg
    pen = zero(T)
    @inbounds for d in 1:nx
        lo = sb[d, 1]
        hi = sb[d, 2]
        xd = T(s[d])
        if xd < lo
            span = hi - lo
            pen += T(50) * (lo - xd) / max(span, eps(T))
            zd = T(-1)
        elseif xd > hi
            span = hi - lo
            pen += T(50) * (xd - hi) / max(span, eps(T))
            zd = one(T)
        else
            span = hi - lo
            zd = span > zero(T) ? clamp(T(2) * (xd - lo) / span - one(T), T(-1), one(T)) : zero(T)
        end
        t_buf[1, d] = one(T)
        if max_deg >= 1
            t_buf[2, d] = zd
        end
        two_z = T(2) * zd
        for k in 2:max_deg
            t_buf[k + 1, d] = two_z * t_buf[k, d] - t_buf[k - 1, d]
        end
    end
    mi = cache.multi_indices
    n_basis = size(mi, 1)
    @inbounds for k in 1:n_basis
        acc = one(T)
        for d in 1:nx
            acc *= t_buf[mi[k, d] + 1, d]
        end
        b_out[k] = acc
    end
    return pen
end
