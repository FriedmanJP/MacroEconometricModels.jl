# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# bf_hessian.jl — generalized B&F second-order Hessian + incidence + shock curve
#
# Orientation: ROW (B&F). All objects evaluated at the base ProductionNetwork.
# Ψ columns via sparse solves of (I − Ω̃); never form dense Ψ for the full N.
# See Baqaee & Farhi (2019) §4 and docs/plans IO2-B2.

# ═══════════════════════════════════════════════════════════════════════════
# Result types
# ═══════════════════════════════════════════════════════════════════════════

"""
    BFElasticities{T<:AbstractFloat}

First-order distributional elasticities of a [`ProductionNetwork`](@ref) at the
base point (Baqaee–Farhi 2019 §4).

# Fields (all **row orientation**)
- `dlogw_dlogA` — `F×n` factor-price incidence ``∂ log w_f / ∂ log A_j``
- `dlogp_dlogA` — `n×n` real-sector (outer-node) price incidence
- `dlambda_dlogA` — `n×n` sales-share (Domar) reallocation; equals the Hessian of
  ``log Y`` in ``log A`` when that Hessian is available
- `factor_names` — length-`F` labels
- `sectors` — length-`n` real-sector labels
"""
struct BFElasticities{T<:AbstractFloat} <: AbstractIOResult
    dlogw_dlogA::Matrix{T}
    dlogp_dlogA::Matrix{T}
    dlambda_dlogA::Matrix{T}
    factor_names::Vector{String}
    sectors::Vector{String}
end

"""
    BFLocal{T<:AbstractFloat}

Generalized local (Hulten + second-order) approximation returned by
[`baqaee_farhi`](@ref) for a [`ProductionNetwork`](@ref) with heterogeneous
elasticities, multi-factor production, nested CES stages, or endogenous factor
prices.

# Fields
- `first_order` — length-`n` Domar weights on real-sector outer nodes (Hulten)
- `second_order` — `n×n` Hessian ``H_{jk} = ∂² log Y / (∂ log A_j ∂ log A_k)``;
  empty `0×0` when `hessian=:none`
- `lambda` — full base Domar vector length `1+M+F`
- `Lambda` — base factor income shares length `F`
- `elasticities` — [`BFElasticities`](@ref) or `nothing` when not requested
- `sectors` — real-sector labels
- `nests` — nesting scheme of the source network
"""
struct BFLocal{T<:AbstractFloat} <: AbstractIOResult
    first_order::Vector{T}
    second_order::Matrix{T}
    lambda::Vector{T}
    Lambda::Vector{T}
    elasticities::Union{BFElasticities{T},Nothing}
    sectors::Vector{String}
    nests::Symbol
end

"""
    BFShockCurve{T<:AbstractFloat}

One-sector productivity shock sweep comparing the exact nonlinear equilibrium
against Hulten's first-order line and the local second-order Taylor curve.

# Fields
- `shocks` — grid of ``Δ log A`` for the shocked sector
- `exact` — ``Δ log Y`` from [`bf_equilibrium`](@ref)
- `hulten` — first-order ``λ_i · Δ log A``
- `second_order` — Hulten + ``½ H_{ii} (Δ log A)²``
- `sector` — shocked sector label
- `sector_index` — 1-based real-sector index
"""
struct BFShockCurve{T<:AbstractFloat} <: AbstractIOResult
    shocks::Vector{T}
    exact::Vector{T}
    hulten::Vector{T}
    second_order::Vector{T}
    sector::String
    sector_index::Int
end

# ═══════════════════════════════════════════════════════════════════════════
# Matrix-free sparse covariance operator K and Hessian assembly (B&F 2019 §4)
# ═══════════════════════════════════════════════════════════════════════════

"""
Row weights ``c_i = (θ_i − 1) λ̃_i`` (``i = 1,…,M+1``) for the Baqaee–Farhi (2019)
covariance operator ``K = Σ_i c_i (diag(ω^{(i)}) − ω^{(i)} (ω^{(i)})')``.
"""
function _bf_K_weights(net::ProductionNetwork{T}) where {T<:AbstractFloat}
    n_rows = net.M + 1
    θ = net.theta
    λ = net.lambda
    c = Vector{T}(undef, n_rows)
    @inbounds for i in 1:n_rows
        c[i] = (θ[i] - one(T)) * λ[i]
    end
    return c
end

"""
Apply the rank-weighted covariance operator
``K(Ω, c) u = Σ_{i=1}^{length(c)} c_i (diag(ω^{(i)}) − ω^{(i)} (ω^{(i)})') u``
in `O(N + nnz(Ω))` time and `O(N)` workspace using two direct `SparseMatrixCSC`
(`rowvals`/`nonzeros`/`nzrange`) sweeps — zero dense `N × N` allocation.

Algebraically: ``(K u)_a = Σ_i c_i Ω_{ia} (u_a − (Ω u)_i)`` for any row-sum
structure (exact for both unit-sum cost shares `Ω̃` and revenue shares `Ω_rev`).
"""
function _bf_apply_K!(y::Vector{T}, s::Vector{T},
                      Ω::SparseMatrixCSC{T,Int},
                      c::AbstractVector{T},
                      u::AbstractVector{T}) where {T<:AbstractFloat}
    N = size(Ω, 1)
    n_rows = length(c)
    fill!(s, zero(T))
    fill!(y, zero(T))
    rows = rowvals(Ω)
    vals = nonzeros(Ω)
    # Pass 1: s[i] = (Ω * u)[i] for household + producer rows 1:n_rows
    @inbounds for j in 1:N
        uj = u[j]
        uj == zero(T) && continue
        for ptr in nzrange(Ω, j)
            i = rows[ptr]
            if i <= n_rows
                s[i] += vals[ptr] * uj
            end
        end
    end
    # Pass 2: y[a] = Σ_{i<=n_rows} c[i] * Ω[i, a] * (u[a] - s[i])
    @inbounds for a in 1:N
        ua = u[a]
        acc = zero(T)
        for ptr in nzrange(Ω, a)
            i = rows[ptr]
            if i <= n_rows
                ci = c[i]
                ci == zero(T) && continue
                acc += ci * vals[ptr] * (ua - s[i])
            end
        end
        y[a] = acc
    end
    return y
end

function _bf_apply_K(Ω::SparseMatrixCSC{T,Int},
                     c::AbstractVector{T},
                     u::AbstractVector{T}) where {T<:AbstractFloat}
    N = size(Ω, 1)
    y = Vector{T}(undef, N)
    s = Vector{T}(undef, length(c))
    return _bf_apply_K!(y, s, Ω, c, u)
end

function _bf_apply_K_mat(Ω::SparseMatrixCSC{T,Int},
                         c::AbstractVector{T},
                         U::AbstractMatrix{T}) where {T<:AbstractFloat}
    N, k = size(U)
    Y = Matrix{T}(undef, N, k)
    k == 0 && return Y
    y = Vector{T}(undef, N)
    s = Vector{T}(undef, length(c))
    @inbounds for col in 1:k
        _bf_apply_K!(y, s, Ω, c, @view(U[:, col]))
        Y[:, col] .= y
    end
    return Y
end

"""Solve selected columns of `Fct⁻¹` reusing an already-computed sparse factorization."""
function _bf_solve_cols(Fct, indices::AbstractVector{Int}, N::Int, ::Type{T}) where {T<:AbstractFloat}
    nidx = length(indices)
    Ψ = Matrix{T}(undef, N, nidx)
    nidx == 0 && return Ψ
    e = zeros(T, N)
    @inbounds for (k, j) in enumerate(indices)
        e[j] = one(T)
        Ψ[:, k] = Fct \ e
        e[j] = zero(T)
    end
    return Ψ
end

"""
Sparse-solve selected columns of ``Ψ̃ = (I − Ω̃)^{-1}``.
`indices` are 1-based global node indices; returns `N × length(indices)`.
"""
function _bf_psi_columns(net::ProductionNetwork{T}, indices::AbstractVector{Int}) where {T}
    N = 1 + net.M + net.F
    IΩ = sparse(one(T) * I, N, N) - net.Omega
    Fct = factorize(IΩ)
    return _bf_solve_cols(Fct, indices, N, T)
end

"""
Solve ``[diag(Λ̃) + Γ] dlogw = X dlogA`` for the `F×n` incidence matrix.

Single factor ⇒ `dlogw = 0` (E = 1 pins `w = 1/L` at fixed L). Multi-factor:
ridge-stabilized least squares with soft numéraire ``Λ̃' dlogw = 0``.
"""
function _bf_solve_dlogw(Γ::Matrix{T}, X::Matrix{T}, Λ::Vector{T}) where {T}
    F, n = size(X)
    F == size(Γ, 1) || throw(ArgumentError("Γ/X factor dimension mismatch"))
    length(Λ) == F || throw(ArgumentError("Λ length must equal F"))
    if F == 0
        return zeros(T, 0, n)
    end
    if F == 1
        return zeros(T, 1, n)
    end
    Sys = Matrix{T}(Diagonal(Λ) + Γ)
    # Solve directly when well-conditioned (avoids squaring κ(Sys) and avoids
    # numéraire-penalty bias at :observed where Λ' D ≠ 0). Fall back to ridge
    # least squares only when singular/near-singular (e.g. pure Leontief θ = 0).
    sv = svd(Sys)
    tol_s = T === Float64 ? T(1e-10) : T(1e-5)
    if !isempty(sv.S) && sv.S[end] > tol_s * max(sv.S[1], one(T))
        return Matrix{T}(Sys \ X)
    end
    ε = T(1e-12)
    A = Sys' * Sys + ε * I
    B = Sys' * X
    return Matrix{T}(robust_inv(Hermitian(A))) * B
end

"""
    _bf_local_system(net) -> NamedTuple

Core second-order objects at the base network (row orientation), evaluated via the
matrix-free sparse operator `K(Ω̃, c)` with zero dense `N × N` allocation:

- `H` — `n×n` Hessian of `log Y` in real-sector `log A` (outer nodes)
- `dlogw_dlogA` — `F×n`
- `dlogp_dlogA` — `n×n` outer-node prices
- `Ψ_P`, `Ψ_F` — selected columns of `Ψ̃`
- `base`, `Γ`, `X` — Cov-blocks
- `asym` — max|H − H'| before symmetrization
"""
function _bf_local_system(net::ProductionNetwork{T}) where {T<:AbstractFloat}
    n, M, F = net.n, net.M, net.F
    N = 1 + M + F
    outer = net.outer_nodes
    fac_idx = collect(M + 2:N)
    Λ = net.lambda[fac_idx]

    c = _bf_K_weights(net)
    IΩ = sparse(one(T) * I, N, N) - net.Omega
    Fct = factorize(IΩ)
    Ψ_P = _bf_solve_cols(Fct, outer, N, T)     # N × n
    Ψ_F = F > 0 ? _bf_solve_cols(Fct, fac_idx, N, T) : zeros(T, N, 0)

    KP = _bf_apply_K_mat(net.Omega, c, Ψ_P)    # N × n via O(n · nnz(Ω)) sparse sweeps
    base = transpose(Ψ_P) * KP                 # n × n
    if F > 0
        KF = _bf_apply_K_mat(net.Omega, c, Ψ_F)
        Γ = transpose(Ψ_F) * KF                # F × F
        X = transpose(Ψ_F) * KP                # F × n
    else
        Γ = zeros(T, 0, 0)
        X = zeros(T, 0, n)
    end

    dlogw = _bf_solve_dlogw(Γ, X, Vector{T}(Λ))
    H_raw = base - transpose(X) * dlogw

    asym = maximum(abs.(H_raw .- transpose(H_raw)); init=zero(T))
    if asym > T(1e-8)
        @warn "bf Hessian asymmetry exceeds 1e-8; possible transcription bug" asymmetry = Float64(asym)
    end
    H = T(0.5) .* (H_raw .+ transpose(H_raw))

    # Price incidence: dlog p = −Ψ dlogA + Ψ_F dlog w  (rows = outer nodes)
    # Ψ_P[outer, :] is the producer-on-producer block of Ψ at outer indices.
    Ψ_PP = Ψ_P[outer, :]                       # n × n
    if F > 0
        Ψ_PF = Ψ_F[outer, :]                   # n × F
        dlogp = -Ψ_PP + Ψ_PF * dlogw
    else
        dlogp = -Ψ_PP
    end

    return (H=H, dlogw_dlogA=dlogw, dlogp_dlogA=dlogp,
            dlambda_dlogA=H, Ψ_P=Ψ_P, Ψ_F=Ψ_F,
            base=base, Γ=Γ, X=X, Lambda=Vector{T}(Λ), asym=asym)
end

# ═══════════════════════════════════════════════════════════════════════════
# Public API
# ═══════════════════════════════════════════════════════════════════════════

"""
    baqaee_farhi(net::ProductionNetwork; hessian=:auto, elasticities=true) -> BFLocal

Generalized Baqaee–Farhi (2019) local approximation on a standard-form
[`ProductionNetwork`](@ref) (row orientation).

First order is Hulten's theorem on real-sector outer nodes. Second order is the
full multi-factor Hessian with heterogeneous elasticities and endogenous factor
prices (B&F §4). Multi-factor systems correct via
``[diag(Λ̃)+Γ] dlog w = X dlog A``. The formula is the efficient-economy
(2019) expansion: if `net.mu` is not identically 1 a warning is emitted.

# Keyword Arguments
- `hessian::Symbol=:auto` — `:full` form the `n×n` matrix; `:none` skip it; `:auto` (default)
  uses `:full` when `n ≤ 500` and `:none` otherwise.
- `elasticities::Bool=true` — if `true` (default), attach a [`BFElasticities`](@ref) block
  (`dlog w/dlogA`, `dlog p/dlogA`, `dλ/dlogA`).

For large shocks use [`bf_equilibrium`](@ref). For large `n` without forming `H`
use [`bf_quadratic`](@ref).
"""
function baqaee_farhi(net::ProductionNetwork{T};
                      hessian::Symbol=:auto,
                      elasticities::Bool=true) where {T<:AbstractFloat}
    hessian in (:full, :none, :auto) || throw(ArgumentError(
        "hessian must be :full, :none, or :auto; got $hessian"))

    n = net.n
    do_H = if hessian === :auto
        n <= 500
    else
        hessian === :full
    end
    if hessian === :full && n > 500
        @warn "baqaee_farhi: forming full Hessian for n=$n > 500; consider hessian=:none and bf_quadratic"
    end
    if any(m -> m > one(T) + T(1e-14), net.mu)
        @warn "baqaee_farhi: network has μ ≠ 1; the local Hessian is the efficient-economy (2019) formula on cost shares. Use bf_equilibrium / bf_wedge_decomp for wedges."
    end

    λ_out = T[net.lambda[g] for g in net.outer_nodes]
    Λ = net.lambda[net.M + 2:net.M + 1 + net.F]
    sectors = String.(net.io.sectors)
    factor_names = String.(net.node_names[net.M + 2:net.M + 1 + net.F])

    if !do_H && !elasticities
        return BFLocal{T}(λ_out, zeros(T, 0, 0), copy(net.lambda), Vector{T}(Λ),
                          nothing, sectors, net.nests)
    end

    sys = _bf_local_system(net)
    H = do_H ? sys.H : zeros(T, 0, 0)

    elast = if elasticities
        BFElasticities{T}(sys.dlogw_dlogA, sys.dlogp_dlogA, sys.dlambda_dlogA,
                          factor_names, sectors)
    else
        nothing
    end

    BFLocal{T}(λ_out, H, copy(net.lambda), Vector{T}(Λ), elast, sectors, net.nests)
end

"""
    bf_quadratic(net::ProductionNetwork, v::AbstractVector) -> Real

Quadratic form ``v' H v`` of the B&F Hessian without forming any dense `N × N` or
`n × n` matrix (`O(N · F + nnz(Ω))` memory and sparse CSC sweeps). Uses the
Cov-block identity

```
v' H v = (Ψ_P v)' K (Ψ_P v) − (X v)' (dlog w)
```

with ``[diag(Λ̃)+Γ] dlog w = X v``. Orientation: row (B&F). `v` is length `n`
(real-sector productivity directions).
"""
function bf_quadratic(net::ProductionNetwork{T}, v::AbstractVector) where {T<:AbstractFloat}
    n = net.n
    vv = _bf_as_vector(T, v, n, "v")
    M, F = net.M, net.F
    N = 1 + M + F
    outer = net.outer_nodes
    fac_idx = collect(M + 2:N)
    Λ = Vector{T}(net.lambda[fac_idx])

    c = _bf_K_weights(net)
    # Ψ_P v via one sparse solve: (I−Ω) z = e_outer · v
    IΩ = sparse(one(T) * I, N, N) - net.Omega
    Fct = factorize(IΩ)
    rhs = zeros(T, N)
    @inbounds for (k, g) in enumerate(outer)
        rhs[g] += vv[k]
    end
    z = Vector{T}(Fct \ rhs)                    # z = Ψ_P v
    Kz = _bf_apply_K(net.Omega, c, z)           # O(nnz(Ω)) sparse CSC sweep
    base_q = dot(z, Kz)

    if F == 0 || F == 1
        return base_q
    end
    Ψ_F = _bf_solve_cols(Fct, fac_idx, N, T)
    # X v = Ψ_F' K Ψ_P v = Ψ_F' K z
    Xv = transpose(Ψ_F) * Kz
    # Γ = Ψ_F' K Ψ_F
    KF = _bf_apply_K_mat(net.Omega, c, Ψ_F)
    Γ = transpose(Ψ_F) * KF
    dw = vec(_bf_solve_dlogw(Γ, reshape(Xv, F, 1), Λ))
    return base_q - dot(Xv, dw)
end

"""
    bf_elasticities(net::ProductionNetwork) -> BFElasticities

Factor-price, goods-price, and Domar-share incidence matrices at the base
point of `net` (row orientation). Equivalent to
`baqaee_farhi(net; hessian=:none, elasticities=true).elasticities` but always
computes the local system.
"""
function bf_elasticities(net::ProductionNetwork{T}) where {T<:AbstractFloat}
    sys = _bf_local_system(net)
    factor_names = String.(net.node_names[net.M + 2:net.M + 1 + net.F])
    sectors = String.(net.io.sectors)
    BFElasticities{T}(sys.dlogw_dlogA, sys.dlogp_dlogA, sys.dlambda_dlogA,
                      factor_names, sectors)
end

"""
    bf_shock_curve(net, sector; range=(-0.5, 0.5), n_points=41, kwargs...) -> BFShockCurve

Sweep a single real-sector productivity shock over a grid and compare

1. exact ``Δ log Y`` from [`bf_equilibrium`](@ref),
2. Hulten first-order ``λ_i · Δ log A``,
3. second-order Taylor ``λ_i · Δ log A + ½ H_{ii} (Δ log A)²``.

`sector` is a 1-based index or a sector name matching `net.io.sectors`.

# Keyword Arguments
- `range::Tuple{<:Real,<:Real}=(-0.5, 0.5)`: `(lo, hi)` interval endpoints for the
  productivity shock ``\\Delta \\log A``.
- `n_points::Int=41`: number of evenly spaced shock grid points (`>= 2`).
- `kwargs...`: additional solver options forwarded to [`bf_equilibrium`](@ref) (e.g. `tol`, `method`).
"""
function bf_shock_curve(net::ProductionNetwork{T}, sector;
                        range::Tuple{<:Real,<:Real}=(-0.5, 0.5),
                        n_points::Int=41,
                        kwargs...) where {T<:AbstractFloat}
    n_points >= 2 || throw(ArgumentError("n_points must be ≥ 2"))
    lo, hi = T(range[1]), T(range[2])
    lo < hi || throw(ArgumentError("range must be increasing"))
    if any(m -> m > one(T) + T(1e-14), net.mu)
        @warn "bf_shock_curve: network has μ ≠ 1; Hulten and second_order curves use the efficient-economy (2019) cost-share expansion and are not tangent to exact at s = 0."
    end

    idx = _bf_sector_index(net, sector)
    label = String(net.io.sectors[idx])
    λ_i = net.lambda[net.outer_nodes[idx]]

    # Diagonal Hessian entry H_ii = e_i' H e_i via matrix-free sparse bf_quadratic
    e_i = zeros(T, net.n)
    e_i[idx] = one(T)
    H_ii = bf_quadratic(net, e_i)

    shocks = collect(Base.range(lo, hi; length=n_points))
    exact = Vector{T}(undef, n_points)
    hult = Vector{T}(undef, n_points)
    so = Vector{T}(undef, n_points)
    dA = zeros(T, net.n)
    for (t, s) in enumerate(shocks)
        dA[idx] = s
        eq = bf_equilibrium(net; dlogA=dA, kwargs...)
        exact[t] = eq.dlogY
        hult[t] = λ_i * s
        so[t] = λ_i * s + T(0.5) * H_ii * s * s
        dA[idx] = zero(T)
    end
    BFShockCurve{T}(shocks, exact, hult, so, label, idx)
end

function _bf_sector_index(net::ProductionNetwork, sector::Integer)
    i = Int(sector)
    1 <= i <= net.n || throw(ArgumentError(
        "sector index $i out of range 1:$(net.n)"))
    return i
end

function _bf_sector_index(net::ProductionNetwork, sector::AbstractString)
    secs = net.io.sectors
    for (i, s) in enumerate(secs)
        String(s) == String(sector) && return i
    end
    throw(ArgumentError("sector $(repr(sector)) not found in network sectors"))
end

function _bf_sector_index(net::ProductionNetwork, sector::Symbol)
    _bf_sector_index(net, String(sector))
end
