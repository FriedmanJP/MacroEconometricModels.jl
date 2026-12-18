# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# bf_misalloc.jl — Baqaee–Farhi (2020) Proposition 5 Harberger triangle / H_μ
#
# Orientation: ROW (B&F). At the efficient point, H_μ is the Hessian of log Y
# in log μ (same sign as BFLocal.second_order). Distance L = log(Y*/Y) ≈
# −½ Δlogμ' H_μ Δlogμ only at :efficient. :observed H_μ is local curvature.
# K_μ = Σ_j λ_j θ_j (diag(ω^j) − ω^j ω^j'); H_μ = −Ψ_P' K_μ Ψ_P − Ψ_P' K_μ Ψ_F D.

"""
    BFMisallocation{T<:AbstractFloat}

Baqaee–Farhi (2020) Proposition 5 Harberger-style misallocation distance and
the Hessian of log real output in log markups (`H_μ`).

# Fields
- `distance` — exact `L = log(Y*/Y)` from `bf_equilibrium` (independent of `point`)
- `first_order` — 0 at `:efficient`; at `:observed`, eq. 14 linear term
  `g'Δlogμ` (gradient of `log Y` in `log μ` at the observed point)
- `second_order` — `−½ Δlogμ' H Δlogμ` (Harberger of `L` only at `:efficient`)
- `H_mu` — `n×n` Hessian of log Y in log μ at `point`; `0×0` if `hessian=:none`
- `delta_logmu` — log μ of real-sector outers (0 if μ≡1)
- `point` — `:efficient` | `:observed`
- `lambda` — evaluation-point Domar on outers (length `n`)
- `mu` — sectoral markups (length `n`)
- `sectors` — real-sector labels

# Orientation
Row (B&F).
"""
struct BFMisallocation{T<:AbstractFloat} <: AbstractIOResult
    distance::T                 # exact L = log(Y*/Y) from bf_equilibrium
    first_order::T              # 0 at :efficient; eq. 14 g'Δlogμ at :observed
    second_order::T             # −½ Δlogμ' H Δlogμ (Harberger of L only at :efficient)
    H_mu::Matrix{T}             # n×n Hessian of log Y in log μ at `point`; 0×0 if hessian=:none
    delta_logmu::Vector{T}      # log μ of real-sector outers (0 if μ≡1)
    point::Symbol               # :efficient | :observed
    lambda::Vector{T}           # evaluation-point Domar on outers (length n)
    mu::Vector{T}               # sectoral markups (length n)
    sectors::Vector{String}
end

# ═══════════════════════════════════════════════════════════════════════════
# Matrix-free K_μ / Prop 3 / eq. 14 / Prop 5 (O(nnz(Ω)), zero N×N allocation)
# ═══════════════════════════════════════════════════════════════════════════

"""Row weights ``c_j = λ_j θ_j`` (``j = 1,…,M+1``) for ``K_μ``."""
function _bf_K_mu_weights(θ::AbstractVector{T}, λ_nodes::AbstractVector{T},
                          M::Int) where {T<:AbstractFloat}
    n_rows = M + 1
    c = Vector{T}(undef, n_rows)
    @inbounds for j in 1:n_rows
        c[j] = λ_nodes[j] * θ[j]
    end
    return c
end

"""
Evaluation-point Domar vector and IO matrix for ``K_μ``.

`:efficient` uses cost ``λ̃, Ω̃``. `:observed` uses revenue ``λ`` and
``Ω = diag(1/μ) Ω̃`` on producer rows.
"""
function _bf_eval_lambda_omega(net::ProductionNetwork{T},
                               point::Symbol) where {T<:AbstractFloat}
    if point === :efficient
        return net.lambda, net.Omega
    else
        return net.lambda_rev, _bf_revenue_omega(net.Omega, net.mu, net.M, net.F)
    end
end

"""Selected columns of ``(I−Ω)^{-1}`` (any evaluation-point IO matrix)."""
function _bf_leontief_columns(Ω::SparseMatrixCSC{T,Int},
                              indices::AbstractVector{Int}) where {T}
    N = size(Ω, 1)
    IΩ = sparse(one(T) * I, N, N) - Ω
    Fct = factorize(IΩ)
    return _bf_solve_cols(Fct, indices, N, T)
end

"""
Row weights ``c_j = (λ_j^{rev}/μ_j)(θ_j − 1)`` (``j = 1,…,M+1``) for the Prop 3
observed covariance operator on cost ``Ω̃`` (household row has ``μ = 1``).
"""
function _bf_K_prop3_observed_weights(net::ProductionNetwork{T}) where {T<:AbstractFloat}
    n_rows = net.M + 1
    θ = net.theta
    λr = net.lambda_rev
    μ = net.mu
    c = Vector{T}(undef, n_rows)
    @inbounds for j in 1:n_rows
        μj = j == 1 ? one(T) : μ[j - 1]
        c[j] = (λr[j] / μj) * (θ[j] - one(T))
    end
    return c
end

"""
Row weights ``c_j = (λ_j^{rev}/μ_j) θ_j`` (``j = 1,…,M+1``) for the eq. 14
first-order gradient covariance operator ``K_{14}`` on cost ``Ω̃``.
"""
function _bf_K14_weights(net::ProductionNetwork{T}) where {T<:AbstractFloat}
    n_rows = net.M + 1
    θ = net.theta
    λr = net.lambda_rev
    μ = net.mu
    c = Vector{T}(undef, n_rows)
    @inbounds for j in 1:n_rows
        μj = j == 1 ? one(T) : μ[j - 1]
        c[j] = (λr[j] / μj) * θ[j]
    end
    return c
end

"""
    _bf_dlogLambda_dlogmu(net, point=:efficient) -> Matrix{T}

Proposition 3 factor-share Jacobian ``D = ∂logΛ / ∂logμ`` (``F×n``) at
`point`, computed via sparse matrix-free `K` sweeps and `F` transpose solves
`(I − Ω̃)' \\ (K Ψ_F)` — zero dense `N × N` or `N × n` allocation.

At `:efficient`, ``μ=1``, ``λ=λ̃``, ``Λ=Λ̃``, ``Ψ=Ψ̃`` and the Cov-block matches
`_bf_local_system` (2019 ``K`` with weights ``(θ_j-1)λ̃_j``), plus the extra
``-λ_k Ψ̃_{kf}/Λ_f`` impulse:

```
[diag(Λ̃) + Γ] D = −X − [λ_k Ψ̃_{kf}]_{f,k}
```

`:observed` uses revenue ``λ, Λ``, revenue ``Ψ`` for both the Cov second argument
and the direct markup impulse ``-λ_k Ψ_{kf}`` (B&F 2020 Prop. 3 eq. 12), and weights
``(λ_j^{rev}/μ_j)(θ_j-1)`` on cost ``Ω̃`` with cost ``Ψ̃`` as the Cov first argument.
Single-factor at `:efficient`: ``Λ≡1`` so ``D = 0``. At `:observed` the ``F=1`` row is
``D = (−X − impulse)/Λ``.
"""
function _bf_dlogLambda_dlogmu(net::ProductionNetwork{T},
                               point::Symbol=:efficient) where {T<:AbstractFloat}
    point in (:efficient, :observed) || throw(ArgumentError(
        "point must be :efficient or :observed; got $point"))

    n, M, F = net.n, net.M, net.F
    N = 1 + M + F
    if F == 0
        return zeros(T, 0, n)
    end
    if F == 1 && point === :efficient
        return zeros(T, 1, n)
    end

    outer = net.outer_nodes
    fac_idx = collect(M + 2:N)
    IΩ_cost = sparse(one(T) * I, N, N) - net.Omega
    Fct_cost = factorize(IΩ_cost)
    Fct_cost_T = factorize(copy(transpose(IΩ_cost)))

    if point === :efficient
        Λ = Vector{T}(net.lambda[fac_idx])
        λ_out = T[net.lambda[g] for g in outer]
        c_p3 = _bf_K_weights(net)
        Ψ̃_F = _bf_solve_cols(Fct_cost, fac_idx, N, T)
        Ψ_F = Ψ̃_F
    else
        Λ = Vector{T}(net.lambda_rev[fac_idx])
        λ_out = T[net.lambda_rev[g] for g in outer]
        c_p3 = _bf_K_prop3_observed_weights(net)
        Ψ̃_F = F > 1 ? _bf_solve_cols(Fct_cost, fac_idx, N, T) : zeros(T, N, 0)
        Ω_rev = _bf_revenue_omega(net.Omega, net.mu, M, F)
        Ψ_F = _bf_leontief_columns(Ω_rev, fac_idx)
    end

    # X = Ψ_F' (K Ψ̃_P) = ((I − Ω̃)⁻ᵀ (K Ψ_F))[outer, :]'  (only F transpose solves!)
    W_F = _bf_apply_K_mat(net.Omega, c_p3, Ψ_F)
    X = Matrix{T}(undef, F, n)
    @inbounds for f in 1:F
        u_f = Fct_cost_T \ Vector{T}(@view(W_F[:, f]))
        for (k, g) in enumerate(outer)
            X[f, k] = u_f[g]
        end
    end

    # Direct markup impulse (B&F 2020 Prop. 3 eq. 12): Impulse[f,k] = λ_k Ψ_{k f}
    impulse = transpose(Ψ_F[outer, :]) * Diagonal(λ_out)
    rhs = -X .- impulse
    # F=1 :observed: no relative factor prices; divide by revenue Λ
    if F == 1
        return rhs ./ Λ[1]
    end
    K_Ψ̃F = point === :efficient ? W_F : _bf_apply_K_mat(net.Omega, c_p3, Ψ̃_F)
    Γ = transpose(Ψ_F) * K_Ψ̃F
    return _bf_solve_dlogw(Γ, rhs, Λ)
end

"""
Directional Proposition 3 factor-share response ``d_Λ = D v`` (length `F`) in
`O(F · nnz(Ω) + F · sparse-solve)` time and `O(N · F)` memory — zero dense `N × N`
or `N × n` allocation. Accepts optional pre-factorized/pre-solved objects to avoid
redundant factorizations inside `bf_wedge_quadratic` and `_bf_first_order`.
"""
function _bf_dlogLambda_dlogmu_vec(net::ProductionNetwork{T},
                                   v::AbstractVector{T},
                                   point::Symbol;
                                   Fct_cost=nothing,
                                   Fct_rev=nothing,
                                   Ψ̃_F::Union{Nothing,Matrix{T}}=nothing,
                                   Ψ_F::Union{Nothing,Matrix{T}}=nothing,
                                   z_cost::Union{Nothing,Vector{T}}=nothing) where {T<:AbstractFloat}
    point in (:efficient, :observed) || throw(ArgumentError(
        "point must be :efficient or :observed; got $point"))

    n, M, F = net.n, net.M, net.F
    N = 1 + M + F
    if F == 0
        return zeros(T, 0)
    end
    if F == 1 && point === :efficient
        return zeros(T, 1)
    end

    outer = net.outer_nodes
    fac_idx = collect(M + 2:N)
    Fct_c = Fct_cost === nothing ? factorize(sparse(one(T) * I, N, N) - net.Omega) : Fct_cost

    # z_cost = Ψ̃_P * v via one sparse solve
    zc = if z_cost !== nothing
        z_cost
    else
        rhs_v = zeros(T, N)
        @inbounds for (k, g) in enumerate(outer)
            rhs_v[g] += v[k]
        end
        Vector{T}(Fct_c \ rhs_v)
    end

    if point === :efficient
        Λ = Vector{T}(net.lambda[fac_idx])
        λ_out = T[net.lambda[g] for g in outer]
        c_p3 = _bf_K_weights(net)
        ΨF_c = Ψ̃_F === nothing ? _bf_solve_cols(Fct_c, fac_idx, N, T) : Ψ̃_F
        ΨF_e = ΨF_c
    else
        Λ = Vector{T}(net.lambda_rev[fac_idx])
        λ_out = T[net.lambda_rev[g] for g in outer]
        c_p3 = _bf_K_prop3_observed_weights(net)
        ΨF_c = if F > 1
            Ψ̃_F === nothing ? _bf_solve_cols(Fct_c, fac_idx, N, T) : Ψ̃_F
        else
            zeros(T, N, 0)
        end
        ΨF_e = if Ψ_F !== nothing
            Ψ_F
        elseif Fct_rev !== nothing
            _bf_solve_cols(Fct_rev, fac_idx, N, T)
        else
            Ω_rev = _bf_revenue_omega(net.Omega, net.mu, M, F)
            _bf_leontief_columns(Ω_rev, fac_idx)
        end
    end

    Kz = _bf_apply_K(net.Omega, c_p3, zc)
    Xv = transpose(ΨF_e) * Kz
    imp_v = transpose(@view(ΨF_e[outer, :])) * (λ_out .* v)
    rhs_F = -Xv .- imp_v
    if F == 1
        return rhs_F ./ Λ[1]
    end
    K_Ψ̃F = _bf_apply_K_mat(net.Omega, c_p3, ΨF_c)
    Γ = transpose(ΨF_e) * K_Ψ̃F
    return vec(_bf_solve_dlogw(Γ, reshape(rhs_F, F, 1), Λ))
end

"""
``H_μ`` (Hessian of ``log Y`` in outer-node ``log μ``) at `point`.
Leading term ``H_μ = −Ψ_P' K_μ Ψ_P`` with evaluation-point ``Ψ``;
multi-factor second line of Proposition 5 / eq. (17) adds
``−Ψ_P' K_μ Ψ_F D`` (then symmetrize). Single-factor skips the ``D``
block. Uses matrix-free sparse `K_μ` sweeps (zero dense `N × N` allocation).

At `:efficient`, ``K_μ`` uses cost ``λ̃, Ω̃`` and ``L ≈ −½ v' H_μ v``.
At `:observed`, ``K_μ`` and ``Ψ`` use revenue ``λ`` and
``Ω=diag(1/μ)Ω̃``; this is local curvature, not the distance-to-frontier
identity.
"""
function _bf_H_mu(net::ProductionNetwork{T},
                  point::Symbol=:efficient) where {T<:AbstractFloat}
    N = 1 + net.M + net.F
    λ_nodes, Ω_eval = _bf_eval_lambda_omega(net, point)
    c_mu = _bf_K_mu_weights(net.theta, λ_nodes, net.M)
    Fct_eval = factorize(sparse(one(T) * I, N, N) - Ω_eval)
    Ψ_P = _bf_solve_cols(Fct_eval, net.outer_nodes, N, T)
    K_ΨP = _bf_apply_K_mat(Ω_eval, c_mu, Ψ_P)
    # log-Y Hessian = −Ψ'KΨ (K_μ is symmetric)
    H_raw = -(transpose(Ψ_P) * K_ΨP)
    if net.F > 1
        D = _bf_dlogLambda_dlogmu(net, point)
        fac_idx = collect(net.M + 2:N)
        Ψ_F = _bf_solve_cols(Fct_eval, fac_idx, N, T)
        # eq. (17) second line: −Ψ_P' K_μ Ψ_F D = −(K_μ Ψ_P)' Ψ_F D
        H_raw = H_raw - (transpose(K_ΨP) * Ψ_F) * D
    end
    asym = maximum(abs.(H_raw .- transpose(H_raw)); init=zero(T))
    # :observed mixes Prop 3 D with revenue K_μ; asymmetry is expected
    if point === :efficient && asym > T(1e-8)
        @warn "bf H_μ asymmetry exceeds 1e-8; possible transcription bug" asymmetry = Float64(asym)
    end
    return T(0.5) .* (H_raw .+ transpose(H_raw))
end

"""
Eq. 14 gradient of ``log Y`` in ``log μ`` at the observed point,
contracted with `v` in `O(F · nnz(Ω))` time and `O(N · F)` memory (zero dense
`N × N` or `N × n` allocation). Zero at `:efficient`.

```
g' v = (Ψ_F^{rev} (Λ̃ ./ Λ))' K_{14} (Ψ̃_P v + Ψ̃_F (D v))
```

with ``K_{14}`` weighted by ``(λ_j^{rev}/μ_j)θ_j`` on cost ``Ω̃``.
"""
function _bf_first_order(net::ProductionNetwork{T}, v::AbstractVector{T},
                         point::Symbol) where {T<:AbstractFloat}
    point === :efficient && return zero(T)
    M, F = net.M, net.F
    F == 0 && return zero(T)
    N = 1 + M + F
    outer = net.outer_nodes
    fac_idx = collect(M + 2:N)

    Fct_cost = factorize(sparse(one(T) * I, N, N) - net.Omega)
    Ω_rev = _bf_revenue_omega(net.Omega, net.mu, M, F)
    Fct_rev = factorize(sparse(one(T) * I, N, N) - Ω_rev)

    Ψ̃_F = _bf_solve_cols(Fct_cost, fac_idx, N, T)
    Ψ_F = _bf_solve_cols(Fct_rev, fac_idx, N, T)

    rhs_v = zeros(T, N)
    @inbounds for (k, g) in enumerate(outer)
        rhs_v[g] += v[k]
    end
    z_cost = Vector{T}(Fct_cost \ rhs_v)
    dv = _bf_dlogLambda_dlogmu_vec(net, v, :observed;
                                   Fct_cost=Fct_cost, Fct_rev=Fct_rev,
                                   Ψ̃_F=Ψ̃_F, Ψ_F=Ψ_F, z_cost=z_cost)
    z_v = z_cost .+ Ψ̃_F * dv

    c_14 = _bf_K14_weights(net)
    K14_zv = _bf_apply_K(net.Omega, c_14, z_v)
    scale = net.lambda[fac_idx] ./ net.lambda_rev[fac_idx]
    s_vec = Ψ_F * scale
    return dot(s_vec, K14_zv)
end

"""Sectoral (outer-node) markups, length `n`."""
function _bf_outer_mu(net::ProductionNetwork{T}) where {T}
    return T[net.mu[g - 1] for g in net.outer_nodes]
end

# ═══════════════════════════════════════════════════════════════════════════
# Public API
# ═══════════════════════════════════════════════════════════════════════════

"""
    bf_wedge_quadratic(net, v; point=:efficient) -> Real

Quadratic form ``v' H_μ v`` of the markup Hessian without forming any dense
`N × N` or `n × n` matrix (`O(N · F + nnz(Ω))` memory and sparse CSC sweeps).

At `point=:efficient` this is the Harberger curvature
(``L ≈ −½ v' H_μ v``). At `point=:observed` it is local curvature of
``log Y`` at current ``μ``, not the distance-to-frontier identity.

`v` is length `n` (real-sector ``log μ`` directions). Orientation: row (B&F).
"""
function bf_wedge_quadratic(net::ProductionNetwork{T}, v::AbstractVector;
                            point::Symbol=:efficient) where {T<:AbstractFloat}
    point in (:efficient, :observed) || throw(ArgumentError(
        "point must be :efficient or :observed; got $point"))
    n = net.n
    vv = _bf_as_vector(T, v, n, "v")
    M, F = net.M, net.F
    N = 1 + M + F
    outer = net.outer_nodes

    λ_nodes, Ω_eval = _bf_eval_lambda_omega(net, point)
    c_mu = _bf_K_mu_weights(net.theta, λ_nodes, M)

    # Ψ_P v via one sparse solve at the evaluation-point Ω
    IΩ = sparse(one(T) * I, N, N) - Ω_eval
    Fct = factorize(IΩ)
    rhs = zeros(T, N)
    @inbounds for (k, g) in enumerate(outer)
        rhs[g] += vv[k]
    end
    z = Vector{T}(Fct \ rhs)                    # z = Ψ_P v
    Kz = _bf_apply_K(Ω_eval, c_mu, z)           # K_μ z in O(nnz(Ω_eval))
    q = -dot(z, Kz)
    if F > 1
        fac_idx = collect(M + 2:N)
        Ψ_F = _bf_solve_cols(Fct, fac_idx, N, T)
        dv = if point === :efficient
            _bf_dlogLambda_dlogmu_vec(net, vv, :efficient;
                                      Fct_cost=Fct, Ψ̃_F=Ψ_F, z_cost=z)
        else
            _bf_dlogLambda_dlogmu_vec(net, vv, :observed;
                                      Fct_rev=Fct, Ψ_F=Ψ_F)
        end
        # K_μ is symmetric: z' K_μ (Ψ_F dv) == (K_μ z)' (Ψ_F dv)
        q -= dot(Kz, Ψ_F * dv)
    end
    return q
end

"""
    bf_misallocation(net; point=:efficient, hessian=:auto) -> BFMisallocation

Proposition 5 Harberger distance and markup Hessian for a
[`ProductionNetwork`](@ref).

At `point=:efficient` the first-order term vanishes (envelope) and
``L ≈ -½ Δlogμ' H_μ Δlogμ``. `H_μ` is the Hessian of `log Y` in `log μ`
(same sign as [`BFLocal`](@ref).`second_order`). Exact `distance` is
``log(Y*/Y)`` from [`bf_equilibrium`](@ref)`(net; dlogmu = -log.(mu))`
(removing markups from `net` while holding technology and factor supplies
fixed) and does **not** depend on `point`.

At `point=:observed` the objects in ``K_μ`` are revenue Domars and
revenue ``Ω``, and Proposition 3 is evaluated at the distorted point.
This is local curvature at current ``μ``. The Taylor of ``L`` for a
*further* shock ``δ`` is ``L ≈ L_0 - g'δ - \\tfrac12 δ'H δ``; do not
read ``L ≈ -½ v'H v`` at `:observed`. `first_order` is the eq. 14
linear term ``g'Δlogμ``.

# Keyword Arguments
- `point::Symbol=:efficient` — `:efficient` (default) or `:observed`.
- `hessian::Symbol=:auto` — `:full` form the `n×n` matrix; `:none` skip it (quadratic
  form still via [`bf_wedge_quadratic`](@ref)); `:auto` (default) uses
  `:full` when `n ≤ 500` and `:none` otherwise.

# Orientation
Row (B&F).
"""
function bf_misallocation(net::ProductionNetwork{T}; point::Symbol=:efficient,
                          hessian::Symbol=:auto) where {T<:AbstractFloat}
    point in (:efficient, :observed) || throw(ArgumentError(
        "point must be :efficient or :observed; got $point"))
    hessian in (:full, :none, :auto) || throw(ArgumentError(
        "hessian must be :full, :none, or :auto; got $hessian"))

    n = net.n
    do_H = if hessian === :auto
        n <= 500
    else
        hessian === :full
    end
    if hessian === :full && n > 500
        @warn "bf_misallocation: forming full H_μ for n=$n > 500; consider hessian=:none"
    end

    μ_sec = _bf_outer_mu(net)
    v = log.(μ_sec)
    λ_nodes, _ = _bf_eval_lambda_omega(net, point)
    λ_out = T[λ_nodes[g] for g in net.outer_nodes]
    sectors = String.(net.io.sectors)
    v_zero = maximum(abs, v; init=zero(T)) <= T(1e-14)

    H_mu = if do_H
        _bf_H_mu(net, point)
    else
        zeros(T, 0, 0)
    end

    second_order = if v_zero
        zero(T)
    elseif do_H
        -T(0.5) * dot(v, H_mu * v)
    else
        -T(0.5) * bf_wedge_quadratic(net, v; point=point)
    end

    first_order = v_zero ? zero(T) : _bf_first_order(net, v, point)

    distance = if v_zero
        zero(T)
    else
        # Remove all markups from the observed distorted economy: Δlog μ = −log μ
        # returns μ → 1 while holding technology and factor supplies fixed.
        eq = bf_equilibrium(net; dlogmu=-v)
        eq.dlogY
    end

    BFMisallocation{T}(distance, first_order, second_order, H_mu, v, point,
                       λ_out, μ_sec, sectors)
end
