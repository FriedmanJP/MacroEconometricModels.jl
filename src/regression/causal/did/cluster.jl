# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Clustered standard error computation for panel DiD estimators.

Supports unit-level, time-level, and two-way (Cameron-Gelbach-Miller 2011)
clustering. Used by TWFE, Event Study LP, and LP-DiD.
"""


# =============================================================================
# Clustered variance-covariance
# =============================================================================

"""
    _cluster_vcov(X::Matrix{T}, resid::Vector{T}, cluster_ids::Vector{Int};
                  n_absorbed::Int=0) where {T}

Compute cluster-robust variance-covariance matrix.

Implements the sandwich estimator V = (X'X)^{-1} M (X'X)^{-1} where
M = sum_g (X_g' u_g)(X_g' u_g)' with small-sample correction
G/(G-1) * (N-1)/(N-K-n_absorbed).

`n_absorbed` counts fixed-effect parameters absorbed by a within-transformation
that do not appear as columns of `X`. Following the reghdfe convention, absorbed
FE that are NESTED within the clustering dimension (e.g. unit FE clustered on
unit) must NOT be counted — pass only the absorbed parameters from non-nested
dimensions.

# Arguments
- `X`: N x K regressor matrix
- `resid`: N x 1 residual vector
- `cluster_ids`: N x 1 integer cluster membership
- `n_absorbed`: absorbed (non-nested) FE parameters for the dof correction

# Returns
K x K cluster-robust VCV matrix.
"""
function _cluster_vcov(X::Matrix{T}, resid::Vector{T},
                       cluster_ids::Vector{Int};
                       n_absorbed::Int=0) where {T<:AbstractFloat}
    N, K = size(X)
    XtX_inv = Matrix{T}(robust_inv(X' * X; silent=true))
    S = X .* resid
    _score_cluster_vcov(S, XtX_inv, cluster_ids; n_absorbed=n_absorbed)
end

"""
    _score_cluster_vcov(S::Matrix{T}, bread::Matrix{T}, cluster_ids::Vector{Int};
                        n_absorbed::Int=0) where {T}

Compute cluster-robust sandwich covariance `bread * (correction * M) * bread'` from an
`N × K` matrix of observation-level score contributions `S` in `O(N * K^2)` time via
pre-indexed cluster buckets (zero `O(G * N)` rescans).
"""
function _score_cluster_vcov(S::Matrix{T}, bread::Matrix{T},
                             cluster_ids::Vector{Int};
                             n_absorbed::Int=0) where {T<:AbstractFloat}
    N, K = size(S)
    cmap = _group_index_map(cluster_ids)
    G = length(cmap)

    meat = zeros(T, K, K)
    score_g = zeros(T, K)
    @inbounds for idx in values(cmap)
        fill!(score_g, zero(T))
        for i in idx
            for j in 1:K
                score_g[j] += S[i, j]
            end
        end
        for a in 1:K, b in 1:K
            meat[a, b] += score_g[a] * score_g[b]
        end
    end

    # Small-sample correction: G/(G-1) * (N-1)/(N-K-n_absorbed)
    # Guard G == 1 so single-cluster inputs do not divide by zero.
    g_fac = G > 1 ? T(G) / T(G - 1) : one(T)
    correction = g_fac * T(max(N - 1, 1)) / T(max(N - K - n_absorbed, 1))

    V = Matrix{T}(bread * (correction .* meat) * bread')
    Matrix{T}((V .+ V') ./ 2)
end

"""
    _did_vcov_from_scores(S::Matrix{T}, bread::Matrix{T}, unit_ids::Vector{Int},
                          time_ids::Vector{Int}, cluster::Symbol;
                          n_absorbed::Int=0, n_absorbed_unit::Int=0,
                          n_absorbed_time::Int=0) where {T}

Dispatch to unit, time, or two-way (CGM 2011) clustered covariance from observation-level
scores `S` (`N × K`) and symmetric/general bread matrix `bread` (`K × K`), preserving exact
reghdfe-style nested FE absorbed-DoF adjustments.
"""
function _did_vcov_from_scores(S::Matrix{T}, bread::Matrix{T},
                               unit_ids::Vector{Int}, time_ids::Vector{Int},
                               cluster::Symbol;
                               n_absorbed::Int=0,
                               n_absorbed_unit::Int=0,
                               n_absorbed_time::Int=0) where {T<:AbstractFloat}
    if cluster == :unit
        na = if n_absorbed_unit > 0 && n_absorbed_time > 0
            max(n_absorbed_time - 1, 0)
        elseif n_absorbed_time > 0
            n_absorbed_time
        else
            n_absorbed
        end
        return _score_cluster_vcov(S, bread, unit_ids; n_absorbed=na)
    elseif cluster == :time
        na = if n_absorbed_unit > 0 && n_absorbed_time > 0
            max(n_absorbed_unit - 1, 0)
        elseif n_absorbed_unit > 0
            n_absorbed_unit
        else
            n_absorbed
        end
        return _score_cluster_vcov(S, bread, time_ids; n_absorbed=na)
    elseif cluster == :twoway
        if n_absorbed_unit > 0 && n_absorbed_time > 0
            abs_unit = max(n_absorbed_time - 1, 0)
            abs_time = max(n_absorbed_unit - 1, 0)
            abs_het = max(n_absorbed_unit + n_absorbed_time - 1, 0)
        elseif n_absorbed_unit > 0 || n_absorbed_time > 0
            abs_unit = n_absorbed_time
            abs_time = n_absorbed_unit
            abs_het = n_absorbed_unit + n_absorbed_time
        else
            abs_unit = n_absorbed
            abs_time = n_absorbed
            abs_het = n_absorbed
        end
        V_unit = _score_cluster_vcov(S, bread, unit_ids; n_absorbed=abs_unit)
        V_time = _score_cluster_vcov(S, bread, time_ids; n_absorbed=abs_time)
        N = size(S, 1)
        # Collision-free intersection cluster on (unit, time) pairs
        pair_map = Dict{Tuple{Int,Int},Int}()
        inter_ids = Vector{Int}(undef, N)
        next_id = 0
        @inbounds for i in 1:N
            key = (unit_ids[i], time_ids[i])
            cid = get(pair_map, key, 0)
            if cid == 0
                next_id += 1
                pair_map[key] = next_id
                cid = next_id
            end
            inter_ids[i] = cid
        end
        V_het = _score_cluster_vcov(S, bread, inter_ids; n_absorbed=abs_het)
        V_twoway = (V_unit .+ V_time .- V_het)
        V_twoway = (V_twoway .+ V_twoway') ./ 2
        ev = eigvals(Symmetric(V_twoway))
        if any(ev .< zero(T))
            F = eigen(Symmetric(V_twoway))
            V_twoway = F.vectors * Diagonal(max.(F.values, zero(T))) * F.vectors'
            V_twoway = (V_twoway .+ V_twoway') ./ 2
        end
        return Matrix{T}(V_twoway)
    else
        throw(ArgumentError("cluster must be :unit, :time, or :twoway, got :$cluster"))
    end
end

"""
    _twoway_cluster_vcov(X::Matrix{T}, resid::Vector{T},
                         unit_ids::Vector{Int}, time_ids::Vector{Int};
                         n_absorbed::Int=0,
                         n_absorbed_unit::Int=0,
                         n_absorbed_time::Int=0) where {T}

Two-way cluster-robust VCV via Cameron-Gelbach-Miller (2011).

V_twoway = V_unit + V_time - V_het

where V_het is the heteroskedasticity-robust (HC1) estimator.

When `n_absorbed_unit` and/or `n_absorbed_time` are supplied (counts of fixed-effect
levels absorbed by a within-transformation), each component receives only the absorbed
FE degrees of freedom not nested in its clustering dimension (reghdfe convention):
- Two-way FE (`n_absorbed_unit > 0 && n_absorbed_time > 0`, rank `U + P - 1`):
  `V_unit` uses `P - 1`, `V_time` uses `U - 1`, `V_het` uses `U + P - 1`.
- One-way FE: non-nested dimension count for clustered components and full count for `V_het`.
"""
function _twoway_cluster_vcov(X::Matrix{T}, resid::Vector{T},
                              unit_ids::Vector{Int},
                              time_ids::Vector{Int};
                              n_absorbed::Int=0,
                              n_absorbed_unit::Int=0,
                              n_absorbed_time::Int=0) where {T<:AbstractFloat}
    if n_absorbed_unit > 0 && n_absorbed_time > 0
        abs_unit = max(n_absorbed_time - 1, 0)
        abs_time = max(n_absorbed_unit - 1, 0)
        abs_het = max(n_absorbed_unit + n_absorbed_time - 1, 0)
    elseif n_absorbed_unit > 0 || n_absorbed_time > 0
        abs_unit = n_absorbed_time
        abs_time = n_absorbed_unit
        abs_het = n_absorbed_unit + n_absorbed_time
    else
        abs_unit = n_absorbed
        abs_time = n_absorbed
        abs_het = n_absorbed
    end

    V_unit = _cluster_vcov(X, resid, unit_ids; n_absorbed=abs_unit)
    V_time = _cluster_vcov(X, resid, time_ids; n_absorbed=abs_time)

    # HC1 (observation-level "clustering")
    N, _ = size(X)
    obs_ids = collect(1:N)
    V_het = _cluster_vcov(X, resid, obs_ids; n_absorbed=abs_het)

    V_twoway = V_unit .+ V_time .- V_het

    # Ensure positive semi-definiteness
    eigvals_v = eigvals(Symmetric(V_twoway))
    if any(eigvals_v .< 0)
        # Project onto PSD cone
        F = eigen(Symmetric(V_twoway))
        V_twoway = F.vectors * Diagonal(max.(F.values, zero(T))) * F.vectors'
    end

    Matrix{T}(V_twoway)
end

"""
    _did_vcov(X::Matrix{T}, resid::Vector{T}, unit_ids::Vector{Int},
              time_ids::Vector{Int}, cluster::Symbol;
              n_absorbed::Int=0, n_absorbed_unit::Int=0,
              n_absorbed_time::Int=0) where {T}

Dispatch to appropriate clustering method with absorbed-FE degrees-of-freedom adjustment.
"""
function _did_vcov(X::Matrix{T}, resid::Vector{T}, unit_ids::Vector{Int},
                   time_ids::Vector{Int}, cluster::Symbol;
                   n_absorbed::Int=0,
                   n_absorbed_unit::Int=0,
                   n_absorbed_time::Int=0) where {T<:AbstractFloat}
    if cluster == :unit
        na = if n_absorbed_unit > 0 && n_absorbed_time > 0
            max(n_absorbed_time - 1, 0)
        elseif n_absorbed_time > 0
            n_absorbed_time
        else
            n_absorbed
        end
        _cluster_vcov(X, resid, unit_ids; n_absorbed=na)
    elseif cluster == :time
        na = if n_absorbed_unit > 0 && n_absorbed_time > 0
            max(n_absorbed_unit - 1, 0)
        elseif n_absorbed_unit > 0
            n_absorbed_unit
        else
            n_absorbed
        end
        _cluster_vcov(X, resid, time_ids; n_absorbed=na)
    elseif cluster == :twoway
        _twoway_cluster_vcov(X, resid, unit_ids, time_ids;
                             n_absorbed=n_absorbed,
                             n_absorbed_unit=n_absorbed_unit,
                             n_absorbed_time=n_absorbed_time)
    else
        throw(ArgumentError("cluster must be :unit, :time, or :twoway, got :$cluster"))
    end
end
