# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
GMM instrument matrix construction for Panel VAR — block-diagonal instruments per
Holtz-Eakin, Newey & Rosen (1988), FD-GMM (Arellano-Bond) and System GMM
(Blundell-Bond) instrument sets.
"""

# =============================================================================
# FD-GMM instruments (Arellano-Bond)
# =============================================================================

"""
    _build_instruments_fd(Y_levels::Matrix{T}, p::Int, m::Int;
                          min_lag::Int=2, max_lag::Int=99,
                          collapse::Bool=false,
                          transformation::Symbol=:fd) -> Matrix{T}

Build block-diagonal (or collapsed) GMM instrument matrix for transformed equations
(`:fd` Arellano-Bond first differences or `:fod` Arellano-Bover forward orthogonal deviations).

For `:fd`, transformed row `s` is dated `t = p + 1 + s` (periods `p+2, ..., T`), and
instruments are levels `Y[t - lag, :]` for `lag in min_lag:max_lag`.
For `:fod`, transformed row `s` is dated `t = p + s` (periods `p+1, ..., T-1`), so
`min_lag = 1` uses strictly lagged `Y[t - 1, :]` (never contemporaneous `Y[t, :]`).
"""
function _build_instruments_fd(Y_levels::Matrix{T}, p::Int, m_dim::Int;
                               min_lag::Int=2, max_lag::Int=99,
                               collapse::Bool=false,
                               transformation::Symbol=:fd,
                               skip_rows::Int=0,
                               t_grid::Union{Nothing,AbstractVector{Int}}=nothing,
                               global_t_min::Union{Nothing,Int}=nothing,
                               global_t_max::Union{Nothing,Int}=nothing,
                               keep_rows::Union{Nothing,AbstractVector{Int}}=nothing) where {T<:AbstractFloat}
    Ti = size(Y_levels, 1)
    # After taking p lags and first-differencing or FOD: T_eff_full = Ti - p - 1 rows
    T_eff = Ti - p - 1 - skip_rows
    T_eff < 1 && throw(ArgumentError("Not enough observations for FD-GMM instruments"))

    is_fod = (transformation == :fod)
    t_max_local = is_fod ? (Ti - 1) : Ti
    rows_out = keep_rows === nothing ? (1:T_eff) : keep_rows
    isempty(rows_out) && throw(ArgumentError("Not enough observations for FD-GMM instruments"))

    @inline _safe_val(x) = isfinite(x) ? x : zero(T)

    if collapse
        # Collapsed instruments: one column per lag distance, not per period
        t_span_max = (t_grid !== nothing && global_t_min !== nothing && global_t_max !== nothing) ?
                     (global_t_max - global_t_min + 1) : t_max_local
        max_actual = min(max_lag, t_span_max - 1)
        n_lags = max_actual - min_lag + 1
        n_lags < 1 && throw(ArgumentError("No valid instrument lags"))
        n_inst = n_lags * m_dim
        Z = zeros(T, length(rows_out), n_inst)
        for (ri, s) in enumerate(rows_out)
            t = is_fod ? (p + skip_rows + s) : (p + 1 + skip_rows + s)
            for lag_idx in 1:n_lags
                lag = min_lag + lag_idx - 1
                t_inst = t - lag
                if 1 <= t_inst <= Ti
                    col_start = (lag_idx - 1) * m_dim + 1
                    @inbounds for j in 1:m_dim
                        Z[ri, col_start + j - 1] = _safe_val(Y_levels[t_inst, j])
                    end
                end
            end
        end
        return Z
    end

    # Standard (non-collapsed) block-diagonal instruments aligned to global calendar time
    # when `t_grid` / `global_t_min` / `global_t_max` are supplied (identical to entity-relative
    # layout on balanced panels starting at period 1).
    use_global = (t_grid !== nothing && global_t_min !== nothing && global_t_max !== nothing)
    if use_global
        gt_min = global_t_min::Int
        gt_max = global_t_max::Int
        first_eq_t = is_fod ? (gt_min + p + skip_rows) : (gt_min + p + 1 + skip_rows)
        last_eq_t = is_fod ? (gt_max - 1) : gt_max
        last_eq_t < first_eq_t && throw(ArgumentError("No valid instrument lags"))
        n_periods = last_eq_t - first_eq_t + 1
        period_offsets = Vector{Int}(undef, n_periods)
        period_nvalid = Vector{Int}(undef, n_periods)
        col_off = 0
        for idx in 1:n_periods
            t_glob = first_eq_t + idx - 1
            nv = 0
            for lag in min_lag:min(max_lag, t_glob - gt_min)
                (gt_min <= t_glob - lag <= gt_max) && (nv += 1)
            end
            period_offsets[idx] = col_off
            period_nvalid[idx] = nv
            col_off += nv * m_dim
        end
        col_off < 1 && throw(ArgumentError("No valid instrument lags"))
        Z = zeros(T, length(rows_out), col_off)
        for (ri, s) in enumerate(rows_out)
            t = is_fod ? (p + skip_rows + s) : (p + 1 + skip_rows + s)
            t_glob = t_grid[t]
            idx = t_glob - first_eq_t + 1
            (1 <= idx <= n_periods) || continue
            base_col = period_offsets[idx]
            local_col = 0
            for lag in min_lag:min(max_lag, t_glob - gt_min)
                t_inst = t - lag
                if 1 <= t_inst <= Ti
                    @inbounds for j in 1:m_dim
                        Z[ri, base_col + local_col + j] = _safe_val(Y_levels[t_inst, j])
                    end
                end
                local_col += m_dim
            end
        end
        return Z
    end

    inst_per_period = Vector{Int}(undef, T_eff)
    for s in 1:T_eff
        t = is_fod ? (p + skip_rows + s) : (p + 1 + skip_rows + s)
        n_valid = 0
        for lag in min_lag:min(max_lag, t - 1)
            if 1 <= (t - lag) <= Ti
                n_valid += 1
            end
        end
        inst_per_period[s] = n_valid * m_dim
    end
    total_cols = sum(inst_per_period)
    total_cols < 1 && throw(ArgumentError("No valid instrument lags"))
    col_offsets = Vector{Int}(undef, T_eff)
    acc = 0
    for s in 1:T_eff
        col_offsets[s] = acc
        acc += inst_per_period[s]
    end

    Z = zeros(T, length(rows_out), total_cols)
    for (ri, s) in enumerate(rows_out)
        t = is_fod ? (p + skip_rows + s) : (p + 1 + skip_rows + s)
        col_offset = col_offsets[s]
        local_col = 0
        for lag in min_lag:min(max_lag, t - 1)
            t_inst = t - lag
            if 1 <= t_inst <= Ti
                @inbounds for j in 1:m_dim
                    Z[ri, col_offset + local_col + j] = _safe_val(Y_levels[t_inst, j])
                end
                local_col += m_dim
            end
        end
    end
    Z
end

"""
    _build_instruments_level(Y_levels::Matrix{T}, p::Int, m_dim::Int;
                             include_constant::Bool=true,
                             X_predet::Union{Nothing,Matrix{T}}=nothing,
                             X_exog::Union{Nothing,Matrix{T}}=nothing) -> Matrix{T}

Build the fixed-width level-equation instrument block for Blundell–Bond System GMM:
lagged first-differences `Δy_{t-1}` for endogenous variables, contemporaneous differences
`Δw_t` for predetermined variables, levels `x_t` for strictly exogenous variables, and an
optional constant column `1` matching the level-equation intercept.
"""
function _build_instruments_level(Y_levels::Matrix{T}, p::Int, m_dim::Int;
                                  include_constant::Bool=true,
                                  X_predet::Union{Nothing,Matrix{T}}=nothing,
                                  X_exog::Union{Nothing,Matrix{T}}=nothing,
                                  skip_rows::Int=0,
                                  keep_rows::Union{Nothing,AbstractVector{Int}}=nothing) where {T<:AbstractFloat}
    Ti = size(Y_levels, 1)
    T_eff_lev = Ti - p - 1 - skip_rows
    T_eff_lev < 1 && throw(ArgumentError("Not enough observations for System GMM"))
    rows_out = keep_rows === nothing ? (1:T_eff_lev) : keep_rows

    n_predet = X_predet === nothing ? 0 : size(X_predet, 2)
    n_exog = X_exog === nothing ? 0 : size(X_exog, 2)
    q_lev = m_dim + n_predet + n_exog + (include_constant ? 1 : 0)

    Z_lev = zeros(T, length(rows_out), q_lev)
    @inbounds for (ri, s) in enumerate(rows_out)
        t = p + 1 + skip_rows + s
        col = 0
        if t - 1 >= 2
            for j in 1:m_dim
                d = Y_levels[t - 1, j] - Y_levels[t - 2, j]
                isfinite(d) && (Z_lev[ri, col + j] = d)
            end
        end
        col += m_dim
        if n_predet > 0 && t >= 2
            for j in 1:n_predet
                d = X_predet[t, j] - X_predet[t - 1, j]
                isfinite(d) && (Z_lev[ri, col + j] = d)
            end
        end
        col += n_predet
        if n_exog > 0
            for j in 1:n_exog
                v = X_exog[t, j]
                isfinite(v) && (Z_lev[ri, col + j] = v)
            end
        end
        col += n_exog
        if include_constant
            Z_lev[ri, col + 1] = one(T)
        end
    end
    Z_lev
end

# =============================================================================
# System GMM instruments (Blundell-Bond)
# =============================================================================

"""
    _build_instruments_system(Y_levels::Matrix{T}, p::Int, m::Int;
                              min_lag::Int=2, max_lag::Int=99,
                              collapse::Bool=false,
                              include_constant::Bool=true,
                              transformation::Symbol=:fd) -> Matrix{T}

Build instrument matrix for System GMM (Blundell-Bond, 1998).

Stacks two equation sets:
1. **Transformed equations**: instruments are lagged levels (same as FD/FOD-GMM)
2. **Level equations**: instruments are lagged first-differences (lag 1)

The constant (if included) enters only the level equation block.

Returns instrument matrix for stacked [transformed; levels] system.
"""
function _build_instruments_system(Y_levels::Matrix{T}, p::Int, m_dim::Int;
                                   min_lag::Int=2, max_lag::Int=99,
                                   collapse::Bool=false,
                                   include_constant::Bool=true,
                                   transformation::Symbol=:fd) where {T<:AbstractFloat}
    Z_fd = _build_instruments_fd(Y_levels, p, m_dim;
                                 min_lag=min_lag, max_lag=max_lag, collapse=collapse,
                                 transformation=transformation)
    Z_lev = _build_instruments_level(Y_levels, p, m_dim; include_constant=include_constant)

    T_eff_fd, n_fd_cols = size(Z_fd)
    T_eff_lev, n_lev_cols = size(Z_lev)

    Z = zeros(T, T_eff_fd + T_eff_lev, n_fd_cols + n_lev_cols)
    Z[1:T_eff_fd, 1:n_fd_cols] .= Z_fd
    Z[(T_eff_fd + 1):end, (n_fd_cols + 1):end] .= Z_lev
    Z
end

# =============================================================================
# PCA instrument reduction (Mehrhoff 2009 / Bai-Ng 2010)
# =============================================================================

"""
    _pca_reduce_instruments(Z::Matrix{T}; max_components::Int=0) -> Matrix{T}

Reduce instrument count via uncentered, scale-normalized SVD (Mehrhoff 2009).
Avoids within-group time-centering so sequential exogeneity `E[Z_t' ε_t] = 0` is preserved.

- `max_components`: maximum number of principal components to keep (0 = auto)
"""
function _pca_reduce_instruments(Z::Matrix{T}; max_components::Int=0) where {T<:AbstractFloat}
    n, q = size(Z)
    q == 0 && return Z
    q <= n && max_components <= 0 && return Z

    scales = T[let cn = norm(@view Z[:, j]); cn > eps(T) ? cn : one(T) end for j in 1:q]
    Z_scaled = Z ./ scales'

    F = svd(Z_scaled)
    isempty(F.S) && return zeros(T, n, 0)
    tol = T(1e-10) * F.S[1]
    r = count(s -> s > tol, F.S)
    r == 0 && return zeros(T, n, 0)
    if max_components > 0
        r = min(r, max_components)
    end
    r = min(r, n)

    F.U[:, 1:r] .* F.S[1:r]'
end

"""
    _pca_reduce_group_instruments(group_Z::Vector{Matrix{T}};
                                  max_components::Int=0,
                                  min_components::Int=1) -> Vector{Matrix{T}}

Mehrhoff (2009) / Roodman (2009 `xtabond2 pca`) stacked cross-entity PCA instrument
compression: computes a single common scale-normalized uncentered loading matrix `W_r`
from `[Z_1; ...; Z_N]` and projects every group via `Z_g * W_r`. Preserves both
cross-entity moment alignment and sequential exogeneity (`E[(Z_g W_r)' e_g] = W_r' E[Z_g' e_g] = 0`).
"""
function _pca_reduce_group_instruments(group_Z::Vector{Matrix{T}};
                                       max_components::Int=0,
                                       min_components::Int=1) where {T<:AbstractFloat}
    N = length(group_Z)
    N == 0 && return group_Z
    q = size(group_Z[1], 2)
    q == 0 && return group_Z

    Z_stack = reduce(vcat, group_Z)
    total_rows = size(Z_stack, 1)
    scales = T[let cn = norm(@view Z_stack[:, j]); cn > eps(T) ? cn : one(T) end for j in 1:q]
    Z_scaled = Z_stack ./ scales'

    F = svd(Z_scaled)
    isempty(F.S) && return group_Z
    tol = T(1e-10) * F.S[1]
    r_rank = count(s -> s > tol, F.S)
    r_rank == 0 && return group_Z

    r = if max_components > 0
        min(r_rank, max_components, total_rows)
    else
        # Auto selection: 90% cumulative variance share, bounded below by min_components
        # and capped at N - 1 to curb instrument proliferation when q >= N
        s2 = F.S[1:r_rank] .^ 2
        total_s2 = sum(s2)
        cum = cumsum(s2) ./ total_s2
        idx90 = findfirst(>=(T(0.90)), cum)
        r_auto = idx90 === nothing ? r_rank : idx90
        r_hi = min(r_rank, max(min_components, N - 1))
        r_lo = min(r_hi, max(min_components, 1))
        clamp(r_auto, r_lo, r_hi)
    end

    W_pca = (one(T) ./ scales) .* F.V[:, 1:r]
    return Matrix{T}[Z_g * W_pca for Z_g in group_Z]
end
