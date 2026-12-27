# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Panel transformations to remove fixed effects — first-difference, forward orthogonal
deviations (Helmert), within-group demeaning, and lag construction.
"""

# =============================================================================
# First-difference transform
# =============================================================================

"""
    _panel_first_difference(Y::Matrix{T}) -> Matrix{T}

First-difference transformation: Δy_t = y_t - y_{t-1}.
Returns (T-1) × m matrix.
"""
function _panel_first_difference(Y::Matrix{T}) where {T<:AbstractFloat}
    Y[2:end, :] .- Y[1:end-1, :]
end

# =============================================================================
# Forward orthogonal deviations (Helmert transform)
# =============================================================================

"""
    _panel_expand_calendar(Y_g, Xp_g, Xe_g, t_idx) -> (Y_cal, Xp_cal, Xe_cal, t_grid, has_gaps)

Expand one entity's observed matrices onto a contiguous unit-step integer calendar lattice
`t_min:t_max`, inserting `NaN` rows for missing interior periods so subsequent lags,
first differences, forward orthogonal deviations, and GMM instrument blocks respect exact
calendar spacing (`t - k`). Zero-copy pass-through when `t_idx` is already contiguous.
"""
function _panel_expand_calendar(Y_g::Matrix{T}, Xp_g::Matrix{T}, Xe_g::Matrix{T},
                                t_idx::Vector{Int}) where {T<:AbstractFloat}
    Ti = length(t_idx)
    if Ti > 1 && !issorted(t_idx)
        perm = sortperm(t_idx)
        t_idx = t_idx[perm]
        Y_g = Y_g[perm, :]
        Xp_g = size(Xp_g, 2) > 0 ? Xp_g[perm, :] : Matrix{T}(undef, Ti, 0)
        Xe_g = size(Xe_g, 2) > 0 ? Xe_g[perm, :] : Matrix{T}(undef, Ti, 0)
    end
    if Ti > 1
        @inbounds for r in 2:Ti
            t_idx[r] == t_idx[r - 1] && throw(ArgumentError(
                "Duplicate calendar time_id $(t_idx[r]) within panel group."))
        end
    end
    Ti == 0 && return Y_g, Xp_g, Xe_g, t_idx, false
    t_min = t_idx[1]
    t_max = t_idx[end]
    T_span = t_max - t_min + 1
    T_span == Ti && return Y_g, Xp_g, Xe_g, t_idx, false

    m_dim = size(Y_g, 2)
    n_pre = size(Xp_g, 2)
    n_exo = size(Xe_g, 2)
    Y_cal = fill(T(NaN), T_span, m_dim)
    Xp_cal = n_pre > 0 ? fill(T(NaN), T_span, n_pre) : Matrix{T}(undef, T_span, 0)
    Xe_cal = n_exo > 0 ? fill(T(NaN), T_span, n_exo) : Matrix{T}(undef, T_span, 0)
    @inbounds for r in 1:Ti
        pos = t_idx[r] - t_min + 1
        for j in 1:m_dim
            Y_cal[pos, j] = Y_g[r, j]
        end
        for j in 1:n_pre
            Xp_cal[pos, j] = Xp_g[r, j]
        end
        for j in 1:n_exo
            Xe_cal[pos, j] = Xe_g[r, j]
        end
    end
    return Y_cal, Xp_cal, Xe_cal, collect(t_min:t_max), true
end

"""
    _panel_fod(Y::Matrix{T}; valid_rows=nothing) -> Matrix{T}

Forward orthogonal deviations (Helmert transform): removes fixed effects while
preserving orthogonality of transformed errors (Arellano & Bover, 1995).

For observed row `t` with `s` finite future observations in `(t+1):T`:
    z_t = √(s/(s+1)) * (y_t - ȳ_{future})

Missing/gapped rows (marked `false` in `valid_rows` or containing non-finite entries) are
excluded from future averages and assigned `NaN` in the output. Returns `(T-1) × m` matrix.
"""
function _panel_fod(Y::Matrix{T};
                    valid_rows::Union{Nothing,AbstractVector{Bool}}=nothing) where {T<:AbstractFloat}
    Ti, m_dim = size(Y)
    Z = fill(T(NaN), max(Ti - 1, 0), m_dim)
    Ti <= 1 && return Z
    vrows = valid_rows === nothing ?
            Bool[all(isfinite, @view Y[t, :]) for t in 1:Ti] :
            valid_rows
    if all(vrows)
        @inbounds for t in 1:(Ti - 1)
            s = Ti - t
            scale = sqrt(T(s) / T(s + 1))
            for j in 1:m_dim
                fwd_mean = zero(T)
                for tt in (t + 1):Ti
                    fwd_mean += Y[tt, j]
                end
                fwd_mean /= s
                Z[t, j] = scale * (Y[t, j] - fwd_mean)
            end
        end
        return Z
    end
    @inbounds for t in 1:(Ti - 1)
        vrows[t] || continue
        s = 0
        for tt in (t + 1):Ti
            vrows[tt] && (s += 1)
        end
        s == 0 && continue
        scale = sqrt(T(s) / T(s + 1))
        for j in 1:m_dim
            fwd_sum = zero(T)
            for tt in (t + 1):Ti
                vrows[tt] && (fwd_sum += Y[tt, j])
            end
            Z[t, j] = scale * (Y[t, j] - fwd_sum / T(s))
        end
    end
    Z
end

# =============================================================================
# Within-group demeaning
# =============================================================================

"""
    _panel_demean(Y::Matrix{T}) -> Matrix{T}

Within-group demeaning for fixed-effects OLS estimator.
Returns matrix of same size with group mean subtracted.
"""
function _panel_demean(Y::Matrix{T}) where {T<:AbstractFloat}
    Y .- mean(Y, dims=1)
end

# =============================================================================
# Panel lag construction
# =============================================================================

"""
    _panel_lag(Y::Matrix{T}, p::Int) -> Matrix{T}

Construct lagged panel matrices for one group.
Given Y (T_i × m), returns (T_i - p) × (m*p) matrix: [Y_{t-1} | Y_{t-2} | ... | Y_{t-p}].
"""
function _panel_lag(Y::Matrix{T}, p::Int) where {T<:AbstractFloat}
    Ti, m_dim = size(Y)
    Ti <= p && throw(ArgumentError("Not enough observations ($Ti) for $p lags"))
    X = Matrix{T}(undef, Ti - p, m_dim * p)
    @inbounds for l in 1:p
        cols = ((l-1)*m_dim+1):(l*m_dim)
        X[:, cols] = Y[(p+1-l):(Ti-l), :]
    end
    X
end

"""
    _panel_lag_levels(Y::Matrix{T}, p::Int) -> Tuple{Matrix{T}, Matrix{T}}

Build response and regressor matrices from levels data for one group.
Returns (Y_eff, X_lag) where Y_eff is (T_i-p) × m and X_lag is (T_i-p) × (m*p).
"""
function _panel_lag_levels(Y::Matrix{T}, p::Int) where {T<:AbstractFloat}
    Ti = size(Y, 1)
    Ti <= p && throw(ArgumentError("Not enough observations ($Ti) for $p lags"))
    Y_eff = Y[(p+1):end, :]
    X_lag = _panel_lag(Y, p)
    Y_eff, X_lag
end
