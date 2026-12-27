# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# ARMA filtering routines ported from X-13ARIMA-SEATS Fortran sources

function _x13_difference!(y::AbstractVector{Float64}, lag::Int)
    n = length(y)
    newlen = n - lag
    newlen <= 0 && return empty!(y)
    @inbounds for i in 1:newlen
        y[i] = y[i + lag] - y[i]
    end
    return resize!(y, newlen)
end

function _x13_difference!(y::AbstractVector{Float64}, d::Int, D::Int, s::Int)
    for _ in 1:d; _x13_difference!(y, 1); end
    for _ in 1:D; _x13_difference!(y, s); end
    return y
end

function _x13_expand_arma_polynomial(ar::AbstractVector{Float64},
                                     sar::AbstractVector{Float64}, s::Int)
    p = length(ar); P = length(sar)
    p == 0 && P == 0 && return Float64[], Int[]
    maxlag_total = p + P * s
    # Expand (1 - Σ φ_k B^k)(1 - Σ Φ_j B^{js}) from an immutable non-seasonal snapshot
    # so updating lag js never feeds back into higher seasonal multiples (EMP-020).
    base = zeros(Float64, p + 1)
    base[1] = 1.0
    @inbounds for k in 1:p
        base[k + 1] = -ar[k]
    end
    product = zeros(Float64, maxlag_total + 1)
    copyto!(product, 1, base, 1, p + 1)
    @inbounds for j in 1:P
        lag = j * s
        sar_j = sar[j]
        for k in 0:p
            product[lag + k + 1] -= sar_j * base[k + 1]
        end
    end
    # Emit all structurally active lags implied by (p, P) so maxlag / na remain
    # deterministic across parameter evaluations that pass through zero (EMP-021).
    active = fill(false, maxlag_total)
    @inbounds for j in 0:P, k in 0:p
        (k == 0 && j == 0) && continue
        active[k + j * s] = true
    end
    full_coeffs = Float64[]
    full_lags = Int[]
    @inbounds for lag in 1:maxlag_total
        if active[lag]
            push!(full_coeffs, -product[lag + 1])
            push!(full_lags, lag)
        end
    end
    return full_coeffs, full_lags
end

function _x13_check_roots(coeffs::AbstractVector{Float64}, kind::Symbol)
    p = length(coeffs)
    p == 0 && return true
    all(isfinite, coeffs) || return false
    p == 1 && return abs(coeffs[1]) < 0.9999
    companion = zeros(Float64, p, p)
    for j in 1:p; companion[1, j] = coeffs[j]; end
    for i in 2:p; companion[i, i - 1] = 1.0; end
    eigenvalues = eigvals(companion)
    for ev in eigenvalues
        (!isfinite(ev) || abs(ev) >= 0.9999) && return false
    end
    return true
end

function _x13_check_roots_expanded(coeffs::AbstractVector{Float64},
                                   lags::AbstractVector{Int})
    isempty(coeffs) && return true
    maxlag = maximum(lags)
    dense = zeros(Float64, maxlag)
    for k in eachindex(coeffs); dense[lags[k]] = coeffs[k]; end
    return _x13_check_roots(dense, :ar)
end

function _x13_armafl!(y::AbstractVector{Float64},
                      model::_X13ARIMAModel,
                      X::AbstractMatrix{Float64})
    spec = model.spec
    # `lndtcv` (log transformation-covariance determinant) is a reserved slot: this routine is a
    # pure CSS filter and leaves it at 0, so the exact-ML determinant term is never accumulated
    # here (#205, false positive).
    n = length(y); ncols = size(X, 2); lndtcv = 0.0
    if ncols > 0 && size(X, 1) != n
        throw(DimensionMismatch("X must have same number of rows as y"))
    end
    if spec.p == 0 && spec.d == 0 && spec.q == 0 &&
       spec.P == 0 && spec.D == 0 && spec.Q == 0
        return copy(y), copy(X), n, 0.0, 0
    end
    # Enforce stationarity (AR/SAR) and invertibility (MA/SMA) before filtering
    if !(_x13_check_roots(model.ar, :ar) && _x13_check_roots(model.sar, :sar) &&
         _x13_check_roots(model.ma, :ma) && _x13_check_roots(model.sma, :sma))
        return Float64[], Matrix{Float64}(undef, 0, ncols), 0, 0.0, 1
    end
    ar_coeffs, ar_lags = _x13_expand_arma_polynomial(model.ar, model.sar, spec.frequency)
    ma_coeffs, ma_lags = _x13_expand_arma_polynomial(model.ma, model.sma, spec.frequency)
    nc = 1 + ncols
    nelta = n * nc
    data = Vector{Float64}(undef, nelta)
    @inbounds for i in 1:n
        data[(i - 1) * nc + 1] = y[i]
        for j in 1:ncols; data[(i - 1) * nc + 1 + j] = X[i, j]; end
    end
    for _ in 1:spec.d
        mxlag_scaled = nc
        nelta > mxlag_scaled || return Float64[], Matrix{Float64}(undef, 0, ncols), 0, 0.0, 1
        newlen = nelta - mxlag_scaled
        @inbounds for i in 1:newlen; data[i] = data[i + mxlag_scaled] - data[i]; end
        nelta = newlen
    end
    for _ in 1:spec.D
        mxlag_scaled = spec.frequency * nc
        nelta > mxlag_scaled || return Float64[], Matrix{Float64}(undef, 0, ncols), 0, 0.0, 1
        newlen = nelta - mxlag_scaled
        @inbounds for i in 1:newlen; data[i] = data[i + mxlag_scaled] - data[i]; end
        nelta = newlen
    end
    if !isempty(ar_coeffs)
        scaled_ar_lags = ar_lags .* nc
        mxlag_scaled = maximum(scaled_ar_lags)
        nelta > mxlag_scaled || return Float64[], Matrix{Float64}(undef, 0, ncols), 0, 0.0, 1
        newlen = nelta - mxlag_scaled
        @inbounds for i in 1:newlen
            off = i + mxlag_scaled; tmp = data[off]
            for k in eachindex(ar_coeffs); tmp -= ar_coeffs[k] * data[off - scaled_ar_lags[k]]; end
            data[i] = tmp
        end
        nelta = newlen
    end
    if !isempty(ma_coeffs)
        maxma = maximum(ma_lags); max_scaled = maxma * nc
        work = zeros(Float64, nelta + max_scaled)
        @inbounds for i in 1:nelta; work[max_scaled + i] = data[i]; end
        @inbounds for i in 1:nelta
            idx = max_scaled + i; tmp = work[idx]
            for k in eachindex(ma_coeffs)
                prev_idx = idx - ma_lags[k] * nc
                prev_idx >= 1 && (tmp += ma_coeffs[k] * work[prev_idx])
            end
            work[idx] = tmp
        end
        drop = maxma * nc
        if drop < nelta
            new_nelta = nelta - drop
            @inbounds for i in 1:new_nelta; data[i] = work[max_scaled + drop + i]; end
            nelta = new_nelta
        else
            return Float64[], Matrix{Float64}(undef, 0, ncols), 0, 0.0, 1
        end
    end
    na = nelta ÷ nc
    na > 0 || return Float64[], Matrix{Float64}(undef, 0, ncols), 0, 0.0, 1
    filtered_y = Vector{Float64}(undef, na)
    filtered_X = Matrix{Float64}(undef, na, ncols)
    @inbounds for i in 1:na
        filtered_y[i] = data[(i - 1) * nc + 1]
        for j in 1:ncols; filtered_X[i, j] = data[(i - 1) * nc + 1 + j]; end
    end
    return filtered_y, filtered_X, na, lndtcv, 0
end

"""
    _x13_pi_filter(model, v; drop_ma=false) -> Vector{Float64}

Apply the inverse ARIMA operator `π(B) = φ(B)Φ(Bˢ)(1-B)^d(1-Bˢ)^D / (θ(B)Θ(Bˢ))`
to a single vector `v`. Returns the filtered vector aligned to the trailing
observations of `v` (length `n - d - D*s - max_ar` when `drop_ma=false`, or also
dropping `max_ma` initial transient observations when `drop_ma=true`).
"""
function _x13_pi_filter(model::_X13ARIMAModel, v::AbstractVector{Float64}; drop_ma::Bool=false)
    spec = model.spec
    w = Float64.(v)
    (spec.d > 0 || spec.D > 0) && _x13_difference!(w, spec.d, spec.D, spec.frequency)
    ar_coeffs, ar_lags = _x13_expand_arma_polynomial(model.ar, model.sar, spec.frequency)
    if !isempty(ar_coeffs)
        mxlag = maximum(ar_lags)
        n1 = length(w)
        n1 <= mxlag && return Float64[]
        newlen = n1 - mxlag
        u = Vector{Float64}(undef, newlen)
        @inbounds for i in 1:newlen
            off = i + mxlag
            tmp = w[off]
            for k in eachindex(ar_coeffs)
                tmp -= ar_coeffs[k] * w[off - ar_lags[k]]
            end
            u[i] = tmp
        end
        w = u
    end
    ma_coeffs, ma_lags = _x13_expand_arma_polynomial(model.ma, model.sma, spec.frequency)
    if !isempty(ma_coeffs)
        n2 = length(w)
        n2 == 0 && return Float64[]
        out = copy(w)
        @inbounds for i in 1:n2
            tmp = out[i]
            for k in eachindex(ma_coeffs)
                prev = i - ma_lags[k]
                prev >= 1 && (tmp += ma_coeffs[k] * out[prev])
            end
            out[i] = tmp
        end
        if drop_ma
            maxma = maximum(ma_lags)
            return maxma < n2 ? out[(maxma + 1):end] : out
        end
        return out
    end
    return w
end
