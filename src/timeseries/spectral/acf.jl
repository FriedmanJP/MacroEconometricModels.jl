# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Autocorrelation (ACF), partial autocorrelation (PACF), and cross-correlation (CCF)
functions with Ljung-Box Q-statistics.

Implements:
- `acf(y; lags)` — sample autocorrelation function
- `pacf(y; lags, method)` — sample partial autocorrelation via Levinson-Durbin or OLS
- `acf_pacf(y; lags)` — both ACF and PACF in one call
- `ccf(x, y; lags)` — cross-correlation function

References:
- Box, G. E. P. & Jenkins, G. M. (1976). Time Series Analysis.
- Ljung, G. M. & Box, G. E. P. (1978). "On a Measure of Lack of Fit in Time Series Models."
- Brockwell, P. J. & Davis, R. A. (1991). Time Series: Theory and Methods.
"""

# =============================================================================
# Helpers
# =============================================================================

"""Levinson-Durbin recursion for PACF from ACF values."""
function _pacf_levinson(rho::AbstractVector{T}, maxlag::Int) where {T<:AbstractFloat}
    pacf_vals = zeros(T, maxlag)
    length(rho) < maxlag && return pacf_vals

    # Lag 1
    pacf_vals[1] = rho[1]
    phi = zeros(T, maxlag)
    phi[1] = rho[1]

    for k in 2:maxlag
        # Numerator: rho[k] - sum phi[j]*rho[k-j]
        num = rho[k]
        for j in 1:(k-1)
            num -= phi[j] * rho[abs(k - j)]
        end
        # Denominator: 1 - sum phi[j]*rho[j]
        den = one(T)
        for j in 1:(k-1)
            den -= phi[j] * rho[j]
        end
        abs(den) <= T(10) * eps(T) && break
        pacf_vals[k] = num / den

        # Update phi
        phi_new = zeros(T, maxlag)
        phi_new[k] = pacf_vals[k]
        for j in 1:(k-1)
            phi_new[j] = phi[j] - pacf_vals[k] * phi[k - j]
        end
        phi .= phi_new
    end
    pacf_vals
end

"""OLS-based PACF: demean and scale y, regress y_t on [1, y_{t-1},...,y_{t-k}] via QR."""
function _pacf_ols(y::AbstractVector{T}, maxlag::Int) where {T<:AbstractFloat}
    n = length(y)
    pacf_vals = zeros(T, maxlag)
    yd = y .- mean(y)
    ymax = maximum(abs, yd)
    y_level = max(maximum(abs, y), floatmin(T))
    ymax <= T(10) * eps(T) * y_level && return pacf_vals
    ys = yd ./ ymax

    for k in 1:maxlag
        neff = n - k
        neff < k + 1 && break

        # Build demeaned, unit-scaled lag design matrix and solve via column-pivoted QR
        # instead of un-demeaned X'X normal equations (EMP-026).
        X = Matrix{T}(undef, neff, k + 1)
        X[:, 1] .= one(T)
        @inbounds for j in 1:k, t in 1:neff
            X[t, j + 1] = ys[t + k - j]
        end
        yy = @view ys[(k + 1):n]

        beta = Vector{T}(qr(X, ColumnNorm()) \ yy)
        pacf_vals[k] = isfinite(beta[end]) ? beta[end] : zero(T)
    end
    pacf_vals
end

"""Cumulative Ljung-Box Q-statistics from ACF values."""
function _ljung_box_cumulative(rho::AbstractVector{T}, n::Int, maxlag::Int) where {T<:AbstractFloat}
    q_stats = zeros(T, maxlag)
    q_pvalues = ones(T, maxlag)

    cumQ = zero(T)
    for k in 1:maxlag
        cumQ += rho[k]^2 / (n - k)
        q_stats[k] = n * (n + 2) * cumQ
        # Q ~ chi2(k) under H0
        q_pvalues[k] = k > 0 ? ccdf(Chisq(k), q_stats[k]) : one(T)
    end
    q_stats, q_pvalues
end

"""Return a zero ACFResult when data is degenerate (e.g., constant series)."""
function _zero_acf_result(::Type{T}, lags::Vector{Int}, n::Int;
                          conf_level::Real=DEFAULT_CI_MACRO,
                          ccf_vals::Union{Nothing,Vector{T}}=nothing) where {T<:AbstractFloat}
    maxlag = length(lags)
    ci = T(_conf_z(conf_level)) / sqrt(T(n))
    ACFResult{T}(lags, zeros(T, maxlag), zeros(T, maxlag), ci,
                 ccf_vals, zeros(T, maxlag), ones(T, maxlag), n)
end

# =============================================================================
# ACF
# =============================================================================

"""
    acf(y::AbstractVector; lags::Int=0, conf_level::Real=DEFAULT_CI_MACRO) -> ACFResult
    acf(d::Union{TimeSeriesData,PanelData}; var=nothing, lags::Int=0, kwargs...)

Compute the sample autocorrelation function.

# Arguments
- `y::AbstractVector` — time series vector (or `d::TimeSeriesData` / `d::PanelData`)

# Keyword Arguments
- `lags::Int=0` — maximum lag (`0` selects `min(n - 1, round(Int, 10 * log10(n)))`)
- `conf_level::Real=DEFAULT_CI_MACRO` — confidence level for the white-noise band (default `0.68`)
- `var=nothing` — variable name or index to extract when `d` is a `TimeSeriesData` or `PanelData`

# Returns
`ACFResult` with ACF values, empty PACF, Ljung-Box Q-stats, and p-values.

# Examples
```julia
result = acf(randn(200), lags=20)
result.acf          # autocorrelation at lags 1:20
result.q_pvalues    # Ljung-Box p-values
```
"""
function acf(y::AbstractVector{T}; lags::Int=0, conf_level::Real=DEFAULT_CI_MACRO) where {T<:AbstractFloat}
    _validate_data(y, "y")
    lv = _validate_conf_level(conf_level)
    n = length(y)
    n < 3 && throw(ArgumentError("Need at least 3 observations, got $n"))

    lags < 0 && throw(ArgumentError("lags must be non-negative, got $lags"))
    maxlag = lags > 0 ? min(lags, n - 1) : min(n - 1, round(Int, 10 * log10(n)))
    maxlag = max(1, maxlag)
    lag_idx = collect(1:maxlag)

    # Sample ACF via biased estimator (Bartlett), prescaled for exact scale invariance (EMP-025)
    yd = y .- mean(y)
    ymax = maximum(abs, yd)
    y_level = max(maximum(abs, y), floatmin(T))
    ymax <= T(10) * eps(T) * y_level && return _zero_acf_result(T, lag_idx, n; conf_level=lv)
    ys = yd ./ ymax
    gamma0 = sum(abs2, ys) / n
    gamma0 <= floatmin(T) && return _zero_acf_result(T, lag_idx, n; conf_level=lv)

    rho = zeros(T, maxlag)
    for k in 1:maxlag
        rho[k] = sum(ys[t] * ys[t-k] for t in (k+1):n) / n / gamma0
    end

    z_val = T(_conf_z(lv))
    ci = z_val / sqrt(T(n))

    q_stats, q_pvalues = _ljung_box_cumulative(rho, n, maxlag)

    ACFResult{T}(lag_idx, rho, zeros(T, maxlag), ci, nothing, q_stats, q_pvalues, n)
end

# Non-Float64 fallback
acf(y::AbstractVector{<:Real}; kwargs...) = acf(Float64.(y); kwargs...)

# =============================================================================
# PACF
# =============================================================================

"""
    pacf(y::AbstractVector; lags::Int=0, method::Symbol=:levinson, conf_level::Real=DEFAULT_CI_MACRO) -> ACFResult
    pacf(d::TimeSeriesData; var=nothing, lags::Int=0, kwargs...) -> ACFResult

Compute the sample partial autocorrelation function.

# Arguments
- `y::AbstractVector` — time series vector (or `d::TimeSeriesData`)

# Keyword Arguments
- `lags::Int=0` — maximum lag (`0` selects `min(n - 1, round(Int, 10 * log10(n)))`)
- `method::Symbol=:levinson` — `:levinson` (Levinson-Durbin, default) or `:ols`
- `conf_level::Real=DEFAULT_CI_MACRO` — confidence level for the white-noise band (default `0.68`)
- `var=nothing` — variable name or index to extract when `d` is a `TimeSeriesData`

# Returns
`ACFResult` with PACF values, empty ACF, and no Q-stats.
"""
function pacf(y::AbstractVector{T}; lags::Int=0, method::Symbol=:levinson,
              conf_level::Real=DEFAULT_CI_MACRO) where {T<:AbstractFloat}
    _validate_data(y, "y")
    lv = _validate_conf_level(conf_level)
    n = length(y)
    n < 3 && throw(ArgumentError("Need at least 3 observations, got $n"))
    method in (:levinson, :ols) || throw(ArgumentError("method must be :levinson or :ols"))

    lags < 0 && throw(ArgumentError("lags must be non-negative, got $lags"))
    maxlag = lags > 0 ? min(lags, n - 1) : min(n - 1, round(Int, 10 * log10(n)))
    maxlag = max(1, maxlag)
    lag_idx = collect(1:maxlag)

    z_val = T(_conf_z(lv))
    ci = z_val / sqrt(T(n))

    yd = y .- mean(y)
    ymax = maximum(abs, yd)
    y_level = max(maximum(abs, y), floatmin(T))
    ymax <= T(10) * eps(T) * y_level && return _zero_acf_result(T, lag_idx, n; conf_level=lv)
    ys = yd ./ ymax
    gamma0 = sum(abs2, ys) / n
    gamma0 <= floatmin(T) && return _zero_acf_result(T, lag_idx, n; conf_level=lv)

    if method == :levinson
        rho = zeros(T, maxlag)
        for k in 1:maxlag
            rho[k] = sum(ys[t] * ys[t-k] for t in (k+1):n) / n / gamma0
        end
        pacf_vals = _pacf_levinson(rho, maxlag)
    else
        pacf_vals = _pacf_ols(ys, maxlag)
    end

    ACFResult{T}(lag_idx, zeros(T, maxlag), pacf_vals, ci, nothing,
                 zeros(T, maxlag), ones(T, maxlag), n)
end

# Non-Float64 fallback
pacf(y::AbstractVector{<:Real}; kwargs...) = pacf(Float64.(y); kwargs...)

# =============================================================================
# ACF + PACF combined
# =============================================================================

"""
    acf_pacf(y::AbstractVector; lags::Int=0, method::Symbol=:levinson, conf_level::Real=DEFAULT_CI_MACRO) -> ACFResult
    acf_pacf(d::TimeSeriesData; var=nothing, lags::Int=0, kwargs...) -> ACFResult

Compute both ACF and PACF in a single pass.

# Arguments
- `y::AbstractVector` — time series vector (or `d::TimeSeriesData`)

# Keyword Arguments
- `lags::Int=0` — maximum lag (`0` selects `min(n - 1, round(Int, 10 * log10(n)))`)
- `method::Symbol=:levinson` — PACF estimation method (`:levinson` or `:ols`)
- `conf_level::Real=DEFAULT_CI_MACRO` — confidence level for the white-noise band (default `0.68`)
- `var=nothing` — variable name or index to extract when `d` is a `TimeSeriesData`

# Returns
`ACFResult` with both `acf` and `pacf` fields populated, plus Ljung-Box Q-stats.
"""
function acf_pacf(y::AbstractVector{T}; lags::Int=0, method::Symbol=:levinson,
                  conf_level::Real=DEFAULT_CI_MACRO) where {T<:AbstractFloat}
    _validate_data(y, "y")
    lv = _validate_conf_level(conf_level)
    n = length(y)
    n < 3 && throw(ArgumentError("Need at least 3 observations, got $n"))
    method in (:levinson, :ols) || throw(ArgumentError("method must be :levinson or :ols"))

    lags < 0 && throw(ArgumentError("lags must be non-negative, got $lags"))
    maxlag = lags > 0 ? min(lags, n - 1) : min(n - 1, round(Int, 10 * log10(n)))
    maxlag = max(1, maxlag)
    lag_idx = collect(1:maxlag)

    # ACF (prescaled for scale invariance, EMP-025)
    yd = y .- mean(y)
    ymax = maximum(abs, yd)
    y_level = max(maximum(abs, y), floatmin(T))
    ymax <= T(10) * eps(T) * y_level && return _zero_acf_result(T, lag_idx, n; conf_level=lv)
    ys = yd ./ ymax
    gamma0 = sum(abs2, ys) / n
    gamma0 <= floatmin(T) && return _zero_acf_result(T, lag_idx, n; conf_level=lv)

    rho = zeros(T, maxlag)
    for k in 1:maxlag
        rho[k] = sum(ys[t] * ys[t-k] for t in (k+1):n) / n / gamma0
    end

    # PACF
    pacf_vals = method == :levinson ? _pacf_levinson(rho, maxlag) : _pacf_ols(ys, maxlag)

    z_val = T(_conf_z(lv))
    ci = z_val / sqrt(T(n))

    q_stats, q_pvalues = _ljung_box_cumulative(rho, n, maxlag)

    ACFResult{T}(lag_idx, rho, pacf_vals, ci, nothing, q_stats, q_pvalues, n)
end

# Non-Float64 fallback
acf_pacf(y::AbstractVector{<:Real}; kwargs...) = acf_pacf(Float64.(y); kwargs...)

# =============================================================================
# CCF
# =============================================================================

"""
    ccf(x::AbstractVector, y::AbstractVector; lags::Int=0, conf_level::Real=DEFAULT_CI_MACRO) -> ACFResult
    ccf(d1::TimeSeriesData, d2::TimeSeriesData; var1=nothing, var2=nothing, lags::Int=0, kwargs...) -> ACFResult

Compute the cross-correlation function between `x` and `y`.

Returns CCF(k) = Cor(x_{t+k}, y_t) for k = -lags:lags, stored in the `ccf` field.
Negative lags mean `x` leads `y` (`y_t` correlates with past `x_{t-|k|}`); positive lags mean `y` leads `x`.

# Arguments
- `x`, `y` — time series vectors of equal length (or `TimeSeriesData` objects `d1`, `d2`)

# Keyword Arguments
- `lags::Int=0` — maximum lag (`0` selects `min(n - 1, round(Int, 10 * log10(n)))`)
- `conf_level::Real=DEFAULT_CI_MACRO` — confidence level (default `0.68`)
- `var1=nothing`, `var2=nothing` — variable names or indices to extract from `d1` and `d2` when passing `TimeSeriesData`

# Returns
`ACFResult` with `ccf` field populated. The `lags` field runs from `-lags` to `+lags`.
"""
function ccf(x::AbstractVector{T}, y::AbstractVector{T};
             lags::Int=0, conf_level::Real=DEFAULT_CI_MACRO) where {T<:AbstractFloat}
    _validate_data(x, "x")
    _validate_data(y, "y")
    lv = _validate_conf_level(conf_level)
    n = length(x)
    n == length(y) || throw(DimensionMismatch("x and y must have the same length"))
    n < 3 && throw(ArgumentError("Need at least 3 observations, got $n"))

    lags < 0 && throw(ArgumentError("lags must be non-negative, got $lags"))
    maxlag = lags > 0 ? min(lags, n - 1) : min(n - 1, round(Int, 10 * log10(n)))
    maxlag = max(1, maxlag)
    lag_idx = collect(-maxlag:maxlag)

    xd = x .- mean(x)
    yd = y .- mean(y)
    xmax = maximum(abs, xd)
    ymax = maximum(abs, yd)
    x_level = max(maximum(abs, x), floatmin(T))
    y_level = max(maximum(abs, y), floatmin(T))

    (xmax <= T(10) * eps(T) * x_level || ymax <= T(10) * eps(T) * y_level) &&
        return _zero_acf_result(T, lag_idx, n; conf_level=lv, ccf_vals=zeros(T, 2 * maxlag + 1))

    xs = xd ./ xmax
    ys = yd ./ ymax
    sx = sqrt(sum(abs2, xs) / n)
    sy = sqrt(sum(abs2, ys) / n)
    (sx <= floatmin(T) || sy <= floatmin(T)) &&
        return _zero_acf_result(T, lag_idx, n; conf_level=lv, ccf_vals=zeros(T, 2 * maxlag + 1))

    ccf_vals = zeros(T, 2 * maxlag + 1)
    for k in -maxlag:maxlag
        s = zero(T)
        for t in max(1, 1 - k):min(n, n - k)
            s += xs[t + k] * ys[t]
        end
        ccf_vals[k + maxlag + 1] = s / (n * sx * sy)
    end

    z_val = T(_conf_z(lv))
    ci = z_val / sqrt(T(n))

    ACFResult{T}(lag_idx, zeros(T, length(lag_idx)), zeros(T, length(lag_idx)),
                 ci, ccf_vals, zeros(T, length(lag_idx)), ones(T, length(lag_idx)), n)
end

# Non-Float64 fallbacks
ccf(x::AbstractVector{<:Real}, y::AbstractVector{<:Real}; kwargs...) =
    ccf(Float64.(x), Float64.(y); kwargs...)
ccf(x::AbstractVector{T}, y::AbstractVector{S}; kwargs...) where {T<:AbstractFloat, S<:AbstractFloat} =
    ccf(promote(x, y)...; kwargs...)
ccf(x::AbstractVector{T}, y::AbstractVector{<:Integer}; kwargs...) where {T<:AbstractFloat} =
    ccf(x, T.(y); kwargs...)
ccf(x::AbstractVector{<:Integer}, y::AbstractVector{T}; kwargs...) where {T<:AbstractFloat} =
    ccf(T.(x), y; kwargs...)
