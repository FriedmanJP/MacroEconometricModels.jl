# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Portmanteau tests for serial correlation:
- Ljung-Box Q test (Ljung & Box 1978)
- Box-Pierce Q test (Box & Pierce 1970)
- Durbin-Watson test (Durbin & Watson 1950)

References:
- Ljung, G. M. & Box, G. E. P. (1978). "On a Measure of Lack of Fit."
- Box, G. E. P. & Pierce, D. A. (1970). "Distribution of Residual Autocorrelations."
- Durbin, J. & Watson, G. S. (1950, 1951). "Testing for Serial Correlation."
"""

# =============================================================================
# Result Types
# =============================================================================

"""
    LjungBoxResult{T} <: StatsAPI.HypothesisTest

Result from the Ljung-Box Q test for serial correlation.

# Fields
- `statistic::T` — Q-statistic
- `pvalue::T` — p-value (χ² distribution)
- `df::Int` — degrees of freedom
- `lags::Int` — number of lags tested
- `nobs::Int` — number of observations
"""
struct LjungBoxResult{T<:AbstractFloat} <: StatsAPI.HypothesisTest
    statistic::T
    pvalue::T
    df::Int
    lags::Int
    nobs::Int
end

"""
    BoxPierceResult{T} <: StatsAPI.HypothesisTest

Result from the Box-Pierce Q test for serial correlation.

# Fields
- `statistic::T` — Q₀-statistic
- `pvalue::T` — p-value (χ² distribution)
- `df::Int` — degrees of freedom
- `lags::Int` — number of lags tested
- `nobs::Int` — number of observations
"""
struct BoxPierceResult{T<:AbstractFloat} <: StatsAPI.HypothesisTest
    statistic::T
    pvalue::T
    df::Int
    lags::Int
    nobs::Int
end

"""
    DurbinWatsonResult{T} <: StatsAPI.HypothesisTest

Result from the Durbin-Watson test for first-order serial correlation.

# Fields
- `statistic::T` — DW statistic ∈ [0, 4]
- `pvalue::T` — approximate p-value
- `nobs::Int` — number of observations
"""
struct DurbinWatsonResult{T<:AbstractFloat} <: StatsAPI.HypothesisTest
    statistic::T
    pvalue::T
    nobs::Int
end

# StatsAPI interface
StatsAPI.nobs(r::LjungBoxResult) = r.nobs
StatsAPI.nobs(r::BoxPierceResult) = r.nobs
StatsAPI.nobs(r::DurbinWatsonResult) = r.nobs
StatsAPI.pvalue(r::LjungBoxResult) = r.pvalue
StatsAPI.pvalue(r::BoxPierceResult) = r.pvalue
StatsAPI.pvalue(r::DurbinWatsonResult) = r.pvalue
StatsAPI.dof(r::LjungBoxResult) = r.df
StatsAPI.dof(r::BoxPierceResult) = r.df

# =============================================================================
# Ljung-Box Q Test
# =============================================================================

"""
    test_ljung_box(y::AbstractVector; lags::Int=0, fitdf::Int=0) -> LjungBoxResult

Ljung-Box Q test for serial correlation (H₀: no autocorrelation up to lag `lags`).

# Arguments
- `y` — time series or residuals
- `lags` — number of lags (default: min(n-1, 10*log10(n)))
- `fitdf` — number of fitted parameters to subtract from DOF (e.g., p+q for ARMA(p,q))

# Returns
`LjungBoxResult` with Q-statistic and p-value.
"""
function test_ljung_box(y::AbstractVector{T}; lags::Int=0, fitdf::Int=0) where {T<:AbstractFloat}
    n = length(y)
    n < 3 && throw(ArgumentError("Need at least 3 observations"))
    _validate_data(y, "y")
    lags < 0 && throw(ArgumentError("lags must be non-negative; got $lags"))
    fitdf < 0 && throw(ArgumentError("fitdf must be non-negative; got $fitdf"))

    maxlag = lags > 0 ? min(lags, n - 1) : min(n - 1, round(Int, 10 * log10(n)))
    maxlag = max(1, maxlag)
    fitdf >= maxlag && throw(ArgumentError("fitdf ($fitdf) must be strictly less than lags ($maxlag)"))

    # Scale-invariant variance check and autocorrelation computation
    ymean = mean(y)
    yc = y .- ymean
    scale_y = maximum(abs, y)
    scale_yc = maximum(abs, yc)
    df = maxlag - fitdf
    if scale_y <= floatmin(T) || scale_yc <= T(100) * eps(T) * scale_y || scale_yc <= floatmin(T)
        return LjungBoxResult{T}(zero(T), one(T), df, maxlag, n)
    end
    ys = yc ./ scale_yc
    gamma0 = sum(abs2, ys) / n

    Q = zero(T)
    for k in 1:maxlag
        rho_k = sum(ys[t] * ys[t-k] for t in (k+1):n) / (n * gamma0)
        Q += rho_k^2 / (n - k)
    end
    Q *= n * (n + 2)

    pval = ccdf(Chisq(df), Q)

    LjungBoxResult{T}(Q, T(pval), df, maxlag, n)
end

# Non-Float64 fallback
test_ljung_box(y::AbstractVector{<:Real}; kwargs...) = test_ljung_box(Float64.(y); kwargs...)

# =============================================================================
# Box-Pierce Q Test
# =============================================================================

"""
    test_box_pierce(y::AbstractVector; lags=0, fitdf=0) -> BoxPierceResult

Box-Pierce ``Q_0`` portmanteau test for serial correlation; simpler (unweighted)
variant of [`test_ljung_box`](@ref).

# Arguments
- `y::AbstractVector`: Time series or residual vector

# Keyword Arguments
- `lags::Int=0`: Maximum autocorrelation lag to include (`0` uses `min(n - 1, round(Int, 10 * log10(n)))`)
- `fitdf::Int=0`: Degrees of freedom consumed by an estimated ARMA/VAR model (subtracted from `lags`)

# Returns
- `BoxPierceResult{T}`: Portmanteau statistic ``Q_0``, asymptotic ``\\chi^2`` p-value, degrees of freedom, lag count, and sample size
"""
function test_box_pierce(y::AbstractVector{T}; lags::Int=0, fitdf::Int=0) where {T<:AbstractFloat}
    n = length(y)
    n < 3 && throw(ArgumentError("Need at least 3 observations"))
    _validate_data(y, "y")
    lags < 0 && throw(ArgumentError("lags must be non-negative; got $lags"))
    fitdf < 0 && throw(ArgumentError("fitdf must be non-negative; got $fitdf"))

    maxlag = lags > 0 ? min(lags, n - 1) : min(n - 1, round(Int, 10 * log10(n)))
    maxlag = max(1, maxlag)
    fitdf >= maxlag && throw(ArgumentError("fitdf ($fitdf) must be strictly less than lags ($maxlag)"))

    ymean = mean(y)
    yc = y .- ymean
    scale_y = maximum(abs, y)
    scale_yc = maximum(abs, yc)
    df = maxlag - fitdf
    if scale_y <= floatmin(T) || scale_yc <= T(100) * eps(T) * scale_y || scale_yc <= floatmin(T)
        return BoxPierceResult{T}(zero(T), one(T), df, maxlag, n)
    end
    ys = yc ./ scale_yc
    gamma0 = sum(abs2, ys) / n

    Q0 = zero(T)
    for k in 1:maxlag
        rho_k = sum(ys[t] * ys[t-k] for t in (k+1):n) / (n * gamma0)
        Q0 += rho_k^2
    end
    Q0 *= n

    pval = ccdf(Chisq(df), Q0)

    BoxPierceResult{T}(Q0, T(pval), df, maxlag, n)
end

# Non-Float64 fallback
test_box_pierce(y::AbstractVector{<:Real}; kwargs...) = test_box_pierce(Float64.(y); kwargs...)

# =============================================================================
# Durbin-Watson Test
# =============================================================================

"""
    test_durbin_watson(resid::AbstractVector) -> DurbinWatsonResult

Durbin-Watson test for first-order autocorrelation in residuals.

DW ≈ 2(1 - ρ̂₁). Values near 2 indicate no autocorrelation;
near 0 indicates positive autocorrelation; near 4 indicates negative.

# Arguments
- `resid` — regression residuals

# Returns
`DurbinWatsonResult` with DW statistic and approximate p-value.
"""
function test_durbin_watson(resid::AbstractVector{T}) where {T<:AbstractFloat}
    n = length(resid)
    n < 3 && throw(ArgumentError("Need at least 3 observations"))
    _validate_data(resid, "resid")

    sr = maximum(abs, resid)
    dw = if sr <= floatmin(T)
        T(2.0)
    else
        rs = resid ./ sr
        num = sum((rs[t] - rs[t-1])^2 for t in 2:n)
        den = sum(abs2, rs)
        den > zero(T) ? num / den : T(2.0)
    end

    # Approximate p-value using normal approximation
    # E[DW] ≈ 2, Var[DW] ≈ 4/n for large n
    z = (dw - T(2.0)) / sqrt(T(4.0) / n)
    pval = T(2 * ccdf(Normal(), abs(z)))  # two-sided

    DurbinWatsonResult{T}(dw, pval, n)
end

# Non-Float64 fallback
test_durbin_watson(resid::AbstractVector{<:Real}) = test_durbin_watson(Float64.(resid))
