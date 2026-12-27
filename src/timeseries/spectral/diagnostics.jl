# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Spectral diagnostic tests:
- Fisher's test for periodicity (Fisher 1929)
- Bartlett's white-noise test (Bartlett 1955)
- Band power computation

References:
- Fisher, R. A. (1929). "Tests of significance in harmonic analysis."
- Bartlett, M. S. (1955). An Introduction to Stochastic Processes.
"""

# =============================================================================
# Result Types
# =============================================================================

"""
    FisherTestResult{T} <: StatsAPI.HypothesisTest

Result from Fisher's test for periodicity (hidden periodicities in data).

# Fields
- `statistic::T` — Fisher's g statistic (max periodogram / sum)
- `pvalue::T` — p-value
- `peak_freq::T` — frequency with maximum periodogram value
- `nobs::Int` — number of observations
"""
struct FisherTestResult{T<:AbstractFloat} <: StatsAPI.HypothesisTest
    statistic::T
    pvalue::T
    peak_freq::T
    nobs::Int
end

"""
    BartlettWhiteNoiseResult{T} <: StatsAPI.HypothesisTest

Result from Bartlett's cumulative periodogram test for white noise.

# Fields
- `statistic::T` — Kolmogorov-Smirnov statistic (max deviation from uniform)
- `pvalue::T` — approximate p-value
- `nobs::Int` — number of observations
"""
struct BartlettWhiteNoiseResult{T<:AbstractFloat} <: StatsAPI.HypothesisTest
    statistic::T
    pvalue::T
    nobs::Int
end

# StatsAPI interface
StatsAPI.nobs(r::FisherTestResult) = r.nobs
StatsAPI.nobs(r::BartlettWhiteNoiseResult) = r.nobs
StatsAPI.pvalue(r::FisherTestResult) = r.pvalue
StatsAPI.pvalue(r::BartlettWhiteNoiseResult) = r.pvalue

# =============================================================================
# Fisher's Test for Periodicity
# =============================================================================

"""
    test_fisher(y::AbstractVector) -> FisherTestResult

Fisher's exact test for hidden periodicities.

Tests H₀: y is white noise (no dominant frequency) against H₁: there exists
a periodic component. The test statistic is g = max(I(ωⱼ)) / Σ I(ωⱼ).

# Arguments
- `y` — time series vector

# Returns
`FisherTestResult` with test statistic and p-value.
"""
function test_fisher(y::AbstractVector{T}) where {T<:AbstractFloat}
    _validate_data(y, "y")
    n = length(y)
    n < 4 && throw(ArgumentError("Need at least 4 observations"))

    yd = y .- mean(y)
    ymax = maximum(abs, yd)
    y_level = max(maximum(abs, y), floatmin(T))
    ymax <= T(10) * eps(T) * y_level && return FisherTestResult{T}(zero(T), one(T), zero(T), n)
    Y = FFTW.fft(yd ./ ymax)

    # Use Fourier frequencies (exclude DC and Nyquist for odd n)
    m = div(n - 1, 2)
    m < 1 && throw(ArgumentError("Series too short for Fisher's test"))

    I = zeros(T, m)
    for j in 1:m
        I[j] = abs2(Y[j + 1]) / n  # normalized periodogram at freq 2πj/n
    end

    total = sum(I)
    total <= floatmin(T) && return FisherTestResult{T}(zero(T), one(T), zero(T), n)

    g = maximum(I) / total
    peak_idx = argmax(I)
    peak_freq = T(2π * peak_idx / n)

    # Fisher's exact p-value: P(g > x) = Σ_{k=1}^{⌊1/x⌋} (-1)^{k+1} C(m,k) (1-kx)^{m-1}.
    # Compute g and (1 - k*g) directly in high-precision BigFloat BEFORE subtracting
    # so Float64/Float32 cancellation never amplifies through C(m,k) (EMP-024).
    prec = max(256, 2 * m + 64)
    pval_big = setprecision(BigFloat, prec) do
        s_bf = sum(BigFloat, I)
        g_bf = BigFloat(maximum(I)) / s_bf
        kmax = min(m, floor(Int, 1 / g_bf))
        acc = BigFloat(0)
        binom_k = BigInt(1)
        m_big = BigInt(m)
        for k in 1:kmax
            binom_k = div(binom_k * (m_big - k + 1), k)
            term_base = one(BigFloat) - k * g_bf
            term_base <= 0 && continue
            sgn = isodd(k) ? BigFloat(1) : BigFloat(-1)
            acc += sgn * BigFloat(binom_k) * term_base^(m - 1)
        end
        acc
    end
    pval = clamp(T(pval_big), zero(T), one(T))

    FisherTestResult{T}(g, pval, peak_freq, n)
end

# Non-Float64 fallback
test_fisher(y::AbstractVector{<:Real}) = test_fisher(Float64.(y))

# =============================================================================
# Bartlett's White Noise Test
# =============================================================================

"""Kolmogorov distribution survival function `P(sup |B(t)| > z)` via Jacobi-theta dual series."""
function _ks_survival(z::T) where {T<:AbstractFloat}
    z <= zero(T) && return one(T)
    if z < T(1.18)
        c = T(π)^2 / (T(8) * z^2)
        s = zero(T)
        for k in 1:100
            term = exp(-T((2k - 1)^2) * c)
            s += term
            term < eps(T) * max(s, one(T)) && break
        end
        p_cdf = sqrt(T(2π)) / z * s
        return clamp(one(T) - p_cdf, zero(T), one(T))
    else
        pval = zero(T)
        for k in 1:100
            term = T(2) * (isodd(k) ? one(T) : -one(T)) * exp(-T(2) * T(k^2) * z^2)
            pval += term
            abs(term) < T(1e-14) && break
        end
        return clamp(pval, zero(T), one(T))
    end
end

"""
    test_bartlett_white_noise(y::AbstractVector) -> BartlettWhiteNoiseResult

Bartlett's cumulative periodogram test for white noise.

Under H₀ (white noise), the cumulative normalized periodogram should follow
a uniform distribution. The KS statistic measures the maximum deviation.

# Arguments
- `y` — time series vector

# Returns
`BartlettWhiteNoiseResult` with KS statistic and p-value.
"""
function test_bartlett_white_noise(y::AbstractVector{T}) where {T<:AbstractFloat}
    _validate_data(y, "y")
    n = length(y)
    n < 4 && throw(ArgumentError("Need at least 4 observations"))

    yd = y .- mean(y)
    ymax = maximum(abs, yd)
    y_level = max(maximum(abs, y), floatmin(T))
    ymax <= T(10) * eps(T) * y_level && return BartlettWhiteNoiseResult{T}(zero(T), one(T), n)
    Y = FFTW.fft(yd ./ ymax)

    m = div(n - 1, 2)
    m < 1 && throw(ArgumentError("Series too short for Bartlett's test"))

    I = zeros(T, m)
    for j in 1:m
        I[j] = abs2(Y[j + 1]) / n
    end

    total = sum(I)
    total <= floatmin(T) && return BartlettWhiteNoiseResult{T}(zero(T), one(T), n)

    # With a single Fourier frequency (m == 1, e.g. n == 4), cum_I[1] == 1 deterministically
    if m == 1
        return BartlettWhiteNoiseResult{T}(zero(T), one(T), n)
    end

    # Cumulative periodogram: cum_I[1:(m-1)] are order statistics of q = m - 1 Uniform(0, 1)
    # draws under H₀ (Durbin 1969; Priestley 1981 §6.2.6).
    cum_I = cumsum(I) ./ total
    q = m - 1
    ks = zero(T)
    @inbounds for j in 1:q
        u = cum_I[j]
        d_j = max(abs(u - T(j) / T(q)), abs(u - T(j - 1) / T(q)))
        d_j > ks && (ks = d_j)
    end

    # Stephens (1970) finite-sample KS calibration
    sqrt_q = sqrt(T(q))
    z = (sqrt_q + T(0.12) + T(0.11) / sqrt_q) * ks
    pval = _ks_survival(z)

    BartlettWhiteNoiseResult{T}(ks, pval, n)
end

# Non-Float64 fallback
test_bartlett_white_noise(y::AbstractVector{<:Real}) = test_bartlett_white_noise(Float64.(y))

# =============================================================================
# Band Power
# =============================================================================

"""
    band_power(result::SpectralDensityResult, f_low::Real, f_high::Real) -> Real

Compute the power (integrated spectral density) in frequency band [f_low, f_high].

Frequencies are in radians ∈ [0, π].

# Arguments
- `result` — a `SpectralDensityResult` from `periodogram` or `spectral_density`
- `f_low` — lower frequency bound (radians)
- `f_high` — upper frequency bound (radians)

# Returns
Integrated spectral density in the specified band.
"""
function band_power(result::SpectralDensityResult{T}, f_low::Real, f_high::Real) where {T<:AbstractFloat}
    fl, fh = T(f_low), T(f_high)
    fl < zero(T) && throw(ArgumentError("f_low must be ≥ 0, got $f_low"))
    fh > T(π) + T(1e-12) && throw(ArgumentError("f_high must be ≤ π, got $f_high"))
    fh = min(fh, T(π))
    fl >= fh && throw(ArgumentError("f_low must be < f_high"))

    freq = result.freq
    density = result.density

    # Trapezoidal integration of the two-sided spectral density on [f_low, f_high] ⊂ [0, π].
    # By symmetry f(-ω) = f(ω), variance in [f_low, f_high] is 2 ∫_{f_low}^{f_high} f(ω) dω
    # so band_power(periodogram(y), 0, π) == var(y; corrected=false) by Parseval's theorem.
    power = zero(T)
    for k in 2:length(freq)
        f1, f2 = freq[k-1], freq[k]
        # Check overlap with [fl, fh]
        f1 >= fh && break
        f2 <= fl && continue

        # Clip to band
        a = max(f1, fl)
        b = min(f2, fh)
        # Linear interpolation for density at a and b
        frac_a = (a - f1) / (f2 - f1)
        frac_b = (b - f1) / (f2 - f1)
        d_a = density[k-1] + frac_a * (density[k] - density[k-1])
        d_b = density[k-1] + frac_b * (density[k] - density[k-1])
        power += (d_a + d_b) / 2 * (b - a)
    end
    # For odd-length FFT grids, freq[end] = (n-1)π/n < π; extend the last bin across its
    # upper half-bin [freq[end], π] so Parseval's identity holds exactly for odd n as well.
    if !isempty(freq) && fh > freq[end]
        a = max(freq[end], fl)
        if fh > a
            power += density[end] * (fh - a)
        end
    end
    return T(2) * power
end
