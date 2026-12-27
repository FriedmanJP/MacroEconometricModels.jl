# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Spectral density estimation: raw periodogram, Welch's method, kernel-smoothed
periodogram, and AR-based parametric estimation.

References:
- Welch, P. D. (1967). "The use of fast Fourier transform for the estimation of power spectra."
- Brillinger, D. R. (1981). Time Series: Data Analysis and Theory.
- Priestley, M. B. (1981). Spectral Analysis and Time Series.
"""

# =============================================================================
# Raw Periodogram
# =============================================================================

"""
    periodogram(y::AbstractVector; window::Symbol=:rectangular, conf_level::Real=DEFAULT_CI_MACRO) -> SpectralDensityResult
    periodogram(d::TimeSeriesData; var=nothing, kwargs...) -> SpectralDensityResult

Compute the raw periodogram of `y`.

# Arguments
- `y::AbstractVector` — time series vector (or `d::TimeSeriesData`)

# Keyword Arguments
- `window::Symbol=:rectangular` — data window/taper (see `_spectral_window`)
- `conf_level::Real=DEFAULT_CI_MACRO` — confidence level for chi-squared CI (default `0.68`)
- `var=nothing` — variable name or index to extract when `d` is a `TimeSeriesData`

# Returns
`SpectralDensityResult` with frequency grid, density, and confidence bounds.
"""
function periodogram(y::AbstractVector{T}; window::Symbol=:rectangular,
                     conf_level::Real=DEFAULT_CI_MACRO) where {T<:AbstractFloat}
    _validate_data(y, "y")
    lv = _validate_conf_level(conf_level)
    n = length(y)
    n < 4 && throw(ArgumentError("Need at least 4 observations, got $n"))

    # Demean and apply window
    yd = y .- mean(y)
    w = T.(_spectral_window(n, window))
    yw = yd .* w
    U = sum(w .^ 2) / n  # window energy normalization

    # FFT
    Y = FFTW.fft(yw)
    n_freq = div(n, 2) + 1
    freq = T[2π * (k - 1) / n for k in 1:n_freq]

    # Periodogram: |Y(f)|^2 / (2π n U)
    density = zeros(T, n_freq)
    scale = T(2π) * n * U
    for k in 1:n_freq
        density[k] = abs2(Y[k]) / scale
    end

    # Chi-squared CI (periodogram has chi2(2) / 2 distribution)
    alpha = T(1 - lv)
    nu = T(2.0)  # degrees of freedom per frequency
    ci_lower = density .* (nu / T(quantile(Chisq(nu), 1 - alpha / 2)))
    ci_upper = density .* (nu / T(quantile(Chisq(nu), alpha / 2)))

    bw = T(2π / n)  # raw bandwidth

    SpectralDensityResult{T}(freq, density, ci_lower, ci_upper, :periodogram, bw, n)
end

# Non-Float64 fallback
periodogram(y::AbstractVector{<:Real}; kwargs...) = periodogram(Float64.(y); kwargs...)

# =============================================================================
# Spectral Density (multi-method dispatcher)
# =============================================================================

"""
    spectral_density(y::AbstractVector; method::Symbol=:welch, kwargs...) -> SpectralDensityResult
    spectral_density(d::Union{TimeSeriesData,PanelData}; var=nothing, kwargs...)

Estimate the spectral density of `y`.

# Keyword Arguments
- `method::Symbol=:welch` — estimator: `:welch` (Welch's averaged modified periodogram, default),
  `:smoothed` (kernel-smoothed periodogram with Daniell kernel), or `:ar` (AR parametric spectrum via Burg's method)
- `var=nothing` — variable name or index to extract when calling on `TimeSeriesData` or `PanelData`
- `window::Symbol` — data window (`:hann` default for `:welch`, `:rectangular` default for `:smoothed`)
- `conf_level::Real=DEFAULT_CI_MACRO` — confidence level (default `0.68`)
- `segment_length::Int=0` — segment length for `:welch` (`0` uses `clamp(round(Int, 2 * n^(2/3)), min(16, n), max(min(16, n), n ÷ 2))`)
- `overlap::Real=0.5` — fraction overlap in `[0, 1)` for `:welch`
- `bandwidth::Int=0` — kernel half-width for `:smoothed` (`0` uses `⌊√n⌋`)
- `order::Int=0` — AR order for `:ar` (`0` uses AIC selection)
- `n_freq::Int=256` — number of frequency grid points for `:ar`
"""
function spectral_density(y::AbstractVector{T}; method::Symbol=:welch,
                          kwargs...) where {T<:AbstractFloat}
    _validate_data(y, "y")
    method in (:welch, :smoothed, :ar) ||
        throw(ArgumentError("method must be :welch, :smoothed, or :ar"))

    if method == :welch
        return _spectral_welch(y; kwargs...)
    elseif method == :smoothed
        return _spectral_smoothed(y; kwargs...)
    else
        return _spectral_ar(y; kwargs...)
    end
end

# Non-Float64 fallback
spectral_density(y::AbstractVector{<:Real}; kwargs...) = spectral_density(Float64.(y); kwargs...)

# =============================================================================
# Welch's Method
# =============================================================================

function _spectral_welch(y::AbstractVector{T};
                         window::Symbol=:hann, conf_level::Real=DEFAULT_CI_MACRO,
                         segment_length::Int=0, overlap::Real=0.5) where {T<:AbstractFloat}
    lv = _validate_conf_level(conf_level)
    n = length(y)
    n < 4 && throw(ArgumentError("Need at least 4 observations"))
    (zero(T) <= T(overlap) < one(T)) ||
        throw(ArgumentError("overlap must be in [0, 1), got $overlap"))

    segment_length < 0 && throw(ArgumentError("segment_length must be non-negative, got $segment_length"))
    # Consistent sublinear segment length so both bias and variance vanish as n -> ∞ (EMP-030).
    seg_len = segment_length > 0 ? segment_length :
              clamp(round(Int, 2 * n^(2 / 3)), min(16, n), max(min(16, n), n ÷ 2))
    seg_len = min(seg_len, n)
    step = max(1, round(Int, seg_len * (1 - overlap)))

    # Window
    w = T.(_spectral_window(seg_len, window))
    U = sum(w .^ 2) / seg_len
    U <= floatmin(T) && throw(ArgumentError(
        "window :$window has zero energy at segment_length=$seg_len; increase segment_length (≥ 4) or use :rectangular"))

    n_freq = div(seg_len, 2) + 1
    freq = T[2π * (k - 1) / seg_len for k in 1:n_freq]
    density_sum = zeros(T, n_freq)
    n_segments = 0

    # Demean entire series
    yd = y .- mean(y)

    # Process segments
    start = 1
    while start + seg_len - 1 <= n
        seg = yd[start:(start + seg_len - 1)] .* w
        Y = FFTW.fft(seg)
        scale = T(2π) * seg_len * U
        for k in 1:n_freq
            density_sum[k] += abs2(Y[k]) / scale
        end
        n_segments += 1
        start += step
    end

    n_segments == 0 && throw(ArgumentError("No complete segments; reduce segment_length"))
    density = density_sum ./ n_segments

    # Welch (1967) / Percival & Walden (1993) overlap-adjusted equivalent DOF
    w_energy = sum(abs2, w)
    overlap_sum = zero(T)
    for m_off in 1:(n_segments - 1)
        shift = m_off * step
        shift >= seg_len && break
        c_m = zero(T)
        @inbounds for t in 1:(seg_len - shift)
            c_m += w[t] * w[t + shift]
        end
        c_m /= w_energy
        overlap_sum += (one(T) - T(m_off) / T(n_segments)) * c_m^2
    end
    nu = max(T(2), T(2 * n_segments) / (one(T) + T(2) * overlap_sum))
    alpha = T(1 - lv)
    ci_lower = density .* (nu / T(quantile(Chisq(nu), 1 - alpha / 2)))
    ci_upper = density .* (nu / T(quantile(Chisq(nu), alpha / 2)))

    # Effective equivalent noise bandwidth of the tapered segment (radians, strictly ≤ π)
    bw = min(T(π), T(2π) * w_energy / max(sum(w)^2, eps(T)))

    SpectralDensityResult{T}(freq, density, ci_lower, ci_upper, :welch, bw, n)
end

# =============================================================================
# Kernel-Smoothed Periodogram
# =============================================================================

function _spectral_smoothed(y::AbstractVector{T};
                            window::Symbol=:rectangular, conf_level::Real=DEFAULT_CI_MACRO,
                            bandwidth::Int=0) where {T<:AbstractFloat}
    lv = _validate_conf_level(conf_level)
    n = length(y)
    n < 4 && throw(ArgumentError("Need at least 4 observations"))

    # Raw periodogram
    yd = y .- mean(y)
    w = T.(_spectral_window(n, window))
    yw = yd .* w
    U = sum(w .^ 2) / n

    Y = FFTW.fft(yw)
    n_freq = div(n, 2) + 1
    freq = T[2π * (k - 1) / n for k in 1:n_freq]

    raw = zeros(T, n_freq)
    scale = T(2π) * n * U
    for k in 1:n_freq
        raw[k] = abs2(Y[k]) / scale
    end

    # Daniell kernel smoothing excluding the demeaned zero DC ordinate raw[1] == 0,
    # with Satterthwaite exact boundary DOF (accounting for Nyquist d = 1 when n is even, EMP-032).
    m = bandwidth > 0 ? bandwidth : max(1, round(Int, sqrt(n)))
    m = min(m, n_freq - 1)

    density = zeros(T, n_freq)
    nu_vec = zeros(T, n_freq)
    even_n = iseven(n)
    for k in 1:n_freq
        lo = max(2, k - m)
        hi = min(n_freq, k + m)
        s = zero(T)
        inv_d_sum = zero(T)
        cnt = hi - lo + 1
        for j in lo:hi
            s += raw[j]
            dj = (even_n && j == n_freq) ? one(T) : T(2)
            inv_d_sum += inv(dj)
        end
        density[k] = s / cnt
        nu_vec[k] = T(cnt)^2 / inv_d_sum
    end

    # Equivalent chi-squared CI using exact per-frequency active-weight DOF
    alpha = T(1 - lv)
    ci_lower = Vector{T}(undef, n_freq)
    ci_upper = Vector{T}(undef, n_freq)
    for k in 1:n_freq
        nu_k = nu_vec[k]
        ci_lower[k] = density[k] * (nu_k / T(quantile(Chisq(nu_k), 1 - alpha / 2)))
        ci_upper[k] = density[k] * (nu_k / T(quantile(Chisq(nu_k), alpha / 2)))
    end

    bw = T(2π * (2 * m + 1) / n)

    SpectralDensityResult{T}(freq, density, ci_lower, ci_upper, :smoothed, bw, n)
end

# =============================================================================
# AR Parametric Spectrum (Burg)
# =============================================================================

"""Select AR order by AIC from Burg estimates."""
function _select_ar_order_aic(y::AbstractVector{T}; max_order::Int=0) where {T<:AbstractFloat}
    n = length(y)
    pmax = max_order > 0 ? max_order : min(round(Int, 10 * log10(n)), n ÷ 3)
    pmax = max(1, pmax)

    best_aic = T(Inf)
    best_p = 1

    yd = y .- mean(y)

    for p in 1:pmax
        a, sigma2 = _burg_coefficients(yd, p)
        sigma2 <= zero(T) && continue
        aic_val = n * log(sigma2) + 2 * p
        if aic_val < best_aic
            best_aic = aic_val
            best_p = p
        end
    end
    best_p
end

"""Burg's method for AR coefficient estimation."""
function _burg_coefficients(y::AbstractVector{T}, p::Int) where {T<:AbstractFloat}
    n = length(y)
    p >= n && throw(ArgumentError("AR order p=$p must be < n=$n"))

    # Initialize forward/backward prediction errors
    ef = copy(y)
    eb = copy(y)
    a = zeros(T, p)
    sum_y2 = sum(abs2, y)
    sigma2 = sum_y2 / n
    den_floor = max(floatmin(T), eps(T)^2 * sum_y2)

    for k in 1:p
        # Reflection coefficient
        num = zero(T)
        den = zero(T)
        for t in (k+1):n
            num += ef[t] * eb[t-1]
            den += ef[t]^2 + eb[t-1]^2
        end
        den <= den_floor && break
        rc = -T(2) * num / den

        # Update AR coefficients
        a_new = zeros(T, p)
        a_new[k] = rc
        for j in 1:(k-1)
            a_new[j] = a[j] + rc * a[k-j]
        end
        a .= a_new

        # Update prediction errors
        sigma2 *= (1 - rc^2)

        ef_old = copy(ef)
        eb_old = copy(eb)
        @inbounds for t in (k+1):n
            ef[t] = ef_old[t] + rc * eb_old[t-1]
            eb[t] = eb_old[t-1] + rc * ef_old[t]
        end
    end

    a, sigma2
end

function _spectral_ar(y::AbstractVector{T};
                      conf_level::Real=DEFAULT_CI_MACRO, order::Int=0,
                      n_freq::Int=256) where {T<:AbstractFloat}
    lv = _validate_conf_level(conf_level)
    n = length(y)
    n < 4 && throw(ArgumentError("Need at least 4 observations"))
    n_freq >= 1 || throw(ArgumentError("n_freq must be ≥ 1, got $n_freq"))

    yd = y .- mean(y)
    p = order > 0 ? order : _select_ar_order_aic(yd)
    a, sigma2 = _burg_coefficients(yd, p)

    freq = n_freq == 1 ? T[zero(T)] : T[π * (k - 1) / (n_freq - 1) for k in 1:n_freq]
    density = zeros(T, n_freq)

    for k in 1:n_freq
        z = exp(-im * freq[k])
        denom = one(Complex{T})
        zp = one(Complex{T})
        for j in 1:p
            zp *= z
            denom += a[j] * zp
        end
        density[k] = sigma2 / (T(2π) * abs2(denom))
    end

    # AR spectrum CI (Berk 1974 Thm. 6; Priestley 1981 §7.8: Var(f̂) ≈ (2p/n) f² ⇒ ν = n/p)
    nu = max(T(2), T(n) / T(p))
    alpha = T(1 - lv)
    ci_lower = density .* (nu / T(quantile(Chisq(nu), 1 - alpha / 2)))
    ci_upper = density .* (nu / T(quantile(Chisq(nu), alpha / 2)))

    bw = T(2π * p / n)

    SpectralDensityResult{T}(freq, density, ci_lower, ci_upper, :ar, bw, n)
end
