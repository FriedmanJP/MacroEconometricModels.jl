# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Cross-spectral analysis: cross-spectrum, coherence, phase, and gain
between two time series.

References:
- Brillinger, D. R. (1981). Time Series: Data Analysis and Theory.
- Priestley, M. B. (1981). Spectral Analysis and Time Series.
- Hamilton, J. D. (1994). Time Series Analysis, Chapter 10.
"""

# =============================================================================
# Cross-Spectrum
# =============================================================================

"""
    cross_spectrum(x::AbstractVector, y::AbstractVector;
                   window::Symbol=:hann, segment_length::Int=0,
                   overlap::Real=0.5) -> CrossSpectrumResult
    cross_spectrum(d1::TimeSeriesData, d2::TimeSeriesData;
                   var1=nothing, var2=nothing, kwargs...) -> CrossSpectrumResult

Estimate the cross-spectral density between `x` and `y` using Welch's method.

# Arguments
- `x`, `y` — time series vectors of equal length (or `TimeSeriesData` objects `d1`, `d2`)

# Keyword Arguments
- `window::Symbol=:hann` — data window/taper
- `segment_length::Int=0` — segment length (`0` uses `clamp(round(Int, 2 * n^(2/3)), min(16, n), max(min(16, n), n ÷ 2))`)
- `overlap::Real=0.5` — fraction overlap between consecutive segments in `[0, 1)`
- `var1=nothing`, `var2=nothing` — variable names or indices to extract from `d1` and `d2` when passing `TimeSeriesData`

# Returns
`CrossSpectrumResult` with co-spectrum, quadrature spectrum, coherence, phase, and gain.
"""
function cross_spectrum(x::AbstractVector{T}, y::AbstractVector{T};
                        window::Symbol=:hann, segment_length::Int=0,
                        overlap::Real=0.5) where {T<:AbstractFloat}
    n = length(x)
    n == length(y) || throw(DimensionMismatch("x and y must have the same length"))
    _validate_data(x, "x")
    _validate_data(y, "y")
    n < 4 && throw(ArgumentError("Need at least 4 observations"))
    (zero(T) <= T(overlap) < one(T)) ||
        throw(ArgumentError("overlap must be in [0, 1), got $overlap"))

    segment_length < 0 && throw(ArgumentError("segment_length must be non-negative, got $segment_length"))
    seg_len = segment_length > 0 ? segment_length :
              clamp(round(Int, 2 * n^(2 / 3)), min(16, n), max(min(16, n), n ÷ 2))
    seg_len = min(seg_len, n)
    step = max(1, round(Int, seg_len * (1 - overlap)))

    w = T.(_spectral_window(seg_len, window))
    U = sum(w .^ 2) / seg_len
    U <= floatmin(T) && throw(ArgumentError(
        "window :$window has zero energy at segment_length=$seg_len; increase segment_length (≥ 4) or use :rectangular"))

    n_freq = div(seg_len, 2) + 1
    freq = T[2π * (k - 1) / seg_len for k in 1:n_freq]

    xd = x .- mean(x)
    yd = y .- mean(y)
    xmax = maximum(abs, xd)
    ymax = maximum(abs, yd)
    x_level = max(maximum(abs, x), floatmin(T))
    y_level = max(maximum(abs, y), floatmin(T))
    if xmax <= T(10) * eps(T) * x_level || ymax <= T(10) * eps(T) * y_level
        z = zeros(T, n_freq)
        return CrossSpectrumResult{T}(freq, copy(z), copy(z), copy(z), copy(z), z, n)
    end
    # Prescale normalized series so coherence, gain, and phase are scale-invariant (EMP-025).
    xs = xd ./ xmax
    ys = yd ./ ymax

    # Accumulators for normalized auto- and cross-spectra
    Sxx = zeros(T, n_freq)
    Syy = zeros(T, n_freq)
    Sxy_re = zeros(T, n_freq)
    Sxy_im = zeros(T, n_freq)
    n_segments = 0

    start = 1
    while start + seg_len - 1 <= n
        xseg = xs[start:(start + seg_len - 1)] .* w
        yseg = ys[start:(start + seg_len - 1)] .* w

        Xf = FFTW.fft(xseg)
        Yf = FFTW.fft(yseg)

        scale = T(2π) * seg_len * U
        for k in 1:n_freq
            Sxx[k] += abs2(Xf[k]) / scale
            Syy[k] += abs2(Yf[k]) / scale
            cxy = Xf[k] * conj(Yf[k]) / scale
            Sxy_re[k] += real(cxy)
            Sxy_im[k] += imag(cxy)
        end
        n_segments += 1
        start += step
    end

    n_segments == 0 && throw(ArgumentError("No complete segments; reduce segment_length"))
    n_segments == 1 && @warn "Squared coherence is identically 1 with a single segment (no " *
        "averaging over segments); reduce segment_length or increase overlap for a meaningful estimate."

    # Average
    Sxx ./= n_segments
    Syy ./= n_segments
    Sxy_re ./= n_segments
    Sxy_im ./= n_segments

    # Co-spectrum (real part) and quadrature spectrum (negative imaginary part) in original units
    xy_scale = xmax * ymax
    co_spectrum = Sxy_re .* xy_scale
    quad_spectrum = (-Sxy_im) .* xy_scale

    # Squared coherence: |Sxy|^2 / (Sxx * Syy) using scale-relative floors (EMP-025)
    sxx_floor = max(floatmin(T), eps(T)^2 * maximum(Sxx))
    syy_floor = max(floatmin(T), eps(T)^2 * maximum(Syy))
    denom_floor = max(floatmin(T), sxx_floor * syy_floor)
    gain_scale = ymax / xmax

    coh = zeros(T, n_freq)
    phase_vals = zeros(T, n_freq)
    gain_vals = zeros(T, n_freq)

    for k in 1:n_freq
        sxy2 = Sxy_re[k]^2 + Sxy_im[k]^2
        denom = Sxx[k] * Syy[k]
        coh[k] = denom > denom_floor ? sxy2 / denom : zero(T)
        coh[k] = clamp(coh[k], zero(T), one(T))

        # Phase: atan2(quad, co)
        phase_vals[k] = atan(quad_spectrum[k], co_spectrum[k])

        # Gain: |Sxy| / Sxx in original units
        gain_vals[k] = Sxx[k] > sxx_floor ? gain_scale * (sqrt(sxy2) / Sxx[k]) : zero(T)
    end

    CrossSpectrumResult{T}(freq, co_spectrum, quad_spectrum, coh, phase_vals, gain_vals, n)
end

# Non-Float64 fallbacks
cross_spectrum(x::AbstractVector{<:Real}, y::AbstractVector{<:Real}; kwargs...) =
    cross_spectrum(Float64.(x), Float64.(y); kwargs...)
cross_spectrum(x::AbstractVector{T}, y::AbstractVector{S}; kwargs...) where {T<:AbstractFloat, S<:AbstractFloat} =
    cross_spectrum(promote(x, y)...; kwargs...)
cross_spectrum(x::AbstractVector{T}, y::AbstractVector{<:Integer}; kwargs...) where {T<:AbstractFloat} =
    cross_spectrum(x, T.(y); kwargs...)
cross_spectrum(x::AbstractVector{<:Integer}, y::AbstractVector{T}; kwargs...) where {T<:AbstractFloat} =
    cross_spectrum(T.(x), y; kwargs...)

# =============================================================================
# Convenience Extractors
# =============================================================================

"""
    coherence(x::AbstractVector, y::AbstractVector; kwargs...) -> Tuple{Vector, Vector}
    coherence(d1::TimeSeriesData, d2::TimeSeriesData; var1=nothing, var2=nothing, kwargs...) -> Tuple{Vector, Vector}

Compute squared magnitude coherence ``|S_{xy}(\\omega)|^2 / (S_{xx}(\\omega) S_{yy}(\\omega))``
between two series `x` and `y` via [`cross_spectrum`](@ref).

# Arguments
- `x`, `y`: Time series vectors of equal length (or `TimeSeriesData` objects `d1`, `d2`).

# Keyword Arguments
- `var1=nothing`, `var2=nothing`: Variable names or indices when calling on `TimeSeriesData`.
- `kwargs...`: Forwarded to [`cross_spectrum`](@ref) (`window`, `segment_length`, `overlap`).

# Returns
- `(freq, coherence)::Tuple{Vector,Vector}`: Angular frequency grid in `[0, π]` and squared coherence values in `[0, 1]`.

# See Also
[`cross_spectrum`](@ref), [`phase`](@ref), [`gain`](@ref)
"""
function coherence(x::AbstractVector, y::AbstractVector; kwargs...)
    cs = cross_spectrum(x, y; kwargs...)
    (cs.freq, cs.coherence)
end

"""
    phase(x::AbstractVector, y::AbstractVector; kwargs...) -> Tuple{Vector, Vector}

Compute the phase spectrum ``\\operatorname{atan2}(Q_{xy}(\\omega), C_{xy}(\\omega))``
between two series `x` and `y` via [`cross_spectrum`](@ref).

# Arguments
- `x::AbstractVector`, `y::AbstractVector`: Time series vectors of equal length.

# Keyword Arguments
- `kwargs...`: Forwarded to [`cross_spectrum`](@ref) (`window`, `segment_length`, `overlap`).

# Returns
- `(freq, phase)::Tuple{Vector,Vector}`: Angular frequency grid in `[0, π]` and phase angle in radians.

# See Also
[`cross_spectrum`](@ref), [`coherence`](@ref), [`gain`](@ref)
"""
function phase(x::AbstractVector, y::AbstractVector; kwargs...)
    cs = cross_spectrum(x, y; kwargs...)
    (cs.freq, cs.phase)
end

"""
    gain(x::AbstractVector, y::AbstractVector; kwargs...) -> Tuple{Vector, Vector}

Compute the frequency-domain gain (amplitude ratio) ``|S_{xy}(\\omega)| / S_{xx}(\\omega)``
from `x` to `y` via [`cross_spectrum`](@ref).

# Arguments
- `x::AbstractVector`, `y::AbstractVector`: Time series vectors of equal length.

# Keyword Arguments
- `kwargs...`: Forwarded to [`cross_spectrum`](@ref) (`window`, `segment_length`, `overlap`).

# Returns
- `(freq, gain)::Tuple{Vector,Vector}`: Angular frequency grid in `[0, π]` and non-negative gain values.

# See Also
[`cross_spectrum`](@ref), [`coherence`](@ref), [`phase`](@ref)
"""
function gain(x::AbstractVector, y::AbstractVector; kwargs...)
    cs = cross_spectrum(x, y; kwargs...)
    (cs.freq, cs.gain)
end
