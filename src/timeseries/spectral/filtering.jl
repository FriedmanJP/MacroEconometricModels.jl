# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Frequency-domain filtering and transfer function analysis.

Implements:
- `ideal_bandpass(y, f_low, f_high)` — ideal bandpass filter via FFT
- `transfer_function(filter; n_freq)` — frequency response of HP, BK, Hamilton filters

References:
- Baxter, M. & King, R. G. (1999). "Measuring Business Cycles."
- Hodrick, R. J. & Prescott, E. C. (1997). "Postwar U.S. Business Cycles."
"""

# =============================================================================
# Ideal Bandpass Filter
# =============================================================================

"""
    filter_bandpass(y::AbstractVector, f_low::Real, f_high::Real) -> BandpassFilterResult{T}

Apply an ideal (brick-wall) bandpass filter in the frequency domain.

Retains frequency components with `f_low ≤ f ≤ f_high` (radians, `f ∈ [0, π]`)
and zeroes everything else. Implements via FFT → zero outside band → IFFT.

# Arguments
- `y` — time series vector
- `f_low` — lower cutoff frequency (radians)
- `f_high` — upper cutoff frequency (radians)

# Keyword Arguments
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Returns
[`BandpassFilterResult{T}`](@ref) with `.cycle` (bandpass-filtered series) and
`.trend` (`y - cycle`).

# Examples
```julia
# Extract business-cycle frequencies (6-32 quarters)
res = filter_bandpass(gdp, 2π/32, 2π/6)
y_bc = res.cycle
```
"""
function filter_bandpass(y::AbstractVector{T}, f_low::Real, f_high::Real;
                         dates::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    _validate_data(y, "y")
    n = length(y)
    n < 4 && throw(ArgumentError("Need at least 4 observations"))
    fl, fh = T(f_low), T(f_high)
    (fl < 0 || fh > T(π) || fl >= fh) &&
        throw(ArgumentError("Require 0 ≤ f_low < f_high ≤ π"))
    dts = _coerce_model_dates(dates; len=n)

    yv = Vector{T}(y)
    # Preserve the DC mean component when f_low == 0 (low-pass / full-band, EMP-034).
    yd = fl == zero(T) ? yv : (yv .- mean(yv))
    Y = FFTW.fft(yd)

    # Zero out frequencies outside the band
    for k in 1:n
        # Map FFT index to frequency in [0, 2π)
        freq_k = T(2π) * (k - 1) / n
        # Normalize to [0, π] (use symmetry)
        f = freq_k <= T(π) ? freq_k : T(2π) - freq_k
        if f < fl || f > fh
            Y[k] = zero(Complex{T})
        end
    end

    cyc = Vector{T}(real(FFTW.ifft(Y)))
    trd = yv .- cyc
    BandpassFilterResult{T}(trd, cyc, fl, fh, n, dts)
end

# Non-Float64 fallback
filter_bandpass(y::AbstractVector{<:Real}, f_low::Real, f_high::Real; kwargs...) =
    filter_bandpass(Float64.(y), f_low, f_high; kwargs...)

# Keyword convenience wrapper (used by apply_filter(d, :bandpass; f_low=..., f_high=...))
filter_bandpass(y::AbstractVector; f_low::Real=2π/32, f_high::Real=2π/6,
                dates::Union{Nothing,AbstractVector}=nothing) =
    filter_bandpass(y, f_low, f_high; dates=dates)

# =============================================================================
# Transfer Function Analysis
# =============================================================================

"""
    transfer_function(filter::Symbol; lambda::Real=1600, K::Int=12,
                      h::Int=8, n_freq::Int=256) -> TransferFunctionResult

Compute the frequency response (gain and phase) of a time-series filter.

# Arguments
- `filter::Symbol` — filter type: `:hp`, `:baxter_king`, or `:hamilton`

# Keyword Arguments
- `lambda::Real=1600` — HP filter smoothing parameter (quarterly default)
- `K::Int=12` — Baxter-King half-window length
- `pl::Real=6` — Baxter-King lower business-cycle period bound
- `pu::Real=32` — Baxter-King upper business-cycle period bound
- `h::Int=8` — Hamilton filter horizon
- `n_freq::Int=256` — number of frequency grid points

# Returns
`TransferFunctionResult` with gain and phase at each frequency.

# Examples
```julia
tf = transfer_function(:hp, lambda=1600)
tf.gain   # HP filter gain at each frequency
```
"""
function transfer_function(filter::Symbol; lambda::Real=1600, K::Int=12,
                           pl::Real=6, pu::Real=32, h::Int=8, n_freq::Int=256)
    filter in (:hp, :baxter_king, :hamilton) ||
        throw(ArgumentError("filter must be :hp, :baxter_king, or :hamilton; got :$filter"))
    n_freq >= 2 || throw(ArgumentError("n_freq must be ≥ 2, got $n_freq"))

    T = Float64
    freq = T[π * (k - 1) / (n_freq - 1) for k in 1:n_freq]
    gain_vals = zeros(T, n_freq)
    phase_vals = zeros(T, n_freq)

    if filter == :hp
        lambda > 0 || throw(ArgumentError("lambda must be positive, got $lambda"))
        # HP cyclical (high-pass) gain: G(ω) = 4λ(1-cos ω)² / (1 + 4λ(1-cos ω)²)
        #   = 16λ sin⁴(ω/2) / (1 + 16λ sin⁴(ω/2))
        for k in 1:n_freq
            d = 1 - cos(freq[k])          # = 2 sin²(ω/2)
            gain_vals[k] = 4 * lambda * d^2 / (1 + 4 * lambda * d^2)
        end
        # HP filter has zero phase (symmetric)

    elseif filter == :baxter_king
        K >= 1 || throw(ArgumentError("K must be ≥ 1, got $K"))
        (pl >= 2 && pu > pl) || throw(ArgumentError("Require 2 ≤ pl < pu, got pl=$pl, pu=$pu"))
        # Baxter-King symmetric MA filter gain (default: 6-32 quarter business cycle band)
        f_low = 2π / pu
        f_high = 2π / pl

        # Compute BK filter weights
        bk_weights = zeros(T, 2 * K + 1)
        a0 = (f_high - f_low) / π
        for j in 1:K
            bk_weights[K + 1 + j] = (sin(f_high * j) - sin(f_low * j)) / (π * j)
            bk_weights[K + 1 - j] = bk_weights[K + 1 + j]
        end
        bk_weights[K + 1] = a0

        # Adjust weights to sum to zero (remove level)
        bk_weights .-= mean(bk_weights)

        # Real symmetric filter: frequency response H(ω) = w₀ + 2 Σ w_j cos(ωj) is real (zero phase)
        for k in 1:n_freq
            resp = bk_weights[K + 1]
            for j in 1:K
                resp += 2 * bk_weights[K + 1 + j] * cos(freq[k] * j)
            end
            gain_vals[k] = abs(resp)
            phase_vals[k] = zero(T)
        end

    else  # :hamilton
        h >= 1 || throw(ArgumentError("h must be ≥ 1, got $h"))
        # Hamilton filter: y_t - ŷ_{t|t-h}
        # Transfer function: 1 - e^{-iωh} (simplified for random walk benchmark)
        for k in 1:n_freq
            z = 1.0 - exp(-im * freq[k] * h)
            gain_vals[k] = abs(z)
            phase_vals[k] = angle(z)
        end
    end

    TransferFunctionResult{T}(freq, gain_vals, phase_vals, filter)
end
