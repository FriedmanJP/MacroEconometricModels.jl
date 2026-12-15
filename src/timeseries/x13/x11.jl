# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# X-11 Seasonal Decomposition ported from X-13ARIMA-SEATS

function _x13_resolve_mode(y::AbstractVector{<:Real}, mode::Symbol)
    mode == :auto && return all(x -> x > 0.0, y) ? :multiplicative : :additive
    return mode
end

function _x13_centered_ma_2xs!(y::AbstractVector{<:Real}, s::Int, trend::AbstractVector{<:Real})
    n = length(y); half = s ÷ 2
    for i in 1:half; trend[i] = NaN; end
    for i in (n - half + 1):n; trend[i] = NaN; end
    for t in (half + 1):(n - half)
        total = 0.5 * y[t - half] + 0.5 * y[t + half]
        for j in (-half + 1):(half - 1); total += y[t + j]; end
        trend[t] = total / s
    end
    return trend
end

function _x13_fill_nan_endpoints!(x::AbstractVector{<:Real})
    n = length(x)
    first_valid = findfirst(!isnan, x)
    first_valid === nothing && return x
    for i in 1:(first_valid - 1); x[i] = x[first_valid]; end
    last_valid = findlast(!isnan, x)
    last_valid === nothing && return x
    for i in (last_valid + 1):n; x[i] = x[last_valid]; end
    return x
end

function _x13_compute_si!(y, trend, si, mode)
    for i in eachindex(y)
        if isnan(trend[i]); si[i] = NaN
        elseif mode == :multiplicative; si[i] = trend[i] == 0.0 ? 1.0 : y[i] / trend[i]
        else; si[i] = y[i] - trend[i]; end
    end
    return si
end

function _x13_normalize_seasonal!(seasonal, frequency, mode)
    n = length(seasonal)
    # Use Census centered seasonal moving average (`_x13_seasonal_ma`) when length permits
    if (frequency == 12 && n >= 25) || (frequency == 4 && n >= 9)
        mq = frequency == 4 ? 2 : 0
        ma_c = _x13_seasonal_ma(seasonal, 1, n, mq)
        pad = frequency == 4 ? 2 : 6
        if 2 * pad < n
            for i in 1:pad; ma_c[i] = ma_c[pad + 1]; end
            for i in (n - pad + 1):n; ma_c[i] = ma_c[n - pad]; end
            @inbounds for i in 1:n
                if mode == :multiplicative
                    abs(ma_c[i]) > 1e-12 && (seasonal[i] /= ma_c[i])
                else
                    seasonal[i] -= ma_c[i]
                end
            end
            return seasonal
        end
    end
    nyears = cld(n, frequency)
    for year in 0:(nyears - 1)
        i1 = year * frequency + 1; i2 = min((year + 1) * frequency, n)
        nperiods = i2 - i1 + 1; nperiods < 1 && continue
        if mode == :multiplicative
            avg = mean(@view seasonal[i1:i2])
            avg != 0.0 && (for i in i1:i2; seasonal[i] /= avg; end)
        else
            avg = mean(@view seasonal[i1:i2])
            for i in i1:i2; seasonal[i] -= avg; end
        end
    end
    return seasonal
end

function _x13_compute_seasonal_factors!(si, frequency, seasonal, mode)
    n = length(si); nyears = cld(n, frequency)
    for p in 1:frequency
        vals = Float64[]
        for year in 0:(nyears - 1)
            idx = p + year * frequency
            idx <= n && !isnan(si[idx]) && push!(vals, si[idx])
        end
        factor = isempty(vals) ? (mode == :multiplicative ? 1.0 : 0.0) : mean(vals)
        for year in 0:(nyears - 1)
            idx = p + year * frequency; idx <= n && (seasonal[idx] = factor)
        end
    end
    _x13_normalize_seasonal!(seasonal, frequency, mode)
    return seasonal
end

function _x13_deseasonalize!(y, seasonal, adjusted, mode)
    for i in eachindex(y)
        if mode == :multiplicative
            adjusted[i] = seasonal[i] == 0.0 ? y[i] : y[i] / seasonal[i]
        else; adjusted[i] = y[i] - seasonal[i]; end
    end
    return adjusted
end

function _x13_apply_henderson_filled!(y, hlen, trend)
    _x13_apply_henderson!(y, hlen, trend); _x13_fill_nan_endpoints!(trend)
    return trend
end

function _x13_select_henderson_length(frequency::Int, spec_length::Int)
    spec_length > 0 && return spec_length
    frequency == 4 ? 5 : 13
end

"""Symmetric Census X-11 seasonal moving-average weights (across years for each period)."""
function _x13_seasonal_filter_weights(filter::Symbol)
    if filter == :s3x1
        return Float64[1.0, 1.0, 1.0] ./ 3.0
    elseif filter == :s3x3
        return Float64[1.0, 2.0, 3.0, 2.0, 1.0] ./ 9.0
    elseif filter == :s3x5
        return Float64[1.0, 2.0, 3.0, 3.0, 3.0, 2.0, 1.0] ./ 15.0
    elseif filter == :s3x9
        return Float64[1.0, 2.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 2.0, 1.0] ./ 27.0
    else
        # Default fallback (:s3x5)
        return Float64[1.0, 2.0, 3.0, 3.0, 3.0, 2.0, 1.0] ./ 15.0
    end
end

"""
    _x13_replace_extremes!(si, seasonal, frequency, sigma_lower, sigma_upper, mode)

Census X-11 gradual extreme-value downweighting on the preliminary irregular component
`I = SI / S` (multiplicative) or `I = SI - S` (additive):
- `|z| <= sigma_lower`: weight `w = 1` (untouched)
- `sigma_lower < |z| < sigma_upper`: linear weight `w = (sigma_upper - |z|) / (sigma_upper - sigma_lower)`
- `|z| >= sigma_upper`: weight `w = 0` (replaced by `seasonal`)
"""
function _x13_replace_extremes!(si, seasonal, frequency, sigma_lower, sigma_upper, mode)
    n = length(si)
    n < 3 && return si
    center = mode == :multiplicative ? 1.0 : 0.0
    irr = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        if isnan(si[i]) || isnan(seasonal[i])
            irr[i] = center
        elseif mode == :multiplicative
            irr[i] = abs(seasonal[i]) > 1e-12 ? si[i] / seasonal[i] : 1.0
        else
            irr[i] = si[i] - seasonal[i]
        end
    end
    # 1-pass trimmed std (Census X-11 convention so extreme spikes don't inflate σ)
    σ0 = std(irr)
    σ0 < 1e-12 && return si
    inliers = [v for v in irr if abs(v - center) <= max(sigma_upper, 2.5) * σ0]
    σ = length(inliers) >= 3 ? std(inliers) : σ0
    σ < 1e-12 && (σ = σ0)
    σ < 1e-12 && return si

    lo = min(sigma_lower, sigma_upper)
    hi = max(sigma_lower, sigma_upper)
    span = hi - lo

    @inbounds for i in 1:n
        (isnan(si[i]) || isnan(seasonal[i])) && continue
        z = abs(irr[i] - center) / σ
        if z > lo
            w = (z >= hi || span <= 1e-12) ? 0.0 : (hi - z) / span
            if mode == :multiplicative
                si[i] = seasonal[i] * (1.0 + w * (irr[i] - 1.0))
            else
                si[i] = seasonal[i] + w * (si[i] - seasonal[i])
            end
        end
    end
    return si
end

function _x13_compute_seasonal_factors_ma!(si, frequency, seasonal, mode;
                                           seasonal_filter::Symbol=:s3x5)
    n = length(si); nyears = cld(n, frequency)
    w_sym = seasonal_filter == :stable ? Float64[] : _x13_seasonal_filter_weights(seasonal_filter)
    half = length(w_sym) ÷ 2
    for p in 1:frequency
        indices = Int[]; vals = Float64[]
        for year in 0:(nyears - 1)
            idx = p + year * frequency
            idx <= n && (push!(indices, idx);
                push!(vals, isnan(si[idx]) ? (mode == :multiplicative ? 1.0 : 0.0) : si[idx]))
        end
        nv = length(vals); nv == 0 && continue
        smoothed = similar(vals)
        if seasonal_filter == :stable || nv <= 2
            smoothed .= mean(vals)
        else
            @inbounds for j in 1:nv
                num = 0.0; den = 0.0
                for k in -half:half
                    jj = j + k
                    if 1 <= jj <= nv
                        wk = w_sym[half + 1 + k]
                        num += wk * vals[jj]
                        den += wk
                    end
                end
                smoothed[j] = den > 0.0 ? num / den : vals[j]
            end
        end
        for (j, idx) in enumerate(indices); seasonal[idx] = smoothed[j]; end
    end
    _x13_normalize_seasonal!(seasonal, frequency, mode)
    return seasonal
end

function _x13_x11(y::AbstractVector{<:Real}, frequency::Int, spec::_X13X11Spec;
                  forecasts::Union{Nothing,AbstractVector{<:Real}}=nothing,
                  backcasts::Union{Nothing,AbstractVector{<:Real}}=nothing)
    n_orig = length(y)
    n_back = backcasts === nothing ? 0 : length(backcasts)
    n_fore = forecasts === nothing ? 0 : length(forecasts)
    if n_back > 0 || n_fore > 0
        y_ext = Vector{Float64}(undef, n_back + n_orig + n_fore)
        n_back > 0 && (y_ext[1:n_back] .= backcasts)
        y_ext[(n_back + 1):(n_back + n_orig)] .= y
        n_fore > 0 && (y_ext[(n_back + n_orig + 1):end] .= forecasts)
    else
        y_ext = Float64.(y)
    end
    n = length(y_ext)
    mode = _x13_resolve_mode(y_ext, spec.mode)
    hlen = _x13_select_henderson_length(frequency, spec.henderson_length)
    iseven(hlen) && (hlen += 1); hlen = max(hlen, 3)

    # Resolve Census seasonal moving-average filters (:auto uses 3x3 in Phase 2 and 3x5 in Phase 3)
    sf_phase2 = spec.seasonal_filter == :auto ? :s3x3 : spec.seasonal_filter
    sf_phase3 = spec.seasonal_filter == :auto ? :s3x5 : spec.seasonal_filter

    # Phase 1: Initial 2×s trend & preliminary seasonal factors
    trend1 = zeros(n); _x13_centered_ma_2xs!(y_ext, frequency, trend1); _x13_fill_nan_endpoints!(trend1)
    si1 = zeros(n); _x13_compute_si!(y_ext, trend1, si1, mode)
    seas1 = zeros(n); _x13_compute_seasonal_factors!(si1, frequency, seas1, mode)
    sa1 = zeros(n); _x13_deseasonalize!(y_ext, seas1, sa1, mode)

    # Phase 2: Henderson trend, 3x3 seasonal MA, gradual sigma_lower/sigma_upper extreme replacement
    trend2 = zeros(n); _x13_apply_henderson_filled!(sa1, hlen, trend2)
    si2 = zeros(n); _x13_compute_si!(y_ext, trend2, si2, mode)
    seas2 = zeros(n); _x13_compute_seasonal_factors_ma!(si2, frequency, seas2, mode; seasonal_filter=sf_phase2)
    si2_cleaned = copy(si2)
    _x13_replace_extremes!(si2_cleaned, seas2, frequency, spec.sigma_lower, spec.sigma_upper, mode)
    seas2b = zeros(n); _x13_compute_seasonal_factors_ma!(si2_cleaned, frequency, seas2b, mode; seasonal_filter=sf_phase2)
    sa2 = zeros(n); _x13_deseasonalize!(y_ext, seas2b, sa2, mode)

    # Phase 3: Refined Henderson trend, 3x5 seasonal MA, final extreme replacement
    trend3 = zeros(n); _x13_apply_henderson_filled!(sa2, hlen, trend3)
    si3 = zeros(n); _x13_compute_si!(y_ext, trend3, si3, mode)
    seas3 = zeros(n); _x13_compute_seasonal_factors_ma!(si3, frequency, seas3, mode; seasonal_filter=sf_phase3)
    si3_cleaned = copy(si3)
    _x13_replace_extremes!(si3_cleaned, seas3, frequency, spec.sigma_lower, spec.sigma_upper, mode)
    seas_final = zeros(n); _x13_compute_seasonal_factors_ma!(si3_cleaned, frequency, seas_final, mode; seasonal_filter=sf_phase3)

    # Phase 4: Final SA (D11), final D12 Henderson trend on D11, and final irregular (D13)
    sa_final = zeros(n); _x13_deseasonalize!(y_ext, seas_final, sa_final, mode)
    trend_final = zeros(n); _x13_apply_henderson_filled!(sa_final, hlen, trend_final)
    irr_final = zeros(n)
    @inbounds for i in 1:n
        if mode == :multiplicative
            irr_final[i] = abs(trend_final[i]) < 1e-12 ? 1.0 : sa_final[i] / trend_final[i]
        else
            irr_final[i] = sa_final[i] - trend_final[i]
        end
    end
    i1 = n_back + 1; i2 = n_back + n_orig
    return _X13X11Result(seas_final[i1:i2], sa_final[i1:i2], trend_final[i1:i2], irr_final[i1:i2])
end
