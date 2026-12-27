# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# SEATS — Signal Extraction in ARIMA Time Series

function _x13_seats(model::_X13ARIMAModel, y::Vector{Float64}, frequency::Int,
                    spec::_X13SEATSSpec;
                    forecasts::Union{Nothing,Vector{Float64}}=nothing,
                    backcasts::Union{Nothing,Vector{Float64}}=nothing,
                    strict_admissible::Bool=false)
    n = length(y); s = frequency
    _, ma_poly = _x13_build_full_polynomials(model, s)
    trend_denom, seas_denom = _x13_build_component_denominators(model, s)
    # Grid of 2401 nodes (2400 intervals, divisible by 4 and 12) hits DC, Nyquist, and all seasonal harmonics exactly
    nfreq = 2401; freqs = range(0.0, π, length=nfreq)
    sigma2_eff = (isfinite(model.sigma2) && model.sigma2 > 0.0) ? model.sigma2 : max(var(y), 1.0)
    _, _, _, trend_wk, seas_wk, admissible = _x13_canonical_decomposition_checked(
        ma_poly, trend_denom, seas_denom, sigma2_eff, freqs)
    if strict_admissible && !admissible
        throw(SpecificationError(
            "SEATS canonical decomposition is not admissible (negative canonical irregular spectrum)"))
    end

    nweights = clamp(max(4 * s, 36), s, 72)
    trend_tw = _x13_freq_to_time_weights(trend_wk, freqs, nweights)
    seas_tw = _x13_freq_to_time_weights(seas_wk, freqs, nweights)

    # Enforce exact DC gain conservation on finite-window symmetric WK weights:
    # when trend has a DC unit root (W_T(0) = 1, W_S(0) = 0), a constant series y ≡ c
    # maps exactly to trend ≡ c, seasonal ≡ 0, irregular ≡ 0 (zero DC leak).
    if trend_wk[1] > 0.9999 && seas_wk[1] < 1e-4
        trend_tw .+= (1.0 - sum(trend_tw)) / length(trend_tw)
    end
    if seas_wk[1] < 1e-4
        seas_tw .-= mean(seas_tw)
    end

    # For stationary (d == 0, D == 0) models, center y around its sample mean and assign
    # the mean level to trend so it never leaks into irregular (EMP-028).
    is_stationary = (model.spec.d == 0 && model.spec.D == 0)
    y_level = (is_stationary && n > 0) ? mean(y) : 0.0
    y_work = y_level == 0.0 ? y : (y .- y_level)

    # Extend series at both boundaries using ARIMA forecasts and backcasts (not mirror reflection)
    fc = if forecasts !== nothing && length(forecasts) >= nweights
        y_level == 0.0 ? forecasts[1:nweights] : (forecasts[1:nweights] .- y_level)
    else
        try _x13_forecast(model, y_work, nweights) catch _err; (_is_optimizer_fallback_error(_err) || _err isa DataValidationError || _err isa SpecificationError) || rethrow(_err); fill(y_work[end], nweights) end
    end
    bc = if backcasts !== nothing && length(backcasts) >= nweights
        y_level == 0.0 ? backcasts[(end - nweights + 1):end] : (backcasts[(end - nweights + 1):end] .- y_level)
    else
        try _x13_backcast(model, y_work, nweights) catch _err; (_is_optimizer_fallback_error(_err) || _err isa DataValidationError || _err isa SpecificationError) || rethrow(_err); fill(y_work[1], nweights) end
    end
    # Guard against non-finite forecasts on degenerate manual specs
    all(isfinite, fc) || (fc = fill(y_work[end], nweights))
    all(isfinite, bc) || (bc = fill(y_work[1], nweights))

    trend_comp = _x13_apply_symmetric_filter(y_work, trend_tw, nweights; forecasts=fc, backcasts=bc) .+ y_level
    seas_comp = _x13_apply_symmetric_filter(y_work, seas_tw, nweights; forecasts=fc, backcasts=bc)
    irr_comp = y .- trend_comp .- seas_comp
    return _X13SEATSResult(trend_comp, seas_comp, irr_comp, trend_tw, seas_tw)
end

function _x13_build_full_polynomials(model::_X13ARIMAModel, s::Int)
    sp = model.spec
    ar_poly = zeros(sp.p + 1); ar_poly[1] = 1.0
    for i in 1:sp.p; ar_poly[i + 1] = -model.ar[i]; end
    sar_poly = if sp.P > 0
        sap = zeros(sp.P * s + 1); sap[1] = 1.0
        for i in 1:sp.P; sap[i * s + 1] = -model.sar[i]; end; sap
    else [1.0] end
    diff_poly = [1.0]
    for _ in 1:sp.d; diff_poly = _x13_poly_multiply(diff_poly, [1.0, -1.0]); end
    for _ in 1:sp.D
        sd = zeros(s + 1); sd[1] = 1.0; sd[end] = -1.0
        diff_poly = _x13_poly_multiply(diff_poly, sd)
    end
    full_ar = _x13_poly_multiply(_x13_poly_multiply(ar_poly, sar_poly), diff_poly)
    # Box-Jenkins minus sign matching `_x13_armafl!`: θ(B) = 1 - Σ θ_j B^j
    ma_poly = zeros(sp.q + 1); ma_poly[1] = 1.0
    for i in 1:sp.q; ma_poly[i + 1] = -model.ma[i]; end
    sma_poly = if sp.Q > 0
        smp = zeros(sp.Q * s + 1); smp[1] = 1.0
        for i in 1:sp.Q; smp[i * s + 1] = -model.sma[i]; end; smp
    else [1.0] end
    full_ma = _x13_poly_multiply(ma_poly, sma_poly)
    return full_ar, full_ma
end

function _x13_build_component_denominators(model::_X13ARIMAModel, s::Int)
    sp = model.spec
    # Factor (1 - B)^d (1 - B^s)^D = (1 - B)^(d + D) * S(B)^D, where S(B) = 1 + B + ... + B^(s-1)
    # so all zero-frequency (DC) unit roots go to trend_denom and seasonal carries ONLY seasonal harmonics.
    trend_denom = [1.0]
    for _ in 1:(sp.d + sp.D)
        trend_denom = _x13_poly_multiply(trend_denom, [1.0, -1.0])
    end
    seas_denom = [1.0]
    if sp.D > 0 && s > 1
        s_poly = ones(Float64, s)
        for _ in 1:sp.D
            seas_denom = _x13_poly_multiply(seas_denom, s_poly)
        end
    end
    if sp.p > 0
        ap = zeros(sp.p + 1); ap[1] = 1.0
        for i in 1:sp.p; ap[i + 1] = -model.ar[i]; end
        if sp.p == 1 && model.ar[1] < 0.0
            seas_denom = _x13_poly_multiply(seas_denom, ap)
        else
            trend_denom = _x13_poly_multiply(trend_denom, ap)
        end
    end
    if sp.P > 0 && s > 1
        if sp.P == 1 && model.sar[1] > 0.0
            # (1 - Φ₁ B^s) = (1 - α B)(1 + α B + ... + α^{s-1} B^{s-1}), α = Φ₁^(1/s)
            α = model.sar[1]^(1.0 / s)
            trend_denom = _x13_poly_multiply(trend_denom, [1.0, -α])
            s_ar = Float64[α^k for k in 0:(s - 1)]
            seas_denom = _x13_poly_multiply(seas_denom, s_ar)
        else
            sap = zeros(sp.P * s + 1); sap[1] = 1.0
            for i in 1:sp.P; sap[i * s + 1] = -model.sar[i]; end
            seas_denom = _x13_poly_multiply(seas_denom, sap)
        end
    end
    return trend_denom, seas_denom
end

function _x13_freq_to_time_weights(filter_freq::Vector{Float64},
                                   freqs::AbstractRange{Float64}, nweights::Int)
    nf = length(freqs); dω = freqs[2] - freqs[1]
    weights = Vector{Float64}(undef, 2 * nweights + 1)
    for (k, tau) in enumerate(-nweights:nweights)
        w = 0.0
        @inbounds for j in 1:nf
            coeff = (j == 1 || j == nf) ? 0.5 : 1.0
            w += coeff * filter_freq[j] * cos(freqs[j] * tau) * dω
        end
        weights[k] = w / π
    end
    return weights
end

function _x13_apply_symmetric_filter(y::Vector{Float64}, weights::Vector{Float64}, nweights::Int;
                                     forecasts::Union{Nothing,Vector{Float64}}=nothing,
                                     backcasts::Union{Nothing,Vector{Float64}}=nothing)
    n = length(y); result = Vector{Float64}(undef, n)
    if forecasts !== nothing && backcasts !== nothing &&
       length(forecasts) >= nweights && length(backcasts) >= nweights
        y_ext = Vector{Float64}(undef, n + 2 * nweights)
        y_ext[1:nweights] .= @view backcasts[(end - nweights + 1):end]
        y_ext[(nweights + 1):(nweights + n)] .= y
        y_ext[(nweights + n + 1):end] .= @view forecasts[1:nweights]
        @inbounds for t in 1:n
            val = 0.0
            center = nweights + t
            for (k, tau) in enumerate(-nweights:nweights)
                val += weights[k] * y_ext[center + tau]
            end
            result[t] = val
        end
        return result
    end
    # Fallback when called directly without extensions
    @inbounds for t in 1:n
        val = 0.0
        for (k, tau) in enumerate(-nweights:nweights)
            idx = clamp(t + tau, 1, n)
            val += weights[k] * y[idx]
        end
        result[t] = val
    end
    return result
end
