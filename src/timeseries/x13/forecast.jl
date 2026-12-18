# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# ARIMA forecasting and backcasting for X-13

function _x13_forecast(model::_X13ARIMAModel, y::Vector{Float64}, h::Int)
    spec = model.spec; s = spec.frequency
    diff_poly = [1.0]
    for _ in 1:spec.d; diff_poly = _x13_poly_multiply(diff_poly, [1.0, -1.0]); end
    for _ in 1:spec.D
        seas_diff = zeros(s + 1); seas_diff[1] = 1.0; seas_diff[end] = -1.0
        diff_poly = _x13_poly_multiply(diff_poly, seas_diff)
    end
    ar_poly = zeros(spec.p + 1); ar_poly[1] = 1.0
    for i in 1:spec.p; ar_poly[i + 1] = -model.ar[i]; end
    sar_poly = if spec.P > 0
        sp = zeros(spec.P * s + 1); sp[1] = 1.0
        for i in 1:spec.P; sp[i * s + 1] = -model.sar[i]; end; sp
    else [1.0] end
    full_ar = _x13_poly_multiply(_x13_poly_multiply(ar_poly, sar_poly), diff_poly)

    # Box-Jenkins minus convention matching `_x13_armafl!`: θ(B) = 1 - Σ θ_j B^j
    ma_poly = zeros(spec.q + 1); ma_poly[1] = 1.0
    for i in 1:spec.q; ma_poly[i + 1] = -model.ma[i]; end
    sma_poly = if spec.Q > 0
        smp = zeros(spec.Q * s + 1); smp[1] = 1.0
        for i in 1:spec.Q; smp[i * s + 1] = -model.sma[i]; end; smp
    else [1.0] end
    full_ma = _x13_poly_multiply(ma_poly, sma_poly)

    ar_order = length(full_ar) - 1
    ma_order = length(full_ma) - 1
    n = length(y)

    # For undifferenced (d == 0, D == 0) stationary models, center around the sample mean
    # so forecasts mean-revert to y_bar rather than 0.
    y_shift = (spec.d == 0 && spec.D == 0 && n > 0) ? mean(y) : 0.0
    y_work = y_shift == 0.0 ? y : (y .- y_shift)

    # Reconstruct in-sample innovations a_1..a_n via inverse MA recursion on u_t = Φ*(B) y_t
    a = zeros(n)
    if ma_order > 0 && _x13_check_roots(model.ma, :ma) && _x13_check_roots(model.sma, :sma)
        @inbounds for t in (ar_order + 1):n
            u = y_work[t]
            for k in 1:ar_order
                u += full_ar[k + 1] * y_work[t - k]
            end
            for j in 1:min(ma_order, t - ar_order - 1)
                u -= full_ma[j + 1] * a[t - j]
            end
            a[t] = isfinite(u) ? u : 0.0
        end
    end

    # Multi-step forecast recursion: y_t = -Σ full_ar[k+1]*y_{t-k} + Σ full_ma[j+1]*a_{t-j}
    # (with future innovations E[a_{n+k}] = 0 for k >= 1)
    yext = vcat(y_work, zeros(h))
    @inbounds for t in (n + 1):(n + h)
        val = 0.0
        for k in 1:min(ar_order, t - 1)
            val -= full_ar[k + 1] * yext[t - k]
        end
        for j in 1:ma_order
            idx = t - j
            if 1 <= idx <= n
                val += full_ma[j + 1] * a[idx]
            end
        end
        yext[t] = val
    end
    return yext[(n + 1):end] .+ y_shift
end

function _x13_backcast(model::_X13ARIMAModel, y::Vector{Float64}, h::Int)
    return reverse(_x13_forecast(model, reverse(y), h))
end
