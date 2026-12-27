# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Polynomial operations for ARMA algebra and SEATS decomposition

function _x13_poly_multiply(a::Vector{Float64}, b::Vector{Float64})
    na, nb = length(a), length(b)
    c = zeros(na + nb - 1)
    for i in 1:na, j in 1:nb; c[i+j-1] += a[i] * b[j]; end
    return c
end

function _x13_poly_mod2(coeffs::Vector{Float64}, ω::Float64)
    re = 0.0; im = 0.0
    for (j, c) in enumerate(coeffs)
        k = j - 1; re += c * cos(k * ω); im -= c * sin(k * ω)
    end
    return re * re + im * im
end

"""Evaluate a cosine series `Σ_{j=1}^m coef[j] * cos((j - 1) * ω)` at angle `ω`."""
function _x13_eval_cos_poly(coef::Vector{Float64}, ω::Float64)
    isempty(coef) && return 0.0
    s = 0.0
    @inbounds for j in eachindex(coef)
        s += coef[j] * cos((j - 1) * ω)
    end
    return s
end

"""
    _x13_canonical_decomposition_checked(ma_poly, denom_trend, denom_seasonal, sigma2, freqs)
        -> (trend_spec, seas_spec, irr_spec, trend_wk, seas_wk, admissible)

Same canonical Hillmer–Tiao decomposition as [`_x13_canonical_decomposition`](@ref),
additionally returning `admissible::Bool` (`false` when the canonical irregular
spectrum is strictly negative beyond numerical tolerance, EMP-027).
"""
function _x13_canonical_decomposition_checked(ma_poly::Vector{Float64},
                                              denom_trend::Vector{Float64},
                                              denom_seasonal::Vector{Float64},
                                              sigma2::Float64,
                                              freqs::AbstractRange{Float64})
    nf = length(freqs)
    scale = max(sigma2, 0.0) / (2π)
    p_T = max(length(denom_trend) - 1, 0)
    p_S = max(length(denom_seasonal) - 1, 0)
    q_tot = max(length(ma_poly) - 1, 0)
    p_tot = p_T + p_S

    trend_spec = zeros(nf)
    seas_spec = zeros(nf)
    irr_spec = zeros(nf)
    trend_wk = zeros(nf)
    seas_wk = zeros(nf)

    # Pure MA / white noise: entire spectrum is irregular (always admissible)
    if p_tot == 0
        @inbounds for k in 1:nf
            irr_spec[k] = scale * _x13_poly_mod2(ma_poly, freqs[k])
        end
        return (trend_spec, seas_spec, irr_spec, trend_wk, seas_wk, true)
    end

    # Chebyshev collocation for exact partial fractions:
    # Q(x)*D_T(x)*D_S(x) + R_T(x)*D_S(x) + R_S(x)*D_T(x) == N(x)
    n_Q = q_tot >= p_tot ? (q_tot - p_tot + 1) : 0
    M = n_Q + p_T + p_S
    A_mat = Matrix{Float64}(undef, M, M)
    rhs = Vector{Float64}(undef, M)
    for m in 1:M
        ω = (m - 0.5) * π / M
        dt = _x13_poly_mod2(denom_trend, ω)
        ds = _x13_poly_mod2(denom_seasonal, ω)
        rhs[m] = _x13_poly_mod2(ma_poly, ω)
        col = 0
        for j in 0:(n_Q - 1)
            col += 1
            A_mat[m, col] = cos(j * ω) * dt * ds
        end
        for j in 0:(p_T - 1)
            col += 1
            A_mat[m, col] = cos(j * ω) * ds
        end
        for j in 0:(p_S - 1)
            col += 1
            A_mat[m, col] = cos(j * ω) * dt
        end
    end

    sol = Vector{Float64}(qr(A_mat, ColumnNorm()) \ rhs)
    q_coef = n_Q > 0 ? sol[1:n_Q] : Float64[]
    rt_coef = p_T > 0 ? sol[(n_Q + 1):(n_Q + p_T)] : Float64[]
    rs_coef = p_S > 0 ? sol[(n_Q + p_T + 1):M] : Float64[]

    # Evaluate numerator polynomials and denominators on the frequency grid
    dt2 = Vector{Float64}(undef, nf)
    ds2 = Vector{Float64}(undef, nf)
    qv = Vector{Float64}(undef, nf)
    rtv = Vector{Float64}(undef, nf)
    rsv = Vector{Float64}(undef, nf)
    @inbounds for k in 1:nf
        ω = freqs[k]
        dt2[k] = _x13_poly_mod2(denom_trend, ω)
        ds2[k] = _x13_poly_mod2(denom_seasonal, ω)
        qv[k] = _x13_eval_cos_poly(q_coef, ω)
        rtv[k] = _x13_eval_cos_poly(rt_coef, ω)
        rsv[k] = _x13_eval_cos_poly(rs_coef, ω)
    end

    # Hillmer-Tiao canonical minima away from poles
    min_t = 0.0
    if p_T > 0
        mt = Inf
        @inbounds for k in 1:nf
            if dt2[k] > 1e-10
                val = rtv[k] / dt2[k]
                val < mt && (mt = val)
            end
        end
        isfinite(mt) && (min_t = mt)
    end
    min_s = 0.0
    if p_S > 0
        ms = Inf
        @inbounds for k in 1:nf
            if ds2[k] > 1e-10
                val = rsv[k] / ds2[k]
                val < ms && (ms = val)
            end
        end
        isfinite(ms) && (min_s = ms)
    end

    tol_pole = 1e-12
    min_i = Inf
    @inbounds for k in 1:nf
        is_t_pole = p_T > 0 && dt2[k] <= tol_pole
        is_s_pole = p_S > 0 && ds2[k] <= tol_pole
        gi_raw = qv[k] + min_t + min_s
        gi_raw < min_i && (min_i = gi_raw)
        gi = max(gi_raw, 0.0)
        if is_t_pole && !is_s_pole
            # Exact pole limit at trend unit roots (e.g., DC ω = 0): W_T = 1, W_S = 0
            trend_wk[k] = 1.0
            seas_wk[k] = 0.0
            trend_spec[k] = scale * max(rtv[k], 1e-12) / tol_pole
            seas_spec[k] = p_S > 0 ? scale * max(rsv[k] / ds2[k] - min_s, 0.0) : 0.0
            irr_spec[k] = scale * gi
        elseif is_s_pole && !is_t_pole
            # Exact pole limit at seasonal harmonics (incl. Nyquist ω = π): W_S = 1, W_T = 0
            trend_wk[k] = 0.0
            seas_wk[k] = 1.0
            trend_spec[k] = p_T > 0 ? scale * max(rtv[k] / dt2[k] - min_t, 0.0) : 0.0
            seas_spec[k] = scale * max(rsv[k], 1e-12) / tol_pole
            irr_spec[k] = scale * gi
        else
            gt = (p_T > 0 && dt2[k] > tol_pole) ? max(rtv[k] / dt2[k] - min_t, 0.0) : 0.0
            gs = (p_S > 0 && ds2[k] > tol_pole) ? max(rsv[k] / ds2[k] - min_s, 0.0) : 0.0
            tot = gt + gs + gi
            trend_spec[k] = scale * gt
            seas_spec[k] = scale * gs
            irr_spec[k] = scale * gi
            if tot > 0.0
                trend_wk[k] = gt / tot
                seas_wk[k] = gs / tot
            end
        end
    end
    spec_scale = max(isempty(qv) ? 0.0 : maximum(abs, qv), abs(min_t), abs(min_s), 1.0)
    admissible = isfinite(min_i) && (min_i >= -1e-8 * spec_scale)
    return (trend_spec, seas_spec, irr_spec, trend_wk, seas_wk, admissible)
end

"""
    _x13_canonical_decomposition(ma_poly, denom_trend, denom_seasonal, sigma2, freqs)
        -> (trend_spec, seas_spec, irr_spec, trend_wk, seas_wk)

Canonical ARIMA-model-based spectral decomposition (Burman 1980; Hillmer & Tiao 1982;
Gómez & Maravall 1996). Solves the exact partial-fraction identity in `x = cos(ω)`:

    |M(e^{-iω})|² / (|A(e^{-iω})|² |C(e^{-iω})|²) = Q(x) + R_T(x)/D_T(x) + R_S(x)/D_S(x)

via orthogonal Chebyshev collocation, then maximizes the white-noise irregular variance by
transferring `min_ω g̃_T(ω)` and `min_ω g̃_S(ω)` into the irregular spectrum so that
`min_ω g_T(ω) = min_ω g_S(ω) = 0`. Handles poles at DC (`ω = 0`) and seasonal frequencies
(`ω = 2πk/s`, including Nyquist `ω = π`) analytically (`W_T = 1` at trend poles, `W_S = 1`
at seasonal poles).
"""
function _x13_canonical_decomposition(ma_poly::Vector{Float64},
                                      denom_trend::Vector{Float64},
                                      denom_seasonal::Vector{Float64},
                                      sigma2::Float64,
                                      freqs::AbstractRange{Float64})
    ts, ss, is, tw, sw, _ = _x13_canonical_decomposition_checked(
        ma_poly, denom_trend, denom_seasonal, sigma2, freqs)
    return (ts, ss, is, tw, sw)
end

function _x13_partial_fractions(num_spectrum::Vector{Float64},
                                denom_trend::Vector{Float64},
                                denom_seasonal::Vector{Float64},
                                sigma2::Float64)
    nf = length(num_spectrum)
    freqs = range(0.0, π, length=nf)
    # Fit cosine-polynomial approximation to num_spectrum and apply canonical partial fractions
    p_T = max(length(denom_trend) - 1, 0)
    p_S = max(length(denom_seasonal) - 1, 0)
    p_tot = p_T + p_S
    scale = max(sigma2, 0.0) / (2π)
    if p_tot == 0
        return (zeros(nf), zeros(nf), scale .* num_spectrum)
    end
    # Project num_spectrum onto Chebyshev modes up to degree p_tot
    deg_n = min(p_tot, max(nf - 2, 0))
    n_Q = deg_n >= p_tot ? (deg_n - p_tot + 1) : 0
    M = n_Q + p_T + p_S
    # Sample M interior grid indices from num_spectrum
    idxs = [clamp(round(Int, 1 + (m - 0.5) * (nf - 1) / M), 1, nf) for m in 1:M]
    A_mat = Matrix{Float64}(undef, M, M)
    rhs = Vector{Float64}(undef, M)
    for m in 1:M
        ω = freqs[idxs[m]]
        dt = _x13_poly_mod2(denom_trend, ω)
        ds = _x13_poly_mod2(denom_seasonal, ω)
        rhs[m] = num_spectrum[idxs[m]]
        col = 0
        for j in 0:(n_Q - 1); col += 1; A_mat[m, col] = cos(j * ω) * dt * ds; end
        for j in 0:(p_T - 1); col += 1; A_mat[m, col] = cos(j * ω) * ds; end
        for j in 0:(p_S - 1); col += 1; A_mat[m, col] = cos(j * ω) * dt; end
    end
    sol = Vector{Float64}(qr(A_mat, ColumnNorm()) \ rhs)
    q_coef = n_Q > 0 ? sol[1:n_Q] : Float64[]
    rt_coef = p_T > 0 ? sol[(n_Q + 1):(n_Q + p_T)] : Float64[]
    rs_coef = p_S > 0 ? sol[(n_Q + p_T + 1):M] : Float64[]

    dt2 = Float64[_x13_poly_mod2(denom_trend, freqs[k]) for k in 1:nf]
    ds2 = Float64[_x13_poly_mod2(denom_seasonal, freqs[k]) for k in 1:nf]
    qv = Float64[_x13_eval_cos_poly(q_coef, freqs[k]) for k in 1:nf]
    rtv = Float64[_x13_eval_cos_poly(rt_coef, freqs[k]) for k in 1:nf]
    rsv = Float64[_x13_eval_cos_poly(rs_coef, freqs[k]) for k in 1:nf]

    min_t = p_T > 0 ? let vals = [rtv[k] / dt2[k] for k in 1:nf if dt2[k] > 1e-10]; isempty(vals) ? 0.0 : minimum(vals) end : 0.0
    min_s = p_S > 0 ? let vals = [rsv[k] / ds2[k] for k in 1:nf if ds2[k] > 1e-10]; isempty(vals) ? 0.0 : minimum(vals) end : 0.0

    tol_pole = 1e-12
    trend_spec = zeros(nf); seasonal_spec = zeros(nf); irregular_spec = zeros(nf)
    @inbounds for k in 1:nf
        gt = p_T > 0 ? (dt2[k] > tol_pole ? max(rtv[k] / dt2[k] - min_t, 0.0) : max(rtv[k], 1e-12) / tol_pole) : 0.0
        gs = p_S > 0 ? (ds2[k] > tol_pole ? max(rsv[k] / ds2[k] - min_s, 0.0) : max(rsv[k], 1e-12) / tol_pole) : 0.0
        gi = max(qv[k] + min_t + min_s, 0.0)
        trend_spec[k] = scale * gt
        seasonal_spec[k] = scale * gs
        irregular_spec[k] = scale * gi
    end
    return (trend_spec, seasonal_spec, irregular_spec)
end
