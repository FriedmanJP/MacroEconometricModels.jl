# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Outlier detection ported from X-13ARIMA-SEATS

function _x13_make_outlier_regressor(type::_X13OutlierType, position::Int, n::Int; tc_rate::Float64=0.7)
    x = zeros(n)
    if type == _X13_AO
        x[position] = 1.0
    elseif type == _X13_LS
        @inbounds for t in position:n; x[t] = 1.0; end
    elseif type == _X13_TC
        @inbounds for t in position:n; x[t] = tc_rate^(t - position); end
    end
    return x
end

function _x13_default_critical_value(n::Int)
    n <= 50 && return 3.0
    n <= 200 && return 3.5
    n <= 400 && return 3.8
    return 4.0
end

"""
    _x13_filtered_gls(model, y, X; drop_ma=false) -> (resid, beta, W_X)

Filter `y` and every column of `X` through the inverse ARIMA operator `π(B)` and solve
the GLS regression `π(B) y = (π(B) X) β + e` by pivoted QR. Returns the non-padded
valid residuals `e` (length `n_eff`), the coefficient vector `beta`, and filtered `W_X`.
"""
function _x13_filtered_gls(model::_X13ARIMAModel, y::Vector{Float64}, X::Matrix{Float64};
                           drop_ma::Bool=false)
    wy = _x13_pi_filter(model, y; drop_ma=drop_ma)
    n_eff = length(wy)
    ncx = size(X, 2)
    if ncx == 0 || n_eff == 0
        return wy, Float64[], Matrix{Float64}(undef, n_eff, 0)
    end
    WX = Matrix{Float64}(undef, n_eff, ncx)
    for j in 1:ncx
        WX[:, j] = _x13_pi_filter(model, @view(X[:, j]); drop_ma=drop_ma)
    end
    beta = Vector{Float64}(qr(WX, ColumnNorm()) \ wy)
    resid = wy .- WX * beta
    return resid, beta, WX
end

function _x13_detect_outliers!(model::_X13ARIMAModel, y::Vector{Float64}, X::Matrix{Float64};
                               types::Vector{_X13OutlierType}=_X13OutlierType[_X13_AO, _X13_LS, _X13_TC],
                               critical_value::Float64=0.0, tc_rate::Float64=0.7)
    n = length(y)
    cv = critical_value > 0.0 ? critical_value : _x13_default_critical_value(n)
    outliers = _X13Outlier[]; Xcurrent = copy(X)
    n_base = size(X, 2)
    max_outliers = div(n, 5)
    while length(outliers) < max_outliers
        _x13_estimate!(model, y, Xcurrent)
        # Filter y and Xcurrent through the inverse ARIMA operator π(B) without zero-padding
        resid_valid, _, WX = _x13_filtered_gls(model, y, Xcurrent; drop_ma=false)
        n_eff = length(resid_valid)
        n_eff < 4 && break
        # Robust scale estimate (MAD) strictly on the non-padded valid filtered residuals
        rbmse = 1.4826 * median(abs.(resid_valid))
        if rbmse < 1e-12
            rbmse = std(resid_valid)
        end
        rbmse < 1e-15 && break

        # Orthonormal basis for existing filtered regressors via SVD (handles zero/collinear columns)
        Q_X = if size(WX, 2) > 0
            F_svd = svd(WX)
            tol_sv = max(size(WX)...) * eps(Float64) * (isempty(F_svd.S) ? 0.0 : F_svd.S[1])
            r_eff = count(>(tol_sv), F_svd.S)
            r_eff > 0 ? F_svd.U[:, 1:r_eff] : Matrix{Float64}(undef, n_eff, 0)
        else
            Matrix{Float64}(undef, n_eff, 0)
        end

        best_t = 0.0; best_coef = 0.0; best_type = _X13_AO; best_pos = 0
        for t0 in 1:n, otype in types
            any(o -> o.position == t0 && o.type == otype, outliers) && continue
            # Chen & Liu (1993): pass the candidate outlier dummy through the same π(B) filter
            x_otl = _x13_make_outlier_regressor(otype, t0, n; tc_rate=tc_rate)
            w_otl = _x13_pi_filter(model, x_otl; drop_ma=false)
            length(w_otl) == n_eff || continue
            if size(Q_X, 2) > 0
                w_otl = w_otl .- Q_X * (Q_X' * w_otl)
            end
            dot_ww = dot(w_otl, w_otl)
            dot_ww < 1e-12 && continue
            coef = dot(resid_valid, w_otl) / dot_ww
            se = rbmse / sqrt(dot_ww)
            tstat = coef / se
            if isfinite(tstat) && abs(tstat) > abs(best_t)
                best_t = tstat; best_coef = coef; best_type = otype; best_pos = t0
            end
        end
        if abs(best_t) > cv && best_pos > 0
            x_best = _x13_make_outlier_regressor(best_type, best_pos, n; tc_rate=tc_rate)
            push!(outliers, _X13Outlier(best_type, best_pos, best_t, best_coef))
            Xcurrent = hcat(Xcurrent, x_best)
        else
            break
        end
    end
    # Final joint re-estimation on all detected outliers so model params and outlier coefs are consistent
    if !isempty(outliers)
        _x13_estimate!(model, y, Xcurrent)
        _, beta_all, _ = _x13_filtered_gls(model, y, Xcurrent; drop_ma=false)
        if length(beta_all) == n_base + length(outliers)
            for j in eachindex(outliers)
                o = outliers[j]
                outliers[j] = _X13Outlier(o.type, o.position, o.tstat, beta_all[n_base + j])
            end
        end
    end
    return outliers
end

function _x13_compute_outlier_residuals(model::_X13ARIMAModel, y::Vector{Float64}, X::Matrix{Float64})
    n = length(y)
    resid_valid, _, _ = _x13_filtered_gls(model, y, X; drop_ma=false)
    isempty(resid_valid) && return copy(y)
    return vcat(zeros(n - length(resid_valid)), resid_valid)
end
