# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Automatic ARIMA model identification (TRAMO-style search)

"""
    _x13_common_aicc(resid, n_common, k) -> Float64

Score a candidate regARIMA model on the trailing `n_common` filtered residuals so AICc is
strictly comparable (and scale-invariant) across models with different `(p, d, q, P, D, Q)`.
"""
function _x13_common_aicc(resid::Vector{Float64}, n_common::Int, k::Int)
    (n_common <= k + 1 || length(resid) < n_common) && return Inf
    r = @view resid[(end - n_common + 1):end]
    s2 = sum(abs2, r) / n_common
    (!isfinite(s2) || s2 <= 0.0) && return Inf
    ll = -0.5 * n_common * (log(2π * s2) + 1.0)
    aic = -2.0 * ll + 2.0 * k
    return aic + 2.0 * k * (k + 1.0) / (n_common - k - 1.0)
end

"""
    _x13_diff_intercept(n, d, D, s) -> Vector{Float64}

Construct a level-space regressor column `c` whose `(d, D)`-differenced transform
`(1 - B)^d (1 - B^s)^D c` equals the constant vector `1`, giving an intercept in
the differenced regression without introducing a collinear all-zero column.
"""
function _x13_diff_intercept(n::Int, d::Int, D::Int, s::Int)
    c = ones(Float64, n)
    for _ in 1:d
        cumsum!(c, c)
    end
    for _ in 1:D
        @inbounds for t in (s + 1):n
            c[t] += c[t - s]
        end
    end
    return c
end

function _x13_auto_model(y::Vector{Float64}, frequency::Int;
                         X::Matrix{Float64}=Matrix{Float64}(undef, length(y), 0),
                         outliers::Bool=false,
                         outlier_types::Vector{_X13OutlierType}=_X13OutlierType[_X13_AO, _X13_LS, _X13_TC],
                         critical_value::Float64=0.0,
                         maxorder::Tuple{Int,Int}=(3, 2),
                         maxdiff::Tuple{Int,Int}=(2, 1))
    n = length(y)
    X_base = size(X, 1) == n ? X : Matrix{Float64}(undef, n, 0)
    max_pq, max_PQ = maxorder; max_d, max_D = maxdiff
    frequency <= 1 && (max_D = 0; max_PQ = 0)

    # Allow (d=1, D=1) and (d=2, D=1) evaluation at the documented minimum n = 3 * frequency
    # (e.g., n = 36, s = 12 leaves 23 >= 22 observations after differencing, EMP-035).
    min_eff = max(10, 2 * frequency - max_d)

    # TRAMO step 1: when outliers=true, pre-screen outliers with the default Airline model
    # so large spikes do not distort differencing or ARMA order identification.
    X_sel = copy(X_base)
    if outliers
        d0 = min(1, max_d); D0 = frequency > 1 ? min(1, max_D) : 0
        q0 = min(1, max_pq); Q0 = frequency > 1 ? min(1, max_PQ) : 0
        if n - (d0 + D0 * frequency) >= min_eff
            pre_model = _X13ARIMAModel(_X13ARIMASpec(0, d0, q0, 0, D0, Q0, frequency))
            X_pre = (d0 == 0 && D0 == 0) ? hcat(X_base, ones(Float64, n, 1)) : X_base
            pre_otls = try
                _x13_detect_outliers!(pre_model, y, X_pre;
                                      types=outlier_types, critical_value=critical_value)
            catch _err
                (_is_optimizer_fallback_error(_err) || _err isa DataValidationError || _err isa SpecificationError) || rethrow(_err)
                _X13Outlier[]
            end
            for o in pre_otls
                X_sel = hcat(X_sel, _x13_make_outlier_regressor(o.type, o.position, n))
            end
        end
    end
    ncx_sel = size(X_sel, 2)

    # Step 2: Select differencing orders (d, D) on a COMMON trailing residual window,
    # including an intercept column in the differenced space so non-zero-mean stationary
    # or drifting series are not spuriously forced into over-differencing.
    diff_fits = Tuple{Int, Int, _X13ARIMAModel, Vector{Float64}, Int}[]
    for d in 0:max_d, D in 0:max_D
        lost = d + D * frequency
        n - lost < min_eff && continue
        q = min(1, max_pq); Q = (frequency > 1 && D >= 0) ? min(1, max_PQ) : 0
        spec = _X13ARIMASpec(0, d, q, 0, D, Q, frequency)
        model = _X13ARIMAModel(spec)
        c_col = _x13_diff_intercept(n, d, D, frequency)
        X_diff = hcat(X_sel, reshape(c_col, n, 1))
        if _x13_try_estimate!(model, y, X_diff)
            resid, _, _ = _x13_filtered_gls(model, y, X_diff; drop_ma=true)
            isempty(resid) && continue
            k_par = q + Q + ncx_sel + 2
            push!(diff_fits, (d, D, _x13_copy_model(model), resid, k_par))
        end
    end

    best_d = min(1, max_d); best_D = frequency > 1 ? min(1, max_D) : 0
    best_model = nothing
    if !isempty(diff_fits)
        n_common_diff = minimum(length(f[4]) for f in diff_fits)
        best_aicc_diff = Inf
        for (d, D, m, resid, k_par) in diff_fits
            sc = _x13_common_aicc(resid, n_common_diff, k_par)
            if isfinite(sc) && sc < best_aicc_diff
                best_aicc_diff = sc; best_d = d; best_D = D; best_model = m
            end
        end
    end

    # Step 3: Select (p, q, P, Q) for fixed (best_d, best_D) on a COMMON trailing residual window.
    # For undifferenced (d == 0, D == 0) models, retain an intercept column so non-zero-mean
    # stationary series are centered consistently with Step 2.
    d = best_d; D = best_D
    add_level_intercept = (d == 0 && D == 0)
    X_arma = add_level_intercept ? hcat(X_sel, ones(Float64, n, 1)) : X_sel
    ncx_arma = size(X_arma, 2)
    candidates = _x13_build_candidates(d, D, frequency, max_pq, max_PQ)
    arma_fits = Tuple{_X13ARIMAModel, Vector{Float64}, Int}[]
    for (p, q, P, Q) in candidates
        p + q > max_pq && continue; P + Q > max_PQ && continue
        lost = d + D * frequency; nparams = p + q + P + Q
        n - lost < max(10, nparams + ncx_arma + 5) && continue
        spec = _X13ARIMASpec(p, d, q, P, D, Q, frequency)
        model = _X13ARIMAModel(spec)
        if _x13_try_estimate!(model, y, X_arma)
            resid, _, _ = _x13_filtered_gls(model, y, X_arma; drop_ma=true)
            isempty(resid) && continue
            k_par = nparams + ncx_arma + 1
            push!(arma_fits, (_x13_copy_model(model), resid, k_par))
        end
    end

    if !isempty(arma_fits)
        n_common_arma = minimum(length(f[2]) for f in arma_fits)
        best_aicc = Inf
        for (m, resid, k_par) in arma_fits
            sc = _x13_common_aicc(resid, n_common_arma, k_par)
            if isfinite(sc) && sc < best_aicc
                best_aicc = sc; best_model = m
            end
        end
    end

    best_model === nothing && (best_model = _x13_fallback_model(y, frequency, n, X_base))

    # Step 4: Final outlier detection & estimation using the selected model on (y, X_base)
    detected_outliers = _X13Outlier[]
    X_final = (best_model.spec.d == 0 && best_model.spec.D == 0) ?
        hcat(X_base, ones(Float64, n, 1)) : X_base
    if outliers
        detected_outliers = try
            _x13_detect_outliers!(best_model, y, X_final;
                                  types=outlier_types, critical_value=critical_value)
        catch _err
            (_is_optimizer_fallback_error(_err) || _err isa DataValidationError || _err isa SpecificationError) || rethrow(_err)
            _X13Outlier[]
        end
    else
        _x13_try_estimate!(best_model, y, X_final)
    end
    return (best_model, detected_outliers)
end

function _x13_build_candidates(d::Int, D::Int, frequency::Int, max_pq::Int, max_PQ::Int)
    candidates = NTuple{4,Int}[]
    base = if frequency > 1
        [(0,1,0,1),(1,0,0,1),(0,1,1,0),(1,0,1,0),(1,1,0,1),(0,1,1,1),(1,1,1,1),
         (2,0,0,1),(0,2,0,1),(2,1,0,1),(1,2,0,1),(0,1,0,2),(0,1,2,0),(0,0,0,1),
         (1,0,0,0),(0,0,1,0),(0,1,0,0),(1,1,1,0),(2,0,1,0),(0,2,1,0),(2,0,1,1),(0,2,1,1)]
    else
        [(0,1,0,0),(1,0,0,0),(1,1,0,0),(2,0,0,0),(0,2,0,0),(2,1,0,0),(1,2,0,0),
         (3,0,0,0),(0,3,0,0),(2,2,0,0),(3,1,0,0),(1,3,0,0),(0,0,0,0)]
    end
    for (p, q, P, Q) in base
        p + q <= max_pq && P + Q <= max_PQ && push!(candidates, (p, q, P, Q))
    end
    return candidates
end

function _x13_try_estimate!(model::_X13ARIMAModel, y::Vector{Float64}, X::Matrix{Float64})
    try _x13_estimate!(model, y, X); return model.converged
    catch _err; (_is_optimizer_fallback_error(_err) || _err isa DataValidationError || _err isa SpecificationError) || rethrow(_err); return false; end
end

function _x13_copy_model(model::_X13ARIMAModel)
    _X13ARIMAModel(model.spec, copy(model.ar), copy(model.ma),
                   copy(model.sar), copy(model.sma),
                   model.sigma2, model.loglik, model.aic, model.aicc,
                   model.converged, model.niter)
end

function _x13_fallback_model(y::Vector{Float64}, frequency::Int, n::Int, X::Matrix{Float64})
    fallbacks = frequency > 1 ?
        [_X13ARIMASpec(0,1,0,0,0,0,frequency), _X13ARIMASpec(0,0,0,0,1,0,frequency), _X13ARIMASpec(0,0,0,0,0,0,frequency)] :
        [_X13ARIMASpec(0,1,0,0,0,0,1), _X13ARIMASpec(1,0,0,0,0,0,1), _X13ARIMASpec(0,0,0,0,0,0,1)]
    for spec in fallbacks
        model = _X13ARIMAModel(spec)
        X_fb = (spec.d == 0 && spec.D == 0) ? hcat(X, ones(Float64, n, 1)) : X
        _x13_try_estimate!(model, y, X_fb) && return model
    end
    spec = _X13ARIMASpec(0, 0, 0, 0, 0, 0, frequency)
    model = _X13ARIMAModel(spec)
    _x13_try_estimate!(model, y, hcat(X, ones(Float64, n, 1)))
    return model
end
