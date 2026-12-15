# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Fourier ADF and Fourier KPSS unit root tests with flexible Fourier form.
"""

# =============================================================================
# Fourier ADF Test (Enders & Lee 2012)
# =============================================================================

"""
    test_fourier_adf(y; trend=:constant, fmax=3, lags=:aic, max_lags=nothing, trim=0.15) -> FourierADFResult

Fourier ADF unit root test with flexible Fourier form (Enders & Lee 2012).

Tests H0: unit root against H1: stationary with smooth structural breaks
captured by low-frequency Fourier components.

# Arguments
- `y::AbstractVector`: Time series vector

# Keyword Arguments
- `trend::Symbol=:constant`: Deterministic specification (`:constant` or `:trend`)
- `fmax::Int=3`: Maximum Fourier frequency (1 to 5)
- `lags::Union{Int,Symbol}=:aic`: Number of augmenting lags, or `:aic`/`:bic`/`:hqic` for automatic selection
- `max_lags::Union{Int,Nothing}=nothing`: Maximum lags for IC selection (default `floor(12*(T/100)^0.25)`)
- `trim::Real=0.15`: Trimming fraction in `(0, 0.5)`

# References
- Enders, W., & Lee, J. (2012). A unit root test using a Fourier series to
  approximate smooth breaks. Oxford Bulletin of Economics and Statistics, 74(4), 574-599.
"""
function test_fourier_adf(y::AbstractVector{T};
                          trend::Symbol=:constant,
                          fmax::Int=3,
                          lags::Union{Int,Symbol}=:aic,
                          max_lags::Union{Int,Nothing}=nothing,
                          trim::Real=0.15) where {T<:AbstractFloat}
    trend in (:constant, :trend) || throw(ArgumentError("trend must be :constant or :trend; got :$trend"))
    regression = trend
    1 <= fmax <= 5 || throw(ArgumentError("fmax must be between 1 and 5"))
    # `trim` is accepted for API symmetry with break-search tests but is unused:
    # Fourier-ADF selects frequency by min SSR over the full sample (Enders-Lee).
    (0 < trim < 0.5) || throw(ArgumentError("trim must lie in (0, 0.5), got $trim"))

    n = length(y)
    n < 50 && throw(ArgumentError("Need at least 50 observations, got $n"))
    _validate_data(y, "y")
    _validate_nonconstant_series(y, "fourier_adf_test")

    if lags isa Symbol
        lags ∈ (:aic, :bic, :hqic) ||
            throw(ArgumentError("lags must be a non-negative integer or :aic/:bic/:hqic; got :$lags"))
    else
        (0 <= lags <= n - 12) ||
            throw(ArgumentError("lags must satisfy 0 <= lags <= n - 12; got $lags"))
    end
    if !isnothing(max_lags)
        max_lags >= 0 || throw(ArgumentError("max_lags must be non-negative; got $max_lags"))
    end

    max_p = isnothing(max_lags) ? floor(Int, 12 * (n / 100)^0.25) : max_lags
    max_p = min(max_p, max(0, n - 15))
    dy = diff(y)

    # Select optimal Fourier frequency k in 1:fmax on common sample for scale invariance
    best_k = 1
    best_cmp_ssr = T(Inf)
    best_p = 0

    for k in 1:fmax
        p_k = lags isa Int ? lags : _select_fourier_adf_lags(y, dy, n, max_p, lags, regression, k, T)
        p_start = lags isa Int ? lags : max_p
        ssr_cmp, _ = _fourier_adf_fit_on_sample(y, dy, n, p_k, p_start, regression, k, T)
        if ssr_cmp < best_cmp_ssr
            best_cmp_ssr = ssr_cmp
            best_k = k
            best_p = p_k
        end
    end

    # Fit unrestricted (k = best_k) and restricted (k = 0) on the IDENTICAL sample and lag best_p
    best_ssr, best_stat = _fourier_adf_fit_on_sample(y, dy, n, best_p, best_p, regression, best_k, T)
    ssr_no_fourier, _ = _fourier_adf_fit_on_sample(y, dy, n, best_p, best_p, regression, 0, T)

    # Effective sample size and number of regressors
    nobs = n - 1 - best_p
    k_base = regression == :trend ? 3 : 2  # const + [trend] + y_{t-1}
    k_fourier = k_base + 2 + best_p        # + sin + cos + lags

    # F-test for joint significance of Fourier terms (guaranteed >= 0 on nested sample)
    f_stat = max(zero(T), ((ssr_no_fourier - best_ssr) / 2) / (best_ssr / (nobs - k_fourier)))

    # Critical values from tables
    bracket = _fourier_sample_bracket(n)
    cv = Dict{Int,T}(level => T(v) for (level, v) in FOURIER_ADF_CV[regression][bracket][best_k])
    f_cv = Dict{Int,T}(level => T(v) for (level, v) in FOURIER_F_CV[regression][bracket])

    pval = _interp_fourier_adf_pvalue(best_stat, cv)
    f_pval = _interp_f_pvalue(f_stat, f_cv)

    FourierADFResult(best_stat, pval, best_k, f_stat, f_pval, best_p, regression, cv, f_cv, nobs)
end

"""Fit Fourier ADF regression with `p` augmenting lags on observations `(p_start+1):(n-1)`."""
function _fourier_adf_fit_on_sample(y::AbstractVector, dy::AbstractVector, n::Int,
                                    p::Int, p_start::Int, regression::Symbol,
                                    k::Int, ::Type{T}) where {T}
    nobs = n - 1 - p_start
    Y = T.(dy[(p_start+1):end])
    X = _build_fourier_adf_X(y, dy, n, p, p_start, regression, k, T)

    B, XtX_inv = _guarded_qr_ols(X, Y, "fourier_adf_test")
    resid_vec = Y .- X * B
    ssr = dot(resid_vec, resid_vec)

    sigma2 = ssr / T(nobs - size(X, 2))
    gamma_idx = regression == :trend ? 3 : 2
    se_gamma = sqrt(max(sigma2 * XtX_inv[gamma_idx, gamma_idx], zero(T)))
    t_stat = se_gamma > zero(T) ? B[gamma_idx] / se_gamma : T(NaN)

    (ssr, t_stat)
end

"""Select lag order for Fourier ADF regression on a fixed common sample `(max_p+1):(n-1)`."""
function _select_fourier_adf_lags(y::AbstractVector, dy::AbstractVector, n::Int,
                                   max_p::Int, criterion::Symbol,
                                   regression::Symbol, k::Int, ::Type{T}) where {T}
    nobs_ic = n - 1 - max_p
    Y_ic = T.(dy[(max_p+1):end])
    best_ic = T(Inf)
    best_p = 0

    for p in 0:max_p
        X = _build_fourier_adf_X(y, dy, n, p, max_p, regression, k, T)
        ncols = size(X, 2)
        ncols >= nobs_ic && continue

        F = qr(X)
        r_diag = abs.(diag(F.R))
        (isempty(r_diag) || minimum(r_diag) <= eps(T) * maximum(r_diag) * max(nobs_ic, ncols)) && continue
        B = F \ Y_ic
        resid_vec = Y_ic .- X * B
        ssr = dot(resid_vec, resid_vec)
        ssr > zero(T) || continue

        log_ssr = log(ssr / T(nobs_ic))
        ic = if criterion === :aic
            log_ssr + T(2) * T(ncols) / T(nobs_ic)
        elseif criterion === :bic
            log_ssr + log(T(nobs_ic)) * T(ncols) / T(nobs_ic)
        else  # :hqic
            log_ssr + T(2) * log(log(T(nobs_ic))) * T(ncols) / T(nobs_ic)
        end

        if ic < best_ic
            best_ic = ic
            best_p = p
        end
    end

    best_p
end

"""Build design matrix for Fourier ADF regression with `p` lags on rows `(p_start+1):(n-1)`."""
function _build_fourier_adf_X(y::AbstractVector, dy::AbstractVector, n::Int,
                               p::Int, p_start::Int, regression::Symbol, k::Int, ::Type{T}) where {T}
    nobs = n - 1 - p_start
    t_vec = T.((p_start+1):(n-1))

    cols = Vector{Vector{T}}()
    push!(cols, ones(T, nobs))
    if regression == :trend
        push!(cols, t_vec)
    end

    push!(cols, T.(y[(p_start+1):(n-1)]))

    if k > 0
        push!(cols, sin.(2 * T(pi) * k .* t_vec ./ n))
        push!(cols, cos.(2 * T(pi) * k .* t_vec ./ n))
    end

    for j in 1:p
        push!(cols, T.(dy[(p_start+1-j):(n-1-j)]))
    end

    hcat(cols...)
end

# =============================================================================
# Fourier KPSS Test (Becker, Enders & Lee 2006)
# =============================================================================

"""
    test_fourier_kpss(y; trend=:constant, fmax=3, bandwidth=nothing) -> FourierKPSSResult

Fourier KPSS stationarity test (Becker, Enders & Lee 2006).

Tests H0: stationary (with Fourier terms) against H1: unit root.

# Arguments
- `y::AbstractVector`: Time series vector

# Keyword Arguments
- `trend::Symbol=:constant`: Deterministic specification (`:constant` or `:trend`)
- `fmax::Int=3`: Maximum Fourier frequency (up to 3 for KPSS tables)
- `bandwidth::Union{Int,Nothing}=nothing`: Bartlett kernel bandwidth (default: Newey-West rule)

# References
- Becker, R., Enders, W., & Lee, J. (2006). A stationarity test in the presence
  of an unknown number of smooth breaks. Journal of Time Series Analysis, 27(3), 381-409.
"""
function test_fourier_kpss(y::AbstractVector{T};
                           trend::Symbol=:constant,
                           fmax::Int=3,
                           bandwidth::Union{Int,Nothing}=nothing) where {T<:AbstractFloat}
    trend in (:constant, :trend) || throw(ArgumentError("trend must be :constant or :trend; got :$trend"))
    regression = trend
    1 <= fmax <= 5 || throw(ArgumentError("fmax must be between 1 and 5; got $fmax"))

    n = length(y)
    n < 50 && throw(ArgumentError("Need at least 50 observations, got $n"))
    _validate_data(y, "y")
    _validate_nonconstant_series(y, "fourier_kpss_test")

    bw = if isnothing(bandwidth)
        floor(Int, 4 * (n / 100)^0.25)
    else
        (0 <= bandwidth < n) || throw(ArgumentError("bandwidth must satisfy 0 <= bandwidth < n; got $bandwidth"))
        bandwidth
    end
    fmax_use = min(fmax, 3)  # KPSS tables only go to k=3

    # Baseline SSR without Fourier terms
    t_vec = T.(1:n)
    X0 = regression == :constant ? ones(T, n, 1) : hcat(ones(T, n), t_vec)
    B0 = _singular_guard(() -> X0 \ y, X0, "fourier_kpss_test",
                         "baseline design matrix is singular")
    resid0 = y - X0 * B0
    ssr_no_fourier = sum(resid0.^2)

    # Find optimal k by minimum SSR
    best_k = 1
    best_ssr = T(Inf)

    for k in 1:fmax_use
        X = if regression == :constant
            hcat(ones(T, n), sin.(2 * T(pi) * k .* t_vec ./ n), cos.(2 * T(pi) * k .* t_vec ./ n))
        else
            hcat(ones(T, n), t_vec, sin.(2 * T(pi) * k .* t_vec ./ n), cos.(2 * T(pi) * k .* t_vec ./ n))
        end
        B = _singular_guard(() -> X \ y, X, "fourier_kpss_test",
                            "Fourier design matrix is singular")
        resid_vec = y - X * B
        ssr = sum(resid_vec.^2)

        if ssr < best_ssr
            best_ssr = ssr
            best_k = k
        end
    end

    # Compute KPSS statistic at optimal k
    X = if regression == :constant
        hcat(ones(T, n), sin.(2 * T(pi) * best_k .* t_vec ./ n), cos.(2 * T(pi) * best_k .* t_vec ./ n))
    else
        hcat(ones(T, n), t_vec, sin.(2 * T(pi) * best_k .* t_vec ./ n), cos.(2 * T(pi) * best_k .* t_vec ./ n))
    end
    B = _singular_guard(() -> X \ y, X, "fourier_kpss_test",
                        "Fourier design matrix is singular")
    resid_vec = y - X * B

    # Partial sum of residuals
    S = cumsum(resid_vec)

    # Long-run variance (Bartlett kernel)
    gamma0 = sum(resid_vec.^2) / n
    lrv = gamma0
    for j in 1:bw
        w = 1 - j / (bw + 1)
        gamma_j = sum(resid_vec[j+1:n] .* resid_vec[1:n-j]) / n
        lrv += 2 * w * gamma_j
    end

    kpss_stat = sum(S.^2) / (n^2 * lrv)

    # F-test for joint significance of Fourier terms
    k_fourier = size(X, 2)
    f_stat = max(zero(T), ((ssr_no_fourier - best_ssr) / 2) / (best_ssr / (n - k_fourier)))

    # Critical values (Becker, Enders & Lee 2006, Table 1 — stationary-null F-test CVs)
    bracket = min(_fourier_sample_bracket(n), 2)  # KPSS tables only have 2 brackets
    cv_table = FOURIER_KPSS_CV[regression][bracket]
    best_k_cv = min(best_k, length(cv_table))
    cv = Dict{Int,T}(level => T(v) for (level, v) in cv_table[best_k_cv])
    f_cv = Dict{Int,T}(level => T(v) for (level, v) in FOURIER_KPSS_F_CV[regression][bracket])

    # P-value (KPSS: reject when stat is LARGE)
    pval = if kpss_stat >= cv[1]; T(0.001)
    elseif kpss_stat >= cv[5]; T(0.01) + (cv[1] - kpss_stat) / (cv[1] - cv[5]) * T(0.04)
    elseif kpss_stat >= cv[10]; T(0.05) + (cv[5] - kpss_stat) / (cv[5] - cv[10]) * T(0.05)
    else; T(0.20)
    end

    f_pval = _interp_f_pvalue(f_stat, f_cv)

    FourierKPSSResult(kpss_stat, pval, best_k, f_stat, f_pval, regression, cv, f_cv, bw, n)
end

# =============================================================================
# P-value Interpolation Helpers
# =============================================================================

function _interp_fourier_adf_pvalue(stat::T, cv::Dict{Int,T}) where {T}
    if stat <= cv[1]; return T(0.001)
    elseif stat <= cv[5]; return T(0.01) + (stat - cv[1]) / (cv[5] - cv[1]) * T(0.04)
    elseif stat <= cv[10]; return T(0.05) + (stat - cv[5]) / (cv[10] - cv[5]) * T(0.05)
    else; return T(0.20)
    end
end

function _interp_f_pvalue(stat::T, cv::Dict{Int,T}) where {T}
    if stat >= cv[1]; return T(0.001)
    elseif stat >= cv[5]; return T(0.01) + (cv[1] - stat) / (cv[1] - cv[5]) * T(0.04)
    elseif stat >= cv[10]; return T(0.05) + (cv[5] - stat) / (cv[5] - cv[10]) * T(0.05)
    else; return T(0.20)
    end
end

# =============================================================================
# Float64 Fallbacks
# =============================================================================

test_fourier_adf(y::AbstractVector; kwargs...) = test_fourier_adf(Float64.(y); kwargs...)
test_fourier_kpss(y::AbstractVector; kwargs...) = test_fourier_kpss(Float64.(y); kwargs...)
