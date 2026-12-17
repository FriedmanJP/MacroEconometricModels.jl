# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Gregory-Hansen cointegration test with structural break (Gregory & Hansen 1996).
"""


"""
    test_gregory_hansen(Y; trend=:const, lags=:aic, max_lags=nothing, trim=0.15, dates=nothing) -> GregoryHansenResult

Gregory-Hansen cointegration test with structural break (Gregory & Hansen 1996).

Tests H₀: no cointegration against H₁: cointegration with a structural break.

# Arguments
- `Y::AbstractMatrix`: T×n matrix where `Y[:,1]` is the dependent variable and `Y[:,2:end]` are regressors

# Keyword Arguments
- `trend::Symbol=:const`: Break specification — `:const` (level shift, model C), `:const_trend` (level + trend shift, model C/T), or `:regime_shift` (regime shift, model C/S)
- `lags::Union{Int,Symbol}=:aic`: Number of augmenting lags for ADF, or `:aic`/`:bic`
- `max_lags::Union{Int,Nothing}=nothing`: Maximum lags for IC selection
- `trim::Real=0.15`: Trimming fraction for candidate break dates
- `dates::Union{Nothing,Vector{String}}=nothing`: Optional observation date labels

# Returns
- `GregoryHansenResult{T}`: Minimum ADF, ``Z_t``, and ``Z_\\alpha`` statistics, estimated break indices, critical values, and p-values

# References
- Gregory, A. W., & Hansen, B. E. (1996). Residual-based tests for cointegration
  in models with regime shifts. Journal of Econometrics, 70(1), 99-126.
"""
function test_gregory_hansen(Y::AbstractMatrix{T};
                             trend::Symbol=:const,
                             lags::Union{Int,Symbol}=:aic,
                             max_lags::Union{Int,Nothing}=nothing,
                             trim::Real=0.15,
                             dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat}
    trend ∈ (:const, :const_trend, :regime_shift) ||
        throw(ArgumentError("trend must be :const, :const_trend, or :regime_shift; got :$trend"))
    (0 < trim < 0.5) || throw(ArgumentError("trim must lie in (0, 0.5); got $trim"))
    cv_model = trend === :const ? :C : (trend === :const_trend ? :CT : :CS)

    n_obs, n_vars = size(Y)
    n_vars >= 2 || throw(ArgumentError("Need at least 2 columns (dependent + regressor)"))
    n_obs < 50 && throw(ArgumentError("Need at least 50 observations, got $n_obs"))
    _validate_data(Y, "Y")

    if lags isa Symbol
        lags ∈ (:aic, :bic, :hqic) ||
            throw(ArgumentError("lags must be a non-negative integer or :aic/:bic/:hqic; got :$lags"))
    else
        (0 <= lags <= n_obs - 15) ||
            throw(ArgumentError("lags must satisfy 0 <= lags <= n_obs - 15; got $lags"))
    end
    if !isnothing(max_lags)
        max_lags >= 0 || throw(ArgumentError("max_lags must be non-negative; got $max_lags"))
    end

    y = Y[:, 1]
    for j in 1:n_vars
        _validate_nonconstant_series(view(Y, :, j), "gregory_hansen_test")
    end
    X_regs = Y[:, 2:end]
    m = n_vars - 1

    max_p = isnothing(max_lags) ? floor(Int, 12 * (n_obs / 100)^0.25) : max_lags
    max_p = min(max_p, max(0, n_obs - 15))

    start_idx = max(2, ceil(Int, trim * n_obs))
    end_idx = min(n_obs - 1, floor(Int, (1 - trim) * n_obs))

    min_adf = T(Inf)
    min_zt = T(Inf)
    min_za = T(Inf)
    best_adf_break = start_idx
    best_zt_break = start_idx
    best_za_break = start_idx

    for tb in start_idx:end_idx
        DU = T.((1:n_obs) .> tb)

        Z = if trend == :const
            hcat(ones(T, n_obs), DU, X_regs)
        elseif trend == :const_trend
            hcat(ones(T, n_obs), T.(1:n_obs), DU, X_regs)
        else  # :regime_shift
            X_shift = X_regs .* DU
            hcat(ones(T, n_obs), DU, X_regs, X_shift)
        end

        beta = _singular_guard(() -> Z \ y, Z, "gregory_hansen_test",
                               "cointegrating design matrix is singular")
        resid_vec = y - Z * beta

        adf_stat, _ = _gh_adf_on_residuals(resid_vec, n_obs, max_p, lags, T)

        zt_stat, za_stat = _gh_pp_on_residuals(resid_vec, n_obs, T)

        if adf_stat < min_adf
            min_adf = adf_stat
            best_adf_break = tb
        end
        if zt_stat < min_zt
            min_zt = zt_stat
            best_zt_break = tb
        end
        if za_stat < min_za
            min_za = za_stat
            best_za_break = tb
        end
    end

    isinf(min_adf) && throw(SingularSystemError(
        "gregory_hansen_test: all candidate break/lag residual regressions are singular";
        cond=Inf))

    if m > 4
        @warn "Gregory-Hansen (1996) critical values are tabulated for m <= 4 regressors; clamping m=$m to 4"
    end
    m_clamped = clamp(m, 1, 4)
    cv_key = (cv_model, m_clamped)
    if haskey(GREGORY_HANSEN_CV, cv_key)
        adf_cv = Dict{Int,T}(k => T(v) for (k, v) in GREGORY_HANSEN_CV[cv_key][:ADF])
        za_cv = Dict{Int,T}(k => T(v) for (k, v) in GREGORY_HANSEN_CV[cv_key][:Za])
    else
        adf_cv = Dict{Int,T}(k => T(v) for (k, v) in GREGORY_HANSEN_CV[(cv_model, 1)][:ADF])
        za_cv = Dict{Int,T}(k => T(v) for (k, v) in GREGORY_HANSEN_CV[(cv_model, 1)][:Za])
    end

    adf_pval = _gh_pvalue(min_adf, adf_cv)
    zt_pval = _gh_pvalue(min_zt, adf_cv)
    za_pval = _gh_pvalue(min_za, za_cv)

    GregoryHansenResult{T}(min_adf, adf_pval, min_zt, zt_pval, min_za, za_pval,
                           best_adf_break, best_zt_break, best_za_break,
                           trend, m, adf_cv, za_cv, n_obs,
                           dates === nothing ? nothing : copy(dates))
end

function _gh_adf_build_X(resid_vec::AbstractVector{T}, dr::AbstractVector{T},
                         n::Int, p::Int, p_start::Int) where {T}
    nobs = n - 1 - p_start
    r_lag = resid_vec[(p_start+1):(n-1)]
    if p > 0
        X = Matrix{T}(undef, nobs, 1 + p)
        X[:, 1] = r_lag
        for j in 1:p
            X[:, 1+j] = dr[(p_start+1-j):(n-1-j)]
        end
        return X
    else
        return reshape(r_lag, :, 1)
    end
end

function _gh_adf_on_residuals(resid_vec::AbstractVector{T}, n::Int, max_p::Int,
                               lags_spec::Union{Int,Symbol}, ::Type{T}) where {T}
    dr = diff(resid_vec)
    max_p_eff = min(max_p, max(0, n - 12))

    best_p = if lags_spec isa Int
        lags_spec
    else
        lags_spec ∈ (:aic, :bic, :hqic) ||
            throw(ArgumentError("lags must be a non-negative integer or :aic/:bic/:hqic; got :$lags_spec"))
        nobs_ic = n - 1 - max_p_eff
        nobs_ic < 10 && return (T(Inf), 0)
        Y_ic = dr[(max_p_eff+1):end]
        best_ic = T(Inf)
        sel_p = -1
        for p in 0:max_p_eff
            X_ic = _gh_adf_build_X(resid_vec, dr, n, p, max_p_eff)
            k_params = size(X_ic, 2)
            nobs_ic <= k_params && continue
            F = qr(X_ic)
            r_diag = abs.(diag(F.R))
            (isempty(r_diag) || minimum(r_diag) <= eps(T) * maximum(r_diag) * max(nobs_ic, k_params)) && continue
            B = F \ Y_ic
            e = Y_ic .- X_ic * B
            ssr = dot(e, e)
            ssr > zero(T) || continue
            log_ssr = log(ssr / T(nobs_ic))
            ic = if lags_spec === :aic
                log_ssr + T(2) * T(k_params) / T(nobs_ic)
            elseif lags_spec === :bic
                log_ssr + log(T(nobs_ic)) * T(k_params) / T(nobs_ic)
            else  # :hqic
                log_ssr + T(2) * log(log(T(nobs_ic))) * T(k_params) / T(nobs_ic)
            end
            if ic < best_ic
                best_ic = ic
                sel_p = p
            end
        end
        sel_p < 0 && return (T(Inf), 0)
        sel_p
    end

    nobs = n - 1 - best_p
    nobs < 10 && return (T(Inf), best_p)
    Y_dep = dr[(best_p+1):end]
    X = _gh_adf_build_X(resid_vec, dr, n, best_p, best_p)
    nobs <= size(X, 2) && return (T(Inf), best_p)
    F = qr(X)
    R = UpperTriangular(F.R)
    r_diag = abs.(diag(R))
    (isempty(r_diag) || minimum(r_diag) <= T(1e-10) * maximum(r_diag)) && return (T(Inf), best_p)
    B = F \ Y_dep
    e = Y_dep .- X * B
    sigma2 = dot(e, e) / T(nobs - size(X, 2))
    R_inv = try
        inv(R)
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        return (T(Inf), best_p)
    end
    se1 = sqrt(max(sigma2 * sum(abs2, @view(R_inv[1, :])), zero(T)))
    stat = se1 > zero(T) ? B[1] / se1 : T(Inf)
    return (stat, best_p)
end

function _gh_pp_on_residuals(resid_vec::AbstractVector{T}, n::Int, ::Type{T}) where {T}
    e_lag = resid_vec[1:n-1]
    e_curr = resid_vec[2:n]
    nobs = n - 1

    Sll = dot(e_lag, e_lag)
    rho = dot(e_lag, e_curr) / Sll
    u = e_curr - rho * e_lag
    sigma2 = dot(u, u) / nobs

    bw = floor(Int, 4 * (nobs / 100)^0.25)
    gamma0 = sigma2
    lrv = gamma0
    for j in 1:bw
        w = 1 - j / (bw + 1)
        gamma_j = sum(u[j+1:nobs] .* u[1:nobs-j]) / nobs
        lrv += 2 * w * gamma_j
    end

    se_rho = sqrt(sigma2 / Sll)
    t_rho = (rho - 1) / se_rho
    lambda = (lrv - sigma2) / 2
    # Gregory & Hansen (1996) / Phillips & Ouliaris (1990) scale-invariant Z_t
    zt = sqrt(sigma2 / lrv) * t_rho - T(nobs) * lambda / (sqrt(lrv) * sqrt(Sll))

    za = nobs * (rho - 1) - lambda * T(nobs)^2 / Sll

    return (zt, za)
end

function _gh_pvalue(stat::T, cv::Dict{Int,T}) where {T}
    _interp_cv_pvalue_left(stat, (Float64(cv[1]), Float64(cv[5]), Float64(cv[10])),
                           (0.01, 0.05, 0.10); nonnegative=false)
end

test_gregory_hansen(Y::AbstractMatrix; kwargs...) = test_gregory_hansen(Float64.(Y); kwargs...)
