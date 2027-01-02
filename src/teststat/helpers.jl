# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Helper functions for unit root tests: critical values, p-values, bandwidth, regression matrices.
"""


# =============================================================================
# Critical Value & P-value Functions
# =============================================================================

# Exact asymptotic MacKinnon (1996) quantiles obtained by inverting `_mackinnon_pvalue`
# at α ∈ (0.01, 0.05, 0.10), computed once at load time for exact CV/p-value parity.
function _mackinnon_invert_alpha(regression::Symbol, alpha::Float64)
    lo = MACKINNON_PVAL_TAUMIN[regression] + 1e-6
    hi = isfinite(MACKINNON_PVAL_TAUMAX[regression]) ? MACKINNON_PVAL_TAUMAX[regression] - 1e-6 : 5.0
    for _ in 1:80
        mid = 0.5 * (lo + hi)
        if _mackinnon_pvalue(mid, regression) < alpha
            lo = mid
        else
            hi = mid
        end
    end
    return 0.5 * (lo + hi)
end

"""
    _mackinnon_pvalue(stat, regression) -> T

MacKinnon (1996) response-surface asymptotic p-value for the ADF/DF τ statistic (N=1).
Returns `p = Φ(P(τ))` where the polynomial link `P` is a quadratic for `τ ≤ τ*` and a
cubic above it, saturating to 0/1 outside the tabulated `[τ_min, τ_max]` range. The
Normal CDF here is the response-surface LINK, not a tail on the raw statistic (the
Dickey-Fuller limiting distribution is not Normal).
"""
function _mackinnon_pvalue(stat::T, regression::Symbol) where {T<:AbstractFloat}
    haskey(MACKINNON_PVAL_SMALLP, regression) ||
        throw(ArgumentError("regression must be :none, :constant, or :trend; got :$regression"))
    stat > MACKINNON_PVAL_TAUMAX[regression] && return one(T)
    stat < MACKINNON_PVAL_TAUMIN[regression] && return zero(T)
    poly = if stat <= MACKINNON_PVAL_TAUSTAR[regression]
        c = MACKINNON_PVAL_SMALLP[regression]
        c[1] + c[2] * stat + c[3] * stat^2
    else
        c = MACKINNON_PVAL_LARGEP[regression]
        c[1] + c[2] * stat + c[3] * stat^2 + c[4] * stat^3
    end
    T(cdf(Normal(), poly))
end

const _MACKINNON_ADF_ASYMP_CV = Dict{Symbol,Dict{Int,Float64}}(
    reg => Dict{Int,Float64}(
        1  => _mackinnon_invert_alpha(reg, 0.01),
        5  => _mackinnon_invert_alpha(reg, 0.05),
        10 => _mackinnon_invert_alpha(reg, 0.10),
    ) for reg in (:none, :constant, :trend)
)

"""
    adf_critical_values(regression, nobs, lags=0, TF=Float64; cv_method=:cheung_lai) -> Dict{Int,TF}

Compute ADF/PP critical values at 1%, 5%, and 10% levels.

- `cv_method=:cheung_lai` (default): finite-sample, lag-adjusted critical values anchored
  to MacKinnon (1996) asymptotic response-surface quantiles with Cheung and Lai (1995)
  `(1/T, p/T)` adjustments, aligned identically with [`adf_pvalue`](@ref) so
  `stat < cv[α] ⟺ pvalue < α` at every `(nobs, lags, regression, α)`.
- `cv_method=:mackinnon2010`: MacKinnon (2010) finite-sample response surface
  ``β_∞ + β_1/T + β_2/T^2 + β_3/T^3`` (Tables 2–3, `N = 1`, no lag adjustment).
"""
function adf_critical_values(regression::Symbol, nobs::Int, lags::Int=0,
                             ::Type{TF}=Float64;
                             cv_method::Symbol=:cheung_lai) where {TF<:AbstractFloat}
    validate_option(cv_method, "cv_method", (:cheung_lai, :mackinnon2010))
    haskey(MACKINNON_ADF_COEFS, regression) ||
        throw(ArgumentError("regression must be :none, :constant, or :trend; got :$regression"))
    n_eff = max(nobs, 10)
    if cv_method === :mackinnon2010
        coefs10 = MACKINNON_2010_ADF_COEFS[regression]
        return Dict{Int,TF}(
            level => TF(c[1] + c[2] / n_eff + c[3] / n_eff^2 + c[4] / n_eff^3)
            for (level, c) in coefs10
        )
    end
    coefs = MACKINNON_ADF_COEFS[regression]
    asymp = _MACKINNON_ADF_ASYMP_CV[regression]
    ratio = clamp(lags / n_eff, 0.0, 0.5)
    Dict{Int,TF}(
        level => TF(asymp[level] + c[2] / n_eff + c[3] / n_eff^2 + c[4] * ratio + c[5] * ratio^2)
        for (level, c) in coefs
    )
end

"""
    adf_pvalue(stat, regression, nobs, lags=0; cv_method=:cheung_lai) -> T

Response-surface p-value for the ADF and Phillips–Perron τ statistics.

- `cv_method=:cheung_lai` (default): finite-sample MacKinnon (1996) / Cheung and Lai (1995)
  aligned p-value ensuring `stat < adf_critical_values(...)[α]` if and only if
  `adf_pvalue(stat, ...) < α` at every `(nobs, lags, regression, α)`, converging to
  `_mackinnon_pvalue(stat, regression)` as `nobs → ∞`.
- `cv_method=:mackinnon2010`: asymptotic MacKinnon (1994, 1996) response-surface p-value
  (`_mackinnon_pvalue(stat, regression)`).
"""
function adf_pvalue(stat::T, regression::Symbol, nobs::Int, lags::Int=0;
                    cv_method::Symbol=:cheung_lai) where {T<:AbstractFloat}
    validate_option(cv_method, "cv_method", (:cheung_lai, :mackinnon2010))
    haskey(_MACKINNON_ADF_ASYMP_CV, regression) ||
        throw(ArgumentError("regression must be :none, :constant, or :trend; got :$regression"))
    isnan(stat) && return T(NaN)
    cv_method === :mackinnon2010 && return T(_mackinnon_pvalue(Float64(stat), regression))
    cv = adf_critical_values(regression, nobs, lags, Float64; cv_method=:cheung_lai)
    asymp = _MACKINNON_ADF_ASYMP_CV[regression]
    q1, q5, q10 = cv[1], cv[5], cv[10]
    a1, a5, a10 = asymp[1], asymp[5], asymp[10]
    s = Float64(stat)
    tau_eff = if s <= q5
        a1 + ((a5 - a1) / max(q5 - q1, eps(Float64))) * (s - q1)
    elseif s <= q10
        a5 + ((a10 - a5) / max(q10 - q5, eps(Float64))) * (s - q5)
    else
        a10 + (s - q10)
    end
    T(_mackinnon_pvalue(tau_eff, regression))
end

# =============================================================================
# Continuous Strictly-Monotone Probit CV-Table P-Value Interpolation
# =============================================================================

"""
    _interp_cv_pvalue_left(stat, cvs, probs; nonnegative=false) -> T

Continuous, strictly increasing p-value over `(0, 1)` for a left-tailed statistic
(`cvs[1] < cvs[2] < ... < cvs[K]`, `probs[1] < ... < probs[K]`) using probit-space
piecewise-linear interpolation anchored identically at all tabulated quantiles and smooth
probit tail extrapolation beyond `cvs[1]` and `cvs[K]`.
"""
function _interp_cv_pvalue_left(stat::T, cvs::NTuple{K,Float64}, probs::NTuple{K,Float64};
                                nonnegative::Bool=false) where {T<:AbstractFloat, K}
    isnan(stat) && return T(NaN)
    s = Float64(stat)
    zs = ntuple(i -> quantile(Normal(), probs[i]), K)
    if s <= cvs[1]
        slope_lo = (zs[2] - zs[1]) / max(cvs[2] - cvs[1], eps(Float64))
        z = zs[1] + slope_lo * (s - cvs[1])
        return T(cdf(Normal(), z))
    elseif s >= cvs[K]
        slope_hi = (zs[K] - zs[K - 1]) / max(cvs[K] - cvs[K - 1], eps(Float64))
        if !nonnegative && cvs[K] < 0.0
            # Ensure smooth non-rejection tail reaches > 0.50 at stat == 0
            slope_hi = max(slope_hi, (0.5 - zs[K]) / (-cvs[K]))
        end
        z = zs[K] + slope_hi * (s - cvs[K])
        return T(cdf(Normal(), z))
    else
        @inbounds for i in 1:(K - 1)
            if s <= cvs[i + 1]
                w = (s - cvs[i]) / max(cvs[i + 1] - cvs[i], eps(Float64))
                z = zs[i] + w * (zs[i + 1] - zs[i])
                return T(cdf(Normal(), z))
            end
        end
        return T(probs[K])
    end
end

"""
    _interp_cv_pvalue_right(stat, cvs, probs; nonnegative=true) -> T

Continuous, strictly decreasing p-value over `(0, 1)` for a right-tailed statistic
(`cvs[1] < cvs[2] < ... < cvs[K]`, `probs[1] > ... > probs[K]`) using probit-space
piecewise-linear interpolation anchored identically at all tabulated quantiles. When
`nonnegative=true` and `cvs[1] > 0`, the lower tail `0 < stat < cvs[1]` uses a C¹-matched
log-probit decay approaching `1.0` smoothly as `stat → 0⁺`.
"""
function _interp_cv_pvalue_right(stat::T, cvs::NTuple{K,Float64}, probs::NTuple{K,Float64};
                                 nonnegative::Bool=true) where {T<:AbstractFloat, K}
    isnan(stat) && return T(NaN)
    s = Float64(stat)
    zs = ntuple(i -> quantile(Normal(), 1.0 - probs[i]), K)
    if s >= cvs[K]
        slope_hi = (zs[K] - zs[K - 1]) / max(cvs[K] - cvs[K - 1], eps(Float64))
        z = zs[K] + slope_hi * (s - cvs[K])
        return T(ccdf(Normal(), z))
    elseif s <= cvs[1]
        slope_lo = (zs[2] - zs[1]) / max(cvs[2] - cvs[1], eps(Float64))
        if nonnegative && cvs[1] > 0.0
            s <= 0.0 && return one(T)
            s_log = cvs[1] * slope_lo
            z = zs[1] + s_log * log(s / cvs[1])
            return T(ccdf(Normal(), z))
        else
            z = zs[1] + slope_lo * (s - cvs[1])
            return T(ccdf(Normal(), z))
        end
    else
        @inbounds for i in 1:(K - 1)
            if s <= cvs[i + 1]
                w = (s - cvs[i]) / max(cvs[i + 1] - cvs[i], eps(Float64))
                z = zs[i] + w * (zs[i + 1] - zs[i])
                return T(ccdf(Normal(), z))
            end
        end
        return T(probs[K])
    end
end

"""Continuous strictly-monotone p-value for KPSS test (right-tailed)."""
function kpss_pvalue(stat::T, regression::Symbol) where {T<:AbstractFloat}
    cv = KPSS_CRITICAL_VALUES[regression]
    _interp_cv_pvalue_right(stat, (Float64(cv[10]), Float64(cv[5]), Float64(cv[1])),
                            (0.10, 0.05, 0.01); nonnegative=true)
end

"""Continuous strictly-monotone p-value for Zivot-Andrews test (left-tailed)."""
function za_pvalue(stat::T, regression::Symbol) where {T<:AbstractFloat}
    cv = ZA_CRITICAL_VALUES[regression]
    _interp_cv_pvalue_left(stat, (Float64(cv[1]), Float64(cv[5]), Float64(cv[10])),
                           (0.01, 0.05, 0.10); nonnegative=false)
end

"""Continuous strictly-monotone p-value for Ng-Perron tests (left-tailed)."""
function _ngperron_pvalue(stat::T, regression::Symbol, test::Symbol) where {T<:AbstractFloat}
    cv = NGPERRON_CRITICAL_VALUES[regression][test]
    nonneg = !(test in (:MZa, :MZt))
    _interp_cv_pvalue_left(stat, (Float64(cv[1]), Float64(cv[5]), Float64(cv[10])),
                           (0.01, 0.05, 0.10); nonnegative=nonneg)
end

"""
    _ng_perron_pvalues(r::NgPerronResult) -> NTuple{4,Float64}

Continuous strictly-increasing probit-interpolated p-values for `(MZa, MZt, MSB, MPT)`
evaluated directly against `r.critical_values`. All four Ng–Perron (2001) statistics are
left-tailed (`cv[1] < cv[5] < cv[10]`).
"""
function _ng_perron_pvalues(r::NgPerronResult)
    _m_stat_pvalues(r.MZa, r.MZt, r.MSB, r.MPT, r.critical_values)
end

"""
    _dfgls_m_pvalues(r::DFGLSResult) -> NTuple{4,Float64}

Continuous strictly-increasing probit-interpolated p-values for the four MGLS statistics
`(MZa, MZt, MSB, MPT)` stored in `r`, evaluated directly against `r.mgls_critical_values`.
All four statistics are left-tailed (`cv[1] < cv[5] < cv[10]`).
"""
function _dfgls_m_pvalues(r::DFGLSResult)
    _m_stat_pvalues(r.MZa, r.MZt, r.MSB, r.MPT, r.mgls_critical_values)
end

function _m_stat_pvalues(mza, mzt, msb, mpt, cvs::Dict{Symbol,<:Dict{Int,<:Real}})
    p_one(val, key, nonneg) = let cv = cvs[key]
        _interp_cv_pvalue_left(
            Float64(val),
            (Float64(cv[1]), Float64(cv[5]), Float64(cv[10])),
            (0.01, 0.05, 0.10);
            nonnegative=nonneg,
        )
    end
    return (
        p_one(mza, :MZa, false),
        p_one(mzt, :MZt, false),
        p_one(msb, :MSB, true),
        p_one(mpt, :MPT, true),
    )
end

"""
    _hegy_pvalues(r::HEGYResult) -> Vector{Float64}

Probit-interpolated p-values aligned 1-to-1 with the rows of the HEGY table:
`[t(0), t(π), F(ω₁), ..., F(ω_m), F_seasonal, F_all]` (length `2 + length(r.pair_F) + 2`).
`t(0)` and `t(π)` are left-tailed against `r.t_zero_cv` and `r.t_nyquist_cv`; each
conjugate harmonic pair `F(ω_i)` is right-tailed against `r.pair_F_cv`. The untabulated
joint rows `F_seasonal` and `F_all` return `NaN` rather than an invalid classical `F`
approximation.
"""
function _hegy_pvalues(r::HEGYResult)
    out = Vector{Float64}(undef, 2 + length(r.pair_F) + 2)
    cv0 = r.t_zero_cv
    cvp = r.t_nyquist_cv
    cvf = r.pair_F_cv
    out[1] = _interp_cv_pvalue_left(
        Float64(r.t_zero),
        (Float64(cv0[1]), Float64(cv0[5]), Float64(cv0[10])),
        (0.01, 0.05, 0.10);
        nonnegative=false,
    )
    out[2] = _interp_cv_pvalue_left(
        Float64(r.t_nyquist),
        (Float64(cvp[1]), Float64(cvp[5]), Float64(cvp[10])),
        (0.01, 0.05, 0.10);
        nonnegative=false,
    )
    for (i, F) in enumerate(r.pair_F)
        out[2 + i] = _interp_cv_pvalue_right(
            Float64(F),
            (Float64(cvf[10]), Float64(cvf[5]), Float64(cvf[1])),
            (0.10, 0.05, 0.01);
            nonnegative=true,
        )
    end
    out[end - 1] = NaN
    out[end] = NaN
    return out
end

# =============================================================================
# Stock & Yogo (2005) and Montiel Olea & Pflueger (2013) Weak-IV Helpers
# =============================================================================

"""
    _stock_yogo_bias_cv(n_endog, n_instruments, TF=Float64) -> Union{Dict{Int,TF},Nothing}

Look up Stock and Yogo (2005, Table 5.1) critical values for maximal 2SLS relative bias
(keys `5, 10, 20, 30` percent, 5% test level). Returns `nothing` when undefined or outside
the tabulated range (`n_endog ∈ 1:3`, `n_endog + 2 <= n_instruments <= 30`).
"""
function _stock_yogo_bias_cv(n_endog::Int, n_instruments::Int,
                             ::Type{TF}=Float64) where {TF<:AbstractFloat}
    sub = get(STOCK_YOGO_BIAS_CV, n_endog, nothing)
    sub === nothing && return nothing
    row = get(sub, n_instruments, nothing)
    row === nothing && return nothing
    return Dict{Int,TF}(5 => TF(row[1]), 10 => TF(row[2]), 20 => TF(row[3]), 30 => TF(row[4]))
end

"""
    _stock_yogo_size_cv(n_endog, n_instruments, TF=Float64) -> Union{Dict{Int,TF},Nothing}

Look up Stock and Yogo (2005, Table 5.2) critical values for maximal size distortion of a
nominal 5% 2SLS Wald test (keys `10, 15, 20, 25` percent). Returns `nothing` outside the
tabulated range (`n_endog ∈ 1:2`, `n_endog <= n_instruments <= 30`).
"""
function _stock_yogo_size_cv(n_endog::Int, n_instruments::Int,
                             ::Type{TF}=Float64) where {TF<:AbstractFloat}
    sub = get(STOCK_YOGO_SIZE_CV, n_endog, nothing)
    sub === nothing && return nothing
    row = get(sub, n_instruments, nothing)
    row === nothing && return nothing
    return Dict{Int,TF}(10 => TF(row[1]), 15 => TF(row[2]), 20 => TF(row[3]), 25 => TF(row[4]))
end

"""
    _mop_effective_df(W_tilde, q; tau=0.10) -> Float64

Montiel Olea and Pflueger (2013, Theorem 1 & Section 3.3) effective degrees of freedom
``K_{\\text{eff}} = \\frac{[\\operatorname{tr}(\\tilde W)]^2 (1 + 2x)}{\\operatorname{tr}(\\tilde W^2) + 2 x \\operatorname{tr}(\\tilde W) \\lambda_{\\max}(\\tilde W)}``
with ``x = 1/\\tau``, for the symmetric PSD normalized covariance matrix ``\\tilde W = Q_{ZZ}^{1/2} V_{\\hat\\pi} Q_{ZZ}^{1/2}``.
Reduces identically to `1.0` when `q == 1` and to `q` under homoskedasticity.
"""
function _mop_effective_df(W_tilde::AbstractMatrix{<:Real}, q::Int; tau::Float64=0.10)
    q <= 1 && return 1.0
    eigs = max.(Float64.(eigvals(Symmetric(Matrix{Float64}(W_tilde)))), 0.0)
    tr1 = sum(eigs)
    tr2 = sum(abs2, eigs)
    lmax = isempty(eigs) ? 0.0 : maximum(eigs)
    (tr1 > 0.0 && tr2 > 0.0) || return Float64(q)
    x = 1.0 / tau
    k_eff = (tr1^2 * (1.0 + 2.0 * x)) / (tr2 + 2.0 * x * tr1 * lmax)
    return clamp(k_eff, 1.0, Float64(q))
end

"""
    _mop_simplified_cv(k_eff; tau=0.10, alpha=0.05) -> Float64

Simplified Montiel Olea and Pflueger (2013, Section 3.3) critical value for the effective
first-stage ``F`` statistic via the scaled noncentral chi-squared distribution
``\\chi^2_{1-\\alpha}(K_{\\text{eff}}, K_{\\text{eff}} / \\tau) / K_{\\text{eff}}``.
At `K_eff = 1, tau = 0.10, alpha = 0.05`, yields `23.109` (≈ `23.11`).
"""
function _mop_simplified_cv(k_eff::Real; tau::Float64=0.10, alpha::Float64=0.05)
    k = max(Float64(k_eff), 1.0)
    return quantile(NoncentralChisq(k, k / tau), 1.0 - alpha) / k
end

# =============================================================================
# ADF Lag Selection & Regression Matrix
# =============================================================================

"""
Compute the optimal ADF augmentation lag by information criterion.

All candidate lags are scored on a SINGLE fixed sample of `(n-1)-max_lags` observations
(Ng & Perron 1995), so the AIC/BIC/HQIC are comparable across candidates — scoring each
`p` on its own `(n-1)-p` sample (dropping `p` leading rows) compares criteria across
different sample sizes and biases the choice toward too-few lags. The final ADF statistic
is then computed by `adf_test` on the selected lag's natural sample (standard
post-selection ADF convention).
"""
function adf_select_lags(y::AbstractVector{T}, max_lags::Int, regression::Symbol,
                         criterion::Symbol) where {T<:AbstractFloat}
    criterion in (:aic, :bic, :hqic) || throw(ArgumentError(
        "criterion must be :aic, :bic, or :hqic; got :$criterion"))
    n = length(y)
    dy = diff(y)

    # Coefficient count for a candidate with p lagged differences (matches _build_adf_matrix)
    base = regression == :none ? 1 : regression == :constant ? 2 : 3
    ncoef(p) = base + p

    # Cap max_lags so the LARGEST model keeps ≥1 residual df on the fixed sample
    while max_lags > 0 && (n - 1 - max_lags) - ncoef(max_lags) < 1
        max_lags -= 1
    end
    nobs_fixed = n - 1 - max_lags
    nobs_fixed < 10 && return 0   # degenerate short series ⇒ no augmentation

    # Fixed dependent rows: dy observations (max_lags+1 : n-1), identical span for every p
    Y = dy[(max_lags+1):end]

    best_ic = T(Inf)
    best_lag = 0
    for p in 0:max_lags
        # Right-aligned design has (n-1)-p rows ending at dy[n-1]; drop the leading
        # (max_lags-p) rows so every candidate uses the same time span as Y.
        Xfull = _build_adf_matrix(y, dy, p, regression)
        ndrop = max_lags - p
        X = Matrix{T}(@view Xfull[(ndrop+1):end, :])

        k = size(X, 2)
        # Column-normalize before QR so mixed-scale columns (e.g. intercept 1 vs 1e-16 series)
        # remain strictly scale-invariant without false rank-deficiency rejection.
        col_norms = T[norm(@view X[:, j]) for j in 1:k]
        any(==(zero(T)), col_norms) && continue
        Xn = Matrix{T}(undef, nobs_fixed, k)
        @inbounds for j in 1:k
            inv_c = one(T) / col_norms[j]
            for i in 1:nobs_fixed
                Xn[i, j] = X[i, j] * inv_c
            end
        end
        F = qr(Xn)
        r_diag = abs.(diag(F.R))
        (isempty(r_diag) || minimum(r_diag) <= eps(T) * max(nobs_fixed, k)) && continue
        B_n = F \ Y
        resid = Y - Xn * B_n
        sse = sum(abs2, resid)
        # MLE residual variance σ̂² = SSE / N so -2ll + 2k penalizes k by 2k (not 3k)
        sigma2 = sse / T(nobs_fixed)
        (!isfinite(sigma2) || sigma2 <= zero(T)) && continue

        ll = -T(nobs_fixed) / T(2) * (log(T(2π)) + log(sigma2) + one(T))
        ic = if criterion === :aic
            -T(2) * ll + T(2) * T(k)
        elseif criterion === :bic
            -T(2) * ll + T(k) * log(T(nobs_fixed))
        else  # :hqic
            -T(2) * ll + T(2) * T(k) * log(log(T(nobs_fixed)))
        end

        if ic < best_ic
            best_ic = ic
            best_lag = p
        end
    end

    best_lag
end

"""Build ADF regression matrix."""
function _build_adf_matrix(y::AbstractVector{T}, dy::AbstractVector{T},
                           lags::Int, regression::Symbol) where {T<:AbstractFloat}
    n = length(dy)
    nobs = n - lags

    # y_{t-1} column
    y_lag = y[(lags+1):(n)]

    # Lagged differences
    if lags > 0
        dy_lags = Matrix{T}(undef, nobs, lags)
        for j in 1:lags
            dy_lags[:, j] = dy[(lags+1-j):(n-j)]
        end
    end

    # Build design matrix based on regression type
    if regression == :none
        X = lags > 0 ? hcat(y_lag, dy_lags) : reshape(y_lag, :, 1)
    elseif regression == :constant
        ones_col = ones(T, nobs)
        X = lags > 0 ? hcat(ones_col, y_lag, dy_lags) : hcat(ones_col, y_lag)
    else  # :trend
        ones_col = ones(T, nobs)
        trend = T.(1:nobs)
        X = lags > 0 ? hcat(ones_col, trend, y_lag, dy_lags) : hcat(ones_col, trend, y_lag)
    end

    X
end

# =============================================================================
# Long-run Variance Estimation
# =============================================================================

"""Compute Newey-West bandwidth using Andrews (1991) AR(1) rule."""
function _nw_bandwidth(resid::AbstractVector{T}) where {T<:AbstractFloat}
    n = length(resid)
    n < 3 && return 1
    # AR(1) approximation for bandwidth
    rho = cor(@view(resid[1:end-1]), @view(resid[2:end]))
    isfinite(rho) || return 1
    rho = clamp(rho, T(-0.99), T(0.99))
    # Andrews (1991) optimal bandwidth for Bartlett kernel
    bw = floor(Int, T(1.1447) * (4 * rho^2 / (1 - rho^2)^2 * n)^(one(T) / 3))
    max(1, min(bw, n - 1))
end

"""
    _long_run_variance(resid::AbstractVector{T}, bandwidth::Int; demean::Bool=true) -> T

Compute the Bartlett-kernel (Newey–West) long-run variance of `resid` with truncation
lag `bandwidth`. When `demean=true` (default), `resid` is centered consistently before
computing both `γ_0` and all autocovariances `γ_j` (`j = 1:min(bandwidth, n - 1)`),
preventing centered/uncentered mixing bias and guaranteeing non-negativity.
"""
function _long_run_variance(resid::AbstractVector{T}, bandwidth::Int;
                            demean::Bool=true) where {T<:AbstractFloat}
    bandwidth < 0 && throw(ArgumentError("bandwidth must be non-negative; got $bandwidth"))
    n = length(resid)
    n == 0 && return zero(T)
    r = demean ? (resid .- mean(resid)) : resid
    gamma0 = dot(r, r) / T(n)

    lrv = gamma0
    jmax = min(bandwidth, n - 1)
    @inbounds for j in 1:jmax
        weight = one(T) - T(j) / T(bandwidth + 1)  # Bartlett kernel
        gamma_j = dot(@view(r[1:(n - j)]), @view(r[(1 + j):n])) / T(n)
        lrv += 2 * weight * gamma_j
    end

    return max(lrv, zero(T))
end

# =============================================================================
# Regression Name Helper
# =============================================================================

"""Helper function to format regression specification name."""
function _regression_name(regression::Symbol)
    if regression == :none
        return "None"
    elseif regression == :constant
        return "Constant"
    elseif regression == :trend
        return "Constant + Trend"
    elseif regression == :both
        return "Constant + Trend"
    else
        return string(regression)
    end
end

# =============================================================================
# Critical Value Helpers for New Tests
# =============================================================================

"""Compute DF-GLS critical values via response surface (guarded against small-T turning points)."""
function _dfgls_critical_values(regression::Symbol, nobs::Int, lags::Int, ::Type{TF}=Float64) where {TF<:AbstractFloat}
    coefs = DFGLS_RSF_COEFS[regression]
    # ERS (1996) Table 1 starts at T = 50; DFGLS_RSF_COEFS[:trend] has positive 1/T² terms
    # whose quadratic vertices lie at T ≈ 21–46, so clamp T >= 50 for :trend (T >= 20 for :constant).
    n_rsf = regression === :trend ? max(nobs, 50) : max(nobs, 20)
    invT = 1.0 / n_rsf
    pT = clamp(lags / n_rsf, 0.0, 0.5)
    Dict{Int,TF}(
        level => TF(c[1] + c[2]*invT + c[3]*invT^2 + c[4]*invT^3 + c[5]*invT^4 +
                     c[6]*pT + c[7]*pT^2 + c[8]*pT^3 + c[9]*pT^4)
        for (level, c) in coefs
    )
end

"""
    _interp_cv_row(table, Tgrid, n) -> NTuple{4,Float64}

Interpolate a simulated critical-value table (rows = `Tgrid`, columns =
1%, 2.5%, 5%, 10%) at sample size `n`, linearly in 1/T. Outside the grid the
end rows are used unchanged rather than extrapolated.
"""
function _interp_cv_row(table::Matrix{Float64}, Tgrid::NTuple{G,Int}, n::Int) where {G}
    row(i) = (table[i,1], table[i,2], table[i,3], table[i,4])
    n <= Tgrid[1] && return row(1)
    n >= Tgrid[G] && return row(G)
    j = 1
    while j < G - 1 && n > Tgrid[j+1]
        j += 1
    end
    x, x0, x1 = 1/n, 1/Tgrid[j], 1/Tgrid[j+1]
    w = (x - x1) / (x0 - x1)                      # w = 1 at Tgrid[j], 0 at Tgrid[j+1]
    a, b = row(j), row(j+1)
    ntuple(i -> w * a[i] + (1 - w) * b[i], 4)
end

"""Build the 1%/5%/10% dict carried by a unit-root result from a 4-quantile row."""
_cv_dict(row::NTuple{4,Float64}, ::Type{TF}) where {TF<:AbstractFloat} =
    Dict{Int,TF}(1 => TF(row[1]), 5 => TF(row[3]), 10 => TF(row[4]))

"""
    _lm_unitroot_cv_row(breaks, n, regression) -> NTuple{4,Float64}

Simulated (1%, 2.5%, 5%, 10%) critical values of the minimised LM statistic for
a series of length `n`, interpolated in 1/T. Every (breaks, regression) pair has
its own table: the no-break `:level` design is Schmidt-Phillips intercept-only,
`:both` adds the trend, and the break designs are Lee-Strazicich Models A and C.
See `LM_UNITROOT_SIM_CV` for how the tables were generated and what they are
conditional on.
"""
function _lm_unitroot_cv_row(breaks::Int, n::Int, regression::Symbol=:level)
    key = (breaks, regression == :both ? :both : :level)
    _interp_cv_row(LM_UNITROOT_SIM_CV[key], BREAK_TEST_SIM_T, n)
end

"""Compute LM unit root 1%/5%/10% critical values (see `_lm_unitroot_cv_row`)."""
_lm_unitroot_critical_values(breaks::Int, n::Int, regression::Symbol=:level,
                             ::Type{TF}=Float64) where {TF<:AbstractFloat} =
    _cv_dict(_lm_unitroot_cv_row(breaks, n, regression), TF)

"""
    _break_test_pvalue(stat, row) -> T

Continuous, strictly increasing probit-interpolated p-value over `(0, 1)` for a minimised
break-search statistic from its simulated `(1%, 2.5%, 5%, 10%)` quantile row.
"""
function _break_test_pvalue(stat::T, row::NTuple{4,Float64}) where {T<:AbstractFloat}
    _interp_cv_pvalue_left(stat, row, (0.01, 0.025, 0.05, 0.10); nonnegative=false)
end

"""Get sample bracket for Fourier critical values."""
function _fourier_sample_bracket(n::Int)
    n <= 150 ? 1 : n <= 349 ? 2 : n <= 500 ? 3 : 4
end

"""
    _adf_2break_cv_row(model, n) -> NTuple{4,Float64}

Simulated (1%, 2.5%, 5%, 10%) critical values of the minimised two-break ADF
statistic for a series of length `n`, interpolated in 1/T. See
`ADF_2BREAK_SIM_CV` for the generation parameters.
"""
_adf_2break_cv_row(model::Symbol, n::Int) =
    _interp_cv_row(ADF_2BREAK_SIM_CV[model == :both ? :both : :level],
                   BREAK_TEST_SIM_T, n)

"""Compute two-break ADF 1%/5%/10% critical values (see `_adf_2break_cv_row`)."""
_adf_2break_cv(model::Symbol, n::Int, ::Type{TF}=Float64) where {TF<:AbstractFloat} =
    _cv_dict(_adf_2break_cv_row(model, n), TF)

"""Get ERS Pt critical values by interpolating sample size."""
function _ers_pt_critical_values(regression::Symbol, nobs::Int, ::Type{TF}=Float64) where {TF<:AbstractFloat}
    table = ERS_PT_CV[regression]
    key = nobs <= 50 ? 50 : nobs <= 100 ? 100 : nobs <= 200 ? 200 : 500
    Dict{Int,TF}(k => TF(v) for (k, v) in table[key])
end

"""
Get HEGY seasonal unit-root critical values. Returns a tuple
`(t_zero_cv, t_nyquist_cv, pair_F_cv)` of (1%,5%,10%) dicts for the given
`frequency` (4 or 12) and `deterministic` case. Published (HEGY 1990 quarterly /
Beaulieu-Miron 1993 monthly) — see `critical_values.jl`.
"""
function _hegy_critical_values(frequency::Int, deterministic::Symbol,
                               ::Type{TF}=Float64) where {TF<:AbstractFloat}
    table = frequency == 4 ? HEGY_CV_QUARTERLY : HEGY_CV_MONTHLY
    # Fall back to the fullest deterministic case if an exotic one is requested.
    case = haskey(table, deterministic) ? deterministic : :const_trend_seas
    block = table[case]
    tz = Dict{Int,TF}(k => TF(v) for (k, v) in block[:t_zero])
    tn = Dict{Int,TF}(k => TF(v) for (k, v) in block[:t_nyquist])
    pf = Dict{Int,TF}(k => TF(v) for (k, v) in block[:pair_F])
    return (tz, tn, pf)
end

# =============================================================================
# Guarded OLS / QR Helpers (DIAG-04 #981)
# =============================================================================

"""
    _equilibrate_columns(X::AbstractMatrix{T}) -> (ok, Xn, col_norms)

Normalize each column of `X` to unit Euclidean norm so QR rank checks and OLS
solves are strictly invariant to arbitrary column rescaling.
"""
function _equilibrate_columns(X::AbstractMatrix{T}) where {T<:AbstractFloat}
    m_rows, k = size(X)
    col_norms = Vector{T}(undef, k)
    Xn = Matrix{T}(undef, m_rows, k)
    @inbounds for j in 1:k
        cn = norm(@view X[:, j])
        if !(cn > zero(T) && isfinite(cn))
            return false, Xn, col_norms
        end
        col_norms[j] = cn
        inv_c = one(T) / cn
        for i in 1:m_rows
            Xn[i, j] = X[i, j] * inv_c
        end
    end
    return true, Xn, col_norms
end

"""
    _assert_full_rank_qr(X::AbstractMatrix{T}, caller::AbstractString) -> (qrX, R_mat)

Verify via column-normalized QR that `X` has full column rank, throwing
`ArgumentError` if `size(X, 1) < size(X, 2)` and `SingularSystemError` with
`cond(Xn)` when any column collapses within `max(1e-11, 100 * eps(T))`.
"""
function _assert_full_rank_qr(X::AbstractMatrix{T}, caller::AbstractString) where {T<:AbstractFloat}
    m_rows, k = size(X)
    m_rows < k && throw(ArgumentError("$caller: insufficient observations ($m_rows) for $k regressors"))
    ok, Xn, _ = _equilibrate_columns(X)
    tol_r = max(T(1e-11), T(100) * eps(T))
    if !ok
        c = try Float64(cond(X)) catch _err; _is_numerical_fallback_error(_err) || rethrow(_err); Inf end
        throw(SingularSystemError(
            "$caller: design matrix is singular or rank-deficient"; cond=c))
    end
    qrXn = qr(Xn)
    Rdiag = abs.(diag(qrXn.R))
    if isempty(Rdiag) || !all(isfinite, Rdiag) || maximum(Rdiag) == zero(T) ||
       any(d -> d <= tol_r, Rdiag)
        c = try Float64(cond(Xn)) catch _err; _is_numerical_fallback_error(_err) || rethrow(_err); Inf end
        throw(SingularSystemError(
            "$caller: design matrix is singular or rank-deficient"; cond=c))
    end
    qrX = qr(X)
    return qrX, Matrix(qrX.R)
end

"""
    _equilibrated_qr_ols(X::AbstractMatrix{T}, Y::AbstractVector{T}, caller::AbstractString; tol=nothing) -> (B, XtX_inv)

Solve OLS `Y ≈ X * B` via column-equilibrated QR factorization and compute
`(X'X)⁻¹ = D⁻¹ R_n⁻¹ R_n⁻ᵀ D⁻¹` where `D = Diagonal(col_norms)`, ensuring strict
invariance to arbitrary column rescaling (`1e-15..1e+15` and beyond).
"""
function _equilibrated_qr_ols(X::AbstractMatrix{T}, Y::AbstractVector{T},
                              caller::AbstractString;
                              tol::Union{Nothing,T}=nothing) where {T<:AbstractFloat}
    m_rows, k = size(X)
    m_rows < k && throw(ArgumentError("$caller: insufficient observations ($m_rows) for $k regressors"))
    ok, Xn, col_norms = _equilibrate_columns(X)
    tol_r = tol === nothing ? max(T(1e-11), T(100) * eps(T)) : tol
    if !ok
        c = try Float64(cond(X)) catch _err; _is_numerical_fallback_error(_err) || rethrow(_err); Inf end
        throw(SingularSystemError(
            "$caller: design matrix is singular or rank-deficient"; cond=c))
    end
    qrX = qr(Xn)
    R_mat = Matrix(qrX.R)
    Rdiag = abs.(diag(R_mat))
    if isempty(Rdiag) || !all(isfinite, Rdiag) || maximum(Rdiag) == zero(T) ||
       any(d -> d <= tol_r, Rdiag)
        c = try Float64(cond(Xn)) catch _err; _is_numerical_fallback_error(_err) || rethrow(_err); Inf end
        throw(SingularSystemError(
            "$caller: design matrix is singular or rank-deficient"; cond=c))
    end
    B_n = _singular_guard(() -> qrX \ Y, Xn, caller,
                          "design matrix is singular in QR solve")
    Rinv = _singular_guard(() -> inv(UpperTriangular(R_mat)), Xn, caller,
                           "upper triangular QR factor is singular")
    inv_c = one(T) ./ col_norms
    B = B_n .* inv_c
    Rinv_scaled = inv_c .* Rinv
    XtX_inv = Rinv_scaled * Rinv_scaled'
    return B, XtX_inv
end

"""
    _equilibrated_qr_log_sigma2(X, Y; tol=nothing) -> Union{Nothing,T}

Scale-invariant column-equilibrated QR evaluation of `log(SSR / n)` for lag-selection
information criteria on a fixed dependent vector `Y`. Returns `nothing` on rank-deficient
or degenerate regressions.
"""
function _equilibrated_qr_log_sigma2(X::AbstractMatrix{T}, Y::AbstractVector{T};
                                     tol::Union{Nothing,T}=nothing) where {T<:AbstractFloat}
    n, k = size(X)
    (n <= k || k < 1) && return nothing
    ok, Xn, _ = _equilibrate_columns(X)
    ok || return nothing
    y_scale = maximum(abs, Y)
    (y_scale > zero(T) && isfinite(y_scale)) || return nothing
    Ys = Y ./ y_scale
    tol_r = tol === nothing ? max(T(1e-12), eps(T) * T(max(n, k))) : tol
    F = qr(Xn)
    r_diag = abs.(diag(F.R))
    (isempty(r_diag) || !all(isfinite, r_diag) || minimum(r_diag) <= tol_r) && return nothing
    B_n = F \ Ys
    resid = Ys .- Xn * B_n
    ssr = dot(resid, resid)
    (ssr > zero(T) && isfinite(ssr)) ? log(ssr / T(n)) : nothing
end

"""
    _equilibrated_qr_tstat(X, Y, target_idx; tol=..., fail_val=T(Inf)) -> T

Compute the OLS t-statistic on column `target_idx` via column-equilibrated QR with
`Y` rescaled by `maximum(abs, Y)`. Both column norms and `y_scale` cancel analytically,
guaranteeing scale invariance across the full floating-point range.
"""
function _equilibrated_qr_tstat(X::AbstractMatrix{T}, Y::AbstractVector{T},
                                target_idx::Int;
                                tol::T=max(T(1e-11), T(100) * eps(T)),
                                fail_val::T=T(Inf)) where {T<:AbstractFloat}
    n, k = size(X)
    (n <= k || k < 1 || !(1 <= target_idx <= k)) && return fail_val
    ok, Xn, _ = _equilibrate_columns(X)
    ok || return fail_val
    y_scale = maximum(abs, Y)
    (y_scale > zero(T) && isfinite(y_scale)) || return fail_val
    Ys = Y ./ y_scale
    F = qr(Xn)
    R = UpperTriangular(F.R)
    r_diag = abs.(diag(R))
    (isempty(r_diag) || !all(isfinite, r_diag) || minimum(r_diag) <= tol) && return fail_val
    B_n = F \ Ys
    resid = Ys .- Xn * B_n
    sigma2 = dot(resid, resid) / T(n - k)
    (sigma2 > zero(T) && isfinite(sigma2)) || return fail_val
    R_inv = try
        inv(R)
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        return fail_val
    end
    v = sigma2 * sum(abs2, @view(R_inv[target_idx, :]))
    (v > zero(T) && isfinite(v)) || return fail_val
    return B_n[target_idx] / sqrt(v)
end

"""
    _guarded_qr_ols(X::AbstractMatrix{T}, Y::AbstractVector{T}, caller::AbstractString) -> (B, XtX_inv)

Solve OLS `Y ≈ X * B` via column-equilibrated QR factorization and compute
`(X'X)⁻¹ = D⁻¹ R_n⁻¹ R_n⁻ᵀ D⁻¹`, verifying full column rank and wrapping solves/inversions
in [`_singular_guard`](@ref).
"""
_guarded_qr_ols(X::AbstractMatrix{T}, Y::AbstractVector{T},
                caller::AbstractString) where {T<:AbstractFloat} =
    _equilibrated_qr_ols(X, Y, caller)

# =============================================================================
# Shared GLS-ADF Lag Selection (MAIC/AIC/BIC/HQIC) & AR Spectral Density s²_AR
# (Ng & Perron 2001, Econometrica 69(6), eqs. 6 & 9; Perron & Ng 1998)
# =============================================================================

"""
    _gls_adf_select_lags(y_d, max_p, criterion; caller="gls_adf", y_ols=nothing) -> Int

Select augmenting lag order `p ∈ 0:max_p` on a fixed common sample `(max_p+1):(n-1)` from
the detrended ADF regression `Δỹ_t = b_0 ỹ_{t-1} + Σ_{j=1}^p b_j Δỹ_{t-j} + e_t` using
`:maic` (Ng & Perron 2001, eq. 9; Perron & Qu 2007 OLS-detrended modification when `y_ols`
is supplied), `:aic`, `:bic`, or `:hqic`.
"""
function _gls_adf_select_lags(y_d::AbstractVector{T}, max_p::Int, criterion::Symbol;
                              caller::AbstractString="gls_adf",
                              y_ols::Union{Nothing,AbstractVector{T}}=nothing) where {T<:AbstractFloat}
    criterion in (:aic, :bic, :hqic, :maic) || throw(ArgumentError(
        "criterion must be :aic, :bic, :hqic, or :maic; got :$criterion"))
    y_sel = y_ols === nothing ? y_d : y_ols
    n = length(y_sel)
    dy_sel = diff(y_sel)
    mp = min(max(max_p, 0), max(0, n - 12))
    nobs_ic = n - 1 - mp
    nobs_ic < 4 && return 0

    Y_ic = dy_sel[(mp+1):end]
    ylag_ic = y_sel[(mp+1):(n-1)]
    sum_ylag2 = dot(ylag_ic, ylag_ic)
    best_ic = T(Inf)
    sel_p = 0
    any_ic = false
    for p in 0:mp
        k_params = 1 + p
        nobs_ic <= k_params && continue
        X_ic = Matrix{T}(undef, nobs_ic, k_params)
        X_ic[:, 1] = ylag_ic
        for j in 1:p
            X_ic[:, 1+j] = dy_sel[(mp+1-j):(n-1-j)]
        end
        col_norms = T[norm(@view X_ic[:, j]) for j in 1:k_params]
        any(==(zero(T)), col_norms) && continue
        Xn = Matrix{T}(undef, nobs_ic, k_params)
        @inbounds for j in 1:k_params
            inv_c = one(T) / col_norms[j]
            for i in 1:nobs_ic
                Xn[i, j] = X_ic[i, j] * inv_c
            end
        end
        F = qr(Xn)
        r_diag = abs.(diag(F.R))
        (isempty(r_diag) || minimum(r_diag) <= eps(T) * max(nobs_ic, k_params)) && continue
        B_n = F \ Y_ic
        b0_orig = B_n[1] / col_norms[1]
        resid_ic = Y_ic .- Xn * B_n
        ssr_ic = dot(resid_ic, resid_ic)
        ssr_ic > zero(T) || continue
        sigma2_ml = ssr_ic / T(nobs_ic)
        log_ssr = log(sigma2_ml)
        ic = if criterion === :aic
            log_ssr + T(2) * T(k_params) / T(nobs_ic)
        elseif criterion === :bic
            log_ssr + log(T(nobs_ic)) * T(k_params) / T(nobs_ic)
        elseif criterion === :hqic
            log_ssr + T(2) * log(log(T(nobs_ic))) * T(k_params) / T(nobs_ic)
        else  # :maic (Ng & Perron 2001 eq. 9 / Perron & Qu 2007 eq. 5)
            tau_t = (b0_orig^2 * sum_ylag2) / sigma2_ml
            log_ssr + T(2) * (tau_t + T(p)) / T(nobs_ic)
        end
        if ic < best_ic
            best_ic = ic
            sel_p = p
            any_ic = true
        end
    end
    any_ic || throw(SingularSystemError(
        "$caller: all candidate lag regressions produced singular design matrices";
        cond=Inf))
    return sel_p
end

"""
    _ar_spectral_lrv(y_d, k) -> s2_ar

Autoregressive spectral density estimator at frequency zero from the GLS-ADF regression
`Δỹ_t = b_0 ỹ_{t-1} + Σ_{j=1}^k b_j Δỹ_{t-j} + e_t` (Ng & Perron 2001, eq. 6;
Perron & Ng 1998): `s²_AR = σ̂²_k / (1 - Σ_{j=1}^k b̂_j)²`. Including the lagged level
`ỹ_{t-1}` prevents over-differencing collapse of `s²_AR → 0` under stationary alternatives.
"""
function _ar_spectral_lrv(y_d::AbstractVector{T}, k::Int) where {T<:AbstractFloat}
    n = length(y_d)
    dy_d = diff(y_d)
    k_eff = min(max(k, 0), max(0, length(dy_d) - 4))
    n_eff = n - 1 - k_eff
    Y_ar = dy_d[(k_eff+1):end]
    X_ar = Matrix{T}(undef, n_eff, 1 + k_eff)
    X_ar[:, 1] = y_d[(k_eff+1):(n-1)]
    for j in 1:k_eff
        X_ar[:, 1+j] = dy_d[(k_eff+1-j):(n-1-j)]
    end
    B_ar = _singular_guard(() -> X_ar \ Y_ar, X_ar, "_ar_spectral_lrv",
                           "GLS-ADF spectral regression matrix is singular")
    resid_ar = Y_ar .- X_ar * B_ar
    dof_r = max(1, n_eff - (1 + k_eff))
    s2 = dot(resid_ar, resid_ar) / T(dof_r)
    ar_sum = one(T) - (k_eff > 0 ? sum(@view(B_ar[2:end])) : zero(T))
    return s2 / max(ar_sum^2, eps(T))
end
