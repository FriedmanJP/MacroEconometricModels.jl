# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
DF-GLS unit root test with ERS point optimal statistic and MGLS statistics.
"""


# =============================================================================
# Shared ERS (Elliott-Rothenberg-Stock 1996) GLS-detrending + point-optimal Pt
# -----------------------------------------------------------------------------
# The feasible point-optimal statistic Pt used to live *inline* inside
# `dfgls_test`. EV-29 (#437) surfaces a standalone `ers_test`; to guarantee the
# two computations can never drift, the GLS quasi-differencing, the SSR-based Pt
# statistic, and the long-run-variance estimate are factored into the `_`
# helpers below. BOTH `dfgls_test` and `ers_test` call `_ers_pt_statistic`, so
# `ers_test(y; trend=false).P_T == dfgls_test(y; regression=:constant).pt_statistic`
# bit-for-bit on the same data. Do NOT re-inline these.
# =============================================================================

"""
    _ers_gls_detrend(y, regression) -> NamedTuple

GLS (local-to-unity) detrending of `y` at c̄ = -7 (constant) / -13.5 (trend),
following Elliott, Rothenberg & Stock (1996). Returns the detrended series
`y_d`, the fitted deterministic coefficients `delta`, the original/quasi-
differenced regressor matrices, the quasi-differenced series `y_qd`, and the
localizing constant `c_bar`/`alpha`. Internal helper (not exported).
"""
function _ers_gls_detrend(y::AbstractVector{T}, regression::Symbol) where {T<:AbstractFloat}
    n = length(y)
    c_bar = regression == :constant ? T(-7) : T(-13.5)
    alpha = one(T) + c_bar / n

    # Quasi-difference y
    y_qd = copy(y)
    y_qd[2:end] = y[2:end] - alpha * y[1:end-1]

    # Deterministic regressors: original and quasi-differenced
    if regression == :constant
        Z_orig = reshape(ones(T, n), :, 1)
        z_qd = ones(T, n)
        z_qd[2:end] .= 1 - alpha
        Z_qd = reshape(z_qd, :, 1)
    else
        Z_orig = hcat(ones(T, n), T.(1:n))
        z1 = ones(T, n)
        z1[2:end] .= 1 - alpha
        z2 = T.(1:n)
        z2[2:end] = z2[2:end] - alpha * z2[1:end-1]
        Z_qd = hcat(z1, z2)
    end

    # GLS coefficients from QD regression, applied to original Z
    delta = _singular_guard(() -> Z_qd \ y_qd, Z_qd, "_ers_gls_detrend",
                            "GLS quasi-differenced design matrix is singular")
    y_d = y - Z_orig * delta
    return (; y_d, delta, Z_orig, Z_qd, y_qd, c_bar, alpha, n)
end

"""
    _ers_lrv(y_d, n; k=nothing) -> f00

Autoregressive spectral density estimate `s²_AR` at frequency zero from the GLS-ADF
regression `Δỹ_t = b_0 ỹ_{t-1} + Σ_{j=1}^k b_j Δỹ_{t-j} + e_t` (Ng & Perron 2001, eq. 6).
When `k === nothing`, selects `k` by MAIC (`_gls_adf_select_lags`). Shared by `test_dfgls`,
`test_ers`, and `test_ng_perron`. Internal helper (not exported).
"""
function _ers_lrv(y_d::AbstractVector{T}, n::Int; k::Union{Int,Nothing}=nothing,
                  y_ols::Union{Nothing,AbstractVector{T}}=nothing) where {T<:AbstractFloat}
    k_use = if isnothing(k)
        max_p = floor(Int, 12 * (n / 100)^0.25)
        _gls_adf_select_lags(y_d, max_p, :maic; caller="_ers_lrv", y_ols=y_ols)
    else
        k
    end
    return _ar_spectral_lrv(y_d, k_use)
end

"""
    _ers_pt_statistic(y, regression; k=nothing) -> NamedTuple

ERS (1996) feasible point-optimal statistic
`Pt = (S(c̄) − ᾱ·S(1)) / ω̂²`, where `S(c̄)` is the SSR of the GLS quasi-
differenced regression at `ᾱ = 1 + c̄/T` and `S(1)` the SSR of the a=1
(unit-root) quasi-differenced regression, and
`ω̂²` the AR spectral density from [`_ers_lrv`](@ref) at lag order `k` (MAIC when
`k === nothing`). Shared by `test_dfgls` and `test_ers`. Internal helper (not exported).
"""
function _ers_pt_statistic(y::AbstractVector{T}, regression::Symbol;
                           k::Union{Int,Nothing}=nothing) where {T<:AbstractFloat}
    d = _ers_gls_detrend(y, regression)
    ssr_qd = sum((d.y_qd - d.Z_qd * d.delta) .^ 2)
    y_q1 = copy(y)
    y_q1[2:end] = y[2:end] - y[1:end-1]
    Z_q1 = copy(d.Z_orig)
    Z_q1[2:end, :] = d.Z_orig[2:end, :] - d.Z_orig[1:end-1, :]
    beta_q1 = _singular_guard(() -> Z_q1 \ y_q1, Z_q1, "_ers_pt_statistic",
                              "unit-root quasi-differenced design matrix is singular")
    ssr_1 = sum((y_q1 - Z_q1 * beta_q1) .^ 2)
    y_ols = k === nothing ? (y - d.Z_orig * (d.Z_orig \ y)) : nothing
    f00 = _ers_lrv(d.y_d, d.n; k=k, y_ols=y_ols)
    pt_stat = (ssr_qd - d.alpha * ssr_1) / f00
    return (; pt_stat, f00, y_d = d.y_d, delta = d.delta, c_bar = d.c_bar, alpha = d.alpha, n = d.n)
end

# Continuous probit-interpolated p-value for a left-tailed statistic against (1%,5%,10%) CVs.
# Automatically handles both positive-support (ERS P_T) and signed (HEGY t_zero) statistics.
function _ers_pt_pvalue(stat::T, cv::Dict{Int,T}) where {T<:AbstractFloat}
    _interp_cv_pvalue_left(stat, (Float64(cv[1]), Float64(cv[5]), Float64(cv[10])),
                           (0.01, 0.05, 0.10); nonnegative=(cv[1] > zero(T)))
end

"""
    test_dfgls(y; trend=:constant, lags=:maic, max_lags=nothing) -> DFGLSResult

DF-GLS unit root test (Elliott, Rothenberg & Stock 1996).

Tests H₀: unit root against H₁: stationary using GLS-detrended data.
Reports DF-GLS τ statistic, ERS Pt statistic, and MGLS statistics using the selected lag
order `best_p` consistently in both the DF-GLS regression and the Ng–Perron (2001) AR
spectral density `s²_AR`.

# Arguments
- `y::AbstractVector`: Time series vector

# Keyword Arguments
- `trend::Symbol=:constant`: Deterministic specification (`:constant` or `:trend`)
- `lags::Union{Int,Symbol}=:maic`: Number of lags, or `:maic`/`:aic`/`:bic`/`:hqic` for automatic selection (default `:maic`)
- `max_lags::Union{Int,Nothing}=nothing`: Maximum lags for IC selection

# References
- Elliott, G., Rothenberg, T. J., & Stock, J. H. (1996). Efficient tests for an
  autoregressive unit root. Econometrica, 64(4), 813-836.
- Ng, S., & Perron, P. (2001). Lag length selection and the construction of
  unit root tests with good size and power. Econometrica, 69(6), 1519-1554.
"""
function test_dfgls(y::AbstractVector{T};
                    trend::Symbol=:constant,
                    lags::Union{Int,Symbol}=:maic,
                    max_lags::Union{Int,Nothing}=nothing) where {T<:AbstractFloat}
    trend ∈ (:constant, :trend) ||
        throw(ArgumentError("trend must be :constant or :trend; got :$trend"))
    regression = trend
    n = length(y)
    n < 30 && throw(ArgumentError("Need at least 30 observations, got $n"))
    _validate_data(y, "y")
    _validate_nonconstant_series(y, "dfgls_test")

    if lags isa Symbol
        lags ∈ (:aic, :bic, :hqic, :maic) ||
            throw(ArgumentError("lags must be a non-negative integer or :maic/:aic/:bic/:hqic; got :$lags"))
    else
        (0 <= lags <= n - 12) ||
            throw(ArgumentError("lags must satisfy 0 <= lags <= n - 12; got $lags"))
    end
    if !isnothing(max_lags)
        max_lags >= 0 || throw(ArgumentError("max_lags must be non-negative; got $max_lags"))
    end

    max_p = isnothing(max_lags) ? floor(Int, 12 * (n / 100)^0.25) : max_lags
    max_p = min(max_p, max(0, n - 12))

    # GLS detrending, Perron-Qu (2007) OLS-detrended lag selection, and ERS Pt using best_p
    d = _ers_gls_detrend(y, regression)
    y_d = d.y_d
    dy_d = diff(y_d)
    y_ols = y - d.Z_orig * (d.Z_orig \ y)

    best_p = lags isa Int ? lags :
        _gls_adf_select_lags(y_d, max_p, lags; caller="dfgls_test", y_ols=y_ols)

    ers = _ers_pt_statistic(y, regression; k=best_p)
    f00 = ers.f00
    pt_stat = ers.pt_stat
    c_bar = ers.c_bar

    # Fit final DF-GLS regression at best_p via QR OLS (scale-invariant, avoids X'X conditioning)
    nobs = n - 1 - best_p
    Y = dy_d[(best_p+1):end]
    X = Matrix{T}(undef, nobs, 1 + best_p)
    X[:, 1] = y_d[(best_p+1):(n-1)]
    for j in 1:best_p
        X[:, 1+j] = dy_d[(best_p+1-j):(n-1-j)]
    end
    B, XtX_inv = _guarded_qr_ols(X, Y, "dfgls_test")
    resid_vec = Y .- X * B
    sigma2 = dot(resid_vec, resid_vec) / T(nobs - size(X, 2))
    se1 = sqrt(max(sigma2 * XtX_inv[1, 1], zero(T)))
    best_stat = se1 > zero(T) ? B[1] / se1 : T(NaN)

    # MGLS statistics (Ng-Perron on GLS-detrended data; Ng & Perron 2001, eq. 7)
    sum_yd2 = sum(y_d[1:end-1].^2) / n^2
    T_term = y_d[n]^2 / n

    MZa = (T_term - f00) / (2 * sum_yd2)
    MSB_val = sqrt(sum_yd2 / f00)
    MZt = MZa * MSB_val

    if regression == :constant
        MPT_val = (c_bar^2 * sum_yd2 - c_bar * T_term) / f00
    else
        MPT_val = (c_bar^2 * sum_yd2 + (1 - c_bar) * T_term) / f00
    end

    # Critical values
    cv = _dfgls_critical_values(regression, nobs, best_p, T)
    pt_cv = _ers_pt_critical_values(regression, n, T)

    # MGLS critical values (reuse Ng-Perron CVs)
    mgls_cv = Dict{Symbol,Dict{Int,T}}()
    np_cv = NGPERRON_CRITICAL_VALUES[regression]
    mgls_cv[:MZa] = Dict{Int,T}(k => T(v) for (k, v) in np_cv[:MZa])
    mgls_cv[:MZt] = Dict{Int,T}(k => T(v) for (k, v) in np_cv[:MZt])
    mgls_cv[:MSB] = Dict{Int,T}(k => T(v) for (k, v) in np_cv[:MSB])
    mgls_cv[:MPT] = Dict{Int,T}(k => T(v) for (k, v) in np_cv[:MPT])

    # Continuous strictly-monotone probit p-value for DF-GLS (left-tailed)
    pval = _interp_cv_pvalue_left(best_stat, (Float64(cv[1]), Float64(cv[5]), Float64(cv[10])),
                                  (0.01, 0.05, 0.10); nonnegative=false)

    # Pt p-value (reject when Pt is small) — shared helper (EV-29)
    pt_pval = _ers_pt_pvalue(pt_stat, pt_cv)

    DFGLSResult(best_stat, pval, pt_stat, pt_pval, MZa, MZt, MSB_val, MPT_val,
                best_p, regression, cv, pt_cv, mgls_cv, nobs)
end

test_dfgls(y::AbstractVector; kwargs...) = test_dfgls(Float64.(y); kwargs...)

# =============================================================================
# ERS point-optimal test (standalone) — EV-29 (#437)
# =============================================================================

"""
    test_ers(y; trend=:constant, lags=:maic, max_lags=nothing) -> ERSResult

Elliott-Rothenberg-Stock (1996) feasible **point-optimal** unit root test `P_T`.

Tests H₀: unit root against H₁: stationary. Reuses the SAME GLS quasi-
differencing, MAIC/IC lag selection, and point-optimal statistic as [`test_dfgls`](@ref)
via `_ers_pt_statistic` — so
`test_ers(y; trend=:constant).P_T == test_dfgls(y; trend=:constant).pt_statistic`.
The long-run variance `ω̂²` is the GLS-ADF AR-spectral estimate `s²_AR` of Ng & Perron (2001).

Small values of `P_T` reject the unit-root null. Critical values are from
Elliott et al. (1996, Table 1), hard-coded by `trend`.

# Arguments
- `y::AbstractVector`: Time series vector

# Keyword Arguments
- `trend::Symbol=:constant`: Deterministic specification — `:constant` (GLS demeaning, ``\\bar{c} = -7``) or `:trend` (GLS detrending, ``\\bar{c} = -13.5``)
- `lags::Union{Int,Symbol}=:maic`: Fixed integer lag order `k >= 0`, or `:maic`/`:aic`/`:bic`/`:hqic` for automatic selection (default `:maic`)
- `max_lags::Union{Int,Nothing}=nothing`: Maximum lag order for IC selection

# References
- Elliott, G., Rothenberg, T. J., & Stock, J. H. (1996). Efficient tests for an
  autoregressive unit root. Econometrica, 64(4), 813-836.
- Ng, S., & Perron, P. (2001). Lag length selection and the construction of
  unit root tests with good size and power. Econometrica, 69(6), 1519-1554.
"""
function test_ers(y::AbstractVector{T}; trend::Symbol=:constant,
                  lags::Union{Int,Symbol}=:maic,
                  max_lags::Union{Int,Nothing}=nothing) where {T<:AbstractFloat}
    trend ∈ (:constant, :trend) ||
        throw(ArgumentError("trend must be :constant or :trend; got :$trend"))
    n = length(y)
    n < 30 && throw(ArgumentError("Need at least 30 observations, got $n"))
    _validate_data(y, "y")
    _validate_nonconstant_series(y, "test_ers")
    regression = trend

    if lags isa Symbol
        lags ∈ (:aic, :bic, :hqic, :maic) ||
            throw(ArgumentError("lags must be a non-negative integer or :maic/:aic/:bic/:hqic; got :$lags"))
    else
        (0 <= lags <= n - 12) ||
            throw(ArgumentError("lags must satisfy 0 <= lags <= n - 12; got $lags"))
    end
    if !isnothing(max_lags)
        max_lags >= 0 || throw(ArgumentError("max_lags must be non-negative; got $max_lags"))
    end

    k_use = if lags isa Int
        lags
    else
        d = _ers_gls_detrend(y, regression)
        y_ols = y - d.Z_orig * (d.Z_orig \ y)
        max_p = isnothing(max_lags) ? floor(Int, 12 * (n / 100)^0.25) : max_lags
        max_p = min(max_p, max(0, n - 12))
        _gls_adf_select_lags(d.y_d, max_p, lags; caller="test_ers", y_ols=y_ols)
    end

    ers = _ers_pt_statistic(y, regression; k=k_use)
    pt_cv = _ers_pt_critical_values(regression, n, T)
    pval = _ers_pt_pvalue(ers.pt_stat, pt_cv)

    return ERSResult(ers.pt_stat, pval, regression, pt_cv, n)
end

test_ers(y::AbstractVector; kwargs...) = test_ers(Float64.(y); kwargs...)
