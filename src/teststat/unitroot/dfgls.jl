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
    _ers_lrv(y_d, n) -> f00

Long-run variance at the zero frequency of `Δ(y_d)` via an autoregressive
(AR) spectral estimate with `k = ⌊4(n/100)^{2/9}⌋` lags. This is the SAME
estimate DF-GLS/Ng-Perron use, reused verbatim so the ERS Pt matches the
value embedded in `DFGLSResult`. Internal helper (not exported).
"""
function _ers_lrv(y_d::AbstractVector{T}, n::Int) where {T<:AbstractFloat}
    k_ar = floor(Int, 4 * (n / 100)^(2 / 9))
    dy_d_full = diff(y_d)

    if k_ar > 0 && length(dy_d_full) > k_ar + 5
        Y_ar = dy_d_full[(k_ar+1):end]
        X_ar = hcat([dy_d_full[(k_ar+1-j):(end-j)] for j in 1:k_ar]...)
        rho_ar = _singular_guard(() -> X_ar \ Y_ar, X_ar, "_ers_lrv",
                                 "AR spectral regression matrix is singular")
        resid_ar = Y_ar - X_ar * rho_ar
        s2 = var(resid_ar; corrected=true)
        ar_sum = 1 - sum(rho_ar)
        return s2 / ar_sum^2
    else
        return var(dy_d_full; corrected=true)
    end
end

"""
    _ers_pt_statistic(y, regression) -> NamedTuple

ERS (1996) feasible point-optimal statistic
`Pt = (S(c̄) − ᾱ·S(1)) / ω̂²`, where `S(c̄)` is the SSR of the GLS quasi-
differenced regression at `ᾱ = 1 + c̄/T` and `S(1)` the SSR of the a=1
(unit-root) quasi-differenced regression, and
`ω̂²` the long-run variance from [`_ers_lrv`](@ref). Returns `pt_stat`, `f00`,
the detrended series `y_d`, `delta`, `c_bar`, `alpha`, and `n`. Shared by
`test_dfgls` and `test_ers`. Internal helper (not exported).
"""
function _ers_pt_statistic(y::AbstractVector{T}, regression::Symbol) where {T<:AbstractFloat}
    d = _ers_gls_detrend(y, regression)
    ssr_qd = sum((d.y_qd - d.Z_qd * d.delta) .^ 2)
    # S(1): SSR of the a=1 (unit-root) quasi-differenced regression, per ERS (1996).
    # The a=1 quasi-difference of a series x is (x₁, x₂−x₁, …, x_T−x_{T-1}); apply it
    # to y and to each column of Z_orig. (Using the OLS-detrended LEVELS SSR here is
    # O(T²), inverts the sign of Pt, and spuriously rejects the unit-root null.)
    y_q1 = copy(y)
    y_q1[2:end] = y[2:end] - y[1:end-1]
    Z_q1 = copy(d.Z_orig)
    Z_q1[2:end, :] = d.Z_orig[2:end, :] - d.Z_orig[1:end-1, :]
    beta_q1 = _singular_guard(() -> Z_q1 \ y_q1, Z_q1, "_ers_pt_statistic",
                              "unit-root quasi-differenced design matrix is singular")
    ssr_1 = sum((y_q1 - Z_q1 * beta_q1) .^ 2)
    f00 = _ers_lrv(d.y_d, d.n)
    pt_stat = (ssr_qd - d.alpha * ssr_1) / f00
    return (; pt_stat, f00, y_d = d.y_d, delta = d.delta, c_bar = d.c_bar, alpha = d.alpha, n = d.n)
end

# Piecewise-linear p-value for a left-tailed statistic against (1%,5%,10%) CVs.
function _ers_pt_pvalue(stat::T, cv::Dict{Int,T}) where {T<:AbstractFloat}
    if stat <= cv[1]; T(0.001)
    elseif stat <= cv[5]; T(0.01) + (stat - cv[1]) / (cv[5] - cv[1]) * T(0.04)
    elseif stat <= cv[10]; T(0.05) + (stat - cv[5]) / (cv[10] - cv[5]) * T(0.05)
    else; T(0.20)
    end
end

"""
    test_dfgls(y; trend=:constant, lags=:aic, max_lags=nothing) -> DFGLSResult

DF-GLS unit root test (Elliott, Rothenberg & Stock 1996).

Tests H₀: unit root against H₁: stationary using GLS-detrended data.
Reports DF-GLS τ statistic, ERS Pt statistic, and MGLS statistics.

# Arguments
- `y::AbstractVector`: Time series vector

# Keyword Arguments
- `trend::Symbol=:constant`: Deterministic specification (`:constant` or `:trend`)
- `lags::Union{Int,Symbol}=:aic`: Number of lags, or `:aic`/`:bic` for automatic selection
- `max_lags::Union{Int,Nothing}=nothing`: Maximum lags for IC selection

# References
- Elliott, G., Rothenberg, T. J., & Stock, J. H. (1996). Efficient tests for an
  autoregressive unit root. Econometrica, 64(4), 813-836.
- Ng, S., & Perron, P. (2001). Lag length selection and the construction of
  unit root tests with good size and power. Econometrica, 69(6), 1519-1554.
"""
function test_dfgls(y::AbstractVector{T};
                    trend::Symbol=:constant,
                    lags::Union{Int,Symbol}=:aic,
                    max_lags::Union{Int,Nothing}=nothing) where {T<:AbstractFloat}
    trend ∈ (:constant, :trend) ||
        throw(ArgumentError("trend must be :constant or :trend; got :$trend"))
    regression = trend
    n = length(y)
    n < 30 && throw(ArgumentError("Need at least 30 observations, got $n"))
    _validate_data(y, "y")
    _validate_nonconstant_series(y, "dfgls_test")

    max_p = isnothing(max_lags) ? floor(Int, 12 * (n / 100)^0.25) : max_lags

    # GLS detrending + ERS point-optimal Pt (shared helper — EV-29).
    ers = _ers_pt_statistic(y, regression)
    y_d = ers.y_d
    f00 = ers.f00
    pt_stat = ers.pt_stat
    c_bar = ers.c_bar

    # ADF on detrended series (no deterministic terms)
    dy_d = diff(y_d)

    best_ic = T(Inf)
    best_stat = T(NaN)
    best_p = 0
    any_fit = false

    p_range = lags isa Int ? [lags] : collect(0:max_p)

    for p in p_range
        nobs = n - 1 - p
        nobs < 10 && continue

        Y = dy_d[(p+1):end]
        y_lag = y_d[(p+1):(n-1)]

        if p > 0
            dy_lags = Matrix{T}(undef, nobs, p)
            for j in 1:p
                dy_lags[:, j] = dy_d[(p+1-j):(n-1-j)]
            end
            X = hcat(y_lag, dy_lags)
        else
            X = reshape(y_lag, :, 1)
        end

        nobs <= size(X, 2) && continue
        XtX = X'X
        cond(XtX) > 1e12 && continue

        B = _singular_guard(() -> XtX \ (X'Y), XtX, "dfgls_test",
                            "design matrix is singular in DF-GLS regression")
        resid_vec = Y - X * B
        sigma2 = sum(resid_vec.^2) / (nobs - size(X, 2))

        if lags isa Symbol
            log_ssr = log(sum(resid_vec.^2) / nobs)
            k_params = size(X, 2)
            ic = lags == :aic ? log_ssr + 2 * k_params / nobs : log_ssr + log(nobs) * k_params / nobs

            if ic < best_ic
                best_ic = ic
                XtX_inv = _singular_guard(() -> inv(XtX), XtX, "dfgls_test",
                                          "Gram matrix is singular in DF-GLS regression")
                se = sqrt.(max.(sigma2 * diag(XtX_inv), zero(T)))
                best_stat = se[1] > zero(T) ? B[1] / se[1] : T(NaN)
                best_p = p
                any_fit = true
            end
        else
            XtX_inv = _singular_guard(() -> inv(XtX), XtX, "dfgls_test",
                                      "Gram matrix is singular in DF-GLS regression")
            se = sqrt.(max.(sigma2 * diag(XtX_inv), zero(T)))
            best_stat = se[1] > zero(T) ? B[1] / se[1] : T(NaN)
            best_p = p
            any_fit = true
        end
    end
    any_fit || throw(SingularSystemError(
        "dfgls_test: all candidate lag regressions produced singular design matrices";
        cond=Inf))

    # MGLS statistics (Ng-Perron on GLS-detrended data)
    sum_yd2 = sum(y_d[1:end-1].^2) / n^2
    T_term = y_d[n]^2 / n

    MZa = (T_term - f00) / (2 * sum_yd2)
    MSB_val = sqrt(sum_yd2 / f00)
    MZt = MZa * MSB_val

    if regression == :constant
        MPT_val = (c_bar^2 * sum_yd2 + T_term) / f00
    else
        MPT_val = (c_bar^2 * sum_yd2 + (1 - c_bar) * T_term) / f00
    end

    nobs = n - 1 - best_p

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

    # P-value for DF-GLS (reject when stat is very negative)
    pval = if best_stat <= cv[1]; T(0.001)
    elseif best_stat <= cv[5]; T(0.01) + (best_stat - cv[1]) / (cv[5] - cv[1]) * T(0.04)
    elseif best_stat <= cv[10]; T(0.05) + (best_stat - cv[5]) / (cv[10] - cv[5]) * T(0.05)
    else; T(0.20)
    end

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
    test_ers(y; trend=:constant) -> ERSResult

Elliott-Rothenberg-Stock (1996) feasible **point-optimal** unit root test `P_T`.

Tests H₀: unit root against H₁: stationary. Reuses the SAME GLS quasi-
differencing and point-optimal statistic as [`test_dfgls`](@ref) via the shared
internal helper `_ers_pt_statistic` — so
`test_ers(y; trend=:constant).P_T == test_dfgls(y; trend=:constant).pt_statistic`.
The long-run variance `ω̂²` is the AR-spectral estimate of DF-GLS/Ng-Perron.

Small values of `P_T` reject the unit-root null. Critical values are from
Elliott et al. (1996, Table 1), hard-coded by `trend`.

# Arguments
- `y::AbstractVector`: Time series vector

# Keyword Arguments
- `trend::Symbol=:constant`: Deterministic specification — `:constant` (GLS demeaning, ``\\bar{c} = -7``) or `:trend` (GLS detrending, ``\\bar{c} = -13.5``)

# References
- Elliott, G., Rothenberg, T. J., & Stock, J. H. (1996). Efficient tests for an
  autoregressive unit root. Econometrica, 64(4), 813-836.
"""
function test_ers(y::AbstractVector{T}; trend::Symbol=:constant) where {T<:AbstractFloat}
    trend ∈ (:constant, :trend) ||
        throw(ArgumentError("trend must be :constant or :trend; got :$trend"))
    n = length(y)
    n < 30 && throw(ArgumentError("Need at least 30 observations, got $n"))
    _validate_data(y, "y")
    _validate_nonconstant_series(y, "test_ers")
    regression = trend

    ers = _ers_pt_statistic(y, regression)
    pt_cv = _ers_pt_critical_values(regression, n, T)
    pval = _ers_pt_pvalue(ers.pt_stat, pt_cv)

    return ERSResult(ers.pt_stat, pval, regression, pt_cv, n)
end

test_ers(y::AbstractVector; kwargs...) = test_ers(Float64.(y); kwargs...)
