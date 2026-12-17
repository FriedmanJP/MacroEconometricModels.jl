# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Johansen cointegration test for VAR systems.
"""



# =============================================================================
# Deterministic Specification & Critical Values
# =============================================================================

function _parse_deterministic(d::Union{Symbol,Int})
    if d == 1 || d === :none
        return 1, :none
    elseif d == 2 || d === :constant || d === :restricted_constant ||
           d === :constant_restricted
        return 2, :constant
    elseif d == 3 || d === :unrestricted_constant ||
           d === :constant_unrestricted || d === :drift
        return 3, :unrestricted_constant
    elseif d == 4 || d === :trend || d === :restricted_trend ||
           d === :trend_restricted
        return 4, :trend
    elseif d == 5 || d === :unrestricted_trend || d === :trend_unrestricted
        return 5, :unrestricted_trend
    else
        throw(ArgumentError(
            "deterministic must be :none, :constant, :unrestricted_constant, " *
            ":trend, or :unrestricted_trend (got $d)"
        ))
    end
end

# Case 3 (:unrestricted_constant) — Osterwald-Lenum (1992, Table 1)
const _JOHANSEN_TRACE_CV_CASE3 = Dict(
    1 => [2.69, 3.84, 6.51],
    2 => [13.33, 15.41, 20.04],
    3 => [26.79, 29.68, 35.65],
    4 => [43.95, 47.21, 54.46],
    5 => [64.84, 68.52, 76.07],
    6 => [89.48, 94.15, 103.18],
    7 => [118.99, 124.25, 136.06],
    8 => [151.38, 157.11, 168.92],
    9 => [186.54, 192.89, 206.95],
    10 => [224.63, 231.26, 247.18],
)

const _JOHANSEN_MAX_CV_CASE3 = Dict(
    1 => [2.69, 3.84, 6.51],
    2 => [12.07, 14.07, 18.63],
    3 => [18.60, 20.97, 25.52],
    4 => [24.73, 27.07, 32.24],
    5 => [30.67, 33.46, 38.77],
    6 => [36.25, 39.43, 44.59],
    7 => [42.06, 45.28, 51.30],
    8 => [48.43, 51.42, 57.07],
    9 => [54.01, 57.12, 62.80],
    10 => [59.00, 62.81, 68.83],
)

# Case 5 (:unrestricted_trend) — Osterwald-Lenum (1992, Table 2)
const _JOHANSEN_TRACE_CV_CASE5 = Dict(
    1 => [2.71, 3.84, 6.63],
    2 => [16.14, 18.30, 22.81],
    3 => [32.15, 35.03, 40.87],
    4 => [51.60, 55.08, 62.01],
    5 => [75.00, 79.10, 87.17],
    6 => [102.14, 106.92, 116.31],
    7 => [132.80, 138.45, 149.20],
    8 => [167.03, 173.30, 185.12],
    9 => [204.81, 211.85, 224.96],
    10 => [245.98, 253.94, 268.42],
)

const _JOHANSEN_MAX_CV_CASE5 = Dict(
    1 => [2.71, 3.84, 6.63],
    2 => [14.07, 16.15, 20.85],
    3 => [20.25, 22.76, 27.84],
    4 => [26.41, 28.84, 34.02],
    5 => [32.40, 35.08, 40.35],
    6 => [38.30, 41.15, 46.80],
    7 => [44.20, 47.18, 53.05],
    8 => [50.15, 53.25, 59.20],
    9 => [56.00, 59.25, 65.40],
    10 => [61.80, 65.20, 71.50],
)

"""
    _johansen_moments(Y, p, deterministic) -> NamedTuple

Compute concentrated product-moment matrices S00, S11, S01 and concentrated
residuals R0, R1 for Johansen (1991, 1995) Cases 1 through 5.
"""
function _johansen_moments(Y::AbstractMatrix{T}, p::Int,
                           deterministic::Union{Symbol,Int}) where {T<:AbstractFloat}
    case, _ = _parse_deterministic(deterministic)
    T_obs = size(Y, 1)
    dY = diff(Y; dims=1)
    Y_lag = Y[p:end-1, :]
    T_eff = T_obs - p

    dY_lags = if p > 1
        hcat([dY[(p-j):(end-j), :] for j in 1:(p-1)]...)
    else
        Matrix{T}(undef, T_eff, 0)
    end
    dY_eff = dY[p:end, :]

    trend = T.(1:T_eff)
    const_col = ones(T, T_eff)

    if case == 1
        Z = dY_lags
        Y_lag_aug = Y_lag
    elseif case == 2
        Z = dY_lags
        Y_lag_aug = hcat(Y_lag, const_col)
    elseif case == 3
        Z = isempty(dY_lags) ? reshape(const_col, :, 1) : hcat(const_col, dY_lags)
        Y_lag_aug = Y_lag
    elseif case == 4
        Z = isempty(dY_lags) ? reshape(const_col, :, 1) : hcat(const_col, dY_lags)
        Y_lag_aug = hcat(Y_lag, trend)
    else  # case == 5
        Z_det = hcat(const_col, trend)
        Z = isempty(dY_lags) ? Z_det : hcat(Z_det, dY_lags)
        Y_lag_aug = Y_lag
    end

    if size(Z, 2) > 0
        B0 = _singular_guard(() -> Z \ dY_eff, Z, "johansen_test",
                             "concentrated difference regression matrix Z is singular")
        B1 = _singular_guard(() -> Z \ Y_lag_aug, Z, "johansen_test",
                             "concentrated level regression matrix Z is singular")
        R0 = dY_eff - Z * B0
        R1 = Y_lag_aug - Z * B1
    else
        R0 = copy(dY_eff)
        R1 = copy(Y_lag_aug)
    end

    S00 = (R0' * R0) / T_eff
    S11 = (R1' * R1) / T_eff
    S01 = (R0' * R1) / T_eff

    return (; S00, S11, S01, Y_lag, Y_lag_aug, dY_lags, dY_eff, T_eff, R0, R1, Z, case)
end

function _johansen_gamma(m::Int, case::Int, test::Symbol)
    x = (Float64(m)^2, Float64(m), 1.0,
         m == 1 ? 1.0 : 0.0, m == 2 ? 1.0 : 0.0, sqrt(Float64(m)))
    local mn::Float64, vr::Float64
    if test === :trace
        mn = sum(x[i] * JOHANSEN_TRACE_M_COEF[case, i] for i in 1:6)
        vr = sum(x[i] * JOHANSEN_TRACE_V_COEF[case, i] for i in 1:6)
    else
        mn = sum(x[i+1] * JOHANSEN_MAXEV_M_COEF[case, i] for i in 1:5)
        vr = sum(x[i+1] * JOHANSEN_MAXEV_V_COEF[case, i] for i in 1:5)
    end
    return Gamma(mn^2 / vr, vr / mn)
end

_johansen_gamma(m::Int, deterministic::Symbol, test::Symbol) =
    _johansen_gamma(m, first(_parse_deterministic(deterministic)), test)

"""
    _johansen_critical_values(m, deterministic, test; cv_source=:mackinnon) -> Vector{Float64}

Return `[cv_10%, cv_5%, cv_1%]` critical values for the Johansen trace or max-eigenvalue
test with `m = n - r` common trends using either MacKinnon–Haug–Michelis (1999) /
Doornik (1998) Gamma quantiles (`:mackinnon`, default) or legacy Osterwald-Lenum tables
(`:osterwald_lenum`, Gamma fallback for `m > 10`).
"""
function _johansen_critical_values(m::Int, deterministic::Union{Symbol,Int}, test::Symbol;
                                   cv_source::Symbol=:mackinnon)
    case, _ = _parse_deterministic(deterministic)
    if cv_source === :osterwald_lenum
        tbl = if test === :trace
            case == 1 ? JOHANSEN_TRACE_CV_NONE :
            case == 2 ? JOHANSEN_TRACE_CV_CONSTANT :
            case == 3 ? _JOHANSEN_TRACE_CV_CASE3 :
            case == 4 ? JOHANSEN_TRACE_CV_TREND : _JOHANSEN_TRACE_CV_CASE5
        else
            case == 1 ? JOHANSEN_MAX_CV_NONE :
            case == 2 ? JOHANSEN_MAX_CV_CONSTANT :
            case == 3 ? _JOHANSEN_MAX_CV_CASE3 :
            case == 4 ? JOHANSEN_MAX_CV_TREND : _JOHANSEN_MAX_CV_CASE5
        end
        haskey(tbl, m) && return Float64.(tbl[m])
    end
    g = _johansen_gamma(m, case, test)
    return Float64[quantile(g, 0.90), quantile(g, 0.95), quantile(g, 0.99)]
end

"""
    _johansen_pvalue(stat, m, deterministic, test) -> p

Asymptotic p-value for the Johansen trace or maximum-eigenvalue statistic via
the Doornik (1998) gamma approximation: the asymptotic distribution for
`m = n - r` common trends under the null is approximated by
`Gamma(mean^2/var, var/mean)` with `mean` and `var` from case-specific response
surfaces, reproducing the MacKinnon-Haug-Michelis (1999) numerical
distributions to simulation accuracy.
"""
function _johansen_pvalue(stat::T, m::Int, deterministic::Union{Symbol,Int},
                          test::Symbol) where {T<:AbstractFloat}
    case, _ = _parse_deterministic(deterministic)
    (isfinite(stat) && stat > zero(T)) || return one(T)
    p = ccdf(_johansen_gamma(m, case, test), Float64(stat))
    return clamp(T(p), zero(T), one(T))
end

"""
    test_johansen(Y, p; trend=:constant, alpha=0.05, cv_source=:mackinnon) -> JohansenResult

Johansen cointegration test for a VAR(`p`) system in levels (corresponding to a VECM with
`p - 1` lagged difference terms).

Tests for the number of cointegrating relationships among variables using
trace and maximum eigenvalue tests.

# Arguments
- `Y::AbstractMatrix`: Data matrix (T × n)
- `p::Int`: Number of VAR lags in levels (`p >= 1`; VECM uses `p - 1` differenced lags)

# Keyword Arguments
- `trend::Union{Symbol,Int}=:constant`: Specification for deterministic terms (or integer case `1`–`5`):
  - `:none` (`1`) — No deterministic terms (Case 1)
  - `:constant` (`2`) — Constant in cointegrating relation (Case 2, default)
  - `:unrestricted_constant` (`3`) — Unrestricted constant in differences (Case 3)
  - `:trend` (`4`) — Linear trend in cointegrating relation (Case 4)
  - `:unrestricted_trend` (`5`) — Unrestricted linear trend in differences (Case 5)
- `alpha::Real=0.05`: Significance level in `(0, 1)` used to determine estimated cointegration rank
- `cv_source::Symbol=:mackinnon`: Critical-value source:
  - `:mackinnon` (default) — MacKinnon–Haug–Michelis (1999) / Doornik (1998) Gamma quantiles
    across all `m = n - r` (guarantees exact parity between `statistic > cv[α]`, `pvalue < α`,
    and rank selection at any `alpha ∈ (0, 1)`)
  - `:osterwald_lenum` — Legacy Osterwald-Lenum (1992) tables for `m <= 10` (Gamma fallback for `m > 10`)

# Returns
`JohansenResult` containing trace and max-eigenvalue statistics, cointegrating
vectors, adjustment coefficients, and estimated rank.
"""
function test_johansen(Y::AbstractMatrix{T}, p::Int;
                       trend::Union{Symbol,Int}=:constant,
                       alpha::Real=0.05,
                       cv_source::Symbol=:mackinnon) where {T<:AbstractFloat}
    case, det_sym = _parse_deterministic(trend)
    (zero(Float64) < Float64(alpha) < one(Float64)) || throw(ArgumentError(
        "alpha must be strictly in (0, 1); got $alpha"))
    cv_source in (:mackinnon, :osterwald_lenum) || throw(ArgumentError(
        "cv_source must be :mackinnon or :osterwald_lenum; got :$cv_source"))
    significance = Float64(alpha)

    T_obs, n = size(Y)
    p < 1 && throw(ArgumentError("Number of VAR lags p must be at least 1"))
    n_z = n * (p - 1) + (case in (3, 4) ? 1 : case == 5 ? 2 : 0)
    T_eff_req = T_obs - p
    (T_obs < n + p + 10 || T_eff_req <= n_z + n) && throw(ArgumentError(
        "Not enough observations for Johansen test (T=$T_obs, n=$n, p=$p; need T - p > $(n_z + n) and T >= $(n + p + 10))"
    ))
    _validate_data(Y, "Y")

    # Compute concentrated moments matching Johansen (1991, 1995) cases
    mom = _johansen_moments(Y, p, det_sym)
    T_eff = mom.T_eff
    Y_lag_aug = mom.Y_lag_aug
    S00 = mom.S00
    S11 = mom.S11
    S01 = mom.S01
    S10 = S01'

    # Guard against rank-deficient or singular S00 / S11 (e.g. exact linear
    # column identities or constant columns in Y) before generalized eigenproblem.
    sv0 = svdvals(mom.R0)
    tol0 = max(T(1e-12), T(100) * eps(T)) * (isempty(sv0) ? zero(T) : first(sv0))
    if isempty(sv0) || first(sv0) == zero(T) || last(sv0) <= tol0
        c0 = try Float64(cond(S00)) catch _err; _is_numerical_fallback_error(_err) || rethrow(_err); Inf end
        throw(SingularSystemError(
            "johansen_test: residual covariance matrix S00 is singular or rank-deficient";
            cond=c0))
    end
    sv1 = svdvals(mom.R1)
    tol1 = max(T(1e-12), T(100) * eps(T)) * (isempty(sv1) ? zero(T) : first(sv1))
    if isempty(sv1) || first(sv1) == zero(T) || last(sv1) <= tol1
        c1 = try Float64(cond(S11)) catch _err; _is_numerical_fallback_error(_err) || rethrow(_err); Inf end
        throw(SingularSystemError(
            "johansen_test: lagged level moment matrix S11 is singular or rank-deficient";
            cond=c1))
    end

    # Solve generalized eigenvalue problem: |λS₁₁ - S₁₀S₀₀⁻¹S₀₁| = 0
    S00_inv = _singular_guard(() -> inv(S00), S00, "johansen_test",
                              "residual covariance matrix S00 is singular")
    A = _singular_guard(() -> S11 \ (S10 * S00_inv * S01), S11, "johansen_test",
                        "lagged level moment matrix S11 is singular")

    # Eigendecomposition
    eig = eigen(A)
    idx = sortperm(real.(eig.values), rev=true)
    eigenvalues_all = real.(eig.values[idx])
    eigenvectors_all = real.(eig.vectors[:, idx])

    # Canonical eigenvalues (top n)
    eigenvalues = clamp.(eigenvalues_all[1:n], 0, 1 - eps(T))

    # Test statistics
    trace_stats = Vector{T}(undef, n)
    max_eigen_stats = Vector{T}(undef, n)

    for r in 0:(n-1)
        trace_stats[r+1] = -T_eff * sum(log.(1 .- eigenvalues[(r+1):n]))
        max_eigen_stats[r+1] = -T_eff * log(1 - eigenvalues[r+1])
    end

    cv_trace = Matrix{T}(undef, n, 3)
    cv_max = Matrix{T}(undef, n, 3)

    for r in 0:(n-1)
        m_ct = n - r
        cv_trace[r+1, :] = T.(_johansen_critical_values(m_ct, case, :trace; cv_source=cv_source))
        cv_max[r+1, :] = T.(_johansen_critical_values(m_ct, case, :max; cv_source=cv_source))
    end

    trace_pvalues = Vector{T}(undef, n)
    max_pvalues = Vector{T}(undef, n)

    for r in 1:n
        m_ct = n - (r - 1)
        trace_pvalues[r] = _johansen_pvalue(trace_stats[r], m_ct, det_sym, :trace)
        max_pvalues[r] = _johansen_pvalue(max_eigen_stats[r], m_ct, det_sym, :max)
    end

    rank = if cv_source === :mackinnon
        _rank_from_pvalues(trace_pvalues, significance)
    else
        _rank_from_trace(trace_stats, cv_trace, significance)
    end

    r_eff = max(1, rank)
    beta_aug = eigenvectors_all[:, 1:r_eff]
    # Phillips triangular normalization on leading r_eff rows when well-conditioned;
    # fall back to pivoted rows (or unit-norm columns) if the leading block is singular
    # (e.g., when leading variable(s) do not enter the cointegrating relation).
    top_block = Matrix{T}(beta_aug[1:r_eff, :])
    sv_top = svdvals(top_block)
    beta_norm = if !isempty(sv_top) && first(sv_top) > zero(T) && last(sv_top) > T(1e-8) * first(sv_top)
        beta_aug * inv(top_block)
    else
        F_piv = qr(Matrix{T}(beta_aug[1:n, :]'), ColumnNorm())
        piv = F_piv.p[1:r_eff]
        piv_block = Matrix{T}(beta_aug[piv, :])
        sv_piv = svdvals(piv_block)
        if !isempty(sv_piv) && first(sv_piv) > zero(T) && last(sv_piv) > T(1e-8) * first(sv_piv)
            beta_aug * inv(piv_block)
        else
            # Unit-norm column fallback
            bn = copy(beta_aug)
            for j in 1:r_eff
                cn = norm(@view(bn[1:n, j]))
                cn > zero(T) && (bn[:, j] ./= cn)
            end
            bn
        end
    end
    beta = Matrix{T}(beta_norm[1:n, :])
    alpha = Matrix{T}(S01 * beta_norm * robust_inv(Matrix{T}(beta_norm' * S11 * beta_norm)))

    return JohansenResult(
        trace_stats, trace_pvalues,
        max_eigen_stats, max_pvalues,
        rank, beta, alpha, eigenvalues,
        cv_trace, cv_max,
        det_sym, p, T_eff,
    )
end

test_johansen(Y::AbstractMatrix, p::Int; kwargs...) = test_johansen(Float64.(Y), p; kwargs...)

function _rank_from_pvalues(trace_pvalues::AbstractVector, significance::Real)
    r = 0
    for i in eachindex(trace_pvalues)
        if trace_pvalues[i] < significance
            r = i
        else
            break
        end
    end
    r
end

# Estimated cointegration rank = number of leading trace-test rejections (B1/T171).
# Rejecting H₀: rank ≤ r (trace stat > CV) implies rank ≥ r+1. Single source shared by
# johansen_test and estimate_vecm(rank=:auto) so the reported rank never disagrees.
function _rank_from_trace(trace_stats::AbstractVector, cv_trace::AbstractMatrix, significance::Real)
    cv_col = significance <= 0.01 ? 3 : significance <= 0.05 ? 2 : 1
    r = 0
    for i in 0:(length(trace_stats) - 1)
        if trace_stats[i+1] > cv_trace[i+1, cv_col]
            r = i + 1
        else
            break
        end
    end
    r
end

function _select_rank_trace(joh::JohansenResult, significance::Real)
    sig = Float64(significance)
    if sig == 0.01 || sig == 0.05 || sig == 0.10
        return _rank_from_trace(joh.trace_stats, joh.critical_values_trace, sig)
    end
    return _rank_from_pvalues(joh.trace_pvalues, sig)
end
