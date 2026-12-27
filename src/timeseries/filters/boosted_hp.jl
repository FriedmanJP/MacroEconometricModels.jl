# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Boosted HP filter (Phillips & Shi 2021).

Iteratively re-applies the HP filter to the cyclical component until
a data-driven stopping criterion is met, improving trend estimation
for series with stochastic trends.

References:
- Phillips, Peter C. B., and Zhentao Shi. 2021.
  "Boosting: Why You Can Use the HP Filter."
  *International Economic Review* 62 (2): 521–570.
- Mei, Ziwei, Peter C. B. Phillips, and Zhentao Shi. 2024.
  "The boosted HP filter is more general than you might think."
  *Journal of Applied Econometrics* 39 (7): 1260–1281.
"""

# =============================================================================
# Public API
# =============================================================================

"""
    filter_boosted_hp(y::AbstractVector; lambda=1600.0, stopping=:bic, max_iter=100, alpha=0.05) -> BoostedHPFilterResult

Apply the boosted HP filter (Phillips & Shi 2021) for improved trend estimation.

Iteratively re-filters the cyclical component of the standard HP filter.
At each iteration, the cycle is decomposed again and the newly estimated
"trend of the cycle" is added back to the overall trend.

# Stopping criteria
- `:adf` — Stop when the ADF test rejects the null of a unit root in the cycle
  at significance level `alpha` (recommended for detecting stationarity)
- `:bic` — Stop when the Phillips-Shi information criterion increases
  (balances variance reduction against effective degrees of freedom)
- `:fixed` — Run all `max_iter` iterations

# Arguments
- `y::AbstractVector`: Time series data (length ≥ 3)

# Keyword Arguments
- `lambda::Real=1600.0`: HP smoothing parameter
- `stopping::Symbol=:bic`: Stopping criterion (`:adf`, `:bic`, or `:fixed`)
- `max_iter::Int=100`: Maximum number of boosting iterations
- `alpha::Real=0.05`: Significance level for ADF stopping criterion (`0 < alpha < 1`)
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Returns
- `BoostedHPFilterResult{T}` with fields `trend`, `cycle`, `lambda`, `iterations`,
  `stopping`, `bic_path`, `adf_pvalues`, `T_obs`

# Examples
```julia
y = cumsum(randn(200))
result = filter_boosted_hp(y)                             # BIC stopping (default)
result = filter_boosted_hp(y; stopping=:adf, alpha=0.05)  # ADF stopping
result = filter_boosted_hp(y; stopping=:fixed, max_iter=5)
```

# References
- Phillips, P. C. B., & Shi, Z. (2021). *IER* 62(2): 521–570.
- Mei, Z., Phillips, P. C. B., & Shi, Z. (2024). *JAE* 39(7): 1260–1281.
"""
function filter_boosted_hp(y::AbstractVector{T}; lambda::Real=T(1600),
                           stopping::Symbol=:bic, max_iter::Int=100,
                           alpha::Real=T(0.05),
                           dates::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    _validate_data(y, "y")
    T_obs = length(y)
    T_obs < 3 && throw(ArgumentError("Boosted HP requires at least 3 observations, got $T_obs"))
    lambda < 0 && throw(ArgumentError("lambda must be non-negative, got $lambda"))
    max_iter < 1 && throw(ArgumentError("max_iter must be positive, got $max_iter"))
    (0 < alpha < 1) || throw(ArgumentError("alpha must lie in (0, 1), got $alpha"))
    dts = _coerce_model_dates(dates; len=T_obs)
    stopping ∈ (:adf, :bic, :fixed) || throw(ArgumentError(
        "stopping must be :adf, :bic, or :fixed, got :$stopping"))
    stopping === :adf && T_obs < 20 && throw(ArgumentError(
        "Boosted HP with stopping=:adf requires at least 20 observations, got $T_obs"))

    lam = T(lambda)
    sig = T(alpha)
    yv = Vector{T}(y)

    # Build HP smoother matrix and factorize once
    A = _hp_penalty(T_obs, lam)
    F = cholesky(A)

    # Pre-compute eigenvalues of (I − S) for Phillips-Shi IC
    eig_ImS = stopping == :bic ? _eigenvalues_I_minus_S(T_obs, lam) : T[]

    # Initial HP decomposition
    tau = Vector{T}(F \ yv)
    cyc = yv .- tau

    bic_path = T[]
    adf_pvals = T[]
    best_cyc = copy(cyc)
    best_tau = copy(tau)
    best_iter = 1

    # Variance of first HP cycle (IC denominator, computed once)
    var_cyc_hp = stopping == :bic ? var(cyc) : zero(T)

    adf_stopped = false
    if stopping == :bic
        bic_val = _phillips_shi_ic(var(cyc), var_cyc_hp, eig_ImS, T_obs, 1)
        push!(bic_path, bic_val)
        best_bic = bic_val
    elseif stopping == :adf
        pval = _adf_pvalue(cyc)
        push!(adf_pvals, pval)
        if pval < sig
            # Single-pass HP cycle is already stationary: stop at iteration 1 (Phillips & Shi 2021)
            adf_stopped = true
        end
    end

    n_iter = 1
    if !adf_stopped
        for iter in 2:max_iter
            # Re-filter the cycle: extract "trend of cycle"
            cyc_trend = Vector{T}(F \ cyc)
            cyc = cyc .- cyc_trend
            tau = yv .- cyc
            n_iter = iter

            if stopping == :bic
                bic_val = _phillips_shi_ic(var(cyc), var_cyc_hp, eig_ImS, T_obs, iter)
                push!(bic_path, bic_val)
                if bic_val < best_bic
                    best_bic = bic_val
                    best_cyc = copy(cyc)
                    best_tau = copy(tau)
                    best_iter = iter
                else
                    # IC increased: stop at previous iteration
                    break
                end
            elseif stopping == :adf
                pval = _adf_pvalue(cyc)
                push!(adf_pvals, pval)
                if pval < sig
                    # Cycle is stationary: done
                    best_cyc = copy(cyc)
                    best_tau = copy(tau)
                    best_iter = iter
                    break
                end
            end
            # :fixed continues to max_iter
        end
    end

    if stopping == :fixed
        best_cyc = cyc
        best_tau = tau
        best_iter = n_iter
    elseif stopping == :adf && isempty(adf_pvals) == false && all(p -> p >= sig, adf_pvals)
        # ADF never rejected: use last iteration
        best_cyc = cyc
        best_tau = tau
        best_iter = n_iter
    end

    BoostedHPFilterResult(best_tau, best_cyc, lam, best_iter, stopping,
                          bic_path, adf_pvals, T_obs, dts)
end

# Float64 fallback for non-float input
filter_boosted_hp(y::AbstractVector; kwargs...) = filter_boosted_hp(Float64.(y); kwargs...)

# =============================================================================
# Internal helpers
# =============================================================================

"""
    _pentadiag_to_symtridiag!(d0, d1, d2) -> (d0, d1)

Orthogonally reduce a real symmetric pentadiagonal matrix (stored in-place in its
three upper diagonals `d0`, `d1`, `d2`) to symmetric tridiagonal form `(d0, d1)`
via Rutishauser/Schwarz Givens bulge-chasing rotations in O(n²) flops and O(n)
memory (zero dense matrix allocation).
"""
function _pentadiag_to_symtridiag!(d0::Vector{W}, d1::Vector{W}, d2::Vector{W}) where {W<:AbstractFloat}
    n = length(d0)
    n <= 2 && return d0, d1
    two = W(2)
    @inbounds for k in 1:(n - 2)
        b = d2[k]
        b == zero(W) && continue
        a = d1[k]
        r = hypot(a, b)
        c = a / r
        s = b / r
        d1[k] = r
        d2[k] = zero(W)

        i = k + 1
        j = k + 2

        u = d0[i]
        w = d1[i]
        v = d0[j]
        c2 = c * c
        s2 = s * s
        cs = c * s
        d0[i] = c2 * u + two * cs * w + s2 * v
        d0[j] = s2 * u - two * cs * w + c2 * v
        d1[i] = (c2 - s2) * w + cs * (v - u)

        if j + 1 <= n
            t1 = c * d2[i] + s * d1[j]
            t2 = -s * d2[i] + c * d1[j]
            d2[i] = t1
            d1[j] = t2
        end

        bulge = zero(W)
        if j + 2 <= n
            bulge = s * d2[j]
            d2[j] = c * d2[j]
        end

        while bulge != zero(W)
            p = i
            i = p + 2
            j = p + 3
            ap = d2[p]
            rp = hypot(ap, bulge)
            c = ap / rp
            s = bulge / rp
            d2[p] = rp

            p1 = p + 1
            t1 = c * d1[p1] + s * d2[p1]
            t2 = -s * d1[p1] + c * d2[p1]
            d1[p1] = t1
            d2[p1] = t2

            u = d0[i]
            w = d1[i]
            v = d0[j]
            c2 = c * c
            s2 = s * s
            cs = c * s
            d0[i] = c2 * u + two * cs * w + s2 * v
            d0[j] = s2 * u - two * cs * w + c2 * v
            d1[i] = (c2 - s2) * w + cs * (v - u)

            if j + 1 <= n
                t1 = c * d2[i] + s * d1[j]
                t2 = -s * d2[i] + c * d1[j]
                d2[i] = t1
                d1[j] = t2
            end

            if j + 2 <= n
                bulge = s * d2[j]
                d2[j] = c * d2[j]
            else
                bulge = zero(W)
            end
        end
    end
    return d0, d1
end

"""
    _eigenvalues_I_minus_S(T_obs, lam) -> Vector

Compute eigenvalues of `(I − S)` where `S = (I + λD'D)⁻¹`, exploiting the
symmetric pentadiagonal structure of `D D'` (`(T_obs - 2) × (T_obs - 2)` Toeplitz
bands `[6, -4, 1]`). Reduces the banded matrix to `SymTridiagonal` in `O(T_obs)`
memory and computes exact symmetric eigenvalues via LAPACK `stev!`, returning
`λ μᵢ / (1 + λ μᵢ)` (plus the two exact zero eigenvalues from `null(D)`).
"""
function _eigenvalues_I_minus_S(T_obs::Int, lam::T) where {T<:AbstractFloat}
    T_obs <= 0 && return T[]
    T_obs == 1 && return T[zero(T)]
    T_obs == 2 && return T[zero(T), zero(T)]
    lam == zero(T) && return zeros(T, T_obs)
    if isinf(lam)
        out = ones(T, T_obs)
        out[1] = zero(T)
        out[2] = zero(T)
        return out
    end
    if T_obs == 3
        m1 = Float64(lam) * 6.0
        return T[zero(T), zero(T), T(m1 / (1.0 + m1))]
    elseif T_obs == 4
        lam64 = Float64(lam)
        m1 = lam64 * 2.0
        m2 = lam64 * 10.0
        return T[zero(T), zero(T), T(m1 / (1.0 + m1)), T(m2 / (1.0 + m2))]
    end

    # Nonzero eigenvalues of D'D equal all eigenvalues of the (T_obs - 2) × (T_obs - 2)
    # symmetric pentadiagonal Toeplitz matrix D D' with bands (6, -4, 1).
    m = T_obs - 2
    d0 = fill(6.0, m)
    d1 = fill(-4.0, m - 1)
    d2 = fill(1.0, m - 2)
    _pentadiag_to_symtridiag!(d0, d1, d2)
    mu = eigvals!(SymTridiagonal(d0, d1))

    lam64 = Float64(lam)
    out = Vector{T}(undef, T_obs)
    out[1] = zero(T)
    out[2] = zero(T)
    @inbounds for k in 1:m
        mk = max(mu[k], 0.0)
        lm = lam64 * mk
        out[k + 2] = T(lm / (1.0 + lm))
    end
    return out
end

"""
    _phillips_shi_ic(var_r, var_hp, eig_ImS, n, r) -> T

Phillips & Shi (2021) information criterion for boosted HP iteration r:

    IC(r) = Var(cᵣ)/Var(c₁) + log(n)/tr(I−S) · tr(Bᵣ)

where Bᵣ = I − (I−S)^r, tr(I−S) = Σeᵢ, tr((I−S)^r) = Σeᵢʳ,
and tr(Bᵣ) = n − tr((I−S)^r).
"""
function _phillips_shi_ic(var_r::T, var_hp::T, eig_ImS::Vector{T},
                          n::Int, r::Int) where {T<:AbstractFloat}
    var_hp <= zero(T) && return T(Inf)
    tr_ImS = sum(eig_ImS)
    tr_ImS_r = sum(e^r for e in eig_ImS)
    tr_Br = T(n) - tr_ImS_r
    return var_r / var_hp + log(T(n)) / tr_ImS * tr_Br
end

"""Get ADF p-value for cycle stationarity check."""
function _adf_pvalue(cyc::Vector{T}) where {T<:AbstractFloat}
    n = length(cyc)
    n < 20 && throw(ArgumentError(
        "Boosted HP with stopping=:adf requires at least 20 observations, got $n"))
    lag_count = floor(Int, (n - 1)^(1//3))
    try
        result = test_adf(cyc; trend=:trend, lags=lag_count)
        return T(result.pvalue)
    catch _err
        (_is_numerical_fallback_error(_err) || _err isa DataValidationError) || rethrow(_err)
        return one(T)  # if numerical check fails (e.g., constant cycle), assume non-stationary
    end
end
