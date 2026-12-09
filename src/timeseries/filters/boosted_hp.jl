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
                           alpha::Real=T(0.05)) where {T<:AbstractFloat}
    T_obs = length(y)
    T_obs < 3 && throw(ArgumentError("Boosted HP requires at least 3 observations, got $T_obs"))
    lambda < 0 && throw(ArgumentError("lambda must be non-negative, got $lambda"))
    max_iter < 1 && throw(ArgumentError("max_iter must be positive, got $max_iter"))
    (0 < alpha < 1) || throw(ArgumentError("alpha must lie in (0, 1), got $alpha"))
    stopping ∈ (:adf, :bic, :fixed) || throw(ArgumentError(
        "stopping must be :adf, :bic, or :fixed, got :$stopping"))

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

    if stopping == :bic
        bic_val = _phillips_shi_ic(var(cyc), var_cyc_hp, eig_ImS, T_obs, 1)
        push!(bic_path, bic_val)
        best_bic = bic_val
    elseif stopping == :adf
        pval = _adf_pvalue(cyc)
        push!(adf_pvals, pval)
    end

    n_iter = 1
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
                          bic_path, adf_pvals, T_obs)
end

# Float64 fallback for non-float input
filter_boosted_hp(y::AbstractVector; kwargs...) = filter_boosted_hp(Float64.(y); kwargs...)

# =============================================================================
# Internal helpers
# =============================================================================

"""
    _eigenvalues_I_minus_S(T_obs, lam) -> Vector

Compute eigenvalues of (I − S) where S = (I + λD'D)⁻¹.
Since A = I + λD'D has eigenvalues eᵢ, S has eigenvalues 1/eᵢ,
and (I − S) has eigenvalues 1 − 1/eᵢ = λμᵢ/(1 + λμᵢ).
"""
function _eigenvalues_I_minus_S(T_obs::Int, lam::T) where {T<:AbstractFloat}
    A = _hp_penalty(T_obs, lam)
    eigs = eigvals(Matrix(A))
    return [one(T) - one(T) / e for e in eigs]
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
    n < 5 && return one(T)  # too short to test
    lag_count = floor(Int, (n - 1)^(1//3))
    try
        result = test_adf(cyc; trend=:trend, lags=lag_count)
        return T(result.pvalue)
    catch
        return one(T)  # if test fails, assume non-stationary
    end
end
