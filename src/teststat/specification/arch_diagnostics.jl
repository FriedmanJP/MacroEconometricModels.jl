# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Diagnostic tests for ARCH/GARCH effects.
"""

# =============================================================================
# ARCH-LM Test (Engle 1982)
# =============================================================================

"""
    test_arch_lm(y_or_model, q=5)

ARCH-LM test for conditional heteroskedasticity (Engle 1982).

H₀: No ARCH effects (α₁ = ... = αq = 0)
H₁: ARCH(q) effects present

Test statistic: T·R² from regression of ε²ₜ on ε²ₜ₋₁,...,ε²ₜ₋q, distributed χ²(q).

# Arguments
- `y_or_model`: Raw data vector or AbstractVolatilityModel (uses standardized residuals)
- `q`: Number of lags (default 5)

# Returns
Named tuple `(statistic, pvalue, q)`.

# Examples
```julia
result = test_arch_lm(randn(500), 5)
println("p-value: ", result.pvalue)
```
"""
function test_arch_lm(y::AbstractVector{T}, q::Int=5) where {T<:AbstractFloat}
    q < 1 && throw(ArgumentError("Number of lags q must be ≥ 1"))
    _validate_data(y, "y")
    n = length(y)
    # Auxiliary regression has n_eff = n - q observations and q + 1 regressors; need n_eff > q + 1
    n < 2 * q + 2 && throw(ArgumentError(
        "Need at least 2q + 2 = $(2 * q + 2) observations for ARCH-LM($q) (got n=$n; n_eff = n - q must exceed q + 1)"))

    u = y .- mean(y)
    su = maximum(abs, u)
    su <= floatmin(T) && return (statistic=zero(T), pvalue=one(T), q=q)
    eps_sq = (u ./ su) .^ 2
    _arch_lm_core(eps_sq, q)
end

function test_arch_lm(m::AbstractVolatilityModel, q::Int=5)
    q < 1 && throw(ArgumentError("Number of lags q must be ≥ 1"))
    _validate_data(m.standardized_residuals, "standardized_residuals")
    n = length(m.standardized_residuals)
    n < 2 * q + 2 && throw(ArgumentError(
        "Need at least 2q + 2 = $(2 * q + 2) observations for ARCH-LM($q) (got n=$n; n_eff = n - q must exceed q + 1)"))
    sr = m.standardized_residuals
    T = eltype(sr)
    s = maximum(abs, sr)
    s <= floatmin(T) && return (statistic=zero(T), pvalue=one(T), q=q)
    _arch_lm_core((sr ./ s) .^ 2, q)
end

function _arch_lm_core(eps_sq::Vector{T}, q::Int) where {T}
    n = length(eps_sq)
    n_eff = n - q

    # Scale-invariance: an O(1) intercept mixed with O(sd⁴) squared-residual
    # columns is disastrously conditioned when residuals are small (e.g. CPI
    # growth). Standardize ε² by its sample mean so columns are O(1); R² is
    # invariant to a common positive scale of y and the lagged columns.
    m2 = mean(eps_sq)
    scale = m2 > zero(T) ? m2 : one(T)
    e2 = eps_sq ./ scale

    # Build regression: ε²ₜ on [1, ε²ₜ₋₁, ..., ε²ₜ₋q]
    X = ones(T, n_eff, q + 1)
    for lag in 1:q
        X[:, lag+1] = e2[q+1-lag:n-lag]
    end
    y_reg = e2[q+1:n]

    # OLS (silent: cond guard below handles near-singularity)
    XtX = X' * X
    XtX_inv = robust_inv(XtX; silent=true)
    beta = XtX_inv * (X' * y_reg)
    fitted = X * beta
    resid = y_reg .- fitted

    # R²
    ss_res = sum(abs2, resid)
    ss_tot = sum(abs2, y_reg .- mean(y_reg))
    r2 = ss_tot > zero(T) ? one(T) - ss_res / ss_tot : zero(T)
    r2 = clamp(r2, zero(T), one(T))

    statistic = T(n_eff) * r2
    pvalue = one(T) - cdf(Chisq(q), statistic)

    (statistic=statistic, pvalue=pvalue, q=q)
end

test_arch_lm(y::AbstractVector, q::Int=5) = test_arch_lm(Float64.(y), q)

# =============================================================================
# Ljung-Box Test on Squared Residuals
# =============================================================================

"""
    test_ljung_box_squared(z_or_model; lags::Int=10)

Ljung-Box test on squared (standardized) residuals.

H₀: No serial correlation in z²ₜ
H₁: Serial correlation present in z²ₜ

Test statistic: Q = n(n+2) Σₖ ρ̂²ₖ/(n-k), distributed χ²(lags).

# Arguments
- `z_or_model`: Standardized residuals vector or AbstractVolatilityModel
- `lags`: Number of lags (default 10)

# Returns
Named tuple `(statistic, pvalue, lags)`.
"""
function test_ljung_box_squared(z::AbstractVector{T}; lags::Int=10) where {T<:AbstractFloat}
    lags < 1 && throw(ArgumentError("Number of lags must be ≥ 1, got $lags"))
    _validate_data(z, "z")
    n = length(z)
    n < lags + 2 && throw(ArgumentError("Need at least lags+2 observations"))

    # Rescale before squaring so Var(z²) ~ 2·std(z)⁴ never underflows/overflows (e.g. std = 5e-5).
    s = maximum(abs, z)
    s <= floatmin(T) && return (statistic=zero(T), pvalue=one(T), lags=lags)
    z_scaled = z ./ s
    z_sq = z_scaled .^ 2
    z_sq_centered = z_sq .- mean(z_sq)
    maximum(abs, z_sq_centered) <= T(100) * eps(T) && return (statistic=zero(T), pvalue=one(T), lags=lags)
    gamma0 = sum(abs2, z_sq_centered) / n
    gamma0 <= zero(T) && return (statistic=zero(T), pvalue=one(T), lags=lags)

    Q = zero(T)
    for k in 1:lags
        rho_k = sum(z_sq_centered[1:n-k] .* z_sq_centered[k+1:n]) / (n * gamma0)
        Q += rho_k^2 / (n - k)
    end
    Q *= T(n) * T(n + 2)

    pvalue = one(T) - cdf(Chisq(lags), Q)

    (statistic=Q, pvalue=pvalue, lags=lags)
end

function test_ljung_box_squared(m::AbstractVolatilityModel; lags::Int=10)
    test_ljung_box_squared(m.standardized_residuals; lags=lags)
end

test_ljung_box_squared(z::AbstractVector; lags::Int=10) = test_ljung_box_squared(Float64.(z); lags=lags)
