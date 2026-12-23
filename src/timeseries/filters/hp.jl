# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Hodrick-Prescott filter for trend-cycle decomposition.

Solves min_τ Σ(yₜ - τₜ)² + λ Σ(τₜ₊₁ - 2τₜ + τₜ₋₁)²
via the sparse linear system (I + λ D'D) τ = y.

Reference: Hodrick, Robert J., and Edward C. Prescott. 1997.
"Postwar U.S. Business Cycles: An Empirical Investigation."
*Journal of Money, Credit and Banking* 29 (1): 1–16.
"""

# =============================================================================
# Internal: Second-Difference Penalty Matrix
# =============================================================================

"""
    _hp_penalty(T_obs, lambda) -> SparseMatrixCSC

Build the sparse penalty matrix I + λ D'D where D is the (T-2)×T
second-difference operator. The result is a T×T pentadiagonal SPD matrix.
"""
function _hp_penalty(T_obs::Int, lambda::T) where {T<:AbstractFloat}
    # D is (T_obs-2) x T_obs second-difference matrix
    # D'D is T_obs x T_obs pentadiagonal
    # Build I + lambda * D'D directly using sparse diagonals
    e = ones(T, T_obs)

    # Diagonal bands of D'D (pentadiagonal):
    # Main diagonal: [1, 5, 6, ..., 6, 5, 1] scaled by lambda, plus I
    # Off-diagonal ±1: [-2, -4, -4, ..., -4, -2] scaled by lambda
    # Off-diagonal ±2: [1, 1, ..., 1] scaled by lambda

    d0 = ones(T, T_obs)  # main diagonal (starts with I)
    d1 = zeros(T, T_obs - 1)  # sub/super diagonal ±1
    d2 = zeros(T, T_obs - 2)  # sub/super diagonal ±2

    # Fill D'D contributions
    d0[1] += lambda
    if T_obs == 3
        d0[2] += T(4) * lambda
    else
        d0[2] += T(5) * lambda
        @inbounds for i in 3:(T_obs - 2)
            d0[i] += T(6) * lambda
        end
        d0[T_obs - 1] += T(5) * lambda
    end
    d0[T_obs] += lambda

    # D'D off-diagonal ±1
    d1[1] += T(-2) * lambda
    @inbounds for i in 2:(T_obs - 2)
        d1[i] += T(-4) * lambda
    end
    d1[T_obs - 1] += T(-2) * lambda

    # D'D off-diagonal ±2
    @inbounds for i in 1:(T_obs - 2)
        d2[i] += lambda
    end

    spdiagm(0 => d0, 1 => d1, -1 => d1, 2 => d2, -2 => d2)
end

"""
    _hp_solve_pentadiag(y::AbstractVector{T}, lam::T) -> Vector{T}

Solve the symmetric positive-definite pentadiagonal HP system
`(I + lam * D₂' * D₂) * tau = y` via pure-Julia O(T) banded `LDLᵀ` factorization
and forward/backward substitution. Works natively on any `AbstractFloat`
(`Float32`, `Float64`, `BigFloat`) with zero SuiteSparse overhead (#992).
"""
function _hp_solve_pentadiag(y::AbstractVector{T}, lam::T) where {T<:AbstractFloat}
    n = length(y)
    n >= 3 || throw(ArgumentError("_hp_solve_pentadiag requires length >= 3, got $n"))
    # Accumulate in at least Float64 so large λ (e.g. 129600 for monthly data, κ ≈ 2e6)
    # never suffers catastrophic cancellation on Float32 inputs, while keeping BigFloat native.
    W = promote_type(T, Float64)
    lamW = W(lam)
    d = Vector{W}(undef, n)
    l1 = Vector{W}(undef, n - 1)
    l2 = Vector{W}(undef, n - 2)
    tau = Vector{W}(undef, n)

    oneW = one(W)
    two_lam = W(2) * lamW
    four_lam = W(4) * lamW
    five_lam = W(5) * lamW
    six_lam = W(6) * lamW

    # Banded LDLᵀ factorization: M = L * Diagonal(d) * L'
    @inbounds for i in 1:n
        a_i = if n == 3
            i == 2 ? (oneW + four_lam) : (oneW + lamW)
        elseif n == 4
            (i == 1 || i == 4) ? (oneW + lamW) : (oneW + five_lam)
        else
            if i == 1 || i == n
                oneW + lamW
            elseif i == 2 || i == n - 1
                oneW + five_lam
            else
                oneW + six_lam
            end
        end
        t1 = i >= 2 ? l1[i - 1] * d[i - 1] : zero(W)
        t2 = i >= 3 ? l2[i - 2] * d[i - 2] : zero(W)
        di = a_i - (i >= 2 ? l1[i - 1] * t1 : zero(W)) - (i >= 3 ? l2[i - 2] * t2 : zero(W))
        d[i] = di
        inv_di = oneW / di
        if i <= n - 1
            b_i = (i == 1 || i == n - 1) ? -two_lam : -four_lam
            l1[i] = (b_i - (i >= 2 ? l2[i - 1] * t1 : zero(W))) * inv_di
        end
        if i <= n - 2
            l2[i] = lamW * inv_di
        end
    end

    # Forward solve: L * z = y (stored in tau)
    @inbounds for i in 1:n
        s = W(y[i])
        if i >= 2
            s -= l1[i - 1] * tau[i - 1]
        end
        if i >= 3
            s -= l2[i - 2] * tau[i - 2]
        end
        tau[i] = s
    end

    # Diagonal scaling: z <- D⁻¹ * z
    @inbounds for i in 1:n
        tau[i] /= d[i]
    end

    # Back solve: L' * tau = z
    @inbounds for i in n:-1:1
        s = tau[i]
        if i <= n - 1
            s -= l1[i] * tau[i + 1]
        end
        if i <= n - 2
            s -= l2[i] * tau[i + 2]
        end
        tau[i] = s
    end

    return T === W ? tau : T.(tau)
end

# =============================================================================
# Public API
# =============================================================================

"""
    filter_hp(y::AbstractVector; lambda=1600.0) -> HPFilterResult

Apply the Hodrick-Prescott filter to decompose time series `y` into trend and cycle.

Solves the optimization problem:
```math
\\min_\\tau \\sum_{t=1}^T (y_t - \\tau_t)^2 + \\lambda \\sum_{t=2}^{T-1} (\\tau_{t+1} - 2\\tau_t + \\tau_{t-1})^2
```

Implementation uses a pure-Julia O(T) symmetric pentadiagonal `LDLᵀ` factorization.

# Arguments
- `y::AbstractVector`: Time series data (length ≥ 3)

# Keyword Arguments
- `lambda::Real=1600.0`: Smoothing parameter. Common values: 6.25 (annual),
  1600 (quarterly, default), 129600 (monthly)
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Returns
- `HPFilterResult{T}` with fields `trend`, `cycle`, `lambda`, `T_obs`

# Examples
```julia
y = cumsum(randn(200))
result = filter_hp(y)
result = filter_hp(y; lambda=6.25)  # annual data
```

# References
- Hodrick, R. J., & Prescott, E. C. (1997). *JMCB* 29(1): 1–16.
"""
function filter_hp(y::AbstractVector{T}; lambda::Real=T(1600),
                   dates::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    _validate_data(y, "y")
    T_obs = length(y)
    T_obs < 3 && throw(ArgumentError("HP filter requires at least 3 observations, got $T_obs"))
    lambda < 0 && throw(ArgumentError("lambda must be non-negative, got $lambda"))
    dts = _coerce_model_dates(dates; len=T_obs)

    lam = T(lambda)

    # Special case: lambda = 0 means no smoothing → trend = y
    if lam == zero(T)
        return HPFilterResult(copy(Vector{T}(y)), zeros(T, T_obs), lam, T_obs, dts)
    end

    # Solve (I + λ D'D) τ = y via pure-Julia O(T) pentadiagonal LDLᵀ (#992)
    tau = _hp_solve_pentadiag(y, lam)
    cyc = Vector{T}(y) .- tau

    HPFilterResult(tau, cyc, lam, T_obs, dts)
end

# Float64 fallback for non-float input
filter_hp(y::AbstractVector; kwargs...) = filter_hp(Float64.(y); kwargs...)
