# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# =============================================================================
# VAR Matrix Construction Helpers (relocated from src/core/utils.jl, API-02/#1024)
# =============================================================================

"""
Construct VAR design matrices: Y_eff = X * B + U.
Returns (Y_eff, X) where X = [1, Y_{t-1}, ..., Y_{t-p}].
"""
function construct_var_matrices(Y::AbstractMatrix{T}, p::Int) where {T<:AbstractFloat}
    T_obs, n = size(Y)
    T_obs <= p && throw(ArgumentError("Not enough observations (T=$T_obs) for p=$p lags"))

    T_eff = T_obs - p
    Y_eff = Y[(p+1):end, :]
    X = Matrix{T}(undef, T_eff, 1 + n*p)
    @views X[:, 1] .= one(T)

    @inbounds for lag in 1:p
        cols = (2 + (lag-1)*n):(1 + lag*n)
        rows = (p+1-lag):(T_obs-lag)
        @views X[:, cols] .= Y[rows, :]
    end
    Y_eff, X
end
construct_var_matrices(Y::AbstractMatrix, p::Int) = construct_var_matrices(float.(Y), p)

"""Extract AR coefficient matrices [A₁, ..., Aₚ] from stacked B matrix."""
function extract_ar_coefficients(B::AbstractMatrix{T}, n::Int, p::Int) where {T}
    [Matrix{T}(B[(2 + (i-1)*n):(1 + i*n), :]') for i in 1:p]
end

"""Construct companion matrix F for VAR(p) → VAR(1) representation."""
function companion_matrix(B::AbstractMatrix{T}, n::Int, p::Int) where {T<:AbstractFloat}
    np = n * p
    F = zeros(T, np, np)
    A_coeffs = extract_ar_coefficients(B, n, p)

    @inbounds for i in 1:p
        F[1:n, ((i-1)*n+1):(i*n)] .= A_coeffs[i]
    end
    if p > 1
        @inbounds for i in 1:(p-1)
            F[(i*n+1):((i+1)*n), ((i-1)*n+1):(i*n)] .= I(n)
        end
    end
    F
end
