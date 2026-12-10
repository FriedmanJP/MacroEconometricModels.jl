# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# =============================================================================
# VAR Matrix Construction Helpers (relocated from src/core/utils.jl, API-02/#1024)
# =============================================================================

"""
    construct_var_matrices(Y::AbstractMatrix{T}, p::Int) -> (Matrix{T}, Matrix{T})

Construct the lagged response and regressor design matrices for a `VAR(p)` model
``Y_{\\text{eff}} = X B + U``, where ``X = [1, Y_{t-1}, \\dots, Y_{t-p}]``.

# Arguments
- `Y::AbstractMatrix{T}`: `T_obs × n` endogenous data matrix (`T_obs > p`).
- `p::Int`: Number of VAR lags.

# Returns
- `(Y_eff::Matrix{T}, X::Matrix{T})`: Effective response matrix (`(T_obs - p) × n`) and regressor design matrix (`(T_obs - p) × (1 + n * p)`).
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

"""
    extract_ar_coefficients(B::AbstractMatrix{T}, n::Int, p::Int) -> Vector{Matrix{T}}

Extract the `p` autoregressive lag coefficient matrices ``[A_1, \\dots, A_p]`` (each `n × n`)
from the stacked `VAR(p)` coefficient matrix `B` (`(1 + n * p) × n`).

# Arguments
- `B::AbstractMatrix{T}`: Stacked coefficient matrix with intercept in row 1.
- `n::Int`: Number of endogenous variables.
- `p::Int`: VAR lag order.

# Returns
- `Vector{Matrix{T}}`: Length-`p` vector of `n × n` lag matrices `[A_1, ..., A_p]`.
"""
function extract_ar_coefficients(B::AbstractMatrix{T}, n::Int, p::Int) where {T}
    [Matrix{T}(B[(2 + (i-1)*n):(1 + i*n), :]') for i in 1:p]
end

"""
    companion_matrix(B::AbstractMatrix{T}, n::Int, p::Int) -> Matrix{T}

Construct the `(n * p) × (n * p)` companion transition matrix `F` mapping a `VAR(p)`
model into its equivalent first-order `VAR(1)` state-space representation.

# Arguments
- `B::AbstractMatrix{T}`: Stacked `VAR(p)` coefficient matrix (`(1 + n * p) × n`).
- `n::Int`: Number of endogenous variables.
- `p::Int`: VAR lag order.

# Returns
- `Matrix{T}`: Companion matrix `F` whose eigenvalues determine VAR stability.
"""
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
