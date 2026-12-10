# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# =============================================================================
# Local Projections via GMM
# =============================================================================

"""
    lp_gmm_moments(Y::AbstractMatrix{T}, shock_var::Int, h::Int, theta,
                   lags::Int) -> Matrix{T}

Construct moment conditions for LP estimated via GMM.

Moments: E[Z_t * ε_{t+h}] = 0 where ε_{t+h} = y_{t+h} - θ' * X_t
and Z includes all exogenous variables.

This is useful when you need to impose cross-equation restrictions.
"""
function lp_gmm_moments(Y::AbstractMatrix{T}, shock_var::Int, h::Int, theta,
                        lags::Int) where {T<:AbstractFloat}
    T_obs, n = size(Y)
    t_start = lags + 1
    t_end = T_obs - h

    T_eff = t_end - t_start + 1
    k = 2 + n * lags  # intercept + shock + lagged controls

    # theta is k-vector for single response variable
    length(theta) == k || throw(DimensionMismatch(
        "lp_gmm_moments: length(theta)=$(length(theta)) does not match k=$k LP regressors (2 + n*lags with n=$n, lags=$lags) — supply a parameter vector of length $k."))

    # Construct moments: Z_t * ε_{t+h}
    # Z = X (exogenous instruments = regressors in LP)
    moments = Matrix{T}(undef, T_eff, k)

    for (i, t) in enumerate(t_start:t_end)
        # Response
        y_th = Y[t + h, shock_var]  # Response variable (could be generalized)

        # Regressors
        x_t = Vector{T}(undef, k)
        x_t[1] = one(T)  # Intercept
        x_t[2] = Y[t, shock_var]  # Shock

        col = 3
        for lag in 1:lags
            for var in 1:n
                x_t[col] = Y[t - lag, var]
                col += 1
            end
        end

        # Residual
        eps_th = y_th - dot(x_t, theta)

        # Moment: Z_t * ε_{t+h}
        moments[i, :] = x_t .* eps_th
    end

    moments
end

"""
    estimate_lp_gmm(Y::AbstractMatrix{T}, shock_var::Int, horizon::Int;
                    lags::Int=4, weighting::Symbol=:two_step) -> Vector{GMMModel{T}}

Estimate horizon-by-horizon Local Projections via Generalized Method of Moments (GMM).

# Arguments
- `Y::AbstractMatrix{T}`: `T_obs × n` multivariate time-series matrix.
- `shock_var::Int`: Column index of the shock variable in `Y`.
- `horizon::Int`: Maximum impulse response horizon (`h = 0, ..., horizon`).

# Keyword Arguments
- `lags::Int=4`: Number of control lags included in the orthogonality conditions.
- `weighting::Symbol=:two_step`: GMM weighting matrix scheme passed to [`estimate_gmm`](@ref) (e.g., `:two_step`, `:iterated`, or `:identity`).

# Returns
- `Vector{GMMModel{T}}`: Vector of length `horizon + 1` containing one estimated [`GMMModel`](@ref) per horizon.
"""
function estimate_lp_gmm(Y::AbstractMatrix{T}, shock_var::Int, horizon::Int;
                         lags::Int=4, weighting::Symbol=:two_step) where {T<:AbstractFloat}
    T_obs, n = size(Y)
    k = 2 + n * lags

    models = Vector{GMMModel{T}}(undef, horizon + 1)

    for h in 0:horizon
        # Moment function for horizon h
        function moment_fn(theta, data)
            lp_gmm_moments(data, shock_var, h, theta, lags)
        end

        # Initial estimate from OLS
        theta0 = zeros(T, k)

        # Estimate via GMM
        models[h + 1] = estimate_gmm(moment_fn, theta0, Y; weighting=weighting)
    end

    models
end
