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
                   lags::Int; response_var::Int=shock_var) -> Matrix{T}

Construct moment conditions for Local Projections estimated via GMM.

Moments: ``E[X_t \\cdot \\varepsilon_{t+h}] = 0`` where
``\\varepsilon_{t+h} = y_{t+h, \\text{response\\_var}} - \\theta' X_t`` and
``X_t = [1, y_{t, \\text{shock\\_var}}, y_{t-1}', \\dots, y_{t-\\text{lags}}']'``.

# Arguments
- `Y::AbstractMatrix{T}`: `T_obs × n` multivariate time-series matrix.
- `shock_var::Int`: Column index of the shock variable in `Y`.
- `h::Int`: Impulse response horizon (`h >= 0`).
- `theta`: Parameter vector of length `2 + n * lags`.
- `lags::Int`: Number of control lags (`lags >= 0`).

# Keyword Arguments
- `response_var::Int=shock_var`: Column index of the response variable in `Y`.
"""
function lp_gmm_moments(Y::AbstractMatrix{T}, shock_var::Int, h::Int, theta,
                        lags::Int; response_var::Int=shock_var) where {T<:AbstractFloat}
    T_obs, n = size(Y)
    1 <= shock_var <= n || throw(ArgumentError(
        "lp_gmm_moments: shock_var=$shock_var is out of bounds for $n variables — choose an index in 1:$n."))
    1 <= response_var <= n || throw(ArgumentError(
        "lp_gmm_moments: response_var=$response_var is out of bounds for $n variables — choose an index in 1:$n."))
    h >= 0 || throw(ArgumentError(
        "lp_gmm_moments: horizon h must be non-negative, got h=$h."))
    lags >= 0 || throw(ArgumentError(
        "lp_gmm_moments: lags must be non-negative, got lags=$lags."))
    t_start, t_end = compute_horizon_bounds(T_obs, h, lags)

    T_eff = t_end - t_start + 1
    k = 2 + n * lags  # intercept + shock + lagged controls

    # theta is k-vector for single response variable
    length(theta) == k || throw(DimensionMismatch(
        "lp_gmm_moments: length(theta)=$(length(theta)) does not match k=$k LP regressors (2 + n*lags with n=$n, lags=$lags) — supply a parameter vector of length $k."))

    # Construct moments: X_t * ε_{t+h}
    ET = promote_type(T, eltype(theta))
    moments = Matrix{ET}(undef, T_eff, k)
    x_t = Vector{T}(undef, k)

    @inbounds for (i, t) in enumerate(t_start:t_end)
        y_th = Y[t + h, response_var]

        x_t[1] = one(T)
        x_t[2] = Y[t, shock_var]

        col = 3
        for lag in 1:lags
            for var in 1:n
                x_t[col] = Y[t - lag, var]
                col += 1
            end
        end

        eps_th = y_th - dot(x_t, theta)
        for j in 1:k
            moments[i, j] = x_t[j] * eps_th
        end
    end

    moments
end

"""
    estimate_lp_gmm(Y::AbstractMatrix{T}, shock_var::Int, horizon::Int;
                    response_var::Int=shock_var, lags::Int=4,
                    weighting::Symbol=:two_step, hac::Bool=true,
                    bandwidth::Int=0) -> Vector{GMMModel{T}}

Estimate horizon-by-horizon Local Projections via Generalized Method of Moments (GMM)
with horizon-aware HAC covariance (`bandwidth >= h + 1` for `h >= 1` when `bandwidth == 0`).

# Arguments
- `Y::AbstractMatrix{T}`: `T_obs × n` multivariate time-series matrix.
- `shock_var::Int`: Column index of the shock variable in `Y`.
- `horizon::Int`: Maximum impulse response horizon (`h = 0, ..., horizon`).

# Keyword Arguments
- `response_var::Int=shock_var`: Column index of the response variable in `Y`.
- `lags::Int=4`: Number of control lags included in the orthogonality conditions.
- `weighting::Symbol=:two_step`: GMM weighting matrix scheme passed to [`estimate_gmm`](@ref) (e.g., `:two_step`, `:iterated`, or `:identity`).
- `hac::Bool=true`: Use horizon-aware HAC covariance estimation for the weighting matrix and SEs.
- `bandwidth::Int=0`: Fixed HAC bandwidth (`0` selects `max(optimal_bandwidth_andrews, h + 1)` at `h >= 1`).

# Returns
- `Vector{GMMModel{T}}`: Vector of length `horizon + 1` containing one estimated [`GMMModel`](@ref) per horizon `h = 0:horizon`.
"""
function estimate_lp_gmm(Y::AbstractMatrix{T}, shock_var::Int, horizon::Int;
                         response_var::Int=shock_var,
                         lags::Int=4, weighting::Symbol=:two_step,
                         hac::Bool=true, bandwidth::Int=0) where {T<:AbstractFloat}
    _validate_data(Y, "Y")
    T_obs, n = size(Y)
    1 <= shock_var <= n || throw(ArgumentError(
        "estimate_lp_gmm: shock_var=$shock_var is out of bounds for $n variables — choose an index in 1:$n."))
    1 <= response_var <= n || throw(ArgumentError(
        "estimate_lp_gmm: response_var=$response_var is out of bounds for $n variables — choose an index in 1:$n."))
    horizon >= 0 || throw(ArgumentError(
        "estimate_lp_gmm: horizon must be non-negative, got horizon=$horizon."))
    lags >= 0 || throw(ArgumentError(
        "estimate_lp_gmm: lags must be non-negative, got lags=$lags."))
    bandwidth >= 0 || throw(ArgumentError(
        "estimate_lp_gmm: bandwidth must be non-negative, got bandwidth=$bandwidth."))
    k = 2 + n * lags
    T_eff_H = T_obs - lags - horizon
    T_eff_H > k || throw(SpecificationError(
        "estimate_lp_gmm: insufficient effective observations (T_obs=$T_obs, T_eff=$T_eff_H at horizon=$horizon with lags=$lags, k=$k) — need T_obs - lags - horizon > $k.";
        context="estimate_lp_gmm"))

    models = Vector{GMMModel{T}}(undef, horizon + 1)

    for h in 0:horizon
        moment_fn(theta, data) = lp_gmm_moments(data, shock_var, h, theta, lags;
                                                response_var=response_var)

        # Degenerate own-shock identity at h = 0 (y_t === x_t[2] ⇒ residuals ≡ 0, S ≡ 0):
        # initialize at exact identity e_2 and avoid inverting an identically zero weight matrix.
        if h == 0 && response_var == shock_var
            theta0 = zeros(T, k)
            theta0[2] = one(T)
            models[h + 1] = estimate_gmm(moment_fn, theta0, Y; weighting=:identity, hac=false)
            continue
        end

        # Closed-form OLS initial value (exact for just-identified linear LP moments) and
        # horizon-aware HAC bandwidth floor >= h + 1 for MA(h - 1) LP residuals.
        Y_h, X_h, _ = construct_lp_matrices(Y, shock_var, h, lags; response_vars=[response_var])
        y_h = vec(Y_h)
        theta0 = _equilibrated_gram_inv(X_h' * X_h) * (X_h' * y_h)
        u_ols = y_h - X_h * theta0
        bw_h = if !hac
            0
        elseif bandwidth > 0
            bandwidth
        elseif h > 0
            max(optimal_bandwidth_andrews(u_ols), h + 1)
        else
            0
        end

        models[h + 1] = estimate_gmm(moment_fn, theta0, Y; weighting=weighting,
                                     hac=hac, bandwidth=bw_h)
    end

    models
end

estimate_lp_gmm(Y::AbstractMatrix, shock_var::Int, horizon::Int; kwargs...) =
    estimate_lp_gmm(Float64.(Y), shock_var, horizon; kwargs...)
