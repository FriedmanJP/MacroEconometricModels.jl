# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Estimation functions for AR, MA, ARMA, and ARIMA models.

Implements:
- OLS for AR models
- CSS (Conditional Sum of Squares) for MA/ARMA initialization
- MLE via Kalman filter for exact likelihood
- CSS+MLE: CSS initialization followed by MLE refinement
"""


# =============================================================================
# Shared Helpers
# =============================================================================

"""
    _pack_arma_params(c, phi, theta; include_intercept=true, log_sigma2=nothing)

Pack ARMA parameters into a single vector for optimization.
"""
function _pack_arma_params(c::T, phi::Vector{T}, theta::Vector{T};
                            include_intercept::Bool=true,
                            log_sigma2::Union{Nothing,T}=nothing) where {T}
    params = T[]
    include_intercept && push!(params, c)
    append!(params, phi)
    append!(params, theta)
    log_sigma2 !== nothing && push!(params, log_sigma2)
    params
end

"""
    _compute_aic_bic(loglik, k, n)

Compute AIC and BIC from log-likelihood, number of parameters k, and sample size n.
"""
_compute_aic_bic(loglik::T, k::Int, n::Int) where {T} =
    (-2 * loglik + 2 * k, -2 * loglik + k * log(T(n)))

"""
    _count_params(p, q; include_intercept=true)

Count total number of parameters: intercept + AR + MA + sigma2.
"""
_count_params(p::Int, q::Int; include_intercept::Bool=true) =
    (include_intercept ? 1 : 0) + p + q + 1

"""
    _white_noise_fit(y; include_intercept=true)

Fit a white-noise (p=0, q=0) model. Returns (c, sigma2, loglik, residuals, fitted).
"""
function _white_noise_fit(y::Vector{T}; include_intercept::Bool=true) where {T}
    n = length(y)
    c = include_intercept ? mean(y) : zero(T)
    residuals = y .- c
    sigma2 = sum(abs2, residuals) / n
    fitted = fill(c, n)
    sigma2_safe = max(sigma2, floatmin(T))
    loglik = -T(n/2) * log(T(2π)) - T(n/2) * log(sigma2_safe) - sum(abs2, residuals) / (2 * sigma2_safe)
    (c, sigma2, loglik, residuals, fitted)
end

# =============================================================================
# Input Validation
# =============================================================================

"""Validate ARIMA inputs."""
function _validate_arima_inputs(y::AbstractVector{T}, p::Int, d::Int, q::Int;
                                include_intercept::Bool=true) where {T}
    n = length(y)
    n < 10 && throw(ArgumentError("Time series too short (n=$n). Need at least 10 observations."))
    p < 0 && throw(ArgumentError("AR order p must be non-negative, got p=$p"))
    d < 0 && throw(ArgumentError("Integration order d must be non-negative, got d=$d"))
    q < 0 && throw(ArgumentError("MA order q must be non-negative, got q=$q"))
    n_par = _count_params(p, q; include_intercept=include_intercept)
    min_req = max(max(p, q) + 2, max(p, q) + n_par)
    n - d <= min_req && throw(ArgumentError(
        "Not enough observations after differencing ($(n-d)) for p=$p, q=$q (need > $min_req)"))
end

# =============================================================================
# Differencing
# =============================================================================

"""Apply d-order differencing to a time series."""
function _difference(y::Vector{T}, d::Int) where {T<:AbstractFloat}
    d == 0 && return copy(y)
    y_diff = copy(y)
    for _ in 1:d
        y_diff = diff(y_diff)
    end
    y_diff
end

# =============================================================================
# Initial Parameter Estimation
# =============================================================================

"""
    _yule_walker(y, p) -> phi

Estimate AR coefficients via Yule-Walker equations.
"""
function _yule_walker(y::Vector{T}, p::Int) where {T<:AbstractFloat}
    p == 0 && return T[]

    n = length(y)
    y_centered = y .- mean(y)

    # Compute autocorrelations
    gamma = zeros(T, p + 1)
    for k in 0:p
        gamma[k+1] = sum(y_centered[1:n-k] .* y_centered[k+1:n]) / n
    end

    # Build Toeplitz matrix
    R = zeros(T, p, p)
    for i in 1:p, j in 1:p
        R[i, j] = gamma[abs(i - j) + 1]
    end

    # Solve for AR coefficients
    r = gamma[2:p+1]
    try
        phi = R \ r
        # Truncate to ensure stationarity if needed
        return _truncate_to_stationary(phi)
    catch e
        # A singular Toeplitz system (e.g. a (near-)constant series) has no Yule-Walker
        # solution — return a small stationary INIT for the optimizer. This is a starting
        # point, never a returned fit (`converged` reflects Optim.converged), so it is honest.
        # Genuine programming errors (MethodError/BoundsError/…) propagate.
        (e isa LinearAlgebra.SingularException || e isa LinearAlgebra.LAPACKException ||
         e isa LinearAlgebra.PosDefException || e isa DomainError) || rethrow(e)
        return fill(T(0.1), p)
    end
end

"""Scale coefficients until all companion-matrix eigenvalues lie inside the unit circle."""
function _truncate_to_stable(coeffs::Vector{T}; max_iter::Int=100) where {T<:AbstractFloat}
    _roots_inside_unit_circle(coeffs) && return coeffs
    scale = T(0.99)
    coeffs_new = copy(coeffs)
    for _ in 1:max_iter
        coeffs_new .*= scale
        _roots_inside_unit_circle(coeffs_new) && return coeffs_new
    end
    return zeros(T, length(coeffs))
end

"""Truncate AR coefficients to ensure stationarity."""
_truncate_to_stationary(phi::Vector{T}; kw...) where {T<:AbstractFloat} = _truncate_to_stable(phi; kw...)


"""
    _innovations_algorithm(y, q) -> theta

Estimate MA coefficients via innovations algorithm.
"""
function _innovations_algorithm(y::Vector{T}, q::Int) where {T<:AbstractFloat}
    q == 0 && return T[]

    n = length(y)
    y_centered = y .- mean(y)

    # Compute autocovariances
    gamma = zeros(T, q + 1)
    for k in 0:q
        gamma[k+1] = sum(y_centered[1:n-k] .* y_centered[k+1:n]) / n
    end

    # Innovations algorithm
    theta = zeros(T, q, q)
    v = zeros(T, q + 1)
    v[1] = gamma[1]
    v[1] <= eps(T) && return zeros(T, q)

    for n_iter in 1:q
        for k in 0:n_iter-1
            sum_term = zero(T)
            for j in 0:k-1
                sum_term += theta[k, k-j] * theta[n_iter, n_iter-j] * v[j+1]
            end
            if v[k+1] <= eps(T) * max(gamma[1], one(T))
                theta[n_iter, n_iter-k] = zero(T)
            else
                theta[n_iter, n_iter-k] = (gamma[n_iter-k+1] - sum_term) / v[k+1]
            end
        end
        sum_v = zero(T)
        for j in 0:n_iter-1
            sum_v += theta[n_iter, n_iter-j]^2 * v[j+1]
        end
        v[n_iter+1] = max(gamma[1] - sum_v, zero(T))
    end

    theta_final = theta[q, 1:q]
    # Truncate to ensure invertibility
    _truncate_to_invertible(theta_final)
end

"""Truncate MA coefficients to ensure invertibility of `1 + Σ θ_j L^j`."""
_truncate_to_invertible(theta::Vector{T}; kw...) where {T<:AbstractFloat} = -_truncate_to_stable(-theta; kw...)

# =============================================================================
# CSS Estimation
# =============================================================================

"""
    _css_objective(params, y, p, q; include_intercept=true) -> T

Conditional Sum of Squares objective function.
"""
function _css_objective(params::AbstractVector{P}, y::AbstractVector{T}, p::Int, q::Int;
                        include_intercept::Bool=true) where {P<:Real, T<:AbstractFloat}
    R = promote_type(T, P)
    c, phi, theta, _ = _unpack_arma_params(params, p, q; include_intercept=include_intercept)

    # Check stationarity/invertibility
    !_is_stationary(phi) && return R(Inf)
    !_is_invertible(theta) && return R(Inf)

    # Compute conditional residuals (conditioned on y_1..y_p)
    residuals = _compute_arma_residuals(y, c, phi, theta)

    # Skip initial residuals for conditioning
    m = max(p, q)
    m >= length(residuals) && return R(Inf)
    valid_residuals = @view residuals[(m + 1):end]

    ss = sum(abs2, valid_residuals)
    (isnan(ss) || isinf(ss)) ? R(Inf) : R(ss)
end

"""
    _estimate_css(y, p, q; ...) -> (c, phi, theta, sigma2, loglik, residuals, fitted, converged, iterations)

Estimate ARMA parameters via Conditional Sum of Squares.
Centers `y` when `include_intercept=true` so optimization is strictly location-equivariant
under arbitrary level shifts `y ↦ y + Δ`.
Returns the same 9-tuple as `_estimate_mle` for pipeline consistency.
"""
function _estimate_css(y::Vector{T}, p::Int, q::Int; include_intercept::Bool=true, max_iter::Int=500, tol::T=default_abstol(T)) where {T<:AbstractFloat}
    n = length(y)

    # Edge case: white noise
    if p == 0 && q == 0
        c, sigma2, loglik, residuals, fitted = _white_noise_fit(y; include_intercept=include_intercept)
        return c, T[], T[], sigma2, loglik, residuals, fitted, true, 0
    end

    # Center and unit-scale working series for exact location & scale equivariance
    y_shift = include_intercept ? mean(y) : zero(T)
    y_work = include_intercept ? (y .- y_shift) : y
    rms = sqrt(sum(abs2, y_work) / n)
    y_scale = rms > eps(T) ? rms : one(T)
    y_unit = y_work ./ y_scale

    # Initial guess on centered, unit-scaled series (c_unit_init = 0 when include_intercept=true)
    phi_init = _yule_walker(y_unit, p)
    theta_init = _innovations_algorithm(y_unit, q)
    c_unit_init = zero(T)
    params_init = _pack_arma_params(c_unit_init, phi_init, theta_init; include_intercept=include_intercept)

    # Optimize with exact-gradient LBFGS (and Nelder-Mead fallback + LBFGS polish)
    obj = params -> _css_objective(params, y_unit, p, q; include_intercept=include_intercept)
    g_tight = T === Float64 ? min(tol, T(1e-10)) : max(min(tol, T(1e-10)), sqrt(eps(T)))
    result = try
        _minimize_unconstrained(obj, params_init; method=:lbfgs,
                                iterations=max_iter, g_tol=g_tight)
    catch _err
        _is_optimizer_fallback_error(_err) || rethrow(_err)
        _OptResult{T}(copy(params_init), T(Inf), false, 0)
    end
    if !result.converged || !isfinite(result.minimum)
        res_nm = _minimize_unconstrained(obj, params_init; method=:nelder_mead,
                                         iterations=max_iter, f_abstol=g_tight)
        if isfinite(res_nm.minimum) && res_nm.minimum < result.minimum
            result = res_nm
            res_pol = try
                _minimize_unconstrained(obj, result.minimizer; method=:lbfgs,
                                        iterations=max_iter, g_tol=g_tight)
            catch _err
                _is_optimizer_fallback_error(_err) || rethrow(_err)
                result
            end
            if isfinite(res_pol.minimum) && res_pol.minimum <= result.minimum
                result = res_pol
            end
        end
    end

    params_opt = result.minimizer
    converged = result.converged
    iterations = result.iterations

    c_unit, phi, theta, _ = _unpack_arma_params(params_opt, p, q; include_intercept=include_intercept)
    c_work = include_intercept ? (c_unit * y_scale) : zero(T)
    c = include_intercept ? (c_work + y_shift * (one(T) - sum(phi))) : zero(T)

    # Evaluate residuals in centered coordinates to prevent catastrophic cancellation on large shifts
    residuals = _compute_arma_residuals(y_work, c_work, phi, theta)
    fitted = y .- residuals
    m = max(p, q)
    n_eff = n - m
    ss = sum(abs2, @view(residuals[(m + 1):end]))
    sigma2 = ss / n_eff

    # Approximate log-likelihood (conditional)
    sigma2_safe = max(sigma2, floatmin(T))
    loglik = -T(n_eff / 2) * log(T(2π)) - T(n_eff / 2) * log(sigma2_safe) -
             ss / (2 * sigma2_safe)

    c, phi, theta, sigma2, loglik, residuals, fitted, converged, iterations
end

# =============================================================================
# MLE Estimation
# =============================================================================

"""
    _estimate_mle(y, p, q; include_intercept=true, init_params=nothing, max_iter=500, tol=1e-8)

Estimate ARMA parameters via Maximum Likelihood using Kalman filter.
"""
function _estimate_mle(y::Vector{T}, p::Int, q::Int; include_intercept::Bool=true,
                       init_params::Union{Nothing,Vector{T}}=nothing,
                       init_sigma2::Union{Nothing,T}=nothing,
                       max_iter::Int=500, tol::T=default_abstol(T)) where {T<:AbstractFloat}
    n = length(y)

    # Get initial parameters
    if init_params === nothing
        c_init = include_intercept ? mean(y) : zero(T)
        phi_init = _yule_walker(y, p)
        theta_init = _innovations_algorithm(y, q)
        sigma2_init = include_intercept ? var(y; corrected=false) : sum(abs2, y) / n
    else
        c_init, phi_init, theta_init, _ = _unpack_arma_params(init_params, p, q;
                                                               include_intercept=include_intercept)
        sigma2_init = init_sigma2 === nothing ? (include_intercept ? var(y; corrected=false) : sum(abs2, y) / n) : init_sigma2
    end

    params_init = _pack_arma_params(c_init, phi_init, theta_init;
                                     include_intercept=include_intercept,
                                     log_sigma2=log(max(sigma2_init, T(1e-10))))

    # Edge case: white noise
    if p == 0 && q == 0
        c, sigma2, loglik, residuals, fitted = _white_noise_fit(y; include_intercept=include_intercept)
        return c, T[], T[], sigma2, loglik, residuals, fitted, true, 0
    end

    # Optimize with exact-gradient LBFGS (and safeguarded Nelder-Mead + LBFGS polish fallback)
    obj = params -> _arma_negloglik(params, y, p, q; include_intercept=include_intercept)
    result = try
        _minimize_unconstrained(obj, params_init; method=:lbfgs,
                                iterations=max_iter, g_tol=tol)
    catch _err
        _is_optimizer_fallback_error(_err) || rethrow(_err)
        _OptResult{T}(copy(params_init), T(Inf), false, 0)
    end
    if !result.converged || !isfinite(result.minimum)
        f_init = obj(params_init)
        start_nm = (isfinite(result.minimum) && result.minimum <= f_init) ? result.minimizer : params_init
        res_nm = try
            _minimize_unconstrained(obj, start_nm; method=:nelder_mead,
                                    iterations=max_iter, f_abstol=tol)
        catch _err
            _is_optimizer_fallback_error(_err) || rethrow(_err)
            result
        end
        if isfinite(res_nm.minimum) &&
           (!isfinite(result.minimum) || res_nm.minimum < result.minimum ||
            (res_nm.converged && res_nm.minimum <= result.minimum))
            result = res_nm
            res_pol = try
                _minimize_unconstrained(obj, result.minimizer; method=:lbfgs,
                                        iterations=max_iter, g_tol=tol)
            catch _err
                _is_optimizer_fallback_error(_err) || rethrow(_err)
                result
            end
            if isfinite(res_pol.minimum) &&
               (res_pol.minimum < result.minimum || (res_pol.converged && res_pol.minimum <= result.minimum))
                result = res_pol
            end
        end
    end

    params_opt = result.minimizer
    converged = result.converged
    iterations = result.iterations

    c, phi, theta, sigma2 = _unpack_arma_params(params_opt, p, q;
                                                 include_intercept=include_intercept,
                                                 has_log_sigma2=true)

    # Compute final log-likelihood and residuals (Kalman parameterization uses c = mean μ)
    loglik, residuals, fitted = _kalman_filter_arma(y, c, phi, theta, sigma2)

    # The state-space MLE estimates c as the process MEAN μ, but the model stores and the
    # forecast recursion use c as the AR INTERCEPT (ŷ = c + Σφᵢ·y_{t-i}). Convert so forecasts
    # are unbiased on non-demeaned series: intercept = μ·(1 - Σφᵢ) (audit R-01 / #121).
    # For p=0 (pure MA / white noise) Σφ = 0 ⇒ c = μ, unchanged.
    c = c * (one(T) - sum(phi))

    c, phi, theta, sigma2, loglik, residuals, fitted, converged, iterations
end

# =============================================================================
# Unified Internal Estimation Dispatcher
# =============================================================================

"""
    _estimate_arma_internal(y, p, q; method=:css_mle, include_intercept=true, max_iter=500)

Unified estimation dispatcher for ARMA(p,q). Routes to CSS, MLE, or CSS→MLE.
Returns 9-tuple: (c, phi, theta, sigma2, loglik, residuals, fitted, converged, iterations).
"""
function _estimate_arma_internal(y::Vector{T}, p::Int, q::Int;
                                  method::Symbol=:css_mle,
                                  include_intercept::Bool=true,
                                  max_iter::Int=500) where {T<:AbstractFloat}
    if method == :css
        return _estimate_css(y, p, q; include_intercept=include_intercept, max_iter=max_iter)
    elseif method == :mle
        return _estimate_mle(y, p, q; include_intercept=include_intercept, max_iter=max_iter)
    elseif method == :css_mle
        css_c, css_phi, css_theta, css_sigma2, _, _, _, _, _ =
            _estimate_css(y, p, q; include_intercept=include_intercept, max_iter=max_iter)
        # Convert CSS AR intercept c = μ(1 - Σφᵢ) into MLE process-mean parameter μ
        denom = one(T) - sum(css_phi)
        mu_init = include_intercept ? (abs(denom) > T(1e-8) ? css_c / denom : mean(y)) : zero(T)
        init_params = _pack_arma_params(mu_init, css_phi, css_theta; include_intercept=include_intercept)
        return _estimate_mle(y, p, q; include_intercept=include_intercept,
                            init_params=init_params, init_sigma2=css_sigma2, max_iter=max_iter)
    else
        throw(ArgumentError("Unknown method: $method. Use :css, :mle, or :css_mle."))
    end
end

# =============================================================================
# AR Estimation
# =============================================================================

"""
    estimate_ar(y, p; method=:ols, include_intercept=true, max_iter=500, dates=nothing) -> ARModel

Estimate AR(p) model: yₜ = c + φ₁yₜ₋₁ + ... + φₚyₜ₋ₚ + εₜ

# Arguments
- `y`: Time series vector
- `p`: AR order (must be ≥ 1)

# Keyword Arguments
- `method::Symbol=:ols`: Estimation method (`:ols` or `:mle`)
- `include_intercept::Bool=true`: Whether to include constant term
- `max_iter::Int=500`: Maximum optimization iterations (used when `method=:mle`)
- `dates::Union{Nothing,Vector{String}}=nothing`: Optional date labels matching `length(y)`

# Returns
`ARModel` with estimated coefficients and diagnostics.

# Examples
```julia
y = randn(200)
model = estimate_ar(y, 2)
println(model.phi)  # AR coefficients
```
"""
function estimate_ar(y::AbstractVector{T}, p::Int; method::Symbol=:ols, include_intercept::Bool=true, max_iter::Int=500,
                     dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat}
    _validate_data(y, "y")
    _validate_arima_inputs(y, p, 0, 0; include_intercept=include_intercept)
    dates !== nothing && length(dates) != length(y) && throw(ArgumentError(
        "dates length ($(length(dates))) must equal series length ($(length(y)))"))
    dts = dates === nothing ? nothing : copy(dates)
    y_vec = Vector{T}(y)

    if method == :ols
        m = _estimate_ar_ols(y_vec, p; include_intercept=include_intercept, dates=dts)
        _check_arima_boundary_roots("estimate_ar", m.phi, T[])
        return m
    elseif method == :mle
        c, phi, _, sigma2, loglik, residuals, fitted, converged, iterations =
            _estimate_arma_internal(y_vec, p, 0; method=:mle, include_intercept=include_intercept, max_iter=max_iter)
        k = _count_params(p, 0; include_intercept=include_intercept)
        aic, bic = _compute_aic_bic(loglik, k, length(residuals))
        converged || _warn_nonconvergence("estimate_ar", iterations, max_iter; metric=loglik)
        _check_arima_boundary_roots("estimate_ar", phi, T[])
        return ARModel(y_vec, p, c, phi, sigma2, residuals, fitted, loglik, aic, bic, :mle, converged, iterations, dts)
    else
        throw(ArgumentError("Unknown method: $method. Use :ols or :mle."))
    end
end

estimate_ar(y::AbstractVector, p::Int; kwargs...) = estimate_ar(Float64.(y), p; kwargs...)

"""Estimate AR model via OLS."""
function _estimate_ar_ols(y::Vector{T}, p::Int; include_intercept::Bool=true,
                          dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat}
    n = length(y)
    n_eff = n - p

    # Construct design matrix
    X = zeros(T, n_eff, include_intercept ? p + 1 : p)
    if include_intercept
        X[:, 1] .= one(T)
        for lag in 1:p
            X[:, lag+1] = y[p+1-lag:n-lag]
        end
    else
        for lag in 1:p
            X[:, lag] = y[p+1-lag:n-lag]
        end
    end

    # Response
    y_eff = y[p+1:n]

    # OLS estimation
    if size(X, 2) == 0
        beta = T[]
        c = zero(T)
        phi = T[]
        fitted = zeros(T, n_eff)
        residuals = copy(y_eff)
    else
        XtX = X' * X
        XtX_inv = robust_inv(XtX)
        beta = XtX_inv * (X' * y_eff)
        c = include_intercept ? beta[1] : zero(T)
        phi = include_intercept ? beta[2:end] : beta
        fitted = X * beta
        residuals = y_eff - fitted
    end

    # Residuals and variance
    ss = sum(abs2, residuals)
    sigma2 = ss / (n_eff - length(beta))

    # Log-likelihood (using MLE estimate of sigma2 floored at floatmin for noiseless stability)
    sigma2_ml = ss / n_eff
    sigma2_safe = max(sigma2_ml, floatmin(T))
    loglik = -T(n_eff / 2) * log(T(2π)) - T(n_eff / 2) * log(sigma2_safe) - ss / (2 * sigma2_safe)

    # Information criteria
    k = _count_params(p, 0; include_intercept=include_intercept)
    aic, bic = _compute_aic_bic(loglik, k, n_eff)

    ARModel(y, p, c, phi, sigma2, residuals, fitted, loglik, aic, bic, :ols, true, 0, dates)
end

# =============================================================================
# MA Estimation
# =============================================================================

"""
    estimate_ma(y, q; method=:css_mle, include_intercept=true, max_iter=500, dates=nothing) -> MAModel

Estimate MA(q) model: yₜ = c + εₜ + θ₁εₜ₋₁ + ... + θqεₜ₋q

# Arguments
- `y`: Time series vector
- `q`: MA order (must be ≥ 1)

# Keyword Arguments
- `method::Symbol=:css_mle`: Estimation method (`:css`, `:mle`, or `:css_mle`)
- `include_intercept::Bool=true`: Whether to include constant term
- `max_iter::Int=500`: Maximum optimization iterations
- `dates::Union{Nothing,Vector{String}}=nothing`: Optional date labels matching `length(y)`

# Returns
`MAModel` with estimated coefficients and diagnostics.

# Examples
```julia
y = randn(200)
model = estimate_ma(y, 1)
println(model.theta)  # MA coefficient
```
"""
function estimate_ma(y::AbstractVector{T}, q::Int; method::Symbol=:css_mle, include_intercept::Bool=true, max_iter::Int=500,
                     dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat}
    _validate_data(y, "y")
    _validate_arima_inputs(y, 0, 0, q; include_intercept=include_intercept)
    dates !== nothing && length(dates) != length(y) && throw(ArgumentError(
        "dates length ($(length(dates))) must equal series length ($(length(y)))"))
    dts = dates === nothing ? nothing : copy(dates)
    y_vec = Vector{T}(y)
    c, _, theta, sigma2, loglik, residuals, fitted, converged, iterations =
        _estimate_arma_internal(y_vec, 0, q; method=method, include_intercept=include_intercept, max_iter=max_iter)
    k = _count_params(0, q; include_intercept=include_intercept)
    # For :css the loglik is conditional on the first max(p,q)=q obs, so BIC's N must match.
    N_ic = method == :css ? length(residuals) - q : length(residuals)
    aic, bic = _compute_aic_bic(loglik, k, N_ic)
    converged || _warn_nonconvergence("estimate_ma", iterations, max_iter; metric=loglik)
    _check_arima_boundary_roots("estimate_ma", T[], theta)
    MAModel(y_vec, q, c, theta, sigma2, residuals, fitted, loglik, aic, bic, method, converged, iterations, dts)
end

estimate_ma(y::AbstractVector, q::Int; kwargs...) = estimate_ma(Float64.(y), q; kwargs...)

# =============================================================================
# ARMA Estimation
# =============================================================================

"""
    estimate_arma(y, p, q; method=:css_mle, include_intercept=true, max_iter=500, dates=nothing) -> ARMAModel

Estimate ARMA(p,q) model:
yₜ = c + φ₁yₜ₋₁ + ... + φₚyₜ₋ₚ + εₜ + θ₁εₜ₋₁ + ... + θqεₜ₋q

# Arguments
- `y`: Time series vector
- `p`: AR order
- `q`: MA order

# Keyword Arguments
- `method::Symbol=:css_mle`: Estimation method (`:css`, `:mle`, or `:css_mle`)
- `include_intercept::Bool=true`: Whether to include constant term
- `max_iter::Int=500`: Maximum optimization iterations
- `dates::Union{Nothing,Vector{String}}=nothing`: Optional date labels matching `length(y)`

# Returns
`ARMAModel` with estimated coefficients and diagnostics.

# Examples
```julia
y = randn(200)
model = estimate_arma(y, 1, 1)
println("AR: ", model.phi, " MA: ", model.theta)
```
"""
function estimate_arma(y::AbstractVector{T}, p::Int, q::Int; method::Symbol=:css_mle, include_intercept::Bool=true, max_iter::Int=500,
                       dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat}
    _validate_data(y, "y")
    _validate_arima_inputs(y, p, 0, q; include_intercept=include_intercept)
    dates !== nothing && length(dates) != length(y) && throw(ArgumentError(
        "dates length ($(length(dates))) must equal series length ($(length(y)))"))
    dts = dates === nothing ? nothing : copy(dates)
    y_vec = Vector{T}(y)
    c, phi, theta, sigma2, loglik, residuals, fitted, converged, iterations =
        _estimate_arma_internal(y_vec, p, q; method=method, include_intercept=include_intercept, max_iter=max_iter)
    k = _count_params(p, q; include_intercept=include_intercept)
    N_ic = method == :css ? length(residuals) - max(p, q) : length(residuals)
    aic, bic = _compute_aic_bic(loglik, k, N_ic)
    converged || _warn_nonconvergence("estimate_arma", iterations, max_iter; metric=loglik)
    _check_arima_boundary_roots("estimate_arma", phi, theta)
    ARMAModel(y_vec, p, q, c, phi, theta, sigma2, residuals, fitted, loglik, aic, bic, method, converged, iterations, dts)
end

estimate_arma(y::AbstractVector, p::Int, q::Int; kwargs...) = estimate_arma(Float64.(y), p, q; kwargs...)

# =============================================================================
# ARIMA Estimation
# =============================================================================

"""
    estimate_arima(y, p, d, q; method=:css_mle, include_intercept=true, max_iter=500, dates=nothing) -> ARIMAModel

Estimate ARIMA(p,d,q) model by differencing d times and fitting ARMA(p,q).

# Arguments
- `y`: Time series vector
- `p`: AR order
- `d`: Integration order (number of differences)
- `q`: MA order

# Keyword Arguments
- `method::Symbol=:css_mle`: Estimation method (`:css`, `:mle`, or `:css_mle`)
- `include_intercept::Bool=true`: Whether to include constant term (on differenced series)
- `max_iter::Int=500`: Maximum optimization iterations
- `dates::Union{Nothing,Vector{String}}=nothing`: Optional date labels matching `length(y)`

# Returns
`ARIMAModel` with estimated coefficients and diagnostics.

# Examples
```julia
y = cumsum(randn(200))  # Random walk
model = estimate_arima(y, 1, 1, 0)  # ARIMA(1,1,0)
println(model.phi)
```
"""
function estimate_arima(y::AbstractVector{T}, p::Int, d::Int, q::Int;
                        method::Symbol=:css_mle, include_intercept::Bool=true,
                        max_iter::Int=500,
                        dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat}
    _validate_data(y, "y")
    _validate_arima_inputs(y, p, d, q; include_intercept=include_intercept)
    dates !== nothing && length(dates) != length(y) && throw(ArgumentError(
        "dates length ($(length(dates))) must equal series length ($(length(y)))"))
    dts = dates === nothing ? nothing : copy(dates)
    y_vec = Vector{T}(y)
    y_diff = _difference(y_vec, d)

    c, phi, theta, sigma2, loglik, residuals, fitted, converged, iterations =
        _estimate_arma_internal(y_diff, p, q; method=method, include_intercept=include_intercept, max_iter=max_iter)
    k = _count_params(p, q; include_intercept=include_intercept)
    N_ic = method == :css ? length(residuals) - max(p, q) : length(residuals)
    aic, bic = _compute_aic_bic(loglik, k, N_ic)
    converged || _warn_nonconvergence("estimate_arima", iterations, max_iter; metric=loglik)
    _check_arima_boundary_roots("estimate_arima", phi, theta)

    ARIMAModel(y_vec, y_diff, p, d, q, c, phi, theta, sigma2, residuals, fitted,
               loglik, aic, bic, method, converged, iterations, dts)
end

estimate_arima(y::AbstractVector, p::Int, d::Int, q::Int; kwargs...) =
    estimate_arima(Float64.(y), p, d, q; kwargs...)

# =============================================================================
# StatsAPI fit Interface
# =============================================================================

# =============================================================================
# Standard Errors via Hessian / OLS
# =============================================================================

"""
    _arima_ols_vcov(m::ARModel{T}) -> Matrix{T}

Full OLS covariance matrix for AR(p) estimated via OLS, aligned with `coef(m)`.
"""
function _arima_ols_vcov(m::ARModel{T}) where {T}
    y = m.y
    p_order = m.p
    n = length(y)
    n_eff = n - p_order
    has_intercept = _has_intercept(m)
    k = (has_intercept ? 1 : 0) + p_order
    k == 0 && return zeros(T, 0, 0)

    X = zeros(T, n_eff, k)
    if has_intercept
        X[:, 1] .= one(T)
        for lag in 1:p_order
            X[:, lag+1] = y[p_order+1-lag:n-lag]
        end
    else
        for lag in 1:p_order
            X[:, lag] = y[p_order+1-lag:n-lag]
        end
    end

    XtX_inv = robust_inv(X' * X)
    V = XtX_inv .* m.sigma2
    return T(0.5) .* (V .+ V')
end

"""
    _arima_ols_stderror(m::ARModel{T}) -> Vector{T}

OLS standard errors for AR(p) estimated via OLS, matching `coef(m)`.
"""
function _arima_ols_stderror(m::ARModel{T}) where {T}
    V = _arima_ols_vcov(m)
    return T[(isfinite(V[i, i]) && V[i, i] >= zero(T)) ? sqrt(V[i, i]) : T(NaN) for i in 1:size(V, 1)]
end

"""
    _arima_mle_vcov(m::AbstractARIMAModel) -> Matrix

Full MLE covariance matrix via numerical Hessian of the negative log-likelihood at the
process-mean optimum `(μ, φ, θ, log σ²)`, transformed to `(c, φ, θ)` by the exact
delta-method Jacobian `∂(c, φ, θ)/∂(μ, φ, θ)` where `c = μ(1 - Σφᵢ)`.
"""
function _arima_mle_vcov(m::AbstractARIMAModel)
    T_f = eltype(m.y)
    p_order = ar_order(m)
    q_order = ma_order(m)
    has_int = _has_intercept(m)
    n_coef = (has_int ? 1 : 0) + p_order + q_order
    n_coef == 0 && return zeros(T_f, 0, 0)

    # Get the working series (differenced for ARIMA)
    y_work = m isa ARIMAModel ? m.y_diff : m.y

    # Pack parameters at the MLE optimum in process-mean parameterization (μ, φ, θ, log σ²)
    phi = p_order > 0 ? (hasproperty(m, :phi) ? m.phi : T_f[]) : T_f[]
    theta = q_order > 0 ? (hasproperty(m, :theta) ? m.theta : T_f[]) : T_f[]
    denom = one(T_f) - sum(phi)
    mu = if has_int
        abs(denom) > T_f(1e-10) ? m.c / denom : mean(y_work)
    else
        zero(T_f)
    end
    params_opt = _pack_arma_params(mu, phi, theta;
                                    include_intercept=has_int,
                                    log_sigma2=log(max(m.sigma2, T_f(1e-10))))

    # Negative log-likelihood in optimization space
    obj = p -> _arma_negloglik(p, y_work, p_order, q_order; include_intercept=has_int)

    # Compute Hessian and invert for covariance in (μ, φ, θ) coordinates
    H = _numerical_hessian(obj, params_opt)
    C_opt = try
        H_sym = T_f(0.5) .* (H .+ H')
        if isposdef(Symmetric(H_sym))
            Matrix{T_f}(inv(Symmetric(H_sym))[1:n_coef, 1:n_coef])
        else
            H_coef = T_f(0.5) .* (H[1:n_coef, 1:n_coef] .+ H[1:n_coef, 1:n_coef]')
            Matrix{T_f}(robust_inv(H_coef))
        end
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        try
            Matrix{T_f}(robust_inv(H[1:n_coef, 1:n_coef]))
        catch _err
            _is_numerical_fallback_error(_err) || rethrow(_err)
            return fill(T_f(NaN), n_coef, n_coef)
        end
    end

    # Delta-method transform from (μ, φ, θ) to stored (c, φ, θ), where c = μ(1 - Σφᵢ)
    if has_int && p_order > 0
        J = Matrix{T_f}(I, n_coef, n_coef)
        J[1, 1] = denom
        @inbounds for i in 1:p_order
            J[1, 1 + i] = -mu
        end
        V = J * C_opt * J'
        return T_f(0.5) .* (V .+ V')
    end
    return T_f(0.5) .* (C_opt .+ C_opt')
end

"""
    _arima_mle_stderror(m::AbstractARIMAModel) -> Vector

MLE standard errors via numerical Hessian of the negative log-likelihood and delta method
from process mean `μ` back to AR intercept `c = μ(1 - Σφᵢ)`.
"""
function _arima_mle_stderror(m::AbstractARIMAModel)
    T_f = eltype(m.y)
    V = _arima_mle_vcov(m)
    return T_f[(isfinite(V[i, i]) && V[i, i] > zero(T_f)) ? sqrt(V[i, i]) : T_f(NaN) for i in 1:size(V, 1)]
end

"""
    _arima_css_vcov(m::AbstractARIMAModel) -> Matrix

Full CSS covariance matrix from the Hessian of the conditional Gaussian negative
log-likelihood `S(ψ) / (2σ̂²)` evaluated in centered coordinates at the CSS optimum
and mapped back to stored `(c, φ, θ)` via the exact linear Jacobian.
"""
function _arima_css_vcov(m::AbstractARIMAModel)
    T_f = eltype(m.y)
    p_order = ar_order(m)
    q_order = ma_order(m)
    has_int = _has_intercept(m)
    n_coef = (has_int ? 1 : 0) + p_order + q_order
    n_coef == 0 && return zeros(T_f, 0, 0)

    y_raw = m isa ARIMAModel ? m.y_diff : m.y
    phi = p_order > 0 ? (hasproperty(m, :phi) ? m.phi : T_f[]) : T_f[]
    theta = q_order > 0 ? (hasproperty(m, :theta) ? m.theta : T_f[]) : T_f[]

    y_shift = has_int ? mean(y_raw) : zero(T_f)
    y_work = has_int ? (y_raw .- y_shift) : y_raw
    c_work = has_int ? (m.c - y_shift * (one(T_f) - sum(phi))) : zero(T_f)
    params_opt = _pack_arma_params(c_work, phi, theta; include_intercept=has_int)

    s2 = max(m.sigma2, floatmin(T_f))
    obj = par -> _css_objective(par, y_work, p_order, q_order; include_intercept=has_int) / (2 * s2)
    H = _numerical_hessian(obj, params_opt)
    C_work = try
        H_sym = T_f(0.5) .* (H .+ H')
        if isposdef(Symmetric(H_sym))
            Matrix{T_f}(inv(Symmetric(H_sym)))
        else
            Matrix{T_f}(robust_inv(H_sym))
        end
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        try
            Matrix{T_f}(robust_inv(H))
        catch _err
            _is_numerical_fallback_error(_err) || rethrow(_err)
            return fill(T_f(NaN), n_coef, n_coef)
        end
    end

    if has_int && p_order > 0 && !iszero(y_shift)
        J = Matrix{T_f}(I, n_coef, n_coef)
        @inbounds for i in 1:p_order
            J[1, 1 + i] = -y_shift
        end
        V = J * C_work * J'
        return T_f(0.5) .* (V .+ V')
    end
    return T_f(0.5) .* (C_work .+ C_work')
end

function _arima_css_stderror(m::AbstractARIMAModel)
    T_f = eltype(m.y)
    V = _arima_css_vcov(m)
    return T_f[(isfinite(V[i, i]) && V[i, i] > zero(T_f)) ? sqrt(V[i, i]) : T_f(NaN) for i in 1:size(V, 1)]
end

"""Full covariance matrix for AR, MA, ARMA, and ARIMA model coefficients."""
StatsAPI.vcov(m::ARModel) = m.method == :ols ? _arima_ols_vcov(m) : _arima_mle_vcov(m)
StatsAPI.vcov(m::MAModel) = m.method == :css ? _arima_css_vcov(m) : _arima_mle_vcov(m)
StatsAPI.vcov(m::ARMAModel) = m.method == :css ? _arima_css_vcov(m) : _arima_mle_vcov(m)
StatsAPI.vcov(m::ARIMAModel) = m.method == :css ? _arima_css_vcov(m) : _arima_mle_vcov(m)

"""Standard errors for AR model coefficients."""
function StatsAPI.stderror(m::ARModel)
    m.method == :ols ? _arima_ols_stderror(m) : _arima_mle_stderror(m)
end

"""Standard errors for MA model coefficients."""
StatsAPI.stderror(m::MAModel) = m.method == :css ? _arima_css_stderror(m) : _arima_mle_stderror(m)

"""Standard errors for ARMA model coefficients."""
StatsAPI.stderror(m::ARMAModel) = m.method == :css ? _arima_css_stderror(m) : _arima_mle_stderror(m)

"""Standard errors for ARIMA model coefficients."""
StatsAPI.stderror(m::ARIMAModel) = m.method == :css ? _arima_css_stderror(m) : _arima_mle_stderror(m)

# =============================================================================
# StatsAPI fit Interface
# =============================================================================

StatsAPI.fit(::Type{ARModel}, y::AbstractVector, p::Int; kwargs...) = estimate_ar(y, p; kwargs...)
StatsAPI.fit(::Type{MAModel}, y::AbstractVector, q::Int; kwargs...) = estimate_ma(y, q; kwargs...)
StatsAPI.fit(::Type{ARMAModel}, y::AbstractVector, p::Int, q::Int; kwargs...) = estimate_arma(y, p, q; kwargs...)
StatsAPI.fit(::Type{ARIMAModel}, y::AbstractVector, p::Int, d::Int, q::Int; kwargs...) = estimate_arima(y, p, d, q; kwargs...)
