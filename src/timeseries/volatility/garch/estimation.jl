# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
GARCH(p,q), EGARCH(p,q), and GJR-GARCH(p,q) estimation via MLE.
"""

# =============================================================================
# GARCH Filter
# =============================================================================

"""
    _garch_filter(omega, alpha, beta, eps_sq)

Compute GARCH conditional variances:
h_t = ω + Σα_i ε²_{t-i} + Σβ_j h_{t-j}
"""
function _garch_filter(omega::T, alpha::Vector{T}, beta::Vector{T}, eps_sq::Vector{T}) where {T}
    n = length(eps_sq)
    q = length(alpha)
    p = length(beta)
    h = Vector{T}(undef, n)
    backcast = mean(eps_sq)

    @inbounds for t in 1:n
        h[t] = omega
        for i in 1:q
            eps2_lag = t - i >= 1 ? eps_sq[t-i] : backcast
            h[t] += alpha[i] * eps2_lag
        end
        for j in 1:p
            h_lag = t - j >= 1 ? h[t-j] : backcast
            h[t] += beta[j] * h_lag
        end
        h[t] = max(h[t], eps(T))
    end
    h
end

# =============================================================================
# EGARCH Filter
# =============================================================================

"""
    _egarch_filter(omega, alpha, gamma, beta, resid, backcast_logh)

Compute EGARCH conditional variances via log(h_t) recursion:
log(h_t) = ω + Σα_i(|z_{t-i}| - E|z|) + Σγ_i z_{t-i} + Σβ_j log(h_{t-j})
where z_t = ε_t / σ_t and E|z| = √(2/π) for Gaussian.
"""
function _egarch_filter(omega::T, alpha::Vector{T}, gamma::Vector{T},
                         beta::Vector{T}, resid::Vector{T}, backcast_logh::T;
                         E_abs_z::Real=sqrt(T(2) / T(π))) where {T}
    E = promote_type(T, typeof(E_abs_z))
    n = length(resid)
    q = length(alpha)
    p = length(beta)
    h = Vector{E}(undef, n)
    log_h = Vector{E}(undef, n)
    z = Vector{E}(undef, n)
    Ez = E(E_abs_z)

    @inbounds for t in 1:n
        log_h[t] = E(omega)
        for i in 1:q
            if t - i >= 1
                zt = z[t-i]
                log_h[t] += E(alpha[i]) * (abs(zt) - Ez) + E(gamma[i]) * zt
            end
        end
        for j in 1:p
            lh_lag = t - j >= 1 ? log_h[t-j] : E(backcast_logh)
            log_h[t] += E(beta[j]) * lh_lag
        end
        # Clamp to prevent overflow/underflow
        log_h[t] = clamp(log_h[t], E(-50), E(50))
        h[t] = exp(log_h[t])
        z[t] = E(resid[t]) / sqrt(h[t])
    end
    h, z, log_h
end

# =============================================================================
# GJR-GARCH Filter
# =============================================================================

"""
    _gjr_garch_filter(omega, alpha, gamma, beta, resid)

Compute GJR-GARCH conditional variances:
h_t = ω + Σ(α_i + γ_i I(ε_{t-i}<0)) ε²_{t-i} + Σβ_j h_{t-j}
"""
function _gjr_garch_filter(omega::T, alpha::Vector{T}, gamma::Vector{T},
                            beta::Vector{T}, resid::Vector{T}) where {T}
    n = length(resid)
    q = length(alpha)
    p = length(beta)
    h = Vector{T}(undef, n)
    resid_sq = resid .^ 2
    backcast = mean(resid_sq)
    floor_val = eps(T)

    @inbounds for t in 1:n
        h[t] = omega
        for i in 1:q
            if t - i >= 1
                e2 = resid_sq[t-i]
                indicator = resid[t-i] < zero(T) ? one(T) : zero(T)
            else
                e2 = backcast
                indicator = T(0.5)  # Expected value for backcast
            end
            h[t] += (alpha[i] + gamma[i] * indicator) * e2
        end
        for j in 1:p
            h_lag = t - j >= 1 ? h[t-j] : backcast
            h[t] += beta[j] * h_lag
        end
        h[t] = max(h[t], floor_val)
    end
    h
end

# =============================================================================
# Negative Log-Likelihoods
# =============================================================================

function _garch_negloglik(params::AbstractVector{S}, y::AbstractVector, p::Int, q::Int;
                          dist::Symbol=:normal) where {S<:Real}
    n = length(y)
    # Unpack: mu, log(omega), log(alpha_1..q), log(beta_1..p)
    mu = params[1]
    omega = exp(params[2])
    alpha = exp.(params[3:2+q])
    beta = exp.(params[3+q:2+q+p])

    # Stationarity check
    sum(alpha) + sum(beta) >= one(S) && return S(1e10)

    resid = y .- mu
    resid_sq = resid .^ 2
    h = _garch_filter(omega, alpha, beta, resid_sq)
    shape = _vol_shape_transform(params[end], dist)
    _vol_negloglik_dist(h, resid_sq, n, dist, shape)
end

function _egarch_negloglik(params::AbstractVector{S}, y::AbstractVector, p::Int, q::Int;
                           dist::Symbol=:normal) where {S<:Real}
    n = length(y)
    # Unpack: mu, omega, alpha_1..q, gamma_1..q, beta_1..p (all unconstrained)
    mu = params[1]
    omega = params[2]
    alpha = params[3:2+q]
    gamma = params[3+q:2+2q]
    beta = params[3+2q:2+2q+p]

    # Exact stationarity of log-variance AR(p): companion spectral radius < 1 (Nelson 1991)
    !_roots_inside_unit_circle(beta) && return S(1e10)

    shape = _vol_shape_transform(params[end], dist)
    E_abs_z = _vol_expected_abs_z(dist, shape)
    resid = y .- mu
    backcast_logh = log(max(var(resid; corrected=false), eps(float(real(S)))))
    h, _, _ = _egarch_filter(omega, alpha, gamma, beta, resid, backcast_logh; E_abs_z=E_abs_z)
    resid_sq = resid .^ 2
    _vol_negloglik_dist(h, resid_sq, n, dist, shape)
end

function _gjr_negloglik(params::AbstractVector{S}, y::AbstractVector, p::Int, q::Int;
                        dist::Symbol=:normal) where {S<:Real}
    n = length(y)
    # Unpack: mu, log(omega), log(alpha_1..q), gamma_1..q (unconstrained), log(beta_1..p)
    mu = params[1]
    omega = exp(params[2])
    alpha = exp.(params[3:2+q])
    gamma = params[3+q:2+2q]
    beta = exp.(params[3+2q:2+2q+p])

    # Positivity (α_i + γ_i >= 0) & stationarity (Σα + Σγ/2 + Σβ < 1)
    any(i -> alpha[i] + gamma[i] < zero(S), 1:q) && return S(1e10)
    sum(alpha) + sum(gamma) / 2 + sum(beta) >= one(S) && return S(1e10)

    resid = y .- mu
    h = _gjr_garch_filter(omega, alpha, gamma, beta, resid)
    resid_sq = resid .^ 2
    shape = _vol_shape_transform(params[end], dist)
    _vol_negloglik_dist(h, resid_sq, n, dist, shape)
end

# =============================================================================
# Per-observation log-likelihood contributions (for QMLE sandwich scores)
# =============================================================================
# Mirror the negloglik unpack + filter WITHOUT the scalar stationarity penalty guard
# (evaluated at the stationary MLE, so the guard is inactive) and return the vector of
# per-observation Gaussian log-lik contributions. ForwardDiff.jacobian of these gives the
# n×k score matrix S; the filters are generic `where {T}` so Duals propagate.

function _garch_loglik_contribs(params, y, p::Int, q::Int; dist::Symbol=:normal)
    mu = params[1]
    omega = exp(params[2])
    alpha = exp.(params[3:2+q])
    beta = exp.(params[3+q:2+q+p])
    resid = y .- mu
    rsq = resid .^ 2
    h = _garch_filter(omega, alpha, beta, rsq)
    _vol_loglik_contribs_dist(h, rsq, dist, _vol_shape_transform(params[end], dist))
end

function _egarch_loglik_contribs(params, y, p::Int, q::Int; dist::Symbol=:normal)
    mu = params[1]
    omega = params[2]
    alpha = params[3:2+q]
    gamma = params[3+q:2+2q]
    beta = params[3+2q:2+2q+p]
    shape = _vol_shape_transform(params[end], dist)
    E_abs_z = _vol_expected_abs_z(dist, shape)
    resid = y .- mu
    backcast_logh = log(max(var(resid; corrected=false), eps(float(real(eltype(params))))))
    h, _, _ = _egarch_filter(omega, alpha, gamma, beta, resid, backcast_logh; E_abs_z=E_abs_z)
    rsq = resid .^ 2
    _vol_loglik_contribs_dist(h, rsq, dist, shape)
end

function _gjr_loglik_contribs(params, y, p::Int, q::Int; dist::Symbol=:normal)
    mu = params[1]
    omega = exp(params[2])
    alpha = exp.(params[3:2+q])
    gamma = params[3+q:2+2q]
    beta = exp.(params[3+2q:2+2q+p])
    resid = y .- mu
    h = _gjr_garch_filter(omega, alpha, gamma, beta, resid)
    rsq = resid .^ 2
    _vol_loglik_contribs_dist(h, rsq, dist, _vol_shape_transform(params[end], dist))
end

# =============================================================================
# GARCH Estimation
# =============================================================================

"""
    estimate_garch(y, p=1, q=1; method=:mle, dist=:normal, max_iter=1000) -> GARCHModel

Estimate GARCH(p,q) model via Maximum Likelihood (Bollerslev 1986).

σ²ₜ = ω + α₁ε²ₜ₋₁ + ... + αqε²ₜ₋q + β₁σ²ₜ₋₁ + ... + βpσ²ₜ₋p

# Arguments
- `y`: Time series vector
- `p::Int=1`: GARCH order
- `q::Int=1`: ARCH order

# Keyword Arguments
- `method::Symbol=:mle`: Estimation method (currently only `:mle`)
- `dist::Symbol=:normal`: Innovation distribution (`:normal`, `:student_t`, or `:ged`)
- `max_iter::Int=1000`: Maximum optimizer iterations
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Examples
```julia
model = estimate_garch(y, 1, 1)
println("Persistence: ", persistence(model))
```
"""
function estimate_garch(y::AbstractVector{T}, p::Int=1, q::Int=1; method::Symbol=:mle,
                        dist::Symbol=:normal, max_iter::Int=1000,
                        dates::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    method === :mle || throw(ArgumentError("estimate_garch: method must be :mle; got :$method"))
    _vol_dist_check(dist)
    _validate_data(y, "y")
    _validate_volatility_inputs(y, p, q; dof=2 + q + p + _vol_dist_nparams(dist))
    max_iter >= 1 || throw(ArgumentError("max_iter must be >= 1, got $max_iter"))
    y_vec = Vector{T}(y)
    n = length(y_vec)
    dts = _coerce_model_dates(dates; len=n)

    # Initial parameters (scaled by 1/q and 1/p so Σ(α_init) + Σ(β_init) = 0.90 < 1 for all p, q)
    mu_init = mean(y_vec)
    var_init = var(y_vec .- mu_init; corrected=false)
    omega_init = var_init * T(0.05)
    alpha_init = fill(T(0.05) / q, q)
    beta_init = fill(T(0.85) / p, p)

    params_init = _sanitize_init_params(vcat(mu_init, log(omega_init), log.(alpha_init), log.(beta_init)))
    # The shape parameter of a fat-tailed innovation distribution is estimated jointly,
    # appended at the END so every existing index slice is untouched.
    dist === :normal || (params_init = vcat(params_init, _vol_shape_init(dist, T)))

    # Two-stage optimization
    nm_iters = max_iter >= 1000 ? 2 * max_iter : max_iter
    obj = params -> _garch_negloglik(params, y_vec, p, q; dist=dist)
    result1 = _minimize_unconstrained(obj, params_init; method=:nelder_mead, iterations=nm_iters)
    result = _minimize_unconstrained(obj, result1.minimizer; method=:lbfgs, iterations=max_iter, g_tol=default_abstol(T))

    if isfinite(result.minimum) && result.minimum <= result1.minimum
        params_opt = result.minimizer
        negll = result.minimum
        converged = result.converged
        iters = result.iterations
    else
        params_opt = result1.minimizer
        negll = result1.minimum
        converged = result1.converged
        iters = result1.iterations
    end

    mu = params_opt[1]
    omega = exp(params_opt[2])
    alpha = exp.(params_opt[3:2+q])
    beta = exp.(params_opt[3+q:2+q+p])
    shape = dist === :normal ? T(NaN) : _vol_shape_transform(params_opt[end], dist)

    resid = y_vec .- mu
    resid_sq = resid .^ 2
    h = _garch_filter(omega, alpha, beta, resid_sq)
    z = resid ./ sqrt.(h)

    loglik = -negll
    k = 2 + q + p + _vol_dist_nparams(dist)      # the shape counts toward AIC/BIC
    aic_val, bic_val = _compute_aic_bic(loglik, k, n)

    # Cache the QMLE sandwich covariance (optimization space) once; stderror/vcov
    # read it instead of recomputing the numerical Hessian on every call.
    # Evaluate in >= Float64 to avoid Float32 finite-difference Hessian cancellation.
    TC = _vol_cov_eltype(T)
    y_cov = TC === T ? y_vec : TC.(y_vec)
    obj_cov = TC === T ? obj : (params -> _garch_negloglik(params, y_cov, p, q; dist=dist))
    params_cache = vcat(TC(mu), log(max(TC(omega), floatmin(TC))),
                        log.(max.(TC.(alpha), floatmin(TC))), log.(max.(TC.(beta), floatmin(TC))))
    dist === :normal || (params_cache = vcat(params_cache, _vol_shape_inverse(TC(shape), dist)))
    param_vcov = try
        H = _numerical_hessian(obj_cov, params_cache)
        S = ForwardDiff.jacobian(θ -> _garch_loglik_contribs(θ, y_cov, p, q; dist=dist),
                                 params_cache)
        Matrix{T}(_qmle_sandwich_cov(H, S))
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        fill(T(NaN), k, k)
    end

    # Honesty guard: never report converged when stuck on the 1e10 penalty wall or non-finite.
    in_feasible = isfinite(negll) && negll < T(1e9) && (sum(alpha) + sum(beta) < one(T))
    if !in_feasible
        converged = false
    elseif !converged
        converged = try
            score = ForwardDiff.jacobian(θ -> _garch_loglik_contribs(θ, y_cov, p, q; dist=dist),
                                         params_cache)
            norm(vec(sum(score; dims=1))) < TC(1e-3)
        catch _err
            _is_numerical_fallback_error(_err) || rethrow(_err)
            false
        end
    end

    converged || _warn_nonconvergence("estimate_garch", iters, max_iter; metric=loglik)

    GARCHModel{T}(y_vec, p, q, mu, omega, alpha, beta, h, z, resid, fill(mu, n),
                  loglik, aic_val, bic_val, method, converged, iters,
                  param_vcov; dist=dist, shape=shape, dates=dts)
end

estimate_garch(y::AbstractVector, p::Int=1, q::Int=1; kwargs...) = estimate_garch(Float64.(y), p, q; kwargs...)

"""
    StatsAPI.stderror(m::GARCHModel{T}; cov_type=:robust) -> Vector{T}

Standard errors for a GARCH model via the numerical observed-information Hessian +
delta method. Returns an SE vector matching `coef(m)` = [μ, ω, α₁..αq, β₁..βp].

`cov_type`:
- `:robust` (default) — Bollerslev–Wooldridge (1992)
  QMLE sandwich `H⁻¹(S'S)H⁻¹`, consistent under non-Gaussian (fat-tailed) innovations.
- `:hessian` — inverse observed information `H⁻¹` (valid only
  under correct Gaussian specification).
"""
function StatsAPI.vcov(m::GARCHModel{T}; cov_type::Symbol=:robust) where {T}
    p, q = m.p, m.q
    n_params = 2 + q + p

    cov_type in (:robust, :hessian) ||
        throw(ArgumentError("cov_type must be :robust or :hessian, got :$cov_type"))

    TC = _vol_cov_eltype(T)
    C_opt = if cov_type === :robust && size(m.param_vcov, 1) >= n_params && all(isfinite, m.param_vcov)
        TC === T ? m.param_vcov : TC.(m.param_vcov)  # cached at estimation time
    else
        y_cov = TC === T ? m.y : TC.(m.y)
        params_opt = vcat(TC(m.mu), log(max(TC(m.omega), floatmin(TC))),
                          log.(max.(TC.(m.alpha), floatmin(TC))), log.(max.(TC.(m.beta), floatmin(TC))))
        m.dist === :normal || (params_opt = vcat(params_opt, _vol_shape_inverse(TC(m.shape), m.dist)))
        obj = params -> _garch_negloglik(params, y_cov, p, q; dist=m.dist)
        try
            H = _numerical_hessian(obj, params_opt)
            if cov_type === :robust
                S = ForwardDiff.jacobian(θ -> _garch_loglik_contribs(θ, y_cov, p, q; dist=m.dist), params_opt)
                _qmle_sandwich_cov(H, S)
            else
                _hessian_cov_inv(H)
            end
        catch _err
            _is_numerical_fallback_error(_err) || rethrow(_err)
            return fill(T(NaN), n_params, n_params)
        end
    end

    C_sub = @view C_opt[1:n_params, 1:n_params]
    jac = vcat(one(TC), TC(m.omega), TC.(m.alpha), TC.(m.beta))
    V = (jac .* C_sub) .* jac'
    return Matrix{T}(Symmetric(TC(0.5) .* (V .+ V')))
end

function StatsAPI.stderror(m::GARCHModel{T}; cov_type::Symbol=:robust) where {T}
    V = StatsAPI.vcov(m; cov_type=cov_type)
    return _vol_diag_se(V)
end

# =============================================================================
# EGARCH Estimation
# =============================================================================

"""
    estimate_egarch(y, p=1, q=1; method=:mle, dist=:normal, max_iter=1000) -> EGARCHModel

Estimate EGARCH(p,q) model via Maximum Likelihood (Nelson 1991).

log(σ²ₜ) = ω + Σαᵢ(|zₜ₋ᵢ| - E|z|) + Σγᵢzₜ₋ᵢ + Σβⱼlog(σ²ₜ₋ⱼ)

The γ parameters capture leverage effects (typically γ < 0 for equities).

# Arguments
- `y`: Time series vector
- `p::Int=1`: GARCH order
- `q::Int=1`: ARCH order

# Keyword Arguments
- `method::Symbol=:mle`: Estimation method (currently only `:mle`)
- `dist::Symbol=:normal`: Innovation distribution (`:normal`, `:student_t`, or `:ged`)
- `max_iter::Int=1000`: Maximum optimizer iterations
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Examples
```julia
model = estimate_egarch(y, 1, 1)
println("Leverage: ", model.gamma[1])
```
"""
function estimate_egarch(y::AbstractVector{T}, p::Int=1, q::Int=1; method::Symbol=:mle,
                        dist::Symbol=:normal, max_iter::Int=1000,
                        dates::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    method === :mle || throw(ArgumentError("estimate_egarch: method must be :mle; got :$method"))
    _vol_dist_check(dist)
    _validate_data(y, "y")
    _validate_volatility_inputs(y, p, q; dof=2 + 2q + p + _vol_dist_nparams(dist))
    max_iter >= 1 || throw(ArgumentError("max_iter must be >= 1, got $max_iter"))
    y_vec = Vector{T}(y)
    n = length(y_vec)
    dts = _coerce_model_dates(dates; len=n)

    mu_init = mean(y_vec)
    var_init = var(y_vec .- mu_init; corrected=false)
    omega_init = log(max(var_init, eps(T))) * (one(T) - T(0.9))
    alpha_init = fill(T(0.1) / q, q)
    gamma_init = fill(T(-0.05) / q, q)
    beta_init = fill(T(0.9) / p, p)

    params_init = _sanitize_init_params(vcat(mu_init, omega_init, alpha_init, gamma_init, beta_init))
    dist === :normal || (params_init = vcat(params_init, _vol_shape_init(dist, T)))

    nm_iters = max_iter >= 1000 ? 2 * max_iter : max_iter
    obj = params -> _egarch_negloglik(params, y_vec, p, q; dist=dist)
    result1 = _minimize_unconstrained(obj, params_init; method=:nelder_mead, iterations=nm_iters)
    result = _minimize_unconstrained(obj, result1.minimizer; method=:lbfgs, iterations=max_iter, g_tol=default_abstol(T))

    if isfinite(result.minimum) && result.minimum <= result1.minimum
        params_opt = result.minimizer
        negll = result.minimum
        converged = result.converged
        iters = result.iterations
    else
        params_opt = result1.minimizer
        negll = result1.minimum
        converged = result1.converged
        iters = result1.iterations
    end

    mu = params_opt[1]
    omega = params_opt[2]
    alpha = params_opt[3:2+q]
    gamma = params_opt[3+q:2+2q]
    beta = params_opt[3+2q:2+2q+p]
    shape = dist === :normal ? T(NaN) : _vol_shape_transform(params_opt[end], dist)
    E_abs_z = _vol_expected_abs_z(dist, dist === :normal ? zero(T) : shape)

    resid = y_vec .- mu
    backcast_logh = log(max(var(resid; corrected=false), eps(T)))
    h, z, _ = _egarch_filter(omega, alpha, gamma, beta, resid, backcast_logh; E_abs_z=E_abs_z)

    loglik = -negll
    k = 2 + 2q + p + _vol_dist_nparams(dist)
    aic_val, bic_val = _compute_aic_bic(loglik, k, n)

    # Cache evaluated at the reconstructed parameter vector (== stored fields;
    # EGARCH params are untransformed) in >= Float64 to avoid Float32 Hessian cancellation.
    TC = _vol_cov_eltype(T)
    y_cov = TC === T ? y_vec : TC.(y_vec)
    obj_cov = TC === T ? obj : (params -> _egarch_negloglik(params, y_cov, p, q; dist=dist))
    params_cache = vcat(TC(mu), TC(omega), TC.(alpha), TC.(gamma), TC.(beta))
    dist === :normal || (params_cache = vcat(params_cache, _vol_shape_inverse(TC(shape), dist)))
    param_vcov = try
        H = _numerical_hessian(obj_cov, params_cache)
        S = ForwardDiff.jacobian(θ -> _egarch_loglik_contribs(θ, y_cov, p, q; dist=dist), params_cache)
        Matrix{T}(_qmle_sandwich_cov(H, S))
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        fill(T(NaN), k, k)
    end

    if !isfinite(negll) || negll >= T(1e9) || !_roots_inside_unit_circle(beta)
        converged = false
    end
    converged || _warn_nonconvergence("estimate_egarch", iters, max_iter; metric=loglik)

    EGARCHModel{T}(y_vec, p, q, mu, omega, alpha, gamma, beta, h, z, resid, fill(mu, n),
                loglik, aic_val, bic_val, method, converged, iters,
                param_vcov; dist=dist, shape=shape, dates=dts)
end

estimate_egarch(y::AbstractVector, p::Int=1, q::Int=1; kwargs...) = estimate_egarch(Float64.(y), p, q; kwargs...)

"""
    StatsAPI.stderror(m::EGARCHModel{T}; cov_type=:robust) -> Vector{T}

Standard errors for an EGARCH model via the numerical observed-information Hessian.
EGARCH params are unconstrained — no delta method needed. Returns an SE vector matching
`coef(m)` = [μ, ω, α₁..αq, γ₁..γq, β₁..βp]. `cov_type`: `:robust` (default) uses the
Bollerslev–Wooldridge QMLE sandwich `H⁻¹(S'S)H⁻¹`; `:hessian` uses inverse information.
"""
function StatsAPI.vcov(m::EGARCHModel{T}; cov_type::Symbol=:robust) where {T}
    p, q = m.p, m.q
    n_params = 2 + 2q + p

    cov_type in (:robust, :hessian) ||
        throw(ArgumentError("cov_type must be :robust or :hessian, got :$cov_type"))

    TC = _vol_cov_eltype(T)
    C_opt = if cov_type === :robust && size(m.param_vcov, 1) >= n_params && all(isfinite, m.param_vcov)
        TC === T ? m.param_vcov : TC.(m.param_vcov)  # cached at estimation time
    else
        y_cov = TC === T ? m.y : TC.(m.y)
        params_opt = vcat(TC(m.mu), TC(m.omega), TC.(m.alpha), TC.(m.gamma), TC.(m.beta))
        m.dist === :normal || (params_opt = vcat(params_opt, _vol_shape_inverse(TC(m.shape), m.dist)))
        obj = params -> _egarch_negloglik(params, y_cov, p, q; dist=m.dist)
        try
            H = _numerical_hessian(obj, params_opt)
            if cov_type === :robust
                S = ForwardDiff.jacobian(θ -> _egarch_loglik_contribs(θ, y_cov, p, q; dist=m.dist), params_opt)
                _qmle_sandwich_cov(H, S)
            else
                _hessian_cov_inv(H)
            end
        catch _err
            _is_numerical_fallback_error(_err) || rethrow(_err)
            return fill(T(NaN), n_params, n_params)
        end
    end

    C_sub = @view C_opt[1:n_params, 1:n_params]
    return Matrix{T}(Symmetric(TC(0.5) .* (C_sub .+ C_sub')))
end

function StatsAPI.stderror(m::EGARCHModel{T}; cov_type::Symbol=:robust) where {T}
    V = StatsAPI.vcov(m; cov_type=cov_type)
    return _vol_diag_se(V)
end

# =============================================================================
# GJR-GARCH Estimation
# =============================================================================

"""
    estimate_gjr_garch(y, p=1, q=1; method=:mle, dist=:normal, max_iter=1000) -> GJRGARCHModel

Estimate GJR-GARCH(p,q) model via Maximum Likelihood (Glosten, Jagannathan & Runkle 1993).

σ²ₜ = ω + Σ(αᵢ + γᵢI(εₜ₋ᵢ<0))ε²ₜ₋ᵢ + Σβⱼσ²ₜ₋ⱼ

γᵢ > 0 captures the asymmetric (leverage) effect.

# Arguments
- `y`: Time series vector
- `p::Int=1`: GARCH order
- `q::Int=1`: ARCH order

# Keyword Arguments
- `method::Symbol=:mle`: Estimation method (currently only `:mle`)
- `dist::Symbol=:normal`: Innovation distribution (`:normal`, `:student_t`, or `:ged`)
- `max_iter::Int=1000`: Maximum optimizer iterations
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Examples
```julia
model = estimate_gjr_garch(y, 1, 1)
println("Asymmetry: ", model.gamma[1])
```
"""
function estimate_gjr_garch(y::AbstractVector{T}, p::Int=1, q::Int=1; method::Symbol=:mle,
                        dist::Symbol=:normal, max_iter::Int=1000,
                        dates::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    method === :mle || throw(ArgumentError("estimate_gjr_garch: method must be :mle; got :$method"))
    _vol_dist_check(dist)
    _validate_data(y, "y")
    _validate_volatility_inputs(y, p, q; dof=2 + 2q + p + _vol_dist_nparams(dist))
    max_iter >= 1 || throw(ArgumentError("max_iter must be >= 1, got $max_iter"))
    y_vec = Vector{T}(y)
    n = length(y_vec)
    dts = _coerce_model_dates(dates; len=n)

    mu_init = mean(y_vec)
    var_init = var(y_vec .- mu_init; corrected=false)
    omega_init = var_init * T(0.05)
    alpha_init = fill(T(0.03) / q, q)
    gamma_init = fill(T(0.04) / q, q)
    beta_init = fill(T(0.85) / p, p)

    # gamma is unconstrained (subject to α_i + γ_i >= 0), allowing symmetric (γ=0) and inverse-leverage (γ<0)
    params_init = _sanitize_init_params(vcat(mu_init, log(omega_init), log.(alpha_init), gamma_init, log.(beta_init)))
    dist === :normal || (params_init = vcat(params_init, _vol_shape_init(dist, T)))

    nm_iters = max_iter >= 1000 ? 2 * max_iter : max_iter
    obj = params -> _gjr_negloglik(params, y_vec, p, q; dist=dist)
    result1 = _minimize_unconstrained(obj, params_init; method=:nelder_mead, iterations=nm_iters)
    result = _minimize_unconstrained(obj, result1.minimizer; method=:lbfgs, iterations=max_iter, g_tol=default_abstol(T))

    if isfinite(result.minimum) && result.minimum <= result1.minimum
        params_opt = result.minimizer
        negll = result.minimum
        converged = result.converged
        iters = result.iterations
    else
        params_opt = result1.minimizer
        negll = result1.minimum
        converged = result1.converged
        iters = result1.iterations
    end

    mu = params_opt[1]
    omega = exp(params_opt[2])
    alpha = exp.(params_opt[3:2+q])
    gamma = Vector{T}(params_opt[3+q:2+2q])
    beta = exp.(params_opt[3+2q:2+2q+p])
    shape = dist === :normal ? T(NaN) : _vol_shape_transform(params_opt[end], dist)

    resid = y_vec .- mu
    h = _gjr_garch_filter(omega, alpha, gamma, beta, resid)
    z = resid ./ sqrt.(h)

    loglik = -negll
    k = 2 + 2q + p + _vol_dist_nparams(dist)
    aic_val, bic_val = _compute_aic_bic(loglik, k, n)

    # Cache evaluated at the reconstructed parameter vector in >= Float64
    TC = _vol_cov_eltype(T)
    y_cov = TC === T ? y_vec : TC.(y_vec)
    obj_cov = TC === T ? obj : (params -> _gjr_negloglik(params, y_cov, p, q; dist=dist))
    params_cache = vcat(TC(mu), log(max(TC(omega), floatmin(TC))),
                        log.(max.(TC.(alpha), floatmin(TC))), TC.(gamma),
                        log.(max.(TC.(beta), floatmin(TC))))
    dist === :normal || (params_cache = vcat(params_cache, _vol_shape_inverse(TC(shape), dist)))
    param_vcov = try
        H = _numerical_hessian(obj_cov, params_cache)
        S = ForwardDiff.jacobian(θ -> _gjr_loglik_contribs(θ, y_cov, p, q; dist=dist), params_cache)
        Matrix{T}(_qmle_sandwich_cov(H, S))
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        fill(T(NaN), k, k)
    end

    in_feasible = isfinite(negll) && negll < T(1e9) &&
                  all(i -> alpha[i] + gamma[i] >= zero(T), 1:q) &&
                  (sum(alpha) + sum(gamma) / 2 + sum(beta) < one(T))
    in_feasible || (converged = false)
    converged || _warn_nonconvergence("estimate_gjr_garch", iters, max_iter; metric=loglik)

    GJRGARCHModel{T}(y_vec, p, q, mu, omega, alpha, gamma, beta, h, z, resid, fill(mu, n),
                  loglik, aic_val, bic_val, method, converged, iters,
                  param_vcov; dist=dist, shape=shape, dates=dts)
end

estimate_gjr_garch(y::AbstractVector, p::Int=1, q::Int=1; kwargs...) = estimate_gjr_garch(Float64.(y), p, q; kwargs...)

"""
    StatsAPI.stderror(m::GJRGARCHModel{T}; cov_type=:robust) -> Vector{T}

Standard errors for a GJR-GARCH model via the numerical observed-information Hessian +
delta method. Returns an SE vector matching `coef(m)` = [μ, ω, α₁..αq, γ₁..γq, β₁..βp].
`cov_type`: `:robust` (default) uses the Bollerslev–Wooldridge QMLE sandwich
`H⁻¹(S'S)H⁻¹`; `:hessian` uses inverse observed information.
"""
function StatsAPI.vcov(m::GJRGARCHModel{T}; cov_type::Symbol=:robust) where {T}
    p, q = m.p, m.q
    n_params = 2 + 2q + p

    cov_type in (:robust, :hessian) ||
        throw(ArgumentError("cov_type must be :robust or :hessian, got :$cov_type"))

    TC = _vol_cov_eltype(T)
    C_opt = if cov_type === :robust && size(m.param_vcov, 1) >= n_params && all(isfinite, m.param_vcov)
        TC === T ? m.param_vcov : TC.(m.param_vcov)  # cached at estimation time
    else
        y_cov = TC === T ? m.y : TC.(m.y)
        params_opt = vcat(TC(m.mu), log(max(TC(m.omega), floatmin(TC))),
                          log.(max.(TC.(m.alpha), floatmin(TC))), TC.(m.gamma),
                          log.(max.(TC.(m.beta), floatmin(TC))))
        m.dist === :normal || (params_opt = vcat(params_opt, _vol_shape_inverse(TC(m.shape), m.dist)))
        obj = params -> _gjr_negloglik(params, y_cov, p, q; dist=m.dist)
        try
            H = _numerical_hessian(obj, params_opt)
            if cov_type === :robust
                S = ForwardDiff.jacobian(θ -> _gjr_loglik_contribs(θ, y_cov, p, q; dist=m.dist), params_opt)
                _qmle_sandwich_cov(H, S)
            else
                _hessian_cov_inv(H)
            end
        catch _err
            _is_numerical_fallback_error(_err) || rethrow(_err)
            return fill(T(NaN), n_params, n_params)
        end
    end

    C_sub = @view C_opt[1:n_params, 1:n_params]
    jac = vcat(one(TC), TC(m.omega), TC.(m.alpha), ones(TC, q), TC.(m.beta))
    V = (jac .* C_sub) .* jac'
    return Matrix{T}(Symmetric(TC(0.5) .* (V .+ V')))
end

function StatsAPI.stderror(m::GJRGARCHModel{T}; cov_type::Symbol=:robust) where {T}
    V = StatsAPI.vcov(m; cov_type=cov_type)
    return _vol_diag_se(V)
end

# =============================================================================
# IGARCH / Component-GARCH / APARCH estimation (EV-15, #423)
# =============================================================================
# Extends the GARCH scaffold: reuses `_garch_filter`, the two-stage NelderMead→LBFGS
# optimizer, the shared `_volatility_negloglik`/`_volatility_loglik_contribs`
# likelihood pieces, `_numerical_hessian`, and the cached Bollerslev–Wooldridge
# `_qmle_sandwich_cov`. Standard errors are obtained by a ForwardDiff delta-method
# Jacobian of the reconstructed coefficient vector w.r.t. the free transform params.

# --- small transform helpers ---
_igarch_logistic(x) = inv(one(x) + exp(-x))

"""Multinomial-logit simplex: `theta` (length m-1) → weights `w` (length m, wᵢ≥0, Σw=1)."""
function _simplex_from_logits(theta, m::Int)
    E = eltype(theta)
    mx = zero(E)
    @inbounds for j in eachindex(theta)
        if theta[j] > mx
            mx = theta[j]
        end
    end
    w = Vector{E}(undef, m)
    e_ref = exp(-mx)
    denom = e_ref
    @inbounds for i in 1:(m - 1)
        ei = exp(theta[i] - mx)
        w[i] = ei
        denom += ei
    end
    inv_denom = one(E) / denom
    @inbounds for i in 1:(m - 1)
        w[i] *= inv_denom
    end
    w[m] = e_ref * inv_denom
    return w
end

# =============================================================================
# IGARCH
# =============================================================================

# free params: [mu, log(omega), θ₁..θ_{q+p-1}]  (simplex over the q+p ARCH/GARCH weights)
function _igarch_unpack(params, p::Int, q::Int)
    mu = params[1]
    omega = exp(params[2])
    w = _simplex_from_logits(params[3:end], q + p)
    alpha = w[1:q]
    beta = w[q+1:q+p]
    mu, omega, alpha, beta
end

function _igarch_negloglik(params, y, p::Int, q::Int)
    n = length(y)
    mu, omega, alpha, beta = _igarch_unpack(params, p, q)
    resid = y .- mu
    rsq = resid .^ 2
    h = _garch_filter(omega, alpha, beta, rsq)
    _volatility_negloglik(h, rsq, n)
end

function _igarch_loglik_contribs(params, y, p::Int, q::Int)
    mu, omega, alpha, beta = _igarch_unpack(params, p, q)
    resid = y .- mu
    rsq = resid .^ 2
    h = _garch_filter(omega, alpha, beta, rsq)
    _volatility_loglik_contribs(h, rsq)
end

_igarch_coef_from_free(params, p::Int, q::Int) =
    (mp = _igarch_unpack(params, p, q); vcat(mp[1], mp[2], mp[3], mp[4]))

"""
    estimate_igarch(y, p=1, q=1; method=:mle, max_iter=1000) -> IGARCHModel

Estimate an Integrated GARCH(p,q) model (Engle & Bollerslev 1986) imposing
`Σα + Σβ = 1` exactly (persistence = 1, divergent unconditional variance). The
`q+p` ARCH/GARCH weights are parameterized through a multinomial-logit simplex, so
`q+p-1` weights are free.

# Arguments
- `y`: Time series vector
- `p::Int=1`: GARCH order (`≥ 1`)
- `q::Int=1`: ARCH order

# Keyword Arguments
- `method::Symbol=:mle`: Estimation method (currently only `:mle`)
- `max_iter::Int=1000`: Maximum optimizer iterations
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Examples
```julia
m = estimate_igarch(y, 1, 1)
persistence(m)  # == 1.0 exactly
```
"""
function estimate_igarch(y::AbstractVector{T}, p::Int=1, q::Int=1; method::Symbol=:mle,
                         max_iter::Int=1000,
                         dates::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    method === :mle || throw(ArgumentError("estimate_igarch: method must be :mle; got :$method"))
    _validate_data(y, "y")
    _validate_volatility_inputs(y, p, q; dof=1 + q + p)
    p < 1 && throw(ArgumentError("IGARCH requires GARCH order p ≥ 1, got $p"))
    max_iter >= 1 || throw(ArgumentError("max_iter must be >= 1, got $max_iter"))
    y_vec = Vector{T}(y)
    dts = _coerce_model_dates(dates; len=length(y_vec))
    n = length(y_vec)

    mu_init = mean(y_vec)
    var_init = var(y_vec .- mu_init; corrected=false)
    omega_init = var_init * T(0.02)
    # start near α≈0.1, remaining mass on β (unit-sum simplex)
    m_w = q + p
    w0 = fill(T(0.1) / q, q)
    append!(w0, fill((one(T) - sum(w0)) / p, p))
    # invert simplex: θ_i = log(w_i / w_last)
    theta0 = [log(w0[i] / w0[end]) for i in 1:(m_w - 1)]
    params_init = _sanitize_init_params(vcat(mu_init, log(omega_init), theta0))

    nm_iters = max_iter >= 1000 ? 2 * max_iter : max_iter
    obj = params -> _igarch_negloglik(params, y_vec, p, q)
    result1 = _minimize_unconstrained(obj, params_init; method=:nelder_mead, iterations=nm_iters)
    result = _minimize_unconstrained(obj, result1.minimizer; method=:lbfgs, iterations=max_iter, g_tol=default_abstol(T))

    if isfinite(result.minimum) && result.minimum <= result1.minimum
        params_opt = result.minimizer
        negll = result.minimum
        converged = result.converged
        iters = result.iterations
    else
        params_opt = result1.minimizer
        negll = result1.minimum
        converged = result1.converged
        iters = result1.iterations
    end
    (!isfinite(negll) || negll >= T(1e9)) && (converged = false)

    mu, omega, alpha, beta = _igarch_unpack(params_opt, p, q)
    alpha = Vector{T}(alpha); beta = Vector{T}(beta)

    resid = y_vec .- mu
    rsq = resid .^ 2
    h = _garch_filter(omega, alpha, beta, rsq)
    z = resid ./ sqrt.(h)

    loglik = -negll
    k = 1 + q + p
    aic_val, bic_val = _compute_aic_bic(loglik, k, n)

    TC = _vol_cov_eltype(T)
    y_cov = TC === T ? y_vec : TC.(y_vec)
    p_cov = TC === T ? params_opt : TC.(params_opt)
    obj_cov = TC === T ? obj : (params -> _igarch_negloglik(params, y_cov, p, q))
    param_vcov = try
        H = _numerical_hessian(obj_cov, p_cov)
        S = ForwardDiff.jacobian(θ -> _igarch_loglik_contribs(θ, y_cov, p, q), p_cov)
        Matrix{T}(_qmle_sandwich_cov(H, S))
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        fill(T(NaN), k, k)
    end

    converged || _warn_nonconvergence("estimate_igarch", iters, max_iter; metric=loglik)

    IGARCHModel{T}(y_vec, p, q, mu, omega, alpha, beta, h, z, resid, fill(mu, n),
                   loglik, aic_val, bic_val, method, converged,
                   iters, param_vcov, dts)
end

estimate_igarch(y::AbstractVector, p::Int=1, q::Int=1; kwargs...) = estimate_igarch(Float64.(y), p, q; kwargs...)

"""
    StatsAPI.stderror(m::IGARCHModel{T}; cov_type=:robust) -> Vector{T}

Delta-method standard errors matching `coef(m) = [μ, ω, α₁…αq, β₁…βp]`. The
constrained (`Σα+Σβ=1`) coefficients are nonlinear functions of the free simplex
logits, so the full Jacobian of the reconstructed coefficient vector is applied to
the free-space QMLE covariance. `cov_type`: `:robust` (Bollerslev–Wooldridge
sandwich) or `:hessian` (inverse observed information).
"""
function StatsAPI.vcov(m::IGARCHModel{T}; cov_type::Symbol=:robust) where {T}
    p, q = m.p, m.q
    ncoef = 2 + q + p
    TC = _vol_cov_eltype(T)
    y_cov = TC === T ? m.y : TC.(m.y)
    _volatility_delta_vcov(m, ncoef, cov_type,
        free -> _igarch_coef_from_free(free, p, q),
        () -> _igarch_reconstruct_free(m),
        obj_free -> _igarch_negloglik(obj_free, y_cov, p, q),
        free -> _igarch_loglik_contribs(free, y_cov, p, q))
end

function StatsAPI.stderror(m::IGARCHModel{T}; cov_type::Symbol=:robust) where {T}
    V = StatsAPI.vcov(m; cov_type=cov_type)
    return _vol_diag_se(V)
end

# reconstruct the free-param vector from stored fields (inverse simplex)
function _igarch_reconstruct_free(m::IGARCHModel{T}) where {T}
    lo = sqrt(floatmin(T))
    w = max.(vcat(m.alpha, m.beta), lo)
    theta = [log(w[i] / w[end]) for i in 1:(m.q + m.p - 1)]
    vcat(m.mu, log(max(m.omega, lo)), theta)
end

# =============================================================================
# Shared delta-method vcov/SE for the EV-15 constrained/transformed models
# =============================================================================
"""
    _volatility_delta_vcov(m, ncoef, cov_type, coef_map, free_reconstruct, negll, contribs)

Full delta-method covariance matrix `Cov(coef) = J V J'` for a volatility model whose
stored coefficients are a nonlinear map `coef_map(free)` of the free optimization parameters.
"""
function _volatility_delta_vcov(m, ncoef::Int, cov_type::Symbol,
                                coef_map, free_reconstruct, negll, contribs)
    T = eltype(m.y)
    TC = _vol_cov_eltype(T)
    cov_type in (:robust, :hessian) ||
        throw(ArgumentError("cov_type must be :robust or :hessian, got :$cov_type"))
    free = free_reconstruct()
    free_cov = TC === T ? free : TC.(free)
    V = if cov_type === :robust && size(m.param_vcov, 1) == length(free) && all(isfinite, m.param_vcov)
        TC === T ? m.param_vcov : TC.(m.param_vcov)
    else
        try
            H = _numerical_hessian(negll, free_cov)
            if cov_type === :robust
                S = ForwardDiff.jacobian(contribs, free_cov)
                _qmle_sandwich_cov(H, S)
            else
                _hessian_cov_inv(H)
            end
        catch _err
            _is_numerical_fallback_error(_err) || rethrow(_err)
            return fill(T(NaN), ncoef, ncoef)
        end
    end
    J = try
        ForwardDiff.jacobian(coef_map, free_cov)
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        return fill(T(NaN), ncoef, ncoef)
    end
    C = J * V * J'
    return Matrix{T}(Symmetric(TC(0.5) .* (C .+ C')))
end

function _volatility_delta_se(m, ncoef::Int, cov_type::Symbol,
                              coef_map, free_reconstruct, negll, contribs)
    C = _volatility_delta_vcov(m, ncoef, cov_type, coef_map, free_reconstruct, negll, contribs)
    return _vol_diag_se(C)
end

# =============================================================================
# Component-GARCH (Engle–Lee 1999)
# =============================================================================

"""
    _cgarch_filter(mu_omega, rho, phi, alpha, beta, rsq, backcast) -> (h, q)

Component-GARCH(1,1) recursion returning total variance `h=σ²` and permanent `q`.
"""
function _cgarch_filter(omega, rho, phi, alpha, beta, rsq, backcast)
    n = length(rsq)
    E = promote_type(eltype(rsq), typeof(omega))
    h = Vector{E}(undef, n)
    qc = Vector{E}(undef, n)
    floorv = eps(float(real(E)))
    @inbounds for t in 1:n
        e2_lag = t > 1 ? rsq[t-1] : backcast
        h_lag  = t > 1 ? h[t-1] : backcast
        q_lag  = t > 1 ? qc[t-1] : omega
        qt = omega + rho * (q_lag - omega) + phi * (e2_lag - h_lag)
        ht = qt + alpha * (e2_lag - q_lag) + beta * (h_lag - q_lag)
        qc[t] = max(qt, floorv)
        h[t]  = max(ht, floorv)
    end
    h, qc
end

# free params: [mu, log(omega), logit(rho), log(phi), log(alpha), log(beta)]
function _cgarch_unpack(params)
    mu    = params[1]
    omega = exp(params[2])
    rho   = _igarch_logistic(params[3])
    phi   = exp(params[4])
    alpha = exp(params[5])
    beta  = exp(params[6])
    mu, omega, rho, phi, alpha, beta
end

function _cgarch_negloglik(params, y)
    n = length(y)
    mu, omega, rho, phi, alpha, beta = _cgarch_unpack(params)
    E = eltype(params)
    # Engle–Lee identification / non-negativity guards
    (alpha + beta >= rho) && return E(1e10)        # trend must be more persistent
    (alpha + beta >= one(E)) && return E(1e10)     # transitory stationarity
    (phi >= beta) && return E(1e10)                # non-negativity (0 ≤ φ < β)
    resid = y .- mu
    rsq = resid .^ 2
    backcast = sum(rsq) / n
    h, _ = _cgarch_filter(omega, rho, phi, alpha, beta, rsq, backcast)
    _volatility_negloglik(h, rsq, n)
end

function _cgarch_loglik_contribs(params, y)
    n = length(y)
    mu, omega, rho, phi, alpha, beta = _cgarch_unpack(params)
    resid = y .- mu
    rsq = resid .^ 2
    backcast = sum(rsq) / n
    h, _ = _cgarch_filter(omega, rho, phi, alpha, beta, rsq, backcast)
    _volatility_loglik_contribs(h, rsq)
end

_cgarch_coef_from_free(params) = collect(_cgarch_unpack(params))

"""
    estimate_cgarch(y; method=:mle, max_iter=1000) -> CGARCHModel

Estimate a Component GARCH(1,1) model (Engle & Lee 1999) splitting conditional
variance into a persistent long-run component `q` (reverting to `ω` with
persistence `ρ`) and a transitory component with persistence `α+β`. Identification
requires `ρ > α+β`, enforced during optimization.

# Arguments
- `y`: Time series vector

# Keyword Arguments
- `method::Symbol=:mle`: Estimation method (currently only `:mle`)
- `max_iter::Int=1000`: Maximum optimizer iterations
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Examples
```julia
m = estimate_cgarch(y)
comp = component_variances(m)   # (permanent, transitory, total)
```
"""
function estimate_cgarch(y::AbstractVector{T}; method::Symbol=:mle, max_iter::Int=1000,
                         dates::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    method === :mle || throw(ArgumentError("estimate_cgarch: method must be :mle; got :$method"))
    _validate_data(y, "y")
    _validate_volatility_inputs(y, 1, 1; dof=6)
    max_iter >= 1 || throw(ArgumentError("max_iter must be >= 1, got $max_iter"))
    y_vec = Vector{T}(y)
    n = length(y_vec)
    dts = _coerce_model_dates(dates; len=n)

    mu_init = mean(y_vec)
    var_init = var(y_vec .- mu_init; corrected=false)
    # ρ≈0.99, φ≈0.05, α≈0.05, β≈0.85  (ρ ≫ α+β, φ<β)
    params_init = _sanitize_init_params(T[mu_init, log(var_init),
        log(T(0.99) / (one(T) - T(0.99))), log(T(0.05)), log(T(0.05)), log(T(0.85))])

    nm_iters = max_iter >= 1000 ? 3 * max_iter : max_iter
    obj = params -> _cgarch_negloglik(params, y_vec)
    result1 = _minimize_unconstrained(obj, params_init; method=:nelder_mead, iterations=nm_iters)
    result = _minimize_unconstrained(obj, result1.minimizer; method=:lbfgs, iterations=max_iter, g_tol=default_abstol(T))

    if isfinite(result.minimum) && result.minimum <= result1.minimum
        params_opt = result.minimizer
        negll = result.minimum
        converged = result.converged
        iters = result.iterations
    else
        params_opt = result1.minimizer
        negll = result1.minimum
        converged = result1.converged
        iters = result1.iterations
    end

    mu, omega, rho, phi, alpha, beta = _cgarch_unpack(params_opt)
    if !isfinite(negll) || negll >= T(1e9) || alpha + beta >= rho || alpha + beta >= one(T) || phi >= beta
        converged = false
    end

    resid = y_vec .- mu
    rsq = resid .^ 2
    backcast = sum(rsq) / n
    h, qperm = _cgarch_filter(omega, rho, phi, alpha, beta, rsq, backcast)
    h = Vector{T}(h); qperm = Vector{T}(qperm)
    transitory = h .- qperm
    z = resid ./ sqrt.(h)

    loglik = -negll
    k = 6
    aic_val, bic_val = _compute_aic_bic(loglik, k, n)

    TC = _vol_cov_eltype(T)
    y_cov = TC === T ? y_vec : TC.(y_vec)
    p_cov = TC === T ? params_opt : TC.(params_opt)
    obj_cov = TC === T ? obj : (params -> _cgarch_negloglik(params, y_cov))
    param_vcov = try
        H = _numerical_hessian(obj_cov, p_cov)
        S = ForwardDiff.jacobian(θ -> _cgarch_loglik_contribs(θ, y_cov), p_cov)
        Matrix{T}(_qmle_sandwich_cov(H, S))
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        fill(T(NaN), k, k)
    end

    converged || _warn_nonconvergence("estimate_cgarch", iters, max_iter; metric=loglik)

    CGARCHModel{T}(y_vec, T(mu), T(omega), T(rho), T(phi), T(alpha), T(beta),
                   qperm, transitory, h, z, resid, fill(T(mu), n),
                   loglik, aic_val, bic_val, method, converged,
                   iters, param_vcov, dts)
end

estimate_cgarch(y::AbstractVector; kwargs...) = estimate_cgarch(Float64.(y); kwargs...)

function StatsAPI.vcov(m::CGARCHModel{T}; cov_type::Symbol=:robust) where {T}
    TC = _vol_cov_eltype(T)
    y_cov = TC === T ? m.y : TC.(m.y)
    _volatility_delta_vcov(m, 6, cov_type,
        _cgarch_coef_from_free,
        () -> _cgarch_reconstruct_free(m),
        free -> _cgarch_negloglik(free, y_cov),
        free -> _cgarch_loglik_contribs(free, y_cov))
end

function StatsAPI.stderror(m::CGARCHModel{T}; cov_type::Symbol=:robust) where {T}
    V = StatsAPI.vcov(m; cov_type=cov_type)
    return _vol_diag_se(V)
end

function _cgarch_reconstruct_free(m::CGARCHModel{T}) where {T}
    lo = sqrt(floatmin(T))
    rho_c = clamp(m.rho, lo, one(T) - eps(T))
    T[m.mu, log(max(m.omega, lo)), log(rho_c / (one(T) - rho_c)),
      log(max(m.phi, lo)), log(max(m.alpha, lo)), log(max(m.beta, lo))]
end

# =============================================================================
# APARCH (Ding–Granger–Engle 1993)
# =============================================================================

"""
    _aparch_filter(omega, alpha, gamma, beta, delta, resid) -> (h, s)

APARCH recursion in `s = σ^δ`: `sₜ = ω + Σαᵢ(|εₜ₋ᵢ|−γᵢεₜ₋ᵢ)^δ + Σβⱼ sₜ₋ⱼ`, then
`h = σ² = s^{2/δ}`. With `δ=2, γ=0` this reduces bit-for-bit to `_garch_filter`.
"""
function _aparch_filter(omega, alpha, gamma, beta, delta, resid)
    n = length(resid)
    q = length(alpha)
    p = length(beta)
    E = promote_type(eltype(resid), typeof(omega), typeof(delta))
    s = Vector{E}(undef, n)
    bc = zero(E)
    @inbounds for t in 1:n
        bc += abs(resid[t])^delta
    end
    bc /= n
    floorv = eps(float(real(E)))
    @inbounds for t in 1:n
        st = omega
        for i in 1:q
            if t - i >= 1
                e = resid[t-i]
                base = abs(e) - gamma[i] * e
                st += alpha[i] * (base > zero(base) ? base^delta : zero(E))
            else
                st += alpha[i] * bc
            end
        end
        for j in 1:p
            slag = t - j >= 1 ? s[t-j] : bc
            st += beta[j] * slag
        end
        s[t] = max(st, floorv)
    end
    h = s .^ (2 / delta)
    h, s
end

# Exact closed-form Ding–Granger–Engle (1993, Theorem 1) Gaussian persistence moment:
#   κ(γ, δ) = E[(|z| − γz)^δ] = (2^{δ/2 - 1} / √π) Γ((δ+1)/2) [(1+γ)^δ + (1−γ)^δ]
function _aparch_kappa(gamma::Real, delta::Real; n::Int=48)
    E = promote_type(float(typeof(gamma)), float(typeof(delta)))
    g = E(gamma)
    d = E(delta)
    c = exp((d / 2 - one(E)) * log(E(2)) + SpecialFunctions.loggamma((d + one(E)) / 2)) / sqrt(E(π))
    return c * ((one(E) + g)^d + (one(E) - g)^d)
end

# free params layout: [mu, log(omega), log(alpha)_q, (atanh(gamma)_q?), log(beta)_p, (log(delta)?)]
struct _APARCHLayout
    q::Int
    p::Int
    fix_delta::Union{Nothing,Float64}
    fix_gamma::Union{Nothing,Float64}
end

function _aparch_unpack(params, lay::_APARCHLayout)
    E = eltype(params)
    q, p = lay.q, lay.p
    idx = 2
    mu = params[1]
    omega = exp(params[idx]); idx += 1
    alpha = [exp(params[idx + i - 1]) for i in 1:q]; idx += q
    if lay.fix_gamma === nothing
        gamma = [tanh(params[idx + i - 1]) for i in 1:q]; idx += q
    else
        gamma = fill(E(lay.fix_gamma), q)
    end
    beta = [exp(params[idx + j - 1]) for j in 1:p]; idx += p
    if lay.fix_delta === nothing
        delta = exp(params[idx])
    else
        delta = E(lay.fix_delta)
    end
    mu, omega, alpha, gamma, beta, delta
end

function _aparch_negloglik(params, y, lay::_APARCHLayout)
    n = length(y)
    mu, omega, alpha, gamma, beta, delta = _aparch_unpack(params, lay)
    E = eltype(params)
    lay.fix_delta === nothing && (delta <= E(1e-2) || delta > E(10.0)) && return E(1e10)
    # Exact Ding–Granger–Engle (1993, Theorem 1) stationarity condition:
    #   Σ_j β_j + Σ_i α_i κ(γ_i, δ) < 1
    pers = sum(beta)
    for i in 1:lay.q
        pers += alpha[i] * _aparch_kappa(gamma[i], delta)
    end
    (!isfinite(pers) || pers >= one(E)) && return E(1e10)
    resid = y .- mu
    h, _ = _aparch_filter(omega, alpha, gamma, beta, delta, resid)
    rsq = resid .^ 2
    _volatility_negloglik(h, rsq, n)
end

function _aparch_loglik_contribs(params, y, lay::_APARCHLayout)
    mu, omega, alpha, gamma, beta, delta = _aparch_unpack(params, lay)
    resid = y .- mu
    h, _ = _aparch_filter(omega, alpha, gamma, beta, delta, resid)
    rsq = resid .^ 2
    _volatility_loglik_contribs(h, rsq)
end

function _aparch_coef_from_free(params, lay::_APARCHLayout)
    mu, omega, alpha, gamma, beta, delta = _aparch_unpack(params, lay)
    vcat(mu, omega, alpha, gamma, beta, delta)
end

"""
    estimate_aparch(y, p=1, q=1; fix_delta=nothing, fix_gamma=nothing,
                    method=:mle, max_iter=1500) -> APARCHModel

Estimate an Asymmetric Power ARCH(p,q) model (Ding, Granger & Engle 1993):

    σₜ^δ = ω + Σᵢ αᵢ(|εₜ₋ᵢ| − γᵢεₜ₋ᵢ)^δ + Σⱼ βⱼ σₜ₋ⱼ^δ

with `δ > 0` and leverage `γᵢ ∈ (−1,1)`. Pin parameters to recover nested models:
`fix_delta=2.0, fix_gamma=0.0` ≡ GARCH; `fix_delta=2.0` (γ free) ≡ GJR-GARCH;
`fix_delta=1.0` (γ free) ≡ Zakoïan TARCH.

# Keyword Arguments
- `fix_delta::Union{Nothing,Real}=nothing`: pin the power `δ` (`nothing` estimates freely)
- `fix_gamma::Union{Nothing,Real}=nothing`: pin the leverage `γ` for all lags (`nothing` estimates freely)
- `method::Symbol=:mle`: estimation method (currently only `:mle`)
- `max_iter::Int=1500`: maximum optimizer iterations
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Examples
```julia
m = estimate_aparch(y, 1, 1)                 # full APARCH
g = estimate_aparch(y, 1, 1; fix_delta=2.0, fix_gamma=0.0)  # ≡ GARCH(1,1)
```
"""
function estimate_aparch(y::AbstractVector{T}, p::Int=1, q::Int=1;
                         fix_delta::Union{Nothing,Real}=nothing,
                         fix_gamma::Union{Nothing,Real}=nothing,
                         method::Symbol=:mle,
                         max_iter::Int=1500,
                         dates::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    method === :mle || throw(ArgumentError("estimate_aparch: method must be :mle; got :$method"))
    _validate_data(y, "y")
    ap_dof = 2 + q + (fix_gamma === nothing ? q : 0) + p + (fix_delta === nothing ? 1 : 0)
    _validate_volatility_inputs(y, p, q; dof=ap_dof)
    dts = _coerce_model_dates(dates; len=length(y))
    max_iter >= 1 || throw(ArgumentError("max_iter must be >= 1, got $max_iter"))
    fix_delta !== nothing && fix_delta <= 0 && throw(ArgumentError("fix_delta must be > 0"))
    fix_gamma !== nothing && abs(fix_gamma) >= 1 && throw(ArgumentError("fix_gamma must be in (-1, 1)"))
    y_vec = Vector{T}(y)
    n = length(y_vec)

    lay = _APARCHLayout(q, p,
        fix_delta === nothing ? nothing : Float64(fix_delta),
        fix_gamma === nothing ? nothing : Float64(fix_gamma))

    mu_init = mean(y_vec)
    var_init = var(y_vec .- mu_init; corrected=false)
    d0 = fix_delta === nothing ? T(1.5) : T(fix_delta)
    g0 = fix_gamma === nothing ? T(0.0) : T(fix_gamma)
    k0 = T(_aparch_kappa(g0, d0))
    omega_init = (var_init^(d0 / 2)) * T(0.05)
    # Scale alpha_init by 1/(q * max(k0, 1)) so DGE persistence < 1 for all p, q, fix_delta, fix_gamma
    alpha_init_val = T(0.05) / (q * max(k0, one(T)))
    init = vcat(mu_init, log(omega_init), log.(fill(alpha_init_val, q)))
    fix_gamma === nothing && (init = vcat(init, fill(T(0.0), q)))   # atanh(0)=0
    init = vcat(init, log.(fill(T(0.85) / p, p)))
    fix_delta === nothing && (init = vcat(init, log(d0)))
    params_init = _sanitize_init_params(Vector{T}(init))

    nm_iters = max_iter >= 1500 ? max(4000, 2 * max_iter) : max_iter
    obj = params -> _aparch_negloglik(params, y_vec, lay)
    result1 = _minimize_unconstrained(obj, params_init; method=:nelder_mead, iterations=nm_iters)
    result = _minimize_unconstrained(obj, result1.minimizer; method=:lbfgs, iterations=max_iter, g_tol=default_abstol(T))

    if isfinite(result.minimum) && result.minimum <= result1.minimum
        params_opt = result.minimizer
        negll = result.minimum
        converged = result.converged
        iters = result.iterations
    else
        params_opt = result1.minimizer
        negll = result1.minimum
        converged = result1.converged
        iters = result1.iterations
    end

    mu, omega, alpha, gamma, beta, delta = _aparch_unpack(params_opt, lay)
    alpha = Vector{T}(alpha); gamma = Vector{T}(gamma); beta = Vector{T}(beta)
    pers = sum(beta) + sum(alpha[i] * T(_aparch_kappa(gamma[i], delta)) for i in 1:q)
    if !isfinite(negll) || negll >= T(1e9) || !isfinite(pers) || pers >= one(T)
        converged = false
    end

    resid = y_vec .- mu
    h, s = _aparch_filter(omega, alpha, gamma, beta, delta, resid)
    h = Vector{T}(h); s = Vector{T}(s)
    z = resid ./ sqrt.(h)

    loglik = -negll
    n_params = length(params_opt)
    aic_val, bic_val = _compute_aic_bic(loglik, n_params, n)

    TC = _vol_cov_eltype(T)
    y_cov = TC === T ? y_vec : TC.(y_vec)
    p_cov = TC === T ? params_opt : TC.(params_opt)
    obj_cov = TC === T ? obj : (params -> _aparch_negloglik(params, y_cov, lay))
    param_vcov = try
        H = _numerical_hessian(obj_cov, p_cov)
        S = ForwardDiff.jacobian(θ -> _aparch_loglik_contribs(θ, y_cov, lay), p_cov)
        Matrix{T}(_qmle_sandwich_cov(H, S))
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        fill(T(NaN), n_params, n_params)
    end

    converged || _warn_nonconvergence("estimate_aparch", iters, max_iter; metric=loglik)

    APARCHModel{T}(y_vec, p, q, T(mu), T(omega), alpha, gamma, beta, T(delta),
                   s, h, z, resid, fill(T(mu), n), loglik, aic_val, bic_val,
                   fix_delta !== nothing, fix_gamma !== nothing, n_params,
                   method, converged, iters, param_vcov, dts)
end

estimate_aparch(y::AbstractVector, p::Int=1, q::Int=1; kwargs...) = estimate_aparch(Float64.(y), p, q; kwargs...)

function StatsAPI.vcov(m::APARCHModel{T}; cov_type::Symbol=:robust) where {T}
    TC = _vol_cov_eltype(T)
    y_cov = TC === T ? m.y : TC.(m.y)
    lay = _APARCHLayout(m.q, m.p,
        m.fixed_delta ? Float64(m.delta) : nothing,
        m.fixed_gamma ? Float64(m.gamma[1]) : nothing)
    ncoef = 3 + 2m.q + m.p
    _volatility_delta_vcov(m, ncoef, cov_type,
        free -> _aparch_coef_from_free(free, lay),
        () -> _aparch_reconstruct_free(m, lay),
        free -> _aparch_negloglik(free, y_cov, lay),
        free -> _aparch_loglik_contribs(free, y_cov, lay))
end

function StatsAPI.stderror(m::APARCHModel{T}; cov_type::Symbol=:robust) where {T}
    V = StatsAPI.vcov(m; cov_type=cov_type)
    return _vol_diag_se(V)
end

function _aparch_reconstruct_free(m::APARCHModel{T}, lay::_APARCHLayout) where {T}
    lo = sqrt(floatmin(T))
    v = T[m.mu, log(max(m.omega, lo))]
    append!(v, log.(max.(m.alpha, lo)))
    lay.fix_gamma === nothing && append!(v, atanh.(clamp.(m.gamma, -(one(T) - eps(T)), one(T) - eps(T))))
    append!(v, log.(max.(m.beta, lo)))
    lay.fix_delta === nothing && push!(v, log(max(m.delta, lo)))
    v
end
