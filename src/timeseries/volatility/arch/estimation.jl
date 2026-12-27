# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
ARCH(q) estimation via MLE (Engle 1982).

Shared helpers for volatility model estimation are defined here and
reused by GARCH, EGARCH, GJR-GARCH, and SV modules.
"""


# =============================================================================
# Shared Helpers
# =============================================================================

"""Reject constant or zero-variance series for volatility estimation."""
function _validate_nonconstant_volatility_series(y::AbstractVector, name::AbstractString="y")
    isempty(y) && return nothing
    y1 = y[1]
    all(==(y1), y) && throw(ArgumentError(
        "$name is constant (zero variance); volatility models require strictly positive return variance."))
    T = float(real(eltype(y)))
    v = var(y; corrected=false)
    (!isfinite(v) || v <= floatmin(T)) && throw(ArgumentError(
        "$name has zero or non-finite variance (var=$v); volatility models require strictly positive return variance."))
    return nothing
end

"""Promote sub-Float64 volatility precision to Float64 for numerical Hessians and score Jacobians."""
@inline _vol_cov_eltype(::Type{T}) where {T<:AbstractFloat} = sizeof(T) < sizeof(Float64) ? Float64 : T

"""Convert covariance diagonal to standard errors, preserving PSD boundary zeros and returning NaN for negative or non-finite variances."""
@inline function _vol_diag_se(V::AbstractMatrix{T}) where {T<:AbstractFloat}
    return T[(isfinite(V[i, i]) && V[i, i] >= zero(T)) ? sqrt(V[i, i]) : T(NaN) for i in 1:size(V, 1)]
end

"""Validate inputs for volatility model estimation."""
function _validate_volatility_inputs(y::AbstractVector, p::Int, q::Int; dof::Int=2 + p + q)
    n = length(y)
    n < 20 && throw(ArgumentError("Need at least 20 observations for volatility models, got $n"))
    q < 1 && throw(ArgumentError("ARCH order q must be ≥ 1, got $q"))
    p < 0 && throw(ArgumentError("GARCH order p must be ≥ 0, got $p"))
    min_n = max(p, q) + dof
    n > min_n || throw(ArgumentError(
        "Need more than max(p,q) + dof = $min_n observations for orders (p=$p, q=$q), got n=$n"))
    _validate_nonconstant_volatility_series(y, "y")
end

"""Sanitize initial parameters for NelderMead: clamp to finite range, replace NaN."""
function _sanitize_init_params(params::Vector{T}) where {T}
    out = copy(params)
    @inbounds for i in eachindex(out)
        if !isfinite(out[i])
            out[i] = zero(T)
        else
            out[i] = clamp(out[i], T(-30), T(30))
        end
    end
    out
end

"""
    _volatility_negloglik(h, eps_sq, n)

Gaussian log-likelihood for conditional variance models:
ℓ = -n/2 log(2π) - 1/2 Σ[log(hₜ) + ε²ₜ/hₜ]

Returns negative log-likelihood (for minimization).
"""
function _volatility_negloglik(h::AbstractVector, eps_sq::AbstractVector, n::Int)
    T = promote_type(eltype(h), eltype(eps_sq))
    ll = -T(n) / 2 * log(T(2π))
    @inbounds for t in 1:n
        ll -= (log(h[t]) + eps_sq[t] / h[t]) / 2
    end
    -ll
end

"""
    _volatility_loglik_contribs(h, resid_sq) -> Vector

Per-observation Gaussian log-likelihood contributions
`ℓ_t = -0.5*(log(2π) + log(h_t) + resid_sq_t/h_t)`. Element type follows `h` so
`ForwardDiff.Dual`s propagate — used to build the QMLE score matrix `S = ∇_θ ℓ`.
"""
function _volatility_loglik_contribs(h, resid_sq)
    ll = similar(h)
    @inbounds for t in eachindex(h)
        ll[t] = -(log(oftype(h[t], 2π)) + log(h[t]) + resid_sq[t] / h[t]) / 2
    end
    ll
end

"""
    _hessian_cov_inv(H) -> Matrix

Spectral Moore–Penrose inverse of a numerical observed-information Hessian `H`
on its positive-curvature identified subspace (`λ > √ε · λ_max`). Matches
`inv(Symmetric(H))` on full-rank interior optima while projecting out flat
transformed-boundary or ridge nullspaces without amplifying finite-difference
noise or emitting near-singular `robust_inv` warnings.
"""
function _hessian_cov_inv(H::AbstractMatrix{T}) where {T<:Real}
    TF = float(T)
    n = size(H, 1)
    size(H, 2) == n || throw(DimensionMismatch("Hessian must be square, got $(size(H))"))
    all(isfinite, H) || return fill(TF(NaN), n, n)
    eig = eigen(Symmetric(Matrix{TF}(H)))
    lam_max = isempty(eig.values) ? zero(TF) : maximum(eig.values)
    if !(lam_max > zero(TF)) || !isfinite(lam_max)
        return fill(TF(NaN), n, n)
    end
    eig_tol = sqrt(eps(TF)) * lam_max
    inv_vals = TF[lam > eig_tol ? one(TF) / lam : zero(TF) for lam in eig.values]
    return Matrix{TF}(Symmetric(eig.vectors * Diagonal(inv_vals) * eig.vectors'))
end

"""
    _qmle_sandwich_cov(H, S) -> Matrix

Bollerslev–Wooldridge (1992) QMLE sandwich covariance in the optimization (transform)
parameterization: `V = H⁻¹ (S'S) H⁻¹`, where `H` is the observed-information Hessian of
the NEGATIVE log-likelihood (`A = -Σ∇²ℓ_t`) and `S` is the `n × k` matrix of per-obs
scores `s_t = ∇_θ ℓ_t` (so `B = Σ s_t s_t' = S'S`). Projects out flat transformed-boundary
nullspaces via `_hessian_cov_inv`.
"""
function _qmle_sandwich_cov(H, S)
    Hinv = _hessian_cov_inv(H)
    B = S' * S
    return Matrix{eltype(Hinv)}(Symmetric(Hinv * B * Hinv))
end

# =============================================================================
# ARCH Filter
# =============================================================================

"""
    _arch_filter(omega, alpha, eps_sq)

Compute ARCH conditional variances: h_t = ω + Σα_i ε²_{t-i}
"""
function _arch_filter(omega::T, alpha::Vector{T}, eps_sq::Vector{T}) where {T}
    n = length(eps_sq)
    q = length(alpha)
    h = Vector{T}(undef, n)
    backcast = mean(eps_sq)

    @inbounds for t in 1:n
        h[t] = omega
        for i in 1:q
            eps2_lag = t - i >= 1 ? eps_sq[t-i] : backcast
            h[t] += alpha[i] * eps2_lag
        end
        h[t] = max(h[t], eps(T))
    end
    h
end

# =============================================================================
# ARCH Negative Log-Likelihood
# =============================================================================

function _arch_negloglik(params::AbstractVector{S}, y::AbstractVector, q::Int) where {S<:Real}
    n = length(y)

    # Unpack: mu, log(omega), log(alpha_1), ..., log(alpha_q)
    mu = params[1]
    omega = exp(params[2])
    alpha = exp.(params[3:2+q])

    # Stationarity check
    sum(alpha) >= one(S) && return S(1e10)

    resid = y .- mu
    resid_sq = resid .^ 2
    h = _arch_filter(omega, alpha, resid_sq)

    _volatility_negloglik(h, resid_sq, n)
end

# =============================================================================
# ARCH Estimation
# =============================================================================

function _arch_loglik_contribs(params, y, q::Int)
    mu = params[1]
    omega = exp(params[2])
    alpha = exp.(params[3:2+q])
    eps = y .- mu
    eps_sq = eps .^ 2
    h = _arch_filter(omega, alpha, eps_sq)
    _volatility_loglik_contribs(h, eps_sq)
end

"""
    estimate_arch(y, q; method=:mle, max_iter=500) -> ARCHModel

Estimate an ARCH(``q``) model via Maximum Likelihood:

```math
\\sigma_t^2 = \\omega + \\sum_{i=1}^{q} \\alpha_i \\varepsilon_{t-i}^2.
```

Uses two-stage optimization: Nelder-Mead initialization followed by L-BFGS refinement.

# Arguments
- `y::AbstractVector`: Time series data vector.
- `q::Int`: ARCH lag order (``q \\ge 1``).

# Keyword Arguments
- `method::Symbol=:mle`: Estimation method (must be `:mle`).
- `max_iter::Int=500`: Maximum optimizer iterations (``\\ge 1``).
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Returns
- `ARCHModel{T}`: Estimated ARCH(``q``) model with conditional variances and diagnostics.

# Examples
```julia
y = randn(500)
model = estimate_arch(y, 1)
```
"""
function estimate_arch(y::AbstractVector{T}, q::Int; method::Symbol=:mle, max_iter::Int=500,
                       dates::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    method === :mle || throw(ArgumentError("estimate_arch: method must be :mle; got :$method"))
    _validate_data(y, "y")
    _validate_volatility_inputs(y, 0, q; dof=2 + q)
    max_iter >= 1 || throw(ArgumentError("max_iter must be >= 1, got $max_iter"))
    y_vec = Vector{T}(y)
    n = length(y_vec)
    dts = _coerce_model_dates(dates; len=n)

    # Initial parameters (log-transformed for positivity)
    mu_init = mean(y_vec)
    eps_init = y_vec .- mu_init
    var_init = var(eps_init; corrected=false)
    omega_init = var_init * T(0.05)
    alpha_init = fill(T(0.9) / q, q)

    params_init = _sanitize_init_params(vcat(mu_init, log(omega_init), log.(alpha_init)))

    # Stage 1: NelderMead
    nm_iters = max_iter >= 500 ? 2 * max_iter : max_iter
    obj = p -> _arch_negloglik(p, y_vec, q)
    result1 = _minimize_unconstrained(obj, params_init; method=:nelder_mead, iterations=nm_iters)

    # Stage 2: LBFGS refinement (single-pass ForwardDiff + DiffResults)
    result = _minimize_unconstrained(obj, result1.minimizer; method=:lbfgs, iterations=max_iter, g_tol=default_abstol(T))

    # Pick the strictly better stage and guard against flat-penalty non-convergence
    if isfinite(result.minimum) && result.minimum <= result1.minimum
        params_opt = result.minimizer
        negll = result.minimum
        converged = result.converged
        iterations = result.iterations
    else
        params_opt = result1.minimizer
        negll = result1.minimum
        converged = result1.converged
        iterations = result1.iterations
    end
    if !isfinite(negll) || negll >= T(1e9)
        converged = false
    end

    mu = params_opt[1]
    omega = exp(params_opt[2])
    alpha = exp.(params_opt[3:2+q])

    resid = y_vec .- mu
    resid_sq = resid .^ 2
    h = _arch_filter(omega, alpha, resid_sq)
    z = resid ./ sqrt.(h)

    loglik = -negll
    k = 2 + q  # mu + omega + q alphas
    aic_val, bic_val = _compute_aic_bic(loglik, k, n)

    converged || _warn_nonconvergence("estimate_arch", iterations, max_iter; metric=loglik)

    ARCHModel(y_vec, q, mu, omega, alpha, h, z, resid, fill(mu, n), loglik,
              aic_val, bic_val, method, converged, iterations, dts)
end

estimate_arch(y::AbstractVector, q::Int; kwargs...) = estimate_arch(Float64.(y), q; kwargs...)

# =============================================================================
# Standard Errors for ARCH
# =============================================================================

"""
    StatsAPI.vcov(m::ARCHModel{T}; cov_type=:robust) -> Matrix{T}

Full delta-method variance-covariance matrix matching `coef(m) = [μ, ω, α₁, …, αq]`.
`cov_type`: `:robust` (default, Bollerslev–Wooldridge QMLE sandwich) or `:hessian`
(inverse observed information).
"""
function StatsAPI.vcov(m::ARCHModel{T}; cov_type::Symbol=:robust) where {T}
    q = m.q
    k = 2 + q
    cov_type in (:robust, :hessian) ||
        throw(ArgumentError("cov_type must be :robust or :hessian, got :$cov_type"))

    TC = _vol_cov_eltype(T)
    y_cov = TC === T ? m.y : TC.(m.y)
    params_opt = vcat(TC(m.mu), log(max(TC(m.omega), floatmin(TC))),
                      log.(max.(TC.(m.alpha), floatmin(TC))))
    obj = p -> _arch_negloglik(p, y_cov, q)
    C_opt = try
        H = _numerical_hessian(obj, params_opt)
        if cov_type === :robust
            S = ForwardDiff.jacobian(θ -> _arch_loglik_contribs(θ, y_cov, q), params_opt)
            _qmle_sandwich_cov(H, S)
        else
            _hessian_cov_inv(H)
        end
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        return fill(T(NaN), k, k)
    end

    jac = vcat(one(TC), TC(m.omega), TC.(m.alpha))
    V = (jac .* C_opt) .* jac'
    return Matrix{T}(Symmetric(TC(0.5) .* (V .+ V')))
end

"""
    StatsAPI.stderror(m::ARCHModel{T}; cov_type=:robust) -> Vector{T}

Standard errors for ARCH model matching `coef(m)` = [μ, ω, α₁, ..., αq].
`cov_type`: `:robust` (default, Bollerslev–Wooldridge QMLE sandwich) or `:hessian`.
"""
function StatsAPI.stderror(m::ARCHModel{T}; cov_type::Symbol=:robust) where {T}
    V = StatsAPI.vcov(m; cov_type=cov_type)
    return _vol_diag_se(V)
end
