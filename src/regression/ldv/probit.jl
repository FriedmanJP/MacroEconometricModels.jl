# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Binary probit regression estimated via iteratively reweighted least squares (IRLS).
"""


# =============================================================================
# IRLS for Probit
# =============================================================================

@inline function _probit_loglik_eta(y::Vector{T}, eta::Vector{T}, d) where {T<:AbstractFloat}
    ll = zero(T)
    @inbounds for i in eachindex(y)
        ll += y[i] == one(T) ? T(logcdf(d, eta[i])) : T(logccdf(d, eta[i]))
    end
    ll
end

@inline function _probit_mu_w_score!(mu::Vector{T}, w::Vector{T}, svec::Vector{T},
                                     y::Vector{T}, eta::Vector{T}, d) where {T<:AbstractFloat}
    @inbounds for i in eachindex(eta)
        ei = eta[i]
        lp = T(logpdf(d, ei))
        lc = T(logcdf(d, ei))
        lcc = T(logccdf(d, ei))
        mu[i] = clamp(T(cdf(d, ei)), T(1e-15), one(T) - T(1e-15))
        # Tail-stable Mills ratios: λ1 = φ/Φ, λ0 = φ/(1-Φ); w = λ1 * λ0 = φ²/(Φ(1-Φ))
        lam1 = exp(lp - lc)
        lam0 = exp(lp - lcc)
        svec[i] = y[i] == one(T) ? lam1 : -lam0
        wi = lam1 * lam0
        w[i] = isfinite(wi) ? max(wi, T(1e-12)) : T(1e-12)
    end
    nothing
end

"""
    _irls_probit(y, X; max_iter=100, tol=default_abstol(T)) -> (beta, mu, w, loglik, converged, iterations)

Safeguarded iteratively reweighted least squares (Fisher scoring with backtracking
step-halving line search and log-space Mills-ratio scoring) for probit regression.
Always synchronizes `(mu, w, loglik)` with the final `beta` upon exit.
"""
function _irls_probit(y::Vector{T}, X::Matrix{T};
                      max_iter::Int=100, tol::Real=default_abstol(T)) where {T<:AbstractFloat}
    n, k = size(X)
    tol_T = T(tol)
    d = Normal(zero(T), one(T))

    beta = zeros(T, k)
    eta = zeros(T, n)
    mu = Vector{T}(undef, n)
    w = Vector{T}(undef, n)
    svec = Vector{T}(undef, n)
    loglik_cur = _probit_loglik_eta(y, eta, d)
    converged = false
    iter = 0

    for it in 1:max_iter
        iter = it
        _probit_mu_w_score!(mu, w, svec, y, eta, d)

        # Fisher scoring step: delta = (X'WX)^{-1} X' s_score
        XtWX = Matrix{T}(Symmetric((X .* w)' * X))
        grad = X' * svec
        delta = Matrix{T}(robust_inv(Hermitian(XtWX))) * grad

        # Backtracking step-halving line search for monotone log-likelihood ascent
        s = one(T)
        beta_try = similar(beta)
        eta_try = similar(eta)
        ll_try = T(-Inf)
        accepted = false
        for _ in 1:25
            @. beta_try = beta + s * delta
            mul!(eta_try, X, beta_try)
            ll_try = _probit_loglik_eta(y, eta_try, d)
            if isfinite(ll_try) && ll_try >= loglik_cur - T(1e-12) * (abs(loglik_cur) + one(T))
                accepted = true
                break
            end
            s *= T(0.5)
        end

        if accepted
            ll_diff = abs(ll_try - loglik_cur)
            beta .= beta_try
            eta .= eta_try
            if ll_diff < tol_T * (abs(loglik_cur) + one(T))
                loglik_cur = ll_try
                converged = true
                break
            end
            loglik_cur = ll_try
        else
            if maximum(abs, grad) <= T(1e-5) * max(one(T), T(n))
                converged = true
            end
            break
        end
    end

    # Synchronize mu, w, loglik at the final beta (both on convergence and max_iter)
    mul!(eta, X, beta)
    _probit_mu_w_score!(mu, w, svec, y, eta, d)
    loglik_final = _probit_loglik_eta(y, eta, d)

    (beta, mu, w, loglik_final, converged, iter)
end

# =============================================================================
# Probit Estimation
# =============================================================================

"""
    estimate_probit(y, X; cov_type=:ols, varnames=nothing, clusters=nothing,
                    max_iter=100, tol=default_abstol(T), depvar="y") -> ProbitModel{T}

Estimate a binary probit regression model via maximum likelihood (IRLS/Fisher scoring).

# Algorithm
Uses iteratively reweighted least squares with the probit link
mu = Phi(X*beta), where Phi is the standard normal CDF. Converges when the change
in log-likelihood is below `tol * (|loglik| + 1)`.

# Arguments
- `y::AbstractVector{T}` — binary dependent variable (0/1), n x 1
- `X::AbstractMatrix{T}` — regressor matrix (n x k), should include a constant column

# Keyword Arguments
- `cov_type::Symbol=:ols` — covariance estimator: `:ols` (information matrix), `:hc0`, `:hc1`, `:hc2`, `:hc3`, `:cluster`
- `varnames::Union{Nothing,Vector{String}}=nothing` — coefficient names (auto-generated if nothing)
- `clusters::Union{Nothing,AbstractVector}=nothing` — cluster assignments (required for `:cluster`)
- `max_iter::Int=100` — maximum IRLS iterations
- `tol::Real=default_abstol(T)` — convergence tolerance
- `depvar::String="y"` — dependent variable name

# Returns
`ProbitModel{T}` with estimated coefficients, McFadden pseudo-R-squared, deviance residuals.

# Examples
```julia
using MacroEconometricModels, Random
rng = Xoshiro(42)
n = 500
X = hcat(ones(n), randn(rng, n, 2))
beta_true = [0.0, 1.0, -0.8]
using Distributions
p = cdf.(Normal(), X * beta_true)
y = Float64.(rand(rng, n) .< p)
m = estimate_probit(y, X; varnames=["const", "x1", "x2"])
report(m)
```

# References
- Wooldridge, J. M. (2010). *Econometric Analysis of Cross Section and Panel Data*. 2nd ed. MIT Press, ch. 15.
- Cameron, A. C. & Trivedi, P. K. (2005). *Microeconometrics*. Cambridge University Press, ch. 14.
"""
function estimate_probit(y::AbstractVector{T}, X::AbstractMatrix{T};
                         cov_type::Symbol=:ols,
                         varnames::Union{Nothing,Vector{String}}=nothing,
                         clusters::Union{Nothing,AbstractVector}=nothing,
                         max_iter::Int=100,
                         tol::Real=default_abstol(T),
                         depvar::String="y") where {T<:AbstractFloat}
    # ---- Input validation ----
    _validate_data(y, "y")
    _validate_data(X, "X")

    n = length(y)
    k = size(X, 2)
    size(X, 1) == n || throw(ArgumentError("X must have $n rows (got $(size(X, 1)))"))
    n > k || throw(ArgumentError("Need n > k (n=$n, k=$k)"))

    # Check binary response
    yv = Vector{T}(y)
    all(yi -> yi == zero(T) || yi == one(T), yv) ||
        throw(ArgumentError("y must be binary (0/1) for probit estimation"))

    cov_type in (:ols, :hc0, :hc1, :hc2, :hc3, :cluster) ||
        throw(ArgumentError("cov_type must be :ols, :hc0, :hc1, :hc2, :hc3, or :cluster; got :$cov_type"))

    if cov_type == :cluster
        clusters === nothing && throw(ArgumentError("clusters required for :cluster cov_type"))
        length(clusters) == n || throw(ArgumentError("clusters must have length $n"))
    end

    # ---- Variable names ----
    vn = something(varnames, ["x$i" for i in 1:k])
    length(vn) == k || throw(ArgumentError("varnames must have length $k"))

    Xm = Matrix{T}(X)

    # ---- IRLS estimation ----
    beta, mu, w, loglik_val, converged, iterations = _irls_probit(yv, Xm;
                                                                    max_iter=max_iter, tol=T(tol))
    converged || _warn_nonconvergence("estimate_probit", iterations, max_iter)

    # ---- Separation check (Albert & Anderson 1984) ----
    if _detect_separation(yv, Xm * beta, mu, beta)
        @warn "perfect (quasi-)separation detected in probit estimation; the MLE does not exist or lies on the boundary — coefficients and standard errors are unreliable"
    end

    # ---- Null model log-likelihood ----
    p_bar = mean(yv)
    p_bar = clamp(p_bar, T(1e-10), one(T) - T(1e-10))
    loglik_null = T(n) * (p_bar * log(p_bar) + (one(T) - p_bar) * log(one(T) - p_bar))

    # ---- McFadden pseudo R-squared ----
    pseudo_r2 = one(T) - loglik_val / loglik_null

    # ---- AIC / BIC ----
    aic_val = -2 * loglik_val + 2 * T(k)
    bic_val = -2 * loglik_val + log(T(n)) * T(k)

    # ---- Covariance matrix ----
    W = Diagonal(w)
    XtWX = Xm' * W * Xm
    info_inv = robust_inv(XtWX)

    if cov_type == :ols
        vcov_mat = info_inv
    else
        # Sandwich: V = info_inv * S * info_inv. The meat must use the probit SCORE residual
        # s_i = φ(η_i)(y_i−μ_i)/(μ_i(1−μ_i)), NOT the raw residual (y−μ). Logit's score residual
        # reduces to y−μ, but probit's does not — the raw residual made every robust/cluster
        # probit SE wrong (audit M-02 / #113). Match the IRLS clamps so extreme indices are safe.
        dist = Normal(zero(T), one(T))
        eta_hat = Xm * beta
        score_resid = similar(mu)
        @inbounds for i in 1:n
            ei = eta_hat[i]
            lp = T(logpdf(dist, ei))
            score_resid[i] = yv[i] == one(T) ? exp(lp - T(logcdf(dist, ei))) :
                                               -exp(lp - T(logccdf(dist, ei)))
        end
        # HC2/HC3 leverage needs the Fisher-scoring weights: h_ii = w_i x_i'(X'WX)^{-1}x_i.
        vcov_mat = _reg_vcov(Xm, score_resid, cov_type, info_inv; clusters=clusters, weights=w)
    end

    # ---- Deviance residuals (same formula as logit) ----
    dev_resid = _deviance_residuals(yv, mu)

    ProbitModel{T}(
        yv, Xm, beta, vcov_mat,
        dev_resid, mu,
        loglik_val, loglik_null, pseudo_r2,
        aic_val, bic_val,
        vn, converged, iterations, cov_type, depvar
    )
end

# Float fallback
function estimate_probit(y::AbstractVector, X::AbstractMatrix; kwargs...)
    estimate_probit(Float64.(y), Float64.(X); kwargs...)
end
