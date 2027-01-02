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
    estimate_probit(y, X; cov_type=:ols, info_type=:eim, varnames=nothing, clusters=nothing,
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
- `cov_type::Symbol=:ols` — covariance estimator: `:ols` or `:mle` (information matrix), `:hc0`, `:hc1`, `:hc2`, `:hc3`, `:cluster`
- `info_type::Symbol=:eim` — information matrix bread: `:eim` (expected Fisher information `X' diag(φ²/(Φ(1-Φ))) X`, default) or `:oim` (observed information `-H = X' diag(s_i(s_i + η_i)) X`)
- `varnames::Union{Nothing,Vector{String}}=nothing` — coefficient names (auto-generated if nothing)
- `clusters::Union{Nothing,AbstractVector}=nothing` — cluster assignments (required for `:cluster`)
- `max_iter::Int=100` — maximum IRLS iterations
- `tol::Real=default_abstol(T)` — convergence tolerance
- `collinearity::Symbol=:omit` — rank-deficiency handling (`:omit` to drop collinear columns or `:error` to throw `SingularSystemError`)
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
                         info_type::Symbol=:eim,
                         varnames::Union{Nothing,Vector{String}}=nothing,
                         clusters::Union{Nothing,AbstractVector}=nothing,
                         max_iter::Int=100,
                         tol::Real=default_abstol(T),
                         collinearity::Symbol=:omit,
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

    cov_type in (:ols, :mle, :hc0, :hc1, :hc2, :hc3, :cluster) ||
        throw(ArgumentError("cov_type must be :ols, :mle, :hc0, :hc1, :hc2, :hc3, or :cluster; got :$cov_type"))
    info_type in (:eim, :oim) ||
        throw(ArgumentError("info_type must be :eim or :oim; got :$info_type"))

    if cov_type == :cluster
        clusters === nothing && throw(ArgumentError("clusters required for :cluster cov_type"))
        length(clusters) == n || throw(ArgumentError("clusters must have length $n"))
    end

    # ---- Variable names ----
    vn = something(varnames, ["x$i" for i in 1:k])
    length(vn) == k || throw(ArgumentError("varnames must have length $k"))

    Xm = Matrix{T}(X)
    keep_mask, omitted_names, cond_est = _resolve_collinearity(Xm, vn, collinearity;
                                                               caller="estimate_probit")
    keep_idx = findall(keep_mask)
    k_eff = length(keep_idx)
    k_eff == 0 && throw(SingularSystemError(
        "estimate_probit: all regressor columns are zero or linearly dependent.";
        cond=cond_est, collinear_vars=omitted_names))
    X_fit = k_eff == k ? Xm : Xm[:, keep_idx]

    # ---- IRLS estimation ----
    beta_fit, mu, w, loglik_val, converged, iterations = _irls_probit(yv, X_fit;
                                                                       max_iter=max_iter, tol=T(tol))
    converged || _warn_nonconvergence("estimate_probit", iterations, max_iter)

    # ---- Separation check (Albert & Anderson 1984) ----
    if _detect_separation(yv, X_fit * beta_fit, mu, beta_fit)
        converged = false
        @warn "perfect (quasi-)separation detected in probit estimation; the MLE does not exist or lies on the boundary — coefficients and standard errors are unreliable"
    end

    # ---- Null model log-likelihood ----
    p_bar = mean(yv)
    p_bar = clamp(p_bar, T(1e-10), one(T) - T(1e-10))
    loglik_null = T(n) * (p_bar * log(p_bar) + (one(T) - p_bar) * log(one(T) - p_bar))

    # ---- McFadden pseudo R-squared ----
    pseudo_r2 = one(T) - loglik_val / loglik_null

    # ---- AIC / BIC ----
    aic_val = -2 * loglik_val + 2 * T(k_eff)
    bic_val = -2 * loglik_val + log(T(n)) * T(k_eff)

    # ---- Covariance matrix ----
    is_mle_cov = (cov_type === :ols || cov_type === :mle)
    eta_hat = X_fit * beta_fit
    score_resid = if !is_mle_cov || info_type === :oim
        dist = Normal(zero(T), one(T))
        sr = similar(mu)
        @inbounds for i in 1:n
            ei = eta_hat[i]
            lp = T(logpdf(dist, ei))
            sr[i] = yv[i] == one(T) ? exp(lp - T(logcdf(dist, ei))) :
                                      -exp(lp - T(logccdf(dist, ei)))
        end
        sr
    else
        nothing
    end

    w_info = if info_type === :eim
        w
    else
        # Observed information weights: -ℓ_i''(η_i) = s_i * (s_i + η_i) > 0, with
        # cancellation-free asymptotic tail expansion 1 - 1/η² + 3/η⁴ for |η| > 20.
        wo = Vector{T}(undef, n)
        @inbounds for i in 1:n
            ei = eta_hat[i]
            si = score_resid[i]
            if (yv[i] == one(T) && ei < T(-20)) || (yv[i] == zero(T) && ei > T(20))
                inv_e2 = one(T) / (ei * ei)
                wo[i] = one(T) - inv_e2 + T(3) * inv_e2 * inv_e2
            else
                wo[i] = max(si * (si + ei), T(1e-12))
            end
        end
        wo
    end

    XtWX = X_fit' * Diagonal(w_info) * X_fit
    info_inv = robust_inv(XtWX)

    vcov_fit = if is_mle_cov
        info_inv
    else
        # Sandwich: V = info_inv * S * info_inv using the probit score residual s_i.
        # HC2/HC3 leverage uses the active information weights: h_ii = w_i x_i'(X'WX)^{-1}x_i.
        _reg_vcov(X_fit, score_resid, cov_type, info_inv; clusters=clusters, weights=w_info)
    end

    beta = zeros(T, k)
    beta[keep_idx] .= beta_fit
    vcov_mat = zeros(T, k, k)
    vcov_mat[keep_idx, keep_idx] .= vcov_fit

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
