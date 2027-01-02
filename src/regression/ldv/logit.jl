# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Binary logistic regression estimated via iteratively reweighted least squares (IRLS).
"""


# =============================================================================
# Deviance Residuals
# =============================================================================

"""
    _deviance_residuals(y, mu) -> Vector{T}

Compute deviance residuals for a binary response model.

    d_i = sign(y_i - mu_i) * sqrt(2 * |y_i * log(mu_i / y_i) + (1 - y_i) * log((1 - mu_i) / (1 - y_i))|)

For y_i = 0: d_i = -sqrt(2 * |log(1 - mu_i)|)
For y_i = 1: d_i = +sqrt(2 * |log(mu_i)|)
"""
function _deviance_residuals(y::Vector{T}, mu::Vector{T}) where {T<:AbstractFloat}
    n = length(y)
    d = Vector{T}(undef, n)
    @inbounds for i in 1:n
        mu_i = clamp(mu[i], T(1e-15), one(T) - T(1e-15))
        if y[i] == one(T)
            # d_i = sqrt(2 * (-log(mu_i)))
            d[i] = sqrt(2 * (-log(mu_i)))
        elseif y[i] == zero(T)
            # d_i = -sqrt(2 * (-log(1 - mu_i)))
            d[i] = -sqrt(2 * (-log(one(T) - mu_i)))
        else
            # General case (shouldn't occur for strict 0/1)
            term1 = y[i] > zero(T) ? y[i] * log(mu_i / y[i]) : zero(T)
            term2 = (one(T) - y[i]) > zero(T) ? (one(T) - y[i]) * log((one(T) - mu_i) / (one(T) - y[i])) : zero(T)
            d[i] = sign(y[i] - mu_i) * sqrt(abs(2 * (term1 + term2)))
        end
    end
    d
end

@inline function _logit_loglik_eta(y::Vector{T}, eta::Vector{T}) where {T<:AbstractFloat}
    ll = zero(T)
    @inbounds for i in eachindex(y)
        e = eta[i]
        # y*eta - log(1 + exp(eta)), overflow-free for all finite eta
        l1pe = e > zero(T) ? e + log1p(exp(-e)) : log1p(exp(e))
        ll += y[i] * e - l1pe
    end
    ll
end

@inline function _logit_mu_w!(mu::Vector{T}, w::Vector{T}, eta::Vector{T}) where {T<:AbstractFloat}
    @inbounds for i in eachindex(eta)
        e = eta[i]
        p = if e >= zero(T)
            one(T) / (one(T) + exp(-e))
        else
            ee = exp(e)
            ee / (one(T) + ee)
        end
        p_clamped = clamp(p, T(1e-15), one(T) - T(1e-15))
        mu[i] = p_clamped
        w[i] = max(p_clamped * (one(T) - p_clamped), T(1e-12))
    end
    nothing
end

# =============================================================================
# IRLS for Logit
# =============================================================================

"""
    _irls_logit(y, X; max_iter=100, tol=default_abstol(T)) -> (beta, mu, w, loglik, converged, iterations)

Safeguarded iteratively reweighted least squares (Fisher scoring with backtracking
step-halving line search) for logistic regression. Always synchronizes `(mu, w, loglik)`
with the final `beta` upon exit.
"""
function _irls_logit(y::Vector{T}, X::Matrix{T};
                     max_iter::Int=100, tol::Real=default_abstol(T)) where {T<:AbstractFloat}
    n, k = size(X)
    tol_T = T(tol)

    beta = zeros(T, k)
    eta = zeros(T, n)
    mu = Vector{T}(undef, n)
    w = Vector{T}(undef, n)
    loglik_cur = _logit_loglik_eta(y, eta)
    converged = false
    iter = 0

    for it in 1:max_iter
        iter = it
        _logit_mu_w!(mu, w, eta)

        # Canonical-link Fisher scoring / Newton step: delta = (X'WX)^{-1} X'(y - mu)
        XtWX = Matrix{T}(Symmetric((X .* w)' * X))
        grad = X' * (y .- mu)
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
            ll_try = _logit_loglik_eta(y, eta_try)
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
            # Step could not improve LL further; converged if score is negligible
            if maximum(abs, grad) <= T(1e-5) * max(one(T), T(n))
                converged = true
            end
            break
        end
    end

    # Synchronize mu, w, loglik at the final beta (both on convergence and max_iter)
    mul!(eta, X, beta)
    _logit_mu_w!(mu, w, eta)
    loglik_final = _logit_loglik_eta(y, eta)

    (beta, mu, w, loglik_final, converged, iter)
end

# =============================================================================
# Separation Detection
# =============================================================================

"""
    _detect_separation(y, eta, mu, beta) -> Bool

Heuristic detection of complete or quasi-complete separation in a fitted binary
response model (Albert & Anderson 1984). Flags when (a) the fitted linear predictor
perfectly or quasi-perfectly separates `y == 0` from `y == 1` without overlap,
(b) coefficients have diverged (`max |β| > 50`), or (c) fitted probabilities are
pinned to the 0/1 boundary alongside large diverging coefficients (`max |β| > 15`).
Avoids false positives on well-identified strong-signal models with normal tail points.
"""
function _detect_separation(y::Vector{T}, eta::Vector{T}, mu::Vector{T},
                            beta::Vector{T}) where {T<:AbstractFloat}
    is1 = y .== one(T)
    (all(is1) || !any(is1)) && return true
    eta1 = view(eta, is1)
    eta0 = view(eta, .!is1)
    # (a) complete / boundary quasi-complete separation of linear predictor
    (maximum(eta0) <= minimum(eta1) + T(1e-8) || maximum(eta1) <= minimum(eta0) + T(1e-8)) && return true
    maxb = maximum(abs, beta)
    # (b) diverging coefficients
    maxb > T(50) && return true
    # (c) boundary-pinned probabilities accompanied by diverging coefficient(s)
    (maxb > T(15) && any(m -> m <= T(1e-8) || m >= one(T) - T(1e-8), mu)) && return true
    false
end

# =============================================================================
# Logit Estimation
# =============================================================================

"""
    estimate_logit(y, X; cov_type=:ols, varnames=nothing, clusters=nothing,
                   max_iter=100, tol=default_abstol(T), depvar="y") -> LogitModel{T}

Estimate a binary logistic regression model via maximum likelihood (IRLS/Fisher scoring).

# Algorithm
Uses iteratively reweighted least squares with the canonical logit link
mu = 1/(1+exp(-X*beta)). Converges when the change in log-likelihood is below
`tol * (|loglik| + 1)`.

# Arguments
- `y::AbstractVector{T}` — binary dependent variable (0/1), n x 1
- `X::AbstractMatrix{T}` — regressor matrix (n x k), should include a constant column

# Keyword Arguments
- `cov_type::Symbol=:ols` — covariance estimator: `:ols` or `:mle` (information matrix), `:hc0`, `:hc1`, `:hc2`, `:hc3`, `:cluster`
- `varnames::Union{Nothing,Vector{String}}=nothing` — coefficient names (auto-generated if nothing)
- `clusters::Union{Nothing,AbstractVector}=nothing` — cluster assignments (required for `:cluster`)
- `max_iter::Int=100` — maximum IRLS iterations
- `tol::Real=default_abstol(T)` — convergence tolerance
- `collinearity::Symbol=:omit` — rank-deficiency handling (`:omit` to drop collinear columns or `:error` to throw `SingularSystemError`)
- `depvar::String="y"` — dependent variable name

# Returns
`LogitModel{T}` with estimated coefficients, McFadden pseudo-R-squared, deviance residuals.

# Examples
```julia
using MacroEconometricModels, Random
rng = Xoshiro(42)
n = 500
X = hcat(ones(n), randn(rng, n, 2))
beta_true = [0.0, 1.5, -1.0]
p = 1 ./ (1 .+ exp.(-X * beta_true))
y = Float64.(rand(rng, n) .< p)
m = estimate_logit(y, X; varnames=["const", "x1", "x2"])
report(m)
```

# References
- McCullagh, P. & Nelder, J. A. (1989). *Generalized Linear Models*. Chapman & Hall.
- Agresti, A. (2002). *Categorical Data Analysis*. 2nd ed. Wiley.
"""
function estimate_logit(y::AbstractVector{T}, X::AbstractMatrix{T};
                        cov_type::Symbol=:ols,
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
        throw(ArgumentError("y must be binary (0/1) for logit estimation"))

    cov_type in (:ols, :mle, :hc0, :hc1, :hc2, :hc3, :cluster) ||
        throw(ArgumentError("cov_type must be :ols, :mle, :hc0, :hc1, :hc2, :hc3, or :cluster; got :$cov_type"))

    if cov_type == :cluster
        clusters === nothing && throw(ArgumentError("clusters required for :cluster cov_type"))
        length(clusters) == n || throw(ArgumentError("clusters must have length $n"))
    end

    # ---- Variable names ----
    vn = something(varnames, ["x$i" for i in 1:k])
    length(vn) == k || throw(ArgumentError("varnames must have length $k"))

    Xm = Matrix{T}(X)
    keep_mask, omitted_names, cond_est = _resolve_collinearity(Xm, vn, collinearity;
                                                               caller="estimate_logit")
    keep_idx = findall(keep_mask)
    k_eff = length(keep_idx)
    k_eff == 0 && throw(SingularSystemError(
        "estimate_logit: all regressor columns are zero or linearly dependent.";
        cond=cond_est, collinear_vars=omitted_names))
    X_fit = k_eff == k ? Xm : Xm[:, keep_idx]

    # ---- IRLS estimation ----
    beta_fit, mu, w, loglik_val, converged, iterations = _irls_logit(yv, X_fit;
                                                                      max_iter=max_iter, tol=T(tol))
    converged || _warn_nonconvergence("estimate_logit", iterations, max_iter)

    # ---- Separation check (Albert & Anderson 1984) ----
    if _detect_separation(yv, X_fit * beta_fit, mu, beta_fit)
        converged = false
        @warn "perfect (quasi-)separation detected in logit estimation; the MLE does not exist or lies on the boundary — coefficients and standard errors are unreliable"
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
    W = Diagonal(w)
    XtWX = X_fit' * W * X_fit
    info_inv = robust_inv(XtWX)

    vcov_fit = if cov_type === :ols || cov_type === :mle
        info_inv
    else
        # Sandwich: V = info_inv * S * info_inv
        # where S uses score residuals (y - mu) as the "residuals".
        # HC2/HC3 leverage needs the IRLS working weights: h_ii = w_i x_i'(X'WX)^{-1}x_i.
        score_resid = yv .- mu
        _reg_vcov(X_fit, score_resid, cov_type, info_inv; clusters=clusters, weights=w)
    end

    beta = zeros(T, k)
    beta[keep_idx] .= beta_fit
    vcov_mat = zeros(T, k, k)
    vcov_mat[keep_idx, keep_idx] .= vcov_fit

    # ---- Deviance residuals ----
    dev_resid = _deviance_residuals(yv, mu)

    LogitModel{T}(
        yv, Xm, beta, vcov_mat,
        dev_resid, mu,
        loglik_val, loglik_null, pseudo_r2,
        aic_val, bic_val,
        vn, converged, iterations, cov_type, depvar
    )
end

# Float fallback
function estimate_logit(y::AbstractVector, X::AbstractMatrix; kwargs...)
    estimate_logit(Float64.(y), Float64.(X); kwargs...)
end
