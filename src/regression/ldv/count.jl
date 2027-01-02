# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Count-data regression: Poisson and Negative-Binomial-2 (EV-19, #427).

Poisson is fit by iteratively reweighted least squares on the canonical log link and
reported by default with the Gourieroux–Monfort–Trognon (1984) pseudo-ML sandwich, which
is consistent for `β` whenever the conditional mean is correct — equidispersion is *not*
required. NegBin2 (Cameron & Trivedi 1986) adds the quadratic variance `μ + αμ²` and is fit
jointly in `(β, log α)`. `test_dispersion` implements the Cameron & Trivedi (1990) auxiliary
regression that discriminates between the two.

Zero-inflated and hurdle variants are out of scope; neither is stubbed here.
"""

import SpecialFunctions

# =============================================================================
# Types
# =============================================================================

"""
    PoissonModel{T} <: StatsAPI.RegressionModel

Poisson regression on the log link, `E[y | x] = exp(x'β + offset)`. See [`estimate_poisson`](@ref).

# Fields
- `y`, `X` — response and regressor matrix (include an intercept column in `X`).
- `beta::Vector{T}` — coefficients on the log-mean index.
- `vcov_mat::Matrix{T}` — coefficient covariance under `cov_type`.
- `residuals::Vector{T}` — deviance residuals (`sign(y-μ)·√dᵢ`), matching the `LogitModel`
  convention. Response residuals are `y - fitted`; Pearson residuals `(y-μ)/√μ`.
- `fitted::Vector{T}` — conditional means `μᵢ`.
- `offset::Union{Nothing,Vector{T}}` — log-exposure entering the index with coefficient 1.
- `loglik`, `loglik_null` — maximized and intercept-only log-likelihoods (both include the
  `-log(y!)` term, so they are comparable with R's `logLik(glm(..., family=poisson))`).
- `pseudo_r2::T` — McFadden `1 - loglik/loglik_null`.
- `deviance`, `null_deviance` — `2Σ[y log(y/μ) - (y-μ)]` at the fit and at the null.
- `aic`, `bic` — information criteria (`k` parameters).
- `varnames::Vector{String}`, `converged::Bool`, `iterations::Int`, `cov_type::Symbol`, `depvar::String`.

# References
- Gourieroux, C., Monfort, A. & Trognon, A. (1984). *Econometrica* 52(3), 701-720.
- Cameron, A. C. & Trivedi, P. K. (2013). *Regression Analysis of Count Data*. 2nd ed. CUP.
"""
struct PoissonModel{T<:AbstractFloat} <: StatsAPI.RegressionModel
    y::Vector{T}
    X::Matrix{T}
    beta::Vector{T}
    vcov_mat::Matrix{T}
    residuals::Vector{T}
    fitted::Vector{T}
    offset::Union{Nothing,Vector{T}}
    loglik::T
    loglik_null::T
    pseudo_r2::T
    deviance::T
    null_deviance::T
    aic::T
    bic::T
    varnames::Vector{String}
    converged::Bool
    iterations::Int
    cov_type::Symbol
    depvar::String
end

PoissonModel{T}(y, X, beta, vcov_mat, residuals, fitted, offset, loglik, loglik_null,
                pseudo_r2, deviance, null_deviance, aic, bic, varnames, converged,
                iterations, cov_type) where {T<:AbstractFloat} =
    PoissonModel{T}(y, X, beta, vcov_mat, residuals, fitted, offset, loglik, loglik_null,
                    pseudo_r2, deviance, null_deviance, aic, bic, varnames, converged,
                    iterations, cov_type, "y")

"""
    NegBinModel{T} <: StatsAPI.RegressionModel

Negative-Binomial-2 regression: `E[y|x] = μ = exp(x'β + offset)`, `Var[y|x] = μ + αμ²`.
See [`estimate_negbin`](@ref).

# Fields
- `y::Vector{T}`: nonnegative integer-valued count response vector.
- `X::Matrix{T}`: ``n \\times k`` regressor design matrix.
- `beta::Vector{T}`: estimated log-link regression coefficients.
- `alpha::T`: overdispersion parameter (R's `MASS::glm.nb` reports `theta = 1/alpha`).
- `vcov_mat::Matrix{T}`: joint ``(k+1) \\times (k+1)`` covariance of `(beta, alpha)` with `alpha` last (`vcov`/`stderror` return the `beta` block).
- `alpha_se::T`: delta-method standard error of `alpha` from the joint `(beta, log(alpha))` Hessian.
- `residuals::Vector{T}`: deviance residuals.
- `fitted::Vector{T}`: fitted conditional means ``\\hat{\\mu}_i``.
- `offset::Union{Nothing,Vector{T}}`: optional offset vector (`log(exposure)` when exposure is supplied).
- `loglik::T`: maximized log-likelihood.
- `loglik_null::T`: intercept-only null log-likelihood.
- `pseudo_r2::T`: McFadden pseudo-``R^2``.
- `deviance::T`: model deviance.
- `null_deviance::T`: intercept-only null deviance.
- `aic::T`: Akaike Information Criterion.
- `bic::T`: Bayesian Information Criterion.
- `varnames::Vector{String}`: regressor names.
- `converged::Bool`: optimizer convergence flag.
- `iterations::Int`: optimizer iterations completed.
- `cov_type::Symbol`: covariance estimator identifier.
- `depvar::String`: dependent variable name.

`α → 0` recovers the Poisson model.

# References
- Cameron, A. C. & Trivedi, P. K. (1986). *Journal of Applied Econometrics* 1(1), 29-53.
- Lawless, J. F. (1987). *Canadian Journal of Statistics* 15(3), 209-225.
"""
struct NegBinModel{T<:AbstractFloat} <: StatsAPI.RegressionModel
    y::Vector{T}
    X::Matrix{T}
    beta::Vector{T}
    alpha::T
    vcov_mat::Matrix{T}
    alpha_se::T
    residuals::Vector{T}
    fitted::Vector{T}
    offset::Union{Nothing,Vector{T}}
    loglik::T
    loglik_null::T
    pseudo_r2::T
    deviance::T
    null_deviance::T
    aic::T
    bic::T
    varnames::Vector{String}
    converged::Bool
    iterations::Int
    cov_type::Symbol
    depvar::String
end

NegBinModel{T}(y, X, beta, alpha, vcov_mat, alpha_se, residuals, fitted, offset, loglik,
               loglik_null, pseudo_r2, deviance, null_deviance, aic, bic, varnames,
               converged, iterations, cov_type) where {T<:AbstractFloat} =
    NegBinModel{T}(y, X, beta, alpha, vcov_mat, alpha_se, residuals, fitted, offset, loglik,
                   loglik_null, pseudo_r2, deviance, null_deviance, aic, bic, varnames,
                   converged, iterations, cov_type, "y")

"""
    DispersionTest{T<:AbstractFloat} <: StatsAPI.HypothesisTest

Cameron & Trivedi (1990) overdispersion test result. See [`test_dispersion`](@ref).

A significantly positive `alpha` rejects equidispersion in favour of overdispersion,
indicating [`estimate_negbin`](@ref) is preferred over [`estimate_poisson`](@ref).

# Fields
- `nb2::NamedTuple{(:alpha, :se, :t_stat, :p_value),NTuple{4,T}}`: auxiliary-regression test against the NegBin2 alternative ``\\operatorname{Var}[y \\mid x] = \\mu + \\alpha\\mu^2``.
- `nb1::NamedTuple{(:alpha, :se, :t_stat, :p_value),NTuple{4,T}}`: auxiliary-regression test against the NegBin1 alternative ``\\operatorname{Var}[y \\mid x] = (1 + \\alpha)\\mu``.
- `n::Int`: sample size used in the auxiliary regression.
"""
struct DispersionTest{T<:AbstractFloat} <: StatsAPI.HypothesisTest
    nb2::NamedTuple{(:alpha, :se, :t_stat, :p_value),NTuple{4,T}}
    nb1::NamedTuple{(:alpha, :se, :t_stat, :p_value),NTuple{4,T}}
    n::Int
end
StatsAPI.pvalue(r::DispersionTest) = r.nb2.p_value

# =============================================================================
# Likelihood / deviance kernels
# =============================================================================

# log Γ(y+1) summed over the sample. Constant in β, but R's `logLik` includes it and
# comparability with an external oracle is worth the flops.
function _log_factorial_sum(y::Vector{T}) where {T<:AbstractFloat}
    s = zero(T)
    @inbounds for yi in y
        s += SpecialFunctions.loggamma(yi + one(T))
    end
    s
end

"""Poisson log-likelihood `Σ[y log μ - μ - log Γ(y+1)]`."""
function _poisson_loglik(y::Vector{T}, mu::Vector{T}) where {T<:AbstractFloat}
    ll = zero(T)
    @inbounds for i in eachindex(y)
        ll += y[i] * log(mu[i]) - mu[i] - SpecialFunctions.loggamma(y[i] + one(T))
    end
    ll
end

"""Poisson deviance `2Σ[y log(y/μ) - (y-μ)]`; the `y=0` term is `2μ`."""
function _poisson_deviance(y::Vector{T}, mu::Vector{T}) where {T<:AbstractFloat}
    d = zero(T)
    @inbounds for i in eachindex(y)
        yi = y[i]
        d += yi > zero(T) ? 2 * (yi * log(yi / mu[i]) - (yi - mu[i])) : 2 * mu[i]
    end
    d
end

"""Signed-root deviance residuals for the Poisson/NegBin2 fit."""
function _count_dev_residuals(y::Vector{T}, mu::Vector{T}, alpha::T) where {T<:AbstractFloat}
    n = length(y)
    r = Vector{T}(undef, n)
    @inbounds for i in 1:n
        yi = y[i]; mi = mu[i]
        if alpha <= zero(T)
            di = yi > zero(T) ? 2 * (yi * log(yi / mi) - (yi - mi)) : 2 * mi
        else
            th = one(T) / alpha
            t1 = yi > zero(T) ? yi * log(yi / mi) : zero(T)
            di = 2 * (t1 - (yi + th) * log((yi + th) / (mi + th)))
        end
        r[i] = sign(yi - mi) * sqrt(max(di, zero(T)))
    end
    r
end

"""
NegBin2 log-likelihood in the `θ = 1/α` parameterization:
`Σ[logΓ(y+θ) - logΓ(θ) - logΓ(y+1) + θ log(θ/(θ+μ)) + y log(μ/(θ+μ))]`.
For small `α < 1e-3`, switches to the cancellation-free form
`Σ[Σ_{r=1}^{y-1} log(1+rα) - log(y!) + y(η - log(1+αμ)) - log(1+αμ)/α]`
which is smooth down to `α = 0` (exact Poisson limit) and ForwardDiff-compatible.
"""
function _nb2_loglik(beta::AbstractVector{S}, alpha::S, y::Vector{T}, X::Matrix{T},
                     off::Vector{T}) where {S,T<:AbstractFloat}
    n, k = size(X)
    use_direct = alpha < S(1e-3)
    theta = use_direct ? zero(S) : one(S) / alpha
    lgt = use_direct ? zero(S) : SpecialFunctions.loggamma(theta)
    ll = zero(S)
    @inbounds for i in 1:n
        eta = S(off[i])
        for j in 1:k
            eta += X[i, j] * beta[j]
        end
        eta = min(eta, S(700))
        mu = exp(eta)
        yi_f = y[i]
        yi = S(yi_f)
        lg_y1 = S(SpecialFunctions.loggamma(yi_f + one(T)))
        if use_direct
            yi_int = round(Int, yi_f)
            gterm = zero(S)
            if yi_int <= 2000
                for r in 1:(yi_int - 1)
                    gterm += log1p(S(r) * alpha)
                end
            else
                th = one(S) / max(alpha, S(1e-12))
                gterm = SpecialFunctions.loggamma(yi + th) -
                        SpecialFunctions.loggamma(th) + yi * log(max(alpha, S(1e-12)))
            end
            am = alpha * mu
            ratio = abs(am) < S(1e-4) ?
                mu * (one(S) - am / S(2) + am^2 / S(3) - am^3 / S(4) + am^4 / S(5)) :
                log1p(am) / alpha
            ll += gterm - lg_y1 + yi * (eta - log1p(am)) - ratio
        else
            ll += SpecialFunctions.loggamma(yi + theta) - lgt - lg_y1 +
                  theta * (log(theta) - log(theta + mu)) +
                  yi * (eta - log(theta + mu))
        end
    end
    ll
end

# Negative log-likelihood over p = [β; log α], for Optim.
function _nb2_negll(p::AbstractVector{S}, y::Vector{T}, X::Matrix{T},
                    off::Vector{T}) where {S,T<:AbstractFloat}
    k = size(X, 2)
    beta = @view p[1:k]
    # α is bounded away from 0 so 1/α and logΓ(1/α) stay finite: at α = 1e-10 the NegBin2
    # is numerically Poisson already.
    alpha = max(exp(p[k+1]), S(1e-10))
    -_nb2_loglik(beta, alpha, y, X, off)
end

# =============================================================================
# IRLS for the Poisson log link
# =============================================================================

"""
    _irls_poisson(y, X, off; maxiter=100, tol=1e-10) -> (beta, mu, w, loglik, converged, iterations)

Fisher scoring for Poisson regression on the log link. Working weights `w = μ`, working
response `z = (η - offset) + (y - μ)/μ`, so each step solves `β = (X'WX)⁻¹X'Wz`.

Started from the GLM convention `μ⁰ = y + 0.1` (which is finite even for all-zero cells).
"""
function _irls_poisson(y::Vector{T}, X::Matrix{T}, off::Vector{T};
                       max_iter::Int=100, tol::Real=default_abstol(T)) where {T<:AbstractFloat}
    tol_T = T(tol)
    n, k = size(X)
    mu = y .+ T(0.1)
    eta = log.(mu)
    beta = zeros(T, k)
    w = Vector{T}(undef, n)
    loglik_cur = T(-Inf)
    converged = false
    iter = 0

    for it in 1:max_iter
        iter = it
        @inbounds for i in 1:n
            w[i] = max(mu[i], T(1e-10))
        end
        XtWX = Matrix{T}(Symmetric((X .* w)' * X))
        XtWX_inv = Matrix{T}(robust_inv(Hermitian(XtWX)))

        if it == 1
            # Initial GLM working-response step from μ⁰ = y + 0.1
            z = (eta .- off) .+ (y .- mu) ./ w
            beta = XtWX_inv * (X' * (w .* z))
            eta = X * beta .+ off
            @inbounds for i in 1:n
                eta[i] = min(eta[i], T(700))
                mu[i] = max(exp(eta[i]), T(1e-300))
            end
            loglik_cur = _poisson_loglik(y, mu)
            continue
        end

        # Fisher scoring step with backtracking step-halving for monotone LL ascent
        grad = X' * (y .- mu)
        delta = XtWX_inv * grad
        s = one(T)
        beta_try = similar(beta)
        eta_try = similar(eta)
        mu_try = similar(mu)
        ll_try = T(-Inf)
        accepted = false
        for _ in 1:25
            @. beta_try = beta + s * delta
            mul!(eta_try, X, beta_try)
            @inbounds for i in 1:n
                eta_try[i] = min(eta_try[i] + off[i], T(700))
                mu_try[i] = max(exp(eta_try[i]), T(1e-300))
            end
            ll_try = _poisson_loglik(y, mu_try)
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
            mu .= mu_try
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

    @inbounds for i in 1:n
        w[i] = max(mu[i], T(1e-10))
    end

    (beta, mu, w, loglik_cur, converged, iter)
end

# Shared input handling for both estimators.
function _count_prepare(y::AbstractVector{T}, X::AbstractMatrix{T},
                        offset, exposure,
                        varnames::Union{Nothing,Vector{String}}) where {T<:AbstractFloat}
    _validate_data(y, "y")
    _validate_data(X, "X")
    n = length(y)
    k = size(X, 2)
    size(X, 1) == n || throw(ArgumentError("X must have $n rows (got $(size(X, 1)))"))
    n > k || throw(ArgumentError("Need n > k (n=$n, k=$k)"))

    yv = Vector{T}(y)
    any(<(zero(T)), yv) &&
        throw(ArgumentError("count response y must be nonnegative; found a negative value"))
    # Frequency weights are legitimate counts, so the test is integrality, not `isa Integer`.
    tol_int = sqrt(eps(T))
    bad = findfirst(v -> abs(v - round(v)) > tol_int, yv)
    bad === nothing ||
        throw(ArgumentError("count response y must be integer-valued; y[$bad] = $(yv[bad])"))

    offset === nothing || exposure === nothing ||
        throw(ArgumentError("supply at most one of `offset` and `exposure` (exposure enters as offset = log(exposure))"))
    off = if exposure !== nothing
        length(exposure) == n || throw(ArgumentError("exposure must have length $n"))
        any(<=(zero(T)), exposure) &&
            throw(ArgumentError("exposure must be strictly positive"))
        log.(Vector{T}(exposure))
    elseif offset !== nothing
        length(offset) == n || throw(ArgumentError("offset must have length $n"))
        Vector{T}(offset)
    else
        nothing
    end

    vn = something(varnames, ["x$i" for i in 1:k])
    length(vn) == k || throw(ArgumentError("varnames must have length $k"))

    (yv, Matrix{T}(X), off, vn, n, k)
end

# =============================================================================
# Poisson
# =============================================================================

"""
    estimate_poisson(y, X; offset=nothing, exposure=nothing, cov_type=:hc0,
                     varnames=nothing, clusters=nothing, max_iter=100,
                     tol=default_abstol(T), depvar="y") -> PoissonModel{T}

Poisson regression on the log link, `E[y | x] = exp(x'β + offset)`, by IRLS (Fisher scoring).

# Covariance
`cov_type` defaults to **`:hc0`** — the Gourieroux–Monfort–Trognon (1984) pseudo-ML
sandwich `A⁻¹BA⁻¹` with `A = X'diag(μ)X` and `B = X'diag((y-μ)²)X`. The Poisson QMLE is
consistent for `β` under a correct conditional mean *regardless of equidispersion*, but the
naive information-matrix errors are only valid under `Var = μ`. Overdispersed data with
`:mle` standard errors badly overstate precision; the robust default is deliberate.

Other options: `:mle` (inverse information, R's `summary(glm(...))` errors), `:hc1`, `:hc2`,
`:hc3` (finite-sample variants of the sandwich), `:cluster` (needs `clusters`).

# Arguments
- `y` — nonnegative, integer-valued counts. Non-integer or negative values raise.
- `X` — `n × k` regressors; include a constant column for an intercept.

# Keyword Arguments
- `offset::Union{Nothing,AbstractVector}=nothing` — added to the linear index with coefficient 1.
- `exposure::Union{Nothing,AbstractVector}=nothing` — strictly positive exposure; enters as `offset = log(exposure)`. Supply at most one of `offset` / `exposure`.
- `cov_type::Symbol=:hc0` — covariance estimator (`:mle` or `:ols`, `:hc0`, `:hc1`, `:hc2`, `:hc3`, or `:cluster`).
- `varnames::Union{Nothing,Vector{String}}=nothing` — regressor names (auto-generated if `nothing`).
- `clusters::Union{Nothing,AbstractVector}=nothing` — cluster assignments (required when `cov_type == :cluster`).
- `max_iter::Int=100` — maximum IRLS iterations.
- `tol::Real=default_abstol(T)` — IRLS convergence tolerance.
- `collinearity::Symbol=:omit` — rank-deficiency handling (`:omit` to drop collinear columns or `:error` to throw `SingularSystemError`).
- `depvar::String="y"` — dependent variable display name.

# Returns
[`PoissonModel`](@ref). See [`incidence_rate_ratio`](@ref), [`marginal_effects`](@ref) and
[`test_dispersion`](@ref).

# Examples
```julia
using MacroEconometricModels
X = hcat(ones(200), randn(200))
mu = exp.(0.5 .+ 0.4 .* X[:, 2])
y = Float64.(rand.(Poisson.(mu)))
m = estimate_poisson(y, X; varnames=["const", "x1"])
report(m)
```

# References
- Gourieroux, C., Monfort, A. & Trognon, A. (1984). *Econometrica* 52(3), 701-720.
- Cameron, A. C. & Trivedi, P. K. (2013). *Regression Analysis of Count Data*. 2nd ed. CUP.
"""
function estimate_poisson(y::AbstractVector{T}, X::AbstractMatrix{T};
                          offset::Union{Nothing,AbstractVector}=nothing,
                          exposure::Union{Nothing,AbstractVector}=nothing,
                          cov_type::Symbol=:hc0,
                          varnames::Union{Nothing,Vector{String}}=nothing,
                          clusters::Union{Nothing,AbstractVector}=nothing,
                          max_iter::Int=100,
                          tol::Real=default_abstol(T),
                          collinearity::Symbol=:omit,
                          depvar::String="y") where {T<:AbstractFloat}
    yv, Xm, off, vn, n, k = _count_prepare(y, X, offset, exposure, varnames)

    cov_type in (:mle, :ols, :hc0, :hc1, :hc2, :hc3, :cluster) ||
        throw(ArgumentError("cov_type must be :mle, :ols, :hc0, :hc1, :hc2, :hc3, or :cluster; got :$cov_type"))
    if cov_type == :cluster
        clusters === nothing && throw(ArgumentError("clusters required for :cluster cov_type"))
        length(clusters) == n || throw(ArgumentError("clusters must have length $n"))
    end

    offv = off === nothing ? zeros(T, n) : off

    keep_mask, omitted_names, cond_est = _resolve_collinearity(Xm, vn, collinearity;
                                                               caller="estimate_poisson")
    keep_idx = findall(keep_mask)
    k_eff = length(keep_idx)
    k_eff == 0 && throw(SingularSystemError(
        "estimate_poisson: all regressor columns are zero or linearly dependent.";
        cond=cond_est, collinear_vars=omitted_names))
    X_fit = k_eff == k ? Xm : Xm[:, keep_idx]

    beta_fit, mu, w, loglik_val, converged, iterations =
        _irls_poisson(yv, X_fit, offv; max_iter=max_iter, tol=T(tol))
    converged || _warn_nonconvergence("estimate_poisson", iterations, max_iter)

    # ---- Null model (intercept only, same offset) ----
    _, mu0, _, loglik_null, _, _ = _irls_poisson(yv, ones(T, n, 1), offv;
                                                 max_iter=max_iter, tol=T(tol))

    pseudo_r2 = loglik_null == zero(T) ? T(NaN) : one(T) - loglik_val / loglik_null
    dev = _poisson_deviance(yv, mu)
    null_dev = _poisson_deviance(yv, mu0)
    aic_val = -2 * loglik_val + 2 * T(k_eff)
    bic_val = -2 * loglik_val + log(T(n)) * T(k_eff)

    info_inv = Matrix{T}(robust_inv(X_fit' * Diagonal(w) * X_fit))
    vcov_fit = if cov_type === :mle || cov_type === :ols
        info_inv
    else
        # Score residuals y - μ with the IRLS weights (GMT pseudo-ML sandwich)
        _reg_vcov(X_fit, yv .- mu, cov_type, info_inv; clusters=clusters, weights=w)
    end

    beta = zeros(T, k)
    beta[keep_idx] .= beta_fit
    vcov_mat = zeros(T, k, k)
    vcov_mat[keep_idx, keep_idx] .= vcov_fit

    PoissonModel{T}(yv, Xm, beta, vcov_mat,
                    _count_dev_residuals(yv, mu, zero(T)), mu, off,
                    loglik_val, loglik_null, pseudo_r2, dev, null_dev,
                    aic_val, bic_val, vn, converged, iterations, cov_type, depvar)
end

estimate_poisson(y::AbstractVector, X::AbstractMatrix; kwargs...) =
    estimate_poisson(Float64.(y), Float64.(X); kwargs...)

# =============================================================================
# Negative Binomial 2
# =============================================================================

"""Exact per-observation NB2 score matrix (`n × (k+1)`) in `(β, log α)` or `(β, α)` coordinates."""
function _nb2_score_matrix(beta::Vector{T}, alpha::T, y::Vector{T}, X::Matrix{T},
                           off::Vector{T}; log_alpha::Bool=true) where {T<:AbstractFloat}
    n, k = size(X)
    S = zeros(T, n, k + 1)
    use_direct = alpha < T(1e-3)
    th = use_direct ? zero(T) : one(T) / alpha
    psi_th = use_direct ? zero(T) : T(SpecialFunctions.digamma(th))
    @inbounds for i in 1:n
        eta = off[i]
        for j in 1:k
            eta += X[i, j] * beta[j]
        end
        mu = exp(min(eta, T(700)))
        yi = y[i]
        am = alpha * mu
        denom_b = one(T) + am
        sb = (yi - mu) / denom_b
        for j in 1:k
            S[i, j] = sb * X[i, j]
        end
        d_alpha = if use_direct
            yi_int = round(Int, yi)
            gderiv = zero(T)
            if yi_int <= 2000
                for r in 1:(yi_int - 1)
                    gderiv += T(r) / (one(T) + T(r) * alpha)
                end
            else
                a_safe = max(alpha, T(1e-12))
                th_s = one(T) / a_safe
                gderiv = -(T(SpecialFunctions.digamma(yi + th_s)) -
                           T(SpecialFunctions.digamma(th_s))) / (a_safe * a_safe) + yi / a_safe
            end
            ratio_deriv = abs(am) < T(1e-4) ?
                mu * mu * (T(0.5) - T(2) / T(3) * am + T(3) / T(4) * am^2 - T(4) / T(5) * am^3) :
                (log1p(am) - am / denom_b) / (alpha * alpha)
            gderiv - yi * mu / denom_b + ratio_deriv
        else
            d_th = T(SpecialFunctions.digamma(yi + th)) - psi_th - log1p(am) + (mu - yi) / (th + mu)
            -d_th / (alpha * alpha)
        end
        S[i, k + 1] = log_alpha ? alpha * d_alpha : d_alpha
    end
    return S
end

"""
    estimate_negbin(y, X; offset=nothing, exposure=nothing, cov_type=:mle, clusters=nothing,
                    varnames=nothing, max_iter=1000, tol=default_abstol(T),
                    depvar="y") -> NegBinModel{T}

Negative-Binomial-2 regression: `E[y|x] = μ = exp(x'β + offset)`, `Var[y|x] = μ + αμ²`.

# Arguments
- `y::AbstractVector{T}` — nonnegative, integer-valued counts.
- `X::AbstractMatrix{T}` — `n × k` regressor matrix (include a constant column for an intercept).

# Keyword Arguments
- `offset::Union{Nothing,AbstractVector}=nothing` — offset added to the linear index with unit coefficient.
- `exposure::Union{Nothing,AbstractVector}=nothing` — strictly positive exposure entering as `log(exposure)` (mutually exclusive with `offset`).
- `cov_type::Symbol=:mle` — covariance estimator (`:mle`, `:ols`, `:hc0`, `:hc1`, or `:cluster`).
- `clusters::Union{Nothing,AbstractVector}=nothing` — cluster assignments (required when `cov_type == :cluster`).
- `varnames::Union{Nothing,Vector{String}}=nothing` — regressor names (auto-generated if `nothing`).
- `max_iter::Int=1000` — maximum L-BFGS optimizer iterations.
- `tol::Real=default_abstol(T)` — gradient convergence tolerance.
- `collinearity::Symbol=:omit` — rank-deficiency handling (`:omit` to drop collinear columns or `:error` to throw `SingularSystemError`).
- `depvar::String="y"` — dependent variable display name.

# Algorithm
The log-likelihood is maximized jointly in `(β, log α)` — the log reparameterization keeps
`α > 0` without a constrained solver — by `Optim.LBFGS` with forward-mode autodiff, started
from the Poisson fit for `β` and from the Cameron–Trivedi moment estimate for `α`. The
`(β, α)` covariance is the delta-method transform of the inverse observed information
(or robust / cluster-robust score sandwich when `cov_type` is `:hc0`, `:hc1`, or `:cluster`).

`α → 0` is the Poisson limit; on equidispersed data the optimizer drives `α` to the floor
and the coefficients coincide with [`estimate_poisson`](@ref).

# Note
R's `MASS::glm.nb` reports `theta = 1/alpha`. Convert before comparing.

# Returns
[`NegBinModel`](@ref).

# References
- Cameron, A. C. & Trivedi, P. K. (1986). *Journal of Applied Econometrics* 1(1), 29-53.
- Lawless, J. F. (1987). *Canadian Journal of Statistics* 15(3), 209-225.
"""
function estimate_negbin(y::AbstractVector{T}, X::AbstractMatrix{T};
                         offset::Union{Nothing,AbstractVector}=nothing,
                         exposure::Union{Nothing,AbstractVector}=nothing,
                         cov_type::Symbol=:mle,
                         clusters::Union{Nothing,AbstractVector}=nothing,
                         varnames::Union{Nothing,Vector{String}}=nothing,
                         max_iter::Int=1000,
                         tol::Real=default_abstol(T),
                         collinearity::Symbol=:omit,
                         depvar::String="y") where {T<:AbstractFloat}
    yv, Xm, off, vn, n, k = _count_prepare(y, X, offset, exposure, varnames)
    n > k + 1 || throw(ArgumentError("Need n > k + 1 (n=$n, k=$k; k+1 parameters including alpha)"))
    cov_type in (:mle, :ols, :hc0, :hc1, :cluster) ||
        throw(ArgumentError("cov_type must be :mle, :ols, :hc0, :hc1, or :cluster; got :$cov_type"))
    if cov_type === :cluster
        clusters === nothing && throw(ArgumentError("clusters required for :cluster cov_type"))
        length(clusters) == n || throw(ArgumentError("clusters must have length $n"))
    end
    offv = off === nothing ? zeros(T, n) : off

    keep_mask, omitted_names, cond_est = _resolve_collinearity(Xm, vn, collinearity;
                                                               caller="estimate_negbin")
    keep_idx = findall(keep_mask)
    k_eff = length(keep_idx)
    k_eff == 0 && throw(SingularSystemError(
        "estimate_negbin: all regressor columns are zero or linearly dependent.";
        cond=cond_est, collinear_vars=omitted_names))
    X_fit = k_eff == k ? Xm : Xm[:, keep_idx]

    # ---- Starting values: Poisson β, Cameron–Trivedi moment α ----
    beta0, mu0, _, _, _, _ = _irls_poisson(yv, X_fit, offv; max_iter=100, tol=default_abstol(T))
    a_mom = _ct_moment_alpha(yv, mu0)
    alpha0 = clamp(a_mom, T(1e-3), T(10))

    obj = p -> _nb2_negll(p, yv, X_fit, offv)
    p0 = vcat(beta0, log(alpha0))
    res = _minimize_unconstrained(obj, p0;
        method=:lbfgs, ad=:forward, iterations=max_iter, g_tol=T(tol))
    p̂ = res.minimizer
    beta_fit = Vector{T}(p̂[1:k_eff])
    alpha = max(exp(p̂[k_eff+1]), T(1e-10))
    converged = res.converged
    converged || _warn_nonconvergence("estimate_negbin", res.iterations, max_iter)

    eta = X_fit * beta_fit .+ offv
    mu = exp.(min.(eta, T(700)))

    # Covariance of (β, α): interior uses delta method from (β, log α); boundary α <= 1e-6
    # evaluates the smooth direct (β, α) Hessian (falling back to exact expected Fisher info
    # I(β, 0) = blkdiag(X'diag(μ)X, 0.5 Σ μ²) if the constrained boundary Hessian is not PD).
    # Robust/clustered sandwiches replace the bread with bread * B * bread via exact scores.
    is_mle_cov = (cov_type === :mle || cov_type === :ols)
    V_fit = if alpha > T(1e-6)
        H = ForwardDiff.hessian(obj, p̂)
        Vp = Matrix{T}(robust_inv(H))
        Vp_use = if is_mle_cov
            Vp
        else
            S_p = _nb2_score_matrix(beta_fit, alpha, yv, X_fit, offv; log_alpha=true)
            B_p = if cov_type === :cluster
                _score_cluster_meat(S_p, clusters; df_corr=true)[1]
            elseif cov_type === :hc1
                (T(n) / T(n - k_eff - 1)) .* (S_p' * S_p)
            else
                S_p' * S_p
            end
            Vp * B_p * Vp
        end
        J = Matrix{T}(I, k_eff + 1, k_eff + 1)
        J[k_eff+1, k_eff+1] = alpha
        Matrix{T}(Symmetric(J * Vp_use * J'))
    else
        obj_ba = q -> -_nb2_loglik(@view(q[1:k_eff]), q[k_eff + 1], yv, X_fit, offv)
        H_ba = Matrix{T}(Symmetric(ForwardDiff.hessian(obj_ba, vcat(beta_fit, alpha))))
        ev_ba = eigvals(Symmetric(H_ba))
        V_bread = if !isempty(ev_ba) && minimum(ev_ba) > T(1e-8) * max(maximum(ev_ba), one(T))
            Matrix{T}(Symmetric(robust_inv(Hermitian(H_ba))))
        else
            V_b = zeros(T, k_eff + 1, k_eff + 1)
            V_b[1:k_eff, 1:k_eff] .= Matrix{T}(robust_inv(Hermitian(Matrix{T}(Symmetric((X_fit .* mu)' * X_fit)))))
            info_a = T(0.5) * sum(abs2, mu)
            V_b[k_eff + 1, k_eff + 1] = info_a > zero(T) ? one(T) / info_a : T(NaN)
            V_b
        end
        if is_mle_cov
            V_bread
        else
            S_ba = _nb2_score_matrix(beta_fit, alpha, yv, X_fit, offv; log_alpha=false)
            B_ba = if cov_type === :cluster
                _score_cluster_meat(S_ba, clusters; df_corr=true)[1]
            elseif cov_type === :hc1
                (T(n) / T(n - k_eff - 1)) .* (S_ba' * S_ba)
            else
                S_ba' * S_ba
            end
            Matrix{T}(Symmetric(V_bread * B_ba * V_bread))
        end
    end
    beta = zeros(T, k)
    beta[keep_idx] .= beta_fit
    V = zeros(T, k + 1, k + 1)
    idx_v = vcat(keep_idx, k + 1)
    V[idx_v, idx_v] .= V_fit
    alpha_se = _safe_diag_se(T[V[k+1, k+1]])[1]

    loglik_val = _nb2_loglik(beta_fit, alpha, yv, X_fit, offv)

    # ---- Null model: intercept-only NegBin2, same offset ----
    ones_n = ones(T, n, 1)
    obj0 = p -> _nb2_negll(p, yv, ones_n, offv)
    res0 = _minimize_unconstrained(obj0, [log(max(mean(yv), T(1e-6))), log(alpha0)];
        method=:lbfgs, ad=:forward, iterations=max_iter, g_tol=T(tol))
    loglik_null = -res0.minimum

    pseudo_r2 = loglik_null == zero(T) ? T(NaN) : one(T) - loglik_val / loglik_null
    npar = k_eff + 1
    aic_val = -2 * loglik_val + 2 * T(npar)
    bic_val = -2 * loglik_val + log(T(n)) * T(npar)

    # Deviance and null deviance share the fitted α — a deviance is only interpretable
    # against a null measured on the same dispersion scale, which is also the GLM
    # convention R's `glm.nb` follows. `loglik_null`, by contrast, re-estimates α, because
    # the McFadden pseudo-R² compares two separately maximized likelihoods.
    # The null mean for the deviance is the intercept-only fit at the SAME α (with no
    # offset this is just ȳ, independent of α; with one it is not).
    objf = b -> -_nb2_loglik(b, alpha, yv, ones_n, offv)
    resf = _minimize_unconstrained(objf, [log(max(mean(yv), T(1e-6)))];
        method=:lbfgs, ad=:auto, iterations=max_iter, g_tol=T(tol))
    mu_null = exp.(resf.minimizer[1] .+ offv)
    dev = _nb2_deviance(yv, mu, alpha)
    null_dev = _nb2_deviance(yv, mu_null, alpha)

    NegBinModel{T}(yv, Xm, beta, alpha, V, alpha_se,
                   _count_dev_residuals(yv, mu, alpha), mu, off,
                   loglik_val, loglik_null, pseudo_r2, dev, null_dev,
                   aic_val, bic_val, vn, converged, res.iterations, cov_type, depvar)
end

estimate_negbin(y::AbstractVector, X::AbstractMatrix; kwargs...) =
    estimate_negbin(Float64.(y), Float64.(X); kwargs...)

"""NegBin2 deviance `2Σ[y log(y/μ) - (y+θ) log((y+θ)/(μ+θ))]`, `θ = 1/α`."""
function _nb2_deviance(y::Vector{T}, mu::Vector{T}, alpha::T) where {T<:AbstractFloat}
    th = one(T) / alpha
    d = zero(T)
    @inbounds for i in eachindex(y)
        yi = y[i]
        t1 = yi > zero(T) ? yi * log(yi / mu[i]) : zero(T)
        d += 2 * (t1 - (yi + th) * log((yi + th) / (mu[i] + th)))
    end
    d
end

# =============================================================================
# Overdispersion test — Cameron & Trivedi (1990)
# =============================================================================

# OLS slope of z on mu through the origin: the NB2 moment estimator of alpha.
function _ct_moment_alpha(y::Vector{T}, mu::Vector{T}) where {T<:AbstractFloat}
    num = zero(T); den = zero(T)
    @inbounds for i in eachindex(y)
        z = ((y[i] - mu[i])^2 - y[i]) / mu[i]
        num += z * mu[i]
        den += mu[i]^2
    end
    den > zero(T) ? num / den : zero(T)
end

"""
    test_dispersion(m::PoissonModel) -> DispersionTest{T}

Cameron & Trivedi (1990) test of Poisson equidispersion against a specified
overdispersion alternative, via the auxiliary OLS regression of

    zᵢ = [(yᵢ - μ̂ᵢ)² - yᵢ] / μ̂ᵢ

on a single regressor. Two alternatives are reported:

- `nb2` — `z` on `μ̂` through the origin, testing `Var = μ + αμ²` (the [`estimate_negbin`](@ref)
  alternative).
- `nb1` — `z` on a constant, testing `Var = (1+α)μ`.

`H₀: α = 0` (equidispersion) is a one-sided alternative in practice: a significantly
**positive** `α̂` calls for NegBin2, while `α̂ < 0` indicates underdispersion, which neither
Poisson nor NegBin2 can represent. The reported `p_value` is two-sided; halve it for the
one-sided reading.

The `t` statistics are asymptotically standard normal under `H₀` and are computed with
ordinary (non-robust) OLS errors, matching the reference implementation.

# References
- Cameron, A. C. & Trivedi, P. K. (1990). *Journal of Econometrics* 46(3), 347-364.
"""
function test_dispersion(m::PoissonModel{T}) where {T<:AbstractFloat}
    y = m.y
    mu = m.fitted
    n = length(y)
    z = [((y[i] - mu[i])^2 - y[i]) / mu[i] for i in 1:n]

    # NB2: regression through the origin on mu.
    Sxx = sum(abs2, mu)
    a2 = Sxx > zero(T) ? dot(z, mu) / Sxx : zero(T)
    r2 = z .- a2 .* mu
    s2 = dot(r2, r2) / T(n - 1)
    se2 = sqrt(s2 / Sxx)
    t2 = se2 > zero(T) ? a2 / se2 : zero(T)

    # NB1: regression on a constant.
    a1 = mean(z)
    r1 = z .- a1
    s1 = dot(r1, r1) / T(n - 1)
    se1 = sqrt(s1 / T(n))
    t1 = se1 > zero(T) ? a1 / se1 : zero(T)

    pv(t) = T(2 * ccdf(Normal(), abs(t)))
    DispersionTest{T}(
        (alpha=a2, se=se2, t_stat=t2, p_value=pv(t2)),
        (alpha=a1, se=se1, t_stat=t1, p_value=pv(t1)),
        n)
end

# =============================================================================
# Incidence-rate ratios
# =============================================================================

"""
    incidence_rate_ratio(m; conf_level=DEFAULT_CI_MICRO) -> OddsRatio{T}

Incidence-rate ratios `exp(βⱼ)` for a count model — the multiplicative effect of a one-unit
increase in `xⱼ` on the conditional mean — with delta-method standard errors
`SE(IRR) = IRR · SE(β)` and confidence intervals formed on the log scale.

Mirrors [`odds_ratio`](@ref) for binary models and returns the same [`OddsRatio`](@ref)
container. Accepts [`PoissonModel`](@ref) and [`NegBinModel`](@ref).

# Arguments
- `m::Union{PoissonModel{T},NegBinModel{T}}`: estimated count regression model.

# Keyword Arguments
- `conf_level::Real=DEFAULT_CI_MICRO`: confidence level in `(0, 1)` (default `0.90`).
"""
function incidence_rate_ratio(m::Union{PoissonModel{T},NegBinModel{T}};
                              conf_level::Real=DEFAULT_CI_MICRO) where {T<:AbstractFloat}
    lv = _validate_conf_level(conf_level)
    beta = m.beta
    se_beta = stderror(m)
    k = length(beta)
    omitted = _infer_omitted_mask(m.X, beta, @view m.vcov_mat[1:k, 1:k])
    irr = exp.(beta)
    z_crit = T(_conf_z(lv))
    se_irr = irr .* se_beta
    ci_lower = exp.(beta .- z_crit .* se_beta)
    ci_upper = exp.(beta .+ z_crit .* se_beta)
    @inbounds for j in 1:k
        if omitted[j]
            irr[j] = T(NaN)
            se_irr[j] = T(NaN)
            ci_lower[j] = T(NaN)
            ci_upper[j] = T(NaN)
        elseif !isfinite(se_beta[j]) || se_beta[j] <= zero(T)
            se_irr[j] = T(NaN)
            ci_lower[j] = T(NaN)
            ci_upper[j] = T(NaN)
        end
    end
    OddsRatio{T}(irr, se_irr, ci_lower, ci_upper,
                 copy(m.varnames), T(lv),
                 "Incidence Rate Ratios", "IRR")
end

# =============================================================================
# Marginal effects
# =============================================================================

# AME vector for a log-link count mean. Continuous columns use the derivative
# β_j·mean(μ); binary {0,1} columns use the discrete change, the same convention the
# binary-choice and Tobit marginal effects already follow.
function _count_ame(beta::AbstractVector{S}, X::Matrix{T}, off::Vector{T},
                    kinds::Vector{Symbol}) where {S,T<:AbstractFloat}
    n, k = size(X)
    acc = zeros(S, k)
    @inbounds for i in 1:n
        eta = S(off[i])
        for j in 1:k
            eta += X[i, j] * beta[j]
        end
        mu = exp(min(eta, S(700)))
        for j in 1:k
            if kinds[j] == :continuous
                acc[j] += mu * beta[j]
            elseif kinds[j] == :binary
                acc[j] += exp(min(eta + (one(S) - X[i, j]) * beta[j], S(700))) -
                          exp(min(eta - X[i, j] * beta[j], S(700)))
            end
        end
    end
    acc ./ S(n)
end

"""
    marginal_effects(m::PoissonModel; conf_level=DEFAULT_CI_MICRO) -> MarginalEffects{T}
    marginal_effects(m::NegBinModel; conf_level=DEFAULT_CI_MICRO) -> MarginalEffects{T}

Average marginal effects on the conditional mean, with delta-method standard errors (default 90% CIs).

Because `E[y|x] = exp(x'β + offset)` for both models, the effects depend only on `β` — the
NegBin2 dispersion `α` does not enter the mean, so only the `β` block of the covariance is
used.

- Continuous `xⱼ`: `∂E[y]/∂xⱼ = βⱼ·μᵢ`, averaged over the sample.
- Binary `{0,1}` `xⱼ`: the discrete change `E[y | xⱼ=1] - E[y | xⱼ=0]`, averaged — the same
  convention as [`marginal_effects`](@ref) for binary-choice models.
- The intercept column carries `NaN` (no marginal effect).
"""
function marginal_effects(m::Union{PoissonModel{T},NegBinModel{T}};
                          conf_level::Real=DEFAULT_CI_MICRO) where {T<:AbstractFloat}
    lv = _validate_conf_level(conf_level)
    k = length(m.beta)
    off = m.offset === nothing ? zeros(T, size(m.X, 1)) : m.offset
    kinds = _me_column_kinds(m.X)
    g = b -> _count_ame(b, m.X, off, kinds)
    me = g(m.beta)
    G = ForwardDiff.jacobian(g, m.beta)             # k × k
    Vb = m.vcov_mat[1:k, 1:k]
    se = _safe_diag_se(G * Vb * G')

    omitted = _infer_omitted_mask(m.X, m.beta, Vb)
    z_crit = T(_conf_z(lv))
    z_stat = Vector{T}(undef, k)
    p_values = Vector{T}(undef, k)
    ci_lower = Vector{T}(undef, k)
    ci_upper = Vector{T}(undef, k)
    @inbounds for j in 1:k
        if kinds[j] == :intercept || omitted[j]
            me[j] = T(NaN); se[j] = T(NaN); z_stat[j] = T(NaN)
            p_values[j] = T(NaN); ci_lower[j] = T(NaN); ci_upper[j] = T(NaN)
        elseif !isfinite(se[j]) || se[j] <= zero(T)
            se[j] = T(NaN); z_stat[j] = T(NaN)
            p_values[j] = T(NaN); ci_lower[j] = T(NaN); ci_upper[j] = T(NaN)
        else
            z_stat[j] = me[j] / se[j]
            p_values[j] = T(2 * ccdf(Normal(), abs(z_stat[j])))
            ci_lower[j] = me[j] - z_crit * se[j]
            ci_upper[j] = me[j] + z_crit * se[j]
        end
    end
    MarginalEffects{T}(me, se, z_stat, p_values, ci_lower, ci_upper,
                       copy(m.varnames), :ame, T(lv))
end

# =============================================================================
# StatsAPI interface
# =============================================================================

for M in (:PoissonModel, :NegBinModel)
    @eval begin
        StatsAPI.coef(m::$M) = m.beta
        StatsAPI.residuals(m::$M) = m.residuals
        StatsAPI.predict(m::$M) = m.fitted
        StatsAPI.fitted(m::$M) = m.fitted
        StatsAPI.nobs(m::$M) = length(m.y)
        StatsAPI.loglikelihood(m::$M) = m.loglik
        StatsAPI.nullloglikelihood(m::$M) = m.loglik_null
        StatsAPI.aic(m::$M) = m.aic
        StatsAPI.bic(m::$M) = m.bic
        StatsAPI.deviance(m::$M) = m.deviance
        StatsAPI.nulldeviance(m::$M) = m.null_deviance
        StatsAPI.islinear(::$M) = false
        StatsAPI.r2(m::$M) = m.pseudo_r2
    end
end

StatsAPI.vcov(m::PoissonModel) = m.vcov_mat
StatsAPI.stderror(m::PoissonModel{T}) where {T} =
    _safe_diag_se(m.vcov_mat)
StatsAPI.dof(m::PoissonModel) = count(!, _infer_omitted_mask(m.X, m.beta, m.vcov_mat))
StatsAPI.dof_residual(m::PoissonModel) = length(m.y) - StatsAPI.dof(m)

StatsAPI.vcov(m::NegBinModel) = m.vcov_mat[1:length(m.beta), 1:length(m.beta)]
StatsAPI.stderror(m::NegBinModel{T}) where {T} =
    _safe_diag_se(diag(m.vcov_mat)[1:length(m.beta)])
StatsAPI.dof(m::NegBinModel) =
    count(!, _infer_omitted_mask(m.X, m.beta, @view m.vcov_mat[1:length(m.beta), 1:length(m.beta)])) + 1
StatsAPI.dof_residual(m::NegBinModel) = length(m.y) - StatsAPI.dof(m)

function StatsAPI.confint(m::Union{PoissonModel{T},NegBinModel{T}};
                          level::Real=DEFAULT_CI_MICRO) where {T}
    lv = _validate_conf_level(level)
    se = stderror(m)
    crit = T(_conf_z(lv))
    hcat(m.beta .- crit .* se, m.beta .+ crit .* se)
end

"""
    predict(m::PoissonModel, Xnew; offset=nothing, exposure=nothing) -> Vector{T}
    predict(m::NegBinModel, Xnew; offset=nothing, exposure=nothing) -> Vector{T}

Conditional means `exp(Xnew·β + offset)` at new regressor values. `offset`/`exposure` follow
the estimator's convention; omitting both sets the offset to zero.
"""
function StatsAPI.predict(m::Union{PoissonModel{T},NegBinModel{T}}, Xnew::AbstractMatrix;
                          offset::Union{Nothing,AbstractVector}=nothing,
                          exposure::Union{Nothing,AbstractVector}=nothing) where {T}
    Xn = Matrix{T}(Xnew)
    size(Xn, 2) == length(m.beta) ||
        throw(ArgumentError("Xnew must have $(length(m.beta)) columns (got $(size(Xn, 2)))"))
    offset === nothing || exposure === nothing ||
        throw(ArgumentError("supply at most one of `offset` and `exposure`"))
    off = if exposure !== nothing
        exp_v = Vector{T}(exposure)
        length(exp_v) == size(Xn, 1) || throw(ArgumentError("offset/exposure must have length $(size(Xn, 1))"))
        all(x -> isfinite(x) && x > zero(T), exp_v) ||
            throw(ArgumentError("exposure must contain only strictly positive finite values"))
        log.(exp_v)
    elseif offset !== nothing
        o = Vector{T}(offset)
        length(o) == size(Xn, 1) || throw(ArgumentError("offset/exposure must have length $(size(Xn, 1))"))
        o
    else
        zeros(T, size(Xn, 1))
    end
    exp.(Xn * m.beta .+ off)
end

# =============================================================================
# Display
# =============================================================================

function Base.show(io::IO, m::PoissonModel{T};
                   conf_level::Real=DEFAULT_CI_MICRO) where {T}
    banner = m.converged ? nothing :
        "Warning: Convergence not achieved after $(m.iterations) iterations."
    om = _infer_omitted_mask(m.X, m.beta, m.vcov_mat)
    chi_lbl, chi_val, chi_p = _reg_lr_or_wald(
        m.beta, vcov(m), m.X, m.cov_type, m.loglik, m.loglik_null; omitted=om)
    left_pairs = Pair{String,Any}[
        "Dependent variable"  => m.depvar,
        "Estimator"           => "Poisson (log link)",
        "Cov. type"           => _label(m.cov_type),
        "Offset"              => (m.offset === nothing ? "None" : "Yes"),
        "Converged"           => _yesno(m.converged),
        "Iterations"          => m.iterations,
        "Log-likelihood"      => _fmt(m.loglik),
        "Null log-likelihood" => _fmt(m.loglik_null),
    ]
    right_pairs = Pair{String,Any}[
        "Number of obs"          => nobs(m),
        chi_lbl                  => chi_val,
        "Prob > χ²"              => chi_p,
        "Pseudo R² (McFadden)"   => _fmt(m.pseudo_r2),
        "Deviance / Null"        => "$(_fmt(m.deviance)) / $(_fmt(m.null_deviance))",
        "AIC / BIC"              => "$(_fmt(m.aic)) / $(_fmt(m.bic))",
    ]
    _estimation_header(io, "Poisson Regression", left_pairs, right_pairs;
                       banner_warning=banner)
    _coef_table(io, "Coefficients", _display_intercept.(m.varnames), m.beta, stderror(m);
                dist=:z, level=conf_level, omitted_rows=any(om) ? findall(om) : nothing)
    _sig_legend(io)
end

function Base.show(io::IO, m::NegBinModel{T};
                   conf_level::Real=DEFAULT_CI_MICRO) where {T}
    banner = m.converged ? nothing :
        "Warning: Convergence not achieved after $(m.iterations) iterations."
    k_b = length(m.beta)
    om = _infer_omitted_mask(m.X, m.beta, @view m.vcov_mat[1:k_b, 1:k_b])
    chi_lbl, chi_val, chi_p = _reg_lr_or_wald(
        m.beta, vcov(m), m.X, m.cov_type, m.loglik, m.loglik_null; omitted=om)
    left_pairs = Pair{String,Any}[
        "Dependent variable"  => m.depvar,
        "Estimator"           => "Negative Binomial 2 (log link)",
        "Cov. type"           => _label(m.cov_type),
        "Offset"              => (m.offset === nothing ? "None" : "Yes"),
        "Converged"           => _yesno(m.converged),
        "Iterations"          => m.iterations,
        "Log-likelihood"      => _fmt(m.loglik),
        "Null log-likelihood" => _fmt(m.loglik_null),
    ]
    right_pairs = Pair{String,Any}[
        "Number of obs"          => nobs(m),
        chi_lbl                  => chi_val,
        "Prob > χ²"              => chi_p,
        "Pseudo R² (McFadden)"   => _fmt(m.pseudo_r2),
        "alpha / theta"          => "$(_fmt(m.alpha)) / $(_fmt(one(T) / m.alpha))",
        "Deviance / Null"        => "$(_fmt(m.deviance)) / $(_fmt(m.null_deviance))",
        "AIC / BIC"              => "$(_fmt(m.aic)) / $(_fmt(m.bic))",
    ]
    _estimation_header(io, "Negative Binomial Regression", left_pairs, right_pairs;
                       banner_warning=banner)
    _coef_table(io, "Coefficients", _display_intercept.(m.varnames), m.beta, stderror(m);
                dist=:z, level=conf_level, omitted_rows=any(om) ? findall(om) : nothing)
    _coef_table(io, "Dispersion", ["alpha"], [m.alpha], [m.alpha_se];
                dist=:z, level=conf_level)
    _sig_legend(io)
end

function Base.show(io::IO, r::DispersionTest{T}) where {T}
    nb1_stars = _significance_stars(r.nb1.p_value)
    nb1_t_cell = isempty(nb1_stars) ? _fmt(r.nb1.t_stat) : string(_fmt(r.nb1.t_stat), " ", nb1_stars)
    base_concl = _graded_test_conclusion(pvalue=r.nb2.p_value)
    concl = if r.nb2.p_value < T(0.10)
        r.nb2.alpha > zero(T) ?
            string(base_concl, " — overdispersion detected; prefer estimate_negbin") :
            string(base_concl, " — underdispersion detected")
    else
        string(base_concl, " — Poisson is adequate")
    end
    _hypothesis_test_table(io, "Cameron-Trivedi (1990) Overdispersion Test";
        h0 = "Equidispersion (α = 0, Var[y|x] = μ)",
        h1 = "Over- or underdispersion (α ≠ 0)",
        spec_rows = Pair{String,Any}[
            "Observations" => r.n,
        ],
        statistic = r.nb2.t_stat,
        stat_label = "NB2 t statistic (Var = μ + αμ²)",
        dist_label = "N(0,1)",
        pvalue = r.nb2.p_value,
        extra_rows = Pair{String,Any}[
            "NB2 α̂ (Std.Err.)" => string(_fmt(r.nb2.alpha), " (", _fmt(r.nb2.se), ")"),
            "NB1 t statistic (Var = (1+α)μ)" => nb1_t_cell,
            "NB1 α̂ (Std.Err.)" => string(_fmt(r.nb1.alpha), " (", _fmt(r.nb1.se), ")"),
            "NB1 P-value" => _format_pvalue(r.nb1.p_value),
        ],
        conclusion = concl,
        reject_direction = :abs,
    )
end
