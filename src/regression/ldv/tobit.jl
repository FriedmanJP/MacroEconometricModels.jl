# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Censored (Tobit) and truncated-normal regression by maximum likelihood.

Type-I Tobit (Tobin 1958) is fit for the normal case in the globally concave Olsen (1978)
reparameterization δ = β/σ, γ = 1/σ (optimized as `(δ, log γ)`), then back-transformed to
`(β, σ)` with delta-method standard errors. Logistic and extreme-value Tobit variants are fit
directly in `(β, log σ)`. Truncated regression uses the Hausman–Wise (1977) truncated-normal
log-likelihood. Marginal effects follow the McDonald–Moffitt (1980) decomposition.

The truncated-normal moment helpers `_mills` (inverse Mills ratio) and `_lambda` (two-sided
truncation hazard) are shared with the Heckman selection model (EV-18, `heckman.jl`).
"""


# =============================================================================
# Shared truncated-normal moment helpers (reused by heckman.jl, EV-18)
# =============================================================================

"""
    _mills(a) -> φ(a) / Φ(a)

Inverse Mills ratio (lower-tail): the hazard `φ(a)/Φ(a)` of the standard normal, where `φ`
is the pdf and `Φ` the cdf. Equals `E[z | z > -a]` for `z ~ N(0,1)` and is the standard
selection-correction term in the Heckman (1979) model. Evaluated via `logpdf`/`logcdf` so it
stays finite far into the left tail (`Φ(a) → 0`) instead of overflowing to `0/0`.
"""
function _mills(a::T) where {T<:AbstractFloat}
    N = Normal(zero(T), one(T))
    exp(logpdf(N, a) - logcdf(N, a))
end
_mills(a::Real) = _mills(float(a))

"""
    _lambda(a, b) -> (φ(a) - φ(b)) / (Φ(b) - Φ(a))

Two-sided truncated-normal hazard. For `z ~ N(0,1)` truncated to `(a, b)`,
`E[z | a < z < b] = (φ(a) - φ(b)) / (Φ(b) - Φ(a))`. With `b = +∞` this reduces to the
lower-truncation term `φ(a)/Φ(-a) = _mills(-a)`; with `a = -∞` to `-φ(b)/Φ(b) = -_mills(b)`.
Used for the mean of a doubly truncated normal in Tobit conditional marginal effects and by
the Heckman model. The denominator is floored at `√eps` to avoid division by zero under heavy
truncation.
"""
function _lambda(a::T, b::T) where {T<:AbstractFloat}
    N = Normal(zero(T), one(T))
    denom = cdf(N, b) - cdf(N, a)
    denom = max(denom, sqrt(eps(T)))
    (pdf(N, a) - pdf(N, b)) / denom
end
_lambda(a::Real, b::Real) = (p = promote(float(a), float(b)); _lambda(p[1], p[2]))

# =============================================================================
# TobitModel — Type-I censored regression
# =============================================================================

"""
    TobitModel{T} <: StatsAPI.RegressionModel

Type-I Tobit (censored) regression estimated by maximum likelihood. See [`estimate_tobit`](@ref).

# Fields
- `y`, `X` — response and regressor matrix (include an intercept column in `X`).
- `beta::Vector{T}` — slope coefficients on the latent index `x'β`.
- `sigma::T` — latent-error standard deviation.
- `vcov_mat::Matrix{T}` — joint `(k+1)×(k+1)` covariance of `(β, σ)` (σ last); `stderror`
  returns the first `k` (the β block).
- `sigma_se::T` — delta-method standard error of `σ`.
- `residuals`, `fitted` — `y - Xβ` and the latent index `Xβ`.
- `loglik`, `aic`, `bic` — maximized log-likelihood and information criteria (params = k+1).
- `lower::T`, `upper::T` — censoring thresholds (`-Inf`/`Inf` for one-sided).
- `n_censored_left::Int`, `n_censored_right::Int` — censored-observation counts.
- `dist::Symbol` — latent error law: `:normal` (default, Olsen-reparameterized), `:logistic`,
  or `:extreme_value`.
- `varnames::Vector{String}`, `method::Symbol` (`:tobit`), `converged::Bool`, `depvar::String`, `cov_type::Symbol` (`:mle`, `:hc0`–`:hc3`, or `:cluster`).

# References
- Tobin, J. (1958). *Econometrica* 26(1), 24-36.
- Olsen, R. J. (1978). *Econometrica* 46(5), 1211-1215.
- McDonald, J. F. & Moffitt, R. A. (1980). *Review of Economics and Statistics* 62(2), 318-321.
"""
struct TobitModel{T<:AbstractFloat} <: StatsAPI.RegressionModel
    y::Vector{T}
    X::Matrix{T}
    beta::Vector{T}
    sigma::T
    vcov_mat::Matrix{T}
    sigma_se::T
    residuals::Vector{T}
    fitted::Vector{T}
    loglik::T
    aic::T
    bic::T
    lower::T
    upper::T
    n_censored_left::Int
    n_censored_right::Int
    dist::Symbol
    varnames::Vector{String}
    method::Symbol
    converged::Bool
    depvar::String
    cov_type::Symbol
end

TobitModel{T}(y, X, beta, sigma, vcov_mat, sigma_se, residuals, fitted, loglik,
              aic, bic, lower, upper, n_censored_left, n_censored_right, dist,
              varnames, method, converged) where {T<:AbstractFloat} =
    TobitModel{T}(y, X, beta, sigma, vcov_mat, sigma_se, residuals, fitted, loglik,
                  aic, bic, lower, upper, n_censored_left, n_censored_right, dist,
                  varnames, method, converged, "y", :mle)

TobitModel{T}(y, X, beta, sigma, vcov_mat, sigma_se, residuals, fitted, loglik,
              aic, bic, lower, upper, n_censored_left, n_censored_right, dist,
              varnames, method, converged, depvar) where {T<:AbstractFloat} =
    TobitModel{T}(y, X, beta, sigma, vcov_mat, sigma_se, residuals, fitted, loglik,
                  aic, bic, lower, upper, n_censored_left, n_censored_right, dist,
                  varnames, method, converged, depvar, :mle)

TobitModel(y, X, beta, sigma, vcov_mat, sigma_se, residuals, fitted, loglik,
           aic, bic, lower, upper, n_censored_left, n_censored_right, dist,
           varnames, method, converged) =
    TobitModel{eltype(y)}(y, X, beta, sigma, vcov_mat, sigma_se, residuals, fitted, loglik,
                          aic, bic, lower, upper, n_censored_left, n_censored_right, dist,
                          varnames, method, converged)

TobitModel(y, X, beta, sigma, vcov_mat, sigma_se, residuals, fitted, loglik,
           aic, bic, lower, upper, n_censored_left, n_censored_right, dist,
           varnames, method, converged, depvar) =
    TobitModel{eltype(y)}(y, X, beta, sigma, vcov_mat, sigma_se, residuals, fitted, loglik,
                          aic, bic, lower, upper, n_censored_left, n_censored_right, dist,
                          varnames, method, converged, depvar)

"""
    TruncRegModel{T} <: StatsAPI.RegressionModel

Truncated-normal regression estimated by maximum likelihood (Hausman & Wise 1977). Every
observation is assumed drawn from `N(x'β, σ²)` truncated to `(lower, upper)`; there is no
censored contribution. See [`estimate_truncreg`](@ref).

# Fields
- `y::Vector{T}`: observed response values strictly inside `(lower, upper)`.
- `X::Matrix{T}`: ``n \\times k`` regressor matrix.
- `beta::Vector{T}`: estimated slope coefficients.
- `sigma::T`: estimated error standard deviation ``\\hat{\\sigma}``.
- `vcov_mat::Matrix{T}`: joint ``(k+1) \\times (k+1)`` covariance of `(beta, sigma)`.
- `sigma_se::T`: delta-method standard error of `sigma`.
- `residuals::Vector{T}`: raw residuals ``y - X\\hat{\\beta}``.
- `fitted::Vector{T}`: linear predictor values ``X\\hat{\\beta}``.
- `loglik::T`: maximized truncated-normal log-likelihood.
- `aic::T`: Akaike Information Criterion.
- `bic::T`: Bayesian Information Criterion.
- `lower::T`: lower truncation bound.
- `upper::T`: upper truncation bound.
- `n_truncated::Int`: number of observations lying inside `(lower, upper)` (`nobs`).
- `dist::Symbol`: error distribution (`:normal`).
- `varnames::Vector{String}`: regressor display names.
- `method::Symbol`: estimator identifier (`:truncreg`).
- `converged::Bool`: optimizer convergence flag.
- `depvar::String`: dependent variable display name.
- `cov_type::Symbol`: covariance estimator (`:mle`, `:hc0`–`:hc3`, or `:cluster`).

# References
- Hausman, J. A. & Wise, D. A. (1977). *Econometrica* 45(4), 919-938.
"""
struct TruncRegModel{T<:AbstractFloat} <: StatsAPI.RegressionModel
    y::Vector{T}
    X::Matrix{T}
    beta::Vector{T}
    sigma::T
    vcov_mat::Matrix{T}
    sigma_se::T
    residuals::Vector{T}
    fitted::Vector{T}
    loglik::T
    aic::T
    bic::T
    lower::T
    upper::T
    n_truncated::Int
    dist::Symbol
    varnames::Vector{String}
    method::Symbol
    converged::Bool
    depvar::String
    cov_type::Symbol
end

TruncRegModel{T}(y, X, beta, sigma, vcov_mat, sigma_se, residuals, fitted, loglik,
                 aic, bic, lower, upper, n_truncated, dist, varnames, method,
                 converged) where {T<:AbstractFloat} =
    TruncRegModel{T}(y, X, beta, sigma, vcov_mat, sigma_se, residuals, fitted, loglik,
                     aic, bic, lower, upper, n_truncated, dist, varnames, method,
                     converged, "y", :mle)

TruncRegModel{T}(y, X, beta, sigma, vcov_mat, sigma_se, residuals, fitted, loglik,
                 aic, bic, lower, upper, n_truncated, dist, varnames, method,
                 converged, depvar) where {T<:AbstractFloat} =
    TruncRegModel{T}(y, X, beta, sigma, vcov_mat, sigma_se, residuals, fitted, loglik,
                     aic, bic, lower, upper, n_truncated, dist, varnames, method,
                     converged, depvar, :mle)

TruncRegModel(y, X, beta, sigma, vcov_mat, sigma_se, residuals, fitted, loglik,
              aic, bic, lower, upper, n_truncated, dist, varnames, method, converged) =
    TruncRegModel{eltype(y)}(y, X, beta, sigma, vcov_mat, sigma_se, residuals, fitted, loglik,
                             aic, bic, lower, upper, n_truncated, dist, varnames, method, converged)

TruncRegModel(y, X, beta, sigma, vcov_mat, sigma_se, residuals, fitted, loglik,
              aic, bic, lower, upper, n_truncated, dist, varnames, method, converged, depvar) =
    TruncRegModel{eltype(y)}(y, X, beta, sigma, vcov_mat, sigma_se, residuals, fitted, loglik,
                             aic, bic, lower, upper, n_truncated, dist, varnames, method, converged, depvar)

# =============================================================================
# Log-likelihoods
# =============================================================================

# Standardized latent-error distribution for a given `dist` symbol.
# `T` may be a ForwardDiff.Dual (hence `<:Real`, not `<:AbstractFloat`) during autodiff.
function _tobit_stddist(dist::Symbol, ::Type{T}) where {T<:Real}
    dist === :normal        ? Normal(zero(T), one(T)) :
    dist === :logistic      ? Logistic(zero(T), one(T)) :
    dist === :extreme_value ? Gumbel(zero(T), one(T)) :
    throw(ArgumentError("dist must be :normal, :logistic, or :extreme_value; got :$dist"))
end

# Tobit log-likelihood at (β, σ) for arbitrary lower/upper and standardized error law `D`.
# Uncensored: log[(1/σ) f((y-x'β)/σ)];  left-censored (y≤lower): log F((lower-x'β)/σ);
# right-censored (y≥upper): log[1 - F((upper-x'β)/σ)] = logccdf.
function _tobit_loglik(beta::AbstractVector{S}, sigma::S, y::Vector{T}, X::Matrix{T},
                       lower::T, upper::T, D) where {S,T<:AbstractFloat}
    n = length(y)
    ll = zero(S)
    logsig = log(sigma)
    @inbounds for i in 1:n
        xb = zero(S)
        for j in 1:length(beta)
            xb += X[i, j] * beta[j]
        end
        yi = y[i]
        if isfinite(lower) && yi <= lower
            ll += logcdf(D, (S(lower) - xb) / sigma)
        elseif isfinite(upper) && yi >= upper
            ll += logccdf(D, (S(upper) - xb) / sigma)
        else
            r = (S(yi) - xb) / sigma
            ll += logpdf(D, r) - logsig
        end
    end
    ll
end

# Normal-Tobit negative log-likelihood in the Olsen (1978) space params = [δ; η], γ = exp(η),
# β = δ/γ = δ·σ, σ = 1/γ. Globally concave in (δ, γ); we optimize (δ, log γ).
function _tobit_negll_olsen(params::AbstractVector{S}, y::Vector{T}, X::Matrix{T},
                            lower::T, upper::T) where {S,T<:AbstractFloat}
    k = size(X, 2)
    delta = @view params[1:k]
    eta = params[k+1]                # η = log γ
    gamma = exp(eta)                 # γ = 1/σ > 0
    N = Normal(zero(S), one(S))
    n = length(y)
    ll = zero(S)
    @inbounds for i in 1:n
        xd = zero(S)
        for j in 1:k
            xd += X[i, j] * delta[j]
        end
        yi = y[i]
        if isfinite(lower) && yi <= lower
            ll += logcdf(N, gamma * S(lower) - xd)
        elseif isfinite(upper) && yi >= upper
            ll += logccdf(N, gamma * S(upper) - xd)
        else
            # log[(1/σ)φ((y-x'β)/σ)] = log γ + log φ(γy - x'δ) = η + logφ(γy - x'δ)
            ll += eta + logpdf(N, gamma * S(yi) - xd)
        end
    end
    -ll
end

# Direct (β, log σ) negative log-likelihood for logistic / extreme-value Tobit.
function _tobit_negll_direct(params::AbstractVector{S}, y::Vector{T}, X::Matrix{T},
                             lower::T, upper::T, dist::Symbol) where {S,T<:AbstractFloat}
    k = size(X, 2)
    beta = @view params[1:k]
    sigma = exp(params[k+1])
    D = _tobit_stddist(dist, S)
    -_tobit_loglik(beta, sigma, y, X, lower, upper, D)
end

# Overflow/cancellation-free log(1 - exp(x)) for x < 0 (Mächler 2012), ForwardDiff-safe.
@inline function _log1mexp(x::S) where {S<:Real}
    x < -S(700) && return zero(S)
    x < -S(0.6931471805599453) ? log1p(-exp(x)) : log(-expm1(x))
end

# Log-space log(Φ(b) - Φ(a)) for a < b, avoiding both deep-tail underflow AND narrow-interval
# (0.5 - 0.5) catastrophic cancellation when σ is large during line search (ForwardDiff-safe).
function _log_norm_cdf_diff(a::S, b::S, ::Type{T}) where {S<:Real,T<:AbstractFloat}
    N = Normal(zero(S), one(S))
    m = S(0.5) * (a + b)
    h = S(0.5) * (b - a)
    # Narrow interval (e.g. huge σ trial step or tiny U-L): exact 4th-order midpoint Taylor
    # expansion ∫_{m-h}^{m+h} φ(t) dt = 2h·φ(m)·[1 + ((m²-1)/6)h² + ((m⁴-6m²+3)/120)h⁴].
    # Accurate to < 5e-15 at the cutoff, cancellation-free, and smooth to arbitrary AD order.
    if h * (one(S) + abs(m)) < S(1e-2)
        m2 = m * m
        h2 = h * h
        c2 = (m2 - one(S)) / S(6)
        c4 = (m2 * (m2 - S(6)) + S(3)) / S(120)
        return logpdf(N, m) + log(b - a) + log1p(h2 * (c2 + h2 * c4))
    elseif a >= zero(S)
        lca = logccdf(N, a)
        lcb = logccdf(N, b)
        return lcb < lca ? lca + _log1mexp(lcb - lca) : logpdf(N, m) + log(b - a)
    elseif b <= zero(S)
        la = logcdf(N, a)
        lb = logcdf(N, b)
        return la < lb ? lb + _log1mexp(la - lb) : logpdf(N, m) + log(b - a)
    else
        # a < 0 < b with h*(1+|m|) >= 1e-2 => b - a >= 0.0198, strictly bounded away from 0.
        return log(cdf(N, b) - cdf(N, a))
    end
end

# Truncated-normal (Hausman–Wise) negative log-likelihood in (β, log σ).
# ℓ_i = log[(1/σ)φ(r_i)] - log[Φ((U-x'β)/σ) - Φ((L-x'β)/σ)].
function _truncreg_negll(params::AbstractVector{S}, y::Vector{T}, X::Matrix{T},
                         lower::T, upper::T) where {S,T<:AbstractFloat}
    k = size(X, 2)
    beta = @view params[1:k]
    logsig = params[k+1]
    abs(logsig) > S(300) && return S(Inf)
    sigma = exp(logsig)
    (!isfinite(sigma) || sigma <= zero(S)) && return S(Inf)
    N = Normal(zero(S), one(S))
    n = length(y)
    ll = zero(S)
    @inbounds for i in 1:n
        xb = zero(S)
        for j in 1:k
            xb += X[i, j] * beta[j]
        end
        r = (S(y[i]) - xb) / sigma
        # log-denominator = log P(lower < y* < upper): tail-stable log-space in all cases.
        if !isfinite(upper)
            logdenom = logccdf(N, (S(lower) - xb) / sigma)          # 1 - Φ(a)
        elseif !isfinite(lower)
            logdenom = logcdf(N, (S(upper) - xb) / sigma)           # Φ(b)
        else
            a = (S(lower) - xb) / sigma
            b = (S(upper) - xb) / sigma
            logdenom = _log_norm_cdf_diff(a, b, T)
        end
        ll += logpdf(N, r) - logsig - logdenom
    end
    -ll
end

# Single-observation log-likelihoods for robust / cluster-robust score sandwiches.
function _tobit_obs_ll_olsen(params::AbstractVector{S}, yi::T, xi::AbstractVector{T},
                             lower::T, upper::T) where {S,T<:AbstractFloat}
    k = length(xi)
    delta = @view params[1:k]
    eta = params[k + 1]
    gamma = exp(eta)
    N = Normal(zero(S), one(S))
    xd = zero(S)
    @inbounds for j in 1:k
        xd += xi[j] * delta[j]
    end
    if isfinite(lower) && yi <= lower
        return logcdf(N, gamma * S(lower) - xd)
    elseif isfinite(upper) && yi >= upper
        return logccdf(N, gamma * S(upper) - xd)
    else
        return eta + logpdf(N, gamma * S(yi) - xd)
    end
end

function _tobit_obs_ll_direct(params::AbstractVector{S}, yi::T, xi::AbstractVector{T},
                              lower::T, upper::T, dist::Symbol) where {S,T<:AbstractFloat}
    k = length(xi)
    beta = @view params[1:k]
    sigma = exp(params[k + 1])
    D = _tobit_stddist(dist, S)
    xb = zero(S)
    @inbounds for j in 1:k
        xb += xi[j] * beta[j]
    end
    if isfinite(lower) && yi <= lower
        return logcdf(D, (S(lower) - xb) / sigma)
    elseif isfinite(upper) && yi >= upper
        return logccdf(D, (S(upper) - xb) / sigma)
    else
        return logpdf(D, (S(yi) - xb) / sigma) - log(sigma)
    end
end

function _truncreg_obs_ll(params::AbstractVector{S}, yi::T, xi::AbstractVector{T},
                          lower::T, upper::T) where {S,T<:AbstractFloat}
    k = length(xi)
    beta = @view params[1:k]
    logsig = params[k + 1]
    sigma = exp(logsig)
    N = Normal(zero(S), one(S))
    xb = zero(S)
    @inbounds for j in 1:k
        xb += xi[j] * beta[j]
    end
    r = (S(yi) - xb) / sigma
    logdenom = if !isfinite(upper)
        logccdf(N, (S(lower) - xb) / sigma)
    elseif !isfinite(lower)
        logcdf(N, (S(upper) - xb) / sigma)
    else
        _log_norm_cdf_diff((S(lower) - xb) / sigma, (S(upper) - xb) / sigma, T)
    end
    return logpdf(N, r) - logsig - logdenom
end

function _mle_score_sandwich(Vp::Matrix{T}, S_mat::Matrix{T}, cov_type::Symbol,
                             clusters::Union{Nothing,AbstractVector}) where {T<:AbstractFloat}
    n, P = size(S_mat)
    B = if cov_type === :cluster
        _score_cluster_meat(S_mat, clusters; df_corr=true)[1]
    elseif cov_type === :hc1
        (T(n) / T(max(n - P, 1))) .* (S_mat' * S_mat)
    else
        S_mat' * S_mat
    end
    return Vp * B * Vp
end

# =============================================================================
# estimate_tobit
# =============================================================================

"""
    estimate_tobit(y, X; lower=0.0, upper=Inf, dist=:normal, varnames=nothing,
                   max_iter=1000, tol=default_abstol(T), depvar="y") -> TobitModel{T}

Estimate a Type-I Tobit (censored) regression by maximum likelihood.

Observations with `y ≤ lower` are treated as left-censored, `y ≥ upper` as right-censored, and
the remainder as uncensored. Supports one-sided (`lower=0, upper=Inf`, the classic Tobit),
upper-only (`lower=-Inf`), and two-sided (both finite) censoring.

# Algorithm
For `dist=:normal` the likelihood is maximized in the globally concave Olsen (1978)
reparameterization `δ = β/σ`, `γ = 1/σ` (optimized as `(δ, log γ)` via `Optim.LBFGS` with
forward-mode autodiff), then back-transformed to `β = δ/γ`, `σ = 1/γ`. Standard errors come
from the delta method applied to the inverse observed-information matrix. `dist=:logistic` and
`dist=:extreme_value` skip the Olsen step and optimize `(β, log σ)` directly.

# Arguments
- `y::AbstractVector` — response (converted to `Float64` internally if needed).
- `X::AbstractMatrix` — `n × k` regressors; include a constant column for an intercept.

# Keyword Arguments
- `lower::Real=0.0` — left-censoring threshold (`-Inf` for no left censoring).
- `upper::Real=Inf` — right-censoring threshold (`Inf` for no right censoring).
- `dist::Symbol=:normal` — error distribution (`:normal`, `:logistic`, or `:extreme_value`).
- `cov_type::Symbol=:mle` — covariance estimator (`:mle`, `:ols`, `:hc0`, `:hc1`, or `:cluster`).
- `clusters::Union{Nothing,AbstractVector}=nothing` — cluster assignments (required when `cov_type == :cluster`).
- `varnames::Union{Nothing,Vector{String}}=nothing` — coefficient names (auto-generated if `nothing`).
- `max_iter::Int=1000` — maximum optimizer iterations.
- `tol::Real=default_abstol(T)` — gradient convergence tolerance.
- `collinearity::Symbol=:omit` — rank-deficiency handling (`:omit` to drop collinear columns or `:error` to throw `SingularSystemError`).
- `depvar::String="y"` — dependent variable display name.

# Returns
[`TobitModel`](@ref). Use [`marginal_effects`](@ref) for the McDonald–Moffitt decomposition.

# Examples
```julia
using MacroEconometricModels
ystar = 0.4 .+ randn(200)
y = max.(ystar, 0.0)                    # left-censored at 0
X = hcat(ones(200), randn(200))
m = estimate_tobit(y, X; lower=0.0, varnames=["const", "x1"])
report(m)
```

# References
- Tobin, J. (1958). *Econometrica* 26(1), 24-36.
- Olsen, R. J. (1978). *Econometrica* 46(5), 1211-1215.
"""
function estimate_tobit(y::AbstractVector{T}, X::AbstractMatrix{T};
                        lower::Real=0.0, upper::Real=Inf, dist::Symbol=:normal,
                        cov_type::Symbol=:mle,
                        clusters::Union{Nothing,AbstractVector}=nothing,
                        varnames::Union{Nothing,Vector{String}}=nothing,
                        max_iter::Int=1000, tol::Real=default_abstol(T),
                        collinearity::Symbol=:omit,
                        depvar::String="y") where {T<:AbstractFloat}
    _validate_data(y, "y")
    _validate_data(X, "X")
    n = length(y)
    k = size(X, 2)
    size(X, 1) == n || throw(ArgumentError("X must have $n rows (got $(size(X, 1)))"))
    n > k + 1 || throw(ArgumentError("Need n > k + 1 (n=$n, k=$k; k+1 parameters including sigma)"))
    L = T(lower); U = T(upper)
    L < U || throw(ArgumentError("lower ($L) must be < upper ($U)"))
    dist in (:normal, :logistic, :extreme_value) ||
        throw(ArgumentError("dist must be :normal, :logistic, or :extreme_value; got :$dist"))
    cov_type in (:mle, :ols, :hc0, :hc1, :cluster) ||
        throw(ArgumentError("cov_type must be :mle, :ols, :hc0, :hc1, or :cluster; got :$cov_type"))
    if cov_type === :cluster
        clusters === nothing && throw(ArgumentError("clusters required for :cluster cov_type"))
        length(clusters) == n || throw(ArgumentError("clusters must have length $n"))
    end

    yv = Vector{T}(y)
    Xm = Matrix{T}(X)
    vn = something(varnames, ["x$i" for i in 1:k])
    length(vn) == k || throw(ArgumentError("varnames must have length $k"))

    keep_mask, omitted_names, cond_est = _resolve_collinearity(Xm, vn, collinearity;
                                                               caller="estimate_tobit")
    keep_idx = findall(keep_mask)
    k_eff = length(keep_idx)
    k_eff == 0 && throw(SingularSystemError(
        "estimate_tobit: all regressor columns are zero or linearly dependent.";
        cond=cond_est, collinear_vars=omitted_names))
    X_fit = k_eff == k ? Xm : Xm[:, keep_idx]

    n_left  = isfinite(L) ? count(<=(L), yv) : 0
    n_right = isfinite(U) ? count(>=(U), yv) : 0
    n_uncensored = n - n_left - n_right
    n_uncensored > 0 || throw(ArgumentError(
        "Tobit estimation requires at least one uncensored observation strictly inside ($L, $U) (all $n observations are censored)"))

    # ---- Starting values from OLS ----
    beta0 = X_fit \ yv
    resid0 = yv .- X_fit * beta0
    sigma0 = max(std(resid0), sqrt(eps(T)))

    # ---- Optimize ----
    is_mle_cov = (cov_type === :mle || cov_type === :ols)
    if dist === :normal
        # Olsen space: params = [δ; η], δ = β/σ, η = log(1/σ)
        p0 = vcat(beta0 ./ sigma0, log(one(T) / sigma0))
        obj = p -> _tobit_negll_olsen(p, yv, X_fit, L, U)
        res = _minimize_unconstrained(obj, p0;
            method=:lbfgs, ad=:forward, iterations=max_iter, g_tol=T(tol))
        p̂ = res.minimizer
        δ̂ = p̂[1:k_eff]; η̂ = p̂[k_eff+1]; γ̂ = exp(η̂)
        σ̂ = one(T) / γ̂
        β̂_fit = δ̂ ./ γ̂
        # Observed information in (δ, η) space → covariance
        H = ForwardDiff.hessian(obj, p̂)
        Vp = Matrix{T}(robust_inv(H))
        Vp_use = if is_mle_cov
            Vp
        else
            S_mat = Matrix{T}(undef, n, k_eff + 1)
            @inbounds for i in 1:n
                xi = @view X_fit[i, :]
                yi = yv[i]
                S_mat[i, :] .= ForwardDiff.gradient(
                    p -> _tobit_obs_ll_olsen(p, yi, xi, L, U), p̂)
            end
            _mle_score_sandwich(Vp, S_mat, cov_type, clusters)
        end
        # Jacobian J = ∂(β, σ)/∂(δ, η):  β_j = δ_j e^{-η},  σ = e^{-η}
        #   ∂β_j/∂δ_l = (l==j) e^{-η} = (l==j) σ ;  ∂β_j/∂η = -δ_j e^{-η} = -β_j
        #   ∂σ/∂δ_l   = 0                          ;  ∂σ/∂η   = -e^{-η}   = -σ
        J = zeros(T, k_eff + 1, k_eff + 1)
        for j in 1:k_eff
            J[j, j] = σ̂
            J[j, k_eff+1] = -β̂_fit[j]
        end
        J[k_eff+1, k_eff+1] = -σ̂
        V_fit = Symmetric(J * Vp_use * J')
    else
        # Direct (β, log σ) space
        p0 = vcat(beta0, log(sigma0))
        obj = p -> _tobit_negll_direct(p, yv, X_fit, L, U, dist)
        res = _minimize_unconstrained(obj, p0;
            method=:lbfgs, ad=:forward, iterations=max_iter, g_tol=T(tol))
        p̂ = res.minimizer
        β̂_fit = p̂[1:k_eff]; σ̂ = exp(p̂[k_eff+1])
        H = ForwardDiff.hessian(obj, p̂)
        Vp = Matrix{T}(robust_inv(H))
        Vp_use = if is_mle_cov
            Vp
        else
            S_mat = Matrix{T}(undef, n, k_eff + 1)
            @inbounds for i in 1:n
                xi = @view X_fit[i, :]
                yi = yv[i]
                S_mat[i, :] .= ForwardDiff.gradient(
                    p -> _tobit_obs_ll_direct(p, yi, xi, L, U, dist), p̂)
            end
            _mle_score_sandwich(Vp, S_mat, cov_type, clusters)
        end
        # J: β identity, σ = e^{logσ} ⇒ ∂σ/∂logσ = σ
        J = Matrix{T}(I, k_eff + 1, k_eff + 1)
        J[k_eff+1, k_eff+1] = σ̂
        V_fit = Symmetric(J * Vp_use * J')
    end

    β̂ = zeros(T, k)
    β̂[keep_idx] .= β̂_fit
    Vfull = zeros(T, k + 1, k + 1)
    idx_v = vcat(keep_idx, k + 1)
    Vfull[idx_v, idx_v] .= Matrix{T}(V_fit)
    converged = res.converged
    converged || _warn_nonconvergence("estimate_tobit", res.iterations, max_iter)
    fitted = X_fit * β̂_fit
    resid = yv .- fitted

    D = _tobit_stddist(dist, T)
    loglik = _tobit_loglik(β̂_fit, σ̂, yv, X_fit, L, U, D)
    npar = k_eff + 1
    aic = -2 * loglik + 2 * T(npar)
    bic = -2 * loglik + log(T(n)) * T(npar)
    sigma_se = _safe_diag_se(T[Vfull[k+1, k+1]])[1]

    TobitModel{T}(yv, Xm, β̂, σ̂, Vfull, sigma_se, resid, fitted,
                  loglik, aic, bic, L, U, n_left, n_right, dist, vn, :tobit, converged, depvar, cov_type)
end

estimate_tobit(y::AbstractVector, X::AbstractMatrix; kwargs...) =
    estimate_tobit(Float64.(y), Float64.(X); kwargs...)

# =============================================================================
# estimate_truncreg
# =============================================================================

"""
    estimate_truncreg(y, X; lower=0.0, upper=Inf, varnames=nothing,
                      max_iter=1000, tol=default_abstol(T), depvar="y") -> TruncRegModel{T}

Estimate a truncated-normal regression by maximum likelihood (Hausman & Wise 1977). Unlike
Tobit, the sample is *truncated*: only observations with `lower < y < upper` are observed, and
there is no censored mass. All `y` must lie strictly inside `(lower, upper)` or an error is
thrown.

Optimizes `(β, log σ)` with `Optim.LBFGS` and forward-mode autodiff; delta-method SEs.

# Arguments
- `y::AbstractVector{T}` — response values strictly inside `(lower, upper)`.
- `X::AbstractMatrix{T}` — `n × k` regressor matrix (include a constant column for an intercept).

# Keyword Arguments
- `lower::Real=0.0` — lower truncation bound (`-Inf` for no lower truncation).
- `upper::Real=Inf` — upper truncation bound (`Inf` for no upper truncation).
- `cov_type::Symbol=:mle` — covariance estimator (`:mle`, `:ols`, `:hc0`, `:hc1`, or `:cluster`).
- `clusters::Union{Nothing,AbstractVector}=nothing` — cluster assignments (required when `cov_type == :cluster`).
- `varnames::Union{Nothing,Vector{String}}=nothing` — coefficient names (auto-generated if `nothing`).
- `max_iter::Int=1000` — maximum optimizer iterations.
- `tol::Real=default_abstol(T)` — gradient convergence tolerance.
- `collinearity::Symbol=:omit` — rank-deficiency handling (`:omit` to drop collinear columns or `:error` to throw `SingularSystemError`).
- `depvar::String="y"` — dependent variable display name.

# Examples
```julia
using MacroEconometricModels
ystar = 0.4 .+ randn(500); X = hcat(ones(500), randn(500))
keep = ystar .> 0
m = estimate_truncreg(ystar[keep], X[keep, :]; lower=0.0, varnames=["const", "x1"])
report(m)
```

# References
- Hausman, J. A. & Wise, D. A. (1977). *Econometrica* 45(4), 919-938.
"""
function estimate_truncreg(y::AbstractVector{T}, X::AbstractMatrix{T};
                           lower::Real=0.0, upper::Real=Inf,
                           cov_type::Symbol=:mle,
                           clusters::Union{Nothing,AbstractVector}=nothing,
                           varnames::Union{Nothing,Vector{String}}=nothing,
                           max_iter::Int=1000, tol::Real=default_abstol(T),
                           collinearity::Symbol=:omit,
                           depvar::String="y") where {T<:AbstractFloat}
    _validate_data(y, "y")
    _validate_data(X, "X")
    n = length(y)
    k = size(X, 2)
    size(X, 1) == n || throw(ArgumentError("X must have $n rows (got $(size(X, 1)))"))
    n > k + 1 || throw(ArgumentError("Need n > k + 1 (n=$n, k=$k; k+1 parameters including sigma)"))
    L = T(lower); U = T(upper)
    L < U || throw(ArgumentError("lower ($L) must be < upper ($U)"))
    cov_type in (:mle, :ols, :hc0, :hc1, :cluster) ||
        throw(ArgumentError("cov_type must be :mle, :ols, :hc0, :hc1, or :cluster; got :$cov_type"))
    if cov_type === :cluster
        clusters === nothing && throw(ArgumentError("clusters required for :cluster cov_type"))
        length(clusters) == n || throw(ArgumentError("clusters must have length $n"))
    end

    yv = Vector{T}(y)
    all(yi -> L < yi < U, yv) ||
        throw(ArgumentError("truncated regression requires every y strictly inside (lower, upper)"))

    Xm = Matrix{T}(X)
    vn = something(varnames, ["x$i" for i in 1:k])
    length(vn) == k || throw(ArgumentError("varnames must have length $k"))

    keep_mask, omitted_names, cond_est = _resolve_collinearity(Xm, vn, collinearity;
                                                               caller="estimate_truncreg")
    keep_idx = findall(keep_mask)
    k_eff = length(keep_idx)
    k_eff == 0 && throw(SingularSystemError(
        "estimate_truncreg: all regressor columns are zero or linearly dependent.";
        cond=cond_est, collinear_vars=omitted_names))
    X_fit = k_eff == k ? Xm : Xm[:, keep_idx]

    beta0 = X_fit \ yv
    resid0 = yv .- X_fit * beta0
    sigma0 = max(std(resid0), sqrt(eps(T)))

    p0 = vcat(beta0, log(sigma0))
    obj = p -> _truncreg_negll(p, yv, X_fit, L, U)
    res = _minimize_unconstrained(obj, p0;
        method=:lbfgs, ad=:forward, iterations=max_iter, g_tol=T(tol))
    p̂ = res.minimizer
    β̂_fit = p̂[1:k_eff]; σ̂ = exp(p̂[k_eff+1])

    H = ForwardDiff.hessian(obj, p̂)
    Vp = Matrix{T}(robust_inv(H))
    Vp_use = if cov_type === :mle || cov_type === :ols
        Vp
    else
        S_mat = Matrix{T}(undef, n, k_eff + 1)
        @inbounds for i in 1:n
            xi = @view X_fit[i, :]
            yi = yv[i]
            S_mat[i, :] .= ForwardDiff.gradient(
                p -> _truncreg_obs_ll(p, yi, xi, L, U), p̂)
        end
        _mle_score_sandwich(Vp, S_mat, cov_type, clusters)
    end
    J = Matrix{T}(I, k_eff + 1, k_eff + 1)
    J[k_eff+1, k_eff+1] = σ̂
    V_fit = Matrix{T}(Symmetric(J * Vp_use * J'))

    β̂ = zeros(T, k)
    β̂[keep_idx] .= β̂_fit
    Vfull = zeros(T, k + 1, k + 1)
    idx_v = vcat(keep_idx, k + 1)
    Vfull[idx_v, idx_v] .= V_fit

    converged = res.converged
    converged || _warn_nonconvergence("estimate_truncreg", res.iterations, max_iter)
    fitted = X_fit * β̂_fit
    resid = yv .- fitted
    loglik = -res.minimum
    npar = k_eff + 1
    aic = -2 * loglik + 2 * T(npar)
    bic = -2 * loglik + log(T(n)) * T(npar)
    sigma_se = _safe_diag_se(T[Vfull[k+1, k+1]])[1]

    TruncRegModel{T}(yv, Xm, β̂, σ̂, Vfull, sigma_se, resid, fitted,
                     loglik, aic, bic, L, U, n, :normal, vn, :truncreg, converged, depvar, cov_type)
end

estimate_truncreg(y::AbstractVector, X::AbstractMatrix; kwargs...) =
    estimate_truncreg(Float64.(y), Float64.(X); kwargs...)

# =============================================================================
# McDonald–Moffitt marginal effects for Tobit
# =============================================================================

# Partial first moment M(z) = ∫_{-∞}^z t f(t) dt for standard normal, logistic, and Gumbel(0,1).
# Pure elementary ops -> natively ForwardDiff-compatible (M'(z) = z f(z)).
function _gumbel_m1(z::S) where {S<:Real}
    # M(z) = z * exp(-exp(-z)) - E_1(exp(-z)), with E[Gumbel(0,1)] = γ ≈ 0.5772156649.
    γ = S(MathConstants.eulergamma)
    if z < -S(40)
        return zero(S)
    elseif z > S(30)
        return γ
    end
    x = exp(-z)
    if x <= S(2.5)
        # x <= 2.5: E_1(x) = -γ - log(x) - Σ_{m>=1} (-x)^m / (m * m!); log(x) = -z cancels z*1
        # => M(z) = γ + z * expm1(-x) + Σ_{m=1}^{35} (-x)^m / (m * m!)
        acc = zero(S)
        term = one(S)
        for m in 1:35
            term *= -x / S(m)
            acc += term / S(m)
        end
        return γ + z * expm1(-x) + acc
    else
        # x > 2.5: continued fraction for E_1(x) = exp(-x) / (x + 1/(1 + 1/(x + 2/(1 + 2/(x + ...)))))
        cf = zero(S)
        for m in 50:-1:1
            mf = S(m)
            cf = mf / (one(S) + mf / (x + cf))
        end
        e1 = exp(-x) / (x + cf)
        return z * exp(-x) - e1
    end
end

function _tobit_partial_m1(z::S, dist::Symbol) where {S<:Real}
    if dist === :normal
        return -pdf(Normal(zero(S), one(S)), z)
    elseif dist === :logistic
        Fz = cdf(Logistic(zero(S), one(S)), z)
        return z <= zero(S) ? z * Fz - log1p(exp(z)) : -z * (one(S) - Fz) - log1p(exp(-z))
    else  # :extreme_value
        return _gumbel_m1(z)
    end
end

# Per-observation McDonald–Moffitt "scale" factors as a function of the latent index η=x'β and
# σ, for a given effect `which` and latent error law `dist`. Elementary functions only
# (ForwardDiff-friendly). Returns scalar s such that ∂effect/∂x_j = s · β_j.
function _mm_scale(η::S, sigma::S, L::T, U::T, which::Symbol,
                   dist::Symbol=:normal) where {S,T<:AbstractFloat}
    D = _tobit_stddist(dist, S)
    a = isfinite(L) ? (S(L) - η) / sigma : S(-Inf)
    b = isfinite(U) ? (S(U) - η) / sigma : S(Inf)
    Fa = isfinite(a) ? cdf(D, a) : zero(S)
    Fb = isfinite(b) ? cdf(D, b) : one(S)
    fa = isfinite(a) ? pdf(D, a) : zero(S)
    fb = isfinite(b) ? pdf(D, b) : zero(S)
    P = Fb - Fa                                  # P(uncensored)
    if which === :unconditional
        return P                                  # ∂E[y]/∂x_j = P · β_j (any continuous F)
    elseif which === :probability
        return (fa - fb) / sigma                  # ∂P(uncensored)/∂x_j = (f(a)-f(b))/σ · β_j
    elseif which === :conditional
        Pc = max(P, S(sqrt(eps(T))))
        Ma = isfinite(a) ? _tobit_partial_m1(a, dist) : zero(S)
        Mb = isfinite(b) ? _tobit_partial_m1(b, dist) :
                           (dist === :extreme_value ? S(MathConstants.eulergamma) : zero(S))
        afa = isfinite(a) ? a * fa : zero(S)
        bfb = isfinite(b) ? b * fb : zero(S)
        # d/dη E[y | L<y*<U] = 1 + [ (a f(a) - b f(b))·P - (M(b) - M(a))·(f(a) - f(b)) ] / P²
        return one(S) + ((afa - bfb) * Pc - (Mb - Ma) * (fa - fb)) / Pc^2
    else
        throw(ArgumentError("which must be :unconditional, :conditional, or :probability; got :$which"))
    end
end

# Closed-form Tobit target level for discrete {0,1} covariate differences (ForwardDiff-safe).
function _tobit_level(η::S, sigma::S, L::T, U::T, which::Symbol,
                      dist::Symbol=:normal) where {S,T<:AbstractFloat}
    D = _tobit_stddist(dist, S)
    a = isfinite(L) ? (S(L) - η) / sigma : S(-Inf)
    b = isfinite(U) ? (S(U) - η) / sigma : S(Inf)
    Fa = isfinite(a) ? cdf(D, a) : zero(S)
    Fb = isfinite(b) ? cdf(D, b) : one(S)
    P = Fb - Fa
    if which === :probability
        return P
    end
    Ma = isfinite(a) ? _tobit_partial_m1(a, dist) : zero(S)
    Mb = isfinite(b) ? _tobit_partial_m1(b, dist) :
                       (dist === :extreme_value ? S(MathConstants.eulergamma) : zero(S))
    if which === :conditional
        Pc = max(P, S(sqrt(eps(T))))
        return η + sigma * (Mb - Ma) / Pc
    elseif which === :unconditional
        term_L = isfinite(L) ? S(L) * Fa : zero(S)
        term_U = isfinite(U) ? S(U) * (one(S) - Fb) : zero(S)
        return term_L + term_U + η * P + sigma * (Mb - Ma)
    else
        throw(ArgumentError("which must be :unconditional, :conditional, or :probability; got :$which"))
    end
end

# AME effect vector as a function of θ = [β; σ]; averaged over the sample.
# Binary {0,1} regressors use exact discrete differences E[target|x_j=1] - E[target|x_j=0].
function _tobit_ame(theta::AbstractVector{S}, X::Matrix{T}, L::T, U::T,
                    which::Symbol, dist::Symbol=:normal,
                    kinds::Union{Nothing,Vector{Symbol}}=nothing) where {S,T<:AbstractFloat}
    k = size(X, 2)
    beta = @view theta[1:k]
    sigma = theta[k+1]
    n = size(X, 1)
    acc = zeros(S, k)
    @inbounds for i in 1:n
        η = zero(S)
        for j in 1:k
            η += X[i, j] * beta[j]
        end
        sc = _mm_scale(η, sigma, L, U, which, dist)
        for j in 1:k
            if kinds !== nothing && kinds[j] === :binary
                η1 = η + (one(S) - S(X[i, j])) * beta[j]
                η0 = η - S(X[i, j]) * beta[j]
                acc[j] += _tobit_level(η1, sigma, L, U, which, dist) -
                          _tobit_level(η0, sigma, L, U, which, dist)
            else
                acc[j] += sc * beta[j]
            end
        end
    end
    acc ./ S(n)
end

"""
    marginal_effects(m::TobitModel; type=:ame, target=:unconditional,
                     at=nothing, conf_level=DEFAULT_CI_MICRO) -> MarginalEffects{T}

Marginal effects for a Tobit model via the McDonald–Moffitt (1980) decomposition, with
delta-method standard errors (Jacobian through `(β, σ)` by forward-mode autodiff).

# Keyword Arguments
- `type::Symbol = :ame` — `:ame` (average marginal effect), `:mem` (at sample means), or
  `:mer` (at representative values supplied in `at::Dict`).
- `target::Symbol = :unconditional` — `:unconditional` (`∂E[y]/∂xⱼ`), `:conditional`
  (`∂E[y | lower < y < upper]/∂xⱼ`), or `:probability` (`∂P(lower < y < upper)/∂xⱼ`).
- `at::Union{Nothing,AbstractDict} = nothing` — variable-name (`String`/`Symbol`) or column-index overrides for `type=:mer`.
- `conf_level::Real = DEFAULT_CI_MICRO` — confidence level in `(0, 1)`.

# References
- McDonald, J. F. & Moffitt, R. A. (1980). *Review of Economics and Statistics* 62(2), 318-321.
- Greene, W. H. (2018). *Econometric Analysis*, 8th ed. Pearson, ch. 19.
"""
function marginal_effects(m::TobitModel{T}; type::Symbol=:ame,
                          target::Symbol=:unconditional,
                          at::Union{Nothing,AbstractDict}=nothing,
                          conf_level::Real=DEFAULT_CI_MICRO) where {T<:AbstractFloat}
    lv = _validate_conf_level(conf_level)
    type in (:ame, :mem, :mer) ||
        throw(ArgumentError("type must be :ame, :mem, or :mer; got :$type"))
    target in (:unconditional, :conditional, :probability) ||
        throw(ArgumentError("target must be :unconditional, :conditional, or :probability; got :$target"))
    if type === :mer && at === nothing
        throw(ArgumentError("type=:mer requires the `at` keyword argument (Dict of variable overrides)"))
    end
    k = length(m.beta)
    X_eval = if type === :ame
        m.X
    else
        xbar = Matrix{T}(mean(m.X; dims=1))
        if type === :mer && at !== nothing
            for (key, val) in at
                idx = if key isa Integer
                    1 <= key <= k || throw(ArgumentError("at key $key out of range [1, $k]"))
                    Int(key)
                elseif key isa AbstractString || key isa Symbol
                    found = findfirst(==(string(key)), m.varnames)
                    found === nothing && throw(ArgumentError("Variable $key not found in model varnames $(m.varnames)"))
                    found
                else
                    throw(ArgumentError("at keys must be Integer, String, or Symbol; got $(typeof(key))"))
                end
                xbar[1, idx] = T(val)
            end
        end
        xbar
    end
    kinds = _me_column_kinds(m.X)
    theta = vcat(m.beta, m.sigma)
    g = θ -> _tobit_ame(θ, X_eval, m.lower, m.upper, target, m.dist, kinds)
    me = g(theta)
    G = ForwardDiff.jacobian(g, theta)            # k × (k+1)
    var_me = G * m.vcov_mat * G'
    se = _safe_diag_se(var_me)

    omitted = _infer_omitted_mask(m.X, m.beta, @view m.vcov_mat[1:k, 1:k])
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
                       copy(m.varnames), type, T(lv))
end

# =============================================================================
# StatsAPI interface
# =============================================================================

for M in (:TobitModel, :TruncRegModel)
    @eval begin
        StatsAPI.coef(m::$M) = m.beta
        StatsAPI.vcov(m::$M) = m.vcov_mat[1:length(m.beta), 1:length(m.beta)]
        StatsAPI.residuals(m::$M) = m.residuals
        StatsAPI.predict(m::$M) = m.fitted
        StatsAPI.nobs(m::$M) = length(m.y)
        StatsAPI.dof(m::$M) =
            count(!, _infer_omitted_mask(m.X, m.beta, @view m.vcov_mat[1:length(m.beta), 1:length(m.beta)])) + 1
        StatsAPI.dof_residual(m::$M) = length(m.y) - StatsAPI.dof(m)
        StatsAPI.loglikelihood(m::$M) = m.loglik
        StatsAPI.aic(m::$M) = m.aic
        StatsAPI.bic(m::$M) = m.bic
        StatsAPI.islinear(::$M) = false
        StatsAPI.stderror(m::$M) = _safe_diag_se(diag(m.vcov_mat)[1:length(m.beta)])
    end
end

function StatsAPI.predict(m::Union{TobitModel{T},TruncRegModel{T}},
                          X_new::AbstractMatrix) where {T<:AbstractFloat}
    k = length(m.beta)
    size(X_new, 2) == k ||
        throw(ArgumentError("X_new must have $k columns (got $(size(X_new, 2)))"))
    Matrix{T}(X_new) * m.beta
end

function StatsAPI.confint(m::Union{TobitModel{T},TruncRegModel{T}};
                          level::Real=DEFAULT_CI_MICRO) where {T}
    lv = _validate_conf_level(level)
    se = stderror(m)
    crit = T(_conf_z(lv))
    hcat(m.beta .- crit .* se, m.beta .+ crit .* se)
end

# =============================================================================
# Display
# =============================================================================

function Base.show(io::IO, m::TobitModel{T};
                   conf_level::Real=DEFAULT_CI_MICRO) where {T}
    dist_str = m.dist === :normal ? "Normal" :
               m.dist === :logistic ? "Logistic" : "Extreme-value"
    lo = isfinite(m.lower) ? _fmt(m.lower) : "-Inf"
    up = isfinite(m.upper) ? _fmt(m.upper) : "Inf"
    banner = m.converged ? nothing : "Warning: Optimization did not converge."
    k_b = length(m.beta)
    om = _infer_omitted_mask(m.X, m.beta, @view m.vcov_mat[1:k_b, 1:k_b])
    df_m, w_stat, w_pval = _reg_wald_chi2(m.beta, vcov(m), m.X; omitted=om)

    left_pairs = Pair{String,Any}[
        "Dependent variable" => m.depvar,
        "Estimator"          => "Tobit ($dist_str)",
        "Cov. type"          => _label(m.cov_type),
        "Censoring"          => "[$lo, $up]",
        "Converged"          => _yesno(m.converged),
        "Log-likelihood"     => _fmt(m.loglik),
    ]
    right_pairs = Pair{String,Any}[
        "Number of obs"      => nobs(m),
        "Wald χ²($df_m)"     => _fmt(w_stat),
        "Prob > χ²"          => _format_pvalue(w_pval),
        "Left-censored"      => m.n_censored_left,
        "Right-censored"     => m.n_censored_right,
        "Uncensored"         => nobs(m) - m.n_censored_left - m.n_censored_right,
        "AIC / BIC"          => "$(_fmt(m.aic)) / $(_fmt(m.bic))",
    ]
    _estimation_header(io, "Tobit Regression", left_pairs, right_pairs;
                       banner_warning=banner)
    _coef_table(io, "Coefficients", _display_intercept.(m.varnames), m.beta, stderror(m);
                dist=:z, level=conf_level, omitted_rows=any(om) ? findall(om) : nothing)
    _coef_table(io, "Scale", ["sigma"], [m.sigma], [m.sigma_se];
                dist=:z, level=conf_level)
    _sig_legend(io)
end

function Base.show(io::IO, m::TruncRegModel{T};
                   conf_level::Real=DEFAULT_CI_MICRO) where {T}
    lo = isfinite(m.lower) ? _fmt(m.lower) : "-Inf"
    up = isfinite(m.upper) ? _fmt(m.upper) : "Inf"
    banner = m.converged ? nothing : "Warning: Optimization did not converge."
    k_b = length(m.beta)
    om = _infer_omitted_mask(m.X, m.beta, @view m.vcov_mat[1:k_b, 1:k_b])
    df_m, w_stat, w_pval = _reg_wald_chi2(m.beta, vcov(m), m.X; omitted=om)

    left_pairs = Pair{String,Any}[
        "Dependent variable" => m.depvar,
        "Estimator"          => "Truncated regression (Normal)",
        "Cov. type"          => _label(m.cov_type),
        "Truncation"         => "($lo, $up)",
        "Converged"          => _yesno(m.converged),
        "Log-likelihood"     => _fmt(m.loglik),
    ]
    right_pairs = Pair{String,Any}[
        "Number of obs"      => nobs(m),
        "Wald χ²($df_m)"     => _fmt(w_stat),
        "Prob > χ²"          => _format_pvalue(w_pval),
        "sigma"              => _fmt(m.sigma),
        "AIC / BIC"          => "$(_fmt(m.aic)) / $(_fmt(m.bic))",
    ]
    _estimation_header(io, "Truncated Regression", left_pairs, right_pairs;
                       banner_warning=banner)
    _coef_table(io, "Coefficients", _display_intercept.(m.varnames), m.beta, stderror(m);
                dist=:z, level=conf_level, omitted_rows=any(om) ? findall(om) : nothing)
    _coef_table(io, "Scale", ["sigma"], [m.sigma], [m.sigma_se];
                dist=:z, level=conf_level)
    _sig_legend(io)
end
