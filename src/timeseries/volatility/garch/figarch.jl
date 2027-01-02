# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
FIGARCH / FIEGARCH estimation (fractionally-integrated volatility, EV-14, #422).

- FIGARCH(p,d,q) — Baillie, Bollerslev & Mikkelsen (1996). ARCH(∞) representation
  σ²ₜ = ω* + Σ λᵢ ε²_{t−i}, with λ-weights built from EV-13's `_frac_diff_weights`
  ((1−L)ᵈ) convolved with φ(L)/(1−β(L)) and truncated at `truncation` lags.
- FIEGARCH — Bollerslev & Mikkelsen (1996). Log-variance MA(∞)
  ln σ²ₜ = ω + Σ ψⱼ g(z_{t−1−j}), g(z)=θz+γ(|z|−E|z|), ψ from `_frac_diff_weights(−d,·)`.

Reuses the shared volatility helpers (`_volatility_negloglik`, `_compute_aic_bic`,
`_sanitize_init_params`, `_numerical_hessian`, `_qmle_sandwich_cov`, `robust_inv`)
and EV-13's `_frac_diff_weights` (imported — not re-derived). The QMLE score matrix
is built by finite differences (the fractional-weight recursion is not
ForwardDiff-safe), then plugged into the existing Bollerslev–Wooldridge sandwich.
"""


# =============================================================================
# Transform helpers (log / logit) and a finite-difference score jacobian
# =============================================================================

_logistic(x) = inv(one(x) + exp(-x))              # ℝ → (0,1)
_logit(v) = log(v / (one(v) - v))                 # (0,1) → ℝ

"""
    _fd_jacobian(f, x; step) -> Matrix

Central finite-difference Jacobian of the vector-valued `f` at `x` (rows = elements
of `f(x)`, columns = elements of `x`). Used to assemble the QMLE per-observation
score matrix `S` for the Bollerslev–Wooldridge sandwich, because the fractional
`_frac_diff_weights` recursion is not ForwardDiff-differentiable.
"""
function _fd_jacobian(f, x::Vector{T}; step::Real=max(T(1e-5), cbrt(eps(T)))) where {T}
    h = T(step)
    k = length(x)
    f0 = f(x)
    J = Matrix{T}(undef, length(f0), k)
    @inbounds for j in 1:k
        xp = copy(x); xp[j] += h
        xm = copy(x); xm[j] -= h
        J[:, j] = (f(xp) .- f(xm)) ./ (2 * h)
    end
    J
end

# =============================================================================
# FIGARCH ARCH(∞) weights and filter
# =============================================================================

"""
    _figarch_lambda(d, phi, beta, K) -> Vector

Truncated ARCH(∞) weights `[λ₁,…,λ_K]` of a FIGARCH(p,d,q), where

    λ(L) = 1 − (1−β(L))⁻¹ φ(L)(1−L)ᵈ,   φ(L)=1−φ₁L−…, β(L)=β₁L+….

Built by convolving the `(1−L)ᵈ` fractional-difference weights (EV-13's
`_frac_diff_weights`, so `δ₀=1, δ_k=δ_{k−1}(k−1−d)/k`) with `φ(L)`, then dividing by
`(1−β(L))` via the recursion `c_k = g_k + Σβ_j c_{k−j}` (`g_k = δ_k − Σφ_j δ_{k−j}`).
Since `λ_i = −c_i` and `c₀=1`, `λ₀=0` (dropped). At `d=0`, `q=p=1`, φ, β this
reduces to `λ_i = (φ−β)β^{i−1}` — the GARCH(1,1) ARCH(∞) weights with `α=φ−β`.
"""
function _figarch_lambda(d::T, phi::AbstractVector{T}, beta::AbstractVector{T}, K::Int) where {T<:AbstractFloat}
    q = length(phi)
    p = length(beta)
    delta = _frac_diff_weights(d, K)            # δ₀..δ_K  (indexed delta[k+1])
    g = Vector{T}(undef, K + 1)
    @inbounds for k in 0:K
        gk = delta[k+1]
        for j in 1:q
            k - j >= 0 && (gk -= phi[j] * delta[k-j+1])
        end
        g[k+1] = gk
    end
    c = Vector{T}(undef, K + 1)
    @inbounds for k in 0:K
        ck = g[k+1]
        for j in 1:p
            k - j >= 0 && (ck += beta[j] * c[k-j+1])
        end
        c[k+1] = ck
    end
    lambda = Vector{T}(undef, K)
    @inbounds for i in 1:K
        lambda[i] = -c[i+1]
    end
    lambda
end

"""
    _figarch_nonneg_count(lambda; warn=true) -> Int

Count the negative entries of the truncated ARCH(∞) weights `lambda` (below
`−√eps`), i.e. violations of the Baillie–Bollerslev–Mikkelsen non-negativity
conditions. When `warn=true` and any are negative, emit a `@warn` (never throws) —
the FIGARCH variance process is only guaranteed positive when all `λᵢ ≥ 0`.
"""
function _figarch_nonneg_count(lambda::AbstractVector{T}; warn::Bool=true) where {T}
    n_neg = count(<(-sqrt(eps(T))), lambda)
    if warn && n_neg > 0
        @warn "FIGARCH: $n_neg of $(length(lambda)) truncated λ-weights are negative — " *
              "Baillie–Bollerslev–Mikkelsen non-negativity conditions violated; " *
              "conditional variances may not be guaranteed positive."
    end
    n_neg
end

"""
    _figarch_filter(omega_star, lambda, resid_sq, backcast) -> Vector

Conditional variances of the truncated FIGARCH ARCH(∞):
`σ²ₜ = ω* + Σ_{i=1}^{K} λᵢ ê²_{t−i}` with `ê²_{t−i} = resid_sq[t−i]` if `t−i ≥ 1`
else `backcast` (sample second moment of the residuals, matching `rugarch`). Floored
at `eps(T)`.
"""
function _figarch_filter(omega_star::T, lambda::AbstractVector{T},
                         resid_sq::AbstractVector{T}, backcast::T) where {T}
    n = length(resid_sq)
    K = length(lambda)
    h = Vector{T}(undef, n)
    floorv = eps(float(real(T)))
    # Precompute suffix sums tail_sum[m] = Σ_{i=m}^K λ_i for O(n·min(n,K) + K) exact BBM backcasting
    # even when trunc_lag K >> n.
    tail_sum = Vector{T}(undef, K + 1)
    tail_sum[K + 1] = zero(T)
    @inbounds for i in K:-1:1
        tail_sum[i] = tail_sum[i + 1] + lambda[i]
    end
    @inbounds for t in 1:n
        s = omega_star
        m_obs = min(t - 1, K)
        for i in 1:m_obs
            s += lambda[i] * resid_sq[t - i]
        end
        if m_obs < K
            s += tail_sum[m_obs + 1] * backcast
        end
        h[t] = max(s, floorv)
    end
    h
end

# =============================================================================
# FIGARCH (negative) log-likelihood
# =============================================================================

# optimization-space params: [μ, log ω, logit φ₁..φq, logit β₁..βp, logit d]
function _figarch_unpack(params::AbstractVector{T}, p::Int, q::Int) where {T}
    mu = params[1]
    omega = exp(params[2])
    phi = _logistic.(params[3:2+q])
    beta = _logistic.(params[3+q:2+q+p])
    d = _logistic(params[3+q+p])
    mu, omega, phi, beta, d
end

function _figarch_sigma2(params::AbstractVector{S}, y::AbstractVector,
                         p::Int, q::Int, K::Int) where {S<:Real}
    mu, omega, phi, beta, d = _figarch_unpack(params, p, q)
    sb = sum(beta; init=zero(S))
    resid = y .- mu
    rsq = resid .^ 2
    backcast = mean(rsq)
    lambda = _figarch_lambda(d, phi, beta, K)
    omega_star = omega / (one(S) - sb)
    _figarch_filter(omega_star, lambda, rsq, backcast), rsq
end

function _figarch_negloglik(params::AbstractVector{S}, y::AbstractVector,
                            p::Int, q::Int, K::Int) where {S<:Real}
    _, _, _, beta, _ = _figarch_unpack(params, p, q)
    sum(beta; init=zero(S)) >= one(S) && return S(1e10)
    h, rsq = _figarch_sigma2(params, y, p, q, K)
    _volatility_negloglik(h, rsq, length(y))
end

function _figarch_loglik_contribs(params::AbstractVector{S}, y::AbstractVector,
                                  p::Int, q::Int, K::Int) where {S<:Real}
    h, rsq = _figarch_sigma2(params, y, p, q, K)
    _volatility_loglik_contribs(h, rsq)
end

# =============================================================================
# FIGARCH estimation
# =============================================================================

"""
    estimate_figarch(r, p=1, q=1; d0=0.4, trunc_lag=1000, dist=:normal, max_iter=1000) -> FIGARCHModel

Estimate a FIGARCH(p,d,q) model (Baillie, Bollerslev & Mikkelsen 1996) by Gaussian
QMLE. The conditional variance is the truncated ARCH(∞)

```math
\\sigma^2_t = \\frac{\\omega}{1-\\beta(1)} + \\Big[1 - (1-\\beta(L))^{-1}\\phi(L)(1-L)^d\\Big]\\varepsilon^2_t
           = \\omega^* + \\sum_{i=1}^{K} \\lambda_i \\varepsilon^2_{t-i},
```

with the λ-weights built from `(1-L)^d` fractional-difference weights and
truncated at `trunc_lag` lags `K`. The memory parameter `d ∈ (0,1)` yields the
hyperbolic decay `λ_i ∝ i^{-1-d}`.

# Arguments
- `r::AbstractVector`: Return series.
- `p::Int=1`, `q::Int=1`: `β(L)` (GARCH) and `φ(L)` (ARCH) polynomial orders.

# Keyword Arguments
- `d0::Real=0.4`: Initial value for `d ∈ (0,1)`.
- `trunc_lag::Int=1000`: ARCH(∞) truncation lag `K`. The weights decay only
  ``\\propto i^{-1-d}``, so **do not silently lower it** for small `d`.
- `dist::Symbol=:normal`: Innovation distribution — only `:normal` (Gaussian QMLE) is supported.
- `max_iter::Int=1000`: Maximum optimizer iterations.

Standard errors use the Bollerslev–Wooldridge (1992) QML sandwich with a
delta-method back-transform. Non-negativity of the truncated λ-weights (the BBM
inequality conditions) is checked after fitting; a violation is **warned** (never
thrown) and the count stored in `m.n_neg_lambda`.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Examples
```julia
m = estimate_figarch(r; trunc_lag=500)
report(m)
m.d            # long-memory parameter
```
"""
function estimate_figarch(r::AbstractVector{T}, p::Int=1, q::Int=1; d0::Real=0.4,
                          trunc_lag::Int=1000, dist::Symbol=:normal,
                          max_iter::Int=1000,
                          dates::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    _validate_data(r, "r")
    _validate_nonconstant_volatility_series(r, "r")
    length(r) < 20 && throw(ArgumentError("Need at least 20 observations for volatility models, got $(length(r))"))
    p < 0 && throw(ArgumentError("GARCH order p must be ≥ 0, got $p"))
    q < 0 && throw(ArgumentError("ARCH order q must be ≥ 0, got $q"))
    length(r) > max(p, q) + (3 + q + p) || throw(ArgumentError(
        "Need more than max(p,q) + dof = $(max(p, q) + 3 + q + p) observations for FIGARCH($p,d,$q), got n=$(length(r))"))
    dts = _coerce_model_dates(dates; len=length(r))
    max_iter >= 1 || throw(ArgumentError("max_iter must be >= 1, got $max_iter"))
    dist === :normal || throw(ArgumentError("estimate_figarch only supports dist=:normal (Gaussian QMLE), got :$dist"))
    trunc_lag >= 1 || throw(ArgumentError("trunc_lag must be ≥ 1, got $trunc_lag"))
    (0 < d0 < 1) || throw(ArgumentError("d0 must be in (0,1), got $d0"))
    y = Vector{T}(r)
    n = length(y)
    # Honor requested trunc_lag without silently clamping to n - 1 (BBM 1996 backcasts lags >= t)
    K = trunc_lag

    # --- initial parameters (optimization space) --------------------------------
    mu0 = mean(y)
    phi0 = q > 0 ? fill(T(0.3) / q, q) : T[]
    beta0 = p > 0 ? fill(T(0.5) / p, p) : T[]
    var0 = var(y .- mu0; corrected=false)
    omega0 = max(var0 * (one(T) - sum(beta0; init=zero(T))) * T(0.1), eps(T))
    params0 = _sanitize_init_params(vcat(mu0, log(omega0),
                                         _logit.(phi0), _logit.(beta0), _logit(T(d0))))

    nm_iters = max_iter >= 1000 ? 3 * max_iter : max_iter
    obj = params -> _figarch_negloglik(params, y, p, q, K)
    res1 = _minimize_unconstrained(obj, params0; method=:nelder_mead, iterations=nm_iters)
    res = _minimize_unconstrained(obj, res1.minimizer; method=:lbfgs, iterations=max_iter,
                                  g_tol=default_abstol(T), f_reltol=max(T(1e-11), T(100) * eps(T)))
    if isfinite(res.minimum) && res.minimum <= res1.minimum
        p_opt = res.minimizer
        negll = res.minimum
        converged = res.converged
        iters = res.iterations
    else
        p_opt = res1.minimizer
        negll = res1.minimum
        converged = res1.converged
        iters = res1.iterations
    end

    mu, omega, phi, beta, d = _figarch_unpack(p_opt, p, q)
    sb = sum(beta; init=zero(T))
    (!isfinite(negll) || negll >= T(1e9) || sb >= one(T)) && (converged = false)
    lambda = _figarch_lambda(d, phi, beta, K)
    omega_star = omega / (one(T) - sb)

    resid = y .- mu
    rsq = resid .^ 2
    h = _figarch_filter(omega_star, lambda, rsq, mean(rsq))
    z = resid ./ sqrt.(h)

    loglik = -negll
    k = 3 + q + p
    aic_val, bic_val = _compute_aic_bic(loglik, k, n)

    # BBM non-negativity: warn (do not throw) on negative truncated λ-weights
    n_neg = _figarch_nonneg_count(lambda)

    # Bollerslev–Wooldridge QMLE sandwich (optimization space), finite-difference score
    TC = _vol_cov_eltype(T)
    y_cov = TC === T ? y : TC.(y)
    p_cov = TC === T ? p_opt : TC.(p_opt)
    obj_cov = TC === T ? obj : (params -> _figarch_negloglik(params, y_cov, p, q, K))
    param_vcov = try
        H = _numerical_hessian(obj_cov, p_cov)
        S = _fd_jacobian(θ -> _figarch_loglik_contribs(θ, y_cov, p, q, K), p_cov)
        Matrix{T}(_qmle_sandwich_cov(H, S))
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        fill(T(NaN), k, k)
    end

    converged || _warn_nonconvergence("estimate_figarch", iters, max_iter; metric=loglik)

    FIGARCHModel{T}(y, p, q, mu, omega, phi, beta, d, lambda, h, z, resid, fill(mu, n),
                    loglik, aic_val, bic_val, K, n_neg, :qmle, converged,
                    iters, param_vcov, dts)
end

estimate_figarch(r::AbstractVector, p::Int=1, q::Int=1; kwargs...) =
    estimate_figarch(Float64.(r), p, q; kwargs...)

"""
    StatsAPI.stderror(m::FIGARCHModel{T}; cov_type=:robust) -> Vector{T}

Standard errors for `coef(m) = [μ, ω, φ₁…φq, β₁…βp, d]` via the delta method on the
optimization→natural transform (`ω=exp·`, `φ/β/d=logistic·`). `cov_type`: `:robust`
(default) is the cached Bollerslev–Wooldridge QMLE sandwich `H⁻¹(S'S)H⁻¹`;
`:hessian` is inverse observed information.
"""
function StatsAPI.vcov(m::FIGARCHModel{T}; cov_type::Symbol=:robust) where {T}
    p, q = m.p, m.q
    k = 3 + q + p
    cov_type in (:robust, :hessian) ||
        throw(ArgumentError("cov_type must be :robust or :hessian, got :$cov_type"))

    TC = _vol_cov_eltype(T)
    lo, hi = floatmin(TC), one(TC) - eps(TC)
    p_opt = vcat(TC(m.mu), log(max(TC(m.omega), lo)),
                 _logit.(clamp.(TC.(m.phi), lo, hi)), _logit.(clamp.(TC.(m.beta), lo, hi)),
                 _logit(clamp(TC(m.d), lo, hi)))
    C_opt = if cov_type === :robust && size(m.param_vcov, 1) == k && all(isfinite, m.param_vcov)
        TC === T ? m.param_vcov : TC.(m.param_vcov)
    else
        y_cov = TC === T ? m.y : TC.(m.y)
        obj = params -> _figarch_negloglik(params, y_cov, p, q, m.truncation)
        try
            H = _numerical_hessian(obj, p_opt)
            if cov_type === :robust
                S = _fd_jacobian(θ -> _figarch_loglik_contribs(θ, y_cov, p, q, m.truncation), p_opt)
                _qmle_sandwich_cov(H, S)
            else
                _hessian_cov_inv(H)
            end
        catch _err
            _is_numerical_fallback_error(_err) || rethrow(_err)
            return fill(T(NaN), k, k)
        end
    end

    jac = Vector{TC}(undef, k)
    jac[1] = one(TC)                                # μ identity
    jac[2] = TC(m.omega)                            # ω = exp(·)
    for i in 1:q
        phi_i = TC(m.phi[i])
        jac[2+i] = phi_i * (one(TC) - phi_i)        # logistic'
    end
    for j in 1:p
        beta_j = TC(m.beta[j])
        jac[2+q+j] = beta_j * (one(TC) - beta_j)
    end
    d_c = TC(m.d)
    jac[3+q+p] = d_c * (one(TC) - d_c)
    V = (jac .* C_opt) .* jac'
    return Matrix{T}(Symmetric(TC(0.5) .* (V .+ V')))
end

function StatsAPI.stderror(m::FIGARCHModel{T}; cov_type::Symbol=:robust) where {T}
    V = StatsAPI.vcov(m; cov_type=cov_type)
    return _vol_diag_se(V)
end

"""Standard error of the fractional-integration parameter `d`."""
d_stderror(m::FIGARCHModel) = stderror(m)[end]

# =============================================================================
# FIEGARCH log-variance MA(∞) weights and filter
# =============================================================================

"""
    _fiegarch_psi(d, phi, beta, K) -> Vector

Truncated MA(∞) weights `[ψ₀,…,ψ_K]` of the FIEGARCH log-variance filter
`(1−β(L))⁻¹ φ(L)(1−L)^{−d}`. Uses the **negative-order** fractional weights
`_frac_diff_weights(−d, K)` for `(1−L)^{−d}`, convolved with `φ(L)=1−φ₁L−…` then
divided by `(1−β(L))` (recursion `ψ_k = h_k + Σβ_j ψ_{k−j}`, `ψ₀=1`).
"""
function _fiegarch_psi(d::T, phi::AbstractVector{T}, beta::AbstractVector{T}, K::Int) where {T<:AbstractFloat}
    q = length(phi)
    p = length(beta)
    delta = _frac_diff_weights(-d, K)          # (1−L)^{−d} weights
    hh = Vector{T}(undef, K + 1)
    @inbounds for k in 0:K
        hk = delta[k+1]
        for j in 1:q
            k - j >= 0 && (hk -= phi[j] * delta[k-j+1])
        end
        hh[k+1] = hk
    end
    psi = Vector{T}(undef, K + 1)
    @inbounds for k in 0:K
        pk = hh[k+1]
        for j in 1:p
            k - j >= 0 && (pk += beta[j] * psi[k-j+1])
        end
        psi[k+1] = pk
    end
    psi
end

"""
    _fiegarch_filter(omega, theta, gamma, psi, resid) -> (h, z, log_h)

FIEGARCH conditional variances via the truncated log-variance recursion
`ln σ²ₜ = ω + Σ_{j=0}^{K} ψⱼ g(z_{t−1−j})`, `g(z)=θz+γ(|z|−E|z|)`,
`E|z|=√(2/π)`, pre-sample `g(z)=0`. `z_t = ε_t/σ_t` is computed sequentially. The
log-variance is clamped to `[−50, 50]` for numerical safety.
"""
function _fiegarch_filter(omega::T, theta::T, gamma::T, psi::AbstractVector{T},
                          resid::AbstractVector{T}) where {T}
    n = length(resid)
    K = length(psi) - 1
    E_abs_z = sqrt(T(2) / T(π))
    h = Vector{T}(undef, n)
    z = Vector{T}(undef, n)
    gz = Vector{T}(undef, n)      # news g(z_t)
    @inbounds for t in 1:n
        s = omega
        for j in 0:K
            idx = t - 1 - j
            idx >= 1 && (s += psi[j+1] * gz[idx])
        end
        s = clamp(s, T(-50), T(50))
        h[t] = exp(s)
        z[t] = resid[t] / sqrt(h[t])
        gz[t] = theta * z[t] + gamma * (abs(z[t]) - E_abs_z)
    end
    h, z, log.(h)
end

# =============================================================================
# FIEGARCH (negative) log-likelihood
# =============================================================================

# optimization-space params: [μ, ω, θ, γ, logit φ₁..φq, logit β₁..βp, logit(2d)]
# Bollerslev & Mikkelsen (1996, Prop. 1): covariance stationarity requires d ∈ (0, 0.5) and Σβ < 1.
function _fiegarch_unpack(params::AbstractVector{T}, p::Int, q::Int) where {T}
    mu = params[1]
    omega = params[2]
    theta = params[3]
    gamma = params[4]
    phi = _logistic.(params[5:4+q])
    beta = _logistic.(params[5+q:4+q+p])
    d = T(0.5) * _logistic(params[5+q+p])
    mu, omega, theta, gamma, phi, beta, d
end

function _fiegarch_sigma2(params::AbstractVector{S}, y::AbstractVector,
                          p::Int, q::Int, K::Int) where {S<:Real}
    mu, omega, theta, gamma, phi, beta, d = _fiegarch_unpack(params, p, q)
    resid = y .- mu
    psi = _fiegarch_psi(d, phi, beta, K)
    h, _, _ = _fiegarch_filter(omega, theta, gamma, psi, resid)
    h, resid .^ 2
end

function _fiegarch_negloglik(params::AbstractVector{S}, y::AbstractVector,
                             p::Int, q::Int, K::Int) where {S<:Real}
    _, _, _, _, _, beta, _ = _fiegarch_unpack(params, p, q)
    sum(beta; init=zero(S)) >= one(S) && return S(1e10)
    h, rsq = _fiegarch_sigma2(params, y, p, q, K)
    _volatility_negloglik(h, rsq, length(y))
end

function _fiegarch_loglik_contribs(params::AbstractVector{S}, y::AbstractVector,
                                   p::Int, q::Int, K::Int) where {S<:Real}
    h, rsq = _fiegarch_sigma2(params, y, p, q, K)
    _volatility_loglik_contribs(h, rsq)
end

# =============================================================================
# FIEGARCH estimation
# =============================================================================

"""
    estimate_fiegarch(r, p=1, q=1; d0=0.4, trunc_lag=1000, dist=:normal, max_iter=1000) -> FIEGARCHModel

Estimate a FIEGARCH model (Bollerslev & Mikkelsen 1996) by Gaussian QMLE. The log
conditional variance follows the long-memory MA(∞)

```math
\\ln \\sigma^2_t = \\omega + (1-\\beta(L))^{-1}\\phi(L)(1-L)^{-d}\\, g(z_{t-1})
              = \\omega + \\sum_{j\\ge 0} \\psi_j\\, g(z_{t-1-j}),
```

with news function `g(z) = θz + γ(|z| − E|z|)` (θ the sign/leverage term, γ the
magnitude term) and MA(∞) weights `ψ` built from the negative-order fractional
weights `(1-L)^{-d}` (`_frac_diff_weights(-d, ·)`). Because the log variance
is unconstrained there is **no positivity constraint**; `d ∈ (0, 0.5)` is
logit-transformed (`d = 0.5 * logistic(ξ)`) for covariance stationarity
(Bollerslev & Mikkelsen 1996, Prop. 1) and `trunc_lag` fixes the MA(∞) lag.

# Arguments
- `r::AbstractVector`: Return series.
- `p::Int=1`, `q::Int=1`: `β(L)` (GARCH) and `φ(L)` (ARCH) polynomial orders.

# Keyword Arguments
- `d0::Real=0.4`: Initial value for `d ∈ (0, 0.5)`.
- `trunc_lag::Int=1000`: MA(∞) truncation lag `K`.
- `dist::Symbol=:normal`: Innovation distribution — only `:normal` (Gaussian QMLE) is supported.
- `max_iter::Int=1000`: Maximum optimizer iterations.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Examples
```julia
m = estimate_fiegarch(r; trunc_lag=500)
report(m)
m.gamma        # magnitude / leverage coefficient
```
"""
function estimate_fiegarch(r::AbstractVector{T}, p::Int=1, q::Int=1; d0::Real=0.4,
                           trunc_lag::Int=1000, dist::Symbol=:normal,
                           max_iter::Int=1000,
                           dates::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    _validate_data(r, "r")
    _validate_nonconstant_volatility_series(r, "r")
    length(r) < 20 && throw(ArgumentError("Need at least 20 observations for volatility models, got $(length(r))"))
    p < 0 && throw(ArgumentError("GARCH order p must be ≥ 0, got $p"))
    q < 0 && throw(ArgumentError("ARCH order q must be ≥ 0, got $q"))
    length(r) > max(p, q) + (5 + q + p) || throw(ArgumentError(
        "Need more than max(p,q) + dof = $(max(p, q) + 5 + q + p) observations for FIEGARCH($p,d,$q), got n=$(length(r))"))
    dts = _coerce_model_dates(dates; len=length(r))
    max_iter >= 1 || throw(ArgumentError("max_iter must be >= 1, got $max_iter"))
    dist === :normal || throw(ArgumentError("estimate_fiegarch only supports dist=:normal (Gaussian QMLE), got :$dist"))
    trunc_lag >= 1 || throw(ArgumentError("trunc_lag must be ≥ 1, got $trunc_lag"))
    (0 < d0 < 0.5) || throw(ArgumentError("d0 must be in (0, 0.5) for stationary FIEGARCH, got $d0"))
    y = Vector{T}(r)
    n = length(y)
    K = trunc_lag

    mu0 = mean(y)
    var0 = var(y .- mu0; corrected=false)
    omega0 = log(max(var0, eps(T)))
    theta0 = T(-0.05)
    gamma0 = T(0.1)
    phi0 = q > 0 ? fill(T(0.3) / q, q) : T[]
    beta0 = p > 0 ? fill(T(0.5) / p, p) : T[]
    params0 = _sanitize_init_params(vcat(mu0, omega0, theta0, gamma0,
                                         _logit.(phi0), _logit.(beta0), _logit(T(2 * d0))))

    nm_iters = max_iter >= 1000 ? 3 * max_iter : max_iter
    obj = params -> _fiegarch_negloglik(params, y, p, q, K)
    res1 = _minimize_unconstrained(obj, params0; method=:nelder_mead, iterations=nm_iters)
    res = _minimize_unconstrained(obj, res1.minimizer; method=:lbfgs, iterations=max_iter,
                                  g_tol=default_abstol(T), f_reltol=max(T(1e-11), T(100) * eps(T)))
    if isfinite(res.minimum) && res.minimum <= res1.minimum
        p_opt = res.minimizer
        negll = res.minimum
        converged = res.converged
        iters = res.iterations
    else
        p_opt = res1.minimizer
        negll = res1.minimum
        converged = res1.converged
        iters = res1.iterations
    end

    mu, omega, theta, gamma, phi, beta, d = _fiegarch_unpack(p_opt, p, q)
    (!isfinite(negll) || negll >= T(1e9) || sum(beta; init=zero(T)) >= one(T)) && (converged = false)
    psi = _fiegarch_psi(d, phi, beta, K)
    resid = y .- mu
    h, z, _ = _fiegarch_filter(omega, theta, gamma, psi, resid)

    loglik = -negll
    k = 5 + q + p
    aic_val, bic_val = _compute_aic_bic(loglik, k, n)

    TC = _vol_cov_eltype(T)
    y_cov = TC === T ? y : TC.(y)
    p_cov = TC === T ? p_opt : TC.(p_opt)
    obj_cov = TC === T ? obj : (params -> _fiegarch_negloglik(params, y_cov, p, q, K))
    param_vcov = try
        H = _numerical_hessian(obj_cov, p_cov)
        S = _fd_jacobian(θ -> _fiegarch_loglik_contribs(θ, y_cov, p, q, K), p_cov)
        Matrix{T}(_qmle_sandwich_cov(H, S))
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        fill(T(NaN), k, k)
    end

    converged || _warn_nonconvergence("estimate_fiegarch", iters, max_iter; metric=loglik)

    FIEGARCHModel{T}(y, p, q, mu, omega, theta, gamma, phi, beta, d, psi, h, z, resid,
                     fill(mu, n), loglik, aic_val, bic_val, K, :qmle, converged,
                     iters, param_vcov, dts)
end

estimate_fiegarch(r::AbstractVector, p::Int=1, q::Int=1; kwargs...) =
    estimate_fiegarch(Float64.(r), p, q; kwargs...)

"""
    StatsAPI.stderror(m::FIEGARCHModel{T}; cov_type=:robust) -> Vector{T}

Standard errors for `coef(m) = [μ, ω, θ, γ, φ₁…φq, β₁…βp, d]`. `μ, ω, θ, γ` are
untransformed; `φ, β, d` use the logistic delta method. `cov_type`: `:robust`
(default) is the cached Bollerslev–Wooldridge QMLE sandwich; `:hessian` is inverse
observed information.
"""
function StatsAPI.vcov(m::FIEGARCHModel{T}; cov_type::Symbol=:robust) where {T}
    p, q = m.p, m.q
    k = 5 + q + p
    cov_type in (:robust, :hessian) ||
        throw(ArgumentError("cov_type must be :robust or :hessian, got :$cov_type"))

    TC = _vol_cov_eltype(T)
    lo, hi = floatmin(TC), one(TC) - eps(TC)
    p_opt = vcat(TC(m.mu), TC(m.omega), TC(m.theta), TC(m.gamma),
                 _logit.(clamp.(TC.(m.phi), lo, hi)), _logit.(clamp.(TC.(m.beta), lo, hi)),
                 _logit(clamp(TC(2) * TC(m.d), lo, hi)))
    C_opt = if cov_type === :robust && size(m.param_vcov, 1) == k && all(isfinite, m.param_vcov)
        TC === T ? m.param_vcov : TC.(m.param_vcov)
    else
        y_cov = TC === T ? m.y : TC.(m.y)
        obj = params -> _fiegarch_negloglik(params, y_cov, p, q, m.truncation)
        try
            H = _numerical_hessian(obj, p_opt)
            if cov_type === :robust
                S = _fd_jacobian(θ -> _fiegarch_loglik_contribs(θ, y_cov, p, q, m.truncation), p_opt)
                _qmle_sandwich_cov(H, S)
            else
                _hessian_cov_inv(H)
            end
        catch _err
            _is_numerical_fallback_error(_err) || rethrow(_err)
            return fill(T(NaN), k, k)
        end
    end

    jac = ones(TC, k)                               # μ, ω, θ, γ identity
    for i in 1:q
        phi_i = TC(m.phi[i])
        jac[4+i] = phi_i * (one(TC) - phi_i)
    end
    for j in 1:p
        beta_j = TC(m.beta[j])
        jac[4+q+j] = beta_j * (one(TC) - beta_j)
    end
    # d(x) = 0.5 * logistic(x) ⇒ dd/dx = d * (1 - 2d)
    d_c = TC(m.d)
    jac[5+q+p] = d_c * (one(TC) - TC(2) * d_c)
    V = (jac .* C_opt) .* jac'
    return Matrix{T}(Symmetric(TC(0.5) .* (V .+ V')))
end

function StatsAPI.stderror(m::FIEGARCHModel{T}; cov_type::Symbol=:robust) where {T}
    V = StatsAPI.vcov(m; cov_type=cov_type)
    return _vol_diag_se(V)
end

"""Standard error of the fractional-integration parameter `d`."""
d_stderror(m::FIEGARCHModel) = stderror(m)[end]

# =============================================================================
# Forecasting (simulation, reusing the shared VolatilityForecast builder)
# =============================================================================

"""
    forecast(m::FIGARCHModel, h; conf_level=DEFAULT_CI_MACRO, n_sim=10000) -> VolatilityForecast

Multi-step variance forecasts by iterating the truncated ARCH(∞) recursion. Future
`ε²` are simulated (`ε = σz`, `z ~ N(0,1)`); each simulated path feeds its squared
innovations back into `σ²_{t} = ω* + Σ λ_i ε²_{t-i}`. Point forecasts are path
means; CI bounds are empirical quantiles (default 68%).
"""
function forecast(m::FIGARCHModel{T}, h::Int; conf_level::Real=DEFAULT_CI_MACRO, n_sim::Int=10000,
                  rng::AbstractRNG=Random.default_rng(),
                  seed::Union{Integer,Nothing}=nothing) where {T}
    rng = _resolve_repro_rng(rng, seed)
    h < 1 && throw(ArgumentError("Forecast horizon must be ≥ 1"))
    conf_level = T(_validate_conf_level(conf_level))
    K = length(m.lambda)
    omega_star = m.omega / (one(T) - sum(m.beta; init=zero(T)))
    backcast = mean(m.residuals .^ 2)
    hist = m.residuals .^ 2                       # realized ε² history
    paths = Matrix{T}(undef, n_sim, h)
    sim_seeds = rand(rng, UInt64, n_sim)
    _parallel_for(n_sim) do s
        local_rng = Random.Xoshiro(sim_seeds[s])
        buf = copy(hist)
        for t in 1:h
            ht = omega_star
            L = length(buf)
            @inbounds for i in 1:K
                e2 = L - i + 1 >= 1 ? buf[L-i+1] : backcast
                ht += m.lambda[i] * e2
            end
            ht = max(ht, eps(T))
            paths[s, t] = ht
            push!(buf, ht * randn(local_rng, T)^2)
        end
    end
    _build_volatility_forecast(paths, h, conf_level, :figarch, m.dates)
end

"""
    forecast(m::FIEGARCHModel, h; conf_level=DEFAULT_CI_MACRO, n_sim=10000) -> VolatilityForecast

Multi-step variance forecasts by iterating the truncated log-variance MA(∞); future
standardized innovations `z ~ N(0,1)` are simulated and fed through the news
function `g(z)` (default 68% CIs).
"""
function forecast(m::FIEGARCHModel{T}, h::Int; conf_level::Real=DEFAULT_CI_MACRO, n_sim::Int=10000,
                  rng::AbstractRNG=Random.default_rng(),
                  seed::Union{Integer,Nothing}=nothing) where {T}
    rng = _resolve_repro_rng(rng, seed)
    h < 1 && throw(ArgumentError("Forecast horizon must be ≥ 1"))
    conf_level = T(_validate_conf_level(conf_level))
    K = length(m.psi) - 1
    E_abs_z = sqrt(T(2) / T(π))
    # in-sample news g(z_t) history
    gz_hist = m.theta .* m.standardized_residuals .+
              m.gamma .* (abs.(m.standardized_residuals) .- E_abs_z)
    paths = Matrix{T}(undef, n_sim, h)
    sim_seeds = rand(rng, UInt64, n_sim)
    _parallel_for(n_sim) do s
        local_rng = Random.Xoshiro(sim_seeds[s])
        gbuf = copy(gz_hist)
        for t in 1:h
            lg = m.omega
            L = length(gbuf)
            @inbounds for j in 0:K
                idx = L - j
                idx >= 1 && (lg += m.psi[j+1] * gbuf[idx])
            end
            lg = clamp(lg, T(-50), T(50))
            ht = exp(lg)
            paths[s, t] = ht
            zt = randn(local_rng, T)
            push!(gbuf, m.theta * zt + m.gamma * (abs(zt) - E_abs_z))
        end
    end
    _build_volatility_forecast(paths, h, conf_level, :fiegarch, m.dates)
end

StatsAPI.predict(m::FIGARCHModel, h::Int; kwargs...) = forecast(m, h; kwargs...).forecast
StatsAPI.predict(m::FIEGARCHModel, h::Int; kwargs...) = forecast(m, h; kwargs...).forecast

# =============================================================================
# News impact curve
# =============================================================================

"""
    news_impact_curve(m::FIGARCHModel; range=(-3,3), n_points=200)

FIGARCH news impact curve: how a shock `ε_{t-1}` maps to `σ²_t`, holding all deeper
lagged `ε²` at a **reference conditional variance** `σ̄²` (the sample second moment
of the residuals). With `σ²_t = ω* + λ₁ε²_{t-1} + Σ_{i≥2} λ_i σ̄²`, the curve is the
symmetric parabola `NIC(ε) = C + λ₁ε²`, `C = ω* + σ̄²Σ_{i≥2}λ_i`.
Returns `(shocks, variance)`.
"""
function news_impact_curve(m::FIGARCHModel{T}; range::Tuple{Real,Real}=(-3.0, 3.0), n_points::Int=200) where {T}
    sigma2_bar = mean(m.residuals .^ 2)
    sigma = sqrt(sigma2_bar)
    shocks = collect(LinRange(T(range[1]) * sigma, T(range[2]) * sigma, n_points))
    omega_star = m.omega / (one(T) - sum(m.beta; init=zero(T)))
    tail = zero(T)
    @inbounds for i in 2:length(m.lambda)
        tail += m.lambda[i] * sigma2_bar
    end
    C = omega_star + tail
    lam1 = m.lambda[1]
    variance = map(e -> max(C + lam1 * e^2, eps(T)), shocks)
    (shocks=shocks, variance=variance)
end

"""
    news_impact_curve(m::FIEGARCHModel; range=(-3,3), n_points=200)

FIEGARCH news impact curve (asymmetric, log form): `ε_{t-1}` enters through the
standardized shock `z = ε/σ̄` and the news function `g(z)=θz+γ(|z|−E|z|)` with unit
MA weight `ψ₀`, deeper lags held at the reference log-variance. Returns
`(shocks, variance)`. `θ ≠ 0` makes the curve asymmetric in the sign of the shock.
"""
function news_impact_curve(m::FIEGARCHModel{T}; range::Tuple{Real,Real}=(-3.0, 3.0), n_points::Int=200) where {T}
    sigma = sqrt(mean(m.residuals .^ 2))
    shocks = collect(LinRange(T(range[1]) * sigma, T(range[2]) * sigma, n_points))
    E_abs_z = sqrt(T(2) / T(π))
    base = m.omega                                   # deeper-lag news ≈ 0 at reference
    variance = map(shocks) do e
        z = e / sigma
        g = m.theta * z + m.gamma * (abs(z) - E_abs_z)
        exp(clamp(base + m.psi[1] * g, T(-50), T(50)))
    end
    (shocks=shocks, variance=variance)
end

# =============================================================================
# Display
# =============================================================================

function _show_figarch(io::IO, m::FIGARCHModel{T}) where {T}
    se = try
        stderror(m)
    catch _err
        (_is_numerical_fallback_error(_err) || _err isa ArgumentError) || rethrow(_err)
        fill(T(NaN), 3 + m.q + m.p)
    end
    names = String["μ (mean)", "ω (intercept)"]
    vals = T[m.mu, m.omega]
    for i in 1:m.q; push!(names, "φ[$i]"); push!(vals, m.phi[i]); end
    for j in 1:m.p; push!(names, "β[$j]"); push!(vals, m.beta[j]); end
    push!(names, "d (frac. int.)"); push!(vals, m.d)
    lv = _validate_conf_level(get(io, :conf_level, default_ci_level(m)))
    _coef_table(io, "FIGARCH($(m.p),d,$(m.q)) Model  [ARCH(∞) truncation K=$(m.truncation)]",
                names, vals, se; dist=:z, level=lv)

    fit_data = Any[
        "Observations"       length(m.y);
        "Log-likelihood"     _fmt(m.loglik; digits=4);
        "AIC"                _fmt(m.aic; digits=4);
        "BIC"                _fmt(m.bic; digits=4);
        "Memory d"           _fmt(m.d);
        "Truncation K"       m.truncation;
        "Neg. λ-weights"     m.n_neg_lambda;
        "Converged"          _yesno(m.converged)
    ]
    _pretty_table(io, fit_data; column_labels=["Fit", "Value"], alignment=[:l, :r])
    m.n_neg_lambda > 0 && println(io,
        "Note: $(m.n_neg_lambda) negative λ-weight(s) — BBM non-negativity conditions violated.")
    _sig_legend(io)
end

function _show_fiegarch(io::IO, m::FIEGARCHModel{T}) where {T}
    se = try
        stderror(m)
    catch _err
        (_is_numerical_fallback_error(_err) || _err isa ArgumentError) || rethrow(_err)
        fill(T(NaN), 5 + m.q + m.p)
    end
    names = String["μ (mean)", "ω (intercept)", "θ (sign)", "γ (magnitude)"]
    vals = T[m.mu, m.omega, m.theta, m.gamma]
    for i in 1:m.q; push!(names, "φ[$i]"); push!(vals, m.phi[i]); end
    for j in 1:m.p; push!(names, "β[$j]"); push!(vals, m.beta[j]); end
    push!(names, "d (frac. int.)"); push!(vals, m.d)
    lv = _validate_conf_level(get(io, :conf_level, default_ci_level(m)))
    _coef_table(io, "FIEGARCH($(m.p),d,$(m.q)) Model  [MA(∞) truncation K=$(m.truncation)]",
                names, vals, se; dist=:z, level=lv)

    fit_data = Any[
        "Observations"       length(m.y);
        "Log-likelihood"     _fmt(m.loglik; digits=4);
        "AIC"                _fmt(m.aic; digits=4);
        "BIC"                _fmt(m.bic; digits=4);
        "Memory d"           _fmt(m.d);
        "Truncation K"       m.truncation;
        "Converged"          _yesno(m.converged)
    ]
    _pretty_table(io, fit_data; column_labels=["Fit", "Value"], alignment=[:l, :r])
    _sig_legend(io)
end
