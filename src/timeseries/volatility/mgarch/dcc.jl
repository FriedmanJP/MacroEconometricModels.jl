# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
DCC-GARCH (Engle 2002) with optional Aielli (2013) cDCC correction. Two-step QMLE: the
univariate GARCH margins (REUSED from `estimate_garch`) are estimated first and held
fixed; the correlation dynamics `(a, b)` are then estimated by maximizing the second-stage
correlation quasi-likelihood, conditioning on the fixed standardized residuals.
"""


# =============================================================================
# DCC correlation recursion
# =============================================================================

@inline function _mgarch_sigmoid(x::T) where {T}
    if x >= zero(T)
        ex = exp(-x)
        return one(T) / (one(T) + ex)
    else
        ex = exp(x)
        return ex / (one(T) + ex)
    end
end

# Logit-simplex map θ ∈ ℝ² → (a, b) with a,b ≥ 0 and a+b < 1.
# s = σ(θ₁) is the persistence a+b ∈ (0,1); λ = σ(θ₂) splits it: a = sλ, b = s(1-λ).
function _dcc_ab(theta::AbstractVector{T}) where {T}
    s = _mgarch_sigmoid(theta[1])
    lam = _mgarch_sigmoid(theta[2])
    a = s * lam
    b = s * (one(T) - lam)
    a, b
end

function _dcc_theta0(a::T, b::T) where {T}
    s = clamp(a + b, T(1e-4), one(T) - T(1e-4))
    lam = clamp(a / s, T(1e-4), one(T) - T(1e-4))
    [log(s / (one(T) - s)), log(lam / (one(T) - lam))]
end

"""
    _aielli_target_S(a, b, z) -> Matrix{S}

Aielli (2013, JBES, Theorem 2.1 & §3.2) consistent correlation targeting matrix
``\\hat{S}(a, b) = \\mathrm{corr}\\!\\big(T^{-1}\\sum_{t=1}^T q_t^*(a,b) q_t^*(a,b)'\\big)``,
where the diagonal elements evolve via the scalar recursion
``q_{ii,t} = (1 - a - b) + (a z_{i,t-1}^2 + b) q_{ii,t-1}`` (with ``q_{ii,1} = 1``)
and ``q_{i,t}^* = \\sqrt{q_{ii,t}}\\, z_{i,t}``. Type-generic in `(a, b)` for ForwardDiff.
"""
function _aielli_target_S(a::S, b::S, z::AbstractMatrix{T}) where {S,T}
    Tn, n = size(z)
    om = one(S) - a - b
    eps_S = S(_kalman_eps(S))
    qii = ones(S, n)
    qs = Vector{S}(undef, n)
    Smat = zeros(S, n, n)
    @inbounds for t in 1:Tn
        for i in 1:n
            zi = S(z[t, i])
            qi = qii[i] > eps_S ? qii[i] : eps_S
            qs[i] = sqrt(qi) * zi
            qii[i] = om + (a * zi * zi + b) * qi
        end
        for j in 1:n
            qj = qs[j]
            for i in 1:j
                Smat[i, j] += qs[i] * qj
            end
        end
    end
    invT = one(S) / S(Tn)
    @inbounds for j in 1:n, i in 1:j
        v = Smat[i, j] * invT
        Smat[i, j] = v
        Smat[j, i] = v
    end
    Rhat = Matrix{S}(undef, n, n)
    d_buf = Vector{S}(undef, n)
    _corr_from_cov!(Rhat, d_buf, Smat)
    return Rhat
end

"""
    _dcc_R_path(z, a, b, Qbar; correction=:none) -> Array{T,3}

Time-varying correlation path. With standard targeting (`correction=:none`):

``Q_t = (1-a-b)\\bar{Q} + a\\,z_{t-1}z_{t-1}' + b\\,Q_{t-1}``,
``R_t = \\mathrm{diag}(Q_t)^{-1/2} Q_t \\mathrm{diag}(Q_t)^{-1/2}``,

with `Q_1 = Q̄`. With Aielli (2013) cDCC (`correction=:aielli`), uses the consistent
correlation target ``\\hat{S}(a, b) = \\mathrm{corr}(T^{-1}\\sum q_t^* q_t^{*\\prime})``
and replaces the outer product with `q*_{t-1} q*_{t-1}'`, `q*_t = diag(Q_t)^{1/2} z_t`.
"""
function _dcc_R_path(z::AbstractMatrix{T}, a::T, b::T, Qbar::AbstractMatrix{T};
                     correction::Symbol=:none) where {T}
    Tn, n = size(z)
    R = Array{T,3}(undef, n, n, Tn)
    target = correction === :aielli ? _aielli_target_S(a, b, z) : Matrix{T}(Qbar)
    Q = copy(target)
    om = (one(T) - a - b)
    @inbounds for t in 1:Tn
        Rt = _corr_from_cov(Q)
        R[:, :, t] .= Rt
        zt = @view z[t, :]
        if correction === :aielli
            qs = Vector{T}(undef, n)
            for i in 1:n
                qs[i] = sqrt(max(Q[i, i], eps(T))) * zt[i]
            end
            outer = qs * qs'
        else
            outer = Vector{T}(zt) * Vector{T}(zt)'
        end
        Q = om .* target .+ a .* outer .+ b .* Q
        Q = (Q + Q') ./ 2
    end
    R
end

@inline function _corr_from_cov!(R::Matrix{S}, d::Vector{S}, Q::Matrix{S}) where {S}
    n = size(Q, 1)
    eps_S = S(_kalman_eps(S))
    @inbounds for i in 1:n
        qii = Q[i, i]
        d[i] = sqrt(qii > eps_S ? qii : eps_S)
    end
    @inbounds for j in 1:n
        dj = d[j]
        for i in 1:n
            if i == j
                R[i, j] = one(S)
            else
                r = Q[i, j] / (d[i] * dj)
                R[i, j] = clamp(r, -one(S), one(S))
            end
        end
    end
    return R
end

# Second-stage correlation quasi-log-likelihood contributions (Engle 2002, step 2):
# ℓ_t = -½ ( log|R_t| + z_t' R_t⁻¹ z_t ). Uses a single in-place Cholesky factorization
# per step and pre-allocated n × n buffers. Type-generic in `ab` for ForwardDiff.
function _dcc_corr_contribs(ab::AbstractVector{S}, z::AbstractMatrix{T},
                            Qbar::AbstractMatrix{T}, correction::Symbol) where {S,T}
    Tn, n = size(z)
    a = ab[1]; b = ab[2]
    om = one(S) - a - b
    target = correction === :aielli ? _aielli_target_S(a, b, z) : Matrix{S}(Qbar)
    Q = copy(target)
    Rt = Matrix{S}(undef, n, n)
    d_buf = Vector{S}(undef, n)
    zt = Vector{S}(undef, n)
    w = Vector{S}(undef, n)
    qs = correction === :aielli ? Vector{S}(undef, n) : Vector{S}(undef, 0)
    out = Vector{S}(undef, Tn)
    for t in 1:Tn
        _corr_from_cov!(Rt, d_buf, Q)
        @inbounds for i in 1:n
            zi = S(z[t, i])
            zt[i] = zi
            w[i] = zi
        end
        F = cholesky!(Symmetric(Rt, :L); check=false)
        if issuccess(F)
            ld = zero(S)
            @inbounds for i in 1:n
                ld += log(F.factors[i, i])
            end
            ld *= S(2)
            ldiv!(F.L, w)
            quad = dot(w, w)
        else
            _corr_from_cov!(Rt, d_buf, Q)
            L = safe_cholesky(Rt; silent=true)
            ld = zero(S)
            @inbounds for i in 1:n
                ld += log(L[i, i])
            end
            ld *= S(2)
            ldiv!(L, w)
            quad = dot(w, w)
        end
        @inbounds out[t] = -S(0.5) * (ld + quad)
        if correction === :aielli
            @inbounds for i in 1:n
                qs[i] = d_buf[i] * zt[i]
            end
            @inbounds for j in 1:n
                qj = qs[j]
                for i in 1:j
                    val = om * target[i, j] + a * (qs[i] * qj) + b * Q[i, j]
                    Q[i, j] = val
                    Q[j, i] = val
                end
            end
        else
            @inbounds for j in 1:n
                zj = zt[j]
                for i in 1:j
                    val = om * target[i, j] + a * (zt[i] * zj) + b * Q[i, j]
                    Q[i, j] = val
                    Q[j, i] = val
                end
            end
        end
    end
    return out
end

# Zero-allocation scalar NLL hot path (single Cholesky + pre-allocated n × n buffers;
# no length-T contribution vector allocated during optimization).
function _dcc_neg_corr_loglik(a::S, b::S, z::AbstractMatrix{T},
                              Qbar::AbstractMatrix{T}, correction::Symbol) where {S,T}
    Tn, n = size(z)
    om = one(S) - a - b
    target = correction === :aielli ? _aielli_target_S(a, b, z) : Matrix{S}(Qbar)
    Q = copy(target)
    Rt = Matrix{S}(undef, n, n)
    d_buf = Vector{S}(undef, n)
    zt = Vector{S}(undef, n)
    w = Vector{S}(undef, n)
    qs = correction === :aielli ? Vector{S}(undef, n) : Vector{S}(undef, 0)
    nll = zero(S)
    for t in 1:Tn
        _corr_from_cov!(Rt, d_buf, Q)
        @inbounds for i in 1:n
            zi = S(z[t, i])
            zt[i] = zi
            w[i] = zi
        end
        F = cholesky!(Symmetric(Rt, :L); check=false)
        issuccess(F) || return S(Inf)
        ld = zero(S)
        @inbounds for i in 1:n
            ld += log(F.factors[i, i])
        end
        ld *= S(2)
        ldiv!(F.L, w)
        nll += S(0.5) * (ld + dot(w, w))
        if correction === :aielli
            @inbounds for i in 1:n
                qs[i] = d_buf[i] * zt[i]
            end
            @inbounds for j in 1:n
                qj = qs[j]
                for i in 1:j
                    val = om * target[i, j] + a * (qs[i] * qj) + b * Q[i, j]
                    Q[i, j] = val
                    Q[j, i] = val
                end
            end
        else
            @inbounds for j in 1:n
                zj = zt[j]
                for i in 1:j
                    val = om * target[i, j] + a * (zt[i] * zj) + b * Q[i, j]
                    Q[i, j] = val
                    Q[j, i] = val
                end
            end
        end
    end
    return nll
end

_dcc_neg_corr_loglik(ab::AbstractVector, z::AbstractMatrix, Qbar::AbstractMatrix, correction::Symbol) =
    _dcc_neg_corr_loglik(ab[1], ab[2], z, Qbar, correction)

# =============================================================================
# DCC estimation
# =============================================================================

"""
    estimate_dcc(Y, p=1, q=1; correction=:none, max_iter=2000) -> MGARCHModel

Dynamic Conditional Correlation GARCH (Engle 2002) via two-step QMLE.

**Step 1** — fit a univariate GARCH(p,q) to each column of `Y` (T×n) with
[`estimate_garch`](@ref) and collect standardized residuals `zₜ`.

**Step 2** — correlation targeting `Q̄ = (1/T) Σₜ zₜz'ₜ`; estimate `(a,b)` by maximizing
the correlation quasi-likelihood

``\\ell_c(a,b) = -\\tfrac12 \\sum_t \\big( \\log|R_t| + z_t' R_t^{-1} z_t \\big)``

subject to `a,b ≥ 0` and `a+b < 1` (enforced by a logit-simplex reparametrization). The
margins are held fixed inside the `(a,b)` objective — they are NOT re-estimated.

# Arguments
- `Y::AbstractMatrix`: `T × n` matrix of return series.
- `p::Int=1`, `q::Int=1`: GARCH / ARCH orders for every univariate margin.

# Keyword Arguments
- `correction::Symbol=:none`: `:none` for standard DCC (Engle 2002), or `:aielli` for
  cDCC (Aielli 2013), replacing `zₜz'ₜ` with `q*ₜq*'ₜ`, `q*ₜ = diag(Qₜ)^{1/2} zₜ`, and
  computing consistent correlation targeting `Ŝ(a, b) = corr(T⁻¹ Σ q*ₜ q*'ₜ)` inside the
  second-stage objective.
- `max_iter::Int=2000`: Maximum optimizer iterations (ForwardDiff L-BFGS with Nelder–Mead fallback).
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Returns
- [`MGARCHModel`](@ref) with `kind = :dcc`, a time-varying `R::Array{T,3}`, and
  the second-stage QML sandwich covariance of `(a,b)` cached in `param_vcov`. Setting
  `a = b = 0` reduces the model exactly to CCC.

# Examples
```julia
m = estimate_dcc(Y)
a, b = coef(m)
Rt = correlations(m)     # n×n×T time-varying correlations
```
"""
function estimate_dcc(Y::AbstractMatrix{T}, p::Int=1, q::Int=1;
                      correction::Symbol=:none, max_iter::Int=2000,
                      dates::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    correction in (:none, :aielli) ||
        throw(ArgumentError("correction must be :none or :aielli, got :$correction"))
    max_iter >= 1 || throw(ArgumentError("max_iter must be >= 1, got $max_iter"))
    Ymat, Tn, n = _mgarch_validate(Y)
    dts = _coerce_model_dates(dates; len=Tn)
    margins, mu, D, z, resid = _fit_margins(Ymat, p, q)

    Qbar = _uncentered_Q(z)

    obj = theta -> begin
        a_th, b_th = _dcc_ab(theta)
        _dcc_neg_corr_loglik(a_th, b_th, z, Qbar, correction)
    end
    theta0 = _dcc_theta0(T(0.03), T(0.95))
    res = try
        _minimize_unconstrained(obj, theta0; method=:lbfgs, ad=:forward, iterations=max_iter)
    catch _err
        _is_optimizer_fallback_error(_err) || rethrow(_err)
        _OptResult{T}(copy(theta0), T(Inf), false, 0)
    end
    if !res.converged || !isfinite(res.minimum)
        start_th = (all(isfinite, res.minimizer) && isfinite(res.minimum) && res.minimum < obj(theta0)) ?
                   res.minimizer : theta0
        res_nm = _minimize_unconstrained(obj, start_th; method=:nelder_mead, iterations=max_iter)
        if !isfinite(res.minimum) || res_nm.minimum <= res.minimum
            res = res_nm
        end
    end
    a, b = _dcc_ab(res.minimizer)
    ab = T[a, b]

    Rbar_store = correction === :aielli ? _aielli_target_S(a, b, z) : _corr_from_cov(Qbar)
    R = _dcc_R_path(z, a, b, Qbar; correction=correction)
    H = _build_H(D, R)
    loglik = _mgarch_loglik(resid, H)

    # Include n(n-1)/2 targeted correlation parameters so nested CCC vs DCC AIC/BIC are directly comparable
    k = sum(StatsAPI.dof(g) for g in margins) + n * (n - 1) ÷ 2 + 2
    aic_val, bic_val = _compute_aic_bic(loglik, k, Tn)

    # Second-stage QML sandwich covariance in unconstrained θ-space + delta method (avoids boundary NaN).
    param_vcov = try
        th_opt = res.minimizer
        Hmat = _numerical_hessian(obj, th_opt)
        S = ForwardDiff.jacobian(th -> begin
            a_t, b_t = _dcc_ab(th)
            _dcc_corr_contribs(vcat(a_t, b_t), z, Qbar, correction)
        end, th_opt)
        V_th = _qmle_sandwich_cov(Hmat, S)
        J = ForwardDiff.jacobian(th -> begin
            a_t, b_t = _dcc_ab(th)
            vcat(a_t, b_t)
        end, th_opt)
        V = Matrix{T}(J * V_th * J')
        (V + V') ./ 2
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        fill(T(NaN), 2, 2)
    end

    converged = res.converged && isfinite(res.minimum) && all(g -> g.converged, margins)
    converged || _warn_nonconvergence("estimate_dcc", res.iterations, max_iter; metric=loglik)

    MGARCHModel{T}(Ymat, mu, margins, H, R, Rbar_store, ab,
                   ["a", "b"], param_vcov, loglik, aic_val, bic_val,
                   :dcc, correction, :none, converged, n, dts)
end

estimate_dcc(Y::AbstractMatrix, p::Int=1, q::Int=1; kwargs...) = estimate_dcc(Float64.(Y), p, q; kwargs...)
