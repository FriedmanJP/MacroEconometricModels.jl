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
    _dcc_R_path(z, a, b, Qbar; correction=:none) -> Array{T,3}

Time-varying correlation path. With standard targeting (`correction=:none`):

``Q_t = (1-a-b)\\bar{Q} + a\\,z_{t-1}z_{t-1}' + b\\,Q_{t-1}``,
``R_t = \\mathrm{diag}(Q_t)^{-1/2} Q_t \\mathrm{diag}(Q_t)^{-1/2}``,

with `Q_1 = Q̄`. The Aielli (2013) cDCC correction replaces the outer product with
`q*_{t-1} q*_{t-1}'` where `q*_t = diag(Q_t)^{1/2} z_t`, removing the standard-DCC
targeting bias in the correlation intercept.
"""
function _dcc_R_path(z::AbstractMatrix{T}, a::T, b::T, Qbar::AbstractMatrix{T};
                     correction::Symbol=:none) where {T}
    Tn, n = size(z)
    R = Array{T,3}(undef, n, n, Tn)
    Q = Matrix{T}(Qbar)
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
        Q = om .* Qbar .+ a .* outer .+ b .* Q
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
    Q = Matrix{S}(Qbar)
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
                    val = om * S(Qbar[i, j]) + a * (qs[i] * qj) + b * Q[i, j]
                    Q[i, j] = val
                    Q[j, i] = val
                end
            end
        else
            @inbounds for j in 1:n
                zj = zt[j]
                for i in 1:j
                    val = om * S(Qbar[i, j]) + a * (zt[i] * zj) + b * Q[i, j]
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
    Q = Matrix{S}(Qbar)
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
                    val = om * S(Qbar[i, j]) + a * (qs[i] * qj) + b * Q[i, j]
                    Q[i, j] = val
                    Q[j, i] = val
                end
            end
        else
            @inbounds for j in 1:n
                zj = zt[j]
                for i in 1:j
                    val = om * S(Qbar[i, j]) + a * (zt[i] * zj) + b * Q[i, j]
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
  cDCC (Aielli 2013), replacing `zₜz'ₜ` with `q*ₜq*'ₜ`, `q*ₜ = diag(Qₜ)^{1/2} zₜ`, which
  removes the standard-DCC intercept-targeting bias.
- `max_iter::Int=2000`: Maximum optimizer iterations per Nelder-Mead stage.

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
                      correction::Symbol=:none, max_iter::Int=2000) where {T<:AbstractFloat}
    correction in (:none, :aielli) ||
        throw(ArgumentError("correction must be :none or :aielli, got :$correction"))
    max_iter >= 1 || throw(ArgumentError("max_iter must be >= 1, got $max_iter"))
    Ymat, Tn, n = _mgarch_validate(Y)
    margins, mu, D, z, resid = _fit_margins(Ymat, p, q)

    Qbar = _uncentered_Q(z)

    obj = theta -> begin
        a_th, b_th = _dcc_ab(theta)
        _dcc_neg_corr_loglik(a_th, b_th, z, Qbar, correction)
    end
    theta0 = _dcc_theta0(T(0.03), T(0.95))
    res = try
        _minimize_unconstrained(obj, theta0; method=:lbfgs, ad=:forward, iterations=max_iter)
    catch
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

    R = _dcc_R_path(z, a, b, Qbar; correction=correction)
    H = _build_H(D, R)
    loglik = _mgarch_loglik(resid, H)

    k = sum(StatsAPI.dof(g) for g in margins) + 2
    aic_val, bic_val = _compute_aic_bic(loglik, k, Tn)

    # Second-stage QML sandwich covariance of (a,b), evaluated at the optimum.
    param_vcov = try
        Hmat = _numerical_hessian(x -> _dcc_neg_corr_loglik(x, z, Qbar, correction), ab)
        S = ForwardDiff.jacobian(x -> _dcc_corr_contribs(x, z, Qbar, correction), ab)
        V = Matrix{T}(_qmle_sandwich_cov(Hmat, S))
        (V + V') ./ 2
    catch
        fill(T(NaN), 2, 2)
    end

    converged = res.converged && all(g -> g.converged, margins)
    converged || _warn_nonconvergence("estimate_dcc", res.iterations, max_iter; metric=loglik)

    MGARCHModel{T}(Ymat, mu, margins, H, R, _corr_from_cov(Qbar), ab,
                   ["a", "b"], param_vcov, loglik, aic_val, bic_val,
                   :dcc, correction, :none, converged, n)
end

estimate_dcc(Y::AbstractMatrix, p::Int=1, q::Int=1; kwargs...) = estimate_dcc(Float64.(Y), p, q; kwargs...)
