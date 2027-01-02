# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Robust (outlier-resistant) linear regression: Huber/bisquare M-estimation via IRLS and
Yohai MM-estimation (fast-S subsampling scale seed + high-efficiency bisquare M-step).
Mirrors R `MASS::rlm(method="M"/"MM")`. Reuses `robust_inv` and `estimate_reg`.
"""


# =============================================================================
# ρ / ψ / weight functions (Huber & Tukey bisquare)
# =============================================================================
#
# Convention: `u = r/ŝ` is the scaled residual. The IRLS weight is `w(u) = ψ(u)/u`.
# For Huber:    ψ(u) = clamp(u,-k,k),  ρ(u) = u²/2 (|u|≤k) else k|u|-k²/2.
# For bisquare: ψ(u) = u(1-(u/c)²)² (|u|≤c) else 0,
#               ρ(u) = (c²/6)(1-(1-(u/c)²)³) (|u|≤c) else c²/6.

@inline function _rw_huber(u::T, k::T) where {T<:AbstractFloat}
    au = abs(u)
    au <= k ? one(T) : k / au                    # weight ψ/u = min(1, k/|u|)
end
@inline _psi_huber(u::T, k::T) where {T<:AbstractFloat} = clamp(u, -k, k)
@inline _psip_huber(u::T, k::T) where {T<:AbstractFloat} = abs(u) <= k ? one(T) : zero(T)
@inline function _rho_huber(u::T, k::T) where {T<:AbstractFloat}
    au = abs(u)
    au <= k ? au^2 / 2 : k * au - k^2 / 2
end

@inline function _rw_bisq(u::T, c::T) where {T<:AbstractFloat}
    au = abs(u)
    au <= c ? (one(T) - (u / c)^2)^2 : zero(T)   # weight ψ/u = (1-(u/c)²)²
end
@inline function _psi_bisq(u::T, c::T) where {T<:AbstractFloat}
    abs(u) <= c ? u * (one(T) - (u / c)^2)^2 : zero(T)
end
@inline function _psip_bisq(u::T, c::T) where {T<:AbstractFloat}
    a = (u / c)^2
    abs(u) <= c ? (one(T) - a) * (one(T) - 5a) : zero(T)
end
@inline function _rho_bisq(u::T, c::T) where {T<:AbstractFloat}
    a = (u / c)^2
    abs(u) <= c ? (c^2 / 6) * (one(T) - (one(T) - a)^3) : c^2 / 6
end

# Normalized-MAD scale (÷0.6745 ⇒ Fisher-consistent at the normal), taken about zero
# exactly as `MASS::rlm` (`median(abs(resid))/0.6745`).
@inline function _mad_scale(r::AbstractVector{T}) where {T<:AbstractFloat}
    s = median(abs.(r)) / T(0.6745)
    s > zero(T) ? s : (m = mean(abs.(r)); m > zero(T) ? m : eps(T))
end

# Weighted least squares β = (X'WX)⁻¹X'Wy via the √W-transformed normal equations.
function _wls_beta(X::AbstractMatrix{T}, y::AbstractVector{T},
                   w::AbstractVector{T}) where {T<:AbstractFloat}
    sw = sqrt.(w)
    Xw = X .* sw
    yw = y .* sw
    robust_inv(Symmetric(Xw' * Xw)) * (Xw' * yw)
end

# S-estimator M-scale: solve (1/n)Σρ((rᵢ)/s) = b for the bisquare ρ with tuning `c`.
# Monotone fixed-point s ← s·√(mean(ρ(r/s))/b) (Salibian-Barrera & Yohai 2006).
function _m_scale(r::AbstractVector{T}, c::T, b::T;
                  tol::T=T(1e-9), maxit::Int=200) where {T<:AbstractFloat}
    s = _mad_scale(r)
    s <= zero(T) && return eps(T)
    for _ in 1:maxit
        m = mean(_rho_bisq(ri / s, c) for ri in r)
        s_new = s * sqrt(m / b)
        (isfinite(s_new) && s_new > zero(T)) || break
        abs(s_new - s) <= tol * s && (s = s_new; break)
        s = s_new
    end
    s
end

# =============================================================================
# S-estimator constant b (50%-breakdown bisquare, tuning c0 = 1.548)
# =============================================================================
#
# `b = E_Φ[ρ(Z; c0)]` chosen so the S-estimator is consistent at the normal AND has
# 50% breakdown (b/ρ(∞) = 0.5). Value matches `lqs`/`rlm` (numerically integrated
# once; ρ(∞) = c0²/6 = 0.399384, b/ρ(∞) = 0.49991). See the `Rscript` provenance in
# `test/reg/test_robust.jl`.
const _S_C0 = 1.548
const _S_B  = 0.1996572094

# =============================================================================
# Fast-S subsampling (initial high-breakdown S-estimate for MM)
# =============================================================================
#
# Salibian-Barrera & Yohai (2006): draw random p-subsets, refine each with a couple of
# concentration (I-)steps, keep the lowest-scale candidates, then iterate them to
# convergence. Returns (β̂_S, ŝ_S). Seeded `rng` ⇒ reproducible subsamples.
function _fast_s(X::AbstractMatrix{T}, y::AbstractVector{T};
                 rng::Random.AbstractRNG,
                 n_resample::Int=500, k_step::Int=2, n_best::Int=5,
                 refine_maxit::Int=200, refine_tol::T=T(1e-8)) where {T<:AbstractFloat}
    n, p = size(X)
    c0 = T(_S_C0); b = T(_S_B)

    best_scales = fill(T(Inf), n_best)
    best_betas  = [zeros(T, p) for _ in 1:n_best]
    best_scale = T(Inf); best_beta = zeros(T, p)

    scratch = collect(1:n)
    # Random p-subsets and concentration steps routinely hit rank-deficient weighted
    # designs (some elemental sets / heavily-trimmed reweightings are collinear); the
    # pseudo-inverse fallback handles them and such candidates simply lose on scale.
    # Suppress the expected near-singular `@warn` spam from `robust_inv`.
    _suppress_warnings() do
    for _ in 1:n_resample
        # random p-subset via partial Fisher-Yates on `scratch`
        @inbounds for i in 1:p
            j = i + (rand(rng, 0:(n - i)))
            scratch[i], scratch[j] = scratch[j], scratch[i]
        end
        idx = @view scratch[1:p]
        Xs = X[idx, :]; ys = y[idx]
        beta = try
            Xs \ ys
        catch _err
            _is_numerical_fallback_error(_err) || rethrow(_err)
            continue
        end
        all(isfinite, beta) || continue

        # concentration (I-)steps
        for _s in 1:k_step
            r = y .- X * beta
            s = _m_scale(r, c0, b)
            u = r ./ s
            w = _rw_bisq.(u, c0)
            beta = _wls_beta(X, y, w)
            all(isfinite, beta) || break
        end
        all(isfinite, beta) || continue
        s = _m_scale(y .- X * beta, c0, b)

        # keep if it improves the worst retained candidate
        wmax, wpos = findmax(best_scales)
        if s < wmax
            best_scales[wpos] = s
            best_betas[wpos] = copy(beta)
        end
    end

    # fully refine the best candidates, track the global minimum scale
    for cand in 1:n_best
        isfinite(best_scales[cand]) || continue
        beta = best_betas[cand]
        for _ in 1:refine_maxit
            r = y .- X * beta
            s = _m_scale(r, c0, b)
            u = r ./ s
            w = _rw_bisq.(u, c0)
            beta_new = _wls_beta(X, y, w)
            all(isfinite, beta_new) || break
            delta = norm(beta_new - beta) / max(norm(beta), eps(T))
            beta = beta_new
            delta <= refine_tol && break
        end
        s = _m_scale(y .- X * beta, c0, b)
        if s < best_scale
            best_scale = s
            best_beta = beta
        end
    end
    if !isfinite(best_scale)
        # Fallback if all random p-subsets were singular: OLS start + bisquare I-steps
        beta = Matrix{T}(robust_inv(Symmetric(X' * X))) * (X' * y)
        for _ in 1:refine_maxit
            r = y .- X * beta
            s = _m_scale(r, c0, b)
            w = _rw_bisq.(r ./ s, c0)
            beta_new = _wls_beta(X, y, w)
            all(isfinite, beta_new) || break
            delta = norm(beta_new - beta) / max(norm(beta), eps(T))
            beta = beta_new
            delta <= refine_tol && break
        end
        best_beta = beta
        best_scale = _m_scale(y .- X * beta, c0, b)
    end
    end  # _suppress_warnings
    best_beta, best_scale
end

# =============================================================================
# Proposal 2 joint scale update (Huber & Tukey bisquare)
# =============================================================================
#
# s solves (1/(n-p))Σ ψ(rᵢ/s)² = κ, κ = E_Φ[ψ(Z)²].
# Fixed point s² ← s²·(1/((n-p)κ))Σ ψ(rᵢ/s)².
function _kappa_huber(k::T) where {T<:AbstractFloat}
    Φk = cdf(Normal(), k); φk = pdf(Normal(), k)
    (2Φk - one(T)) - 2k * φk + k^2 * (2 * (one(T) - Φk))
end
function _kappa_bisq(c::T) where {T<:AbstractFloat}
    # E_Φ[Z² (1 - Z²/c²)⁴ 1_{|Z| ≤ c}] via exact truncated Gaussian even moments M_{2r}(c)
    Φc = cdf(Normal(), c); φc = pdf(Normal(), c)
    m0 = 2Φc - one(T)
    m2 = m0 - 2 * c * φc
    m4 = 3 * m2 - 2 * c^3 * φc
    m6 = 5 * m4 - 2 * c^5 * φc
    m8 = 7 * m6 - 2 * c^7 * φc
    m10 = 9 * m8 - 2 * c^9 * φc
    ic2 = one(T) / (c^2)
    m2 - 4 * ic2 * m4 + 6 * ic2^2 * m6 - 4 * ic2^3 * m8 + ic2^4 * m10
end
function _prop2_scale(r::AbstractVector{T}, s0::T, k::T, n::Int, p::Int,
                      psi::Symbol=:huber;
                      tol::T=T(1e-9), maxit::Int=200) where {T<:AbstractFloat}
    κ = psi == :bisquare ? _kappa_bisq(k) : _kappa_huber(k)
    s = s0 > zero(T) ? s0 : _mad_scale(r)
    denom = T(n - p) * κ
    for _ in 1:maxit
        acc = zero(T)
        for ri in r
            ψ = psi == :bisquare ? _psi_bisq(ri / s, k) : _psi_huber(ri / s, k)
            acc += ψ^2
        end
        s_new = s * sqrt(acc / denom)
        (isfinite(s_new) && s_new > zero(T)) || break
        abs(s_new - s) <= tol * s && (s = s_new; break)
        s = s_new
    end
    s
end

# =============================================================================
# estimate_robust — public entry point
# =============================================================================

"""
    estimate_robust(y, X; psi=:huber, method=:m, k=nothing, max_iter=50,
                    tol=max(T(1e-6), default_abstol(T)), scale_update=:mad,
                    rng=Random.default_rng(), seed=nothing, n_resample=500,
                    varnames=nothing, depvar="y") -> RobustRegModel{T}

Fit an outlier-resistant linear regression by M- or MM-estimation.

`X` should include an intercept column. Mirrors R `MASS::rlm`.

# Arguments
- `y::AbstractVector`, `X::AbstractMatrix` — response and regressors (`n × k`).

# Keyword Arguments
- `psi::Symbol=:huber` — influence function: `:huber` (default) or `:bisquare` (Tukey biweight).
  Forced to `:bisquare` when `method = :mm`.
- `method::Symbol=:m` — `:m` (M-estimation, default) or `:mm` (Yohai MM-estimation).
- `k::Union{Nothing,Real}=nothing` — ψ tuning constant. Defaults to `1.345` (Huber, 95% Gaussian
  efficiency) or `4.685` (bisquare, ≈95% efficiency). Do not change silently.
- `max_iter::Int=50` — maximum IRLS iterations.
- `tol::Real=max(T(1e-6), default_abstol(T))` — IRLS residual-convergence tolerance.
- `scale_update::Symbol=:mad` — `:mad` (default; normalized MAD each iteration) or `:proposal2`
  (Huber Proposal-2 joint scale updating). M-estimation only.
- `rng::Random.AbstractRNG=Random.default_rng()` — RNG seeding the MM fast-S subsampling (reproducible).
- `seed::Union{Integer,Nothing}=nothing` — optional integer seed overriding `rng`.
- `n_resample::Int=500` — number of fast-S random p-subsets (MM only).
- `varnames::Union{Nothing,Vector{String}}=nothing` — coefficient names.
- `collinearity::Symbol=:omit` — rank-deficiency handling (`:omit` to drop collinear columns or `:error` to throw `SingularSystemError`).
- `depvar::String="y"` — dependent variable name.

# Estimation
M-estimation runs IRLS: at each step form scaled residuals `uᵢ = rᵢ/ŝ` (ŝ = normalized
MAD), weights `wᵢ = ψ(uᵢ)/uᵢ`, and update `β = (X'WX)⁻¹X'Wy`. MM-estimation seeds a
high-breakdown S-estimate of scale (bisquare, 50% breakdown, via fast-S subsampling) then
fixes that scale and re-estimates `β` by a high-efficiency bisquare M-step; `m.scale`
returns the S-scale.

Covariance is the Huber–Ronchetti sandwich
`V = ŝ²·[(1/n)Σψ(uᵢ)²] / [(1/n)Σψ'(uᵢ)]² · (X'X)⁻¹`.

# Returns
`RobustRegModel{T}`. The `weights` field carries the final ψ-weights — points with
`wᵢ ≈ 0` are downweighted outliers.

# Examples
```julia
using MacroEconometricModels
d = load_example(:stackloss)
y = d.data[:, 4]
X = hcat(ones(21), d.data[:, 1:3])
m = estimate_robust(y, X; psi=:huber, method=:m)
report(m)
```

# References
- Huber, P. J. (1964). *Annals of Mathematical Statistics* 35(1), 73-101.
- Yohai, V. J. (1987). *Annals of Statistics* 15(2), 642-656.
- Huber, P. J. & Ronchetti, E. M. (2009). *Robust Statistics*. 2nd ed. Wiley.
"""
function estimate_robust(y::AbstractVector{T}, X::AbstractMatrix{T};
                         psi::Symbol=:huber,
                         method::Symbol=:m,
                         k::Union{Nothing,Real}=nothing,
                         max_iter::Int=50,
                         tol::Real=max(T(1e-6), default_abstol(T)),
                         scale_update::Symbol=:mad,
                         rng::Random.AbstractRNG=Random.default_rng(),
                         seed::Union{Integer,Nothing}=nothing,
                         n_resample::Int=500,
                         varnames::Union{Nothing,Vector{String}}=nothing,
                         collinearity::Symbol=:omit,
                         depvar::String="y") where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    _validate_data(y, "y")
    _validate_data(X, "X")
    n = length(y)
    p = size(X, 2)
    size(X, 1) == n || throw(ArgumentError("X must have $n rows (got $(size(X, 1)))"))
    p >= 1 || throw(ArgumentError("X must have at least 1 column"))
    n > p || throw(ArgumentError("Need n > p (n=$n, p=$p)"))
    method in (:m, :mm) || throw(ArgumentError("method must be :m or :mm; got :$method"))
    psi in (:huber, :bisquare) ||
        throw(ArgumentError("psi must be :huber or :bisquare; got :$psi"))
    scale_update in (:mad, :proposal2) ||
        throw(ArgumentError("scale_update must be :mad or :proposal2; got :$scale_update"))
    k === nothing || (isfinite(k) && k > 0) ||
        throw(ArgumentError("tuning constant k must be finite and positive; got $k"))

    Xm = Matrix{T}(X); yv = Vector{T}(y)
    vn = something(varnames, [all(==(one(T)), @view Xm[:, j]) ? "(Intercept)" : "x$j"
                              for j in 1:p])
    length(vn) == p || throw(ArgumentError("varnames must have length $p"))

    keep_mask, omitted_names, cond_est = _resolve_collinearity(Xm, vn, collinearity;
                                                               caller="estimate_robust")
    keep_idx = findall(keep_mask)
    p_eff = length(keep_idx)
    p_eff == 0 && throw(SingularSystemError(
        "estimate_robust: all regressor columns are zero or linearly dependent.";
        cond=cond_est, collinear_vars=omitted_names))
    n > p_eff || throw(ArgumentError("Need n > p_eff (n=$n, p_eff=$p_eff)"))
    X_fit = p_eff == p ? Xm : Xm[:, keep_idx]

    tolT = T(tol)

    if method == :mm
        # MM: forced bisquare, high-efficiency tuning; S-scale held fixed in the M-step.
        psi = :bisquare
        c = k === nothing ? T(4.685) : T(k)
        beta_fit, s_scale = _fast_s(X_fit, yv; rng=rng, n_resample=n_resample)
        beta_fit = Vector{T}(beta_fit)
        converged = false
        iters = 0
        delta = T(Inf)
        r = yv .- X_fit * beta_fit
        for it in 1:max_iter
            iters = it
            u = r ./ s_scale
            w = _rw_bisq.(u, c)
            beta_new = _wls_beta(X_fit, yv, w)
            r_new = yv .- X_fit * beta_new
            delta = sqrt(sum(abs2, r_new .- r) / max(T(1e-20), sum(abs2, r)))
            beta_fit = beta_new; r = r_new
            if delta <= tolT
                converged = true
                break
            end
        end
        converged || _warn_nonconvergence("estimate_robust (:mm)", iters, max_iter; metric=delta)
        scale = s_scale
        tuning = c
        u = r ./ scale
        weights = _rw_bisq.(u, c)
        psip = _psip_bisq.(u, c)
        psival = _psi_bisq.(u, c)
        rho_used = uu -> _rho_bisq(uu, c)
    else
        # M-estimation via IRLS, LS start (reuse estimate_reg), MAD (or Proposal-2) scale.
        beta_fit = Vector{T}(estimate_reg(yv, X_fit; cov_type=:ols, collinearity=collinearity).beta)
        c = if k !== nothing
            T(k)
        else
            psi == :huber ? T(1.345) : T(4.685)
        end
        rwfun = psi == :huber ? (uu -> _rw_huber(uu, c)) : (uu -> _rw_bisq(uu, c))
        converged = false
        iters = 0
        delta = T(Inf)
        r = yv .- X_fit * beta_fit
        s = _mad_scale(r)
        for it in 1:max_iter
            iters = it
            s = scale_update == :proposal2 ? _prop2_scale(r, s, c, n, p_eff, psi) : _mad_scale(r)
            u = r ./ s
            w = rwfun.(u)
            beta_new = _wls_beta(X_fit, yv, w)
            r_new = yv .- X_fit * beta_new
            delta = sqrt(sum(abs2, r_new .- r) / max(T(1e-20), sum(abs2, r)))
            beta_fit = beta_new; r = r_new
            if delta <= tolT
                converged = true
                break
            end
        end
        converged || _warn_nonconvergence("estimate_robust (:m)", iters, max_iter; metric=delta)
        scale = scale_update == :proposal2 ? _prop2_scale(r, s, c, n, p_eff, psi) : _mad_scale(r)
        tuning = c
        u = r ./ scale
        if psi == :huber
            weights = _rw_huber.(u, c)
            psip = _psip_huber.(u, c)
            psival = _psi_huber.(u, c)
            rho_used = uu -> _rho_huber(uu, c)
        else
            weights = _rw_bisq.(u, c)
            psip = _psip_bisq.(u, c)
            psival = _psi_bisq.(u, c)
            rho_used = uu -> _rho_bisq(uu, c)
        end
    end

    fitted = X_fit * beta_fit
    resid = yv .- fitted

    # High-breakdown Huber–Ronchetti / Koller–Stahel sandwich covariance:
    # V = ŝ² · (n/(n-p_eff)) · κ_HR² · J⁻¹ M J⁻¹
    # where M = Σ ψ(uᵢ)² xᵢxᵢ', J = Σ ψ'(uᵢ) xᵢxᵢ' (falling back to the SPD weighted bread
    # (mean(ψ')/mean(w))·Σ wᵢ xᵢxᵢ' if redescending ψ' makes J indefinite), and
    # κ_HR = 1 + (p_eff/n)·Var(ψ')/mean(ψ')² (Huber 1981 eq. 7.6.9; Huber & Ronchetti 2009).
    # Zero-weight leverage outliers contribute zero to both J and M (no breakdown collapse).
    mean_psip = mean(psip)
    vcov_fit = if mean_psip > eps(T)
        var_psip = sum(abs2, psip .- mean_psip) / T(n)
        kappa_hr = one(T) + (T(p_eff) / T(n)) * (var_psip / mean_psip^2)
        M_mat = Matrix{T}(Symmetric((X_fit .* (psival .^ 2))' * X_fit))
        J_raw = Matrix{T}(Symmetric((X_fit .* psip)' * X_fit))
        ev_J = eigvals(Symmetric(J_raw))
        J_use = if !isempty(ev_J) && minimum(ev_J) > T(1e-8) * max(maximum(ev_J), one(T))
            J_raw
        else
            mean_w = max(mean(weights), eps(T))
            (mean_psip / mean_w) .* Matrix{T}(Symmetric((X_fit .* weights)' * X_fit))
        end
        Jinv = Matrix{T}(robust_inv(Hermitian(J_use)))
        V = (scale^2 * (T(n) / T(n - p_eff)) * kappa_hr^2) .* (Jinv * M_mat * Jinv)
        Matrix{T}(T(0.5) .* (V .+ V'))
    else
        fill(T(NaN), p_eff, p_eff)
    end

    beta = zeros(T, p)
    beta[keep_idx] .= beta_fit
    vcov_mat = zeros(T, p, p)
    vcov_mat[keep_idx, keep_idx] .= vcov_fit

    # Robust R² = 1 − Σρ(rᵢ/ŝ)/Σρ((yᵢ−median y)/ŝ).
    ymed = median(yv)
    num = sum(rho_used(ri / scale) for ri in resid)
    den = sum(rho_used((yi - ymed) / scale) for yi in yv)
    robust_r2 = den > zero(T) ? one(T) - num / den : zero(T)

    result = RobustRegModel{T}(yv, Xm, Vector{T}(beta), vcov_mat, T(scale), Vector{T}(weights),
                               Vector{T}(resid), Vector{T}(fitted), psi, method, T(tuning),
                               T(robust_r2), vn, converged, iters; depvar=depvar)
    return _with_manifest(result, capture_manifest(; seed=seed, rng=rng, data=(yv, Xm),
        settings=Dict{String,Any}(
            "n_resample" => n_resample, "psi" => String(psi),
            "method" => String(method), "max_iter" => max_iter,
            "tol" => Float64(tol), "scale_update" => String(scale_update))))
end

# Float fallback: convert integer / mixed arrays to Float64
function estimate_robust(y::AbstractVector, X::AbstractMatrix; kwargs...)
    estimate_robust(Float64.(y), Float64.(X); kwargs...)
end
