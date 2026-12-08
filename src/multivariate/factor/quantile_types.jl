# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Quantile Factor Model (QFM) via Iterative Quantile Regression (IQR) and Convolution Smoothing.

Implements Chen, Dolado & Gonzalo (2021):
``Q_{\\tau}(X_{it} \\mid f_t) = \\lambda_i(\\tau)' f_t(\\tau)``

Estimated by alternating batched quantile regressions (`_qreg_batch!`) or
convolution-smoothed L-BFGS optimization (`method=:smoothed_iqr`) with canonical
CDG (§2.1) factor/loading normalization:
``F'F / T = I_r, \\qquad \\Lambda'\\Lambda / N = \\mathrm{diag}(\\sigma_1^2 \\ge \\dots \\ge \\sigma_r^2 \\ge 0).``

Supports CDG (2021) Theorem 1 Powell/Hall–Sheather asymptotic standard errors
(with optional Newey–West HAC adjustment) and wild quantile bootstrap standard
errors with orthogonal Procrustes alignment.

References:
- Chen, L., Dolado, J. J., & Gonzalo, J. (2021). Quantile factor models.
  *Econometrica*, 89(2), 875–910.
- Fernandes, M., Guerre, E., & Horta, E. (2021). Smoothing quantile regressions.
  *Journal of Business & Economic Statistics*, 39(1), 338–357.
- He, Y., Kong, X., Yu, L., & Zhang, X. (2023). Quantile factor analysis for
  large-dimensional time series with smoothed quantile regression.
  *Journal of Econometrics*, 232(2), 367–390.
- Koenker, R., & Machado, J. A. F. (1999). Goodness of fit and related inference
  processes for quantile regression. *Journal of the American Statistical Association*,
  94(448), 1296–1310.
"""

import SpecialFunctions

# =============================================================================
# Quantile Factor Model Type
# =============================================================================

"""
    QuantileFactorModel{T<:AbstractFloat} <: AbstractFactorModel

Quantile factor model (Chen, Dolado & Gonzalo 2021) estimated at quantile `tau` via
Iterative Quantile Regression (`:iqr`) or Convolution-Smoothed QFA (`:smoothed_iqr`).

# Fields
- `X::Matrix{T}` — raw data panel (`T_obs × N`)
- `tau::T` — fitted quantile level in `(0, 1)`
- `factors::Matrix{T}` — normalized quantile factors (`T_obs × r`, `F'F / T_obs = I_r`)
- `loadings::Matrix{T}` — normalized quantile loadings (`N × r`, `Λ'Λ / N = diag(sigma_sq)`)
- `sigma_sq::Vector{T}` — factor strengths (`diag(Λ'Λ / N)`, descending)
- `common_component::Matrix{T}` — fitted common component (`T_obs × N`, in raw `X` units)
- `residuals::Matrix{T}` — `X - common_component` (in raw `X` units)
- `objective::T` — average check-function loss `(NT)⁻¹ Σ ρ_τ(X_proc - FΛ')`
- `pseudo_r2::Vector{T}` — Koenker–Machado per-series `1 - V̂_i(τ) / Ṽ_i(τ)`
- `r::Int` — number of quantile factors
- `method::Symbol` — estimation method (`:iqr` or `:smoothed_iqr`)
- `standardized::Bool` — whether `X` was standardized prior to estimation
- `converged::Bool` — whether the winning solver run satisfied the stopping rule
- `iterations::Int` — outer IQR or L-BFGS iterations performed by the winning run
- `se_loadings::Union{Nothing,Matrix{T}}` — optional loading SEs (`N × r`) when `se != :none`
- `se_factors::Union{Nothing,Matrix{T}}` — optional factor SEs (`T_obs × r`) when `se != :none`
- `varnames::Vector{String}` — variable names (`length N`)
- `manifest::Union{ReproManifest,Nothing}` — reproducibility metadata
"""
struct QuantileFactorModel{T<:AbstractFloat} <: AbstractFactorModel
    X::Matrix{T}
    tau::T
    factors::Matrix{T}
    loadings::Matrix{T}
    sigma_sq::Vector{T}
    common_component::Matrix{T}
    residuals::Matrix{T}
    objective::T
    pseudo_r2::Vector{T}
    r::Int
    method::Symbol
    standardized::Bool
    converged::Bool
    iterations::Int
    se_loadings::Union{Nothing,Matrix{T}}
    se_factors::Union{Nothing,Matrix{T}}
    varnames::Vector{String}
    manifest::Union{ReproManifest,Nothing}
end

# 17-arg constructor (all non-manifest fields positional; manifest optional kwarg)
QuantileFactorModel{T}(X, tau, factors, loadings, sigma_sq, common_component, residuals,
                       objective, pseudo_r2, r, method, standardized, converged, iterations,
                       se_loadings, se_factors, varnames;
                       manifest=nothing) where {T<:AbstractFloat} =
    QuantileFactorModel{T}(X, tau, factors, loadings, sigma_sq, common_component, residuals,
                           objective, pseudo_r2, r, method, standardized, converged, iterations,
                           se_loadings, se_factors, varnames, manifest)

# Full keyword constructor
function QuantileFactorModel(;
    X::AbstractMatrix{T},
    tau::Real,
    factors::AbstractMatrix{T},
    loadings::AbstractMatrix{T},
    sigma_sq::AbstractVector{T},
    common_component::AbstractMatrix{T},
    residuals::AbstractMatrix{T},
    objective::Real,
    pseudo_r2::AbstractVector{T},
    r::Int,
    method::Symbol=:iqr,
    standardized::Bool=false,
    converged::Bool=true,
    iterations::Int=0,
    se_loadings::Union{Nothing,AbstractMatrix{T}}=nothing,
    se_factors::Union{Nothing,AbstractMatrix{T}}=nothing,
    varnames::Vector{String}=["Var $i" for i in 1:size(X, 2)],
    manifest::Union{ReproManifest,Nothing}=nothing,
) where {T<:AbstractFloat}
    QuantileFactorModel{T}(
        Matrix{T}(X), T(tau), Matrix{T}(factors), Matrix{T}(loadings),
        Vector{T}(sigma_sq), Matrix{T}(common_component), Matrix{T}(residuals),
        T(objective), Vector{T}(pseudo_r2), r, method, standardized, converged, iterations,
        se_loadings === nothing ? nothing : Matrix{T}(se_loadings),
        se_factors === nothing ? nothing : Matrix{T}(se_factors),
        varnames, manifest,
    )
end

# =============================================================================
# Standardization, Normalization & Check-Loss Helpers
# =============================================================================

"""Standardize columns of `X`, returning `(X_proc, center, scale)`.

When `robust_scale=true`, centers by column median and scales by normalized IQR
`(q₇₅ − q₂₅) / 1.3489795003921634` with MAD and SD fallbacks, clamped below at `T(1e-8)`.
When `robust_scale=false`, uses mean and SD clamped below at `T(1e-8)`."""
function _qfm_standardize(X::Matrix{T}, robust_scale::Bool) where {T<:AbstractFloat}
    _, N = size(X)
    center = Vector{T}(undef, N)
    scale = Vector{T}(undef, N)
    iqr_norm = T(1.3489795003921634)
    mad_norm = T(1.482602218505602)
    floor_s = T(1e-8)

    @inbounds for i in 1:N
        col = @view X[:, i]
        if robust_scale
            c_i = T(Statistics.median(col))
            q75 = T(Statistics.quantile(col, 0.75))
            q25 = T(Statistics.quantile(col, 0.25))
            s_i = (q75 - q25) / iqr_norm
            if !isfinite(s_i) || s_i <= floor_s
                mad_s = mad_norm * T(Statistics.median(abs.(col .- c_i)))
                s_i = mad_s
                if !isfinite(s_i) || s_i <= floor_s
                    sd_s = T(Statistics.std(col))
                    s_i = isfinite(sd_s) ? sd_s : one(T)
                end
            end
            center[i] = c_i
            scale[i] = max(s_i, floor_s)
        else
            c_i = T(Statistics.mean(col))
            sd_s = T(Statistics.std(col))
            center[i] = c_i
            scale[i] = max(isfinite(sd_s) ? sd_s : one(T), floor_s)
        end
    end
    X_proc = (X .- center') ./ scale'
    return X_proc, center, scale
end

"""Canonical Chen–Dolado–Gonzalo (2021, §2.1) normalization of `(F_raw, Λ_raw)`.

Enforces `F'F / T_obs = I_r`, `Λ'Λ / N = diag(σ₁² ≥ … ≥ σ_r² ≥ 0)`, and a
deterministic sign convention (first entry of `Λ[:, j]` with `|entry| > 1e-8`,
or largest-magnitude entry if all tiny, is positive), preserving `F * Λ'`."""
function _qfm_normalize(F_raw::AbstractMatrix{T}, Λ_raw::AbstractMatrix{T}) where {T<:AbstractFloat}
    T_obs, r = size(F_raw)
    N = size(Λ_raw, 1)
    sqrt_T = sqrt(T(T_obs))
    sqrt_N = sqrt(T(N))

    Q_f, R_f = qr(F_raw ./ sqrt_T)
    F1 = sqrt_T .* Matrix(Q_f)
    Λ1 = Λ_raw * R_f'

    sv = svd(Λ1 ./ sqrt_N)
    F_norm = F1 * sv.V
    Λ_norm = (sqrt_N .* sv.U) .* sv.S'
    sigma_sq = sv.S .^ 2

    thresh = T(1e-8)
    @inbounds for j in 1:r
        col = @view Λ_norm[:, j]
        idx = findfirst(x -> abs(x) > thresh, col)
        i = idx === nothing ? argmax(abs.(col)) : idx
        if Λ_norm[i, j] < zero(T)
            Λ_norm[:, j] .*= -one(T)
            F_norm[:, j] .*= -one(T)
        end
    end

    return F_norm, Λ_norm, sigma_sq
end

"""Zero-allocation check-function loss `Σ_t ρ_τ(X[t, j] - dot(F[t, :], lam))`."""
function _qfm_col_check_loss(X::Matrix{T}, F::Matrix{T}, lam::AbstractVector{T},
                             j::Int, tau::T) where {T<:AbstractFloat}
    T_obs, r = size(F)
    acc = zero(T)
    @inbounds for t in 1:T_obs
        pred = zero(T)
        for k in 1:r
            pred += F[t, k] * lam[k]
        end
        u = X[t, j] - pred
        acc += u * (tau - (u < zero(T) ? one(T) : zero(T)))
    end
    return acc
end

"""Average QFM objective `(NT)⁻¹ Σ_{i,t} ρ_τ(X_proc[t, i] - (F * Λ')[t, i])`."""
function _qfm_objective(X_proc::Matrix{T}, F::Matrix{T}, Λ::Matrix{T},
                        tau::T) where {T<:AbstractFloat}
    T_obs, N = size(X_proc)
    total = zero(T)
    @inbounds for i in 1:N
        total += _qfm_col_check_loss(X_proc, F, @view(Λ[i, :]), i, tau)
    end
    return total / T(T_obs * N)
end

"""Koenker–Machado per-series pseudo-R²: `1 - V̂_i(τ) / Ṽ_i(τ)` on `X_proc`."""
function _qfm_pseudo_r2(X_proc::Matrix{T}, F::Matrix{T}, Λ::Matrix{T},
                        tau::T) where {T<:AbstractFloat}
    T_obs, N = size(X_proc)
    pr2 = Vector{T}(undef, N)
    @inbounds for i in 1:N
        v_hat = _qfm_col_check_loss(X_proc, F, @view(Λ[i, :]), i, tau)
        col = @view X_proc[:, i]
        q_i = T(Statistics.quantile(col, tau))
        v_tilde = zero(T)
        for t in 1:T_obs
            u = col[t] - q_i
            v_tilde += u * (tau - (u < zero(T) ? one(T) : zero(T)))
        end
        pr2[i] = v_tilde > zero(T) ? one(T) - v_hat / v_tilde : zero(T)
    end
    return pr2
end

# =============================================================================
# Initialization & Monotone IQR Solver
# =============================================================================

"""Initialize `T_obs × r` orthonormal factors (`F'F / T_obs = I_r`)."""
function _qfm_init_factors(X_proc::Matrix{T}, r::Int, tau::T, init::Symbol,
                           local_rng::AbstractRNG) where {T<:AbstractFloat}
    T_obs, N = size(X_proc)
    sqrt_T = sqrt(T(T_obs))

    if init === :pca
        sv = svd(X_proc)
        return sqrt_T .* sv.U[:, 1:r]
    elseif init === :quantile_svd
        # Robust Winsorized location + tail-asymmetry scale SVD (immune to Cauchy outliers)
        Z_loc = Matrix{T}(undef, T_obs, N)
        Z_scale = Matrix{T}(undef, T_obs, N)
        @inbounds for i in 1:N
            col = @view X_proc[:, i]
            med = T(Statistics.median(col))
            lo = T(Statistics.quantile(col, 0.05))
            hi = T(Statistics.quantile(col, 0.95))
            for t in 1:T_obs
                c = clamp(col[t], lo, hi)
                Z_loc[t, i] = c
                Z_scale[t, i] = abs(c - med)
            end
        end
        w = T(0.5) * abs(T(2) * tau - one(T))
        Z = w > T(1e-6) ? hcat(Z_loc, w .* Z_scale) : Z_loc
        sv = svd(Z)
        return sqrt_T .* sv.U[:, 1:r]
    else
        # :random
        F_raw = randn(local_rng, T, T_obs, r)
        return sqrt_T .* Matrix(qr(F_raw).Q)
    end
end

"""Run one monotone IQR trajectory from initial orthonormal factor matrix `F_init`."""
function _qfm_iqr_single(X_proc::Matrix{T}, X_proc_t::Matrix{T}, F_init::Matrix{T},
                         tau::T, max_iter::Int, tol_eff::T,
                         threaded::Bool) where {T<:AbstractFloat}
    T_obs, N = size(X_proc)
    r = size(F_init, 2)

    F_cur = copy(F_init)
    F_prev = Matrix{T}(undef, T_obs, r)
    F_cand = Matrix{T}(undef, T_obs, r)
    Lambda_cur = zeros(T, N, r)
    sigma_sq_cur = zeros(T, r)

    Lambda_cand_t = Matrix{T}(undef, r, N)
    F_cand_t = Matrix{T}(undef, r, T_obs)

    obj_trace = Vector{T}()
    sizehint!(obj_trace, min(max_iter, 64))
    obj_prev = T(Inf)
    converged = false
    iterations = 0
    sub_tol = sqrt(tol_eff)
    inv_sqrt_Tr = one(T) / sqrt(T(T_obs * r))

    for k in 1:max_iter
        copyto!(F_prev, F_cur)

        # 1. Update loadings Λ given F_cur
        _qreg_batch!(Lambda_cand_t, F_cur, X_proc, tau; threaded=threaded)
        updated = false
        if k == 1
            @inbounds for i in 1:N
                cand = @view Lambda_cand_t[:, i]
                if all(isfinite, cand)
                    for j in 1:r
                        Lambda_cur[i, j] = cand[j]
                    end
                end
            end
            updated = true
        else
            @inbounds for i in 1:N
                cand = @view Lambda_cand_t[:, i]
                all(isfinite, cand) || continue
                old_loss = _qfm_col_check_loss(X_proc, F_cur, @view(Lambda_cur[i, :]), i, tau)
                new_loss = _qfm_col_check_loss(X_proc, F_cur, cand, i, tau)
                if new_loss <= old_loss
                    for j in 1:r
                        Lambda_cur[i, j] = cand[j]
                    end
                    updated = true
                end
            end
        end

        # 2. Update factors F given Lambda_cur
        _qreg_batch!(F_cand_t, Lambda_cur, X_proc_t, tau; threaded=threaded)
        copyto!(F_cand, F_cur)
        @inbounds for t in 1:T_obs
            cand = @view F_cand_t[:, t]
            all(isfinite, cand) || continue
            old_loss = _qfm_col_check_loss(X_proc_t, Lambda_cur, @view(F_cur[t, :]), t, tau)
            new_loss = _qfm_col_check_loss(X_proc_t, Lambda_cur, cand, t, tau)
            if new_loss <= old_loss
                for j in 1:r
                    F_cand[t, j] = cand[j]
                end
                updated = true
            end
        end

        # 3. Canonical CDG normalization (preserves F * Λ' identically)
        if k == 1 || updated
            F_cur, Lambda_cur, sigma_sq_cur = _qfm_normalize(F_cand, Lambda_cur)
        end

        # 4. Record check-loss objective and check convergence (k >= 2)
        obj_cur = _qfm_objective(X_proc, F_cur, Lambda_cur, tau)
        push!(obj_trace, obj_cur)
        iterations = k

        if k >= 2
            obj_diff = abs(obj_prev - obj_cur)
            sub_diff = norm(F_cur - F_prev) * inv_sqrt_Tr
            if obj_diff <= tol_eff * max(one(T), obj_prev) && sub_diff <= sub_tol
                converged = true
                break
            end
        end
        obj_prev = obj_cur
    end

    return (
        factors = F_cur,
        loadings = Lambda_cur,
        sigma_sq = sigma_sq_cur,
        objective = obj_trace[end],
        converged = converged,
        iterations = iterations,
        obj_trace = obj_trace,
    )
end

# =============================================================================
# Convolution-Smoothed QFA Helpers (Fernandes–Guerre–Horta 2021; He et al. 2023)
# =============================================================================

"""Scalar convolution-smoothed check loss `l_{h,τ}(u)` and derivative `l'_{h,τ}(u)`.

Supports `:gaussian`, `:logistic` (overflow-safe), and `:epanechnikov` (exact `C¹`
piecewise polynomial integral). Generic over `Real` so `ForwardDiff.Dual` propagates."""
@inline function _qfm_smooth_loss_and_deriv(u::U, tau::Real, h::Real, kernel::Symbol) where {U<:Real}
    v = u / h
    tau_v = oftype(v, tau)
    one_v = one(v)
    if kernel === :gaussian
        half_v = oftype(v, 0.5)
        inv_sqrt2 = inv(sqrt(oftype(v, 2)))
        inv_sqrt2pi = inv(sqrt(oftype(v, 2) * oftype(v, pi)))
        Phi = half_v * SpecialFunctions.erfc(-v * inv_sqrt2)
        phi = exp(-half_v * v * v) * inv_sqrt2pi
        deriv = Phi - (one_v - tau_v)
        val = u * deriv + h * phi
        return val, deriv
    elseif kernel === :logistic
        if v >= zero(v)
            emv = exp(-v)
            sig = one_v / (one_v + emv)
            val = u * tau_v + h * log1p(emv)
            deriv = sig - (one_v - tau_v)
            return val, deriv
        else
            ev = exp(v)
            sig = ev / (one_v + ev)
            val = u * (tau_v - one_v) + h * log1p(ev)
            deriv = sig - (one_v - tau_v)
            return val, deriv
        end
    else
        # :epanechnikov — exact C¹ piecewise polynomial integral of (3/4)(1 - z²) 1(|z| ≤ 1)
        if v >= one_v
            return u * tau_v, tau_v
        elseif v <= -one_v
            dm = tau_v - one_v
            return u * dm, dm
        else
            v2 = v * v
            half_v = oftype(v, 0.5)
            val = u * (tau_v - half_v) +
                  (h * oftype(v, 0.0625)) * (oftype(v, 3) + oftype(v, 6) * v2 - v2 * v2)
            deriv = (tau_v - half_v) + oftype(v, 0.75) * v - oftype(v, 0.25) * v2 * v
            return val, deriv
        end
    end
end

"""Convolution-smoothed QFM objective `(NT)⁻¹ Σ l_{h,τ}(X_proc - F Λ')`.

Generic over `AbstractMatrix` and element types so `ForwardDiff.gradient` works directly."""
function _qfm_smooth_objective(X_proc::AbstractMatrix, F::AbstractMatrix,
                               Λ::AbstractMatrix, tau::Real, h::Real, kernel::Symbol)
    T_obs, N = size(X_proc)
    r = size(F, 2)
    z0 = zero(promote_type(eltype(X_proc), eltype(F), eltype(Λ), typeof(tau), typeof(h)))
    total = z0
    @inbounds for i in 1:N
        for t in 1:T_obs
            pred = z0
            for k in 1:r
                pred += F[t, k] * Λ[i, k]
            end
            u = X_proc[t, i] - pred
            val, _ = _qfm_smooth_loss_and_deriv(u, tau, h, kernel)
            total += val
        end
    end
    return total / (T_obs * N)
end

"""Analytical gradients `(∂M̃_{NT}/∂F, ∂M̃_{NT}/∂Λ)` of the smoothed QFM objective."""
function _qfm_smooth_grad(X_proc::AbstractMatrix{T}, F::AbstractMatrix{T},
                          Λ::AbstractMatrix{T}, tau::T, h::T, kernel::Symbol) where {T<:AbstractFloat}
    T_obs, N = size(X_proc)
    r = size(F, 2)
    U_buf = Matrix{T}(undef, T_obs, N)
    G_buf = Matrix{T}(undef, T_obs, N)
    grad_F = Matrix{T}(undef, T_obs, r)
    grad_L = Matrix{T}(undef, N, r)
    _qfm_smooth_fg!(grad_F, grad_L, X_proc, F, Λ, tau, h, kernel, U_buf, G_buf)
    return grad_F, grad_L
end

"""In-place smoothed objective and optional gradients `(grad_F, grad_Λ)` using pre-allocated buffers."""
function _qfm_smooth_fg!(grad_F::Union{Nothing,AbstractMatrix{T}},
                         grad_L::Union{Nothing,AbstractMatrix{T}},
                         X_proc::AbstractMatrix{T},
                         F::AbstractMatrix{T},
                         Λ::AbstractMatrix{T},
                         tau::T, h::T, kernel::Symbol,
                         U_buf::Matrix{T}, G_buf::Matrix{T}) where {T<:AbstractFloat}
    T_obs, N = size(X_proc)
    inv_NT = one(T) / T(T_obs * N)
    copyto!(U_buf, X_proc)
    mul!(U_buf, F, transpose(Λ), -one(T), one(T))

    need_grad = grad_F !== nothing || grad_L !== nothing
    total = zero(T)
    if need_grad
        @inbounds for i in 1:N
            for t in 1:T_obs
                val, deriv = _qfm_smooth_loss_and_deriv(U_buf[t, i], tau, h, kernel)
                total += val
                G_buf[t, i] = deriv * inv_NT
            end
        end
        if grad_F !== nothing
            mul!(grad_F, G_buf, Λ, -one(T), zero(T))
        end
        if grad_L !== nothing
            mul!(grad_L, transpose(G_buf), F, -one(T), zero(T))
        end
    else
        @inbounds for i in 1:N
            for t in 1:T_obs
                val, _ = _qfm_smooth_loss_and_deriv(U_buf[t, i], tau, h, kernel)
                total += val
            end
        end
    end
    return total * inv_NT
end

"""Rule-of-thumb smoothing bandwidth `h = max(0.05, std(resid_init) * (log(NT)/min(N,T))^0.25)`."""
function _qfm_smooth_bandwidth(X_proc::Matrix{T}, F_init::Matrix{T},
                               bandwidth::Union{Symbol,Real}) where {T<:AbstractFloat}
    if bandwidth isa Real
        return T(bandwidth)
    end
    T_obs, N = size(X_proc)
    Λ_init = (X_proc' * F_init) / T(T_obs)
    resid_init = X_proc - F_init * Λ_init'
    sd_r = T(Statistics.std(resid_init))
    if !isfinite(sd_r)
        sd_r = zero(T)
    end
    rate = (log(T(N * T_obs)) / T(min(N, T_obs)))^T(0.25)
    return max(T(0.05), sd_r * rate)
end

"""Run one convolution-smoothed QFA L-BFGS trajectory from initial orthonormal `F_init`."""
function _qfm_smooth_single(X_proc::Matrix{T}, F_init::Matrix{T}, tau::T, h::T,
                            kernel::Symbol, max_iter::Int, tol_eff::T) where {T<:AbstractFloat}
    T_obs, N = size(X_proc)
    r = size(F_init, 2)

    # Promote Float32 internally to Float64 so Optim.LBFGS line-search never stalls
    S = promote_type(T, Float64)
    X_opt = S === T ? X_proc : S.(X_proc)
    F0_opt = S === T ? F_init : S.(F_init)
    tau_opt = S(tau)
    h_opt = S(h)
    tol_opt = max(S(tol_eff), S(10) * eps(S))

    sqrt_T = sqrt(S(T_obs))
    sqrt_N = sqrt(S(N))
    inv_sqrt_T = one(S) / sqrt_T
    inv_sqrt_N = one(S) / sqrt_N

    U_buf = Matrix{S}(undef, T_obs, N)
    G_buf = Matrix{S}(undef, T_obs, N)

    # 1. Warm-start Λ holding F0_opt fixed
    Λ0_opt = (X_opt' * F0_opt) / S(T_obs)
    if !all(isfinite, Λ0_opt)
        fill!(Λ0_opt, zero(S))
    end
    L_tilde0 = vec(Λ0_opt .* inv_sqrt_N)
    L_mat_buf = Matrix{S}(undef, N, r)
    gL_buf = Matrix{S}(undef, N, r)

    function f_L(theta_L)
        copyto!(L_mat_buf, reshape(theta_L, N, r))
        L_mat_buf .*= sqrt_N
        return _qfm_smooth_fg!(nothing, nothing, X_opt, F0_opt, L_mat_buf,
                               tau_opt, h_opt, kernel, U_buf, G_buf)
    end
    function g_L!(G_vec, theta_L)
        copyto!(L_mat_buf, reshape(theta_L, N, r))
        L_mat_buf .*= sqrt_N
        _qfm_smooth_fg!(nothing, gL_buf, X_opt, F0_opt, L_mat_buf,
                        tau_opt, h_opt, kernel, U_buf, G_buf)
        gL_buf .*= sqrt_N
        copyto!(G_vec, vec(gL_buf))
        return G_vec
    end

    warm_iters = min(max_iter, 40)
    res_L = _minimize_unconstrained(f_L, L_tilde0;
        method=:lbfgs, grad! = g_L!, iterations=warm_iters,
        g_tol=max(tol_opt, S(1e-6)))
    L_tilde_warm = res_L.minimizer

    # 2. Joint L-BFGS over scaled parameters θ = [vec(F / √T); vec(Λ / √N)]
    nF = T_obs * r
    theta0 = Vector{S}(undef, nF + N * r)
    copyto!(@view(theta0[1:nF]), vec(F0_opt .* inv_sqrt_T))
    copyto!(@view(theta0[(nF + 1):end]), L_tilde_warm)

    F_mat_buf = Matrix{S}(undef, T_obs, r)
    gF_buf = Matrix{S}(undef, T_obs, r)

    function f_joint(theta)
        copyto!(F_mat_buf, reshape(@view(theta[1:nF]), T_obs, r))
        F_mat_buf .*= sqrt_T
        copyto!(L_mat_buf, reshape(@view(theta[(nF + 1):end]), N, r))
        L_mat_buf .*= sqrt_N
        return _qfm_smooth_fg!(nothing, nothing, X_opt, F_mat_buf, L_mat_buf,
                               tau_opt, h_opt, kernel, U_buf, G_buf)
    end
    function g_joint!(G_vec, theta)
        copyto!(F_mat_buf, reshape(@view(theta[1:nF]), T_obs, r))
        F_mat_buf .*= sqrt_T
        copyto!(L_mat_buf, reshape(@view(theta[(nF + 1):end]), N, r))
        L_mat_buf .*= sqrt_N
        _qfm_smooth_fg!(gF_buf, gL_buf, X_opt, F_mat_buf, L_mat_buf,
                        tau_opt, h_opt, kernel, U_buf, G_buf)
        gF_buf .*= sqrt_T
        gL_buf .*= sqrt_N
        copyto!(@view(G_vec[1:nF]), vec(gF_buf))
        copyto!(@view(G_vec[(nF + 1):end]), vec(gL_buf))
        return G_vec
    end

    res = _minimize_unconstrained(f_joint, theta0;
        method=:lbfgs, grad! = g_joint!, iterations=max_iter, g_tol=tol_opt)
    theta_hat = res.minimizer
    F_raw = sqrt_T .* reshape(theta_hat[1:nF], T_obs, r)
    L_raw = sqrt_N .* reshape(theta_hat[(nF + 1):end], N, r)

    F_norm_S, L_norm_S, sigma_sq_S = _qfm_normalize(F_raw, L_raw)
    F_norm = T === S ? F_norm_S : T.(F_norm_S)
    L_norm = T === S ? L_norm_S : T.(L_norm_S)
    sigma_sq = T === S ? sigma_sq_S : T.(sigma_sq_S)
    obj_check = _qfm_objective(X_proc, F_norm, L_norm, tau)

    return (
        factors = F_norm,
        loadings = L_norm,
        sigma_sq = sigma_sq,
        objective = obj_check,
        smooth_obj = T(res.minimum),
        converged = res.converged,
        iterations = res.iterations,
        obj_trace = T[obj_check],
    )
end

