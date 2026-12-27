# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Stochastic Volatility model estimation via Kim-Shephard-Chib (1998) Gibbs sampler
with Omori et al. (2007) 10-component mixture approximation.

Three variants:
1. Basic SV (Taylor 1986)
2. SV with leverage (correlated innovations)
3. SV with Student-t errors
"""

# =============================================================================
# Omori et al. (2007) 10-component mixture for log(χ²₁)
# =============================================================================

# Mixture weights, means, variances from Omori et al. (2007), Table 1
const _KSC_WEIGHTS = [
    0.00609, 0.04775, 0.13057, 0.20674, 0.22715,
    0.18842, 0.12047, 0.05591, 0.01575, 0.00115
]

const _KSC_MEANS = [
    1.92677, 1.34744, 0.73504, 0.02266, -0.85173,
    -1.97278, -3.46788, -5.55246, -8.68384, -14.65000
]

const _KSC_VARIANCES = [
    0.11265, 0.17788, 0.26768, 0.40611, 0.62699,
    0.98583, 1.57469, 2.54498, 4.16591, 7.33342
]

# Bivariate mixture linear approximation coefficients a_j, b_j from Omori et al. (2007), Table 1:
#   exp(ξ_t / 2) ≈ exp(m_j / 2) * (a_j + b_j * (ξ_t - m_j))  for ξ_t | (s_t = j) ~ N(m_j, v_j²)
const _OMORI_A = [
    1.01418, 1.02248, 1.03403, 1.05207, 1.08153,
    1.13114, 1.21754, 1.37454, 1.68327, 2.50097
]

const _OMORI_B = [
    0.50710, 0.51124, 0.51701, 0.52604, 0.54076,
    0.56557, 0.60877, 0.68728, 0.84163, 1.25049
]

const _OMORI_EXP_HALF_M = exp.(_KSC_MEANS ./ 2)

# =============================================================================
# Core KSC Gibbs Steps
# =============================================================================

"""Draw mixture indicators s_t | h_t, y* from discrete posterior (in-place)."""
function _ksc_draw_indicators!(s::Vector{Int}, log_probs::Vector{T},
                                y_star::Vector{T}, h::Vector{T},
                                rng::AbstractRNG=Random.default_rng()) where {T}
    n = length(y_star)

    for t in 1:n
        resid = y_star[t] - h[t]
        for k in 1:10
            log_probs[k] = log(T(_KSC_WEIGHTS[k])) -
                           T(0.5) * log(T(_KSC_VARIANCES[k])) -
                           T(0.5) * (resid - T(_KSC_MEANS[k]))^2 / T(_KSC_VARIANCES[k])
        end
        # Normalize in log space
        max_lp = maximum(log_probs)
        probs = log_probs  # reuse buffer for normalized probs
        for k in 1:10
            probs[k] = exp(log_probs[k] - max_lp)
        end
        s_sum = sum(probs)
        for k in 1:10
            probs[k] /= s_sum
        end

        # Sample from categorical
        u = rand(rng, T)
        cumprob = zero(T)
        s[t] = 10
        for k in 1:10
            cumprob += probs[k]
            if u <= cumprob
                s[t] = k
                break
            end
        end
    end
    s
end

"""Draw mixture indicators s_t | h_t, y* from discrete posterior."""
function _ksc_draw_indicators(y_star::Vector{T}, h::Vector{T},
                              rng::AbstractRNG=Random.default_rng()) where {T}
    n = length(y_star)
    s = Vector{Int}(undef, n)
    log_probs = Vector{T}(undef, 10)
    _ksc_draw_indicators!(s, log_probs, y_star, h, rng)
end

"""
Forward-Filtering Backward-Sampling (FFBS) for latent log-volatilities (in-place).

Given the linear Gaussian state-space (conditional on mixture indicators):
    y*_t = h_t + ξ_t,    ξ_t ~ N(m_{s_t}, v²_{s_t})
    h_t = μ + φ(h_{t-1} - μ) + σ_η η_t

Writes drawn h_{1:T} into `h_out`, using `h_filt` and `P_filt` as workspace.
"""
function _ksc_ffbs!(h_out::Vector{T}, h_filt::Vector{T}, P_filt::Vector{T},
                    y_star::Vector{T}, s::Vector{Int},
                    mu::T, phi::T, sigma_eta::T,
                    rng::AbstractRNG=Random.default_rng()) where {T}
    n = length(y_star)
    sigma2_eta = sigma_eta^2

    # Initialize from stationary distribution
    h_pred = mu
    P_pred = sigma2_eta / max(one(T) - phi^2, T(1e-8))

    for t in 1:n
        m_st = T(_KSC_MEANS[s[t]])
        v_st = T(_KSC_VARIANCES[s[t]])

        # Update step
        innov = y_star[t] - m_st - h_pred
        F_t = P_pred + v_st
        K_t = P_pred / F_t  # Kalman gain

        h_filt[t] = h_pred + K_t * innov
        P_filt[t] = P_pred * (one(T) - K_t)

        # Predict step (for next t)
        if t < n
            h_pred = mu + phi * (h_filt[t] - mu)
            P_pred = phi^2 * P_filt[t] + sigma2_eta
        end
    end

    # Backward sampling
    h_out[n] = h_filt[n] + sqrt(max(P_filt[n], T(1e-12))) * randn(rng, T)

    for t in (n-1):-1:1
        # Smoother gain
        h_pred_tp1 = mu + phi * (h_filt[t] - mu)
        P_pred_tp1 = phi^2 * P_filt[t] + sigma2_eta
        J_t = phi * P_filt[t] / P_pred_tp1

        h_smooth = h_filt[t] + J_t * (h_out[t+1] - h_pred_tp1)
        P_smooth = P_filt[t] * sigma2_eta / P_pred_tp1
        P_smooth = max(P_smooth, T(1e-12))

        h_out[t] = h_smooth + sqrt(P_smooth) * randn(rng, T)
    end

    h_out
end

"""FFBS allocating variant (for external callers)."""
function _ksc_ffbs(y_star::Vector{T}, s::Vector{Int},
                   mu::T, phi::T, sigma_eta::T,
                   rng::AbstractRNG=Random.default_rng()) where {T}
    n = length(y_star)
    h_out = Vector{T}(undef, n)
    h_filt = Vector{T}(undef, n)
    P_filt = Vector{T}(undef, n)
    _ksc_ffbs!(h_out, h_filt, P_filt, y_star, s, mu, phi, sigma_eta, rng)
end

"""
Draw parameters (μ, φ, σ_η) | h_{1:T} via conjugate updates and MH.

- σ_η²: Inverse-Gamma conjugate update (including stationary initial state h₁)
- μ: Exact Gaussian conjugate update given (φ, σ_η)
- φ: Metropolis-Hastings on logit((1+φ)/2) with stationarity constraint |φ| < 1
"""
function _ksc_draw_params(h::Vector{T}, mu_curr::T, phi_curr::T, sigma_eta_curr::T,
                          rng::AbstractRNG=Random.default_rng()) where {T}
    n = length(h)

    # --- Draw σ_η² from exact IG posterior including h₁ ~ N(μ, σ_η² / (1 - φ²)) ---
    # Prior: σ_η² ~ IG(a0, b0) with a0=2.5, b0=0.025 (weakly informative)
    a0 = T(2.5)
    b0 = T(0.025)
    omphi2 = max(one(T) - phi_curr^2, T(1e-8))
    ss = omphi2 * (h[1] - mu_curr)^2
    @inbounds for t in 2:n
        resid = h[t] - mu_curr - phi_curr * (h[t-1] - mu_curr)
        ss += resid^2
    end
    a_post = a0 + T(n) / T(2)
    b_post = b0 + ss / T(2)
    sigma2_eta_new = b_post / rand(rng, Gamma(a_post))  # IG draw via reciprocal of Gamma
    sigma_eta_new = sqrt(sigma2_eta_new)

    # --- Draw μ from exact conjugate Gaussian posterior (prior: μ ~ N(0, 10²)) ---
    omphi = one(T) - phi_curr
    tau_post = T(0.01) + (omphi2 + T(n - 1) * omphi^2) / sigma2_eta_new
    sum_r = zero(T)
    @inbounds for t in 2:n
        sum_r += h[t] - phi_curr * h[t-1]
    end
    mu_mean = (omphi2 * h[1] + omphi * sum_r) / (sigma2_eta_new * tau_post)
    mu_new = mu_mean + randn(rng, T) / sqrt(tau_post)

    # --- Draw φ via MH on logit((1 + φ) / 2) ---
    logit_phi_curr = log((one(T) + phi_curr) / max(one(T) - phi_curr, T(1e-10)))
    logit_phi_prop = logit_phi_curr + T(0.1) * randn(rng, T)
    phi_prop = (T(2) / (one(T) + exp(-logit_phi_prop))) - one(T)

    if abs(phi_prop) < T(0.9999)
        function _loglik_h(mu_val::T, phi_val::T, se::T) where {T}
            se2 = se^2
            P0 = se2 / max(one(T) - phi_val^2, T(1e-8))
            ll = -T(0.5) * log(P0) - T(0.5) * (h[1] - mu_val)^2 / P0
            @inbounds for t in 2:n
                resid_t = h[t] - mu_val - phi_val * (h[t-1] - mu_val)
                ll += -T(0.5) * log(se2) - T(0.5) * resid_t^2 / se2
            end
            ll
        end

        ll_curr = _loglik_h(mu_new, phi_curr, sigma_eta_new)
        ll_prop = _loglik_h(mu_new, phi_prop, sigma_eta_new)

        # Prior: (φ+1)/2 ~ Beta(20, 1.5)
        log_prior_curr = T(19) * log(max((one(T) + phi_curr) / T(2), T(1e-10))) +
                         T(0.5) * log(max((one(T) - phi_curr) / T(2), T(1e-10)))
        log_prior_prop = T(19) * log(max((one(T) + phi_prop) / T(2), T(1e-10))) +
                         T(0.5) * log(max((one(T) - phi_prop) / T(2), T(1e-10)))

        # Jacobian for logit transform: |dφ/d(logit)| = (1 - φ²) / 2
        log_jac_curr = log(max((one(T) - phi_curr^2) / T(2), T(1e-10)))
        log_jac_prop = log(max((one(T) - phi_prop^2) / T(2), T(1e-10)))

        log_alpha = (ll_prop + log_prior_prop + log_jac_prop) -
                    (ll_curr + log_prior_curr + log_jac_curr)

        if log(rand(rng, T)) < log_alpha
            return (mu_new, phi_prop, sigma_eta_new)
        end
    end

    (mu_new, phi_curr, sigma_eta_new)
end

"""
Exact conditional log-likelihood `log p(h₁:ₜ | y₁:ₜ₋₁, μ, φ, σ_η, ρ, λ)` under leverage.
"""
function _ksc_loglik_h_leverage(h::Vector{T}, y::Vector{T},
                                mu::T, phi::T, sigma_eta::T, rho::T,
                                lambda::Union{Nothing,Vector{T}}=nothing) where {T}
    n = length(h)
    se2 = sigma_eta^2
    P0 = se2 / max(one(T) - phi^2, T(1e-8))
    ll = -T(0.5) * log(P0) - T(0.5) * (h[1] - mu)^2 / P0
    se2_cond = se2 * max(one(T) - rho^2, T(1e-8))
    log_se2_cond = log(se2_cond)
    inv_se2_cond = one(T) / se2_cond
    rho_se = rho * sigma_eta
    @inbounds for t in 2:n
        scale_t = lambda === nothing ? one(T) : sqrt(lambda[t-1])
        z_prev = scale_t * y[t-1] * exp(-h[t-1] / T(2))
        resid_t = h[t] - mu - phi * (h[t-1] - mu) - rho_se * z_prev
        ll += -T(0.5) * log_se2_cond - T(0.5) * resid_t^2 * inv_se2_cond
    end
    return ll
end

"""
Draw parameters `(μ, φ, σ_η)` conditioned on leverage `ρ` (Omori et al. 2007).
"""
function _ksc_draw_params_leverage(h::Vector{T}, y::Vector{T},
                                   mu_curr::T, phi_curr::T, sigma_eta_curr::T, rho_curr::T,
                                   rng::AbstractRNG=Random.default_rng();
                                   lambda::Union{Nothing,Vector{T}}=nothing) where {T}
    n = length(h)

    # --- 1. Exact conjugate Gaussian draw for μ | h, y, λ, φ, σ_η, ρ ---
    se2 = sigma_eta_curr^2
    se2_cond = se2 * max(one(T) - rho_curr^2, T(1e-8))
    omphi = one(T) - phi_curr
    omphi2 = max(one(T) - phi_curr^2, T(1e-8))
    tau_post = T(0.01) + omphi2 / se2 + T(n - 1) * omphi^2 / se2_cond
    rho_se = rho_curr * sigma_eta_curr
    sum_r = zero(T)
    @inbounds for t in 2:n
        scale_t = lambda === nothing ? one(T) : sqrt(lambda[t-1])
        z_prev = scale_t * y[t-1] * exp(-h[t-1] / T(2))
        sum_r += h[t] - phi_curr * h[t-1] - rho_se * z_prev
    end
    mu_mean = (omphi2 * h[1] / se2 + omphi * sum_r / se2_cond) / tau_post
    mu_new = mu_mean + randn(rng, T) / sqrt(tau_post)

    # --- 2. MH draw for φ | h, y, λ, μ_new, σ_η, ρ ---
    phi_new = phi_curr
    logit_phi_curr = log((one(T) + phi_curr) / max(one(T) - phi_curr, T(1e-10)))
    logit_phi_prop = logit_phi_curr + T(0.1) * randn(rng, T)
    phi_prop = (T(2) / (one(T) + exp(-logit_phi_prop))) - one(T)
    if abs(phi_prop) < T(0.9999)
        ll_curr = _ksc_loglik_h_leverage(h, y, mu_new, phi_curr, sigma_eta_curr, rho_curr, lambda)
        ll_prop = _ksc_loglik_h_leverage(h, y, mu_new, phi_prop, sigma_eta_curr, rho_curr, lambda)
        log_prior_curr = T(19) * log(max((one(T) + phi_curr) / T(2), T(1e-10))) +
                         T(0.5) * log(max((one(T) - phi_curr) / T(2), T(1e-10)))
        log_prior_prop = T(19) * log(max((one(T) + phi_prop) / T(2), T(1e-10))) +
                         T(0.5) * log(max((one(T) - phi_prop) / T(2), T(1e-10)))
        log_jac_curr = log(max((one(T) - phi_curr^2) / T(2), T(1e-10)))
        log_jac_prop = log(max((one(T) - phi_prop^2) / T(2), T(1e-10)))
        log_alpha = (ll_prop + log_prior_prop + log_jac_prop) -
                    (ll_curr + log_prior_curr + log_jac_curr)
        if log(rand(rng, T)) < log_alpha
            phi_new = phi_prop
        end
    end

    # --- 3. MH draw for σ_η on log-scale | h, y, λ, μ_new, φ_new, ρ ---
    # Prior σ_η² ~ IG(a0=2.5, b0=0.025); under τ = log(σ_η), p(τ) ∝ exp(-2 a0 τ - b0 e^{-2τ})
    a0 = T(2.5)
    b0 = T(0.025)
    sigma_eta_new = sigma_eta_curr
    log_se_curr = log(max(sigma_eta_curr, T(1e-6)))
    log_se_prop = log_se_curr + T(0.1) * randn(rng, T)
    se_prop = exp(log_se_prop)
    if T(1e-5) < se_prop < T(10.0)
        ll_curr = _ksc_loglik_h_leverage(h, y, mu_new, phi_new, sigma_eta_curr, rho_curr, lambda)
        ll_prop = _ksc_loglik_h_leverage(h, y, mu_new, phi_new, se_prop, rho_curr, lambda)
        lp_curr = -T(2) * a0 * log_se_curr - b0 / (sigma_eta_curr^2)
        lp_prop = -T(2) * a0 * log_se_prop - b0 / (se_prop^2)
        if log(rand(rng, T)) < (ll_prop + lp_prop) - (ll_curr + lp_curr)
            sigma_eta_new = se_prop
        end
    end

    return (mu_new, phi_new, sigma_eta_new)
end

# =============================================================================
# Student-t variant: draw scale mixture variables
# =============================================================================

"""Draw unit-variance Student-t scale mixture variables κ_t ~ Gamma(ν/2, (ν-2)/2) | y_t, h_t, ν (in-place)."""
function _ksc_draw_lambda!(lambda::Vector{T}, y::Vector{T}, h::Vector{T}, nu::T,
                           rng::AbstractRNG=Random.default_rng();
                           leverage::Bool=false, mu::T=zero(T), phi::T=zero(T),
                           sigma_eta::T=one(T), rho::T=zero(T)) where {T}
    n = length(y)
    se2_cond = max(sigma_eta^2 * (one(T) - rho^2), T(1e-12))
    inv_2s2 = T(0.5) / se2_cond
    rho_se = rho * sigma_eta
    for t in 1:n
        a = (nu + one(T)) / T(2)
        b = (nu - T(2) + y[t]^2 * exp(-h[t])) / T(2)
        lam_prop = rand(rng, Gamma(a)) / b  # Gamma(shape=a, rate=b)
        if leverage && t < n && rho != zero(T)
            # Independence-MH correction for leverage transition p(h_{t+1} | h_t, y_t, λ_t, ρ)
            dh = h[t + 1] - mu - phi * (h[t] - mu)
            z_base = y[t] * exp(-h[t] / T(2))
            r_prop = dh - rho_se * sqrt(lam_prop) * z_base
            r_curr = dh - rho_se * sqrt(lambda[t]) * z_base
            log_alpha = -inv_2s2 * (r_prop^2 - r_curr^2)
            if log(rand(rng, T)) < log_alpha
                lambda[t] = lam_prop
            end
        else
            lambda[t] = lam_prop
        end
    end
    lambda
end

"""Draw scale mixture variables λ_t | y_t, h_t, ν for Student-t SV."""
function _ksc_draw_lambda(y::Vector{T}, h::Vector{T}, nu::T,
                          rng::AbstractRNG=Random.default_rng()) where {T}
    lambda = Vector{T}(undef, length(y))
    _ksc_draw_lambda!(lambda, y, h, nu, rng)
end

"""Draw degrees of freedom ν | λ_{1:T} via MH with log-normal proposal."""
function _ksc_draw_nu(lambda::Vector{T}, nu_curr::T,
                     rng::AbstractRNG=Random.default_rng()) where {T}
    n = length(lambda)

    # Proposal
    nu_prop = exp(log(nu_curr) + T(0.1) * randn(rng, T))
    nu_prop < T(2.01) && return nu_curr

    # Log-likelihood of unit-variance Student-t precision variables κ_t ~ Gamma(ν/2, rate=(ν-2)/2)
    function _loglik_nu(nu::T)
        a = nu / T(2)
        r = (nu - T(2)) / T(2)
        ll = n * (a * log(r) - loggamma(a)) + (a - one(T)) * sum(log, lambda) - r * sum(lambda)
        ll
    end

    ll_curr = _loglik_nu(nu_curr)
    ll_prop = _loglik_nu(nu_prop)

    # Prior: ν ~ Exponential(0.1) truncated to (2, ∞)
    log_prior_curr = -T(0.1) * nu_curr
    log_prior_prop = -T(0.1) * nu_prop

    # Log-normal proposal Jacobian
    log_jac = log(nu_prop) - log(nu_curr)

    log_alpha = (ll_prop + log_prior_prop + log_jac) - (ll_curr + log_prior_curr)
    if log(rand(rng, T)) < log_alpha
        return nu_prop
    end
    nu_curr
end

# =============================================================================
# Leverage variant helpers
# =============================================================================

"""
Draw mixture indicators `s_t | h_{1:T}, y*, d, μ, φ, σ_η, ρ` under the Omori, Chib,
Shephard & Nakajima (2007) 10-component bivariate Gaussian mixture (in-place).
"""
function _ksc_draw_indicators_leverage!(s::Vector{Int}, log_probs::Vector{T},
                                        y_star::Vector{T}, y::Vector{T}, h::Vector{T},
                                        mu::T, phi::T, sigma_eta::T, rho::T,
                                        rng::AbstractRNG=Random.default_rng()) where {T}
    n = length(y_star)
    sigma2_cond = max(sigma_eta^2 * (one(T) - rho^2), T(1e-12))
    inv_2s2 = T(0.5) / sigma2_cond
    rho_se = rho * sigma_eta

    @inbounds for t in 1:n
        resid = y_star[t] - h[t]
        has_next = t < n
        d_t = y[t] >= zero(T) ? one(T) : -one(T)
        dh = has_next ? (h[t + 1] - mu - phi * (h[t] - mu)) : zero(T)
        for k in 1:10
            m_k = T(_KSC_MEANS[k])
            v_k = T(_KSC_VARIANCES[k])
            diff_obs = resid - m_k
            lp = log(T(_KSC_WEIGHTS[k])) - T(0.5) * log(v_k) - T(0.5) * diff_obs^2 / v_k
            if has_next
                mu_lev = d_t * rho_se * T(_OMORI_EXP_HALF_M[k]) * (T(_OMORI_A[k]) + T(_OMORI_B[k]) * diff_obs)
                lp -= inv_2s2 * (dh - mu_lev)^2
            end
            log_probs[k] = lp
        end
        max_lp = maximum(log_probs)
        s_sum = zero(T)
        for k in 1:10
            pk = exp(log_probs[k] - max_lp)
            log_probs[k] = pk
            s_sum += pk
        end
        inv_sum = one(T) / s_sum
        u = rand(rng, T)
        cumprob = zero(T)
        s[t] = 10
        for k in 1:10
            cumprob += log_probs[k] * inv_sum
            if u <= cumprob
                s[t] = k
                break
            end
        end
    end
    return s
end

"""
    _ksc_ffbs_leverage!(h_out, h_filt, P_filt, h_pred_buf, P_pred_buf, phi_eff_buf,
                        y_star, y, s, mu, phi, sigma_eta, rho, rng)

Exact Omori, Chib, Shephard & Nakajima (2007) 10-component bivariate Gaussian mixture
FFBS for leverage SV conditional on `d_t = sign(y_t)` and mixture indicators `s_t`
(in-place, zero allocations).

Conditional on `s_t = j` and `d_t = sign(y_t)`:
    y*_t = m_j + h_t + δ_t,                      δ_t ~ N(0, v_j²)
    h_{t+1} = μ(1-φ) + α_t + φ h_t + ω_t,        ω_t = β_t δ_t + σ_η√(1-ρ²) u_t
with exact observation-state cross-covariance `G_t = Cov(ω_t, δ_t) = β_t v_j²`, where
`α_t = d_t ρ σ_η exp(m_j/2) a_j` and `β_t = d_t ρ σ_η exp(m_j/2) b_j`. Equivalently,
substituting `δ_t = y*_t - m_j - h_t` yields the exact de-correlated linear Gaussian
transition `h_{t+1} = [μ(1-φ) + α_t + β_t(y*_t - m_j)] + (φ - β_t) h_t + σ_η√(1-ρ²) u_t`
with `u_t ⊥ δ_t` and algebraically positive backward variance
`P_smooth = P_filt[t] * σ²_cond / P_pred[t+1]`.
"""
function _ksc_ffbs_leverage!(h_out::Vector{T}, h_filt::Vector{T}, P_filt::Vector{T},
                             h_pred_buf::Vector{T}, P_pred_buf::Vector{T},
                             phi_eff_buf::Vector{T},
                             y_star::Vector{T}, y::Vector{T}, s::Vector{Int},
                             mu::T, phi::T, sigma_eta::T, rho::T,
                             rng::AbstractRNG=Random.default_rng()) where {T}
    n = length(y_star)
    sigma2_eta = sigma_eta^2
    sigma2_cond = sigma2_eta * max(one(T) - rho^2, T(1e-8))
    rho_se = rho * sigma_eta
    mu_one_minus_phi = mu * (one(T) - phi)

    # Stationary initial prior for h_1
    h_pred = mu
    P_pred = sigma2_eta / max(one(T) - phi^2, T(1e-8))

    @inbounds for t in 1:n
        h_pred_buf[t] = h_pred
        P_pred_buf[t] = P_pred

        st = s[t]
        m_st = T(_KSC_MEANS[st])
        v_st = T(_KSC_VARIANCES[st])

        innov = y_star[t] - m_st - h_pred
        F_t = P_pred + v_st
        K_t = P_pred / F_t

        h_filt[t] = h_pred + K_t * innov
        P_filt[t] = P_pred * v_st / F_t

        if t < n
            d_t = y[t] >= zero(T) ? one(T) : -one(T)
            scale_t = d_t * rho_se * T(_OMORI_EXP_HALF_M[st])
            alpha_t = scale_t * T(_OMORI_A[st])
            beta_t = scale_t * T(_OMORI_B[st])
            phi_eff = phi - beta_t
            phi_eff_buf[t] = phi_eff

            h_pred = mu_one_minus_phi + alpha_t + beta_t * (y_star[t] - m_st) + phi_eff * h_filt[t]
            P_pred = phi_eff^2 * P_filt[t] + sigma2_cond
        end
    end

    # Backward sampling using exact correlated smoother gain J_t = (φ - β_t) P_filt[t] / P_pred[t+1]
    # and manifestly positive conditional variance P_filt[t] * σ²_cond / P_pred[t+1].
    @inbounds h_out[n] = h_filt[n] + sqrt(max(P_filt[n], T(1e-12))) * randn(rng, T)

    @inbounds for t in (n - 1):-1:1
        P_pred_tp1 = P_pred_buf[t + 1]
        J_t = phi_eff_buf[t] * P_filt[t] / P_pred_tp1

        h_smooth = h_filt[t] + J_t * (h_out[t + 1] - h_pred_buf[t + 1])
        P_smooth = max(P_filt[t] * sigma2_cond / P_pred_tp1, T(1e-12))

        h_out[t] = h_smooth + sqrt(P_smooth) * randn(rng, T)
    end

    return h_out
end

"""Allocating wrapper for exact Omori et al. (2007) leverage SV FFBS."""
function _ksc_ffbs_leverage(y_star::Vector{T}, y::Vector{T}, s::Vector{Int},
                            mu::T, phi::T, sigma_eta::T, rho::T,
                            rng::AbstractRNG=Random.default_rng()) where {T}
    n = length(y_star)
    h_out = Vector{T}(undef, n)
    h_filt = Vector{T}(undef, n)
    P_filt = Vector{T}(undef, n)
    h_pred_buf = Vector{T}(undef, n)
    P_pred_buf = Vector{T}(undef, n)
    phi_eff_buf = Vector{T}(undef, n)
    return _ksc_ffbs_leverage!(h_out, h_filt, P_filt, h_pred_buf, P_pred_buf, phi_eff_buf,
                               y_star, y, s, mu, phi, sigma_eta, rho, rng)
end

"""Draw ρ | h, y, μ, φ, σ_η via MH on ψ = atanh(ρ)."""
function _ksc_draw_rho(h::Vector{T}, y::Vector{T},
                       mu::T, phi::T, sigma_eta::T, rho_curr::T,
                       rng::AbstractRNG=Random.default_rng();
                       lambda::Union{Nothing,Vector{T}}=nothing) where {T}
    n = length(h)

    # Proposal: symmetric random walk on ψ = atanh(ρ)
    atanh_curr = atanh(clamp(rho_curr, T(-0.999), T(0.999)))
    atanh_prop = atanh_curr + T(0.1) * randn(rng, T)
    rho_prop = tanh(atanh_prop)
    abs(rho_prop) >= T(0.9999) && return rho_curr

    function _loglik_rho(rho_val::T)
        sigma2_cond = sigma_eta^2 * max(one(T) - rho_val^2, T(1e-8))
        log_s2 = log(sigma2_cond)
        inv_s2 = one(T) / sigma2_cond
        rho_se = rho_val * sigma_eta
        ll = zero(T)
        @inbounds for t in 2:n
            scale_t = lambda === nothing ? one(T) : sqrt(lambda[t-1])
            z_prev = scale_t * y[t-1] * exp(-h[t-1] / T(2))
            h_mean = mu + phi * (h[t-1] - mu) + rho_se * z_prev
            resid_t = h[t] - h_mean
            ll += -T(0.5) * log_s2 - T(0.5) * resid_t^2 * inv_s2
        end
        ll
    end

    ll_curr = _loglik_rho(rho_curr)
    ll_prop = _loglik_rho(rho_prop)

    # Prior: Uniform(-1, 1) — flat on ρ.
    # For symmetric proposal on ψ = atanh(ρ), |dρ/dψ| = 1 - ρ², so the target density
    # on ψ carries factor (1 - ρ²) → +log(1 - ρ²) in log acceptance ratio.
    log_jac_curr = log(max(one(T) - rho_curr^2, T(1e-10)))
    log_jac_prop = log(max(one(T) - rho_prop^2, T(1e-10)))

    log_alpha = (ll_prop + log_jac_prop) - (ll_curr + log_jac_curr)
    if log(rand(rng, T)) < log_alpha
        return rho_prop
    end
    rho_curr
end

# =============================================================================
# Main Estimation Function
# =============================================================================

"""
    estimate_sv(y; n_draws=2000, burnin=1000,
                dist=:normal, leverage=false,
                quantiles=DEFAULT_QUANTILES_MACRO,
                seed=nothing, rng=Random.default_rng()) -> SVModel

Estimate a Stochastic Volatility model via Kim-Shephard-Chib (1998) Gibbs sampler
with Omori et al. (2007) 10-component mixture approximation.

# Model
    yₜ = exp(hₜ/2) εₜ,       εₜ ~ N(0,1)
    hₜ = μ + φ(hₜ₋₁ - μ) + σ_η ηₜ,  ηₜ ~ N(0,1)

# Arguments
- `y::AbstractVector`: Time series vector (length ≥ 20)

# Keyword Arguments
- `n_draws::Int=2000`: Number of posterior draws to retain after burn-in
- `burnin::Int=1000`: Number of burn-in iterations to discard
- `dist::Symbol=:normal`: Error distribution (`:normal` or `:student_t`)
- `leverage::Bool=false`: Whether to include leverage effect (correlated return and volatility innovations)
- `quantiles::Vector{<:Real}=DEFAULT_QUANTILES_MACRO`: Quantile levels for the volatility posterior (default `[0.16, 0.5, 0.84]`)
- `seed::Union{Integer,Nothing}=nothing`: Optional integer seed for reproducible MCMC sampling
- `rng::AbstractRNG=Random.default_rng()`: Random number generator for the Gibbs sampler
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Examples
```julia
y = randn(200) .* exp.(cumsum(0.1 .* randn(200)) ./ 2)
model = estimate_sv(y; n_draws=1000)
println("φ = ", mean(model.phi_post))
```
"""
function estimate_sv(y::AbstractVector{T};
                     n_draws::Int=2000, burnin::Int=1000,
                     dist::Symbol=:normal, leverage::Bool=false,
                     quantiles::Vector{<:Real}=DEFAULT_QUANTILES_MACRO,
                     dates::Union{Nothing,AbstractVector}=nothing,
                     seed::Union{Integer,Nothing}=nothing,
                     rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    _validate_data(y, "y")
    n_draws >= 1 || throw(ArgumentError("estimate_sv: n_draws must be >= 1, got $n_draws"))
    burnin >= 0 || throw(ArgumentError("estimate_sv: burnin must be >= 0, got $burnin"))
    dist ∈ (:normal, :student_t) || throw(ArgumentError(
        "estimate_sv: dist must be :normal or :student_t; got :$dist"))
    n = length(y)
    n < 20 && throw(ArgumentError("Need at least 20 observations for SV model, got $n"))
    _validate_nonconstant_volatility_series(y, "y")
    dts = _coerce_model_dates(dates; len=n)
    y_vec = Vector{T}(y)
    ql = T.(_validate_quantiles(quantiles))

    # Scale internally to unit std so log-offset c operates identically across return units
    s_scale = std(y_vec)
    y_work = y_vec ./ s_scale
    log_shift = T(2) * log(s_scale)

    # Offset constant for log transformation (avoid log(0)) at unit variance scale
    c = T(1e-5)

    # Transform: y* = log(y_scaled² + c)
    y_star = log.(y_work .^ 2 .+ c)

    # Initialize parameters
    mu = T(mean(y_star))
    phi = T(0.95)
    sigma_eta = T(0.2)
    h = copy(y_star)  # Initialize h at y*
    rho = zero(T)     # leverage parameter
    nu = T(10.0)      # degrees of freedom for Student-t
    lambda = dist === :student_t ? fill(nu / (nu - T(2)), n) : ones(T, n)  # unit-variance Student-t κ_t

    # Storage
    total_iters = burnin + n_draws
    mu_draws = Vector{T}(undef, n_draws)
    phi_draws = Vector{T}(undef, n_draws)
    sigma_eta_draws = Vector{T}(undef, n_draws)
    rho_draws = leverage ? Vector{T}(undef, n_draws) : T[]
    nu_draws = dist === :student_t ? Vector{T}(undef, n_draws) : T[]
    # Internal transposed buffer: column writes are contiguous (Julia is
    # column-major); transposed to the public (n_draws x n) shape after the loop
    h_buf = Matrix{T}(undef, n, n_draws)

    # Pre-allocate MCMC workspace buffers
    s_buf = Vector{Int}(undef, n)
    log_probs_buf = Vector{T}(undef, 10)
    h_filt_buf = Vector{T}(undef, n)
    P_filt_buf = Vector{T}(undef, n)
    h_pred_buf = Vector{T}(undef, n)
    P_pred_buf = Vector{T}(undef, n)
    phi_eff_buf = Vector{T}(undef, n)
    y_star_eff = Vector{T}(undef, n)

    draw_idx = 0
    lam_opt = dist === :student_t ? lambda : nothing

    for iter in 1:total_iters
        # For unit-variance Student-t: κ_t ~ Gamma(ν/2, (ν-2)/2), y_t = exp(h_t/2) ε̃_t / √κ_t ⇒ log(κ_t y_t²) = h_t + log(ε̃_t²)
        if dist === :student_t
            @inbounds for t in 1:n
                y_star_eff[t] = log(y_work[t]^2 * lambda[t] + c)
            end
        else
            copyto!(y_star_eff, y_star)
        end

        # Step 1 & Step 2: Draw mixture indicators s_t and latent log-volatilities h_{1:T}
        if leverage
            _ksc_draw_indicators_leverage!(s_buf, log_probs_buf, y_star_eff, y_work, h,
                                           mu, phi, sigma_eta, rho, rng)
            _ksc_ffbs_leverage!(h, h_filt_buf, P_filt_buf, h_pred_buf, P_pred_buf, phi_eff_buf,
                                y_star_eff, y_work, s_buf, mu, phi, sigma_eta, rho, rng)
        else
            _ksc_draw_indicators!(s_buf, log_probs_buf, y_star_eff, h, rng)
            _ksc_ffbs!(h, h_filt_buf, P_filt_buf, y_star_eff, s_buf, mu, phi, sigma_eta, rng)
        end

        # Step 3 & Step 4: Draw (μ, φ, σ_η) [and ρ when leverage=true]
        if leverage
            mu, phi, sigma_eta = _ksc_draw_params_leverage(h, y_work, mu, phi, sigma_eta, rho, rng;
                                                           lambda=lam_opt)
            rho = _ksc_draw_rho(h, y_work, mu, phi, sigma_eta, rho, rng; lambda=lam_opt)
        else
            mu, phi, sigma_eta = _ksc_draw_params(h, mu, phi, sigma_eta, rng)
        end

        # Step 5 (Student-t): Draw κ_t and ν
        if dist === :student_t
            _ksc_draw_lambda!(lambda, y_work, h, nu, rng;
                              leverage=leverage, mu=mu, phi=phi, sigma_eta=sigma_eta, rho=rho)
            nu = _ksc_draw_nu(lambda, nu, rng)
        end

        # Store post-burnin shifted back to original data scale
        if iter > burnin
            draw_idx += 1
            mu_draws[draw_idx] = mu + log_shift
            phi_draws[draw_idx] = phi
            sigma_eta_draws[draw_idx] = sigma_eta
            leverage && (rho_draws[draw_idx] = rho)
            dist === :student_t && (nu_draws[draw_idx] = nu)
            @inbounds for t in 1:n
                h_buf[t, draw_idx] = h[t] + log_shift
            end
        end
    end

    # Materialize the public (n_samples x n) layout once — pure data movement,
    # draws bit-identical to the previous strided row writes
    h_draws = permutedims(h_buf)

    # Compute volatility posterior summaries
    vol_mean = Vector{T}(undef, n)
    vol_quantiles = Matrix{T}(undef, n, length(ql))

    for t in 1:n
        vol_draws_t = exp.(@view h_draws[:, t])
        vol_mean[t] = mean(vol_draws_t)
        @inbounds for (j, q) in enumerate(ql)
            vol_quantiles[t, j] = quantile(vol_draws_t, q)
        end
    end

    _check_mcmc_health(hcat(mu_draws, phi_draws, sigma_eta_draws), "estimate_sv")

    result = SVModel(y_vec, h_draws, mu_draws, phi_draws, sigma_eta_draws,
                     vol_mean, vol_quantiles, ql, dist, leverage, n_draws;
                     rho_post=rho_draws, nu_post=nu_draws, dates=dts)
    return _with_manifest(result, capture_manifest(; seed=seed,
        settings=Dict{String,Any}("n_draws" => n_draws, "burnin" => burnin,
                                  "dist" => String(dist), "leverage" => leverage,
                                  "quantiles" => Vector{Float64}(ql))))
end

estimate_sv(y::AbstractVector; kwargs...) = estimate_sv(Float64.(y); kwargs...)
