# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Stochastic Volatility posterior predictive forecasting.
"""

"""
    forecast(m::SVModel, h; conf_level=DEFAULT_CI_MACRO) -> VolatilityForecast

Posterior predictive forecast of volatility from an SV model.

For each posterior draw (μ, φ, σ_η), simulates the log-volatility path forward
h_{T+1}, ..., h_{T+h} and returns quantiles of exp(hₜ).

# Arguments
- `m`: Fitted SVModel
- `h`: Forecast horizon
- `conf_level`: Confidence level for intervals (default `0.68`, `DEFAULT_CI_MACRO`)
"""
function forecast(m::SVModel{T}, h::Int; conf_level::Real=DEFAULT_CI_MACRO,
                  rng::AbstractRNG=Random.default_rng(),
                  seed::Union{Integer,Nothing}=nothing) where {T}
    rng = _resolve_repro_rng(rng, seed)
    conf_level = T(_validate_conf_level(conf_level))
    h < 1 && throw(ArgumentError("Forecast horizon must be ≥ 1"))

    n_draws = m.n_samples
    n_obs = length(m.y)
    paths = Matrix{T}(undef, n_draws, h)
    has_lev = m.leverage && length(m.rho_post) == n_draws
    has_nu = m.dist === :student_t && length(m.nu_post) == n_draws
    y_last = m.y[n_obs]

    for s in 1:n_draws
        mu = m.mu_post[s]
        phi = m.phi_post[s]
        sigma_eta = m.sigma_eta_post[s]

        # Get last latent state from stored draws
        h_prev = m.h_draws[s, n_obs]

        for t in 1:h
            if t == 1 && has_lev
                rho = m.rho_post[s]
                scale_T = if has_nu
                    nu_s = m.nu_post[s]
                    a_lam = (nu_s + one(T)) / T(2)
                    b_lam = (max(nu_s - T(2), T(1e-4)) + y_last^2 * exp(-h_prev)) / T(2)
                    sqrt(rand(rng, Gamma(a_lam)) / b_lam)
                else
                    one(T)
                end
                z_last = scale_T * y_last * exp(-h_prev / T(2))
                sigma_cond = sigma_eta * sqrt(max(one(T) - rho^2, T(1e-8)))
                h_t = mu + phi * (h_prev - mu) + rho * sigma_eta * z_last +
                      sigma_cond * randn(rng, T)
            else
                h_t = mu + phi * (h_prev - mu) + sigma_eta * randn(rng, T)
            end
            paths[s, t] = exp(h_t)
            h_prev = h_t
        end
    end

    _build_volatility_forecast(paths, h, conf_level, :sv, m.dates)
end

"""Forecast `h`-step-ahead conditional variances from a fitted [`SVModel`](@ref)."""
StatsAPI.predict(m::SVModel, h::Int; kwargs...) = forecast(m, h; kwargs...).forecast
