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

    for s in 1:n_draws
        mu = m.mu_post[s]
        phi = m.phi_post[s]
        sigma_eta = m.sigma_eta_post[s]

        # Get last latent state from stored draws
        h_last = m.h_draws[s, n_obs]

        h_prev = h_last
        for t in 1:h
            h_t = mu + phi * (h_prev - mu) + sigma_eta * randn(rng, T)
            paths[s, t] = exp(h_t)
            h_prev = h_t
        end
    end

    _build_volatility_forecast(paths, h, conf_level, :sv)
end
