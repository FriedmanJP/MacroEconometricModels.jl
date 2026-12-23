# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
ARCH(q) variance forecasting.
"""

"""
    forecast(m::ARCHModel, h; conf_level=DEFAULT_CI_MACRO, n_sim=10000) -> VolatilityForecast

Forecast conditional variance from an ARCH(q) model.

For h > q, the forecast converges to the unconditional variance.
Confidence intervals are computed via simulation.

# Arguments
- `m`: Fitted ARCHModel
- `h`: Forecast horizon
- `conf_level`: Confidence level for intervals (default `0.68`, `DEFAULT_CI_MACRO`)
- `n_sim`: Number of simulation paths for CIs (default 10000)
"""
function forecast(m::ARCHModel{T}, h::Int; conf_level::Real=DEFAULT_CI_MACRO, n_sim::Int=10000,
                  rng::AbstractRNG=Random.default_rng(),
                  seed::Union{Integer,Nothing}=nothing) where {T}
    rng = _resolve_repro_rng(rng, seed)
    conf_level = T(_validate_conf_level(conf_level))
    h < 1 && throw(ArgumentError("Forecast horizon must be ≥ 1"))

    q = m.q
    n = length(m.y)
    alpha = m.alpha
    omega = m.omega

    # Last q squared residuals for initialization (guarded against short residual vectors)
    n_res = length(m.residuals)
    n_res >= 1 || throw(ArgumentError("ARCHModel has empty residuals"))
    start_idx = max(1, n_res - q + 1)
    last_eps_sq = m.residuals[start_idx:end] .^ 2

    # Simulation-based forecasting
    z_alpha = quantile(Normal{T}(zero(T), one(T)), one(T) - (one(T) - conf_level) / 2)
    paths = Matrix{T}(undef, n_sim, h)

    for s in 1:n_sim
        eps_sq_buf = copy(last_eps_sq)
        for t in 1:h
            ht = omega
            for i in 1:q
                idx = length(eps_sq_buf) - i + 1
                ht += alpha[i] * (idx >= 1 ? eps_sq_buf[idx] : mean(last_eps_sq))
            end
            ht = max(ht, eps(T))
            z = randn(rng, T)
            new_eps_sq = ht * z^2
            push!(eps_sq_buf, new_eps_sq)
            paths[s, t] = ht
        end
    end

    fc = vec(mean(paths, dims=1))
    ci_lo = vec(mapslices(x -> quantile(x, (one(T) - conf_level) / 2), paths, dims=1))
    ci_hi = vec(mapslices(x -> quantile(x, one(T) - (one(T) - conf_level) / 2), paths, dims=1))
    se = vec(std(paths, dims=1))

    VolatilityForecast(fc, ci_lo, ci_hi, se, h, conf_level, :arch, m.dates)
end

StatsAPI.predict(m::ARCHModel, h::Int; kwargs...) = forecast(m, h; kwargs...).forecast
