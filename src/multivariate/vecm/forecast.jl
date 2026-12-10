# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
VECM-specific forecasting that iterates directly in levels to preserve cointegrating relationships.
"""


"""
    forecast(vecm::VECMModel, h; ci_method=:none, reps=500, conf_level=DEFAULT_CI_MACRO) -> VECMForecast

Forecast from a VECM by iterating the VECM equations in levels.

Unlike VAR forecasting, this preserves the cointegrating relationships in the
forecast path.

# Arguments
- `vecm`: Estimated VECM
- `h`: Forecast horizon
- `ci_method`: `:none` (default), `:bootstrap`, or `:simulation`
- `reps`: Number of bootstrap/simulation replications (default 500)
- `conf_level`: Confidence level (default `0.68`, `DEFAULT_CI_MACRO`)

# Returns
`VECMForecast` with level and difference forecasts, plus CIs if requested.
"""
function forecast(vecm::VECMModel{T}, h::Int;
                  ci_method::Symbol=:none,
                  n_boot::Int=500,
                  conf_level::Real=DEFAULT_CI_MACRO,
                  rng::AbstractRNG=Random.default_rng(),
                  seed::Union{Integer,Nothing}=nothing) where {T}
    rng = _resolve_repro_rng(rng, seed)

    h < 1 && throw(ArgumentError("Forecast horizon must be positive"))
    _validate_conf_level(conf_level)
    ci_method ∈ (:none, :bootstrap, :simulation) ||
        throw(ArgumentError("ci_method must be :none, :bootstrap, or :simulation"))

    n = nvars(vecm)
    p = vecm.p

    # Point forecast
    levels = _vecm_point_forecast(vecm, h)
    differences = diff(vcat(vecm.Y[end:end, :], levels), dims=1)

    ci_lower = zeros(T, h, n)
    ci_upper = zeros(T, h, n)

    if ci_method != :none
        alpha_half = (1 - T(conf_level)) / 2
        sim_forecasts = Matrix{T}(undef, n_boot, h * n)

        if ci_method == :bootstrap
            _vecm_bootstrap_forecast!(sim_forecasts, vecm, h, n_boot, rng)
        else  # :simulation
            _vecm_simulation_forecast!(sim_forecasts, vecm, h, n_boot, rng)
        end

        for hi in 1:h, j in 1:n
            col = (hi - 1) * n + j
            d = @view sim_forecasts[:, col]
            ci_lower[hi, j] = quantile(d, alpha_half)
            ci_upper[hi, j] = quantile(d, 1 - alpha_half)
        end
    end

    fc_dates = vecm.dates === nothing ? nothing : copy(vecm.dates)
    VECMForecast{T}(levels, differences, ci_lower, ci_upper, h, ci_method, T(conf_level), vecm.varnames, fc_dates)
end

# =============================================================================
# Internal Helpers
# =============================================================================

function _vecm_point_forecast(vecm::VECMModel{T}, h::Int) where {T}
    n = nvars(vecm)
    p = vecm.p

    # History: last p observations in levels
    history = copy(vecm.Y[max(1, end-p+1):end, :])

    levels = Matrix{T}(undef, h, n)

    for step in 1:h
        Y_prev = history[end, :]  # Y_{t-1}

        # Error correction term: β'Y_{t-1}
        if vecm.rank > 0
            ecm = vecm.beta' * Y_prev  # r × 1
            dY = vecm.alpha * ecm      # n × 1
        else
            dY = zeros(T, n)
        end

        # Short-run dynamics: Γᵢ ΔY_{t-i}
        for (i, Gi) in enumerate(vecm.Gamma)
            if size(history, 1) >= i + 1
                dY_lag = history[end-i+1, :] - history[end-i, :]
                dY .+= Gi * dY_lag
            end
        end

        # Intercept
        dY .+= vecm.mu

        Y_new = Y_prev + dY
        levels[step, :] = Y_new

        # Update history
        history = vcat(history, Y_new')
    end

    levels
end

function _vecm_bootstrap_forecast!(sim_forecasts::Matrix{T},
                                    vecm::VECMModel{T}, h::Int, reps::Int,
                                    rng::AbstractRNG=Random.default_rng()) where {T}
    n = nvars(vecm)
    T_eff = effective_nobs(vecm)
    seeds = rand(rng, UInt64, reps)

    _parallel_for(reps; threaded=(reps >= 32)) do rep
        local_rng = Random.Xoshiro(seeds[rep])
        # Resample residuals with replacement
        idx = rand(local_rng, 1:T_eff, h)
        shocks = vecm.U[idx, :]

        forecast_path = _vecm_simulate_path(vecm, h, shocks)
        @inbounds for hi in 1:h
            sim_forecasts[rep, ((hi-1)*n+1):(hi*n)] = forecast_path[hi, :]
        end
    end
end

function _vecm_simulation_forecast!(sim_forecasts::Matrix{T},
                                     vecm::VECMModel{T}, h::Int, reps::Int,
                                     rng::AbstractRNG=Random.default_rng()) where {T}
    n = nvars(vecm)
    L = safe_cholesky(vecm.Sigma)
    seeds = rand(rng, UInt64, reps)

    _parallel_for(reps; threaded=(reps >= 32)) do rep
        local_rng = Random.Xoshiro(seeds[rep])
        shocks = Matrix{T}(undef, h, n)
        for step in 1:h
            shocks[step, :] = L * randn(local_rng, T, n)
        end

        forecast_path = _vecm_simulate_path(vecm, h, shocks)
        @inbounds for hi in 1:h
            sim_forecasts[rep, ((hi-1)*n+1):(hi*n)] = forecast_path[hi, :]
        end
    end
end

function _vecm_simulate_path(vecm::VECMModel{T}, h::Int, shocks::Matrix{T}) where {T}
    n = nvars(vecm)
    p = vecm.p
    history = copy(vecm.Y[max(1, end-p+1):end, :])
    levels = Matrix{T}(undef, h, n)

    for step in 1:h
        Y_prev = history[end, :]

        if vecm.rank > 0
            ecm = vecm.beta' * Y_prev
            dY = vecm.alpha * ecm
        else
            dY = zeros(T, n)
        end

        for (i, Gi) in enumerate(vecm.Gamma)
            if size(history, 1) >= i + 1
                dY_lag = history[end-i+1, :] - history[end-i, :]
                dY .+= Gi * dY_lag
            end
        end

        dY .+= vecm.mu
        dY .+= shocks[step, :]

        Y_new = Y_prev + dY
        levels[step, :] = Y_new
        history = vcat(history, Y_new')
    end

    levels
end
