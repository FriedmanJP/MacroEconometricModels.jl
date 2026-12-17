# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
VECM-specific forecasting that iterates directly in levels to preserve cointegrating relationships.
"""


"""
    forecast(vecm::VECMModel, h; ci_method=:none, n_boot=500, conf_level=DEFAULT_CI_MACRO,
             rng=Random.default_rng(), seed=nothing) -> VECMForecast

Forecast from a VECM by iterating the VECM equations in levels.

Unlike VAR forecasting, this preserves the cointegrating relationships (and any Case 4/5
linear trends) in the forecast path.

# Arguments
- `vecm`: Estimated VECM
- `h`: Forecast horizon

# Keyword Arguments
- `ci_method`: `:none` (default), `:bootstrap` (parameter-re-estimating residual bootstrap), or `:simulation` (fixed-parameter Gaussian shock simulation)
- `n_boot`: Number of bootstrap/simulation replications (default 500)
- `conf_level`: Confidence level (default `0.68`, `DEFAULT_CI_MACRO`)
- `rng`: Random number generator
- `seed`: Optional integer seed overriding `rng`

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
    T_eff = effective_nobs(vecm)
    has_trend = any(!iszero, vecm.trend)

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

        # Intercept & Case 4/5 linear trend (t = T_eff + step)
        dY .+= vecm.mu
        if has_trend
            dY .+= vecm.trend .* T(T_eff + step)
        end

        Y_new = Y_prev + dY
        levels[step, :] = Y_new

        # Update history
        history = vcat(history, Y_new')
    end

    levels
end

"""Simulate a length-`T_obs` VECM sample from initial `p` rows and effective shocks."""
function _vecm_simulate_sample(vecm::VECMModel{T}, shocks::Matrix{T}) where {T}
    T_obs, n = size(vecm.Y)
    p = vecm.p
    T_eff = size(shocks, 1)
    has_trend = any(!iszero, vecm.trend)
    Y_sim = Matrix{T}(undef, T_obs, n)
    Y_sim[1:p, :] .= vecm.Y[1:p, :]

    for t in 1:T_eff
        row = p + t
        Y_prev = @view Y_sim[row - 1, :]
        dY = vecm.rank > 0 ? vecm.alpha * (vecm.beta' * Y_prev) : zeros(T, n)
        for (i, Gi) in enumerate(vecm.Gamma)
            dY_lag = @view(Y_sim[row - i, :]) .- @view(Y_sim[row - i - 1, :])
            dY .+= Gi * dY_lag
        end
        dY .+= vecm.mu
        if has_trend
            dY .+= vecm.trend .* T(t)
        end
        dY .+= @view shocks[t, :]
        Y_sim[row, :] .= Y_prev .+ dY
    end
    return Y_sim
end

"""Fast fixed-rank VECM re-estimation on a bootstrap pseudo-sample (skips Johansen rank test)."""
function _vecm_boot_refit(Y_boot::Matrix{T}, vecm::VECMModel{T}) where {T}
    n = nvars(vecm); p = vecm.p; r = vecm.rank
    case, det_sym = _parse_deterministic(vecm.deterministic)
    if vecm.method === :engle_granger
        return _estimate_vecm_engle_granger(Y_boot, p, det_sym, r, vecm.varnames, nothing)
    end
    if r == 0
        return _vecm_rank_zero(Y_boot, p, n, det_sym, vecm.johansen_result, vecm.varnames, nothing)
    end
    mom = _johansen_moments(Y_boot, p, det_sym)
    S00_inv = robust_inv(mom.S00; silent=true)
    A = robust_inv(mom.S11; silent=true) * (mom.S01' * S00_inv * mom.S01)
    eig = eigen(A)
    idx = sortperm(real.(eig.values), rev=true)
    eigvecs = real.(eig.vectors[:, idx])
    beta_star = _phillips_normalize(eigvecs[:, 1:r], r; n_endog=n)
    beta = Matrix{T}(beta_star[1:n, :])
    alpha = Matrix{T}(mom.S01 * beta_star * robust_inv(Matrix{T}(beta_star' * mom.S11 * beta_star); silent=true))
    ecm = mom.Y_lag_aug * beta_star
    target = mom.dY_eff - ecm * alpha'
    T_eff = mom.T_eff
    dY_lags = mom.dY_lags

    local Gamma::Vector{Matrix{T}}
    local mu::Vector{T}
    local trend_vec::Vector{T}
    local U::Matrix{T}
    if case == 1
        mu = zeros(T, n); trend_vec = zeros(T, n)
        if size(dY_lags, 2) > 0
            B_sr = robust_inv(dY_lags' * dY_lags; silent=true) * (dY_lags' * target)
            U = target - dY_lags * B_sr
            Gamma = [Matrix{T}(B_sr[(1 + (i - 1) * n):(i * n), :]') for i in 1:(p - 1)]
        else
            U = target; Gamma = Matrix{T}[]
        end
    elseif case == 2
        mu = vec(alpha * vec(beta_star[n + 1, :])); trend_vec = zeros(T, n)
        if size(dY_lags, 2) > 0
            B_sr = robust_inv(dY_lags' * dY_lags; silent=true) * (dY_lags' * target)
            U = target - dY_lags * B_sr
            Gamma = [Matrix{T}(B_sr[(1 + (i - 1) * n):(i * n), :]') for i in 1:(p - 1)]
        else
            U = target; Gamma = Matrix{T}[]
        end
    elseif case == 3 || case == 4
        const_col = ones(T, T_eff)
        X_reg = isempty(dY_lags) ? reshape(const_col, :, 1) : hcat(const_col, dY_lags)
        B_sr = robust_inv(X_reg' * X_reg; silent=true) * (X_reg' * target)
        U = target - X_reg * B_sr
        mu = vec(B_sr[1, :])
        trend_vec = case == 4 ? vec(alpha * vec(beta_star[n + 1, :])) : zeros(T, n)
        Gamma = [Matrix{T}(B_sr[(2 + (i - 1) * n):(1 + i * n), :]') for i in 1:(p - 1)]
    else  # case == 5
        const_col = ones(T, T_eff)
        trend_col = T.(1:T_eff)
        X_reg = isempty(dY_lags) ? hcat(const_col, trend_col) : hcat(const_col, trend_col, dY_lags)
        B_sr = robust_inv(X_reg' * X_reg; silent=true) * (X_reg' * target)
        U = target - X_reg * B_sr
        mu = vec(B_sr[1, :])
        trend_vec = vec(B_sr[2, :])
        Gamma = [Matrix{T}(B_sr[(3 + (i - 1) * n):(2 + i * n), :]') for i in 1:(p - 1)]
    end
    Pi = alpha * beta'
    Sigma = (U' * U) / T_eff
    return VECMModel{T}(Y_boot, p, r, alpha, beta, Pi, Gamma, mu, U, Sigma,
                        zero(T), zero(T), zero(T), zero(T),
                        det_sym, vecm.method, nothing, vecm.varnames, nothing, trend_vec)
end

function _vecm_bootstrap_forecast!(sim_forecasts::Matrix{T},
                                    vecm::VECMModel{T}, h::Int, reps::Int,
                                    rng::AbstractRNG=Random.default_rng()) where {T}
    n = nvars(vecm)
    T_eff = effective_nobs(vecm)
    k_eq = ncoefs(vecm)
    scale = T_eff > k_eq ? sqrt(T(T_eff) / T(T_eff - k_eq)) : one(T)
    U_c = (vecm.U .- mean(vecm.U; dims=1)) .* scale
    history0 = copy(vecm.Y[max(1, end - vecm.p + 1):end, :])
    seeds = rand(rng, UInt64, reps)

    _parallel_for(reps; threaded=(reps >= 32)) do rep
        local_rng = Random.Xoshiro(seeds[rep])
        # Parameter-re-estimating residual bootstrap (Kilian bootstrap-B analogue for VECM)
        U_boot = U_c[rand(local_rng, 1:T_eff, T_eff), :]
        Y_boot = _vecm_simulate_sample(vecm, U_boot)
        m_star = try
            _suppress_warnings(() -> _vecm_boot_refit(Y_boot, vecm))
        catch _err
            (_is_recoverable_draw_error(_err) || _err isa ArgumentError || _err isa DataValidationError) || rethrow(_err)
            vecm
        end
        future = U_c[rand(local_rng, 1:T_eff, h), :]
        forecast_path = _vecm_simulate_path(m_star, h, future; history_init=history0, t_start=T_eff)
        if !all(isfinite, forecast_path)
            forecast_path = _vecm_simulate_path(vecm, h, future; history_init=history0, t_start=T_eff)
        end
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

function _vecm_simulate_path(vecm::VECMModel{T}, h::Int, shocks::Matrix{T};
                             history_init::Union{Nothing,Matrix{T}}=nothing,
                             t_start::Int=effective_nobs(vecm)) where {T}
    n = nvars(vecm)
    p = vecm.p
    has_trend = any(!iszero, vecm.trend)
    history = history_init === nothing ? copy(vecm.Y[max(1, end-p+1):end, :]) : copy(history_init)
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
        if has_trend
            dY .+= vecm.trend .* T(t_start + step)
        end
        dY .+= shocks[step, :]

        Y_new = Y_prev + dY
        levels[step, :] = Y_new
        history = vcat(history, Y_new')
    end

    levels
end
