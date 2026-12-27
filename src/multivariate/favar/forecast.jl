# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Forecasting for FAVAR models via VAR conversion.
"""

# =============================================================================
# FAVAR Forecast (delegates to VARModel)
# =============================================================================

"""
    forecast(favar::FAVARModel, h; space=:factor, kwargs...) -> VARForecast
    forecast(favar::FAVARModel, fc::VARForecast) -> VARForecast

Forecast the augmented FAVAR system `[F, Y_key]` (`space=:factor`, default) or all `N`
panel variables (`space=:panel`) `h` steps ahead.

# Arguments
- `favar`: Estimated FAVAR model
- `h`: Forecast horizon

# Keyword Arguments
- `space::Symbol=:factor`: Forecast space (`:factor` or `:panel`)
- Remaining keyword arguments are passed through to `forecast(::VARModel, h; ...)`:
  - `ci_method::Symbol=:bootstrap`: CI method (`:none` or `:bootstrap`)
  - `n_boot::Int=500`: Number of bootstrap replications
  - `conf_level::Real=0.68`: Confidence level (`DEFAULT_CI_MACRO`)

# Examples
```julia
favar = estimate_favar(X, [1, 5], 3, 2)
fc = forecast(favar, 12)                     # forecasts for [F1,F2,F3,Y1,Y5]
panel_fc = forecast(favar, 12; space=:panel) # forecasts for all N panel vars
```
"""
function forecast(favar::FAVARModel{T}, h::Int; space::Symbol=:factor, kwargs...) where {T}
    validate_option(space, "space", (:factor, :panel))
    fc = forecast(to_var(favar), h; kwargs...)
    space === :panel ? _favar_panel_forecast(favar, fc) : fc
end

forecast(favar::FAVARModel{T}, fc::VARForecast{T}) where {T} =
    _favar_panel_forecast(favar, fc)

# =============================================================================
# Bayesian FAVAR Posterior Predictive Forecast
# =============================================================================

"""
    forecast(post::BayesianFAVARPosterior{T}, h::Int;
             space::Symbol=:factor, n_draws::Union{Nothing,Int}=nothing,
             conf_level::Real=DEFAULT_CI_MACRO, point_estimate::Symbol=:mean,
             central::Union{Nothing,Symbol}=nothing, store_draws::Bool=false,
             rng::AbstractRNG=Random.default_rng(),
             seed::Union{Integer,Nothing}=nothing) -> BVARForecast{T}

Compute Bayesian posterior predictive forecasts `h` steps ahead from a
[`BayesianFAVARPosterior`](@ref), propagating joint posterior uncertainty over
`(B_draws, Sigma_draws, factor_draws)` (and `(loadings_draws, lambda_y_draws)` when
`space=:panel`).

# Arguments
- `post::BayesianFAVARPosterior{T}`: Estimated Bayesian FAVAR posterior.
- `h::Int`: Forecast horizon (`>= 1`).

# Keyword Arguments
- `space::Symbol=:factor`: Forecast space (`:factor` for `[F, Y_key]`, or `:panel` for all `N` panel series).
- `n_draws::Union{Nothing,Int}=nothing`: Number of posterior draws to simulate (`nothing` uses all stored draws).
- `conf_level::Real=DEFAULT_CI_MACRO`: Nominal credible interval level (default `0.68`).
- `point_estimate::Symbol=:mean`: Central tendency summary (`:mean` or `:median`).
- `central::Union{Nothing,Symbol}=nothing`: Optional alias for `point_estimate`.
- `store_draws::Bool=false`: Store valid posterior forecast draws in `BVARForecast._draws`.
- `rng::AbstractRNG=Random.default_rng()`: Random number generator for predictive shocks.
- `seed::Union{Integer,Nothing}=nothing`: Optional integer seed overriding `rng`.

# Returns
`BVARForecast{T}` with posterior central forecasts and credible intervals.
"""
function forecast(post::BayesianFAVARPosterior{T}, h::Int;
                  space::Symbol=:factor,
                  n_draws::Union{Nothing,Int}=nothing,
                  conf_level::Real=DEFAULT_CI_MACRO,
                  point_estimate::Symbol=:mean,
                  central::Union{Nothing,Symbol}=nothing,
                  store_draws::Bool=false,
                  rng::AbstractRNG=Random.default_rng(),
                  seed::Union{Integer,Nothing}=nothing) where {T}
    validate_option(space, "space", (:factor, :panel))
    est_central = _resolve_bvar_central(point_estimate, central)
    rng = _resolve_repro_rng(rng, seed)
    h < 1 && throw(ArgumentError("Forecast horizon must be positive"))
    _validate_conf_level(conf_level)

    r, n_key, n, p = post.n_factors, post.n_key, post.n, post.p
    n_avail = size(post.B_draws, 1)
    size(post.Sigma_draws, 1) == n_avail || throw(DimensionMismatch(
        "forecast(::BayesianFAVARPosterior): Sigma_draws count ($(size(post.Sigma_draws, 1))) must match B_draws count ($n_avail)"))
    size(post.factor_draws, 1) == n_avail || throw(DimensionMismatch(
        "forecast(::BayesianFAVARPosterior): factor_draws count ($(size(post.factor_draws, 1))) must match B_draws count ($n_avail)"))
    T_obs = size(post.factor_draws, 2)
    T_obs >= p || throw(ArgumentError(
        "forecast(::BayesianFAVARPosterior): factor_draws has $T_obs rows, need at least p=$p observations"))
    size(post.data, 1) >= p || throw(ArgumentError(
        "forecast(::BayesianFAVARPosterior): post.data has $(size(post.data, 1)) rows, need at least p=$p observations"))
    n_draws !== nothing && n_draws < 1 && throw(ArgumentError(
        "forecast(::BayesianFAVARPosterior): n_draws must be >= 1, got $n_draws"))
    n_use = n_draws === nothing ? n_avail : min(n_draws, n_avail)

    is_panel = space === :panel
    N = size(post.X_panel, 2)
    if is_panel
        size(post.loadings_draws, 1) == n_avail || throw(DimensionMismatch(
            "forecast(::BayesianFAVARPosterior): loadings_draws count ($(size(post.loadings_draws, 1))) must match B_draws count ($n_avail)"))
        size(post.lambda_y_draws, 1) == n_avail || throw(DimensionMismatch(
            "forecast(::BayesianFAVARPosterior): lambda_y_draws count ($(size(post.lambda_y_draws, 1))) must match B_draws count ($n_avail)"))
    end

    mu_X = is_panel ? vec(mean(post.X_panel; dims=1)) : T[]
    sigma_X = is_panel ? max.(vec(std(post.X_panel; dims=1)), T(1e-10)) : T[]
    Y_mean = is_panel ? vec(mean(@view(post.data[:, (r + 1):n]); dims=1)) : T[]
    Y_tail = Matrix{T}(@view post.data[(end - p + 1):end, (r + 1):n])

    sim = Array{T,3}(undef, n_use, h, n)
    panel_sim = is_panel ? Array{T,3}(undef, n_use, h, N) : Array{T,3}(undef, 0, 0, 0)
    valid_flags = fill(false, n_use)
    seeds = rand(rng, UInt64, n_use)

    nw = _should_thread() ? max(1, min(n_use, Threads.nthreads())) : 1
    companion_pool = [let c = zeros(T, n * p, n * p)
                          if p > 1
                              c[(n + 1):end, 1:(n * (p - 1))] = Matrix{T}(I, n * (p - 1), n * (p - 1))
                          end
                          c
                      end for _ in 1:nw]
    history_pool = [Matrix{T}(undef, p, n) for _ in 1:nw]
    key_indices = post.Y_key_indices

    _parallel_for_worksteal(n_use) do s, w
        companion = companion_pool[w]
        history = history_pool[w]
        B_s = @view post.B_draws[s, :, :]
        Sigma_s = @view post.Sigma_draws[s, :, :]

        A_list = extract_ar_coefficients(B_s, n, p)
        for lag in 1:p
            companion[1:n, ((lag - 1) * n + 1):(lag * n)] = A_list[lag]
        end
        max_eig = maximum(abs.(eigvals(companion)))
        (!isfinite(max_eig) || max_eig >= one(T)) && return nothing

        local_rng = Random.Xoshiro(seeds[s])
        intercept = @view B_s[1, :]
        @views history[:, 1:r] .= post.factor_draws[s, (T_obs - p + 1):T_obs, :]
        @views history[:, (r + 1):n] .= Y_tail

        L = safe_cholesky(Matrix{T}(Sigma_s); silent=true)
        @inbounds for step in 1:h
            y_hat = copy(intercept)
            for lag in 1:p
                y_hat .+= A_list[lag] * @view(history[end - lag + 1, :])
            end
            y_hat .+= L * randn(local_rng, T, n)
            sim[s, step, :] = y_hat
            for row in 1:(p - 1)
                @views history[row, :] .= history[row + 1, :]
            end
            @views history[p, :] .= y_hat
        end

        if is_panel
            F_mean_s = vec(mean(@view(post.factor_draws[s, :, :]); dims=1))
            L_raw_s = @view(post.loadings_draws[s, :, :]) .* sigma_X
            Ly_raw_s = @view(post.lambda_y_draws[s, :, :]) .* sigma_X
            @inbounds for step in 1:h
                f_c = @view(sim[s, step, 1:r]) .- F_mean_s
                y_c = @view(sim[s, step, (r + 1):n]) .- Y_mean
                panel_sim[s, step, :] = mu_X .+ L_raw_s * f_c .+ Ly_raw_s * y_c
            end
            for (k_idx, panel_idx) in enumerate(key_indices)
                (1 <= panel_idx <= N) || continue
                var_idx = r + k_idx
                @inbounds for step in 1:h
                    panel_sim[s, step, panel_idx] = sim[s, step, var_idx]
                end
            end
        end
        valid_flags[s] = true
    end

    valid_idx = findall(valid_flags)
    valid = length(valid_idx)
    valid == 0 && throw(ConvergenceError(
        "forecast(::BayesianFAVARPosterior): all $n_use posterior draws were non-stationary (companion max |λ| ≥ 1) — inspect FAVAR stability or draw count.";
        iters=n_use))
    valid < n_use ÷ 2 && @warn "$(n_use - valid)/$n_use posterior draws non-stationary, skipped"

    out_sim = is_panel ? panel_sim : sim
    out_n = is_panel ? N : n
    out_names = is_panel ? copy(post.panel_varnames) : copy(post.varnames)
    sim_valid = @view out_sim[valid_idx, :, :]
    alpha_half = (one(T) - T(conf_level)) / 2
    _central = est_central === :median ? median : mean

    point = Matrix{T}(undef, h, out_n)
    ci_lower = Matrix{T}(undef, h, out_n)
    ci_upper = Matrix{T}(undef, h, out_n)
    @inbounds for hi in 1:h, j in 1:out_n
        d = @view sim_valid[:, hi, j]
        point[hi, j] = _central(d)
        ci_lower[hi, j] = quantile(d, alpha_half)
        ci_upper[hi, j] = quantile(d, one(T) - alpha_half)
    end

    BVARForecast{T}(point, ci_lower, ci_upper, h, T(conf_level), est_central, out_names,
                    store_draws ? copy(sim_valid) : nothing,
                    post.dates === nothing ? nothing : copy(post.dates))
end
