# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Nowcast and forecast dispatch for nowcasting models.
"""

# =============================================================================
# nowcast() — Extract current-quarter nowcast
# =============================================================================

"""
    nowcast(model::AbstractNowcastModel; target_var=nothing) -> NowcastResult{T}

Generate nowcast result from an estimated nowcasting model.

Returns the current-quarter nowcast and next-quarter forecast for the
target variable (default: last quarterly variable).

# Arguments
- `model::AbstractNowcastModel` — estimated nowcast model

# Keyword Arguments
- `target_var::Union{Int,Nothing}=nothing` — target variable index (default: last column)

# Returns
`NowcastResult{T}` with nowcast and forecast values.
"""
function nowcast(model::NowcastDFM{T}; target_var::Union{Int,Nothing}=nothing) where {T}
    N = size(model.X_sm, 2)
    T_obs = size(model.X_sm, 1)
    tv = something(target_var, N)

    # Current-quarter nowcast: last observation of smoothed data
    now_val = model.X_sm[T_obs, tv]

    # Next-quarter forecast: use state-space to project forward
    state_dim = size(model.A, 1)
    x_smooth_final = zeros(T, state_dim)

    # Run final smoother to get last state
    y_t = ((model.data .- model.Mx') ./ model.Wx')'
    x_sm, _, _, _ = _kalman_smoother_missing(y_t, model.A, model.C, model.Q, model.R,
                                              model.Z_0, model.V_0)
    x_last = x_sm[:, T_obs]

    # 3-step ahead forecast (one quarter = 3 months)
    x_fc = copy(x_last)
    for _ in 1:3
        x_fc = model.A * x_fc
    end
    fc_val = dot(model.C[tv, :], x_fc) * model.Wx[tv] + model.Mx[tv]

    dts = model.dates === nothing ? nothing : copy(model.dates)
    NowcastResult{T}(model, model.X_sm, tv, now_val, fc_val, :dfm, dts)
end

function nowcast(model::NowcastBVAR{T}; target_var::Union{Int,Nothing}=nothing) where {T}
    N = size(model.X_sm, 2)
    T_obs = size(model.X_sm, 1)
    tv = something(target_var, N)

    now_val = model.X_sm[T_obs, tv]

    # Forecast using VAR equation
    x_lag = ones(T, 1)
    for lag in 1:model.lags
        t_lag = T_obs - lag + 1
        if t_lag >= 1
            x_lag = vcat(x_lag, model.X_sm[t_lag, :])
        else
            x_lag = vcat(x_lag, zeros(T, N))
        end
    end
    y_fc = model.beta' * x_lag
    fc_val = y_fc[tv]

    dts = model.dates === nothing ? nothing : copy(model.dates)
    NowcastResult{T}(model, model.X_sm, tv, now_val, fc_val, :bvar, dts)
end

function nowcast(model::NowcastBridge{T}; target_var::Union{Int,Nothing}=nothing) where {T}
    n_quarters = length(model.Y_nowcast)
    N = size(model.X_sm, 2)
    tv = something(target_var, N)

    now_val = model.Y_nowcast[n_quarters]
    # A bridge equation maps *observed* monthly indicators onto the quarterly target, so it
    # has no multi-step forecast of its own: the next quarter carries the current nowcast
    # forward. If that quarter has no usable bridge prediction (NaN), fall back to the most
    # recent quarter that does.
    fc_val = if isnan(now_val)
        q = findlast(!isnan, model.Y_nowcast)
        q === nothing ? now_val : model.Y_nowcast[q]
    else
        now_val
    end

    dts = model.dates === nothing ? nothing : copy(model.dates)
    NowcastResult{T}(model, model.X_sm, tv, now_val, fc_val, :bridge, dts)
end

# =============================================================================
# forecast() dispatch for nowcast models
# =============================================================================

"""
    forecast(model::NowcastDFM, h; target_var=nothing) -> Vector{T}

Generate h-step ahead monthly forecast from DFM nowcasting model.

# Arguments
- `model::NowcastDFM` — estimated model
- `h::Int` — forecast horizon (months)

# Keyword Arguments
- `target_var::Union{Int,Nothing}` — variable to forecast (default: all)

# Returns
Vector of h forecast values (if target_var specified) or Matrix h × N.
"""
function forecast(model::NowcastDFM{T}, h::Int;
                  target_var::Union{Int,Nothing}=nothing) where {T}
    h >= 1 || throw(ArgumentError("h must be >= 1"))
    N = size(model.data, 2)
    T_obs = size(model.data, 1)
    state_dim = size(model.A, 1)

    # Get last smoothed state
    y_t = ((model.data .- model.Mx') ./ model.Wx')'
    x_sm, _, _, _ = _kalman_smoother_missing(y_t, model.A, model.C, model.Q, model.R,
                                              model.Z_0, model.V_0)
    x_t = x_sm[:, T_obs]

    # Iterate forward
    fc = zeros(T, h, N)
    for step in 1:h
        x_t = model.A * x_t
        fc_std = model.C * x_t
        fc[step, :] = fc_std .* model.Wx .+ model.Mx
    end

    if target_var !== nothing
        return NowcastForecast{T}(fc[:, target_var], h, target_var, nothing)
    end
    return NowcastForecast{T}(fc, h, nothing, nothing)
end

function forecast(model::NowcastBVAR{T}, h::Int;
                  target_var::Union{Int,Nothing}=nothing) where {T}
    h >= 1 || throw(ArgumentError("h must be >= 1"))
    N = size(model.data, 2)
    T_obs = size(model.X_sm, 1)

    fc = zeros(T, h, N)
    # Use X_sm for lagged values
    X_ext = vcat(model.X_sm, fc)

    for step in 1:h
        t = T_obs + step
        x_lag = ones(T, 1)
        for lag in 1:model.lags
            t_lag = t - lag
            x_lag = vcat(x_lag, X_ext[t_lag, :])
        end
        X_ext[t, :] = (model.beta' * x_lag)'
        fc[step, :] = X_ext[t, :]
    end

    if target_var !== nothing
        return NowcastForecast{T}(fc[:, target_var], h, target_var, nothing)
    end
    return NowcastForecast{T}(fc, h, nothing, nothing)
end

"""
    forecast(model::NowcastBridge, h; target_var=nothing) -> NowcastForecast

Generate h-step ahead forecast from bridge nowcasting model.

A bridge equation maps observed monthly indicators onto the quarterly target, so it
has no multi-step dynamics of its own: the forecast carries the current quarterly
nowcast forward (flat path), matching `nowcast(::NowcastBridge)` next-quarter semantics.

# Arguments
- `model::NowcastBridge` — estimated model
- `h::Int` — forecast horizon (quarters)

# Keyword Arguments
- `target_var::Union{Int,Nothing}` — variable to forecast (default: all)

# Returns
`NowcastForecast` wrapping a length-`h` vector (if `target_var` given) or an `h × N` matrix.
"""
function forecast(model::NowcastBridge{T}, h::Int;
                  target_var::Union{Int,Nothing}=nothing) where {T}
    h >= 1 || throw(ArgumentError("h must be >= 1"))
    N = size(model.X_sm, 2)
    n_quarters = length(model.Y_nowcast)
    now_val = model.Y_nowcast[n_quarters]
    fc_val = if isnan(now_val)
        q = findlast(!isnan, model.Y_nowcast)
        q === nothing ? now_val : model.Y_nowcast[q]
    else
        now_val
    end
    fc = repeat(model.X_sm[end:end, :], h, 1)
    fc[:, N] .= fc_val
    if target_var !== nothing
        return NowcastForecast{T}(Vector{T}(fc[:, target_var]), h, target_var, nothing)
    end
    return NowcastForecast{T}(Matrix{T}(fc), h, nothing, nothing)
end
