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
    1 <= tv <= N || throw(ArgumentError("target_var ($tv) out of range 1:$N"))

    # Align current-quarter nowcast and next-quarter forecast to quarter-end months
    # when targeting a quarterly variable on an incomplete current quarter (T_obs % 3 != 0).
    rem = mod(T_obs, 3)
    steps_to_qend = (tv > model.nM && rem != 0) ? (3 - rem) : 0

    y_t = ((model.data .- model.Mx') ./ model.Wx')'
    x_sm, _, _, _ = _kalman_smoother_missing(y_t, model.A, model.C, model.Q, model.R,
                                              model.Z_0, model.V_0)
    x_last = x_sm[:, T_obs]

    x_now = copy(x_last)
    for _ in 1:steps_to_qend
        x_now = model.A * x_now
    end
    now_val = steps_to_qend == 0 ? model.X_sm[T_obs, tv] :
              dot(model.C[tv, :], x_now) * model.Wx[tv] + model.Mx[tv]

    # Next-quarter forecast: 3 months after current quarter-end
    x_fc = copy(x_now)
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
    1 <= tv <= N || throw(ArgumentError("target_var ($tv) out of range 1:$N"))

    # Quarter-end alignment: current-quarter nowcast at quarter-end (steps_to_qend months
    # ahead, 0 if T_obs % 3 == 0), next-quarter forecast 3 months later (steps_to_qend + 3).
    rem = mod(T_obs, 3)
    steps_to_qend = (tv > model.nM && rem != 0) ? (3 - rem) : 0
    fc_res = forecast(model, steps_to_qend + 3; target_var=tv)
    now_val = steps_to_qend == 0 ? model.X_sm[T_obs, tv] : fc_res.values[steps_to_qend]
    fc_val = fc_res.values[steps_to_qend + 3]

    dts = model.dates === nothing ? nothing : copy(model.dates)
    NowcastResult{T}(model, model.X_sm, tv, now_val, fc_val, :bvar, dts)
end

function nowcast(model::NowcastBridge{T}; target_var::Union{Int,Nothing}=nothing) where {T}
    n_quarters = length(model.Y_nowcast)
    N = size(model.X_sm, 2)
    tv = something(target_var, N)
    1 <= tv <= N || throw(ArgumentError("target_var ($tv) out of range 1:$N"))
    tv == N || throw(ArgumentError(
        "nowcast(::NowcastBridge): bridge equations are fitted exclusively for the last " *
        "quarterly column (target_var=$N), got target_var=$tv. Reorder columns so the " *
        "target is column $N or use estimate_nowcast_dfm / estimate_nowcast_bvar."))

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
    target_var === nothing || (1 <= target_var <= N) ||
        throw(ArgumentError("target_var ($target_var) out of range 1:$N"))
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

    dts = model.dates === nothing ? nothing : copy(model.dates)
    if target_var !== nothing
        vns = model.varnames === nothing ? nothing : String[model.varnames[target_var]]
        return NowcastForecast{T}(fc[:, target_var], h, target_var, vns, dts, Monthly)
    end
    vns = model.varnames === nothing ? nothing : copy(model.varnames)
    return NowcastForecast{T}(fc, h, nothing, vns, dts, Monthly)
end

function forecast(model::NowcastBVAR{T}, h::Int;
                  target_var::Union{Int,Nothing}=nothing) where {T}
    h >= 1 || throw(ArgumentError("h must be >= 1"))
    N = size(model.data, 2)
    T_obs = size(model.X_sm, 1)
    target_var === nothing || (1 <= target_var <= N) ||
        throw(ArgumentError("target_var ($target_var) out of range 1:$N"))

    fc = zeros(T, h, N)
    use_mf = _bvar_use_mf_aggregation(model.data, model.nM, model.nQ)

    if use_mf
        # Recover smoothed latent monthly states, iterate the monthly VAR forward, and
        # map quarterly columns through the normalized Mariano-Murasawa [1,2,3,2,1]/9 filter.
        A, C, Q, R, x0, P0, mu = _bvar_companion_statespace(
            Matrix{T}(model.data), Matrix{T}(model.beta), Matrix{T}(model.sigma),
            model.lags; nM=model.nM, nQ=model.nQ)
        Yc = Matrix{T}(model.data) .- mu'
        x_sm, _, _, _ = _kalman_smoother_missing(Matrix{T}(Yc'), A, C, Q, R, x0, P0)
        Y_lat_hist = Matrix{T}(x_sm[1:N, :]') .+ mu'
        Y_lat_ext = vcat(Y_lat_hist, zeros(T, h, N))
        w_mm = T[1, 2, 3, 2, 1] ./ T(9)

        for step in 1:h
            t = T_obs + step
            x_lag = ones(T, 1)
            for lag in 1:model.lags
                t_lag = max(t - lag, 1)
                x_lag = vcat(x_lag, Y_lat_ext[t_lag, :])
            end
            Y_lat_ext[t, :] = (model.beta' * x_lag)'
            for j in 1:model.nM
                fc[step, j] = Y_lat_ext[t, j]
            end
            for j in (model.nM + 1):N
                acc = zero(T)
                for k in 0:4
                    acc += w_mm[k + 1] * Y_lat_ext[max(t - k, 1), j]
                end
                fc[step, j] = acc
            end
        end
    else
        # Pure monthly (or dense) VAR: iterate directly on model.X_sm
        X_ext = vcat(model.X_sm, fc)
        for step in 1:h
            t = T_obs + step
            x_lag = ones(T, 1)
            for lag in 1:model.lags
                t_lag = t - lag
                if t_lag >= 1
                    x_lag = vcat(x_lag, X_ext[t_lag, :])
                else
                    x_lag = vcat(x_lag, zeros(T, N))
                end
            end
            X_ext[t, :] = (model.beta' * x_lag)'
            fc[step, :] = X_ext[t, :]
        end
    end

    dts = model.dates === nothing ? nothing : copy(model.dates)
    if target_var !== nothing
        vns = model.varnames === nothing ? nothing : String[model.varnames[target_var]]
        return NowcastForecast{T}(fc[:, target_var], h, target_var, vns, dts, Monthly)
    end
    vns = model.varnames === nothing ? nothing : copy(model.varnames)
    return NowcastForecast{T}(fc, h, nothing, vns, dts, Monthly)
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
    target_var === nothing || (1 <= target_var <= N) ||
        throw(ArgumentError("target_var ($target_var) out of range 1:$N"))
    n_quarters = length(model.Y_nowcast)
    now_val = model.Y_nowcast[n_quarters]
    fc_val = if isnan(now_val)
        q = findlast(!isnan, model.Y_nowcast)
        q === nothing ? now_val : model.Y_nowcast[q]
    else
        now_val
    end
    last_row = copy(model.X_sm[end, :])
    for j in 1:(N - 1)
        if isnan(last_row[j])
            s = findlast(!isnan, @view(model.X_sm[:, j]))
            last_row[j] = s === nothing ? zero(T) : model.X_sm[s, j]
        end
    end
    last_row[N] = fc_val
    fc = repeat(last_row', h, 1)
    dts = model.dates === nothing ? nothing : copy(model.dates)
    if target_var !== nothing
        vns = model.varnames === nothing ? nothing : String[model.varnames[target_var]]
        return NowcastForecast{T}(Vector{T}(fc[:, target_var]), h, target_var, vns, dts, Quarterly)
    end
    vns = model.varnames === nothing ? nothing : copy(model.varnames)
    return NowcastForecast{T}(Matrix{T}(fc), h, nothing, vns, dts, Quarterly)
end
