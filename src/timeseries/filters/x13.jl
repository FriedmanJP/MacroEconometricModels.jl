# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# X-13ARIMA-SEATS seasonal adjustment
#
# Pure-Julia port of the US Census Bureau's X-13ARIMA-SEATS program.
# Provides both X-11 (iterative moving average) and SEATS (Wiener-Kolmogorov
# spectral decomposition) methods for seasonal adjustment.
#
# Original software: US Census Bureau X-13ARIMA-SEATS v1.1 Build 62
# Dagum & Bianconcini (2016), "Seasonal Adjustment Methods and Real Time
# Trend-Cycle Estimation", Springer.

"""
    filter_x13(y; frequency=12, method=:seats, kwargs...) -> X13FilterResult{T}

X-13ARIMA-SEATS seasonal adjustment.

Decomposes a seasonal time series into trend, seasonal, and irregular components
using automatic ARIMA model identification (TRAMO-style) followed by either
X-11 (iterative moving average) or SEATS (spectral decomposition).

# Arguments
- `y::AbstractVector`: Time series data (length ≥ 3 × frequency)

# Keyword Arguments
- `frequency::Int=12`: Seasonal period (4 for quarterly, 12 for monthly)
- `method::Symbol=:seats`: Preferred decomposition (`:seats` or `:x11`; both are computed, this selects the output)
- `start::Tuple{Int,Int}=(1,1)`: Start date as (year, period)
- `transform::Symbol=:auto`: Pre-transformation (`:auto`, `:log`, or `:none`)
- `model::Union{Symbol,NTuple{6,Int}}=:auto`: ARIMA model (`:auto` for automatic identification, or explicit `(p,d,q,P,D,Q)` tuple)
- `trading_day::Bool=false`: Include trading day regressors
- `easter::Bool=false`: Include Easter effect regressor
- `easter_window::Int=8`: Number of days prior to Easter included in the Easter holiday regressor when `easter=true`
- `outliers::Bool=true`: Detect additive outliers, level shifts, temporary changes
- `critical_value::Float64=0.0`: Outlier detection critical t-value (`0.0` selects the automatic sample-size-dependent default)
- `dates::Union{Nothing,Vector{String}}=nothing`: Optional date labels matching `length(y)`

# Returns
An `X13FilterResult{T}` with fields:
- `trend`: Trend-cycle component
- `seasonal`: Seasonal component
- `irregular`: Irregular component
- `adjusted`: Seasonally adjusted series
- `original`: Original input series
- `method`: Decomposition method used
- `arima_order`: Fitted (p,d,q,P,D,Q) specification

# Examples
```julia
y = 100.0 .+ 10.0 .* sin.(2π .* (1:120) ./ 12) .+ randn(120)
r = filter_x13(y; frequency=12)
report(r)
sa = r.adjusted    # seasonally adjusted series
```
"""
function filter_x13(y::AbstractVector{T};
                    frequency::Int=12,
                    method::Symbol=:seats,
                    start::Tuple{Int,Int}=(1,1),
                    transform::Symbol=:auto,
                    model::Union{Symbol,NTuple{6,Int}}=:auto,
                    trading_day::Bool=false,
                    easter::Bool=false,
                    easter_window::Int=8,
                    outliers::Bool=true,
                    critical_value::Float64=0.0,
                    dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat}
    _validate_data(y, "y")
    n = length(y)
    n < 3 * frequency && throw(ArgumentError(
        "filter_x13 requires at least 3 × frequency = $(3 * frequency) observations, got $n"))
    frequency ∉ (4, 12) && throw(ArgumentError(
        "filter_x13 supports frequency 4 (quarterly) or 12 (monthly), got $frequency"))
    method ∉ (:seats, :x11) && throw(ArgumentError(
        "method must be :seats or :x11, got :$method"))
    transform ∉ (:auto, :none, :log) && throw(ArgumentError(
        "transform must be :auto, :none, or :log, got :$transform"))
    transform == :log && any(v -> v <= zero(T), y) && throw(ArgumentError(
        "transform=:log requires strictly positive data"))
    easter_window < 1 && throw(ArgumentError(
        "easter_window must be ≥ 1, got $easter_window"))
    critical_value < 0 && throw(ArgumentError(
        "critical_value must be non-negative, got $critical_value"))
    dates !== nothing && length(dates) != n && throw(ArgumentError(
        "dates length ($(length(dates))) must equal series length ($n)"))
    if model isa Symbol
        model === :auto || throw(ArgumentError(
            "model must be :auto or a 6-tuple (p,d,q,P,D,Q), got :$model"))
        model_arg = :auto
    else
        all(>=(0), model) || throw(ArgumentError(
            "model (p,d,q,P,D,Q) orders must be non-negative, got $model"))
        model_arg = X13._X13ARIMASpec(model..., frequency)
    end

    yf = Float64.(y)

    result = X13._x13_run(yf; frequency=frequency, start=start, transform=transform,
                          model=model_arg,
                          trading_day=trading_day, easter=easter, easter_window=easter_window,
                          outliers=outliers, critical_value=critical_value,
                          x11=true, seats=true)

    spec = result.model.spec
    arima_order = (spec.p, spec.d, spec.q, spec.P, spec.D, spec.Q)
    trans_sym = result.transform == X13._X13_LOG ? :log : :none

    # Extract components from preferred method
    used_method = method
    if method == :seats && result.seats !== nothing
        s = result.seats
        trend_v = result.transform == X13._X13_LOG ? exp.(s.trend) : s.trend
        seas_v = result.transform == X13._X13_LOG ? exp.(s.seasonal) : s.seasonal
        irr_v = result.transform == X13._X13_LOG ? exp.(s.irregular) : s.irregular
        adj_v = trend_v .+ irr_v
        if result.transform == X13._X13_LOG
            adj_v = yf ./ seas_v
        end
    elseif result.x11 !== nothing
        used_method = :x11
        x = result.x11
        trend_v = x.trend
        seas_v = x.seasonal
        irr_v = x.irregular
        adj_v = x.seasonally_adjusted
    else
        throw(ConvergenceError(
            "filter_x13: X-13 decomposition failed — neither X-11 nor SEATS produced results."))
    end

    X13FilterResult{T}(
        T.(trend_v), T.(seas_v), T.(irr_v), T.(adj_v), Vector{T}(y),
        used_method, arima_order, frequency, trans_sym,
        T(result.model.sigma2), T(result.model.aic),
        length(result.outliers), n, dates === nothing ? nothing : copy(dates)
    )
end

filter_x13(y::AbstractVector; kwargs...) = filter_x13(Float64.(y); kwargs...)

"""
    seasonal(r::X13FilterResult) -> Vector

Extract the estimated seasonal component from an [`X13FilterResult`](@ref).

# Arguments
- `r::X13FilterResult`: Seasonal adjustment result from [`filter_x13`](@ref).

# Returns
- `Vector{T}`: Estimated seasonal component aligned with `r.original`.

# See Also
[`adjusted`](@ref), [`trend`](@ref), [`cycle`](@ref), [`filter_x13`](@ref)
"""
seasonal(r::X13FilterResult) = r.seasonal

"""
    adjusted(r::X13FilterResult) -> Vector

Extract the seasonally adjusted series (`trend + irregular = y - seasonal` under additive
`:none` mode, or `trend .* irregular = y ./ seasonal` under multiplicative `:log` mode)
from an [`X13FilterResult`](@ref).

# Arguments
- `r::X13FilterResult`: Seasonal adjustment result from [`filter_x13`](@ref).

# Returns
- `Vector{T}`: Seasonally adjusted series aligned with `r.original`.

# See Also
[`seasonal`](@ref), [`trend`](@ref), [`cycle`](@ref), [`filter_x13`](@ref)
"""
adjusted(r::X13FilterResult) = r.adjusted
