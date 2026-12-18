# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Hamilton (2018) regression-based filter for trend-cycle decomposition.

Regresses y_{t+h} on [1, y_t, y_{t-1}, ..., y_{t-p+1}].
Residuals = cyclical component, fitted values = trend.

Reference: Hamilton, James D. 2018.
"Why You Should Never Use the Hodrick-Prescott Filter."
*Review of Economics and Statistics* 100 (5): 831–843.
"""

# =============================================================================
# Public API
# =============================================================================

"""
    filter_hamilton(y::AbstractVector; h=8, p=4) -> HamiltonFilterResult

Apply the Hamilton (2018) regression filter for trend-cycle decomposition.

Regresses ``y_{t+h}`` on ``[1, y_t, y_{t-1}, \\ldots, y_{t-p+1}]`` by OLS.
The residuals form the cyclical component and the fitted values form the trend.

The filter loses `h + p - 1` observations at the start of the sample.

# Arguments
- `y::AbstractVector`: Time series data vector.

# Keyword Arguments
- `h::Int=8`: Forecast horizon (default 8 for quarterly data = 2 years).
- `p::Int=4`: Number of lags in the regression (default 4 for quarterly data).
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Returns
- `HamiltonFilterResult{T}`: Filter result with fields `trend`, `cycle`, `beta`, `h`, `p`, `T_obs`, and `valid_range`.

# Examples
```julia
y = cumsum(randn(200))
result = filter_hamilton(y)                 # quarterly defaults
result = filter_hamilton(y; h=24, p=12)     # monthly data (2-year horizon)
```

# References
- Hamilton, J. D. (2018). Why you should never use the Hodrick-Prescott filter.
  *Review of Economics and Statistics*, 100(5), 831–843.

# See Also
[`HamiltonFilterResult`](@ref), [`filter_hp`](@ref)
"""
function filter_hamilton(y::AbstractVector{T}; h::Int=8, p::Int=4,
                         dates::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    _validate_data(y, "y")
    T_obs = length(y)
    h < 1 && throw(ArgumentError("Forecast horizon h must be positive, got $h"))
    p < 1 && throw(ArgumentError("Number of lags p must be positive, got $p"))
    # Design matrix has 1 + p columns and n_eff = T_obs - h - p + 1 rows; full rank requires n_eff >= 1 + p
    min_obs = h + 2 * p
    T_obs < min_obs && throw(ArgumentError(
        "Not enough observations ($T_obs) for h=$h, p=$p. Need at least $min_obs (n_eff ≥ 1 + p)."))
    dts_raw = _coerce_model_dates(dates)

    yv = Vector{T}(y)

    # Build regression: y_{t+h} on [1, y_t, y_{t-1}, ..., y_{t-p+1}]
    # Valid range: t from p to T_obs - h, so dependent variable indices are (p+h):T_obs
    n_eff = T_obs - h - p + 1
    dep_start = h + p
    dep_end = T_obs

    # Dependent variable: y_{t+h}
    Y_dep = yv[dep_start:dep_end]

    # Regressors: [1, y_t, y_{t-1}, ..., y_{t-p+1}] where t = p:(T_obs-h)
    X = Matrix{T}(undef, n_eff, 1 + p)
    X[:, 1] .= one(T)
    @inbounds for lag in 0:(p - 1)
        # y_{t-lag} where t = p:(T_obs-h)
        col_start = p - lag
        col_end = T_obs - h - lag
        X[:, 2 + lag] .= yv[col_start:col_end]
    end

    # OLS via pivoted QR (avoids squaring condition number of X on trending series)
    beta = Vector{T}(qr(X, ColumnNorm()) \ Y_dep)
    fitted = X * beta
    resid = Y_dep .- fitted

    valid_range = dep_start:dep_end
    dts = if dts_raw === nothing
        nothing
    elseif length(dts_raw) == T_obs
        dts_raw[valid_range]
    elseif length(dts_raw) == length(valid_range)
        dts_raw
    else
        throw(ArgumentError("dates length ($(length(dts_raw))) must match T_obs ($T_obs) or valid sample length ($(length(valid_range)))"))
    end

    HamiltonFilterResult(fitted, resid, beta, h, p, T_obs, valid_range, dts)
end

# Float64 fallback for non-float input
filter_hamilton(y::AbstractVector; kwargs...) = filter_hamilton(Float64.(y); kwargs...)
