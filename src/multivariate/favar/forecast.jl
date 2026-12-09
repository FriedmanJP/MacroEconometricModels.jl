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
