# [Univariate Models API](@id api_univariate)

Single-series models: time series filters, ARIMA and long-memory models, state-space models, the ARCH/GARCH/SV volatility family, spectral analysis, nonlinear time series, nonparametric regression, and MIDAS. See [Time Series Filters](@ref filters_seasonal), [ARIMA Models](@ref arima_statespace), [State-Space Models](@ref arima_statespace), [Volatility Models](@ref volatility), [Spectral Analysis](@ref spectral), [Nonlinear Time Series](@ref nonlinear_ts), [Nonparametric Methods](@ref nonparametric), and [MIDAS Regression](@ref ardl_midas_cointreg) for theory and examples.

## X-13ARIMA-SEATS Submodule

```@docs
MacroEconometricModels.X13
```

## Exported Public API

```@autodocs
Modules = [MacroEconometricModels]
Pages   = [
    "src/regression/nonparametric/density.jl",
    "src/regression/nonparametric/kernel_reg.jl",
    "src/regression/nonparametric/lowess.jl",
    "src/regression/nonparametric/show.jl",
    "src/regression/nonparametric/types.jl",
    "src/timeseries/arima/arfima.jl",
    "src/timeseries/arima/estimation.jl",
    "src/timeseries/arima/forecast.jl",
    "src/timeseries/arima/kalman.jl",
    "src/timeseries/arima/sarima.jl",
    "src/timeseries/arima/selection.jl",
    "src/timeseries/arima/types.jl",
    "src/timeseries/filters/baxter_king.jl",
    "src/timeseries/filters/beveridge_nelson.jl",
    "src/timeseries/filters/boosted_hp.jl",
    "src/timeseries/filters/hamilton.jl",
    "src/timeseries/filters/hp.jl",
    "src/timeseries/filters/types.jl",
    "src/timeseries/filters/x13.jl",
    "src/timeseries/includes_coint.jl",
    "src/timeseries/includes_early.jl",
    "src/timeseries/includes_models.jl",
    "src/timeseries/includes_spectral.jl",
    "src/timeseries/midas/estimation.jl",
    "src/timeseries/midas/forecast.jl",
    "src/timeseries/midas/types.jl",
    "src/timeseries/midas/weights.jl",
    "src/timeseries/nonlinear/markov_switching.jl",
    "src/timeseries/nonlinear/star.jl",
    "src/timeseries/nonlinear/threshold.jl",
    "src/timeseries/nonlinear/types.jl",
    "src/timeseries/spectral/acf.jl",
    "src/timeseries/spectral/cross.jl",
    "src/timeseries/spectral/diagnostics.jl",
    "src/timeseries/spectral/estimation.jl",
    "src/timeseries/spectral/filtering.jl",
    "src/timeseries/spectral/show.jl",
    "src/timeseries/spectral/types.jl",
    "src/timeseries/spectral/windows.jl",
    "src/timeseries/statespace/api.jl",
    "src/timeseries/statespace/estimation.jl",
    "src/timeseries/statespace/types.jl",
    "src/timeseries/volatility/arch/estimation.jl",
    "src/timeseries/volatility/arch/forecast.jl",
    "src/timeseries/volatility/arch/types.jl",
    "src/timeseries/volatility/garch/diagnostics.jl",
    "src/timeseries/volatility/garch/distributions.jl",
    "src/timeseries/volatility/garch/estimation.jl",
    "src/timeseries/volatility/garch/figarch.jl",
    "src/timeseries/volatility/garch/forecast.jl",
    "src/timeseries/volatility/garch/midas.jl",
    "src/timeseries/volatility/garch/types.jl",
    "src/timeseries/volatility/mgarch/bekk.jl",
    "src/timeseries/volatility/mgarch/ccc.jl",
    "src/timeseries/volatility/mgarch/dcc.jl",
    "src/timeseries/volatility/mgarch/forecast.jl",
    "src/timeseries/volatility/mgarch/types.jl",
    "src/timeseries/volatility/sv/estimation.jl",
    "src/timeseries/volatility/sv/forecast.jl",
    "src/timeseries/volatility/sv/types.jl",
    "src/timeseries/x13/X13.jl",
]
Order   = [:module, :constant, :type, :function, :macro]
Private = false
```
