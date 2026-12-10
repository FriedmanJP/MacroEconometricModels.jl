# [Univariate Time Series API](@id api_timeseries)

Trend-cycle filters and pure-Julia X-13ARIMA-SEATS seasonal adjustment, spectral estimation, ARIMA/SARIMA/ARFIMA and state-space models, ARCH/GARCH/SV/MGARCH volatility models, Threshold/STAR/Markov-switching nonlinear models, ARDL/NARDL/PMG/MIDAS/FMOLS-CCR-DOLS regressions, and forecast evaluation. See [Hodrick-Prescott Filtering](@ref hp_filter), [Seasonal Adjustment](@ref seasonal_adjustment), [Spectral Density Estimation](@ref spectral_density), [ARIMA Models](@ref arima), [Unobserved Components Models](@ref unobserved_components), [Standard GARCH Models](@ref arch_garch), [Stochastic Volatility Models](@ref stochastic_volatility), [Markov-Switching Autoregression](@ref markov_switching), [Autoregressive Distributed Lag Models](@ref ardl), [MIDAS Regression](@ref midas), and [Point Forecast Accuracy](@ref forecast_accuracy) for theory and examples.

## Exported Public API

```@autodocs
Modules = [MacroEconometricModels]
Pages   = [
    "src/timeseries/ardl/bounds.jl",
    "src/timeseries/ardl/estimation.jl",
    "src/timeseries/ardl/nardl.jl",
    "src/timeseries/ardl/pmg.jl",
    "src/timeseries/ardl/types.jl",
    "src/timeseries/arima/arfima.jl",
    "src/timeseries/arima/estimation.jl",
    "src/timeseries/arima/forecast.jl",
    "src/timeseries/arima/kalman.jl",
    "src/timeseries/arima/sarima.jl",
    "src/timeseries/arima/selection.jl",
    "src/timeseries/arima/types.jl",
    "src/timeseries/cointreg/ccr.jl",
    "src/timeseries/cointreg/dols.jl",
    "src/timeseries/cointreg/fmols.jl",
    "src/timeseries/cointreg/panel.jl",
    "src/timeseries/cointreg/types.jl",
    "src/timeseries/fceval/combine.jl",
    "src/timeseries/fceval/metrics.jl",
    "src/timeseries/fceval/tests.jl",
    "src/timeseries/fceval/types.jl",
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
    "src/timeseries/x13/api.jl",
    "src/timeseries/x13/armafilter.jl",
    "src/timeseries/x13/automodel.jl",
    "src/timeseries/x13/estimate.jl",
    "src/timeseries/x13/forecast.jl",
    "src/timeseries/x13/henderson.jl",
    "src/timeseries/x13/likelihood.jl",
    "src/timeseries/x13/linalg.jl",
    "src/timeseries/x13/lmdif.jl",
    "src/timeseries/x13/outliers.jl",
    "src/timeseries/x13/polynomials.jl",
    "src/timeseries/x13/regression.jl",
    "src/timeseries/x13/seasonalma.jl",
    "src/timeseries/x13/seats.jl",
    "src/timeseries/x13/spectrum.jl",
    "src/timeseries/x13/transform.jl",
    "src/timeseries/x13/types.jl",
    "src/timeseries/x13/x11.jl",
]
Order   = [:module, :constant, :type, :function, :macro]
Private = false
```

## Module-Public API

Non-exported `public` bindings declared in `MacroEconometricModels` for the `timeseries` pillar (accessible via qualified `MacroEconometricModels.<name>`):

```@docs
MacroEconometricModels.X13
```
