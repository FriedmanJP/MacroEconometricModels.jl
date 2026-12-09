# [Forecast Evaluation API Reference](@id api_fceval_page)

Complete API documentation for forecast evaluation and combination tools in **MacroEconometricModels.jl**. This catalog covers point forecast accuracy metrics, equal-predictive-ability hypothesis tests (Diebold-Mariano, Clark-West), Mincer-Zarnowitz regression-based unbiasedness tests, forecast encompassing tests, and optimal forecast combination schemes.

See [Forecast Evaluation & Combination](@ref forecast_evaluation_page) for theory, methodology, and runnable examples.

## Exported Public API

```@autodocs
Modules = [MacroEconometricModels]
Pages   = [
    "src/timeseries/fceval/combine.jl",
    "src/timeseries/fceval/metrics.jl",
    "src/timeseries/fceval/tests.jl",
    "src/timeseries/fceval/types.jl",
]
Order   = [:module, :constant, :type, :function, :macro]
Private = false
```
