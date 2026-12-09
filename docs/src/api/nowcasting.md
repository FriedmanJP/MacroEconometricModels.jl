# [Nowcasting API](@id api_nowcasting)

Mixed-frequency nowcasting via dynamic factor models, large Bayesian VARs, and bridge equations, plus the news decomposition that attributes a nowcast revision to individual data releases. See [Nowcasting](@ref nowcasting) for theory and examples, and its children [DFM](@ref nowcasting), [BVAR](@ref nowcasting), [Bridge](@ref nowcasting), and [News](@ref nowcasting).

## Exported Public API

```@autodocs
Modules = [MacroEconometricModels]
Pages   = [
    "src/multivariate/nowcast/bridge.jl",
    "src/multivariate/nowcast/bvar_nowcast.jl",
    "src/multivariate/nowcast/dfm.jl",
    "src/multivariate/nowcast/forecast.jl",
    "src/multivariate/nowcast/kalman_missing.jl",
    "src/multivariate/nowcast/news.jl",
    "src/multivariate/nowcast/types.jl",
]
Order   = [:module, :constant, :type, :function, :macro]
Private = false
```
