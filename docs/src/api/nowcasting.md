# [Nowcasting API](@id api_nowcasting)

Mixed-frequency nowcasting via dynamic factor models, large Bayesian VARs, and bridge equations, plus the news decomposition that attributes a nowcast revision to individual data releases. See [Nowcasting](@ref nowcast_page) for theory and examples, and its children [DFM](@ref nowcast_dfm_page), [BVAR](@ref nowcast_bvar_page), [Bridge](@ref nowcast_bridge_page), and [News](@ref nowcast_news_page).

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
