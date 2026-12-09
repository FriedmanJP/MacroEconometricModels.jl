# [Data Management API](@id api_data)

Typed data containers, built-in datasets, and data cleaning utilities. See [Data Management](@ref data_containers) for theory and examples. Panel lag/lead/difference helpers are documented in [Panel Models API](@ref api_panel).

## Exported Public API

```@autodocs
Modules = [MacroEconometricModels]
Pages   = [
    "src/data/convert.jl",
    "src/data/examples.jl",
    "src/data/filter.jl",
    "src/data/includes.jl",
    "src/data/includes_late.jl",
    "src/data/panel.jl",
    "src/data/summary_stats.jl",
    "src/data/transform.jl",
    "src/data/types.jl",
    "src/data/validation.jl",
]
Order   = [:module, :constant, :type, :function, :macro]
Private = false
```
