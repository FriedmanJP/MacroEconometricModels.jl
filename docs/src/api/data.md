# [Data & Simulation API](@id api_data)

Observation-major data containers (`TimeSeriesData`, `PanelData`, `CrossSectionData`), validation and cleaning (`diagnose`, `fix`), FRED transformation codes, 13 bundled example datasets, and reproducible ground-truth simulators (`dgp_*`, `true_*`). See [Data Containers & Tables](@ref data_containers), [Datasets & Transformations](@ref datasets_transforms), and [Synthetic DGPs](@ref simulation_dgp) for guides and examples.

## Exported Public API

```@autodocs
Modules = [MacroEconometricModels]
Pages   = [
    "src/data/convert.jl",
    "src/data/dgp/dgp_cointegration.jl",
    "src/data/dgp/dgp_factors.jl",
    "src/data/dgp/dgp_gdfm.jl",
    "src/data/dgp/dgp_gmm.jl",
    "src/data/dgp/dgp_lp.jl",
    "src/data/dgp/dgp_regime.jl",
    "src/data/dgp/dgp_regression.jl",
    "src/data/dgp/dgp_svar_nongauss.jl",
    "src/data/dgp/dgp_truth.jl",
    "src/data/dgp/dgp_univariate.jl",
    "src/data/dgp/dgp_var.jl",
    "src/data/dgp/dgp_volatility.jl",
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

## Module-Public API

All public bindings in `src/data/` are exported into `MacroEconometricModels` and documented under **Exported Public API** above.
