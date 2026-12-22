# [Data Architecture API](@id api_data)

Observation-major data containers (`TimeSeriesData`, `PanelData`, `CrossSectionData`), validation and cleaning (`diagnose`, `fix`), FRED transformation codes, 13 bundled example datasets, and reproducible ground-truth simulators (`dgp_*`, `true_*`). See [Time Series Containers](@ref time_series_data), [Panel Data Containers](@ref panel_data), [Cross-Section Containers](@ref cross_section_data), [Tabular Interoperability](@ref tables_interoperability), [Macroeconomic Benchmark Datasets](@ref macroeconomic_datasets), [Panel Benchmark Datasets](@ref panel_datasets), [Stationarity Transformations](@ref stationarity_transforms), [Missing Data Imputation](@ref missing_data_imputation), [Time Series Data Generators](@ref dgp_time_series), [Multivariate System Generators](@ref dgp_multivariate), and [Cross-Sectional Causal Generators](@ref dgp_cross_sectional) for guides and examples.

## Exported Public API

```@autodocs
Modules = [MacroEconometricModels]
Pages   = [
    "src/data/convert.jl",
    "src/data/cross_section.jl",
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
    "src/data/ergonomics.jl",
    "src/data/examples.jl",
    "src/data/filter.jl",
    "src/data/frequency.jl",
    "src/data/growth_rolling.jl",
    "src/data/imputation.jl",
    "src/data/includes.jl",
    "src/data/includes_late.jl",
    "src/data/missing_diagnostics.jl",
    "src/data/multiple_imputation.jl",
    "src/data/outliers.jl",
    "src/data/panel.jl",
    "src/data/panel_ops.jl",
    "src/data/summary_stats.jl",
    "src/data/transform.jl",
    "src/data/types.jl",
    "src/data/v22_types.jl",
    "src/data/validation.jl",
]
Order   = [:module, :constant, :type, :function, :macro]
Private = false
```

## Module-Public API

All public bindings in `src/data/` are exported into `MacroEconometricModels` and documented under **Exported Public API** above.
