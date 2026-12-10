# [Publication Reporting API](@id api_reporting)

Symmetric `report([io], x)` rendering across `:text`, `:latex`, and `:html` backends, universal `Tables.jl` sources, `long_table`, `write_csv`, `coef_table`, `point_estimate`/`uncertainty_bounds`, and programmatic AEA academic citations via `refs([io], x)`. See [Formatted Estimation Tables](@ref estimation_reporting), [Result Table Extraction](@ref tidy_result_tables), [Runtime Method Citations](@ref runtime_citations), and [How to Cite](@ref citation) for guides and examples.

## Exported Public API

```@autodocs
Modules = [MacroEconometricModels]
Pages   = [
    "src/reporting/display.jl",
    "src/reporting/includes.jl",
    "src/reporting/summary.jl",
    "src/reporting/summary_display.jl",
    "src/reporting/summary_nowcast.jl",
    "src/reporting/summary_refs.jl",
    "src/reporting/tables_core.jl",
    "src/reporting/tables_reg.jl",
    "src/reporting/tables_ts.jl",
    "src/reporting/tables_v2.jl",
]
Order   = [:module, :constant, :type, :function, :macro]
Private = false
```

## Module-Public API

All public bindings in `src/reporting/` are exported into `MacroEconometricModels` and documented under **Exported Public API** above.
