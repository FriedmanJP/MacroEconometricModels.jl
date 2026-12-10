# [Input-Output Analysis API](@id api_io)

`IOData` container, Leontief and Ghosh models, multipliers, linkages, structural decomposition analysis (SDA), hypothetical extraction, RAS/GRAS balancing, environmental footprints, multi-regional value-added trade accounting (MRIO/GVC), Baqaee–Farhi nonlinear production networks and wedges, and public MRIO downloaders/parsers. See [Leontief Demand-Driven Analysis](@ref leontief_demand), [Supply-Side Price Pass-Through](@ref ghosh_price_models), [Sectoral Linkage Analysis](@ref sectoral_linkages), [Environmentally Extended Accounts](@ref environmental_accounts), [Structural Decomposition Analysis](@ref structural_decomposition), [Multi-Regional Input-Output Systems](@ref mrio_systems), [Global Value Chain Decomposition](@ref gvc_decomposition), [Macroeconomic Production Networks](@ref baqaee_farhi_aggregation), [Nonlinear Network Equilibrium](@ref nonlinear_network_equilibrium), [Distorted Network Misallocation](@ref network_misallocation), [Official Input-Output Databases](@ref official_io_databases), and [Biproportional Matrix Balancing](@ref matrix_balancing) for theory and examples.

## Exported Public API

```@autodocs
Modules = [MacroEconometricModels]
Pages   = [
    "src/io/baqaee_farhi.jl",
    "src/io/bf_equilibrium.jl",
    "src/io/bf_hessian.jl",
    "src/io/bf_misalloc.jl",
    "src/io/bf_network.jl",
    "src/io/bf_wedges.jl",
    "src/io/coefficients.jl",
    "src/io/download/fetch.jl",
    "src/io/download/registry.jl",
    "src/io/download/sources.jl",
    "src/io/environmental.jl",
    "src/io/extraction.jl",
    "src/io/impact.jl",
    "src/io/includes.jl",
    "src/io/linkages.jl",
    "src/io/mrio.jl",
    "src/io/multipliers.jl",
    "src/io/network.jl",
    "src/io/parse.jl",
    "src/io/price.jl",
    "src/io/ras.jl",
    "src/io/sda.jl",
    "src/io/show.jl",
    "src/io/types.jl",
]
Order   = [:module, :constant, :type, :function, :macro]
Private = false
```

## Module-Public API

All public bindings in `src/io/` are exported into `MacroEconometricModels` and documented under **Exported Public API** above.
