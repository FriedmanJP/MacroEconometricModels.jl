# [Input-Output Analysis API Reference](@id api_io_page)

Complete API documentation for the input-output module in **MacroEconometricModels.jl**. This catalog covers data structures, classical Leontief and Ghosh multipliers, hypothetical extraction, price models, structural decomposition, matrix balancing, network topology, environmental extensions, multi-region trade accounting, nonlinear production networks, and automated database downloaders.

See the [Input-Output Analysis](@ref io_page) hub for an architectural overview, and its child narrative pages:
- [Classical Input-Output Analysis](@ref io_classical_page) — Leontief and Ghosh models, multipliers, linkages, extraction, prices, and network statistics
- [Environmental Extensions](@ref io_environmental_page) — satellite accounts, intensities, and consumption-based footprints
- [MRIO Trade Accounting](@ref io_mrio_page) — vertical specialization (Hummels–Ishii–Yi) and value-added export decompositions (Koopman–Wang–Wei)
- [Baqaee & Farhi (2019) Nonlinear Input-Output](@ref io_baqaee_farhi_page) — nonlinear production networks, Domar weights, and allocative efficiency wedges
- [Downloading IO/MRIO Data](@ref io_download_page) — recipes and downloaders for WIOD, OECD ICIO, EXIOBASE 3, Eora26, and GLORIA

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
