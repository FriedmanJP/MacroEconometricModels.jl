# [Multi-Regional Input-Output Systems](@id mrio_systems)

Multi-regional input-output (MRIO) tables extend column-oriented `IOData` containers across ``G`` countries and ``N`` sectors per country, unifying domestic supply chains and cross-border intermediate and final trade in a single balanced accounting matrix [miller_blair_2009](@cite). This page documents region-major block indexing (`region_indices`, `region_block`), bilateral trade and gross export extraction (`bilateral_trade`, `gross_exports`), regional hypothetical extraction, regional environmental footprints (`io_footprint(...; by=:region)`), and flow-conserving aggregation (`io_aggregate`).

```@setup io_mrio_sys
using MacroEconometricModels, DataFrames, LinearAlgebra, Random
rng = Xoshiro(202606)

# Balanced three-country × two-sector MRIO table (USA, EUR, JPN × Goods, Services)
Z_3r = [
    18.0  8.0   4.0  2.0   3.0  1.0;
     6.0 14.0   2.0  3.0   1.0  2.0;
     3.0  2.0  16.0  7.0   4.0  2.0;
     1.0  2.0   5.0 12.0   2.0  3.0;
     2.0  1.0   3.0  2.0  15.0  6.0;
     1.0  1.0   2.0  2.0   4.0 11.0
]
Y_3r = [
    40.0  8.0  6.0;
    36.0  6.0  4.0;
     7.0 34.0  9.0;
     5.0 30.0  6.0;
     6.0  8.0 32.0;
     4.0  5.0 28.0
]
x_3r = vec(sum(Z_3r; dims=2)) .+ vec(sum(Y_3r; dims=2))
va_3r = reshape(x_3r .- vec(sum(Z_3r; dims=1)), 1, 6)
io_3r = IOData(Z_3r, Y_3r, va_3r;
               sectors=["USA_Goods", "USA_Services",
                        "EUR_Goods", "EUR_Services",
                        "JPN_Goods", "JPN_Services"],
               regions=["USA", "EUR", "JPN"],
               fd_cats=["USA_FD", "EUR_FD", "JPN_FD"],
               va_cats=["VA"], unit="Billion USD", year=2024,
               source="Calibrated 3-region MRIO")
add_extension!(io_3r, "CO2", [24.0 6.0 18.0 5.0 15.0 4.0];
               stressors=["CO2"], unit=["Mt"])
```

## Syntax

```julia
# Region-block indexing and inter-country flow blocks
idx = region_indices(io, region)
Zrs = region_block(io, r, s)

# Bilateral trade decomposition and total sectoral gross exports
bt  = bilateral_trade(io, exporter, importer; kind=:total)
Es  = gross_exports(io, region)

# Regional consumption-versus-production footprints and region extraction
rfp = io_footprint(io, name; by=:region)
exr = hypothetical_extraction(io, "EUR"; mode=:complete, region="EUR")

# Flow-conserving region and sector aggregation
agg = io_aggregate(io; region_map=nothing, sector_map=nothing)
```

## Quick Start

Inspect the summary metadata of the three-country, two-sector MRIO container:

```@example io_mrio_sys
report(io_3r)
```

Collapse `EUR` and `JPN` into a single Rest-of-World (`RoW`) region while conserving global gross output and attached satellite accounts:

```@example io_mrio_sys
io_2r = io_aggregate(io_3r; region_map=Dict("EUR" => "RoW", "JPN" => "RoW"))
report(io_2r)
```

Evaluate territorial (production-based) versus consumption-based CO2 accounts across all three regions:

```@example io_mrio_sys
rfp_3r = io_footprint(io_3r, "CO2"; by=:region)
report(rfp_3r)
```

## Model Specification

An MRIO table with ``G`` countries and ``N`` sectors per country stores ``n = G \cdot N`` producing industries in **region-major** order. When `size(Y, 2)` is divisible by ``G``, columns of the final-demand matrix ``Y`` are partitioned into ``G`` destination-region blocks of width ``n_{\text{fd}/r} = n_{\text{fd}} / G`` in the same region order [miller_blair_2009](@cite):

```math
\mathcal{I}_r = \bigl\{(r - 1)N + 1, \ldots, r N\bigr\}, \qquad \mathcal{J}_r = \bigl\{(r - 1)n_{\text{fd}/r} + 1, \ldots, r\, n_{\text{fd}/r}\bigr\}, \qquad Z^{rs} = Z_{\mathcal{I}_r, \mathcal{I}_s}
```

where:
- ``\mathcal{I}_r`` (`region_indices(io, r)`) indexes the ``N`` producing industries located in region ``r``,
- ``\mathcal{J}_r`` indexes the final-demand columns absorbed in destination region ``r``,
- ``Z^{rs} \in \mathbb{R}^{N \times N}`` (`region_block(io, r, s)`) records intermediate sales from industries in region ``r`` to using industries in region ``s``.

Bilateral gross exports ``E^{rs}`` from exporter ``r`` to importer ``s`` combine intermediate flows and destination-blocked final-goods shipments, and total gross exports ``E^{r*}`` sum across all foreign partners [koopman_wang_wei2014](@cite):

```math
Y^{r \to s} = Y_{\mathcal{I}_r, \mathcal{J}_s}, \qquad E^{rs} = Z^{rs}\mathbf{1}_N + Y^{r \to s}\mathbf{1}_{n_{\text{fd}/r}}, \qquad E^{r*} = \sum_{s \neq r} E^{rs}
```

where:
- ``Y^{r \to s}`` is the ``N \times n_{\text{fd}/r}`` block of final goods produced in region ``r`` and absorbed in region ``s``,
- ``E^{rs} \in \mathbb{R}^N`` is the sectoral vector of bilateral gross exports returned as `bilateral_trade(io, r, s).by_sector`,
- ``E^{r*} \in \mathbb{R}^N`` (`gross_exports(io, r)`) is total sectoral gross exports of region ``r`` to the rest of the world.

Flow-conserving aggregation `io_aggregate` maps regions via ``\pi_R : \{1, \ldots, G\} \to \{1, \ldots, G'\}`` and sector types via ``\pi_S : \{1, \ldots, N\} \to \{1, \ldots, N'\}`` by summing flow blocks directly—never averaging technical coefficients:

```math
Z'_{r's', i'j'} = \sum_{r \in \pi_R^{-1}(r')} \sum_{s \in \pi_R^{-1}(s')} \sum_{i \in \pi_S^{-1}(i')} \sum_{j \in \pi_S^{-1}(j')} Z^{rs}_{ij}
```

where:
- ``Z'_{r's', i'j'}`` is the aggregated intermediate flow between new region-sector pairs,
- ``Y'``, ``V'``, ``x'``, and every attached satellite extension ``(F', F'_Y)`` aggregate through the identical flow-summation operators, preserving global gross output, GDP, and environmental totals exactly.

## Empirical Usage

### Inter-Country Blocks and Bilateral Trade Flows

Extracting `region_block`, `bilateral_trade`, and `gross_exports` across partner pairs summarizes cross-border intermediate versus final trade structure:

```@example io_mrio_sys
bt_ue = bilateral_trade(io_3r, "USA", "EUR"; kind=:total)
bt_uj = bilateral_trade(io_3r, "USA", "JPN"; kind=:total)
bt_eu = bilateral_trade(io_3r, "EUR", "USA"; kind=:total)
DataFrame(Route = ["USA -> EUR", "USA -> JPN", "EUR -> USA"],
          Intermediate = [bt_ue.intermediate, bt_uj.intermediate, bt_eu.intermediate],
          Final = [bt_ue.final, bt_uj.final, bt_eu.final],
          Total = [bt_ue.total, bt_uj.total, bt_eu.total])
```

Inspecting `gross_exports` across all three economies confirms that goods exports exceed services exports across every producing region in the calibrated table:

```@example io_mrio_sys
DataFrame(Sector = ["Goods", "Services"],
          USA_Exports = gross_exports(io_3r, "USA"),
          EUR_Exports = gross_exports(io_3r, "EUR"),
          JPN_Exports = gross_exports(io_3r, "JPN"))
```

### Regional Hypothetical Extraction

Passing `region = "EUR"` to `hypothetical_extraction` removes the entire European production block (both `EUR_Goods` and `EUR_Services`) simultaneously, measuring direct European output loss plus cross-border spillovers to `USA` and `JPN`:

```@example io_mrio_sys
ex_eur = hypothetical_extraction(io_3r, "EUR"; mode=:complete, region="EUR")
report(ex_eur)
```

Because European industries purchase intermediates from both `USA` and `JPN` and supply intermediate goods into foreign final demand, extracting the entire `EUR` block triggers gross-output contraction exceeding Europe's own standalone production.

### Flow-Conserving Region and Sector Aggregation

Combining `region_map` and `sector_map` collapses an MRIO table along both dimensions in one pass while re-blocking destination final demand and re-verifying row and column accounting identities:

```@example io_mrio_sys
io_collapsed = io_aggregate(io_3r;
                            region_map=Dict("EUR" => "RoW", "JPN" => "RoW"),
                            sector_map=Dict("USA_Goods" => "Total",
                                            "USA_Services" => "Total"))
report(io_collapsed)
```

Aggregating `EUR` and `JPN` into `RoW` internalizes bilateral `EUR ↔ JPN` trade inside the domestic `RoW` block while conserving world gross output (`sum(io_collapsed.x) == sum(io_3r.x)`) and world `CO2` emissions identically.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `kind` | `Symbol` | `:total` | Bilateral trade scope in `bilateral_trade`: `:total`, `:intermediate`, or `:final`. |
| `by` | `Symbol` | `:sector` | Aggregation axis in `io_footprint`; pass `:region` for MRIO territorial-versus-consumption accounts. |
| `region_map` | `Union{AbstractDict,Nothing}` | `nothing` | Mapping `old_region => new_region` in `io_aggregate` (unmapped regions retain their names). |
| `sector_map` | `Union{AbstractDict,Nothing}` | `nothing` | Mapping `old_sector_type => new_sector_type` applied uniformly across all regions in `io_aggregate`. |

## Stored Results

| Result Type | Key Fields | Accessors |
|---|---|---|
| `IOData{T}` | `Z::Matrix{T}`, `Y::Matrix{T}`, `va::Matrix{T}`, `x::Vector{T}`, `sectors::Vector{String}`, `regions::Vector{String}`, `fd_cats::Vector{String}`, `va_cats::Vector{String}`, `extensions::Dict{String,IOExtension{T}}` | `report`, `nregions`, `nsectors`, `region_indices`, `region_block`, `Tables.jl`, `save_model` |
| `NamedTuple` (`bilateral_trade`) | `intermediate::T`, `final::T`, `total::T`, `by_sector::Vector{T}` | Direct field access |
| `RegionalFootprintResult{T}` | `production::Matrix{T}`, `consumption::Matrix{T}`, `stressors::Vector{String}`, `regions::Vector{String}`, `name::String` | `report`, `plot_result`, `Tables.jl`, `save_model` |

## Methodology

### Destination-Blocked Final Demand Convention

Multi-regional trade accounting requires knowing which country absorbs each final-demand delivery. Whenever `nregions(io) > 1` and `size(io.Y, 2)` is divisible by `nregions(io)`, all MRIO functions partition `Y` columns into `G` equal-width destination blocks matching `io.regions` order. If `Y` is unblocked (for instance, a single global final-demand column), MRIO routines treat each region's final demand as domestically absorbed so final-goods exports evaluate cleanly to zero without throwing errors while global output and footprint totals remain conserved.

### Error Diagnostics

- `region_indices`, `region_block`, `bilateral_trade`, `gross_exports`, and `io_aggregate` verify balanced block layout (`length(io.x) == nregions(io) * nsectors(io)`) and throw `ArgumentError` on unbalanced industry dimensions.
- Passing an unknown region name or an out-of-range integer index outside `1:nregions(io)` throws `ArgumentError` listing available regions.
- Passing an unsupported `kind` token outside `(:total, :intermediate, :final)` in `bilateral_trade` throws `ArgumentError`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Global Value Chain Decomposition](@ref gvc_decomposition), [Environmentally Extended Accounts](@ref environmental_accounts), [Official Input-Output Databases](@ref official_io_databases), [Leontief Demand-Driven Analysis](@ref leontief_demand), [Input-Output Analysis API](@ref api_io).
