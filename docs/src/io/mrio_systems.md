# [Multi-Regional Input-Output Systems](@id mrio_systems)

Multi-regional input-output (MRIO) tables extend column-oriented `IOData` containers across ``G`` countries and ``N`` sectors per country, unifying domestic supply chains and cross-border intermediate and final trade in a single balanced accounting matrix [miller_blair_2009](@cite). This page documents region-major block indexing (`region_indices`, `region_block`), bilateral trade and gross export extraction (`bilateral_trade`, `gross_exports`), regional hypothetical extraction, regional environmental footprints (`io_footprint(...; by=:region)`), and flow-conserving aggregation (`io_aggregate`) on the bundled five-region World Input-Output Database (WIOD) table (`:wiod_mrio`, 2009, CC-BY-4.0) [timmer_etal2015](@cite).

```@setup io_mrio_sys
using MacroEconometricModels, DataFrames, LinearAlgebra, Random
rng = Xoshiro(202606)

# Bundled 5-region × 6-sector empirical WIOD MRIO table (2009, Million USD, CC-BY-4.0)
mrio = load_example(:wiod_mrio)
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

Inspect the summary metadata of the five-region (`USA`, `CHN`, `EUR`, `JPN`, `ROW`), six-sector global MRIO table:

```@example io_mrio_sys
report(mrio)
```

Collapse `CHN` and `JPN` into an `EastAsia` block while conserving global gross output, value added, and attached satellite accounts:

```@example io_mrio_sys
mrio_4r = io_aggregate(mrio; region_map=Dict("CHN" => "EastAsia", "JPN" => "EastAsia"))
report(mrio_4r)
```

Evaluate territorial (production-based) versus consumption-based ``\mathrm{CO}_2`` accounts across all five regions:

```@example io_mrio_sys
rfp_wiod = io_footprint(mrio, "CO2"; by=:region)
report(rfp_wiod)
```

## Model Specification

An MRIO table with ``G`` countries and ``N`` sectors per country stores ``n = G \cdot N`` producing industries in **region-major** order. When final-demand columns carry destination region prefixes or partition evenly into ``G`` blocks of width ``n_{\text{fd}/r} = n_{\text{fd}} / G``, columns of the final-demand matrix ``Y`` are grouped by absorbing destination region in the same region order [miller_blair_2009](@cite):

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

Extracting `bilateral_trade` across major trans-Pacific, trans-Atlantic, and East Asian partner pairs separates final-goods consumer trade from intermediate supply-chain trade (values in Million USD):

```@example io_mrio_sys
routes = [("CHN", "USA"), ("USA", "EUR"), ("EUR", "USA"),
          ("JPN", "CHN"), ("USA", "CHN"), ("CHN", "EUR")]
bts = [bilateral_trade(mrio, e, m; kind=:total) for (e, m) in routes]
DataFrame(Route = ["$e -> $m" for (e, m) in routes],
          Intermediate = round.([b.intermediate for b in bts]; digits=1),
          Final = round.([b.final for b in bts]; digits=1),
          Total = round.([b.total for b in bts]; digits=1),
          Inter_Share = round.([b.intermediate / b.total for b in bts]; digits=3))
```

In 2009 WIOD flows, `CHN -> USA` shipments are weighted toward final goods (`59%` final), whereas `JPN -> CHN` (`73%` intermediate), `USA -> CHN` (`78%` intermediate), and `USA -> EUR` (`70%` intermediate) are predominantly intermediate inputs entering downstream production. Comparing `gross_exports` across all five economies highlights the concentration of merchandise trade in `Heavy_HiTech_Mfg`:

```@example io_mrio_sys
sec_types = ["Agriculture", "Mining_Utilities", "Light_Mfg",
             "Heavy_HiTech_Mfg", "Trade_Transport", "Finance_Services"]
DataFrame(Sector = sec_types,
          USA = round.(gross_exports(mrio, "USA"); digits=1),
          CHN = round.(gross_exports(mrio, "CHN"); digits=1),
          EUR = round.(gross_exports(mrio, "EUR"); digits=1),
          JPN = round.(gross_exports(mrio, "JPN"); digits=1),
          ROW = round.(gross_exports(mrio, "ROW"); digits=1))
```

Individual region blocks remain directly accessible for custom diagnostics via `region_indices(mrio, "CHN")` (`7:12`) and `region_block(mrio, "CHN", "USA")` (``6 \times 6`` inter-country matrix).

### Regional Hypothetical Extraction

Passing `region = "CHN"` or `region = "EUR"` to `hypothetical_extraction` removes an entire country's six-sector production block simultaneously, capturing both its direct gross output and indirect cross-border demand and supply spillovers:

```@example io_mrio_sys
ex_chn = hypothetical_extraction(mrio, "CHN"; mode=:complete, region="CHN")
report(ex_chn)
```

```@example io_mrio_sys
ex_eur = hypothetical_extraction(mrio, "EUR"; mode=:complete, region="EUR")
report(ex_eur)
```

Because `CHN` and `EUR` purchase foreign intermediates and supply inputs embedded in trading partners' final demand, complete extraction generates global output contractions exceeding each region's standalone gross output (`15.15` trillion USD for `CHN` and `30.65` trillion USD for `EUR`).

### Flow-Conserving Region and Sector Aggregation

Combining `region_map` and `sector_map` collapses `:wiod_mrio` into a compact four-region (`USA`, `EastAsia`, `EUR`, `ROW`), two-sector (`Goods`, `Services`) MRIO table while re-blocking destination final demand and re-verifying balance identities:

```@example io_mrio_sys
sec_map = Dict("Agriculture" => "Goods",
               "Mining_Utilities" => "Goods",
               "Light_Mfg" => "Goods",
               "Heavy_HiTech_Mfg" => "Goods",
               "Trade_Transport" => "Services",
               "Finance_Services" => "Services")
mrio_compact = io_aggregate(mrio;
                            region_map=Dict("CHN" => "EastAsia", "JPN" => "EastAsia"),
                            sector_map=sec_map)
report(mrio_compact)
```

Collapsing `CHN` and `JPN` into `EastAsia` internalizes bilateral `CHN ↔ JPN` trade inside the domestic `EastAsia` block while conserving world gross output (`114.16` trillion USD) and global ``\mathrm{CO}_2`` emissions (`24,870.21` Mt) exactly. Note in the Quick Start footprint table that `CHN` and `ROW` are net exporters of embodied ``\mathrm{CO}_2`` (production exceeds consumption), whereas `USA`, `EUR`, and `JPN` are net importers.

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
| `RegionalFootprintResult{T}` | `production::Matrix{T}`, `consumption::Matrix{T}`, `stressors::Vector{String}`, `regions::Vector{String}`, `name::String` | `report`, `plot_result`, `save_model` |

## Methodology

### Destination-Blocked Final Demand Convention

Multi-regional trade accounting requires knowing which country absorbs each final-demand delivery. Whenever `nregions(io) > 1`, MRIO routines first match destination labels prefixed or suffixed by region codes (such as `USA_Consumption`, `USA_Government`, `USA_Investment` in `:wiod_mrio`) and otherwise fall back to equal-width positional blocking when `size(io.Y, 2)` is divisible by `nregions(io)`. If `Y` is unblocked (for instance, a single global final-demand column), MRIO routines treat each region's final demand as domestically absorbed so final-goods exports evaluate cleanly to zero while global output and footprint totals remain conserved.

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
