# [Global Value Chain Decomposition](@id gvc_decomposition)

Global value chain (GVC) accounting traces value added across multi-stage international production networks, separating domestic value added ultimately absorbed abroad from foreign intermediate content and cross-border double counting [hummels_ishii_yi2001](@cite), [koopman_wang_wei2014](@cite). This page documents vertical specialization (`vertical_specialization`, `VerticalSpecialization`) and the exact nine-term Koopman–Wang–Wei gross-export decomposition (`export_decomposition`, `ExportDecomposition`) applied to the bundled five-region WIOD 2009 global MRIO table (`:wiod_mrio`, CC-BY-4.0) [timmer_etal2015](@cite).

```@setup io_gvc
using MacroEconometricModels, DataFrames, LinearAlgebra, Random
rng = Xoshiro(202607)

# Bundled 5-region (USA, CHN, EUR, JPN, ROW) × 6-sector WIOD 2009 MRIO table
mrio = load_example(:wiod_mrio)
```

## Syntax

```julia
# Backward and forward GVC participation (HIY / KWW vertical specialization)
vs = vertical_specialization(io, region=nothing)

# Exact nine-term Koopman-Wang-Wei (2014) gross-export decomposition
ed = export_decomposition(io, region=nothing)
```

## Quick Start

Decompose China's gross exports (`CHN`) into domestic value added (`DVA`), returned domestic value added (`RDV`), foreign value added (`FVA`), and pure double counting (`PDC`):

```@example io_gvc
ed_chn = export_decomposition(mrio, "CHN")
report(ed_chn)
```

Measure China's vertical specialization (foreign intermediate content embodied in its gross exports):

```@example io_gvc
vs_chn = vertical_specialization(mrio, "CHN")
report(vs_chn)
```

Compute the corresponding nine-term decomposition for the United States (`USA`):

```@example io_gvc
ed_usa = export_decomposition(mrio, "USA")
report(ed_usa)
```

## Model Specification

Let ``B = (I - A)^{-1}`` denote the global Leontief inverse of a ``G``-country, ``N``-sector MRIO table, partitioned into ``N \times N`` blocks ``B_{sr}``, and let ``V_s`` denote the ``1 \times N`` vector of direct value-added coefficients ``v_j = (\sum_f V_{fj}) / x_j`` for industries in region ``s``. Generalizing [hummels_ishii_yi2001](@citet) to a multi-country feedback system, [koopman_wang_wei2014](@citet) define backward vertical specialization (``\mathrm{VS}_s``), domestic content (``\mathrm{DC}_s``), and forward GVC participation (``\mathrm{VS1}_s``) as:

```math
\mathrm{VS}_s = \sum_{t \neq s} V_t B_{ts} E^{s*}, \qquad \mathrm{DC}_s = \mathbf{1}' E^{s*} - \mathrm{VS}_s, \qquad \mathrm{VS1}_s = V_s \sum_{r \neq s} B_{sr} E^{r*}
```

where:
- ``E^{s*} = \sum_{r \neq s} (Z^{sr}\mathbf{1} + Y^{s \to r}\mathbf{1})`` is the ``N``-vector of total gross exports of region ``s``,
- ``\mathrm{VS}_s`` (`vs`) measures foreign value added plus foreign pure double counting embodied in region ``s``'s exports (backward GVC linkage),
- ``\mathrm{VS1}_s`` (`vs1`) measures region ``s``'s domestic value added embodied in trading partners' gross exports (forward GVC linkage),
- ``\mathrm{VS}_s / (\mathbf{1}' E^{s*})`` (`vs_share`) and ``\mathrm{DC}_s / (\mathbf{1}' E^{s*})`` (`dc_share`) express foreign and domestic content as shares of gross exports.

`export_decomposition` partitions total gross exports ``\mathbf{1}' E^{s*}`` exhaustively into the nine terms of equation (36) in [koopman_wang_wei2014](@citet), grouped into four economic aggregates plus the value-added-to-gross-exports ratio (`vax_ratio`):

```math
\mathbf{1}' E^{s*} = \underbrace{(T_1 + T_2 + T_3)}_{\mathrm{DVA}_s} + \underbrace{(T_4 + T_5)}_{\mathrm{RDV}_s} + \underbrace{(T_7 + T_8)}_{\mathrm{FVA}_s} + \underbrace{(T_6 + T_9)}_{\mathrm{PDC}_s}, \qquad \mathrm{VAX}_s = \frac{\mathrm{DVA}_s}{\mathbf{1}' E^{s*}}
```

where:
- ``\mathrm{DVA}_s = T_1 + T_2 + T_3`` is domestic value added absorbed abroad via direct final exports (``T_1``), direct importer-absorbed intermediates (``T_2``), and third-country re-exports (``T_3``),
- ``\mathrm{RDV}_s = T_4 + T_5`` is domestic value added exported and returned home for domestic absorption in final (``T_4``) or intermediate (``T_5``) imports,
- ``\mathrm{FVA}_s = T_7 + T_8`` is foreign value added embodied in final (``T_7``) and intermediate (``T_8``) exports,
- ``\mathrm{PDC}_s = T_6 + T_9`` is pure double counting arising from two-way cross-border trade in domestic (``T_6``) and foreign (``T_9``) intermediates.

## Empirical Usage

### Backward and Forward GVC Participation

Evaluating `vertical_specialization` across all five regions (`USA`, `CHN`, `EUR`, `JPN`, `ROW`) contrasts downstream assembly hubs (high `VS_Share`) against upstream component suppliers (high `VS1_Share`):

```@example io_gvc
regs = ["USA", "CHN", "EUR", "JPN", "ROW"]
vs_all = [vertical_specialization(mrio, r) for r in regs]
report(vs_all[1])
```

```@example io_gvc
DataFrame(Region = regs,
          Gross_Exports = round.([v.gross_exports for v in vs_all]; digits=1),
          VS_Share = round.([v.vs_share for v in vs_all]; digits=4),
          VS1_Share = round.([v.vs1 / v.gross_exports for v in vs_all]; digits=4),
          DC_Share = round.([v.dc_share for v in vs_all]; digits=4))
```

China records the highest backward participation (`VS_Share = 18.6%`) and lowest forward participation (`VS1_Share = 10.0%`), reflecting its downstream processing role in 2009 global supply chains. Japan shows the opposite profile (`VS1_Share = 16.4%`), supplying precision intermediates embodied in trading partners' exports.

### Nine-Term Koopman–Wang–Wei Breakdown

Comparing `export_decomposition` across all five regions summarizes how domestic content, returned value added, foreign content, and double counting vary across major trading blocs (Million USD):

```@example io_gvc
ed_all = [export_decomposition(mrio, r) for r in regs]
DataFrame(Region = regs,
          DVA = round.([e.dva for e in ed_all]; digits=1),
          RDV = round.([e.rdv for e in ed_all]; digits=1),
          FVA = round.([e.fva for e in ed_all]; digits=1),
          PDC = round.([e.pdc for e in ed_all]; digits=1),
          VAX_Ratio = round.([e.vax_ratio for e in ed_all]; digits=4))
```

![Illustrative two-country Koopman-Wang-Wei gross export decomposition schematic](../assets/plots/io_kww_decomp.svg)
![Illustrative two-country Koopman-Wang-Wei gross export decomposition schematic (dark)](../assets/plots/io_kww_decomp_dark.svg)

Inspecting all nine individual terms side by side for `USA` and `CHN` shows strictly positive values across every route, including third-country re-exports (``T_3``) and both domestic and foreign double counting (``T_6``, ``T_9``):

```@example io_gvc
DataFrame(Term = ["T$k" for k in 1:9],
          Aggregate = ["DVA", "DVA", "DVA", "RDV", "RDV", "PDC", "FVA", "FVA", "PDC"],
          USA = round.(ed_usa.terms; digits=1),
          CHN = round.(ed_chn.terms; digits=1))
```

China's exports concentrate in direct final shipments (``T_1 = 532.1`` billion USD exceeds ``T_2 = 485.6`` billion USD) and carry higher foreign value added in final exports (``T_7 = 120.1`` billion USD), pushing its VAX ratio (`0.798`) below the United States (`0.830`). By contrast, US intermediate exports absorbed directly by partners (``T_2 = 746.1`` billion USD) are more than twice direct final exports, and US returned domestic value added (`49.6` billion USD) nearly triples China's (`16.9` billion USD).

### Sectoral Export Attribution

`ExportDecomposition.by_sector` disaggregates `(DVA, RDV, FVA, PDC)` across the six ISIC sector groups so that each row sums identically to that sector's gross exports:

```@example io_gvc
DataFrame(Sector = ed_chn.sectors,
          DVA = round.(ed_chn.by_sector[:, 1]; digits=1),
          RDV = round.(ed_chn.by_sector[:, 2]; digits=1),
          FVA = round.(ed_chn.by_sector[:, 3]; digits=1),
          PDC = round.(ed_chn.by_sector[:, 4]; digits=1))
```

In China, `Heavy_HiTech_Mfg` and `Light_Mfg` together generate `84.5%` of gross exports and absorb the vast majority of embodied foreign value added (`FVA`) and double-counted cross-border intermediates (`PDC`).

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `region` (positional) | `Union{AbstractString,Integer,Nothing}` | `nothing` | Target exporting region name or 1-based index (optional only on single-region tables; required when `nregions(io) > 1`). |

## Stored Results

| Result Type | Key Fields | Accessors |
|---|---|---|
| `VerticalSpecialization{T}` | `vs::T`, `vs_share::T`, `vs1::T`, `domestic_content::T`, `dc_share::T`, `gross_exports::T`, `region::String`, `by_sector::Vector{T}` | `report`, `plot_result`, `save_model` |
| `ExportDecomposition{T}` | `dva::T`, `rdv::T`, `fva::T`, `pdc::T`, `gross_exports::T`, `vax_ratio::T`, `region::String`, `terms::Vector{T}`, `by_sector::Matrix{T}`, `sectors::Vector{String}` | `report`, `plot_result`, `save_model` |

## Methodology

### Exact Nine-Term KWW Algebra and Bilateral Extensions

Writing local domestic Leontief inverses ``L_{ss} = (I - A_{ss})^{-1}`` and ``L_{rr} = (I - A_{rr})^{-1}`` alongside global inverse sub-blocks ``B_{sr}``, `export_decomposition` evaluates all nine closed-form terms of equation (36) in [koopman_wang_wei2014](@citet):

- **Domestic value added absorbed abroad (`DVA`)**: ``T_1 = \sum_{r \neq s} V_s B_{ss} Y^{sr}``, ``T_2 = \sum_{r \neq s} V_s B_{sr} Y^{rr}``, ``T_3 = \sum_{r \neq s} \sum_{t \neq s, r} V_s B_{sr} Y^{rt}``.
- **Returned domestic value added (`RDV`)**: ``T_4 = \sum_{r \neq s} V_s B_{sr} Y^{rs}``, ``T_5 = \sum_{r \neq s} V_s B_{sr} A_{rs} L_{ss} Y^{ss}``.
- **Foreign value added (`FVA`)**: ``T_7 = \sum_{t \neq s} \sum_{r \neq s} V_t B_{ts} Y^{sr}``, ``T_8 = \sum_{t \neq s} \sum_{r \neq s} V_t B_{ts} A_{sr} L_{rr} Y^{rr}``.
- **Pure double counting (`PDC`)**: ``T_6 = \sum_{r \neq s} V_s B_{sr} A_{rs} L_{ss} E^{s*}`` (domestic) and ``T_9 = \sum_{t \neq s} \sum_{r \neq s} V_t B_{ts} A_{sr} L_{rr} E^{r*}`` (foreign).

Because `export_decomposition` is a multilateral decomposition of aggregate exports ``E^{s*}``, the nine terms sum to total gross exports to machine precision. For bilateral export-flow decompositions at the partner level ``E^{sr}`` under source-based or sink-based criteria [borin_mancini2023](@cite), `region_block`, `leontief_inverse`, and `bilateral_trade` expose the exact sub-blocks ``A_{sr}``, ``B_{sr}``, and ``Y^{r \to s}`` needed to construct partner-specific extraction matrices directly without re-indexing `IOData`.

### Error Diagnostics

- Calling `vertical_specialization` or `export_decomposition` with `region = nothing` on a multi-region table (`nregions(io) > 1`) throws `ArgumentError`.
- Supplying an unknown region label or out-of-range integer index throws `ArgumentError` listing valid regions.
- Passing an `IOData` table whose total industry count does not satisfy `length(io.x) == nregions(io) * nsectors(io)` throws `ArgumentError`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Multi-Regional Input-Output Systems](@ref mrio_systems), [Official Input-Output Databases](@ref official_io_databases), [Environmentally Extended Accounts](@ref environmental_accounts), [Input-Output Analysis API](@ref api_io).
