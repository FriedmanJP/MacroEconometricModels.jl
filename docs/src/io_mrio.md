# [Multi-Regional Input-Output & GVC Accounting](@id io_mrio)

Multi-regional input-output (MRIO) tables extend column-oriented `IOData` containers across ``G`` countries and ``N`` sectors per country, enabling exact inter-country trade accounting and global value chain (GVC) measurement from a single global Leontief inverse. This page covers region-block accessors (`region_indices`, `region_block`, `bilateral_trade`, `gross_exports`), Hummels–Ishii–Yi vertical specialization (`vertical_specialization`), Koopman–Wang–Wei nine-term gross-export decomposition (`export_decomposition`), regional production-versus-consumption environmental footprints (`io_footprint(...; by=:region)`), and flow-conserving region/sector aggregation (`io_aggregate`).

```@setup io_mrio
using MacroEconometricModels, LinearAlgebra, Random
rng = Xoshiro(202602)

# KWW (2014) Section 2.4 Example 1: 2 countries × 1 sector
Z_kww = [50.0 50.0; 0.0 0.0]
Y_kww = [30.0 20.0; 50.0 0.0]
va_kww = reshape([100.0, 0.0], 1, 2)
io_kww = IOData(Z_kww, Y_kww, va_kww;
                sectors=["A_goods", "B_goods"], regions=["A", "B"],
                fd_cats=["A_fd", "B_fd"], va_cats=["VA"])
add_extension!(io_kww, "CO2", [10.0 0.0]; stressors=["CO2"], unit=["kt"])

# Three-country × two-sector balanced MRIO (demonstrates third-country GVC routes)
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
               sectors=["USA_Goods", "USA_Services", "EUR_Goods", "EUR_Services",
                        "JPN_Goods", "JPN_Services"],
               regions=["USA", "EUR", "JPN"],
               fd_cats=["USA_FD", "EUR_FD", "JPN_FD"],
               va_cats=["VA"], unit="Billion USD")
add_extension!(io_3r, "CO2", [24.0 6.0 18.0 5.0 15.0 4.0];
               stressors=["CO2"], unit=["Mt"])
```

## Syntax

```julia
# Region indexing, inter-country blocks, and gross bilateral trade
idx = region_indices(io, region)
Zrs = region_block(io, r, s)
bt  = bilateral_trade(io, exporter, importer; kind=:total)
Es  = gross_exports(io, region)

# GVC participation and Koopman-Wang-Wei gross-export decomposition
vs  = vertical_specialization(io, region=nothing)
ed  = export_decomposition(io, region=nothing)

# Regional consumption footprints and flow-conserving aggregation
rfp = io_footprint(io, name; by=:region)
agg = io_aggregate(io; region_map=nothing, sector_map=nothing)
```

## Quick Start

Decompose Country A's gross exports in the canonical two-country Koopman–Wang–Wei benchmark into domestic value added (`DVA`), returned domestic value added (`RDV`), foreign value added (`FVA`), and pure double counting (`PDC`):

```@example io_mrio
ed_A = export_decomposition(io_kww, "A")
report(ed_A)
```

Measure Country B's vertical specialization (import content of exports):

```@example io_mrio
vs_B = vertical_specialization(io_kww, "B")
report(vs_B)
```

Compare territorial (production-based) and consumption-based carbon accounts across regions:

```@example io_mrio
rfp_kww = io_footprint(io_kww, "CO2"; by=:region)
report(rfp_kww)
```

## Specification & Usage

### Region-Major Block Layout and Bilateral Trade

An MRIO `IOData` table with ``G`` regions and ``N`` sectors per region stores ``n = G \cdot N`` industries in **region-major** order. When `size(Y, 2)` is divisible by ``G``, final-demand columns are likewise partitioned into ``G`` destination-region blocks of width ``n_{\text{fd}/r} = n_{\text{fd}} / G``:

```math
\mathcal{I}_r = \bigl\{(r - 1)N + 1, \ldots, r N\bigr\}, \qquad \mathcal{J}_r = \bigl\{(r - 1)n_{\text{fd}/r} + 1, \ldots, r\, n_{\text{fd}/r}\bigr\}, \qquad E^{rs} = Z^{rs}\mathbf{1} + Y^{r \to s}\mathbf{1}
```

where:
- ``\mathcal{I}_r`` (`region_indices(io, r)`) is the industry index block of producing region ``r``,
- ``\mathcal{J}_r`` is the destination final-demand column block for region ``r``,
- ``Z^{rs} = Z_{\mathcal{I}_r, \mathcal{I}_s}`` (`region_block(io, r, s)`) is the ``N \times N`` matrix of intermediate exports from ``r`` to ``s``,
- ``Y^{r \to s} = Y_{\mathcal{I}_r, \mathcal{J}_s}`` holds final goods produced in ``r`` and absorbed in ``s``, and ``E^{rs}`` is the ``N``-vector of sectoral bilateral gross exports (`bilateral_trade`).

```@example io_mrio
bt_ue = bilateral_trade(io_3r, "USA", "EUR"; kind=:total)
bt_ue_int = bilateral_trade(io_3r, "USA", "EUR"; kind=:intermediate)
(usa_idx = region_indices(io_3r, "USA"),
 Z_usa_eur = region_block(io_3r, "USA", "EUR"),
 bilateral_total = (bt_ue.intermediate, bt_ue.final, bt_ue.total),
 inter_only = bt_ue_int.total,
 usa_gross_exports = gross_exports(io_3r, "USA"))
```

`gross_exports(io_3r, "USA")` sums sectoral intermediate and final exports across all foreign partners (`EUR` and `JPN`), separating Goods (`24.0`) from Services (`18.0`).

### Vertical Specialization and GVC Participation

Hummels, Ishii & Yi [hummels_ishii_yi2001](@cite) define **vertical specialization** (``\mathrm{VS}``) as the imported intermediate content embodied in a country's exports. In a multi-country MRIO system, Koopman, Wang & Wei [koopman_wang_wei2014](@cite) generalize backward (``\mathrm{VS}_s``) and forward (``\mathrm{VS1}_s``) GVC participation using the full global Leontief inverse ``B = (I - A)^{-1}``:

```math
\mathrm{VS}_s = \sum_{t \neq s} V_t B_{ts} E^{s*}, \qquad \mathrm{DC}_s = \mathbf{1}'E^{s*} - \mathrm{VS}_s, \qquad \mathrm{VS1}_s = V_s \sum_{r \neq s} B_{sr} E^{r*}
```

where:
- ``V_t`` is the ``1 \times N`` row vector of direct value-added coefficients ``v_j = (\sum_f V_{fj}) / x_j`` in region ``t``,
- ``B_{ts}`` is the ``N \times N`` submatrix of the global Leontief inverse ``B = (I - A)^{-1}`` tracing inputs from region ``t`` per unit output of region ``s``,
- ``E^{s*} = \sum_{r \neq s} E^{sr}`` is the ``N``-vector of total gross exports of region ``s``,
- ``\mathrm{VS}_s`` measures backward GVC linkages (foreign content in ``s``'s exports) while ``\mathrm{VS1}_s`` measures forward linkages (``s``'s domestic intermediates embodied in foreign countries' exports).

```@example io_mrio
vs_usa = vertical_specialization(io_3r, "USA")
vs_jpn = vertical_specialization(io_3r, "JPN")
report(vs_usa)
```

```@example io_mrio
(usa_vs_share = round(vs_usa.vs_share; digits=4),
 usa_vs1_share = round(vs_usa.vs1 / vs_usa.gross_exports; digits=4),
 jpn_vs_share = round(vs_jpn.vs_share; digits=4),
 jpn_vs1_share = round(vs_jpn.vs1 / vs_jpn.gross_exports; digits=4))
```

Higher `vs_share` indicates stronger downstream assembly reliance on imported intermediates, whereas a higher forward ratio `vs1 / gross_exports` signals an upstream supplier of intermediates embedded in third-country exports.

### Koopman–Wang–Wei Gross Export Decomposition

`export_decomposition` implements the exact nine-term Koopman–Wang–Wei decomposition [koopman_wang_wei2014](@cite) (eq. 36) of region ``s``'s gross exports into four exhaustive value-added aggregates plus the Johnson–Noguera value-added-to-gross-exports ratio (`vax_ratio`):

```math
\mathbf{1}' E^{s*} = \underbrace{(T_1 + T_2 + T_3)}_{\mathrm{DVA}_s} + \underbrace{(T_4 + T_5)}_{\mathrm{RDV}_s} + \underbrace{(T_7 + T_8)}_{\mathrm{FVA}_s} + \underbrace{(T_6 + T_9)}_{\mathrm{PDC}_s}, \qquad \mathrm{VAX}_s = \frac{\mathrm{DVA}_s}{\mathbf{1}' E^{s*}}
```

where:
- ``\mathrm{DVA}_s`` is domestic value added ultimately absorbed abroad via direct final exports (``T_1``), partner-absorbed intermediates (``T_2``), and third-country re-exports (``T_3``),
- ``\mathrm{RDV}_s`` is domestic value added exported and returned home for domestic absorption in final (``T_4``) or intermediate (``T_5``) imports,
- ``\mathrm{FVA}_s`` is foreign value added embodied in ``s``'s final (``T_7``) and intermediate (``T_8``) exports,
- ``\mathrm{PDC}_s`` is pure double counting from two-way cross-border intermediate trade in domestic (``T_6``) and foreign (``T_9``) content.

```@example io_mrio
ed_usa = export_decomposition(io_3r, "USA")
report(ed_usa)
```

![Koopman-Wang-Wei gross export decomposition in the two-country benchmark](assets/plots/io_kww_decomp.svg)
![Koopman-Wang-Wei gross export decomposition in the two-country benchmark (dark)](assets/plots/io_kww_decomp_dark.svg)

```@example io_mrio
(adding_up_err = abs(ed_usa.dva + ed_usa.rdv + ed_usa.fva + ed_usa.pdc - ed_usa.gross_exports),
 third_country_T3 = round(ed_usa.terms[3]; digits=4),
 by_sector_DVA = round.(ed_usa.by_sector[:, 1]; digits=3))
```

In the three-country economy, third-country re-exports (`terms[3]`) are strictly positive and all four aggregates sum to gross exports to machine precision; `by_sector` further breaks `(DVA, RDV, FVA, PDC)` down across the `N` exporting sector types of the region.

### Regional Consumption Footprints and Table Aggregation

In an MRIO table with attached satellite accounts (`add_extension!`), `io_footprint(io, name; by=:region)` contrasts territorial (production-based) stressors emitted inside region ``r`` against consumption-based footprints triggered worldwide by final demand absorbed in region ``r``:

```math
\Phi^{\text{prod}}_r = F_{\cdot, \mathcal{I}_r}\mathbf{1}, \qquad \Phi^{\text{cons}}_r = M \, y^{\cdot r} + F_{Y, \cdot, \mathcal{J}_r}\mathbf{1}, \qquad \sum_{r=1}^{G} \Phi^{\text{prod}}_r + F_Y\mathbf{1} = \sum_{r=1}^{G} \Phi^{\text{cons}}_r
```

where:
- ``F_{\cdot, \mathcal{I}_r}`` holds direct stressor flows of industries located in region ``r``,
- ``M = S (I - A)^{-1}`` is the global stressor multiplier matrix (`emission_multipliers`),
- ``y^{\cdot r} = Y_{\cdot, \mathcal{J}_r}\mathbf{1}`` stacks final goods from every producing region absorbed in destination region ``r``.

`io_aggregate` collapses regions (`region_map`) and/or sector types (`sector_map`) by summing flows across blocks — never averaging coefficients — while propagating all satellite extensions (`F`, `F_Y`) and re-verifying accounting identities:

```@example io_mrio
rfp_3r = io_footprint(io_3r, "CO2"; by=:region)
io_2r  = io_aggregate(io_3r; region_map=Dict("EUR" => "RoW", "JPN" => "RoW"))
report(rfp_3r)
```

```@example io_mrio
(global_prod = round(sum(rfp_3r.production); digits=4),
 global_cons = round(sum(rfp_3r.consumption); digits=4),
 agg_regions = io_2r.regions,
 output_conserved = isapprox(sum(io_2r.x), sum(io_3r.x); atol=1e-12))
```

Global production-based and consumption-based CO2 totals match identically (`72.0 Mt`), while aggregating `EUR` and `JPN` into `RoW` internalizes intra-`RoW` trade into domestic intermediate flows without altering global gross output.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `kind` | `Symbol` | `:total` | Bilateral flow scope in `bilateral_trade`: `:total`, `:intermediate`, or `:final`. |
| `by` | `Symbol` | `:sector` | Footprint aggregation axis in `io_footprint`; pass `:region` for MRIO production-vs-consumption accounts. |
| `region_map` | `Union{AbstractDict,Nothing}` | `nothing` | Mapping `old_region => new_region` in `io_aggregate` (unmapped regions retain their names). |
| `sector_map` | `Union{AbstractDict,Nothing}` | `nothing` | Mapping `old_sector_type => new_sector_type` applied uniformly across all regions in `io_aggregate`. |

## Stored Results

| Result Type | Key Fields | Accessors / Verbs |
|---|---|---|
| `VerticalSpecialization{T}` | `vs`, `vs_share`, `vs1`, `domestic_content`, `dc_share`, `gross_exports`, `region`, `by_sector` | `report`, `plot_result`, `save_model` |
| `ExportDecomposition{T}` | `dva`, `rdv`, `fva`, `pdc`, `gross_exports`, `vax_ratio`, `region`, `terms`, `by_sector`, `sectors` | `report`, `plot_result`, `save_model` |
| `RegionalFootprintResult{T}` | `production`, `consumption`, `stressors`, `regions`, `name` | `report`, `plot_result`, `Tables.jl`, `save_model` |
| `NamedTuple` (`bilateral_trade`) | `intermediate`, `final`, `total`, `by_sector` | Field access |
| `IOData{T}` (`io_aggregate`) | `Z`, `Y`, `va`, `x`, `sectors`, `regions`, `fd_cats`, `va_cats`, `extensions`, `meta` | `report`, `nsectors`, `nregions`, `region_block`, `Tables.jl`, `save_model` |

## Methods & Formulas

- **Exact nine-term KWW (2014) identity**: Writing local Leontief inverses ``L_{ss} = (I - A_{ss})^{-1}`` and ``L_{rr} = (I - A_{rr})^{-1}`` alongside global blocks ``B_{sr}``, `export_decomposition` evaluates all nine terms of equation (36) in [koopman_wang_wei2014](@cite):
  - **DVA**: ``T_1 = \sum_{r\neq s} V_s B_{ss} Y^{sr}``, ``T_2 = \sum_{r\neq s} V_s B_{sr} Y^{rr}``, ``T_3 = \sum_{r\neq s}\sum_{t\neq s,r} V_s B_{sr} Y^{rt}``.
  - **RDV**: ``T_4 = \sum_{r\neq s} V_s B_{sr} Y^{rs}``, ``T_5 = \sum_{r\neq s} V_s B_{sr} A_{rs} L_{ss} Y^{ss}``.
  - **FVA**: ``T_7 = \sum_{t\neq s}\sum_{r\neq s} V_t B_{ts} Y^{sr}``, ``T_8 = \sum_{t\neq s}\sum_{r\neq s} V_t B_{ts} A_{sr} L_{rr} Y^{rr}``.
  - **PDC**: ``T_6 = \sum_{r\neq s} V_s B_{sr} A_{rs} L_{ss} E^{s*}`` (domestic), ``T_9 = \sum_{t\neq s}\sum_{r\neq s} V_t B_{ts} A_{sr} L_{rr} E^{r*}`` (foreign).
- **Multilateral vs. bilateral GVC accounting**: `export_decomposition` implements the multilateral KWW decomposition of aggregate exports ``E^{s*}`` (where ``T_1 \dots T_9`` sum to total gross exports across all partners). When tracing double-counting at the **bilateral** export-flow level ``E^{sr}`` under source-based or sink-based criteria [borin_mancini2023](@cite), `region_block`, `leontief_inverse`, and `bilateral_trade` expose the exact sub-blocks ``A_{sr}``, ``B_{sr}``, and ``Y^{r \to s}`` needed to build partner-specific extraction matrices ``A^{\not r}`` without re-indexing the underlying `IOData` table.
- **Destination-blocked final demand**: Final-goods export routes (``T_1``, ``T_3``, ``T_4``, ``T_7``) and destination-specific consumption footprints require ``n_{\text{fd}}`` to be a multiple of ``G``. When `Y` is unblocked, all final demand is treated as domestic to its producing region, so final-goods export terms evaluate cleanly to zero while global footprint totals remain conserved.
- **Typed error diagnostics**: Passing an unbalanced MRIO table (`length(x) != nregions(io) * nsectors(io)`), omitting `region` on a multi-region table in `vertical_specialization` or `export_decomposition`, supplying an unknown region name or out-of-range integer index, or passing an unsupported `kind` / `by` token throws an `ArgumentError`.

## References

- Borin, A., & Mancini, M. (2023): [borin_mancini2023](@cite)
- Hummels, D., Ishii, J., & Yi, K.-M. (2001): [hummels_ishii_yi2001](@cite)
- Koopman, R., Wang, Z., & Wei, S.-J. (2014): [koopman_wang_wei2014](@cite)
- Leontief, W. W. (1936): [leontief1936](@cite)
- Miller, R. E., & Blair, P. D. (2009): [miller_blair_2009](@cite)

**See also:** [Classical, Regional & Environmental Input-Output](@ref io_classical_env), [Production Networks & Nonlinear Aggregation](@ref io_baqaee_farhi), [Official IO Data Parsers & Balancing](@ref io_data), [Data Containers](@ref data_containers), [API Reference](@ref api_page).
