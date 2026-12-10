# [Global Value Chain Decomposition](@id gvc_decomposition)

Global value chain (GVC) accounting traces value added across multi-stage international production networks, separating domestic value added ultimately absorbed abroad from foreign intermediate content and cross-border double counting [hummels_ishii_yi2001](@cite), [koopman_wang_wei2014](@cite). This page documents vertical specialization (`vertical_specialization`, `VerticalSpecialization`) and the exact nine-term Koopman–Wang–Wei gross-export decomposition (`export_decomposition`, `ExportDecomposition`).

```@setup io_gvc
using MacroEconometricModels, DataFrames, LinearAlgebra, Random
rng = Xoshiro(202607)

# Koopman-Wang-Wei (2014) Section 2.4 benchmark: two countries × one sector
Z_kww = [50.0 50.0;
          0.0  0.0]
Y_kww = [30.0 20.0;
         50.0  0.0]
va_kww = reshape([100.0, 0.0], 1, 2)
io_kww = IOData(Z_kww, Y_kww, va_kww;
                sectors=["A_goods", "B_goods"], regions=["A", "B"],
                fd_cats=["A_fd", "B_fd"], va_cats=["VA"],
                unit="Billion USD")

# Three-country × two-sector MRIO exhibiting third-country re-exports (T3 > 0)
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
               va_cats=["VA"], unit="Billion USD")
```

## Syntax

```julia
# Backward and forward GVC participation (HIY / KWW vertical specialization)
vs = vertical_specialization(io, region=nothing)

# Exact nine-term Koopman-Wang-Wei (2014) gross-export decomposition
ed = export_decomposition(io, region=nothing)
```

## Quick Start

Decompose Country A's gross exports in the canonical two-country Koopman–Wang–Wei benchmark into domestic value added (`DVA`), returned domestic value added (`RDV`), foreign value added (`FVA`), and pure double counting (`PDC`):

```@example io_gvc
ed_A = export_decomposition(io_kww, "A")
report(ed_A)
```

Measure Country B's vertical specialization (foreign intermediate content embodied in its exports):

```@example io_gvc
vs_B = vertical_specialization(io_kww, "B")
report(vs_B)
```

Compute the full nine-term decomposition for `USA` in the three-country MRIO economy:

```@example io_gvc
ed_usa = export_decomposition(io_3r, "USA")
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

`export_decomposition` partitions total gross exports ``\mathbf{1}' E^{s*}`` exhaustively into the nine terms of equation (36) in [koopman_wang_wei2014](@citet), grouped into four economic aggregates plus the Johnson–Noguera value-added-to-gross-exports ratio (`vax_ratio`):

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

Comparing `vertical_specialization` across `USA`, `EUR`, and `JPN` in `io_3r` contrasts upstream intermediate suppliers (`vs1 / gross_exports`) against downstream assembly hubs (`vs_share`):

```@example io_gvc
vs_usa = vertical_specialization(io_3r, "USA")
vs_eur = vertical_specialization(io_3r, "EUR")
vs_jpn = vertical_specialization(io_3r, "JPN")
report(vs_usa)
```

```@example io_gvc
DataFrame(Region = ["USA", "EUR", "JPN"],
          Gross_Exports = round.([vs_usa.gross_exports, vs_eur.gross_exports, vs_jpn.gross_exports]; digits=2),
          VS_Share = round.([vs_usa.vs_share, vs_eur.vs_share, vs_jpn.vs_share]; digits=4),
          VS1_Share = round.([vs_usa.vs1 / vs_usa.gross_exports,
                              vs_eur.vs1 / vs_eur.gross_exports,
                              vs_jpn.vs1 / vs_jpn.gross_exports]; digits=4))
```

A higher `VS_Share` reflects heavier reliance on imported intermediates per dollar of exports, whereas a higher `VS1_Share` indicates an upstream supplier whose intermediates are further processed and re-exported by trading partners.

### Nine-Term Koopman–Wang–Wei Breakdown

In the two-country benchmark `io_kww`, Country A exports `50` in intermediates to Country B (which re-exports them as final goods back to Country A) and `20` in direct final goods to Country B. Thus Country A's `70` of gross exports splits into `20` of `DVA` and `50` of `RDV`, while Country B's `50` of gross exports consists entirely of foreign value added (`FVA = 50`).

![Koopman-Wang-Wei gross export decomposition in the two-country benchmark](../assets/plots/io_kww_decomp.svg)
![Koopman-Wang-Wei gross export decomposition in the two-country benchmark (dark)](../assets/plots/io_kww_decomp_dark.svg)

In the three-country economy `io_3r`, inspecting all nine individual terms (`ed_usa.terms`) shows strictly positive third-country re-export absorption (`T_3`) alongside domestic and foreign double counting (`T_6`, `T_9`):

```@example io_gvc
DataFrame(Term = ["T$k" for k in 1:9],
          Aggregate = ["DVA", "DVA", "DVA", "RDV", "RDV", "PDC", "FVA", "FVA", "PDC"],
          USA_Value = round.(ed_usa.terms; digits=4))
```

### Sectoral Export Attribution

`ExportDecomposition.by_sector` disaggregates `(DVA, RDV, FVA, PDC)` across each exporting sector type of the chosen country:

```@example io_gvc
DataFrame(Sector = ed_usa.sectors,
          DVA = round.(ed_usa.by_sector[:, 1]; digits=3),
          RDV = round.(ed_usa.by_sector[:, 2]; digits=3),
          FVA = round.(ed_usa.by_sector[:, 3]; digits=3),
          PDC = round.(ed_usa.by_sector[:, 4]; digits=3))
```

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
