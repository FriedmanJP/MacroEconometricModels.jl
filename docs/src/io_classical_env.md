# [Classical, Regional & Environmental Input-Output](@id io_classical_env)

Demand-driven Leontief and supply-driven Ghosh input-output models quantify direct and indirect sectoral linkages, multiplier effects, hypothetical extraction losses, cost-push price pass-through, network concentration, environmentally extended footprints, and structural decompositions on column-oriented `IOData` tables. This page covers `IOData`, `LeontiefModel`, `GhoshModel`, `io_multipliers`, `io_impact`, `io_linkages`, `key_sectors`, `hypothetical_extraction`, `io_price_model`, `io_network_stats`, satellite accounts (`add_extension!`, `intensities`, `emission_multipliers`, `io_footprint`), and Dietzenbacher–Los structural decomposition analysis (`sda`).

```@setup io_class
using MacroEconometricModels, LinearAlgebra, Random
rng = Xoshiro(202601)

io = load_example(:wiot)

# Period-1 table for structural decomposition analysis (modest tech + demand shift)
Z1 = io.Z .* [0.96 1.03; 1.02 0.98]
Y1 = io.Y .* [1.10; 1.06]
x1 = vec(sum(Z1; dims=2)) .+ vec(sum(Y1; dims=2))
va1 = reshape(x1 .- vec(sum(Z1; dims=1)), 1, 2)
io1 = IOData(Z1, Y1, va1;
             sectors=io.sectors, regions=io.regions,
             fd_cats=io.fd_cats, va_cats=["VA"], unit=io.unit)
add_extension!(io1, "CO2", io.extensions["CO2"].F .* [0.92 0.95];
               stressors=["CO2"], unit=["kt"])

# Two-region table for regional production vs consumption footprints
Z_reg = [50.0 50.0; 0.0 0.0]
Y_reg = [30.0 20.0; 50.0 0.0]
va_reg = reshape([100.0, 0.0], 1, 2)
io_reg = IOData(Z_reg, Y_reg, va_reg;
                sectors=["A_goods", "B_goods"], regions=["A", "B"],
                fd_cats=["A_fd", "B_fd"], va_cats=["VA"])
add_extension!(io_reg, "CO2", [10.0 0.0]; stressors=["CO2"], unit=["kt"])
```

## Syntax

```julia
# Input-output table construction (column orientation)
io  = IOData(Z, Y, va; sectors=String[], regions=["total"],
             fd_cats=String[], va_cats=String[], unit="", year=nothing,
             source="", meta=IOMetadata(), check=true)
io  = IOData(Z, Y, x::AbstractVector; va=nothing, sectors=String[],
             regions=["total"], fd_cats=String[], va_cats=String[],
             unit="", year=nothing, source="", meta=IOMetadata(), check=true)

# Demand-driven (Leontief) and supply-driven (Ghosh) representations
A   = technical_coefficients(io)
L   = leontief_inverse(io)
lm  = leontief(io)
B   = allocation_coefficients(io)
G   = ghosh_inverse(io)
gm  = ghosh(io)

# Multipliers, demand scenarios, linkages, extraction, prices, and network stats
m   = io_multipliers(io; kind=:output, closed=false)
imp = io_impact(io, dy; kind=:output, closed=false, fix=Dict())
lk  = io_linkages(io; forward=:ghosh)
ks  = key_sectors(io)
ex  = hypothetical_extraction(io, sectors; mode=:complete, share=1.0, region=nothing)
pr  = io_price_model(io; dva=nothing, dtax=nothing, mode=:leontief)
ns  = io_network_stats(io)

# Environmentally extended satellite accounts & structural decomposition
add_extension!(io, name, F; stressors, unit, F_Y=nothing)
S   = intensities(io, name)
M   = emission_multipliers(io, name)
fp  = io_footprint(io, name; by=:sector)
sr  = sda(io0, io1; method=:additive, factors=nothing, on=:output)
```

## Quick Start

Load the bundled two-sector input-output benchmark (`load_example(:wiot)`, with `CO2` and `employment` satellite accounts) and construct its Leontief representation:

```@example io_class
lm = leontief(io)
report(lm)
```

Compute open (Type I) output multipliers across sectors:

```@example io_class
m_out = io_multipliers(io; kind=:output, closed=false)
report(m_out)
```

Evaluate the consumption-based carbon footprint from the attached `CO2` extension:

```@example io_class
fp_co2 = io_footprint(io, "CO2"; by=:sector)
report(fp_co2)
```

## Specification & Usage

### Leontief and Ghosh Models

An ``n``-sector table in `IOData` follows **column orientation**: entry ``Z_{ij}`` records intermediate deliveries from supplying sector ``i`` to using sector ``j``, ``Y`` holds final demand across ``n_{\text{fd}}`` categories, ``V`` holds primary value added across ``n_{\text{va}}`` categories, and gross output ``x`` satisfies both the row balance ``x = Z\mathbf{1} + Y\mathbf{1}`` and the column balance ``x = Z'\mathbf{1} + V'\mathbf{1}`` [leontief1936](@cite), [ghosh1958](@cite).

```math
A = Z\hat{x}^{-1}, \qquad L = (I - A)^{-1}, \qquad x = L y, \qquad B = \hat{x}^{-1} Z, \qquad G = (I - B)^{-1}
```

where:
- ``A \in \mathbb{R}^{n \times n}`` is the technical-coefficients matrix (`A[i, j]` is input of ``i`` per unit output of ``j``),
- ``L = (I - A)^{-1}`` is the Leontief total-requirements inverse solving gross output ``x`` for final demand ``y = Y\mathbf{1}``,
- ``B \in \mathbb{R}^{n \times n}`` is the Ghosh allocation-coefficients matrix (`B[i, j]` is the share of sector ``i``'s sales absorbed by sector ``j``),
- ``G = (I - B)^{-1}`` is the Ghosh supply-side inverse (`G = \hat{x}^{-1} L \hat{x}`).

```@example io_class
gm = ghosh(io)
(max_row_err = maximum(abs, vec(sum(io.Z; dims=2)) .+ vec(sum(io.Y; dims=2)) .- io.x),
 max_col_err = maximum(abs, vec(sum(io.Z; dims=1)) .+ vec(sum(io.va; dims=1)) .- io.x),
 similarity_err = round(maximum(abs, gm.G .- Diagonal(1 ./ io.x) * lm.L * Diagonal(io.x)); digits=12))
```

![Leontief inverse total-requirements heatmap](assets/plots/leontief_heatmap.svg)
![Leontief inverse total-requirements heatmap (dark)](assets/plots/leontief_heatmap_dark.svg)

Diagonal entries of ``L`` exceed unity whenever intra-industry feedback loops exist (`L[1,1] = 1.254` for Agriculture and `L[2,2] = 1.122` for Manufacturing), while off-diagonal entries capture upstream supply-chain requirements per unit of final demand.

### Multipliers, Final-Demand Scenarios, and Mixed Models

Given a final-demand perturbation ``\Delta y``, `io_impact` computes the production programme ``\Delta x = L\,\Delta y`` in the open model, propagates induced household spending through the ``(n+1)\times(n+1)`` augmented inverse ``\bar{L} = (I - \bar{A})^{-1}`` when `closed = true`, and supports Miller–Blair mixed endogenous/exogenous scenarios where output-constrained sectors ``K`` are fixed at ``\bar{x}_K`` while unconstrained sectors ``U`` remain demand-driven [miller_blair_2009](@cite):

```math
m_j^{\text{out}} = \sum_{i=1}^{n} L_{ij}, \qquad \Delta x = L\,\Delta y, \qquad x_U = (I - A_{UU})^{-1}\bigl(y_U + A_{UK}\bar{x}_K\bigr)
```

where:
- ``m_j^{\text{out}}`` is the Type I open output multiplier of sector ``j`` (Type II replaces ``L`` with the ``n \times n`` production block of ``\bar{L}``),
- ``\Delta y`` is a length-``n`` vector or `Dict(sector => Δ)` of final-demand changes,
- ``U`` and ``K`` partition the ``n`` sectors into demand-driven (endogenous) and output-fixed (exogenous, supplied via `fix=`) subsets.

```@example io_class
m_closed = io_multipliers(io; kind=:output, closed=true)
m_emp    = io_multipliers(io; kind=:employment, closed=false)
imp_open = io_impact(io, Dict("Agriculture" => 100.0); kind=:output)
imp_mix  = io_impact(io, Dict("Agriculture" => 100.0);
                     fix=Dict("Manufacturing" => io.x[2]))
report(imp_open)
```

![Open output multipliers across sectors](assets/plots/io_multipliers.svg)
![Open output multipliers across sectors (dark)](assets/plots/io_multipliers_dark.svg)

![Sectoral production impact of a unit Agriculture final-demand shock](assets/plots/io_impact.svg)
![Sectoral production impact of a unit Agriculture final-demand shock (dark)](assets/plots/io_impact_dark.svg)

```@example io_class
(open_mult = round.(m_out.values; digits=4),
 closed_mult = round.(m_closed.values; digits=4),
 emp_mult = round.(m_emp.values; digits=4),
 mixed_total = round(imp_mix.total; digits=2))
```

Closing the model with respect to households raises output multipliers strictly above Type I values by recycling labor compensation into consumption demand, whereas holding Manufacturing output fixed in `imp_mix` shuts off indirect manufacturing expansion and trims total output impact.

### Linkages, Hypothetical Extraction, Price Pass-Through, and Network Topology

Rasmussen backward (`Ui`) and forward (`Uj`) dispersion indices normalize column sums of ``L`` and row sums of ``G`` (or ``L`` with `forward = :leontief`) by their cross-sector averages to classify industries into `:key` (``U_i > 1, U_j > 1``), `:backward`, `:forward`, and `:weak` quadrants [rasmussen1956](@cite), [hirschman1958](@cite). Complementary structural diagnostics include Dietzenbacher–Lahr hypothetical extraction (`hypothetical_extraction`) [dietzenbacher_lahr2013](@cite), the Leontief cost-push price dual (`io_price_model`), and network granularity and average propagation lengths (`io_network_stats`) [dietzenbacher_romero_bosma2005](@cite), [gabaix2011](@cite):

```math
U_j^{\text{back}} = \frac{\sum_i L_{ij}}{\frac{1}{n}\sum_{i,k} L_{ik}}, \qquad \Delta p = (I - A')^{-1}\Delta v, \qquad H_{\text{APL}} = L(L - I), \qquad v_{ij} = \frac{[H_{\text{APL}}]_{ij}}{L_{ij} - \delta_{ij}}
```

where:
- ``U_j^{\text{back}}`` (`Ui` in `LinkageResult`) is sector ``j``'s normalized backward dispersion index (analogously ``U_i^{\text{fwd}}``, stored as `Uj`, normalizes row sums of ``G``),
- ``\Delta v`` is the per-unit primary-cost shock (`dva + dtax`) and ``\Delta p`` is the resulting price pass-through from base prices ``p = \mathbf{1}``,
- ``v_{ij}`` is the average number of production stages linking supplier ``i`` to user ``j`` (zero whenever ``L_{ij} = \delta_{ij}``).

```@example io_class
lk = io_linkages(io; forward=:ghosh)
report(lk)
```

![Rasmussen backward versus forward dispersion quadrants](assets/plots/io_linkages.svg)
![Rasmussen backward versus forward dispersion quadrants (dark)](assets/plots/io_linkages_dark.svg)

```@example io_class
ex_full = hypothetical_extraction(io, "Manufacturing"; mode=:complete)
ex_part = hypothetical_extraction(io, "Manufacturing"; mode=:partial, share=0.5)
pr      = io_price_model(io; dva=Dict("Agriculture" => 0.10))
ns      = io_network_stats(io)
report(ns)
```

![Cost-push price pass-through under an Agriculture primary-cost shock](assets/plots/io_price_model.svg)
![Cost-push price pass-through under an Agriculture primary-cost shock (dark)](assets/plots/io_price_model_dark.svg)

![Sectoral Domar weights and Herfindahl concentration](assets/plots/io_network_stats.svg)
![Sectoral Domar weights and Herfindahl concentration (dark)](assets/plots/io_network_stats_dark.svg)

```@example io_class
(key_sec = key_sectors(io),
 loss_complete = round(ex_full.total_loss; digits=2),
 loss_partial = round(ex_part.total_loss; digits=2),
 price_dp = round.(pr.dp; digits=4),
 apl_12 = round(ns.apl[1, 2]; digits=3))
```

A 10-percentage-point primary-cost shock to Agriculture raises Agriculture's own price by `12.54%` via self-input feedback and spills `3.30%` into Manufacturing prices; partial extraction (`share = 0.5`) already removes `58.9%` of the complete-extraction output loss (`1523.74` versus `2588.24`) because halving technical coefficients and final demand attenuates multi-round feedback nonlinearly through ``(I - A_e)^{-1}``.

### Environmental Extensions, Regional Footprints, and Structural Decomposition

Satellite accounts (`IOExtension`) attach physical stressor matrices ``F`` (``n_s \times n``) and direct final-demand stressors ``F_Y`` (``n_s \times n_{\text{fd}}``) to `IOData` via `add_extension!`. Consumption-based multipliers ``M = S L`` attribute supply-chain stressors to final-demand categories (`by = :sector`) or destination regions (`by = :region`), while `sda` decomposes period-to-period changes in gross output ``x = L y`` or total emissions ``e = S L y`` via the Dietzenbacher–Los two-polar average [dietzenbacher_los1998](@cite):

```math
S = F\hat{x}^{-1}, \qquad M = S L, \qquad \Phi = M Y + F_Y, \qquad \Delta v = \frac{1}{2}\sum_{k=1}^{K}\bigl(\Delta v_k^{\text{fwd}} + \Delta v_k^{\text{rev}}\bigr)
```

where:
- ``S \in \mathbb{R}^{n_s \times n}`` holds direct stressor intensities per unit of gross output (`intensities`),
- ``M = S L`` holds total (direct plus indirect) stressor multipliers (`emission_multipliers`),
- ``\Phi`` is the consumption-based account (`FootprintResult.total`),
- ``\Delta v_k^{\text{fwd}}`` and ``\Delta v_k^{\text{rev}}`` are the factor-``k`` increments along the forward (``1 \to K``) and reverse (``K \to 1``) polar switching paths of `sda`.

```@example io_class
rfp = io_footprint(io_reg, "CO2"; by=:region)
report(rfp)
```

![Production-based versus consumption-based regional CO2 footprints](assets/plots/io_regional_footprint.svg)
![Production-based versus consumption-based regional CO2 footprints (dark)](assets/plots/io_regional_footprint_dark.svg)

```@example io_class
sr_out = sda(io, io1; factors=[:technology, :fd_level, :fd_mix])
sr_co2 = sda(io, io1; on="CO2", factors=[:intensity, :technology, :final_demand])
report(sr_co2)
```

In the two-region example, region A emits all 10 kt territorially (`production`), yet region B's consumption footprint accounts for 2 kt of embodied imports while region A's consumption accounts for 8 kt (preserving the 10 kt global sum). In the emission SDA (`sr_co2`), lower direct carbon intensities (`:intensity`) partially offset rising final demand (`:final_demand`), with zero two-polar residual. For multi-region trade decomposition and RAS/GRAS regional table updating, see [Multi-Regional Input-Output & GVC Accounting](@ref io_mrio) and [Official IO Data Parsers & Balancing](@ref io_data).

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `check` | `Bool` | `true` | Validate row and column accounting identities in `IOData` construction. |
| `kind` | `Symbol` | `:output` | Target metric for `io_multipliers` (`:output`, `:income`, `:employment`) and `io_impact` (also accepts `:va` or an extension name). |
| `closed` | `Bool` | `false` | Close the Leontief system with respect to households (Type II) in `io_multipliers` and `io_impact`. |
| `fix` | `AbstractDict` | `Dict()` | `Dict(sector => x̄)` of exogenous outputs activating the Miller–Blair mixed model in `io_impact` (overrides `closed`). |
| `forward` | `Symbol` | `:ghosh` | Forward-linkage inverse in `io_linkages`: `:ghosh` (row sums of `G`) or `:leontief` (row sums of `L`). |
| `mode` | `Symbol` | `:complete` / `:leontief` | Extraction scope in `hypothetical_extraction` (`:complete`, `:backward`, `:forward`, `:partial`); price dual in `io_price_model` (`:leontief` or `:ghosh`). |
| `share` | `Real` | `1.0` | Extraction intensity in `(0, 1]` for `hypothetical_extraction` (`1.0` = full removal). |
| `region` | `Union{AbstractString,Nothing}` | `nothing` | Extract an entire MRIO region block in `hypothetical_extraction`. |
| `dva` | `Any` | `nothing` | Length-`n` vector or `Dict(sector => Δ)` of value-added coefficient shocks in `io_price_model`. |
| `dtax` | `Any` | `nothing` | Length-`n` vector or `Dict(sector => Δ)` of production-tax wedges added to `dva` in `io_price_model`. |
| `F_Y` | `Union{AbstractMatrix,Nothing}` | `nothing` | Direct final-demand stressor flows (`n_stressor × n_fd`) in `add_extension!` (zeros when omitted). |
| `by` | `Symbol` | `:sector` | Aggregation axis for `io_footprint`: `:sector` (`FootprintResult`) or `:region` (`RegionalFootprintResult`). |
| `method` | `Symbol` | `:additive` | Two-polar SDA form in `sda`: `:additive` (any valid factor list) or `:multiplicative` (2-factor output only). |
| `factors` | `Union{Vector{Symbol},Nothing}` | `nothing` | Ordered SDA determinants (`:technology`, `:final_demand`, `:fd_level`, `:fd_mix`, `:fd_destination`, `:intensity`). |
| `on` | `Union{Symbol,AbstractString}` | `:output` | SDA target indicator: `:output` (gross output `x = L y`) or a satellite extension name (`e = S L y`). |

## Stored Results

| Result Type | Key Fields | Accessors / Verbs |
|---|---|---|
| `IOData{T}` | `Z`, `Y`, `va`, `x`, `sectors`, `regions`, `fd_cats`, `va_cats`, `extensions`, `unit`, `year`, `source`, `meta` | `report`, `nsectors`, `nregions`, `labels`, `nobs`, `nvars`, `varnames`, `size`, `Tables.jl`, `save_model` |
| `IOExtension{T}` | `F`, `F_Y`, `S`, `stressors`, `unit` | `intensities`, `emission_multipliers`, `io_footprint` |
| `LeontiefModel{T}` | `A`, `L`, `x`, `io` | `report`, `plot_result`, `Tables.jl` |
| `GhoshModel{T}` | `B`, `G`, `x`, `io` | `report`, `Tables.jl` |
| `IOMultipliers{T}` | `values`, `kind`, `type`, `sectors` | `report`, `plot_result`, `Tables.jl`, `save_model` |
| `ImpactResult{T}` | `total`, `by_sector`, `dy`, `kind`, `type`, `sectors`, `fixed` | `report`, `plot_result`, `save_model` |
| `LinkageResult{T}` | `backward`, `forward`, `Ui`, `Uj`, `classification`, `sectors` | `report`, `plot_result`, `key_sectors`, `Tables.jl`, `save_model` |
| `ExtractionResult{T}` | `total_loss`, `sector_loss`, `extracted`, `mode`, `share`, `loss_pct_go`, `loss_pct_gdp` | `report`, `plot_result`, `save_model` |
| `PriceModelResult{T}` | `dp`, `p`, `dv`, `mode`, `sectors` | `report`, `plot_result`, `save_model` |
| `NetworkStatsResult{T}` | `domar`, `herfindahl`, `multipliers`, `multiplier_dispersion`, `apl`, `in_degree`, `out_degree`, `upstreamness`, `downstreamness`, `sectors` | `report`, `plot_result`, `save_model` |
| `FootprintResult{T}` | `total`, `by_sector`, `stressors`, `name` | `report`, `Tables.jl`, `save_model` |
| `RegionalFootprintResult{T}` | `production`, `consumption`, `stressors`, `regions`, `name` | `report`, `plot_result`, `Tables.jl`, `save_model` |
| `SDAResult{T}` | `effects`, `total`, `residual`, `method`, `on`, `factors` | `report`, `plot_result`, `Tables.jl`, `save_model` |

## Methods & Formulas

- **Guarded zero-output reciprocals & household closure**: `technical_coefficients`, `allocation_coefficients`, and `add_extension!` compute ``\hat{x}^{-1}`` with a guarded reciprocal mapping ``0 \mapsto 0`` so inactive sectors never introduce `NaN`s. Household-closed models (`closed = true`) append the first value-added row (`va[1, :] ./ x`, labor compensation) and total final-demand shares (`y / sum(y)`) to ``A`` with a zero corner so non-wage value added remains a leakage and ``(I - \bar{A})`` stays invertible [miller_blair_2009](@cite).
- **Ghosh duality caveat**: While the Ghosh supply-driven quantity interpretation faces well-known plausibility critiques [oosterhaven1988](@cite), `io_price_model(...; mode=:ghosh)` implements the descriptive Ghosh price dual ``\Delta p = (I - B)^{-1}\Delta v``; prefer the default `mode = :leontief` for cost-push pass-through analysis.
- **Dietzenbacher–Lahr extraction & two-polar SDA**: Under `:complete` or `:partial` extraction, own-block entries ``A_{KK}`` are scaled once by ``(1 - \text{share})`` (never ``(1 - \text{share})^2``). Two-polar additive `sda` averages forward and reverse factor-switching paths and guarantees zero residual for any valid factor subset; `:multiplicative` computes the Fisher geometric mean of the two polar ratios for the two-factor output model [dietzenbacher_los1998](@cite).
- **Typed error diagnostics**: `IOData` throws `ArgumentError` on non-square ``Z``, mismatched ``Y``/``V`` dimensions, or row/column balance errors exceeding `1e-6 * max(1, |x_i|)` (`Float64`). Missing satellite extensions, unknown sector/region names, out-of-range `share ∉ (0, 1]`, incompatible SDA factor combinations (such as combining `:final_demand` with `:fd_level`), or invalid mode tokens throw descriptive `ArgumentError`s.

## References

- Dietzenbacher, E., & Lahr, M. L. (2013): [dietzenbacher_lahr2013](@cite)
- Dietzenbacher, E., & Los, B. (1998): [dietzenbacher_los1998](@cite)
- Dietzenbacher, E., Romero Luna, I., & Bosma, N. S. (2005): [dietzenbacher_romero_bosma2005](@cite)
- Gabaix, X. (2011): [gabaix2011](@cite)
- Ghosh, A. (1958): [ghosh1958](@cite)
- Hirschman, A. O. (1958): [hirschman1958](@cite)
- Leontief, W. W. (1936): [leontief1936](@cite)
- Miller, R. E., & Blair, P. D. (2009): [miller_blair_2009](@cite)
- Oosterhaven, J. (1988): [oosterhaven1988](@cite)
- Rasmussen, P. N. (1956): [rasmussen1956](@cite)

**See also:** [Multi-Regional Input-Output & GVC Accounting](@ref io_mrio), [Production Networks & Nonlinear Aggregation](@ref io_baqaee_farhi), [Official IO Data Parsers & Balancing](@ref io_data), [Data Containers](@ref data_containers), [Visualization](@ref visualization), [API Reference](@ref api_page).
