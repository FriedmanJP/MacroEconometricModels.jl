# [Environmentally Extended Accounts](@id environmental_accounts)

Environmentally extended input-output (EEIO) tables attach physical satellite accounts—such as greenhouse gas emissions, energy use, water withdrawals, or labor hours—to column-oriented `IOData` containers to measure embodied supply-chain footprints [leontief1936](@cite), [miller_blair_2009](@cite). This page documents satellite attachment (`add_extension!`, `IOExtension`), direct stressor intensities (`intensities`), total consumption-based multipliers (`emission_multipliers`), and sector-level or regional consumption-versus-production footprints (`io_footprint`, `FootprintResult`, `RegionalFootprintResult`).

```@setup io_env
using MacroEconometricModels, DataFrames, LinearAlgebra, Random
rng = Xoshiro(202604)

io = load_example(:wiot)

# Add a two-stressor GHG account with direct household final-demand emissions
io_ghg = deepcopy(io)
F_ghg = [45.0 110.0;
          8.0  14.0]
FY_ghg = reshape([12.0, 2.0], 2, 1)
add_extension!(io_ghg, "GHG", F_ghg;
               stressors=["CO2", "CH4"], unit=["Mt", "Mt CO2e"], F_Y=FY_ghg)

# Balanced two-region MRIO demonstrating territorial vs consumption-based carbon accounting
Z_reg = [50.0 50.0; 0.0 0.0]
Y_reg = [30.0 20.0; 50.0 0.0]
va_reg = reshape([100.0, 0.0], 1, 2)
io_reg = IOData(Z_reg, Y_reg, va_reg;
                sectors=["A_goods", "B_goods"], regions=["A", "B"],
                fd_cats=["A_fd", "B_fd"], va_cats=["VA"],
                unit="Billion USD")
add_extension!(io_reg, "CO2", [10.0 0.0]; stressors=["CO2"], unit=["kt"])
```

## Syntax

```julia
# Attach a physical satellite account (mutates io.extensions)
add_extension!(io, name, F; stressors, unit, F_Y=nothing) -> IOData

# Direct intensities and total (direct plus indirect) multipliers
S   = intensities(io, name)
M   = emission_multipliers(io, name)

# Consumption-based footprints (by sector or by destination region)
fp  = io_footprint(io, name; by=:sector)
rfp = io_footprint(io, name; by=:region)

# Demand-shock impact in physical extension units
imp = io_impact(io, dy; kind=name, closed=false)
```

## Quick Start

Compute the consumption-based carbon footprint from the bundled `CO2` satellite account on `load_example(:wiot)`:

```@example io_env
fp_co2 = io_footprint(io, "CO2"; by=:sector)
report(fp_co2)
```

Compare territorial (production-based) versus consumption-based carbon accounts in the two-region trade benchmark:

```@example io_env
rfp_reg = io_footprint(io_reg, "CO2"; by=:region)
report(rfp_reg)
```

Evaluate the embodied carbon impact of a 100-unit Manufacturing final-demand stimulus using `io_impact`:

```@example io_env
imp_co2 = io_impact(io, Dict("Manufacturing" => 100.0); kind="CO2")
report(imp_co2)
```

## Model Specification

An attached satellite account `IOExtension` stores an ``n_s \times n`` matrix ``F`` of direct physical stressor flows emitted by each producing sector and an optional ``n_s \times n_{\text{fd}}`` matrix ``F_Y`` of direct stressors emitted during final consumption (such as residential heating or private motor-vehicle fuel combustion). Dividing ``F`` by gross output ``x`` yields direct intensities ``S``, and post-multiplying by the Leontief inverse ``L = (I - A)^{-1}`` yields total (direct plus indirect) consumption-based multipliers ``M`` [miller_blair_2009](@cite):

```math
S = F \hat{x}^{-1}, \qquad M = S L, \qquad \Phi = M Y + F_Y, \qquad \Phi^{\text{sec}} = M \odot \mathbf{1}_{n_s} y'
```

where:
- ``S \in \mathbb{R}^{n_s \times n}`` is the direct per-unit-output stressor intensity matrix (`intensities`),
- ``M = S L \in \mathbb{R}^{n_s \times n}`` is the total stressor multiplier matrix (`emission_multipliers`),
- ``\Phi \in \mathbb{R}^{n_s \times n_{\text{fd}}}`` (`FootprintResult.total`) attributes supply-chain and direct stressors to each final-demand category,
- ``\Phi^{\text{sec}} \in \mathbb{R}^{n_s \times n}`` (`FootprintResult.by_sector`) decomposes embodied production stressors across final-demand goods ``y = Y\mathbf{1}``.

In an MRIO table with ``G`` regions, industry blocks ``\mathcal{I}_r``, and destination final-demand column blocks ``\mathcal{J}_r``, `io_footprint(io, name; by=:region)` contrasts **production-based** (territorial) accounts against **consumption-based** accounts while preserving global mass conservation:

```math
\Phi^{\text{prod}}_r = F_{\cdot, \mathcal{I}_r}\mathbf{1}, \qquad \Phi^{\text{cons}}_r = M\, Y_{\cdot, \mathcal{J}_r}\mathbf{1} + F_{Y, \cdot, \mathcal{J}_r}\mathbf{1}, \qquad \sum_{r=1}^{G} \Phi^{\text{prod}}_r + F_Y\mathbf{1} = \sum_{r=1}^{G} \Phi^{\text{cons}}_r
```

where:
- ``\Phi^{\text{prod}}_r \in \mathbb{R}^{n_s}`` sums physical stressors emitted territorially by industries inside region ``r``,
- ``\Phi^{\text{cons}}_r \in \mathbb{R}^{n_s}`` sums global supply-chain stressors triggered by final goods absorbed in destination region ``r`` plus region ``r``'s direct final-demand stressors,
- the global conservation identity holds identically because ``\sum_r M Y_{\cdot, \mathcal{J}_r}\mathbf{1} = S L y = S x = F\mathbf{1}``.

## Empirical Usage

### Multi-Stressor Accounts and Direct Final-Demand Flows

`add_extension!` accepts multi-row matrices `F` paired with per-row `stressors` and `unit` vectors (or a single string broadcast across rows), plus optional direct final-demand stressors `F_Y`:

```@example io_env
fp_ghg = io_footprint(io_ghg, "GHG"; by=:sector)
report(fp_ghg)
```

Inspecting direct intensities ``S`` versus total multipliers ``M = S L`` reveals how much of each sector's carbon intensity arises indirectly from upstream suppliers:

```@example io_env
S_ghg = intensities(io_ghg, "GHG")
M_ghg = emission_multipliers(io_ghg, "GHG")
DataFrame(Stressor = ["CO2", "CH4"],
          Direct_Agri = round.(S_ghg[:, 1]; digits=4),
          Total_Agri = round.(M_ghg[:, 1]; digits=4),
          Direct_Mfg = round.(S_ghg[:, 2]; digits=4),
          Total_Mfg = round.(M_ghg[:, 2]; digits=4))
```

Every total multiplier strictly dominates its direct intensity whenever the sector draws positive intermediate inputs from emitting upstream suppliers.

### Regional Production Versus Consumption Footprints

In the two-region MRIO economy `io_reg`, region A produces all intermediate and final goods and emits all 10 kt of CO2 territorially (`production = [10.0, 0.0]`). Region B exports zero carbon directly, yet its final demand absorbs goods manufactured in region A and embodied in intermediate trade:

```@example io_env
DataFrame(rfp_reg)
```

![Production-based versus consumption-based regional CO2 footprints](../assets/plots/io_regional_footprint.svg)
![Production-based versus consumption-based regional CO2 footprints (dark)](../assets/plots/io_regional_footprint_dark.svg)

Consumption-based accounting reassigns 2 kt of region A's territorial emissions to region B's consumption footprint while leaving the 10 kt global sum unchanged.

### Extension-Targeted Demand Scenarios

Passing any registered satellite extension name to `io_impact(...; kind=name)` computes the physical stressor response ``\Delta e = S_1 \odot \Delta x`` (using the first stressor row of the extension) under open, household-closed, or mixed capacity-constrained scenarios:

```@example io_env
imp_ghg_closed = io_impact(io_ghg, Dict("Agriculture" => 100.0);
                           kind="GHG", closed=true)
report(imp_ghg_closed)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `stressors` | `Union{AbstractString,AbstractVector{<:AbstractString}}` | — | Required stressor name (for 1-row `F`) or length-`n_stressor` vector of labels in `add_extension!`. |
| `unit` | `Union{AbstractString,AbstractVector{<:AbstractString}}` | — | Required unit string (broadcast to all rows) or length-`n_stressor` vector of units in `add_extension!`. |
| `F_Y` | `Union{AbstractMatrix,Nothing}` | `nothing` | Direct final-demand stressor flows (`n_stressor × n_fd`) in `add_extension!` (zeros when `nothing`). |
| `by` | `Symbol` | `:sector` | Aggregation axis in `io_footprint`: `:sector` (`FootprintResult`) or `:region` (`RegionalFootprintResult`). |

## Stored Results

| Result Type | Key Fields | Accessors |
|---|---|---|
| `IOExtension{T}` | `F::Matrix{T}`, `F_Y::Matrix{T}`, `S::Matrix{T}`, `stressors::Vector{String}`, `unit::Vector{String}` | `intensities`, `emission_multipliers`, `io_footprint` |
| `FootprintResult{T}` | `total::Matrix{T}`, `by_sector::Matrix{T}`, `stressors::Vector{String}`, `name::String` | `report`, `Tables.jl`, `save_model` |
| `RegionalFootprintResult{T}` | `production::Matrix{T}`, `consumption::Matrix{T}`, `stressors::Vector{String}`, `regions::Vector{String}`, `name::String` | `report`, `plot_result`, `Tables.jl`, `save_model` |

## Methodology

### Accounting Conservation and Destination Blocking

Satellite accounts attach directly to `io.extensions[name]` and are propagated automatically by flow-conserving transformations (`io_aggregate` and `io_balance`). Under `by = :region`, `io_footprint` relies on destination-blocked final demand (`size(Y, 2)` divisible by `nregions(io)` when `nregions(io) > 1`) to separate exports of final goods from domestic absorption. If an MRIO table supplies unblocked final demand, all final demand of region ``r`` is treated as absorbed domestically by ``r`` while keeping global stressor totals conserved.

### Error Diagnostics

- `add_extension!` throws `ArgumentError` if `size(F, 2) != length(io.x)`, if `stressors` length mismatches `size(F, 1)` (or a scalar string is given for a multi-row `F`), or if `unit` length mismatches `size(F, 1)`.
- `intensities`, `emission_multipliers`, and `io_footprint` throw `ArgumentError` listing available extensions if `name` is not registered on `io`.
- `io_footprint` throws `ArgumentError` if `by` is neither `:sector` nor `:region`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Leontief Demand-Driven Analysis](@ref leontief_demand), [Structural Decomposition Analysis](@ref structural_decomposition), [Multi-Regional Input-Output Systems](@ref mrio_systems), [Input-Output Analysis API](@ref api_io).
