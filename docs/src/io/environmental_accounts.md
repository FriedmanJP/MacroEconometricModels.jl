# [Environmentally Extended Accounts](@id environmental_accounts)

Environmentally extended input-output (EEIO) tables attach physical satellite accounts—such as greenhouse gas emissions, energy use, water withdrawals, or labor hours—to column-oriented `IOData` containers to measure embodied supply-chain footprints [leontief1936](@cite), [miller_blair_2009](@cite). This page documents satellite attachment (`add_extension!`, `IOExtension`), direct stressor intensities (`intensities`), total consumption-based multipliers (`emission_multipliers`), and sectoral or regional production-versus-consumption footprints (`io_footprint`, `FootprintResult`, `RegionalFootprintResult`) using the bundled US BEA 2022 accounts (`:bea_io`) [bea_io2024](@cite) and the 5-region × 6-sector global WIOD 2009 MRIO table (`:wiod_mrio`) [timmer_etal2015](@cite).

## Syntax

```julia
# Attach a physical satellite account (mutates io.extensions)
add_extension!(io, name, F; stressors, unit, F_Y=nothing) -> IOData

# Direct intensities and total (direct plus indirect) multipliers
S   = intensities(io, name)
M   = emission_multipliers(io, name)

# Consumption-based footprints (by sector or by destination region)
fp  = io_footprint(io, name; by=:sector)
rfp = io_footprint(mrio, name; by=:region)

# Demand-shock impact in physical extension units
imp = io_impact(io, dy; kind=name, closed=false)
```

## Quick Start

Compute the consumption-based US carbon footprint from the bundled EPA `"CO2"` satellite account on `load_example(:bea_io)`:

```@example io_env
using MacroEconometricModels

io = load_example(:bea_io)
fp_co2 = io_footprint(io, "CO2"; by=:sector)
report(fp_co2)
```

Compare territorial (production-based) versus consumption-based carbon accounts across `USA`, `CHN`, `EUR`, `JPN`, and `ROW` on `load_example(:wiod_mrio)`:

```@example io_env
mrio = load_example(:wiod_mrio)
rfp_global = io_footprint(mrio, "CO2"; by=:region)
report(rfp_global)
```

Evaluate the embodied carbon impact of a 100 billion USD (100,000 million USD) Manufacturing final-demand stimulus using `io_impact`:

```@example io_env
imp_co2 = io_impact(io, Dict("Manufacturing" => 100_000.0); kind="CO2")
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

### Multi-Stressor Satellite Accounts

`add_extension!` accepts multi-row matrices `F` paired with per-row `stressors` and `unit` vectors (or a single string broadcast across rows), plus optional direct final-demand stressors `F_Y`. Stacking the real EPA `"CO2"` (`MMT CO2`) and BLS `"employment"` (`thousand persons`) accounts from `load_example(:bea_io)` illustrates a combined environmental-and-labor footprint analysis:

```@example io_env
io_multi = deepcopy(io)
F_both = vcat(io.extensions["CO2"].F, io.extensions["employment"].F)
add_extension!(io_multi, "sustainability", F_both;
               stressors=["CO2", "jobs"],
               unit=["MMT CO2", "thousand persons"])
S_both = intensities(io_multi, "sustainability")
M_both = emission_multipliers(io_multi, "sustainability")
@assert all(M_both .>= S_both .- 1e-12)
fig = plot_result(rfp_global)
report(io_footprint(io_multi, "sustainability"; by=:sector))
```

Total multipliers ``M`` weakly dominate direct intensities ``S`` in every industry and stressor row because ``L \ge I``. Because `F` is recorded in million metric tons (``\text{MMT CO}_2``) and gross output `x` in million USD, intensities ``S`` equal metric tons of ``\text{CO}_2`` per dollar of output: Utilities is dominated by direct combustion (``0.00189`` direct vs ``0.00207`` total), whereas Education & Health is overwhelmingly indirect (``0.0000063`` direct vs ``0.0000665`` total, over ten times its direct rate).

### Global Production Versus Consumption Carbon Footprints

In the 2009 global WIOD MRIO table (`load_example(:wiod_mrio)`), `rfp_global` (displayed in Quick Start) separates territorial emissions from consumption-based footprints across five major world regions while conserving global emissions identically (``\approx 24{,}870.2\text{ Mt CO}_2``):

- **Net exporters of embodied carbon**: China (`CHN`: ``6{,}213.6`` produced vs ``5{,}064.3`` consumed, ``+1{,}149.2\text{ Mt}``) and Rest of World (`ROW`: ``10{,}353.3`` vs ``9{,}181.0``, ``+1{,}172.3\text{ Mt}``) emit substantially more territorially than their domestic final demand absorbs.
- **Net importers of embodied carbon**: the European Union (`EUR`: ``3{,}161.9`` vs ``4{,}204.3``, ``-1{,}042.4\text{ Mt}``), United States (`USA`: ``4{,}187.7`` vs ``5{,}127.3``, ``-939.5\text{ Mt}``), and Japan (`JPN`: ``953.7`` vs ``1{,}293.3``, ``-339.6\text{ Mt}``) import net embodied emissions through manufactured goods and intermediate trade.

![Illustrative production-based versus consumption-based regional CO2 footprints](../assets/plots/io_regional_footprint.svg)
![Illustrative production-based versus consumption-based regional CO2 footprints (dark)](../assets/plots/io_regional_footprint_dark.svg)

We can also run `io_footprint(mrio, "employment"; by=:region)` to trace embodied global labor flows across the same destination-blocked trade network:

```@example io_env
rfp_emp = io_footprint(mrio, "employment"; by=:region)
@assert isapprox(sum(rfp_emp.production), sum(rfp_emp.consumption); rtol=1e-8)
report(rfp_emp)
```

### Extension-Targeted Demand Scenarios

Passing any registered satellite extension name to `io_impact(...; kind=name)` computes the physical stressor response ``\Delta e = S_1 \odot \Delta x`` (using the first stressor row of the extension) under open, household-closed, or mixed capacity-constrained scenarios:

```@example io_env
imp_co2_closed = io_impact(io, Dict("Manufacturing" => 100_000.0);
                           kind="CO2", closed=true)
report(imp_co2_closed)
```

Endogenizing induced household consumption raises the carbon footprint of a 100 billion USD US Manufacturing stimulus from roughly ``28.9\text{ MMT CO}_2`` (open Type I) to ``42.0\text{ MMT CO}_2`` (household-closed Type II) via additional utility, transport, and retail demand triggered by labor income.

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

Satellite accounts attach directly to `io.extensions[name]` and are propagated automatically by flow-conserving transformations (`io_aggregate` and `io_balance`). Under `by = :region`, `io_footprint` identifies destination final-demand blocks from region-prefixed `io.fd_cats` labels (falling back to equal-width destination blocks when `size(Y, 2)` is divisible by `nregions(io)`) to separate final-goods exports from domestic absorption while conserving global stressor totals identically.

### Error Diagnostics

- `add_extension!` throws `ArgumentError` if `size(F, 2) != length(io.x)`, if `stressors` length mismatches `size(F, 1)` (or a scalar string is given for multi-row `F`), if `unit` length mismatches `size(F, 1)`, or if `F_Y` does not match `(n_stressor, size(io.Y, 2))`.
- `intensities`, `emission_multipliers`, and `io_footprint` throw `ArgumentError` listing available extensions if `name` is not registered on `io`.
- `io_footprint` throws `ArgumentError` if `by` is neither `:sector` nor `:region`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Leontief Demand-Driven Analysis](@ref leontief_demand), [Structural Decomposition Analysis](@ref structural_decomposition), [Multi-Regional Input-Output Systems](@ref mrio_systems), [Input-Output Analysis API](@ref api_io).
