# [Structural Decomposition Analysis](@id structural_decomposition)

Structural decomposition analysis (SDA) attributes observed changes in sectoral gross output or embodied environmental stressors between two input-output tables to underlying shifts in production technology, final-demand volume, product mix, category composition, and direct emission intensity [dietzenbacher_los1998](@cite). This page documents the Dietzenbacher–Los two-polar additive and multiplicative decomposition engine (`sda`, `SDAResult`) applied to real 2017 → 2022 US post-pandemic structural change using the bundled US BEA 15-sector accounts (`:bea_io_2017` and `:bea_io_2022`) [bea_io2024](@cite).

```@setup io_sda
using MacroEconometricModels

io17 = load_example(:bea_io_2017)
io22 = load_example(:bea_io_2022)
```

## Syntax

```julia
# Additive multi-factor output or emission SDA (Dietzenbacher-Los two-polar average)
sr = sda(io0, io1; method=:additive, factors=nothing, on=:output)

# Multiplicative two-factor Fisher output SDA
sr = sda(io0, io1; method=:multiplicative, factors=[:technology, :final_demand],
         on=:output)
```

## Quick Start

Decompose nominal US gross-output growth between 2017 and 2022 into technology and final-demand effects:

```@example io_sda
sr_base = sda(io17, io22)
report(sr_base)
```

Decompose the 2017 → 2022 change in US industrial ``\text{CO}_2`` emissions into intensity, technology, and final-demand effects:

```@example io_sda
sr_co2 = sda(io17, io22; on="CO2", factors=[:intensity, :technology, :final_demand])
report(sr_co2)
```

Decompose gross-output growth using the multiplicative two-polar Fisher ratio form:

```@example io_sda
sr_mult = sda(io17, io22; method=:multiplicative)
report(sr_mult)
```

## Model Specification

Consider two column-oriented input-output tables ``\mathcal{I}^{(0)}`` and ``\mathcal{I}^{(1)}`` spanning the same ``n`` sectors with Leontief inverses ``L^{(t)} = (I - A^{(t)})^{-1}``, final-demand matrices ``Y^{(t)}``, total final demand ``y^{(t)} = Y^{(t)}\mathbf{1}``, and optional satellite intensities ``S^{(t)} = F^{(t)}(\hat{x}^{(t)})^{-1}``. The target indicator vector ``v^{(t)}`` equals gross output ``x^{(t)} = L^{(t)} y^{(t)}`` when `on = :output` or total stressors ``e^{(t)} = S^{(t)} L^{(t)} y^{(t)}`` when `on` names a satellite account.

Final demand ``y`` may enter as a single vector (`:final_demand`), split into aggregate volume and product composition (`:fd_level`, `:fd_mix`), or split further across final-demand categories (`:fd_level`, `:fd_mix`, `:fd_destination`):

```math
y = g\, m = g\, B\, d, \qquad g = \mathbf{1}' y, \qquad m = \frac{y}{g}, \qquad B_{\cdot, c} = \frac{Y_{\cdot, c}}{\mathbf{1}' Y_{\cdot, c}}, \qquad d_c = \frac{\mathbf{1}' Y_{\cdot, c}}{g}
```

where:
- ``g \in \mathbb{R}`` (`:fd_level`) is aggregate scalar final-demand volume,
- ``m \in \mathbb{R}^n`` (`:fd_mix` without `:fd_destination`) is the sectoral product-mix share vector summing to one,
- ``B \in \mathbb{R}^{n \times n_{\text{fd}}}`` (`:fd_mix` with `:fd_destination`) stores within-category product composition columns,
- ``d \in \mathbb{R}^{n_{\text{fd}}}`` (`:fd_destination`) holds category shares of total final demand across BEA categories (PCE, Fixed Investment, Change in Private Inventories, Exports, Imports, Government).

For any ordered ``K``-tuple of determinants ``(s_1, \ldots, s_K)``, the Dietzenbacher–Los **two-polar additive average** averages the forward (``1 \to K``) and reverse (``K \to 1``) sequential switching paths so the decomposition is exact with zero residual [dietzenbacher_los1998](@cite):

```math
\Delta v = v^{(1)} - v^{(0)} = \sum_{k=1}^{K} \Delta v_k, \qquad \Delta v_k = \frac{1}{2}\bigl(\Delta v_k^{\text{fwd}} + \Delta v_k^{\text{rev}}\bigr)
```

where:
- ``\Delta v_k^{\text{fwd}} = v(s_1^{(1)}, \ldots, s_k^{(1)}, s_{k+1}^{(0)}, \ldots, s_K^{(0)}) - v(s_1^{(1)}, \ldots, s_{k-1}^{(1)}, s_k^{(0)}, \ldots, s_K^{(0)})`` is the forward polar increment of factor ``k``,
- ``\Delta v_k^{\text{rev}} = v(s_1^{(0)}, \ldots, s_{k-1}^{(0)}, s_k^{(1)}, \ldots, s_K^{(1)}) - v(s_1^{(0)}, \ldots, s_k^{(0)}, s_{k+1}^{(1)}, \ldots, s_K^{(1)})`` is the reverse polar increment of factor ``k``,
- ``\sum_{k=1}^{K} \Delta v_k = \Delta v`` holds exactly by telescoping along both polar paths.

For the two-factor output model (``x = L y``), `method = :multiplicative` evaluates the elementwise Fisher geometric mean of the two polar ratios:

```math
\frac{x^{(1)}}{x^{(0)}} = r_L \odot r_y, \qquad r_L = \sqrt{\frac{L^{(1)} y^{(0)}}{L^{(0)} y^{(0)}} \odot \frac{L^{(1)} y^{(1)}}{L^{(0)} y^{(1)}}}, \qquad r_y = \sqrt{\frac{L^{(0)} y^{(1)}}{L^{(0)} y^{(0)}} \odot \frac{L^{(1)} y^{(1)}}{L^{(1)} y^{(0)}}}
```

where:
- ``r_L`` and ``r_y`` are the multiplicative technology and final-demand growth ratios,
- ``\odot`` denotes elementwise multiplication (and division is applied elementwise across sectors).

## Empirical Usage

### Four-Factor US Output Decomposition (2017 to 2022)

Total nominal US gross output expanded from ``34.47`` trillion USD in 2017 to ``46.63`` trillion USD in 2022 (``+12.17`` trillion USD; geometric-mean sectoral ratio ``1.4025`` in `sr_mult`, factoring cleanly into ``r_L \approx 1.0481`` and ``r_y \approx 1.3381``). Splitting final demand into aggregate level (`:fd_level`), within-category product mix (`:fd_mix`), and BEA category shares (`:fd_destination`) isolates macro demand expansion from supply-chain deepening and post-pandemic composition shifts:

```@example io_sda
sr_4f = sda(io17, io22; factors=[:technology, :fd_level, :fd_mix, :fd_destination])
@assert isapprox(sum(sr_4f.residual), 0.0; atol=1e-6)
report(sr_4f)
```

Aggregate final-demand growth (`:fd_level`, roughly ``+11.35`` trillion USD) explains the lion's share of nominal gross-output expansion, reinforced by intermediate input deepening (`:technology`, roughly ``+0.97`` trillion USD), while product-mix shifts (`:fd_mix`, ``-146.5`` billion USD) and category composition shifts (`:fd_destination`, ``-4.9`` billion USD) exert modest offsetting effects with zero residual.

### US Industrial Carbon Decomposition (2017 to 2022)

Although nominal US gross output rose sharply between 2017 and 2022, total industrial ``\text{CO}_2`` emissions declined by ``115.5\text{ MMT}`` (from ``3{,}827.6`` to ``3{,}712.1\text{ MMT CO}_2``). Decomposing emissions into intensity, technology, final-demand level, and product mix clarifies the countervailing forces:

```@example io_sda
sr_co2_4f = sda(io17, io22; on="CO2",
                factors=[:intensity, :technology, :fd_level, :fd_mix])
@assert isapprox(sr_co2_4f.residual[1], 0.0; atol=1e-6)
report(sr_co2_4f)
```

Lower direct emission intensities (`:intensity`, ``-1{,}404.5\text{ MMT}``) and a slight shift toward less carbon-intensive final goods (`:fd_mix`, ``-14.2\text{ MMT}``) more than offset higher final-demand volume (`:fd_level`, ``+1{,}080.8\text{ MMT}``) and intermediate input shifts (`:technology`, ``+222.5\text{ MMT}``). Because the BEA tables are valued in nominal dollars, the `:intensity` term reflects both physical decarbonization (such as gas-and-renewables substitution in Utilities) and 2017–2022 output price inflation.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:additive` | Two-polar decomposition form: `:additive` (any valid factor list) or `:multiplicative` (two-factor output only). |
| `factors` | `Union{Vector{Symbol},Nothing}` | `nothing` | Ordered determinants (`[:technology, :final_demand]` for output; `[:intensity, :technology, :final_demand]` for extensions). |
| `on` | `Union{Symbol,AbstractString}` | `:output` | Target indicator: `:output` (gross output ``x = L y``) or a satellite extension name (``e = S L y``). |

Valid determinant symbols in `factors`: `:technology`, `:final_demand` (alias `:fd`), `:fd_level`, `:fd_mix`, `:fd_destination`, and `:intensity` (alias `:emission_intensity`, valid only when `on` names a satellite extension).

## Stored Results

| Result Type | Key Fields | Accessors |
|---|---|---|
| `SDAResult{T}` | `effects::Dict{Symbol,Vector{T}}`, `total::Vector{T}`, `residual::Vector{T}`, `method::Symbol`, `on::Any`, `factors::Vector{Symbol}` | `report`, `plot_result`, `Tables.jl`, `save_model` |

## Methodology

### Equivalence to Exact All-Permutation Averages

For a ``K``-factor multiplicative identity, there exist ``K!`` exact sequential switching decompositions. [dietzenbacher_los1998](@citet) demonstrated that the average of just two diametrically opposite polar paths (``1 \to K`` and ``K \to 1``) closely tracks the full ``K!``-permutation average at ``O(K)`` cost while guaranteeing exact adding-up (zero residual) for every ``K \ge 2`` [miller_blair_2009](@cite).

Because factor order enters the two-polar average when ``K \ge 3``, `sda` preserves the caller's exact `factors` ordering in `SDAResult.factors` and evaluates both polar paths along that sequence. For tables with ``n > 8`` sectors such as the 15-sector BEA accounts, `report` displays summary rows (`Sum`, `Mean`, `Min`, `Max` for additive decompositions; `Geo. Mean` for multiplicative ratios), while `SDAResult.effects` and `Tables.jl` expose all 15 sectoral entries individually.

### Error Diagnostics

`sda` validates table compatibility and factor coherence before inverting either Leontief matrix:

- Mismatched sector counts (`length(io0.x) != length(io1.x)`) throw `ArgumentError`.
- Invalid `method` tokens outside `(:additive, :multiplicative)`, or requesting `method = :multiplicative` outside the two-factor output model (`on = :output`, `factors = [:technology, :final_demand]`), throw `ArgumentError`.
- Incoherent factor combinations—omitting `:technology`, combining `:final_demand` with `:fd_level`/`:fd_mix`/`:fd_destination`, passing `:fd_destination` without both `:fd_level` and `:fd_mix`, passing `:intensity` with `on = :output`, omitting `:intensity` when `on` names an extension, or passing duplicate or unknown factor symbols—throw descriptive `ArgumentError`s.
- Requesting `:fd_destination` when a nonzero final-demand column sums exactly to zero throws `ArgumentError`, directing callers to `:fd_mix` without `:fd_destination`.
- Missing satellite accounts on either `io0` or `io1` throw `ArgumentError` listing available extensions.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Leontief Demand-Driven Analysis](@ref leontief_demand), [Environmentally Extended Accounts](@ref environmental_accounts), [Multi-Regional Input-Output Systems](@ref mrio_systems), [Input-Output Analysis API](@ref api_io).
