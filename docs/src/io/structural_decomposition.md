# [Structural Decomposition Analysis](@id structural_decomposition)

Structural decomposition analysis (SDA) attributes observed changes in sectoral gross output or embodied environmental stressors between two input-output tables to underlying shifts in production technology, final-demand volume, product mix, category composition, and direct emission intensity [dietzenbacher_los1998](@cite). This page documents the Dietzenbacher–Los two-polar additive and multiplicative decomposition engine (`sda`, `SDAResult`).

```@setup io_sda
using MacroEconometricModels, DataFrames, LinearAlgebra, Random
rng = Xoshiro(202605)

# Period-0 two-sector economy with two final-demand categories (Consumption and Investment)
Z0 = [150.0 500.0;
      200.0 100.0]
Y0 = [250.0 100.0;
     1100.0 600.0]
x0 = vec(sum(Z0; dims=2)) .+ vec(sum(Y0; dims=2))
va0 = reshape(x0 .- vec(sum(Z0; dims=1)), 1, 2)
io0 = IOData(Z0, Y0, va0;
             sectors=["Agriculture", "Manufacturing"],
             fd_cats=["Consumption", "Investment"],
             va_cats=["ValueAdded"], unit="Billion USD", year=2015)
add_extension!(io0, "CO2", [40.0 160.0]; stressors=["CO2"], unit=["Mt"])

# Period-1 table: efficiency gains in intermediate use, lower carbon intensity, higher investment share
Z1 = Z0 .* [0.94 0.98;
            1.02 0.95]
Y1 = [275.0 135.0;
     1180.0 740.0]
x1 = vec(sum(Z1; dims=2)) .+ vec(sum(Y1; dims=2))
va1 = reshape(x1 .- vec(sum(Z1; dims=1)), 1, 2)
io1 = IOData(Z1, Y1, va1;
             sectors=["Agriculture", "Manufacturing"],
             fd_cats=["Consumption", "Investment"],
             va_cats=["ValueAdded"], unit="Billion USD", year=2024)
add_extension!(io1, "CO2", [36.0 148.0]; stressors=["CO2"], unit=["Mt"])
```

## Syntax

```julia
# Additive multi-factor output or emission SDA (Dietzenbacher-Los two-polar average)
sr = sda(io0, io1; method=:additive, factors=nothing, on=:output)

# Multiplicative two-factor Fisher output SDA
sr = sda(io0, io1; method=:multiplicative, factors=[:technology, :final_demand], on=:output)
```

## Quick Start

Run the default two-factor additive gross-output decomposition (`[:technology, :final_demand]`):

```@example io_sda
sr_base = sda(io0, io1)
report(sr_base)
```

Decompose the change in total `CO2` emissions into intensity, technology, and final-demand effects:

```@example io_sda
sr_co2 = sda(io0, io1; on="CO2", factors=[:intensity, :technology, :final_demand])
report(sr_co2)
```

Decompose gross-output growth using the multiplicative two-polar Fisher ratio form:

```@example io_sda
sr_mult = sda(io0, io1; method=:multiplicative)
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
- ``d \in \mathbb{R}^{n_{\text{fd}}}`` (`:fd_destination`) holds category shares of total final demand (such as consumption versus investment).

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

### Four-Factor Output Decomposition with Final-Demand Categories

Splitting final demand into aggregate volume (`:fd_level`), within-category product mix (`:fd_mix`), and category composition (`:fd_destination`) separates macro expansion from structural shifts between consumption and investment:

```@example io_sda
sr_4f = sda(io0, io1; factors=[:technology, :fd_level, :fd_mix, :fd_destination])
report(sr_4f)
```

Aggregate final-demand growth (`:fd_level`) accounts for the bulk of output expansion in both sectors, while investment-heavy category reallocation (`:fd_destination`) shifts demand toward Manufacturing and efficiency gains in intermediate input coefficients (`:technology`) modestly reduce gross output requirements per unit of final demand.

### Environmentally Extended Emission Decomposition

Combining the `CO2` satellite account with disaggregated final-demand determinants decomposes total carbon changes into cleaner production technology (`:intensity`), inter-industry supply-chain structure (`:technology`), aggregate final-demand volume (`:fd_level`), and product composition (`:fd_mix`):

```@example io_sda
sr_co2_4f = sda(io0, io1; on="CO2",
                factors=[:intensity, :technology, :fd_level, :fd_mix])
report(sr_co2_4f)
```

Lower direct emission intensities (`:intensity`) and tighter intermediate coefficients (`:technology`) more than offset the carbon upward pressure from rising aggregate final demand (`:fd_level`), yielding a net decline in economy-wide CO2 emissions with zero residual.

### Programmatic Table Extraction

`SDAResult` implements the `Tables.jl` interface directly so per-factor, per-sector contributions can be exported to a `DataFrame` or CSV for downstream tables:

```@example io_sda
DataFrame(sr_4f)
```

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

For a ``K``-factor multiplicative identity, there exist ``K!`` exact sequential switching decompositions. [dietzenbacher_los1998](@citet) demonstrated that the average of just two diametrically opposite polar paths (``1 \to K`` and ``K \to 1``) closely tracks the full ``K!``-permutation Shapley–Sun average at ``O(K)`` cost while guaranteeing exact adding-up (zero residual) for every ``K \ge 2`` [miller_blair_2009](@cite).

Because factor order enters the two-polar average when ``K \ge 3``, `sda` preserves the caller's exact `factors` ordering in `SDAResult.factors` and evaluates both polar paths along that sequence. Zero-denominator categories (such as an empty final-demand column) map cleanly to zero shares without introducing `NaN`s.

### Error Diagnostics

`sda` validates table compatibility and factor coherence before inverting either Leontief matrix:

- Mismatched sector counts (`length(io0.x) != length(io1.x)`) throw `ArgumentError`.
- Invalid `method` tokens outside `(:additive, :multiplicative)`, or requesting `method = :multiplicative` outside the two-factor output model (`on = :output`, `factors = [:technology, :final_demand]`), throw `ArgumentError`.
- Incoherent factor combinations—omitting `:technology`, combining `:final_demand` with `:fd_level`/`:fd_mix`/`:fd_destination`, passing `:fd_destination` without both `:fd_level` and `:fd_mix`, passing `:intensity` with `on = :output`, omitting `:intensity` when `on` names an extension, or passing duplicate or unknown factor symbols—all throw descriptive `ArgumentError`s.
- Missing satellite accounts on either `io0` or `io1` throw `ArgumentError` listing available extensions.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Leontief Demand-Driven Analysis](@ref leontief_demand), [Environmentally Extended Accounts](@ref environmental_accounts), [Multi-Regional Input-Output Systems](@ref mrio_systems), [Input-Output Analysis API](@ref api_io).
