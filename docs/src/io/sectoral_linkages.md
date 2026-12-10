# [Sectoral Linkage Analysis](@id sectoral_linkages)

Structural linkage metrics identify economically central industries, bottleneck suppliers, and granular concentration risk in inter-industry production networks [rasmussen1956](@cite), [hirschman1958](@cite), [gabaix2011](@cite). This page documents Rasmussen backward and forward dispersion indices (`io_linkages`, `key_sectors`), the Dietzenbacher–Lahr hypothetical extraction taxonomy (`hypothetical_extraction`), and network topology diagnostics including Domar weights, Herfindahl concentration, and average propagation lengths (`io_network_stats`).

```@setup io_link
using MacroEconometricModels, DataFrames, LinearAlgebra, Random
rng = Xoshiro(202603)

io = load_example(:wiot)

# Calibrated four-sector production network spanning key, backward, forward, and weak quadrants
Z4 = [ 40.0  90.0  70.0  20.0;
       30.0 160.0 130.0  50.0;
       20.0  70.0 140.0  60.0;
       10.0  20.0  30.0  40.0]
Y4 = reshape([100.0, 230.0, 260.0, 200.0], 4, 1)
x4 = vec(sum(Z4; dims=2)) .+ vec(sum(Y4; dims=2))
va4 = reshape(x4 .- vec(sum(Z4; dims=1)), 1, 4)
io4 = IOData(Z4, Y4, va4;
             sectors=["Energy", "Materials", "Manufacturing", "Services"],
             fd_cats=["FinalDemand"], va_cats=["ValueAdded"],
             unit="Billion USD", year=2024, source="Calibrated 4-sector")
```

## Syntax

```julia
# Rasmussen dispersion indices and quadrant classification
lk = io_linkages(io; forward=:ghosh)
ks = key_sectors(io)

# Dietzenbacher-Lahr hypothetical extraction
ex = hypothetical_extraction(io, sectors; mode=:complete, share=1.0, region=nothing)

# Network concentration, centralities, and average propagation lengths
ns = io_network_stats(io)
```

## Quick Start

Classify sectors of the bundled benchmark table (`load_example(:wiot)`) into Rasmussen linkage quadrants:

```@example io_link
lk = io_linkages(io; forward=:ghosh)
report(lk)
```

Quantify the economy-wide output loss from hypothetically extracting Manufacturing:

```@example io_link
ex = hypothetical_extraction(io, "Manufacturing"; mode=:complete)
report(ex)
```

Compute Domar weights, Herfindahl concentration, upstreamness, downstreamness, and weighted degrees:

```@example io_link
ns = io_network_stats(io)
report(ns)
```

## Model Specification

Given the Leontief inverse ``L = (I - A)^{-1}`` and Ghosh inverse ``G = (I - B)^{-1}``, Rasmussen power-of-dispersion (backward) and sensitivity-of-dispersion (forward) indices normalize sectoral linkage totals by their cross-sector averages [rasmussen1956](@cite), [hirschman1958](@cite):

```math
b_j = \sum_{i=1}^{n} L_{ij}, \qquad f_i = \sum_{j=1}^{n} G_{ij}, \qquad U_j = \frac{b_j}{\frac{1}{n}\sum_{k=1}^{n} b_k}, \qquad U_i^{\text{fwd}} = \frac{f_i}{\frac{1}{n}\sum_{k=1}^{n} f_k}
```

where:
- ``b_j`` (`backward`) is sector ``j``'s backward linkage (column sum of ``L``),
- ``f_i`` (`forward`) is sector ``i``'s forward linkage (row sum of ``G`` when `forward = :ghosh`, or row sum of ``L`` when `forward = :leontief`),
- ``U_j`` (`Ui`) and ``U_i^{\text{fwd}}`` (`Uj`) are normalized dispersion indices partitioning industries into `:key` (``U_i > 1, U_j > 1``), `:backward` (``U_i > 1, U_j \le 1``), `:forward` (``U_i \le 1, U_j > 1``), and `:weak` (``U_i \le 1, U_j \le 1``).

Hypothetical extraction measures the gross-output loss ``\Delta x = x - (I - A_e)^{-1} y_e`` when a target subset ``K \subset \{1, \ldots, n\}`` has its intermediate linkages and/or final demand scaled by ``(1 - s)`` for extraction intensity ``s \in (0, 1]`` [dietzenbacher_lahr2013](@cite). Complementary network topology statistics evaluate Domar weights, granular Herfindahl concentration [gabaix2011](@cite), and average propagation lengths [dietzenbacher_romero_bosma2005](@cite):

```math
\lambda_i = \frac{x_i}{\mathrm{GDP}}, \qquad \mathrm{HHI} = \sum_{i=1}^{n} \lambda_i^2, \qquad H_{\text{APL}} = L(L - I), \qquad v_{ij} = \frac{[H_{\text{APL}}]_{ij}}{L_{ij} - \delta_{ij}}
```

where:
- ``\lambda_i`` is sector ``i``'s Domar weight (`x[i] / sum(io.va)`),
- ``\mathrm{HHI}`` is the Herfindahl concentration index governing idiosyncratic shock granularity,
- ``H_{\text{APL}} = \sum_{k=1}^{\infty} k A^k = L(L - I)`` accumulates step-weighted production chains,
- ``v_{ij}`` (`apl[i, j]`) is the average number of production stages linking supplier ``i`` to user ``j`` (zero whenever ``L_{ij} = \delta_{ij}``).

## Empirical Usage

### Rasmussen Quadrant Classification

Evaluating `io_linkages` on the calibrated four-sector network separates upstream raw-material providers from downstream assembly industries:

```@example io_link
lk4 = io_linkages(io4; forward=:ghosh)
report(lk4)
```

![Rasmussen backward versus forward dispersion quadrants](../assets/plots/io_linkages.svg)
![Rasmussen backward versus forward dispersion quadrants (dark)](../assets/plots/io_linkages_dark.svg)

Industries classified as `:key` combine above-average intermediate input demand (`Ui > 1`) with above-average downstream sales dispersion (`Uj > 1`), whereas `:forward` industries such as Energy primarily supply upstream inputs and `:weak` industries such as Services rely predominantly on direct value added and final demand.

### Hypothetical Extraction Taxonomy

`hypothetical_extraction` implements all four Dietzenbacher–Lahr extraction modes (`:complete`, `:backward`, `:forward`, and `:partial`) as well as fractional extraction intensities (`share < 1`). Comparing `:complete`, `:backward`, `:forward`, and `:partial` extraction of Materials highlights how severing upstream purchases versus downstream sales affects aggregate gross output:

```@example io_link
ex_comp = hypothetical_extraction(io4, "Materials"; mode=:complete)
ex_back = hypothetical_extraction(io4, "Materials"; mode=:backward)
ex_fwd  = hypothetical_extraction(io4, "Materials"; mode=:forward)
ex_part = hypothetical_extraction(io4, "Materials"; mode=:partial, share=0.5)
report(ex_comp)
```

```@example io_link
report(ex_part)
```

Notice that `ex_part` (`share = 0.5`) eliminates more than half of the complete-extraction loss because scaling technical coefficients and final demand simultaneously attenuates multi-round feedback nonlinearly through ``(I - A_e)^{-1}``.

### Network Concentration and Propagation Lengths

`io_network_stats` bundles Domar weights, Herfindahl concentration, multiplier dispersion, upstreamness (row sums of ``L``), downstreamness (column sums of ``L``), weighted degrees of ``A``, and the ``n \times n`` average propagation length matrix `apl`:

```@example io_link
ns4 = io_network_stats(io4)
report(ns4)
```

![Sectoral Domar weights and Herfindahl concentration](../assets/plots/io_network_stats.svg)
![Sectoral Domar weights and Herfindahl concentration (dark)](../assets/plots/io_network_stats_dark.svg)

Extracting the average propagation length matrix into a labeled `DataFrame` shows the average number of production stages separating every supplier-user pair:

```@example io_link
DataFrame(hcat(ns4.sectors, round.(ns4.apl; digits=3)),
          vcat(["Supplier"], ns4.sectors))
```

Values near `1.0` indicate predominantly direct bilateral deliveries, whereas larger entries (such as `Energy` supplying `Services` through `Materials` and `Manufacturing`) reflect longer multi-stage supply chains.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `forward` | `Symbol` | `:ghosh` | Forward-linkage inverse in `io_linkages`: `:ghosh` (row sums of `G`) or `:leontief` (row sums of `L`). |
| `mode` | `Symbol` | `:complete` | Dietzenbacher–Lahr extraction mode in `hypothetical_extraction`: `:complete`, `:backward`, `:forward`, or `:partial`. |
| `share` | `Real` | `1.0` | Extraction intensity in `(0, 1]` scaling severed coefficients by `1 - share` (`1.0` = full removal). |
| `region` | `Union{AbstractString,Nothing}` | `nothing` | Extract an entire region block of an MRIO `IOData` table by region name. |

## Stored Results

| Result Type | Key Fields | Accessors |
|---|---|---|
| `LinkageResult{T}` | `backward::Vector{T}`, `forward::Vector{T}`, `Ui::Vector{T}`, `Uj::Vector{T}`, `classification::Vector{Symbol}`, `sectors::Vector{String}` | `report`, `plot_result`, `key_sectors`, `Tables.jl`, `save_model` |
| `ExtractionResult{T}` | `total_loss::T`, `sector_loss::Vector{T}`, `extracted::Vector{Int}`, `mode::Symbol`, `share::T`, `loss_pct_go::T`, `loss_pct_gdp::T` | `report`, `plot_result`, `save_model` |
| `NetworkStatsResult{T}` | `domar::Vector{T}`, `herfindahl::T`, `multipliers::Vector{T}`, `multiplier_dispersion::T`, `apl::Matrix{T}`, `in_degree::Vector{T}`, `out_degree::Vector{T}`, `upstreamness::Vector{T}`, `downstreamness::Vector{T}`, `sectors::Vector{String}` | `report`, `plot_result`, `save_model` |

## Methodology

### Extraction Scaling and APL Invariance

Under `:complete` and `:partial` extraction, `hypothetical_extraction` scales extracted rows and columns of ``A`` by ``(1 - s)`` while ensuring the diagonal self-input block ``A_{KK}`` is scaled exactly once by ``(1 - s)`` rather than twice by ``(1 - s)^2``, matching [dietzenbacher_lahr2013](@citet). Under `:backward`, only columns ``A_{\cdot, K}`` are attenuated (leaving final demand intact); under `:forward`, both rows ``A_{K, \cdot}`` and final demand ``y_K`` are attenuated.

As established by [dietzenbacher_romero_bosma2005](@citet), the average propagation length matrix ``v_{ij} = [L(L-I)]_{ij} / (L_{ij} - \delta_{ij})`` is invariant between the Leontief demand-pull representation and the Ghosh supply-push representation because ``G = \hat{x}^{-1} L \hat{x}`` cancels the diagonal scaling factors in numerator and denominator identically.

### Error Diagnostics

- `io_linkages` throws `ArgumentError` if `forward` is neither `:ghosh` nor `:leontief`.
- `hypothetical_extraction` throws `ArgumentError` if `share` lies outside `(0, 1]`, `mode` is not in `(:complete, :backward, :forward, :partial)`, `sectors` resolves to an empty or out-of-bounds index set, or a specified sector or `region` name is not found on `io`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Leontief Demand-Driven Analysis](@ref leontief_demand), [Supply-Side Price Pass-Through](@ref ghosh_price_models), [Multi-Regional Input-Output Systems](@ref mrio_systems), [Macroeconomic Production Networks](@ref baqaee_farhi_aggregation), [Input-Output Analysis API](@ref api_io).
