# [Sectoral Linkage Analysis](@id sectoral_linkages)

Structural linkage metrics identify economically central industries, bottleneck suppliers, and granular concentration risk in inter-industry production networks [rasmussen1956](@cite), [hirschman1958](@cite), [gabaix2011](@cite). This page documents Rasmussen backward and forward dispersion indices (`io_linkages`, `key_sectors`), the Dietzenbacher–Lahr hypothetical extraction taxonomy (`hypothetical_extraction`), and network topology diagnostics including Domar weights, Herfindahl concentration, and average propagation lengths (`io_network_stats`) on the bundled 15-sector US Bureau of Economic Analysis (BEA) 2022 accounts [bea_io2024](@cite).

## Syntax

```julia
# Rasmussen dispersion indices and quadrant classification
lk = io_linkages(io; forward=:ghosh)
ks = key_sectors(io; forward=:ghosh)

# Dietzenbacher-Lahr hypothetical extraction
ex = hypothetical_extraction(io, sectors; mode=:complete, share=1.0,
                             region=nothing, check_productive=true)

# Network concentration, centralities, and average propagation lengths
ns = io_network_stats(io)
```

## Quick Start

Classify all 15 US BEA industries (`load_example(:bea_io)`) into Rasmussen linkage quadrants:

```@example io_link
using MacroEconometricModels

io = load_example(:bea_io)
lk = io_linkages(io; forward=:ghosh)
report(lk)
```

Quantify the economy-wide output loss from hypothetically extracting Manufacturing:

```@example io_link
ex_mfg = hypothetical_extraction(io, "Manufacturing"; mode=:complete)
report(ex_mfg)
```

Compute Domar weights, Herfindahl concentration, upstreamness, downstreamness, and weighted degrees:

```@example io_link
ns = io_network_stats(io)
fig_link = plot_result(lk)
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

Evaluating `io_linkages` on the 2022 US BEA table cleanly populates all four Rasmussen quadrants: Agriculture, Mining, Manufacturing, and Transportation appear as `:key` sectors; Construction and Arts & Hospitality register as `:backward`-oriented; Utilities, Wholesale Trade, and Professional Services are `:forward`-oriented; and consumer-facing services such as Education & Health, Retail Trade, and Government fall in `:weak`.

![Illustrative Rasmussen backward versus forward dispersion quadrants](../assets/plots/io_linkages.svg)
![Illustrative Rasmussen backward versus forward dispersion quadrants (dark)](../assets/plots/io_linkages_dark.svg)

Switching to `forward = :leontief` replaces row sums of ``G`` with row sums of ``L``, shifting emphasis from sales-share dispersion toward unit-demand upstream sensitivity:

```@example io_link
lk_leo = io_linkages(io; forward=:leontief)
report(lk_leo)
```

### Hypothetical Extraction Taxonomy

`hypothetical_extraction` implements all four Dietzenbacher–Lahr extraction modes (`:complete`, `:backward`, `:forward`, and `:partial`) plus fractional extraction intensities (`share < 1`). Comparing `:backward`, `:forward`, and `:partial` extraction of Utilities (or Manufacturing in Quick Start) separates upstream fuel/input purchases from downstream electricity/water sales to the rest of the US economy:

```@example io_link
ex_back = hypothetical_extraction(io, "Utilities"; mode=:backward)
report(ex_back)
```

```@example io_link
ex_fwd = hypothetical_extraction(io, "Utilities"; mode=:forward)
report(ex_fwd)
```

```@example io_link
ex_part = hypothetical_extraction(io, "Utilities"; mode=:partial, share=0.5)
fig_net = plot_result(ns)
report(ex_part)
```

Complete extraction of US Manufacturing removes roughly ``22.9\%`` of gross output (``41.1\%`` of GDP). For Utilities, `:forward` extraction generates far larger economy-wide output disruption than `:backward` extraction because utilities supply essential intermediate power downstream across virtually all industries, while `share = 0.5` captures the nonlinear attenuation of multi-round feedback through ``(I - A_e)^{-1}``.

### Network Concentration and Propagation Lengths

In the 2022 US production network (`report(ns)` in Quick Start), the Domar-weight Herfindahl index is approximately ``0.335``, led by Finance & Real Estate (``\lambda \approx 0.332``). Upstreamness reports row sums of the Ghosh inverse ``G = (I - B)^{-1}`` (high for Mining, Utilities, and Wholesale Trade), while downstreamness reports column sums of ``L`` (matching open output multipliers). The matrix `ns.apl` stores the ``15 \times 15`` average propagation length matrix separating every supplying and using industry, with values near ``1.0`` indicating direct bilateral deliveries and higher values indicating multi-stage intermediation.

![Illustrative sectoral Domar weights and Herfindahl concentration](../assets/plots/io_network_stats.svg)
![Illustrative sectoral Domar weights and Herfindahl concentration (dark)](../assets/plots/io_network_stats_dark.svg)

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `forward` | `Symbol` | `:ghosh` | Forward-linkage inverse in `io_linkages` and `key_sectors`: `:ghosh` (row sums of `G`) or `:leontief` (row sums of `L`). |
| `mode` | `Symbol` | `:complete` | Dietzenbacher–Lahr extraction mode in `hypothetical_extraction`: `:complete`, `:backward`, `:forward`, or `:partial`. |
| `share` | `Real` | `1.0` | Extraction intensity in `(0, 1]` scaling severed coefficients by `1 - share` (`1.0` = full removal). |
| `region` | `Union{AbstractString,Nothing}` | `nothing` | Extract an entire region block of an MRIO `IOData` table by region name. |
| `check_productive` | `Bool` | `true` | Validate Hawkins–Simon productivity on baseline and extracted technical matrices before LU inversion. |

## Stored Results

| Result Type | Key Fields | Accessors |
|---|---|---|
| `LinkageResult{T}` | `backward::Vector{T}`, `forward::Vector{T}`, `Ui::Vector{T}`, `Uj::Vector{T}`, `classification::Vector{Symbol}`, `sectors::Vector{String}` | `report`, `plot_result`, `key_sectors`, `Tables.jl`, `save_model` |
| `ExtractionResult{T}` | `total_loss::T`, `sector_loss::Vector{T}`, `extracted::Vector{Int}`, `mode::Symbol`, `share::T`, `loss_pct_go::T`, `loss_pct_gdp::T` | `report`, `plot_result`, `save_model` |
| `NetworkStatsResult{T}` | `domar::Vector{T}`, `herfindahl::T`, `multipliers::Vector{T}`, `multiplier_dispersion::T`, `apl::Matrix{T}`, `in_degree::Vector{T}`, `out_degree::Vector{T}`, `upstreamness::Vector{T}`, `downstreamness::Vector{T}`, `sectors::Vector{String}` | `report`, `plot_result`, `save_model` |

## Methodology

### Extraction Scaling and APL Invariance

Under `:complete` and `:partial` extraction, `hypothetical_extraction` scales extracted rows and columns of ``A`` by ``(1 - s)`` while restoring the diagonal self-input block ``A_{KK}`` so it is scaled exactly once by ``(1 - s)`` rather than twice by ``(1 - s)^2`` [dietzenbacher_lahr2013](@cite). Under `:backward`, only columns ``A_{\cdot, K}`` are attenuated (leaving final demand intact); under `:forward`, both rows ``A_{K, \cdot}`` and final demand ``y_K`` are attenuated.

As established by [dietzenbacher_romero_bosma2005](@citet), the average propagation length matrix ``v_{ij} = [L(L-I)]_{ij} / (L_{ij} - \delta_{ij})`` is invariant between the Leontief demand-pull representation and the Ghosh supply-push representation because ``G = \hat{x}^{-1} L \hat{x}`` cancels the diagonal scaling factors in numerator and denominator identically.

### Error Diagnostics

- `io_linkages` and `key_sectors` throw `ArgumentError` if `forward` is neither `:ghosh` nor `:leontief`.
- `hypothetical_extraction` throws `ArgumentError` if `share` lies outside `(0, 1]`, `mode` is not in `(:complete, :backward, :forward, :partial)`, `sectors` resolves to an empty or out-of-bounds index set, a specified sector or `region` name is not found on `io`, or either the baseline or extracted matrix violates Hawkins–Simon productivity when `check_productive = true`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Leontief Demand-Driven Analysis](@ref leontief_demand), [Supply-Side Price Pass-Through](@ref ghosh_price_models), [Multi-Regional Input-Output Systems](@ref mrio_systems), [Macroeconomic Production Networks](@ref baqaee_farhi_aggregation), [Input-Output Analysis API](@ref api_io).
