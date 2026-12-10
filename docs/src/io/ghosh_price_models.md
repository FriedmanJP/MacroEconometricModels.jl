# [Supply-Side Price Pass-Through](@id ghosh_price_models)

Supply-side allocation coefficients and cost-push price duals quantify how primary-input cost shocks, wage increases, and sectoral production taxes propagate downstream through intermediate input chains [ghosh1958](@cite), [leontief1936](@cite). This page documents allocation coefficients (`allocation_coefficients`), the Ghosh output-allocation inverse (`ghosh_inverse`, `ghosh`, `GhoshModel`), and the Leontief and Ghosh price pass-through models (`io_price_model`, `PriceModelResult`).

```@setup io_ghosh
using MacroEconometricModels, DataFrames, LinearAlgebra, Random
rng = Xoshiro(202602)

io = load_example(:wiot)

# Calibrated three-sector economy for upstream energy cost-push analysis
Z3 = [ 90.0 130.0  40.0;
       30.0 210.0 120.0;
       20.0  80.0 160.0]
Y3 = reshape([140.0, 340.0, 440.0], 3, 1)
x3 = vec(sum(Z3; dims=2)) .+ vec(sum(Y3; dims=2))
va3 = reshape(x3 .- vec(sum(Z3; dims=1)), 1, 3)
io3 = IOData(Z3, Y3, va3;
             sectors=["Energy", "Manufacturing", "Services"],
             fd_cats=["FinalDemand"], va_cats=["ValueAdded"],
             unit="Billion USD", year=2024, source="Calibrated 3-sector")
```

## Syntax

```julia
# Supply-side allocation coefficients and Ghosh inverse
B  = allocation_coefficients(io)
G  = ghosh_inverse(io)
gm = ghosh(io)

# Cost-push price pass-through (Leontief column dual or Ghosh supply dual)
pr = io_price_model(io; dva=nothing, dtax=nothing, mode=:leontief)
```

## Quick Start

Construct the supply-driven Ghosh model on the bundled two-sector input-output benchmark (`load_example(:wiot)`):

```@example io_ghosh
gm = ghosh(io)
report(gm)
```

Propagate a 10-percentage-point primary-cost shock in Agriculture through the Leontief cost-push price dual:

```@example io_ghosh
pr_agri = io_price_model(io; dva=Dict("Agriculture" => 0.10))
report(pr_agri)
```

Evaluate an upstream production tax in Energy in the calibrated three-sector value table:

```@example io_ghosh
pr_tax = io_price_model(io3; dtax=Dict("Energy" => 0.15))
report(pr_tax)
```

## Model Specification

In a column-oriented `IOData` table with intermediate flows ``Z``, value added ``V``, and gross output ``x``, the **Ghosh allocation matrix** divides each row of ``Z`` by supplying-sector gross output ``x_i`` so entry ``B_{ij}`` gives the share of sector ``i``'s sales absorbed by sector ``j`` [ghosh1958](@cite):

```math
B = \hat{x}^{-1} Z, \qquad G = (I - B)^{-1}, \qquad x' = v_{\text{tot}}' G, \qquad G = \hat{x}^{-1} L \hat{x}
```

where:
- ``B \in \mathbb{R}^{n \times n}`` is the output-allocation coefficients matrix (`allocation_coefficients`),
- ``G = (I - B)^{-1}`` is the Ghosh inverse (`ghosh_inverse`) whose entry ``G_{ij}`` measures gross output generated in sector ``j`` per unit of primary value added entering sector ``i``,
- ``v_{\text{tot}} = V'\mathbf{1}`` is the length-``n`` vector of total sectoral value added,
- ``L = (I - A)^{-1}`` is the Leontief inverse, linked to ``G`` by the exact similarity transform ``G = \hat{x}^{-1} L \hat{x}``.

In value-table normalization, base sectoral prices equal unity (``p_0 = \mathbf{1}``) because column accounting requires ``\mathbf{1}' = \mathbf{1}' A + v'``, where ``v_j = (\sum_f V_{fj}) / x_j`` is the direct primary-input cost share. Under fixed input quantities and full cost pass-through, a primary-cost or production-tax perturbation ``\Delta v = \Delta v_{\text{va}} + \Delta v_{\text{tax}}`` yields the Leontief cost-push price dual (`mode = :leontief`), while the descriptive Ghosh price dual (`mode = :ghosh`) applies ``(I - B)^{-1}`` directly [miller_blair_2009](@cite):

```math
\Delta p^{\text{leontief}} = (I - A')^{-1} \Delta v = L' \Delta v, \qquad \Delta p^{\text{ghosh}} = (I - B)^{-1} \Delta v = G \Delta v, \qquad p = \mathbf{1} + \Delta p
```

where:
- ``\Delta v \in \mathbb{R}^n`` is the combined per-unit primary-cost shock (`dva + dtax`),
- ``\Delta p \in \mathbb{R}^n`` is the vector of sectoral price changes relative to unit base prices,
- ``p = \mathbf{1} + \Delta p`` is the post-shock sectoral price index vector.

## Empirical Usage

### Supply-Side Ghosh Allocation Matrix

The Ghosh inverse `gm.G` summarizes how primary inputs entering an upstream industry flow forward into downstream sectoral output. Inspecting `ghosh(io3)` on the three-sector table shows that Energy has the largest downstream row sum because a substantial share of Energy output is sold as an intermediate input to Manufacturing and Services:

```@example io_ghosh
gm3 = ghosh(io3)
report(gm3)
```

Because ``G = \hat{x}^{-1} L \hat{x}``, the diagonal entries of `gm3.G` match the diagonal entries of `leontief(io3).L` identically, while off-diagonal entries rescale upstream-to-downstream linkages by relative sector sizes ``x_j / x_i``.

### Cost-Push Pass-Through and Combined Tax Shocks

`io_price_model` accepts both value-added cost shocks (`dva`) and production-tax wedges (`dtax`) as either length-``n`` vectors or `Dict` mappings keyed by sector name or index. Combining a 15-percentage-point Energy excise tax with a 5-percentage-point Manufacturing wage-cost increase propagates downstream into all three sectors:

```@example io_ghosh
pr_combo = io_price_model(io3;
                          dva=Dict("Manufacturing" => 0.05),
                          dtax=Dict("Energy" => 0.15),
                          mode=:leontief)
report(pr_combo)
```

![Cost-push price pass-through under an Agriculture primary-cost shock](../assets/plots/io_price_model.svg)
![Cost-push price pass-through under an Agriculture primary-cost shock (dark)](../assets/plots/io_price_model_dark.svg)

Under the Leontief cost-push dual, the 15-percentage-point Energy tax amplifies to more than 19% in Energy's own output price via self-input feedback (`Z3[1,1] = 90`), spills substantially into energy-intensive Manufacturing (`13.6%`), and passes moderately into Services (`4.4%`).

### Comparing Leontief and Ghosh Price Duals

Switching `mode = :ghosh` computes the descriptive Ghosh supply dual ``\Delta p = (I - B)^{-1} \Delta v``. Comparing both duals under the same Energy shock illustrates the row-versus-column weighting difference:

```@example io_ghosh
pr_ghosh = io_price_model(io3; dtax=Dict("Energy" => 0.15), mode=:ghosh)
report(pr_ghosh)
```

Whereas `mode = :leontief` weights indirect cost transmission by each downstream buyer's cost share ``A_{ij} = Z_{ij} / x_j`` (so a cost increase in a small input raises downstream prices only in proportion to its cost share), `mode = :ghosh` weights transmission by sales shares ``B_{ij} = Z_{ij} / x_i``.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `dva` | `Union{AbstractVector,AbstractDict,Nothing}` | `nothing` | Length-`n` vector or `Dict(sector => Δ)` of primary value-added cost-coefficient shocks (zeros when `nothing`). |
| `dtax` | `Union{AbstractVector,AbstractDict,Nothing}` | `nothing` | Length-`n` vector or `Dict(sector => Δ)` of production-tax wedges added directly to `dva`. |
| `mode` | `Symbol` | `:leontief` | Price dual operator: `:leontief` (cost-push dual ``(I - A')^{-1}``) or `:ghosh` (supply-side dual ``(I - B)^{-1}``). |

## Stored Results

| Result Type | Key Fields | Accessors |
|---|---|---|
| `GhoshModel{T}` | `B::Matrix{T}`, `G::Matrix{T}`, `x::Vector{T}`, `io::IOData{T}` | `report`, `Tables.jl`, `coeftable`, `save_model` |
| `PriceModelResult{T}` | `dp::Vector{T}`, `p::Vector{T}`, `dv::Vector{T}`, `mode::Symbol`, `sectors::Vector{String}` | `report`, `plot_result`, `save_model` |

## Methodology

### Economic Interpretation of the Ghosh Dual

Although [ghosh1958](@citet) originally proposed ``x' = v' (I - B)^{-1}`` as a quantity model driven by primary-input availability, [oosterhaven1988](@citet) demonstrated that holding allocation shares ``B`` fixed while quantities vary implies implausible perfect substitutability across inputs (production could proceed without essential raw materials). Reinterpreting the Ghosh system as a **price** model under fixed physical quantities resolves that critique and links directly to the Leontief cost-push dual through the base-year value identity [miller_blair_2009](@cite). For empirical cost-push inflation and tax incidence studies, prefer the default `mode = :leontief` because ``(I - A')^{-1}`` preserves exact unit-cost accounting under zero substitution.

### Numerical Inversion and Guarded Reciprocals

`allocation_coefficients` scales rows of ``Z`` by the guarded reciprocal ``\hat{x}^{-1}`` (`0 ↦ 0`), preventing `NaN` propagation on inactive sectors. `io_price_model` solves `(I - A')` or `(I - B)` through `robust_inv` so near-singular or degenerate tables fall back cleanly to a minimum-norm pseudo-inverse.

### Error Diagnostics

- `io_price_model` throws `ArgumentError` if `mode` is neither `:leontief` nor `:ghosh`.
- Passing a shock vector whose length differs from `length(io.x)` throws `ArgumentError` reporting the actual and expected dimensions.
- Passing a `Dict` key in `dva` or `dtax` that does not resolve to a unique sector in `io.sectors` throws `ArgumentError`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Leontief Demand-Driven Analysis](@ref leontief_demand), [Sectoral Linkage Analysis](@ref sectoral_linkages), [Macroeconomic Production Networks](@ref baqaee_farhi_aggregation), [Nonlinear Network Equilibrium](@ref nonlinear_network_equilibrium), [Input-Output Analysis API](@ref api_io).
