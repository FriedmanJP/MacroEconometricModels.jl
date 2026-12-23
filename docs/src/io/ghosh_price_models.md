# [Supply-Side Price Pass-Through](@id ghosh_price_models)

Supply-side allocation coefficients and cost-push price duals quantify how primary-input cost shocks, wage increases, and sectoral production taxes propagate downstream through intermediate input chains [ghosh1958](@cite), [leontief1936](@cite). This page documents allocation coefficients (`allocation_coefficients`), the Ghosh output-allocation inverse (`ghosh_inverse`, `ghosh`, `GhoshModel`), and the Leontief and Ghosh price pass-through models (`io_price_model`, `PriceModelResult`) on the bundled 15-sector US Bureau of Economic Analysis (BEA) 2022 accounts [bea_io2024](@cite).

## Syntax

```julia
# Supply-side allocation coefficients and Ghosh inverse
B  = allocation_coefficients(io)
G  = ghosh_inverse(io; check_productive=true)
gm = ghosh(io; check_productive=true)

# Cost-push price pass-through (Leontief column dual or Ghosh price dual)
pr = io_price_model(io; dva=nothing, dtax=nothing, mode=:leontief,
                    check_productive=true)
```

## Quick Start

Construct the supply-driven Ghosh model on the bundled US BEA 15-sector 2022 accounts (`load_example(:bea_io)`):

```@example io_ghosh
using MacroEconometricModels

io = load_example(:bea_io)
gm = ghosh(io)
report(gm)
```

Propagate a 10-percentage-point primary-cost increase in Utilities through the Leontief cost-push price dual:

```@example io_ghosh
pr_util = io_price_model(io; dva=Dict("Utilities" => 0.10))
report(pr_util)
```

Evaluate a 15-percentage-point extraction tax in Mining across downstream US industries:

```@example io_ghosh
pr_mine = io_price_model(io; dtax=Dict("Mining" => 0.15))
report(pr_mine)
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

In value-table normalization, base sectoral prices equal unity (``p_0 = \mathbf{1}``) because column accounting requires ``\mathbf{1}' = \mathbf{1}' A + v'``, where ``v_j = (\sum_f V_{fj}) / x_j`` is the direct primary-input cost share. Under fixed physical input quantities and full cost pass-through, a primary-cost or production-tax perturbation ``\Delta v = \Delta v_{\text{va}} + \Delta v_{\text{tax}}`` yields the Leontief cost-push price dual (`mode = :leontief`) and the similarity-transformed Ghosh price dual (`mode = :ghosh`) [miller_blair_2009](@cite):

```math
\Delta p^{\text{leontief}} = (I - A')^{-1} \Delta v = L' \Delta v, \qquad \Delta p^{\text{ghosh}} = \hat{x}^{-1} (I - B')^{-1} \hat{x}\, \Delta v = \hat{x}^{-1} G' \hat{x}\, \Delta v, \qquad p = \mathbf{1} + \Delta p
```

where:
- ``\Delta v \in \mathbb{R}^n`` is the combined per-unit primary-cost shock (`dva + dtax`),
- ``\Delta p \in \mathbb{R}^n`` is the vector of sectoral price changes relative to unit base prices,
- ``p = \mathbf{1} + \Delta p`` is the post-shock sectoral price index vector.

Because ``B' = \hat{x} A' \hat{x}^{-1}``, the similarity transform implies ``\hat{x}^{-1} G' \hat{x} = L'``, so both price duals produce identical price changes ``\Delta p^{\text{ghosh}} = \Delta p^{\text{leontief}}`` and preserve unit base prices ``\hat{x}^{-1} G' \hat{x} v = \mathbf{1}``.

## Empirical Usage

### Upstream Energy and Resource Cost-Push Pass-Through

`io_price_model` accepts both value-added cost shocks (`dva`) and production-tax wedges (`dtax`) as either length-``n`` vectors or `Dict` mappings keyed by sector name or index. Combining a 15-percentage-point Mining tax with a 10-percentage-point Utilities primary-cost increase captures economy-wide downstream cost transmission across the 2022 US supply chain:

```@example io_ghosh
pr_combo = io_price_model(io;
                          dva=Dict("Utilities" => 0.10),
                          dtax=Dict("Mining" => 0.15),
                          mode=:leontief)
fig = plot_result(pr_combo)
report(pr_combo)
```

![Illustrative cost-push price pass-through profile under a primary-cost shock](../assets/plots/io_price_model.svg)
![Illustrative cost-push price pass-through profile under a primary-cost shock (dark)](../assets/plots/io_price_model_dark.svg)

Self-input feedback amplifies the direct wedges to roughly `+17.4%` in Mining and `+12.1%` in Utilities. Downstream cost transmission falls heaviest on goods-producing industries—Manufacturing (`+2.3%`), Construction (`+0.9%`), and Agriculture (`+0.8%`)—while service industries with small direct energy shares absorb smaller price increases.

### Equivalence of Leontief and Ghosh Price Duals

Switching `mode = :ghosh` evaluates the Ghosh price dual ``\Delta p = \hat{x}^{-1} G' \hat{x}\, \Delta v`` directly from allocation coefficients ``B`` and output weights ``x``. Confirming numerical agreement with `pr_combo` illustrates the exact duality linking cost-push Leontief pricing and fixed-quantity Ghosh pricing:

```@example io_ghosh
pr_ghosh = io_price_model(io;
                          dva=Dict("Utilities" => 0.10),
                          dtax=Dict("Mining" => 0.15),
                          mode=:ghosh)
@assert isapprox(pr_ghosh.dp, pr_combo.dp; atol=1e-10)
report(pr_ghosh)
```

Notice that `pr_ghosh.dp` reproduces `pr_combo.dp` to machine precision across all 15 US industries while displaying identical unit-base price indices `p`.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `check_productive` | `Bool` | `true` | Validate Hawkins–Simon productivity (``\rho(A) < 1`` or ``\rho(B) < 1``) before LU inversion. |
| `dva` | `Union{AbstractVector,AbstractDict,Nothing}` | `nothing` | Length-`n` vector or `Dict(sector => Δ)` of primary value-added cost-coefficient shocks (zeros when `nothing`). |
| `dtax` | `Union{AbstractVector,AbstractDict,Nothing}` | `nothing` | Length-`n` vector or `Dict(sector => Δ)` of production-tax wedges added directly to `dva`. |
| `mode` | `Symbol` | `:leontief` | Price dual operator: `:leontief` (``L' \Delta v``) or `:ghosh` (similarity-transformed ``\hat{x}^{-1} G' \hat{x}\, \Delta v``). |

## Stored Results

| Result Type | Key Fields | Accessors |
|---|---|---|
| `GhoshModel{T}` | `B::Matrix{T}`, `G::Matrix{T}`, `x::Vector{T}`, `io::IOData{T}` | `report`, `Tables.jl`, `coeftable`, `save_model` |
| `PriceModelResult{T}` | `dp::Vector{T}`, `p::Vector{T}`, `dv::Vector{T}`, `mode::Symbol`, `sectors::Vector{String}` | `report`, `plot_result`, `save_model` |

## Methodology

### Quantity Critique Versus Price-Dual Equivalence

Although [ghosh1958](@citet) originally proposed ``x' = v' (I - B)^{-1}`` as a quantity model driven by primary-input availability, [oosterhaven1988](@citet) demonstrated that holding allocation shares ``B`` fixed while varying quantities implies implausible perfect input substitutability (allowing output to expand without essential raw materials). Reinterpreting the Ghosh system as a **price** model under fixed physical quantities removes that critique and restores exact mathematical equivalence with the Leontief cost-push dual through the similarity relation ``\hat{x}^{-1} G' \hat{x} = L'`` [miller_blair_2009](@cite).

### Numerical Inversion and Guarded Reciprocals

`allocation_coefficients` scales rows of ``Z`` by the guarded reciprocal ``\hat{x}^{-1}`` (`0 ↦ 0`), preventing `NaN` propagation on inactive sectors. Both `ghosh_inverse` and `io_price_model` validate finiteness, spectral radius, and LU nonsingularity without silent pseudo-inverse fallback when `check_productive = true`. Under `mode = :ghosh`, inactive zero-output sectors (`x[i] == 0`) explicitly map ``\Delta p_i = \Delta v_i`` to preserve exact equivalence with ``L' \Delta v``.

### Error Diagnostics

- `ghosh`, `ghosh_inverse`, and `io_price_model` throw `ArgumentError` on singular, non-finite, or non-productive systems when `check_productive = true`.
- `io_price_model` throws `ArgumentError` if `mode` is neither `:leontief` nor `:ghosh`.
- Passing a shock vector whose length differs from `length(io.x)` throws `ArgumentError` reporting actual and expected dimensions.
- Passing a `Dict` key in `dva` or `dtax` that does not resolve to a unique sector in `io.sectors` throws `ArgumentError`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Leontief Demand-Driven Analysis](@ref leontief_demand), [Sectoral Linkage Analysis](@ref sectoral_linkages), [Macroeconomic Production Networks](@ref baqaee_farhi_aggregation), [Nonlinear Network Equilibrium](@ref nonlinear_network_equilibrium), [Input-Output Analysis API](@ref api_io).
