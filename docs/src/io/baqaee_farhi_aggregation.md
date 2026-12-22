# [Macroeconomic Production Networks](@id baqaee_farhi_aggregation)

Standard-form nested-CES production networks generalize Hulten's first-order aggregation theorem to second-order macroeconomic curvature and factor-price incidence under arbitrary input elasticities of substitution [baqaee_farhi_2019](@cite), [atalay_2017](@cite). This page documents Domar weights (`domar_weights`), nested-CES `ProductionNetwork` calibration (`production_network`), local second-order aggregation (`baqaee_farhi`, `BFLocal`), distributional incidence matrices (`bf_elasticities`, `BFElasticities`), and matrix-free directional curvature (`bf_quadratic`) on the 15-sector US Bureau of Economic Analysis (BEA) 2022 input-output accounts (`:bea_io`, Public Domain) [bea_io2024](@cite).

```@setup io_bf_agg
using MacroEconometricModels, DataFrames, LinearAlgebra, Random
rng = Xoshiro(202608)

io = load_example(:bea_io)

# Authentic two-factor split: Labor (Compensation) vs Capital (GOS + Net Prod. Taxes)
va_mf = vcat(io.va[1:1, :], io.va[2:2, :] .+ io.va[3:3, :])
io_mf = IOData(io.Z, io.Y, va_mf;
               sectors=io.sectors, regions=io.regions,
               fd_cats=io.fd_cats, va_cats=["Labor", "Capital"],
               unit=io.unit, year=io.year, source=io.source)

# Calibrated 15-sector US networks: Cobb-Douglas, complements, substitutes, two-nest
net_cd   = production_network(io; theta=1.0, sigma=1.0)
net_comp = production_network(io; theta=0.5, sigma=0.9)
net_sub  = production_network(io; theta=2.0, sigma=0.9)
net_two  = production_network(io_mf; nests=:two, theta=0.1, epsilon=0.5,
                              eta=0.8, sigma=0.9, factors=:va_cats)
```

## Syntax

```julia
# Base Hulten/Domar sales-to-GDP weights and nested-CES network calibration (row orientation)
lam = domar_weights(io)
net = production_network(io; theta=1.0, sigma=1.0, epsilon=1.0, eta=1.0,
                         nests=:single, factors=:single, mu=1.0, check=true)

# First-order Domar weights, second-order Hessian, and distributional incidence
loc = baqaee_farhi(net; hessian=:auto, elasticities=true)
el  = bf_elasticities(net)
q   = bf_quadratic(net, v)
```

## Quick Start

Calibrate a gross-complements nested-CES `ProductionNetwork` (`theta = 0.5, sigma = 0.9`) from the 15-sector US BEA table (`load_example(:bea_io)`) and inspect its layout and base Domar weights:

```@example io_bf_agg
report(net_comp)
```

Compute the Hulten first-order output elasticities and second-order ``15 \times 15`` Hessian:

```@example io_bf_agg
loc_comp = baqaee_farhi(net_comp)
report(loc_comp)
```

Evaluate general-equilibrium wage and sectoral price incidence on the two-nest, two-factor US network (`Labor` and `Capital`):

```@example io_bf_agg
el_two = bf_elasticities(net_two)
report(el_two)
```

## Model Specification

`production_network` converts a column-oriented `IOData` table **once** into Baqaee–Farhi **row orientation**, where entry ``\tilde{\Omega}_{ij}`` records buyer ``i``'s cost share spent on input ``j`` (`Z[j, i] / x[i]` for intermediate goods and `V[f, i] / x[i]` for primary factors, with household consumption shares ``\beta_j = y_j / \sum_k y_k`` in row 1). Nested CES technologies are represented in standard form by inserting fictitious competitive CES nodes: `nests = :single` uses ``M = n`` producer nodes, whereas `nests = :two` constructs ``M = 3n`` producer nodes separating an outer value-added-versus-intermediates elasticity ``\varepsilon``, an intermediate-bundle elasticity ``\theta``, and an across-factor elasticity ``\eta`` [atalay_2017](@cite), [baqaee_farhi_2019](@cite):

```math
p_i = \frac{\mu_i}{A_i}\left(\sum_{j=1}^{N} \tilde{\Omega}_{ij}\, p_j^{1 - \theta_i}\right)^{\!1/(1 - \theta_i)} \quad (\theta_i \neq 1), \qquad \log p_i = \log \mu_i - \log A_i + \sum_{j=1}^{N} \tilde{\Omega}_{ij}\log p_j \quad (\theta_i = 1)
```

where:
- ``N = 1 + M + F`` indexes the representative household (node `1`), ``M`` producer nodes (`2:M+1`), and ``F`` primary factors (`M+2:N`),
- ``\tilde{\Omega} \in \mathbb{R}^{N \times N}`` is the sparse cost-share matrix (household and producer rows sum to one; factor rows are zero),
- ``\theta_i`` is node ``i``'s CES elasticity of substitution (with ``\theta_1 = \sigma`` for household final consumption),
- ``\mu_i \ge 1`` is producer ``i``'s markup wedge (`1` on fictitious nest nodes; sectoral markups attach to the ``n`` `outer_nodes`), and ``A_i`` is Hicks-neutral productivity.

In an efficient economy (``\mu \equiv 1``), Hulten's theorem fixes the first-order real GDP elasticity at the cost-based Domar weight ``\tilde{\lambda}_j = \mathrm{d}\log Y / \mathrm{d}\log A_j``. To second order, endogenous input reallocation generates a symmetric ``n \times n`` Hessian ``H_{jk} = \partial^2 \log Y / (\partial \log A_j \partial \log A_k)`` and linear general-equilibrium wage and price incidence systems [baqaee_farhi_2019](@cite):

```math
H = \tilde{\Psi}_P' K \tilde{\Psi}_P - X' \frac{\mathrm{d}\log w}{\mathrm{d}\log A}, \qquad \bigl(\operatorname{diag}(\tilde{\Lambda}) + \Gamma\bigr)\frac{\mathrm{d}\log w}{\mathrm{d}\log A} = X, \qquad K = \sum_{i=1}^{M+1} (\theta_i - 1)\tilde{\lambda}_i \bigl(\operatorname{diag}(\tilde{\omega}^{(i)}) - \tilde{\omega}^{(i)}\tilde{\omega}^{(i)\prime}\bigr)
```

where:
- ``\tilde{\Psi} = (I - \tilde{\Omega})^{-1}`` is the cost-based Leontief inverse, with ``\tilde{\Psi}_P`` and ``\tilde{\Psi}_F`` selecting the ``n`` real-sector outer columns and ``F`` factor columns via sparse linear solves,
- ``\tilde{\lambda} = e_1'\tilde{\Psi}`` and ``\tilde{\Lambda} = \tilde{\lambda}_{M+2:N}`` are cost-based Domar weights and base factor income shares,
- ``\Gamma = \tilde{\Psi}_F' K \tilde{\Psi}_F`` and ``X = \tilde{\Psi}_F' K \tilde{\Psi}_P`` measure cross-factor and productivity-factor covariance elasticities (vanishing identically under Cobb–Douglas ``\theta_i = \sigma = 1``).

## Empirical Usage

### Curvature Across Substitution Regimes

Across the 2022 US BEA network, Domar weights sum to `1.7931`, led by `Finance & Real Estate` (`0.3317`), `Manufacturing` (`0.2754`), and `Professional Services` (`0.2052`). Evaluating `baqaee_farhi` across `net_cd`, `net_comp`, and `net_sub` shows how input substitutability flips the sign of aggregate macroeconomic curvature:

```@example io_bf_agg
loc_cd  = baqaee_farhi(net_cd)
loc_sub = baqaee_farhi(net_sub)
# Indices: 3 = Utilities, 5 = Manufacturing, 10 = Finance & Real Estate
DataFrame(Regime = ["Cobb-Douglas (θ=1.0, σ=1.0)",
                    "Gross Complements (θ=0.5, σ=0.9)",
                    "Gross Substitutes (θ=2.0, σ=0.9)"],
          H_Mfg = round.([loc_cd.second_order[5, 5],
                          loc_comp.second_order[5, 5],
                          loc_sub.second_order[5, 5]]; digits=4),
          H_FIRE = round.([loc_cd.second_order[10, 10],
                           loc_comp.second_order[10, 10],
                           loc_sub.second_order[10, 10]]; digits=4),
          H_Util = round.([loc_cd.second_order[3, 3],
                           loc_comp.second_order[3, 3],
                           loc_sub.second_order[3, 3]]; digits=4),
          Trace_H = round.([tr(loc_cd.second_order),
                            tr(loc_comp.second_order),
                            tr(loc_sub.second_order)]; digits=4))
```

![Illustrative Hulten first-order Domar elasticities schematic](../assets/plots/bf_local.svg)
![Illustrative Hulten first-order Domar elasticities schematic (dark)](../assets/plots/bf_local_dark.svg)

Under Cobb–Douglas (`net_cd`), the Hessian vanishes identically and Hulten's linear approximation is globally exact. Gross complements (`theta < 1`) generate negative diagonal curvature (`H_Mfg = -0.1916`, `tr(H) = -0.6458`): adverse sectoral shocks expand the bottleneck sector's expenditure share and amplify GDP losses. Gross substitutes (`theta > 1`) produce positive diagonal curvature (`H_Mfg = 0.3402`, `tr(H) = 0.9801`), dampening losses as buyers reallocate away from shocked suppliers.

### Two-Nest Multi-Factor Networks and Distributional Incidence

Aggregating BEA primary value added into `Labor` (`Compensation`, `51.7%` of GDP) and `Capital` (`Gross Operating Surplus + Net Production Taxes`, `48.3%`) avoids negative tax-subsidy entries in `Government` (`-60.1` billion USD) while keeping all factor cost shares strictly positive. Specifying `nests = :two` and `factors = :va_cats` calibrates nested production with separate elasticities between value added and intermediates (`epsilon = 0.5`), within intermediates (`theta = 0.1`), and between `Labor` and `Capital` (`eta = 0.8`):

```@example io_bf_agg
loc_two = baqaee_farhi(net_two)
report(loc_two)
```

```@example io_bf_agg
top5 = [10, 5, 11, 15, 12]
DataFrame(Sector = io.sectors[top5],
          Domar = round.(loc_two.first_order[top5]; digits=4),
          dlog_wL = round.(el_two.dlogw_dlogA[1, top5]; digits=4),
          dlog_wK = round.(el_two.dlogw_dlogA[2, top5]; digits=4))
```

![Illustrative general-equilibrium sectoral price incidence matrix schematic](../assets/plots/bf_elasticities.svg)
![Illustrative general-equilibrium sectoral price incidence matrix schematic (dark)](../assets/plots/bf_elasticities_dark.svg)

Because `Labor` and `Capital` are gross complements (`eta = 0.8`) and factor intensities differ across US industries, productivity shocks in capital-intensive `Finance & Real Estate` versus labor-intensive `Education & Health` shift relative factor prices in opposite directions.

### Matrix-Free Directional Curvature for Large Networks

For large MRIO tables where forming a dense ``n \times n`` Hessian is expensive (`n > 500`), pass `hessian = :none` (or keep `hessian = :auto`) and evaluate directional second-order curvature ``v' H v`` directly with `bf_quadratic(net, v)`:

```@example io_bf_agg
v_shock = zeros(15)
v_shock[5] = -0.20   # Manufacturing
v_shock[9] =  0.10   # Information
v_shock[3] = -0.10   # Utilities
q_mf = bf_quadratic(net_two, v_shock)
q_dense = dot(v_shock, loc_two.second_order * v_shock)
DataFrame(Metric = ["Matrix-free bf_quadratic", "Dense v' H v", "Absolute discrepancy"],
          Value = [round(q_mf; digits=6), round(q_dense; digits=6),
                   round(abs(q_mf - q_dense); digits=14)])
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `theta` | `Union{Real,AbstractVector}` | `1.0` | Intermediate-input CES elasticity (all inputs when `nests = :single`; within intermediate bundle when `nests = :two`). |
| `sigma` | `Real` | `1.0` | Household consumption CES elasticity across real sectors. |
| `epsilon` | `Union{Real,AbstractVector}` | `1.0` | Outer value-added-versus-intermediate CES elasticity (`nests = :two` only). |
| `eta` | `Union{Real,AbstractVector}` | `1.0` | Across-factor CES elasticity inside the value-added nest (`nests = :two` only). |
| `nests` | `Symbol` | `:single` | Network nesting layout: `:single` (`M = n`) or `:two` (`M = 3n` outer, intermediate, and value-added nodes). |
| `factors` | `Any` | `:single` | Primary-factor mapping: `:single` (summed VA), `:va_cats` (one factor per VA row), or an `F × n` payment matrix. |
| `mu` | `Union{Real,AbstractVector}` | `1.0` | Sectoral markups `μ ≥ 1` on real-sector outer nodes (`1.0` = competitive/efficient). |
| `check` | `Bool` | `true` | Throw `ArgumentError` in `production_network` if clipped negative table entries exceed `1%` of any row total. |
| `hessian` | `Symbol` | `:auto` | Hessian assembly in `baqaee_farhi`: `:auto` (`:full` for `n <= 500`, else `:none`), `:full`, or `:none`. |
| `elasticities` | `Bool` | `true` | Attach `BFElasticities` factor- and goods-price incidence matrices to `BFLocal`. |

## Stored Results

| Result Type | Key Fields | Accessors |
|---|---|---|
| `ProductionNetwork{T}` | `Omega::SparseMatrixCSC{T,Int}`, `theta::Vector{T}`, `lambda::Vector{T}`, `lambda_rev::Vector{T}`, `mu::Vector{T}`, `factor_supplies::Vector{T}`, `node_names::Vector{String}`, `parent::Vector{Int}`, `n::Int`, `M::Int`, `F::Int`, `nests::Symbol`, `outer_nodes::Vector{Int}`, `io::IOData{T}` | `report`, `plot_result`, `cost_based_domar`, `revenue_based_domar`, `save_model` |
| `BFLocal{T}` | `first_order::Vector{T}`, `second_order::Matrix{T}`, `lambda::Vector{T}`, `Lambda::Vector{T}`, `elasticities::Union{BFElasticities{T},Nothing}`, `sectors::Vector{String}`, `nests::Symbol` | `report`, `plot_result`, `save_model` |
| `BFElasticities{T}` | `dlogw_dlogA::Matrix{T}`, `dlogp_dlogA::Matrix{T}`, `dlambda_dlogA::Matrix{T}`, `factor_names::Vector{String}`, `sectors::Vector{String}` | `report`, `plot_result`, `save_model` |

## Methodology

### Sparse Linear Algebra and Singularity Handling

`baqaee_farhi` and `bf_quadratic` never materialize the full dense ``N \times N`` inverse ``\tilde{\Psi} = (I - \tilde{\Omega})^{-1}``. Instead, they factor the sparse matrix ``I - \tilde{\Omega}`` once via UMFPACK and solve only for the needed outer-node and factor columns (or a single directional right-hand side ``\tilde{\Psi} v`` in `bf_quadratic`). In multi-factor economies, factor prices are normalized by nominal GDP numéraire ``E = 1``, so the factor-market clearing operator ``\operatorname{diag}(\tilde{\Lambda}) + \Gamma`` is solved with nominal expenditure pinning ``\sum_f \tilde{\Lambda}_f \, \mathrm{d}\log w_f = \mathrm{d}\log Y`` [baqaee_farhi_2019](@cite).

### Error Diagnostics

- `production_network` throws `ArgumentError` if `nests` is not in `(:single, :two)`, `mu < 1`, any CES elasticity is negative, gross output or aggregate final demand is non-positive, `factors` has mismatched columns, or negative share clipping exceeds `1%` when `check = true`.
- `baqaee_farhi` throws `ArgumentError` for invalid `hessian` tokens outside `(:auto, :full, :none)`. Calling `baqaee_farhi` on a distorted network (`any(net.mu .> 1)`) emits a warning noting that the returned Hessian uses the efficient-economy formula; use [Distorted Network Misallocation](@ref network_misallocation) for distorted economies.
- `bf_quadratic` throws `ArgumentError` if `length(v) != net.n`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Nonlinear Network Equilibrium](@ref nonlinear_network_equilibrium), [Distorted Network Misallocation](@ref network_misallocation), [Leontief Demand-Driven Analysis](@ref leontief_demand), [Sectoral Linkage Analysis](@ref sectoral_linkages), [Input-Output Analysis API](@ref api_io).
