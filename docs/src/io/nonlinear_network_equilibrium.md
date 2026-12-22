# [Nonlinear Network Equilibrium](@id nonlinear_network_equilibrium)

Large sectoral productivity contractions, factor-supply disruptions, or markup shifts induce substantial expenditure-share reallocation that first-order Hulten approximations miss under non-unitary CES elasticities [baqaee_farhi_2019](@cite), [baqaee_farhi_2020](@cite). This page documents the sparse exact nonlinear general-equilibrium solver (`bf_equilibrium`, `BFEquilibrium`) and single-sector shock-response sweeps (`bf_shock_curve`, `BFShockCurve`) calibrated to the 15-sector US Bureau of Economic Analysis (BEA) 2022 input-output accounts (`:bea_io`, Public Domain) [bea_io2024](@cite).

```@setup io_bf_eq
using MacroEconometricModels, DataFrames, LinearAlgebra, Random
rng = Xoshiro(202609)

io = load_example(:bea_io)

# Authentic two-factor split: Labor (Compensation) vs Capital (GOS + Net Prod. Taxes)
va_mf = vcat(io.va[1:1, :], io.va[2:2, :] .+ io.va[3:3, :])
io_mf = IOData(io.Z, io.Y, va_mf;
               sectors=io.sectors, regions=io.regions,
               fd_cats=io.fd_cats, va_cats=["Labor", "Capital"],
               unit=io.unit, year=io.year, source=io.source)

net_comp = production_network(io; theta=0.5, sigma=0.9)
net_sub  = production_network(io; theta=2.0, sigma=0.9)
net_two  = production_network(io_mf; nests=:two, theta=0.2, epsilon=0.5,
                              eta=0.8, sigma=0.9, factors=:va_cats)

# Manufacturing is sector 5 in :bea_io
function sector_shock(idx::Int, val::Float64)
    v = zeros(15)
    v[idx] = val
    return v
end
```

## Syntax

```julia
# Exact sparse nonlinear nested-CES general equilibrium
eq = bf_equilibrium(net; dlogA=nothing, dlogL=nothing, dlogmu=nothing,
                    method=:newton, tol=1e-10, max_iter=500, damping=0.5)

# One-sector shock sweep comparing exact equilibrium, Hulten linear, and second-order Taylor
sc = bf_shock_curve(net, sector; range=(-0.5, 0.5), n_points=41, kwargs...)
```

## Quick Start

Solve the exact nonlinear equilibrium for a `-20%` Hicks-neutral productivity contraction in US `Manufacturing` under gross complements (`theta = 0.5, sigma = 0.9`):

```@example io_bf_eq
eq_neg = bf_equilibrium(net_comp; dlogA=sector_shock(5, -0.20))
report(eq_neg)
```

Sweep `Manufacturing` productivity shocks across `[-0.4, 0.4]` to compare exact nonlinear real GDP against Hulten's linear benchmark and the local second-order quadratic:

```@example io_bf_eq
sc_mfg = bf_shock_curve(net_comp, "Manufacturing"; range=(-0.4, 0.4), n_points=9)
report(sc_mfg)
```

Solve a joint `Manufacturing` productivity contraction (`-15%`) and `Labor` supply shock (`-5%`) on the two-nest, two-factor US network:

```@example io_bf_eq
eq_mf = bf_equilibrium(net_two; dlogA=sector_shock(5, -0.15), dlogL=[-0.05, 0.0])
report(eq_mf)
```

## Model Specification

Given a calibrated `ProductionNetwork` with base cost shares ``\tilde{\Omega}^{(0)}``, CES elasticities ``\theta_i``, base markups ``\mu_i^{(0)}``, and normalized factor supplies ``L_f^{(0)} = \Lambda_f^{(0,\text{rev})}``, `bf_equilibrium` applies finite shocks ``(\Delta\log A, \Delta\log L, \Delta\log \mu)`` under nominal GDP numéraire ``E = 1`` with lump-sum profit rebates [baqaee_farhi_2019](@cite), [baqaee_farhi_2020](@cite). At equilibrium prices ``p`` and factor wages ``w``, unit-cost pricing, endogenous cost shares, revenue shares, and factor-market clearing satisfy:

```math
p_i = \frac{\mu_i}{A_i}\left(\sum_{j=1}^{N} \tilde{\Omega}_{ij}^{(0)}\, p_j^{1 - \theta_i}\right)^{\!1/(1 - \theta_i)}, \qquad \tilde{\Omega}_{ij}(p, w) = \tilde{\Omega}_{ij}^{(0)}\left(\frac{p_j}{c_i}\right)^{\!1 - \theta_i}, \qquad \Omega_{ij} = \frac{\tilde{\Omega}_{ij}}{\mu_i}
```

where:
- ``c_i = (\sum_j \tilde{\Omega}_{ij}^{(0)} p_j^{1-\theta_i})^{1/(1-\theta_i)}`` is node ``i``'s competitive unit cost (with the geometric-mean Cobb–Douglas limit when ``\theta_i = 1``),
- ``\tilde{\Omega}(p, w)`` is the post-shock equilibrium cost-share matrix (rows sum to one on household and producer nodes),
- ``\Omega`` is the post-shock revenue-share matrix dividing producer rows by post-shock markups ``\mu_i = \mu_i^{(0)} \exp(\Delta\log\mu_i)``.

Revenue-based Domar weights ``\lambda = e_1'(I - \Omega)^{-1}`` determine equilibrium factor income shares ``\Lambda_f = \lambda_{M+1+f}``, factor-market clearing fixes wages via ``\Lambda_f = w_f L_f``, and real aggregate consumption change equals minus the log household CES price index:

```math
\Delta\log Y^{\text{exact}} = -\log P_c(p, w), \qquad \Delta\log Y^{(1)} = \tilde{\lambda}_i\,\Delta\log A_i, \qquad \Delta\log Y^{(2)} = \tilde{\lambda}_i\,\Delta\log A_i + \frac{1}{2} H_{ii}\,(\Delta\log A_i)^2
```

where:
- ``P_c(p, w)`` is the household node's exact equilibrium CES price index under numéraire ``E = 1``,
- ``\Delta\log Y^{(1)}`` (`hulten`) is Hulten's first-order linear benchmark evaluated at base cost-based Domar weights ``\tilde{\lambda}_i``,
- ``\Delta\log Y^{(2)}`` (`second_order`) adds the local Baqaee–Farhi quadratic curvature ``\frac{1}{2} H_{ii} (\Delta\log A_i)^2`` evaluated in `bf_shock_curve`.

## Empirical Usage

### Nonlinear Amplification Under Gross Complements Versus Substitutes

Comparing identical `-30%` and `+30%` US `Manufacturing` productivity shocks (base Domar weight `0.2754`) across `net_comp` (`theta = 0.5`) and `net_sub` (`theta = 2.0`) highlights the asymmetry of exact general equilibrium:

```@example io_bf_eq
eq_comp_neg = bf_equilibrium(net_comp; dlogA=sector_shock(5, -0.30))
eq_comp_pos = bf_equilibrium(net_comp; dlogA=sector_shock(5,  0.30))
eq_sub_neg  = bf_equilibrium(net_sub;  dlogA=sector_shock(5, -0.30))
eq_sub_pos  = bf_equilibrium(net_sub;  dlogA=sector_shock(5,  0.30))
DataFrame(Case = ["Complements (-30%)", "Complements (+30%)",
                  "Substitutes (-30%)", "Substitutes (+30%)"],
          Exact_dlogY = round.([eq_comp_neg.dlogY, eq_comp_pos.dlogY,
                                eq_sub_neg.dlogY, eq_sub_pos.dlogY]; digits=4),
          Hulten_1st = round.([eq_comp_neg.hulten, eq_comp_pos.hulten,
                               eq_sub_neg.hulten, eq_sub_pos.hulten]; digits=4),
          Nonlinear_Gap = round.([eq_comp_neg.dlogY - eq_comp_neg.hulten,
                                  eq_comp_pos.dlogY - eq_comp_pos.hulten,
                                  eq_sub_neg.dlogY - eq_sub_neg.hulten,
                                  eq_sub_pos.dlogY - eq_sub_pos.hulten]; digits=4),
          Converged = [eq_comp_neg.converged, eq_comp_pos.converged,
                       eq_sub_neg.converged, eq_sub_pos.converged])
```

With complementary inputs, a `-30%` manufacturing contraction raises manufacturing's expenditure share, pulling exact real GDP down by `-0.0924` versus Hulten's `-0.0826` (`12%` amplification), whereas a `+30%` expansion delivers only `+0.0749`. With gross substitutes, buyers reallocate away from adverse shocks (`-0.0704`) and toward positive shocks (`+0.1031`).

### Benchmarking Approximations Along a Shock Curve

`bf_shock_curve` solves `bf_equilibrium` across an evenly spaced grid of `n_points` shocks to one real sector and returns aligned `exact`, `hulten`, and `second_order` curves:

![Illustrative nonlinear shock curve comparing exact equilibrium, Hulten first-order, and second-order Taylor approximations](../assets/plots/bf_shock_curve.svg)
![Illustrative nonlinear shock curve comparing exact equilibrium, Hulten first-order, and second-order Taylor approximations (dark)](../assets/plots/bf_shock_curve_dark.svg)

At moderate shocks, the second-order Taylor curve tracks the exact US equilibrium closely; for very large contractions (`-40%` to `-50%`), higher-order network terms become visible and justify solving the exact nonlinear system.

### Inner Fixed-Point Solver Comparison

Passing `method = :fixedpoint` selects damped Picard iteration instead of the default sparse Newton inner solver (`method = :newton`), confirming identical equilibrium convergence on the 15-sector BEA network:

```@example io_bf_eq
eq_picard = bf_equilibrium(net_comp; dlogA=sector_shock(5, -0.20), method=:fixedpoint)
report(eq_picard)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `dlogA` | `Union{Real,AbstractVector,Nothing}` | `nothing` | Length-`n` (or scalar) real-sector log productivity shocks in `bf_equilibrium` (zeros when `nothing`). |
| `dlogL` | `Union{Real,AbstractVector,Nothing}` | `nothing` | Length-`F` (or scalar) log factor-supply shocks in `bf_equilibrium` (zeros when `nothing`). |
| `dlogmu` | `Union{Real,AbstractVector,Nothing}` | `nothing` | Length-`n` (or scalar) real-sector log markup shocks in `bf_equilibrium` (zeros when `nothing`). |
| `method` | `Symbol` | `:newton` | Inner unit-cost fixed-point solver in `bf_equilibrium`: `:newton` (sparse Newton with Picard fallback) or `:fixedpoint`. |
| `tol` | `Real` | `1e-10` | Price and factor-market residual convergence tolerance (`default_abstol(T)` for non-`Float64` types). |
| `max_iter` | `Int` | `500` | Maximum iteration budget for inner price and outer factor-clearing loops. |
| `damping` | `Real` | `0.5` | Step-damping weight in `(0, 1]` used for Picard and quasi-Newton updates. |
| `range` | `Tuple{Real,Real}` | `(-0.5, 0.5)` | Increasing `(lo, hi)` bounds for `Δlog A` in `bf_shock_curve`. |
| `n_points` | `Int` | `41` | Number of shock grid points (`>= 2`) evaluated in `bf_shock_curve`. |

## Stored Results

| Result Type | Key Fields | Accessors |
|---|---|---|
| `BFEquilibrium{T}` | `dlogY::T`, `p::Vector{T}`, `w::Vector{T}`, `Omega::SparseMatrixCSC{T,Int}`, `lambda::Vector{T}`, `lambda_cost::Vector{T}`, `Lambda::Vector{T}`, `dlog_x::Vector{T}`, `dlog_p::Vector{T}`, `hulten::T`, `technology::T`, `allocative::T`, `profit_share::T`, `mu::Vector{T}`, `dlogA::Vector{T}`, `dlogL::Vector{T}`, `dlogmu::Vector{T}`, `converged::Bool`, `iterations::Int`, `residual::T`, `sectors::Vector{String}` | `report`, `plot_result`, `save_model` |
| `BFShockCurve{T}` | `shocks::Vector{T}`, `exact::Vector{T}`, `hulten::Vector{T}`, `second_order::Vector{T}`, `sector::String`, `sector_index::Int` | `report`, `plot_result`, `save_model` |

## Methodology

### Sparse Inner-Outer Equilibrium Algorithm

`bf_equilibrium` never forms a dense ``N \times N`` inverse. Holding candidate factor wages ``w`` fixed, the inner loop solves ``r(p) = \log\mu + \log c(p, w, A) - \log p = 0`` via sparse Newton steps ``(I - \tilde{\Omega}_{PP})\delta = r(p)`` (reusing sparse LU symbolic factorizations for ``M > 256`` and falling back to damped Picard steps whenever residuals fail to decrease). After rebuilding equilibrium cost shares ``\tilde{\Omega}`` and revenue shares ``\Omega``, revenue-based Domar weights follow from a single sparse transpose solve ``(I - \Omega') \lambda = e_1``.

For single-factor efficient economies (``F = 1, \mu \equiv 1``), nominal GDP numéraire fixes ``w = 1 / L`` exactly in one outer pass. For multi-factor or distorted economies, an outer damped Broyden quasi-Newton loop drives the factor-market excess-demand residual ``\log \Lambda_f - \log(w_f L_f)`` below `tol` [atalay_2017](@cite), [baqaee_farhi_2020](@cite).

### Error Diagnostics

- `bf_equilibrium` throws `ArgumentError` if `method` is not in `(:newton, :fixedpoint)`, if `dlogA`/`dlogmu` length differs from `net.n`, if `dlogL` length differs from `net.F`, or if shocked factor supplies are non-positive.
- If the inner or outer equilibrium loop fails to satisfy `tol` within `max_iter`, `bf_equilibrium` emits a convergence `@warn` and returns `BFEquilibrium` with `converged = false` and the final `residual`.
- `bf_shock_curve` throws `ArgumentError` if `n_points < 2`, `range[1] >= range[2]`, or `sector` does not resolve to a valid real-sector name or index.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Macroeconomic Production Networks](@ref baqaee_farhi_aggregation), [Distorted Network Misallocation](@ref network_misallocation), [Supply-Side Price Pass-Through](@ref ghosh_price_models), [Input-Output Analysis API](@ref api_io).
