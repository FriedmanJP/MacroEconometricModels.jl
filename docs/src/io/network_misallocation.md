# [Distorted Network Misallocation](@id network_misallocation)

In inefficient production networks with sectoral markups or tax wedges (``\mu_i \ge 1``), Hulten's theorem fails because reallocating factors toward high-markup sectors yields first-order gains in allocative efficiency [baqaee_farhi_2020](@cite). This page documents cost-based versus revenue-based Domar weights (`cost_based_domar`, `revenue_based_domar`), Theorem 1 growth accounting (`bf_wedge_decomp`, `BFWedgeDecomp`), Proposition 5 Harberger misallocation (`bf_misallocation`, `BFMisallocation`), and matrix-free markup curvature (`bf_wedge_quadratic`) on the 15-sector US Bureau of Economic Analysis (BEA) 2022 input-output accounts (`:bea_io`, Public Domain) [bea_io2024](@cite).

```@setup io_bf_misalloc
using MacroEconometricModels, DataFrames, LinearAlgebra, Random
rng = Xoshiro(202610)

io = load_example(:bea_io)

# Authentic two-factor split: Labor (Compensation) vs Capital (GOS + Net Prod. Taxes)
va_mf = vcat(io.va[1:1, :], io.va[2:2, :] .+ io.va[3:3, :])
io_mf = IOData(io.Z, io.Y, va_mf;
               sectors=io.sectors, regions=io.regions,
               fd_cats=io.fd_cats, va_cats=["Labor", "Capital"],
               unit=io.unit, year=io.year, source=io.source)

# Calibrated 15-sector US markup wedges (μ ≥ 1; non-market Government = 1.00)
mu_us = [1.02, 1.12, 1.10, 1.04, 1.15, 1.06, 1.06, 1.05,
         1.25, 1.20, 1.15, 1.08, 1.05, 1.04, 1.00]
net_w   = production_network(io; theta=0.5, sigma=0.9, mu=mu_us)
net_wmf = production_network(io_mf; nests=:two, theta=0.3, epsilon=0.5,
                             eta=0.8, sigma=0.9, factors=:va_cats, mu=mu_us)

function sector_shock(idx::Int, val::Float64)
    v = zeros(15)
    v[idx] = val
    return v
end
```

## Syntax

```julia
# Cost-based versus revenue-based Domar weights on real sectors
lc  = cost_based_domar(net)
lr  = revenue_based_domar(net)

# Baqaee-Farhi (2020) Theorem 1 technology vs allocative-efficiency decomposition
wd  = bf_wedge_decomp(net; dlogA=nothing, dlogL=nothing, dlogmu=nothing, kwargs...)

# Proposition 5 exact misallocation distance and Harberger markup Hessian
mis = bf_misallocation(net; point=:efficient, hessian=:auto)
qw  = bf_wedge_quadratic(net, v; point=:efficient)
```

## Quick Start

Inspect the distorted 15-sector US `ProductionNetwork` (calibrated markups peaking in `Information` at `1.25` and `Finance & Real Estate` at `1.20`), displaying the divergence between cost-based and revenue-based Domar weights and factor shares:

```@example io_bf_misalloc
report(net_w)
```

Decompose real GDP changes from a `+5%` `Manufacturing` productivity shock into pure technology and allocative-efficiency contributions via Theorem 1:

```@example io_bf_misalloc
wd_tech = bf_wedge_decomp(net_w; dlogA=sector_shock(5, 0.05))
report(wd_tech)
```

Measure exact distance to the efficient frontier ``\mathcal{L} = \log(Y^{*} / Y)`` and its Harberger second-order quadratic approximation via Proposition 5:

```@example io_bf_misalloc
mis_eff = bf_misallocation(net_w; point=:efficient)
report(mis_eff)
```

## Model Specification

When producer ``i`` charges a markup ``\mu_i \ge 1`` over marginal cost (``p_i = \mu_i c_i``), its revenue shares ``\Omega_{ij} = \tilde{\Omega}_{ij} / \mu_i`` lie strictly below its cost shares ``\tilde{\Omega}_{ij}`` on every purchased input. Consequently, **cost-based** Domar weights ``\tilde{\lambda}`` diverge from **revenue-based** Domar weights ``\lambda`` because downstream markups double-marginalize intermediate purchases [baqaee_farhi_2020](@cite):

```math
\tilde{\lambda}' = e_1'(I - \tilde{\Omega})^{-1}, \qquad \lambda' = e_1'(I - \Omega)^{-1}, \qquad \sum_{f=1}^{F} \tilde{\Lambda}_f = 1, \qquad \sum_{f=1}^{F} \Lambda_f = 1 - \pi_{\text{share}}
```

where:
- ``\tilde{\lambda}`` (`cost_based_domar`) and ``\tilde{\Lambda}`` are cost-based Domar weights and factor cost shares,
- ``\lambda`` (`revenue_based_domar`) and ``\Lambda`` are revenue-based Domar weights (sales divided by GDP) and factor income shares,
- ``\pi_{\text{share}} = \sum_i \lambda_i (1 - 1/\mu_i)`` is the aggregate profit share of GDP rebated lump-sum to the household.

Theorem 1 of [baqaee_farhi_2020](@citet) decomposes aggregate output growth around a distorted equilibrium into pure technology, allocative efficiency (markup and factor-reallocation components), and primary factor supply:

```math
\mathrm{d}\log Y = \underbrace{\tilde{\lambda}'\,\mathrm{d}\log A}_{\text{technology}} \underbrace{- \tilde{\lambda}'\,\mathrm{d}\log\mu - \tilde{\Lambda}'\,\mathrm{d}\log\Lambda}_{\text{allocative efficiency}} + \tilde{\Lambda}'\,\mathrm{d}\log L
```

where:
- ``\tilde{\lambda}'\,\mathrm{d}\log A`` (`technology`) weights productivity shocks by **cost-based** Domar weights (not revenue shares),
- ``-\tilde{\lambda}'\,\mathrm{d}\log\mu`` (`allocative_mu`) and ``-\tilde{\Lambda}'\,\mathrm{d}\log\Lambda`` (`allocative_factor`) capture first-order allocative efficiency changes from markup movements and endogenous shifts in factor income shares,
- ``\tilde{\Lambda}'\,\mathrm{d}\log L`` (`factor_supply`) is the Hulten factor-supply contribution.

Proposition 5 measures exact distance to the efficient frontier ``\mathcal{L} = \log(Y^{*} / Y)`` by comparing the distorted equilibrium against its efficient twin economy (``\mu \equiv 1``), alongside the Harberger second-order approximation evaluated at the efficient point:

```math
\mathcal{L} = \log\!\left(\frac{Y^{*}}{Y}\right) \approx -\frac{1}{2}(\Delta\log\mu)' H_\mu (\Delta\log\mu), \qquad K_\mu = \sum_{j=1}^{M+1} \lambda_j \theta_j \bigl(\operatorname{diag}(\omega^{(j)}) - \omega^{(j)}\omega^{(j)\prime}\bigr)
```

where:
- ``\Delta\log\mu`` is the length-``n`` vector of real-sector log markups,
- ``H_\mu = -\Psi_P' K_\mu \Psi_P - \Psi_P' K_\mu \Psi_F D`` is the ``n \times n`` Hessian of ``\log Y`` with respect to ``\log \mu``,
- ``K_\mu`` weights each node by ``\lambda_j \theta_j`` (distinct from the efficient productivity curvature weight ``(\theta_j - 1)\tilde{\lambda}_j`` [baqaee_farhi_2019](@cite)).

## Empirical Usage

### Cost-Based Versus Revenue-Based Domar Weights

Double marginalization under `mu_us` (aggregate profit share `16.1%` of GDP) drives a wedge across every US industry between `cost_based_domar(net_w)` (summing to `1.7931`) and `revenue_based_domar(net_w)` (summing to `1.6604`):

```@example io_bf_misalloc
lc = cost_based_domar(net_w)
lr = revenue_based_domar(net_w)
ord = sortperm(lc; rev=true)
DataFrame(Sector = net_w.io.sectors[ord],
          Markup = mu_us[ord],
          Cost_Domar = round.(lc[ord]; digits=4),
          Rev_Domar = round.(lr[ord]; digits=4),
          Wedge = round.(lc[ord] .- lr[ord]; digits=4))
```

![Illustrative cost-based versus revenue-based Domar weights schematic](../assets/plots/bf_network_wedges.svg)
![Illustrative cost-based versus revenue-based Domar weights schematic (dark)](../assets/plots/bf_network_wedges_dark.svg)

Cost-based Domar weights strictly exceed revenue-based Domar weights across all 15 sectors—most sharply in `Finance & Real Estate`, `Manufacturing`, and `Professional Services`—because intermediate inputs incur markups at multiple stages of the supply chain.

### Theorem 1 Technology Versus Allocative Efficiency

Applying simultaneous `+5%` `Manufacturing` productivity (`dlogA`) and `+2%` `Information` markup (`dlogmu`) shocks on the two-nest, two-factor US economy `net_wmf` activates both markup-wedge and factor-reallocation components of allocative efficiency:

```@example io_bf_misalloc
wd_joint = bf_wedge_decomp(net_wmf;
                           dlogA=sector_shock(5, 0.05),
                           dlogmu=sector_shock(9, 0.02))
report(wd_joint)
```

![Illustrative Baqaee-Farhi Theorem 1 wedge decomposition schematic](../assets/plots/bf_wedge_decomp.svg)
![Illustrative Baqaee-Farhi Theorem 1 wedge decomposition schematic (dark)](../assets/plots/bf_wedge_decomp_dark.svg)

Because markups are initially above unity, even a pure productivity shock shifts factor income shares `Lambda` and generates nonzero allocative efficiency gains or losses whenever resources reallocate toward or away from higher-markup industries.

### Harberger Misallocation and Observed Local Curvature

Comparing `bf_misallocation(net_w; point=:efficient)` against `point = :observed` contrasts the global Harberger approximation around the efficient frontier against local markup sensitivity at the observed distorted equilibrium:

```@example io_bf_misalloc
mis_obs = bf_misallocation(net_w; point=:observed)
report(mis_obs)
```

![Illustrative misallocation distance versus second-order Harberger approximation schematic](../assets/plots/bf_misalloc.svg)
![Illustrative misallocation distance versus second-order Harberger approximation schematic (dark)](../assets/plots/bf_misalloc_dark.svg)

At `point = :efficient`, the envelope theorem zeroes the first-order term (`first_order == 0`) and `second_order = -0.5 * bf_wedge_quadratic(net_w, log.(mu_us))` approximates the exact nonlinear distance to the efficient frontier closely. At `point = :observed`, `first_order` evaluates the nonzero local marginal output cost of further markup increases (equation 14 of [baqaee_farhi_2020](@citet)).

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `dlogA` | `Union{Real,AbstractVector,Nothing}` | `nothing` | Length-`n` (or scalar) log productivity shocks in `bf_wedge_decomp`. |
| `dlogL` | `Union{Real,AbstractVector,Nothing}` | `nothing` | Length-`F` (or scalar) log factor-supply shocks in `bf_wedge_decomp`. |
| `dlogmu` | `Union{Real,AbstractVector,Nothing}` | `nothing` | Length-`n` (or scalar) log markup shocks in `bf_wedge_decomp`. |
| `point` | `Symbol` | `:efficient` | Evaluation point in `bf_misallocation` and `bf_wedge_quadratic`: `:efficient` (Harberger) or `:observed` (local curvature). |
| `hessian` | `Symbol` | `:auto` | Markup Hessian assembly in `bf_misallocation`: `:auto` (`:full` for `n <= 500`, else `:none`), `:full`, or `:none`. |

`bf_wedge_decomp` forwards additional solver keywords (`method`, `tol`, `max_iter`, `damping`) directly to `bf_equilibrium`.

## Stored Results

| Result Type | Key Fields | Accessors |
|---|---|---|
| `BFWedgeDecomp{T}` | `dlogY::T`, `technology::T`, `allocative::T`, `allocative_mu::T`, `allocative_factor::T`, `factor_supply::T`, `lambda_cost::Vector{T}`, `lambda_rev::Vector{T}`, `Lambda_cost::Vector{T}`, `Lambda_rev::Vector{T}`, `mu::Vector{T}`, `dlogA::Vector{T}`, `dlogmu::Vector{T}`, `dlogL::Vector{T}`, `dlog_Lambda::Vector{T}`, `sectors::Vector{String}` | `report`, `plot_result`, `save_model` |
| `BFMisallocation{T}` | `distance::T`, `first_order::T`, `second_order::T`, `H_mu::Matrix{T}`, `delta_logmu::Vector{T}`, `point::Symbol`, `lambda::Vector{T}`, `mu::Vector{T}`, `sectors::Vector{String}` | `report`, `plot_result`, `save_model` |

## Methodology

### Efficient Twin Frontier and Evaluation-Point Distinction

`bf_misallocation` always computes exact distance ``\mathcal{L} = \log(Y^{*} / Y)`` by solving `bf_equilibrium` on the efficient twin economy (setting ``\Delta\log\mu = -\log\mu`` so all markups return to unity while holding technology and factor supplies fixed). When `point = :efficient`, `H_mu` is assembled on cost shares ``\tilde{\Omega}`` and cost Domar weights ``\tilde{\lambda}``; when `point = :observed`, `H_mu` uses revenue shares ``\Omega`` and Proposition 3 distorted reallocation covariances [baqaee_farhi_2020](@cite), [atalay_2017](@cite). Never interpret `-0.5 * v' H_mu v` evaluated at `:observed` as distance to the efficient frontier—use `:efficient` for Harberger welfare triangles and `:observed` for local comparative statics around current markups.

### Error Diagnostics

- `production_network` throws `ArgumentError` if any markup satisfies `mu < 1`.
- `bf_misallocation` and `bf_wedge_quadratic` throw `ArgumentError` if `point` is not in `(:efficient, :observed)`, if `hessian` is not in `(:auto, :full, :none)`, or if `length(v) != net.n`.
- `bf_wedge_decomp` inherits all shock-dimension and solver-option `ArgumentError` validations from `bf_equilibrium`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Macroeconomic Production Networks](@ref baqaee_farhi_aggregation), [Nonlinear Network Equilibrium](@ref nonlinear_network_equilibrium), [Supply-Side Price Pass-Through](@ref ghosh_price_models), [Input-Output Analysis API](@ref api_io).
