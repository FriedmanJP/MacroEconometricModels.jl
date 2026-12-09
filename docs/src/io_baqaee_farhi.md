# [Production Networks & Nonlinear Aggregation](@id io_baqaee_farhi)

Standard-form nested-CES production networks extend classical linear input-output accounting to general equilibrium with endogenous relative prices, non-unitary elasticities of substitution, multiple primary factors, and sectoral markups or tax wedges [baqaee_farhi_2019](@cite), [baqaee_farhi_2020](@cite). This page covers `ProductionNetwork` calibration (`production_network`), first-order Domar weights (`domar_weights`, `cost_based_domar`, `revenue_based_domar`), generalized second-order propagation and distributional incidence (`baqaee_farhi`, `bf_elasticities`, `bf_quadratic`), exact sparse nonlinear counterfactuals (`bf_equilibrium`, `bf_shock_curve`), Theorem 1 technology-versus-allocative-efficiency decompositions (`bf_wedge_decomp`), and Proposition 5 Harberger misallocation (`bf_misallocation`, `bf_wedge_quadratic`).

```@setup io_bf
using MacroEconometricModels, LinearAlgebra, Random
rng = Xoshiro(202603)

io = load_example(:wiot)

# Efficient networks: Cobb-Douglas, gross complements, gross substitutes, and two-nest
net_cd   = production_network(io; theta=1.0, sigma=1.0)
net_comp = production_network(io; theta=0.5, sigma=0.9)
net_sub  = production_network(io; theta=2.0, sigma=0.9)
net_two  = production_network(io; nests=:two, theta=0.1, epsilon=0.5,
                              eta=1.0, sigma=0.9, factors=:va_cats)

# Distorted economy with sectoral markups μ ≥ 1
net_w    = production_network(io; theta=0.5, sigma=0.9, mu=[1.25, 1.10])
```

## Syntax

```julia
# Domar weights and standard-form nested-CES calibration (row orientation)
lam = domar_weights(io)
net = production_network(io; theta=1.0, sigma=1.0, epsilon=1.0, eta=1.0,
                         nests=:single, factors=:single, mu=1.0, check=true)

# Local second-order approximation, incidence matrices, and matrix-free quadratic form
loc = baqaee_farhi(net; hessian=:auto, elasticities=true)
el  = bf_elasticities(net)
q   = bf_quadratic(net, v)

# Exact sparse general-equilibrium counterfactual and shock-response sweep
eq  = bf_equilibrium(net; dlogA=nothing, dlogL=nothing, dlogmu=nothing,
                     method=:newton, tol=1e-10, max_iter=500, damping=0.5)
sc  = bf_shock_curve(net, sector; range=(-0.5, 0.5), n_points=41, kwargs...)

# Wedges, Theorem 1 decomposition, and Proposition 5 Harberger misallocation
lc  = cost_based_domar(net)
lr  = revenue_based_domar(net)
wd  = bf_wedge_decomp(net; dlogA=nothing, dlogL=nothing, dlogmu=nothing, kwargs...)
mis = bf_misallocation(net; point=:efficient, hessian=:auto)
qw  = bf_wedge_quadratic(net, v; point=:efficient)
```

## Quick Start

Calibrate a nested-CES `ProductionNetwork` with gross-complement intermediates (`theta = 0.5, sigma = 0.9`) and compute its Hulten first-order elasticities and second-order multi-factor Hessian:

```@example io_bf
loc = baqaee_farhi(net_comp)
report(loc)
```

Solve the exact nonlinear general equilibrium for a large 20% negative productivity shock to Agriculture:

```@example io_bf
eq = bf_equilibrium(net_comp; dlogA=[-0.20, 0.0])
report(eq)
```

Decompose output changes in a distorted economy (`mu = [1.25, 1.10]`) into pure technology and allocative-efficiency contributions via Theorem 1:

```@example io_bf
wd = bf_wedge_decomp(net_w; dlogA=[0.05, 0.0])
report(wd)
```

## Specification & Usage

### Standard-Form Nested CES Networks and Row Orientation

`production_network` converts a column-oriented `IOData` table **once** into Baqaee–Farhi **row orientation**, where entry ``\tilde{\Omega}_{ij}`` records buyer ``i``'s cost share spent on input ``j`` (`Z[j, i] / x[i]` for intermediates and `V[f, i] / x[i]` for primary factors, with household shares ``\beta_j = y_j / \sum_k y_k`` in row 1). Arbitrary nesting is represented in standard form by inserting fictitious competitive CES nodes (`:single` has ``M = n`` producers; `:two` has ``M = 3n`` nodes separating an outer elasticity ``\varepsilon``, an intermediate-bundle elasticity ``\theta``, and a value-added elasticity ``\eta`` [atalay_2017](@cite)). Node prices obey the unit-cost recursion:

```math
p_i = \frac{\mu_i}{A_i} \left(\sum_{j=1}^{N} \tilde{\Omega}_{ij}\, p_j^{1 - \theta_i}\right)^{\!1/(1 - \theta_i)} \quad (\theta_i \neq 1), \qquad \log p_i = \log \mu_i - \log A_i + \sum_{j=1}^{N} \tilde{\Omega}_{ij} \log p_j \quad (\theta_i = 1)
```

where:
- ``N = 1 + M + F`` indexes the household (node `1`), ``M`` producer nodes (`2:M+1`), and ``F`` primary factors (`M+2:N`),
- ``\tilde{\Omega}`` is the sparse ``N \times N`` cost-share matrix (producer rows sum to 1; factor rows are zero),
- ``\theta_i`` is node ``i``'s CES elasticity (`theta[1] = sigma` for the household),
- ``\mu_i \ge 1`` is producer ``i``'s markup or wedge (`1` on fictitious nest nodes; sectoral markups attach to the ``n`` `outer_nodes`), and ``A_i`` is Hicks-neutral productivity.

```@example io_bf
report(net_comp)
```

```@example io_bf
(single_dims = (net_comp.n, net_comp.M, net_comp.F),
 two_nest_dims = (net_two.n, net_two.M, net_two.F),
 hulten_match = isapprox(domar_weights(io), loc.first_order; atol=1e-12))
```

Base Domar weights sum to `1.4634` (gross output `3000` divided by GDP `2050`), and the cost-based Domar vector on `outer_nodes` reproduces `domar_weights(io)` identically under competitive pricing (`mu == 1`).

### Beyond Hulten: Second-Order Hessian and Distributional Incidence

In an efficient economy (`mu == 1`), Hulten's theorem fixes the first-order output elasticity at ``\mathrm{d}\log Y / \mathrm{d}\log A_j = \tilde{\lambda}_j``. To second order, input reallocation across the network generates a nonzero ``n \times n`` Hessian ``H`` and general-equilibrium factor- and goods-price incidence matrices [baqaee_farhi_2019](@cite):

```math
H = \tilde{\Psi}_P' K \tilde{\Psi}_P - X'\frac{\mathrm{d}\log w}{\mathrm{d}\log A}, \qquad \bigl(\operatorname{diag}(\tilde{\Lambda}) + \Gamma\bigr)\frac{\mathrm{d}\log w}{\mathrm{d}\log A} = X, \qquad K = \sum_{i=1}^{M+1}(\theta_i - 1)\tilde{\lambda}_i\bigl(\operatorname{diag}(\tilde{\omega}^{(i)}) - \tilde{\omega}^{(i)}\tilde{\omega}^{(i)\prime}\bigr)
```

where:
- ``\tilde{\Psi} = (I - \tilde{\Omega})^{-1}`` is the cost-based Leontief inverse, with ``\tilde{\Psi}_P`` and ``\tilde{\Psi}_F`` selecting the real-sector outer columns and factor columns via sparse linear solves,
- ``\tilde{\lambda} = e_1'\tilde{\Psi}`` are cost-based Domar weights and ``\tilde{\Lambda}`` are base factor income shares,
- ``\Gamma = \tilde{\Psi}_F' K \tilde{\Psi}_F`` and ``X = \tilde{\Psi}_F' K \tilde{\Psi}_P`` capture cross-factor and factor-productivity reallocation covariances (vanishing identically under Cobb–Douglas ``\theta_i = \sigma = 1``).

```@example io_bf
loc_cd  = baqaee_farhi(net_cd)
loc_sub = baqaee_farhi(net_sub)
el      = bf_elasticities(net_comp)
v_dir   = [-0.20, 0.10]
report(el)
```

![Hulten first-order Domar elasticities on real sectors](assets/plots/bf_local.svg)
![Hulten first-order Domar elasticities on real sectors (dark)](assets/plots/bf_local_dark.svg)

![General-equilibrium sectoral price incidence matrix](assets/plots/bf_elasticities.svg)
![General-equilibrium sectoral price incidence matrix (dark)](assets/plots/bf_elasticities_dark.svg)

```@example io_bf
(H_cd_norm = norm(loc_cd.second_order),
 H_comp_diag = round.(diag(loc.second_order); digits=4),
 H_sub_diag = round.(diag(loc_sub.second_order); digits=4),
 quad_err = abs(bf_quadratic(net_comp, v_dir) - dot(v_dir, loc.second_order * v_dir)))
```

Under Cobb–Douglas (`net_cd`), `second_order` vanishes identically and Hulten's approximation is globally exact. Gross complements (`theta < 1`) produce negative diagonal curvature (concave output: negative shocks are amplified), whereas gross substitutes (`theta > 1`) produce positive diagonal curvature (convex output: downstream buyers substitute around bottlenecks).

### Exact Nonlinear Equilibrium and Shock Curves

For finite productivity (`dlogA`), factor-supply (`dlogL`), or markup (`dlogmu`) shocks, `bf_equilibrium` solves the exact nonlinear CES system under nominal GDP numéraire ``E = 1`` so real consumption change equals ``\Delta \log Y = -\log P_c``. `bf_shock_curve` sweeps a single sector over a grid to benchmark exact general equilibrium against Hulten's linear line and the local second-order quadratic:

```math
\Delta \log Y^{\text{exact}} = -\log P_c(p, w), \qquad \Delta \log Y^{(1)} = \tilde{\lambda}_i\,\Delta\log A_i, \qquad \Delta \log Y^{(2)} = \tilde{\lambda}_i\,\Delta\log A_i + \frac{1}{2} H_{ii}\,(\Delta\log A_i)^2
```

where:
- ``P_c(p, w)`` is the household's exact equilibrium CES price index,
- ``\tilde{\lambda}_i`` is sector ``i``'s base cost-based Domar weight,
- ``H_{ii}`` is the ``i``-th diagonal entry of the Baqaee–Farhi Hessian.

```@example io_bf
sc = bf_shock_curve(net_comp, "Agriculture"; range=(-0.4, 0.4), n_points=9)
report(sc)
```

![Nonlinear shock curve comparing exact equilibrium, Hulten first-order, and second-order Taylor approximations](assets/plots/bf_shock_curve.svg)
![Nonlinear shock curve comparing exact equilibrium, Hulten first-order, and second-order Taylor approximations (dark)](assets/plots/bf_shock_curve_dark.svg)

With complementary inputs, a large `-40%` Agriculture contraction depresses real GDP well below the linear Hulten benchmark (`-0.2127` versus `-0.1951`), while the second-order Taylor expansion (`-0.2112`) closely tracks the exact nonlinear equilibrium.

### Wedges, Theorem 1 Decomposition, and Harberger Misallocation

When producer markups ``\mu_i \ge 1`` separate marginal cost from price (``p_i = \mu_i c_i``), revenue shares ``\Omega_{ij} = \tilde{\Omega}_{ij} / \mu_i`` diverge from cost shares ``\tilde{\Omega}_{ij}``, driving a gap between revenue-based Domar weights ``\lambda`` and cost-based Domar weights ``\tilde{\lambda}`` [baqaee_farhi_2020](@cite). Theorem 1 decomposes aggregate output growth into pure technology, allocative efficiency, and factor-supply terms, while Proposition 5 measures exact distance to the efficient frontier ``\mathcal{L} = \log(Y^{*} / Y)`` and its Harberger quadratic approximation:

```math
\mathrm{d}\log Y = \underbrace{\tilde{\lambda}'\,\mathrm{d}\log A}_{\text{technology}} \underbrace{- \tilde{\lambda}'\,\mathrm{d}\log\mu - \tilde{\Lambda}'\,\mathrm{d}\log\Lambda}_{\text{allocative efficiency}} + \tilde{\Lambda}'\,\mathrm{d}\log L, \qquad \mathcal{L} = \log\!\left(\frac{Y^{*}}{Y}\right) \approx -\frac{1}{2}(\Delta\log\mu)' H_\mu (\Delta\log\mu)
```

where:
- ``\tilde{\lambda}`` (`cost_based_domar`) and ``\tilde{\Lambda}`` are cost-based Domar weights and factor shares (`sum(Λ̃) = 1`),
- ``\Lambda`` are revenue-based factor income shares (`sum(Λ) = 1 - profit_share`),
- ``H_\mu = -\Psi_P' K_\mu \Psi_P - \Psi_P' K_\mu \Psi_F D`` is the markup Hessian evaluated at `point = :efficient` (where the envelope theorem sets the first-order term to zero).

```@example io_bf
report(net_w)
```

![Cost-based versus revenue-based Domar weights under sectoral markups](assets/plots/bf_network_wedges.svg)
![Cost-based versus revenue-based Domar weights under sectoral markups (dark)](assets/plots/bf_network_wedges_dark.svg)

```@example io_bf
wd_both = bf_wedge_decomp(net_w; dlogA=[0.05, 0.0], dlogmu=[0.0, 0.02])
mis_eff = bf_misallocation(net_w; point=:efficient)
mis_obs = bf_misallocation(net_w; point=:observed)
report(mis_eff)
```

![Baqaee-Farhi Theorem 1 wedge decomposition of cost and revenue Domar weights](assets/plots/bf_wedge_decomp.svg)
![Baqaee-Farhi Theorem 1 wedge decomposition of cost and revenue Domar weights (dark)](assets/plots/bf_wedge_decomp_dark.svg)

![Exact misallocation distance to the efficient frontier versus second-order Harberger approximation](assets/plots/bf_misalloc.svg)
![Exact misallocation distance to the efficient frontier versus second-order Harberger approximation (dark)](assets/plots/bf_misalloc_dark.svg)

```@example io_bf
(cost_domar = round.(cost_based_domar(net_w); digits=4),
 rev_domar = round.(revenue_based_domar(net_w); digits=4),
 wd_sum_err = round(abs(wd_both.dlogY - (wd_both.technology + wd_both.allocative)); digits=5),
 obs_first_order = round(mis_obs.first_order; digits=5),
 wedge_quad_match = isapprox(-0.5 * bf_wedge_quadratic(net_w, log.([1.25, 1.10])),
                             mis_eff.second_order; atol=1e-12))
```

Notice that cost-based Domar weights strictly exceed revenue-based Domar weights whenever downstream markups double-marginalize intermediate purchases, and the Harberger quadratic at `point = :efficient` closely approximates the exact nonlinear distance `mis_eff.distance` computed by solving the efficient twin economy (`mu == 1`).

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `theta` | `Union{Real,AbstractVector}` | `1.0` | Intermediate-input CES elasticity (all inputs for `:single`; within intermediate bundle for `:two`). |
| `sigma` | `Real` | `1.0` | Household consumption CES elasticity across real sectors. |
| `epsilon` | `Union{Real,AbstractVector}` | `1.0` | Outer VA-versus-intermediate CES elasticity (`nests = :two` only). |
| `eta` | `Union{Real,AbstractVector}` | `1.0` | Across-factor CES elasticity inside the value-added nest (`nests = :two` only). |
| `nests` | `Symbol` | `:single` | Network nesting layout: `:single` (`M = n`) or `:two` (`M = 3n` outer/inter/VA nodes). |
| `factors` | `Any` | `:single` | Primary-factor specification: `:single` (summed VA), `:va_cats` (one per VA row), or an `F × n` matrix. |
| `mu` | `Union{Real,AbstractVector}` | `1.0` | Sectoral markups/wedges `μ ≥ 1` on real-sector outer nodes (`1.0` = efficient). |
| `check` | `Bool` | `true` | Error in `production_network` if clipped negative table entries exceed `1%` of any row total. |
| `hessian` | `Symbol` | `:auto` | Hessian assembly in `baqaee_farhi` / `bf_misallocation`: `:auto` (`:full` for `n <= 500`, else `:none`), `:full`, or `:none`. |
| `elasticities` | `Bool` | `true` | Attach `BFElasticities` incidence matrices to `BFLocal` in `baqaee_farhi`. |
| `dlogA` | `Any` | `nothing` | Length-`n` (or scalar) real-sector log productivity shocks in `bf_equilibrium` / `bf_wedge_decomp`. |
| `dlogL` | `Any` | `nothing` | Length-`F` (or scalar) log factor-supply shocks in `bf_equilibrium` / `bf_wedge_decomp`. |
| `dlogmu` | `Any` | `nothing` | Length-`n` (or scalar) real-sector log markup shocks in `bf_equilibrium` / `bf_wedge_decomp`. |
| `method` | `Symbol` | `:newton` | Inner unit-cost fixed-point solver in `bf_equilibrium`: `:newton` (with Picard fallback) or `:fixedpoint`. |
| `tol` | `Real` | `1e-10` | Convergence tolerance for `bf_equilibrium` (`default_abstol(T)` for non-`Float64` types). |
| `max_iter` | `Int` | `500` | Maximum inner and outer solver iterations in `bf_equilibrium`. |
| `damping` | `Real` | `0.5` | Picard / fallback step-damping weight in `bf_equilibrium`. |
| `range` | `Tuple{Real,Real}` | `(-0.5, 0.5)` | Increasing `(lo, hi)` grid bounds for `Δlog A` in `bf_shock_curve`. |
| `n_points` | `Int` | `41` | Number of shock grid points (`>= 2`) in `bf_shock_curve`. |
| `point` | `Symbol` | `:efficient` | Evaluation point for `bf_misallocation` / `bf_wedge_quadratic`: `:efficient` (Harberger) or `:observed` (local curvature). |

## Stored Results

| Result Type | Key Fields | Accessors / Verbs |
|---|---|---|
| `ProductionNetwork{T}` | `Omega`, `theta`, `lambda`, `lambda_rev`, `mu`, `factor_supplies`, `node_names`, `parent`, `n`, `M`, `F`, `nests`, `outer_nodes`, `io` | `report`, `plot_result`, `cost_based_domar`, `revenue_based_domar`, `save_model` |
| `BFLocal{T}` | `first_order`, `second_order`, `lambda`, `Lambda`, `elasticities`, `sectors`, `nests` | `report`, `plot_result`, `save_model` |
| `BFElasticities{T}` | `dlogw_dlogA`, `dlogp_dlogA`, `dlambda_dlogA`, `factor_names`, `sectors` | `report`, `plot_result`, `save_model` |
| `BFEquilibrium{T}` | `dlogY`, `p`, `w`, `Omega`, `lambda`, `lambda_cost`, `Lambda`, `dlog_x`, `dlog_p`, `hulten`, `technology`, `allocative`, `profit_share`, `mu`, `dlogA`, `dlogL`, `dlogmu`, `converged`, `iterations`, `residual`, `sectors` | `report`, `plot_result`, `save_model` |
| `BFShockCurve{T}` | `shocks`, `exact`, `hulten`, `second_order`, `sector`, `sector_index` | `report`, `plot_result`, `save_model` |
| `BFWedgeDecomp{T}` | `dlogY`, `technology`, `allocative`, `allocative_mu`, `allocative_factor`, `factor_supply`, `lambda_cost`, `lambda_rev`, `Lambda_cost`, `Lambda_rev`, `mu`, `dlogA`, `dlogmu`, `dlogL`, `dlog_Lambda`, `sectors` | `report`, `plot_result`, `save_model` |
| `BFMisallocation{T}` | `distance`, `first_order`, `second_order`, `H_mu`, `delta_logmu`, `point`, `lambda`, `mu`, `sectors` | `report`, `plot_result`, `save_model` |

## Methods & Formulas

- **Sparse inner-outer equilibrium solver**: `bf_equilibrium` never materializes dense ``\Psi`` for large networks. Given wages ``w``, the inner loop solves ``(I - \tilde{\Omega}_{PP})\delta = \log\mu + \log c - \log p`` by Newton iteration (reusing sparse LU symbolic factorizations for ``M > 256`` and falling back to damped Picard if residuals fail to decrease). For single-factor efficient economies (``F = 1, \mu \equiv 1``), ``w = 1/L`` clears factor markets in one pass; for multi-factor or distorted economies, an outer damped Broyden quasi-Newton loop drives ``\log\Lambda_f - \log(w_f L_f) \to 0`` under nominal GDP numéraire ``E = 1`` with lump-sum profit rebates.
- **Matrix-free large-network curvature**: For high-dimensional MRIO networks (`n > 500`), `hessian = :auto` skips dense ``n \times n`` Hessian assembly while `bf_quadratic(net, v)` and `bf_wedge_quadratic(net, v)` evaluate directional curvatures ``v' H v`` and ``v' H_\mu v`` using one sparse factorization of ``(I - \Omega)``.
- **Efficient versus observed misallocation**: `bf_misallocation` always computes exact `distance = log(Y* / Y)` by solving `bf_equilibrium` on the efficient twin (`mu == 1`). At `point = :efficient`, `K_\mu` weights rows by ``\tilde{\lambda}_j \theta_j`` (distinct from the 2019 productivity weight ``(\theta_j - 1)\tilde{\lambda}_j``), `first_order == 0`, and `second_order` gives the Harberger loss. At `point = :observed`, `H_mu` captures local curvature on revenue shares and `first_order` evaluates the Proposition 5 eq. (14) linear gradient — do not interpret `-0.5 * v' H_mu v` at `:observed` as distance to the frontier [baqaee_farhi_2020](@cite).
- **Typed error diagnostics**: `production_network` throws `ArgumentError` for `mu < 1`, non-positive output or final demand, invalid `nests`/`factors`, or negative share clipping exceeding `1%` when `check = true`. Calling `baqaee_farhi(net)` on a distorted network (`mu != 1`) emits a warning noting that the local Hessian is the efficient-economy formula; unconverged `bf_equilibrium` solves warn and set `converged = false`.

## References

- Atalay, E. (2017): [atalay_2017](@cite)
- Baqaee, D. R., & Farhi, E. (2019): [baqaee_farhi_2019](@cite)
- Baqaee, D. R., & Farhi, E. (2020): [baqaee_farhi_2020](@cite)
- Leontief, W. W. (1936): [leontief1936](@cite)
- Miller, R. E., & Blair, P. D. (2009): [miller_blair_2009](@cite)

**See also:** [Classical, Regional & Environmental Input-Output](@ref io_classical_env), [Multi-Regional Input-Output & GVC Accounting](@ref io_mrio), [Official IO Data Parsers & Balancing](@ref io_data), [Serialization & Reproducibility](@ref serialization_repro), [API Reference](@ref api_page).
