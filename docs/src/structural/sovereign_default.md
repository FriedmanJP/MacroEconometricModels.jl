# [Sovereign Default Pricing](@id sovereign_default)

Endogenous default-risk bond pricing models explain countercyclical emerging-market sovereign spreads, procyclical borrowing, sudden stops, and the debt-dilution tradeoffs of long-maturity sovereign bonds [eaton_gersovitz1981, arellano2008, hatchondo_martinez2009, chatterjee_eyigungor2012](@cite). **MacroEconometricModels.jl** implements Markov-perfect sovereign default equilibria as a pure open-world `AbstractBlock` plug-in (`EndogenousPricingBlock`) with modular default output costs (`AbstractDefaultCost`), modular international lender pricing kernels (`AbstractLenderKernel`), four convergence-certified numerical backends (`:discrete`, `:interpolated`, `:chatterjee_eyigungor`, `:taste_shocks`), thread-count-invariant simulation (`simulate`), and ergodic macro-finance diagnostics (`sovereign_moments`, `debt_laffer_curve`, `default_event_study`).

```@setup sov_doc
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(2026)
```

## Syntax

```julia
# Open-world EndogenousPricingBlock constructor (composes directly into Economy)
blk = EndogenousPricingBlock(; name=:sovereign, b_min=-0.45, b_max=0.05, n_b=101,
                             n_y=21, rho_y=0.945, sigma_y=0.025, beta=0.953,
                             gamma=2.0, theta_reentry=0.282, delta=1.0,
                             coupon=0.0, recovery=0.0,
                             default_cost=ArellanoCost(0.969),
                             lender=RiskNeutralLender(0.017),
                             mode=:discrete, damping=0.5, howard_steps=10,
                             init_horizon=0, max_iter=500, tol=1e-6)

# Modular default output costs and lender kernels
c_ar   = ArellanoCost(; y_hat_fraction=0.969, mean_y=1.0)
c_quad = QuadraticCost(; d0=-0.18819, d1=0.24558)
c_prop = ProportionalCost(; loss_fraction=0.05)
c_fn   = CallableDefaultCost(y -> 0.94 * y)
l_rn   = RiskNeutralLender(; r_f=0.01)
l_ra   = RiskAverseLender(; r_f=0.01, kappa_y=5.0)

# Solve MPE directly on block or via Economy / HowardVFI
sol = solve(blk; mode=blk.mode, max_iter=blk.max_iter, tol=blk.tol,
            damping=blk.damping, howard_steps=blk.howard_steps,
            init_horizon=blk.init_horizon, threaded=true)
sol = solve(econ::Economy)
sol = solve(econ::Economy, HowardVFI(; max_iter=500, tol=1e-6, howard_steps=10))

# Thread-invariant simulation and sovereign diagnostics
sim = simulate(sol; T_sim=10_000, burnin=1_000, n_paths=1, rng=nothing, seed=nothing)
mom = sovereign_moments(sol; T_sim=20_000, burnin=1_000, n_paths=4, seed=42)
lc  = debt_laffer_curve(sol, y_idx)
ev  = default_event_study(sol; pre_window=12, post_window=8, T_sim=50_000,
                          burnin=1_000, seed=42)

# Canonical sovereign default presets
e_ar = Presets.arellano_2008(; n_b=151, n_y=21, mode=:discrete)
e_ce = Presets.chatterjee_eyigungor_2012(; n_b=121, n_y=21, mode=:chatterjee_eyigungor)
e_hm = Presets.hatchondo_martinez_2009(; n_b=51, n_y=15, mode=:interpolated)
```

## Quick Start

Solve the Arellano (2008) one-period sovereign default economy and display the equilibrium summary table:

```@example sov_doc
e_ar = Presets.arellano_2008(; n_b=71, n_y=15, tol=1e-6)
sol_ar = solve(e_ar)
report(sol_ar)
```

Compute simulated ergodic moments—annualized default frequency, spread mean and volatility, debt-to-GDP ratio, and countercyclical spread and trade-balance correlations:

```@example sov_doc
mom_ar = sovereign_moments(sol_ar; T_sim=5_000, burnin=500, n_paths=2, seed=42)
report(mom_ar)
```

## Model Specification

A benevolent sovereign government with CRRA preferences ``u(c) = (c^{1-\gamma} - 1)/(1 - \gamma)`` and stochastic endowment ``y_t`` chooses each period in good financial standing whether to repay existing geometric long-term debt ``b_t \le 0`` (maturation rate ``\delta \in (0, 1]``, per-period coupon ``\kappa \ge 0``) or default into financial autarky [arellano2008, chatterjee_eyigungor2012](@cite):

```math
V(b, y) = \max\bigl\{V^r(b, y),\, V^d(y)\bigr\},
\qquad
V^r(b, y) = \max_{b'} \left\{ u\!\left(y + [\delta + (1 - \delta)\kappa] b - q(b', y)[b' - (1 - \delta) b]\right) + \beta\, \mathbb{E}\!\left[V(b', y') \mid y\right] \right\},
```

where:
- ``\delta = 1, \kappa = 0`` specializes to one-period discount bonds [arellano2008](@cite), while ``\delta < 1`` represents geometric long-maturity coupon bonds with average duration ``1 / \delta`` quarters [hatchondo_martinez2009, chatterjee_eyigungor2012](@cite),
- ``V^d(y) = u(h(y)) + \beta\, \mathbb{E}[\theta V(0, y') + (1 - \theta) V^d(y') \mid y]`` is the value of financial autarky with output cost ``h(y) \le y`` (`default_output`) and market re-entry probability ``\theta \in (0, 1]``,
- ``q(b', y)`` is the endogenous equilibrium bond price schedule at issuance choice ``b'`` and current income ``y``.

Competitive international lenders with stochastic discount factor ``M(y, y')`` [bianchi_hatchondo_martinez2018](@cite) price the bond recursively to satisfy zero expected excess profits:

```math
q(b', y) = \mathbb{E}\!\left[M(y, y') \left\{ \bigl(1 - d(b', y')\bigr)\bigl[\delta + (1 - \delta)\kappa + (1 - \delta)\, q\bigl(b'(b', y'), y'\bigr)\bigr] + d(b', y')\, \rho_{\text{rec}} [\delta + (1 - \delta)\kappa] \right\} \middle|\, y\right],
```

where:
- ``d(b', y') \in \{0, 1\}`` indicates next-period default (`1` when ``V^d(y') > V^r(b', y')``),
- ``M(y, y') = (1 + r_f)^{-1}`` under [`RiskNeutralLender`](@ref) or ``\exp(-\log(1+r_f) - \kappa_y \varepsilon_{y'} - \tfrac{1}{2}\kappa_y^2 \sigma_y^2)`` under [`RiskAverseLender`](@ref),
- ``\rho_{\text{rec}} \in [0, 1)`` is the lender recovery share upon default, and annualized yield-to-maturity spreads satisfy ``s(q) = (1 + r_{\text{ytm}}(q))^4 - (1 + r_f)^4``.

## Empirical Usage

### Debt Laffer Curve and Default Event Study

The sovereign issuance revenue schedule ``R(b', y) = -q(b', y) b'`` peaks at the borrowing limit ``b^*`` beyond which additional debt issuance lowers total funds raised due to surging default risk. Evaluate [`debt_laffer_curve`](@ref) at median income and average macroeconomic dynamics around default episodes with [`default_event_study`](@ref):

```@example sov_doc
lc_ar = debt_laffer_curve(sol_ar)
report(lc_ar)
```

```@example sov_doc
ev_ar = default_event_study(sol_ar; pre_window=8, post_window=4,
                            T_sim=15_000, burnin=500, seed=42)
report(ev_ar)
```

### Continuous-State Long-Duration Debt Equilibrium

Discretizing ``(b, y)`` on coarse grids introduces spurious sawtooth jumps in ``q(b', y)`` as the default cutoff hops across discrete income nodes [hatchondo_martinez_sapriza2010](@cite). [`Presets.hatchondo_martinez_2009`](@ref) pairs PCHIP cubic-Hermite interpolation in ``b'`` with exact Gauss–Legendre integration above the continuous default income threshold ``y^*(b')`` (`mode=:interpolated`) and finite-horizon backward warm-starting (`init_horizon`):

```@example sov_doc
e_hm = Presets.hatchondo_martinez_2009(; n_b=35, n_y=9, mode=:interpolated, tol=1e-5)
sol_hm = solve(e_hm)
report(sol_hm)
```

For multi-period exclusion with long-maturity debt (`delta = 0.05, theta_reentry = 0.0385`), [`Presets.chatterjee_eyigungor_2012`](@ref) uses `mode=:chatterjee_eyigungor` (analytical upper-envelope integration over bounded i.i.d. transitory shocks ``m \sim U[-\bar{m}, \bar{m}]``) to guarantee monotone limit-cycle-free convergence, while `mode=:taste_shocks` implements extreme-value Logit smoothing across borrowing and default choices [dvorkin_etal2021](@cite).

## Options

### EndogenousPricingBlock Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `b_min` | `Real` | `-0.45` | Lower bound of the net-foreign-asset grid (maximum debt `-b_min`). |
| `b_max` | `Real` | `0.05` | Upper bound of the net-foreign-asset grid (`>= 0`). |
| `n_b` | `Int` | `101` | Number of net-foreign-asset grid points (`>= 5`). |
| `n_y` | `Int` | `21` | Number of Tauchen discrete income states (`>= 3`). |
| `beta` | `Real` | `0.953` | Sovereign subjective discount factor in `(0, 1)`. |
| `gamma` | `Real` | `2.0` | CRRA relative risk aversion (`> 0`). |
| `theta_reentry` | `Real` | `0.282` | Quarterly market re-entry probability after default in `(0, 1]`. |
| `delta` | `Real` | `1.0` | Geometric debt maturation fraction per quarter in `(0, 1]`. |
| `coupon` | `Real` | `0.0` | Per-quarter coupon on non-maturing long-term debt (`>= 0`). |
| `recovery` | `Real` | `0.0` | Lender recovery fraction upon sovereign default in `[0, 1)`. |
| `mode` | `Symbol` | `:discrete` | Solver backend: `:discrete`, `:interpolated`, `:chatterjee_eyigungor`, or `:taste_shocks`. |
| `m_bar` | `Real` | `0.006` | Half-width of bounded i.i.d. transitory shock ``m`` for `:chatterjee_eyigungor`. |
| `sigma_b` | `Real` | `0.005` | Borrowing-choice Logit taste-shock scale for `:taste_shocks`. |
| `sigma_d` | `Real` | `0.005` | Default-choice Logit taste-shock scale for `:taste_shocks`. |
| `damping` | `Real` | `0.5` | Bond-price fixed-point relaxation weight in `(0, 1]`. |
| `howard_steps` | `Int` | `10` | Howard acceleration steps per Bellman iteration (`:discrete` and `:chatterjee_eyigungor`). |
| `init_horizon` | `Int` | `0` | Finite-horizon backward warm-start periods (`>= 0`). |
| `max_iter` | `Int` | `500` | Maximum outer fixed-point iterations (`>= 1`). |
| `tol` | `Real` | `1e-6` | Sup-norm convergence tolerance on ``(V, q)``. |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `SovereignDefaultSolution{T,B}` | `block`, `q`, `V`, `V_repay`, `V_default`, `b_policy`, `b_policy_idx`, `default_policy`, `default_prob`, `spread`, `converged`, `iterations`, `residual`, `residual_history` | `report(sol)`, `refs(sol)`, `simulate`, `sovereign_moments`, `debt_laffer_curve`, `default_event_study` |
| `SovereignMoments{T}` | `default_rate_ann`, `mean_spread_bps`, `std_spread_bps`, `mean_debt_to_gdp`, `mean_debt_to_annual_gdp`, `corr_spread_y`, `corr_tby_y`, `rel_std_c_y`, `exclusion_share`, `T_sim`, `n_paths`, `manifest` | `report(m; repro=false)`, `refs(m)` |
| `DebtLafferCurve{T}` | `y_idx`, `y_val`, `b_grid`, `q_schedule`, `revenue`, `peak_b`, `peak_revenue`, `laffer_region` | `report(lc)`, `refs(lc)` |
| `SovereignEventStudy{T}` | `horizons`, `n_events`, `output`, `consumption`, `debt_to_gdp`, `spread_bps`, `trade_balance_gdp`, `manifest` | `report(ev; repro=false)`, `refs(ev)` |

## Methodology

### Four Convergence-Certified MPE Backends

1. **`:discrete`**: Standard grid Bellman maximization accelerated by Howard policy-evaluation steps (`howard_steps`), matching [arellano2008](@citet) and advertising `HasGlobalVFI()` for `HowardVFI` dispatch.
2. **`:interpolated`**: Fritsch–Carlson monotone PCHIP cubic-Hermite interpolation in ``b'`` combined with unimodal sub-interval golden-section search and 12-point Gauss–Legendre integration above the continuous default income threshold ``\log y^*(b')`` [hatchondo_martinez2009, hatchondo_martinez_sapriza2010](@cite).
3. **`:chatterjee_eyigungor`**: Exact analytical upper-envelope stack over bounded i.i.d. shocks ``m \sim U[-\bar{m}, \bar{m}]`` with closed-form CRRA utility antiderivatives and zero-bias defect-correction Howard acceleration, eliminating discrete limit cycles on long-maturity sovereign debt [chatterjee_eyigungor2012](@cite).
4. **`:taste_shocks`**: Log-sum-exp stabilized extreme-value Logit smoothing over borrowing choices (`sigma_b`) and repayment/default (`sigma_d`) following [dvorkin_etal2021](@citet).

### Open-World Economy Composition

`EndogenousPricingBlock <: AbstractBlock` implements the standard six-method `AbstractBlock` protocol (`block_name`, `block_ports`, `block_parameters`, `block_capabilities`, `block_steady_state`, `block_transition`) with default ports `inputs = [:r_f]` and `outputs = [:spread, :default_prob, :debt_to_gdp, :q_mean]`. It therefore composes seamlessly with downstream `@block` banking or fiscal blocks inside multi-block `Economy` graphs and supports deterministic `transition` paths to global risk-free rate shocks without modifying core DSL parser or IR files.

### Error Diagnostics

- **`ArgumentError`**: thrown if grid bounds fail `b_min < 0 <= b_max`, if `mode` is not one of the four supported backends, if preference or maturity parameters violate their domain bounds, or if `y_idx` in `debt_laffer_curve` is out of range.
- **`SpecificationError`**: thrown if a custom subtype of `AbstractDefaultCost` does not implement [`default_output`](@ref).

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Custom Model Extensions](@ref extending_blocks), [Discrete Dynamic Programming](@ref discrete_dynamic_programming), [Idiosyncratic Agent Problems](@ref idiosyncratic_agent_blocks), [Structural Macroeconomics API](@ref api_structural).
