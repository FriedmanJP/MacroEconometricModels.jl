# [Continuous-Time HJB-KFE Economies](@id continuous_time_ha)

Continuous-time differential formulations cast incomplete-markets heterogeneous-agent economies as coupled Hamilton–Jacobi–Bellman (HJB) and Kolmogorov–Forward (KFE) partial differential equations, delivering sparse M-matrix linear systems, exact borrowing-constraint boundary conditions, and clean characterization of portfolio inaction regions [achdou_etal2022, kaplan_moll_violante2018](@cite). **MacroEconometricModels.jl** solves both one-asset continuous-time Aiyagari economies (`CTAiyagari`, `Presets.continuous_aiyagari`) and two-asset Kaplan–Moll–Violante liquid-illiquid HANK economies (`CTTwoAsset`, `Presets.kmv_two_asset`), with implicit upwind finite differences, hoisted sparse `lu` factorizations, stationarity and wealthy hand-to-mouth diagnostics, and continuous-time MIT transitions.

```@setup ct_ha
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(2026)
```

## Syntax

```julia
# One-asset continuous-time Aiyagari economy (Economy preset and direct API)
econ_ct = Presets.continuous_aiyagari(; alpha=0.36, rho=0.05, sigma=2.0, delta=0.05, I=500)
m_ct    = CTAiyagari(; alpha=0.36, rho=0.05, sigma=2.0, delta=0.05, a_max=30.0, I=500)
v, c, s, A, a, ok = ct_hjb(m_ct, r, w; max_iter=100, tol=1e-6, Delta=1000.0)
g       = ct_kfe(A, m_ct.I, a[2] - a[1])
ss_ct   = ct_steady_state(m_ct; tol=1e-6, max_iter=100)
tr_ct   = ct_mit_shock(m_ct, ss_ct, Z_path; dt=0.25, max_iter=300, tol=1e-6, damping=0.3)

# Two-asset continuous-time HANK (Kaplan-Moll-Violante)
econ_2a = Presets.kmv_two_asset(; Ib=40, Ia=40, cost=:kinked, B_supply=1.0)
m_2a    = CTTwoAsset(; Ib=40, Ia=40, cost=:kinked, chi0=0.04383, chi1=0.48236, chi2=0.40176)
st_2a   = ct_two_asset_stationarity(m_2a; margin=0.9)
sol_2a  = ct_two_asset_solve(m_2a; max_iter=200, tol=1e-6, Delta=1000.0)
ge_2a   = ct_two_asset_ge(m_2a; max_iter=60, tol=1e-4, relax_K=0.3, relax_rb=0.02)
tr_2a   = ct_two_asset_mit(m_2a, ge_2a, Z_path; dt=0.25, max_iter=200, tol=1e-5)
htm     = hand_to_mouth(sol_2a)
cm      = ceiling_mass(sol_2a)
```

## Quick Start

Solve a one-asset continuous-time Aiyagari economy through `Presets.continuous_aiyagari` and report its stationary HJB–KFE equilibrium:

```@example ct_ha
econ_ct = Presets.continuous_aiyagari(; I=80, a_max=30.0)
ss_ct_econ = steady_state(econ_ct; tol=1e-4, max_iter=50)
report(ss_ct_econ.block_states[:household])
```

Solve a two-asset continuous-time HANK household with kinked adjustment costs and display its portfolio aggregates, inaction behavior, and hand-to-mouth shares:

```@example ct_ha
m_kink = CTTwoAsset(; r_a=0.04, r_b=0.01, rho=0.08, a_max=25.0, b_max=5.0,
                    z=[0.5, 1.5], lambda=[0.3, 0.3], cost=:kinked,
                    chi0=0.05, chi1=1.0, chi2=2.0, a_kink=1.0,
                    a_power=0.5, b_power=0.5, Ib=18, Ia=18)
sol_k = ct_two_asset_solve(m_kink; tol=1e-5, max_iter=120, Delta=1.0)
report(sol_k)
```

## Model Specification

In the continuous-time Aiyagari economy [aiyagari1994, achdou_etal2022](@cite), a continuum of households holding wealth ``a \ge a_{\min}`` with two-state Poisson labor productivity ``z \in \{z_1, z_2\}`` (switching intensities ``\lambda_{z \to z'}``) solves the coupled Hamilton–Jacobi–Bellman and Kolmogorov–Forward PDEs:

```math
\rho v(a, z) = \max_{c > 0}\; u(c) + \partial_a v(a, z)\,(w z + r a - c) + \sum_{z' \ne z} \lambda_{z \to z'}\,[v(a, z') - v(a, z)], \qquad A^{\top} g = 0, \quad \int g(a, z)\,\mathrm{d}a = 1
```

where:
- ``\rho > 0`` is the continuous-time discount rate, ``u(c) = c^{1-\sigma}/(1-\sigma)``, and ``s(a, z) = w z + r a - c`` is the instantaneous saving drift subject to the state constraint ``s(a_{\min}, z) \ge 0``,
- ``A`` is the ``2I \times 2I`` sparse infinitesimal generator assembled by upwind finite differences (forward differences where ``s > 0``, backward where ``s < 0``) plus the Poisson switching intensities,
- ``A^{\top} g = 0`` is the exact adjoint KFE sharing the identical sparse generator ``A`` to determine the stationary wealth density ``g(a, z)``.

In the two-asset continuous-time HANK household (`CTTwoAsset` [kaplan_moll_violante2018](@cite)), households hold liquid bonds ``b`` earning ``r_b`` and illiquid capital ``a`` earning ``r_a > r_b``, transferring funds at rate ``d`` subject to adjustment cost ``\chi(d, a)``:

```math
\dot{b} = w z + r_b b - c - d - \chi(d, a), \qquad \dot{a} = r_a a + d, \qquad \chi(d, a) = \left[\chi_0 |x| + \frac{\chi_1^{-\chi_2}}{1 + \chi_2}|x|^{1 + \chi_2}\right]\bar{a}
```

where:
- ``\bar{a} = \max(a, a_{\text{kink}})`` and ``x = d / \bar{a}`` is the normalized deposit or withdrawal rate under `cost=:kinked`,
- the linear kink parameter ``\chi_0 > 0`` opens a strict inaction region ``|V_a / V_b - 1| \le \chi_0`` with ``d = 0``, generating wealthy hand-to-mouth households holding positive illiquid wealth at ``b = 0``,
- stationarity of illiquid wealth requires the maximum affordable withdrawal rate to exceed the illiquid return: ``\chi_1 (1 - \chi_0)^{1/\chi_2} > r_a`` (checked directly by `ct_two_asset_stationarity`).

## Empirical Usage

### One-Asset Continuous-Time MIT Transition

Solve the stationary continuous-time Aiyagari equilibrium directly via `ct_steady_state` and compute the exact nonlinear general-equilibrium transition following a temporary productivity shock via `ct_mit_shock`:

```@example ct_ha
m_ct = CTAiyagari(; I=60, a_max=30.0, rho=0.05, sigma=2.0, delta=0.05)
ss_ct = ct_steady_state(m_ct; tol=1e-5, max_iter=50)
Z_ct = [1.0 + 0.03 * exp(-0.4 * (n - 1) * 0.5) for n in 1:26]
tr_ct = ct_mit_shock(m_ct, ss_ct, Z_ct; dt=0.5, max_iter=200, tol=1e-5, damping=0.3)
report(tr_ct)
```

In stationary incomplete-markets equilibrium, precautionary saving depresses the real interest rate strictly below the rate of time preference (``r^* < \rho``), while the productivity shock raises capital investment smoothly before converging back to ``K_{\text{ss}}``.

![Continuous-time Aiyagari consumption and saving drift policies](../assets/plots/ct_policy.svg)
![Continuous-time Aiyagari consumption and saving drift policies (dark)](../assets/plots/ct_policy_dark.svg)

![Continuous-time Aiyagari stationary wealth density](../assets/plots/ct_distribution.svg)
![Continuous-time Aiyagari stationary wealth density (dark)](../assets/plots/ct_distribution_dark.svg)

### Two-Asset Stationarity Conditions

Under `cost=:quadratic`, withdrawals cap at the constant ``1 / \chi``, causing illiquid wealth to diverge above ``a^\star = 1 / (\chi r_a)``; always prefer `cost=:kinked` with `ct_two_asset_stationarity` and `ceiling_mass` checks before computing full general equilibrium via `ct_two_asset_ge` or `ct_two_asset_mit`.

### Declarative Continuous-Time Agents

Custom continuous-time single-asset agents can also be declared directly inside `@agent`:

```julia
ct_hh = @agent ContinuousHH begin
    @time continuous infinite
    @inputs r, w
    @outputs A, C
    @parameters rho = 0.05, sigma = 2.0
    @states begin
        @state a ∈ [0.0, 30.0] grid=UniformGrid(100)
    end
    @shocks z ~ PoissonJump([0.1, 0.2], [0.5, 0.5])
    @controls c
    @objective discount=rho flow=(c^(1 - sigma) / (1 - sigma))
    @drift ∂(a) = w * z + r * a - c
    @aggregate A := ∫(a); C := ∫(c)
end
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `I` | `Int` | `500` | Wealth grid node count in `CTAiyagari` and `Presets.continuous_aiyagari` |
| `Delta` | `Real` | `1000.0` | Implicit pseudo-time step in `ct_hjb` and `ct_two_asset_solve` |
| `hjb_tol` | `Real` | `1e-6` | Sup-norm value-function convergence tolerance for inner HJB solves |
| `dt` | `Real` | `0.25` | Time-step discretization in `ct_mit_shock` and `ct_two_asset_mit` |
| `Ib` / `Ia` | `Int` | `40` / `40` | Liquid and illiquid asset grid counts in `CTTwoAsset` and `Presets.kmv_two_asset` |
| `r_a` / `r_b` | `Real` | `0.05` / `0.02` | Illiquid and liquid asset returns (`r_a > r_b`) |
| `b_max` | `Real` | `20.0` | Upper bound of the liquid asset grid in `CTTwoAsset` |
| `cost` | `Symbol` | `:quadratic` (`CTTwoAsset`), `:kinked` (`Presets.kmv_two_asset`) | Portfolio adjustment cost functional |
| `chi` | `Real` | `2.0` | Quadratic adjustment-cost scale under `cost=:quadratic` |
| `chi0` / `chi1` / `chi2` / `a_kink` | `Real` | `0.04383` / `0.48236` / `0.40176` / `0.0219` | KMV kinked adjustment-cost parameters under `cost=:kinked` |
| `a_power` / `b_power` | `Real` | `1.0` / `1.0` | Power-spaced grid exponents in ``(0, 1]`` (`1.0` = uniform; smaller values pack nodes near `0`) |
| `dmax` | `Real` | `0.0` | Optional absolute cap on deposit rate (`0.0` defaults to `a_max + b_max`) |
| `relax_K` / `relax_rb` | `Real` | `0.3` / `0.02` | Damping weights on capital and liquid-rate updates in `ct_two_asset_ge` and `ct_two_asset_mit` |
| `margin` | `Real` | `0.9` | Safety margin on ``a_{\max} \le \text{margin} \cdot a^\star`` in `ct_two_asset_stationarity` |
| `check_stationarity` | `Bool` | `true` | Validate stationarity and ceiling mass inside `ct_two_asset_solve` |
| `V_init` | `Union{Nothing,Array}` | `nothing` | Optional warm-start ``I_b \times I_a \times 2`` value array |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `CTSteadyState{T}` | `r`, `w`, `K`, `L`, `a`, `g`, `v`, `c`, `s`, `A`, `converged` | `report`, `plot_result`, `irf` |
| `CTTransition{T}` | `t`, `Z`, `K`, `r`, `w`, `C`, `converged`, `iterations` | `report` |
| `CTTwoAssetSolution{T}` | `b`, `a`, `V`, `c`, `d`, `sb`, `sa`, `g`, `B`, `A`, `gen`, `hjb_converged`, `kfe_residual`, `hjb_iterations`, `bdelta`, `adelta` | `report`, `hand_to_mouth`, `ceiling_mass` |
| `CTTwoAssetGE{T}` | `r_a`, `r_b`, `w`, `tau`, `K`, `B`, `L`, `Y`, `solution`, `resid_illiquid`, `resid_liquid`, `markets_cleared`, `converged`, `iterations` | `report` |
| `CTTwoAssetTransition{T}` | `t`, `Z`, `K`, `r_a`, `r_b`, `w`, `B`, `C`, `converged`, `iterations` | `report` |

## Methodology

### Implicit Upwind HJB Discretization

At each HJB iteration ``n``, forward differences ``\partial_a^+ v`` and backward differences ``\partial_a^- v`` yield candidate saving drifts ``s_F = w z + r a - (u')^{-1}(\partial_a^+ v)`` and ``s_B = w z + r a - (u')^{-1}(\partial_a^- v)``; upwinding selects ``s_F`` when ``s_F > 0``, ``s_B`` when ``s_B < 0``, and zero drift otherwise [achdou_etal2022](@cite). This Barles–Souganidis monotone scheme guarantees that ``B = (\Delta^{-1} + \rho) I - A^n`` is an M-matrix, ensuring unconditional stability for arbitrarily large implicit steps ``\Delta``:

```math
\left(\left(\frac{1}{\Delta} + \rho\right) I - A^n\right) v^{n+1} = u(c^n) + \frac{1}{\Delta} v^n, \qquad \left(I - \Delta t \, A_n^{\top}\right) g^{n+1} = g^n
```

where:
- ``A^n`` is the sparse infinitesimal generator whose rows sum identically to zero,
- symbolic sparsity patterns and invariant KFE operators ``I - \Delta_{\text{kfe}} A^{\top}`` are factorized via hoisted sparse `lu`, eliminating repeated symbolic analysis across iterations,
- two-asset integrals apply exact trapezoidal cell weights `bdelta` and `adelta` matching power-spaced grids so probability mass integrates identically to unity even with dense node clustering near ``b = 0``.

### Error Diagnostics

- **`SingularSystemError`**: raised by `ct_kfe` if an overly coarse grid produces a singular adjoint generator ``A^{\top}`` (remedy: increase `I`).
- **`ArgumentError`**: raised when `r_a <= r_b`, `margin` lies outside `(0, 1]`, adjustment-cost parameters are non-positive, or `max_ceiling_mass` is passed to `ct_two_asset_stationarity` without `solution`.
- **`SpecificationError`**: raised for malformed continuous-time `@agent` declarations.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Idiosyncratic Agent Problems](@ref idiosyncratic_agent_blocks), [Sequence-Space General Equilibrium](@ref sequence_space_jacobian), [Parametric Distribution Dynamics](@ref parametric_density_dynamics), [Perpetual-Youth OLG Models](@ref perpetual_youth_olg), [Finite-Cohort Life-Cycle OLG](@ref lifecycle_olg), [Structural Macroeconomics API](@ref api_structural).
