# [Continuous-Time HJB-KFE Economies](@id continuous_time_ha)

Continuous-time differential formulations cast incomplete-markets heterogeneous-agent economies as coupled Hamilton–Jacobi–Bellman (HJB) and Kolmogorov–Forward (KFE) partial differential equations, delivering sparse M-matrix linear systems, exact borrowing-constraint boundary conditions, and sharp characterization of portfolio inaction regions [achdou_etal2022, kaplan_moll_violante2018](@cite). **MacroEconometricModels.jl** lowers `@time continuous` [`@agent`](@ref) specifications directly to hoisted sparse-`lu` upwind finite-difference HJB–KFE solvers for both one-asset continuous-time Aiyagari and two-asset liquid–illiquid Kaplan–Moll–Violante (KMV) economies, supporting `steady_state`, `transition`, `solve(..., SSJ())`, and hand-to-mouth diagnostics (`Presets.continuous_aiyagari` and `Presets.kmv_two_asset` offer pre-packaged convenience equivalents).

## Syntax

```julia
# Transparent continuous-time @agent + @block Economy workflow
ss_ct = steady_state(econ_ct; tol=1e-8, max_iter=100)
tr_ct = transition(econ_ct, Z_path; ss=ss_ct, dt=0.25, tol=1e-6)
sol_ct = solve(econ_ct, SSJ(; T_horizon=24, n_reduced=6); ss=ss_ct)
htm = hand_to_mouth(ss_ct)
cm = ceiling_mass(ss_ct)

# Underlying one-asset and two-asset PDE solver functions
v, c, s, A, a, ok = ct_hjb(m_ct, r, w; max_iter=100, tol=1e-6, Delta=1000.0)
g = ct_kfe(A, m_ct.I, a[2] - a[1])
ss_pde = ct_steady_state(m_ct; tol=1e-6, max_iter=100)
tr_pde = ct_mit_shock(m_ct, ss_pde, Z_path; dt=0.25, max_iter=300, tol=1e-6, damping=0.3)
st_2a = ct_two_asset_stationarity(m_2a; margin=0.9)
sol_2a = ct_two_asset_solve(m_2a; max_iter=200, tol=1e-6, Delta=1000.0)
ge_2a = ct_two_asset_ge(m_2a; max_iter=60, tol=1e-4, relax_K=0.3, relax_rb=0.02)
tr_2a = ct_two_asset_mit(m_2a, ge_2a, Z_path; dt=0.25, max_iter=200, tol=1e-5)
```

## Quick Start

Declare a one-asset continuous-time Aiyagari economy [achdou_etal2022](@cite) transparently with `@agent`, `@block`, and `Economy`, then solve and report its stationary HJB–KFE equilibrium:

```@example ct_ha
using MacroEconometricModels
ct1_hh = @agent CT1Household begin
    @time continuous infinite
    @inputs r, w
    @outputs A, C
    @parameters begin
        rho = 0.05
        sigma = 2.0
    end
    @states begin
        @state a ∈ [0.0, 30.0] grid=UniformGrid(100)
    end
    @shocks begin
        z ~ PoissonJump([0.1, 0.2], [0.5, 0.5])
    end
    @controls c
    @objective discount=rho flow=(c^(1.0 - sigma) / (1.0 - sigma))
    @drift begin
        ∂(a) = w * z + r * a - c
    end
    @aggregate begin
        A := ∫(a)
        C := ∫(c)
    end
end
ct1_firms = @block CT1Firms begin
    @inputs K, Z
    @outputs r, w, Y
    @parameters begin
        alpha = 0.36
        delta = 0.05
        L_bar = 0.15
    end
    @equations begin
        :r => r[t] = alpha * Z[t] * (K[t - 1] / L_bar)^(alpha - 1.0) - delta
        :w => w[t] = (1.0 - alpha) * Z[t] * (K[t - 1] / L_bar)^alpha
        :Y => Y[t] = Z[t] * K[t - 1]^alpha * L_bar^(1.0 - alpha)
    end
end
ct1_mkt = @block CT1Market begin
    @inputs A, K
    @outputs asset_mkt
    @equations begin
        :asset_mkt => asset_mkt[t] = A[t] - K[t]
    end
end
econ_ct1 = Economy(ct1_firms, ct1_hh, ct1_mkt; name=:ct_aiyagari,
    unknowns=[:K], targets=[:asset_mkt], ge_shocks=[:Z],
    exogenous=(Z=1.0,), shock_rho=0.9, shock_sigma=0.01)
ss_ct1 = steady_state(econ_ct1; tol=1e-8, max_iter=80)
report(ss_ct1.block_states[:CT1Household])
```

Declare a two-asset continuous-time liquid–illiquid household economy with quadratic portfolio adjustment costs, solve the joint `(K, r_b)` general equilibrium, and report portfolio shares, hand-to-mouth masses, and ceiling mass:

```@example ct_ha
ct2_hh = @agent CT2Household begin
    @time continuous infinite
    @inputs r_a, r_b, w, tau
    @outputs B, A, C
    @parameters begin
        rho = 0.10
        sigma = 2.0
        chi = 2.0
    end
    @states begin
        @state b ∈ [0.0, 5.0] grid=UniformGrid(14)
        @state a ∈ [0.0, 6.0] grid=UniformGrid(14)
    end
    @shocks begin
        z ~ PoissonJump([0.6, 1.4], [0.4, 0.4])
    end
    @controls c, d
    @objective discount=rho flow=(c^(1.0 - sigma) / (1.0 - sigma))
    @drift begin
        ∂(b) = w * z - tau + r_b * b - d - 0.5 * chi * d^2 - c
        ∂(a) = r_a * a + d
    end
    @aggregate begin
        B := ∫(b)
        A := ∫(a)
        C := ∫(c)
    end
end
ct2_firms = @block CT2Firms begin
    @inputs K, r_b, Z
    @outputs r_a, w, Y, tau
    @parameters begin
        alpha = 0.36
        delta = 0.05
        L_bar = 1.0
        B_supply = 1.0
    end
    @equations begin
        :r_a => r_a[t] = alpha * Z[t] * (K[t - 1] / L_bar)^(alpha - 1.0) - delta
        :w   => w[t] = (1.0 - alpha) * Z[t] * (K[t - 1] / L_bar)^alpha
        :Y   => Y[t] = Z[t] * K[t - 1]^alpha * L_bar^(1.0 - alpha)
        :tau => tau[t] = r_b[t] * B_supply
    end
end
ct2_mkt = @block CT2Market begin
    @inputs A, K, B
    @outputs asset_mkt, bond_mkt
    @parameters begin
        B_supply = 1.0
    end
    @equations begin
        :asset_mkt => asset_mkt[t] = A[t] - K[t]
        :bond_mkt  => bond_mkt[t] = B[t] - B_supply
    end
end
econ_ct2 = Economy(ct2_firms, ct2_hh, ct2_mkt; name=:ct_two_asset,
    unknowns=[:K, :r_b], targets=[:asset_mkt, :bond_mkt], ge_shocks=[:Z],
    exogenous=(Z=1.0,), shock_rho=0.9, shock_sigma=0.01)
ss_ct2 = steady_state(econ_ct2; K_init=5.18, rb_init=0.004, tol=2e-3, max_iter=60, hjb_tol=1e-4, hjb_max_iter=150)
report(ss_ct2.block_states[:CT2Household].solution)
```

## Model Specification

In the continuous-time Aiyagari economy [aiyagari1994, achdou_etal2022](@cite), a continuum of households holding wealth ``a \ge a_{\min}`` with two-state Poisson labor productivity ``z \in \{z_1, z_2\}`` (switching intensities ``\lambda_{z \to z'}``) solves the coupled Hamilton–Jacobi–Bellman and Kolmogorov–Forward PDEs:

```math
\rho v(a, z) = \max_{c > 0}\; u(c) + \partial_a v(a, z)\,(w z + r a - c) + \sum_{z' \ne z} \lambda_{z \to z'}\,[v(a, z') - v(a, z)], \qquad A^{\top} g = 0, \quad \int g(a, z)\,\mathrm{d}a = 1
```

where:
- ``\rho > 0`` is the continuous-time discount rate, ``u(c) = c^{1-\sigma}/(1-\sigma)``, and ``s(a, z) = w z + r a - c`` is the instantaneous saving drift subject to the state constraint ``s(a_{\min}, z) \ge 0``,
- ``A`` is the ``2I \times 2I`` sparse infinitesimal generator assembled by upwind finite differences (forward differences where ``s > 0``, backward where ``s < 0``) plus Poisson switching intensities,
- ``A^{\top} g = 0`` is the exact adjoint KFE sharing the identical sparse generator ``A`` to determine the stationary wealth density ``g(a, z)``.

In the two-asset continuous-time HANK economy [kaplan_moll_violante2018](@cite), households hold liquid bonds ``b`` earning ``r_b`` and illiquid capital ``a`` earning ``r_a > r_b``, transferring funds at rate ``d`` subject to portfolio adjustment cost ``\chi(d, a)``:

```math
\dot{b} = w z - \tau + r_b b - c - d - \chi(d, a), \qquad \dot{a} = r_a a + d, \qquad \chi(d, a) = \left[\chi_0 |x| + \frac{\chi_1^{-\chi_2}}{1 + \chi_2}|x|^{1 + \chi_2}\right]\bar{a}
```

where:
- ``\bar{a} = \max(a, a_{\text{kink}})`` and ``x = d / \bar{a}`` is the normalized deposit or withdrawal rate under the KMV kinked adjustment-cost schedule,
- the linear kink parameter ``\chi_0 > 0`` opens a strict inaction region ``|V_a / V_b - 1| \le \chi_0`` with ``d = 0``, generating wealthy hand-to-mouth households holding positive illiquid wealth at ``b = 0``,
- stationarity of illiquid wealth requires the maximum affordable withdrawal rate to exceed the illiquid return: ``\chi_1 (1 - \chi_0)^{1/\chi_2} > r_a`` (checked directly by `ct_two_asset_stationarity`).

## Empirical Usage

### One-Asset MIT Transition and Sequence-Space Jacobian

Compute the exact nonlinear general-equilibrium transition following a temporary TFP shock via `transition`, and compare with the linearized continuous-time fake-news sequence-space impulse responses via `solve(..., SSJ())`:

```@example ct_ha
Z_ct1 = [1.0 + 0.01 * exp(-0.25 * (t - 1)) for t in 1:25]
Z_ct1[end] = 1.0
tr_ct1 = transition(econ_ct1, Z_ct1; ss=ss_ct1, dt=0.25, tol=1e-7)
report(tr_ct1)
sol_ct1 = solve(econ_ct1, SSJ(; T_horizon=24, n_reduced=6); ss=ss_ct1)
fig_pol = plot_result(ss_ct1.block_states[:CT1Household]; view=:policy)
fig_dist = plot_result(ss_ct1.block_states[:CT1Household]; view=:distribution)
report(irf(sol_ct1, 12))
```

In stationary incomplete-markets equilibrium, precautionary saving depresses the real interest rate strictly below the discount rate (``r^* < \rho``), while the productivity shock raises capital investment smoothly before converging back to ``K_{\text{ss}}``.

![Continuous-time Aiyagari consumption and saving drift policies](../assets/plots/ct_policy.svg)
![Continuous-time Aiyagari consumption and saving drift policies (dark)](../assets/plots/ct_policy_dark.svg)

![Continuous-time Aiyagari stationary wealth density](../assets/plots/ct_distribution.svg)
![Continuous-time Aiyagari stationary wealth density (dark)](../assets/plots/ct_distribution_dark.svg)

### Two-Asset KMV Kinked Adjustment Cost

Under quadratic adjustment costs, withdrawals cap at the constant ``1 / \chi``, causing illiquid wealth to diverge above ``a^\star = 1 / (\chi r_a)``. Specifying the kinked KMV adjustment cost inside `@drift` and solving the household block at fixed prices `(r_a = 0.05, r_b = 0.01, w = 1.0, tau = 0.01)` opens a genuine inaction band ``d = 0`` and produces wealthy hand-to-mouth households holding positive illiquid assets alongside zero liquid buffer:

```@example ct_ha
kmv_hh = @agent KMVHousehold begin
    @time continuous infinite
    @inputs r_a, r_b, w, tau
    @outputs B, A, C
    @parameters begin
        rho = 0.08
        sigma = 2.0
        chi0 = 0.05
        chi1 = 1.0
        chi2 = 2.0
        a_kink = 0.1
    end
    @states begin
        @state b ∈ [0.0, 5.0] grid=PowerGrid(18)
        @state a ∈ [0.0, 10.0] grid=PowerGrid(18)
    end
    @shocks begin
        z ~ PoissonJump([0.5, 1.5], [0.3, 0.3])
    end
    @controls c, d
    @objective discount=rho flow=(c^(1.0 - sigma) / (1.0 - sigma))
    @drift begin
        ∂(b) = w * z - tau + r_b * b - d - (chi0 * abs(d) + (abs(d) / max(a, a_kink))^(1.0 + chi2) * chi1^(-chi2) / (1.0 + chi2) * max(a, a_kink)) - c
        ∂(a) = r_a * a + d
    end
    @aggregate begin
        B := ∫(b)
        A := ∫(a)
        C := ∫(c)
    end
end
econ_kmv = Economy(kmv_hh; name=:kmv_kinked,
    exogenous=(r_a=0.05, r_b=0.01, w=1.0, tau=0.01))
ss_kmv = steady_state(econ_kmv)
report(ss_kmv)
```

Notice that `chi1 * (1 - chi0)^(1 / chi2) = 0.975 > r_a`, ensuring bounded illiquid wealth accumulation without ceiling pile-up while generating substantial hand-to-mouth masses (`hand_to_mouth(ss_kmv)` reports `6.6%` poor and `18.1%` wealthy hand-to-mouth households alongside `ceiling_mass(ss_kmv)`).

### Two-Asset General-Equilibrium Transition

Propagate a transitory productivity shock through the two-asset `econ_ct2` economy using coupled backward HJB sweeps and forward KFE cell-mass updates with safeguarded Anderson acceleration:

```@example ct_ha
Z_ct2 = [1.0 + 0.02 * 0.6^(n - 1) for n in 1:11]
Z_ct2[1] = 1.0
tr_ct2 = transition(econ_ct2, Z_ct2; ss=ss_ct2, dt=0.5, tol=2e-3, max_iter=60)
report(tr_ct2)
```

Because illiquid capital adjusts sluggishly through portfolio deposits, the liquid return ``r_b`` adjusts rapidly to clear the bond market on impact while aggregate capital ``K`` builds gradually toward its peak before returning to steady state.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `I` | `Int` | `500` | Wealth grid node count in `CTAiyagari` (when `a_grid === nothing`) |
| `a_grid` | `Union{Nothing,AbstractVector}` | `nothing` | Optional strictly increasing (possibly non-uniform) wealth grid vector in `CTAiyagari`, e.g., `build_grid(GeometricGrid(150), 0.0, 30.0)` |
| `Delta` | `Real` | `1000.0` | Implicit pseudo-time step in `ct_hjb` and `ct_two_asset_solve` |
| `hjb_tol` | `Real` | `1e-6` | Sup-norm value-function convergence tolerance for inner HJB solves |
| `dt` | `Real` | `0.25` | Time-step discretization in `ct_mit_shock`, `ct_two_asset_mit`, and `transition` |
| `Ib` / `Ia` | `Int` | `40` / `40` | Liquid and illiquid asset grid counts in `CTTwoAsset` |
| `r_a` / `r_b` | `Real` | `0.05` / `0.02` | Illiquid and liquid asset returns (`r_a > r_b`) |
| `b_max` | `Real` | `20.0` | Upper bound of the liquid asset grid in `CTTwoAsset` |
| `cost` | `Symbol` | `:quadratic` | Portfolio adjustment cost functional (`:quadratic` or `:kinked`) |
| `chi` | `Real` | `2.0` | Quadratic adjustment-cost scale under `cost=:quadratic` |
| `chi0` / `chi1` / `chi2` / `a_kink` | `Real` | `0.04383` / `0.48236` / `0.40176` / `0.0219` | KMV kinked adjustment-cost parameters under `cost=:kinked` |
| `a_power` / `b_power` | `Real` | `1.0` / `1.0` | Power-spaced grid exponents in ``(0, 1]`` (`1.0` = uniform; smaller values cluster near `0`) |
| `dmax` | `Real` | `0.0` | Optional absolute cap on deposit rate (`0.0` defaults to `a_max + b_max`) |
| `relax_K` / `relax_rb` | `Real` | `0.3` / `0.02` | Damping weights on capital and liquid-rate updates in `ct_two_asset_ge` and `ct_two_asset_mit` |
| `margin` | `Real` | `0.9` | Safety margin on ``a_{\max} \le \text{margin} \cdot a^\star`` in `ct_two_asset_stationarity` |
| `check_stationarity` | `Bool` | `true` | Validate stationarity and ceiling mass inside `ct_two_asset_solve` |
| `V_init` | `Union{Nothing,AbstractArray}` | `nothing` | Optional warm-start ``I_b \times I_a \times n_y`` value array |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `MultiBlockSteadyState{T,E}` | `aggregates`, `prices`, `block_states`, `residual_norm`, `converged` | `report`, `hand_to_mouth`, `ceiling_mass` |
| `EconomyTransition{T,E}` | `economy`, `steady_state`, `paths`, `shocks`, `T_periods`, `max_residual`, `converged` | `report` |
| `SSJEconomySolution{T,E}` | `unknowns`, `targets`, `T_horizon`, `H_U`, `H_Z`, `G_U`, `G1`, `impact` | `report`, `irf`, `fevd`, `simulate` |
| `CTSteadyState{T}` | `r`, `w`, `K`, `L`, `a`, `g`, `v`, `c`, `s`, `A`, `converged` | `report`, `plot_result`, `irf` |
| `CTTransition{T}` | `t`, `Z`, `K`, `r`, `w`, `C`, `converged`, `iterations` | `report` |
| `CTTwoAssetSolution{T}` | `b`, `a`, `V`, `c`, `d`, `sb`, `sa`, `g`, `B`, `A`, `gen`, `hjb_converged`, `kfe_residual`, `hjb_iterations`, `bdelta`, `adelta` | `report`, `hand_to_mouth`, `ceiling_mass` |
| `CTTwoAssetGE{T}` | `r_a`, `r_b`, `w`, `tau`, `K`, `B`, `L`, `Y`, `solution`, `resid_illiquid`, `resid_liquid`, `markets_cleared`, `converged`, `iterations` | `report` |
| `CTTwoAssetTransition{T}` | `t`, `Z`, `K`, `r_a`, `r_b`, `w`, `B`, `C`, `converged`, `iterations` | `report` |

## Methodology

### Implicit Upwind HJB Discretization

At each HJB iteration ``n``, forward differences ``\partial_a^+ v`` and backward differences ``\partial_a^- v`` yield candidate saving drifts ``s_F = w z + r a - (u')^{-1}(\partial_a^+ v)`` and ``s_B = w z + r a - (u')^{-1}(\partial_a^- v)``; upwinding selects ``s_F`` when ``s_F > 0``, ``s_B`` when ``s_B < 0``, and zero drift otherwise [achdou_etal2022](@cite). This monotone scheme guarantees that ``B = (\Delta^{-1} + \rho) I - A^n`` is an M-matrix, ensuring unconditional stability for arbitrarily large implicit steps ``\Delta``:

```math
\left(\left(\frac{1}{\Delta} + \rho\right) I - A^n\right) v^{n+1} = u(c^n) + \frac{1}{\Delta} v^n, \qquad \left(I - \Delta t \, A_n^{\top}\right) g^{n+1} = g^n
```

where:
- ``A^n`` is the sparse infinitesimal generator whose rows sum identically to zero,
- symbolic sparsity patterns and invariant KFE operators ``I - \Delta_{\text{kfe}} A^{\top}`` are factorized via hoisted sparse `lu`, eliminating repeated symbolic analysis across iterations,
- one-asset continuous-time Aiyagari (`CTAiyagari` and `@time continuous` `@agent`) supports arbitrary non-uniform grids (`GeometricGrid`, `PowerGrid`, `DoubleExpGrid`, or `a_grid=`) via exact finite-volume upwind spacing and dual cell weights ``w_i`` solving the probability-mass adjoint ``A^{\top} m = 0`` (`g[i, j] = m[i, j] / w[i]`), preserving exact mass conservation and Walras's law ``C + \delta K = Y``; because uniform upwind finite differences converge at first order ``\mathcal{O}(\Delta a)`` near the borrowing constraint, prefer `GeometricGrid(120)`–`GeometricGrid(200)` or `PowerGrid` over coarse `UniformGrid` when targeting sub-percent accuracy on ``K``,
- two-asset integrals apply exact trapezoidal cell weights `bdelta` and `adelta` matching power-spaced grids so probability mass integrates identically to unity even with dense node clustering near ``b = 0``.

### Error Diagnostics

- **`SingularSystemError`**: raised by `ct_kfe` if an overly coarse grid produces a singular adjoint generator ``A^{\top}`` (remedy: increase `I`).
- **`ArgumentError`**: raised when `r_a <= r_b`, `margin` lies outside `(0, 1]`, adjustment-cost parameters are non-positive, or `max_ceiling_mass` is passed to `ct_two_asset_stationarity` without `solution`.
- **`SpecificationError`**: raised for malformed continuous-time `@agent` declarations whose `@drift` or utility fails lowering requirements.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Idiosyncratic Agent Problems](@ref idiosyncratic_agent_blocks), [Sequence-Space General Equilibrium](@ref sequence_space_jacobian), [Parametric Distribution Dynamics](@ref parametric_density_dynamics), [Perpetual-Youth OLG Models](@ref perpetual_youth_olg), [Finite-Cohort Life-Cycle OLG](@ref lifecycle_olg), [Structural Macroeconomics API](@ref api_structural).
