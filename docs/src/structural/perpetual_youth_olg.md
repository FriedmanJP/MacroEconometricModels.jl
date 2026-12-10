# [Perpetual-Youth OLG Models](@id perpetual_youth_olg)

Finite planning horizons break Ricardian equivalence and introduce a generational-turnover wedge between the equilibrium real interest rate and the pure rate of time preference [blanchard1985](@cite). `MacroEconometricModels.jl` implements the discrete-time Blanchard perpetual-youth overlapping-generations (OLG) economy both as a direct typed solver (`BlanchardOLG`, `blanchard_steady_state`, `blanchard_solve`, `blanchard_transition`, `blanchard_nk_spec`) and as a compiled [`Economy`](@ref) preset (`Presets.blanchard_olg`) compatible with unified `steady_state`, `solve`, `irf`, `fevd`, and `transition` workflows.

## Syntax

```julia
# Compiled Economy preset with unified structural verbs
econ = Presets.blanchard_olg(; alpha=0.36, beta=0.96, delta=0.08, gamma=0.98,
                               Z=1.0, b=0.0, rho_z=0.95, sigma_z=0.01)
ss_e = steady_state(econ)
sol_e = solve(econ, Perturbation(; order=1); ss=ss_e)
ir_e  = irf(sol_e, 20)
tr_e  = transition(econ, shock_path; ss=ss_e)

# Direct Blanchard (1985) solver API
m    = BlanchardOLG(; alpha=0.36, beta=0.96, delta=0.08, gamma=0.98, Z=1.0, b=0.0)
ss   = blanchard_steady_state(m; tol=1e-10, max_iter=200)
sol  = blanchard_solve(m, ss)
path = blanchard_transition(m, sol, k0; H=50)

# Monetary New Keynesian extension on top of Blanchard OLG
econ_nk = blanchard_nk_spec(m; rho_z=0.9, sigma_z=0.01, kappa=0.1,
                            phi_pi=1.5, phi_y=0.125, rho_i=0.0,
                            sigma_i=0.0025, omega=0.0)
```

## Quick Start

```@setup blanchard_olg
using MacroEconometricModels, Random
rng = Xoshiro(202607)
```

Build and solve a calibrated Blanchard perpetual-youth economy with positive government debt using the direct solver, then inspect the stationary equilibrium table:

```@example blanchard_olg
m_debt = BlanchardOLG(; alpha=0.36, beta=0.96, delta=0.08, gamma=0.98, Z=1.0, b=0.15)
ss_debt = blanchard_steady_state(m_debt)
report(ss_debt)
```

Instantiate the matching [`Economy`](@ref) preset via `Presets.blanchard_olg`, solve its first-order perturbation policy, and display the compiled rational-expectations solution:

```@example blanchard_olg
econ_bl = Presets.blanchard_olg(; alpha=0.36, beta=0.96, delta=0.08, gamma=0.98, b=0.15)
ss_econ = steady_state(econ_bl)
sol_econ = solve(econ_bl, Perturbation(; order=1); ss=ss_econ)
report(sol_econ)
```

## Model Specification

In the discrete-time perpetual-youth economy of [blanchard1985](@citet), households face a constant age-independent survival probability ``\gamma \in (0, 1]`` each period. A cohort of size ``1 - \gamma`` is born every period with zero financial wealth, while surviving households invest financial assets through actuarially fair life-insurance annuities paying gross return ``(1 + r_t) / \gamma``. Under logarithmic period utility ``u(c) = \ln c`` and subjective discount factor ``\beta \in (0, 1)``, every living cohort consumes a constant fraction ``1 - \beta \gamma`` of its total (financial plus human) wealth. Aggregating across all living cohorts eliminates individual cohort wealth and yields the two-dimensional aggregate dynamical system

```math
\begin{aligned}
C_{t+1} &= (1 + r_{t+1}) \left[ \beta C_t - \lambda \left(k_{t+1} + b\right) \right], \qquad \lambda = \frac{(1 - \beta \gamma)(1 - \gamma)}{\gamma}, \\
k_{t+1} &= (1 + r_t)\, k_t + w_t - C_t,
\end{aligned}
```

where:
- ``k_t`` is per-capita physical capital and ``C_t`` is aggregate per-capita consumption,
- ``r_t = \alpha Z_t k_t^{\alpha - 1} - \delta`` and ``w_t = (1 - \alpha) Z_t k_t^{\alpha}`` are competitive Cobb–Douglas factor prices under capital share ``\alpha \in (0, 1)``, depreciation rate ``\delta \in [0, 1]``, and total factor productivity ``Z_t``,
- ``b \ge 0`` is constant per-capita government debt financed by lump-sum taxes ``\tau_t = r_t b`` (whose debt-service flow cancels out of the aggregate resource constraint ``C = r k + w = Z k^{\alpha} - \delta k``, while remaining net wealth to currently alive cohorts because future newborns share future tax liabilities),
- ``\lambda \ge 0`` is the generational-turnover wedge, which vanishes identically at ``\gamma = 1`` (recovering the infinite-horizon Ramsey benchmark ``r^* = 1/\beta - 1`` and full Ricardian neutrality).

Linearizing the aggregate ``(k_t, C_t)`` system around the stationary equilibrium ``(k^*, C^*)`` yields the local saddle-path transition

```math
\begin{pmatrix} k_{t+1} - k^* \\ C_{t+1} - C^* \end{pmatrix}
= M \begin{pmatrix} k_t - k^* \\ C_t - C^* \end{pmatrix},
\qquad
M = \begin{pmatrix} 1 + r^* & -1 \\ B (1 + r^*) & (1 + r^*)\beta - B \end{pmatrix},
```

where:
- ``B = r'(k^*) C^* / (1 + r^*) - (1 + r^*)\lambda`` with ``r'(k^*) = (\alpha - 1)(r^* + \delta) / k^* < 0``,
- ``M`` is a ``2 \times 2`` Jacobian matrix admitting exactly one eigenvalue inside the unit circle (saddle-path determinacy) and one unstable root [blanchard_kahn1980](@cite),
- the stable eigenvector ``v_s = (v_{s,k}, v_{s,C})'`` determines the local consumption policy slope ``\partial C / \partial k = v_{s,C} / v_{s,k}``.

## Empirical Usage

### Non-Ricardian Debt Crowding Out

Comparing the infinite-horizon Ramsey limit (`gamma = 1.0`, `b = 0.0`) against finite horizons without debt (`gamma = 0.98`, `b = 0.0`) and with government debt (`gamma = 0.98`, `b = 0.15`) isolates the two OLG channels. Finite survival lowers steady-state capital and lifts the equilibrium real interest rate above ``1/\beta - 1 \approx 4.17\%``; adding public debt further crowds out private capital because living generations treat government bonds as net wealth:

```@example blanchard_olg
ss_ramsey = blanchard_steady_state(BlanchardOLG(; gamma=1.0, b=0.0))
report(ss_ramsey)
```

```@example blanchard_olg
ss_nodebt = blanchard_steady_state(BlanchardOLG(; gamma=0.98, b=0.0))
report(ss_nodebt)
```

Notice that shortening expected household lifespan from infinite to 50 periods (`gamma = 0.98`) raises the equilibrium real interest rate from ``4.17\%`` to ``4.65\%`` and reduces steady-state capital even at zero debt. Introducing government debt `b = 0.15` (shown in Quick Start) raises ``r^*`` further to ``4.71\%`` and depresses the capital stock, confirming non-Ricardian crowding out.

### Saddle-Path Productivity Dynamics

Calling `blanchard_solve` computes the exact local transition matrix ``M``, saddle-path eigenvalue, and consumption policy slope, while `irf` on the compiled `Presets.blanchard_olg` economy propagates persistent total factor productivity innovations through both physical capital accumulation and the generational-turnover wedge:

```@example blanchard_olg
sol_b = blanchard_solve(m_debt, ss_debt)
report(sol_b)
```

```@example blanchard_olg
ir_bl = irf(sol_econ, 16)
report(ir_bl)
```

The unique stable eigenvalue confirms Blanchard–Kahn determinacy, and a one-standard-deviation TFP shock expands consumption and capital gradually along the stable arm before reverting smoothly toward the stationary equilibrium.

### Monetary New Keynesian OLG Extension

[`blanchard_nk_spec`](@ref) augments the five-equation Blanchard OLG core `(k, C, r, w, Z)` with a sticky-price New Keynesian Phillips curve, a Taylor interest-rate rule with optional smoothing, and the Fisher equation `(pi, i, rr)`. Solving the resulting eight-variable [`Economy`](@ref) with first-order perturbation yields dynamic impulse responses to both productivity (`eps_Z`) and monetary policy (`eps_i`) disturbances:

```@example blanchard_olg
econ_nk = blanchard_nk_spec(m_debt; rho_z=0.9, sigma_z=0.01, kappa=0.1,
                            phi_pi=1.5, phi_y=0.125, rho_i=0.5, sigma_i=0.0025)
sol_nk = solve(econ_nk, Perturbation(; order=1))
ir_nk = irf(sol_nk, 12)
report(ir_nk)
```

Because finite-horizon consumption responds directly to the wealth-turnover wedge ``\lambda(k_{t+1} + b)``, the real-rate channel of monetary policy interacts with capital decumulation and public-debt valuation across cohorts.

## Options

### Model Construction Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `alpha` | `Real` | `0.36` | Capital income share in Cobb–Douglas production, ``\alpha \in (0, 1)``. |
| `beta` | `Real` | `0.96` | Subjective household discount factor, ``\beta \in (0, 1)``. |
| `delta` | `Real` | `0.08` | Physical capital depreciation rate per period. |
| `gamma` | `Real` | `0.98` | Constant per-period survival probability in ``(0, 1]`` (`1.0` recovers the Ramsey limit). |
| `Z` | `Real` | `1.0` | Steady-state total factor productivity level. |
| `b` | `Real` | `0.0` | Per-capita government debt stock (net household wealth). |
| `rho_z` | `Real` | `0.95` | AR(1) persistence of log TFP in `Presets.blanchard_olg`. |
| `sigma_z` | `Real` | `0.01` | Standard deviation of TFP innovations in `Presets.blanchard_olg`. |

### Equilibrium Solver Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `tol` | `Real` | `1e-10` | Absolute bisection residual tolerance in `blanchard_steady_state`. |
| `max_iter` | `Int` | `200` | Maximum bisection iterations in `blanchard_steady_state`. |
| `H` | `Int` | `50` | Transition horizon length (`H + 1` dates) in `blanchard_transition`. |
| `kappa` | `Real` | `0.1` | New Keynesian Phillips curve slope in `blanchard_nk_spec`. |
| `phi_pi` | `Real` | `1.5` | Taylor-rule inflation response coefficient in `blanchard_nk_spec`. |
| `phi_y` | `Real` | `T(0.125)` | Taylor-rule activity-gap response coefficient in `blanchard_nk_spec`. |
| `rho_i` | `Real` | `0.0` | Interest-rate smoothing coefficient in `[0, 1)` for `blanchard_nk_spec`. |
| `sigma_i` | `Real` | `0.0` | Standard deviation of monetary policy shock `eps_i` in `blanchard_nk_spec`. |
| `omega` | `Real` | `0.0` | Backward-looking inflation indexation weight in `[0, 1]` for `blanchard_nk_spec`. |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `BlanchardOLG{T}` | `alpha`, `beta`, `delta`, `gamma`, `Z`, `b` | `blanchard_steady_state`, `blanchard_solve`, `blanchard_nk_spec`, `compute_steady_state` |
| `BlanchardOLGSteadyState{T}` | `k`, `C`, `r`, `w`, `H`, `mpc`, `b`, `converged` | `report(ss)` |
| `BlanchardOLGSolution{T}` | `ss`, `M`, `eigenvalues`, `stable_eig`, `policy_slope`, `determinate` | `report(sol)`, `blanchard_transition(m, sol, k0; H)`, `plot_result(sol)` |
| `DSGESolution{T}` | `G1`, `impact`, `C_sol`, `eu`, `method`, `eigenvalues`, `spec`, `linear` | `report(sol)`, `irf(sol, H)`, `fevd(sol, H)`, `simulate(sol, T)` |

## Methodology

### Stationary Root Selection

For ``\gamma < 1``, the stationary equilibrium satisfies ``C_{\text{budget}}(k) = C_{\text{euler}}(k)`` where ``C_{\text{budget}}(k) = r(k) k + w(k)`` and ``C_{\text{euler}}(k) = (1 + r(k)) \lambda (k + b) / (\beta (1 + r(k)) - 1)``. Because equilibrium capital strictly satisfies ``0 < k^* < k_{\text{Ramsey}}`` (where ``\beta (1 + r(k)) > 1``), [`blanchard_steady_state`](@ref) scans downward from ``(1 - 10^{-6}) k_{\text{Ramsey}}`` on a 400-point grid and brackets the **highest-capital sign change** before refining with bisection. Scanning downward from ``k_{\text{Ramsey}}`` guarantees selection of the economically relevant root continuously connected to the Ramsey limit even when positive debt creates a second degenerate low-capital crossing.

### Local Saddle-Path Linearization

[`blanchard_solve`](@ref) differentiates the capital accumulation identity ``\partial [(1+r)k + w]/\partial k = 1 + r`` (competitive factor-price derivatives cancel via Euler's theorem) alongside the cohort-aggregated Euler equation to assemble the exact ``2 \times 2`` Jacobian ``M`` analytically. Calling `solve(Presets.blanchard_olg(...), Perturbation(; order=1))` solves the identical nonlinear system via automatic differentiation and QZ factorization [sims2002](@cite), recovering the same saddle-path eigenvalue while enabling multi-shock IRFs, FEVDs, and nonlinear perfect-foresight transitions.

### Error Diagnostics

- `ArgumentError`: thrown by `BlanchardOLG` or `Presets.blanchard_olg` when `gamma` lies outside `(0, 1]`, `beta` outside `(0, 1)`, or `alpha` outside `(0, 1)`, and by `blanchard_nk_spec` when `omega` lies outside `[0, 1]` or `rho_i` outside `[0, 1)`.
- `DSGESolveError`: thrown when solving a monetary `blanchard_nk_spec` parameterization that violates the Taylor principle (indeterminacy or non-existence of a bounded rational-expectations equilibrium).
- `ConvergenceError`: signaled when `ss.converged == false` under extreme debt levels exceeding the economy's sustainable fiscal limit (reduce `b` or raise `gamma`).

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Finite-Cohort Life-Cycle OLG](@ref lifecycle_olg), [First-Order Linear Perturbation](@ref first_order_perturbation), [Perfect-Foresight Transitions](@ref perfect_foresight), [Continuous-Time Heterogeneous Agents](@ref continuous_time_ha), [Structural Macroeconomics API](@ref api_structural).
