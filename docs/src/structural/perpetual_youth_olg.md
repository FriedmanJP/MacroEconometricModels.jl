# [Perpetual-Youth OLG Models](@id perpetual_youth_olg)

Finite planning horizons break Ricardian equivalence and introduce a generational-turnover wedge between the equilibrium real interest rate and the pure rate of time preference [blanchard1985](@cite). **MacroEconometricModels.jl** compiles discrete-time Blanchard perpetual-youth overlapping-generations (OLG) and monetary–fiscal New Keynesian OLG economies directly from transparent [`@model`](@ref) declarations compatible with unified `steady_state`, `solve`, `irf`, `fevd`, and `transition` workflows (`BlanchardOLG`, `blanchard_nk_spec`, and `Presets.blanchard_olg` offer direct typed-solver convenience equivalents).

```@setup blanchard_olg
using MacroEconometricModels, Random
rng = Xoshiro(202607)
```

## Syntax

```julia
# Transparent @model workflow with unified structural verbs
ss_e  = steady_state(econ)
sol_e = solve(econ, Perturbation(; order=1); ss=ss_e)
ir_e  = irf(sol_e, 16)
tr_e  = transition(econ, shock_path; ss=ss_e)

# Direct Blanchard (1985) analytical solver API (convenience alternative)
m    = BlanchardOLG(; alpha=0.36, beta=0.96, delta=0.08, gamma=0.98, Z=1.0, b=0.0)
ss   = blanchard_steady_state(m; tol=1e-10, max_iter=200)
sol  = blanchard_solve(m, ss)
path = blanchard_transition(m, sol, k0; H=50)
```

## Quick Start

Author the discrete-time Blanchard perpetual-youth economy with positive public debt (`gamma = 0.98`, `b_debt = 0.15`) directly inside `@model`, then compute and report its stationary equilibrium:

```@example blanchard_olg
econ_debt = @model BlanchardDebtOLG begin
    @parameters begin
        alpha = 0.36
        beta = 0.96
        delta = 0.08
        gamma = 0.98
        Z_bar = 1.0
        b_debt = 0.15
        rho_z = 0.95
        sigma_z = 0.01
        lam_olg := (1.0 - beta * gamma) * (1.0 - gamma) / gamma
    end
    @variables k, C, r, w, z
    @shocks eps_z ~ Normal(0, sigma_z)
    @equations begin
        :euler  => C[t + 1] = (1.0 + r[t + 1]) * (beta * C[t] - lam_olg * (k[t] + b_debt))
        :budget => k[t] = (1.0 + r[t]) * k[t - 1] + w[t] - C[t]
        :mpk    => r[t] = alpha * Z_bar * exp(z[t]) * k[t - 1]^(alpha - 1.0) - delta
        :mpl    => w[t] = (1.0 - alpha) * Z_bar * exp(z[t]) * k[t - 1]^alpha
        :tfp    => z[t] = rho_z * z[t - 1] + eps_z[t]
    end
end
ss_debt = steady_state(econ_debt)
report(ss_debt)
```

Solve the first-order perturbation policy around `ss_debt` and display the Blanchard–Kahn determinacy summary:

```@example blanchard_olg
sol_debt = solve(econ_debt, Perturbation(; order=1); ss=ss_debt)
report(sol_debt)
```

## Model Specification

In the discrete-time perpetual-youth economy of [blanchard1985](@citet), households face a constant age-independent survival probability ``\gamma \in (0, 1]`` each period. A cohort of size ``1 - \gamma`` is born every period with zero financial wealth, while surviving households invest financial assets through actuarially fair life-insurance annuities paying gross return ``(1 + r_t) / \gamma``. Under logarithmic period utility ``u(c) = \ln c`` and subjective discount factor ``\beta \in (0, 1)``, every living cohort consumes a constant fraction ``1 - \beta \gamma`` of its total (financial plus human) wealth. Aggregating across all living cohorts eliminates individual cohort wealth and yields the two-dimensional aggregate dynamical system

```math
\begin{aligned}
C_{t+1} &= (1 + r_{t+1}) \left[ \beta C_t - \lambda \left(k_{t} + b\right) \right], \qquad \lambda = \frac{(1 - \beta \gamma)(1 - \gamma)}{\gamma}, \\
k_{t} &= (1 + r_t)\, k_{t-1} + w_t - C_t,
\end{aligned}
```

where:
- ``k_t`` is end-of-period per-capita physical capital and ``C_t`` is aggregate per-capita consumption,
- ``r_t = \alpha Z_t k_{t-1}^{\alpha - 1} - \delta`` and ``w_t = (1 - \alpha) Z_t k_{t-1}^{\alpha}`` are competitive Cobb–Douglas factor prices under capital share ``\alpha \in (0, 1)``, depreciation rate ``\delta \in [0, 1]``, and total factor productivity ``Z_t = \bar{Z}\exp(z_t)``,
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

### Ricardian Limit vs Finite-Horizon Debt Crowding Out

Contrasting the infinite-horizon Ramsey limit (`gamma = 1.0`, `b_debt = 0.0`) against finite horizons with zero debt (`gamma = 0.98`, `b_debt = 0.0`) and positive public debt (`gamma = 0.98`, `b_debt = 0.15` in Quick Start) isolates the generational-turnover and debt crowding-out channels cleanly:

```@example blanchard_olg
econ_ramsey = @model RamseyLimitOLG begin
    @parameters begin
        alpha = 0.36; beta = 0.96; delta = 0.08; gamma = 1.0
        Z_bar = 1.0; b_debt = 0.0; rho_z = 0.95; sigma_z = 0.01
        lam_olg := (1.0 - beta * gamma) * (1.0 - gamma) / gamma
    end
    @variables k, C, r, w, z
    @shocks eps_z ~ Normal(0, sigma_z)
    @equations begin
        :euler  => C[t + 1] = (1.0 + r[t + 1]) * (beta * C[t] - lam_olg * (k[t] + b_debt))
        :budget => k[t] = (1.0 + r[t]) * k[t - 1] + w[t] - C[t]
        :mpk    => r[t] = alpha * Z_bar * exp(z[t]) * k[t - 1]^(alpha - 1.0) - delta
        :mpl    => w[t] = (1.0 - alpha) * Z_bar * exp(z[t]) * k[t - 1]^alpha
        :tfp    => z[t] = rho_z * z[t - 1] + eps_z[t]
    end
end
ss_ramsey = steady_state(econ_ramsey)
report(ss_ramsey)
```

```@example blanchard_olg
econ_nodebt = @model FiniteNoDebtOLG begin
    @parameters begin
        alpha = 0.36; beta = 0.96; delta = 0.08; gamma = 0.98
        Z_bar = 1.0; b_debt = 0.0; rho_z = 0.95; sigma_z = 0.01
        lam_olg := (1.0 - beta * gamma) * (1.0 - gamma) / gamma
    end
    @variables k, C, r, w, z
    @shocks eps_z ~ Normal(0, sigma_z)
    @equations begin
        :euler  => C[t + 1] = (1.0 + r[t + 1]) * (beta * C[t] - lam_olg * (k[t] + b_debt))
        :budget => k[t] = (1.0 + r[t]) * k[t - 1] + w[t] - C[t]
        :mpk    => r[t] = alpha * Z_bar * exp(z[t]) * k[t - 1]^(alpha - 1.0) - delta
        :mpl    => w[t] = (1.0 - alpha) * Z_bar * exp(z[t]) * k[t - 1]^alpha
        :tfp    => z[t] = rho_z * z[t - 1] + eps_z[t]
    end
end
ss_nodebt = steady_state(econ_nodebt)
report(ss_nodebt)
```

Shortening expected lifespan from infinite (`gamma = 1.0`, ``k^* = 5.4468``, ``r^* = 4.17\%``) to 50 periods (`gamma = 0.98`, ``k^* = 5.1240``, ``r^* = 4.65\%``) raises the equilibrium real interest rate strictly above ``1/\beta - 1`` even with zero public debt. Introducing `b_debt = 0.15` (Quick Start) crowds private capital down further to ``k^* = 5.1154`` and lifts ``r^*`` to ``4.67\%``, confirming non-Ricardian crowding out.

### Saddle-Path Productivity Dynamics

Propagate persistent productivity innovations through capital accumulation and the generational-turnover wedge using `irf`:

```@example blanchard_olg
ir_debt = irf(sol_debt, 16)
report(ir_debt)
```

A one-standard-deviation TFP innovation expands consumption and capital smoothly along the stable saddle arm before reverting monotonically toward the stationary equilibrium.

### Monetary New Keynesian OLG Extension

Couple the perpetual-youth consumption Euler equation directly to the policy-determined ex-ante real interest rate `rr[t]` with bond–capital no-arbitrage (`r[t + 1] = rr[t]`), elastic labor `L[t]`, and monopolistic-competition real marginal cost `mc[t]` entering the New Keynesian Phillips curve (steady-state markup offset so `(k_bar, C_bar, r_bar)` matches `ss_debt` with `L = 1.0` and `mc = 1.0`):

```@example blanchard_olg
k_b, C_b, r_b = ss_debt.original[1], ss_debt.original[2], ss_debt.original[3]
Y_b = k_b^0.36
chi_b = (1.0 - 0.36) * Y_b / C_b
econ_nk = @model BlanchardNKOLG begin
    @parameters begin
        alpha = 0.36; beta = 0.96; delta = 0.08; gamma = 0.98
        Z_bar = 1.0; b_debt = 0.15; rho_z = 0.90; sigma_z = 0.01
        kappa = 0.10; phi_pi = 1.50; phi_y = 0.125; rho_i = 0.50
        sigma_i = 0.0025; phi_L = 1.0
        k_bar = k_b; C_bar = C_b; r_bar = r_b; Y_bar = Y_b; chi_L = chi_b
        lam_olg := (1.0 - beta * gamma) * (1.0 - gamma) / gamma
    end
    @variables k, C, L, r, mc, z, pi, i, rr
    @shocks begin
        eps_z ~ Normal(0, sigma_z)
        eps_i ~ Normal(0, sigma_i)
    end
    @equations begin
        :euler    => C[t + 1] = (1.0 + rr[t]) * (beta * C[t] - lam_olg * (k[t] + b_debt))
        :noarb    => r[t + 1] = rr[t]
        :resource => k[t] = (1.0 - delta) * k[t - 1] + Z_bar * exp(z[t]) * k[t - 1]^alpha * L[t]^(1.0 - alpha) - C[t]
        :labor    => chi_L * L[t]^(1.0 + phi_L) * C[t] = (1.0 - alpha) * mc[t] * Z_bar * exp(z[t]) * k[t - 1]^alpha * L[t]^(1.0 - alpha)
        :mpk      => r[t] = alpha * mc[t] * Z_bar * exp(z[t]) * k[t - 1]^(alpha - 1.0) - delta
        :phillips => pi[t] = beta * pi[t + 1] + kappa * (mc[t] - 1.0)
        :taylor   => i[t] = rho_i * i[t - 1] + (1.0 - rho_i) * (r_bar + phi_pi * pi[t] + phi_y * (Z_bar * exp(z[t]) * k[t - 1]^alpha * L[t]^(1.0 - alpha) / Y_bar - 1.0)) + eps_i[t]
        :fisher   => (1.0 + rr[t]) * (1.0 + pi[t + 1]) = 1.0 + i[t]
        :tfp      => z[t] = rho_z * z[t - 1] + eps_z[t]
    end
    @steady_state begin
        k = k_bar; C = C_bar; L = 1.0; r = r_bar; mc = 1.0
        z = 0.0; pi = 0.0; i = r_bar; rr = r_bar
    end
end
sol_nk = solve(econ_nk, Perturbation(; order=1))
report(irf(sol_nk, 12))
```

Under active inflation stabilization (`phi_pi = 1.50`), the nine-variable monetary–fiscal OLG system satisfies Blanchard–Kahn determinacy. A contractionary monetary shock (`eps_i > 0`) raises the nominal rate `i` and ex-ante real rate `rr`, depressing consumption `C`, labor `L`, investment and capital `k`, real marginal cost `mc`, and inflation `pi` on impact before returning smoothly to steady state.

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
| `rho_i` | `Real` | `0.0` | Interest-rate smoothing coefficient in ``[0, 1)`` for `blanchard_nk_spec`. |
| `sigma_i` | `Real` | `0.0` | Standard deviation of monetary policy shock `eps_i` in `blanchard_nk_spec`. |
| `omega` | `Real` | `0.0` | Backward-looking inflation indexation weight in ``[0, 1]`` for `blanchard_nk_spec`. |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `EconomySteadyState{T}` | `values`, `original`, `residual_norm`, `converged`, `economy` | `report(ss)` |
| `DSGESolution{T}` | `G1`, `impact`, `C_sol`, `eu`, `method`, `eigenvalues`, `spec`, `linear` | `report(sol)`, `irf(sol, H)`, `fevd(sol, H)`, `simulate(sol, T)` |
| `BlanchardOLG{T}` | `alpha`, `beta`, `delta`, `gamma`, `Z`, `b` | `blanchard_steady_state`, `blanchard_solve`, `blanchard_nk_spec` |
| `BlanchardOLGSteadyState{T}` | `k`, `C`, `r`, `w`, `H`, `mpc`, `b`, `converged` | `report(ss)` |
| `BlanchardOLGSolution{T}` | `ss`, `M`, `eigenvalues`, `stable_eig`, `policy_slope`, `determinate` | `report(sol)`, `blanchard_transition(m, sol, k0; H)`, `plot_result(sol)` |

## Methodology

### Stationary Root Selection

For ``\gamma < 1``, the stationary equilibrium satisfies ``C_{\text{budget}}(k) = C_{\text{euler}}(k)`` where ``C_{\text{budget}}(k) = r(k) k + w(k)`` and ``C_{\text{euler}}(k) = (1 + r(k)) \lambda (k + b) / (\beta (1 + r(k)) - 1)``. Because equilibrium capital strictly satisfies ``0 < k^* < k_{\text{Ramsey}}`` (where ``\beta (1 + r(k)) > 1``), the analytical solver [`blanchard_steady_state`](@ref) scans downward from ``(1 - 10^{-6}) k_{\text{Ramsey}}`` on a 400-point grid and brackets the highest-capital sign change before bisecting, guaranteeing selection of the economically relevant root continuously connected to the Ramsey limit even when positive debt creates a degenerate low-capital crossing.

### Local Saddle-Path Linearization

Solving the `@model` specification with `Perturbation(; order=1)` differentiates the nonlinear equation system via automatic differentiation and extracts the stable manifold via generalized Schur (QZ) decomposition [sims2002](@cite), recovering the identical saddle-path eigenvalue as the analytical ``2 \times 2`` Jacobian `blanchard_solve` while supporting multi-shock IRFs, FEVDs, and nonlinear perfect-foresight transitions.

### Error Diagnostics

- **`ArgumentError`**: thrown by `BlanchardOLG` or `Presets.blanchard_olg` when `gamma` lies outside `(0, 1]`, `beta` outside `(0, 1)`, or `alpha` outside `(0, 1)`, and by `blanchard_nk_spec` when `omega` lies outside `[0, 1]` or `rho_i` outside `[0, 1)`.
- **`DSGESolveError`**: thrown when solving a monetary parameterization that violates the Taylor principle (indeterminacy or non-existence of a bounded rational-expectations equilibrium).
- **`ConvergenceError`**: signaled when `converged == false` under extreme debt levels exceeding the economy's sustainable fiscal limit (reduce `b_debt` or raise `gamma`).

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Finite-Cohort Life-Cycle OLG](@ref lifecycle_olg), [First-Order Linear Perturbation](@ref first_order_perturbation), [Perfect-Foresight Transitions](@ref perfect_foresight), [Continuous-Time Heterogeneous Agents](@ref continuous_time_ha), [Structural Macroeconomics API](@ref api_structural).
