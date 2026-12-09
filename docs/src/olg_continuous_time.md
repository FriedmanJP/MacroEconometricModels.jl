# [Overlapping Generations & Continuous-Time Models](@id olg_continuous_time)

Finite-horizon demographics and continuous-time differential formulations capture fiscal, life-cycle, and liquidity channels that infinite-horizon discrete-time models obscure [blanchard1985, auerbach_kotlikoff1987, kaplan_moll_violante2018, achdou_etal2022](@cite). `MacroEconometricModels.jl` supports three tightly integrated model families—**Blanchard perpetual-youth OLG**, **Auerbach–Kotlikoff finite-cohort life-cycle OLG** with age-dependent EGM, and **continuous-time HJB–KFE** one- and two-asset economies—both through direct typed constructors and as composable [`Presets`](@ref) / [`@agent`](@ref) economies sharing unified `steady_state`, `solve`, and `transition` verbs.

## Syntax

```julia
# 1. Blanchard (1985) perpetual-youth OLG (Economy preset & direct API)
econ_bl = Presets.blanchard_olg(; alpha=0.36, beta=0.96, delta=0.08, gamma=0.98, Z=1.0, b=0.0)
ss_bl   = steady_state(econ_bl)
sol_bl  = solve(econ_bl, Perturbation(; order=1); ss=ss_bl)
tr_bl   = transition(econ_bl, shock_path; ss=ss_bl)

m_bl    = BlanchardOLG(; alpha=0.36, beta=0.96, delta=0.08, gamma=0.98, Z=1.0, b=0.0)
ss_b    = blanchard_steady_state(m_bl; tol=1e-10, max_iter=200)
sol_b   = blanchard_solve(m_bl, ss_b)
path_b  = blanchard_transition(m_bl, sol_b, k0; H=50)
econ_nk = blanchard_nk_spec(m_bl; rho_z=0.9, sigma_z=0.01, kappa=0.1, phi_pi=1.5)

# 2. Auerbach–Kotlikoff finite-cohort life-cycle OLG
surv    = lifecycle_survival(60; age0=21, makeham=0.0002, gompertz=2.7e-5, growth=0.095)
inc     = lifecycle_income(0.95, 0.2, 5; method=:rouwenhorst)
econ_lc = Presets.lifecycle_olg(; J=60, J_retire=45, survival=surv, income=inc, annuities=true)
m_lc    = LifeCycleOLG(; J=60, J_retire=45, survival=surv, income=inc, annuities=false)
ss_lc   = lifecycle_steady_state(m_lc; r_bounds=(-0.02, 0.10), tol=1e-6, max_iter=60)
tr_lc   = lifecycle_transition(m_lc, Z_path; ss=ss_lc, tol=1e-5, max_iter=80, damping=0.5)

# 3. Continuous-time HJB–KFE one-asset Aiyagari & two-asset KMV
econ_ct = Presets.continuous_aiyagari(; alpha=0.36, rho=0.05, sigma=2.0, delta=0.05, I=500)
m_ct    = CTAiyagari(; alpha=0.36, rho=0.05, sigma=2.0, delta=0.05, a_max=30.0, I=500)
v, c, s, A, a, ok = ct_hjb(m_ct, r, w; max_iter=100, tol=1e-6, Delta=1000.0)
g       = ct_kfe(A, m_ct.I, a[2] - a[1])
ss_ct   = ct_steady_state(m_ct; tol=1e-6, max_iter=100)
tr_ct   = ct_mit_shock(m_ct, ss_ct, Z_path; dt=0.25, max_iter=300, tol=1e-6, damping=0.3)

econ_2a = Presets.kmv_two_asset(; Ib=40, Ia=40, cost=:kinked, B_supply=1.0)
m_2a    = CTTwoAsset(; Ib=40, Ia=40, cost=:kinked, chi0=0.04383, chi1=0.48236, chi2=0.40176)
st_2a   = ct_two_asset_stationarity(m_2a; margin=0.9)
sol_2a  = ct_two_asset_solve(m_2a; max_iter=200, tol=1e-6, Delta=1000.0)
ge_2a   = ct_two_asset_ge(m_2a; max_iter=60, tol=1e-4, relax_K=0.3, relax_rb=0.02)
tr_2a   = ct_two_asset_mit(m_2a, ge_2a, Z_path; dt=0.25, max_iter=200, tol=1e-5)
```

## Quick Start

```@setup olg_ct
using MacroEconometricModels, Random
rng = Xoshiro(2026)
```

Solve the Blanchard perpetual-youth OLG economy with government debt and verify parity between `Presets.blanchard_olg` and [`BlanchardOLG`](@ref):

```@example olg_ct
econ_bl = Presets.blanchard_olg(; alpha=0.36, beta=0.96, delta=0.08, gamma=0.98, b=0.10)
ss_bl_econ = steady_state(econ_bl)
sol_bl_econ = solve(econ_bl, Perturbation(; order=1); ss=ss_bl_econ)
m_bl = BlanchardOLG(; alpha=0.36, beta=0.96, delta=0.08, gamma=0.98, b=0.10)
ss_bl = blanchard_steady_state(m_bl)
report(ss_bl)
```

Solve a continuous-time Aiyagari economy via `Presets.continuous_aiyagari` and display its stationary HJB–KFE equilibrium:

```@example olg_ct
econ_ct = Presets.continuous_aiyagari(; I=80, a_max=30.0)
ss_ct_econ = steady_state(econ_ct; tol=1e-4, max_iter=50)
report(ss_ct_econ.block_states[:household])
```

## Specification & Usage

### Blanchard (1985) Perpetual-Youth OLG

In Blanchard's discrete-time perpetual-youth economy [blanchard1985](@cite), agents survive each period with constant probability ``\gamma \in (0, 1]``, newborns enter with zero financial wealth, and actuarially fair annuities pay survivors gross return ``(1 + r)/\gamma``. With log utility the marginal propensity to consume out of total (financial plus human) wealth is ``1 - \beta\gamma``, and aggregating across cohorts eliminates human wealth to yield

```math
\begin{aligned}
C_{t+1} &= (1 + r_{t+1})\left[\beta C_t - \lambda\,(k_{t+1} + b)\right], \qquad \lambda = \frac{(1 - \beta\gamma)(1 - \gamma)}{\gamma} \\
k_{t+1} &= (1 + r_t)\,k_t + w_t - C_t
\end{aligned}
```

where:
- ``k_t`` and ``C_t`` are per-capita capital and aggregate consumption with competitive prices ``r_t = \alpha Z_t k_t^{\alpha - 1} - \delta`` and ``w_t = (1 - \alpha) Z_t k_t^{\alpha}``,
- ``b`` is per-capita government debt financed by lump-sum taxes ``r_t b`` (whose service cancels in the aggregate budget ``C = r k + w = f(k) - \delta k``),
- ``\lambda`` is the generational-turnover wedge: it vanishes at ``\gamma = 1`` (restoring the Ramsey steady state ``r^* = 1/\beta - 1`` and Ricardian equivalence), whereas for ``\gamma < 1`` finite horizons raise ``r^* > 1/\beta - 1`` and debt crowds out capital.

```@example olg_ct
ss_ram = blanchard_steady_state(BlanchardOLG(; gamma=1.0, b=0.0))
ss_nod = blanchard_steady_state(BlanchardOLG(; gamma=0.98, b=0.0))
sol_b  = blanchard_solve(m_bl, ss_bl)
tr_b   = blanchard_transition(m_bl, sol_b, 0.85 * ss_bl.k; H=30)
tr_e   = transition(econ_bl, [0.01; zeros(119)]; ss=ss_bl_econ)
(r_ramsey = round(ss_ram.r; digits=5), r_olg_nodebt = round(ss_nod.r; digits=5),
 r_olg_debt = round(ss_bl.r; digits=5), crowding_out_dk = round(ss_bl.k - ss_nod.k; digits=4),
 saddle_eig = round(sol_b.stable_eig; digits=4), k_path_end = round(tr_b.k[end]; digits=4),
 econ_tr_converged = tr_e.converged)
```

Because `Presets.blanchard_olg` compiles onto a native [`EquationBlock`](@ref), `solve(econ_bl, Perturbation(; order=1))` reproduces the exact Blanchard saddle-path eigenvalue and supports `irf`, `fevd`, and nonlinear `transition` (or monetary extensions via [`blanchard_nk_spec`](@ref)).

### Auerbach–Kotlikoff Finite-Cohort Life-Cycle OLG

Perpetual youth assigns every household the same mortality hazard. In the Auerbach–Kotlikoff finite-cohort life-cycle economy [auerbach_kotlikoff1987](@cite), agents live at most ``J`` ages with age-specific survival ``s_j`` (``s_J = 0``), deterministic humped earnings ``\kappa_j``, persistent idiosyncratic productivity ``e`` in levels via [`lifecycle_income`](@ref) [rouwenhorst1995, tauchen1986](@cite), and pay-as-you-go retirement pensions starting at age ``J_{\text{retire}}``:

```math
V_j(a, e) = \max_{c,\, a' \ge \underline{a}} \; \frac{c^{1-\sigma}}{1-\sigma} + \beta s_j \, \mathbb{E}\!\left[V_{j+1}(a', e') \mid e\right], \qquad c + a' = R_j a + y_j(e) + T
```

where:
- ``y_j(e) = (1 - \tau) w \kappa_j e`` for working ages ``j < J_{\text{retire}}`` and the pay-as-you-go pension ``p = \text{replacement} \cdot w L / \mu_{\text{work}}`` for ``j \ge J_{\text{retire}}``,
- ``R_j = (1 + r)/s_j`` with ``T = 0`` under actuarially fair annuities (`annuities=true`), or ``R_j = 1 + r`` with lump-sum accidental-bequest rebate ``T`` solved by an inner fixed point (`annuities=false`),
- ``s_j`` is generated by [`lifecycle_survival`](@ref) using a Gompertz–Makeham mortality hazard ``\mu(x) = m_0 + g_0 e^{\gamma_m x}``.

Under fair annuities, survival cancels identically from the Euler equation ``\beta s_j R_j = \beta(1 + r)``, so consumption rises monotonically to terminal age ``J`` whenever ``\beta(1 + r) > 1``. Removing annuities restores the survival-discounted Euler growth factor ``(\beta s_j (1 + r))^{1/\sigma}``, which falls below unity as late-life mortality accelerates and generates the empirical **life-cycle consumption hump**:

```@example olg_ct
J = 50
surv = lifecycle_survival(J; age0=36)
inc = lifecycle_income(0.95, 0.2, 3)
m_ann = LifeCycleOLG(; J=J, J_retire=30, survival=surv, income=inc,
                     a_max=60.0, n_a=40, beta=0.97, sigma=2.0, replacement=0.4, annuities=true)
m_beq = LifeCycleOLG(; J=J, J_retire=30, survival=surv, income=inc,
                     a_max=60.0, n_a=40, beta=0.97, sigma=2.0, replacement=0.4, annuities=false)
ss_ann = lifecycle_steady_state(m_ann; r_bounds=(-0.01, 0.20), tol=1e-5, max_iter=45)
ss_beq = lifecycle_steady_state(m_beq; r_bounds=(-0.01, 0.20), tol=1e-5, max_iter=45)
(annuity_c_peak_age = argmax(ss_ann.consumption_profile),
 bequest_c_peak_age = argmax(ss_beq.consumption_profile),
 r_annuity = round(ss_ann.r; digits=4), r_bequest = round(ss_beq.r; digits=4),
 bequest_transfer = round(ss_beq.transfer; digits=4))
```

```@example olg_ct
m_lc = LifeCycleOLG(; J=24, J_retire=18, survival=0.995, income=inc,
                    a_max=40.0, n_a=35, beta=0.97, sigma=2.0, replacement=0.4)
ss_lc = lifecycle_steady_state(m_lc; r_bounds=(-0.01, 0.20), tol=1e-4, max_iter=40)
Z_lc = [1.0 + 0.03 * 0.75^(t - 1) for t in 1:16]
Z_lc[end] = 1.0
tr_lc = lifecycle_transition(m_lc, Z_lc; ss=ss_lc, tol=1e-4, max_iter=40)
report(ss_lc)
```

Custom finite-age populations can also be authored directly in [`@agent`](@ref) via `@time discrete ages=1:J`, `@terminal 0.0`, and `@demographics begin survival = 0.98; retire_age = 45; n_pop = 0.01 end`, or composed into a multi-block `Economy` via `Presets.lifecycle_olg(; block_only=true)`.

### Continuous-Time HJB–KFE Models (`CTAiyagari` & `CTTwoAsset`)

In continuous time [achdou_etal2022, aiyagari1994](@cite), a household holding wealth ``a \ge a_{\min}`` with two-state Poisson labor productivity ``z \in \{z_1, z_2\}`` (switching intensities ``\lambda_{z \to z'}``) solves the coupled Hamilton–Jacobi–Bellman (HJB) and Kolmogorov–Forward (KFE) PDEs:

```math
\rho v(a, z) = \max_{c > 0}\; u(c) + \partial_a v(a, z)\,(w z + r a - c) + \sum_{z' \ne z} \lambda_{z \to z'}\,[v(a, z') - v(a, z)], \qquad A^\top g = 0, \quad \int g(a, z)\,\mathrm{d}a = 1
```

where:
- ``\rho`` is the continuous-time discount rate, ``u(c) = c^{1-\sigma}/(1-\sigma)``, and ``s(a, z) = w z + r a - c`` is the saving drift with state constraint ``s(a_{\min}, z) \ge 0``,
- ``A`` is the ``2I \times 2I`` sparse infinitesimal generator assembled by upwind finite differences (forward differences where ``s > 0``, backward where ``s < 0``) plus the Poisson switching block,
- ``A^\top g = 0`` is the exact adjoint KFE reusing the same sparse operator ``A`` to recover the stationary wealth density ``g(a, z)``.

```@example olg_ct
m_ct = CTAiyagari(; I=60, a_max=30.0, rho=0.05, sigma=2.0, delta=0.05)
ss_ct = ct_steady_state(m_ct; tol=1e-5, max_iter=50)
Z_ct = [1.0 + 0.03 * exp(-0.4 * (n - 1) * 0.5) for n in 1:26]
tr_ct = ct_mit_shock(m_ct, ss_ct, Z_ct; dt=0.5, max_iter=200, tol=1e-5, damping=0.3)
(gen_row_err = round(maximum(abs, vec(sum(ss_ct.A; dims=2))); sigdigits=2),
 r_below_rho = ss_ct.r < m_ct.rho,
 tr_converged = tr_ct.converged,
 K_ss = round(ss_ct.K; digits=4), K_peak = round(maximum(tr_ct.K); digits=4))
```

![Continuous-time Aiyagari consumption and saving drift policies](assets/plots/ct_policy.svg)
![Continuous-time Aiyagari consumption and saving drift policies (dark)](assets/plots/ct_policy_dark.svg)

![Continuous-time Aiyagari stationary wealth density](assets/plots/ct_distribution.svg)
![Continuous-time Aiyagari stationary wealth density (dark)](assets/plots/ct_distribution_dark.svg)

The two-asset continuous-time HANK household (`CTTwoAsset` / `Presets.kmv_two_asset` [kaplan_moll_violante2018](@cite)) splits wealth into liquid bonds ``b`` (return ``r_b``) and illiquid capital ``a`` (return ``r_a > r_b``) separated by deposit flows ``d`` subject to adjustment cost ``\chi(d, a)``. Under `cost=:kinked`, the linear-plus-convex rate cost ``\chi(d, a) = [\chi_0 |x| + |x|^{1+\chi_2}\chi_1^{-\chi_2}/(1+\chi_2)]\bar{a}`` (``x = d/\bar{a}``, ``\bar{a} = \max(a, \text{a\_kink})``) opens a strict **inaction region** ``|V_a / V_b - 1| \le \chi_0`` with ``d = 0``, generating wealthy hand-to-mouth households (`hand_to_mouth`) and ensuring bounded illiquid wealth whenever the maximum withdrawal rate ``\chi_1 (1 - \chi_0)^{1/\chi_2} > r_a`` (`ct_two_asset_stationarity`). Under `cost=:quadratic`, withdrawals cap at the constant ``1/\chi``, so illiquid wealth diverges above ``a^\star = 1 / (\chi r_a)``; always check [`ct_two_asset_stationarity`](@ref) and [`ceiling_mass`](@ref).

```@example olg_ct
m_kink = CTTwoAsset(; r_a=0.05, r_b=0.01, rho=0.07, a_max=10.0, b_max=5.0,
                    z=[0.5, 1.5], lambda=[0.3, 0.3], cost=:kinked,
                    chi0=0.05, chi1=1.0, chi2=2.0, a_kink=1.0,
                    a_power=0.5, b_power=0.5, Ib=18, Ia=18)
st_k = ct_two_asset_stationarity(m_kink)
sol_k = ct_two_asset_solve(m_kink; tol=1e-5, max_iter=80)
htm_k = hand_to_mouth(sol_k)
cm_k = ceiling_mass(sol_k)
(stationary = st_k.ok, inaction_share = round(count(iszero, sol_k.d) / length(sol_k.d); digits=3),
 illiquid_share = round(sol_k.A / (sol_k.A + sol_k.B); digits=3),
 wealthy_htm = round(htm_k.wealthy; digits=4),
 ceiling_illiquid = round(cm_k.illiquid; sigdigits=2))
```

Continuous-time single-asset agents can also be written directly inside [`@agent`](@ref) via `@time continuous infinite`, `z ~ PoissonJump([0.1, 0.2], [0.5, 0.5])`, and `@drift ∂(a) = w * z + r * a - c`.

## Options

### Blanchard & Life-Cycle OLG Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `gamma` | `Real` | `0.98` | Per-period survival probability in `BlanchardOLG` / `Presets.blanchard_olg` (`1.0` = Ramsey) |
| `b` | `Real` | `0.0` | Per-capita government debt (net wealth) in `BlanchardOLG` / `Presets.blanchard_olg` |
| `J` / `J_retire` | `Int` | `60` / `45` | Maximum life-cycle age and first retired age in `LifeCycleOLG` / `Presets.lifecycle_olg` |
| `survival` | `Real` or `Vector` | `0.99` | Age survival schedule ``s_j`` (`s_J` forced to `0`); pass [`lifecycle_survival`](@ref) for Gompertz–Makeham |
| `earnings` | `Union{Nothing,Vector}` | `nothing` | Deterministic age-earnings profile ``\kappa_j`` (defaults to normalized mid-career quadratic hump) |
| `replacement` | `Real` | `0.4` | Pay-as-you-go pension replacement rate (`0.0` disables social security) |
| `annuities` | `Bool` | `true` | Fair annuities ``R_j=(1+r)/s_j`` vs. accidental-bequest rebate fixed point (`false`) |
| `n_pop` | `Real` | `0.0` | Stationary population growth rate |
| `bequest_iter` | `Int` | `50` | Inner fixed-point iterations for accidental-bequest rebate (`annuities=false`) |
| `age0` / `makeham` / `gompertz` / `growth` | `Real` | `21` / `0.0002` / `2.7e-5` / `0.095` | Gompertz–Makeham parameters in [`lifecycle_survival`](@ref) |

### Continuous-Time HJB–KFE Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `I` | `Int` | `500` | Wealth grid nodes in [`CTAiyagari`](@ref) / `Presets.continuous_aiyagari` |
| `Delta` | `Real` | `1000.0` | Implicit pseudo-time step in [`ct_hjb`](@ref) and [`ct_two_asset_solve`](@ref) |
| `hjb_tol` | `Real` | `1e-6` | Sup-norm value-function tolerance for inner HJB solves |
| `dt` | `Real` | `0.25` | Continuous-time discretization step for MIT transitions (`ct_mit_shock`, `ct_two_asset_mit`) |
| `Ib` / `Ia` | `Int` | `40` / `40` | Liquid and illiquid grid node counts in [`CTTwoAsset`](@ref) / `Presets.kmv_two_asset` |
| `r_a` / `r_b` | `Real` | `0.05` / `0.02` | Illiquid and liquid returns (`r_a > r_b`) |
| `b_max` | `Real` | `20.0` | Upper bound of liquid wealth grid in [`CTTwoAsset`](@ref) |
| `cost` | `Symbol` | `:quadratic` | Adjustment cost (`:quadratic` in `CTTwoAsset`, `:kinked` in `Presets.kmv_two_asset`) |
| `chi` | `Real` | `2.0` | Quadratic adjustment-cost scale (`cost=:quadratic`) |
| `chi0` / `chi1` / `chi2` / `a_kink` | `Real` | `0.04383` / `0.48236` / `0.40176` / `0.0219` | KMV kinked adjustment-cost parameters (`cost=:kinked`) |
| `a_power` / `b_power` | `Real` | `1.0` / `1.0` | Power-spaced grid exponents in ``(0, 1]`` (`1.0` = uniform; smaller packs nodes near `0`) |
| `dmax` | `Real` | `0.0` | Optional absolute cap on deposit rate (`0.0` defaults to `a_max + b_max`) |
| `relax_K` / `relax_rb` | `Real` | `0.3` / `0.02` | Damping weights on capital and liquid-rate updates in `ct_two_asset_ge` / `ct_two_asset_mit` |
| `check_stationarity` | `Bool` | `true` | Warn when illiquid wealth diverges or ceiling mass exceeds 5% in `ct_two_asset_solve` |
| `V_init` | `Union{Nothing,Array}` | `nothing` | Optional warm-start value array ``(I_b \times I_a \times 2)`` |

## Stored Results

| Type | Key Fields | Accessors & Reporting |
|---|---|---|
| [`BlanchardOLGSteadyState`](@ref) | `k`, `C`, `r`, `w`, `H`, `mpc`, `b`, `converged` | `report(ss)` |
| [`BlanchardOLGSolution`](@ref) | `ss`, `M`, `eigenvalues`, `stable_eig`, `policy_slope`, `determinate` | `blanchard_transition(m, sol, k0)`, `plot_result(sol)` |
| [`LifeCycleSteadyState`](@ref) | `r`, `w`, `K`, `L`, `Y`, `tau`, `pension`, `transfer`, `c_policy`, `a_policy`, `dist`, `cohort_mass`, `asset_profile`, `consumption_profile`, `income_profile`, `converged`, `excess_demand`, `spec` | `report(ss)`, `plot_result(ss; view=:profiles \| :distribution \| :policy)` |
| [`LifeCycleTransition`](@ref) | `K`, `r`, `w`, `Y`, `C`, `Z`, `pension`, `transfer`, `tau`, `converged`, `iterations`, `ss` | `show(io, tr)` |
| [`CTSteadyState`](@ref) | `r`, `w`, `K`, `L`, `a`, `g`, `v`, `c`, `s`, `A`, `converged` | `report(ss)`, `plot_result(ss; view=:distribution \| :policy)`, `irf(m, H; ss=ss)` |
| [`CTTransition`](@ref) | `t`, `Z`, `K`, `r`, `w`, `C`, `converged`, `iterations` | `show(io, tr)` |
| [`CTTwoAssetSolution`](@ref) | `b`, `a`, `V`, `c`, `d`, `sb`, `sa`, `g`, `B`, `A`, `gen`, `hjb_converged`, `kfe_residual`, `hjb_iterations`, `bdelta`, `adelta` | `report(s)`, `hand_to_mouth(s)`, `ceiling_mass(s)` |
| [`CTTwoAssetGE`](@ref) | `r_a`, `r_b`, `w`, `tau`, `K`, `B`, `L`, `Y`, `solution`, `resid_illiquid`, `resid_liquid`, `markets_cleared`, `converged`, `iterations` | `report(ge)` |
| [`CTTwoAssetTransition`](@ref) | `t`, `Z`, `K`, `r_a`, `r_b`, `w`, `B`, `C`, `converged`, `iterations` | `show(io, tr)` |

## Methods & Formulas

### Implicit Upwind HJB, Sparse `lu` Factorization Hoist & Adjoint KFE

At each HJB iteration ``n``, forward differences ``\partial_a^+ v`` and backward differences ``\partial_a^- v`` define candidate saving drifts ``s_F = w z + r a - u'^{-1}(\partial_a^+ v)`` and ``s_B = w z + r a - u'^{-1}(\partial_a^- v)``; upwinding selects ``s_F`` when ``s_F > 0``, ``s_B`` when ``s_B < 0``, and zero drift otherwise, guaranteeing that ``B = (\Delta^{-1} + \rho) I - A^n`` is an M-matrix [achdou_etal2022](@cite). The implicit step solves

```math
\left(\left(\frac{1}{\Delta} + \rho\right) I - A^n\right) v^{n+1} = u(c^n) + \frac{1}{\Delta} v^n, \qquad \left(I - \Delta t \, A_n^\top\right) g^{n+1} = g^n
```

where:
- ``A^n`` is the sparse infinitesimal generator whose rows sum identically to zero,
- symbolic sparsity structure of ``B`` is cached and reused via sparse `lu` across HJB and MIT iterations (and in `ct_two_asset_solve`, the invariant KFE operator ``I - \Delta_{\text{kfe}} A^\top`` is `lu`-factorized once outside the stationary iteration loop, eliminating repeated symbolic factorization overhead),
- two-asset integrals use exact trapezoidal cell weights `bdelta` and `adelta` matching power-spaced grids so ``\sum_{i,j,k} g_{i,j,k}\,\Delta b_i\,\Delta a_j = 1`` even with L-shaped spacing near ``b = 0``.

### Finite-Age Backward EGM & Shooting Transitions

In [`lifecycle_policies`](@ref), terminal-age consumption exhausts cash-on-hand above `credit_limit` (`a_policy[:, :, J] .= max(credit_limit, 0)`), and ages ``j = J-1, \dots, 1`` execute one finite endogenous-grid pass each—no policy fixed point is required. Stationary market clearing bisects on ``K/L`` (where excess capital supply is monotone decreasing), while perfect-foresight transitions ([`lifecycle_transition`](@ref), [`ct_mit_shock`](@ref), [`ct_two_asset_mit`](@ref)) shoot on the capital (and liquid-rate) path by alternating backward value/policy sweeps from the terminal steady state with forward histogram/KFE propagation from the predetermined initial distribution.

### Typed Error Diagnostics

- `SingularSystemError`: thrown by [`ct_kfe`](@ref) if a degenerate coarse wealth grid produces a singular adjoint generator ``A^\top`` (remedy: increase grid resolution `I`).
- `ArgumentError`: non-positive productivity states passed to `LifeCycleOLG` (raw log grids from `rouwenhorst`/`tauchen` instead of `lifecycle_income`), non-increasing `r_bounds`, `r_a <= r_b`, invalid adjustment-cost parameters, or passing `max_ceiling_mass` to `ct_two_asset_stationarity` without `solution`.
- `SpecificationError`: malformed `@agent` continuous-time or finite-age declarations, or calling unsupported linearization verbs on incompatible block capabilities.

## References

- [achdou_etal2022](@cite) — Implicit upwind finite-difference HJB–KFE methods for continuous-time heterogeneous-agent models.
- [aiyagari1994](@cite) — Incomplete-markets precautionary saving and equilibrium interest rate below time preference.
- [auerbach_kotlikoff1987](@cite) — Finite-cohort overlapping-generations dynamic fiscal policy.
- [blanchard1985](@cite) — Perpetual-youth OLG, finite horizons, and non-Ricardian government debt.
- [kaplan_moll_violante2018](@cite) — Continuous-time two-asset HANK with kinked adjustment costs and wealthy hand-to-mouth households.
- [rouwenhorst1995](@cite) — Finite-state Markov chain discretization for persistent idiosyncratic income.
- [tauchen1986](@cite) — Quadrature-based Markov chain discretization for AR(1) income risk.

**See also:** [Heterogeneous-Agent Economies](@ref heterogeneous_agents), [DSL Overview & Grammar](@ref dsl_overview), [Perturbation Solvers](@ref solvers_perturbation), [Global & Projection Solvers](@ref solvers_global), [Structural Estimation](@ref structural_estimation), [Rational Inattention](@ref rational_inattention), [Policy Counterfactuals](@ref policy_counterfactuals), [Extending Blocks & Solvers](@ref extending_blocks), [Migrating DSGE Models to v2.0](@ref dsge_migration_v2).
