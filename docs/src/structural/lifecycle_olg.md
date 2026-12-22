# [Finite-Cohort Life-Cycle OLG](@id lifecycle_olg)

Finite-cohort overlapping-generations economies capture age-dependent mortality, hump-shaped life-cycle earnings, precautionary saving against idiosyncratic wage risk, and pay-as-you-go social security [auerbach_kotlikoff1987, huggett1996, aiyagari1994](@cite). **MacroEconometricModels.jl** lowers `@time discrete ages=1:J` [`@agent`](@ref) declarations with `@demographics` directly to backward age-dependent Endogenous Grid Method (EGM) policies, age-extended Young histograms, global capital-market bisection, and perfect-foresight capital-path shooting, supporting `steady_state`, `transition`, and `solve(..., SSJ())` (`LifeCycleOLG` and `Presets.lifecycle_olg` offer pre-packaged convenience equivalents).

```@setup lifecycle_olg
using MacroEconometricModels, LinearAlgebra, Random
rng = Xoshiro(202608)

function lc_labor_supply(surv::Vector{Float64}, retire_age::Int, n_pop::Float64)
    J = length(surv)
    mu = zeros(Float64, J)
    mu[1] = 1.0
    for j in 2:J
        mu[j] = mu[j - 1] * surv[j - 1] / (1.0 + n_pop)
    end
    mu ./= sum(mu)
    n_work = min(retire_age - 1, J)
    kappa = zeros(Float64, J)
    for j in 1:n_work
        x = (j - 1) / max(n_work - 1, 1)
        kappa[j] = 1.0 + 1.6 * x - 1.8 * x^2
    end
    kappa[1:n_work] ./= sum(@view kappa[1:n_work]) / n_work
    return sum(mu[j] * kappa[j] for j in 1:n_work)
end
```

## Syntax

```julia
# Demographic and level-normalized idiosyncratic income helpers
surv = lifecycle_survival(60; age0=21, makeham=0.0002, gompertz=2.7e-5, growth=0.095)
inc  = lifecycle_income(0.95, 0.20, 5; method=:rouwenhorst)

# Transparent @agent + @block Economy workflow
ss_lc  = steady_state(econ_lc; r_bounds=(-0.02, 0.12), tol=1e-6, max_iter=60)
tr_lc  = transition(econ_lc, Z_path; ss=ss_lc, tol=1e-5, max_iter=50)
sol_lc = solve(econ_lc, SSJ(; T_horizon=14, n_reduced=4); ss=ss_lc)

# Underlying direct finite-cohort solver API
m_lc = LifeCycleOLG(; J=60, J_retire=45, survival=surv, earnings=nothing,
                      income=inc, a_max=60.0, n_a=200, beta=0.97, sigma=2.0,
                      alpha=0.36, delta=0.06, Z=1.0, n_pop=0.0, replacement=0.4,
                      credit_limit=0.0, annuities=true, grid_type=:double_exp)
c_pol, a_pol = lifecycle_policies(m_lc, r, w; tau=0.0, pension=0.0, transfer=0.0)
dist  = lifecycle_distribution(m_lc, a_pol)
ss_d  = lifecycle_steady_state(m_lc; r_bounds=(-0.02, 0.10), tol=1e-6,
                               max_iter=60, bequest_iter=50, verbose=false)
tr_d  = lifecycle_transition(m_lc, Z_path; k0=nothing, ss=ss_d,
                             tol=1e-5, max_iter=80, damping=0.5, verbose=false)
```

## Quick Start

Declare a 60-cohort Auerbach–Kotlikoff / Huggett (1996) life-cycle economy (ages 21–80) with Gompertz–Makeham mortality, Rouwenhorst level-normalized productivity shocks, actuarially fair annuities, and a 40% pay-as-you-go pension replacement ratio inside `@agent` and `@block`, then solve and report its stationary equilibrium:

```@example lifecycle_olg
surv60 = lifecycle_survival(60; age0=21)
inc60 = lifecycle_income(0.95, 0.20, 3; method=:rouwenhorst)
L60 = lc_labor_supply(surv60, 45, 0.01)
hh_ann = @agent cohorts begin
    @time discrete ages=1:60
    @inputs r, w
    @outputs A, C
    @parameters begin
        beta = 0.97
        sigma = 2.0
    end
    @states begin
        @state a ∈ [0.0, 60.0] grid=DoubleExpGrid(45)
    end
    @shocks begin
        e ~ inc60
    end
    @controls c
    @objective discount=beta flow=(c^(1.0 - sigma) / (1.0 - sigma))
    @transition begin
        a' = (1.0 + r) * a + (1.0 - tau) * w * e * kappa_age * working + pension * retired - c
    end
    @demographics begin
        survival = surv60
        retire_age = 45
        n_pop = 0.01
        replacement = 0.4
        annuities = true
    end
    @aggregate begin
        A := ∫(a)
        C := ∫(c)
    end
end
firms60 = @block Firms60 begin
    @inputs K, Z
    @outputs r, w, Y
    @parameters begin
        alpha = 0.36
        delta = 0.06
        L_bar = L60
    end
    @equations begin
        :r => r[t] = alpha * Z[t] * (K[t - 1] / L_bar)^(alpha - 1.0) - delta
        :w => w[t] = (1.0 - alpha) * Z[t] * (K[t - 1] / L_bar)^alpha
        :Y => Y[t] = Z[t] * K[t - 1]^alpha * L_bar^(1.0 - alpha)
    end
end
mkt_lc = @block AssetMarket begin
    @inputs A, K
    @outputs asset_mkt
    @equations begin
        :asset_mkt => asset_mkt[t] = A[t] - K[t]
    end
end
econ_ann = Economy(firms60, hh_ann, mkt_lc; name=:lifecycle_annuities,
    metadata=Pair{Symbol,Any}[
        :ge_unknowns => [:K], :ge_targets => [:asset_mkt], :ge_shocks => [:Z],
        :ge_exogenous => Dict(:Z => 1.0), :shock_rho => 0.85, :shock_sigma => 0.01])
ss_ann = steady_state(econ_ann; r_bounds=(-0.02, 0.12), tol=1e-6, max_iter=60)
report(ss_ann.block_states[:cohorts])
```

Toggle `annuities = false` and add `+ transfer` to the budget constraint to replace actuarially fair annuity markets with lump-sum accidental-bequest rebates, solving the inner bequest fixed point:

```@example lifecycle_olg
hh_beq = @agent cohorts begin
    @time discrete ages=1:60
    @inputs r, w
    @outputs A, C
    @parameters begin
        beta = 0.97
        sigma = 2.0
    end
    @states begin
        @state a ∈ [0.0, 60.0] grid=DoubleExpGrid(45)
    end
    @shocks begin
        e ~ inc60
    end
    @controls c
    @objective discount=beta flow=(c^(1.0 - sigma) / (1.0 - sigma))
    @transition begin
        a' = (1.0 + r) * a + (1.0 - tau) * w * e * kappa_age * working + pension * retired + transfer - c
    end
    @demographics begin
        survival = surv60
        retire_age = 45
        n_pop = 0.01
        replacement = 0.4
        annuities = false
    end
    @aggregate begin
        A := ∫(a)
        C := ∫(c)
    end
end
econ_beq = Economy(firms60, hh_beq, mkt_lc; name=:lifecycle_bequests,
    metadata=Pair{Symbol,Any}[
        :ge_unknowns => [:K], :ge_targets => [:asset_mkt], :ge_shocks => [:Z],
        :ge_exogenous => Dict(:Z => 1.0), :shock_rho => 0.85, :shock_sigma => 0.01])
ss_beq = steady_state(econ_beq; r_bounds=(-0.02, 0.12), tol=1e-6, max_iter=60)
report(ss_beq.block_states[:cohorts])
```

## Model Specification

Households live for at most ``J`` periods (ages ``j = 1, \dots, J``), facing age-specific conditional survival probabilities ``s_j \in [0, 1]`` with certain terminal death ``s_J = 0``. Each period an agent holding beginning-of-period assets ``a \ge \underline{a}`` and idiosyncratic labor efficiency ``e \in \{e_1, \dots, e_{n_e}\}`` solves the finite-horizon Bellman problem [auerbach_kotlikoff1987, huggett1996](@cite)

```math
V_j(a, e) = \max_{c > 0,\; a' \ge \underline{a}} \left\{ \frac{c^{1-\sigma}}{1-\sigma} + \beta s_j \, \mathbb{E}\!\left[ V_{j+1}(a', e') \mid e \right] \right\},
\qquad
c + a' = R_j a + y_j(e) + T,
```

where:
- ``\sigma > 0`` is constant relative risk aversion (logarithmic when ``\sigma = 1``), ``\beta \in (0, 1)`` is the subjective discount factor, and ``\underline{a}`` is the borrowing constraint (`credit_limit`),
- ``y_j(e) = (1 - \tau) w \kappa_j e`` during working ages ``j < J_{\text{retire}}`` (with deterministic age-earnings profile ``\kappa_j`` and Markov productivity level ``e`` satisfying ``\mathbb{E}[e] = 1``) and ``y_j(e) = p`` during retirement ``j \ge J_{\text{retire}}``,
- ``R_j = (1 + r) / s_j`` with ``T = 0`` under actuarially fair annuities (`annuities = true`), or ``R_j = 1 + r`` with equal per-capita accidental-bequest rebate ``T = (1 + n_{\text{pop}})^{-1} \sum_{j=1}^J (1 - s_j)(1 + r) \int a'_j(a, e)\, \mathrm{d}\mu_j`` under missing annuity markets (`annuities = false`).

Demographic weights ``\mu_j`` satisfy ``\mu_{j+1} = \mu_j s_j / (1 + n_{\text{pop}})`` normalized to ``\sum_{j=1}^J \mu_j = 1``. Survival schedules generated by [`lifecycle_survival`](@ref) follow the Gompertz–Makeham law, while pay-as-you-go social security balances payroll taxes against aggregate pension outlays each period:

```math
s_j = \exp\!\Bigl(-\bigl[m_0 + g_0 e^{\gamma_m (\text{age}_0 + j - 1)}\bigr]\Bigr) \quad (j < J), \qquad
\tau w L = p \sum_{j = J_{\text{retire}}}^{J} \mu_j,
```

where:
- ``m_0`` (`makeham`), ``g_0`` (`gompertz`), and ``\gamma_m`` (`growth`) govern baseline and exponentially rising old-age mortality starting at calendar age ``\text{age}_0``,
- ``L = \sum_{j < J_{\text{retire}}} \mu_j \kappa_j`` is aggregate efficiency labor,
- ``p = \text{replacement} \cdot w L / \sum_{j < J_{\text{retire}}} \mu_j`` sets retirement benefits as a fraction of average worker earnings and pins the payroll tax rate ``\tau``.

Competitive Cobb–Douglas firms demand capital and labor so that ``r = \alpha Z (K/L)^{\alpha - 1} - \delta`` and ``w = (1 - \alpha) Z (K/L)^{\alpha}``, closing general equilibrium when aggregate household asset holdings equal firm capital demand.

## Empirical Usage

### Social Security Crowding Out

Eliminating pay-as-you-go pensions (`replacement = 0.0`) removes the payroll tax ``\tau`` and forces working cohorts to accumulate larger private retirement balances, expanding aggregate capital ``K`` and output ``Y`` while depressing ``r``:

```@example lifecycle_olg
hh_nopay = @agent cohorts begin
    @time discrete ages=1:60
    @inputs r, w
    @outputs A, C
    @parameters begin
        beta = 0.97
        sigma = 2.0
    end
    @states begin
        @state a ∈ [0.0, 60.0] grid=DoubleExpGrid(45)
    end
    @shocks begin
        e ~ inc60
    end
    @controls c
    @objective discount=beta flow=(c^(1.0 - sigma) / (1.0 - sigma))
    @transition begin
        a' = (1.0 + r) * a + (1.0 - tau) * w * e * kappa_age * working + pension * retired + transfer - c
    end
    @demographics begin
        survival = surv60
        retire_age = 45
        n_pop = 0.01
        replacement = 0.0
        annuities = false
    end
    @aggregate begin
        A := ∫(a)
        C := ∫(c)
    end
end
econ_nopay = Economy(firms60, hh_nopay, mkt_lc; name=:lifecycle_no_payg,
    metadata=Pair{Symbol,Any}[
        :ge_unknowns => [:K], :ge_targets => [:asset_mkt], :ge_shocks => [:Z],
        :ge_exogenous => Dict(:Z => 1.0), :shock_rho => 0.85, :shock_sigma => 0.01])
ss_nopay = steady_state(econ_nopay; r_bounds=(-0.02, 0.12), tol=1e-6, max_iter=60)
report(ss_nopay.block_states[:cohorts])
```

Comparing `ss_ann` and `ss_beq` from Quick Start also isolates the mortality-risk consumption hump: under fair annuities, survival cancels from the Euler equation ``\beta s_j R_j = \beta (1 + r)`` just as in [blanchard1985](@citet), whereas removing annuities leaves the survival-discounted factor ``(\beta s_j (1 + r))^{1/\sigma}``, bending consumption downward at advanced ages while boosting precautionary wealth.

### Perfect-Foresight Transition and Sequence-Space Jacobian

Call `transition` for exact nonlinear capital-path shooting following a transitory productivity shock, and `solve(..., SSJ())` to compute the linearized finite-cohort sequence-space impulse responses:

```@example lifecycle_olg
Z_path = [1.0 + 0.02 * 0.85^(t - 1) for t in 1:16]
Z_path[end] = 1.0
tr_lc = transition(econ_ann, Z_path; ss=ss_ann, tol=1e-5, max_iter=50)
report(tr_lc)
```

```@example lifecycle_olg
sol_lc = solve(econ_ann, SSJ(; T_horizon=14, n_reduced=4); ss=ss_ann)
report(irf(sol_lc, 10))
```

At each shooting iteration, backward age-EGM updates cohort policies from the terminal steady state while forward Young-histogram propagation pushes the initial 60-cohort wealth distribution across the full transition horizon.

## Options

### Model Construction Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `J` | `Int` | `60` | Maximum lifespan in model periods (`J >= 2`). |
| `J_retire` | `Int` | `45` | First retirement age receiving pensions (`J_retire >= 2`). |
| `survival` | `Union{Real,AbstractVector}` | `0.99` | Scalar or length-`J` survival probability schedule (`s[J]` forced to `0`). |
| `earnings` | `Union{Nothing,AbstractVector}` | `nothing` | Deterministic age-earnings profile ``\kappa_j`` (`nothing` generates a normalized quadratic hump). |
| `income` | `IncomeProcess` | `lifecycle_income(0.95, 0.2, 5)` | Level-normalized Markov productivity chain with strictly positive states. |
| `a_max` | `Real` | `60.0` | Upper bound of the household asset grid. |
| `n_a` | `Int` | `200` | Number of asset grid nodes (`n_a >= 3`). |
| `beta` | `Real` | `0.97` | Subjective discount factor in ``(0, 1)``. |
| `sigma` | `Real` | `2.0` | CRRA risk aversion parameter (`sigma > 0`; `1.0` gives log utility). |
| `alpha` | `Real` | `0.36` | Capital share in Cobb–Douglas production. |
| `delta` | `Real` | `0.06` | Capital depreciation rate per period. |
| `Z` | `Real` | `1.0` | Steady-state total factor productivity level. |
| `n_pop` | `Real` | `0.0` | Stationary population growth rate (`n_pop > -1`). |
| `replacement` | `Real` | `0.4` | Pay-as-you-go pension replacement rate (`0.0` disables social security). |
| `credit_limit` | `Real` | `0.0` | Borrowing floor ``\underline{a}`` (`a_max > credit_limit`). |
| `annuities` | `Bool` | `true` | Actuarially fair annuities (`true`) or lump-sum accidental-bequest rebate (`false`). |
| `grid_type` | `Symbol` | `:double_exp` | Asset-grid spacing rule passed to `HAGrid`. |
| `method` | `Symbol` | `:rouwenhorst` | AR(1) discretization rule in `lifecycle_income` (`:rouwenhorst` or `:tauchen`). |
| `age0` | `Real` | `21` | Calendar age corresponding to model age `j = 1` in `lifecycle_survival`. |
| `makeham` | `Real` | `0.0002` | Age-independent Makeham mortality hazard in `lifecycle_survival`. |
| `gompertz` | `Real` | `2.7e-5` | Exponential Gompertz mortality scale in `lifecycle_survival`. |
| `growth` | `Real` | `0.095` | Exponential mortality growth rate with age in `lifecycle_survival`. |

### Equilibrium Solver Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `r_bounds` | `Tuple{Real,Real}` | `(-0.02, 0.10)` | Interest-rate bracket mapped to a ``K/L`` bracket in `lifecycle_steady_state`. |
| `tol` | `Real` | `1e-6` | Absolute convergence tolerance (`1e-5` in `lifecycle_transition`). |
| `max_iter` | `Int` | `60` | Maximum outer iterations (`80` in `lifecycle_transition`). |
| `bequest_iter` | `Int` | `50` | Maximum inner damped fixed-point iterations for accidental-bequest rebates (`annuities=false`). |
| `H` | `Int` | `80` | Transition horizon when calling `lifecycle_transition(m, k0; H=...)` without `Z_path`. |
| `damping` | `Real` | `0.5` | Relaxation weight in ``(0, 1]`` on capital and bequest path updates in `lifecycle_transition`. |
| `verbose` | `Bool` | `false` | Emit per-iteration convergence logs when `true`. |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `MultiBlockSteadyState{T,E}` | `aggregates`, `prices`, `block_states`, `residual_norm`, `converged` | `report(ss)` |
| `EconomyTransition{T,E}` | `economy`, `steady_state`, `paths`, `shocks`, `T_periods`, `max_residual`, `converged` | `report(tr)` |
| `SSJEconomySolution{T,E}` | `unknowns`, `targets`, `T_horizon`, `H_U`, `H_Z`, `G_U`, `G1`, `impact` | `report(sol)`, `irf`, `fevd`, `simulate` |
| `LifeCycleSteadyState{T}` | `r`, `w`, `K`, `L`, `Y`, `tau`, `pension`, `transfer`, `c_policy`, `a_policy`, `dist`, `cohort_mass`, `asset_profile`, `consumption_profile`, `income_profile`, `converged`, `iterations`, `excess_demand`, `spec` | `report(ss)`, `plot_result(ss; view=:profiles \| :distribution \| :policy)`, `MitBlock(m, ss)` |
| `LifeCycleTransition{T}` | `K`, `r`, `w`, `Y`, `C`, `Z`, `pension`, `transfer`, `tau`, `converged`, `iterations`, `ss` | `report(tr)` |

## Methodology

### Backward Finite-Age EGM

In [`lifecycle_policies`](@ref), households at terminal age ``J`` consume all available resources above ``\max(\underline{a}, 0)``. For ages ``j = J-1, \dots, 1``, expected next-period marginal utility ``\beta s_j R_{j+1} \sum_{e'} \Pi(e, e') c_{j+1}(a', e')^{-\sigma}`` is inverted analytically to recover implied current consumption and endogenous beginning-of-period assets ``a = (c + a' - y_j(e) - T) / R_j``, then interpolated back onto the fixed asset grid in a single backward sweep with zero inner fixed-point iteration.

### Capital-Path Shooting

[`lifecycle_distribution`](@ref) initializes newborn cohorts (`j = 1`) at zero wealth across the stationary productivity distribution [rouwenhorst1995, tauchen1986](@cite) and pushes probability mass forward across ages ``j = 1, \dots, J-1`` using two-point linear lottery interpolation on the identical `HAGrid` nodes. Because excess capital supply ``K_{\text{supply}}(K/L) - (K/L) L`` is monotone decreasing in ``K/L``, the equilibrium solver bisects globally on the implied ``K/L`` bracket. Under `annuities = false`, an inner damped contraction updates the accidental-bequest rebate ``T`` at each candidate interest rate. For dynamic shocks, `transition` shoots on ``\{K_t, T_t\}_{t=0}^{H}`` by alternating full backward date-by-age EGM sweeps with forward cohort distribution updates.

### Error Diagnostics

- **`ArgumentError`**: thrown when `income.states` contains non-positive values (for example raw log grids from `rouwenhorst` or `tauchen` instead of `lifecycle_income`), when `r_bounds` is not strictly increasing or `r_bounds[1] <= -delta`, when `survival` or `earnings` lengths mismatch `J`, or when `damping` lies outside `(0, 1]`.
- **`SpecificationError`**: thrown when authoring malformed finite-age declarations in `@agent` blocks or invoking incompatible perturbation verbs on a finite-cohort `Economy`.
- **Non-convergence diagnostics**: if the asset grid upper bound `a_max` truncates the pre-retirement wealth peak or `r_bounds` misses the market-clearing root, `converged` is returned as `false` with the residual recorded in `excess_demand`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Perpetual-Youth OLG Models](@ref perpetual_youth_olg), [Idiosyncratic Agent Problems](@ref idiosyncratic_agent_blocks), [Sequence-Space General Equilibrium](@ref sequence_space_jacobian), [Continuous-Time Heterogeneous Agents](@ref continuous_time_ha), [Structural Macroeconomics API](@ref api_structural).
