# [Deterministic Perfect Foresight](@id perfect_foresight)

Deterministic perfect-foresight solvers compute the exact nonlinear equilibrium transition path of a dynamic model following unanticipated shocks, pre-announced policy reforms, or permanent structural shifts, without linearizing equilibrium conditions. **MacroEconometricModels.jl** solves stacked two-point boundary-value problems via `transition` and `perfect_foresight`, escalating automatically from an ``O(T n^3)`` block-tridiagonal Thomas damped Newton solver on unconstrained economies, to semismooth min-map projected Newton on box bounds, to the built-in GPL-compatible `MadNLPCore` interior-point solver with SuiteSparse `UmfpackSolver` on general nonlinear inequality constraints.

## Syntax

```julia
# Canonical transition verb on Economy
pf = transition(econ::Economy, shock_path; ss=nothing,
                n_periods=size(shock_path, 1), solver=nothing,
                initial_state=nothing, terminal_state=nothing, kwargs...)

# Direct perfect-foresight boundary-value solver
pf = perfect_foresight(econ::Economy; n_periods=100, shock_path=nothing,
                       max_iter=100, tol=1e-8, abstol=tol,
                       constraints=DSGEConstraint[], solver=nothing,
                       algorithm=nothing, linear_solver=nothing,
                       sparsity=:auto, initial_state=nothing,
                       terminal_state=nothing, initial_path=nothing,
                       warm_start=:auto, homotopy=false)
```

## Quick Start

Compute the exact nonlinear transition following an immediate permanent capital-income tax reform lowering ``\tau_K`` from `0.30` to `0.15` [baxter_king1993](@cite), bridging `ss_old` to `ss_new` via `initial_state` and `terminal_state`, and compute a box-constrained transition under the New Keynesian effective lower bound lowered directly from `@constraints`:

```@example pf_solv
using MacroEconometricModels

bk_old = @model BaxterKingTaxPF begin
    @parameters begin
        β = 0.99
        α = 0.36
        δ = 0.025
        γ = 2.0
        g_bar = 0.18
        τ_K_bar = 0.30
    end
    @variables Y, C, Inv, K, τ_K
    @shocks ε_τ
    @equations begin
        :prod  => Y[t] = K[t - 1]^α
        :inv   => Inv[t] = K[t] - (1 - δ) * K[t - 1]
        :res   => C[t] + Inv[t] + g_bar = Y[t]
        :euler => C[t]^(-γ) = β * 𝔼[C[t + 1]^(-γ) * (1 + (1 - τ_K[t + 1]) * (α * K[t]^(α - 1) - δ))]
        :tax   => τ_K[t] = τ_K_bar + ε_τ[t]
    end
    @steady_state begin
        τ_K = τ_K_bar
        local r_net = (1 / β - 1) / (1 - τ_K_bar)
        K = (α / (r_net + δ))^(1 / (1 - α))
        Y = K^α
        Inv = δ * K
        C = Y - Inv - g_bar
    end
end
bk_new = update_params(bk_old, :τ_K_bar => 0.15)
ss_old = steady_state(bk_old)
ss_new = steady_state(bk_new)

pf_bk = transition(bk_new, zeros(800, 1); initial_state=ss_old, terminal_state=ss_new)
report(pf_bk)

nk_zlb = @model PFNewKeynesianZLB begin
    @parameters begin
        β = 0.99
        κ = 0.15
        φ_π = 1.5
        φ_y = 0.125
        ρ_d = 0.75
        i_min = -0.01
    end
    @variables y, π_inf, i_nom, d
    @shocks ε_d ~ Normal(0, 0.01)
    @equations begin
        :is     => y[t] = 𝔼[y[t + 1]] - (i_nom[t] - 𝔼[π_inf[t + 1]]) + d[t]
        :pc     => π_inf[t] = β * 𝔼[π_inf[t + 1]] + κ * y[t]
        :taylor => i_nom[t] = φ_π * π_inf[t] + φ_y * y[t]
        :demand => d[t] = ρ_d * d[t - 1] + ε_d[t]
    end
    @constraints begin
        :zlb => (i_nom[t] >= i_min) ⟂ :taylor
    end
end

sh_zlb = zeros(60, 1)
sh_zlb[1, 1] = -3.0
pf_zlb = transition(nk_zlb, sh_zlb)
report(pf_zlb)
```

## Model Specification

Given a deterministic shock sequence ``\{\varepsilon_t\}_{t=1}^{T}`` linking predetermined initial condition ``y_0`` to terminal steady state ``y_{T+1}``, perfect foresight replaces conditional expectations by realized future values ``\mathbb{E}_t[y_{t+1}] = y_{t+1}`` and stacks all ``T`` periods into a ``T n``-dimensional nonlinear two-point boundary-value system [judd1998, nocedal_wright2006](@cite):

```math
F\!\left(y_t,\, y_{t-1},\, y_{t+1},\, \varepsilon_t;\, \theta\right) = 0 \qquad (t = 1, \dots, T), \qquad y_0 = \bar{y}_{\text{init}}, \quad y_{T+1} = \bar{y}_{\text{term}}
```

where:
- ``y_t \in \mathbb{R}^n`` is the vector of endogenous variables stacked into ``Y = [y_1; \dots; y_T] \in \mathbb{R}^{Tn}``,
- ``\varepsilon_t \in \mathbb{R}^{n_\varepsilon}`` is row ``t`` of `shock_path` (supporting unanticipated impulses at ``t = 1`` and pre-announced policy lags at ``t > 1``),
- ``\bar{y}_{\text{init}}`` and ``\bar{y}_{\text{term}}`` default to the stationary steady state ``\bar{y}`` or accept distinct equilibria for permanent policy reforms.

When box bounds ``\underline{y} \le y_t \le \bar{y}`` or nonlinear inequalities ``g(y_t, y_{t-1}, y_{t+1}, \varepsilon_t; \theta) \le 0`` are declared in `@constraints`, equilibrium residuals are augmented with complementarity and feasibility conditions at every period ``t = 1, \dots, T``:

```math
\min\!\left(y_t - \underline{y},\, F_t(Y)\right) = 0, \qquad g\!\left(y_t,\, y_{t-1},\, y_{t+1},\, \varepsilon_t;\, \theta\right) \le 0 \qquad (t = 1, \dots, T)
```

where:
- the min-map condition ``\min(y_t - \underline{y}, F_t(Y)) = 0`` enforces complementarity on box bounds in semismooth projected Newton,
- ``g(\cdot) \le 0`` collects nonlinear inequalities enforced via sparse interior-point barriers in `MadNLPCore`.

## Empirical Usage

### Pre-Announced Fiscal Reform

In a Baxter–King (1993) neoclassical transition [baxter_king1993](@cite), legislating the capital-tax cut (`0.30 → 0.15`) at ``t = 1`` with implementation delayed until ``t = 5`` (`ε_τ[1:4] = 0.15`) induces forward-looking capital deepening ahead of enactment. Investment rises immediately in quarter 4 in anticipation of the jump in after-tax marginal product, pulling steady-state capital from `31.68` to `35.16`:

```@example pf_solv
sh_ann = zeros(800, 1)
sh_ann[1:4, 1] .= 0.15
pf_ann = transition(bk_new, sh_ann; initial_state=ss_old, terminal_state=ss_new)
report(pf_ann)
```

### Sudden-Stop Collateral Constraint via `MadNLPCore`

Following the small-open-economy collateral framework of [mendoza2010](@citet) and [bianchi2011](@citet), households borrow external debt ``b_t`` facing a debt-elastic world interest rate ``R_t = R^* + \psi (b_t - \bar{b})`` and an occasionally binding credit limit tied to tradable endowment ``y^T_t`` and the endogenous relative price of nontradables ``p^N_t = \frac{1-\omega}{\omega} c^T_t``:

```math
b_t \le \kappa\left(y^T_t + p^N_t y^N\right), \qquad \mu_t \ge 0, \qquad \mu_t + s_t - \sqrt{\mu_t^2 + s_t^2 + \delta_{\text{fb}}} = 0
```

where:
- ``s_t = \kappa(y^T_t + p^N_t y^N) - b_t`` is collateral headroom (with ``y^N = 1`` normalized),
- ``\mu_t`` is the shadow Lagrange multiplier entering the tradable Euler equation ``\lambda_t = \beta R_t \lambda_{t+1} + \mu_t``,
- ``\delta_{\text{fb}} = 10^{-6}`` is a small Fischer–Burmeister smoothing parameter ensuring ``\mu_t s_t = \delta_{\text{fb}} / 2`` so both ``\mu_t > 0`` and ``s_t > 0`` stay strictly interior for `MadNLPCore` while clamping binding debt within ``10^{-5}`` of the collateral limit.

```@example pf_solv
bianchi_econ = @model BianchiSuddenStop begin
    @parameters begin
        ω = 0.31
        γ = 2.0
        β = 0.96
        R_star = 1 / 0.96
        κ = 0.30
        yT_bar = 1.0
        b_bar = 0.90
        ψ = 0.02
        ρ = 0.70
        δ_fb = 1e-6
    end
    @variables begin
        @var cT > 0 init=0.9625
        @var b init=0.90
        @var pN > 0 init=2.1423
        @var yT > 0 init=1.0
        @var μ >= 0 init=1.2e-5
        @var R > 0 init=1.0417
    end
    @shocks ε_y ~ Normal(0, 0.02)
    @equations begin
        :euler  => ω * cT[t]^(ω * (1 - γ) - 1) =
                   β * R[t] * 𝔼[ω * cT[t + 1]^(ω * (1 - γ) - 1)] + μ[t]
        :budget => cT[t] + R[t - 1] * b[t - 1] = yT[t] + b[t]
        :price  => pN[t] = ((1 - ω) / ω) * cT[t]
        :endow  => yT[t] = (1 - ρ) * yT_bar + ρ * yT[t - 1] + ε_y[t]
        :kkt    => μ[t] + (κ * (yT[t] + pN[t]) - b[t]) =
                   sqrt(μ[t]^2 + (κ * (yT[t] + pN[t]) - b[t])^2 + δ_fb)
        :rate   => R[t] = R_star + ψ * (b[t] - b_bar)
    end
    @constraints begin
        :c_pos      => cT[t] >= 0.1
        :mu_nn      => μ[t] >= 0.0
        :collateral => b[t] <= κ * (yT[t] + pN[t])
    end
end

ss_bi = steady_state(bianchi_econ; solver=:madnlp)
sh_stop = zeros(40, 1)
sh_stop[1, 1] = -3.0
pf_stop = transition(bianchi_econ, sh_stop; ss=ss_bi, solver=:madnlp)
report(pf_stop)
```

Under a `-3.0` standard-deviation (`-6%`) tradable endowment shock, the economy experiences a genuine Fisherian debt-deflation sudden stop rather than smooth external borrowing: the shadow multiplier spikes from ``1.1 \times 10^{-5}`` to `0.0469`, collateral slack collapses to ``1.1 \times 10^{-5}``, debt reverses from `0.8982` down to `0.8575`, nontradable relative prices plunge from `2.1426` to `1.9185`, and tradable consumption drops `10.5%` (from `0.9626` to `0.8619`)—nearly five times more sharply than in an unconstrained economy.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `n_periods` | `Int` | `100` (`perfect_foresight`), `size(shock_path, 1)` (`transition`) | Transition horizon ``T`` before reaching terminal boundary |
| `shock_path` | `Union{Nothing,AbstractMatrix}` | `nothing` | ``T \times n_\varepsilon`` deterministic shock sequence (`zeros(T, n_ε)` when `nothing`), expressed in **units of each shock's declared standard deviation** (`1.0` = `1σ` for shocks declared `ε ~ Normal(0, σ)`) |
| `ss` | `Union{Nothing,EconomySteadyState}` | `nothing` | Precomputed steady state providing default boundary values |
| `initial_state` | `Union{Nothing,AbstractVector,EconomySteadyState}` | `nothing` | Predetermined boundary state ``y_0`` (defaults to steady state) |
| `terminal_state` | `Union{Nothing,AbstractVector,EconomySteadyState}` | `nothing` | Terminal boundary state ``y_{T+1}`` for permanent shifts |
| `initial_path` | `Union{Nothing,AbstractMatrix}` | `nothing` | Optional ``T \times n`` warm-start trajectory guess |
| `warm_start` | `Symbol` | `:auto` | Initial guess strategy: `:auto`, `:linear`, or `:flat` |
| `homotopy` | `Union{Bool,Symbol}` | `false` | Adaptive continuation scaling shocks and boundary gap (`false`, `true`, or `:auto`) |
| `max_iter` | `Int` | `100` | Maximum damped Newton or interior-point iterations |
| `tol` | `Real` | `1e-8` | Residual convergence tolerance (`default_abstol(Float64)`) |
| `abstol` | `Real` | `tol` | Explicit absolute residual tolerance alias |
| `constraints` | `Vector` | `DSGEConstraint[]` | Additional programmatic `VariableBound` or `NonlinearConstraint` objects |
| `solver` | `Union{Nothing,Symbol}` | `nothing` | Backend selector: `nothing` (auto-dispatch), `:native`, `:madnlp`, `:nlopt`, `:optim`, or optional extensions `:nonlinearsolve`, `:ipopt`, `:path` |
| `sparsity` | `Symbol` | `:auto` | Stacked Jacobian assembly mode: `:auto` (block-tridiagonal / sparse LU) or `:dense` |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `PerfectForesightPath{T}` | `path::Matrix{T}` (``T \times n`` levels), `deviations::Matrix{T}` (``T \times n`` deviations from terminal state), `converged::Bool`, `iterations::Int`, `spec` | `report`, `plot_result`, `Tables.jl` |
| `VariableBound{T}` | `var_name::Symbol`, `lower`, `upper`, `target_eq::Union{Nothing,Symbol}` | Constructed via `variable_bound` or lowered from `@constraints` |
| `NonlinearConstraint{T,F}` | `fn::F`, `label::String` | Constructed via `nonlinear_constraint` or lowered from `@constraints` |

## Methodology

### Block-Tridiagonal Thomas Newton Factorization

Because period-``t`` equilibrium equations couple only ``(y_{t-1}, y_t, y_{t+1})``, the stacked ``T n \times T n`` Jacobian ``J(Y)`` is strictly block-tridiagonal with ``n \times n`` blocks evaluated via `ForwardDiff` over the compiled `TapeKernel`. Forward block-LU elimination scales linearly as ``O(T n^3)`` rather than ``O(T^3 n^3)``, switching automatically to sparse CSC LU for large systems [nocedal_wright2006](@cite).

### Semismooth Projected Newton

When `@constraints` contains box bounds (such as `:zlb => (i_nom[t] >= i_min) ⟂ :taylor`), the native solver monitors complementarity via the min-map ``\min(y_t - \underline{y}, F_t(Y))`` and projects active-set rows cleanly onto their paired target equations.

### Sparse Interior-Point Escalation

When general nonlinear inequalities are present, automatic dispatch routes to `solver=:madnlp`, wrapping the stacked horizon problem as a sparse `NLPModels.AbstractNLPModel` with colored block-tridiagonal constraint Jacobians and block-pentadiagonal Lagrangian Hessians solved by SuiteSparse `MadNLPCore.UmfpackSolver`.

### Error Diagnostics

- **`ArgumentError`**: raised for invalid `sparsity`, `warm_start`, or `homotopy` tokens, mismatched `shock_path` columns, or requesting an unloaded optional weak dependency (`:ipopt`, `:path`, `:nonlinearsolve`).
- **`DimensionMismatch`**: raised when `initial_state`, `terminal_state`, or `shock_path` dimensions do not match the economy.
- **`DSGESolveError`**: raised if the boundary steady state fails to converge before constructing the transition problem.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Occasionally Binding Constraints](@ref occbin), [Spectral Projection Solvers](@ref spectral_projection), [Discrete Dynamic Programming](@ref discrete_dynamic_programming), [Sequence-Space General Equilibrium](@ref sequence_space_jacobian), [Structural Macroeconomics API](@ref api_structural).
