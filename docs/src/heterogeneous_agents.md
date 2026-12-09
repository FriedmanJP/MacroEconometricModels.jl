# [Heterogeneous-Agent Economies](@id heterogeneous_agents)

Heterogeneous-agent (HA) macroeconomies model populations of households, firms, or financial intermediaries facing uninsurable idiosyncratic risk and borrowing or adjustment frictions, whose cross-sectional distribution evolves endogenously alongside aggregate prices [aiyagari1994, huggett1993, krusell_smith1998](@cite). `MacroEconometricModels.jl` unifies incomplete-markets modeling inside the domain-agnostic [`@agent`](@ref) macro and composable [`Economy`](@ref) DAG, pairing fast stationary solvers, grid-adequacy diagnostics, sequence-space Jacobians [auclert_etal2021](@cite), Reiter/Winberry distribution projection [reiter2009, winberry2018](@cite), Krusell–Smith simulation with Den Haan accuracy testing [krusell_smith1998, den_haan2010](@cite), and nonlinear MIT transitions.

## Syntax

```julia
# 1. Domain-agnostic heterogeneous population block
blk = @agent Name begin
    @time discrete infinite
    @inputs  r, w
    @outputs A, C
    @parameters begin
        beta  = 0.96
        sigma = 2.0
    end
    @states begin
        @state a ∈ [0.0, 20.0] grid=DoubleExpGrid(40)
    end
    @shocks begin
        e ~ Rouwenhorst(0.85, 0.3, 5)
    end
    @controls c
    @objective discount=beta flow=(c^(1.0 - sigma) / (1.0 - sigma))
    @transition begin
        a' = (1.0 + r) * a + w * e - c
    end
    @constraints begin
        a >= 0.0
    end
    @aggregate begin
        A := ∫(a)
        C := ∫(c)
    end
end

# 2. Canonical Presets archetypes (add block_only=true for multi-population DAGs)
econ = Presets.krusell_smith(; n_a=200, n_e=7, distribution=:young)
econ = Presets.huggett(; credit_limit=-2.0, a_max=4.0, n_a=300)
econ = Presets.one_asset_hank(; a_min=-2.0, n_a=200, n_e=7)
econ = Presets.two_asset_hank(; n_liquid=50, n_illiquid=50, n_e=7, B_supply=2.0)
econ = Presets.khan_thomas(; n_k=16, n_eps=3)
econ = Presets.bewley_banks(; n_n=25, n_xi=3)
econ = Presets.dcegm_retirement(; n_a=100, n_periods=20, taste_scale=0.0)

# 3. Stationary GE, aggregate dynamics, nonlinear MIT transitions & diagnostics
ss  = steady_state(econ; tol=1e-6, max_iter=60)
gd  = ha_grid_diagnostics(ss.block_states[:household]; ceiling_mass_tol=1e-6, residual_tol=1e-6)
sol = solve(econ, SSJ(; T_horizon=300, n_reduced=30); ss=ss)            # or method=:ssj
sol = solve(econ, Reiter(; n_reduced=30, distribution=:young); ss=ss)   # or method=:reiter
ks  = solve(econ, KrusellSmith(; T_sim=11000, T_burn=1000, max_outer=20, seed=1234); ss=ss)
dh  = test_den_haan(ks; T_sim=10000, burnin=1000, seed=98765)
tr  = transition(econ, shock_path; ss=ss, tol=1e-5, max_iter=15)

# 4. Winberry parametric density & distributional analysis
fam   = estimate_winberry(ha_ss; n_moments=3, n_quad=4)
pd    = fit_parametric_density(moments; bounds=(a_min, a_max), n_quad=5)
dirf  = distribution_irf(reiter_sol, horizon; shock=1, shock_size=1.0)
ineq  = inequality_irf(reiter_sol, horizon; shock=1, shock_size=1.0)
panel = simulate_panel(ha_ss; N_agents=1000, n_periods=100, rng=rng)
```

## Quick Start

```@setup ha_econ
using MacroEconometricModels, Random
rng = Xoshiro(2026)
```

Solve a compact Krusell–Smith incomplete-markets economy and compute its first-order general-equilibrium impulse responses via [`SSJ`](@ref):

```@example ha_econ
econ_ks = Presets.krusell_smith(; n_a=24, n_e=2, a_max=800.0)
[(block_name(b), block_ports(b)) for b in econ_ks.blocks]
```

```@example ha_econ
ss_ks = steady_state(econ_ks; unknowns=[:K], targets=[:asset_mkt],
                     bounds=(1.0, 80.0), tol=1e-3, max_iter=30)
(K = round(ss_ks[:K]; digits=3), r = round(ss_ks[:r]; digits=5),
 w = round(ss_ks[:w]; digits=4), C = round(ss_ks[:C]; digits=4),
 converged = ss_ks.converged)
```

```@example ha_econ
sol_ssj = solve(econ_ks, SSJ(; T_horizon=10, n_reduced=3); ss=ss_ks)
ir_ssj = irf(sol_ssj, 10)
iK = findfirst(==("K"), ir_ssj.variables)
iY = findfirst(==("Y"), ir_ssj.variables)
(obs = sol_ssj.variables, determined = is_determined(sol_ssj),
 Y_impact = round(ir_ssj.values[1, iY, 1]; digits=5),
 K_peak = round(maximum(ir_ssj.values[:, iK, 1]); digits=5))
```

```@example ha_econ
econ_bk = Presets.bewley_banks(; n_n=14, n_xi=2)
ss_bk = steady_state(econ_bk; tol=5e-3, max_iter=15)
report(ss_bk.block_states[:banks])
```

## Specification & Usage

### Unified `@agent` Grammar & Composable Economies

Every discrete-time infinite-horizon population block minimizes or maximizes an intertemporal Bellman equation over continuous state(s) ``a \in [\underline{a}, \bar{a}]`` and an idiosyncratic Markov process ``e`` taking aggregate prices ``p_t`` as given:

```math
V_t(a, e) = \max_{c,\, a' \ge \underline{a}} \; u(c, e) + \beta \, \mathbb{E}\!\left[V_{t+1}(a', e') \mid e\right], \qquad a' = g(a, e, c; p_t), \qquad X_t = \int x_t(a, e)\, \mathrm{d}\mu_t(a, e)
```

where:
- ``V_t(a, e)`` is the household, firm, or intermediary value function at date ``t``,
- ``\beta \in (0, 1)`` is the subjective discount factor and ``u(\cdot)`` is the flow payoff declared in `@objective`,
- ``g(\cdot)`` is the state law of motion declared in `@transition`, subject to `@constraints`,
- ``\mu_t`` is the cross-sectional distribution over ``(a, e)`` propagated by the Young non-stochastic histogram transition ``\mu_{t+1} = \Lambda_t \mu_t``,
- ``X_t`` is any aggregate output declared via `@aggregate Out := ∫(expr)` and wired into downstream `@block` equations.

Stochastic shocks in `@shocks` accept open-world `AbstractStochasticProcess` descriptors—[`Rouwenhorst`](@ref) [rouwenhorst1995](@cite), [`Tauchen`](@ref) [tauchen1986](@cite), [`DiscreteMarkov`](@ref), [`UniformProcess`](@ref), and continuous-time [`PoissonJump`](@ref)—while continuous states in `@states` accept `AbstractGrid` descriptors [`DoubleExpGrid`](@ref), [`GeometricGrid`](@ref), [`UniformGrid`](@ref), and [`PowerGrid`](@ref) (or symbols `:double_exp`, `:geometric`, `:uniform`, `:power`). Grids curved toward the borrowing constraint concentrate resolution where consumption policy curvature is sharpest.

```@example ha_econ
hh_1d = @agent Household1D begin
    @time discrete infinite
    @inputs r, w
    @outputs A, C
    @parameters begin
        beta = 0.96
        sigma = 2.0
    end
    @states begin
        @state a ∈ [0.0, 20.0] grid=DoubleExpGrid(20)
    end
    @shocks begin
        e ~ Rouwenhorst(0.85, 0.3, 3)
    end
    @controls c
    @objective discount=beta flow=(c^(1.0 - sigma) / (1.0 - sigma))
    @transition begin
        a' = (1.0 + r) * a + w * e - c
    end
    @constraints begin
        a >= 0.0
    end
    @aggregate begin
        A := ∫(a)
        C := ∫(c)
    end
end
(name = block_name(hh_1d), ports = block_ports(hh_1d),
 ssj_capable = has_capability(hh_1d, HasFakeNewsSSJ))
```

```@example ha_econ
pe_1d = block_steady_state(hh_1d, Dict(:r => 0.03, :w => 1.0), block_parameters(hh_1d))
(A_pe = round(pe_1d[:A]; digits=3), C_pe = round(pe_1d[:C]; digits=3))
```

Composing `hh_1d` with a Cobb–Douglas firm `@block` and an asset-clearing `@block` inside [`Economy`](@ref) closes the general equilibrium and supports both sequence-space linearization and nonlinear MIT transitions:

```@example ha_econ
firms_1d = @block Firms1D begin
    @inputs K, Z
    @outputs r, w, Y
    @parameters begin
        alpha = 0.36
        delta = 0.06
    end
    @equations begin
        :r => r[t] = alpha * Z[t] * K[t - 1]^(alpha - 1.0) - delta
        :w => w[t] = (1.0 - alpha) * Z[t] * K[t - 1]^alpha
        :Y => Y[t] = Z[t] * K[t - 1]^alpha
    end
end
mkt_1d = @block AssetMkt1D begin
    @inputs A, K
    @outputs asset_mkt
    @equations begin
        :asset_mkt => asset_mkt[t] = A[t] - K[t]
    end
end
econ_1d = Economy(firms_1d, hh_1d, mkt_1d;
    name=:agent_aiyagari,
    metadata=Pair{Symbol,Any}[
        :ge_unknowns => [:K], :ge_targets => [:asset_mkt],
        :ge_shocks => [:Z], :ge_exogenous => Dict(:Z => 1.0),
        :ge_bounds => (0.5, 12.0), :shock_rho => 0.85, :shock_sigma => 0.01])
ss_1d = steady_state(econ_1d; tol=1e-3, max_iter=20)
(K_ss = round(ss_1d[:K]; digits=3), r_ss = round(ss_1d[:r]; digits=4),
 w_ss = round(ss_1d[:w]; digits=4), C_ss = round(ss_1d[:C]; digits=4))
```

```@example ha_econ
z_mit = [1.0 + 0.01 * 0.8^(t - 1) for t in 1:6]
tr_1d = transition(econ_1d, z_mit; ss=ss_1d, max_iter=4, tol=1e-2)
(K_mit_impact = round(tr_1d.paths[:K][1]; digits=4),
 K_mit_peak = round(maximum(tr_1d.paths[:K]); digits=4),
 converged = tr_1d.converged)
```

Because `hh_1d` compiles to a zero-`eval` [`TapeKernel`](@ref) and declares smooth continuous choices, it advertises `HasFakeNewsSSJ`, `HasMitSSJ`, `HasMITTransition`, and `HasGlobalVFI`. By contrast, discrete-continuous retirement blocks (`@discrete d ∈ (:work, :retire) absorbing=(:retire,)`, or `Presets.dcegm_retirement` [iskhakov_etal2017](@cite)) advertise strictly `HasMITTransition` so `steady_state` and nonlinear MIT `transition` succeed while `solve(econ, SSJ())` raises a [`SpecificationError`](@ref) on discrete-choice kinks.

### Presets Archetypes & Multi-Population GE

Seven discrete-time HA archetypes ship in `Presets`, each exposing `block_only=true` so multiple heterogeneous populations can be wired into a single [`Economy`](@ref) DAG:

- `Presets.krusell_smith` [krusell_smith1998](@cite): one-asset incomplete-markets production economy with Cobb–Douglas firms and optional endogenous labor.
- `Presets.huggett` [huggett1993](@cite): pure-exchange risk-free bond economy in zero net supply (`bond_mkt = A`).
- `Presets.one_asset_hank` / `Presets.two_asset_hank` [kaplan_moll_violante2018](@cite): one-asset and liquid/illiquid two-asset HANK households with portfolio adjustment costs.
- `Presets.khan_thomas`: heterogeneous-plant lumpy-investment economy with non-convex fixed adjustment costs.
- `Presets.bewley_banks`: heterogeneous financial intermediary economy with leverage constraints and credit-market clearing.
- `Presets.dcegm_retirement` [iskhakov_etal2017](@cite): finite-horizon discrete-continuous retirement economy (MIT-only capability).

```@example ha_econ
econ_hug = Presets.huggett(; n_a=35, a_max=6.0)
ss_hug = steady_state(econ_hug; unknowns=[:r], targets=[:bond_mkt],
                      bounds=(-0.04, 0.004), tol=1e-3, max_iter=30)
firm_blk = Presets.khan_thomas(; n_k=8, n_eps=2, block_only=true)
bank_blk = Presets.bewley_banks(; n_n=10, n_xi=2, block_only=true)
h2_blk   = Presets.two_asset_hank(; n_liquid=8, n_illiquid=8, n_e=2, block_only=true)
(r_huggett = round(ss_hug[:r]; digits=5),
 firm_ports = block_ports(firm_blk),
 bank_ports = block_ports(bank_blk),
 two_asset_dims = h2_blk.grid.n_dims)
```

To close a multi-population economy jointly—for example, combining heterogeneous households, lumpy-investment plants (`firm_blk`), and Bewley banks (`bank_blk`)—attach a clearing `@block` with vector `:ge_unknowns => [:r, :w, :rk]` and `:ge_targets => [:asset_mkt, :wage_mkt, :credit_mkt]` and call `steady_state` followed by `solve(mixed_econ, SSJ(; T_horizon=20, n_reduced=6))`. Sequence-space `occbin_solve(econ, shock_path)` likewise preserves the full heterogeneous-agent block Jacobians under occasionally binding aggregate constraints such as the effective lower bound.

### Aggregate Dynamics, Grid Adequacy, Winberry Density & Panel Analysis

For single-household economies, three aggregate solvers target distinct trade-offs:

- **`SSJ(; T_horizon, n_reduced)`** [auclert_etal2021](@cite): computes exact sequence-space block Jacobians via the fake-news algorithm, solves ``H_U \mathrm{d}U = -H_Z \mathrm{d}Z``, and builds a Ho–Kalman reduced state-space realization supporting `irf`, `fevd`, and `simulate`.
- **`Reiter(; n_reduced, distribution)`** [reiter2009](@cite): projects Young-histogram deviations onto an ``n_{\text{reduced}}``-dimensional SVD basis (or Winberry exponential-family moments when `distribution=:winberry` [winberry2018](@cite)), retaining the orthonormal `reduction_basis` required by [`distribution_irf`](@ref) and [`inequality_irf`](@ref).
- **`KrusellSmith(; T_sim, T_burn, max_outer, seed)`** [krusell_smith1998](@cite): iterates a log-linear perceived law of motion ``\log K_{t+1} = b_0 + b_1 \log K_t + b_2 z_t`` against non-stochastic cross-sectional simulation, audited via [`test_den_haan`](@ref) [den_haan2010](@cite) comparing explicit cross-sectional simulation against unanchored PLM forecasts.

```julia
# Stationary grid adequacy, Reiter/KS dynamics, Den Haan test & micro panel
econ_full = Presets.krusell_smith(; n_a=100, n_e=5, a_max=800.0)
ss_full   = steady_state(econ_full; tol=1e-5, max_iter=80)
ha_ss     = ss_full.block_states[:household]
gd        = ha_grid_diagnostics(ha_ss)                     # verify gd.adequate == true

sol_r     = solve(econ_full, Reiter(; n_reduced=12); ss=ss_full)
dirf      = distribution_irf(sol_r, 16)                    # n_a × n_e × 16 density IRF
ineq      = inequality_irf(sol_r, 16)                      # :gini, :p10..:p90 paths
panel     = simulate_panel(ha_ss; N_agents=500, n_periods=60, rng=rng)

sol_ks    = solve(econ_full, KrusellSmith(; T_sim=500, T_burn=100, max_outer=5, seed=42); ss=ss_full)
dh        = test_den_haan(sol_ks; T_sim=400, burnin=100, seed=42)
```

![Cross-sectional distribution dynamics after a TFP shock](assets/plots/ha_distribution_dynamics.svg)
![Cross-sectional distribution dynamics after a TFP shock (dark)](assets/plots/ha_distribution_dynamics_dark.svg)

![Wealth Gini and percentile impulse responses](assets/plots/ha_inequality.svg)
![Wealth Gini and percentile impulse responses (dark)](assets/plots/ha_inequality_dark.svg)

Winberry's parametric approximation [winberry2018](@cite) replaces the ``n_a \times n_e`` histogram with one exponential-family density per income state pinned down by `n_moments` centered moments (fitted via globally convergent Newton steps on the strictly convex log-normalizer):

```@example ha_econ
pd = fit_parametric_density([12.0, 36.0, 40.0]; bounds=(0.0, 120.0), n_quad=5)
nodes, weights = winberry_quadrature(HAGrid(; assets=(0.0, 120.0, 30), income_states=3); n_quad=4)
m_check = parametric_moments(pd, nodes, weights)
(converged = pd.converged, residual = round(pd.residual; sigdigits=2),
 mean_fit = round(m_check[1]; digits=4), var_fit = round(m_check[2]; digits=4),
 density_at_mean = round(parametric_density(pd, 12.0); digits=5))
```

## Options

### Solver & Diagnostic Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `T_horizon` | `Int` | `300` | Truncation horizon ``T`` for [`SSJ`](@ref) sequence-space Jacobians |
| `n_reduced` | `Int` | `30` | Retained state dimension in [`SSJ`](@ref) Ho–Kalman or [`Reiter`](@ref) SVD reduction |
| `eps` | `Real` | `1e-4` | Finite-difference step for block Jacobian differentiation in [`SSJ`](@ref) |
| `hh_solver` | `Symbol` | `:egm` | Household policy solver in [`Reiter`](@ref) (`:egm` or `:vfi`) |
| `distribution` | `Symbol` | `:young` | Cross-sectional representation (`:young` histogram or `:winberry` parametric family) |
| `n_moments` | `Int` | `3` | Centered moments per income state for Winberry exponential family (`>= 2`) |
| `n_quad` | `Int` | `4` | Composite Gauss–Legendre nodes per grid interval (`5` in `fit_parametric_density`) |
| `T_sim` | `Int` | `11000` | Simulation length in [`KrusellSmith`](@ref) (`10000` in `test_den_haan(::KrusellSmithSolution)`) |
| `T_burn` | `Int` | `1000` | Burn-in periods discarded before PLM regression in [`KrusellSmith`](@ref) |
| `max_outer` | `Int` | `20` | Maximum outer PLM fixed-point iterations in [`KrusellSmith`](@ref) |
| `seed` | `Int` | `1234` | Deterministic PRNG seed for [`KrusellSmith`](@ref) aggregate shock draws |
| `T_fit` | `Int` | `4000` | Simulation length used to recover an implied PLM in `test_den_haan(::HADSGESolution)` |
| `ceiling_mass_tol` | `Real` | `1e-6` | Upper-bound mass threshold for `ha_grid_diagnostics` adequacy |
| `residual_tol` | `Real` | `1e-6` | Relative truncation residual threshold `|clearing_residual| / max(|assets_held|, 1)` |
| `N_agents` | `Int` | `1000` | Number of simulated households in [`simulate_panel`](@ref) |

### Key Preset & Process Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `sd_log_e` | `Real` | `0.5` | Unconditional log-productivity std. dev. in `Presets.krusell_smith` / `one_asset_hank` / `two_asset_hank` |
| `n_e` | `Int` | `7` | Number of discrete idiosyncratic income states |
| `n_liquid` / `n_illiquid` | `Int` | `50` / `50` | Liquid and illiquid asset grid nodes in `Presets.two_asset_hank` |
| `n_k` / `n_eps` | `Int` | `16` / `3` | Plant capital and productivity grid nodes in `Presets.khan_thomas` |
| `n_n` / `n_xi` | `Int` | `25` / `3` | Intermediary net-worth and shock grid nodes in `Presets.bewley_banks` |
| `taste_scale` | `Real` | `0.0` | Extreme-value taste-shock scale in `Presets.dcegm_retirement` |
| `normalize_mean` | `Bool` | `true` | Exponentiate and normalize [`Rouwenhorst`](@ref) / [`Tauchen`](@ref) levels to unit mean |
| `block_only` | `Bool` | `false` | Return standalone `AbstractAgentBlock` instead of a full `Economy` |

## Stored Results

| Type | Key Fields | Accessors & Reporting |
|---|---|---|
| [`MultiBlockSteadyState`](@ref) | `aggregates`, `prices`, `block_states`, `params`, `residual_norm`, `converged`, `economy` | `ss[:K]`, `ss[:r]`, `report(ss.block_states[:household])` |
| [`HASteadyState`](@ref) | `policies`, `distribution`, `value_fn`, `prices`, `aggregates`, `grid`, `income`, `converged`, `euler_error`, `excess_demand`, `parametric`, `euler` | `report(ss)`, `plot_result(ss)`, `ha_grid_diagnostics(ss)`, `simulate_panel(ss)` |
| [`HAGridDiagnostics`](@ref) | `a_min`, `a_max`, `ceiling_mass`, `floor_mass`, `n_cells_above`, `truncation_flux_up`, `assets_held`, `assets_desired`, `clearing_residual`, `relative_residual`, `adequate` | `show(io, gd)` |
| [`SSJEconomySolution`](@ref) | `steady_state`, `unknowns`, `targets`, `shocks`, `T_horizon`, `H_U`, `H_Z`, `G_U`, `total_J`, `G1`, `impact`, `C_obs`, `D_obs`, `obs_names`, `eigenvalues`, `eu`, `irf_paths` | `irf`, `fevd`, `simulate`, `nvars`, `nshocks`, `is_determined`, `is_stable` |
| [`HADSGESolution`](@ref) | `steady_state`, `linear_solution`, `method`, `reduction_basis`, `n_full_states`, `n_reduced`, `explained_variance`, `jacobians`, `C_obs`, `D_obs`, `obs_names` | `report(sol)`, `irf`, `fevd`, `simulate`, `distribution_irf`, `inequality_irf`, `test_den_haan` |
| [`KrusellSmithSolution`](@ref) | `steady_state`, `plm_coefficients`, `r_squared`, `converged`, `iterations`, `manifest` | `report(ks; repro=true)`, `test_den_haan(ks)` |
| [`DenHaanAccuracy`](@ref) | `aggregate`, `dh_max`, `dh_mean`, `sigma_ref`, `sigma_plm`, `ref_path`, `plm_path`, `T_sim`, `T_burn`, `source` | `report(dh)` |
| [`WinberryFamily`](@ref) / [`ParametricDensity`](@ref) | `densities`, `mass`, `n_moments`, `nodes`, `weights`, `bounds`, `converged`; `lambda`, `moments`, `center`, `scale`, `log_norm`, `residual` | `parametric_density`, `parametric_moments`, `winberry_histogram` |
| [`EconomyTransition`](@ref) | `economy`, `steady_state`, `paths`, `shocks`, `T_periods`, `max_residual`, `converged`, `native` | `tr.paths[:K]`, `show(io, tr)` |

## Methods & Formulas

### Sequence-Space General Equilibrium & Fake-News Algorithm

In sequence space [auclert_etal2021](@cite), stacking deviations of aggregate unknowns ``\mathrm{d}U \in \mathbb{R}^{n_U T}`` and exogenous shocks ``\mathrm{d}Z \in \mathbb{R}^{n_Z T}`` around the stationary equilibrium linearizes the DAG market-clearing targets ``H(U, Z) = 0`` to

```math
H_U \, \mathrm{d}U + H_Z \, \mathrm{d}Z = 0 \implies \mathrm{d}U = G_U \, \mathrm{d}Z, \qquad G_U = -H_U^{-1} H_Z
```

where:
- ``H_U = \partial H / \partial U`` and ``H_Z = \partial H / \partial Z`` are assembled by chain-rule propagation of each block's ``T \times T`` Jacobian ``\mathcal{J}^{o,i}`` in topological order,
- for smooth one- and two-asset `DiscreteHAAgentBlock`s, ``\mathcal{J}^{o,i}`` is evaluated in ``\mathcal{O}(T)`` backward steps via the fake-news matrix ``\mathcal{F}_{t,s} = \mathcal{Y}_0^\top (\Lambda^{\text{ss}})^t \mathcal{D}_s`` (with ``\mathcal{J}_{t,s} = \mathcal{J}_{t-1,s-1} + \mathcal{F}_{t,s}``),
- the resulting impulse tensor is realized as a minimal state-space system ``(G_1, B, C_{\text{obs}}, D_{\text{obs}})`` by Ho–Kalman SVD factorization.

### Grid-Adequacy Truncation Identity & Winberry Exponential Family

Clamping savings ``a'`` to ``[\underline{a}, \bar{a}]`` inside the Young histogram transition conserves probability mass exactly while destroying (or creating) assets at the boundaries. For any stationary Young distribution ``\mu``, [`ha_grid_diagnostics`](@ref) evaluates the exact identity

```math
\int a'\,\mathrm{d}\mu - \int a\,\mathrm{d}\mu = \int \max(a' - \bar{a}, 0)\,\mathrm{d}\mu - \int \max(\underline{a} - a', 0)\,\mathrm{d}\mu
```

where:
- ``\int a\,\mathrm{d}\mu`` (`assets_held`) is the clamped stock seen by steady-state bisection,
- ``\int a'\,\mathrm{d}\mu`` (`assets_desired`) is the policy-implied aggregate reported by the household block,
- a nonzero `clearing_residual` diagnoses top- or bottom-grid truncation directly; raise `a_max` with `GeometricGrid` or `DoubleExpGrid` until `adequate == true`.

For Winberry compression [winberry2018](@cite), each income state's conditional asset density takes the standardized exponential form

```math
g_j(a) = \exp\!\left(\sum_{k=1}^{n_m} \lambda_{j,k}\,(z_j^k - \mu_{j,k}) - \log Z_j(\lambda_j)\right), \qquad z_j = \frac{a - m_{j,1}}{\sqrt{m_{j,2}}}
```

where:
- ``(m_{j,1}, m_{j,2}, \dots, m_{j,n_m})`` are the conditional mean, variance, and higher central moments with standardized targets ``\mu_{j,k} = m_{j,k} / m_{j,2}^{k/2}``,
- ``\lambda_j`` minimizes the strictly convex log-normalizer ``\log Z_j(\lambda_j)`` via damped Newton steps with exact analytic gradient ``\mathbb{E}_{g_j}[z_j^k] - \mu_{j,k}`` and Hessian ``\operatorname{Cov}_{g_j}(z_j^k, z_j^\ell)``.

### Typed Error Diagnostics

- `SpecificationError`: malformed `@agent` directives, undeclared state/parameter symbols, missing GE `unknowns`/`targets`/`shocks`, or invoking `solve(econ, SSJ())` on an MIT-only discrete-choice block (`Presets.dcegm_retirement`) or `solve(econ, Reiter())` on a multi-population or two-asset economy.
- `ConvergenceError`: interest-rate bisection unable to bracket a market-clearing rate within ``r < 1/\beta - 1``, or linearized capital turning non-positive during `test_den_haan`.
- `ArgumentError` / `DimensionMismatch`: invalid grid or process parameters (`|rho| >= 1`, `n < 2`), calling `distribution_irf` / `inequality_irf` on an SSJ solution without a distribution reduction basis, or calling `test_den_haan` on pure-exchange `:huggett` models.

## References

- [aiyagari1994](@cite) — Uninsured idiosyncratic income risk and aggregate precautionary saving.
- [auclert_etal2021](@cite) — Sequence-space Jacobian and fake-news algorithm for heterogeneous-agent general equilibrium.
- [den_haan2010](@cite) — Multi-step simulation accuracy test for aggregate laws of motion.
- [huggett1993](@cite) — Pure-exchange risk-free bond economy with borrowing constraints.
- [iskhakov_etal2017](@cite) — Discrete-continuous endogenous grid method (DCEGM).
- [kaplan_moll_violante2018](@cite) — Two-asset HANK monetary transmission with liquid and illiquid wealth.
- [krusell_smith1998](@cite) — Aggregate uncertainty, perceived laws of motion, and approximate aggregation.
- [reiter2009](@cite) — Projection and perturbation of the cross-sectional distribution.
- [rouwenhorst1995](@cite) — Finite-state Markov discretization for persistent AR(1) processes.
- [tauchen1986](@cite) — Quadrature-based Markov chain approximation for AR(1) shocks.
- [winberry2018](@cite) — Exponential-family parametric density compression for HA-DSGE models.

**See also:** [DSL Overview & Grammar](@ref dsl_overview), [Overlapping Generations & Continuous-Time Models](@ref olg_continuous_time), [Perturbation Solvers](@ref solvers_perturbation), [Global & Projection Solvers](@ref solvers_global), [Structural Estimation](@ref structural_estimation), [Rational Inattention](@ref rational_inattention), [Policy Counterfactuals](@ref policy_counterfactuals), [Extending Blocks & Solvers](@ref extending_blocks), [Migrating DSGE Models to v2.0](@ref dsge_migration_v2).
