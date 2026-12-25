# [Parametric Distribution Dynamics](@id parametric_density_dynamics)

Tracking the full cross-sectional wealth distribution dynamically along aggregate business cycles enables direct analysis of wealth inequality, distributional impulse responses, and approximate aggregation accuracy [krusell_smith1998, reiter2009, winberry2018](@cite). **MacroEconometricModels.jl** implements three complementary state-space distribution methods directly over `@agent` and `@block` `Economy` specifications: Reiter's SVD projection over Young histograms (`Reiter(; distribution=:young)`), Winberry's smooth exponential-family parametric density compression (`Reiter(; distribution=:winberry)`, `estimate_winberry`, `fit_parametric_density`), and Krusell–Smith perceived-law-of-motion simulation audited by the Den Haan multi-step forecast accuracy test (`KrusellSmith`, `test_den_haan`).

## Syntax

```julia
# Reiter histogram and Winberry parametric perturbation
sol_r = solve(econ::Economy, Reiter(; n_reduced=30, hh_solver=:egm,
                                    distribution=:young, n_moments=3, n_quad=4); ss=ss)
dirf  = distribution_irf(sol_r::HADSGESolution, horizon; shock=1, shock_size=1.0)
ineq  = inequality_irf(sol_r::HADSGESolution, horizon; shock=1, shock_size=1.0)

# Standalone Winberry exponential-family density compression
fam   = estimate_winberry(ss::MultiBlockSteadyState; block=nothing, n_moments=3,
                          n_quad=4, max_iter=100, tol=1e-10)
fam   = estimate_winberry(ha_ss::HASteadyState; n_moments=3, n_quad=4,
                          max_iter=100, tol=1e-10)
pd    = fit_parametric_density(moments; bounds=(a_min, a_max),
                               n_segments=64, n_quad=5, max_iter=100, tol=1e-10)
q_x, q_w = winberry_quadrature(grid::HAGrid; n_quad=4)
m_hat = parametric_moments(pd::ParametricDensity, q_x, q_w)
g_val = parametric_density(pd::ParametricDensity, a_point)

# Krusell-Smith approximate aggregation and Den Haan accuracy audit
ks    = solve(econ::Economy, KrusellSmith(; T_sim=11000, T_burn=1000,
                                          max_outer=20, seed=1234); ss=ss)
dh    = test_den_haan(ks::KrusellSmithSolution; T_sim=10000, burnin=1000,
                      rho_z=0.95, sigma_z=0.007, seed=nothing, rng=nothing)
dh    = test_den_haan(sol_r::HADSGESolution; T_sim=2000, burnin=200, T_fit=4000,
                      rho_z=0.95, sigma_z=0.007, seed=nothing, rng=nothing)
```

## Quick Start

Fit a Winberry exponential-family density to centered wealth moments over ``[0, 120]`` via globally convergent Newton optimization on the strictly convex log-normalizer:

```@example param_dist
using MacroEconometricModels, Random
pd = fit_parametric_density([12.0, 36.0, 40.0]; bounds=(0.0, 120.0), n_quad=5)
report(pd)
```

Declare a transparent incomplete-markets production economy [aiyagari1994, winberry2018](@cite) in `@agent` and `@block`, solve its stationary equilibrium, and compress the cross-sectional wealth distribution into a conditional exponential family across income states using `estimate_winberry`:

```@example param_dist
hh_wb = @agent WinberryHousehold begin
    @time discrete infinite
    @inputs r, w
    @outputs A, C
    @parameters begin
        beta  = 0.96
        sigma = 1.0
    end
    @states begin
        @state a ∈ [0.0, 200.0] grid=GeometricGrid(60)
    end
    @shocks begin
        e ~ Rouwenhorst(0.90, 0.40, 5; sigma_is=:unconditional)
    end
    @controls c
    @objective discount=beta flow=log(c)
    @transition begin
        a' = (1.0 + r) * a + w * e - c
    end
    @aggregate begin
        A := ∫(a)
        C := ∫(c)
    end
end

firms_wb = @block WinberryFirms begin
    @inputs K, Z
    @outputs r, w, Y
    @parameters begin
        alpha = 0.36
        delta = 0.08
    end
    @equations begin
        :r => r[t] = alpha * Z[t] * K[t - 1]^(alpha - 1.0) - delta
        :w => w[t] = (1.0 - alpha) * Z[t] * K[t - 1]^alpha
        :Y => Y[t] = Z[t] * K[t - 1]^alpha
    end
end

mkt_wb = @block WinberryMarket begin
    @inputs A, K
    @outputs asset_mkt
    @equations begin
        :asset_mkt => asset_mkt[t] = A[t] - K[t]
    end
end

econ_wb = Economy(firms_wb, hh_wb, mkt_wb;
    name=:winberry_aiyagari,
    unknowns=[:K], targets=[:asset_mkt], ge_shocks=[:Z],
    exogenous=(Z=1.0,), bounds=(5.5, 16.0),
    shock_rho=0.95, shock_sigma=0.007)
ss_wb = steady_state(econ_wb; tol=1e-9, max_iter=80)
fam = estimate_winberry(ss_wb; n_moments=2, n_quad=4)
report(fam)
```

## Model Specification

In [reiter2009](@citet), linearizing the joint system of Bellman policy equations and Young histogram transition equations ``\mu_{t+1} = \Lambda_t \mu_t`` around the stationary equilibrium produces a high-dimensional linear rational-expectations system whose state vector includes every histogram bin. Projecting distribution deviations onto an ``n_{\text{reduced}}``-dimensional orthonormal SVD basis ``U_r`` preserves the dominant cross-sectional modes while retaining exact reconstruction of full distribution impulse responses ``\Delta \mu_t = U_r \hat{\xi}_t``.

[winberry2018](@citet) replaces the discrete histogram with a low-dimensional smooth exponential-family density for each idiosyncratic productivity state ``j \in \{1, \dots, n_e\}``, pinned down by ``n_m`` conditional centered moments ``(m_{j,1}, m_{j,2}, \dots, m_{j,n_m})``:

```math
g_j(a) = \exp\!\left(\sum_{k=1}^{n_m} \lambda_{j,k}\,(z_j^k - \mu_{j,k}) - \log Z_j(\lambda_j)\right), \qquad z_j = \frac{a - m_{j,1}}{\sqrt{m_{j,2}}}
```

where:
- ``m_{j,1}`` and ``m_{j,2}`` are the conditional mean and variance of assets in productivity state ``j``, with standardized higher moments ``\mu_{j,k} = m_{j,k} / m_{j,2}^{k/2}``,
- ``\log Z_j(\lambda_j) = \log \int_{\underline{a}}^{\bar{a}} \exp(\sum_k \lambda_{j,k}(z_j^k - \mu_{j,k}))\,\mathrm{d}a`` is the strictly convex log-normalizer integrated via composite Gauss–Legendre quadrature,
- ``\lambda_j \in \mathbb{R}^{n_m}`` is the unique Lagrange-multiplier vector matching every target moment identically.

In contrast to perturbation around the stationary distribution, [krusell_smith1998](@citet) solves nonlinearly for a low-dimensional log-linear perceived law of motion (PLM) for aggregate capital and audits it with the unanchored multi-step simulation test of [den_haan2010](@citet):

```math
\log K_{t+1} = b_0 + b_1 \log K_t + b_2 z_t, \qquad \text{DH}_{\max} = 100 \max_{t} \left|\log K_t^{\text{ref}} - \log K_t^{\text{PLM}}\right|
```

where:
- ``(b_0, b_1, b_2)`` are the iterated PLM regression coefficients estimated from non-stochastic cross-sectional simulation after discarding `T_burn` periods,
- ``K_t^{\text{ref}}`` is aggregate capital simulated from the full cross-sectional distribution and ``K_t^{\text{PLM}}`` is generated strictly by iterating the PLM forward from ``K_0`` without re-anchoring to ``K_t^{\text{ref}}``.

## Empirical Usage

### Reiter Distribution Projection

Solve the `@agent` economy using Reiter's SVD projection (`Reiter(; n_reduced=10, distribution=:young)`), display the reduced state-space summary, and compute aggregate impulse responses alongside distributional and inequality dynamics (`distribution_irf`, `inequality_irf`):

```@example param_dist
sol_r = solve(econ_wb, Reiter(; n_reduced=10, distribution=:young); ss=ss_wb)
report(sol_r)
ir_r = irf(sol_r, 10)
report(ir_r)
ineq = inequality_irf(sol_r, 16)
ineq_ts = TimeSeriesData(
    hcat(ineq[:gini], ineq[:p10], ineq[:p50], ineq[:p90]);
    varnames=["gini", "p10", "p50", "p90"],
    desc="Wealth inequality impulse responses to TFP shock")
fig_dist = plot_result(sol_r; horizon=16, n_bins=50)
fig_ineq = plot_result(sol_r; view=:inequality, horizon=16)
report(ineq_ts)
```

![Cross-sectional distribution dynamics after a TFP shock](../assets/plots/ha_distribution_dynamics.svg)
![Cross-sectional distribution dynamics after a TFP shock (dark)](../assets/plots/ha_distribution_dynamics_dark.svg)

![Wealth Gini and percentile impulse responses](../assets/plots/ha_inequality.svg)
![Wealth Gini and percentile impulse responses (dark)](../assets/plots/ha_inequality_dark.svg)

### Winberry Parametric Perturbation

Replace the discrete histogram perturbation state vector with Winberry's smooth exponential-family moment system (`distribution=:winberry`), compressing ``n_a \times n_e`` cross-sectional bins down to ``n_e \times n_m`` conditional moments while preserving finite-horizon impulse-response fidelity [winberry2018](@cite):

```@example param_dist
sol_w = solve(econ_wb, Reiter(; distribution=:winberry, n_moments=2, n_quad=4); ss=ss_wb)
report(sol_w)
```

### Den Haan Forecast Accuracy Audit

For global aggregate-risk accuracy checks, `solve(econ, KrusellSmith(...))` iterates the perceived law of motion against non-stochastic cross-sectional simulation, and `test_den_haan` evaluates the maximum and mean percentage forecast errors over an unanchored horizon (dispatching directly on both `KrusellSmithSolution` and `HADSGESolution`):

```@example param_dist
rng = Xoshiro(2026)
dh_r = test_den_haan(sol_r; T_sim=400, burnin=80, T_fit=500, rng=rng)
report(dh_r)
```

A small maximum Den Haan error ``\text{DH}_{\max}`` confirms that aggregate capital tracks the full cross-sectional wealth distribution closely without drift over hundreds of consecutive quarters [den_haan2010](@cite).

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `n_reduced` | `Int` | `30` | Retained state dimension in `Reiter` SVD distribution projection |
| `hh_solver` | `Symbol` | `:egm` | Household policy solver inside `Reiter` (`:egm` or `:vfi`) |
| `distribution` | `Symbol` | `:young` | Cross-sectional representation in `Reiter`: `:young` histogram or `:winberry` parametric family |
| `n_moments` | `Int` | `3` | Conditional centered moments per income state in `estimate_winberry` and `Reiter` (`>= 2`) |
| `n_quad` | `Int` | `4` (`estimate_winberry`/`Reiter`), `5` (`fit_parametric_density`) | Composite Gauss–Legendre nodes per grid segment |
| `capital_timing` | `Symbol` | `:auto` | Capital observable timing in `solve(econ, Reiter())`: `:auto` aligns `:K` to end-of-period capital matching `SSJ` and `transition` when the `Economy` DAG uses `K[t-1]` in production, `:end_of_period` forces end-of-period `K`, and `:predetermined` keeps beginning-of-period `K` with zero impact jump |
| `n_segments` | `Int` | `64` | Number of composite quadrature subintervals in `fit_parametric_density` |
| `block` | `Union{Nothing,Symbol}` | `nothing` | Target `@agent` block name when calling `estimate_winberry(::MultiBlockSteadyState)` |
| `T_sim` | `Int` | `11000` (`KrusellSmith`), `10000` (`test_den_haan(::KrusellSmithSolution)`), `2000` (`test_den_haan(::HADSGESolution)`) | Simulation length for PLM estimation or Den Haan auditing |
| `T_burn` | `Int` | `1000` | Burn-in periods discarded before PLM regression in `KrusellSmith` |
| `burnin` | `Int` | `1000` (`KrusellSmithSolution`), `200` (`HADSGESolution`) | Burn-in periods discarded in `test_den_haan` |
| `T_fit` | `Int` | `4000` | Simulation length used to fit an implied PLM in `test_den_haan(::HADSGESolution)` |
| `max_outer` | `Int` | `20` | Maximum outer PLM fixed-point iterations in `KrusellSmith` |
| `seed` | `Int` | `1234` (`KrusellSmith`) | Deterministic PRNG seed for aggregate TFP draws |
| `rho_z` / `sigma_z` | `Real` | `0.95` / `0.007` | Aggregate productivity persistence and innovation volatility in `test_den_haan` |
| `tol` | `Real` | `1e-10` (`fit_parametric_density`/`estimate_winberry`) | Moment-matching gradient tolerance |
| `max_iter` | `Int` | `100` (`fit_parametric_density`/`estimate_winberry`) | Maximum Newton iterations in moment matching |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `HADSGESolution{T}` | `steady_state`, `linear_solution`, `method`, `reduction_basis`, `n_full_states`, `n_reduced`, `explained_variance`, `jacobians`, `C_obs`, `D_obs`, `obs_names` | `report`, `irf`, `fevd`, `simulate`, `distribution_irf`, `inequality_irf`, `test_den_haan` |
| `WinberryFamily{T}` | `densities::Vector{ParametricDensity{T}}`, `mass::Vector{T}`, `n_moments::Int`, `nodes`, `weights`, `bounds`, `converged::Bool` | `report`, `winberry_histogram` |
| `ParametricDensity{T}` | `lambda::Vector{T}`, `moments::Vector{T}`, `center::T`, `scale::T`, `log_norm::T`, `residual::T`, `converged::Bool` | `report`, `parametric_density`, `parametric_moments` |
| `KrusellSmithSolution{T}` | `steady_state`, `plm_coefficients`, `r_squared`, `converged`, `iterations`, `manifest` | `report`, `test_den_haan` |
| `DenHaanAccuracy{T}` | `aggregate`, `dh_max`, `dh_mean`, `sigma_ref`, `sigma_plm`, `ref_path`, `plm_path`, `T_sim`, `T_burn`, `source` | `report` |

## Methodology

### Convex Log-Normalizer Optimization

Matching ``n_m`` conditional moments with an exponential family is the dual of maximum-entropy density estimation [winberry2018](@cite). Because ``\log Z_j(\lambda_j)`` is smooth and strictly convex with exact analytic gradient ``\nabla \log Z_j = \mathbb{E}_{g_j}[z_j^k] - \mu_{j,k}`` and positive-definite covariance Hessian ``\nabla^2 \log Z_j = \operatorname{Cov}_{g_j}(z_j^k, z_j^\ell)``, damped Newton steps with backtracking line search converge quadratically to machine-precision moment residuals while preserving strict positivity of ``g_j(a)`` everywhere on ``[\underline{a}, \bar{a}]``.

### SVD Distribution Projection

Reiter's method differentiates the coupled policy-distribution residual system around steady state, compresses the distribution perturbation subspace via truncated SVD (`n_reduced`), and solves the resulting reduced linear rational-expectations system by QZ decomposition [reiter2009](@cite). Because `reduction_basis` is stored explicitly on `HADSGESolution`, `distribution_irf` lifts reduced state responses back to the full ``n_a \times n_e \times H`` cross-sectional density and `inequality_irf` computes wealth Gini and quantile (`:p10` through `:p90`) paths analytically. On multi-block `Economy` models where production uses lagged capital `K[t-1]` and market clearing equates end-of-period savings `A[t] - K[t] = 0`, `solve(econ, Reiter())` (`capital_timing=:auto`) advances the `"K"` observation row one step (`D_end = C_pre * B`, `C_end = C_pre * G1`) so `irf`, `fevd`, and `simulate` report end-of-period capital directly aligned with `solve(econ, SSJ())` and `transition(econ, ...)` (pass `capital_timing=:predetermined` to inspect beginning-of-period predetermined capital with zero impact jump).

### Unanchored Multi-Step Forecasting

By contrast, `test_den_haan` evaluates nonlinear accuracy strictly out-of-sample without resetting the PLM state to the true distribution, exposing even tiny persistent drift errors that one-step ``R^2`` diagnostics mask [den_haan2010](@cite).

### Error Diagnostics

- **`SpecificationError`**: raised when invoking `solve(econ, Reiter())` on a multi-population or two-asset economy outside single-population Reiter scope.
- **`ArgumentError`**: raised when calling `distribution_irf` or `inequality_irf` on an SSJ solution lacking a distribution reduction basis, when calling `test_den_haan` on pure-exchange `:huggett` models, or when `T_sim <= burnin + 10` or `T_fit <= 100`.
- **`ConvergenceError`**: raised if linearized capital turns non-positive during unanchored simulation.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Idiosyncratic Agent Problems](@ref idiosyncratic_agent_blocks), [Sequence-Space General Equilibrium](@ref sequence_space_jacobian), [Continuous-Time HJB-KFE Economies](@ref continuous_time_ha), [First-Order Linear Perturbation](@ref first_order_perturbation), [Structural Macroeconomics API](@ref api_structural).
