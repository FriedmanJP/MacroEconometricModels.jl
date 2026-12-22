# [General-Equilibrium Attention](@id equilibrium_attention)

When monopolistically competitive firms share a finite attention capacity across aggregate, sectoral, and idiosyncratic disturbances, strategic complementarity in price setting couples individual signal design with the endogenous equilibrium dynamics of the aggregate price level [mackowiak_wiederholt2009, mackowiak_wiederholt2015](@cite). `MacroEconometricModels.jl` solves general ``K``-block (``K \ge 2``) equilibrium attention economies declared natively with `@model` and multi-block `@information` blocks (supporting scalar or vector `strategic_complementarity`), computes multi-block impulse responses and variance decompositions (`irf`, `fevd`, `to_state_space`, `to_abcd`), and evaluates consensus forecast-revision rigidity (`implied_cg_slope`, `test_coibion_gorodnichenko`).

## Syntax

```julia
# Declarative multi-block @information inside @model
econ = @model Name begin
    @parameters rho_agg = 0.90 sig_agg = 0.030 rho_sec = 0.75 sig_sec = 0.035 rho_idi = 0.55 sig_idi = 0.050 kap = 2.50 beta = 0.99
    @variables q_agg, q_sec, q_idi
    @shocks begin
        e_agg ~ Normal(0, sig_agg)
        e_sec ~ Normal(0, sig_sec)
        e_idi ~ Normal(0, sig_idi)
    end
    @equations begin
        :agg_law => q_agg[t] = rho_agg * q_agg[t - 1] + e_agg[t]
        :sec_law => q_sec[t] = rho_sec * q_sec[t - 1] + e_sec[t]
        :idi_law => q_idi[t] = rho_idi * q_idi[t - 1] + e_idi[t]
    end
    @information :firms begin
        channel = Shannon(capacity=kap, units=:bits)
        noise = :idiosyncratic
        discount = beta
        :agg  => track(q_agg[t], weight=1.0)
        :sec  => track(q_sec[t], weight=1.0)
        :idio => track(q_idi[t], weight=1.0)
    end
end

# General-equilibrium solver (scalar or length-K strategic complementarity vector)
sol = solve(econ; strategic_complementarity=0.85, horizon=40, tol=1e-8)
sol = solve(econ, RationalInattention(; strategic_complementarity=[0.70, 0.35, 0.0],
                                        horizon=40, tol=1e-8))
ir  = irf(sol, 20; observables=:actions)
fv  = fevd(sol, 20; observables=:actions)

# Coibion-Gorodnichenko implied slope and empirical forecast-revision test
beta_pop = implied_cg_slope(sol; block=1, horizon=1, weights=nothing)
cg_test  = test_coibion_gorodnichenko(realized, forecast_now, forecast_lag;
                                      hac_lags=:auto)
```

Low-level programmatic helpers (`MultiBlockRIProblem`, `solve_mw_attention`, and pre-packaged `Presets.mackowiak_wiederholt_2009`) expose the same equilibrium water-filling engine when constructing models outside `@model`.

## Quick Start

```@setup eq_ri
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(202602)
```

Declare the benchmark two-block [mackowiak_wiederholt2009](@citet) economy in `@model` with shared firm capacity (`kap = 2.0` bits), and solve under strategic complementarity (`strategic_complementarity = 0.60`):

```@example eq_ri
mw2 = @model MW2009 begin
    @parameters rho_agg = 0.90 sig_agg = 0.03 rho_idio = 0.50 sig_idio = 0.05 beta = 0.99 kap = 2.0
    @variables q, z
    @shocks begin
        eps_q ~ Normal(0, sig_agg)
        eps_z ~ Normal(0, sig_idio)
    end
    @equations begin
        :agg_proc  => q[t] = rho_agg * q[t - 1] + eps_q[t]
        :idio_proc => z[t] = rho_idio * z[t - 1] + eps_z[t]
    end
    @information :firms begin
        channel = Shannon(capacity=kap, units=:bits)
        noise = :idiosyncratic
        discount = beta
        :agg  => track(q[t], weight=1.0)
        :idio => track(z[t], weight=1.0)
    end
end
sol_mw = solve(mw2; strategic_complementarity=0.60, horizon=12, tol=1e-6)
report(sol_mw)
```

Re-solve the identical `Economy` under partial equilibrium (`strategic_complementarity = 0.0`) to isolate the equilibrium attention reallocation effect:

```@example eq_ri
sol_pe = solve(mw2; strategic_complementarity=0.0, horizon=12, tol=1e-6)
report(sol_pe)
```

## Model Specification

In the ``K``-block price-setting equilibrium of [mackowiak_wiederholt2009](@citet) and [mackowiak_wiederholt2015](@citet), firms allocate a shared Shannon information budget ``\kappa`` (or face a common shadow price ``\omega`` per nat) across ``K \ge 2`` independent Gaussian shock blocks ``k \in \{1, \dots, K\}``, each containing ``m_k \ge 1`` fundamental innovations. Within block ``k``, the profit-maximizing price depends on both the exogenous fundamental ``q_{k,t}`` and the consensus price ``\bar{p}_{k,t}`` set by other firms with strategic complementarity ``r_k \in [0, 1)``:

```math
\max_{\sum_{k=1}^{K} \kappa_k \le \kappa} \; -\sum_{k=1}^{K} L_k(\kappa_k)
\qquad \text{subject to} \qquad
p_{k,t}^{*} = (1 - r_k)\, q_{k,t} + r_k\, \bar{p}_{k,t},
```

where:
- ``\kappa_k \ge 0`` is the mutual information allocated to block ``k`` at the common equilibrium shadow cost ``\omega = -\partial L_k / \partial \kappa_k`` across all active blocks,
- ``L_k(\kappa_k)`` is the discounted steady-state LQG tracking loss of block ``k`` evaluated along the equilibrium law of motion for ``p_{k,t}^{*}``,
- ``\bar{p}_{k,t} = \int \mathbb{E}_{i,t}[p_{k,t}^{*}]\, \mathrm{d}i`` is the cross-sectional consensus price response (idiosyncratic signal noise averages out across the continuum of firms),
- ``y_{k,t} = q_{k,t} - \bar{p}_{k,t}`` is the real output impulse response generated by sluggish aggregate price adjustment.

Across all firms, delayed belief updating implies a positive relationship between *ex post* forecast errors and *ex ante* consensus forecast revisions [coibion_gorodnichenko2015](@cite):

```math
y_{t+h} - F_t y_{t+h} = \alpha + \beta_{\text{CG}} \left(F_t y_{t+h} - F_{t-1} y_{t+h}\right) + e_{t+h},
\qquad
\beta_{\text{CG}} = \frac{1 - G}{G},
```

where:
- ``F_t y_{t+h}`` is the date-``t`` consensus forecast of ``y_{t+h}``,
- ``\beta_{\text{CG}} > 0`` quantifies aggregate information rigidity (`0` under full-information rational expectations),
- ``G = (1 + \beta_{\text{CG}})^{-1}`` is the implied scalar Kalman gain and ``\hat{\kappa} = -\tfrac{1}{2}\log_2(1 - G)`` is the implied Shannon bit capacity,
- ``e_{t+h}`` is the forecast error whose sampling covariance is estimated with Bartlett Newey–West HAC standard errors [newey_west1987, andrews1991](@cite).

## Empirical Usage

### Strategic Complementarity Amplification

Comparing `sol_pe` (`strategic_complementarity = 0.0`) against `sol_mw` (`0.60`) in Quick Start illustrates the general-equilibrium feedback loop. Strategic complementarity dampens the equilibrium responsiveness of ``p_{\text{agg},t}^*`` to nominal demand shocks, lowering the marginal return to tracking aggregate conditions and shifting Shannon capacity from `:agg` toward `:idio`—amplifying and prolonging real output responses to nominal disturbances.

### Three-Block Aggregate, Sectoral, and Idiosyncratic Attention

Passing a length-``K`` vector `strategic_complementarity = [0.55, 0.25, 0.0]` directly to `solve(::Economy)` assigns distinct complementarity strengths to aggregate, sectoral, and idiosyncratic price-setting blocks inside one unified `@model`:

```@example eq_ri
mmw3 = @model MMWThreeBlock begin
    @parameters begin
        rho_agg = 0.90; sig_agg = 0.030
        rho_sec = 0.75; sig_sec = 0.035
        rho_idi = 0.55; sig_idi = 0.050
        kap_tot = 2.50; beta = 0.99
    end
    @variables q_agg, q_sec, q_idi
    @shocks begin
        e_agg ~ Normal(0, sig_agg)
        e_sec ~ Normal(0, sig_sec)
        e_idi ~ Normal(0, sig_idi)
    end
    @equations begin
        :agg_law => q_agg[t] = rho_agg * q_agg[t - 1] + e_agg[t]
        :sec_law => q_sec[t] = rho_sec * q_sec[t - 1] + e_sec[t]
        :idi_law => q_idi[t] = rho_idi * q_idi[t - 1] + e_idi[t]
    end
    @information :firms begin
        channel = Shannon(capacity=kap_tot, units=:bits)
        noise = :idiosyncratic
        discount = beta
        :agg  => track(q_agg[t], weight=1.0)
        :sec  => track(q_sec[t], weight=1.0)
        :idio => track(q_idi[t], weight=1.0)
    end
end
sol_3 = solve(mmw3; strategic_complementarity=[0.55, 0.25, 0.0],
              horizon=12, tol=1e-5)
report(sol_3)
```

All three blocks receive strictly positive attention in order of increasing volatility and decreasing strategic complementarity (`:idio > :sec > :agg > 0`), so `MultiBlockRISolution` yields non-degenerate multi-shock impulse responses and forecast-error variance decompositions across every block:

```@example eq_ri
fv_3 = fevd(sol_3, 10; observables=:actions)
report(fv_3)
```

### Coibion-Gorodnichenko Consensus Rigidity Test

[`implied_cg_slope`](@ref) evaluates the exact population forecast-revision slope ``\beta_{\text{CG}}(h)`` for any block of a `MultiBlockRISolution` (or `SimsKalmanSolution`), while [`test_coibion_gorodnichenko`](@ref) runs the Newey–West HAC regression on realized outcomes and consensus forecasts:

```@example eq_ri
beta_agg = implied_cg_slope(sol_mw; block=:agg, horizon=1)
G_agg = 1.0 / (1.0 + beta_agg)
T_cg = 200
q_s = zeros(T_cg); qb_s = zeros(T_cg)
for t in 2:T_cg
    q_s[t] = 0.90 * q_s[t - 1] + 0.03 * randn(rng)
    qb_s[t] = (1.0 - G_agg) * 0.90 * qb_s[t - 1] + G_agg * q_s[t]
end
cg_res = test_coibion_gorodnichenko(q_s[21:end], 0.90 .* qb_s[20:end-1],
                                    0.81 .* qb_s[19:end-2])
report(cg_res)
```

The estimated Coibion–Gorodnichenko slope recovers the model-implied rigidity of the aggregate block and rejects the full-information null ``H_0 : \beta_{\text{CG}} = 0``.

## Options

### Multi-Block Equilibrium Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `strategic_complementarity` | `Union{Real,AbstractVector}` | `0.85` | Scalar or length-``K`` vector of block complementarities ``r_k \in [0, 1)`` on `solve(::Economy)` and `RationalInattention`. |
| `horizon` | `Int` | `40` | Impulse-response truncation horizon ``H`` for GE price feedback (`1` in `implied_cg_slope`). |
| `method` | `Symbol` | `:water_filling` | Inner RI Kalman solver in `RationalInattention` (`:water_filling` or `:logdet_barrier`). |
| `ma_trunc` | `Int` | `40` | Moving-average truncation horizon ``L`` in `RationalInattention` for GE-RI economies. |
| `tol` | `Real` | `1e-8` | Outer equilibrium fixed-point convergence tolerance in `RationalInattention` and `solve_mw_attention`. |
| `max_iter` | `Int` | `200` | Maximum outer fixed-point iterations in `RationalInattention` and `solve_mw_attention`. |
| `anderson_m` | `Int` | `5` | Anderson acceleration history depth in `RationalInattention`. |
| `capacity` | `Union{Nothing,Real}` | `nothing` | Total shared Shannon capacity ``\kappa > 0`` in `MultiBlockRIProblem` (exclusive with `omega` and `channel`). |
| `omega` | `Union{Nothing,Real}` | `nothing` | Common marginal shadow attention cost ``\omega > 0`` in `MultiBlockRIProblem`. |
| `channel` | `Union{Nothing,Shannon}` | `nothing` | Shared `Shannon` channel specification in `MultiBlockRIProblem`. |
| `units` | `Union{Nothing,Symbol}` | `nothing` | Information units (`:bits` or `:nats`; inferred from blocks or channel when `nothing`). |

### Forecast-Revision Diagnostic Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `block` | `Union{Int,Symbol}` | `1` | Block index or name evaluated by `implied_cg_slope(::MultiBlockRISolution)`. |
| `weights` | `Union{Nothing,AbstractVector}` | `nothing` | Optional length-``n`` state projection vector in `implied_cg_slope`. |
| `hac_lags` | `Union{Symbol,Integer}` | `:auto` | Bartlett HAC lag truncation in `test_coibion_gorodnichenko` (`:auto` uses Andrews bandwidth; `0` uses HC0). |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `MultiBlockRIProblem{T}` | `block_names`, `blocks`, `channel`, `strategic_complementarities`, `horizon`, `units` | `report(prob)`, `solve_mw_attention(prob)`, `solve(prob)` |
| `MultiBlockRISolution{T}` | `problem`, `block_names`, `block_capacities`, `total_kappa`, `omega`, `strategic_complementarities`, `units`, `price_irfs`, `output_irfs`, `block_solutions`, `converged`, `iterations` | `report(sol)`, `to_state_space`, `to_abcd`, `irf`, `fevd`, `simulate`, `implied_cg_slope`, `apply_information`; property aliases `kappa_agg`, `kappa_idio`, `agg_price_irf`, `idio_price_irf`, `real_output_irf` |
| `CGTestResult{T}` | `alpha`, `se_alpha`, `beta_cg`, `se_cg`, `t_stat`, `pvalue`, `n_obs`, `hac_lags`, `implied_gain`, `implied_capacity` | `report(cg)`, `pvalue`, `nobs`, `dof`, `dof_residual` |

## Methodology

### Coupled Attention Allocation Fixed Point

For any candidate consensus price impulse path ``\{\bar{p}_{k,h}\}_{h=1}^{H}`` on block ``k`` with ``r_k > 0``, [`solve_mw_attention`](@ref) augments block ``k``'s state vector with lag registers storing all ``m_k`` fundamental shocks up to horizon ``H`` so that the profit-maximizing target ``p_{k,t}^{*} = (1 - r_k) q_{k,t} + r_k \bar{p}_{k,t}`` remains an exact linear functional of the augmented state [mackowiak_wiederholt2009](@cite). An inner Brent root-finder solves for the unique common shadow price ``\omega`` satisfying ``\sum_{k=1}^{K} \kappa_k(\omega) = \kappa`` (or evaluates each block directly at fixed ``\omega``). The resulting individual Kalman gains imply updated consensus price IRFs ``\bar{p}_{k}^{\text{new}}``, and an outer Anderson-accelerated fixed point iterates until convergence across all ``K`` blocks simultaneously.

### Exact Population Rigidity Slope

[`implied_cg_slope`](@ref) constructs the exact closed-loop consensus error covariance ``\Sigma_{\text{cons,prior}}`` via the discrete Lyapunov equation for ``(I - K Y') A`` and computes ``\beta_{\text{CG}}(h) = \operatorname{Cov}(y_{t+h} - F_t y_{t+h},\, F_t y_{t+h} - F_{t-1} y_{t+h}) / \operatorname{Var}(F_t y_{t+h} - F_{t-1} y_{t+h})`` directly in matrix form without simulation error [coibion_gorodnichenko2015](@cite).

### Error Diagnostics

- `ArgumentError`: thrown by `solve(::Economy; strategic_complementarity=...)` or `MultiBlockRIProblem` when a vector `strategic_complementarity` length does not match ``K``, any entry lies outside `[0, 1)`, fewer than 2 blocks are supplied, block names are duplicated, any block has non-scalar tracking action or endogenous feedback (`B_u !== nothing`), or `capacity`/`omega` is non-positive or non-finite.
- `DimensionMismatch`: thrown by `test_coibion_gorodnichenko` when `realized`, `forecast_now`, and `forecast_lag` have unequal lengths; `ArgumentError` is thrown when fewer than 4 complete observations remain or forecast revisions have near-zero variance.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Linear-Quadratic-Gaussian Attention](@ref lqg_rational_inattention), [Dynamic Rational Inattention](@ref dynamic_attention), [Sticky-Information Dynamics](@ref sticky_information), [Dispersed-Information Equilibrium](@ref dispersed_information), [ABCD Representation and Invertibility](@ref abcd_invertibility), [Multi-Model Robust Counterfactuals](@ref model_bank_counterfactuals), [Structural Macroeconomics API](@ref api_structural).
