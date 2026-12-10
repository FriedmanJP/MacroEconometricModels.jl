# [Recursive Preference Perturbation](@id epstein_zin_perturbation)

Recursive Epstein–Zin–Weil preferences decouple relative risk aversion ``\gamma`` from the elasticity of intertemporal substitution ``\psi``, allowing higher-order perturbation solutions of macro-finance DSGE models to match equity risk premia, low risk-free rates, and upward-sloping nominal yield curves without distorting macroeconomic quantities [epstein_zin1989, weil1989, bansal_yaron2004](@cite). **MacroEconometricModels.jl** compiles declarative `EpsteinZin` preferences into overflow-free log-normalized certainty-equivalent equations using `expm1_div`, accelerates large second- and third-order tensor assembly through sparse per-equation automatic differentiation, computes exact stochastic (risky) steady states (`stochastic_steady_state`) and risky-steady-state impulse responses (`irf(...; from=:stochastic_ss)`), and evaluates macro-finance and yield-curve diagnostics (`asset_pricing_moments`).

```@setup ez_pert
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(2026)
```

## Syntax

```julia
# Declarative Epstein-Zin preference inside @model / @block
@optimize begin
    recursive = EpsteinZin(beta=β, gamma=γ, psi=ψ, value=:V_ez, ce=:mu_ez)
    utility   = C[t]
    controls  = (C, K)
    subject_to :resource => C[t] + K[t] == exp(z[t]) * K[t - 1]^α + (1 - δ) * K[t - 1]
end

# Overflow-free normalized exponential ratio inside @equations for high risk aversion
:ez_ce => 0.0 = expm1_div(lv[t + 1] - lce[t], 1.0 - γ)

# Higher-order perturbation, stochastic steady state, and SSS IRFs
sol3 = solve(econ, Perturbation(; order=3))
sss  = stochastic_steady_state(sol3; method=:pruned, tol=1e-10, max_iter=200)
ir_s = irf(sol3, 20; from=:stochastic_ss, shock_size=1.0)

# Asset-pricing moments and zero-coupon yield / term-premium curves
apm  = asset_pricing_moments(sol3; sdf=nothing, risk_free=nothing,
                             equity_return=nothing, inflation=nothing,
                             leverage=1.0, maturities=1:40, annualization=4,
                             n_gh=5, n_periods=10_000, burnin=500, rng=rng)

# Canonical macro-finance presets
e_cal = Presets.caldara_ez_rbc(; beta=0.99, gamma=40.0, psi=1.5)
e_by  = Presets.bansal_yaron_2004(; gamma=10.0, psi=1.5, stochastic_volatility=true)
e_rs  = Presets.rudebusch_swanson_2012(; gamma=75.0, psi=0.5)
e_bb  = Presets.basu_bundick_2017(; gamma=80.0, psi=0.95)
```

## Quick Start

Solve the Caldara et al. (2012) recursive-preference real business cycle economy (`gamma = 40.0, psi = 1.5`) to third order and inspect the precautionary shift between deterministic and stochastic steady states:

```@example ez_pert
e_cal = Presets.caldara_ez_rbc(; gamma=40.0, psi=1.5)
sol_cal = solve(e_cal, Perturbation(; order=3))
sss_cal = stochastic_steady_state(sol_cal)
report(sss_cal)
```

Compute deterministic impulse responses initialized directly at the risky steady state (`from=:stochastic_ss`):

```@example ez_pert
ir_cal = irf(sol_cal, 8; from=:stochastic_ss)
report(ir_cal)
```

## Model Specification

Following [epstein_zin1989](@citet) and [caldara_etal2012](@citet), recursive lifetime utility ``V_t`` combines period aggregator ``u_t`` with the certainty equivalent ``\mu_t = \bigl(\mathbb{E}_t[V_{t+1}^{1 - \gamma}]\bigr)^{1 / (1 - \gamma)}`` via

```math
V_t = \left[(1 - \beta)\, u_t^{1 - 1/\psi} + \beta\, \mu_t^{1 - 1/\psi}\right]^{\frac{1}{1 - 1/\psi}},
\qquad
M_{t+1} = \beta \left(\frac{C_{t+1}}{C_t}\right)^{-1/\psi} \left(\frac{V_{t+1}}{\mu_t}\right)^{1/\psi - \gamma},
```

where:
- ``\beta \in (0, 1)`` is the subjective discount factor,
- ``\gamma > 0`` governs relative risk aversion over future lifetime utility,
- ``\psi > 0`` is the elasticity of intertemporal substitution (recovering CRRA utility when ``\gamma = 1/\psi``),
- ``M_{t+1}`` is the one-period real stochastic discount factor pricing real and nominal assets.

Direct evaluation of ``V_{t+1}^{1-\gamma}`` overflows IEEE-754 floating-point arithmetic at high risk aversion (``\gamma \in [40, 100]``). **MacroEconometricModels.jl** rewrites the certainty equivalent and value recursion in log-normalized ratios using the DSL primitive `expm1_div`, defined smoothly across ``a = 0`` (the unitary risk-aversion or unitary EIS limit) by

```math
\operatorname{expm1\_div}(x, a) = \begin{cases} \dfrac{\exp(a x) - 1}{a}, & a \neq 0, \\ x, & a = 0, \end{cases}
\qquad
\mathbb{E}_t\!\left[\operatorname{expm1\_div}\!\left(\log V_{t+1} - \log \mu_t,\, 1 - \gamma\right)\right] = 0,
```

where:
- ``\log V_{t+1} - \log \mu_t`` stays close to zero around the steady state, eliminating exponent overflow even at ``\gamma = 100``,
- the analytic power-series branch for ``|a x| < 10^{-4}`` preserves smooth nested `ForwardDiff` dual derivatives through third order across ``\gamma = 1`` and ``\psi = 1``.

Given a pruned third-order policy recursion ``(x_t^f, x_t^s, x_t^{rd})`` [andreasen_etal2018](@cite), the stochastic (risky) steady state ``(x^*, y^*)`` is the zero-shock fixed point where agents continue to price future shock volatility ``\sigma > 0`` [basu_bundick2017](@cite):

```math
x^f = 0, \qquad
x^s = \tfrac{1}{2}\left(I - h_x^{\text{state}}\right)^{-1} h_{\sigma\sigma}, \qquad
x^{rd} = \tfrac{1}{6}\left(I - h_x^{\text{state}}\right)^{-1} h_{\sigma\sigma\sigma},
```

where:
- ``h_x^{\text{state}}`` is the stable state-transition matrix,
- ``h_{\sigma\sigma}`` and ``h_{\sigma\sigma\sigma}`` are the second- and third-order volatility shift vectors,
- starting an impulse response at ``(0, x^s, x^{rd})`` captures volatility-shock transmission cleanly without Monte Carlo simulation noise.

## Empirical Usage

### Nominal Term Premia in a New Keynesian Bond Economy

In [rudebusch_swanson2012](@citet), high risk aversion (``\gamma = 75``, ``\psi = 0.5``) interacts with countercyclical inflation under productivity shocks so long-term nominal bonds lose value in recessions, generating positive nominal term premia. Evaluate asset-pricing moments and real/nominal yield curves with [`asset_pricing_moments`](@ref):

```@example ez_pert
e_rs = Presets.rudebusch_swanson_2012(; gamma=75.0, psi=0.5)
sol_rs = solve(e_rs, Perturbation(; order=2))
apm_rs = asset_pricing_moments(sol_rs; maturities=[1, 4, 20, 40],
                               n_periods=2_000, burnin=200, rng=rng)
report(apm_rs)
```

### Long-Run Risks Endowment Pricing

[`Presets.bansal_yaron_2004`](@ref) implements the monthly long-run risks endowment economy with predictable consumption growth ``x_t`` and stochastic volatility ``\sigma_t^2``. Passing `annualization=12` computes annualized equity premia, Sharpe ratios, and the Hansen–Jagannathan bound:

```@example ez_pert
e_by = Presets.bansal_yaron_2004(; gamma=10.0, psi=1.5)
sol_by = solve(e_by, Perturbation(; order=2))
apm_by = asset_pricing_moments(sol_by; maturities=[1, 12, 60], annualization=12,
                               n_periods=2_000, burnin=200, rng=rng)
report(apm_by)
```

### Uncertainty Shocks Around the Risky Steady State

[`Presets.basu_bundick_2017`](@ref) ships the 33-variable New Keynesian economy with recursive preferences (``\gamma = 80, \psi = 0.95``), capital utilization, investment adjustment costs, and stochastic demand volatility (`eps_vol_a`). Because uncertainty shocks act through the ``(h_{\sigma\sigma x}, g_{\sigma\sigma x})`` third-order state-volatility interaction, solving at `order=3` and evaluating `irf(sol3, 20; from=:stochastic_ss)` isolates the contractionary demand response to a one-standard-deviation uncertainty innovation directly at the risky steady state without Monte Carlo averaging.

## Options

### Stochastic Steady State Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:pruned` | Risky steady-state solver: `:pruned` (exact pruned fixed point) or `:fixed_point` (unpruned trust-region polynomial fixed point). |
| `tol` | `Real` | `1e-10` | Sup-norm residual convergence tolerance. |
| `max_iter` | `Int` | `200` | Maximum nonlinear fixed-point iterations for `method=:fixed_point`. |
| `order` | `Int` | `3` | Perturbation order used when calling `stochastic_steady_state(::Economy)` directly. |
| `ss` | `Union{Nothing,EconomySteadyState}` | `nothing` | Optional precomputed deterministic steady state forwarded to `solve`. |

### Asset-Pricing Moment Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `sdf` | `Union{Nothing,Symbol}` | `nothing` | Endogenous real SDF symbol (auto-detects `:m_sdf`, `:m_real`, `:log_sdf`, `:M_sdf`, `:M`, `:sdf`). |
| `risk_free` | `Union{Nothing,Symbol}` | `nothing` | Optional risk-free rate symbol (computed via Gauss–Hermite quadrature of ``\mathbb{E}_t[M_{t+1}]`` when `nothing`). |
| `equity_return` | `Union{Nothing,Symbol}` | `nothing` | Optional equity return symbol (prices a synthetic levered claim when absent). |
| `inflation` | `Union{Nothing,Symbol}` | `nothing` | Optional inflation symbol enabling nominal yield curves and nominal term premia. |
| `leverage` | `Real` | `1.0` | Consumption-growth leverage multiplier for synthetic equity claims. |
| `maturities` | `AbstractVector{<:Integer}` | `1:40` | Zero-coupon bond maturities (in model periods) evaluated along the yield curve. |
| `annualization` | `Int` | `4` | Model periods per year (`4` quarterly, `12` monthly). |
| `n_gh` | `Int` | `5` | Gauss–Hermite quadrature nodes per shock dimension for conditional bond pricing. |
| `n_periods` | `Int` | `10_000` | Antithetic ergodic simulation length for unconditional moments. |
| `burnin` | `Int` | `500` | Burn-in periods discarded before computing moments. |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `StochasticSteadyState{T}` | `values`, `deterministic_ss`, `deviations`, `full_values`, `xf`, `xs`, `xrd`, `order`, `method`, `residual_norm`, `converged`, `varnames` | `report(sss)`, `refs(sss)` |
| `AssetPricingMoments{T}` | `rf_mean`, `rf_std`, `equity_return_mean`, `equity_premium`, `equity_std`, `sharpe_ratio`, `sdf_mean`, `sdf_std`, `hansen_jagannathan_bound`, `maturities`, `real_yield_curve`, `term_premia`, `nominal_yield_curve`, `nominal_term_premia`, `annualization`, `order`, `method` | `report(apm)`, `refs(apm)` |

## Methodology

### Sparse Per-Equation Higher-Order Differentiation

In multi-sector macro-finance economies with ``n \ge 20`` variables, each equilibrium equation touches only a small active variable subset ``S_i`` (``|S_i| \ll n``). Rather than evaluating dense ``O(n^3)`` third-order derivatives over the full system, the perturbation kernel restricts nested `ForwardDiff` dual sweeps to each equation's active argument stencil ``S_i`` and scatters exact second- and third-order entries into sparse tensor blocks, preserving machine-precision parity with dense differentiation while cutting order-3 build time by an order of magnitude.

### Affine Gauss-Hermite Yield-Curve Recursion

[`asset_pricing_moments`](@ref) evaluates real and nominal zero-coupon yields and term premia around the risky steady state by propagating the log-SDF state sensitivities through a log-sum-exp stabilized Gauss–Hermite recursion over shock innovations. Term premia equal the difference between equilibrium yields and risk-neutral expectations-hypothesis yields computed under the same conditional risk-free rate dynamics.

### Error Diagnostics

- **`ArgumentError`**: raised when `method` is outside `(:pruned, :fixed_point)`, when `tol <= 0`, when `annualization < 1`, or when `asset_pricing_moments` cannot auto-detect a real SDF variable without an explicit `sdf=:varname`.
- **`DSGESolveError`**: raised if the underlying deterministic steady state or first-order saddle path fails existence or uniqueness before higher-order assembly.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Higher-Order Pruned Perturbation](@ref higher_order_perturbation), [First-Order Linear Perturbation](@ref first_order_perturbation), [Spectral Projection Solvers](@ref spectral_projection), [Structural Macroeconomics API](@ref api_structural).
