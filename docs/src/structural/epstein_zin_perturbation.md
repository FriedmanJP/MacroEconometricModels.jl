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
    @objective recursive=EpsteinZin(beta=β, gamma=γ, psi=ψ, value=:V_ez, ce=:mu_ez) flow=C[t]
    @choose C, K
    @subject_to begin
        :resource => C[t] + K[t] = exp(z[t]) * K[t - 1]^α + (1 - δ) * K[t - 1]
    end
end

# Positional shorthand (gamma, psi) paired with discount=β, or (beta, gamma, psi)
@objective discount=β recursive=EpsteinZin(γ, ψ) flow=C[t]

# Overflow-free normalized exponential ratio inside @equations for high risk aversion
:ez_ce => 0.0 = expm1_div(lv[t + 1] - lce[t], 1.0 - γ)

# Higher-order perturbation, stochastic steady state, and risky-SS IRFs
sol3 = solve(econ, Perturbation(; order=3))
sss  = stochastic_steady_state(sol3; method=:pruned, tol=1e-10, max_iter=200)
ir_s = irf(sol3, 20; from=:stochastic_ss, shock_size=1.0)

# Asset-pricing moments and zero-coupon yield / term-premium curves
apm  = asset_pricing_moments(sol3; sdf=nothing, risk_free=nothing,
                             equity_return=nothing, inflation=nothing,
                             leverage=1.0, maturities=1:40, annualization=4,
                             n_gh=5, n_periods=10_000, burnin=500, rng=rng)
```

## Quick Start

Author the [caldara_etal2012](@citet) recursive-preference real business cycle economy (`γ = 40.0, ψ = 1.5`) directly using `@optimize recursive=EpsteinZin(...)`, solve to third order, and report the precautionary shift between deterministic and stochastic steady states:

```@example ez_pert
e_cal = @model CaldaraEZRBC begin
    @parameters begin
        beta = 0.99; gamma = 40.0; psi = 1.5
        alpha = 0.36; delta = 0.025; rho_z = 0.95; sigma_z = 0.01
        K_ss := ((1.0 / beta - 1.0 + delta) / alpha)^(1.0 / (alpha - 1.0))
        Y_ss := K_ss^alpha
        I_ss := delta * K_ss
        C_ss := Y_ss - I_ss
    end
    @variables C, K, Y, I, z, V_ez, mu_ez, m_sdf, rf, rk
    @shocks eps_z ~ Normal(0, sigma_z)
    @optimize begin
        @objective recursive=EpsteinZin(beta=beta, gamma=gamma, psi=psi, value=:V_ez, ce=:mu_ez) flow=C[t]
        @choose C, K
        @subject_to begin
            :resource => C[t] + K[t] = exp(z[t]) * K[t - 1]^alpha + (1.0 - delta) * K[t - 1]
        end
    end
    @equations begin
        :prod     => Y[t] = exp(z[t]) * K[t - 1]^alpha
        :inv_law  => I[t] = K[t] - (1.0 - delta) * K[t - 1]
        :tfp_proc => z[t] = rho_z * z[t - 1] + eps_z[t]
        :cap_ret  => rk[t] = alpha * exp(z[t]) * K[t - 1]^(alpha - 1.0) + 1.0 - delta
        :sdf_def  => m_sdf[t] = log(beta) - (1.0 / psi) * (log(C[t]) - log(C[t - 1])) + (1.0 / psi - gamma) * (log(V_ez[t]) - log(mu_ez[t - 1]))
        :rf_euler => 1.0 = exp(m_sdf[t + 1] + rf[t])
    end
    @steady_state begin
        K = K_ss; Y = Y_ss; I = I_ss; C = C_ss; z = 0.0
        V_ez = C_ss; mu_ez = C_ss; m_sdf = log(beta); rf = -log(beta); rk = 1.0 / beta
    end
end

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

In [rudebusch_swanson2012](@citet), high risk aversion (``\gamma = 75``, ``\psi = 0.5``) interacts with countercyclical inflation under productivity shocks so long-term nominal bonds lose value in recessions, generating positive nominal term premia. Declare the full sticky-price Rotemberg economy using `expm1_div`, solve at `order=2`, and report real and nominal yield curves via [`asset_pricing_moments`](@ref):

```@example ez_pert
e_rs = @model RudebuschSwansonNK begin
    @parameters begin
        beta = 0.99; gamma = 75.0; psi = 0.5; alpha = 0.33; nu = 0.35
        phi_p = 100.0; theta_p = 6.0; pi_ss = 0.005; phi_pi = 1.53; phi_y = 0.25
        rho_i = 0.73; rho_a = 0.95; sigma_a = 0.007; sigma_i = 0.0025
        mc_ss    := (theta_p - 1.0) / theta_p
        lratio   := (nu / (1.0 - nu)) * (1.0 - alpha) * mc_ss
        N_ss     := lratio / (1.0 + lratio)
        Y_ss     := N_ss^(1.0 - alpha)
        C_ss     := Y_ss
        w_ss     := (1.0 - alpha) * mc_ss * Y_ss / N_ss
        u_ss     := C_ss^nu * (1.0 - N_ss)^(1.0 - nu)
        r_nom_ss := -log(beta) + log(1.0 + pi_ss)
    end
    @variables Y, C, N, w, mc, pi, u_flow, lv, lce, m_sdf, m_nom, rf, r_nom, a
    @shocks begin
        eps_a ~ Normal(0, sigma_a)
        eps_i ~ Normal(0, sigma_i)
    end
    @equations begin
        :prod      => Y[t] = exp(a[t]) * N[t]^(1.0 - alpha)
        :resource  => Y[t] = C[t] + 0.5 * phi_p * (pi[t] - pi_ss)^2 * Y[t]
        :labor_mrs => ((1.0 - nu) / nu) * (C[t] / (1.0 - N[t])) = w[t]
        :mc_def    => mc[t] = w[t] / ((1.0 - alpha) * Y[t] / N[t])
        :nkpc      => (1.0 - theta_p) + theta_p * mc[t] - phi_p * (pi[t] - pi_ss) * (1.0 + pi[t]) + phi_p * exp(m_sdf[t + 1]) * (pi[t + 1] - pi_ss) * (1.0 + pi[t + 1]) * (Y[t + 1] / Y[t]) = 0.0
        :flow_def  => u_flow[t] = C[t]^nu * (1.0 - N[t])^(1.0 - nu)
        :ez_ce     => 0.0 = expm1_div(lv[t + 1] - lce[t], 1.0 - gamma)
        :ez_val    => 0.0 = (1.0 - beta) * expm1_div(log(u_flow[t]) - lv[t], 1.0 - 1.0 / psi) + beta * expm1_div(lce[t] - lv[t], 1.0 - 1.0 / psi)
        :sdf_real  => m_sdf[t] = log(beta) + log(C[t - 1]) - log(C[t]) + (1.0 - 1.0 / psi) * (log(u_flow[t]) - log(u_flow[t - 1])) + (1.0 / psi - gamma) * (lv[t] - lce[t - 1])
        :sdf_nom   => m_nom[t] = m_sdf[t] - log(1.0 + pi[t])
        :rf_euler  => 1.0 = exp(m_sdf[t + 1] + rf[t])
        :nom_euler => 1.0 = exp(m_nom[t + 1] + r_nom[t])
        :taylor    => r_nom[t] = rho_i * r_nom[t - 1] + (1.0 - rho_i) * (r_nom_ss + phi_pi * (pi[t] - pi_ss) + phi_y * log(Y[t] / Y_ss)) + eps_i[t]
        :tfp_proc  => a[t] = rho_a * a[t - 1] + eps_a[t]
    end
    @steady_state begin
        Y = Y_ss; C = C_ss; N = N_ss; w = w_ss; mc = mc_ss; pi = pi_ss
        u_flow = u_ss; lv = log(u_ss); lce = log(u_ss)
        m_sdf = log(beta); m_nom = log(beta) - log(1.0 + pi_ss)
        rf = -log(beta); r_nom = r_nom_ss; a = 0.0
    end
end

sol_rs = solve(e_rs, Perturbation(; order=2))
apm_rs = asset_pricing_moments(sol_rs; maturities=[1, 4, 20, 40],
                               n_periods=2_000, burnin=200, rng=rng)
report(apm_rs)
```

### Long-Run Risks Endowment Pricing

Author the monthly [bansal_yaron2004](@citet) long-run risks endowment economy with predictable consumption growth ``x_t`` and stochastic volatility ``\sigma_t^2`` directly in `@model`. Passing `annualization=12` computes annualized equity premia, Sharpe ratios, and the Hansen–Jagannathan bound:

```@example ez_pert
e_by = @model BansalYaronLRR begin
    @parameters begin
        beta = 0.998; gamma = 10.0; psi = 1.5; mu_c = 0.0015; mu_d = 0.0015
        rho = 0.979; phi_e = 0.044; sigma_bar = 0.0078; nu_1 = 0.987
        sigma_w = 0.23e-5; phi_d = 3.0; pi_d = 4.5
        q_ies    := 1.0 - 1.0 / psi
        lv_c_ss  := ifelse(abs(q_ies) < 1e-8, (beta / (1.0 - beta)) * mu_c, -(1.0 / q_ies) * log((1.0 - beta * exp(q_ies * mu_c)) / (1.0 - beta)))
        lce_c_ss := lv_c_ss + mu_c
        m_sdf_ss := log(beta) - mu_c / psi
        rf_ss    := -m_sdf_ss
        zw_ss    := log(1.0 / (exp(rf_ss - mu_c) - 1.0))
        zd_ss    := log(1.0 / (exp(rf_ss - mu_d) - 1.0))
    end
    @variables dc, x, vol2, dd, lv_c, lce_c, m_sdf, rf, zw, r_c, zd, r_m
    @shocks begin
        eps_c
        eps_x
        eps_w ~ Normal(0, sigma_w)
        eps_d
    end
    @equations begin
        :c_growth  => dc[t] = mu_c + x[t - 1] + sqrt(vol2[t - 1]) * eps_c[t]
        :lrr_state => x[t] = rho * x[t - 1] + phi_e * sqrt(vol2[t - 1]) * eps_x[t]
        :vol_proc  => vol2[t] = (1.0 - nu_1) * sigma_bar^2 + nu_1 * vol2[t - 1] + eps_w[t]
        :d_growth  => dd[t] = mu_d + phi_d * x[t - 1] + pi_d * sqrt(vol2[t - 1]) * eps_d[t]
        :ez_ce     => 0.0 = expm1_div(lv_c[t + 1] + dc[t + 1] - lce_c[t], 1.0 - gamma)
        :ez_val    => 0.0 = (1.0 - beta) * expm1_div(-lv_c[t], 1.0 - 1.0 / psi) + beta * expm1_div(lce_c[t] - lv_c[t], 1.0 - 1.0 / psi)
        :sdf_def   => m_sdf[t] = log(beta) - (1.0 / psi) * dc[t] + (1.0 / psi - gamma) * (lv_c[t] + dc[t] - lce_c[t - 1])
        :rf_euler  => 1.0 = exp(m_sdf[t + 1] + rf[t])
        :wc_euler  => exp(zw[t]) = exp(m_sdf[t + 1] + dc[t + 1]) * (exp(zw[t + 1]) + 1.0)
        :rc_def    => r_c[t] = log(exp(zw[t]) + 1.0) - zw[t - 1] + dc[t]
        :pd_euler  => exp(zd[t]) = exp(m_sdf[t + 1] + dd[t + 1]) * (exp(zd[t + 1]) + 1.0)
        :rm_def    => r_m[t] = log(exp(zd[t]) + 1.0) - zd[t - 1] + dd[t]
    end
    @steady_state begin
        dc = mu_c; x = 0.0; vol2 = sigma_bar^2; dd = mu_d
        lv_c = lv_c_ss; lce_c = lce_c_ss; m_sdf = m_sdf_ss; rf = rf_ss
        zw = zw_ss; r_c = rf_ss; zd = zd_ss; r_m = rf_ss
    end
end

sol_by = solve(e_by, Perturbation(; order=2))
apm_by = asset_pricing_moments(sol_by; maturities=[1, 12, 60], annualization=12,
                               n_periods=2_000, burnin=200, rng=rng)
report(apm_by)
```

For larger sticky-price demand-uncertainty economies such as [basu_bundick2017](@citet) (33 variables with capital utilization, investment adjustment costs, and stochastic demand volatility `eps_vol_a`), solving at `order=3` and evaluating `irf(sol3, 20; from=:stochastic_ss)` isolates the contractionary demand response to uncertainty innovations through ``(h_{\sigma\sigma x}, g_{\sigma\sigma x})`` without Monte Carlo noise. Pre-packaged library equivalents remain available as `Presets.caldara_ez_rbc`, `Presets.rudebusch_swanson_2012`, `Presets.bansal_yaron_2004`, and `Presets.basu_bundick_2017`.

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
| `consumption_growth` | `Union{Nothing,Symbol}` | `nothing` | Optional log consumption growth symbol used for synthetic levered dividend claims. |
| `dividend_growth` | `Union{Nothing,Symbol}` | `nothing` | Optional log dividend growth symbol overriding synthetic leveraged consumption growth. |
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
