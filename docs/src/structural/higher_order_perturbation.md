# [Higher-Order Pruned Perturbation](@id higher_order_perturbation)

Second- and third-order perturbation solves nonlinear dynamic stochastic general equilibrium models beyond certainty equivalence, capturing precautionary savings, time-varying risk premia, and asymmetric state-dependent shock transmission. **MacroEconometricModels.jl** evaluates exact higher-order derivative tensors via nested `ForwardDiff` automatic differentiation over compiled `TapeKernel` residuals, solves the resulting Kronecker-Sylvester systems via complex generalized Schur back-substitution, and enforces global dynamic stability through canonical pruned state-space recursions (`pruned_state_space`).

## Syntax

```julia
# Second- and third-order perturbation on Economy
psol = solve(econ::Economy, Perturbation(; order=2, method=:gensys); ss=nothing, kwargs...)
psol = solve(econ::Economy; method=:perturbation, order=2, ss=nothing, kwargs...)
psol = perturbation_solver(econ::Economy; order=2, method=:gensys,
                           sylvester_method=:auto, sylvester_tol=1e-8,
                           gmres_tol=1e-8, gmres_max_outer=20)

# Pruned state-space extraction and post-solution analysis
pss  = pruned_state_space(psol::PerturbationSolution)
gir  = irf(psol::PerturbationSolution, horizon; irf_type=:analytical,
           from=:deterministic_ss, n_draws=500, shock_size=1.0)
fv   = fevd(psol::PerturbationSolution, horizon; unconditional=false)
mom  = analytical_moments(psol::PerturbationSolution; lags=1, format=:covariance)
sim  = simulate(psol::PerturbationSolution, T_periods; shock_draws=nothing,
                seed=nothing, rng=Random.default_rng(), antithetic=false)
hd   = historical_decomposition(psol::PerturbationSolution, data, observables;
                                states=:observables, measurement_error=nothing,
                                n_particles=1000, n_back=100)
```

## Quick Start

Compute a second-order perturbation approximation of the three-shock stochastic-volatility real business cycle economy of [fernandez_villaverde_etal2011](@citet) (`γ = 5.0`, TFP shock `ε_a`, TFP volatility shock `ε_s`, and government spending shock `ε_g`), then extract the canonical pruned state-space representation used for globally stable simulations, generalized impulse responses, and analytical second-order moments:

```@example pert_hi
using MacroEconometricModels

fvgqru = @model StochasticVolRBC begin
    @parameters begin
        β = 0.99
        α = 0.36
        δ = 0.025
        γ = 5.0
        η_l = 1.0
        g_share = 0.20
        ρ_a = 0.95
        σ_a_bar = 0.007
        ρ_s = 0.85
        σ_s = 0.25
        ρ_g = 0.90
        σ_g = 0.045
        rk_ss := 1.0 / β - 1.0 + δ
        kl_ss := (α / rk_ss)^(1.0 / (1.0 - α))
        L_ss  := 1.0 / 3.0
        K_ss  := kl_ss * L_ss
        Y_ss  := K_ss^α * L_ss^(1.0 - α)
        I_ss  := δ * K_ss
        G_ss  := g_share * Y_ss
        C_ss  := Y_ss - I_ss - G_ss
        w_ss  := (1.0 - α) * Y_ss / L_ss
        χ     := w_ss * C_ss^(-γ) * L_ss^(-η_l)
    end
    @variables Y, C, I, K, L, A, s_a, g
    @shocks begin
        ε_a
        ε_s ~ Normal(0, σ_s)
        ε_g ~ Normal(0, σ_g)
    end
    @equations begin
        :prod  => Y[t] = exp(A[t]) * K[t - 1]^α * L[t]^(1.0 - α)
        :res   => C[t] + I[t] + G_ss * exp(g[t]) = Y[t]
        :kacc  => I[t] = K[t] - (1.0 - δ) * K[t - 1]
        :euler => C[t]^(-γ) = β * 𝔼[C[t + 1]^(-γ) * (α * exp(A[t + 1]) * K[t]^(α - 1.0) * L[t + 1]^(1.0 - α) + 1.0 - δ)]
        :labor => χ * L[t]^η_l * C[t]^γ = (1.0 - α) * Y[t] / L[t]
        :tfp   => A[t] = ρ_a * A[t - 1] + σ_a_bar * exp(s_a[t - 1]) * ε_a[t]
        :vol   => s_a[t] = ρ_s * s_a[t - 1] + ε_s[t]
        :gov   => g[t] = ρ_g * g[t - 1] + ε_g[t]
    end
    @steady_state begin
        Y = Y_ss; C = C_ss; I = I_ss; K = K_ss; L = L_ss
        A = 0.0; s_a = 0.0; g = 0.0
    end
end

psol2 = solve(fvgqru, Perturbation(; order=2))
report(psol2)

pss2 = pruned_state_space(psol2)
report(pss2)
```

## Model Specification

First-order approximations impose certainty equivalence, zeroing out variance corrections and curvature effects. Following [schmitt_grohe_uribe2004](@citet) and [andreasen_etal2018](@citet), higher-order perturbation partitions the endogenous variables into predetermined states ``x_t \in \mathbb{R}^{n_x}`` and jump controls ``y_t \in \mathbb{R}^{n_y}``, stacks the innovations vector ``v_t = [\hat{x}_{t-1}; \varepsilon_t] \in \mathbb{R}^{n_v}`` (``n_v = n_x + n_\varepsilon``), and expands the policy rules in powers of ``(v_t, \sigma)`` around the deterministic steady state ``\bar{z} = [\bar{x}; \bar{y}]``:

```math
z_t = \bar{z} + f_v v_t + \tfrac{1}{2} f_{vv} (v_t \otimes v_t) + \tfrac{1}{2} f_{\sigma\sigma} \sigma^2 + \tfrac{1}{6} f_{vvv} (v_t \otimes v_t \otimes v_t) + \tfrac{1}{2} f_{\sigma\sigma v} \sigma^2 v_t + \tfrac{1}{6} f_{\sigma\sigma\sigma} \sigma^3
```

where:
- ``z_t`` collects predetermined states ``x_t`` (policy tensors ``h_x, h_{xx}, h_{\sigma\sigma}, h_{xxx}, h_{\sigma\sigma x}, h_{\sigma\sigma\sigma}``) and controls ``y_t`` (policy tensors ``g_x, g_{xx}, g_{\sigma\sigma}, g_{xxx}, g_{\sigma\sigma x}, g_{\sigma\sigma\sigma}``),
- ``v_t = [\hat{x}_{t-1}; \varepsilon_t]`` stacks lagged state deviations and unit-variance structural shocks,
- ``f_{vv} \in \mathbb{R}^{n \times n_v^2}`` and ``f_{vvv} \in \mathbb{R}^{n \times n_v^3}`` are flattened quadratic and cubic Kronecker-product policy tensors,
- ``f_{\sigma\sigma}`` shifts the stochastic steady state (precautionary savings and risk premia), ``f_{\sigma\sigma v}`` captures state-dependent risk adjustments at order 3 (including the direct impact of volatility shocks ``s_{a,t}``), and ``f_{\sigma\sigma\sigma} = 0`` under symmetric Gaussian innovations.

Direct unpruned iteration of polynomial decision rules introduces extraneous unstable fixed points. Following [kim_kim_schaumburg_sims2008](@citet) and [andreasen_etal2018](@citet), pruning decomposes state deviations into orthogonal perturbation orders driven strictly by first-order innovations ``v_t^f = [x_{t-1}^f; \varepsilon_t]``:

```math
\begin{aligned}
x_t^f &= h_x \, v_t^f \\
x_t^s &= h_x^{\text{state}} x_{t-1}^s + \tfrac{1}{2} h_{xx} (v_t^f \otimes v_t^f) + \tfrac{1}{2} h_{\sigma\sigma} \\
x_t^{rd} &= h_x^{\text{state}} x_{t-1}^{rd} + h_{xx} (v_t^f \otimes [x_{t-1}^s; 0]) + \tfrac{1}{6} h_{xxx} (v_t^f \otimes v_t^f \otimes v_t^f) + \tfrac{1}{2} h_{\sigma\sigma x} v_t^f + \tfrac{1}{6} h_{\sigma\sigma\sigma}
\end{aligned}
```

where:
- ``x_t^f``, ``x_t^s``, and ``x_t^{rd}`` are the first-, second-, and third-order pruned state components summing to ``\hat{x}_t = x_t^f + x_t^s + x_t^{rd}``,
- ``h_x^{\text{state}}`` is the ``n_x \times n_x`` state-to-state block of ``h_x``, whose spectral radius strictly below unity guarantees global stability of the entire pruned recursion,
- control deviations ``\hat{y}_t`` evaluate analogously on ``(v_t^f, x_{t-1}^s, x_{t-1}^{rd})`` so higher-order solutions reduce identically to first order on linear economies.

## Empirical Usage

### Multi-Shock Unconditional Variance Decomposition

With both productivity (`ε_a`) and fiscal demand (`ε_g`) level shocks active alongside risk aversion ``\gamma = 5.0``, `fevd(...; unconditional=true)` computes the asymptotic pruned second-order variance shares across all endogenous variables via the augmented Lyapunov recursion of [andreasen_etal2018](@citet):

```@example pert_hi
fv2 = fevd(psol2, 20; unconditional=true)
report(fv2)
```

In this three-shock economy, `ε_a` accounts for the bulk of output variance while `ε_g` drives substantial shares of consumption, investment, and hours fluctuations; pure volatility innovations `ε_s` enter multiplicatively through ``\exp(s_{a,t-1}) \varepsilon_{a,t}`` and transmit directly to macroeconomic quantities at third order via ``(h_{\sigma\sigma x}, g_{\sigma\sigma x})``.

### Generalized Impulse Responses

Under higher-order curvature and time-varying volatility, impulse responses depend on both initial conditions and shock sign or magnitude. Evaluate Monte Carlo generalized impulse responses (`irf_type=:girf`) with pruned simulation:

```@example pert_hi
girf2 = irf(psol2, 16; irf_type=:girf, n_draws=60, shock_size=2.0)
fig_girf = plot_result(girf2)
report(girf2)
```

![Higher-order generalized impulse responses](../assets/plots/dsge_girf.svg)
![Higher-order generalized impulse responses (dark)](../assets/plots/dsge_girf_dark.svg)

### Third-Order Uncertainty Shocks

Order-3 perturbation activates the cubic tensor ``(h_{xxx}, g_{xxx})`` and the state-dependent volatility shift ``(h_{\sigma\sigma x}, g_{\sigma\sigma x})``. Solve the stochastic-volatility RBC economy to third order via the generalized-Schur Kronecker-Sylvester solver (`sylvester_method=:kamenik`), then compute deterministic impulse responses initialized at the risky steady state (`from=:stochastic_ss`) so the precautionary contraction in consumption and surge in capital following a volatility shock `ε_s` appear cleanly without Monte Carlo noise:

```@example pert_hi
psol3 = perturbation_solver(fvgqru; order=3, sylvester_method=:kamenik)
pss3 = pruned_state_space(psol3)
report(pss3)

ir_sss3 = irf(psol3, 12; from=:stochastic_ss)
report(ir_sss3)
```

Pruned third-order simulations generated via `simulate(psol3, 200; antithetic=true, rng=rng)` inherit the stability of ``h_x^{\text{state}}`` and never explode even under prolonged sequences of multi-standard-deviation shocks.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `order` | `Int` | `2` (`perturbation_solver`), `1` (`solve`) | Perturbation expansion order (`1`, `2`, or `3`) |
| `method` | `Symbol` | `:gensys` (`perturbation_solver`) | First-order linear solver (`:gensys` or `:blanchard_kahn`) |
| `sylvester_method` | `Symbol` | `:auto` | Order-2/3 Kronecker-Sylvester solver: `:auto`, `:kamenik`, `:dense`, or `:gmres` |
| `sylvester_tol` | `Real` | `1e-8` | Relative residual certification gate for generalized-Schur Sylvester solves |
| `gmres_tol` | `Real` | `1e-8` | Relative residual tolerance for matrix-free GMRES fallback |
| `gmres_max_outer` | `Int` | `20` | Maximum outer GMRES restarts on the fallback path |
| `irf_type` | `Symbol` | `:analytical` | IRF mode for `PerturbationSolution`: `:analytical` (first-order), `:stochastic_ss`, or `:girf` |
| `from` | `Symbol` | `:deterministic_ss` | Initial state for `irf`: `:deterministic_ss` or `:stochastic_ss` (risky steady state) |
| `n_draws` | `Int` | `500` | Monte Carlo replications for pruned generalized impulse responses |
| `shock_size` | `Real` | `1.0` | Impulse magnitude in structural shock standard deviations (`1.0` = `1σ`) |
| `shock_draws` | `Union{Nothing,AbstractMatrix}` | `nothing` | Pre-drawn ``T \times n_\varepsilon`` innovations in **unit-variance (`1σ`) units** (`Z ~ N(0, 1)`) for `simulate`, because `psol.hx` and `psol.gx` already incorporate declared shock standard deviations ``\sigma`` |
| `unconditional` | `Bool` | `false` | Compute asymptotic pruned order-2 FEVD via augmented Lyapunov when `true` |
| `antithetic` | `Bool` | `false` | Pair shocks ``(\varepsilon, -\varepsilon)`` in `simulate` for variance reduction |
| `lags` | `Union{Integer,AbstractVector{<:Integer}}` | `1` | Autocovariance lag order(s) computed by `analytical_moments` |
| `format` | `Symbol` | `:covariance` | Output normalization in `analytical_moments` (`:covariance` or `:correlation`) |
| `n_particles` | `Int` | `1000` | Particle count for nonlinear `historical_decomposition` on `PerturbationSolution` |
| `n_back` | `Int` | `100` | Backward simulation trajectories in nonlinear particle-smoother `historical_decomposition` |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `PerturbationSolution{T}` | `order::Int`, `gx`, `hx`, `gxx`, `hxx`, `gσσ`, `hσσ`, `gxxx`, `hxxx`, `gσσx`, `hσσx`, `gσσσ`, `hσσσ`, `eta`, `steady_state`, `state_indices`, `control_indices`, `eu` | `report`, `nvars`, `nstates`, `ncontrols`, `nshocks`, `is_determined`, `is_stable`, `pruned_state_space`, `irf`, `fevd`, `simulate`, `analytical_moments`, `to_abcd` |
| `PrunedStateSpace{T}` | `order`, `nx`, `ny`, `n_eps`, `hx_state`, `eta_x`, `gx_state`, `eta_y`, `hxx`, `gxx`, `hss`, `gss`, `hxxx`, `gxxx`, `hssx`, `gssx`, `hsss`, `gsss`, `steady_state` | `report` |

## Methodology

### Nested Automatic-Differentiation Tensors

Second-order Hessians and third-order derivative tensors of the equilibrium residual map ``F(y_{t-1}, y_t, y_{t+1}, \varepsilon_t; \theta)`` are evaluated via nested `ForwardDiff` dual numbers directly over the compiled `TapeKernel`, avoiding finite-difference step-size tuning and truncation error. Nested expectation operators such as Epstein–Zin recursive preferences lifted by `ExpectationLiftPass` differentiate cleanly through auxiliary expectation states.

### Kronecker-Sylvester Reduction

Collecting quadratic (``d = 2``) and cubic (``d = 3``) equilibrium conditions yields the generalized Kronecker-Sylvester equation ``f_c X + f_f X M^{\otimes d} = -\text{RHS}_d`` [schmitt_grohe_uribe2004](@cite). Under `sylvester_method=:auto`, the solver applies the real/complex generalized-Schur triangular back-substitution algorithm of [kamenik2005](@citet), certifying the relative residual against `sylvester_tol`; if certification fails on ill-conditioned systems, it automatically falls back to dense LU (for modest ``n_v^d``) or matrix-free restarted GMRES. Variance shifts ``(h_{\sigma\sigma}, g_{\sigma\sigma})`` and state-dependent risk adjustments ``(h_{\sigma\sigma x}, g_{\sigma\sigma x})`` follow by solving linear systems of dimension ``n`` and ``n \cdot n_v`` using the shock covariance ``\Sigma_\varepsilon``.

### Error Diagnostics

- **`ArgumentError`**: raised if `order` is outside `(1, 2, 3)`, if `method` is not `:gensys` or `:blanchard_kahn`, if `irf_type` is not `:analytical`, `:stochastic_ss`, or `:girf`, or if the model lacks a computed steady state.
- **`DSGESolveError`**: raised if the underlying steady state or first-order linear equilibrium fails existence or uniqueness before higher-order tensor assembly.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [First-Order Linear Perturbation](@ref first_order_perturbation), [Recursive Preference Perturbation](@ref epstein_zin_perturbation), [State-Space Invertibility Diagnostics](@ref abcd_invertibility), [Spectral Projection Solvers](@ref spectral_projection), [Sequential Monte Carlo Estimation](@ref sequential_monte_carlo), [Structural Macroeconomics API](@ref api_structural).
