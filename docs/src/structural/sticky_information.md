# [Sticky-Information Dynamics](@id sticky_information)

In sticky-information economies, only a constant fraction ``\lambda \in (0, 1]`` of agents update their information sets each period while the remaining ``1 - \lambda`` continue to act on outdated plans [mankiw_reis2002, mankiw_reis2007](@cite). Unlike sticky-price models, sticky information produces gradual, hump-shaped inflation and output responses to monetary disturbances and generates predictable consensus forecast-error dynamics. **MacroEconometricModels.jl** declares sticky-information cohorts natively via `@information :cohort => StickyInformation(λ)` and `𝔼[expr | :cohort]` (including lagged vintages `𝔼[expr | :cohort, t - k]`), solves the exact infinite-horizon moving-average representation via Meyer-Gohde's backward Riccati recursion (`StickyInfo`), offers CSE-deduplicated finite-horizon lowering (`lower_sticky_truncation`), and provides exact frequency-domain Gaussian Whittle likelihood evaluation (`whittle_loglikelihood`).

```@setup sticky_info_doc
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(2026)
```

## Syntax

```julia
# Declarative sticky-information cohort inside @model / @block
@information :firms => StickyInformation(λ)
# Contemporaneous or lagged cohort expectation
𝔼[pi[t] + α * (y[t] - y[t - 1]) | :firms, t - 1]

# Exact infinite-horizon MA(∞) solver (Meyer-Gohde 2010)
sol = solve(econ::Economy, StickyInfo(; method=:exact_ma, max_lag=250,
                                      state_trunc=50, trunc=nothing,
                                      likelihood=:kalman, fire_method=:gensys);
            ss=nothing)
sol = solve_sticky_info(econ::Economy, solver::StickyInfo=StickyInfo(); ss=nothing)

# CSE-deduplicated finite-truncation lowering to a standard Economy (internal helper)
econ_tr = MacroEconometricModels.lower_sticky_truncation(econ::Economy; trunc=40, ss=nothing)

# Post-solution diagnostics, state-space conversion, and Whittle likelihood
ir  = irf(sol::StickyInfoSolution, horizon=40; shock_size=1.0, ci_method=:none)
fv  = fevd(sol::StickyInfoSolution, horizon=40)
sim = simulate(sol::StickyInfoSolution, T_periods; burnin=200, rng=rng, levels=true)
acv = autocovariance(sol::StickyInfoSolution; max_lag=20)
ssm = to_state_space(sol::StickyInfoSolution; state_trunc=sol.state_trunc)
ab  = to_abcd(sol::StickyInfoSolution; state_trunc=sol.state_trunc)
ll  = whittle_loglikelihood(sol::StickyInfoSolution, obs::ObservationModel,
                            data::AbstractMatrix; theta_obs=Dict{Symbol,Float64}(),
                            econ=nothing)

# Canonical sticky-information presets
e_mr02 = Presets.mankiw_reis_2002(; lambda=0.25, alpha=0.1, rho_m=0.5, sigma_m=0.01)
e_mr07 = Presets.mankiw_reis_2007(; lambda_p=0.25, lambda_w=0.25, lambda_c=0.25)
e_tr07 = Presets.trabandt_2007(; lambda_p=0.25, h=0.65)
```

## Quick Start

Solve the Mankiw–Reis (2002) Sticky-Information Phillips Curve economy using the exact Meyer-Gohde infinite-horizon MA solver and inspect cohort updating rates and implied Coibion–Gorodnichenko rigidity:

```@example sticky_info_doc
e_mr = Presets.mankiw_reis_2002(; lambda=0.25, alpha=0.10, rho_m=0.50, sigma_m=0.01)
sol_mr = solve(e_mr, StickyInfo())
report(sol_mr)
```

Compute the impulse responses of inflation and the output gap to a one-standard-deviation nominal demand growth shock:

```@example sticky_info_doc
ir_mr = irf(sol_mr, 12)
report(ir_mr)
```

## Model Specification

In the general sticky-information linear rational-expectations framework of [meyer_gohde2010](@citet), agents in cohort ``c \in \{1, \dots, C\}`` update their information sets each period with constant Poisson arrival probability ``\lambda_c \in (0, 1]``. Aggregate expectations for cohort ``c`` at vintage lag ``\ell \ge 0`` are geometrically weighted averages of past rational expectations:

```math
\mathbb{E}\!\left[x_t \mid c,\, t - \ell\right]
= \lambda_c \sum_{j=0}^{\infty} (1 - \lambda_c)^j \, \mathbb{E}_{t - \ell - j}[x_t],
```

where:
- ``\lambda_c \in (0, 1]`` is the per-period information-updating rate (mean information duration ``1 / \lambda_c`` quarters and implied Coibion–Gorodnichenko slope ``\beta_{\text{CG}} = (1 - \lambda_c) / \lambda_c`` [coibion_gorodnichenko2015](@cite)),
- ``\mathbb{E}_{t - \ell - j}[x_t]`` is the full-information rational expectation formed ``\ell + j`` periods earlier,
- ``\lambda_c = 1`` recovers standard full-information rational expectations identically.

Writing the linearized equilibrium around steady state ``\bar{y}`` in infinite-order moving-average form ``y_t - \bar{y} = \sum_{k=0}^{\infty} \Theta_k \varepsilon_{t-k}`` with ``\varepsilon_t \sim \mathcal{N}(0, I_{n_\varepsilon})``, every cohort expectation truncates past shock histories at lag ``j``:

```math
\mathbb{E}_{t - m}[y_{t + r} - \bar{y}] = \sum_{k = m + r}^{\infty} \Theta_k \, \varepsilon_{t + r - k},
\qquad
\Theta_{M + h} = G_{1,\text{FIRE}}^{h}\, \Theta_M \quad (h \ge 1),
```

where:
- ``\Theta_k \in \mathbb{R}^{n \times n_\varepsilon}`` is the date-``k`` moving-average impact matrix,
- ``G_{1,\text{FIRE}}`` is the full-information saddle-path transition matrix solved by QZ decomposition,
- ``M`` is chosen automatically so that ``(1 - \lambda_{\min})^{M + 1} < 10^{-14}``, anchoring the infinite MA tail smoothly onto the FIRE saddle path.

## Empirical Usage

### Pervasive Three-Sector Sticky Information

[`Presets.mankiw_reis_2007`](@ref) implements the three-sector pervasive sticky-information DSGE economy in which price-setting firms (`:firms`), wage-setting unions (`:unions`), and consumption-smoothing households (`:hh`) each update information at distinct frequencies. Solve with [`StickyInfo`](@ref) and inspect the forecast error variance decomposition:

```@example sticky_info_doc
e_mr07 = Presets.mankiw_reis_2007(; lambda_p=0.25, lambda_w=0.20, lambda_c=0.35)
sol_mr07 = solve(e_mr07, StickyInfo())
report(sol_mr07)
```

```@example sticky_info_doc
fv_mr07 = fevd(sol_mr07, 12)
report(fv_mr07)
```

### Sticky Information in a Habit New Keynesian Model

[`Presets.trabandt_2007`](@ref) embeds the Sticky-Information Phillips Curve inside a habit-augmented New Keynesian IS curve and inertial Taylor rule. Solve exact MA(``\infty``) dynamics (or compare against finite truncation via `StickyInfo(; method=:truncated)` / internal `MacroEconometricModels.lower_sticky_truncation`):

```@example sticky_info_doc
e_tr = Presets.trabandt_2007(; lambda_p=0.25, h=0.65)
sol_tr = solve(e_tr, StickyInfo())
report(sol_tr)
```

For Bayesian or maximum-likelihood structural estimation, pass `StickyInfo(; likelihood=:whittle)` or evaluate [`whittle_loglikelihood`](@ref) directly against observed macroeconomic time series without state-space truncation error.

## Options

### StickyInfo Solver Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:exact_ma` | Solution method: `:exact_ma` (Meyer-Gohde backward Riccati MA solver) or `:truncated` (CSE-deduplicated finite lowering). |
| `max_lag` | `Int` | `250` | Exact MA horizon ``M`` before attaching to the FIRE saddle path (auto-extended so ``(1 - \lambda_{\min})^{M+1} < 10^{-14}``). |
| `state_trunc` | `Int` | `50` | Companion MA state horizon used by `to_state_space`, `to_abcd`, and Kalman filtering. |
| `trunc` | `Union{Nothing,Int}` | `nothing` | Optional finite truncation depth ``J_{\max}`` forcing `:truncated` lowering when set. |
| `likelihood` | `Symbol` | `:kalman` | Estimation likelihood backend: `:kalman` (MA + FIRE-tail state-space filter) or `:whittle` (frequency-domain Whittle). |
| `fire_method` | `Symbol` | `:gensys` | Underlying full-information linear QZ solver (`:gensys` or `:klein`). |

### Post-Solution Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `horizon` | `Int` | `40` | Impulse-response or FEVD horizon (positional argument in `irf` and `fevd`). |
| `shock_size` | `Real` | `1.0` | Shock impulse scale in `irf` (standard deviations). |
| `burnin` | `Int` | `200` | Discarded burn-in periods in `simulate`. |
| `levels` | `Bool` | `true` | Add deterministic steady-state levels to simulated deviations. |
| `max_lag` | `Int` | `20` | Maximum autocovariance lag order in `autocovariance`. |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `StickyInfo` | `method`, `max_lag`, `state_trunc`, `trunc`, `likelihood`, `fire_method` | Passed to `solve(econ, StickyInfo(...))` or `solve_sticky_info` |
| `StickyInfoSolution{T}` | `economy`, `steady_state`, `original_steady_state`, `thetas`, `orig_indices`, `lambdas`, `fire_solution`, `max_lag`, `state_trunc`, `eu`, `varnames`, `shock_names` | `report(sol)`, `refs(sol)`, `is_determined`, `nvars`, `nshocks`, `irf`, `fevd`, `simulate`, `autocovariance`, `to_state_space`, `to_abcd`, `whittle_loglikelihood` |

## Methodology

### Meyer-Gohde Backward Riccati MA Recursion

Substituting the MA(``\infty``) expansion into the linearized sticky-information system couples ``\Theta_{k-1}``, ``\Theta_k``, and ``\Theta_{k+1}`` through cohort-specific cumulative update weights ``w_{c,k} = 1 - (1 - \lambda_c)^{k+1}`` [meyer_gohde2010](@cite). For ``k \ge M``, ``w_{c,k} \approx 1`` and the matrices satisfy the full-information saddle-path recursion ``\Theta_{k+1} = G_{1,\text{FIRE}} \Theta_k``. Sweeping backward from ``k = M`` down to ``k = 0`` eliminates the forward matrix via a sequence of ``n \times n`` linear solves, then propagates forward from ``\Theta_0`` to obtain the exact ``\{\Theta_k\}_{k=0}^M`` sequence in ``O(M n^3)`` time without enlarging the QZ state vector.

### Frequency-Domain Gaussian Whittle Likelihood

[`whittle_loglikelihood`](@ref) evaluates the exact spectral density ``f_y(\omega_j) = H(e^{-i\omega_j}) H(e^{-i\omega_j})^* + H_{\text{me}}`` across Fourier frequencies ``\omega_j = 2\pi j / T`` directly from the MA transfer function ``H(e^{-i\omega}) = \sum_{k=0}^K \Psi_k e^{-i\omega k}`` and the FFT periodogram of the demeaned observables. This avoids large companion-state Riccati iterations when ``M`` is large while agreeing closely with time-domain Kalman likelihoods as sample size grows.

### Error Diagnostics

- **`ArgumentError`**: thrown by `StickyInfo` if `method` is outside `(:exact_ma, :truncated)`, `max_lag < 10`, `state_trunc < 2`, `trunc < 1`, `likelihood` is outside `(:kalman, :whittle)`, or `fire_method` is outside `(:gensys, :klein)`.
- **`DSGESolveError`**: thrown if the underlying full-information QZ saddle path is non-existent or indeterminate (`eu != [1, 1]`).

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [General-Equilibrium Attention](@ref equilibrium_attention), [Dispersed-Information Equilibrium](@ref dispersed_information), [Linear-Quadratic-Gaussian Attention](@ref lqg_rational_inattention), [State-Space Likelihood Estimation](@ref state_space_likelihood), [Structural Macroeconomics API](@ref api_structural).
