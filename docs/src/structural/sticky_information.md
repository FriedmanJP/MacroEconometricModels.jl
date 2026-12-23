# [Sticky-Information Dynamics](@id sticky_information)

In sticky-information economies, only a constant fraction ``\lambda \in (0, 1]`` of agents update their information sets each period while the remaining ``1 - \lambda`` continue to act on outdated plans [mankiw_reis2002, mankiw_reis2007](@cite). Unlike sticky-price models, sticky information produces gradual, hump-shaped inflation and output responses to monetary disturbances and generates predictable consensus forecast-error dynamics. **MacroEconometricModels.jl** declares sticky-information cohorts natively via `@information :cohort => StickyInformation(lambda)` and `𝔼[expr | :cohort]` (including lagged vintages `𝔼[expr | :cohort, t - 1]`), solves the exact infinite-horizon moving-average representation via Meyer-Gohde's backward Riccati recursion (`StickyInfo`, `solve_sticky_info`), and evaluates frequency-domain Whittle log-likelihoods (`whittle_loglikelihood`).

## Syntax

```julia
# Declarative sticky-information cohorts inside @model / @block
econ = @model Name begin
    @parameters lambda = 0.25 alpha = 0.10 rho_m = 0.50 sigma_m = 0.01
    @variables pi, y, dm
    @shocks eps_m ~ Normal(0, sigma_m)
    @information :firms => StickyInformation(lambda)
    @equations begin
        :sipc   => (1.0 - lambda) * pi[t] = lambda * alpha * y[t] +
                   (1.0 - lambda) * 𝔼[pi[t] + alpha * (y[t] - y[t - 1]) | :firms, t - 1]
        :demand => y[t] - y[t - 1] = dm[t] - pi[t]
        :money  => dm[t] = rho_m * dm[t - 1] + eps_m[t]
    end
end

# Exact infinite-horizon MA(∞) solver (Meyer-Gohde 2010)
sol = solve(econ, StickyInfo(; method=:exact_ma, max_lag=250,
                             state_trunc=50, trunc=nothing,
                             likelihood=:kalman, fire_method=:gensys);
            ss=nothing)
sol = solve_sticky_info(econ, StickyInfo(); ss=nothing)

# Post-solution diagnostics, state-space conversion, and Whittle likelihood
ir  = irf(sol, 40; shock_size=1.0, ci_method=:none)
fv  = fevd(sol, 40)
sim = simulate(sol, 200; burnin=200, rng=rng, levels=true)
acv = autocovariance(sol; max_lag=20)
ssm = to_state_space(sol; state_trunc=sol.state_trunc)
ab  = to_abcd(sol; state_trunc=sol.state_trunc)
ll  = whittle_loglikelihood(sol, obs, data; theta_obs=Dict{Symbol,Float64}(),
                            econ=nothing)
```

Pre-packaged equivalents are also available under `Presets.mankiw_reis_2002`, `Presets.mankiw_reis_2007`, and `Presets.trabandt_2007`.

## Quick Start

Declare the Mankiw–Reis (2002) Sticky-Information Phillips Curve economy directly in `@model` using the smooth full-information-limit form (where `lambda = 1.0` collapses to the classical dichotomy), solve via `StickyInfo()`, and compute the impulse responses of inflation and the output gap to a one-standard-deviation nominal demand growth shock:

```@example sticky_info_doc
using MacroEconometricModels, DataFrames
mr02 = @model MankiwReis2002 begin
    @parameters lambda = 0.25 alpha = 0.10 rho_m = 0.50 sigma_m = 0.01
    @variables pi, y, dm
    @shocks eps_m ~ Normal(0, sigma_m)
    @information :firms => StickyInformation(lambda)
    @equations begin
        :sipc   => (1.0 - lambda) * pi[t] = lambda * alpha * y[t] +
                   (1.0 - lambda) * 𝔼[pi[t] + alpha * (y[t] - y[t - 1]) | :firms, t - 1]
        :demand => y[t] - y[t - 1] = dm[t] - pi[t]
        :money  => dm[t] = rho_m * dm[t - 1] + eps_m[t]
    end
    @steady_state begin
        pi = 0.0
        y  = 0.0
        dm = 0.0
    end
end
sol_mr = solve(mr02, StickyInfo())
report(sol_mr)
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

In [mankiw_reis2007](@citet), price-setting firms (`:firms`), wage-setting unions (`:unions`), and consumption-smoothing households (`:hh`) each update information at distinct quarterly frequencies:

```@example sticky_info_doc
mr07 = @model MankiwReis2007 begin
    @parameters begin
        lambda_p = 0.25; lambda_w = 0.20; lambda_c = 0.35
        alpha = 0.15; psi_w = 0.25; sigma_c = 1.0
        phi_pi = 1.5; phi_y = 0.25; rho_r = 0.5
        rho_a = 0.85; rho_m = 0.5; sigma_a = 0.01; sigma_m = 0.005
    end
    @variables y, c, pi, w, r_nom, a_tfp, m_shk
    @shocks begin
        eps_a ~ Normal(0, sigma_a)
        eps_m ~ Normal(0, sigma_m)
    end
    @information begin
        :firms  => StickyInformation(lambda_p)
        :unions => StickyInformation(lambda_w)
        :hh     => StickyInformation(lambda_c)
    end
    @equations begin
        :goods  => y[t] = c[t]
        :hh_is  => c[t] = 𝔼[c[t + 1] - (1.0 / sigma_c) * (r_nom[t] - pi[t + 1]) | :hh]
        :firms  => (1.0 - lambda_p) * pi[t] =
                   lambda_p * (alpha * y[t] + (w[t] - a_tfp[t])) +
                   (1.0 - lambda_p) * 𝔼[pi[t] + alpha * (y[t] - y[t - 1]) +
                       (w[t] - w[t - 1]) - (a_tfp[t] - a_tfp[t - 1]) | :firms, t - 1]
        :unions => w[t] = 𝔼[psi_w * y[t] + (1.0 - psi_w) * a_tfp[t] | :unions]
        :taylor => r_nom[t] = rho_r * r_nom[t - 1] +
                   (1.0 - rho_r) * (phi_pi * pi[t] + phi_y * y[t]) + m_shk[t]
        :tfp    => a_tfp[t] = rho_a * a_tfp[t - 1] + eps_a[t]
        :mp     => m_shk[t] = rho_m * m_shk[t - 1] + eps_m[t]
    end
    @steady_state begin
        y = 0.0; c = 0.0; pi = 0.0; w = 0.0; r_nom = 0.0; a_tfp = 0.0; m_shk = 0.0
    end
end
sol_mr07 = solve(mr07, StickyInfo())
report(sol_mr07)
fv_mr07 = fevd(sol_mr07, 12)
report(fv_mr07)
```

### Habit New Keynesian Sticky-Information Model

[trabandt2007](@citet) embeds the Sticky-Information Phillips Curve inside a habit-augmented New Keynesian IS curve and inertial Taylor rule, capturing both internal consumption persistence and sluggish inflation adjustment:

```@example sticky_info_doc
tr07 = @model Trabandt2007 begin
    @parameters begin
        lambda_p = 0.25; alpha = 0.15; sigma = 1.0; h = 0.65
        phi_pi = 1.5; phi_y = 0.125; rho_i = 0.7
        rho_a = 0.9; rho_m = 0.5; sigma_a = 0.01; sigma_m = 0.0025
    end
    @variables y, pi, i_nom, a_tfp, m_pol
    @shocks begin
        eps_a ~ Normal(0, sigma_a)
        eps_m ~ Normal(0, sigma_m)
    end
    @information :firms => StickyInformation(lambda_p)
    @equations begin
        :is_curve => y[t] = (h / (1.0 + h)) * y[t - 1] + (1.0 / (1.0 + h)) * y[t + 1] -
                     ((1.0 - h) / ((1.0 + h) * sigma)) * (i_nom[t] - pi[t + 1]) +
                     (1.0 - rho_a) * a_tfp[t]
        :sipc     => (1.0 - lambda_p) * pi[t] = lambda_p * alpha * y[t] +
                     (1.0 - lambda_p) * 𝔼[pi[t] + alpha * (y[t] - y[t - 1]) | :firms, t - 1]
        :taylor   => i_nom[t] = rho_i * i_nom[t - 1] +
                     (1.0 - rho_i) * (phi_pi * pi[t] + phi_y * y[t]) + m_pol[t]
        :tfp      => a_tfp[t] = rho_a * a_tfp[t - 1] + eps_a[t]
        :mp       => m_pol[t] = rho_m * m_pol[t - 1] + eps_m[t]
    end
    @steady_state begin
        y = 0.0; pi = 0.0; i_nom = 0.0; a_tfp = 0.0; m_pol = 0.0
    end
end
sol_tr = solve(tr07, StickyInfo())
report(sol_tr)
```

### Frequency-Domain Whittle Evaluation on US Data

[`whittle_loglikelihood`](@ref) evaluates the exact spectral log-likelihood of a `StickyInfoSolution` against observed macroeconomic time series without companion-matrix state-space truncation. Below we evaluate the Trabandt (2007) economy on demeaned quarterly US real GDP growth (`GDPC1`) and GDP deflator inflation (`GDPCTPI`) over 1984Q1–2019Q4 from `load_example(:fred_qd)` [mccracken_ng2020](@cite) and compare quarterly stickiness (`lambda_p = 0.25`) against rapid updating (`lambda_p = 0.75`):

```@example sticky_info_doc
fq = load_example(:fred_qd)
us_sub = fq["1983Q4" => "2019Q4", ["GDPC1", "GDPCTPI"]]
us_g = compute_growth(us_sub; kind=:log, scale=1.0, drop_na=true)
us_dm, _ = demean_data(us_g)
Y_us = permutedims(to_matrix(us_dm))
obs_si = ObservationModel([:y, :pi]; measurement_error=[0.001, 0.001])

tr07_fast = @model Trabandt2007Fast begin
    @parameters begin
        lambda_p = 0.75; alpha = 0.15; sigma = 1.0; h = 0.65
        phi_pi = 1.5; phi_y = 0.125; rho_i = 0.7
        rho_a = 0.9; rho_m = 0.5; sigma_a = 0.01; sigma_m = 0.0025
    end
    @variables y, pi, i_nom, a_tfp, m_pol
    @shocks begin
        eps_a ~ Normal(0, sigma_a)
        eps_m ~ Normal(0, sigma_m)
    end
    @information :firms => StickyInformation(lambda_p)
    @equations begin
        :is_curve => y[t] = (h / (1.0 + h)) * y[t - 1] + (1.0 / (1.0 + h)) * y[t + 1] -
                     ((1.0 - h) / ((1.0 + h) * sigma)) * (i_nom[t] - pi[t + 1]) +
                     (1.0 - rho_a) * a_tfp[t]
        :sipc     => (1.0 - lambda_p) * pi[t] = lambda_p * alpha * y[t] +
                     (1.0 - lambda_p) * 𝔼[pi[t] + alpha * (y[t] - y[t - 1]) | :firms, t - 1]
        :taylor   => i_nom[t] = rho_i * i_nom[t - 1] +
                     (1.0 - rho_i) * (phi_pi * pi[t] + phi_y * y[t]) + m_pol[t]
        :tfp      => a_tfp[t] = rho_a * a_tfp[t - 1] + eps_a[t]
        :mp       => m_pol[t] = rho_m * m_pol[t - 1] + eps_m[t]
    end
    @steady_state begin
        y = 0.0; pi = 0.0; i_nom = 0.0; a_tfp = 0.0; m_pol = 0.0
    end
end
sol_tr_fast = solve(tr07_fast, StickyInfo())
ll_slow = whittle_loglikelihood(sol_tr, obs_si, Y_us)
ll_fast = whittle_loglikelihood(sol_tr_fast, obs_si, Y_us)
ll_tbl = DataFrame(
    model = ["Sticky (lambda_p = 0.25)", "Fast (lambda_p = 0.75)", "Difference (slow - fast)"],
    whittle_loglik = [ll_slow, ll_fast, ll_slow - ll_fast],
)
report(ll_tbl)
```

The spectral log-likelihood table `ll_tbl` contrasts the empirical fit of slower quarterly information updating (`lambda_p = 0.25`) against rapid updating (`lambda_p = 0.75`) directly inside a partitioned likelihood pipeline that skips steady-state solves whenever only ``\lambda_p`` varies.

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
