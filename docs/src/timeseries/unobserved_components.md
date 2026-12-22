# [Unobserved Components Models](@id unobserved_components)

Linear-Gaussian unobserved components and state-space models decompose observed macroeconomic series into latent trends, drifting slopes, cycles, and time-varying regression parameters via exact Kalman filtering and Rauch-Tung-Striebel smoothing. This page documents general [`StateSpaceModel`](@ref) specifications, maximum likelihood estimation ([`estimate_statespace`](@ref)), canonical structural wrappers ([`estimate_local_level`](@ref), [`estimate_local_linear_trend`](@ref), [`estimate_tvp_reg`](@ref)), asymptotic Riccati analysis ([`steady_state_kalman`](@ref)), and multi-step forecasting ([`forecast`](@ref)).

```@setup uc_ssm
using MacroEconometricModels, Dates, Statistics

# Annual Nile river flow at Aswan (Durbin-Koopman canonical local-level benchmark)
y_nile = vec(to_matrix(load_example(:nile)))

# Quarterly US real GDP (100 × log GDPC1, FRED-QD) for local linear trend extraction
qd = load_example(:fred_qd)
y_gdp = 100.0 .* log.(filter(isfinite, qd[:, "GDPC1"]))

# Quarterly US BEA not-seasonally-adjusted real GDP (2002Q1-2025Q4, 96 quarters)
nsa_q = load_example(:us_nsa_q)
y_nsa_q = TimeSeriesData(100.0 .* log.(nsa_q[:, "ND000334Q"]);
                         varname="log_gdp_nsa", frequency=Quarterly,
                         dates=dates(nsa_q))

# US quarterly Phillips curve (McKay-Wolf 2023 appendix, 1969Q1-2015Q3, 187 quarters)
mp_pc = dropna(load_example(:mp_shocks)[:, ["ygap", "infl"]])
pc_dates = collect(Date(1969, 1, 1):Month(3):Date(2015, 7, 1))
y_infl_ts = TimeSeriesData(mp_pc[:, "infl"]; varname="infl",
                           frequency=Quarterly, dates=pc_dates)
X_ygap = to_matrix(mp_pc[:, ["ygap"]])
```

## Syntax

```julia
# General linear-Gaussian state-space model (fixed or parametric builder)
ss_fixed = StateSpaceModel(Z, H, T_mat, Q; d=nothing, c=nothing, R=nothing, G=nothing,
                           a1=nothing, P1=nothing, init_mode=:kappa, kappa=1e6)
ss_param = StateSpaceModel(build, θ0; init_mode=:kappa, kappa=1e6, param_names=nothing)

# Filtering/smoothing a fixed specification or estimating hyper-parameters by MLE
ss_fit   = estimate_statespace(y, ss_fixed)
ss_mle   = estimate_statespace(y, build, θ0; init_mode=:kappa, kappa=1e6,
                               param_names=nothing, theta_transform=identity,
                               display_names=nothing, max_iter=1000, tol=nothing)

# Canonical unobserved-components wrappers
ss_ll    = estimate_local_level(y; init_mode=:kappa, kappa=1e6)
ss_llt   = estimate_local_linear_trend(y; init_mode=:kappa, kappa=1e6)
ss_bsm   = estimate_basic_structural(y; s=nothing, seasonal=:dummy,
                                     init_mode=:kappa, kappa=1e6,
                                     max_iter=1000, tol=nothing)
ss_tvp   = estimate_tvp_reg(y, X; include_intercept=true, init_mode=:kappa,
                            kappa=1e6, max_iter=1000, tol=default_abstol(Float64))

# Steady-state Riccati gain and multi-step forecasting
ssk      = steady_state_kalman(ss_ll)
fc       = forecast(ss_ll, h; conf_level=DEFAULT_CI_MACRO)
```

## Quick Start

Estimate the textbook Durbin-Koopman local-level model on the annual Nile river flow series (`load_example(:nile)`) and inspect the maximum likelihood variance estimates and standardized residual diagnostics:

```@example uc_ssm
ss_nile = estimate_local_level(y_nile)
report(ss_nile)
```

Generate a six-year-ahead forecast with analytical state-space uncertainty bands:

```@example uc_ssm
fc_nile = forecast(ss_nile, 6)
report(fc_nile)
```

## Model Specification

The general linear-Gaussian state-space representation [harvey1989](@cite), [durbin_koopman2012](@cite) links a possibly multivariate observation vector ``y_t \in \mathbb{R}^{n_{\text{obs}}}`` (permitting arbitrary `NaN` missing entries) to an unobserved state vector ``\alpha_t \in \mathbb{R}^{n_{\text{state}}}``:

```math
y_t = Z \alpha_t + d + \varepsilon_t, \quad \varepsilon_t \sim \mathcal{N}(0, H); \qquad \alpha_{t+1} = T \alpha_t + c + R \eta_t, \quad \eta_t \sim \mathcal{N}(0, Q)
```

where:
- ``Z`` (`n_obs × n_state`) is the observation loading matrix and ``d`` (`n_obs`) is the observation intercept
- ``T`` (`n_state × n_state`, stored as `Tt`) is the state transition matrix, ``c`` (`n_state`) is the state drift, and ``R`` (`n_state × r`) maps ``r`` state disturbances ``\eta_t`` into the state equation
- ``H`` (`n_obs × n_obs`) and ``Q`` (`r × r`) are symmetric positive semidefinite innovation covariances, with optional state-observation cross-covariance ``G = \operatorname{Cov}(\eta_t, \varepsilon_t)`` (`r × n_obs`)
- Initial state beliefs ``\alpha_1 \sim \mathcal{N}(a_1, P_1)`` are set via `init_mode` (`:kappa` diffuse prior ``\kappa I``, `:diffuse` Lyapunov on stationary subspace plus ``\kappa`` on unit roots, `:stationary` discrete Lyapunov solution, or `:explicit` user-supplied `(a1, P1)`)

Canonical structural wrappers specialize this representation directly:

```math
\text{Local Level:} \quad y_t = \mu_t + \varepsilon_t, \quad \mu_{t+1} = \mu_t + \eta_t; \qquad \text{Local Linear Trend:} \quad \mu_{t+1} = \mu_t + \nu_t + \xi_t, \quad \nu_{t+1} = \nu_t + \zeta_t
```

where:
- ``\mu_t`` is the stochastic level, ``\nu_t`` is the time-varying trend growth slope, and ``(\varepsilon_t, \eta_t, \xi_t, \zeta_t)`` are mutually independent Gaussian shocks whose variances are estimated by prediction-error maximum likelihood
- [`estimate_tvp_reg`](@ref) treats ``\beta_t`` as a vector random walk ``\beta_{t+1} = \beta_t + \eta_t`` with time-varying observation loading ``Z_t = x_t'``

## Empirical Usage

### Local Linear Trend on Quarterly Real GDP

Fitting [`estimate_local_linear_trend`](@ref) to quarterly US real GDP (`100 * log(GDPC1)` from `:fred_qd` [mccracken_ng2020](@cite)) extracts both a smooth stochastic level and a time-varying trend growth rate ``\nu_t`` tracking the post-1970s and post-2000s productivity slowdowns:

```@example uc_ssm
ss_gdp = estimate_local_linear_trend(y_gdp)
report(ss_gdp)
```

### Basic Structural Model on Not-Seasonally-Adjusted GDP

Passing quarterly BEA not-seasonally-adjusted real GDP (`ND000334Q` from `:us_nsa_q` [census_bea_nsa](@cite)) as a `TimeSeriesData` container allows [`estimate_basic_structural`](@ref) to infer seasonal period `s = 4` automatically and jointly estimate irregular, level, slope, and seasonal state-innovation variances:

```@example uc_ssm
ss_bsm = estimate_basic_structural(y_nsa_q)
report(ss_bsm)
```

### Custom Parametric State-Space Builder

Passing a builder function `θ -> (Z=..., H=..., T=..., Q=...)` to [`estimate_statespace`](@ref) lets users estimate arbitrary structural specifications while applying `theta_transform` (such as `exp` for unconstrained log-variances) to present natural-scale estimates in `report`:

```@example uc_ssm
function build_ar_noise(θ)
    Z = ones(1, 1)
    H = fill(exp(θ[1]), 1, 1)
    T_mat = fill(0.98 * tanh(θ[2]), 1, 1)
    Q = fill(exp(θ[3]), 1, 1)
    return (Z=Z, H=H, T=T_mat, Q=Q)
end

y_nile_dm = y_nile .- mean(y_nile)
ss_custom = estimate_statespace(y_nile_dm, build_ar_noise, [log(12000.0), atanh(0.80 / 0.98), log(2000.0)];
                                init_mode=:stationary,
                                theta_transform=θ -> [exp(θ[1]), 0.98 * tanh(θ[2]), exp(θ[3])],
                                display_names=["σ²_ε", "φ_state", "σ²_η"])
report(ss_custom)
```

### Time-Varying US Phillips Curve

[`estimate_tvp_reg`](@ref) estimates observation noise ``\sigma_\varepsilon^2`` and diagonal state-innovation variances for every drifting regression coefficient by MLE and stores the full smoothed coefficient path in `smoothed_state`. Fitting quarterly US GDP-deflator inflation (`infl`) on the output gap (`ygap`) from `:mp_shocks` [mckay_wolf2023](@cite) tracks both the drifting inflation anchor (``\alpha_t``) and the flattening Phillips-curve slope (``\beta_t``) over 1969Q1–2015Q3:

```@example uc_ssm
ss_tvp = estimate_tvp_reg(y_infl_ts, X_ygap; tol=1e-4)
report(ss_tvp)
```

### Steady-State Kalman Gain

On any time-invariant fitted [`StateSpaceModel`](@ref), [`steady_state_kalman`](@ref) solves the discrete algebraic Riccati equation for the asymptotic prediction covariance, steady-state Kalman gain, and closed-loop filter eigenvalues:

```@example uc_ssm
ssk_nile = steady_state_kalman(ss_nile)
report(ssk_nile)
```

On the Nile series, `estimate_local_level` recovers the textbook [durbin_koopman2012](@cite) variances ``\hat{\sigma}_\varepsilon^2 \approx 15099`` and ``\hat{\sigma}_\eta^2 \approx 1469``, and `steady_state_kalman` delivers the exact steady-state weight placed on new flow innovations.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `d` / `c` | `Union{Nothing,AbstractVector}` | `nothing` | Observation intercept ``d`` and state drift ``c`` (default to zero vectors) |
| `R` | `Union{Nothing,AbstractMatrix}` | `nothing` | State-noise loading matrix ``R`` (`n_state × r`; defaults to identity) |
| `G` | `Union{Nothing,AbstractMatrix}` | `nothing` | State-observation shock cross-covariance ``\operatorname{Cov}(\eta_t, \varepsilon_t)`` (`r × n_obs`) |
| `a1` / `P1` | `Union{Nothing,AbstractVecOrMat}` | `nothing` | Explicit initial state mean and covariance (must be provided together; sets `init_mode=:explicit`) |
| `init_mode` | `Symbol` | `:kappa` | Initial covariance rule: `:kappa`, `:diffuse`, `:stationary`, or `:explicit` |
| `kappa` | `Real` | `1e6` | Diffuse prior variance scale when `init_mode ∈ (:kappa, :diffuse)` |
| `param_names` | `Union{Nothing,AbstractVector}` | `nothing` | Labels for unconstrained hyper-parameters ``\theta`` in parametric `StateSpaceModel` |
| `theta_transform` | `Function` | `identity` | Post-MLE map transforming ``\hat{\theta}`` for storage and display in `report` |
| `display_names` | `Union{Nothing,AbstractVector}` | `nothing` | Optional labels overriding `param_names` in `report` |
| `s` | `Union{Nothing,Int}` | `nothing` | Seasonal period in `estimate_basic_structural` (`nothing` infers `4`/`12` from `TimeSeriesData`) |
| `seasonal` | `Symbol` | `:dummy` | Seasonal state representation in `estimate_basic_structural`: `:dummy` or `:trigonometric` |
| `include_intercept` | `Bool` | `true` | Prepend a time-varying intercept column to `X` in `estimate_tvp_reg` |
| `max_iter` | `Int` | `1000` | Maximum L-BFGS iterations in `estimate_statespace`, `estimate_basic_structural`, and `estimate_tvp_reg` |
| `tol` | `Union{Nothing,Real}` | `nothing` (`default_abstol(Float64)` in `estimate_tvp_reg`) | Gradient convergence tolerance for L-BFGS MLE |
| `conf_level` | `Real` | `DEFAULT_CI_MACRO` (`0.68`) | Prediction-interval coverage probability in `(0, 1)` for `forecast` |

## Stored Results

`StateSpaceModel` subtypes [`AbstractStateSpaceModel`](@ref) and implements `StatsAPI` (`loglikelihood`, `nobs`, `coef`, `coefnames`, `dof`, `aic`, `bic`, `residuals`, `fitted`, `predict`, `isfitted`), [`forecast`](@ref), [`steady_state_kalman`](@ref), and [`report`](@ref).

| Type | Fields | Accessors |
|---|---|---|
| [`StateSpaceModel`](@ref)`{T}` | `Z`, `H`, `Tt`, `Q`, `d`, `c`, `R`, `G`, `a1`, `P1`, `init_mode`, `y`, `filtered_state`, `filtered_cov`, `smoothed_state`, `smoothed_cov`, `innovations`, `std_residuals`, `loglik`, `theta`, `param_names`, `builder`, `converged`, `method`, `n_obs`, `n_state`, `T_obs` | `StatsAPI`, `forecast`, `steady_state_kalman`, `report` |
| [`StateSpaceForecast`](@ref)`{T}` | `mean::Matrix{T}`, `se::Matrix{T}`, `ci_lower::Matrix{T}`, `ci_upper::Matrix{T}`, `state::Matrix{T}`, `state_cov::Array{T,3}`, `obs_cov::Array{T,3}`, `horizon::Int`, `conf_level::T` | `point_forecast`, `uncertainty_bounds`, `report`, `plot_result` |
| [`SteadyStateKalman`](@ref)`{T}` | `P_pred`, `P_filt`, `K_gain`, `F_innov`, `closed_loop_eigs` | `report` |

## Methodology

### Joseph-Form Filtering Engine

Every state-space entry point delegates to one consolidated Joseph-form Kalman filter and Rauch-Tung-Striebel backward smoother [durbin_koopman2012](@cite), [hamilton1994](@cite). Updating the filtered covariance in stabilized Joseph form ``P_{t|t} = (I - K_t Z) P_{t|t-1}(I - K_t Z)' + K_t H K_t'`` preserves symmetry and positive semidefiniteness even under diffuse ``\kappa = 10^6`` initialization or near-zero measurement variance. Missing entries (`NaN`) in univariate or multivariate `y` automatically restrict the observation update to the observed subset of coordinates at date ``t`` while propagating full state forecasts smoothly across gaps.

### Prediction-Error Maximum Likelihood

Parametric models maximize the Gaussian prediction-error log-likelihood ``\ell(\theta) = -\frac{1}{2}\sum_{t} \bigl(n_t \ln(2\pi) + \ln |F_t| + v_t' F_t^{-1} v_t\bigr)`` via L-BFGS, omitting diffuse burn-in terms consistently across candidate parameter vectors. [`steady_state_kalman`](@ref) delegates directly to the discrete algebraic Riccati solver on ``(T, RQR', Z, H, G)`` (see [Linear Algebra Kernels](@ref linear_kalman_kernels)).

### Error Diagnostics

- `ArgumentError`: thrown for incompatible `(Z, H, T_mat, Q, d, c, R, G)` matrix dimensions, providing only one of `a1` or `P1`, invalid `init_mode`, `kappa <= 0`, calling `forecast` or `steady_state_kalman` on an unfitted `StateSpaceModel`, or `h < 1`.
- `ConvergenceError`: thrown by [`steady_state_kalman`](@ref) if the discrete algebraic Riccati equation fails to converge (for example on an undetectable system).

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Beveridge-Nelson Decomposition](@ref beveridge_nelson), [ARIMA Models](@ref arima), [Linear Algebra Kernels](@ref linear_kalman_kernels), [State-Space Likelihood Estimation](@ref state_space_likelihood), [Univariate Time Series API](@ref api_timeseries).
