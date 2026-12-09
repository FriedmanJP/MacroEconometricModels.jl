# [ARIMA & Structural State-Space Models](@id arima_statespace)

Univariate Box–Jenkins models and linear-Gaussian structural state-space models forecast single series, quantify short- and long-memory persistence, and extract unobserved trend, slope, and time-varying regression components via exact Kalman filtering and smoothing. This page covers AR, MA, ARMA, ARIMA, seasonal SARIMA, and fractionally integrated ARFIMA estimation ([`estimate_ar`](@ref), [`estimate_ma`](@ref), [`estimate_arma`](@ref), [`estimate_arima`](@ref), [`estimate_sarima`](@ref), [`estimate_arfima`](@ref)), semiparametric long-memory tests ([`test_gph`](@ref), [`test_local_whittle`](@ref)), automatic order selection ([`select_arima_order`](@ref), [`auto_arima`](@ref), [`auto_sarima`](@ref), [`ic_table`](@ref)), general and canonical structural state-space models ([`StateSpaceModel`](@ref), [`estimate_statespace`](@ref), [`estimate_local_level`](@ref), [`estimate_local_linear_trend`](@ref), [`estimate_tvp_reg`](@ref), [`steady_state_kalman`](@ref)), and unified multi-step [`forecast`](@ref).

```@setup arima_ssm
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(2026)

# Monthly U.S. CPI log-differences (compact 180-month window) and annual Nile flow
fred_m = load_example(:fred_md)
y_cpi  = filter(isfinite, diff(log.(fred_m[:, "CPIAUCSL"])))[end-179:end]
y_nile = vec(to_matrix(load_example(:nile)))

# Quarterly synthetic seasonal AR(1)(1)₄ series and TVP regression benchmark
y_seas = dgp_arima(rng; phi=[0.4], Phi=[0.5], s=4, sigma=0.5, T=120).y
T_tvp  = 80
x_tvp  = randn(rng, T_tvp, 1)
beta_t = cumsum(0.05 .* randn(rng, T_tvp)) .+ 1.0
y_tvp  = 0.5 .+ beta_t .* x_tvp[:, 1] .+ 0.3 .* randn(rng, T_tvp)
```

## Syntax

```julia
# Box–Jenkins AR / MA / ARMA / ARIMA / SARIMA & ARFIMA estimators
m_ar     = estimate_ar(y, p; method=:ols, include_intercept=true, max_iter=500, dates=nothing)
m_ma     = estimate_ma(y, q; method=:css_mle, include_intercept=true, max_iter=500, dates=nothing)
m_arma   = estimate_arma(y, p, q; method=:css_mle, include_intercept=true, max_iter=500, dates=nothing)
m_arima  = estimate_arima(y, p, d, q; method=:css_mle, include_intercept=true, max_iter=500, dates=nothing)
m_sarima = estimate_sarima(y, p, d, q, P, D, Q, s; method=:css_mle, include_intercept=true, max_iter=500, dates=nothing)
m_arfima = estimate_arfima(y, p, q; method=:css, d0=nothing, trunc_lag=200, max_iter=500, dates=nothing)

# Semiparametric long-memory tests & automatic order selection
r_gph = test_gph(y; m=:default, trim=0)
r_lw  = test_local_whittle(y; m=:default, max_iter=1000)
sel   = select_arima_order(y, max_p, max_q; criterion=:bic, d=0, method=:css_mle, include_intercept=true)
m_aut = auto_arima(y; max_p=5, max_q=5, max_d=2, criterion=:bic, method=:css_mle, include_intercept=true, stepwise=true)
m_sau = auto_sarima(y, s; d=nothing, D=nothing, max_p=2, max_q=2, max_P=1, max_Q=1, criterion=:aic, method=:css_mle, include_intercept=true, dates=nothing)
tbl   = ic_table(sel; criterion=:bic)

# Structural state-space specifications, MLE, Kalman filter/smoother & steady-state Riccati
ss_spec = StateSpaceModel(Z, H, T_mat, Q; d=nothing, c=nothing, R=nothing, G=nothing,
                          a1=nothing, P1=nothing, init_mode=:kappa, kappa=1e6)
ss_par  = StateSpaceModel(build, θ0; init_mode=:kappa, kappa=1e6, param_names=nothing)
ss_fit  = estimate_statespace(y, ss_spec)
ss_mle  = estimate_statespace(y, build, θ0; init_mode=:kappa, kappa=1e6, param_names=nothing,
                              theta_transform=identity, display_names=nothing, max_iter=1000, tol=nothing)
ss_ll   = estimate_local_level(y; init_mode=:kappa, kappa=1e6)
ss_llt  = estimate_local_linear_trend(y; init_mode=:kappa, kappa=1e6)
ss_tvp  = estimate_tvp_reg(y, X; include_intercept=true, init_mode=:kappa, kappa=1e6, max_iter=1000, tol=default_abstol(Float64))
ssk     = steady_state_kalman(ss_fit)

# Unified multi-step forecasting (ARIMA family and StateSpaceModel)
fc = forecast(model, h; conf_level=DEFAULT_CI_MACRO)   # ARFIMAModel also accepts trunc_lag=200
```

## Quick Start

Estimate an `ARMA(1,1)` model on monthly CPI inflation and inspect its parameter table and 6-step forecast:

```@example arima_ssm
m_arma = estimate_arma(y_cpi, 1, 1)
report(m_arma)
```

Select an ARMA order over a compact ``(p, q)`` grid by BIC and inspect the best-fitting model:

```@example arima_ssm
sel_cpi = select_arima_order(y_cpi, 2, 1; criterion=:bic, method=:css)
report(sel_cpi)
```

Fit the canonical Durbin–Koopman local-level structural state-space model on the annual Nile river flow series and generate a 5-year forecast:

```@example arima_ssm
ss_nile = estimate_local_level(y_nile)
fc_nile = forecast(ss_nile, 5)
report(fc_nile)
```

## Specification & Usage

### AR, MA, ARMA & ARIMA Models

An ``\operatorname{ARIMA}(p, d, q)`` process models the ``d``-times differenced series ``w_t = (1 - L)^d y_t`` as a stationary, invertible ``\operatorname{ARMA}(p, q)`` process [box_jenkins1970](@cite), [hamilton1994](@cite):

```math
\phi(L)(1 - L)^d y_t = c + \theta(L)\varepsilon_t, \qquad \varepsilon_t \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma^2)
```

where:
- ``\phi(L) = 1 - \phi_1 L - \cdots - \phi_p L^p`` is the autoregressive lag polynomial (all companion eigenvalues strictly inside the unit circle for stationarity)
- ``\theta(L) = 1 + \theta_1 L + \cdots + \theta_q L^q`` is the moving-average polynomial (all companion eigenvalues strictly inside the unit circle for invertibility)
- ``c`` is the intercept on the differenced series (equal to ``\mu(1 - \sum_{i=1}^p \phi_i)`` for process mean ``\mu``) and ``\sigma^2`` is the innovation variance

[`estimate_ar`](@ref) defaults to closed-form OLS (`method=:ols`, with `:mle` optional), whereas [`estimate_ma`](@ref), [`estimate_arma`](@ref), and [`estimate_arima`](@ref) default to `method=:css_mle`—initializing from conditional sum of squares (CSS) and refining by exact Gaussian Kalman maximum likelihood. Calling [`forecast`](@ref) projects point forecasts and computes prediction intervals from the ``\psi``-weights of the full non-differenced operator ``\phi^*(L) = \phi(L)(1 - L)^d``.

```@example arima_ssm
m_ar    = estimate_ar(y_cpi, 2)
m_arima = estimate_arima(y_cpi, 1, 1, 0)
fc_ar   = forecast(m_ar, 6)
fc_ari  = forecast(m_arima, 6)
(ar_bic = round(bic(m_ar); digits=2),
 arma_bic = round(bic(m_arma); digits=2),
 arima_bic = round(bic(m_arima); digits=2),
 fc_ar_1 = round(fc_ar.forecast[1]; digits=5),
 fc_ari_se6 = round(fc_ari.se[6]; digits=5))
```

Notice that the stationary `AR(2)` and `ARMA(1,1)` forecasts revert toward the sample mean of inflation with bounded forecast standard errors, while the integrated `ARIMA(1,1,0)` intervals widen monotonically with the horizon.

![AR(2) multi-step forecast with prediction intervals](assets/plots/forecast_ar.svg)
![AR(2) multi-step forecast with prediction intervals (dark)](assets/plots/forecast_ar_dark.svg)

![ARMA(2,1) multi-step forecast with prediction intervals](assets/plots/forecast_arma.svg)
![ARMA(2,1) multi-step forecast with prediction intervals (dark)](assets/plots/forecast_arma_dark.svg)

![ARIMA(1,1,0) integrated multi-step forecast with prediction intervals](assets/plots/forecast_arima.svg)
![ARIMA(1,1,0) integrated multi-step forecast with prediction intervals (dark)](assets/plots/forecast_arima_dark.svg)

### Seasonal ARIMA (SARIMA) & Automatic Selection

Multiplicative seasonal models ``\operatorname{SARIMA}(p, d, q)(P, D, Q)_s`` capture recurring within-year dynamics at period ``s`` (`4` quarterly, `12` monthly) [box_jenkins1970](@cite):

```math
\Phi_P(L^s)\,\phi_p(L)\,(1 - L)^d (1 - L^s)^D y_t = c + \Theta_Q(L^s)\,\theta_q(L)\,\varepsilon_t
```

where:
- ``\Phi_P(L^s) = 1 - \Phi_1 L^s - \cdots - \Phi_P L^{Ps}`` and ``\Theta_Q(L^s) = 1 + \Theta_1 L^s + \cdots + \Theta_Q L^{Qs}`` are the seasonal AR and MA polynomials
- ``(1 - L)^d (1 - L^s)^D`` applies ``d`` regular and ``D`` seasonal differences prior to expanding the multiplicative factors into a single ARMA evaluated by the Kalman likelihood

[`auto_arima`](@ref) selects ``d`` via iterated ADF unit-root testing [dickey_fuller1979](@cite) and searches ``(p, q)`` via Hyndman–Khandakar stepwise neighborhood exploration (`stepwise=true`) [hyndman_khandakar2008](@cite) or exhaustive grid search (`stepwise=false`). [`auto_sarima`](@ref) determines ``D \in \{0, 1\}`` using the HEGY seasonal unit-root test [hegy1990](@cite), [beaulieu_miron1993](@cite), selects ``d \in \{0, 1\}`` via KPSS [kpss1992](@cite), screens candidate ``(p, q, P, Q)`` orders under `:css`, and refits the winner with `method`.

```@example arima_ssm
m_sar = estimate_sarima(y_seas, 1, 0, 0, 1, 0, 0, 4)
m_auto = auto_arima(y_cpi; max_p=2, max_q=1, max_d=1, criterion=:bic, method=:css)
(sar_phi = round.(m_sar.phi; digits=3),
 sar_Phi = round.(m_sar.Phi; digits=3),
 auto_orders = (ar_order(m_auto), diff_order(m_auto), ma_order(m_auto)),
 sar_fc1 = round(forecast(m_sar, 4).forecast[1]; digits=3))
```

`estimate_sarima` recovers both the non-seasonal ``\phi_1 \approx 0.4`` and seasonal ``\Phi_1 \approx 0.5`` dynamics cleanly while storing both seasonal factors (`phi`, `Phi`, `theta`, `Theta`) and expanded polynomials (`phi_expanded`, `theta_expanded`).

### Long-Memory Fractional Integration: ARFIMA, GPH & Local Whittle

When autocorrelations decay hyperbolically rather than exponentially, [`estimate_arfima`](@ref) estimates a continuous fractional integration order ``d \in (-0.5, 0.5)`` jointly with short-memory ARMA terms [hosking1981](@cite), [sowell1992](@cite):

```math
\phi(L)(1 - L)^d (y_t - \mu) = \theta(L)\varepsilon_t, \qquad (1 - L)^d = \sum_{k=0}^{\infty} \pi_k L^k, \qquad \pi_k = \pi_{k-1}\frac{k - 1 - d}{k}
```

where:
- ``d \in (0, 0.5)`` implies stationary long memory (positive hyperbolic ACF decay), ``d = 0`` reduces to short-memory ARMA, and ``d \in (-0.5, 0)`` implies antipersistence
- `method=:css` filters ``y_t`` by ``(1-L)^d`` and minimizes conditional sum of squares, whereas `method=:mle` evaluates exact Gaussian likelihood via Durbin–Levinson over Sowell/Hosking autocovariances

Semiparametric pre-tests estimate ``d`` near frequency zero without specifying ``(p, q)``: [`test_gph`](@ref) runs the Geweke–Porter-Hudak log-periodogram regression [geweke_porter_hudak1983](@cite), and [`test_local_whittle`](@ref) minimizes Robinson's local Whittle objective [robinson1995](@cite).

```@example arima_ssm
y_nile_std = (y_nile .- mean(y_nile)) ./ std(y_nile)
r_gph = test_gph(y_nile_std)
r_lw  = test_local_whittle(y_nile_std)
m_arf = estimate_arfima(y_nile_std, 0, 0; method=:mle)
report(m_arf)
```

```@example arima_ssm
(gph_d = round(r_gph.d; digits=3), gph_p = round(r_gph.pval; digits=4),
 lw_d = round(r_lw.d; digits=3),   lw_p = round(r_lw.pval; digits=4),
 arfima_d = round(m_arf.d; digits=3), arfima_dse = round(m_arf.d_se; digits=3))
```

On the Nile flow series, exact-ML ARFIMA(0, ``d``, 0) (which centers ``y_t - \mu`` jointly via Durbin–Levinson; when using `:css` on high-level non-zero-mean series, demean first to avoid pre-sample zero-padding distortion) agrees closely with both semiparametric frequency-domain estimators on substantial positive long memory (``\hat{d} \approx 0.4``).

### Structural State-Space Models & Kalman Filtering/Smoothing

[`StateSpaceModel`](@ref) and [`estimate_statespace`](@ref) provide a general linear-Gaussian state-space front end over the package's consolidated Kalman filter and Rauch–Tung–Striebel smoother [harvey1989](@cite), [durbin_koopman2012](@cite):

```math
y_t = Z \alpha_t + d + \varepsilon_t, \quad \varepsilon_t \sim \mathcal{N}(0, H); \qquad \alpha_{t+1} = T \alpha_t + c + R \eta_t, \quad \eta_t \sim \mathcal{N}(0, Q)
```

where:
- ``y_t \in \mathbb{R}^{n_{\text{obs}}}`` is the observation vector (allowing arbitrary `NaN` missing entries skipped cleanly during Kalman updates) and ``\alpha_t \in \mathbb{R}^{n_{\text{state}}}`` is the latent state vector
- ``Z, H, T, Q`` are the observation loading, observation-noise covariance, state transition, and state-innovation covariance matrices, with optional intercepts ``d, c``, loading matrix ``R``, and state–observation cross-covariance ``G = \operatorname{Cov}(\eta_t, \varepsilon_t)``
- Built-in structural wrappers estimate the local-level model ([`estimate_local_level`](@ref)), local-linear-trend model ([`estimate_local_linear_trend`](@ref)), and time-varying-parameter random-walk regression ([`estimate_tvp_reg`](@ref)), while [`steady_state_kalman`](@ref) solves the discrete algebraic Riccati equation for the asymptotic Kalman gain and closed-loop eigenvalues

```@example arima_ssm
ss_llt = estimate_local_linear_trend(y_nile)
ss_tvp = estimate_tvp_reg(y_tvp, x_tvp)
ssk    = steady_state_kalman(ss_nile)
(nile_variances = round.(coef(ss_nile); digits=1),
 nile_ll = round(loglikelihood(ss_nile); digits=2),
 llt_ll = round(loglikelihood(ss_llt); digits=2),
 steady_gain = round(ssk.K_gain[1, 1]; digits=4),
 tvp_slope_end = round(ss_tvp.smoothed_state[end, 2]; digits=3))
```

On the Nile series, `estimate_local_level` recovers the textbook Durbin–Koopman variances ``\hat{\sigma}_\varepsilon^2 \approx 15099`` and ``\hat{\sigma}_\eta^2 \approx 1469``, `steady_state_kalman` delivers the asymptotic Kalman gain directly from the Riccati solution, and `estimate_tvp_reg` tracks the drifting regression slope in `ss_tvp.smoothed_state`.

## Options

### ARIMA, SARIMA, ARFIMA & Order Selection

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:ols` (`estimate_ar`), `:css_mle` (`ma`/`arma`/`arima`/`sarima`/selection), `:css` (`estimate_arfima`) | Estimation method: `:ols`, `:css`, `:mle`, or `:css_mle` |
| `include_intercept` | `Bool` | `true` | Include constant term (intercept on differenced series) |
| `max_iter` | `Int` | `500` (`1000` in `test_local_whittle`) | Maximum optimizer iterations |
| `dates` | `Union{Nothing,Vector{String}}` | `nothing` | Optional observation date labels preserved on model and forecast structs |
| `criterion` | `Symbol` | `:bic` (`select_arima_order`, `auto_arima`, `ic_table`), `:aic` (`auto_sarima`) | Information criterion (`:aic` or `:bic`) |
| `d` | `Union{Nothing,Int}` | `0` (`select_arima_order`), `nothing` (`auto_sarima`) | Regular differencing order (`nothing` selects via KPSS in `auto_sarima`) |
| `D` | `Union{Nothing,Int}` | `nothing` | Seasonal differencing order in `auto_sarima` (`nothing` selects via HEGY) |
| `max_p`, `max_q` | `Int` | `5` (`auto_arima`), `2` (`auto_sarima`) | Upper search bounds on non-seasonal AR and MA orders |
| `max_d` | `Int` | `2` | Maximum regular differencing order tested by `auto_arima` |
| `max_P`, `max_Q` | `Int` | `1` | Upper search bounds on seasonal AR and MA orders in `auto_sarima` |
| `stepwise` | `Bool` | `true` | Use Hyndman–Khandakar stepwise search (`true`) or exhaustive grid (`false`) in `auto_arima` |
| `d0` | `Union{Nothing,Real}` | `nothing` | Starting value for fractional order ``d`` in `estimate_arfima` (`nothing` uses GPH pre-estimate) |
| `trunc_lag` | `Int` | `200` | Truncation lag for ARFIMA exact-ML autocovariances and AR(``\infty``) forecasting |
| `m` | `Union{Symbol,Int}` | `:default` | Number of low Fourier frequencies in `test_gph` / `test_local_whittle` (`:default` uses ``\lfloor \sqrt{T} \rfloor``) |
| `trim` | `Int` | `0` | Number of lowest frequencies trimmed in `test_gph` |
| `conf_level` | `Real` | `DEFAULT_CI_MACRO` (`0.68`) | Prediction-interval coverage probability in `forecast` |

### Structural State-Space Models

| Keyword | Type | Default | Description |
|---|---|---|---|
| `d`, `c` | `Union{Nothing,AbstractVector}` | `nothing` | Observation intercept ``d`` and state intercept ``c`` (default to zero vectors) |
| `R` | `Union{Nothing,AbstractMatrix}` | `nothing` | State-noise loading matrix ``R`` (`n_state × r`; defaults to identity) |
| `G` | `Union{Nothing,AbstractMatrix}` | `nothing` | State–observation innovation cross-covariance ``\operatorname{Cov}(\eta_t, \varepsilon_t)`` (`r × n_obs`) |
| `a1`, `P1` | `Union{Nothing,AbstractVecOrMat}` | `nothing` | Explicit initial state mean and covariance (must be supplied together; sets `init_mode=:explicit`) |
| `init_mode` | `Symbol` | `:kappa` | Initial covariance rule: `:kappa` (``\kappa I``), `:diffuse` (Lyapunov on stationary subspace, ``\kappa`` on nonstationary), `:stationary` (Lyapunov), or `:explicit` |
| `kappa` | `Real` | `1e6` | Diffuse prior variance scale when `init_mode ∈ (:kappa, :diffuse)` |
| `param_names` | `Union{Nothing,AbstractVector}` | `nothing` | Names for unconstrained hyper-parameters ``\theta`` in parametric `StateSpaceModel` |
| `theta_transform` | `Function` | `identity` | Post-MLE parameter transform for stored/reported `theta` (e.g., `exp` for log-variances) |
| `display_names` | `Union{Nothing,AbstractVector}` | `nothing` | Labels displayed alongside transformed parameters in `report` |
| `include_intercept` | `Bool` | `true` | Prepend a time-varying intercept column to `X` in `estimate_tvp_reg` |
| `max_iter` | `Int` | `1000` | Maximum L-BFGS iterations in `estimate_statespace` and `estimate_tvp_reg` |
| `tol` | `Union{Nothing,Real}` | `nothing` (`default_abstol(Float64)` in `estimate_tvp_reg`) | Gradient convergence tolerance for L-BFGS MLE |

## Stored Results

| Type | Key Fields | Accessors & Reporting |
|---|---|---|
| `ARModel{T}` / `MAModel{T}` / `ARMAModel{T}` / `ARIMAModel{T}` | `y`, `y_diff` (ARIMA), `p`, `d`, `q`, `c`, `phi`, `theta`, `sigma2`, `residuals`, `fitted`, `loglik`, `aic`, `bic`, `method`, `converged`, `iterations`, `dates` | `StatsAPI`: `coef`, `stderror`, `vcov`, `confint`, `residuals`, `fitted`, `predict`, `loglikelihood`, `aic`, `bic`, `nobs`, `dof`, `dof_residual`, `r2`, `islinear`; `ar_order`, `ma_order`, `diff_order`, `forecast`, `report` |
| `SARIMAModel{T}` | Same plus `P`, `D`, `Q`, `s`, `Phi`, `Theta`, `phi_expanded`, `theta_expanded` | Full `StatsAPI` interface, `ar_order`, `ma_order`, `diff_order`, `forecast`, `report` |
| `ARFIMAModel{T}` | `y`, `p`, `d::T`, `q`, `c`, `phi`, `theta`, `sigma2`, `d_se::T`, `residuals`, `fitted`, `loglik`, `aic`, `bic`, `method`, `converged`, `iterations`, `dates` | Full `StatsAPI` (`coef` ordered `[c, d, φ..., θ...]`), `ar_order`, `ma_order`, `diff_order`, `forecast`, `report` |
| `ARIMAForecast{T}` | `forecast::Vector{T}`, `ci_lower::Vector{T}`, `ci_upper::Vector{T}`, `se::Vector{T}`, `horizon::Int`, `conf_level::T`, `dates` | `point_forecast`, `lower_bound`, `upper_bound`, `forecast_horizon`, `report`, `plot_result` |
| `ARIMAOrderSelection{T,M}` | `best_p_aic`, `best_q_aic`, `best_p_bic`, `best_q_bic`, `aic_matrix`, `bic_matrix`, `best_model_aic`, `best_model_bic` | `ic_table`, `report` |
| `GPHResult{T}` / `LocalWhittleResult{T}` | `d::T`, `se::T`, `tstat::T`, `pval::T`, `m::Int`, `n::Int`, `trim::Int` (GPH) or `objective::T` (LW) | `StatsAPI.pvalue`, `StatsAPI.nobs`, `show` |
| `StateSpaceModel{T}` | `Z`, `H`, `Tt`, `Q`, `d`, `c`, `R`, `G`, `a1`, `P1`, `init_mode`, `y`, `filtered_state`, `filtered_cov`, `smoothed_state`, `smoothed_cov`, `innovations`, `std_residuals`, `loglik`, `theta`, `param_names`, `builder`, `converged`, `method`, `n_obs`, `n_state`, `T_obs` | `StatsAPI`: `loglikelihood`, `nobs`, `coef`, `coefnames`, `dof`, `aic`, `bic`, `residuals`, `fitted`, `predict`, `isfitted`; `forecast`, `steady_state_kalman`, `report` |
| `StateSpaceForecast{T}` | `mean::Matrix{T}`, `se::Matrix{T}`, `ci_lower::Matrix{T}`, `ci_upper::Matrix{T}`, `state::Matrix{T}`, `state_cov::Array{T,3}`, `obs_cov::Array{T,3}`, `horizon::Int`, `conf_level::T` | `point_forecast`, `uncertainty_bounds`, `report`, `plot_result` |
| `SteadyStateKalman{T}` | `P_pred`, `P_filt`, `K_gain`, `F_innov`, `closed_loop_eigs` | `show` |

## Methods & Formulas

### Exact Kalman ARMA Likelihood & Non-Differenced Forecast Variance

For `:mle` and `:css_mle`, ARMA and expanded SARIMA models map onto Harvey's ``r = \max(p, q+1)`` companion state space (`Z = [1, θ₁, ..., θ_{r-1}]`, `R = [1, 0, ..., 0]'`, `H = 0`) and maximize exact Gaussian prediction-error log-likelihood via L-BFGS [harvey1989](@cite). Because the state-space likelihood parameterizes the constant as the process mean ``\mu``, the stored intercept is converted post-estimation via ``c = \mu(1 - \sum_i \phi_i)`` so recursive forecasts are unbiased on non-demeaned series. For integrated `ARIMAModel` and `SARIMAModel`, forecast-error variances use the ``\psi``-weights of the fully expanded non-differenced operator ``\phi(L)\Phi(L^s)(1 - L)^d(1 - L^s)^D``, preserving all cross-term covariance growth across horizons. Under `select_arima_order(...; method=:css)`, all candidate orders are scored on a common conditioning window ``t = \max(\text{max\_p}, \text{max\_q}) + 1 \ldots n`` so IC comparisons are not distorted by order-dependent sample lengths.

### ARFIMA Logit Reparameterization & Durbin–Levinson MLE

In [`estimate_arfima`](@ref), the fractional order is parameterized via ``d(\xi) = -0.5 + (1 + e^{-\xi})^{-1}`` so unconstrained optimization remains strictly inside the stationary invertible interval ``(-0.5, 0.5)``, with `d_se` obtained via the numerical Hessian and logit delta method ``\mathrm{d}d/\mathrm{d}\xi = (d + 0.5)(0.5 - d)``. Long-series fractional filtering uses ``O(T \log T)`` FFT convolution [jensen_nielsen2014](@cite), while `:mle` evaluates the exact concentrated Gaussian likelihood in ``O(T^2)`` via Durbin–Levinson recursion over the closed-form Hosking/Sowell autocovariances [hosking1981](@cite), [sowell1992](@cite).

### Consolidated Kalman Kernel, Missing Data & Diagnostics

All state-space estimators route through one consolidated Joseph-form Kalman filter and Rauch–Tung–Striebel smoother supporting multivariate observations, arbitrary `NaN` missing entries, and state–observation cross-covariance ``G``. [`steady_state_kalman`](@ref) maps directly to the discrete algebraic Riccati solver on ``(T, RQR', Z, H, G)``.

- `ArgumentError`: raised for insufficient observations (`n < 10` for ARIMA, `n < 8` for GPH/LW), negative orders, invalid `method`/`criterion`/`init_mode` symbols, matrix dimension mismatches in `StateSpaceModel`, supplying only one of `a1` or `P1`, calling `forecast` on an unfitted `StateSpaceModel`, or `h < 1`.
- `DataValidationError`: raised when input series contain non-finite entries in ARIMA/SARIMA/ARFIMA estimation (`NaN` is permitted only in `StateSpaceModel` observations).
- `ConvergenceError`: raised by `auto_sarima` if no candidate seasonal specification converges; individual MLE optimizers emit a non-convergence warning and set `converged = false`.

## References

- [beaulieu_miron1993](@cite)
- [box_jenkins1970](@cite)
- [dickey_fuller1979](@cite)
- [durbin_koopman2012](@cite)
- [geweke_porter_hudak1983](@cite)
- [hamilton1994](@cite)
- [harvey1989](@cite)
- [hegy1990](@cite)
- [hosking1981](@cite)
- [hyndman_khandakar2008](@cite)
- [jensen_nielsen2014](@cite)
- [kpss1992](@cite)
- [robinson1995](@cite)
- [sowell1992](@cite)

**See also:** [Trend-Cycle Filters & Seasonal Adjustment](@ref filters_seasonal), [Autocorrelation & Spectral Analysis](@ref spectral), [Volatility Models](@ref volatility), [Nonlinear Time Series](@ref nonlinear_ts), [Forecast Evaluation & Combination](@ref forecast_evaluation), [Unit Root Tests](@ref unit_root), [Structural Estimation & Filtering](@ref structural_estimation), [API Reference](@ref api_page).
