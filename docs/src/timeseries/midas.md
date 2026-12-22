# [MIDAS Regression](@id midas)

Mixed-data sampling regressions (`estimate_midas`) project a low-frequency target directly onto many high-frequency lags aggregated through parsimonious normalized weighting polynomials or unrestricted lag slopes. This page documents exponential Almon, two- and three-parameter Beta, polynomial Almon, and unrestricted U-MIDAS estimation, autoregressive ADL-MIDAS dynamics, weight extraction (`midas_weights`), and direct multi-step forecasting (`forecast`).

```@setup midasgrp
using MacroEconometricModels, Dates, Statistics

# Exact 3:1 calendar-aligned US quarterly GDP (FRED-QD) and monthly indicators (FRED-MD)
# Pre-pandemic window: 1959Q2-2019Q4 (243 quarters) paired with 1959M04-2019M12 (729 months)
qd_pre = load_example(:fred_qd)[1:244, :]
md_pre = load_example(:fred_md)[3:732, :]
y_gdp_q = TimeSeriesData(100.0 .* diff(log.(qd_pre[:, "GDPC1"]));
                         varname="GDPC1_g", frequency=Quarterly,
                         dates=collect(Date(1959, 4, 1):Month(3):Date(2019, 10, 1)))
x_ip_m = 100.0 .* diff(log.(md_pre[:, "INDPRO"]))
x_pay_m = 100.0 .* diff(log.(md_pre[:, "PAYEMS"]))
x_ip_recent = reverse(x_ip_m[(end - 5):end])
```

## Syntax

```julia
# Restricted MIDAS, ADL-MIDAS (p_ar > 0), direct h-step, and U-MIDAS
mm = estimate_midas(y_lf, X_hf; m, K, weights=:expalmon, p_ar=0,
                    poly_degree=2, h=1, max_iter=500, dates=nothing)

# Realized lag weight curve or direct evaluation from shape parameters
w  = midas_weights(mm)
w  = midas_weights(theta, K; kind=:expalmon)

# Direct forecast with Gaussian NLS prediction interval
fc = forecast(mm, X_new; y_lags=nothing, conf_level=DEFAULT_CI_MACRO)
```

`estimate_midas` also accepts `TimeSeriesData` containers for `y_lf` and `X_hf` and attaches aligned low-frequency date labels to the fitted `MIDASModel`.

## Quick Start

Following Clements and Galvão (2008), estimate an exponential-Almon `MIDAS` regression linking quarterly US real GDP growth (`GDPC1` from `:fred_qd` [mccracken_ng2020](@cite)) to six monthly lags of industrial production growth (`INDPRO` from `:fred_md` [mccracken_ng2016](@cite), `m=3`, `K=6`):

```@example midasgrp
m_exp = estimate_midas(y_gdp_q, x_ip_m; m=3, K=6, weights=:expalmon, max_iter=500)
report(m_exp)
```

Generate a direct nowcast (`h=1`) using the six most recent monthly industrial production growth rates ordered most-recent-first:

```@example midasgrp
fc_exp = forecast(m_exp, x_ip_recent)
report(fc_exp)
```

## Model Specification

In the mixed-data sampling regression of [ghysels2007](@citet) and [andreou2010](@citet), a low-frequency outcome ``y_{t+h-1}`` is regressed directly on ``K`` high-frequency lags ``x_{t,k}`` observed at frequency ratio ``m`` sub-periods per low-frequency period, optionally augmented with ``p_{\text{ar}}`` own target lags (ADL-MIDAS):

```math
y_{t+h-1} = \beta_0 + \beta_1 \sum_{k=1}^{K} w_k(\theta)\, x_{t,k} + \sum_{j=1}^{p_{\text{ar}}} \rho_j\, y_{t-j} + u_t, \qquad \sum_{k=1}^{K} w_k(\theta) = 1
```

where:
- ``x_{t,k}`` is the ``k``-th most recent high-frequency observation aligned to low-frequency period ``t`` (`k = 1` is the latest sub-period)
- ``h \ge 1`` is the direct forecast horizon (`h = 1` nowcasts ``y_t``; ``h > 1`` directly targets ``y_{t+h-1}`` without iterating high-frequency dynamics)
- ``\beta_1`` is the overall slope loading on the MIDAS-weighted high-frequency aggregate
- ``w_k(\theta)`` belongs to one of five weighting schemes:
  - `:expalmon` — ``w_k(\theta) \propto \exp(\theta_1 k + \theta_2 k^2)``
  - `:beta2` — ``w_k(\theta) \propto x_k^{\theta_1 - 1}(1 - x_k)^{\theta_2 - 1}`` on a guarded grid ``x_k = (k-1)/(K-1) \in [10^{-8}, 1 - 10^{-8}]``
  - `:beta3` — three-parameter Beta adding a nonnegative baseline floor ``\max(\theta_3, 0)`` prior to normalization
  - `:almon` — normalized polynomial ``w_k(\theta) \propto \sum_{j=0}^{d} \theta_{j+1} k^j`` of degree `poly_degree`
  - `:umidas` — unrestricted MIDAS [foroni2015](@cite), replacing ``\beta_1 w_k(\theta)`` with ``K`` free OLS lag slopes ``b_1, \dots, b_K``

## Empirical Usage

### Parametric Weight Comparison

Comparing alternative parametric weight curves on the same US GDP–industrial production sample checks whether flexible Beta or polynomial Almon schemes improve fit over the two-parameter exponential Almon specification:

```@example midasgrp
m_beta2 = estimate_midas(y_gdp_q, x_ip_m; m=3, K=6, weights=:beta2, max_iter=500)
report(m_beta2)
```

```@example midasgrp
m_beta3 = estimate_midas(y_gdp_q, x_ip_m; m=3, K=6, weights=:beta3, max_iter=500)
report(m_beta3)
```

```@example midasgrp
m_almon = estimate_midas(y_gdp_q, x_ip_m; m=3, K=6, weights=:almon, poly_degree=2, max_iter=500)
report(m_almon)
```

### Unrestricted U-MIDAS with Nonfarm Payrolls

When the low-frequency ratio `m` is small (such as monthly-to-quarterly `m = 3`) and ``K`` is modest, [foroni2015](@citet) show that unrestricted U-MIDAS (`weights=:umidas`) performs competitively via closed-form OLS while avoiding nonlinear optimization altogether. Estimating U-MIDAS on monthly nonfarm payrolls growth (`PAYEMS` from `:fred_md`) with `p_ar=1` incorporates quarterly GDP persistence directly:

```@example midasgrp
m_umidas = estimate_midas(y_gdp_q, x_pay_m; m=3, K=6, weights=:umidas, p_ar=1)
report(m_umidas)
```

### Direct Multi-Step Horizon Forecasting

Setting `h=2` fits a direct one-quarter-ahead regression of ``y_{t+1}`` on high-frequency data observed up to quarter ``t``. `forecast(m_h2, x_ip_recent)` applies the fitted weights to `x_ip_recent` and computes a Gaussian prediction interval combining residual variance ``\hat{\sigma}^2`` with Gauss–Newton parameter uncertainty:

```@example midasgrp
m_h2 = estimate_midas(y_gdp_q, x_ip_m; m=3, K=6, weights=:expalmon, p_ar=1, h=2, max_iter=500)
fc_h2 = forecast(m_h2, x_ip_recent)
report(fc_h2)
```

Plotting the fitted lag weight profile extracted by `midas_weights(m_exp)`:

```julia
plot_result(m_exp; view=:weights)
```

![MIDAS exponential-Almon lag weight curve](../assets/plots/midas_weights.svg)
![MIDAS exponential-Almon lag weight curve (dark)](../assets/plots/midas_weights_dark.svg)

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `m` | `Int` | required | High-to-low frequency ratio (e.g., `3` for monthly-to-quarterly, `66` for daily-to-quarterly) |
| `K` | `Int` | required | Number of high-frequency lags included in the MIDAS polynomial |
| `weights` | `Symbol` | `:expalmon` | Weighting scheme: `:expalmon`, `:beta2`, `:beta3`, `:almon`, or `:umidas` |
| `p_ar` | `Int` | `0` | Number of own autoregressive target lags (ADL-MIDAS) |
| `poly_degree` | `Int` | `2` | Polynomial degree ``d`` when `weights=:almon` |
| `h` | `Int` | `1` | Direct forecast horizon regressing ``y_{t+h-1}`` on information dated ``t`` (`1` = nowcast) |
| `max_iter` | `Int` | `500` | Maximum L-BFGS iterations per multi-start initialization |
| `dates` | `Union{Nothing,Vector{String}}` | `nothing` | Optional date labels aligned with `y_lf` |
| `kind` | `Symbol` | `:expalmon` | Weight family in standalone `midas_weights(theta, K; kind)` |
| `y_lags` | `Union{Nothing,AbstractVector}` | `nothing` | Optional most-recent-first AR target lags in `forecast` (defaults to in-sample tail) |
| `conf_level` | `Real` | `DEFAULT_CI_MACRO` | Coverage probability (`0.68`) for Gaussian NLS prediction intervals in `forecast` |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `MIDASModel{T}` | `y`, `Xlags`, `Wlin`, `theta`, `beta`, `vcov_mat`, `weights_kind`, `m`, `K`, `p_ar`, `poly_degree`, `h`, `w`, `fitted`, `residuals`, `ssr`, `sigma2`, `r2`, `adj_r2`, `loglik`, `aic`, `bic`, `varnames`, `converged`, `dates` | `report`, `coef`, `vcov`, `stderror`, `confint`, `fitted`, `predict`, `residuals`, `r2`, `nobs`, `dof`, `dof_residual`, `loglikelihood`, `aic`, `bic`, `midas_weights`, `forecast`, `plot_result` |
| `MIDASForecast{T}` | `forecast`, `ci_lower`, `ci_upper`, `se`, `horizon`, `conf_level` | `report`, `point_forecast`, `point_estimate`, `uncertainty_bounds`, `plot_result` |

## Methodology

### Profiled Nonlinear Least Squares

`estimate_midas` anchors the final low-frequency observation to the final high-frequency observation and trims leading ragged-edge periods lacking `K` high-frequency lags or `p_ar` own lags. For restricted schemes, the linear parameter block ``\beta = (\beta_0, \beta_1, \rho_1, \dots, \rho_{p_{\text{ar}}})`` is concentrated out by OLS at every candidate ``\theta``, reducing the nonlinear problem to minimizing the profiled sum of squared residuals over ``\theta`` alone.

Because MIDAS weight surfaces exhibit shallow ridges, optimization launches L-BFGS from a deterministic multi-start grid using exact analytic weight Jacobians ``\partial w / \partial \theta`` for `:expalmon`, `:beta2`, and `:beta3` (and forward-mode automatic differentiation for `:almon`). Full-parameter standard errors use the Gauss–Newton covariance ``\hat{V} = \hat{\sigma}^2 (J'J)^{-1}`` over ``[\beta; \theta]``, handling active `:beta3` zero-floor boundaries (``\theta_3 \le 0``) analytically on the active subspace. For `:umidas`, estimation solves the unconstrained linear least squares problem in closed form.

Forecast prediction variance combines residual variance and parameter estimation uncertainty via ``\operatorname{Var}(\hat{y}_f) = \hat{\sigma}^2 + x_f'\hat{V} x_f``, where ``x_f`` stacks the linear regressors and the ``\theta``-gradient ``\hat{\beta}_1 J_w' x_{\text{new}}``.

### Error Diagnostics

- `ConvergenceError`: raised when every nonlinear least squares starting point fails to yield a finite objective.
- `ArgumentError`: raised when `m < 1`, `K < 1` (or `K < 2` for Beta weights), `p_ar < 0`, `h < 1`, `weights` is unrecognized, `dates` length differs from `length(y_lf)`, insufficient high-frequency observations exist to form any complete lag block, or `X_new` / `y_lags` supplied to `forecast` are shorter than `K` / `p_ar`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [GARCH-MIDAS Models](@ref garch_midas), [Autoregressive Distributed Lag Models](@ref ardl), [Point Forecast Accuracy](@ref forecast_accuracy), [Time Series Data Generators](@ref dgp_time_series), [Univariate Time Series API](@ref api_timeseries).
