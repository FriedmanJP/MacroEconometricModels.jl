# [Smooth-Transition Autoregression](@id smooth_transition_ar)

Smooth-transition autoregressive models (`estimate_star`) generalize sharp threshold models by blending two linear autoregressive regimes through a continuous weight function ``G(s_t; \gamma, c) \in [0, 1]``. This page covers logistic (`:lstr1`, `:lstr2`) and exponential (`:estr`) STAR estimation, the Luukkonen–Saikkonen–Teräsvirta LM3 linearity test (`test_star_linearity`), Teräsvirta sequential transition selection (`type=:auto`), and multi-step bootstrap forecasting (`forecast`).

```@setup stargrp
using MacroEconometricModels, Dates, Random, Statistics

# Monthly US industrial production growth (FRED-MD, pre-pandemic 1959M02-2019M12)
md_pre = load_example(:fred_md)[1:732, :]
y_ip_ts = TimeSeriesData(100.0 .* diff(log.(md_pre[:, "INDPRO"]));
                         varname="INDPRO_g", frequency=Monthly,
                         dates=collect(Date(1959, 2, 1):Month(1):Date(2019, 12, 1)))

# Quarterly US 10Y-3M Treasury term spread (FRED-QD, pre-pandemic 1959Q1-2019Q4)
qd_pre = load_example(:fred_qd)[1:244, :]
y_spread_ts = TimeSeriesData(qd_pre[:, "GS10"] .- qd_pre[:, "TB3MS"];
                             varname="TERM_SPREAD", frequency=Quarterly,
                             dates=collect(Date(1959, 1, 1):Month(3):Date(2019, 10, 1)))
```

## Syntax

```julia
# Smooth-transition autoregression (:lstr1, :lstr2, :estr, or :auto selection)
m = estimate_star(y, p; s=nothing, d=1, type=:auto,
                  n_gamma=15, n_c=15, max_iter=1000)

# Luukkonen-Saikkonen-Terasvirta third-order Taylor LM3 linearity test
t = test_star_linearity(y, p; s=nothing, d=1)

# Multi-step bootstrap forecast for self-exciting STAR models
fc = forecast(m, h; n_sim=1000, conf_level=DEFAULT_CI_MACRO,
              seed=nothing, rng=Random.default_rng())
```

`estimate_star` also accepts a single-column `TimeSeriesData` container directly and preserves date labels on the returned `STARModel`.

## Quick Start

Test linearity of US monthly industrial production growth (`INDPRO` from `:fred_md` [mccracken_ng2016](@cite)) at transition delay ``d = 2`` with the third-order Taylor LM3 test (`test_star_linearity`), following Teräsvirta and Anderson's (1992) business-cycle LSTAR application:

```@example stargrp
lm3 = test_star_linearity(to_vector(y_ip_ts), 1; d=2)
report(lm3)
```

Fit an asymmetric first-order logistic smooth-transition autoregression (`type=:lstr1`, delay ``d = 2``) by profiled nonlinear least squares:

```@example stargrp
m_lstr = estimate_star(y_ip_ts, 1; d=2, type=:lstr1, n_gamma=12, n_c=12, max_iter=1000)
report(m_lstr)
```

## Model Specification

In the smooth-transition autoregression of [terasvirta1994](@citet), the conditional mean moves smoothly between two linear AR(``p``) regimes as an observable transition variable ``s_t`` crosses location parameter(s) ``c``:

```math
y_t = \phi_1' z_t \bigl(1 - G(s_t; \gamma, c)\bigr) + \phi_2' z_t \, G(s_t; \gamma, c) + u_t, \qquad z_t = [1, y_{t-1}, \dots, y_{t-p}]'
```

where:
- ``\phi_1, \phi_2 \in \mathbb{R}^{p+1}`` are the lower-regime (``G = 0``) and upper-regime (``G = 1``) autoregressive parameter vectors
- ``s_t`` is either the lagged endogenous series ``y_{t-d}`` (self-exciting, `s=nothing`) or an external transition variable aligned with `y`
- ``G(s_t; \gamma, c) \in [0, 1]`` is one of three standardized transition shapes scaled by the sample standard deviation ``\hat{\sigma}_s`` of ``s``:

```math
\begin{aligned}
\text{LSTR1}\;(\texttt{:lstr1}): \quad & G(s_t; \gamma, c) = \Bigl(1 + \exp\!\bigl(-(\gamma / \hat{\sigma}_s)(s_t - c)\bigr)\Bigr)^{-1} \\
\text{LSTR2}\;(\texttt{:lstr2}): \quad & G(s_t; \gamma, c_1, c_2) = \Bigl(1 + \exp\!\bigl(-(\gamma / \hat{\sigma}_s^2)(s_t - c_1)(s_t - c_2)\bigr)\Bigr)^{-1} \\
\text{ESTR}\;(\texttt{:estr}): \quad & G(s_t; \gamma, c) = 1 - \exp\!\bigl(-(\gamma / \hat{\sigma}_s^2)(s_t - c)^2\bigr)
\end{aligned}
```

where:
- ``\gamma > 0`` is the dimensionless speed-of-transition parameter; as ``\gamma \to \infty``, `:lstr1` converges to a sharp two-regime SETAR step function, whereas ``\gamma \to 0`` collapses to a linear AR(``p``)
- ``c`` is the transition inflection point (a scalar for `:lstr1` and `:estr`; an ordered pair ``c_1 < c_2`` for `:lstr2`)
- Scaling ``\gamma`` by ``1/\hat{\sigma}_s`` (or ``1/\hat{\sigma}_s^2`` for quadratic forms) makes the slope comparable across series and prevents optimization from stalling on flat transition plateaus

## Empirical Usage

### Exponential Smooth-Transition on the Term Spread

Whereas logistic `:lstr1` transitions separate low and high states asymmetrically (contractions versus expansions in industrial production), exponential `:estr` transitions treat large positive and large negative deviations symmetrically. Fitting `type=:estr` to the quarterly 10-year minus 3-month Treasury term spread (`GS10 - TB3MS` from `:fred_qd` [mccracken_ng2020](@cite), 1959Q1–2019Q4) centers the transition cleanly at the yield-curve inversion threshold (``\hat{c} \approx -0.01`` percentage points, ``\hat{\gamma} \approx 1.06``):

```@example stargrp
m_estr = estimate_star(y_spread_ts, 2; d=1, type=:estr, n_gamma=12, n_c=12, max_iter=1000)
report(m_estr)
```

The fitted `:estr` specification cleanly separates cyclical momentum around flat or mildly inverted spreads (`Regime 1`, near ``s_t \approx \hat{c}``) from steady AR(1) mean reversion when the yield curve is strongly steepened or deeply inverted (`Regime 2`), with well-conditioned standard errors across both regimes. Passing `type=:auto` instead applies Teräsvirta's sequential F-test hierarchy (`sel_pvalues`) automatically.

### Multi-Step Bootstrap Forecasting

Because expectations of nonlinear functions differ from functions of expectations (``\mathbb{E}[G(y_{t+h-d})] \ne G(\mathbb{E}[y_{t+h-d}])``), `forecast` iterates self-exciting STAR models forward via residual resampling across `n_sim` paths and computes empirical predictive means and bands:

```@example stargrp
fc_star = forecast(m_lstr, 6; n_sim=400, rng=Xoshiro(21))
report(fc_star)
```

Visualizing the fitted logistic transition curve ``G(s_t; \hat{\gamma}, \hat{c})`` against the empirical support of ``s_t``:

```julia
plot_result(m_lstr; view=:transition)
```

![STAR fitted smooth transition weight function](../assets/plots/nonlinear_star_transition.svg)
![STAR fitted smooth transition weight function (dark)](../assets/plots/nonlinear_star_transition_dark.svg)

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `s` | `Union{Nothing,AbstractVector}` | `nothing` | External transition variable aligned with `y` (`nothing` uses self-exciting ``y_{t-d}``) |
| `d` | `Int` | `1` | Transition delay lag ``d \ge 1`` when `s=nothing` |
| `type` | `Symbol` | `:auto` | Transition family: `:auto` (Teräsvirta sequential F selection), `:lstr1`, `:lstr2`, or `:estr` |
| `n_gamma` | `Int` | `15` | Number of log-spaced ``\gamma \in [0.5, 50]`` nodes in the 2-D starting grid |
| `n_c` | `Int` | `15` | Number of sample-quantile ``c`` nodes in `[0.1, 0.9]` for the starting grid |
| `max_iter` | `Int` | `1000` | Maximum L-BFGS iterations during nonlinear least squares refinement |
| `n_sim` | `Int` | `1000` | Simulated bootstrap paths in `forecast` |
| `conf_level` | `Real` | `DEFAULT_CI_MACRO` | Coverage probability (`0.68`) for bootstrap forecast bands |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional integer seed recorded in `manifest` for reproducible forecast simulation |
| `rng` | `AbstractRNG` | `Random.default_rng()` | Random number generator for bootstrap forecasting |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `STARModel{T}` | `y`, `z`, `s`, `phi1`, `phi2`, `se_phi1`, `se_phi2`, `gamma`, `c`, `se_gamma`, `se_c`, `G`, `trans_type`, `residuals`, `ssr`, `sigma2`, `n`, `p`, `d`, `k`, `sigma_s`, `aic`, `bic`, `znames`, `sname`, `lm3_stat`, `lm3_pvalue`, `lm3_fstat`, `lm3_fpvalue`, `sel_pvalues`, `converged`, `dates`, `manifest` | `report`, `coef`, `residuals`, `confint`, `nobs`, `dof`, `aic`, `bic`, `forecast` (self-exciting), `plot_result` |
| `STARLinearityTest{T}` | `stat`, `pvalue`, `fstat`, `fpvalue`, `df` | `report`, `pvalue`, `dof` |
| `STARForecast{T}` | `forecast`, `ci_lower`, `ci_upper`, `se`, `horizon`, `conf_level`, `reps`, `manifest` | `report`, `point_forecast`, `point_estimate`, `uncertainty_bounds`, `plot_result`, `reproduce` |

## Methodology

### Taylor Expansion Linearity Testing

Under linearity (``\gamma = 0``), the location ``c`` and regime contrast ``\phi_2 - \phi_1`` are unidentified. [luukkonen1988](@citet) circumvent this by replacing ``G(s_t; \gamma, c)`` with its third-order Taylor expansion around ``\gamma = 0`` and regressing the linear AR(``p``) residuals ``\hat{u}_t`` on ``z_t`` augmented with ``\tilde{z}_t s_t``, ``\tilde{z}_t s_t^2``, and ``\tilde{z}_t s_t^3``, where ``\tilde{z}_t = (y_{t-1}, \dots, y_{t-p})'``. `test_star_linearity` reports both ``\mathrm{LM}_3 = n R^2 \sim \chi^2(3p)`` and its better-sized finite-sample ``F(3p, n - 4p - 1)`` form.

When `type=:auto`, `estimate_star` implements the sequential nested F-test sequence of [terasvirta1994](@citet) testing ``H_{04}: \beta_3 = 0``, ``H_{03}: \beta_2 = 0 \mid \beta_3 = 0``, and ``H_{02}: \beta_1 = 0 \mid \beta_2 = \beta_3 = 0``. If ``H_{03}`` produces the smallest p-value, the estimator selects symmetric `:estr`; otherwise it selects asymmetric `:lstr1`, storing `(p4, p3, p2)` in `m.sel_pvalues`.

### Profiled Nonlinear Least Squares

Because the STAR sum-of-squares surface can be multimodal, `estimate_star` first concentrates out the linear parameters ``(\phi_1, \phi_2)`` by OLS over a 2-D ``(\gamma, c)`` grid (ordered quantile pairs ``c_1 < c_2`` for `:lstr2`). From the winning grid node, L-BFGS with forward-mode automatic differentiation refines the full parameter vector ``\theta = [\phi_1; \phi_2; \ln \gamma; c]``, retaining the lower objective if the search wanders along a flat ``\gamma`` ridge. Standard errors use the Gauss–Newton covariance ``\hat{\sigma}^2 (J'J)^{-1}`` with delta-method scaling ``\operatorname{SE}(\hat{\gamma}) = \hat{\gamma}\,\operatorname{SE}(\ln \hat{\gamma})``.

### Error Diagnostics

- `DimensionMismatch`: raised when an external transition vector `s` does not match `length(y)`.
- `ArgumentError`: raised when `p < 1`, `d < 1`, `max_iter < 1`, `type` is not one of `:auto`, `:lstr1`, `:lstr2`, `:estr`, the transition variable `s` has zero variance, the effective sample does not exceed ``2(p + 1) + 1 + n_c``, `h < 1` in `forecast`, or `forecast` is called on a STAR model fitted with an external `s`.
- Non-convergence warning: emitted if L-BFGS exhausts `max_iter` without certifying convergence; increase `max_iter` or refine the starting grid (`n_gamma`, `n_c`).

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Threshold Autoregression](@ref threshold_ar), [Markov-Switching Autoregression](@ref markov_switching), [Parameter Stability Tests](@ref parameter_stability), [Time Series Data Generators](@ref dgp_time_series), [Univariate Time Series API](@ref api_timeseries).
