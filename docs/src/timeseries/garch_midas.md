# [GARCH-MIDAS Models](@id garch_midas)

Mixed-data sampling conditional heteroskedasticity (`estimate_garch_midas`) links high-frequency return volatility to low-frequency macroeconomic fundamentals or realized variance by multiplying a unit-mean short-run GARCH(1,1) component by a slowly varying MIDAS-weighted long-run variance component. Multi-step variance forecasts (`forecast`) return total, long-run, and short-run paths in a typed `GARCHMIDASForecast`.

```@setup gmidas
using MacroEconometricModels, Dates, Statistics

# Pair daily FRB H.10 USD/EUR returns with monthly FRED-MD industrial production growth
frb = load_example(:frb_daily)
md  = load_example(:fred_md)

# Align the last 18 trading days of each calendar month (2019M01–2025M12, 84 months)
m_hf  = 18
r_raw = 100.0 .* diff(log.(frb[:, "DEXUSEU"]))
d_raw = dates(frb)[2:end]
ym    = [(year(d), month(d)) for d in d_raw]
sel   = reduce(vcat, [findall(==(p), ym)[(end - m_hf + 1):end] for p in unique(ym)])
r_hf  = r_raw[sel]
d_hf  = d_raw[sel]

# Monthly US industrial production log-growth (%), 2019M01–2025M12 (84 obs.)
ip_lvl = md["2018M12" => "2025M12", "INDPRO"]
x_lf   = 100.0 .* diff(log.(ip_lvl))
```

## Syntax

```julia
# Exogenous low-frequency macroeconomic driver (rv = :macro)
m = estimate_garch_midas(r, x_lf; K=12, m, rv=:macro, span=:fixed, max_iter=1000,
                         dates=nothing)

# Endogenous realized-variance driver (rv = :realized; fixed or rolling span)
m = estimate_garch_midas(r; K=12, m, rv=:realized, span=:fixed, max_iter=1000,
                         dates=nothing)

# Multi-step variance forecast decomposing total, long-run, and short-run components
fc = forecast(m, h)

# Post-estimation inference and diagnostics
se  = stderror(m; cov_type=:robust)
sb  = test_sign_bias(m)
ny  = test_nyblom(m)
```

Both `estimate_garch_midas` signatures also accept single-column `TimeSeriesData` containers for `r` and `x_lf`.

## Quick Start

Estimate a fixed-span GARCH-MIDAS model linking daily USD/EUR spot log returns from the Federal Reserve Board H.10 release [frb_h10_h15](@cite) to six monthly lags of US industrial production growth from FRED-MD [mccracken_ng2016](@cite):

```@example gmidas
gm_macro = estimate_garch_midas(r_hf, x_lf; K=6, m=m_hf, rv=:macro, span=:fixed,
                                max_iter=500, dates=d_hf)
report(gm_macro)
```

Compute a ten-period variance forecast showing total variance alongside its constant long-run trend ``\tau`` and mean-reverting short-run factor ``g``:

```@example gmidas
fc_macro = forecast(gm_macro, 10)
report(fc_macro)
```

## Model Specification

[engle_ghysels_sohn2013](@citet) decompose the conditional variance of high-frequency return ``r_{i,t}`` (observation ``i \in \{1, \dots, m\}`` inside low-frequency block ``t``) multiplicatively into a short-run volatility cycle ``g_{i,t}`` and a secular variance level ``\tau_t``:

```math
\begin{aligned}
r_{i,t} &= \mu + \sqrt{\tau_t \, g_{i,t}}\, z_{i,t}, \qquad z_{i,t} \stackrel{\text{i.i.d.}}{\sim} (0, 1) \\
g_{i,t} &= (1 - \alpha - \beta) + \alpha \frac{(r_{i-1,t} - \mu)^2}{\tau_{i-1}} + \beta g_{i-1,t} \\
\tau_t &= \exp\!\left(m_0 + \theta \sum_{k=1}^{K} \varphi_k(w)\, X_{t-k}\right)
\end{aligned}
```

where:
- ``\sigma_{i,t}^2 = \tau_t g_{i,t}`` is the total conditional variance at high-frequency observation ``i`` in low-frequency period ``t``
- ``g_{i,t}`` is a unit-mean GARCH(1,1) process with ``\alpha > 0``, ``\beta > 0``, and ``\alpha + \beta < 1`` operating on ``\tau``-standardized squared residuals
- ``\tau_t > 0`` is the log-linear MIDAS long-run variance component with intercept ``m_0`` (`m_const`) and macroeconomic sensitivity ``\theta``
- ``X_{t-k}`` is either an exogenous low-frequency series (`rv=:macro`) or realized block variance ``\mathrm{RV}_t = \sum_{i=1}^{m} r_{i,t}^2`` (`rv=:realized`), evaluated over calendar blocks (`span=:fixed`) or trailing rolling windows (`span=:rolling`)
- ``\varphi_k(w)`` are restricted monotone-decaying Beta MIDAS weights [ghysels2007](@cite) with first shape parameter pinned to `1` and free decay parameter ``w > 1``:

```math
\varphi_k(w) = \frac{(1 - x_k)^{w - 1}}{\sum_{j=1}^{K} (1 - x_j)^{w - 1}}, \qquad x_k = \frac{k - 1}{K - 1} \in (0, 1), \quad \sum_{k=1}^{K} \varphi_k(w) = 1
```

where:
- ``K \ge 2`` is the number of low-frequency lags included in the MIDAS filter
- ``w > 1`` enforces strictly declining weights as lag ``k`` increases (larger ``w`` concentrates weight on the most recent low-frequency lags)
- Endpoints ``x_1`` and ``x_K`` are clamped away from ``0`` and ``1`` by ``10^{-8}`` for numerical stability

The variance ratio ``\mathrm{VR} = \operatorname{Var}(\ln \tau_t) / \operatorname{Var}(\ln \sigma_t^2)`` stored in `m.variance_ratio` measures the share of total log-variance fluctuations explained by the low-frequency driver, analogous to permanent-transitory decompositions in component GARCH [engle_lee1999](@cite).

## Empirical Usage

### Realized Variance Specification

When no external macro variable is supplied, omitting `x_lf` defaults to `rv=:realized`, constructing block realized variance ``\mathrm{RV}_t = \sum_{i \in \text{block } t} r_i^2`` directly from the return series:

```@example gmidas
gm_rv = estimate_garch_midas(r_hf; K=6, m=m_hf, rv=:realized, span=:fixed,
                             max_iter=500, dates=d_hf)
report(gm_rv)
```

Comparing `gm_macro` and `gm_rv` via their reported log-likelihoods, information criteria, and variance ratios (`Variance ratio`) indicates how strongly the exogenous macro series drives secular volatility relative to past realized variance alone.

### Rolling Window Realized Variance

Setting `span=:rolling` replaces step-function calendar-block ``\tau_t`` with a continuously updated trailing rolling realized variance ``\mathrm{RV}_i = \sum_{j=0}^{m-1} r_{i-j}^2`` lagged at intervals of `m` high-frequency observations:

```@example gmidas
gm_roll = estimate_garch_midas(r_hf; K=6, m=m_hf, rv=:realized, span=:rolling,
                               max_iter=500, dates=d_hf)
report(gm_roll)
```

### Volatility Diagnostics

Standardized residuals ``z_{i,t} = (r_{i,t} - \hat{\mu}) / \hat{\sigma}_{i,t}`` can be checked for remaining leverage asymmetry with `test_sign_bias` and for parameter constancy with `test_nyblom`:

```@example gmidas
sb = test_sign_bias(gm_macro)
report(sb)
```

```@example gmidas
ny = test_nyblom(gm_macro)
report(ny)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `K` | `Int` | `12` | Number of low-frequency MIDAS lags (``K \ge 2``) |
| `m` | `Int` | required | High-to-low frequency ratio (high-frequency observations per low-frequency block, ``m \ge 1``) |
| `rv` | `Symbol` | `:macro` (2-arg), `:realized` (1-arg) | Long-run variance driver: exogenous `:macro` or endogenous `:realized` variance |
| `span` | `Symbol` | `:fixed` | Sampling scheme for ``\tau``: calendar-block `:fixed` or trailing `:rolling` realized variance |
| `max_iter` | `Int` | `1000` | Maximum L-BFGS optimizer iterations per refinement pass |
| `dates` | `Union{Nothing,AbstractVector}` | `nothing` | Optional calendar date labels matching `length(r)` (populated automatically for `TimeSeriesData`) |
| `cov_type` | `Symbol` | `:robust` | Covariance estimator in `stderror`: `:robust` (QMLE sandwich) or `:hessian` |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `GARCHMIDASModel{T}` | `y`, `x_lf`, `mu`, `alpha`, `beta`, `m_const`, `theta`, `w`, `weights`, `tau`, `g`, `conditional_variance`, `ret_idx`, `residuals`, `standardized_residuals`, `variance_ratio`, `K`, `m`, `n_blocks`, `rv`, `span`, `loglik`, `aic`, `bic`, `method`, `converged`, `iterations`, `param_vcov` | `report`, `coef`, `stderror`, `predict`, `residuals`, `loglikelihood`, `aic`, `bic`, `nobs`, `dof`, `dof_residual`, `persistence` (`== alpha + beta`), `halflife`, `test_sign_bias`, `test_nyblom`, `forecast` |
| `GARCHMIDASForecast{T}` | `forecast`, `long_run`, `short_run`, `horizon` | `report`, `point_forecast`, `point_estimate`, `plot_result` |

## Methodology

### Quasi-Maximum Likelihood Estimation

For `span=:fixed`, `estimate_garch_midas` partitions the ``n_{\text{hf}}`` return observations into ``\lfloor n_{\text{hf}} / m \rfloor`` complete blocks, discards the initial `K` warm-up blocks needed to populate the lag matrix ``Z``, and retains indices `ret_idx`. For `span=:rolling`, the first ``(K + 1)m`` high-frequency observations are dropped so all `K` lagged trailing realized variances are observed.

Estimation maximizes the Gaussian quasi-log-likelihood [bollerslev1986](@cite), [engle_ghysels_sohn2013](@cite) over unconstrained parameters ``(\mu, \ln \alpha, \ln \beta, m_0, \theta, \tilde{w})`` with ``w = 1 + e^{\tilde{w}} > 1`` and short-run stationarity constraint ``\alpha + \beta < 1``. Because the Beta decay parameter ``w`` often lies along a shallow likelihood ridge, optimization runs a Nelder–Mead warm-start followed by two sequential L-BFGS passes with tight objective and step tolerances. Bollerslev–Wooldridge sandwich standard errors combine a numerical observed-information Hessian with exact automatic-differentiation score contributions mapped to natural coordinates by the delta method.

In `forecast(m, h)`, the one-step short-run factor updates from the last realized residual via ``g_{T+1} = (1 - \hat{\alpha} - \hat{\beta}) + \hat{\alpha} \hat{\varepsilon}_T^2 / \hat{\tau}_T + \hat{\beta} g_T``, and multi-step forecasts ``k \ge 2`` iterate analytically as ``g_{T+k} = 1 + (\hat{\alpha} + \hat{\beta})(g_{T+k-1} - 1)`` while holding the long-run component fixed at ``\hat{\tau}_T``.

### Error Diagnostics

- `ArgumentError`: raised when `K < 2`, `m < 1`, `max_iter < 1`, `length(r) < 20`, the number of complete blocks does not exceed `K + 1` (or `length(r) <= (K + 1) * m` for `span=:rolling`), `length(x_lf) < n_blocks` under `rv=:macro`, `rv`/`span`/`cov_type` receives an unrecognized token, or `h < 1` in `forecast`.
- Non-convergence warning: emitted when both L-BFGS passes terminate at `max_iter` without meeting convergence tolerances; increase `max_iter` or scale `x_lf` to order unity so ``\theta`` is well conditioned.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Standard GARCH Models](@ref arch_garch), [Long-Memory Volatility Models](@ref long_memory_garch), [MIDAS Regression](@ref midas), [Stochastic Volatility Models](@ref stochastic_volatility), [Macroeconomic Benchmark Datasets](@ref macroeconomic_datasets), [Univariate Time Series API](@ref api_timeseries).
