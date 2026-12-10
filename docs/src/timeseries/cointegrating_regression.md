# [Single-Equation Cointegrating Regression](@id cointegrating_regression)

Single-equation cointegrating regression (`estimate_cointreg`) estimates long-run equilibrium vectors among ``I(1)`` variables while removing the second-order endogeneity and serial-correlation biases that invalidate standard OLS inference on levels. This page covers Phillips–Hansen Fully-Modified OLS (`method=:fmols`), Saikkonen and Stock–Watson Dynamic OLS (`method=:dols`), and Park Canonical Cointegrating Regression (`method=:ccr`).

```@setup cointgrp
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(2026)

# Johansen and Juselius (1990) Danish quarterly money-demand dataset (1974Q1-1987Q3)
dk = load_example(:denmark)
y_dk = dk[:, ["LRM"]]
X_dk = dk[:, ["LRY", "IBO", "IDE"]]
```

## Syntax

```julia
# Phillips-Hansen FMOLS, Stock-Watson DOLS, or Park CCR
cr = estimate_cointreg(y, X; method=:fmols, trend=:const, kernel=:bartlett,
                       bandwidth=:andrews, leads=:auto, lags=:auto,
                       ic=:aic, dols_se=:lrv)
```

`estimate_cointreg` accepts vectors, matrices, or `TimeSeriesData` containers. Fitted `CointRegModel` objects pass directly to single-equation cointegration stability diagnostics (`test_hansen_instability`, `test_park_added`).

## Quick Start

Estimate the Danish money-demand cointegrating equation (`LRM` on `LRY`, `IBO`, and `IDE` from [johansen_juselius1990](@citet)) using Phillips–Hansen FMOLS:

```@example cointgrp
m_fmols = estimate_cointreg(y_dk, X_dk; method=:fmols, trend=:const)
report(m_fmols)
```

Compare against Dynamic OLS (`method=:dols`) with automatic BIC lead and lag selection:

```@example cointgrp
m_dols = estimate_cointreg(y_dk, X_dk; method=:dols, leads=:auto, lags=:auto, ic=:bic)
report(m_dols)
```

## Model Specification

Consider the cointegrating regression linking an ``I(1)`` dependent variable ``y_t`` to ``k`` nonstationary stochastic regressors ``x_t \in \mathbb{R}^k`` and deterministic terms ``D_t \in \mathbb{R}^d``:

```math
y_t = D_t'\delta + x_t'\beta + u_t, \qquad \Delta x_t = v_t, \qquad \xi_t = \begin{bmatrix} u_t \\ v_t \end{bmatrix}
```

where:
- ``D_t`` is empty (`trend=:none`), a constant (`trend=:const`), or `[1, t]'` (`trend=:linear`)
- ``\xi_t = (u_t, \Delta x_t')'`` is a stationary ``(1 + k)``-vector with contemporaneous covariance ``\Sigma = \Gamma_0``, one-sided long-run covariance ``\Lambda = \sum_{j=0}^{\infty} \Gamma_j``, and two-sided long-run covariance ``\Omega = \Lambda + \Lambda' - \Sigma``
- Partitioning ``\Omega`` into ``\Omega_{uu}``, ``\Omega_{u\Delta x}``, and ``\Omega_{\Delta x\Delta x}`` defines the conditional long-run variance ``\omega_{u \cdot \Delta x} = \Omega_{uu} - \Omega_{u\Delta x}\Omega_{\Delta x\Delta x}^{-1}\Omega_{\Delta x u}``

Plain levels OLS is super-consistent (``O_p(T^{-1})``) yet asymptotically biased and non-standard whenever ``\Omega_{u\Delta x} \ne 0`` or ``\Lambda_{\Delta x u} \ne 0``. `estimate_cointreg` implements three asymptotically efficient, mixed-normal estimators:

```math
\begin{aligned}
\text{FMOLS}: \quad & y_t^+ = y_t - \hat{\Omega}_{u\Delta x}\hat{\Omega}_{\Delta x \Delta x}^{-1}\Delta x_t, \qquad \hat{\theta}_{\text{FM}} = (Z'Z)^{-1}\!\left(Z'y^+ - \begin{bmatrix}0_d \\ T \hat{\Delta}_{\Delta x u}^+\end{bmatrix}\right) \\
\text{CCR}: \quad & x_t^* = x_t - (\hat{\Sigma}^{-1}\hat{\Lambda}_2)'\xi_t, \qquad y_t^* = y_t - \Bigl(\hat{\Sigma}^{-1}\hat{\Lambda}_2\hat{\beta}_{\text{OLS}} + \begin{bmatrix} 0 \\ \hat{\Omega}_{\Delta x\Delta x}^{-1}\hat{\Omega}_{\Delta x u}\end{bmatrix}\Bigr)'\xi_t \\
\text{DOLS}: \quad & y_t = D_t'\delta + x_t'\beta + \sum_{j=-p_{\text{lag}}}^{p_{\text{lead}}} \Delta x_{t-j}'\gamma_j + e_t
\end{aligned}
```

where:
- ``Z_t = [D_t', x_t']'`` is the levels design matrix and ``\hat{\Delta}_{\Delta x u}^+ = \hat{\Delta}_{\Delta x u} - \hat{\Delta}_{\Delta x \Delta x}\hat{\Omega}_{\Delta x \Delta x}^{-1}\hat{\Omega}_{\Delta x u}`` removes one-sided serial correlation bias in [phillips_hansen1990](@citet)
- ``\hat{\Lambda}_2 = \hat{\Lambda}[:, 2:(k+1)]`` defines the canonical data transformation of [park1992](@citet) so that OLS of ``y_t^*`` on ``[D_t', x_t^{*\prime}]'`` is asymptotically efficient
- ``p_{\text{lag}}`` (`lags`) and ``p_{\text{lead}}`` (`leads`) augment the parametric regression of [saikkonen1991](@citet) and [stock_watson1993](@citet) with leads and lags of ``\Delta x_t`` to absorb endogeneity non-iteratively

## Empirical Usage

### Canonical Cointegrating Regression

Park's CCR applies the long-run covariance correction directly to the data before running OLS and admits alternative HAC kernels (`:bartlett`, `:parzen`, `:qs`, `:tukey_hanning`) and automatic bandwidth rules (`:andrews`, `:nw94`):

```@example cointgrp
m_ccr = estimate_cointreg(y_dk, X_dk; method=:ccr, kernel=:parzen, bandwidth=:nw94)
report(m_ccr)
```

Across FMOLS, DOLS, and CCR on the Danish money-demand sample (where `x1` is log real income `LRY`, `x2` is the bond yield `IBO`, and `x3` is the deposit rate `IDE`), all three estimators deliver a positive long-run income elasticity near unity, a negative bond-rate semi-elasticity, and a positive deposit-rate semi-elasticity.

### Parametric DOLS Standard Error Variants

By default (`dols_se=:lrv`), DOLS scales ``(X_{\text{full}}'X_{\text{full}})^{-1}`` by the scalar HAC long-run variance of the DOLS residuals following [stock_watson1993](@citet). Passing `dols_se=:robust` substitutes a full Newey–West sandwich covariance matrix, and explicit `(leads, lags)` override automatic IC search:

```@example cointgrp
m_dols_nw = estimate_cointreg(y_dk, X_dk; method=:dols, leads=1, lags=1,
                              kernel=:qs, dols_se=:robust)
report(m_dols_nw)
```

### Trend Specification Sensitivity

Adding a deterministic linear trend (`trend=:linear`) tests whether estimated long-run elasticities remain stable after controlling for secular drift in real money balances:

```@example cointgrp
m_fmols_tr = estimate_cointreg(y_dk, X_dk; method=:fmols, trend=:linear)
report(m_fmols_tr)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:fmols` | Estimator: `:fmols` (Phillips–Hansen), `:dols` (Stock–Watson), or `:ccr` (Park) |
| `trend` | `Symbol` | `:const` | Deterministic specification: `:none`, `:const`, or `:linear` |
| `kernel` | `Symbol` | `:bartlett` | HAC kernel for long-run covariance: `:bartlett`, `:parzen`, `:qs`, or `:tukey_hanning` |
| `bandwidth` | `Union{Symbol,Real}` | `:andrews` | HAC bandwidth rule: `:andrews`, `:nw94`, or fixed numeric truncation lag |
| `leads` | `Union{Symbol,Int}` | `:auto` | Number of DOLS leads of ``\Delta x_t`` (`:auto` selects via `ic`) |
| `lags` | `Union{Symbol,Int}` | `:auto` | Number of DOLS lags of ``\Delta x_t`` (`:auto` selects via `ic`) |
| `ic` | `Symbol` | `:aic` | Criterion for automatic DOLS lead and lag selection: `:aic` or `:bic` |
| `dols_se` | `Symbol` | `:lrv` | DOLS covariance estimator: `:lrv` (LRV-scaled OLS) or `:robust` (Newey–West sandwich) |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `CointRegModel{T}` | `y`, `X`, `method`, `trend`, `kernel`, `bandwidth`, `coef`, `vcov`, `residuals`, `fitted`, `varnames`, `nobs`, `leads`, `lags`, `Omega`, `Lambda`, `Sigma`, `omega_uv`, `d`, `k` | `report`, `coef`, `vcov`, `stderror`, `confint`, `coefnames`, `fitted`, `predict`, `residuals`, `nobs`, `dof`, `dof_residual`, `plot_result` |

## Methodology

### Stacked Long-Run Covariance Estimation

FMOLS and CCR begin with a first-stage levels OLS regression to obtain ``\hat{u}_t`` and stack ``U_t = (\hat{u}_t, \Delta x_t')`` over ``t = 2, \dots, T``. Two-sided ``\hat{\Omega}`` (`lrcov`), one-sided ``\hat{\Lambda}`` (`lrcov_oneside`), and contemporaneous ``\hat{\Sigma} = U'U / (T - 1)`` are computed without demeaning using the data-driven AR(1) plug-in bandwidth of [andrews1991](@citet) (`:andrews`) or the nonparametric automatic bandwidth of [newey_west1994](@citet) (`:nw94`).

For DOLS with `leads=:auto` or `lags=:auto`, `_dols_select_leadlag` searches ``(p_{\text{lag}}, p_{\text{lead}})`` independently over ``\{0, \dots, \lfloor 4 (T/100)^{1/4} \rfloor\}^2`` minimizing AIC or BIC. The stored matrices `Omega`, `Lambda`, and `Sigma` always keep the stacked ``(u, \Delta x)`` ordering consumed by downstream cointegration-stability tests (`test_hansen_instability`, `test_park_added`) and panel cointegrating estimators (`estimate_panel_cointreg`).

### Error Diagnostics

- `DimensionMismatch`: raised when `length(y)` differs from `size(X, 1)`.
- `ArgumentError`: raised when `n < 6`, `method` is not `:fmols`, `:ccr`, or `:dols`, `trend` is not `:none`, `:const`, or `:linear`, `kernel` or `bandwidth` is invalid, `ic` is not `:aic` or `:bic`, `dols_se` is not `:lrv` or `:robust`, or explicit `leads`/`lags` are negative.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Autoregressive Distributed Lag Models](@ref ardl), [Nonlinear ARDL Models](@ref nardl), [Residual Cointegration Tests](@ref residual_cointegration), [Johansen Cointegration Test](@ref johansen_cointegration), [Vector Error Correction Models](@ref vecm), [Macroeconomic Benchmark Datasets](@ref macroeconomic_datasets), [Univariate Time Series API](@ref api_timeseries).
