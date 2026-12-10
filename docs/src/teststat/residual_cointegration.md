# [Single-Equation Cointegration Tests](@id residual_cointegration)

Single-equation cointegration testing assesses whether a designated dependent variable ``y_t`` shares a stationary long-run linear relation with ``k`` integrated regressors ``X_t``. This page documents residual-based tests under the null of no cointegration (`test_engle_granger`, `test_phillips_ouliaris`) alongside confirmatory tests under the reverse null of genuine, parameter-stable cointegration (`test_hansen_instability`, `test_park_added`).

```@setup residual_cointegration
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(202622)

den = load_example(:denmark)
y_lrm = to_vector(den, "LRM")
X_den = hcat(to_vector(den, "LRY"),
             to_vector(den, "IBO"),
             to_vector(den, "IDE"))

# FMOLS cointegrating regression for confirmatory null-of-cointegration tests
cm_den = estimate_cointreg(y_lrm, X_den; method=:fmols, trend=:const)
```

## Syntax

```julia
# Residual-based tests (H0: no cointegration)
r_eg = test_engle_granger(y, X; trend=:constant, lags=:aic, max_lags=nothing)
r_eg = test_engle_granger(Y; trend=:constant, lags=:aic, max_lags=nothing)
r_po = test_phillips_ouliaris(y, X; trend=:constant, kernel=:bartlett, bandwidth=:auto)
r_po = test_phillips_ouliaris(Y; trend=:constant, kernel=:bartlett, bandwidth=:auto)

# Confirmatory tests on a fitted CointRegModel (H0: stable cointegration)
r_hc = test_hansen_instability(m::CointRegModel)
r_pk = test_park_added(m::CointRegModel; q_add=2, kernel=:bartlett, bandwidth=:auto)
```

## Quick Start

Test for a long-run Danish money-demand equilibrium (`LRM` on `LRY`, `IBO`, and `IDE` from `:denmark`) using the parametric Engle–Granger two-step test:

```@example residual_cointegration
r_eg = test_engle_granger(y_lrm, X_den; trend=:constant, lags=:aic)
report(r_eg)
```

Cross-check with the semiparametric Phillips–Ouliaris ``\hat{Z}_t`` and ``\hat{Z}_\alpha`` statistics:

```@example residual_cointegration
r_po = test_phillips_ouliaris(y_lrm, X_den; trend=:constant, kernel=:bartlett)
report(r_po)
```

Confirm parameter stability of the FMOLS cointegrating vector under the reverse null of genuine cointegration with `test_hansen_instability`:

```@example residual_cointegration
r_hc = test_hansen_instability(cm_den)
report(r_hc)
```

## Model Specification

Given an ``I(1)`` dependent series ``y_t`` and ``k`` integrated regressors ``X_t``, the first-stage levels regression ``y_t = d_t'\delta + X_t'\beta + u_t`` produces OLS residuals ``\hat{u}_t``. Under the null of no cointegration, ``\hat{u}_t`` retains a unit root. `test_engle_granger` [engle_granger1987](@cite) applies a no-deterministic ADF regression to ``\hat{u}_t``, whereas `test_phillips_ouliaris` [phillips_ouliaris1990](@cite) corrects the first-order residual autocorrelation coefficient ``\hat{\rho}`` nonparametrically using HAC long-run variance estimates:

```math
\Delta \hat{u}_t = \gamma \hat{u}_{t-1} + \sum_{j=1}^{p} \phi_j \Delta \hat{u}_{t-j} + e_t, \qquad \hat{Z}_\alpha = T(\hat{\rho} - 1) - \frac{T^2 \hat{\lambda}_{12}}{\sum_{t=2}^{T}\hat{u}_{t-1}^2}, \qquad \hat{Z}_t = \sqrt{\frac{\hat{\sigma}_e^2}{\hat{\omega}_e^2}}\, t_{\hat{\rho}} - \frac{\hat{\lambda}_{12}\, T}{\hat{\omega}_e \sqrt{\sum_{t=2}^{T}\hat{u}_{t-1}^2}}
```

where:
- ``\hat{\sigma}_e^2`` is the short-run variance of the residual AR(1) innovations ``e_t``
- ``\hat{\omega}_e^2`` is the kernel long-run variance of ``e_t`` using bandwidth `bandwidth` and kernel `kernel`
- ``\hat{\lambda}_{12} = (\hat{\omega}_e^2 - \hat{\sigma}_e^2)/2`` is the one-sided long-run covariance adjustment

Because residuals are estimated rather than observed, ``t_{\hat{\gamma}}`` and ``\hat{Z}_t`` follow non-standard distributions indexed by ``N = k + 1`` integrated variables [mackinnon2010](@cite). Reversing the null hypothesis on a fully modified cointegrating fit (`CointRegModel`), `test_hansen_instability` [hansen1992_instability](@cite) tests constant parameters via the score-fluctuation ``L_c`` statistic, while `test_park_added` [park1990_added](@cite), [park1992](@cite) tests whether ``q_{\text{add}}`` superfluous polynomial time trends are jointly zero:

```math
L_c = \frac{1}{T \hat{\omega}_{u \cdot v}^2}\sum_{t=1}^{T} \hat{S}_t' (Z'Z)^{-1} \hat{S}_t, \qquad H(p, q) = \hat{\gamma}' \Big(\hat{\omega}^2 \big[(Z_{\text{aug}}'Z_{\text{aug}})^{-1}\big]_{AA}\Big)^{-1}\hat{\gamma} \xrightarrow{d} \chi^2(q_{\text{add}})
```

where:
- ``\hat{S}_t = \sum_{i=1}^{t} Z_i \hat{u}_i`` is the partial sum of FMOLS/CCR/DOLS score vectors on ``Z_t = [D_t; X_t]``
- ``\hat{\omega}_{u \cdot v}^2`` is the conditional long-run residual variance of the cointegrating regression
- ``\hat{\gamma}`` denotes the coefficients on superfluous normalized powers ``(t/T)^{p+1}, \dots, (t/T)^{p + q_{\text{add}}}`` indexed by block ``A``

## Empirical Usage

### Engle-Granger Residual Testing

`test_engle_granger` accepts either `(y, X)` or a single matrix `Y` whose first column is the dependent variable. Comparing `:bic` lag selection against `:aic` on the Danish money-demand system [johansen_juselius1990](@cite) checks sensitivity to augmenting lag length in small samples:

```@example residual_cointegration
r_eg_bic = test_engle_granger(y_lrm, X_den; trend=:constant, lags=:bic)
report(r_eg_bic)
```

### Phillips-Ouliaris Semiparametric Testing

Because `test_phillips_ouliaris` replaces parametric lag augmentation with a kernel long-run variance estimator (`:bartlett`, `:parzen`, or `:qs`) and data-driven bandwidths [andrews1991](@cite), it avoids lag-truncation misspecification when residuals contain moving-average dynamics. Checking sensitivity with the quadratic spectral kernel (`kernel=:qs`, `bandwidth=:andrews`):

```@example residual_cointegration
r_po_qs = test_phillips_ouliaris(y_lrm, X_den; trend=:constant, kernel=:qs, bandwidth=:andrews)
report(r_po_qs)
```

### Park Superfluous-Trends Confirmatory Test

Under a spurious regression with ``I(1)`` errors, superfluous deterministic powers of time absorb stochastic drift and produce a large ``\chi^2(q_{\text{add}})`` Wald statistic; under genuine cointegration, ``H(p, q)`` remains small [park1990_added](@cite). Evaluating `test_park_added` on the FMOLS money-demand regression `cm_den` [phillips_hansen1990](@cite) complements `test_hansen_instability`:

```@example residual_cointegration
r_pk = test_park_added(cm_den; q_add=2, kernel=:bartlett)
report(r_pk)
```

Together, `test_hansen_instability` and `test_park_added` fail to reject stable cointegration, corroborating the single-equation residual tests and the Johansen system rank analysis ([System Cointegration Tests](@ref johansen_cointegration)). When regressors mix ``I(0)`` and ``I(1)`` orders, apply `test_bounds` documented on [Autoregressive Distributed Lag Models](@ref ardl).

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `trend` | `Symbol` | `:constant` | Deterministic terms in the first-stage cointegrating regression (`:none`, `:constant`, or `:trend`). |
| `lags` | `Union{Int,Symbol}` | `:aic` | Augmenting lag order for `test_engle_granger`, or automatic selection via `:aic` or `:bic`. |
| `max_lags` | `Union{Int,Nothing}` | `nothing` | Upper bound for IC lag selection in `test_engle_granger` (defaults to ``\lfloor 12(T/100)^{1/4}\rfloor``). |
| `kernel` | `Symbol` | `:bartlett` | HAC long-run variance kernel (`:bartlett`, `:parzen`, `:qs`) for `test_phillips_ouliaris` and `test_park_added`. |
| `bandwidth` | `Any` | `:auto` | Truncation bandwidth for `test_phillips_ouliaris` and `test_park_added` (`:auto` resolves to ``\lfloor 4(T/100)^{1/4}\rfloor``; also accepts `:nw`, `:andrews`, `:nw94`, or a numeric lag). |
| `q_add` | `Int` | `2` | Number of superfluous polynomial trend terms added in `test_park_added`. |

## Stored Results

| Result Type | Key Fields | Accessors |
|---|---|---|
| `EngleGrangerResult{T}` | `statistic::T`, `pvalue::T`, `lags::Int`, `regression::Symbol`, `k::Int`, `N::Int`, `nobs::Int` | `report`, `plot_result`, `pvalue`, `nobs`, `Tables.columntable` |
| `PhillipsOuliarisResult{T}` | `statistic::T` (``\hat{Z}_t``), `pvalue::T`, `z_alpha::T`, `z_alpha_pvalue::T`, `regression::Symbol`, `kernel::Symbol`, `bandwidth::T`, `k::Int`, `N::Int`, `nobs::Int` | `report`, `plot_result`, `pvalue`, `nobs`, `Tables.columntable` |
| `HansenInstabilityResult{T}` | `statistic::T` (``L_c``), `pvalue::T`, `regression::Symbol`, `trend::Symbol`, `nparam::Int`, `k::Int`, `nobs::Int` | `report`, `plot_result`, `pvalue`, `nobs`, `Tables.columntable` |
| `ParkAddedResult{T}` | `statistic::T` (``H(p,q)``), `pvalue::T`, `q_add::Int`, `base_order::Int`, `regression::Symbol`, `trend::Symbol`, `k::Int`, `nobs::Int` | `report`, `plot_result`, `pvalue`, `nobs`, `Tables.columntable` |

## Methodology

### Response Surface Calibration

`test_engle_granger` and the ``\hat{Z}_t`` statistic of `test_phillips_ouliaris` evaluate asymptotic and finite-sample p-values via the MacKinnon cointegration response surfaces [mackinnon2010](@cite) indexed by ``N = k + 1`` integrated variables rather than univariate ADF tables. For ``\hat{Z}_\alpha`` and Hansen's ``L_c``, p-values interpolate Monte Carlo bracketing critical-value tables indexed by deterministic case and regressor count ``k``.

### Confirmatory Testing Discipline

Single-equation tests normalize on ``y_t`` and assume at most one cointegrating relation. Combining a no-cointegration test (`test_engle_granger` or `test_phillips_ouliaris`) with a cointegration-null test (`test_hansen_instability` or `test_park_added`) after `estimate_cointreg` [phillips_hansen1990](@cite) separates genuine stable equilibria from spurious regressions and structural breaks.

### Error Diagnostics

- `DimensionMismatch`: raised when `length(y)` differs from `size(X, 1)`.
- `ArgumentError`: raised for invalid `trend` or `kernel` symbols, `q_add < 1`, non-finite observations, constant series, or insufficient sample length.
- `SingularSystemError <: MacroModelError`: raised when the cointegrating regression or auxiliary residual regression design is rank deficient.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [System Cointegration Tests](@ref johansen_cointegration), [Regime-Shift Cointegration Tests](@ref regime_shift_cointegration), [Single-Equation Cointegrating Regression](@ref cointegrating_regression), [Autoregressive Distributed Lag Models](@ref ardl), [Hypothesis Testing API](@ref api_teststat).
