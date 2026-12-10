# [Autoregressive Distributed Lag Models](@id ardl)

Autoregressive distributed lag models (`estimate_ardl`) estimate single-equation dynamic levels regressions accommodating arbitrary mixtures of ``I(0)`` and ``I(1)`` regressors without prior unit-root pretesting. This page documents common-sample information-criterion lag selection, delta-method long-run multipliers (`long_run`), conditional error-correction re-parameterization (`ecm_form`), and the Pesaran–Shin–Smith bounds test (`test_bounds`).

```@setup ardlgrp
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(2026)

# Johansen and Juselius (1990) Danish quarterly money-demand dataset (1974Q1-1987Q3),
# standardized across variables so log balances and interest yields share a common scale
dk = load_example(:denmark)
dk_cols = ["LRM", "LRY", "IBO", "IDE"]
M_raw = to_matrix(dk[:, dk_cols])
M_std = (M_raw .- mean(M_raw; dims=1)) ./ std(M_raw; dims=1)
dk_std = TimeSeriesData(M_std; varnames=dk_cols, dates=dk.dates)
y_dk = dk_std[:, ["LRM"]]
X_dk = dk_std[:, ["LRY", "IBO", "IDE"]]
```

## Syntax

```julia
# Levels ARDL(p; q1, ..., qk) with fixed or IC-selected lag orders
m  = estimate_ardl(y, X; p=:auto, q=:auto, max_p=4, max_q=4, ic=:aic,
                   case=3, xnames=nothing, yname="y",
                   collinearity=:omit, dates=nothing)

# Long-run multipliers, conditional ECM parameters, and PSS bounds test
lr = long_run(m)
ec = ecm_form(m)
bt = test_bounds(m; case=m.case, alpha=0.05, cv_source=:pss)
```

`estimate_ardl` accepts plain vectors and matrices as well as `TimeSeriesData` containers, forwarding variable labels (`yname`, `xnames`) and date spans automatically when containers are supplied.

## Quick Start

Estimate a BIC-selected Danish money-demand `ARDL` equation linking standardized log real money (`LRM`) to standardized log real income (`LRY`), the government bond yield (`IBO`), and the deposit interest rate (`IDE`) from [johansen_juselius1990](@citet) (standardizing across variables places log balances and decimal interest rates on a comparable numerical scale for multi-lag levels estimation):

```@example ardlgrp
m_dk = estimate_ardl(y_dk, X_dk; p=:auto, q=:auto, max_p=2, max_q=2, ic=:bic, case=3)
report(m_dk)
```

Run the Pesaran–Shin–Smith bounds test (`test_bounds`) to test for a long-run level relationship across the mixed ``I(0)/I(1)`` regressors:

```@example ardlgrp
bt_dk = test_bounds(m_dk; alpha=0.05)
report(bt_dk)
```

## Model Specification

An `ARDL(p; q₁, …, q_k)` specification [pesaran_shin1999](@cite), [pesaran_shin_smith2001](@cite) regresses ``y_t`` on its own lags and current plus lagged levels of ``k`` forcing variables:

```math
y_t = c + \delta t + \sum_{i=1}^{p} \varphi_i\, y_{t-i} + \sum_{j=1}^{k} \sum_{\ell=0}^{q_j} \beta_{j\ell}\, x_{j,t-\ell} + u_t
```

where:
- ``c`` and ``\delta t`` enter according to the Pesaran–Shin–Smith deterministic `case` ``\in \{1, 2, 3, 4, 5\}`` (Case I: none; Case II: restricted intercept; Case III: unrestricted intercept; Case IV: unrestricted intercept with restricted linear trend; Case V: unrestricted intercept and linear trend)
- ``p \ge 1`` is the autoregressive lag order and ``q_j \ge 0`` is the distributed-lag order for regressor ``j``
- ``u_t`` is a serially uncorrelated conditional innovation over the effective sample ``t = \max(p, \max_j q_j) + 1, \dots, N``

Rewriting the levels equation in conditional error-correction (ECM) form separates short-run dynamics from the equilibrium long-run multipliers:

```math
\Delta y_t = c + \delta t + \alpha \Bigl(y_{t-1} - \sum_{j=1}^{k} \theta_j x_{j,t-1}\Bigr) + \sum_{i=1}^{p-1} \psi_i \Delta y_{t-i} + \sum_{j=1}^{k} \sum_{\ell=0}^{q_j - 1} \pi_{j\ell} \Delta x_{j,t-\ell} + u_t
```

where:
- ``\alpha = \sum_{i=1}^{p} \varphi_i - 1 < 0`` is the error-correction speed of adjustment returned by `ecm_form(m)`
- ``\theta_j = \bigl(\sum_{\ell=0}^{q_j} \beta_{j\ell}\bigr) / \bigl(1 - \sum_{i=1}^{p} \varphi_i\bigr)`` is the long-run level multiplier for regressor ``j`` returned by `long_run(m)` with delta-method standard errors
- `test_bounds(m)` tests the joint null ``H_0: \alpha = 0`` and ``\sum_{\ell=0}^{q_j} \beta_{j\ell} = 0`` for all ``j`` (plus the restricted intercept in Case II or restricted trend in Case IV) via a Wald ``F``-statistic and evaluates the Dickey–Fuller-type ``t``-ratio on ``\alpha``

## Empirical Usage

### Long-Run Multipliers

Calling `long_run(m_dk)` extracts the standalone `ARDLLongRun` object holding the equilibrium elasticities ``\hat{\theta}_j``, their delta-method standard errors, and the adjustment denominator ``1 - \sum_i \hat{\varphi}_i``:

```@example ardlgrp
lr_dk = long_run(m_dk)
report(lr_dk)
```

In Danish money demand, `LRY` carries a strongly positive long-run income response, `IBO` enters negatively as the opportunity cost of holding M2 relative to government bonds, and `IDE` enters positively as the own return on money deposits. The error-correction helper `ecm_form(m_dk)` exposes `(alpha, alpha_se, alpha_t, longrun)` directly for downstream programming without re-estimating the model.

### Deterministic Cases

Choice of deterministic `case` governs both the regression design and the applicable critical-value bounds table. Restricting the intercept to lie inside the cointegrating relation (`case=2`) tightens the ``F``-bounds and leaves the bounds ``t``-test undefined (`t_decision == :undefined`), whereas adding an unrestricted linear trend (`case=5`) widens both bounds:

```@example ardlgrp
m_case2 = estimate_ardl(y_dk, X_dk; p=m_dk.p, q=m_dk.q, case=2)
bt_case2 = test_bounds(m_case2; alpha=0.05)
report(bt_case2)
```

```@example ardlgrp
m_case4 = estimate_ardl(y_dk, X_dk; p=m_dk.p, q=m_dk.q, case=4)
bt_case4 = test_bounds(m_case4; alpha=0.05)
report(bt_case4)
```

Comparing `bt_dk` (Case III), `bt_case2` (Case II), and `bt_case4` (Case IV) checks robustness of the cointegration conclusion to alternative trend specifications. When the bounds ``F``-statistic exceeds the ``I(1)`` upper bound and (in Cases I, III, V) the ``t``-statistic is more negative than the ``I(1)`` ``t``-bound, both tests confirm a non-degenerate level relationship.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `p` | `Union{Symbol,Integer}` | `:auto` | Autoregressive lag order (``p \ge 1``) or `:auto` for common-sample IC selection |
| `q` | `Union{Symbol,Integer,AbstractVector}` | `:auto` | Distributed-lag order(s): `:auto`, scalar `Int` applied to all regressors, or length-``k`` vector |
| `max_p` | `Int` | `4` | Upper bound on `p` when `p=:auto` |
| `max_q` | `Int` | `4` | Upper bound on each ``q_j`` when `q=:auto` |
| `ic` | `Symbol` | `:aic` | Information criterion for lag grid selection: `:aic` or `:bic` |
| `case` | `Int` | `3` | Pesaran–Shin–Smith deterministic case ``\in \{1, 2, 3, 4, 5\}`` |
| `xnames` | `Union{Nothing,Vector{String}}` | `nothing` | Regressor labels (defaults to `["x1", ..., "xk"]` or `TimeSeriesData` names) |
| `yname` | `AbstractString` | `"y"` | Dependent-variable label |
| `collinearity` | `Symbol` | `:omit` | Handling of linearly dependent design columns: `:omit` or `:error` |
| `dates` | `Union{Nothing,Vector{String}}` | `nothing` | Optional date labels of length ``N`` aligned with `y` |
| `alpha` | `Real` | `0.05` | Decision significance level in `test_bounds` (`0.10`, `0.05`, `0.025`, or `0.01`) |
| `cv_source` | `Symbol` | `:pss` | Bounds critical-value source (`:pss` asymptotic tables) |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `ARDLModel{T}` | `y`, `X`, `coef`, `vcov`, `residuals`, `fitted`, `p`, `q`, `case`, `trend`, `ssr`, `sigma2`, `loglik`, `aic`, `bic`, `n`, `K`, `ar_idx`, `x_idx`, `det_idx`, `intercept_col`, `trend_col`, `coefnames`, `xnames`, `yname`, `selected`, `ic`, `longrun`, `omitted`, `dates` | `report`, `coef`, `vcov`, `stderror`, `confint`, `residuals`, `predict`, `nobs`, `dof`, `dof_residual`, `loglikelihood`, `aic`, `bic`, `long_run`, `ecm_form`, `test_bounds`, `plot_result` |
| `ARDLLongRun{T}` | `theta`, `se`, `denom`, `varnames` | `report`, `confint`, `plot_result` |
| `ARDLBoundsTest{T}` | `fstat`, `tstat`, `k`, `case`, `cv_source`, `levels`, `f_lower`, `f_upper`, `t_lower`, `t_upper`, `level`, `f_decision`, `t_decision`, `n` | `report`, `plot_result` |

## Methodology

### Common-Sample Lag Selection

When `p=:auto` or `q=:auto`, `estimate_ardl` evaluates every lag combination ``(p, q_1, \dots, q_k) \in \{1, \dots, \text{max\_p}\} \times \{0, \dots, \text{max\_q}\}^k`` on the common effective sample starting at ``\max(\text{max\_p}, \text{max\_q}) + 1`` so Gaussian AIC and BIC values are strictly comparable across lag lengths. Once the minimizing order is chosen, the winning specification is refit by OLS on its own full effective sample ``\max(p, \max_j q_j) + 1, \dots, N``.

Because the ECM is an exact linear re-parameterization of the levels ARDL, `ecm_form` recovers ``\hat{\alpha} = \sum_i \hat{\varphi}_i - 1`` and its standard error directly from the OLS covariance matrix ``\hat{V}`` without re-estimation. `long_run` applies the delta method to ``\theta_j = (\sum_\ell \beta_{j\ell}) / (1 - \sum_i \varphi_i)``, with gradient entries ``1 / (1 - \sum_i \hat{\varphi}_i)`` on ``\beta_{j\ell}`` and ``(\sum_\ell \hat{\beta}_{j\ell}) / (1 - \sum_i \hat{\varphi}_i)^2`` on ``\varphi_i``.

`test_bounds` embeds the exact asymptotic critical-value bounds of [pesaran_shin_smith2001](@citet) (Tables CI(i)–CI(v) for ``F`` and CII(i), CII(iii), CII(v) for ``t``) across ``k \in \{1, \dots, 10\}`` forcing variables. Because the null distribution is a non-standard functional of Brownian motion, no p-value is computed; inference classifies outcomes strictly as `:cointegrated`, `:not_cointegrated`, or `:inconclusive` (and `:undefined` for ``t`` in Cases II and IV). Small-sample finite-``T`` tables of [narayan2005](@citet) are not bundled (`cv_source=:narayan` throws an informative error).

### Error Diagnostics

- `SingularSystemError`: raised when all columns of the levels design matrix are linearly dependent, or when collinearity is detected under `collinearity=:error`.
- `ArgumentError`: raised on mismatched `y`, `X`, `xnames`, or `dates` lengths, `case` outside `1:5`, `ic` not `:aic` or `:bic`, `p < 1`, `q < 0`, insufficient sample size relative to lags and coefficients, `k` outside `1:10` in `test_bounds`, invalid `alpha` not in `[0.10, 0.05, 0.025, 0.01]`, or unsupported `cv_source` (including `:narayan`).

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Nonlinear ARDL Models](@ref nardl), [Single-Equation Cointegrating Regression](@ref cointegrating_regression), [Pooled Mean Group Models](@ref pooled_mean_group), [Johansen Cointegration Test](@ref johansen_cointegration), [Macroeconomic Benchmark Datasets](@ref macroeconomic_datasets), [Univariate Time Series API](@ref api_timeseries).
