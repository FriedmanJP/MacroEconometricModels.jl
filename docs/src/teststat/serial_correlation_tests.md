# [Serial Correlation Diagnostics](@id serial_correlation_tests)

Autocorrelated regression or time-series residuals signal omitted dynamic structure, invalidate classical OLS standard errors, and render dynamic models with lagged dependent variables inconsistent. This page documents portmanteau autocorrelation tests (`test_ljung_box`, `test_box_pierce`), the Durbin–Watson first-order statistic (`test_durbin_watson`), the Breusch–Godfrey Lagrange multiplier test (`test_breusch_godfrey`), and multivariate Granger non-causality tests (`test_granger`, `test_granger_all`).

```@setup serial_correlation_tests
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(202651)

# Quarterly U.S. macro series from FRED-QD: GDP growth, CPI inflation, federal funds rate
qd = load_example(:fred_qd)
gdp_raw = to_vector(qd, "GDPC1")
cpi_raw = to_vector(qd, "CPIAUCSL")
ffr_raw = to_vector(qd, "FEDFUNDS")
unr_raw = to_vector(qd, "UNRATE")
valid = .!isnan.(gdp_raw) .& .!isnan.(cpi_raw) .& .!isnan.(ffr_raw) .& .!isnan.(unr_raw)
dgdp = 400.0 .* diff(log.(gdp_raw[valid]))
infl = 400.0 .* diff(log.(cpi_raw[valid]))
ffr  = ffr_raw[valid][2:end]
dunr = diff(unr_raw[valid])

# Static Phillips-curve OLS regression (prone to persistent residual serial correlation)
X_pc = hcat(ones(length(infl)), dunr)
m_pc = estimate_reg(infl, X_pc; varnames=["const", "d_unrate"])
e_pc = residuals(m_pc)

# Three-variable monetary VAR(2) for residual whitening and Granger causality
Y_var = hcat(dgdp, infl, ffr)
m_var = estimate_var(Y_var, 2)
e_var_gdp = residuals(m_var)[:, 1]
```

## Syntax

```julia
# Portmanteau and first-order residual autocorrelation tests
r_lb = test_ljung_box(y; lags=0, fitdf=0)
r_bp = test_box_pierce(y; lags=0, fitdf=0)
r_dw = test_durbin_watson(resid)

# Breusch-Godfrey LM test (valid with lagged dependent variables)
r_bg = test_breusch_godfrey(m::RegModel; lags=1)
r_bg = test_breusch_godfrey(resid, X; lags=1)

# Multivariate Granger non-causality tests (VARModel and VECMModel)
r_gr = test_granger(model::VARModel, cause, effect)
r_ga = test_granger_all(model::VARModel)
```

## Quick Start

Test residuals of the static U.S. Phillips-curve regression `m_pc` for higher-order serial correlation using `test_breusch_godfrey`:

```@example serial_correlation_tests
r_bg = test_breusch_godfrey(m_pc; lags=4)
report(r_bg)
```

Cross-check with the Ljung–Box portmanteau statistic on `e_pc`:

```@example serial_correlation_tests
r_lb = test_ljung_box(e_pc; lags=8)
report(r_lb)
```

Evaluate first-order autocorrelation with `test_durbin_watson`:

```@example serial_correlation_tests
r_dw = test_durbin_watson(e_pc)
report(r_dw)
```

## Model Specification

For a residual sequence ``\hat{e}_1, \dots, \hat{e}_n`` with sample autocorrelations ``\hat{\rho}_k = \sum_{t=k+1}^{n}\hat{e}_t \hat{e}_{t-k} / \sum_{t=1}^{n}\hat{e}_t^2``, `test_box_pierce` (Box and Pierce 1970) and the finite-sample variance-adjusted `test_ljung_box` (Ljung and Box 1978) test joint white noise ``H_0\colon \rho_1 = \dots = \rho_h = 0``, while `test_durbin_watson` (Durbin and Watson 1950) tests lag-1 correlation:

```math
Q_{\text{LB}} = n(n + 2)\sum_{k=1}^{h}\frac{\hat{\rho}_k^2}{n - k} \sim \chi^2(h - \text{fitdf}), \qquad Q_{\text{BP}} = n\sum_{k=1}^{h}\hat{\rho}_k^2 \sim \chi^2(h - \text{fitdf}), \qquad \text{DW} = \frac{\sum_{t=2}^{n}(\hat{e}_t - \hat{e}_{t-1})^2}{\sum_{t=1}^{n}\hat{e}_t^2}
```

where:
- ``h = \text{lags}`` is the maximum lag tested (`0` defaults to ``\min(n - 1, \operatorname{round}(10\log_{10} n))``)
- `fitdf` subtracts estimated ARMA parameter degrees of freedom when testing fitted time-series residuals
- ``\text{DW} \approx 2(1 - \hat{\rho}_1)`` lies near `2` under no lag-1 autocorrelation, below `2` under positive correlation, and above `2` under negative correlation

Because the Durbin–Watson statistic is biased toward 2 when regressors include lagged dependent variables, `test_breusch_godfrey` [breusch1978](@cite), [godfrey1978](@cite) regresses ``\hat{e}_t`` on ``(X_t, \hat{e}_{t-1}, \dots, \hat{e}_{t-p})`` (zero-padded for initial periods), and in multivariate VAR systems `test_granger` [granger1969](@cite) tests whether all ``p`` lags of a cause variable (or block ``C``) are jointly zero in the effect equation:

```math
\text{LM}_{\text{BG}} = n R_{\text{aux}}^2 \sim \chi^2(p), \qquad W_{\text{Granger}} = \hat{\theta}' \hat{V}_{\theta}^{-1} \hat{\theta} \sim \chi^2(p \cdot |C|)
```

where:
- ``R_{\text{aux}}^2`` is the centered coefficient of determination from the auxiliary regression of ``\hat{e}_t`` on ``X_t`` and ``p`` lagged residuals (`test_breusch_godfrey` also computes the exact finite-sample ``F``-statistic in `f_stat`)
- ``\hat{\theta}`` stacks the ``p`` lag coefficients from cause set ``C`` in the effect equation of a ``\text{VAR}(p)`` [lutkepohl2005](@cite)
- ``\hat{V}_\theta`` is the corresponding block of the VAR parameter covariance matrix

## Empirical Usage

### Portmanteau Verification After Dynamic Modeling

Static macro regressions like `m_pc` omit inflation persistence, so `test_breusch_godfrey`, `test_ljung_box`, and `test_durbin_watson` all strongly reject white-noise errors. Fitting the three-variable monetary `VAR(2)` (`m_var` on FRED-QD [mccracken_ng2020](@cite)) absorbs the lagged dynamics; checking the GDP-growth equation residuals with `test_ljung_box` and `test_box_pierce` using `fitdf=2` verifies whether residual autocorrelation has been removed:

```@example serial_correlation_tests
r_lb_var = test_ljung_box(e_var_gdp; lags=8, fitdf=2)
report(r_lb_var)
```

```@example serial_correlation_tests
r_bp_var = test_box_pierce(e_var_gdp; lags=8, fitdf=2)
report(r_bp_var)
```

### Multivariate Granger Non-Causality

In the three-variable monetary `VAR(2)` (`[dgdp, infl, ffr]`), `test_granger` evaluates whether lagged federal funds rate movements (`cause = 3`) carry incremental predictive content for real GDP growth (`effect = 1`), and whether a block of variables (`cause = [2, 3]`) jointly Granger-causes output growth [granger1969](@cite), [hamilton1994](@cite):

```@example serial_correlation_tests
r_g31 = test_granger(m_var, 3, 1)
report(r_g31)
```

```@example serial_correlation_tests
r_gblk = test_granger(m_var, [2, 3], 1)
report(r_gblk)
```

`test_granger_all(m_var)` returns the full ``n \times n`` matrix of pairwise `GrangerCausalityResult` objects for every ordered `(cause, effect)` pair (`test_granger` also dispatches on `VECMModel` for short-run and long-run causality).

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `lags` | `Int` | `0` (`test_ljung_box`, `test_box_pierce`), `1` (`test_breusch_godfrey`) | Number of autocorrelation lags tested (`0` selects ``\min(n - 1, \operatorname{round}(10\log_{10} n))``). |
| `fitdf` | `Int` | `0` | Estimated ARMA parameter count subtracted from ``\chi^2`` degrees of freedom in `test_ljung_box` and `test_box_pierce`. |

## Stored Results

| Result Type | Key Fields | Accessors |
|---|---|---|
| `LjungBoxResult{T}` | `statistic::T`, `pvalue::T`, `df::Int`, `lags::Int`, `nobs::Int` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `BoxPierceResult{T}` | `statistic::T`, `pvalue::T`, `df::Int`, `lags::Int`, `nobs::Int` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `DurbinWatsonResult{T}` | `statistic::T`, `pvalue::T`, `nobs::Int` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `RegDiagnosticResult{T}` (`test_breusch_godfrey`) | `test_name::String`, `h0::String`, `statistic::T`, `pvalue::T`, `df::T`, `f_stat::T`, `f_pvalue::T`, `f_df::Tuple{T,T}`, `aux_r2::T`, `n::Int` | `report`, `pvalue`, `nobs`, `Tables.columntable` |
| `GrangerCausalityResult{T}` | `statistic::T`, `pvalue::T`, `df::Int`, `cause::Union{Int,Vector{Int}}`, `effect::Int`, `n::Int`, `p::Int`, `nobs::Int`, `test_type::Symbol` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |

## Methodology

### Auxiliary QR Projections

`test_breusch_godfrey` constructs the augmented auxiliary matrix ``[X, \hat{e}_{-1}, \dots, \hat{e}_{-p}]`` and prunes linearly dependent columns via column-pivoted QR before computing ``R_{\text{aux}}^2``, the asymptotic ``\chi^2(p)`` LM statistic, and the exact finite-sample ``F(p, n - k - p)`` statistic [breusch1978](@cite), [godfrey1978](@cite). For `test_ljung_box` and `test_box_pierce`, setting `fitdf > 0` adjusts the null degrees of freedom to ``h - \text{fitdf}`` after fitting ``\text{ARMA}(p, q)`` residuals.

### Granger Wald Inference

`test_granger` extracts the subvector of lag coefficients corresponding to the candidate cause index (or vector of indices) in the effect equation and evaluates the Wald quadratic form against ``\chi^2(p\cdot |C|)`` [lutkepohl2005](@cite). Because Granger causality is predictive rather than structural, interpret significant results alongside structural identification ([Zero-Restriction SVAR](@ref svar_zero_restrictions)).

### Error Diagnostics

- `ArgumentError`: raised when `lags < 0` (`lags < 1` in `test_breusch_godfrey`), `lags >= n`, `fitdf >= lags` in portmanteau tests, `cause == effect` or out-of-bounds variable indices in `test_granger`, or non-finite residual values are provided.
- `DimensionMismatch`: raised when `length(resid)` differs from `size(X, 1)` in the two-argument `test_breusch_godfrey(resid, X)` call.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Heteroskedasticity Diagnostics](@ref heteroskedasticity_tests), [Functional Form Diagnostics](@ref functional_form_tests), [Autocorrelation Analysis](@ref autocorrelation), [Reduced-Form Vector Autoregression](@ref var), [Hypothesis Testing API](@ref api_teststat).
