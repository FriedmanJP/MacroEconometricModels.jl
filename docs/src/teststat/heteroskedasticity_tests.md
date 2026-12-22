# [Heteroskedasticity Diagnostics](@id heteroskedasticity_tests)

Non-constant error variance biases conventional OLS covariance estimates in cross-sectional regressions and signals conditional volatility clustering or leverage asymmetry in financial time series. This page documents cross-sectional variance diagnostics (`test_white`, `test_breusch_pagan`, `test_glejser`, `test_harvey`) alongside time-series ARCH and volatility-asymmetry tests (`test_arch_lm`, `test_ljung_box_squared`, `test_sign_bias`).

```@setup heteroskedasticity_tests
using MacroEconometricModels, Statistics

# Cross-sectional benchmark 1: Mroz (1987) working women's log wage regression (N = 428)
mroz = load_example(:mroz)
mroz_sub = dropna(mroz; vars=["lwage", "educ", "exper", "expersq", "nwifeinc"])
y_w = mroz_sub[:, "lwage"]
educ_c   = (mroz_sub[:, "educ"] .- 12.0) ./ 4.0
exper_d  = (mroz_sub[:, "exper"] .- 13.0) ./ 10.0
exper_d2 = exper_d .^ 2
nwife_10 = (mroz_sub[:, "nwifeinc"] .- 20.0) ./ 10.0
X_w = hcat(ones(length(y_w)), educ_c, exper_d, exper_d2, nwife_10)
m_wage = estimate_reg(y_w, X_w; varnames=["const", "educ_c", "exper_d", "exper_d2", "nwife_10"])

# Cross-sectional benchmark 2: U.S. county establishment density (N = 238, Census/BEA/BLS)
cnty = load_example(:us_counties)
y_est = log.(cnty[:, "establishments"] ./ cnty[:, "population"])
X_cnty = hcat(ones(nobs(cnty)), cnty[:, "log_pc_income"],
              cnty[:, "unemp_rate"], log.(cnty[:, "land_area"]))
m_cnty = estimate_reg(y_est, X_cnty;
                      varnames=["const", "log_pc_income", "unemp_rate", "log_land_area"])

# Time-series benchmark: FRB H.10 daily GBP/USD FX log returns (2019..2025, T = 1742)
frb = load_example(:frb_daily)
r_gbp = 100.0 .* diff(log.(frb[:, "DEXUSUK"]))
m_garch = estimate_garch(r_gbp, 1, 1)
```

## Syntax

```julia
# Cross-sectional heteroskedasticity tests (RegModel or resid, X)
r_w  = test_white(m::RegModel; cross_terms=true)
r_bp = test_breusch_pagan(m::RegModel; studentized=true, het_regressors=nothing)
r_gl = test_glejser(m::RegModel)
r_hv = test_harvey(m::RegModel)

# Time-series conditional heteroskedasticity and leverage asymmetry tests
r_al = test_arch_lm(y_or_model, q=5)               # returns (statistic, pvalue, q)
r_q2 = test_ljung_box_squared(z_or_model; lags=10) # returns (statistic, pvalue, lags)
r_sb = test_sign_bias(z_or_model)
```

## Quick Start

Test the Mroz (1987) log-wage regression [mroz1987](@cite) for general quadratic heteroskedasticity using White's test (`test_white`) and Koenker's studentized Breusch–Pagan test (`test_breusch_pagan`):

```@example heteroskedasticity_tests
report(test_white(m_wage; cross_terms=true))
```

```@example heteroskedasticity_tests
report(test_breusch_pagan(m_wage; studentized=true))
```

Diagnose leverage asymmetry in the daily GBP/USD (`DEXUSUK` from `:frb_daily` [frb_h10_h15](@cite)) GARCH(1,1) standardized residuals with `test_sign_bias`:

```@example heteroskedasticity_tests
report(test_sign_bias(m_garch))
```

## Model Specification

In a linear regression ``y = X\beta + u``, cross-sectional heteroskedasticity tests regress a transformation ``g(\hat{u}_i)`` of OLS residuals on variance-driver terms ``Z_i`` under ``H_0\colon \operatorname{Var}(u_i \mid X_i) = \sigma^2``. `test_white` [white1980](@cite) sets ``g(\hat{u}_i) = \hat{u}_i^2`` and takes ``Z_i`` as the unique non-constant levels, squares, and (when `cross_terms=true`) pairwise cross-products of ``X_i``; `test_breusch_pagan` [breusch_pagan1979](@cite), [koenker1981](@cite) tests linear dependence of ``\hat{u}_i^2`` on ``X_i`` (or custom `het_regressors`); `test_glejser` [glejser1969](@cite) regresses ``|\hat{u}_i|`` on ``X_i`` using the joint ``F``-test; and `test_harvey` [harvey1976](@cite) tests multiplicative exponential variance using ``\ln(\hat{u}_i^2)``:

```math
\text{LM}_W = n R_{\hat{u}^2}^2 \sim \chi^2(df_W), \qquad F_G = \frac{R_{|\hat{u}|}^2 / p}{(1 - R_{|\hat{u}|}^2)/(n - p - 1)} \sim F(p, n - p - 1), \qquad \text{LM}_H = n R_{\ln \hat{u}^2}^2 \sim \chi^2(p)
```

where:
- ``R_{\hat{u}^2}^2``, ``R_{|\hat{u}|}^2``, and ``R_{\ln \hat{u}^2}^2`` are centered coefficients of determination from the collinearity-pruned auxiliary regressions on ``df_W`` (or ``p``) non-redundant variance regressors
- `studentized=true` uses Koenker's non-normality-robust ``n R^2`` statistic in `test_breusch_pagan`, whereas `studentized=false` evaluates the Gaussian ``\tfrac{1}{2}\text{ESS}`` form
- `test_harvey` floors ``\hat{u}_i^2`` away from zero before taking logarithms so exact-zero residuals never yield non-finite scores

For conditional volatility clustering in time series, `test_arch_lm` [engle1982](@cite) tests ``q`` lags of squared residuals, `test_ljung_box_squared` tests portmanteau correlation in squared standardized innovations, and `test_sign_bias` [engle_ng1993](@cite) tests negative and positive shock-size leverage effects on squared standardized residuals ``z_t^2``:

```math
\text{ARCH-LM}(q) = (n - q) R_{\varepsilon^2}^2 \sim \chi^2(q), \qquad z_t^2 = c + \phi_1 S_{t-1}^{-} + \phi_2 S_{t-1}^{-} z_{t-1} + \phi_3 S_{t-1}^{+} z_{t-1} + \nu_t
```

where:
- ``R_{\varepsilon^2}^2`` is obtained by regressing ``\varepsilon_t^2`` on ``(1, \varepsilon_{t-1}^2, \dots, \varepsilon_{t-q}^2)``
- ``S_{t-1}^{-} = \mathbf{1}\{z_{t-1} < 0\}`` and ``S_{t-1}^{+} = 1 - S_{t-1}^{-}`` partition prior shocks by sign in [engle_ng1993](@cite)
- The joint test ``H_0\colon \phi_1 = \phi_2 = \phi_3 = 0`` follows ``\chi^2(3)`` and detects leverage asymmetry missed by symmetric GARCH models

## Empirical Usage

### Glejser Scale Test

Test whether residual standard deviation varies linearly with regressors in the Mroz (1987) wage regression `m_wage` via `test_glejser`:

```@example heteroskedasticity_tests
report(test_glejser(m_wage))
```

### Harvey Log-Variance Test

Test for multiplicative exponential variance dependence on the same regression with `test_harvey`:

```@example heteroskedasticity_tests
report(test_harvey(m_wage))
```

When cross-sectional variance tests reject homoskedasticity, re-estimate with HC3 heteroskedasticity-consistent covariance (`cov_type=:hc3` on [Least Squares Regression](@ref ols_wls)).

### County Establishment Density Heteroskedasticity

Spatial and regional cross-sections often display dispersion varying systematically with local income, labor-market slack, and geographic area. Testing a log establishments-per-capita regression on U.S. counties (`:us_counties` [census_cbp_bea_bls](@cite)) demonstrates consistent rejection across `test_breusch_pagan`, `test_glejser`, and `test_harvey`:

```@example heteroskedasticity_tests
report(test_breusch_pagan(m_cnty; studentized=true))
```

```@example heteroskedasticity_tests
report(test_glejser(m_cnty))
```

```@example heteroskedasticity_tests
report(test_harvey(m_cnty))
```

### Conditional ARCH Diagnostics

Before fitting a GARCH model to the daily GBP/USD return series `r_gbp`, `test_arch_lm` tests the raw returns for conditional volatility clustering; afterward, passing the fitted `m_garch` object tests its standardized residuals ``z_t = \hat{\varepsilon}_t / \sqrt{\hat{h}_t}`` to verify whether GARCH(1,1) dynamics removed ARCH effects:

```@example heteroskedasticity_tests
test_arch_lm(r_gbp, 5)
```

```@example heteroskedasticity_tests
test_arch_lm(m_garch, 5)
```

```@example heteroskedasticity_tests
test_ljung_box_squared(m_garch; lags=10)
```

While raw daily FX returns exhibit strong conditional heteroskedasticity, GARCH(1,1) standardized residuals absorb the squared-return autocorrelation. Any remaining asymmetry flagged by `test_sign_bias` motivates asymmetric EGARCH or GJR-GARCH models ([Asymmetric GARCH Models](@ref asymmetric_garch)).

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `cross_terms` | `Bool` | `true` | Include pairwise regressor cross-products ``x_{ij} x_{ik}`` in `test_white` (`false` keeps levels and squares only). |
| `studentized` | `Bool` | `true` | Use Koenker's non-normality-robust ``n R^2`` form (`true`) versus the Gaussian ``\tfrac{1}{2}\text{ESS}`` form (`false`) in `test_breusch_pagan`. |
| `het_regressors` | `Union{Nothing,AbstractMatrix}` | `nothing` | Optional variance-driver matrix for `test_breusch_pagan` (defaults to non-intercept columns of `X`). |
| `lags` | `Int` | `10` | Maximum squared-residual autocorrelation lag in `test_ljung_box_squared`. |

## Stored Results

| Result Type | Key Fields | Accessors |
|---|---|---|
| `RegDiagnosticResult{T}` (`test_white`, `test_breusch_pagan`, `test_glejser`, `test_harvey`) | `test_name::String`, `h0::String`, `statistic::T`, `pvalue::T`, `df::Union{Int,Tuple{Int,Int}}`, `f_stat`, `f_pvalue`, `f_df`, `aux_r2::T`, `n::Int` | `report`, `pvalue`, `nobs`, `Tables.columntable` |
| `SignBiasTestResult{T}` | `sign_bias::T`, `sign_bias_t::T`, `sign_bias_p::T`, `neg_size_t::T`, `neg_size_p::T`, `pos_size_t::T`, `pos_size_p::T`, `joint_statistic::T`, `joint_pvalue::T`, `dof::Int` | `report`, `pvalue`, `dof`, `Tables.columntable` |
| `NamedTuple` (`test_arch_lm`) | `statistic::T`, `pvalue::T`, `q::Int` | Direct field access |
| `NamedTuple` (`test_ljung_box_squared`) | `statistic::T`, `pvalue::T`, `lags::Int` | Direct field access |

## Methodology

### Collinearity Pruning

In regressions containing binary dummy variables or polynomials (such as `exper` and `expersq` in `m_wage`), squaring regressors or forming cross-products in `test_white` produces exact linear dependencies. `test_white`, `test_breusch_pagan`, `test_glejser`, and `test_harvey` automatically drop linearly dependent auxiliary columns via column-pivoted QR factorization and adjust degrees of freedom to the numerical rank of the pruned design matrix. In `test_arch_lm`, squared residuals ``\varepsilon_t^2`` are scaled by their sample mean prior to auxiliary regression so small-unit macroeconomic series never suffer numerical ill-conditioning.

### Harvey Zero-Residual Guard

Because ``\ln(\hat{u}_i^2)`` diverges if an exact interpolation yields ``\hat{u}_i = 0``, `test_harvey` floors ``\hat{u}_i^2`` at a small numerical tolerance before taking logarithms, ensuring finite auxiliary scores.

### Error Diagnostics

- `ArgumentError`: raised when `q < 1` or `n < q + 2` in `test_arch_lm`, `lags < 1` or `n < lags + 2` in `test_ljung_box_squared`, no non-constant variance regressors remain after pruning, or non-finite values occur.
- `DimensionMismatch`: raised when `length(resid)` mismatches `size(X, 1)` or `size(het_regressors, 1)`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Serial Correlation Diagnostics](@ref serial_correlation_tests), [Functional Form Diagnostics](@ref functional_form_tests), [Least Squares Regression](@ref ols_wls), [Standard GARCH Models](@ref arch_garch), [Asymmetric GARCH Models](@ref asymmetric_garch), [Hypothesis Testing API](@ref api_teststat).
