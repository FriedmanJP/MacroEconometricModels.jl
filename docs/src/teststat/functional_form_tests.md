# [Functional Form Diagnostics](@id functional_form_tests)

Linear regression and autoregressive models assume additive functional form, independent innovations after dynamic filtering, well-conditioned regressors, and absence of dominant high-leverage outliers. This page documents Ramsey's RESET specification test (`test_reset`), the BDS nonlinear independence test (`test_bds`), multicollinearity and observation-influence diagnostics (`vif`, `influence_stats`), and nested-model likelihood-ratio and Lagrange-multiplier tests (`test_lr`, `test_lm`).

```@setup functional_form_tests
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(202654)

# Benchmark 1: Mroz (1987) working women's log-wage regression (N = 428)
cs_col(d::CrossSectionData, name::AbstractString) =
    d.data[:, findfirst(==(name), d.varnames)]
mroz = load_example(:mroz)
mroz_w = dropna(mroz; vars=["lwage", "educ", "exper", "expersq", "age"])
y_w = cs_col(mroz_w, "lwage")
educ_c  = (cs_col(mroz_w, "educ") .- 12.0) ./ 4.0
exper_d = (cs_col(mroz_w, "exper") .- 13.0) ./ 10.0
exper_d2 = exper_d .^ 2
X_lin  = hcat(ones(length(y_w)), educ_c, exper_d)
X_quad = hcat(X_lin, exper_d2)
m_lin  = estimate_reg(y_w, X_lin;  varnames=["const", "educ_c", "exper_d"])
m_quad = estimate_reg(y_w, X_quad; varnames=["const", "educ_c", "exper_d", "exper_d2"])

# Benchmark 2: FRED-QD quarterly U.S. real GDP growth (T = 267 >= 200 for BDS)
qd = load_example(:fred_qd)
gdpc1 = filter(!isnan, to_vector(qd, "GDPC1"))
dgdp = 400.0 .* diff(log.(gdpc1))
ar1 = estimate_ar(dgdp, 1; method=:mle)
ar2 = estimate_ar(dgdp, 2; method=:mle)
e_ar2 = residuals(ar2)
```

## Syntax

```julia
# Omitted nonlinearity and neglected nonlinear dependence
r_rs  = test_reset(m::RegModel; powers=2:4)
r_bds = test_bds(y_or_model; m=2:6, eps_frac=0.7, n_boot=0,
                 seed=nothing, rng=Random.default_rng())

# Multicollinearity and observation influence (RegModel)
v     = vif(m::RegModel)
inf   = influence_stats(m::RegModel)

# Nested-model likelihood ratio and score tests
r_lr  = test_lr(m1, m2)
r_lm  = test_lm(m1, m2)
```

## Quick Start

Test the linear Mincer wage specification `m_lin` (`lwage ~ educ + exper` on `:mroz` [mroz1987](@cite)) for omitted nonlinear terms using Ramsey's RESET test (`test_reset`):

```@example functional_form_tests
report(test_reset(m_lin; powers=2:3))
```

Test the AR(2) residuals of U.S. quarterly real GDP growth (``T = 267 \ge 200``) for neglected nonlinear dependence via `test_bds`:

```@example functional_form_tests
report(test_bds(e_ar2; m=2:5, eps_frac=0.7))
```

Compare nested AR(1) and AR(2) maximum-likelihood fits on U.S. GDP growth with `test_lr`:

```@example functional_form_tests
report(test_lr(ar1, ar2))
```

## Model Specification

Ramsey's RESET test [ramsey1969](@cite) augments a linear regression ``y = X\beta + u`` with integer powers ``\hat{y}^2, \dots, \hat{y}^P`` of the OLS fitted values and tests their joint exclusion. For time-series residuals, the Brock–Dechert–Scheinkman–LeBaron (BDS) test [bds1996](@cite), [brock_hsieh_lebaron1991](@cite) tests i.i.d. independence against general nonlinear, chaotic, or ARCH-type dependence by comparing the ``m``-dimensional correlation integral ``C_m(\varepsilon)`` against ``C_1(\varepsilon)^m``:

```math
y_i = x_i'\beta + \sum_{p \in \mathcal{P}} \gamma_p \hat{y}_i^p + v_i, \qquad w_m(\varepsilon) = \frac{\sqrt{T}\big(C_m(\varepsilon) - C_1(\varepsilon)^m\big)}{\hat{\sigma}_m(\varepsilon)} \xrightarrow{d} \mathcal{N}(0, 1)
```

where:
- ``\mathcal{P} = \text{powers}`` (default `2:4`) specifies the fitted-value polynomial orders tested via an exact ``F``-test and ``n R^2`` LM statistic
- ``C_m(\varepsilon) = \frac{2}{T_m(T_m - 1)}\sum_{1 \le s < t \le T_m} \mathbf{1}\{\|y_t^m - y_s^m\|_\infty < \varepsilon\}`` counts ``m``-history pairs within ``\ell_\infty`` radius ``\varepsilon = \text{eps\_frac}\cdot\hat{\sigma}``
- ``\hat{\sigma}_m(\varepsilon)`` is the exact U-statistic asymptotic standard deviation under i.i.d. independence

To assess design-matrix conditioning and influential observations, `vif` computes ``\text{VIF}_j = (1 - R_j^2)^{-1}`` for each non-intercept regressor and `influence_stats` computes hat leverages ``h_{ii}``, externally studentized residuals, DFFITS, DFBETAS, and Cook's distance ``D_i`` [cook1977](@cite), [belsley_kuh_welsch1980](@cite). For nested parametric models differing by ``q = \text{dof}_U - \text{dof}_R`` restrictions, `test_lr` [wilks1938](@cite), [neyman_pearson1933](@cite) and `test_lm` [rao1948](@cite), [silvey1959](@cite) compute:

```math
D_i = \frac{\hat{e}_i^2}{k \hat{\sigma}^2}\cdot \frac{h_{ii}}{(1 - h_{ii})^2}, \qquad \text{LR} = -2(\ell_R - \ell_U) \sim \chi^2(q), \qquad \text{LM} = s(\hat{\theta}_R)'\big(-H(\hat{\theta}_R)\big)^{-1} s(\hat{\theta}_R) \sim \chi^2(q)
```

where:
- ``h_{ii} = x_i'(X'X)^{-1}x_i`` is the diagonal leverage of observation ``i`` (flagged when ``h_{ii} > 2k/n``)
- ``\ell_R`` and ``\ell_U`` are the restricted and unrestricted maximized log-likelihoods evaluated on identical sample sizes
- ``s(\hat{\theta}_R)`` and ``H(\hat{\theta}_R)`` are the score gradient and Hessian of the unrestricted log-likelihood at the restricted parameter embedding

## Empirical Usage

### Quadratic Specification Check

Adding `expersq` to the Mincer wage equation (`m_quad`) captures diminishing returns to labor-market experience. Re-running `test_reset` confirms whether the quadratic curvature resolves the functional-form misspecification:

```@example functional_form_tests
report(test_reset(m_quad; powers=2:3))
```

### Collinearity Diagnostics

Because `exper` and `expersq` are strongly correlated by construction, `vif(m_quad)` quantifies the resulting variance inflation on each non-intercept coefficient:

```@example functional_form_tests
vif(m_quad)
```

### Observation Influence Diagnostics

`influence_stats(m_quad)` reports summary quantiles and counts of high-leverage (``h_{ii} > 2k/n``) and Cook-influential (``D_i > 4/n``) observations [cook1977](@cite), [belsley_kuh_welsch1980](@cite), complementing visual inspection of OLS residual-versus-leverage panels:

```@example functional_form_tests
report(influence_stats(m_quad))
```

```julia
plot_result(m_quad)
```

![OLS four-panel residual diagnostics](../assets/plots/reg_ols_diagnostics.svg)
![OLS four-panel residual diagnostics (dark)](../assets/plots/reg_ols_diagnostics_dark.svg)

### Lagrange Multiplier Score Comparison

Unlike `test_lr`, which requires fitting both restricted and unrestricted models, `test_lm` [rao1948](@cite) evaluates the unrestricted score and Hessian directly at the restricted MLE. Applying `test_lm` to the nested `ar1` and `ar2` fits on U.S. GDP growth corroborates the likelihood-ratio verdict:

```@example functional_form_tests
report(test_lm(ar1, ar2))
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `powers` | `AbstractVector{Int}` | `2:4` | Integer powers of fitted values ``\hat{y}^p`` (`>= 2`) appended in `test_reset`. |
| `m` | `AbstractVector{Int}` | `2:6` | Embedding dimensions evaluated in `test_bds`. |
| `eps_frac` | `Union{Real,AbstractVector}` | `0.7` | Distance radius multiplier(s) ``\varepsilon = \text{eps\_frac}\cdot\hat{\sigma}`` in `test_bds`. |
| `n_boot` | `Int` | `0` | Permutation-bootstrap replications in `test_bds` (`0` uses asymptotic ``\mathcal{N}(0, 1)`` p-values; recommended positive when ``T < 200``). |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional deterministic integer seed overriding `rng` in `test_bds`. |
| `rng` | `Random.AbstractRNG` | `Random.default_rng()` | Explicit random number generator for the `test_bds` permutation bootstrap. |

## Stored Results

| Result Type | Key Fields | Accessors |
|---|---|---|
| `RegDiagnosticResult{T}` (`test_reset`) | `test_name::String`, `h0::String`, `statistic::T`, `pvalue::T`, `df::T`, `f_stat::T`, `f_pvalue::T`, `f_df::Tuple{T,T}`, `aux_r2::T`, `n::Int` | `report`, `pvalue`, `nobs`, `Tables.columntable` |
| `BDSResult{T}` | `m::Vector{Int}`, `eps::Vector{T}`, `eps_frac::Vector{T}`, `sd::T`, `statistic::Matrix{T}`, `pvalue::Matrix{T}`, `boot_pvalue::Matrix{T}`, `C::Matrix{T}`, `nobs::Int`, `small_sample::Bool`, `bootstrap::Int`, `seed::Int` | `report`, `plot_result`, `pvalue` (minimum cell), `nobs`, `Tables.columntable` |
| `InfluenceStats{T}` | `hat::Vector{T}`, `student_internal::Vector{T}`, `student_external::Vector{T}`, `dffits::Vector{T}`, `cooksd::Vector{T}`, `dfbetas::Matrix{T}`, `sigma::T`, `high_leverage::Vector{Int}`, `influential::Vector{Int}`, `varnames::Vector{String}`, `n::Int`, `k::Int` | `report` |
| `LRTestResult{T}` | `statistic::T`, `pvalue::T`, `df::Int`, `loglik_restricted::T`, `loglik_unrestricted::T`, `dof_restricted::Int`, `dof_unrestricted::Int`, `nobs_restricted::Int`, `nobs_unrestricted::Int` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `LMTestResult{T}` | `statistic::T`, `pvalue::T`, `df::Int`, `score_norm::T`, `dof_restricted::Int`, `dof_unrestricted::Int`, `nobs::Int` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |

## Methodology

### Correlation-Integral Asymptotics

`test_bds` evaluates exact pairwise indicator matrices in ``O(T^2)`` time and computes the exact U-statistic variance components ``K(\varepsilon)`` and ``C_1(\varepsilon)`` [bds1996](@cite). Because the asymptotic ``\mathcal{N}(0, 1)`` distribution exhibits finite-sample skewness below ``T = 200``, `test_bds` sets `small_sample = true` and advises enabling permutation bootstrapping (`n_boot > 0`) on shorter series.

### Nested Model Order Detection

Both `test_lr` and `test_lm` automatically identify the restricted and unrestricted models by comparing `StatsAPI.dof(m1)` and `StatsAPI.dof(m2)`, regardless of argument order. `test_lr` dispatches on any pair of models implementing `loglikelihood`, `dof`, and `nobs` (ensuring identical sample sizes avoids observation-mismatch warnings), while `test_lm` supports nested `AbstractARIMAModel`, `VARModel`, and `AbstractVolatilityModel` pairs (including `ARCHModel` nested inside `GARCHModel`) [silvey1959](@cite).

### Error Diagnostics

- `ArgumentError`: raised when `powers` contains values `< 2` in `test_reset`, `m` has no valid embedding dimensions or `eps_frac <= 0` or zero-variance series in `test_bds`, `dof(m1) == dof(m2)` in `test_lr` or `test_lm`, or `test_lm` receives an unsupported model family pair.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Serial Correlation Diagnostics](@ref serial_correlation_tests), [Heteroskedasticity Diagnostics](@ref heteroskedasticity_tests), [Distributional Goodness-of-Fit Tests](@ref normality_tests), [Least Squares Regression](@ref ols_wls), [ARIMA Models](@ref arima), [Hypothesis Testing API](@ref api_teststat).
