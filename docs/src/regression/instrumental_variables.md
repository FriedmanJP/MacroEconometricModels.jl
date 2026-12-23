# [Instrumental Variables Regression](@id instrumental_variables)

Estimates single-equation linear models with endogenous regressors using the unified k-class instrumental variables family—Two-Stage Least Squares (2SLS), Limited Information Maximum Likelihood (LIML), Fuller's finite-sample modification, and general scalar k-class—paired with first-stage weak-instrument diagnostics, overidentification tests, and weak-instrument-robust Anderson–Rubin inference.

## Syntax

```julia
# k-class IV estimation (matrix or CrossSectionData)
m_iv = estimate_iv(y, X, Z; endogenous=Int[], method=:tsls, k=nothing,
                   fuller_a=1.0, cov_type=:hc1, varnames=nothing, depvar="y")
m_iv = estimate_iv(cs, depvar, exog, endog, instruments; intercept=true,
                   method=:tsls, k=nothing, fuller_a=1.0, cov_type=:hc1)

# Weak-instrument-robust Anderson-Rubin hypothesis test and confidence set
ar_t  = test_anderson_rubin(m_iv, beta0; cov_type=nothing, clusters=nothing)
ar_ci = anderson_rubin_ci(m_iv; conf_level=DEFAULT_CI_MICRO, n_grid=1001,
                          span=20, grid=nothing, cov_type=nothing,
                          clusters=nothing)
```

## Quick Start

Estimate the return to schooling in the Mroz [mroz1987](@cite) working-women sample by 2SLS using parents' schooling (`motheduc`, `fatheduc`) as excluded instruments for endogenous education (`educ`):

```@example iv_reg
using MacroEconometricModels, Random
rng = Xoshiro(20260502)
mroz = load_example(:mroz)
mroz_w = keeprows(mroz, mroz[:, "inlf"] .== 1.0)
m_2sls = estimate_iv(mroz_w, :lwage, [:exper, :expersq], [:educ],
                     [:motheduc, :fatheduc]; cov_type=:hc1)
report(m_2sls)
```

Estimate the same overidentified wage equation with Fuller's bias-reduced k-class estimator (`method = :fuller`, `fuller_a = 1.0`):

```@example iv_reg
m_fuller = estimate_iv(mroz_w, :lwage, [:exper, :expersq], [:educ],
                       [:motheduc, :fatheduc]; method=:fuller, fuller_a=1.0,
                       cov_type=:hc1)
report(m_fuller)
```

## Model Specification

Consider the linear structural equation ``y = X_1 \beta_1 + X_2 \beta_2 + u = X \beta + u`` where ``X_2`` contains ``k_{\text{endog}} \ge 1`` endogenous regressors correlated with ``u``, and ``Z = [X_1 \;\; Z_2] \in \mathbb{R}^{n \times m}`` collects the included exogenous regressors ``X_1`` and ``q = m - (k_{\text{reg}} - k_{\text{endog}}) \ge k_{\text{endog}}`` excluded instruments ``Z_2``. Given the annihilator ``M_Z = I_n - Z (Z' Z)^{-1} Z'``, [`estimate_iv`](@ref) computes the k-class estimator [anderson_rubin1949](@cite), [fuller1977](@cite), [bekker1994](@cite):

```math
\hat{\beta}(k) = \left[X' (I_n - k M_Z) X\right]^{-1} X' (I_n - k M_Z) y, \qquad
M_Z = I_n - Z (Z' Z)^{-1} Z'
```

where:
- ``k = 1`` yields Two-Stage Least Squares (`method = :tsls`),
- ``k = \hat{\kappa} \ge 1`` yields Limited Information Maximum Likelihood (`method = :liml`), where ``\hat{\kappa}`` is the smallest generalized eigenvalue solving ``\lvert \bar{Y}' M_{X_1} \bar{Y} - \kappa \bar{Y}' M_Z \bar{Y} \rvert = 0`` for ``\bar{Y} = [y \;\; X_2]``,
- ``k = \hat{\kappa} - \frac{a}{n - m}`` yields Fuller's modification (`method = :fuller`, `fuller_a = a`), which possesses finite moments for any ``a > 0`` and is approximately unbiased to order ``O(n^{-1})`` at ``a = 1``,
- any user-specified scalar ``k`` can be passed under `method = :kclass`.

Identification requires instrument relevance (``\operatorname{rank}(\mathbb{E}[Z' X]) = k_{\text{reg}}``) and instrument exogeneity (``\mathbb{E}[Z' u] = 0``). When ``q > k_{\text{endog}}``, overidentifying restrictions are testable via the Sargan or heteroskedasticity-robust Hansen ``J`` statistic [hansen1982](@cite).

## Empirical Usage

### Mroz Return to Schooling

In the [mroz1987](@cite) working-women sample (``n = 428``), OLS estimates of the return to schooling are potentially confounded by unobserved ability. Using `motheduc` and `fatheduc` as excluded instruments delivers a strong first stage (excluded-instrument partial ``F > 50``, well above the Stock–Yogo 10 percent maximal-size threshold and the rule-of-thumb ``F = 10`` benchmark of [staiger_stock1997](@cite)) and a non-significant overidentification test, indicating no statistical evidence against instrument exogeneity.

Compare LIML against 2SLS and Fuller on the same wage specification:

```@example iv_reg
m_liml = estimate_iv(mroz_w, :lwage, [:exper, :expersq], [:educ],
                     [:motheduc, :fatheduc]; method=:liml, cov_type=:hc1)
fig_iv = plot_result(m_2sls)
report(m_liml)
```

With one overidentifying restriction and strong instruments, 2SLS, LIML, and Fuller produce closely aligned schooling returns (around 6.1 percent per year, below the 10.6 percent OLS estimate).

![IV and 2SLS coefficient estimates and confidence intervals](../assets/plots/reg_iv.svg)
![IV and 2SLS coefficient estimates and confidence intervals (dark)](../assets/plots/reg_iv_dark.svg)

### Weak-Instrument-Robust Anderson–Rubin Inference

When instruments are weak (first-stage ``F < 10`` [staiger_stock1997](@cite)), conventional 2SLS Wald intervals suffer severe size distortion and undercover. [`test_anderson_rubin`](@ref) tests ``H_0: \beta_{\text{endog}} = \beta_0`` by regressing ``y - X_2 \beta_0`` on ``Z`` after partialling out ``X_1`` and testing whether the excluded instruments have zero reduced-form coefficients—a test with exact asymptotic size regardless of instrument strength [anderson_rubin1949](@cite). Inverting the test over a scalar grid with [`anderson_rubin_ci`](@ref) produces confidence sets that faithfully represent bounded intervals, disjoint unions, the whole real line, or the empty set (under severe misspecification):

```@example iv_reg
ar_test = test_anderson_rubin(m_2sls, 0.06)
ar_ci = anderson_rubin_ci(m_2sls; conf_level=0.90, n_grid=251)
fig_ar = plot_result(ar_ci)
report(ar_test)
report(ar_ci)
```

Because parental schooling strongly predicts own schooling in the Mroz sample, the Anderson–Rubin confidence interval is tight, bounded, and closely tracks the 2SLS Wald interval, while failing to reject ``H_0: \beta_{\text{educ}} = 0.06``.

![Anderson-Rubin weak-instrument-robust confidence set compared with the 2SLS Wald interval](../assets/plots/anderson_rubin_ci.svg)
![Anderson-Rubin weak-instrument-robust confidence set compared with the 2SLS Wald interval (dark)](../assets/plots/anderson_rubin_ci_dark.svg)

### Overidentified Calibrated Design

To contrast 2SLS, LIML, Fuller, and weak-instrument-robust Anderson–Rubin sets on a known data-generating process with moderate instrument strength and endogeneity correlation ``\rho = 0.60``, simulate an overidentified cross-section (`N = 300`, `pi1 = 0.42`, two excluded instruments) and compare the resulting Anderson–Rubin confidence set against the 2SLS Wald interval:

```@example iv_reg
d_mod = dgp_cross_section(rng; kind=:iv, beta=[0.5, 1.5], N=300,
                          endog_rho=0.60, pi1=0.42, overid_k=2)
m_mod_2sls = estimate_iv(d_mod.y, d_mod.X, d_mod.Z; endogenous=[2],
                         method=:tsls, cov_type=:hc1,
                         varnames=["const", "x_endog"])
m_mod_ar = anderson_rubin_ci(m_mod_2sls; conf_level=0.90, n_grid=251)
report(m_mod_2sls)
report(m_mod_ar)
```

## Options

### `estimate_iv` Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `endogenous` | `Vector{Int}` | `Int[]` | 1-based column indices of endogenous regressors in `X` (must be non-empty in matrix form). |
| `method` | `Symbol` | `:tsls` | k-class estimator: `:tsls`, `:liml`, `:fuller`, or `:kclass`. |
| `k` | `Union{Nothing,Real}` | `nothing` | Explicit k-class scalar required when `method = :kclass`. |
| `fuller_a` | `Real` | `1.0` | Fuller bias-reduction constant ``a`` used when `method = :fuller`. |
| `cov_type` | `Symbol` | `:hc1` | Covariance estimator: `:ols`, `:hc0`, `:hc1`, `:hc2`, or `:hc3`. |
| `varnames` | `Union{Nothing,Vector{String}}` | `nothing` | Regressor labels matching the columns of `X`. |
| `depvar` | `String` | `"y"` | Dependent variable label displayed in `report`. |
| `intercept` | `Bool` | `true` | Prepend a constant column to both `X` and `Z` in the `CrossSectionData` method. |

### Anderson–Rubin Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `cov_type` | `Union{Nothing,Symbol}` | `nothing` | Covariance override (`nothing` inherits the fitted model's `cov_type`). |
| `clusters` | `Union{Nothing,AbstractVector}` | `nothing` | Optional cluster vector for cluster-robust Anderson–Rubin statistics. |
| `conf_level` | `Real` | `0.90` | Nominal coverage probability (`DEFAULT_CI_MICRO`) for the inverted set. |
| `n_grid` | `Int` | `1001` | Number of evaluation grid points for `anderson_rubin_ci`. |
| `span` | `Real` | `20` | Half-width of the automatic search grid in units of the 2SLS standard error. |
| `grid` | `Union{Nothing,AbstractVector}` | `nothing` | Explicit user-supplied candidate grid overriding `n_grid` and `span`. |

## Stored Results

| Result Type | Key Fields | Accessors and Verbs |
|---|---|---|
| `RegModel{T}` | `beta`, `vcov_mat`, `residuals`, `fitted`, `ssr`, `r2`, `adj_r2`, `f_stat`, `f_pval`, `method`, `cov_type`, `Z`, `endogenous`, `first_stage_f`, `sargan_stat`, `sargan_pval`, `cragg_donald_f`, `kleibergen_paap_f`, `stock_yogo_10pct`, `kclass_k`, `kappa_hat`, `omitted`, `depvar` | `report`, `coef`, `vcov`, `stderror`, `confint`, `residuals`, `fitted`, `predict`, `r2`, `nobs`, `dof`, `dof_residual`, `test_anderson_rubin`, `anderson_rubin_ci`, `plot_result` |
| `AndersonRubinTest{T}` | `beta0`, `statistic`, `p_value`, `df1`, `df2`, `distribution`, `cov_type`, `endog_names` | `report`, `pvalue` |
| `AndersonRubinCI{T}` | `intervals`, `is_empty`, `is_whole_line`, `bounded`, `level`, `critical_value`, `grid_lo`, `grid_hi`, `wald_lower`, `wald_upper`, `estimate`, `df1`, `distribution`, `endog_name` | `report`, `plot_result` |

## Methodology

### LIML Eigenvalue Formulation

To compute the LIML root ``\hat{\kappa}`` without forming potentially ill-conditioned matrix inversions, [`estimate_iv`](@ref) forms ``W = \bar{Y}' M_Z \bar{Y}`` and ``B = \bar{Y}' M_{X_1} \bar{Y}``, factors ``W = L L'`` via `safe_cholesky`, and solves the symmetric eigenvalue problem ``L^{-1} B L^{-\top} v = \kappa v`` to obtain the smallest real eigenvalue ``\hat{\kappa} \ge 1`` [greene2018](@cite). For k-class standard errors, the sandwich bread uses ``[X' (I_n - k M_Z) X]^{-1}`` paired with structural residuals ``\hat{u} = y - X \hat{\beta}(k)`` and the requested heteroskedasticity-consistent meat [wooldridge2010](@cite).

Alongside the excluded-instrument first-stage partial ``F``, `estimate_iv` computes the Cragg–Donald minimum-eigenvalue Wald ``F`` (for i.i.d. errors), the heteroskedasticity-robust Kleibergen–Paap ``r_k`` Wald ``F``, Stock–Yogo 10 percent maximal-size critical values, and classical Sargan or robust Hansen ``J`` overidentification tests [hansen1982](@cite).

### Anderson–Rubin Test Inversion

Given ``\tilde{y}(\beta_0) = M_{X_1}(y - X_2 \beta_0)`` and residualized excluded instruments ``\tilde{Z}_2 = M_{X_1} Z_2``, the Anderson–Rubin statistic evaluates:

```math
\mathrm{AR}(\beta_0) = \hat{\gamma}(\beta_0)' \, \widehat{\operatorname{Var}}\!\bigl(\hat{\gamma}(\beta_0)\bigr)^{-1} \, \hat{\gamma}(\beta_0), \qquad
\hat{\gamma}(\beta_0) = (\tilde{Z}_2' \tilde{Z}_2)^{-1} \tilde{Z}_2' \tilde{y}(\beta_0)
```

where:
- ``\hat{\gamma}(\beta_0) \in \mathbb{R}^{q}`` is the reduced-form coefficient vector on the excluded instruments,
- under homoskedastic errors (`:ols`), ``\mathrm{AR}(\beta_0) / q`` follows an exact finite-sample ``F(q, n - m)`` distribution under Gaussian errors; under robust or clustered covariances, ``\mathrm{AR}(\beta_0)`` follows ``\chi^2(q)`` asymptotically,
- [`anderson_rubin_ci`](@ref) evaluates ``\mathrm{AR}(\beta_0)`` across the grid and refines every boundary crossing of the acceptance region via 40 bisection steps.

### Error Diagnostics

- `ArgumentError`: thrown when row counts of `y`, `X`, and `Z` disagree, `n <= k_reg`, the order condition ``m \ge k_{\text{reg}}`` fails, `endogenous` is empty or out of range, `method` or `cov_type` is invalid, `method = :kclass` omits `k`, `varnames` length mismatches `X`, or `anderson_rubin_ci` is called on a model with more than one endogenous regressor.
- `SingularSystemError`: thrown when the projected instrument or k-class normal matrix is numerically singular.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Least Squares Regression](@ref ols_wls), [Simultaneous Equation Systems](@ref equation_systems), [Panel Instrumental Variables](@ref panel_iv), [Generalized Method of Moments](@ref gmm), [Instrumental Variable Local Projections](@ref lp_iv), [Regression Econometrics API](@ref api_regression).
