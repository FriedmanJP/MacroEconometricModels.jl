# [Penalized Regression](@id penalized_regression)

Estimates regularized linear regression models across the elastic-net continuum—combining LASSO (``\ell_1``) sparsity and ridge (``\ell_2``) shrinkage via warm-started cyclic coordinate descent and closed-form ridge solves—with cross-validation, information-criterion tuning (`:aic`, `:bic`, `:ebic`), adaptive ridge weights, and post-selection OLS refitting.

## Syntax

```julia
# Elastic net (alpha in [0, 1]) and LASSO / ridge specializations
m_en  = estimate_elastic_net(y, X; alpha=1.0, lambda=:cv, nlambda=100,
                             lambda_min_ratio=1e-4, select=:cv, cv=:kfold,
                             nfolds=10, adaptive=false, adaptive_gamma=1.0,
                             post=false, standardize=true, varnames=nothing,
                             seed=nothing, rng=nothing, tol=1e-9,
                             maxit=100_000, depvar="y")
m_las = estimate_lasso(y, X; lambda=:cv, select=:cv, adaptive=false, post=false)
m_rid = estimate_ridge(y, X; lambda=:cv, select=:cv)

# CrossSectionData tabular interface (unpenalized intercept beta0 fitted internally)
m_las = estimate_lasso(cs, depvar, indepvars; intercept=false, select=:bic)
m_rid = estimate_ridge(cs, depvar, indepvars; intercept=false, select=:cv)
```

## Quick Start

```@setup penalized_ex
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(20260504)
mroz = load_example(:mroz)
mroz_w = keeprows(mroz, mroz[:, "inlf"] .== 1.0)
pred_cols = [:educ, :exper, :expersq, :age, :kidslt6, :kidsge6,
             :city, :unem, :motheduc, :fatheduc, :huseduc, :nwifeinc]

# Balanced 14-series FRED-MD panel (1959-03 to 2025-05) for 1-month-ahead forecasting
fmd = load_example(:fred_md)
macro_cols = ["INDPRO", "UNRATE", "PAYEMS", "HOUST", "M2SL", "FEDFUNDS", "GS10",
              "T10YFFM", "WPSFD49207", "PPICMM", "CES0600000008", "CUMFNS",
              "AWHMAN", "EXJPUSx"]
fmd_tr = apply_tcode(fmd[1:798, macro_cols])
X_macro = fmd_tr.data[1:(end - 1), :]
y_cpi = 1200.0 .* diff(log.(fmd[3:798, "CPIAUCSL"]))
y_ip  = 100.0 .* diff(log.(fmd[3:798, "INDPRO"]))
```

Fit a BIC-tuned LASSO wage-prediction model across 12 candidate covariates in the Mroz [mroz1987](@cite) working-women sample:

```@example penalized_ex
m_las = estimate_lasso(mroz_w, :lwage, pred_cols; select=:bic, nlambda=60)
report(m_las)
```

Fit an elastic-net model (`alpha = 0.5`) tuned by 10-fold cross-validation on the same covariate set:

```@example penalized_ex
m_en = estimate_elastic_net(mroz_w, :lwage, pred_cols;
                            alpha=0.5, select=:cv, nfolds=10, nlambda=60,
                            rng=rng)
report(m_en)
```

## Model Specification

Given centered response ``y \in \mathbb{R}^n`` and ``p`` non-constant candidate predictors ``X \in \mathbb{R}^{n \times p}`` (do not include a column of ones in `X`; the intercept ``\beta_0`` is unpenalized and fitted internally), [`estimate_elastic_net`](@ref) solves the convex penalized least-squares program [tibshirani1996](@cite), [hoerl_kennard1970](@cite), [zou_hastie2005](@cite):

```math
(\hat{\beta}_0, \hat{\beta}) = \arg\min_{\beta_0 \in \mathbb{R},\; \beta \in \mathbb{R}^p}
\left\{
\frac{1}{2n} \left\| y - \beta_0 \mathbf{1}_n - X \beta \right\|_2^2
+ \lambda \sum_{j=1}^{p} w_j \!\left[\alpha |\beta_j| + \frac{1 - \alpha}{2} \beta_j^2\right]
\right\}
```

where:
- ``\alpha \in [0, 1]`` controls the penalty mix: ``\alpha = 1`` yields LASSO ([`estimate_lasso`](@ref)), ``\alpha = 0`` yields ridge ([`estimate_ridge`](@ref)), and ``0 < \alpha < 1`` yields the elastic net,
- ``\lambda \ge 0`` is the regularization strength selected along a log-spaced grid of `nlambda` values by cross-validation (`select = :cv`) or information criteria (`:aic`, `:bic`, `:ebic`),
- ``w_j \ge 0`` are predictor penalty weights equal to ``1`` by default or ``|\hat{\beta}_j^{\text{ridge}}|^{-\gamma}`` when `adaptive = true` (`adaptive_gamma = \gamma`) [zou2006](@cite),
- when `standardize = true`, predictors are standardized to zero mean and unit population standard deviation before penalization and coefficients are rescaled back to original units in `beta` and `beta0`.

Because regularization biases point estimates toward zero and data-driven support selection invalidates naive post-selection standard errors, `PenalizedRegModel` intentionally omits conventional standard errors and p-values [belloni_chernozhukov2013](@cite).

## Empirical Usage

### Ridge Shrinkage on Correlated Predictors

When candidate covariates are correlated—such as `educ`, `motheduc`, `fatheduc`, and `huseduc`, or `exper`, `expersq`, and `age` in the [mroz1987](@cite) sample—ridge regression (`alpha = 0.0`) shrinks collinear slopes smoothly without dropping correlated controls:

```@example penalized_ex
m_rid = estimate_ridge(mroz_w, :lwage, pred_cols; select=:cv, nfolds=10,
                       nlambda=60, rng=rng)
report(m_rid)
```

### Adaptive LASSO on Macroeconomic Predictors

Standard LASSO shrinks large active coefficients by the same soft-threshold bias as noise variables and can retain weak false positives under correlated designs. Setting `adaptive = true` weights each penalty by the inverse initial ridge magnitude ``|\hat{\beta}_j^{\text{ridge}}|^{-\gamma}`` [zou2006](@cite), while `post = true` refits unpenalized OLS on the selected active set [belloni_chernozhukov2013](@cite).

Apply BIC-tuned adaptive post-LASSO to one-month-ahead forecasting of annualized US CPI inflation using 14 stationary lagged indicators from FRED-MD (`1959-04` through `2025-06`, ``T = 795``; [mccracken_ng2016](@cite)):

```@example penalized_ex
m_adap = estimate_lasso(y_cpi, X_macro; select=:bic, nlambda=50,
                        adaptive=true, adaptive_gamma=1.0, post=true,
                        varnames=macro_cols, depvar="cpi_infl")
report(m_adap)
```

Adaptive post-LASSO concentrates the predictive model on the strongest price, commodity, labor, and monetary indicators while setting collinear or uninformative series identically to zero and eliminating shrinkage attenuation on retained slopes.

### Non-Shuffled Time-Series Cross-Validation

For ordered time-series forecasting where random k-fold shuffling would leak future observations into training folds, select `cv = :timeseries` for expanding-window block validation. Forecast monthly US industrial production growth one month ahead from the same 14 lagged FRED-MD indicators:

```@example penalized_ex
m_ts = estimate_elastic_net(y_ip, X_macro; alpha=0.75, select=:cv,
                            cv=:timeseries, nfolds=5, nlambda=40,
                            varnames=macro_cols, depvar="ip_growth")
report(m_ts)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `alpha` | `Real` | `1.0` | Elastic-net mixing weight in ``[0, 1]`` (`1.0` LASSO, `0.0` ridge). |
| `lambda` | `Union{Symbol,Real,AbstractVector}` | `:cv` | Automatic path (`:cv`), fixed positive scalar, or explicit descending path vector. |
| `nlambda` | `Int` | `100` | Number of log-spaced grid points along the automatic ``\lambda`` path. |
| `lambda_min_ratio` | `Real` | `1e-4` | Ratio ``\lambda_{\min} / \lambda_{\max}`` defining the automatic path span. |
| `select` | `Symbol` | `:cv` | Tuning rule along the path: `:cv`, `:aic`, `:bic`, or `:ebic`. |
| `cv` | `Symbol` | `:kfold` | Cross-validation split scheme: `:kfold` (random folds) or `:timeseries` (expanding blocks). |
| `nfolds` | `Int` | `10` | Number of cross-validation folds when `select = :cv`. |
| `adaptive` | `Bool` | `false` | Apply adaptive ridge penalty weights ``w_j = |\hat{\beta}_j^{\text{ridge}}|^{-\gamma}`` [zou2006](@cite). |
| `adaptive_gamma` | `Real` | `1.0` | Positive exponent ``\gamma`` on adaptive ridge weights. |
| `post` | `Bool` | `false` | Refit unpenalized OLS on the selected active set (post-LASSO / post-elastic-net). |
| `standardize` | `Bool` | `true` | Standardize predictors to zero mean and unit standard deviation before penalizing. |
| `varnames` | `Union{Nothing,Vector{String}}` | `nothing` | Predictor labels matching the columns of `X`. |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional integer seed overriding `rng` for fold assignment. |
| `rng` | `Union{AbstractRNG,Nothing}` | `nothing` | Random number generator for k-fold splits. |
| `tol` | `Real` | `1e-9` | Coordinate-descent convergence tolerance on standardized parameter updates. |
| `maxit` | `Int` | `100_000` | Maximum coordinate-descent sweeps per ``\lambda`` value. |
| `depvar` | `String` | `"y"` | Dependent variable label displayed in `report`. |
| `intercept` | `Bool` | `false` | Column-extraction flag on `CrossSectionData` (`false` avoids duplicating the internal intercept `beta0`). |

## Stored Results

| Field | Type | Description |
|---|---|---|
| `y`, `X` | `Vector{T}`, `Matrix{T}` | Original response vector and predictor matrix. |
| `beta`, `beta0` | `Vector{T}`, `T` | Selected slopes on the original predictor scale and unpenalized intercept. |
| `beta_std` | `Vector{T}` | Selected slopes on the standardized scale. |
| `alpha`, `lambda` | `T`, `T` | Mixing parameter and selected penalty strength. |
| `lambda_path`, `coef_path`, `beta0_path` | `Vector{T}`, `Matrix{T}`, `Vector{T}` | Full regularization grid and coefficient trajectories (`p × nlambda`). |
| `active_set` | `Vector{Int}` | 1-based indices of non-zero coefficients at the selected ``\lambda``. |
| `df_path`, `df_star` | `Vector{T}`, `T` | Effective degrees of freedom along the path and at the selected fit. |
| `fitted`, `residuals` | `Vector{T}` | In-sample fitted values and residuals. |
| `ssr`, `tss`, `r2` | `T` | Residual sum of squares, total sum of squares, and in-sample ``R^2``. |
| `loglik`, `aic`, `bic`, `ebic` | `T` | Gaussian log-likelihood and information criteria using effective degrees of freedom `df_star`. |
| `cv_mse`, `cv_se` | `Union{Nothing,Vector{T}}` | Cross-validated mean squared error and standard error curve across `lambda_path`. |
| `lambda_min`, `lambda_1se` | `T`, `T` | CV minimum-MSE penalty and parsimonious one-standard-error penalty. |
| `select`, `cv`, `nfolds` | `Symbol`, `Symbol`, `Int` | Selection rule, cross-validation mode, and fold count. |
| `adaptive`, `post`, `standardize` | `Bool` | Flags for adaptive weighting, post-selection OLS refit, and standardization. |
| `xbar`, `xsd`, `ybar` | `Vector{T}`, `Vector{T}`, `T` | Sample means and standard deviations used for internal scaling. |
| `varnames`, `depvar` | `Vector{String}`, `String` | Predictor names and dependent variable label. |

Supported `StatsAPI` and reporting accessors on `PenalizedRegModel{T}`: `report`, `coef`, `residuals`, `predict`, `r2`, `loglikelihood`, `aic`, `bic`, `nobs`, `dof`, `islinear`.

## Methodology

### Pathwise Coordinate Descent

For ``\alpha = 0`` (ridge), each grid point solves the closed-form linear system ``(X_s' X_s + n \lambda W_2) \tilde{\beta} = X_s' y_c`` with effective degrees of freedom ``\mathrm{df}^*(\lambda) = \operatorname{tr}\!\bigl(X_s (X_s' X_s + n\lambda W_2)^{-1} X_s'\bigr)`` [hoerl_kennard1970](@cite). For ``\alpha > 0``, [`estimate_elastic_net`](@ref) traverses `lambda_path` from ``\lambda_{\max} = \max_j |X_{s,j}' y_c| / (n \alpha w_j)`` down to ``\lambda_{\min}`` using warm-started active-set cyclic coordinate descent with KKT optimality verification [friedman2010](@cite). Each scalar coordinate update evaluates soft-thresholding:

```math
\tilde{\beta}_j \leftarrow \frac{S\!\left(\frac{1}{n} \sum_{i=1}^{n} x_{s,ij}\, r_i^{(j)},\; \lambda \alpha w_j\right)}{v_j + \lambda (1 - \alpha) w_j}, \qquad
S(z, \gamma) = \operatorname{sign}(z) \max(|z| - \gamma, 0)
```

where:
- ``r_i^{(j)} = y_{c,i} - \sum_{m \ne j} x_{s,im} \tilde{\beta}_m`` is the partial residual excluding predictor ``j``,
- ``v_j = n^{-1} \sum_{i=1}^{n} x_{s,ij}^2`` equals ``1`` when `standardize = true`,
- ``S(z, \gamma)`` sets coefficients identically to zero whenever the inner product falls below the weighted ``\ell_1`` threshold.

### Effective Degrees of Freedom

For ``\alpha > 0``, the effective degrees of freedom over active set ``\mathcal{A}`` follow the trace formula ``\mathrm{df}^*(\lambda) = \operatorname{tr}\!\bigl(X_{\mathcal{A}} (X_{\mathcal{A}}' X_{\mathcal{A}} + n \lambda (1 - \alpha) W_{\mathcal{A}})^{-1} X_{\mathcal{A}}'\bigr)``, which equals ``|\mathcal{A}|`` for pure LASSO (``\alpha = 1``) [zou_hastie2005](@cite). Extended BIC (`:ebic`) adds ``2 \log\binom{p}{|\mathcal{A}|}`` to penalize high-dimensional model complexity when ``p`` is large relative to ``n``.

### Error Diagnostics

- `ArgumentError`: thrown when `length(y) != size(X, 1)`, `n <= 1`, `alpha` lies outside ``[0, 1]``, `select` is not in `(:cv, :aic, :bic, :ebic)`, `cv` is not in `(:kfold, :timeseries)`, `length(varnames) != size(X, 2)`, an explicit `lambda` vector is empty, or `predict(m, Xnew)` receives a column count differing from `length(m.beta)`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Least Squares Regression](@ref ols_wls), [Quantile Regression](@ref quantile_regression), [Outlier-Robust Regression](@ref robust_regression), [Spline Series Regression](@ref spline_regression), [Regression Econometrics API](@ref api_regression).
