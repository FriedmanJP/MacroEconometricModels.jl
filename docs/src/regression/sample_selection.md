# [Sample Selection Models](@id sample_selection)

Estimates Heckman incidental-truncation (Type-II Tobit) models when an outcome ``y_i`` is observed only for units satisfying a binary selection equation ``d_i = 1``, supporting both Heckman's two-step estimator (`method = :two_step`) with Greene generated-regressor covariance correction and joint bivariate-normal full-information maximum likelihood (`method = :mle`).

## Syntax

```julia
# Heckman sample-selection estimation (matrix or CrossSectionData)
m_hk = estimate_heckman(y, X, d, Z; method=:two_step, outcome_names=nothing,
                        select_names=nothing, max_iter=1000, tol=1e-8,
                        depvar="y")
m_hk = estimate_heckman(cs, outcome_var, outcome_vars, sel_var, sel_vars;
                        intercept=true, method=:two_step,
                        max_iter=1000, tol=1e-8)
```

## Quick Start

```@setup heckman_ex
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(20260512)
mroz = load_example(:mroz)
out_vars = [:educ, :exper, :expersq]
sel_vars = [:nwifeinc, :educ, :exper, :expersq, :age, :kidslt6, :kidsge6]
```

Estimate the classic Mroz [mroz1987](@cite) married-women log-wage equation with two-step Heckman selection correction (`method = :two_step`), using `nwifeinc`, `age`, `kidslt6`, and `kidsge6` as exclusion restrictions in the labor-force participation probit:

```@example heckman_ex
m_hk2 = estimate_heckman(mroz, :lwage, out_vars, :inlf, sel_vars;
                         method=:two_step)
report(m_hk2)
```

Estimate the same wage-selection system by bivariate-normal full-information maximum likelihood (`method = :mle`):

```@example heckman_ex
m_hkmle = estimate_heckman(mroz, :lwage, out_vars, :inlf, sel_vars;
                           method=:mle)
report(m_hkmle)
```

## Model Specification

In [heckman1979](@citet)'s sample-selection model, an outcome equation and a latent selection equation share jointly normal disturbances ``(\varepsilon_i, v_i)`` with correlation ``\rho \in (-1, 1)``:

```math
y_i^* = x_i' \beta + \varepsilon_i, \qquad
d_i = \mathbf{1}\{z_i' \gamma + v_i > 0\}, \qquad
\begin{pmatrix} \varepsilon_i \\ v_i \end{pmatrix} \sim \mathcal{N}\!\left(\begin{pmatrix} 0 \\ 0 \end{pmatrix},\; \begin{pmatrix} \sigma^2 & \rho \sigma \\ \rho \sigma & 1 \end{pmatrix}\right)
```

where:
- ``y_i = y_i^*`` is observed if and only if ``d_i = 1`` (entries of `y` with ``d_i = 0`` may be `NaN` or arbitrary placeholders),
- ``x_i \in \mathbb{R}^k`` are outcome regressors and ``z_i \in \mathbb{R}^p`` are selection regressors that should contain at least one valid exclusion restriction outside ``x_i`` so identification does not rest solely on functional-form nonlinearity,
- conditioning on selection yields ``\mathbb{E}[y_i \mid x_i, z_i, d_i = 1] = x_i' \beta + \lambda_{\text{sel}}\,\lambda(z_i' \gamma)``, where ``\lambda(a) = \phi(a)/\Phi(a)`` is the inverse Mills ratio and ``\lambda_{\text{sel}} = \rho \sigma`` is the selection-bias loading (`m.lambda`).

When ``\rho \ne 0``, OLS on the selected subsample omits ``\lambda(z_i' \gamma)`` and suffers omitted-variable bias. A significant ``t``-statistic on `lambda` (or on `rho` under `:mle`) tests the null hypothesis ``H_0: \rho = 0`` of no selection bias [wooldridge2010](@cite).

## Empirical Usage

### Selection-Corrected Wages in the Mroz Sample

In [mroz1987](@cite), log hourly wages are observed for 428 of 753 married women (`inlf == 1`) and missing (`NaN`) for the remaining 325 non-participants. Household non-wife income (`nwifeinc`), age, and the counts of young (`kidslt6`) and older (`kidsge6`) children enter the selection probit strongly while being excluded from the market wage offer equation. Both `:two_step` and `:mle` produce closely aligned estimates of the schooling return (~10.9 percent) and experience profile, alongside a statistically insignificant inverse Mills ratio coefficient (`lambda`), indicating limited evidence of selection bias conditional on education and experience in this sample.

### Strong Positive Selection Bias Benchmark

To verify recovery when selection bias is severe, simulate ``N = 600`` individuals with selection correlation ``\rho = 0.65``, outcome scale ``\sigma = 1.2``, true wage equation ``y_i^* = 1.0 + 0.8 x_i + \varepsilon_i``, and exclusion restriction ``w_i`` entering participation ``d_i = \mathbf{1}\{0.2 + 0.5 x_i + 1.1 w_i + v_i > 0\}``:

```@example heckman_ex
n_sel = 600
x_s = randn(rng, n_sel)
w_s = randn(rng, n_sel)
U_s = randn(rng, n_sel, 2) * cholesky([1.2^2 0.65 * 1.2; 0.65 * 1.2 1.0]).U
d_s = Float64.((0.2 .+ 0.5 .* x_s .+ 1.1 .* w_s .+ U_s[:, 2]) .> 0.0)
y_s = 1.0 .+ 0.8 .* x_s .+ U_s[:, 1]
y_obs = ifelse.(d_s .== 1.0, y_s, NaN)

X_s = hcat(ones(n_sel), x_s)
Z_s = hcat(ones(n_sel), x_s, w_s)
m_bias_ols = estimate_reg(y_s[d_s .== 1.0], X_s[d_s .== 1.0, :];
                          cov_type=:hc1, varnames=["const", "x"], depvar="y")
m_bias_hk  = estimate_heckman(y_obs, X_s, d_s, Z_s; method=:mle,
                              outcome_names=["const", "x"],
                              select_names=["const", "x", "w"], depvar="y")
report(m_bias_ols)
report(m_bias_hk)
```

Naive OLS on the selected observations biases both the intercept upward and the slope on `x` downward because higher `x` lowers the conditional selection threshold for ``v_i``. Bivariate-normal Heckman MLE recovers the true structural slope ``\beta_1 \approx 0.8``, correlation ``\rho \approx 0.65``, and error standard deviation ``\sigma \approx 1.2``.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:two_step` | Estimator: `:two_step` (Heckit with Greene SEs) or `:mle` (bivariate-normal FIML). |
| `outcome_names` | `Union{Nothing,Vector{String}}` | `nothing` | Labels for the ``k`` outcome-equation regressors `X`. |
| `select_names` | `Union{Nothing,Vector{String}}` | `nothing` | Labels for the ``p`` selection-equation regressors `Z`. |
| `max_iter` | `Int` | `1000` | Maximum optimization iterations (`:mle` BFGS and first-stage probit). |
| `tol` | `Real` | `1e-8` | Convergence tolerance (`default_abstol(T)`). |
| `depvar` | `String` | `"y"` | Dependent variable label displayed in `report`. |
| `intercept` | `Bool` | `true` | Prepend a constant column to both `X` and `Z` in the `CrossSectionData` method. |

## Stored Results

| Field | Type | Description |
|---|---|---|
| `beta`, `vcov_beta` | `Vector{T}`, `Matrix{T}` | Outcome-equation coefficients and selection-corrected covariance matrix. |
| `outcome_names` | `Vector{String}` | Outcome regressor names. |
| `gamma`, `vcov_gamma` | `Vector{T}`, `Matrix{T}` | Selection probit coefficients and covariance matrix. |
| `select_names` | `Vector{String}` | Selection regressor names. |
| `rho`, `rho_se` | `T`, `T` | Error correlation ``\hat{\rho}`` and its standard error (`NaN` under `:two_step`). |
| `sigma`, `sigma_se` | `T`, `T` | Outcome error scale ``\hat{\sigma}`` and its standard error (`NaN` under `:two_step`). |
| `lambda`, `lambda_se` | `T`, `T` | Selection loading ``\hat{\lambda} = \hat{\rho}\hat{\sigma}`` and its standard error. |
| `mills` | `Vector{T}` | Evaluated inverse Mills ratios ``\hat{\lambda}_i`` on the selected observations. |
| `method` | `Symbol` | Estimation method (`:two_step` or `:mle`). |
| `loglik`, `aic`, `bic` | `T` | Bivariate-normal log-likelihood and information criteria (`NaN` under `:two_step`). |
| `n_selected`, `n_total` | `Int`, `Int` | Count of selected observations (`d == 1`) and full sample size. |
| `y`, `X`, `depvar` | `Vector{T}`, `Matrix{T}`, `String` | Outcome data, design matrix, and dependent variable label. |
| `converged` | `Bool` | Convergence flag. |

Supported `StatsAPI` and reporting accessors on `HeckmanModel{T}`: `report`, `coef`, `vcov`, `stderror`, `confint`, `residuals`, `fitted`, `predict`, `loglikelihood`, `aic`, `bic`, `nobs`, `dof`.

## Methodology

### Two-Step Heckit Variance Correction

Under `method = :two_step` [heckman1979](@cite), [`estimate_heckman`](@ref) fits a first-stage probit of `d` on `Z`, computes tail-stable inverse Mills ratios ``\hat{\lambda}_i = \exp(\ln\phi(z_i'\hat{\gamma}) - \ln\Phi(z_i'\hat{\gamma}))`` for selected units, and regresses ``y_i`` on ``[x_i, \hat{\lambda}_i]``. Because the residual variance is heteroskedastic (``\sigma_i^2 = \sigma^2(1 - \rho^2 \delta_i)`` with ``\delta_i = \hat{\lambda}_i(\hat{\lambda}_i + z_i'\hat{\gamma})``) and ``\hat{\lambda}_i`` is a generated regressor depending on ``\hat{\gamma}``, naive OLS standard errors are invalid. `estimate_heckman` applies the exact two-step covariance matrix of [greene2018](@citet):

```math
\widehat{\operatorname{Var}}(\hat{\theta}) = \hat{\sigma}^2 (W' W)^{-1}
\left[ W'(I - \hat{\rho}^2 \Delta) W + \hat{\rho}^2 (W' \Delta Z) \widehat{V}_\gamma (Z' \Delta W) \right]
(W' W)^{-1}
```

where:
- ``W = [X_1 \;\; \hat{\lambda}]`` is the augmented selected-sample design matrix and ``\hat{\theta} = [\hat{\beta}', \hat{\lambda}_{\text{sel}}]'``,
- ``\Delta = \operatorname{diag}(\delta_1, \dots, \delta_{n_1})`` holds the Mills derivative factors,
- ``\widehat{V}_\gamma`` is the first-stage probit covariance matrix and ``\hat{\sigma}^2 = n_1^{-1} \sum_{i: d_i=1} (\hat{e}_i^2 + \hat{\lambda}_{\text{sel}}^2 \delta_i)``.

### Full-Information Maximum Likelihood

Under `method = :mle`, BFGS maximizes the joint bivariate-normal log-likelihood warm-started from the two-step estimates in the unconstrained parameterization ``(\gamma, \beta, \log \sigma, \operatorname{atanh} \rho)``, ensuring ``\sigma > 0`` and ``|\rho| < 1`` throughout optimization [cameron_trivedi2005](@cite). Exact `ForwardDiff` Hessians supply the observed information matrix, transformed back to ``(\beta, \gamma, \rho, \sigma, \lambda)`` by the delta method.

### Error Diagnostics

- `ArgumentError`: thrown when `method` is not in `(:two_step, :mle)`, row dimensions of `y`, `X`, `d`, and `Z` disagree, `d` contains values outside ``\{0, 1\}``, `outcome_names` or `select_names` lengths mismatch `X` or `Z`, fewer than ``k + 2`` observations are selected (`n_selected <= k + 1`), or selected entries of `y` contain non-finite (`NaN`/`Inf`) values.
- Warnings: if every column of `Z` lies in the column span of `X` (no exclusion restriction), `estimate_heckman` warns that identification relies solely on functional-form nonlinearity of the inverse Mills ratio.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Censored Regression Models](@ref censored_regression), [Truncated Regression Models](@ref truncated_regression), [Binary Choice Models](@ref binary_choice), [Least Squares Regression](@ref ols_wls), [Regression Econometrics API](@ref api_regression).
