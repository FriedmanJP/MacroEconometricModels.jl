# [Ordered Choice Models](@id ordered_choice)

Estimates cumulative-link ordered logit and ordered probit models for discrete responses with ``J \ge 3`` naturally ranked categories using exact observed-information Newton–Raphson, paired with category-specific average marginal effects, Chesher–Irish generalized score residuals, and the Brant parallel-regression test.

## Syntax

```julia
# Ordered logit and ordered probit (exclude intercept column from X)
m_ol = estimate_ologit(y, X; cov_type=:ols, varnames=nothing, clusters=nothing,
                       max_iter=200, tol=1e-8, depvar="y")
m_op = estimate_oprobit(y, X; cov_type=:ols, varnames=nothing, clusters=nothing,
                        max_iter=200, tol=1e-8, depvar="y")
m_ol = estimate_ologit(cs, depvar, indepvars; intercept=false, cov_type=:ols,
                       clusters=nothing, max_iter=200, tol=1e-8)
m_op = estimate_oprobit(cs, depvar, indepvars; intercept=false, cov_type=:ols,
                        clusters=nothing, max_iter=200, tol=1e-8)

# Cutpoints, category marginal effects, generalized residuals, and Brant test
cuts = thresholds(m_ol)
me   = marginal_effects(m_ol; conf_level=DEFAULT_CI_MICRO)
gres = generalized_residuals(m_ol)
br   = test_brant(m_ol)
```

## Quick Start

```@setup ord_ex
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(20260508)
mroz = load_example(:mroz)
supply = [h == 0 ? 1 : h < 1000 ? 2 : h < 2000 ? 3 : 4 for h in mroz[:, "hours"]]
X_ord = hcat(mroz[:, "nwifeinc"], mroz[:, "educ"], mroz[:, "exper"], mroz[:, "kidslt6"])
vn_ord = ["nwifeinc", "educ", "exper", "kidslt6"]
```

Estimate an ordered logit model across four female labor-supply intensity brackets (`0`, `1–999`, `1000–1999`, and `2000+` annual hours) in the Mroz [mroz1987](@cite) dataset:

```@example ord_ex
m_ol = estimate_ologit(supply, X_ord; cov_type=:hc1, varnames=vn_ord, depvar="supply")
report(m_ol)
```

Test the parallel-regression (proportional-odds) assumption across all three cumulative thresholds with [`test_brant`](@ref):

```@example ord_ex
br = test_brant(m_ol)
report(br)
```

## Model Specification

For an ordered categorical outcome ``y_i \in \{1, \dots, J\}`` with ``J \ge 3`` categories generated from a latent continuous index ``y_i^* = x_i' \beta + \varepsilon_i`` partitioned by strictly increasing thresholds ``-\infty = \alpha_0 < \alpha_1 < \dots < \alpha_{J-1} < \alpha_J = +\infty``, [`estimate_ologit`](@ref) and [`estimate_oprobit`](@ref) fit the cumulative link model [mccullagh1980](@cite), [wooldridge2010](@cite):

```math
\Pr(y_i \le j \mid x_i) = F(\alpha_j - x_i' \beta), \qquad
\Pr(y_i = j \mid x_i) = F(\alpha_j - x_i' \beta) - F(\alpha_{j-1} - x_i' \beta)
```

where:
- ``F(\cdot)`` is the logistic CDF ``\Lambda(\cdot)`` for ordered logit or the standard normal CDF ``\Phi(\cdot)`` for ordered probit,
- ``x_i \in \mathbb{R}^K`` contains strictly non-constant covariates (an intercept column must **not** be included in `X` because location is absorbed into the ``J - 1`` cutpoints ``\alpha_1, \dots, \alpha_{J-1}``),
- ``\beta \in \mathbb{R}^K`` is the common slope vector imposed across all ``J - 1`` binary cumulative splits (the parallel-regression restriction).

Because the same ``\beta`` shifts every threshold simultaneously, a positive ``\beta_k`` unambiguously decreases ``\Pr(y_i = 1 \mid x_i)`` and increases ``\Pr(y_i = J \mid x_i)``, while the signs on intermediate categories depend on the evaluation point and must be read from category-specific marginal effects.

## Empirical Usage

### Ordered Probit Comparison

Fit the companion ordered probit model on the same four labor-supply brackets in [mroz1987](@cite) and compute category-by-category average marginal effects via [`marginal_effects`](@ref):

```@example ord_ex
m_op = estimate_oprobit(supply, X_ord; cov_type=:hc1, varnames=vn_ord, depvar="supply")
report(m_op)
```

```@example ord_ex
me_ol = marginal_effects(m_ol; conf_level=0.90)
report(me_ol)
```

Every row of `me_ol.effects` sums identically to zero across the four labor-supply brackets: higher education and labor-market experience shift probability mass out of non-participation (`Category 1`) into full-time annual work (`Category 3` and `Category 4`), whereas young children (`kidslt6`) shift probability sharply back into non-participation.

![Ordered logit slope and cutpoint estimates](../assets/plots/ordered_coef.svg)
![Ordered logit slope and cutpoint estimates (dark)](../assets/plots/ordered_coef_dark.svg)

### Interpreting the Brant Parallel-Regression Test

[`test_brant`](@ref) estimates ``J - 1`` separate binary logit models for the cumulative splits ``\mathbf{1}\{y_i > j\}`` (``j = 1, \dots, J - 1``) and conducts an omnibus Wald test of ``H_0: \beta^{(1)} = \dots = \beta^{(J-1)}`` alongside per-variable Wald statistics [brant1990](@cite). On the Mroz labor-supply brackets above, the Brant test flags whether variables such as `kidslt6` exert stronger effects at the extensive participation margin (`hours = 0` vs. `> 0`) than along intensive full-time hours margins—signaling when an unrestricted multinomial logit ([Multinomial Choice Models](@ref multinomial_choice)) or Tobit specification ([Censored Regression Models](@ref censored_regression)) is warranted.

### Well-Specified Ordered Benchmark

Confirm clean parallel-regression recovery on a calibrated 4-category ordered logit data-generating process with true slopes ``\beta = (0.9, -0.7)`` and cutpoints ``(-1.0, 0.2, 1.4)``:

```@example ord_ex
n_sim = 500
X_sim = randn(rng, n_sim, 2)
eta_sim = X_sim * [0.9, -0.7] .+ log.(rand(rng, n_sim) ./ (1.0 .- rand(rng, n_sim)))
y_sim = [v <= -1.0 ? 1 : v <= 0.2 ? 2 : v <= 1.4 ? 3 : 4 for v in eta_sim]
m_sim = estimate_ologit(y_sim, X_sim; varnames=["x1", "x2"], depvar="rating")
report(test_brant(m_sim))
```

Under a true proportional-odds DGP, the omnibus Brant test fails to reject the parallel-regression null.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `cov_type` | `Symbol` | `:ols` | Covariance estimator: `:ols` (inverse observed information), `:hc0`, `:hc1`, or `:cluster`. |
| `varnames` | `Union{Nothing,Vector{String}}` | `nothing` | Covariate labels matching the columns of `X` (excluding cutpoints). |
| `clusters` | `Union{Nothing,AbstractVector}` | `nothing` | Cluster membership vector required when `cov_type = :cluster`. |
| `max_iter` | `Int` | `200` | Maximum Newton–Raphson iterations. |
| `tol` | `Real` | `1e-8` | Convergence tolerance (`default_abstol(T)`) on gradient norm and parameter step. |
| `depvar` | `String` | `"y"` | Dependent variable label displayed in `report`. |
| `intercept` | `Bool` | `false` | Column-extraction flag on `CrossSectionData` (`false` because cutpoints absorb the constant). |
| `conf_level` | `Real` | `0.90` | Nominal confidence level (`DEFAULT_CI_MICRO`) for `marginal_effects`. |

## Stored Results

| Result Type | Key Fields | Accessors and Verbs |
|---|---|---|
| `OrderedLogitModel{T}` | `y`, `X`, `beta`, `cutpoints`, `vcov_mat`, `fitted` (`n × J`), `loglik`, `loglik_null`, `pseudo_r2`, `aic`, `bic`, `varnames`, `categories`, `converged`, `iterations`, `cov_type`, `depvar` | `report`, `coef`, `thresholds`, `vcov`, `stderror`, `confint`, `residuals`, `generalized_residuals`, `fitted`, `predict`, `loglikelihood`, `aic`, `bic`, `nobs`, `dof`, `marginal_effects`, `test_brant`, `plot_result` |
| `OrderedProbitModel{T}` | `y`, `X`, `beta`, `cutpoints`, `vcov_mat`, `fitted` (`n × J`), `loglik`, `loglik_null`, `pseudo_r2`, `aic`, `bic`, `varnames`, `categories`, `converged`, `iterations`, `cov_type`, `depvar` | `report`, `coef`, `thresholds`, `vcov`, `stderror`, `confint`, `residuals`, `generalized_residuals`, `fitted`, `predict`, `loglikelihood`, `aic`, `bic`, `nobs`, `dof`, `marginal_effects`, `plot_result` |
| `MultinomialMarginalEffects{T}` | `effects` (`K × J`), `se`, `varnames`, `categories`, `conf_level` | `report`, `confint` |
| `BrantTestResult{T}` | `statistic`, `pvalue`, `df`, `per_variable`, `binary_coefs` | `report`, `pvalue` |

## Methodology

### Exact Observed-Information Newton–Raphson

To preserve strict threshold ordering ``\alpha_1 < \dots < \alpha_{J-1}`` throughout unconstrained optimization, [`estimate_ologit`](@ref) and [`estimate_oprobit`](@ref) parameterize cutpoint gaps via ``\alpha_1 = \delta_1`` and ``\alpha_j = \alpha_{j-1} + \exp(\delta_j)`` for ``j = 2, \dots, J - 1`` and maximize the log-likelihood by safeguarded Newton–Raphson using the exact analytical Hessian (rather than outer-product BHHH), then transform the observed information matrix back to ``(\beta, \alpha_1, \dots, \alpha_{J-1})`` via the delta method [greene2018](@cite).

### Generalized Score Residuals

[`generalized_residuals`](@ref) computes the Chesher–Irish / Gourieroux–Monfort–Renault–Trognon [chesher_irish1987](@cite), [gourieroux_etal1987](@cite) conditional score residuals:

```math
e_i^{\text{gen}} = \frac{f(\hat{\alpha}_{y_i - 1} - x_i' \hat{\beta}) - f(\hat{\alpha}_{y_i} - x_i' \hat{\beta})}{F(\hat{\alpha}_{y_i} - x_i' \hat{\beta}) - F(\hat{\alpha}_{y_i - 1} - x_i' \hat{\beta})}
```

where:
- ``f(\cdot) = F'(\cdot)`` is the link density with boundary convention ``f(\pm \infty) = 0``,
- ``e_i^{\text{gen}}`` has exact zero sample mean and zero inner product with `X` at the MLE, providing a diagnostic residual for omitted nonlinearities and heteroskedasticity,
- [`test_brant`](@ref) forms the cross-equation asymptotic covariance between binary cumulative logits ``\hat{\beta}^{(l)}`` and ``\hat{\beta}^{(m)}`` (`l < m`) via stacked influence functions and evaluates ``(\mathbf{D}\hat{\theta})' (\mathbf{D}\widehat{\operatorname{Var}}(\hat{\theta})\mathbf{D}')^{-1} (\mathbf{D}\hat{\theta}) \sim \chi^2_{K(J - 2)}`` [brant1990](@cite).

### Error Diagnostics

- `ArgumentError`: thrown when `size(X, 1) != length(y)`, fewer than ``J = 3`` distinct outcome categories are present, `n <= K + J - 1`, `cov_type` is not in `(:ols, :hc0, :hc1, :cluster)`, `clusters` is missing or mismatched under `:cluster`, or `length(varnames) != K`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Binary Choice Models](@ref binary_choice), [Multinomial Choice Models](@ref multinomial_choice), [Censored Regression Models](@ref censored_regression), [Regression Econometrics API](@ref api_regression).
