# [Binary Choice Models](@id binary_choice)

Estimates binary-response logit and probit models by iteratively reweighted least squares (Fisher scoring) with classical, heteroskedasticity-consistent (`:hc0`–`:hc3`), and cluster-robust sandwich standard errors, delta-method marginal effects (`:ame`, `:mem`, `:mer`), logit odds ratios, and threshold-based classification metrics.

## Syntax

```julia
# Binary logit and probit estimation (matrix or CrossSectionData)
m_lg = estimate_logit(y, X; cov_type=:ols, varnames=nothing, clusters=nothing,
                      max_iter=100, tol=1e-8, depvar="y")
m_pr = estimate_probit(y, X; cov_type=:ols, varnames=nothing, clusters=nothing,
                       max_iter=100, tol=1e-8, depvar="y")
m_lg = estimate_logit(cs, depvar, indepvars; intercept=true, cov_type=:ols,
                      clusters=nothing, max_iter=100, tol=1e-8)
m_pr = estimate_probit(cs, depvar, indepvars; intercept=true, cov_type=:ols,
                       clusters=nothing, max_iter=100, tol=1e-8)

# Post-estimation marginal effects, odds ratios, and classification tables
me   = marginal_effects(m_lg; type=:ame, at=nothing, conf_level=DEFAULT_CI_MICRO)
orr  = odds_ratio(m_lg; conf_level=DEFAULT_CI_MICRO)
ctab = classification_table(m_lg; threshold=0.5)
```

## Quick Start

Estimate binary logit on female labor-force participation (`inlf`) in the Mroz [mroz1987](@cite) dataset with heteroskedasticity-consistent (`:hc1`) standard errors:

```@example bin_ex
using MacroEconometricModels
mroz = load_example(:mroz)
covs = [:nwifeinc, :educ, :exper, :age, :kidslt6]
m_lgt = estimate_logit(mroz, :inlf, covs; cov_type=:hc1)
report(m_lgt)
```

Compute average marginal effects (`type = :ame`) on participation probability with delta-method standard errors:

```@example bin_ex
me_lgt = marginal_effects(m_lgt; type=:ame)
report(me_lgt)
```

## Model Specification

For a binary outcome ``y_i \in \{0, 1\}`` driven by a latent linear index ``y_i^* = x_i' \beta + \varepsilon_i`` with observed event ``y_i = \mathbf{1}\{y_i^* > 0\}``, [`estimate_logit`](@ref) and [`estimate_probit`](@ref) maximize the Bernoulli log-likelihood under the logistic link ``F = \Lambda`` or standard normal link ``F = \Phi`` [wooldridge2010](@cite), [cameron_trivedi2005](@cite):

```math
\Pr(y_i = 1 \mid x_i) = F(x_i' \beta), \qquad
\ell(\beta) = \sum_{i=1}^{n} \left[ y_i \ln F(x_i' \beta) + (1 - y_i) \ln\!\bigl(1 - F(x_i' \beta)\bigr) \right]
```

where:
- ``F(\eta) = \Lambda(\eta) = (1 + e^{-\eta})^{-1}`` for logit (with variance ``\pi^2 / 3``) and ``F(\eta) = \Phi(\eta)`` for probit (with variance ``1``),
- ``x_i \in \mathbb{R}^k`` is the covariate vector for observation ``i = 1, \dots, n``,
- ``\beta \in \mathbb{R}^k`` is identified up to the link variance normalization, so logit slopes are approximately ``\pi / \sqrt{3} \approx 1.81`` times larger than probit slopes while probability effects remain directly comparable.

To translate index coefficients into probability units, [`marginal_effects`](@ref) evaluates continuous derivatives ``f(x_i'\hat{\beta})\,\hat{\beta}_j`` (and exact finite differences ``F(\eta_i \mid x_{ij} = 1) - F(\eta_i \mid x_{ij} = 0)`` for binary ``\{0, 1\}`` regressors), while [`odds_ratio`](@ref) reports exponentiated logit coefficients:

```math
\operatorname{AME}_j = \frac{1}{n} \sum_{i=1}^{n} \frac{\partial F(x_i' \hat{\beta})}{\partial x_{ij}}, \qquad
\operatorname{OR}_j = \exp(\hat{\beta}_j)
```

where:
- ``f(\eta) = F'(\eta)`` equals ``\Lambda(\eta)(1 - \Lambda(\eta))`` for logit and ``\phi(\eta)`` for probit,
- `type = :ame` averages individual effects over the sample, `type = :mem` evaluates at the sample mean ``\bar{x}``, and `type = :mer` evaluates at user-supplied covariate values `at` (defaulting unspecified variables to sample means),
- `odds_ratio` applies to `LogitModel` and quantifies the multiplicative shift in participation odds ``\frac{p_i}{1 - p_i}`` per unit increase in ``x_{ij}``.

## Empirical Usage

### Probit Comparison on Mroz Labor-Force Participation

In the [mroz1987](@cite) sample of 753 married women, higher own education and work experience raise participation probabilities, whereas non-wife household income, age, and the presence of young children under age six (`kidslt6`) reduce participation sharply. Estimate the companion probit specification and compare average marginal effects:

```@example bin_ex
m_prb = estimate_probit(mroz, :inlf, covs; cov_type=:hc1)
me_prb = marginal_effects(m_prb; type=:ame)
fig_logit = plot_result(m_lgt)
fig_probit = plot_result(m_prb)
report(m_prb)
report(me_prb)
```

Despite the ~1.8× difference in raw index slopes between logit and probit, their average marginal effects agree to three decimal places: each additional year of schooling raises participation probability by roughly 3.8 percentage points, and each child under age six reduces participation by roughly 26 percentage points.

![Binary logit coefficient estimates on Mroz labor-force participation](../assets/plots/reg_logit.svg)
![Binary logit coefficient estimates on Mroz labor-force participation (dark)](../assets/plots/reg_logit_dark.svg)

![Binary probit coefficient estimates on Mroz labor-force participation](../assets/plots/reg_probit.svg)
![Binary probit coefficient estimates on Mroz labor-force participation (dark)](../assets/plots/reg_probit_dark.svg)

### Marginal Effects at Representative Profiles

When nonlinear curvature matters—such as evaluating marginal effects for a woman with 12 years of schooling (column 3) and one young child under age six (column 6)—pass a column-index dictionary `at` with `type = :mer`:

```@example bin_ex
me_mer = marginal_effects(m_lgt; type=:mer, at=Dict(3 => 12.0, 6 => 1.0))
fig_me = plot_result(me_lgt)
report(me_mer)
```

![Average marginal effects with delta-method confidence intervals](../assets/plots/reg_marginal_effects.svg)
![Average marginal effects with delta-method confidence intervals (dark)](../assets/plots/reg_marginal_effects_dark.svg)

### Logit Odds Ratios

For multiplicative interpretation of logit slopes, call [`odds_ratio`](@ref) to obtain exponentiated coefficients and delta-method confidence intervals:

```@example bin_ex
or_lgt = odds_ratio(m_lgt; conf_level=0.90)
fig_or = plot_result(or_lgt)
report(or_lgt)
```

Each young child (`kidslt6`) lowers the odds of labor-force participation by roughly 76 percent (odds ratio near `0.24`), whereas an additional year of education raises participation odds by approximately 24 percent.

![Logit odds-ratio forest plot with log-scale confidence intervals](../assets/plots/odds_ratio_forest.svg)
![Logit odds-ratio forest plot with log-scale confidence intervals (dark)](../assets/plots/odds_ratio_forest_dark.svg)

## Options

### Estimation Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `cov_type` | `Symbol` | `:ols` | Covariance estimator: `:ols` (inverse Fisher information), `:hc0`, `:hc1`, `:hc2`, `:hc3`, or `:cluster`. |
| `varnames` | `Union{Nothing,Vector{String}}` | `nothing` | Regressor labels matching the columns of `X`. |
| `clusters` | `Union{Nothing,AbstractVector}` | `nothing` | Cluster membership vector required when `cov_type = :cluster`. |
| `max_iter` | `Int` | `100` | Maximum IRLS (Fisher scoring) iterations. |
| `tol` | `Real` | `1e-8` | Convergence tolerance (`default_abstol(T)`) on parameter updates. |
| `depvar` | `String` | `"y"` | Dependent variable label displayed in `report`. |
| `intercept` | `Bool` | `true` | Prepend a constant column when calling the `CrossSectionData` method. |

### Post-Estimation Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `type` | `Symbol` | `:ame` | Marginal-effects rule: `:ame` (average), `:mem` (at means), or `:mer` (at representative `at` values). |
| `at` | `Union{Nothing,Dict}` | `nothing` | 1-based column-index-to-value overrides (`Dict{Int,Real}`) used when `type = :mer`. |
| `conf_level` | `Real` | `0.90` | Nominal confidence level (`DEFAULT_CI_MICRO`) on `marginal_effects` and `odds_ratio`. |
| `threshold` | `Real` | `0.5` | Predicted-probability cutoff in `(0, 1)` for `classification_table`. |

## Stored Results

| Result Type | Key Fields | Accessors and Verbs |
|---|---|---|
| `LogitModel{T}` | `y`, `X`, `beta`, `vcov_mat`, `residuals` (deviance), `fitted`, `loglik`, `loglik_null`, `pseudo_r2`, `aic`, `bic`, `varnames`, `converged`, `iterations`, `cov_type`, `depvar` | `report`, `coef`, `vcov`, `stderror`, `confint`, `residuals`, `fitted`, `predict`, `loglikelihood`, `aic`, `bic`, `nobs`, `dof`, `dof_residual`, `marginal_effects`, `odds_ratio`, `classification_table`, `plot_result` |
| `ProbitModel{T}` | `y`, `X`, `beta`, `vcov_mat`, `residuals` (deviance), `fitted`, `loglik`, `loglik_null`, `pseudo_r2`, `aic`, `bic`, `varnames`, `converged`, `iterations`, `cov_type`, `depvar` | `report`, `coef`, `vcov`, `stderror`, `confint`, `residuals`, `fitted`, `predict`, `loglikelihood`, `aic`, `bic`, `nobs`, `dof`, `dof_residual`, `marginal_effects`, `classification_table`, `plot_result` |
| `MarginalEffects{T}` | `effects`, `se`, `z_stat`, `p_values`, `ci_lower`, `ci_upper`, `varnames`, `type`, `conf_level` | `report`, `confint`, `plot_result` |
| `OddsRatio{T}` | `or`, `se`, `ci_lower`, `ci_upper`, `varnames`, `conf_level`, `title`, `ratio_label` | `report`, `confint`, `plot_result` |

`classification_table(m; threshold=0.5)` returns a `Dict{String,Any}` containing `"tp"`, `"fp"`, `"tn"`, `"fn"`, `"accuracy"`, `"sensitivity"`, `"specificity"`, and `"precision"`.

## Methodology

### Fisher Scoring Optimization

Both [`estimate_logit`](@ref) and [`estimate_probit`](@ref) maximize the strictly concave Bernoulli log-likelihood via iteratively reweighted least squares (Fisher scoring) with step-halving line search [greene2018](@cite):

```math
\beta^{(t+1)} = \left(X' W^{(t)} X\right)^{-1} X' W^{(t)} z^{(t)}, \qquad
W_{ii} = \frac{f(\eta_i)^2}{F(\eta_i)\bigl(1 - F(\eta_i)\bigr)}, \qquad
z_i = \eta_i + \frac{y_i - F(\eta_i)}{f(\eta_i)}
```

where:
- ``\eta_i = x_i' \beta^{(t)}`` is the linear predictor at iteration ``t``,
- ``W_{ii}`` simplifies to ``\Lambda(\eta_i)(1 - \Lambda(\eta_i))`` for logit and ``\phi(\eta_i)^2 / [\Phi(\eta_i)(1 - \Phi(\eta_i))]`` for probit,
- extreme probabilities are safeguarded against underflow, and quasi-complete separation is detected heuristically when coefficients diverge while the log-likelihood approaches zero.

### Sandwich Covariance Inference

Under robust or clustered `cov_type`, the bread ``H^{-1} = (X' W X)^{-1}`` is sandwiched around the exact score outer product ``\sum_i s_i s_i'`` where ``s_i = \frac{f(\eta_i)(y_i - F(\eta_i))}{F(\eta_i)(1 - F(\eta_i))} x_i`` (incorporating GLM hat diagonals ``h_{ii} = W_{ii} x_i' H^{-1} x_i`` for `:hc2` and `:hc3`) [cameron_trivedi2005](@cite). Standard errors in [`marginal_effects`](@ref) propagate the full ``k \times k`` parameter covariance ``\widehat{V}`` via analytical Jacobians ``\nabla_\beta \operatorname{ME}_j(\hat{\beta})``, while intercept columns return `NaN` for marginal effects.

### Error Diagnostics

- `ArgumentError`: thrown when `size(X, 1) != length(y)`, `n <= k`, `y` contains values outside ``\{0, 1\}``, `cov_type` is not in `(:ols, :hc0, :hc1, :hc2, :hc3, :cluster)`, `clusters` is missing or mismatched under `:cluster`, `length(varnames) != k`, or `threshold` lies outside ``(0, 1)``.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Ordered Choice Models](@ref ordered_choice), [Multinomial Choice Models](@ref multinomial_choice), [Panel Binary Choice Models](@ref panel_binary_choice), [Sample Selection Models](@ref sample_selection), [Regression Econometrics API](@ref api_regression).
