# [Censored Regression Models](@id censored_regression)

Estimates Type-I censored (Tobit) regression models with left, right, or two-sided censoring under normal, logistic, or extreme-value latent error distributions via globally concave Olsen reparameterization, paired with the McDonald–Moffitt decomposition of unconditional, conditional intensive-margin, and extensive-margin participation effects.

## Syntax

```julia
# Type-I censored regression (matrix or CrossSectionData)
m_tb = estimate_tobit(y, X; lower=0.0, upper=Inf, dist=:normal,
                      cov_type=:mle, clusters=nothing, varnames=nothing,
                      max_iter=1000, tol=default_abstol(T), depvar="y")
m_tb = estimate_tobit(cs, depvar, indepvars; intercept=true, lower=0.0,
                      upper=Inf, dist=:normal, cov_type=:mle, clusters=nothing,
                      max_iter=1000, tol=default_abstol(T))

# McDonald-Moffitt marginal effects (:unconditional, :conditional, :probability)
me = marginal_effects(m_tb; type=:ame, target=:unconditional,
                      at=nothing, conf_level=DEFAULT_CI_MICRO)
```

## Quick Start

```@setup tobit_ex
using MacroEconometricModels, LinearAlgebra, Statistics
mroz = load_example(:mroz)
mroz_tb = CrossSectionData(
    hcat(
        mroz[:, "hours"] ./ 1000.0,
        (mroz[:, "nwifeinc"] .- mean(mroz[:, "nwifeinc"])) ./ 10.0,
        mroz[:, "educ"] .- 12.0,
        (mroz[:, "exper"] .- mean(mroz[:, "exper"])) ./ 10.0,
        (mroz[:, "age"] .- mean(mroz[:, "age"])) ./ 10.0,
        mroz[:, "kidslt6"],
        mroz[:, "kidsge6"],
    );
    varnames=["hours_k", "nwifeinc_10k", "educ_c", "exper_dec", "age_dec", "kidslt6", "kidsge6"],
)
covs = [:nwifeinc_10k, :educ_c, :exper_dec, :age_dec, :kidslt6, :kidsge6]
```

Estimate a left-censored Tobit model of married women's annual labor supply in thousands of hours (`hours_k = hours / 1000`, left-censored at `0.0` for 325 of 753 women) in the Mroz [mroz1987](@cite) dataset, using centered decade/ten-thousand-dollar covariate units for clean Hessian conditioning across all error distributions:

```@example tobit_ex
m_tb = estimate_tobit(mroz_tb, :hours_k, covs; lower=0.0)
report(m_tb)
```

Compute average unconditional marginal effects on observed annual hours ``\partial \mathbb{E}[y_i \mid x_i] / \partial x_{ij}``:

```@example tobit_ex
me_uncond = marginal_effects(m_tb; type=:ame, target=:unconditional)
report(me_uncond)
```

## Model Specification

In the Type-I Tobit model [tobin1958](@cite), [wooldridge2010](@cite), a continuous latent outcome ``y_i^* = x_i' \beta + \varepsilon_i`` with scale ``\sigma > 0`` is observed only inside the interval ``(L, U)`` and piled up at the boundary otherwise:

```math
y_i = \min\!\bigl(\max(y_i^*, L),\; U\bigr), \qquad
y_i^* = x_i' \beta + \sigma z_i, \qquad
\ell(\beta, \sigma) = \sum_{y_i = L} \ln F\!\left(\frac{L - x_i' \beta}{\sigma}\right)
+ \sum_{L < y_i < U} \ln\!\left[\frac{1}{\sigma} f\!\left(\frac{y_i - x_i' \beta}{\sigma}\right)\right]
+ \sum_{y_i = U} \ln\!\left[1 - F\!\left(\frac{U - x_i' \beta}{\sigma}\right)\right]
```

where:
- ``L = \texttt{lower}`` and ``U = \texttt{upper}`` are the left and right censoring thresholds (`lower = 0.0`, `upper = Inf` recovers standard corner-solution left censoring at zero),
- ``F(\cdot)`` and ``f(\cdot)`` are the standardized error CDF and PDF selected by `dist`: standard normal (`:normal`), logistic (`:logistic`), or Gumbel extreme value (`:extreme_value`),
- ``\beta \in \mathbb{R}^k`` measures the effect of ``x_i`` on the latent index ``y_i^*``, **not** the marginal effect on observed ``y_i``, which attenuates according to the probability of being uncensored.

For normal errors left-censored at ``L``, [mcdonald_moffitt1980](@citet) decompose the unconditional marginal effect on ``\mathbb{E}[y_i \mid x_i]`` into intensive-margin and extensive-margin components:

```math
\frac{\partial \mathbb{E}[y_i \mid x_i]}{\partial x_{ij}}
= \Phi(a_i)\,\beta_j
= \Phi(a_i)\,\frac{\partial \mathbb{E}[y_i \mid y_i > L, x_i]}{\partial x_{ij}}
+ \mathbb{E}[y_i - L \mid y_i > L, x_i]\,\frac{\partial \Pr(y_i > L \mid x_i)}{\partial x_{ij}}
```

where:
- ``a_i = (x_i' \beta - L) / \sigma`` is the standardized distance above the left censoring point,
- `target = :unconditional` evaluates ``\Phi(a_i)\beta_j`` (total observed response),
- `target = :conditional` evaluates ``[1 - \lambda(a_i)(a_i + \lambda(a_i))]\,\beta_j`` with inverse Mills ratio ``\lambda(a_i) = \phi(a_i) / \Phi(a_i)`` (intensive hours margin among participants),
- `target = :probability` evaluates ``(\phi(a_i)/\sigma)\,\beta_j`` (extensive participation probability margin).

## Empirical Usage

### McDonald–Moffitt Decomposition on Mroz Hours

In [mroz1987](@cite), 43 percent of married women report zero annual hours worked, creating a corner-solution mass point at zero where OLS is attenuated and inconsistent. Decompose the Tobit hours responses into the intensive margin (`target = :conditional`, change in hours among working women) and the extensive participation margin (`target = :probability`):

```@example tobit_ex
me_cond = marginal_effects(m_tb; type=:ame, target=:conditional)
report(me_cond)
```

```@example tobit_ex
me_prob = marginal_effects(m_tb; type=:ame, target=:probability)
report(me_prob)
```

Each young child under age six (`kidslt6`) lowers unconditional expected annual labor supply by roughly 0.50 thousand hours (about 500 hours), driven simultaneously by a large drop in labor-force participation probability (`target = :probability`) and a reduction in hours worked among those remaining employed (`target = :conditional`).

### Heavy-Tailed Logistic Latent Errors

Because normal Tobit maximum likelihood is inconsistent under non-normal or heavy-tailed latent disturbances [cameron_trivedi2005](@cite), sensitivity to distributional assumptions can be checked directly with `dist = :logistic` or `dist = :extreme_value`:

```@example tobit_ex
m_tb_log = estimate_tobit(mroz_tb, :hours_k, covs; lower=0.0, dist=:logistic)
report(m_tb_log)
```

### Two-Sided Interval Censoring

When data are both bottom-coded and top-coded—such as annual labor supply capped at a standard full-time schedule of `2,000` hours (`hours_cap ∈ [0.0, 2.0]` thousand hours)—specify both `lower` and `upper` on the [mroz1987](@cite) sample (`325` non-participants at `0.0`, `356` strictly interior workers, and `72` full-time/overtime workers right-censored at `2.0`):

```@example tobit_ex
mroz_cap = CrossSectionData(
    hcat(clamp.(mroz_tb[:, "hours_k"], 0.0, 2.0), mroz_tb.data[:, 2:end]);
    varnames=vcat(["hours_cap"], mroz_tb.varnames[2:end]),
)
m_two = estimate_tobit(mroz_cap, :hours_cap, covs; lower=0.0, upper=2.0)
report(m_two)
```

Two-sided Tobit records both `n_censored_left = 325` and `n_censored_right = 72` and accounts simultaneously for non-participation at zero and top-coding at full-time hours when estimating the latent labor-supply slopes and scale ``\hat{\sigma}``.

## Options

### `estimate_tobit` Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `lower` | `Real` | `0.0` | Left-censoring threshold ``L`` (`-Inf` disables left censoring). |
| `upper` | `Real` | `Inf` | Right-censoring threshold ``U`` (`Inf` disables right censoring). |
| `dist` | `Symbol` | `:normal` | Latent error distribution: `:normal`, `:logistic`, or `:extreme_value`. |
| `cov_type` | `Symbol` | `:mle` | Covariance estimator: `:mle`, `:ols`, `:hc0`, `:hc1`, or `:cluster`. |
| `clusters` | `Union{Nothing,AbstractVector}` | `nothing` | Cluster membership vector required when `cov_type = :cluster`. |
| `varnames` | `Union{Nothing,Vector{String}}` | `nothing` | Regressor labels matching the columns of `X`. |
| `max_iter` | `Int` | `1000` | Maximum L-BFGS optimization iterations. |
| `tol` | `Real` | `default_abstol(T)` | Gradient convergence tolerance for L-BFGS optimization. |
| `depvar` | `String` | `"y"` | Dependent variable label displayed in `report`. |
| `intercept` | `Bool` | `true` | Prepend a constant column when calling the `CrossSectionData` method. |

### `marginal_effects` Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `type` | `Symbol` | `:ame` | Evaluation rule: `:ame` (average), `:mem` (at means), or `:mer` (at `at`). |
| `target` | `Symbol` | `:unconditional` | McDonald–Moffitt target: `:unconditional`, `:conditional`, or `:probability`. |
| `at` | `Union{Nothing,Dict}` | `nothing` | Covariate name-to-value overrides when `type = :mer`. |
| `conf_level` | `Real` | `0.90` | Nominal confidence level (`DEFAULT_CI_MICRO`) for delta-method intervals. |

## Stored Results

| Result Type | Key Fields | Accessors and Verbs |
|---|---|---|
| `TobitModel{T}` | `y`, `X`, `beta`, `sigma`, `vcov_mat`, `sigma_se`, `residuals`, `fitted`, `loglik`, `aic`, `bic`, `lower`, `upper`, `n_censored_left`, `n_censored_right`, `dist`, `varnames`, `method`, `converged`, `depvar` | `report`, `coef`, `vcov`, `stderror`, `confint`, `residuals`, `fitted`, `predict`, `loglikelihood`, `aic`, `bic`, `nobs`, `dof`, `marginal_effects` |
| `MarginalEffects{T}` | `effects`, `se`, `z_stat`, `p_values`, `ci_lower`, `ci_upper`, `varnames`, `type`, `conf_level` | `report`, `confint` |

## Methodology

### Globally Concave Olsen Reparameterization

Direct maximization of the normal Tobit log-likelihood in ``(\beta, \sigma)`` is non-concave and sensitive to starting values. For `dist = :normal`, [`estimate_tobit`](@ref) maximizes the strictly concave reparameterization of [olsen1978](@citet):

```math
\delta = \frac{\beta}{\sigma} \in \mathbb{R}^k, \qquad
\gamma = \frac{1}{\sigma} > 0, \qquad
\hat{\beta} = \frac{\hat{\delta}}{\hat{\gamma}}, \qquad
\hat{\sigma} = \frac{1}{\hat{\gamma}}
```

where:
- optimization runs over unconstrained ``(\delta, \log \gamma)`` using L-BFGS with exact `ForwardDiff` gradients, guaranteeing convergence to the unique global maximum whenever the uncensored observations span ``\mathbb{R}^k``,
- the observed-information covariance in ``(\delta, \log \gamma)`` is mapped back to ``(\beta, \sigma)`` by exact Jacobian delta-method transformation,
- for `:logistic` and `:extreme_value`, L-BFGS maximizes the log-likelihood directly in ``(\beta, \log \sigma)`` warm-started from OLS.

### Delta-Method Marginal Effects Covariance

[`marginal_effects`](@ref) evaluates the McDonald–Moffitt scaling factors using tail-stable log-space inverse Mills ratios ``\lambda(a) = \exp(\ln \phi(a) - \ln \Phi(a))`` and differentiates the target vector with respect to the full ``(k + 1)`` parameter vector ``(\beta, \sigma)`` via automatic differentiation to propagate both slope and scale estimation uncertainty [greene2018](@cite).

### Error Diagnostics

- `ArgumentError`: thrown when `size(X, 1) != length(y)`, `n <= k`, `lower >= upper`, `dist` is not in `(:normal, :logistic, :extreme_value)`, `length(varnames) != k`, `type` is not in `(:ame, :mem, :mer)`, `target` is not in `(:unconditional, :conditional, :probability)`, or an `at` key is absent from `m.varnames`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Truncated Regression Models](@ref truncated_regression), [Sample Selection Models](@ref sample_selection), [Binary Choice Models](@ref binary_choice), [Ordered Choice Models](@ref ordered_choice), [Regression Econometrics API](@ref api_regression).
