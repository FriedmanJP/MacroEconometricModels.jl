# [Count Data Regression](@id count_regression)

Estimates non-negative integer count regression models via Poisson quasi-maximum likelihood (`estimate_poisson`) with sandwich robust or clustered covariance matrices and Negative Binomial 2 maximum likelihood (`estimate_negbin`) for overdispersed counts, paired with Cameron–Trivedi overdispersion testing (`test_dispersion`), incidence rate ratios (`incidence_rate_ratio`), and average marginal effects.

## Syntax

```julia
# Poisson QMLE and Negative Binomial 2 estimation (matrix or CrossSectionData)
m_ps = estimate_poisson(y, X; offset=nothing, exposure=nothing, cov_type=:hc0,
                        varnames=nothing, clusters=nothing, max_iter=100,
                        tol=1e-8, depvar="y")
m_nb = estimate_negbin(y, X; offset=nothing, exposure=nothing, varnames=nothing,
                       max_iter=1000, tol=1e-8, depvar="y")
m_ps = estimate_poisson(cs, depvar, indepvars; intercept=true, offset=nothing,
                        exposure=nothing, cov_type=:hc0, clusters=nothing)
m_nb = estimate_negbin(cs, depvar, indepvars; intercept=true, offset=nothing,
                       exposure=nothing)

# Overdispersion test, incidence rate ratios, and marginal effects
disp = test_dispersion(m_ps)
irr  = incidence_rate_ratio(m_nb; conf_level=DEFAULT_CI_MICRO)
me   = marginal_effects(m_nb; conf_level=DEFAULT_CI_MICRO)
```

## Quick Start

```@setup count_ex
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(20260513)
d_nb = dgp_cross_section(rng; kind=:nb, beta=[0.5, 0.7, -0.4], N=350, dispersion=1.2)
```

Fit a Poisson quasi-maximum likelihood model on an overdispersed count cross-section and test equidispersion with [`test_dispersion`](@ref):

```@example count_ex
m_ps = estimate_poisson(d_nb.y, d_nb.X; cov_type=:hc0,
                        varnames=["const", "x1", "x2"], depvar="counts")
report(m_ps)
report(test_dispersion(m_ps))
```

Estimate the Negative Binomial 2 model ([`estimate_negbin`](@ref)) to model overdispersion directly and inspect incidence rate ratios:

```@example count_ex
m_nb = estimate_negbin(d_nb.y, d_nb.X;
                       varnames=["const", "x1", "x2"], depvar="counts")
report(m_nb)
```

## Model Specification

For non-negative integer counts ``y_i \in \{0, 1, 2, \dots\}`` with optional known log-rate offset ``o_i`` (or exposure ``E_i > 0`` entered as ``o_i = \ln E_i``), both [`estimate_poisson`](@ref) and [`estimate_negbin`](@ref) specify an exponential conditional mean function [gourieroux_monfort_trognon1984](@cite), [cameron_trivedi1986](@cite), [cameron_trivedi2013](@cite):

```math
\mathbb{E}[y_i \mid x_i] = \mu_i = \exp(x_i' \beta + o_i), \qquad
\operatorname{Var}_{\text{Poisson}}(y_i \mid x_i) = \mu_i, \qquad
\operatorname{Var}_{\text{NB2}}(y_i \mid x_i) = \mu_i + \alpha \mu_i^2
```

where:
- ``x_i \in \mathbb{R}^k`` is the covariate vector and ``\beta \in \mathbb{R}^k`` are semi-elasticities (a one-unit rise in ``x_{ij}`` multiplies the expected count ``\mu_i`` by the incidence rate ratio ``\operatorname{IRR}_j = \exp(\beta_j)``),
- ``o_i`` is an optional additive `offset` (mutually exclusive with `exposure`) whose slope is fixed to ``1`` so ``\mathbb{E}[y_i / E_i \mid x_i] = \exp(x_i' \beta)`` models event rates per unit of exposure,
- ``\alpha \ge 0`` is the Negative Binomial 2 quadratic overdispersion parameter (``\alpha = 0`` collapses NB2 to Poisson).

By the Poisson quasi-maximum likelihood theorem [gourieroux_monfort_trognon1984](@cite), [`estimate_poisson`](@ref) remains consistent for ``\beta`` whenever the conditional mean ``\exp(x_i' \beta + o_i)`` is correctly specified—even under severe overdispersion—provided sandwich standard errors (`cov_type = :hc0`, the default) are used. When overdispersion is present, [`estimate_negbin`](@ref) delivers efficiency gains and valid probability predictions.

## Empirical Usage

### Incidence Rate Ratios

On the overdispersed count cross-section above, the Cameron–Trivedi regression-based test (`test_dispersion`) strongly rejects Poisson equidispersion under both NB2 (quadratic variance) and NB1 (linear variance) alternatives, and `estimate_negbin` recovers both the true slopes ``\beta = (0.5, 0.7, -0.4)`` and the overdispersion parameter ``\alpha \approx 1.2``. Inspect multiplicative incidence rate ratios and additive average marginal effects ``\operatorname{AME}_j = n^{-1}\sum_i \hat{\mu}_i \hat{\beta}_j``:

```@example count_ex
irr_nb = incidence_rate_ratio(m_nb; conf_level=0.90)
report(irr_nb)
```

```@example count_ex
me_nb = marginal_effects(m_nb; conf_level=0.90)
report(me_nb)
```

### Empirical Household Fertility Counts on Mroz

Apply Poisson QMLE and the Cameron–Trivedi dispersion test to total children at home (`kidslt6 + kidsge6`) in the Mroz [mroz1987](@cite) cross-section of 753 households:

```@example count_ex
mroz = load_example(:mroz)
n_m = mroz.N_obs
kids_tot = mroz[:, "kidslt6"] .+ mroz[:, "kidsge6"]
X_kids = hcat(ones(n_m), mroz[:, "age"], mroz[:, "educ"],
              mroz[:, "nwifeinc"], mroz[:, "city"])
vn_kids = ["const", "age", "educ", "nwifeinc", "city"]

m_kids_ps = estimate_poisson(kids_tot, X_kids; cov_type=:hc1,
                             varnames=vn_kids, depvar="children")
report(m_kids_ps)
report(test_dispersion(m_kids_ps))
```

### Modeling Event Rates with Exposure

When counts accumulate over unequal observation windows or population bases ``E_i`` (such as patents per R&D dollar or accidents per million vehicle-miles), pass `exposure = E` so the log-exposure enters with unit slope:

```@example count_ex
n_exp = 280
E_exp = 0.5 .+ 2.5 .* rand(rng, n_exp)
X_exp = hcat(ones(n_exp), randn(rng, n_exp))
mu_exp = E_exp .* exp.(X_exp * [-0.4, 0.65])
# Draw exact Poisson counts via Knuth algorithm
y_pois = zeros(n_exp)
for i in 1:n_exp
    L = exp(-mu_exp[i])
    k = 0
    p = 1.0
    while p > L
        k += 1
        p *= rand(rng)
    end
    y_pois[i] = Float64(k - 1)
end
m_rate = estimate_poisson(y_pois, X_exp; exposure=E_exp, cov_type=:hc1,
                          varnames=["const", "x1"], depvar="events")
report(m_rate)
```

## Options

### Count Estimation Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `offset` | `Union{Nothing,AbstractVector}` | `nothing` | Additive log-link offset vector entering ``x_i' \beta + o_i`` with coefficient ``1`` (mutually exclusive with `exposure`). |
| `exposure` | `Union{Nothing,AbstractVector}` | `nothing` | Strictly positive exposure vector converted internally to `offset = log.(exposure)`. |
| `cov_type` | `Symbol` | `:hc0` | Covariance estimator on `estimate_poisson`: `:hc0` (GMT QMLE sandwich), `:mle` (inverse Fisher information), `:hc1`, `:hc2`, `:hc3`, or `:cluster`. |
| `clusters` | `Union{Nothing,AbstractVector}` | `nothing` | Cluster membership vector required when `cov_type = :cluster` in `estimate_poisson`. |
| `varnames` | `Union{Nothing,Vector{String}}` | `nothing` | Regressor labels matching the columns of `X`. |
| `max_iter` | `Int` | `100` | Maximum optimization iterations (`100` for Poisson IRLS; `1000` for NB2 L-BFGS). |
| `tol` | `Real` | `1e-8` | Convergence tolerance (`default_abstol(T)`). |
| `depvar` | `String` | `"y"` | Dependent variable label displayed in `report`. |
| `intercept` | `Bool` | `true` | Prepend a constant column when calling the `CrossSectionData` method. |
| `conf_level` | `Real` | `0.90` | Nominal confidence level (`DEFAULT_CI_MICRO`) for `incidence_rate_ratio` and `marginal_effects`. |

## Stored Results

| Result Type | Key Fields | Accessors and Verbs |
|---|---|---|
| `PoissonModel{T}` | `y`, `X`, `beta`, `vcov_mat`, `residuals` (deviance), `fitted`, `offset`, `loglik`, `loglik_null`, `pseudo_r2`, `deviance`, `null_deviance`, `aic`, `bic`, `varnames`, `converged`, `iterations`, `cov_type`, `depvar` | `report`, `coef`, `vcov`, `stderror`, `confint`, `residuals`, `fitted`, `predict`, `deviance`, `loglikelihood`, `aic`, `bic`, `r2`, `nobs`, `dof`, `test_dispersion`, `incidence_rate_ratio`, `marginal_effects` |
| `NegBinModel{T}` | `y`, `X`, `beta`, `alpha`, `vcov_mat`, `alpha_se`, `residuals`, `fitted`, `offset`, `loglik`, `loglik_null`, `pseudo_r2`, `deviance`, `null_deviance`, `aic`, `bic`, `varnames`, `converged`, `iterations`, `cov_type`, `depvar` | `report`, `coef`, `vcov`, `stderror`, `confint`, `residuals`, `fitted`, `predict`, `deviance`, `loglikelihood`, `aic`, `bic`, `r2`, `nobs`, `dof`, `incidence_rate_ratio`, `marginal_effects` |
| `DispersionTest{T}` | `nb2` (`alpha`, `se`, `t_stat`, `p_value`), `nb1` (`alpha`, `se`, `t_stat`, `p_value`), `n` | `report`, `pvalue` |
| `OddsRatio{T}` | `or` (IRR values), `se`, `ci_lower`, `ci_upper`, `varnames`, `conf_level`, `title`, `ratio_label` | `report`, `confint` |

## Methodology

### Poisson IRLS Estimation

[`estimate_poisson`](@ref) maximizes the strictly concave Poisson log-likelihood by iteratively reweighted least squares with working weights ``W_{ii} = \mu_i`` and step-halving line search, defaulting to the Gourieroux–Monfort–Trognon [gourieroux_monfort_trognon1984](@cite) sandwich covariance ``(X' W X)^{-1} [\sum_i (y_i - \hat{\mu}_i)^2 x_i x_i'] (X' W X)^{-1}`` (`:hc0`). [`estimate_negbin`](@ref) maximizes the NB2 log-likelihood jointly over ``(\beta, \log \alpha)`` using L-BFGS with exact `ForwardDiff` gradients warm-started from Poisson slopes and the Cameron–Trivedi moment estimator of ``\alpha`` [lawless1987](@cite):

```math
\ell_{\text{NB2}}(\beta, \alpha) = \sum_{i=1}^{n} \left[
\ln\Gamma(y_i + \alpha^{-1}) - \ln\Gamma(\alpha^{-1}) - \ln(y_i!)
+ \alpha^{-1}\ln\!\left(\frac{\alpha^{-1}}{\alpha^{-1} + \mu_i}\right)
+ y_i \ln\!\left(\frac{\mu_i}{\alpha^{-1} + \mu_i}\right)
\right]
```

where:
- ``\mu_i = \exp(x_i' \beta + o_i)`` is the conditional mean and ``\alpha > 0`` is the dispersion parameter,
- observed information from the exact Hessian in ``(\beta, \log \alpha)`` yields `vcov_mat` and the delta-method standard error `alpha_se`.

### Cameron–Trivedi Overdispersion Regression

[`test_dispersion`](@ref) implements the auxiliary regression test of [cameron_trivedi1990](@citet) directly from a fitted `PoissonModel`, regressing ``z_i = [(y_i - \hat{\mu}_i)^2 - y_i] / \hat{\mu}_i`` on ``\hat{\mu}_i`` (NB2 alternative, ``\operatorname{Var}(y_i \mid x_i) = \mu_i + \alpha \mu_i^2``) and on a constant ``1`` (NB1 alternative, ``\operatorname{Var}(y_i \mid x_i) = (1 + \alpha)\mu_i``) with heteroskedasticity-robust standard errors.

### Error Diagnostics

- `ArgumentError`: thrown when `size(X, 1) != length(y)`, `n <= k`, `y` contains negative or non-integer values, both `offset` and `exposure` are passed simultaneously, any `exposure` entry is non-positive, `offset`/`exposure` length mismatches ``n``, `cov_type` is invalid, `clusters` is missing or mismatched under `:cluster`, or `length(varnames) != k`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Binary Choice Models](@ref binary_choice), [Censored Regression Models](@ref censored_regression), [Generalized Method of Moments](@ref gmm), [Regression Econometrics API](@ref api_regression).
