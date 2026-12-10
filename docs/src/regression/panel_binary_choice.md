# [Panel Binary Choice Models](@id panel_binary_choice)

Binary outcomes observed repeatedly for the same units require nonlinear panel estimators that separate structural covariate effects from persistent unobserved unit heterogeneity. `MacroEconometricModels.jl` provides pooled, Chamberlain conditional fixed-effects, Gauss–Hermite random-effects, and Mundlak correlated random-effects panel logit via [`estimate_panel_logit`](@ref), alongside pooled, random-effects, and correlated random-effects panel probit via [`estimate_panel_probit`](@ref), with average marginal effects computed by [`marginal_effects`](@ref).

## Syntax

```julia
# Panel logit (model ∈ {:pooled, :fe, :re, :cre})
m_logit = estimate_panel_logit(pd, depvar, indepvars;
                               model=:pooled, cov_type=:cluster,
                               max_iter=2000, tol=default_abstol(T),
                               n_quadrature=12)

# Panel probit (model ∈ {:pooled, :re, :cre})
m_probit = estimate_panel_probit(pd, depvar, indepvars;
                                 model=:pooled, cov_type=:cluster,
                                 max_iter=200, tol=default_abstol(T),
                                 n_quadrature=12)

# Average marginal effects (integrating over random effects for :re and :cre)
me = marginal_effects(m_logit; conf_level=0.90, n_quadrature=12)
```

## Quick Start

```@setup panel_bin
using MacroEconometricModels, DataFrames, LinearAlgebra, Random, Statistics
rng = Xoshiro(20260508)

bin_sim = dgp_panel(rng; N=80, T=6, beta=[1.0, -0.7], sigma_u=1.0, kind=:logit)
pd_bin = xtset(bin_sim.df, :id, :time)
```

Fit Chamberlain conditional fixed-effects logit (`model=:fe`) and random-effects logit (`model=:re`) on a binary panel with unobserved entity heterogeneity, then compute average marginal effects:

```@example panel_bin
m_fe = estimate_panel_logit(pd_bin, :y, [:x1, :x2]; model=:fe)
m_re = estimate_panel_logit(pd_bin, :y, [:x1, :x2]; model=:re, n_quadrature=12)
me_re = marginal_effects(m_re; n_quadrature=12)
report(m_fe)
report(me_re)
```

## Model Specification

In a latent-index panel binary choice model, unit ``i = 1, \dots, N`` experiences event ``y_{it} = 1`` at period ``t = 1, \dots, T_i`` whenever a linear index plus unobserved heterogeneity exceeds zero ([chamberlain1980](@cite); [wooldridge2010](@cite)):

```math
y_{it} = \mathbf{1}\!\left\{x_{it}'\beta + \alpha_i + \varepsilon_{it} > 0\right\}, \qquad
\Pr(y_{it} = 1 \mid X_i, \alpha_i) = F\!\left(x_{it}'\beta + \alpha_i\right)
```

where:
- ``y_{it} \in \{0, 1\}`` is the binary dependent variable and ``x_{it} \in \mathbb{R}^k`` is the covariate vector.
- ``\alpha_i`` is the unobserved time-invariant entity effect.
- ``F(\cdot)`` is the logistic CDF ``\Lambda(u) = (1 + e^{-u})^{-1}`` for `estimate_panel_logit` (idiosyncratic variance ``\sigma_\varepsilon^2 = \pi^2/3``) or the standard normal CDF ``\Phi(u)`` for `estimate_panel_probit` (``\sigma_\varepsilon^2 = 1``).

Including dummy variables for every unit ``\alpha_i`` in maximum likelihood creates the Neyman–Scott incidental parameters bias when ``T`` is fixed. Four distinct panel estimators address ``\alpha_i``:
- **Pooled (`:pooled`)**: maximizes the marginal partial log-likelihood ignoring ``\alpha_i`` with entity-clustered sandwich standard errors; identifies population-averaged index coefficients up to scale attenuation ``(1 + \sigma_u^2/\sigma_\varepsilon^2)^{-1/2}``.
- **Conditional fixed effects (`:fe`, logit only)**: conditions on each unit's sufficient statistic ``s_i = \sum_{t=1}^{T_i} y_{it}`` to eliminate ``\alpha_i`` exactly without restricting ``\mathrm{Cov}(X_i, \alpha_i)`` ([chamberlain1980](@cite)); units with all-zero or all-one outcomes carry zero conditional information and are dropped automatically. Fixed-effects probit has no minimal sufficient statistic and is therefore omitted.
- **Random effects (`:re`)**: assumes ``\alpha_i \mid X_i \sim \mathcal{N}(0, \sigma_u^2)`` and integrates ``\alpha_i`` out of the unit likelihood by Gauss–Hermite quadrature, reporting ``\hat{\sigma}_u`` and intraclass correlation ``\hat{\rho} = \hat{\sigma}_u^2 / (\hat{\sigma}_u^2 + \sigma_\varepsilon^2)``.
- **Correlated random effects (`:cre`)**: models ``\alpha_i \mid X_i \sim \mathcal{N}(\psi + \bar{x}_i'\xi, \sigma_a^2)`` by augmenting `:re` with entity time means ``\bar{x}_i`` ([mundlak1978](@cite); [wooldridge2010](@cite)), allowing correlation between ``\alpha_i`` and ``X_i`` while retaining marginal-effect identification.

## Empirical Usage

### Democracy Transitions in Panel Data

Model binary democratic status (`dem`) as a function of log GDP per capita (`y`) on the Acemoglu, Naidu, Restrepo, and Robinson (2019) panel (`load_example(:ddcg)`; [acemoglu_naidu_restrepo_robinson2019](@cite)). Using a five-year decadal slice (1965, 1975, 1985, 1995, 2005) yields a clean short-``T`` panel (`T = 5`) ideal for comparing pooled, Chamberlain conditional FE, and Mundlak CRE logit:

```@example panel_bin
ddcg = load_example(:ddcg)
df_d = DataFrame(id=ddcg.group_id, year=ddcg.time_id,
                 y=ddcg.data[:, 1], dem=ddcg.data[:, 2])
df_d = filter(r -> r.year in (1965, 1975, 1985, 1995, 2005) &&
                   !isnan(r.y) && !isnan(r.dem), df_d)
df_d.y_std = (df_d.y .- mean(df_d.y)) ./ std(df_d.y)
pd_dem = xtset(df_d, :id, :year)

m_dem_pool = estimate_panel_logit(pd_dem, :dem, [:y_std]; model=:pooled, cov_type=:cluster)
m_dem_fe   = estimate_panel_logit(pd_dem, :dem, [:y_std]; model=:fe)
m_dem_cre  = estimate_panel_logit(pd_dem, :dem, [:y_std]; model=:cre, n_quadrature=12)
report(m_dem_pool)
report(m_dem_fe)
report(m_dem_cre)
```

In the pooled specification, cross-country differences in income correlate strongly with democracy. Moving to conditional fixed effects (`:fe`) or Mundlak CRE (`:cre`) isolates within-country transitions over time; the coefficient on `mean_y_std` inside `:cre` captures the between-country unobserved heterogeneity correlation.

### Correlated Random-Effects Probit

When unobserved heterogeneity correlates with covariates, standard random-effects probit is inconsistent while Mundlak CRE probit recovers consistent within-unit slopes and population-averaged marginal effects ([wooldridge2010](@cite)):

```@example panel_bin
N_cr, T_cr = 100, 6
n_cr = N_cr * T_cr
id_cr = repeat(1:N_cr, inner=T_cr)
t_cr  = repeat(1:T_cr, outer=N_cr)
z_bar = repeat(randn(rng, N_cr), inner=T_cr)
x1_cr = z_bar .+ randn(rng, n_cr)
x2_cr = randn(rng, n_cr)
alpha_cr = 0.7 .* z_bar .+ 0.6 .* repeat(randn(rng, N_cr), inner=T_cr)
y_cr = Float64.((0.2 .+ 0.9 .* x1_cr .- 0.6 .* x2_cr .+ alpha_cr .+ randn(rng, n_cr)) .> 0)
pd_cr = xtset(DataFrame(id=id_cr, t=t_cr, y=y_cr, x1=x1_cr, x2=x2_cr), :id, :t)

m_pr_re  = estimate_panel_probit(pd_cr, :y, [:x1, :x2]; model=:re, n_quadrature=12)
m_pr_cre = estimate_panel_probit(pd_cr, :y, [:x1, :x2]; model=:cre, n_quadrature=12)
me_pr    = marginal_effects(m_pr_cre; n_quadrature=12)
report(m_pr_re)
report(m_pr_cre)
report(me_pr)
```

Because `alpha_cr` loads positively on the group component of `x1_cr`, standard `:re` probit overstates the slope on `x1`, whereas `:cre` probit absorbs the correlated entity mean `mean_x1` and recovers the true structural parameters ``(0.9, -0.6)`` alongside delta-method average marginal effects.

## Options

### Estimator Keywords

| Keyword | Type | Default | Description |
|:--------|:-----|:--------|:------------|
| `model` | `Symbol` | `:pooled` | Estimator: `:pooled`, `:fe` (logit only), `:re`, or `:cre`. |
| `cov_type` | `Symbol` | `:cluster` | Covariance type: `:cluster` (entity-clustered sandwich) or `:ols` (inverse information). |
| `max_iter` | `Int` | `2000` (`200` for probit) | Maximum optimization iterations. |
| `tol` | `Real` | `default_abstol(T)` | Convergence tolerance on the score or step norm. |
| `n_quadrature` | `Int` | `12` | Number of Gauss–Hermite quadrature nodes for `:re` and `:cre`. |

### `marginal_effects` Keywords

| Keyword | Type | Default | Description |
|:--------|:-----|:--------|:------------|
| `conf_level` | `Real` | `0.90` | Confidence interval coverage probability (`DEFAULT_CI_MICRO`). |
| `n_quadrature` | `Int` | `12` | Gauss–Hermite quadrature nodes used to average marginal effects over ``\alpha_i`` in `:re` and `:cre`. |

## Stored Results

Both `PanelLogitModel{T}` and `PanelProbitModel{T}` implement `StatsAPI.RegressionModel` (`coef`, `vcov`, `stderror`, `confint`, `predict`, `nobs`, `dof`, `dof_residual`, `loglikelihood`, `aic`, `bic`, `islinear`) with default 90% normal confidence intervals (`DEFAULT_CI_MICRO`), plus `report` and `marginal_effects`.

| Struct | Key Fields | Description |
|:-------|:-----------|:------------|
| `PanelLogitModel{T}` | `beta`, `vcov_mat`, `fitted`, `loglik`, `loglik_null`, `pseudo_r2`, `aic`, `bic` | Logit estimates, covariance, predicted probabilities, and likelihood fit statistics. |
| `PanelLogitModel{T}` | `sigma_u`, `rho`, `method`, `cov_type`, `converged`, `iterations`, `n_obs`, `n_groups` | Random-effect scale ``\hat{\sigma}_u``, intraclass share ``\hat{\rho}``, convergence status, and sample counts. |
| `PanelProbitModel{T}` | `beta`, `vcov_mat`, `fitted`, `loglik`, `loglik_null`, `pseudo_r2`, `sigma_u`, `rho`, `converged` | Identical field layout for pooled, `:re`, and `:cre` panel probit models. |
| `MarginalEffects{T}` | `effects`, `se`, `z_stat`, `p_values`, `ci_lower`, `ci_upper`, `varnames`, `type`, `conf_level` | Average marginal effects, delta-method standard errors, ``z``-statistics, and confidence intervals. |

## Methodology

### Likelihood Evaluation

For Chamberlain's conditional logit (`:fe`), conditioning on the sufficient statistic ``s_i = \sum_{t=1}^{T_i} y_{it}`` cancels ``\alpha_i`` identically ([chamberlain1980](@cite)); for random-effects logit and probit (`:re`, `:cre`), integrating out ``\alpha_i = \sigma_u z`` with ``z \sim \mathcal{N}(0, 1)`` gives the marginal unit likelihood:

```math
\Pr\!\left(y_i \mid X_i, s_i\right) =
\frac{\exp\!\left(\sum_{t=1}^{T_i} y_{it} x_{it}'\beta\right)}
{\sum_{d \in \mathcal{B}_i(s_i)} \exp\!\left(\sum_{t=1}^{T_i} d_t x_{it}'\beta\right)},
\qquad
\mathcal{L}_i^{\mathrm{RE}}(\beta, \sigma_u) =
\int_{-\infty}^{\infty} \prod_{t=1}^{T_i} F\!\left((2y_{it}-1)(x_{it}'\beta + \sigma_u z)\right)\phi(z)\,dz
```

where:
- ``\mathcal{B}_i(s_i) = \{d \in \{0, 1\}^{T_i} : \sum_t d_t = s_i\}`` is the set of binary histories matching unit ``i``'s total outcome count ``s_i``.
- `estimate_panel_logit` evaluates ``\log \sum_{d \in \mathcal{B}_i(s_i)} \exp(d' X_i \beta)`` in ``O(T_i s_i)`` operations using a log-space forward–backward dynamic program (`logaddexp`), avoiding exponential overflow even for large linear predictors.
- ``\phi(z)`` is the standard normal density; the integral is approximated with `n_quadrature`-point Gauss–Hermite quadrature, and standard errors follow from observed information or the entity-clustered score sandwich.

### Average Marginal Effects

For `:re` and `:cre` fits, [`marginal_effects`](@ref) computes population-averaged partial effects by integrating ``\beta_j f(x_{it}'\hat{\beta} + \hat{\sigma}_u z)`` over ``z \sim \mathcal{N}(0, 1)`` via Gauss–Hermite quadrature and propagating parameter uncertainty through the delta method ([wooldridge2010](@cite)). For `:fe` conditional logit, marginal effects cannot be computed without specifying the unobserved distribution of ``\alpha_i``; report odds ratios ``\exp(\hat{\beta}_j)`` or estimate `:cre` to obtain average partial effects.

### Error Diagnostics

- `ArgumentError`: thrown if `depvar` contains values outside ``\{0, 1\}``; if `model` is invalid (including passing `model=:fe` to `estimate_panel_probit`); if `depvar` or any regressor is not found in `pd`; or if no panel units switch outcome status under `model=:fe`.
- Convergence warnings: both functions emit a warning if IRLS or quasi-Newton optimization hits `max_iter` without convergence; standardize large-scale covariates or increase `max_iter` when panels have quasi-complete separation.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Static Linear Panel Models](@ref static_panel), [Binary Choice Models](@ref binary_choice), [Ordered Choice Models](@ref ordered_choice), [Multinomial Choice Models](@ref multinomial_choice), [Regression Econometrics API](@ref api_regression), [API Reference](@ref api_page).
