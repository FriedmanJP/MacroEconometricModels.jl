# [Multinomial Choice Models](@id multinomial_choice)

Estimates unordered discrete-choice models over ``J \ge 3`` alternatives by McFadden multinomial logit with category marginal effects and Hausman–McFadden Independence of Irrelevant Alternatives (IIA) testing, alongside Matějka–McKay rational inattention discrete-choice solving, endogenous consideration-set characterization, RI IIA diagnostics, and maximum-likelihood RI logit estimation.

## Syntax

```julia
# Multinomial logit and Hausman-McFadden IIA test (matrix or CrossSectionData)
m_ml = estimate_mlogit(y, X; cov_type=:ols, varnames=nothing, clusters=nothing,
                       max_iter=200, tol=default_abstol(T), depvar="y")
m_ml = estimate_mlogit(cs, depvar, indepvars; intercept=true, cov_type=:ols,
                       clusters=nothing, max_iter=200, tol=default_abstol(T))
me   = marginal_effects(m_ml; conf_level=DEFAULT_CI_MICRO)
iia  = test_hausman_iia(m_ml; omit_category=2)

# Matejka-McKay rational inattention discrete choice and RI logit estimation
sol  = solve_ri_discrete(U, mu; channel=nothing, omega=nothing, capacity=nothing,
                         units=nothing, tol=1e-12, max_iter=5000)
riia = test_ri_iia(U, mu, new_option_payoffs; channel=nothing, omega=nothing,
                   capacity=nothing, units=nothing, tol=1e-12)
m_ri = estimate_ri_logit(choices, menu_attributes, env_id; state_id=nothing,
                         priors=nothing, base_payoff=nothing,
                         normalize=(base_payoff === nothing ? :omega_one : :none),
                         cov_type=:hessian, varnames=nothing, tol=1e-10,
                         max_iter=400)
```

## Quick Start

```@setup mlogit_ex
using MacroEconometricModels, LinearAlgebra, Statistics
mroz = load_example(:mroz)
n_mroz = mroz.N_obs
supply = [h == 0 ? 1 : h < 1000 ? 2 : h < 2000 ? 3 : 4 for h in mroz[:, "hours"]]
X_ml = hcat(ones(n_mroz), mroz[:, "nwifeinc"], mroz[:, "educ"],
            mroz[:, "exper"], mroz[:, "kidslt6"])
vn_ml = ["const", "nwifeinc", "educ", "exper", "kidslt6"]
```

Estimate an unordered multinomial logit across four labor-supply regimes (`0`, `1–999`, `1000–1999`, `2000+` annual hours) in the Mroz [mroz1987](@cite) dataset:

```@example mlogit_ex
m_ml = estimate_mlogit(supply, X_ml; cov_type=:hc1, varnames=vn_ml, depvar="supply")
report(m_ml)
```

Solve a Matějka–McKay rational inattention discrete-choice problem under a Shannon mutual-information cost ``\omega = 0.3`` nats:

```@example mlogit_ex
U_dc = [0.6 0.6; 1.0 0.0]
sol_dc = solve_ri_discrete(U_dc, [0.5, 0.5]; omega=0.3)
report(sol_dc)
```

## Model Specification

### Multinomial Logit

For an unordered response ``y_i \in \{1, \dots, J\}`` (`J >= 3`) with base alternative normalized to ``\beta_1 = 0``, [`estimate_mlogit`](@ref) models choice probabilities via the softmax link [mcfadden1974](@cite), [wooldridge2010](@cite):

```math
\Pr(y_i = j \mid x_i) = \frac{\exp(x_i' \beta_j)}{1 + \sum_{m=2}^{J} \exp(x_i' \beta_m)} \quad (j = 2, \dots, J), \qquad
\Pr(y_i = 1 \mid x_i) = \frac{1}{1 + \sum_{m=2}^{J} \exp(x_i' \beta_m)}
```

where:
- ``x_i \in \mathbb{R}^K`` is the individual covariate vector (include an intercept column in `X`),
- ``\beta_j \in \mathbb{R}^K`` measures the effect of ``x_i`` on the log-odds ratio ``\ln[\Pr(y_i = j \mid x_i) / \Pr(y_i = 1 \mid x_i)]`` relative to base category ``1``,
- the log-odds ratio between any two alternatives ``j`` and ``l`` depends only on ``\beta_j - \beta_l`` and is independent of other alternatives (the IIA property tested by [`test_hausman_iia`](@ref) [hausman_mcfadden1984](@cite)).

### Rational Inattention Discrete Choice

When a decision maker faces a ``J \times S`` state-contingent payoff matrix ``U`` under prior ``\mu \in \Delta^{S-1}`` and pays Shannon mutual-information cost ``\omega > 0`` per nat (or faces capacity bound ``\kappa``), [matejka_mckay2015](@citet) and [caplin_dean_leahy2019](@citet) prove that optimal state-dependent choice probabilities form an endogenously weighted generalized logit:

```math
P(j \mid s) = \frac{P(j)\,\exp(U_{js}/\omega)}{\sum_{k=1}^{J} P(k)\,\exp(U_{ks}/\omega)}, \qquad
\zeta_j = \sum_{s=1}^{S} \mu_s \, \frac{\exp(U_{js}/\omega)}{\sum_{k=1}^{J} P(k)\,\exp(U_{ks}/\omega)} \le 1
```

where:
- ``P(j) = \sum_{s=1}^{S} \mu_s P(j \mid s)`` is the endogenous unconditional probability of alternative ``j``,
- ``\mathcal{C} = \{j : P(j) > 0\}`` is the active consideration set with Karush–Kuhn–Tucker multipliers ``\zeta_j = 1`` for ``j \in \mathcal{C}`` and ``\zeta_j \le 1`` for pruned options ``j \notin \mathcal{C}``,
- ``\omega \ge 0`` is the marginal cost of mutual information ``\mathcal{I} = \sum_{s,j} \mu_s P(j \mid s) \ln(P(j \mid s) / P(j))``.

## Empirical Usage

### Category Marginal Effects

Unlike ordered logit, multinomial logit permits every covariate to exert distinct effects across labor-supply brackets in [mroz1987](@cite). Compute average marginal effects across all four brackets and test IIA by omitting bracket 2 (`1–999` annual hours):

```@example mlogit_ex
me_ml = marginal_effects(m_ml; conf_level=0.90)
report(me_ml)
```

```@example mlogit_ex
iia_ml = test_hausman_iia(m_ml; omit_category=2)
report(iia_ml)
```

![Multinomial logit alternative-specific coefficient estimates](../assets/plots/mlogit_coef.svg)
![Multinomial logit alternative-specific coefficient estimates (dark)](../assets/plots/mlogit_coef_dark.svg)

### Red-Bus Blue-Bus Violation Under Rational Inattention

Because endogenous unconditional choice weights ``P(j)`` adapt when the menu changes, rational inattention discrete choice systematically violates McFadden IIA [matejka_mckay2015](@cite). Duplicating the risky alternative (`U_dc[2, :]`) splits its share symmetrically while leaving the safe alternative's share unchanged, which [`test_ri_iia`](@ref) diagnoses explicitly:

```@example mlogit_ex
iia_ri = test_ri_iia(U_dc, [0.5, 0.5], U_dc[2, :]; omega=0.3)
report(iia_ri)
```

### Estimating Rational Inattention Logit

Apply [`estimate_ri_logit`](@ref) directly to binary labor-force participation (`inlf`: stay home vs. participate) in [mroz1987](@cite) across ``M = 3`` schooling environments (`educ < 12`, `educ == 12`, `educ > 12`) and ``S = 4`` household states defined by `(exper > median(exper), kidslt6 == 0)`. Within each environment, cell-average experience and negative young-children count are centered at the Laplace-smoothed empirical prior mean and scaled to unit RMS so the payoff difference between working and staying home switches sign across states:

```@example mlogit_ex
choices_ri = Int.(mroz[:, "inlf"]) .+ 1
educ_v = mroz[:, "educ"]
exper_v = mroz[:, "exper"]
k6_v = mroz[:, "kidslt6"]
med_exp = median(exper_v)

env_ri = [e < 12 ? 1 : (e == 12 ? 2 : 3) for e in educ_v]
st_ri = [1 + (ex > med_exp ? 1 : 0) + 2 * (k6 == 0 ? 1 : 0)
         for (ex, k6) in zip(exper_v, k6_v)]

M_ri, S_ri, J_ri, K_ri = 3, 4, 2, 2
raw_attr = zeros(S_ri, K_ri, M_ri)
emp_cnt = zeros(S_ri, M_ri)
for m in 1:M_ri
    for s in 1:S_ri
        idx = findall(i -> env_ri[i] == m && st_ri[i] == s, 1:n_mroz)
        emp_cnt[s, m] = length(idx)
        raw_attr[s, 1, m] = mean(exper_v[idx])
        raw_attr[s, 2, m] = -mean(k6_v[idx])
    end
    w = (emp_cnt[:, m] .+ 1.0 / S_ri) ./ (sum(emp_cnt[:, m]) + 1.0)
    for k in 1:K_ri
        raw_attr[:, k, m] .-= dot(w, raw_attr[:, k, m])
    end
end
menu_ri = zeros(J_ri, S_ri, K_ri, M_ri)
for k in 1:K_ri
    sd_k = sqrt(mean(raw_attr[:, k, :] .^ 2))
    menu_ri[2, :, k, :] .= raw_attr[:, k, :] ./ sd_k
end

m_ri = estimate_ri_logit(choices_ri, menu_ri, env_ri;
                         state_id=st_ri, priors=:empirical,
                         normalize=:omega_one,
                         varnames=["exper_dev", "no_kids6_dev"])
report(m_ri)
```

Because `base_payoff` is omitted and `normalize = :omega_one` sets the shadow cost scale ``\omega = 1``, the estimated weights measure payoffs in units of the marginal cost of attention, and `report(m_ri)` compares the RI logit fit against a standard multinomial logit benchmark across all three schooling environments.

## Options

### Multinomial Logit Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `cov_type` | `Symbol` | `:ols` | Covariance estimator: `:ols`, `:mle`, `:hc0`, `:hc1`, or `:cluster`. |
| `varnames` | `Union{Nothing,Vector{String}}` | `nothing` | Regressor labels matching the columns of `X`. |
| `clusters` | `Union{Nothing,AbstractVector}` | `nothing` | Cluster membership vector required when `cov_type = :cluster`. |
| `max_iter` | `Int` | `200` | Maximum Newton–Raphson iterations. |
| `tol` | `Real` | `default_abstol(T)` | Convergence tolerance for Newton–Raphson optimization. |
| `depvar` | `String` | `"y"` | Dependent variable label displayed in `report`. |
| `intercept` | `Bool` | `true` | Prepend a constant column when calling the `CrossSectionData` method. |
| `omit_category` | `Int` | *(required)* | 1-based category index omitted in `test_hausman_iia`. |
| `conf_level` | `Real` | `0.90` | Nominal confidence level (`DEFAULT_CI_MICRO`) for `marginal_effects`. |

### Rational Inattention Discrete-Choice Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `channel` | `Union{Nothing,Shannon}` | `nothing` | Optional `Shannon` channel specification for `solve_ri_discrete` and `test_ri_iia`. |
| `omega` | `Union{Nothing,Real}` | `nothing` | Marginal shadow cost ``\omega \ge 0`` per information unit (mutually exclusive with `capacity`). |
| `capacity` | `Union{Nothing,Real}` | `nothing` | Mutual-information capacity bound ``\kappa \ge 0`` (mutually exclusive with `omega`). |
| `units` | `Union{Nothing,Symbol}` | `nothing` | Information units (`:bits` or `:nats`; defaults to `:nats` for `omega` and `:bits` for `capacity`). |
| `state_id` | `Union{Nothing,AbstractVector}` | `nothing` | Observed state index (`1:S`) per observation (`nothing` uses unconditional likelihood). |
| `priors` | `Union{Nothing,Symbol,AbstractMatrix}` | `nothing` | Prior probabilities across states: `nothing` (uniform), `:empirical`, or an `S × M` matrix. |
| `base_payoff` | `Union{Nothing,AbstractArray}` | `nothing` | Known `J × S × M` payoff anchor identifying ``\omega`` directly (`normalize = :none`). |
| `normalize` | `Symbol` | `:omega_one` | Scale normalization when `base_payoff === nothing`: `:omega_one` (``\omega = 1``) or `:first_coef` (``\beta_1 = 1``). |
| `cov_type` | `Symbol` | `:hessian` | RI logit covariance estimator: `:hessian`, `:sandwich`, or `:robust`. |

## Stored Results

| Result Type | Key Fields | Accessors and Verbs |
|---|---|---|
| `MultinomialLogitModel{T}` | `y`, `X`, `beta` (`K × (J-1)`), `vcov_mat`, `fitted` (`n × J`), `loglik`, `loglik_null`, `pseudo_r2`, `aic`, `bic`, `varnames`, `categories`, `converged`, `iterations`, `cov_type`, `depvar` | `report`, `coef`, `vcov`, `stderror`, `confint`, `residuals`, `fitted`, `predict`, `loglikelihood`, `aic`, `bic`, `nobs`, `dof`, `marginal_effects`, `test_hausman_iia`, `plot_result` |
| `MultinomialMarginalEffects{T}` | `effects` (`K × J`), `se`, `varnames`, `categories`, `conf_level` | `report`, `confint` |
| `HausmanIIAResult{T}` | `statistic`, `pvalue`, `df`, `omitted_category` | `report`, `pvalue` |
| `RIDiscreteChoiceSolution{T}` | `payoffs`, `prior`, `cond_probs`, `uncond_probs`, `consideration_set`, `kkt_multipliers`, `omega`, `mutual_info_bits`, `mutual_info_nats`, `expected_utility`, `net_welfare`, `converged`, `iterations` | `report` |
| `RIIIADiagnostic{T}` | `base_solution`, `expanded_solution`, `uncond_odds_ratio_shift`, `cond_odds_ratio_max_diff`, `max_iia_violation` | `report` |
| `RILogitModel{T}` | `beta`, `omega`, `vcov_mat`, `solutions`, `loglik`, `loglik_mnl`, `lr_vs_mnl`, `lr_pval`, `aic`, `bic`, `pseudo_r2`, `cov_type`, `varnames`, `converged`, `iterations`, `n_obs` | `report`, `coef`, `coefnames`, `vcov`, `stderror`, `confint`, `fitted`, `predict`, `loglikelihood`, `aic`, `bic`, `r2`, `nobs` |

## Methodology

### Block-Structured Multinomial Newton–Raphson

[`estimate_mlogit`](@ref) evaluates softmax probabilities via the log-sum-exp trick to prevent overflow and maximizes the strictly concave log-likelihood using the analytical block-structured Fisher information matrix ``H_{(j,l)} = \sum_i P_{ij}(\delta_{jl} - P_{il}) x_i x_i'`` [greene2018](@cite). [`test_hausman_iia`](@ref) re-estimates the restricted model on the subset of observations choosing remaining categories and computes the quadratic form ``(\hat{\beta}_R - \hat{\beta}_U)' (\widehat{V}_R - \widehat{V}_U)^+ (\hat{\beta}_R - \hat{\beta}_U)`` [hausman_mcfadden1984](@cite).

### Rational Inattention Fixed-Point Solver

[`solve_ri_discrete`](@ref) collapses exact duplicate payoff rows to preserve symmetry bit-for-bit, runs safeguarded SQUAREM-accelerated Blahut–Arimoto iterations, polishes active options via symmetric simplex Newton steps with KKT revival (re-introducing any pruned option whose multiplier satisfies ``\zeta_j > 1``), and solves capacity-constrained problems by Brent root-finding over ``\omega`` [matejka_mckay2015](@cite), [caplin_dean_leahy2019](@cite). Inside [`estimate_ri_logit`](@ref), first- and second-order `ForwardDiff` dual numbers propagate exact gradients and Hessians through implicit KKT Newton steps per environment. For continuous-state LQG rational inattention and structural `@information` blocks, see [Linear-Quadratic-Gaussian Attention](@ref lqg_rational_inattention).

### Error Diagnostics

- `ArgumentError`: thrown when `size(X, 1) != length(y)`, fewer than ``J = 3`` categories exist in `estimate_mlogit` (or fewer than ``J = 3`` remain after `omit_category` in `test_hausman_iia`), `n <= K(J - 1)`, `cov_type` is unrecognized, `clusters` is missing or mismatched, both `omega` and `capacity` are supplied to `solve_ri_discrete`, or choice/environment indices are out of range in `estimate_ri_logit`.
- `ConvergenceError`: thrown by `estimate_ri_logit` if maximum-likelihood optimization fails to converge to a finite stationary point.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Binary Choice Models](@ref binary_choice), [Ordered Choice Models](@ref ordered_choice), [Panel Binary Choice Models](@ref panel_binary_choice), [Linear-Quadratic-Gaussian Attention](@ref lqg_rational_inattention), [Regression Econometrics API](@ref api_regression).
