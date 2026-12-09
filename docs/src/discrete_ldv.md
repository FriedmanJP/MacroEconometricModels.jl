# [Discrete Choice, Limited Dependent Variables & Count Models](@id discrete_ldv)

Estimates cross-sectional nonlinear microeconometric models across binary response (logit, probit, marginal effects, odds ratios, classification tables), ordered and multinomial choice (ordered logit/probit with Brant tests, multinomial logit with Hausman–McFadden IIA tests), censored, truncated, sample-selection, and count data (Tobit, truncated normal, Heckman two-step/FIML, Poisson QMLE, Negative Binomial 2), and Matějka–McKay rational inattention discrete choice.

## Syntax

```julia
# Binary choice & post-estimation
m_lg = estimate_logit(y, X; cov_type=:ols, varnames=nothing, clusters=nothing,
                      max_iter=100, tol=1e-8, depvar="y")
m_pr = estimate_probit(y, X; cov_type=:ols, varnames=nothing, clusters=nothing,
                       max_iter=100, tol=1e-8, depvar="y")
me   = marginal_effects(m_lg; type=:ame, at=nothing, conf_level=DEFAULT_CI_MICRO)
orr  = odds_ratio(m_lg; conf_level=DEFAULT_CI_MICRO)
ctab = classification_table(m_lg; threshold=0.5)

# Ordered & multinomial choice (no intercept column in X for ordered models)
m_ol = estimate_ologit(y, X; cov_type=:ols, varnames=nothing, clusters=nothing,
                       max_iter=200, tol=1e-8, depvar="y")
m_op = estimate_oprobit(y, X; cov_type=:ols, varnames=nothing, clusters=nothing,
                        max_iter=200, tol=1e-8, depvar="y")
br   = test_brant(m_ol);  gres = generalized_residuals(m_ol);  cuts = thresholds(m_ol)
m_ml = estimate_mlogit(y, X; cov_type=:ols, varnames=nothing, clusters=nothing,
                       max_iter=200, tol=1e-8, depvar="y")
iia  = test_hausman_iia(m_ml; omit_category=2)

# Censored, truncated, sample selection, and count regression
m_tb = estimate_tobit(y, X; lower=0.0, upper=Inf, dist=:normal, varnames=nothing,
                      max_iter=1000, tol=1e-8, depvar="y")
m_tr = estimate_truncreg(y, X; lower=0.0, upper=Inf, varnames=nothing,
                         max_iter=1000, tol=1e-8, depvar="y")
m_hk = estimate_heckman(y, X, d, Z; method=:two_step, outcome_names=nothing,
                        select_names=nothing, max_iter=1000, tol=1e-8, depvar="y")
m_ps = estimate_poisson(y, X; offset=nothing, exposure=nothing, cov_type=:hc0,
                        varnames=nothing, clusters=nothing, max_iter=100, tol=1e-8, depvar="y")
m_nb = estimate_negbin(y, X; offset=nothing, exposure=nothing, varnames=nothing,
                       max_iter=1000, tol=1e-8, depvar="y")
disp = test_dispersion(m_ps);  irr = incidence_rate_ratio(m_ps; conf_level=DEFAULT_CI_MICRO)

# Rational inattention discrete choice (Matejka-McKay 2015; Caplin-Dean-Leahy 2019)
sol  = solve_ri_discrete(U, mu; channel=nothing, omega=nothing, capacity=nothing,
                         units=nothing, tol=1e-12, max_iter=5000)
riia = test_ri_iia(U, mu, new_option_payoffs; channel=nothing, omega=nothing,
                   capacity=nothing, units=nothing, tol=1e-12)
m_ri = estimate_ri_logit(choices, menu_attributes, env_id; state_id=nothing,
                         priors=nothing, base_payoff=nothing, normalize=:omega_one,
                         cov_type=:hessian, varnames=nothing, tol=1e-10, max_iter=400)
```

## Quick Start

```@setup ldv
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(20260502)
mroz = load_example(:mroz)
n_mroz = mroz.N_obs
inlf = mroz[:, "inlf"]
X_bin = hcat(ones(n_mroz), mroz[:, "nwifeinc"], mroz[:, "educ"],
             mroz[:, "exper"], mroz[:, "age"], mroz[:, "kidslt6"])
vn_bin = ["const", "nwifeinc", "educ", "exper", "age", "kidslt6"]
```

Fit binary logit on the Mroz [mroz1987](@cite) labor-force participation dataset and compute average marginal effects and odds ratios:

```@example ldv
m_lgt = estimate_logit(inlf, X_bin; cov_type=:hc1, varnames=vn_bin, depvar="inlf")
me_lgt = marginal_effects(m_lgt)
or_lgt = odds_ratio(m_lgt)
(educ_ame=round(me_lgt.effects[3]; digits=4), kidslt6_or=round(or_lgt.or[6]; digits=3),
 accuracy=round(classification_table(m_lgt)["accuracy"]; digits=3))
```

Estimate a two-step Heckman sample-selection wage equation using `nwifeinc`, `age`, `kidslt6`, and `kidsge6` as exclusion restrictions:

```@example ldv
X_wage = hcat(ones(n_mroz), mroz[:, "educ"], mroz[:, "exper"], mroz[:, "expersq"])
Z_sel  = hcat(ones(n_mroz), mroz[:, "nwifeinc"], mroz[:, "educ"], mroz[:, "exper"],
              mroz[:, "expersq"], mroz[:, "age"], mroz[:, "kidslt6"], mroz[:, "kidsge6"])
m_hk = estimate_heckman(mroz[:, "lwage"], X_wage, inlf, Z_sel; method=:two_step,
                        outcome_names=["const", "educ", "exper", "expersq"],
                        select_names=["const", "nwifeinc", "educ", "exper",
                                      "expersq", "age", "kidslt6", "kidsge6"],
                        depvar="lwage")
(educ_return=round(coef(m_hk)[2]; digits=4), lambda=round(m_hk.lambda; digits=4),
 rho=round(m_hk.rho; digits=4))
```

Solve a Matějka–McKay discrete-choice rational inattention problem with a `Shannon` channel:

```@example ldv
U_dc = [0.6 0.6; 1.0 0.0]
sol_dc = solve_ri_discrete(U_dc, [0.5, 0.5], Shannon(cost=0.3, units=:nats))
(cset=sol_dc.consideration_set, uncond=round.(sol_dc.uncond_probs; digits=4),
 mi_bits=round(sol_dc.mutual_info_bits; digits=4))
```

## Specification & Usage

### Binary Choice: Logit, Probit, Marginal Effects & Classification

For binary outcome ``y_i \in \{0, 1\}``, `estimate_logit` and `estimate_probit` maximize the Bernoulli log-likelihood via iteratively reweighted least squares (Fisher scoring) with link ``F = \Lambda`` (logistic CDF) or ``F = \Phi`` (standard normal CDF) [wooldridge2010](@cite), [cameron_trivedi2005](@cite):

```math
\Pr(y_i = 1 \mid x_i) = F(x_i'\beta), \qquad \operatorname{AME}_j = \frac{1}{n} \sum_{i=1}^{n} f(x_i'\hat{\beta})\,\hat{\beta}_j, \qquad \operatorname{OR}_j = \exp(\hat{\beta}_j),
```

where:
- ``F(\cdot)`` and ``f(\cdot) = F'(\cdot)`` are the link CDF and PDF (logistic ``\Lambda(\eta)(1 - \Lambda(\eta))`` or normal ``\phi(\eta)``),
- binary ``\{0, 1\}`` columns automatically use the exact discrete change ``F(\eta_i \mid x_{ij}=1) - F(\eta_i \mid x_{ij}=0)`` inside `marginal_effects`, while intercept columns return `NaN`,
- standard errors for `marginal_effects` (`:ame`, `:mem`, `:mer`) and `odds_ratio` propagate the full coefficient covariance via the delta method.

```@example ldv
report(m_lgt)
```

```@example ldv
m_prb = estimate_probit(inlf, X_bin; cov_type=:hc1, varnames=vn_bin, depvar="inlf")
me_prb = marginal_effects(m_prb)
(logit_ame_educ=round(me_lgt.effects[3]; digits=4),
 probit_ame_educ=round(me_prb.effects[3]; digits=4),
 pseudo_r2_logit=round(m_lgt.pseudo_r2; digits=4))
```

Although raw logit and probit slope scales differ by roughly ``\pi/\sqrt{3} \approx 1.81``, their average marginal effects on labor-force participation agree closely:

![Binary logit coefficient estimates on Mroz labor-force participation](assets/plots/reg_logit.svg)
![Binary logit coefficient estimates on Mroz labor-force participation (dark)](assets/plots/reg_logit_dark.svg)

![Average marginal effects with delta-method confidence intervals](assets/plots/reg_marginal_effects.svg)
![Average marginal effects with delta-method confidence intervals (dark)](assets/plots/reg_marginal_effects_dark.svg)

![Logit odds-ratio forest plot with log-scale confidence intervals](assets/plots/odds_ratio_forest.svg)
![Logit odds-ratio forest plot with log-scale confidence intervals (dark)](assets/plots/odds_ratio_forest_dark.svg)

### Ordered & Multinomial Choice

For an ordered response ``y_i \in \{1, \dots, J\}`` (`J >= 3`), `estimate_ologit` and `estimate_oprobit` fit the cumulative link model [mccullagh1980](@cite) without an intercept column in `X` (absorbed into strictly ordered cutpoints ``\alpha_1 < \dots < \alpha_{J-1}``). For unordered alternatives, `estimate_mlogit` [mcfadden1974](@cite) normalizes the base category to ``\beta_1 = 0``:

```math
\Pr(y_i \le j \mid x_i) = F(\alpha_j - x_i'\beta), \qquad \Pr(y_i = j \mid x_i) = \frac{\exp(x_i'\beta_j)}{1 + \sum_{m=2}^{J} \exp(x_i'\beta_m)},
```

where:
- ``\alpha_1 < \dots < \alpha_{J-1}`` are the ordered threshold parameters accessed via `thresholds(m)`,
- ``\beta \in \mathbb{R}^{K}`` are common parallel-regression slopes in ordered models (tested by `test_brant` [brant1990](@cite); score residuals are returned by `generalized_residuals` [chesher_irish1987](@cite), [gourieroux_etal1987](@cite)),
- ``\beta_j \in \mathbb{R}^{K}`` (``j = 2, \dots, J``) are alternative-specific parameter vectors in multinomial logit, whose Independence of Irrelevant Alternatives (IIA) restriction is tested by `test_hausman_iia` [hausman_mcfadden1984](@cite).

Note that conditional fixed-effects logit for longitudinal data is provided via [`estimate_panel_logit`](@ref panel_models) with `model = :fe` on [Panel Regression Models](@ref panel_models).

```@example ldv
supply = [h == 0 ? 1 : h < 1000 ? 2 : h < 2000 ? 3 : 4 for h in mroz[:, "hours"]]
X_ord = hcat(mroz[:, "nwifeinc"], mroz[:, "educ"], mroz[:, "exper"], mroz[:, "kidslt6"])
m_ol = estimate_ologit(supply, X_ord; varnames=["nwifeinc", "educ", "exper", "kidslt6"])
br = test_brant(m_ol)
m_ml = estimate_mlogit(supply, hcat(ones(n_mroz), X_ord);
                       varnames=["const", "nwifeinc", "educ", "exper", "kidslt6"])
iia = test_hausman_iia(m_ml; omit_category=2)
(cutpoints=round.(thresholds(m_ol); digits=3), brant_p=round(br.pvalue; digits=4),
 iia_stat=round(iia.statistic; digits=3), iia_p=round(iia.pvalue; digits=4))
```

```@example ldv
report(m_ol)
```

Each non-zero marginal effect matrix sums to zero across outcome categories for every covariate. The Brant test evaluates whether parallel slopes across labor-supply brackets hold, while the Hausman–McFadden test checks whether omitting an intermediate bracket alters the remaining relative log-odds:

![Ordered logit slope and cutpoint estimates](assets/plots/ordered_coef.svg)
![Ordered logit slope and cutpoint estimates (dark)](assets/plots/ordered_coef_dark.svg)

![Multinomial logit alternative-specific coefficient estimates](assets/plots/mlogit_coef.svg)
![Multinomial logit alternative-specific coefficient estimates (dark)](assets/plots/mlogit_coef_dark.svg)

### Censored, Truncated, Selection & Count Models

Type-I Tobit [tobin1958](@cite) models a censored latent variable ``y_i^* = x_i'\beta + \varepsilon_i`` observed as ``\min(\max(y_i^*, L), U)``, whereas `estimate_truncreg` [hausman_wise1977](@cite) conditions on strict sample truncation ``L < y_i^* < U``. Heckman's incidental-truncation model [heckman1979](@cite) observes ``y_i`` only when ``d_i = \mathbf{1}\{z_i'\gamma + v_i > 0\} = 1``. Count models fit log-link conditional means ``\mu_i = \exp(x_i'\beta + o_i)`` via Poisson QMLE (`estimate_poisson` [gourieroux_monfort_trognon1984](@cite)) or Negative Binomial 2 (`estimate_negbin` [cameron_trivedi1986](@cite), [cameron_trivedi2013](@cite)):

```math
\mathbb{E}[y_i \mid x_i, d_i = 1] = x_i'\beta + \rho\sigma\,\lambda(z_i'\gamma), \qquad \mathbb{E}[y_i \mid x_i] = \mu_i = \exp(x_i'\beta + o_i), \qquad \operatorname{Var}(y_i \mid x_i) = \mu_i + \alpha \mu_i^2,
```

where:
- ``\lambda(a) = \phi(a)/\Phi(a)`` is the inverse Mills ratio with selection-error correlation ``\rho = \operatorname{Corr}(\varepsilon_i, v_i)`` and outcome scale ``\sigma``,
- ``o_i`` is an optional `offset` (or ``\ln(\texttt{exposure}_i)``) entering the count linear predictor with coefficient 1,
- ``\alpha \ge 0`` is the NB2 overdispersion parameter tested from a Poisson fit by `test_dispersion` [cameron_trivedi1990](@cite) (overdispersion is handled directly by `estimate_negbin` or QMLE sandwich standard errors on `estimate_poisson`).

```@example ldv
report(m_hk)
```

```@example ldv
d_tb = dgp_cross_section(rng; kind=:tobit, beta=[0.4, 1.2, -0.8], N=240, censor=0.0)
m_tb = estimate_tobit(d_tb.y, d_tb.X; lower=0.0, varnames=["const", "x1", "x2"])
me_tb_u = marginal_effects(m_tb; target=:unconditional)
me_tb_c = marginal_effects(m_tb; target=:conditional)
d_nb = dgp_cross_section(rng; kind=:nb, beta=[0.5, 0.7], N=260, dispersion=1.5)
m_ps = estimate_poisson(d_nb.y, d_nb.X; varnames=["const", "x1"])
disp = test_dispersion(m_ps)
m_nb = estimate_negbin(d_nb.y, d_nb.X; varnames=["const", "x1"])
(tobit_ame_uncond=round(me_tb_u.effects[2]; digits=3),
 tobit_ame_cond=round(me_tb_c.effects[2]; digits=3),
 disp_nb2_p=round(disp.nb2.p_value; digits=4),
 nb_alpha=round(m_nb.alpha; digits=3),
 irr_x1=round(incidence_rate_ratio(m_nb).or[2]; digits=3))
```

The McDonald–Moffitt decomposition [mcdonald_moffitt1980](@cite) splits the unconditional Tobit marginal effect into intensive-margin (`:conditional`) and extensive-margin (`:probability`) components, while the Cameron–Trivedi dispersion test flags overdispersion and selects Negative Binomial 2 over equidispersed Poisson.

### Rational Inattention Discrete Choice (Matějka–McKay)

Under Shannon mutual-information costs ``\omega > 0`` (or capacity ``\kappa``) over a ``J \times S`` state-contingent payoff matrix ``U`` and prior ``\mu \in \Delta^{S-1}``, Matějka & McKay [matejka_mckay2015](@cite) and Caplin, Dean & Leahy [caplin_dean_leahy2019](@cite) show that optimal state-dependent choice probabilities follow a generalized multinomial logit weighted by endogenous unconditional choice probabilities ``P(j)``, with an endogenous consideration set ``\mathcal{C} = \{j : P(j) > 0\}`` certified by the Karush–Kuhn–Tucker multipliers ``\zeta_j``:

```math
P(j \mid s) = \frac{P(j)\,\exp(U_{js}/\omega)}{\sum_{k=1}^{J} P(k)\,\exp(U_{ks}/\omega)}, \qquad \zeta_j = \sum_{s=1}^{S} \mu_s\,\frac{\exp(U_{js}/\omega)}{\sum_{k=1}^{J} P(k)\,\exp(U_{ks}/\omega)} \le 1,
```

where:
- ``P(j) = \sum_{s=1}^{S} \mu_s P(j \mid s)`` is the unconditional probability of choosing alternative ``j \in \{1, \dots, J\}``,
- ``\zeta_j = 1`` for every active alternative ``j \in \mathcal{C}`` and ``\zeta_j \le 1`` for pruned alternatives with ``P(j) = 0``,
- ``\omega \ge 0`` is the marginal cost per nat of mutual information ``\mathcal{I} = \sum_{s,j} \mu_s P(j \mid s) \ln(P(j \mid s)/P(j))``.

Because unconditional weights ``P(j)`` adjust endogenously with the menu and prior, RI discrete choice violates IIA (classic Red-Bus / Blue-Bus menu expansion, diagnosed by `test_ri_iia`). Across ``M`` choice environments, `estimate_ri_logit` estimates preference weights ``\beta`` and attention cost ``\omega`` by maximum likelihood via implicit differentiation through `solve_ri_discrete`, reporting a likelihood-ratio benchmark against fixed-intercept McFadden multinomial logit:

```@example ldv
iia_ri = test_ri_iia(U_dc, [0.5, 0.5], U_dc[2, :]; omega=0.3)
M_ri, J_ri, S_ri, K_ri, N_ri = 3, 2, 2, 1, 120
menu_ri = randn(rng, J_ri, S_ri, K_ri, M_ri)
base_ri = 0.5 .* randn(rng, J_ri, S_ri, M_ri)
mu_ri = fill(1.0 / S_ri, S_ri)
sols_ri = [solve_ri_discrete(base_ri[:, :, m] .+ 0.9 .* menu_ri[:, :, 1, m], mu_ri; omega=0.6)
           for m in 1:M_ri]
ch_ri = Vector{Int}(undef, N_ri); env_ri = Vector{Int}(undef, N_ri); st_ri = Vector{Int}(undef, N_ri)
for i in 1:N_ri
    m = rand(rng, 1:M_ri); s = rand(rng, 1:S_ri)
    env_ri[i] = m; st_ri[i] = s
    p = sols_ri[m].cond_probs[:, s]
    ch_ri[i] = rand(rng) <= p[1] ? 1 : 2
end
m_ri = estimate_ri_logit(ch_ri, menu_ri, env_ri; state_id=st_ri, base_payoff=base_ri,
                         varnames=["attr"])
report(m_ri)
```

```@example ldv
(max_iia_violation=round(iia_ri.max_iia_violation; digits=3),
 base_cset=iia_ri.base_solution.consideration_set,
 exp_cset=iia_ri.expanded_solution.consideration_set)
```

Duplicating the risky alternative splits its share symmetrically while leaving the safe alternative's unconditional share unchanged—breaking IIA sharply (`max_iia_violation > 0`)—and `estimate_ri_logit` recovers both preference and attention-cost parameters with an explicit likelihood-ratio test against standard multinomial logit. For continuous-state LQG rational inattention, dynamic transitions, and structural `@information` blocks, see [Rational Inattention & Information Frictions](@ref rational_inattention).

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `cov_type` | `Symbol` | `:ols` | Covariance estimator: `:ols`, `:hc0`–`:hc3`, `:cluster` (binary); `:ols`, `:hc0`, `:hc1`, `:cluster` (ordered/mlogit); `:hc0` (default), `:mle`, `:hc1`–`:hc3`, `:cluster` (`estimate_poisson`); `:hessian` (default), `:sandwich`, `:robust` (`estimate_ri_logit`). |
| `clusters` | `Union{Nothing,AbstractVector}` | `nothing` | Cluster assignments required when `cov_type = :cluster`. |
| `type` | `Symbol` | `:ame` | Marginal-effects evaluation rule on `LogitModel` / `ProbitModel` / `TobitModel`: `:ame`, `:mem`, or `:mer`. |
| `target` | `Symbol` | `:unconditional` | McDonald–Moffitt target on `marginal_effects(::TobitModel)`: `:unconditional`, `:conditional`, or `:probability`. |
| `at` | `Union{Nothing,Dict}` | `nothing` | Representative evaluation overrides when `type = :mer`. |
| `conf_level` | `Real` | `0.90` | Nominal confidence level (`DEFAULT_CI_MICRO`) for `marginal_effects`, `odds_ratio`, and `incidence_rate_ratio`. |
| `threshold` | `Real` | `0.5` | Classification cutoff on `classification_table`. |
| `omit_category` | `Int` | *(required)* | 1-based category index omitted in `test_hausman_iia`. |
| `lower` / `upper` | `Real` | `0.0` / `Inf` | Censoring (`estimate_tobit`) or strict truncation (`estimate_truncreg`) bounds. |
| `dist` | `Symbol` | `:normal` | Latent error distribution on `estimate_tobit` (`:normal`, `:logistic`, or `:extreme_value`). |
| `method` | `Symbol` | `:two_step` | Heckman estimator: `:two_step` (Heckit with Greene SEs) or `:mle` (bivariate-normal FIML). |
| `offset` / `exposure` | `Union{Nothing,AbstractVector}` | `nothing` | Additive log-link offset or positive exposure (`offset = log.(exposure)`) on count models. |
| `channel` | `Union{Nothing,Shannon}` | `nothing` | Direct `Shannon` channel specification for `solve_ri_discrete` and `test_ri_iia`. |
| `omega` / `capacity` | `Union{Nothing,Real}` | `nothing` | Mutually exclusive marginal shadow cost ``\omega \ge 0`` or capacity bound ``\kappa \ge 0`` (`0.0` and `Inf` allowed). |
| `units` | `Union{Nothing,Symbol}` | `nothing` | Information units (`:bits` or `:nats`; defaults to `:nats` for `omega` and `:bits` for `capacity`). |
| `state_id` / `priors` | `Union{Nothing,Vector,Symbol,Matrix}` | `nothing` | Observed state indices (`1:S`) and prior specification (`nothing` uniform, `:empirical`, or `S × M` matrix) on `estimate_ri_logit`. |
| `base_payoff` / `normalize` | `Array{<:Real,3}` / `Symbol` | `nothing` / `:omega_one` | Known payoff anchor identifying ``\omega`` (`normalize = :none`); otherwise `:omega_one` (default) or `:first_coef`. |

## Stored Results

| Result Type | Key Fields | Accessors / Verbs |
|---|---|---|
| `LogitModel{T}` / `ProbitModel{T}` | `beta`, `vcov_mat`, `residuals` (deviance), `fitted`, `loglik`, `loglik_null`, `pseudo_r2`, `aic`, `bic`, `converged`, `iterations`, `cov_type` | `report`, `coef`, `vcov`, `stderror`, `confint`, `residuals`, `predict`, `loglikelihood`, `aic`, `bic`, `nobs`, `marginal_effects`, `odds_ratio` (logit), `classification_table` |
| `MarginalEffects{T}` / `OddsRatio{T}` | `effects`, `se`, `z_stat`, `p_values`, `ci_lower`, `ci_upper`, `type` / `or`, `se`, `ci_lower`, `ci_upper`, `ratio_label` | `report`, `confint` |
| `OrderedLogitModel{T}` / `OrderedProbitModel{T}` | `beta`, `cutpoints`, `vcov_mat`, `fitted` (`n × J`), `loglik`, `loglik_null`, `pseudo_r2`, `categories`, `converged` | `report`, `coef`, `thresholds`, `vcov`, `stderror`, `confint`, `residuals`, `generalized_residuals`, `predict`, `marginal_effects`, `test_brant` (ologit) |
| `MultinomialLogitModel{T}` / `MultinomialMarginalEffects{T}` | `beta` (`K × (J-1)`), `vcov_mat`, `fitted` (`n × J`), `loglik`, `pseudo_r2`, `categories` / `effects` (`K × J`), `se` | `report`, `coef`, `vcov`, `stderror`, `confint`, `residuals`, `predict`, `marginal_effects`, `test_hausman_iia` |
| `TobitModel{T}` / `TruncRegModel{T}` | `beta`, `sigma`, `vcov_mat`, `sigma_se`, `residuals`, `fitted`, `lower`, `upper`, `n_censored_left`, `n_censored_right` (`n_truncated`), `dist`, `loglik` | `report`, `coef`, `vcov`, `stderror`, `confint`, `residuals`, `predict`, `loglikelihood`, `aic`, `bic`, `marginal_effects` (Tobit) |
| `HeckmanModel{T}` | `beta`, `vcov_beta`, `gamma`, `vcov_gamma`, `rho`, `sigma`, `lambda`, `rho_se`, `sigma_se`, `lambda_se`, `mills`, `method`, `n_selected`, `n_total` | `report`, `coef`, `vcov`, `stderror`, `confint`, `residuals`, `predict`, `loglikelihood`, `aic`, `bic`, `nobs` |
| `PoissonModel{T}` / `NegBinModel{T}` / `DispersionTest{T}` | `beta`, `alpha`, `alpha_se` (NB2), `vcov_mat`, `residuals`, `fitted`, `offset`, `deviance`, `null_deviance`, `pseudo_r2` / `nb2`, `nb1` | `report`, `coef`, `vcov`, `stderror`, `confint`, `residuals`, `predict`, `deviance`, `r2`, `marginal_effects`, `incidence_rate_ratio`, `test_dispersion`, `pvalue` |
| `RIDiscreteChoiceSolution{T}` / `RIIIADiagnostic{T}` / `RILogitModel{T}` | `cond_probs`, `uncond_probs`, `consideration_set`, `kkt_multipliers`, `omega`, `mutual_info_bits`, `net_welfare` / `max_iia_violation` / `beta`, `omega`, `solutions`, `loglik_mnl`, `lr_vs_mnl`, `lr_pval` | `report`, `coef`, `coefnames`, `vcov`, `stderror`, `confint`, `fitted`, `predict`, `loglikelihood`, `aic`, `bic`, `r2`, `nobs` |

## Methods & Formulas

- **Binary, ordered & multinomial optimization**: Binary logit and probit use IRLS (Fisher scoring) with heuristic complete/quasi-complete separation detection and score-residual sandwich covariance (exact probit score ``\phi(\eta_i)(y_i - \mu_i)/(\mu_i(1-\mu_i))``). Ordered models optimize via Newton–Raphson on the exact analytic observed-information Hessian (not BHHH); multinomial logit uses log-sum-exp softmax with analytical block-structured Fisher information.
- **Censored, selection & count numerics**: Normal Tobit maximizes the globally concave Olsen [olsen1978](@cite) reparameterization ``(\delta, \log \gamma) = (\beta/\sigma, -\log\sigma)`` via L-BFGS and forward-mode AD, transforming observed information back to ``(\beta, \sigma)`` by the delta method. Heckman `:two_step` uses tail-stable ``\exp(\log\phi - \log\Phi)`` inverse Mills ratios and Greene's generated-regressor covariance correction [greene2018](@cite); `:mle` warm-starts bivariate-normal BFGS in ``(\gamma, \beta, \log\sigma, \operatorname{atanh}\rho)``. `estimate_poisson` defaults to `:hc0` GMT pseudo-ML sandwich errors; `estimate_negbin` optimizes ``(\beta, \log\alpha)`` jointly from Poisson and Cameron–Trivedi moment starting values [lawless1987](@cite).
- **RI discrete-choice fixed point & implicit differentiation**: `solve_ri_discrete` collapses exact duplicate payoff rows to preserve symmetry bit-for-bit, runs safeguarded SQUAREM-accelerated Blahut–Arimoto iterations followed by active-set symmetric simplex Newton with KKT revival (``\zeta_j > 1``), and brackets capacity targets via Brent's root-finder. `estimate_ri_logit` propagates exact 1st- and 2nd-order `ForwardDiff` duals through 6 implicit KKT Newton steps per environment; optimization failure throws `ConvergenceError` and invalid arguments or non-binary/non-integer responses throw `ArgumentError`.

## References

- Brant (1990): [brant1990](@cite)
- Cameron & Trivedi (1986): [cameron_trivedi1986](@cite)
- Cameron & Trivedi (1990): [cameron_trivedi1990](@cite)
- Cameron & Trivedi (2005): [cameron_trivedi2005](@cite)
- Cameron & Trivedi (2013): [cameron_trivedi2013](@cite)
- Caplin, Dean & Leahy (2019): [caplin_dean_leahy2019](@cite)
- Chesher & Irish (1987): [chesher_irish1987](@cite)
- Gourieroux, Monfort, Renault & Trognon (1987): [gourieroux_etal1987](@cite)
- Gourieroux, Monfort & Trognon (1984): [gourieroux_monfort_trognon1984](@cite)
- Greene (2018): [greene2018](@cite)
- Hausman & McFadden (1984): [hausman_mcfadden1984](@cite)
- Hausman & Wise (1977): [hausman_wise1977](@cite)
- Heckman (1979): [heckman1979](@cite)
- Lawless (1987): [lawless1987](@cite)
- Matějka & McKay (2015): [matejka_mckay2015](@cite)
- McCullagh (1980): [mccullagh1980](@cite)
- McDonald & Moffitt (1980): [mcdonald_moffitt1980](@cite)
- McFadden (1974): [mcfadden1974](@cite)
- Mroz (1987): [mroz1987](@cite)
- Olsen (1978): [olsen1978](@cite)
- Tobin (1958): [tobin1958](@cite)
- Wooldridge (2010): [wooldridge2010](@cite)

**See also:** [Linear, IV, Quantile, Penalized & System Regression](@ref linear_iv_systems), [Panel Regression Models](@ref panel_models), [Rational Inattention & Information Frictions](@ref rational_inattention), [Specification & Residual Diagnostics](@ref specification_diagnostics), [API Reference](@ref api_page).
