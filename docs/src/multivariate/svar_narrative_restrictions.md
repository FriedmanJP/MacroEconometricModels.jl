# [Narrative Sign Restrictions](@id svar_narrative_restrictions)

Narrative sign restrictions sharpen set-identified SVARs by incorporating historical knowledge about the sign or dominance of structural shocks during landmark policy episodes [antolin_diaz_rubio_ramirez2018](@cite), while prior-robust Bayesian inference removes sensitivity to the Haar rotation prior over the identified set [gafarov_meier_montiel_olea2018, giacomini_kitagawa2021](@cite). This entry documents narrative shock and historical-contribution restrictions (`narrative_shock_restriction`, `narrative_contribution_restriction`, `identify_narrative`), exact identified-set envelopes (`identified_set_bounds`), and Giacomini–Kitagawa robust Bayesian credible intervals (`identify_robust_bayes`).

## Syntax

```julia
ns_r = narrative_shock_restriction(shock, dates, sign)
nc_r = narrative_contribution_restriction(variable, shock, window;
                                          kind=:most_important)

rest = SVARRestrictions(n_vars; zeros=[...], signs=[..., ns_r, nc_r])

n_set = identify_narrative(model, rest, horizon; n_draws=1000, n_rotations=1000,
                           compute_weights=true, normalize_weights=true,
                           n_narrative_sims=1000, rng=Random.default_rng(),
                           seed=nothing, shock_names=nothing)
n_set = identify_narrative(model, sign_check, narrative_check, horizon;
                           max_draws=1000, store_all=false, shock_names=nothing,
                           seed=nothing, rng=Random.default_rng())

lb, ub = identified_set_bounds(model, rest, horizon; solver=:draws, n_draws=1000,
                               rng=Random.default_rng(), seed=nothing,
                               n_starts=4, n_rotations=200, threaded=true)

rb     = identify_robust_bayes(post, rest, horizon; shock_names=nothing,
                               conf_level=0.68, solver=:optimize, n_draws=200,
                               n_rotations=100, rng=Random.default_rng(),
                               seed=nothing, data=nothing)
```

## Quick Start

Combine impact sign restrictions on the quarterly US monetary VAR (1969Q1–2015Q3) from [mckay_wolf2023](@citet) with the [antolin_diaz_rubio_ramirez2018](@citet) narrative restriction that the Volcker disinflation quarter (1979Q4, effective observation `t = 42` after two lags) experienced a positive contractionary monetary shock:

```@example svar_narr_page
using MacroEconometricModels, Random

rng = Xoshiro(20260412)
mp = load_example(:mp_shocks)
us_mp = dropna(mp[:, ["ygap", "infl", "ffr"]])
var_fit = estimate_var(us_mp, 2)
rest_narr = SVARRestrictions(3;
    signs=[
        sign_restriction(3, 1, :positive; horizons=0:1),
        sign_restriction(2, 1, :negative; horizons=0:1),
        sign_restriction(1, 1, :negative; horizons=0:1),
        narrative_shock_restriction(1, [42], :positive),
    ])
narr_res = identify_narrative(var_fit, rest_narr, 12;
                              n_draws=60, n_rotations=300,
                              n_narrative_sims=200,
                              shock_names=["Monetary", "Other 1", "Other 2"],
                              rng=rng)
report(narr_res)
```

## Model Specification

Given a candidate orthogonal rotation ``Q \in O(n)``, recovered structural shocks ``\hat{\varepsilon}_t(Q) = Q' L^{-1} \hat{u}_t`` and historical shock contributions ``H_{i,j,w}(Q)`` over an event window ``w`` must satisfy both traditional sign restrictions and narrative event constraints [antolin_diaz_rubio_ramirez2018](@cite):

```math
s_j \hat{\varepsilon}_{j,t}(Q) > 0 \;\; (t \in \mathcal{D}), \qquad \left|H_{i,j,w}(Q)\right| > \max_{k \neq j} \left|H_{i,k,w}(Q)\right|, \qquad w_{\mathrm{ADRR}}(Q) = \frac{w_{\mathrm{zero}}(Q)}{\hat{\omega}(B, \Sigma, Q)}
```

where:
- ``\mathcal{D}`` is the set of effective sample indices in `narrative_shock_restriction` where shock ``j`` has known sign ``s_j \in \{+1, -1\}``,
- ``H_{i,j,w}(Q)`` is the cumulative historical contribution of shock ``j`` to variable ``i`` over `window` ``w`` in `narrative_contribution_restriction`, tested under Type A (`:most_important`), Type B (`:overwhelming`, exceeding ``\sum_{k \neq j} |H_{i,k,w}|``), or `:least_important`,
- ``\hat{\omega}(B, \Sigma, Q)`` is the Monte Carlo probability that independent standard normal shocks satisfy the narrative inequalities, whose inverse reweights accepted draws to preserve the exact likelihood conditional on narrative information.

Because uniform Haar draws over ``Q`` still induce an implicit prior inside the identified set, [giacomini_kitagawa2021](@citet) characterize the exact identified set ``\mathrm{IS}_h(B, \Sigma)`` across the entire class of conditionally admissible rotation priors:

```math
\mathrm{IS}_h(B, \Sigma) = \left[\ell_h(B, \Sigma),\, u_h(B, \Sigma)\right], \qquad \kappa = 1 - \frac{|C_{\mathrm{single}}|}{|C_{\mathrm{robust}}|} \in [0, 1]
```

where:
- ``\ell_h(B, \Sigma)`` and ``u_h(B, \Sigma)`` are the minimum and maximum attainable impulse response values over all rotations ``Q`` satisfying `restrictions` at reduced-form draw ``(B, \Sigma)``,
- ``C_{\mathrm{robust}}`` is the smallest credible interval achieving posterior probability `conf_level` of containing the entire identified set ``[\ell_h, u_h]``,
- ``\kappa`` (`informativeness`) measures the fraction of interval narrowing driven purely by the single Haar rotation prior rather than by the data and identifying restrictions.

## Empirical Usage

### Historical Contribution Narrative Restrictions

In addition to constraining the sign of the structural shock itself, `narrative_contribution_restriction` enforces that a specific shock was the primary historical driver of a target variable during a major episode (for example, that the monetary policy shock was the most important contributor to the federal funds rate surge during 1979Q4–1980Q1, effective indices `42:43`):

```@example svar_narr_page
rest_contrib = SVARRestrictions(3;
    signs=[
        sign_restriction(3, 1, :positive; horizons=0:1),
        sign_restriction(2, 1, :negative; horizons=0:1),
        narrative_shock_restriction(1, [42], :positive),
        narrative_contribution_restriction(3, 1, 42:43; kind=:most_important),
    ])
contrib_res = identify_narrative(var_fit, rest_contrib, 12;
                                 n_draws=50, n_rotations=400,
                                 n_narrative_sims=200,
                                 shock_names=["Monetary", "Other 1", "Other 2"],
                                 rng=rng)
report(contrib_res)
```

Notice how `report(contrib_res)` displays both the acceptance rate and the ADRR-weighted effective sample size (`ess` and `ess_fraction`), making immediately visible how strongly the narrative event narrows the admissible set of rotations.

### Giacomini–Kitagawa Prior-Robust Bayes

To test whether sign-restricted impulse response bands depend heavily on the uninformative Haar rotation prior, run `identify_robust_bayes` on a bivariate Bayesian VAR (`["infl", "ffr"]`) where `solver=:optimize` computes exact closed-form trigonometric identified-set extrema at each posterior draw [gafarov_meier_montiel_olea2018, giacomini_kitagawa2021](@cite):

```@example svar_narr_page
us_2 = dropna(mp[:, ["infl", "ffr"]])
post_2 = estimate_bvar(us_2, 2; prior=:minnesota, hyperopt=:glp,
                       n_draws=40, rng=rng)
rest_2 = SVARRestrictions(2;
    signs=[sign_restriction(2, 1, :positive; horizons=0:1),
           sign_restriction(1, 1, :negative; horizons=0:1)])
rb_res = identify_robust_bayes(post_2, rest_2, 8;
                               shock_names=["Monetary", "NonMonetary"],
                               conf_level=0.68, solver=:optimize,
                               n_rotations=60, rng=rng)
fig = plot_result(rb_res; var_labels=["infl", "ffr"],
                  shock_labels=["Monetary", "NonMonetary"])
report(rb_res)
```

![Giacomini-Kitagawa robust Bayes bounds versus single-prior Haar bands](../assets/plots/svar_robust_bayes.svg)
![Giacomini-Kitagawa robust Bayes bounds versus single-prior Haar bands (dark)](../assets/plots/svar_robust_bayes_dark.svg)

A large `informativeness` value ``\kappa`` indicates that standard Haar-prior intervals are substantially narrower than the robust Bayes bounds `robust_lower` and `robust_upper`, warning that substantive conclusions hinge on the rotation prior unless sharpened by additional narrative or zero restrictions.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `kind` | `Symbol` | `:most_important` | Contribution dominance rule in `narrative_contribution_restriction` (`:most_important`, `:overwhelming`, or `:least_important`). |
| `n_draws` | `Int` | `1000` | Accepted draw target in `identify_narrative` and `identified_set_bounds` (`200` in `identify_robust_bayes`). |
| `n_rotations` | `Int` | `1000` | Maximum rotation attempts per draw in `identify_narrative` (`200` in `identified_set_bounds`, `100` in `identify_robust_bayes`). |
| `compute_weights` | `Bool` | `true` | Apply ADRR ``1/\hat{\omega}`` and zero-restriction volume importance weights. |
| `normalize_weights` | `Bool` | `true` | Normalize importance weights to sum to one. |
| `n_narrative_sims` | `Int` | `1000` | Monte Carlo draws used to estimate the narrative selection probability ``\hat{\omega}``. |
| `solver` | `Symbol` | `:optimize` | Set-bound solver in `identify_robust_bayes` (`:optimize` exact/spherical optimization or `:draws` envelope; defaults to `:draws` in `identified_set_bounds`). |
| `conf_level` | `Real` | `0.68` | Credible set probability in `identify_robust_bayes` (`DEFAULT_CI_MACRO`). |
| `n_starts` | `Int` | `4` | Multi-start restarts for spherical optimization when ``n \ge 3`` in `identified_set_bounds`. |
| `threaded` | `Bool` | `true` | Parallelize across horizons and variables inside `identified_set_bounds`. |
| `shock_names` | `Union{Nothing,Vector{String}}` | `nothing` | Optional structural shock labels. |
| `rng` | `AbstractRNG` | `Random.default_rng()` | Random number generator for rotations and narrative simulations. |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional integer seed for reproducible results. |

## Stored Results

| Result Type | Key Fields | Accessors and Verbs |
|---|---|---|
| `AriasSVARResult{T}` | `Q_draws`, `irf_draws`, `weights`, `acceptance_rate`, `restrictions`, `ess`, `ess_fraction`, `varnames`, `shock_names`, `n_degenerate_weights`, `n_narrative_sims`, `elapsed`, `weights_elapsed` | `irf_bounds`, `irf_percentiles`, `irf_mean`, `median_target`, `modal_model`, `joint_band`, `sup_t_band`, `report`, `plot_result` |
| `RobustBayesResult{T}` | `lower`, `upper`, `robust_lower`, `robust_upper`, `single_prior_lower`, `single_prior_upper`, `informativeness`, `empty_set_prob`, `level`, `varnames`, `shock_names` | `report`, `plot_result` |

## Methodology

### Narrative Importance Weighting

Without importance weighting, rejecting rotations that fail a narrative inequality tilts the posterior toward reduced-form parameters where the event is ex ante more probable. Dividing by ``\hat{\omega}(B, \Sigma, Q)`` simulated over `n_narrative_sims` standard normal draws restores the exact posterior conditional on the narrative event [antolin_diaz_rubio_ramirez2018](@cite). For Giacomini–Kitagawa inference, `identified_set_bounds(...; solver=:optimize)` enumerates feasible trigonometric arcs analytically for ``n = 2`` linear systems [gafarov_meier_montiel_olea2018](@cite) and optimizes over null-space hyperspherical coordinates with multi-start restarts for ``n \ge 3`` [giacomini_kitagawa2021](@cite), while recording the posterior probability of an empty identified set in `empty_set_prob`.

### Error Diagnostics

- Empty narrative `dates` or `window`, indices outside `1:effective_nobs(model)`, or unknown `kind` or `sign` tokens throw `ArgumentError`.
- Narrative restrictions that are incompatible with the fitted VAR residuals (zero accepted rotations) throw `IdentificationError`.
- Passing `conf_level` outside ``(0, 1)`` or unknown `solver` symbols to `identify_robust_bayes` throws `ArgumentError`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Sign-Restricted SVAR](@ref svar_sign_restrictions), [Historical Shock Decomposition](@ref historical_decomposition), [Bayesian Vector Autoregression](@ref bvar), [Impulse Response Analysis](@ref impulse_responses), [Multivariate Time Series API](@ref api_multivariate).
