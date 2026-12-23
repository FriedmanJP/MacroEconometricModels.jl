# [Sign-Restricted SVAR](@id svar_sign_restrictions)

Sign-restricted and zero-and-sign-restricted structural VARs partially identify structural shocks by constraining the signs and exclusion patterns of impulse responses, structural equation coefficients ``(A_0, A_+)``, elasticities, or variance shares without relying on arbitrary recursive orderings [uhlig2005, rubio_ramirez2010, arias_rubio_ramirez_waggoner2018](@cite). This entry documents Haar-QR sign identification (`identify_sign`), Arias–Rubio-Ramírez–Waggoner importance-weighted zero-and-sign identification (`identify_arias`, `identify_arias_bayesian`), Mountford–Uhlig penalty selection (`identify_uhlig`), and set-identified summaries (`median_target`, `modal_model`, `joint_band`, `sup_t_band`).

## Syntax

```julia
s_set = identify_sign(model, check_func, horizon; max_draws=1000, store_all=false,
                      shock_names=nothing, seed=nothing, rng=Random.default_rng())

rest  = SVARRestrictions(n_vars;
                         zeros=[zero_restriction(v, s; horizon=0),
                                long_run_zero_restriction(v, s),
                                a0_zero_restriction(eq, s)],
                         signs=[sign_restriction(v, s, :positive; horizons=0:2),
                                a0_sign_restriction(eq, s, :positive)])

arias = identify_arias(model, rest, horizon; n_draws=1000, n_rotations=1000,
                       compute_weights=true, normalize_weights=true, setup=nothing,
                       rng=Random.default_rng(), seed=nothing, check_id=true,
                       n_narrative_sims=1000, shock_names=nothing)

b_set = identify_arias_bayesian(post, rest, horizon; data=nothing, n_rotations=100,
                                quantiles=[0.16, 0.5, 0.84], compute_weights=true,
                                rng=Random.default_rng(), seed=nothing,
                                n_narrative_sims=1000)

uhlig = identify_uhlig(model, rest, horizon; shock_names=nothing, n_starts=50,
                       n_refine=10, max_iter_coarse=500, max_iter_fine=2000,
                       tol_coarse=1e-4, tol_fine=1e-8, penalty_weight=100,
                       scale=:diff, seed=nothing, rng=Random.default_rng())

mt    = median_target(s_set)
mm    = modal_model(s_set; bandwidth=nothing)
jb_lo, jb_hi = joint_band(s_set; conf_level=0.68, loss=:absolute)
st_lo, st_hi = sup_t_band(s_set; conf_level=0.68)
```

## Quick Start

Identify a contractionary US monetary policy shock ordered first under the RWZ rank-and-order convention on the quarterly monetary VAR from [mckay_wolf2023](@citet) by requiring a zero contemporaneous impact on the output gap (`ygap`), a rise in the federal funds rate (`ffr`), and a decline in inflation (`infl`) on impact and at horizon 1:

```@example svar_sign_page
using MacroEconometricModels, Random

rng = Xoshiro(20260411)
mp = load_example(:mp_shocks)
us_mp = dropna(mp[:, ["ygap", "infl", "ffr"]])
var_fit = estimate_var(us_mp, 2)
rest_mp = SVARRestrictions(3;
    zeros=[zero_restriction(1, 1; horizon=0)],
    signs=[sign_restriction(3, 1, :positive; horizons=0:1),
           sign_restriction(2, 1, :negative; horizons=0:1)])
arias_res = identify_arias(var_fit, rest_mp, 12;
                           n_draws=80, n_rotations=200,
                           shock_names=["Monetary", "Demand", "Supply"],
                           rng=rng)
report(arias_res)
```

## Model Specification

Given the Cholesky factor ``L = \operatorname{chol}(\hat{\Sigma}_u)`` of a reduced-form VAR, any orthogonal matrix ``Q \in O(n)`` produces an observationally equivalent impact matrix ``B_0 = L Q`` with structural impulse responses ``\Theta_h(Q) = \Phi_h L Q`` and structural equation parameters ``(A_0, A_+) = (L^{-T} Q,\, B A_0)`` in the row convention ``y_t' A_0 = x_t' A_+ + \varepsilon_t'`` [rubio_ramirez2010, arias_rubio_ramirez_waggoner2018](@cite):

```math
Z_j(\Phi, L)\, q_j = 0, \qquad q_j' q_k = \delta_{jk}, \qquad w(Q) \propto \left|\det \frac{\partial f_h(A_0, A_+)}{\partial (B, \Sigma, Q)}\right|^{-1}
```

where:
- ``q_j`` is column ``j`` of ``Q`` drawn uniformly on the unit sphere orthogonal to previous columns ``q_1, \ldots, q_{j-1}`` and the rows of the linear zero-restriction matrix ``Z_j`` stacked from `ZeroRestriction`, `LongRunZeroRestriction`, `A0ZeroRestriction`, and `AplusZeroRestriction`,
- candidate draws passing the linear zero restrictions are filtered against inequality restrictions (`SignRestriction`, `A0SignRestriction`, `AplusSignRestriction`, `ElasticityBound`, `MagnitudeBound`, `FEVDShareRestriction`, `CumulativeRestriction`),
- ``w(Q)`` is the Arias–Rubio-Ramírez–Waggoner importance weight correcting for the nonlinear volume element induced by zero restrictions so draws represent a uniform prior over the identified structural parameter space rather than over the orthogonal factor ``Q``.

Note the distinction between structural-equation and impact-matrix restrictions: `a0_zero_restriction(eq, shock)` constrains entries of ``A_0 = L^{-T} Q``, whereas `zero_restriction(var, shock; horizon=0)` constrains impact responses in ``B_0 = A_0^{-1} = L Q``.

## Empirical Usage

### Pure Sign Restrictions

When no zero restrictions are imposed, `identify_sign` draws uniform Haar rotations via QR decomposition [rubio_ramirez2010](@cite) and retains all admissible draws when `store_all=true`. Because pointwise medians across distinct rotations need not correspond to any single structural model [fry_pagan2011, baumeister_hamilton2015](@cite), `median_target` selects the single admissible draw closest to the pointwise median, `modal_model` locates the highest-density draw [inoue_kilian2013](@cite), and `joint_band` / `sup_t_band` construct simultaneous confidence envelopes across all horizons and variables [inoue_kilian2022, montiel_olea_plagborg_moller2019](@cite):

```@example svar_sign_page
sign_check = ir -> ir[1, 3, 1] > 0 && ir[1, 2, 1] < 0 && ir[1, 1, 1] < 0
s_set = identify_sign(var_fit, sign_check, 12;
                      max_draws=400, store_all=true,
                      shock_names=["Monetary", "Other 1", "Other 2"],
                      rng=rng)
fig_irf = plot_result(s_set)
fig_band = plot_result(s_set; view=:joint)
fig_mt = plot_result(s_set; view=:median_target)
report(s_set)
```

![Sign-restricted structural impulse response bands](../assets/plots/irf_sign.svg)
![Sign-restricted structural impulse response bands (dark)](../assets/plots/irf_sign_dark.svg)

![Set-identified IRF simultaneous bands versus pointwise quantiles](../assets/plots/svar_setid_band.svg)
![Set-identified IRF simultaneous bands versus pointwise quantiles (dark)](../assets/plots/svar_setid_band_dark.svg)

![Fry-Pagan median-target structural model inside the identified set](../assets/plots/svar_median_target.svg)
![Fry-Pagan median-target structural model inside the identified set (dark)](../assets/plots/svar_median_target_dark.svg)

Calling `median_target(s_set)` or `modal_model(s_set)` returns a single coherent draw whose impulse responses respect every cross-equation restriction simultaneously, while `joint_band` and `sup_t_band` are strictly wider than pointwise percentile bands because they control joint coverage over the full horizon profile.

### Bayesian Zero-and-Sign Identification

To propagate both reduced-form parameter uncertainty and set-identification rotation uncertainty jointly, pair `SVARRestrictions` with a `BVARPosterior` inside `identify_arias_bayesian`:

```@example svar_sign_page
bvar_post = estimate_bvar(us_mp, 2; prior=:minnesota, hyperopt=:glp,
                          n_draws=40, rng=rng)
b_arias = identify_arias_bayesian(bvar_post, rest_mp, 12;
                                  n_rotations=80, compute_weights=true, rng=rng)
report(b_arias)
```

Always inspect `ess` and `ess_fraction` reported by `identify_arias` and `identify_arias_bayesian`: a low effective sample size fraction indicates severe importance-weight concentration and signals that `n_draws` should be increased.

### Mountford–Uhlig Penalty Function Identification

Rather than averaging over a set of rotations, `identify_uhlig` selects a single rotation minimizing the asymmetric penalty function of [uhlig2005](@citet) and [mountford_uhlig2009](@citet) over spherical null-space coordinates:

```@example svar_sign_page
rest_uhlig = SVARRestrictions(3;
    signs=[sign_restriction(3, 1, :positive; horizons=0:1),
           sign_restriction(2, 1, :negative; horizons=0:1),
           sign_restriction(1, 1, :negative; horizons=0:1)])
uhlig_res = identify_uhlig(var_fit, rest_uhlig, 12;
                           shock_names=["Monetary", "Other 1", "Other 2"],
                           n_starts=12, n_refine=4, rng=rng)
report(uhlig_res)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `max_draws` | `Int` | `1000` | Candidate Haar rotations evaluated by `identify_sign`. |
| `store_all` | `Bool` | `false` | Return the full `SignIdentifiedSet` instead of the first accepted `(Q, irf)` pair. |
| `n_draws` | `Int` | `1000` | Target accepted draws in `identify_arias`. |
| `n_rotations` | `Int` | `1000` | Rotation attempts per draw in `identify_arias` (`100` per posterior draw in `identify_arias_bayesian`). |
| `compute_weights` | `Bool` | `true` | Compute Arias et al. (2018) importance weights correcting for zero-restriction volume distortion. |
| `normalize_weights` | `Bool` | `true` | Normalize importance weights to sum to unity (`false` retains unnormalized weights for Bayesian pooling). |
| `check_id` | `Bool` | `true` | Verify RWZ rank and order conditions via `check_identification` before drawing rotations. |
| `shock_names` | `Union{Nothing,Vector{String}}` | `nothing` | Optional structural shock labels. |
| `n_starts` | `Int` | `50` | Random spherical starting points in `identify_uhlig`. |
| `n_refine` | `Int` | `10` | Top coarse optima refined to tight tolerance in `identify_uhlig`. |
| `max_iter_coarse` | `Int` | `500` | Coarse-stage optimization iteration cap in `identify_uhlig`. |
| `max_iter_fine` | `Int` | `2000` | Fine-stage optimization iteration cap in `identify_uhlig`. |
| `penalty_weight` | `Real` | `100` | Asymmetric penalty multiplier on sign-restriction violations in `identify_uhlig`. |
| `scale` | `Union{Symbol,AbstractVector}` | `:diff` | Response standardization in `identify_uhlig` (`:diff`, `:residual`, `:none`, or custom vector). |
| `conf_level` | `Real` | `0.68` | Simultaneous band coverage in `joint_band` and `sup_t_band` (`DEFAULT_CI_MACRO`). |
| `loss` | `Symbol` | `:absolute` | Simultaneous HPD loss metric in `joint_band` (`:absolute` or `:quadratic`). |
| `rng` | `AbstractRNG` | `Random.default_rng()` | Random number generator for Haar draws and starts. |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional integer seed for reproducible rotation ensembles. |

## Stored Results

| Result Type | Key Fields | Accessors and Verbs |
|---|---|---|
| `SVARRestrictions` | `zeros`, `signs`, `n_vars`, `n_shocks` | `check_identification`, `identify_arias`, `identify_arias_bayesian`, `identify_uhlig`, `report` |
| `SignIdentifiedSet{T}` | `Q_draws`, `irf_draws`, `n_accepted`, `n_total`, `acceptance_rate`, `variables`, `shocks`, `weights`, `ess`, `ess_fraction`, `restrictions` | `irf_bounds`, `irf_percentiles`, `irf_median`, `median_target`, `modal_model`, `joint_band`, `sup_t_band`, `report`, `plot_result` |
| `AriasSVARResult{T}` | `Q_draws`, `irf_draws`, `weights`, `acceptance_rate`, `restrictions`, `ess`, `ess_fraction`, `varnames`, `shock_names`, `n_degenerate_weights`, `n_narrative_sims`, `elapsed`, `weights_elapsed` | `irf_bounds`, `irf_percentiles`, `irf_mean`, `median_target`, `modal_model`, `joint_band`, `sup_t_band`, `report`, `plot_result` |
| `BayesianSetIdentifiedSVAR{T}` | `Q_draws`, `irf_draws`, `weights`, `ess`, `restrictions`, `varnames`, `n_unidentified`, `n_degenerate_weights`, `irf_quantiles`, `irf_mean`, `acceptance_rates`, `ess_fraction`, `n_narrative_sims` | `irf`, `median_target`, `modal_model`, `joint_band`, `sup_t_band`, `report` |
| `UhligSVARResult{T}` | `Q`, `irf`, `penalty`, `shock_penalties`, `restrictions`, `converged`, `varnames`, `shock_names`, `id_status` | `report` |

## Methodology

### Volume-Element Importance Weighting

When zero restrictions are combined with sign restrictions, drawing ``q_j`` uniformly from the null space of ``Z_j`` induces a non-uniform distribution over the structural parameters ``(A_0, A_+)`` because the zero-restriction Jacobian depends on ``Q``. `identify_arias` computes the exact log volume-element determinant ratio via automatic differentiation of the restriction map and evaluates Kish effective sample size ``\mathrm{ESS} = (\sum_i w_i)^2 / \sum_i w_i^2`` [arias_rubio_ramirez_waggoner2018](@cite). Inside `identify_arias_bayesian`, per-draw calls pass `normalize_weights=false` so raw volume-element weights stay on a common scale across `(B, \Sigma)` draws prior to global normalization.

### Error Diagnostics

- Over-constrained zero restrictions exceeding ``n - j`` independent constraints on shock column ``j`` fail `check_identification` and throw `IdentificationError`.
- Empty identified sets (zero accepted rotations across `max_draws` or `n_rotations`) throw `IdentificationError`.
- Passing non-`SignRestriction` inequality types to `identify_uhlig`, or passing `UhligSVARResult` to set-band routines (`joint_band`, `sup_t_band`), throws `ArgumentError`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Narrative Sign Restrictions](@ref svar_narrative_restrictions), [Zero-Restriction SVAR](@ref svar_zero_restrictions), [Proxy SVAR](@ref svar_proxy), [Bayesian Vector Autoregression](@ref bvar), [Impulse Response Analysis](@ref impulse_responses), [Multivariate Time Series API](@ref api_multivariate).
