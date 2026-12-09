# [Structural VAR Identification](@id svar_identification)

Structural vector autoregressions (SVARs) recover economically interpretable structural shocks ``\varepsilon_t`` from reduced-form VAR residuals ``u_t = B_0 \varepsilon_t`` by imposing identifying restrictions on the contemporaneous impact matrix ``B_0 = L Q``, structural equation matrices ``(A_0, A_+)``, long-run multipliers ``C(1) B_0``, forecast-error variance shares, or external instruments [sims1980, kilian_lutkepohl2017](@cite). This page covers recursive Cholesky, Blanchard–Quah long-run, Amisano–Giannini AB-model ML, Uhlig/Arias zero-and-sign and narrative set identification, Fry–Pagan and Inoue–Kilian set summaries, Giacomini–Kitagawa prior-robust Bayes, time- and frequency-domain max-share, and proxy SVARs. For non-Gaussian, heteroskedastic, and non-fundamental SVARMA identification see [Non-Gaussian, Heteroskedastic & SVARMA Identification](@ref statistical_identification); for IRF, FEVD, and historical decomposition workflows see [Innovation Accounting](@ref innovation_accounting).

## Syntax

```julia
# Cholesky, Blanchard-Quah long-run, and Amisano-Giannini AB-model ML
Q_chol = identify_cholesky(model)
L_chol = cholesky_factor(model)
Q_lr   = identify_long_run(model)
pat    = ab_model_pattern(A_pat, B_pat; long_run=nothing)   # or recursive_pattern(n), a_model_pattern, b_model_pattern, blanchard_quah_pattern(n)
id_st  = check_identification(model, pat)
svar   = estimate_svar(model, pat; n_starts=5, max_iter=400, rng=Random.default_rng(),
                       seed=nothing, long_run_matrix=nothing, shock_names=nothing)

# Sign, narrative, and Mountford-Uhlig penalty identification
s_set  = identify_sign(model, check_func, horizon; max_draws=1000, store_all=false,
                       shock_names=nothing, seed=nothing, rng=Random.default_rng())
n_set  = identify_narrative(model, sign_check, narrative_check, horizon; max_draws=1000,
                            store_all=false, shock_names=nothing, seed=nothing,
                            rng=Random.default_rng())
uhlig  = identify_uhlig(model, restrictions, horizon; shock_names=nothing, n_starts=50,
                        n_refine=10, max_iter_coarse=500, max_iter_fine=2000,
                        tol_coarse=1e-4, tol_fine=1e-8, penalty_weight=100,
                        scale=:diff, seed=nothing, rng=Random.default_rng())

# Arias et al. (2018) zero-and-sign, narrative, and Bayesian set identification
rest   = SVARRestrictions(n_vars; zeros=[zero_restriction(v, s; horizon=0),
                                         a0_zero_restriction(eq, s)],
                                  signs=[sign_restriction(v, s, :positive; horizons=0:2),
                                         a0_sign_restriction(eq, s, :positive)])
arias  = identify_arias(model, rest, horizon; n_draws=1000, n_rotations=1000,
                        compute_weights=true, normalize_weights=true, setup=nothing,
                        rng=Random.default_rng(), seed=nothing, check_id=true,
                        n_narrative_sims=1000, shock_names=nothing)
b_set  = identify_arias_bayesian(post, rest, horizon; data=nothing, n_rotations=100,
                                 quantiles=[0.16, 0.5, 0.84], compute_weights=true,
                                 rng=Random.default_rng(), seed=nothing, n_narrative_sims=1000)

# Set-identified summaries and Giacomini-Kitagawa robust Bayes
mt     = median_target(s_set)
mm     = modal_model(s_set; bandwidth=nothing)
jb_lo, jb_hi = joint_band(s_set; conf_level=0.68, loss=:absolute)
st_lo, st_hi = sup_t_band(s_set; conf_level=0.68)
lb, ub = identified_set_bounds(model, rest, horizon; solver=:draws, n_draws=1000,
                               rng=Random.default_rng(), seed=nothing, n_starts=4,
                               n_rotations=200, threaded=true)
rb     = identify_robust_bayes(post, rest, horizon; shock_names=nothing, conf_level=0.68,
                               solver=:optimize, n_draws=200, n_rotations=100,
                               rng=Random.default_rng(), seed=nothing, data=nothing)

# Max-share (time & frequency domain) and Proxy / External-Instrument SVAR
ms     = identify_max_share(model; target, horizons=nothing, band=nothing,
                            cumulative=false, n_shocks=1, previous=nothing,
                            n_quad=32, shock_names=nothing)
px     = identify_proxy(model, Z; shocks=1:size(Z, 2), normalize=:unit_effect,
                        align=true, normalize_var=1, instrument_names=nothing,
                        shock_names=nothing)
ar_ci  = proxy_ar_band(model, z; horizon=0, normalize_var=1, conf_level=0.68,
                       n_grid=401, span=20, bandwidth=0, responses=nothing)
```

## Quick Start

```@setup svar_id
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(202606)
sim = dgp_var(rng; T=120, burn=60)
vnames = ["GDP", "CPI", "FFR"]
var_fit = estimate_var(sim.Y, 2; varnames=vnames)
```

Compare recursive Cholesky, Blanchard–Quah long-run, and overidentified AB-model identification on the same reduced-form VAR:

```@example svar_id
Q_chol = identify_cholesky(var_fit)
Q_lr   = identify_long_run(var_fit)
A_pat  = [1.0 0.0 0.0; NaN 1.0 0.0; 0.0 NaN 1.0]
B_pat  = [NaN 0.0 0.0; 0.0 NaN 0.0; 0.0 0.0 NaN]
svar_ab = estimate_svar(var_fit, ab_model_pattern(A_pat, B_pat);
                        n_starts=2, max_iter=50, rng=rng)
report(svar_ab)
```

## Specification & Usage

### Short-Run Recursive, Long-Run (Blanchard–Quah), and AB-Model ML

Any orthogonal structural rotation ``Q \in O(n)`` maps the lower-triangular Cholesky factor ``L = \operatorname{chol}(\hat{\Sigma}_u)`` into an impact matrix ``B_0 = L Q`` satisfying ``B_0 B_0' = \hat{\Sigma}_u``. The general Amisano–Giannini AB-model specifies ``A u_t = B \varepsilon_t`` and maximizes the concentrated Gaussian log-likelihood subject to fixed/free zero patterns [sims1986, blanchard_quah1989, amisano_giannini1997](@cite):

```math
A u_t = B \varepsilon_t, \qquad \ell(A, B) = -\frac{T_{\mathrm{eff}}}{2}\!\left[\log|B|^2 - \log|A|^2 + \operatorname{tr}\!\left(B^{-1} A \hat{\Sigma}_u A' B^{-T}\right)\right], \qquad \mathrm{LR} = T_{\mathrm{eff}}\!\left(\log|\hat{\Sigma}_r| - \log|\hat{\Sigma}_u|\right)
```

where:
- ``A, B \in \mathbb{R}^{n \times n}`` hold fixed values (typically ``0`` or ``1``) and free `NaN` parameters encoded in `SVARPattern`,
- ``\hat{\Sigma}_r = (A^{-1} B)(A^{-1} B)'`` is the restricted covariance implied by the structural pattern and ``\mathrm{LR} \sim \chi^2(\mathrm{lr\_df})`` tests overidentifying restrictions,
- `identify_long_run` (and `blanchard_quah_pattern`) enforces lower-triangularity on the cumulative long-run multiplier ``C(1) B_0 = (I - \sum_{\ell=1}^p A_\ell)^{-1} B_0`` with positive diagonal sign normalization.

```@example svar_id
ir_lr = irf(var_fit, 12; method=:long_run)
svar_rec = estimate_svar(var_fit, recursive_pattern(3))
ir_rec = irf(svar_rec, 12)
B0_ab = svar_ab.A \ svar_ab.B
(lr_status=svar_ab.identification.status, lr_df=svar_ab.lr_df,
 lr_pval=round(svar_ab.lr_pvalue; digits=4),
 bq_long_run_impact=round(ir_lr.values[1, 1, 1]; digits=4),
 rec_impact_cpi=round(ir_rec.values[1, 2, 1]; digits=4),
 ab_impact_cpi=round(B0_ab[2, 1]; digits=4))
```

![Long-run Blanchard-Quah structural impulse responses](assets/plots/irf_longrun.svg)
![Long-run Blanchard-Quah structural impulse responses (dark)](assets/plots/irf_longrun_dark.svg)

`estimate_svar` checks the Rubio-Ramírez–Waggoner–Zha rank and order condition via `check_identification` before optimizing, uses exact closed forms for `recursive_pattern` and `blanchard_quah_pattern`, and reports an overidentifying LR statistic whenever free parameters are strictly fewer than ``n(n+1)/2``.

### Sign, Zero-and-Sign (Arias et al.), and Narrative Identification

Zero and sign restrictions constrain structural impulse responses, structural equation coefficients ``(A_0, A_+)`` in the row convention ``y_t' A_0 = x_t' A_+ + \varepsilon_t'`` (`A_0 = L^{-T} Q`, `A_+ = B A_0`), elasticities, FEVD shares, or historical shock narratives [uhlig2005, rubio_ramirez2010, arias_rubio_ramirez_waggoner2018, antolin_diaz_rubio_ramirez2018](@cite):

```math
\Theta_h(Q) = \Phi_h L Q, \qquad Z_j(\Phi, L)\, q_j = 0, \qquad w(Q) \propto \left|\det \frac{\partial f_h(A_0, A_+)}{\partial (B, \Sigma, Q)}\right|^{-1}
```

where:
- ``Z_j`` stacks linear zero restrictions on column ``q_j`` of ``Q`` from `ZeroRestriction`, `LongRunZeroRestriction`, `A0ZeroRestriction`, and `AplusZeroRestriction`,
- ``q_j`` is drawn uniformly on the unit sphere orthogonal to previous columns and ``\operatorname{row}(Z_j)``, then filtered through rejection restrictions (`SignRestriction`, `A0SignRestriction`, `AplusSignRestriction`, `ElasticityBound`, `MagnitudeBound`, `FEVDShareRestriction`, `CumulativeRestriction`, `NarrativeShockRestriction`, `NarrativeContributionRestriction`),
- ``w(Q)`` is the Arias–Rubio-Ramírez–Waggoner importance weight correcting for the nonlinear volume element when zero restrictions are present (multiplied by ``1/\hat{\omega}`` under narrative restrictions).

Note that `A0ZeroRestriction(eq, shock)` and `A0SignRestriction(eq, shock, sign)` restrict entries of the structural matrix ``A_0 = L^{-T} Q`` rather than the impact matrix ``A_0^{-1} = L Q`` (use `ZeroRestriction` / `SignRestriction` at `horizon=0` for impact restrictions):

```@example svar_id
rest_arias = SVARRestrictions(3;
    zeros=[a0_zero_restriction(3, 1)],
    signs=[a0_sign_restriction(1, 1, :positive),
           sign_restriction(2, 1, :positive; horizons=0:1)])
id_chk = check_identification(var_fit, rest_arias)
arias_res = identify_arias(var_fit, rest_arias, 8; n_draws=40, n_rotations=60,
                           compute_weights=true, rng=rng)
report(arias_res)
```

![Sign-restricted structural impulse response bands](assets/plots/irf_sign.svg)
![Sign-restricted structural impulse response bands (dark)](assets/plots/irf_sign_dark.svg)

Always inspect `ess` and `ess_fraction` reported by `identify_arias` and `identify_arias_bayesian`: severe weight concentration warns that importance-weighted summaries rest on a small effective number of draws. For penalty-based point selection under zero and IRF sign restrictions, `identify_uhlig` minimizes the Mountford–Uhlig asymmetric penalty over spherical null-space coordinates [mountford_uhlig2009](@cite).

### Set-Identified Summaries and Giacomini–Kitagawa Robust Bayes

Pointwise medians across accepted rotations need not correspond to any single admissible structural model [fry_pagan2011, baumeister_hamilton2015](@cite). `median_target` selects the single admissible draw closest to the pointwise median, `modal_model` locates the highest-density draw under a Gaussian KDE [inoue_kilian2013](@cite), `joint_band` forms the Inoue–Kilian simultaneous HPD envelope [inoue_kilian2022](@cite), and `sup_t_band` computes Montiel Olea–Plagborg-Møller simultaneous bands [montiel_olea_plagborg_moller2019](@cite). To eliminate dependence on the Haar rotation prior over the identified set, `identified_set_bounds` and `identify_robust_bayes` implement Giacomini–Kitagawa prior-robust inference [giacomini_kitagawa2021, gafarov_meier_montiel_olea2018](@cite):

```math
\mathrm{IS}_h(B, \Sigma) = \left[\ell_h(B, \Sigma),\, u_h(B, \Sigma)\right], \qquad \kappa = 1 - \frac{|C_{\mathrm{single}}|}{|C_{\mathrm{robust}}|} \in [0, 1]
```

where:
- ``[\ell_h, u_h]`` is the exact (closed-form trigonometric for ``n = 2`` linear restrictions, or sphere-coordinate optimization for ``n \ge 3``) or draw-envelope identified set at each reduced-form draw ``(B, \Sigma)``,
- ``C_{\mathrm{robust}}`` is the smallest interval covering `conf_level` posterior probability of the entire sets ``[\ell_h, u_h]``,
- ``\kappa`` (`informativeness`) measures the share of interval narrowing attributable to the Haar rotation prior rather than data and restrictions, and `empty_set_prob` reports ``\Pi(\emptyset)``.

```@example svar_id
s_set = identify_sign(var_fit, ir -> ir[1, 1, 1] > 0 && ir[1, 2, 1] > 0, 8;
                      max_draws=200, store_all=true, rng=rng)
mt = median_target(s_set)
jb_lo, jb_hi = joint_band(s_set; conf_level=0.68)
st_lo, st_hi = sup_t_band(s_set; conf_level=0.68)

post2 = estimate_bvar(sim.Y[:, 1:2], 1; n_draws=25, varnames=["GDP", "CPI"], rng=rng)
r2 = SVARRestrictions(2; signs=[sign_restriction(1, 1, :positive),
                                sign_restriction(2, 1, :positive)])
rb = identify_robust_bayes(post2, r2, 6; solver=:optimize, n_rotations=40, rng=rng)
(n_acc=s_set.n_accepted, mt_idx=mt.index,
 rb_info=round(rb.informativeness; digits=3),
 rb_empty=round(rb.empty_set_prob; digits=3))
```

![Set-identified IRF simultaneous bands versus pointwise quantiles](assets/plots/svar_setid_band.svg)
![Set-identified IRF simultaneous bands versus pointwise quantiles (dark)](assets/plots/svar_setid_band_dark.svg)

![Fry-Pagan median-target structural model inside the identified set](assets/plots/svar_median_target.svg)
![Fry-Pagan median-target structural model inside the identified set (dark)](assets/plots/svar_median_target_dark.svg)

![Giacomini-Kitagawa robust Bayes bounds versus single-prior Haar bands](assets/plots/svar_robust_bayes.svg)
![Giacomini-Kitagawa robust Bayes bounds versus single-prior Haar bands (dark)](assets/plots/svar_robust_bayes_dark.svg)

Because `joint_band` and `sup_t_band` control simultaneous coverage across all horizons and variables, they are strictly wider than pointwise percentile bands; similarly, `robust_lower`/`robust_upper` guard against informative Haar rotation priors whenever `informativeness` is substantial.

### Max-Share and Proxy (External-Instrument) Identification

Max-share identification extracts the shock(s) explaining the largest share of forecast-error variance of a target variable over a horizon window `horizons` [barsky_sims2011, francis_owyang_roush_dicecio2014](@cite) or spectral mass over a business-cycle frequency band `band=(ω₁, ω₂)` [angeletos_collard_dellas2020](@cite). Proxy SVAR (`identify_proxy`) identifies ``k`` structural shocks from external instruments ``Z_t`` satisfying relevance ``\mathbb{E}[Z_t \varepsilon_{1,t}'] = \Phi`` and exogeneity ``\mathbb{E}[Z_t \varepsilon_{2,t}'] = 0`` [mertens_ravn2013, stock_watson2018](@cite), paired with weak-instrument-robust Anderson–Rubin bands via `proxy_ar_band` [montiel_olea_stock_watson2021, plagborg_moller_wolf2021](@cite):

```math
S = \sum_{h \in \mathcal{H}} (e_i' \Phi_h L)' (e_i' \Phi_h L), \quad q_1 = \arg\max_{q'q=1} q' S q; \qquad \hat{\Sigma}_{uz} = \frac{1}{T_{\mathrm{eff}} - 1} U' Z, \quad b_1 \propto \hat{\Sigma}_{uz}
```

where:
- ``S`` is the symmetric positive semidefinite FEV (or Gauss–Legendre spectral) quadratic form projected orthogonal to any `previous` shock columns (e.g., surprise TFP before news shocks),
- ``\hat{\Sigma}_{uz}`` is the sample covariance between reduced-form VAR residuals and aligned external instruments ``Z``, yielding unit-effect (`normalize=:unit_effect`) or unit-variance (`normalize=:unit_variance`) impact columns alongside first-stage ``F`` and Mertens–Ravn reliability diagnostics.

```@example svar_id
ms_time = identify_max_share(var_fit; target="GDP", horizons=0:12)
ms_freq = identify_max_share(var_fit; target="GDP", band=(2pi / 32, 2pi / 6))
z_proxy = 0.85 .* sim.eps[(var_fit.p + 1):end, 1] .+ 0.35 .* randn(rng, effective_nobs(var_fit))
px_res  = identify_proxy(var_fit, reshape(z_proxy, :, 1);
                         instrument_names=["MacroIV"],
                         shock_names=["Target", "Unid 1", "Unid 2"])
ar_band = proxy_ar_band(var_fit, z_proxy; horizon=2, n_grid=81)
report(px_res)
```

Both `MaxShareResult` and `ProxySVARResult` flag `is_partial = true` whenever ``k < n`` shocks are identified, reminding users that unidentified orthogonal-complement columns have no structural interpretation in FEVD or historical decompositions.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `n_starts` | `Int` | `5` | Multi-start initializations in `estimate_svar` (`50` in `identify_uhlig`, `4` in `identified_set_bounds`). |
| `max_iter` | `Int` | `400` | Maximum LBFGS iterations per start in `estimate_svar`. |
| `max_draws` | `Int` | `1000` | Candidate Haar rotations sampled by `identify_sign` and `identify_narrative`. |
| `store_all` | `Bool` | `false` | Return full `SignIdentifiedSet` instead of the first accepted `(Q, irf)` pair. |
| `n_draws` | `Int` | `1000` | Target accepted draws in `identify_arias` / `identified_set_bounds` (`200` in `identify_robust_bayes`). |
| `n_rotations` | `Int` | `1000` | Maximum rotation attempts per draw in `identify_arias` (`100` in Bayesian/robust Bayes, `200` in `identified_set_bounds`). |
| `compute_weights` | `Bool` | `true` | Compute Arias et al. (2018) volume-element importance weights under zero restrictions. |
| `normalize_weights` | `Bool` | `true` | Normalize importance weights to sum to one (`false` preserves raw volume-element scale for pooling). |
| `check_id` | `Bool` | `true` | Enforce RWZ rank/order check before drawing rotations in `identify_arias`. |
| `n_narrative_sims` | `Int` | `1000` | Monte Carlo draws for ADRR narrative importance weight ``\hat{\omega}``. |
| `penalty_weight` | `Real` | `100` | Violation multiplier in `identify_uhlig` asymmetric penalty function. |
| `scale` | `Union{Symbol,AbstractVector}` | `:diff` | Response normalization in `identify_uhlig` (`:diff`, `:residual`, `:none`, or custom vector). |
| `conf_level` | `Real` | `0.68` | Credible or simultaneous band level (`DEFAULT_CI_MACRO`) in `joint_band`, `sup_t_band`, `identify_robust_bayes`, `proxy_ar_band`. |
| `solver` | `Symbol` | `:optimize` | Set-bound solver in `identify_robust_bayes` (`:optimize` or `:draws`; defaults to `:draws` in `identified_set_bounds`). |
| `horizons` | `Union{Nothing,UnitRange{Int},AbstractVector}` | `nothing` | Time-domain FEV window in `identify_max_share` (`nothing` resolves to `0:20`; mutually exclusive with `band`). |
| `band` | `Union{Nothing,Tuple}` | `nothing` | Frequency-domain spectral band ``(\omega_1, \omega_2)`` in `identify_max_share`. |
| `cumulative` | `Bool` | `false` | Use cumulative responses ``\sum_{s=0}^h \Phi_s L`` in time-domain `identify_max_share`. |
| `n_quad` | `Int` | `32` | Gauss–Legendre quadrature nodes for frequency-domain `identify_max_share`. |
| `normalize` | `Symbol` | `:unit_effect` | Proxy impact scaling (`:unit_effect` sets `B0[normalize_var, 1] = 1`; `:unit_variance` gives orthogonal `Q`). |
| `align` | `Bool` | `true` | Automatically trim leading `p` rows when proxy `Z` has full sample length `T`. |
| `normalize_var` | `Int` | `1` | Response variable index normalized to unity in `k = 1` `identify_proxy` and `proxy_ar_band`. |

## Stored Results

| Result Type | Key Fields | Accessors / Verbs |
|---|---|---|
| `SVARPattern{T}` | `A`, `B`, `long_run` | `check_identification`, `estimate_svar` |
| `SVARModel{T}` | `A`, `B`, `Q`, `vcov`, `se`, `loglik`, `lr_stat`, `lr_df`, `lr_pvalue`, `pattern`, `identification`, `varnames`, `shock_names`, `model` | `point_estimate`, `irf`, `fevd`, `historical_decomposition`, `test_overidentification`, `report` |
| `SVARRestrictions` | `zeros`, `signs`, `n_vars`, `n_shocks` | `check_identification`, `identify_arias`, `identify_arias_bayesian`, `identify_uhlig`, `identify_robust_bayes` |
| `IdentificationStatus` | `status`, `orders`, `ranks`, `n_overidentifying` | `report` |
| `SignIdentifiedSet{T}` | `Q_draws`, `irf_draws`, `n_accepted`, `n_total`, `acceptance_rate`, `variables`, `shocks`, `weights`, `ess`, `ess_fraction`, `restrictions` | `irf_bounds`, `irf_percentiles`, `irf_median`, `median_target`, `modal_model`, `joint_band`, `sup_t_band`, `report`, `plot_result` |
| `AriasSVARResult{T}` | `Q_draws`, `irf_draws`, `weights`, `acceptance_rate`, `restrictions`, `ess`, `ess_fraction`, `varnames`, `shock_names`, `n_degenerate_weights`, `n_narrative_sims`, `elapsed`, `weights_elapsed` | `irf_bounds`, `irf_percentiles`, `irf_mean`, `median_target`, `modal_model`, `joint_band`, `sup_t_band`, `report`, `plot_result` |
| `BayesianSetIdentifiedSVAR{T}` | `Q_draws`, `irf_draws`, `weights`, `ess`, `restrictions`, `varnames`, `n_unidentified`, `n_degenerate_weights`, `irf_quantiles`, `irf_mean`, `acceptance_rates`, `ess_fraction`, `n_narrative_sims` | `irf`, `median_target`, `modal_model`, `joint_band`, `sup_t_band`, `report` |
| `RobustBayesResult{T}` | `lower`, `upper`, `robust_lower`, `robust_upper`, `single_prior_lower`, `single_prior_upper`, `informativeness`, `empty_set_prob`, `level`, `varnames`, `shock_names` | `report`, `plot_result` |
| `UhligSVARResult{T}` | `Q`, `irf`, `penalty`, `shock_penalties`, `restrictions`, `converged`, `varnames`, `shock_names`, `id_status` | `report` |
| `MaxShareResult{T}` | `Q`, `q`, `target`, `horizons`, `band`, `share`, `eigvals`, `varnames`, `shock_names`, `is_partial` | `point_estimate`, `report` |
| `ProxySVARResult{T}` | `Q`, `B0`, `k`, `first_stage_F`, `reliability`, `instrument_names`, `varnames`, `shock_names`, `is_partial` | `point_estimate`, `report` |

## Methods & Formulas

- **RWZ rank/order condition**: `check_identification` evaluates both the column-wise order condition (shock ``j`` carries at most ``n - j`` zero restrictions) and the generic Jacobian rank condition on randomized orthogonal draws, classifying systems into `:exact`, `:over`, `:set`, or `:under`. Underidentified AB patterns or over-constrained zero systems throw `IdentificationError`. Note that just-identified AB models reproduce the unrestricted covariance ``\hat{\Sigma}_u`` (yielding orthogonal ``Q = L^{-1}A^{-1}B`` for `irf`/`fevd`), whereas overidentified AB models imply a restricted covariance ``\hat{\Sigma}_r \neq \hat{\Sigma}_u`` tested by `lr_stat`.
- **Importance-weight pooling**: Inside `identify_arias_bayesian`, per-draw calls pass `normalize_weights=false` so raw volume-element weights stay on a common scale across `(B, \Sigma)` posterior draws before a single global normalization. Kish effective sample size ``\mathrm{ESS} = (\sum w_i)^2 / \sum w_i^2`` warns automatically when `ess_fraction` falls below resampling thresholds.
- **Exact vs. nonlinear identified-set bounds**: For ``n = 2`` systems with linear restrictions in ``Q(\theta, s)``, `identified_set_bounds(...; solver=:optimize)` analytically enumerates feasible arcs on ``[0, 2\pi)`` and solves trigonometric extrema in closed form [gafarov_meier_montiel_olea2018](@cite). Larger dimensions optimize over null-space hyperspherical coordinates with multi-start restarts [giacomini_kitagawa2021](@cite).
- **Diagnostics and error conditions**: Empty identified sets, failed zero/sign searches, or zero max-share criterion matrices throw `IdentificationError`. Mixed non-BQ long-run patterns in `estimate_svar` (use `identify_svec` on VECMs instead), non-`SignRestriction` inequalities in `identify_uhlig`, specifying both `horizons` and `band` in `identify_max_share`, or weak/uncorrelated proxies (`first_stage_F < 10` emits a warning; zero impact throws `ArgumentError`) are flagged explicitly.

## References

- Amisano & Giannini (1997): [amisano_giannini1997](@cite)
- Angeletos, Collard & Dellas (2020): [angeletos_collard_dellas2020](@cite)
- Antolín-Díaz & Rubio-Ramírez (2018): [antolin_diaz_rubio_ramirez2018](@cite)
- Arias, Rubio-Ramírez & Waggoner (2018): [arias_rubio_ramirez_waggoner2018](@cite)
- Barsky & Sims (2011): [barsky_sims2011](@cite)
- Baumeister & Hamilton (2015): [baumeister_hamilton2015](@cite)
- Blanchard & Quah (1989): [blanchard_quah1989](@cite)
- Francis, Owyang, Roush & DiCecio (2014): [francis_owyang_roush_dicecio2014](@cite)
- Fry & Pagan (2011): [fry_pagan2011](@cite)
- Gafarov, Meier & Montiel Olea (2018): [gafarov_meier_montiel_olea2018](@cite)
- Giacomini & Kitagawa (2021): [giacomini_kitagawa2021](@cite)
- Inoue & Kilian (2013): [inoue_kilian2013](@cite)
- Inoue & Kilian (2022): [inoue_kilian2022](@cite)
- Kilian & Lütkepohl (2017): [kilian_lutkepohl2017](@cite)
- Mertens & Ravn (2013): [mertens_ravn2013](@cite)
- Montiel Olea & Plagborg-Møller (2019): [montiel_olea_plagborg_moller2019](@cite)
- Montiel Olea, Stock & Watson (2021): [montiel_olea_stock_watson2021](@cite)
- Mountford & Uhlig (2009): [mountford_uhlig2009](@cite)
- Plagborg-Møller & Wolf (2021): [plagborg_moller_wolf2021](@cite)
- Rubio-Ramírez, Waggoner & Zha (2010): [rubio_ramirez2010](@cite)
- Sims (1980): [sims1980](@cite)
- Sims (1986): [sims1986](@cite)
- Stock & Watson (2018): [stock_watson2018](@cite)
- Uhlig (2005): [uhlig2005](@cite)

**See also:** [VAR, Bayesian VAR, TVP-VAR & Quantile VAR](@ref var_bvar), [VECM & Dynamic Panel VAR](@ref vecm_pvar), [Non-Gaussian, Heteroskedastic & SVARMA Identification](@ref statistical_identification), [Innovation Accounting](@ref innovation_accounting), [Local Projections](@ref local_projections), [API Reference](@ref api_page).
