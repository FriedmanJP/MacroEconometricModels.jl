# [Impulse Responses, FEVD & Historical Decomposition](@id innovation_accounting)

Innovation accounting traces how orthogonalized structural shocks propagate through a dynamic system via impulse response functions ([`irf`](@ref)), decomposes forecast uncertainty into shock variance shares ([`fevd`](@ref), [`generalized_fevd`](@ref)), and attributes historical fluctuations to individual shocks and initial conditions ([`historical_decomposition`](@ref), [`verify_decomposition`](@ref)). Pure multiple-dispatch verbs operate uniformly across frequentist and Bayesian VARs, VECMs, Local Projections, FAVARs, and structural or generalized dynamic factor models, in both the time domain and the frequency domain.

## Syntax

```julia
# 1. Impulse response functions (pure generic dispatch)
ir_var   = irf(model::VARModel, horizon; method=:cholesky, ci_method=:none, n_boot=200,
               conf_level=0.68, stationary_only=false, bootstrap=:iid, block_length=0,
               wild_dist=:rademacher, bias_correct=false, bias_reps=0,
               normalize=nothing, shock_size=nothing, max_draws=1000,
               set_inference=:none, shock_names=nothing, rng=Random.default_rng(), seed=nothing)
ir_bvar  = irf(post::BVARPosterior, horizon; method=:cholesky, quantiles=[0.16, 0.5, 0.84],
               point_estimate=:mean, threaded=true, max_draws=1000, normalize=nothing,
               shock_size=nothing, shock_names=nothing)
ir_vecm  = irf(vecm::VECMModel, horizon; method=:svec)          # or irf(svec::SVECResult, horizon)
ir_lp    = irf(lp::LPModel, horizon; ci_method=:analytical, conf_level=0.68, bootstrap=:wild)
ir_slp   = irf(slp::StructuralLP, horizon)
ir_sdfm  = irf(sdfm::StructuralDFM, horizon; space=:panel, ci_method=:none, n_boot=200)
ir_cum   = cumulative_irf(ir_var)

# 2. Forecast error variance decomposition (time domain, generalized, and spectral)
fv_var   = fevd(model::VARModel, horizon; method=:cholesky, shock_names=nothing, max_draws=1000)
fv_bvar  = fevd(post::BVARPosterior, horizon; method=:cholesky, quantiles=[0.16, 0.5, 0.84],
                point_estimate=:mean, threaded=true, max_draws=1000)
fv_gen   = generalized_fevd(model::VARModel, horizon; normalize=false, shock_names=nothing)
fv_lp    = fevd(slp::StructuralLP, horizon; method=:r2, bias_correct=true, n_boot=500)
fv_sdfm  = fevd(sdfm::StructuralDFM, horizon; space=:panel, include_idiosyncratic=false, idio_model=:white)
fv_spec  = fevd(sdfm::StructuralDFM; view=:spectral, band=(2π / 32, 2π / 6), include_idiosyncratic=false)

# 3. Historical decomposition & verification
hd_var   = historical_decomposition(model::VARModel, horizon=effective_nobs(model); method=:cholesky)
hd_bvar  = historical_decomposition(post::BVARPosterior, horizon=0; method=:cholesky,
                                    quantiles=[0.16, 0.5, 0.84], point_estimate=:mean, threaded=true)
hd_vecm  = historical_decomposition(vecm::VECMModel, horizon=effective_nobs(vecm); method=:svec)
hd_slp   = historical_decomposition(slp::StructuralLP, T_hd=effective_nobs(slp.var_model))
hd_sdfm  = historical_decomposition(sdfm::StructuralDFM, horizon=effective_nobs(sdfm.factor_var);
                                    space=:panel, include_idiosyncratic=true)
hd_gdfm  = historical_decomposition(gdfm::GeneralizedDynamicFactorModel)

ok       = verify_decomposition(hd_var; tol=1e-10)
c_series = contribution(hd_var, var, shock)
c_total  = total_shock_contribution(hd_var, var)
check    = reproduce(ir_var, model)
```

## Quick Start

```@setup ia
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(202604)

sim_var = dgp_var(rng; T=100, burn=40)
Y_var = sim_var.Y
m_var = estimate_var(Y_var, 2; varnames=["output", "inflation", "rate"])

post_bvar = estimate_bvar(Y_var, 2; n_draws=30, prior=:minnesota,
                          hyper=MinnesotaHyperparameters(; tau=2.0),
                          varnames=["output", "inflation", "rate"], rng=rng)

sim_vecm = dgp_vecm(rng; T=100, burn=40)
m_vecm = estimate_vecm(sim_vecm.Y, 2; rank=1, varnames=["y1", "y2", "y3"])

sim_df = dgp_dynamic_factors(rng; N=10, T=80, burn=40)
m_sdfm = estimate_structural_dfm(sim_df.X, 2; r=2, p=1, H=10, identification=:cholesky,
                                 varnames=["x$i" for i in 1:10],
                                 shock_names=["real", "nominal"])
```

Compute Cholesky-identified impulse responses with seeded bootstrap confidence bands on an estimated VAR(2):

```@example ia
ir_var = irf(m_var, 10; method=:cholesky, ci_method=:bootstrap, n_boot=12, seed=101)
report(ir_var)
```

Compute the forecast error variance decomposition and historical decomposition on the same model and check both the additive identity and bit-identical bootstrap reproducibility:

```@example ia
fv_var = fevd(m_var, 10; method=:cholesky)
hd_var = historical_decomposition(m_var, 30; method=:cholesky)
(fevd_h10_row1 = round.(fv_var.proportions[1, :, 10]; digits=3),
 hd_identity_ok = verify_decomposition(hd_var))
```

```@example ia
(repro_matched = reproduce(ir_var, m_var).matched,)
```

## Specification & Usage

Given a stationary reduced-form ``n``-variable VAR(``p``) with moving-average representation ``y_t = \mu + \sum_{h=0}^{\infty} \Phi_h u_{t-h}`` (``\Phi_0 = I_n``) and residual covariance ``\Sigma = L L'``, a structural identification supplies an orthogonal rotation ``Q`` (or direct impact matrix ``B_0 = L Q``) mapping orthogonal structural shocks ``\varepsilon_t = B_0^{-1} u_t`` into structural moving-average matrices ``\Theta_h = \Phi_h B_0``. The three innovation-accounting objects follow directly:

```math
\Theta_h = \Phi_h B_0, \qquad
\mathrm{FEVD}_{ij}(H) = \frac{\sum_{h=0}^{H-1} \Theta_{h,ij}^2}{\sum_{h=0}^{H-1} \sum_{k=1}^{n} \Theta_{h,ik}^2}, \qquad
y_t = \sum_{j=1}^{n} \underbrace{\sum_{s=0}^{t-1} \Theta_{s,\cdot j}\, \varepsilon_{j,t-s}}_{\text{contributions}_{t,\cdot,j}} + y_t^{\text{init}}
```

where:
- ``\Phi_h \in \mathbb{R}^{n \times n}`` is the ``h``-step reduced-form MA matrix satisfying ``\Phi_h = \sum_{j=1}^{\min(p, h)} A_j \Phi_{h-j}`` with ``\Phi_0 = I_n``,
- ``B_0 = L Q \in \mathbb{R}^{n \times n}`` is the structural impact matrix with lower-triangular Cholesky factor ``L`` and rotation ``Q``,
- ``\Theta_{h,ij}`` is the response of variable ``i`` at horizon ``h`` to a unit shock ``j`` (stored as `values[h+1, i, j]`),
- ``\mathrm{FEVD}_{ij}(H)`` is the cumulative share of variable ``i``'s ``H``-step forecast-error MSE driven by shock ``j`` (`proportions[i, j, H]`),
- ``\varepsilon_{j,t-s}`` is structural shock ``j`` at date ``t - s`` and ``y_t^{\text{init}}`` captures deterministic drift plus pre-sample initial conditions.

### Frequentist and Bayesian Impulse Responses

Pass `ci_method=:bootstrap` (recursive-design `:iid`, `:wild`, or `:block` residual resampling, with optional `bias_correct=true` implementing Kilian's bootstrap-after-bootstrap [kilian1998](@cite) and `stationary_only=true`) or `ci_method=:theoretical` for frequentist VAR uncertainty bands; pass `normalize=:unit_effect` with `shock_size=(:rate => 1.0)` to rescale shocks from one standard deviation to a fixed impact magnitude. For set-identified schemes (`:sign`, `:narrative`, `:arias`), `irf` returns the pointwise median and identified-set quantile bands automatically (`ci_type = :identified_set`). Applying [`cumulative_irf`](@ref) cumulates each raw draw before extracting quantiles so bands remain coherent.

![Frequentist structural impulse responses with bootstrap confidence bands](assets/plots/irf_freq.svg)
![Frequentist structural impulse responses with bootstrap confidence bands (dark)](assets/plots/irf_freq_dark.svg)

Passing a [`BVARPosterior`](@ref) propagates parameter uncertainty across posterior draws into a [`BayesianImpulseResponse`](@ref) whose central tendency (`point_estimate = :mean` or `:median`) and posterior quantile bands (`quantiles = [0.16, 0.5, 0.84]`) are computed jointly:

```@example ia
ir_bvar = irf(post_bvar, 12; method=:cholesky, quantiles=[0.16, 0.5, 0.84])
ir_cum = cumulative_irf(ir_var)
report(ir_bvar)
```

![Bayesian structural impulse responses with posterior credible bands](assets/plots/irf_bayesian.svg)
![Bayesian structural impulse responses with posterior credible bands (dark)](assets/plots/irf_bayesian_dark.svg)

The Bayesian posterior tracks the frequentist impulse responses closely while shrinking high-lag noise under the Minnesota prior; `n_effective` and `n_failed` record exact Monte Carlo draw accounting when non-stationary or unidentified draws are filtered out.

### Orthogonal, Generalized & Frequency-Domain FEVD

Structural [`fevd`](@ref) checks ``\Sigma``-orthonormality ``B_0 B_0' \approx \Sigma`` so cumulative squared responses sum to unity across shocks at every horizon. When variable ordering is arbitrary or shocks are correlated, [`generalized_fevd`](@ref) implements the ordering-invariant Pesaran–Shin decomposition [pesaran_shin1998](@cite):

```math
\mathrm{gFEVD}_{ij}(H) = \frac{\sigma_{jj}^{-1} \sum_{h=0}^{H-1} \bigl(e_i' \Phi_h \Sigma e_j\bigr)^2}{\sum_{h=0}^{H-1} e_i' \Phi_h \Sigma \Phi_h' e_i}
```

where:
- ``\sigma_{jj} = \Sigma_{jj}`` is the reduced-form residual variance of equation ``j``,
- ``e_i`` and ``e_j`` are standard basis vectors selecting variable ``i`` and shock variable ``j``,
- raw shares need not sum to one across ``j`` unless `normalize=true` rescales each row to unit sum.

For frequency-domain innovation accounting on a [`StructuralDFM`](@ref), `fevd(sdfm; view=:spectral, band=(ω_lo, ω_hi))` integrates the squared modulus of the structural panel transfer matrix ``\Theta(\omega)`` over angular frequencies ``[\omega_{\text{low}}, \omega_{\text{high}}] \subseteq [0, \pi]`` using 64-node Gauss–Legendre quadrature, optionally appending a Bartlett-smoothed `"Idiosyncratic"` band-power column (`include_idiosyncratic=true`):

```math
S_{ij}^{[\omega_1, \omega_2]} = \frac{1}{\pi} \int_{\omega_1}^{\omega_2} \bigl|\Theta_{ij}(\omega)\bigr|^2 \, d\omega, \qquad
\mathrm{sFEVD}_{ij}^{[\omega_1, \omega_2]} = \frac{S_{ij}^{[\omega_1, \omega_2]}}{\sum_{k=1}^{q} S_{ik}^{[\omega_1, \omega_2]} + S_{i,\text{idio}}^{[\omega_1, \omega_2]}}
```

where:
- ``\Theta(\omega) = \Lambda \bigl(I - \sum_{\ell=1}^{p} A_\ell e^{-i\ell\omega}\bigr)^{-1} B_0`` (under `:fglr`) or ``\sum_{h=0}^{H-1} C_h e^{-ih\omega}`` (under `:fhlz`) is the ``N \times q`` complex panel transfer matrix,
- ``[\omega_1, \omega_2]`` defaults to the quarterly business-cycle band ``(2\pi/32,\, 2\pi/6)`` (periods of 6 to 32 quarters),
- ``S_{i,\text{idio}}^{[\omega_1, \omega_2]}`` is the Bartlett lag-window residual spectral power integrated over the band (omitted when `include_idiosyncratic=false`).

```@example ia
gfv = generalized_fevd(m_var, 12; normalize=true)
fv_bvar = fevd(post_bvar, 12; method=:cholesky)
sfv = fevd(m_sdfm; view=:spectral, band=(2π / 32, 2π / 6), include_idiosyncratic=true)
report(sfv)
```

![Frequentist forecast error variance decomposition across horizons](assets/plots/fevd_freq.svg)
![Frequentist forecast error variance decomposition across horizons (dark)](assets/plots/fevd_freq_dark.svg)

![Bayesian forecast error variance decomposition with posterior uncertainty](assets/plots/fevd_bayesian.svg)
![Bayesian forecast error variance decomposition with posterior uncertainty (dark)](assets/plots/fevd_bayesian_dark.svg)

`SpectralFEVDResult` partitions each panel variable's business-cycle variance across common structural shocks and idiosyncratic noise, complementing time-domain `fevd(m_sdfm, 12; space=:panel)` and band-pass common-component extraction via [`bandpass_gdfm`](@ref).

### Historical Decomposition & Cross-Model Dispatch

[`historical_decomposition`](@ref) attributes every period of the effective sample into individual shock contributions and pre-sample initial conditions. On a [`BVARPosterior`](@ref) or [`SVARRestrictions`](@ref) (Arias importance-weighted draws), it returns a [`BayesianHistoricalDecomposition`](@ref) with posterior quantiles per period, variable, and shock. The same three generic verbs dispatch seamlessly onto VECMs (permanent–transitory `method=:svec` / `:long_run` via [`identify_svec`](@ref)), Local Projections ([`StructuralLP`](@ref)), and factor models ([`StructuralDFM`](@ref), [`FAVARModel`](@ref), [`GeneralizedDynamicFactorModel`](@ref)):

```@example ia
hd_bvar = historical_decomposition(post_bvar, 40; method=:cholesky, seed=202)
report(hd_bvar)
```

![Frequentist historical shock decomposition over the estimation sample](assets/plots/hd_freq.svg)
![Frequentist historical shock decomposition over the estimation sample (dark)](assets/plots/hd_freq_dark.svg)

![Bayesian historical shock decomposition with posterior bands](assets/plots/hd_bayesian.svg)
![Bayesian historical shock decomposition with posterior bands (dark)](assets/plots/hd_bayesian_dark.svg)

```@example ia
ir_svec = irf(m_vecm, 10; method=:svec)
hd_sdfm = historical_decomposition(m_sdfm, 30; space=:panel, include_idiosyncratic=true)
(bvar_hd_ok = verify_decomposition(hd_bvar),
 sdfm_hd_ok = verify_decomposition(hd_sdfm),
 svec_shocks = ir_svec.shocks,
 output_shock1_t30 = round(contribution(hd_var, "output", "output")[30]; digits=4))
```

```@example ia
slp = estimate_structural_lp(Y_var, 6; lags=2, varnames=["output", "inflation", "rate"])
hd_slp = historical_decomposition(slp, 30)
(slp_hd_ok = verify_decomposition(hd_slp),
 slp_irf_h1 = round.(irf(slp, 6).values[1, 1, :]; digits=3))
```

All point-identified decompositions satisfy `verify_decomposition` to machine precision across VAR, Structural LP, and Structural DFM objects, while `contribution` and `total_shock_contribution` extract individual or aggregate series by name or index.

## Options

### `irf`, `fevd`, and `historical_decomposition` on `VARModel` & `BVARPosterior`

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:cholesky` | Identification scheme (`:cholesky`, `:sign`, `:narrative`, `:long_run`, `:proxy`, `:ab`, `:max_share`, `:arias`, `:svec`, or statistical ID methods). |
| `ci_method` | `Symbol` | `:none` | Frequentist VAR IRF bands: `:none`, `:bootstrap`, or `:theoretical` (also `:analytical` on `LPModel`). |
| `n_boot` | `Int` | `200` | Bootstrap or theoretical simulation replications (`500` on `LPModel` IRF and `LPFEVD`). |
| `conf_level` | `Real` | `0.68` | Nominal interval coverage (`DEFAULT_CI_MACRO`). |
| `stationary_only` | `Bool` | `false` | Reject non-stationary bootstrap/simulation draws (`|λ_max| >= 1`) with deterministic batched seeding. |
| `bootstrap` | `Symbol` | `:iid` | Residual resampling scheme: `:iid`, `:wild`, or `:block` (auto-upgraded to `:block` under `:proxy`). |
| `block_length` | `Int` | `0` | Moving-block length when `bootstrap === :block` (`0` selects `ceil(T^(1/3))`). |
| `wild_dist` | `Symbol` | `:rademacher` | Wild multiplier distribution: `:rademacher` (`±1`) or `:mammen`. |
| `bias_correct` | `Bool` | `false` | Enable Kilian (1998) bootstrap-after-bootstrap bias correction (requires `ci_method=:bootstrap`). |
| `bias_reps` | `Int` | `0` | Inner bootstrap replications for bias estimation (`0` reuses `n_boot`). |
| `normalize` | `Union{Nothing,Symbol}` | `nothing` | Shock scaling (`:unit_variance` default, or `:unit_effect` with `shock_size`); `Bool` (`false`) on `generalized_fevd`. |
| `shock_size` | `Union{Nothing,Pair}` | `nothing` | Target impact `variable => value` when `normalize === :unit_effect`. |
| `max_draws` | `Int` | `1000` | Rotation draws for set-identified schemes (`:sign`, `:narrative`, `:arias`). |
| `set_inference` | `Symbol` | `:none` | Pass `:bootstrap_x_rotations` to combine bootstrap resampling with set-identified rotations. |
| `quantiles` | `Vector{<:Real}` | `[0.16, 0.5, 0.84]` | Posterior credible quantile levels on `BVARPosterior` / `BayesianSetIdentifiedSVAR`. |
| `point_estimate` | `Symbol` | `:mean` | Central tendency across posterior draws (`:mean` or `:median`). |
| `threaded` | `Bool` | `true` | Parallelize posterior draw processing with thread-count-invariant `Xoshiro` sub-seeds. |
| `shock_names` | `Union{Nothing,Vector{String}}` | `nothing` | Custom labels for structural shocks (defaults to model variable names or generic shock labels). |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Integer seed recorded in `ReproManifest` for bit-identical `reproduce` verification. |

### Factor & Frequency-Domain Options (`StructuralDFM`)

| Keyword | Type | Default | Description |
|---|---|---|---|
| `space` | `Symbol` | `:factor` (`:panel` on `StructuralDFM` IRF/HD) | Output space (`:factor` or `:panel` mapped through panel loadings). |
| `view` | `Symbol` | `:time` (`:spectral` when `horizon` omitted) | Time-domain cumulative MSE (`:time`) vs frequency-band (`:spectral`) FEVD on `StructuralDFM`. |
| `band` | `Tuple{Real,Real}` | `(2π / 32, 2π / 6)` | Angular frequency interval ``(\omega_{\text{low}}, \omega_{\text{high}}) \subseteq [0, \pi]`` for spectral FEVD. |
| `include_idiosyncratic` | `Bool` | `false` (`true` on `StructuralDFM` HD) | Append an `"Idiosyncratic"` variance or contribution column in panel accounting. |
| `idio_model` | `Symbol` | `:white` | Panel idiosyncratic dynamics in time-domain `StructuralDFM` FEVD (`:white` or `:ar1`). |
| `tol` | `Real` | `1e-10` (`1e-6` on Bayesian HD) | Maximum absolute reconstruction tolerance for `verify_decomposition`. |

## Stored Results

| Result Type | Key Fields | Accessors & Post-Estimation Verbs |
|---|---|---|
| `ImpulseResponse{T}` | `values` (`H×n×n`), `ci_lower`, `ci_upper`, `horizon`, `variables`, `shocks`, `ci_type`, `manifest` | `report`, `plot_result`, `cumulative_irf`, `reproduce`, `long_table`, `save_model` |
| `BayesianImpulseResponse{T}` | `quantiles` (`H×n×n×q`), `point_estimate`, `horizon`, `variables`, `shocks`, `quantile_levels`, `n_requested`, `n_effective`, `n_failed` | `report`, `plot_result`, `cumulative_irf`, `long_table`, `save_model` |
| `FEVD{T}` | `decomposition` (`n×n×H`), `proportions` (`n×n×H`), `variables`, `shocks`, `n_effective` | `report`, `plot_result`, `long_table`, `save_model` |
| `BayesianFEVD{T}` | `quantiles` (`n×n×H×q`), `point_estimate` (`n×n×H`), `horizon`, `variables`, `shocks`, `quantile_levels`, `n_requested`, `n_effective`, `n_failed` | `report`, `plot_result`, `long_table`, `save_model` |
| `SpectralFEVDResult{T}` | `shares` (`N×n_s`), `power_band`, `total_power_band`, `band`, `include_idiosyncratic`, `varnames`, `shock_names` | `report`, `point_estimate`, `save_model` |
| `HistoricalDecomposition{T}` | `contributions` (`T_eff×n×n`), `initial_conditions`, `actual`, `shocks`, `T_eff`, `variables`, `shock_names`, `method`, `n_effective`, `dates` | `report`, `plot_result`, `contribution`, `total_shock_contribution`, `verify_decomposition`, `long_table` |
| `BayesianHistoricalDecomposition{T}` | `quantiles`, `point_estimate`, `initial_quantiles`, `initial_point_estimate`, `shocks_point_estimate`, `actual`, `T_eff`, `variables`, `shock_names`, `quantile_levels`, `method`, `n_requested`, `n_effective`, `n_failed`, `dates`, `manifest` | `report`, `plot_result`, `contribution`, `total_shock_contribution`, `verify_decomposition`, `long_table` |

## Methods & Formulas

- **Axis conventions**: `ImpulseResponse` and `BayesianImpulseResponse` index arrays as `(horizon, variable, shock)` (with horizon 1 equal to impact ``h = 0``); `FEVD`, `BayesianFEVD`, and `LPFEVD` share unified axis order `(variable, shock, horizon)`; `HistoricalDecomposition` indexes `(time, variable, shock)`.
- **Set-identification coherence (Fry–Pagan)**: For `:sign`, `:narrative`, and `:arias`, `fevd` and `historical_decomposition` compute the decomposition inside every accepted rotation first and summarize across rotations via (weighted) pointwise medians, rather than taking the FEVD or HD of the non-orthonormal pointwise-median IRF [fry_pagan2011](@cite). Because pointwise medians are not linear, `verify_decomposition` is not required for set-identified median HDs.
- **Bootstrap & column matching**: Under `method=:proxy`, `ci_method=:bootstrap` automatically switches `bootstrap=:iid` to moving-block resampling (`:block`) jointly over `(u_t, z_t)` [jentsch_lunsford2019](@cite). For statistical-identification schemes, bootstrap rotations are column-matched to the point-estimate impact matrix ``L Q_{\text{ref}}`` to prevent sign and permutation flips, recording the relabeling rate in `manifest.settings["relabeled_fraction"]`.
- **Kilian bias correction**: Setting `bias_correct=true` with `ci_method=:bootstrap` estimates the small-sample coefficient bias ``\hat{\Psi} = \mathbb{E}[B^*] - \hat{B}`` via an inner bootstrap, applies stationarity shrinkage so ``\hat{B}_{\text{bc}} = \hat{B} - \delta \hat{\Psi}`` remains stable, recomputes the point IRF from ``\hat{B}_{\text{bc}}``, and corrects each outer replication by the same ``\hat{\Psi}`` [kilian1998](@cite).
- **Typed diagnostics & guards**: Passing `bias_correct=true` without `ci_method=:bootstrap`, requesting `ci_method=:theoretical` on residual-dependent or set-identified methods, requesting `ci_method=:bootstrap` on VECM `method=:svec` (which would freeze the SVEC rotation), or supplying mismatched `shock_names` throws `ArgumentError`; non-orthonormal impact matrices emit an explicit `fevd` orthogonality warning pointing to [`generalized_fevd`](@ref); total identification failure across posterior draws throws `IdentificationError`.

## References

- [arias_rubio_ramirez_waggoner2018](@cite)
- [fry_pagan2011](@cite)
- [jentsch_lunsford2019](@cite)
- [kilian1998](@cite)
- [kilian_lutkepohl2017](@cite)
- [lutkepohl2005](@cite)
- [pesaran_shin1998](@cite)
- [sims1980](@cite)
- [uhlig2005](@cite)

**See also**: [VAR & Bayesian VAR](@ref var_bvar), [VECM & Panel VAR](@ref vecm_pvar), [Structural Identification](@ref svar_identification), [Statistical Identification](@ref statistical_identification), [Local Projections](@ref local_projections), [Factor Models, Quantile Factors & FAVAR](@ref factor_favar), [Reporting & Tables](@ref reporting_tables), [API Reference](@ref api_page).
