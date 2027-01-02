# [Impulse Response Analysis](@id impulse_responses)

Impulse response functions trace the dynamic path of every endogenous variable following a one-time structural innovation across horizons ``h = 0, 1, \dots, H``. In `MacroEconometricModels.jl`, the single generic verb [`irf`](@ref) dispatches uniformly across reduced-form and Bayesian VARs, VECMs, Local Projections, FAVARs, and Structural Dynamic Factor Models with deterministic bootstrap, theoretical asymptotic, and posterior credible uncertainty bands.

## Syntax

```julia
# Frequentist VAR impulse responses with optional bootstrap or theoretical bands
ir = irf(model::VARModel, horizon;
         method=:cholesky, ci_method=:none, n_boot=200, conf_level=0.68,
         stationary_only=false, bootstrap=:iid, block_length=0,
         wild_dist=:rademacher, dof_adjust=true, bias_correct=false, bias_reps=0,
         normalize=nothing, shock_size=nothing, max_draws=1000,
         set_inference=:none, shock_names=nothing,
         rng=Random.default_rng(), seed=nothing)

# Bayesian VAR posterior impulse responses
ir_b = irf(post::BVARPosterior, horizon;
           method=:cholesky, quantiles=[0.16, 0.5, 0.84],
           point_estimate=:mean, threaded=true, max_draws=1000,
           normalize=nothing, shock_size=nothing, shock_names=nothing)

# Cross-model dispatch and cumulative responses
ir_vecm = irf(vecm::VECMModel, horizon; method=:svec)
ir_slp  = irf(slp::StructuralLP, horizon)
ir_sdfm = irf(sdfm::StructuralDFM, horizon; space=:panel, ci_method=:none, n_boot=200)
ir_cum  = cumulative_irf(ir)
check   = reproduce(ir, model)
```

## Quick Start

Compute Cholesky-identified impulse responses with seeded bootstrap confidence bands on a quarterly US monetary VAR(4) (1969Q1–2007Q4):

```@example irf_ex
using MacroEconometricModels, Random

rng = Xoshiro(202618)
mp = load_example(:mp_shocks)
Y_us = mp.data[37:192, 1:3]
var_names = ["ygap", "infl", "ffr"]
m_var = estimate_var(Y_us, 4; varnames=var_names)

ir_var = irf(m_var, 12; method=:cholesky, ci_method=:bootstrap, n_boot=40, seed=101)
report(ir_var)
```

Compute posterior impulse responses from a Minnesota-prior Bayesian VAR on the same sample:

```@example irf_ex
post_bvar = estimate_bvar(Y_us, 4; n_draws=60, prior=:minnesota,
                          hyper=MinnesotaHyperparameters(; tau=2.0),
                          varnames=var_names, rng=rng)

ir_bvar = irf(post_bvar, 12; method=:cholesky, quantiles=[0.16, 0.5, 0.84])
report(ir_bvar)
```

## Model Specification

For a covariance-stationary ``n``-variable VAR(``p``) with reduced-form moving-average representation ``y_t = \mu + \sum_{h=0}^{\infty} \Phi_h u_{t-h}`` and innovation covariance ``\Sigma = \mathbb{E}[u_t u_t']``, a structural identification supplies an impact matrix ``B_0 = L Q`` mapping mutually orthogonal unit-variance structural shocks ``\varepsilon_t = B_0^{-1} u_t`` into the observables [sims1980](@cite), [kilian_lutkepohl2017](@cite):

```math
\Theta_h = \Phi_h B_0 = \Phi_h L Q, \qquad
\Phi_0 = I_n, \qquad
\Phi_h = \sum_{\ell=1}^{\min(p, h)} A_\ell \Phi_{h-\ell}
```

where:
- ``\Phi_h \in \mathbb{R}^{n \times n}`` is the ``h``-step reduced-form moving-average coefficient matrix derived recursively from the estimated lag matrices ``A_1, \dots, A_p``,
- ``L \in \mathbb{R}^{n \times n}`` is the lower-triangular Cholesky factor satisfying ``L L' = \Sigma``,
- ``Q \in \mathcal{O}(n)`` is an orthogonal rotation matrix selected by the chosen identification `method` (`Q = I_n` under recursive Cholesky ordering),
- ``\Theta_{h,ij}`` gives the dynamic response of variable ``i`` at horizon ``h`` to a one-standard-deviation structural shock ``j``, stored at `values[h + 1, i, j]`.

When `normalize=:unit_effect` is paired with `shock_size=(var => val)`, column ``j`` of ``B_0`` is rescaled by ``\text{val} / B_{0,ij}`` so that shock ``j`` moves variable ``i`` by exactly `val` on impact. Cumulative impulse responses satisfy ``\Theta_h^{\text{cum}} = \sum_{s=0}^{h} \Theta_s`` and are computed draw by draw before summarizing quantiles so uncertainty bands preserve cross-horizon coherence.

## Empirical Usage

### Frequentist Bootstrap Inference

Frequentist uncertainty bands support recursive-design residual resampling (`ci_method=:bootstrap`) with independent (`:iid`), wild (`:wild`), or moving-block (`:block`) draws as well as delta-method Gaussian bands (`ci_method=:theoretical`) [lutkepohl2005](@cite). Enabling `bias_correct=true` applies the bootstrap-after-bootstrap small-sample bias correction of [kilian1998](@citet), shrinking bias-adjusted companion roots inside the unit circle when necessary.

```@example irf_ex
ir_bc = irf(m_var, 12; method=:cholesky, ci_method=:bootstrap,
            bootstrap=:wild, wild_dist=:rademacher,
            bias_correct=true, n_boot=30, bias_reps=20, seed=202)
fig_irf_freq = plot_result(ir_bc)
report(ir_bc)
```

![Frequentist structural impulse responses with bootstrap confidence bands](../assets/plots/irf_freq.svg)
![Frequentist structural impulse responses with bootstrap confidence bands (dark)](../assets/plots/irf_freq_dark.svg)

In the quarterly US monetary system (`ygap`, `infl`, `ffr`), a contractionary federal funds rate innovation reduces the output gap over the first four to eight quarters while the policy rate gradually reverts toward baseline [christiano_eichenbaum_evans2005](@cite). Under `method=:proxy`, bootstrap inference automatically upgrades `:iid` to moving-block resampling over `(u_t, z_t)` jointly so proxy correlation structure is preserved [jentsch_lunsford2019](@cite).

### Bayesian Posterior Credible Bands

Passing a [`BVARPosterior`](@ref) propagates parameter and covariance uncertainty across every retained posterior draw into a [`BayesianImpulseResponse`](@ref). The `point_estimate` keyword chooses between posterior `:mean` and `:median`, while `quantiles` specifies the reported credible bands.

```@example irf_ex
ir_bvar_med = irf(post_bvar, 12; method=:cholesky,
                  point_estimate=:median, quantiles=[0.05, 0.5, 0.95])
fig_irf_bvar = plot_result(ir_bvar_med)
report(ir_bvar_med)
```

![Bayesian structural impulse responses with posterior credible bands](../assets/plots/irf_bayesian.svg)
![Bayesian structural impulse responses with posterior credible bands (dark)](../assets/plots/irf_bayesian_dark.svg)

Comparing the posterior median against the frequentist VAR confirms that Minnesota shrinkage damps long-horizon lag noise while preserving the peak contraction in the output gap. Whenever identification filters out draws under sign or narrative restrictions, `n_effective` and `n_failed` record exact Monte Carlo acceptance accounting [arias_rubio_ramirez_waggoner2018](@cite).

### Shock Normalization

Policy experiments often scale shocks to a fixed impact unit—such as a 100-basis-point federal funds rate increase—rather than one sample standard deviation. Setting `normalize=:unit_effect` with `shock_size=("ffr" => 1.0)` rescales the policy shock cleanly, and [`cumulative_irf`](@ref) aggregates period-by-period changes into cumulative level paths.

```@example irf_ex
ir_unit = irf(m_var, 12; method=:cholesky, normalize=:unit_effect,
              shock_size=("ffr" => 1.0), ci_method=:theoretical)
ir_cum  = cumulative_irf(ir_unit)
report(ir_cum)
```

For seeded frequentist bootstrap runs, `reproduce(ir_var, m_var)` re-executes the stored `ReproManifest` seed and verifies bit-identical replication across thread counts.

### Structural VECM Dispatch

On a cointegrated [`VECMModel`](@ref), `irf(m_vecm, horizon; method=:svec)` maps the system into its Beveridge–Nelson permanent–transitory structural decomposition automatically:

```@example irf_ex
dk = load_example(:denmark)
m_vecm = estimate_vecm(dk.data[:, 1:3], 2; rank=1, varnames=["LRM", "LRY", "LPY"])

ir_vecm = irf(m_vecm, 10; method=:svec)
report(ir_vecm)
```

Permanent shocks shift cointegrated levels persistently toward new long-run equilibria, whereas transitory shocks die out along the error-correction adjustment path.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:cholesky` | Identification rule (`:cholesky`, `:sign`, `:narrative`, `:long_run`, `:proxy`, `:ab`, `:max_share`, `:arias`, `:svec`, or statistical identification). |
| `ci_method` | `Symbol` | `:none` | Frequentist VAR uncertainty band method (`:none`, `:bootstrap`, or `:theoretical`). |
| `n_boot` | `Int` | `200` | Number of bootstrap or theoretical simulation replications (`500` on `LPModel`). |
| `conf_level` | `Real` | `0.68` | Nominal interval coverage (`DEFAULT_CI_MACRO`). |
| `stationary_only` | `Bool` | `false` | Discard non-stationary bootstrap draws (`\|λ_max\| >= 1`) using deterministic batched seeding. |
| `bootstrap` | `Symbol` | `:iid` | Residual resampling scheme (`:iid`, `:wild`, or `:block`; upgraded to `:block` under `:proxy`). |
| `block_length` | `Int` | `0` | Moving-block length when `bootstrap === :block` (`0` selects `ceil(T^(1/3))`). |
| `wild_dist` | `Symbol` | `:rademacher` | Wild multiplier distribution (`:rademacher` or `:mammen`). |
| `dof_adjust` | `Bool` | `true` | Center residuals and apply Stine (1987) `sqrt(T_fin / (T_fin - k))` degrees-of-freedom rescaling when resampling residuals (never applied to proxy instruments). |
| `bias_correct` | `Bool` | `false` | Enable Kilian bootstrap-after-bootstrap small-sample bias correction (requires `ci_method=:bootstrap`). |
| `bias_reps` | `Int` | `0` | Inner bootstrap replications for bias estimation (`0` reuses `n_boot`). |
| `normalize` | `Union{Nothing,Symbol}` | `nothing` | Shock scale (`:unit_variance` default, or `:unit_effect` paired with `shock_size`). |
| `shock_size` | `Union{Nothing,Pair}` | `nothing` | Target `variable => value` impact scaling when `normalize === :unit_effect`. |
| `max_draws` | `Int` | `1000` | Maximum orthogonal rotation draws for set-identified methods (`:sign`, `:narrative`, `:arias`). |
| `set_inference` | `Symbol` | `:none` | Set to `:bootstrap_x_rotations` to combine parameter bootstrap draws with set-identified rotations. |
| `quantiles` | `Vector{<:Real}` | `[0.16, 0.5, 0.84]` | Credible quantile levels reported on `BVARPosterior` and set-identified posteriors. |
| `point_estimate` | `Symbol` | `:mean` | Posterior central tendency (`:mean` or `:median`) on `BVARPosterior`. |
| `threaded` | `Bool` | `true` | Parallelize posterior draws with thread-count-invariant `Xoshiro` sub-seeds. |
| `shock_names` | `Union{Nothing,Vector{String}}` | `nothing` | Custom shock labels (defaults to variable names or generic shock labels). |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Deterministic integer seed recorded in `ReproManifest` for `reproduce`. |

## Stored Results

| Result Type | Key Fields | Accessors and Post-Estimation Verbs |
|---|---|---|
| `ImpulseResponse{T}` | `values` (`H×n×n`), `ci_lower`, `ci_upper`, `horizon`, `variables`, `shocks`, `ci_type`, `manifest` | `report`, `plot_result`, `cumulative_irf`, `reproduce`, `point_estimate`, `has_uncertainty`, `uncertainty_bounds`, `long_table`, `save_model` |
| `BayesianImpulseResponse{T}` | `quantiles` (`H×n×n×q`), `point_estimate` (`H×n×n`), `horizon`, `variables`, `shocks`, `quantile_levels`, `n_requested`, `n_effective`, `n_failed` | `report`, `plot_result`, `cumulative_irf`, `point_estimate`, `has_uncertainty`, `uncertainty_bounds`, `long_table`, `save_model` |

All impulse response arrays use axis order `(horizon, variable, shock)` where index `1` corresponds to contemporaneous impact ``h = 0`` and index `h + 1` corresponds to horizon ``h``. Calling `long_table` converts the tensor into a tidy 0-based `time = 0:(H - 1)` `Tables.jl` table.

## Methodology

Recursive-design bootstrap resampling draws centered residual sequences ``\hat{u}_t^*``, simulates synthetic paths from the fitted VAR starting at initial sample observations, re-estimates the VAR on each replication, and re-identifies the impact matrix ``B_0^*`` [kilian_lutkepohl2017](@cite). For non-Gaussian statistical identification schemes, bootstrap columns are matched to the point-estimate impact matrix ``L Q_{\text{ref}}`` via signed Hungarian assignment to eliminate sign and permutation flips, recording the relabeled fraction inside `manifest.settings`.

When `bias_correct=true`, an inner bootstrap estimates the finite-sample bias ``\hat{\Psi} = \mathbb{E}[B^*] - \hat{B}``, rescales ``\hat{\Psi}`` iteratively if ``\hat{B} - \delta\hat{\Psi}`` breaches stationarity, computes the bias-corrected point IRF from ``\hat{B}_{\text{bc}}``, and applies the identical bias shift to every outer bootstrap replication [kilian1998](@cite). For set-identified schemes (`:sign`, `:narrative`, `:arias`), `irf` summarizes the identified set via pointwise median and quantile bounds (`ci_type = :identified_set`).

### Error Diagnostics

- `ArgumentError`: thrown when `horizon < 1`, `conf_level ∉ (0, 1)`, an unsupported `ci_method` token is supplied (on `VARModel`, `FactorModel` `forecast`, or deterministic structural `irf` dispatches accepting `:none` only), `bias_correct=true` is combined with `ci_method != :bootstrap`, `ci_method=:theoretical` is requested on residual-dependent or set-identified methods (while non-`:cholesky`, `stationary_only=true`, or `apply_unit_effect=true` routes through the asymptotic Monte Carlo `:theoretical` simulator), `ci_method=:bootstrap` is requested on VECM `:svec` (which would hold the SVEC rotation fixed across resamples), `normalize=:unit_effect` omits `shock_size`, or `shock_names` length mismatches `n`.
- `IdentificationError`: thrown when zero valid orthogonal rotations satisfy the supplied sign, zero, or narrative restrictions within `max_draws` or when all posterior draws fail identification.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Reduced-Form VAR](@ref var), [Bayesian VAR](@ref bvar), [Zero-Restricted SVAR](@ref svar_zero_restrictions), [Sign-Restricted SVAR](@ref svar_sign_restrictions), [Proxy SVAR](@ref svar_proxy), [Forecast Error Variance Decomposition](@ref variance_decomposition), [Historical Shock Decomposition](@ref historical_decomposition), [Linear Local Projections](@ref lp_standard), [Multivariate Time Series API](@ref api_multivariate).
