# [Factor Models, Quantile Factors & FAVAR](@id factor_favar)

High-dimensional macroeconomic panels compress cross-sectional comovement into a low-dimensional latent factor space for structural inference, tail-risk monitoring, and panel-wide impulse responses. `MacroEconometricModels.jl` unifies static PCA and block-restricted factor models ([`estimate_factors`](@ref)), factor-rank selection and hypothesis tests ([`select_factors`](@ref), [`test_onatski_q`](@ref)), state-space dynamic and spectral generalized dynamic factor models ([`estimate_dynamic_factors`](@ref), [`estimate_gdfm`](@ref), [`estimate_structural_dfm`](@ref)), Quantile Factor Models ([`estimate_qfm`](@ref), [`test_qfm_spanning`](@ref), [`test_qfm_loading_constancy`](@ref)), Factor-Augmented VARs ([`estimate_favar`](@ref)), and Quantile FAVARs ([`estimate_qfavar`](@ref)).

## Syntax

```julia
# 1. Static PCA, block-restricted factors & factor-rank selection
sel   = select_factors(X, max_factors; method=:bai_ng, standardize=true)  # :bai_ng | :ahn_horenstein | :onatski_ed
fm    = estimate_factors(X, r; standardize=true, blocks=nothing, varnames=nothing)
qtest = test_onatski_q(X, k0, k1; bandwidth=nothing, n_blocks=nothing, kernel=:bartlett, standardize=true)
qsel  = select_gdfm_factors(X, max_q; method=:hallin_liska)  # :hallin_liska | :onatski | :bai_ng | :amengual_watson

# 2. Dynamic, Generalized Dynamic & Structural Dynamic Factor Models
dfm   = estimate_dynamic_factors(X, r, p; method=:two_step, standardize=true, max_iter=100, tol=1e-6, diagonal_idio=true)
gdfm  = estimate_gdfm(X, q; standardize=true, bandwidth=0, kernel=:bartlett, r=0,
                      spectral=:lag_window, allow_missing=false, em_max_iter=50, em_tol=1e-4, n_lags_proj=0)
sdfm  = estimate_structural_dfm(X, q; identification=:cholesky, p=:auto, H=40, r=0, method=:fglr,
                                order=nothing, units=:raw, store_all=false, max_draws=1000)
ir_s  = irf(sdfm, horizon; space=:panel, ci_method=:none, n_boot=200, conf_level=0.68)
fv_s  = fevd(sdfm, horizon; space=:panel, view=:time, include_idiosyncratic=false, idio_model=:white)

# 3. Quantile Factor Models (QFM), Spanning & Loading Constancy
qic   = select_qfm_factors(X, r_max, tau=0.5; method=:iqr, threshold_scale=1.0, warn_boundary=true)
qfm   = estimate_qfm(X, r, tau=0.5; standardize=false, robust_scale=true, init=:pca, n_starts=3,
                     max_iter=200, tol=1e-7, method=:iqr, bandwidth=:auto, kernel=:gaussian,
                     cov_type=:none, hac_bandwidth=:auto, n_boot=200, seed=nothing)
qgrid = estimate_qfm(X, r_or_auto, taus; threaded=true, seed=nothing)
span  = test_qfm_spanning(qgrid, pca_or_X; threshold=0.5, r_pca=:auto, criterion=:ic2)
const_t = test_qfm_loading_constancy(qgrid, tau1, tau2; n_boot=299, block_length=0, bootstrap=:block, seed=nothing)

# 4. FAVAR (two-step & Bayesian Gibbs) and Quantile FAVAR (two-step & Variational Bayes)
favar  = estimate_favar(X, Y_key_or_idx, r, p; method=:two_step, panel_varnames=nothing)
bfavar = estimate_favar(X, Y_key_or_idx, r, p; method=:bayesian, n_draws=5000, burnin=1000, seed=nothing)
ir_fp  = irf(favar, horizon; space=:panel, method=:cholesky)

qf_2s  = estimate_qfavar(X, Y_key_or_idx, r, p, [0.10, 0.50, 0.90]; method=:two_step, standardize=true, cov_type=:none)
qf_vb  = estimate_qfavar(X, Y_key_or_idx, r, p, [0.10, 0.50, 0.90]; method=:vb, vb_maxiter=100, vb_tol=1e-4, n_draws=200)
qir    = irf(qf_vb, H; space=:panel, shock=nothing, shock_size=1.0, tau_profile=0.10, ci_method=:credible)
qfc    = forecast(qf_2s, h; space=:panel, rearrange=true)
```

## Quick Start

```@setup fac
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(202606)

sim_df = dgp_dynamic_factors(rng; N=12, T=80, burn=40)
X_fac = sim_df.X

sim_qfm = dgp_quantile_factors(rng; T=60, N=14, location_factors=1, scale_factors=1, nu=4.0)
X_qfm = sim_qfm.X

sim_qf = dgp_qfavar(rng; T=65, N=8, r=1, p=1, n_key=1, nu=4.0, burn=30)
```

Select the static factor rank by Bai–Ng information criteria ([bai_ng2002](@cite)), fit PCA factors and a two-step Dynamic Factor Model, and print the factor summary:

```@example fac
sel = select_factors(X_fac, 4; method=:bai_ng)
fm = estimate_factors(X_fac, sel.r_IC2)
report(fm)
```

Fit a two-step Dynamic Factor Model and test the dynamic factor rank ``H_0: q = 1`` against ``1 < q \le 4`` with Onatski's complex Tracy–Widom test ([onatski2009](@cite)):

```@example fac
dfm = estimate_dynamic_factors(X_fac, 2, 1; method=:two_step)
q_test = test_onatski_q(X_fac, 1, 4)
report(q_test)
```

Fit a spectral GDFM and an FGLR Structural DFM on the same panel:

```@example fac
gdfm = estimate_gdfm(X_fac, 2; r=2)
(gdfm_q = gdfm.q, gdfm_r = gdfm.r, mean_common_share = round(mean(common_variance_share(gdfm)); digits=3))
```

```@example fac
sdfm = estimate_structural_dfm(gdfm; identification=:cholesky, p=1, H=8)
(sdfm_r = sdfm.r, shock_var_share = round(sdfm.shock_variance_share; digits=3))
```

## Specification & Usage

### Static, Dynamic, Generalized & Structural Factor Models

Static and state-space dynamic factor models ([bai_ng2002](@cite), [stock_watson2002](@cite)) decompose a standardized ``T \times N`` panel into ``r`` latent factors ``F_t`` following a VAR(``p``) and idiosyncratic disturbances ``e_t``, whereas the Generalized Dynamic Factor Model ([forni_hallin_lippi_reichlin2000](@cite), [forni_hallin_lippi_reichlin2005](@cite)) allows infinite dynamic lag polynomials driven by ``q \le r`` pervasive shocks ``u_t``:

```math
X_t = \Lambda F_t + e_t, \qquad F_t = \sum_{\ell=1}^{p} A_\ell F_{t-\ell} + \eta_t, \qquad
\text{GDFM: } X_t = \chi_t + \xi_t = B(L)\, u_t + \xi_t
```

where:
- ``X_t \in \mathbb{R}^{N}`` is the panel observation vector at date ``t``,
- ``\Lambda \in \mathbb{R}^{N \times r}`` are factor loadings normalized with ``F' F / T = I_r`` and orthogonal loading columns (or zero-masked across named blocks when `blocks::Dict{Symbol,Vector{Int}}` is supplied to [`estimate_factors`](@ref)),
- ``A_1, \dots, A_p \in \mathbb{R}^{r \times r}`` govern factor transition dynamics estimated by `:two_step` (PCA + VAR) or `:em` (Kalman smoother maximum likelihood),
- ``\chi_t`` and ``\xi_t`` are the GDFM common and weakly correlated idiosyncratic components recovered via lag-window spectral eigendecomposition (`estimate_gdfm`, with optional EM-spectral missing-data imputation `allow_missing=true`, band-pass extraction [`bandpass_gdfm`](@ref), and real-time [`eurocoin_indicator`](@ref)).

![Static PCA factor extraction and explained variance scree diagnostics](assets/plots/model_factor_static.svg)
![Static PCA factor extraction and explained variance scree diagnostics (dark)](assets/plots/model_factor_static_dark.svg)

To determine static rank ``r`` and dynamic rank ``q``, combine [`select_factors`](@ref) (`:bai_ng`, `:ahn_horenstein` [ahn_horenstein2013](@cite), `:onatski_ed` [onatski2010](@cite)) with [`test_onatski_q`](@ref) and [`select_gdfm_factors`](@ref) (`:hallin_liska` [hallin_liska2007](@cite), `:bai_ng` [bai_ng2007](@cite), `:amengual_watson` [amengual_watson2007](@cite)). Passing the panel or GDFM into [`estimate_structural_dfm`](@ref) identifies structural shocks under `:fglr` ([forni_giannone_lippi_reichlin2009](@cite), static PCA + VAR + rank-``q`` residual reduction) or `:fhlz` ([forni_hallin_lippi_zaffaroni2015](@cite), block-VAR singular representation) and maps impulse responses to all ``N`` observables via `irf(sdfm, H; space=:panel)` (variants [`estimate_gdfm_fhlz`](@ref), [`estimate_gdfm_i1`](@ref), and [`estimate_tv_gdfm`](@ref) handle infinite-lag, ``I(1)`` cointegrated, and time-varying panels).

![Dynamic spectral eigenvalues across frequencies in a Generalized Dynamic Factor Model](assets/plots/gdfm_eigenvalues.svg)
![Dynamic spectral eigenvalues across frequencies in a Generalized Dynamic Factor Model (dark)](assets/plots/gdfm_eigenvalues_dark.svg)

![Structural Dynamic Factor Model panel-wide structural impulse responses](assets/plots/sdfm_irf.svg)
![Structural Dynamic Factor Model panel-wide structural impulse responses (dark)](assets/plots/sdfm_irf_dark.svg)

Block-restricted PCA (`blocks` argument on [`estimate_factors`](@ref)), eigenvalue-ratio and edge-distribution static selectors ([`ahn_horenstein`](@ref), [`onatski_ed`](@ref)), dynamic-rank criteria ([`bai_ng_q`](@ref)), and frequency-band extraction ([`bandpass_gdfm`](@ref)) run directly on the same panel:

```@example fac
ah = select_factors(X_fac, 4; method=:ahn_horenstein)
ed = select_factors(X_fac, 4; method=:onatski_ed)
fm_blk = estimate_factors(X_fac, 2; blocks=Dict(:real => collect(1:6), :nominal => collect(7:12)))
bp = bandpass_gdfm(gdfm, (2π / 32, 2π / 6))
(r_er = ah.r_er, r_gr = ah.r_gr, r_ed = ed.r_ed,
 blk_names = fm_blk.block_names,
 mean_bc_share = round(mean(bp.variance_share); digits=3))
```

All three static rank selectors agree on ``r = 2`` factors, block restrictions separate loadings across named variable blocks with zero cross-block spillovers, and `bandpass_gdfm` isolates the business-cycle variance share of the common component.

### Quantile Factor Models (QFM)

Standard PCA captures only conditional-mean comovement and misses volatility or tail-asymmetry factors that appear strictly away from the median. Following [chen_dolado_gonzalo2021](@cite), [`estimate_qfm`](@ref) models the conditional ``\tau``-quantile of every series by a bilinear factor structure minimized under the asymmetric check loss ``\rho_\tau(u) = u(\tau - \mathbf{1}\{u < 0\})`` via exact alternating interior-point quantile regressions (`method=:iqr`) or convolution-smoothed L-BFGS (`method=:smoothed_iqr`, [he_kong_yu_zhang2022](@cite)):

```math
Q_\tau(X_{it} \mid f_t) = \lambda_i(\tau)' f_t(\tau), \qquad
\frac{1}{T} F(\tau)' F(\tau) = I_{r(\tau)}, \qquad
\frac{1}{N} \Lambda(\tau)' \Lambda(\tau) = \mathrm{diag}\!\bigl(\sigma_1^2(\tau) \ge \dots \ge \sigma_{r(\tau)}^2(\tau)\bigr)
```

where:
- ``\tau \in (0, 1)`` is the quantile level (scalar for a single [`QuantileFactorModel`](@ref) or vector for a [`QuantileFactorGrid`](@ref)),
- ``f_t(\tau) \in \mathbb{R}^{r(\tau)}`` and ``\lambda_i(\tau) \in \mathbb{R}^{r(\tau)}`` are quantile-specific factors and loadings whose rank ``r(\tau)`` can vary across the distribution (selected automatically by [`select_qfm_factors`](@ref) via rank-minimization ``P_{NT}`` or check-loss `IC1`–`IC3`),
- ``\sigma_j^2(\tau)`` measures the cross-sectional strength of quantile factor ``j``.

Two formal tests separate tail-specific factors from mean factors: [`test_qfm_spanning`](@ref) regresses each ``\hat{F}_k(\tau)`` on conditional-mean PCA factors (reporting OLS ``R^2``, Koenker–Machado ``R^1(\tau)``, canonical correlations, and `unspanned` tail flags), while [`test_qfm_loading_constancy`](@ref) tests ``H_0: \mathrm{span}(\Lambda(\tau_1)) = \mathrm{span}(\Lambda(\tau_2))`` using the Frobenius projection residual ``\|(I - P_{\hat{\Lambda}(\tau_2)}) \hat{\Lambda}(\tau_1)\|_F^2`` with a recentered moving-block or wild-panel bootstrap. Distributional forecasting (`growth_at_risk`) and interactive fixed-effect panels (`estimate_panel_qfm`) extend QFM directly to macro tail risk.

```@example fac
qgrid = estimate_qfm(X_qfm, 2, [0.15, 0.50, 0.85];
                     method=:smoothed_iqr, n_starts=1, max_iter=35, seed=11)
(taus = qgrid.taus, r_by_tau = qgrid.r_by_tau)
```

```@example fac
span = test_qfm_spanning(qgrid; r_pca=1)
report(span)
```

```@example fac
const_test = test_qfm_loading_constancy(qgrid, 0.15, 0.50;
                                        n_boot=10, max_iter=20, seed=22)
report(const_test)
```

Because `X_qfm` embeds a volatility factor active at ``\tau \in \{0.15, 0.85\}`` but silent at the symmetric median ``\tau = 0.50``, the second tail factor exhibits low OLS ``R^2`` on the single PCA factor (`unspanned`) and `test_qfm_loading_constancy` detects the loading-subspace shift between the lower tail and median.

### FAVAR & Quantile FAVAR (QFAVAR)

A Factor-Augmented VAR ([bernanke_boivin_eliasz2005](@cite)) augments observed policy or key indicators ``Y_{\text{key},t}`` with latent factors ``\tilde{F}_t`` extracted from ``X_t`` after purging ``Y_{\text{key},t}`` (eliminating double-counting while retaining the direct measurement channel ``\Lambda_y Y_{\text{key},t}`` for panel mappings). Passing `method=:bayesian` runs a Carter–Kohn FFBS Gibbs sampler with BBE anchor normalization ``\Lambda[\text{anchor}, :] = I_r``, ``\Lambda_y[\text{anchor}, :] = 0`` (placing ``r`` informative slow-moving non-key columns first in `X`).

To capture state- and tail-dependent monetary or financial transmission across the entire panel, [`estimate_qfavar`](@ref) implements the Quantile FAVAR of [korobilis_schroder2025](@cite) with both `:two_step` (QFM + BBE purging + recursive [`QuantileVARModel`](@ref) [chavleishvili_manganelli2024](@cite)) and `:vb` (Asymmetric Laplace normal-exponential Variational Bayes with Minnesota–Horseshoe shrinkage):

```math
X_t = c(\tau) + \Lambda(\tau)\, \tilde{F}_t(\tau) + \Lambda_y(\tau)\, Y_{\text{key},t} + e_t(\tau), \qquad
A_0(\tau)\, z_t = \alpha(\tau) + \sum_{\ell=1}^{p} A_\ell(\tau)\, z_{t-\ell} + u_t(\tau)
```

where:
- ``z_t = [\tilde{F}_t(\tau)',\, Y_{\text{key},t}']' \in \mathbb{R}^{r + n_{\text{key}}}`` stacks purged slow-moving quantile factors ahead of fast observed key series,
- ``A_0(\tau)`` is unit lower-triangular so recursive structural quantile IRFs map cleanly across the panel via `irf(qf, H; space=:panel, tau_profile=...)`,
- multi-step `forecast(qf, h; space=:panel, rearrange=true)` applies quantile rearrangement [chernozhukov_fernandez_val_galichon2010](@cite) to guarantee non-crossing predictive quantiles across `taus`.

```@example fac
favar = estimate_favar(sim_qf.X_panel, [1], 1, 1; method=:two_step)
bfavar = estimate_favar(sim_qf.X_panel, [1], 1, 1; method=:bayesian,
                        n_draws=25, burnin=15, seed=33)
ir_favar_panel = irf(favar, 8; method=:cholesky, space=:panel)
report(favar)
```

![Extracted latent factors in a Factor-Augmented VAR](assets/plots/favar_factors.svg)
![Extracted latent factors in a Factor-Augmented VAR (dark)](assets/plots/favar_factors_dark.svg)

![Panel-wide FAVAR structural impulse responses to a key-variable shock](assets/plots/favar_panel_irf.svg)
![Panel-wide FAVAR structural impulse responses to a key-variable shock (dark)](assets/plots/favar_panel_irf_dark.svg)

```@example fac
qf_2s = estimate_qfavar(sim_qf.X_panel, [1], 1, 1, [0.10, 0.50, 0.90];
                        method=:two_step, seed=44)
qfc = forecast(qf_2s, 4; space=:panel, rearrange=true)
report(qf_2s)
```

```@example fac
qf_vb = estimate_qfavar(sim_qf.X_panel, [1], 1, 1, [0.10, 0.50, 0.90];
                        method=:vb, vb_maxiter=15, n_draws=15, seed=45)
qir_lo = irf(qf_vb, 6; space=:panel, shock=2, tau_profile=0.10,
             ci_method=:credible, seed=46)
(vb_converged = qf_vb.vb_converged,
 qir_panel_size = size(qir_lo.values),
 qfc_rearranged = qfc.rearranged)
```

Both two-step and Variational Bayes QFAVAR preserve exact unit-impact identity on `Y_key_indices` while allowing lower-tail shocks (`tau_profile=0.10`) to propagate asymmetrically through the panel with variational credible bands (`ci_method=:credible`).

## Options

### Static, Dynamic, GDFM & Structural DFM

| Keyword | Type | Default | Description |
|---|---|---|---|
| `standardize` | `Bool` | `true` (`false` in `estimate_qfm`) | Standardize panel columns prior to factor extraction. |
| `blocks` | `Union{Nothing,Dict{Symbol,Vector{Int}}}` | `nothing` | Named variable-index blocks imposing zero loading restrictions in `estimate_factors`. |
| `method` | `Symbol` | `:two_step` (`:fglr` in SDFM; `:iqr` in QFM) | Estimator variant (`:two_step`/`:em` DFM; `:fglr`/`:fhlz` SDFM; `:iqr`/`:smoothed_iqr` QFM; `:two_step`/`:bayesian` FAVAR; `:two_step`/`:vb` QFAVAR). |
| `diagonal_idio` | `Bool` | `true` | Restrict DFM idiosyncratic covariance ``\Sigma_e`` to diagonal (`estimate_dynamic_factors`). |
| `bandwidth` | `Int` | `0` (`nothing` in `test_onatski_q`; `:auto` in QFM) | Lag-window truncation `M` (`0` selects `max(3, round(0.5 * sqrt(T)))` in GDFM). |
| `kernel` | `Symbol` | `:bartlett` (`:gaussian` in QFM) | Spectral lag-window kernel (`:bartlett`, `:parzen`, `:tukey`; `:tukey_hanning` in `test_onatski_q`) or QFM smoothing kernel (`:gaussian`, `:logistic`, `:epanechnikov`). |
| `allow_missing` | `Bool` | `false` | Impute `NaN` entries in `estimate_gdfm` via cross-sectional EM-PCA + EM-spectral iteration. |
| `n_lags_proj` | `Int` | `0` | Past lags stacked in FHLR one-sided projection weights `Z` (`estimate_gdfm`). |
| `identification` | `Symbol` | `:cholesky` | Structural identification rule in `estimate_structural_dfm` (`:cholesky`, `:sign`, `:long_run`, `:proxy`, `:arias`, `:uhlig`, or statistical ID). |
| `units` | `Symbol` | `:raw` | Panel IRF scaling in `estimate_structural_dfm`: `:raw` (original units) or `:standardized`. |
| `restriction_space` | `Symbol` | `:panel` | Space where sign restrictions are evaluated in `estimate_structural_dfm` (`:panel` or `:factor`). |

### QFM, FAVAR & Quantile FAVAR

| Keyword | Type | Default | Description |
|---|---|---|---|
| `robust_scale` | `Bool` | `true` | Use median/IQR scaling instead of mean/SD when `standardize=true` in `estimate_qfm`. |
| `init` | `Symbol` | `:pca` | Start-1 initialization in `estimate_qfm` (`:pca`, `:quantile_svd`, or `:random`). |
| `n_starts` | `Int` | `3` | Multi-start initializations in `estimate_qfm` (starts `2..n_starts` use random orthonormal factors). |
| `cov_type` | `Symbol` | `:none` | Standard-error mode in `estimate_qfm` / `estimate_qfavar` (`:none`, `:asymptotic`, or `:bootstrap`). |
| `hac_bandwidth` | `Union{Symbol,Int}` | `:auto` | Newey–West Bartlett lag truncation for QFM loading SEs (`:auto` or integer `>= 0`). |
| `threshold_scale` | `Real` | `1.0` | Multiplier ``c`` on the CDG rank-minimization threshold ``P_{NT}`` in `select_qfm_factors`. |
| `r_pca` | `Union{Int,Symbol}` | `:auto` | Number of PCA factors compared in `test_qfm_spanning` (`:auto` uses Bai–Ng `criterion`). |
| `bootstrap` | `Symbol` | `:block` | Resampling scheme in `test_qfm_loading_constancy`: `:block` (moving-block) or `:wild` (wild-panel). |
| `n_draws` | `Int` | `5000` (`200` in QFAVAR `:vb`) | Posterior draws kept in Bayesian FAVAR Gibbs or VB QFAVAR. |
| `burnin` | `Int` | `1000` | Discarded Gibbs burn-in sweeps in `estimate_favar(..., method=:bayesian)`. |
| `vb_maxiter` | `Int` | `100` | Maximum Coordinate Ascent Variational Inference iterations per quantile in `estimate_qfavar(..., method=:vb)`. |
| `vb_tol` | `Real` | `1e-4` | Convergence tolerance for CAVI updates in `estimate_qfavar(..., method=:vb)`. |
| `tau_profile` | `Union{Real,AbstractVector{<:Real}}` | `0.10` | Target quantile or horizon-specific quantile path in `irf(::QuantileFAVAR, H)`. |
| `rearrange` | `Bool` | `true` | Apply monotonic quantile rearrangement across `taus` in `forecast(::QuantileFAVAR, h)`. |

## Stored Results

| Result Type | Key Fields | Accessors & Post-Estimation Verbs |
|---|---|---|
| `FactorModel{T}` | `X`, `factors`, `loadings`, `eigenvalues`, `explained_variance`, `cumulative_variance`, `r`, `standardized`, `block_names`, `varnames` | `report`, `plot_result`, `forecast`, `scree_plot_data`, `predict`, `residuals`, `r2`, `nobs`, `dof` |
| `DynamicFactorModel{T}` | `X`, `factors`, `loadings`, `A`, `factor_residuals`, `Sigma_eta`, `Sigma_e`, `r`, `p`, `method`, `converged`, `iterations`, `loglik` | `report`, `forecast`, `companion_matrix_factors`, `is_stationary`, `predict`, `residuals`, `r2`, `aic`, `bic`, `loglikelihood` |
| `GeneralizedDynamicFactorModel{T}` | `X`, `factors`, `common_component`, `idiosyncratic`, `loadings_spectral`, `spectral_density_X`, `spectral_density_chi`, `eigenvalues_spectral`, `frequencies`, `q`, `r`, `Z`, `factors_onesided`, `common_component_onesided` | `report`, `plot_result`, `forecast`, `nowcast`, `historical_decomposition`, `bandpass_gdfm`, `common_variance_share`, `predict`, `residuals` |
| `StructuralDFM{T}` | `gdfm`, `factor_var`, `B0`, `Q`, `identification`, `structural_irf`, `loadings_td`, `K`, `r`, `method`, `static_factors`, `loadings_static`, `shock_variance_share`, `units`, `identified_set`, `manifest` | `irf`, `fevd`, `historical_decomposition`, `forecast`, `report`, `plot_result`, `confint`, `bai_ng_q` |
| `OnatskiQTestResult{T}` / `AhnHorensteinResult{T}` / `OnatskiEDResult{T}` | `statistic`, `pvalue`, `crit_vals`, `k0`, `k1`, `rejected_05` / `er`, `gr`, `r_er`, `r_gr` / `r_ed`, `delta`, `converged` | `report`, `pvalue`, `nobs`, `dof` |
| `QuantileFactorModel{T}` / `QuantileFactorGrid{T}` | `tau`, `factors`, `loadings`, `sigma_sq`, `common_component`, `residuals`, `objective`, `pseudo_r2`, `r`, `method`, `se_loadings`, `se_factors`, `manifest` / `taus`, `models`, `r_by_tau` | `report`, `forecast`, `growth_at_risk`, `test_qfm_spanning`, `test_qfm_loading_constancy`, `predict`, `fitted`, `residuals`, `r2`, `grid[tau=0.10]` |
| `QFMICResult{T}` / `QFMSpanningResult{T}` / `QFMLoadingConstancyTest{T}` | `sigma_sq`, `threshold_PNT`, `r_rank`, `r_IC1..3` / `ols_r2`, `quantile_r1`, `cancor`, `unspanned` / `statistic`, `pvalue`, `boot_stats`, `dof` | `report`, `pvalue`, `nobs`, `dof` |
| `FAVARModel{T}` / `BayesianFAVARPosterior{T}` | `Y`, `p`, `B`, `U`, `Sigma`, `factors`, `loadings`, `Lambda_y`, `Y_key_indices`, `n_factors`, `n_key`, `aic`, `bic`, `loglik` / `B_draws`, `Sigma_draws`, `factor_draws`, `loadings_draws`, `lambda_y_draws`, `manifest` | `irf`, `fevd`, `historical_decomposition`, `forecast`, `to_var`, `report`, `plot_result`, `confint` |
| `QuantileFAVAR{T}` / `VBQuantileFAVARPosterior{T}` | `qvar`, `factors_list` / `factors_mean`, `loadings_list` / `loadings_mean`, `lambda_y_list` / `lambda_y_mean`, `taus`, `Y_key_indices`, `A0_draws`, `B_draws`, `loadings_draws`, `vb_converged`, `manifest` | `irf`, `forecast`, `report`, `nvars`, `nlags`, `nobs`, `effective_nobs` |

## Methods & Formulas

- **Onatski complex ``TW_2`` dynamic rank test**: `test_onatski_q` computes the median across interior frequency blocks in ``(0, \pi)`` of ``\hat{R}_b(k_0, k_1) = \max_{k_0 < i \le k_1} (\hat{\lambda}_{i,b} - \hat{\lambda}_{i+1,b}) / (\hat{\lambda}_{i+1,b} - \hat{\lambda}_{i+2,b})`` and evaluates exact right-tail p-values from tabulated complex Tracy–Widom spacing-ratio quantiles for ``w = k_1 - k_0 \le 15`` (and seeded Dumitriu–Edelman GUE tridiagonal draws for ``w > 15``) [onatski2009](@cite).
- **QFM estimation & standard errors**: `:iqr` alternates monotone batched interior-point quantile regressions with CDG canonical normalization (``F'F / T = I_r``, ``\Lambda'\Lambda / N = \mathrm{diag}(\sigma_j^2)``), while `:smoothed_iqr` optimizes convolution-smoothed check loss via L-BFGS [he_kong_yu_zhang2022](@cite). Setting `cov_type=:asymptotic` computes Powell/Hall–Sheather sandwich SEs with Newey–West HAC adjustment across time; `cov_type=:bootstrap` runs an asymmetric wild quantile bootstrap with orthogonal Procrustes alignment.
- **BBE purging & anchor normalization**: Both two-step and Bayesian FAVAR / QFAVAR separate latent slow factors from observed key series via ``\Lambda_y Y_{\text{key},t}`` so panel responses include both the indirect factor channel ``\Lambda \cdot \mathrm{IRF}_F`` and the direct channel ``\Lambda_y \cdot \mathrm{IRF}_Y``, while key columns in `Y_key_indices` match their exact VAR/QVAR trajectories.
- **Typed diagnostics & guards**: Invalid factor ranks (`r > min(T, N)` or `r < q`), `tau ∉ (0, 1)`, singular BBE anchor loading blocks in Bayesian FAVAR, insufficient observations for QVAR(`p`), or supplying identification overrides (`method`, `check_func`) to post-estimation `irf`/`fevd`/`historical_decomposition` on `StructuralDFM` throw descriptive `ArgumentError` or `DimensionMismatch`; non-convergent EM/IQR/CAVI fits or near-unit-root factor VAR roots (`|λ_max| >= 0.999`) emit explicit warnings.

## References

- [ahn_horenstein2013](@cite)
- [amengual_watson2007](@cite)
- [bai_ng2002](@cite)
- [bai_ng2007](@cite)
- [bernanke_boivin_eliasz2005](@cite)
- [chavleishvili_manganelli2024](@cite)
- [chen_dolado_gonzalo2021](@cite)
- [chernozhukov_fernandez_val_galichon2010](@cite)
- [forni_giannone_lippi_reichlin2009](@cite)
- [forni_hallin_lippi_reichlin2000](@cite)
- [forni_hallin_lippi_reichlin2005](@cite)
- [forni_hallin_lippi_zaffaroni2015](@cite)
- [hallin_liska2007](@cite)
- [he_kong_yu_zhang2022](@cite)
- [korobilis_schroder2025](@cite)
- [onatski2009](@cite)
- [onatski2010](@cite)
- [stock_watson2002](@cite)

**See also**: [VAR & Bayesian VAR](@ref var_bvar), [Impulse Responses, FEVD & Historical Decomposition](@ref innovation_accounting), [Mixed-Frequency Nowcasting & News Decomposition](@ref nowcasting), [Spectral Analysis & Periodograms](@ref spectral), [API Reference](@ref api_page).
