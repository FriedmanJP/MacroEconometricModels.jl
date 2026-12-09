# [Non-Gaussian, Heteroskedastic & SVARMA Identification](@id statistical_identification)

When reduced-form VAR innovations exhibit non-Gaussianity or time-varying volatility, statistical structure alone identifies the structural impact matrix ``B_0`` up to column permutation and sign without imposing potentially controversial zero or sign restrictions [comon1994, rigobon2003, lanne_meitz_saikkonen2017, gourieroux_monfort_renne2017, lewis2025](@cite). This page documents independent component analysis (ICA) and non-Gaussian maximum/pseudo-maximum likelihood (`identify_fastica`, `identify_jade`, `identify_sobi`, `identify_dcov`, `identify_hsic`, `identify_cvm`, `identify_nongaussian_ml`, `estimate_lms_svar`, `identify_gmm_moments`), non-fundamental strong SVARMA estimation and fundamentalness testing (`estimate_svarma`, `test_fundamentalness`, `test_sufficient_information`), heteroskedastic and volatility-based identification (`identify_external_volatility`, `identify_markov_switching`, `identify_garch`, `identify_smooth_transition`, `identify_lewis_tvv`, `identify_sv_svar`), and formal identifiability and overidentification diagnostics.

## Syntax

```julia
# Non-Gaussian ICA, distance/kernel dependence, ML/PML, and higher-moment GMM
r_ica  = identify_fastica(model; contrast=:logcosh, approach=:deflation,
                          max_iter=200, tol=1e-6, seed=nothing, rng=Random.default_rng())
r_jade = identify_jade(model; max_iter=100, tol=1e-6)
r_sobi = identify_sobi(model; lags=1:12, max_iter=100, tol=1e-6)
r_dcov = identify_dcov(model; max_iter=200, tol=1e-6)
r_hsic = identify_hsic(model; kernel=:gaussian, sigma=1.0, max_iter=200, tol=1e-6,
                       seed=nothing, rng=Random.default_rng())
r_cvm  = identify_cvm(model; max_iter=200, n_starts=3, tol=1e-6,
                      rng=Random.default_rng(), seed=nothing)
r_ml   = identify_nongaussian_ml(model; distribution=:student_t, asymmetric=false,
                                 max_iter=500, tol=1e-6, cov_type=:auto, n_starts=5,
                                 rng=Random.default_rng(), seed=nothing)
r_gmm  = identify_gmm_moments(model; moments=:both, weighting=:two_step, cov_type=:sandwich,
                              hac=true, bandwidth=0, max_iter=100, n_starts=1,
                              rng=Random.default_rng(), seed=nothing)

# Non-fundamental strong SVARMA, Blaschke regimes, and fundamentalness tests
svarma = estimate_svarma(Y, p, q; method=:pml, distribution=:student_t, k_iv=p + 3,
                         cov_type=:auto, max_iter=500, tol=1e-6, n_starts=3,
                         varnames=nothing, shock_names=nothing,
                         rng=Random.default_rng(), seed=nothing)
sh_ma  = ssvarma_filter_shocks(svarma; tol=1e-8)
reg    = fundamentalness_regime(svarma.Theta, svarma.C; tol=1e-8)
bl_all = blaschke_representations(svarma.Theta, svarma.C; tol=1e-8)
ft     = test_fundamentalness(model; max_lag=6, moments=[:skew, :kurt], n_boot=499,
                              rng=Random.default_rng(), seed=nothing)
si     = test_sufficient_information(model, X_panel; r_max=4, p_f=4)

# Heteroskedastic, regime-switching, GARCH, Lewis TVV, and stochastic-volatility SVAR
r_ext  = identify_external_volatility(model, regime_indicator; regimes=2)
r_ms   = identify_markov_switching(model; n_regimes=2, max_iter=500, tol=1e-6,
                                   n_starts=5, rng=Random.default_rng(), seed=nothing)
r_gar  = identify_garch(model; max_iter=500, tol=1e-6)
r_st   = identify_smooth_transition(model, transition_var; max_iter=500, tol=1e-6)
r_tvv  = identify_lewis_tvv(model; K=5, lags=1:K, weighting=:two_step, hac=true,
                            bandwidth=0, n_starts=10, max_iter=100,
                            rng=Random.default_rng(), seed=nothing)
r_sv   = identify_sv_svar(model; hetero=trues(n), smoother=:ksc, max_iter=500, tol=1e-3,
                          b_iter=5, gibbs_burn=5, gibbs_draws=100, init=:ols_chol,
                          phi_init=0.9, s_init=0.2, theta_grid=12, c=1e-5,
                          rng=Random.default_rng(), seed=nothing)

# Gaussianity, independence, variance-distinctness, and overidentification tests
g_chk  = test_shock_gaussianity(result)
g_cnt  = test_gaussian_shock_count(result; alpha=0.05)
lr_ng  = test_gaussian_vs_nongaussian(model; distribution=:student_t)
ind_t  = test_shock_independence(result; max_lag=10, seed=nothing, rng=Random.default_rng())
oid_t  = test_overidentification(model, result; restrictions=nothing, n_boot=999,
                                 seed=nothing, rng=Random.default_rng())
lam_t  = test_lambda_distinct(result; pairs=:all)
res_t  = test_restrictions(result, zero_mask)
```

## Quick Start

```@setup stat_id
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(202607)
A2 = [0.45 0.10; 0.15 0.40]
B2 = [1.0 0.35; -0.45 1.0]
ng_sim = dgp_nongaussian_var(rng; A=A2, B0=B2, dist=:student_t, nu=4.5, T=120, burn=40)
var_ng = estimate_var(ng_sim.Y, 1; varnames=["y1", "y2"])

het_sim = dgp_heteroskedastic_var(rng; A=A2, B0=B2, kind=:external,
                                  Lambda=diagm([1.0, 4.5]), T=108, burn=30)
var_het = estimate_var(het_sim.Y, 1; varnames=["y1", "y2"])
var_het60 = estimate_var(het_sim.Y[1:60, :], 1; varnames=["y1", "y2"])
reg_ind = het_sim.path[2:60]

ma_sim = dgp_ssvarma(rng; T=100, burn=30, dist=:student_t, nu=4.5)
```

Identify independent non-Gaussian shocks via FastICA and Student-``t`` ML, then verify shock non-Gaussianity:

```@example stat_id
ica_res = identify_fastica(var_ng; contrast=:logcosh, max_iter=100, rng=rng)
ml_res  = identify_nongaussian_ml(var_ng; distribution=:student_t, n_starts=1,
                                  max_iter=40, rng=rng)
report(ml_res)
```

## Specification & Usage

### Non-Gaussian ICA, PML/ML, and Higher-Moment GMM

If the structural shocks ``\varepsilon_t = B_0^{-1} u_t`` are mutually independent with unit variance and **at most one** shock is Gaussian, the Darmois–Skitovich theorem guarantees that ``B_0 = L Q`` is globally identified up to signed column permutations [comon1994, lanne_meitz_saikkonen2017, gourieroux_monfort_renne2017](@cite):

```math
u_t = B_0 \varepsilon_t = L Q(\theta) \varepsilon_t, \qquad \ell(B_0, \psi) = \sum_{t=1}^{T_{\mathrm{eff}}} \left[\sum_{j=1}^{n} \log f_j\!\left(e_j' B_0^{-1} u_t; \psi_j\right) - \log |\det B_0|\right]
```

where:
- ``L = \operatorname{chol}(\hat{\Sigma}_u)`` whitens reduced-form residuals into ``z_t = L^{-1} u_t`` and ``Q(\theta) \in SO(n)`` is parameterized by ``n(n - 1)/2`` Givens rotation angles ``\theta``,
- non-parametric ICA estimators maximize negentropy (`identify_fastica` [hyvarinen1999](@cite)), jointly diagonalize fourth-order cumulants (`identify_jade` [cardoso_souloumiac1993](@cite)) or lagged autocovariances (`identify_sobi` [belouchrani1997](@cite)), or minimize empirical dependence via distance covariance (`identify_dcov` [szekely_rizzo_bakirov2007, matteson_tsay2017](@cite)), Hilbert–Schmidt independence criterion (`identify_hsic` [gretton2005](@cite)), or Cramér–von Mises distance (`identify_cvm`),
- parametric ML/PML (`identify_nongaussian_ml`, `identify_student_t`, `identify_mixture_normal`, `identify_pml` with Pearson Type IV, `identify_skew_normal` [azzalini1985](@cite), `estimate_lms_svar`) and higher-moment GMM (`identify_gmm_moments` [keweloh2021](@cite), `estimate_lanne_luoto_gmm` [lanne_luoto2021](@cite)) supply delta-method and Huber–White sandwich standard errors on ``B_0``.

```@example stat_id
jade_res = identify_jade(var_ng; max_iter=50)
sobi_res = identify_sobi(var_ng; lags=1:6, max_iter=50)
dcov_res = identify_dcov(var_ng; max_iter=40)
hsic_res = identify_hsic(var_ng; max_iter=40, rng=rng)
pml_res  = identify_pml(var_ng; n_starts=1, max_iter=40, rng=rng)
(jade_conv=jade_res.converged, dcov_obj=round(dcov_res.objective; digits=5),
 hsic_obj=round(hsic_res.objective; digits=5), pml_ll=round(pml_res.loglik; digits=2))
```

![Non-Gaussian SVAR structural impulse responses](assets/plots/nongaussian_irf.svg)
![Non-Gaussian SVAR structural impulse responses (dark)](assets/plots/nongaussian_irf_dark.svg)

Non-Gaussian ML and PML allow direct comparison against the Gaussian reference log-likelihood (`loglik_gaussian`) and supply asymptotic covariance matrices for testing economic zero restrictions (`test_overidentification`, `test_svar_hypothesis`).

### Non-Fundamental Strong SVARMA and Fundamentalness Testing

Under foresight, fiscal news, or information rigidities, structural shocks can be **non-fundamental** (non-invertible) with respect to current and past observables, causing standard finite-order VARs to misestimate impulse responses [lippi_reichlin1994, gourieroux_monfort_renne2020](@cite). `estimate_svarma` identifies and estimates strong non-Gaussian SVARMA(``p, q``) models across all Blaschke root-flipped regimes using Schur-based forward/backward shock filtering:

```math
y_t = \mu + \sum_{k=1}^{p} \Phi_k y_{t-k} + \varepsilon_t + \sum_{j=1}^{q} \Theta_j \varepsilon_{t-j}, \qquad \varepsilon_t = C \eta_t, \qquad \ell_{\mathrm{GMR}} = \sum_{t} \sum_{i=1}^{n} \log f_i(\eta_{i,t}) - T_{\mathrm{eff}}\!\left(\log|\det C| + \sum_{|\lambda_m(\Theta)| > 1} \log|\lambda_m(\Theta)|\right)
```

where:
- ``\Phi_k, \Theta_j \in \mathbb{R}^{n \times n}`` are autoregressive and moving-average lag matrices,
- ``\lambda_m(\Theta)`` are the companion eigenvalues of the MA polynomial (`ma_eigenvalues`), classifying the system via `fundamentalness_regime` into `:fundamental` (all ``|\lambda| < 1``), `:mixed` (both inside and outside the unit disk), or `:purely_nonfundamental` (all ``|\lambda| > 1``),
- `blaschke_representations` enumerates all second-order-equivalent Blaschke flips whose non-Gaussian likelihoods differ strictly, `ssvarma_filter_shocks` recovers filtered shocks ``\hat{\eta}_t`` via ordered real Schur decoupling, `test_fundamentalness` runs the Chen–Choi–Escanciano higher-moment martingale-difference test [chen_choi_escanciano2017](@cite), and `test_sufficient_information` runs the Forni–Gambetti principal-component orthogonality test against an external panel ``X_t`` [forni_gambetti2014](@cite).

```@example stat_id
svarma_fit = estimate_svarma(ma_sim.Y, 1, 1; method=:gmm, max_iter=8,
                             varnames=["y1", "y2"], rng=rng)
report(svarma_fit)
```

```@example stat_id
var_ma = estimate_var(ma_sim.Y, 2)
ft_res = test_fundamentalness(var_ma; max_lag=3, n_boot=19, rng=rng)
X_ext = hcat(ma_sim.Y, randn(rng, size(ma_sim.Y, 1), 6))
si_res = test_sufficient_information(var_ma, X_ext; r_max=2, p_f=2)
(regime=svarma_fit.regime, fund_pval=round(ft_res.pvalue; digits=4),
 suff_F_pval=round(si_res.pvalue; digits=4),
 suff_wald_pval=round(si_res.wald_pvalue; digits=4))
```

Using `method=:pml` or `:ml` searches every distinct Blaschke basin initialized from two-step 2SLS-GMM (`method=:gmm`) to pin down the unique non-fundamental root configuration supported by third- and fourth-order shock dynamics.

### Heteroskedastic and Volatility-Based Identification

Even when structural shocks are conditionally Gaussian, independent variation in shock variances ``\Lambda_t = \operatorname{diag}(\lambda_{1,t}, \ldots, \lambda_{n,t})`` identifies ``B_0`` whenever the variance ratios across shocks are pairwise distinct [rigobon2003, sentana_fiorentini2001, normandin_phaneuf2004, lanne_lutkepohl2008, lutkepohl_netsunajev2017, lewis2021, bertsche_braun2022](@cite):

```math
u_t = B_0 \varepsilon_t, \qquad \operatorname{Var}(\varepsilon_t \mid \mathcal{F}_{t-1}) = \Lambda_t, \qquad \Sigma_t = B_0 \Lambda_t B_0'
```

where:
- **External regimes** (`identify_external_volatility`, Rigobon 2003 / Lanne–Lütkepohl–Maciejowska 2010) jointly diagonalize sample covariances across ``K`` known volatility regimes `regime_indicator`,
- **Markov switching** (`identify_markov_switching`) fits a ``K``-regime EM model with smoothed regime probabilities ``P(s_t = k \mid U_{1:T})`` and Markov transition matrix,
- **GARCH** (`identify_garch`) and **smooth transition** (`identify_smooth_transition`) parameterize ``\Lambda_t`` through univariate GARCH(1, 1) recursions or a logistic function ``G(s_t) = [1 + \exp(-\gamma(s_t - c)/\sigma_s)]^{-1}``,
- **Time-varying volatility GMM** (`identify_lewis_tvv`, Lewis 2021) requires no parametric variance law, exploiting ``\mathbb{E}[(\varepsilon_{i,t}^2 - 1)(\varepsilon_{j,t-k}^2 - 1)] = 0`` for ``i \neq j, k \in \text{lags}``,
- **Stochastic-volatility SVAR** (`identify_sv_svar` / `estimate_sv_svar`, Bertsche–Braun 2022) jointly estimates ``(B, A, \mu, \rho, \sigma)`` via KSC-mixture EM smoothing over latent AR(1) log-volatilities.

```@example stat_id
ext_res = identify_external_volatility(var_het60, reg_ind; regimes=2)
report(ext_res)
```

```@example stat_id
ms_res  = identify_markov_switching(var_het60; n_regimes=2, n_starts=1, max_iter=8, rng=rng)
tvv_res = identify_lewis_tvv(var_het; K=2, n_starts=1, max_iter=8, rng=rng)
sv_res  = identify_sv_svar(var_het; max_iter=3, gibbs_draws=8, gibbs_burn=2,
                           theta_grid=4, rng=rng)
(ms_conv=ms_res.converged, ms_lam=round.(ms_res.Lambda[2]; digits=2),
 tvv_weak=tvv_res.weak_id, sv_iters=sv_res.iters)
```

```@example stat_id
gar_res = identify_garch(var_het60; max_iter=5)
(gar_conv=gar_res.converged, gar_ll=round(gar_res.loglik; digits=2),
 gar_B0_diag=round.(diag(gar_res.B0); digits=3))
```

```@example stat_id
st_res = identify_smooth_transition(var_het60, collect(1.0:effective_nobs(var_het60)); max_iter=5)
(st_gamma=round(st_res.gamma; digits=3), st_thresh=round(st_res.threshold; digits=1),
 st_lam=round.(st_res.Lambda[2]; digits=2))
```

![Markov-switching SVAR smoothed volatility regime probabilities](assets/plots/ms_regime_probs.svg)
![Markov-switching SVAR smoothed volatility regime probabilities (dark)](assets/plots/ms_regime_probs_dark.svg)

Always verify `tvv_res.weak_id == false` on `identify_lewis_tvv` and run `test_lambda_distinct` on regime-based estimators before interpreting structural IRFs.

### Identifiability, Gaussianity, and Structural Overidentification Tests

Statistical identification relies on testable distributional premises. `normality_summary` checks reduced-form multivariate normality (`test_jarque_bera`, `test_mardia`, `test_doornik_hansen`, `test_henze_zirkler` [jarque_bera1980, mardia1970, doornik_hansen2008, henze_zirkler1990](@cite)); post-identification tests verify per-shock non-Gaussianity (`test_shock_gaussianity`, `test_gaussian_shock_count`), LR gain over Gaussianity (`test_gaussian_vs_nongaussian`), shock independence (`test_shock_independence`), pairwise distinct variance ratios (`test_lambda_distinct`), bootstrap column-label stability (`test_label_stability`), and overidentifying zero restrictions on ``B_0`` (`test_overidentification`, `test_restrictions`, `test_svar_hypothesis`):

```@example stat_id
g_test   = test_shock_gaussianity(ml_res)
g_count  = test_gaussian_shock_count(ml_res; alpha=0.05)
ind_test = test_shock_independence(ml_res; max_lag=2, rng=rng)
lam_test = test_lambda_distinct(ext_res)
oid_test = test_overidentification(var_ng, ml_res; restrictions=[NaN 0.0; NaN NaN])
report(g_test)
```

Rejection of Gaussianity across at least ``n - 1`` shocks (`g_count.identified == true`) combined with non-rejection of `test_shock_independence` confirms statistical identification, allowing `test_overidentification` to test recursive Cholesky or structural exclusion restrictions directly against the data.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `contrast` | `Symbol` | `:logcosh` | FastICA negentropy contrast (`:logcosh`, `:exp`, or `:cube`). |
| `approach` | `Symbol` | `:deflation` | FastICA unmixing strategy (`:deflation` or `:symmetric`). |
| `kernel` | `Symbol` | `:gaussian` | Characteristic kernel in `identify_hsic` (`:gaussian`). |
| `sigma` | `Real` | `1.0` | Kernel bandwidth in `identify_hsic` (`1.0` triggers median-distance heuristic). |
| `distribution` | `Symbol` | `:student_t` | Marginal shock family in `identify_nongaussian_ml` / `estimate_svarma` (`:student_t`, `:mixture_normal`, `:mixture_normal_asym`, `:pml`, `:skew_normal`). |
| `asymmetric` | `Bool` | `false` | Allow non-zero component means in `identify_mixture_normal` / `identify_nongaussian_ml`. |
| `cov_type` | `Symbol` | `:auto` | Asymptotic covariance estimator (`:auto`, `:hessian`, `:sandwich`, `:opg`; defaults to `:sandwich` in `identify_gmm_moments`). |
| `n_starts` | `Int` | `5` | Multi-start initializations in `identify_nongaussian_ml` / `identify_markov_switching` (`3` in `estimate_svarma` / `identify_cvm`, `10` in `identify_lewis_tvv`, `1` in `identify_gmm_moments`). |
| `method` | `Symbol` | `:pml` | SVARMA estimator (`:pml`, `:ml`, or `:gmm`); also selects ICA routine in `test_label_stability` (`:fastica`). |
| `max_lag` | `Int` | `6` | Maximum lag order in `test_fundamentalness` (`10` in `test_shock_independence`). |
| `r_max` | `Int` | `4` | Maximum static principal components tested in `test_sufficient_information`. |
| `p_f` | `Int` | `4` | Number of factor lags in `test_sufficient_information` orthogonality regressions. |
| `regimes` | `Int` | `2` | Number of externally labeled volatility regimes in `identify_external_volatility`. |
| `n_regimes` | `Int` | `2` | Number of latent Markov volatility regimes in `identify_markov_switching`. |
| `K` | `Int` | `5` | Default lag horizon (`lags = 1:K`) for squared-shock cross-autocovariances in `identify_lewis_tvv`. |
| `weighting` | `Symbol` | `:two_step` | GMM weighting matrix in `identify_lewis_tvv` (`:one_step`, `:two_step`, `:cue`) and `identify_gmm_moments` (`:two_step`, `:cue`). |
| `smoother` | `Symbol` | `:ksc` | Log-volatility E-step smoother in `estimate_sv_svar` / `identify_sv_svar` (`:ksc` exact KSC mixture). |
| `b_iter` | `Int` | `5` | Inner Givens rotation iterations per EM M-step in `estimate_sv_svar`. |
| `gibbs_burn` | `Int` | `5` | E-step KSC Gibbs burn-in sweeps in `estimate_sv_svar`. |
| `gibbs_draws` | `Int` | `100` | E-step KSC Gibbs draws per EM iteration in `estimate_sv_svar`. |
| `init` | `Symbol` | `:ols_chol` | Rotation initialization in `estimate_sv_svar` (`:ols_chol` or `:haar`). |
| `phi_init` | `Real` | `0.9` | Initial AR(1) log-volatility persistence in `estimate_sv_svar`. |
| `s_init` | `Real` | `0.2` | Initial log-volatility innovation standard deviation in `estimate_sv_svar`. |
| `theta_grid` | `Int` | `12` | Grid resolution for initial Givens rotation search in `estimate_sv_svar`. |
| `alpha` | `Real` | `0.05` | Holm-adjusted significance level in `test_gaussian_shock_count`. |

## Stored Results

| Result Type | Key Fields | Accessors / Verbs |
|---|---|---|
| `ICASVARResult{T}` | `B0`, `W`, `Q`, `shocks`, `method`, `converged`, `iterations`, `objective`, `shock_names`, `vcov`, `se` | `vcov`, `stderror`, `test_shock_gaussianity`, `test_shock_independence`, `test_overidentification`, `report` |
| `NonGaussianMLResult{T}` | `B0`, `Q`, `shocks`, `distribution`, `loglik`, `loglik_gaussian`, `dist_params`, `vcov`, `se`, `converged`, `iterations`, `aic`, `bic`, `shock_names` | `test_shock_gaussianity`, `test_overidentification`, `test_sufficient_information`, `report` |
| `NonGaussianGMMResult{T}` | `B0`, `Q`, `theta`, `vcov`, `se`, `J`, `J_pvalue`, `moments`, `weighting`, `shocks`, `varnames`, `shock_names` | `test_overidentification`, `test_shock_gaussianity`, `report` |
| `SVARMAModel{T}` | `Y`, `p`, `q`, `mu`, `Phi`, `Theta`, `C`, `shocks`, `ma_eig_re`, `ma_eig_im`, `regime`, `gmr_region`, `distributions`, `dist_params`, `loglik`, `aic`, `bic`, `varnames`, `shock_names`, `converged`, `method`, `vcov`, `se` | `ssvarma_filter_shocks`, `irf`, `test_fundamentalness`, `test_sufficient_information`, `report` |
| `FundamentalnessTestResult{T}` | `statistic`, `pvalue`, `lag_statistics`, `lag_pvalues`, `moment_statistics`, `moment_pvalues`, `max_lag`, `moments`, `n_boot`, `n`, `p`, `nobs`, `model_type` | `pvalue`, `nobs`, `dof`, `report` |
| `SufficientInformationTestResult{T}` | `statistic`, `pvalue`, `wald_statistic`, `wald_pvalue`, `r_max`, `p_f`, `n`, `nobs`, `df`, `r_grid`, `f_statistics`, `f_pvalues`, `wald_statistics`, `wald_pvalues` | `pvalue`, `nobs`, `dof`, `report` |
| `ExternalVolatilitySVARResult{T}` | `B0`, `Q`, `Sigma_regimes`, `Lambda`, `regime_indices`, `loglik`, `se`, `vcov`, `shocks`, `shock_names` | `test_lambda_distinct`, `test_restrictions`, `test_overidentification`, `report` |
| `MarkovSwitchingSVARResult{T}` | `B0`, `Q`, `Sigma_regimes`, `Lambda`, `regime_probs`, `transition_matrix`, `loglik`, `converged`, `iterations`, `n_regimes`, `se`, `vcov`, `classification_quality`, `shocks`, `shock_names` | `test_lambda_distinct`, `test_restrictions`, `report`, `plot_result` |
| `GARCHSVARResult{T}` | `B0`, `Q`, `garch_params`, `cond_var`, `shocks`, `loglik`, `converged`, `iterations`, `se`, `vcov`, `shock_names` | `test_restrictions`, `test_shock_independence`, `report` |
| `SmoothTransitionSVARResult{T}` | `B0`, `Q`, `Sigma_regimes`, `Lambda`, `gamma`, `threshold`, `transition_var`, `G_values`, `loglik`, `converged`, `iterations`, `se`, `vcov`, `residuals`, `shock_names` | `test_lambda_distinct`, `test_restrictions`, `report` |
| `LewisTVVResult{T}` | `B0`, `Q`, `theta`, `vcov`, `se`, `J`, `J_pvalue`, `K`, `lags`, `weighting`, `converged`, `iters`, `weak_id`, `id_strength`, `message`, `shocks`, `varnames`, `shock_names` | `test_overidentification`, `report` |
| `SVSVARResult{T}` | `B`, `A`, `c`, `mus`, `rhos`, `sigmas`, `hetero`, `H_smooth`, `loglik`, `converged`, `iters`, `message`, `varnames`, `shock_names` | `report` |
| `IdentifiabilityTestResult{T}` | `test_name`, `statistic`, `pvalue`, `identified`, `details` | `report` |

## Methods & Formulas

- **Sign and permutation normalization**: Because statistical identification determines ``B_0`` up to signed column permutations, estimators canonically normalize column signs (`B0[j, j] > 0`, or sorted variance-ratio order in regime models). `label_shocks` and `test_label_stability` verify whether economic shock labels remain invariant across bootstrap replications.
- **Ordered Schur filtering in SVARMA**: For non-fundamental MA roots ``|\lambda_m(\Theta)| > 1``, `ssvarma_filter_shocks` computes an ordered real Schur decomposition of the MA companion matrix, propagating stable eigenvalues forward and unstable eigenvalues backward so the truncated GMR likelihood remains numerically exact without explosive recursions [gourieroux_monfort_renne2020](@cite).
- **KSC-mixture EM in SV-SVAR**: `estimate_sv_svar` fixes scales at OLS-Cholesky ``L_0`` and optimizes only the Givens rotation ``Q(\theta)`` in the M-step after a global grid start (`theta_grid`), paired with an exact 10-component KSC-mixture FFBS E-step (`smoother=:ksc`) and per-shock WLS updates of VAR slopes [bertsche_braun2022](@cite).
- **Diagnostics and error conditions**: Regimes with fewer than ``n + 1`` observations in `identify_external_volatility`, zero-variance `transition_var` in `identify_smooth_transition`, fewer than `100` usable observations in `identify_lewis_tvv` or `estimate_sv_svar`, non-`:ksc` smoothers in `estimate_sv_svar`, or invalid distribution/moment tokens throw `ArgumentError` or `DimensionMismatch`. Weak time-varying volatility sets `weak_id = true` on `LewisTVVResult`, and `test_gaussian_shock_count` flags `identified = false` whenever two or more shocks fail to reject Holm-adjusted Gaussianity.

## References

- Azzalini (1985): [azzalini1985](@cite)
- Belouchrani, Abed-Meraim, Cardoso & Moulines (1997): [belouchrani1997](@cite)
- Bertsche & Braun (2022): [bertsche_braun2022](@cite)
- Cardoso & Souloumiac (1993): [cardoso_souloumiac1993](@cite)
- Chen, Choi & Escanciano (2017): [chen_choi_escanciano2017](@cite)
- Comon (1994): [comon1994](@cite)
- Doornik & Hansen (2008): [doornik_hansen2008](@cite)
- Forni & Gambetti (2014): [forni_gambetti2014](@cite)
- Gouriéroux, Monfort & Renne (2017): [gourieroux_monfort_renne2017](@cite)
- Gouriéroux, Monfort & Renne (2020): [gourieroux_monfort_renne2020](@cite)
- Gretton, Bousquet, Smola & Schölkopf (2005): [gretton2005](@cite)
- Henze & Zirkler (1990): [henze_zirkler1990](@cite)
- Hyvärinen (1999): [hyvarinen1999](@cite)
- Jarque & Bera (1980): [jarque_bera1980](@cite)
- Keweloh (2021): [keweloh2021](@cite)
- Lanne & Luoto (2021): [lanne_luoto2021](@cite)
- Lanne & Lütkepohl (2008): [lanne_lutkepohl2008](@cite)
- Lanne & Lütkepohl (2010): [lanne_lutkepohl2010](@cite)
- Lanne, Meitz & Saikkonen (2017): [lanne_meitz_saikkonen2017](@cite)
- Lewis (2021): [lewis2021](@cite)
- Lewis (2025): [lewis2025](@cite)
- Lippi & Reichlin (1994): [lippi_reichlin1994](@cite)
- Lütkepohl & Netšunajev (2017): [lutkepohl_netsunajev2017](@cite)
- Mardia (1970): [mardia1970](@cite)
- Matteson & Tsay (2017): [matteson_tsay2017](@cite)
- Normandin & Phaneuf (2004): [normandin_phaneuf2004](@cite)
- Rigobon (2003): [rigobon2003](@cite)
- Sentana & Fiorentini (2001): [sentana_fiorentini2001](@cite)
- Székely, Rizzo & Bakirov (2007): [szekely_rizzo_bakirov2007](@cite)

**See also:** [VAR, Bayesian VAR, TVP-VAR & Quantile VAR](@ref var_bvar), [Structural VAR Identification](@ref svar_identification), [Innovation Accounting](@ref innovation_accounting), [Specification & Diagnostic Tests](@ref specification_diagnostics), [GMM & SMM](@ref gmm_smm), [Volatility Models](@ref volatility), [API Reference](@ref api_page).
