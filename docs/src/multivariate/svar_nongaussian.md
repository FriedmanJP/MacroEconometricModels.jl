# [Non-Gaussian SVAR](@id svar_nongaussian)

Non-Gaussian structural VAR identification recovers the structural impact matrix ``B_0`` up to signed column permutations from higher-order distributional independence alone, eliminating the need to impose potentially contentious contemporaneous zero or sign restrictions [comon1994, lanne_meitz_saikkonen2017, gourieroux_monfort_renne2017](@cite). This entry documents independent component analysis (`identify_fastica`, `identify_jade`, `identify_sobi`, `identify_dcov`, `identify_hsic`, `identify_cvm`), parametric maximum and pseudo-maximum likelihood (`identify_nongaussian_ml`, `identify_student_t`, `identify_mixture_normal`, `identify_pml`, `identify_skew_normal`), higher-moment GMM (`identify_gmm_moments`, `estimate_lanne_luoto_gmm`), and formal identifiability and overidentification diagnostics.

## Syntax

```julia
r_ica  = identify_fastica(model; contrast=:logcosh, approach=:deflation,
                          max_iter=200, tol=1e-6, seed=nothing,
                          rng=Random.default_rng())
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
r_pml  = identify_pml(model; max_iter=500, tol=1e-6, cov_type=:auto, n_starts=5,
                      rng=Random.default_rng(), seed=nothing)
r_gmm  = identify_gmm_moments(model; moments=:both, weighting=:two_step,
                              cov_type=:sandwich, hac=true, bandwidth=0,
                              max_iter=100, tol=default_abstol(T), n_starts=1,
                              rng=Random.default_rng(), seed=nothing)

g_chk  = test_shock_gaussianity(result)
g_cnt  = test_gaussian_shock_count(result; alpha=0.05)
ind_t  = test_shock_independence(result; max_lag=10, seed=nothing,
                                 rng=Random.default_rng())
oid_t  = test_overidentification(model, result; restrictions=nothing, n_boot=999,
                                 seed=nothing, rng=Random.default_rng())
```

## Quick Start

Identify independent heavy-tailed structural shocks on a US monthly monetary VAR (`INDPRO` growth, `CPIAUCSL` inflation acceleration, and `FEDFUNDS` changes from `FRED-MD` [mccracken_ng2016](@cite)) via Student-``t`` maximum likelihood [lanne_meitz_saikkonen2017](@cite):

```@example svar_ng_page
using MacroEconometricModels, Random

rng = Xoshiro(20260415)
md = load_example(:fred_md)
ng_vars = ["INDPRO", "CPIAUCSL", "FEDFUNDS"]
# Balanced Great Moderation pre-ZLB monthly monetary sample (1984-01 to 2007-12, T = 288)
md_ng = extract_balanced(apply_tcode(md[:, ng_vars])["1984-01" => "2007-12", :])
Y_ng = copy(to_matrix(md_ng))
Y_ng[:, 1:2] .*= 100.0
var_ng = estimate_var(Y_ng, 2; varnames=ng_vars, dates=string.(md_ng.dates))
ml_res = identify_nongaussian_ml(var_ng; distribution=:student_t,
                                 n_starts=3, max_iter=500, rng=rng)
report(ml_res)
```

## Model Specification

Consider a reduced-form VAR with residuals ``u_t = B_0 \varepsilon_t`` where the structural shocks ``\varepsilon_t = (\varepsilon_{1,t}, \ldots, \varepsilon_{n,t})'`` are mutually independent with unit variance. By the Darmois–Skitovich theorem, if **at most one** marginal shock distribution is Gaussian, then the orthogonal rotation ``Q(\theta) \in SO(n)`` linking ``B_0 = L Q(\theta)`` to the Cholesky factor ``L = \operatorname{chol}(\hat{\Sigma}_u)`` is globally identified up to column permutation and sign [comon1994, lanne_meitz_saikkonen2017, gourieroux_monfort_renne2017](@cite):

```math
u_t = L Q(\theta)\, \varepsilon_t, \qquad \ell(B_0, \psi) = \sum_{t=1}^{T_{\mathrm{eff}}} \left[\sum_{j=1}^{n} \log f_j\!\left(e_j' B_0^{-1} u_t;\, \psi_j\right) - \log |\det B_0|\right]
```

where:
- ``Q(\theta) \in SO(n)`` is parameterized smoothly by ``n(n - 1)/2`` Givens rotation angles ``\theta`` applied to whitened residuals ``z_t = L^{-1} u_t``,
- ``f_j(\cdot; \psi_j)`` is the marginal non-Gaussian density of shock ``j``—Student-``t`` (`:student_t`), symmetric or asymmetric normal mixture (`:mixture_normal`, `:mixture_normal_asym`), Pearson Type IV pseudo-ML (`:pml`), or skew-normal (`:skew_normal` [azzalini1985](@cite)),
- nonparametric ICA estimators instead maximize marginal negentropy (`identify_fastica` [hyvarinen1999](@cite)), jointly diagonalize fourth-order cumulants (`identify_jade` [cardoso_souloumiac1993](@cite)) or lagged autocovariances (`identify_sobi` [belouchrani1997](@cite)), or minimize empirical dependence via distance covariance (`identify_dcov` [szekely_rizzo_bakirov2007, matteson_tsay2017](@cite)), Hilbert–Schmidt independence criterion (`identify_hsic` [gretton2005](@cite)), or Cramér–von Mises empirical copula distance (`identify_cvm`).

Higher-moment GMM (`identify_gmm_moments` [keweloh2021](@cite) and `estimate_lanne_luoto_gmm` [lanne_luoto2021](@cite)) avoids specifying full densities by exploiting zero co-skewness and co-kurtosis conditions ``\mathbb{E}[\varepsilon_{i,t}^2 \varepsilon_{j,t}] = 0`` and ``\mathbb{E}[\varepsilon_{i,t}^3 \varepsilon_{j,t}] = 0`` for ``i \neq j``.

## Empirical Usage

### FastICA Negentropy Identification

Comparing FastICA (`identify_fastica`) against Student-``t`` ML verifies that recovery of the contemporaneous structural impact matrix ``B_0`` does not rely on a specific parametric density assumption:

```@example svar_ng_page
ica_res = identify_fastica(var_ng; contrast=:logcosh, max_iter=200, rng=rng)
report(ica_res)
```

### Distance-Covariance Identification

Minimizing pairwise empirical distance covariance (`identify_dcov`) recovers independent structural shocks nonparametrically without fixing a contrast function:

```@example svar_ng_page
dcov_res = identify_dcov(var_ng; max_iter=200)
ng_irf = irf(var_ng, 20; method=:fastica, rng=Xoshiro(428))
fig = plot_result(ng_irf)
report(dcov_res)
```

![Non-Gaussian SVAR structural impulse responses](../assets/plots/nongaussian_irf.svg)
![Non-Gaussian SVAR structural impulse responses (dark)](../assets/plots/nongaussian_irf_dark.svg)

### Higher-Moment GMM Identification

When skewness or kurtosis drives identification without full parametric commitment, `identify_gmm_moments` solves two-step or continuously updated GMM over co-skewness and co-kurtosis moment restrictions and reports Hansen's ``J``-test of overidentifying moment validity:

```@example svar_ng_page
gmm_res = identify_gmm_moments(var_ng; moments=:both, weighting=:two_step,
                               max_iter=200, n_starts=2, rng=rng)
report(gmm_res)
```

### Marginal Non-Gaussianity Diagnostics

Statistical identification must be backed by empirical evidence of non-Gaussianity and shock independence. `test_shock_gaussianity` and `test_gaussian_shock_count` test marginal normality of each recovered shock [jarque_bera1980, mardia1970, doornik_hansen2008, henze_zirkler1990](@cite):

```@example svar_ng_page
g_test = test_shock_gaussianity(ml_res)
report(g_test)
```

### Structural Overidentification Testing

Once non-Gaussianity is established, `test_overidentification` tests traditional economic zero restrictions (such as a lower-triangular Cholesky ordering across output, prices, and the policy rate) directly against the statistically identified impact matrix:

```@example svar_ng_page
cholesky_mask = [NaN 0.0 0.0; NaN NaN 0.0; NaN NaN NaN]
oid_res = test_overidentification(var_ng, ml_res;
                                  restrictions=cholesky_mask,
                                  n_boot=199, rng=rng)
report(oid_res)
```

The test evaluates whether contemporaneous recursive zero restrictions in ``B_0`` are consistent with the heavy-tailed US monthly monetary residuals without maintaining recursiveness a priori.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `contrast` | `Symbol` | `:logcosh` | FastICA negentropy contrast (`:logcosh`, `:exp`, or `:cube`). |
| `approach` | `Symbol` | `:deflation` | FastICA unmixing strategy (`:deflation` or `:symmetric`). |
| `lags` | `AbstractRange` | `1:12` | Lag window of autocovariance matrices jointly diagonalized in `identify_sobi`. |
| `kernel` | `Symbol` | `:gaussian` | Characteristic kernel family in `identify_hsic`. |
| `sigma` | `Real` | `1.0` | Kernel bandwidth in `identify_hsic` (`1.0` uses the median pairwise distance heuristic). |
| `distribution` | `Symbol` | `:student_t` | Marginal shock family in `identify_nongaussian_ml` (`:student_t`, `:mixture_normal`, `:mixture_normal_asym`, `:pml`, or `:skew_normal`). |
| `asymmetric` | `Bool` | `false` | Allow asymmetric component means in mixture-normal ML. |
| `cov_type` | `Symbol` | `:auto` | Asymptotic covariance estimator (`:auto`, `:hessian`, `:sandwich`, or `:opg`; defaults to `:sandwich` in `identify_gmm_moments`). |
| `moments` | `Symbol` | `:both` | Higher-order moment block in `identify_gmm_moments` (`:coskewness`, `:cokurtosis`, or `:both`). |
| `weighting` | `Symbol` | `:two_step` | GMM weighting matrix in `identify_gmm_moments` (`:two_step` or `:cue`). |
| `hac` | `Bool` | `true` | Apply HAC long-run variance weighting in `identify_gmm_moments`. |
| `bandwidth` | `Int` | `0` | HAC lag truncation in `identify_gmm_moments` (`0` selects automatically). |
| `max_iter` | `Int` | `500` | Maximum optimizer iterations (`500` in ML/PML, `200` in FastICA/dCov/HSIC/CvM, `100` in JADE/SOBI/GMM). |
| `n_starts` | `Int` | `5` | Multi-start initializations in `identify_nongaussian_ml` (`3` in `identify_cvm`, `1` in `identify_gmm_moments`). |
| `alpha` | `Real` | `0.05` | Holm-adjusted significance level in `test_gaussian_shock_count`. |
| `rng` | `AbstractRNG` | `Random.default_rng()` | Random number generator for starts and bootstrap tests. |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional integer seed for reproducible identification. |

## Stored Results

| Result Type | Key Fields | Accessors and Verbs |
|---|---|---|
| `ICASVARResult{T}` | `B0`, `W`, `Q`, `shocks`, `method`, `converged`, `iterations`, `objective`, `shock_names`, `vcov`, `se` | `vcov`, `stderror`, `test_shock_gaussianity`, `test_shock_independence`, `test_overidentification`, `report` |
| `NonGaussianMLResult{T}` | `B0`, `Q`, `shocks`, `distribution`, `loglik`, `loglik_gaussian`, `dist_params`, `vcov`, `se`, `converged`, `iterations`, `aic`, `bic`, `shock_names` | `test_shock_gaussianity`, `test_gaussian_shock_count`, `test_overidentification`, `test_sufficient_information`, `report` |
| `NonGaussianGMMResult{T}` | `B0`, `Q`, `theta`, `vcov`, `se`, `J`, `J_pvalue`, `moments`, `weighting`, `shocks`, `varnames`, `shock_names` | `test_overidentification`, `test_shock_gaussianity`, `report` |
| `IdentifiabilityTestResult{T}` | `test_name`, `statistic`, `pvalue`, `identified`, `details` | `report` |

## Methodology

### Canonical Column Normalization

Because statistical identification pins down ``B_0`` only up to signed column permutations, every estimator applies canonical column ordering and positive diagonal sign normalization (`B0[j, j] > 0`). Parametric ML and PML routines compute asymptotic standard errors from the observed Fisher information or Huber–White sandwich covariance (selected automatically under `cov_type=:auto` to remain robust under misspecification [gourieroux_monfort_renne2017](@cite)). Use `label_shocks` and `test_label_stability` when economically labeling columns across bootstrap replications.

### Error Diagnostics

- Unknown `contrast`, `approach`, `distribution`, `cov_type`, `moments`, or `weighting` tokens, non-positive `max_iter` or `n_starts`, or VARs with fewer than two variables throw `ArgumentError`.
- If two or more recovered shocks fail to reject Holm-adjusted Gaussianity, `test_gaussian_shock_count` sets `identified = false`, signaling weak or absent non-Gaussian identification.
- Supplying invalid restriction masks (wrong dimensions or entries other than `0.0` and `NaN`) to `test_overidentification` throws `ArgumentError` or `DimensionMismatch`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Heteroskedasticity-Based SVAR](@ref svar_heteroskedastic), [Non-Fundamental SVARMA](@ref svarma), [Zero-Restriction SVAR](@ref svar_zero_restrictions), [Distributional Goodness-of-Fit Tests](@ref normality_tests), [Multivariate Time Series API](@ref api_multivariate).
