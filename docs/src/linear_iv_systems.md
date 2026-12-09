# [Linear, IV, Quantile, Penalized & System Regression](@id linear_iv_systems)

Estimates cross-sectional linear regression models by OLS and WLS with heteroskedasticity-, cluster-, and spatial-HAC covariance estimators alongside wild cluster bootstrap inference, k-class instrumental variables (2SLS, LIML, Fuller) with weak-instrument-robust Anderson–Rubin sets, quantile regression, penalized shrinkage (ridge, LASSO, elastic net), bounded-influence M/MM robust regression, automated variable selection, and multi-equation SUR and 3SLS systems.

## Syntax

```julia
# OLS / WLS, spatial HAC, and few-cluster wild bootstrap
m_ols = estimate_reg(y, X; cov_type=:hc1, weights=nothing, varnames=nothing,
                     clusters=nothing, coords=nothing, cutoff=0.0,
                     conley_kernel=:bartlett, conley_metric=:euclidean,
                     time=nothing, time_cutoff=0, conley_psd=true,
                     collinearity=:omit, depvar="y")
c_se  = conley_se(m_ols; coords, cutoff, kernel=:bartlett, metric=:euclidean,
                  time=nothing, time_cutoff=0, time_kernel=:bartlett, psd=true)
wcb   = wild_cluster_bootstrap(m_ols, coef_id, null_value=0.0; clusters, n_boot=999,
                               weights=:rademacher, imposenull=true, ci=true,
                               conf_level=DEFAULT_CI_MICRO, ci_gridpoints=25,
                               enumerate=nothing, seed=nothing, rng=Random.default_rng())

# Instrumental variables (2SLS / LIML / Fuller / k-class) & weak-IV inference
m_iv  = estimate_iv(y, X, Z; endogenous=Int[], method=:tsls, k=nothing, fuller_a=1.0,
                    cov_type=:hc1, varnames=nothing, depvar="y")
ar_t  = test_anderson_rubin(m_iv, beta0; cov_type=nothing, clusters=nothing)
ar_ci = anderson_rubin_ci(m_iv; conf_level=DEFAULT_CI_MICRO, n_grid=1001, span=20,
                          grid=nothing, cov_type=nothing, clusters=nothing)

# Quantile, penalized shrinkage, outlier-resistant M/MM, and variable selection
m_qr  = estimate_qreg(y, X, tau=0.5; cov_type=:iid, solver=:ipm, varnames=nothing,
                      n_boot=500, seed=nothing, rng=Random.default_rng(),
                      conf_level=DEFAULT_CI_MICRO, max_iter=nothing)
m_en  = estimate_elastic_net(y, X; alpha=1.0, lambda=:cv, nlambda=100,
                             lambda_min_ratio=1e-4, select=:cv, cv=:kfold, nfolds=10,
                             adaptive=false, adaptive_gamma=1.0, post=false,
                             standardize=true, varnames=nothing, seed=nothing,
                             rng=nothing, tol=1e-9, maxit=100_000, depvar="y")
m_las = estimate_lasso(y, X; lambda=nothing, select=:bic)   # alpha = 1.0
m_rid = estimate_ridge(y, X; lambda=nothing, select=:bic)   # alpha = 0.0
m_rob = estimate_robust(y, X; psi=:huber, method=:m, k=nothing, max_iter=50,
                        tol=1e-6, scale_update=:mad, rng=Random.default_rng(),
                        seed=nothing, n_resample=500, varnames=nothing, depvar="y")
sel   = select_variables(y, X; method=:bidirectional, criterion=:pvalue,
                         p_enter=0.05, p_remove=0.10, p_gets=0.05, diag_level=0.05,
                         bg_lags=1, keep=nothing, varnames=nothing)

# Multi-equation systems (SUR and 3SLS) & residual / stability diagnostics
m_sur = estimate_sur(eqs; iterate=false, tol=1e-8, max_iter=100,
                     restrict=nothing, eqnames=nothing)
m_3s  = estimate_3sls(eqs, Z; instruments=:common, eqnames=nothing)
v_vif = vif(m_ols);  inf = influence_stats(m_ols);  w_rec = recursive_residuals(m_ols)
```

## Quick Start

```@setup linreg
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(20260501)
d_ols = dgp_cross_section(rng; kind=:hc, beta=[1.0, 2.0, -0.75], N=240, hetero=true)
d_iv  = dgp_cross_section(rng; kind=:iv, beta=[0.5, 1.5], N=300, endog_rho=0.6, pi1=0.8, overid_k=2)
d_qr  = dgp_cross_section(rng; kind=:qreg, beta=[1.0, 1.2], N=220)
```

Fit heteroskedasticity-robust OLS and compare classical versus HC3 standard errors:

```@example linreg
m_hc1 = estimate_reg(d_ols.y, d_ols.X; cov_type=:hc1, varnames=["const", "x1", "x2"])
m_hc3 = estimate_reg(d_ols.y, d_ols.X; cov_type=:hc3, varnames=["const", "x1", "x2"])
(beta=round.(coef(m_hc1); digits=3), se_hc1=round.(stderror(m_hc1); digits=3),
 se_hc3=round.(stderror(m_hc3); digits=3))
```

Estimate an overidentified IV model via 2SLS and Fuller-modified LIML:

```@example linreg
m_2sls = estimate_iv(d_iv.y, d_iv.X, d_iv.Z; endogenous=[2], varnames=["const", "x_endog"])
m_ful  = estimate_iv(d_iv.y, d_iv.X, d_iv.Z; endogenous=[2], method=:fuller,
                     varnames=["const", "x_endog"])
(tsls=round(coef(m_2sls)[2]; digits=3), fuller=round(coef(m_ful)[2]; digits=3),
 fs_F=round(m_2sls.first_stage_f; digits=1), sargan_p=round(m_2sls.sargan_pval; digits=3))
```

Estimate conditional quantiles across the distribution in a single call:

```@example linreg
m_q = estimate_qreg(d_qr.y, d_qr.X, [0.25, 0.5, 0.75]; cov_type=:sandwich,
                    varnames=["const", "x1"])
round.(coef(m_q); digits=3)
```

## Specification & Usage

### OLS, WLS, Covariance & Wild Cluster Bootstrap

Given observations ``\{(y_i, x_i)\}_{i=1}^{n}`` with positive analytic weights ``w_i`` (`weights = nothing` sets ``W = I_n``), `estimate_reg` solves the weighted normal equations and forms sandwich covariance matrices [white1980](@cite), [cameron_gelbach_miller2011](@cite):

```math
\hat{\beta} = (X' W X)^{-1} X' W y, \qquad \widehat{\operatorname{Var}}(\hat{\beta}) = (X' W X)^{-1} \hat{S} (X' W X)^{-1},
```

where:
- ``y \in \mathbb{R}^n`` is the response vector and ``X \in \mathbb{R}^{n \times k}`` is the regressor matrix (include a constant column explicitly for an intercept),
- ``W = \operatorname{diag}(w_1, \dots, w_n)`` is the positive diagonal WLS weight matrix (``I_n`` for OLS),
- ``\hat{S}`` is the middle ("meat") matrix determined by `cov_type`: classical homoskedastic (`:ols`), White heteroskedasticity-consistent (`:hc0`–`:hc3`), one-way cluster-robust (`:cluster`), or Conley spatial-HAC (`:conley`).

For serially correlated time-series regressions, standalone HAC covariance matrices are computed with `newey_west` and `driscoll_kraay` (see [Local Projections](@ref local_projections) and [Panel Regression Models](@ref panel_models)). When the number of clusters ``G`` is small, `wild_cluster_bootstrap` computes restricted (WCR) or unrestricted (WCU) cluster bootstrap p-values and test-inverted confidence intervals, enumerating all ``2^G`` Rademacher sign vectors exactly whenever ``2^G \le \texttt{n\_boot}``:

```@example linreg
d_cl = dgp_cross_section(rng; kind=:cluster, beta=[0.5, 1.2, -0.6], N=180, G=10, cluster_rho=0.4)
m_cl = estimate_reg(d_cl.y, d_cl.X; cov_type=:cluster, clusters=d_cl.clust,
                    varnames=["const", "x1", "x2"])
report(m_cl)
```

```@example linreg
wcb = wild_cluster_bootstrap(m_cl, "x1", 0.0; clusters=d_cl.clust,
                             n_boot=256, ci=true, ci_gridpoints=15, rng=rng)
(t_obs=round(wcb.t_stat; digits=3), p_boot=round(wcb.p_value; digits=4),
 p_asy=round(wcb.p_value_asymptotic; digits=4),
 ci=round.((wcb.ci_lower, wcb.ci_upper); digits=3))
```

In this 10-cluster sample, the wild cluster bootstrap widens inference relative to the asymptotic normal approximation while rejecting ``H_0: \beta_1 = 0``. Companion diagnostics `vif`, `influence_stats`, `test_white`, `test_breusch_pagan`, `test_breusch_godfrey`, `test_reset`, `test_cusum`, `test_cusumsq`, and `test_chow` operate directly on `RegModel` (see [Specification & Residual Diagnostics](@ref specification_diagnostics)):

![OLS residual diagnostics and leverage summary](assets/plots/reg_ols_diagnostics.svg)
![OLS residual diagnostics and leverage summary (dark)](assets/plots/reg_ols_diagnostics_dark.svg)

![Cross-sectional coefficient forest plot with confidence intervals](assets/plots/micro_coef_forest.svg)
![Cross-sectional coefficient forest plot with confidence intervals (dark)](assets/plots/micro_coef_forest_dark.svg)

### Instrumental Variables, k-Class & Anderson–Rubin Inference

When columns indexed by `endogenous` correlate with the structural error ``u``, `estimate_iv` implements the unified k-class family spanning 2SLS (`:tsls`, ``k = 1``), LIML (`:liml`, ``k = \hat{\kappa}``), Fuller's finite-sample modification (`:fuller`, ``k = \hat{\kappa} - a / (n - m)``), and arbitrary scalar ``k`` (`:kclass`) [anderson_rubin1949](@cite), [fuller1977](@cite), [bekker1994](@cite):

```math
\hat{\beta}(k) = \left[X' (I_n - k M_Z) X\right]^{-1} X' (I_n - k M_Z) y, \qquad M_Z = I_n - Z (Z' Z)^{-1} Z',
```

where:
- ``Z \in \mathbb{R}^{n \times m}`` is the full instrument matrix containing all included exogenous columns of ``X`` plus ``q = m - (k_{\text{reg}} - k_{\text{endog}})`` excluded instruments,
- ``\hat{\kappa} \ge 1`` is the smallest root of ``\lvert \bar{Y}' M_{X_1} \bar{Y} - \kappa \bar{Y}' M_Z \bar{Y} \rvert = 0`` with ``\bar{Y} = [y \;\; X_{\text{endog}}]``,
- ``a = \texttt{fuller\_a}`` is Fuller's bias-correction constant (`1.0` yields an approximately unbiased estimator with finite moments).

Under weak identification (first-stage ``F < 10`` [staiger_stock1997](@cite)), 2SLS Wald intervals undercover severely. `test_anderson_rubin` tests ``H_0: \beta_{\text{endog}} = \beta_0`` with valid size at any instrument strength, and `anderson_rubin_ci` inverts the test into a confidence set that preserves unbounded, disjoint, or empty geometries:

```@example linreg
report(m_2sls)
```

```@example linreg
ar_test = test_anderson_rubin(m_2sls, 1.5)
ar_set  = anderson_rubin_ci(m_2sls; n_grid=251)
(ar_stat=round(ar_test.statistic; digits=3), ar_pval=round(ar_test.p_value; digits=4),
 ar_intervals=[(round(a; digits=3), round(b; digits=3)) for (a, b) in ar_set.intervals],
 wald_ci=(round(ar_set.wald_lower; digits=3), round(ar_set.wald_upper; digits=3)))
```

Because the first-stage ``F`` is well above the Stock–Yogo 10% threshold, the Anderson–Rubin set forms a tight bounded interval closely aligned with the 2SLS Wald interval, while failing to reject the true slope ``\beta_1 = 1.5``:

![IV/2SLS coefficient estimates and confidence intervals](assets/plots/reg_iv.svg)
![IV/2SLS coefficient estimates and confidence intervals (dark)](assets/plots/reg_iv_dark.svg)

![Anderson-Rubin weak-instrument-robust confidence set compared with the 2SLS Wald interval](assets/plots/anderson_rubin_ci.svg)
![Anderson-Rubin weak-instrument-robust confidence set compared with the 2SLS Wald interval (dark)](assets/plots/anderson_rubin_ci_dark.svg)

### Quantile, Penalized, Robust & Variable-Selection Regression

Quantile regression [koenker_bassett1978](@cite), elastic-net penalization [tibshirani1996](@cite), [zou_hastie2005](@cite), [friedman2010](@cite), and bounded-influence M-estimation [huber1964](@cite), [yohai1987](@cite) solve respectively:

```math
\min_{\beta} \sum_{i=1}^{n} \rho_\tau(y_i - x_i'\beta), \qquad
\min_{\beta_0, \beta} \frac{1}{2n} \| y - \beta_0 \mathbf{1} - X \beta \|_2^2 + \lambda \sum_{j=1}^{p} w_j \!\left[\alpha |\beta_j| + \frac{1 - \alpha}{2} \beta_j^2\right], \qquad
\min_{\beta} \sum_{i=1}^{n} \rho\!\left(\frac{y_i - x_i'\beta}{\hat{s}}\right),
```

where:
- ``\rho_\tau(u) = u(\tau - \mathbf{1}\{u < 0\})`` is the asymmetric check loss for quantile ``\tau \in (0, 1)``,
- ``\alpha \in [0, 1]`` mixes ``\ell_1`` (LASSO, ``\alpha = 1``) and ``\ell_2`` (ridge, ``\alpha = 0``) penalties over standardized covariates (exclude any constant column from `X`; the intercept ``\beta_0`` is unpenalized) with optional adaptive weights ``w_j = |\hat{\beta}_j^{\text{ridge}}|^{-\gamma}`` [zou2006](@cite),
- ``\rho(\cdot)`` is the Huber (`:huber`) or Tukey bisquare (`:bisquare`) loss evaluated on scaled residuals ``r_i / \hat{s}``.

For penalized fits (`estimate_ridge`, `estimate_lasso`, `estimate_elastic_net`), no standard errors or p-values are printed because shrinkage and naive post-selection inference are invalid without sparsity conditions [belloni_chernozhukov2013](@cite). Similarly, `select_variables` (`:forward`, `:backward`, `:bidirectional`, `:best_subset`, and multi-path diagnostic-gated `:gets` [hoover_perez1999](@cite), [hendry_krolzig2005](@cite)) reports conditional-on-selection standard errors on `sel.final`:

```@example linreg
report(m_q)
```

```@example linreg
Xp = randn(rng, 160, 8)
yp = 1.0 .+ 2.0 .* Xp[:, 1] .- 1.5 .* Xp[:, 3] .+ 0.8 .* randn(rng, 160)
m_las = estimate_lasso(yp, Xp; select=:bic, nlambda=40, adaptive=true, post=true)
y_out = copy(yp); y_out[1:4] .+= 18.0
X_out = hcat(ones(160), Xp[:, 1:3])
m_rob = estimate_robust(y_out, X_out; psi=:huber, method=:m,
                        varnames=["const", "x1", "x2", "x3"])
sel   = select_variables(yp, hcat(ones(160), Xp); method=:gets, criterion=:bic)
(lasso_active=m_las.active_set, robust_x1=round(coef(m_rob)[2]; digits=3),
 gets_selected=sel.selected)
```

Both BIC-tuned adaptive post-LASSO and GETS recover the exact sparse active support `{1, 3}` (columns `2` and `4` once the intercept is prepended), while Huber M-estimation isolates the four contaminated outliers and recovers ``\beta_1 \approx 2.0``.

### Multi-Equation Systems: SUR & 3SLS

For an ``M``-equation system ``y_j = X_j \beta_j + u_j`` (``j = 1, \dots, M``) sharing ``T`` observations with contemporaneous error covariance ``\operatorname{Cov}(u_i, u_j) = \Sigma_{ij} I_T``, `estimate_sur` [zellner1962](@cite) and `estimate_3sls` [zellner_theil1962](@cite) form the block-wise feasible GLS normal equations without materializing the ``MT \times MT`` Kronecker product:

```math
\hat{\beta}_{\text{sys}} = \left[\hat{X}' (\hat{\Sigma}^{-1} \otimes I_T) \hat{X}\right]^{-1} \hat{X}' (\hat{\Sigma}^{-1} \otimes I_T) y, \qquad \hat{\Sigma}_{ij} = \frac{1}{T} \hat{u}_i' \hat{u}_j,
```

where:
- ``\hat{X} = \operatorname{blkdiag}(\hat{X}_1, \dots, \hat{X}_M)`` equals ``\operatorname{blkdiag}(X_1, \dots, X_M)`` for SUR and ``\operatorname{blkdiag}(P_{Z_1} X_1, \dots, P_{Z_M} X_M)`` for 3SLS,
- ``\hat{u}_j`` are equation-by-equation OLS (SUR) or 2SLS (3SLS) residuals, with optional cross-equation linear restrictions ``R \operatorname{vec}(B) = r`` (`restrict = (R, r)`) and iterated FGLS to the Gaussian MLE (`iterate = true`) [oberhofer_kmenta1974](@cite).

```@example linreg
pd_g = load_example(:grunfeld)
ge = group_data(pd_g, "General Electric"); wh = group_data(pd_g, "Westinghouse")
Xge = hcat(ones(20), ge.data[:, 2], ge.data[:, 3])
Xwh = hcat(ones(20), wh.data[:, 2], wh.data[:, 3])
eqs = [(ge.data[:, 1], Xge, ["const", "value", "capital"]),
       (wh.data[:, 1], Xwh, ["const", "value", "capital"])]
m_sur = estimate_sur(eqs; eqnames=["GE", "Westinghouse"])
report(m_sur)
```

```@example linreg
Z_sys = hcat(ones(20), ge.data[:, 3], wh.data[:, 3], wh.data[:, 2])
m_3sls = estimate_3sls(eqs, Z_sys; eqnames=["GE", "Westinghouse"])
(sur_r2=round(m_sur.mcelroy_r2; digits=4), tsls3_r2=round(m_3sls.mcelroy_r2; digits=4),
 corr_u=round(m_sur.Sigma[1, 2] / sqrt(m_sur.Sigma[1, 1] * m_sur.Sigma[2, 2]); digits=3))
```

Strong positive contemporaneous error correlation between GE and Westinghouse investment delivers substantial SUR efficiency gains over single-equation OLS on the classic Grunfeld investment system [grunfeld1958](@cite), [mcelroy1977](@cite).

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `cov_type` | `Symbol` | `:hc1` | Covariance estimator: `:ols`, `:hc0`–`:hc3`, `:cluster`, `:conley` (`estimate_reg`); `:ols`, `:hc0`–`:hc3` (`estimate_iv`); `:iid` (default), `:sandwich`, `:bootstrap` (`estimate_qreg`). |
| `weights` | `Union{Nothing,AbstractVector}` | `nothing` | Positive WLS weights (`estimate_reg`); `:rademacher` (default) or `:webb` 6-point distribution on `wild_cluster_bootstrap`. |
| `clusters` | `Union{Nothing,AbstractVector}` | `nothing` | Cluster membership vector required when `cov_type = :cluster` or in `wild_cluster_bootstrap`. |
| `coords` / `cutoff` | `AbstractMatrix` / `Real` | `nothing` / `0.0` | Spatial coordinates (`n × d`) and distance cutoff for `cov_type = :conley` or `conley_se`. |
| `conley_kernel` / `conley_metric` | `Symbol` | `:bartlett` / `:euclidean` | Spatial kernel (`:bartlett`, `:uniform`) and metric (`:euclidean`, `:haversine` in km) on `estimate_reg`. |
| `collinearity` | `Symbol` | `:omit` | Collinear regressor handling on `estimate_reg` (`:omit` via pivoted QR or `:error`). |
| `endogenous` | `Vector{Int}` | `Int[]` | Column indices of endogenous regressors in `X` (required non-empty in `estimate_iv`). |
| `method` | `Symbol` | `:tsls` | Estimator variant: `:tsls` / `:liml` / `:fuller` / `:kclass` (`estimate_iv`); `:m` (default) / `:mm` (`estimate_robust`); `:bidirectional` (default) / `:forward` / `:backward` / `:best_subset` / `:gets` (`select_variables`). |
| `fuller_a` | `Real` | `1.0` | Fuller finite-sample modification constant `a` when `method = :fuller`. |
| `conf_level` | `Real` | `0.90` | Nominal confidence level (`DEFAULT_CI_MICRO`) on `estimate_qreg`, `anderson_rubin_ci`, and `wild_cluster_bootstrap`. |
| `n_grid` / `span` | `Int` / `Real` | `1001` / `20` | Grid resolution and half-width (in 2SLS SEs) for `anderson_rubin_ci`. |
| `solver` | `Symbol` | `:ipm` | Quantile regression solver (`:ipm` Portnoy–Koenker primal–dual interior point or `:irls`). |
| `n_boot` | `Int` | `500` | Bootstrap replications (`500` on `estimate_qreg`; `999` on `wild_cluster_bootstrap`). |
| `alpha` | `Real` | `1.0` | Elastic-net mixing parameter in ``[0, 1]`` (`1.0` LASSO, `0.0` ridge) on `estimate_elastic_net`. |
| `lambda` / `select` | `Symbol` / `Real` | `:cv` / `:cv` | Penalty path or fixed scalar, and selection rule (`:cv`, `:aic`, `:bic`, `:ebic`). |
| `cv` / `nfolds` | `Symbol` / `Int` | `:kfold` / `10` | Cross-validation split (`:kfold` or non-shuffled `:timeseries`) and fold count. |
| `adaptive` / `post` | `Bool` | `false` | Adaptive ridge weights [zou2006](@cite) (`adaptive_gamma = 1.0`) and post-selection OLS refit. |
| `psi` / `scale_update` | `Symbol` | `:huber` / `:mad` | M-estimation influence function (`:huber`, `:bisquare`) and scale update (`:mad`, `:proposal2`). |
| `criterion` | `Symbol` | `:pvalue` | Stepwise / GETS search criterion (`:pvalue`, `:aic`, `:bic`) with `p_enter = 0.05`, `p_remove = 0.10`, `p_gets = 0.05`, `diag_level = 0.05`. |
| `iterate` / `restrict` | `Bool` / `Tuple` | `false` / `nothing` | Iterated FGLS to Gaussian MLE and linear cross-equation restrictions `(R, r)` on `estimate_sur`. |
| `instruments` | `Symbol` | `:common` | Instrument layout for `estimate_3sls`: shared matrix (`:common`) or per-equation vector (`:perequation`). |

## Stored Results

| Result Type | Key Fields | Accessors / Verbs |
|---|---|---|
| `RegModel{T}` | `beta`, `vcov_mat`, `residuals`, `fitted`, `ssr`, `r2`, `adj_r2`, `f_stat`, `f_pval`, `loglik`, `aic`, `bic`, `method`, `cov_type`, `first_stage_f`, `sargan_stat`, `sargan_pval`, `cragg_donald_f`, `kleibergen_paap_f`, `stock_yogo_10pct`, `kclass_k`, `kappa_hat`, `omitted` | `report`, `coef`, `vcov`, `stderror`, `confint`, `residuals`, `predict`, `r2`, `loglikelihood`, `aic`, `bic`, `nobs`, `dof`, `dof_residual`, `vif`, `influence_stats`, `conley_se`, `wild_cluster_bootstrap`, `test_anderson_rubin`, `anderson_rubin_ci` |
| `AndersonRubinTest{T}` / `AndersonRubinCI{T}` | `beta0`, `statistic`, `p_value`, `df1`, `df2`, `distribution` / `intervals`, `is_empty`, `is_whole_line`, `bounded`, `wald_lower`, `wald_upper` | `report`, `pvalue` (`AndersonRubinTest`) |
| `WildClusterBootstrap{T}` | `estimate`, `null_value`, `t_stat`, `p_value`, `p_value_equaltail`, `p_value_asymptotic`, `ci_lower`, `ci_upper`, `t_boot`, `n_clusters`, `enumerated`, `manifest` | `report` |
| `QuantileRegModel{T}` | `taus`, `beta` (`k × n_tau`), `vcov_mats`, `stderr`, `residuals`, `fitted`, `objective`, `pseudo_r2`, `se_type`, `converged`, `manifest` | `report`, `coef`, `vcov`, `stderror`, `confint`, `residuals`, `fitted`, `predict`, `nobs`, `dof`, `dof_residual` |
| `PenalizedRegModel{T}` | `beta`, `beta0`, `beta_std`, `alpha`, `lambda`, `lambda_path`, `coef_path`, `active_set`, `df_star`, `r2`, `aic`, `bic`, `ebic`, `cv_mse`, `cv_se`, `lambda_min`, `lambda_1se` | `report`, `coef`, `residuals`, `predict`, `r2`, `loglikelihood`, `aic`, `bic`, `nobs`, `dof` |
| `RobustRegModel{T}` | `beta`, `vcov_mat`, `scale`, `weights`, `residuals`, `fitted`, `psi`, `method`, `tuning`, `robust_r2`, `converged`, `iterations`, `manifest` | `report`, `coef`, `vcov`, `stderror`, `confint`, `residuals`, `predict`, `nobs`, `dof`, `dof_residual` |
| `SelectionResult{T}` | `method`, `criterion`, `selected`, `keep`, `path`, `terminal_models`, `encompassing_f`, `encompassing_pval`, `final`, `n_gum` | `report` |
| `SURModel{T}` / `ThreeSLSModel{T}` | `eqnames`, `varnames`, `betas`, `ses`, `vcov_mat`, `Sigma`, `residuals`, `fitted`, `nobs`, `det_sigma`, `mcelroy_r2`, `loglik` (SUR), `n_instruments` (3SLS) | `report`, `confint` |

## Methods & Formulas

- **Collinearity & sandwich covariance**: `estimate_reg` detects exact or near-exact rank deficiency via order-preserving pivoted QR (`collinearity = :omit`) and embeds reduced estimates into full ``k``-width arrays with `omitted` flags. `:hc2` and `:hc3` divide squared residuals by ``1 - h_{ii}`` and ``(1 - h_{ii})^2`` using hat diagonals ``h_{ii}``; `:conley` clips negative eigenvalues of the spatial-HAC meat when `conley_psd = true`.
- **LIML eigenproblem & weak-IV diagnostics**: `_liml_kappa` whitens ``W = \bar{Y}' M_Z \bar{Y} = L L'`` via `safe_cholesky` and solves the symmetric eigenproblem ``L^{-1} (\bar{Y}' M_{X_1} \bar{Y}) L^{-\top}`` to guarantee real ``\hat{\kappa} \ge 1``. `estimate_iv` reports excluded-instrument partial ``F``, Cragg–Donald generalized-eigenvalue ``F``, heteroskedasticity-robust Kleibergen–Paap ``r_k`` Wald ``F``, Stock–Yogo 10% maximal-size critical values, and classical Sargan or robust Hansen ``J`` [hansen1982](@cite). `anderson_rubin_ci` refines each accepted component boundary by 40 bisection steps.
- **Quantile IPM, coordinate descent & fast-S MM**: `estimate_qreg` defaults to the Portnoy–Koenker [portnoy_koenker1997](@cite) Mehrotra predictor–corrector primal–dual interior-point method with Hall–Sheather sparsity (`:iid`), Powell Gaussian-kernel sandwich (`:sandwich`), or threaded xy-pair bootstrap (`:bootstrap`). `estimate_elastic_net` uses closed-form ridge (`alpha = 0`) and warm-started active-set cyclic coordinate descent with KKT screening (`alpha > 0`). `estimate_robust` pairs IRLS M-estimation with Salibian-Barrera & Yohai [salibian_yohai2006](@cite) fast-S subsampling (`c_0 = 1.548`, 50% breakdown) followed by a high-efficiency bisquare M-step (`c = 4.685`) and Huber–Ronchetti sandwich covariance [huber_ronchetti2009](@cite).
- **System FGLS & error conditions**: `estimate_sur` and `estimate_3sls` accumulate ``W'(\hat{\Sigma}^{-1}\otimes I_T)X`` block-wise using QR starting solves to avoid squaring design condition numbers; Kruskal's theorem [kruskal1968](@cite) (identical regressors across equations ``\Rightarrow`` SUR ``\equiv`` OLS) holds to machine precision. Rank-deficient regressors or instruments throw `SingularSystemError` or `IdentificationError`; violated order conditions or invalid options throw `ArgumentError`.

## References

- Anderson & Rubin (1949): [anderson_rubin1949](@cite)
- Bekker (1994): [bekker1994](@cite)
- Belloni & Chernozhukov (2013): [belloni_chernozhukov2013](@cite)
- Belsley, Kuh & Welsch (1980): [belsley_kuh_welsch1980](@cite)
- Brown, Durbin & Evans (1975): [brown_durbin_evans1975](@cite)
- Cameron, Gelbach & Miller (2011): [cameron_gelbach_miller2011](@cite)
- Chow (1960): [chow1960](@cite)
- Friedman, Hastie & Tibshirani (2010): [friedman2010](@cite)
- Fuller (1977): [fuller1977](@cite)
- Greene (2018): [greene2018](@cite)
- Grunfeld (1958): [grunfeld1958](@cite)
- Hansen (1982): [hansen1982](@cite)
- Hendry & Krolzig (2005): [hendry_krolzig2005](@cite)
- Hoerl & Kennard (1970): [hoerl_kennard1970](@cite)
- Hoover & Perez (1999): [hoover_perez1999](@cite)
- Huber (1964): [huber1964](@cite)
- Huber & Ronchetti (2009): [huber_ronchetti2009](@cite)
- Koenker & Bassett (1978): [koenker_bassett1978](@cite)
- Kruskal (1968): [kruskal1968](@cite)
- McElroy (1977): [mcelroy1977](@cite)
- Oberhofer & Kmenta (1974): [oberhofer_kmenta1974](@cite)
- Portnoy & Koenker (1997): [portnoy_koenker1997](@cite)
- Pretis, Reade & Sucarrat (2018): [pretis2018](@cite)
- Salibian-Barrera & Yohai (2006): [salibian_yohai2006](@cite)
- Staiger & Stock (1997): [staiger_stock1997](@cite)
- Tibshirani (1996): [tibshirani1996](@cite)
- White (1980): [white1980](@cite)
- Wooldridge (2010): [wooldridge2010](@cite)
- Yohai (1987): [yohai1987](@cite)
- Zellner (1962): [zellner1962](@cite)
- Zellner & Theil (1962): [zellner_theil1962](@cite)
- Zou (2006): [zou2006](@cite)
- Zou & Hastie (2005): [zou_hastie2005](@cite)

**See also:** [Discrete Choice, Limited Dependent Variables & Count Models](@ref discrete_ldv), [Panel Regression Models](@ref panel_models), [Causal Inference: DiD, Event Studies & RDD](@ref causal_inference), [GMM & SMM](@ref gmm_smm), [Nonparametric Regression & Density](@ref nonparametric), [Specification & Residual Diagnostics](@ref specification_diagnostics), [Local Projections](@ref local_projections), [API Reference](@ref api_page).
