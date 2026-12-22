# [Quantile Factor Models](@id quantile_factors)

Quantile Factor Models extract latent factors specific to any conditional quantile ``\tau \in (0, 1)`` of a high-dimensional panel, uncovering tail-risk, volatility, and asymmetric skewness factors that remain invisible to conditional-mean principal components [chen_dolado_gonzalo2021](@cite). In `MacroEconometricModels.jl`, [`estimate_qfm`](@ref) implements exact alternating interior-point quantile regression (`:iqr`) and convolution-smoothed L-BFGS (`:smoothed_iqr`, [he_kong_yu_zhang2022](@cite)) alongside rank selection ([`select_qfm_factors`](@ref)), PCA spanning tests ([`test_qfm_spanning`](@ref)), loading-constancy bootstrap tests ([`test_qfm_loading_constancy`](@ref)), Growth-at-Risk distributional forecasting ([`growth_at_risk`](@ref)), and interactive fixed-effect panel QFM ([`estimate_panel_qfm`](@ref)).

## Syntax

```julia
# Quantile-specific factor rank selection (CDG rank minimization & IC1-IC3)
qic = select_qfm_factors(X, r_max, tau=0.5;
                         method=:iqr, threshold_scale=1.0, warn_boundary=true)

# Single-quantile and multi-quantile factor model estimation
qfm   = estimate_qfm(X, r, tau=0.5;
                     standardize=false, robust_scale=true, init=:pca,
                     n_starts=3, max_iter=200, tol=1e-7, method=:iqr,
                     bandwidth=:auto, kernel=:gaussian, cov_type=:none,
                     hac_bandwidth=:auto, n_boot=200, seed=nothing)
qgrid = estimate_qfm(X, r_or_auto, taus; threaded=true, seed=nothing)

# Tail-factor spanning, loading constancy, forecasting, and Growth-at-Risk
span   = test_qfm_spanning(qgrid, pca_or_X; threshold=0.5, r_pca=:auto, criterion=:ic2)
const_ = test_qfm_loading_constancy(qgrid, tau1, tau2;
                                    n_boot=299, block_length=0, bootstrap=:block,
                                    max_iter=60, tol=1e-5, seed=nothing)
qfc    = forecast(qgrid, h; p=1, rearrange=true)
gar    = growth_at_risk(qgrid, target, h=1; lags=1, rearrange=true,
                        alpha=0.05, density=:skewed_t, oos_split=nothing)
pqfm   = estimate_panel_qfm(pd, y, x, r=1, tau=0.5)
```

## Quick Start

```@setup fac_qfm
using MacroEconometricModels, LinearAlgebra, Random, Statistics
qd = load_example(:fred_qd)
# Balanced 20-series US macro-financial panel (1970Q1 to 2019Q4, T = 200)
qfm_vars = [
    "GDPC1", "PCECC96", "GPDIC1", "FPIx", "INDPRO", "PAYEMS", "UNRATE",
    "HOUST", "CPIAUCSL", "CPILFESL", "GDPCTPI", "WPSFD49207",
    "FEDFUNDS", "TB3MS", "GS1", "GS10", "GS5", "T5YFFM", "TB3SMFFM", "M2REAL",
]
qd_qfm = extract_balanced(apply_tcode(qd[:, qfm_vars])["1970Q1" => "2019Q4", :])
X_qfm = copy(to_matrix(qd_qfm))
X_qfm[:, 1] .*= 400.0  # Annualized quarterly real GDP growth (%)
```

Estimate a multi-quantile factor grid across five quantiles spanning the lower tail, interquartile range, median, and upper tail (`taus = [0.10, 0.25, 0.50, 0.75, 0.90]`) on `FRED-QD` [mccracken_ng2020](@cite) using convolution-smoothed iterative quantile regression:

```@example fac_qfm
qgrid = estimate_qfm(X_qfm, 2, [0.10, 0.25, 0.50, 0.75, 0.90];
                     standardize=true, robust_scale=true, method=:smoothed_iqr,
                     n_starts=1, max_iter=300, tol=1e-5,
                     varnames=qfm_vars, seed=11)
report(qgrid)
```

Test whether the extracted tail and median quantile factors are spanned by conditional-mean PCA factors:

```@example fac_qfm
span = test_qfm_spanning(qgrid; r_pca=1)
report(span)
```

## Model Specification

Following [chen_dolado_gonzalo2021](@citet), a Quantile Factor Model expresses the conditional ``\tau``-quantile of each panel observation ``X_{it}`` as a bilinear product of ``r(\tau)`` quantile-specific factors and loadings, estimated by minimizing the asymmetric quantile check loss ``\rho_\tau(u) = u(\tau - \mathbf{1}\{u < 0\})`` [koenker_bassett1978](@cite):

```math
Q_\tau(X_{it} \mid f_t) = \lambda_i(\tau)' f_t(\tau), \qquad
\min_{F, \Lambda} \frac{1}{NT} \sum_{i=1}^{N} \sum_{t=1}^{T} \rho_\tau\!\bigl(X_{it} - \lambda_i' f_t\bigr)
```

```math
\frac{1}{T} F(\tau)' F(\tau) = I_{r(\tau)}, \qquad
\frac{1}{N} \Lambda(\tau)' \Lambda(\tau) = \mathrm{diag}\!\bigl(\sigma_1^2(\tau) \ge \dots \ge \sigma_{r(\tau)}^2(\tau)\bigr)
```

where:
- ``\tau \in (0, 1)`` is the target quantile level (allowing the effective factor rank ``r(\tau)`` to vary across the distribution),
- ``f_t(\tau) \in \mathbb{R}^{r(\tau)}`` and ``\lambda_i(\tau) \in \mathbb{R}^{r(\tau)}`` are canonically normalized quantile factors and loadings,
- ``\sigma_j^2(\tau)`` measures the cross-sectional strength of the ``j``-th quantile factor at level ``\tau``; in a location-scale panel ``X_{it} = \gamma_i' g_t + (\alpha_i' h_t)\varepsilon_{it}``, volatility factors ``h_t`` vanish at the symmetric median (``\tau = 0.5``) but emerge strongly in the tails (``\tau \in \{0.10, 0.15, 0.85, 0.90\}``).

## Empirical Usage

### Quantile Factor Rank Selection

Passing `r = :auto` or calling [`select_qfm_factors`](@ref) evaluates both the rank-minimization threshold ``P_{NT}`` and check-loss information criteria `IC1`–`IC3` of [chen_dolado_gonzalo2021](@cite). Individual quantile fits inside a [`QuantileFactorGrid`](@ref) are retrieved by keyword indexing (`qgrid[tau=0.10]`) and inspected directly with `report`.

```@example fac_qfm
qic = select_qfm_factors(X_qfm, 5, 0.10;
                         standardize=true, robust_scale=true,
                         method=:smoothed_iqr, n_starts=1, max_iter=80, seed=12)
report(qic)
```

```@example fac_qfm
report(qgrid[tau=0.10])
```

### Loading Subspace Constancy Testing

In macro-financial panels, lower-tail co-movement during recessions and tightening cycles often differs from conditional-mean PCA loadings, yielding low spanning ``R^2`` and Koenker–Machado ``R^1(\tau)`` in `test_qfm_spanning`. To test directly whether the loading subspace shifts across quantiles (``H_0: \mathrm{span}(\Lambda(\tau_1)) = \mathrm{span}(\Lambda(\tau_2))``), [`test_qfm_loading_constancy`](@ref) evaluates the Frobenius projection residual ``\|(I - P_{\hat{\Lambda}(\tau_2)}) \hat{\Lambda}(\tau_1)\|_F^2`` via recentered moving-block or wild-panel bootstrap:

```@example fac_qfm
const_test = test_qfm_loading_constancy(qgrid, 0.10, 0.50;
                                        n_boot=19, max_iter=40, seed=22)
report(const_test)
```

### Growth-at-Risk Distributional Forecasting

Following [adrian_boyarchenko_giannone2019](@citet), [`growth_at_risk`](@ref) projects future quantiles of a target macro variable onto extracted quantile factors, applies monotone quantile rearrangement [chernozhukov_fernandez_val_galichon2010](@cite), fits a parametric skewed-``t`` predictive density (`density=:skewed_t`), and reports Growth-at-Risk, expected shortfall, and upside/downside entropy:

```@example fac_qfm
gar = growth_at_risk(qgrid, 1, 1; lags=1, alpha=0.10, density=:skewed_t, seed=33)
report(gar)
```

For heterogeneous-slope panel regressions with interactive quantile fixed effects ``\lambda_i(\tau)' f_t(\tau)``, [`estimate_panel_qfm`](@ref) implements the estimator of [ando_bai2020](@citet).

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `standardize` | `Bool` | `false` | Center and scale columns of `X` before QFM estimation (`true` in `growth_at_risk(X, ...)`). |
| `robust_scale` | `Bool` | `true` | Use median/IQR scaling instead of mean/SD when `standardize=true`. |
| `init` | `Symbol` | `:pca` | Initialization for the first start (`:pca`, `:quantile_svd`, or `:random`). |
| `n_starts` | `Int` | `3` | Multi-start initializations (starts `2..n_starts` use random orthonormal factor matrices). |
| `max_iter` | `Int` | `200` | Maximum alternating iterations per start (`60` in `test_qfm_loading_constancy`). |
| `tol` | `Real` | `1e-7` | Relative objective convergence tolerance (`1e-5` in `test_qfm_loading_constancy`). |
| `method` | `Symbol` | `:iqr` | Optimization kernel: `:iqr` (exact interior-point quantile regression) or `:smoothed_iqr` (convolution-smoothed L-BFGS). |
| `bandwidth` | `Union{Symbol,Real}` | `:auto` | Convolution smoothing bandwidth for `method=:smoothed_iqr` (`:auto` or positive scalar). |
| `kernel` | `Symbol` | `:gaussian` | Smoothing kernel for `method=:smoothed_iqr` (`:gaussian`, `:logistic`, `:epanechnikov`). |
| `cov_type` | `Symbol` | `:none` | Standard-error mode for loadings and factors (`:none`, `:asymptotic`, or `:bootstrap`). |
| `hac_bandwidth` | `Union{Symbol,Int}` | `:auto` | Newey–West lag truncation for asymptotic loading standard errors. |
| `threshold_scale` | `Real` | `1.0` | Multiplier ``c`` on the rank-minimization threshold ``P_{NT}`` in `select_qfm_factors`. |
| `r_pca` | `Union{Int,Symbol}` | `:auto` | Number of conditional-mean PCA factors in `test_qfm_spanning` (`:auto` uses Bai–Ng `criterion`). |
| `threshold` | `Real` | `0.5` | Spanning OLS ``R^2`` cutoff below which a quantile factor is flagged `unspanned`. |
| `bootstrap` | `Symbol` | `:block` | Resampling scheme in `test_qfm_loading_constancy` (`:block` or `:wild`). |
| `n_boot` | `Int` | `200` | Bootstrap replications in `estimate_qfm` (`299` in `test_qfm_loading_constancy` and `forecast`). |
| `rearrange` | `Bool` | `true` | Apply Chernozhukov–Fernández-Val–Galichon monotone quantile sorting in `forecast` and `growth_at_risk`. |
| `alpha` | `Real` | `0.05` | Left-tail risk probability for Growth-at-Risk and expected shortfall. |
| `density` | `Symbol` | `:skewed_t` | Predictive density interpolation family in `growth_at_risk` (`:skewed_t` or `:normal`). |

## Stored Results

| Result Type | Key Fields | Accessors and Post-Estimation Verbs |
|---|---|---|
| `QuantileFactorModel{T}` | `X`, `tau`, `factors`, `loadings`, `sigma_sq`, `common_component`, `residuals`, `objective`, `pseudo_r2`, `r`, `method`, `standardized`, `converged`, `iterations`, `se_loadings`, `se_factors`, `varnames`, `manifest` | `report`, `forecast`, `test_qfm_spanning`, `predict`, `fitted`, `residuals`, `r2`, `nobs`, `save_model` |
| `QuantileFactorGrid{T}` | `taus`, `models`, `r_by_tau`, `varnames`, `manifest` | `report`, `forecast`, `growth_at_risk`, `test_qfm_spanning`, `test_qfm_loading_constancy`, `grid[tau=...]`, `save_model` |
| `QFMICResult{T}` / `QFMSpanningResult{T}` / `QFMLoadingConstancyTest{T}` | `sigma_sq`, `threshold_PNT`, `r_rank`, `r_IC1..3` / `ols_r2`, `quantile_r1`, `cancor`, `unspanned` / `statistic`, `pvalue`, `boot_stats`, `dof` | `report`, `pvalue`, `nobs`, `dof` |
| `GrowthAtRiskResult{T}` | `taus`, `horizon`, `alpha`, `density`, `fitted_quantiles`, `oos_quantiles`, `gar`, `expected_shortfall`, `upside_entropy`, `downside_entropy`, `oos_gar`, `oos_expected_shortfall`, `quantile_score`, `crps`, `pit`, `manifest` | `report`, `save_model` |
| `QuantileFactorPanelModel{T}` | `beta`, `beta_i`, `vcov_mat`, `stderr`, `factors`, `loadings`, `tau`, `r`, `slope`, `converged`, `iterations`, `n_units`, `n_periods`, `varnames` | `report`, `coef`, `stderror`, `vcov`, `residuals`, `fitted`, `nobs` |

## Methodology

Under `method=:iqr`, `estimate_qfm` alternates batched interior-point quantile regressions updating ``\Lambda`` given ``F`` and updating ``F`` given ``\Lambda``, re-imposing the CDG canonical SVD normalization after every step so the check-loss objective decreases monotonically [chen_dolado_gonzalo2021](@cite). Under `method=:smoothed_iqr`, the non-differentiable check loss is replaced by its smooth kernel convolution ``\rho_{\tau,h}(u)`` [he_kong_yu_zhang2022](@cite), enabling quasi-Newton L-BFGS updates with substantial speedups on wide panels.

When `cov_type=:asymptotic`, Powell–Hall–Sheather kernel density estimates of conditional error densities at zero form sandwich standard errors with Newey–West HAC adjustment across time; when `cov_type=:bootstrap`, an asymmetric wild quantile bootstrap aligns every draw via orthogonal Procrustes rotation before computing empirical standard errors.

### Error Diagnostics

- `ArgumentError`: thrown when `tau ∉ (0, 1)`, `r < 1` or `r >= min(T, N)`, `X` contains `NaN` or `Inf`, `tau1` or `tau2` is absent from `qgrid.taus`, or `method`/`kernel`/`cov_type` is invalid.
- Boundary warning: `select_qfm_factors` warns when the selected rank hits `r_max` (`warn_boundary=true`), recommending a larger `r_max`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Static Factor Models](@ref static_factors), [Factor-Augmented VAR](@ref favar), [Quantile VAR](@ref quantile_var), [Quantile Regression](@ref quantile_regression), [Multivariate Time Series API](@ref api_multivariate).
