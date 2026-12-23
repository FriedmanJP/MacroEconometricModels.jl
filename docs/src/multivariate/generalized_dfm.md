# [Generalized Dynamic Factor Models](@id generalized_dfm)

Generalized Dynamic Factor Models (GDFMs) allow infinitely many dynamic factor lags driven by ``q`` pervasive common shocks and weakly cross-sectionally correlated idiosyncratic disturbances, recovering common components nonparametrically in the frequency domain via dynamic principal components [forni_hallin_lippi_reichlin2000](@cite), [forni_hallin_lippi_reichlin2005](@cite). In `MacroEconometricModels.jl`, [`estimate_gdfm`](@ref) combines spectral estimation, one-sided FHLR projection, dynamic-rank selection ([`test_onatski_q`](@ref), [`select_gdfm_factors`](@ref), [`bai_ng_q`](@ref), [`amengual_watson_q`](@ref)), band-pass extraction ([`bandpass_gdfm`](@ref), [`eurocoin_indicator`](@ref)), ragged-edge [`nowcast`](@ref), and extensions to block-VAR FHLZ ([`estimate_gdfm_fhlz`](@ref)), cointegrated ``I(1)`` ([`estimate_gdfm_i1`](@ref)), and time-varying ([`estimate_tv_gdfm`](@ref)) panels.

## Syntax

```julia
# Dynamic factor rank testing and information criteria
qtest = test_onatski_q(X, k0, k1; bandwidth=nothing, n_blocks=nothing,
                       kernel=:bartlett, freq=nothing, standardize=true,
                       demean=true, n_sim=5000, seed=nothing)
qsel  = select_gdfm_factors(X, max_q; method=:hallin_liska)
bnq   = bai_ng_q(X, r; p=1, δ=0.1, m=1, standardize=true)
awq   = amengual_watson_q(X, r; p=1, standardize=true)

# Spectral Generalized Dynamic Factor Model (two-sided + one-sided FHLR)
gdfm  = estimate_gdfm(X, q; standardize=true, bandwidth=0, kernel=:bartlett,
                      r=0, varnames=nothing, spectral=:lag_window,
                      allow_missing=false, em_max_iter=50, em_tol=1e-4,
                      n_lags_proj=0)

# Frequency-band extraction, real-time indicator, forecasting, and nowcasting
bp    = bandpass_gdfm(gdfm, (2π / 32, 2π / 6); r=gdfm.r)
ec    = eurocoin_indicator(X, target, q; cutoff=π / 6, r=0, bandwidth=0)
nc    = nowcast(gdfm, X_ragged, h=0; n_lags=2, dates=nothing)
fc    = forecast(gdfm, h; method=:ar, ci_method=:theoretical, conf_level=0.68)
hd    = historical_decomposition(gdfm; by=:dynamic_pc)

# FHLZ one-sided block-VAR, cointegrated I(1), and time-varying extensions
fhlz  = estimate_gdfm_fhlz(X, q; bandwidth=0, p_max=5, n_perm=30, irf_horizon=40)
i1m   = estimate_gdfm_i1(X_levels, q; p_max=4, n_perm=25, trend=:constant)
tvg   = estimate_tv_gdfm(X, q; time_bandwidth=0.0, lag_bandwidth=0, n_grid=25)
```

## Quick Start

Test the dynamic factor rank ``H_0: q = 1`` against ``1 < q \le 5`` using Onatski's complex Tracy–Widom spacing-ratio test ([onatski2009](@cite)) on the 15-series `FRED-MD` panel:

```@example fac_gdfm
using MacroEconometricModels

md = load_example(:fred_md)
panel_cols = [
    "INDPRO", "IPFPNSS", "IPFINAL", "IPCONGD", "IPMAT", "CUMFNS",
    "PAYEMS", "MANEMP", "UNRATE", "RPI", "HOUST",
    "CPIAUCSL", "PCEPI", "FEDFUNDS", "GS10",
]
md_sub = apply_tcode(md[481:720, panel_cols])
X_md = md_sub.data[3:end, :]

q_test = test_onatski_q(X_md, 1, 5; seed=101)
report(q_test)
```

Fit a two-shock Generalized Dynamic Factor Model on the same 15-series `FRED-MD` panel:

```@example fac_gdfm
gdfm = estimate_gdfm(X_md, 2; r=4, varnames=panel_cols)
report(gdfm)
```

## Model Specification

In the Generalized Dynamic Factor Model of [forni_hallin_lippi_reichlin2000](@citet), each panel series ``X_{it}`` splits into an infinite-order moving-average common component ``\chi_{it}`` driven by ``q`` mutually orthogonal pervasive white-noise shocks ``u_t \in \mathbb{R}^q`` and a weakly cross-sectionally correlated idiosyncratic process ``\xi_{it}``:

```math
X_t = \chi_t + \xi_t = \sum_{k=0}^{\infty} B_k u_{t-k} + \xi_t, \qquad
\Sigma_X(\omega) = \Sigma_\chi(\omega) + \Sigma_\xi(\omega)
```

where:
- ``\Sigma_X(\omega) = \frac{1}{2\pi} \sum_{k=-M}^{M} w_M(k)\, \Gamma_X(k)\, e^{-i k \omega}`` is the ``N \times N`` lag-window spectral density matrix at angular frequency ``\omega \in [-\pi, \pi]``,
- ``\Sigma_\chi(\omega)`` has rank ``q`` almost everywhere with ``q`` diverging dynamic eigenvalues ``\lambda_1(\omega) \ge \dots \ge \lambda_q(\omega) \to \infty`` as ``N \to \infty``,
- ``\Sigma_\xi(\omega)`` has uniformly bounded eigenvalues across ``N`` and ``\omega``, separating common co-movement from idiosyncratic noise asymptotically,
- two-sided dynamic principal components project onto the ``q`` leading complex eigenvectors of ``\Sigma_X(\omega)``, while the one-sided FHLR estimator ([forni_hallin_lippi_reichlin2005](@cite)) recovers real-time estimates ``\hat{\chi}_{t}^{\text{1s}}`` via generalized eigenvectors of the time-domain common-to-idiosyncratic covariance pencil ``(\hat{\Gamma}_\chi(0), \hat{\Gamma}_\xi(0))``.

## Empirical Usage

### Dynamic Factor Rank Selection

Selecting ``q`` before estimating a GDFM prevents overfitting idiosyncratic eigenvalues or dropping pervasive dynamic shocks. In addition to [`test_onatski_q`](@ref), [`select_gdfm_factors`](@ref) implements the subpanel spectral log-criterion of [hallin_liska2007](@citet) (`method=:hallin_liska`), the static-residual eigenvalue criteria of [bai_ng2007](@citet) (`:bai_ng`), and the VAR-residual static criterion of [amengual_watson2007](@citet) (`:amengual_watson`).

```@example fac_gdfm
bnq = bai_ng_q(X_md, 4; p=2)
fig_eigs = plot_result(gdfm; view=:eigenvalues)
report(bnq)
```

![Dynamic spectral eigenvalues across frequencies in a Generalized Dynamic Factor Model](../assets/plots/gdfm_eigenvalues.svg)
![Dynamic spectral eigenvalues across frequencies in a Generalized Dynamic Factor Model (dark)](../assets/plots/gdfm_eigenvalues_dark.svg)

Inspecting the dynamic eigenvalue spectrum across ``\omega \in [0, \pi]`` verifies a sharp spectral gap between the leading ``q`` common eigenvalues and the flat idiosyncratic bulk [mccracken_ng2016](@cite).

### Band-Pass Common Cycle Extraction

Calling [`bandpass_gdfm`](@ref) integrates the spectral density of the common component strictly over a target frequency band—for monthly data, ``(2\pi / 96, 2\pi / 18)`` isolates business-cycle fluctuations of 1.5 to 8 years—delivering both two-sided smoothed and one-sided real-time common cycles alongside per-series business-cycle variance shares.

```@example fac_gdfm
bp = bandpass_gdfm(gdfm, (2π / 96, 2π / 18))
report(bp)
```

### Real-Time Coincident Indicators

For real-time medium-to-long-run growth tracking in the spirit of Eurocoin ([altissimo2010](@cite)), [`eurocoin_indicator`](@ref) projects the low-pass common component onto a chosen target series:

```@example fac_gdfm
ec = eurocoin_indicator(X_md, X_md[:, 1], 2; cutoff=π / 6, r=4)
report(ec)
```

### Nonparametric Ragged-Edge Nowcasting

On a fitted GDFM, generic `nowcast(gdfm, X_ragged, h; n_lags=2)` applies Wiener–Kolmogorov spectral projection over any ragged-edge missing-data pattern without imposing a parametric state-space VAR:

```@example fac_gdfm
X_ragged = copy(X_md[(end - 11):end, :])
X_ragged[end, [1, 4, 10]] .= NaN
nc_wk = nowcast(gdfm, X_ragged, 0; n_lags=2)
report(nc_wk)
```

### Multi-Step Spectral Forecasting

Calling [`forecast`](@ref) projects one-sided GDFM factors forward with analytical or bootstrap uncertainty bands:

```@example fac_gdfm
fc_gdfm = forecast(gdfm, 6; method=:ar, ci_method=:theoretical)
report(fc_gdfm)
```

For structural singular block-VAR models without finite static-rank assumptions, [`estimate_gdfm_fhlz`](@ref) implements [forni_hallin_lippi_zaffaroni2015](@citet); for cointegrated ``I(1)`` panels in levels, [`estimate_gdfm_i1`](@ref) implements [barigozzi_lippi_luciani2021](@citet); and for smoothly evolving spectral structures, [`estimate_tv_gdfm`](@ref) implements [barigozzi_hallin_soccorsi_vonsachs2021](@citet).

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `standardize` | `Bool` | `true` | Standardize panel columns before lag-window spectral estimation. |
| `bandwidth` | `Int` | `0` | Lag-window truncation `M` (`0` selects `max(3, round(0.5 * sqrt(T)))`; `nothing` in `test_onatski_q`). |
| `kernel` | `Symbol` | `:bartlett` | Spectral lag-window kernel (`:bartlett`, `:parzen`, `:tukey`; `:tukey_hanning` also in `test_onatski_q`). |
| `r` | `Int` | `0` | Number of generalized one-sided static factors (`0` selects automatically). |
| `spectral` | `Symbol` | `:lag_window` | Spectral density estimator (`:lag_window`, FHLR lag-window estimator). |
| `allow_missing` | `Bool` | `false` | Impute `NaN` entries via cross-sectional EM-PCA and spectral EM iteration. |
| `em_max_iter` | `Int` | `50` | Maximum EM iterations when `allow_missing=true`. |
| `em_tol` | `Real` | `1e-4` | Convergence tolerance for missing-data spectral EM. |
| `n_lags_proj` | `Int` | `0` | Past lags stacked in one-sided FHLR projection weights `Z`. |
| `method` | `Symbol` | `:hallin_liska` | Selector in `select_gdfm_factors` (`:hallin_liska`, `:onatski`, `:bai_ng`, `:amengual_watson`); `:ar` in `forecast(::GeneralizedDynamicFactorModel)`. |
| `cutoff` | `Real` | `π / 6` | Low-pass cutoff frequency in `eurocoin_indicator`. |
| `n_lags` | `Int` | `2` | Lag window included in Wiener–Kolmogorov `nowcast(::GeneralizedDynamicFactorModel)`. |
| `p_max` | `Int` | `5` | Maximum block-VAR lag order in `estimate_gdfm_fhlz` (`4` in `estimate_gdfm_i1`). |
| `n_perm` | `Int` | `30` | Cross-sectional block permutations averaged in `estimate_gdfm_fhlz` (`25` in `estimate_gdfm_i1`). |
| `time_kernel` | `Symbol` | `:epanechnikov` | Local-time smoothing kernel in `estimate_tv_gdfm`. |
| `n_grid` | `Int` | `25` | Number of rescaled time grid points ``u \in [0, 1]`` in `estimate_tv_gdfm`. |

## Stored Results

| Result Type | Key Fields | Accessors and Post-Estimation Verbs |
|---|---|---|
| `GeneralizedDynamicFactorModel{T}` | `X`, `factors`, `common_component`, `idiosyncratic`, `loadings_spectral`, `spectral_density_X`, `spectral_density_chi`, `eigenvalues_spectral`, `frequencies`, `q`, `r`, `Z`, `factors_onesided`, `common_component_onesided`, `variance_explained`, `varnames` | `report`, `plot_result`, `forecast`, `nowcast`, `historical_decomposition`, `bandpass_gdfm`, `common_variance_share`, `predict`, `residuals`, `save_model` |
| `OnatskiQTestResult{T}` / `HallinLiskaResult{T}` / `BaiNgQResult{T}` / `AmengualWatsonResult` | `statistic`, `pvalue`, `crit_vals`, `k0`, `k1`, `rejected_05` / `q`, `stability_interval` / `q_D1`, `q_D2`, `D1`, `D2` / `q`, `r_IC1..3` | `report`, `pvalue`, `nobs` |
| `BandPassGDFMResult{T}` / `EurocoinResult{T}` / `GDFMNowcastResult{T}` | `common_twosided`, `common_onesided`, `variance_share`, `band` / `indicator`, `target_lowpass`, `weights`, `r2` / `nowcast`, `se`, `panel_imputed`, `observed_mask` | `report`, `save_model` |
| `FHLZModel{T}` / `CointegratedGDFM{T}` / `TimeVaryingGDFM{T}` | `common_component`, `impulse_filters`, `innovations` / `common_levels`, `long_run_impact`, `B0`, `n_permanent` / `eigenvalues_path`, `variance_share_path`, `u_grid` | `report`, `irf`, `fevd`, `historical_decomposition`, `forecast`, `common_variance_share` |

## Methodology

`estimate_gdfm` computes lag-window spectral densities ``\hat{\Sigma}_X(\omega_m)`` on an equispaced grid of ``2M + 1`` frequencies in ``[-\pi, \pi]``, retains the ``q`` leading Hermitian eigenpairs at every frequency to construct ``\hat{\Sigma}_\chi(\omega_m)`` and ``\hat{\Sigma}_\xi(\omega_m) = \hat{\Sigma}_X(\omega_m) - \hat{\Sigma}_\chi(\omega_m)``, and inverse-Fourier transforms both spectra back to the time domain to recover autocovariances ``\hat{\Gamma}_\chi(k)`` and ``\hat{\Gamma}_\xi(k)`` [forni_hallin_lippi_reichlin2005](@cite). Generalized eigenvectors solving ``\hat{\Gamma}_\chi(0) z = \mu \hat{\Gamma}_\xi(0) z`` produce one-sided contemporaneous projection weights `Z` that avoid the end-of-sample truncation bias of two-sided filters.

In [`test_onatski_q`](@ref), the maximum eigenvalue spacing ratio ``\hat{R}(k_0, k_1) = \max_{k_0 < i \le k_1} (\hat{\lambda}_i - \hat{\lambda}_{i+1}) / (\hat{\lambda}_{i+1} - \hat{\lambda}_{i+2})`` is evaluated by default at interior frequency ``\omega = \pi / 2`` against tabulated complex Tracy–Widom ``\mathrm{TW}_2`` quantiles (or simulated via Dumitriu–Edelman GUE draws when ``k_1 - k_0 > 15`` or when explicit multi-block `n_blocks > 1` medians are requested) [onatski2009](@cite).

### Error Diagnostics

- `ArgumentError`: thrown when `q < 1`, `q >= size(X, 2)`, `r > 0 && r < q`, `k0 < 0` or `k1 <= k0` in `test_onatski_q`, `band` violates ``0 \le \omega_1 < \omega_2 \le \pi``, `X` contains `NaN` with `allow_missing=false`, or `kernel`/`spectral` is invalid.
- `DimensionMismatch`: thrown when `size(X_ragged, 2) != size(gdfm.X, 2)` in `nowcast` or `length(target) != size(X, 1)` in `eurocoin_indicator`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Static Factor Models](@ref static_factors), [Dynamic Factor Models](@ref dynamic_factors), [Forecast Error Variance Decomposition](@ref variance_decomposition), [Dynamic Factor Nowcasting](@ref nowcast_dfm), [Spectral Density Estimation](@ref spectral_density), [Multivariate Time Series API](@ref api_multivariate).
