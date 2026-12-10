# [Static Factor Models](@id static_factors)

Static Factor Models compress high-dimensional macroeconomic panels into a small set of orthogonal latent factors by principal components, capturing cross-sectional comovement across dozens or hundreds of time series [stock_watson2002](@cite), [bai_ng2002](@cite). In `MacroEconometricModels.jl`, [`estimate_factors`](@ref) fits unrestricted and block-restricted static PCA factor models paired with factor-rank selection ([`select_factors`](@ref), [`ahn_horenstein`](@ref), [`onatski_ed`](@ref)), scree diagnostics ([`scree_plot_data`](@ref)), and factor-VAR forecasting ([`forecast`](@ref)).

## Syntax

```julia
# Static factor rank selection (Bai-Ng IC, Ahn-Horenstein ER/GR, Onatski ED)
sel = select_factors(X, max_factors; method=:bai_ng, standardize=true)
ah  = ahn_horenstein(X, k_max; demean=true, standardize=true)
ed  = onatski_ed(X, k_max; max_iter=20, standardize=true, demean=true)

# Unrestricted or block-restricted PCA factor estimation
fm  = estimate_factors(X, r; standardize=true, blocks=nothing, varnames=nothing)

# Multi-step forecasting and scree diagnostics
fc  = forecast(fm, h; p=1, ci_method=:theoretical, conf_level=0.68,
               n_boot=1000, rng=Random.default_rng(), seed=nothing)
sc  = scree_plot_data(fm)
```

## Quick Start

```@setup fac_static
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(202627)

md = load_example(:fred_md)
panel_cols = [
    "INDPRO", "IPFPNSS", "IPFINAL", "IPCONGD", "IPMAT", "CUMFNS",
    "PAYEMS", "USGOOD", "MANEMP", "UNRATE", "RPI", "HOUST",
    "CPIAUCSL", "PCEPI", "WPSFD49207", "CES0600000008",
    "FEDFUNDS", "TB3MS", "GS1", "GS10",
]
# Balanced pre-pandemic monthly window (1989-01 to 2018-12) after FRED tcode transforms
md_sub = apply_tcode(md[361:720, panel_cols])
X_md = md_sub.data[3:end, :]
```

Select the number of static factors on the 20-series `FRED-MD` panel using the eigenvalue-ratio and growth-ratio criteria of [ahn_horenstein2013](@citet), then estimate a three-factor static PCA model:

```@example fac_static
ah = select_factors(X_md, 8; method=:ahn_horenstein)
report(ah)
```

```@example fac_static
fm = estimate_factors(X_md, 3; standardize=true, varnames=panel_cols)
report(fm)
```

## Model Specification

Given a stationary ``T \times N`` macroeconomic panel ``X`` (typically transformed via `apply_tcode` and standardized to zero mean and unit variance [mccracken_ng2016](@cite)), the static approximate factor model decomposes each observation vector ``X_t \in \mathbb{R}^N`` into an ``r``-dimensional common component and weakly cross-sectionally correlated idiosyncratic noise ``e_t`` [bai_ng2002](@cite):

```math
X_t = \Lambda F_t + e_t, \qquad
\frac{1}{T} F' F = I_r, \qquad
\Lambda' \Lambda = \mathrm{diag}(\lambda_1, \dots, \lambda_r)
```

where:
- ``F \in \mathbb{R}^{T \times r}`` collects the estimated latent factors normalized to orthonormal columns with ``F' F / T = I_r``,
- ``\Lambda \in \mathbb{R}^{N \times r}`` holds the factor loading matrix whose orthogonal columns scale with the leading eigenvalues ``\lambda_1 \ge \dots \ge \lambda_r`` of ``X' X / (NT)``,
- ``e_t \in \mathbb{R}^N`` represents series-specific idiosyncratic fluctuations orthogonal to the factor space,
- under block restrictions (`blocks::Dict{Symbol,Vector{Int}}`), loadings are constrained to zero outside each named variable block so factors represent interpretable sectoral aggregates (such as real activity versus nominal prices and rates).

## Empirical Usage

### Factor Rank Selection Criteria

Determining the static rank ``r`` combines three complementary statistical methods: Bai–Ng panel information criteria ``IC_{p1}, IC_{p2}, IC_{p3}`` ([bai_ng2002](@cite)), Ahn–Horenstein eigenvalue-ratio and growth-ratio statistics ([ahn_horenstein2013](@cite)), and Onatski's edge-distribution (ED) estimator ([onatski2010](@cite)), which isolates spiked factor eigenvalues above the bulk Marchenko–Pastur edge without tuning a penalty scale.

```@example fac_static
ed = select_factors(X_md, 8; method=:onatski_ed)
report(ed)
```

![Static PCA factor extraction and explained variance scree diagnostics](../assets/plots/model_factor_static.svg)
![Static PCA factor extraction and explained variance scree diagnostics (dark)](../assets/plots/model_factor_static_dark.svg)

Across the 20-series `FRED-MD` panel, the leading factors capture the majority of shared macroeconomic variation in industrial production, payroll employment, consumer inflation, and Treasury yields.

### Block-Restricted Factor Extraction

Passing a `blocks` dictionary to [`estimate_factors`](@ref) partitions the panel into named economic sectors and extracts dedicated block-specific factors with zero cross-block loadings, aiding economic interpretation when real, price, and interest-rate blocks move asynchronously.

```@example fac_static
fm_blk = estimate_factors(X_md, 3;
                          blocks=Dict(
                              :real => collect(1:12),
                              :prices => collect(13:16),
                              :rates => collect(17:20),
                          ),
                          varnames=panel_cols)
report(fm_blk)
```

### Multi-Step Factor Forecasting

Calling [`forecast`](@ref) on a fitted `FactorModel` estimates an auxiliary VAR(``p``) on the extracted factors ``\hat{F}_t``, projects the factors ``h`` periods ahead with theoretical Gaussian or bootstrap uncertainty bands, and maps factor forecasts back to all ``N`` panel observables through ``\hat{\Lambda}`` [stock_watson2002](@cite).

```@example fac_static
fc_fm = forecast(fm, 6; p=2, ci_method=:theoretical, conf_level=0.68)
report(fc_fm)
```

![Multi-step static factor model forecasts across observables](../assets/plots/forecast_factor.svg)
![Multi-step static factor model forecasts across observables (dark)](../assets/plots/forecast_factor_dark.svg)

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `standardize` | `Bool` | `true` | Standardize columns of `X` to zero mean and unit variance before SVD/PCA. |
| `blocks` | `Union{Nothing,Dict{Symbol,Vector{Int}}}` | `nothing` | Optional named variable-index blocks imposing zero cross-block loading restrictions in `estimate_factors`. |
| `varnames` | `Union{Nothing,Vector{String}}` | `nothing` | Observable variable labels attached to tables and plots. |
| `method` | `Symbol` | `:bai_ng` | Rank-selection estimator in `select_factors`: `:bai_ng`, `:ahn_horenstein`, or `:onatski_ed`. |
| `demean` | `Bool` | `true` | Subtract column means before eigendecomposition in `ahn_horenstein` and `onatski_ed`. |
| `max_iter` | `Int` | `20` | Maximum threshold-calibration iterations in `onatski_ed`. |
| `p` | `Int` | `1` | Auxiliary factor VAR lag order used by `forecast(::FactorModel, h)`. |
| `ci_method` | `Symbol` | `:theoretical` | Forecast uncertainty band method (`:none`, `:theoretical`, or `:bootstrap`). |
| `conf_level` | `Real` | `0.68` | Nominal forecast interval coverage (`DEFAULT_CI_MACRO`). |
| `n_boot` | `Int` | `1000` | Bootstrap replications when `ci_method === :bootstrap`. |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Deterministic integer seed for bootstrap forecasting. |

## Stored Results

| Result Type | Key Fields | Accessors and Post-Estimation Verbs |
|---|---|---|
| `FactorModel{T}` | `X`, `factors` (`T×r`), `loadings` (`N×r`), `eigenvalues`, `explained_variance`, `cumulative_variance`, `r`, `standardized`, `block_names`, `varnames` | `report`, `plot_result`, `forecast`, `scree_plot_data`, `predict`, `residuals`, `r2`, `nobs`, `dof`, `save_model` |
| `AhnHorensteinResult{T}` | `eigenvalues`, `mock_eigenvalue`, `er`, `gr`, `r_er`, `r_gr`, `k_max`, `n_obs`, `n_vars` | `report`, `nobs` |
| `OnatskiEDResult{T}` | `eigenvalues`, `r_ed`, `delta`, `iterations`, `converged`, `k_max`, `n_obs`, `n_vars` | `report`, `nobs` |
| `FactorForecast{T}` | `factors`, `observables`, `factors_lower`, `factors_upper`, `observables_lower`, `observables_upper`, `factors_se`, `observables_se`, `horizon`, `conf_level`, `ci_method` | `report`, `plot_result`, `point_forecast`, `lower_bound`, `upper_bound`, `forecast_horizon` |

## Methodology

Principal components solves ``\min_{F, \Lambda} (NT)^{-1} \sum_{i,t} (X_{it} - \lambda_i' f_t)^2`` by thin SVD of the standardized panel ``X`` (or eigendecomposition of the smaller of ``X' X`` and ``X X'``), yielding ``\sqrt{\min(N, T)}``-consistent estimates of the factor space up to an invertible ``r \times r`` rotation [bai_ng2002](@cite).

The three Bai–Ng criteria minimize ``\ln V(k) + k \, g_m(N, T)`` where ``V(k)`` is the average squared idiosyncratic residual variance for ``k`` factors. Ahn–Horenstein maximizes consecutive eigenvalue ratios ``\mathrm{ER}(k) = \tilde{\lambda}_k / \tilde{\lambda}_{k+1}`` and log-variance growth ratios ``\mathrm{GR}(k)`` [ahn_horenstein2013](@cite), while Onatski's edge-distribution algorithm iterates a slope regression on ordered bulk eigenvalues to calibrate the spacing threshold ``\delta`` separating spiked factor eigenvalues from the idiosyncratic bulk [onatski2010](@cite).

### Error Diagnostics

- `ArgumentError`: thrown when `r < 1`, `r > min(size(X)...)`, `max_factors` exceeds `min(T, N) - 1`, `X` contains `NaN` or `Inf`, `blocks` indices fall outside `1:N`, or `method` is unrecognized.
- `DimensionMismatch`: thrown when `varnames` length does not equal `size(X, 2)`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Dynamic Factor Models](@ref dynamic_factors), [Generalized Dynamic Factor Models](@ref generalized_dfm), [Quantile Factor Models](@ref quantile_factors), [Factor-Augmented VAR](@ref favar), [Macroeconomic Benchmark Datasets](@ref macroeconomic_datasets), [Stationarity Transformations](@ref stationarity_transforms), [Multivariate Time Series API](@ref api_multivariate).
