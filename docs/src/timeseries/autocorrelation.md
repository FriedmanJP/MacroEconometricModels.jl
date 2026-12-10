# [Autocorrelation Analysis](@id autocorrelation)

Time-domain correlation functions quantify serial persistence, lag cutoff structure, and bivariate lead-lag comovement in stationary macroeconomic time series. This page documents sample autocorrelation ([`acf`](@ref)), partial autocorrelation ([`pacf`](@ref)), joint correlogram diagnostics with cumulative Ljung-Box tests ([`acf_pacf`](@ref)), and bivariate cross-correlation ([`ccf`](@ref)).

```@setup acf_ana
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(2026)

qd = load_example(:fred_qd)
sub = dropna(qd[:, ["GDPC1", "UNRATE", "CPIAUCSL"]])
mat = to_matrix(sub)
gdp_g   = 100.0 .* diff(log.(mat[:, 1]))
d_unemp = diff(mat[:, 2])
cpi_inf = 100.0 .* diff(log.(mat[:, 3]))
```

## Syntax

```julia
# Sample autocorrelation with cumulative Ljung-Box Q statistics
r_acf  = acf(y; lags=0, conf_level=DEFAULT_CI_MACRO)

# Partial autocorrelation (:levinson or :ols)
r_pacf = pacf(y; lags=0, method=:levinson, conf_level=DEFAULT_CI_MACRO)

# Combined ACF, PACF, and Ljung-Box correlogram
r_both = acf_pacf(y; lags=0, method=:levinson, conf_level=DEFAULT_CI_MACRO)

# Bivariate cross-correlation function across lags -lags:lags
r_ccf  = ccf(x, y; lags=0, conf_level=DEFAULT_CI_MACRO)
```

All four functions accept real `AbstractVector` inputs or single-variable [`TimeSeriesData`](@ref) containers.

## Quick Start

Compute the joint ACF, PACF, and cumulative Ljung-Box correlogram on quarterly U.S. real GDP growth (`GDPC1` from `:fred_qd`):

```@example acf_ana
r_gdp = acf_pacf(gdp_g; lags=10)
report(r_gdp)
```

Measure the dynamic lead-lag cross-correlation between real GDP growth and quarterly changes in the U.S. unemployment rate (`UNRATE`):

```@example acf_ana
r_okun = ccf(gdp_g, d_unemp; lags=8)
report(r_okun)
```

## Model Specification

For a covariance-stationary sample ``\{y_t\}_{t=1}^n`` with sample mean ``\bar{y}`` and biased sample autocovariance ``\hat{\gamma}(k) = n^{-1}\sum_{t=k+1}^{n} (y_t - \bar{y})(y_{t-k} - \bar{y})``, [`acf`](@ref) and [`acf_pacf`](@ref) compute sample autocorrelations and cumulative Ljung-Box portmanteau statistics [box_jenkins1970](@cite), [hamilton1994](@cite):

```math
\hat{\rho}(k) = \frac{\hat{\gamma}(k)}{\hat{\gamma}(0)}, \qquad Q(K) = n(n + 2)\sum_{k=1}^{K} \frac{\hat{\rho}(k)^2}{n - k}, \qquad k = 1, \ldots, K
```

where:
- ``\hat{\rho}(k) \in [-1, 1]`` is the lag-``k`` sample autocorrelation; under a white-noise null its large-sample standard error is ``1 / \sqrt{n}``, yielding symmetric Bartlett [bartlett1937](@cite) confidence bands ``\pm z_{(1 + c)/2} / \sqrt{n}`` at coverage `conf_level` ``c``
- ``Q(K)`` is the cumulative Ljung-Box portmanteau statistic testing joint white noise ``H_0: \rho(1) = \cdots = \rho(K) = 0`` against a ``\chi^2(K)`` reference distribution
- `lags=0` selects the automatic horizon ``\min\bigl(n - 1, \operatorname{round}(10 \log_{10} n)\bigr)``

The lag-``k`` partial autocorrelation ``\phi_{kk}`` measures the correlation between ``y_t`` and ``y_{t-k}`` after removing linear dependence on intermediate lags ``y_{t-1}, \ldots, y_{t-k+1}``:

```math
y_t = c + \phi_{k1} y_{t-1} + \cdots + \phi_{kk} y_{t-k} + u_t
```

where:
- ``\phi_{kk}`` vanishes identically for ``k > p`` in a pure ``\operatorname{AR}(p)`` process and decays geometrically in an ``\operatorname{MA}(q)`` process
- `method=:levinson` solves the Yule-Walker equations recursively via Levinson-Durbin recursion, while `method=:ols` fits the lag-``k`` OLS regression directly

For two equal-length stationary series ``\{x_t\}`` and ``\{y_t\}``, [`ccf`](@ref) computes the cross-correlation function across negative, zero, and positive leads:

```math
\hat{\rho}_{xy}(k) = \frac{\sum_{t} (x_{t+k} - \bar{x})(y_t - \bar{y})}{n \, s_x s_y}, \qquad k \in \{-K, \ldots, 0, \ldots, K\}
```

where:
- ``s_x = \sqrt{n^{-1}\sum_{t=1}^{n}(x_t - \bar{x})^2}`` and ``s_y = \sqrt{n^{-1}\sum_{t=1}^{n}(y_t - \bar{y})^2}`` are biased sample standard deviations
- Negative lags ``k < 0`` measure correlation between past ``x_{t-|k|}`` and current ``y_t`` (so a peak at ``k < 0`` indicates ``x`` leads ``y``), whereas positive lags ``k > 0`` indicate ``y`` leads ``x``

## Empirical Usage

### Inflation Persistence Correlogram

Unlike quarterly real GDP growth, whose autocorrelation decays rapidly after one to two quarters, quarterly U.S. CPI inflation (`CPIAUCSL` from `:fred_qd`) displays strong positive persistence across multiple years. Estimating [`acf`](@ref) at 95% confidence coverage highlights significant positive autocorrelations throughout the first 12 quarters:

```@example acf_ana
r_inf_acf = acf(cpi_inf; lags=12, conf_level=0.95)
report(r_inf_acf)
```

![Sample autocorrelation and partial autocorrelation correlogram](../assets/plots/spectral_acf.svg)
![Sample autocorrelation and partial autocorrelation correlogram (dark)](../assets/plots/spectral_acf_dark.svg)

### Partial Autocorrelation Order Identification

Inspecting the partial autocorrelation function via [`pacf`](@ref) separates direct autoregressive lags from indirect geometric decay. Estimating the OLS partial autocorrelation (`method=:ols`) on CPI inflation verifies that direct partial dependence concentrates in the first few quarters:

```@example acf_ana
r_inf_pacf = pacf(cpi_inf; lags=10, method=:ols, conf_level=0.95)
report(r_inf_pacf)
```

### Bivariate Lead-Lag Comovement

Evaluating [`ccf`](@ref) between quarterly real GDP growth and CPI inflation illustrates how cross-correlation profiles diagnose dynamic comovement and potential leading-indicator structure prior to fitting multivariate systems:

```@example acf_ana
r_gdp_inf = ccf(gdp_g, cpi_inf; lags=8, conf_level=0.95)
report(r_gdp_inf)
```

Notice that in `r_okun` above, the sharpest negative correlation between real GDP growth and unemployment rate changes appears at lag ``0`` and lag ``-1``, reflecting Okun's law with a slight labor-market adjustment lag behind output fluctuations.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `lags` | `Int` | `0` | Maximum lag ``K`` in `acf`, `pacf`, `acf_pacf`, and `ccf` (`0` selects `min(n - 1, round(Int, 10 * log10(n)))`) |
| `method` | `Symbol` | `:levinson` | Partial autocorrelation algorithm in `pacf` and `acf_pacf`: `:levinson` (Levinson-Durbin recursion) or `:ols` (direct lag regressions) |
| `conf_level` | `Real` | `DEFAULT_CI_MACRO` (`0.68`) | Coverage probability in `(0, 1)` for white-noise Bartlett confidence bounds |

## Stored Results

All four entry points return [`ACFResult`](@ref)`{T}` (subtyping [`AbstractAnalysisResult`](@ref)), supporting [`report`](@ref), [`plot_result`](@ref), and `Tables.jl` column extraction.

| Type | Fields | Accessors |
|---|---|---|
| [`ACFResult`](@ref)`{T}` | `lags::Vector{Int}`, `acf::Vector{T}`, `pacf::Vector{T}`, `ci::T` (half-width ``z_{(1+c)/2}/\sqrt{n}``), `ccf::Union{Nothing,Vector{T}}`, `q_stats::Vector{T}`, `q_pvalues::Vector{T}`, `nobs::Int` | `report`, `plot_result`, `Tables.columns` |

## Methodology

### Positive-Semidefinite Toeplitz Autocovariance

Using the ``1/n`` divisor in ``\hat{\gamma}(k)`` guarantees that the sample Toeplitz autocovariance matrix ``[\hat{\gamma}(|i - j|)]_{i,j=1}^K`` is positive semidefinite for every finite sample [hamilton1994](@cite), ensuring that Levinson-Durbin partial autocorrelations strictly satisfy ``|\hat{\phi}_{kk}| \le 1`` and preventing non-stationary sample AR inversions. When `method=:ols` is chosen, [`pacf`](@ref) constructs the exact ``(n - k) \times (k + 1)`` lag design matrix at each lag ``k`` and extracts the ``k``-th slope via QR least squares.

### Portmanteau Diagnostics

Cumulative Ljung-Box statistics ``Q(K)`` are evaluated at every lag ``K = 1, \ldots, \text{lags}`` using ``\chi^2(K)`` tail probabilities. When applying [`acf_pacf`](@ref) to residuals from an estimated ``\operatorname{ARMA}(p, q)`` model, users should compare ``Q(K)`` against ``\chi^2(K - p - q)`` degrees of freedom (see [Serial Correlation Diagnostics](@ref serial_correlation_tests)).

### Error Diagnostics

- `ArgumentError`: thrown if `length(y) < 3`, `lags < 0`, `lags >= length(y)`, `conf_level` lies outside `(0, 1)`, or `method` is not `:levinson` or `:ols`.
- `DimensionMismatch`: thrown by [`ccf`](@ref) when `length(x) != length(y)`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Spectral Density Estimation](@ref spectral_density), [Cross-Spectral Analysis](@ref cross_spectral), [ARIMA Models](@ref arima), [Serial Correlation Diagnostics](@ref serial_correlation_tests), [Univariate Time Series API](@ref api_timeseries).
