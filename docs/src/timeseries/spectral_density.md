# [Spectral Density Estimation](@id spectral_density)

Spectral density estimation decomposes the variance of a stationary time series across angular frequencies ``\omega \in [0, \pi]``, revealing dominant business-cycle periodicities, seasonal peaks, and departures from white noise. This page documents the tapered periodogram ([`periodogram`](@ref)), consistent nonparametric and parametric estimators ([`spectral_density`](@ref) with `:welch`, `:smoothed`, and `:ar`), integrated frequency-band power ([`band_power`](@ref)), and exact frequency-domain white-noise tests ([`test_fisher`](@ref), [`test_bartlett_white_noise`](@ref)).

```@setup spec_dens
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(2026)

qd = load_example(:fred_qd)
gdp_g = 100.0 .* diff(log.(filter(isfinite, qd[:, "GDPC1"])))

# Stationary AR(2) process with cyclical spectral peak at period 16 (ω₀ = 2π/16 ≈ 0.393)
ar2_sim = dgp_ar2_peak(rng; period=16.0, modulus=0.85, sigma=1.0, T=256)
y_cyc = ar2_sim.y

# Pure Gaussian white noise for spectral diagnostic contrast
y_wn = randn(rng, 256)
```

## Syntax

```julia
# Tapered FFT periodogram
r_per  = periodogram(y; window=:rectangular, conf_level=DEFAULT_CI_MACRO)

# Consistent spectral density estimators (:welch, :smoothed, :ar)
r_w    = spectral_density(y; method=:welch, window=:hann, conf_level=DEFAULT_CI_MACRO,
                          segment_length=0, overlap=0.5)
r_sm   = spectral_density(y; method=:smoothed, window=:rectangular,
                          conf_level=DEFAULT_CI_MACRO, bandwidth=0)
r_ar   = spectral_density(y; method=:ar, conf_level=DEFAULT_CI_MACRO,
                          order=0, n_freq=256)

# Integrated variance inside radian band [f_low, f_high]
pwr    = band_power(r_w, f_low, f_high)

# Spectral white-noise hypothesis tests
r_fish = test_fisher(y)
r_bart = test_bartlett_white_noise(y)
```

[`periodogram`](@ref), [`spectral_density`](@ref), [`test_fisher`](@ref), and [`test_bartlett_white_noise`](@ref) accept real `AbstractVector` inputs or single-variable [`TimeSeriesData`](@ref) containers.

## Quick Start

Estimate the power spectral density of quarterly U.S. real GDP growth (`GDPC1` from `:fred_qd`) using Welch's overlapping-segment estimator:

```@example spec_dens
r_gdp_welch = spectral_density(gdp_g; method=:welch)
report(r_gdp_welch)
```

Fit Burg's AIC-selected parametric autoregressive spectrum on the same GDP growth series for a smooth high-resolution spectral curve:

```@example spec_dens
r_gdp_ar = spectral_density(gdp_g; method=:ar)
report(r_gdp_ar)
```

## Model Specification

For a covariance-stationary process ``\{y_t\}`` with absolutely summable autocovariances ``\gamma(k)``, the population spectral density [hamilton1994](@cite) transforms autocovariances into frequency space:

```math
f(\omega) = \frac{1}{2\pi}\sum_{k=-\infty}^{\infty} \gamma(k)\, e^{-i\omega k}, \qquad \operatorname{Var}(y_t) = \gamma(0) = 2\int_{0}^{\pi} f(\omega)\, d\omega
```

where:
- ``\omega \in [0, \pi]`` is angular frequency in radians per observation (period ``2\pi / \omega``; for quarterly data, the 6-to-32-quarter business-cycle band [baxter_king1999](@cite) is ``[2\pi / 32,\, 2\pi / 6] \approx [0.196, 1.047]``)
- ``f(\omega) \ge 0`` is symmetric around ``\omega = 0`` and flat at ``\sigma^2 / (2\pi)`` for white noise

[`periodogram`](@ref) evaluates the sample tapered periodogram directly, while [`spectral_density`](@ref) achieves statistical consistency via three complementary estimators:

```math
I_n(\omega_k) = \frac{1}{2\pi n U}\left|\sum_{t=1}^{n} w_t (y_t - \bar{y}) e^{-i\omega_k t}\right|^2, \qquad \hat{f}_{\text{AR}}(\omega) = \frac{\hat{\sigma}^2}{2\pi\left|1 + \sum_{j=1}^{p} \hat{a}_j e^{-i\omega j}\right|^2}
```

where:
- ``w_t`` is the data window (`window`) with energy normalization ``U = n^{-1}\sum_{t=1}^n w_t^2`` controlling spectral leakage
- `method=:welch` averages tapered periodograms across overlapping segments of length `segment_length` with fractional overlap `overlap`
- `method=:smoothed` applies a Daniell moving-average kernel of half-width ``m`` (`bandwidth`) across adjacent Fourier frequencies
- `method=:ar` computes ``(\hat{a}_1, \ldots, \hat{a}_p, \hat{\sigma}^2)`` via Burg's reflection-coefficient recursion with order `order` (or AIC-selected order when `order=0`)
- [`band_power`](@ref) approximates ``\int_{f_{\text{low}}}^{f_{\text{high}}} \hat{f}(\omega)\,d\omega`` via clipped trapezoidal quadrature

## Empirical Usage

### Tapered Periodogram

Evaluating the Hann-tapered raw periodogram on quarterly real GDP growth provides full frequency resolution across Fourier bins ``\omega_k = 2\pi k / n``, though pointwise variance remains non-vanishing without smoothing or segment averaging:

```@example spec_dens
r_per = periodogram(gdp_g; window=:hann)
report(r_per)
```

![Estimated spectral density with confidence bands](../assets/plots/spectral_density.svg)
![Estimated spectral density with confidence bands (dark)](../assets/plots/spectral_density_dark.svg)

### Daniell Kernel Smoothing

Applying Daniell smoothing (`method=:smoothed`) to the cyclical AR(2) benchmark (`y_cyc`, whose population peak lies at period 16, ``\omega_0 = 2\pi / 16 \approx 0.393``) reduces periodogram variance by averaging ``2m + 1`` adjacent Fourier bins:

```@example spec_dens
r_smth = spectral_density(y_cyc; method=:smoothed, bandwidth=4)
report(r_smth)
```

### Parametric Burg Autoregressive Spectrum

When sample length is modest, Burg's parametric AR estimator resolves sharp cyclical resonances cleanly without sacrificing low-frequency resolution to short Welch segments:

```@example spec_dens
r_ar_cyc = spectral_density(y_cyc; method=:ar, n_freq=256)
report(r_ar_cyc)
```

### Spectral White-Noise Tests

To test whether a series contains hidden periodicities or deviates from a flat white-noise spectrum [bartlett1937](@cite), [box_jenkins1970](@cite), [`test_fisher`](@ref) evaluates Fisher's exact maximum-ordinate ``g``-statistic and [`test_bartlett_white_noise`](@ref) evaluates the Kolmogorov-Smirnov cumulative periodogram statistic:

```@example spec_dens
r_fish_cyc = test_fisher(y_cyc)
report(r_fish_cyc)
```

```@example spec_dens
r_bart_wn = test_bartlett_white_noise(y_wn)
report(r_bart_wn)
```

Fisher's exact test decisively rejects white noise on `y_cyc` near its resonant frequency ``\omega_0 \approx 0.393``, whereas Bartlett's cumulative periodogram test does not reject white noise on the Gaussian benchmark `y_wn`.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:welch` | Estimator in `spectral_density`: `:welch` (overlapping segments), `:smoothed` (Daniell kernel), or `:ar` (parametric Burg) |
| `window` | `Symbol` | `:rectangular` (`periodogram`, `:smoothed`), `:hann` (`:welch`) | Data taper: `:rectangular`, `:bartlett`, `:hann`, `:hanning`, `:hamming`, `:blackman`, `:tukey`, or `:flat_top` |
| `conf_level` | `Real` | `DEFAULT_CI_MACRO` (`0.68`) | Coverage probability in `(0, 1)` for pointwise ``\chi^2`` spectral confidence bands |
| `segment_length` | `Int` | `0` | Welch segment length when `method=:welch` (`0` uses `max(16, n ÷ 4)`) |
| `overlap` | `Real` | `0.5` | Fractional segment overlap in `[0, 1)` when `method=:welch` |
| `bandwidth` | `Int` | `0` | Daniell kernel half-width ``m`` when `method=:smoothed` (`0` uses `max(1, round(Int, √n))`) |
| `order` | `Int` | `0` | Parametric AR order ``p`` when `method=:ar` (`0` selects automatically by Burg AIC) |
| `n_freq` | `Int` | `256` | Number of angular frequency grid points on ``[0, \pi]`` when `method=:ar` |

## Stored Results

`SpectralDensityResult` subtypes [`AbstractAnalysisResult`](@ref); both spectral white-noise test results subtype `StatsAPI.HypothesisTest` and implement `StatsAPI.pvalue`, `StatsAPI.nobs`, and [`report`](@ref).

| Type | Fields | Accessors |
|---|---|---|
| [`SpectralDensityResult`](@ref)`{T}` | `freq::Vector{T}`, `density::Vector{T}`, `ci_lower::Vector{T}`, `ci_upper::Vector{T}`, `method::Symbol`, `bandwidth::T`, `nobs::Int` | `band_power`, `report`, `plot_result`, `Tables.columns` |
| [`FisherTestResult`](@ref)`{T}` | `statistic::T` (Fisher's ``g``), `pvalue::T`, `peak_freq::T`, `nobs::Int` | `StatsAPI.pvalue`, `StatsAPI.nobs`, `report` |
| [`BartlettWhiteNoiseResult`](@ref)`{T}` | `statistic::T` (KS ``D``), `pvalue::T`, `nobs::Int` | `StatsAPI.pvalue`, `StatsAPI.nobs`, `report` |

## Methodology

### Chi-Squared Confidence Intervals

Under standard regularity conditions [hamilton1994](@cite), ``\nu \hat{f}(\omega) / f(\omega) \sim \chi^2(\nu)``, yielding pointwise ``(1 - \alpha)`` confidence bands ``\bigl[\nu \hat{f}(\omega)/\chi^2_{\nu, 1 - \alpha/2},\; \nu \hat{f}(\omega)/\chi^2_{\nu, \alpha/2}\bigr]``. Equivalent degrees of freedom equal ``\nu = 2`` for the unaveraged periodogram, ``\nu = 2 n_{\text{seg}}`` for Welch averaging, ``\nu = 2(2m + 1)`` for the Daniell kernel, and ``\nu = 2n / p`` for Burg's AR(``p``) spectrum. Burg's recursion minimizes the sum of forward and backward linear prediction errors at each lag order, guaranteeing reflection coefficients strictly inside ``(-1, 1)`` and a stationary estimated AR polynomial.

### Exact White-Noise Tail Probabilities

Over the ``m = \lfloor (n - 1) / 2 \rfloor`` interior Fourier frequencies ``\omega_j = 2\pi j / n``, [`test_fisher`](@ref) computes ``g = \max_j I(\omega_j) / \sum_{j=1}^m I(\omega_j)`` and evaluates Fisher's exact alternating sum ``\Pr(g > x) = \sum_{k=1}^{\min(m, \lfloor 1/x \rfloor)} (-1)^{k+1} \binom{m}{k}(1 - kx)^{m-1}`` in arbitrary-precision `BigFloat` arithmetic to prevent catastrophic cancellation for large ``m``. [`test_bartlett_white_noise`](@ref) forms the normalized cumulative periodogram ``C_j = \sum_{i=1}^j I(\omega_i) / \sum_{i=1}^m I(\omega_i)`` and evaluates the asymptotic Kolmogorov-Smirnov distribution on ``D = \max_j |C_j - j/m|``.

### Error Diagnostics

- `ArgumentError`: thrown if `length(y) < 4`, `method ∉ (:welch, :smoothed, :ar)`, `window` is unrecognized, `conf_level ∉ (0, 1)`, `overlap ∉ [0, 1)`, `segment_length` leaves zero complete segments, an unknown keyword is passed to `spectral_density`, or `band_power` receives `f_low >= f_high` or cutoffs outside ``[0, \pi]``.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Autocorrelation Analysis](@ref autocorrelation), [Cross-Spectral Analysis](@ref cross_spectral), [Band-Pass Filtering](@ref bandpass_filters), [Serial Correlation Diagnostics](@ref serial_correlation_tests), [Univariate Time Series API](@ref api_timeseries).
