# [Cross-Spectral Analysis](@id cross_spectral)

Cross-spectral analysis measures frequency-by-frequency comovement, phase lead-lag timing, and amplitude gain between two stationary time series, alongside the exact frequency response of linear macroeconomic filters. This page documents [`cross_spectrum`](@ref), its convenience extractors ([`coherence`](@ref), [`phase`](@ref), [`gain`](@ref)), and analytical filter transfer functions ([`transfer_function`](@ref)).

```@setup xspec_ana
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(2026)

qd = load_example(:fred_qd)
sub = dropna(qd[:, ["GDPC1", "UNRATE", "CPIAUCSL"]])
mat = to_matrix(sub)
gdp_g   = 100.0 .* diff(log.(mat[:, 1]))
d_unemp = diff(mat[:, 2])
cpi_inf = 100.0 .* diff(log.(mat[:, 3]))

# Known bivariate lag benchmark: y_t = 1.5 x_{t-2} + noise (gain 1.5, phase -2ω)
pair_sim = dgp_lagged_pair(rng; d=2, gain=1.5, T=256)
x_lead, y_lag = pair_sim.x, pair_sim.y
```

## Syntax

```julia
# Welch cross-spectral density, coherence, phase, and gain
r_cs          = cross_spectrum(x, y; window=:hann, segment_length=0, overlap=0.5)

# Frequency-indexed vector extractors (forward all cross_spectrum keywords)
freqs, coh    = coherence(x, y; window=:hann, segment_length=0, overlap=0.5)
freqs, phs    = phase(x, y; window=:hann, segment_length=0, overlap=0.5)
freqs, gn     = gain(x, y; window=:hann, segment_length=0, overlap=0.5)

# Exact analytical filter transfer function (:hp, :baxter_king, :hamilton)
r_tf          = transfer_function(filter::Symbol; lambda=1600, K=12, h=8, n_freq=256)
```

[`cross_spectrum`](@ref), [`coherence`](@ref), [`phase`](@ref), and [`gain`](@ref) accept equal-length real `AbstractVector` inputs or single-variable [`TimeSeriesData`](@ref) containers.

## Quick Start

Estimate the cross-spectrum between quarterly U.S. real GDP growth (`GDPC1`) and quarterly unemployment changes (`UNRATE`) from `:fred_qd`:

```@example xspec_ana
cs_okun = cross_spectrum(gdp_g, d_unemp; window=:hann, segment_length=64, overlap=0.5)
report(cs_okun)
```

Compute the cross-spectrum between real GDP growth and quarterly CPI inflation (`CPIAUCSL`) over the same postwar U.S. sample:

```@example xspec_ana
cs_inf = cross_spectrum(gdp_g, cpi_inf; window=:hann, segment_length=64, overlap=0.5)
report(cs_inf)
```

## Model Specification

For two jointly covariance-stationary series ``\{x_t\}`` and ``\{y_t\}`` with cross-covariances ``\gamma_{xy}(k) = \operatorname{Cov}(x_t, y_{t-k})``, the complex cross-spectral density [granger1969](@cite), [hamilton1994](@cite) is ``S_{xy}(\omega) = (2\pi)^{-1}\sum_{k=-\infty}^{\infty}\gamma_{xy}(k)e^{-i\omega k} = c_{xy}(\omega) - i\,q_{xy}(\omega)``. Welch's overlapping-segment estimator yields frequency-by-frequency squared coherence, phase angle, and amplitude gain:

```math
\hat{\kappa}_{xy}^2(\omega) = \frac{|\hat{S}_{xy}(\omega)|^2}{\hat{S}_{xx}(\omega)\hat{S}_{yy}(\omega)}, \qquad \hat{\phi}_{xy}(\omega) = \operatorname{atan2}\!\bigl(\hat{q}_{xy}(\omega),\, \hat{c}_{xy}(\omega)\bigr), \qquad \hat{G}_{xy}(\omega) = \frac{|\hat{S}_{xy}(\omega)|}{\hat{S}_{xx}(\omega)}
```

where:
- ``\hat{c}_{xy}(\omega) = \operatorname{Re}\hat{S}_{xy}(\omega)`` is the co-spectrum capturing in-phase covariance at frequency ``\omega``
- ``\hat{q}_{xy}(\omega) = -\operatorname{Im}\hat{S}_{xy}(\omega)`` is the quadrature spectrum capturing 90-degree out-of-phase covariance
- ``\hat{\kappa}_{xy}^2(\omega) \in [0, 1]`` is squared coherence, interpretable as the regression ``R^2`` between the frequency-``\omega`` components of ``x`` and ``y``
- ``\hat{\phi}_{xy}(\omega) \in [-\pi, \pi]`` is the phase angle in radians (implied time shift ``\hat{\phi}_{xy}(\omega) / \omega`` periods) and ``\hat{G}_{xy}(\omega) \ge 0`` is the frequency-domain regression amplitude of ``y`` on ``x``

For a linear time-invariant filter ``\tilde{y}_t = \sum_j h_j y_{t-j}``, the output spectrum satisfies ``f_{\tilde{y}}(\omega) = |H(\omega)|^2 f_y(\omega)`` where ``H(\omega) = \sum_j h_j e^{-i\omega j}``. [`transfer_function`](@ref) evaluates the exact complex response for three canonical macroeconomic filters [hodrick_prescott1997](@cite), [baxter_king1999](@cite), [hamilton2018filter](@cite):

```math
G_{\text{HP}}(\omega) = \frac{16\lambda \sin^4(\omega / 2)}{1 + 16\lambda \sin^4(\omega / 2)}, \qquad H_{\text{BK}}(\omega) = a_0 + 2\sum_{j=1}^{K} a_j \cos(\omega j), \qquad H_{\text{Ham}}(\omega) = 1 - e^{-i\omega h}
```

where:
- ``G_{\text{HP}}(\omega)`` is the zero-phase cyclical gain of the Hodrick-Prescott filter
- ``a_j`` are the zero-sum symmetric Baxter-King band-pass weights on ``[2\pi / 32,\, 2\pi / 6]``
- ``H_{\text{Ham}}(\omega)`` is the causal ``h``-period difference transfer function of the random-walk Hamilton benchmark

## Empirical Usage

### Business-Cycle Coherence

In `cs_okun` above, real GDP growth and unemployment changes exhibit strong squared coherence across business-cycle frequencies (periods 6 to 32 quarters) with phase near ``\pm\pi`` reflecting their countercyclical Okun's-law comovement, whereas GDP growth and CPI inflation (`cs_inf`) display noticeably lower coherence across short horizons.

![Cross-spectral coherence and phase between two series](../assets/plots/spectral_cross.svg)
![Cross-spectral coherence and phase between two series (dark)](../assets/plots/spectral_cross_dark.svg)

### Lagged System Recovery

On the calibrated two-period lagged system ``y_t = 1.5 x_{t-2} + \varepsilon_t`` (`pair_sim`), Welch cross-spectral estimation recovers high coherence, amplitude gain near `1.5`, and a linear phase slope of ``-2\omega`` across the signal band. The convenience extractors [`coherence`](@ref), [`phase`](@ref), and [`gain`](@ref) return `(freq, values)` tuples directly for custom frequency-band calculations:

```@example xspec_ana
cs_pair = cross_spectrum(x_lead, y_lag; window=:hann, segment_length=64, overlap=0.5)
freqs, coh_v = coherence(x_lead, y_lag; window=:hann, segment_length=64, overlap=0.5)
_, phs_v     = phase(x_lead, y_lag; window=:hann, segment_length=64, overlap=0.5)
_, gn_v      = gain(x_lead, y_lag; window=:hann, segment_length=64, overlap=0.5)
report(cs_pair)
```

### Filter Transfer Functions

Comparing the frequency responses of `:hp`, `:baxter_king`, and `:hamilton` clarifies how each filter reshapes the power spectrum of a macroeconomic series. Calling [`transfer_function`](@ref) on `:hp` prints key gain diagnostics across business-cycle bands:

```@example xspec_ana
tf_hp = transfer_function(:hp; lambda=1600)
report(tf_hp)
```

![Hodrick-Prescott filter transfer function gain and phase](../assets/plots/spectral_transfer.svg)
![Hodrick-Prescott filter transfer function gain and phase (dark)](../assets/plots/spectral_transfer_dark.svg)

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `window` | `Symbol` | `:hann` | Data taper in `cross_spectrum`, `coherence`, `phase`, and `gain` (`:rectangular`, `:bartlett`, `:hann`, `:hanning`, `:hamming`, `:blackman`, `:tukey`, `:flat_top`) |
| `segment_length` | `Int` | `0` | Welch segment length (`0` uses `max(16, n ÷ 4)`); must yield at least two segments for non-degenerate coherence |
| `overlap` | `Real` | `0.5` | Fractional segment overlap in `[0, 1)` for Welch cross-spectral averaging |
| `lambda` | `Real` | `1600` | Smoothness parameter for `transfer_function(:hp)` |
| `K` | `Int` | `12` | Half-window truncation length for `transfer_function(:baxter_king)` |
| `h` | `Int` | `8` | Forecast horizon for `transfer_function(:hamilton)` |
| `n_freq` | `Int` | `256` | Number of angular frequencies on ``[0, \pi]`` for `transfer_function` |

## Stored Results

Both result types subtype [`AbstractAnalysisResult`](@ref) and support [`report`](@ref), [`plot_result`](@ref), and `Tables.jl` extraction.

| Type | Fields | Accessors |
|---|---|---|
| [`CrossSpectrumResult`](@ref)`{T}` | `freq::Vector{T}`, `co_spectrum::Vector{T}`, `quad_spectrum::Vector{T}`, `coherence::Vector{T}`, `phase::Vector{T}`, `gain::Vector{T}`, `nobs::Int` | `coherence`, `phase`, `gain`, `report`, `plot_result`, `Tables.columns` |
| [`TransferFunctionResult`](@ref)`{T}` | `freq::Vector{T}`, `gain::Vector{T}`, `phase::Vector{T}`, `filter::Symbol` | `report`, `plot_result`, `Tables.columns` |

## Methodology

### Multi-Segment Welch Averaging

Without averaging across multiple segments or frequencies, the raw cross-periodogram satisfies ``|I_{xy}(\omega)|^2 = I_{xx}(\omega) I_{yy}(\omega)`` algebraically, forcing unaveraged squared coherence to equal unity identically at every frequency [hamilton1994](@cite). [`cross_spectrum`](@ref) therefore demeans both series, multiplies each overlapping window of length `segment_length` by the normalized taper `window`, and averages ``X_s(\omega)\overline{Y_s(\omega)}``, ``|X_s(\omega)|^2``, and ``|Y_s(\omega)|^2`` across all ``n_{\text{seg}}`` segments before forming ``\hat{\kappa}_{xy}^2(\omega)``, ``\hat{\phi}_{xy}(\omega)``, and ``\hat{G}_{xy}(\omega)``. Choosing `segment_length` so that ``n_{\text{seg}} \ge 4`` ensures smooth, statistically meaningful coherence curves.

### Exact Analytical Filter Responses

[`transfer_function`](@ref) evaluates closed-form complex frequency responses directly on the grid ``\omega_k = \pi(k - 1)/(n_{\text{freq}} - 1)``. Both `:hp` and `:baxter_king` are symmetric two-sided filters with identically zero phase (`phase .= 0`), whereas `:hamilton` carries the nonzero phase angle ``\arg(1 - e^{-i\omega h})`` induced by one-sided differencing.

### Error Diagnostics

- `DimensionMismatch`: thrown by [`cross_spectrum`](@ref), [`coherence`](@ref), [`phase`](@ref), and [`gain`](@ref) when `length(x) != length(y)`.
- `ArgumentError`: thrown if `length(x) < 4`, `overlap` lies outside `[0, 1)`, `segment_length` yields zero complete segments, `window` is unrecognized, or `filter` in [`transfer_function`](@ref) is not `:hp`, `:baxter_king`, or `:hamilton`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Autocorrelation Analysis](@ref autocorrelation), [Spectral Density Estimation](@ref spectral_density), [Hodrick-Prescott Filtering](@ref hp_filter), [Band-Pass Filtering](@ref bandpass_filters), [Hamilton Regression Filter](@ref hamilton_filter), [Univariate Time Series API](@ref api_timeseries).
