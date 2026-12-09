# [Autocorrelation & Spectral Analysis](@id spectral)

Time-domain correlation functions and frequency-domain spectral estimators characterize persistence, business-cycle periodicity, lead–lag comovement, and filter frequency responses in stationary macroeconomic series. This page documents autocorrelation, partial autocorrelation, and cross-correlation analysis ([`acf`](@ref), [`pacf`](@ref), [`acf_pacf`](@ref), [`ccf`](@ref)), nonparametric and parametric spectral density estimation ([`periodogram`](@ref), [`spectral_density`](@ref), [`band_power`](@ref)), cross-spectral analysis ([`cross_spectrum`](@ref), [`coherence`](@ref), [`phase`](@ref), [`gain`](@ref)), frequency-domain filtering and transfer functions ([`filter_bandpass`](@ref), [`transfer_function`](@ref)), and spectral white-noise tests ([`test_fisher`](@ref), [`test_bartlett_white_noise`](@ref)).

```@setup spectral_ana
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(2026)

# AR(2) process with known spectral peak at period 16 (ω₀ = 2π/16 ≈ 0.3927 rad)
ar2_dgp = dgp_ar2_peak(rng; period=16.0, modulus=0.85, sigma=1.0, T=256)
y_cyc = ar2_dgp.y

# Lagged bivariate pair: y_t = 1.5 x_{t-2} + noise (known gain 1.5, phase −2ω)
pair_dgp = dgp_lagged_pair(rng; d=2, gain=1.5, T=256)
x_lead, y_lag = pair_dgp.x, pair_dgp.y

# Pure white-noise benchmark for spectral diagnostics
y_wn = randn(rng, 256)
```

## Syntax

```julia
# Time-domain correlation & cumulative Ljung-Box Q diagnostics
r_acf  = acf(y; lags=0, conf_level=DEFAULT_CI_MACRO)
r_pacf = pacf(y; lags=0, method=:levinson, conf_level=DEFAULT_CI_MACRO)
r_both = acf_pacf(y; lags=0, method=:levinson, conf_level=DEFAULT_CI_MACRO)
r_ccf  = ccf(x, y; lags=0, conf_level=DEFAULT_CI_MACRO)

# Spectral density estimation & integrated band power
r_per  = periodogram(y; window=:rectangular, conf_level=DEFAULT_CI_MACRO)
r_spec = spectral_density(y; method=:welch, window=:hann, conf_level=DEFAULT_CI_MACRO,
                          segment_length=0, overlap=0.5)
r_smth = spectral_density(y; method=:smoothed, window=:rectangular,
                          conf_level=DEFAULT_CI_MACRO, bandwidth=0)
r_ar   = spectral_density(y; method=:ar, conf_level=DEFAULT_CI_MACRO, order=0, n_freq=256)
pwr    = band_power(r_spec, f_low, f_high)

# Cross-spectral analysis & convenience extractors
r_cs          = cross_spectrum(x, y; window=:hann, segment_length=0, overlap=0.5)
freqs, coh    = coherence(x, y; window=:hann, segment_length=0, overlap=0.5)
freqs, phs    = phase(x, y; window=:hann, segment_length=0, overlap=0.5)
freqs, gn     = gain(x, y; window=:hann, segment_length=0, overlap=0.5)

# Frequency-domain filtering, filter transfer functions & white-noise tests
r_bp   = filter_bandpass(y, f_low, f_high)
r_tf   = transfer_function(filter::Symbol; lambda=1600, K=12, h=8, n_freq=256)
r_fish = test_fisher(y)
r_bart = test_bartlett_white_noise(y)
```

## Quick Start

Compute the joint correlogram (ACF, PACF, and cumulative Ljung–Box ``Q`` statistics) on the cyclical AR(2) series:

```@example spectral_ana
r_corr = acf_pacf(y_cyc; lags=8)
report(r_corr)
```

Estimate the power spectral density with Welch's averaged modified periodogram and measure the variance share in the business-cycle band ``[2\pi/32,\, 2\pi/6]``:

```@example spectral_ana
r_welch = spectral_density(y_cyc; method=:welch)
bc_share = band_power(r_welch, 2π / 32, 2π / 6) / band_power(r_welch, 0.0, π)
report(r_welch)
```

Compute cross-spectral coherence between `x_lead` and `y_lag` and inspect the HP filter transfer function:

```@example spectral_ana
r_cs = cross_spectrum(x_lead, y_lag)
r_tf = transfer_function(:hp; lambda=1600)
report(r_cs)
```

## Specification & Usage

### Time-Domain Correlation: ACF, PACF & CCF

For a stationary sample ``\{y_t\}_{t=1}^n`` with sample mean ``\bar{y}`` and biased sample autocovariance ``\hat{\gamma}(k) = n^{-1} \sum_{t=k+1}^n (y_t - \bar{y})(y_{t-k} - \bar{y})``, [`acf`](@ref), [`pacf`](@ref), [`acf_pacf`](@ref), and [`ccf`](@ref) compute autocorrelations, partial autocorrelations, cumulative Ljung–Box portmanteau statistics, and cross-correlations [box_jenkins1970](@cite), [hamilton1994](@cite):

```math
\hat{\rho}(k) = \frac{\hat{\gamma}(k)}{\hat{\gamma}(0)}, \qquad Q(K) = n(n+2)\sum_{k=1}^{K} \frac{\hat{\rho}(k)^2}{n - k}, \qquad \hat{\rho}_{xy}(k) = \frac{\sum_t (x_{t+k} - \bar{x})(y_t - \bar{y})}{n\, s_x s_y}
```

where:
- ``\hat{\rho}(k)`` is the sample autocorrelation at lag ``k \in \{1, \ldots, K\}``, with Bartlett white-noise band half-width ``z_{(1+c)/2} / \sqrt{n}`` at coverage `conf_level` ``c`` (default `0.68`, `DEFAULT_CI_MACRO`)
- ``Q(K)`` is the cumulative Ljung–Box statistic evaluated against ``\chi^2(K)`` at every lag ``K``
- ``\hat{\rho}_{xy}(k)`` is the cross-correlation for ``k \in \{-K, \ldots, K\}`` where positive ``k`` indicates ``x_{t+k}`` correlated with ``y_t`` (so negative ``k = -d`` peaks when ``y_t`` lags ``x_{t-d}``)
- `pacf` computes partial autocorrelations ``\hat{\phi}_{kk}`` via Levinson–Durbin recursion (`method=:levinson`) or exact OLS lag regressions (`method=:ols`)

```@example spectral_ana
r_pacf_ols = pacf(y_cyc; lags=6, method=:ols)
r_ccf = ccf(x_lead, y_lag; lags=6)
peak_idx = argmax(abs.(r_ccf.ccf))
(pacf_lev = round.(r_corr.pacf[1:4]; digits=3),
 pacf_ols = round.(r_pacf_ols.pacf[1:4]; digits=3),
 ccf_peak_lag = r_ccf.lags[peak_idx],
 ccf_peak_val = round(r_ccf.ccf[peak_idx]; digits=3))
```

For the AR(2) process, both Levinson–Durbin and OLS PACFs cut off sharply after lag 2, while `ccf(x_lead, y_lag)` identifies the exact two-period lag structure (`ccf_peak_lag = -2`) linking ``x_{t-2}`` to ``y_t``.

![Sample autocorrelation and partial autocorrelation correlogram](assets/plots/spectral_acf.svg)
![Sample autocorrelation and partial autocorrelation correlogram (dark)](assets/plots/spectral_acf_dark.svg)

### Spectral Density Estimation & Band Power

The spectral density ``f(\omega) = (2\pi)^{-1} \sum_{k=-\infty}^{\infty} \gamma(k) e^{-i\omega k}`` decomposes total variance across radian frequencies ``\omega \in [0, \pi]``. [`periodogram`](@ref) evaluates the tapered FFT periodogram directly, while [`spectral_density`](@ref) supplies three consistent estimators—Welch's overlapping-segment average (`:welch`), Daniell kernel-smoothed periodogram (`:smoothed`), and Burg's parametric AR(``p``) spectrum (`:ar`) [hamilton1994](@cite):

```math
I_n(\omega_k) = \frac{1}{2\pi n U}\left|\sum_{t=1}^{n} w_t (y_t - \bar{y}) e^{-i\omega_k t}\right|^2, \qquad \hat{f}_{\text{AR}}(\omega) = \frac{\hat{\sigma}^2}{2\pi \left|1 + \sum_{j=1}^{p} \hat{a}_j e^{-i\omega j}\right|^2}
```

where:
- ``w_t`` is the selected data taper (`window`) with energy normalization ``U = n^{-1}\sum_{t=1}^n w_t^2``
- ``I_n(\omega_k)`` is evaluated on the Fourier grid ``\omega_k = \pi(k-1)/(n_{\text{freq}}-1)`` for ``k = 1, \ldots, n_{\text{freq}}``
- ``(\hat{a}_1, \ldots, \hat{a}_p, \hat{\sigma}^2)`` are Burg reflection-coefficient AR estimates whose order `p` is either fixed via `order` or chosen by AIC (`order=0`)
- [`band_power`](@ref) integrates ``\int_{f_{\text{low}}}^{f_{\text{high}}} \hat{f}(\omega)\,d\omega`` via clipped trapezoidal quadrature

```@example spectral_ana
r_per  = periodogram(y_cyc; window=:hann)
r_smth = spectral_density(y_cyc; method=:smoothed, bandwidth=4)
r_ar   = spectral_density(y_cyc; method=:ar)
w_true = 2π / 16.0
(true_peak = round(w_true; digits=3),
 welch_peak = round(r_welch.freq[argmax(r_welch.density)]; digits=3),
 smoothed_peak = round(r_smth.freq[argmax(r_smth.density)]; digits=3),
 ar_peak = round(r_ar.freq[argmax(r_ar.density)]; digits=3),
 bc_share = round(bc_share; digits=3))
```

All three consistent estimators locate the true AR(2) cyclical resonance near ``\omega_0 = 2\pi/16 \approx 0.393`` radians while concentrating the majority of spectral mass inside the business-cycle band.

![Estimated spectral density with confidence bands](assets/plots/spectral_density.svg)
![Estimated spectral density with confidence bands (dark)](assets/plots/spectral_density_dark.svg)

### Cross-Spectral Analysis: Coherence, Phase & Gain

[`cross_spectrum`](@ref) estimates the complex cross-spectral density ``\hat{S}_{xy}(\omega) = \hat{c}_{xy}(\omega) - i \hat{q}_{xy}(\omega)`` between two equal-length series via Welch segment averaging [granger1969](@cite), [hamilton1994](@cite), yielding frequency-by-frequency squared coherence, phase lead/lag, and amplitude gain:

```math
\hat{\kappa}_{xy}^2(\omega) = \frac{|\hat{S}_{xy}(\omega)|^2}{\hat{S}_{xx}(\omega)\hat{S}_{yy}(\omega)}, \qquad \hat{\phi}_{xy}(\omega) = \operatorname{atan2}\!\bigl(\hat{q}_{xy}(\omega),\, \hat{c}_{xy}(\omega)\bigr), \qquad \hat{G}_{xy}(\omega) = \frac{|\hat{S}_{xy}(\omega)|}{\hat{S}_{xx}(\omega)}
```

where:
- ``\hat{c}_{xy}(\omega) = \operatorname{Re}\hat{S}_{xy}(\omega)`` is the co-spectrum (in-phase covariance) and ``\hat{q}_{xy}(\omega) = -\operatorname{Im}\hat{S}_{xy}(\omega)`` is the quadrature spectrum (90-degree out-of-phase covariance)
- ``\hat{\kappa}_{xy}^2(\omega) \in [0, 1]`` measures the squared correlation between ``x`` and ``y`` at frequency ``\omega`` (equivalent to an ``R^2`` per frequency)
- ``\hat{\phi}_{xy}(\omega) \in [-\pi, \pi]`` gives the phase angle in radians and ``\hat{G}_{xy}(\omega) \ge 0`` gives the regression amplitude ratio of ``y`` on ``x`` at frequency ``\omega``

```@example spectral_ana
f_coh, coh_v = coherence(x_lead, y_lag; segment_length=64, overlap=0.5)
_, gn_v      = gain(x_lead, y_lag; segment_length=64, overlap=0.5)
_, ph_v      = phase(x_lead, y_lag; segment_length=64, overlap=0.5)
low_band = (f_coh .>= 0.15) .& (f_coh .<= 0.8)
(mean_coh = round(mean(coh_v[low_band]); digits=3),
 mean_gain = round(mean(gn_v[low_band]); digits=3),
 phase_at_03 = round(ph_v[argmin(abs.(f_coh .- 0.3))]; digits=3))
```

Across low-to-medium frequencies, [`coherence`](@ref), [`gain`](@ref), and [`phase`](@ref) recover high squared coherence and an amplitude gain close to the true scaling factor `1.5`.

![Cross-spectral coherence and phase between two series](assets/plots/spectral_cross.svg)
![Cross-spectral coherence and phase between two series (dark)](assets/plots/spectral_cross_dark.svg)

### Frequency-Domain Filtering, Transfer Functions & White-Noise Tests

[`transfer_function`](@ref) evaluates the exact analytical gain ``|H(\omega)|`` and phase ``\arg H(\omega)`` of the cyclical Hodrick–Prescott (`:hp`) [hodrick_prescott1997](@cite), Baxter–King (`:baxter_king`) [baxter_king1999](@cite), and random-walk Hamilton (`:hamilton`) [hamilton2018filter](@cite) filters:

```math
G_{\text{HP}}(\omega) = \frac{16\lambda \sin^4(\omega/2)}{1 + 16\lambda \sin^4(\omega/2)}, \qquad H_{\text{BK}}(\omega) = \sum_{j=-K}^{K} a_j e^{-i\omega j}, \qquad H_{\text{Ham}}(\omega) = 1 - e^{-i\omega h}
```

where:
- ``G_{\text{HP}}(\omega)`` is a zero-phase high-pass gain whose fourth-power sine response yields a half-power period near ``39.7`` quarters at ``\lambda = 1600``
- ``a_j`` are the zero-sum symmetric Baxter–King moving-average weights on ``[2\pi/32, 2\pi/6]``
- ``H_{\text{Ham}}(\omega)`` is the ``h``-period difference transfer function of the Hamilton regression benchmark, which introduces both gain amplification up to ``2`` and nonzero phase shift

To separate cyclical structure from white noise, [`filter_bandpass`](@ref) zeroes FFT coefficients outside ``[f_{\text{low}}, f_{\text{high}}]``, [`test_fisher`](@ref) computes Fisher's exact periodogram ``g``-test for hidden periodicities, and [`test_bartlett_white_noise`](@ref) tests cumulative periodogram uniformity via the Kolmogorov–Smirnov statistic:

```@example spectral_ana
tf_bk  = transfer_function(:baxter_king; K=12)
tf_ham = transfer_function(:hamilton; h=8)
bp_cyc = filter_bandpass(y_cyc, 2π / 32, 2π / 6)
r_fish_cyc = test_fisher(y_cyc)
r_bart_wn  = test_bartlett_white_noise(y_wn)
r_fish_cyc
```

```@example spectral_ana
(hp_gain_bc = round(r_tf.gain[argmin(abs.(r_tf.freq .- 2π / 16))]; digits=3),
 bk_gain_bc = round(tf_bk.gain[argmin(abs.(tf_bk.freq .- 2π / 16))]; digits=3),
 ham_max_gain = round(maximum(tf_ham.gain); digits=3),
 bp_var_ratio = round(var(cycle(bp_cyc)) / var(y_cyc); digits=3),
 bartlett_wn_p = round(r_bart_wn.pvalue; digits=3))
```

Fisher's exact test decisively rejects white noise on `y_cyc` at its cyclical peak frequency, whereas Bartlett's test does not reject white noise on `y_wn`.

![Hodrick-Prescott filter transfer function gain and phase](assets/plots/spectral_transfer.svg)
![Hodrick-Prescott filter transfer function gain and phase (dark)](assets/plots/spectral_transfer_dark.svg)

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `lags` | `Int` | `0` | Maximum lag in `acf`, `pacf`, `acf_pacf`, `ccf` (`0` uses `min(n - 1, round(Int, 10 * log10(n)))`) |
| `method` | `Symbol` | `:levinson` (`pacf`/`acf_pacf`), `:welch` (`spectral_density`) | PACF algorithm (`:levinson`, `:ols`) or spectral estimator (`:welch`, `:smoothed`, `:ar`) |
| `conf_level` | `Real` | `DEFAULT_CI_MACRO` (`0.68`) | Coverage probability in `(0, 1)` for white-noise bands and ``\chi^2`` spectral CIs |
| `window` | `Symbol` | `:rectangular` (`periodogram`, `:smoothed`), `:hann` (`:welch`, `cross_spectrum`) | Data taper: `:rectangular`, `:bartlett`, `:hann`, `:hanning`, `:hamming`, `:blackman`, `:tukey`, `:flat_top` |
| `segment_length` | `Int` | `0` | Welch segment length in `:welch` and `cross_spectrum` (`0` uses `max(16, n ÷ 4)`) |
| `overlap` | `Real` | `0.5` | Fractional segment overlap in `[0, 1)` for Welch estimation and `cross_spectrum` |
| `bandwidth` | `Int` | `0` | Daniell kernel half-width ``m`` in `spectral_density(...; method=:smoothed)` (`0` uses `max(1, round(Int, √n))`) |
| `order` | `Int` | `0` | Parametric AR order ``p`` in `spectral_density(...; method=:ar)` (`0` selects by Burg AIC) |
| `n_freq` | `Int` | `256` | Number of frequency grid points on ``[0, \pi]`` for `method=:ar` and `transfer_function` |
| `lambda` | `Real` | `1600` | HP smoothing parameter for `transfer_function(:hp)` |
| `K` | `Int` | `12` | Half-window truncation length for `transfer_function(:baxter_king)` |
| `h` | `Int` | `8` | Horizon for `transfer_function(:hamilton)` |

## Stored Results

All correlation and spectral types support `report` and `plot_result`; frequency-domain tests render structured summary tables via `show` and implement `StatsAPI.nobs` and `StatsAPI.pvalue`.

| Type | Key Fields | Accessors & Reporting |
|---|---|---|
| `ACFResult{T}` | `lags::Vector{Int}`, `acf::Vector{T}`, `pacf::Vector{T}`, `ci::T`, `ccf::Union{Nothing,Vector{T}}`, `q_stats::Vector{T}`, `q_pvalues::Vector{T}`, `nobs::Int` | `report`, `plot_result` |
| `SpectralDensityResult{T}` | `freq::Vector{T}`, `density::Vector{T}`, `ci_lower::Vector{T}`, `ci_upper::Vector{T}`, `method::Symbol`, `bandwidth::T`, `nobs::Int` | `band_power`, `report`, `plot_result` |
| `CrossSpectrumResult{T}` | `freq::Vector{T}`, `co_spectrum::Vector{T}`, `quad_spectrum::Vector{T}`, `coherence::Vector{T}`, `phase::Vector{T}`, `gain::Vector{T}`, `nobs::Int` | `coherence`, `phase`, `gain`, `report`, `plot_result` |
| `TransferFunctionResult{T}` | `freq::Vector{T}`, `gain::Vector{T}`, `phase::Vector{T}`, `filter::Symbol` | `report`, `plot_result` |
| `BandpassFilterResult{T}` | `trend::Vector{T}`, `cycle::Vector{T}`, `f_low::T`, `f_high::T`, `T_obs::Int` | `trend`, `cycle`, `show`, `plot_result` |
| `FisherTestResult{T}` | `statistic::T` (Fisher's ``g``), `pvalue::T`, `peak_freq::T`, `nobs::Int` | `StatsAPI.pvalue`, `StatsAPI.nobs`, `show` |
| `BartlettWhiteNoiseResult{T}` | `statistic::T` (KS ``D``), `pvalue::T`, `nobs::Int` | `StatsAPI.pvalue`, `StatsAPI.nobs`, `show` |

## Methods & Formulas

### Spectral Confidence Intervals & Burg Recursion

Pointwise confidence bands for `SpectralDensityResult` invert the scaled chi-squared sampling distribution ``\nu \hat{f}(\omega) / f(\omega) \sim \chi^2(\nu)``: ``[\nu \hat{f}(\omega)/\chi^2_{\nu,\, 1-\alpha/2},\; \nu \hat{f}(\omega)/\chi^2_{\nu,\, \alpha/2}]``, where equivalent degrees of freedom equal ``\nu = 2`` for the raw periodogram, ``\nu = 2 n_{\text{seg}}`` for Welch averaging, ``\nu = 2(2m+1)`` for the Daniell kernel, and ``\nu = 2n/p`` for the Burg AR(``p``) estimator. Burg's algorithm minimizes the combined forward and backward prediction error energy at each recursion order ``k = 1, \ldots, p``, guaranteeing reflection coefficients ``|r_k| < 1`` and a strictly stationary AR polynomial.

In `cross_spectrum`, Welch segment averaging across multiple overlapping windows is required for non-degenerate coherence; when only a single segment fits (`n_segments == 1`), a warning is emitted because unaveraged squared coherence is identically unity.

### Exact Fisher ``g``-Test & Bartlett White-Noise Test

Over the ``m = \lfloor (n - 1)/2 \rfloor`` interior Fourier frequencies ``\omega_j = 2\pi j / n``, [`test_fisher`](@ref) forms ``g = \max_j I(\omega_j) / \sum_{j=1}^m I(\omega_j)`` and evaluates Fisher's exact alternating tail probability ``\Pr(g > x) = \sum_{k=1}^{\min(m, \lfloor 1/x \rfloor)} (-1)^{k+1} \binom{m}{k} (1 - k x)^{m-1}`` in arbitrary-precision `BigFloat` arithmetic so large-``m`` binomial overflow never cancels against ``(1 - kx)^{m-1}`` underflow. [`test_bartlett_white_noise`](@ref) forms the normalized cumulative periodogram ``C_j = \sum_{i=1}^j I(\omega_i) / \sum_{i=1}^m I(\omega_i)`` and evaluates the asymptotic Kolmogorov–Smirnov series on ``D = \max_j |C_j - j/m|``.

### Typed Error Diagnostics

- `ArgumentError`: raised for insufficient observations (`n < 3` in ACF/PACF/CCF, `n < 4` in spectral estimators and tests), invalid `conf_level` outside `(0, 1)`, unrecognized `method`/`window`/`filter` symbols, invalid cutoffs (`f_low >= f_high` or outside `[0, π]`), or `segment_length` producing zero complete segments.
- `DimensionMismatch`: raised by `ccf`, `cross_spectrum`, `coherence`, `phase`, and `gain` when `length(x) != length(y)`.

## References

- [andrews1991](@cite)
- [baxter_king1999](@cite)
- [box_jenkins1970](@cite)
- [granger1969](@cite)
- [hamilton1994](@cite)
- [hamilton2018filter](@cite)
- [hodrick_prescott1997](@cite)
- [newey_west1987](@cite)

**See also:** [Trend-Cycle Filters & Seasonal Adjustment](@ref filters_seasonal), [ARIMA & Structural State-Space Models](@ref arima_statespace), [Specification & Diagnostic Tests](@ref specification_diagnostics), [Simulation & DGPs](@ref simulation_dgp), [Visualization](@ref visualization), [API Reference](@ref api_page).
