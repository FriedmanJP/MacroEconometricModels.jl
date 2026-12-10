# [Band-Pass Filtering](@id bandpass_filters)

Band-pass filtering isolates business-cycle fluctuations lying strictly within a target frequency band while attenuating both slow secular trends and high-frequency irregular noise. This page documents the finite-sample symmetric Baxter-King moving-average filter ([`filter_baxter_king`](@ref)), the full-sample frequency-domain ideal band-pass filter ([`filter_bandpass`](@ref)), analytical filter transfer functions ([`transfer_function`](@ref)), and container-level filtering ([`apply_filter`](@ref)).

```@setup bp_flt
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(2026)

qd = load_example(:fred_qd)
y_gdp = 100.0 .* log.(filter(isfinite, qd[:, "GDPC1"]))
y_ip  = 100.0 .* log.(filter(isfinite, qd[:, "INDPRO"]))
```

## Syntax

```julia
# Baxter-King symmetric finite-sample band-pass filter (periods in observations)
r_bk = filter_baxter_king(y; pl=6, pu=32, K=12)

# Frequency-domain ideal (brick-wall) FFT band-pass filter (radians in [0, π])
r_bp = filter_bandpass(y, f_low, f_high)

# Analytical Baxter-King frequency response
tf_bk = transfer_function(:baxter_king; K=12, n_freq=256)

# Multi-series container filtering
d_cyc = apply_filter(d::TimeSeriesData, :baxter_king; component=:cycle, pl=6, pu=32, K=12)

# Component accessors
cyc = cycle(r_bk)
tau = trend(r_bk)
```

Both [`filter_baxter_king`](@ref) and [`filter_bandpass`](@ref) accept real `AbstractVector` inputs or single-variable [`TimeSeriesData`](@ref) containers.

## Quick Start

Extract the canonical 6-to-32-quarter U.S. business-cycle component from quarterly real GDP (`GDPC1` from `:fred_qd`) with [`filter_baxter_king`](@ref):

```@example bp_flt
bk_gdp = filter_baxter_king(y_gdp; pl=6, pu=32, K=12)
report(bk_gdp)
```

Apply the full-sample FFT ideal band-pass filter over the corresponding radian band ``[2\pi / 32,\, 2\pi / 6]`` without losing endpoint observations:

```@example bp_flt
bp_gdp = filter_bandpass(y_gdp, 2π / 32, 2π / 6)
report(bp_gdp)
```

## Model Specification

An ideal two-sided band-pass filter passes sinusoidal components with angular frequency ``\omega \in [\omega_L, \omega_H] \subseteq [0, \pi]`` at unit gain and annihilates all frequencies outside the passband. Because the ideal impulse response ``B_j`` is infinite, the Baxter-King approximation [baxter_king1999](@cite) truncates the symmetric moving average at lead and lag length ``K`` and shifts all ``2K + 1`` weights by a constant so they sum to zero:

```math
c_t = a_0 y_t + \sum_{j=1}^{K} a_j (y_{t-j} + y_{t+j}), \qquad a_j = B_j - \frac{B_0 + 2\sum_{k=1}^{K} B_k}{2K + 1}
```

where:
- ``\omega_L = 2\pi / p_u`` and ``\omega_H = 2\pi / p_l`` are the lower and upper angular cutoffs derived from the target oscillation period band ``[p_l, p_u]`` (default `[6, 32]` quarters for the 1.5-to-8-year Burns-Mitchell business-cycle band)
- ``B_0 = (\omega_H - \omega_L) / \pi`` and ``B_j = \bigl(\sin(\omega_H j) - \sin(\omega_L j)\bigr) / (\pi j)`` for ``j = 1, \ldots, K`` are the ideal band-pass weights
- ``a_0 + 2\sum_{j=1}^{K} a_j = 0`` enforces zero gain at frequency zero, eliminating deterministic quadratic trends and stochastic ``I(1)`` or ``I(2)`` trends
- ``c_t`` is evaluated on the interior `valid_range = (K + 1):(T_obs - K)`, sacrificing ``K`` observations at each sample boundary, and the complementary non-cyclical component is stored as ``\tau_t = y_t - c_t``

The finite-sample Baxter-King transfer function is real-valued (zero phase distortion):

```math
H_{\text{BK}}(\omega) = a_0 + 2\sum_{j=1}^{K} a_j \cos(\omega j), \qquad \omega \in [0, \pi]
```

where:
- ``H_{\text{BK}}(\omega)`` approximates the indicator ``\mathbf{1}\{\omega \in [\omega_L, \omega_H]\}`` increasingly closely as the truncation length ``K`` increases, trading sharper frequency cutoffs against larger endpoint losses
- ``H_{\text{BK}}(0) = 0`` holds identically by the zero-sum weight normalization

By contrast, [`filter_bandpass`](@ref) implements an exact brick-wall frequency-domain projection via the Discrete Fourier Transform [hamilton1994](@cite):

```math
\tilde{c}_t = \frac{1}{T}\sum_{k=0}^{T-1} \mathbf{1}\!\bigl\{\omega_k \in [f_{\text{low}}, f_{\text{high}}]\bigr\}\,\hat{Y}_k\, e^{i\omega_k t}, \qquad \hat{Y}_k = \sum_{s=0}^{T-1} (y_s - \bar{y})\, e^{-i\omega_k s}
```

where:
- ``\omega_k \in [0, \pi]`` is the folded Fourier frequency associated with bin ``k``
- ``f_{\text{low}}`` and ``f_{\text{high}}`` are the lower and upper radian cutoffs satisfying ``0 \le f_{\text{low}} < f_{\text{high}} \le \pi``
- ``\tilde{c}_t`` retains all ``T`` sample observations and ``\tilde{\tau}_t = y_t - \tilde{c}_t`` stores the residual outside the passband

## Empirical Usage

### Baxter-King Truncation Trade-Off

Increasing the truncation horizon ``K`` from `12` to `16` quarters sharpens the passband edges around the 6-to-32-quarter business-cycle window at the cost of eight additional trimmed observations (four at each end of the U.S. real GDP sample):

```@example bp_flt
bk_gdp_k16 = filter_baxter_king(y_gdp; pl=6, pu=32, K=16)
report(bk_gdp_k16)
```

![Baxter-King symmetric band-pass filter decomposition](../assets/plots/filter_bk.svg)
![Baxter-King symmetric band-pass filter decomposition (dark)](../assets/plots/filter_bk_dark.svg)

### Frequency-Domain Ideal Band-Pass

Applying [`filter_bandpass`](@ref) to quarterly U.S. industrial production (`INDPRO`) isolates the 6-to-32-quarter business-cycle band across all 268 quarters without endpoint truncation, making it convenient when comparing full-sample cyclical amplitudes across series:

```@example bp_flt
bp_ip = filter_bandpass(y_ip, 2π / 32, 2π / 6)
report(bp_ip)
```

Because the DFT treats the demeaned input as periodic, [`filter_bandpass`](@ref) is cleanest on stationary growth rates or after removing strong linear trends; for trending levels with large start-to-end gaps, [`filter_baxter_king`](@ref) avoids circular wrap-around leakage by annihilating ``I(1)`` and ``I(2)`` trends explicitly.

### Analytical Frequency Response

Inspecting the exact transfer function via [`transfer_function`](@ref) quantifies passband gain and Gibbs-phenomenon leakage outside ``[2\pi / 32,\, 2\pi / 6]``:

```@example bp_flt
tf_bk = transfer_function(:baxter_king; K=12)
report(tf_bk)
```

For multi-variable datasets, [`apply_filter`](@ref) aligns Baxter-King cycles across columns onto their common interior window `(K + 1):(T_obs - K)`, or mixes `:baxter_king` with other filters while intersecting valid ranges automatically.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `pl` | `Int` | `6` | Minimum oscillation period (in observations) passed by `filter_baxter_king`; must satisfy `pl >= 2` |
| `pu` | `Int` | `32` | Maximum oscillation period (in observations) passed by `filter_baxter_king`; must satisfy `pu > pl` |
| `K` | `Int` | `12` | Symmetric lead/lag truncation length in `filter_baxter_king` and `transfer_function(:baxter_king)` (`12` quarterly, `36` monthly; trims `2K` observations) |
| `n_freq` | `Int` | `256` | Number of angular frequency grid points on ``[0, \pi]`` in `transfer_function(:baxter_king)` |
| `component` | `Symbol` | `:cycle` | Component returned by `apply_filter`: `:cycle` or `:trend` |
| `vars` | `Union{Nothing,AbstractVector}` | `nothing` | Subset of column names or indices in `apply_filter` (`nothing` filters every column) |

## Stored Results

Both filter types subtype [`AbstractFilterResult`](@ref) and expose unified [`cycle`](@ref), [`trend`](@ref), [`report`](@ref), and [`plot_result`](@ref) interfaces.

| Type | Fields | Accessors |
|---|---|---|
| [`BaxterKingFilterResult`](@ref)`{T}` | `cycle::Vector{T}`, `trend::Vector{T}`, `weights::Vector{T}` (length `K + 1`, storing ``a_0, \ldots, a_K``), `pl::Int`, `pu::Int`, `K::Int`, `T_obs::Int`, `valid_range::UnitRange{Int}` | `cycle`, `trend`, `report`, `plot_result`, `Tables.columns` |
| [`BandpassFilterResult`](@ref)`{T}` | `trend::Vector{T}`, `cycle::Vector{T}`, `f_low::T`, `f_high::T`, `T_obs::Int` | `cycle`, `trend`, `report`, `plot_result`, `Tables.columns` |
| [`TransferFunctionResult`](@ref)`{T}` | `freq::Vector{T}`, `gain::Vector{T}`, `phase::Vector{T}`, `filter::Symbol` | `report`, `plot_result` |

## Methodology

### Optimal Finite-Sample Approximation

Baxter and King [baxter_king1999](@cite) prove that minimizing the integrated squared discrepancy ``\int_{-\pi}^{\pi} |H(\omega) - \mathbf{1}\{\omega \in [\omega_L, \omega_H]\}|^2 \, d\omega`` over symmetric length-``(2K+1)`` filters subject to the zero-frequency constraint ``H(0) = 0`` yields the exact shifted-ideal weights ``a_j = B_j - \theta`` with ``\theta = (B_0 + 2\sum_{k=1}^K B_k)/(2K + 1)``. Because the weights are symmetric (``a_{-j} = a_j``), the filter introduces zero phase shift, preserving turning-point timing across macroeconomic indicators, and eliminates second-order integrated trends since ``H_{\text{BK}}(0) = H_{\text{BK}}'(0) = 0``.

### FFT Mask Implementation

[`filter_bandpass`](@ref) centers the input by its sample mean, computes the forward FFT with `FFTW`, retains positive and conjugate-symmetric negative frequency bins whose angular frequency ``\omega_k = 2\pi \min(k, T - k) / T`` falls within `[f_low, f_high]`, and transforms back to the real time domain. The residual `trend` equals ``y_t - c_t`` point-for-point so `trend(r) .+ cycle(r) == y` identically. Compared against the high-pass [Hodrick-Prescott Filtering](@ref hp_filter) smoother [hodrick_prescott1997](@cite), band-pass filtering additionally strips out high-frequency measurement noise below period ``p_l``.

### Error Diagnostics

- `ArgumentError`: thrown by [`filter_baxter_king`](@ref) when `pl < 2`, `pu <= pl`, `K < 1`, or `length(y) <= 2K`, and by [`filter_bandpass`](@ref) when `length(y) < 4`, `f_low < 0`, `f_high > π`, or `f_low >= f_high`.
- `DataValidationError`: thrown by [`apply_filter`](@ref) when combining per-column filters leaves no overlapping valid observation range.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Hodrick-Prescott Filtering](@ref hp_filter), [Hamilton Regression Filter](@ref hamilton_filter), [Beveridge-Nelson Decomposition](@ref beveridge_nelson), [Spectral Density Estimation](@ref spectral_density), [Cross-Spectral Analysis](@ref cross_spectral), [Univariate Time Series API](@ref api_timeseries).
