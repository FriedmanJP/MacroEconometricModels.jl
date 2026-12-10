# [Kernel Density Estimation](@id kernel_density)

Univariate kernel density estimation recovers an unknown continuous probability density function ``f(x)`` directly from sample observations without assuming a parametric distribution family. `MacroEconometricModels.jl` implements [`estimate_kde`](@ref) with four unit-variance kernels (`:gaussian`, `:epanechnikov`, `:triangular`, `:uniform`), Silverman rule-of-thumb (`:silverman`) and Sheather–Jones solve-the-equation plug-in (`:sj`) bandwidth selection, and full `report`, `refs`, and `plot_result` integration.

## Syntax

```julia
# Univariate kernel density estimation
# kernel ∈ {:gaussian, :epanechnikov, :triangular, :uniform}
# bw     ∈ {:silverman, :sj} or positive Real scalar
kd = estimate_kde(y; kernel=:gaussian, bw=:silverman, npoints=512, cut=3.0)
```

## Quick Start

```@setup kde_np
using MacroEconometricModels, DataFrames, LinearAlgebra, Random, Statistics
rng = Xoshiro(20260515)

mroz = load_example(:mroz)
df_mroz = DataFrame(mroz.data, mroz.varnames)
valid = .!isnan.(df_mroz.lwage)
lwage = df_mroz.lwage[valid]
wage  = df_mroz.wage[valid]
```

Estimate the density of log hourly wages for working married women in the Mroz (1987) labor-supply dataset (`load_example(:mroz)`: 428 wage earners; [mroz1987](@cite)) using an Epanechnikov kernel and the Sheather–Jones plug-in bandwidth ([sheather_jones1991](@cite)):

```@example kde_np
kd_sj = estimate_kde(lwage; kernel=:epanechnikov, bw=:sj)
report(kd_sj)
```

Compare against Silverman's global rule-of-thumb bandwidth ([silverman1986](@cite)) on the same sample:

```@example kde_np
kd_sil = estimate_kde(lwage; kernel=:gaussian, bw=:silverman)
report(kd_sil)
```

## Model Specification

Given an i.i.d. scalar sample ``y_1, \dots, y_n`` drawn from a smooth density ``f``, the Rosenblatt–Parzen kernel density estimator evaluates ``\hat{f}(x_0)`` across an equally spaced grid spanning ``[\min(y) - \text{cut}\cdot h,\, \max(y) + \text{cut}\cdot h]`` ([silverman1986](@cite); [cameron_trivedi2005](@cite)):

```math
\hat{f}_h(x_0) = \frac{1}{n h} \sum_{i=1}^{n} K\!\left(\frac{x_0 - y_i}{h}\right),
\qquad
\int_{-\infty}^{\infty} K(u)\,du = 1,
\qquad
\int_{-\infty}^{\infty} u^2 K(u)\,du = 1
```

where:
- ``\hat{f}_h(x_0)`` is the estimated probability density at grid point ``x_0``.
- ``h > 0`` is the smoothing bandwidth governing the bias–variance tradeoff.
- ``K(\cdot)`` is a symmetric, non-negative, unit-variance kernel function (`:gaussian`, `:epanechnikov`, `:triangular`, or `:uniform`), so bandwidths remain on a common standard-deviation scale across kernels and ``\int \hat{f}_h(x)\,dx = 1``.

## Empirical Usage

### Right-Skewed Level Wages

Raw hourly wages (`wage`) exhibit strong right skewness and a sharp lower mode where Silverman's normal-reference rule oversmooths the peak. Compare `:silverman`, `:sj`, and a manual bandwidth override on `wage`:

```@example kde_np
kd_w_sil = estimate_kde(wage; kernel=:gaussian, bw=:silverman)
kd_w_sj  = estimate_kde(wage; kernel=:gaussian, bw=:sj)
kd_w_man = estimate_kde(wage; kernel=:epanechnikov, bw=0.80, npoints=256)
report(kd_w_sil)
report(kd_w_sj)
report(kd_w_man)
```

On the skewed wage distribution, the Sheather–Jones plug-in (`bw=:sj`) adapts to higher curvature near the mode by choosing a tighter bandwidth than `:silverman`, preserving peak sharpness without inducing spurious tail bumps.

### Comparing Unit-Variance Kernels

Because all four kernels in `estimate_kde` are standardized to unit variance (canonical variance scaling), switching between `:gaussian`, `:epanechnikov`, `:triangular`, and `:uniform` holds effective smoothing scale fixed while varying tail support and differentiability ([silverman1986](@cite)):

```@example kde_np
kd_tri  = estimate_kde(lwage; kernel=:triangular, bw=:sj)
kd_unif = estimate_kde(lwage; kernel=:uniform, bw=:sj)
report(kd_tri)
report(kd_unif)
```

The Epanechnikov kernel achieves the minimum asymptotic integrated mean squared error among non-negative kernels, while `:gaussian` guarantees an infinitely differentiable density estimate across the entire real line.

### Bimodal Mixture Detection

Nonparametric kernel density estimation readily exposes multimodality invisible to summary moments or normal overlays. Fit a two-component wage-mixture sample with Sheather–Jones bandwidth selection:

```@example kde_np
n_mix = 400
comp = rand(rng, n_mix) .< 0.45
y_mix = ifelse.(comp, 1.0 .+ 0.35 .* randn(rng, n_mix), 2.8 .+ 0.45 .* randn(rng, n_mix))
kd_mix_sil = estimate_kde(y_mix; kernel=:gaussian, bw=:silverman)
kd_mix_sj  = estimate_kde(y_mix; kernel=:gaussian, bw=:sj)
report(kd_mix_sil)
report(kd_mix_sj)
```

When a distribution is bimodal, Silverman's rule uses global dispersion ``\min(\hat{\sigma}, \mathrm{IQR}/1.349)`` and oversmooths the valley between modes, whereas `:sj` estimates curvature directly via derivative functionals and selects a smaller bandwidth that resolves both modes cleanly.

## Options

| Keyword | Type | Default | Description |
|:--------|:-----|:--------|:------------|
| `kernel` | `Symbol` | `:gaussian` | Unit-variance kernel: `:gaussian`, `:epanechnikov`, `:triangular`, or `:uniform`. |
| `bw` | `Union{Symbol,Real}` | `:silverman` | Bandwidth rule (`:silverman`, `:sj`) or positive scalar bandwidth ``h > 0``. |
| `npoints` | `Int` | `512` | Number of equally spaced evaluation points in the output grid `x`. |
| `cut` | `Real` | `3.0` | Grid extension beyond `extrema(y)` measured in multiples of ``h``. |

## Stored Results

`KernelDensity{T}` subtypes `AbstractAnalysisResult` and integrates with `report`, `plot_result`, and `refs`.

| Field | Type | Description |
|:------|:-----|:------------|
| `x` | `Vector{T}` | Equally spaced evaluation grid of length `npoints`. |
| `density` | `Vector{T}` | Estimated density values ``\hat{f}(x_j)`` matching `x`. |
| `bandwidth` | `T` | Selected or user-supplied bandwidth ``h``. |
| `kernel` | `Symbol` | Unit-variance kernel identifier. |
| `bw_method` | `Symbol` | Bandwidth rule (`:silverman`, `:sj`, or `:manual`). |
| `data` | `Vector{T}` | Copy of the input sample observations. |
| `nobs` | `Int` | Number of observations ``n``. |

## Methodology

### Unit-Variance Kernels

Each kernel is scaled to satisfy ``\int u^2 K(u)\,du = 1``:
- **Gaussian (`:gaussian`)**: ``K(u) = (2\pi)^{-1/2} e^{-u^2/2}`` for ``u \in \mathbb{R}``.
- **Epanechnikov (`:epanechnikov`)**: ``K(u) = \frac{3}{4\sqrt{5}}(1 - u^2/5)`` on ``|u| < \sqrt{5}``.
- **Triangular (`:triangular`)**: ``K(u) = \frac{1}{\sqrt{6}}(1 - |u|/\sqrt{6})`` on ``|u| < \sqrt{6}``.
- **Uniform (`:uniform`)**: ``K(u) = \frac{1}{2\sqrt{3}}`` on ``|u| < \sqrt{3}``.

### Bandwidth Selection

Optimal smoothing balances squared bias ``O(h^4)`` against variance ``O((nh)^{-1})``, minimizing asymptotic mean integrated squared error (AMISE) at rate ``h^* \propto n^{-1/5}`` ([silverman1986](@cite); [sheather_jones1991](@cite)):

```math
h_{\mathrm{Sil}} = 0.9\,\min\!\left(\hat{\sigma},\, \frac{\mathrm{IQR}}{1.349}\right) n^{-1/5},
\qquad
h_{\mathrm{SJ}} = \left(\frac{R(K)}{n\,\hat{\phi}_4(\alpha_2(h_{\mathrm{SJ}}))}\right)^{1/5}
```

where:
- ``\hat{\sigma}`` and ``\mathrm{IQR}`` are the sample standard deviation and interquartile range.
- ``R(K) = \int K(u)^2\,du`` is the kernel roughness constant.
- ``\hat{\phi}_4(\alpha_2(h))`` is the pairwise Gaussian fourth-derivative density functional evaluated at pilot scale ``\alpha_2(h)`` constructed from the sixth-derivative functional ``\hat{\phi}_6``.
- `estimate_kde` solves the Sheather–Jones fixed-point equation numerically by bracketing and bisection, achieving fast convergence without assuming normality.

### Error Diagnostics

- `ArgumentError`: thrown if `length(y) < 2`; if `y` contains `NaN` or infinite values; if `kernel` is unrecognized; if `bw` is neither `:silverman`, `:sj`, nor a positive finite scalar; if `npoints < 2`; or if `cut < 0`.
- Fallback warnings: under `bw=:sj`, `estimate_kde` emits a warning and falls back to Silverman's rule if sample dispersion is degenerate, if the pilot functional is non-positive, or if the fixed-point equation cannot be bracketed.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Local Polynomial Regression](@ref local_polynomial_regression), [Covariate-Adjusted Binscatter](@ref binscatter), [Spline Series Regression](@ref spline_regression), [Regression Discontinuity Designs](@ref regression_discontinuity), [Regression Econometrics API](@ref api_regression), [API Reference](@ref api_page).
