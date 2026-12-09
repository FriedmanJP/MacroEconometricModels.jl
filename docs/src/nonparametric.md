# [Binscatter, Kernel & Series Nonparametrics](@id nonparametric)

`MacroEconometricModels.jl` provides nonparametric estimation and visualization tools for conditional expectations and univariate distributions without imposing global parametric functional forms: canonical covariate-adjusted binscatter (`plot_result(...; view=:binscatter)`), univariate kernel density estimation ([`estimate_kde`](@ref)), Nadaraya–Watson and local-polynomial kernel regression ([`estimate_kernel_reg`](@ref)), Cleveland robust LOWESS smoothing ([`estimate_lowess`](@ref)), and clamped Cox–de Boor B-spline series bases ([`bspline_basis`](@ref)). All nonparametric estimators integrate directly with `report`, `refs`, and `plot_result`.

## Syntax

```julia
# 1. Canonical binscatter (CrossSectionData, PanelData, TimeSeriesData)
p = plot_result(cs; view=:binscatter, x="schooling", y="wage",
                controls=nothing, n_bins=0, fit=:ols, title="", ncols=0,
                save_path=nothing)
p = plot_result(pd; view=:binscatter, x="x", y="y",
                controls=nothing, demean=:none, n_bins=0, fit=:ols)

# 2. Univariate kernel density estimation
kd = estimate_kde(y; kernel=:gaussian, bw=:silverman, npoints=512, cut=3.0)
# kernel ∈ {:gaussian, :epanechnikov, :triangular, :uniform}
# bw     ∈ {:silverman, :sj} or positive Real

# 3. Nadaraya–Watson & local-polynomial kernel regression
kr = estimate_kernel_reg(y, x; method=:ll, degree=1, bw=:cv, kernel=:gaussian)
# method ∈ {:nw, :ll, :lp}; bw ∈ {:cv, :rot} or positive Real

# 4. Robust LOWESS scatterplot smoother
lf = estimate_lowess(y, x; f=2//3, iter=3, delta=nothing)

# 5. Clamped B-spline basis for series regression
bs = bspline_basis(horizons, degree, n_interior_knots; T=Float64)
```

## Quick Start

```@setup np
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(2026)

n_np = 160
x_np = sort(4π .* rand(rng, n_np))
y_np = sin.(x_np) .+ 0.3 .* randn(rng, n_np)
z_np = exp.(0.5 .* randn(rng, 200))

n_bs = 400
x_bs = randn(rng, n_bs)
w_bs = randn(rng, n_bs)
y_bs = 0.7 .* x_bs .+ 0.4 .* w_bs .+ randn(rng, n_bs)
cs_bs = CrossSectionData(hcat(x_bs, y_bs, w_bs); varnames=["schooling", "wage", "ability"])
```

Estimate a univariate kernel density with the Sheather–Jones plug-in bandwidth ([`estimate_kde`](@ref)) on a right-skewed sample:

```@example np
kd_sj = estimate_kde(z_np; kernel=:epanechnikov, bw=:sj)
report(kd_sj)
```

Fit a local-linear regression with leave-one-out cross-validated bandwidth ([`estimate_kernel_reg`](@ref)) on a nonlinear conditional mean ``y = \sin(x) + 0.3\varepsilon``:

```@example np
kr_ll = estimate_kernel_reg(y_np, x_np; method=:ll, bw=:cv)
report(kr_ll)
```

Apply Cleveland's robust LOWESS smoother ([`estimate_lowess`](@ref)) to the same noisy curve:

```@example np
lf = estimate_lowess(y_np, x_np; f=0.25, iter=3)
report(lf)
```

## Specification & Usage

### Canonical Binscatter with Covariate Adjustment

Following the binscatter framework of [cattaneo_etal2024](@cite), `plot_result(data; view=:binscatter, ...)` summarizes large cross-sectional, panel, or time-series datasets by partitioning the residualized running covariate into ``J`` equal-count quantile bins and plotting conditional bin means ``(\bar{x}_j, \bar{y}_j)`` together with an optional linear or quadratic OLS overlay:

```math
\tilde{y}_i = \hat{y}_i^{\perp W} + \bar{y}, \qquad \tilde{x}_i = \hat{x}_i^{\perp W} + \bar{x}, \qquad \bar{y}_j = \frac{1}{n_j} \sum_{i \in \mathcal{B}_j} \tilde{y}_i, \qquad \bar{x}_j = \frac{1}{n_j} \sum_{i \in \mathcal{B}_j} \tilde{x}_i
```

where:
- ``\hat{y}_i^{\perp W}`` and ``\hat{x}_i^{\perp W}`` are Frisch–Waugh–Lovell residuals after projecting out `[1, controls]` (and optional unit means under `demean=:within` on a `PanelData`),
- ``\bar{x}`` and ``\bar{y}`` restore the original variable scales so axis units remain directly interpretable,
- ``\mathcal{B}_1, \dots, \mathcal{B}_J`` are ``J`` equal-count quantile bins ordered by ``\tilde{x}_i`` (`n_bins=0` uses the canonical ``J = 20`` bins).

By the Frisch–Waugh–Lovell theorem, the linear overlay slope equals the multivariate OLS coefficient on `x` in `y ~ 1 + x + controls` (or within-group FE OLS when `demean=:within`). As shown in [cattaneo_etal2024](@cite), residualized binscatter matches the partially linear conditional expectation whenever the control effect is additive and linear; inspect `fit=:quadratic` or direct kernel regression when nonlinear interactions with controls are suspected:

```@example np
p_bs = plot_result(cs_bs; view=:binscatter, x="schooling", y="wage",
                   controls=["ability"], n_bins=20, fit=:linear)
m_fwl = estimate_reg(y_bs, hcat(ones(n_bs), x_bs, w_bs))
(plot_type = typeof(p_bs),
 fwl_slope = round(coef(m_fwl)[2]; digits=3),
 n_obs = nobs(cs_bs))
```

![Covariate-adjusted canonical binscatter of wage on schooling controlling for ability](assets/plots/binscatter.svg)
![Covariate-adjusted canonical binscatter of wage on schooling controlling for ability (dark)](assets/plots/binscatter_dark.svg)

### Kernel Density Estimation

[`estimate_kde`](@ref) evaluates the univariate kernel density on an equally spaced grid of `npoints` extending `cut * h` beyond the sample range:

```math
\hat{f}(x_0) = \frac{1}{n h} \sum_{i=1}^{n} K\!\left(\frac{x_0 - y_i}{h}\right)
```

where:
- ``\hat{f}(x_0)`` is the estimated density at grid point ``x_0``,
- ``y_1, \dots, y_n`` are the observed sample points,
- ``h > 0`` is the smoothing bandwidth selected by `:silverman` ([silverman1986](@cite)), `:sj` ([sheather_jones1991](@cite)), or a user scalar,
- ``K(\cdot)`` is a symmetric unit-variance kernel density (`:gaussian`, `:epanechnikov`, `:triangular`, or `:uniform`), ensuring comparable smoothing scales across kernels and ``\int \hat{f}(x)\,dx = 1``.

```@example np
kd_sil = estimate_kde(z_np; kernel=:gaussian, bw=:silverman)
kd_sjg = estimate_kde(z_np; kernel=:gaussian, bw=:sj)
(bw_silverman = round(kd_sil.bandwidth; digits=4),
 bw_sj = round(kd_sjg.bandwidth; digits=4),
 mode_sj = round(kd_sjg.x[argmax(kd_sjg.density)]; digits=4))
```

On the skewed lognormal sample, the Sheather–Jones solve-the-equation plug-in (`bw=:sj`) chooses a tighter bandwidth than Silverman's global scale rule (`bw=:silverman`), reducing mode flattening near the true mode ``e^{-0.25} \approx 0.7788``.

### Local Polynomial Regression & LOWESS

[`estimate_kernel_reg`](@ref) estimates ``m(x) = \mathbb{E}[y \mid x]`` at each sorted design point by weighted local least squares of order ``p`` ([nadaraya1964](@cite), [watson1964](@cite), [fan_gijbels1996](@cite)):

```math
\hat{m}(x_0) = e_1' \bigl(X_0' W_0 X_0\bigr)^{-1} X_0' W_0 y = \sum_{i=1}^{n} \ell_i(x_0)\, y_i
```

where:
- ``e_1 = [1, 0, \dots, 0]'`` selects the local intercept at evaluation point ``x_0``,
- ``X_0`` is the ``n \times (p+1)`` local Taylor design with ``i``-th row ``[1, x_i - x_0, \dots, (x_i - x_0)^p]``, where ``p = 0`` gives Nadaraya–Watson (`:nw`), ``p = 1`` gives local linear (`:ll`), and ``p = \text{degree}`` gives local polynomial (`:lp`),
- ``W_0 = \operatorname{diag}\!\bigl(K((x_1 - x_0)/h), \dots, K((x_n - x_0)/h)\bigr)`` holds the kernel weights and ``\ell(x_0)`` is the resulting linear smoother weight vector.

Compare local constant (`:nw`), local linear (`:ll`), local quadratic (`:lp`, `degree=2`), and robust LOWESS (`estimate_lowess`, [cleveland1979](@cite)) against the true ``\sin(x)`` curve:

```@example np
kr_nw  = estimate_kernel_reg(y_np, x_np; method=:nw, bw=:cv)
kr_lp  = estimate_kernel_reg(y_np, x_np; method=:lp, degree=2, bw=:cv)
kr_rot = estimate_kernel_reg(y_np, x_np; method=:ll, bw=:rot)
rmse(fhat, xs) = round(sqrt(mean((fhat .- sin.(xs)) .^ 2)); digits=4)

(rmse_nw = rmse(kr_nw.fitted, kr_nw.x),
 rmse_ll_cv = rmse(kr_ll.fitted, kr_ll.x),
 rmse_lp2 = rmse(kr_lp.fitted, kr_lp.x),
 rmse_ll_rot = rmse(kr_rot.fitted, kr_rot.x),
 rmse_lowess = rmse(lf.fitted, lf.x))
```

Leave-one-out cross-validation (`bw=:cv`) adapts to the curvature of ``\sin(x)`` and outperforms the density-based rule of thumb (`bw=:rot`), while `method=:ll` and `method=:lp` remove Nadaraya–Watson's boundary bias near the endpoints of the support.

### B-Spline Basis & Series Regression

For global series and sieve regression on an ordered grid or impulse-response horizon index, [`bspline_basis`](@ref) ([barnichon_brownlees2019](@cite)) constructs a clamped B-spline basis matrix ``B \in \mathbb{R}^{n \times K}`` with ``K = \text{n\_interior\_knots} + \text{degree} + 1`` basis functions summing identically to ``1`` across every row. Composing `bs.basis_matrix` directly with [`estimate_reg`](@ref) (or [`estimate_ridge`](@ref) for penalized splines) estimates series regressions with heteroskedasticity-robust standard errors:

```@example np
grid_h = collect(0:24)
bs = bspline_basis(grid_h, 3, 4)
y_ser = sin.(grid_h ./ 4.0) .+ 0.12 .* randn(rng, length(grid_h))
m_ser = estimate_reg(y_ser, bs.basis_matrix; cov_type=:hc1)
(n_basis = size(bs.basis_matrix, 2),
 partition_of_unity = round(maximum(abs.(sum(bs.basis_matrix; dims=2) .- 1.0)); digits=12),
 series_rmse = round(sqrt(mean((fitted(m_ser) .- sin.(grid_h ./ 4.0)) .^ 2)); digits=4))
```

For penalized B-spline local projections with cross-validated roughness penalties, see [Local Projections](@ref local_projections).

## Options

### Binscatter (`view=:binscatter`)

| Keyword | Type | Default | Description |
|---|---|---|---|
| `x` | `Union{String,Symbol,Int}` | `nothing` | Running covariate selector (required when `view=:binscatter`). |
| `y` | `Union{String,Symbol,Int}` | `nothing` | Outcome variable selector (required when `view=:binscatter`). |
| `controls` | `Union{AbstractVector,Nothing}` | `nothing` | Control variable selectors partialled out via Frisch–Waugh–Lovell before binning. |
| `n_bins` | `Int` | `0` | Number of equal-count quantile bins (`0` defaults to `20`). |
| `fit` | `Symbol` | `:ols` | Overlay curve on residualized data: `:ols`/`:linear`, `:quadratic`, or `:none`. |
| `demean` | `Symbol` | `:none` | Panel fixed-effect transform (`PanelData` only): `:none` or `:within`. |

### Kernel Density, Kernel Regression, LOWESS & B-Splines

| Keyword | Type | Default | Description |
|---|---|---|---|
| `kernel` | `Symbol` | `:gaussian` | Unit-variance kernel for `estimate_kde` and `estimate_kernel_reg`: `:gaussian`, `:epanechnikov`, `:triangular`, or `:uniform`. |
| `bw` | `Union{Symbol,Real}` | `:silverman` (`:cv` in regression) | Bandwidth selector: `:silverman` / `:sj` (KDE), `:cv` / `:rot` (kernel regression), or positive numeric `h`. |
| `npoints` | `Int` | `512` | Evaluation grid size in `estimate_kde`. |
| `cut` | `Real` | `3.0` | Grid padding beyond `[min(y), max(y)]` in multiples of `h` in `estimate_kde`. |
| `method` | `Symbol` | `:ll` | Local regression order in `estimate_kernel_reg`: `:nw` (degree 0), `:ll` (degree 1), or `:lp` (arbitrary `degree`). |
| `degree` | `Int` | `1` | Local-polynomial degree when `method=:lp` (ignored for `:nw` and `:ll`). |
| `f` | `Real` | `2//3` | LOWESS nearest-neighbor span fraction ``f \in (0, 1]`` in `estimate_lowess`. |
| `iter` | `Int` | `3` | Number of bisquare robustifying reweighting passes in `estimate_lowess`. |
| `delta` | `Union{Real,Nothing}` | `nothing` | LOWESS interpolation skip threshold (`nothing` sets `0.01 * (x_max - x_min)`). |
| `T` | `Type{<:AbstractFloat}` | `Float64` | Floating-point element type of the basis matrix in `bspline_basis`. |

## Stored Results

| Result Type | Key Fields | Accessors & Verbs |
|---|---|---|
| `KernelDensity{T}` | `x`, `density`, `bandwidth`, `kernel`, `bw_method`, `data`, `nobs` | `report`, `plot_result`, `refs` |
| `KernelRegression{T}` | `x`, `fitted`, `se`, `xdata`, `ydata`, `bandwidth`, `method`, `degree`, `kernel`, `bw_method`, `sigma2`, `nobs` | `report`, `plot_result`, `refs` |
| `LowessFit{T}` | `x`, `fitted`, `ydata`, `span`, `iter`, `nobs` | `report`, `plot_result`, `refs` |
| `BSplineBasis{T}` | `degree`, `n_interior_knots`, `knots`, `basis_matrix`, `horizons` | Composable with `estimate_reg`, `estimate_ridge`, and `estimate_smooth_lp` |

## Methods & Formulas

### Unit-Variance Kernels, Bandwidth Selection & Local-Polynomial Variance

All four kernels in `estimate_kde` and `estimate_kernel_reg` are scaled to unit variance (``\int u^2 K(u)\,du = 1``): Gaussian ``\phi(u)``, Epanechnikov on ``|u| < \sqrt{5}``, triangular on ``|u| < \sqrt{6}``, and uniform on ``|u| < \sqrt{3}``.
- **Silverman rule of thumb**: ``h = 0.9 \min(\hat{\sigma}, \mathrm{IQR}/1.349)\, n^{-1/5}`` ([silverman1986](@cite)).
- **Sheather–Jones plug-in (`bw=:sj`)**: solves ``(c_1 / \hat{\phi}_4(\alpha_2(h)))^{1/5} = h`` by bracketing and bisection using exact pairwise fourth- and sixth-derivative Gaussian functionals ``\hat{\phi}_4, \hat{\phi}_6`` ([sheather_jones1991](@cite)), warning and falling back to Silverman if the pilot functional is non-positive or cannot be bracketed.
- **Leave-one-out CV & pointwise SEs**: `estimate_kernel_reg` evaluates 30 candidate bandwidths spanning ``[0.25\,h_{\mathrm{rot}}, 3.0\,h_{\mathrm{rot}}]`` using the exact smoother-diagonal shortcut and computes effective-weight sandwich standard errors:

```math
\mathrm{CV}(h) = \frac{1}{n} \sum_{i=1}^{n} \left(\frac{y_i - \hat{m}_h(x_i)}{1 - H_{ii}(h)}\right)^2, \qquad \widehat{\mathrm{Var}}\!\bigl(\hat{m}(x_0)\bigr) = \hat{\sigma}^2 \|\ell(x_0)\|_2^2, \qquad \hat{\sigma}^2 = \frac{\sum_{i=1}^n (y_i - \hat{m}_i)^2}{\max(n - \operatorname{tr}(H), 1)}
```

where:
- ``H_{ii}(h) = \ell_i(x_i)`` is the self-influence weight at sorted design point ``x_i``,
- ``\operatorname{tr}(H) = \sum_{i=1}^n H_{ii}`` is the effective degrees of freedom of the linear smoother,
- whenever fewer than ``p + 1`` points carry meaningful kernel weight at ``x_0``, the local-polynomial solve falls back gracefully to Nadaraya–Watson weights.

### Tricube-Bisquare LOWESS & Cox–de Boor B-Splines

[`estimate_lowess`](@ref) selects the ``\lfloor f n \rfloor`` nearest neighbors around each target abscissa, weights them by the tricube kernel ``w(d) = (1 - (d / d_{\max})^3)^3``, fits a weighted local line, and runs `iter` robustness passes multiplying tricube weights by the bisquare weight ``(1 - (|r_i| / (6\,\mathrm{median}|r|))^2)^2`` for ``|r_i| < 6\,\mathrm{median}|r|`` and ``0`` beyond ([cleveland1979](@cite)). Note that both `estimate_kernel_reg` and `estimate_lowess` return `x`, `fitted`, and `ydata` sorted in ascending order of `x`.

[`bspline_basis`](@ref) evaluates clamped knots (endpoint multiplicity ``p + 1`` with equally spaced interior knots) through exact Cox–de Boor recursion:

```math
B_{j,p}(x) = \frac{x - t_j}{t_{j+p} - t_j} B_{j,p-1}(x) + \frac{t_{j+p+1} - x}{t_{j+p+1} - t_{j+1}} B_{j+1,p-1}(x)
```

where:
- ``t_1 \le t_2 \le \dots \le t_{K+p+1}`` is the clamped knot vector stored in `BSplineBasis.knots`,
- ``B_{j,0}(x) = \mathbf{1}\{t_j \le x < t_{j+1}\}`` (including the right boundary at ``t_{\mathrm{end}}``),
- ``p`` is the spline degree (`degree=3` gives cubic B-splines).

### Typed Error Diagnostics

- `DimensionMismatch`: thrown by `estimate_kernel_reg` and `estimate_lowess` when `length(x) != length(y)`, or by `BSplineBasis` if `size(basis_matrix, 2) != n_interior_knots + degree + 1`.
- `ArgumentError`: thrown for insufficient observations (`n < 2` for KDE/LOWESS/binscatter, `n < 3` for kernel regression), unknown `kernel`/`bw`/`method`/`fit`/`demean` symbols, non-positive numeric `bw`, `npoints < 2`, `degree < 0`, `iter < 0`, `n_bins < 1`, or missing `x`/`y` selectors in `view=:binscatter`.

## References

- [barnichon_brownlees2019](@cite)
- [cattaneo_etal2024](@cite)
- [cleveland1979](@cite)
- [fan_gijbels1996](@cite)
- [nadaraya1964](@cite)
- [sheather_jones1991](@cite)
- [silverman1986](@cite)
- [watson1964](@cite)

**See also**: [Linear, IV & Systems Regression](@ref linear_iv_systems), [Difference-in-Differences, Event Studies & RDD](@ref causal_inference), [Local Projections](@ref local_projections), [Panel Regression Models](@ref panel_models), [Data Containers & Metadata](@ref data_containers), [Visualization](@ref visualization), [Reporting & Publication Tables](@ref reporting_tables), [API Reference](@ref api_page).
