# [Regression Discontinuity Designs](@id regression_discontinuity)

Regression discontinuity (RD) designs identify local average treatment effects when treatment assignment jumps discontinuously at a known threshold ``c`` of a continuous running variable ``X_i``. `MacroEconometricModels.jl` implements sharp and fuzzy local-polynomial RD estimation in [`estimate_rdd`](@ref) with MSE-optimal plug-in bandwidth selection, boundary kernels (`:triangular`, `:epanechnikov`, `:uniform`), and bias-corrected robust confidence intervals following the local-polynomial framework of Calonico, Cattaneo, and Titiunik (2014) and [fan_gijbels1996](@citet).

## Syntax

```julia
# Sharp or fuzzy local-polynomial Regression Discontinuity Design
rd = estimate_rdd(y, running;
                  cutoff=0.0,
                  fuzzy=nothing,
                  kernel=:triangular,
                  p=1,
                  h=nothing,
                  b=nothing,
                  conf_level=0.90)
```

## Quick Start

```@setup rdd_local
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(20260511)

n_rd = 800
x_rd = 2.0 .* rand(rng, n_rd) .- 1.0
y_sharp = 0.5 .+ 1.2 .* x_rd .- 0.6 .* x_rd .^ 2 .+ 0.3 .* x_rd .^ 3 .+
          1.5 .* (x_rd .>= 0.0) .+ 0.4 .* randn(rng, n_rd)

# Fuzzy RD: scholarship eligibility at cutoff c = 0 increases take-up by 0.55
p_treat = clamp.(0.18 .+ 0.08 .* x_rd .+ 0.55 .* (x_rd .>= 0.0), 0.05, 0.95)
d_fuzzy = Float64.(rand(rng, n_rd) .< p_treat)
y_fuzzy = 0.4 .+ 0.9 .* x_rd .- 0.3 .* x_rd .^ 2 .+
          2.0 .* d_fuzzy .+ 0.45 .* randn(rng, n_rd)
```

Estimate a sharp RD treatment jump at threshold ``c = 0`` using default local-linear regression (`p=1`), triangular boundary kernel, and MSE-optimal main and pilot bandwidths ``(h, b)``:

```@example rdd_local
rd_sharp = estimate_rdd(y_sharp, x_rd; cutoff=0.0)
report(rd_sharp)
```

Estimate a fuzzy RD complier local average treatment effect by supplying the realized binary treatment vector `d_fuzzy` via `fuzzy`:

```@example rdd_local
rd_fuzzy = estimate_rdd(y_fuzzy, x_rd; cutoff=0.0, fuzzy=d_fuzzy)
report(rd_fuzzy)
```

## Model Specification

Let ``Y_i`` denote the outcome, ``X_i`` a continuous running (forcing) variable with threshold ``c``, and ``D_i \in \{0, 1\}`` realized treatment receipt ([cameron_trivedi2005](@cite); [wooldridge2010](@cite)). Under continuity of conditional potential-outcome expectations ``\mathbb{E}[Y_i(0) \mid X_i = x]`` and ``\mathbb{E}[Y_i(1) \mid X_i = x]`` at ``x = c``, the sharp RD jump (``D_i = \mathbf{1}\{X_i \ge c\}``) and fuzzy RD local Wald ratio identify local causal effects at the cutoff:

```math
\tau_{\mathrm{sharp}} = \lim_{x \downarrow c}\mathbb{E}[Y_i \mid X_i = x] - \lim_{x \uparrow c}\mathbb{E}[Y_i \mid X_i = x],
\qquad
\tau_{\mathrm{fuzzy}} = \frac{\lim_{x \downarrow c}\mathbb{E}[Y_i \mid X_i = x] - \lim_{x \uparrow c}\mathbb{E}[Y_i \mid X_i = x]}
{\lim_{x \downarrow c}\mathbb{E}[D_i \mid X_i = x] - \lim_{x \uparrow c}\mathbb{E}[D_i \mid X_i = x]}
```

where:
- ``\tau_{\mathrm{sharp}} = \mathbb{E}[Y_i(1) - Y_i(0) \mid X_i = c]`` is the average treatment effect at threshold ``c`` under deterministic assignment.
- ``\tau_{\mathrm{fuzzy}} = \mathbb{E}[Y_i(1) - Y_i(0) \mid X_i = c, \text{complier}]`` is the local average treatment effect for units induced into treatment by crossing ``c`` under monotonicity and a nonzero first-stage jump ``\tau_D = \lim_{x \downarrow c}\mathbb{E}[D_i \mid X_i = x] - \lim_{x \uparrow c}\mathbb{E}[D_i \mid X_i = x] \neq 0``.
- One-sided local polynomials of degree ``p`` estimate the right-hand limit on ``x_i \in [c, c + h]`` and the left-hand limit on ``x_i \in [c - h, c)``.

## Empirical Usage

### Local Polynomial Sensitivity

Because local-polynomial boundary regression trades smoothing bias against variance near ``x = c``, empirical RD studies routinely verify stability across alternative boundary kernels (`:triangular`, `:epanechnikov`, `:uniform`) and local-quadratic specifications (`p=2`; [fan_gijbels1996](@cite)):

```@example rdd_local
rd_epan = estimate_rdd(y_sharp, x_rd; cutoff=0.0, kernel=:epanechnikov, p=1)
rd_unif = estimate_rdd(y_sharp, x_rd; cutoff=0.0, kernel=:uniform, p=1)
rd_quad = estimate_rdd(y_sharp, x_rd; cutoff=0.0, kernel=:triangular, p=2)
report(rd_epan)
report(rd_quad)
```

Across all three kernels and both local-linear (`p=1`) and local-quadratic (`p=2`) orders, the bias-corrected estimate `tau_bias_corrected` stays tightly centered near the true jump ``1.5`` while `ci_robust` covers ``1.5`` with nominal confidence.

### Bandwidth Sensitivity

In addition to automatic MSE-optimal selection (`h=nothing`, `b=nothing`), supply explicit scalar bandwidths `h` and `b` to inspect stability at tighter (``0.75\,h``) and wider (``1.25\,h``) neighborhoods around the cutoff:

```@example rdd_local
h_opt = rd_sharp.h
b_opt = rd_sharp.b
rd_narrow = estimate_rdd(y_sharp, x_rd; cutoff=0.0, h=0.75 * h_opt, b=0.75 * b_opt)
rd_wide   = estimate_rdd(y_sharp, x_rd; cutoff=0.0, h=1.25 * h_opt, b=1.25 * b_opt)
report(rd_narrow)
report(rd_wide)
```

As ``h`` narrows, effective window counts `(n_left, n_right)` shrink and `se_robust` widens, whereas bias-corrected point estimates remain stable when the conditional mean is smooth.

### Density Continuity Screening

RD designs with arbitrary policy thresholds (such as a passing test score ``c = 50.0``) set `cutoff` directly. Running-variable continuity across the threshold can be examined alongside the effective left and right window counts via univariate kernel density estimation ([`estimate_kde`](@ref)) or quantile binscatter ([cattaneo_etal2024](@cite)):

```@example rdd_local
score = 50.0 .+ 15.0 .* x_rd
y_pass = 2.0 .+ 0.08 .* (score .- 50.0) .+ 1.2 .* (score .>= 50.0) .+ 0.4 .* randn(rng, n_rd)
rd_score = estimate_rdd(y_pass, score; cutoff=50.0, conf_level=0.95)
kd_score = estimate_kde(score; kernel=:epanechnikov, bw=:sj)
report(rd_score)
report(kd_score)
```

## Options

| Keyword | Type | Default | Description |
|:--------|:-----|:--------|:------------|
| `cutoff` | `Real` | `0.0` | Known policy threshold ``c`` in the running variable. |
| `fuzzy` | `Union{Nothing,AbstractVector}` | `nothing` | Realized treatment receipt vector ``D_i`` for fuzzy RD (`nothing` estimates sharp RD). |
| `kernel` | `Symbol` | `:triangular` | Boundary kernel: `:triangular` (MSE-optimal at boundary), `:epanechnikov`, or `:uniform`. |
| `p` | `Int` | `1` | Local-polynomial order on each side of `cutoff` (`1` = local linear, `2` = local quadratic). |
| `h` | `Union{Nothing,Real}` | `nothing` | Main estimation bandwidth (`nothing` uses MSE-optimal plug-in selection). |
| `b` | `Union{Nothing,Real}` | `nothing` | Pilot bandwidth for order-``(p + 1)`` bias estimation (`nothing` selects plug-in pilot ``b \ge h``). |
| `conf_level` | `Real` | `0.90` | Confidence interval coverage probability (`DEFAULT_CI_MICRO`). |

## Stored Results

`RDDResult{T}` subtypes `AbstractFrequentistResult` and implements `confint` (returning `[ci_robust[1] ci_robust[2]]`), `report`, and `plot_result`.

| Field | Type | Description |
|:------|:-----|:------------|
| `tau_conventional`, `tau_bias_corrected` | `T` | Conventional order-``p`` jump estimate and bias-corrected RD estimate. |
| `se_conventional`, `se_robust` | `T` | Conventional standard error and bias-correction-adjusted robust standard error. |
| `ci_conventional`, `ci_robust` | `Tuple{T,T}` | Conventional and robust bias-corrected confidence intervals at `level`. |
| `pvalue_robust`, `z_robust` | `T` | Two-sided robust p-value and ``z``-statistic for ``H_0: \tau = 0``. |
| `h`, `b` | `T` | Main estimation bandwidth and bias-estimation pilot bandwidth. |
| `n_left`, `n_right` | `Int` | Effective observations inside ``[c - h, c)`` and ``[c, c + h]``. |
| `cutoff`, `p`, `kernel`, `level` | `T`, `Int`, `Symbol`, `T` | Threshold, polynomial order, boundary kernel, and confidence level. |
| `design`, `first_stage` | `Symbol`, `Union{Nothing,T}` | Design tag (`:sharp` or `:fuzzy`) and estimated treatment jump ``\hat{\tau}_D`` (`nothing` for sharp). |

## Methodology

### Bias-Corrected Local-Polynomial Inference

At the MSE-optimal main bandwidth ``h_{\mathrm{MSE}} \propto n^{-1/(2p+3)}``, leading smoothing bias is of the same asymptotic order as the standard error, causing conventional confidence intervals centered at ``\hat{\tau}_{\mathrm{conv}}`` to under-cover. Following Calonico, Cattaneo, and Titiunik (2014), `estimate_rdd` estimates the ``(p + 1)``-th derivative of the conditional expectation on each side ``s \in \{-, +\}`` using an order-``q = p + 1`` local polynomial at pilot bandwidth ``b``, expressing the bias-corrected boundary intercept linearly in the outcomes:

```math
\hat{\mu}_{s,\mathrm{bc}}(c) = w_{s,\mathrm{bc}}' y,
\qquad
w_{s,\mathrm{bc}}' = e_1' \Gamma_{s,p}^{-1}\!\left(X_{s,p}' W_{s,p} - \Lambda_{s,p}\,e_{p+2}' \Gamma_{s,q}^{-1} X_{s,q}' W_{s,q}\right)
```

where:
- ``X_{s,p}`` is the one-sided polynomial design matrix with rows ``[1, x_i - c, \dots, (x_i - c)^p]`` for observations on side ``s`` within ``|x_i - c| \le h``.
- ``W_{s,p} = \operatorname{diag}(K((x_i - c)/h))`` holds boundary kernel weights, with ``\Gamma_{s,p} = X_{s,p}' W_{s,p} X_{s,p}`` and leading bias moment ``\Lambda_{s,p} = X_{s,p}' W_{s,p} (x - c)^{p+1}``.
- ``w_{\mathrm{bc}} = w_{+,\mathrm{bc}} - w_{-,\mathrm{bc}}`` yields ``\hat{\tau}_{\mathrm{bc}} = w_{\mathrm{bc}}' y`` and exact heteroskedasticity-robust variance ``\widehat{\mathrm{Var}}(\hat{\tau}_{\mathrm{bc}}) = \sum_i w_{\mathrm{bc},i}^2 \hat{\sigma}_i^2``, automatically accounting for estimation variability in the pilot bias estimate.

For fuzzy RD, both numerator ``\hat{\tau}_Y`` and denominator ``\hat{\tau}_D`` use the same linear weight vector ``w_{\mathrm{bc}}``, and delta-method variance propagation combines numerator, denominator, and cross-covariance terms. Always report `tau_bias_corrected`, `se_robust`, and `ci_robust` for valid asymptotic coverage.

### Plug-In Bandwidth Selection

When `h=nothing`, `estimate_rdd` computes a global order-``(p + 2)`` polynomial pre-fit on each side of ``c`` to estimate curvature ``\hat{B}`` and local variance ``\hat{V}``, balancing asymptotic variance ``O((nh)^{-1})`` against squared bias ``O(h^{2(p+1)})`` via ``h_{\mathrm{MSE}} = C_K(p)[\hat{V}/(n \hat{B}^2)]^{1/(2p+3)}`` clamped to the observed support, with pilot bandwidth ``b \ge h``.

### Error Diagnostics

- `ArgumentError`: thrown if `length(y) != length(running)` (or `length(fuzzy) != length(y)`); if `kernel` is not `:triangular`, `:epanechnikov`, or `:uniform`; if `p < 0`; if manual `h <= 0` or `b <= 0`; if either side of `cutoff` has too few observations; or if the fuzzy first-stage jump is numerically zero (``|\hat{\tau}_D| \le 10^{-10}``).
- Thin pilot-window warning: `estimate_rdd` emits a warning and falls back to conventional weights if too few observations lie inside the pilot bandwidth `b` to fit the order-``(p + 1)`` bias polynomial.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Staggered Difference-in-Differences](@ref difference_in_differences), [Event-Study Local Projections](@ref event_study_lp), [Local Polynomial Regression](@ref local_polynomial_regression), [Kernel Density Estimation](@ref kernel_density), [Covariate-Adjusted Binscatter](@ref binscatter), [Regression Econometrics API](@ref api_regression), [API Reference](@ref api_page).
