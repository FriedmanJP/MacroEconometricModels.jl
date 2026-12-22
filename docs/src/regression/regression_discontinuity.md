# [Regression Discontinuity Designs](@id regression_discontinuity)

Regression discontinuity (RD) designs identify local average treatment effects when treatment assignment jumps discontinuously at a known threshold ``c`` of a continuous running variable ``X_i``. `MacroEconometricModels.jl` implements sharp and fuzzy local-polynomial RD estimation in [`estimate_rdd`](@ref) with MSE-optimal plug-in bandwidth selection, boundary kernels (`:triangular`, `:epanechnikov`, `:uniform`), and bias-corrected robust confidence intervals following the local-polynomial framework of [calonico_cattaneo_titiunik2014](@citet) and [fan_gijbels1996](@citet).

## Syntax

```julia
# Sharp or fuzzy local-polynomial Regression Discontinuity Design (array or CrossSectionData)
rd = estimate_rdd(y, running;
                  cutoff=0.0,
                  fuzzy=nothing,
                  kernel=:triangular,
                  p=1,
                  h=nothing,
                  b=nothing,
                  conf_level=0.90)
rd = estimate_rdd(cs, depvar, running_var; cutoff=0.0, fuzzy=nothing,
                  kernel=:triangular, p=1, h=nothing, b=nothing, conf_level=0.90)
```

## Quick Start

```@setup rdd_local
using MacroEconometricModels, LinearAlgebra, Statistics
hs = load_example(:head_start_rd)
hs_cutoff = 59.1984
```

Estimate the sharp RD effect of federal Head Start grant-writing assistance on child mortality ages 5–9 from amenable causes (`mort_hs`) across 639 US counties around the 1960 poverty-rate threshold ``c = 59.1984\%`` ([ludwig_miller2007](@cite); [calonico_cattaneo_titiunik2014](@cite)):

```@example rdd_local
rd_sharp = estimate_rdd(hs, :mort_hs, :povrate60; cutoff=hs_cutoff)
report(rd_sharp)
```

Estimate the fuzzy RD local Wald effect by supplying actual 1968 Office of Economic Opportunity Head Start outlays per four-year-old child (`hs_spend_68`) via `fuzzy`:

```@example rdd_local
rd_fuzzy = estimate_rdd(hs, :mort_hs, :povrate60;
                        cutoff=hs_cutoff, fuzzy=hs[:, "hs_spend_68"])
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

Replicate the rectangular-kernel (`h = 9.0`, `kernel = :uniform`) specification of [ludwig_miller2007](@citet) alongside Epanechnikov local-linear (`p = 1`) and triangular local-quadratic (`p = 2`) regressions ([fan_gijbels1996](@cite)):

```@example rdd_local
rd_lm   = estimate_rdd(hs, :mort_hs, :povrate60; cutoff=hs_cutoff, h=9.0, kernel=:uniform)
rd_epan = estimate_rdd(hs, :mort_hs, :povrate60; cutoff=hs_cutoff, kernel=:epanechnikov, p=1)
rd_quad = estimate_rdd(hs, :mort_hs, :povrate60; cutoff=hs_cutoff, kernel=:triangular, p=2)
report(rd_lm)
report(rd_quad)
```

Across all kernel choices and polynomial orders, the estimated mortality discontinuity at the ``59.1984\%`` cutoff remains negative—matching the original reduction of roughly ``1.9`` deaths per ``100{,}000`` children under the uniform `h = 9` bandwidth—while the positive fuzzy first-stage funding jump confirms higher federal outlays just above the threshold.

### Bandwidth Sensitivity

In addition to automatic MSE-optimal selection (`h=nothing`, `b=nothing`), supply explicit scalar bandwidths `h` and `b` to inspect stability at tighter (``0.75\,h``) and wider (``1.25\,h``) poverty-rate windows around ``59.1984\%``:

```@example rdd_local
h_opt = rd_sharp.h
b_opt = rd_sharp.b
rd_narrow = estimate_rdd(hs, :mort_hs, :povrate60;
                         cutoff=hs_cutoff, h=0.75 * h_opt, b=0.75 * b_opt)
rd_wide   = estimate_rdd(hs, :mort_hs, :povrate60;
                         cutoff=hs_cutoff, h=1.25 * h_opt, b=1.25 * b_opt)
report(rd_narrow)
report(rd_wide)
```

As ``h`` narrows, effective county counts `(n_left, n_right)` shrink and `se_robust` widens, whereas point estimates preserve their negative sign across windows.

### Placebo Outcome and Continuity Screening

Valid RD identification requires that outcomes unaffected by the program show no discontinuity at the threshold and that the running variable exhibits no suspicious bunching. Evaluate injury-related child mortality (`mort_injury`, a placebo cause not targeted by Head Start nutrition and screening) and inspect the smooth kernel density of 1960 county poverty rates ([`estimate_kde`](@ref); [cattaneo_etal2024](@cite)):

```@example rdd_local
rd_placebo = estimate_rdd(hs, :mort_injury, :povrate60;
                          cutoff=hs_cutoff, h=9.0, kernel=:uniform)
kd_pov = estimate_kde(hs[:, "povrate60"]; kernel=:epanechnikov, bw=:sj)
report(rd_placebo)
report(kd_pov)
```

Unlike Head-Start-amenable mortality, child injury mortality displays a small, statistically insignificant jump near zero at ``59.1984\%``.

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

At the MSE-optimal main bandwidth ``h_{\mathrm{MSE}} \propto n^{-1/(2p+3)}``, leading smoothing bias is of the same asymptotic order as the standard error, causing conventional confidence intervals centered at ``\hat{\tau}_{\mathrm{conv}}`` to under-cover. Following [calonico_cattaneo_titiunik2014](@citet), `estimate_rdd` estimates the ``(p + 1)``-th derivative of the conditional expectation on each side ``s \in \{-, +\}`` using an order-``q = p + 1`` local polynomial at pilot bandwidth ``b``, expressing the bias-corrected boundary intercept linearly in the outcomes:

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
