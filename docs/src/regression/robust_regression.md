# [Outlier-Robust Regression](@id robust_regression)

Estimates linear regression models resistant to vertical outliers and high-leverage contamination via Huber and Tukey bisquare M-estimation (`method = :m`) and high-breakdown, high-efficiency Salibian-Barrera–Yohai fast-S MM-estimation (`method = :mm`) with Huber–Ronchetti sandwich standard errors.

## Syntax

```julia
# M-estimation and MM-estimation (matrix or CrossSectionData)
m_rob = estimate_robust(y, X; psi=:huber, method=:m, k=nothing,
                        max_iter=50, tol=1e-6, scale_update=:mad,
                        rng=Random.default_rng(), seed=nothing,
                        n_resample=500, varnames=nothing, depvar="y")
m_rob = estimate_robust(cs, depvar, indepvars; intercept=true,
                        psi=:huber, method=:m, k=nothing, max_iter=50,
                        tol=1e-6, scale_update=:mad,
                        rng=Random.default_rng(), seed=nothing,
                        n_resample=500)
```

## Quick Start

```@setup robust_ex
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(20260505)
sl = load_example(:stackloss)
```

Fit Huber M-estimation on the classic Brownlee [brownlee1965](@cite) ammonia-plant stack-loss dataset (`load_example(:stackloss)`), where four anomalous plant operating days contaminate ordinary least squares:

```@example robust_ex
m_huber = estimate_robust(sl, Symbol("stack.loss"),
                          [Symbol("Air.Flow"), Symbol("Water.Temp"), Symbol("Acid.Conc.")];
                          psi=:huber, method=:m)
report(m_huber)
```

Fit a 50-percent-breakdown, 95-percent-Gaussian-efficiency MM-estimator (`method = :mm`) on the same plant data:

```@example robust_ex
m_mm = estimate_robust(sl, Symbol("stack.loss"),
                       [Symbol("Air.Flow"), Symbol("Water.Temp"), Symbol("Acid.Conc.")];
                       method=:mm, rng=rng)
report(m_mm)
```

## Model Specification

Given observations ``\{(y_i, x_i)\}_{i=1}^{n}`` with residual scale estimate ``\hat{s} > 0``, [`estimate_robust`](@ref) replaces quadratic OLS loss with a bounded-influence loss ``\rho(\cdot)`` [huber1964](@cite), [yohai1987](@cite):

```math
\hat{\beta} = \arg\min_{\beta \in \mathbb{R}^p} \sum_{i=1}^{n} \rho\!\left(\frac{y_i - x_i' \beta}{\hat{s}}\right), \qquad
\sum_{i=1}^{n} w_i(\hat{\beta})\, (y_i - x_i' \hat{\beta})\, x_i = 0, \qquad
w_i(\beta) = \frac{\psi(u_i)}{u_i}
```

where:
- ``u_i = (y_i - x_i' \beta) / \hat{s}`` is the scale-standardized residual,
- ``\psi(u) = \rho'(u)`` is the influence function and ``w_i = \psi(u_i) / u_i \in [0, 1]`` is the resulting IRLS observation weight,
- for `:huber` (default tuning ``k = 1.345``, 95 percent asymptotic Gaussian efficiency), ``\psi_H(u) = \max(-k, \min(u, k))`` is convex and bounds the influence of large vertical residuals,
- for `:bisquare` (Tukey's redescending biweight, default tuning ``c = 4.685``, 95 percent efficiency), ``\psi_B(u) = u\bigl(1 - (u/c)^2\bigr)^2 \mathbf{1}\{|u| < c\}`` smoothly assigns exact weight ``0`` to gross outliers beyond ``|u_i| \ge c``.

Because M-estimation initialized from OLS can still be pulled by high-leverage ``x``-outliers, `method = :mm` pairs an initial 50-percent-breakdown S-estimator (which minimizes a robust scale under bisquare tuning ``c_0 = 1.548``) with a high-efficiency redescending M-step holding the S-scale fixed [yohai1987](@cite), [salibian_yohai2006](@cite).

## Empirical Usage

### Stack-Loss Plant Contamination Benchmark

The Brownlee [brownlee1965](@cite) stack-loss dataset records ``n = 21`` consecutive operating days of an ammonia-oxidation plant; observations 1, 3, 4, and 21 are well-known transitional startup anomalies that bias OLS slopes severely. Contrast ordinary least squares against Huber M-estimation, Tukey bisquare M-estimation, and MM-estimation:

```@example robust_ex
m_ols = estimate_reg(sl, Symbol("stack.loss"),
                     [Symbol("Air.Flow"), Symbol("Water.Temp"), Symbol("Acid.Conc.")];
                     cov_type=:hc1)
report(m_ols)
```

```@example robust_ex
m_bi = estimate_robust(sl, Symbol("stack.loss"),
                       [Symbol("Air.Flow"), Symbol("Water.Temp"), Symbol("Acid.Conc.")];
                       psi=:bisquare, method=:m)
report(m_bi)
```

Under OLS, the four anomalous days inflate the `Water.Temp` slope (`~1.30`) and residual dispersion. Huber M-estimation dampens the extreme residuals, while redescending Tukey bisquare (`:bisquare`) and MM-estimation (`method = :mm`) sharply downweight the four startup anomalies and recover a much tighter, lower-variance slope on `Water.Temp` (`~0.58`) alongside a higher robust ``R^2``.

### High-Leverage Contamination Under MM-Estimation

When outliers appear in both ``X`` and ``y`` (bad leverage points), standard Huber M-estimation inherits breakdown vulnerability from its OLS starting point. In a calibrated 180-observation regression where 8 percent of observations suffer simultaneous covariate leverage and vertical contamination, `method = :mm` preserves accurate recovery of the true slopes ``\beta = (1.0, 2.0, -1.5)``:

```@example robust_ex
n_c = 180
X_c = hcat(ones(n_c), randn(rng, n_c, 2))
y_c = X_c * [1.0, 2.0, -1.5] .+ 0.6 .* randn(rng, n_c)
# Contaminate 14 observations with both high leverage and vertical shifts
X_c[1:14, 2] .= 6.5 .+ 0.3 .* randn(rng, 14)
y_c[1:14]    .= -10.0 .+ 0.5 .* randn(rng, 14)

m_lev_mm = estimate_robust(y_c, X_c; method=:mm, n_resample=300,
                           varnames=["const", "x1", "x2"], depvar="y", rng=rng)
report(m_lev_mm)
```

MM-estimation identifies the contaminated cluster through its 50-percent-breakdown S-scale initialization, assigns near-zero final bisquare weights to those 14 points, and recovers ``\beta \approx (1.0, 2.0, -1.5)``.

### Scale Estimation Choices

By default, M-estimation updates the residual scale at each IRLS pass using the normalized median absolute deviation (`scale_update = :mad`, ``\hat{s} = 1.4826 \cdot \operatorname{median}|r_i|``). Huber's Proposal 2 (`scale_update = :proposal2`) solves a simultaneous scale equation alongside ``\beta`` [huber_ronchetti2009](@cite):

```@example robust_ex
m_prop2 = estimate_robust(sl, Symbol("stack.loss"),
                          [Symbol("Air.Flow"), Symbol("Water.Temp"), Symbol("Acid.Conc.")];
                          psi=:huber, method=:m, scale_update=:proposal2)
report(m_prop2)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `psi` | `Symbol` | `:huber` | Influence function for `method = :m`: `:huber` (monotone) or `:bisquare` (redescending Tukey biweight). |
| `method` | `Symbol` | `:m` | Estimator family: `:m` (IRLS M-estimation) or `:mm` (fast-S + bisquare MM-estimation). |
| `k` | `Union{Nothing,Real}` | `nothing` | Tuning constant (`nothing` selects `1.345` for `:huber` and `4.685` for `:bisquare` / `:mm`). |
| `max_iter` | `Int` | `50` | Maximum IRLS iterations. |
| `tol` | `Real` | `1e-6` | Relative coefficient convergence tolerance (`max(1e-6, default_abstol(T))`). |
| `scale_update` | `Symbol` | `:mad` | Residual scale rule for M-estimation: `:mad` (normalized MAD) or `:proposal2` (Huber Proposal 2). |
| `rng` | `AbstractRNG` | `Random.default_rng()` | Random number generator for fast-S subsampling (`method = :mm`). |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional integer seed overriding `rng` and recorded in `manifest`. |
| `n_resample` | `Int` | `500` | Number of elemental ``p``-subsets drawn by the fast-S algorithm (`method = :mm`). |
| `varnames` | `Union{Nothing,Vector{String}}` | `nothing` | Regressor labels matching the columns of `X`. |
| `depvar` | `String` | `"y"` | Dependent variable label displayed in `report`. |
| `intercept` | `Bool` | `true` | Prepend a constant column when calling the `CrossSectionData` method. |

## Stored Results

| Field | Type | Description |
|---|---|---|
| `y`, `X` | `Vector{T}`, `Matrix{T}` | Outcome vector and regressor design matrix. |
| `beta` | `Vector{T}` | Estimated robust regression coefficients. |
| `vcov_mat` | `Matrix{T}` | Huber–Ronchetti asymptotic sandwich covariance matrix. |
| `scale` | `T` | Final robust residual scale estimate ``\hat{s}``. |
| `weights` | `Vector{T}` | Final IRLS observation weights ``w_i \in [0, 1]`` (near `0` for flagged outliers). |
| `residuals`, `fitted` | `Vector{T}` | Raw residuals ``y - X\hat{\beta}`` and fitted values ``X\hat{\beta}``. |
| `psi`, `method` | `Symbol`, `Symbol` | Influence function and estimator variant (`:m` or `:mm`). |
| `tuning` | `T` | Active influence-function tuning constant. |
| `robust_r2` | `T` | Weighted robust coefficient of determination. |
| `varnames`, `depvar` | `Vector{String}`, `String` | Regressor labels and dependent variable name. |
| `converged`, `iterations` | `Bool`, `Int` | Convergence indicator and IRLS iteration count. |
| `manifest` | `Union{ReproManifest,Nothing}` | Reproducibility manifest recording RNG state for stochastic fast-S fits. |

Supported `StatsAPI` and reporting accessors on `RobustRegModel{T}`: `report`, `coef`, `vcov`, `stderror`, `confint`, `residuals`, `fitted`, `predict`, `nobs`, `dof`, `dof_residual`.

## Methodology

### Fast-S MM Refinement

For `method = :mm`, [`estimate_robust`](@ref) implements the Salibian-Barrera and Yohai [salibian_yohai2006](@cite) fast-S algorithm: it draws `n_resample` elemental ``p``-element subsets with pre-seeded `Xoshiro` streams, runs two local I-step refinements per candidate, retains the best low-scale candidates, iterates the winners to full S-scale convergence with bisquare constant ``c_0 = 1.548`` (50 percent breakdown point), and then runs IRLS with high-efficiency bisquare tuning ``c_1 = 4.685`` holding the S-scale ``\hat{s}`` fixed [yohai1987](@cite).

### Huber–Ronchetti Sandwich Covariance

Inference uses the high-breakdown finite-sample corrected sandwich covariance of [huber_ronchetti2009](@cite):

```math
\widehat{\operatorname{Var}}(\hat{\beta}) = \hat{s}^2 \cdot \frac{n}{n - p} \cdot \kappa_{\text{HR}}^2 \, J^{-1} M J^{-1}, \qquad
M = \sum_{i=1}^{n} \psi(u_i)^2 x_i x_i', \qquad
J = \sum_{i=1}^{n} \psi'(u_i)\, x_i x_i', \qquad
\kappa_{\text{HR}} = 1 + \frac{p}{n} \frac{\operatorname{Var}(\psi'(u))}{\left[\operatorname{mean}(\psi'(u))\right]^2}
```

where:
- ``u_i = (y_i - x_i' \hat{\beta}) / \hat{s}`` are the standardized residuals at convergence,
- ``\psi'(u_i)`` is the derivative of the influence function (``\mathbf{1}\{|u_i| \le k\}`` for Huber; ``(1 - (u_i/c)^2)(1 - 5(u_i/c)^2)\mathbf{1}\{|u_i| < c\}`` for Tukey bisquare),
- if redescending ``\psi'`` renders ``J`` indefinite, ``J`` falls back to the symmetric positive-definite IRLS weighted bread ``(\operatorname{mean}(\psi') / \operatorname{mean}(w)) \sum_{i=1}^{n} w_i x_i x_i'``, ensuring zero-weight leverage outliers cannot collapse standard errors,
- ``\kappa_{\text{HR}}`` is the finite-sample curvature correction preventing anti-conservative standard errors in small samples such as Brownlee's ``n = 21`` plant dataset.

### Error Diagnostics

- `ArgumentError`: thrown when `size(X, 1) != length(y)`, `n <= p`, `method` is not in `(:m, :mm)`, `psi` is not in `(:huber, :bisquare)`, `scale_update` is not in `(:mad, :proposal2)`, `k <= 0`, or `length(varnames) != p`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Least Squares Regression](@ref ols_wls), [Quantile Regression](@ref quantile_regression), [Penalized Regression](@ref penalized_regression), [Regression Econometrics API](@ref api_regression).
