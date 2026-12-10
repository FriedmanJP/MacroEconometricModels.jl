# [Smooth Local Projections](@id lp_smooth)

Smooth Local Projections regularize horizon-by-horizon local projection impulse responses onto a penalized cubic B-spline basis across horizons ``h = 0, 1, \dots, H``, substantially reducing estimation variance at medium and long horizons while preserving the robustness of direct projections [barnichon_brownlees2019](@cite). In `MacroEconometricModels.jl`, [`estimate_smooth_lp`](@ref) propagates the full cross-horizon overlapping-HAC covariance matrix into smoothed standard errors and pairs with blocked cross-validation ([`cross_validate_lambda`](@ref)) and B-spline construction utilities ([`bspline_basis`](@ref)).

## Syntax

```julia
# Penalized B-spline local projection
sm_lp = estimate_smooth_lp(Y, shock_var, horizon;
                           degree=3, n_knots=4, lambda=0.0,
                           lags=4, response_vars=collect(1:size(Y, 2)),
                           cov_type=:newey_west, bandwidth=0,
                           varnames=["y$i" for i in 1:size(Y, 2)])

# Select optimal roughness penalty via blocked k-fold cross-validation
lam_opt = cross_validate_lambda(Y, shock_var, horizon;
                                lambda_grid=10.0 .^ (-4:0.5:2),
                                k_folds=5, lags=4,
                                response_vars=collect(1:size(Y, 2)),
                                cov_type=:newey_west, bandwidth=0)

# Extract smoothed IRF, basis, and unrestricted-vs-smooth comparison
ir_sm = irf(sm_lp; conf_level=0.68)
basis = bspline_basis(collect(0:horizon), degree, n_knots)
comp  = compare_smooth_lp(Y, shock_var, horizon; lambda=1.0, lags=4)
```

## Quick Start

```@setup lp_smooth
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(202624)

mp = load_example(:mp_shocks)
Y_raw = mp.data[37:192, 1:4]
Y_us = (Y_raw .- mean(Y_raw; dims=1)) ./ std(Y_raw; dims=1)
var_names = ["ygap", "infl", "ffr", "lpcom"]
```

Estimate a penalized cubic B-spline local projection of standardized quarterly US macro responses (`ygap`, `infl`, `ffr`, `lpcom`) to a federal funds rate innovation over 10 quarters:

```@example lp_smooth
sm_lp = estimate_smooth_lp(Y_us, 3, 10;
                           degree=3, n_knots=4, lambda=1.0, lags=2,
                           varnames=var_names)
report(sm_lp)
```

Inspect the underlying cubic B-spline basis across horizons ``0:10``:

```@example lp_smooth
report(sm_lp.spline_basis)
```

## Model Specification

Unrestricted local projections ([jorda2005](@cite)) estimate a separate coefficient vector ``\beta_h`` at each horizon ``h = 0, \dots, H``, which can produce jagged paths and wide confidence bands in moderate macroeconomic samples. Following [barnichon_brownlees2019](@citet), Smooth Local Projections express the impulse response function for each variable as a linear combination of ``K`` B-spline basis functions ``B_1(h), \dots, B_K(h)`` and penalize integrated curvature through a second-difference roughness matrix ``R``:

```math
\beta(h) = \sum_{j=1}^{K} \theta_j B_j(h), \qquad
\hat{\theta} = \arg\min_{\theta} \left\{ (\hat{\beta} - B \theta)' W (\hat{\beta} - B \theta) + \lambda \, \theta' R \theta \right\}
```

where:
- ``\hat{\beta} \in \mathbb{R}^{H+1}`` stacks the unrestricted per-horizon local projection impulse response estimates,
- ``B \in \mathbb{R}^{(H+1) \times K}`` is the B-spline evaluation matrix (`spline_basis.basis_matrix`) of polynomial `degree` with `n_knots` interior knots,
- ``R = D_2' D_2 \in \mathbb{R}^{K \times K}`` is the positive-semidefinite second-difference roughness penalty matrix favoring linear impulse response paths as ``\lambda \to \infty``,
- ``\lambda \ge 0`` controls the bias–variance trade-off (`lambda = 0.0` yields unpenalized B-spline projection; larger ``\lambda`` shrinks curvature smoothly).

## Empirical Usage

### Cross-Validated Roughness Penalty

Rather than choosing ``\lambda`` arbitrarily, [`cross_validate_lambda`](@ref) partitions the sample into `k_folds` contiguous time blocks (preserving serial dependence inside each validation fold) and selects the penalty in `lambda_grid` that minimizes out-of-sample multi-horizon prediction error [barnichon_brownlees2019](@cite).

```@example lp_smooth
lam_cv = cross_validate_lambda(Y_us, 3, 10;
                               lambda_grid=[0.01, 0.1, 1.0, 5.0, 20.0],
                               k_folds=3, lags=2)
sm_cv = estimate_smooth_lp(Y_us, 3, 10;
                           degree=3, n_knots=4, lambda=lam_cv, lags=2,
                           varnames=var_names)
report(irf(sm_cv; conf_level=0.68))
```

### Variance Reduction Relative to Unrestricted LP

Comparing the unrestricted linear LP against the cross-validated smooth LP highlights how B-spline shrinkage damps high-frequency horizon wobble in the output gap and inflation responses while preserving peak amplitude and timing.

```@example lp_smooth
lp_unr = estimate_lp(Y_us, 3, 10; lags=2, varnames=var_names)
report(irf(lp_unr; conf_level=0.68))
```

Notice that standard errors shrink smoothly across horizons `h = 4..10` relative to the unrestricted projection because cross-horizon pooling borrows strength from neighboring horizons without imposing a parametric VAR lag polynomial.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `degree` | `Int` | `3` | Polynomial degree of the B-spline basis in `estimate_smooth_lp` (cubic by default). |
| `n_knots` | `Int` | `4` | Number of interior knots spaced across `0:horizon` in `estimate_smooth_lp`. |
| `lambda` | `Real` | `0.0` | Second-difference roughness penalty weight (``\lambda = 0`` gives unpenalized spline projection). |
| `lags` | `Int` | `4` | Number of lagged system control blocks ``y_{t-1}, \dots, y_{t-\text{lags}}``. |
| `response_vars` | `Vector{Int}` | `collect(1:size(Y, 2))` | Column indices of response variables to project. |
| `cov_type` | `Symbol` | `:newey_west` | Covariance estimator for cross-horizon influence-function variance (`:newey_west`, `:white`, `:driscoll_kraay`). |
| `bandwidth` | `Int` | `0` | Fixed HAC truncation lag (`0` selects automatic Andrews bandwidth [andrews1991](@cite)). |
| `varnames` | `Vector{String}` | `["y$i" for i in 1:size(Y, 2)]` | Variable labels attached to tables and plots. |
| `lambda_grid` | `Vector{T}` | `10.0 .^ (-4:0.5:2)` | Candidate roughness penalties searched by `cross_validate_lambda`. |
| `k_folds` | `Int` | `5` | Number of contiguous time folds in `cross_validate_lambda`. |
| `conf_level` | `Real` | `0.68` | Nominal confidence level for smoothed IRF bands (`DEFAULT_CI_MACRO`). |

## Stored Results

| Result Type | Key Fields | Accessors and Post-Estimation Verbs |
|---|---|---|
| `SmoothLPModel{T}` | `Y`, `shock_var`, `response_vars`, `horizon`, `lags`, `spline_basis`, `theta`, `vcov_theta`, `lambda`, `irf_values`, `irf_se`, `residuals`, `T_eff`, `cov_estimator`, `varnames` | `report`, `irf`, `coef`, `vcov`, `residuals`, `predict`, `nobs` |
| `BSplineBasis{T}` | `degree`, `n_interior_knots`, `knots`, `basis_matrix`, `horizons` | `report`, `n_basis` |
| `LPImpulseResponse{T}` | `values`, `ci_lower`, `ci_upper`, `se`, `horizon`, `response_vars`, `shock_var`, `cov_type`, `conf_level` | `report`, `plot_result`, `cumulative_irf`, `long_table`, `save_model` |

## Methodology

Treating per-horizon local projection estimates as independent across ``h`` severely understates the variance of spline-smoothed responses because overlapping forecast errors ``u_{t+h}`` and ``u_{t+h'}`` are strongly correlated across adjacent horizons. `estimate_smooth_lp` therefore forms the horizon-aligned shock influence functions ``\psi_{h,t} = \bigl[(X_h' X_h)^{-1}\bigr]_{2,\cdot} x_{h,t} u_{h,t}`` for every ``h = 0, \dots, H``, computes the full ``(H + 1) \times (H + 1)`` Bartlett-HAC cross-horizon covariance matrix ``\hat{\Sigma}_{\hat{\beta}}`` [newey_west1987](@cite), and propagates it through the ridge-projection operator:

```math
\widehat{\mathrm{Var}}(\hat{\theta}) = P \, \hat{\Sigma}_{\hat{\beta}} \, P', \qquad
P = (B' W B + \lambda R)^{-1} B' W, \qquad
\widehat{\mathrm{Var}}(\hat{\beta}_{\text{smooth}}) = B \, \widehat{\mathrm{Var}}(\hat{\theta}) \, B'
```

where:
- ``P \in \mathbb{R}^{K \times (H+1)}`` maps unrestricted horizon estimates onto penalized spline coefficients ``\hat{\theta}``,
- diagonal entries of ``B \, \widehat{\mathrm{Var}}(\hat{\theta}) \, B'`` supply the smoothed standard errors stored in `irf_se`.

### Error Diagnostics

- `SpecificationError`: thrown when `T_obs <= lags + horizon + 1`.
- `ArgumentError`: thrown when `degree < 0`, `n_knots < 0`, `lambda < 0`, `k_folds < 2`, or the number of B-spline basis functions exceeds `horizon + 1`.
- `DimensionMismatch`: thrown when `varnames` does not match `size(Y, 2)`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Linear Local Projections](@ref lp_standard), [State-Dependent Local Projections](@ref lp_state_dependent), [Instrumental Variable Local Projections](@ref lp_iv), [Structural Local Projections](@ref lp_structural), [Multivariate Time Series API](@ref api_multivariate).
