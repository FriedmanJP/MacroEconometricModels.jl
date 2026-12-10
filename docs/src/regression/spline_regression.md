# [Spline Series Regression](@id spline_regression)

Spline series regression approximates an unknown smooth conditional mean function ``m(x)`` globally by expanding the covariate into a low-dimensional basis of clamped piecewise polynomials (B-splines) and estimating the basis coefficients by ordinary least squares or ridge regularization. `MacroEconometricModels.jl` provides clamped Cox–de Boor B-spline construction via [`bspline_basis`](@ref), composing directly with [`estimate_reg`](@ref) for heteroskedasticity-robust inference and [`estimate_ridge`](@ref) for penalized series smoothing.

## Syntax

```julia
# Clamped Cox–de Boor B-spline basis on integer grid or discrete covariate points
bs = bspline_basis(horizons, degree, n_interior_knots; T=Float64)

# Series OLS and ridge-penalized spline regression
m_ols   = estimate_reg(y, bs.basis_matrix; cov_type=:hc1)
m_ridge = estimate_ridge(y, bs.basis_matrix[:, 2:end])
```

## Quick Start

```@setup spline_np
using MacroEconometricModels, DataFrames, LinearAlgebra, Random, Statistics
rng = Xoshiro(20260517)

mroz = load_example(:mroz)
df_mroz = DataFrame(mroz.data, mroz.varnames)
df_work = filter(r -> !isnan(r.lwage), df_mroz)
exper_int = round.(Int, df_work.exper)
lwage = df_work.lwage
```

Construct a cubic clamped B-spline basis (`degree=3`, `n_interior_knots=3`, yielding ``K = 7`` basis functions) over integer years of labor-market experience in the Mroz (1987) dataset ([mroz1987](@cite)) and inspect the basis summary and unpenalized series regression:

```@example spline_np
bs_exp = bspline_basis(exper_int, 3, 3)
report(bs_exp)
m_sp = estimate_reg(lwage, bs_exp.basis_matrix; cov_type=:hc1,
                    varnames=["B$j" for j in 1:size(bs_exp.basis_matrix, 2)])
report(m_sp)
```

## Model Specification

Given a discrete or gridded domain ``x_i \in [x_{\min}, x_{\max}]`` and a clamped knot vector ``t_1 \le t_2 \le \dots \le t_{K + p + 1}`` with boundary multiplicity ``p + 1`` and ``m`` equally spaced interior knots, spline series regression approximates ``m(x)`` in the ``K = m + p + 1``-dimensional span of degree-``p`` B-spline basis functions ([barnichon_brownlees2019](@cite); [cameron_trivedi2005](@cite)):

```math
y_i = \sum_{j=1}^{K} \theta_j B_{j,p}(x_i) + w_i'\gamma + \varepsilon_i,
\qquad
\sum_{j=1}^{K} B_{j,p}(x) = 1 \quad \forall\, x \in [x_{\min}, x_{\max}]
```

where:
- ``B_{j,p}(x_i)`` is the ``j``-th clamped degree-``p`` B-spline evaluated at ``x_i`` via Cox–de Boor recursion (stored in `bs.basis_matrix[i, j]`).
- ``\theta = (\theta_1, \dots, \theta_K)'`` is the vector of spline basis coefficients; because the basis forms a partition of unity (``\sum_j B_{j,p}(x_i) = 1``), no separate intercept column is appended when all ``K`` columns enter an OLS design.
- ``w_i`` collects optional parametric control variables for partially linear additive models ``y_i = m(x_i) + w_i'\gamma + \varepsilon_i``.
- ``\varepsilon_i`` is an idiosyncratic error with ``\mathbb{E}[\varepsilon_i \mid x_i, w_i] = 0``.

## Empirical Usage

### Partially Linear Wage Profile

Because the clamped B-spline basis already spans the constant vector, concatenating `bs_exp.basis_matrix` directly with linear covariates (`educ`, `city`) fits a partially linear wage equation combining a flexible nonlinear experience profile with parametric schooling returns ([mroz1987](@cite)):

```@example spline_np
X_pl = hcat(bs_exp.basis_matrix, df_work.educ, df_work.city)
vn_pl = vcat(["B$j" for j in 1:size(bs_exp.basis_matrix, 2)], ["educ", "city"])
m_pl = estimate_reg(lwage, X_pl; cov_type=:hc1, varnames=vn_pl)
report(m_pl)
```

Heteroskedasticity-robust (`:hc1`) standard errors provide asymptotically valid inference on both the parametric schooling slope and linear combinations of the B-spline curve ``\hat{m}(x_0) = b(x_0)'\hat{\theta}``.

### Ridge-Penalized Spline Series

With many interior knots, unpenalized series OLS can overfit local noise on short horizon grids. Composing a higher-knot cubic B-spline basis (`n_interior_knots=6`, ``K = 10``) with cross-validated ridge regularization ([`estimate_ridge`](@ref); [hoerl_kennard1970](@cite)) shrinks excess basis curvature automatically:

```@example spline_np
grid_h = collect(0:36)
m_true = sin.(grid_h ./ 6.0) .+ 0.25 .* cos.(grid_h ./ 3.0)
y_hor  = m_true .+ 0.15 .* randn(rng, length(grid_h))

bs_hor = bspline_basis(grid_h, 3, 6)
m_hor_ols = estimate_reg(y_hor, bs_hor.basis_matrix; cov_type=:hc1,
                         varnames=["B$j" for j in 1:size(bs_hor.basis_matrix, 2)])
m_hor_ridge = estimate_ridge(y_hor, bs_hor.basis_matrix[:, 2:end];
                             select=:cv, cv=:kfold, nfolds=5, rng=rng,
                             varnames=["B$j" for j in 2:size(bs_hor.basis_matrix, 2)])
report(m_hor_ols)
report(m_hor_ridge)
```

### Generalized Roughness-Penalized Splines

In penalized smoothing splines (P-splines and smooth local projections; [barnichon_brownlees2019](@cite)), a second-difference penalty matrix ``R = D_2' D_2`` penalizes discrete curvature across adjacent B-spline coefficients, yielding closed-form penalized least squares ``\hat{\theta}(\lambda) = (B'B + \lambda R)^{-1} B' y`` for any smoothing parameter ``\lambda \ge 0``:

```@example spline_np
B_mat = bs_hor.basis_matrix
K_b = size(B_mat, 2)
D2 = diff(diff(Matrix{Float64}(I, K_b, K_b); dims=1); dims=1)
R_pen = D2' * D2
lambda_smooth = 2.0
theta_pen = (B_mat' * B_mat + lambda_smooth .* R_pen) \ (B_mat' * y_hor)
# Compare against a parsimonious 3-interior-knot spline basis on the same horizon grid
bs_pars = bspline_basis(grid_h, 3, 3)
m_pars = estimate_reg(y_hor, bs_pars.basis_matrix; cov_type=:hc1,
                      varnames=["B$j" for j in 1:size(bs_pars.basis_matrix, 2)])
report(m_pars)
```

## Options

### Basis Construction Arguments

| Parameter | Type | Default | Description |
|:----------|:-----|:--------|:------------|
| `horizons` | `AbstractVector{Int}` | required | Integer domain or horizon coordinates at which the basis is evaluated. |
| `degree` | `Int` | required | Polynomial degree ``p \ge 0`` (`3` yields cubic B-splines). |
| `n_interior_knots` | `Int` | required | Number of evenly spaced interior knots ``m \ge 0`` between `minimum(horizons)` and `maximum(horizons)`. |
| `T` | `Type{<:AbstractFloat}` | `Float64` | Floating-point element type for `knots` and `basis_matrix`. |

### Composed Estimator Keywords

| Keyword | Type | Default | Description |
|:--------|:-----|:--------|:------------|
| `cov_type` | `Symbol` | `:hc1` | Covariance estimator in `estimate_reg` (`:ols`, `:hc0`–`:hc3`, `:cluster`, `:conley`). |
| `select` | `Symbol` | `:cv` | Penalty selection criterion in `estimate_ridge` (`:cv`, `:aic`, `:bic`, or `:ebic`). |
| `cv` | `Symbol` | `:kfold` | Cross-validation scheme in `estimate_ridge` (`:kfold` or `:timeseries`). |
| `nfolds` | `Int` | `10` | Cross-validation folds when `select=:cv` in `estimate_ridge`. |

## Stored Results

`BSplineBasis{T}` supports `report` and exposes the design matrix `basis_matrix` directly to `estimate_reg`, `estimate_ridge`, and smooth local projections.

| Struct | Key Fields | Description |
|:-------|:-----------|:------------|
| `BSplineBasis{T}` | `degree`, `n_interior_knots`, `knots`, `basis_matrix`, `horizons` | Spline degree, interior knot count, clamped knot vector, ``n \times K`` basis matrix, and evaluation coordinates. |
| `RegModel{T}` | `beta`, `vcov_mat`, `fitted`, `residuals`, `r2`, `adj_r2` | Unpenalized spline series estimates, heteroskedasticity-robust covariance, and fit diagnostics. |
| `PenalizedRegModel{T}` | `beta`, `beta0`, `lambda`, `fitted`, `residuals`, `df_star` | Ridge-penalized spline coefficients, unpenalized intercept, selected penalty ``\hat{\lambda}``, and effective degrees of freedom. |

## Methodology

### Cox–de Boor Recursion

Given clamped knots ``t_1 = \dots = t_{p+1} = x_{\min} < t_{p+2} < \dots < t_{K} < t_{K+1} = \dots = t_{K+p+1} = x_{\max}``, [`bspline_basis`](@ref) evaluates each basis function recursively from piecewise-constant indicators ([barnichon_brownlees2019](@cite)):

```math
B_{j,p}(x) = \frac{x - t_j}{t_{j+p} - t_j}\, B_{j,p-1}(x)
+ \frac{t_{j+p+1} - x}{t_{j+p+1} - t_{j+1}}\, B_{j+1,p-1}(x),
\qquad
R = \int_{x_{\min}}^{x_{\max}} B''(x)' B''(x)\,dx
```

where:
- ``B_{j,0}(x) = \mathbf{1}\{t_j \le x < t_{j+1}\}`` with right-endpoint closure at ``x = x_{\max}``, and ``0/0`` terms arising from repeated boundary knots are defined as ``0``.
- ``K = m + p + 1`` is the total number of basis functions (`n_interior_knots + degree + 1`), each supported locally on at most ``p + 1`` consecutive knot intervals.
- ``R = D_2' D_2`` is the ``K \times K`` discrete second-difference roughness penalty matrix penalizing curvature across adjacent spline coefficients (approximating ``\int B''(x)' B''(x)\,dx`` on uniform knot grids).

### Series Asymptotics

When ``K \to \infty`` slowly with ``n`` (``K / n \to 0``), unpenalized B-spline series regression achieves the Stone minimax nonparametric convergence rate while preserving standard heteroskedasticity-robust sandwich inference for linear functionals of ``m(x)``. Under ridge or roughness penalization ``\lambda > 0``, effective degrees of freedom ``\operatorname{tr}(B(B'B + \lambda R)^{-1}B')`` decrease smoothly toward the polynomial null space (degree ``\le 1`` for second-derivative penalties).

### Error Diagnostics

- `ArgumentError`: thrown by `bspline_basis` if `degree < 0` or `n_interior_knots < 0`; or by `estimate_reg` when `n <= K` (more basis columns than observations) or when an explicit intercept is added alongside all ``K`` partition-of-unity columns under `collinearity=:error`.
- `DimensionMismatch`: thrown by `BSplineBasis` if `size(basis_matrix, 2) != n_interior_knots + degree + 1` or `size(basis_matrix, 1) != length(horizons)`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Local Polynomial Regression](@ref local_polynomial_regression), [Kernel Density Estimation](@ref kernel_density), [Covariate-Adjusted Binscatter](@ref binscatter), [Linear OLS and WLS Regression](@ref ols_wls), [Penalized Regression](@ref penalized_regression), [Regression Econometrics API](@ref api_regression), [API Reference](@ref api_page).
