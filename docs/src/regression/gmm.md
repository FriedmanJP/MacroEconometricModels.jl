# [Generalized Method of Moments](@id gmm)

Generalized Method of Moments (GMM) estimates structural parameters directly from population orthogonality conditions without specifying a complete parametric likelihood. `MacroEconometricModels.jl` implements one-step (`:identity`), fixed-optimal (`:optimal`), two-step (`:two_step`), iterated (`:iterated`), and Continuously Updated (`:cue`) GMM in [`estimate_gmm`](@ref), together with Bartlett-HAC optimal weighting ([`optimal_weighting_matrix`](@ref)), bijective parameter bounds ([`ParameterTransform`](@ref)), Hansen overidentification testing ([`test_hansen_j`](@ref)), Andrews–Lu moment selection ([`andrews_lu_mmsc`](@ref)), and internal linear GMM helpers (`MacroEconometricModels.linear_gmm_solve`, `MacroEconometricModels.gmm_sandwich_vcov`).

## Syntax

```julia
# General-purpose linear and nonlinear GMM estimation
# weighting ∈ {:identity, :optimal, :two_step, :iterated, :cue}
m = estimate_gmm(moment_fn, theta0, data;
                 weighting=:two_step, max_iter=100, tol=default_abstol(T),
                 hac=true, bandwidth=0, bounds=nothing,
                 X=nothing, Z=nothing, endogenous=nothing)

# Weighting, objective evaluation, linear GMM algebra, and diagnostics
W_id  = identity_weighting(n_moments, Float64)
W_opt = optimal_weighting_matrix(moment_fn, theta, data; hac=true, bandwidth=0)
qval  = gmm_objective(moment_fn, theta, data, W_opt)
G_jac = MacroEconometricModels.numerical_gradient(f, x; step=1e-7)
jres  = test_hansen_j(m)
summ  = gmm_summary(m)
mmsc  = andrews_lu_mmsc(m.J_stat, m.n_moments, m.n_params, m.n_obs; hq_criterion=2.1)
beta  = MacroEconometricModels.linear_gmm_solve(S_ZX, S_Zy, W_opt)
V_sw  = MacroEconometricModels.gmm_sandwich_vcov(S_ZX, W_opt, D_e)

# Bijective parameter transformations for bounded optimization
pt  = ParameterTransform(lower, upper)
phi = to_unconstrained(pt, theta)
th  = to_constrained(pt, phi)
J   = transform_jacobian(pt, phi)
lj  = log_jacobian(pt, phi)
```

## Quick Start

```@setup gmm_est
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(20260512)

iv = dgp_gmm(rng; kind=:iv, beta=[1.0, 0.5], N=400, hetero=true, overid_k=2, pi1=1.0)
iv_moments(theta, d) = d.Z .* (d.y .- d.X * theta)
```

Estimate an overidentified heteroskedastic instrumental-variables model by two-step efficient GMM ([`estimate_gmm`](@ref)), passing `X` and `Z` to record the excluded-instrument partial first-stage ``F`` diagnostic, and test overidentifying restrictions with [`test_hansen_j`](@ref):

```@example gmm_est
m_2s = estimate_gmm(iv_moments, [0.0, 0.0], iv;
                    weighting=:two_step, hac=false, X=iv.X, Z=iv.Z)
report(m_2s)
report(test_hansen_j(m_2s))
```

## Model Specification

Given ``q \ge k`` population moment conditions ``\mathbb{E}[g(w_t, \theta_0)] = 0`` for structural parameter vector ``\theta \in \Theta \subseteq \mathbb{R}^k``, the GMM estimator minimizes the quadratic form of the sample moment average ``\bar{g}_n(\theta)`` under symmetric positive-definite weighting matrix ``W`` ([hansen1982](@cite); [hansen_singleton1982](@cite)):

```math
\hat{\theta}_{\mathrm{GMM}} = \arg\min_{\theta \in \Theta}\; \bar{g}_n(\theta)'\, W\, \bar{g}_n(\theta),
\qquad
\bar{g}_n(\theta) = \frac{1}{n}\sum_{t=1}^{n} g(w_t, \theta)
```

where:
- ``\theta \in \Theta \subseteq \mathbb{R}^k`` is the parameter vector of length `n_params`.
- ``g(w_t, \theta) \in \mathbb{R}^q`` is row ``t`` of the ``n \times q`` moment contribution matrix returned by `moment_fn(theta, data)`.
- ``W \in \mathbb{R}^{q \times q}`` is the weighting matrix: ``I_q`` for `:identity`, ``\hat{\Omega}(\hat{\theta}_1)^{-1}`` for `:two_step`, iterated to a fixed point for `:iterated`, or jointly optimized ``\hat{\Omega}(\theta)^{-1}`` for Continuously Updated GMM (`:cue`).

Global identification requires the order condition ``q \ge k``, full column rank of the population moment Jacobian ``D_0 = \mathbb{E}[\partial g(w_t, \theta_0)/\partial \theta']``, and uniqueness of ``\theta_0`` solving ``\mathbb{E}[g(w_t, \theta)] = 0``.

## Empirical Usage

### Weighting Schemes

Compare one-step identity (`:identity`), iterated (`:iterated`), and Continuously Updated (`:cue`) GMM against two-step GMM on the heteroskedastic overidentified IV system (`dgp_gmm`; true ``\beta = (1.0, 0.5)``):

```@example gmm_est
m_id  = estimate_gmm(iv_moments, [0.0, 0.0], iv; weighting=:identity, hac=false)
m_it  = estimate_gmm(iv_moments, [0.0, 0.0], iv; weighting=:iterated, hac=false)
m_cue = estimate_gmm(iv_moments, [0.0, 0.0], iv; weighting=:cue, hac=false)
report(m_it)
report(m_cue)
```

Under conditional heteroskedasticity, `:two_step`, `:iterated`, and `:cue` exploit the inverse moment covariance ``\hat{\Omega}^{-1}`` to tighten standard errors relative to `:identity`, while `:cue` offers lower finite-sample bias under many or weak instruments (Hansen, Heaton, and Yaron 1996). Calling `plot_result(m_2s)` visualizes sample moment discrepancies alongside the Hansen ``J`` summary:

![GMM sample moment discrepancies and Hansen J overidentification test summary](../assets/plots/gmm_moment_fit.svg)
![GMM sample moment discrepancies and Hansen J overidentification test summary (dark)](../assets/plots/gmm_moment_fit_dark.svg)

### Nonlinear Consumption Euler Equation

A canonical macroeconomic application of nonlinear GMM with HAC weighting and domain constraints is the constant relative risk aversion (CRRA) consumption Euler equation ([hansen_singleton1982](@cite)): ``\mathbb{E}_t[\beta (C_{t+1}/C_t)^{-\gamma} R_{t+1} - 1 \mid \mathcal{I}_t] = 0``. Using [`ParameterTransform`](@ref) to enforce ``\beta \in (0.85, 0.999)`` and ``\gamma \in (0.2, 8.0)``, estimate ``(\beta, \gamma)`` from a calibrated asset-pricing Euler panel with lagged consumption-growth and return instruments:

```@example gmm_est
T_eu = 320
beta_true, gamma_true = 0.97, 2.0
dc = zeros(T_eu + 2)
dc[1] = 0.005
for t in 2:(T_eu + 2)
    dc[t] = 0.005 + 0.55 * (dc[t - 1] - 0.005) + 0.018 * randn(rng)
end
rf_shock = 0.015 .* randn(rng, T_eu + 2)
# Gross return calibrated to satisfy E_t[beta * exp(-gamma * dc_{t+1}) * R_{t+1}] = 1
g_c = exp.(dc)
R_gross = (1.0 / beta_true) .* (g_c .^ gamma_true) .* exp.(rf_shock .- 0.5 * 0.015^2)
eu_data = (
    gc_lead = g_c[3:end],
    R_lead  = R_gross[3:end],
    Z       = hcat(ones(T_eu), g_c[2:(end - 1)], R_gross[2:(end - 1)], g_c[1:(end - 2)]),
)
function euler_moments(theta, d)
    b, gam = theta
    u = b .* (d.gc_lead .^ (-gam)) .* d.R_lead .- 1.0
    return d.Z .* u
end

pt_eu = ParameterTransform([0.85, 0.2], [0.999, 8.0])
m_euler = estimate_gmm(euler_moments, [0.95, 1.5], eu_data;
                       weighting=:two_step, hac=true, bounds=pt_eu, max_iter=200)
report(m_euler)
report(test_hansen_j(m_euler))
```

Optimizing in unconstrained ``\phi``-space keeps every L-BFGS trial point inside ``(0.85, 0.999) \times (0.2, 8.0)``, and `estimate_gmm` automatically maps the covariance back to structural ``\theta``-space via the delta-method Jacobian [`transform_jacobian`](@ref).

### Linear Moment Solvers

For pre-aggregated linear IV cross-products ``S_{ZX} = Z'X`` and ``S_{Zy} = Z'y``, [`optimal_weighting_matrix`](@ref), `MacroEconometricModels.linear_gmm_solve`, `MacroEconometricModels.gmm_sandwich_vcov`, and [`gmm_objective`](@ref) expose the underlying linear GMM building blocks directly, while [`andrews_lu_mmsc`](@ref) compares competing overidentified instrument sets ([andrews_lu2001](@cite)):

```@example gmm_est
# Compare full 4-instrument specification against a 3-instrument subset via MMSC
iv_sub = (y=iv.y, X=iv.X, Z=iv.Z[:, 1:3])
m_sub = estimate_gmm(iv_moments, [0.0, 0.0], iv_sub; weighting=:two_step, hac=false)
mmsc_full = andrews_lu_mmsc(m_2s.J_stat, m_2s.n_moments, m_2s.n_params, m_2s.n_obs)
mmsc_sub  = andrews_lu_mmsc(m_sub.J_stat, m_sub.n_moments, m_sub.n_params, m_sub.n_obs)

# Verify closed-form linear GMM solve and sandwich variance against two-step estimate
W_opt = optimal_weighting_matrix(iv_moments, coef(m_id), iv; hac=false)
S_ZX = iv.Z' * iv.X ./ size(iv.X, 1)
S_Zy = iv.Z' * iv.y ./ size(iv.X, 1)
beta_lin = MacroEconometricModels.linear_gmm_solve(S_ZX, S_Zy, W_opt)
G_res = iv_moments(beta_lin, iv)
D_e = (G_res' * G_res) ./ size(iv.X, 1)
V_lin = MacroEconometricModels.gmm_sandwich_vcov(S_ZX, W_opt, D_e) ./ size(iv.X, 1)
q_val = gmm_objective(iv_moments, beta_lin, iv, W_opt)

m_best = mmsc_full.bic <= mmsc_sub.bic ? m_2s : m_sub
report(m_best)
```

Lower MMSC-BIC selects the full valid instrument set (`m_2s`), and `beta_lin` with `V_lin` reproduces the closed-form two-step efficient linear GMM point estimates and sandwich covariance.

## Options

### `estimate_gmm` Keywords

| Keyword | Type | Default | Description |
|:--------|:-----|:--------|:------------|
| `weighting` | `Symbol` | `:two_step` | Weighting scheme: `:identity`, `:optimal`, `:two_step`, `:iterated`, or `:cue`. |
| `max_iter` | `Int` | `100` | Maximum optimizer iterations (and outer weighting updates for `:iterated`). |
| `tol` | `Real` | `default_abstol(T)` | Convergence tolerance on objective and parameter changes. |
| `hac` | `Bool` | `true` | Estimate moment long-run covariance via Bartlett-HAC (`false` uses sample covariance). |
| `bandwidth` | `Int` | `0` | HAC truncation lag (`0` selects Andrews automatic bandwidth). |
| `bounds` | `Union{Nothing,ParameterTransform}` | `nothing` | Optional bijective parameter bounds (`nothing` optimizes unconstrained). |
| `X` | `Union{Nothing,AbstractMatrix}` | `nothing` | Optional regressor matrix (``n \times k``) for IV first-stage partial ``F`` diagnostic. |
| `Z` | `Union{Nothing,AbstractMatrix}` | `nothing` | Optional instrument matrix (``n \times m``) paired with `X` for first-stage partial ``F``. |
| `endogenous` | `Union{Nothing,AbstractVector{Int}}` | `nothing` | Endogenous column indices of `X` (`nothing` checks all non-constant columns). |

### Supporting Utility Keywords

| Keyword | Type | Default | Description |
|:--------|:-----|:--------|:------------|
| `hac` | `Bool` | `true` | Bartlett-HAC toggle in `optimal_weighting_matrix`. |
| `bandwidth` | `Int` | `0` | HAC lag truncation in `optimal_weighting_matrix` (`0` = automatic). |
| `step` | `AbstractFloat` | `1e-7` | Central finite-difference step size in `numerical_gradient`. |
| `hq_criterion` | `Real` | `2.1` | Penalty constant ``Q`` for MMSC-HQIC in `andrews_lu_mmsc`. |

## Stored Results

`GMMModel{T}` subtypes `AbstractGMMModel`, implements `StatsAPI` (`coef`, `vcov`, `stderror`, `confint`, `nobs`, `dof`, `islinear`) with default 90% normal confidence intervals (`DEFAULT_CI_MICRO`), and supports `report`, `plot_result`, `test_hansen_j`, and `gmm_summary`.

| Struct | Key Fields | Description |
|:-------|:-----------|:------------|
| `GMMModel{T}` | `theta`, `vcov`, `n_moments`, `n_params`, `n_obs`, `W`, `g_bar` | Estimates, asymptotic covariance, dimensions, final weighting matrix, and sample moments. |
| `GMMModel{T}` | `weighting`, `J_stat`, `J_pvalue`, `converged`, `iterations`, `first_stage_F` | Weighting config (`GMMWeighting{T}`), Hansen ``J`` test, convergence status, and IV partial ``F``. |
| `HansenJTestResult{T}` | `statistic`, `pvalue`, `df`, `reject_05`, `message` | Overidentification statistic, ``\chi^2`` p-value, degrees of freedom ``q - k``, and diagnostic note. |
| `GMMWeighting{T}` | `method`, `max_iter`, `tol` | Weighting scheme specification stored inside `GMMModel.weighting`. |
| `ParameterTransform{T}` | `lower`, `upper` | Elementwise open-interval bounds for `to_unconstrained`, `to_constrained`, `transform_jacobian`, and `log_jacobian`. |

## Methodology

### Asymptotic Covariance

Let ``D = \partial \bar{g}_n(\hat{\theta}) / \partial \theta' \in \mathbb{R}^{q \times k}`` be the central-difference Jacobian (`MacroEconometricModels.numerical_gradient`) and ``\hat{\Omega}`` the demeaned moment covariance estimated with Bartlett weights ([newey_west1987](@cite)) and Andrews automatic lag selection ([andrews1991](@cite); [newey_west1994](@cite)) when `hac=true`. The asymptotic sandwich covariance and Hansen ``J`` statistic are ([hansen1982](@cite)):

```math
\hat{V}_{\mathrm{GMM}} = \frac{1}{n}(D' W D)^{-1}\, D' W \hat{\Omega} W D\, (D' W D)^{-1},
\qquad
J = n\,\bar{g}_n(\hat{\theta})'\, \hat{\Omega}^{-1}\, \bar{g}_n(\hat{\theta}) \;\xrightarrow{d}\; \chi^2_{q - k}
```

where:
- ``D`` is the ``q \times k`` moment Jacobian evaluated at ``\hat{\theta}``.
- ``W`` is the final weighting matrix; under efficient weighting ``W = \hat{\Omega}^{-1}``, the sandwich simplifies to ``n^{-1}(D' \hat{\Omega}^{-1} D)^{-1}``.
- ``J`` tests ``H_0: \mathbb{E}[g(w_t, \theta_0)] = 0`` with ``q - k`` overidentifying degrees of freedom; under `weighting=:identity`, `J_pvalue` is recorded as `NaN` because ``n \bar{g}_n'\bar{g}_n`` is not ``\chi^2_{q-k}``.
- General nonlinear `estimate_gmm` uses the standard asymptotic sandwich covariance above; Windmeijer (2005) finite-sample two-step variance correction is implemented specifically for linear dynamic panel GMM ([Dynamic Panel GMM](@ref dynamic_panel_gmm)) and [Dynamic Panel VAR](@ref panel_var) (`estimate_pvar`).

### Continuous Updating

Under `weighting=:cue`, `estimate_gmm` warm-starts from one-step identity GMM (preventing divergence on flat ``\|\theta\| \to \infty`` tails) and minimizes ``\bar{g}_n(\theta)' \hat{\Omega}(\theta)^{-1} \bar{g}_n(\theta)`` via L-BFGS with Nelder–Mead fallback, fixing the automatic HAC lag within each smooth optimization pass and iterating until bandwidth stability. To rank competing moment specifications, [`andrews_lu_mmsc`](@ref) evaluates ``\mathrm{MMSC}_{\mathrm{BIC}} = J - (q - k)\log n``, ``\mathrm{MMSC}_{\mathrm{AIC}} = J - 2(q - k)``, and ``\mathrm{MMSC}_{\mathrm{HQIC}} = J - Q(q - k)\log\log n`` ([andrews_lu2001](@cite)).

### Bijective Parameter Bounds

`ParameterTransform(lower, upper)` maps each coordinate ``\theta_j \in (a_j, b_j)`` smoothly to ``\phi_j \in \mathbb{R}`` using identity on ``(-\infty, \infty)``, shifted exponential ``a_j + e^{\phi_j}`` on ``(a_j, \infty)``, reflected exponential ``b_j - e^{\phi_j}`` on ``(-\infty, b_j)``, and scaled logistic ``a_j + (b_j - a_j)/(1 + e^{-\phi_j})`` on ``(a_j, b_j)``. Covariance propagates via ``V_\theta = J_\phi V_\phi J_\phi'`` where ``J_\phi = \text{transform\_jacobian}(pt, \hat{\phi})``.

### Error Diagnostics

- `IdentificationError`: thrown when the order condition fails (`n_moments < n_params`).
- `DimensionMismatch`: thrown by `ParameterTransform` when `length(lower) != length(upper)`, or by `GMMModel` on mismatched vector/matrix dimensions.
- `ArgumentError`: thrown for unrecognized `weighting` tokens, non-positive `max_iter` or `tol`, invalid bounds (`lower[i] >= upper[i]`), or misaligned `X`/`Z` row counts.
- Diagnostic warnings: emitted when `first_stage_F < 10` ([staiger_stock1997](@cite)) or when optimization hits `max_iter` without convergence.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Simulated Method of Moments](@ref smm), [Instrumental Variables Regression](@ref instrumental_variables), [Dynamic Panel GMM](@ref dynamic_panel_gmm), [Panel Instrumental Variables](@ref panel_iv), [Regression Econometrics API](@ref api_regression), [API Reference](@ref api_page).
