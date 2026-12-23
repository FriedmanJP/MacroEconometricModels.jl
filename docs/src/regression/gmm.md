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

Estimate an overidentified Mincer log-wage instrumental-variables model on the 428 working women in [mroz1987](@citet) (`educ` instrumented by `motheduc`, `fatheduc`, and `huseduc`; first-stage ``F > 100``) via two-step efficient GMM ([`estimate_gmm`](@ref)), and test the two overidentifying restrictions with [`test_hansen_j`](@ref):

```@example gmm_est
using MacroEconometricModels
mroz_all = load_example(:mroz)
mroz_w = keeprows(mroz_all, mroz_all[:, "inlf"] .== 1.0)
n_m = mroz_w.N_obs
y_m = mroz_w[:, "lwage"]
ex_m = mroz_w[:, "exper"]
ex2_m = mroz_w[:, "expersq"] ./ 100.0
X_m = hcat(ones(n_m), mroz_w[:, "educ"], ex_m, ex2_m)
Z_m = hcat(ones(n_m), ex_m, ex2_m,
           mroz_w[:, "motheduc"], mroz_w[:, "fatheduc"], mroz_w[:, "huseduc"])
iv_data = (y=y_m, X=X_m, Z=Z_m)
iv_moments(theta, d) = d.Z .* (d.y .- d.X * theta)
theta0_iv = zeros(size(X_m, 2))

m_2s = estimate_gmm(iv_moments, theta0_iv, iv_data;
                    weighting=:two_step, hac=false,
                    X=X_m, Z=Z_m, endogenous=[2])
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

Compare one-step identity (`:identity`), iterated (`:iterated`), and Continuously Updated (`:cue`) GMM against two-step GMM on the overidentified Mroz [mroz1987](@cite) wage equation:

```@example gmm_est
m_id  = estimate_gmm(iv_moments, theta0_iv, iv_data; weighting=:identity, hac=false)
m_it  = estimate_gmm(iv_moments, theta0_iv, iv_data; weighting=:iterated, hac=false, tol=1e-6)
m_cue = estimate_gmm(iv_moments, theta0_iv, iv_data; weighting=:cue, hac=false)
fig = plot_result(m_2s)
report(m_id)
report(m_it)
report(m_cue)
```

Under conditional heteroskedasticity, `:two_step`, `:iterated`, and `:cue` exploit the inverse moment covariance ``\hat{\Omega}^{-1}`` to tighten standard errors relative to `:identity`, while `:cue` offers lower finite-sample bias under many or weak instruments (Hansen, Heaton, and Yaron 1996). Across all three efficient estimators, the estimated return to schooling hovers near ``8\%`` per year and Hansen's ``J`` test fails to reject the overidentifying restrictions. Calling `plot_result(m_2s)` visualizes sample moment discrepancies alongside the Hansen ``J`` summary:

![GMM sample moment discrepancies and Hansen J overidentification test summary](../assets/plots/gmm_moment_fit.svg)
![GMM sample moment discrepancies and Hansen J overidentification test summary (dark)](../assets/plots/gmm_moment_fit_dark.svg)

### Nonlinear Consumption Euler Equation

A canonical macroeconomic application of nonlinear GMM with Bartlett-HAC weighting and domain constraints is the constant relative risk aversion (CRRA) consumption Euler equation ([hansen_singleton1982](@cite)): ``\mathbb{E}_t[\beta (C_{t+1}/C_t)^{-\gamma} R_{t+1} - 1 \mid \mathcal{I}_t] = 0``. Using quarterly US data from FRED-QD over ``1959\text{Q}1``–``2019\text{Q}4`` (`load_example(:fred_qd)`; [mccracken_ng2020](@cite)), pair real personal consumption expenditure growth (`PCECC96`) with the ex-post real 10-year Treasury gross quarterly return deflated by `PCECTPI`, enforcing ``\beta \in (0.85, 1.08)`` and ``\gamma \in (0.2, 10.0)`` via [`ParameterTransform`](@ref):

```@example gmm_est
fqd = load_example(:fred_qd)
pce = fqd[1:244, "PCECC96"]
pced = fqd[1:244, "PCECTPI"]
gs10 = fqd[1:244, "GS10"]
gc = pce[2:end] ./ pce[1:(end - 1)]
R_real = (1.0 .+ gs10[1:(end - 1)] ./ 400.0) ./ (pced[2:end] ./ pced[1:(end - 1)])

eu_data = (
    gc_lead = gc[3:end],
    R_lead  = R_real[3:end],
    Z       = hcat(ones(length(gc) - 2), gc[2:(end - 1)], R_real[2:(end - 1)], gc[1:(end - 2)]),
)
function euler_moments(theta, d)
    b, gam = theta
    u = b .* (d.gc_lead .^ (-gam)) .* d.R_lead .- 1.0
    return d.Z .* u
end

pt_eu = ParameterTransform([0.85, 0.2], [1.08, 10.0])
m_euler = estimate_gmm(euler_moments, [0.99, 1.5], eu_data;
                       weighting=:two_step, hac=true, bounds=pt_eu, max_iter=200)
report(m_euler)
report(test_hansen_j(m_euler))
```

Optimizing in unconstrained ``\phi``-space keeps every L-BFGS trial point strictly inside the open box, and `estimate_gmm` maps the covariance back to structural ``\theta``-space via [`transform_jacobian`](@ref). Because postwar real safe yields average well below real consumption growth, the point estimate of ``\beta`` sits slightly above unity—reflecting the classic risk-free-rate puzzle [weil1989](@cite)—and Hansen's ``J`` test flags tension in the single-asset CRRA specification as documented by [hansen_singleton1982](@citet).

### Linear Moment Solvers

For pre-aggregated linear IV cross-products ``S_{ZX} = Z'X`` and ``S_{Zy} = Z'y``, [`optimal_weighting_matrix`](@ref), `MacroEconometricModels.linear_gmm_solve`, `MacroEconometricModels.gmm_sandwich_vcov`, and [`gmm_objective`](@ref) expose the underlying linear GMM building blocks directly, while [`andrews_lu_mmsc`](@ref) compares competing overidentified instrument sets ([andrews_lu2001](@cite)):

```@example gmm_est
# Compare 3-excluded-IV specification against parental-education 2-excluded-IV subset
iv_sub = (y=iv_data.y, X=iv_data.X, Z=iv_data.Z[:, 1:5])
m_sub = estimate_gmm(iv_moments, theta0_iv, iv_sub;
                     weighting=:two_step, hac=false,
                     X=X_m, Z=iv_sub.Z, endogenous=[2])
mmsc_full = andrews_lu_mmsc(m_2s.J_stat, m_2s.n_moments, m_2s.n_params, m_2s.n_obs)
mmsc_sub  = andrews_lu_mmsc(m_sub.J_stat, m_sub.n_moments, m_sub.n_params, m_sub.n_obs)

# Verify closed-form linear GMM solve and sandwich variance against two-step estimate
W_opt = optimal_weighting_matrix(iv_moments, coef(m_id), iv_data; hac=false)
S_ZX = iv_data.Z' * iv_data.X ./ n_m
S_Zy = iv_data.Z' * iv_data.y ./ n_m
beta_lin = MacroEconometricModels.linear_gmm_solve(S_ZX, S_Zy, W_opt)
G_res = iv_moments(beta_lin, iv_data)
D_e = (G_res' * G_res) ./ n_m
V_lin = MacroEconometricModels.gmm_sandwich_vcov(S_ZX, W_opt, D_e) ./ n_m
q_val = gmm_objective(iv_moments, beta_lin, iv_data, W_opt)

m_best = mmsc_full.bic <= mmsc_sub.bic ? m_2s : m_sub
report(m_best)
```

MMSC-BIC favors the full 6-moment specification (`m_2s`) adding `huseduc`, and `beta_lin` with `V_lin` reproduces the closed-form two-step efficient linear GMM point estimates and sandwich covariance.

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
- General nonlinear `estimate_gmm` uses the standard asymptotic sandwich covariance above; [windmeijer2005](@citet) finite-sample two-step variance correction is implemented specifically for linear dynamic panel GMM ([Dynamic Panel GMM](@ref dynamic_panel_gmm)) and [Dynamic Panel VAR](@ref panel_var) (`estimate_pvar`).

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
