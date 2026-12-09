# [Generalized & Simulated Method of Moments](@id gmm_smm)

`MacroEconometricModels.jl` provides general-purpose Generalized Method of Moments ([`estimate_gmm`](@ref)) and Simulated Method of Moments ([`estimate_smm`](@ref)) estimators for linear and nonlinear economic models with optional heteroskedasticity and autocorrelation consistent (HAC) optimal weighting, bijective parameter bounds ([`ParameterTransform`](@ref)), Hansen overidentification testing ([`test_hansen_j`](@ref)), weak-instrument first-stage diagnostics, and Andrews–Lu moment selection ([`andrews_lu_mmsc`](@ref)). Both [`GMMModel`](@ref) and [`SMMModel`](@ref) inherit from [`AbstractGMMModel`](@ref) and share a uniform `StatsAPI`, `report`, `test_hansen_j`, and `plot_result` interface.

## Syntax

```julia
# 1. Generalized Method of Moments
m = estimate_gmm(moment_fn, theta0, data;
                 weighting=:two_step, max_iter=100, tol=1e-8,
                 hac=true, bandwidth=0, bounds=nothing,
                 X=nothing, Z=nothing, endogenous=nothing)
# weighting ∈ {:identity, :optimal, :two_step, :iterated, :cue}

# 2. Weighting, objective, linear GMM & overidentification diagnostics
W_id  = identity_weighting(n_moments, Float64)
W_opt = optimal_weighting_matrix(moment_fn, theta, data; hac=true, bandwidth=0)
qval  = gmm_objective(moment_fn, theta, data, W_opt)
G_jac = numerical_gradient(f, x; step=1e-7)
jres  = test_hansen_j(m)
summ  = gmm_summary(m)
mmsc  = andrews_lu_mmsc(m.J_stat, m.n_moments, m.n_params, m.n_obs; hq_criterion=2.1)
beta  = linear_gmm_solve(S_ZX, S_Zy, W_opt)
V_sw  = gmm_sandwich_vcov(S_ZX, W_opt, D_e)

# 3. Bijective parameter transforms for constrained optimization
pt  = ParameterTransform(lower, upper)
phi = to_unconstrained(pt, theta)
th  = to_constrained(pt, phi)
J   = transform_jacobian(pt, phi)
lj  = log_jacobian(pt, phi)

# 4. Simulated Method of Moments & autocovariance moments
smm = estimate_smm(simulator_fn, moments_fn, theta0, data;
                   sim_ratio=5, burn=100, weighting=:two_step,
                   contributions_fn=nothing, bounds=nothing,
                   hac=true, bandwidth=0, max_iter=1000, tol=nothing,
                   seed=nothing, rng=Random.default_rng())
mvec = autocovariance_moments(data; lags=1, standardize=false)
Hmat = autocovariance_moment_contributions(data; lags=1, standardize=false)
```

## Quick Start

```@setup gmm
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(2026)

iv = dgp_gmm(rng; kind=:iv, beta=[1.0, 0.5], N=400, hetero=true, overid_k=2, pi1=1.0)
iv_moments(theta, d) = d.Z .* (d.y .- d.X * theta)

function sim_ar1(theta, T_sim, burn; rng)
    rho, sigma = theta
    y = zeros(T_sim + burn)
    for t in 2:(T_sim + burn)
        y[t] = rho * y[t - 1] + sigma * randn(rng)
    end
    return reshape(y[(burn + 1):end], :, 1)
end

Y_ar1 = sim_ar1([0.75, 0.5], 300, 50; rng=rng)
```

Estimate an overidentified heteroskedastic instrumental-variables model by two-step efficient GMM ([`estimate_gmm`](@ref)), passing `X` and `Z` to record the Stock–Yogo first-stage partial ``F`` diagnostic:

```@example gmm
m_2s = estimate_gmm(iv_moments, [0.0, 0.0], iv;
                    weighting=:two_step, hac=false, X=iv.X, Z=iv.Z)
report(m_2s)
```

Test overidentifying restrictions directly with [`test_hansen_j`](@ref):

```@example gmm
report(test_hansen_j(m_2s))
```

Estimate an AR(1) process ``y_t = \rho y_{t-1} + \sigma \varepsilon_t`` by two-step bounded Simulated Method of Moments ([`estimate_smm`](@ref)) matching sample variance and two autocovariances with per-observation moment contributions for HAC optimal weighting:

```@example gmm
pt_ar1 = ParameterTransform([-0.99, 0.05], [0.99, 5.0])
m_smm = estimate_smm(
    sim_ar1,
    d -> autocovariance_moments(d; lags=2),
    [0.5, 0.8],
    Y_ar1;
    sim_ratio=5,
    burn=40,
    weighting=:two_step,
    contributions_fn=d -> autocovariance_moment_contributions(d; lags=2),
    bounds=pt_ar1,
    max_iter=300,
    rng=Xoshiro(77),
)
report(m_smm)
```

## Specification & Usage

### Generalized Method of Moments & Weighting Schemes

Given ``q \ge k`` population moment conditions ``\mathbb{E}[g(w_t, \theta_0)] = 0`` for parameter vector ``\theta \in \mathbb{R}^k``, [`estimate_gmm`](@ref) ([hansen1982](@cite), [hansen_singleton1982](@cite)) minimizes the quadratic distance of the sample moment average ``\bar{g}_n(\theta) = n^{-1}\sum_{t=1}^n g(w_t, \theta)`` under weighting matrix ``W \in \mathbb{R}^{q \times q}``:

```math
\hat{\theta}_{\mathrm{GMM}} = \arg\min_{\theta \in \Theta} \; \bar{g}_n(\theta)' W \bar{g}_n(\theta), \qquad \bar{g}_n(\theta) = \frac{1}{n} \sum_{t=1}^{n} g(w_t, \theta)
```

where:
- ``\theta \in \Theta \subseteq \mathbb{R}^k`` is the parameter vector of length `n_params`,
- ``g(w_t, \theta) \in \mathbb{R}^q`` is row ``t`` of the ``n \times q`` matrix returned by `moment_fn(theta, data)`,
- ``W \succeq 0`` is a ``q \times q`` symmetric positive-definite weighting matrix (`:identity`, `:optimal`, `:two_step`, `:iterated`, or parameter-dependent ``\hat{\Omega}(\theta)^{-1}`` under `:cue`).

Compare one-step (`:identity`), two-step (`:two_step`), iterated (`:iterated`), and Continuously Updated (`:cue`) GMM alongside Andrews–Lu moment selection criteria ([andrews_lu2001](@cite)):

```@example gmm
m_id  = estimate_gmm(iv_moments, [0.0, 0.0], iv; weighting=:identity, hac=false)
m_it  = estimate_gmm(iv_moments, [0.0, 0.0], iv; weighting=:iterated, hac=false)
m_cue = estimate_gmm(iv_moments, [0.0, 0.0], iv; weighting=:cue, hac=false)
mmsc  = andrews_lu_mmsc(m_2s.J_stat, m_2s.n_moments, m_2s.n_params, m_2s.n_obs)

(beta_id  = round.(coef(m_id); digits=3),
 beta_2s  = round.(coef(m_2s); digits=3),
 beta_it  = round.(coef(m_it); digits=3),
 beta_cue = round.(coef(m_cue); digits=3),
 se_id    = round.(stderror(m_id); digits=3),
 se_2s    = round.(stderror(m_2s); digits=3),
 mmsc_bic = round(mmsc.bic; digits=2))
```

Under heteroskedastic errors, two-step, iterated, and CUE GMM exploit the optimal inverse moment covariance while remaining centered near the true ``\beta = (1.0, 0.5)``, and [`andrews_lu_mmsc`](@ref) scores the overidentified specification via `mmsc_bic`. Notice that [`test_hansen_j`](@ref) returns `pvalue = NaN` under `weighting=:identity` because ``n \bar{g}_n' \bar{g}_n`` does not follow a ``\chi^2(q-k)`` limit without efficient weighting.

![GMM sample moment discrepancies and Hansen J overidentification test summary](assets/plots/gmm_moment_fit.svg)
![GMM sample moment discrepancies and Hansen J overidentification test summary (dark)](assets/plots/gmm_moment_fit_dark.svg)

### Parameter Transforms & Bounded Estimation

When structural parameters satisfy domain restrictions (such as stationarity ``|\rho| < 1``, positive variance ``\sigma > 0``, or discount factors ``\beta \in (0, 1)``), [`ParameterTransform`](@ref) maps ``\theta \in \prod_j (a_j, b_j)`` bijectively onto unconstrained ``\phi \in \mathbb{R}^k`` via [`to_unconstrained`](@ref) and [`to_constrained`](@ref):
- ``(-\infty, \infty)``: identity ``\theta_j = \phi_j``,
- ``(a_j, \infty)``: shifted exponential ``\theta_j = a_j + e^{\phi_j}``,
- ``(-\infty, b_j)``: reflected exponential ``\theta_j = b_j - e^{\phi_j}``,
- ``(a_j, b_j)``: scaled logistic ``\theta_j = a_j + (b_j - a_j)/(1 + e^{-\phi_j})``.

Passing `bounds=pt` into [`estimate_gmm`](@ref) optimizes in unconstrained ``\phi``-space and applies the delta-method Jacobian correction ``V_\theta = J_\phi V_\phi J_\phi'`` via [`transform_jacobian`](@ref) (while [`log_jacobian`](@ref) supplies the log-density change-of-variables term ``\sum_j \log |\partial\theta_j/\partial\phi_j|`` for Bayesian sampling):

```@example gmm
pt_iv = ParameterTransform([-Inf, 0.0], [Inf, 2.0])
m_bnd = estimate_gmm(iv_moments, [0.5, 0.5], iv;
                     weighting=:two_step, hac=false, bounds=pt_iv)
phi_hat = to_unconstrained(pt_iv, coef(m_bnd))

(theta_bnd = round.(coef(m_bnd); digits=3),
 se_bnd = round.(stderror(m_bnd); digits=3),
 jac_diag = round.(diag(transform_jacobian(pt_iv, phi_hat)); digits=3),
 log_jac = round(log_jacobian(pt_iv, phi_hat); digits=3))
```

### Simulated Method of Moments & Autocovariance Matching

When population moments lack closed form, [`estimate_smm`](@ref) ([lee_ingram1991](@cite), [duffie_singleton1993](@cite), [ruge_murcia2012](@cite)) minimizes the weighted discrepancy between empirical data moments ``\hat{m}_n`` and simulated moments ``\tilde{m}_{\tau n}(\theta)`` computed on a simulated series of length ``T_{\mathrm{sim}} = \tau n`` after discarding `burn` initial observations:

```math
\hat{\theta}_{\mathrm{SMM}} = \arg\min_{\theta \in \Theta} \; \bigl(\hat{m}_n - \tilde{m}_{\tau n}(\theta)\bigr)' W \bigl(\hat{m}_n - \tilde{m}_{\tau n}(\theta)\bigr)
```

where:
- ``\hat{m}_n = \text{moments\_fn}(\text{data}) \in \mathbb{R}^q`` is the vector of observed data moments,
- ``\tilde{m}_{\tau n}(\theta)`` is evaluated on `simulator_fn(theta, sim_ratio * n, burn; rng=copy(rng))` holding common random draws fixed across candidate ``\theta`` values,
- ``\tau = \text{sim\_ratio} \ge 1`` is the ratio of simulated to observed periods, inflating asymptotic variance by ``(1 + 1/\tau)``.

For ``k`` variables and ``L`` lags, [`autocovariance_moments`](@ref) computes the ``q = k(k+1)/2 + kL`` upper-triangle covariances and diagonal lag autocovariances (or correlations/autocorrelations when `standardize=true`), while [`autocovariance_moment_contributions`](@ref) supplies the exact ``n \times q`` per-observation influence matrix whose column mean equals `autocovariance_moments(data; lags=L)` for Bartlett-HAC optimal weighting `W = \hat{\Omega}^{-1}`.

## Options

### GMM & Weighting Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `weighting` | `Symbol` | `:two_step` | Weighting scheme: `:identity`, `:optimal`, `:two_step`, `:iterated`, or `:cue` (`:identity` / `:two_step` in SMM). |
| `max_iter` | `Int` | `100` (`1000` in SMM) | Maximum optimizer iterations (and outer updates in `:iterated` GMM). |
| `tol` | `Real` | `1e-8` (`nothing` in SMM) | Convergence tolerance (`default_abstol(T)` when `nothing` in SMM). |
| `hac` | `Bool` | `true` | Estimate long-run moment covariance with Bartlett-HAC (`false` uses i.i.d. sample covariance). |
| `bandwidth` | `Int` | `0` | HAC truncation lag (`0` selects Andrews automatic bandwidth). |
| `bounds` | `Union{Nothing,ParameterTransform}` | `nothing` | Optional bijective parameter bounds; `nothing` optimizes unconstrained. |
| `X` | `Union{Nothing,AbstractMatrix}` | `nothing` | Optional regressor matrix (`n × k`) for IV first-stage partial ``F`` diagnostic. |
| `Z` | `Union{Nothing,AbstractMatrix}` | `nothing` | Optional instrument matrix (`n × m`) paired with `X` for first-stage partial ``F``. |
| `endogenous` | `Union{Nothing,AbstractVector{Int}}` | `nothing` | Endogenous column indices of `X` (`nothing` selects all non-constant columns). |
| `step` | `AbstractFloat` | `1e-7` | Central finite-difference step size in `numerical_gradient`. |
| `hq_criterion` | `Real` | `2.1` | Penalty multiplier ``Q`` for Hannan–Quinn MMSC in `andrews_lu_mmsc`. |

### SMM & Moment-Vector Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `sim_ratio` | `Int` | `5` | Simulation-to-data length ratio ``\tau = T_{\mathrm{sim}} / n \ge 1``. |
| `burn` | `Int` | `100` | Initial burn-in periods discarded by `simulator_fn`. |
| `contributions_fn` | `Union{Nothing,Function}` | `nothing` | Returns ``n \times q`` per-observation moment contributions required for two-step optimal ``W = \hat{\Omega}^{-1}`` and valid ``J``-test p-values. |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional integer seed overriding `rng` and recorded in `manifest`. |
| `rng` | `AbstractRNG` | `Random.default_rng()` | RNG copied via `copy(rng)` on every simulator call for common random numbers. |
| `lags` | `Int` | `1` | Number of diagonal autocovariance lags in `autocovariance_moments` and `autocovariance_moment_contributions`. |
| `standardize` | `Bool` | `false` | Normalize variances/autocovariances to correlations and autocorrelations. |

## Stored Results

| Result Type | Key Fields | Accessors & Verbs |
|---|---|---|
| `GMMModel{T}` | `theta`, `vcov`, `n_moments`, `n_params`, `n_obs`, `weighting`, `W`, `g_bar`, `J_stat`, `J_pvalue`, `converged`, `iterations`, `first_stage_F` | `coef`, `vcov`, `stderror`, `confint`, `nobs`, `dof`, `islinear`, `report`, `plot_result`, `test_hansen_j`, `gmm_summary` |
| `SMMModel{T}` | `theta`, `vcov`, `n_moments`, `n_params`, `n_obs`, `weighting`, `W`, `g_bar`, `J_stat`, `J_pvalue`, `converged`, `iterations`, `sim_ratio`, `manifest` | `coef`, `vcov`, `stderror`, `confint`, `nobs`, `dof`, `islinear`, `report`, `plot_result`, `test_hansen_j` |
| `HansenJTestResult{T}` | `statistic`, `pvalue`, `df`, `reject_05`, `message` | `pvalue`, `report` |
| `GMMWeighting{T}` | `method`, `max_iter`, `tol` | Stored in `GMMModel.weighting` and `SMMModel.weighting` |
| `ParameterTransform{T}` | `lower`, `upper` | `to_unconstrained`, `to_constrained`, `transform_jacobian`, `log_jacobian` |

## Methods & Formulas

### Asymptotic Variance, HAC Weighting & Hansen J-Test

Let ``D = \partial \bar{g}_n(\hat{\theta}) / \partial \theta' \in \mathbb{R}^{q \times k}`` be the central-difference Jacobian from [`numerical_gradient`](@ref) and ``\hat{\Omega}`` the demeaned moment long-run covariance estimated with Bartlett weights ([newey_west1987](@cite)) and Andrews automatic lag selection ([andrews1991](@cite), [newey_west1994](@cite)) when `hac=true` (or ``n^{-1}\sum_t (g_t - \bar{g})(g_t - \bar{g})'`` when `hac=false`). The sandwich covariance and efficient overidentification test are:

```math
\hat{V}_{\mathrm{GMM}} = \frac{1}{n}(D' W D)^{-1} D' W \hat{\Omega} W D (D' W D)^{-1}, \qquad J = n\,\bar{g}_n(\hat{\theta})' \hat{\Omega}^{-1} \bar{g}_n(\hat{\theta}) \xrightarrow{d} \chi^2(q - k)
```

where:
- ``D`` is the ``q \times k`` moment Jacobian evaluated at ``\hat{\theta}``,
- ``W`` is the final ``q \times q`` weighting matrix (under efficient weighting ``W = \hat{\Omega}^{-1}``, ``\hat{V}_{\mathrm{GMM}}`` simplifies to ``n^{-1}(D' W D)^{-1}``),
- ``J`` is Hansen's overidentification statistic with ``q - k`` degrees of freedom ([hansen1982](@cite)), valid under `:optimal`, `:two_step`, `:iterated`, and `:cue` weighting; under `:identity` weighting, `J_pvalue` is set to `NaN`.

For single-observation deterministic moment matching (`n_obs == 1`), `estimate_gmm` treats the problem as classical minimum distance with ``\hat{V} = (D' W D)^{-1}``.

### Continuous Updating Estimator (CUE) & Andrews–Lu MMSC

Under `weighting=:cue`, [`estimate_gmm`](@ref) minimizes ``\bar{g}_n(\theta)' \hat{\Omega}(\theta)^{-1} \bar{g}_n(\theta)`` directly with respect to ``\theta`` (warm-started from one-step identity GMM to avoid ``\|\theta\| \to \infty`` plateaus), holding discrete automatic HAC truncation lags fixed within each smooth L-BFGS pass (with Nelder–Mead fallback) and re-updating until the bandwidth stabilizes. When `X` and `Z` are provided, `first_stage_F` reports the minimum excluded-instrument partial ``F`` statistic ([staiger_stock1997](@cite)) and warns whenever ``F < 10``. To select among competing moment sets, [`andrews_lu_mmsc`](@ref) computes ``\mathrm{MMSC}_{\mathrm{BIC}} = J - (q - k)\log n``, ``\mathrm{MMSC}_{\mathrm{AIC}} = J - 2(q - k)``, and ``\mathrm{MMSC}_{\mathrm{HQIC}} = J - Q(q - k)\log\log n`` ([andrews_lu2001](@cite)), where lower values are preferred.

### Simulation-Noise Inflation & Common Random Numbers

In [`estimate_smm`](@ref), common random numbers (`copy(rng)`) make the objective deterministic across Nelder–Mead (with L-BFGS fallback) iterations, and the asymptotic covariance scales the GMM formula by ``(1 + 1/\tau)``:

```math
\hat{V}_{\mathrm{SMM}} = \frac{1 + 1/\tau}{n}(D' W D)^{-1} D' W \hat{\Omega} W D (D' W D)^{-1}
```

where:
- ``\tau = \text{sim\_ratio} = T_{\mathrm{sim}} / n`` is the simulation length ratio ([lee_ingram1991](@cite), [ruge_murcia2012](@cite)),
- ``D = \partial \tilde{m}_{\tau n}(\hat{\theta}) / \partial \theta'`` is differentiated directly with respect to constrained ``\theta`` (so no extra transform-Jacobian factor is applied when `bounds` is passed),
- ``\hat{\Omega}`` is the Bartlett-HAC long-run covariance of `contributions_fn(data)` inverted via guarded Cholesky factorization (`safe_cholesky`). Omitting `contributions_fn` under `weighting=:two_step` warns, falls back to `:identity` weighting, and sets `J_pvalue = NaN`.

### Typed Error Diagnostics

- `IdentificationError`: raised by `estimate_gmm`, `estimate_smm`, `GMMModel`, or `SMMModel` whenever the order condition fails (`n_moments < n_params`).
- `DimensionMismatch`: raised by `ParameterTransform` when `length(lower) != length(upper)`, or by `GMMModel`/`SMMModel` constructors on mismatched `theta`, `vcov`, `W`, or `g_bar` dimensions.
- `ArgumentError`: raised for unknown `weighting` tokens, non-positive `max_iter`/`tol`, invalid `ParameterTransform` bounds (`lower[i] >= upper[i]`), `sim_ratio < 1`, or misaligned `X`/`Z` row counts.

## References

- [andrews1991](@cite)
- [andrews_lu2001](@cite)
- [duffie_singleton1993](@cite)
- [hansen1982](@cite)
- Hansen, L. P., Heaton, J., & Yaron, A. (1996). Finite-Sample Properties of Some Alternative GMM Estimators. *Journal of Business & Economic Statistics*, 14(3), 262–280.
- [hansen_singleton1982](@cite)
- [lee_ingram1991](@cite)
- Newey, W. K., & McFadden, D. (1994). Large Sample Estimation and Hypothesis Testing. In *Handbook of Econometrics*, Vol. 4, 2111–2245.
- [newey_west1987](@cite)
- [newey_west1994](@cite)
- [ruge_murcia2012](@cite)
- [staiger_stock1997](@cite)

**See also**: [Linear, IV & Systems Regression](@ref linear_iv_systems), [Panel Regression Models](@ref panel_models), [VECM & Panel VAR](@ref vecm_pvar), [Structural Estimation & Filtering](@ref structural_estimation), [Specification & Diagnostic Tests](@ref specification_diagnostics), [Reporting & Publication Tables](@ref reporting_tables), [Visualization](@ref visualization), [API Reference](@ref api_page).
