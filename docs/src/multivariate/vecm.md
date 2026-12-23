# [Vector Error Correction Models](@id vecm)

Vector error correction models (VECMs) capture long-run cointegrating equilibria among non-stationary ``I(1)`` time series while jointly modeling short-run error-correction dynamics [engle_granger1987, johansen1991, johansen1995](@cite). This entry documents Johansen cointegrating rank selection (`select_vecm_rank`), maximum-likelihood and two-step VECM estimation (`estimate_vecm`), levels VAR conversion (`to_var`), likelihood-ratio restrictions on ``\alpha`` and ``\beta``, Granger causality testing (`test_granger`), and equilibrium-preserving multi-step forecasting (`forecast`).

## Syntax

```julia
r_opt = select_vecm_rank(Y, p; criterion=:trace, significance=0.05,
                         deterministic=:constant)

vecm  = estimate_vecm(Y, p; rank=:auto, deterministic=:constant, method=:johansen,
                      significance=0.05, varnames=["y1", ..., "yn"], dates=nothing)
vecm  = estimate_vecm(d::TimeSeriesData, p; kwargs...)

var_m = to_var(vecm)
gc    = test_granger(vecm, cause, effect)
rt_b  = test_beta_restriction(vecm, H)
rt_a  = test_alpha_restriction(vecm, A)
rt_we = test_weak_exogeneity(vecm, vars)
rt_kb = test_known_beta(vecm, b)
rt_jt = test_joint_restriction(vecm, H, A; max_iter=1000, tol=default_abstol(T))

fc    = forecast(vecm, h; ci_method=:none, n_boot=500, conf_level=0.68,
                 rng=Random.default_rng(), seed=nothing)
```

## Quick Start

Estimate a 2-lag Johansen VECM with cointegrating rank ``r = 1`` on the canonical Danish money-demand dataset (`LRM`, `LRY`, `IBO`, `IDE`, 1974Q1–1987Q3) of [johansen_juselius1990](@citet) and inspect the cointegrating vector and adjustment loadings:

```@example vecm_page
using MacroEconometricModels, Random

rng = Xoshiro(20260407)
den = load_example(:denmark)
den_md = den[:, ["LRM", "LRY", "IBO", "IDE"]]
vecm_fit = estimate_vecm(den_md, 2; rank=1, deterministic=:constant)
report(vecm_fit)
```

## Model Specification

An ``n``-dimensional ``I(1)`` system with lag order ``p`` in levels and cointegrating rank ``r \in \{0, 1, \ldots, n\}`` admits the error-correction representation [johansen1995, lutkepohl2005](@cite):

```math
\Delta y_t = \alpha \beta' y_{t-1} + \sum_{i=1}^{p-1} \Gamma_i \Delta y_{t-i} + \mu + u_t, \qquad \Pi = \alpha \beta', \qquad u_t \sim (0, \Sigma_u)
```

where:
- ``y_t \in \mathbb{R}^n`` is the vector of ``I(1)`` level observables and ``\Delta y_t = y_t - y_{t-1}`` is its first difference,
- ``\beta \in \mathbb{R}^{n \times r}`` collects Phillips-normalized cointegrating vectors spanning the stationary long-run equilibria ``\beta' y_{t-1}``,
- ``\alpha \in \mathbb{R}^{n \times r}`` holds the equation-specific adjustment speeds governing how each series corrects past equilibrium deviations,
- ``\Gamma_1, \ldots, \Gamma_{p-1} \in \mathbb{R}^{n \times n}`` govern short-run difference dynamics, ``\mu`` collects deterministic components (`:none`, `:constant`, `:trend`, or Johansen cases `1`–`5`), and ``\Sigma_u`` is the reduced-form innovation covariance.

Mapping the VECM back into its equivalent ``p``-lag levels VAR via `to_var(vecm)` preserves the exact reduced-rank long-run structure:

```math
A_1 = \Pi + I_n + \Gamma_1, \qquad A_i = \Gamma_i - \Gamma_{i-1} \;\; (2 \le i \le p-1), \qquad A_p = -\Gamma_{p-1}
```

where:
- ``A_1, \ldots, A_p \in \mathbb{R}^{n \times n}`` are the levels autoregressive coefficient matrices recovered without re-estimating unrestricted OLS in levels.

## Empirical Usage

### Johansen Hypothesis Tests on Equilibria

Johansen likelihood-ratio tests evaluate linear hypotheses on the cointegrating space ``\beta = H \varphi`` (`test_beta_restriction`), adjustment loadings ``\alpha = A \psi`` (`test_alpha_restriction`), weak exogeneity of selected variables (`test_weak_exogeneity`), fully specified theoretical cointegrating vectors (`test_known_beta`), and joint restrictions (`test_joint_restriction`) [johansen_juselius1990](@cite). Testing weak exogeneity of real income `LRY` and testing unit income elasticity in Danish money demand illustrates both tests:

```@example vecm_page
we_lry = test_weak_exogeneity(vecm_fit, "LRY")
report(we_lry)

# Test unit income elasticity: beta_LRM + beta_LRY = 0 (LRM - LRY stationary with spreads)
H_unit = [1.0 0.0 0.0; -1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0]
br_unit = test_beta_restriction(vecm_fit, H_unit)
report(br_unit)
```

Every `VECMRestrictionTest` stores its re-estimated `restricted_model`, enabling direct substitution into downstream forecasting or structural identification when a restriction is not rejected.

### Error-Correction Granger Causality

In a cointegrated system, predictability operates through both lagged differences (``\Gamma_i``) and error-correction adjustment speeds (``\alpha``) [granger1969, lutkepohl2005](@cite). `test_granger` reports short-run Wald, long-run adjustment, and strong joint causality statistics simultaneously:

```@example vecm_page
gc_res = test_granger(vecm_fit, 3, 1)
report(gc_res)
```

Testing causality from the bond yield (`IBO`, variable 3) to real money balances (`LRM`, variable 1) separates short-run liquidity effects from long-run equilibrium money-demand adjustment.

### Equilibrium-Preserving Levels Forecasting

Forecasting directly from `VECMModel` iterates the error-correction recursion in levels so cointegrated series remain anchored to ``\beta' y_t`` across long horizons rather than drifting apart as in differenced VARs:

```@example vecm_page
fc_vecm = forecast(vecm_fit, 8; ci_method=:bootstrap, n_boot=100,
                   conf_level=0.68, rng=rng)
fv_vecm = fevd(vecm_fit, 20)
fig_fc = plot_result(fc_vecm)
fig_fevd = plot_result(fv_vecm)
report(fc_vecm)
```

![VECM multi-step levels forecast preserving cointegrating equilibrium](../assets/plots/forecast_vecm.svg)
![VECM multi-step levels forecast preserving cointegrating equilibrium (dark)](../assets/plots/forecast_vecm_dark.svg)

![VECM forecast error variance decomposition across horizons](../assets/plots/vecm_fevd.svg)
![VECM forecast error variance decomposition across horizons (dark)](../assets/plots/vecm_fevd_dark.svg)

Passing `vecm_fit` directly to `irf`, `fevd`, and `historical_decomposition` maps reduced-rank equilibrium dynamics cleanly into innovation accounting; for permanent-versus-transitory structural shock identification, see [Structural VECM](@ref svec).

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `rank` | `Union{Symbol,Int}` | `:auto` | Cointegrating rank ``r`` in `estimate_vecm` (`:auto` selects via Johansen trace test). |
| `deterministic` | `Union{Symbol,Int}` | `:constant` | Deterministic specification (`:none`, `:constant`, `:trend`, or Johansen cases `1`–`5`). |
| `method` | `Symbol` | `:johansen` | Estimation algorithm (`:johansen` reduced-rank MLE or `:engle_granger` bivariate two-step OLS). |
| `significance` | `Real` | `0.05` | Significance level for automatic rank selection in `select_vecm_rank` and `estimate_vecm`. |
| `criterion` | `Symbol` | `:trace` | Johansen rank test statistic in `select_vecm_rank` (`:trace` or `:max_eigen`). |
| `varnames` | `AbstractVector{<:AbstractString}` | `["y1", ..., "yn"]` | Variable names (inherited automatically from `TimeSeriesData`). |
| `dates` | `Union{Nothing,Vector{String}}` | `nothing` | Optional observation date labels (inherited from `TimeSeriesData`). |
| `ci_method` | `Symbol` | `:none` | Forecast interval estimator in `forecast(::VECMModel)` (`:none`, `:bootstrap`, or `:simulation`). |
| `n_boot` | `Int` | `500` | Bootstrap or Monte Carlo simulation replications in `forecast(::VECMModel)`. |
| `conf_level` | `Real` | `0.68` | Forecast confidence interval coverage (`DEFAULT_CI_MACRO`). |
| `max_iter` | `Int` | `1000` | Maximum alternating switching iterations in `test_joint_restriction`. |
| `tol` | `Real` | `default_abstol(T)` | Convergence tolerance for switching MLE in `test_joint_restriction`. |
| `rng` | `AbstractRNG` | `Random.default_rng()` | Random number generator for bootstrap or simulation forecast draws. |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional integer seed for reproducible forecast bands. |

## Stored Results

| Result Type | Key Fields | Accessors and Verbs |
|---|---|---|
| `VECMModel{T}` | `Y`, `p`, `rank`, `alpha`, `beta`, `Pi`, `Gamma`, `mu`, `U`, `Sigma`, `aic`, `bic`, `hqic`, `loglik`, `deterministic`, `method`, `johansen_result`, `varnames`, `dates` | `to_var`, `cointegrating_rank`, `nvars`, `nlags`, `ncoefs`, `effective_nobs`, `varnames`, `predict`, `dof`, `identify_svec`, `permanent_transitory`, `test_granger`, `test_beta_restriction`, `test_alpha_restriction`, `test_weak_exogeneity`, `test_known_beta`, `test_joint_restriction`, `irf`, `fevd`, `historical_decomposition`, `forecast`, `report` |
| `VECMRestrictionTest{T}` | `kind`, `lr_stat`, `df`, `pvalue`, `rank`, `description`, `beta_restricted`, `beta_unrestricted`, `eigenvalues_restricted`, `eigenvalues_unrestricted`, `converged`, `restricted_model` | `report` |
| `VECMGrangerResult{T}` | `short_run_stat`, `short_run_pvalue`, `short_run_df`, `long_run_stat`, `long_run_pvalue`, `long_run_df`, `strong_stat`, `strong_pvalue`, `strong_df`, `cause_var`, `effect_var` | `report` |
| `VECMForecast{T}` | `levels`, `differences`, `ci_lower`, `ci_upper`, `horizon`, `ci_method`, `conf_level`, `varnames`, `dates` | `point_forecast`, `lower_bound`, `upper_bound`, `forecast_horizon`, `report`, `plot_result` |

## Methodology

### Reduced-Rank Maximum Likelihood

`estimate_vecm` concentrates out short-run lagged differences ``\Delta y_{t-1}, \ldots, \Delta y_{t-p+1}`` via auxiliary regressions yielding residuals ``R_{0t}`` and ``R_{1t}`` and product moment matrices ``S_{ij} = T_{\mathrm{eff}}^{-1} \sum_t R_{it} R_{jt}'``. Solving the generalized eigenvalue problem ``|\lambda S_{11} - S_{10} S_{00}^{-1} S_{01}| = 0`` delivers canonical correlations ``1 > \hat{\lambda}_1 \ge \cdots \ge \hat{\lambda}_n > 0`` and Phillips-normalized cointegrating vectors ``\hat{\beta}`` whose leading ``r \times r`` block equals ``I_r`` [johansen1991, johansen1995](@cite). Closed-form restricted eigenproblems yield exact ``\mathrm{LR} = T_{\mathrm{eff}} \sum_{i=1}^r \log[(1 - \lambda_i^*) / (1 - \lambda_i)] \sim \chi^2(\mathrm{df})`` statistics for linear restrictions on ``\beta`` or ``\alpha``, while `test_joint_restriction` alternates switching updates until convergence.

### Error Diagnostics

- Non-finite inputs, lag order `p < 1`, cointegrating `rank` outside `0:n`, invalid `deterministic`, `method`, or `criterion` tokens, or insufficient observations throw `ArgumentError`.
- Perfectly collinear series producing singular ``S_{11}`` or zero residual covariance ``\Sigma_u`` throw `SingularSystemError`.
- Invoking `test_beta_restriction`, `test_alpha_restriction`, `test_weak_exogeneity`, `test_known_beta`, or `test_joint_restriction` on a rank-0 VECM throws `ArgumentError`.
- Requesting `method=:engle_granger` with `rank != 1` or more than two variables throws `ArgumentError`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Structural VECM](@ref svec), [Reduced-Form Vector Autoregression](@ref var), [System Cointegration Tests](@ref johansen_cointegration), [Single-Equation Cointegrating Regression](@ref cointegrating_regression), [Multivariate Time Series API](@ref api_multivariate).
