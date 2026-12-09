# [Cointegration Tests](@id cointegration_tests)

Testing for long-run equilibrium relationships among nonstationary ``I(1)`` variables distinguishes genuine cointegration from spurious regression and determines the cointegrating rank ``r`` of a Vector Error Correction Model. This page covers the Johansen full-information maximum-likelihood system test (`test_johansen`), single-equation residual-based tests under the null of no cointegration (`test_engle_granger`, `test_phillips_ouliaris`), endogenous regime-shift cointegration testing (`test_gregory_hansen`), and complementary tests whose null hypothesis is genuine, parameter-stable cointegration (`test_hansen_instability`, `test_park_added`).

```@setup coint_tests
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(202622)

T = 100
x1 = cumsum(randn(rng, T))
x2 = cumsum(randn(rng, T))
u_stat = zeros(T)
for t in 2:T
    u_stat[t] = 0.35 * u_stat[t - 1] + 0.4 * randn(rng)
end

# Cointegrated system with rank r = 1: y - 2*x1 + 0.8*x2 is I(0)
y = 1.5 .+ 2.0 .* x1 .- 0.8 .* x2 .+ u_stat
Y = hcat(y, x1, x2)

# Cointegrated pair with a level shift at t = 50
du = Float64.(collect(1:T) .> 50)
y_shift = 1.0 .+ 3.0 .* du .+ 1.8 .* x1 .+ 0.35 .* randn(rng, T)
Y_gh = hcat(y_shift, x1)

# FMOLS cointegrating regression for null-of-cointegration stability tests
cm_fmols = estimate_cointreg(y, hcat(x1, x2); method=:fmols, trend=:const)
```

## Syntax

```julia
# System maximum-likelihood rank test (Cases 1..5)
r_joh = test_johansen(Y, p; trend=:constant, alpha=0.05)

# Single-equation residual tests (H0: no cointegration)
r_eg  = test_engle_granger(y, X; trend=:constant, lags=:aic, max_lags=nothing)
r_eg  = test_engle_granger(Y; trend=:constant, lags=:aic, max_lags=nothing)
r_po  = test_phillips_ouliaris(y, X; trend=:constant, kernel=:bartlett, bandwidth=:auto)
r_po  = test_phillips_ouliaris(Y; trend=:constant, kernel=:bartlett, bandwidth=:auto)

# Cointegration with an unknown structural break (H0: no cointegration)
r_gh  = test_gregory_hansen(Y; trend=:const, lags=:aic, max_lags=nothing,
                            trim=0.15, dates=nothing)

# Parameter-stability and superfluous-trend tests on a fitted CointRegModel (H0: cointegration)
r_hc  = test_hansen_instability(m::CointRegModel)
r_pk  = test_park_added(m::CointRegModel; q_add=2, kernel=:bartlett, bandwidth=:auto)
```

## Quick Start

Estimate the cointegrating rank of the three-variable ``I(1)`` system `Y` via `test_johansen`:

```@example coint_tests
r_joh = test_johansen(Y, 2; trend=:constant, alpha=0.05)
report(r_joh)
```

Cross-check single-equation cointegration on the same system with `test_engle_granger` (null of no cointegration) and `test_hansen_instability` on an FMOLS fit (null of stable cointegration):

```@example coint_tests
r_eg = test_engle_granger(y, hcat(x1, x2); trend=:constant, lags=:aic)
r_hc = test_hansen_instability(cm_fmols)
(johansen_rank = r_joh.rank,
 eg_stat = round(r_eg.statistic; digits=3), eg_p = round(r_eg.pvalue; digits=4),
 hansen_Lc = round(r_hc.statistic; digits=3), hansen_p = round(r_hc.pvalue; digits=4))
```

## Specification & Usage

### Johansen System Trace & Maximum-Eigenvalue Tests

Writing an ``n``-variable ``\text{VAR}(p)`` in error-correction form ``\Delta Y_t = \Pi Y_{t-1} + \sum_{j=1}^{p-1}\Gamma_j \Delta Y_{t-j} + \text{det}_t + \varepsilon_t`` with ``\Pi = \alpha\beta'``, Johansen [johansen1991](@cite), [johansen1995](@cite) concentrates out short-run dynamics to obtain residual matrices ``R_{0t}`` and ``R_{1t}`` and solves the generalized eigenvalue problem ``|\lambda S_{11} - S_{10} S_{00}^{-1} S_{01}| = 0``. Ordering the squared canonical correlations ``1 > \hat{\lambda}_1 \ge \dots \ge \hat{\lambda}_n \ge 0``, the trace test (``H_0\colon \text{rank}(\Pi) \le r`` vs ``\text{rank}(\Pi) > r``) and maximum-eigenvalue test (``H_0\colon \text{rank}(\Pi) = r`` vs ``r + 1``) are:

```math
\lambda_{\text{trace}}(r) = -T_{\text{eff}} \sum_{i=r+1}^{n} \ln(1 - \hat{\lambda}_i), \qquad \lambda_{\max}(r) = -T_{\text{eff}} \ln(1 - \hat{\lambda}_{r+1})
```

where:
- ``T_{\text{eff}} = T - p`` is the effective sample size of the VECM auxiliary regressions
- ``\hat{\lambda}_1 \ge \dots \ge \hat{\lambda}_n`` are the ordered eigenvalues of ``S_{11}^{-1/2} S_{10} S_{00}^{-1} S_{01} S_{11}^{-1/2}``
- ``r \in \{0, \dots, n - 1\}`` is the hypothesized cointegrating rank tested sequentially from ``r = 0`` upward

Five deterministic specifications (Johansen Cases 1–5) are accepted via `trend`: `:none` (Case 1), `:constant` (Case 2, restricted constant inside ``\beta' Y_{t-1}``), `:unrestricted_constant` (Case 3, linear drift in levels), `:trend` (Case 4, restricted linear trend inside the cointegrating space), and `:unrestricted_trend` (Case 5, quadratic drift). Normalized cointegrating vectors ``\hat{\beta}`` (`eigenvectors`) and loading speeds ``\hat{\alpha}`` (`adjustment`) feed directly into `estimate_vecm` ([VECM & Panel VAR](@ref vecm_pvar)).

```@example coint_tests
r_joh_c3 = test_johansen(Y, 2; trend=:unrestricted_constant)
beta1 = r_joh.eigenvectors[:, 1]
beta1_norm = beta1 ./ beta1[1]
(rank_case2 = r_joh.rank, rank_case3 = r_joh_c3.rank,
 trace_pvals = round.(r_joh.trace_pvalues; digits=4),
 maxev_pvals = round.(r_joh.max_eigen_pvalues; digits=4),
 beta1_normalized = round.(beta1_norm; digits=3))
```

Both Case 2 and Case 3 select rank ``r = 1`` with ``p < 0.001`` at ``r = 0`` and non-rejection at ``r \le 1``, and the first normalized eigenvector closely recovers the true cointegrating vector ``[1, -2.0, 0.8]``.

### Residual-Based Single-Equation Tests

When normalizing on a single dependent variable ``y_t`` against ``k`` integrated regressors ``X_t``, `test_engle_granger` [engle_granger1987](@cite) estimates the levels OLS regression ``y_t = d_t'\delta + X_t'\beta + u_t`` and runs a no-deterministic ADF regression on ``\hat{u}_t``. `test_phillips_ouliaris` [phillips_ouliaris1990](@cite) applies semiparametric HAC adjustments to the residual AR(1) root ``\hat{\rho}``:

```math
\Delta\hat{u}_t = \rho \hat{u}_{t-1} + \sum_{j=1}^{p}\gamma_j \Delta\hat{u}_{t-j} + e_t, \qquad \hat{Z}_\alpha = T(\hat{\rho} - 1) - \frac{T^2 \hat{\lambda}_{12}}{\sum_{t=2}^T \hat{u}_{t-1}^2}, \qquad \hat{Z}_t = \sqrt{\frac{\hat{\sigma}_e^2}{\hat{\omega}_e^2}}\, t_{\hat{\rho}} - \frac{\hat{\lambda}_{12}\, T}{\hat{\omega}_e \sqrt{\sum_{t=2}^T \hat{u}_{t-1}^2}}
```

where:
- ``\hat{u}_t`` is the first-stage OLS cointegrating residual from regressing ``y_t`` on ``d_t`` and ``X_t``
- ``\hat{\sigma}_e^2`` is the short-run innovation variance, ``\hat{\omega}_e^2`` is the HAC long-run variance, and ``\hat{\lambda}_{12} = (\hat{\omega}_e^2 - \hat{\sigma}_e^2)/2`` is the one-sided long-run covariance
- ``t_\rho`` and ``\hat{Z}_t`` are evaluated on the MacKinnon cointegration response surface [mackinnon2010](@cite) indexed by ``N = k + 1`` integrated variables (distinct from univariate ADF critical values)

```@example coint_tests
r_po = test_phillips_ouliaris(y, hcat(x1, x2); trend=:constant, kernel=:bartlett)
report(r_po)
```

Both ``\hat{Z}_t`` and ``\hat{Z}_\alpha`` reject the null of no cointegration strongly, agreeing with `test_engle_granger` without requiring parametric lag selection.

### Regime-Shift Cointegration (`test_gregory_hansen`)

A structural break in the intercept or cointegrating slope causes standard residual tests to lose power and falsely fail to reject no cointegration. `test_gregory_hansen` (Gregory & Hansen 1996) searches over trimmed candidate break dates ``\tau \in [\text{trim}, 1 - \text{trim}]`` with shift dummy ``D_t(\tau) = \mathbf{1}\{t > \lfloor\tau T\rfloor\}``:

```math
y_t = \mu_1 + \mu_2 D_t(\tau) + \alpha' X_t + \alpha_2' \big(X_t D_t(\tau)\big) + u_t, \qquad \text{ADF}^* = \inf_{\tau \in \mathcal{T}} \text{ADF}(\tau)
```

where:
- `trend=:const` (Model C) shifts the intercept only (``\alpha_2 = 0``), `trend=:const_trend` (Model C/T) adds a linear trend, and `trend=:regime_shift` (Model C/S) shifts both intercept and cointegrating slopes ``\alpha_2``
- ``\text{ADF}^*``, ``Z_t^*``, and ``Z_\alpha^*`` take the infimum over the trimmed break grid ``\mathcal{T}`` and record each statistic's minimizing break date (`adf_break`, `zt_break`, `za_break`)

```@example coint_tests
r_gh = test_gregory_hansen(Y_gh; trend=:const, lags=0, trim=0.15)
report(r_gh)
```

On `Y_gh`, where a level jump of ``+3.0`` occurs at ``t = 50``, `test_gregory_hansen` identifies the break near ``t = 50`` and rejects the no-cointegration null across ``\text{ADF}^*``, ``Z_t^*``, and ``Z_\alpha^*``.

### Null-of-Cointegration & Parameter-Stability Tests

Because failing to reject no cointegration can reflect low power, testing the reverse null—that cointegration **holds** with stable parameters—provides an essential confirmatory check. Both `test_hansen_instability` [hansen1992_instability](@cite) and `test_park_added` [park1990_added](@cite), [park1992](@cite) consume a fitted `CointRegModel` (`estimate_cointreg` with `:fmols`, `:ccr`, or `:dols`; see [ARDL, MIDAS & Cointegrating Regressions](@ref ardl_midas_cointreg)):

```math
L_c = \frac{1}{T \hat{\omega}_{u \cdot v}^2} \sum_{t=1}^{T} \hat{S}_t' (Z'Z)^{-1} \hat{S}_t, \qquad H(p, q) = \hat{\gamma}' \Big(\hat{\omega}^2 \big[(Z_{\text{aug}}'Z_{\text{aug}})^{-1}\big]_{AA}\Big)^{-1} \hat{\gamma} \xrightarrow{d} \chi^2(q_{\text{add}})
```

where:
- ``\hat{S}_t = \sum_{i=1}^{t} Z_i \hat{u}_i`` is the cumulative score on full regressors ``Z_t = [D_t; X_t]`` and ``\hat{\omega}_{u \cdot v}^2`` is the stored conditional long-run variance of the cointegrating regression
- ``\hat{\gamma}`` are the OLS coefficients on ``q_{\text{add}}`` superfluous normalized time powers ``(t/T)^{p+1}, \dots, (t/T)^{p + q_{\text{add}}}`` indexed by block ``A``
- Large right-tailed values of ``L_c`` or ``H(p, q)`` reject stable genuine cointegration in favor of parameter drift or spurious regression

```@example coint_tests
r_pk = test_park_added(cm_fmols; q_add=2, kernel=:bartlett)
report(r_pk)
```

Neither `test_hansen_instability` nor `test_park_added` rejects the null of genuine, parameter-stable cointegration on the FMOLS regression `cm_fmols`, confirming the verdict of the Johansen, Engle–Granger, and Phillips–Ouliaris tests. For mixed ``I(0)/I(1)`` regressors, use the ARDL bounds test `test_bounds` [pesaran_shin_smith2001](@cite) documented on [ARDL, MIDAS & Cointegrating Regressions](@ref ardl_midas_cointreg).

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `trend` | `Union{Symbol,Int}` | `:constant` (`:const` Gregory–Hansen) | Deterministic specification: Cases 1–5 (`:none`, `:constant`, `:unrestricted_constant`, `:trend`, `:unrestricted_trend`) for Johansen; `:none`/`:constant`/`:trend` for EG/PO; `:const`/`:const_trend`/`:regime_shift` for GH. |
| `alpha` | `Real` | `0.05` | Significance level (`0.01`, `0.05`, or `0.10`) determining `JohansenResult.rank`. |
| `lags` | `Union{Int,Symbol}` | `:aic` | Residual ADF lag order or `:aic` / `:bic` selection in `test_engle_granger` and `test_gregory_hansen`. |
| `max_lags` | `Union{Int,Nothing}` | `nothing` | IC lag-search ceiling (defaults to ``\lfloor 12(T/100)^{1/4}\rfloor``). |
| `kernel` | `Symbol` | `:bartlett` | HAC long-run variance kernel (`:bartlett`, `:parzen`, `:qs`) for `test_phillips_ouliaris` and `test_park_added`. |
| `bandwidth` | `Any` | `:auto` | Truncation bandwidth for `test_phillips_ouliaris` and `test_park_added` (`:auto` resolves to ``\lfloor 4(T/100)^{1/4}\rfloor``; also accepts `:nw`, `:andrews`, `:nw94`, or a number). |
| `trim` | `Real` | `0.15` | Endpoint trimming fraction for candidate break dates in `test_gregory_hansen`. |
| `dates` | `Union{Nothing,Vector{String}}` | `nothing` | Optional date labels attached to `GregoryHansenResult`. |
| `q_add` | `Int` | `2` | Number of superfluous polynomial trends ``(t/T)^{p+1},\dots,(t/T)^{p+q_{\text{add}}}`` added in `test_park_added`. |

## Stored Results

| Result Type | Key Fields | Accessors & Reporting |
|---|---|---|
| `JohansenResult{T}` | `trace_stats`, `trace_pvalues`, `max_eigen_stats`, `max_eigen_pvalues`, `rank`, `eigenvectors`, `adjustment`, `eigenvalues`, `critical_values_trace`, `critical_values_max`, `deterministic`, `lags`, `nobs` | `report`, `pvalue` (min trace p-value), `nobs`, `dof`, `Tables.columntable` |
| `EngleGrangerResult{T}` | `statistic`, `pvalue`, `lags`, `regression`, `k`, `N`, `nobs` | `report`, `plot_result`, `pvalue`, `nobs`, `Tables.columntable` |
| `PhillipsOuliarisResult{T}` | `statistic` (``\hat{Z}_t``), `pvalue`, `z_alpha` (``\hat{Z}_\alpha``), `z_alpha_pvalue`, `regression`, `kernel`, `bandwidth`, `k`, `N`, `nobs` | `report`, `plot_result`, `pvalue`, `nobs`, `Tables.columntable` |
| `GregoryHansenResult{T}` | `adf_statistic`, `adf_pvalue`, `zt_statistic`, `zt_pvalue`, `za_statistic`, `za_pvalue`, `adf_break`, `zt_break`, `za_break`, `model`, `n_regressors`, `adf_critical_values`, `za_critical_values`, `nobs`, `dates` | `report`, `pvalue` (`adf_pvalue`), `nobs`, `dof`, `Tables.columntable` |
| `HansenInstabilityResult{T}` | `statistic` (``L_c``), `pvalue`, `regression`, `trend`, `nparam`, `k`, `nobs` | `report`, `plot_result`, `pvalue`, `nobs`, `Tables.columntable` |
| `ParkAddedResult{T}` | `statistic` (``H(p,q)``), `pvalue`, `q_add`, `base_order`, `regression`, `trend`, `k`, `nobs` | `report`, `plot_result`, `pvalue`, `nobs`, `Tables.columntable` |

## Methods & Formulas

- **Johansen p-values & conditioning**: `test_johansen` computes Gamma-approximated asymptotic p-values [johansen_juselius1990](@cite) alongside Osterwald-Lenum critical value tables. Before solving the generalized eigenproblem, singular-value guards inspect ``R_0`` and ``R_1`` so exact column collinearities or constant series raise `SingularSystemError <: MacroModelError` instead of returning spurious unit eigenvalues.
- **Residual response surfaces**: `test_engle_granger` and the ``\hat{Z}_t`` branch of `test_phillips_ouliaris` share the MacKinnon cointegration response surface [mackinnon2010](@cite) for ``N = k + 1`` variables (`N` clamped cleanly to the tabulated range); ``\hat{Z}_\alpha`` and Hansen's ``L_c`` interpolate published/Monte Carlo bracketing tables by ``(\text{trend}, k)``.
- **Complementary inference**: Use `test_johansen` when multiple cointegrating relations (``r > 1``) or feedback across equations are possible [lutkepohl2005](@cite). Pair a no-cointegration test (`test_engle_granger` or `test_phillips_ouliaris`) with a cointegration-null test (`test_hansen_instability` or `test_park_added`) after `estimate_cointreg` [phillips_hansen1990](@cite) to distinguish true cointegration, spurious regression, and structural instability.
- **Typed error guards**: Dimension mismatches between `y` and `X` throw `DimensionMismatch`; invalid `trend` tokens, lag orders `p < 1`, `q_add < 1`, or short samples throw `ArgumentError`; singular moment matrices or all-singular break/lag regressions throw `SingularSystemError`.

## References

- [andrews1991](@cite)
- [engle_granger1987](@cite)
- [hansen1992_instability](@cite)
- [johansen_juselius1990](@cite)
- [johansen1991](@cite)
- [johansen1995](@cite)
- [lutkepohl2005](@cite)
- [mackinnon2010](@cite)
- [park1990_added](@cite)
- [park1992](@cite)
- [pesaran_shin_smith2001](@cite)
- [phillips_hansen1990](@cite)
- [phillips_ouliaris1990](@cite)

**See also:** [Unit Root, Long-Memory & Bubble Tests](@ref unit_root), [ARDL, MIDAS & Cointegrating Regressions](@ref ardl_midas_cointreg), [VECM & Panel VAR](@ref vecm_pvar), [Panel Unit Root, Cointegration & Dependence Tests](@ref panel_tests), [Structural Break & Stability Tests](@ref structural_breaks), [API Reference](@ref api_page).
