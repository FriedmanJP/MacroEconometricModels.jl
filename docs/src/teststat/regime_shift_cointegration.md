# [Regime-Shift Cointegration Tests](@id regime_shift_cointegration)

When a long-run equilibrium undergoes an abrupt intercept shift or cointegrating slope change, standard residual cointegration tests lose power and falsely fail to reject the null of no cointegration. This page documents `test_gregory_hansen`, which implements the Gregory–Hansen residual-based cointegration test with an endogenous structural break of unknown timing.

```@setup regime_shift_cointegration
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(202623)

# Calibrated quarterly macro equilibrium (T = 120) with a financial-deregulation
# intercept and slope shift at quarter 60
T = 120
x1 = cumsum(0.5 .* randn(rng, T))
u = zeros(T)
for t in 2:T
    u[t] = 0.30 * u[t - 1] + 0.35 * randn(rng)
end
du = Float64.(collect(1:T) .> 60)
y_level = 1.0 .+ 3.2 .* du .+ 1.6 .* x1 .+ u
y_regime = 1.0 .+ 2.0 .* du .+ (1.2 .+ 0.9 .* du) .* x1 .+ u
Y_level = hcat(y_level, x1)
Y_regime = hcat(y_regime, x1)
q_dates = ["$(1990 + (t - 1) ÷ 4)Q$(mod1(t, 4))" for t in 1:T]

# Empirical Danish money-demand benchmark (T = 55)
den = load_example(:denmark)
Y_den = hcat(to_vector(den, "LRM"),
             to_vector(den, "LRY"),
             to_vector(den, "IBO"))
```

## Syntax

```julia
# Endogenous single-break residual cointegration test (Models C, C/T, C/S)
r_gh = test_gregory_hansen(Y;
    trend=:const,
    lags=:aic,
    max_lags=nothing,
    trim=0.15,
    dates=nothing)
```

## Quick Start

Test `Y_level` (where the equilibrium intercept shifts at observation 60) for cointegration allowing an unknown level break (`trend=:const`):

```@example regime_shift_cointegration
r_gh_c = test_gregory_hansen(Y_level; trend=:const, lags=:aic, trim=0.15, dates=q_dates)
report(r_gh_c)
```

Allow both the intercept and the cointegrating slope to shift simultaneously (`trend=:regime_shift`) on `Y_regime`:

```@example regime_shift_cointegration
r_gh_cs = test_gregory_hansen(Y_regime; trend=:regime_shift, lags=:aic, trim=0.15, dates=q_dates)
report(r_gh_cs)
```

## Model Specification

Let ``Y = [y, X]`` contain a dependent ``I(1)`` variable ``y_t`` in column 1 and ``m = n - 1`` integrated regressors ``X_t`` in columns ``2, \dots, n``. Defining the step dummy ``D_t(\tau) = \mathbf{1}\{t > \lfloor\tau T\rfloor\}`` for candidate break fraction ``\tau \in [\text{trim}, 1 - \text{trim}]``, Gregory and Hansen (1996) consider three cointegrating regressions under the alternative of break-shifted cointegration:

```math
y_t = \mu_1 + \mu_2 D_t(\tau) + \beta t + \alpha_1' X_t + \alpha_2' \big(X_t D_t(\tau)\big) + u_t
```

where:
- `trend=:const` (Model C, level shift) sets ``\beta = 0`` and ``\alpha_2 = 0``, allowing a one-time intercept jump ``\mu_2``
- `trend=:const_trend` (Model C/T, level shift with trend) sets ``\alpha_2 = 0`` while retaining a deterministic linear trend ``\beta t``
- `trend=:regime_shift` (Model C/S, full regime shift) sets ``\beta = 0`` and allows both intercept ``\mu_2`` and long-run slope vector ``\alpha_2`` to shift at ``\tau``

At every candidate break date ``t_b = \lfloor\tau T\rfloor`` in the trimmed grid ``\mathcal{T}``, the first-stage OLS residuals ``\hat{u}_t(\tau)`` are tested for a unit root using the Engle–Granger ADF statistic [engle_granger1987](@cite) and the Phillips–Ouliaris ``Z_t`` and ``Z_\alpha`` statistics [phillips_ouliaris1990](@cite). Because the break fraction ``\tau`` is unknown, the test takes the infimum across all trimmed dates (analogous to [zivot_andrews1992](@cite)):

```math
\text{ADF}^* = \inf_{\tau \in \mathcal{T}} \text{ADF}(\tau), \qquad Z_t^* = \inf_{\tau \in \mathcal{T}} Z_t(\tau), \qquad Z_\alpha^* = \inf_{\tau \in \mathcal{T}} Z_\alpha(\tau)
```

where:
- ``\mathcal{T} = [\lceil\text{trim}\cdot T\rceil, \lfloor(1 - \text{trim})T\rfloor]`` excludes boundary points where break dummies become nearly collinear with the intercept
- `adf_break`, `zt_break`, and `za_break` record the separate break observation minimizing each of the three residual statistics
- Strongly negative values below the Gregory–Hansen critical values reject the null of no cointegration

## Empirical Usage

### Level Shift With Deterministic Trend

When macroeconomic series grow along deterministic trends, testing under Model C/T (`trend=:const_trend`) guards against mistaking a trending equilibrium shift for non-cointegration. Evaluating `Y_level` with `trend=:const_trend` preserves strong rejection and accurately locates the shift around observation 60:

```@example regime_shift_cointegration
r_gh_ct = test_gregory_hansen(Y_level; trend=:const_trend, lags=:aic, trim=0.15, dates=q_dates)
report(r_gh_ct)
```

### Empirical Money-Demand Regime Check

Applying `test_gregory_hansen` to the Danish money-demand system (`:denmark`: `LRM`, `LRY`, and `IBO` [johansen_juselius1990](@cite)) tests whether allowing a level shift strengthens evidence of long-run cointegration over the 1974Q1–1987Q3 deregulation period:

```@example regime_shift_cointegration
r_gh_den = test_gregory_hansen(Y_den; trend=:const, lags=:aic, trim=0.15)
report(r_gh_den)
```

### Comparing Break-Robust Against Standard Residual Tests

In the presence of a genuine intercept or slope shift, standard `test_engle_granger` residuals absorb the unmodeled step and appear nonstationary, whereas `test_gregory_hansen` recovers stationary residuals around the shifting equilibrium. Comparing the standard Engle–Granger statistic on `Y_level` directly illustrates the power loss when structural breaks are ignored:

```@example regime_shift_cointegration
r_eg_nobreak = test_engle_granger(Y_level; trend=:constant, lags=:aic)
report(r_eg_nobreak)
```

While `test_engle_granger` fails to reject no cointegration on `Y_level` due to the unmodeled level jump at observation 60, `test_gregory_hansen` cleanly rejects the null and identifies the shift date across all three test statistics.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `trend` | `Symbol` | `:const` | Break model: `:const` (Model C level shift), `:const_trend` (Model C/T level shift with linear trend), or `:regime_shift` (Model C/S intercept and slope shift). |
| `lags` | `Union{Int,Symbol}` | `:aic` | Augmenting lag order for the residual ADF regression, or automatic selection via `:aic` or `:bic`. |
| `max_lags` | `Union{Int,Nothing}` | `nothing` | Maximum lag order searched when `lags` is `:aic` or `:bic` (defaults to ``\lfloor 12(T/100)^{1/4}\rfloor``). |
| `trim` | `Real` | `0.15` | Endpoint trimming fraction excluding the first and last ``\text{trim}\cdot T`` observations from candidate break dates. |
| `dates` | `Union{Nothing,Vector{String}}` | `nothing` | Optional observation date labels stored on `GregoryHansenResult` for break-date display. |

## Stored Results

| Result Type | Key Fields | Accessors |
|---|---|---|
| `GregoryHansenResult{T}` | `adf_statistic::T`, `adf_pvalue::T`, `zt_statistic::T`, `zt_pvalue::T`, `za_statistic::T`, `za_pvalue::T`, `adf_break::Int`, `zt_break::Int`, `za_break::Int`, `model::Symbol`, `n_regressors::Int`, `adf_critical_values::Dict{Int,T}`, `za_critical_values::Dict{Int,T}`, `nobs::Int`, `dates::Union{Nothing,Vector{String}}` | `report`, `pvalue` (`adf_pvalue`), `nobs`, `dof`, `Tables.columntable` |

## Methodology

### Break-Grid Estimation

For each trimmed break index ``t_b``, `test_gregory_hansen` computes the levels OLS residuals via a singular-guarded linear solve and evaluates both the lag-selected residual ADF statistic and the Bartlett-kernel Phillips ``Z_t`` and ``Z_\alpha`` statistics. Critical values are drawn from Gregory and Hansen (1996, Table 1) indexed by break model and number of ``I(1)`` regressors ``m \in \{1, 2, 3, 4\}`` (larger ``m`` clamps cleanly to the tabulated upper bound), with ``\text{ADF}^*`` and ``Z_t^*`` sharing the same asymptotic null distribution.

### Interpretation Caveat

Rejection by `test_gregory_hansen` alone indicates cointegration *either* with or without a structural break, because the null hypothesis is no cointegration. Therefore, always compare `test_gregory_hansen` against standard `test_engle_granger` or `test_phillips_ouliaris` [mackinnon2010](@cite) and verify parameter instability directly using `test_hansen_instability` ([Single-Equation Cointegration Tests](@ref residual_cointegration)).

### Error Diagnostics

- `ArgumentError`: raised when `trend` is not `:const`, `:const_trend`, or `:regime_shift`, `size(Y, 2) < 2`, `size(Y, 1) < 50`, any column is constant, or `Y` contains non-finite values.
- `SingularSystemError <: MacroModelError`: raised when the cointegrating design matrix is singular or all candidate break/lag residual regressions are rank deficient.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Single-Equation Cointegration Tests](@ref residual_cointegration), [System Cointegration Tests](@ref johansen_cointegration), [Break-Robust Unit Root Tests](@ref break_unit_root), [Multiple Structural Break Dating](@ref multiple_break_dating), [Hypothesis Testing API](@ref api_teststat).
