# [System Cointegration Tests](@id johansen_cointegration)

System cointegration testing determines the number of stationary long-run equilibrium relations among ``n`` integrated ``I(1)`` variables without imposing an arbitrary normalization or weak exogeneity restriction. This page documents `test_johansen`, which implements Johansen's full-information maximum likelihood reduced-rank trace and maximum-eigenvalue tests across deterministic Cases 1 through 5.

```@setup johansen_cointegration
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(202621)

den = load_example(:denmark)
Y_den = hcat(to_vector(den, "LRM"),
             to_vector(den, "LRY"),
             to_vector(den, "IBO"),
             to_vector(den, "IDE"))
```

## Syntax

```julia
# System reduced-rank cointegration test (Johansen Cases 1..5)
r_joh = test_johansen(Y, p; trend=:constant, alpha=0.05)
```

## Quick Start

Estimate the cointegrating rank of the canonical Danish quarterly money-demand system (`:denmark`: log real money `LRM`, log real income `LRY`, bond yield `IBO`, and deposit rate `IDE`) with lag order `p = 2` and a restricted constant inside the cointegrating space:

```@example johansen_cointegration
r_joh = test_johansen(Y_den, 2; trend=:constant, alpha=0.05)
report(r_joh)
```

Compare against an unrestricted constant specification (Case 3, allowing linear drift in the level series):

```@example johansen_cointegration
r_joh_c3 = test_johansen(Y_den, 2; trend=:unrestricted_constant, alpha=0.05)
report(r_joh_c3)
```

## Model Specification

Writing an ``n``-dimensional ``\text{VAR}(p)`` in Vector Error Correction form with impact matrix ``\Pi = \alpha\beta'`` of rank ``r \in \{0, 1, \dots, n\}`` [johansen1991](@cite), [johansen1995](@cite):

```math
\Delta Y_t = \Pi Y_{t-1} + \sum_{j=1}^{p-1} \Gamma_j \Delta Y_{t-j} + \Phi D_t + \varepsilon_t, \qquad \varepsilon_t \sim \text{i.i.d. }\mathcal{N}(0, \Sigma)
```

where:
- ``Y_t \in \mathbb{R}^n`` collects the ``I(1)`` endogenous variables (`T × n` matrix `Y`)
- ``\beta \in \mathbb{R}^{n \times r}`` contains the ``r`` cointegrating vectors and ``\alpha \in \mathbb{R}^{n \times r}`` holds the error-correction adjustment speeds
- ``\Gamma_1, \dots, \Gamma_{p-1}`` govern short-run dynamics and ``\Phi D_t`` encodes the deterministic specification (Cases 1–5)

Concentrating out ``\Delta Y_{t-1}, \dots, \Delta Y_{t-p+1}`` and unrestricted deterministic terms yields auxiliary residual matrices ``R_{0t}`` and ``R_{1t}`` with product-moment matrices ``S_{ij} = T_{\text{eff}}^{-1}\sum_{t} R_{it} R_{jt}'``. Solving the canonical-correlation eigenproblem ``|\lambda S_{11} - S_{10} S_{00}^{-1} S_{01}| = 0`` yields ordered eigenvalues ``1 > \hat{\lambda}_1 \ge \dots \ge \hat{\lambda}_n \ge 0``, from which the trace test (``H_0\colon \operatorname{rank}(\Pi) \le r`` vs ``\operatorname{rank}(\Pi) > r``) and maximum-eigenvalue test (``H_0\colon \operatorname{rank}(\Pi) = r`` vs ``r + 1``) follow:

```math
\lambda_{\text{trace}}(r) = -T_{\text{eff}} \sum_{i=r+1}^{n} \ln(1 - \hat{\lambda}_i), \qquad \lambda_{\max}(r) = -T_{\text{eff}} \ln(1 - \hat{\lambda}_{r+1})
```

where:
- ``T_{\text{eff}} = T - p`` is the effective sample length after lag conditioning
- ``\hat{\lambda}_i`` is the ``i``-th largest squared canonical correlation between ``\Delta Y_t`` and ``Y_{t-1}``
- ``r \in \{0, \dots, n - 1\}`` is tested sequentially upward until the first non-rejection at significance level `alpha`

## Empirical Usage

### Deterministic Specification Sensitivity

Selecting the deterministic case is economically consequential because constants and trends enter either exclusively inside the cointegrating equilibrium or unrestrictedly into the drift of levels [johansen_juselius1990](@cite). The five supported `trend` tokens map directly to Johansen Cases 1–5: `:none` (Case 1, zero mean), `:constant` (Case 2, restricted constant inside ``\beta' Y_{t-1}``), `:unrestricted_constant` (Case 3, linear drift in levels), `:trend` (Case 4, restricted linear trend in the cointegrating relation), and `:unrestricted_trend` (Case 5, quadratic drift). Evaluating Case 4 on `:denmark` checks whether allowing a deterministic trend in money velocity alters the rank decision:

```@example johansen_cointegration
r_joh_c4 = test_johansen(Y_den, 2; trend=:trend, alpha=0.05)
report(r_joh_c4)
```

Across Cases 2, 3, and 4 on the Danish money-demand dataset [johansen_juselius1990](@cite), the trace test rejects ``r = 0`` cleanly at the 5% level and identifies a stable long-run money-demand equilibrium.

### Cointegrating Vector Normalization

The `eigenvectors` matrix stores the maximum-likelihood cointegrating vectors column by column, ordered by descending eigenvalue, and `adjustment` stores the corresponding error-correction loadings ``\hat{\alpha}``. Passing the estimated rank directly to `estimate_vecm` fits the full Vector Error Correction Model with standard errors and likelihood-ratio restriction tests ([Vector Error Correction Models](@ref vecm)):

```@example johansen_cointegration
vecm_den = estimate_vecm(Y_den, 2; rank=r_joh.rank, deterministic=:constant)
report(vecm_den)
```

The normalized first cointegrating relation matches the classic empirical money-demand elasticity in [johansen_juselius1990](@cite): real money demand rises roughly one-for-one with real income and falls with the spread between bond and deposit yields.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `trend` | `Union{Symbol,Int}` | `:constant` | Deterministic specification: `:none` (`1`), `:constant` (`2`), `:unrestricted_constant` (`3`), `:trend` (`4`), or `:unrestricted_trend` (`5`). |
| `alpha` | `Real` | `0.05` | Significance level (`0.01`, `0.05`, or `0.10`) applied sequentially to select `JohansenResult.rank`. |

## Stored Results

| Result Type | Key Fields | Accessors |
|---|---|---|
| `JohansenResult{T}` | `trace_stats::Vector{T}`, `trace_pvalues::Vector{T}`, `max_eigen_stats::Vector{T}`, `max_eigen_pvalues::Vector{T}`, `rank::Int`, `eigenvectors::Matrix{T}`, `adjustment::Matrix{T}`, `eigenvalues::Vector{T}`, `critical_values_trace::Matrix{T}`, `critical_values_max::Matrix{T}`, `deterministic::Symbol`, `lags::Int`, `nobs::Int` | `report`, `pvalue` (minimum trace p-value), `nobs`, `dof`, `Tables.columntable` |

## Methodology

### Reduced-Rank Eigenvalue Computation

`test_johansen` solves the auxiliary regressions via QR decomposition, forms the symmetric canonical matrix ``S_{11}^{-1/2} S_{10} S_{00}^{-1} S_{01} S_{11}^{-1/2}`` via symmetric eigendecomposition of ``S_{11}``, and recovers ``\hat{\beta}`` normalized to ``\hat{\beta}' S_{11} \hat{\beta} = I`` together with ``\hat{\alpha} = S_{01}\hat{\beta}``. Asymptotic critical values follow Osterwald-Lenum tables across Cases 1–5, and approximate p-values use the Gamma-distribution moment match to the trace and maximum-eigenvalue functional limits [johansen1995](@cite), [lutkepohl2005](@cite).

### Trace Versus Maximum Eigenvalue Inference

When trace and maximum-eigenvalue tests disagree in finite samples, [lutkepohl2005](@cite) recommends the sequential trace test for rank determination because it exhibits superior robustness to non-normal skewness and excess kurtosis while jointly testing all remaining ``n - r`` unit roots [hamilton1994](@cite).

### Error Diagnostics

- `ArgumentError`: raised when `p < 1`, `size(Y, 2) < 2`, `trend` is not a valid Case 1–5 symbol or integer, `alpha` is outside `(0, 1)`, non-finite values appear in `Y`, or the effective sample `T - p` is too small for the number of estimated parameters.
- `SingularSystemError <: MacroModelError`: raised when singular-value checks on ``R_0`` or ``R_1`` detect exact column collinearity or constant series, preventing spurious unit eigenvalues.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Single-Equation Cointegration Tests](@ref residual_cointegration), [Regime-Shift Cointegration Tests](@ref regime_shift_cointegration), [Panel Cointegration Tests](@ref panel_cointegration), [Vector Error Correction Models](@ref vecm), [Hypothesis Testing API](@ref api_teststat).
