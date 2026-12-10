# [Multiple Structural Break Dating](@id multiple_break_dating)

Macroeconomic series spanning several decades frequently undergo more than one structural shift, such as the onset of the Great Inflation, the Volcker disinflation, or the post-2008 growth slowdown. This page documents `test_bai_perron`, which estimates the globally optimal number and timing of multiple unknown structural breaks via dynamic programming alongside simultaneous ``\sup F(l)`` tests, sequential ``\sup F(l + 1 \mid l)`` tests, information criteria, and break-date confidence intervals.

```@setup multiple_break_dating
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(202632)

# Benchmark 1: Annual Nile River flow at Aswan (1871..1970, classic 1898 regime shift)
nile = load_example(:nile)
y_nile = to_vector(nile)
X_nile = ones(length(y_nile), 1)
nile_dates = [string(1870 + t) for t in 1:length(y_nile)]

# Benchmark 2: Quarterly U.S. CPI inflation (FRED-QD) across multiple monetary regimes
qd = load_example(:fred_qd)
cpi = filter(!isnan, to_vector(qd, "CPIAUCSL"))
infl = 400.0 .* diff(log.(cpi))
X_infl = ones(length(infl), 1)
infl_dates = ["$(1959 + t ÷ 4)Q$(mod1(t + 1, 4))" for t in 1:length(infl)]
```

## Syntax

```julia
# Globally optimal multiple structural break estimation and testing
r_bp = test_bai_perron(y, X;
    max_breaks=5,
    trimming=0.15,
    criterion=:bic,
    conf_level=DEFAULT_CI_MACRO,
    dates=nothing)
```

## Quick Start

Identify the structural regime shift in annual Nile River flow (`:nile`, 1871–1970) using `test_bai_perron` with BIC model selection:

```@example multiple_break_dating
r_bp_nile = test_bai_perron(y_nile, X_nile; max_breaks=3, trimming=0.15,
                            criterion=:bic, dates=nile_dates)
report(r_bp_nile)
```

Estimate multiple inflation regimes in postwar U.S. quarterly CPI inflation from FRED-QD [mccracken_ng2020](@cite):

```@example multiple_break_dating
r_bp_infl = test_bai_perron(infl, X_infl; max_breaks=4, trimming=0.15,
                            criterion=:bic, dates=infl_dates)
report(r_bp_infl)
```

## Model Specification

Consider a linear regression with ``m`` unknown structural breaks partitioning the sample ``1, \dots, n`` into ``m + 1`` regimes separated by integer break dates ``1 < T_1 < T_2 < \dots < T_m < n`` [bai_perron1998](@cite):

```math
y_t = x_t' \beta_j + u_t, \qquad t = T_{j-1} + 1, \dots, T_j, \qquad j = 1, \dots, m + 1
```

where:
- ``T_0 = 0`` and ``T_{m+1} = n`` anchor the sample endpoints and each segment satisfies minimum length ``T_j - T_{j-1} \ge h = \max(k + 1, \lceil \text{trimming}\cdot n\rceil)``
- ``\beta_j \in \mathbb{R}^k`` is the regime-specific OLS coefficient vector in segment ``j``
- ``(\hat{T}_1, \dots, \hat{T}_m) = \arg\min_{(T_1, \dots, T_m)} \sum_{j=1}^{m+1} \text{SSR}_j(T_{j-1}+1, T_j)`` minimizes total partitioned sum of squared residuals globally

To test ``H_0\colon m = 0`` against ``l`` breaks and sequentially test ``l`` breaks against ``l + 1`` breaks, [bai_perron1998](@cite), [bai_perron2003](@cite) form the simultaneous ``\sup F(l)`` statistic, the sequential ``\sup F(l + 1 \mid l)`` statistic, and the BIC and modified Schwarz (LWZ) selection criteria:

```math
\sup F(l) = \frac{n - (l + 1)k}{l k}\cdot \frac{\text{SSR}_0 - \text{SSR}(l)}{\text{SSR}(l)}, \qquad \text{LWZ}(l) = n\ln\!\left(\frac{\text{SSR}(l)}{n}\right) + p_l \cdot 0.299\,(\ln n)^{2.1}
```

where:
- ``\text{SSR}_0`` is the full-sample zero-break sum of squared residuals and ``\text{SSR}(l)`` is the globally optimal ``l``-break SSR
- ``p_l = (l + 1)k + l`` counts the regime slope parameters plus estimated break dates
- ``\text{BIC}(l) = n\ln(\text{SSR}(l)/n) + p_l \ln n`` penalizes additional breaks less heavily than ``\text{LWZ}(l)``

## Empirical Usage

### Information Criterion Comparison

In persistent macroeconomic time series, standard BIC can occasionally select extra short-lived regimes, whereas the Liu–Wu–Zidek modified Schwarz criterion (`criterion=:lwz`) applies a steeper ``(\ln n)^{2.1}`` penalty recommended by [bai_perron2003](@cite) when errors exhibit serial correlation. Comparing `:lwz` against `:bic` on postwar U.S. CPI inflation highlights which monetary-policy regime shifts survive the stricter penalty:

```@example multiple_break_dating
r_bp_lwz = test_bai_perron(infl, X_infl; max_breaks=4, trimming=0.15,
                           criterion=:lwz, dates=infl_dates)
report(r_bp_lwz)
```

### Confidence Level Sensitivity for Break Dates

Each estimated break date ``\hat{T}_j`` carries an asymptotic confidence interval stored in `break_cis` constructed at coverage probability `conf_level` (default `DEFAULT_CI_MACRO = 0.68`). Widening coverage to 90% (`conf_level=0.90`) quantifies dating uncertainty around the 1898 Aswan Nile flow shift:

```@example multiple_break_dating
r_bp_90 = test_bai_perron(y_nile, X_nile; max_breaks=3, trimming=0.15,
                          criterion=:bic, conf_level=0.90, dates=nile_dates)
report(r_bp_90)
```

The Nile confidence interval tightly brackets 1898–1899, while the regime intercepts capture the permanent drop from roughly 1,098 to 850 (``10^8\,\text{m}^3``) following the Aswan Low Dam impoundment.

### Trimming Grid Selection

The trimming parameter `trimming` controls both the minimum segment length ``h = \max(k + 1, \lceil\text{trimming}\cdot n\rceil)`` and the maximum feasible number of breaks ``\lfloor n/h\rfloor - 1``. Using tabulated trimming values (`0.05`, `0.10`, `0.15`, `0.20`, `0.25`) guarantees exact lookup in Bai–Perron critical-value tables [bai_perron2003](@cite). Lowering `trimming=0.10` on U.S. inflation permits shorter regimes when investigating recent inflation episodes:

```@example multiple_break_dating
r_bp_t10 = test_bai_perron(infl, X_infl; max_breaks=5, trimming=0.10,
                           criterion=:lwz, dates=infl_dates)
report(r_bp_t10)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `max_breaks` | `Int` | `5` | Maximum number of structural breaks evaluated (`>= 1`; automatically capped at ``\lfloor n/h\rfloor - 1``). |
| `trimming` | `Real` | `0.15` | Minimum fraction of observations per regime (tabulated at `0.05`, `0.10`, `0.15`, `0.20`, `0.25`). |
| `criterion` | `Symbol` | `:bic` | Information criterion selecting `n_breaks`: `:bic` (Schwarz) or `:lwz` (modified Schwarz). |
| `conf_level` | `Real` | `0.68` (`DEFAULT_CI_MACRO`) | Confidence level in ``(0, 1)`` for break-date confidence intervals `break_cis`. |
| `dates` | `Union{Nothing,Vector{String}}` | `nothing` | Optional observation date labels displayed alongside break indices and confidence intervals. |

## Stored Results

| Result Type | Key Fields | Accessors |
|---|---|---|
| `BaiPerronResult{T}` | `n_breaks::Int`, `break_dates::Vector{Int}`, `break_cis::Vector{Tuple{Int,Int}}`, `regime_coefs::Vector{Vector{T}}`, `regime_ses::Vector{Vector{T}}`, `supf_stats::Vector{T}`, `supf_pvalues::Vector{T}`, `sequential_stats::Vector{T}`, `sequential_pvalues::Vector{T}`, `bic_values::Vector{T}`, `lwz_values::Vector{T}`, `trimming::T`, `nobs::Int`, `conf_level::T`, `dates::Union{Nothing,Vector{String}}` | `report`, `pvalue` (minimum `supf_pvalues`), `nobs`, `dof`, `Tables.columntable` |

## Methodology

### Dynamic Programming Algorithm

Exhaustive search over ``\binom{n}{m}`` break configurations grows as ``O(n^m)``. Following [bai_perron2003](@cite), `test_bai_perron` precomputes the upper-triangular table of segment OLS sums of squared residuals ``\text{SSR}(i, j)`` for all valid segments ``j - i + 1 \ge h`` and solves the optimal ``m``-break partition via Bellman recursion in ``O(m n^2)`` operations. This guarantees the global SSR minimizer for every ``l = 1, \dots, \text{max\_breaks}``.

### Break-Date Confidence Intervals

Once the optimal partition is selected, each break date ``\hat{T}_j`` receives an asymptotic confidence interval computed from the shrinkage-rate scaling of [bai_perron1998](@cite) using adjacent regime coefficient jumps ``\hat{\beta}_{j+1} - \hat{\beta}_j`` and local residual variance estimates, generalizing the single-break framework of [andrews1993](@cite), [andrews_ploberger1994](@cite), and [hansen1997](@cite).

### Error Diagnostics

- `ArgumentError`: raised when `length(y) < 20`, `size(X, 1) != length(y)`, `max_breaks < 1`, `criterion` is not `:bic` or `:lwz`, or `conf_level` lies outside `(0, 1)`.
- When `trimming` implies `floor(Int, n / h) - 1 < 1`, `test_bai_perron` returns a clean 0-break `BaiPerronResult` without failing.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Parameter Instability Tests](@ref parameter_stability), [Break-Robust Unit Root Tests](@ref break_unit_root), [Regime-Shift Cointegration Tests](@ref regime_shift_cointegration), [Explosive Bubble Detection](@ref explosive_bubbles), [Hypothesis Testing API](@ref api_teststat).
