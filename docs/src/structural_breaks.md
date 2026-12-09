# [Structural Break & Stability Tests](@id structural_breaks)

Parameter instability invalidates full-sample inference, biases impulse responses, and degrades out-of-sample forecasts. This page covers known-date Chow tests and recursive-residual stability diagnostics on linear regressions (`test_chow`, `recursive_residuals`, `test_cusum`, `test_cusumsq`), unknown single-break supremum and average tests (`test_andrews`), globally optimal multiple-break estimation and sequential testing (`test_bai_perron`), martingale score-fluctuation stability tests for volatility models (`test_nyblom`), and factor-loading break tests (`test_factor_break`).

```@setup struct_breaks
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(202603)

# Linear regression with a single slope break at t = 50
T = 100
x = randn(rng, T)
X = hcat(ones(T), x)
y = [t <= 50 ? 1.0 + 1.0 * x[t] : 1.0 + 3.0 * x[t] for t in 1:T] .+ 0.5 .* randn(rng, T)
m_ols = estimate_reg(y, X; varnames=["const", "x"])

# Two-break mean-shift series (breaks at t = 35 and t = 70)
y_2brk = vcat(0.4 .* randn(rng, 35),
              2.5 .+ 0.4 .* randn(rng, 35),
              -1.0 .+ 0.4 .* randn(rng, 30))
X_const = ones(T, 1)

# Compact GARCH(1,1) return series for Nyblom parameter stability
T_vol = 120
r_vol = zeros(T_vol)
h_vol = zeros(T_vol)
h_vol[1] = 0.05 / (1.0 - 0.10 - 0.80)
for t in 2:T_vol
    h_vol[t] = 0.05 + 0.10 * r_vol[t - 1]^2 + 0.80 * h_vol[t - 1]
    r_vol[t] = sqrt(h_vol[t]) * randn(rng)
end
m_garch = estimate_garch(r_vol, 1, 1)

# Compact factor panel (T = 80, N = 12, r = 2) with loading break at t = 40
T_f, N_f = 80, 12
F_true = randn(rng, T_f, 2)
Lam1 = randn(rng, N_f, 2)
Lam2 = copy(Lam1)
Lam2[1:6, :] .+= 1.8
X_fac = vcat(F_true[1:40, :] * Lam1', F_true[41:end, :] * Lam2') .+ 0.5 .* randn(rng, T_f, N_f)
```

## Syntax

```julia
# Known break dates & recursive-residual stability (RegModel)
r_chow = test_chow(m::RegModel, break_index; type=:breakpoint, alpha=0.05)
w      = recursive_residuals(m::RegModel)
r_cus  = test_cusum(m::RegModel; alpha=0.05)
r_csq  = test_cusumsq(m::RegModel; alpha=0.05)

# Unknown single structural break (Andrews 1993; Andrews-Ploberger 1994)
r_and  = test_andrews(y, X; test=:supwald, trimming=0.15, dates=nothing)

# Multiple unknown structural breaks (Bai-Perron 1998, 2003)
r_bp   = test_bai_perron(y, X; max_breaks=5, trimming=0.15, criterion=:bic,
                         conf_level=DEFAULT_CI_MACRO, dates=nothing)

# Martingale parameter stability on volatility MLEs (Nyblom 1989; Hansen 1992)
r_nyb  = test_nyblom(m::AbstractVolatilityModel)

# Factor-model loading instability
r_fb   = test_factor_break(X, r; method=:breitung_eickmeier, trimming=0.15, nsim=0, nboot=2000)
r_fb   = test_factor_break(fm::FactorModel; method=:breitung_eickmeier, trimming=0.15)
r_fb   = test_factor_break(X; method=:chen_dolado_gonzalo)
```

## Quick Start

Test for an unknown single structural break in `y = Xβ + u` with `test_andrews` and display the full table:

```@example struct_breaks
r_and = test_andrews(y, X; test=:supwald, trimming=0.15)
report(r_and)
```

Estimate the number and dates of multiple structural shifts simultaneously with `test_bai_perron`:

```@example struct_breaks
r_bp = test_bai_perron(y_2brk, X_const; max_breaks=3, trimming=0.15, criterion=:bic)
report(r_bp)
```

Confirm a pre-specified split on the fitted OLS model `m_ols` with `test_chow` and inspect recursive-residual stability via `test_cusum` and `test_cusumsq`:

```@example struct_breaks
r_chow = test_chow(m_ols, 50; type=:breakpoint)
r_cus  = test_cusum(m_ols; alpha=0.05)
r_csq  = test_cusumsq(m_ols; alpha=0.05)
(chow_F = round(r_chow.statistic; digits=2), chow_p = round(r_chow.pvalue; digits=4),
 cusum_crossed = r_cus.crossed, cusum_first = r_cus.first_crossing,
 cusumsq_crossed = r_csq.crossed, cusumsq_first = r_csq.first_crossing)
```

## Specification & Usage

### Known Break Dates & Recursive-Residual Stability

When a candidate regime date ``b`` (or sorted vector of ``m`` dates) is fixed *ex ante*, `test_chow` [chow1960](@cite) partitions the sample into ``m + 1`` sub-samples (`type=:breakpoint`) or tests out-of-sample predictive failure (`type=:forecast`). Without naming a date, `recursive_residuals` computes standardized one-step-ahead forecast errors ``w_t`` via rank-one Sherman–Morrison updates [brown_durbin_evans1975](@cite), feeding `test_cusum` (sensitive to systematic drift) and `test_cusumsq` (sensitive to abrupt variance shifts, using Edgerton–Wells critical bands [edgerton_wells1994](@cite)):

```math
F_{\text{Chow}} = \frac{(\text{SSR}_r - \text{SSR}_u)/(k m)}{\text{SSR}_u / (n - k(m + 1))}, \qquad W_t = \frac{1}{\hat{\sigma}_w}\sum_{j=k+1}^{t} w_j, \qquad S_t = \frac{\sum_{j=k+1}^{t} w_j^2}{\sum_{j=k+1}^{n} w_j^2}
```

where:
- ``\text{SSR}_r`` is the pooled OLS sum of squared residuals and ``\text{SSR}_u = \sum_{s=1}^{m+1} \text{SSR}_s`` sums the unconstrained sub-sample SSRs
- ``w_t = (y_t - x_t' b_{t-1}) / \sqrt{1 + x_t'(X_{t-1}'X_{t-1})^{-1}x_t}`` for ``t = k+1, \dots, n`` are i.i.d. ``\mathcal{N}(0, \sigma^2)`` under stability
- ``W_t`` is compared against the straight-line envelope ``\pm a\sqrt{n-k}\big(1 + 2(t-k)/(n-k)\big)`` and ``S_t`` against ``(t-k)/(n-k) \pm c_0``

```@example struct_breaks
r_fc = test_chow(m_ols, 85; type=:forecast)
report(r_cus)
```

```@example struct_breaks
(forecast_F = round(r_fc.statistic; digits=2),
 forecast_p = round(r_fc.pvalue; digits=4),
 n_rec_resid = length(recursive_residuals(m_ols)))
```

`test_chow` with `type=:forecast` remains valid even when the post-break holdout segment contains fewer observations than parameters ``k``, whereas `type=:breakpoint` requires at least ``k`` observations per segment.

### Unknown Single & Multiple Structural Breaks

Testing an unknown break date introduces a nuisance parameter ``\tau \in [\pi, 1 - \pi]`` identified only under the alternative, so standard ``\chi^2`` critical values severely over-reject. `test_andrews` evaluates Wald, LR, or LM statistics across every trimmed date and aggregates them into nine test variants—supremum (`:supwald`, `:suplr`, `:suplm` [andrews1993](@cite)), exponential average (`:expwald`, `:explr`, `:explm`), and simple average (`:meanwald`, `:meanlr`, `:meanlm` [andrews_ploberger1994](@cite)):

```math
\sup F = \sup_{\tau \in [\pi, 1-\pi]} F(\tau), \qquad \exp F = \ln\!\left(\frac{1}{|\mathcal{T}|}\sum_{\tau \in \mathcal{T}} \exp\!\Big(\tfrac{1}{2} F(\tau)\Big)\right), \qquad \text{mean}\, F = \frac{1}{|\mathcal{T}|}\sum_{\tau \in \mathcal{T}} F(\tau)
```

where:
- ``F(\tau)`` is the point-by-point Wald, LR, or LM test statistic at candidate break fraction ``\tau = t_b / n``
- ``\pi = \text{trimming}`` (default `0.15`) restricts the break grid ``\mathcal{T}`` away from sample endpoints
- Asymptotic p-values follow the Hansen [hansen1997](@cite) response surface for ``k`` breaking parameters

For multiple unknown breaks, `test_bai_perron` [bai_perron1998](@cite), [bai_perron2003](@cite) minimizes total partitioned SSR globally over ``m = 1, \dots, \text{max\_breaks}`` segments via ``O(n^2)`` dynamic programming, computes simultaneous ``\sup F(l)`` and sequential ``\sup F(l + 1 \mid l)`` statistics, selects the break count by `:bic` or `:lwz`, and constructs asymmetric break-date confidence intervals at `conf_level`.

```@example struct_breaks
r_exp = test_andrews(y, X; test=:expwald, trimming=0.15)
r_avg = test_andrews(y, X; test=:meanlm, trimming=0.15)
(sup_break = r_and.break_index, sup_stat = round(r_and.statistic; digits=2),
 exp_stat = round(r_exp.statistic; digits=2), exp_p = round(r_exp.pvalue; digits=4),
 mean_lm = round(r_avg.statistic; digits=2),
 bp_dates = r_bp.break_dates, bp_cis = r_bp.break_cis,
 bp_regimes = [round(c[1]; digits=2) for c in r_bp.regime_coefs])
```

`test_andrews` pinpoints the single slope break at ``t = 50`` across all three functionals, while `test_bai_perron` recovers both mean shifts near ``t = 35`` and ``t = 70`` together with regime intercepts close to the true values ``(0.0, 2.5, -1.0)``.

### Volatility Parameter Stability & Factor-Model Loading Breaks

For maximum-likelihood volatility models (`ARCHModel`, `GARCHModel`, `EGARCHModel`, `GJRGARCHModel`, `IGARCHModel`, `CGARCHModel`, `APARCHModel`, `FIGARCHModel`, `FIEGARCHModel`, `GARCHMIDASModel`), `test_nyblom` [nyblom1989](@cite), [hansen1992_instability](@cite) tests constant parameters against martingale random-walk drift using per-observation scores ``s_t = \nabla_\theta \ell_t(\hat{\theta})``. For large-``N`` factor panels, `test_factor_break` detects breaks in factor loadings ``\Lambda`` via pooled per-series sup-LM statistics (`:breitung_eickmeier` [breitung_eickmeier2011](@cite)), big-break factor regression sup-LM (`:chen_dolado_gonzalo` [chen_dolado_gonzalo2014](@cite)), or pooled sup-Wald statistics (`:han_inoue` [han_inoue2015](@cite)):

```math
L_i = \frac{1}{n V_{ii}}\sum_{t=1}^{n}\left(\sum_{j=1}^{t}\tilde{s}_{j,i}\right)^2, \qquad L_C = \frac{1}{n}\sum_{t=1}^{n} \hat{S}_t' V^{-1} \hat{S}_t, \qquad M = \max_{i=1,\dots,N}\sup_{\tau \in [\pi, 1-\pi]} \text{LM}_i(\tau)
```

where:
- ``\tilde{s}_t = s_t - \bar{s}`` is the centered score vector at the MLE, ``\hat{S}_t = \sum_{j=1}^t \tilde{s}_j`` is its cumulative sum, and ``V = \sum_{t=1}^n \tilde{s}_t \tilde{s}_t'``
- ``L_i`` tests stability of individual parameter ``i`` (5% critical value ``0.470``) and ``L_C`` tests all ``k`` parameters jointly against Hansen's Table 1 critical value
- ``\text{LM}_i(\tau)`` tests loading constancy for series ``i`` at break fraction ``\tau`` conditional on full-sample PCA factors (pooled methods calibrate p-values by simulating the null distribution conditional on ``\hat{F}``, never a naive ``\chi^2`` reference)

```@example struct_breaks
r_nyb = test_nyblom(m_garch)
report(r_nyb)
```

```@example struct_breaks
r_be  = test_factor_break(X_fac, 2; method=:breitung_eickmeier, nsim=40, nboot=40)
r_cdg = test_factor_break(X_fac; method=:chen_dolado_gonzalo)
r_hi  = test_factor_break(X_fac, 2; method=:han_inoue, nsim=40, nboot=40)
report(r_be)
```

```@example struct_breaks
(cdg_stat = round(r_cdg.statistic; digits=2), cdg_p = round(r_cdg.pvalue; digits=4),
 cdg_break = r_cdg.break_date,
 hi_stat = round(r_hi.statistic; digits=2), hi_p = round(r_hi.pvalue; digits=4),
 hi_break = r_hi.break_date)
```

On the stationary GARCH(1,1) sample `m_garch`, `test_nyblom` does not reject stability (both joint ``L_C`` and every individual ``L_i`` remain below their 5% critical values). On `X_fac`, `:breitung_eickmeier` and `:han_inoue` reject loading stability at the 5% level with break index 40 (and `:chen_dolado_gonzalo` flags the break near index 39 at the 10% level); for the two pooled methods, `series_statistics` and `series_break_dates` pinpoint which cross-sectional series shifted.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `type` | `Symbol` | `:breakpoint` | Chow test mode in `test_chow`: `:breakpoint` (sub-sample coefficient equality) or `:forecast` (predictive failure). |
| `alpha` | `Real` | `0.05` | Significance level for `test_chow`, `test_cusum` (`0.01`/`0.05`/`0.10`), and `test_cusumsq` (`0.01`/`0.02`/`0.05`/`0.10`/`0.20`). |
| `test` | `Symbol` | `:supwald` | Andrews / Andrews–Ploberger variant: `:supwald`, `:suplr`, `:suplm`, `:expwald`, `:explr`, `:explm`, `:meanwald`, `:meanlr`, `:meanlm`. |
| `trimming` | `Real` | `0.15` | Endpoint trimming fraction in ``(0, 0.5)`` for `test_andrews`, `test_bai_perron`, and `test_factor_break`. |
| `max_breaks` | `Int` | `5` | Maximum number of structural breaks considered in `test_bai_perron`. |
| `criterion` | `Symbol` | `:bic` | Information criterion for break-count selection in `test_bai_perron`: `:bic` or `:lwz` (modified Schwarz). |
| `conf_level` | `Real` | `0.68` (`DEFAULT_CI_MACRO`) | Confidence level in ``(0, 1)`` for Bai–Perron break-date intervals `break_cis`. |
| `dates` | `Union{Nothing,Vector{String}}` | `nothing` | Optional date labels attached to `AndrewsResult` and `BaiPerronResult`. |
| `method` | `Symbol` | `:breitung_eickmeier` (`:chen_dolado_gonzalo` when `r` omitted) | Factor-break test in `test_factor_break`: `:breitung_eickmeier`, `:chen_dolado_gonzalo`, or `:han_inoue`. |
| `nsim` | `Int` | `0` | Null simulation draws for pooled `test_factor_break` (`0` selects `clamp(100N, 2000, 20000)`). |
| `nboot` | `Int` | `2000` | Secondary bootstrap replication count for pooled `test_factor_break` null calibration. |
| `seed` | `Integer` | method-specific fixed seed | Reproducible RNG seed for `:breitung_eickmeier` and `:han_inoue` null simulations. |

## Stored Results

| Result Type | Key Fields | Accessors & Reporting |
|---|---|---|
| `RegDiagnosticResult{T}` (`test_chow`) | `test_name`, `h0`, `statistic`, `pvalue`, `df` (`(df1, df2)`), `aux_r2`, `n` | `report`, `pvalue`, `nobs`, `Tables.columntable` |
| `StabilityResult{T}` (`test_cusum`, `test_cusumsq`) | `kind`, `tindex`, `stat_path`, `upper`, `lower`, `crossed::Bool`, `first_crossing`, `level`, `recursive_resid`, `n`, `k` | `report`, `plot_result`, `nobs` |
| `AndrewsResult{T}` | `statistic`, `pvalue`, `break_index`, `break_fraction`, `test_type`, `critical_values`, `stat_sequence`, `trimming`, `nobs`, `n_params`, `dates` | `report`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `BaiPerronResult{T}` | `n_breaks`, `break_dates`, `break_cis`, `regime_coefs`, `regime_ses`, `supf_stats`, `supf_pvalues`, `sequential_stats`, `sequential_pvalues`, `bic_values`, `lwz_values`, `trimming`, `nobs`, `conf_level`, `dates` | `report`, `pvalue` (min `supf_pvalues`), `nobs`, `dof`, `Tables.columntable` |
| `NyblomTestResult{T}` | `individual`, `joint`, `k`, `cv_individual`, `cv_joint`, `param_names` | `report`, `dof`, `Tables.columntable` |
| `FactorBreakResult{T}` | `statistic`, `pvalue`, `break_date`, `method`, `n_factors`, `nobs`, `n_vars`, `series_statistics`, `series_break_dates` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |

## Methods & Formulas

- **Dynamic programming & break-date inference**: `test_bai_perron` precomputes the upper-triangular segment SSR table with minimum segment length ``h = \max(k + 1, \lceil \text{trimming}\cdot n\rceil)``, solves the ``m``-break recursion globally, and caps `max_breaks` automatically at ``\lfloor n/h \rfloor - 1`` (returning a 0-break result cleanly if no split is feasible).
- **Exact automatic-differentiation scores**: `test_nyblom` evaluates per-observation log-likelihood Jacobians in each volatility model's unconstrained parameter space via `ForwardDiff.jacobian` (finite differences for fractional FIGARCH/FIEGARCH), guaranteeing accurate cumulative score paths without manual score derivations.
- **Factor-break null calibration**: Because all three `test_factor_break` procedures maximize over an unknown break date, `:chen_dolado_gonzalo` evaluates its HAC sup-LM statistic against Andrews/Hansen critical values (selecting ``r`` via Bai–Ng ``\text{IC}_2`` [bai_ng2002](@cite) when omitted), while `:breitung_eickmeier` and `:han_inoue` simulate the exact conditional-on-``\hat{F}`` supremum null distribution.
- **Typed error guards**: Out-of-range break indices, segments with fewer than ``k`` observations under `type=:breakpoint`, unsupported `alpha` or `test`/`method` tokens, missing `r` for `:breitung_eickmeier`/`:han_inoue`, or short samples (`n < 20` for Andrews/Bai–Perron, `T < 30` for factor breaks) raise descriptive `ArgumentError`s.

## References

- [andrews1993](@cite)
- [andrews_ploberger1994](@cite)
- [bai_ng2002](@cite)
- [bai_perron1998](@cite)
- [bai_perron2003](@cite)
- [breitung_eickmeier2011](@cite)
- [brown_durbin_evans1975](@cite)
- [chen_dolado_gonzalo2014](@cite)
- [chow1960](@cite)
- [edgerton_wells1994](@cite)
- [han_inoue2015](@cite)
- [hansen1992_instability](@cite)
- [hansen1997](@cite)
- [nyblom1989](@cite)

**See also:** [Unit Root, Long-Memory & Bubble Tests](@ref unit_root), [Cointegration Tests](@ref cointegration_tests), [Residual, Normality & Specification Diagnostics](@ref specification_diagnostics), [Linear Regression, IV & Systems](@ref linear_iv_systems), [Volatility & Stochastic Volatility](@ref volatility), [Factor Models & FAVAR](@ref factor_favar), [API Reference](@ref api_page).
