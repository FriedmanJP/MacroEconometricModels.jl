# [Parameter Instability Tests](@id parameter_stability)

Structural breaks in regression slopes, volatility dynamics, or factor loadings bias full-sample parameter estimates and invalidate standard inference. This page documents known-date Chow tests (`test_chow`), recursive-residual CUSUM stability tests (`recursive_residuals`, `test_cusum`, `test_cusumsq`), unknown single-break supremum and average tests (`test_andrews`), score-fluctuation stability tests for volatility models (`test_nyblom`), and factor-loading break tests (`test_factor_break`).

```@setup parameter_stability
using MacroEconometricModels, Dates, Statistics

# Quarterly U.S. Okun's-law regression on FRED-QD (1959Q2..2025Q3)
qd = load_example(:fred_qd)
gdp_raw = to_vector(qd, "GDPC1")
unr_raw = to_vector(qd, "UNRATE")
def_raw = to_vector(qd, "GDPCTPI")
ffr_raw = to_vector(qd, "FEDFUNDS")
valid = .!isnan.(gdp_raw) .& .!isnan.(unr_raw) .& .!isnan.(def_raw) .& .!isnan.(ffr_raw)
gdp_v = gdp_raw[valid]
unr_v = unr_raw[valid]
def_v = def_raw[valid]
ffr_v = ffr_raw[valid]
dts_v = ["$(year(dt))Q$(quarterofyear(dt))" for dt in dates(qd)[valid]]

y_okun = diff(unr_v)
g_gdp  = 400.0 .* diff(log.(gdp_v))
X_okun = hcat(ones(length(y_okun)), g_gdp)
m_okun = estimate_reg(y_okun, X_okun; varnames=["const", "gdp_growth"])
okun_dates = dts_v[2:end]

# Quarterly U.S. Taylor-type monetary-policy rule (1960Q1..2025Q3, T = 263)
pi_yoy = 100.0 .* log.(def_v[5:end] ./ def_v[1:end-4])
y_taylor = ffr_v[5:end]
X_taylor = hcat(ones(length(y_taylor)), pi_yoy, unr_v[5:end])
taylor_dates = dts_v[5:end]

# Daily EUR/USD FX log returns from FRB H.10 (2019..2025, T = 1742) for Nyblom stability
frb = load_example(:frb_daily)
r_eur = 100.0 .* diff(log.(frb[:, "DEXUSEU"]))
m_garch = estimate_garch(r_eur, 1, 1)

# Balanced 20-series U.S. macro panel from FRED-QD transformed to stationarity (T = 265, N = 20)
pvars = ["GDPC1", "PCECC96", "GPDIC1", "GCEC1", "EXPGSC1", "IMPGSC1", "DPIC96",
         "INDPRO", "IPFINAL", "IPCONGD", "IPMAT", "PAYEMS", "USPRIV", "MANEMP",
         "UNRATE", "GDPCTPI", "PCECTPI", "CPIAUCSL", "FEDFUNDS", "GS10"]
qd_fac = apply_tcode(dropna(keep_vars(qd, pvars)))
fac_dates = ["$(year(dt))Q$(quarterofyear(dt))" for dt in dates(qd_fac)]
Z_raw = to_matrix(qd_fac)
X_fac = (Z_raw .- mean(Z_raw; dims=1)) ./ std(Z_raw; dims=1)
```

## Syntax

```julia
# Known break dates and recursive-residual stability on RegModel
r_chow = test_chow(m::RegModel, break_index; type=:breakpoint, alpha=0.05)
w      = recursive_residuals(m::RegModel)
r_cus  = test_cusum(m::RegModel; alpha=0.05)
r_csq  = test_cusumsq(m::RegModel; alpha=0.05)

# Unknown single structural break (Andrews 1993; Andrews and Ploberger 1994)
r_and  = test_andrews(y, X; test=:supwald, trimming=0.15, dates=nothing)

# Volatility MLE parameter stability (Nyblom 1989; Hansen 1992)
r_nyb  = test_nyblom(m::AbstractVolatilityModel)

# Factor-model loading instability
r_fb   = test_factor_break(X, r; method=:breitung_eickmeier, trimming=0.15, nsim=0, nboot=2000)
r_fb   = test_factor_break(fm::FactorModel; method=:breitung_eickmeier, trimming=0.15)
r_fb   = test_factor_break(X; method=:chen_dolado_gonzalo)
```

## Quick Start

Test the U.S. Okun's-law regression for an unknown single structural break with `test_andrews`:

```@example parameter_stability
r_and = test_andrews(y_okun, X_okun; test=:supwald, trimming=0.15, dates=okun_dates)
report(r_and)
```

Evaluate a pre-specified Great Moderation split date (quarter 100, corresponding to 1984Q1) with `test_chow`:

```@example parameter_stability
r_chow = test_chow(m_okun, 100; type=:breakpoint)
report(r_chow)
```

Check parameter constancy of the GARCH(1,1) model fitted to daily EUR/USD returns (`DEXUSEU` from `:frb_daily` [frb_h10_h15](@cite)) with `test_nyblom`:

```@example parameter_stability
r_nyb = test_nyblom(m_garch)
report(r_nyb)
```

## Model Specification

For a linear regression ``y_t = x_t'\beta_t + u_t`` with ``k`` regressors, testing a pre-specified partition into ``m + 1`` regimes yields the exact Chow ``F``-statistic [chow1960](@cite), while recursive one-step-ahead standardized forecast errors ``w_t`` [brown_durbin_evans1975](@cite) form the CUSUM path ``W_t`` and CUSUM-of-squares path ``S_t``:

```math
F_{\text{Chow}} = \frac{(\text{SSR}_r - \text{SSR}_u)/(k m)}{\text{SSR}_u / (n - k(m + 1))}, \qquad W_t = \frac{1}{\hat{\sigma}_w}\sum_{j=k+1}^{t} w_j, \qquad S_t = \frac{\sum_{j=k+1}^{t} w_j^2}{\sum_{j=k+1}^{n} w_j^2}
```

where:
- ``\text{SSR}_r`` is the pooled full-sample sum of squared residuals and ``\text{SSR}_u = \sum_{s=1}^{m+1}\text{SSR}_s`` sums the unconstrained sub-sample SSRs
- ``w_t = (y_t - x_t' b_{t-1}) / \sqrt{1 + x_t'(X_{t-1}'X_{t-1})^{-1}x_t}`` for ``t = k + 1, \dots, n`` are i.i.d. ``\mathcal{N}(0, \sigma^2)`` under stability
- ``W_t`` is bounded by linear significance lines ``\pm a\sqrt{n - k}\big(1 + 2(t - k)/(n - k)\big)`` and ``S_t`` by parallel bands ``(t - k)/(n - k) \pm c_0`` [edgerton_wells1994](@cite)

When the break date ``\tau \in [\pi, 1 - \pi]`` is unknown, `test_andrews` aggregates point-by-point Wald, LR, or LM statistics ``F(\tau)`` into supremum [andrews1993](@cite), exponential-average, and simple-average functionals [andrews_ploberger1994](@cite). For maximum-likelihood volatility models, `test_nyblom` [nyblom1989](@cite), [hansen1992_instability](@cite) tests cumulative centered log-likelihood scores ``\tilde{s}_t = s_t - \bar{s}``, and for large-``N`` factor panels, `test_factor_break` evaluates loading-shift suprema across series:

```math
\sup F = \sup_{\tau \in [\pi, 1 - \pi]} F(\tau), \qquad L_C = \frac{1}{n}\sum_{t=1}^{n}\hat{S}_t' V^{-1} \hat{S}_t, \qquad M = \max_{i=1,\dots,N}\sup_{\tau \in [\pi, 1 - \pi]} \text{LM}_i(\tau)
```

where:
- ``\pi = \text{trimming}`` restricts the candidate break grid ``\mathcal{T}`` away from sample endpoints
- ``\hat{S}_t = \sum_{j=1}^{t}\tilde{s}_j`` is the cumulative score vector and ``V = \sum_{t=1}^{n}\tilde{s}_t \tilde{s}_t'`` is its outer-product matrix
- ``\text{LM}_i(\tau)`` tests constancy of the factor loadings ``\lambda_i`` for series ``i`` conditional on full-sample PCA factors [breitung_eickmeier2011](@cite)

## Empirical Usage

### Recursive Residual Stability Diagnostics

Without committing to a candidate break date *ex ante*, `test_cusum` detects systematic drift in regression coefficients while `test_cusumsq` targets variance shifts (such as the post-1984 decline in macroeconomic volatility). Running both tests alongside the out-of-sample Chow predictive-failure check (`type=:forecast`) on `m_okun`:

```@example parameter_stability
r_cus = test_cusum(m_okun; alpha=0.05)
report(r_cus)
```

```@example parameter_stability
r_csq = test_cusumsq(m_okun; alpha=0.05)
report(r_csq)
```

```@example parameter_stability
r_fc = test_chow(m_okun, length(y_okun) - 12; type=:forecast)
report(r_fc)
```

### Monetary Policy Rule Instability

When breaks may be moderate or gradual rather than abrupt, the Andrews–Ploberger exponential-average statistic (`:expwald`, `:explr`, `:explm`) enjoys higher weighted-average power than `:supwald` [andrews_ploberger1994](@cite). Evaluating `test=:expwald` on a quarterly U.S. Taylor-type policy-rule regression (`FEDFUNDS` on year-over-year `GDPCTPI` inflation and `UNRATE` from `:fred_qd` [mccracken_ng2020](@cite)) tests for secular shifts in monetary-policy reaction coefficients:

```@example parameter_stability
r_exp = test_andrews(y_taylor, X_taylor; test=:expwald, trimming=0.15, dates=taylor_dates)
report(r_exp)
```

### Factor Loading Instability Tests

Large macroeconomic factor panels ([Static Factor Models](@ref static_factors)) can experience shifts in factor loadings ``\Lambda`` across structural regimes such as the Great Moderation or pandemic shock. `test_factor_break` provides three complementary methods: `:breitung_eickmeier` [breitung_eickmeier2011](@cite) (pooled per-series sup-LM), `:chen_dolado_gonzalo` [chen_dolado_gonzalo2014](@cite) (big-break factor-regression sup-LM without pre-specifying ``r``), and `:han_inoue` [han_inoue2015](@cite) (pooled sup-Wald):

```@example parameter_stability
r_be = test_factor_break(X_fac, 2; method=:breitung_eickmeier, nsim=60, nboot=60, dates=fac_dates)
report(r_be)
```

```@example parameter_stability
r_cdg = test_factor_break(X_fac; method=:chen_dolado_gonzalo, dates=fac_dates)
report(r_cdg)
```

```@example parameter_stability
r_hi = test_factor_break(X_fac, 2; method=:han_inoue, nsim=60, nboot=60, dates=fac_dates)
report(r_hi)
```

Applied to the 20-series `:fred_qd` panel, the pooled methods also store per-series sup-statistics (`series_statistics`) and break dates (`series_break_dates`) to isolate which macroeconomic variables experienced the sharpest loading shifts.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `type` | `Symbol` | `:breakpoint` | Chow test mode in `test_chow`: `:breakpoint` (sub-sample coefficient equality) or `:forecast` (out-of-sample predictive failure). |
| `alpha` | `Real` | `0.05` | Significance level for `test_chow`, `test_cusum` (`0.01`/`0.05`/`0.10`), and `test_cusumsq` (`0.01`/`0.02`/`0.05`/`0.10`/`0.20`). |
| `test` | `Symbol` | `:supwald` | Andrews / Andrews–Ploberger variant: `:supwald`, `:suplr`, `:suplm`, `:expwald`, `:explr`, `:explm`, `:meanwald`, `:meanlr`, `:meanlm`. |
| `trimming` | `Real` | `0.15` | Endpoint trimming fraction in ``(0, 0.5)`` for `test_andrews` and `test_factor_break`. |
| `dates` | `Union{Nothing,Vector{String}}` | `nothing` | Optional observation date labels attached to `AndrewsResult` and `FactorBreakResult`. |
| `method` | `Symbol` | `:breitung_eickmeier` (`:chen_dolado_gonzalo` when `r` omitted) | Factor-break test in `test_factor_break`: `:breitung_eickmeier`, `:chen_dolado_gonzalo`, or `:han_inoue`. |
| `nsim` | `Union{Int,Nothing}` | `0` (`:breitung_eickmeier`), `nothing` (`:han_inoue`) | Null simulation draws for pooled `test_factor_break` (`0` selects `clamp(100N, 2000, 20000)` for `:breitung_eickmeier`; `nothing` or `0` uses the analytic Andrews 1993 distribution for `:han_inoue`). |
| `nboot` | `Int` | `2000` | Secondary bootstrap replication count for pooled `test_factor_break` null calibration. |
| `seed` | `Integer` | method-specific fixed seed | Reproducible RNG seed for `:breitung_eickmeier` and `:han_inoue` null simulations. |

## Stored Results

| Result Type | Key Fields | Accessors |
|---|---|---|
| `RegDiagnosticResult{T}` (`test_chow`) | `test_name::String`, `h0::String`, `statistic::T`, `pvalue::T`, `df::Tuple{T,T}`, `aux_r2::T`, `n::Int` | `report`, `pvalue`, `nobs`, `Tables.columntable` |
| `StabilityResult{T}` (`test_cusum`, `test_cusumsq`) | `kind::Symbol`, `tindex::Vector{Int}`, `stat_path::Vector{T}`, `upper::Vector{T}`, `lower::Vector{T}`, `crossed::Bool`, `first_crossing::Union{Int,Nothing}`, `level::T`, `recursive_resid::Vector{T}`, `n::Int`, `k::Int` | `report`, `plot_result`, `nobs` |
| `AndrewsResult{T}` | `statistic::T`, `pvalue::T`, `break_index::Int`, `break_fraction::T`, `test_type::Symbol`, `critical_values::Dict{Int,T}`, `stat_sequence::Vector{T}`, `trimming::T`, `nobs::Int`, `n_params::Int`, `dates::Union{Nothing,Vector{String}}` | `report`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `NyblomTestResult{T}` | `individual::Vector{T}`, `joint::T`, `k::Int`, `cv_individual::T`, `cv_joint::T`, `param_names::Vector{String}` | `report`, `dof`, `Tables.columntable` |
| `FactorBreakResult{T}` | `statistic::T`, `pvalue::T`, `break_date::Union{Int,Nothing}`, `method::Symbol`, `n_factors::Int`, `nobs::Int`, `n_vars::Int`, `series_statistics::Union{Vector{T},Nothing}`, `series_break_dates::Union{Vector{Int},Nothing}` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |

## Methodology

### Response Surface Calibration

For `test_andrews`, asymptotic p-values and critical values across all nine Wald/LR/LM supremum, exponential, and average functionals follow the response surface approximation of [hansen1997](@cite) indexed by the number of breaking parameters ``k`` and trimming fraction ``\pi``. `recursive_residuals` computes rank-one Sherman–Morrison inverse updates cleanly from the initial ``k`` observations [brown_durbin_evans1975](@cite).

### Automatic Differentiation Scores

`test_nyblom` evaluates exact per-observation log-likelihood score vectors in each volatility model's unconstrained optimization space via forward-mode automatic differentiation (with centered finite differences for fractional FIGARCH and FIEGARCH models), producing both individual stability statistics ``L_i`` (5% critical value ``0.470``) and the joint statistic ``L_C`` against Hansen's Table 1 critical values [hansen1992_instability](@cite).

### Factor Supremum Null Simulation

Because all three `test_factor_break` procedures maximize over an unknown break date, `:chen_dolado_gonzalo` evaluates its HAC sup-LM statistic against Andrews/Hansen critical values (selecting ``r`` via Bai–Ng ``\text{IC}_2`` [bai_ng2002](@cite) when omitted), whereas `:breitung_eickmeier` and `:han_inoue` simulate the exact conditional-on-``\hat{F}`` supremum null distribution rather than relying on an invalid fixed-date ``\chi^2`` approximation.

### Error Diagnostics

- `ArgumentError`: raised for out-of-range break indices, segments with fewer than ``k`` observations under `test_chow(...; type=:breakpoint)`, unsupported `alpha`, `test`, or `method` symbols, omitted `r` under `:breitung_eickmeier` or `:han_inoue`, or short samples (`n < 20` for `test_andrews`, `T < 30` for `test_factor_break`).
- `SingularSystemError <: MacroModelError`: raised when sub-sample regressor blocks are rank deficient across all candidate partitions.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Multiple Structural Break Dating](@ref multiple_break_dating), [Break-Robust Unit Root Tests](@ref break_unit_root), [Least Squares Regression](@ref ols_wls), [Standard GARCH Models](@ref arch_garch), [Static Factor Models](@ref static_factors), [Hypothesis Testing API](@ref api_teststat).
