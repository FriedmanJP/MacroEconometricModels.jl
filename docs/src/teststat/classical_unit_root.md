# [Classical Unit Root Tests](@id classical_unit_root)

Pre-estimation integration testing determines whether a macroeconomic time series is stationary ``I(0)`` or contains an autoregressive unit root ``I(1)``. This page covers parametric, nonparametric, and GLS-detrended univariate unit-root and stationarity tests (`test_adf`, `test_pp`, `test_kpss`, `test_dfgls`, `test_ers`, `test_ng_perron`), multi-test screening helpers (`unit_root_summary`, `test_all_variables`), and companion-matrix VAR stability diagnostics (`is_stationary`, `stationarity_summary`).

## Syntax

```julia
# Parametric, nonparametric, and GLS-detrended univariate tests
r_adf  = test_adf(y; lags=:aic, max_lags=nothing, trend=:constant, cv_method=:cheung_lai)
r_pp   = test_pp(y; trend=:constant, bandwidth=:auto, cv_method=:cheung_lai)
r_kpss = test_kpss(y; trend=:constant, bandwidth=:auto)
r_gls  = test_dfgls(y; trend=:constant, lags=:aic, max_lags=nothing)
r_ers  = test_ers(y; trend=:constant)
r_np   = test_ng_perron(y; trend=:constant)

# Multi-test battery and column-wise matrix screening
ur_sum = unit_root_summary(y; tests=[:adf, :kpss, :pp], trend=:constant)
ur_all = test_all_variables(Y; test=:adf, trend=:constant)

# Multivariate VAR companion-matrix stability
ok     = is_stationary(model::VARModel)
st_sum = stationarity_summary(model::VARModel)
```

## Quick Start

Confirm stochastic nonstationarity in U.S. quarterly log real GDP (`GDPC1` from FRED-QD) by pairing `test_adf` (null of a unit root) with `test_kpss` (null of stationarity), and verify that quarterly real GDP growth is stationary with the GLS-detrended `test_dfgls` test:

```@example classical_unit_root
using MacroEconometricModels

qd = load_example(:fred_qd)
lgdp = log.(filter(!isnan, to_vector(qd, "GDPC1")))
dgdp = diff(lgdp) .* 100.0

report(test_adf(lgdp; trend=:trend, lags=:aic))
report(test_adf(lgdp; trend=:trend, lags=:aic, cv_method=:mackinnon2010))
report(test_kpss(lgdp; trend=:trend))
report(test_dfgls(dgdp; trend=:constant, lags=:aic))
```

## Model Specification

The Augmented Dickey–Fuller (ADF) regression [dickey_fuller1979](@cite) tests the unit-root null ``H_0\colon \gamma = 0`` against the stationary alternative ``H_1\colon \gamma < 0``, while the Phillips–Perron (PP) test [phillips_perron1988](@cite) removes serial correlation nonparametrically via a Newey–West long-run variance adjustment:

```math
\Delta y_t = d_t'\beta + \gamma y_{t-1} + \sum_{j=1}^{p} \delta_j \Delta y_{t-j} + \varepsilon_t, \qquad Z_t = \sqrt{\frac{\hat{\sigma}_u^2}{\hat{\omega}^2}}\, t_{\hat{\gamma}} - \frac{1}{2}\frac{\hat{\omega}^2 - \hat{\sigma}_u^2}{\hat{\omega}\sqrt{\tilde{S}}}
```

where:
- ``\Delta y_t = y_t - y_{t-1}`` is the first difference and ``d_t`` specifies the deterministic component (`:none`, `:constant`, or `:trend`)
- ``\gamma = \rho - 1`` is tested via the QR-estimated OLS ``t``-ratio ``t_{\hat{\gamma}} = \hat{\gamma}/\operatorname{se}(\hat{\gamma})``
- ``p`` is the augmenting lag order selected automatically (`:aic`, `:bic`, `:hqic`) or supplied as an integer
- ``\hat{\sigma}_u^2`` and ``\hat{\omega}^2`` are the short-run innovation variance and Bartlett-kernel long-run variance [newey_west1987](@cite), and ``\tilde{S} = [(X'X)^{-1}]_{\gamma\gamma}^{-1}`` ensures exact scale invariance

To reverse the burden of proof, the Kwiatkowski–Phillips–Schmidt–Shin (KPSS) test [kpss1992](@cite) evaluates ``H_0\colon \sigma_\eta^2 = 0`` (level or trend stationarity) against ``H_1\colon \sigma_\eta^2 > 0`` using partial sums of detrended residuals ``S_t = \sum_{s=1}^{t}\hat{e}_s``. To gain local asymptotic power near unity, Elliott, Rothenberg, and Stock [ers1996](@cite) and Ng and Perron [ng_perron2001](@cite) quasi-difference ``y_t`` at ``\bar{\alpha} = 1 + \bar{c}/T`` (``\bar{c} = -7`` for `:constant`, ``\bar{c} = -13.5`` for `:trend`) before computing DF-GLS, feasible point-optimal ``P_T``, and modified ``M``-statistics:

```math
\text{KPSS} = \frac{1}{T^2 \hat{\omega}^2}\sum_{t=1}^{T} S_t^2, \qquad P_T = \frac{S(\bar{\alpha}) - \bar{\alpha} S(1)}{\hat{\omega}_{\text{AR}}^2}
```

where:
- ``S_t = \sum_{s=1}^{t}\hat{e}_s`` is the cumulative residual from regressing ``y_t`` on a constant (`:constant`) or constant plus linear trend (`:trend`)
- ``S(\bar{\alpha})`` and ``S(1)`` are the sums of squared GLS-detrended residuals under the local alternative ``\bar{\alpha}`` and the unit-root null ``\alpha = 1``
- ``\hat{\omega}_{\text{AR}}^2`` is the autoregressive spectral density estimator at frequency zero

## Empirical Usage

### Phillips-Perron Levels Testing

On U.S. log real GDP from FRED-QD [mccracken_ng2020](@cite), both `test_adf` and `test_pp` fail to reject the unit-root null around a linear trend, while `test_kpss` rejects trend stationarity. Running `test_pp` confirms that the non-rejection is robust to nonparametric serial-correlation corrections:

```@example classical_unit_root
r_pp_lvl = test_pp(lgdp; trend=:trend)
report(r_pp_lvl)

r_pp_gr = test_pp(dgdp; trend=:constant)
report(r_pp_gr)

r_kpss_gr = test_kpss(dgdp; trend=:constant)
report(r_kpss_gr)
```

### GLS-Detrended Unit Root Tests

Local-to-unity GLS detrending (`test_dfgls`, `test_ers`, `test_ng_perron`) delivers substantially higher power than standard ADF and PP tests when the autoregressive root is close to one, while mitigating finite-sample size distortion in the presence of negative moving-average errors [ng_perron2001](@cite). Evaluating `test_ers` and `test_ng_perron` on `dgdp` confirms strong rejection across the point-optimal ``P_T`` and all four modified ``M``-statistics (`MZa`, `MZt`, `MSB`, `MPT`):

```@example classical_unit_root
r_ers = test_ers(dgdp; trend=:constant)
report(r_ers)

r_np = test_ng_perron(dgdp; trend=:constant)
report(r_np)
```

### Multi-Test Screening Battery

`unit_root_summary` combines complementary null hypotheses (`:adf`, `:kpss`, `:pp`, `:dfgls`, `:ng_perron`) into a single verbal decision, while `test_all_variables` applies one chosen test across every column of a data matrix:

```@example classical_unit_root
cpi = filter(!isnan, to_vector(qd, "CPIAUCSL"))
ffr = filter(!isnan, to_vector(qd, "FEDFUNDS"))
n_common = min(length(lgdp), length(cpi), length(ffr))
Y_levels = hcat(lgdp[end - n_common + 1:end],
                log.(cpi[end - n_common + 1:end]),
                ffr[end - n_common + 1:end])
Y_growth = hcat(diff(Y_levels[:, 1]) .* 400.0,
                diff(Y_levels[:, 2]) .* 400.0,
                Y_levels[2:end, 3])

ur_sum = unit_root_summary(lgdp; tests=[:adf, :kpss, :pp], trend=:trend)
report(ur_sum)

all_adf = test_all_variables(Y_growth; test=:adf, trend=:constant)
report(all_adf[1])
```

### Companion-Matrix VAR Stability

Before computing impulse responses or historical decompositions from an estimated `VARModel` [hamilton1994](@cite), verify dynamic stability with `is_stationary` (a strict `Bool` predicate) and `stationarity_summary` (which reports the companion-matrix eigenvalues and maximum modulus):

```@example classical_unit_root
m_var = estimate_var(Y_growth, 2)
report(stationarity_summary(m_var))
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `trend` | `Symbol` | `:constant` | Deterministic specification: `:none`, `:constant`, or `:trend` (`:constant` or `:trend` for `test_kpss`, `test_dfgls`, `test_ers`, `test_ng_perron`). |
| `lags` | `Union{Int,Symbol}` | `:aic` | Augmenting lag order for `test_adf` and `test_dfgls`, or automatic selection via `:aic`, `:bic`, or `:hqic`. |
| `max_lags` | `Union{Int,Nothing}` | `nothing` | Upper bound for information-criterion lag search (defaults to ``\lfloor 12(T/100)^{1/4}\rfloor``). |
| `bandwidth` | `Union{Int,Symbol}` | `:auto` | Bartlett kernel truncation lag for `test_pp` and `test_kpss` (`:auto` uses ``\lfloor 4(T/100)^{2/9}\rfloor``). |
| `cv_method` | `Symbol` | `:cheung_lai` | Critical-value and p-value surface for `test_adf` and `test_pp`: `:cheung_lai` (finite-sample lag-adjusted) or `:mackinnon2010` (response-surface critical values with asymptotic p-values). |
| `tests` | `Vector{Symbol}` | `[:adf, :kpss, :pp]` | Subset of tests executed by `unit_root_summary` (`:adf`, `:kpss`, `:pp`, `:za`, `:ng_perron`, `:fourier_adf`, `:dfgls`). |
| `test` | `Symbol` | `:adf` | Column-wise test dispatched by `test_all_variables` (`:adf`, `:kpss`, `:pp`, `:za`, `:ng_perron`, `:fourier_adf`, `:dfgls`, `:lm_unitroot`). |

## Stored Results

| Result Type | Key Fields | Accessors |
|---|---|---|
| `ADFResult{T}` | `statistic::T`, `pvalue::T`, `lags::Int`, `regression::Symbol`, `critical_values::Dict{Int,T}`, `nobs::Int` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `PPResult{T}` | `statistic::T`, `pvalue::T`, `regression::Symbol`, `critical_values::Dict{Int,T}`, `bandwidth::Int`, `nobs::Int` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `KPSSResult{T}` | `statistic::T`, `pvalue::T`, `regression::Symbol`, `critical_values::Dict{Int,T}`, `bandwidth::Int`, `nobs::Int` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `DFGLSResult{T}` | `statistic::T`, `pvalue::T`, `pt_statistic::T`, `pt_pvalue::T`, `MZa::T`, `MZt::T`, `MSB::T`, `MPT::T`, `lags::Int`, `regression::Symbol`, `critical_values::Dict{Int,T}`, `pt_critical_values::Dict{Int,T}`, `mgls_critical_values::Dict{Symbol,Dict{Int,T}}`, `nobs::Int` | `report`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `ERSResult{T}` | `P_T::T`, `pvalue::T`, `regression::Symbol`, `critical_values::Dict{Int,T}`, `nobs::Int` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `NgPerronResult{T}` | `MZa::T`, `MZt::T`, `MSB::T`, `MPT::T`, `regression::Symbol`, `critical_values::Dict{Symbol,Dict{Int,T}}`, `nobs::Int` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `VARStationarityResult{T,E}` | `is_stationary::Bool`, `eigenvalues::Vector{E}`, `max_modulus::T`, `companion_matrix::Matrix{T}` | `report`, `plot_result`, `is_stationary` |

All hypothesis-test and diagnostic result types also implement `DataFrames.metadata(r)` (exposing `h0`, `h1`, `cv_source`, `pvalue_method`, `tail`, `nobs`, `lags`, `bandwidth`, `kernel`, `deterministic`, and `reference`), `metadatakeys(r)`, and `DataAPI.metadatasupport`, which propagate automatically onto `DataFrame(r)`. Tabular conversions via `coef_table` and `DataFrame` report finite tail-exact `p_value` entries for `NgPerronResult` (`MZa`, `MZt`, `MSB`, `MPT`) and `DFGLSResult` modified `M`-statistics alongside `DF-GLS τ` and `ERS Pt`.

## Methodology

### QR Regression Conditioning

`test_adf` and `test_pp` solve every auxiliary regression via Householder QR factorization rather than forming normal equations ``X'X``, preventing condition-number squaring when series carry large levels or steep deterministic time trends. Under the default `cv_method=:cheung_lai`, critical values and p-values pair the asymptotic quantiles of [mackinnon1996](@cite) with the finite-sample `(1/T, p/T)` lag adjustments of [cheung_lai1995](@cite) so `stat < cv[α]` agrees with `pvalue < α`; setting `cv_method=:mackinnon2010` switches to the finite-sample response-surface critical values of [mackinnon2010](@cite) (`N = 1`, no lag adjustment) with asymptotic p-values from [mackinnon1994](@cite) and [mackinnon1996](@cite). For `test_dfgls`, `test_ers`, and `test_ng_perron`, GLS detrending removes deterministic components using the exact local-to-unity parameter ``\bar{c}`` before estimating the autoregressive spectral density at frequency zero, ensuring that `test_ers(y; trend).P_T` matches `test_dfgls(y; trend).pt_statistic`.

### Complementary Inference

Because unit-root tests have low power against near-unit-root stationary alternatives (``\rho \approx 0.95``) while `test_kpss` can over-reject when persistent stationary dynamics have large positive autocorrelation, confirmatory testing pairs a unit-root null test (`test_adf`, `test_dfgls`, or `test_pp`) with `test_kpss`. When both tests reject or both fail to reject, inspect structural breaks ([Break-Robust Unit Root Tests](@ref break_unit_root)) or fractional integration ([Fractional Integration Models](@ref arfima)).

### Error Diagnostics

- `ArgumentError`: raised for unsupported `trend`, `lags`, `bandwidth`, `cv_method`, or `test` tokens, negative lag orders, non-finite observations, constant input vectors, or insufficient sample length (`n < 20` for `test_adf`, `test_pp`, `test_kpss`, and `test_ng_perron`; `n < 30` for `test_dfgls` and `test_ers`).
- `SingularSystemError <: MacroModelError`: raised when collinear augmenting lags or degenerate detrended regressors produce a rank-deficient regression design.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Break-Robust Unit Root Tests](@ref break_unit_root), [Variance Ratio Tests](@ref variance_ratio), [Explosive Bubble Detection](@ref explosive_bubbles), [Panel Unit Root Tests](@ref panel_unit_root), [Reduced-Form Vector Autoregression](@ref var), [Hypothesis Testing API](@ref api_teststat).
