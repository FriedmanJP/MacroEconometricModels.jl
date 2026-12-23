# [Hodrick-Prescott Filtering](@id hp_filter)

Hodrick-Prescott filtering separates a univariate macroeconomic time series into a smooth stochastic trend and a stationary cyclical component by penalizing second-difference curvature in the trend. This page documents the standard penalized smoother ([`filter_hp`](@ref)), the iterative Phillips-Shi boosted extension ([`filter_boosted_hp`](@ref)), the analytical cyclical frequency response ([`transfer_function`](@ref)), and multi-series container filtering ([`apply_filter`](@ref)).

## Syntax

```julia
# Standard Hodrick-Prescott filter
r_hp  = filter_hp(y; lambda=1600)

# Phillips-Shi boosted Hodrick-Prescott filter
r_bhp = filter_boosted_hp(y; lambda=1600, stopping=:bic, max_iter=100, alpha=0.05)

# Analytical cyclical frequency response
tf_hp = transfer_function(:hp; lambda=1600, n_freq=256)

# Multi-series container filtering
d_cyc = apply_filter(d::TimeSeriesData, :hp; component=:cycle, vars=nothing, lambda=1600)
p_cyc = apply_filter(d::PanelData, :hp; component=:cycle, vars=nothing, lambda=1600)

# Component accessors
tau = trend(r_hp)
cyc = cycle(r_hp)
```

Both [`filter_hp`](@ref) and [`filter_boosted_hp`](@ref) accept any real `AbstractVector` or single-variable [`TimeSeriesData`](@ref) container.

## Quick Start

Decompose quarterly U.S. real GDP (`GDPC1` from `:fred_qd`, measured as ``100 \times \ln(\text{GDPC1})``) with the canonical quarterly smoothness penalty ``\lambda = 1600``:

```@example hp_flt
using MacroEconometricModels, Random

qd = load_example(:fred_qd)
y_gdp = 100.0 .* log.(filter(isfinite, qd[:, "GDPC1"]))

hp_gdp = filter_hp(y_gdp; lambda=1600.0)
report(hp_gdp)
```

Apply the Phillips-Shi boosted HP filter with BIC stopping to remove residual trend persistence from the estimated cycle:

```@example hp_flt
bhp_gdp = filter_boosted_hp(y_gdp; lambda=1600.0, stopping=:bic)
report(bhp_gdp)
```

## Model Specification

Given an observed series ``\{y_t\}_{t=1}^T``, the Hodrick-Prescott filter [hodrick_prescott1997](@cite) extracts an additive trend ``\tau_t`` and cyclical residual ``c_t = y_t - \tau_t`` by solving the strictly convex penalized least-squares program:

```math
\min_{\{\tau_t\}_{t=1}^T} \sum_{t=1}^T (y_t - \tau_t)^2 + \lambda \sum_{t=2}^{T-1} \bigl((\tau_{t+1} - \tau_t) - (\tau_t - \tau_{t-1})\bigr)^2
```

where:
- ``y_t`` is the observed macroeconomic series of length ``T \ge 3``
- ``\tau_t`` is the estimated trend component solving the symmetric positive-definite linear system ``(I + \lambda D_2' D_2)\tau = y``, with ``D_2`` the ``(T - 2) \times T`` second-difference matrix
- ``c_t = y_t - \tau_t`` is the cyclical deviation from trend
- ``\lambda \ge 0`` is the curvature penalty governing trend smoothness (`6.25` for annual data, `1600` for quarterly data, and `129600` for monthly data under the fourth-power frequency scaling rule; ``\lambda = 0`` sets ``\tau_t = y_t`` identically)

When the underlying trend contains structural breaks or persistent drift, a single HP pass can leave unit-root persistence inside ``c_t``. The boosted HP filter [phillips_shi2021](@cite), [mei_phillips_shi2024](@cite) reapplies the linear HP high-pass operator ``(I - S)`` iteratively to the cycle:

```math
c^{(m)} = (I - S)^m y, \qquad \tau^{(m)} = y - c^{(m)}, \qquad S = (I + \lambda D_2' D_2)^{-1}
```

where:
- ``S`` is the ``T \times T`` HP smoother matrix
- ``m \in \{1, \ldots, \text{max\_iter}\}`` is the boosting iteration index, chosen either by minimizing the Phillips-Shi BIC criterion (`stopping=:bic`), stopping at the first iteration where an Augmented Dickey-Fuller test [dickey_fuller1979](@cite) rejects a unit root in ``c^{(m)}`` at level `alpha` (`stopping=:adf`), or running a prescribed number of steps (`stopping=:fixed`)
- ``c^{(m)}`` and ``\tau^{(m)}`` are the ``m``-times boosted cycle and trend

In the frequency domain, the single-pass cyclical HP filter acts as a zero-phase high-pass operator whose gain function is:

```math
G_{\text{HP}}(\omega) = \frac{16\lambda \sin^4(\omega / 2)}{1 + 16\lambda \sin^4(\omega / 2)}, \qquad \omega \in [0, \pi]
```

where:
- ``\omega`` is angular frequency in radians per period (corresponding to oscillation period ``2\pi / \omega``)
- ``G_{\text{HP}}(\omega) \in [0, 1)`` equals ``0`` at frequency zero (annihilating deterministic linear and cubic trends as well as up to ``I(4)`` stochastic trends asymptotically) and crosses the half-power point ``0.5`` near a period of ``39.7`` quarters when ``\lambda = 1600``

## Empirical Usage

### Standard Quarterly Trend-Cycle Extraction

Quarterly U.S. real GDP (`GDPC1`, 1959Q1–2025Q3) exhibits long-run productivity growth alongside business-cycle contractions. Comparing real GDP against industrial production (`INDPRO`) under ``\lambda = 1600`` illustrates the sharper cyclical amplitude of goods-producing output relative to aggregate output:

```@example hp_flt
y_ip = 100.0 .* log.(filter(isfinite, qd[:, "INDPRO"]))
hp_ip = filter_hp(y_ip; lambda=1600.0)
report(hp_ip)
```

Evaluating the analytical transfer function via [`transfer_function`](@ref) confirms that the quarterly ``\lambda = 1600`` filter passes fluctuations shorter than roughly 32 quarters with near-unit gain while heavily attenuating multi-decade swings:

```@example hp_flt
tf_hp = transfer_function(:hp; lambda=1600.0)
fig_hp = plot_result(hp_gdp)
report(tf_hp)
```

![Hodrick-Prescott filter trend and cycle decomposition](../assets/plots/filter_hp.svg)
![Hodrick-Prescott filter trend and cycle decomposition (dark)](../assets/plots/filter_hp_dark.svg)

### Boosted Stopping Rules

The choice between `stopping=:bic` and `stopping=:adf` trades off cycle stationarity against trend smoothness [phillips_shi2021](@cite), [mei_phillips_shi2024](@cite). Running `stopping=:adf` on quarterly U.S. real GDP stops as soon as unit-root persistence is rejected in the cyclical residual:

```@example hp_flt
bhp_adf = filter_boosted_hp(y_gdp; lambda=1600.0, stopping=:adf, alpha=0.05)
report(bhp_adf)
```

On the calibrated random-walk-plus-cycle benchmark (`sim_tc`), comparing `stopping=:adf` and `stopping=:bic` highlights how the ADF rule halts early once residual stochastic-trend drift is eliminated, whereas BIC continues iterating when additional curvature reduction lowers the penalized variance criterion:

```@example hp_flt
rng = Xoshiro(2026)
sim_tc = dgp_trend_cycle(rng; trend=:rw, drift=0.05, period=16.0, rho=0.88,
                         sigma_trend=0.25, sigma_cycle=0.8, sigma_noise=0.1, T=180)
y_sim = sim_tc.y

bhp_sim = filter_boosted_hp(y_sim; lambda=1600.0, stopping=:adf, alpha=0.05)
fig_bhp = plot_result(bhp_sim)
report(bhp_sim)
```

![Boosted Hodrick-Prescott filter decomposition](../assets/plots/filter_boosted_hp.svg)
![Boosted Hodrick-Prescott filter decomposition (dark)](../assets/plots/filter_boosted_hp_dark.svg)

### Multi-Series Container Workflows

For panel or multivariate macroeconomic tables, [`apply_filter`](@ref) applies `:hp` or `:boosted_hp` column by column on a [`TimeSeriesData`](@ref) or [`PanelData`](@ref) container and aligns all series over their shared valid observation range. Extracting a single transformed column and passing it directly to [`filter_hp`](@ref) preserves date metadata and prints a structured summary:

```@example hp_flt
qd_pair = dropna(qd[:, ["GDPC1", "INDPRO"]])
qd_log = TimeSeriesData(100.0 .* log.(to_matrix(qd_pair));
                        varnames=["log_GDP", "log_IP"], dates=qd_pair.dates)
qd_cyc = apply_filter(qd_log, :hp; component=:cycle, lambda=1600.0)
report(filter_hp(qd_log[:, "log_GDP"]; lambda=1600.0))
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `lambda` | `Real` | `1600` (`T(1600)`) | Curvature penalty parameter in `filter_hp`, `filter_boosted_hp`, and `transfer_function(:hp)` (`6.25` annual, `1600` quarterly, `129600` monthly) |
| `stopping` | `Symbol` | `:bic` | Stopping rule for `filter_boosted_hp`: `:bic` (Phillips-Shi information criterion), `:adf` (Augmented Dickey-Fuller unit-root test), or `:fixed` |
| `max_iter` | `Int` | `100` | Maximum boosting iterations in `filter_boosted_hp` (exact iteration count when `stopping=:fixed`) |
| `alpha` | `Real` | `0.05` | Significance level in `(0, 1)` for `stopping=:adf` in `filter_boosted_hp` |
| `n_freq` | `Int` | `256` | Number of evenly spaced angular frequencies on ``[0, \pi]`` for `transfer_function(:hp)` |
| `component` | `Symbol` | `:cycle` | Component extracted by `apply_filter`: `:cycle` or `:trend` |
| `vars` | `Union{Nothing,AbstractVector}` | `nothing` | Subset of column names or indices to filter in `apply_filter` (`nothing` filters every column) |

## Stored Results

Both filter results subtype [`AbstractFilterResult`](@ref) and support [`trend`](@ref), [`cycle`](@ref), [`report`](@ref), [`plot_result`](@ref), and `Tables.jl` extraction.

| Type | Fields | Accessors |
|---|---|---|
| [`HPFilterResult`](@ref)`{T}` | `trend::Vector{T}`, `cycle::Vector{T}`, `lambda::T`, `T_obs::Int` | `trend`, `cycle`, `report`, `plot_result`, `Tables.columns` |
| [`BoostedHPFilterResult`](@ref)`{T}` | `trend::Vector{T}`, `cycle::Vector{T}`, `lambda::T`, `iterations::Int`, `stopping::Symbol`, `bic_path::Vector{T}`, `adf_pvalues::Vector{T}`, `T_obs::Int` | `trend`, `cycle`, `report`, `plot_result`, `Tables.columns` |
| [`TransferFunctionResult`](@ref)`{T}` | `freq::Vector{T}`, `gain::Vector{T}`, `phase::Vector{T}`, `filter::Symbol` | `report`, `plot_result` |

## Methodology

### Banded Pentadiagonal Solver

[`filter_hp`](@ref) solves ``(I + \lambda D_2' D_2)\tau = y`` directly in ``O(T)`` time and ``O(T)`` memory via a specialized pure-Julia symmetric pentadiagonal ``LDL'`` factorization rather than forming dense ``T \times T`` matrices. Elimination accumulates in `promote_type(T, Float64)` so large monthly smoothing penalties (``\lambda = 129600``, whose system condition number exceeds ``10^6``) preserve full precision on `Float32` series while retaining native `BigFloat` accuracy when requested.

### Boosted Stopping Criteria

[`filter_boosted_hp`](@ref) Cholesky-factors the sparse pentadiagonal penalty matrix once and reuses the factorization across iterations ``r = 1, \ldots, \text{max\_iter}``. For `stopping=:bic`, iteration ``r`` minimizes the Phillips-Shi criterion [phillips_shi2021](@cite):

```math
\mathrm{IC}(r) = \frac{\operatorname{Var}(c^{(r)})}{\operatorname{Var}(c^{(1)})} + \frac{\log T}{\operatorname{tr}(I - S)} \operatorname{tr}\!\bigl(I - (I - S)^r\bigr)
```

where:
- ``c^{(1)}`` is the single-pass HP cycle and ``c^{(r)}`` is the ``r``-th boosted cycle
- ``\operatorname{tr}(I - (I - S)^r)`` measures the effective degrees of freedom of the boosted smoother, evaluated from the eigenvalues of ``I + \lambda D_2' D_2``

For `stopping=:adf`, an Augmented Dickey-Fuller regression with deterministic trend and lag length ``\lfloor (T - 1)^{1/3} \rfloor`` tests ``c^{(r)}`` at each iteration and terminates at the first rejection below `alpha`. Users concerned about two-sided endpoint distortion documented in [hamilton2018filter](@cite) can compare HP cycles directly against one-sided regression projections in [Hamilton Regression Filter](@ref hamilton_filter).

### Error Diagnostics

- `ArgumentError`: thrown if `length(y) < 3`, `lambda < 0`, `max_iter < 1`, `alpha` lies outside `(0, 1)`, or `stopping` is not one of `:bic`, `:adf`, `:fixed`.
- `DataValidationError`: thrown by [`apply_filter`](@ref) when combining heterogeneous per-column filters yields an empty valid-range intersection.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Band-Pass Filtering](@ref bandpass_filters), [Hamilton Regression Filter](@ref hamilton_filter), [Beveridge-Nelson Decomposition](@ref beveridge_nelson), [Seasonal Adjustment](@ref seasonal_adjustment), [Classical Unit Root Tests](@ref classical_unit_root), [Macroeconomic Benchmark Datasets](@ref macroeconomic_datasets), [Univariate Time Series API](@ref api_timeseries).
