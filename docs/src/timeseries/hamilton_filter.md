# [Hamilton Regression Filter](@id hamilton_filter)

The Hamilton regression filter extracts a stationary cyclical component directly as the multi-step-ahead linear projection error of an observed series onto its own lagged values, avoiding the two-sided endpoint distortion and spurious dynamics of penalized smoothers. This page documents [`filter_hamilton`](@ref), its analytical frequency-domain response ([`transfer_function`](@ref)), and multi-series container filtering ([`apply_filter`](@ref)).

```@setup ham_flt
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(2026)

qd = load_example(:fred_qd)
raw_gdp = log.(filter(isfinite, qd[:, "GDPC1"]))
y_gdp   = 100.0 .* (raw_gdp .- mean(raw_gdp))

md = load_example(:fred_md)
raw_ip_m = log.(filter(isfinite, md[:, "INDPRO"]))[end-299:end]
y_ip_m   = 100.0 .* (raw_ip_m .- mean(raw_ip_m))
```

## Syntax

```julia
# Hamilton h-step-ahead OLS projection filter
r_ham = filter_hamilton(y; h=8, p=4)

# Analytical random-walk benchmark transfer function
tf_ham = transfer_function(:hamilton; h=8, n_freq=256)

# Multi-series container filtering
d_cyc = apply_filter(d::TimeSeriesData, :hamilton; component=:cycle, h=8, p=4)

# Component accessors
tau = trend(r_ham)    # fitted projection ŷ_{t+h} on valid_range
cyc = cycle(r_ham)    # forecast residual v̂_{t+h} on valid_range
```

[`filter_hamilton`](@ref) accepts any real `AbstractVector` or univariate [`TimeSeriesData`](@ref) container.

## Quick Start

Decompose quarterly U.S. real GDP (`GDPC1` from `:fred_qd`, measured as centered percentage log-levels ``100 \times (\ln \text{GDPC1}_t - \overline{\ln \text{GDPC1}})``, which preserves the Hamilton cycle identically while keeping the lag design matrix well conditioned) using Hamilton's canonical two-year horizon (`h=8`) and four quarterly lags (`p=4`):

```@example ham_flt
ham_gdp = filter_hamilton(y_gdp; h=8, p=4)
report(ham_gdp)
```

Apply the corresponding two-year monthly specification (`h=24`, `p=12`) to U.S. industrial production (`INDPRO` from `:fred_md`):

```@example ham_flt
ham_ip = filter_hamilton(y_ip_m; h=24, p=12)
report(ham_ip)
```

## Model Specification

Hamilton [hamilton2018filter](@cite) defines the cyclical component at date ``t + h`` as the unexpected movement in ``y_{t+h}`` that cannot be linearly forecast ``h`` periods ahead from an intercept and the ``p`` most recent observations available at date ``t``:

```math
y_{t+h} = \beta_0 + \beta_1 y_t + \beta_2 y_{t-1} + \cdots + \beta_p y_{t-p+1} + v_{t+h}
```

where:
- ``y_{t+h}`` is the target observation for indices ``t + h \in \{h + p, \ldots, T\}`` (`valid_range = (h + p):T_obs`, producing ``T - h - p + 1`` valid observations)
- ``h \ge 1`` is the forecast horizon (`8` quarters or `24` months for standard two-year business-cycle analysis; `20` quarters for financial or credit cycles)
- ``p \ge 1`` is the number of lagged predictors (`4` for quarterly data, `12` for monthly data)
- ``\hat{\tau}_{t+h} = \hat{\beta}_0 + \sum_{j=1}^{p} \hat{\beta}_j y_{t-j+1}`` is the OLS fitted trend component (`trend`) and ``\hat{c}_{t+h} = \hat{v}_{t+h} = y_{t+h} - \hat{\tau}_{t+h}`` is the cyclical residual (`cycle`)

Because the projection uses only realizations dated ``t`` and earlier to predict ``y_{t+h}``, the cyclical residual is strictly one-sided in information structure (up to full-sample OLS estimation of ``\beta``) and remains stationary for any process whose ``d``-th difference is stationary provided ``p \ge d``.

For a pure random walk ``y_t = y_{t-1} + \varepsilon_t``, the population projection simplifies to the ``h``-period difference ``v_{t+h} = y_{t+h} - y_t``, whose exact frequency-domain transfer function is:

```math
H_{\text{Ham}}(\omega) = 1 - e^{-i\omega h}, \qquad |H_{\text{Ham}}(\omega)| = 2\bigl|\sin(\omega h / 2)\bigr|, \qquad \omega \in [0, \pi]
```

where:
- ``|H_{\text{Ham}}(\omega)|`` is the amplitude gain, reaching a maximum of ``2`` at frequencies where ``\omega h`` is an odd multiple of ``\pi`` and vanishing at frequency zero as well as harmonic frequencies ``\omega = 2\pi k / h``
- ``\arg H_{\text{Ham}}(\omega)`` is the nonzero phase shift inherent in any causal one-sided difference filter

## Empirical Usage

### Horizon Sensitivity on Quarterly Real GDP

While `h=8, p=4` targets standard two-year business-cycle fluctuations, lengthening the projection horizon to three years (`h=12, p=4`) widens the cyclical residual by absorbing medium-run productivity swings into the forecast error:

```@example ham_flt
ham_gdp12 = filter_hamilton(y_gdp; h=12, p=4)
report(ham_gdp12)
```

Notice that on quarterly U.S. real GDP, the `h=8` cycle has a larger standard deviation than the single-pass HP cycle because ``v_{t+h}`` accumulates two full years of macroeconomic innovations rather than smoothing symmetrically across future realizations.

![Hamilton regression filter decomposition](../assets/plots/filter_hamilton.svg)
![Hamilton regression filter decomposition (dark)](../assets/plots/filter_hamilton_dark.svg)

### Frequency-Domain Gain Profile

Unlike symmetric filters such as [Hodrick-Prescott Filtering](@ref hp_filter) [hodrick_prescott1997](@cite) and [Band-Pass Filtering](@ref bandpass_filters), the Hamilton benchmark transfer function amplifies certain business-cycle frequencies above unit gain and introduces a phase lead. Inspecting the analytical response via [`transfer_function`](@ref):

```@example ham_flt
tf_ham = transfer_function(:hamilton; h=8)
report(tf_ham)
```

### Multi-Series Alignment

Because [`filter_hamilton`](@ref) consumes ``h + p - 1`` initial observations, [`apply_filter`](@ref) trims every column of a [`TimeSeriesData`](@ref) container to the shared `valid_range = (h + p):T_obs` automatically, keeping dates synchronized for downstream VAR or local-projection estimation:

```@example ham_flt
qd_sub   = dropna(qd[:, ["GDPC1", "INDPRO"]])
raw_pair = log.(to_matrix(qd_sub))
qd_log   = TimeSeriesData(100.0 .* (raw_pair .- mean(raw_pair; dims=1));
                          varnames=["log_GDP", "log_IP"], dates=qd_sub.dates)
qd_ham = apply_filter(qd_log, :hamilton; component=:cycle, h=8, p=4)
report(filter_hamilton(qd_log[:, "log_IP"]; h=8, p=4))
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `h` | `Int` | `8` | Forecast horizon in periods (`8` quarterly, `24` monthly) for `filter_hamilton` and `transfer_function(:hamilton)` |
| `p` | `Int` | `4` | Number of lagged regressors (`4` quarterly, `12` monthly); removes ``I(d)`` trends up to order ``d \le p`` |
| `n_freq` | `Int` | `256` | Number of evenly spaced frequencies on ``[0, \pi]`` for `transfer_function(:hamilton)` |
| `component` | `Symbol` | `:cycle` | Component returned by `apply_filter`: `:cycle` or `:trend` |
| `vars` | `Union{Nothing,AbstractVector}` | `nothing` | Subset of column names or indices in `apply_filter` (`nothing` filters every column) |

## Stored Results

`HamiltonFilterResult` subtypes [`AbstractFilterResult`](@ref) and implements [`trend`](@ref), [`cycle`](@ref), [`report`](@ref), [`plot_result`](@ref), and `Tables.jl` extraction.

| Type | Fields | Accessors |
|---|---|---|
| [`HamiltonFilterResult`](@ref)`{T}` | `trend::Vector{T}`, `cycle::Vector{T}`, `beta::Vector{T}` (`[\hat{\beta}_0, \hat{\beta}_1, \ldots, \hat{\beta}_p]`), `h::Int`, `p::Int`, `T_obs::Int`, `valid_range::UnitRange{Int}` | `trend`, `cycle`, `report`, `plot_result`, `Tables.columns` |
| [`TransferFunctionResult`](@ref)`{T}` | `freq::Vector{T}`, `gain::Vector{T}`, `phase::Vector{T}`, `filter::Symbol` | `report`, `plot_result` |

## Methodology

### Projection Stationarity

[`filter_hamilton`](@ref) assembles the ``N \times (p + 1)`` design matrix ``X`` over ``N = T - h - p + 1`` usable rows (`t_idx = (h + p):T_obs`) with columns ``[1, y_{t-h}, y_{t-h-1}, \ldots, y_{t-h-p+1}]`` and solves ``\hat{\beta} = \arg\min_\beta \|y_{\text{target}} - X\beta\|_2^2`` via QR least squares (`X \ y_target`). As shown in [hamilton2018filter](@cite) and [hamilton1994](@cite), whenever the ``d``-th difference ``\Delta^d y_t`` is stationary with ``d \le p`` (including deterministic polynomials of degree ``d`` or ``I(d)`` stochastic trends), the population regression error ``v_{t+h}`` is strictly stationary regardless of whether the true trend is deterministic or stochastic, and requires no user-chosen smoothing parameter ``\lambda``.

### Real-Time Properties

Because each residual ``\hat{v}_{t+h}`` depends on observations only up to date ``t + h`` (apart from the ``(p + 1)`` estimated regression coefficients ``\hat{\beta}``), end-of-sample revisions are modest compared to two-sided smoothers whose implicit weights fold back sharply at the sample endpoints. Trade-offs include the loss of ``h + p - 1`` initial observations and the comb-shaped frequency response ``2|\sin(\omega h / 2)|`` at higher frequencies.

### Error Diagnostics

- `ArgumentError`: thrown if `h < 1`, `p < 1`, or `length(y) < h + p + 1` (insufficient observations to form a non-degenerate projection sample).
- `DataValidationError`: thrown by [`apply_filter`](@ref) when combining filters across columns produces an empty common `valid_range`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Hodrick-Prescott Filtering](@ref hp_filter), [Band-Pass Filtering](@ref bandpass_filters), [Beveridge-Nelson Decomposition](@ref beveridge_nelson), [ARIMA Models](@ref arima), [Macroeconomic Benchmark Datasets](@ref macroeconomic_datasets), [Univariate Time Series API](@ref api_timeseries).
