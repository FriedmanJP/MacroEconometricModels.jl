# [Stationarity Transformations](@id stationarity_transforms)

[`apply_tcode`](@ref) and [`inverse_tcode`](@ref) implement the seven canonical McCracken–Ng FRED stationarity transformations and their exact recursive inverses across vectors, [`TimeSeriesData`](@ref), and [`PanelData`](@ref) containers. Paired with container-level detrending via [`apply_filter`](@ref), they convert raw non-stationary levels into aligned stationary systems ready for VAR, factor, and state-space estimation while preserving calendar dates, frequencies, and panel identifiers.

```@setup stat_trans
using MacroEconometricModels, Random
rng = Xoshiro(2026)

md = load_example(:fred_md)
pwt = load_example(:pwt)
```

## Syntax

```julia
# FRED stationarity transformation codes (1-7)
y_t  = apply_tcode(y::AbstractVector, tcode::Int)
d_t  = apply_tcode(d::TimeSeriesData)                         # uses stored d.tcode
d_t  = apply_tcode(d::TimeSeriesData, tcode::Int)             # uniform code
d_t  = apply_tcode(d::TimeSeriesData, tcodes::Vector{Int})    # per-variable codes
pd_t = apply_tcode(pd::PanelData, tcodes)                     # group-by-group

# Exact recursive inversion to original levels
y_0  = inverse_tcode(y_t, tcode::Int; x_prev=nothing)
d_0  = inverse_tcode(d_t, tcodes=d_t.tcode; x_prev=nothing)
pd_0 = inverse_tcode(pd_t, tcodes=pd_t.tcode; x_prev=nothing)

# Container-level multi-variable detrending and trend-cycle extraction
d_f  = apply_filter(d::TimeSeriesData, spec; component=:cycle, vars=nothing, kwargs...)
d_f  = apply_filter(d::TimeSeriesData, specs::AbstractVector; component=:cycle, kwargs...)
pd_f = apply_filter(pd::PanelData, spec; component=:cycle, vars=nothing, kwargs...)
```

## Quick Start

Load four core **FRED-MD** macroeconomic series (`INDPRO`, `CPIAUCSL`, `UNRATE`, `FEDFUNDS`), apply their stored codebook transformation codes with `apply_tcode`, and inspect the stationary sample:

```@example stat_trans
macro4 = extract_balanced(md[:, ["INDPRO", "CPIAUCSL", "UNRATE", "FEDFUNDS"]])
macro4_stat = apply_tcode(macro4)
report(describe_data(macro4_stat))
```

Verify stationarity of log-differenced industrial production via `test_adf`:

```@example stat_trans
report(test_adf(to_vector(macro4_stat, :INDPRO); trend=:constant))
```

## Model Specification

`apply_tcode` implements all seven stationarity codes defined in the **FRED-MD** and **FRED-QD** codebooks [mccracken_ng2016](@cite):

```math
\begin{aligned}
\text{code } 1:\;& x_t, &
\text{code } 2:\;& \Delta x_t = x_t - x_{t-1}, &
\text{code } 3:\;& \Delta^2 x_t = \Delta x_t - \Delta x_{t-1}, \\
\text{code } 4:\;& \ln x_t, &
\text{code } 5:\;& \Delta \ln x_t, &
\text{code } 6:\;& \Delta^2 \ln x_t, \\
\text{code } 7:\;& \Delta\!\left(\frac{x_t}{x_{t-1}} - 1\right)
\end{aligned}
```

where:
- ``x_t`` is the raw input observation at period ``t \in \{1, \dots, T\}``
- ``\Delta z_t = z_t - z_{t-1}`` and ``\Delta^2 z_t = z_t - 2z_{t-1} + z_{t-2}`` denote first and second backward differences
- codes `4`–`6` require strictly positive levels ``x_t > 0`` at every observation, whereas code `7` requires non-zero lagged denominators ``x_{t-1} \neq 0``

| Code | Transformation | Rows Lost | Domain Requirement | `x_prev` Length (`inverse_tcode`) |
|---|---|---|---|---|
| `1` | Level ``x_t`` | `0` | None | `0` (not required) |
| `2` | First difference ``\Delta x_t`` | `1` | None | `1` (`[x₀]`) |
| `3` | Second difference ``\Delta^2 x_t`` | `2` | None | `2` (`[x₀, x₁]`) |
| `4` | Natural log ``\ln(x_t)`` | `0` | ``x_t > 0`` | `0` (not required) |
| `5` | First log-difference ``\Delta \ln(x_t)`` | `1` | ``x_t > 0`` | `1` (`[x₀]`) |
| `6` | Second log-difference ``\Delta^2 \ln(x_t)`` | `2` | ``x_t > 0`` | `2` (`[x₀, x₁]`) |
| `7` | First difference of percent change ``\Delta(x_t / x_{t-1} - 1)`` | `2` | ``x_{t-1} \neq 0`` | `2` (`[x₀, x₁]`) |

## Empirical Usage

### Exact Level Inversion

When transforming a multi-variable container, `apply_tcode` aligns every column to the trailing common sample length ``T - \max_j \ell_j`` (trimming `time_index` and `dates` identically), resets `d_t.tcode` to `1` so repeated `apply_tcode` calls are idempotent, and records the applied effective code `[tcode=...]` in `d_t.vardesc`. Supplying the leading pre-sample level rows in `x_prev` reconstructs exact original levels via `inverse_tcode`—essential for converting VAR or factor forecasts back to level units:

```@example stat_trans
sub_win = macro4[end-119:end, :]
sub_trans = apply_tcode(sub_win)
sub_rec = inverse_tcode(sub_trans; x_prev=to_matrix(sub_win[1:2, :]))
report(describe_data(sub_rec))
```

### Container Detrending

`apply_filter` applies heterogeneous trend-cycle decompositions across columns of a `TimeSeriesData` or `PanelData` container in a single pass and trims all columns to the common valid index intersection. Each per-variable specification accepts:

- A lowercase filter `Symbol`: `:hp` [hodrick_prescott1997](@cite), `:hamilton` [hamilton2018filter](@cite), `:beveridge_nelson` [beveridge_nelson1981](@cite), `:baxter_king` [baxter_king1999](@cite), `:boosted_hp` [phillips_shi2021](@cite), `:x13`, or `:bandpass`.
- A component-override tuple `(spec, :trend)` or `(spec, :cycle)`.
- A pre-computed `AbstractFilterResult` (ideal when mixing filters with different keyword arguments).
- `nothing` to pass a column through unchanged on the common aligned range.

```@example stat_trans
sub_m = extract_balanced(md[:, ["INDPRO", "UNRATE", "FEDFUNDS"]])[end-179:end, :]
hp_ind = filter_hp(log.(to_vector(sub_m, :INDPRO)); lambda=14400.0)
sub_cyc = apply_filter(sub_m, [hp_ind, (:hamilton, :cycle), nothing])
report(describe_data(sub_cyc))
```

### Panel Detrending

On `PanelData`, both `apply_tcode` and `apply_filter` process each entity independently via `group_data`, preserving `group_id`, `time_id`, `cohort_id`, and `time_labels`:

```@example stat_trans
usa_pwt = dropna(group_data(pwt, "USA")[:, ["rgdpna", "emp"]])
usa_det = apply_filter(usa_pwt, [(:hp, :cycle), (:hp, :trend)]; lambda=100.0)
report(describe_data(usa_det))
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `x_prev` | `Union{AbstractVector,AbstractMatrix,AbstractDict,Nothing}` | `nothing` | Pre-sample level anchor(s) for `inverse_tcode` on codes `2`, `3`, `5`, `6`, `7` (`m × n_vars` matrix for `TimeSeriesData`; `Dict` by group for `PanelData`) |
| `component` | `Symbol` | `:cycle` | Default extracted component in `apply_filter` (`:cycle` or `:trend`) |
| `vars` | `Union{Nothing,AbstractVector}` | `nothing` | Column subset (`Int`, `Symbol`, or `String`) filtered by single-spec `apply_filter` (others pass through) |

Additional keyword arguments passed to `apply_filter` (such as `lambda`, `h`, `p`, `pl`, `pu`) forward directly to the underlying filter function(s).

## Stored Results

| Operation | Returned Type | Guarantees |
|---|---|---|
| `apply_tcode(y, tc)` / `inverse_tcode(y, tc; x_prev)` | `Vector{T}` | Preserves floating-point `T` (promotes integer vectors to `Float64`) |
| `apply_tcode(d, ...)` / `inverse_tcode(d, ...)` | `TimeSeriesData{T}` / `PanelData{T}` | Trailing-aligned length `T_obs - max_lost`; resets `tcode` to all `1` and records `[tcode=...]` provenance in `vardesc`; preserves metadata |
| `apply_filter(d, ...)` | `TimeSeriesData{T}` / `PanelData{T}` | Aligned to valid-range intersection; preserves `T`, `varnames`, `frequency`, `dates`, `time_labels`, `cohort_id` |

## Methodology

### Recursive Inversion Equations

Given transformed observations ``z_1, \dots, z_m`` and pre-sample level anchors ``x_0`` (or ``x_0, x_1``), `inverse_tcode` integrates recursively to recover original levels ``\hat{x}_t``:

```math
\begin{aligned}
\text{code } 2:\;& \hat{x}_t = \hat{x}_{t-1} + z_t, &
\text{code } 3:\;& \widehat{\Delta x}_t = \widehat{\Delta x}_{t-1} + z_t,\;\; \hat{x}_t = \hat{x}_{t-1} + \widehat{\Delta x}_t, \\
\text{code } 5:\;& \hat{x}_t = \exp\!\bigl(\ln \hat{x}_{t-1} + z_t\bigr), &
\text{code } 6:\;& \widehat{\Delta \ln x}_t = \widehat{\Delta \ln x}_{t-1} + z_t,\;\; \hat{x}_t = \exp\!\bigl(\ln \hat{x}_{t-1} + \widehat{\Delta \ln x}_t\bigr), \\
\text{code } 7:\;& \hat{g}_t = \hat{g}_{t-1} + z_t,\;\; \hat{x}_t = \hat{x}_{t-1}(1 + \hat{g}_t)
\end{aligned}
```

where:
- ``\hat{x}_0 = x_0`` initializes first-order codes (`2`, `5`)
- ``\widehat{\Delta x}_0 = x_1 - x_0``, ``\widehat{\Delta \ln x}_0 = \ln x_1 - \ln x_0``, and ``\hat{g}_0 = x_1 / x_0 - 1`` initialize second-order codes (`3`, `6`, `7`)
- codes `1` and `4` invert point-by-point via ``\hat{x}_t = z_t`` and ``\hat{x}_t = \exp(z_t)`` without requiring `x_prev`

In `apply_filter`, each filter reports a valid index range ``[a_j, b_j]`` (`1:T` for HP, Beveridge–Nelson, Boosted HP, X-13, and Bandpass; interior subranges for Hamilton and Baxter–King). Every column is sliced to ``[\max_j a_j,\, \min_j b_j]`` so multivariate models receive synchronized panels.

### Error Diagnostics

- `DataValidationError`: raised by vector `apply_tcode(y, tc)` (or container `apply_tcode(d; strict=true)`) when `tc ∈ (4, 5, 6)` encounters non-positive entries or `tc == 7` encounters zero lagged denominators (when `strict=false`, container `apply_tcode` emits a warning and falls back to code `2` while adjusting the row-loss budget); raised when trimming leaves fewer than `1` observation; or raised by `apply_filter` when filter valid ranges have an empty intersection.
- `ArgumentError`: raised on `tcode ∉ 1:7`, mismatched `tcodes` or `specs` lengths, missing or short `x_prev` in `inverse_tcode`, unknown filter symbols, or invalid `component ∉ (:cycle, :trend)`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Missing Data Imputation](@ref missing_data_imputation), [Macroeconomic Benchmark Datasets](@ref macroeconomic_datasets), [Hodrick-Prescott Filtering](@ref hp_filter), [Hamilton Regression Filter](@ref hamilton_filter), [Band-Pass Filtering](@ref bandpass_filters), [Seasonal Adjustment](@ref seasonal_adjustment), [Data Architecture API](@ref api_data).
