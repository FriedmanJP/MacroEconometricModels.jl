# [Time Series Containers](@id time_series_data)

[`TimeSeriesData`](@ref) stores univariate or multivariate observation-major time series together with element precision (`Float32` or `Float64`), sampling [`Frequency`](@ref), calendar dates, integer period indices, FRED transformation codes, variable descriptions, and bibliographic keys. It supports inclusive `Pair` calendar interval slicing, zero-copy views, immutable column ergonomics, frequency aggregation and econometric temporal disaggregation, mixed-frequency calendar alignment, and ragged-edge inspection.

```@setup ts_cont
using MacroEconometricModels, DataFrames, Dates, Random
rng = Xoshiro(2026)

md = load_example(:fred_md)
qd = load_example(:fred_qd)
frb = load_example(:frb_daily)
macro_ts = dropna(qd[:, ["GDPC1", "GDPCTPI", "FEDFUNDS"]])
```

## Syntax

```julia
# Matrix, vector, and DataFrame constructors
ts = TimeSeriesData(data::AbstractMatrix{T}; varnames=nothing, frequency=Other,
                    tcode=nothing, time_index=nothing, desc="", vardesc=nothing,
                    source_refs=Symbol[], dates=nothing)
ts = TimeSeriesData(data::AbstractVector{T}; varname="x1", frequency=Other, tcode=1,
                    time_index=nothing, desc="", vardesc=nothing,
                    source_refs=Symbol[], dates=nothing)
ts = TimeSeriesData(df::DataFrame; frequency=Other, varnames=nothing, tcode=nothing,
                    time_index=nothing, desc="", vardesc=nothing,
                    source_refs=Symbol[], dates=nothing)

# 2D indexing, inclusive Pair calendar windowing, and zero-copy views
sub = ts[rows, cols]                             # sub-container, vector, or scalar
win = ts["1985Q1" => "2007Q4", [:GDPC1, :FEDFUNDS]]
vw  = @view ts["2000Q1" => "2019Q4", :]          # zero-copy SubArray into ts.data

# Immutable ergonomics, metadata updates, and diagnostics
ts2 = with_vars(ts, :spread => r -> r.DGS10 - r.DGS3MO)
ts3 = keep_vars(ts2, [:DGS10, :spread]);   ts4 = drop_vars(ts2, :DGS3MO)
ts5 = rename_vars(ts3, :spread => :term_spread)
ts6 = subset_data(ts, "1990Q1" => "2019Q4");   ts7 = drop_missing(ts; vars=nothing)
s   = describe_data(ts);   dg = diagnose(ts);   validate_for_model(ts, :var)

# Frequency conversion, alignment, and ragged-edge management
ts_m = aggregate_frequency(d, Monthly; agg=:mean, complete_only=true)
ts_h = disaggregate_frequency(d_low, Monthly; indicators=ind, method=:chow_lin, conversion=:mean)
mf   = align_data(ts_a, ts_b; join=:outer, target_frequency=nothing, low_freq_anchor=:end)
re   = inspect_ragged_edge(ts)
bc   = trim_ragged_edge(ts; mode=:balanced_core, vars=nothing)
core = extract_balanced(ts; vars=nothing);   pad = pad_horizon(ts, 4)
```

## Quick Start

Slice the Great Moderation window directly on bundled **FRED-QD** dates using inclusive `Pair` syntax (zero type piracy on `Base.:(:)`), and report its summary statistics:

```@example ts_cont
win_gm = qd["1985Q1" => "2007Q4", ["GDPC1", "GDPCTPI", "FEDFUNDS"]]
report(describe_data(win_gm))
```

Transform the stationary block with `apply_tcode` and dispatch the container directly into `estimate_var`:

```@example ts_cont
macro_stat = apply_tcode(macro_ts)
var_fit = estimate_var(macro_stat, 2)
report(var_fit)
```

## Model Specification

A typed time-series container represents an ordered multivariate sample paired with frequency, period index, calendar dates, and per-series transformation metadata [mccracken_ng2020](@cite), [lutkepohl2005](@cite):

```math
\mathcal{D}_{\text{ts}} = \bigl(X \in \mathbb{R}^{T \times k},\; \tau \in \mathbb{Z}^{T},\; \delta,\; \phi \in \mathcal{F},\; \kappa \in \{1, \dots, 7\}^{k}\bigr)
```

where:
- ``X`` (`data`) is the observation-major ``T \times k`` dense matrix in element type `T <: AbstractFloat`
- ``\tau`` (`time_index`) is the length-``T`` integer period index vector (default `1:T`)
- ``\delta`` (`dates`) is an optional length-``T`` vector of `Dates.Date`, `Dates.DateTime`, or `String` calendar stamps
- ``\phi`` (`frequency`) is a [`Frequency`](@ref) enum value (`Daily`, `Weekly`, `Monthly`, `Quarterly`, `SemiAnnual`, `Yearly`, `Mixed`, or `Other`)
- ``\kappa`` (`tcode`) stores per-variable FRED stationarity transformation codes in ``\{1, \dots, 7\}``

For fixed-ratio temporal disaggregation with ratio ``s`` (e.g., ``s = 3`` for quarterly to monthly), [`disaggregate_frequency`](@ref) enforces exact linear aggregation constraints ``C y_H = y_L`` while minimizing quadratic first-difference adjustments (Denton–Cholette [denton1971](@cite), [cholette1984](@cite)) or computing GLS projections under AR(1) (Chow–Lin [chow_lin1971](@cite)), random-walk (Fernández [fernandez1981](@cite)), or random-walk-Markov (Litterman [litterman1983](@cite)) disturbances.

## Empirical Usage

### Calendar Interval Slicing and Immutable Ergonomics

Inclusive `Pair` endpoints accept quarters (`"1985Q1" => "2007Q4"`), months (`"2000-01" => "2019-12"`), half-years, years, ISO dates, `Dates.Date`, `Dates.DateTime`, or integer `time_index`. Immutable column helpers—`with_vars`, `keep_vars`, `drop_vars`, `rename_vars`, `subset_data`, and `drop_missing`—never mutate the source container:

```@example ts_cont
rates = keep_vars(frb, ["DGS3MO", "DGS2", "DGS10"])
rates = with_vars(rates, :term_spread => r -> r.DGS10 - r.DGS3MO)
rates = subset_data(rates, "2022-01-01" => "2025-12-31")
rates = rename_vars(drop_vars(rates, :DGS2), :term_spread => :slope_10y_3m)
report(describe_data(drop_missing(rates)))
```

### Frequency Aggregation and Temporal Disaggregation

`aggregate_frequency` converts business-day **FRB H.10/H.15** series (`:frb_daily`) cleanly into complete monthly averages or quarterly end-of-period observations, while `disaggregate_frequency` interpolates quarterly `GDPC1` onto monthly frequency using calendar-aligned **FRED-MD** `INDPRO` as the high-frequency indicator:

```@example ts_cont
frb_q = aggregate_frequency(frb[:, ["DGS3MO", "DGS10"]], Quarterly; agg=:last, complete_only=true)
report(describe_data(frb_q))
```

```@example ts_cont
gdpc_win = qd["2000Q1" => "2019Q4", ["GDPC1"]]
ind_win = md["2000-01" => "2019-12", ["INDPRO"]]
gdpc_m = disaggregate_frequency(gdpc_win, Monthly; indicators=ind_win,
                                method=:chow_lin, conversion=:mean)
report(describe_data(gdpc_m))
```

### Mixed-Frequency Alignment and Ragged-Edge Inspection

`align_data` assembles monthly **FRED-MD** and quarterly **FRED-QD** indicators onto a single monthly calendar grid in one call (`low_freq_anchor=:end` places quarterly releases in months 3, 6, 9, and 12 with `NaN` elsewhere). `inspect_ragged_edge` reports leading pre-inception spans, interior gaps, trailing lags, and the longest contiguous balanced core extracted by `extract_balanced`:

```@example ts_cont
mf = align_data(md[:, ["INDPRO", "UNRATE"]], qd[:, ["GDPC1", "PAYEMS"]];
                join=:left, low_freq_anchor=:end)
report(inspect_ragged_edge(mf))
```

```@example ts_cont
qd_ragged = qd[:, ["GDPC1", "PAYEMS", "INDPRO", "UNRATE", "HOUST"]]
report(inspect_ragged_edge(qd_ragged))
```

```@example ts_cont
qd_bal = extract_balanced(qd_ragged)
validate_for_model(qd_bal, :var)
report(diagnose(qd_bal))
```

### Visual Inspection

`plot_result` dispatches directly on `TimeSeriesData` to render multivariate trajectory panels and pairwise correlation heatmaps:

```julia
plot_result(macro_stat)
plot_result(macro_stat; view=:correlations)
```

![Multivariate time series trajectories](../assets/plots/data_timeseries.svg)
![Multivariate time series trajectories (dark)](../assets/plots/data_timeseries_dark.svg)

![Time series correlation heatmap](../assets/plots/data_timeseries_corr.svg)
![Time series correlation heatmap (dark)](../assets/plots/data_timeseries_corr_dark.svg)

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `frequency` | `Frequency` | `Other` | Sampling frequency (`Daily`, `Weekly`, `Monthly`, `Quarterly`, `SemiAnnual`, `Yearly`, `Mixed`, `Other`) |
| `tcode` | `Union{Vector{Int},Nothing}` | `nothing` | Per-variable FRED transformation codes in `1:7` (all `1` when omitted) |
| `dates` | `Union{AbstractVector,Nothing}` | `nothing` | `Date`, `DateTime`, or `String` labels (auto-detected from `DataFrame`) |
| `vars` | `Union{AbstractVector,Nothing}` | `nothing` | Column subset selector for `drop_missing`, `subset_data`, `trim_ragged_edge`, and `extract_balanced` |
| `agg` | `Union{Symbol,AbstractDict,AbstractVector{Symbol}}` | `:mean` | Rule for `aggregate_frequency` (`:mean`, `:sum`, `:last`, `:first`, `:median`, `:min`, `:max`) |
| `complete_only` | `Bool` | `true` | Drop incomplete boundary buckets and propagate `NaN` inside `aggregate_frequency` |
| `indicators` | `Union{TimeSeriesData,Nothing}` | `nothing` | High-frequency indicator container aligned to `target` in `disaggregate_frequency` |
| `method` | `Symbol` | `:denton_cholette` | Disaggregation rule (`:denton_cholette`, `:denton`, `:chow_lin`, `:fernandez`, `:litterman`) |
| `conversion` | `Symbol` | `:sum` | Linear aggregation constraint in `disaggregate_frequency` (`:sum`, `:mean`, `:last`, `:first`) |
| `rho` | `Union{Nothing,Real}` | `nothing` | Optional AR(1) parameter in `(-1, 1)` for `:chow_lin` / `:litterman` (ML if `nothing`) |
| `include_intercept` | `Bool` | `true` | Include a constant regressor in GLS disaggregation methods |
| `join` | `Symbol` | `:outer` | Row join mode in `align_data` (`:outer`, `:inner`, `:left`, `:right`) |
| `target_frequency` | `Union{Nothing,Frequency}` | `nothing` | Output frequency in `align_data` (highest ordered input frequency if `nothing`) |
| `low_freq_anchor` | `Symbol` | `:end` | Release placement in `align_data` (`:end` = months 3/6/9/12; `:start` = months 1/4/7/10) |
| `rename_duplicates` | `Bool` | `true` | Disambiguate colliding variable names (`_2`, `_3`, …) in `align_data` |
| `mode` | `Symbol` | `:balanced_core` | Trimming rule in `trim_ragged_edge` (`:balanced_core` or `:all_missing`) |

## Stored Results

| Type | Key Fields | Accessors and Protocols |
|---|---|---|
| `TimeSeriesData{T}` | `data`, `varnames`, `frequency`, `tcode`, `time_index`, `T_obs`, `n_vars`, `desc`, `vardesc`, `source_refs`, `dates` | `nobs`, `nvars`, `varnames`, `frequency`, `time_index`, `dates`, `to_matrix`, `to_vector`, `Tables.columns`, `report`, `refs` |
| `RaggedEdgeSummary{T}` | `varnames`, `first_obs`, `last_obs`, `first_dates`, `last_dates`, `n_leading`, `n_trailing`, `n_interior`, `pct_observed`, `balanced_start`, `balanced_end`, `T_obs`, `frequency` | `report`, `show`, `Tables.columns`, `Tables.schema`, `DataFrame`, `write_csv` |
| `DataSummary` | `varnames`, `n`, `mean`, `std`, `min`, `p25`, `median`, `p75`, `max`, `skewness`, `kurtosis` | `report`, `show`, `Tables.columns`, `DataFrame`, `write_csv` |
| `DataDiagnostic` | `n_nan`, `n_inf`, `is_constant`, `is_short`, `varnames`, `is_clean` | `report`, `show`, `Tables.columns`, `DataFrame`, `write_csv` |

## Methodology

### Constrained Temporal Disaggregation and Summary Moments

In GLS temporal disaggregation, given low-frequency vector ``y_L \in \mathbb{R}^{T_L}``, high-frequency design matrix ``X \in \mathbb{R}^{T_H \times k}``, aggregation matrix ``C \in \mathbb{R}^{T_L \times T_H}``, and disturbance covariance ``\Sigma_H(\rho)``, the Best Linear Unbiased estimate satisfies ``C \hat{y}_H = y_L`` exactly:

```math
\hat{y}_H = X \hat{\beta}_{\text{GLS}} + \Sigma_H(\rho) C' \bigl(C \Sigma_H(\rho) C'\bigr)^{-1}\bigl(y_L - C X \hat{\beta}_{\text{GLS}}\bigr)
```

where:
- ``\hat{\beta}_{\text{GLS}} = (X_L' V_L^{-1} X_L)^{-1} X_L' V_L^{-1} y_L`` with ``X_L = C X`` and ``V_L = C \Sigma_H(\rho) C'``
- ``\rho \in (-1, 1)`` is chosen by profiled Gaussian maximum likelihood when `rho=nothing`
- `pad_horizon(d, h)` appends ``h`` trailing `NaN` rows with frequency-aware extrapolated calendar dates for out-of-sample forecasting

### Error Diagnostics

- `DataValidationError`: raised when `T_obs < 1`, `n_vars < 1`, `drop_missing` or `extract_balanced` yields zero rows, disaggregation inputs contain non-finite or non-contiguous periods, or `validate_for_model` detects dimension mismatches.
- `ArgumentError`: raised on invalid/inverted `Pair` window endpoints, unknown selectors, invalid `agg`/`method`/`join`/`low_freq_anchor`/`mode` tokens, `horizon < 0`, or `rho ∉ (-1, 1)`.
- `SingularSystemError`: raised when a temporal disaggregation covariance matrix fails Cholesky factorization even after jitter stabilization.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Panel Data Containers](@ref panel_data), [Cross-Section Containers](@ref cross_section_data), [Tabular Interoperability](@ref tables_interoperability), [Macroeconomic Benchmark Datasets](@ref macroeconomic_datasets), [Stationarity Transformations](@ref stationarity_transforms), [Missing Data Imputation](@ref missing_data_imputation), [Data Architecture API](@ref api_data).
