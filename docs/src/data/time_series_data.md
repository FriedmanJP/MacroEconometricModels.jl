# [Time Series Containers](@id time_series_data)

[`TimeSeriesData`](@ref) stores univariate or multivariate observation-major time series together with element precision (`Float32` or `Float64`), sampling [`Frequency`](@ref), calendar dates, integer period indices, FRED transformation codes, variable descriptions, and bibliographic source keys. Metadata travels intact across 2D slicing, date-range filtering, cleaning, and every downstream time-series or multivariate estimator.

```@setup ts_cont
using MacroEconometricModels, DataFrames, Dates, Random
rng = Xoshiro(2026)

qd = load_example(:fred_qd)
macro_raw = dropna(qd[:, ["GDPC1", "GDPCTPI", "FEDFUNDS"]])
qdates = collect(Date(1959, 1, 1):Month(3):(Date(1959, 1, 1) + Month(3 * (nobs(macro_raw) - 1))))
macro_ts = with_dates(macro_raw, qdates)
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

# 2D indexing (4-way contract: sub-container, column vector, row vector, scalar)
sub = ts[rows, cols]              # (collection, collection) -> TimeSeriesData{T}
col = ts[rows, col_sel]           # (collection, single)     -> Vector{T}
row = ts[row_sel, cols]           # (single, collection)     -> Vector{T}
val = ts[row_sel, col_sel]        # (single, single)         -> T

# Metadata updates, diagnostics, and raw array access
ts2 = with_dates(ts, dts);        set_dates!(ts, dts)
ts3 = with_desc(ts, text);        set_desc!(ts, text)
set_vardesc!(ts, var, text);      rename_vars!(ts, old => new)
set_time_index!(ts, idx)
s   = describe_data(ts);          dg = diagnose(ts)
dc  = dropna(ts; vars=nothing);   dk = keeprows(ts, mask_or_indices)
validate_for_model(ts, model_type::Symbol)
M   = to_matrix(ts);              v  = to_vector(ts, var)
```

## Quick Start

Attach typed `Dates.Date` labels to the quarterly **FRED-QD** macro block, slice the Great Moderation subsample (`1985Q1`–`2007Q4`), and report per-variable summary statistics:

```@example ts_cont
win = macro_ts[Date(1985, 1, 1):Month(3):Date(2007, 10, 1), [:GDPC1, :GDPCTPI, :FEDFUNDS]]
report(describe_data(win))
```

Transform the stationary block with `apply_tcode` and dispatch the container directly into `estimate_var` without manual matrix conversion:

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
- ``X`` (`data`) is the observation-major ``T \times k`` dense matrix in element type `T <: AbstractFloat` (`Float64`, `Float32`, or other IEEE floats)
- ``\tau`` (`time_index`) is the length-``T`` integer observation index vector (default `1:T`)
- ``\delta`` (`dates`) is an optional length-``T`` vector of `Dates.Date`, `Dates.DateTime`, or `String` calendar labels (empty `String[]` when unset)
- ``\phi`` (`frequency`) is a [`Frequency`](@ref) enum value (`Daily`, `Monthly`, `Quarterly`, `Yearly`, `Mixed`, or `Other`)
- ``\kappa`` (`tcode`) stores per-variable FRED stationarity transformation codes in ``\{1, \dots, 7\}`` (defaulting to all `1` = levels)

Matrix and vector constructors preserve any `AbstractFloat` element type (`Float32` or `Float64`), while integer or mixed numeric arrays promote to `Float64`. Constructing `TimeSeriesData(df)` from a `DataFrame` extracts all numeric columns (`eltype <: Union{Missing, Number}`), maps `missing` entries to `NaN`, and automatically captures the first complete `Dates.Date`, `Dates.DateTime`, or string `"date"` column into `dates`.

## Empirical Usage

### Date-Range Slicing

All four combinations of row and column selectors obey one uniform 2D `getindex` contract: two collections return a sliced `TimeSeriesData{T}` preserving `varnames`, `tcode`, `time_index`, `dates`, `vardesc`, and `source_refs`; one collection and one scalar return a `Vector{T}`; and two scalars return a single element of type `T`. Row selectors accept integer indices, ranges, boolean masks, or typed `Dates.Date`/`Dates.DateTime`/`String` values matching `dates(ts)`. Column selectors accept integers, `Symbol`s, or `String`s:

```@example ts_cont
post_2000 = macro_ts[Date(2000, 1, 1):Month(3):Date(2019, 10, 1), ["GDPC1", "FEDFUNDS"]]
post_2000 = with_desc(post_2000, "US real GDP and federal funds rate, 2000Q1-2019Q4")
rename_vars!(post_2000, :GDPC1 => :RealGDP)
report(describe_data(post_2000))
```

### Diagnostic Screening

Before passing a time series to estimation routines, `diagnose(ts)` audits every variable for `NaN`, `Inf`, zero variance, and short length (`T_obs < 10`), while `validate_for_model(ts, model_type)` checks dimensionality compatibility (e.g., univariate `:arima` vs. multivariate `:var`):

```@example ts_cont
raw_check = qd[:, ["GDPC1", "INDPRO", "CPIAUCSL", "FEDFUNDS"]]
report(diagnose(raw_check))
```

Filtering rows with `dropna` or `keeprows` removes incomplete observations while preserving dates, frequencies, and transformation codes:

```@example ts_cont
clean_check = dropna(raw_check)
validate_for_model(clean_check, :var)
report(diagnose(clean_check))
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
| `varnames` | `Union{Vector{String},Nothing}` | `nothing` | Override variable names (`["x1", ...]` for arrays; numeric column names for `DataFrame`) |
| `varname` | `String` | `"x1"` | Single variable name in the univariate `TimeSeriesData(::AbstractVector)` constructor |
| `frequency` | `Frequency` | `Other` | Observation frequency metadata (`Daily`, `Monthly`, `Quarterly`, `Yearly`, `Mixed`, `Other`) |
| `tcode` | `Union{Vector{Int},Nothing}` | `nothing` | Per-variable FRED transformation codes in `1:7` (defaults to all `1` = levels; scalar `1` for vectors) |
| `time_index` | `Union{Vector{Int},Nothing}` | `nothing` | Integer period identifiers (defaults to `1:T_obs`) |
| `dates` | `Union{AbstractVector,Nothing}` | `nothing` | `Vector{Date}`, `Vector{DateTime}`, or `Vector{String}` period labels (auto-detected from `DataFrame`) |
| `desc` | `AbstractString` | `""` | Dataset-level description metadata (updated immutably via `with_desc` or `set_desc!`) |
| `vardesc` | `Union{Dict{String,String},Nothing}` | `nothing` | Per-variable description dictionary keyed by variable name |
| `source_refs` | `Vector{Symbol}` | `Symbol[]` | Citation keys from `data/references.toml` queried via `refs(ts)` |
| `vars` | `Union{AbstractVector,Nothing}` | `nothing` | Column subset (`Int`, `Symbol`, or `String`) checked by `dropna` (default: all columns) |

## Stored Results

| Type | Fields | Accessors and Protocols |
|---|---|---|
| `TimeSeriesData{T}` | `data::Matrix{T}`, `varnames::Vector{String}`, `frequency::Frequency`, `tcode::Vector{Int}`, `time_index::Vector{Int}`, `T_obs::Int`, `n_vars::Int`, `desc::String`, `vardesc::Dict{String,String}`, `source_refs::Vector{Symbol}`, `dates` | `nobs`, `nvars`, `varnames`, `frequency`, `time_index`, `dates`, `desc`, `vardesc`, `to_matrix`, `to_vector`, `Matrix`, `Vector`, `size`, `length`, `Tables.columns`, `report`, `refs` |
| `DataSummary` | `varnames`, `n`, `mean`, `std`, `min`, `p25`, `median`, `p75`, `max`, `skewness`, `kurtosis`, `T_obs`, `n_vars`, `frequency` | `report`, `show`, `Tables.columns`, `Tables.schema`, `DataFrame`, `write_csv` |
| `DataDiagnostic` | `n_nan`, `n_inf`, `is_constant`, `is_short`, `varnames`, `is_clean` | `report`, `show`, `Tables.columns`, `Tables.schema`, `DataFrame`, `write_csv` |
| `Frequency` | Enum values `Daily`, `Monthly`, `Quarterly`, `Yearly`, `Mixed`, `Other` | `frequency(ts)` |

## Methodology

### Summary Moment Computations

For each variable column ``x``, `describe_data` filters to finite values ``\{x_{(1)} \le \dots \le x_{(n)}\}`` and computes the finite-sample mean ``\bar{x}``, Bessel-corrected standard deviation ``s``, linear-interpolated quantiles at position ``h = (n - 1)p + 1`` (``p \in \{0.25, 0.50, 0.75\}``), and method-of-moments skewness and excess kurtosis normalized by the population second central moment ``m_2``:

```math
m_r = \frac{1}{n}\sum_{i=1}^{n} (x_i - \bar{x})^r,
\qquad
\text{Skew} = \frac{m_3}{m_2^{3/2}},
\qquad
\text{Kurt}_{\text{excess}} = \frac{m_4}{m_2^2} - 3
```

where:
- ``n`` is the number of finite (`isfinite`) observations in the column
- ``\bar{x} = \frac{1}{n}\sum_{i=1}^{n} x_i`` is the column mean over finite entries
- ``m_r`` (``r = 2, 3, 4``) are the population central moments sharing divisor ``n`` so skewness and excess kurtosis use one consistent scale

### Error Diagnostics

`TimeSeriesData` construction, indexing, metadata setters, and model validation enforce invariants through typed exceptions:

- `DataValidationError`: thrown when `T_obs < 1` or `n_vars < 1`; when `TimeSeriesData(df)` finds no numeric columns; when `dropna` leaves zero rows; or when `validate_for_model` detects a dimensionality mismatch (such as passing a multi-column container to `:arima` or a single column to `:var`).
- `ArgumentError`: thrown when `varnames`, `tcode`, `time_index`, or `dates` lengths mismatch `n_vars`/`T_obs`; when any `tcode` lies outside `1:7`; when `set_dates!` receives a date vector whose element type differs from `typeof(d.dates)` (use `with_dates` to switch date types); or on unknown variable or date selectors.
- `BoundsError`: thrown by `keeprows` when an integer index lies outside `1:T_obs`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Panel Data Containers](@ref panel_data), [Cross-Section Containers](@ref cross_section_data), [Tabular Interoperability](@ref tables_interoperability), [Macroeconomic Benchmark Datasets](@ref macroeconomic_datasets), [Stationarity Transformations](@ref stationarity_transforms), [Missing Data Imputation](@ref missing_data_imputation), [Data Architecture API](@ref api_data).
