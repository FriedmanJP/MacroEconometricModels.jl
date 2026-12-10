# [Tabular Interoperability](@id tables_interoperability)

Every data container ([`TimeSeriesData`](@ref), [`PanelData`](@ref), [`CrossSectionData`](@ref), [`IOData`](@ref)), summary object ([`DataSummary`](@ref), [`DataDiagnostic`](@ref)), fitted model coefficient table (`ModelCoefTable`), and dynamic array result (`ImpulseResponse`, `FEVD`, `HistoricalDecomposition`, forecasts) implements the `Tables.jl` source interface (`istable`, `columnaccess`, `rowaccess`, `schema`, `columns`, `rows`). Containers convert bidirectionally with `DataFrame` without precision loss and export cleanly to RFC-4180 CSV via pure-`Base` [`write_csv`](@ref).

```@setup tbl_interop
using MacroEconometricModels, DataFrames, Dates, Random
const Tables = MacroEconometricModels.Tables
rng = Xoshiro(2026)

qd = load_example(:fred_qd)
macro_raw = dropna(qd[:, ["GDPC1", "GDPCTPI", "FEDFUNDS"]])
qdates = collect(Date(1959, 1, 1):Month(3):(Date(1959, 1, 1) + Month(3 * (nobs(macro_raw) - 1))))
macro_ts = with_dates(macro_raw, qdates)
grunfeld = load_example(:grunfeld)
```

## Syntax

```julia
# Tables.jl source protocol (zero-copy column/row access and O(1) schemas)
Tables.istable(typeof(x))          # true for all containers, summaries, and results
sch  = Tables.schema(x)            # Tables.Schema{names, types}
cols = Tables.columns(x)           # NamedTuple of typed columns
df   = DataFrame(x)                # materialize any Tables.jl source as DataFrame

# Bidirectional DataFrame -> container constructors
ts = TimeSeriesData(df; frequency=Quarterly)
pd = xtset(df, :group, :time; frequency=Yearly, cohort=nothing)
cs = CrossSectionData(df)

# Array extraction, tidy long tables, and pure-Base RFC-4180 CSV export
M  = to_matrix(d);                 v  = to_vector(ts, var)
lt = long_table(res)               # tidy long DataFrame for IRF, FEVD, HD, forecasts
write_csv(x, path)                 # write any container, summary, or Tables.jl source to CSV
```

## Quick Start

Materialize a dated `TimeSeriesData` container as a `DataFrame` via `Tables.jl` and inspect its leading five quarters:

```@example tbl_interop
df_macro = DataFrame(macro_ts)
first(df_macro, 5)
```

Convert a `DataSummary` directly to a `DataFrame` for downstream programmatic pipelines:

```@example tbl_interop
DataFrame(describe_data(macro_ts))
```

## Model Specification

Each data container exposes a deterministic, collision-safe `Tables.Schema` preserving exact element types `T <: AbstractFloat` and prepending structural index columns when present [mccracken_ng2020](@cite), [grunfeld1958](@cite):

```math
\mathcal{S}(\mathcal{D}) = \bigl(\mathcal{N}_{\text{meta}} \cup \mathcal{N}_{\text{var}},\; \mathcal{T}_{\text{meta}} \cup \{T, \dots, T\}\bigr)
```

where:
- ``\mathcal{N}_{\text{meta}}`` is the tuple of prepended index column symbols (`(:date,)` for dated `TimeSeriesData`, `(:group, :time)` or `(:group, :time, :cohort)` for `PanelData`, empty for `CrossSectionData`, and sector accounting columns for `IOData`)
- ``\mathcal{N}_{\text{var}}`` is the sanitized tuple of variable column symbols (automatically disambiguating duplicate names with `_2`, `_3`, ... and prefixing metadata keys with `_` if a data variable already uses `:date`, `:group`, `:time`, or `:cohort`)
- ``\mathcal{T}_{\text{meta}}`` stores exact metadata types (`eltype(dates)` for `TimeSeriesData`; `String`, `Int` or `eltype(time_labels)`, and `Int` for `PanelData`) while every data column retains element type `T`

## Empirical Usage

### Lossless Container Round-Trips

Converting a dated `TimeSeriesData` to a `DataFrame` and reconstructing it via `TimeSeriesData(df; frequency=Quarterly)` automatically detects the `Dates.Date` column and restores both the numeric matrix and calendar dates without loss:

```@example tbl_interop
ts_roundtrip = TimeSeriesData(df_macro; frequency=Quarterly)
report(describe_data(ts_roundtrip))
```

### Tidy Result Extraction

On `PanelData`, `Tables.columns` materializes entity labels (`:group`), period identifiers (`:time`), optional treatment cohorts (`:cohort`), and all numeric variables. Fitted models and post-estimation array results stream cleanly into `DataFrame` via `coeftable` and `long_table` [lutkepohl2005](@cite):

```@example tbl_interop
first(DataFrame(grunfeld), 6)
```

```@example tbl_interop
var_fit = estimate_var(apply_tcode(macro_ts), 2)
ir = irf(var_fit, 8; method=:cholesky, ci_method=:none)
first(long_table(ir), 8)
```

### Pure-Base CSV Export

`write_csv(x, path)` writes any data container, `DataSummary`, `DataDiagnostic`, `ModelCoefTable`, or `Tables.jl` source to an RFC-4180 CSV file using only Julia `Base` I/O (requiring zero external CSV packages):

```@example tbl_interop
csv_path = tempname() * ".csv"
write_csv(describe_data(macro_ts), csv_path)
rm(csv_path; force=true)
report(describe_data(macro_ts))
```

To ingest external CSV files into containers, parse the file with any `Tables.jl`-compatible reader or `DelimitedFiles.readdlm` into a `DataFrame` and pass that `DataFrame` directly to `TimeSeriesData(df)`, `xtset(df, :id, :t)`, or `CrossSectionData(df)`.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `frequency` | `Frequency` | `Other` | Sampling frequency preserved when reconstructing `TimeSeriesData(df)` or `xtset(df, ...)` |
| `varnames` | `Union{Vector{String},Nothing}` | `nothing` | Optional column-name override during `DataFrame` ingestion |
| `cohort` | `Union{Symbol,AbstractString,Nothing}` | `nothing` | Optional cohort column name when re-registering a `DataFrame` via `xtset` |
| `dates` | `Union{AbstractVector,Nothing}` | `nothing` | Explicit date vector overriding automatic `Date`/`DateTime`/`"date"` column detection |

## Stored Results

| Source Type | `Tables.schema` Column Layout | Schema Cost |
|---|---|---|
| `TimeSeriesData{T}` | `[:date,] var₁, …, varₖ` (`_date` on collision) | ``O(k)`` |
| `PanelData{T}` | `:group, :time, [:cohort,] var₁, …, varₖ` (`_`-prefixed on collision) | ``O(k)`` |
| `CrossSectionData{T}` | `var₁, …, varₖ` | ``O(k)`` |
| `IOData{T}` | `:sector, :intermediate_sales, :final_demand, :intermediate_purchases, :value_added, :gross_output` | ``O(1)`` |
| `DataSummary` | `:variable, :n, :mean, :std, :min, :p25, :median, :p75, :max, :skewness, :kurtosis` | ``O(1)`` |
| `DataDiagnostic` | `:variable, :n_nan, :n_inf, :is_constant, :is_short, :is_clean` | ``O(1)`` |
| `ModelCoefTable` | `:term, :estimate, :std_error, :stat, :p_value, :ci_lower, :ci_upper` (plus model block/equation keys) | ``O(1)`` |
| `ImpulseResponse` / `FEVD` / forecasts | Tidy long schema from `long_table(res)` (`0:H-1` horizons for IRFs; `1:H` for forecasts/FEVDs) | ``O(H n^2)`` |

## Methodology

### RFC-4180 CSV Serialization

`write_csv` formats each column vector sequentially via `Tables.columns`, escaping fields that contain commas, double quotes, or line breaks by doubling embedded quotes and enclosing the field in `"..."`. Missing values serialize as empty strings and non-finite `NaN` values serialize cleanly for interoperability with external statistical tools.

To guarantee valid `NamedTuple` schemas for arbitrary user variable names, `_unique_col_syms` maps empty names to `Symbol("x$i")` and appends numeric suffixes (`_2`, `_3`, ...) to repeated column labels before constructing `Tables.Schema` and `Tables.columns`.

### Error Diagnostics

- `DataValidationError`: raised when `TimeSeriesData(df)`, `xtset(df, ...)`, or `CrossSectionData(df)` receives a `DataFrame` containing no numeric columns.
- `ArgumentError`: raised when `to_vector(ts)` is called on a multivariate `TimeSeriesData` without specifying a column selector, or when a requested column selector does not match any variable in the container.
- `SystemError`: raised by `write_csv` if the destination directory does not exist or is not writable.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Time Series Containers](@ref time_series_data), [Panel Data Containers](@ref panel_data), [Cross-Section Containers](@ref cross_section_data), [Result Table Extraction](@ref tidy_result_tables), [Formatted Estimation Tables](@ref estimation_reporting), [Data Architecture API](@ref api_data).
