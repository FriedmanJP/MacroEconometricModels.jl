# [Tabular Interoperability](@id tables_interoperability)

Every data container ([`TimeSeriesData`](@ref), [`PanelData`](@ref), [`CrossSectionData`](@ref), [`IOData`](@ref)), diagnostic and summary table ([`DataSummary`](@ref), [`DataDiagnostic`](@ref), [`RaggedEdgeSummary`](@ref), [`OutlierDiagnostic`](@ref), [`MissingDiagnostic`](@ref)), pooled multiple-imputation model ([`MIPooledModel`](@ref)), fitted coefficient table (`ModelCoefTable`), and dynamic array result (`ImpulseResponse`, `FEVD`, `HistoricalDecomposition`, forecasts) implements the `Tables.jl` source interface (`istable`, `columnaccess`, `rowaccess`, `schema`, `columns`, `rows`). Containers round-trip losslessly with `DataFrame` and export cleanly to RFC-4180 CSV via pure-`Base` [`write_csv`](@ref).

```@setup tbl_interop
using MacroEconometricModels, DataFrames, Dates, Random
const Tables = MacroEconometricModels.Tables
rng = Xoshiro(2026)

md = load_example(:fred_md)
qd = load_example(:fred_qd)
macro_ts = dropna(qd[:, ["GDPC1", "GDPCTPI", "FEDFUNDS"]])
grunfeld = load_example(:grunfeld)
ddcg = load_example(:ddcg)
counties = load_example(:us_counties)
mroz = load_example(:mroz)
```

## Syntax

```julia
# Tables.jl source protocol (zero-copy column/row access and O(1) schemas)
Tables.istable(typeof(x))          # true for containers, diagnostics, MI models, and results
sch  = Tables.schema(x)            # Tables.Schema{names, types}
cols = Tables.columns(x)           # NamedTuple of typed columns
df   = DataFrame(x)                # materialize any Tables.jl source as DataFrame

# Bidirectional DataFrame -> container constructors
ts = TimeSeriesData(df; frequency=Quarterly)
pd = xtset(df, :group, :time; frequency=Yearly, cohort=nothing)
cs = CrossSectionData(df; id_col=:obs_label, weight_col=:weight)

# Diagnostic, MI, tidy array extraction, and pure-Base RFC-4180 CSV export
df_re   = DataFrame(inspect_ragged_edge(ts))
df_out  = DataFrame(detect_outliers(ts))
df_miss = DataFrame(diagnose_missing(pd))
df_mi   = DataFrame(pooled_mi_model)
lt      = long_table(res)          # tidy long DataFrame for IRF, FEVD, HD, forecasts
write_csv(x, path)                 # write any Tables.jl source to RFC-4180 CSV
```

## Quick Start

Materialize a dated `TimeSeriesData` container directly as a `DataFrame` via `Tables.jl` and inspect its leading five quarters:

```@example tbl_interop
df_macro = DataFrame(macro_ts)
first(df_macro, 5)
```

Convert a `DataSummary` directly to a `DataFrame` for downstream pipelines:

```@example tbl_interop
DataFrame(describe_data(macro_ts))
```

## Model Specification

Each data container exposes a deterministic, collision-safe `Tables.Schema` preserving element precision `T <: AbstractFloat` and prepending structural metadata columns when present [mccracken_ng2020](@cite), [grunfeld1958](@cite):

```math
\mathcal{S}(\mathcal{D}) = \bigl(\mathcal{N}_{\text{meta}} \cup \mathcal{N}_{\text{var}},\; \mathcal{T}_{\text{meta}} \cup \{T, \dots, T\}\bigr)
```

where:
- ``\mathcal{N}_{\text{meta}}`` holds prepended index symbols (`(:date,)` for dated `TimeSeriesData`; `(:group, :time)` or `(:group, :time, :cohort)` for `PanelData`; `(:obs_label, :weight)` subset when set on `CrossSectionData`; and sector accounting columns for `IOData`)
- ``\mathcal{N}_{\text{var}}`` holds sanitized variable column symbols (automatically disambiguating repeats with `_2`, `_3`, … and prefixing metadata keys with `_` on collision)
- ``\mathcal{T}_{\text{meta}}`` preserves metadata element types (`eltype(dates)` for `TimeSeriesData`; `String`, `Int` or `eltype(time_labels)`, and `Int` for `PanelData`; `String` and `T` for `CrossSectionData`)

## Empirical Usage

### Lossless Round-Trips for Weighted Containers

`TimeSeriesData(df; frequency=Quarterly)` detects the `Dates.Date` column automatically, while `CrossSectionData(df; id_col=:obs_label, weight_col=:weight)` restores both `obs_labels` and survey `weights` losslessly on `:us_counties` [census_cbp_bea_bls](@cite):

```@example tbl_interop
ts_rt = TimeSeriesData(df_macro; frequency=Quarterly)
tags = ["C_" * lpad(string(i), 3, '0') for i in 1:nobs(counties)]
cs_w = with_weights(with_obs_labels(counties, tags), counties[:, :population])
df_cw = DataFrame(cs_w)
cs_rt = CrossSectionData(df_cw; id_col=:obs_label, weight_col=:weight)
first(df_cw[:, [:obs_label, :weight, :mfg_plants, :log_pc_income]], 5)
```

### Diagnostic and Multiple-Imputation Result Tables

The ragged-edge, outlier, missingness, and Rubin–Barnard–Rubin pooled estimation objects [rubin1987](@cite), [barnard_rubin1999](@cite) all satisfy `Tables.jl` natively, enabling direct `DataFrame(...)` conversion and CSV export:

```@example tbl_interop
DataFrame(inspect_ragged_edge(qd[:, ["GDPC1", "PAYEMS", "INDPRO", "UNRATE", "HOUST"]]))
```

```@example tbl_interop
md_core = extract_balanced(md[:, ["INDPRO", "PAYEMS", "CPIAUCSL", "UNRATE", "FEDFUNDS"]])
DataFrame(detect_outliers(apply_tcode(md_core); method=:iqr, threshold=10.0))
```

```@example tbl_interop
DataFrame(diagnose_missing(ddcg))
```

```@example tbl_interop
mi_mroz = impute_multiple(mroz; M=5, method=:mice, max_cycles=4, seed=2026)
pooled = pool_mi(mi_mroz) do d
    estimate_reg(d, :lwage, [:educ, :exper, :expersq])
end
DataFrame(pooled)
```

### Tidy Dynamic Arrays and Pure-Base CSV Export

Dynamic post-estimation arrays stream into long-format `DataFrame`s via `long_table` [lutkepohl2005](@cite), and `write_csv(x, path)` exports any `Tables.jl` source using pure Julia `Base` I/O:

```@example tbl_interop
var_fit = estimate_var(apply_tcode(macro_ts), 2)
ir = irf(var_fit, 8; method=:cholesky, ci_method=:none)
first(long_table(ir), 6)
```

```@example tbl_interop
csv_path = tempname() * ".csv"
write_csv(pooled, csv_path)
rm(csv_path; force=true)
report(pooled)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `frequency` | `Frequency` | `Other` | Sampling frequency preserved when reconstructing `TimeSeriesData(df)` or `xtset(df, ...)` |
| `varnames` | `Union{Vector{String},Nothing}` | `nothing` | Optional column-name override during `DataFrame` ingestion |
| `cohort` | `Union{Symbol,AbstractString,Nothing}` | `nothing` | Optional cohort column name when re-registering a `DataFrame` via `xtset` |
| `id_col` | `Union{Symbol,AbstractString,Nothing}` | `nothing` | Column extracted into `obs_labels` when constructing `CrossSectionData(df)` |
| `weight_col` | `Union{Symbol,AbstractString,Nothing}` | `nothing` | Column extracted into `weights` when constructing `CrossSectionData(df)` |
| `dates` | `Union{AbstractVector,Nothing}` | `nothing` | Explicit date vector overriding automatic `Date`/`DateTime`/`"date"` detection |

## Stored Results

| Source Type | `Tables.schema` Column Layout | Schema Cost |
|---|---|---|
| `TimeSeriesData{T}` | `[:date,] var₁, …, varₖ` (`_date` on collision) | ``O(k)`` |
| `PanelData{T}` | `:group, :time, [:cohort,] var₁, …, varₖ` (`_`-prefixed on collision) | ``O(k)`` |
| `CrossSectionData{T}` | `[:obs_label,] [:weight,] var₁, …, varₖ` (`_`-prefixed on collision) | ``O(k)`` |
| `IOData{T}` | `:sector, :intermediate_sales, :final_demand, :intermediate_purchases, :value_added, :gross_output` | ``O(1)`` |
| `DataSummary` | `:variable, :n, :mean, :std, :min, :p25, :median, :p75, :max, :skewness, :kurtosis` | ``O(1)`` |
| `DataDiagnostic` | `:variable, :n_nan, :n_inf, :is_constant, :is_short, :is_clean` | ``O(1)`` |
| `RaggedEdgeSummary{T}` | `:variable, :first_obs, :last_obs, :first_date, :last_date, :n_leading, :n_interior, :n_trailing, :pct_observed` | ``O(1)`` |
| `OutlierDiagnostic{T}` | `:variable, :n_outliers, :pct_outliers, :lower_bound, :upper_bound` | ``O(1)`` |
| `MissingDiagnostic{T}` | `:variable, :n_leading, :n_interior, :max_interior_gap, :n_trailing, :n_total_missing, :pct_missing, :pattern` | ``O(1)`` |
| `MIPooledModel{T}` | `:term, :estimate, :std_error, :stat, :p_value, :ci_lower, :ci_upper, :dof_mi, :riv, :fmi` | ``O(1)`` |
| `ModelCoefTable` | `:term, :estimate, :std_error, :stat, :p_value, :ci_lower, :ci_upper` | ``O(1)`` |
| `ImpulseResponse` / `FEVD` / forecasts | Tidy long schema from `long_table(res)` (`0:H-1` horizons for IRFs; `1:H` otherwise) | ``O(H n^2)`` |

## Methodology

### RFC-4180 CSV Serialization

`write_csv` iterates over `Tables.columns`, doubling embedded quotes inside fields containing commas, quotes, or newlines, and enclosing them in `"..."`. Missing values serialize as empty cells and `NaN` values remain explicit tokens. To keep `NamedTuple` schemas valid under arbitrary labels, `_unique_col_syms` replaces empty names with `Symbol("x$i")` and disambiguates duplicate names with numeric suffixes before materializing `Tables.Schema`.

### Error Diagnostics

- `DataValidationError`: raised when `TimeSeriesData(df)`, `xtset(df, ...)`, or `CrossSectionData(df)` contains no numeric columns, or when `weight_col` carries negative, non-finite, or zero-sum entries.
- `ArgumentError`: raised when `id_col` or `weight_col` is absent from `df`, or when `to_vector` is invoked on a multi-column container without a column selector.
- `SystemError`: raised by `write_csv` if the destination directory does not exist or is not writable.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Time Series Containers](@ref time_series_data), [Panel Data Containers](@ref panel_data), [Cross-Section Containers](@ref cross_section_data), [Missing Data Imputation](@ref missing_data_imputation), [Result Table Extraction](@ref tidy_result_tables), [Formatted Estimation Tables](@ref estimation_reporting), [Data Architecture API](@ref api_data).
