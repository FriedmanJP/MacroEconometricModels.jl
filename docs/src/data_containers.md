# [Data Containers & Tables Interop](@id data_containers)

Typed econometric data containers (`TimeSeriesData{T}`, `PanelData{T}`, and `CrossSectionData{T}` <: `AbstractMacroData`) preserve floating-point element precision (`Float32` / `Float64`), observation frequencies, calendar dates, panel group/cohort structure, and per-variable metadata through indexing, cleaning, `Tables.jl` round-trips, and direct estimator dispatch. This page covers container construction and `xtset` panel registration, 2D metadata-preserving slicing, `Tables.jl` bidirectional interop and RFC-4180 CSV export (`write_csv`), summary statistics (`describe_data`, `panel_summary`), diagnostics and cleaning (`diagnose`, `fix`, `dropna`, `keeprows`, `validate_for_model`), and raw matrix extraction (`to_matrix`, `to_vector`).

```@setup data_cont
using MacroEconometricModels, DataFrames, Dates, Random, Statistics
const Tables = MacroEconometricModels.Tables
rng = Xoshiro(2026)

qdates = collect(Date(2000, 1, 1):Month(3):Date(2019, 10, 1))
T_q = length(qdates)
A_ts = [0.65 0.10 0.0; 0.15 0.55 0.05; 0.05 0.10 0.70]
Y_ts = zeros(T_q, 3)
for t in 2:T_q
    Y_ts[t, :] = A_ts * Y_ts[t - 1, :] + randn(rng, 3)
end
ts_demo = TimeSeriesData(
    Y_ts;
    varnames=["GDP", "CPI", "FFR"],
    frequency=Quarterly,
    tcode=[1, 1, 1],
    dates=qdates,
    desc="Synthetic quarterly macro panel",
    vardesc=Dict("GDP" => "Output gap", "CPI" => "Inflation", "FFR" => "Policy rate"),
)
```

## Syntax

```julia
# Time-series, panel (xtset), and cross-section constructors
ts = TimeSeriesData(data::AbstractMatrix{T}; varnames=nothing, frequency=Other,
                    tcode=nothing, time_index=nothing, desc="", vardesc=nothing,
                    source_refs=Symbol[], dates=nothing)
ts = TimeSeriesData(data::AbstractVector{T}; varname="x1", frequency=Other, tcode=1,
                    time_index=nothing, desc="", vardesc=nothing,
                    source_refs=Symbol[], dates=nothing)
ts = TimeSeriesData(df::DataFrame; frequency=Other, varnames=nothing, tcode=nothing,
                    time_index=nothing, desc="", vardesc=nothing,
                    source_refs=Symbol[], dates=nothing)

pd = xtset(df::DataFrame, group_col, time_col; varnames=nothing, frequency=Other,
           tcode=nothing, desc="", vardesc=nothing, cohort=nothing)
pd = PanelData(df::DataFrame, group_col, time_col; kwargs...)

cs = CrossSectionData(data::AbstractMatrix{T}; varnames=nothing, obs_id=nothing,
                      desc="", vardesc=nothing, source_refs=Symbol[])
cs = CrossSectionData(df::DataFrame; varnames=nothing, obs_id=nothing,
                      desc="", vardesc=nothing, source_refs=Symbol[])

# 2D indexing, metadata updates, and panel group extraction
sub = d[rows, cols]              # (collection, collection) -> sub-container
col = d[rows, col_sel]           # (collection, single)     -> Vector{T}
row = d[row_sel, cols]           # (single, collection)     -> Vector{T}
val = d[row_sel, col_sel]        # (single, single)         -> T

ts2 = with_dates(ts, dts);       set_dates!(ts, dts)
d2  = with_desc(d, text);        set_desc!(d, text)
set_vardesc!(d, var, text);      rename_vars!(d, old => new)
set_time_index!(ts, idx);        set_obs_id!(cs, ids)
g_ts = group_data(pd, g)         # single panel group -> TimeSeriesData{T}

# Summary statistics, validation, cleaning, and matrix/Tables.jl interop
s  = describe_data(d);           ps = panel_summary(pd)
dg = diagnose(d);                dc = fix(d; method=:listwise)
dn = dropna(d; vars=nothing);    dk = keeprows(d, mask_or_indices)
validate_for_model(d, model_type::Symbol)

M = to_matrix(d);                v = to_vector(ts, var)
df_out = DataFrame(d)            # Tables.jl source -> DataFrame / any sink
write_csv(d, path)               # pure-Base RFC-4180 CSV export
```

## Quick Start

Construct a quarterly `TimeSeriesData` with typed `Dates.Date` labels, slice a date window and variable subset, and compute summary statistics:

```@example data_cont
win = ts_demo[Date(2005, 1, 1):Month(3):Date(2014, 10, 1), [:GDP, :CPI]]
describe_data(win)
```

Register a longitudinal `DataFrame` with `xtset`, attach a treatment adoption `cohort`, inspect the panel structure with `panel_summary`, and extract a single entity as a `TimeSeriesData`:

```@example data_cont
df_p = DataFrame(
    firm=repeat(["A", "B", "C", "D"]; inner=12),
    year=repeat(2011:2022, 4),
    cohort=repeat([0, 2016, 2018, 0]; inner=12),
    invest=exp.(randn(rng, 48)),
    sales=exp.(randn(rng, 48)),
)
pd_demo = xtset(df_p, :firm, :year; frequency=Yearly, cohort=:cohort)
report(panel_summary(pd_demo))
```

Convert containers losslessly to `DataFrame` via `Tables.jl`, export to RFC-4180 CSV via `write_csv`, and verify `Float32` precision preservation:

```@example data_cont
ts32 = TimeSeriesData(randn(rng, Float32, 30, 2); varnames=["y1", "y2"], frequency=Monthly)
df_rt = DataFrame(ts_demo)
ts_rt = TimeSeriesData(df_rt; frequency=Quarterly)
(eltype_f32 = eltype(to_matrix(ts32)),
 tables_ok = Tables.istable(typeof(ts_demo)),
 roundtrip_exact = (to_matrix(ts_rt) == to_matrix(ts_demo)) && (dates(ts_rt) == dates(ts_demo)))
```

## Specification & Usage

### Typed Containers, Precision & 2D Indexing

Every container subtypes `AbstractMacroData` and parameterizes its dense storage matrix on `T <: AbstractFloat`:

```math
\mathcal{D}_{\text{ts}} = \bigl(X \in \mathbb{R}^{T \times k},\, \tau \in \mathbb{Z}^T,\, \delta\bigr),
\qquad
\mathcal{D}_{\text{panel}} = \bigl\{\bigl(g_i, t_i, c_i, x_i'\bigr)\bigr\}_{i=1}^{N_{\text{tot}}},
\qquad
\mathcal{D}_{\text{cs}} = \bigl(X \in \mathbb{R}^{N \times k},\, \omega \in \mathbb{Z}^N\bigr)
```

where:
- ``X`` is the ``T \times k`` (time series) or ``N \times k`` (cross section) numeric matrix stored in element type `T <: AbstractFloat` (`Float64`, `Float32`, or other IEEE floats)
- ``\tau`` (`time_index`) is the length-``T`` integer period vector and ``\delta`` (`dates`) is an optional vector of `Dates.Date`, `Dates.DateTime`, or `String` period labels
- ``(g_i, t_i, c_i, x_i')`` stacks all ``N_{\text{tot}}`` panel observations sorted by unique `(group_id, time_id)` pairs with optional treatment cohort ``c_i`` (`0` = never-treated) and ``k``-vector ``x_i``
- ``\omega`` (`obs_id`) is the length-``N`` cross-sectional observation identifier vector

Matrix and vector constructors preserve any `AbstractFloat` element type (`Float32`, `Float64`), while integer or non-float arrays promote automatically to `Float64`. Constructing `TimeSeriesData(df)` or `CrossSectionData(df)` selects all numeric columns (`eltype <: Union{Missing, Number}`), replaces `missing` entries with `NaN` in `Float64`, and—for `TimeSeriesData(df)`—auto-detects the first non-missing `Dates.Date`, `Dates.DateTime`, or string `"date"` column into `d.dates`.

All three containers implement a uniform 4-way 2D `getindex` contract:

- **Sub-container**: `d[rows, cols]` with two collections (`:`, integer vector/range, boolean mask, date vector on `TimeSeriesData`, or `Symbol`/`String` variable vectors) returns a new container of the same type with sliced metadata (`varnames`, `tcode`, `time_index`, `dates`, `vardesc`, `source_refs`). On `PanelData`, row slicing densely re-indexes `group_id` to `1:n_groups` and recomputes `balanced`.
- **Column or row vector**: `(collection, single)` returns `Vector{T}` along rows; `(single, collection)` returns `Vector{T}` along columns.
- **Scalar element**: `(single, single)` returns a scalar of type `T`.

Containers dispatch directly into all estimation, filtering, and testing routines without manual `to_matrix` conversion, forwarding variable names and dates automatically:

```@example data_cont
var_fit = estimate_var(ts_demo, 1)
ts_sub = ts_demo[1:40, ["GDP", "FFR"]]
v_gdp = to_vector(ts_demo, :GDP)
report(var_fit)
```

```@example data_cont
(sub_size = size(ts_sub),
 single_val = round(ts_demo[Date(2005, 1, 1), :GDP]; digits=4),
 vec_len = length(v_gdp),
 var_names = varnames(var_fit))
```

Visual inspection of multivariate trajectories and pairwise correlations dispatches directly on `TimeSeriesData`:

```julia
plot_result(ts_demo)
plot_result(ts_demo; view=:correlations)
```

![Multivariate time series trajectories](assets/plots/data_timeseries.svg)
![Multivariate time series trajectories (dark)](assets/plots/data_timeseries_dark.svg)

![Time series correlation heatmap](assets/plots/data_timeseries_corr.svg)
![Time series correlation heatmap (dark)](assets/plots/data_timeseries_corr_dark.svg)

### Panel Registration (`xtset`), Diagnostics & Cleaning

Calling `xtset(df, group_col, time_col; ...)` (or equivalently `PanelData(df, group_col, time_col; ...)`) extracts all numeric columns excluding the identifier and optional `cohort` columns, sorts rows by `(group_col, time_col)`, rejects duplicate `(group, time)` pairs with `DataValidationError`, and determines whether every entity has identical observation counts (`isbalanced`). Integer time columns (such as calendar years) are stored verbatim in `time_id` so difference-in-differences estimators compare `cohort_id` directly against `time_id` (`0` and `missing` encode never-treated units). Non-integer time columns (`Date`, `DateTime`, or `String`) are rank-encoded to `1:T` in `time_id` while preserving the original typed vector in `time_labels(pd)`.

Before estimation, `diagnose(d)` scans every column for `NaN`, `Inf`, zero-variance (constant) series, and short samples (`T_obs < 10`). Cleaning is non-mutating: `fix(d; method=...)` converts all `±Inf` to `NaN`, handles missing values via `:listwise` deletion, linear `:interpolate` (within-group for `PanelData`; falls back to `:mean` on `CrossSectionData`), or `:mean` imputation, and drops any remaining constant columns with a warning. For targeted row filtering, `dropna(d; vars=...)` drops rows with non-finite entries across selected columns while `keeprows(d, mask)` retains rows by boolean mask or integer indices. `validate_for_model(d, :var)` verifies dimensionality and container compatibility prior to fitting.

```@example data_cont
dirty_mat = copy(to_matrix(ts_demo[1:30, :]))
dirty_mat[4, 1] = NaN
dirty_mat[9, 2] = Inf
dirty_ts = TimeSeriesData(dirty_mat; varnames=varnames(ts_demo), frequency=Quarterly)
diag_dirty = diagnose(dirty_ts)
clean_interp = fix(dirty_ts; method=:interpolate)
clean_list = dropna(dirty_ts; vars=[:GDP])
validate_for_model(clean_interp, :var)
diag_dirty
```

```@example data_cont
(dirty_clean = diag_dirty.is_clean,
 interp_obs = nobs(clean_interp),
 interp_clean = diagnose(clean_interp).is_clean,
 dropna_gdp_obs = nobs(clean_list),
 group_a_obs = nobs(group_data(pd_demo, "A")))
```

Panel trajectories across cross-sectional units render directly via `plot_result`:

```julia
pwt = load_example(:pwt)
plot_result(pwt; vars=["rgdpna", "pop", "emp", "hc"])
```

![Panel trajectories across cross-sectional groups](assets/plots/data_panel.svg)
![Panel trajectories across cross-sectional groups (dark)](assets/plots/data_panel_dark.svg)

### `Tables.jl` Bidirectional Interop & CSV Export

All six core data and summary types—`TimeSeriesData`, `PanelData`, `CrossSectionData`, `IOData`, `DataSummary`, and `DataDiagnostic`—implement the full `Tables.jl` column and row source protocol (`Tables.istable`, `Tables.columnaccess`, `Tables.rowaccess`, `Tables.schema`, `Tables.columns`, `Tables.rows`). Column names are sanitized against duplicates and metadata-name collisions:

- `TimeSeriesData`: prepends `:date` (or `:_date` if a variable is named `"date"`) whenever `d.dates` is non-empty, followed by each data column in element type `T`.
- `PanelData`: prepends `:group` (`String`), `:time` (`Int` or `eltype(time_labels)`), and `:cohort` (`Int`, when present), using underscore prefixes if a variable shares those names.
- `CrossSectionData`: exposes each variable column directly in element type `T`.
- `DataSummary` and `DataDiagnostic`: expose fixed `O(1)` schemas (`:variable`, `:n`, `:mean`, ..., `:kurtosis` and `:variable`, `:n_nan`, ..., `:is_clean`) for programmatic downstream pipelines.

`write_csv(x, path)` exports any data container, summary, diagnostic, or `Tables.jl`-compatible object to an RFC-4180 CSV file using pure `Base` I/O (zero external CSV dependency). To ingest external CSV files, load into a `DataFrame` (via `DelimitedFiles.readdlm` or any `Tables.jl` CSV reader) and pass the `DataFrame` directly to `TimeSeriesData(df)`, `xtset(df, :id, :t)`, or `CrossSectionData(df)`:

```@example data_cont
csv_path = tempname() * ".csv"
write_csv(ts_demo[1:5, :], csv_path)
csv_lines = readlines(csv_path)
rm(csv_path; force=true)
df_sum = DataFrame(describe_data(ts_demo))
(panel_schema_cols = Tables.schema(pd_demo).names,
 summary_rows = nrow(df_sum),
 csv_header = csv_lines[1],
 csv_nrows = length(csv_lines) - 1)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `varnames` | `Union{Vector{String},Nothing}` | `nothing` | Override variable names (`["x1", ...]` for arrays; numeric column names for `DataFrame`) |
| `varname` | `String` | `"x1"` | Single variable name in the univariate `TimeSeriesData(::AbstractVector)` constructor |
| `frequency` | `Frequency` | `Other` | Observation frequency metadata (`Daily`, `Monthly`, `Quarterly`, `Yearly`, `Mixed`, `Other`) |
| `tcode` | `Union{Vector{Int},Nothing}` | `nothing` | Per-variable FRED transformation codes in `1:7` (defaults to all `1` = levels; scalar `1` for vectors) |
| `time_index` | `Union{Vector{Int},Nothing}` | `nothing` | Integer period identifiers for `TimeSeriesData` (defaults to `1:T_obs`) |
| `dates` | `Union{AbstractVector,Nothing}` | `nothing` | `Vector{Date}`, `Vector{DateTime}`, or `Vector{String}` labels on `TimeSeriesData` (auto-detected from `DataFrame`) |
| `obs_id` | `Union{Vector{Int},Nothing}` | `nothing` | Integer observation identifiers for `CrossSectionData` (defaults to `1:N_obs`) |
| `cohort` | `Union{Symbol,AbstractString,Nothing}` | `nothing` | Treatment adoption period column in `xtset` (`0` / `missing` = never-treated) |
| `desc` | `AbstractString` | `""` | Dataset-level description metadata (updated immutably via `with_desc` / `set_desc!`) |
| `vardesc` | `Union{Dict{String,String},Nothing}` | `nothing` | Per-variable description dictionary keyed by variable name |
| `source_refs` | `Vector{Symbol}` | `Symbol[]` | Citation keys from `data/references.toml` queried via `refs(d)` |
| `method` | `Symbol` | `:listwise` | Missing-data handler in `fix`: `:listwise`, `:interpolate`, or `:mean` |
| `vars` | `Union{AbstractVector,Nothing}` | `nothing` | Column subset (`Int`, `Symbol`, or `String` selectors) checked by `dropna` (default: all columns) |
| `intercept` | `Bool` | `true` (`false` for ordered/penalized) | Prepend `"(Intercept)"` column when dispatching `CrossSectionData` to regression estimators |

## Stored Results

| Type | Key Fields | Accessors & Protocols |
|---|---|---|
| `TimeSeriesData{T}` | `data::Matrix{T}`, `varnames::Vector{String}`, `frequency::Frequency`, `tcode::Vector{Int}`, `time_index::Vector{Int}`, `T_obs::Int`, `n_vars::Int`, `desc::String`, `vardesc::Dict{String,String}`, `source_refs::Vector{Symbol}`, `dates` | `StatsAPI.nobs`, `nvars`, `varnames`, `frequency`, `time_index`, `dates`, `desc`, `vardesc`, `to_matrix`, `to_vector`, `Matrix`, `Vector`, `size`, `length`, `Tables.columns`, `refs` |
| `PanelData{T}` | `data::Matrix{T}`, `varnames`, `frequency`, `tcode`, `group_id::Vector{Int}`, `time_id::Vector{Int}`, `cohort_id::Union{Vector{Int},Nothing}`, `group_names::Vector{String}`, `n_groups::Int`, `n_vars::Int`, `T_obs::Int`, `balanced::Bool`, `desc`, `vardesc`, `source_refs`, `time_labels` | `StatsAPI.nobs`, `nvars`, `varnames`, `frequency`, `isbalanced`, `groups`, `ngroups`, `group_data`, `time_labels`, `panel_summary`, `to_matrix`, `Matrix`, `Tables.columns`, `refs` |
| `CrossSectionData{T}` | `data::Matrix{T}`, `varnames`, `obs_id::Vector{Int}`, `N_obs::Int`, `n_vars::Int`, `desc`, `vardesc`, `source_refs` | `StatsAPI.nobs`, `nvars`, `varnames`, `obs_id`, `desc`, `vardesc`, `to_matrix`, `Matrix`, `Tables.columns`, `refs` |
| `DataSummary` | `varnames`, `n::Vector{Int}`, `mean`, `std`, `min`, `p25`, `median`, `p75`, `max`, `skewness`, `kurtosis`, `T_obs`, `n_vars`, `frequency` | `show`, `Tables.columns`, `Tables.schema`, `DataFrame(s)`, `write_csv` |
| `DataDiagnostic` | `n_nan::Vector{Int}`, `n_inf::Vector{Int}`, `is_constant::Vector{Bool}`, `is_short::Bool`, `varnames`, `is_clean::Bool` | `show`, `Tables.columns`, `Tables.schema`, `DataFrame(dg)`, `write_csv` |
| `PanelSummary` | `n_groups`, `T_obs`, `n_vars`, `balanced`, `min_obs`, `avg_obs`, `max_obs`, `varnames`, `n_cohorts`, `frequency` | `show`, `report` |
| `Frequency` | Enum values: `Daily`, `Monthly`, `Quarterly`, `Yearly`, `Mixed`, `Other` | `frequency(d)` |

## Methods & Formulas

### Summary Statistics & Missing-Value Imputation

For each variable column ``x``, `describe_data` filters to finite values ``\{x_{(1)} \le \dots \le x_{(n)}\}`` and reports the sample mean ``\bar{x}``, Bessel-corrected sample standard deviation ``s``, linear-interpolated quantiles at position ``h = (n - 1)p + 1`` (``p \in \{0.25, 0.50, 0.75\}``), and method-of-moments skewness and excess kurtosis scaled by the population second central moment ``m_2``:

```math
m_r = \frac{1}{n}\sum_{i=1}^{n} (x_i - \bar{x})^r,
\qquad
\text{Skew} = \frac{m_3}{m_2^{3/2}},
\qquad
\text{Kurt}_{\text{excess}} = \frac{m_4}{m_2^2} - 3
```

where:
- ``n`` is the count of finite (`isfinite`) observations in the column
- ``\bar{x} = \frac{1}{n}\sum_{i=1}^n x_i`` is the finite-sample column mean
- ``m_r`` (``r = 2, 3, 4``) are the population central moments using divisor ``n`` (ensuring numerator and denominator share one normalization convention; `std` keeps the ``n - 1`` sample divisor)

Under `fix(d; method=:interpolate)`, leading `NaN`s before the first finite observation are forward-filled with the first finite value, trailing `NaN`s are backward-filled with the last finite value, and interior runs spanning indices ``i_0`` to ``i_1`` are filled linearly via ``x_k = x_{i_0} + \frac{k - i_0}{i_1 - i_0}(x_{i_1} - x_{i_0})``. On `PanelData`, both `:interpolate` and `:mean` operate independently within each group; on `CrossSectionData`, `:interpolate` maps to `:mean` because observations have no temporal ordering.

### Validation & Typed Error Diagnostics

Container construction, `xtset`, cleaning, and pre-estimation validation enforce structural invariants via typed exceptions (`DataValidationError <: MacroModelError` and `ArgumentError`):

- `DataValidationError`: raised when constructed with zero observations or zero variables; when a `DataFrame` has no numeric columns; when `xtset` encounters duplicate `(group, time)` pairs; when `fix` or `dropna` leaves zero rows or all-constant columns; or when `validate_for_model` detects a dimension or container mismatch (e.g., passing a univariate series to `:var` or a `TimeSeriesData` to `:xtreg`).
- `ArgumentError`: raised on mismatched `varnames`/`tcode`/`time_index`/`dates`/`obs_id` lengths, out-of-range `tcode ∉ 1:7`, unknown column or date selectors, `set_dates!` type mismatches (use `with_dates` to switch date types), or unknown `model_type` / `method` tokens.

```@example data_cont
err_dup = try
    xtset(DataFrame(id=[1, 1], t=[1, 1], x=[1.0, 2.0]), :id, :t)
    nothing
catch e
    typeof(e)
end
err_mod = try
    validate_for_model(ts_demo, :arima)
    nothing
catch e
    typeof(e)
end
(duplicate_panel_error = err_dup, model_mismatch_error = err_mod)
```

## References

- [callaway_santanna2021](@cite)
- [feenstra_etal2015](@cite)
- [mccracken_ng2016](@cite)
- [wooldridge2010](@cite)

**See also:** [Bundled Datasets & Transformations](@ref datasets_transforms), [Synthetic Data-Generating Processes](@ref simulation_dgp), [Panel Models](@ref panel_models), [Reporting & Tables](@ref reporting_tables), [Visualization](@ref visualization), [API Reference](@ref api_page).
