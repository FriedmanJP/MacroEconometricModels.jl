# [Panel Data Containers](@id panel_data)

[`PanelData`](@ref) stores balanced or unbalanced longitudinal datasets indexed by entity (`group_id`, `group_names`), time period (`time_id`, optional typed `time_labels`), and optional difference-in-differences treatment adoption cohort (`cohort_id`). Constructed via [`xtset`](@ref) or `PanelData(df, group_col, time_col)`, it supports gap-aware within-group lags, leads, and differences, entity extraction into [`TimeSeriesData`](@ref), and direct dispatch into static, dynamic, IV, cointegration, Panel VAR, and staggered DiD estimators.

```@setup panel_cont
using MacroEconometricModels, DataFrames, Random
rng = Xoshiro(2026)

pwt = load_example(:pwt)
grunfeld = load_example(:grunfeld)
```

## Syntax

```julia
# Panel registration from a DataFrame (xtset and PanelData constructor are equivalent)
pd = xtset(df::DataFrame, group_col, time_col; varnames=nothing, frequency=Other,
           tcode=nothing, desc="", vardesc=nothing, cohort=nothing)
pd = PanelData(df::DataFrame, group_col, time_col; kwargs...)

# Structure summary, entity access, and 2D slicing
ps   = panel_summary(pd)
s    = describe_data(pd)
g_ts = group_data(pd, g)                 # extract entity by Int, Symbol, or String -> TimeSeriesData
sub  = pd[rows, cols]                    # re-indexes group_id to 1:n_groups and updates balanced

# Gap-aware within-group operators (vectors and immutable container wrappers)
v_lag  = panel_lag(pd, var, k=1);        pd2 = add_panel_lag(pd, var, k=1)
v_lead = panel_lead(pd, var, k=1);       pd3 = add_panel_lead(pd, var, k=1)
v_diff = panel_diff(pd, var);            pd4 = add_panel_diff(pd, var)
```

## Quick Start

Inspect the structure of the bundled 10-firm **Grunfeld** corporate investment panel [grunfeld1958](@cite) via `panel_summary` and estimate a two-way fixed-effects regression directly on the container:

```@example panel_cont
report(panel_summary(grunfeld))
```

```@example panel_cont
fe_fit = estimate_panel_reg(grunfeld, :invest, [:value, :capital]; model=:fe)
report(fe_fit)
```

Extract a single country from the **Penn World Table** (`:pwt` [feenstra_etal2015](@cite)) as a `TimeSeriesData` container and inspect its descriptive statistics:

```@example panel_cont
usa = dropna(group_data(pwt, "USA")[:, ["rgdpna", "emp", "hc", "rkna"]])
report(describe_data(usa))
```

## Model Specification

A panel container stacks all ``N_{\text{tot}} = \sum_{g=1}^{G} T_g`` entity-period observations sorted lexicographically by unique `(group_id, time_id)` pairs [wooldridge2010](@cite), [callaway_santanna2021](@cite):

```math
\mathcal{D}_{\text{panel}} = \bigl\{\bigl(g_i,\; t_i,\; c_i,\; x_i'\bigr)\bigr\}_{i=1}^{N_{\text{tot}}},
\qquad
g_i \in \{1, \dots, G\},
\qquad
x_i \in \mathbb{R}^{k}
```

where:
- ``g_i`` (`group_id`) maps each row to a dense entity index in ``\{1, \dots, G\}`` paired with entity labels `group_names`
- ``t_i`` (`time_id`) is the integer time identifier (stored verbatim for integer years so staggered DiD estimators compare ``c_i`` directly against ``t_i``, or rank-encoded to ``1:T`` while keeping original `Dates.Date`/`Dates.DateTime`/`String` stamps in `time_labels`)
- ``c_i`` (`cohort_id`) is an optional treatment-adoption period per row (`0` denotes never-treated control units; `nothing` when unused)
- ``x_i'`` is the ``i``-th row of the ``N_{\text{tot}} \times k`` matrix `data` in floating-point precision `T <: AbstractFloat`

The panel is flagged `balanced == true` whenever every entity is observed over the exact same set of `time_id` periods (``\mathcal{T}_1 = \mathcal{T}_2 = \dots = \mathcal{T}_G``). Row slicing (`pd[rows, cols]`) and listwise filtering densely re-index surviving `group_id` values to `1:n_groups` and recompute `balanced` automatically.

## Empirical Usage

### Panel Registration with Staggered Cohorts

Passing a long-format `DataFrame` to `xtset` (or `PanelData`) registers entities, periods, and optional treatment adoption cohorts while enforcing unique `(group, time)` keys. Here we construct a panel from the bundled **Callaway–Sant'Anna** minimum-wage dataset (`:mpdta` [callaway_santanna2021](@cite)) attaching `first_treat` as the cohort column:

```@example panel_cont
mpdta = load_example(:mpdta)
df_mp = DataFrame(mpdta)
pd_did = xtset(df_mp, :group, :time; frequency=Yearly, cohort=:first_treat)
report(panel_summary(pd_did))
```

### Gap-Aware Panel Operators

Unlike naive row shifting, `panel_lag(pd, var, k)`, `panel_lead(pd, var, k)`, and `panel_diff(pd, var)` look up exact calendar periods ``t - k`` and ``t + k`` within each entity, inserting `NaN` at group boundaries and across missing calendar gaps so observations never bleed across entities or skip over missing years. The immutable wrappers `add_panel_lag`, `add_panel_lead`, and `add_panel_diff` append `"lag{k}_{var}"`, `"lead{k}_{var}"`, and `"d_{var}"` columns directly to a new `PanelData`:

```@example panel_cont
grun_dyn = add_panel_diff(add_panel_lag(grunfeld, :invest, 1), :value)
report(describe_data(grun_dyn))
```

### Multi-Entity Visualization

`plot_result` dispatches directly on `PanelData` to plot multi-entity trajectories across selected macro or firm variables:

```julia
plot_result(pwt; vars=["rgdpna", "pop", "emp", "hc"])
```

![Panel trajectories across cross-sectional groups](../assets/plots/data_panel.svg)
![Panel trajectories across cross-sectional groups (dark)](../assets/plots/data_panel_dark.svg)

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `varnames` | `Union{Vector{String},Nothing}` | `nothing` | Override numeric variable column names |
| `frequency` | `Frequency` | `Other` | Observation frequency metadata (`Daily`, `Monthly`, `Quarterly`, `Yearly`, `Mixed`, `Other`) |
| `tcode` | `Union{Vector{Int},Nothing}` | `nothing` | Per-variable FRED transformation codes in `1:7` (defaults to all `1`) |
| `desc` | `String` | `""` | Dataset-level description metadata |
| `vardesc` | `Union{Dict{String,String},Nothing}` | `nothing` | Per-variable description dictionary keyed by variable name |
| `cohort` | `Union{Symbol,AbstractString,Nothing}` | `nothing` | Treatment-adoption cohort column in `xtset` (`0` or `missing` = never-treated) |

## Stored Results

| Type | Fields | Accessors and Protocols |
|---|---|---|
| `PanelData{T}` | `data::Matrix{T}`, `varnames`, `frequency`, `tcode`, `group_id::Vector{Int}`, `time_id::Vector{Int}`, `cohort_id::Union{Vector{Int},Nothing}`, `group_names::Vector{String}`, `n_groups::Int`, `n_vars::Int`, `T_obs::Int`, `balanced::Bool`, `desc`, `vardesc`, `source_refs`, `time_labels` | `nobs`, `nvars`, `varnames`, `frequency`, `isbalanced`, `groups`, `ngroups`, `group_data`, `time_labels`, `panel_summary`, `to_matrix`, `Matrix`, `Tables.columns`, `report`, `refs` |
| `PanelSummary` | `n_groups::Int`, `T_obs::Int`, `n_vars::Int`, `balanced::Bool`, `min_obs::Int`, `avg_obs::Float64`, `max_obs::Int`, `varnames::Vector{String}`, `n_cohorts::Union{Int,Nothing}`, `frequency::Frequency` | `report`, `show` |

## Methodology

### Calendar-Indexed Lag Resolution

For each entity ``g \in \{1, \dots, G\}``, `panel_lag` and `panel_lead` construct a hash map ``\mathcal{M}_g : t \mapsto i`` mapping observed time identifiers ``t`` to row positions ``i`` in `pd.data`:

```math
(L^k x)_{g, t} = \begin{cases} x_{\mathcal{M}_g(t - k)} & \text{if } (t - k) \in \operatorname{dom}(\mathcal{M}_g), \\ \text{NaN} & \text{otherwise} \end{cases}
```

where:
- ``k \ge 0`` is the integer lag order (`t + k` for `panel_lead`)
- ``\operatorname{dom}(\mathcal{M}_g)`` is the set of integer time periods actually observed for entity ``g``
- ``(\Delta x)_{g, t} = x_{g, t} - (L^1 x)_{g, t}`` returns `NaN` whenever either ``x_{g, t}`` or ``(L^1 x)_{g, t}`` is non-finite

### Error Diagnostics

`xtset`, `PanelData`, `group_data`, and panel operators validate structural uniqueness and key integrity:

- `DataValidationError`: raised when a `DataFrame` contains no numeric variable columns beyond `group_col`, `time_col`, and `cohort`; when duplicate `(group, time)` pairs exist; or when `dropna` / `fix` removes all observations.
- `ArgumentError`: raised when `group_col`, `time_col`, or `cohort` is missing from `df`; when `varnames` or `tcode` lengths mismatch `n_vars`; when a non-numeric `cohort` entry does not match any value of `time_col`; when `group_data` receives an out-of-range group index or unknown name; or when `k < 0` in `panel_lag`/`panel_lead`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Time Series Containers](@ref time_series_data), [Cross-Section Containers](@ref cross_section_data), [Tabular Interoperability](@ref tables_interoperability), [Panel Benchmark Datasets](@ref panel_datasets), [Static Linear Panel Models](@ref static_panel), [Staggered Difference-in-Differences](@ref difference_in_differences), [Data Architecture API](@ref api_data).
