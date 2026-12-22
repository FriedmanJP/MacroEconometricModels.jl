# [Panel Data Containers](@id panel_data)

[`PanelData`](@ref) stores balanced or unbalanced longitudinal datasets indexed by entity (`group_id`, `group_names`), period (`time_id`, optional `time_labels`), and optional staggered-adoption cohort (`cohort_id`). Alongside [`xtset`](@ref) and gap-aware lag/lead/difference operators, it provides `Pair` group-and-period slicing, structural [`balance_panel`](@ref) modes, [`cross_section_at`](@ref), [`collapse_panel`](@ref), unbalanced two-way [`transform_within`](@ref), Arellano–Bover [`transform_fod`](@ref), Mundlak entity means [`add_mundlak_means`](@ref), and staggered event-time builders.

```@setup panel_cont
using MacroEconometricModels, DataFrames, Random
rng = Xoshiro(2026)

pwt = load_example(:pwt)
ddcg = load_example(:ddcg)
mpdta = load_example(:mpdta)
grunfeld = load_example(:grunfeld)
```

## Syntax

```julia
# Registration from DataFrame (xtset and PanelData constructor are equivalent)
pd = xtset(df::DataFrame, group_col, time_col; varnames=nothing, frequency=Other,
           tcode=nothing, desc="", vardesc=nothing, cohort=nothing)

# Slicing, group extraction, and structural/imputation balancing
sub    = pd[["CAN", "GBR", "USA"], 1990 => 2019, [:rgdpna, :emp]]
cs     = cross_section_at(pd, 2000; vars=nothing)
g_ts   = group_data(pd, "USA")
pd_bal = balance_panel(pd; method=:dfm, scope=:global, window=nothing, r=3, p=2)
pd_int = balance_panel(pd; method=:intersect)        # or :complete_groups, :pad_nan

# Aggregation, fixed-effect projections, Mundlak means, and event time
cs_g   = collapse_panel(pd; by=:group, stats=[:mean], vars=nothing, weights=nothing)
ts_t   = collapse_panel(pd; by=:time,  stats=[:mean, :p10, :p90])
pd_c   = collapse_panel(pd_did; by=:cohort, stats=[:mean])
pd_w   = transform_within(pd; effect=:twoway, vars=nothing, weights=nothing)
cs_b   = transform_between(pd; vars=nothing, weights=nothing)
pd_fod = transform_fod(pd; vars=nothing)
pd_cre = add_mundlak_means(pd; vars=nothing, prefix="mean_")
pd_et  = add_event_time(pd_did; name="event_time")
pd_ev  = make_event_indicators(pd_did; window=-4:8, ref=-1, bin_endpoints=true, prefix="event_")

# Gap-aware within-group operators
pd_d   = add_panel_diff(add_panel_lag(pd, :invest, 1), :value)
```

## Quick Start

Inspect the **Grunfeld** corporate investment panel [grunfeld1958](@cite) and estimate a two-way fixed-effects regression directly on the container:

```@example panel_cont
report(panel_summary(grunfeld))
```

```@example panel_cont
fe_fit = estimate_panel_reg(grunfeld, :invest, [:value, :capital]; model=:fe)
report(fe_fit)
```

Slice three OECD economies over `1990`–`2019` from the **Penn World Table** (`:pwt` [feenstra_etal2015](@cite)) using inclusive `Pair` syntax:

```@example panel_cont
pwt_g3 = pwt[["CAN", "GBR", "USA"], 1990 => 2019, ["rgdpna", "emp", "hc"]]
report(describe_data(pwt_g3))
```

## Model Specification

A panel container stacks all ``N_{\text{tot}} = \sum_{g=1}^{G} T_g`` entity-period rows sorted lexicographically by unique `(group_id, time_id)` pairs [wooldridge2010](@cite), [callaway_santanna2021](@cite):

```math
\mathcal{D}_{\text{panel}} = \bigl\{\bigl(g_i,\; t_i,\; c_i,\; x_i'\bigr)\bigr\}_{i=1}^{N_{\text{tot}}},
\qquad
g_i \in \{1, \dots, G\},
\qquad
x_i \in \mathbb{R}^{k}
```

where:
- ``g_i`` (`group_id`) maps each row to a dense entity index paired with labels `group_names`
- ``t_i`` (`time_id`) stores integer period identifiers (with optional `Dates.Date`/`DateTime`/`String` stamps in `time_labels`)
- ``c_i`` (`cohort_id`) stores treatment-adoption periods (`0` = never-treated; `nothing` when unused)
- ``x_i'`` is the ``i``-th row of `data` in precision `T <: AbstractFloat`

For unbalanced dynamic panels, [`transform_fod`](@ref) implements Arellano–Bover orthonormal forward orthogonal deviations [arellano_bover1995](@cite), preserving exact error orthogonality across remaining periods:

```math
y_{i,k}^* = \sqrt{\frac{T_i - k}{T_i - k + 1}}\left(y_{i,k} - \frac{1}{T_i - k}\sum_{s=k+1}^{T_i} y_{i,s}\right),
\qquad
k = 1, \dots, T_i - 1
```

where:
- ``T_i`` is the chronological observation count for entity ``i``
- ``y_{i,k}^*`` removes entity fixed effects without introducing MA(1) serial correlation into i.i.d. disturbances

## Empirical Usage

### Structural Balancing and Global Factor Imputation

`balance_panel` unifies non-imputing structural alignment (`:intersect`, `:complete_groups`, `:pad_nan`) with two-way FE + common-factor EM-PCA imputation (`method=:dfm, scope=:global`, default) and within-entity smoothing (`scope=:within_entity`). On `:ddcg` [acemoglu_naidu_restrepo_robinson2019](@cite), global DFM balancing fills all missing cells while preserving binary democracy indicators in `{0, 1}`:

```@example panel_cont
ddcg_bal = balance_panel(ddcg; method=:dfm, scope=:global, r=1, p=1)
report(diagnose(ddcg_bal))
```

Construct an unbalanced extract and compare `:intersect`, `:complete_groups`, and `:pad_nan`:

```@example panel_cont
pd_unb = subset_data(pwt_g3, r -> !(r.group == "GBR" && r.time == 2019))
pd_int = balance_panel(pd_unb; method=:intersect)
pd_cg  = balance_panel(pd_unb; method=:complete_groups)
pd_pad = balance_panel(pd_unb; method=:pad_nan)
report(panel_summary(pd_pad))
```

### Cross-Section Extraction and Panel Collapse

`cross_section_at` extracts a single period into a labelled `CrossSectionData` (`obs_labels = group_names`), while `collapse_panel` aggregates along `:group` (`CrossSectionData`), `:time` (`TimeSeriesData`), or `:cohort` (`PanelData`):

```@example panel_cont
cs_2000 = cross_section_at(ddcg, 2000)
report(describe_data(cs_2000))
```

```@example panel_cont
ts_ddcg = collapse_panel(ddcg; by=:time, stats=[:mean, :p10, :p90], vars=[:y])
report(describe_data(ts_ddcg))
```

```@example panel_cont
pd_coh = collapse_panel(mpdta; by=:cohort, stats=[:mean], vars=[:lemp, :lpop])
report(panel_summary(pd_coh))
```

### Unbalanced Two-Way Within, FOD, and Mundlak Means

`transform_within(; effect=:twoway)` delegates unbalanced two-way demeaning to alternating projections (`absorb_fe` unweighted, or `W`-orthogonal Irons–Tuck sweeps when weighted) rather than invalid balanced double-demeaning. `transform_fod` computes Arellano–Bover forward orthogonal deviations, and `add_mundlak_means` appends entity means for correlated random-effects specifications [mundlak1978](@cite):

```@example panel_cont
pd_tw = transform_within(pd_unb; effect=:twoway, vars=[:rgdpna, :emp])
report(describe_data(pd_tw))
```

```@example panel_cont
grun_fod = transform_fod(grunfeld; vars=[:invest, :value, :capital])
report(describe_data(grun_fod))
```

```@example panel_cont
grun_cre = add_mundlak_means(grunfeld; vars=[:value, :capital])
report(describe_data(grun_cre))
```

### Staggered Event-Time Builders

On `:mpdta` (`cohort_id` pre-populated from `first_treat` [callaway_santanna2021](@cite)), `add_event_time` appends relative time ``t - g_i`` (`NaN` for never-treated rows) and `make_event_indicators` creates endpoint-binned event-study dummies omitting `ref=-1`:

```@example panel_cont
mp_ev = make_event_indicators(add_event_time(mpdta); window=-3:3, ref=-1, bin_endpoints=true)
report(describe_data(mp_ev[:, ["event_time", "event_m3", "event_m2", "event_0", "event_1", "event_2", "event_3"]]))
```

### Multi-Entity Visualization

`plot_result` dispatches directly on `PanelData` to render multi-entity trajectories:

```julia
plot_result(pwt; vars=["rgdpna", "pop", "emp", "hc"])
```

![Panel trajectories across cross-sectional groups](../assets/plots/data_panel.svg)
![Panel trajectories across cross-sectional groups (dark)](../assets/plots/data_panel_dark.svg)

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `cohort` | `Union{Symbol,AbstractString,Nothing}` | `nothing` | Adoption cohort column in `xtset` (`0` or `missing` = never-treated) |
| `method` | `Symbol` | `:dfm` | `balance_panel` mode (`:dfm`, `:intersect`, `:inner`, `:complete_groups`, `:pad_nan`) |
| `scope` | `Symbol` | `:global` | Imputation scope for `balance_panel(method=:dfm)` (`:global` or `:within_entity`) |
| `window` | `Union{Nothing,Pair,AbstractUnitRange}` | `nothing` / `-4:8` | Period filter in `balance_panel` (`nothing`), or relative event range in `make_event_indicators` (`-4:8`) |
| `min_periods` | `Int` | `1` | Minimum observed periods per entity retained by `balance_panel` |
| `preserve_binary` | `Bool` | `true` | Round imputed cells of `{0, 1}` columns back to `{0, 1}` in `balance_panel` |
| `by` | `Symbol` | `:group` | Collapse axis in `collapse_panel` (`:group`, `:time`, or `:cohort`) |
| `stats` | `Union{Symbol,AbstractVector}` | `[:mean]` | Summary statistics in `collapse_panel` (`:mean`, `:median`, `:std`, `:var`, `:iqr`, `:p10`, `:p90`, `:min`, `:max`, `:sum`, `:count`) |
| `effect` | `Symbol` | `:twoway` | Demeaning dimension in `transform_within` (`:group`, `:time`, or `:twoway`) |
| `tol` / `max_iter` | `Real` / `Int` | `1e-12` / `2000` | Alternating-projection controls in `transform_within` (`max_iter=500` in `balance_panel`) |
| `prefix` | `String` | `"mean_"` / `"event_"` | Column prefix in `add_mundlak_means` (`"mean_"`) and `make_event_indicators` (`"event_"`) |
| `name` | `String` | `"event_time"` | Output column name in `add_event_time` |
| `ref` | `Union{Int,Nothing}` | `-1` | Omitted reference event period in `make_event_indicators` |
| `bin_endpoints` | `Bool` | `true` | Bin out-of-window event times into boundary indicators in `make_event_indicators` |

## Stored Results

| Type / Operator | Returned Type | Key Fields and Invariants |
|---|---|---|
| `PanelData{T}` | Container | `data`, `varnames`, `frequency`, `tcode`, `group_id`, `time_id`, `cohort_id`, `group_names`, `n_groups`, `n_vars`, `T_obs`, `balanced`, `time_labels` |
| `PanelSummary` | Summary | `n_groups`, `T_obs`, `n_vars`, `balanced`, `min_obs`, `avg_obs`, `max_obs`, `varnames`, `n_cohorts`, `frequency` |
| `cross_section_at` / `transform_between` | `CrossSectionData{T}` | Transfers `group_names` into `obs_labels` and `group_id` into `obs_id` |
| `collapse_panel` | `CrossSectionData` / `TimeSeriesData` / `PanelData` | Matches `by = :group` / `:time` / `:cohort`; preserves weights, dates, and `cohort_id` |
| `transform_within` / `transform_fod` | `PanelData{T}` | Resets `tcode` to `1` on transformed columns; `transform_fod` drops each entity's final period |

## Methodology

### Calendar-Indexed Lags and Unbalanced Balancing

For each entity ``g``, `panel_lag` and `panel_lead` look up exact integer periods ``t \mp k`` via a per-entity hash map, inserting `NaN` across missing periods so rows never bleed across entities or jump gaps. Under `balance_panel(method=:dfm, scope=:global)`, alternating two-way fixed-effect and low-rank SVD EM-PCA iterates fit missing entries across the entire panel simultaneously without requiring any single entity to span the full time grid.

### Error Diagnostics

- `DataValidationError`: raised when duplicate `(group, time)` pairs occur, when `balance_panel` or `transform_fod` leaves no valid entities/observations, or when weights are negative, non-finite, or sum to zero.
- `ArgumentError`: raised on missing `group_col`/`time_col`/`cohort`, unknown `method`/`scope`/`by`/`effect` tokens, calling `by=:cohort`, `add_event_time`, or `make_event_indicators` without `cohort_id`, or duplicate generated column names.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Time Series Containers](@ref time_series_data), [Cross-Section Containers](@ref cross_section_data), [Tabular Interoperability](@ref tables_interoperability), [Panel Benchmark Datasets](@ref panel_datasets), [Static Linear Panel Models](@ref static_panel), [Staggered Difference-in-Differences](@ref difference_in_differences), [Data Architecture API](@ref api_data).
