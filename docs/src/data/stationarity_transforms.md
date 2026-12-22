# [Stationarity Transformations](@id stationarity_transforms)

**MacroEconometricModels.jl** pairs the seven McCracken–Ng FRED stationarity codes ([`apply_tcode`](@ref), [`inverse_tcode`](@ref)) with a composable, serializable [`DataTransform`](@ref) pipeline ([`scale_data`](@ref), [`demean_data`](@ref), [`detrend_data`](@ref), [`rebase_index`](@ref), [`transform_tcode`](@ref), [`compose_transforms`](@ref), [`apply_transform`](@ref), [`invert_transform`](@ref)), gap-safe growth and rolling operators ([`compute_growth`](@ref), [`rolling_stats`](@ref), [`rolling_corr`](@ref)), and robust outlier screening and cleaning ([`detect_outliers`](@ref), [`clean_outliers`](@ref), [`winsorize_data`](@ref), [`trim_data`](@ref)).

```@setup stat_trans
using MacroEconometricModels, Random
rng = Xoshiro(2026)

md = load_example(:fred_md)
qd = load_example(:fred_qd)
pwt = load_example(:pwt)
md_core = extract_balanced(md[:, ["INDPRO", "PAYEMS", "CPIAUCSL", "UNRATE", "FEDFUNDS"]])
```

## Syntax

```julia
# FRED stationarity codes (1-7) and multi-variable detrending
d_t  = apply_tcode(d; strict=false);            d_0 = inverse_tcode(d_t; x_prev=anchors)
d_f  = apply_filter(d, specs; component=:cycle, vars=nothing, kwargs...)

# Reversible DataTransform pipeline (levels and IRF Jacobian rescaling)
d_sc,  t_sc  = scale_data(d; method=:zscore, vars=nothing, exclude=nothing,
                          skip_binary=true, by_group=false, by_time=false, weights=nothing)
d_dm,  t_dm  = demean_data(d; vars=nothing, exclude=nothing, skip_binary=true)
d_dt,  t_dt  = detrend_data(d; degree=1, breaks=nothing, vars=nothing)
d_idx, t_rb  = rebase_index(d, "2019Q1" => "2019Q4"; base_value=100.0, vars=nothing)
d_tc,  t_tc  = transform_tcode(d; tcodes=nothing, strict=false)
tr           = compose_transforms(t_tc, t_sc)
d_new        = apply_transform(d_oos, tr)
d_rec        = invert_transform(d_sc, tr; kind=:levels)
ir_rec       = invert_transform(ir_sc, tr; kind=:irf)

# Gap-safe growth, rolling statistics, cumulation, and ratios
g   = compute_growth(d; kind=:pct, span=nothing, scale=100.0, step=:auto, drop_na=false)
rs  = rolling_stats(d, 12; stat=:mean, min_obs=12, align=:right, vars=nothing)
rc  = rolling_corr(d, :INDPRO, :UNRATE, 36; min_obs=36, align=:right)

# Outlier screening, cleaning, winsorization, and trimming
od  = detect_outliers(d; method=:iqr, threshold=10.0, skip_binary=true, by_group=false, by_time=false)
dc  = clean_outliers(d; method=:iqr, threshold=10.0, action=:nan, window=5)
dw  = winsorize_data(d; limits=(0.01, 0.99), by_group=false, by_time=false, weights=nothing)
dt  = trim_data(d; limits=(0.01, 0.99), drop_rows=false)
```

## Quick Start

Transform the balanced **FRED-MD** core block using stored codebook transformation codes and test industrial production growth for a unit root:

```@example stat_trans
macro_stat = apply_tcode(md_core)
report(describe_data(macro_stat))
```

```@example stat_trans
report(test_adf(to_vector(macro_stat, :INDPRO); trend=:constant))
```

Screen the transformed **FRED-MD** block with the McCracken–Ng `10 × IQR` outlier rule [mccracken_ng2016](@cite):

```@example stat_trans
report(detect_outliers(macro_stat; method=:iqr, threshold=10.0))
```

## Model Specification

`apply_tcode` and `transform_tcode` implement all seven **FRED-MD** / **FRED-QD** stationarity transformations [mccracken_ng2016](@cite):

```math
\begin{aligned}
\text{code } 1:\;& x_t, &
\text{code } 2:\;& \Delta x_t, &
\text{code } 3:\;& \Delta^2 x_t, \\
\text{code } 4:\;& \ln x_t, &
\text{code } 5:\;& \Delta \ln x_t, &
\text{code } 6:\;& \Delta^2 \ln x_t, &
\text{code } 7:\;& \Delta(x_t / x_{t-1} - 1)
\end{aligned}
```

where:
- ``x_t`` is the raw level at period ``t`` and ``\Delta z_t = z_t - z_{t-1}`` is the backward difference
- codes `4`–`6` require strictly positive values ``x_t > 0`` and code `7` requires ``x_{t-1} \neq 0``

For any fitted affine scaling stage ``\tilde{x}_{t,j} = (x_{t,j} - c_j) / s_j`` stored inside [`DataTransform`](@ref), `invert_transform` switches between level reconstruction and impulse-response Jacobian rescaling:

```math
x_{t,j} = c_j + s_j \tilde{x}_{t,j} \quad (\texttt{kind=:levels}),
\qquad
\frac{\partial x_{t+h,j}}{\partial \varepsilon_t} = s_j \frac{\partial \tilde{x}_{t+h,j}}{\partial \varepsilon_t} \quad (\texttt{kind=:irf})
```

where:
- ``c_j`` and ``s_j > 0`` are the stored per-variable location and dispersion parameters (or group/time matrices on panels)
- `:tcode` stages recursively integrate impulses via cumulative sums (`cumsum`) for codes `2`/`5` and double cumulative sums for codes `3`/`6`

## Empirical Usage

### Composable Reversible DataTransform Pipelines

`transform_tcode` captures pre-sample and end-of-sample level anchors inside `DataTransform`, composing seamlessly with `scale_data`, `demean_data`, `detrend_data`, and `rebase_index`. Inverting a fitted VAR's impulse responses with `kind=:irf` maps standardized shocks back into original macro growth and level scales automatically:

```@example stat_trans
win_m = md_core[end-179:end, :]
d_tc, t_tc = transform_tcode(win_m)
d_sc, t_sc = scale_data(d_tc; method=:zscore)
tr_pipe = compose_transforms(t_tc, t_sc)
d_rec = invert_transform(d_sc, tr_pipe; kind=:levels)
report(tr_pipe)
```

```@example stat_trans
var_sc = estimate_var(d_sc[:, ["INDPRO", "CPIAUCSL", "FEDFUNDS"]], 2)
ir_sc = irf(var_sc, 6; method=:cholesky, ci_method=:none)
ir_lvl = invert_transform(ir_sc, compose_transforms(t_tc, t_sc); kind=:irf)
report(ir_lvl)
```

### Detrending, Index Rebasing, and Filter Alignment

`detrend_data` fits polynomial trends with optional structural breaks and stores basis coefficients for exact out-of-sample extrapolation, `rebase_index` sets a calendar base window average to `base_value=100.0`, and `apply_filter` aligns heterogeneous filters (`:hp` [hodrick_prescott1997](@cite), `:hamilton` [hamilton2018filter](@cite), `:beveridge_nelson` [beveridge_nelson1981](@cite), `:baxter_king` [baxter_king1999](@cite), `:boosted_hp` [phillips_shi2021](@cite)) to their valid-range intersection:

```@example stat_trans
qd_win = extract_balanced(qd["2015Q1" => "2024Q4", ["GDPC1", "GDPCTPI"]])
qd_idx, tr_rb = rebase_index(qd_win, "2019Q1" => "2019Q4"; base_value=100.0)
qd_det, tr_dt = detrend_data(qd_idx; degree=1)
report(describe_data(qd_idx))
```

```@example stat_trans
sub_m = md_core[end-179:end, ["INDPRO", "UNRATE", "FEDFUNDS"]]
hp_ind = filter_hp(log.(to_vector(sub_m, :INDPRO)); lambda=14400.0)
sub_cyc = apply_filter(sub_m, [hp_ind, (:hamilton, :cycle), nothing])
report(describe_data(sub_cyc))
```

### Gap-Safe Growth Rates and Rolling Statistics

`compute_growth` detects calendar cadence gaps and panel entity boundaries automatically (never differencing across holes), supporting `:log`, `:pct`, `:ann_log`, `:ann_pct`, `:yoy_log`, and `:yoy_pct`. `rolling_stats` and `rolling_corr` operate strictly within each series or panel entity:

```@example stat_trans
g_yoy = compute_growth(md_core[:, ["INDPRO", "PAYEMS", "CPIAUCSL"]]; kind=:yoy_pct, drop_na=true)
rc_iu = rolling_corr(g_yoy, :INDPRO, :CPIAUCSL, 36; min_obs=36)
rs_ip = rolling_stats(g_yoy, 12; stat=:std, vars=[:INDPRO])
report(describe_data(rs_ip))
```

### Outlier Screening, Cleaning, and Winsorization

In **FRED-MD**, pandemic spikes (such as April 2020) are flagged by `detect_outliers(; method=:iqr, threshold=10.0)` with zero-IQR tie protection. `clean_outliers` replaces flagged cells (`:nan`, `:clip`, `:median`, or `:local_median`), while `winsorize_data` and `trim_data` clamp or mask tail quantiles (honoring survey weights on `CrossSectionData`):

```@example stat_trans
md_clean = clean_outliers(macro_stat; method=:iqr, threshold=10.0, action=:clip)
md_win = winsorize_data(macro_stat; limits=(0.01, 0.99))
report(describe_data(md_win))
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `strict` | `Bool` | `false` | Throw `DataValidationError` on domain violations instead of falling back to code `2` |
| `method` | `Symbol` | `:zscore` / `:iqr` | `scale_data` (`:zscore`, `:demean`, `:minmax`, `:iqr`, `:mad`); `detect_outliers`/`clean_outliers` (`:iqr`, `:mad`, `:zscore`) |
| `skip_binary` | `Bool` | `true` | Skip `{0, 1}` indicator columns in scaling, outlier detection, and winsorization |
| `by_group` / `by_time` | `Bool` | `false` | Slice parameters by entity or period on `PanelData` |
| `degree` / `breaks` | `Int` / `Any` | `1` / `nothing` | Polynomial trend degree and optional break positions/dates in `detrend_data` |
| `base_value` | `Real` | `100.0` | Target base-period index level (`> 0`) in `rebase_index` |
| `kind` | `Symbol` | `:levels` / `:pct` | Inversion mode in `invert_transform` (`:levels` or `:irf`); formula in `compute_growth` |
| `scale` | `Real` | `100.0` | Multiplicative factor in `compute_growth` (`100.0` for percent, `1.0` for decimal) |
| `step` | `Symbol` | `:auto` | Calendar cadence detection (`:auto` or `:unit`) in `compute_growth` |
| `stat` / `align` | `Symbol` | `:mean` / `:right` | Summary statistic and window alignment (`:right` or `:center`) in `rolling_stats` |
| `threshold` | `Real` | `10.0` | Dispersion multiplier cutoff in `detect_outliers` / `clean_outliers` |
| `action` / `window` | `Symbol` / `Int` | `:nan` / `5` | Replacement rule (`:nan`, `:clip`, `:median`, `:local_median`) and span in `clean_outliers` |
| `limits` | `Tuple{Real,Real}` | `(0.01, 0.99)` | Lower and upper quantile probabilities in `winsorize_data` and `trim_data` |
| `drop_rows` | `Bool` | `false` | Drop trimmed rows instead of masking to `NaN` in `trim_data` |
| `component` | `Symbol` | `:cycle` | Default extracted component (`:cycle` or `:trend`) in `apply_filter` |

## Stored Results

| Type / Function | Key Fields and Guarantees |
|---|---|
| `DataTransform{T}` | `varnames`, `container_kind`, `stage_kinds`, `stage_methods`, `active_masks`, `centers`, `scales`, `tcodes`, `x_prevs`, `trend_degrees`, `trend_breaks`, `trend_coefs`, `trend_meta`; supports `report`, `save_model` |
| `OutlierDiagnostic{T}` | `varnames`, `method`, `threshold`, `n_outliers`, `pct_outliers`, `lower_bounds`, `upper_bounds`, `mask::BitMatrix`, `n_obs`; supports `report`, `Tables.columns`, `DataFrame` |
| `compute_growth` / `rolling_stats` / `rolling_corr` | Return `TimeSeriesData{T}` or `PanelData{T}` with `tcode` reset to `1` (`cumulate_data` and `compute_ratio` follow the same contract) |
| `clean_outliers` / `winsorize_data` / `trim_data` | Return independent container of same type preserving dates, labels, weights, and panel keys |

## Methodology

### Zero-IQR Guard and Recursive Inversion

In `detect_outliers`, when a variable's interquartile range, scaled MAD (`1.4826 × MAD`), or standard deviation vanishes numerically (common on sparse or heavily tied series), screening disables cleanly with bounds `(-Inf, Inf)` instead of dividing by zero or flagging finite ties. Under `compose_transforms(t_1, ..., t_m)`, `apply_transform` executes stages `1 → m` forward while `invert_transform` unwinds `m → 1` in exact reverse order, mapping both forecast confidence bands and VAR impulse responses consistently.

### Error Diagnostics

- `DataValidationError`: raised under `strict=true` for non-positive log-code entries or zero code-`7` lags, zero/missing `rebase_index` base averages, empty `apply_filter` intersections, or invalid weights.
- `ArgumentError`: raised on `tcode ∉ 1:7`, unknown `method`/`action`/`kind`/`stat`, `threshold <= 0`, `degree < 0`, `base_value <= 0`, mismatched `DataTransform` `varnames`, or `by_group`/`by_time` on non-`PanelData`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Missing Data Imputation](@ref missing_data_imputation), [Macroeconomic Benchmark Datasets](@ref macroeconomic_datasets), [Time Series Containers](@ref time_series_data), [Hodrick-Prescott Filtering](@ref hp_filter), [Hamilton Regression Filter](@ref hamilton_filter), [Band-Pass Filtering](@ref bandpass_filters), [Data Architecture API](@ref api_data).
