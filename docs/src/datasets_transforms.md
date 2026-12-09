# [Bundled Datasets & Transformations](@id datasets_transforms)

Thirteen curated macroeconomic, microeconometric, panel, and input-output benchmark datasets ship directly inside the package (`load_example`), paired with stationarity transformations (`apply_tcode`, `inverse_tcode`), container-level detrending and cycle extraction (`apply_filter`), within-group panel operators (`panel_lag`, `panel_lead`, `panel_diff`, `add_panel_lag`, `add_panel_lead`, `add_panel_diff`), and Kalman-smoothed DFM missing-value imputation (`balance_series`, `balance_panel`). This page documents dataset provenance and licensing (`DATA_LICENSES.md`), FRED transformation codes 1–7, container detrending, and panel transformations.

```@setup data_trans
using MacroEconometricModels, DataFrames, Random, Statistics
rng = Xoshiro(2026)

md = load_example(:fred_md)
qd = load_example(:fred_qd)
pwt = load_example(:pwt)
grunfeld = load_example(:grunfeld)
```

## Syntax

```julia
# Bundled dataset loader and bibliographic source citations
d = load_example(name::Symbol)       # :fred_md, :fred_qd, :pwt, :ddcg, :mpdta, :wiot,
                                     # :nile, :mroz, :gnp_hamilton, :stackloss,
                                     # :grunfeld, :denmark, :mp_shocks
refs(d; format=get_display_backend())

# FRED stationarity transformation codes (1-7) and exact inversion
y_t  = apply_tcode(y::AbstractVector, tcode::Int)
d_t  = apply_tcode(d::TimeSeriesData)                         # uses stored d.tcode
d_t  = apply_tcode(d::TimeSeriesData, tcode::Int)             # uniform code
d_t  = apply_tcode(d::TimeSeriesData, tcodes::Vector{Int})    # per-variable codes
pd_t = apply_tcode(pd::PanelData, tcodes)                     # group-by-group

y_0  = inverse_tcode(y_t, tcode::Int; x_prev=nothing)
d_0  = inverse_tcode(d_t, tcodes=d_t.tcode; x_prev=nothing)
pd_0 = inverse_tcode(pd_t, tcodes=pd_t.tcode; x_prev=nothing)

# Container-level detrending and trend-cycle decomposition
d_f  = apply_filter(d::TimeSeriesData, spec; component=:cycle, vars=nothing, kwargs...)
d_f  = apply_filter(d::TimeSeriesData, specs::AbstractVector; component=:cycle, kwargs...)
pd_f = apply_filter(pd::PanelData, spec; component=:cycle, vars=nothing, kwargs...)

# Within-group panel lag/lead/difference and DFM missing-value balancing
v_lag  = panel_lag(pd, var, k=1);        pd2 = add_panel_lag(pd, var, k=1)
v_lead = panel_lead(pd, var, k=1);       pd3 = add_panel_lead(pd, var, k=1)
v_diff = panel_diff(pd, var);            pd4 = add_panel_diff(pd, var)
ts_bal = balance_series(ts; method=:dfm, r=3, p=2)
pd_bal = balance_panel(pd; method=:dfm, r=3, p=2)
```

## Quick Start

Load the US federal public-domain `:fred_md` dataset, select three core macroeconomic indicators, apply their stored FRED transformation codes, and inspect summary statistics:

```@example data_trans
macro3 = dropna(md[:, ["INDPRO", "CPIAUCSL", "FEDFUNDS"]])
macro3_stat = apply_tcode(macro3)
describe_data(macro3_stat)
```

Invert a transformation back to original levels via `inverse_tcode` using the pre-sample anchor `x_prev`:

```@example data_trans
y_lvl = [100.0, 102.5, 105.0, 104.2, 108.1]
y_dl  = apply_tcode(y_lvl, 5)
y_rec = inverse_tcode(y_dl, 5; x_prev=[y_lvl[1]])
(transformed = round.(y_dl; digits=4),
 max_inv_err = maximum(abs.(y_rec .- y_lvl[2:end])))
```

Detrend variables in place with per-variable filters via `apply_filter` and append a within-group first difference to a panel dataset:

```@example data_trans
sub_hp = dropna(md[end-119:end, ["INDPRO", "UNRATE", "FEDFUNDS"]])
hp_ind = filter_hp(to_vector(sub_hp, :INDPRO); lambda=14400.0)
sub_cyc = apply_filter(sub_hp, [hp_ind, (:hamilton, :cycle), nothing])
grun_d = add_panel_diff(grunfeld, :invest)
(filtered_obs = nobs(sub_cyc), grunfeld_vars = varnames(grun_d))
```

## Specification & Usage

### Bundled Example Datasets & Provenance

`load_example(name)` resolves `joinpath(pkgdir(MacroEconometricModels), "data", filename)` at runtime (preserving relocatability across precompiled system images) and parses strict UTF-8 TOML fixtures into typed containers populated with `varnames`, `tcode`, `frequency`, `desc`, `vardesc`, and `source_refs`:

| Symbol | Container | Dimensions | Frequency | Reference & License Basis (`DATA_LICENSES.md`) |
|---|---|---|---|---|
| `:fred_md` | `TimeSeriesData` | `804 × 114` | `Monthly` | [mccracken_ng2016](@cite); Jan 2026 US federal public-domain subset (17 U.S.C. § 105) |
| `:fred_qd` | `TimeSeriesData` | `268 × 226` | `Quarterly` | [mccracken_ng2020](@cite); Jan 2026 US federal public-domain subset (17 U.S.C. § 105) |
| `:pwt` | `PanelData` | `2,812 × 42` (`38 × 74`) | `Yearly` | [feenstra_etal2015](@cite); Penn World Table v10.01 (38 OECD, 1950–2023), **CC-BY-4.0** |
| `:ddcg` | `PanelData` | `9,384 × 2` (`184 × 51`) | `Yearly` | [acemoglu_naidu_restrepo_robinson2019](@cite), [dube_girardi_jorda_taylor2023](@cite); replication extract |
| `:mpdta` | `PanelData` | `2,500 × 3` (`500 × 5`) | `Yearly` | [callaway_santanna2021](@cite); US Census QWI / public county minimum-wage records |
| `:wiot` | `IOData` | `2` sectors + extensions | — | [miller_blair_2009](@cite) Table 2.3; synthetic 2×2 IO table with `employment` & `CO2` |
| `:nile` | `TimeSeriesData` | `100 × 1` | `Yearly` | [durbin_koopman2012](@cite); public-domain Aswan Nile annual flow (1871–1970) |
| `:mroz` | `CrossSectionData` | `753 × 22` | — | [mroz1987](@cite); PSID female labor-supply extract (`lwage`/`wage` are `NaN` for non-participants) |
| `:gnp_hamilton` | `TimeSeriesData` | `135 × 1` | `Quarterly` | [hamilton1989](@cite); public-domain BEA real GNP growth (1951Q2–1984Q4) |
| `:stackloss` | `CrossSectionData` | `21 × 4` | — | [brownlee1965](@cite); public-domain industrial outlier benchmark |
| `:grunfeld` | `PanelData` | `200 × 3` (`10 × 20`) | `Yearly` | [grunfeld1958](@cite), [zellner1962](@cite); 10-firm corporate investment panel (1935–1954) |
| `:denmark` | `TimeSeriesData` | `55 × 5` | `Quarterly` | [johansen_juselius1990](@cite); historical Danish money demand (1974Q1–1987Q3) |
| `:mp_shocks` | `TimeSeriesData` | `240 × 8` | `Quarterly` | [mckay_wolf2023](@cite); US macro block + narrative/HF shocks (`NaN` outside published spans) |

All 13 bundled files are distributed as mere aggregation alongside the `GPL-3.0-only` codebase; full notices live in `DATA_LICENSES.md`. Specifically:

- **FRED-MD (`:fred_md`, 114 series) and FRED-QD (`:fred_qd`, 226 series)**: Restricted strictly to US federal government public-domain series (BEA, BLS, Census Bureau, DOL, Federal Reserve Board, US Treasury, FHFA). Commercial third-party indices (12 series in FRED-MD, 19 series in FRED-QD, including equity indices, corporate bond ratings, volatility, sentiment, and private housing rates) are excluded. Researchers needing the full St. Louis Fed vintage can load the official CSV directly into `TimeSeriesData` as documented in `DATA_LICENSES.md`.
- **Penn World Table (`:pwt`)**: Redistributed under **CC-BY-4.0** with license identifier, URL, citation attribution, and modification notes (subset to 38 OECD countries across 42 national-accounts series, 1950–2023, converted to TOML) stored inside `data/pwt.toml`.
- **Monetary Shocks (`:mp_shocks`)**: Preserves `NaN` outside each shock series' published sample (`rr`, `mp1`, `ad`, `bzk_ist`); zero is a valid shock observation, so zero-filling is left as an explicit estimation-time choice.

```@example data_trans
gnp = load_example(:gnp_hamilton)
den = load_example(:denmark)
(fred_md = (nobs(md), nvars(md), frequency(md)),
 fred_qd = (nobs(qd), nvars(qd), frequency(qd)),
 pwt_panel = (nobs(pwt), nvars(pwt), ngroups(pwt), isbalanced(pwt)),
 gnp_obs = nobs(gnp),
 denmark_vars = varnames(den),
 indpro_desc = vardesc(md, "INDPRO"))
```

### FRED Stationarity Transformations (Codes 1–7)

`apply_tcode` implements the seven canonical McCracken–Ng stationarity transformations [mccracken_ng2016](@cite):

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
- ``\Delta z_t = z_t - z_{t-1}`` and ``\Delta^2 z_t = z_t - 2 z_{t-1} + z_{t-2}`` denote first and second backward differences
- codes 4–7 require strictly positive levels ``x_t > 0`` for every period ``t``

| Code | Transformation | Rows Lost | Positivity Required | `x_prev` Length (`inverse_tcode`) |
|---|---|---|---|---|
| `1` | Level ``x_t`` | `0` | No | `0` (not required) |
| `2` | First difference ``\Delta x_t`` | `1` | No | `1` (`[x₀]`) |
| `3` | Second difference ``\Delta^2 x_t`` | `2` | No | `2` (`[x₀, x₁]`) |
| `4` | Natural log ``\ln(x_t)`` | `0` | Yes | `0` (not required) |
| `5` | First log-difference ``\Delta \ln(x_t)`` | `1` | Yes | `1` (`[x₀]`) |
| `6` | Second log-difference ``\Delta^2 \ln(x_t)`` | `2` | Yes | `2` (`[x₀, x₁]`) |
| `7` | First difference of percent change ``\Delta(x_t / x_{t-1} - 1)`` | `2` | Yes | `2` (`[x₀, x₁]`) |

When applied to a `TimeSeriesData` container, `apply_tcode` transforms each column, trims all columns to the common trailing sample length ``T - \max_j \ell_j``, trims `time_index` and `dates` identically, and records the effective codes in `d_t.tcode`. If any column assigned a code in `4:7` contains non-positive values, container `apply_tcode` warns and automatically falls back to code `2` (first difference) for that column and accounts for the extra lost row when aligning the sample; by contrast, vector `apply_tcode(y, tc)` raises `DataValidationError`. On `PanelData`, `apply_tcode` processes each group independently and reassembles `group_id`, `time_id`, `cohort_id`, and `time_labels`.

```@example data_trans
sub4 = dropna(md[end-99:end, ["INDPRO", "CPIAUCSL", "UNRATE", "FEDFUNDS"]])
sub4_t = apply_tcode(sub4)
# Reconstruct exact original levels from transformed TimeSeriesData using leading 2 rows
sub4_rec = inverse_tcode(sub4_t; x_prev=to_matrix(sub4[1:2, :]))
(orig_obs = nobs(sub4),
 trans_obs = nobs(sub4_t),
 tcodes_used = sub4_t.tcode,
 max_roundtrip_err = round(maximum(abs.(to_matrix(sub4_rec) .- to_matrix(sub4[3:end, :]))); sigdigits=2))
```

### Container Detrending, Filtering & Panel Transforms

`apply_filter` detrends or decomposes multiple variables in a `TimeSeriesData` or `PanelData` container in one pass, returning a container aligned to the intersection of every variable's valid sample range. Each entry of a per-variable specification vector accepts:

- **Filter symbol**: `:hp` (`filter_hp` [hodrick_prescott1997](@cite)), `:hamilton` (`filter_hamilton` [hamilton2018filter](@cite)), `:beveridge_nelson` (`filter_beveridge_nelson` [beveridge_nelson1981](@cite)), `:baxter_king` (`filter_baxter_king` [baxter_king1999](@cite)), `:boosted_hp` (`filter_boosted_hp` [phillips_shi2021](@cite)), `:x13` (`filter_x13`), or `:bandpass` (`filter_bandpass`).
- **Component override tuple**: `(spec, :trend)` or `(spec, :cycle)` to mix trend and cycle extractions across columns.
- **Pre-computed `AbstractFilterResult`**: reuses an already fitted filter output directly (recommended when combining distinct filter families that accept different keyword parameters, since shared `kwargs...` are forwarded to every symbol filter).
- **`nothing`**: passes the column through unchanged, trimmed to the common valid window.

For panel datasets, `panel_lag(pd, var, k=1)`, `panel_lead(pd, var, k=1)`, and `panel_diff(pd, var)` compute gap-aware within-group operators that look up exact calendar periods `t - k` and `t + k` (inserting `NaN` at group boundaries or missing time gaps rather than shifting across groups or across gaps). Their immutable wrappers `add_panel_lag`, `add_panel_lead`, and `add_panel_diff` append `"lag{k}_{var}"`, `"lead{k}_{var}"`, or `"d_{var}"` columns to a new `PanelData`.

To impute ragged edges or internal missing observations via Kalman smoothing, `balance_series(ts; method=:dfm, r=3, p=2)` and `balance_panel(pd; method=:dfm, r=3, p=2)` fit a dynamic factor model (`estimate_nowcast_dfm` [banbura_modugno2014](@cite)) across all variables (group-by-group on `PanelData`) and replace missing entries with smoothed estimates `X_sm`:

```@example data_trans
# Mixed detrending (HP trend + HP cycle) and gap-aware panel diff on :grunfeld
pwt_usa = dropna(group_data(pwt, "USA")[:, ["rgdpna", "emp"]])
pwt_usa_detrend = apply_filter(pwt_usa, [(:hp, :cycle), (:hp, :trend)]; lambda=100.0)

# DFM missing-value balancing on a synthetic ragged-edge series
F_bal = cumsum(0.2 .* randn(rng, 45, 1); dims=1)
X_bal = F_bal * [1.0 0.8 -0.6] .+ 0.3 .* randn(rng, 45, 3)
X_bal[43:45, 1] .= NaN
X_bal[20, 2] = NaN
ts_bal = balance_series(TimeSeriesData(X_bal; varnames=["y1", "y2", "y3"]); r=1, p=1)

# Panel lag & diff check on :grunfeld
l1_inv = panel_lag(grunfeld, :invest, 1)
(usa_detrend_obs = nobs(pwt_usa_detrend),
 balanced_clean = diagnose(ts_bal).is_clean,
 grunfeld_lag_nans = count(isnan, l1_inv))
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `x_prev` | `Union{AbstractVector,AbstractMatrix,AbstractDict,Nothing}` | `nothing` | Initial level anchor(s) required by `inverse_tcode` for difference codes 2, 3, 5, 6, 7 (vector for univariate, `m × n_vars` matrix for `TimeSeriesData`, `Dict` by group index/name for `PanelData`) |
| `component` | `Symbol` | `:cycle` | Default extracted component in `apply_filter` (`:cycle` or `:trend`; overridable per variable via `(spec, :trend)`) |
| `vars` | `Union{Nothing,AbstractVector}` | `nothing` | Subset of variables (`Int`, `Symbol`, or `String`) filtered by single-spec `apply_filter` (unselected variables pass through) |
| `method` | `Symbol` | `:dfm` | Imputation backend for `balance_series` and `balance_panel` (currently `:dfm`) |
| `r` | `Int` | `3` | Number of latent factors in `balance_series` / `balance_panel` (clamped internally to `min(r, n_vars - 1, T_obs - 1)`) |
| `p` | `Int` | `2` | Factor VAR lag order in `balance_series` / `balance_panel` (clamped internally to `min(p, T_obs ÷ 3)`) |
| `format` | `Symbol` | `get_display_backend()` | Citation rendering backend in `refs(d; format=...)` (`:text`, `:latex`, `:html`, `:bibtex`) |

Additional keyword arguments passed to `apply_filter` (such as `lambda`, `h`, `p`, `pl`, `pu`) are forwarded directly to the underlying filter function(s).

## Stored Results

| Operation | Returned Type | Metadata & Output Guarantees |
|---|---|---|
| `load_example(:fred_md \| :fred_qd \| :nile \| :gnp_hamilton \| :denmark \| :mp_shocks)` | `TimeSeriesData{Float64}` | Populates `varnames`, `tcode`, `frequency`, `desc`, `vardesc`, `source_refs` |
| `load_example(:pwt \| :ddcg \| :mpdta \| :grunfeld)` | `PanelData{Float64}` | Populates `group_names`, `group_id`, `time_id`, `balanced`, `frequency`, `desc`, `vardesc`, `source_refs` |
| `load_example(:mroz \| :stackloss)` | `CrossSectionData{Float64}` | Populates `varnames`, `obs_id`, `desc`, `vardesc`, `source_refs` |
| `load_example(:wiot)` | `IOData{Float64}` | Populates `Z`, `Y`, `va`, `x`, `sectors`, `regions`, and `extensions` (`"employment"`, `"CO2"`) |
| `apply_tcode(y, tc)` / `inverse_tcode(y, tc; x_prev)` | `Vector{T}` | Preserves floating-point `T` (promotes non-float reals to `Float64`) |
| `apply_tcode(d, ...)` / `inverse_tcode(d, ...)` | `TimeSeriesData{T}` / `PanelData{T}` | Aligned length `T_obs - max_lost`; updates `tcode` (resets to all `1` on inverse); preserves `dates`, `time_labels`, `cohort_id`, `desc`, `vardesc`, `source_refs` |
| `apply_filter(d, ...)` | `TimeSeriesData{T}` / `PanelData{T}` | Trimmed to common valid range intersection; preserves `T`, `varnames`, `frequency`, `dates`, `time_labels`, `cohort_id`, `desc`, `vardesc`, `source_refs` |
| `panel_lag` / `panel_lead` / `panel_diff` | `Vector{T}` | Length `pd.T_obs` with `T(NaN)` at boundaries and time gaps |
| `add_panel_lag` / `add_panel_lead` / `add_panel_diff` | `PanelData{T}` | Appends `"lag{k}_{var}"` / `"lead{k}_{var}"` / `"d_{var}"` with `tcode = 1` |
| `balance_series` / `balance_panel` | `TimeSeriesData{T}` / `PanelData{T}` | Replaces `NaN` entries with Kalman-smoothed `X_sm`; preserves container metadata |

## Methods & Formulas

### Exact Inversion & Valid-Range Alignment

Given transformed observations ``z_1, \dots, z_m`` and pre-sample level anchor(s) ``x_0`` (or ``x_0, x_1``), `inverse_tcode` integrates recursively to recover original levels ``\hat{x}_t``:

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
- ``\hat{x}_0 = x_0`` initializes first-order codes (`2`, `5`), while ``\widehat{\Delta x}_0 = x_1 - x_0``, ``\widehat{\Delta \ln x}_0 = \ln x_1 - \ln x_0``, and ``\hat{g}_0 = x_1 / x_0 - 1`` initialize second-order codes (`3`, `6`, `7`)
- codes `1` and `4` invert point-by-point via ``\hat{x}_t = z_t`` and ``\hat{x}_t = \exp(z_t)`` without requiring `x_prev`

In `apply_filter`, each filter returns a valid index range ``[a_j, b_j]`` (`1:T` for HP, Beveridge–Nelson, Boosted HP, X-13, and Bandpass; interior subranges for Hamilton and Baxter–King). All columns are aligned to the common intersection ``[\max_j a_j,\, \min_j b_j]`` so downstream multivariate models receive synchronized samples. For `balance_series` and `balance_panel`, `estimate_nowcast_dfm` is invoked with `nM = n_vars`, `nQ = 0`, `max_iter = 50`, and `tol = 1e-3`, clamping `r` and `p` safely to sample dimensions.

### Typed Diagnostics & Licensing Invariants

- `DataValidationError`: raised by vector `apply_tcode(y, tc)` when `tc >= 4` on non-positive values; by `apply_tcode(d, ...)` when trimming leaves fewer than 1 observation; by `apply_filter` when filter valid ranges have an empty intersection; or by `load_example` if a TOML asset is missing.
- `ArgumentError`: raised on unknown dataset symbols in `load_example`, `tcode ∉ 1:7`, missing or short `x_prev` in `inverse_tcode`, unknown filter symbols or invalid `component` in `apply_filter`, negative lag/lead order `k < 0` in `panel_lag`/`panel_lead`, or `method != :dfm` in `balance_series`/`balance_panel`.

```@example data_trans
err_pos = try
    apply_tcode([-1.0, 2.0, 3.0], 5)
    nothing
catch e
    typeof(e)
end
err_ds = try
    load_example(:unknown_dataset)
    nothing
catch e
    typeof(e)
end
(nonpositive_tcode_error = err_pos, unknown_dataset_error = err_ds)
```

## References

- [acemoglu_naidu_restrepo_robinson2019](@cite)
- [banbura_modugno2014](@cite)
- [baxter_king1999](@cite)
- [beveridge_nelson1981](@cite)
- [brownlee1965](@cite)
- [callaway_santanna2021](@cite)
- [dube_girardi_jorda_taylor2023](@cite)
- [durbin_koopman2012](@cite)
- [feenstra_etal2015](@cite)
- [grunfeld1958](@cite)
- [hamilton1989](@cite)
- [hamilton2018filter](@cite)
- [hodrick_prescott1997](@cite)
- [johansen_juselius1990](@cite)
- [mccracken_ng2016](@cite)
- [mccracken_ng2020](@cite)
- [mckay_wolf2023](@cite)
- [miller_blair_2009](@cite)
- [mroz1987](@cite)
- [phillips_shi2021](@cite)
- [zellner1962](@cite)

**See also:** [Data Containers & Tables Interop](@ref data_containers), [Synthetic Data-Generating Processes](@ref simulation_dgp), [Time-Series Filters & Seasonal Adjustment](@ref filters_seasonal), [Panel Models](@ref panel_models), [Nowcasting](@ref nowcasting), [Input-Output Data & Parsers](@ref io_data), [API Reference](@ref api_page).
