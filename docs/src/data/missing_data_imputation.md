# [Missing Data Imputation](@id missing_data_imputation)

Real-world macroeconomic releases and international panels exhibit ragged publication edges, historical gaps, and non-finite entries. **MacroEconometricModels.jl** provides a non-mutating diagnostic and repair pipeline—[`diagnose`](@ref), [`fix`](@ref), [`dropna`](@ref), [`keeprows`](@ref), [`balance_series`](@ref), and [`balance_panel`](@ref)—spanning listwise deletion, within-series linear interpolation, mean imputation, and Kalman-smoothed dynamic factor model (DFM) balancing.

```@setup miss_imp
using MacroEconometricModels, DataFrames, Random
rng = Xoshiro(2026)

md = load_example(:fred_md)
pwt = load_example(:pwt)
```

## Syntax

```julia
# Missing-data audit and row filtering
dg = diagnose(d::AbstractMacroData)
dn = dropna(d::AbstractMacroData; vars=nothing)
dk = keeprows(d::AbstractMacroData, mask_or_indices)

# Deterministic repair (:listwise, :interpolate, :mean)
dc = fix(d::TimeSeriesData;   method=:listwise)
dc = fix(d::PanelData;        method=:listwise)
dc = fix(d::CrossSectionData; method=:listwise)

# Kalman-smoothed Dynamic Factor Model imputation
ts_bal = balance_series(ts::TimeSeriesData; method=:dfm, r=3, p=2)
pd_bal = balance_panel(pd::PanelData;       method=:dfm, r=3, p=2)
```

## Quick Start

Audit a monthly **FRED-MD** subsample containing real-time publication lags, repair interior gaps by linear interpolation via `fix`, and confirm cleanliness via `diagnose`:

```@example miss_imp
base_m = apply_tcode(extract_balanced(md[:, ["INDPRO", "PAYEMS", "CPIAUCSL", "UNRATE", "FEDFUNDS"]])[end-119:end, :])
mat_gap = copy(to_matrix(base_m))
mat_gap[25, 1] = NaN
mat_gap[60, 3] = Inf
ts_gap = TimeSeriesData(mat_gap; varnames=varnames(base_m), frequency=Monthly)
report(diagnose(ts_gap))
```

```@example miss_imp
ts_interp = fix(ts_gap; method=:interpolate)
report(diagnose(ts_interp))
```

## Model Specification

For multivariate ragged-edge imputation, `balance_series` and `balance_panel` model the standardized ``n``-variable panel ``X_t`` with an ``r``-factor state-space dynamic factor model estimated via the Expectation-Maximization (EM) Kalman smoother [banbura_modugno2014](@cite), [mccracken_ng2016](@cite):

```math
X_t = \Lambda F_t + e_t,
\qquad
F_t = \sum_{\ell=1}^{p} A_\ell F_{t-\ell} + u_t,
\qquad
e_t \sim \mathcal{N}(0, R),
\quad
u_t \sim \mathcal{N}(0, Q)
```

where:
- ``X_t \in (\mathbb{R} \cup \{\text{NaN}\})^n`` is the partially observed indicator vector at period ``t``
- ``F_t \in \mathbb{R}^r`` is the latent common factor vector following a stationary ``\text{VAR}(p)`` with transition matrices ``A_1, \dots, A_p``
- ``\Lambda \in \mathbb{R}^{n \times r}`` is the factor loading matrix and ``R`` is the diagonal idiosyncratic covariance matrix
- Missing entries in ``X_t`` are excluded dynamically from the Kalman measurement update and replaced by their smoothed projections ``\hat{X}_{t \mid T} = \hat{\Lambda}\hat{F}_{t \mid T}``

## Empirical Usage

### Ragged-Edge DFM Balancing

In monthly real-time macroeconomic datasets, hard indicators such as industrial production (`INDPRO`) and consumer prices (`CPIAUCSL`) release with one- to two-month lags relative to interest rates (`FEDFUNDS`). `balance_series` leverages cross-sectional comovement across the full indicator block to impute trailing ragged edges via EM Kalman smoothing:

```@example miss_imp
mat_rag = copy(to_matrix(base_m))
mat_rag[end-1:end, 1] .= NaN   # 2-month publication lag on INDPRO
mat_rag[end, 3] = NaN          # 1-month publication lag on CPIAUCSL
mat_rag[45, 2] = NaN           # interior missing observation on PAYEMS
ts_rag = TimeSeriesData(mat_rag; varnames=varnames(base_m), frequency=Monthly)
report(diagnose(ts_rag))
```

```@example miss_imp
ts_bal = balance_series(ts_rag; method=:dfm, r=2, p=1)
report(describe_data(ts_bal))
```

### Within-Group Panel Balancing

On longitudinal panels such as the OECD **Penn World Table** [feenstra_etal2015](@cite), both `fix` (`:interpolate`, `:mean`) and `balance_panel` operate strictly within each country so imputed growth observations never leak across cross-sectional units. Here we take five stationary annual national-accounts growth indicators (`rgdpna`, `rconna`, `emp`, `avh`, `pl_gdpo`) for Canada, the United Kingdom, and the United States (`T = 73` years each), introduce a trailing GDP publication lag and an interior employment gap, and recover both via within-country DFM Kalman smoothing:

```@example miss_imp
mask_g3 = [pwt.group_names[g] in ("CAN", "GBR", "USA") for g in pwt.group_id]
pwt_g3  = apply_tcode(pwt[mask_g3, ["rgdpna", "rconna", "emp", "avh", "pl_gdpo"]], 5)
df_pwt  = DataFrame(pwt_g3)
df_pwt[73, :rgdpna] = NaN    # trailing real GDP publication lag (Canada)
df_pwt[110, :emp]   = NaN    # interior employment gap (United Kingdom)
pwt_gap = xtset(df_pwt, :group, :time; frequency=Yearly)
pwt_bal = balance_panel(pwt_gap; method=:dfm, r=1, p=1)
report(diagnose(pwt_bal))
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:listwise` | Missing-value handler in `fix` (`:listwise`, `:interpolate`, or `:mean`); defaults to `:dfm` in `balance_series` and `balance_panel` |
| `vars` | `Union{AbstractVector,Nothing}` | `nothing` | Column subset (`Int`, `Symbol`, or `String`) checked by `dropna` (default: all columns) |
| `r` | `Int` | `3` | Latent factor count in `balance_series` and `balance_panel` (clamped internally to `1:min(n_vars - 1, T_obs - 1)`) |
| `p` | `Int` | `2` | Factor VAR lag order in `balance_series` and `balance_panel` (clamped internally to `1:(T_obs ÷ 3)`) |

## Stored Results

| Operation | Returned Type | Output Invariants |
|---|---|---|
| `diagnose(d)` | `DataDiagnostic` | Per-variable `n_nan`, `n_inf`, `is_constant`, overall `is_short` (`T_obs < 10`), and boolean `is_clean` |
| `fix(d; method=...)` | Same container type as `d` | Replaces `±Inf` with `NaN` before handling; preserves element type `T`, dates, and metadata |
| `dropna(d; vars=...)` | Same container type as `d` | Drops rows with any non-finite entry in selected columns; updates panel `balanced` flag |
| `balance_series(ts)` / `balance_panel(pd)` | `TimeSeriesData{T}` / `PanelData{T}` | Replaces `NaN` entries with EM Kalman-smoothed `X_sm`; returns `ts` unchanged if already clean |

## Methodology

### Linear Interpolation Formula

Under `fix(d; method=:interpolate)`, every `±Inf` is normalized to `NaN`, leading `NaN`s before the first finite index ``i_{\min}`` are backward-filled with ``x_{i_{\min}}``, trailing `NaN`s after ``i_{\max}`` are forward-filled with ``x_{i_{\max}}``, and interior gaps spanning indices ``i_0`` to ``i_1`` are linearly interpolated:

```math
x_k = x_{i_0} + \frac{k - i_0}{i_1 - i_0}\bigl(x_{i_1} - x_{i_0}\bigr),
\qquad
i_0 < k < i_1
```

where:
- ``i_0`` and ``i_1`` are the nearest finite observations bracketing the missing run
- on `PanelData`, interpolation and mean imputation execute separately on each entity slice `group_id .== g`
- on `CrossSectionData`, `:interpolate` maps automatically to `:mean` because cross-sectional rows have no temporal order

For `balance_series` and `balance_panel`, `estimate_nowcast_dfm` runs with `nM = n_vars`, `nQ = 0`, `max_iter = 50`, and `tol = 1e-3`, clamping `r` and `p` safely to sample dimensions before extracting the smoothed matrix `X_sm`.

### Error Diagnostics

- `DataValidationError`: raised when `fix` or `dropna` leaves zero valid observations or when every remaining column in `fix` is constant.
- `ArgumentError`: raised when `fix` receives `method ∉ (:listwise, :interpolate, :mean)`, when `balance_series` receives `method != :dfm`, when `balance_panel` receives `method ∉ (:dfm, :intersect, :inner, :complete_groups, :pad_nan)`, or when `dropna` references an unknown variable name.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Stationarity Transformations](@ref stationarity_transforms), [Time Series Containers](@ref time_series_data), [Panel Data Containers](@ref panel_data), [Dynamic Factor Nowcasting](@ref nowcast_dfm), [Data Architecture API](@ref api_data).
