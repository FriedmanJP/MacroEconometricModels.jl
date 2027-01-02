# [Result Table Extraction](@id tidy_result_tables)

Programmatic result extraction turns every fitted model, hypothesis test, dynamic impulse response, forecast, and data container into unrounded column tables interoperable with `Tables.jl`, `DataFrames.jl`, and RFC-4180 CSV workflows [greene2018](@cite), [hamilton1994](@cite). This page documents `StatsAPI.coeftable` (`ModelCoefTable`), `coef_table`, direct `Tables.jl` conversion (`DataFrame(m)`), tidy long-format exports (`long_table`), pure-`Base` CSV export (`write_csv`), and unified `AbstractAnalysisResult` accessors (`point_estimate`, `has_uncertainty`, `uncertainty_bounds`).

## Syntax

```julia
# Coefficient tables (StatsAPI.coeftable and raw NamedTuple)
ct = coeftable(m; level=default_ci_level(m))     # ModelCoefTable (Tables.jl source)
nt = coef_table(m; conf_level=default_ci_level(m))

# Direct Tables.jl conversion, tidy long tables, and pure-Base RFC-4180 CSV export
df = DataFrame(m)
df = long_table(result)
p  = write_csv(result, path::AbstractString)

# Unified AbstractAnalysisResult accessors
pe = point_estimate(result)
hu = has_uncertainty(result)
bd = uncertainty_bounds(result)
```

## Quick Start

Extract a `StatsAPI` `ModelCoefTable` for the Grunfeld OLS regression at 95% confidence coverage and display it via `report`:

```@example inf_tables
using MacroEconometricModels, DataFrames

grun = load_example(:grunfeld)
grun_cs = CrossSectionData(to_matrix(grun); varnames=grun.varnames)
reg_m = estimate_reg(grun_cs, :invest, [:value, :capital]; cov_type=:hc3)
ct95 = coeftable(reg_m; level=0.95)
report(ct95)
```

Convert a multi-equation `VARModel` directly to a `DataFrame` with exact unrounded `Float64` estimates, standard errors, test statistics, p-values, and confidence bounds:

```@example inf_tables
mp = dropna(load_example(:mp_shocks)[:, ["ygap", "infl", "ffr"]])
var_m = estimate_var(mp, 2)
report(first(DataFrame(var_m), 6))
```

Extract a tidy long-format `DataFrame` from a bootstrap `ImpulseResponse` with 0-based `horizon`, `variable`, `shock`, `value`, `lower`, and `upper` columns:

```@example inf_tables
var_irf = irf(var_m, 8; ci_method=:bootstrap, n_boot=40, seed=2026)
report(first(long_table(var_irf), 6))
```

## Model Specification

Every single-shape model exports exact unrounded numeric columns matching its printed `report(m)` table, while multi-dimensional dynamic results flatten onto explicit index coordinates so downstream plotting, regression, and archival scripts never rely on fragile positional array slicing [wooldridge2010](@cite), [hamilton1994](@cite):

```math
\mathcal{T}_{\text{coef}}(m) = \bigl\{\text{key},\; \hat{\theta}_j,\; \operatorname{SE}_j,\; t_j,\; p_j,\; L_j,\; U_j\bigr\}_{j=1}^{K}, \qquad \mathcal{T}_{\text{dyn}}(r) = \bigl\{(h, v, s),\; \hat{y}_{hvs},\; L_{hvs},\; U_{hvs}\bigr\}
```

where:
- ``\mathcal{T}_{\text{coef}}(m)`` is the `Tables.jl` column table returned by `coef_table(m)` and `Tables.columns(m)` with exact `Float64` entries,
- ``\mathcal{T}_{\text{dyn}}(r)`` is the tidy long-format `DataFrame` returned by `long_table(r)` and `Tables.columns(r)` for array-valued dynamic objects,
- ``h \in \{0, \ldots, H-1\}`` indexes impulse-response horizons (0-based impact horizon), whereas ``h \in \{1, \ldots, H\}`` indexes forecast and FEVD horizons (1-based).

## Empirical Usage

### Universal `Tables.jl` Schema Across Result Families

All single-shape models, data containers (`TimeSeriesData`, `PanelData`, `CrossSectionData`, `IOData`, `DataSummary`, `DataDiagnostic`), `ModelCoefTable`, and `long_table`-backed dynamic arrays implement `Tables.istable`, `Tables.columnaccess`, `Tables.rowaccess`, `Tables.schema`, `Tables.columns`, and `Tables.rows`:

| Result Family | Indexing Convention | Exported Columns |
|---|---|---|
| `RegModel`, `PanelRegModel`, `LogitModel`, `ProbitModel`, `PoissonModel` | One row per regressor | `term`, `estimate`, `std_error`, `stat`, `p_value`, `ci_lower`, `ci_upper` |
| `VARModel`, `SURModel`, `ThreeSLSModel` | Stacked `(equation, term)` | `equation`, `term`, `estimate`, `std_error`, `stat`, `p_value`, `ci_lower`, `ci_upper` |
| `OrderedLogitModel`, `NegBinModel`, `QuantileRegModel`, `MultinomialLogitModel` | Grouped multi-block rows | Group key (`block`, `tau`, `alternative`) plus coefficient columns |
| `ImpulseResponse`, `BayesianImpulseResponse`, `LPImpulseResponse` | 0-based `horizon` (`0:H-1`) | `horizon`, `variable`, `shock`, `value`, (`se`,) `lower`, `upper` |
| `FEVD`, `BayesianFEVD`, `LPFEVD` | 1-based `horizon` (`1:H`) | `horizon`, `variable`, `shock`, `value`, (`se`, `lower`, `upper`) |
| `HistoricalDecomposition`, `BayesianHistoricalDecomposition` | 1-based `time` index | `time`, `variable`, `shock`, `value`, (`lower`, `upper`) |
| `AbstractForecastResult`, `NowcastForecast`, `PolicyForecast` | 1-based `horizon` / `period` | `horizon`/`period`, `variable`, `value`, (`lower`, `upper`) |
| `TimeSeriesData`, `PanelData`, `CrossSectionData`, `IOData` | Observation or sector rows | Optional `date`/`group`/`time`/`cohort` keys plus numeric columns |

For example, passing `var_fevd` directly to `DataFrame` extracts the identical tidy table produced by `long_table(var_fevd)`:

```@example inf_tables
var_fevd = fevd(var_m, 8)
report(first(DataFrame(var_fevd), 6))
```

### Pure-Base RFC-4180 CSV Export

`write_csv(result, path)` exports any `Tables.jl`-compatible model, test, container, or `long_table`-backed array to RFC-4180 CSV using pure `Base` I/O (zero external CSV dependency), quoting cells with commas, double quotes, or line breaks and doubling embedded quotes (`""`):

```@example inf_tables
csv_df = mktempdir() do d
    p_reg = write_csv(reg_m, joinpath(d, "grunfeld_ols.csv"))
    p_irf = write_csv(var_irf, joinpath(d, "monetary_irf.csv"))
    DataFrame(File = ["grunfeld_ols.csv", "monetary_irf.csv"],
              Header = [first(readlines(p_reg)), first(readlines(p_irf))],
              Rows = [length(readlines(p_reg)) - 1, length(readlines(p_irf)) - 1])
end
report(csv_df)
```

### Unified `AbstractAnalysisResult` Accessors

Generic post-estimation pipelines inspect point estimates and uncertainty bounds uniformly across frequentist IRFs, Bayesian posteriors, FEVDs, historical decompositions, forecasts, DiD estimates, and counterfactuals without branching on struct field names:

```@example inf_tables
lo, hi = uncertainty_bounds(var_irf)
report(DataFrame(Result = ["ImpulseResponse (bootstrap)", "FEVD (point)"],
                 Point_Shape = [string(size(point_estimate(var_irf))),
                                string(size(point_estimate(var_fevd)))],
                 Has_Uncertainty = [has_uncertainty(var_irf), has_uncertainty(var_fevd)],
                 Bounds_Shape = ["$(size(lo)) / $(size(hi))",
                                 string(uncertainty_bounds(var_fevd))]))
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `level` | `Real` | `default_ci_level(m)` | Two-sided confidence or credible coverage in `(0, 1)` for `StatsAPI.coeftable`. |
| `conf_level` | `Real` | `default_ci_level(m)` | Two-sided confidence or credible coverage in `(0, 1)` for `coef_table` and `uncertainty_bounds` on posterior results. |

## Stored Results

| Type / Function | Key Fields / Return Shape | Accessors |
|---|---|---|
| `ModelCoefTable` | `cols::Vector{Vector}`, `colnms::Vector{String}`, `rownms::Vector{String}`, `pvalcol::Int`, `teststatcol::Int`, `conf_level::Float64` | `report`, `show`, `Tables.columns`, `Tables.rows`, `Tables.schema`, `DataFrame` |
| `coef_table(m)` | `NamedTuple` of column vectors (`term`, `estimate`, `std_error`, `stat`, `p_value`, `ci_lower`, `ci_upper`, plus block/equation keys) | Direct `Tables.jl` source; `DataFrame(coef_table(m))` |
| `long_table(r)` | `DataFrame` with explicit index columns (`horizon`/`time`, `variable`, `shock`) and numeric columns (`value`, optional `se`, `lower`, `upper`) | `write_csv`, `Tables.columns`, standard `DataFrames` operations |
| `AbstractAnalysisResult` | Generic interface (`point_estimate`, `has_uncertainty`, `uncertainty_bounds`) | Works uniformly across IRF, FEVD, HD, forecast, DiD, counterfactual, and Bayesian types |

## Methodology

### Structural Consistency Across Tabular Sinks

`coeftable(m; level=...)` delegates directly to `coef_table(m; conf_level=level)` and wraps the resulting column `NamedTuple` into a `ModelCoefTable` with detected `pvalcol` and `teststatcol` indices. Omitted or degenerate zero/non-finite standard-error rows emit `NaN` standard errors, test statistics, p-values, and confidence bounds rather than zero-width intervals; `RegModel`, `PanelRegModel`, `ARDLModel`, and `DIDResult` include an `omitted::Vector{Bool}` column, `DIDResult` and `DIDAggResult` include `band_type`, `crit_value`, and `conf_level` columns, `QuantileImpulseResponse` includes `ci_type` and `conf_level` columns, and hypothesis-test results propagate `DataFrames.metadata(r)` specification attributes onto `DataFrame(r)`. Whenever an array-valued result carries no uncertainty intervals (`ci_type == :none` or `ci_method == :none`), `long_table` populates `lower` and `upper` with `missing` so downstream schemas stay invariant across inference settings.

### Error Diagnostics

- `coeftable` and `coef_table` throw `ArgumentError` if `level` or `conf_level` is boolean, non-finite, or outside `(0, 1)`.
- `point_estimate` throws `ArgumentError` if called on a custom `AbstractAnalysisResult` subtype without a registered dispatch.
- `write_csv` throws `ArgumentError` if passed an object that does not implement the `Tables.jl` source interface or `long_table`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Formatted Estimation Tables](@ref estimation_reporting), [Runtime Method Citations](@ref runtime_citations), [Tabular Interoperability](@ref tables_interoperability), [Publication Reporting API](@ref api_reporting).
