# [Reporting, Tables & Bibliographic Output](@id reporting_tables)

Publication-quality terminal, LaTeX, and HTML reporting, programmatic `Tables.jl` extraction, and runtime academic citations are unified across every model, test, filter, and data container in **MacroEconometricModels.jl**. This page documents the reporting facade (`report`), concurrency-safe backend switching (`set_display_backend`, `get_display_backend`, `with_display_backend`), `StatsAPI.coeftable` (`ModelCoefTable`) and `coef_table`, domain-adaptive confidence intervals (`DEFAULT_CI_MACRO`, `DEFAULT_CI_MICRO`, `default_ci_level`), tidy long-format exports (`long_table`, `write_csv`), unified result accessors (`point_estimate`, `has_uncertainty`, `uncertainty_bounds`), and multi-format bibliography lookup (`refs`).

```@setup rep_tbl
using MacroEconometricModels, DataFrames, LinearAlgebra, Random, Statistics
rng = Xoshiro(2026)

# Synthetic cross-sectional OLS dataset
n_obs = 120
X_reg = hcat(ones(n_obs), randn(rng, n_obs, 2))
y_reg = X_reg * [1.2, 0.85, -0.45] .+ 0.6 .* randn(rng, n_obs)
reg_m = estimate_reg(y_reg, X_reg; varnames=["const", "x1", "x2"], cov_type=:hc3)

# Synthetic stationary 2-variable VAR(1) + bootstrap IRF
T_var = 100
A_true = [0.55 0.12; -0.08 0.45]
Y_var = zeros(T_var, 2)
for t in 2:T_var
    Y_var[t, :] = A_true * Y_var[t - 1, :] .+ 0.5 .* randn(rng, 2)
end
ts_data = TimeSeriesData(Y_var; varnames=["output", "inflation"], frequency=Quarterly)
var_m = estimate_var(ts_data, 1)
var_irf = irf(var_m, 8; ci_method=:bootstrap, n_boot=40, seed=2026)
```

## Syntax

```text
# Comprehensive publication reports
report(x; conf_level=default_ci_level(x), repro=false)
report(io::IO, x; conf_level=default_ci_level(x), repro=false)

# Concurrency-safe PrettyTables display backend switching (:text, :latex, :html)
set_display_backend(backend::Symbol) -> Symbol
get_display_backend() -> Symbol
with_display_backend(f, backend::Symbol)

# Coefficient tables, domain-adaptive CI defaults, and Tables.jl exports
coeftable(m; level=default_ci_level(m)) -> ModelCoefTable
coef_table(m; conf_level=default_ci_level(m)) -> NamedTuple
default_ci_level(m) -> Float64
DataFrame(m)                                  # direct Tables.jl source conversion
long_table(result) -> DataFrame               # tidy long table for array/forecast results
write_csv(result, path::AbstractString) -> String

# Unified AbstractAnalysisResult accessors
point_estimate(result)
has_uncertainty(result) -> Bool
uncertainty_bounds(result) -> Union{Nothing,Tuple}

# Runtime bibliographic references (:text, :latex, :bibtex, :html)
refs(x; format=get_display_backend())
refs(io::IO, x; format=get_display_backend())
refs(io::IO, method::Symbol; format=get_display_backend())
```

## Quick Start

Print a formatted OLS regression report displaying HC3 robust standard errors [white1980](@cite), two-sided t-statistics, p-values, significance stars, and the microeconometric default 90% confidence interval (`DEFAULT_CI_MICRO`):

```@example rep_tbl
report(reg_m)
```

Convert a model's `coeftable` directly to a `DataFrame`, and extract a tidy long-format impulse-response table with explicit `horizon`, `variable`, and `shock` keys:

```@example rep_tbl
df_coef = DataFrame(coeftable(reg_m))
df_irf = long_table(var_irf)
(coef_cols = names(df_coef), n_coef_rows = nrow(df_coef),
 irf_cols = names(df_irf), n_irf_rows = nrow(df_irf))
```

Emit academic references directly from a fitted model instance in AEA plain text (matching the active display backend):

```@example rep_tbl
refs(var_m; format=:text)
```

## Specification & Usage

### Display Backends & Confidence Interval Reporting

Every `report` and `Base.show` method routes its tables through a central `PrettyTables` wrapper governed by two state layers: a process-wide default set via `set_display_backend` and a task-local `Base.ScopedValues.ScopedValue` override bound by `with_display_backend`. Because `with_display_backend` isolates the active backend to the calling task and its spawned children, concurrent tasks can format LaTeX tables and terminal reports simultaneously without race conditions.

For every parameter estimate ``\hat{\theta}_j`` with standard error ``\operatorname{SE}(\hat{\theta}_j)`` and coverage level ``1 - \alpha \in (0, 1)``, `report`, `coeftable`, and `coef_table` compute test statistics, two-sided p-values, and symmetric confidence bounds uniformly:

```math
t_j = \frac{\hat{\theta}_j}{\operatorname{SE}(\hat{\theta}_j)}, \qquad p_j = 2\bigl(1 - F_{\nu}(|t_j|)\bigr), \qquad \operatorname{CI}_{1-\alpha}(\theta_j) = \hat{\theta}_j \pm c_{\nu, 1 - \alpha/2} \operatorname{SE}(\hat{\theta}_j)
```

where:
- ``\hat{\theta}_j`` is the ``j``-th point estimate (coefficient, marginal effect, or treatment effect)
- ``\operatorname{SE}(\hat{\theta}_j)`` is the associated standard error (classical, HC0–HC3 [white1980](@cite), Newey–West HAC [newey_west1987](@cite), clustered, or bootstrap)
- ``F_{\nu}`` is the Student-``t`` CDF with residual degrees of freedom ``\nu = T_{\text{eff}} - k`` for finite-sample linear estimators, or the standard normal CDF ``\Phi`` for asymptotic MLE, GMM, and discrete-choice estimators
- ``c_{\nu, 1 - \alpha/2} = F_{\nu}^{-1}(1 - \alpha/2)`` is the two-sided critical value for the requested `conf_level` or `level`

```@example rep_tbl
latex_out = with_display_backend(:latex) do
    sprint(io -> report(io, reg_m; conf_level=0.95))
end
html_out = with_display_backend(:html) do
    sprint(io -> report(io, reg_m))
end
ct_var = coeftable(var_m)
(backend_restored = get_display_backend(),
 latex_booktabs = occursin("\\toprule", latex_out),
 latex_95_header = occursin("95\\% CI Low", latex_out),
 latex_ot1_math = occursin("\$P>|t|\$", latex_out),
 html_table = occursin("<table>", html_out),
 var_ci_level = ct_var.conf_level,
 var_rows = length(ct_var.rownms))
```

In `:text` mode, `PrettyTables` horizontal and vertical cropping is disabled so significance stars and footer notes are never silently truncated in non-TTY pipes or documentation logs. In `:latex` mode, tables emit `booktabs` rules and automatically wrap headers or cells containing `<`, `>`, or `|` (such as `<0.0001` p-values) in LaTeX math mode so OT1-encoded documents compile without symbol corruption. Notice that `coeftable(var_m)` automatically applies the 68% macroeconomic convention (`DEFAULT_CI_MACRO`), whereas `coeftable(reg_m)` uses the 90% microeconometric convention (`DEFAULT_CI_MICRO`).

### Universal `Tables.jl` Integration, Tidy Long Tables & CSV Export

Single-shape models (`RegModel`, `VARModel`, `PanelRegModel`, `LogitModel`, `ProbitModel`, `DIDResult`, `MarginalEffects`, `SURModel`, `ThreeSLSModel`, `LeontiefModel`, `GhoshModel`, and others), `ModelCoefTable`, and all six data containers (`TimeSeriesData`, `PanelData`, `CrossSectionData`, `IOData`, `DataSummary`, `DataDiagnostic`) implement the `Tables.jl` source interface (`istable`, `columnaccess`, `rowaccess`, `schema`, `columns`, `rows`). Passing any such object directly to `DataFrame(x)` extracts exact unrounded `Float64` columns matching `report(x)`.

Array-valued dynamic objects (`ImpulseResponse`, `BayesianImpulseResponse`, `FEVD`, `BayesianFEVD`, `LPImpulseResponse`, `LPFEVD`, `HistoricalDecomposition`, `BayesianHistoricalDecomposition`, `AbstractForecastResult`, `NowcastForecast`, `PolicyForecast`, and quantile/spectral dynamic objects) implement both `long_table(result)` and direct `Tables.jl` column access:

| Result Family | Indexing Convention | Exported Columns |
|---|---|---|
| `RegModel`, `PanelRegModel`, `LogitModel`, `ProbitModel`, `PoissonModel` | One row per regressor | `term`, `estimate`, `std_error`, `stat`, `p_value`, `ci_lower`, `ci_upper` |
| `VARModel`, `SURModel`, `ThreeSLSModel` | Stacked `(equation, term)` | `equation`, `term`, `estimate`, `std_error`, `stat`, `p_value`, `ci_lower`, `ci_upper` |
| `OrderedLogitModel`, `NegBinModel`, `QuantileRegModel`, `MultinomialLogitModel` | Grouped multi-block rows | Block/group key (`block`, `tau`, `alternative`) + coefficient columns |
| `ImpulseResponse`, `BayesianImpulseResponse`, `LPImpulseResponse` | 0-based `horizon` (`0:H-1`) | `horizon`, `variable`, `shock`, `value`, (`se`,) `lower`, `upper` |
| `FEVD`, `BayesianFEVD`, `LPFEVD` | 1-based `horizon` (`1:H`) | `horizon`, `variable`, `shock`, `value`, (`se`, `lower`, `upper`) |
| `HistoricalDecomposition`, `BayesianHistoricalDecomposition` | 1-based `time` index | `time`, `variable`, `shock`, `value`, (`lower`, `upper`) |
| `AbstractForecastResult`, `NowcastForecast`, `PolicyForecast` | 1-based `horizon` / `period` | `horizon`/`period`, `variable`, `value`, (`lower`, `upper`) |
| `TimeSeriesData`, `PanelData`, `CrossSectionData`, `IOData` | Observation or sector rows | Optional `date`/`group`/`time`/`cohort` keys + numeric series columns |

When an array-valued result carries no uncertainty bands (`ci_type == :none` or `ci_method == :none`), `lower` and `upper` populate with `missing`. Every tabular result exports to RFC-4180 CSV via `write_csv(result, path)` using pure `Base` I/O (zero external CSV dependency), quoting cells with commas, double quotes, carriage returns, or newlines and doubling internal quotes (`""`).

```@example rep_tbl
ct95 = coeftable(reg_m; level=0.95)
df_ts = DataFrame(ts_data)
csv_check = mktempdir() do d
    p_coef = write_csv(reg_m, joinpath(d, "reg.csv"))
    p_irf = write_csv(var_irf, joinpath(d, "irf.csv"))
    (reg_header = first(readlines(p_coef)),
     irf_header = first(readlines(p_irf)),
     irf_lines = length(readlines(p_irf)))
end
lo, hi = uncertainty_bounds(var_irf)
(ts_cols = names(df_ts),
 ts_rows = nrow(df_ts),
 ct_level = ct95.conf_level,
 has_ci = has_uncertainty(var_irf),
 pe_size = size(point_estimate(var_irf)),
 bounds_size = (size(lo), size(hi)),
 csv_check = csv_check)
```

### Runtime Bibliographic Citations (`refs`)

`refs` resolves academic citations lazily from the bundled TOML bibliography using `Base.OncePerProcess`, supporting both instance dispatch on fitted models and results and symbol dispatch on estimator keys (such as `:johansen`, `:fastica`, `:newey_west`, or `:minnesota`). Method-sensitive overloads adapt citations automatically to estimation choices: `ICASVARResult` appends the specific ICA algorithm paper (`:fastica`, `:jade`, `:sobi`, `:dcov`, `:hsic`, `:cvm`), `NonGaussianMLResult` appends the error-distribution reference, `PanelRegModel` appends Mundlak's correlated random-effects citation under `:re` or `:cre`, and `RegDiagnosticResult` resolves the exact diagnostic test executed.

```@example rep_tbl
refs(:johansen; format=:bibtex)
```

```@example rep_tbl
html_ref = sprint(io -> refs(io, var_m; format=:html))
latex_ref = sprint(io -> refs(io, var_m; format=:latex))
(has_bibitem = occursin("\\bibitem{", latex_ref),
 has_html_em = occursin("<em>", html_ref),
 macro_default_ci = default_ci_level(var_m),
 micro_default_ci = default_ci_level(reg_m))
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `conf_level` | `Real` | `default_ci_level(m)` | Two-sided confidence/credible coverage in `(0, 1)` for `report` and `coef_table` (`0.68` macro, `0.90` micro) |
| `level` | `Real` | `default_ci_level(m)` | Two-sided confidence/credible coverage in `(0, 1)` for `StatsAPI.coeftable` |
| `repro` | `Bool` | `false` | Opt-in reproducibility footer in `report(x; repro=true)` appending seed, thread count, versions, and git revision |
| `format` | `Symbol` | `get_display_backend()` | Citation output format in `refs`: `:text` (AEA plain text), `:latex` (`\bibitem`), `:bibtex`, or `:html` |

Positional backend selector for `set_display_backend(backend)` and `with_display_backend(f, backend)`: `backend::Symbol` must be `:text` (initial default), `:latex`, or `:html`.

## Stored Results

| Symbol / Type | Key Fields / Value | Interface & Accessors |
|---|---|---|
| `ModelCoefTable` | `cols::Vector{Vector}`, `colnms::Vector{String}`, `rownms::Vector{String}`, `pvalcol::Int`, `teststatcol::Int`, `conf_level::Float64` | `show`, `Tables.columns`, `Tables.rows`, `Tables.schema`, `DataFrame(ct)` |
| `coef_table(m)` | `NamedTuple` with `term`, `estimate`, `std_error`, `stat`, `p_value`, `ci_lower`, `ci_upper` (plus grouping keys on multi-block models) | Direct `Tables.jl` column table; `DataFrame(coef_table(m))` |
| `long_table(r)` | `DataFrame` with index keys (`horizon`/`time`, `variable`, `shock`, optional `tau`) and numeric values (`value`, optional `se`, `lower`, `upper`) | `write_csv`, `Tables.columns`, standard `DataFrames` operations |
| `DEFAULT_CI_MACRO` | `0.68` (`DEFAULT_QUANTILES_MACRO = [0.16, 0.5, 0.84]`) | Default coverage for VAR/BVAR, VECM, LP, DSGE, state-space, factors, volatility, and Bayesian posteriors |
| `DEFAULT_CI_MICRO` | `0.90` (`DEFAULT_QUANTILES_MICRO = [0.05, 0.5, 0.95]`) | Default coverage for OLS/IV/WLS, discrete choice, count, quantile, panel, RDD, SUR/3SLS, GMM/SMM, and DiD |
| `AbstractAnalysisResult` | Unified interface: `point_estimate(r)`, `has_uncertainty(r)`, `uncertainty_bounds(r)` | Implemented across IRF, FEVD, HD, forecast, DiD, counterfactual, and Bayesian posterior result types |

## Methods & Formulas

### Domain-Adaptive Confidence Defaults & Numeric Formatting

Package-wide interval coverage separates macroeconomic impulse-response conventions (`DEFAULT_CI_MACRO = 0.68`, corresponding to ``\pm 1`` standard error under normality) from cross-sectional and microeconometric conventions (`DEFAULT_CI_MICRO = 0.90`). For results that persist a user-specified estimation-time level (`RDDResult`, `DIDResult`, `EventStudyLP`, `LPDiDResult`, `HonestDiDResult`, `MarginalEffects`, `OddsRatio`, `QuantileRegModel`, `ThresholdModel`, `BaiPerronResult`, `CorTestResult`), `default_ci_level(m)` returns the stored level automatically. Hypothesis-test significance thresholds remain fixed at the 5% level (`0.05`), and significance stars mark `***` (``p < 0.01``), `**` (``p < 0.05``), and `*` (``p < 0.10``).

Table cells route through a fixed-decimal formatter normalizing `-0.0` to `0.0`, switching to scientific notation (`%.3g`) below ``5 \times 10^{-5}`` or at ``10^6`` and above, and bounding extreme p-values to `"<0.0001"` and `">0.9999"`. Intercept labels normalize to `"(Intercept)"` solely at render time so internal parameter lookups remain unchanged.

### Scoped State Isolation & Input Validation

`get_display_backend()` resolves `something(_DISPLAY_BACKEND[], _DISPLAY_BACKEND_DEFAULT[])`, giving task-scoped `with_display_backend` precedence over process-wide `set_display_backend`. Display methods never emit `@warn` directly; convergence or identification notes render as pure backend-aware footer banners so terminal, LaTeX, and HTML outputs remain deterministic. Invalid arguments raise `ArgumentError` immediately:

- Unrecognized `backend` outside `(:text, :latex, :html)` in `set_display_backend` or `with_display_backend`.
- Non-finite, boolean, or out-of-range `conf_level` / `level` outside ``(0, 1)``.
- Unknown `format` outside `(:text, :latex, :html, :bibtex)`, unknown reference key, or unmapped symbol/type in `refs`.

## References

- [greene2018](@cite)
- [hamilton1994](@cite)
- [newey_west1987](@cite)
- [white1980](@cite)
- [wooldridge2010](@cite)

**See also:** [Pure-Julia Visualization & Plot Export](@ref visualization), [Serialization v2 & Reproducibility Provenance](@ref serialization_repro), [Diagnostics, Scoped Logging & Math Kernels](@ref diagnostics_math), [Data Containers & Validation](@ref data_containers), [API Reference](@ref api_page).
