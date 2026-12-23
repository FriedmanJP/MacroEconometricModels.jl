# [API Reference](@id api_page)

Complete exported and Julia `public` API documentation for **MacroEconometricModels.jl**, organized 1-to-1 with the **11-pillar `src/` architecture**. Every exported symbol renders on its owning pillar page via `@autodocs` with `Private = false`, and non-exported `public` contract symbols (`MacroEconometricModels.serial_fields`, `MacroEconometricModels.serial_construct`, `MacroEconometricModels.X13`) render under each pillar's **Module-Public API** section.

All action families follow a uniform verb-first grammar (`estimate_*`, `identify_*`, `select_*`, `test_*`, `filter_*`, `dgp_*`, `io_*`), while cross-model post-estimation analysis uses pure multiple-dispatch generics (`irf`, `fevd`, `historical_decomposition`, `forecast`, `nowcast`, `report`, `plot_result`).

```@docs
MacroEconometricModels.MacroEconometricModels
```

## Eleven-Pillar Reference Index

| Pillar | Source Directory | Scope | Narrative Manual |
|---|---|---|---|
| [Core Infrastructure API](@ref api_core) | `src/core/` | Abstract types, `MacroModelError`, logging, `StatsAPI`, JLD2 v2 serialization, `ReproManifest` v2, information structures, license notices, `public` serialization hooks | [Model Serialization](@ref model_serialization), [Reproducibility Provenance](@ref reproducibility_provenance), [Error Taxonomy](@ref error_diagnostics) |
| [Numerical Kernels API](@ref api_math) | `src/math/` | Kalman filter/smoother, Powell Dogleg root-finder, `Optim` facade, quadrature, HAC/LRV covariance, RI linear algebra | [Linear Algebra Kernels](@ref linear_kalman_kernels), [Nonlinear Numerical Solvers](@ref nonlinear_optimization_quadrature) |
| [Data Architecture API](@ref api_data) | `src/data/` | `TimeSeriesData`, `PanelData`, `CrossSectionData`, `diagnose`/`fix`, FRED transforms, bundled benchmark datasets, `dgp_*` and `true_*` simulators | [Time Series Containers](@ref time_series_data), [Macroeconomic Benchmark Datasets](@ref macroeconomic_datasets), [Stationarity Transformations](@ref stationarity_transforms), [Time Series Data Generators](@ref dgp_time_series) |
| [Univariate Time Series API](@ref api_timeseries) | `src/timeseries/` | Filters, `public` `X13`, spectral analysis, ARIMA/SARIMA/ARFIMA/state-space, ARCH/GARCH/SV/MGARCH, nonlinear TS, ARDL/NARDL/PMG/MIDAS/cointreg, forecast evaluation | [Hodrick-Prescott Filtering](@ref hp_filter) – [Forecast Combination](@ref forecast_combination) |
| [Multivariate Time Series API](@ref api_multivariate) | `src/multivariate/` | VAR/QVAR/BVAR/TVP-VAR/MF-VAR, VECM/PVAR, SVARMA, economic and statistical SVAR identification, innovation accounting, Local Projections, Factors/FAVAR, Nowcasting | [Reduced-Form Vector Autoregression](@ref var) – [BEKK Covariance GARCH](@ref bekk_garch) |
| [Regression Econometrics API](@ref api_regression) | `src/regression/` | OLS/IV/Quantile/SUR/3SLS, penalized and robust regression, discrete/LDV/count/RI logit, panel estimators, DiD/LP-DiD/RDD, GMM/SMM, nonparametrics | [Least Squares Regression](@ref ols_wls) – [Spline Series Regression](@ref spline_regression) |
| [Hypothesis Testing API](@ref api_teststat) | `src/teststat/` | Verb-first `test_<name>` suite: unit roots, bubbles, cointegration, structural breaks, panel tests, specification and residual diagnostics | [Classical Unit Root Tests](@ref classical_unit_root) – [Functional Form Diagnostics](@ref functional_form_tests) |
| [Structural Macroeconomics API](@ref api_structural) | `src/structural/` | `@block`/`@model`/`@agent`/`Economy` DSL and `TapeKernel`, perturbation/global/constrained/HA/OLG/CT solvers, `@observe`/`@priors`/`EstimationProblem`, ABCD, RI, policy counterfactuals, `Presets` | [Macro Modeling Language](@ref dsl_overview) – [Multi-Model Robust Counterfactuals](@ref model_bank_counterfactuals) |
| [Input-Output Analysis API](@ref api_io) | `src/io/` | `IOData`, Leontief/Ghosh, multipliers, linkages, SDA, extraction, RAS/GRAS, footprints, MRIO trade accounting, Baqaee–Farhi networks, MRIO loaders | [Leontief Demand-Driven Analysis](@ref leontief_demand) – [Biproportional Matrix Balancing](@ref matrix_balancing) |
| [Publication Reporting API](@ref api_reporting) | `src/reporting/` | Symmetric `report`, universal `Tables.jl` sources, `long_table`, `write_csv`, `coef_table`, `point_estimate`/`uncertainty_bounds`, `refs` | [Formatted Estimation Tables](@ref estimation_reporting), [Result Table Extraction](@ref tidy_result_tables), [Runtime Method Citations](@ref runtime_citations) |
| [Graphics Engine API](@ref api_plotting) | `src/plotting/` | `plot_result`, `PlotOutput`, native SVG (`render_svg`), PNG (`render_png`), PDF (`render_pdf`), `save_plot`, `display_plot` | [Unified Result Plotting](@ref interactive_plotting), [Publication Figure Export](@ref publication_figure_export) |

## Abstract Type Hierarchy

The abstract-type hierarchy is generated dynamically at build time by walking `InteractiveUtils.subtypes` from every top-level abstract root in `MacroEconometricModels`:

```@eval
using MacroEconometricModels
import InteractiveUtils
import Markdown
const _M = MacroEconometricModels
_pkgabs = Set{Type}()
for n in names(_M; all=true)
    isdefined(_M, n) || continue
    v = getfield(_M, n)
    (v isa Type && isabstracttype(v) && parentmodule(v) === _M) && push!(_pkgabs, v)
end
_roots = sort!([t for t in _pkgabs if !(supertype(t) in _pkgabs)]; by=string)
_io = IOBuffer()
function _walk(io, t, indent)
    kids = sort!(InteractiveUtils.subtypes(t); by=string)
    for (i, k) in enumerate(kids)
        last = i == length(kids)
        println(io, indent, last ? "└── " : "├── ", nameof(k))
        _walk(io, k, indent * (last ? "    " : "│   "))
    end
end
for r in _roots
    sup = supertype(r)
    supstr = parentmodule(sup) === _M ? string(nameof(sup)) : string(sup)
    println(_io, nameof(r), " <: ", supstr)
    _walk(_io, r, "")
    println(_io)
end
Markdown.parse("```\n" * String(take!(_io)) * "```")
```
