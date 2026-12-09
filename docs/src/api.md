# [API Reference](@id api_page)

Complete exported and Julia `public` API documentation for **MacroEconometricModels.jl**, organized 1-to-1 with the **11-pillar `src/` architecture**. Every exported symbol renders on its owning pillar page via `@autodocs` with `Private = false`, and non-exported `public` contract symbols (`MacroEconometricModels.serial_fields`, `MacroEconometricModels.serial_construct`, `MacroEconometricModels.X13`) render under each pillar's **Module-Public API** section.

All action families follow a uniform verb-first grammar (`estimate_*`, `identify_*`, `select_*`, `test_*`, `filter_*`, `dgp_*`, `io_*`), while cross-model post-estimation analysis uses pure multiple-dispatch generics (`irf`, `fevd`, `historical_decomposition`, `forecast`, `nowcast`, `report`, `plot_result`).

```@docs
MacroEconometricModels.MacroEconometricModels
```

## Eleven-Pillar Reference Index

| Pillar | Source Directory | Scope | Narrative Manual |
|---|---|---|---|
| [Core Infrastructure API](@ref api_core) | `src/core/` | Abstract types, `MacroModelError`, logging, `StatsAPI`, JLD2 v2 serialization, `ReproManifest` v2, information structures, license notices, `public` serialization hooks | [Serialization v2](@ref serialization_repro), [Diagnostics & Math](@ref diagnostics_math) |
| [Numerical & Math Kernels API](@ref api_math) | `src/math/` | Kalman filter/smoother, Powell Dogleg root-finder, `Optim` facade, quadrature, HAC/LRV covariance, RI linear algebra | [Diagnostics & Math](@ref diagnostics_math), [ARIMA & State-Space](@ref arima_statespace) |
| [Data & Simulation API](@ref api_data) | `src/data/` | `TimeSeriesData`, `PanelData`, `CrossSectionData`, `diagnose`/`fix`, FRED transforms, 13 bundled datasets, `dgp_*` & `true_*` simulators | [Data Containers](@ref data_containers), [Datasets & Transforms](@ref datasets_transforms), [Synthetic DGPs](@ref simulation_dgp) |
| [Univariate Time Series API](@ref api_timeseries) | `src/timeseries/` | Filters, `public` `X13`, spectral analysis, ARIMA/SARIMA/ARFIMA/state-space, ARCH/GARCH/SV/MGARCH, nonlinear TS, ARDL/NARDL/PMG/MIDAS/cointreg, forecast evaluation | [Filters & Seasonal](@ref filters_seasonal) – [Forecast Evaluation](@ref forecast_evaluation) |
| [Multivariate Time Series API](@ref api_multivariate) | `src/multivariate/` | VAR/QVAR/BVAR/TVP-VAR/MF-VAR, VECM/PVAR, SVARMA, economic & statistical SVAR identification, innovation accounting, Local Projections, Factors/FAVAR, Nowcasting | [VAR & BVAR](@ref var_bvar) – [Mixed-Frequency Nowcasting](@ref nowcasting) |
| [Regression, Panel & Causal API](@ref api_regression) | `src/regression/` | OLS/IV/Quantile/SUR/3SLS, penalized & robust regression, discrete/LDV/count/RI logit, panel estimators, DiD/LP-DiD/RDD, GMM/SMM, nonparametrics | [Linear, IV & Systems](@ref linear_iv_systems) – [Nonparametrics](@ref nonparametric) |
| [Hypothesis Testing API](@ref api_teststat) | `src/teststat/` | Verb-first `test_<name>` suite: unit roots, bubbles, cointegration, structural breaks, panel tests, specification & residual diagnostics | [Unit Root Tests](@ref unit_root) – [Specification Diagnostics](@ref specification_diagnostics) |
| [Structural Macro Models API](@ref api_structural) | `src/structural/` | `@block`/`@model`/`@agent`/`Economy` DSL & `TapeKernel`, perturbation/global/constrained/HA/OLG/CT solvers, `@observe`/`@priors`/`EstimationProblem`, ABCD, RI, policy counterfactuals, `Presets` | [Macro DSL & Economy IR](@ref dsl_overview) – [Extending Blocks](@ref extending_blocks) |
| [Input-Output Analysis API](@ref api_io) | `src/io/` | `IOData`, Leontief/Ghosh, multipliers, linkages, SDA, extraction, RAS/GRAS, footprints, MRIO trade accounting, Baqaee–Farhi networks, MRIO loaders | [Classical & Environmental IO](@ref io_classical_env) – [Official IO Data](@ref io_data) |
| [Reporting & Tables API](@ref api_reporting) | `src/reporting/` | Symmetric `report`, universal `Tables.jl` sources, `long_table`, `write_csv`, `coef_table`, `point_estimate`/`uncertainty_bounds`, `refs` | [Reporting, Tables & Citations](@ref reporting_tables), [How to Cite](@ref citation) |
| [Visualization & Plotting API](@ref api_plotting) | `src/plotting/` | `plot_result`, `PlotOutput`, native SVG (`render_svg`), PNG (`render_png`), PDF (`render_pdf`), `save_plot`, `display_plot` | [Visualization & PX Export](@ref visualization) |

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
