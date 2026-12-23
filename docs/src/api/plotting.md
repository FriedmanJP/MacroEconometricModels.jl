# [Graphics Engine API](@id api_plotting)

Unified `plot_result` dispatch emitting self-contained interactive HTML and pure-Julia static SVG (`render_svg`), PNG (`render_png`), and PDF (`render_pdf`) via extension-aware `save_plot` and `display_plot`. See [Unified Result Plotting](@ref interactive_plotting) and [Publication Figure Export](@ref publication_figure_export) for examples and theme options.

## Exported Public API

```@autodocs
Modules = [MacroEconometricModels]
Pages   = [
    "src/plotting/data/missing_imputation.jl",
    "src/plotting/engine/font_metrics.jl",
    "src/plotting/engine/helpers.jl",
    "src/plotting/engine/models_structural.jl",
    "src/plotting/engine/models_ts.jl",
    "src/plotting/engine/raster.jl",
    "src/plotting/engine/render_charts.jl",
    "src/plotting/engine/render_core.jl",
    "src/plotting/engine/scene.jl",
    "src/plotting/engine/svg_compose.jl",
    "src/plotting/engine/svg_core.jl",
    "src/plotting/engine/svg_panels_a.jl",
    "src/plotting/engine/svg_panels_b.jl",
    "src/plotting/engine/types.jl",
    "src/plotting/includes.jl",
    "src/plotting/multivariate/bayes.jl",
    "src/plotting/multivariate/bayesfan.jl",
    "src/plotting/multivariate/fevd.jl",
    "src/plotting/multivariate/hd.jl",
    "src/plotting/multivariate/irf.jl",
    "src/plotting/multivariate/mcmc.jl",
    "src/plotting/multivariate/nowcast.jl",
    "src/plotting/multivariate/pvar.jl",
    "src/plotting/multivariate/svar_setid.jl",
    "src/plotting/multivariate/svar_statid.jl",
    "src/plotting/regression/binscatter.jl",
    "src/plotting/regression/crosssection.jl",
    "src/plotting/regression/diagnostics.jl",
    "src/plotting/regression/did.jl",
    "src/plotting/regression/gmm.jl",
    "src/plotting/regression/io.jl",
    "src/plotting/regression/nonparametric.jl",
    "src/plotting/regression/panel.jl",
    "src/plotting/regression/panel_coef.jl",
    "src/plotting/regression/penalized.jl",
    "src/plotting/regression/reg.jl",
    "src/plotting/structural/counterfactual.jl",
    "src/plotting/structural/ct_olg.jl",
    "src/plotting/structural/dcegm.jl",
    "src/plotting/structural/dsge_extra.jl",
    "src/plotting/structural/ha_dynamics.jl",
    "src/plotting/structural/ri.jl",
    "src/plotting/timeseries/ardl.jl",
    "src/plotting/timeseries/arima.jl",
    "src/plotting/timeseries/fceval.jl",
    "src/plotting/timeseries/filters.jl",
    "src/plotting/timeseries/forecast.jl",
    "src/plotting/timeseries/mgarch.jl",
    "src/plotting/timeseries/midas.jl",
    "src/plotting/timeseries/nonlinear.jl",
    "src/plotting/timeseries/spectral.jl",
    "src/plotting/timeseries/teststat.jl",
    "src/plotting/timeseries/teststat_breaks.jl",
    "src/plotting/timeseries/timeseries.jl",
]
Order   = [:module, :constant, :type, :function, :macro]
Private = false
```

## Module-Public API

All public bindings in `src/plotting/` are exported into `MacroEconometricModels` and documented under **Exported Public API** above.
