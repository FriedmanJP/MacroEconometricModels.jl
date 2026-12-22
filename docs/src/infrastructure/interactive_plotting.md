# [Unified Result Plotting](@id interactive_plotting)

Publication-grade statistical graphics across every econometric model, test, filter, and data container in **MacroEconometricModels.jl** enter through one generic verb, `plot_result`, backed by offline vendored D3.js v7 HTML and an immutable pure-Julia Scene IR (`PX`) [tufte2001](@cite). This page documents `plot_result`, `PlotOutput`, interactive browser display (`display_plot`), variable and shock selection, multi-view dispatch, domain-adaptive visual profiles, and CVD-validated light and dark palettes.

```@setup inf_plot
using MacroEconometricModels, DataFrames, LinearAlgebra, Random, Statistics
rng = Xoshiro(202616)

# Empirical US monetary VAR(2) + IRF for dynamic plotting
mp = dropna(load_example(:mp_shocks)[:, ["ygap", "infl", "ffr"]])
var_m = estimate_var(mp, 2)
irf_res = irf(var_m, 10; ci_method=:bootstrap, n_boot=40, seed=2026)

# Empirical Grunfeld corporate investment OLS model for 4-panel diagnostics
grun = load_example(:grunfeld)
grun_cs = CrossSectionData(to_matrix(grun); varnames=grun.varnames)
reg_m = estimate_reg(grun_cs, :invest, [:value, :capital]; cov_type=:hc3)

# US BEA 15-sector 2022 Input-Output accounts for Leontief heatmap
io_data = load_example(:bea_io)
leontief_m = leontief(io_data)
```

## Syntax

```julia
# Unified plotting entry point across models, results, and data containers
p = plot_result(result; var=nothing, shock=nothing, vars=nothing,
                share_y=:row, ncols=0, title="", save_path=nothing)

# Multi-view dispatch on models supporting named exhibits (e.g., RegModel, NowcastResult)
p = plot_result(reg_m; view=:diagnostics, ncols=0, title="", save_path=nothing)

# Interactive system-browser display (single figure or stacked batch page)
display_plot(p::PlotOutput) -> String
display_plot(plots::Union{AbstractVector{PlotOutput},Tuple{Vararg{PlotOutput}}};
             title="MacroEconometricModels Plots") -> String
```

## Quick Start

Estimate and summarize the US monetary VAR(2) impulse response before constructing its interactive `PlotOutput`:

```@example inf_plot
report(irf_res)
```

Generate a single-slice `PlotOutput` selecting variable `"infl"` and shock `"ffr"` by string name, verifying offline HTML, embeddable notebook fragment, and Scene IR attachment:

```@example inf_plot
p_irf = plot_result(irf_res; var="infl", shock="ffr")
DataFrame(Artifact = ["Standalone HTML (html)", "Notebook fragment (fragment)", "Scene IR attached"],
          Metric = ["$(ncodeunits(p_irf.html)) bytes",
                    "$(ncodeunits(p_irf.fragment)) bytes",
                    string(p_irf.spec !== nothing)],
          Offline_Clean = [startswith(p_irf.html, "<!DOCTYPE html>"),
                           !occursin("<!DOCTYPE html>", p_irf.fragment),
                           !occursin("cdn.", p_irf.html)])
```

Render a four-panel OLS diagnostic exhibit on the Grunfeld investment regression via `view = :diagnostics`:

```@example inf_plot
p_reg = plot_result(reg_m; view=:diagnostics)
DataFrame(View = [":diagnostics (4-panel OLS suite)"],
          HTML_Bytes = [ncodeunits(p_reg.html)],
          Has_Scene_IR = [p_reg.spec !== nothing])
```

## Model Specification

Each `plot_result` dispatch executes one data-extraction pass over the econometric result and materializes two synchronized representations inside `PlotOutput`: an interactive HTML document (and notebook fragment) powered by a vendored copy of D3.js v7 with zero external CDN requests, and a typed Scene IR (`_FigureSpec` holding concrete `<: _AbstractPanelSpec` panels) used identically by static SVG/PNG/PDF exporters [tufte2001](@cite). Coordinate geometry follows a single affine scale mapping shared between interactive D3 panels and pure-Julia SVG renderers:

```math
u(x) = u_0 + \frac{x - x_{\min}}{x_{\max} - x_{\min}}(u_1 - u_0), \qquad v(y) = v_1 - \frac{y - y_{\min}}{y_{\max} - y_{\min}}(v_1 - v_0)
```

where:
- ``u(x) \in [u_0, u_1]`` maps horizontal domain values (horizons, calendar dates, lags, or quantiles) to logical panel pixel coordinates,
- ``v(y) \in [v_0, v_1]`` maps vertical response values to inverted screen coordinates (top origin),
- non-finite observations (`NaN`, `Inf`, `missing`) serialize to JSON `null` so polylines break cleanly at missing gaps without invalid coordinates.

## Empirical Usage

### Domain-Adaptive Chart Forms and Profiles

`plot_result` matches visual geometry, axis framing, and reference marks automatically to the statistical structure of the result [lutkepohl2005](@cite):

| Econometric Family | Canonical Chart Form | Framing and Axis Conventions |
|---|---|---|
| Impulse Responses (VAR, BVAR, LP, DSGE) | Line, dual-channel CI/credible ribbon, zero line | `:time_series` closed four-spine box; integer horizons starting at `0`; `"var ← shock"` panel titles |
| Forecast Error Variance Decomposition | Stacked area (`0–100%`) | `:time_series` closed box; integer horizons starting at `1`; percentage y-ticks |
| Historical Decomposition | Diverging stacked bars plus actual overlay | Two-column grid; mandatory zero baseline; calendar dates when available |
| Event Studies (DiD, LP-DiD) | Point-and-whisker (`style=:ribbon` optional) | `:cross_section` open L-spine; vertical treatment line at `e = 0`; hollow reference marker |
| Forecasts (ARIMA, VAR, BVAR, LP, Volatility) | Observed history, shaded fan, central path | `:time_series` closed box; optional `history` and `n_history` context |
| Regression Diagnostics and Coefficients | Four-panel residual suite or horizontal dot-and-whisker | `:cross_section` open L-spine; 45-degree Q-Q equality overlay; horizontal category labels |
| Matrices (Leontief, Correlation, Z-Scores) | Heatmap with gradient color-scale legend | Sequential `Blues` for nonnegative entries; symmetric diverging `RdBu` for signed entries |

Dynamic macro exhibits default to a closed four-spine box with inward ticks, solid neutral zero baseline (`#1F2937`), and dual-channel confidence ribbons (`0.16` fill plus dashed perimeter stroke):

![Bayesian VAR impulse responses with credible fans](../assets/plots/irf_bayesian.svg)
![Bayesian VAR impulse responses with credible fans (dark)](../assets/plots/irf_bayesian_dark.svg)

Cross-sectional and regression diagnostic exhibits default to an open L-spine with outward ticks and direct reference overlays:

![OLS four-panel residual diagnostics](../assets/plots/reg_ols_diagnostics.svg)
![OLS four-panel residual diagnostics (dark)](../assets/plots/reg_ols_diagnostics_dark.svg)

### Variable Selection and Multi-View Dispatch

Wherever a result stores variable or shock names, `var`, `shock`, and `vars` accept both 1-based integer indices and `String` labels, bounds-checking inputs with clear `ArgumentError` messages. Passing `save_path` writes the file via `save_plot` while still returning `PlotOutput` without launching a browser:

```@example inf_plot
mktempdir() do d
    out_html = joinpath(d, "irf_slice.html")
    p_slice = plot_result(irf_res; var=1, shock=3, title="Output Gap Response to Policy Rate",
                          save_path=out_html)
    p_mat = plot_result(leontief_m)
    DataFrame(Figure = ["IRF slice (save_path)", "Leontief heatmap"],
              Returned_PlotOutput = [p_slice isa PlotOutput, p_mat isa PlotOutput],
              File_Written = [isfile(out_html), true],
              HTML_Bytes = [ncodeunits(p_slice.html), ncodeunits(p_mat.html)])
end
```

### Color-Vision-Deficiency Validated Palettes

Light (`theme = :default`) and dark (`theme = :dark`) surfaces resolve independent semantic tokens satisfying WCAG 2.1 AA contrast (`>= 4.5:1`), reserving crimson strictly for alert thresholds and reference marks so it never collides with ordinary data series:

| Visual Role | Light Surface (`:default`) | Dark Surface (`:dark`) | Usage |
|---|---|---|---|
| Canvas / panel sheet | `#FFFFFF` / `#FFFFFF` | `#0f1419` / `#171d24` | Outer sheet and inner plot area |
| Primary / title ink | `#1F2937` / `#111827` | `#d6d9de` / `#c3c7cc` | Axis labels, ticks, titles |
| Grid / zero baseline | `#E5E7EB` / `#1F2937` | `#262c34` / `#8a919b` | Subtle gridlines and `y = 0` reference |
| Alert crimson | `#C0262D` | `#F26B6B` | CI bounds, treatment markers, break lines |
| Categorical series | `#1B4F8A`, `#D96B27`, `#1E7E68`, `#6B4C9A`, … | `#6BA8E5`, `#F4A261`, `#4FD1B5`, `#B79CED`, … | Entity-stable CVD-safe hues preserved across filtered replots |

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `var` | `Union{Int,String,AbstractVector,Nothing}` | `nothing` | Select response variable(s) by 1-based index or label (`nothing` plots all). |
| `shock` | `Union{Int,String,AbstractVector,Nothing}` | `nothing` | Select shock(s) by 1-based index or label (`nothing` plots all). |
| `vars` | `Union{AbstractVector,Nothing}` | `nothing` | Subset variable columns on data containers and transition paths (`nothing` plots all). |
| `view` | `Symbol` | type-specific | Select a named exhibit on multi-view results (for example `:diagnostics`, `:heatmap`, `:lorenz`, `:policy`). |
| `share_y` | `Symbol` | `:row` | Y-axis scaling across matrix IRF/multi-panel grids (`:row`, `:col`, `:all`, or `:none`). |
| `ncols` | `Int` | `0` | Panel grid column count (`0` auto-selects from panel count and figure type). |
| `title` | `String` | `""` | Custom figure title (`""` generates a descriptive method and inference title). |
| `save_path` | `Union{AbstractString,Nothing}` | `nothing` | Optional output file path written via `save_plot` while still returning `PlotOutput`. |

## Stored Results

| Type / MIME | Fields / Behavior | Interface |
|---|---|---|
| `PlotOutput` | `html::String`, `fragment::String`, `spec::Union{Nothing,_AbstractFigureSpec}` | Standalone offline HTML, embeddable notebook fragment, and typed pure-Julia Scene IR |
| `MIME"text/html"` | Emits `p.fragment` (falling back to `p.html` if empty) | Embed-safe inline interactive rendering in Jupyter, Pluto, and Quarto via per-container `--mem-panel-width` CSS scoping and single-injection D3 guard |

## Methodology

### Embed-Safe Scoping and Sink-Specific Escaping

Every panel script runs inside an isolated JavaScript IIFE (`(function() { ... })();`), while shared tooltip and formatting helpers attach once under `window.__mem_core` and resolve tooltip DOM nodes relative to each figure container so multiple `PlotOutput`s render cleanly on one notebook page without global identifier collisions. User-controlled strings (variable names, shock labels, titles) pass through sink-specific escapers: HTML text escaping (`&`, `<`, `>`, `"`), strict JSON literal serialization neutralizing `</script>` sequences via `\u003c`, and XML entity escaping in SVG export.

### Error Diagnostics

- Passing an out-of-bounds integer index or unknown `String` name in `var`, `shock`, or `vars` throws `ArgumentError` listing valid labels.
- Passing an unrecognized `view` token to a multi-view `plot_result` method throws `ArgumentError` listing all supported views for that result type.
- Passing a misaligned auxiliary vector (such as an `original` series shorter than a filtered trend plus offset) throws `ArgumentError` naming the expected length.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Publication Figure Export](@ref publication_figure_export), [Formatted Estimation Tables](@ref estimation_reporting), [Impulse Response Analysis](@ref impulse_responses), [Leontief Demand-Driven Analysis](@ref leontief_demand), [Graphics Engine API](@ref api_plotting).
