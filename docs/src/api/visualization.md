# [Visualization API](@id api_visualization)

D3.js interactive plotting via the unified `plot_result` dispatch. See [Visualization](@ref plotting_page) for the dispatch catalog and worked examples, and [Utilities & Display API](@ref api_utilities) for the display-backend and table infrastructure.

---

## Plotting Types

```@docs
PlotOutput
```

---

## Core Plot Functions

MacroEconometricModels.jl provides `save_plot`, `display_plot`, `render_svg`, `render_png`, and `render_pdf` for exporting and viewing figures across self-contained HTML, vector SVG/PDF, and high-resolution PNG formats. Saving and displaying support both single figures and batched multi-plot vectors/tuples.

### Function Signatures and Overloads

| Function / Overload | Arguments | Description |
|---------------------|-----------|-------------|
| `save_plot(p, path; kwargs...)` | `p::PlotOutput`, `path::AbstractString` | Export a figure by extension: `.html`/`.htm` (interactive D3.js), `.svg` (pure-Julia SVG 1.1), `.png` (300 DPI default via `resvg_jll`), or `.pdf` (vector PDF via `svg2pdf_jll`). |
| `save_plot(plots, path; kwargs...)` | `plots::AbstractVector{PlotOutput}`, `path::AbstractString` | Combine multiple figures into one stacked `.html`, `.svg`, `.png`, or `.pdf` output. |
| `save_plot(plots, path; kwargs...)` | `plots::Tuple{Vararg{PlotOutput}}`, `path::AbstractString` | Convenience tuple overload forwarding to the vector method. |
| `render_svg(p; width=0, height=0, theme=:default, frame=:auto, ci_style=:auto)` | `p` (`PlotOutput` / vector / tuple) | Render a standalone UTF-8 SVG 1.1 XML string using bundled DejaVu Sans metrics. |
| `render_png(p; dpi=300, width=0, height=0, theme=:default, ...)` | `p` (`PlotOutput` / vector / tuple) | Rasterize SVG to PNG bytes with RFC 2083 `pHYs` physical DPI metadata (`10 <= dpi <= 2400`). |
| `render_pdf(p; width=0, height=0, theme=:default, frame=:auto, ci_style=:auto)` | `p` (`PlotOutput` / vector / tuple) | Convert SVG to standalone vector PDF bytes (`%PDF-1.7`). |
| `display_plot(p)` | `p::PlotOutput` | Save a single figure to a temporary HTML file and open it in the system default web browser. |
| `display_plot(plots; kwargs...)` | `plots::AbstractVector{PlotOutput}` | Combine multiple figures into a temporary HTML document and open it in the system default web browser. |
| `display_plot(plots; kwargs...)` | `plots::Tuple{Vararg{PlotOutput}}` | Convenience tuple overload forwarding to the vector method. |

Multi-plot HTML saving bundles the D3.js runtime and CSS stylesheet once at the top of the combined document, isolating panel layouts across figures via `--mem-panel-width`.

```@docs
save_plot
display_plot
render_svg
render_png
render_pdf
```

---

## Plot Dispatches

Every `plot_result` method, grouped by the source file that defines it. Each docstring lists the `view` keywords that method accepts.

### Innovation Accounting and Forecasting

```@autodocs
Modules = [MacroEconometricModels]
Pages   = ["plotting/irf.jl", "plotting/fevd.jl", "plotting/hd.jl", "plotting/forecast.jl", "plotting/fceval.jl", "plotting/nowcast.jl", "plotting/midas.jl"]
Order   = [:function]
Private = false
```

### Time Series and Univariate Models

```@autodocs
Modules = [MacroEconometricModels]
Pages   = ["plotting/timeseries.jl", "plotting/filters.jl", "plotting/arima.jl", "plotting/spectral.jl", "plotting/models.jl", "plotting/mgarch.jl", "plotting/nonlinear.jl", "plotting/nonparametric.jl", "plotting/diagnostics.jl", "plotting/ardl.jl"]
Order   = [:function]
Private = false
```

### Structural Identification

```@autodocs
Modules = [MacroEconometricModels]
Pages   = ["plotting/svar_setid.jl", "plotting/svar_statid.jl"]
Order   = [:function]
Private = false
```

### Cross-Section, Panel, and Causal Inference

```@autodocs
Modules = [MacroEconometricModels]
Pages   = ["plotting/reg.jl", "plotting/micro_coef.jl", "plotting/penalized.jl", "plotting/crosssection.jl", "plotting/panel.jl", "plotting/pvar.jl", "plotting/did.jl"]
Order   = [:function]
Private = false
```

### DSGE, Heterogeneous Agents, and Bayesian Diagnostics

```@autodocs
Modules = [MacroEconometricModels]
Pages   = ["plotting/dsge_extra.jl", "plotting/ha_dynamics.jl", "plotting/ct_olg.jl", "plotting/dcegm.jl", "plotting/bayes.jl", "plotting/bayesfan.jl", "plotting/mcmc.jl"]
Order   = [:function]
Private = false
```

### Hypothesis Tests, GMM, and Input-Output

```@autodocs
Modules = [MacroEconometricModels]
Pages   = ["plotting/teststat.jl", "plotting/teststat_breaks.jl", "plotting/gmm.jl", "plotting/io.jl"]
Order   = [:function]
Private = false
```

### Policy Counterfactuals

```@autodocs
Modules = [MacroEconometricModels]
Pages   = ["plotting/counterfactual.jl"]
Order   = [:function]
Private = false
```
