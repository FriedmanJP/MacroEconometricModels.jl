# [Pure-Julia Visualization & Plot Export](@id visualization)

Publication-grade statistical graphics are produced through a single generic entry point, `plot_result`, backed by a dual-target architecture combining self-contained offline interactive D3.js HTML with a pure-Julia typed scene representation (`PX`) for static vector and raster export. This page documents `plot_result`, `PlotOutput`, multi-format export (`save_plot`, `render_svg`, `render_png`, `render_pdf`), interactive browser display (`display_plot`), batch multi-figure composition, light and dark academic palettes, and offline headless rendering via `resvg_jll` and `svg2pdf_jll` with zero headless browser or host font-config dependencies.

```@setup viz_px
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(2026)

# 2-variable VAR(1) + analytical IRF for plotting demonstrations
T_obs = 80
A_mat = [0.55 0.12; -0.08 0.45]
Y_sim = zeros(T_obs, 2)
for t in 2:T_obs
    Y_sim[t, :] = A_mat * Y_sim[t - 1, :] .+ 0.5 .* randn(rng, 2)
end
var_m = estimate_var(Y_sim, 1; varnames=["output", "inflation"])
irf_res = irf(var_m, 10; ci_method=:none)

# Synthetic OLS model for 4-panel cross-section diagnostics
n_reg = 80
X_reg = hcat(ones(n_reg), randn(rng, n_reg, 2))
y_reg = X_reg * [1.0, 0.7, -0.4] .+ 0.5 .* randn(rng, n_reg)
reg_m = estimate_reg(y_reg, X_reg; varnames=["const", "x1", "x2"])

# Balanced 3-sector Input-Output table for Leontief heatmap
Z_io = [15.0 20.0 10.0; 10.0 30.0 15.0; 5.0 10.0 25.0]
Y_io = reshape([55.0, 45.0, 60.0], 3, 1)
va_io = reshape([70.0, 40.0, 50.0], 1, 3)
io_data = IOData(Z_io, Y_io, va_io; sectors=["Agri", "Mfg", "Serv"], fd_cats=["Final"], va_cats=["VA"])
leontief_m = leontief(io_data)
```

## Syntax

```julia
# Unified plotting entry point (dispatches across all model, result, and data types)
p = plot_result(result; var=nothing, shock=nothing, vars=nothing,
                view=:default, share_y=:row, ncols=0, title="", save_path=nothing)

# Extension-dispatched file export (.html/.htm, .svg, .png, .pdf)
save_plot(p::PlotOutput, path::AbstractString;
          dpi=300, width=0, height=0, theme=:default,
          frame=:auto, ci_style=:auto, background=nothing) -> String
save_plot(plots::Union{AbstractVector{PlotOutput},Tuple{Vararg{PlotOutput}}},
          path::AbstractString;
          title="MacroEconometricModels Plots", dpi=300, width=0, height=0,
          theme=:default, frame=:auto, ci_style=:auto, background=nothing) -> String

# Direct programmatic pure-Julia static renderers
svg_xml   = render_svg(p; width=0, height=0, theme=:default, frame=:auto, ci_style=:auto)
png_bytes = render_png(p; dpi=300, width=0, height=0, theme=:default,
                       frame=:auto, ci_style=:auto, background=nothing)
pdf_bytes = render_pdf(p; width=0, height=0, theme=:default, frame=:auto, ci_style=:auto)

# Interactive system-browser display (single figure or stacked multi-figure page)
display_plot(p::PlotOutput) -> String
display_plot(plots::Union{AbstractVector{PlotOutput},Tuple{Vararg{PlotOutput}}}; kwargs...) -> String
```

## Quick Start

Generate a `PlotOutput` from an impulse response, inspect both light and dark pure-Julia SVG renders, and verify that emitted SVG contains zero unresolved CSS variables or embedded scripts:

```@example viz_px
p_irf = plot_result(irf_res; var="output", shock="inflation")
svg_light = render_svg(p_irf; theme=:default)
svg_dark  = render_svg(p_irf; theme=:dark)
(html_bytes = ncodeunits(p_irf.html),
 svg_light_bytes = ncodeunits(svg_light),
 svg_dark_bytes = ncodeunits(svg_dark),
 pure_svg = !occursin("<script", svg_light) && !occursin("var(--mem-", svg_light))
```

Export one figure to all four supported output formats (`.html`, `.svg`, `.png`, `.pdf`) via extension dispatch in `save_plot`, verifying binary headers cleanly inside a temporary directory:

```@example viz_px
mktempdir() do d
    p_html = save_plot(p_irf, joinpath(d, "irf.html"))
    p_svg  = save_plot(p_irf, joinpath(d, "irf.svg"); theme=:default)
    p_png  = save_plot(p_irf, joinpath(d, "irf.png"); dpi=150)
    p_pdf  = save_plot(p_irf, joinpath(d, "irf.pdf"))
    png_hdr = read(p_png)[1:8]
    pdf_hdr = String(read(p_pdf)[1:7])
    (html_ok = startswith(read(p_html, String), "<!DOCTYPE html>"),
     svg_ok  = startswith(read(p_svg, String), "<?xml version=\"1.0\""),
     png_ok  = png_hdr == UInt8[0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a],
     pdf_ok  = startswith(pdf_hdr, "%PDF-1."))
end
```

Compose multiple heterogeneous figures vertically into a single combined SVG document using tuple or vector overloads:

```@example viz_px
p_reg = plot_result(reg_m; view=:diagnostics)
p_io  = plot_result(leontief_m)
svg_batch = render_svg((p_irf, p_io); width=840, theme=:default)
(batch_bytes = ncodeunits(svg_batch),
 has_both_titles = occursin("Impulse Response", svg_batch) && occursin("Leontief", svg_batch))
```

## Specification & Usage

### Dual-Target Rendering Pipeline & Publication Profiles

Every `plot_result` call executes a single data-extraction pass and builds two synchronized outputs inside `PlotOutput`: (1) an offline HTML document (`html`) and embeddable notebook fragment (`fragment`) powered by a vendored copy of D3.js v7 (zero CDN fetches), and (2) an immutable pure-Julia Scene IR (`spec`) consumed by `render_svg`, `render_png`, and `render_pdf`. Static rendering maps data values onto logical SVG pixels via linear affine scales, computes PNG raster zoom relative to the 96-DPI CSS pixel baseline, and writes an RFC 2083 `pHYs` physical-resolution chunk [tufte2001](@cite):

```math
u(x) = u_0 + \frac{x - x_{\min}}{x_{\max} - x_{\min}} (u_1 - u_0), \qquad z = \frac{\mathrm{dpi}}{96}, \qquad \mathrm{ppm} = \left\lfloor \frac{\mathrm{dpi}}{0.0254} + \tfrac{1}{2} \right\rfloor
```

where:
- ``u(x)`` is the mapped SVG coordinate along an axis span ``[u_0, u_1]`` for data domain ``[x_{\min}, x_{\max}]``
- ``\mathrm{dpi} \in [10, 2400]`` is the requested physical raster resolution (default `300`)
- ``z`` is the zoom factor passed to `resvg_jll` to scale logical SVG dimensions to output pixels
- ``\mathrm{ppm}`` is the integer pixels-per-meter density written into both axes of the PNG `pHYs` chunk with an IEEE 802.3 CRC-32 checksum

Figures adapt chart form, framing, and reference marks automatically to the underlying econometric result:

| Econometric Family | Canonical Form | Framing & Axis Conventions |
|---|---|---|
| Impulse Responses (VAR, BVAR, LP, DSGE) | Line + dual-channel CI/credible ribbon + zero line | `:time_series` closed box; integer horizons starting at `0`; `"var ← shock"` titles |
| Forecast Error Variance Decomposition | Stacked area (`0–100%`) | `:time_series` closed box; integer horizons starting at `1`; percentage y-ticks |
| Historical Decomposition | Diverging stacked bars + actual/reconstructed overlay | 2-column layout; mandatory zero baseline; calendar dates when present |
| Event Studies (DiD, LP-DiD) | Point-and-whisker (`style=:ribbon` optional) | `:cross_section` open L-spine; vertical treatment line at `e = 0`; hollow reference marker |
| Forecasts (ARIMA, VAR, BVAR, LP, Volatility) | Observed history + shaded fan + central path | `:time_series` closed box; optional `history` / `n_history` prefix |
| Regression Diagnostics & Coefficients | 4-panel residual suite or horizontal dot-and-whisker | `:cross_section` open L-spine; 45-degree Q-Q line overlay; horizontal entity labels |
| Matrices (Leontief, Correlation, Z-Scores) | Heatmap with gradient color-scale legend | Sequential `Blues` for nonnegative entries; symmetric diverging `RdBu` for signed entries |

Time-series and dynamic macro exhibits default to a closed four-spine inner box with inward ticks, solid neutral zero baseline (`#1F2937`), and dual-channel confidence ribbons (`0.16` fill plus dashed perimeter stroke):

![Bayesian VAR impulse responses with credible fans](assets/plots/irf_bayesian.svg)
![Bayesian VAR impulse responses with credible fans (dark)](assets/plots/irf_bayesian_dark.svg)

Cross-sectional, regression, and diagnostic exhibits default to an open L-spine with outward ticks, direct reference overlays (such as the 45-degree Q-Q equality line), and compact multi-panel grids:

![OLS four-panel residual diagnostics](assets/plots/reg_ols_diagnostics.svg)
![OLS four-panel residual diagnostics (dark)](assets/plots/reg_ols_diagnostics_dark.svg)

Matrix exhibits match the palette geometry to data sign so nonnegative structures such as the Leontief inverse ``L = (I - A)^{-1}`` avoid spurious midpoints:

![Leontief inverse technical-structure heatmap](assets/plots/leontief_heatmap.svg)
![Leontief inverse technical-structure heatmap (dark)](assets/plots/leontief_heatmap_dark.svg)

### Selection, Themes, Palettes & Error Checking

Wherever a result carries named variables or shocks, `var`, `shock`, and `vars` accept either integer positions or `String` names, validating bounds and raising `ArgumentError` on unknown labels or out-of-range indices. Multi-view result types (such as `RegModel`, `NowcastResult`, `NowcastNews`, `HASteadyState`, and `ARIMAOrderSelection`) dispatch on `view::Symbol` and raise `ArgumentError` listing valid views when given an unrecognized token.

Color tokens are resolved independently per surface rather than mechanically inverted, ensuring WCAG AA (`>= 4.5:1`) legibility on both light and dark themes while reserving crimson strictly for alert thresholds and reference marks:

| Visual Role | Light (`theme=:default`) | Dark (`theme=:dark`) | Usage |
|---|---|---|---|
| Canvas / panel sheet | `#FFFFFF` / `#FFFFFF` | `#0f1419` / `#171d24` | Outer figure sheet and inner panel surface |
| Primary / title ink | `#1F2937` / `#111827` | `#d6d9de` / `#c3c7cc` | Axis labels, tick labels, figure and panel titles |
| Grid / zero baseline | `#E5E7EB` / `#1F2937` | `#262c34` / `#8a919b` | Subtle horizontal/vertical grid and `y = 0` reference |
| Alert / reference crimson | `#C0262D` | `#F26B6B` | CI thresholds, treatment markers, break lines (never an ordinary series) |
| Categorical series (16 slots) | `#1B4F8A`, `#D96B27`, `#1E7E68`, `#6B4C9A`, … | `#6BA8E5`, `#F4A261`, `#4FD1B5`, `#B79CED`, … | Entity-stable CVD-validated hues preserved across panels and filtered replots |

```@example viz_px
svg_open = render_svg(p_irf; theme=:dark, frame=:open, ci_style=:dashed, width=640)
saved_ret = mktempdir() do d
    p_sp = plot_result(irf_res; var=1, shock=1, save_path=joinpath(d, "sub.svg"))
    (returned_plot = p_sp isa PlotOutput, file_exists = isfile(joinpath(d, "sub.svg")))
end
bad_ext_err = try
    save_plot(p_irf, "unsupported.bmp")
    nothing
catch e
    typeof(e)
end
bad_view_err = try
    plot_result(reg_m; view=:nonexistent)
    nothing
catch e
    typeof(e)
end
(dark_bg = occursin("#0f1419", svg_open),
 width_640 = occursin("width=\"640\"", svg_open),
 save_path_check = saved_ret,
 bad_ext_err = bad_ext_err,
 bad_view_err = bad_view_err)
```

Passing `save_path` directly to `plot_result` writes the file via `save_plot` and still returns the `PlotOutput` object without opening a browser; `display_plot` writes a temporary standalone HTML document and opens it in the system browser.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `var` | `Union{Int,String,AbstractVector,Nothing}` | `nothing` | Select response variable(s) by 1-based index or name (`nothing` plots all) |
| `shock` | `Union{Int,String,AbstractVector,Nothing}` | `nothing` | Select shock(s) by 1-based index or name (`nothing` plots all) |
| `vars` | `Union{AbstractVector,Nothing}` | `nothing` | Subset columns on data containers and transition paths (`nothing` plots all) |
| `view` | `Symbol` | type-specific | Select a named exhibit on multi-view results (for example `:diagnostics`, `:lorenz`, `:policy`, `:heatmap`) |
| `share_y` | `Symbol` | `:row` | Y-axis scaling across matrix grids (`:row`, `:col`, `:all`, or `:none`) |
| `ncols` | `Int` | `0` | Panel grid column count (`0` auto-selects by panel count and figure type) |
| `title` | `String` | `""` | Custom figure title (`""` generates a descriptive method and inference title) |
| `save_path` | `Union{AbstractString,Nothing}` | `nothing` | Optional file path written via `save_plot` while still returning `PlotOutput` |
| `dpi` | `Real` | `300` | Physical PNG raster resolution in `[10, 2400]` for `render_png` and `.png` export |
| `width` | `Int` | `0` | Logical SVG width in pixels (`0` chooses `680`, `920`, or `1140` for 1, 2, or 3+ columns) |
| `height` | `Int` | `0` | Optional target logical SVG height (`0` computes snug layout height automatically) |
| `theme` | `Symbol` | `:default` | Static export color surface: `:default` (`#FFFFFF` paper sheet) or `:dark` (`#0f1419` / `#171d24`) |
| `frame` | `Symbol` | `:auto` | Axis spine framing override: `:auto` (profile-driven), `:open` (L-spine), or `:box` (four-spine) |
| `ci_style` | `Symbol` | `:auto` | Uncertainty band style override: `:auto`, `:band_dashed`, `:band`, `:dashed`, or `:whisker` |
| `background` | `Union{String,Nothing}` | `nothing` | Optional raster background override forwarded to `resvg_jll` in `render_png` |

## Stored Results

| Type / MIME | Fields / Payload | Behavior & Accessors |
|---|---|---|
| `PlotOutput` | `html::String`, `fragment::String`, `spec::Union{Nothing,_AbstractFigureSpec}` | Complete offline HTML (`<!DOCTYPE html>`), embeddable DOM fragment, and pure-Julia Scene IR |
| `MIME"text/html"` | Emits `p.fragment` (or `p.html` if `fragment` is empty) | Inline interactive rendering in Jupyter, Pluto, and Quarto with per-container CSS scoping (`--mem-panel-width`) and single-injection D3 guard |
| `MIME"image/svg+xml"` | Emits `render_svg(p)` | Standalone UTF-8 SVG 1.1 vector document |
| `MIME"image/png"` | Emits `render_png(p)` | 300-DPI PNG byte stream with RFC 2083 `pHYs` metadata |
| `MIME"application/pdf"` | Emits `render_pdf(p)` | Standalone vector PDF byte stream |
| Pure-Julia Scene IR (`spec`) | 12 immutable panel specifications (`_LinePanelSpec`, `_AreaPanelSpec`, `_BarPanelSpec`, `_VBarPanelSpec`, `_FanPanelSpec`, `_OccBinPanelSpec`, `_ScatterPanelSpec`, `_HeatmapPanelSpec`, `_HistogramPanelSpec`, `_BoxPanelSpec`, `_WhiskerPanelSpec`, `_CoefPanelSpec`) inside `_FigureSpec` | Guarantees strict visual parity between interactive D3 HTML and static SVG/PNG/PDF exports |

## Methods & Formulas

### Pure-Julia SVG Composition & Typography

Static SVG composition computes line wrapping, axis label margins, and external bottom legends using precomputed DejaVu Sans and DejaVu Sans Bold Unicode advance-width tables (`src/plotting/engine/font_metrics.jl`), eliminating host font-metric drift across macOS, Linux, and Windows. When every panel in a multi-panel grid shares an identical legend, the composer deduplicates it into one centered figure-level legend below the grid; otherwise each panel places its own width-wrapped legend below its axis.

Non-finite values (`NaN`, `Inf`, `missing`) serialize to JSON `null` in interactive charts and split SVG `<path>` polylines cleanly into disjoint segments rather than emitting invalid coordinates. All user-supplied strings pass through sink-specific escapers (HTML text, JSON/JS string literals neutralizing `</script>` via `\u003c`, and XML 1.0 entity escaping). Emitted SVG resolves every CSS custom property (`var(--mem-*)`) into concrete hex tokens before writing.

### Offline Raster & PDF Export Architecture

`render_png` pipes the pure-Julia SVG string directly to the bundled `resvg_jll` binary with `--skip-system-fonts --use-fonts-dir` pointed at the package's vendored DejaVu Sans `.ttf` assets, then injects an RFC 2083 `pHYs` chunk immediately after `IHDR`. `render_pdf` converts the identical SVG stream via `svg2pdf_jll` with `XDG_DATA_HOME` pointed at the vendored font directory. Together, both binaries and bundled fonts require less than 15 MB with zero Cairo, Pango, X11, or browser dependencies.

### Input & Asset Validation

Plotting and export entry points reject malformed requests with `ArgumentError`:
- Unrecognized `save_plot` file extensions (valid: `.html`, `.htm`, `.svg`, `.png`, `.pdf`).
- Out-of-range `dpi` outside `[10, 2400]`, negative `width`/`height`, or invalid `theme`, `frame`, or `ci_style` tokens.
- Empty `PlotOutput` collections in batch `render_svg` / `save_plot`, or `PlotOutput` values lacking a structured `spec`.
- Invalid `var`/`shock`/`vars` names or out-of-bounds indices, unknown `view` symbols, or misaligned auxiliary vectors (such as an `original` series shorter than a filtered trend plus offset).

## References

- [lutkepohl2005](@cite)
- [miller_blair_2009](@cite)
- [tufte2001](@cite)

**See also:** [Reporting, Tables & Bibliographic Output](@ref reporting_tables), [Innovation Accounting](@ref innovation_accounting), [Linear, IV & System Regression](@ref linear_iv_systems), [Classical & Environmental Input-Output](@ref io_classical_env), [API Reference](@ref api_page).
