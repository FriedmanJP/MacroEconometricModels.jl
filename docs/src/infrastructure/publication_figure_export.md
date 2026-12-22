# [Publication Figure Export](@id publication_figure_export)

Static vector and high-resolution raster export converts any `PlotOutput` (or batch of figures) into publication-ready `.svg`, `.png`, `.pdf`, or offline `.html` files using a pure-Julia Scene IR (`PX`) with zero browser, Cairo, Pango, X11, or host font-configuration dependencies [tufte2001](@cite). This page documents extension-dispatched file writing (`save_plot`), direct byte and XML renderers (`render_svg`, `render_png`, `render_pdf`), batch vertical figure composition, light and dark themes, and `MIME` vector/raster display.

```@setup inf_export
using MacroEconometricModels, DataFrames, LinearAlgebra, Random
rng = Xoshiro(202617)

# Empirical US monetary VAR(2) + IRF and US BEA 15-sector 2022 IO Leontief model
mp = dropna(load_example(:mp_shocks)[:, ["ygap", "infl", "ffr"]])
var_m = estimate_var(mp, 2)
irf_res = irf(var_m, 10; ci_method=:bootstrap, n_boot=40, seed=2026)
p_irf = plot_result(irf_res; var="infl", shock="ffr")

io_data = load_example(:bea_io)
leontief_m = leontief(io_data)
p_io = plot_result(leontief_m)
```

## Syntax

```julia
# Extension-dispatched export (.html/.htm, .svg, .png, .pdf)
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
```

## Quick Start

Render light and dark standalone SVG 1.1 documents directly in memory and verify that emitted XML contains zero `<script>` tags or unresolved CSS variables:

```@example inf_export
svg_light = render_svg(p_irf; theme=:default)
svg_dark  = render_svg(p_irf; theme=:dark)
DataFrame(Variant = ["Light (:default)", "Dark (:dark)"],
          Bytes = [ncodeunits(svg_light), ncodeunits(svg_dark)],
          XML_Header = [startswith(svg_light, "<?xml version=\"1.0\""),
                        startswith(svg_dark, "<?xml version=\"1.0\"")],
          Pure_SVG = [!occursin("<script", svg_light) && !occursin("var(--mem-", svg_light),
                      !occursin("<script", svg_dark) && !occursin("var(--mem-", svg_dark)])
```

Export one figure to all four supported formats (`.html`, `.svg`, `.png`, `.pdf`) via extension dispatch in `save_plot` and verify every file signature:

```@example inf_export
mktempdir() do d
    f_html = save_plot(p_irf, joinpath(d, "irf.html"))
    f_svg  = save_plot(p_irf, joinpath(d, "irf.svg"); theme=:default)
    f_png  = save_plot(p_irf, joinpath(d, "irf.png"); dpi=150)
    f_pdf  = save_plot(p_irf, joinpath(d, "irf.pdf"))
    png_sig = read(f_png)[1:8] == UInt8[0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]
    pdf_sig = startswith(String(read(f_pdf)[1:7]), "%PDF-1.")
    DataFrame(Format = [".html", ".svg", ".png (150 DPI)", ".pdf"],
              Bytes = [filesize(f_html), filesize(f_svg), filesize(f_png), filesize(f_pdf)],
              Signature_Valid = [startswith(read(f_html, String), "<!DOCTYPE html>"),
                                 startswith(read(f_svg, String), "<?xml version=\"1.0\""),
                                 png_sig, pdf_sig])
end
```

Compose two heterogeneous figures (`p_irf` and `p_io`) vertically into one combined static SVG document:

```@example inf_export
svg_batch = render_svg((p_irf, p_io); width=840, theme=:default)
DataFrame(Batch_Document = ["(p_irf, p_io) combined SVG"],
          Bytes = [ncodeunits(svg_batch)],
          Contains_Both_Titles = [occursin("Impulse Response", svg_batch) &&
                                  occursin("Leontief", svg_batch)])
```

## Model Specification

Static export transforms the typed pure-Julia Scene IR (`PlotOutput.spec`) into SVG 1.1 vector geometry using exact affine axis scales and precomputed DejaVu Sans Unicode advance-width tables. PNG rasterization computes the exact zoom factor relative to the 96-DPI CSS pixel baseline and embeds an RFC 2083 `pHYs` physical-resolution chunk with an IEEE 802.3 CRC-32 checksum immediately after `IHDR` [tufte2001](@cite):

```math
z = \frac{\mathrm{dpi}}{96}, \qquad \mathrm{ppm} = \left\lfloor \frac{\mathrm{dpi}}{0.0254} + \frac{1}{2} \right\rfloor, \qquad W_{\text{px}} = \operatorname{round}(z \cdot W_{\text{svg}})
```

where:
- ``\mathrm{dpi} \in [10, 2400]`` is the requested physical raster resolution (default `300`),
- ``z`` is the zoom scale passed to the bundled `resvg_jll` binary,
- ``\mathrm{ppm}`` is the integer pixels-per-meter density written into both axes of the PNG `pHYs` chunk so journal typesetting systems preserve exact physical dimensions,
- ``W_{\text{svg}}`` is the logical SVG width in pixels (`680`, `920`, or `1140` automatically for 1-, 2-, or 3+-column grids when `width = 0`).

## Empirical Usage

### Visual Theme and Framing Overrides

`render_svg`, `render_png`, `render_pdf`, and `save_plot` let manuscripts override color surface (`theme`), axis spine framing (`frame`), uncertainty ribbon geometry (`ci_style`), and explicit canvas width without recomputing or replotting the econometric model:

```@example inf_export
svg_custom = render_svg(p_irf; theme=:dark, frame=:open, ci_style=:dashed, width=640)
DataFrame(Setting = ["Dark canvas (#0f1419)", "Explicit width=640", "Resolved hex tokens"],
          Verified = [occursin("#0f1419", svg_custom),
                      occursin("width=\"640\"", svg_custom),
                      !occursin("var(--mem-", svg_custom)])
```

Matrix heatmaps preserve exact sequential or diverging color scales and gradient legends across light and dark static SVG exports [miller_blair_2009](@cite):

![Leontief inverse technical-structure heatmap](../assets/plots/leontief_heatmap.svg)
![Leontief inverse technical-structure heatmap (dark)](../assets/plots/leontief_heatmap_dark.svg)

### Batch Multi-Figure Export Across Formats

Both `save_plot` and `render_svg` / `render_png` / `render_pdf` accept `AbstractVector{PlotOutput}` or `Tuple{Vararg{PlotOutput}}`, stacking figures vertically with subtle horizontal dividers and automatic per-figure `<defs>` ID prefixing (`f1_`, `f2_`, …) so clip paths and gradient legends never collide:

```@example inf_export
mktempdir() do d
    batch_pdf = save_plot([p_irf, p_io], joinpath(d, "appendix_exhibits.pdf"); width=880)
    batch_html = save_plot((p_irf, p_io), joinpath(d, "appendix_exhibits.html");
                           title="Monetary and Input-Output Exhibits")
    DataFrame(Bundle = ["appendix_exhibits.pdf", "appendix_exhibits.html"],
              Bytes = [filesize(batch_pdf), filesize(batch_html)],
              Valid = [startswith(String(read(batch_pdf)[1:7]), "%PDF-1."),
                       startswith(read(batch_html, String), "<!DOCTYPE html>")])
end
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `dpi` | `Real` | `300` | Physical PNG raster resolution in `[10, 2400]` for `render_png` and `.png` export. |
| `width` | `Int` | `0` | Logical SVG width in pixels (`0` chooses `680`, `920`, or `1140` for 1, 2, or 3+ grid columns). |
| `height` | `Int` | `0` | Optional target logical SVG height (`0` computes exact snug layout height automatically). |
| `theme` | `Symbol` | `:default` | Static export color surface: `:default` (`#FFFFFF` paper sheet) or `:dark` (`#0f1419` / `#171d24`). |
| `frame` | `Symbol` | `:auto` | Axis spine framing override: `:auto` (profile-driven), `:open` (L-spine), or `:box` (closed four-spine). |
| `ci_style` | `Symbol` | `:auto` | Uncertainty band style override: `:auto`, `:band_dashed`, `:band`, `:dashed`, or `:whisker`. |
| `background` | `Union{String,Nothing}` | `nothing` | Optional CSS background color override forwarded to `resvg_jll` in `render_png`. |
| `title` | `String` | `"MacroEconometricModels Plots"` | Document title for batch `.html` export via `save_plot(plots, path)`. |

## Stored Results

| Function / MIME | Return Type / Payload | Behavior |
|---|---|---|
| `save_plot(p, path; ...)` | `String` | Writes `.html`/`.htm`, `.svg`, `.png`, or `.pdf` and returns `String(path)` |
| `render_svg(p; ...)` | `String` | Standalone UTF-8 SVG 1.1 XML document (also backs `MIME"image/svg+xml"`) |
| `render_png(p; ...)` | `Vector{UInt8}` | PNG byte stream with injected RFC 2083 `pHYs` DPI chunk (also backs `MIME"image/png"`) |
| `render_pdf(p; ...)` | `Vector{UInt8}` | Standalone vector PDF byte stream (also backs `MIME"application/pdf"`) |

## Methodology

### Deterministic Typography and Relocatable Offline Binaries

Pure-Julia SVG composition computes text wrapping, axis label margins, and external bottom legends using precomputed DejaVu Sans and DejaVu Sans Bold Unicode advance-width tables (`src/plotting/engine/font_metrics.jl`), ensuring byte-consistent layout across macOS, Linux, and Windows. When every panel in a grid shares an identical legend, the composer deduplicates it into one centered figure-level bottom legend; otherwise each panel renders its own width-wrapped legend below its axis.

`render_png` pipes the pure-Julia SVG stream directly to bundled `resvg_jll` with `--skip-system-fonts --use-fonts-dir` pointed at the package's vendored DejaVu Sans `.ttf` fonts, then injects the `pHYs` chunk after `IHDR`. `render_pdf` converts the identical SVG stream via bundled `svg2pdf_jll` with `XDG_DATA_HOME` directed to the vendored font assets. Both binaries plus fonts stay self-contained and offline with zero host font-config assumptions.

### Error Diagnostics

- `save_plot` throws `ArgumentError` on unrecognized file extensions outside `.html`, `.htm`, `.svg`, `.png`, and `.pdf`.
- `render_png` throws `ArgumentError` if `dpi` lies outside `[10, 2400]`.
- `render_svg` (and downstream `render_png`/`render_pdf`) throws `ArgumentError` if `width < 0`, `height < 0`, `theme`/`frame`/`ci_style` is invalid, a batch `plots` collection is empty, or a manually constructed `PlotOutput` lacks a structured Scene IR (`spec === nothing`).

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Unified Result Plotting](@ref interactive_plotting), [Formatted Estimation Tables](@ref estimation_reporting), [Leontief Demand-Driven Analysis](@ref leontief_demand), [Graphics Engine API](@ref api_plotting).
