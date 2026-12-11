# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Core types and JSON/HTML-escaping utilities for self-contained plotting with
vendored (inline) D3.js.
"""

# =============================================================================
# Output Types
# =============================================================================

abstract type _AbstractPanelSpec end
abstract type _AbstractFigureSpec end

"""
    PlotOutput

Self-contained HTML visualization with **vendored (inline) D3.js** and typed scene
representation (`spec`) for static `.svg`, `.png`, and `.pdf` export.

# Fields
- `html::String`: complete standalone HTML document (used by `save_plot` /
  `display_plot`), starting with `<!DOCTYPE html>`.
- `fragment::String`: embeddable HTML fragment (no `<!DOCTYPE>`/`<html>`/`<head>`/
  `<body>`), emitted by `show(::MIME"text/html")` so multiple plots can be embedded
  in one notebook/Documenter page without nesting whole documents. Empty for
  directly-constructed outputs (falls back to `html` on show).
- `spec::Union{Nothing,_AbstractFigureSpec}`: structured pure-Julia scene
  specification backing `render_svg`, `render_png`, and `render_pdf`.

# Usage
```julia
p = plot_result(irf_result)
save_plot(p, "irf.html")       # interactive HTML
save_plot(p, "irf.svg")        # pure-Julia SVG 1.1
save_plot(p, "irf.png")        # 300 DPI PNG via resvg_jll
save_plot(p, "irf.pdf")        # vector PDF via svg2pdf_jll
display_plot(p)                # open in browser
```
"""
struct PlotOutput
    html::String
    fragment::String
    spec::Union{Nothing,_AbstractFigureSpec}
end

# Back-compatible single- and two-argument constructors: keeps existing PlotOutput(html)
# and PlotOutput(html, fragment) call sites working when no structured scene spec exists.
PlotOutput(html::AbstractString) = PlotOutput(String(html), "", nothing)
PlotOutput(html::AbstractString, fragment::AbstractString) =
    PlotOutput(String(html), String(fragment), nothing)

"""Internal panel specification for multi-panel figures."""
struct _PanelSpec
    id::String
    title::String
    js::String
    spec::Union{Nothing,_AbstractPanelSpec}
end

_PanelSpec(id::AbstractString, title::AbstractString, js::AbstractString) =
    _PanelSpec(String(id), String(title), String(js), nothing)

"""
Wrapper returned by the 12 `_render_*_js` panel renderers combining the generated
D3/HTML JavaScript snippet with the parsed concrete `<: _AbstractPanelSpec` IR.
Implements the `AbstractString` interface so existing JS tests and string
operations keep working seamlessly while `_PanelSpec` captures `spec`.
"""
struct _RenderedJS <: AbstractString
    code::String
    spec::_AbstractPanelSpec
end

Base.ncodeunits(r::_RenderedJS) = ncodeunits(r.code)
Base.codeunit(r::_RenderedJS) = codeunit(r.code)
Base.codeunit(r::_RenderedJS, i::Integer) = codeunit(r.code, i)
Base.isvalid(r::_RenderedJS, i::Integer) = isvalid(r.code, i)
Base.iterate(r::_RenderedJS) = iterate(r.code)
Base.iterate(r::_RenderedJS, i::Integer) = iterate(r.code, i)
Base.String(r::_RenderedJS) = r.code
Base.print(io::IO, r::_RenderedJS) = print(io, r.code)
Base.occursin(re::Regex, r::_RenderedJS) = occursin(re, r.code)
Base.occursin(sub::AbstractString, r::_RenderedJS) = occursin(sub, r.code)
Base.match(re::Regex, r::_RenderedJS, idx::Integer=firstindex(r.code),
           add_opts::UInt32=UInt32(0)) = match(re, r.code, idx, add_opts)
Base.eachmatch(re::Regex, r::_RenderedJS; overlap::Bool=false) =
    eachmatch(re, r.code; overlap=overlap)

_PanelSpec(id::AbstractString, title::AbstractString, js::_RenderedJS) =
    _PanelSpec(String(id), String(title), js.code, js.spec)

# =============================================================================
# Theme Constants
# =============================================================================

const _PLOT_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5",
    "#c49c94", "#f7b6d2", "#c7c7c7", "#dbdb8d", "#9edae5"
]

const _PLOT_FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Arial, sans-serif"

const _PLOT_CI_ALPHA = 0.15

"""
    _palette(i) -> String

Categorical color for the 1-based index `i`, cycling through `_PLOT_COLORS` via
`mod1`. An index beyond the palette length wraps rather than throwing — the safe
accessor to use instead of `_PLOT_COLORS[i]` when `i` can exceed the palette length
(plotrule Color: "slicing `_PLOT_COLORS[1:n]` with `n > 20` is an error").
"""
_palette(i::Int)::String = _PLOT_COLORS[mod1(i, length(_PLOT_COLORS))]

"""
    _palette_take(n) -> Vector{String}

`n` categorical colors, cycling through `_PLOT_COLORS`; correct for any `n ≥ 0`.
Drop-in replacement for the unguarded `_PLOT_COLORS[1:n]` slice (which throws a
`BoundsError` the moment `n > length(_PLOT_COLORS)`).
"""
_palette_take(n::Int)::Vector{String} = String[_palette(i) for i in 1:n]

# =============================================================================
# Color system by role (plotrule Color; PLT-13)
# =============================================================================
#
# The single categorical palette is split by role so that (a) the reserved
# alert/reference red is never spent on an ordinary series, (b) sequential vs
# diverging matrix scales are chosen by data sign, and (c) color↔entity mapping is
# stable across every panel of a figure and across a filtered replot.
#
# CVD validation (plotrule Color: "validated for color-vision deficiency once per
# change … record the result in this file"): recorded in docs/plotrule.md.

"""
    _PLOT_ALERT

The single reserved alert / reference crimson hue (`#C0262D`). Used for CI
bounds, treatment / null / break reference lines, and optimal-cell markers —
never as an ordinary series color (plotrule Color: "red is the alert/reference
color").
"""
const _PLOT_ALERT = "#C0262D"

"""Dark-surface-validated counterpart of [`_PLOT_ALERT`](@ref) (WCAG AA on `#171d24`)."""
const _PLOT_ALERT_DARK = "#F26B6B"

"""Neutral dark ink (`#1F2937`) for `y = 0` equilibrium and baseline lines."""
const _PLOT_ZERO = "#1F2937"

"""
    _PLOT_SERIES

The 16-slot CVD-validated, grayscale-distinguishable categorical **series**
palette (8 authoritative primaries + 8 paired medium tints), with alert crimson
excluded so no ordinary series collides with a threshold/break reference line.
See `docs/plotrule.md` for the deuteranopia/protanopia/tritanopia contrast
matrix. Assign hues via `_color_map` / `_colors_for` so entity colors stay
stable across panels and filtered replots.
"""
const _PLOT_SERIES = [
    "#1B4F8A", "#D96B27", "#1E7E68", "#6B4C9A",
    "#8C564B", "#2B8CBE", "#9C8A23", "#525965",
    "#5B88BD", "#E89A63", "#5AA897", "#9B82C2",
    "#B58980", "#6EB5D9", "#C4B55C", "#8B93A0",
]

"""
    _PLOT_SERIES_DARK

Dark-surface-validated series variants (NOT an automatic inversion; every slot
achieves WCAG AA contrast `>= 4.5:1` against `#171d24`), wired dynamically via
`--mem-series-1..16` CSS custom properties and `theme=:dark` static exports.
Same length and slot order as [`_PLOT_SERIES`](@ref).
"""
const _PLOT_SERIES_DARK = [
    "#6BA8E5", "#F4A261", "#4FD1B5", "#B79CED",
    "#D49B8E", "#64C4ED", "#D9CA62", "#A9B2BE",
    "#9EC4EC", "#F7BE8F", "#8AE3CE", "#D2C1F3",
    "#E3BCB3", "#9BD9F4", "#E8DE92", "#CBD2DB",
]

"""`_PLOT_SEQUENTIAL` — single-hue D3 interpolator NAME for **nonnegative** matrices
(Leontief inverse, multipliers): light→dark, no meaningless midpoint (plotrule
Color / Heatmaps)."""
const _PLOT_SEQUENTIAL = "Blues"

"""`_PLOT_DIVERGING` — diverging D3 interpolator NAME for **signed** data with a
meaningful midpoint (z-scores, contributions, signed covariances)."""
const _PLOT_DIVERGING = "RdBu"

"""
    _color_map(names) -> Dict{String,String}

Assign `_PLOT_SERIES` colors in **first-seen order** over the figure's full ordered
name list, so entity *j* keeps its color in every panel and a filtered replot that
drops some entities does NOT repaint the survivors (plotrule Color: entity-stable).
Duplicate names collapse to one slot; the palette cycles for more than
`length(_PLOT_SERIES)` distinct names.
"""
function _color_map(names::AbstractVector{<:AbstractString})
    m = Dict{String,String}()
    i = 0
    for nm in names
        s = String(nm)
        haskey(m, s) && continue
        i += 1
        m[s] = _PLOT_SERIES[mod1(i, length(_PLOT_SERIES))]
    end
    m
end

"""
    _colors_for(names) -> Vector{String}

The per-entity series colors for `names`, resolved through `_color_map` (so the
returned vector is entity-stable and collision-free in first-seen order). Drop-in
replacement for a positional `_palette_take(length(names))` slice that additionally
survives filtering.
"""
function _colors_for(names::AbstractVector{<:AbstractString})
    m = _color_map(names)
    String[m[String(n)] for n in names]
end

"""
    _color_for(name) -> String

Deterministic cross-figure color for a single `name` (hash-based), so the same
named entity reads the same color in a *separate* figure where no full name list is
available. Within one figure `_color_map` (order-based, collision-free) wins.
"""
_color_for(name::AbstractString)::String =
    _PLOT_SERIES[mod1(1 + Int(abs(hash(String(name))) % length(_PLOT_SERIES)), length(_PLOT_SERIES))]

# Global counter for unique SVG/HTML element IDs guarded by Base.Lockable (#988).
# Concurrent `plot_result` calls cannot interleave IDs; tests that rewind the
# counter to compare two plots hold `_with_plot_id_lock` around rewind + renders.
const _PLOT_COUNTER = Base.Lockable(Ref(0), ReentrantLock())
function _next_plot_id(prefix::String)
    lock(_PLOT_COUNTER) do c
        c[] += 1
        "$(prefix)_$(c[])"
    end
end
_with_plot_id_lock(f) = lock(_ -> f(), _PLOT_COUNTER)
_get_plot_counter() = lock(c -> c[], _PLOT_COUNTER)
_set_plot_counter!(n::Int) = lock(c -> (c[] = n), _PLOT_COUNTER)

# =============================================================================
# Vendored D3.js (self-contained output — plotrule A12)
# =============================================================================

# Runtime plotting assets directory (`d3.v7.min.js` + `fonts/DejaVuSans*.ttf`).
# Checks `MEMS_ASSETS_DIR` (for relocated PackageCompiler standalone apps, #1044),
# then live `pkgdir(@__MODULE__)`, falling back to `dirname(@__DIR__)/assets`.
function _plot_assets_dir()
    override = strip(get(ENV, "MEMS_ASSETS_DIR", ""))
    if !isempty(override)
        isdir(override) || throw(DataValidationError(
            "MEMS_ASSETS_DIR points to a non-existent directory: $override"))
        return override
    end
    root = pkgdir(@__MODULE__)
    if root !== nothing
        cand = joinpath(root, "src", "plotting", "assets")
        isdir(cand) && return cand
    end
    return joinpath(dirname(@__DIR__), "assets")
end

# Lazily read the vendored D3.js runtime once per process (never serialized into
# pkgimage codegen; thread-safe and precompile-safe via Base.OncePerProcess, #988).
const _D3_SOURCE_CACHE = Base.OncePerProcess{String}() do
    read(joinpath(_plot_assets_dir(), "d3.v7.min.js"), String)
end

"""
    _d3_source() -> String

Return the vendored D3.js v7.8.5 UMD source (read once from
`src/plotting/assets/d3.v7.min.js`, then cached). Inlined into every `PlotOutput`
so plots render offline (plotrule A12).
"""
_d3_source() = _D3_SOURCE_CACHE()

"""
    _plot_fonts_dir() -> String

Return the path to the vendored DejaVu Sans TrueType font directory
(`src/plotting/assets/fonts/`) for deterministic headless SVG→PNG/PDF rendering.
"""
_plot_fonts_dir() = joinpath(_plot_assets_dir(), "fonts")

"""
    _plot_xdg_dir() -> String

Return an `XDG_DATA_HOME`-compatible parent directory whose `fonts/` subdirectory
contains the vendored DejaVu Sans `.ttf` files (for headless `svg2pdf` font discovery).
"""
_plot_xdg_dir() = _plot_assets_dir()

# =============================================================================
# HTML / JSON escaping (plotrule A7/A8)
# =============================================================================

"""
    _esc_html(s) -> String

Escape a user string for the **HTML-text sink** (panel/figure titles, `<title>`,
figure source/note). `&` first. See plotrule A8.
"""
_esc_html(s::AbstractString) = replace(string(s),
    "&" => "&amp;", "<" => "&lt;", ">" => "&gt;", "\"" => "&quot;", "'" => "&#39;")

# =============================================================================
# Minimal JSON Serializer
# =============================================================================

# String serialization for the JSON / JS-string-literal sink (plotrule A7). Covers
# \\ " \n \r \t, all control chars < U+0020, and — because output is embedded in a
# <script> block — `<` (as <, which neutralizes </script> and <!-- while
# decoding back to `<` as displayed text) plus the JS line separators U+2028/U+2029.
function _json(x::AbstractString)
    io = IOBuffer()
    print(io, '"')
    for c in x
        if     c == '\\'      print(io, "\\\\")
        elseif c == '"'       print(io, "\\\"")
        elseif c == '\n'      print(io, "\\n")
        elseif c == '\r'      print(io, "\\r")
        elseif c == '\t'      print(io, "\\t")
        elseif c == '<'       print(io, "\\u003c")
        elseif c == '\u2028'  print(io, "\\u2028")
        elseif c == '\u2029'  print(io, "\\u2029")
        elseif c < ' '   print(io, "\\u", lpad(string(UInt16(c), base=16), 4, '0'))
        else                  print(io, c)
        end
    end
    print(io, '"')
    String(take!(io))
end

function _json(x::Number)
    (isnan(x) || isinf(x)) && return "null"
    string(x)
end

_json(::Nothing) = "null"
_json(::Missing) = "null"
_json(x::Bool) = x ? "true" : "false"
_json(x::Symbol) = _json(string(x))
# Calendar values → ISO-8601 quoted string (plotrule A7; PLT-08 date axes).
_json(x::Dates.Date) = _json(string(x))
_json(x::Dates.DateTime) = _json(string(x))
_json(x::AbstractVector) = "[" * join([_json(v) for v in x], ",") * "]"

function _json_obj(pairs::Vector{Pair{String,String}})
    "{" * join(["$(_json(k)):$(v)" for (k, v) in pairs], ",") * "}"
end

function _json_array_of_objects(rows::Vector{Vector{Pair{String,String}}})
    "[" * join([_json_obj(row) for row in rows], ",\n") * "]"
end
