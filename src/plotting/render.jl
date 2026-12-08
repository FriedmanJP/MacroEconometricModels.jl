# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
D3.js rendering engine: CSS, HTML skeleton, chart renderers (line, area, bar),
composition, save/display/show.
"""

# =============================================================================
# CSS
# =============================================================================

# Dark-surface custom-property values, reused by the `prefers-color-scheme: dark`
# media query AND the explicit `:root[data-theme="dark"]` block (the latter wins so
# the docs Solarized toggle overrides the OS setting; plotrule Theming; PLT-14).
const _MEM_SERIES_LIGHT_CSS = join(
    ("        --mem-series-$(i): $(_PLOT_SERIES[i]);" for i in eachindex(_PLOT_SERIES)),
    "\n")

const _MEM_SERIES_DARK_CSS = join(
    ("        --mem-series-$(i): $(_PLOT_SERIES_DARK[i]);" for i in eachindex(_PLOT_SERIES_DARK)),
    "\n")

const _MEM_DARK_VARS = """
        --mem-bg: #0f1419;
        --mem-panel-bg: #171d24;
        --mem-panel-border: #2c333d;
        --mem-ink: #d6d9de;
        --mem-ink-strong: #e8eaed;
        --mem-ink-title: #c3c7cc;
        --mem-ink-muted: #9aa0a8;
        --mem-ink-faint: #7f858d;
        --mem-axis: #6b7280;
        --mem-grid: #262c34;
        --mem-zero: #8a919b;
        --mem-forecast-tint: #1e2630;
        --mem-alert: $(_PLOT_ALERT_DARK);
$(_MEM_SERIES_DARK_CSS)
        --mem-tooltip-bg: rgba(232,234,237,0.94);
        --mem-tooltip-ink: #0f1419;"""

const _MEM_LIGHT_VARS = """
        --mem-bg: #FFFFFF;
        --mem-panel-bg: #FFFFFF;
        --mem-panel-border: #E5E7EB;
        --mem-ink: #1F2937;
        --mem-ink-strong: #111827;
        --mem-ink-title: #111827;
        --mem-ink-muted: #4B5563;
        --mem-ink-faint: #6B7280;
        --mem-axis: #1F2937;
        --mem-grid: #E5E7EB;
        --mem-zero: #1F2937;
        --mem-forecast-tint: #F8FAFC;
        --mem-alert: $(_PLOT_ALERT);
$(_MEM_SERIES_LIGHT_CSS)
        --mem-tooltip-bg: rgba(17,24,39,0.88);
        --mem-tooltip-ink: #FFFFFF;"""

function _render_css(ncols::Int=0)
    nc = ncols <= 1 ? 1 : ncols
    col_width = ncols <= 1 ? "100%" : "$(round(Int, 100 / ncols))%"
    return """
    /* Theme surface + ink are CSS custom properties (plotrule Theming; PLT-14): one
       light default, a prefers-color-scheme dark override, and an explicit
       data-theme override the docs toggle stamps on the root element. */
    :root {
$(_MEM_LIGHT_VARS)
    }
    @media (prefers-color-scheme: dark) {
        :root {
$(_MEM_DARK_VARS)
        }
    }
    :root[data-theme="dark"] {
$(_MEM_DARK_VARS)
    }
    :root[data-theme="light"] {
$(_MEM_LIGHT_VARS)
    }
    * { margin: 0; padding: 0; box-sizing: border-box; }
    body {
        font-family: $(_PLOT_FONT);
        font-variant-numeric: tabular-nums;
        background: var(--mem-bg);
        color: var(--mem-ink);
        padding: 20px;
    }
    .figure-title {
        font-size: 14.5px;
        font-weight: 600;
        text-align: left;
        margin-bottom: 4px;
        color: var(--mem-ink-strong);
    }
    .figure-subtitle {
        font-size: 11.5px;
        font-weight: 400;
        text-align: left;
        margin-bottom: 14px;
        color: var(--mem-ink-muted);
    }
    .figure-source {
        font-size: 10.5px;
        color: var(--mem-ink-faint);
        text-align: left;
        margin-top: 8px;
    }
    .panel-grid {
        display: grid;
        grid-template-columns: repeat(var(--mem-ncols, $(nc)), minmax(0, 1fr));
        gap: 16px;
        --mem-ncols: $(nc);
        --mem-panel-width: $(col_width);
    }
    .panel {
        width: 100%;
        min-width: 0;
        background: var(--mem-panel-bg);
        padding: 8px 4px;
    }
    @supports not (display: grid) {
        .panel { width: calc(var(--mem-panel-width, 100%) - 16px); min-width: 300px; }
    }
    .panel-title {
        font-size: 12.5px;
        font-weight: 600;
        text-align: left;
        margin-bottom: 6px;
        color: var(--mem-ink-title);
    }
    .axis text { font-size: 10.5px; fill: var(--mem-ink-muted); }
    .axis line, .axis path { stroke: var(--mem-axis); stroke-width: 0.95px; }
    .grid line { stroke: var(--mem-grid); stroke-width: 0.75px; }
    .grid .domain { stroke: none; }
    /* Inline SVG inks migrated to themed classes (plotrule Theming rule 2): CSS
       properties override the low-specificity presentation attributes. */
    .axis-label, .legend-label { fill: var(--mem-ink-muted); }
    .plot-note { fill: var(--mem-ink-faint); }
    .zero-line { stroke: var(--mem-zero); }
    .tooltip {
        position: absolute;
        background: var(--mem-tooltip-bg);
        color: var(--mem-tooltip-ink);
        padding: 6px 10px;
        border-radius: 4px;
        font-size: 11px;
        pointer-events: none;
        opacity: 0;
        transition: opacity 0.15s;
        z-index: 1000;
    }
    .legend { font-size: 10.5px; }
    .legend rect { rx: 2; }
    svg { overflow: visible; font-variant-numeric: tabular-nums; }
    """
end

# =============================================================================
# HTML Skeleton
# =============================================================================

function _render_html(; title::String, css::String, body::String, scripts::String)
    """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>$(_esc_html(title))</title>
<style>$(css)</style>
</head>
<body>
$(body)
<script>$(_d3_source())</script>
<script>
$(_render_js_core())
$(scripts)
</script>
$(_render_theme_sync_js())
</body>
</html>"""
end

# When this document is iframed into the Documenter site, mirror the site's Solarized
# light/dark toggle: read the parent <html>'s `theme--documenter-dark` class (set by
# docs/src/assets/theme-toggle.js) and stamp `data-theme` on our own root, re-syncing
# via a MutationObserver. Standalone plots (no accessible parent) fall back to the
# `prefers-color-scheme` media query. Cross-origin access throws → silently ignored.
function _render_theme_sync_js()
    """<script>
(function() {
    try {
        if (window.parent && window.parent !== window && window.parent.document) {
            var pd = window.parent.document.documentElement;
            var sync = function() {
                var dark = (pd.className || '').indexOf('theme--documenter-dark') !== -1;
                document.documentElement.setAttribute('data-theme', dark ? 'dark' : 'light');
            };
            sync();
            new MutationObserver(sync).observe(pd, {attributes: true, attributeFilter: ['class']});
        }
    } catch (e) { /* cross-origin frame: keep prefers-color-scheme */ }
})();
</script>"""
end

# Embeddable HTML fragment — no <!DOCTYPE>/<html>/<head>/<body>, so two plots can be
# dropped into one notebook/Documenter page without nesting whole documents (A11).
# D3 is inlined per fragment (the UMD build reassigns window.d3 idempotently); the
# shared JS core is guarded so re-inclusion on the same page is a runtime no-op.
function _render_fragment(; css::String, body::String, scripts::String)
    return """<style>$(css)</style>
$(body)
<script>if (typeof window.d3 === 'undefined') { $(_d3_source()) }</script>
<script>
$(_render_js_core())
$(scripts)
</script>"""
end

_render_fragment(p::PlotOutput) = p.fragment


# =============================================================================
# Shared D3.js Core
# =============================================================================

const _SERIES_VAR_JSON = "{" *
    join(("\"$(lowercase(_PLOT_SERIES[i]))\":\"var(--mem-series-$(i))\"" for i in eachindex(_PLOT_SERIES)), ",") *
    ",\"$(lowercase(_PLOT_ALERT))\":\"var(--mem-alert)\",\"#d62728\":\"var(--mem-alert)\",\"$(lowercase(_PLOT_ZERO))\":\"var(--mem-zero)\"}"

function _render_js_core()
    """
// Shared, embed-safe core. Guarded so two PlotOutputs on one page don't collide
// (A11); the tooltip is a single lazily-created node on document.body, NOT a fixed
// global id, so concatenated fragments share it instead of fighting over it.
if (typeof window.__mem_core === 'undefined') {
    window.__mem_core = {
        tip: d3.select('body').append('div').attr('class','tooltip'),
        seriesMap: $(_SERIES_VAR_JSON),
        seriesColor: function seriesColor(c) {
            if (!c) return c;
            var k = String(c).toLowerCase();
            return window.__mem_core.seriesMap[k] || c;
        },
        fmt: function fmt(v) {
            if (v === null || v === undefined) return '';
            return Math.abs(v) >= 1000 ? v.toFixed(1) : (Math.abs(v) >= 1 ? v.toFixed(3) : v.toFixed(4));
        },
        showTip: function showTip(evt, html) {
            window.__mem_core.tip.html(html).style('opacity',1)
                .style('left',(evt.pageX+12)+'px').style('top',(evt.pageY-28)+'px');
        },
        hideTip: function hideTip() { window.__mem_core.tip.style('opacity',0); },
        uniformTickFormat: function uniformTickFormat(ticks) {
            if (!ticks || !ticks.length) return function(v) { return String(v); };
            var maxAbs = 0, minNz = Infinity;
            for (var i = 0; i < ticks.length; i++) {
                var av = Math.abs(ticks[i]);
                if (av > maxAbs) maxAbs = av;
                if (av > 1e-15 && av < minNz) minNz = av;
            }
            if (maxAbs >= 1e6 || (minNz < Infinity && maxAbs < 1e-3)) {
                return function(v) { return (Math.abs(v) < 1e-15 ? 0 : v).toExponential(2); };
            }
            var dec = 0;
            var allInt = ticks.every(function(v) { return Math.abs(v - Math.round(v)) < 1e-9; });
            if (!allInt) {
                for (var d = 0; d <= 4; d++) {
                    var sc = Math.pow(10, d);
                    var ok = ticks.every(function(v) { return Math.abs(v * sc - Math.round(v * sc)) < 0.05; });
                    dec = d;
                    if (ok) break;
                }
            }
            return function(v) {
                var vc = Math.abs(v) < 0.5 * Math.pow(10, -(dec + 2)) ? 0 : v;
                var s = vc.toFixed(dec);
                return Number(s) === 0 ? s.replace('-', '') : s;
            };
        },
        leftMargin: function leftMargin(ticks, fmtFn, minPx) {
            var maxLen = 1;
            for (var i = 0; i < ticks.length; i++) {
                var l = String(fmtFn(ticks[i])).length;
                if (l > maxLen) maxLen = l;
            }
            return Math.max(minPx || 54, Math.ceil(24 + maxLen * 6.8 + 14));
        },
        drawBoxFrame: function drawBoxFrame(g, w, h, x, y, frame) {
            if (frame !== 'box') return;
            g.append('line').attr('x1', 0).attr('x2', w).attr('y1', 0).attr('y2', 0)
                .attr('stroke', 'var(--mem-axis)').attr('stroke-width', 0.9);
            g.append('line').attr('x1', w).attr('x2', w).attr('y1', 0).attr('y2', h)
                .attr('stroke', 'var(--mem-axis)').attr('stroke-width', 0.9);
            if (x && typeof x.ticks === 'function') {
                x.ticks(5).forEach(function(t) {
                    var px = x(t);
                    g.append('line').attr('x1', px).attr('x2', px).attr('y1', 0).attr('y2', 3.5)
                        .attr('stroke', 'var(--mem-axis)').attr('stroke-width', 0.8);
                });
            }
            if (y && typeof y.ticks === 'function') {
                y.ticks(6).forEach(function(t) {
                    var py = y(t);
                    g.append('line').attr('x1', w - 3.5).attr('x2', w).attr('y1', py).attr('y2', py)
                        .attr('stroke', 'var(--mem-axis)').attr('stroke-width', 0.8);
                });
            }
        },
        // Width-aware wrapping legend (plotrule Legend policy; PLT-16). `entries` are
        // {label, color, type:'line'|'circle'|'rect', dash?, alpha?}. Positioned
        // externally below the x-axis when `yOff > 0` so it never occludes data peaks.
        legend: function legend(g, entries, w, cap, yOff) {
            cap = cap || 0;
            var y0 = (yOff === undefined) ? -5 : yOff;
            var items = entries;
            if(cap > 0 && entries.length > cap) {
                items = entries.slice(0, cap);
                items.push({label:'Other ('+(entries.length - cap)+' more)', color:'#bbb', type:'rect'});
            }
            var leg = g.append('g').attr('class','legend').attr('transform','translate(0,'+y0+')');
            var rowH = 16, gap = 4, interGap = 14, cx = 0, cy = 0;
            var placed = [], rowWidths = [0], curRow = 0;
            items.forEach(function(e) {
                var full = (e.label == null) ? '' : String(e.label);
                var shown = full.length > 22 ? full.slice(0,20)+'…' : full;
                var ecol = window.__mem_core.seriesColor(e.color);
                var gi = leg.append('g'), sw = 12;
                if(e.type === 'line') {
                    gi.append('line').attr('x1',0).attr('x2',16).attr('y1',0).attr('y2',0)
                        .attr('stroke', ecol).attr('stroke-width',2).attr('stroke-dasharray', e.dash||'');
                    sw = 16;
                } else if(e.type === 'circle') {
                    gi.append('circle').attr('cx',6).attr('cy',0).attr('r',4.5)
                        .attr('fill', ecol).attr('opacity',0.85);
                } else {
                    gi.append('rect').attr('width',12).attr('height',12).attr('y',-6)
                        .attr('fill', ecol).attr('opacity', e.alpha==null?1:e.alpha);
                }
                var txt = gi.append('text').attr('class','legend-label').attr('x', sw+gap).attr('y',4)
                    .attr('font-size','10px').text(shown);
                if(shown !== full) txt.append('title').text(full);
                var tw = full.length * 6;
                try { var mm = txt.node().getComputedTextLength(); if(mm > 0) tw = mm; } catch(err) {}
                var ew = sw + gap + tw + interGap;
                if(cx > 0 && cx + ew > w) { cx = 0; cy += rowH; curRow++; rowWidths.push(0); }
                placed.push({gi: gi, x: cx, y: cy, row: curRow});
                cx += ew;
                rowWidths[curRow] = Math.max(0, cx - interGap);
            });
            placed.forEach(function(p) {
                var dx = (y0 > 0) ? Math.max(0, (w - rowWidths[p.row]) / 2) : 5;
                p.gi.attr('transform','translate('+(dx + p.x)+','+p.y+')');
            });
            return cy + rowH + (y0 > 0 ? 6 : 0);
        }
    };
}
// var aliases are redeclaration-safe across concatenated fragments (unlike const),
// so renderer call sites keep using fmt()/showTip()/hideTip()/seriesColor() unchanged.
var fmt = window.__mem_core.fmt;
var showTip = window.__mem_core.showTip;
var hideTip = window.__mem_core.hideTip;
var seriesColor = window.__mem_core.seriesColor;
"""
end

# Build the axis-label <text> appends. Labels are emitted as JSON string literals
# (A8 JS-string sink) and omitted entirely, Julia-side, when empty — so no raw user
# text is ever interpolated into quoted JS. `g`/`w`/`h` are the D3 group/width/height
# var names in the caller's scope; `yl_y` is the y-axis-label y offset.
function _axis_labels_js(xlabel::AbstractString, ylabel::AbstractString;
                         g::String="g", w::String="w", h::String="h",
                         yl_y::String="-42")
    s = ""
    if !isempty(xlabel)
        s *= "    $(g).append('text').attr('class','axis-label').attr('x',$(w)/2).attr('y',$(h)+30).attr('text-anchor','middle')" *
             ".attr('font-size','11px').text($(_json(xlabel)));\n"
    end
    if !isempty(ylabel)
        s *= "    $(g).append('text').attr('class','axis-label').attr('transform','rotate(-90)').attr('x',-$(h)/2).attr('y',$(yl_y))" *
             ".attr('text-anchor','middle').attr('font-size','11px').text($(_json(ylabel)));\n"
    end
    s
end

# =============================================================================
# Line Chart Renderer
# =============================================================================

"""
Generate D3.js code for a line chart with optional CI bands and reference lines.

- `id`: SVG container element ID
- `data_json`: JSON array of data points
- `series_json`: JSON array of {name, color, dash, key} series configs
- `bands_json`: JSON array of {lo_key, hi_key, color, alpha} band configs
- `ref_lines_json`: JSON array of {value, color, dash, axis} reference lines
  (`axis`: "y" (default) = horizontal at y(value); "x" = vertical at x(value))
- `x_ticks_json`: `"null"` (integer/auto ticks) or a JSON array of {v, label}
  drawn only at real data x-values (PLT-08 date axes)
- `regions_json`: JSON array of {x0, x1, color, alpha} shaded x-ranges
  (e.g. recession bands), drawn behind the series
- `integer_x`: force integer x-axis ticks (horizon/lag/event-time axes) when no
  `x_ticks_json` date map is supplied — no fractional tick at h = 2.5 (PLT-17)
- `xlabel`, `ylabel`: axis labels
"""
function _xaxis_js(x_ticks_json::String, integer_x::Bool;
                   auto_expr::String="ticks(Math.min(xVals.length,8))",
                   max_int_ticks::Int=10, tick_sz::String="tickSz")
    if x_ticks_json != "null"
        return "const _xt = $(x_ticks_json);\n" *
               "    const _xtm = new Map(_xt.map(t => [t.v, t.label]));\n" *
               "    const _xtv = _xt.map(t => t.v);\n" *
               "    const _xtk = Math.max(1, Math.ceil(_xtv.length / 8));\n" *
               "    g.append('g').attr('class','axis').attr('transform','translate(0,'+h+')')\n" *
               "        .call(d3.axisBottom(x).tickValues(_xtv.filter((_,i) => i % _xtk === 0)).tickFormat(v => { const l = _xtm.get(v); return l === undefined ? '' : l; }).tickSize($(tick_sz)).tickSizeOuter(0));"
    elseif integer_x
        return "const _xd = x.domain();\n" *
               "    const _ixv = [];\n" *
               "    for (let _v = Math.ceil(_xd[0]); _v <= Math.floor(_xd[1]); _v++) _ixv.push(_v);\n" *
               "    const _ixs = Math.max(1, Math.ceil(_ixv.length / $(max_int_ticks)));\n" *
               "    g.append('g').attr('class','axis').attr('transform','translate(0,'+h+')')\n" *
               "        .call(d3.axisBottom(x).tickValues(_ixv.filter((_,i) => i % _ixs === 0)).tickFormat(d3.format('d')).tickSize($(tick_sz)).tickSizeOuter(0));"
    else
        return "const _xAxT = x.$(auto_expr);\n" *
               "    const _xFmt = (typeof _xAxT === 'object' && Array.isArray(_xAxT)) ? window.__mem_core.uniformTickFormat(_xAxT) : null;\n" *
               "    const _xAx = d3.axisBottom(x).$(auto_expr).tickSize($(tick_sz)).tickSizeOuter(0);\n" *
               "    if (_xFmt) _xAx.tickFormat(_xFmt);\n" *
               "    g.append('g').attr('class','axis').attr('transform','translate(0,'+h+')').call(_xAx);"
    end
end

function _pj_float(v, default::Float64=NaN)::Float64
    v isa Real && !(v isa Bool) && return Float64(v)
    return default
end

function _pj_str(v, default::String="")::String
    v === nothing && return default
    v isa AbstractString && return String(v)
    return string(v)
end

function _pj_bool(v, default::Bool=false)::Bool
    v isa Bool && return v
    v isa Real && return v != 0
    return default
end

function _pj_series(s_json::String)::Vector{_SeriesSpec}
    raw = _parse_plot_json(s_json)
    raw isa AbstractVector || return _SeriesSpec[]
    out = _SeriesSpec[]
    for o in raw
        o isa AbstractDict || continue
        nm = _pj_str(get(o, "name", "Series"), "Series")
        ky = _pj_str(get(o, "key", nm), nm)
        col = _pj_str(get(o, "color", _PLOT_SERIES[1]), _PLOT_SERIES[1])
        dsh = _pj_str(get(o, "dash", ""), "")
        push!(out, _SeriesSpec(nm, ky, col, dsh))
    end
    return out
end

function _pj_ref_lines(rl_json::String)::Vector{_RefLineSpec}
    raw = _parse_plot_json(rl_json)
    raw isa AbstractVector || return _RefLineSpec[]
    out = _RefLineSpec[]
    for o in raw
        o isa AbstractDict || continue
        val = _pj_float(get(o, "value", nothing))
        isfinite(val) || continue
        ax = Symbol(_pj_str(get(o, "axis", "y"), "y"))
        col = _pj_str(get(o, "color", "#999"), "#999")
        dsh = _pj_str(get(o, "dash", "4,3"), "4,3")
        push!(out, _RefLineSpec(val, ax, col, dsh))
    end
    return out
end

function _pj_regions(rg_json::String)::Vector{_RegionSpec}
    raw = _parse_plot_json(rg_json)
    raw isa AbstractVector || return _RegionSpec[]
    out = _RegionSpec[]
    for o in raw
        o isa AbstractDict || continue
        x0 = _pj_float(get(o, "x0", nothing))
        x1 = _pj_float(get(o, "x1", nothing))
        (isfinite(x0) && isfinite(x1)) || continue
        col = _pj_str(get(o, "color", "#94A3B8"), "#94A3B8")
        alp = _pj_float(get(o, "alpha", 0.14), 0.14)
        push!(out, _RegionSpec(x0, x1, col, alp))
    end
    return out
end

function _pj_ticks(xt_json::String)::Vector{_TickSpec}
    s = strip(xt_json)
    (isempty(s) || s == "null") && return _TickSpec[]
    raw = _parse_plot_json(s)
    raw isa AbstractVector || return _TickSpec[]
    out = _TickSpec[]
    for o in raw
        o isa AbstractDict || continue
        v = _pj_float(get(o, "v", nothing))
        isfinite(v) || continue
        push!(out, _TickSpec(v, _pj_str(get(o, "label", ""), "")))
    end
    return out
end

function _render_line_js(id::String, data_json::String, series_json::String;
                         bands_json::String="[]", ref_lines_json::String="[]",
                         x_ticks_json::String="null", regions_json::String="[]",
                         integer_x::Bool=false,
                         y_domain::Union{Nothing,Tuple{<:Real,<:Real}}=nothing,
                         frame::Symbol=:box, ci_style::Symbol=:band_dashed,
                         xlabel::String="", ylabel::String="")
    xaxis_js = _xaxis_js(x_ticks_json, integer_x)
    ydom_js = y_domain === nothing ? "null" : "[$(_json(float(y_domain[1]))), $(_json(float(y_domain[2])))]"
    js = """
(function() {
    const data = $(data_json);
    const series = $(series_json);
    const bands = $(bands_json);
    const refLines = $(ref_lines_json);
    const regions = $(regions_json);
    const frame = $(_json(String(frame)));
    const ciStyle = $(_json(String(ci_style)));
    const fixedYDom = $(ydom_js);
    const tickSz = frame === 'box' ? -3.5 : 4;

    // Compute domains
    const xVals = data.map(d => d.x);
    const allYVals = [];
    series.forEach(s => data.forEach(d => { if(d[s.key]!==null) allYVals.push(d[s.key]); }));
    bands.forEach(b => data.forEach(d => {
        if(d[b.lo_key]!==null) allYVals.push(d[b.lo_key]);
        if(d[b.hi_key]!==null) allYVals.push(d[b.hi_key]);
    }));
    refLines.forEach(r => { if((r.axis||'y') !== 'x') allYVals.push(r.value); });
    const yExt = d3.extent(allYVals);
    const yPad = (yExt[1]-yExt[0])*0.08 || 1;
    const yDom = fixedYDom || [yExt[0]-yPad, yExt[1]+yPad];

    const container = d3.select('#$(id)');
    const W = Math.max(container.node().clientWidth - 24, 280);
    const _yPre = d3.scaleLinear().domain(yDom).range([240, 0]);
    const _yT = _yPre.ticks(6);
    const yFmt = window.__mem_core.uniformTickFormat(_yT);
    const margin = {top:12, right:16, bottom:38, left:window.__mem_core.leftMargin(_yT, yFmt, 54)};
    const w = W - margin.left - margin.right;
    const h = Math.min(w * 0.6, 250);

    const svg = container.append('svg').attr('width', W).attr('height', h + margin.top + margin.bottom);
    const g = svg.append('g').attr('transform', 'translate('+margin.left+','+margin.top+')');

    const x = d3.scaleLinear().domain(d3.extent(xVals)).range([0,w]);
    const y = d3.scaleLinear().domain(yDom).range([h,0]);

    // Grid
    g.append('g').attr('class','grid').call(d3.axisLeft(y).tickSize(-w).tickFormat(''));

    // Shaded x-regions (e.g. recession bands, forecast zones) — drawn behind series
    regions.forEach(rg => {
        g.append('rect').attr('x', x(rg.x0)).attr('y', 0)
            .attr('width', Math.max(0, x(rg.x1) - x(rg.x0))).attr('height', h)
            .attr('fill', seriesColor(rg.color || '#94A3B8')).attr('opacity', rg.alpha || 0.14);
    });

    // Bands (shaded fill + optional dashed perimeter for monochrome print parity)
    bands.forEach(b => {
        const bcol = seriesColor(b.color);
        if(ciStyle !== 'dashed') {
            const area = d3.area()
                .x(d => x(d.x))
                .y0(d => y(d[b.lo_key]!==null ? d[b.lo_key] : 0))
                .y1(d => y(d[b.hi_key]!==null ? d[b.hi_key] : 0))
                .defined(d => d[b.lo_key]!==null && d[b.hi_key]!==null);
            g.append('path').datum(data).attr('d',area)
                .attr('fill',bcol).attr('opacity',b.alpha||0.16);
        }
        if(ciStyle === 'band_dashed' || ciStyle === 'dashed') {
            const hiLine = d3.line().x(d=>x(d.x)).y(d=>y(d[b.hi_key])).defined(d=>d[b.hi_key]!==null);
            const loLine = d3.line().x(d=>x(d.x)).y(d=>y(d[b.lo_key])).defined(d=>d[b.lo_key]!==null);
            g.append('path').datum(data).attr('d',hiLine).attr('fill','none')
                .attr('stroke',bcol).attr('stroke-width',0.85).attr('stroke-dasharray','4,2.5').attr('opacity',0.75);
            g.append('path').datum(data).attr('d',loLine).attr('fill','none')
                .attr('stroke',bcol).attr('stroke-width',0.85).attr('stroke-dasharray','4,2.5').attr('opacity',0.75);
        }
    });

    // Reference lines (axis:"y" → horizontal at y(value); axis:"x" → vertical at x(value))
    refLines.forEach(r => {
        if((r.axis||'y') === 'x') {
            g.append('line').attr('x1',x(r.value)).attr('x2',x(r.value))
                .attr('y1',0).attr('y2',h)
                .attr('stroke',seriesColor(r.color||'#999')).attr('stroke-width',1)
                .attr('stroke-dasharray',r.dash||'4,3');
        } else {
            g.append('line').attr('x1',0).attr('x2',w)
                .attr('y1',y(r.value)).attr('y2',y(r.value))
                .attr('stroke',seriesColor(r.color||'#999')).attr('stroke-width',1)
                .attr('stroke-dasharray',r.dash||'4,3');
        }
    });

    // Lines
    series.forEach(s => {
        const line = d3.line().x(d=>x(d.x)).y(d=>y(d[s.key]))
            .defined(d=>d[s.key]!==null);
        g.append('path').datum(data).attr('d',line)
            .attr('fill','none').attr('stroke',seriesColor(s.color)).attr('stroke-width',1.8)
            .attr('stroke-dasharray',s.dash||'');
    });

    // Axes + optional closed 4-spine box
    $(xaxis_js)
    g.append('g').attr('class','axis').call(d3.axisLeft(y).ticks(6).tickFormat(yFmt).tickSize(tickSz).tickSizeOuter(0));
    window.__mem_core.drawBoxFrame(g, w, h, $(x_ticks_json == "null" ? "x" : "null"), y, frame);

$(_axis_labels_js(xlabel, ylabel; yl_y="-(margin.left-14)"))

    // External centered bottom legend — expands SVG height, never overlaps [0,h] canvas
    const legEntries = series.map(s => ({label:s.name, color:s.color, type:'line', dash:s.dash||''}));
    bands.forEach(b => { if(b.name) legEntries.push({label:b.name, color:b.color, type:'rect', alpha:b.alpha==null?0.16:b.alpha}); });
    if(legEntries.length > 1) {
        const legY = h + ($(_json(xlabel)) ? 42 : 28);
        const legH = window.__mem_core.legend(g, legEntries, w, 8, legY);
        svg.attr('height', h + margin.top + margin.bottom + legH + 4);
    }

    // Tooltip overlay
    svg.append('rect').attr('width',W).attr('height',h+margin.top+margin.bottom)
        .attr('fill','none').attr('pointer-events','all')
        .on('mousemove', function(evt) {
            const [mx] = d3.pointer(evt, g.node());
            const x0 = x.invert(mx);
            const idx = d3.minIndex(data, d => Math.abs(d.x - x0));
            const d = data[idx];
            let html = '<b>'+((typeof _xtm !== 'undefined' && _xtm.has(d.x)) ? _xtm.get(d.x) : 'x='+fmt(d.x))+'</b>';
            series.forEach(s => { if(d[s.key]!==null) html += '<br>'+s.name+': '+fmt(d[s.key]); });
            showTip(evt, html);
        })
        .on('mouseout', hideTip);
})();
"""
    raw_d = _parse_plot_json(data_json)
    dvec = raw_d isa AbstractVector ? raw_d : Any[]
    xs = Float64[_pj_float(get(d, "x", nothing)) for d in dvec]
    s_specs = _pj_series(series_json)
    yvals = Dict{String,Vector{Float64}}(
        s.key => Float64[_pj_float(get(d, s.key, nothing)) for d in dvec] for s in s_specs
    )
    raw_b = _parse_plot_json(bands_json)
    b_specs = _BandSpec[]
    b_vals = Tuple{Vector{Float64},Vector{Float64}}[]
    if raw_b isa AbstractVector
        for b in raw_b
            b isa AbstractDict || continue
            lk = _pj_str(get(b, "lo_key", "lo"), "lo")
            hk = _pj_str(get(b, "hi_key", "hi"), "hi")
            col = _pj_str(get(b, "color", _PLOT_SERIES[1]), _PLOT_SERIES[1])
            alp = _pj_float(get(b, "alpha", 0.16), 0.16)
            nm = _pj_str(get(b, "name", ""), "")
            push!(b_specs, _BandSpec(lk, hk, col, alp, nm))
            push!(b_vals, (Float64[_pj_float(get(d, lk, nothing)) for d in dvec],
                           Float64[_pj_float(get(d, hk, nothing)) for d in dvec]))
        end
    end
    yd = y_domain === nothing ? nothing : (Float64(y_domain[1]), Float64(y_domain[2]))
    spec = _LinePanelSpec(id, xs, s_specs, yvals, b_specs, b_vals,
                          _pj_ref_lines(ref_lines_json), _pj_regions(regions_json),
                          _pj_ticks(x_ticks_json), integer_x, xlabel, ylabel,
                          yd, frame, ci_style)
    return _RenderedJS(js, spec)
end

# =============================================================================
# Stacked Area Chart Renderer
# =============================================================================

"""
Generate D3.js code for a stacked area chart (proportions 0–1).

- `x_ticks_json`: `"null"` (integer/auto ticks) or a JSON array of {v, label}
  drawn only at real data x-values (PLT-08 date axes).
- `tip_label`: tooltip x-prefix (domain-agnostic, plotrule A2); defaults to `xlabel`
  when empty, empty ⇒ no prefix.
"""
function _render_area_js(id::String, data_json::String, series_json::String;
                         x_ticks_json::String="null", tip_label::String="",
                         integer_x::Bool=false, frame::Symbol=:box,
                         xlabel::String="", ylabel::String="Proportion")
    tip = isempty(tip_label) ? xlabel : tip_label
    xaxis_js = _xaxis_js(x_ticks_json, integer_x; auto_expr="ticks(Math.min(data.length,8))")
    js = """
(function() {
    const data = $(data_json);
    const series = $(series_json);
    const tipLabel = $(_json(tip));
    const frame = $(_json(String(frame)));
    const tickSz = frame === 'box' ? -3.5 : 4;

    const container = d3.select('#$(id)');
    const W = Math.max(container.node().clientWidth - 24, 280);
    const margin = {top:12, right:16, bottom:38, left:56};
    const w = W - margin.left - margin.right;
    const h = Math.min(w * 0.6, 250);

    const svg = container.append('svg').attr('width', W).attr('height', h + margin.top + margin.bottom);
    const g = svg.append('g').attr('transform', 'translate('+margin.left+','+margin.top+')');

    const keys = series.map(s => s.key);
    const x = d3.scaleLinear().domain(d3.extent(data, d=>d.x)).range([0,w]);
    const y = d3.scaleLinear().domain([0,1]).range([h,0]);

    const stack = d3.stack().keys(keys).order(d3.stackOrderNone).offset(d3.stackOffsetNone);
    const stacked = stack(data);

    const area = d3.area()
        .x(d => x(d.data.x))
        .y0(d => y(d[0]))
        .y1(d => y(d[1]));

    g.selectAll('.layer').data(stacked).join('path')
        .attr('class','layer')
        .attr('d', area)
        .attr('fill', (d,i) => seriesColor(series[i].color))
        .attr('opacity', 0.85);

    g.append('g').attr('class','grid').call(d3.axisLeft(y).tickSize(-w).tickFormat(''));
    $(xaxis_js)
    g.append('g').attr('class','axis').call(d3.axisLeft(y).ticks(5).tickFormat(d3.format('.0%')).tickSize(tickSz).tickSizeOuter(0));
    window.__mem_core.drawBoxFrame(g, w, h, $(x_ticks_json == "null" ? "x" : "null"), y, frame);

$(_axis_labels_js(xlabel, ylabel; yl_y="-(margin.left-14)"))

    // External bottom legend — stacked layers wrap cleanly below x-axis (PLT-16)
    const legY = h + ($(_json(xlabel)) ? 42 : 28);
    const legH = window.__mem_core.legend(g, series.map(s => ({label:s.name, color:s.color, type:'rect', alpha:0.85})), w, 0, legY);
    if(legH > 0) svg.attr('height', h + margin.top + margin.bottom + legH + 4);

    // Tooltip
    svg.append('rect').attr('width',W).attr('height',h+margin.top+margin.bottom)
        .attr('fill','none').attr('pointer-events','all')
        .on('mousemove', function(evt) {
            const [mx] = d3.pointer(evt, g.node());
            const x0 = x.invert(mx);
            const idx = d3.minIndex(data, d => Math.abs(d.x - x0));
            const d = data[idx];
            const xl = (typeof _xtm !== 'undefined' && _xtm.has(d.x)) ? _xtm.get(d.x) : d.x;
            let html = '<b>'+(tipLabel ? tipLabel+' ' : '')+xl+'</b>';
            series.forEach(s => { html += '<br>'+s.name+': '+(d[s.key]*100).toFixed(1)+'%'; });
            showTip(evt, html);
        })
        .on('mouseout', hideTip);
})();
"""
    raw_d = _parse_plot_json(data_json)
    dvec = raw_d isa AbstractVector ? raw_d : Any[]
    xs = Float64[_pj_float(get(d, "x", nothing)) for d in dvec]
    s_specs = _pj_series(series_json)
    yvals = Vector{Float64}[
        Float64[_pj_float(get(d, s.key, 0.0), 0.0) for d in dvec] for s in s_specs
    ]
    spec = _AreaPanelSpec(id, xs, s_specs, yvals, _pj_ticks(x_ticks_json),
                          integer_x, xlabel, ylabel, frame)
    return _RenderedJS(js, spec)
end

# =============================================================================
# Bar Chart Renderer
# =============================================================================

"""
Generate D3.js code for a stacked or grouped bar chart.
- `mode`: "stacked" or "grouped"
- `orientation`: "v" (vertical, categories on x-band) or "h" (horizontal, named
  categories on the y-band with values on a horizontal linear/log x-axis). Use "h"
  for named entities (news impacts, coefficients) so labels read horizontally.
- `logscale`: log-scale the value axis (log-y when vertical, log-x when horizontal);
  intended for all-positive magnitudes (e.g. singular values). No zero line when set.
"""
function _render_bar_js(id::String, data_json::String, series_json::String;
                        mode::String="stacked", orientation::String="v",
                        logscale::Bool=false, frame::Symbol=:auto,
                        xlabel::String="", ylabel::String="")
    eff_frame = frame === :auto ? (orientation == "h" ? :open : :box) : frame
    js = """
(function() {
    const data = $(data_json);
    const series = $(series_json);
    const mode = '$(mode)';
    const orientation = '$(orientation)';
    const logscale = $(logscale ? "true" : "false");
    const frame = $(_json(String(eff_frame)));
    const tickSz = frame === 'box' ? -3.5 : 4;

    const container = d3.select('#$(id)');
    const W = Math.max(container.node().clientWidth - 24, 280);
    const keys = series.map(s => s.key);

    if(orientation === 'h') {
        // ---- Horizontal: named categories on the y-band, values on x -------
        const maxLbl = d3.max(data, d => String(d.x||'').length) || 6;
        const margin = {top:12, right:20, bottom:38, left:Math.min(160, Math.max(72, Math.ceil(maxLbl * 6.8 + 22)))};
        const w = W - margin.left - margin.right;
        const rowStep = 26;
        const h = Math.max(data.length * rowStep, 60);

        const svg = container.append('svg').attr('width', W).attr('height', h + margin.top + margin.bottom);
        const g = svg.append('g').attr('transform', 'translate('+margin.left+','+margin.top+')');

        const y = d3.scaleBand().domain(data.map(d=>d.x)).range([0,h]).padding(0.15);

        let vMin = 0, vMax = 0;
        let stacked = null;
        if(mode === 'stacked') {
            const stack = d3.stack().keys(keys).order(d3.stackOrderNone).offset(d3.stackOffsetDiverging);
            stacked = stack(data);
            stacked.forEach(layer => layer.forEach(d => { vMin = Math.min(vMin,d[0],d[1]); vMax = Math.max(vMax,d[0],d[1]); }));
        } else {
            data.forEach(d => keys.forEach(k => { vMin = Math.min(vMin,d[k]||0); vMax = Math.max(vMax,d[k]||0); }));
        }

        let x;
        if(logscale) {
            const lo = vMax > 0 ? (vMin > 0 ? vMin : vMax/1e6) : 1e-6;
            x = d3.scaleLog().domain([lo, vMax > 0 ? vMax : 1]).range([0,w]).clamp(true);
        } else {
            const vPad = (vMax - vMin) * 0.08 || 1;
            x = d3.scaleLinear().domain([vMin - (vMin<0?vPad:0), vMax + vPad]).range([0,w]);
        }
        const xFmt = window.__mem_core.uniformTickFormat(x.ticks(6));
        const barBase = logscale ? x.range()[0] : x(0);
        const barX = v => logscale ? Math.min(barBase, x(v)) : Math.min(x(0), x(v));
        const barW = v => logscale ? Math.abs(x(v) - barBase) : Math.abs(x(v) - x(0));

        g.append('g').attr('class','grid').attr('transform','translate(0,'+h+')')
            .call(d3.axisBottom(x).tickSize(-h).tickFormat(''));

        if(mode === 'stacked') {
            g.selectAll('.layer').data(stacked).join('g').attr('class','layer')
                .attr('fill', (d,i) => seriesColor(series[i].color))
                .selectAll('rect').data(d => d).join('rect')
                .attr('y', d => y(d.data.x))
                .attr('x', d => x(Math.min(d[0], d[1])))
                .attr('width', d => Math.abs(x(d[0]) - x(d[1])))
                .attr('height', y.bandwidth());
        } else {
            const y1 = d3.scaleBand().domain(keys).range([0, y.bandwidth()]).padding(0.05);
            g.selectAll('.group').data(data).join('g').attr('class','group')
                .attr('transform', d => 'translate(0,'+y(d.x)+')')
                .selectAll('rect').data(d => keys.map(k => ({key:k, val:d[k]||0})))
                .join('rect')
                .attr('y', d => y1(d.key))
                .attr('x', d => barX(d.val))
                .attr('width', d => barW(d.val))
                .attr('height', y1.bandwidth())
                .attr('fill', d => seriesColor(series.find(s=>s.key===d.key).color));
        }

        // Zero line (vertical) — omitted on a log scale (no zero)
        if(!logscale) {
            g.append('line').attr('x1',x(0)).attr('x2',x(0)).attr('y1',0).attr('y2',h)
                .attr('class','zero-line').attr('stroke-width',0.95);
        }

        const _axBx = d3.axisBottom(x).ticks(6).tickSize(tickSz).tickSizeOuter(0);
        if(!logscale) _axBx.tickFormat(xFmt);
        g.append('g').attr('class','axis').attr('transform','translate(0,'+h+')').call(_axBx);
        g.append('g').attr('class','axis')
            .call(d3.axisLeft(y).tickSize(tickSz).tickSizeOuter(0).tickFormat(d => d.length > 20 ? d.slice(0,18)+'…' : d));
        window.__mem_core.drawBoxFrame(g, w, h, x, null, frame);

$(_axis_labels_js(xlabel, ylabel; yl_y="-(margin.left-14)"))

        // External bottom legend (shared width-aware engine, PLT-16)
        if(series.length > 1) {
            const legY = h + ($(_json(xlabel)) ? 42 : 28);
            const legH = window.__mem_core.legend(g, series.map(s => ({label:s.name, color:s.color, type:'rect'})), w, 0, legY);
            svg.attr('height', h + margin.top + margin.bottom + legH + 4);
        }

        // Tooltip (per y-band)
        svg.append('rect').attr('width',W).attr('height',h+margin.top+margin.bottom)
            .attr('fill','none').attr('pointer-events','all')
            .on('mousemove', function(evt) {
                const [,my] = d3.pointer(evt, g.node());
                const cats = y.domain();
                const idx = Math.min(Math.max(0,Math.floor(my / (h / cats.length))), cats.length-1);
                const d = data[idx];
                if(!d) return;
                let html = '<b>'+d.x+'</b>';
                series.forEach(s => { if(d[s.key]!==undefined) html += '<br>'+s.name+': '+fmt(d[s.key]); });
                showTip(evt, html);
            })
            .on('mouseout', hideTip);
        return;
    }

    // ---- Vertical (default): categories on the x-band, values on y ---------
    let yMin = 0, yMax = 0, stacked = null;
    if(mode === 'stacked') {
        const stack = d3.stack().keys(keys).order(d3.stackOrderNone).offset(d3.stackOffsetDiverging);
        stacked = stack(data);
        stacked.forEach(layer => layer.forEach(d => {
            yMin = Math.min(yMin, d[0], d[1]);
            yMax = Math.max(yMax, d[0], d[1]);
        }));
    } else {
        data.forEach(d => keys.forEach(k => {
            yMin = Math.min(yMin, d[k]||0);
            yMax = Math.max(yMax, d[k]||0);
        }));
    }
    const yPad = (yMax - yMin) * 0.08 || 1;
    const yDomV = logscale ?
        [yMax>0?(yMin>0?yMin:yMax/1e6):1e-6, yMax>0?yMax:1] :
        [yMin - (yMin < 0 ? yPad : 0), yMax + yPad];
    const _yPreV = (logscale ? d3.scaleLog() : d3.scaleLinear()).domain(yDomV).range([240, 0]);
    const _yTV = _yPreV.ticks(6);
    const yFmtV = window.__mem_core.uniformTickFormat(_yTV);
    const margin = {top:12, right:16, bottom:38, left:window.__mem_core.leftMargin(_yTV, yFmtV, 54)};
    const w = W - margin.left - margin.right;
    const h = Math.min(w * 0.6, 250);

    const svg = container.append('svg').attr('width', W).attr('height', h + margin.top + margin.bottom);
    const g = svg.append('g').attr('transform', 'translate('+margin.left+','+margin.top+')');

    const x = d3.scaleBand().domain(data.map(d=>d.x)).range([0,w]).padding(0.15);
    const y = (logscale ? d3.scaleLog().clamp(true) : d3.scaleLinear()).domain(yDomV).range([h, 0]);

    if(mode === 'stacked') {
        g.append('g').attr('class','grid').call(d3.axisLeft(y).tickSize(-w).tickFormat(''));
        g.selectAll('.layer').data(stacked).join('g').attr('class','layer')
            .attr('fill', (d,i) => seriesColor(series[i].color))
            .selectAll('rect').data(d => d).join('rect')
            .attr('x', d => x(d.data.x))
            .attr('y', d => y(Math.max(d[0], d[1])))
            .attr('height', d => Math.abs(y(d[0]) - y(d[1])))
            .attr('width', x.bandwidth());
    } else {
        const yBase = logscale ? y.range()[0] : y(0);
        const x1 = d3.scaleBand().domain(keys).range([0, x.bandwidth()]).padding(0.05);

        g.append('g').attr('class','grid').call(d3.axisLeft(y).tickSize(-w).tickFormat(''));
        g.selectAll('.group').data(data).join('g').attr('class','group')
            .attr('transform', d => 'translate('+x(d.x)+',0)')
            .selectAll('rect').data(d => keys.map(k => ({key:k, val:d[k]||0})))
            .join('rect')
            .attr('x', d => x1(d.key))
            .attr('y', d => logscale ? (d.val>0?y(d.val):h) : y(Math.max(0, d.val)))
            .attr('height', d => logscale ? Math.max(0,yBase-y(Math.max(d.val,y.domain()[0]))) : Math.abs(y(0) - y(d.val)))
            .attr('width', x1.bandwidth())
            .attr('fill', d => seriesColor(series.find(s=>s.key===d.key).color));
    }

    if(!logscale) {
        g.append('line').attr('x1',0).attr('x2',w)
            .attr('y1',y(0)).attr('y2',y(0))
            .attr('class','zero-line').attr('stroke-width',0.95);
    }

    g.append('g').attr('class','axis').attr('transform','translate(0,'+h+')')
        .call(d3.axisBottom(x).tickValues(x.domain().filter((d,i) =>
            i % Math.max(1,Math.floor(data.length/8)) === 0)).tickSize(tickSz).tickSizeOuter(0));
    const _axLy = d3.axisLeft(y).ticks(6).tickSize(tickSz).tickSizeOuter(0);
    if(!logscale) _axLy.tickFormat(yFmtV);
    g.append('g').attr('class','axis').call(_axLy);
    window.__mem_core.drawBoxFrame(g, w, h, null, y, frame);

$(_axis_labels_js(xlabel, ylabel; yl_y="-(margin.left-14)"))

    // External bottom legend (shared width-aware engine, PLT-16)
    if(series.length > 1) {
        const legY = h + ($(_json(xlabel)) ? 42 : 28);
        const legH = window.__mem_core.legend(g, series.map(s => ({label:s.name, color:s.color, type:'rect'})), w, 0, legY);
        svg.attr('height', h + margin.top + margin.bottom + legH + 4);
    }

    // Tooltip
    svg.append('rect').attr('width',W).attr('height',h+margin.top+margin.bottom)
        .attr('fill','none').attr('pointer-events','all')
        .on('mousemove', function(evt) {
            const [mx] = d3.pointer(evt, g.node());
            const bands = x.domain();
            const idx = Math.min(Math.floor(mx / (w / bands.length)), bands.length-1);
            const d = data[Math.max(0,idx)];
            if(!d) return;
            let html = '<b>'+d.x+'</b>';
            series.forEach(s => { if(d[s.key]!==undefined) html += '<br>'+s.name+': '+fmt(d[s.key]); });
            showTip(evt, html);
        })
        .on('mouseout', hideTip);
})();
"""
    raw_d = _parse_plot_json(data_json)
    dvec = raw_d isa AbstractVector ? raw_d : Any[]
    s_specs = _pj_series(series_json)
    cats = String[_pj_str(get(d, "x", ""), "") for d in dvec]
    vals = Matrix{Float64}(undef, length(dvec), length(s_specs))
    for i in eachindex(dvec), j in eachindex(s_specs)
        vals[i, j] = _pj_float(get(dvec[i], s_specs[j].key, 0.0), 0.0)
    end
    spec = _BarPanelSpec(id, cats, s_specs, vals, Symbol(mode), Symbol(orientation),
                         logscale, xlabel, ylabel, eff_frame)
    return _RenderedJS(js, spec)
end

# =============================================================================
# Heatmap Chart Renderer
# =============================================================================

"""
Generate D3.js code for a color-coded heatmap matrix with a **mandatory color-scale
legend** (plotrule Heatmaps).

- `data_json`: JSON array of {x, y, v} objects (v can be null for missing)
- `row_labels_json`: JSON array of row label strings
- `col_labels_json`: JSON array of column label strings
- `color_domain`: `nothing` (data-driven — see `scale`) or an explicit `[min, max]`.
- `scale`: `:sequential` (single-hue `_PLOT_SEQUENTIAL` ramp, for **nonnegative**
  matrices — Leontief, multipliers) or `:diverging` (`_PLOT_DIVERGING`, symmetric
  around `midpoint` for **signed** data — z-scores, signed covariances). When
  `color_domain === nothing` and `scale=:diverging`, the domain is forced symmetric
  `[midpoint-m, midpoint+m]` with `m = max|v|`; sequential uses the data `[min,max]`.
- `midpoint`: the neutral center for a diverging scale (default 0).
- `best_cell_json`: `"null"` or `{"x":<col label>,"y":<row label>}` — outlines that
  cell and stars it (the ARIMA IC-grid optimum; plotrule PLT-25 consumer).
- `tip_label`: tooltip x-prefix (domain-agnostic, plotrule A2); defaults to `xlabel`
  when empty, empty ⇒ no prefix (kills the leaked "Period" noun).
"""
function _render_heatmap_js(id::String, data_json::String,
                            row_labels_json::String, col_labels_json::String;
                            xlabel::String="", ylabel::String="", tip_label::String="",
                            color_domain::Union{Nothing,Vector{<:Real}}=nothing,
                            scale::Symbol=:diverging, midpoint::Real=0,
                            best_cell_json::String="null")
    scale in (:sequential, :diverging) ||
        throw(ArgumentError("scale must be :sequential or :diverging, got :$scale"))
    tip = isempty(tip_label) ? xlabel : tip_label
    provided = color_domain === nothing ? "null" :
        "[$(_json(float(color_domain[1]))), $(_json(float(color_domain[2])))]"
    js = """
(function() {
    const data = $(data_json);
    const rowLabels = $(row_labels_json);
    const colLabels = $(col_labels_json);
    const tipLabel = $(_json(tip));
    const scaleType = $(_json(String(scale)));
    const midpoint = $(_json(float(midpoint)));
    const providedDomain = $(provided);
    const bestCell = $(best_cell_json);

    const container = d3.select('#$(id)');
    const W = Math.max(container.node().clientWidth - 24, 280);
    const maxLabelW = 120;
    const legendPad = 74;                       // reserve room for the gradient legend
    const margin = {top:10, right:legendPad, bottom:35, left: maxLabelW};
    const w = W - margin.left - margin.right;
    const cellH = Math.max(Math.min(18, 250 / rowLabels.length), 8);
    const h = cellH * rowLabels.length;

    const svg = container.append('svg').attr('width', W).attr('height', h + margin.top + margin.bottom);
    const g = svg.append('g').attr('transform', 'translate('+margin.left+','+margin.top+')');

    const x = d3.scaleBand().domain(colLabels).range([0, w]).padding(0.02);
    const y = d3.scaleBand().domain(rowLabels).range([0, h]).padding(0.02);

    // Data-driven domain (unless the caller supplied one). Diverging ⇒ symmetric
    // around `midpoint`; sequential ⇒ the data [min,max] (plotrule Heatmaps rule 3).
    const finite = data.map(d => d.v).filter(v => v !== null && v !== undefined);
    let cmin, cmax;
    if(providedDomain !== null) {
        cmin = providedDomain[0]; cmax = providedDomain[1];
    } else if(scaleType === 'diverging') {
        const m = (d3.max(finite.map(Math.abs)) || 1);
        cmin = midpoint - m; cmax = midpoint + m;
    } else {
        cmin = (finite.length ? d3.min(finite) : 0);
        cmax = (finite.length ? d3.max(finite) : 1);
        if(cmin === cmax) { cmin -= 0.5; cmax += 0.5; }
    }
    const interp = scaleType === 'sequential' ?
        d3.interpolate$(_PLOT_SEQUENTIAL) : (t => d3.interpolate$(_PLOT_DIVERGING)(1 - t));
    const color = d3.scaleSequential(interp).domain([cmin, cmax]);
    const grey = '#d9d9d9';

    g.selectAll('rect.cell').data(data).join('rect').attr('class','cell')
        .attr('x', d => x(d.x))
        .attr('y', d => y(d.y))
        .attr('width', x.bandwidth())
        .attr('height', y.bandwidth())
        .attr('fill', d => d.v === null ? grey : color(Math.max(cmin, Math.min(cmax, d.v))))
        .attr('rx', 1)
        .on('mouseover', function(evt, d) {
            const val = d.v === null ? 'Missing' : fmt(d.v);
            showTip(evt, '<b>'+d.y+'</b><br>'+(tipLabel ? tipLabel+' ' : '')+d.x+': '+val);
        })
        .on('mouseout', hideTip);

    // Best-cell marker (border + star) — highlights the optimum (e.g. min-BIC).
    if(bestCell !== null) {
        g.append('rect').attr('x', x(bestCell.x)).attr('y', y(bestCell.y))
            .attr('width', x.bandwidth()).attr('height', y.bandwidth())
            .attr('fill','none').attr('stroke','var(--mem-alert)').attr('stroke-width',2.5).attr('rx',1);
        g.append('text').attr('x', x(bestCell.x)+x.bandwidth()/2)
            .attr('y', y(bestCell.y)+y.bandwidth()/2+4).attr('text-anchor','middle')
            .attr('font-size','12px').attr('fill','var(--mem-alert)').attr('pointer-events','none').text('★');
    }

    // Axes
    g.append('g').attr('class','axis').attr('transform','translate(0,'+h+')')
        .call(d3.axisBottom(x).tickValues(colLabels.filter((d,i) =>
            i % Math.max(1, Math.floor(colLabels.length/10)) === 0)));
    g.append('g').attr('class','axis')
        .call(d3.axisLeft(y).tickFormat(d => d.length > 20 ? d.slice(0,18)+'..' : d));

$(_axis_labels_js(xlabel, ylabel; yl_y="-maxLabelW+10"))

    // Color-scale legend: vertical gradient bar (min/mid/max ticks) + missing swatch
    const legW = 12, legH = Math.max(Math.min(h, 150), 40);
    const legX = w + 20;
    const defs = svg.append('defs');
    const gradId = 'grad_$(id)';
    const grad = defs.append('linearGradient').attr('id', gradId)
        .attr('x1','0%').attr('y1','100%').attr('x2','0%').attr('y2','0%');   // bottom=cmin, top=cmax
    const nstop = 12;
    for(let s = 0; s <= nstop; s++) {
        const tt = s / nstop;
        grad.append('stop').attr('offset', (tt*100)+'%')
            .attr('stop-color', color(cmin + tt*(cmax - cmin)));
    }
    g.append('rect').attr('class','legend-gradient')
        .attr('x', legX).attr('y', 0).attr('width', legW).attr('height', legH)
        .attr('fill', 'url(#'+gradId+')').attr('stroke','#ccc').attr('stroke-width',0.5);
    const legScale = d3.scaleLinear().domain([cmin, cmax]).range([legH, 0]);
    [cmin, (cmin+cmax)/2, cmax].forEach(tv => {
        g.append('text').attr('x', legX + legW + 4).attr('y', legScale(tv)+3)
            .attr('class','plot-note').attr('font-size','9px').text(fmt(tv));
    });
    // Missing swatch + legend entry (plotrule Heatmaps rule 2)
    g.append('rect').attr('x', legX).attr('y', legH + 14).attr('width', 10).attr('height', 10)
        .attr('fill', grey).attr('stroke','#ccc').attr('stroke-width',0.5);
    g.append('text').attr('x', legX + 14).attr('y', legH + 23)
        .attr('class','plot-note').attr('font-size','9px').text('missing');
})();
"""
    raw_rl = _parse_plot_json(row_labels_json)
    rlabels = raw_rl isa AbstractVector ? String[_pj_str(s) for s in raw_rl] : String[]
    raw_cl = _parse_plot_json(col_labels_json)
    clabels = raw_cl isa AbstractVector ? String[_pj_str(s) for s in raw_cl] : String[]
    rmap = Dict(rlabels[i] => i for i in eachindex(rlabels))
    cmap = Dict(clabels[j] => j for j in eachindex(clabels))
    vals = fill(NaN, length(rlabels), length(clabels))
    raw_d = _parse_plot_json(data_json)
    if raw_d isa AbstractVector
        for d in raw_d
            d isa AbstractDict || continue
            ri = get(rmap, _pj_str(get(d, "y", ""), ""), 0)
            ci = get(cmap, _pj_str(get(d, "x", ""), ""), 0)
            (ri > 0 && ci > 0) && (vals[ri, ci] = _pj_float(get(d, "v", nothing)))
        end
    end
    cdom = color_domain === nothing ? nothing : (Float64(color_domain[1]), Float64(color_domain[2]))
    bc_s = strip(best_cell_json)
    bcell = nothing
    if !isempty(bc_s) && bc_s != "null"
        bc = _parse_plot_json(bc_s)
        if bc isa AbstractDict
            bcell = (_pj_str(get(bc, "x", ""), ""), _pj_str(get(bc, "y", ""), ""))
        end
    end
    spec = _HeatmapPanelSpec(id, rlabels, clabels, vals, scale, Float64(midpoint),
                             cdom, bcell, xlabel, ylabel)
    return _RenderedJS(js, spec)
end

# =============================================================================
# Scatter Chart Renderer (relocated from did.jl — plotrule A1; PLT-19)
# =============================================================================

"""
Generate D3.js code for a scatter plot with color-coded groups, reference lines,
sloped data-coordinate line overlays, and reference shapes.

- `id`: SVG container element ID
- `data_json`: JSON array of {x, y, group} data points
- `groups_json`: JSON array of {name, color} group configs
- `ref_lines_json`: JSON array of {value, color, dash, axis} reference lines
  (`axis`: "x" (vertical at x(value)) or "y" (default, horizontal at y(value)))
- `line_overlays_json`: JSON array of sloped segments {x1, y1, x2, y2, color, dash}
  in **data coordinates**, mapped through this renderer's own x/y scales — used for
  OLS / Q-Q 45° fit lines with no second IIFE / scale re-derivation (plotrule A4).
- `curve_overlays_json`: JSON array of fitted-curve overlays
  `{points:[{x,y,lo,hi}], color, dash, band, alpha}` in **data coordinates** — a
  polyline through `(x,y)` plus (when `band` is true) a shaded `[lo,hi]` ribbon,
  both mapped through this renderer's own scales. Replaces the old np-overlay
  scale-clone (plotrule A1/A4); used by the nonparametric-fit / kernel-regression views.
- `ref_shapes_json`: JSON array of {type:"circle", cx, cy, r, color, dash} in data
  coordinates, drawn as an ellipse through the independent x/y scales (e.g. the unit
  circle for inverse-root / stability plots).
- `integer_x`: force integer x-axis ticks (PLT-17).
- `xlabel`, `ylabel`: axis labels

Big-N: `data` exceeding ~2000 points is subsampled to ≤2000 marks with a visible
on-figure note (plotrule C7 / Robustness "Huge N").
"""
function _render_scatter_js(id::String, data_json::String, groups_json::String;
                            ref_lines_json::String="[]",
                            line_overlays_json::String="[]",
                            curve_overlays_json::String="[]",
                            ref_shapes_json::String="[]",
                            integer_x::Bool=false,
                            aspect::Symbol=:auto, frame::Symbol=:open,
                            xlabel::String="", ylabel::String="")
    xaxis_js = _xaxis_js("null", integer_x; auto_expr="ticks(8)")
    js = """
(function() {
    const data = $(data_json);
    const groups = $(groups_json);
    const refLines = $(ref_lines_json);
    const lineOverlays = $(line_overlays_json);
    const curveOverlays = $(curve_overlays_json);
    const refShapes = $(ref_shapes_json);
    const aspect = $(_json(String(aspect)));
    const frame = $(_json(String(frame)));
    const tickSz = frame === 'box' ? -3.5 : 4;

    // Big-N cap: subsample the drawn MARKS to <= 2000 (plotrule C7 / Robustness
    // "Huge N"); domains still span the full `data` so nothing is clipped.
    const CAP = 2000;
    let drawn = data, subN = 0;
    if(data.length > CAP) {
        const step = Math.ceil(data.length / CAP);
        drawn = data.filter((_, i) => i % step === 0);
        subN = data.length;
    }

    // Domains — include ref-lines, overlay endpoints and shape bounds so nothing clips
    const xVals = data.map(d => d.x).filter(v => v !== null);
    const yVals = data.map(d => d.y).filter(v => v !== null);
    refLines.forEach(r => { if(r.axis === 'x') xVals.push(r.value); else yVals.push(r.value); });
    lineOverlays.forEach(o => { xVals.push(o.x1, o.x2); yVals.push(o.y1, o.y2); });
    curveOverlays.forEach(c => (c.points||[]).forEach(pt => {
        if(pt.x !== null) xVals.push(pt.x);
        if(pt.y !== null) yVals.push(pt.y);
        if(c.band) { if(pt.lo !== null && pt.lo !== undefined) yVals.push(pt.lo);
                     if(pt.hi !== null && pt.hi !== undefined) yVals.push(pt.hi); }
    }));
    refShapes.forEach(s => { if(s.type === 'circle') { xVals.push(s.cx - s.r, s.cx + s.r); yVals.push(s.cy - s.r, s.cy + s.r); } });

    const xExt = d3.extent(xVals);
    const yExt = d3.extent(yVals);
    let xDom, yDom;
    if(aspect === 'equal') {
        const x0 = xExt[0] === undefined ? -1 : xExt[0], x1 = xExt[1] === undefined ? 1 : xExt[1];
        const y0 = yExt[0] === undefined ? -1 : yExt[0], y1 = yExt[1] === undefined ? 1 : yExt[1];
        const cx = 0.5 * (x0 + x1), cy = 0.5 * (y0 + y1);
        const span = Math.max(x1 - x0, y1 - y0) * 1.16 || 2.2;
        const half = span * 0.5;
        xDom = [cx - half, cx + half];
        yDom = [cy - half, cy + half];
    } else {
        const xPad = (xExt[1] - xExt[0]) * 0.08 || 1;
        const yPad = (yExt[1] - yExt[0]) * 0.08 || 0.01;
        xDom = [xExt[0] - xPad, xExt[1] + xPad];
        yDom = [yExt[0] - yPad, yExt[1] + yPad];
    }

    const container = d3.select('#$(id)');
    const W = Math.max(container.node().clientWidth - 24, 280);
    const _yPre = d3.scaleLinear().domain(yDom).range([240, 0]);
    const _yT = _yPre.ticks(6);
    const yFmt = window.__mem_core.uniformTickFormat(_yT);
    const margin = {top:12, right:16, bottom:38, left:window.__mem_core.leftMargin(_yT, yFmt, 54)};
    const rawW = W - margin.left - margin.right;
    const w = aspect === 'equal' ? Math.max(180, Math.min(rawW, 300)) : rawW;
    const h = aspect === 'equal' ? w : Math.min(w * 0.6, 250);
    const xShift = aspect === 'equal' ? Math.max(0, (rawW - w) / 2) : 0;

    const svg = container.append('svg').attr('width', W).attr('height', h + margin.top + margin.bottom);
    const g = svg.append('g').attr('transform', 'translate('+(margin.left+xShift)+','+margin.top+')');

    const x = d3.scaleLinear().domain(xDom).range([0, w]);
    const y = d3.scaleLinear().domain(yDom).range([h, 0]);

    // Grid
    g.append('g').attr('class','grid').call(d3.axisLeft(y).tickSize(-w).tickFormat(''));

    // Reference lines (axis:"x" → vertical; axis:"y" (default) → horizontal)
    refLines.forEach(r => {
        if(r.axis === 'x') {
            g.append('line').attr('x1', x(r.value)).attr('x2', x(r.value))
                .attr('y1', 0).attr('y2', h)
                .attr('stroke', seriesColor(r.color || '#999')).attr('stroke-width', 1)
                .attr('stroke-dasharray', r.dash || '4,3');
        } else {
            g.append('line').attr('x1', 0).attr('x2', w)
                .attr('y1', y(r.value)).attr('y2', y(r.value))
                .attr('stroke', seriesColor(r.color || '#999')).attr('stroke-width', 1)
                .attr('stroke-dasharray', r.dash || '4,3');
        }
    });

    // Reference shapes (data-coord circle → true 1:1 circle when aspect==='equal')
    refShapes.forEach(s => {
        if(s.type === 'circle') {
            g.append('ellipse')
                .attr('cx', x(s.cx)).attr('cy', y(s.cy))
                .attr('rx', Math.abs(x(s.cx + s.r) - x(s.cx)))
                .attr('ry', Math.abs(y(s.cy + s.r) - y(s.cy)))
                .attr('fill', 'none').attr('stroke', seriesColor(s.color || '#999'))
                .attr('stroke-width', 1).attr('stroke-dasharray', s.dash || '4,3');
        }
    });

    // Sloped line overlays (data coords → this renderer's own scales; A4, no scale-clone)
    lineOverlays.forEach(o => {
        g.append('line')
            .attr('x1', x(o.x1)).attr('y1', y(o.y1))
            .attr('x2', x(o.x2)).attr('y2', y(o.y2))
            .attr('stroke', seriesColor(o.color || 'var(--mem-alert)')).attr('stroke-width', 1.5)
            .attr('stroke-dasharray', o.dash || '');
    });

    // Build color map from groups
    const colorMap = {};
    groups.forEach(gr => { colorMap[gr.name] = gr.color; });

    // Scatter points (subsampled marks; C7)
    g.selectAll('circle').data(drawn).join('circle')
        .attr('cx', d => x(d.x))
        .attr('cy', d => y(d.y))
        .attr('r', 4.5)
        .attr('fill', d => seriesColor(colorMap[d.group] || '#999'))
        .attr('opacity', 0.8)
        .attr('stroke', 'var(--mem-panel-bg)')
        .attr('stroke-width', 0.6)
        .on('mouseover', function(evt, d) {
            d3.select(this).attr('r', 6.5).attr('opacity', 1);
            showTip(evt, '<b>'+d.group+'</b><br>x: '+fmt(d.x)+'<br>y: '+fmt(d.y));
        })
        .on('mouseout', function() {
            d3.select(this).attr('r', 4.5).attr('opacity', 0.8);
            hideTip();
        });

    // Fitted-curve overlays (data coords → own scales; A4). Optional [lo,hi] band
    // drawn first, the fit polyline on top.
    curveOverlays.forEach(c => {
        const pts = c.points || [];
        if(c.band) {
            const area = d3.area().x(d => x(d.x))
                .y0(d => y(d.lo !== null && d.lo !== undefined ? d.lo : d.y))
                .y1(d => y(d.hi !== null && d.hi !== undefined ? d.hi : d.y))
                .defined(d => d.lo !== null && d.lo !== undefined && d.hi !== null && d.hi !== undefined);
            g.append('path').datum(pts).attr('d', area)
                .attr('fill', seriesColor(c.color || 'var(--mem-series-2)')).attr('opacity', c.alpha || 0.16);
        }
        const line = d3.line().x(d => x(d.x)).y(d => y(d.y)).defined(d => d.y !== null);
        g.append('path').datum(pts).attr('d', line)
            .attr('fill', 'none').attr('stroke', seriesColor(c.color || 'var(--mem-series-2)'))
            .attr('stroke-width', 2.0).attr('stroke-dasharray', c.dash || '');
    });

    // Axes
    $(xaxis_js)
    g.append('g').attr('class','axis').call(d3.axisLeft(y).ticks(6).tickFormat(yFmt).tickSize(tickSz).tickSizeOuter(0));
    window.__mem_core.drawBoxFrame(g, w, h, x, y, frame);

$(_axis_labels_js(xlabel, ylabel; yl_y="-(margin.left-14)"))

    // External bottom legend — group swatches, width-aware shared engine (PLT-16)
    if(groups.length > 1) {
        const legY = h + ($(_json(xlabel)) ? 42 : 28);
        const legH = window.__mem_core.legend(g, groups.map(gr => ({label:gr.name, color:gr.color, type:'circle'})), w, 8, legY);
        svg.attr('height', h + margin.top + margin.bottom + legH + 4);
    }

    // Big-N subsample note (C7)
    if(subN > 0) {
        g.append('text').attr('x', w).attr('y', -2).attr('text-anchor','end')
            .attr('class','plot-note').attr('font-size','9px')
            .text('showing '+drawn.length+' of '+subN+' points');
    }
})();
"""
    raw_d = _parse_plot_json(data_json)
    dvec = raw_d isa AbstractVector ? raw_d : Any[]
    xs = Float64[_pj_float(get(d, "x", nothing)) for d in dvec]
    ys = Float64[_pj_float(get(d, "y", nothing)) for d in dvec]
    grps = String[_pj_str(get(d, "group", ""), "") for d in dvec]
    gspecs = _pj_series(groups_json)
    raw_lo = _parse_plot_json(line_overlays_json)
    lov = _LineOverlaySpec[]
    if raw_lo isa AbstractVector
        for o in raw_lo
            o isa AbstractDict || continue
            push!(lov, _LineOverlaySpec(
                _pj_float(get(o, "x1", 0.0), 0.0), _pj_float(get(o, "y1", 0.0), 0.0),
                _pj_float(get(o, "x2", 0.0), 0.0), _pj_float(get(o, "y2", 0.0), 0.0),
                _pj_str(get(o, "color", _PLOT_ALERT), _PLOT_ALERT),
                _pj_str(get(o, "dash", ""), "")))
        end
    end
    raw_co = _parse_plot_json(curve_overlays_json)
    cov = _CurveOverlaySpec[]
    if raw_co isa AbstractVector
        for c in raw_co
            c isa AbstractDict || continue
            pts = get(c, "points", Any[])
            pts isa AbstractVector || continue
            cxs = Float64[_pj_float(get(p, "x", nothing)) for p in pts]
            cys = Float64[_pj_float(get(p, "y", nothing)) for p in pts]
            clos = Float64[_pj_float(get(p, "lo", nothing)) for p in pts]
            chis = Float64[_pj_float(get(p, "hi", nothing)) for p in pts]
            push!(cov, _CurveOverlaySpec(
                cxs, cys, clos, chis,
                _pj_str(get(c, "color", _PLOT_SERIES[2]), _PLOT_SERIES[2]),
                _pj_str(get(c, "dash", ""), ""),
                _pj_bool(get(c, "band", false)),
                _pj_float(get(c, "alpha", 0.16), 0.16)))
        end
    end
    raw_rs = _parse_plot_json(ref_shapes_json)
    rsh = _RefShapeSpec[]
    if raw_rs isa AbstractVector
        for s in raw_rs
            s isa AbstractDict || continue
            push!(rsh, _RefShapeSpec(
                Symbol(_pj_str(get(s, "type", "circle"), "circle")),
                _pj_float(get(s, "cx", 0.0), 0.0), _pj_float(get(s, "cy", 0.0), 0.0),
                _pj_float(get(s, "r", 1.0), 1.0),
                _pj_str(get(s, "color", "#999"), "#999"),
                _pj_str(get(s, "dash", "4,3"), "4,3")))
        end
    end
    spec = _ScatterPanelSpec(id, xs, ys, grps, gspecs, _pj_ref_lines(ref_lines_json),
                             lov, cov, rsh, integer_x, aspect, xlabel, ylabel, frame)
    return _RenderedJS(js, spec)
end

# =============================================================================
# Vertical Bar Renderer (bars from baseline=0; relocated from spectral.jl — A1; PLT-19)
# =============================================================================

"""
Generate D3.js code for a vertical bar chart with bars drawn from baseline=0, plus
optional horizontal reference lines (e.g. ACF ±CI bounds).

- `id`: SVG container element ID
- `data_json`: JSON array of {x, y} data points
- `bar_color`: bar fill color
- `ref_lines_json`: JSON array of {value, color, dash} horizontal reference lines
- `tip_label`: tooltip x-prefix (domain-agnostic, plotrule A2); defaults to `xlabel`
  when empty, empty ⇒ no prefix (kills the leaked "Lag" noun).
- `integer_x`: force integer x-axis ticks (lag/horizon axes — no tick at lag 2.5; PLT-17)
- `xlabel`, `ylabel`: axis labels
"""
function _render_vbar_js(id::String, data_json::String;
                         bar_color::String=_PLOT_SERIES[1],
                         ref_lines_json::String="[]", tip_label::String="",
                         integer_x::Bool=false, frame::Symbol=:box,
                         xlabel::String="", ylabel::String="")
    tip = isempty(tip_label) ? xlabel : tip_label
    xaxis_js = _xaxis_js("null", integer_x; auto_expr="ticks(Math.min(xVals.length, 10))")
    js = """
(function() {
    const data = $(data_json);
    const refLines = $(ref_lines_json);
    const tipLabel = $(_json(tip));
    const frame = $(_json(String(frame)));
    const tickSz = frame === 'box' ? -3.5 : 4;

    const xVals = data.map(d => d.x);
    const yVals = data.map(d => d.y);
    refLines.forEach(r => yVals.push(r.value));
    yVals.push(0);

    const xExt = d3.extent(xVals);
    const xPad = xVals.length > 1 ? (xVals[1] - xVals[0]) * 0.5 : 0.5;
    const yExt = d3.extent(yVals);
    const yPad = (yExt[1] - yExt[0]) * 0.08 || 0.1;
    const yDom = [yExt[0] - yPad, yExt[1] + yPad];

    const container = d3.select('#$(id)');
    const W = Math.max(container.node().clientWidth - 24, 280);
    const _yPre = d3.scaleLinear().domain(yDom).range([240, 0]);
    const _yT = _yPre.ticks(6);
    const yFmt = window.__mem_core.uniformTickFormat(_yT);
    const margin = {top:12, right:16, bottom:38, left:window.__mem_core.leftMargin(_yT, yFmt, 54)};
    const w = W - margin.left - margin.right;
    const h = Math.min(w * 0.6, 250);

    const svg = container.append('svg').attr('width', W).attr('height', h + margin.top + margin.bottom);
    const g = svg.append('g').attr('transform', 'translate('+margin.left+','+margin.top+')');

    const x = d3.scaleLinear().domain([xExt[0] - xPad, xExt[1] + xPad]).range([0, w]);
    const y = d3.scaleLinear().domain(yDom).range([h, 0]);

    // Grid
    g.append('g').attr('class','grid').call(d3.axisLeft(y).tickSize(-w).tickFormat(''));

    // Zero line
    g.append('line').attr('x1',0).attr('x2',w)
        .attr('y1',y(0)).attr('y2',y(0))
        .attr('class','zero-line').attr('stroke-width',0.95);

    // Reference lines (CI bounds)
    refLines.forEach(r => {
        g.append('line').attr('x1',0).attr('x2',w)
            .attr('y1',y(r.value)).attr('y2',y(r.value))
            .attr('stroke',seriesColor(r.color||'var(--mem-alert)')).attr('stroke-width',1)
            .attr('stroke-dasharray',r.dash||'5,4');
    });

    // Bars
    const barW = Math.max(1, Math.min(6, w / data.length * 0.6));
    data.forEach(d => {
        const yTop = d.y >= 0 ? y(d.y) : y(0);
        const yBot = d.y >= 0 ? y(0) : y(d.y);
        g.append('rect')
            .attr('x', x(d.x) - barW/2)
            .attr('y', yTop)
            .attr('width', barW)
            .attr('height', Math.max(0.5, yBot - yTop))
            .attr('fill', seriesColor('$(bar_color)'))
            .attr('opacity', 0.85);
    });

    // Axes
    $(xaxis_js)
    g.append('g').attr('class','axis').call(d3.axisLeft(y).ticks(6).tickFormat(yFmt).tickSize(tickSz).tickSizeOuter(0));
    window.__mem_core.drawBoxFrame(g, w, h, x, y, frame);

$(_axis_labels_js(xlabel, ylabel; yl_y="-(margin.left-14)"))

    // Tooltip
    svg.append('rect').attr('width',W).attr('height',h+margin.top+margin.bottom)
        .attr('fill','none').attr('pointer-events','all')
        .on('mousemove', function(evt) {
            const [mx] = d3.pointer(evt, g.node());
            const x0 = x.invert(mx);
            const idx = d3.minIndex(data, d => Math.abs(d.x - x0));
            const d = data[idx];
            showTip(evt, '<b>'+(tipLabel ? tipLabel+' ' : '')+d.x+'</b><br>Value: '+fmt(d.y));
        })
        .on('mouseout', hideTip);
})();
"""
    raw_d = _parse_plot_json(data_json)
    dvec = raw_d isa AbstractVector ? raw_d : Any[]
    xs = Float64[_pj_float(get(d, "x", nothing)) for d in dvec]
    ys = Float64[_pj_float(get(d, "y", nothing)) for d in dvec]
    spec = _VBarPanelSpec(id, xs, ys, bar_color, _pj_ref_lines(ref_lines_json),
                          integer_x, xlabel, ylabel, frame)
    return _RenderedJS(js, spec)
end

# =============================================================================
# Histogram Renderer (contiguous linear-x bins + optional density overlay; PLT-19)
# =============================================================================

"""
Generate D3.js code for a histogram: contiguous linear-x bins with an optional
density-curve overlay (KDE / fitted normal) and reference lines.

- `id`: SVG container element ID
- `bins_json`: JSON array of {x0, x1, y} contiguous bins (y = count or density)
- `series_json`: `[{name, color}, …]`; `series[0]` labels/colors the bars,
  `series[1]` (optional) labels/colors the density curve. Legend shown when >1.
- `density_json`: optional `[{x, d}, …]` overlay line
- `ref_lines_json`: `[{value, color, dash, axis}]` — `axis:"x"` (vertical, e.g. a
  mean / observed value) or `"y"` (horizontal). PLT-26/27 use `axis:"x"`.
- `xlabel`, `ylabel`: axis labels (`ylabel` default "Frequency")
"""
function _render_histogram_js(id::String, bins_json::String, series_json::String;
                              density_json::String="[]", ref_lines_json::String="[]",
                              frame::Symbol=:open,
                              xlabel::String="", ylabel::String="Frequency")
    js = """
(function() {
    const bins = $(bins_json);
    const series = $(series_json);
    const density = $(density_json);
    const refLines = $(ref_lines_json);
    const frame = $(_json(String(frame)));
    const tickSz = frame === 'box' ? -3.5 : 4;

    const xLo = d3.min(bins, d => d.x0);
    const xHi = d3.max(bins, d => d.x1);
    const yVals = [0];
    bins.forEach(d => { if(d.y !== null) yVals.push(d.y); });
    density.forEach(d => { if(d.d !== null) yVals.push(d.d); });
    refLines.forEach(r => { if((r.axis||'y') !== 'x' && r.value !== null) yVals.push(r.value); });
    const yMax = d3.max(yVals) || 1;
    const yDom = [0, yMax * 1.08];

    const container = d3.select('#$(id)');
    const W = Math.max(container.node().clientWidth - 24, 280);
    const _yPre = d3.scaleLinear().domain(yDom).range([240, 0]);
    const _yT = _yPre.ticks(6);
    const yFmt = window.__mem_core.uniformTickFormat(_yT);
    const margin = {top:12, right:16, bottom:38, left:window.__mem_core.leftMargin(_yT, yFmt, 54)};
    const w = W - margin.left - margin.right;
    const h = Math.min(w * 0.6, 250);

    const svg = container.append('svg').attr('width', W).attr('height', h + margin.top + margin.bottom);
    const g = svg.append('g').attr('transform', 'translate('+margin.left+','+margin.top+')');

    const x = d3.scaleLinear().domain([xLo !== undefined ? xLo : 0, xHi !== undefined ? xHi : 1]).range([0, w]);
    const y = d3.scaleLinear().domain(yDom).range([h, 0]);

    // Grid
    g.append('g').attr('class','grid').call(d3.axisLeft(y).tickSize(-w).tickFormat(''));

    // Bars (contiguous, no band gaps)
    const barColor = seriesColor((series[0] && series[0].color) || 'var(--mem-series-1)');
    g.selectAll('rect.bar').data(bins).join('rect').attr('class','bar')
        .attr('x', d => x(d.x0))
        .attr('y', d => y(d.y !== null ? d.y : 0))
        .attr('width', d => Math.max(0, x(d.x1) - x(d.x0)))
        .attr('height', d => Math.max(0, y(0) - y(d.y !== null ? d.y : 0)))
        .attr('fill', barColor).attr('opacity', 0.75)
        .on('mouseover', function(evt, d) {
            showTip(evt, '<b>['+fmt(d.x0)+', '+fmt(d.x1)+')</b><br>'+fmt(d.y));
        })
        .on('mouseout', hideTip);

    // Density overlay
    if(density.length > 0) {
        const dcolor = seriesColor((series[1] && series[1].color) || 'var(--mem-alert)');
        const dline = d3.line().x(d => x(d.x)).y(d => y(d.d)).defined(d => d.d !== null);
        g.append('path').datum(density).attr('d', dline)
            .attr('fill','none').attr('stroke', dcolor).attr('stroke-width', 1.8);
    }

    // Reference lines (axis:"x" → vertical; axis:"y" (default) → horizontal)
    refLines.forEach(r => {
        if((r.axis||'y') === 'x') {
            g.append('line').attr('x1',x(r.value)).attr('x2',x(r.value)).attr('y1',0).attr('y2',h)
                .attr('stroke',seriesColor(r.color||'#999')).attr('stroke-width',1).attr('stroke-dasharray',r.dash||'4,3');
        } else {
            g.append('line').attr('x1',0).attr('x2',w).attr('y1',y(r.value)).attr('y2',y(r.value))
                .attr('stroke',seriesColor(r.color||'#999')).attr('stroke-width',1).attr('stroke-dasharray',r.dash||'4,3');
        }
    });

    // Axes
    const xFmt = window.__mem_core.uniformTickFormat(x.ticks(8));
    g.append('g').attr('class','axis').attr('transform','translate(0,'+h+')').call(d3.axisBottom(x).ticks(8).tickFormat(xFmt).tickSize(tickSz).tickSizeOuter(0));
    g.append('g').attr('class','axis').call(d3.axisLeft(y).ticks(6).tickFormat(yFmt).tickSize(tickSz).tickSizeOuter(0));
    window.__mem_core.drawBoxFrame(g, w, h, x, y, frame);

$(_axis_labels_js(xlabel, ylabel; yl_y="-(margin.left-14)"))

    // External bottom legend (bars vs curve) — shared width-aware engine (PLT-16)
    if(series.length > 1) {
        const he = series.map((s,i) => ({label:s.name, color:s.color,
            type: i === 0 ? 'rect' : 'line', alpha: i === 0 ? 0.75 : 1}));
        const legY = h + ($(_json(xlabel)) ? 42 : 28);
        const legH = window.__mem_core.legend(g, he, w, 0, legY);
        svg.attr('height', h + margin.top + margin.bottom + legH + 4);
    }
})();
"""
    raw_b = _parse_plot_json(bins_json)
    bvec = raw_b isa AbstractVector ? raw_b : Any[]
    x0s = Float64[_pj_float(get(b, "x0", nothing)) for b in bvec]
    x1s = Float64[_pj_float(get(b, "x1", nothing)) for b in bvec]
    ys = Float64[_pj_float(get(b, "y", nothing)) for b in bvec]
    ser = _pj_series(series_json)
    b_name = isempty(ser) ? "Frequency" : ser[1].name
    b_col = isempty(ser) ? _PLOT_SERIES[1] : ser[1].color
    raw_dn = _parse_plot_json(density_json)
    dvec = raw_dn isa AbstractVector ? raw_dn : Any[]
    dxs = Float64[_pj_float(get(d, "x", nothing)) for d in dvec]
    dys = Float64[_pj_float(get(d, "d", nothing)) for d in dvec]
    d_name = length(ser) >= 2 ? ser[2].name : ""
    d_col = length(ser) >= 2 ? ser[2].color : _PLOT_ALERT
    spec = _HistogramPanelSpec(id, x0s, x1s, ys, b_name, b_col, dxs, dys, d_name, d_col,
                               _pj_ref_lines(ref_lines_json), xlabel, ylabel, frame)
    return _RenderedJS(js, spec)
end

# =============================================================================
# Box / Whisker Renderer (group distributions; PLT-19)
# =============================================================================

"""
Generate D3.js code for a box-and-whisker chart comparing group distributions.

- `id`: SVG container element ID
- `boxes_json`: JSON array of `{group, whislo, q1, med, q3, whishi, mean, outliers:[…]}`
- `orientation`: `:v` (groups on the x-band) or `:h` (groups on the y-band, so named
  entities read horizontally)
- `xlabel`, `ylabel`: axis labels
- `tip_label`: tooltip prefix (A2) — prepended to the group name in the tooltip
"""
function _render_box_js(id::String, boxes_json::String;
                        orientation::Symbol=:v, frame::Symbol=:open,
                        xlabel::String="", ylabel::String="", tip_label::String="")
    horiz = orientation == :h ? "true" : "false"
    js = """
(function() {
    const boxes = $(boxes_json);
    const horiz = $(horiz);
    const tipLabel = $(_json(tip_label));
    const frame = $(_json(String(frame)));
    const tickSz = frame === 'box' ? -3.5 : 4;

    const container = d3.select('#$(id)');
    const W = Math.max(container.node().clientWidth - 24, 280);

    // Value extent across every box (incl. mean + outliers)
    const vals = [];
    boxes.forEach(b => {
        [b.whislo,b.q1,b.med,b.q3,b.whishi,b.mean].forEach(v => { if(v!==null&&v!==undefined) vals.push(v); });
        (b.outliers||[]).forEach(v => { if(v!==null) vals.push(v); });
    });
    let vExt = d3.extent(vals);
    if(vExt[0] === undefined) vExt = [0,1];
    const vPad = (vExt[1]-vExt[0])*0.08 || 1;
    const vDom = [vExt[0]-vPad, vExt[1]+vPad];
    const _vPre = d3.scaleLinear().domain(vDom).range([240, 0]);
    const _vT = _vPre.ticks(6);
    const vFmt = window.__mem_core.uniformTickFormat(_vT);

    function boxTip(evt, b) {
        showTip(evt, '<b>'+(tipLabel ? tipLabel+' ' : '')+b.group+'</b>'
            +'<br>median: '+fmt(b.med)+'<br>IQR: ['+fmt(b.q1)+', '+fmt(b.q3)+']');
    }

    if(horiz) {
        const maxLbl = d3.max(boxes, b => String(b.group||'').length) || 6;
        const margin = {top:12, right:20, bottom:38, left:Math.min(160, Math.max(72, Math.ceil(maxLbl * 6.8 + 22)))};
        const w = W - margin.left - margin.right;
        const h = Math.max(boxes.length*34, 60);
        const svg = container.append('svg').attr('width', W).attr('height', h + margin.top + margin.bottom);
        const g = svg.append('g').attr('transform', 'translate('+margin.left+','+margin.top+')');

        const band = d3.scaleBand().domain(boxes.map(b=>b.group)).range([0,h]).padding(0.3);
        const val = d3.scaleLinear().domain(vDom).range([0,w]);
        const bw = band.bandwidth();

        g.append('g').attr('class','grid').attr('transform','translate(0,'+h+')')
            .call(d3.axisBottom(val).tickSize(-h).tickFormat(''));

        boxes.forEach(b => {
            const yc = band(b.group), mid = yc + bw/2;
            g.append('line').attr('x1',val(b.whislo)).attr('x2',val(b.whishi)).attr('y1',mid).attr('y2',mid).attr('stroke','var(--mem-ink-muted)');
            [b.whislo,b.whishi].forEach(v => g.append('line').attr('x1',val(v)).attr('x2',val(v)).attr('y1',mid-bw*0.2).attr('y2',mid+bw*0.2).attr('stroke','var(--mem-ink-muted)'));
            g.append('rect').attr('x',val(b.q1)).attr('y',yc).attr('width',Math.max(0,val(b.q3)-val(b.q1))).attr('height',bw)
                .attr('fill','var(--mem-series-1)').attr('opacity',0.55).attr('stroke','var(--mem-series-1)')
                .on('mouseover', function(evt){ boxTip(evt, b); }).on('mouseout', hideTip);
            g.append('line').attr('x1',val(b.med)).attr('x2',val(b.med)).attr('y1',yc).attr('y2',yc+bw).attr('stroke','var(--mem-ink-strong)').attr('stroke-width',2);
            if(b.mean!==null&&b.mean!==undefined) g.append('circle').attr('cx',val(b.mean)).attr('cy',mid).attr('r',2.5).attr('fill','var(--mem-alert)');
            (b.outliers||[]).forEach(v => g.append('circle').attr('cx',val(v)).attr('cy',mid).attr('r',2).attr('fill','none').attr('stroke','var(--mem-alert)'));
        });

        g.append('g').attr('class','axis').attr('transform','translate(0,'+h+')').call(d3.axisBottom(val).ticks(6).tickFormat(vFmt).tickSize(tickSz).tickSizeOuter(0));
        g.append('g').attr('class','axis').call(d3.axisLeft(band).tickSize(tickSz).tickSizeOuter(0).tickFormat(d => d.length>20 ? d.slice(0,18)+'…' : d));
        window.__mem_core.drawBoxFrame(g, w, h, val, null, frame);
$(_axis_labels_js(xlabel, ylabel; yl_y="-(margin.left-14)"))
    } else {
        const margin = {top:12, right:16, bottom:38, left:window.__mem_core.leftMargin(_vT, vFmt, 54)};
        const w = W - margin.left - margin.right;
        const h = Math.min(w*0.6, 250);
        const svg = container.append('svg').attr('width', W).attr('height', h + margin.top + margin.bottom);
        const g = svg.append('g').attr('transform', 'translate('+margin.left+','+margin.top+')');

        const band = d3.scaleBand().domain(boxes.map(b=>b.group)).range([0,w]).padding(0.3);
        const val = d3.scaleLinear().domain(vDom).range([h,0]);
        const bw = band.bandwidth();

        g.append('g').attr('class','grid').call(d3.axisLeft(val).tickSize(-w).tickFormat(''));

        boxes.forEach(b => {
            const xc = band(b.group), mid = xc + bw/2;
            g.append('line').attr('x1',mid).attr('x2',mid).attr('y1',val(b.whislo)).attr('y2',val(b.whishi)).attr('stroke','var(--mem-ink-muted)');
            [b.whislo,b.whishi].forEach(v => g.append('line').attr('x1',mid-bw*0.2).attr('x2',mid+bw*0.2).attr('y1',val(v)).attr('y2',val(v)).attr('stroke','var(--mem-ink-muted)'));
            g.append('rect').attr('x',xc).attr('y',val(b.q3)).attr('width',bw).attr('height',Math.max(0,val(b.q1)-val(b.q3)))
                .attr('fill','var(--mem-series-1)').attr('opacity',0.55).attr('stroke','var(--mem-series-1)')
                .on('mouseover', function(evt){ boxTip(evt, b); }).on('mouseout', hideTip);
            g.append('line').attr('x1',xc).attr('x2',xc+bw).attr('y1',val(b.med)).attr('y2',val(b.med)).attr('stroke','var(--mem-ink-strong)').attr('stroke-width',2);
            if(b.mean!==null&&b.mean!==undefined) g.append('circle').attr('cx',mid).attr('cy',val(b.mean)).attr('r',2.5).attr('fill','var(--mem-alert)');
            (b.outliers||[]).forEach(v => g.append('circle').attr('cx',mid).attr('cy',val(v)).attr('r',2).attr('fill','none').attr('stroke','var(--mem-alert)'));
        });

        g.append('g').attr('class','axis').attr('transform','translate(0,'+h+')').call(d3.axisBottom(band).tickSize(tickSz).tickSizeOuter(0).tickFormat(d => d.length>14 ? d.slice(0,12)+'…' : d));
        g.append('g').attr('class','axis').call(d3.axisLeft(val).ticks(6).tickFormat(vFmt).tickSize(tickSz).tickSizeOuter(0));
        window.__mem_core.drawBoxFrame(g, w, h, null, val, frame);
$(_axis_labels_js(xlabel, ylabel; yl_y="-(margin.left-14)"))
    }
})();
"""
    raw_bx = _parse_plot_json(boxes_json)
    bxvec = raw_bx isa AbstractVector ? raw_bx : Any[]
    boxes = _BoxSpec[]
    for b in bxvec
        b isa AbstractDict || continue
        out_raw = get(b, "outliers", Any[])
        outs = out_raw isa AbstractVector ? Float64[_pj_float(v) for v in out_raw] : Float64[]
        push!(boxes, _BoxSpec(
            _pj_str(get(b, "group", ""), ""),
            _pj_float(get(b, "whislo", nothing)),
            _pj_float(get(b, "q1", nothing)),
            _pj_float(get(b, "med", nothing)),
            _pj_float(get(b, "q3", nothing)),
            _pj_float(get(b, "whishi", nothing)),
            _pj_float(get(b, "mean", nothing)),
            outs))
    end
    spec = _BoxPanelSpec(id, boxes, orientation, xlabel, ylabel, frame)
    return _RenderedJS(js, spec)
end

# =============================================================================
# Quantile-Fan Renderer (k nested bands + central line; PLT-19)
# =============================================================================

"""
Generate D3.js code for a quantile fan: k nested credible/quantile bands in one hue
at ramped alpha (outer→inner), a solid central line, and one legend entry per band.

- `id`: SVG container element ID
- `data_json`: JSON array of `{x, q1, q2, …, qk, med}` rows
- `fan_json`: ordered nested band specs `[{lo_key, hi_key, label, alpha, color}, …]`
  (outer→inner, increasing alpha). Each band gets a legend entry labelled by `label`.
- `median_key`: the central-line key in `data_json` (default "med")
- `central_label`: legend/tooltip label for the central line (default "Median"; pass
  "Mean" when the central line is the posterior mean — keeps the label honest, C6)
- `ref_lines_json`: `[{value, color, dash, axis}]` — `axis:"x"`/`"y"`
- `xlabel`, `ylabel`: axis labels
"""
function _render_fan_js(id::String, data_json::String, fan_json::String;
                        median_key::String="med", central_label::String="Median",
                        ref_lines_json::String="[]",
                        regions_json::String="[]",
                        x_ticks_json::String="null",
                        integer_x::Bool=false,
                        y_domain::Union{Nothing,Tuple{<:Real,<:Real}}=nothing,
                        frame::Symbol=:box, ci_style::Symbol=:band_dashed,
                        xlabel::String="", ylabel::String="")
    xaxis_js = _xaxis_js(x_ticks_json, integer_x)
    ydom_js = y_domain === nothing ? "null" : "[$(_json(float(y_domain[1]))), $(_json(float(y_domain[2])))]"
    js = """
(function() {
    const data = $(data_json);
    const fan = $(fan_json);
    const refLines = $(ref_lines_json);
    const regions = $(regions_json);
    const medKey = $(_json(median_key));
    const centralLabel = $(_json(central_label));
    const frame = $(_json(String(frame)));
    const ciStyle = $(_json(String(ci_style)));
    const fixedYDom = $(ydom_js);
    const tickSz = frame === 'box' ? -3.5 : 4;

    const xVals = data.map(d => d.x);
    const allY = [];
    fan.forEach(b => data.forEach(d => {
        if(d[b.lo_key]!==null && d[b.lo_key]!==undefined) allY.push(d[b.lo_key]);
        if(d[b.hi_key]!==null && d[b.hi_key]!==undefined) allY.push(d[b.hi_key]);
    }));
    data.forEach(d => { if(d[medKey]!==null && d[medKey]!==undefined) allY.push(d[medKey]); });
    refLines.forEach(r => { if((r.axis||'y') !== 'x') allY.push(r.value); });

    const yExt = d3.extent(allY);
    const yPad = (yExt[1]-yExt[0])*0.08 || 1;
    const yDom = fixedYDom || [yExt[0]-yPad, yExt[1]+yPad];

    const container = d3.select('#$(id)');
    const W = Math.max(container.node().clientWidth - 24, 280);
    const _yPre = d3.scaleLinear().domain(yDom).range([240, 0]);
    const _yT = _yPre.ticks(6);
    const yFmt = window.__mem_core.uniformTickFormat(_yT);
    const margin = {top:12, right:16, bottom:38, left:window.__mem_core.leftMargin(_yT, yFmt, 54)};
    const w = W - margin.left - margin.right;
    const h = Math.min(w * 0.6, 250);

    const svg = container.append('svg').attr('width', W).attr('height', h + margin.top + margin.bottom);
    const g = svg.append('g').attr('transform', 'translate('+margin.left+','+margin.top+')');

    const x = d3.scaleLinear().domain(d3.extent(xVals)).range([0,w]);
    const y = d3.scaleLinear().domain(yDom).range([h,0]);

    // Grid
    g.append('g').attr('class','grid').call(d3.axisLeft(y).tickSize(-w).tickFormat(''));

    // Shaded x-regions (e.g. forecast zone, recession bands)
    regions.forEach(rg => {
        g.append('rect').attr('x', x(rg.x0)).attr('y', 0)
            .attr('width', Math.max(0, x(rg.x1) - x(rg.x0))).attr('height', h)
            .attr('fill', seriesColor(rg.color || '#94A3B8')).attr('opacity', rg.alpha || 0.14);
    });

    // Nested bands (outer→inner, ramped alpha)
    fan.forEach((b, bi) => {
        const bcol = seriesColor(b.color || 'var(--mem-series-1)');
        if(ciStyle !== 'dashed') {
            const area = d3.area().x(d => x(d.x))
                .y0(d => y(d[b.lo_key]!==null ? d[b.lo_key] : 0))
                .y1(d => y(d[b.hi_key]!==null ? d[b.hi_key] : 0))
                .defined(d => d[b.lo_key]!==null && d[b.lo_key]!==undefined && d[b.hi_key]!==null && d[b.hi_key]!==undefined);
            g.append('path').datum(data).attr('d', area)
                .attr('fill', bcol).attr('opacity', b.alpha || 0.15);
        }
        if(bi === 0 && (ciStyle === 'band_dashed' || ciStyle === 'dashed')) {
            const hiLine = d3.line().x(d=>x(d.x)).y(d=>y(d[b.hi_key])).defined(d=>d[b.hi_key]!==null && d[b.hi_key]!==undefined);
            const loLine = d3.line().x(d=>x(d.x)).y(d=>y(d[b.lo_key])).defined(d=>d[b.lo_key]!==null && d[b.lo_key]!==undefined);
            g.append('path').datum(data).attr('d',hiLine).attr('fill','none')
                .attr('stroke',bcol).attr('stroke-width',0.85).attr('stroke-dasharray','4,2.5').attr('opacity',0.75);
            g.append('path').datum(data).attr('d',loLine).attr('fill','none')
                .attr('stroke',bcol).attr('stroke-width',0.85).attr('stroke-dasharray','4,2.5').attr('opacity',0.75);
        }
    });

    // Reference lines
    refLines.forEach(r => {
        if((r.axis||'y') === 'x') {
            g.append('line').attr('x1',x(r.value)).attr('x2',x(r.value)).attr('y1',0).attr('y2',h)
                .attr('stroke',seriesColor(r.color||'#999')).attr('stroke-width',1).attr('stroke-dasharray',r.dash||'4,3');
        } else {
            g.append('line').attr('x1',0).attr('x2',w).attr('y1',y(r.value)).attr('y2',y(r.value))
                .attr('stroke',seriesColor(r.color||'#999')).attr('stroke-width',1).attr('stroke-dasharray',r.dash||'4,3');
        }
    });

    // Central (median/mean) line
    const medColor = seriesColor(fan.length > 0 ? (fan[fan.length-1].color || 'var(--mem-series-1)') : 'var(--mem-series-1)');
    const mline = d3.line().x(d => x(d.x)).y(d => y(d[medKey]))
        .defined(d => d[medKey]!==null && d[medKey]!==undefined);
    g.append('path').datum(data).attr('d', mline)
        .attr('fill','none').attr('stroke', medColor).attr('stroke-width', 2);

    // Axes + optional closed 4-spine box
    $(xaxis_js)
    g.append('g').attr('class','axis').call(d3.axisLeft(y).ticks(6).tickFormat(yFmt).tickSize(tickSz).tickSizeOuter(0));
    window.__mem_core.drawBoxFrame(g, w, h, $(x_ticks_json == "null" ? "x" : "null"), y, frame);

$(_axis_labels_js(xlabel, ylabel; yl_y="-(margin.left-14)"))

    // External centered bottom legend
    const fanEntries = fan.map(b => ({label:b.label, color:b.color || 'var(--mem-series-1)',
        type:'rect', alpha: b.alpha || 0.15}));
    fanEntries.push({label:centralLabel, color:medColor, type:'line'});
    const legY = h + ($(_json(xlabel)) ? 42 : 28);
    const legH = window.__mem_core.legend(g, fanEntries, w, 0, legY);
    if(legH > 0) svg.attr('height', h + margin.top + margin.bottom + legH + 4);

    // Tooltip (crosshair nearest)
    svg.append('rect').attr('width',W).attr('height',h+margin.top+margin.bottom)
        .attr('fill','none').attr('pointer-events','all')
        .on('mousemove', function(evt) {
            const [mx] = d3.pointer(evt, g.node());
            const x0 = x.invert(mx);
            const idx = d3.minIndex(data, d => Math.abs(d.x - x0));
            const d = data[idx];
            let html = '<b>'+((typeof _xtm !== 'undefined' && _xtm.has(d.x)) ? _xtm.get(d.x) : 'x='+fmt(d.x))+'</b>';
            if(d[medKey]!==null && d[medKey]!==undefined) html += '<br>'+centralLabel+': '+fmt(d[medKey]);
            fan.forEach(b => {
                if(d[b.lo_key]!==null && d[b.hi_key]!==null && d[b.lo_key]!==undefined && d[b.hi_key]!==undefined)
                    html += '<br>'+b.label+': ['+fmt(d[b.lo_key])+', '+fmt(d[b.hi_key])+']';
            });
            showTip(evt, html);
        })
        .on('mouseout', hideTip);
})();
"""
    raw_d = _parse_plot_json(data_json)
    dvec = raw_d isa AbstractVector ? raw_d : Any[]
    xs = Float64[_pj_float(get(d, "x", nothing)) for d in dvec]
    central = Float64[_pj_float(get(d, median_key, nothing)) for d in dvec]
    raw_f = _parse_plot_json(fan_json)
    fbs = _FanBandSpec[]
    bvals = Tuple{Vector{Float64},Vector{Float64}}[]
    if raw_f isa AbstractVector
        for b in raw_f
            b isa AbstractDict || continue
            lk = _pj_str(get(b, "lo_key", "lo"), "lo")
            hk = _pj_str(get(b, "hi_key", "hi"), "hi")
            lbl = _pj_str(get(b, "label", ""), "")
            alp = _pj_float(get(b, "alpha", 0.15), 0.15)
            col = _pj_str(get(b, "color", _PLOT_SERIES[1]), _PLOT_SERIES[1])
            push!(fbs, _FanBandSpec(lk, hk, lbl, alp, col))
            push!(bvals, (Float64[_pj_float(get(d, lk, nothing)) for d in dvec],
                          Float64[_pj_float(get(d, hk, nothing)) for d in dvec]))
        end
    end
    yd = y_domain === nothing ? nothing : (Float64(y_domain[1]), Float64(y_domain[2]))
    spec = _FanPanelSpec(id, xs, central, fbs, bvals, central_label,
                         _pj_ref_lines(ref_lines_json), _pj_regions(regions_json),
                         _pj_ticks(x_ticks_json), integer_x, xlabel, ylabel,
                         yd, frame, ci_style)
    return _RenderedJS(js, spec)
end

# =============================================================================
# Event-Study Dot-and-Whisker Renderer (per-event coefplot; PLT-17)
# =============================================================================

"""
Generate D3.js for a per-event **dot-and-whisker** coefficient plot: a filled point
at each `(x, y)` with a vertical CI whisker `[lo, hi]`, a HOLLOW marker at the
reference / omitted period (`ref:1`, drawn without a whisker), plus a horizontal zero
line and a vertical treatment line supplied via `ref_lines_json` (plotrule Form:
event study — a continuous ribbon over-smooths discrete coefficients; PLT-17).

- `data_json`: `[{x, y, lo, hi, ref}]` — `lo`/`hi` may be null; `ref ∈ {0,1}`.
- `color`: point / whisker color.
- `point_label`: series label for the tooltip.
- `ref_lines_json`: `[{value, color, dash, axis}]` — `axis:"x"` vertical, `"y"` horizontal.
- `integer_x`: force integer event-time ticks (default `true`; no tick at h = 2.5).
- `xlabel`, `ylabel`: axis labels.
"""
function _render_whisker_js(id::String, data_json::String;
                            color::String=_PLOT_SERIES[1], point_label::String="Estimate",
                            ref_lines_json::String="[]", integer_x::Bool=true,
                            frame::Symbol=:open,
                            xlabel::String="", ylabel::String="")
    xaxis_js = _xaxis_js("null", integer_x; max_int_ticks=12)
    js = """
(function() {
    const data = $(data_json);
    const refLines = $(ref_lines_json);
    const pointLabel = $(_json(point_label));
    const frame = $(_json(String(frame)));
    const tickSz = frame === 'box' ? -3.5 : 4;

    const xVals = data.map(d => d.x);
    const allY = [];
    data.forEach(d => { if(d.y!==null) allY.push(d.y); if(d.lo!==null) allY.push(d.lo); if(d.hi!==null) allY.push(d.hi); });
    refLines.forEach(r => { if((r.axis||'y') !== 'x') allY.push(r.value); });

    const xExt = d3.extent(xVals);
    const xPad = (xExt[1]-xExt[0])*0.06 || 0.5;
    const yExt = d3.extent(allY);
    const yPad = (yExt[1]-yExt[0])*0.08 || 1;
    const yDom = [yExt[0]-yPad, yExt[1]+yPad];

    const container = d3.select('#$(id)');
    const W = Math.max(container.node().clientWidth - 24, 280);
    const _yPre = d3.scaleLinear().domain(yDom).range([240, 0]);
    const _yT = _yPre.ticks(6);
    const yFmt = window.__mem_core.uniformTickFormat(_yT);
    const margin = {top:12, right:16, bottom:38, left:window.__mem_core.leftMargin(_yT, yFmt, 54)};
    const w = W - margin.left - margin.right;
    const h = Math.min(w * 0.6, 250);

    const svg = container.append('svg').attr('width', W).attr('height', h + margin.top + margin.bottom);
    const g = svg.append('g').attr('transform', 'translate('+margin.left+','+margin.top+')');

    const x = d3.scaleLinear().domain([xExt[0]-xPad, xExt[1]+xPad]).range([0,w]);
    const y = d3.scaleLinear().domain(yDom).range([h,0]);

    // Grid
    g.append('g').attr('class','grid').call(d3.axisLeft(y).tickSize(-w).tickFormat(''));

    // Reference lines (axis:"x" vertical treatment line; axis:"y" horizontal zero)
    refLines.forEach(r => {
        if((r.axis||'y') === 'x') {
            g.append('line').attr('x1',x(r.value)).attr('x2',x(r.value)).attr('y1',0).attr('y2',h)
                .attr('stroke',seriesColor(r.color||'#999')).attr('stroke-width',1.1).attr('stroke-dasharray',r.dash||'4,3');
        } else {
            g.append('line').attr('x1',0).attr('x2',w).attr('y1',y(r.value)).attr('y2',y(r.value))
                .attr('stroke',seriesColor(r.color||'#999')).attr('stroke-width',1.0).attr('stroke-dasharray',r.dash||'4,3');
        }
    });

    // Whiskers (+ caps) — skipped at the reference period (no CI there)
    const capW = Math.min(6, Math.max(3, w / Math.max(data.length,1) * 0.3));
    const wcol = seriesColor('$(color)');
    data.forEach(d => {
        if(d.ref === 1 || d.lo===null || d.hi===null) return;
        g.append('line').attr('x1',x(d.x)).attr('x2',x(d.x)).attr('y1',y(d.lo)).attr('y2',y(d.hi))
            .attr('stroke',wcol).attr('stroke-width',1.4);
        g.append('line').attr('x1',x(d.x)-capW/2).attr('x2',x(d.x)+capW/2).attr('y1',y(d.lo)).attr('y2',y(d.lo))
            .attr('stroke',wcol).attr('stroke-width',1.4);
        g.append('line').attr('x1',x(d.x)-capW/2).attr('x2',x(d.x)+capW/2).attr('y1',y(d.hi)).attr('y2',y(d.hi))
            .attr('stroke',wcol).attr('stroke-width',1.4);
    });

    // Points: filled dot per event time; HOLLOW marker at the reference period
    data.forEach(d => {
        if(d.y===null) return;
        if(d.ref === 1) {
            g.append('circle').attr('cx',x(d.x)).attr('cy',y(d.y)).attr('r',4.5)
                .attr('fill','var(--mem-panel-bg)').attr('stroke',wcol).attr('stroke-width',1.6);
        } else {
            g.append('circle').attr('cx',x(d.x)).attr('cy',y(d.y)).attr('r',3.8)
                .attr('fill',wcol).attr('stroke','var(--mem-panel-bg)').attr('stroke-width',0.8);
        }
    });

    // Axes
    $(xaxis_js)
    g.append('g').attr('class','axis').call(d3.axisLeft(y).ticks(6).tickFormat(yFmt).tickSize(tickSz).tickSizeOuter(0));
    window.__mem_core.drawBoxFrame(g, w, h, x, y, frame);

$(_axis_labels_js(xlabel, ylabel; yl_y="-(margin.left-14)"))

    // Tooltip (nearest event time)
    svg.append('rect').attr('width',W).attr('height',h+margin.top+margin.bottom)
        .attr('fill','none').attr('pointer-events','all')
        .on('mousemove', function(evt) {
            const [mx] = d3.pointer(evt, g.node());
            const x0 = x.invert(mx);
            const idx = d3.minIndex(data, d => Math.abs(d.x - x0));
            const d = data[idx];
            let html = '<b>'+(pointLabel ? pointLabel : 'x')+' @ '+d.x+'</b>';
            if(d.y!==null) html += '<br>'+fmt(d.y);
            if(d.ref === 1) html += '<br>(reference period)';
            else if(d.lo!==null && d.hi!==null) html += '<br>CI: ['+fmt(d.lo)+', '+fmt(d.hi)+']';
            showTip(evt, html);
        })
        .on('mouseout', hideTip);
})();
"""
    raw_d = _parse_plot_json(data_json)
    dvec = raw_d isa AbstractVector ? raw_d : Any[]
    pts = _WhiskerPoint[
        _WhiskerPoint(
            _pj_float(get(d, "x", nothing)),
            _pj_float(get(d, "y", nothing)),
            _pj_float(get(d, "lo", nothing)),
            _pj_float(get(d, "hi", nothing)),
            _pj_bool(get(d, "ref", 0)),
        ) for d in dvec if d isa AbstractDict
    ]
    spec = _WhiskerPanelSpec(id, pts, color, point_label,
                             _pj_ref_lines(ref_lines_json), integer_x, xlabel, ylabel, frame)
    return _RenderedJS(js, spec)
end

# =============================================================================
# Horizontal Coefficient / Forest Plot Renderer (relocated from reg.jl — A1; PLT-09)
# =============================================================================

"""
Generate D3.js code for a horizontal coefficient (dot-and-whisker) plot with CI
error bars.

- `id`: SVG container element ID
- `data_json`: JSON array of {name, effect, ci_lo, ci_hi} objects
- `color`: dot / whisker / bar color (default `_PLOT_SERIES[1]`)
- `logx`: log-scale the x (effect) axis and suppress the from-reference bars — a
  forest plot of ratios (odds/hazard/risk); requires positive effects and CI ends.
- `ref_value`: x-position of the dashed reference line (0 for effects, 1 for ratios).
- `xlabel`, `ylabel`: axis labels
"""
function _render_coef_plot_js(id::String, data_json::String;
                              color::String=_PLOT_SERIES[1],
                              logx::Bool=false, ref_value::Real=0,
                              frame::Symbol=:open,
                              xlabel::String="", ylabel::String="")
    js = """
(function() {
    const data = $(data_json);
    const logx = $(logx ? "true" : "false");
    const refValue = $(_json(float(ref_value)));
    const frame = $(_json(String(frame)));
    const tickSz = frame === 'box' ? -3.5 : 4;

    const container = d3.select('#$(id)');
    const W = Math.max(container.node().clientWidth - 24, 280);
    const maxLbl = d3.max(data, d => (d.name||'').length) || 6;
    const margin = {top:12, right:16, bottom:38, left:Math.min(160, Math.max(70, Math.ceil(maxLbl * 6.8 + 20)))};
    const w = W - margin.left - margin.right;
    const h = Math.max(data.length * 28, 120);

    const svg = container.append('svg').attr('width', W).attr('height', h + margin.top + margin.bottom);
    const g = svg.append('g').attr('transform', 'translate('+margin.left+','+margin.top+')');

    // Scales
    const allX = [];
    data.forEach(d => { allX.push(d.effect, d.ci_lo, d.ci_hi); });
    let x;
    if(logx) {
        const pos = allX.filter(v => v > 0);
        const lo = pos.length ? Math.min.apply(null, pos) : 1e-6;
        const hi = pos.length ? Math.max.apply(null, pos) : 1;
        x = d3.scaleLog().domain([lo / 1.3, hi * 1.3]).range([0, w]).clamp(true);
    } else {
        allX.push(refValue);
        const xExt = d3.extent(allX);
        const xPad = (xExt[1] - xExt[0]) * 0.12 || 0.1;
        x = d3.scaleLinear().domain([xExt[0] - xPad, xExt[1] + xPad]).range([0, w]);
    }
    const y = d3.scaleBand().domain(data.map(d => d.name)).range([0, h]).padding(0.3);

    // Subtle vertical grid + horizontal row guide rules
    g.append('g').attr('class','grid')
        .call(d3.axisBottom(x).tickSize(h).tickFormat(''))
        .attr('transform','translate(0,0)');
    data.forEach(d => {
        const ym = y(d.name) + y.bandwidth()/2;
        g.append('line').attr('x1', 0).attr('x2', w).attr('y1', ym).attr('y2', ym)
            .attr('stroke', 'var(--mem-grid)').attr('stroke-width', 0.5);
    });

    const ccol = seriesColor('$(color)');

    // Reference line (0 for effects, 1 for ratios) — the reserved alert color
    g.append('line')
        .attr('x1', x(refValue)).attr('x2', x(refValue))
        .attr('y1', 0).attr('y2', h)
        .attr('stroke', 'var(--mem-alert)').attr('stroke-width', 1.1)
        .attr('stroke-dasharray', '6,3');

    // CI whiskers (horizontal lines)
    g.selectAll('.ci-line').data(data).join('line')
        .attr('class', 'ci-line')
        .attr('x1', d => x(d.ci_lo))
        .attr('x2', d => x(d.ci_hi))
        .attr('y1', d => y(d.name) + y.bandwidth()/2)
        .attr('y2', d => y(d.name) + y.bandwidth()/2)
        .attr('stroke', ccol)
        .attr('stroke-width', 1.4);

    // CI caps (vertical lines at ends)
    const capH = Math.min(6, y.bandwidth() * 0.4);
    g.selectAll('.ci-cap-lo').data(data).join('line')
        .attr('class', 'ci-cap-lo')
        .attr('x1', d => x(d.ci_lo)).attr('x2', d => x(d.ci_lo))
        .attr('y1', d => y(d.name) + y.bandwidth()/2 - capH/2)
        .attr('y2', d => y(d.name) + y.bandwidth()/2 + capH/2)
        .attr('stroke', ccol).attr('stroke-width', 1.4);
    g.selectAll('.ci-cap-hi').data(data).join('line')
        .attr('class', 'ci-cap-hi')
        .attr('x1', d => x(d.ci_hi)).attr('x2', d => x(d.ci_hi))
        .attr('y1', d => y(d.name) + y.bandwidth()/2 - capH/2)
        .attr('y2', d => y(d.name) + y.bandwidth()/2 + capH/2)
        .attr('stroke', ccol).attr('stroke-width', 1.4);

    // Effect dots (clean dot-and-whisker markers without translucent bar overlay)
    g.selectAll('.effect-dot').data(data).join('circle')
        .attr('class', 'effect-dot')
        .attr('cx', d => x(d.effect))
        .attr('cy', d => y(d.name) + y.bandwidth()/2)
        .attr('r', 3.8)
        .attr('fill', ccol)
        .attr('stroke', 'var(--mem-panel-bg)')
        .attr('stroke-width', 0.9);

    // Axes
    const xFmt = window.__mem_core.uniformTickFormat(x.ticks(8));
    const _cAx = d3.axisBottom(x).ticks(8).tickSize(tickSz).tickSizeOuter(0);
    if(!logx) _cAx.tickFormat(xFmt);
    g.append('g').attr('class','axis').attr('transform','translate(0,'+h+')').call(_cAx);
    g.append('g').attr('class','axis').call(d3.axisLeft(y).tickSize(tickSz).tickSizeOuter(0));
    window.__mem_core.drawBoxFrame(g, w, h, x, null, frame);

$(_axis_labels_js(xlabel, ylabel; yl_y="-(margin.left-14)"))

    // Tooltip
    svg.append('rect').attr('width',W).attr('height',h+margin.top+margin.bottom)
        .attr('fill','none').attr('pointer-events','all')
        .on('mousemove', function(evt) {
            const [mx, my] = d3.pointer(evt, g.node());
            const names = data.map(d => d.name);
            const bandY = y.step();
            const idx = Math.min(Math.floor(my / bandY), data.length-1);
            const d = data[Math.max(0,idx)];
            if(!d) return;
            showTip(evt, '<b>'+d.name+'</b><br>Effect: '+fmt(d.effect)+'<br>CI: ['+fmt(d.ci_lo)+', '+fmt(d.ci_hi)+']');
        })
        .on('mouseout', hideTip);
})();
"""
    raw_d = _parse_plot_json(data_json)
    dvec = raw_d isa AbstractVector ? raw_d : Any[]
    items = _CoefItem[
        _CoefItem(
            _pj_str(get(d, "name", ""), ""),
            _pj_float(get(d, "effect", nothing)),
            _pj_float(get(d, "ci_lo", nothing)),
            _pj_float(get(d, "ci_hi", nothing)),
        ) for d in dvec if d isa AbstractDict
    ]
    spec = _CoefPanelSpec(id, items, color, logx, Float64(ref_value), xlabel, ylabel, frame)
    return _RenderedJS(js, spec)
end

# =============================================================================
# OccBin Panel Renderer (linear vs piecewise + binding shading; relocated from
# models.jl — A1; one IIFE, plain identifiers — A3; PLT-09)
# =============================================================================

"""
Render a single OccBin panel: linear (dashed) vs piecewise (solid) lines, shaded
binding-period rectangles, and a zero reference line. Data format:
`[{h, lin, pw, bind}, …]` with `bind ∈ {0,1}`.

- `lin_label`/`pw_label`/`bind_label`: legend/tooltip labels (domain-agnostic, A2).
- `lin_color`/`pw_color`/`bind_color`: series + binding-shade colors.
- `xlabel`, `ylabel`: axis labels (`xlabel` also prefixes the tooltip, A2).
"""
function _render_occbin_panel_js(id::String, data_json::String;
                                 xlabel::String="", ylabel::String="",
                                 lin_label::String="Linear",
                                 pw_label::String="Piecewise",
                                 bind_label::String="Binding",
                                 lin_color::String=_PLOT_SERIES[3],
                                 pw_color::String=_PLOT_SERIES[1],
                                 bind_color::String=_PLOT_ALERT,
                                 integer_x::Bool=true,
                                 frame::Symbol=:box)
    xaxis_js = _xaxis_js("null", integer_x)
    js = """
(function() {
    const data = $(data_json);
    const linLabel = $(_json(lin_label));
    const pwLabel = $(_json(pw_label));
    const bindLabel = $(_json(bind_label));
    const tipLabel = $(_json(xlabel));
    const frame = $(_json(String(frame)));
    const tickSz = frame === 'box' ? -3.5 : 4;

    // Compute domains
    const xVals = data.map(d => d.h);
    const allY = [];
    data.forEach(d => { if(d.lin!==null) allY.push(d.lin); if(d.pw!==null) allY.push(d.pw); });
    allY.push(0);

    const yExt = d3.extent(allY);
    const yPad = (yExt[1] - yExt[0]) * 0.08 || 0.1;
    const yDom = [yExt[0] - yPad, yExt[1] + yPad];

    const container = d3.select('#$(id)');
    const W = Math.max(container.node().clientWidth - 24, 280);
    const _yPre = d3.scaleLinear().domain(yDom).range([240, 0]);
    const _yT = _yPre.ticks(6);
    const yFmt = window.__mem_core.uniformTickFormat(_yT);
    const margin = {top:12, right:16, bottom:38, left:window.__mem_core.leftMargin(_yT, yFmt, 54)};
    const w = W - margin.left - margin.right;
    const h = Math.min(w * 0.6, 250);

    const svg = container.append('svg').attr('width', W).attr('height', h + margin.top + margin.bottom);
    const g = svg.append('g').attr('transform', 'translate('+margin.left+','+margin.top+')');

    const x = d3.scaleLinear().domain(d3.extent(xVals)).range([0, w]);
    const y = d3.scaleLinear().domain(yDom).range([h, 0]);

    // Grid
    g.append('g').attr('class','grid').call(d3.axisLeft(y).tickSize(-w).tickFormat(''));

    const bcol = seriesColor('$(bind_color)');
    const lcol = seriesColor('$(lin_color)');
    const pcol = seriesColor('$(pw_color)');

    // Binding-period shaded rectangles
    const xStep = w / Math.max(xVals.length - 1, 1);
    data.forEach(d => {
        if(d.bind === 1) {
            const x0 = x(d.h) - xStep * 0.5;
            const x1 = x(d.h) + xStep * 0.5;
            g.append('rect')
                .attr('x', Math.max(0, x0)).attr('y', 0)
                .attr('width', Math.min(x1, w) - Math.max(0, x0)).attr('height', h)
                .attr('fill', bcol).attr('opacity', 0.08);
        }
    });

    // Zero reference line
    g.append('line').attr('x1', 0).attr('x2', w)
        .attr('y1', y(0)).attr('y2', y(0))
        .attr('stroke', 'var(--mem-zero)').attr('stroke-width', 0.95);

    // Linear line (dashed)
    const linLine = d3.line().x(d => x(d.h)).y(d => y(d.lin)).defined(d => d.lin !== null);
    g.append('path').datum(data).attr('d', linLine)
        .attr('fill', 'none').attr('stroke', lcol)
        .attr('stroke-width', 1.8).attr('stroke-dasharray', '6,3');

    // Piecewise line (solid)
    const pwLine = d3.line().x(d => x(d.h)).y(d => y(d.pw)).defined(d => d.pw !== null);
    g.append('path').datum(data).attr('d', pwLine)
        .attr('fill', 'none').attr('stroke', pcol).attr('stroke-width', 1.8);

    // Axes
    $(xaxis_js)
    g.append('g').attr('class','axis').call(d3.axisLeft(y).ticks(6).tickFormat(yFmt).tickSize(tickSz).tickSizeOuter(0));
    window.__mem_core.drawBoxFrame(g, w, h, x, y, frame);

$(_axis_labels_js(xlabel, ylabel; yl_y="-(margin.left-14)"))

    // External centered bottom legend — shared width-aware engine (PLT-16)
    const legY = h + ($(_json(xlabel)) ? 42 : 28);
    const legH = window.__mem_core.legend(g, [
        {label:linLabel, color:'$(lin_color)', type:'line', dash:'6,3'},
        {label:pwLabel, color:'$(pw_color)', type:'line'},
        {label:bindLabel, color:'$(bind_color)', type:'rect', alpha:0.15}
    ], w, 0, legY);
    if(legH > 0) svg.attr('height', h + margin.top + margin.bottom + legH + 4);

    // Tooltip
    svg.append('rect').attr('width', W).attr('height', h + margin.top + margin.bottom)
        .attr('fill','none').attr('pointer-events','all')
        .on('mousemove', function(evt) {
            const [mx] = d3.pointer(evt, g.node());
            const x0 = x.invert(mx);
            const idx = d3.minIndex(data, d => Math.abs(d.h - x0));
            const d = data[idx];
            let html = '<b>'+(tipLabel ? tipLabel+' ' : '')+d.h+'</b>';
            if(d.lin!==null) html += '<br>'+linLabel+': '+fmt(d.lin);
            if(d.pw!==null) html += '<br>'+pwLabel+': '+fmt(d.pw);
            if(d.bind===1) html += '<br><span style="color:'+bcol+'">'+bindLabel+'</span>';
            showTip(evt, html);
        })
        .on('mouseout', hideTip);
})();
"""
    raw_d = _parse_plot_json(data_json)
    dvec = raw_d isa AbstractVector ? raw_d : Any[]
    hs = Float64[_pj_float(get(d, "h", nothing)) for d in dvec]
    lin = Float64[_pj_float(get(d, "lin", nothing)) for d in dvec]
    pw = Float64[_pj_float(get(d, "pw", nothing)) for d in dvec]
    bind = Bool[_pj_bool(get(d, "bind", 0)) for d in dvec]
    spec = _OccBinPanelSpec(id, hs, lin, pw, bind, lin_label, pw_label, bind_label,
                            lin_color, pw_color, bind_color, integer_x, xlabel, ylabel, frame)
    return _RenderedJS(js, spec)
end

# =============================================================================
# Panel Body Rendering
# =============================================================================

function _render_body_single(panel::_PanelSpec; title::String="",
                             subtitle::String="", source::String="", note::String="")
    html = ""
    if !isempty(title)
        html *= "<div class=\"figure-title\">$(_esc_html(title))</div>\n"
    end
    if !isempty(subtitle)
        html *= "<div class=\"figure-subtitle\">$(_esc_html(subtitle))</div>\n"
    end
    show_ptitle = !isempty(strip(panel.title)) && strip(panel.title) != strip(title)
    ptitle_html = show_ptitle ? "<div class=\"panel-title\">$(_esc_html(panel.title))</div>\n" : ""
    html *= """<div class="panel-grid" style="--mem-ncols: 1; --mem-panel-width: 100%;">
<div class="panel">
$(ptitle_html)<div id="$(panel.id)"></div>
</div>
</div>"""
    if !isempty(source)
        html *= "\n<div class=\"figure-source\">$(_esc_html(source))</div>"
    end
    if !isempty(note)
        html *= "\n<div class=\"figure-source\">$(_esc_html(note))</div>"
    end
    return html
end

function _render_body_figure(panels::Vector{_PanelSpec}; title::String="",
                             subtitle::String="", source::String="", note::String="", ncols::Int=0)
    nc = ncols <= 1 ? 1 : ncols
    col_width = ncols <= 1 ? "100%" : "$(round(Int, 100 / ncols))%"
    html = ""
    if !isempty(title)
        html *= "<div class=\"figure-title\">$(_esc_html(title))</div>\n"
    end
    if !isempty(subtitle)
        html *= "<div class=\"figure-subtitle\">$(_esc_html(subtitle))</div>\n"
    end
    html *= "<div class=\"panel-grid\" style=\"--mem-ncols: $(nc); --mem-panel-width: $(col_width);\">\n"
    for p in panels
        ptitle_html = isempty(strip(p.title)) ? "" : "<div class=\"panel-title\">$(_esc_html(p.title))</div>\n"
        html *= """<div class="panel">
$(ptitle_html)<div id="$(p.id)"></div>
</div>\n"""
    end
    html *= "</div>\n"
    if !isempty(source)
        html *= "<div class=\"figure-source\">$(_esc_html(source))</div>\n"
    end
    if !isempty(note)
        html *= "<div class=\"figure-source\">$(_esc_html(note))</div>\n"
    end
    return html
end

# =============================================================================
# Composition
# =============================================================================

"""
Compose multiple panels into a single PlotOutput HTML document.
"""
function _make_plot(panels::Vector{_PanelSpec}; title::String="",
                    subtitle::String="", ncols::Int=0,
                    source::String="", note::String="",
                    profile::Symbol=:time_series, share_y::Symbol=:none)
    # Auto-determine columns
    if ncols <= 0
        ncols = length(panels) <= 2 ? 1 : min(length(panels), 3)
    end

    css = _render_css(ncols)
    if length(panels) == 1
        body = _render_body_single(panels[1]; title=title, subtitle=subtitle, source=source, note=note)
    else
        body = _render_body_figure(panels; title=title, subtitle=subtitle, source=source,
                                   note=note, ncols=ncols)
    end
    scripts = join([p.js for p in panels], "\n")

    doc_title = isempty(title) ? "MacroEconometricModels Plot" : title
    html = _render_html(; title=doc_title, css=css, body=body, scripts=scripts)
    fragment = _render_fragment(; css=css, body=body, scripts=scripts)
    fig_spec = _FigureSpec(panels, title, subtitle, ncols, source, note, profile, share_y)
    return PlotOutput(html, fragment, fig_spec)
end

# =============================================================================
# Save / Display / Show
# =============================================================================

"""
    save_plot(p::PlotOutput, path::AbstractString; dpi=300, width=0, height=0,
              theme=:default, frame=:auto, ci_style=:auto, background=nothing)

Save a `PlotOutput` figure to `path`, dispatching by file extension:
- `.html` / `.htm`: self-contained HTML with vendored D3.js
- `.svg`: pure-Julia static SVG 1.1 document (`render_svg`)
- `.png`: high-resolution raster PNG via `resvg_jll` (`render_png`)
- `.pdf`: vector PDF via `svg2pdf_jll` (`render_pdf`)

# Example
```julia
p = plot_result(irf_result)
save_plot(p, "irf_plot.html")
save_plot(p, "irf_plot.svg")
save_plot(p, "irf_plot.png"; dpi=300)
save_plot(p, "irf_plot.pdf")
```
"""
function save_plot(p::PlotOutput, path::AbstractString;
                   dpi::Real=300, width::Int=0, height::Int=0,
                   theme::Symbol=:default, frame::Symbol=:auto,
                   ci_style::Symbol=:auto,
                   background::Union{String,Nothing}=nothing)
    ext = lowercase(splitext(String(path))[2])
    if ext in (".html", ".htm")
        open(path, "w") do f
            write(f, p.html)
        end
    elseif ext == ".svg"
        svg = render_svg(p; width=width, height=height, theme=theme,
                         frame=frame, ci_style=ci_style)
        open(path, "w") do f
            write(f, svg)
        end
    elseif ext == ".png"
        bytes = render_png(p; dpi=dpi, width=width, height=height, theme=theme,
                           frame=frame, ci_style=ci_style, background=background)
        open(path, "w") do f
            write(f, bytes)
        end
    elseif ext == ".pdf"
        bytes = render_pdf(p; width=width, height=height, theme=theme,
                           frame=frame, ci_style=ci_style)
        open(path, "w") do f
            write(f, bytes)
        end
    else
        throw(ArgumentError(
            "Unsupported plot output extension '$ext' for '$path'. " *
            "Supported extensions: .html, .svg, .png, .pdf"))
    end
    return String(path)
end

function _extract_plot_body_and_scripts(p::PlotOutput)
    src = !isempty(p.html) ? p.html : p.fragment
    b_idx = findfirst("<body>", src)
    b_start = b_idx === nothing ? 1 : last(b_idx) + 1
    s1_idx = findnext("<script", src, b_start)
    body = s1_idx === nothing ? src[b_start:end] : src[b_start:first(s1_idx) - 1]

    scripts = ""
    if s1_idx !== nothing
        s2_start = findnext("<script", src, last(s1_idx) + 1)
        if s2_start !== nothing
            s2_close = findnext("</script>", src, last(s2_start) + 1)
            tag_end = findnext(">", src, first(s2_start))
            if tag_end !== nothing && s2_close !== nothing
                scripts = src[last(tag_end) + 1:first(s2_close) - 1]
            end
        end
    end
    return strip(body), strip(scripts)
end

function _render_multi_plot_html(plots::AbstractVector{PlotOutput};
                                 title::String="MacroEconometricModels Plots")
    isempty(plots) && throw(ArgumentError("plots vector cannot be empty"))
    doc_title = isempty(title) ? "MacroEconometricModels Plots" : title

    bodies = String[]
    all_scripts = String[]
    for p in plots
        b, s = _extract_plot_body_and_scripts(p)
        !isempty(b) && push!(bodies, b)
        !isempty(s) && push!(all_scripts, s)
    end

    divider = "\n<hr class=\"figure-divider\" style=\"margin: 32px 0; " *
        "border: none; border-top: 1px solid var(--mem-panel-border, #ddd);\">\n"
    combined_body = join(bodies, divider)
    combined_scripts = join(all_scripts, "\n")
    css = _render_css(0)

    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>$(_esc_html(doc_title))</title>
<style>$(css)</style>
</head>
<body>
$(combined_body)
<script>$(_d3_source())</script>
<script>
$(_render_js_core())
$(combined_scripts)
</script>
$(_render_theme_sync_js())
</body>
</html>"""
end

"""
    save_plot(plots::AbstractVector{PlotOutput}, path::AbstractString;
              title="MacroEconometricModels Plots", dpi=300, width=0, height=0,
              theme=:default, frame=:auto, ci_style=:auto, background=nothing)

Save multiple `PlotOutput` figures into a single HTML, SVG, PNG, or PDF file
based on the file extension of `path` (`.html`/`.htm`, `.svg`, `.png`, `.pdf`).
"""
function save_plot(plots::AbstractVector{PlotOutput}, path::AbstractString;
                   title::String="MacroEconometricModels Plots",
                   dpi::Real=300, width::Int=0, height::Int=0,
                   theme::Symbol=:default, frame::Symbol=:auto,
                   ci_style::Symbol=:auto,
                   background::Union{String,Nothing}=nothing)
    isempty(plots) && throw(ArgumentError("plots vector cannot be empty"))
    ext = lowercase(splitext(String(path))[2])
    if ext in (".html", ".htm")
        doc = _render_multi_plot_html(plots; title=title)
        open(path, "w") do f
            write(f, doc)
        end
    elseif ext == ".svg"
        svg = render_svg(plots; width=width, height=height, theme=theme,
                         frame=frame, ci_style=ci_style)
        open(path, "w") do f
            write(f, svg)
        end
    elseif ext == ".png"
        bytes = render_png(plots; dpi=dpi, width=width, height=height, theme=theme,
                           frame=frame, ci_style=ci_style, background=background)
        open(path, "w") do f
            write(f, bytes)
        end
    elseif ext == ".pdf"
        bytes = render_pdf(plots; width=width, height=height, theme=theme,
                           frame=frame, ci_style=ci_style)
        open(path, "w") do f
            write(f, bytes)
        end
    else
        throw(ArgumentError(
            "Unsupported plot output extension '$ext' for '$path'. " *
            "Supported extensions: .html, .svg, .png, .pdf"))
    end
    return String(path)
end

function save_plot(plots::Tuple{Vararg{PlotOutput}}, path::AbstractString; kwargs...)
    return save_plot(PlotOutput[plots...], path; kwargs...)
end

"""
    display_plot(p::PlotOutput)

Open the HTML visualization in the system default browser.
"""
function display_plot(p::PlotOutput)
    tmpfile = tempname() * ".html"
    save_plot(p, tmpfile)
    if Sys.isapple()
        run(`open $tmpfile`)
    elseif Sys.islinux()
        run(`xdg-open $tmpfile`)
    elseif Sys.iswindows()
        run(`cmd /c start $tmpfile`)
    end
    return tmpfile
end

"""
    display_plot(plots::AbstractVector{PlotOutput}; kwargs...)

Open multiple PlotOutput figures in a single HTML document in the system default browser.
"""
function display_plot(plots::AbstractVector{PlotOutput}; kwargs...)
    tmpfile = tempname() * ".html"
    save_plot(plots, tmpfile; kwargs...)
    if Sys.isapple()
        run(`open $tmpfile`)
    elseif Sys.islinux()
        run(`xdg-open $tmpfile`)
    elseif Sys.iswindows()
        run(`cmd /c start $tmpfile`)
    end
    return tmpfile
end

function display_plot(plots::Tuple{Vararg{PlotOutput}}; kwargs...)
    return display_plot(PlotOutput[plots...]; kwargs...)
end

# Embeddable fragment for notebook/Documenter pages (A11); full standalone document
# is kept for save_plot/display_plot. Directly-constructed outputs (empty fragment)
# fall back to the full html.
function Base.show(io::IO, ::MIME"text/html", p::PlotOutput)
    print(io, isempty(p.fragment) ? p.html : p.fragment)
end

function Base.show(io::IO, ::MIME"text/plain", p::PlotOutput)
    n = length(p.html)
    print(io, "PlotOutput($(n) bytes, self-contained inline D3.js)")
end

function Base.show(io::IO, p::PlotOutput)
    show(io, MIME"text/plain"(), p)
end
