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
        --mem-ink-strong: #e5e7eb;
        --mem-ink-title: #f3f4f6;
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
        escHtml: function escHtml(s) {
            return s == null ? '' : String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;')
                .replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#39;');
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
                if (av > 0 && av < minNz) minNz = av;
            }
            var uvals = Array.from(new Set(ticks)).sort(function(a, b) { return a - b; });
            var minDiff = maxAbs;
            if (uvals.length >= 2) {
                minDiff = Infinity;
                for (var j = 1; j < uvals.length; j++) {
                    var df = uvals[j] - uvals[j - 1];
                    if (df > 0 && df < minDiff) minDiff = df;
                }
            }
            if (maxAbs >= 1e6 || (minNz < Infinity && maxAbs < 1e-3)) {
                var sciD = (minDiff > 0 && maxAbs > 0 && minDiff / maxAbs < 1e-2) ? 4 : 2;
                return function(v) { return (Math.abs(v) < 1e-15 * Math.max(maxAbs, 1) ? 0 : v).toExponential(sciD); };
            }
            var dec = -1;
            var allInt = (uvals.length <= 1 || minDiff >= 0.5) &&
                ticks.every(function(v) { return Math.abs(v - Math.round(v)) < 1e-9; });
            if (allInt) {
                dec = 0;
            } else {
                for (var d = 0; d <= 8; d++) {
                    var sc = Math.pow(10, d);
                    var rset = new Set(uvals.map(function(v) { return Math.round(v * sc); }));
                    var ok = rset.size === uvals.length &&
                        ticks.every(function(v) { return Math.abs(v * sc - Math.round(v * sc)) < 0.05; });
                    if (ok) { dec = d; break; }
                }
                if (dec < 0) {
                    var sc8 = Math.pow(10, 8);
                    var r8 = new Set(uvals.map(function(v) { return Math.round(v * sc8); }));
                    if (r8.size === uvals.length) {
                        dec = 8;
                    } else {
                        var sciD2 = Math.min(10, Math.max(4, Math.ceil(-Math.log10(Math.max(minDiff / Math.max(maxAbs, 1e-30), 1e-12))) + 1));
                        return function(v) { return Number(v).toExponential(sciD2); };
                    }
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
        },
        measureTextPx: function measureTextPx(str, fontSize) {
            var s = str == null ? '' : String(str);
            var fs = fontSize || 10.5;
            var total = 0;
            for (var i = 0; i < s.length; i++) {
                var c = s.charCodeAt(i);
                if (c >= 48 && c <= 57) total += 0.6362;
                else if (c === 45 || c === 47) total += 0.3608;
                else if (c === 32 || c === 46 || c === 44 || c === 58) total += 0.3369;
                else if (c === 81 || c === 79 || c === 77 || c === 87) total += 0.81;
                else if (c >= 65 && c <= 90) total += 0.69;
                else if (c === 105 || c === 108 || c === 106 || c === 116) total += 0.34;
                else if (c === 109 || c === 119) total += 0.88;
                else total += 0.61;
            }
            return total * fs;
        },
        parseCalPoint: function parseCalPoint(raw) {
            var s = raw == null ? '' : String(raw).trim();
            var m;
            if ((m = /^(\\d{4})\$/.exec(s))) {
                var y0 = parseInt(m[1], 10);
                return {year:y0, month:1, day:1, quarter:1, half:1, kind:'year', frac:y0};
            }
            if ((m = /^(\\d{4})-?[Qq]([1-4])\$/.exec(s))) {
                var yq = parseInt(m[1], 10), q = parseInt(m[2], 10);
                return {year:yq, month:(q-1)*3+1, day:1, quarter:q, half:Math.ceil(q/2), kind:'quarter', frac:yq+(q-1)/4};
            }
            if ((m = /^(\\d{4})-?[Hh]([1-2])\$/.exec(s))) {
                var yh = parseInt(m[1], 10), hf = parseInt(m[2], 10);
                return {year:yh, month:(hf-1)*6+1, day:1, quarter:(hf-1)*2+1, half:hf, kind:'half', frac:yh+(hf-1)/2};
            }
            if ((m = /^(\\d{4})(?:-|[Mm])(\\d{2})\$/.exec(s))) {
                var ym = parseInt(m[1], 10), mo = parseInt(m[2], 10);
                if (mo >= 1 && mo <= 12)
                    return {year:ym, month:mo, day:1, quarter:Math.ceil(mo/3), half:Math.ceil(mo/6), kind:'month', frac:ym+(mo-1)/12};
            }
            if ((m = /^(\\d{4})-(\\d{2})-(\\d{2})/.exec(s))) {
                var yd = parseInt(m[1], 10), md = parseInt(m[2], 10), dd = parseInt(m[3], 10);
                if (md >= 1 && md <= 12 && dd >= 1 && dd <= 31)
                    return {year:yd, month:md, day:dd, quarter:Math.ceil(md/3), half:Math.ceil(md/6), kind:'day', frac:yd+((md-1)*30.4375+(dd-1))/365.25};
            }
            return null;
        },
        compactCalLabel: function compactCalLabel(pt, spanYears, cad, prevYear) {
            var pad2 = function(n) { return n < 10 ? '0' + n : String(n); };
            if (pt.kind === 'year' || spanYears >= 8.0 ||
                cad === 'y50' || cad === 'y20' || cad === 'y10' || cad === 'y5' || cad === 'y2' || cad === 'y1') {
                return String(pt.year);
            }
            if (spanYears >= 2.0) {
                if (pt.kind === 'quarter') return pt.year + 'Q' + pt.quarter;
                if (pt.kind === 'half') return pt.year + 'H' + pt.half;
                return pt.year + '-' + pad2(pt.month);
            }
            if (pt.kind === 'quarter') return pt.year + 'Q' + pt.quarter;
            if (pt.kind === 'half') return pt.year + 'H' + pt.half;
            if (pt.kind === 'month' || cad === 'm1' || cad === 'm2' || cad === 'q1' || cad === 'q2')
                return pt.year + '-' + pad2(pt.month);
            if (prevYear === null || pt.year !== prevYear)
                return pt.year + '-' + pad2(pt.month) + '-' + pad2(pt.day);
            return pad2(pt.month) + '-' + pad2(pt.day);
        },
        placeHorizontalTicks: function placeHorizontalTicks(cands, w, minGap, priorityIdx) {
            var gap = (minGap == null) ? 10 : minGap;
            var placed = cands.map(function(c) {
                var lw = window.__mem_core.measureTextPx(c.label, 10.5);
                var px = Math.max(0, Math.min(w, c.px));
                var anchor = 'middle', tx = px, left = px - 0.5 * lw, right = px + 0.5 * lw;
                if (left < 0) {
                    anchor = 'start'; tx = Math.max(0, px); left = tx; right = tx + lw;
                } else if (right > w) {
                    anchor = 'end'; tx = Math.min(w, px); right = tx; left = tx - lw;
                }
                return {v:c.v, px:px, tx:tx, dx:tx-px, label:c.label, anchor:anchor, left:left, right:right};
            });
            if (!placed.length) return [];
            if (priorityIdx != null && priorityIdx >= 0 && priorityIdx < placed.length) {
                var keepL = [], p = placed[priorityIdx];
                var curLeft = p.left;
                for (var i = priorityIdx - 1; i >= 0; i--) {
                    if (placed[i].right + gap <= curLeft) {
                        keepL.push(placed[i]);
                        curLeft = placed[i].left;
                    }
                }
                keepL.reverse();
                keepL.push(p);
                var curRight = p.right;
                for (var j = priorityIdx + 1; j < placed.length; j++) {
                    if (placed[j].left >= curRight + gap) {
                        keepL.push(placed[j]);
                        curRight = placed[j].right;
                    }
                }
                return keepL;
            }
            var out = [placed[0]];
            var lastR = placed[0].right;
            for (var k = 1; k < placed.length; k++) {
                if (placed[k].left >= lastR + gap) {
                    out.push(placed[k]);
                    lastR = placed[k].right;
                }
            }
            return out;
        },
        selectCalendarTicks: function selectCalendarTicks(items, pxFn, w, minGap) {
            var n = items.length;
            if (!n) return null;
            var pts = new Array(n), nOk = 0;
            for (var i = 0; i < n; i++) {
                pts[i] = window.__mem_core.parseCalPoint(items[i].label);
                if (pts[i]) nOk++;
            }
            if (nOk < Math.ceil(0.85 * n) || !pts[0] || !pts[n - 1]) return null;
            for (var k = 1; k < n; k++) {
                if (!pts[k] || pts[k].frac < pts[k - 1].frac - 1e-6) return null;
            }
            var span = Math.max(0, pts[n - 1].frac - pts[0].frac);
            var maxCal = w >= 680 ? 10 : (w >= 300 ? 8 : 5);
            var kind0 = pts[0].kind;
            var anchorOrig = -1;
            for (var a = 0; a < n; a++) {
                if (typeof items[a].v === 'number' && Math.abs(items[a].v) < 1e-9 &&
                    a > 0 && a < n - 1 && items[0].v < 0 && items[n - 1].v > 0) {
                    anchorOrig = a; break;
                }
            }
            var bucketOf = function(pt, cad) {
                if (cad === 'y50') return Math.floor(pt.year / 50);
                if (cad === 'y20') return Math.floor(pt.year / 20);
                if (cad === 'y10') return Math.floor(pt.year / 10);
                if (cad === 'y5') return Math.floor(pt.year / 5);
                if (cad === 'y2') return Math.floor(pt.year / 2);
                if (cad === 'y1') return pt.year;
                if (cad === 'q2') return pt.year * 2 + (pt.half - 1);
                if (cad === 'q1') return pt.year * 4 + (pt.quarter - 1);
                if (cad === 'm2') return pt.year * 6 + Math.floor((pt.month - 1) / 2);
                if (cad === 'm1') return pt.year * 12 + (pt.month - 1);
                if (cad === 'd7') return Math.floor(Math.round(pt.frac * 365.25) / 7);
                return -1;
            };
            var isCleanFirst = function(pt, cad) {
                if (cad === 'y50') return pt.year % 50 === 0;
                if (cad === 'y20') return pt.year % 20 === 0;
                if (cad === 'y10') return pt.year % 10 === 0;
                if (cad === 'y5') return pt.year % 5 === 0;
                if (cad === 'y2') return pt.year % 2 === 0;
                if (cad === 'y1') return pt.month === 1 || pt.quarter === 1 || kind0 === 'year';
                if (cad === 'q2') return pt.quarter === 1 || pt.quarter === 3;
                if (cad === 'q1') return true;
                if (cad === 'm2') return (pt.month - 1) % 2 === 0;
                return true;
            };
            var validEntry = function(pt, cad) {
                if (cad === 'y50') return pt.year % 50 === 0;
                if (cad === 'y20') return pt.year % 20 === 0;
                if (cad === 'y10') return pt.year % 10 === 0;
                if (cad === 'y5') return pt.year % 5 === 0;
                if (cad === 'y2') return pt.year % 2 === 0;
                return true;
            };
            var allCads = ['d1','d7','m1','m2','q1','q2','y1','y2','y5','y10','y20','y50'];
            var cads = allCads.filter(function(c) {
                if (span >= 12 && (c==='d1'||c==='d7'||c==='m1'||c==='m2'||c==='q1'||c==='q2')) return false;
                if (kind0 === 'year' && (c==='d1'||c==='d7'||c==='m1'||c==='m2'||c==='q1'||c==='q2')) return false;
                if (kind0 === 'half' && (c==='d1'||c==='d7'||c==='m1'||c==='m2'||c==='q1')) return false;
                if (kind0 === 'quarter' && (c==='d1'||c==='d7'||c==='m1'||c==='m2')) return false;
                if (kind0 === 'month' && (c==='d1'||c==='d7')) return false;
                return true;
            });
            var gap = (minGap == null) ? 10 : minGap;
            for (var ci = 0; ci < cads.length; ci++) {
                var cad = cads[ci];
                var idxs = [];
                if (cad === 'd1') {
                    for (var ii = 0; ii < n; ii++) idxs.push(ii);
                } else {
                    if (isCleanFirst(pts[0], cad)) idxs.push(0);
                    for (var jj = 1; jj < n; jj++) {
                        if (bucketOf(pts[jj], cad) > bucketOf(pts[jj - 1], cad) && validEntry(pts[jj], cad))
                            idxs.push(jj);
                    }
                }
                if (anchorOrig >= 0 && idxs.indexOf(anchorOrig) === -1) {
                    idxs.push(anchorOrig);
                    idxs.sort(function(a, b) { return a - b; });
                }
                if (idxs.length < 2 || idxs.length > maxCal) continue;
                var prevY = null;
                var cands = idxs.map(function(idx) {
                    var lbl = window.__mem_core.compactCalLabel(pts[idx], span, cad, prevY);
                    prevY = pts[idx].year;
                    return {v: items[idx].v, px: pxFn(items[idx].v, idx), label: lbl};
                });
                var pPos = anchorOrig >= 0 ? idxs.indexOf(anchorOrig) : null;
                var swept = window.__mem_core.placeHorizontalTicks(cands, w, gap, pPos);
                if (swept.length === cands.length) return swept;
            }
            var fbIdxs = [0];
            if (anchorOrig > 0 && anchorOrig < n - 1) fbIdxs.push(anchorOrig);
            for (var s = 1; s <= maxCal - 2; s++) {
                var mIdx = Math.round(s * (n - 1) / Math.max(maxCal - 1, 1));
                if (fbIdxs.indexOf(mIdx) === -1) fbIdxs.push(mIdx);
            }
            if (fbIdxs.indexOf(n - 1) === -1) fbIdxs.push(n - 1);
            fbIdxs.sort(function(a, b) { return a - b; });
            var py2 = null;
            var fbCands = fbIdxs.map(function(idx) {
                var lbl = window.__mem_core.compactCalLabel(pts[idx], span, span >= 8 ? 'y1' : kind0, py2);
                py2 = pts[idx].year;
                return {v: items[idx].v, px: pxFn(items[idx].v, idx), label: lbl};
            });
            var fbP = anchorOrig >= 0 ? fbIdxs.indexOf(anchorOrig) : null;
            return window.__mem_core.placeHorizontalTicks(fbCands, w, gap, fbP);
        },
        layoutXAxis: function layoutXAxis(xt, scale, w, minGap) {
            var dom = scale.domain();
            var lo = Math.min(dom[0], dom[1]) - 1e-6, hi = Math.max(dom[0], dom[1]) + 1e-6;
            var use = xt.filter(function(t) { return t.v >= lo && t.v <= hi; });
            if (!use.length) use = xt.slice();
            var cal = window.__mem_core.selectCalendarTicks(use, function(v) { return scale(v); }, w, minGap || 10);
            var placed = cal;
            if (!placed) {
                var cands = use.map(function(t) { return {v:t.v, px:scale(t.v), label:String(t.label)}; });
                placed = window.__mem_core.placeHorizontalTicks(cands, w, minGap || 10, null);
            }
            var lmap = new Map(), amap = new Map(), dxmap = new Map();
            placed.forEach(function(p) {
                lmap.set(p.v, p.label);
                amap.set(p.v, p.anchor);
                dxmap.set(p.v, p.dx);
            });
            return {values: placed.map(function(p) { return p.v; }), labelMap: lmap, anchorMap: amap, dxMap: dxmap};
        },
        applyXAxisLayout: function applyXAxisLayout(axG, layout) {
            axG.selectAll('.tick').each(function(d) {
                var t = d3.select(this).select('text');
                var anc = layout.anchorMap.get(d);
                var dx = layout.dxMap.get(d) || 0;
                if (anc) t.style('text-anchor', anc).attr('text-anchor', anc);
                if (Math.abs(dx) > 0.25) t.attr('x', dx);
            });
        },
        clampAndSweepAxis: function clampAndSweepAxis(axG, w, minGap) {
            var gap = (minGap == null) ? 10 : minGap;
            var lastR = -Infinity;
            axG.selectAll('.tick').each(function() {
                var gTick = d3.select(this);
                var tr = gTick.attr('transform') || '';
                var m = /translate\\(\\s*([+-]?\\d+(?:\\.\\d+)?)/.exec(tr);
                var px = m ? parseFloat(m[1]) : 0;
                var txt = gTick.select('text');
                var s = txt.text() || '';
                var lw = window.__mem_core.measureTextPx(s, 10.5);
                try { var cl = txt.node().getComputedTextLength(); if (cl > 0) lw = cl; } catch(e) {}
                var anc = 'middle', dx = 0, left = px - 0.5 * lw, right = px + 0.5 * lw;
                if (left < 0) {
                    anc = 'start'; dx = Math.max(0, px) - px; left = px + dx; right = left + lw;
                } else if (right > w) {
                    anc = 'end'; dx = Math.min(w, px) - px; right = px + dx; left = right - lw;
                }
                if (left < lastR + gap) {
                    txt.remove();
                } else {
                    txt.style('text-anchor', anc).attr('text-anchor', anc);
                    if (Math.abs(dx) > 0.25) txt.attr('x', dx);
                    lastR = right;
                }
            });
        },
        layoutBandXAxis: function layoutBandXAxis(g, domain, scaleBand, w, h, leftM, tickSz) {
            var items = domain.map(function(d, idx) {
                return {v: d, idx: idx, label: String(d), px: scaleBand(d) + scaleBand.bandwidth() * 0.5};
            });
            var cal = window.__mem_core.selectCalendarTicks(
                items, function(v) { return scaleBand(v) + scaleBand.bandwidth() * 0.5; }, w, 10);
            if (cal) {
                var lmap = new Map(), amap = new Map(), dxmap = new Map();
                cal.forEach(function(p) { lmap.set(p.v, p.label); amap.set(p.v, p.anchor); dxmap.set(p.v, p.dx); });
                var axCal = g.append('g').attr('class','axis').attr('transform','translate(0,'+h+')')
                    .call(d3.axisBottom(scaleBand).tickValues(cal.map(function(p){return p.v;}))
                        .tickFormat(function(d){ return lmap.get(d) || ''; }).tickSize(tickSz).tickSizeOuter(0));
                window.__mem_core.applyXAxisLayout(axCal, {anchorMap:amap, dxMap:dxmap});
                return 0;
            }
            var allNum = items.length > 0 && items.every(function(it) { return /^[+-]?\\d+(\\.\\d+)?\$/.test(it.label.trim()); });
            var trunc = function(s, n) { return s.length > n ? s.slice(0, n - 1) + '…' : s; };
            var hCands = items.map(function(it) { return {v:it.v, px:it.px, label:trunc(it.label, 18)}; });
            var hSwept = window.__mem_core.placeHorizontalTicks(hCands, w, allNum ? 10 : 6, null);
            if (allNum || hSwept.length === hCands.length) {
                var lmapH = new Map(), amapH = new Map(), dxmapH = new Map();
                hSwept.forEach(function(p) { lmapH.set(p.v, p.label); amapH.set(p.v, p.anchor); dxmapH.set(p.v, p.dx); });
                var axH = g.append('g').attr('class','axis').attr('transform','translate(0,'+h+')')
                    .call(d3.axisBottom(scaleBand).tickValues(hSwept.map(function(p){return p.v;}))
                        .tickFormat(function(d){ return lmapH.get(d) || ''; }).tickSize(tickSz).tickSizeOuter(0));
                window.__mem_core.applyXAxisLayout(axH, {anchorMap:amapH, dxMap:dxmapH});
                return 0;
            }
            var minDx = 13.0 / Math.sin(35 * Math.PI / 180);
            var kept = [], lastPx = -Infinity, maxLw = 0;
            var lmapS = new Map();
            items.forEach(function(it) {
                if (it.px - lastPx >= minDx) {
                    var maxAvail = ((leftM || 54) + it.px - 4) / Math.cos(35 * Math.PI / 180);
                    var lbl = trunc(it.label, 20);
                    while (lbl.length > 4 && window.__mem_core.measureTextPx(lbl, 10.5) > maxAvail) {
                        lbl = lbl.slice(0, lbl.length - 2) + '…';
                    }
                    var lw = window.__mem_core.measureTextPx(lbl, 10.5);
                    if (lw > maxLw) maxLw = lw;
                    kept.push(it.v);
                    lmapS.set(it.v, lbl);
                    lastPx = it.px;
                }
            });
            var axS = g.append('g').attr('class','axis').attr('transform','translate(0,'+h+')')
                .call(d3.axisBottom(scaleBand).tickValues(kept)
                    .tickFormat(function(d){ return lmapS.get(d) || ''; }).tickSize(tickSz).tickSizeOuter(0));
            axS.selectAll('text')
                .style('text-anchor','end').attr('text-anchor','end')
                .attr('dx','-0.35em').attr('dy','0.35em')
                .attr('transform','rotate(-35)');
            var slantDrop = Math.ceil(maxLw * Math.sin(35 * Math.PI / 180) + 10.5 * Math.cos(35 * Math.PI / 180));
            return Math.max(0, slantDrop - 14);
        }
    };
}
// var aliases are redeclaration-safe across concatenated fragments (unlike const),
// so renderer call sites keep using fmt()/showTip()/hideTip()/seriesColor() unchanged.
var fmt = window.__mem_core.fmt;
var escHtml = window.__mem_core.escHtml;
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
              theme=:default, frame=:auto, ci_style=:auto, background=nothing) -> String

Save a `PlotOutput` figure to `path`, dispatching by file extension:
- `.html` / `.htm`: self-contained HTML with vendored D3.js
- `.svg`: pure-Julia static SVG 1.1 document (`render_svg`)
- `.png`: high-resolution raster PNG via `resvg_jll` (`render_png`)
- `.pdf`: vector PDF via `svg2pdf_jll` (`render_pdf`)

# Arguments
- `p::PlotOutput`: rendered plot object to export.
- `path::AbstractString`: destination path ending in `.html`, `.htm`, `.svg`, `.png`, or `.pdf`.

# Keyword Arguments
- `dpi::Real=300`: raster resolution in dots per inch for `.png` output.
- `width::Int=0`: explicit figure width in logical pixels (`0` for automatic sizing).
- `height::Int=0`: explicit figure height in logical pixels (`0` for automatic sizing).
- `theme::Symbol=:default`: color theme forwarded to [`render_svg`](@ref), [`render_png`](@ref), and [`render_pdf`](@ref).
- `frame::Symbol=:auto`: panel frame style (`:auto`, `:box`, or `:axes`).
- `ci_style::Symbol=:auto`: confidence/credible interval rendering style (`:auto`, `:ribbon`, or `:lines`).
- `background::Union{String,Nothing}=nothing`: optional CSS background color for `.png` rasterization.

# Returns
- `String`: normalized output file path written.

# Throws
- `ArgumentError`: if `path` has an unsupported file extension.

# Examples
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
              theme=:default, frame=:auto, ci_style=:auto, background=nothing) -> String

Save multiple `PlotOutput` figures into a single HTML, SVG, PNG, or PDF file
based on the file extension of `path` (`.html`/`.htm`, `.svg`, `.png`, `.pdf`).

# Keyword Arguments
- `title::String="MacroEconometricModels Plots"`: HTML `<title>` for combined multi-figure HTML documents.
- `dpi::Real=300`: raster resolution in dots per inch for `.png` output.
- `width::Int=0`: explicit canvas width in logical pixels (`0` for automatic sizing).
- `height::Int=0`: explicit canvas height in logical pixels (`0` for automatic sizing).
- `theme::Symbol=:default`: color theme for `.svg`, `.png`, and `.pdf` export.
- `frame::Symbol=:auto`: panel frame style (`:auto`, `:box`, or `:axes`).
- `ci_style::Symbol=:auto`: uncertainty band rendering style (`:auto`, `:ribbon`, or `:lines`).
- `background::Union{String,Nothing}=nothing`: optional CSS background color for `.png` rasterization.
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
