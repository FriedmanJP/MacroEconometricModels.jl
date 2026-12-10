# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Pure-Julia SVG panel renderers (Batch 1: line, area, bar, vbar, fan, occbin)
and shared SVG drawing, tick, axis, frame, and legend layout helpers.
"""

# =============================================================================
# Shared Panel SVG Output Types
# =============================================================================

struct _SVGLegendItem
    label::String
    color::String
    kind::Symbol
    dash::String
    alpha::Float64
end

function Base.:(==)(a::_SVGLegendItem, b::_SVGLegendItem)
    a.label == b.label && a.color == b.color && a.kind == b.kind &&
        a.dash == b.dash && a.alpha == b.alpha
end

function Base.hash(a::_SVGLegendItem, h::UInt)
    hash(a.label, hash(a.color, hash(a.kind, hash(a.dash, hash(a.alpha, h)))))
end

struct _PanelRect
    x::Float64
    y::Float64
    w::Float64
    h::Float64
end

struct _RenderedPanelSVG
    body::String
    defs::String
    legend::Vector{_SVGLegendItem}
    used_height::Float64
    plot_x::Float64
    plot_w::Float64
end

_RenderedPanelSVG(body::String, defs::String, legend::Vector{_SVGLegendItem}, used_height::Float64) =
    _RenderedPanelSVG(body, defs, legend, used_height, 0.0, 0.0)

function _svg_clip_def(id_prefix::String, spec_id::String, w::Float64, h::Float64)::Tuple{String,String}
    cid = isempty(id_prefix) ? "c_" * replace(spec_id, r"[^A-Za-z0-9_-]" => "_") : "$(id_prefix)c"
    def = "<clipPath id=\"$(_esc_xml(cid))\"><rect x=\"-1\" y=\"-1\" width=\"$(_svg_num(w + 2.0))\" height=\"$(_svg_num(h + 2.0))\"/></clipPath>\n"
    return (cid, def)
end

function _svg_write_ylabel(io::IO, ylabel::AbstractString, h::Float64, left_m::Float64,
                           theme::_SVGTheme)
    yl = strip(String(ylabel))
    isempty(yl) && return
    fs = 11.0
    if _measure_text_px(yl, fs) > h
        fs = 9.5
        if _measure_text_px(yl, fs) > h + 4.0
            yl = _svg_trunc_label(yl, max(4, floor(Int, h / 6.0)))
        end
    end
    write(io, "<text transform=\"rotate(-90)\" x=\"", _svg_num(-0.5 * h), "\" y=\"",
          _svg_num(-(left_m - 13.0)),
          "\" text-anchor=\"middle\" font-family=\"DejaVu Sans\" font-size=\"",
          _svg_num(fs), "\" fill=\"", theme.ink_muted, "\">", _esc_xml(yl), "</text>\n")
end

# =============================================================================
# Shared Geometry, Tick, Axis, Frame & Legend Helpers
# =============================================================================

function _svg_trunc_label(s::AbstractString, max_chars::Int=20)::String
    chars = collect(String(s))
    length(chars) <= max_chars && return String(s)
    return String(chars[1:max(1, max_chars - 2)]) * "…"
end

function _svg_finite_extent(vecs...)::Tuple{Float64,Float64}
    lo = Inf
    hi = -Inf
    for v in vecs
        v === nothing && continue
        for x in v
            x isa Real || continue
            fx = Float64(x)
            isfinite(fx) || continue
            fx < lo && (lo = fx)
            fx > hi && (hi = fx)
        end
    end
    (!isfinite(lo) || !isfinite(hi)) && return (0.0, 1.0)
    return (lo, hi)
end

function _svg_pad_extent(lo::Float64, hi::Float64; frac::Float64=0.08,
                         fallback::Float64=1.0)::Tuple{Float64,Float64}
    span = hi - lo
    if !isfinite(span) || span <= 1e-12 * max(abs(lo), abs(hi), 1.0)
        if isfinite(lo) && isfinite(hi) && lo >= 0.0 && hi > 0.0
            c = 0.5 * (lo + hi)
            half = max(0.25 * c, min(fallback, c))
            return (max(0.0, c - half), c + max(half, 0.25 * max(c, 1e-6)))
        end
        pad = isfinite(lo) && abs(lo) > 0.0 ? max(0.1 * abs(lo), 1e-6) : fallback
        return (lo - pad, hi + pad)
    end
    pad = span * frac
    return (lo - pad, hi + pad)
end

function _svg_left_margin(tick_labels::Vector{String}, ylabel::AbstractString;
                          min_m::Float64=50.0, max_m::Float64=115.0)::Float64
    max_tw = 0.0
    for lbl in tick_labels
        w = _measure_text_px(lbl, 10.0)
        w > max_tw && (max_tw = w)
    end
    y_extra = isempty(strip(ylabel)) ? 0.0 : 18.0
    return clamp(ceil(max_tw + 14.0 + y_extra), min_m, max_m)
end

function _svg_band_left_margin(labels::Vector{String}, ylabel::AbstractString;
                               min_m::Float64=70.0, max_m::Float64=160.0)::Float64
    max_tw = 0.0
    for lbl in labels
        w = _measure_text_px(_svg_trunc_label(lbl, 20), 10.0)
        w > max_tw && (max_tw = w)
    end
    y_extra = isempty(strip(ylabel)) ? 0.0 : 18.0
    return clamp(ceil(max_tw + 18.0 + y_extra), min_m, max_m)
end

function _svg_resolve_frame(panel_frame::Symbol, frame_override::Symbol,
                            theme::_SVGTheme)::Symbol
    frame_override !== :auto && return frame_override
    panel_frame in (:open, :box) && return panel_frame
    return theme.frame
end

function _svg_resolve_ci(panel_ci::Symbol, ci_override::Symbol,
                         theme::_SVGTheme)::Symbol
    ci_override !== :auto && return ci_override
    panel_ci in (:band_dashed, :band, :dashed, :whisker) && return panel_ci
    return theme.ci_style
end

function _svg_x_ticks_for_spec(x_ticks::Vector{_TickSpec}, x0::Float64, x1::Float64,
                               w::Float64, integer_x::Bool;
                               max_int_ticks::Int=10)
    if !isempty(x_ticks)
        in_range = _TickSpec[t for t in x_ticks if isfinite(t.v) && (x0 - 1e-6 <= t.v <= x1 + 1e-6)]
        use = isempty(in_range) ? _TickSpec[t for t in x_ticks if isfinite(t.v)] : in_range
        isempty(use) && return _svg_nice_ticks(x0, x1, 6; integer=integer_x)
        max_lw = 32.0
        for t in use
            lw = _measure_text_px(t.label, 10.0)
            lw > max_lw && (max_lw = lw)
        end
        max_fit = max(2, floor(Int, w / (max_lw + 14.0)))
        stride = max(1, cld(length(use), max_fit))
        vals = Float64[]
        lbls = String[]
        for i in 1:stride:length(use)
            push!(vals, use[i].v)
            push!(lbls, use[i].label)
        end
        return (vals, lbls)
    elseif integer_x
        c0 = ceil(Int, x0 - 1e-9)
        f1 = floor(Int, x1 + 1e-9)
        if f1 >= c0
            span_n = f1 - c0 + 1
            stride = max(1, cld(span_n, max_int_ticks))
            vals = Float64[]
            lbls = String[]
            for v in c0:stride:f1
                push!(vals, Float64(v))
                push!(lbls, string(v))
            end
            return (vals, lbls)
        end
        return _svg_nice_ticks(x0, x1, 6; integer=true)
    else
        return _svg_nice_ticks(x0, x1, 7; integer=false)
    end
end

function _svg_y_ticks_for_domain(y0::Float64, y1::Float64;
                                 target_n::Int=6, logscale::Bool=false)
    if !logscale
        return _svg_nice_ticks(y0, y1, target_n; integer=false)
    end
    lo = max(Float64(y0), 1e-12)
    hi = max(Float64(y1), lo * 1.001)
    p0 = floor(Int, log10(lo))
    p1 = ceil(Int, log10(hi))
    vals = Float64[]
    for p in p0:p1
        v = 10.0^p
        if lo * 0.999 <= v <= hi * 1.001
            push!(vals, v)
        end
    end
    if length(vals) < 2
        vals = Float64[lo, sqrt(lo * hi), hi]
    end
    lbls = String[]
    for v in vals
        if v >= 1000.0 || v < 0.01
            s = Printf.@sprintf("%.1e", v)
            push!(lbls, s)
        elseif v >= 1.0 && abs(v - round(v)) <= 1e-9
            push!(lbls, string(round(Int, v)))
        else
            s = Printf.@sprintf("%.4g", v)
            push!(lbls, s)
        end
    end
    return (vals, lbls)
end

function _svg_grid_h(io::IO, ytick_vals::Vector{Float64}, sy, w::Float64, theme::_SVGTheme)
    for tv in ytick_vals
        py = sy(tv)
        isfinite(py) || continue
        write(io, "<line x1=\"0\" y1=\"", _svg_num(py), "\" x2=\"", _svg_num(w),
              "\" y2=\"", _svg_num(py), "\" stroke=\"", theme.grid, "\" stroke-width=\"1\"/>\n")
    end
end

function _svg_grid_v(io::IO, xtick_vals::Vector{Float64}, sx, h::Float64, theme::_SVGTheme)
    for tv in xtick_vals
        px = sx(tv)
        isfinite(px) || continue
        write(io, "<line x1=\"", _svg_num(px), "\" y1=\"0\" x2=\"", _svg_num(px),
              "\" y2=\"", _svg_num(h), "\" stroke=\"", theme.grid, "\" stroke-width=\"1\"/>\n")
    end
end

function _svg_regions(io::IO, regions::Vector{_RegionSpec}, sx, w::Float64, h::Float64,
                      theme::_SVGTheme)
    for rg in regions
        rx0 = clamp(sx(rg.x0), 0.0, w)
        rx1 = clamp(sx(rg.x1), 0.0, w)
        rw = rx1 - rx0
        (isfinite(rw) && rw > 0.0) || continue
        col = _resolve_svg_color(rg.color, theme)
        alp = clamp(isfinite(rg.alpha) ? rg.alpha : 0.14, 0.01, 1.0)
        write(io, "<rect x=\"", _svg_num(rx0), "\" y=\"0\" width=\"", _svg_num(rw),
              "\" height=\"", _svg_num(h), "\" fill=\"", col, "\" fill-opacity=\"",
              _svg_num(alp), "\"/>\n")
    end
end

function _svg_ref_lines(io::IO, ref_lines::Vector{_RefLineSpec}, sx, sy, w::Float64,
                        h::Float64, theme::_SVGTheme; stroke_width::Float64=1.0)
    for rl in ref_lines
        col = _resolve_svg_color(rl.color, theme)
        dash_attr = isempty(strip(rl.dash)) ? "" : " stroke-dasharray=\"$(_esc_xml(rl.dash))\""
        if rl.axis === :x
            px = sx(rl.value)
            (isfinite(px) && -1.0 <= px <= w + 1.0) || continue
            px = clamp(px, 0.0, w)
            write(io, "<line x1=\"", _svg_num(px), "\" y1=\"0\" x2=\"", _svg_num(px),
                  "\" y2=\"", _svg_num(h), "\" stroke=\"", col, "\" stroke-width=\"",
                  _svg_num(stroke_width), "\"", dash_attr, "/>\n")
        else
            py = sy(rl.value)
            (isfinite(py) && -1.0 <= py <= h + 1.0) || continue
            py = clamp(py, 0.0, h)
            write(io, "<line x1=\"0\" y1=\"", _svg_num(py), "\" x2=\"", _svg_num(w),
                  "\" y2=\"", _svg_num(py), "\" stroke=\"", col, "\" stroke-width=\"",
                  _svg_num(stroke_width), "\"", dash_attr, "/>\n")
        end
    end
end

function _svg_axes_and_frame(io::IO, xtick_vals::Vector{Float64}, xtick_lbls::Vector{String},
                             sx, ytick_vals::Vector{Float64}, ytick_lbls::Vector{String}, sy,
                             w::Float64, h::Float64, frame::Symbol,
                             xlabel::AbstractString, ylabel::AbstractString,
                             left_m::Float64, theme::_SVGTheme)
    inward = (frame === :box)
    # X ticks & labels
    for i in eachindex(xtick_vals)
        px = sx(xtick_vals[i])
        (isfinite(px) && -1.0 <= px <= w + 1.0) || continue
        px_s = _svg_num(clamp(px, 0.0, w))
        ty2 = inward ? _svg_num(h - 3.5) : _svg_num(h + 4.0)
        write(io, "<line x1=\"", px_s, "\" y1=\"", _svg_num(h), "\" x2=\"", px_s,
              "\" y2=\"", ty2, "\" stroke=\"", theme.spine, "\" stroke-width=\"1\"/>\n")
        if inward
            write(io, "<line x1=\"", px_s, "\" y1=\"0\" x2=\"", px_s,
                  "\" y2=\"3.5\" stroke=\"", theme.spine, "\" stroke-width=\"1\"/>\n")
        end
        lbl = i <= length(xtick_lbls) ? xtick_lbls[i] : ""
        if !isempty(lbl)
            write(io, "<text x=\"", px_s, "\" y=\"", _svg_num(h + 15.0),
                  "\" text-anchor=\"middle\" font-family=\"DejaVu Sans\" font-size=\"10\" fill=\"",
                  theme.ink_muted, "\">", _esc_xml(lbl), "</text>\n")
        end
    end
    # Y ticks & labels
    for i in eachindex(ytick_vals)
        py = sy(ytick_vals[i])
        (isfinite(py) && -1.0 <= py <= h + 1.0) || continue
        py_s = _svg_num(clamp(py, 0.0, h))
        tx2 = inward ? "3.5" : "-4"
        write(io, "<line x1=\"0\" y1=\"", py_s, "\" x2=\"", tx2, "\" y2=\"", py_s,
              "\" stroke=\"", theme.spine, "\" stroke-width=\"1\"/>\n")
        if inward
            write(io, "<line x1=\"", _svg_num(w), "\" y1=\"", py_s, "\" x2=\"",
                  _svg_num(w - 3.5), "\" y2=\"", py_s, "\" stroke=\"", theme.spine,
                  "\" stroke-width=\"1\"/>\n")
        end
        lbl = i <= length(ytick_lbls) ? ytick_lbls[i] : ""
        if !isempty(lbl)
            write(io, "<text x=\"-8\" y=\"", py_s,
                  "\" dy=\"0.32em\" text-anchor=\"end\" font-family=\"DejaVu Sans\" font-size=\"10\" fill=\"",
                  theme.ink_muted, "\">", _esc_xml(lbl), "</text>\n")
        end
    end
    # Spines
    if frame === :box
        write(io, "<rect x=\"0\" y=\"0\" width=\"", _svg_num(w), "\" height=\"", _svg_num(h),
              "\" fill=\"none\" stroke=\"", theme.spine, "\" stroke-width=\"1\"/>\n")
    else
        write(io, "<line x1=\"0\" y1=\"", _svg_num(h), "\" x2=\"", _svg_num(w),
              "\" y2=\"", _svg_num(h), "\" stroke=\"", theme.spine, "\" stroke-width=\"1\"/>\n")
        write(io, "<line x1=\"0\" y1=\"0\" x2=\"0\" y2=\"", _svg_num(h),
              "\" stroke=\"", theme.spine, "\" stroke-width=\"1\"/>\n")
    end
    # Axis titles
    if !isempty(strip(xlabel))
        write(io, "<text x=\"", _svg_num(0.5 * w), "\" y=\"", _svg_num(h + 33.0),
              "\" text-anchor=\"middle\" font-family=\"DejaVu Sans\" font-size=\"11\" fill=\"",
              theme.ink_muted, "\">", _esc_xml(xlabel), "</text>\n")
    end
    if !isempty(strip(ylabel))
        _svg_write_ylabel(io, ylabel, h, left_m, theme)
    end
end

function _svg_layout_legend(items::Vector{_SVGLegendItem}, max_w::Float64;
                            font_size::Float64=9.5, theme::_SVGTheme)::Tuple{String,Float64}
    isempty(items) && return ("", 0.0)
    swatch_w = 14.0
    gap = 5.0
    item_gap = 14.0
    row_h = 16.0
    rows = Vector{Vector{Tuple{_SVGLegendItem,Float64}}}()
    cur = Tuple{_SVGLegendItem,Float64}[]
    cur_w = 0.0
    for it in items
        iw = swatch_w + gap + _measure_text_px(it.label, font_size)
        needed = isempty(cur) ? iw : cur_w + item_gap + iw
        if !isempty(cur) && needed > max_w
            push!(rows, cur)
            cur = Tuple{_SVGLegendItem,Float64}[(it, iw)]
            cur_w = iw
        else
            push!(cur, (it, iw))
            cur_w = needed
        end
    end
    !isempty(cur) && push!(rows, cur)

    io = IOBuffer()
    for (ri, row) in enumerate(rows)
        total_rw = sum(x -> x[2], row) + item_gap * max(0, length(row) - 1)
        x_cursor = max(0.0, 0.5 * (max_w - total_rw))
        ymid = (ri - 1) * row_h + 7.5
        for (it, iw) in row
            col = _resolve_svg_color(it.color, theme)
            if it.kind === :rect
                raw_alp = isfinite(it.alpha) ? it.alpha : 0.75
                alp = clamp(raw_alp, 0.28, 1.0)
                stroke_attr = raw_alp < 0.35 ?
                    " stroke=\"$(col)\" stroke-width=\"0.7\" stroke-opacity=\"0.65\"" : ""
                write(io, "<rect x=\"", _svg_num(x_cursor), "\" y=\"", _svg_num(ymid - 4.5),
                      "\" width=\"12\" height=\"9\" rx=\"1\" fill=\"", col,
                      "\" fill-opacity=\"", _svg_num(alp), "\"", stroke_attr, "/>\n")
            elseif it.kind === :circle
                write(io, "<circle cx=\"", _svg_num(x_cursor + 6.0), "\" cy=\"",
                      _svg_num(ymid), "\" r=\"3.5\" fill=\"", col, "\"/>\n")
            else
                dash_attr = isempty(strip(it.dash)) ? "" :
                    " stroke-dasharray=\"$(_esc_xml(it.dash))\""
                write(io, "<line x1=\"", _svg_num(x_cursor), "\" y1=\"", _svg_num(ymid),
                      "\" x2=\"", _svg_num(x_cursor + swatch_w), "\" y2=\"", _svg_num(ymid),
                      "\" stroke=\"", col, "\" stroke-width=\"2\"", dash_attr, "/>\n")
            end
            write(io, "<text x=\"", _svg_num(x_cursor + swatch_w + gap), "\" y=\"",
                  _svg_num(ymid + 3.5),
                  "\" font-family=\"DejaVu Sans\" font-size=\"", _svg_num(font_size),
                  "\" fill=\"", theme.ink_muted, "\">", _esc_xml(it.label), "</text>\n")
            x_cursor += iw + item_gap
        end
    end
    return (String(take!(io)), length(rows) * row_h)
end

# =============================================================================
# Batch 1 Renderers (#956): line, area, bar, vbar, fan, occbin
# =============================================================================

function _render_line_svg(spec::_LinePanelSpec, rect::_PanelRect, theme::_SVGTheme;
                          frame_override::Symbol=:auto, ci_override::Symbol=:auto,
                          id_prefix::String="")::_RenderedPanelSVG
    eff_frame = _svg_resolve_frame(spec.frame, frame_override, theme)
    eff_ci = _svg_resolve_ci(spec.ci_style, ci_override, theme)

    y_vecs = Any[get(spec.yvals, s.key, Float64[]) for s in spec.series]
    for (lo, hi) in spec.band_vals
        push!(y_vecs, lo, hi)
    end
    ref_y = Float64[r.value for r in spec.ref_lines if r.axis !== :x]
    !isempty(ref_y) && push!(y_vecs, ref_y)
    ylo_raw, yhi_raw = _svg_finite_extent(y_vecs...)
    ylo, yhi = spec.y_domain !== nothing ? spec.y_domain : _svg_pad_extent(ylo_raw, yhi_raw)
    ref_x = Float64[r.value for r in spec.ref_lines if r.axis === :x && isfinite(r.value)]
    xlo_raw, xhi_raw = _svg_finite_extent(spec.xs, ref_x)
    xlo, xhi = xlo_raw == xhi_raw ? (xlo_raw - 0.5, xhi_raw + 0.5) : (xlo_raw, xhi_raw)

    ytick_vals, ytick_lbls = _svg_y_ticks_for_domain(ylo, yhi)
    left_m = _svg_left_margin(ytick_lbls, spec.ylabel)
    top_m = 8.0
    right_m = 14.0
    bot_m = isempty(strip(spec.xlabel)) ? 26.0 : 40.0
    w = max(rect.w - left_m - right_m, 40.0)
    h = max(rect.h - top_m - bot_m, 40.0)

    sx = _LinearScale(xlo, xhi, 0.0, w)
    sy = _LinearScale(ylo, yhi, h, 0.0)
    xtick_vals, xtick_lbls = _svg_x_ticks_for_spec(spec.x_ticks, xlo_raw, xhi_raw, w, spec.integer_x)
    cid, clip_def = _svg_clip_def(id_prefix, spec.id, w, h)

    io = IOBuffer()
    write(io, "<g transform=\"translate(", _svg_num(rect.x + left_m), ",",
          _svg_num(rect.y + top_m), ")\">\n")
    _svg_grid_h(io, ytick_vals, sy, w, theme)
    write(io, "<g clip-path=\"url(#", _esc_xml(cid), ")\">\n")
    _svg_regions(io, spec.regions, sx, w, h, theme)

    for (bi, b) in enumerate(spec.bands)
        bi <= length(spec.band_vals) || continue
        lo_v, hi_v = spec.band_vals[bi]
        bcol = _resolve_svg_color(b.color, theme)
        alp = clamp(isfinite(b.alpha) ? b.alpha : 0.16, 0.02, 1.0)
        if eff_ci !== :dashed
            dpath = _svg_band_path(spec.xs, lo_v, hi_v, sx, sy)
            if !isempty(dpath)
                write(io, "<path d=\"", dpath, "\" fill=\"", bcol, "\" fill-opacity=\"",
                      _svg_num(alp), "\"/>\n")
            end
        end
        if eff_ci === :band_dashed || eff_ci === :dashed
            hp = _svg_polyline_path(spec.xs, hi_v, sx, sy)
            lp = _svg_polyline_path(spec.xs, lo_v, sx, sy)
            if !isempty(hp)
                write(io, "<path d=\"", hp, "\" fill=\"none\" stroke=\"", bcol,
                      "\" stroke-width=\"0.85\" stroke-dasharray=\"4,2.5\" stroke-opacity=\"0.75\"/>\n")
            end
            if !isempty(lp)
                write(io, "<path d=\"", lp, "\" fill=\"none\" stroke=\"", bcol,
                      "\" stroke-width=\"0.85\" stroke-dasharray=\"4,2.5\" stroke-opacity=\"0.75\"/>\n")
            end
        end
    end

    _svg_ref_lines(io, spec.ref_lines, sx, sy, w, h, theme)

    for s in spec.series
        ys = get(spec.yvals, s.key, Float64[])
        col = _resolve_svg_color(s.color, theme)
        dpath = _svg_polyline_path(spec.xs, ys, sx, sy)
        dash_attr = isempty(strip(s.dash)) ? "" : " stroke-dasharray=\"$(_esc_xml(s.dash))\""
        if !isempty(dpath)
            write(io, "<path d=\"", dpath, "\" fill=\"none\" stroke=\"", col,
                  "\" stroke-width=\"1.8\"", dash_attr, "/>\n")
        end
        # Fallback point marker when series only has isolated single finite observations
        n = min(length(spec.xs), length(ys))
        for i in 1:n
            (isfinite(spec.xs[i]) && isfinite(ys[i])) || continue
            prev_ok = i > 1 && isfinite(spec.xs[i - 1]) && isfinite(ys[i - 1])
            next_ok = i < n && isfinite(spec.xs[i + 1]) && isfinite(ys[i + 1])
            if !prev_ok && !next_ok
                write(io, "<circle cx=\"", _svg_num(sx(spec.xs[i])), "\" cy=\"",
                      _svg_num(sy(ys[i])), "\" r=\"2.8\" fill=\"", col, "\"/>\n")
            end
        end
    end

    write(io, "</g>\n")
    _svg_axes_and_frame(io, xtick_vals, xtick_lbls, sx, ytick_vals, ytick_lbls, sy,
                        w, h, eff_frame, spec.xlabel, spec.ylabel, left_m, theme)
    write(io, "</g>\n")

    leg = _SVGLegendItem[]
    for s in spec.series
        push!(leg, _SVGLegendItem(s.name, _resolve_svg_color(s.color, theme), :line, s.dash, 1.0))
    end
    for b in spec.bands
        isempty(strip(b.name)) && continue
        alp = clamp(isfinite(b.alpha) ? b.alpha : 0.16, 0.05, 1.0)
        push!(leg, _SVGLegendItem(b.name, _resolve_svg_color(b.color, theme), :rect, "", alp))
    end
    length(leg) <= 1 && empty!(leg)
    return _RenderedPanelSVG(String(take!(io)), clip_def, leg, top_m + h + bot_m, left_m, w)
end

function _render_area_svg(spec::_AreaPanelSpec, rect::_PanelRect, theme::_SVGTheme;
                          frame_override::Symbol=:auto, ci_override::Symbol=:auto,
                          id_prefix::String="")::_RenderedPanelSVG
    eff_frame = _svg_resolve_frame(spec.frame, frame_override, theme)
    xlo_raw, xhi_raw = _svg_finite_extent(spec.xs)
    xlo, xhi = xlo_raw == xhi_raw ? (xlo_raw - 0.5, xhi_raw + 0.5) : (xlo_raw, xhi_raw)

    ytick_vals = Float64[0.0, 0.25, 0.5, 0.75, 1.0]
    ytick_lbls = String["0%", "25%", "50%", "75%", "100%"]
    left_m = _svg_left_margin(ytick_lbls, spec.ylabel; min_m=54.0)
    top_m = 8.0
    right_m = 14.0
    bot_m = isempty(strip(spec.xlabel)) ? 26.0 : 40.0
    w = max(rect.w - left_m - right_m, 40.0)
    h = max(rect.h - top_m - bot_m, 40.0)

    sx = _LinearScale(xlo, xhi, 0.0, w)
    sy = _LinearScale(0.0, 1.0, h, 0.0)
    xtick_vals, xtick_lbls = _svg_x_ticks_for_spec(spec.x_ticks, xlo_raw, xhi_raw, w, spec.integer_x)
    cid, clip_def = _svg_clip_def(id_prefix, spec.id, w, h)

    io = IOBuffer()
    write(io, "<g transform=\"translate(", _svg_num(rect.x + left_m), ",",
          _svg_num(rect.y + top_m), ")\">\n")
    _svg_grid_h(io, ytick_vals, sy, w, theme)
    write(io, "<g clip-path=\"url(#", _esc_xml(cid), ")\">\n")

    n = length(spec.xs)
    cum = zeros(Float64, n)
    for (si, s) in enumerate(spec.series)
        si <= length(spec.yvals) || continue
        yv = spec.yvals[si]
        m = min(n, length(yv))
        lo_v = copy(cum[1:m])
        hi_v = similar(lo_v)
        for i in 1:m
            v = isfinite(yv[i]) ? max(0.0, yv[i]) : 0.0
            hi_v[i] = clamp(lo_v[i] + v, 0.0, 1.0)
            cum[i] = hi_v[i]
        end
        dpath = _svg_band_path(spec.xs[1:m], lo_v, hi_v, sx, sy)
        if !isempty(dpath)
            col = _resolve_svg_color(s.color, theme)
            write(io, "<path d=\"", dpath, "\" fill=\"", col, "\" fill-opacity=\"0.85\"/>\n")
        end
    end

    write(io, "</g>\n")
    _svg_axes_and_frame(io, xtick_vals, xtick_lbls, sx, ytick_vals, ytick_lbls, sy,
                        w, h, eff_frame, spec.xlabel, spec.ylabel, left_m, theme)
    write(io, "</g>\n")

    leg = _SVGLegendItem[
        _SVGLegendItem(s.name, _resolve_svg_color(s.color, theme), :rect, "", 0.85)
        for s in spec.series
    ]
    return _RenderedPanelSVG(String(take!(io)), clip_def, leg, top_m + h + bot_m, left_m, w)
end

function _render_bar_svg(spec::_BarPanelSpec, rect::_PanelRect, theme::_SVGTheme;
                         frame_override::Symbol=:auto, ci_override::Symbol=:auto,
                         id_prefix::String="")::_RenderedPanelSVG
    eff_default = spec.orientation === :h ? :open : :box
    eff_frame = _svg_resolve_frame(spec.frame === :auto ? eff_default : spec.frame,
                                   frame_override, theme)
    horiz = (spec.orientation === :h)
    ncats = length(spec.categories)
    nser = length(spec.series)

    vmin = 0.0
    vmax = 0.0
    pos_min = Inf
    stack_lo = zeros(Float64, ncats, max(nser, 1))
    stack_hi = zeros(Float64, ncats, max(nser, 1))
    if spec.mode === :stacked && !spec.logscale
        for i in 1:ncats
            pos_acc = 0.0
            neg_acc = 0.0
            for j in 1:min(nser, size(spec.values, 2))
                v = i <= size(spec.values, 1) ? spec.values[i, j] : 0.0
                isfinite(v) || (v = 0.0)
                if v >= 0.0
                    stack_lo[i, j] = pos_acc
                    pos_acc += v
                    stack_hi[i, j] = pos_acc
                else
                    stack_hi[i, j] = neg_acc
                    neg_acc += v
                    stack_lo[i, j] = neg_acc
                end
            end
            neg_acc < vmin && (vmin = neg_acc)
            pos_acc > vmax && (vmax = pos_acc)
        end
    else
        for i in 1:min(ncats, size(spec.values, 1)), j in 1:min(nser, size(spec.values, 2))
            v = spec.values[i, j]
            isfinite(v) || continue
            v < vmin && (vmin = v)
            v > vmax && (vmax = v)
            v > 0.0 && v < pos_min && (pos_min = v)
        end
    end

    if spec.logscale
        dlo = vmax > 0.0 ? (isfinite(pos_min) && pos_min > 0.0 ? pos_min : vmax / 1.0e6) : 1.0e-6
        dhi = vmax > 0.0 ? vmax : 1.0
    else
        vspan = vmax - vmin
        if !isfinite(vspan) || vspan <= 1e-12 * max(abs(vmin), abs(vmax), 1.0)
            if abs(vmin) <= 1e-12 && abs(vmax) <= 1e-12
                dlo, dhi = -1.0, 1.0
            elseif vmin >= 0.0
                dlo = 0.0
                dhi = max(vmax * 1.15, 1.0)
            else
                vpad = max(0.1 * max(abs(vmin), abs(vmax)), 1.0)
                dlo = vmin - vpad
                dhi = vmax + vpad
            end
        else
            vpad = vspan * 0.08
            dlo = vmin - (vmin < 0.0 ? vpad : 0.0)
            dhi = vmax + vpad
        end
    end

    vtick_vals, vtick_lbls = _svg_y_ticks_for_domain(dlo, dhi; logscale=spec.logscale)
    top_m = 8.0
    right_m = horiz ? 18.0 : 14.0
    bot_m = isempty(strip(spec.xlabel)) ? 26.0 : 40.0

    io = IOBuffer()
    clip_def = ""
    plot_x = 0.0
    plot_w = 0.0
    if horiz
        left_m = _svg_band_left_margin(spec.categories, spec.ylabel)
        w = max(rect.w - left_m - right_m, 40.0)
        h = max(rect.h - top_m - bot_m, max(ncats * 24.0, 48.0))
        plot_x = left_m; plot_w = w
        bs = _BandScale(spec.categories, 0.0, h, 0.15)
        sx = spec.logscale ? _LogScale(dlo, dhi, 0.0, w) : _LinearScale(dlo, dhi, 0.0, w)
        bw = _bandwidth(bs)
        cid, clip_def = _svg_clip_def(id_prefix, spec.id, w, h)

        write(io, "<g transform=\"translate(", _svg_num(rect.x + left_m), ",",
              _svg_num(rect.y + top_m), ")\">\n")
        _svg_grid_v(io, vtick_vals, sx, h, theme)
        write(io, "<g clip-path=\"url(#", _esc_xml(cid), ")\">\n")

        xbase = spec.logscale ? 0.0 : sx(0.0)
        if spec.mode === :stacked && !spec.logscale
            for j in 1:nser
                col = _resolve_svg_color(spec.series[j].color, theme)
                for (i, cat) in enumerate(spec.categories)
                    x0 = sx(stack_lo[i, j])
                    x1 = sx(stack_hi[i, j])
                    bx = min(x0, x1)
                    bwid = abs(x1 - x0)
                    (isfinite(bx) && bwid > 0.0) || continue
                    write(io, "<rect x=\"", _svg_num(bx), "\" y=\"", _svg_num(bs(cat)),
                          "\" width=\"", _svg_num(bwid), "\" height=\"", _svg_num(bw),
                          "\" fill=\"", col, "\"/>\n")
                end
            end
        else
            skeys = String[s.key for s in spec.series]
            sub = _BandScale(skeys, 0.0, bw, 0.05)
            sbw = _bandwidth(sub)
            for (i, cat) in enumerate(spec.categories)
                y0 = bs(cat)
                for j in 1:nser
                    v = (i <= size(spec.values, 1) && j <= size(spec.values, 2)) ?
                        spec.values[i, j] : 0.0
                    isfinite(v) || continue
                    spec.logscale && v <= 0.0 && continue
                    col = _resolve_svg_color(spec.series[j].color, theme)
                    xv = sx(v)
                    bx = spec.logscale ? xbase : min(xbase, xv)
                    bwid = spec.logscale ? max(0.0, xv - xbase) : abs(xv - xbase)
                    write(io, "<rect x=\"", _svg_num(bx), "\" y=\"", _svg_num(y0 + sub(skeys[j])),
                          "\" width=\"", _svg_num(bwid), "\" height=\"", _svg_num(sbw),
                          "\" fill=\"", col, "\"/>\n")
                end
            end
        end

        if !spec.logscale
            zx = clamp(sx(0.0), 0.0, w)
            write(io, "<line x1=\"", _svg_num(zx), "\" y1=\"0\" x2=\"", _svg_num(zx),
                  "\" y2=\"", _svg_num(h), "\" stroke=\"", theme.zero_ink,
                  "\" stroke-width=\"0.95\"/>\n")
        end
        write(io, "</g>\n")

        inward = (eff_frame === :box)
        for i in eachindex(vtick_vals)
            px = sx(vtick_vals[i])
            (isfinite(px) && -1.0 <= px <= w + 1.0) || continue
            pxs = _svg_num(clamp(px, 0.0, w))
            write(io, "<line x1=\"", pxs, "\" y1=\"", _svg_num(h), "\" x2=\"", pxs,
                  "\" y2=\"", _svg_num(inward ? h - 3.5 : h + 4.0), "\" stroke=\"",
                  theme.spine, "\" stroke-width=\"1\"/>\n")
            if inward
                write(io, "<line x1=\"", pxs, "\" y1=\"0\" x2=\"", pxs,
                      "\" y2=\"3.5\" stroke=\"", theme.spine, "\" stroke-width=\"1\"/>\n")
            end
            write(io, "<text x=\"", pxs, "\" y=\"", _svg_num(h + 15.0),
                  "\" text-anchor=\"middle\" font-family=\"DejaVu Sans\" font-size=\"10\" fill=\"",
                  theme.ink_muted, "\">", _esc_xml(vtick_lbls[i]), "</text>\n")
        end
        for cat in spec.categories
            py = _svg_num(_band_center(bs, cat))
            write(io, "<line x1=\"0\" y1=\"", py, "\" x2=\"", inward ? "3.5" : "-4",
                  "\" y2=\"", py, "\" stroke=\"", theme.spine, "\" stroke-width=\"1\"/>\n")
            if inward
                write(io, "<line x1=\"", _svg_num(w), "\" y1=\"", py, "\" x2=\"",
                      _svg_num(w - 3.5), "\" y2=\"", py, "\" stroke=\"", theme.spine,
                      "\" stroke-width=\"1\"/>\n")
            end
            write(io, "<text x=\"-8\" y=\"", py,
                  "\" dy=\"0.32em\" text-anchor=\"end\" font-family=\"DejaVu Sans\" font-size=\"10\" fill=\"",
                  theme.ink_muted, "\">", _esc_xml(_svg_trunc_label(cat, 20)), "</text>\n")
        end
        if eff_frame === :box
            write(io, "<rect x=\"0\" y=\"0\" width=\"", _svg_num(w), "\" height=\"", _svg_num(h),
                  "\" fill=\"none\" stroke=\"", theme.spine, "\" stroke-width=\"1\"/>\n")
        else
            write(io, "<line x1=\"0\" y1=\"", _svg_num(h), "\" x2=\"", _svg_num(w),
                  "\" y2=\"", _svg_num(h), "\" stroke=\"", theme.spine, "\" stroke-width=\"1\"/>\n")
            write(io, "<line x1=\"0\" y1=\"0\" x2=\"0\" y2=\"", _svg_num(h),
                  "\" stroke=\"", theme.spine, "\" stroke-width=\"1\"/>\n")
        end
        if !isempty(strip(spec.xlabel))
            write(io, "<text x=\"", _svg_num(0.5 * w), "\" y=\"", _svg_num(h + 33.0),
                  "\" text-anchor=\"middle\" font-family=\"DejaVu Sans\" font-size=\"11\" fill=\"",
                  theme.ink_muted, "\">", _esc_xml(spec.xlabel), "</text>\n")
        end
        if !isempty(strip(spec.ylabel))
            _svg_write_ylabel(io, spec.ylabel, h, left_m, theme)
        end
        write(io, "</g>\n")
        used_h = top_m + h + bot_m
    else
        left_m = _svg_left_margin(vtick_lbls, spec.ylabel)
        w = max(rect.w - left_m - right_m, 40.0)
        h = max(rect.h - top_m - bot_m, 40.0)
        plot_x = left_m; plot_w = w
        bs = _BandScale(spec.categories, 0.0, w, 0.15)
        sy = spec.logscale ? _LogScale(dlo, dhi, h, 0.0) : _LinearScale(dlo, dhi, h, 0.0)
        bw = _bandwidth(bs)
        cid, clip_def = _svg_clip_def(id_prefix, spec.id, w, h)

        write(io, "<g transform=\"translate(", _svg_num(rect.x + left_m), ",",
              _svg_num(rect.y + top_m), ")\">\n")
        _svg_grid_h(io, vtick_vals, sy, w, theme)
        write(io, "<g clip-path=\"url(#", _esc_xml(cid), ")\">\n")

        ybase = spec.logscale ? h : sy(0.0)
        if spec.mode === :stacked && !spec.logscale
            for j in 1:nser
                col = _resolve_svg_color(spec.series[j].color, theme)
                for (i, cat) in enumerate(spec.categories)
                    y0 = sy(stack_hi[i, j])
                    y1 = sy(stack_lo[i, j])
                    by = min(y0, y1)
                    bh = abs(y1 - y0)
                    (isfinite(by) && bh > 0.0) || continue
                    write(io, "<rect x=\"", _svg_num(bs(cat)), "\" y=\"", _svg_num(by),
                          "\" width=\"", _svg_num(bw), "\" height=\"", _svg_num(bh),
                          "\" fill=\"", col, "\"/>\n")
                end
            end
        else
            skeys = String[s.key for s in spec.series]
            sub = _BandScale(skeys, 0.0, bw, 0.05)
            sbw = _bandwidth(sub)
            for (i, cat) in enumerate(spec.categories)
                x0 = bs(cat)
                for j in 1:nser
                    v = (i <= size(spec.values, 1) && j <= size(spec.values, 2)) ?
                        spec.values[i, j] : 0.0
                    isfinite(v) || continue
                    spec.logscale && v <= 0.0 && continue
                    col = _resolve_svg_color(spec.series[j].color, theme)
                    yv = sy(v)
                    by = min(ybase, yv)
                    bh = spec.logscale ? max(0.0, h - yv) : abs(ybase - yv)
                    write(io, "<rect x=\"", _svg_num(x0 + sub(skeys[j])), "\" y=\"", _svg_num(by),
                          "\" width=\"", _svg_num(sbw), "\" height=\"", _svg_num(bh),
                          "\" fill=\"", col, "\"/>\n")
                end
            end
        end

        if !spec.logscale
            zy = clamp(sy(0.0), 0.0, h)
            write(io, "<line x1=\"0\" y1=\"", _svg_num(zy), "\" x2=\"", _svg_num(w),
                  "\" y2=\"", _svg_num(zy), "\" stroke=\"", theme.zero_ink,
                  "\" stroke-width=\"0.95\"/>\n")
        end
        write(io, "</g>\n")

        inward = (eff_frame === :box)
        stride = max(1, cld(max(ncats, 1), 8))
        for i in 1:stride:ncats
            cat = spec.categories[i]
            px = _svg_num(_band_center(bs, cat))
            write(io, "<line x1=\"", px, "\" y1=\"", _svg_num(h), "\" x2=\"", px,
                  "\" y2=\"", _svg_num(inward ? h - 3.5 : h + 4.0), "\" stroke=\"",
                  theme.spine, "\" stroke-width=\"1\"/>\n")
            if inward
                write(io, "<line x1=\"", px, "\" y1=\"0\" x2=\"", px,
                      "\" y2=\"3.5\" stroke=\"", theme.spine, "\" stroke-width=\"1\"/>\n")
            end
            write(io, "<text x=\"", px, "\" y=\"", _svg_num(h + 15.0),
                  "\" text-anchor=\"middle\" font-family=\"DejaVu Sans\" font-size=\"10\" fill=\"",
                  theme.ink_muted, "\">", _esc_xml(_svg_trunc_label(cat, 14)), "</text>\n")
        end
        for i in eachindex(vtick_vals)
            py = sy(vtick_vals[i])
            (isfinite(py) && -1.0 <= py <= h + 1.0) || continue
            pys = _svg_num(clamp(py, 0.0, h))
            write(io, "<line x1=\"0\" y1=\"", pys, "\" x2=\"", inward ? "3.5" : "-4",
                  "\" y2=\"", pys, "\" stroke=\"", theme.spine, "\" stroke-width=\"1\"/>\n")
            if inward
                write(io, "<line x1=\"", _svg_num(w), "\" y1=\"", pys, "\" x2=\"",
                      _svg_num(w - 3.5), "\" y2=\"", pys, "\" stroke=\"", theme.spine,
                      "\" stroke-width=\"1\"/>\n")
            end
            write(io, "<text x=\"-8\" y=\"", pys,
                  "\" dy=\"0.32em\" text-anchor=\"end\" font-family=\"DejaVu Sans\" font-size=\"10\" fill=\"",
                  theme.ink_muted, "\">", _esc_xml(vtick_lbls[i]), "</text>\n")
        end
        if eff_frame === :box
            write(io, "<rect x=\"0\" y=\"0\" width=\"", _svg_num(w), "\" height=\"", _svg_num(h),
                  "\" fill=\"none\" stroke=\"", theme.spine, "\" stroke-width=\"1\"/>\n")
        else
            write(io, "<line x1=\"0\" y1=\"", _svg_num(h), "\" x2=\"", _svg_num(w),
                  "\" y2=\"", _svg_num(h), "\" stroke=\"", theme.spine, "\" stroke-width=\"1\"/>\n")
            write(io, "<line x1=\"0\" y1=\"0\" x2=\"0\" y2=\"", _svg_num(h),
                  "\" stroke=\"", theme.spine, "\" stroke-width=\"1\"/>\n")
        end
        if !isempty(strip(spec.xlabel))
            write(io, "<text x=\"", _svg_num(0.5 * w), "\" y=\"", _svg_num(h + 33.0),
                  "\" text-anchor=\"middle\" font-family=\"DejaVu Sans\" font-size=\"11\" fill=\"",
                  theme.ink_muted, "\">", _esc_xml(spec.xlabel), "</text>\n")
        end
        if !isempty(strip(spec.ylabel))
            _svg_write_ylabel(io, spec.ylabel, h, left_m, theme)
        end
        write(io, "</g>\n")
        used_h = top_m + h + bot_m
    end

    leg = nser > 1 ? _SVGLegendItem[
        _SVGLegendItem(s.name, _resolve_svg_color(s.color, theme), :rect, "", 1.0)
        for s in spec.series
    ] : _SVGLegendItem[]
    return _RenderedPanelSVG(String(take!(io)), clip_def, leg, used_h, plot_x, plot_w)
end

function _render_vbar_svg(spec::_VBarPanelSpec, rect::_PanelRect, theme::_SVGTheme;
                          frame_override::Symbol=:auto, ci_override::Symbol=:auto,
                          id_prefix::String="")::_RenderedPanelSVG
    eff_frame = _svg_resolve_frame(spec.frame, frame_override, theme)
    xlo_raw, xhi_raw = _svg_finite_extent(spec.xs)
    xpad = length(spec.xs) > 1 && isfinite(spec.xs[1]) && isfinite(spec.xs[2]) ?
        0.5 * abs(spec.xs[2] - spec.xs[1]) : 0.5
    xpad <= 0.0 && (xpad = 0.5)
    xlo, xhi = xlo_raw - xpad, xhi_raw + xpad

    ref_y = Float64[r.value for r in spec.ref_lines if r.axis !== :x]
    ylo_raw, yhi_raw = _svg_finite_extent(spec.ys, ref_y, Float64[0.0])
    ylo, yhi = _svg_pad_extent(ylo_raw, yhi_raw; fallback=0.1)

    ytick_vals, ytick_lbls = _svg_y_ticks_for_domain(ylo, yhi)
    left_m = _svg_left_margin(ytick_lbls, spec.ylabel)
    top_m = 8.0
    right_m = 14.0
    bot_m = isempty(strip(spec.xlabel)) ? 26.0 : 40.0
    w = max(rect.w - left_m - right_m, 40.0)
    h = max(rect.h - top_m - bot_m, 40.0)

    sx = _LinearScale(xlo, xhi, 0.0, w)
    sy = _LinearScale(ylo, yhi, h, 0.0)
    xtick_vals, xtick_lbls = _svg_x_ticks_for_spec(_TickSpec[], xlo_raw, xhi_raw, w, spec.integer_x)
    cid, clip_def = _svg_clip_def(id_prefix, spec.id, w, h)

    io = IOBuffer()
    write(io, "<g transform=\"translate(", _svg_num(rect.x + left_m), ",",
          _svg_num(rect.y + top_m), ")\">\n")
    _svg_grid_h(io, ytick_vals, sy, w, theme)
    write(io, "<g clip-path=\"url(#", _esc_xml(cid), ")\">\n")

    zy = sy(0.0)
    write(io, "<line x1=\"0\" y1=\"", _svg_num(zy), "\" x2=\"", _svg_num(w),
          "\" y2=\"", _svg_num(zy), "\" stroke=\"", theme.zero_ink, "\" stroke-width=\"0.95\"/>\n")
    _svg_ref_lines(io, spec.ref_lines, sx, sy, w, h, theme)

    bcol = _resolve_svg_color(spec.bar_color, theme)
    nx_bars = length(spec.xs)
    max_bw = nx_bars <= 12 ? 26.0 : (nx_bars <= 25 ? 12.0 : 6.0)
    bar_w = clamp(w / max(nx_bars, 1) * 0.6, 1.0, max_bw)
    yzero = sy(0.0)
    for i in 1:min(length(spec.xs), length(spec.ys))
        xv = spec.xs[i]; yv = spec.ys[i]
        (isfinite(xv) && isfinite(yv)) || continue
        px = sx(xv) - 0.5 * bar_w
        py = yv >= 0.0 ? sy(yv) : yzero
        bh = max(0.5, abs(sy(yv) - yzero))
        write(io, "<rect x=\"", _svg_num(px), "\" y=\"", _svg_num(py),
              "\" width=\"", _svg_num(bar_w), "\" height=\"", _svg_num(bh),
              "\" fill=\"", bcol, "\" fill-opacity=\"0.85\"/>\n")
    end

    write(io, "</g>\n")
    _svg_axes_and_frame(io, xtick_vals, xtick_lbls, sx, ytick_vals, ytick_lbls, sy,
                        w, h, eff_frame, spec.xlabel, spec.ylabel, left_m, theme)
    write(io, "</g>\n")
    return _RenderedPanelSVG(String(take!(io)), clip_def, _SVGLegendItem[], top_m + h + bot_m, left_m, w)
end

function _render_fan_svg(spec::_FanPanelSpec, rect::_PanelRect, theme::_SVGTheme;
                         frame_override::Symbol=:auto, ci_override::Symbol=:auto,
                         id_prefix::String="")::_RenderedPanelSVG
    eff_frame = _svg_resolve_frame(spec.frame, frame_override, theme)
    eff_ci = _svg_resolve_ci(spec.ci_style, ci_override, theme)

    y_vecs = Any[spec.central]
    for (lo, hi) in spec.band_vals
        push!(y_vecs, lo, hi)
    end
    ref_y = Float64[r.value for r in spec.ref_lines if r.axis !== :x]
    !isempty(ref_y) && push!(y_vecs, ref_y)
    ylo_raw, yhi_raw = _svg_finite_extent(y_vecs...)
    ylo, yhi = spec.y_domain !== nothing ? spec.y_domain : _svg_pad_extent(ylo_raw, yhi_raw)
    ref_x = Float64[r.value for r in spec.ref_lines if r.axis === :x && isfinite(r.value)]
    xlo_raw, xhi_raw = _svg_finite_extent(spec.xs, ref_x)
    xlo, xhi = xlo_raw == xhi_raw ? (xlo_raw - 0.5, xhi_raw + 0.5) : (xlo_raw, xhi_raw)

    ytick_vals, ytick_lbls = _svg_y_ticks_for_domain(ylo, yhi)
    left_m = _svg_left_margin(ytick_lbls, spec.ylabel)
    top_m = 8.0
    right_m = 14.0
    bot_m = isempty(strip(spec.xlabel)) ? 26.0 : 40.0
    w = max(rect.w - left_m - right_m, 40.0)
    h = max(rect.h - top_m - bot_m, 40.0)

    sx = _LinearScale(xlo, xhi, 0.0, w)
    sy = _LinearScale(ylo, yhi, h, 0.0)
    xtick_vals, xtick_lbls = _svg_x_ticks_for_spec(spec.x_ticks, xlo_raw, xhi_raw, w, spec.integer_x)
    cid, clip_def = _svg_clip_def(id_prefix, spec.id, w, h)

    io = IOBuffer()
    write(io, "<g transform=\"translate(", _svg_num(rect.x + left_m), ",",
          _svg_num(rect.y + top_m), ")\">\n")
    _svg_grid_h(io, ytick_vals, sy, w, theme)
    write(io, "<g clip-path=\"url(#", _esc_xml(cid), ")\">\n")
    _svg_regions(io, spec.regions, sx, w, h, theme)

    for (bi, fb) in enumerate(spec.fan_bands)
        bi <= length(spec.band_vals) || continue
        lo_v, hi_v = spec.band_vals[bi]
        bcol = _resolve_svg_color(fb.color, theme)
        alp = clamp(isfinite(fb.alpha) ? fb.alpha : 0.15, 0.02, 1.0)
        if eff_ci !== :dashed
            dpath = _svg_band_path(spec.xs, lo_v, hi_v, sx, sy)
            if !isempty(dpath)
                write(io, "<path d=\"", dpath, "\" fill=\"", bcol, "\" fill-opacity=\"",
                      _svg_num(alp), "\"/>\n")
            end
        end
        if bi == 1 && (eff_ci === :band_dashed || eff_ci === :dashed)
            hp = _svg_polyline_path(spec.xs, hi_v, sx, sy)
            lp = _svg_polyline_path(spec.xs, lo_v, sx, sy)
            if !isempty(hp)
                write(io, "<path d=\"", hp, "\" fill=\"none\" stroke=\"", bcol,
                      "\" stroke-width=\"0.85\" stroke-dasharray=\"4,2.5\" stroke-opacity=\"0.75\"/>\n")
            end
            if !isempty(lp)
                write(io, "<path d=\"", lp, "\" fill=\"none\" stroke=\"", bcol,
                      "\" stroke-width=\"0.85\" stroke-dasharray=\"4,2.5\" stroke-opacity=\"0.75\"/>\n")
            end
        end
    end

    _svg_ref_lines(io, spec.ref_lines, sx, sy, w, h, theme)

    med_raw = !isempty(spec.fan_bands) ? spec.fan_bands[end].color : theme.series[1]
    med_col = _resolve_svg_color(med_raw, theme)
    mpath = _svg_polyline_path(spec.xs, spec.central, sx, sy)
    if !isempty(mpath)
        write(io, "<path d=\"", mpath, "\" fill=\"none\" stroke=\"", med_col,
              "\" stroke-width=\"2.0\"/>\n")
    end

    write(io, "</g>\n")
    _svg_axes_and_frame(io, xtick_vals, xtick_lbls, sx, ytick_vals, ytick_lbls, sy,
                        w, h, eff_frame, spec.xlabel, spec.ylabel, left_m, theme)
    write(io, "</g>\n")

    leg = _SVGLegendItem[]
    for fb in spec.fan_bands
        alp = clamp(isfinite(fb.alpha) ? fb.alpha : 0.15, 0.05, 1.0)
        push!(leg, _SVGLegendItem(fb.label, _resolve_svg_color(fb.color, theme), :rect, "", alp))
    end
    push!(leg, _SVGLegendItem(spec.central_label, med_col, :line, "", 1.0))
    return _RenderedPanelSVG(String(take!(io)), clip_def, leg, top_m + h + bot_m, left_m, w)
end

function _render_occbin_panel_svg(spec::_OccBinPanelSpec, rect::_PanelRect, theme::_SVGTheme;
                                  frame_override::Symbol=:auto, ci_override::Symbol=:auto,
                                  id_prefix::String="")::_RenderedPanelSVG
    eff_frame = _svg_resolve_frame(spec.frame, frame_override, theme)
    ylo_raw, yhi_raw = _svg_finite_extent(spec.lin, spec.pw, Float64[0.0])
    ylo, yhi = _svg_pad_extent(ylo_raw, yhi_raw; fallback=0.1)
    xlo_raw, xhi_raw = _svg_finite_extent(spec.hs)
    xlo, xhi = xlo_raw == xhi_raw ? (xlo_raw - 0.5, xhi_raw + 0.5) : (xlo_raw, xhi_raw)

    ytick_vals, ytick_lbls = _svg_y_ticks_for_domain(ylo, yhi)
    left_m = _svg_left_margin(ytick_lbls, spec.ylabel)
    top_m = 8.0
    right_m = 14.0
    bot_m = isempty(strip(spec.xlabel)) ? 26.0 : 40.0
    w = max(rect.w - left_m - right_m, 40.0)
    h = max(rect.h - top_m - bot_m, 40.0)

    sx = _LinearScale(xlo, xhi, 0.0, w)
    sy = _LinearScale(ylo, yhi, h, 0.0)
    xtick_vals, xtick_lbls = _svg_x_ticks_for_spec(_TickSpec[], xlo_raw, xhi_raw, w, spec.integer_x)
    cid, clip_def = _svg_clip_def(id_prefix, spec.id, w, h)

    io = IOBuffer()
    write(io, "<g transform=\"translate(", _svg_num(rect.x + left_m), ",",
          _svg_num(rect.y + top_m), ")\">\n")
    _svg_grid_h(io, ytick_vals, sy, w, theme)
    write(io, "<g clip-path=\"url(#", _esc_xml(cid), ")\">\n")

    bcol = _resolve_svg_color(spec.bind_color, theme)
    lcol = _resolve_svg_color(spec.lin_color, theme)
    pcol = _resolve_svg_color(spec.pw_color, theme)
    bind_alp = theme.name === :dark ? "0.18" : "0.10"

    # Contiguous binding-regime spans merged into clean <rect> bands
    n = min(length(spec.hs), length(spec.bind))
    xstep = n > 1 ? w / (n - 1) : 10.0
    i = 1
    while i <= n
        if spec.bind[i] && isfinite(spec.hs[i])
            j = i
            while j < n && spec.bind[j + 1] && isfinite(spec.hs[j + 1])
                j += 1
            end
            rx0 = max(0.0, sx(spec.hs[i]) - 0.5 * xstep)
            rx1 = min(w, sx(spec.hs[j]) + 0.5 * xstep)
            if rx1 > rx0
                write(io, "<rect x=\"", _svg_num(rx0), "\" y=\"0\" width=\"",
                      _svg_num(rx1 - rx0), "\" height=\"", _svg_num(h), "\" fill=\"",
                      bcol, "\" fill-opacity=\"", bind_alp, "\"/>\n")
            end
            i = j + 1
        else
            i += 1
        end
    end

    zy = sy(0.0)
    write(io, "<line x1=\"0\" y1=\"", _svg_num(zy), "\" x2=\"", _svg_num(w),
          "\" y2=\"", _svg_num(zy), "\" stroke=\"", theme.zero_ink, "\" stroke-width=\"0.95\"/>\n")

    lin_path = _svg_polyline_path(spec.hs, spec.lin, sx, sy)
    if !isempty(lin_path)
        write(io, "<path d=\"", lin_path, "\" fill=\"none\" stroke=\"", lcol,
              "\" stroke-width=\"1.8\" stroke-dasharray=\"6,3\"/>\n")
    end
    pw_path = _svg_polyline_path(spec.hs, spec.pw, sx, sy)
    if !isempty(pw_path)
        write(io, "<path d=\"", pw_path, "\" fill=\"none\" stroke=\"", pcol,
              "\" stroke-width=\"1.8\"/>\n")
    end

    write(io, "</g>\n")
    _svg_axes_and_frame(io, xtick_vals, xtick_lbls, sx, ytick_vals, ytick_lbls, sy,
                        w, h, eff_frame, spec.xlabel, spec.ylabel, left_m, theme)
    write(io, "</g>\n")

    leg = _SVGLegendItem[
        _SVGLegendItem(spec.lin_label, lcol, :line, "6,3", 1.0),
        _SVGLegendItem(spec.pw_label, pcol, :line, "", 1.0),
        _SVGLegendItem(spec.bind_label, bcol, :rect, "", theme.name === :dark ? 0.25 : 0.15),
    ]
    return _RenderedPanelSVG(String(take!(io)), clip_def, leg, top_m + h + bot_m, left_m, w)
end
