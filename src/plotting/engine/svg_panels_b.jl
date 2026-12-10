# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Pure-Julia SVG panel renderers (Batch 2: scatter, heatmap, histogram, box,
whisker, and horizontal coefficient/forest plots).
"""

# =============================================================================
# Scatter Plot SVG Renderer
# =============================================================================

function _render_scatter_svg(spec::_ScatterPanelSpec, rect::_PanelRect, theme::_SVGTheme;
                             frame_override::Symbol=:auto, ci_override::Symbol=:auto,
                             id_prefix::String="")::_RenderedPanelSVG
    eff_frame = _svg_resolve_frame(spec.frame, frame_override, theme)

    # Full-data domains across points, reference lines, overlays, and reference shapes
    all_x = Float64[x for x in spec.xs if isfinite(x)]
    all_y = Float64[y for y in spec.ys if isfinite(y)]
    for rl in spec.ref_lines
        isfinite(rl.value) || continue
        rl.axis === :x ? push!(all_x, rl.value) : push!(all_y, rl.value)
    end
    for lo in spec.line_overlays
        isfinite(lo.x1) && push!(all_x, lo.x1)
        isfinite(lo.x2) && push!(all_x, lo.x2)
        isfinite(lo.y1) && push!(all_y, lo.y1)
        isfinite(lo.y2) && push!(all_y, lo.y2)
    end
    for co in spec.curve_overlays
        for v in co.xs; isfinite(v) && push!(all_x, v); end
        for v in co.ys; isfinite(v) && push!(all_y, v); end
        if co.band
            for v in co.los; isfinite(v) && push!(all_y, v); end
            for v in co.his; isfinite(v) && push!(all_y, v); end
        end
    end
    for rs in spec.ref_shapes
        if rs.shape === :circle && isfinite(rs.cx) && isfinite(rs.cy) && isfinite(rs.r)
            push!(all_x, rs.cx - rs.r, rs.cx + rs.r)
            push!(all_y, rs.cy - rs.r, rs.cy + rs.r)
        end
    end

    xext0, xext1 = _svg_finite_extent(all_x)
    yext0, yext1 = _svg_finite_extent(all_y)
    if spec.aspect === :equal
        cx = 0.5 * (xext0 + xext1)
        cy = 0.5 * (yext0 + yext1)
        span = max(xext1 - xext0, yext1 - yext0) * 1.16
        (!isfinite(span) || span <= 0.0) && (span = 2.2)
        half = 0.5 * span
        xlo, xhi = cx - half, cx + half
        ylo, yhi = cy - half, cy + half
    else
        xlo, xhi = _svg_pad_extent(xext0, xext1; fallback=1.0)
        ylo, yhi = _svg_pad_extent(yext0, yext1; fallback=0.01)
    end

    n_pts = min(length(spec.xs), length(spec.ys))
    cap = 2000
    sub_idx = if n_pts > cap
        Int[fld((i - 1) * n_pts, cap) + 1 for i in 1:cap]
    else
        collect(1:n_pts)
    end
    sub_n = n_pts > cap ? n_pts : 0

    ytick_vals, ytick_lbls = _svg_y_ticks_for_domain(ylo, yhi)
    left_m = _svg_left_margin(ytick_lbls, spec.ylabel)
    top_m = sub_n > 0 ? 14.0 : 8.0
    right_m = 16.0
    bot_m = isempty(strip(spec.xlabel)) ? 26.0 : 40.0
    raw_w = max(rect.w - left_m - right_m, 40.0)
    raw_h = max(rect.h - top_m - bot_m, 40.0)
    if spec.aspect === :equal
        side = max(min(raw_w, raw_h), 40.0)
        w = side
        h = side
        xshift = 0.5 * (raw_w - side)
        yshift = 0.5 * (raw_h - side)
    else
        w = raw_w
        h = raw_h
        xshift = 0.0
        yshift = 0.0
    end

    sx = _LinearScale(xlo, xhi, 0.0, w)
    sy = _LinearScale(ylo, yhi, h, 0.0)
    xtick_vals, xtick_lbls = _svg_x_ticks_for_spec(_TickSpec[], xlo, xhi, w, spec.integer_x;
                                                   max_int_ticks=10)

    cmap = Dict{String,String}()
    for gs in spec.group_specs
        cmap[gs.name] = _resolve_svg_color(gs.color, theme)
    end

    cid, clip_def = _svg_clip_def(id_prefix, spec.id, w, h)
    pt_r = rect.w < 200.0 ? 2.4 : (rect.w < 280.0 ? 3.2 : 4.2)

    io = IOBuffer()
    write(io, "<g transform=\"translate(", _svg_num(rect.x + left_m + xshift), ",",
          _svg_num(rect.y + top_m + yshift), ")\">\n")
    _svg_grid_h(io, ytick_vals, sy, w, theme)
    write(io, "<g clip-path=\"url(#", _esc_xml(cid), ")\">\n")
    _svg_ref_lines(io, spec.ref_lines, sx, sy, w, h, theme)

    for rs in spec.ref_shapes
        rs.shape === :circle || continue
        (isfinite(rs.cx) && isfinite(rs.cy) && isfinite(rs.r)) || continue
        pcx = sx(rs.cx); pcy = sy(rs.cy)
        prx = abs(sx(rs.cx + rs.r) - pcx)
        pry = abs(sy(rs.cy + rs.r) - pcy)
        col = _resolve_svg_color(rs.color, theme)
        dash_attr = isempty(strip(rs.dash)) ? "" : " stroke-dasharray=\"$(_esc_xml(rs.dash))\""
        write(io, "<ellipse cx=\"", _svg_num(pcx), "\" cy=\"", _svg_num(pcy),
              "\" rx=\"", _svg_num(prx), "\" ry=\"", _svg_num(pry),
              "\" fill=\"none\" stroke=\"", col, "\" stroke-width=\"1\"", dash_attr, "/>\n")
    end

    for lo in spec.line_overlays
        (isfinite(lo.x1) && isfinite(lo.y1) && isfinite(lo.x2) && isfinite(lo.y2)) || continue
        col = _resolve_svg_color(lo.color, theme)
        dash_attr = isempty(strip(lo.dash)) ? "" : " stroke-dasharray=\"$(_esc_xml(lo.dash))\""
        write(io, "<line x1=\"", _svg_num(sx(lo.x1)), "\" y1=\"", _svg_num(sy(lo.y1)),
              "\" x2=\"", _svg_num(sx(lo.x2)), "\" y2=\"", _svg_num(sy(lo.y2)),
              "\" stroke=\"", col, "\" stroke-width=\"1.5\"", dash_attr, "/>\n")
    end

    for idx in sub_idx
        xv = spec.xs[idx]; yv = spec.ys[idx]
        (isfinite(xv) && isfinite(yv)) || continue
        gname = idx <= length(spec.groups) ? spec.groups[idx] : ""
        col = get(cmap, gname, theme.series[1])
        write(io, "<circle cx=\"", _svg_num(sx(xv)), "\" cy=\"", _svg_num(sy(yv)),
              "\" r=\"", _svg_num(pt_r), "\" fill=\"", col, "\" fill-opacity=\"0.8\" stroke=\"",
              theme.panel_bg, "\" stroke-width=\"0.6\"/>\n")
    end

    for co in spec.curve_overlays
        col = _resolve_svg_color(co.color, theme)
        if co.band
            bpath = _svg_band_path(co.xs, co.los, co.his, sx, sy)
            if !isempty(bpath)
                alp = clamp(isfinite(co.alpha) ? co.alpha : 0.16, 0.02, 1.0)
                write(io, "<path d=\"", bpath, "\" fill=\"", col, "\" fill-opacity=\"",
                      _svg_num(alp), "\"/>\n")
            end
        end
        cpath = _svg_polyline_path(co.xs, co.ys, sx, sy)
        if !isempty(cpath)
            dash_attr = isempty(strip(co.dash)) ? "" : " stroke-dasharray=\"$(_esc_xml(co.dash))\""
            write(io, "<path d=\"", cpath, "\" fill=\"none\" stroke=\"", col,
                  "\" stroke-width=\"2.0\"", dash_attr, "/>\n")
        end
    end

    write(io, "</g>\n")
    _svg_axes_and_frame(io, xtick_vals, xtick_lbls, sx, ytick_vals, ytick_lbls, sy,
                        w, h, eff_frame, spec.xlabel, spec.ylabel, left_m, theme)

    if sub_n > 0
        note_txt = "showing $(length(sub_idx)) of $(sub_n) points"
        write(io, "<text x=\"", _svg_num(w), "\" y=\"-3\" text-anchor=\"end\" " *
              "font-family=\"DejaVu Sans\" font-size=\"9\" fill=\"", theme.ink_faint,
              "\">", _esc_xml(note_txt), "</text>\n")
    end
    write(io, "</g>\n")

    leg = length(spec.group_specs) > 1 ? _SVGLegendItem[
        _SVGLegendItem(gs.name, _resolve_svg_color(gs.color, theme), :circle, "", 1.0)
        for gs in spec.group_specs
    ] : _SVGLegendItem[]
    return _RenderedPanelSVG(String(take!(io)), clip_def, leg, top_m + h + bot_m + 2.0 * yshift,
                             left_m + xshift, w)
end

# =============================================================================
# Heatmap SVG Renderer
# =============================================================================

function _heatmap_right_margin(discrete::Vector{Tuple{Float64,String,String}})::Float64
    isempty(discrete) && return 78.0
    max_lbl = maximum(_measure_text_px(lbl, 9.0) for (_, lbl, _) in discrete)
    return clamp(ceil(max_lbl + 38.0), 78.0, 150.0)
end

function _heatmap_geometry(nr::Int, nc::Int, avail_w::Float64)
    aw = max(avail_w, 48.0)
    if nr <= 8 && nc <= 8
        max_cell_w = nr == 1 ? 68.0 : 88.0
        w = min(aw, max(nc * max_cell_w, 120.0))
        xshift = max(0.0, 0.5 * (aw - w))
        cell_h = nr == 1 ? 36.0 : clamp((w / max(nc, 1)) * 0.72, 28.0, 52.0)
        inner_h = clamp(nr * cell_h, 36.0, 260.0)
        return (w, inner_h, xshift)
    else
        inner_h = clamp(nr * 14.0, 120.0, 260.0)
        return (aw, inner_h, 0.0)
    end
end

function _svg_hex_luminance(hex::AbstractString)::Float64
    s = strip(String(hex))
    (length(s) == 7 && s[1] == '#') || return 0.5
    r = tryparse(Int, s[2:3]; base=16)
    g = tryparse(Int, s[4:5]; base=16)
    b = tryparse(Int, s[6:7]; base=16)
    (r === nothing || g === nothing || b === nothing) && return 0.5
    return (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
end

function _svg_hm_cell_text(v::Float64)::String
    av = abs(v)
    av < 1e-12 && return "0"
    av >= 1000.0 && return Printf.@sprintf("%.0f", v)
    av >= 100.0 && return Printf.@sprintf("%.1f", v)
    return Printf.@sprintf("%.2f", v)
end

function _render_heatmap_svg(spec::_HeatmapPanelSpec, rect::_PanelRect, theme::_SVGTheme;
                             frame_override::Symbol=:auto, ci_override::Symbol=:auto,
                             id_prefix::String="")::_RenderedPanelSVG
    nr = length(spec.row_labels)
    nc = length(spec.col_labels)
    is_discrete = !isempty(spec.discrete)
    has_missing = any(!isfinite, spec.values)

    left_m = _svg_band_left_margin(spec.row_labels, spec.ylabel; min_m=64.0, max_m=130.0)
    top_m = 10.0
    right_m = _heatmap_right_margin(spec.discrete)
    bot_m = isempty(strip(spec.xlabel)) ? 26.0 : 40.0
    avail_w = max(rect.w - left_m - right_m, 48.0)
    w, nat_h, xshift = _heatmap_geometry(nr, nc, avail_w)
    h = max(rect.h - top_m - bot_m, nat_h)

    finite_vals = Float64[]
    for v in spec.values
        isfinite(v) && push!(finite_vals, v)
    end
    if spec.color_domain !== nothing
        cmin, cmax = spec.color_domain
    elseif spec.scale === :diverging
        m = isempty(finite_vals) ? 1.0 : max(maximum(abs, finite_vals), 1e-12)
        cmin = spec.midpoint - m
        cmax = spec.midpoint + m
    else
        cmin = isempty(finite_vals) ? 0.0 : minimum(finite_vals)
        cmax = isempty(finite_vals) ? 1.0 : maximum(finite_vals)
        if cmin == cmax
            cmin -= 0.5
            cmax += 0.5
        end
    end
    lut = spec.scale === :sequential ? (theme.name === :dark ? _BLUES_DARK_LUT : _BLUES_LUT) : _RDBU_LUT

    defs_io = IOBuffer()
    grad_id = ""
    if !is_discrete
        safe_id = replace(spec.id, r"[^A-Za-z0-9_-]" => "_")
        grad_id = "$(id_prefix)mg_$(safe_id)"
        write(defs_io, "<linearGradient id=\"", _esc_xml(grad_id),
              "\" x1=\"0%\" y1=\"100%\" x2=\"0%\" y2=\"0%\">\n")
        for s in 0:12
            tt = s / 12.0
            col = _lut_color(lut, tt)
            write(defs_io, "  <stop offset=\"", _svg_num(tt * 100.0), "%\" stop-color=\"",
                  col, "\"/>\n")
        end
        write(defs_io, "</linearGradient>\n")
    end

    bx = _BandScale(spec.col_labels, 0.0, w, 0.02)
    by = _BandScale(spec.row_labels, 0.0, h, 0.02)
    cw = _bandwidth(bx)
    ch = _bandwidth(by)
    span = max(cmax - cmin, eps(Float64))
    show_cell_vals = !is_discrete && 2 <= nr <= 5 && 2 <= nc <= 5 && cw >= 42.0 && ch >= 24.0

    io = IOBuffer()
    write(io, "<g transform=\"translate(", _svg_num(rect.x + left_m + xshift), ",",
          _svg_num(rect.y + top_m), ")\">\n")

    for (ri, rlbl) in enumerate(spec.row_labels), (ci, clbl) in enumerate(spec.col_labels)
        v = (ri <= size(spec.values, 1) && ci <= size(spec.values, 2)) ?
            spec.values[ri, ci] : NaN
        fill_c = if !isfinite(v)
            theme.missing_fill
        elseif is_discrete
            matched = ""
            for (dv, _, dcol) in spec.discrete
                if abs(v - dv) < 1e-6
                    matched = _resolve_svg_color(dcol, theme)
                    break
                end
            end
            isempty(matched) ? _lut_color(lut, clamp((v - cmin) / span, 0.0, 1.0)) : matched
        else
            t = clamp((v - cmin) / span, 0.0, 1.0)
            _lut_color(lut, t)
        end
        cx0 = bx(clbl); cy0 = by(rlbl)
        write(io, "<rect x=\"", _svg_num(cx0), "\" y=\"", _svg_num(cy0),
              "\" width=\"", _svg_num(cw), "\" height=\"", _svg_num(ch),
              "\" rx=\"1\" fill=\"", fill_c, "\"/>\n")
        if show_cell_vals && isfinite(v)
            is_best = spec.best_cell !== nothing &&
                      spec.best_cell[1] == clbl && spec.best_cell[2] == rlbl
            if !is_best
                ct = _svg_hm_cell_text(v)
                if _measure_text_px(ct, 9.0) <= cw - 4.0
                    ink_c = _svg_hex_luminance(fill_c) < 0.52 ? "#f8fafc" : "#111827"
                    write(io, "<text x=\"", _svg_num(cx0 + 0.5 * cw), "\" y=\"",
                          _svg_num(cy0 + 0.5 * ch + 3.0),
                          "\" text-anchor=\"middle\" font-family=\"DejaVu Sans\" font-size=\"9\" fill=\"",
                          ink_c, "\">", _esc_xml(ct), "</text>\n")
                end
            end
        end
    end

    if spec.best_cell !== nothing
        bcol_lbl, brow_lbl = spec.best_cell
        if haskey(bx.index, bcol_lbl) && haskey(by.index, brow_lbl)
            rx = bx(bcol_lbl); ry = by(brow_lbl)
            inset = min(1.25, 0.25 * min(cw, ch))
            write(io, "<rect x=\"", _svg_num(rx + inset), "\" y=\"", _svg_num(ry + inset),
                  "\" width=\"", _svg_num(max(1.0, cw - 2.0 * inset)), "\" height=\"",
                  _svg_num(max(1.0, ch - 2.0 * inset)),
                  "\" rx=\"1\" fill=\"none\" stroke=\"", theme.alert, "\" stroke-width=\"2.5\"/>\n")
            write(io, "<text x=\"", _svg_num(rx + 0.5 * cw), "\" y=\"",
                  _svg_num(ry + 0.5 * ch + 4.0),
                  "\" text-anchor=\"middle\" font-family=\"DejaVu Sans\" font-size=\"12\" fill=\"",
                  theme.alert, "\">★</text>\n")
        end
    end

    # Column and row axes (with dynamic striding on both axes)
    c_stride = max(1, cld(max(nc, 1), 10))
    for i in 1:c_stride:nc
        clbl = spec.col_labels[i]
        px = _svg_num(_band_center(bx, clbl))
        write(io, "<line x1=\"", px, "\" y1=\"", _svg_num(h), "\" x2=\"", px,
              "\" y2=\"", _svg_num(h + 4.0), "\" stroke=\"", theme.spine, "\" stroke-width=\"1\"/>\n")
        write(io, "<text x=\"", px, "\" y=\"", _svg_num(h + 15.0),
              "\" text-anchor=\"middle\" font-family=\"DejaVu Sans\" font-size=\"10\" fill=\"",
              theme.ink_muted, "\">", _esc_xml(_svg_trunc_label(clbl, 14)), "</text>\n")
    end
    r_stride = max(1, cld(max(nr, 1), max(2, floor(Int, h / 14.0))))
    for i in 1:r_stride:nr
        rlbl = spec.row_labels[i]
        py = _svg_num(_band_center(by, rlbl))
        write(io, "<line x1=\"0\" y1=\"", py, "\" x2=\"-4\" y2=\"", py,
              "\" stroke=\"", theme.spine, "\" stroke-width=\"1\"/>\n")
        write(io, "<text x=\"-8\" y=\"", py,
              "\" dy=\"0.32em\" text-anchor=\"end\" font-family=\"DejaVu Sans\" font-size=\"10\" fill=\"",
              theme.ink_muted, "\">", _esc_xml(_svg_trunc_label(rlbl, 20)), "</text>\n")
    end
    write(io, "<line x1=\"0\" y1=\"", _svg_num(h), "\" x2=\"", _svg_num(w), "\" y2=\"",
          _svg_num(h), "\" stroke=\"", theme.spine, "\" stroke-width=\"1\"/>\n")
    write(io, "<line x1=\"0\" y1=\"0\" x2=\"0\" y2=\"", _svg_num(h),
          "\" stroke=\"", theme.spine, "\" stroke-width=\"1\"/>\n")

    if !isempty(strip(spec.xlabel))
        write(io, "<text x=\"", _svg_num(0.5 * w), "\" y=\"", _svg_num(h + 33.0),
              "\" text-anchor=\"middle\" font-family=\"DejaVu Sans\" font-size=\"11\" fill=\"",
              theme.ink_muted, "\">", _esc_xml(spec.xlabel), "</text>\n")
    end
    if !isempty(strip(spec.ylabel))
        _svg_write_ylabel(io, spec.ylabel, h, left_m, theme)
    end

    # Right-side legend: discrete swatches OR vertical colorbar + conditional missing swatch
    leg_x = w + 18.0
    extra_leg_h = 0.0
    if is_discrete
        for (di, (_, dlbl, dcol)) in enumerate(spec.discrete)
            ly = (di - 1) * 16.0
            rc = _resolve_svg_color(dcol, theme)
            write(io, "<rect x=\"", _svg_num(leg_x), "\" y=\"", _svg_num(ly),
                  "\" width=\"10\" height=\"10\" fill=\"", rc,
                  "\" stroke=\"", theme.grid, "\" stroke-width=\"0.6\"/>\n")
            write(io, "<text x=\"", _svg_num(leg_x + 14.0), "\" y=\"", _svg_num(ly + 8.5),
                  "\" font-family=\"DejaVu Sans\" font-size=\"9\" fill=\"", theme.ink_muted,
                  "\">", _esc_xml(dlbl), "</text>\n")
        end
        extra_leg_h = length(spec.discrete) * 16.0
        if has_missing
            my = extra_leg_h + 4.0
            write(io, "<rect x=\"", _svg_num(leg_x), "\" y=\"", _svg_num(my),
                  "\" width=\"10\" height=\"10\" fill=\"", theme.missing_fill,
                  "\" stroke=\"", theme.grid, "\" stroke-width=\"0.6\"/>\n")
            write(io, "<text x=\"", _svg_num(leg_x + 14.0), "\" y=\"", _svg_num(my + 8.5),
                  "\" font-family=\"DejaVu Sans\" font-size=\"9\" fill=\"", theme.ink_faint,
                  "\">missing</text>\n")
            extra_leg_h = my + 14.0
        end
    else
        leg_w = 12.0
        leg_h = clamp(h, 40.0, 150.0)
        write(io, "<rect x=\"", _svg_num(leg_x), "\" y=\"0\" width=\"", _svg_num(leg_w),
              "\" height=\"", _svg_num(leg_h), "\" fill=\"url(#", _esc_xml(grad_id),
              ")\" stroke=\"", theme.grid, "\" stroke-width=\"0.6\"/>\n")
        lscale = _LinearScale(cmin, cmax, leg_h, 0.0)
        lvals = Float64[cmin, 0.5 * (cmin + cmax), cmax]
        llbls = _format_uniform_ticks(lvals)
        for (tv, tl) in zip(lvals, llbls)
            write(io, "<text x=\"", _svg_num(leg_x + leg_w + 4.0), "\" y=\"",
                  _svg_num(lscale(tv) + 3.0),
                  "\" font-family=\"DejaVu Sans\" font-size=\"9\" fill=\"", theme.ink_faint,
                  "\">", _esc_xml(tl), "</text>\n")
        end
        extra_leg_h = leg_h + 4.0
        if has_missing
            write(io, "<rect x=\"", _svg_num(leg_x), "\" y=\"", _svg_num(leg_h + 14.0),
                  "\" width=\"10\" height=\"10\" fill=\"", theme.missing_fill,
                  "\" stroke=\"", theme.grid, "\" stroke-width=\"0.6\"/>\n")
            write(io, "<text x=\"", _svg_num(leg_x + 14.0), "\" y=\"", _svg_num(leg_h + 23.0),
                  "\" font-family=\"DejaVu Sans\" font-size=\"9\" fill=\"", theme.ink_faint,
                  "\">missing</text>\n")
            extra_leg_h = leg_h + 28.0
        end
    end
    write(io, "</g>\n")

    used_h = max(top_m + h + bot_m, top_m + extra_leg_h + 6.0)
    return _RenderedPanelSVG(String(take!(io)), String(take!(defs_io)),
                             _SVGLegendItem[], used_h, left_m + xshift, w)
end

# =============================================================================
# Histogram SVG Renderer
# =============================================================================

function _render_histogram_svg(spec::_HistogramPanelSpec, rect::_PanelRect, theme::_SVGTheme;
                               frame_override::Symbol=:auto, ci_override::Symbol=:auto,
                               id_prefix::String="")::_RenderedPanelSVG
    eff_frame = _svg_resolve_frame(spec.frame, frame_override, theme)
    ref_x = Float64[r.value for r in spec.ref_lines if r.axis === :x && isfinite(r.value)]
    xlo_raw, xhi_raw = _svg_finite_extent(spec.x0s, spec.x1s, spec.density_xs, ref_x)
    xlo, xhi = xlo_raw == xhi_raw ? (xlo_raw - 0.5, xhi_raw + 0.5) : (xlo_raw, xhi_raw)

    ref_y = Float64[r.value for r in spec.ref_lines if r.axis !== :x]
    _, yhi_raw = _svg_finite_extent(spec.ys, spec.density_ys, ref_y, Float64[0.0])
    ylo = 0.0
    yhi = yhi_raw > 0.0 ? yhi_raw * 1.08 : 1.0

    ytick_vals, ytick_lbls = _svg_y_ticks_for_domain(ylo, yhi)
    left_m = _svg_left_margin(ytick_lbls, spec.ylabel)
    top_m = 8.0
    right_m = 14.0
    bot_m = isempty(strip(spec.xlabel)) ? 26.0 : 40.0
    w = max(rect.w - left_m - right_m, 40.0)
    h = max(rect.h - top_m - bot_m, 40.0)

    sx = _LinearScale(xlo, xhi, 0.0, w)
    sy = _LinearScale(ylo, yhi, h, 0.0)
    xtick_vals, xtick_lbls = _svg_x_ticks_for_spec(_TickSpec[], xlo, xhi, w, false)
    cid, clip_def = _svg_clip_def(id_prefix, spec.id, w, h)

    io = IOBuffer()
    write(io, "<g transform=\"translate(", _svg_num(rect.x + left_m), ",",
          _svg_num(rect.y + top_m), ")\">\n")
    _svg_grid_h(io, ytick_vals, sy, w, theme)
    write(io, "<g clip-path=\"url(#", _esc_xml(cid), ")\">\n")

    bcol = _resolve_svg_color(spec.bar_color, theme)
    y0_px = sy(0.0)
    for i in 1:min(length(spec.x0s), length(spec.x1s), length(spec.ys))
        x0v = spec.x0s[i]; x1v = spec.x1s[i]; yv = spec.ys[i]
        (isfinite(x0v) && isfinite(x1v) && isfinite(yv)) || continue
        px0 = sx(x0v); px1 = sx(x1v)
        bw = max(0.0, px1 - px0)
        py = sy(yv)
        bh = max(0.0, y0_px - py)
        write(io, "<rect x=\"", _svg_num(px0), "\" y=\"", _svg_num(py),
              "\" width=\"", _svg_num(bw), "\" height=\"", _svg_num(bh),
              "\" fill=\"", bcol, "\" fill-opacity=\"0.75\"/>\n")
    end

    has_density = !isempty(spec.density_xs) && !isempty(spec.density_ys)
    dcol = _resolve_svg_color(spec.density_color, theme)
    if has_density
        dpath = _svg_polyline_path(spec.density_xs, spec.density_ys, sx, sy)
        if !isempty(dpath)
            write(io, "<path d=\"", dpath, "\" fill=\"none\" stroke=\"", dcol,
                  "\" stroke-width=\"1.8\"/>\n")
        end
    end

    _svg_ref_lines(io, spec.ref_lines, sx, sy, w, h, theme)
    write(io, "</g>\n")
    _svg_axes_and_frame(io, xtick_vals, xtick_lbls, sx, ytick_vals, ytick_lbls, sy,
                        w, h, eff_frame, spec.xlabel, spec.ylabel, left_m, theme)
    write(io, "</g>\n")

    leg = if has_density && !isempty(strip(spec.density_name))
        _SVGLegendItem[
            _SVGLegendItem(spec.bar_name, bcol, :rect, "", 0.75),
            _SVGLegendItem(spec.density_name, dcol, :line, "", 1.0),
        ]
    else
        _SVGLegendItem[]
    end
    return _RenderedPanelSVG(String(take!(io)), clip_def, leg, top_m + h + bot_m, left_m, w)
end

# =============================================================================
# Box-and-Whisker SVG Renderer
# =============================================================================

function _render_box_svg(spec::_BoxPanelSpec, rect::_PanelRect, theme::_SVGTheme;
                         frame_override::Symbol=:auto, ci_override::Symbol=:auto,
                         id_prefix::String="")::_RenderedPanelSVG
    eff_frame = _svg_resolve_frame(spec.frame, frame_override, theme)
    horiz = (spec.orientation === :h)
    groups = String[b.group for b in spec.boxes]
    vals = Float64[]
    for b in spec.boxes
        for v in (b.whislo, b.q1, b.med, b.q3, b.whishi, b.mean_val)
            isfinite(v) && push!(vals, v)
        end
        for v in b.outliers
            isfinite(v) && push!(vals, v)
        end
    end
    vlo_raw, vhi_raw = _svg_finite_extent(vals)
    vlo, vhi = _svg_pad_extent(vlo_raw, vhi_raw; fallback=1.0)
    vtick_vals, vtick_lbls = _svg_y_ticks_for_domain(vlo, vhi)

    top_m = 8.0
    right_m = horiz ? 18.0 : 14.0
    bot_m = isempty(strip(spec.xlabel)) ? 26.0 : 40.0
    box_col = theme.series[1]

    io = IOBuffer()
    clip_def = ""
    plot_x = 0.0
    plot_w = 0.0
    if horiz
        left_m = _svg_band_left_margin(groups, spec.ylabel)
        w = max(rect.w - left_m - right_m, 40.0)
        h = max(rect.h - top_m - bot_m, max(length(groups) * 32.0, 56.0))
        plot_x = left_m; plot_w = w
        bs = _BandScale(groups, 0.0, h, 0.3)
        sx = _LinearScale(vlo, vhi, 0.0, w)
        bw = _bandwidth(bs)
        cid, clip_def = _svg_clip_def(id_prefix, spec.id, w, h)

        write(io, "<g transform=\"translate(", _svg_num(rect.x + left_m), ",",
              _svg_num(rect.y + top_m), ")\">\n")
        _svg_grid_v(io, vtick_vals, sx, h, theme)
        write(io, "<g clip-path=\"url(#", _esc_xml(cid), ")\">\n")

        for b in spec.boxes
            yc = bs(b.group); mid = yc + 0.5 * bw
            if isfinite(b.whislo) && isfinite(b.whishi)
                xlo = sx(b.whislo); xhi = sx(b.whishi)
                write(io, "<line x1=\"", _svg_num(xlo), "\" y1=\"", _svg_num(mid),
                      "\" x2=\"", _svg_num(xhi), "\" y2=\"", _svg_num(mid),
                      "\" stroke=\"", theme.ink_muted, "\" stroke-width=\"1.2\"/>\n")
                for vx in (xlo, xhi)
                    write(io, "<line x1=\"", _svg_num(vx), "\" y1=\"", _svg_num(mid - 0.2 * bw),
                          "\" x2=\"", _svg_num(vx), "\" y2=\"", _svg_num(mid + 0.2 * bw),
                          "\" stroke=\"", theme.ink_muted, "\" stroke-width=\"1.2\"/>\n")
                end
            end
            if isfinite(b.q1) && isfinite(b.q3)
                xq1 = sx(b.q1); xq3 = sx(b.q3)
                write(io, "<rect x=\"", _svg_num(min(xq1, xq3)), "\" y=\"", _svg_num(yc),
                      "\" width=\"", _svg_num(max(0.5, abs(xq3 - xq1))), "\" height=\"",
                      _svg_num(bw), "\" fill=\"", box_col, "\" fill-opacity=\"0.55\" stroke=\"",
                      box_col, "\" stroke-width=\"1\"/>\n")
            end
            if isfinite(b.med)
                xm = sx(b.med)
                write(io, "<line x1=\"", _svg_num(xm), "\" y1=\"", _svg_num(yc),
                      "\" x2=\"", _svg_num(xm), "\" y2=\"", _svg_num(yc + bw),
                      "\" stroke=\"", theme.ink_strong, "\" stroke-width=\"2\"/>\n")
            end
            if isfinite(b.mean_val)
                write(io, "<circle cx=\"", _svg_num(sx(b.mean_val)), "\" cy=\"", _svg_num(mid),
                      "\" r=\"2.5\" fill=\"", theme.alert, "\"/>\n")
            end
            for ov in b.outliers
                isfinite(ov) || continue
                write(io, "<circle cx=\"", _svg_num(sx(ov)), "\" cy=\"", _svg_num(mid),
                      "\" r=\"2.0\" fill=\"none\" stroke=\"", theme.alert, "\" stroke-width=\"1\"/>\n")
            end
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
        for grp in groups
            py = _svg_num(_band_center(bs, grp))
            write(io, "<line x1=\"0\" y1=\"", py, "\" x2=\"", inward ? "3.5" : "-4",
                  "\" y2=\"", py, "\" stroke=\"", theme.spine, "\" stroke-width=\"1\"/>\n")
            if inward
                write(io, "<line x1=\"", _svg_num(w), "\" y1=\"", py, "\" x2=\"",
                      _svg_num(w - 3.5), "\" y2=\"", py, "\" stroke=\"", theme.spine,
                      "\" stroke-width=\"1\"/>\n")
            end
            write(io, "<text x=\"-8\" y=\"", py,
                  "\" dy=\"0.32em\" text-anchor=\"end\" font-family=\"DejaVu Sans\" font-size=\"10\" fill=\"",
                  theme.ink_muted, "\">", _esc_xml(_svg_trunc_label(grp, 20)), "</text>\n")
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
        bs = _BandScale(groups, 0.0, w, 0.3)
        sy = _LinearScale(vlo, vhi, h, 0.0)
        bw = _bandwidth(bs)
        cid, clip_def = _svg_clip_def(id_prefix, spec.id, w, h)

        write(io, "<g transform=\"translate(", _svg_num(rect.x + left_m), ",",
              _svg_num(rect.y + top_m), ")\">\n")
        _svg_grid_h(io, vtick_vals, sy, w, theme)
        write(io, "<g clip-path=\"url(#", _esc_xml(cid), ")\">\n")

        for b in spec.boxes
            xc = bs(b.group); mid = xc + 0.5 * bw
            if isfinite(b.whislo) && isfinite(b.whishi)
                ylo_p = sy(b.whislo); yhi_p = sy(b.whishi)
                write(io, "<line x1=\"", _svg_num(mid), "\" y1=\"", _svg_num(ylo_p),
                      "\" x2=\"", _svg_num(mid), "\" y2=\"", _svg_num(yhi_p),
                      "\" stroke=\"", theme.ink_muted, "\" stroke-width=\"1.2\"/>\n")
                for vy in (ylo_p, yhi_p)
                    write(io, "<line x1=\"", _svg_num(mid - 0.2 * bw), "\" y1=\"", _svg_num(vy),
                          "\" x2=\"", _svg_num(mid + 0.2 * bw), "\" y2=\"", _svg_num(vy),
                          "\" stroke=\"", theme.ink_muted, "\" stroke-width=\"1.2\"/>\n")
                end
            end
            if isfinite(b.q1) && isfinite(b.q3)
                yq1 = sy(b.q1); yq3 = sy(b.q3)
                write(io, "<rect x=\"", _svg_num(xc), "\" y=\"", _svg_num(min(yq1, yq3)),
                      "\" width=\"", _svg_num(bw), "\" height=\"", _svg_num(max(0.5, abs(yq1 - yq3))),
                      "\" fill=\"", box_col, "\" fill-opacity=\"0.55\" stroke=\"", box_col,
                      "\" stroke-width=\"1\"/>\n")
            end
            if isfinite(b.med)
                ym = sy(b.med)
                write(io, "<line x1=\"", _svg_num(xc), "\" y1=\"", _svg_num(ym),
                      "\" x2=\"", _svg_num(xc + bw), "\" y2=\"", _svg_num(ym),
                      "\" stroke=\"", theme.ink_strong, "\" stroke-width=\"2\"/>\n")
            end
            if isfinite(b.mean_val)
                write(io, "<circle cx=\"", _svg_num(mid), "\" cy=\"", _svg_num(sy(b.mean_val)),
                      "\" r=\"2.5\" fill=\"", theme.alert, "\"/>\n")
            end
            for ov in b.outliers
                isfinite(ov) || continue
                write(io, "<circle cx=\"", _svg_num(mid), "\" cy=\"", _svg_num(sy(ov)),
                      "\" r=\"2.0\" fill=\"none\" stroke=\"", theme.alert, "\" stroke-width=\"1\"/>\n")
            end
        end

        write(io, "</g>\n")
        inward = (eff_frame === :box)
        stride = max(1, cld(max(length(groups), 1), 8))
        for i in 1:stride:length(groups)
            grp = groups[i]
            px = _svg_num(_band_center(bs, grp))
            write(io, "<line x1=\"", px, "\" y1=\"", _svg_num(h), "\" x2=\"", px,
                  "\" y2=\"", _svg_num(inward ? h - 3.5 : h + 4.0), "\" stroke=\"",
                  theme.spine, "\" stroke-width=\"1\"/>\n")
            if inward
                write(io, "<line x1=\"", px, "\" y1=\"0\" x2=\"", px,
                      "\" y2=\"3.5\" stroke=\"", theme.spine, "\" stroke-width=\"1\"/>\n")
            end
            write(io, "<text x=\"", px, "\" y=\"", _svg_num(h + 15.0),
                  "\" text-anchor=\"middle\" font-family=\"DejaVu Sans\" font-size=\"10\" fill=\"",
                  theme.ink_muted, "\">", _esc_xml(_svg_trunc_label(grp, 14)), "</text>\n")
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

    return _RenderedPanelSVG(String(take!(io)), clip_def, _SVGLegendItem[], used_h, plot_x, plot_w)
end

# =============================================================================
# Event-Study Dot-and-Whisker SVG Renderer
# =============================================================================

function _render_whisker_svg(spec::_WhiskerPanelSpec, rect::_PanelRect, theme::_SVGTheme;
                             frame_override::Symbol=:auto, ci_override::Symbol=:auto,
                             id_prefix::String="")::_RenderedPanelSVG
    eff_frame = _svg_resolve_frame(spec.frame, frame_override, theme)

    xs = Float64[p.x for p in spec.points if isfinite(p.x)]
    xlo_raw, xhi_raw = _svg_finite_extent(xs)
    xpad = max((xhi_raw - xlo_raw) * 0.06, 0.5)
    xlo, xhi = xlo_raw - xpad, xhi_raw + xpad

    all_y = Float64[]
    for p in spec.points
        isfinite(p.y) && push!(all_y, p.y)
        isfinite(p.lo) && push!(all_y, p.lo)
        isfinite(p.hi) && push!(all_y, p.hi)
    end
    for r in spec.ref_lines
        r.axis !== :x && isfinite(r.value) && push!(all_y, r.value)
    end
    ylo_raw, yhi_raw = _svg_finite_extent(all_y)
    ylo, yhi = _svg_pad_extent(ylo_raw, yhi_raw; fallback=1.0)

    ytick_vals, ytick_lbls = _svg_y_ticks_for_domain(ylo, yhi)
    left_m = _svg_left_margin(ytick_lbls, spec.ylabel)
    top_m = 8.0
    right_m = 14.0
    bot_m = isempty(strip(spec.xlabel)) ? 26.0 : 40.0
    w = max(rect.w - left_m - right_m, 40.0)
    h = max(rect.h - top_m - bot_m, 40.0)

    sx = _LinearScale(xlo, xhi, 0.0, w)
    sy = _LinearScale(ylo, yhi, h, 0.0)
    xtick_vals, xtick_lbls = _svg_x_ticks_for_spec(_TickSpec[], xlo_raw, xhi_raw, w, spec.integer_x;
                                                   max_int_ticks=12)

    cid, clip_def = _svg_clip_def(id_prefix, spec.id, w, h)

    io = IOBuffer()
    write(io, "<g transform=\"translate(", _svg_num(rect.x + left_m), ",",
          _svg_num(rect.y + top_m), ")\">\n")
    _svg_grid_h(io, ytick_vals, sy, w, theme)
    write(io, "<g clip-path=\"url(#", _esc_xml(cid), ")\">\n")
    _svg_ref_lines(io, spec.ref_lines, sx, sy, w, h, theme; stroke_width=1.05)

    col = _resolve_svg_color(spec.color, theme)
    cap_w = clamp(w / max(length(spec.points), 1) * 0.3, 3.0, 6.0)

    # Whiskers (+ horizontal caps) — omitted at reference period or missing bounds
    for pt in spec.points
        (pt.is_ref || !isfinite(pt.x) || !isfinite(pt.lo) || !isfinite(pt.hi)) && continue
        px = sx(pt.x); py_lo = sy(pt.lo); py_hi = sy(pt.hi)
        write(io, "<line x1=\"", _svg_num(px), "\" y1=\"", _svg_num(py_lo),
              "\" x2=\"", _svg_num(px), "\" y2=\"", _svg_num(py_hi),
              "\" stroke=\"", col, "\" stroke-width=\"1.4\"/>\n")
        write(io, "<line x1=\"", _svg_num(px - 0.5 * cap_w), "\" y1=\"", _svg_num(py_lo),
              "\" x2=\"", _svg_num(px + 0.5 * cap_w), "\" y2=\"", _svg_num(py_lo),
              "\" stroke=\"", col, "\" stroke-width=\"1.4\"/>\n")
        write(io, "<line x1=\"", _svg_num(px - 0.5 * cap_w), "\" y1=\"", _svg_num(py_hi),
              "\" x2=\"", _svg_num(px + 0.5 * cap_w), "\" y2=\"", _svg_num(py_hi),
              "\" stroke=\"", col, "\" stroke-width=\"1.4\"/>\n")
    end

    # Point markers (hollow at ref period, filled otherwise)
    for pt in spec.points
        (isfinite(pt.x) && isfinite(pt.y)) || continue
        px = sx(pt.x); py = sy(pt.y)
        if pt.is_ref
            write(io, "<circle cx=\"", _svg_num(px), "\" cy=\"", _svg_num(py),
                  "\" r=\"4.5\" fill=\"", theme.panel_bg, "\" stroke=\"", col,
                  "\" stroke-width=\"1.6\"/>\n")
        else
            write(io, "<circle cx=\"", _svg_num(px), "\" cy=\"", _svg_num(py),
                  "\" r=\"3.8\" fill=\"", col, "\" stroke=\"", theme.panel_bg,
                  "\" stroke-width=\"0.8\"/>\n")
        end
    end

    write(io, "</g>\n")
    _svg_axes_and_frame(io, xtick_vals, xtick_lbls, sx, ytick_vals, ytick_lbls, sy,
                        w, h, eff_frame, spec.xlabel, spec.ylabel, left_m, theme)
    write(io, "</g>\n")
    return _RenderedPanelSVG(String(take!(io)), clip_def, _SVGLegendItem[], top_m + h + bot_m, left_m, w)
end

# =============================================================================
# Horizontal Coefficient / Forest Plot SVG Renderer
# =============================================================================

function _render_coef_plot_svg(spec::_CoefPanelSpec, rect::_PanelRect, theme::_SVGTheme;
                               frame_override::Symbol=:auto, ci_override::Symbol=:auto,
                               id_prefix::String="")::_RenderedPanelSVG
    eff_frame = _svg_resolve_frame(spec.frame, frame_override, theme)
    names = String[it.name for it in spec.items]
    left_m = _svg_band_left_margin(names, spec.ylabel; min_m=70.0, max_m=160.0)
    top_m = 8.0
    right_m = 16.0
    bot_m = isempty(strip(spec.xlabel)) ? 26.0 : 40.0
    w = max(rect.w - left_m - right_m, 40.0)
    h = max(rect.h - top_m - bot_m, max(length(names) * 28.0, 90.0))

    all_x = Float64[]
    for it in spec.items
        isfinite(it.effect) && push!(all_x, it.effect)
        isfinite(it.ci_lo) && push!(all_x, it.ci_lo)
        isfinite(it.ci_hi) && push!(all_x, it.ci_hi)
    end
    if spec.logx
        pos = Float64[v for v in all_x if v > 0.0]
        lo = isempty(pos) ? 1.0e-6 : minimum(pos) / 1.3
        hi = isempty(pos) ? 1.0 : maximum(pos) * 1.3
        sx = _LogScale(lo, hi, 0.0, w)
        xtick_vals, xtick_lbls = _svg_y_ticks_for_domain(lo, hi; logscale=true)
    else
        isfinite(spec.ref_value) && push!(all_x, spec.ref_value)
        xlo_raw, xhi_raw = _svg_finite_extent(all_x)
        xlo, xhi = _svg_pad_extent(xlo_raw, xhi_raw; frac=0.12, fallback=0.1)
        sx = _LinearScale(xlo, xhi, 0.0, w)
        xtick_vals, xtick_lbls = _svg_nice_ticks(xlo, xhi, 8; integer=false)
    end
    by = _BandScale(names, 0.0, h, 0.3)
    bw = _bandwidth(by)
    cid, clip_def = _svg_clip_def(id_prefix, spec.id, w, h)

    io = IOBuffer()
    write(io, "<g transform=\"translate(", _svg_num(rect.x + left_m), ",",
          _svg_num(rect.y + top_m), ")\">\n")
    _svg_grid_v(io, xtick_vals, sx, h, theme)
    for nm in names
        ym = _band_center(by, nm)
        write(io, "<line x1=\"0\" y1=\"", _svg_num(ym), "\" x2=\"", _svg_num(w),
              "\" y2=\"", _svg_num(ym), "\" stroke=\"", theme.grid, "\" stroke-width=\"0.5\"/>\n")
    end
    write(io, "<g clip-path=\"url(#", _esc_xml(cid), ")\">\n")

    if isfinite(spec.ref_value) && (!spec.logx || spec.ref_value > 0.0)
        rx = sx(spec.ref_value)
        if isfinite(rx) && -1.0 <= rx <= w + 1.0
            rx = clamp(rx, 0.0, w)
            write(io, "<line x1=\"", _svg_num(rx), "\" y1=\"0\" x2=\"", _svg_num(rx),
                  "\" y2=\"", _svg_num(h), "\" stroke=\"", theme.alert,
                  "\" stroke-width=\"1.1\" stroke-dasharray=\"6,3\"/>\n")
        end
    end

    ccol = _resolve_svg_color(spec.color, theme)
    cap_h = min(6.0, 0.4 * bw)
    for it in spec.items
        ym = _band_center(by, it.name)
        icol = isempty(strip(it.color)) ? ccol : _resolve_svg_color(it.color, theme)
        if isfinite(it.ci_lo) && isfinite(it.ci_hi) &&
           (!spec.logx || (it.ci_lo > 0.0 && it.ci_hi > 0.0))
            x1 = sx(it.ci_lo); x2 = sx(it.ci_hi)
            write(io, "<line x1=\"", _svg_num(x1), "\" y1=\"", _svg_num(ym),
                  "\" x2=\"", _svg_num(x2), "\" y2=\"", _svg_num(ym),
                  "\" stroke=\"", icol, "\" stroke-width=\"1.4\"/>\n")
            for xv in (x1, x2)
                write(io, "<line x1=\"", _svg_num(xv), "\" y1=\"", _svg_num(ym - 0.5 * cap_h),
                      "\" x2=\"", _svg_num(xv), "\" y2=\"", _svg_num(ym + 0.5 * cap_h),
                      "\" stroke=\"", icol, "\" stroke-width=\"1.4\"/>\n")
            end
        end
        if isfinite(it.effect) && (!spec.logx || it.effect > 0.0)
            write(io, "<circle cx=\"", _svg_num(sx(it.effect)), "\" cy=\"", _svg_num(ym),
                  "\" r=\"3.8\" fill=\"", icol, "\" stroke=\"", theme.panel_bg,
                  "\" stroke-width=\"0.9\"/>\n")
        end
    end

    write(io, "</g>\n")
    inward = (eff_frame === :box)
    for i in eachindex(xtick_vals)
        px = sx(xtick_vals[i])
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
              theme.ink_muted, "\">", _esc_xml(xtick_lbls[i]), "</text>\n")
    end
    for nm in names
        py = _svg_num(_band_center(by, nm))
        write(io, "<line x1=\"0\" y1=\"", py, "\" x2=\"", inward ? "3.5" : "-4",
              "\" y2=\"", py, "\" stroke=\"", theme.spine, "\" stroke-width=\"1\"/>\n")
        if inward
            write(io, "<line x1=\"", _svg_num(w), "\" y1=\"", py, "\" x2=\"",
                  _svg_num(w - 3.5), "\" y2=\"", py, "\" stroke=\"", theme.spine,
                  "\" stroke-width=\"1\"/>\n")
        end
        write(io, "<text x=\"-8\" y=\"", py,
              "\" dy=\"0.32em\" text-anchor=\"end\" font-family=\"DejaVu Sans\" font-size=\"10\" fill=\"",
              theme.ink_muted, "\">", _esc_xml(_svg_trunc_label(nm, 20)), "</text>\n")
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
    return _RenderedPanelSVG(String(take!(io)), clip_def, _SVGLegendItem[], top_m + h + bot_m, left_m, w)
end
