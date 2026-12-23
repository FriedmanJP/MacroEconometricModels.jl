# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Pure-Julia multi-panel SVG grid composer, figure title/subtitle/footer layout,
deduplicated external bottom legend engine, `render_svg` public API, and
`MIME"image/svg+xml"` display method (#958).
"""

# =============================================================================
# Panel Dispatch & Natural Sizing
# =============================================================================

function _render_panel_svg(spec::_LinePanelSpec, rect::_PanelRect, theme::_SVGTheme; kwargs...)
    _render_line_svg(spec, rect, theme; kwargs...)
end
function _render_panel_svg(spec::_AreaPanelSpec, rect::_PanelRect, theme::_SVGTheme; kwargs...)
    _render_area_svg(spec, rect, theme; kwargs...)
end
function _render_panel_svg(spec::_BarPanelSpec, rect::_PanelRect, theme::_SVGTheme; kwargs...)
    _render_bar_svg(spec, rect, theme; kwargs...)
end
function _render_panel_svg(spec::_HeatmapPanelSpec, rect::_PanelRect, theme::_SVGTheme; kwargs...)
    _render_heatmap_svg(spec, rect, theme; kwargs...)
end
function _render_panel_svg(spec::_ScatterPanelSpec, rect::_PanelRect, theme::_SVGTheme; kwargs...)
    _render_scatter_svg(spec, rect, theme; kwargs...)
end
function _render_panel_svg(spec::_VBarPanelSpec, rect::_PanelRect, theme::_SVGTheme; kwargs...)
    _render_vbar_svg(spec, rect, theme; kwargs...)
end
function _render_panel_svg(spec::_HistogramPanelSpec, rect::_PanelRect, theme::_SVGTheme; kwargs...)
    _render_histogram_svg(spec, rect, theme; kwargs...)
end
function _render_panel_svg(spec::_BoxPanelSpec, rect::_PanelRect, theme::_SVGTheme; kwargs...)
    _render_box_svg(spec, rect, theme; kwargs...)
end
function _render_panel_svg(spec::_FanPanelSpec, rect::_PanelRect, theme::_SVGTheme; kwargs...)
    _render_fan_svg(spec, rect, theme; kwargs...)
end
function _render_panel_svg(spec::_WhiskerPanelSpec, rect::_PanelRect, theme::_SVGTheme; kwargs...)
    _render_whisker_svg(spec, rect, theme; kwargs...)
end
function _render_panel_svg(spec::_CoefPanelSpec, rect::_PanelRect, theme::_SVGTheme; kwargs...)
    _render_coef_plot_svg(spec, rect, theme; kwargs...)
end
function _render_panel_svg(spec::_OccBinPanelSpec, rect::_PanelRect, theme::_SVGTheme; kwargs...)
    _render_occbin_panel_svg(spec, rect, theme; kwargs...)
end
function _render_panel_svg(spec::Nothing, rect::_PanelRect, theme::_SVGTheme; kwargs...)
    _RenderedPanelSVG("", "", _SVGLegendItem[], rect.h)
end

function _estimate_extra_bot_m(spec::_AbstractPanelSpec, col_w::Float64)::Float64
    if spec isa _BarPanelSpec && spec.orientation !== :h && !isempty(spec.categories)
        lm = 58.0
        w = max(col_w - lm - 14.0, 40.0)
        bs = _BandScale(spec.categories, 0.0, w, 0.15)
        return _svg_band_x_layout(spec.categories, bs, w, lm, spec.xlabel).extra_bot
    elseif spec isa _BoxPanelSpec && spec.orientation !== :h && !isempty(spec.boxes)
        grps = String[b.group for b in spec.boxes]
        lm = 58.0
        w = max(col_w - lm - 14.0, 40.0)
        bs = _BandScale(grps, 0.0, w, 0.3)
        return _svg_band_x_layout(grps, bs, w, lm, spec.xlabel).extra_bot
    elseif spec isa _HeatmapPanelSpec && !isempty(spec.col_labels)
        lm = _svg_band_left_margin(spec.row_labels, spec.ylabel; min_m=64.0, max_m=130.0)
        rm = _heatmap_right_margin(spec.discrete)
        avail_w = max(col_w - lm - rm, 48.0)
        w, _, xshift = _heatmap_geometry(length(spec.row_labels), length(spec.col_labels), avail_w)
        bx = _BandScale(spec.col_labels, 0.0, w, 0.02)
        return _svg_band_x_layout(spec.col_labels, bx, w, lm + xshift, spec.xlabel).extra_bot
    end
    return 0.0
end

function _panel_natural_height(spec::Union{Nothing,_AbstractPanelSpec}, col_w::Float64)::Float64
    spec === nothing && return 200.0
    bot_m = (spec isa _HeatmapPanelSpec) ? (isempty(strip(spec.xlabel)) ? 26.0 : 40.0) :
        (hasproperty(spec, :xlabel) && !isempty(strip(getproperty(spec, :xlabel))) ? 40.0 : 26.0)
    bot_m += _estimate_extra_bot_m(spec, col_w)
    top_m = (spec isa _HeatmapPanelSpec) ? 10.0 : 8.0
    yl_str = hasproperty(spec, :ylabel) ? strip(String(getproperty(spec, :ylabel))) : ""
    min_yl_h = isempty(yl_str) ? 0.0 : min(_measure_text_px(yl_str, 11.0) + 6.0, 130.0)
    inner_h = if spec isa _BarPanelSpec && spec.orientation === :h
        max(length(spec.categories) * 24.0, 48.0)
    elseif spec isa _BoxPanelSpec && spec.orientation === :h
        max(length(spec.boxes) * 32.0, 56.0)
    elseif spec isa _CoefPanelSpec
        max(length(spec.items) * 28.0, 90.0)
    elseif spec isa _HeatmapPanelSpec
        lm = _svg_band_left_margin(spec.row_labels, spec.ylabel; min_m=64.0, max_m=130.0)
        rm = _heatmap_right_margin(spec.discrete)
        _, hm_h, _ = _heatmap_geometry(length(spec.row_labels), length(spec.col_labels), col_w - lm - rm)
        hm_h
    elseif spec isa _ScatterPanelSpec && spec.aspect === :equal
        clamp(col_w - 74.0, 180.0, 310.0)
    elseif spec isa _ScatterPanelSpec && col_w < 200.0
        clamp(0.85 * max(col_w - 60.0, 70.0), 90.0, 160.0)
    else
        inner_est = max(col_w - 72.0, 120.0)
        clamp(0.62 * inner_est, 160.0, 250.0)
    end
    return top_m + max(inner_h, min_yl_h) + bot_m
end

function _wrap_svg_lines(text::AbstractString, max_w::Float64, font_size::Real;
                         bold::Bool=false)::Vector{String}
    s = strip(String(text))
    isempty(s) && return String[]
    words = split(s)
    lines = String[]
    cur = ""
    for w_sub in words
        w = String(w_sub)
        if _measure_text_px(w, font_size; bold=bold) > max_w
            !isempty(cur) && (push!(lines, cur); cur = "")
            chunk = ""
            for ch in w
                cand_c = chunk * string(ch)
                if !isempty(chunk) && _measure_text_px(cand_c, font_size; bold=bold) > max_w
                    push!(lines, chunk)
                    chunk = string(ch)
                else
                    chunk = cand_c
                end
            end
            cur = chunk
            continue
        end
        cand = isempty(cur) ? w : cur * " " * w
        if !isempty(cur) && _measure_text_px(cand, font_size; bold=bold) > max_w
            push!(lines, cur)
            cur = w
        else
            cur = cand
        end
    end
    !isempty(cur) && push!(lines, cur)
    return lines
end

function _panel_default_frame(spec::Union{Nothing,_AbstractPanelSpec}, theme::_SVGTheme)::Symbol
    spec === nothing && return :none
    spec isa _HeatmapPanelSpec && return :none
    hasproperty(spec, :frame) || return :none
    pf = getproperty(spec, :frame)::Symbol
    if spec isa _BarPanelSpec && pf === :auto
        pf = spec.orientation === :h ? :open : :box
    end
    return pf in (:open, :box) ? pf : theme.frame
end

# =============================================================================
# Single-Figure Layout Composer
# =============================================================================

function _compose_figure_body(fig::_FigureSpec, W::Float64, target_H::Float64,
                              theme::_SVGTheme, frame_override::Symbol,
                              ci_override::Symbol, id_prefix::String)
    pad_x = 20.0
    top_pad = 18.0
    bot_pad = 16.0
    col_gap = 18.0
    row_gap = 16.0
    inner_w = max(W - 2.0 * pad_x, 120.0)

    n_panels = length(fig.panels)
    ncols = max(1, fig.ncols <= 0 ? (n_panels <= 2 ? 1 : min(n_panels, 3)) : fig.ncols)
    ncols = min(ncols, max(n_panels, 1))
    nrows = cld(max(n_panels, 1), ncols)
    col_w = (inner_w - col_gap * max(0, ncols - 1)) / ncols

    # Title + subtitle wrapping
    title_lines = _wrap_svg_lines(fig.title, inner_w, 15.0; bold=true)
    sub_lines = _wrap_svg_lines(fig.subtitle, inner_w, 11.0)
    header_h = 0.0
    !isempty(title_lines) && (header_h += length(title_lines) * 20.0)
    !isempty(sub_lines) && (header_h += length(sub_lines) * 15.0 + 2.0)
    header_h > 0.0 && (header_h += 10.0)

    # Note + source wrapping
    note_txt = isempty(strip(fig.note)) ? "" : "Note: " * strip(fig.note)
    src_txt = isempty(strip(fig.source)) ? "" : "Source: " * strip(fig.source)
    note_lines = _wrap_svg_lines(note_txt, inner_w, 9.5)
    src_lines = _wrap_svg_lines(src_txt, inner_w, 9.5)
    footer_h = (isempty(note_lines) ? 0.0 : length(note_lines) * 13.0) +
               (isempty(src_lines) ? 0.0 : length(src_lines) * 13.0)
    footer_h > 0.0 && (footer_h += 8.0)

    # Precompute natural row heights & adjust proportionally if explicit target_H > 0
    raw_row_hs = Float64[]
    for r in 1:nrows
        i0 = (r - 1) * ncols + 1
        i1 = min(r * ncols, n_panels)
        rh = 180.0
        if i0 <= i1
            rh = maximum(_panel_natural_height(fig.panels[idx].spec, col_w) for idx in i0:i1)
        end
        push!(raw_row_hs, rh)
    end
    row_scale = 1.0
    if target_H > 0.0 && !isempty(raw_row_hs)
        avail = max(target_H - top_pad - bot_pad - header_h - footer_h - row_gap * max(0, nrows - 1), 80.0)
        row_scale = clamp(avail / max(sum(raw_row_hs), 1.0), 0.35, 3.0)
    end

    # Unify mixed :open / :box panel frames within the same multi-panel figure (#1036)
    eff_frame_override = frame_override
    if n_panels > 1 && frame_override === :auto
        n_open = 0
        n_box = 0
        for p in fig.panels
            pf = _panel_default_frame(p.spec, theme)
            pf === :open && (n_open += 1)
            pf === :box && (n_box += 1)
        end
        if n_open > 0 && n_box > 0
            eff_frame_override = n_open > n_box ? :open : (n_box > n_open ? :box : theme.frame)
        end
    end

    # First pass at target row heights to measure dynamic heights & legends
    rendered = Vector{_RenderedPanelSVG}(undef, n_panels)
    show_ptitles = fill(false, n_panels)
    pt_lines = Vector{Vector{String}}(undef, n_panels)
    pt_max_w = max(col_w - 8.0, 80.0)
    for idx in 1:n_panels
        r = cld(idx, ncols)
        p = fig.panels[idx]
        show_pt = if n_panels == 1
            !isempty(strip(p.title)) && strip(p.title) != strip(fig.title)
        else
            !isempty(strip(p.title))
        end
        show_ptitles[idx] = show_pt
        pt_lines[idx] = show_pt ? _wrap_svg_lines(strip(p.title), pt_max_w, 11.5; bold=true) : String[]
        rect = _PanelRect(0.0, 0.0, col_w, raw_row_hs[r] * row_scale)
        rendered[idx] = _render_panel_svg(p.spec, rect, theme;
                                          frame_override=eff_frame_override,
                                          ci_override=ci_override,
                                          id_prefix="$(id_prefix)p$(idx)_")
    end

    # Deduplicate figure-level or per-column bottom-row legends (#1036)
    shared_legend = _SVGLegendItem[]
    non_empty_legs = Vector{_SVGLegendItem}[rp.legend for rp in rendered if !isempty(rp.legend)]
    use_fig_legend = false
    if n_panels > 1 && length(non_empty_legs) >= 2 &&
       all(l -> l == non_empty_legs[1], non_empty_legs)
        use_fig_legend = true
        shared_legend = non_empty_legs[1]
    elseif n_panels == 1 && !isempty(rendered[1].legend)
        use_fig_legend = true
        shared_legend = rendered[1].legend
    end

    col_dedup = fill(false, ncols)
    col_last_row = fill(0, ncols)
    if !use_fig_legend && nrows >= 2 && ncols >= 2
        for c in 1:ncols
            c_idxs = Int[(r - 1) * ncols + c for r in 1:nrows if (r - 1) * ncols + c <= n_panels]
            if length(c_idxs) >= 2 && all(i -> !isempty(rendered[i].legend), c_idxs) &&
               all(i -> rendered[i].legend == rendered[c_idxs[1]].legend, c_idxs)
                col_dedup[c] = true
                col_last_row[c] = cld(c_idxs[end], ncols)
            end
        end
    end

    body = IOBuffer()
    defs = IOBuffer()
    y_cursor = top_pad

    # Band 1: Title + Subtitle (centered consistently on 1-column and multi-column figures)
    t_anchor = "middle"
    t_x = 0.5 * W
    for ln in title_lines
        y_cursor += 15.0
        write(body, "<text x=\"", _svg_num(t_x), "\" y=\"", _svg_num(y_cursor),
              "\" text-anchor=\"", t_anchor,
              "\" font-family=\"DejaVu Sans\" font-size=\"15\" font-weight=\"bold\" fill=\"",
              theme.ink_title, "\">", _esc_xml(ln), "</text>\n")
        y_cursor += 5.0
    end
    for ln in sub_lines
        y_cursor += 12.0
        write(body, "<text x=\"", _svg_num(t_x), "\" y=\"", _svg_num(y_cursor),
              "\" text-anchor=\"", t_anchor,
              "\" font-family=\"DejaVu Sans\" font-size=\"11\" fill=\"",
              theme.ink_muted, "\">", _esc_xml(ln), "</text>\n")
        y_cursor += 3.0
    end
    (!isempty(title_lines) || !isempty(sub_lines)) && (y_cursor += 10.0)

    # Band 2: Panel Grid (with wrapped plot-box-centered titles & per-column deduplicated legends)
    for r in 1:nrows
        i0 = (r - 1) * ncols + 1
        i1 = min(r * ncols, n_panels)
        max_pt_lines = i0 <= i1 ? maximum(length(pt_lines[idx]) for idx in i0:i1) : 0
        row_ptitle_h = max_pt_lines > 0 ? (max_pt_lines * 14.5 + 4.0) : 0.0
        row_panel_h = i0 <= i1 ? maximum(rendered[idx].used_height for idx in i0:i1) : 0.0

        row_leg_svg = fill("", i1 >= i0 ? (i1 - i0 + 1) : 0)
        row_leg_h = 0.0
        if !use_fig_legend
            for (k, idx) in enumerate(i0:i1)
                emit_leg = !isempty(rendered[idx].legend) && (!col_dedup[k] || r == col_last_row[k])
                if emit_leg
                    l_str, lh = _svg_layout_legend(rendered[idx].legend, col_w - 20.0;
                                                   font_size=9.5, theme=theme)
                    row_leg_svg[k] = l_str
                    lh > row_leg_h && (row_leg_h = lh)
                end
            end
        end

        for (k, idx) in enumerate(i0:i1)
            c = k - 1
            px = pad_x + c * (col_w + col_gap)
            py = y_cursor + row_ptitle_h
            if show_ptitles[idx] && !isempty(pt_lines[idx])
                lines_p = pt_lines[idx]
                box_cx = rendered[idx].plot_w > 0.0 ?
                    (px + rendered[idx].plot_x + 0.5 * rendered[idx].plot_w) :
                    (px + 0.5 * col_w)
                y_start = py - 5.0 - (length(lines_p) - 1) * 14.5
                for (li, ln) in enumerate(lines_p)
                    half_lw = 0.5 * _measure_text_px(ln, 11.5; bold=true)
                    lo_cx = px + 2.0 + half_lw
                    hi_cx = px + col_w - 2.0 - half_lw
                    ptitle_x = lo_cx <= hi_cx ? clamp(box_cx, lo_cx, hi_cx) : (px + 0.5 * col_w)
                    write(body, "<text x=\"", _svg_num(ptitle_x), "\" y=\"",
                          _svg_num(y_start + (li - 1) * 14.5),
                          "\" text-anchor=\"middle\" font-family=\"DejaVu Sans\" font-size=\"11.5\" font-weight=\"bold\" fill=\"",
                          theme.ink_strong, "\">", _esc_xml(ln), "</text>\n")
                end
            end
            write(body, "<g transform=\"translate(", _svg_num(px), ",", _svg_num(py), ")\">\n",
                  rendered[idx].body, "</g>\n")
            !isempty(rendered[idx].defs) && write(defs, rendered[idx].defs)

            if !use_fig_legend && !isempty(row_leg_svg[k])
                ly = py + rendered[idx].used_height + 4.0
                write(body, "<g transform=\"translate(", _svg_num(px + 10.0), ",",
                      _svg_num(ly), ")\">\n", row_leg_svg[k], "</g>\n")
            end
        end
        y_cursor += row_ptitle_h + row_panel_h + (row_leg_h > 0.0 ? row_leg_h + 6.0 : 0.0)
        r < nrows && (y_cursor += row_gap)
    end

    # Band 3: Figure-Level External Bottom Legend
    if use_fig_legend && !isempty(shared_legend)
        y_cursor += 6.0
        fig_leg_svg, fig_leg_h = _svg_layout_legend(shared_legend, inner_w;
                                                    font_size=9.5, theme=theme)
        if !isempty(fig_leg_svg)
            write(body, "<g transform=\"translate(", _svg_num(pad_x), ",",
                  _svg_num(y_cursor), ")\">\n", fig_leg_svg, "</g>\n")
            y_cursor += fig_leg_h + 4.0
        end
    end

    # Band 4: Flush-left Note / Source Footer
    if !isempty(note_lines) || !isempty(src_lines)
        y_cursor += 8.0
        for ln in note_lines
            y_cursor += 10.0
            write(body, "<text x=\"", _svg_num(pad_x), "\" y=\"", _svg_num(y_cursor),
                  "\" font-family=\"DejaVu Sans\" font-size=\"9.5\" fill=\"",
                  theme.ink_faint, "\">", _esc_xml(ln), "</text>\n")
            y_cursor += 3.0
        end
        for ln in src_lines
            y_cursor += 10.0
            write(body, "<text x=\"", _svg_num(pad_x), "\" y=\"", _svg_num(y_cursor),
                  "\" font-family=\"DejaVu Sans\" font-size=\"9.5\" fill=\"",
                  theme.ink_faint, "\">", _esc_xml(ln), "</text>\n")
            y_cursor += 3.0
        end
    end

    y_cursor += bot_pad
    return (String(take!(body)), String(take!(defs)), y_cursor)
end

# =============================================================================
# Public render_svg API + MIME"image/svg+xml"
# =============================================================================

"""
    render_svg(p::PlotOutput; width=0, height=0, theme=:default, frame=:auto, ci_style=:auto) -> String
    render_svg(plots::AbstractVector{PlotOutput}; ...) -> String
    render_svg(plots::Tuple{Vararg{PlotOutput}}; ...) -> String

Render a `PlotOutput` figure (or sequence of figures) into a standalone,
self-contained UTF-8 SVG 1.1 XML document using pure-Julia scales and bundled
DejaVu Sans text metrics.

# Keyword Arguments
- `width::Int=0`: logical SVG width in pixels (`0` chooses responsive defaults:
  `680` for 1-column, `920` for 2-column, `1140` for `>= 3`-column grids)
- `height::Int=0`: optional target logical height (`0` computes exact snug height)
- `theme::Symbol=:default`: `:default` (white sheet) or `:dark`
- `frame::Symbol=:auto`: `:auto`, `:open`, or `:box` spine style override
- `ci_style::Symbol=:auto`: `:auto`, `:band_dashed`, `:band`, `:dashed`, or `:whisker`
"""
function render_svg(p::PlotOutput; width::Int=0, height::Int=0,
                    theme::Symbol=:default, frame::Symbol=:auto,
                    ci_style::Symbol=:auto)::String
    p.spec === nothing && throw(ArgumentError(
        "PlotOutput has no structured scene specification; cannot render static SVG"))
    width < 0 && throw(ArgumentError("width must be >= 0, got $width"))
    height < 0 && throw(ArgumentError("height must be >= 0, got $height"))
    fig = p.spec::_FigureSpec
    th = _svg_theme(theme; profile=fig.profile, frame=frame, ci_style=ci_style)

    n_panels = length(fig.panels)
    eff_ncols = max(1, fig.ncols <= 0 ? (n_panels <= 2 ? 1 : min(n_panels, 3)) : fig.ncols)
    eff_w = width > 0 ? Float64(width) :
        (eff_ncols <= 1 ? 680.0 : (eff_ncols == 2 ? 920.0 : 1140.0))

    body, defs, total_h = _compose_figure_body(fig, eff_w, Float64(height), th, frame, ci_style, "")
    final_w = round(Int, eff_w)
    final_h = height > 0 ? max(height, ceil(Int, total_h)) : ceil(Int, total_h)

    io = IOBuffer()
    write(io, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n")
    write(io, "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"", string(final_w),
          "\" height=\"", string(final_h), "\" viewBox=\"0 0 ", string(final_w), " ",
          string(final_h), "\">\n")
    if !isempty(defs)
        write(io, "<defs>\n", defs, "</defs>\n")
    end
    write(io, "<rect width=\"100%\" height=\"100%\" fill=\"", th.bg, "\"/>\n")
    write(io, body)
    write(io, "</svg>\n")
    return String(take!(io))
end

function render_svg(plots::AbstractVector{PlotOutput}; width::Int=0, height::Int=0,
                    theme::Symbol=:default, frame::Symbol=:auto,
                    ci_style::Symbol=:auto)::String
    isempty(plots) && throw(ArgumentError("plots vector cannot be empty"))
    width < 0 && throw(ArgumentError("width must be >= 0, got $width"))
    height < 0 && throw(ArgumentError("height must be >= 0, got $height"))
    for (i, p) in enumerate(plots)
        p.spec === nothing && throw(ArgumentError(
            "PlotOutput at index $i has no structured scene specification; cannot render static SVG"))
    end

    first_fig = plots[1].spec::_FigureSpec
    base_th = _svg_theme(theme; profile=first_fig.profile, frame=frame, ci_style=ci_style)
    max_cols = maximum(plots) do p
        fg = p.spec::_FigureSpec
        n_p = length(fg.panels)
        max(1, fg.ncols <= 0 ? (n_p <= 2 ? 1 : min(n_p, 3)) : fg.ncols)
    end
    eff_w = width > 0 ? Float64(width) :
        (max_cols <= 1 ? 680.0 : (max_cols == 2 ? 920.0 : 1140.0))
    per_h = height > 0 ? Float64(height) / length(plots) : 0.0

    defs_all = IOBuffer()
    bodies_all = IOBuffer()
    y_off = 0.0
    for (fi, p) in enumerate(plots)
        fg = p.spec::_FigureSpec
        fth = _svg_theme(theme; profile=fg.profile, frame=frame, ci_style=ci_style)
        b, d, fh = _compose_figure_body(fg, eff_w, per_h, fth, frame, ci_style, "f$(fi)_")
        if fi > 1
            write(bodies_all, "<line x1=\"20\" y1=\"", _svg_num(y_off), "\" x2=\"",
                  _svg_num(eff_w - 20.0), "\" y2=\"", _svg_num(y_off),
                  "\" stroke=\"", base_th.grid, "\" stroke-width=\"1\"/>\n")
            y_off += 10.0
        end
        write(bodies_all, "<g transform=\"translate(0,", _svg_num(y_off), ")\">\n", b, "</g>\n")
        !isempty(d) && write(defs_all, d)
        y_off += fh
    end

    final_w = round(Int, eff_w)
    final_h = height > 0 ? max(height, ceil(Int, y_off)) : ceil(Int, y_off)
    defs_str = String(take!(defs_all))

    io = IOBuffer()
    write(io, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n")
    write(io, "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"", string(final_w),
          "\" height=\"", string(final_h), "\" viewBox=\"0 0 ", string(final_w), " ",
          string(final_h), "\">\n")
    if !isempty(defs_str)
        write(io, "<defs>\n", defs_str, "</defs>\n")
    end
    write(io, "<rect width=\"100%\" height=\"100%\" fill=\"", base_th.bg, "\"/>\n")
    write(io, String(take!(bodies_all)))
    write(io, "</svg>\n")
    return String(take!(io))
end

function render_svg(plots::Tuple{Vararg{PlotOutput}}; kwargs...)::String
    return render_svg(PlotOutput[plots...]; kwargs...)
end

function Base.show(io::IO, ::MIME"image/svg+xml", p::PlotOutput)
    write(io, render_svg(p))
end
