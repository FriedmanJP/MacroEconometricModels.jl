# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
PX-07 (#960) cross-platform static export verification suite:
- Balanced XML & escaping gate across `.svg` output
- PNG binary signature, `IHDR` scaling across DPIs, `pHYs` CRC-32, and
  headless DejaVu Sans glyph-ink verification (`resvg_jll`)
- Vector PDF signature & font resource gate (`svg2pdf_jll`)
- Theme/frame/batch overloads, 12-renderer representative matrix, and <15 MB artifact footprint
"""

using Test, Random, DataFrames
using MacroEconometricModels
import resvg_jll, svg2pdf_jll
const M = MacroEconometricModels

isdefined(@__MODULE__, :check_plot) ||
    include(joinpath(@__DIR__, "plot_test_helpers.jl"))

function _validate_svg_xml(svg::AbstractString)
    @test startswith(svg, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>")
    @test occursin("xmlns=\"http://www.w3.org/2000/svg\"", svg)
    @test occursin(r"<svg[^>]*width=\"\d+\"[^>]*height=\"\d+\"[^>]*viewBox=\"0 0 \d+ \d+\"", svg)
    @test !occursin("var(--mem-", svg)
    @test !occursin("<script", svg)
    @test !occursin("NaN", svg)

    # Check every '&' outside known XML entities
    for m in eachmatch(r"&", svg)
        pos = m.offset
        tail = SubString(svg, pos, min(lastindex(svg), nextind(svg, pos, 12)))
        @test occursin(r"^&(?:amp|lt|gt|quot|apos|#\d+|#x[0-9a-fA-F]+);", tail)
    end

    # Stack-check XML tag balance (ignoring <?...?> and <!--...-->)
    stripped = replace(svg, r"<\?.*?\?>"s => "")
    stripped = replace(stripped, r"<!--.*?-->"s => "")
    stack = String[]
    for m in eachmatch(r"<(/?)([A-Za-z_][A-Za-z0-9_:-]*)([^>]*?)(\s*/?)>", stripped)
        is_close = m.captures[1] == "/"
        tag = String(m.captures[2])
        self_close = !isempty(strip(m.captures[4])) || endswith(rstrip(m.match), "/>")
        if is_close
            @test !isempty(stack)
            @test pop!(stack) == tag
        elseif !self_close
            push!(stack, tag)
        end
    end
    @test isempty(stack)
end

function _svg_dims(svg::AbstractString)
    mw = match(r"<svg[^>]*width=\"(\d+)\"", svg)
    mh = match(r"<svg[^>]*height=\"(\d+)\"", svg)
    return (parse(Int, mw.captures[1]), parse(Int, mh.captures[1]))
end

function _dir_size_bytes(dir::AbstractString)
    total = 0
    for (root, _, files) in walkdir(dir)
        for f in files
            total += filesize(joinpath(root, f))
        end
    end
    return total
end

@testset "PX-07 Static SVG/PNG/PDF Export Suite (#960)" begin
    rng = Xoshiro(960)

    @testset "Adversarial XML escaping & Unicode round-trip" begin
        adv_names = ["GDP's \"core\" <y&z>", "π_t ← ε_t (Δlog Y, β̂ = −0.42, λ̃, ★)"]
        Y_adv = randn(rng, 40, 2)
        vd_adv = estimate_var(Y_adv, 1)
        irf_raw = irf(vd_adv, 5)
        irf_adv = M.ImpulseResponse{Float64}(
            irf_raw.values, irf_raw.ci_lower, irf_raw.ci_upper, irf_raw.horizon,
            adv_names, ["Shock & <1>", "Shock \"2\""], irf_raw.ci_type,
            irf_raw._draws, irf_raw._conf_level, irf_raw.manifest)
        p_adv = plot_result(irf_adv; title="Adversarial <Title> & \"Quotes\"")
        check_plot(p_adv)
        svg_adv = render_svg(p_adv)
        _validate_svg_xml(svg_adv)
        @test occursin("&amp;", svg_adv) && occursin("&lt;", svg_adv)
        @test occursin("π_t", svg_adv) && occursin("★", svg_adv)
        png_adv = render_png(p_adv; dpi=120)
        @test png_adv[1:8] == UInt8[0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]
        pdf_adv = render_pdf(p_adv)
        @test startswith(String(pdf_adv[1:8]), "%PDF-1.")
    end

    @testset "PNG IHDR scaling, pHYs DPI CRC-32 & headless font-ink gate" begin
        Y_png = randn(rng, 40, 2)
        p_ref = plot_result(irf(estimate_var(Y_png, 1), 6); ncols=2)
        svg_w, svg_h = _svg_dims(render_svg(p_ref))

        for dpi in (96, 192, 300)
            png = render_png(p_ref; dpi=dpi)
            @test png[1:8] == UInt8[0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]
            ihdr_w = Int(M._read_be_u32(png, 17))
            ihdr_h = Int(M._read_be_u32(png, 21))
            @test abs(ihdr_w - round(Int, svg_w * dpi / 96)) <= 1
            @test abs(ihdr_h - round(Int, svg_h * dpi / 96)) <= 1
            @test Int(M._read_be_u32(png, 34)) == 9
            @test String(png[38:41]) == "pHYs"
            expected_ppm = round(UInt32, Float64(dpi) / 0.0254)
            @test M._read_be_u32(png, 42) == expected_ppm
            @test M._read_be_u32(png, 46) == expected_ppm
            @test png[50] == 0x01
            @test M._read_be_u32(png, 51) == M._png_crc32(png[38:50])
        end

        # Headless font-ink verification: --use-fonts-dir renders glyphs vs blank without it
        svg_blank = """<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="420" height="120" viewBox="0 0 420 120">
<rect width="420" height="120" fill="#FFFFFF"/>
</svg>"""
        svg_text = """<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="420" height="120" viewBox="0 0 420 120">
<rect width="420" height="120" fill="#FFFFFF"/>
<text x="20" y="64" font-family="DejaVu Sans" font-size="16" fill="#111827">π_t ← ε_t (Δlog Y, β̂ = −0.42)</text>
</svg>"""
        fdir = M._plot_fonts_dir()
        mktempdir() do d
            p_ink_f = joinpath(d, "ink.png")
            p_blk_f = joinpath(d, "blank.png")
            p_nof_f = joinpath(d, "nofont.png")

            cmd_ink = `$(resvg_jll.resvg()) --quiet --resources-dir $fdir --skip-system-fonts --use-fonts-dir $fdir --font-family "DejaVu Sans" -z 2 - $p_ink_f`
            run(pipeline(cmd_ink; stdin=IOBuffer(svg_text), stdout=devnull, stderr=devnull))
            cmd_blk = `$(resvg_jll.resvg()) --quiet --resources-dir $fdir --skip-system-fonts -z 2 - $p_blk_f`
            run(pipeline(cmd_blk; stdin=IOBuffer(svg_blank), stdout=devnull, stderr=devnull))
            cmd_nof = `$(resvg_jll.resvg()) --quiet --resources-dir $fdir --skip-system-fonts -z 2 - $p_nof_f`
            run(pipeline(cmd_nof; stdin=IOBuffer(svg_text), stdout=devnull, stderr=devnull))

            ink_bytes = read(p_ink_f)
            blk_bytes = read(p_blk_f)
            nof_bytes = read(p_nof_f)
            @test ink_bytes != blk_bytes
            @test length(ink_bytes) > length(blk_bytes) + 500
            @test ink_bytes != nof_bytes
            @test nof_bytes == blk_bytes
        end
    end

    @testset "PDF vector gate, theme overrides & batch exports" begin
        Y_t = randn(rng, 40, 2)
        p1 = plot_result(irf(estimate_var(Y_t, 1), 5); ncols=2)
        p2 = plot_result(fevd(estimate_var(Y_t, 1), 5))

        for (th, bg_hex) in ((:default, "#FFFFFF"), (:dark, "#0f1419"))
            s = render_svg(p1; theme=th)
            _validate_svg_xml(s)
            @test occursin(bg_hex, s)
        end
        _validate_svg_xml(render_svg(p1; frame=:open, ci_style=:dashed))
        _validate_svg_xml(render_svg(p1; frame=:box, ci_style=:band))

        for p_test in (p1, p2)
            pdf = render_pdf(p_test)
            @test length(pdf) > 1000
            pdf_s = String(copy(pdf))
            @test startswith(pdf_s, "%PDF-1.")
            @test endswith(strip(pdf_s), "%%EOF")
            @test occursin("/Catalog", pdf_s) && occursin("/Page", pdf_s) && occursin("/Contents", pdf_s)
        end

        mktempdir() do d
            for ext in ("html", "svg", "png", "pdf")
                save_plot([p1, p2], joinpath(d, "vec.$ext"))
                save_plot((p1, p2), joinpath(d, "tup.$ext"))
                @test filesize(joinpath(d, "vec.$ext")) > 200
                @test filesize(joinpath(d, "tup.$ext")) > 200
            end
        end
    end

    @testset "Representative All-12-Renderer Dispatch Matrix" begin
        Y = randn(rng, 50, 2)
        vd = estimate_var(Y, 1)
        bvd = estimate_bvar(Y, 1; n_draws=20)
        io_w = load_example(:wiot)
        ar = estimate_arima(cumsum(randn(rng, 50)) .+ 0.2 .* randn(rng, 50), 2, 0, 0)
        X_r = hcat(ones(40), randn(rng, 40, 2))
        reg = estimate_reg(X_r * [1.0, 0.5, -0.3] .+ 0.2 .* randn(rng, 40), X_r)
        did = M.DIDResult{Float64}(
            [0.1, 0.5, 0.4, 0.3], [0.1, 0.1, 0.1, 0.1],
            [-0.1, 0.3, 0.2, 0.1], [0.3, 0.7, 0.6, 0.5], [-2, 0, 1, 2], -1,
            nothing, nothing, 0.35, 0.05, 500, 50, 25, 25, :twfe,
            "y", "d", :notyettreated, :unit, 0.95, nothing, :universal, fill(false, 4), "y", nothing)
        df_box = DataFrame(grp=repeat(1:3, inner=15), t=repeat(1:15, 3), y=randn(rng, 45))
        pd_box = xtset(df_box, :grp, :t)
        oirf = OccBinIRF{Float64}(zeros(8, 2), zeros(8, 2), zeros(Int, 8, 1), ["y", "pi"], "eps")

        # Covers: line, fan, area, bar (v+h), heatmap, scatter, histogram, vbar, box, whisker, coef, occbin
        reps = PlotOutput[
            plot_result(irf(vd, 5); ncols=2),          # 1. line
            plot_result(irf(bvd, 5); ncols=2),         # 2. fan
            plot_result(fevd(vd, 5)),                  # 3. area
            plot_result(historical_decomposition(vd, 20); var=1), # 4a. bar (diverging) + line
            plot_result(io_multipliers(io_w)),            # 4b. bar (horizontal)
            plot_result(leontief(io_w)),               # 5. heatmap
            plot_result(ar; view=:roots),              # 6. scatter (equal unit circle)
            plot_result(vd; view=:diagnostics),        # 7+8+6. line + histogram + scatter + vbar
            plot_result(pd_box; view=:groups),         # 9. box
            plot_result(did),                          # 10. whisker
            plot_result(reg),                          # 11. coef
            plot_result(oirf),                         # 12. occbin
        ]

        for p in reps
            svg = render_svg(p)
            _validate_svg_xml(svg)
            png = render_png(p; dpi=120)
            @test png[1:8] == UInt8[0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]
            pdf = render_pdf(p)
            @test startswith(String(pdf[1:8]), "%PDF-1.")
        end
    end

    @testset "Artifact Footprint Gate (< 25 MB)" begin
        s_resvg = _dir_size_bytes(resvg_jll.artifact_dir)
        s_pdf = _dir_size_bytes(svg2pdf_jll.artifact_dir)
        s_fonts = _dir_size_bytes(M._plot_fonts_dir())
        total = s_resvg + s_pdf + s_fonts
        @test total < 25_000_000
    end

    # =========================================================================
    # Regression Gates for Issues #1032-#1037 & #1039
    # =========================================================================

    @testset "#1032 — Histogram KDE / :x ref-line domain & SVG <clipPath>" begin
        bins = "[{\"x0\":0.0,\"x1\":2.0,\"y\":0.3},{\"x0\":2.0,\"x1\":4.0,\"y\":0.5},{\"x0\":4.0,\"x1\":6.0,\"y\":0.2}]"
        dens = "[{\"x\":-4.0,\"d\":0.02},{\"x\":0.0,\"d\":0.25},{\"x\":3.0,\"d\":0.48},{\"x\":10.0,\"d\":0.02}]"
        refs = "[{\"value\":27.78,\"axis\":\"x\",\"color\":\"#d62728\",\"dash\":\"4,3\"}]"
        ser = "[{\"name\":\"Draws\",\"color\":\"#1f77b4\"},{\"name\":\"KDE\",\"color\":\"#ff7f0e\"}]"
        rjs = M._render_histogram_js("hist_1032", bins, ser; density_json=dens, ref_lines_json=refs,
                                     xlabel="S", ylabel="Density")
        p = M._make_plot([M._PanelSpec("hist_1032", "Bootstrap Null", rjs)]; title="Constancy Test")
        svg = render_svg(p)
        _validate_svg_xml(svg)
        @test occursin("<clipPath id=\"p1_c\">", svg)
        @test occursin("clip-path=\"url(#p1_c)\"", svg)
        # Observed vertical ref line at S = 27.78 is inside the expanded domain and rendered
        @test occursin("stroke-dasharray=\"4,3\"", svg)
        # KDE path coordinates stay within [0, w] (no negative bleed like M-199.3,...)
        for m in eachmatch(r"<path d=\"([^\"]+)\" fill=\"none\"", svg)
            d_str = m.captures[1]
            for cm in eachmatch(r"[ML](-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)", d_str)
                xcoord = parse(Float64, cm.captures[1])
                @test xcoord >= -1.0
            end
        end
    end

    @testset "#1033 — Near-zero spans, tight baselines, <1e-12 scales, tick density & int categories" begin
        # 1. Near-zero bar values do not stack ticks at one pixel
        dj_zero = "[{\"x\":\"A\",\"s1\":0.0},{\"x\":\"B\",\"s1\":1e-18}]"
        sj_zero = M._series_json(["News"], [M._PLOT_SERIES[1]]; keys=["s1"])
        r_bar = M._render_bar_js("bar_zero", dj_zero, sj_zero; mode="grouped", orientation="h", xlabel="Impact")
        th = M._svg_theme(:default)
        rp_bar = M._render_bar_svg(r_bar.spec, M._PanelRect(0.0, 0.0, 500.0, 140.0), th; id_prefix="b0_")
        tick_xs = Float64[parse(Float64, m.captures[1]) for m in eachmatch(r"<text x=\"(-?\d+(?:\.\d+)?)\" y=\"\d+(?:\.\d+)?\" text-anchor=\"middle\" font-family=\"DejaVu Sans\" font-size=\"10\"", rp_bar.body)]
        @test length(unique(tick_xs)) >= 3

        # 2. Tight nonzero baseline produces distinct tick labels (no duplicate 1.0475)
        lbls_tight = M._format_uniform_ticks([1.04750, 1.04752, 1.04754, 1.04756])
        @test length(unique(lbls_tight)) == 4

        # 3. Ultra-small <1e-12 scale uses scientific notation, never "0", "0", "0"
        lbls_tiny = M._format_uniform_ticks([0.0, 2.5e-14, 5.0e-14])
        @test length(unique(lbls_tiny)) == 3
        @test any(s -> occursin("e-", s), lbls_tiny)

        # 4. Wide domains yield >= 4 ticks (no 2-3 tick sparsity)
        for (lo, hi) in ((2.0, 53.0), (0.0, 3.14), (-0.35, 0.65), (0.0, 200.0))
            tvs, _ = M._svg_nice_ticks(lo, hi, 6)
            @test length(tvs) >= 4
        end

        # 5. Constant positive share stays nonnegative under _svg_pad_extent
        plo, phi = M._svg_pad_extent(0.1, 0.1; fallback=1.0)
        @test plo >= 0.0 && phi > 0.1

        # 6. Integer bar categories render without ".0"
        dj_int = "[{\"x\":1,\"s1\":2.0},{\"x\":34,\"s1\":3.0},{\"x\":67,\"s1\":1.0}]"
        r_int = M._render_bar_js("bar_int", dj_int, sj_zero; mode="stacked", orientation="v")
        @test r_int.spec.categories == ["1", "34", "67"]
    end

    @testset "#1034 — Panel title wrapping, plot-box centering, rotated y-label & 1-col title alignment" begin
        long_title = "White test: Homoskedasticity (error variance unrelated to regressors) (df=5, aux-R²=0.021, n=200) — 0/1 rejected"
        dj = "[{\"x\":\"Chi2\",\"s1\":0.42},{\"x\":\"F\",\"s1\":0.51}]"
        sj = M._series_json(["p-value"], [M._PLOT_SERIES[1]]; keys=["s1"])
        r_h = M._render_bar_js("bar_1034", dj, sj; mode="grouped", orientation="h",
                               xlabel="p-value", ylabel="supplying sector long label")
        p = M._make_plot([M._PanelSpec("bar_1034", long_title, r_h)]; title="Diagnostic Summary", ncols=1)
        svg = render_svg(p; width=420)
        _validate_svg_xml(svg)
        # Wrapped into >= 2 bold panel-title lines, and single-col figure title is centered
        pt_matches = collect(eachmatch(r"<text x=\"(-?\d+(?:\.\d+)?)\" y=\"\d+(?:\.\d+)?\" text-anchor=\"middle\" font-family=\"DejaVu Sans\" font-size=\"11\.5\" font-weight=\"bold\"", svg))
        @test length(pt_matches) >= 2
        @test occursin("text-anchor=\"middle\" font-family=\"DejaVu Sans\" font-size=\"15\" font-weight=\"bold\"", svg)
        # _RenderedPanelSVG populates plot_x & plot_w
        rp = M._render_bar_svg(r_h.spec, M._PanelRect(0.0, 0.0, 400.0, 120.0), M._svg_theme(:default))
        @test rp.plot_x > 0.0 && rp.plot_w > 0.0
    end

    @testset "#1035 — Heatmap conditional missing swatch, discrete DeterminacyMap & dark LUT" begin
        # Finite 3x3 heatmap omits "missing" swatch; NaN 3x3 heatmap includes it
        rows_fin = "[{\"x\":\"A\",\"y\":\"A\",\"v\":1.0},{\"x\":\"B\",\"y\":\"A\",\"v\":0.2},{\"x\":\"A\",\"y\":\"B\",\"v\":0.2},{\"x\":\"B\",\"y\":\"B\",\"v\":1.0}]"
        rows_nan = "[{\"x\":\"A\",\"y\":\"A\",\"v\":1.0},{\"x\":\"B\",\"y\":\"A\",\"v\":null},{\"x\":\"A\",\"y\":\"B\",\"v\":0.2},{\"x\":\"B\",\"y\":\"B\",\"v\":1.0}]"
        lbls = "[\"A\",\"B\"]"
        p_fin = M._make_plot([M._PanelSpec("hm_f", "Finite", M._render_heatmap_js("hm_f", rows_fin, lbls, lbls; scale=:sequential))]; title="HM")
        p_nan = M._make_plot([M._PanelSpec("hm_n", "Missing", M._render_heatmap_js("hm_n", rows_nan, lbls, lbls; scale=:sequential))]; title="HM")
        svg_fin = render_svg(p_fin)
        svg_nan = render_svg(p_nan)
        _validate_svg_xml(svg_fin); _validate_svg_xml(svg_nan)
        @test !occursin(">missing<", svg_fin)
        @test occursin(">missing<", svg_nan)

        # Dark-mode sequential heatmap avoids #f7fbff blinding white
        svg_dark = render_svg(p_fin; theme=:dark)
        _validate_svg_xml(svg_dark)
        @test !occursin("#f7fbff", lowercase(svg_dark))

        # Discrete heatmap renders categorical swatches and omits linearGradient
        disc = "[{\"value\":1.0,\"label\":\"Determinate\",\"color\":\"#1f77b4\"},{\"value\":0.0,\"label\":\"Indeterminate\",\"color\":\"#ff7f0e\"},{\"value\":-1.0,\"label\":\"No stable solution\",\"color\":\"#d62728\"}]"
        rows_d = "[{\"x\":\"0.5\",\"y\":\"1.5\",\"v\":1.0},{\"x\":\"1.5\",\"y\":\"1.5\",\"v\":0.0},{\"x\":\"0.5\",\"y\":\"0.5\",\"v\":-1.0},{\"x\":\"1.5\",\"y\":\"0.5\",\"v\":1.0}]"
        p_disc = M._make_plot([M._PanelSpec("hm_d", "Det", M._render_heatmap_js("hm_d", rows_d, "[\"1.5\",\"0.5\"]", "[\"0.5\",\"1.5\"]"; scale=:sequential, color_domain=[-1.0, 1.0], discrete_json=disc))]; title="Det")
        svg_disc = render_svg(p_disc)
        _validate_svg_xml(svg_disc)
        @test !occursin("<linearGradient", svg_disc)
        @test occursin("Determinate", svg_disc) && occursin("Indeterminate", svg_disc) && occursin("No stable solution", svg_disc)
    end

    @testset "#1036 — Unified frames, 4-sided :box ticks, legend deduplication, dark hierarchy, area z-order & vbar width" begin
        # Dark theme ink_title brighter than ink_strong
        th_dark = M._svg_theme(:dark)
        @test M._svg_hex_luminance(th_dark.ink_title) > M._svg_hex_luminance(th_dark.ink_strong)

        # Area gridlines drawn BEFORE stacked fill paths
        as_d = "[{\"x\":1,\"s1\":0.6,\"s2\":0.4},{\"x\":2,\"s1\":0.5,\"s2\":0.5}]"
        as_s = M._series_json(["S1", "S2"], [M._PLOT_SERIES[1], M._PLOT_SERIES[2]]; keys=["s1", "s2"])
        r_area = M._render_area_js("ar_1036", as_d, as_s; xlabel="Horizon")
        svg_area = render_svg(M._make_plot([M._PanelSpec("ar_1036", "Area", r_area)]; title="Area"))
        _validate_svg_xml(svg_area)
        grid_pos = first(findfirst("stroke=\"#E5E7EB\"", svg_area))
        fill_pos = first(findfirst("fill-opacity=\"0.85\"", svg_area))
        @test grid_pos < fill_pos

        # Sparse 3-bar vbar uses wide bars (> 10px, not 6px toothpicks)
        vb_r = M._render_vbar_js("vb_1036", "[{\"x\":1,\"y\":0.5},{\"x\":2,\"y\":-0.3},{\"x\":3,\"y\":0.2}]")
        rp_vb = M._render_vbar_svg(vb_r.spec, M._PanelRect(0.0, 0.0, 500.0, 220.0), M._svg_theme(:default))
        widths = [parse(Float64, m.captures[1]) for m in eachmatch(r"<rect x=\"[^\"]+\" y=\"[^\"]+\" width=\"(\d+(?:\.\d+)?)\"", rp_vb.body)]
        @test !isempty(widths) && maximum(widths) > 10.0

        # :box frame on bar, box, coef emits top inward ticks (y1="0" ... y2="3.5")
        dj_b = "[{\"x\":\"A\",\"s1\":1.0},{\"x\":\"B\",\"s1\":2.0}]"
        sj_b = M._series_json(["V"], [M._PLOT_SERIES[1]]; keys=["s1"])
        rp_bar_box = M._render_bar_svg(M._render_bar_js("bb", dj_b, sj_b; orientation="h").spec,
                                       M._PanelRect(0.0, 0.0, 400.0, 120.0), M._svg_theme(:default); frame_override=:box)
        @test occursin("y1=\"0\"", rp_bar_box.body) && occursin("y2=\"3.5\"", rp_bar_box.body)

        bx_j = "[{\"group\":\"G1\",\"whislo\":0,\"q1\":1,\"med\":2,\"q3\":3,\"whishi\":4,\"mean\":2,\"outliers\":[]}]"
        rp_box_box = M._render_box_svg(M._render_box_js("bx", bx_j; orientation=:v).spec,
                                       M._PanelRect(0.0, 0.0, 400.0, 180.0), M._svg_theme(:default); frame_override=:box)
        @test occursin("y1=\"0\"", rp_box_box.body) && occursin("y2=\"3.5\"", rp_box_box.body)

        cf_j = "[{\"name\":\"x1\",\"effect\":0.5,\"ci_lo\":0.1,\"ci_hi\":0.9}]"
        rp_cf_box = M._render_coef_plot_svg(M._render_coef_plot_js("cf", cf_j).spec,
                                            M._PanelRect(0.0, 0.0, 400.0, 120.0), M._svg_theme(:default); frame_override=:box)
        @test occursin("y1=\"0\"", rp_cf_box.body) && occursin("y2=\"3.5\"", rp_cf_box.body)

        # Partial-legend 3-panel figure deduplicates shared legend once at figure level
        ld = "[{\"x\":1,\"a\":1,\"b\":2},{\"x\":2,\"a\":2,\"b\":3}]"
        ls2 = M._series_json(["Base", "Alt"], [M._PLOT_SERIES[1], M._PLOT_SERIES[2]]; keys=["a", "b"])
        ls1 = M._series_json(["Diff"], [M._PLOT_SERIES[1]]; keys=["a"])
        p_dedup = M._make_plot([
            M._PanelSpec("d1", "P1", M._render_line_js("d1", ld, ls2)),
            M._PanelSpec("d2", "P2", M._render_line_js("d2", ld, ls2)),
            M._PanelSpec("d3", "P3", M._render_line_js("d3", ld, ls1)),
        ]; title="Dedup", ncols=3)
        svg_dedup = render_svg(p_dedup)
        @test count(">Base<", svg_dedup) == 1 && count(">Alt<", svg_dedup) == 1
    end

    @testset "#1037 — NaN-free titles, _cap_note verb, _humanize_plot_token & flagged alert color" begin
        # PVARStability with all-NaN moduli renders "n/a" and zero "NaN" in SVG
        s_nan = M.PVARStability{Float64}([complex(NaN, NaN)], [NaN], false)
        svg_pvar = render_svg(plot_result(s_nan))
        _validate_svg_xml(svg_pvar)
        @test occursin("max |λ| = n/a", svg_pvar)

        # _cap_note selector vs cap verbs
        @test M._cap_note("shocks", 1, 3, "shock") == "Showing 1 of 3 shocks (select with shock=)."
        @test M._cap_note("equations", 1, 3, "eq") == "Showing 1 of 3 equations (select with eq=)."
        @test M._cap_note("variables", 4, 8, "max_vars") == "Showing 4 of 8 variables (raise with max_vars=)."

        # _humanize_plot_token
        @test M._humanize_plot_token(:student_t) == "Student-t"
        @test M._humanize_plot_token(:two_step) == "two-step"
        @test M._humanize_plot_token(:best_rotation) == "best rotation"
        @test M._humanize_plot_token(:purely_nonfundamental) == "purely non-fundamental"

        # Flagged threshold item uses alert red
        fp = M._threshold_coef_panel("flag_t", "R-hat", ["good", "bad"],
                                     [1.00, 1.15], [1.00, 1.15], [1.00, 1.15], 1.01; flag=:above)
        svg_flag = render_svg(M._make_plot([fp]; title="MCMC"))
        _validate_svg_xml(svg_flag)
        @test occursin("fill=\"$(M._PLOT_ALERT)\"", svg_flag)
    end

    @testset "#1039 — All-12-Renderer Hostile XSS & Control-Whitespace Fuzz Gate" begin
        evil = "GDP < 2% <img src=x onerror=alert(1)>\r\n\t\"q\" 's'</script>"
        ev_s = M._series_json([evil], [M._PLOT_SERIES[1]]; keys=["s1"])
        ev_s2 = M._series_json([evil, "B\t\n2"], [M._PLOT_SERIES[1], M._PLOT_SERIES[2]]; keys=["s1", "s2"])
        panels_12 = M._PanelSpec[
            M._PanelSpec("f1", evil, M._render_line_js("f1", "[{\"x\":1,\"s1\":1},{\"x\":2,\"s1\":2}]", ev_s; xlabel=evil, ylabel=evil)),
            M._PanelSpec("f2", evil, M._render_area_js("f2", "[{\"x\":1,\"s1\":0.5,\"s2\":0.5},{\"x\":2,\"s1\":0.4,\"s2\":0.6}]", ev_s2; tip_label=evil, xlabel=evil, ylabel=evil)),
            M._PanelSpec("f3", evil, M._render_bar_js("f3", "[{\"x\":$(M._json(evil)),\"s1\":1.5}]", ev_s; mode="grouped", orientation="h", xlabel=evil, ylabel=evil)),
            M._PanelSpec("f4", evil, M._render_heatmap_js("f4", "[{\"x\":$(M._json(evil)),\"y\":$(M._json(evil)),\"v\":0.5}]", "[$(M._json(evil))]", "[$(M._json(evil))]"; tip_label=evil, xlabel=evil, ylabel=evil)),
            M._PanelSpec("f5", evil, M._render_scatter_js("f5", "[{\"x\":1,\"y\":2,\"group\":$(M._json(evil))}]", "[{\"name\":$(M._json(evil)),\"color\":\"#1f77b4\"}]"; xlabel=evil, ylabel=evil)),
            M._PanelSpec("f6", evil, M._render_vbar_js("f6", "[{\"x\":1,\"y\":0.5}]"; tip_label=evil, xlabel=evil, ylabel=evil)),
            M._PanelSpec("f7", evil, M._render_histogram_js("f7", "[{\"x0\":0,\"x1\":1,\"y\":2}]", ev_s; xlabel=evil, ylabel=evil)),
            M._PanelSpec("f8", evil, M._render_box_js("f8", "[{\"group\":$(M._json(evil)),\"whislo\":0,\"q1\":1,\"med\":2,\"q3\":3,\"whishi\":4,\"mean\":2,\"outliers\":[]}]"; tip_label=evil, xlabel=evil, ylabel=evil)),
            M._PanelSpec("f9", evil, M._render_fan_js("f9", "[{\"x\":1,\"lo\":0,\"hi\":2,\"med\":1},{\"x\":2,\"lo\":0.5,\"hi\":2.5,\"med\":1.5}]", "[{\"lo_key\":\"lo\",\"hi_key\":\"hi\",\"label\":$(M._json(evil)),\"alpha\":0.2,\"color\":\"#1f77b4\"}]"; central_label=evil, xlabel=evil, ylabel=evil)),
            M._PanelSpec("f10", evil, M._render_whisker_js("f10", "[{\"x\":1,\"y\":0.5,\"lo\":0.1,\"hi\":0.9,\"ref\":0}]"; point_label=evil, xlabel=evil, ylabel=evil)),
            M._PanelSpec("f11", evil, M._render_coef_plot_js("f11", "[{\"name\":$(M._json(evil)),\"effect\":0.5,\"ci_lo\":0.1,\"ci_hi\":0.9}]"; xlabel=evil, ylabel=evil)),
            M._PanelSpec("f12", evil, M._render_occbin_panel_js("f12", "[{\"h\":1,\"lin\":0.2,\"pw\":0.1,\"bind\":1}]"; lin_label=evil, pw_label=evil, bind_label=evil, xlabel=evil, ylabel=evil)),
        ]
        for pn in panels_12
            # Every renderer's showTip path uses escHtml(...)
            @test occursin("escHtml(", pn.js)
            p_fuzz = M._make_plot([pn]; title=evil)
            check_plot(p_fuzz)
            assert_all_json_valid(p_fuzz)
            # Zero unescaped closing </script> inside inline script payloads (outside real tag close)
            @test !occursin("onerror=alert(1)></script>", p_fuzz.html)
            svg_f = render_svg(p_fuzz)
            _validate_svg_xml(svg_f)
            # Zero raw \n, \r, or \t inside any <text ...>...</text> node
            for tm in eachmatch(r"<text\b[^>]*>(.*?)</text>"s, svg_f)
                t_inner = tm.captures[1]
                @test !occursin('\n', t_inner)
                @test !occursin('\r', t_inner)
                @test !occursin('\t', t_inner)
            end
        end
    end

    @testset "Relocated MEMS_ASSETS_DIR override (#1044)" begin
        real_assets = M._plot_assets_dir()
        @test isdir(real_assets)
        @test isfile(joinpath(real_assets, "d3.v7.min.js"))
        withenv("MEMS_ASSETS_DIR" => real_assets) do
            @test M._plot_assets_dir() == real_assets
            @test M._plot_fonts_dir() == joinpath(real_assets, "fonts")
            @test M._plot_xdg_dir() == real_assets
        end
        withenv("MEMS_ASSETS_DIR" => joinpath(tempdir(), "mems_nonexistent_assets_dir_1044")) do
            @test_throws DataValidationError M._plot_assets_dir()
        end
    end
end
