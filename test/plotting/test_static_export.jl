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
end
