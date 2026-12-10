# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, Random, Dates, MacroEconometricModels
isdefined(@__MODULE__, :check_plot) || include(joinpath(@__DIR__, "plot_test_helpers.jl"))

const M = MacroEconometricModels

@testset "Plotting PLT-09..12 consolidation + design/API (Batch B/C)" begin

    # -------------------------------------------------------------------------
    # PLT-11 — cycling palette accessor + no silent truncation (C7)
    # -------------------------------------------------------------------------
    @testset "PLT-11 palette accessors + caps" begin
        np = length(M._PLOT_COLORS)
        @test M._palette(1) == M._PLOT_COLORS[1]
        @test M._palette(np) == M._PLOT_COLORS[np]
        @test M._palette(np + 1) == M._PLOT_COLORS[1]              # wraps (mod1)
        @test M._palette(2np) == M._PLOT_COLORS[np]
        @test length(M._palette_take(25)) == 25                   # no BoundsError past 20
        @test M._palette_take(0) == String[]
        @test all(c -> startswith(c, "#"), M._palette_take(50))

        # 25-shock FEVD + HD render without a BoundsError (the slice fix)
        rng = Xoshiro(2611)
        m25 = estimate_var(randn(rng, 200, 25), 1)
        pf = plot_result(fevd(m25, 6); var=1)
        check_plot(pf)
        ph = plot_result(historical_decomposition(m25, size(m25.Y, 1) - m25.p); var=1)
        check_plot(ph)

        # FactorModel factor cap visible + raisable (C7)
        rng = Xoshiro(2612)
        fm = estimate_factors(randn(rng, 200, 20), 12)
        pcap = plot_result(fm)                                    # default max_factors=5
        @test any(t -> occursin("Extracted Factors (5 of 12)", t), panel_titles(pcap.html))
        @test any(t -> occursin("Scree Plot (10 of 20)", t), panel_titles(pcap.html))
        pall = plot_result(fm; max_factors=12, max_eigs=20)        # raise → no cap suffix
        @test "Extracted Factors" in panel_titles(pall.html)
        @test "Scree Plot" in panel_titles(pall.html)
        check_plot(pall)
    end

    # -------------------------------------------------------------------------
    # PLT-10 — String+Int selection everywhere names exist, bounds-checked (C3)
    # -------------------------------------------------------------------------
    @testset "PLT-10 String+Int forecast selection" begin
        nm = ["GDP", "CPI", "RATE"]
        @test M._resolve_var(2, nm) == 2
        @test M._resolve_var("CPI", nm) == 2
        @test_throws ArgumentError M._resolve_var(0, nm)          # out of range low
        @test_throws ArgumentError M._resolve_var(4, nm)          # out of range high
        @test_throws ArgumentError M._resolve_var("NOPE", nm)     # unknown name

        rng = Xoshiro(2610)
        m = estimate_var(randn(rng, 120, 3), 2)                        # varnames y1,y2,y3
        fc = forecast(m, 8)
        @test panel_titles(plot_result(fc; var=2).html) ==
              panel_titles(plot_result(fc; var="y2").html) == ["y2"]
        @test_throws ArgumentError plot_result(fc; var="nope")
        @test_throws ArgumentError plot_result(fc; var=9)

        # FactorForecast: synthetic names accepted + bounds-checked
        fcf = forecast(estimate_dynamic_factors(randn(rng, 200, 8), 2, 1), 6)
        @test panel_titles(plot_result(fcf; view=:factor, var=1).html) ==
              panel_titles(plot_result(fcf; view=:factor, var="Factor 1").html)
        @test_throws ArgumentError plot_result(fcf; view=:factor, var=99)
        @test_throws ArgumentError plot_result(fcf; view=:factor, var="Factor 99")
    end

    # -------------------------------------------------------------------------
    # PLT-12 — view validation (C5), title formatting (C9), dup-key (A7)
    # -------------------------------------------------------------------------
    @testset "PLT-12 view validation + title _fmt + forecast bridge" begin
        rng = Xoshiro(2613)
        # FactorForecast view= validation
        fcf = forecast(estimate_dynamic_factors(randn(rng, 200, 6), 2, 1), 6)
        @test_throws ArgumentError plot_result(fcf; view=:bogus)

        # numbers in titles via _fmt (rounded), never _json full precision (C9)
        bd = M.BaconDecomposition{Float64}(
            [0.12345678901234567, -0.4], [0.6, 0.4],
            [:earlier_vs_later, :treated_vs_untreated], [1, 2], [2, 3],
            0.12345678901234567)
        pb = plot_result(bd)
        check_plot(pb)
        figttl = match(r"<div class=\"figure-title\">(.*?)</div>"s, pb.html)
        @test figttl !== nothing
        @test occursin("0.123", figttl.captures[1])                # rounded value present
        @test !occursin("0.12345678", figttl.captures[1])          # not full float precision

        # forecast bridge: overwrite the "fc" key, never a duplicate (A7)
        dj = M._forecast_data_json(randn(rng, 10), randn(rng, 10) .- 1, randn(rng, 10) .+ 1;
                                   history=randn(rng, 30), n_history=20)
        assert_strict_json(dj)                                     # throws on duplicate keys
        # the bridge row now carries a non-null fc value joining history→forecast
        parsed = assert_strict_json(dj)
        @test parsed isa AbstractVector
    end

    # -------------------------------------------------------------------------
    # PLT-09 — renderers only in render.jl (A1), domain-agnostic (A2), one-IIFE
    # (A3), overlays via renderer options (A4)
    # -------------------------------------------------------------------------
    @testset "PLT-09 consolidation + domain-agnostic renderers" begin
        srcdir = joinpath(dirname(pathof(MacroEconometricModels)), "plotting")
        homes = String[]
        for (root, _, files) in walkdir(srcdir)
            for fn in files
                endswith(fn, ".jl") || continue
                f = joinpath(root, fn)
                for ln in eachline(f)
                    m = match(r"^function (_render_\w+_js)", ln)
                    m === nothing || push!(homes, replace(relpath(f, srcdir), '\\' => '/'))
                end
            end
        end
        @test all(h -> startswith(h, "engine/render_"), unique(homes))
        # the three relocated defs are gone from their old homes
        for (file, name) in [(joinpath("regression", "reg.jl"), "_render_coef_plot_js"),
                             (joinpath("engine", "models_ts.jl"), "_render_occbin_panel_js"),
                             (joinpath("engine", "models_structural.jl"), "_render_occbin_panel_js"),
                             (joinpath("regression", "nonparametric.jl"), "_render_np_overlay_js")]
            @test !any(startswith(strip(ln), "function $name")
                       for ln in eachline(joinpath(srcdir, file)))
        end
        # no scale-clone / vline helpers survive
        for (root, _, files) in walkdir(srcdir)
            for fn in files
                endswith(fn, ".jl") || continue
                txt = read(joinpath(root, fn), String)
                @test !occursin("_penalized_vlines_js", txt)
                @test !occursin("vline_js", txt)
            end
        end

        # A2: heatmap tooltip prefix from xlabel/tip_label, not the leaked "Period"
        hdj = "[{\"x\":\"Ag\",\"y\":\"Ag\",\"v\":0.5}]"
        jh = M._render_heatmap_js("hm1", hdj, "[\"Ag\"]", "[\"Ag\"]"; xlabel="Sector")
        @test !occursin("Period '+d.x", jh)
        @test occursin("tipLabel", jh)
        @test occursin(M._json("Sector"), jh)                      # label via JSON literal
        jh2 = M._render_heatmap_js("hm2", hdj, "[\"Ag\"]", "[\"Ag\"]"; tip_label="Region")
        @test occursin(M._json("Region"), jh2)

        # A2: vbar + area tooltips parameterized (no leaked "Lag" / "h=")
        jv = M._render_vbar_js("vb1", "[{\"x\":1,\"y\":0.5}]"; xlabel="Lag")
        @test !occursin("Lag '+d.x", jv)
        @test occursin("tipLabel", jv)
        as = M._series_json(["a"], ["#1f77b4"]; keys=["s1"])
        ja = M._render_area_js("ar1", "[{\"x\":1,\"s1\":0.5}]", as; xlabel="Horizon")
        @test !occursin("h='+d.x", ja)
        @test occursin("tipLabel", ja)

        # PLT-09 coef renderer: color + logx + ref_value options (forest plots)
        cdj = "[{\"name\":\"x1\",\"effect\":0.5,\"ci_lo\":0.1,\"ci_hi\":0.9}]"
        jc = M._render_coef_plot_js("cf1", cdj; color="#2ca02c")
        @test occursin("\"#2ca02c\"", jc)                            # color threaded
        @test occursin("const logx = false", jc)
        jcl = M._render_coef_plot_js("cf2", cdj; logx=true, ref_value=1)
        @test occursin("const logx = true", jcl)
        @test occursin("const refValue = 1.0", jcl)
        @test occursin("d3.scaleLog", jcl)
        @test occursin("x(refValue)", jcl)                         # reference at ref_value
        check_plot(M._make_plot([M._PanelSpec("cf1", "Coef", jc)]))

        # PLT-09 occbin renderer: one IIFE (A3), unsuffixed identifiers, labels
        odj = "[{\"h\":1,\"lin\":0.2,\"pw\":0.1,\"bind\":1}]"
        jo = M._render_occbin_panel_js("ob1", odj; xlabel="Horizon", ylabel="y",
                                       lin_label="Lin", pw_label="PW", bind_label="Bind")
        @test count("(function()", jo) == 1                        # single IIFE (A3)
        @test !occursin("data_ob1", jo)                            # no id-suffixed identifiers
        @test occursin("linLabel", jo)
        @test occursin("tipLabel", jo)                             # tooltip prefix from xlabel
        check_plot(M._make_plot([M._PanelSpec("ob1", "OccBin", jo)]))

        # PLT-09 scatter curve overlay replaces the np-overlay scale-clone (A4)
        curve = "[{\"points\":[{\"x\":1,\"y\":2,\"lo\":1.5,\"hi\":2.5}," *
                "{\"x\":2,\"y\":3,\"lo\":2.5,\"hi\":3.5}],\"color\":\"#ff7f0e\"," *
                "\"band\":true,\"alpha\":0.15}]"
        jsc = M._render_scatter_js("sc1", "[{\"x\":1,\"y\":2,\"group\":\"g\"}]",
                                   "[{\"name\":\"g\",\"color\":\"#1f77b4\"}]";
                                   curve_overlays_json=curve)
        @test occursin("curveOverlays.forEach", jsc)
        @test count("const margin", jsc) == 1                      # single scale block (A4)
    end
end

# =============================================================================
# PLT-13 (color system) / 15 (heatmap upgrades) / 16 (legend + bands) / 14 (dark
# mode) / 17 (form corrections) / 18 (forecast history). Batch C design system.
# =============================================================================
@testset "Plotting PLT-13..18 design system (Batch C)" begin

    _bc_line_dj(n) = M._json_array_of_objects(
        [vcat(["x" => M._json(t)],
              ["s$i" => M._json(float(t + i)) for i in 1:n]) for t in 0:3])

    # -------------------------------------------------------------------------
    # PLT-13 — role-split palette, entity-stable color map, reserved red
    # -------------------------------------------------------------------------
    @testset "PLT-13 color roles + entity stability" begin
        @test M._PLOT_ALERT == "#C0262D"
        @test !(M._PLOT_ALERT in M._PLOT_SERIES)                    # red excluded from series
        @test !("#d62728" in M._PLOT_SERIES)                       # legacy red excluded too
        @test !("#ff9896" in M._PLOT_SERIES)                       # desaturated red excluded too
        @test length(M._PLOT_SERIES) == length(M._PLOT_SERIES_DARK) == 16
        @test M._PLOT_SEQUENTIAL == "Blues" && M._PLOT_DIVERGING == "RdBu"

        cm = M._color_map(["a", "b", "c"])                         # first-seen order
        @test cm["a"] == M._PLOT_SERIES[1]
        @test cm["b"] == M._PLOT_SERIES[2]
        @test cm["c"] == M._PLOT_SERIES[3]
        cmdup = M._color_map(["a", "a", "b"])                      # duplicate collapses one slot
        @test cmdup["b"] == M._PLOT_SERIES[2]
        np = length(M._PLOT_SERIES)
        cmbig = M._color_map(string.(1:(np + 2)))                  # cycles past palette
        @test cmbig[string(np + 1)] == M._PLOT_SERIES[1]
        @test M._colors_for(["a", "b"]) == [M._PLOT_SERIES[1], M._PLOT_SERIES[2]]
        @test M._color_for("mon") == M._color_for("mon")          # deterministic
        @test M._color_for("mon") in M._PLOT_SERIES

        # entity stability: panel 2 drops the FIRST entity, survivors keep colors
        full = ["mon", "dem", "sup"]
        cmap = M._color_map(full)
        function _mk(names)
            id = M._next_plot_id("cs")
            dj = M._json_array_of_objects(
                [vcat(["x" => M._json(t)],
                      ["k$i" => M._json(float(t)) for i in eachindex(names)]) for t in 0:3])
            sj = M._series_json(names, [cmap[n] for n in names];
                                keys=["k$i" for i in eachindex(names)])
            M._PanelSpec(id, "p", M._render_line_js(id, dj, sj))
        end
        p = M._make_plot([_mk(full), _mk(["dem", "sup"])])
        sblocks = [lit for (nm, lit) in extract_json_blocks(p.html) if nm == "series"]
        @test length(sblocks) == 2
        s1, _ = _tj_parse_value(sblocks[1], firstindex(sblocks[1]))
        s2, _ = _tj_parse_value(sblocks[2], firstindex(sblocks[2]))
        _col(blk, nm) = first(o["color"] for o in blk if o["name"] == nm)
        @test _col(s1, "dem") == _col(s2, "dem")                   # survivor color unchanged
        @test _col(s1, "sup") == _col(s2, "sup")
        @test _col(s1, "mon") != _col(s1, "dem")                   # distinct within a panel

        # binary choice: red is no longer an ordinary series color
        rng = Xoshiro(1313)
        Xb = randn(rng, 140, 2); yb = Float64.((Xb[:, 1] .+ 0.3 .* randn(rng, 140)) .> 0)
        pl = plot_result(estimate_logit(yb, Xb))
        @test occursin("\"y = 0\"", pl.html)
        @test !occursin("\"name\":\"y = 0\",\"color\":\"#d62728\"", pl.html)
        for (nm, lit) in extract_json_blocks(pl.html)
            nm == "series" || continue
            sv, _ = _tj_parse_value(lit, firstindex(lit))
            for o in sv
                @test o["color"] != M._PLOT_ALERT                  # no series drawn in alert red
            end
        end

        # FEVD with 4+ shocks: the 4th shock is NOT painted alert red anymore
        rng = Xoshiro(1314)
        f4 = fevd(estimate_var(randn(rng, 160, 4), 1), 6)
        pf = plot_result(f4; var=1)
        fs = first(lit for (nm, lit) in extract_json_blocks(pf.html) if nm == "series")
        fsv, _ = _tj_parse_value(fs, firstindex(fs))
        @test all(o -> o["color"] != M._PLOT_ALERT, fsv)
    end

    # -------------------------------------------------------------------------
    # PLT-15 — heatmap color-scale legend, data-driven domain, seq vs diverging,
    # missing swatch, best-cell marker
    # -------------------------------------------------------------------------
    @testset "PLT-15 heatmap legend + seq/div domain" begin
        hdj = "[{\"x\":\"c1\",\"y\":\"r1\",\"v\":0.0},{\"x\":\"c2\",\"y\":\"r1\",\"v\":2.0}," *
              "{\"x\":\"c1\",\"y\":\"r2\",\"v\":1.0},{\"x\":\"c2\",\"y\":\"r2\",\"v\":null}]"
        rl = "[\"r1\",\"r2\"]"; cl = "[\"c1\",\"c2\"]"

        # sequential: single-hue Blues + gradient legend + missing swatch
        jseq = M._render_heatmap_js("hm_s", hdj, rl, cl; scale=:sequential, color_domain=[0.0, 2.0])
        @test occursin("d3.interpolateBlues", jseq)
        @test occursin("const scaleType = \"sequential\"", jseq)   # sequential branch active
        @test occursin("linearGradient", jseq)                     # gradient legend (Heatmaps rule 1)
        @test occursin(".text('missing')", jseq)                   # missing swatch entry (rule 2)
        @test occursin("grad_hm_s", jseq)

        # diverging: RdBu (reversed), data-driven symmetric domain
        jdiv = M._render_heatmap_js("hm_d", hdj, rl, cl; scale=:diverging)
        @test occursin("d3.interpolateRdBu", jdiv)
        @test occursin("midpoint - m", jdiv)                       # symmetric-around-midpoint
        @test occursin("providedDomain = null", jdiv)              # data-driven, no baked [-3,3]

        # best-cell marker option (PLT-25 consumer)
        jb = M._render_heatmap_js("hm_b", hdj, rl, cl; best_cell_json="{\"x\":\"c2\",\"y\":\"r1\"}")
        @test occursin("bestCell !== null", jb)
        @test occursin("x(bestCell.x)", jb)
        @test occursin("★", jb)

        @test_throws ArgumentError M._render_heatmap_js("hm_x", hdj, rl, cl; scale=:bogus)

        # tooltip prefix still parameterized (A2, carried from PLT-09)
        jt = M._render_heatmap_js("hm_t", hdj, rl, cl; xlabel="Sector")
        @test occursin(M._json("Sector"), jt)
        @test !occursin("Period '+d.x", jt)

        # Leontief dispatch → sequential over [0, max], with a gradient legend
        io = load_example(:wiot)
        pL = plot_result(leontief(io))
        @test occursin("d3.interpolateBlues", pL.html)
        @test occursin("providedDomain = [0.0,", pL.html)
        @test occursin("linearGradient", pL.html)

        # signed matrix → diverging, symmetric provided domain
        signed = "[{\"x\":\"a\",\"y\":\"a\",\"v\":1.0},{\"x\":\"b\",\"y\":\"a\",\"v\":-0.5}," *
                 "{\"x\":\"a\",\"y\":\"b\",\"v\":-0.5},{\"x\":\"b\",\"y\":\"b\",\"v\":0.8}]"
        js2 = M._render_heatmap_js("hm_sg", signed, "[\"a\",\"b\"]", "[\"a\",\"b\"]";
                 scale=:diverging, color_domain=[-1.0, 1.0])
        @test occursin("providedDomain = [-1.0, 1.0]", js2)
        @test occursin("d3.interpolateRdBu", js2)
        for (_, lit) in extract_json_blocks(js2); assert_strict_json(lit); end
        check_plot(M._make_plot([M._PanelSpec("hm_s", "HM", jseq)]))
    end

    # -------------------------------------------------------------------------
    # PLT-16 — width-aware wrapping legend + distinct overlapping bands
    # -------------------------------------------------------------------------
    @testset "PLT-16 width-aware legend + distinct bands" begin
        core = M._render_js_core()
        @test occursin("legend: function legend", core)            # shared engine present
        @test occursin("cy += rowH", core)                         # rows wrap
        @test occursin("append('title')", core)                    # full name in tooltip
        @test occursin("Other ('+(entries.length - cap)", core)    # fold-tail entry (C7)
        @test occursin("getComputedTextLength", core)              # measures text width

        # no fixed-pixel legend step survives in engine/render_*.jl (anti-pattern 9)
        rtxt = read(joinpath(dirname(pathof(MacroEconometricModels)), "plotting", "engine", "render_core.jl"), String) *
               read(joinpath(dirname(pathof(MacroEconometricModels)), "plotting", "engine", "render_charts.jl"), String)
        @test !occursin("(i*100)", rtxt)
        @test !occursin("(i*130)", rtxt)
        @test !occursin("(i*90)", rtxt)

        # line renderer routes through the shared engine + legends named bands
        sj3 = M._series_json(["a", "b", "c"], ["#1f77b4", "#ff7f0e", "#2ca02c"]; keys=["s1", "s2", "s3"])
        jl = M._render_line_js("p_leg", _bc_line_dj(3), sj3)
        @test occursin("window.__mem_core.legend(g, legEntries", jl)

        bands = "[{\"lo_key\":\"lo\",\"hi_key\":\"hi\",\"name\":\"90% CI\",\"color\":\"#1f77b4\",\"alpha\":0.15}]"
        sj1 = M._series_json(["x"], ["#1f77b4"]; keys=["s1"])
        jb = M._render_line_js("p_bl", _bc_line_dj(1), sj1; bands_json=bands)
        @test occursin("if(b.name) legEntries.push", jb)          # named band → legend entry

        # long (30-char) names still route through the wrapping engine
        long = "gross_domestic_product_growthX"                    # 30 chars
        sjl = M._series_json([long, long * "2"], ["#1f77b4", "#ff7f0e"]; keys=["s1", "s2"])
        jlong = M._render_line_js("p_ln", _bc_line_dj(2), sjl)
        @test occursin("window.__mem_core.legend", jlong)

        # HonestDiD: two distinct band legend entries (color AND alpha differ)
        et = collect(-3:3); att = 0.1 .* Float64.(et)
        hres = M.HonestDiDResult{Float64}(
            0.0, att .- 0.5, att .+ 0.5, att .- 0.2, att .+ 0.2,
            0.25, et, att, 0.95, :sd, 0.1, :original)
        ph = plot_result(hres)
        check_plot(ph)
        @test occursin("Robust CI", ph.html)
        @test occursin("Original CI", ph.html)
        bl = first(lit for (nm, lit) in extract_json_blocks(ph.html) if nm == "bands")
        bv, _ = _tj_parse_value(bl, firstindex(bl))
        rob = first(o for o in bv if get(o, "name", "") == "Robust CI")
        org = first(o for o in bv if get(o, "name", "") == "Original CI")
        @test rob["color"] != org["color"]                        # distinct color
        @test rob["alpha"] != org["alpha"]                        # distinct alpha
    end

    # -------------------------------------------------------------------------
    # PLT-14 — dark mode via CSS custom properties + data-theme toggle mirror
    # -------------------------------------------------------------------------
    @testset "PLT-14 dark mode + CSS custom properties" begin
        css = M._render_css(1)
        @test occursin("--mem-bg", css)                            # custom properties defined
        @test occursin("prefers-color-scheme: dark", css)          # OS dark override
        @test occursin(":root[data-theme=\"dark\"]", css)          # docs-toggle override
        @test occursin(":root[data-theme=\"light\"]", css)
        @test occursin("background: var(--mem-bg)", css)           # body references the var
        @test !occursin("background: #fff", css)                   # body no longer hardcodes surface
        @test occursin(".zero-line", css) && occursin(".axis-label", css)

        # a real plot carries the vars, the dark block, and the docs theme-sync script
        rng = Xoshiro(1414)
        p = plot_result(irf(estimate_var(randn(rng, 60, 2), 2), 6; ci_method=:none); var=1, shock=1)
        @test occursin("--mem-bg", p.html)
        @test occursin("prefers-color-scheme: dark", p.html)
        @test occursin("theme--documenter-dark", p.html)          # mirrors docs toggle
        @test occursin("setAttribute('data-theme'", p.html)
        @test occursin("MutationObserver", p.html)
        @test occursin("axis-label", p.html)                       # inline inks moved to classes
        @test occursin("zero-line", p.html)
    end

    # -------------------------------------------------------------------------
    # PLT-17 — point-and-whisker event study, HD zero line, integer horizon ticks
    # -------------------------------------------------------------------------
    @testset "PLT-17 whisker event study + HD zero line + integer ticks" begin
        # whisker renderer: hollow ref marker + treatment vline + integer_x default
        wdj = "[{\"x\":-2,\"y\":0.1,\"lo\":-0.1,\"hi\":0.3,\"ref\":0}," *
              "{\"x\":-1,\"y\":0.0,\"lo\":null,\"hi\":null,\"ref\":1}," *
              "{\"x\":0,\"y\":0.5,\"lo\":0.3,\"hi\":0.7,\"ref\":0}]"
        refs = "[{\"value\":0,\"color\":\"#999\",\"dash\":\"4,3\"}," *
               "{\"value\":0,\"axis\":\"x\",\"color\":\"$(M._PLOT_ALERT)\",\"dash\":\"6,3\"}]"
        jw = M._render_whisker_js("p_w", wdj; ref_lines_json=refs, point_label="ATT")
        @test occursin("d.ref === 1", jw)                          # hollow reference marker
        @test occursin("tickFormat(d3.format('d'))", jw)           # integer_x default true
        @test occursin(".attr('x1',x(r.value)).attr('x2',x(r.value))", jw)  # axis:x treatment line
        jwl = M._render_whisker_js("p_wl", wdj; integer_x=false)
        @test !occursin("tickFormat(d3.format('d'))", jwl)
        for (_, lit) in extract_json_blocks(jw); assert_strict_json(lit); end

        # _whisker_data_json: synthetic reference row (null CI), sorted
        wj = M._whisker_data_json([-2, 0, 1, 2], [0.1, 0.5, 0.4, 0.3],
                                  [-0.1, 0.3, 0.2, 0.1], [0.3, 0.7, 0.6, 0.5], -1)
        assert_strict_json(wj)
        wv, _ = _tj_parse_value(wj, firstindex(wj))
        refrow = first(o for o in wv if o["ref"] == 1.0)
        @test refrow["x"] == -1.0
        @test refrow["lo"] === nothing                             # no CI at the reference
        @test issorted([o["x"] for o in wv])                       # rows sorted by event time

        # DIDResult default = whisker (no ribbon band path); :ribbon restores it
        did = M.DIDResult{Float64}(
            [0.1, 0.5, 0.4, 0.3], [0.1, 0.1, 0.1, 0.1],
            [-0.1, 0.3, 0.2, 0.1], [0.3, 0.7, 0.6, 0.5], [-2, 0, 1, 2], -1,
            nothing, nothing, 0.35, 0.05, 500, 50, 25, 25, :twfe,
            "y", "d", :notyettreated, :unit, 0.95, nothing, :universal, fill(false, 4), "y", nothing)
        pw = plot_result(did)
        check_plot(pw)
        @test occursin("d.ref === 1", pw.html)                     # whisker path
        @test !occursin("bands.forEach", pw.html)                  # no line-renderer ribbon
        pr = plot_result(did; style=:ribbon)
        check_plot(pr)
        @test occursin("bands.forEach", pr.html)                   # ribbon band restored
        @test occursin("tickFormat(d3.format('d'))", pr.html)      # integer event-time ticks
        @test_throws ArgumentError plot_result(did; style=:bogus)

        # HD actual-vs-reconstructed panel now carries a zero reference line
        rng = Xoshiro(1717)
        m = estimate_var(randn(rng, 160, 2), 2)
        ph = plot_result(historical_decomposition(m, size(m.Y, 1) - m.p); var=1)
        hasref = any((nm == "refLines" && occursin("\"value\":0", lit))
                     for (nm, lit) in extract_json_blocks(ph.html))
        @test hasref

        # IRF forces integer horizon ticks (no h = 2.5)
        rng = Xoshiro(1718)
        pirf = plot_result(irf(estimate_var(randn(rng, 80, 2), 2), 6; ci_method=:none); var=1, shock=1)
        @test occursin("tickFormat(d3.format('d'))", pirf.html)

        # vbar integer_x option
        jvi = M._render_vbar_js("p_vi", "[{\"x\":1,\"y\":0.5}]"; integer_x=true)
        @test occursin("tickFormat(d3.format('d'))", jvi)
        jvd = M._render_vbar_js("p_vd", "[{\"x\":1,\"y\":0.5}]")
        @test !occursin("tickFormat(d3.format('d'))", jvd)
    end

    # -------------------------------------------------------------------------
    # PLT-18 — history= context for every forecast fan
    # -------------------------------------------------------------------------
    @testset "PLT-18 forecast history context" begin
        rng = Xoshiro(1818)
        m = estimate_var(randn(rng, 120, 3), 2)
        fc = forecast(m, 8)

        # matrix history → History series + forecast-origin vline + valid bridge
        p = plot_result(fc; history=randn(rng, 40, 3))
        check_plot(p)
        @test occursin("History", p.html)
        hasx = any((nm == "refLines" && occursin("\"axis\":\"x\"", lit))
                   for (nm, lit) in extract_json_blocks(p.html))
        @test hasx                                                  # forecast-origin vline
        for (nm, lit) in extract_json_blocks(p.html)
            nm == "data" && assert_strict_json(lit)                # bridge: no duplicate "fc"
        end

        # vector history with a single var selected
        p1 = plot_result(fc; var=1, history=randn(rng, 40))
        check_plot(p1)
        @test occursin("History", p1.html)

        # wrong-width matrix → ArgumentError; vector with multiple panels → ArgumentError
        @test_throws ArgumentError plot_result(fc; history=randn(rng, 40, 2))
        @test_throws ArgumentError plot_result(fc; history=randn(rng, 40))

        # BVAR / VECM / LP / Factor all accept history via the shared helper
        post = estimate_bvar(randn(rng, 120, 2), 2; n_draws=60)
        @test occursin("History", plot_result(forecast(post, 6); history=randn(rng, 30, 2)).html)

        vecm = estimate_vecm(cumsum(randn(rng, 150, 3), dims=1), 2; rank=1)
        @test occursin("History", plot_result(forecast(vecm, 8); history=randn(rng, 40, 3)).html)

        lp = estimate_lp(randn(rng, 100, 3), 1, 8; lags=2)
        lfc = forecast(lp, [i == 1 ? 1.0 : 0.0 for i in 1:8])
        @test occursin("History", plot_result(lfc; history=randn(rng, 30, size(lfc.forecast, 2))).html)

        fm = estimate_dynamic_factors(randn(rng, 200, 6), 2, 1)
        pf = plot_result(forecast(fm, 6); view=:observable, history=randn(rng, 50, 6))
        @test occursin("History", pf.html)
        @test_throws ArgumentError plot_result(forecast(fm, 6); view=:observable, history=randn(rng, 50, 3))
    end

end
