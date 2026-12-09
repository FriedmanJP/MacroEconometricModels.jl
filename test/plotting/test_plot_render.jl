# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# =============================================================================
# Renderer + output-safety unit tests (PLT-01 vendored D3, PLT-02 escaping,
# PLT-03 embed-safe multi-plot). Renderer-option tests live here per plotrule
# Testing Rules ("Renderer changes additionally require one test per option").
# =============================================================================

using Test, Random, Dates
include(joinpath(@__DIR__, "plot_test_helpers.jl"))

const M = MacroEconometricModels

@testset "Plotting output safety (PLT-01/02/03)" begin

    # -------------------------------------------------------------------------
    # PLT-02 — escaping at all three sinks (A7/A8)
    # -------------------------------------------------------------------------
    @testset "PLT-02 _json (JSON / JS-string sink, A7)" begin
        @test M._json("a\nb")      == "\"a\\nb\""
        @test M._json("a\rb")      == "\"a\\rb\""
        @test M._json("a\tb")      == "\"a\\tb\""
        @test M._json("\x01")      == "\"\\u0001\""
        @test M._json("</script>") == "\"\\u003c/script>\""     # script terminator neutralized
        @test occursin("\\u003c", M._json("x<y"))
        @test !occursin("<", M._json("x<y"))                    # every '<' escaped
        @test M._json(string(Char(0x2028)))    == "\"\\u2028\""             # JS line separators
        @test M._json(string(Char(0x2029)))    == "\"\\u2029\""
        @test M._json("réal Δlog") == "\"réal Δlog\""           # unicode verbatim
        @test !occursin("</script>", M._json(HOSTILE_NAME))
        assert_strict_json("[" * M._json(HOSTILE_NAME) * "]")   # still strict JSON
    end

    @testset "PLT-02 _esc_html (HTML-text sink, A8)" begin
        @test M._esc_html("a&b")   == "a&amp;b"                 # '&' escaped first
        @test M._esc_html("x<y>z") == "x&lt;y&gt;z"
        @test M._esc_html("\"q\"") == "&quot;q&quot;"
        @test M._esc_html("it's")  == "it&#39;s"
        @test !occursin("<", M._esc_html(HOSTILE_NAME))
        @test !occursin("</script>", M._esc_html(HOSTILE_NAME))
    end

    @testset "PLT-02 _axis_labels_js (JS-string label sink, A8)" begin
        @test M._axis_labels_js("", "") == ""                   # empty labels omitted (Julia-side)
        out = M._axis_labels_js("Horizon", "Resp<onse")
        @test occursin(M._json("Horizon"), out)                 # label arrives as JSON literal
        @test occursin(M._json("Resp<onse"), out)
        @test !occursin("<onse", out)                           # '<' escaped in the JS string
        @test occursin("\\u003c", out)
        out2 = M._axis_labels_js("X", "Y"; g="g_7", w="w_7", h="h_7", yl_y="-99")
        @test occursin("g_7.append", out2)
        @test occursin("w_7/2", out2)
        @test occursin("-99", out2)
    end

    @testset "PLT-02 HTML-text sink escapes titles/source/note" begin
        panel = M._PanelSpec("panel_9", HOSTILE_NAME, "// js")
        body = M._render_body_single(panel; title=HOSTILE_NAME)
        @test !occursin("<c>", body)                            # figure + panel title escaped
        @test occursin("&lt;c&gt;", body)
        @test occursin("&quot;", body)                          # embedded " escaped
        fig = M._render_body_figure([panel, panel]; title=HOSTILE_NAME,
                                    source=HOSTILE_NAME, note=HOSTILE_NAME)
        @test !occursin("<c>", fig)
        @test occursin("&lt;/script&gt;", fig)                  # </script> neutralized in HTML sink
    end

    @testset "PLT-02 renderer escapes hostile series name + NaN→null" begin
        rows = [["x" => M._json(0), "y" => M._json(1.5)],
                ["x" => M._json(1), "y" => M._json(NaN)]]       # NaN → null
        data_json = M._json_array_of_objects(rows)
        series_json = "[" * M._json_obj([
            "name"  => M._json(HOSTILE_NAME),
            "color" => M._json("#1f77b4"),
            "key"   => M._json("y"),
            "dash"  => M._json("")]) * "]"
        js = M._render_line_js("panel_1", data_json, series_json;
                               xlabel=HOSTILE_NAME, ylabel="Value")
        @test !occursin("</script>", js)                        # no raw script terminator
        @test occursin("null", js)                              # NaN serialized to null
        @test !occursin(r"[:\[,]\s*NaN", js)
        for (_, lit) in extract_json_blocks(js)                 # embedded literals strict-valid
            assert_strict_json(lit)
        end
    end

    # -------------------------------------------------------------------------
    # PLT-01 — vendored, self-contained D3 (A12)
    # -------------------------------------------------------------------------
    @testset "PLT-01 self-contained vendored D3 (A12)" begin
        Y = randn(60, 2); m = estimate_var(Y, 2); r = irf(m, 6; ci_method=:none)
        p = plot_result(r; var=1, shock=1)
        @test !occursin("cdnjs", p.html)
        @test !occursin(r"src=\"https?://", p.html)
        @test !occursin(r"href=\"https?://", p.html)
        @test occursin("d3js.org", p.html)                      # inline D3 source banner
        @test occursin("Mike Bostock", p.html)                  # inline D3 source present
        assert_self_contained(p.html)
        @test !isempty(M._d3_source())                          # lazy Ref populated on first use
        @test length(M._d3_source()) > 200_000                  # full ~280 KB blob inlined
    end

    # -------------------------------------------------------------------------
    # PLT-03 — embed-safe, multi-plot-safe output (A11)
    # -------------------------------------------------------------------------
    @testset "PLT-03 embed-safe multi-plot (A11)" begin
        Y = randn(80, 2); m = estimate_var(Y, 2); r = irf(m, 8; ci_method=:none)
        p1 = plot_result(r; var=1, shock=1, title="Plot One")
        p2 = plot_result(r; var=2, shock=2, title="Plot Two")

        frag1 = sprint(show, MIME"text/html"(), p1)
        frag2 = sprint(show, MIME"text/html"(), p2)

        for frag in (frag1, frag2)                              # fragment has NO doc wrapper
            @test !occursin("<!DOCTYPE", frag)
            @test !occursin("<html", frag)
            @test !occursin("<head>", frag)
            @test !occursin("<body>", frag)
        end
        @test occursin("window.__mem_core", frag1)              # guarded shared core
        @test !occursin("const tooltip", frag1)                 # no redeclarable global const
        @test count(r"typeof window\.__mem_core === 'undefined'", frag1) == 1

        combined = frag1 * "\n" * frag2                         # two plots, one page
        @test occursin("Plot One", combined)
        @test occursin("Plot Two", combined)
        @test !occursin("const tooltip", combined)              # no duplicate-const collision
        ids = String[String(mm.captures[1])
                     for mm in eachmatch(r"<div id=\"([^\"]+)\"></div>", combined)]
        @test length(ids) >= 2
        @test length(unique(ids)) == length(ids)                # unique DOM ids (A11)

        tmp = tempname() * ".html"; save_plot(p1, tmp)          # saved file still standalone
        @test startswith(strip(read(tmp, String)), "<!DOCTYPE html>")
        rm(tmp; force=true)
        @test startswith(p1.html, "<!DOCTYPE html>")

        pd = PlotOutput("<html>x</html>")                       # empty fragment → full html
        @test sprint(show, MIME"text/html"(), pd) == "<html>x</html>"
    end

    # -------------------------------------------------------------------------
    # Shared helpers exercised end-to-end on a real plot (Rules 1,2,4,6)
    # -------------------------------------------------------------------------
    @testset "helpers on a real IRF plot" begin
        Y = randn(90, 3); m = estimate_var(Y, 2)
        r = irf(m, 10; ci_method=:bootstrap, n_boot=30)
        p = plot_result(r)
        check_plot(p)
        blocks = assert_all_json_valid(p)
        @test !isempty(blocks)
        @test series_count(p.html) >= 1
        assert_escapes(p)                                       # no hostile chars in a clean plot

        # Rule 4: a NaN in the data serializes to null, never a bare NaN token — and
        # the check scans only the embedded data literals (immune to the inlined D3).
        rows = [["x" => M._json(0), "y" => M._json(1.0)],
                ["x" => M._json(1), "y" => M._json(NaN)]]      # NaN → null
        dj = M._json_array_of_objects(rows)
        sj = "[" * M._json_obj(["name" => M._json("s"), "color" => M._json("#1f77b4"),
                                "key" => M._json("y"), "dash" => M._json("")]) * "]"
        pnan = M._make_plot([M._PanelSpec("p_nan", "NaN", M._render_line_js("p_nan", dj, sj))])
        assert_nan_becomes_null(pnan)
    end

    # -------------------------------------------------------------------------
    # strict-JSON validator self-check
    # -------------------------------------------------------------------------
    @testset "assert_strict_json catches dupes / NaN / undefined" begin
        @test_throws Exception _tj_parse_value("{\"a\":1,\"a\":2}", firstindex("{\"a\":1,\"a\":2}"))
        @test_throws Exception _tj_parse_value("[NaN]", firstindex("[NaN]"))
        @test_throws Exception _tj_parse_value("[Infinity]", firstindex("[Infinity]"))
        @test_throws Exception _tj_parse_value("[undefined]", firstindex("[undefined]"))
        v, _ = _tj_parse_value("[1,2,null]", firstindex("[1,2,null]"))
        @test v == Any[1.0, 2.0, nothing]
        o, _ = _tj_parse_value("{\"k\":\"v\\u003cx\"}", firstindex("{\"k\":\"v\\u003cx\"}"))
        @test o["k"] == "v<x"                                   # < decodes back to '<'
    end
end

# =============================================================================
# Renderer-option + dispatch tests for PLT-04..08 (plotrule Testing Rules:
# "Renderer changes additionally require one test per option").
# =============================================================================
@testset "Plotting renderer options + dispatch (PLT-04..08)" begin

    _line_sj() = "[" * M._json_obj(["name" => M._json("s"), "color" => M._json("#1f77b4"),
                                    "key" => M._json("y"), "dash" => M._json("")]) * "]"
    _line_dj(xs) = M._json_array_of_objects([["x" => M._json(x), "y" => M._json(float(x))] for x in xs])

    # -------------------------------------------------------------------------
    # PLT-05 — vertical (axis:"x") reference line on the line renderer
    # -------------------------------------------------------------------------
    @testset "PLT-05 line renderer axis:x vertical ref" begin
        dj = _line_dj(0:5); sj = _line_sj()
        jsx = M._render_line_js("p_vx", dj, sj;
                    ref_lines_json="[{\"value\":2,\"axis\":\"x\",\"color\":\"#d62728\"}]")
        @test occursin("(r.axis||'y') === 'x'", jsx)                       # branch present
        @test occursin(".attr('x1',x(r.value)).attr('x2',x(r.value))", jsx) # vertical draw
        @test occursin("if((r.axis||'y') !== 'x') allYVals.push(r.value)", jsx)  # x-ref not in y-domain
        # default (axis:"y") still draws a HORIZONTAL line
        jsy = M._render_line_js("p_vy", dj, sj; ref_lines_json="[{\"value\":0.5}]")
        @test occursin(".attr('y1',y(r.value)).attr('y2',y(r.value))", jsy)
        for (_, lit) in extract_json_blocks(jsx); assert_strict_json(lit); end
    end

    # -------------------------------------------------------------------------
    # PLT-05 — Bayesian FEVD/HD `stat` is a live kwarg (:mean/:median), title tracks it
    # -------------------------------------------------------------------------
    @testset "PLT-05 Bayesian FEVD/HD stat kwarg" begin
        H = 4; nv = 2; ns = 2; levels = [0.16, 0.5, 0.84]; nq = 3
        # Axis order (variable, shock, horizon) — unified with FEVD (#527)
        pe = zeros(nv, ns, H); pe[:, 1, :] .= 0.8; pe[:, 2, :] .= 0.2
        q  = zeros(nv, ns, H, nq); q[:, 1, :, :] .= 0.2; q[:, 2, :, :] .= 0.8
        f  = M.BayesianFEVD{Float64}(q, pe, H, ["a", "b"], ["s1", "s2"], levels, 0, 0, 0)
        pm  = plot_result(f; stat=:mean)
        pmd = plot_result(f; stat=:median)
        @test occursin("posterior mean", pm.html)
        @test occursin("posterior median", pmd.html)
        @test pm.html != pmd.html                                    # statistic really switched
        @test_throws ArgumentError plot_result(f; stat=:bogus)
        f2 = M.BayesianFEVD{Float64}(q, pe, H, ["a", "b"], ["s1", "s2"], [0.16, 0.84, 0.9], 0, 0, 0)
        @test_throws ArgumentError plot_result(f2; stat=:median)     # no 0.5 level

        Te = 5
        hq  = zeros(Te, nv, ns, nq); hq[:, :, 1, :] .= 0.3; hq[:, :, 2, :] .= 0.7
        hpe = zeros(Te, nv, ns); hpe[:, :, 1] .= 0.9; hpe[:, :, 2] .= 0.1
        iq  = zeros(Te, nv, nq); ipe = zeros(Te, nv); spe = zeros(Te, ns); act = zeros(Te, nv)
        hd  = M.BayesianHistoricalDecomposition{Float64}(hq, hpe, iq, ipe, spe, act,
                Te, ["a", "b"], ["s1", "s2"], levels, :cholesky, 0, 0, 0)
        hm  = plot_result(hd; stat=:mean)
        hmd = plot_result(hd; stat=:median)
        @test occursin("posterior mean", hm.html)
        @test occursin("posterior median", hmd.html)
        @test hm.html != hmd.html
        @test_throws ArgumentError plot_result(hd; stat=:bogus)
    end

    # -------------------------------------------------------------------------
    # PLT-06 — horizontal bar orientation + log-scale option
    # -------------------------------------------------------------------------
    @testset "PLT-06 bar orientation=h + logscale" begin
        dj = M._json_array_of_objects([["x" => M._json("Alpha"), "impact" => M._json(1.2)],
                                       ["x" => M._json("Beta"),  "impact" => M._json(-0.6)]])
        sj = M._series_json(["Impact"], ["#1f77b4"]; keys=["impact"])
        jh = M._render_bar_js("p_h", dj, sj; mode="grouped", orientation="h", xlabel="Impact")
        @test occursin("d3.scaleBand().domain(data.map(d=>d.x)).range([0,h])", jh)  # y = band(names)
        @test occursin("d3.axisLeft(y)", jh)                                        # names on y-axis
        @test occursin("orientation = 'h'", jh)
        # default vertical: categories on the x-band (unchanged)
        jv = M._render_bar_js("p_v", dj, sj; mode="grouped")
        @test occursin("d3.scaleBand().domain(data.map(d=>d.x)).range([0,w])", jv)  # x = band(names)
        @test occursin("orientation = 'v'", jv)                                     # default vertical
        # log-scale value axis (for singular-value bars)
        jl = M._render_bar_js("p_l", dj, sj; mode="grouped", orientation="h", logscale=true)
        @test occursin("d3.scaleLog()", jl)
        for (_, lit) in extract_json_blocks(jh); assert_strict_json(lit); end
    end

    # -------------------------------------------------------------------------
    # PLT-04 — filter Original-line alignment (offset → calendar)
    # -------------------------------------------------------------------------
    @testset "PLT-04 filter Original alignment" begin
        tr = collect(1.0:5.0); cyc = fill(0.1, 5)
        orig = collect(10.0:16.0)                          # length 7 = n(5)+offset(2)
        dj = M._filter_data_json(tr, cyc; original=orig, offset=2)
        val, _ = _tj_parse_value(dj, firstindex(dj))
        @test val[1]["x"] == 3.0                            # first drawn x = offset+1
        @test val[1]["orig"] == orig[3]                     # aligned to calendar position 3
        # too-short original → ArgumentError (never silently shift/truncate)
        @test_throws ArgumentError M._filter_data_json(tr, cyc; original=collect(1.0:5.0), offset=2)

        # Hamilton with offset>0 and no original ⇒ Original omitted + note, no "orig" key
        y = cumsum(randn(200)); r = filter_hamilton(y)
        p = plot_result(r)
        @test occursin("original not supplied", p.html)
        for (nm, lit) in extract_json_blocks(p.html)
            nm == "data" && @test !occursin("\"orig\"", lit)
        end
        # correct-length original still renders fine
        check_plot(plot_result(r; original=y))
    end

    # -------------------------------------------------------------------------
    # PLT-08 — Date serializer + x_ticks/regions renderer options + dated dispatch
    # -------------------------------------------------------------------------
    @testset "PLT-08 _json(Date) + x_ticks/regions options" begin
        @test M._json(Date(2020, 3, 31)) == "\"2020-03-31\""
        @test occursin("2020-03-31T", M._json(DateTime(2020, 3, 31, 12)))

        dj = _line_dj(1:4); sj = _line_sj()
        # null path: integer-tick fallback (byte-identical axis line, no tickValues)
        jnull = M._render_line_js("p_tn", dj, sj)
        @test occursin("d3.axisBottom(x).ticks(Math.min(xVals.length,8))", jnull)
        @test !occursin("tickValues", jnull)
        # provided: ticks drawn only at data x-values, with supplied labels
        xt = M._x_ticks_json([1, 2, 3, 4], ["2020Q1", "2020Q2", "2020Q3", "2020Q4"])
        jt = M._render_line_js("p_tt", dj, sj; x_ticks_json=xt)
        @test occursin("tickValues", jt)
        @test occursin("2020Q1", jt)
        @test !occursin("d3.axisBottom(x).ticks(Math.min(xVals.length,8))", jt)
        @test M._x_ticks_json([1, 2, 3], nothing) == "null"
        @test_throws ArgumentError M._x_ticks_json([1, 2, 3], ["a", "b"])

        # regions_json shade option (recession bands; PLT-20 dependency)
        jr = M._render_line_js("p_rg", dj, sj;
                    regions_json="[{\"x0\":2,\"x1\":3,\"color\":\"#888\",\"alpha\":0.12}]")
        @test occursin("regions.forEach", jr)
        @test occursin("x(rg.x0)", jr)
    end

    @testset "PLT-08 dated TimeSeriesData shows dates not integers" begin
        # (the tickValues/null-axis toggle is asserted at the renderer level above;
        # here we check the DISPATCH picks up d.dates. "tickValues" cannot be scanned
        # in the full html — the inlined D3 source legitimately contains that token.)
        d = TimeSeriesData(cumsum(randn(6)); varname="gdp")
        p0 = plot_result(d)                                   # undated → integer "Time" axis
        @test occursin(".text(\"Time\")", p0.html)
        @test !occursin(".text(\"Date\")", p0.html)
        @test !occursin("2019Q1", p0.html)
        set_dates!(d, ["2019Q1", "2019Q2", "2019Q3", "2019Q4", "2020Q1", "2020Q2"])
        p1 = plot_result(d)                                   # dated → date-string axis
        @test occursin(".text(\"Date\")", p1.html)
        @test !occursin(".text(\"Time\")", p1.html)           # x-label switched
        @test occursin("2019Q1", p1.html)                     # date label present
    end

    # -------------------------------------------------------------------------
    # PLT-07 — HA wealth distribution conserves mass (bin-aggregate, not point-sample)
    # -------------------------------------------------------------------------
    @testset "PLT-07 HA wealth mass conservation" begin
        ss = compute_steady_state(load_ha_example(:krusell_smith))
        n_a = ss.grid.n_points[1]
        @test n_a > 60                                        # binning path exercised
        p = plot_result(ss)                                   # view=:distribution
        total = sum(ss.distribution)
        masssum = 0.0; found = false
        for (nm, lit) in extract_json_blocks(p.html)
            nm == "data" || continue
            v, _ = _tj_parse_value(lit, firstindex(lit))
            for o in v; masssum += o["mass"]; end
            found = true
        end
        @test found
        @test isapprox(masssum, total; atol=1e-8)             # displayed mass == distribution mass
        @test occursin("grid nodes in", p.html)               # binning note visible (C7)
    end
end

# =============================================================================
# PLT-19 — new renderer primitives (scatter overlays/shapes, vbar relocation,
# histogram, box, fan) + the pre-shipped statistical converters. Renderer tests
# per plotrule A9 ("its own unit test"); converter tests per A5/A6.
# =============================================================================
@testset "Plotting PLT-19 renderer primitives + converters" begin

    _pt_dj(xs) = M._json_array_of_objects(
        [["x" => M._json(float(x)), "y" => M._json(float(x)), "group" => M._json("g")] for x in xs])
    _grp1() = "[{\"name\":\"g\",\"color\":\"#1f77b4\"}]"

    # -------------------------------------------------------------------------
    # A1 — every renderer now lives ONLY in render.jl
    # -------------------------------------------------------------------------
    @testset "PLT-19/A1 renderers relocated into engine/render_*.jl" begin
        srcdir = joinpath(dirname(pathof(MacroEconometricModels)), "plotting")
        defs = String[]
        for (root, _, files) in walkdir(srcdir)
            for fn in files
                endswith(fn, ".jl") || continue
                f = joinpath(root, fn)
                for ln in eachline(f)
                    m = match(r"^function (_render_\w+_js)", ln)
                    m === nothing || push!(defs, fn * ":" * m.captures[1])
                end
            end
        end
        # scatter + vbar must now be defined in render_charts.jl (not did.jl/spectral.jl)
        @test "render_charts.jl:_render_scatter_js" in defs
        @test "render_charts.jl:_render_vbar_js" in defs
        @test "render_charts.jl:_render_histogram_js" in defs
        @test "render_charts.jl:_render_box_js" in defs
        @test "render_charts.jl:_render_fan_js" in defs
        @test !("did.jl:_render_scatter_js" in defs)          # deleted from did.jl
        @test !("spectral.jl:_render_vbar_js" in defs)        # deleted from spectral.jl
    end

    # -------------------------------------------------------------------------
    # Scatter: sloped overlay (A4), ref circle, big-N cap (C7), integer_x
    # -------------------------------------------------------------------------
    @testset "PLT-19 scatter overlays / shapes / big-N / integer_x" begin
        dj = _pt_dj(1:5); gj = _grp1()

        ov = "[{\"x1\":0,\"y1\":0,\"x2\":5,\"y2\":5,\"color\":\"#d62728\",\"dash\":\"4,3\"}]"
        js = M._render_scatter_js("p_ov", dj, gj; line_overlays_json=ov, xlabel="x", ylabel="y")
        @test occursin("lineOverlays.forEach", js)
        @test occursin(".attr('x1', x(o.x1)).attr('y1', y(o.y1))", js)  # data coords → own scales
        @test count("const margin", js) == 1                            # single scale block (A4, no clone)

        rs = "[{\"type\":\"circle\",\"cx\":0,\"cy\":0,\"r\":1}]"
        jsc = M._render_scatter_js("p_c", dj, gj; ref_shapes_json=rs)
        @test occursin("g.append('ellipse')", jsc)                      # circle → ellipse thru scales
        @test occursin("s.cx + s.r", jsc)

        jsi = M._render_scatter_js("p_i", dj, gj; integer_x=true)
        @test occursin("tickFormat(d3.format('d'))", jsi)
        jsd = M._render_scatter_js("p_d", dj, gj)
        @test occursin("d3.axisBottom(x).ticks(8)", jsd)
        @test !occursin("tickFormat(d3.format('d'))", jsd)

        big = M._json_array_of_objects(
            [["x" => M._json(float(i)), "y" => M._json(float(i)), "group" => M._json("g")] for i in 1:3000])
        jsb = M._render_scatter_js("p_b", big, gj)
        @test occursin("data.length > CAP", jsb)
        @test occursin("showing '+drawn.length+' of '+subN+' points", jsb)  # C7 note
        assert_strict_json(big)                                          # full 3000-point data valid
        for (_, lit) in extract_json_blocks(jsb); assert_strict_json(lit); end

        # relocated scatter renders end-to-end into a full standalone document
        sp = M._PanelSpec("p_se", "Scatter", M._render_scatter_js("p_se", dj, gj; xlabel="x", ylabel="y"))
        check_plot(M._make_plot([sp]))
    end

    # -------------------------------------------------------------------------
    # Histogram renderer + _histogram_bins / _kde_line converters
    # -------------------------------------------------------------------------
    @testset "PLT-19 histogram renderer + bins/kde converters" begin
        bins = M._histogram_bins([1.0, 2.0, NaN, Inf, -Inf, 3.0, 2.5])   # NaN/Inf dropped
        @test !occursin("null", bins)
        @test !occursin("NaN", bins)
        assert_strict_json(bins)

        binsd = M._histogram_bins(randn(500); density=true)             # density integrates to 1
        v, _ = _tj_parse_value(binsd, firstindex(binsd))
        @test isapprox(sum(o["y"] * (o["x1"] - o["x0"]) for o in v), 1.0; atol=1e-6)

        @test M._histogram_bins(Float64[]) == "[]"                      # empty → no bins
        @test M._histogram_bins([NaN, Inf]) == "[]"                     # all dropped
        assert_strict_json(M._histogram_bins([5.0]))                    # single obs, no error
        bc = M._histogram_bins(fill(3.0, 10))                           # constant → one bin
        vc, _ = _tj_parse_value(bc, firstindex(bc))
        @test length(vc) == 1

        xs, dens = M._kde_line(randn(400))
        @test isapprox(sum(dens) * (xs[2] - xs[1]), 1.0; atol=0.05)     # KDE integrates to ~1
        xs2, dens2 = M._kde_line([1.0, NaN, 2.0, Inf, 3.0])            # NaN dropped
        # T159: kept — NaN/Inf-drop IS the contract; the integrates-to-1 pin above guards the KDE.
        @test all(isfinite, dens2)

        sj = "[{\"name\":\"Data\",\"color\":\"#1f77b4\"},{\"name\":\"KDE\",\"color\":\"#d62728\"}]"
        jr = M._render_histogram_js("p_hist", binsd, sj;
                 density_json=M._kde_line_json(randn(200)),
                 ref_lines_json="[{\"value\":0,\"axis\":\"x\",\"color\":\"#d62728\"}]",
                 xlabel="Value", ylabel="Density")
        @test occursin("rect.bar", jr)
        @test occursin("d3.line()", jr)                                # density overlay curve
        @test occursin(".attr('x1',x(r.value)).attr('x2',x(r.value))", jr)  # axis:x vertical ref
        for (_, lit) in extract_json_blocks(jr); assert_strict_json(lit); end

        sjh = "[" * M._json_obj(["name" => M._json(HOSTILE_NAME), "color" => M._json("#1f77b4")]) * "]"
        jh = M._render_histogram_js("p_he", binsd, sjh; xlabel=HOSTILE_NAME)
        @test !occursin("</script>", jh)
        @test !occursin("<c>", jh)
    end

    # -------------------------------------------------------------------------
    # Box renderer + _boxplot_stats converter
    # -------------------------------------------------------------------------
    @testset "PLT-19 box renderer + boxplot stats" begin
        s = M._boxplot_stats([1.0, 2.0, 3.0, 4.0, 5.0, 100.0])         # 100 = outlier
        @test s.q1 <= s.med <= s.q3
        @test 100.0 in s.outliers
        @test s.whishi < 100.0

        sc = M._boxplot_stats(fill(7.0, 20))                           # constant collapses to median
        @test sc.whislo == sc.q1 == sc.med == sc.q3 == sc.whishi == 7.0
        @test isempty(sc.outliers)

        sn = M._boxplot_stats([1.0, NaN, 2.0, Inf, 3.0])              # NaN dropped
        @test sn.med == 2.0

        Random.seed!(1)
        bj = M._boxes_json(["A", "B"], [randn(50), randn(50) .+ 2])
        assert_strict_json(bj)
        jv = M._render_box_js("p_bv", bj; orientation=:v, xlabel="Group", ylabel="Value")
        @test occursin("const horiz = false", jv)
        jhz = M._render_box_js("p_bh", bj; orientation=:h, tip_label="Sector")
        @test occursin("const horiz = true", jhz)
        @test occursin("Sector", jhz)                                  # tip_label prefix (A2)

        bjc = M._boxes_json(["C"], [fill(3.0, 10)])                    # constant series renders
        assert_strict_json(bjc)
        @test occursin("append('svg')", M._render_box_js("p_bc", bjc))

        bjh = M._boxes_json([HOSTILE_NAME], [randn(20)])              # escaping
        @test !occursin("</script>", M._render_box_js("p_bhe", bjh))
    end

    # -------------------------------------------------------------------------
    # Fan renderer + _fan_data_json / _fan_bands_json converters
    # -------------------------------------------------------------------------
    @testset "PLT-19 fan renderer + fan converters" begin
        levels = [0.05, 0.25, 0.5, 0.75, 0.95]; Tn = 8; nq = 5
        q = zeros(Tn, nq)
        for t in 1:Tn, j in 1:nq; q[t, j] = levels[j]; end
        central = fill(0.5, Tn)

        dj = M._fan_data_json(q, levels, central)
        fj = M._fan_bands_json(levels)
        assert_strict_json(dj); assert_strict_json(fj)
        fv, _ = _tj_parse_value(fj, firstindex(fj))
        @test length(fv) == 2                                          # 5 levels → 2 nested bands
        @test any(o -> endswith(o["label"], "95%"), fv)
        @test any(o -> endswith(o["label"], "75%"), fv)
        @test fv[1]["alpha"] < fv[2]["alpha"]                          # outer→inner alpha ramp
        @test fv[1]["lo_key"] == "q1" && fv[1]["hi_key"] == "q5"       # keys match sorted re-keying

        @test_throws ArgumentError M._fan_data_json(q, levels[1:4], central)  # level/col mismatch

        js = M._render_fan_js("p_fan", dj, fj; xlabel="Horizon", ylabel="Response")
        @test occursin("fan.forEach", js)
        @test occursin("95%", js) && occursin("75%", js)               # k legend-labelled bands
        @test occursin("Median", js)                                   # central label (default)
        jsm = M._render_fan_js("p_fan2", dj, fj; central_label="Mean")
        @test occursin("Mean", jsm)                                    # honest central label (C6)
        for (_, lit) in extract_json_blocks(js); assert_strict_json(lit); end
    end

    # -------------------------------------------------------------------------
    # Line renderer integer_x option (PLT-17 prep; scatter shares it)
    # -------------------------------------------------------------------------
    @testset "PLT-19 line integer_x option" begin
        lsj = "[" * M._json_obj(["name" => M._json("s"), "color" => M._json("#1f77b4"),
                                 "key" => M._json("y"), "dash" => M._json("")]) * "]"
        ldj = M._json_array_of_objects([["x" => M._json(x), "y" => M._json(float(x))] for x in 0:5])
        ji = M._render_line_js("p_lix", ldj, lsj; integer_x=true)
        @test occursin("tickFormat(d3.format('d'))", ji)
        @test occursin("Math.ceil(_xd[0])", ji)
        jd = M._render_line_js("p_lid", ldj, lsj)                      # default unchanged
        @test occursin("d3.axisBottom(x).ticks(Math.min(xVals.length,8))", jd)
        @test !occursin("tickFormat(d3.format('d'))", jd)
        xt = M._x_ticks_json(collect(0:5), ["a","b","c","d","e","f"])  # date map still wins
        jt = M._render_line_js("p_lit", ldj, lsj; x_ticks_json=xt, integer_x=true)
        @test occursin("tickValues(_xtv", jt)
        @test !occursin("tickFormat(d3.format('d'))", jt)
    end

    # -------------------------------------------------------------------------
    # Shared statistical converters: OLS fit line, FWL, correlation
    # -------------------------------------------------------------------------
    @testset "PLT-19 stat converters (ols / fwl / corr)" begin
        x = collect(1.0:10.0); y = 2.0 .* x .+ 1.0
        ov = M._ols_fit_line(x, y; degree=1)
        ovv, _ = _tj_parse_value(ov, firstindex(ov))
        @test length(ovv) == 1                                         # degree 1 = one segment
        sg = ovv[1]
        @test isapprox((sg["y2"] - sg["y1"]) / (sg["x2"] - sg["x1"]), 2.0; atol=1e-8)
        ov2 = M._ols_fit_line(x, y .+ 0.1 .* x .^ 2; degree=2)
        ov2v, _ = _tj_parse_value(ov2, firstindex(ov2))
        @test length(ov2v) > 1                                         # degree 2 = polyline
        assert_strict_json(M._ols_fit_line([1.0, 2.0, NaN, 4.0], [1.0, 2.0, 3.0, 4.0]))

        Random.seed!(11)
        z = randn(120); xreg = 0.5 .* z .+ randn(120)
        yreg = 3.0 .* xreg .+ 2.0 .* z .+ 0.1 .* randn(120)
        rx = M._fwl_residualize(xreg, z); ry = M._fwl_residualize(yreg, z)
        b_fwl = sum(rx .* ry) / sum(rx .^ 2)
        b_mv = (hcat(ones(120), xreg, z) \ yreg)[2]
        @test isapprox(b_fwl, b_mv; atol=1e-8)                         # FWL theorem

        Random.seed!(5)
        Msamp = hcat(randn(80), randn(80))
        cj = M._corr_matrix_json(Msamp; labels=["a", "b"])
        assert_strict_json(cj)
        cv, _ = _tj_parse_value(cj, firstindex(cj))
        @test all(o -> isapprox(o["v"], 1.0; atol=1e-8), [o for o in cv if o["x"] == o["y"]])
        assert_strict_json(M._corr_matrix_json([1.0 2.0; NaN 4.0; 3.0 6.0]; labels=["a", "b"]))
        @test_throws ArgumentError M._corr_matrix_json(Msamp; labels=["a"])
    end

    # -------------------------------------------------------------------------
    # Shared 4-panel residual-diagnostics helper (A6, pre-shipped for PLT-24/25)
    # -------------------------------------------------------------------------
    @testset "PLT-19 _residual_diagnostics_panels" begin
        Random.seed!(3)
        panels = M._residual_diagnostics_panels(randn(120), randn(120); varname="gdp")
        @test length(panels) == 4
        @test panels[1].title == "Residual vs Fitted"
        @test panels[3].title == "Normal Q-Q"
        @test panels[4].title == "Residual ACF"
        @test occursin("lineOverlays.forEach", panels[3].js)          # Q-Q 45° via overlay (A4)
        @test count("const margin", panels[3].js) == 1                # no scale-clone
        @test occursin("gdp Residual", panels[2].js)                  # varname threaded (live kwarg)
        p = M._make_plot(panels; title="Residual Diagnostics", ncols=2)
        check_plot(p)
        assert_all_json_valid(p)
        pc = M._residual_diagnostics_panels(fill(0.5, 50), randn(50))  # constant resid, no error
        @test length(pc) == 4
    end
end

# =============================================================================
# PLT-09 (consolidation) / 10 (String+Int selection) / 11 (palette + no silent
# truncation) / 12 (kwarg vocab, view validation, title formatting). Batch B/C.
# =============================================================================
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
        Random.seed!(2611)
        m25 = estimate_var(randn(200, 25), 1)
        pf = plot_result(fevd(m25, 6); var=1)
        check_plot(pf)
        ph = plot_result(historical_decomposition(m25, size(m25.Y, 1) - m25.p); var=1)
        check_plot(ph)

        # FactorModel factor cap visible + raisable (C7)
        Random.seed!(2612)
        fm = estimate_factors(randn(200, 20), 12)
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

        Random.seed!(2610)
        m = estimate_var(randn(120, 3), 2)                        # varnames y1,y2,y3
        fc = forecast(m, 8)
        @test panel_titles(plot_result(fc; var=2).html) ==
              panel_titles(plot_result(fc; var="y2").html) == ["y2"]
        @test_throws ArgumentError plot_result(fc; var="nope")
        @test_throws ArgumentError plot_result(fc; var=9)

        # FactorForecast: synthetic names accepted + bounds-checked
        fcf = forecast(estimate_dynamic_factors(randn(200, 8), 2, 1), 6)
        @test panel_titles(plot_result(fcf; view=:factor, var=1).html) ==
              panel_titles(plot_result(fcf; view=:factor, var="Factor 1").html)
        @test_throws ArgumentError plot_result(fcf; view=:factor, var=99)
        @test_throws ArgumentError plot_result(fcf; view=:factor, var="Factor 99")
    end

    # -------------------------------------------------------------------------
    # PLT-12 — view validation (C5), title formatting (C9), dup-key (A7)
    # -------------------------------------------------------------------------
    @testset "PLT-12 view validation + title _fmt + forecast bridge" begin
        # FactorForecast view= validation
        fcf = forecast(estimate_dynamic_factors(randn(200, 6), 2, 1), 6)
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
        dj = M._forecast_data_json(randn(10), randn(10) .- 1, randn(10) .+ 1;
                                   history=randn(30), n_history=20)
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
        @test occursin("'#2ca02c'", jc)                            # color threaded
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
        Random.seed!(1313)
        Xb = randn(140, 2); yb = Float64.((Xb[:, 1] .+ 0.3 .* randn(140)) .> 0)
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
        Random.seed!(1314)
        f4 = fevd(estimate_var(randn(160, 4), 1), 6)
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
        Random.seed!(1414)
        p = plot_result(irf(estimate_var(randn(60, 2), 2), 6; ci_method=:none); var=1, shock=1)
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
        Random.seed!(1717)
        m = estimate_var(randn(160, 2), 2)
        ph = plot_result(historical_decomposition(m, size(m.Y, 1) - m.p); var=1)
        hasref = any((nm == "refLines" && occursin("\"value\":0", lit))
                     for (nm, lit) in extract_json_blocks(ph.html))
        @test hasref

        # IRF forces integer horizon ticks (no h = 2.5)
        Random.seed!(1718)
        pirf = plot_result(irf(estimate_var(randn(80, 2), 2), 6; ci_method=:none); var=1, shock=1)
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
        Random.seed!(1818)
        m = estimate_var(randn(120, 3), 2)
        fc = forecast(m, 8)

        # matrix history → History series + forecast-origin vline + valid bridge
        p = plot_result(fc; history=randn(40, 3))
        check_plot(p)
        @test occursin("History", p.html)
        hasx = any((nm == "refLines" && occursin("\"axis\":\"x\"", lit))
                   for (nm, lit) in extract_json_blocks(p.html))
        @test hasx                                                  # forecast-origin vline
        for (nm, lit) in extract_json_blocks(p.html)
            nm == "data" && assert_strict_json(lit)                # bridge: no duplicate "fc"
        end

        # vector history with a single var selected
        p1 = plot_result(fc; var=1, history=randn(40))
        check_plot(p1)
        @test occursin("History", p1.html)

        # wrong-width matrix → ArgumentError; vector with multiple panels → ArgumentError
        @test_throws ArgumentError plot_result(fc; history=randn(40, 2))
        @test_throws ArgumentError plot_result(fc; history=randn(40))

        # BVAR / VECM / LP / Factor all accept history via the shared helper
        post = estimate_bvar(randn(120, 2), 2; n_draws=60)
        @test occursin("History", plot_result(forecast(post, 6); history=randn(30, 2)).html)

        vecm = estimate_vecm(cumsum(randn(150, 3), dims=1), 2; rank=1)
        @test occursin("History", plot_result(forecast(vecm, 8); history=randn(40, 3)).html)

        lp = estimate_lp(randn(100, 3), 1, 8; lags=2)
        lfc = forecast(lp, [i == 1 ? 1.0 : 0.0 for i in 1:8])
        @test occursin("History", plot_result(lfc; history=randn(30, size(lfc.forecast, 2))).html)

        fm = estimate_dynamic_factors(randn(200, 6), 2, 1)
        pf = plot_result(forecast(fm, 6); view=:observable, history=randn(50, 6))
        @test occursin("History", pf.html)
        @test_throws ArgumentError plot_result(forecast(fm, 6); view=:observable, history=randn(50, 3))
    end

    @testset "PDES-01/02 bugfixes & dynamic dark palette (#963, #964)" begin
        rng = Xoshiro(5502)

        # _cap_note with empty kw never emits "(raise with =)"
        @test M._cap_note("factors", 5, 8, "") == "Showing 5 of 8 factors."
        @test M._cap_note("factors", 8, 8, "") == ""
        @test M._cap_note("variables", 4, 8, "max_vars") == "Showing 4 of 8 variables (raise with max_vars=)."

        # Nonnegative bar guards in horizontal (vMin) and vertical (yMin) branches
        jb = M._render_bar_js("pb_nonneg", "[{\"x\":\"A\",\"v\":1.0}]",
                              M._series_json(["v"], [M._PLOT_SERIES[1]]; keys=["v"]))
        @test occursin("vMin<0?vPad:0", jb)
        @test occursin("yMin < 0 ? yPad : 0", jb)

        # Dark-surface CSS vars and live seriesColor mapping
        css = M._render_css(1)
        for (i, c) in enumerate(M._PLOT_SERIES_DARK)
            @test occursin("--mem-series-$(i): $(c);", css)
        end
        @test occursin("--mem-alert: $(M._PLOT_ALERT_DARK);", css)
        jsc = M._render_js_core()
        @test occursin("seriesColor", jsc)
        @test occursin(lowercase(M._PLOT_SERIES[1]), jsc)

        # Theme-aware boxplot strokes/fills
        jbox = M._render_box_js("bx_t", M._boxes_json(["A"], [randn(rng, 20)]))
        @test occursin("var(--mem-series-1)", jbox)
        @test occursin("var(--mem-ink-strong)", jbox)
        @test occursin("var(--mem-alert)", jbox)

        # CGARCH :components uses free-scale line plot (not 0..1 area plot)
        cg = M._suppress_warnings() do
            estimate_cgarch(simulate_garch11(n=300, seed=5502))
        end
        pcg = plot_result(cg; view=:components)
        check_plot(pcg)
        @test occursin("\"Volatility\"", pcg.html)
        @test !occursin("d3.format('.0%')", pcg.html)

        # LifeCycleSteadyState :distribution uses valid lo_key/hi_key bands (no undefined/NaN)
        inc = M.IncomeProcess{Float64}(ones(1, 1), [1.0], [1.0], :income)
        lc = LifeCycleOLG(; J=16, J_retire=12, survival=0.995,
                          income=inc, a_max=40.0, n_a=30, beta=0.97, sigma=2.0,
                          replacement=0.0, n_pop=0.0, annuities=true)
        ss_lc = lifecycle_steady_state(lc; r_bounds=(-0.01, 0.15), tol=1e-4, max_iter=35)
        plc = plot_result(ss_lc; view=:distribution)
        check_plot(plc)
        @test occursin("\"lo_key\":\"lo\"", plc.html)
        @test occursin("\"hi_key\":\"hi\"", plc.html)
        @test !occursin("\"lower\":[", plc.html)
    end

    # -------------------------------------------------------------------------
    # PX-02 (#955) — scene IR, DejaVu font metrics, SVG core primitives
    # -------------------------------------------------------------------------
    @testset "PX-02 scene IR, font metrics, ticks, scales, LUTs, theme (#955)" begin
        # Vendored font path & font metrics
        fdir = M._plot_fonts_dir()
        @test isdir(fdir)
        @test isfile(joinpath(fdir, "DejaVuSans.ttf"))
        @test isfile(joinpath(fdir, "DejaVuSans-Bold.ttf"))

        @test M._measure_text_px("GDP", 12) > 0
        @test M._measure_text_px("GDP", 12) < M._measure_text_px("WWW", 12)
        @test M._measure_text_px("α θ Δ", 12) > 0
        @test M._measure_text_px("β\u0302", 12) ≈ M._measure_text_px("β", 12)
        @test M._measure_text_px("GDP", 12; bold=true) > M._measure_text_px("GDP", 12; bold=false)

        # Nice ticks (integer + uniform fixed-decimal + flat fallback)
        ivals, ilabs = M._svg_nice_ticks(0, 10, 6; integer=true)
        @test all(v -> isapprox(v, round(v); atol=1e-9), ivals)
        @test all(l -> !occursin('.', l), ilabs)

        cvals, clabs = M._svg_nice_ticks(0.0, 0.75, 5; integer=false)
        @test length(cvals) == length(clabs) >= 2
        decs = [occursin('.', l) ? length(split(l, '.')[2]) : 0 for l in clabs]
        @test length(unique(decs)) == 1

        fvals, flabs = M._svg_nice_ticks(5.0, 5.0, 5)
        @test !isempty(fvals) && all(isfinite, fvals) && length(fvals) == length(flabs)

        # Scales
        ls = M._LinearScale(0.0, 10.0, 0.0, 100.0)
        @test ls(0.0) ≈ 0.0 && ls(5.0) ≈ 50.0 && ls(10.0) ≈ 100.0
        lgs = M._LogScale(1.0, 100.0, 0.0, 200.0)
        @test lgs(1.0) ≈ 0.0 && lgs(10.0) ≈ 100.0 && lgs(100.0) ≈ 200.0
        bs = M._BandScale(["A", "B", "C"], 0.0, 300.0, 0.2)
        @test M._bandwidth(bs) > 0
        @test M._band_center(bs, "A") < M._band_center(bs, "B") < M._band_center(bs, "C")

        # XML escaping & NaN-splitting path builders
        escaped = M._esc_xml("a & b < c > \"d\" 'e'\x01\t\n")
        @test escaped == "a &amp; b &lt; c &gt; &quot;d&quot; &#39;e&#39;\t\n"

        slin = M._LinearScale(1.0, 5.0, 0.0, 40.0)
        sy = M._LinearScale(0.0, 4.0, 40.0, 0.0)
        p_nan = M._svg_polyline_path([1.0, 2.0, 3.0, 4.0, 5.0], [1.0, 2.0, NaN, 3.0, 4.0], slin, sy)
        @test count(==('M'), p_nan) == 2

        b_nan = M._svg_band_path([1.0, 2.0, 3.0, 4.0, 5.0],
                                 [0.0, 0.5, NaN, 1.0, 1.5],
                                 [2.0, 2.5, NaN, 3.0, 3.5], slin, sy)
        @test count(==('M'), b_nan) == 2
        @test count(==('Z'), b_nan) == 2

        # 33-stop ColorBrewer LUTs
        @test M._svg_color_blues(0.0) != M._svg_color_blues(1.0)
        @test M._svg_color_rdbu(0.5) == "#f7f7f7"
        @test M._svg_color_rdbu(0.0) != M._svg_color_rdbu(1.0)

        # Theme resolver & color variable resolution
        th_cs = M._svg_theme(:default; profile=:cross_section)
        @test th_cs.frame === :open && th_cs.ci_style === :whisker && th_cs.bg == "#FFFFFF"
        th_ts = M._svg_theme(:default; profile=:time_series)
        @test th_ts.frame === :box && th_ts.ci_style === :band_dashed
        th_dk = M._svg_theme(:dark; frame=:open, ci_style=:band)
        @test th_dk.frame === :open && th_dk.ci_style === :band && th_dk.bg == "#0f1419"
        @test_throws ArgumentError M._svg_theme(:bogus)
        @test_throws ArgumentError M._svg_theme(:default; profile=:bogus)
        @test_throws ArgumentError M._svg_theme(:default; frame=:bogus)
        @test_throws ArgumentError M._svg_theme(:default; ci_style=:bogus)

        @test M._resolve_svg_color("var(--mem-alert)", th_dk) == M._PLOT_ALERT_DARK
        @test M._resolve_svg_color("var(--mem-series-1)", th_dk) == M._PLOT_SERIES_DARK[1]
        @test M._resolve_svg_color(M._PLOT_SERIES[1], th_dk) == M._PLOT_SERIES_DARK[1]

        # Minimal RFC 8259 JSON parser
        parsed = M._parse_plot_json("{\"a\":[1,-2.5,true,false,null,\"hi\\n\\u0041\"]}")
        @test parsed["a"][1] == 1.0 && parsed["a"][2] == -2.5
        @test parsed["a"][3] === true && parsed["a"][4] === false && parsed["a"][5] === nothing
        @test parsed["a"][6] == "hi\nA"
        @test_throws ArgumentError M._parse_plot_json("{bad}")
        @test_throws ArgumentError M._parse_plot_json("{\"a\":1} trailing")

        # Back-compat PlotOutput & _PanelSpec constructors + _make_plot FigureSpec
        p1 = PlotOutput("<html>1</html>")
        p2 = PlotOutput("<html>2</html>", "<div>2</div>")
        ps_old = M._PanelSpec("id1", "Title", "")
        @test p1.spec === nothing && p2.spec === nothing && ps_old.spec === nothing
        pfig = M._make_plot([ps_old]; title="Fig Title", subtitle="Sample 2000–2020",
                            source="Fred", note="Note text", profile=:cross_section, share_y=:row)
        @test pfig.spec isa M._FigureSpec
        @test pfig.spec.subtitle == "Sample 2000–2020"
        @test pfig.spec.profile === :cross_section
        @test pfig.spec.share_y === :row
    end

    # -------------------------------------------------------------------------
    # PDES-03..05 (#965, #966, #967 core) — publication scheme, CSS Grid, dates
    # -------------------------------------------------------------------------
    @testset "PDES-03..05 core scheme, layout, calendar dates & origin (#965, #966, #967)" begin
        css3 = M._render_css(3)
        @test occursin("display: grid", css3)
        @test occursin("--mem-ncols: 3", css3)
        @test occursin("--mem-panel-width: 33%", css3)
        @test occursin(".figure-subtitle", css3)
        @test occursin("tabular-nums", css3)
        @test !occursin("border: 1px solid", css3)

        # Single-panel duplicate title suppression & distinct panel title retention
        p_dup = M._make_plot([M._PanelSpec("d1", "Same Title", "")];
                             title="Same Title", subtitle="Sub Info")
        @test occursin("<div class=\"figure-title\">Same Title</div>", p_dup.html)
        @test occursin("<div class=\"figure-subtitle\">Sub Info</div>", p_dup.html)
        @test !occursin("<div class=\"panel-title\">Same Title</div>", p_dup.html)

        p_diff = M._make_plot([M._PanelSpec("d2", "Inner Title", "")]; title="Outer Title")
        @test occursin("<div class=\"panel-title\">Inner Title</div>", p_diff.html)

        # Dashed-perimeter CI band, dynamic left margin, uniform ticks, external legend
        jl = M._render_line_js("p_ci", "[{\"x\":1,\"v\":1.0,\"lo\":0.5,\"hi\":1.5}]",
                               M._series_json(["Est"], [M._PLOT_SERIES[1]]; keys=["v"]);
                               bands_json="[{\"lo_key\":\"lo\",\"hi_key\":\"hi\",\"name\":\"95% CI\",\"color\":\"#1B4F8A\",\"alpha\":0.16}]",
                               ci_style=:band_dashed)
        @test occursin("4,2.5", jl)
        @test occursin("leftMargin", jl)
        @test occursin("uniformTickFormat", jl)
        @test occursin("svg.attr('height'", jl)

        # Integer x ticks on fan, area, occbin; equal aspect scatter; clean coef plot
        jf = M._render_fan_js("p_fi", "[{\"x\":0,\"q1\":0,\"q2\":2,\"med\":1}]",
                              "[{\"lo_key\":\"q1\",\"hi_key\":\"q2\",\"label\":\"68%\"}]"; integer_x=true)
        @test occursin("d3.format('d')", jf)
        ja = M._render_area_js("p_ai", "[{\"x\":1,\"s1\":1.0}]",
                               M._series_json(["S1"], [M._PLOT_SERIES[1]]; keys=["s1"]); integer_x=true)
        @test occursin("d3.format('d')", ja)
        jo = M._render_occbin_panel_js("p_oi", "[{\"h\":0,\"lin\":0.1,\"pw\":0.2,\"bind\":1}]"; integer_x=true)
        @test occursin("d3.format('d')", jo)

        jsc_eq = M._render_scatter_js("p_eq", "[{\"x\":0.5,\"y\":0.2,\"group\":\"G\"}]",
                                      M._series_json(["G"], [M._PLOT_SERIES[1]]); aspect=:equal)
        @test occursin("aspect === 'equal'", jsc_eq)
        jcoef = M._render_coef_plot_js("p_cf", "[{\"name\":\"x1\",\"effect\":0.5,\"ci_lo\":0.1,\"ci_hi\":0.9}]")
        @test !occursin("effect-bar", jcoef)

        # Shade resolution (numeric 2/3/4-tuples + calendar strings + undated error)
        r_num = M._resolve_shade_regions([(2, 5), (7, 9, "#d9d9d9", 0.3)], 1:10)
        @test occursin("\"x0\":2.0", r_num) && occursin("\"x1\":9.0", r_num) && occursin("#d9d9d9", r_num)
        qdates = ["2007Q3", "2007Q4", "2008Q1", "2009Q1", "2009Q2", "2009Q3"]
        r_cal = M._resolve_shade_regions([("2007Q4", "2009Q2")], 1:6, qdates)
        @test occursin("\"x0\":2.0", r_cal) && occursin("\"x1\":5.0", r_cal)
        @test_throws ArgumentError M._resolve_shade_regions([("2007Q4", "2009Q2")], 1:6, nothing)

        # Calendar date extrapolation + forecast-origin helper
        @test M._extrapolate_forecast_dates(["2024Q4"], 2) == ["2025Q1", "2025Q2"]
        @test M._extrapolate_forecast_dates(["2024-12"], 1) == ["2025-01"]
        @test M._extrapolate_forecast_dates(["2024"], 1) == ["2025"]
        @test M._extrapolate_forecast_dates(["obs1"], 2) == ["+1", "+2"]

        oref, oreg = M._forecast_origin_json(4)
        @test occursin("\"value\":0", oref) && occursin("\"axis\":\"x\"", oref)
        @test occursin("\"x0\":0", oreg) && occursin("\"x1\":4", oreg)
        @test occursin("var(--mem-forecast-tint)", oreg)
    end

    @testset "PDES-04 & PDES-05 domain sweep (#966, #967)" begin
        rng = Xoshiro(966967)

        # Matrix IRF share_y=:row, edge axis labels, :none, and validation
        Y_irf = randn(rng, 80, 2)
        vd = estimate_var(Y_irf, 2)
        irf_pt = irf(vd, 6)
        p_irf = plot_result(irf_pt; ncols=2)
        check_plot(p_irf); assert_all_json_valid(p_irf)
        doms = collect(eachmatch(r"const fixedYDom = (\[[^\]]+\]|null);", p_irf.html))
        @test length(doms) == 4
        @test all(m -> m.captures[1] != "null", doms)
        @test doms[1].captures[1] == doms[2].captures[1]
        @test doms[3].captures[1] == doms[4].captures[1]
        @test count(".text(\"Horizon\")", p_irf.html) == 2
        @test count(".text(\"Response\")", p_irf.html) == 2

        p_irf_none = plot_result(irf_pt; ncols=2, share_y=:none)
        @test count("const fixedYDom = null;", p_irf_none.html) == 4
        @test_throws ArgumentError plot_result(irf_pt; share_y=:bogus)

        bvd = estimate_bvar(Y_irf, 2; n_draws=30)
        birf = irf(bvd, 6)
        p_birf = plot_result(birf; ncols=2)
        check_plot(p_birf); assert_all_json_valid(p_birf)
        bdoms = collect(eachmatch(r"const fixedYDom = (\[[^\]]+\]|null);", p_birf.html))
        @test length(bdoms) == 4
        @test all(m -> m.captures[1] != "null", bdoms)
        @test bdoms[1].captures[1] == bdoms[2].captures[1]
        @test bdoms[3].captures[1] == bdoms[4].captures[1]
        @test count(".text(\"Horizon\")", p_birf.html) == 2
        @test count(".text(\"Response\")", p_birf.html) == 2
        @test occursin("d3.format('d')", p_birf.html)
        @test_throws ArgumentError plot_result(birf; share_y=:bogus)

        # aspect=:equal complex-plane root scatters
        ar = estimate_arima(cumsum(randn(rng, 80)) .+ 0.2 .* randn(rng, 80), 2, 0, 0)
        p_ar_roots = plot_result(ar; view=:roots)
        check_plot(p_ar_roots); assert_all_json_valid(p_ar_roots)
        @test occursin("const aspect = \"equal\";", p_ar_roots.html)

        pst = PVARStability{Float64}([0.5 + 0.2im, 0.5 - 0.2im],
                                     [hypot(0.5, 0.2), hypot(0.5, 0.2)], true)
        p_pst = plot_result(pst)
        check_plot(p_pst); assert_all_json_valid(p_pst)
        @test occursin("const aspect = \"equal\";", p_pst.html)

        abcd = ABCDSystem([0.5 0.0; 0.0 0.4], [1.0; 0.5;;], [1.0 0.0], [1.0;;])
        p_abcd = plot_result(abcd; view=:eigenvalues)
        check_plot(p_abcd); assert_all_json_valid(p_abcd)
        @test occursin("const aspect = \"equal\";", p_abcd.html)

        # Integer x-ticks across discrete domains
        p_fevd = plot_result(fevd(vd, 6))
        check_plot(p_fevd); assert_all_json_valid(p_fevd)
        @test occursin("d3.format('d')", p_fevd.html)

        oirf = OccBinIRF{Float64}(zeros(10, 2), zeros(10, 2), zeros(Int, 10, 1), ["y", "pi"], "eps")
        p_oirf = plot_result(oirf)
        check_plot(p_oirf); assert_all_json_valid(p_oirf)
        @test occursin("d3.format('d')", p_oirf.html)

        p_fc_und = plot_result(forecast(vd, 4))
        check_plot(p_fc_und); assert_all_json_valid(p_fc_und)
        @test occursin("d3.format('d')", p_fc_und.html)

        # Single-panel duplicate title suppression, .figure-subtitle, horizontal bars, & RASResult
        io = load_example(:wiot)
        pm = plot_result(io_multipliers(io))
        check_plot(pm); assert_all_json_valid(pm)
        @test !occursin("<div class=\"panel-title\">", pm.html)
        @test occursin("<div class=\"figure-title\">", pm.html)
        @test occursin("const orientation = 'h';", pm.html)

        pras = plot_result(ras([2.0 1.0; 1.0 2.0], [4.0, 5.0], [3.0, 6.0]))
        check_plot(pras); assert_all_json_valid(pras)
        @test !occursin("<div class=\"panel-title\">", pras.html)
        @test occursin("const scaleType = \"sequential\";", pras.html)

        pras_neg = plot_result(M.RASResult{Float64}([2.0 -1.0; 0.5 3.0], [1.0, 1.0],
                                                  [1.0, 1.0], 1, true, :gras, [0.0, 0.0], [0.0, 0.0]))
        check_plot(pras_neg); assert_all_json_valid(pras_neg)
        @test occursin("const scaleType = \"diverging\";", pras_neg.html)

        p_af = plot_result(forecast(ar, 4))
        check_plot(p_af); assert_all_json_valid(p_af)
        @test !occursin("<div class=\"panel-title\">", p_af.html)
        @test occursin("<div class=\"figure-subtitle\">", p_af.html)

        p_mu = plot_result(estimate_midas(randn(rng, 80), randn(rng, 240); m=3, K=6, weights=:umidas, p_ar=0))
        check_plot(p_mu); assert_all_json_valid(p_mu)
        @test !occursin("<div class=\"panel-title\">", p_mu.html)

        nwr = NegativeWeightResult{Float64}(true, 1, -0.1, [0.4, -0.1, 0.7], [(1, 2), (2, 3), (3, 4)])
        p_nwr = plot_result(nwr)
        check_plot(p_nwr); assert_all_json_valid(p_nwr)
        @test occursin("const orientation = 'h';", p_nwr.html)
        @test p_nwr.spec.profile === :cross_section

        actual = randn(rng, 50)
        ev = forecast_evaluate(actual, hcat(actual .+ 0.3 .* randn(rng, 50),
                                            actual .+ 0.5 .* randn(rng, 50)))
        p_ev = plot_result(ev)
        check_plot(p_ev); assert_all_json_valid(p_ev)
        @test occursin("const orientation = 'h';", p_ev.html)

        I3 = [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0]
        cm = CounterfactualMoments{Float64}([:y, :pi, :r], I3, I3,
                                            [1.0, 0.5, 0.25], [0.8, 0.4, 0.2],
                                            I3, I3, nothing, zeros(4, 3, 3),
                                            "Taylor Rule", 4, 0.001, nothing)
        p_cm = plot_result(cm; view=:sd)
        check_plot(p_cm); assert_all_json_valid(p_cm)
        @test occursin("const orientation = 'h';", p_cm.html)

        did = M.DIDResult{Float64}(
            [0.1, 0.5, 0.4, 0.3], [0.1, 0.1, 0.1, 0.1],
            [-0.1, 0.3, 0.2, 0.1], [0.3, 0.7, 0.6, 0.5], [-2, 0, 1, 2], -1,
            nothing, nothing, 0.35, 0.05, 500, 50, 25, 25, :twfe,
            "y", "d", :notyettreated, :unit, 0.95, nothing, :universal, fill(false, 4), "y", nothing)
        p_did = plot_result(did)
        check_plot(p_did); assert_all_json_valid(p_did)
        @test occursin("\"value\":-0.5", p_did.html)
        @test p_did.spec.profile === :cross_section

        # End-to-end #967 calendar dates, shade=, forecast-origin dividers, breaks/filters/nowcasts/OPP
        T_cal = 72
        qdates = ["$(2000 + (k - 1) ÷ 4)Q$(mod1(k, 4))" for k in 1:T_cal]
        Y_cal = randn(rng, T_cal, 2)
        ts = TimeSeriesData(Y_cal; varnames=["GDP", "CPI"], frequency=Quarterly, dates=qdates)
        p_ts = plot_result(ts; shade=[("2007Q4", "2009Q2")])
        check_plot(p_ts); assert_all_json_valid(p_ts)
        @test occursin("2007Q4", p_ts.html)
        @test_throws ArgumentError plot_result(TimeSeriesData(Y_cal); shade=[("2007Q4", "2009Q2")])

        vd_cal = estimate_var(ts, 2)
        hd_cal = historical_decomposition(vd_cal, T_cal - 2)
        p_hd = plot_result(hd_cal; var=1, shade=[("2007Q4", "2009Q2")])
        check_plot(p_hd); assert_all_json_valid(p_hd)
        @test occursin("2007Q4", p_hd.html)

        fc_cal = forecast(vd_cal, 4)
        p_fc = plot_result(fc_cal; history=vd_cal.Y, n_history=16, shade=[("2015Q1", "2018Q2")])
        check_plot(p_fc); assert_all_json_valid(p_fc)
        @test occursin("2018Q1", p_fc.html)
        @test occursin("var(--mem-forecast-tint)", p_fc.html)
        @test occursin("\"value\":0", p_fc.html)

        ts1 = TimeSeriesData(cumsum(randn(rng, T_cal)); varname="GDP", frequency=Quarterly, dates=qdates)
        hp = filter_hp(ts1)
        p_hp = plot_result(hp; dates=qdates, shade=[("2007Q4", "2009Q2")])
        check_plot(p_hp); assert_all_json_valid(p_hp)
        @test occursin("2007Q4", p_hp.html)

        bub = test_sadf(ts1; n_sim=49)
        p_bub = plot_result(bub)
        check_plot(p_bub); assert_all_json_valid(p_bub)
        @test occursin("Q", p_bub.html)

        za = test_za(ts1)
        p_za = plot_result(za)
        check_plot(p_za); assert_all_json_valid(p_za)
        @test occursin("Q", p_za.html)

        X_bp = ones(T_cal, 1)
        p_and = plot_result(test_andrews(ts1, X_bp))
        check_plot(p_and); assert_all_json_valid(p_and)
        @test occursin("Q", p_and.html)

        p_bp = plot_result(test_bai_perron(ts1, X_bp; max_breaks=2))
        check_plot(p_bp); assert_all_json_valid(p_bp)
        @test occursin("Q", p_bp.html)

        orig_x13 = 100.0 .+ cumsum(randn(rng, 24))
        x13 = X13FilterResult{Float64}(orig_x13 .- 0.2, fill(0.1, 24), fill(0.1, 24),
                                       orig_x13 .- 0.1, orig_x13, :x13, (0, 1, 1, 0, 1, 1),
                                       4, :none, 0.1, 10.0, 0, 24, qdates[1:24])
        p_x13 = plot_result(x13; shade=[("2001Q1", "2002Q4")])
        check_plot(p_x13); assert_all_json_valid(p_x13)
        @test occursin("2000Q1", p_x13.html)

        X_nc = randn(rng, 24, 4)
        nc_mod = estimate_nowcast_dfm(X_nc, 3, 1; r=1, p=1)
        nr = NowcastResult{Float64}(nc_mod, X_nc, 4, 0.5, 0.6, :dfm, qdates[1:24])
        p_nr = plot_result(nr)
        check_plot(p_nr); assert_all_json_valid(p_nr)
        @test occursin("2000Q1", p_nr.html)

        opp_seq = OPPSequence{Float64}(
            ["2020Q1", "2020Q2", "2020Q3", "2020Q4"],
            zeros(1, 4), zeros(1, 4), zeros(1, 4), zeros(1, 4), zeros(1, 4),
            Dict(0.90 => cat(fill(-0.1, 1, 1, 4), fill(0.1, 1, 1, 4); dims=2)),
            Dict(0.90 => falses(1, 4)),
            ["mp"], "Loss")
        p_opp = plot_result(opp_seq; view=:fan)
        check_plot(p_opp); assert_all_json_valid(p_opp)
        @test occursin("2020Q1", p_opp.html)
        @test !occursin("d3.format('d')", p_opp.html)
    end

    @testset "PX-03..06 Static SVG/PNG/PDF Export (#956-#959)" begin
        rng = Xoshiro(956959)

        function _assert_valid_svg(svg::AbstractString)
            @test startswith(svg, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>")
            @test occursin("xmlns=\"http://www.w3.org/2000/svg\"", svg)
            @test occursin(r"<svg[^>]*width=\"\d+\"[^>]*height=\"\d+\"[^>]*viewBox=\"0 0 \d+ \d+\"", svg)
            @test !occursin("var(--mem-", svg)
            @test !occursin("<script", svg)
            @test !occursin("NaN", svg)
        end

        function _parse_svg_dims(svg::AbstractString)
            mw = match(r"<svg[^>]*width=\"(\d+)\"", svg)
            mh = match(r"<svg[^>]*height=\"(\d+)\"", svg)
            return (parse(Int, mw.captures[1]), parse(Int, mh.captures[1]))
        end

        # All 12 panel renderers populate _PanelSpec.spec & produce valid SVG
        # 1. Line (NaN gaps, single-obs, flat-series, regions, dates, CI modes)
        ld_nan = "[{\"x\":1,\"a\":1.0,\"b\":1.5,\"lo\":0.5,\"hi\":1.5},{\"x\":2,\"a\":null,\"b\":null,\"lo\":null,\"hi\":null},{\"x\":3,\"a\":2.0,\"b\":null,\"lo\":1.5,\"hi\":2.5}]"
        ls_nan = M._series_json(["A", "Single"], [M._PLOT_SERIES[1], M._PLOT_SERIES[2]]; keys=["a", "b"])
        lb_nan = "[{\"lo_key\":\"lo\",\"hi_key\":\"hi\",\"name\":\"90% CI\",\"color\":\"#1B4F8A\",\"alpha\":0.18}]"
        xt_cal = "[{\"v\":1,\"label\":\"2020Q1\"},{\"v\":3,\"label\":\"2020Q3\"}]"
        sp_line = M._PanelSpec("pl_1", "Gap Line", M._render_line_js(
            "pl_1", ld_nan, ls_nan; bands_json=lb_nan, x_ticks_json=xt_cal,
            regions_json="[{\"x0\":1,\"x1\":2,\"color\":\"#94A3B8\",\"alpha\":0.15}]",
            ref_lines_json="[{\"value\":0,\"axis\":\"y\",\"dash\":\"\"}]",
            xlabel="Date", ylabel="Value"))
        @test sp_line.spec isa M._LinePanelSpec
        p_line = M._make_plot([sp_line]; title="Gap Line")
        svg_line = render_svg(p_line)
        _assert_valid_svg(svg_line)
        @test count("Gap Line", svg_line) == 1
        @test occursin("2020Q1", svg_line) && occursin("2020Q3", svg_line)
        @test occursin("4,2.5", svg_line)
        @test occursin("<circle", svg_line) # single finite observation marker
        _assert_valid_svg(render_svg(p_line; ci_style=:band))
        _assert_valid_svg(render_svg(p_line; ci_style=:dashed))

        ld_flat = "[{\"x\":1,\"a\":2.0},{\"x\":2,\"a\":2.0},{\"x\":3,\"a\":2.0}]"
        p_flat = M._make_plot([M._PanelSpec("pf", "Flat", M._render_line_js("pf", ld_flat,
            M._series_json(["A"], [M._PLOT_SERIES[1]]; keys=["a"])))]; title="Flat")
        _assert_valid_svg(render_svg(p_flat))

        # 2. Area
        p_area = M._make_plot([M._PanelSpec("pa", "FEVD", M._render_area_js(
            "pa", "[{\"x\":0,\"s1\":0.6,\"s2\":0.4},{\"x\":1,\"s1\":0.5,\"s2\":0.5}]",
            M._series_json(["S1", "S2"], M._PLOT_SERIES[1:2]; keys=["s1", "s2"]);
            integer_x=true, xlabel="Horizon"))]; title="Area")
        @test p_area.spec.panels[1].spec isa M._AreaPanelSpec
        svg_area = render_svg(p_area)
        _assert_valid_svg(svg_area)
        @test occursin("0%", svg_area) && occursin("100%", svg_area)

        # 3. Bar (vertical grouped, horizontal stacked diverging, logscale)
        p_bh = M._make_plot([M._PanelSpec("pbh", "Signed", M._render_bar_js(
            "pbh", "[{\"x\":\"Shock A\",\"s1\":-0.4,\"s2\":0.7},{\"x\":\"Shock B\",\"s1\":0.3,\"s2\":-0.2}]",
            M._series_json(["S1", "S2"], M._PLOT_SERIES[1:2]; keys=["s1", "s2"]);
            mode="stacked", orientation="h", xlabel="Share"))]; title="Signed Bars")
        @test p_bh.spec.panels[1].spec isa M._BarPanelSpec
        _assert_valid_svg(render_svg(p_bh))

        p_blog = M._make_plot([M._PanelSpec("pbl", "Log Bar", M._render_bar_js(
            "pbl", "[{\"x\":\"1\",\"v\":0.01},{\"x\":\"2\",\"v\":10.0}]",
            M._series_json(["Val"], [M._PLOT_SERIES[1]]; keys=["v"]);
            mode="grouped", orientation="v", logscale=true, xlabel="Comp"))]; title="Log Bars")
        _assert_valid_svg(render_svg(p_blog))

        # 4. VBar
        p_vb = M._make_plot([M._PanelSpec("pvb", "ACF", M._render_vbar_js(
            "pvb", "[{\"x\":1,\"y\":0.6},{\"x\":2,\"y\":-0.3}]";
            ref_lines_json="[{\"value\":0.2,\"color\":\"#C0262D\",\"dash\":\"5,4\"}]",
            integer_x=true, xlabel="Lag"))]; title="ACF"
        )
        @test p_vb.spec.panels[1].spec isa M._VBarPanelSpec
        svg_vb = render_svg(p_vb)
        _assert_valid_svg(svg_vb)
        @test occursin(">1<", svg_vb) && occursin(">2<", svg_vb)

        # 5. Fan
        p_fan = M._make_plot([M._PanelSpec("pfn", "Fan", M._render_fan_js(
            "pfn", "[{\"x\":0,\"q1\":-1.0,\"q2\":1.0,\"med\":0.1},{\"x\":1,\"q1\":-1.5,\"q2\":1.5,\"med\":0.2}]",
            "[{\"lo_key\":\"q1\",\"hi_key\":\"q2\",\"label\":\"90%\",\"alpha\":0.2,\"color\":\"#1B4F8A\"}]";
            integer_x=true, xlabel="Horizon"))]; title="Fan")
        @test p_fan.spec.panels[1].spec isa M._FanPanelSpec
        _assert_valid_svg(render_svg(p_fan))

        # 6. OccBin
        p_ob = M._make_plot([M._PanelSpec("pob", "OccBin", M._render_occbin_panel_js(
            "pob", "[{\"h\":0,\"lin\":0.0,\"pw\":0.1,\"bind\":1},{\"h\":1,\"lin\":0.2,\"pw\":0.3,\"bind\":1},{\"h\":2,\"lin\":0.1,\"pw\":0.1,\"bind\":0},{\"h\":3,\"lin\":0.0,\"pw\":0.05,\"bind\":1}]";
            xlabel="Horizon", ylabel="Rate"))]; title="OccBin")
        @test p_ob.spec.panels[1].spec isa M._OccBinPanelSpec
        svg_ob = render_svg(p_ob)
        _assert_valid_svg(svg_ob)
        @test occursin("Linear", svg_ob) && occursin("Piecewise", svg_ob) && occursin("Binding", svg_ob)

        # 7. Scatter (2500-point subsample note + 1:1 unit-circle aspect)
        big_pts = "[" * join(["{\"x\":$(round(cos(i * 0.01), digits=3)),\"y\":$(round(sin(i * 0.01), digits=3)),\"group\":\"G\"}" for i in 1:2500], ",") * "]"
        p_sc_big = M._make_plot([M._PanelSpec("psb", "Big Scatter", M._render_scatter_js(
            "psb", big_pts, M._series_json(["G"], [M._PLOT_SERIES[1]])))]; title="Big Scatter")
        @test p_sc_big.spec.panels[1].spec isa M._ScatterPanelSpec
        svg_sc_big = render_svg(p_sc_big)
        _assert_valid_svg(svg_sc_big)
        @test occursin("showing 2000 of 2500 points", svg_sc_big)

        p_sc_eq = M._make_plot([M._PanelSpec("pseq", "Roots", M._render_scatter_js(
            "pseq", "[{\"x\":0.5,\"y\":0.2,\"group\":\"G\"}]",
            M._series_json(["G"], [M._PLOT_SERIES[1]]);
            ref_shapes_json="[{\"type\":\"circle\",\"cx\":0,\"cy\":0,\"r\":1,\"color\":\"#999\",\"dash\":\"4,3\"}]",
            aspect=:equal, xlabel="Real", ylabel="Imaginary"))]; title="Roots")
        svg_eq = render_svg(p_sc_eq)
        _assert_valid_svg(svg_eq)
        m_ell = match(r"<ellipse[^>]*rx=\"([0-9.]+)\"[^>]*ry=\"([0-9.]+)\"", svg_eq)
        @test m_ell !== nothing
        @test abs(parse(Float64, m_ell.captures[1]) - parse(Float64, m_ell.captures[2])) < 0.05

        # 8. Heatmap (unique linearGradient IDs, ★ best_cell, missing swatch)
        hm1 = M._PanelSpec("hm_a", "H1", M._render_heatmap_js(
            "hm_a", "[{\"x\":\"c1\",\"y\":\"r1\",\"v\":1.0},{\"x\":\"c2\",\"y\":\"r1\",\"v\":null}]",
            "[\"r1\"]", "[\"c1\",\"c2\"]"; scale=:sequential, best_cell_json="{\"x\":\"c1\",\"y\":\"r1\"}"))
        hm2 = M._PanelSpec("hm_b", "H2", M._render_heatmap_js(
            "hm_b", "[{\"x\":\"c1\",\"y\":\"r1\",\"v\":-0.5},{\"x\":\"c2\",\"y\":\"r1\",\"v\":0.5}]",
            "[\"r1\"]", "[\"c1\",\"c2\"]"; scale=:diverging))
        @test hm1.spec isa M._HeatmapPanelSpec
        p_hm2 = M._make_plot([hm1, hm2]; ncols=2, title="Heatmaps")
        svg_hm2 = render_svg(p_hm2)
        _assert_valid_svg(svg_hm2)
        gids = [m.captures[1] for m in eachmatch(r"<linearGradient id=\"([^\"]+)\"", svg_hm2)]
        @test length(gids) == 2 && length(unique(gids)) == 2
        @test occursin("★", svg_hm2)
        @test occursin("missing", svg_hm2)
        svg_hmbatch = render_svg([M._make_plot([hm1]; title="A"), M._make_plot([hm1]; title="B")])
        bgids = [m.captures[1] for m in eachmatch(r"<linearGradient id=\"([^\"]+)\"", svg_hmbatch)]
        @test length(bgids) == 2 && length(unique(bgids)) == 2

        # 9. Histogram
        p_hist = M._make_plot([M._PanelSpec("ph", "Hist", M._render_histogram_js(
            "ph", "[{\"x0\":0,\"x1\":1,\"y\":0.4},{\"x0\":1,\"x1\":2,\"y\":0.6}]",
            M._series_json(["Hist", "Density"], [M._PLOT_SERIES[1], M._PLOT_ALERT]);
            density_json="[{\"x\":0.5,\"d\":0.35},{\"x\":1.5,\"d\":0.55}]"))]; title="Hist")
        @test p_hist.spec.panels[1].spec isa M._HistogramPanelSpec
        svg_hist = render_svg(p_hist)
        _assert_valid_svg(svg_hist)
        @test occursin("Density", svg_hist)

        # 10. Box (:v & :h in :default and :dark)
        box_j = "[{\"group\":\"A\",\"whislo\":0.1,\"q1\":0.3,\"med\":0.5,\"q3\":0.7,\"whishi\":0.9,\"mean\":0.52,\"outliers\":[1.1]}]"
        p_bxv = M._make_plot([M._PanelSpec("pbv", "Box V", M._render_box_js("pbv", box_j; orientation=:v))]; title="Box V")
        p_bxh = M._make_plot([M._PanelSpec("pbh2", "Box H", M._render_box_js("pbh2", box_j; orientation=:h))]; title="Box H")
        @test p_bxv.spec.panels[1].spec isa M._BoxPanelSpec
        _assert_valid_svg(render_svg(p_bxv; theme=:default))
        svg_bx_dark = render_svg(p_bxh; theme=:dark)
        _assert_valid_svg(svg_bx_dark)
        @test occursin("#0f1419", svg_bx_dark)

        # 11. Whisker (hollow marker at ref == 1)
        p_wh = M._make_plot([M._PanelSpec("pwh", "Event", M._render_whisker_js(
            "pwh", "[{\"x\":-1,\"y\":0.0,\"lo\":null,\"hi\":null,\"ref\":1},{\"x\":0,\"y\":0.3,\"lo\":0.1,\"hi\":0.5,\"ref\":0}]";
            ref_lines_json="[{\"value\":0,\"axis\":\"y\"},{\"value\":-0.5,\"axis\":\"x\",\"color\":\"#C0262D\"}]"))];
            profile=:cross_section, title="Event Study")
        @test p_wh.spec.panels[1].spec isa M._WhiskerPanelSpec
        svg_wh = render_svg(p_wh)
        _assert_valid_svg(svg_wh)
        @test occursin("fill=\"#FFFFFF\" stroke=", svg_wh)

        # 12. Coef (linear & logx)
        p_cf = M._make_plot([M._PanelSpec("pcf", "Coef", M._render_coef_plot_js(
            "pcf", "[{\"name\":\"x1\",\"effect\":1.4,\"ci_lo\":1.1,\"ci_hi\":1.8}]";
            logx=true, ref_value=1, xlabel="Odds Ratio"))];
            profile=:cross_section, title="Forest")
        @test p_cf.spec.panels[1].spec isa M._CoefPanelSpec
        _assert_valid_svg(render_svg(p_cf))

        # Composer: multi-panel IRF & residual diagnostics, batching, overrides
        Y_sv = randn(rng, 80, 2)
        vd_sv = estimate_var(Y_sv, 2)
        irf_sv = irf(vd_sv, 6)
        p_irf_sv = plot_result(irf_sv; ncols=2)
        svg_irf = render_svg(p_irf_sv)
        _assert_valid_svg(svg_irf)
        @test count("<linearGradient", svg_irf) == 0

        svg_diag = render_svg(plot_result(vd_sv; view=:diagnostics))
        _assert_valid_svg(svg_diag)

        svg_batch = render_svg([p_line, p_fan]; width=800, theme=:default, frame=:open)
        _assert_valid_svg(svg_batch)
        _assert_valid_svg(render_svg((p_line, p_fan); height=700))

        @test startswith(repr(MIME("image/svg+xml"), p_line), "<?xml version=\"1.0\"")
        @test_throws ArgumentError render_svg(PlotOutput("<div>raw</div>"))
        @test_throws ArgumentError render_svg(PlotOutput[])
        @test_throws ArgumentError render_svg(p_line; theme=:bogus)

        # Rasterizer (#959): PNG (resvg_jll + pHYs DPI) & PDF (svg2pdf_jll), MIME & save_plot
        for test_dpi in (150, 300)
            png_bytes = test_dpi == 300 ? render_png(p_irf_sv) : render_png(p_irf_sv; dpi=test_dpi)
            @test length(png_bytes) > 64
            @test png_bytes[1:8] == UInt8[0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]

            svg_w, svg_h = _parse_svg_dims(render_svg(p_irf_sv))
            ihdr_w = Int(M._read_be_u32(png_bytes, 17))
            ihdr_h = Int(M._read_be_u32(png_bytes, 21))
            @test abs(ihdr_w - round(Int, svg_w * test_dpi / 96)) <= 1
            @test abs(ihdr_h - round(Int, svg_h * test_dpi / 96)) <= 1

            # Verify pHYs chunk immediately after IHDR (byte 34..54)
            @test Int(M._read_be_u32(png_bytes, 34)) == 9
            @test String(png_bytes[38:41]) == "pHYs"
            expected_ppm = round(UInt32, Float64(test_dpi) / 0.0254)
            @test M._read_be_u32(png_bytes, 42) == expected_ppm
            @test M._read_be_u32(png_bytes, 46) == expected_ppm
            @test png_bytes[50] == 0x01
            @test M._read_be_u32(png_bytes, 51) == M._png_crc32(png_bytes[38:50])
        end
        @test_throws ArgumentError render_png(p_line; dpi=5)
        @test_throws ArgumentError render_png(p_line; dpi=3000)

        pdf_bytes = render_pdf(p_irf_sv)
        @test length(pdf_bytes) > 200
        @test startswith(String(pdf_bytes[1:min(16, length(pdf_bytes))]), "%PDF-1.")

        mktempdir() do d
            f_svg = joinpath(d, "out.svg")
            f_png = joinpath(d, "out.png")
            f_pdf = joinpath(d, "out.pdf")
            plot_result(irf_sv; save_path=f_svg)
            plot_result(irf_sv; save_path=f_png)
            plot_result(irf_sv; save_path=f_pdf)
            @test startswith(read(f_svg, String), "<?xml version=\"1.0\"")
            @test read(f_png)[1:8] == UInt8[0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]
            @test startswith(String(read(f_pdf)[1:8]), "%PDF-1.")

            f_bsvg = joinpath(d, "batch.svg")
            f_bpng = joinpath(d, "batch.png")
            f_bpdf = joinpath(d, "batch.pdf")
            save_plot([p_line, p_fan], f_bsvg)
            save_plot((p_line, p_fan), f_bpng; dpi=120)
            save_plot((p_line, p_fan), f_bpdf)
            @test startswith(read(f_bsvg, String), "<?xml version=\"1.0\"")
            @test read(f_bpng)[1:8] == UInt8[0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]
            @test startswith(String(read(f_bpdf)[1:8]), "%PDF-1.")

            err = try
                save_plot(p_line, joinpath(d, "fig.bmp"))
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            msg = sprint(showerror, err)
            @test occursin(".bmp", msg) && occursin(".html", msg) &&
                  occursin(".svg", msg) && occursin(".png", msg) && occursin(".pdf", msg)
        end

        io_png = IOBuffer()
        show(io_png, MIME("image/png"), p_line)
        @test take!(io_png)[1:8] == UInt8[0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]
        io_pdf = IOBuffer()
        show(io_pdf, MIME("application/pdf"), p_line)
        @test startswith(String(take!(io_pdf)[1:8]), "%PDF-1.")
    end
end
