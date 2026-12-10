# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, Random, Dates, MacroEconometricModels
isdefined(@__MODULE__, :check_plot) || include(joinpath(@__DIR__, "plot_test_helpers.jl"))

const M = MacroEconometricModels

@testset "Plotting PDES-01..05 & PX-02..06 Scene & Static Export" begin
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

        # XML escaping & control-whitespace normalization (#1039)
        escaped = M._esc_xml("a & b < c > \"d\" 'e'\x01\t\n")
        @test escaped == "a &amp; b &lt; c &gt; &quot;d&quot; &#39;e&#39;  "
        @test M._esc_xml("x\r\ny\tz") == "x y z"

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
        @test occursin("const orientation = \"h\";", pm.html)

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
        @test occursin("const orientation = \"h\";", p_nwr.html)
        @test p_nwr.spec.profile === :cross_section

        actual = randn(rng, 50)
        ev = forecast_evaluate(actual, hcat(actual .+ 0.3 .* randn(rng, 50),
                                            actual .+ 0.5 .* randn(rng, 50)))
        p_ev = plot_result(ev)
        check_plot(p_ev); assert_all_json_valid(p_ev)
        @test occursin("const orientation = \"h\";", p_ev.html)

        I3 = [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0]
        cm = CounterfactualMoments{Float64}([:y, :pi, :r], I3, I3,
                                            [1.0, 0.5, 0.25], [0.8, 0.4, 0.2],
                                            I3, I3, nothing, zeros(4, 3, 3),
                                            "Taylor Rule", 4, 0.001, nothing)
        p_cm = plot_result(cm; view=:sd)
        check_plot(p_cm); assert_all_json_valid(p_cm)
        @test occursin("const orientation = \"h\";", p_cm.html)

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
