# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Wave 1 (#1118) Fortified 5-Layer Anti-Overlap X-Axis Layout Verification Suite:
- Exact SVG `<text>` bounding-box geometric prover (`_assert_no_xtick_overlap`)
  asserting 0.0 px inter-tick overlap and 0.0 px panel-edge overflow across
  `ncols ∈ (1, 2, 3)`
- Layer 1..5 unit contracts (calendar compaction, institutional boundary ticks,
  edge-clamped greedy collision sweep with forecast-origin priority, -35° slanted
  nominal categories with dynamic `bot_m` expansion, universal `_coerce_date_labels`)
- Paired stacked-bar + line tick parity & recession shading on `HistoricalDecomposition`
- `Vector{Date}` acceptance across all previously-narrow `plot_result` dispatches
"""

using Test, Random, Dates, DataFrames
using MacroEconometricModels
const M = MacroEconometricModels

isdefined(@__MODULE__, :check_plot) ||
    include(joinpath(@__DIR__, "plot_test_helpers.jl"))

function _unescape_svg_xml(s::AbstractString)::String
    out = replace(String(s), "&quot;" => "\"")
    out = replace(out, "&apos;" => "'")
    out = replace(out, "&lt;" => "<")
    out = replace(out, "&gt;" => ">")
    out = replace(out, "&amp;" => "&")
    return out
end

"""
    _extract_panel_xtick_groups(svg_str) -> Vector{NamedTuple}

Parse every rendered inner plot `<g transform="translate(lm,tm)">` in `svg_str`,
extracting `(left_m, top_m, w, h, h_ticks, s_ticks)` where `h_ticks` are horizontal
x-axis tick labels and `s_ticks` are `-35°` slanted x-axis tick labels.
"""
function _extract_panel_xtick_groups(svg_str::AbstractString)
    panels = NamedTuple[]
    # Outer panel groups are emitted at `<g transform="translate(px,py)">\n<g transform="translate(lm,tm)">`
    outer_re = r"<g transform=\"translate\(([0-9.+-]+),([0-9.+-]+)\)\">\n<g transform=\"translate\(([0-9.+-]+),([0-9.+-]+)\)\">(.*?)</g>\n</g>"s
    for m in eachmatch(outer_re, svg_str)
        lm = parse(Float64, m.captures[3])
        tm = parse(Float64, m.captures[4])
        body = m.captures[5]

        # Determine plot-box (w, h) from box spine rect or open-frame bottom spine line
        w = NaN
        h = NaN
        m_box = match(r"<rect x=\"0\" y=\"0\" width=\"([0-9.+-]+)\" height=\"([0-9.+-]+)\" fill=\"none\"", body)
        if m_box !== nothing
            w = parse(Float64, m_box.captures[1])
            h = parse(Float64, m_box.captures[2])
        else
            m_open = match(r"<line x1=\"0\" y1=\"([0-9.+-]+)\" x2=\"([0-9.+-]+)\" y2=\"\1\" stroke=", body)
            if m_open !== nothing
                h = parse(Float64, m_open.captures[1])
                w = parse(Float64, m_open.captures[2])
            end
        end
        (isfinite(w) && isfinite(h)) || continue

        h_ticks = NamedTuple{(:tx, :ty, :anchor, :label, :left, :right),Tuple{Float64,Float64,String,String,Float64,Float64}}[]
        h_re = r"<text x=\"([0-9.+-]+)\" y=\"([0-9.+-]+)\" text-anchor=\"(start|middle|end)\" font-family=\"DejaVu Sans\" font-size=\"10\" fill=\"[^\"]+\">([^<]*)</text>"
        for tm_h in eachmatch(h_re, body)
            tx = parse(Float64, tm_h.captures[1])
            ty = parse(Float64, tm_h.captures[2])
            abs(ty - (h + 15.0)) <= 0.75 || continue
            anc = String(tm_h.captures[3])
            lbl = _unescape_svg_xml(tm_h.captures[4])
            lw = M._measure_text_px(lbl, 10.0)
            left = anc == "start" ? tx : (anc == "end" ? tx - lw : tx - 0.5 * lw)
            right = left + lw
            push!(h_ticks, (tx=tx, ty=ty, anchor=anc, label=lbl, left=left, right=right))
        end

        s_ticks = NamedTuple{(:px, :py, :label, :lw),Tuple{Float64,Float64,String,Float64}}[]
        s_re = r"<text transform=\"translate\(([0-9.+-]+),([0-9.+-]+)\) rotate\(-35\)\" text-anchor=\"end\" font-family=\"DejaVu Sans\" font-size=\"10\" fill=\"[^\"]+\">([^<]*)</text>"
        for tm_s in eachmatch(s_re, body)
            px = parse(Float64, tm_s.captures[1])
            py = parse(Float64, tm_s.captures[2])
            abs(py - (h + 11.0)) <= 0.75 || continue
            lbl = _unescape_svg_xml(tm_s.captures[3])
            lw = M._measure_text_px(lbl, 10.0)
            push!(s_ticks, (px=px, py=py, label=lbl, lw=lw))
        end

        push!(panels, (left_m=lm, top_m=tm, w=w, h=h, h_ticks=h_ticks, s_ticks=s_ticks))
    end
    return panels
end

"""
    _check_xtick_geometry(svg_str) -> (ok::Bool, detail::String, n_panels::Int)

Verify zero horizontal bounding-box overlap, zero `[0, w]` panel overflow on
horizontal x-ticks, and zero 2D rotated strip overlap / panel-margin spill on
`-35°` slanted x-ticks across all panels in `svg_str`.
"""
function _check_xtick_geometry(svg_str::AbstractString)
    panels = _extract_panel_xtick_groups(svg_str)
    isempty(panels) && return (false, "no rendered plot panels parsed from SVG", 0)
    for (pi, pnl) in enumerate(panels)
        # Horizontal ticks: [0, w] containment + monotonic non-overlapping bboxes
        for (ti, tk) in enumerate(pnl.h_ticks)
            if tk.left < -0.05 || tk.right > pnl.w + 0.05
                return (false, "panel $pi tick $ti ('$(tk.label)') overflows [0, $(pnl.w)]: [$(tk.left), $(tk.right)]", length(panels))
            end
            if ti > 1
                prev = pnl.h_ticks[ti - 1]
                if prev.right > tk.left + 1e-4
                    return (false, "panel $pi ticks $(ti-1) ('$(prev.label)') & $ti ('$(tk.label)') overlap: $(prev.right) > $(tk.left)", length(panels))
                end
            end
        end
        # Slanted -35° ticks: perpendicular baseline clearance >= 12.5 px (> 10 px font height)
        # and left rotated tail contained within the panel column `[-left_m, w]`.
        for (ti, tk) in enumerate(pnl.s_ticks)
            if tk.px < -0.05 || tk.px > pnl.w + 0.05
                return (false, "panel $pi slanted tick $ti ('$(tk.label)') anchor $(tk.px) outside [0, $(pnl.w)]", length(panels))
            end
            tail_x = tk.px - tk.lw * cosd(35.0)
            if tail_x < -pnl.left_m - 0.5
                return (false, "panel $pi slanted tick $ti ('$(tk.label)') spills past panel left edge: $tail_x < $(-pnl.left_m)", length(panels))
            end
            if ti > 1
                prev = pnl.s_ticks[ti - 1]
                perp_sep = (tk.px - prev.px) * sind(35.0)
                if perp_sep < 11.5
                    return (false, "panel $pi slanted ticks $(ti-1) & $ti overlap perpendicularly: sep=$perp_sep px", length(panels))
                end
            end
        end
    end
    return (true, "ok", length(panels))
end

function _assert_no_xtick_overlap(svg_str::AbstractString)
    ok, msg, n_panels = _check_xtick_geometry(svg_str)
    @test n_panels >= 1
    ok || @info "X-axis overlap/overflow violation" msg
    @test ok
    return panels_summary = n_panels
end

@testset "Wave 1 (#1118) Fortified 5-Layer Anti-Overlap X-Axis Engine" begin
    rng = Xoshiro(111801)

    @testset "0. Geometric bbox prover self-test (catches synthetic overlap & overflow)" begin
        bad_overlap_svg = """
        <svg xmlns="http://www.w3.org/2000/svg" width="400" height="240" viewBox="0 0 400 240">
        <g transform="translate(14,20)">
        <g transform="translate(50,10)">
        <rect x="0" y="0" width="300" height="160" fill="none" stroke="#333" stroke-width="1"/>
        <text x="100" y="175" text-anchor="middle" font-family="DejaVu Sans" font-size="10" fill="#555">1959Q1</text>
        <text x="120" y="175" text-anchor="middle" font-family="DejaVu Sans" font-size="10" fill="#555">1959Q2</text>
        </g>
        </g>
        </svg>
        """
        ok_ov, msg_ov, _ = _check_xtick_geometry(bad_overlap_svg)
        @test !ok_ov && occursin("overlap", msg_ov)

        bad_overflow_svg = """
        <svg xmlns="http://www.w3.org/2000/svg" width="400" height="240" viewBox="0 0 400 240">
        <g transform="translate(14,20)">
        <g transform="translate(50,10)">
        <rect x="0" y="0" width="300" height="160" fill="none" stroke="#333" stroke-width="1"/>
        <text x="0" y="175" text-anchor="middle" font-family="DejaVu Sans" font-size="10" fill="#555">1959Q1</text>
        </g>
        </g>
        </svg>
        """
        ok_of, msg_of, _ = _check_xtick_geometry(bad_overflow_svg)
        @test !ok_of && occursin("overflows", msg_of)
    end

    @testset "1. Layers 1-5 unit primitives (compaction, boundaries, clamping, -35° slant, coercion)" begin
        # Layer 1: parsing & span-aware compaction
        cp_q = M._parse_calendar_point("1959Q1")
        @test cp_q !== nothing && cp_q.year == 1959 && cp_q.quarter == 1 && cp_q.kind === :quarter
        @test M._compact_calendar_label(cp_q, 66.0, :y10, nothing) == "1959"
        @test M._compact_calendar_label(cp_q, 1.25, :q1, nothing) == "1959Q1"

        cp_m = M._parse_calendar_point("2008-01")
        @test cp_m !== nothing && cp_m.year == 2008 && cp_m.month == 1 && cp_m.kind === :month
        @test M._compact_calendar_label(cp_m, 20.0, :y5, nothing) == "2008"
        @test M._compact_calendar_label(cp_m, 1.5, :m2, nothing) == "2008-01"

        cp_d = M._parse_calendar_point("2023-01-02")
        @test cp_d !== nothing && cp_d.kind === :day
        @test M._compact_calendar_label(cp_d, 12.0, :y2, nothing) == "2023"
        @test M._compact_calendar_label(cp_d, 4.0, :m1, nothing) == "2023-01"
        @test M._compact_calendar_label(cp_d, 0.5, :d7, 2023) == "01-02"
        @test M._compact_calendar_label(cp_d, 0.5, :d7, nothing) == "2023-01-02"

        # Layer 2: institutional calendar boundaries on 266 quarters (1959Q1..2025Q2)
        q_lbls = String["$(1959 + fld(k, 4))Q$(mod(k, 4) + 1)" for k in 0:265]
        q_xs = Float64.(1:266)
        cal_wide = M._select_calendar_ticks(q_xs, q_lbls, (v, _) -> (v - 1.0) / 265.0 * 480.0, 480.0)
        @test cal_wide !== nothing
        @test [tk.label for tk in cal_wide] == ["1960", "1970", "1980", "1990", "2000", "2010", "2020"]
        cal_narrow = M._select_calendar_ticks(q_xs, q_lbls, (v, _) -> (v - 1.0) / 265.0 * 240.0, 240.0)
        @test cal_narrow !== nothing
        @test [tk.label for tk in cal_narrow] == ["1960", "1980", "2000", "2020"]

        # Layer 3: edge clamping & forecast-origin priority preservation
        placed_edge = M._place_horizontal_ticks([0.0, 150.0, 300.0], ["1959Q1", "1990Q1", "2025Q2"], 300.0)
        @test length(placed_edge) == 3
        @test placed_edge[1].anchor == "start" && placed_edge[1].left >= 0.0
        @test placed_edge[end].anchor == "end" && placed_edge[end].right <= 300.0
        # Forecast origin priority: neighbor colliding with priority_idx=2 is evicted in favor of origin
        placed_prio = M._place_horizontal_ticks([92.0, 100.0, 180.0], ["2024Q4", "2025Q1", "2026Q1"],
                                                250.0; min_gap=10.0, priority_idx=2)
        @test any(tk -> tk.label == "2025Q1", placed_prio)
        @test !any(tk -> tk.label == "2024Q4", placed_prio)

        # Layer 4: -35° slanted nominal categories vs horizontal numeric categories
        sec_cats = String["Manufacturing Sector $i" for i in 1:15]
        bs_sec = M._BandScale(sec_cats, 0.0, 320.0, 0.15)
        lay_sec = M._svg_band_x_layout(sec_cats, bs_sec, 320.0, 58.0, "Sector")
        @test lay_sec.slanted
        @test lay_sec.extra_bot > 0.0
        num_cats = String[string(i) for i in 1:40]
        bs_num = M._BandScale(num_cats, 0.0, 260.0, 0.15)
        lay_num = M._svg_band_x_layout(num_cats, bs_num, 260.0, 54.0, "Lag")
        @test !lay_num.slanted && lay_num.extra_bot == 0.0

        # Layer 5: universal _coerce_date_labels
        @test M._coerce_date_labels(nothing) === nothing
        @test M._coerce_date_labels(Date[]) === nothing
        @test M._coerce_date_labels([Date(2020, 3, 1), Date(2020, 6, 1)]; frequency=Quarterly) == ["2020Q1", "2020Q2"]
        @test M._coerce_date_labels([DateTime(2021, 1, 15), DateTime(2021, 2, 15)]; frequency=Monthly) == ["2021-01", "2021-02"]
        @test M._coerce_date_labels([1960.0, 1960.25, 1960.5, 1960.75]) == ["1960Q1", "1960Q2", "1960Q3", "1960Q4"]
    end

    @testset "2. FRED-QD VAR(4) & BVAR(2) HistoricalDecomposition: bar/line parity, ncols 1..3 & recession shading" begin
        fqd_raw = load_example(:fred_qd)
        fqd = apply_tcode(fqd_raw[:, ["GDPC1", "CPIAUCSL", "FEDFUNDS"]])
        # Drop any rows with NaN so stationary VAR/BVAR run on full 65+ year quarterly span
        valid_mask = vec(all(isfinite, fqd.data; dims=2))
        idx_v = findall(valid_mask)
        ts_qd = TimeSeriesData(fqd.data[idx_v, :]; varnames=fqd.varnames,
                               frequency=Quarterly, dates=fqd.dates[idx_v])
        @test ts_qd.T_obs >= 240

        vm = estimate_var(ts_qd, 4)
        hd = historical_decomposition(vm, ts_qd.T_obs - 4)
        @test hd.dates !== nothing && length(hd.dates) == hd.T_eff
        @test hd.dates[1] == M._ts_dates(ts_qd)[5]
        @test hd.dates[end] == M._ts_dates(ts_qd)[end]

        for nc in (1, 2, 3)
            p_hd = plot_result(hd; var="GDPC1", ncols=nc,
                               shade=[("2007Q4", "2009Q2"), (Date(2020, 1, 1), Date(2020, 6, 1))])
            check_plot(p_hd)
            svg_hd = render_svg(p_hd)
            _assert_no_xtick_overlap(svg_hd)
            pnls = _extract_panel_xtick_groups(svg_hd)
            @test length(pnls) == 2
            # Paired stacked-bar (panel 1) and line (panel 2) must select identical calendar ticks!
            bar_lbls = [tk.label for tk in pnls[1].h_ticks]
            line_lbls = [tk.label for tk in pnls[2].h_ticks]
            @test !isempty(bar_lbls)
            @test bar_lbls == line_lbls
            # Both stacked-bar and line panels render the 2 recession shading bands (`fill-opacity="0.14"`)
            @test count("fill-opacity=\"0.14\"", svg_hd) >= 4
        end

        # Explicit full-sample Vector{Date} passed to plot_result(hd; dates=ts_qd.dates) tail-slices cleanly
        p_hd_dt = plot_result(hd; var=1, dates=ts_qd.dates, ncols=2)
        check_plot(p_hd_dt)
        _assert_no_xtick_overlap(render_svg(p_hd_dt))

        # BayesianHistoricalDecomposition (:fan & :stacked) across ncols 1..3
        bpost = estimate_bvar(ts_qd, 2; n_draws=25, seed=111802)
        bhd = historical_decomposition(bpost; horizon=ts_qd.T_obs - 2)
        @test bhd.dates == M._ts_dates(ts_qd)[3:end]
        for vw in (:fan, :stacked), nc in (1, 2, 3)
            p_bhd = plot_result(bhd; var="GDPC1", shock=1, view=vw, ncols=nc,
                                shade=[("2007Q4", "2009Q2")])
            check_plot(p_bhd)
            svg_bhd = render_svg(p_bhd)
            _assert_no_xtick_overlap(svg_bhd)
            if vw === :stacked
                @test count("fill-opacity=\"0.14\"", svg_bhd) >= 2
            end
        end
    end

    @testset "3. TimeSeriesData (:fred_md, :nile, short <2y, gapped irregular daily) & PanelData (:pwt 4 views)" begin
        fmd_raw = load_example(:fred_md)
        fmd_sub = fmd_raw[:, fmd_raw.varnames[1:3]]
        vmask_m = vec(all(isfinite, fmd_sub.data; dims=2))
        iv_m = findall(vmask_m)
        ts_md = TimeSeriesData(fmd_sub.data[iv_m, :]; varnames=fmd_sub.varnames,
                               frequency=Monthly, dates=fmd_sub.dates[iv_m])
        for nc in (1, 2, 3)
            p_md = plot_result(ts_md; ncols=nc, shade=[("2007-12", "2009-06")])
            check_plot(p_md)
            _assert_no_xtick_overlap(render_svg(p_md))
        end

        nile = load_example(:nile)
        p_nile = plot_result(nile)
        check_plot(p_nile)
        svg_nile = render_svg(p_nile)
        _assert_no_xtick_overlap(svg_nile)
        @test occursin("1880", svg_nile) || occursin("1900", svg_nile)

        # Short <2y quarterly series preserves YYYYQN labels
        ts_short_q = TimeSeriesData(randn(rng, 6, 2); varnames=["y1", "y2"], frequency=Quarterly,
                                    dates=[Date(2019, 1, 1) + Month(3 * k) for k in 0:5])
        p_sq = plot_result(ts_short_q; ncols=2)
        check_plot(p_sq)
        svg_sq = render_svg(p_sq)
        _assert_no_xtick_overlap(svg_sq)
        @test occursin("2019Q1", p_sq.html) && occursin("2019Q1", svg_sq)

        # Irregular / gapped daily dates (weekend + multi-month gap)
        irr_dates = vcat([Date(2020, 1, 2) + Day(k) for k in 0:40],
                         [Date(2021, 6, 1) + Day(3 * k) for k in 0:45],
                         [Date(2023, 9, 10) + Day(2 * k) for k in 0:40])
        ts_irr = TimeSeriesData(randn(rng, length(irr_dates), 2);
                                varnames=["a", "b"], frequency=Daily, dates=irr_dates)
        for nc in (1, 2, 3)
            p_irr = plot_result(ts_irr; ncols=nc)
            check_plot(p_irr)
            _assert_no_xtick_overlap(render_svg(p_irr))
        end

        # PanelData (:pwt 1950-2019 across :lines, :spaghetti, :groups, :quantiles + Date panel)
        pwt = load_example(:pwt)
        for vw in (:lines, :spaghetti, :groups, :quantiles)
            p_pwt = plot_result(pwt; view=vw, vars=[pwt.varnames[1]], ncols=2)
            check_plot(p_pwt)
            svg_pwt = render_svg(p_pwt)
            _assert_no_xtick_overlap(svg_pwt)
            @test occursin("Date", svg_pwt)
        end
        df_dt = DataFrame(
            grp = repeat(["US", "JP", "DE"], inner=24),
            dt  = repeat([Date(2018, 1, 1) + Month(3 * k) for k in 0:23], 3),
            gdp = randn(rng, 72),
        )
        pd_dt = xtset(df_dt, :grp, :dt; frequency=Quarterly)
        for vw in (:lines, :quantiles)
            p_pddt = plot_result(pd_dt; view=vw, dates=[Date(2018, 1, 1) + Month(3 * k) for k in 0:23])
            check_plot(p_pddt)
            _assert_no_xtick_overlap(render_svg(p_pddt))
        end
    end

    @testset "4. Forecasts with history, Nowcast heatmaps & 15-sector slanted nominal categories" begin
        # Quarterly dated VAR/BVAR/ARIMA/Nowcast forecasts with history (origin x=0 priority)
        T_q = 64
        q_dts = [Date(2009, 1, 1) + Month(3 * k) for k in 0:(T_q - 1)]
        ts_fc = TimeSeriesData(cumsum(0.2 .* randn(rng, T_q, 3); dims=1);
                               varnames=["GDP", "CPI", "FFR"], frequency=Quarterly, dates=q_dts)
        vm_fc = estimate_var(ts_fc, 2)
        vfc = forecast(vm_fc, 8)
        @test forecast_dates(vfc) == ["2025Q1", "2025Q2", "2025Q3", "2025Q4",
                                      "2026Q1", "2026Q2", "2026Q3", "2026Q4"]
        for nc in (1, 2, 3)
            p_vfc = plot_result(vfc; history=ts_fc.data, n_history=28, ncols=nc)
            check_plot(p_vfc)
            _assert_no_xtick_overlap(render_svg(p_vfc))
        end

        bp_fc = estimate_bvar(ts_fc, 2; n_draws=25, seed=111803)
        bfc = forecast(bp_fc, 6)
        p_bfc = plot_result(bfc; history=ts_fc.data, n_history=24, ncols=3)
        check_plot(p_bfc)
        _assert_no_xtick_overlap(render_svg(p_bfc))

        ts_u = TimeSeriesData(ts_fc.data[:, 1]; varname="GDP", frequency=Quarterly, dates=q_dts)
        arm = estimate_arima(ts_u, 1, 1, 0)
        afc = forecast(arm, 6)
        p_afc = plot_result(afc; history=ts_fc.data[:, 1], n_history=24)
        check_plot(p_afc)
        _assert_no_xtick_overlap(render_svg(p_afc))

        # NowcastResult (:overview + 36-month :heatmap) & NowcastForecast
        T_m = 48
        m_dts = [Date(2021, 1, 1) + Month(k) for k in 0:(T_m - 1)]
        X_nc = randn(rng, T_m, 4)
        X_nc[(T_m - 1):T_m, 4] .= NaN
        ts_nc = TimeSeriesData(X_nc; varnames=["IP", "EMP", "RET", "GDP"],
                               frequency=Monthly, dates=m_dts)
        ncm = estimate_nowcast_dfm(ts_nc, 3, 1; r=1, p=1)
        nr = nowcast(ncm)
        for vw in (:overview, :heatmap, :contributions)
            p_nr = plot_result(nr; view=vw, horizon=36, ncols=2)
            check_plot(p_nr)
            _assert_no_xtick_overlap(render_svg(p_nr))
        end
        nfc = forecast(ncm, 6)
        @test forecast_dates(nfc)[1] == "2025-01"
        p_nfc = plot_result(nfc; history=ncm.X_sm, n_history=24, ncols=2)
        check_plot(p_nfc)
        _assert_no_xtick_overlap(render_svg(p_nfc))

        # 15-sector IOData (:wiot + long sector names) triggering Layer 4 -35° slant + bot_m expansion
        wiot = load_example(:wiot)
        for io_obj in (io_multipliers(wiot), io_linkages(wiot), leontief(wiot))
            p_io = plot_result(io_obj)
            check_plot(p_io)
            _assert_no_xtick_overlap(render_svg(p_io))
        end
        long_secs = String["Industrial Sector Category $(lpad(i, 2, '0'))" for i in 1:15]
        Z_io = abs.(randn(rng, 15, 15)) .* 2.0
        f_io = abs.(randn(rng, 15)) .* 20.0 .+ 50.0
        x_io = max.(vec(sum(Z_io; dims=2)) .+ f_io, vec(sum(Z_io; dims=1)) .+ 30.0)
        Y_io = reshape(x_io .- vec(sum(Z_io; dims=2)), 15, 1)
        io15 = IOData(Z_io, Y_io, x_io; sectors=long_secs, year=2020)
        p_io15 = plot_result(leontief(io15))
        check_plot(p_io15)
        svg_io15 = render_svg(p_io15)
        _assert_no_xtick_overlap(svg_io15)
        @test occursin("rotate(-35)", svg_io15)
    end

    @testset "5. Universal Vector{Date} acceptance & stored dates across 25+ model/filter/break plots" begin
        T_d = 90
        dts = [Date(2002, 1, 1) + Month(3 * k) for k in 0:(T_d - 1)]
        Y3 = cumsum(0.25 .* randn(rng, T_d, 3); dims=1)
        y1 = Y3[:, 1]
        r1 = diff(y1)
        dts_r = dts[2:end]
        ts3 = TimeSeriesData(Y3; varnames=["Y", "P", "R"], frequency=Quarterly, dates=dts)
        ts1 = TimeSeriesData(y1; varname="Y", frequency=Quarterly, dates=dts)
        ts_ret = TimeSeriesData(r1; varname="ret", frequency=Quarterly, dates=dts_r)

        # All filters accept Vector{Date} directly AND use stored r.dates automatically
        for fr in (filter_hp(ts1), filter_hamilton(ts1), filter_beveridge_nelson(ts1),
                   filter_baxter_king(ts1), filter_boosted_hp(ts1), filter_bandpass(ts1, 2π / 32, 2π / 6))
            p_stored = plot_result(fr)
            p_explicit = plot_result(fr; dates=dts)
            check_plot(p_stored); check_plot(p_explicit)
            _assert_no_xtick_overlap(render_svg(p_stored))
            _assert_no_xtick_overlap(render_svg(p_explicit))
        end

        # Break & unit-root tests accept Vector{Date} directly
        X_reg = hcat(ones(T_d), collect(1.0:T_d))
        for br in (test_andrews(y1, X_reg), test_bai_perron(y1, X_reg[:, 2:2]),
                   test_za(ts1), test_adf_2break(ts1; trend=:level, max_lags=1),
                   test_gregory_hansen(ts3; max_lags=1),
                   test_factor_break(ts3, 1),
                   test_sadf(ts1; n_sim=15, seed=111804))
            p_b = plot_result(br; dates=dts)
            check_plot(p_b)
            _assert_no_xtick_overlap(render_svg(p_b))
            if br isa BaiPerronResult
                p_bp2 = plot_result(br; view=:breaks, dates=dts)
                check_plot(p_bp2)
                _assert_no_xtick_overlap(render_svg(p_bp2))
            end
        end

        # ARIMA, Nonlinear (SETAR, STAR, MS), Volatility (GARCH, SV, MGARCH), Factor/FAVAR, StateSpace
        ar_m = estimate_arima(ts1, 1, 0, 0)
        thr_m = estimate_setar(ts_ret, 1; d=1)
        star_m = estimate_star(ts_ret, 1; d=1)
        ms_m = estimate_ms_ar(ts_ret, 1; k_regimes=2, max_iter=30)
        gar_m = estimate_garch(ts_ret, 1, 1)
        sv_m = estimate_sv(ts_ret; n_draws=25, burnin=15, seed=111805)
        dcc_m = estimate_dcc(TimeSeriesData(diff(Y3; dims=1); varnames=["r1", "r2", "r3"],
                                            frequency=Quarterly, dates=dts_r))
        fm_m = estimate_factors(ts3, 2)
        dfm_m = estimate_dynamic_factors(ts3, 1, 1)
        gdfm_m = estimate_gdfm(ts3, 1; r=2)
        sdfm_m = estimate_structural_dfm(ts3, 1; r=2, p=1, H=6)
        fav_m = estimate_favar(ts3, [3], 1, 1)
        ssm_m = estimate_local_level(ts1)

        for (mdl, kw) in ((ar_m, (;)),
                          (thr_m, (; view=:regimes)),
                          (star_m, (; view=:weights)),
                          (ms_m, (; view=:probabilities)),
                          (gar_m, (; view=:volatility)),
                          (sv_m, (; view=:volatility)),
                          (dcc_m, (; view=:correlations)),
                          (fm_m, (;)),
                          (dfm_m, (;)),
                          (gdfm_m, (; view=:common)),
                          (sdfm_m, (; view=:factors)),
                          (sdfm_m, (; view=:shocks)),
                          (fav_m, (;)),
                          (ssm_m, (;)))
            p_s = plot_result(mdl; kw...)
            p_d = plot_result(mdl; dates=dts, kw...)
            check_plot(p_s); check_plot(p_d)
            svg_s = render_svg(p_s)
            _assert_no_xtick_overlap(svg_s)
            _assert_no_xtick_overlap(render_svg(p_d))
            @test occursin("Date", svg_s)
        end

        # TVPVARPosterior, MFVARPosterior & GrowthAtRiskResult accept Vector{Date}
        tvp_m = estimate_tvpvar(ts3, 1; n_draws=12, burnin=8, n_train=15, seed=111806)
        p_tvp = plot_result(tvp_m; dates=dts, ncols=3)
        check_plot(p_tvp); _assert_no_xtick_overlap(render_svg(p_tvp))

        gar_r = growth_at_risk(ts3, 1, 1; r=1, seed=111807)
        p_gar = plot_result(gar_r; view=:fan, dates=dts)
        check_plot(p_gar); _assert_no_xtick_overlap(render_svg(p_gar))
    end
end
