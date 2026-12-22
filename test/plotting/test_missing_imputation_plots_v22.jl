# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using MacroEconometricModels, Test, Random, DataFrames
const M = MacroEconometricModels

isdefined(@__MODULE__, :check_plot) ||
    include(joinpath(@__DIR__, "plot_test_helpers.jl"))

function _assert_v22_svg_valid(p::PlotOutput)
    for th in (:default, :dark)
        svg = render_svg(p; theme=th)
        @test occursin("<svg", svg) && occursin("</svg>", svg)
        @test !occursin("var(--mem-", svg)
        @test !occursin("<script", lowercase(svg))
        @test !occursin(r"\bNaN\b", svg)
        @test count("<svg", svg) == count("</svg>", svg)
    end
end

function _assert_v22_ser_plot_report_eq(obj)
    loaded = mktempdir() do dir
        path = joinpath(dir, "v22.jld2")
        save_model(obj, path)
        load_model(path)
    end
    r1, r2 = with_display_backend(:text) do
        (sprint(io -> report(io, obj)), sprint(io -> report(io, loaded)))
    end
    @test r1 == r2
    p1, p2 = M._with_plot_id_lock() do
        c0 = M._get_plot_counter()
        a = plot_result(obj)
        M._set_plot_counter!(c0)
        b = plot_result(loaded)
        (a, b)
    end
    @test p1.html == p2.html
    @test render_svg(p1) == render_svg(p2)
end

@testset "Wave Batch 2 Missing & Imputation Plots (#1119, #1125)" begin
    rng = Xoshiro(11250)

    # Shared TimeSeriesData with leading, interior, trailing NaNs, and dates
    ts_mat = 20.0 .+ cumsum(0.3 .+ 0.4 .* randn(rng, 40, 3); dims=1)
    ts_mat[1:3, 1] .= NaN          # leading
    ts_mat[14:16, 1] .= NaN        # interior
    ts_mat[10, 2] = NaN            # single interior gap
    ts_mat[37:40, 2] .= NaN        # trailing
    ts_dates = ["$(2010 + fld(i - 1, 4))Q$(mod(i - 1, 4) + 1)" for i in 1:40]
    ts = TimeSeriesData(ts_mat; varnames=["gdp", "cpi", "rate"],
                        frequency=Quarterly, tcode=[5, 2, 1], dates=ts_dates)

    # Complete TimeSeriesData (zero missing)
    ts_full = TimeSeriesData(abs.(randn(rng, 24, 2)) .+ 1.0;
                             varnames=["x", "y"], frequency=Quarterly)

    # Unbalanced PanelData with missing blocks and duplicate period labels across groups
    df_p = DataFrame(
        group=repeat(["Alpha", "Beta", "Gamma"]; inner=12),
        time=repeat(1:12, 3),
        y=randn(rng, 36),
        x=randn(rng, 36),
    )
    df_p.y[1:2] .= NaN             # Alpha leading
    df_p.y[16:17] .= NaN           # Beta interior
    df_p.x[35:36] .= NaN           # Gamma trailing
    pd = xtset(df_p, :group, :time; frequency=Quarterly)

    # CrossSectionData with missing values
    cs_mat = hcat(randn(rng, 45), randn(rng, 45))
    cs_mat[2:5, 1] .= NaN
    cs_mat[20, 2] = NaN
    cs = CrossSectionData(cs_mat; varnames=["wage", "educ"])

    @testset "MissingDiagnostic: TimeSeriesData, PanelData, CrossSectionData & complete data" begin
        md_ts = diagnose_missing(ts)
        p_ts = plot_result(md_ts)
        check_plot(p_ts)
        assert_all_json_valid(p_ts)
        _assert_v22_svg_valid(p_ts)
        @test occursin("Missingness Pattern Matrix", p_ts.html)
        @test occursin("Missing Share by Variable (%)", p_ts.html)
        @test occursin("Observed", p_ts.html)
        @test occursin("Leading", p_ts.html)
        @test occursin("Interior", p_ts.html)
        @test occursin("Trailing", p_ts.html)
        @test !occursin("<linearGradient", render_svg(p_ts))
        @test render_svg(p_ts; theme=:default) != render_svg(p_ts; theme=:dark)
        # Single-variable selection & title override
        p_sub = plot_result(md_ts; vars=["gdp"], title="GDP Missingness Audit")
        check_plot(p_sub)
        assert_all_json_valid(p_sub)
        @test occursin("GDP Missingness Audit", p_sub.html)
        @test !occursin("\"cpi\"", p_sub.html)
        @test_throws ArgumentError plot_result(md_ts; vars=["unknown"])
        @test_throws ArgumentError plot_result(md_ts; max_rows=0)
        @test_throws ArgumentError plot_result(md_ts; max_vars=0)
        @test_throws ArgumentError plot_result(md_ts; vars=String[])

        # Complete dataset: zero missing cells, no grey missing swatch
        md_full = diagnose_missing(ts_full)
        p_full = plot_result(md_full)
        check_plot(p_full)
        assert_all_json_valid(p_full)
        _assert_v22_svg_valid(p_full)
        @test occursin("0.0% missing", p_full.html)
        @test !occursin(">missing<", render_svg(p_full))

        # PanelData includes entity missing-share heatmap without duplicate-label collapse
        md_pd = diagnose_missing(pd)
        p_pd = plot_result(md_pd)
        check_plot(p_pd)
        assert_all_json_valid(p_pd)
        _assert_v22_svg_valid(p_pd)
        @test occursin("Missing Share by Entity (%)", p_pd.html)
        @test occursin("Alpha", p_pd.html)
        @test occursin("Beta", p_pd.html)

        # CrossSectionData
        md_cs = diagnose_missing(cs)
        p_cs = plot_result(md_cs)
        check_plot(p_cs)
        assert_all_json_valid(p_cs)
        _assert_v22_svg_valid(p_cs)
        @test occursin("wage", p_cs.html)

        # Large-N row binning conserves interior gap evidence (C7 note)
        big_mat = randn(rng, 250, 2)
        big_mat[125, 1] = NaN
        md_big = diagnose_missing(TimeSeriesData(big_mat; varnames=["a", "b"]))
        p_big = plot_result(md_big; max_rows=25)
        check_plot(p_big)
        assert_all_json_valid(p_big)
        _assert_v22_svg_valid(p_big)
        @test occursin("binned into 25 contiguous blocks", p_big.html)
        # Value 2.0 (Interior) must survive block-collapsing of row 125
        @test occursin(r"\"v\":2(?:\.0+)?\b", p_big.html)

        # Variable capping emits visible C7 note
        wide_mat = randn(rng, 15, 10)
        wide_mat[4, 9] = NaN
        md_wide = diagnose_missing(TimeSeriesData(wide_mat; varnames=["v$i" for i in 1:10]))
        p_wide = plot_result(md_wide; max_vars=4)
        check_plot(p_wide)
        @test occursin("Showing 4 of 10 variables", p_wide.html)
        @test occursin("\"v9\"", p_wide.html)  # prioritizes variable with missing data

        # Hostile HTML/JS/XML escaping & save_path
        ts_esc = TimeSeriesData(copy(ts_mat[:, 1:2]); varnames=[HOSTILE_NAME, "ok"])
        p_esc = plot_result(diagnose_missing(ts_esc))
        assert_escapes(p_esc)
        assert_all_json_valid(p_esc)
        _assert_v22_svg_valid(p_esc)
        tmp = tempname() * ".html"
        ps = plot_result(md_ts; save_path=tmp)
        @test ps isa PlotOutput
        @test startswith(strip(read(tmp, String)), "<!DOCTYPE html>")
        rm(tmp; force=true)

        # Panel entity-block alignment: Alpha & Beta both leading NaN must NOT be
        # misclassified as Interior in Panel 1 or Panel 2 (#43 defect 1)
        df_pl = DataFrame(
            group=repeat(["Alpha", "Beta"]; inner=6),
            time=repeat(1:6, 2),
            y=[NaN, NaN, 1.0, 2.0, 3.0, 4.0, NaN, NaN, 5.0, 6.0, 7.0, 8.0],
            x=collect(1.0:12.0),
        )
        md_pl = diagnose_missing(xtset(df_pl, :group, :time))
        @test md_pl.n_leading == [4, 0]
        @test md_pl.n_interior == [0, 0]
        p_pl = plot_result(md_pl)
        check_plot(p_pl)
        assert_all_json_valid(p_pl)
        _assert_v22_svg_valid(p_pl)
        data_blocks_pl = [assert_strict_json(lit) for (nm, lit) in extract_json_blocks(p_pl.html) if nm == "data"]
        @test length(data_blocks_pl) == 3
        hm_vals = data_blocks_pl[1]
        @test count(c -> c["y"] == "y" && c["v"] == 1.0, hm_vals) == 4
        @test all(c -> c["v"] != 2.0, hm_vals)  # zero spurious Interior cells
        bar_vals = data_blocks_pl[2]
        y_row = first(filter(r -> r["x"] == "y", bar_vals))
        @test isapprox(y_row["leading"], 100.0 * 4 / 12; atol=1e-10)
        @test isapprox(y_row["interior"], 0.0; atol=1e-10)
        @test isapprox(y_row["trailing"], 0.0; atol=1e-10)

        # RSER-14 JLD2 v2 round-trip plot/report equality
        _assert_v22_ser_plot_report_eq(md_ts)
    end

    @testset "ImputationResult: TimeSeriesData, PanelData & CrossSectionData" begin
        # TimeSeriesData with fill_edges=false retains leading/trailing NaNs -> null
        ir_ts = impute_data(ts; method=:linear, fill_edges=false, return_result=true)
        p_ts = plot_result(ir_ts)
        check_plot(p_ts)
        assert_all_json_valid(p_ts)
        assert_nan_becomes_null(p_ts)
        _assert_v22_svg_valid(p_ts)
        @test occursin("Observed", p_ts.html)
        @test occursin("Imputed", p_ts.html)
        @test occursin("2010Q1", p_ts.html)
        @test occursin("imputed", p_ts.html)
        @test occursin("missing", p_ts.html)
        @test render_svg(p_ts; theme=:default) != render_svg(p_ts; theme=:dark)
        # Single variable with no imputation omits redundant "Imputed" legend series
        p_noimp = plot_result(ir_ts; vars=["rate"])
        check_plot(p_noimp)
        assert_all_json_valid(p_noimp)
        @test series_names(p_noimp.html) == ["Observed"]
        # Reject group= on non-panel containers & invalid selectors
        @test_throws ArgumentError plot_result(ir_ts; group=1)
        @test_throws ArgumentError plot_result(ir_ts; vars=["missing_var"])
        @test_throws ArgumentError plot_result(ir_ts; max_vars=0)
        @test_throws ArgumentError plot_result(ir_ts; vars=String[])

        # PanelData auto-selects entity with most imputed cells and accepts group= by String/Int
        ir_pd = impute_data(pd; method=:linear, fill_edges=true, return_result=true)
        p_pd = plot_result(ir_pd)
        check_plot(p_pd)
        assert_all_json_valid(p_pd)
        _assert_v22_svg_valid(p_pd)
        @test occursin("select with group=", p_pd.html)
        p_pd_s = plot_result(ir_pd; group="Beta", vars=["y"])
        check_plot(p_pd_s)
        assert_all_json_valid(p_pd_s)
        @test occursin("Beta", p_pd_s.html)
        p_pd_i = plot_result(ir_pd; group=1, vars=[1])
        check_plot(p_pd_i)
        @test_throws ArgumentError plot_result(ir_pd; group="NoSuchGroup")
        @test_throws ArgumentError plot_result(ir_pd; group=999)

        # CrossSectionData renders index scatter with Observed & Imputed groups
        ir_cs = impute_data(cs; method=:median, return_result=true)
        p_cs = plot_result(ir_cs)
        check_plot(p_cs)
        assert_all_json_valid(p_cs)
        _assert_v22_svg_valid(p_cs)
        @test occursin("Observed", p_cs.html)
        @test occursin("Imputed", p_cs.html)
        @test occursin("Observation", p_cs.html)
        @test_throws ArgumentError plot_result(ir_cs; group="Alpha")

        # CrossSectionData partial imputation omits remaining NaN from scatter JSON
        # (no spurious y=0 D3 circles) while keeping missing count in title (#43 defect 2)
        cs_part_m = [1.0 10.0; NaN 20.0; 3.0 NaN; 4.0 40.0; 5.0 NaN]
        ir_part = impute_data(CrossSectionData(cs_part_m; varnames=["a", "b"]);
                              method=:mean, vars=["a"], return_result=true)
        p_part = plot_result(ir_part)
        check_plot(p_part)
        assert_all_json_valid(p_part)
        _assert_v22_svg_valid(p_part)
        @test occursin("b (0 imputed, 2 missing)", p_part.html)
        part_data_blocks = [assert_strict_json(lit) for (nm, lit) in extract_json_blocks(p_part.html) if nm == "data"]
        @test length(part_data_blocks) == 2
        @test length(part_data_blocks[2]) == 3  # 2 NaN rows omitted from col b
        @test all(r -> r["y"] !== nothing, part_data_blocks[2])
        # All-missing cross-section column renders cleanly with zero NaN domains
        cs_allnan = CrossSectionData(hcat(fill(NaN, 5), collect(1.0:5.0)); varnames=["empty", "ok"])
        ir_allnan = impute_data(cs_allnan; method=:mean, vars=["ok"], return_result=true)
        p_allnan = plot_result(ir_allnan; vars=["empty"])
        check_plot(p_allnan)
        assert_all_json_valid(p_allnan)
        _assert_v22_svg_valid(p_allnan)
        @test occursin("empty (0 imputed, 5 missing)", p_allnan.html)

        # Variable cap note & escaping & save_path
        wide_cs_m = randn(rng, 20, 6)
        wide_cs_m[3, :] .= NaN
        ir_wide = impute_data(CrossSectionData(wide_cs_m; varnames=["c$i" for i in 1:6]);
                              method=:mean, return_result=true)
        p_w = plot_result(ir_wide; max_vars=3)
        check_plot(p_w)
        @test occursin("Showing 3 of 6 variables", p_w.html)

        ts_esc_m = copy(ts_mat[:, 1:2])
        ts_esc_d = TimeSeriesData(ts_esc_m; varnames=[HOSTILE_NAME, "ok"])
        ir_esc = impute_data(ts_esc_d; method=:linear, fill_edges=false, return_result=true)
        p_esc = plot_result(ir_esc)
        assert_escapes(p_esc)
        assert_all_json_valid(p_esc)
        _assert_v22_svg_valid(p_esc)

        tmp = tempname() * ".html"
        ps = plot_result(ir_ts; save_path=tmp)
        @test ps isa PlotOutput
        @test startswith(strip(read(tmp, String)), "<!DOCTYPE html>")
        rm(tmp; force=true)

        # RSER-14 JLD2 v2 round-trip plot/report equality
        _assert_v22_ser_plot_report_eq(ir_ts)
    end

    @testset "TimeSeriesData :growth view after idempotent apply_tcode" begin
        dat = abs.(randn(rng, 40, 2)) .+ 1.0
        dat[5, 1] = -3.0
        dg = TimeSeriesData(dat; varnames=["neg", "pos"], tcode=[5, 5],
                            frequency=Quarterly,
                            dates=["$(2015 + fld(i - 1, 4))Q$(mod(i - 1, 4) + 1)" for i in 1:40])
        p = plot_result(dg; view=:growth)
        check_plot(p)
        assert_all_json_valid(p)
        _assert_v22_svg_valid(p)
        # Fallback column labeled Δ (not reset [level]), surviving column labeled Δlog
        @test occursin("fell back", p.html)
        @test occursin("neg [Δ]", p.html)
        @test occursin("pos [Δlog]", p.html)
        @test !occursin("pos [level]", p.html)
        # Repeated apply_tcode is idempotent (output tcodes reset to 1)
        dg1 = apply_tcode(dg)
        @test dg1.tcode == [1, 1]

        # AbstractVector{Int} tcodes range + duplicate varnames (#43 defect 3)
        p_rng = plot_result(dg; view=:growth, tcodes=1:2)
        check_plot(p_rng)
        assert_all_json_valid(p_rng)
        @test occursin("neg [level]", p_rng.html)
        @test occursin("pos [Δ]", p_rng.html)

        dg_dup = TimeSeriesData(dat; varnames=["dup", "dup"], tcode=[5, 5])
        p_dup = plot_result(dg_dup; view=:growth)
        check_plot(p_dup)
        assert_all_json_valid(p_dup)
        @test occursin("dup [Δ]", p_dup.html)
        @test occursin("dup [Δlog]", p_dup.html)
    end
end
