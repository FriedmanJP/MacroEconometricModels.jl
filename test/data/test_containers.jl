# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using DataFrames
using Dates
using MacroEconometricModels
using Random
using Statistics
using Tables
using Test

const _MEM_C = MacroEconometricModels

@testset "Data Containers: Construction, Accessors, Mutators & Display" begin

    # =========================================================================
    # 1. TimeSeriesData Construction
    # =========================================================================
    @testset "TimeSeriesData Construction" begin
        @testset "Matrix constructor" begin
            rng = Xoshiro(42)
            mat = randn(rng, 100, 3)
            d = TimeSeriesData(mat)
            @test nobs(d) == 100
            @test nvars(d) == 3
            @test varnames(d) == ["x1", "x2", "x3"]
            @test frequency(d) == Other
            @test d.tcode == [1, 1, 1]
            @test d.time_index == collect(1:100)
            @test size(d) == (100, 3)
            @test length(d) == 300
        end

        @testset "Matrix with kwargs" begin
            rng = Xoshiro(43)
            mat = randn(rng, 50, 2)
            d = TimeSeriesData(mat; varnames=["GDP", "CPI"],
                               frequency=Quarterly, tcode=[5, 5],
                               time_index=collect(1980:2029))
            @test varnames(d) == ["GDP", "CPI"]
            @test frequency(d) == Quarterly
            @test d.tcode == [5, 5]
            @test time_index(d) == collect(1980:2029)
        end

        @testset "Vector constructor" begin
            rng = Xoshiro(44)
            v = randn(rng, 200)
            d = TimeSeriesData(v; varname="GDP", frequency=Monthly)
            @test nobs(d) == 200
            @test nvars(d) == 1
            @test varnames(d) == ["GDP"]
            @test frequency(d) == Monthly
            @test size(d) == (200, 1)
        end

        @testset "Non-float conversion" begin
            mat_int = [1 2; 3 4; 5 6]
            d = TimeSeriesData(mat_int)
            @test eltype(d.data) == Float64
            @test d.data[1, 1] == 1.0

            d_ones = TimeSeriesData(ones(Int, 10, 2))
            @test eltype(d_ones.data) == Float64

            v_int = [1, 2, 3, 4, 5]
            d2 = TimeSeriesData(v_int)
            @test eltype(d2.data) == Float64

            d3 = TimeSeriesData(collect(1:20))
            @test eltype(d3.data) == Float64
        end

        @testset "DataFrame constructor & Tables round-trip" begin
            rng = Xoshiro(45)
            df = DataFrame(a=randn(rng, 50), b=randn(rng, 50), c=["x" for _ in 1:50])
            d = TimeSeriesData(df; frequency=Yearly)
            @test nobs(d) == 50
            @test nvars(d) == 2  # only numeric columns
            @test varnames(d) == ["a", "b"]
            @test frequency(d) == Yearly

            df_miss = DataFrame(x=[1.0, missing, 3.0], y=[missing, 5.0, 6.0])
            d_miss = TimeSeriesData(df_miss)
            @test isnan(d_miss.data[2, 1])  # missing -> NaN
            @test isnan(d_miss.data[1, 2])
            @test d_miss.data[2, 2] == 5.0

            # DataFrame auto-detection of Date & DateTime columns + Tables round-trip
            dts = collect(Date(2020, 1, 1):Month(3):Date(2021, 10, 1))
            mat = randn(rng, length(dts), 2)
            df_in = DataFrame(qdate=dts, GDP=mat[:, 1], CPI=mat[:, 2])
            ts_df = TimeSeriesData(df_in)
            @test dates(ts_df) == dts
            @test dates(ts_df) isa Vector{Date}
            @test nvars(ts_df) == 2
            df_rt = DataFrame(ts_df)
            ts_rt = TimeSeriesData(df_rt)
            @test dates(ts_rt) == dts
            @test ts_rt.data == ts_df.data
            @test varnames(ts_rt) == varnames(ts_df)

            # Wave 5B J5: Bool columns are excluded from numeric auto-detection
            df_bool = DataFrame(x=randn(rng, 10), flag=trues(10),
                                mflag=Union{Missing,Bool}[true, missing, false, true, false,
                                                          true, false, true, false, true])
            ts_b = TimeSeriesData(df_bool)
            @test varnames(ts_b) == ["x"] && nvars(ts_b) == 1
            cs_b = CrossSectionData(df_bool)
            @test varnames(cs_b) == ["x"] && nvars(cs_b) == 1
            @test_throws DataValidationError TimeSeriesData(DataFrame(flag=[true, false, true]))
            @test_throws DataValidationError CrossSectionData(DataFrame(flag=[true, false, true]))
        end

        @testset "Construction validation" begin
            rng = Xoshiro(46)
            @test_throws ArgumentError TimeSeriesData(randn(rng, 5, 2); varnames=["a"])
            @test_throws ArgumentError TimeSeriesData(randn(rng, 5, 2); tcode=[1])
            @test_throws ArgumentError TimeSeriesData(randn(rng, 5, 2); tcode=[1, 8])
            @test_throws ArgumentError TimeSeriesData(randn(rng, 5, 2); time_index=[1, 2])
            @test_throws DataValidationError TimeSeriesData(Matrix{Float64}(undef, 0, 3))
        end

        @testset "Float32 support & all frequencies" begin
            rng = Xoshiro(47)
            mat32 = randn(rng, Float32, 50, 2)
            d32 = TimeSeriesData(mat32)
            @test eltype(d32.data) == Float32

            for freq in (Daily, Monthly, Quarterly, Yearly, Mixed, Other)
                d = TimeSeriesData(randn(rng, 10, 1); frequency=freq)
                @test frequency(d) == freq
            end
        end
    end

    # =========================================================================
    # 2. PanelData Construction
    # =========================================================================
    @testset "PanelData Construction" begin
        @testset "xtset balanced & unbalanced" begin
            rng = Xoshiro(51)
            df = DataFrame(id=repeat(1:3; inner=50), t=repeat(1:50, 3),
                           x=randn(rng, 150), y=randn(rng, 150))
            pd = xtset(df, :id, :t)
            @test nobs(pd) == 150
            @test nvars(pd) == 2
            @test ngroups(pd) == 3
            @test isbalanced(pd)
            @test groups(pd) == ["1", "2", "3"]
            @test size(pd) == (150, 2)
            @test length(pd) == 300

            df_unbal = DataFrame(id=[1, 1, 1, 2, 2], t=[1, 2, 3, 1, 2],
                                 x=randn(rng, 5))
            pd_u = xtset(df_unbal, :id, :t)
            @test nobs(pd_u) == 5
            @test ngroups(pd_u) == 2
            @test !isbalanced(pd_u)

            df_f = DataFrame(id=repeat(1:2; inner=4), t=repeat(1:4, 2), x=randn(rng, 8))
            pd_f = xtset(df_f, :id, :t; frequency=Quarterly)
            @test frequency(pd_f) == Quarterly

            # MV5-H10: isbalanced MUST verify exact aligned time-period sets, not row counts
            df_disj = DataFrame(id=[1, 1, 1, 2, 2, 2], t=[1990, 1991, 1992, 2000, 2001, 2002],
                                x=randn(rng, 6))
            pd_disj = xtset(df_disj, :id, :t)
            @test !isbalanced(pd_disj) && !pd_disj.balanced && !panel_summary(pd_disj).balanced

            df_gap_mis = DataFrame(id=[1, 1, 1, 2, 2, 2], t=[1, 2, 4, 1, 3, 4], x=randn(rng, 6))
            @test !isbalanced(xtset(df_gap_mis, :id, :t))

            df_aligned_gap = DataFrame(id=[1, 1, 1, 2, 2, 2],
                                       t=[1990, 1995, 2000, 1990, 1995, 2000], x=randn(rng, 6))
            @test isbalanced(xtset(df_aligned_gap, :id, :t))
        end

        @testset "balance_panel & balance_series (MV5-H10, MED-08) & panel ops (LOW-08)" begin
            rng = Xoshiro(54)

            # 1. Unbalanced panel with overlapping periods -> intersects common periods so isbalanced == true
            df_unb = DataFrame(id=[1, 1, 1, 1, 1, 2, 2, 2], t=[1, 2, 3, 4, 5, 1, 2, 3],
                               x=randn(rng, 8), y=randn(rng, 8))
            pd_unb = xtset(df_unb, :id, :t)
            @test !isbalanced(pd_unb)
            pd_unb_b = balance_panel(pd_unb; r=1, p=1)
            @test isbalanced(pd_unb_b) && pd_unb_b.balanced
            @test ngroups(pd_unb_b) == 2 && nobs(pd_unb_b) == 6
            @test group_data(pd_unb_b, 1).time_index == [1, 2, 3]
            @test group_data(pd_unb_b, 2).time_index == [1, 2, 3]
            @test all(isfinite, pd_unb_b.data)

            # 2. Unbalanced panel with both NaN and Inf inside overlapping span
            df_inf = DataFrame(
                id=vcat(fill(1, 12), fill(2, 13)),
                t=vcat(collect(1:12), collect(3:15)),
                x=randn(rng, 25),
                y=randn(rng, 25),
            )
            df_inf.x[5] = NaN; df_inf.y[16] = Inf
            pd_inf_b = balance_panel(xtset(df_inf, :id, :t); r=1, p=1)
            @test isbalanced(pd_inf_b) && nobs(pd_inf_b) == 20 && all(isfinite, pd_inf_b.data)

            # 3. 3-group panel with one disjoint entity -> drops disjoint entity with warning
            df_3disj = DataFrame(
                id=vcat(fill(1, 5), fill(2, 5), fill(3, 3)),
                t=vcat(2000:2004, 2000:2004, 1990:1992),
                x=randn(rng, 13), y=randn(rng, 13),
            )
            pd_3b = @test_logs (:warn, r"disjoint") balance_panel(xtset(df_3disj, :id, :t); r=1, p=1)
            @test isbalanced(pd_3b) && ngroups(pd_3b) == 2 && groups(pd_3b) == ["1", "2"]
            @test group_data(pd_3b, 1).time_index == collect(2000:2004)

            # 4. Completely disjoint 2-group panel -> throws DataValidationError
            df_2disj = DataFrame(id=[1, 1, 1, 2, 2, 2], t=[1990, 1991, 1992, 2000, 2001, 2002],
                                 x=randn(rng, 6), y=randn(rng, 6))
            @test_throws DataValidationError balance_panel(xtset(df_2disj, :id, :t); r=1, p=1)
            @test_throws ArgumentError balance_panel(pd_unb; method=:bogus)

            # 5. balance_series handles Inf cleanly (MED-08)
            X_inf = randn(rng, 40, 3); X_inf[10, 1] = Inf; X_inf[25, 2] = -Inf
            ts_inf_b = balance_series(TimeSeriesData(X_inf); r=1, p=1)
            @test all(isfinite, ts_inf_b.data)

            # 6. panel_diff on Inf yields NaN and add_panel_lag copies metadata cleanly (LOW-08)
            df_ops = DataFrame(id=repeat(1:2; inner=5), t=repeat(1:5, 2),
                               x=[1.0, Inf, 3.0, 4.0, 5.0, 1.0, 2.0, 3.0, 4.0, 5.0])
            pd_ops = xtset(df_ops, :id, :t; vardesc=Dict("x" => "orig"))
            dx = panel_diff(pd_ops, :x)
            @test isnan(dx[2]) && isnan(dx[3]) && dx[4] ≈ 1.0
            pd_lagged = add_panel_lag(pd_ops, :x, 1)
            set_vardesc!(pd_lagged, "x", "mutated")
            @test vardesc(pd_ops, "x") == "orig"
        end

        @testset "xtset validation" begin
            df = DataFrame(id=[1, 1], t=[1, 1], x=[1.0, 2.0])
            @test_throws DataValidationError xtset(df, :id, :t)  # duplicate pair
            @test_throws ArgumentError xtset(df, :nonexistent, :t)
            @test_throws ArgumentError xtset(df, :id, :nonexistent)

            df_str = DataFrame(id=[1, 2], t=[1, 2], name=["a", "b"])
            @test_throws DataValidationError xtset(df_str, :id, :t)
        end

        @testset "xtset with cohort (#587, #598)" begin
            rng = Xoshiro(52)
            df = DataFrame(
                id = repeat(1:6; inner=10),
                t = repeat(1:10, 6),
                y = randn(rng, 60),
                cohort = repeat([1, 1, 2, 2, 0, 0]; inner=10),
            )
            pd = xtset(df, :id, :t; cohort=:cohort)
            @test pd.cohort_id !== nothing
            @test length(pd.cohort_id) == 60
            @test length(unique(pd.cohort_id)) == 3
            # #587: cohort values stored verbatim (NOT ranks). Never-treated stays 0.
            @test Set(unique(pd.cohort_id)) == Set([0, 1, 2])
            @test pd.cohort_id[1] == 1          # first unit treated at t=1
            @test pd.cohort_id[end] == 0        # last unit never-treated
            # cohort column should be excluded from data
            @test nvars(pd) == 1
            @test varnames(pd) == ["y"]
            # Without cohort kwarg -> nothing
            pd2 = xtset(df, :id, :t)
            @test pd2.cohort_id === nothing
            @test nvars(pd2) == 2
            # Invalid cohort column
            @test_throws ArgumentError xtset(df, :id, :t; cohort=:nonexistent)
            # panel_summary shows cohort info
            buf = IOBuffer()
            panel_summary(buf, pd)
            summary_str = String(take!(buf))
            @test occursin("Cohorts: 3", summary_str)

            # Calendar-year cohorts preserved against calendar time_id (#587)
            df_yr = DataFrame(
                id = repeat(1:4; inner=5),
                year = repeat(2003:2007, 4),
                y = randn(rng, 20),
                first_treat = repeat([0, 2004, 2007, 0]; inner=5),
            )
            pd_yr = xtset(df_yr, :id, :year; cohort=:first_treat)
            @test Set(unique(pd_yr.cohort_id)) == Set([0, 2004, 2007])
            @test pd_yr.time_id[1] == 2003

            # Out-of-window adoption year kept verbatim with warning (#587)
            df_out = DataFrame(id=[1, 1], year=[2003, 2004], y=[1.0, 2.0],
                               first_treat=[1999, 1999])
            pd_out = @test_logs (:warn, r"do not match any period") xtset(
                df_out, :id, :year; cohort=:first_treat)
            @test Set(unique(pd_out.cohort_id)) == Set([1999])

            # Negative adoption periods are real event-time cohorts (#587)
            df_evt = DataFrame(id=repeat(1:3; inner=5), t=repeat(-2:2, 3), y=randn(rng, 15),
                               coh=repeat([0, -1, 1]; inner=5))
            pd_evt = _MEM_C._suppress_warnings() do
                xtset(df_evt, :id, :t; cohort=:coh)
            end
            @test Set(unique(pd_evt.cohort_id)) == Set([0, -1, 1])

            # Period 0 + never-treated sentinel ambiguity warning (#598)
            df_amb = DataFrame(id=repeat(1:4; inner=5), t=repeat(-2:2, 4), y=randn(rng, 20),
                               coh=repeat([0, 0, 1, 1]; inner=5))
            pd_amb = @test_logs (:warn, r"never-treated sentinel") match_mode = :any xtset(
                df_amb, :id, :t; cohort=:coh)
            @test Set(unique(pd_amb.cohort_id)) == Set([0, 1])

            # No period 0 in the sample -> no ambiguity, no warning
            df_ok = DataFrame(id=repeat(1:4; inner=5), t=repeat(1:5, 4), y=randn(rng, 20),
                              coh=repeat([0, 0, 2, 2]; inner=5))
            @test_logs xtset(df_ok, :id, :t; cohort=:coh)
        end

        @testset "group_data & panel_summary & PanelData(df, group, time)" begin
            rng = Xoshiro(53)
            df = DataFrame(id=repeat(1:3; inner=20), t=repeat(1:20, 3),
                           x=randn(rng, 60), y=randn(rng, 60))
            pd = xtset(df, :id, :t)
            g1 = group_data(pd, 1)
            @test g1 isa TimeSeriesData
            @test nobs(g1) == 20
            @test nvars(g1) == 2

            g2 = group_data(pd, "2")
            @test nobs(g2) == 20

            @test_throws ArgumentError group_data(pd, 0)
            @test_throws ArgumentError group_data(pd, 4)
            @test_throws ArgumentError group_data(pd, "nonexistent")

            df2 = DataFrame(id=repeat(1:2; inner=30), t=repeat(1:30, 2),
                            x=randn(rng, 60), y=randn(rng, 60))
            pd2 = PanelData(df2, :id, :t)
            @test pd2 isa PanelData
            ps = panel_summary(pd2)
            @test ps isa PanelSummary
            @test ps.n_groups == 2 && ps.T_obs == 60 && ps.balanced
            io = IOBuffer()
            ps2 = panel_summary(io, pd2)
            @test ps2 isa PanelSummary
            s = String(take!(io))
            @test occursin("2 groups", s)
            @test occursin("60 total", s)
            @test occursin("balanced", s)
        end
    end

    # =========================================================================
    # 3. CrossSectionData Construction
    # =========================================================================
    @testset "CrossSectionData Construction" begin
        rng = Xoshiro(61)
        mat = randn(rng, 50, 3)
        d = CrossSectionData(mat; varnames=["income", "age", "edu"])
        @test nobs(d) == 50
        @test nvars(d) == 3
        @test varnames(d) == ["income", "age", "edu"]
        @test obs_id(d) == collect(1:50)
        @test size(d) == (50, 3)
        @test length(d) == 150

        # Non-float conversion
        d_int = CrossSectionData([1 2; 3 4])
        @test eltype(d_int.data) == Float64
        d_ones = CrossSectionData(ones(Int, 5, 3))
        @test eltype(d_ones.data) == Float64

        # DataFrame constructor (ignores string columns)
        df = DataFrame(x=randn(rng, 10), y=randn(rng, 10), s=["a" for _ in 1:10])
        d_df = CrossSectionData(df)
        @test nobs(d_df) == 10
        @test nvars(d_df) == 2

        # Validation
        @test_throws ArgumentError CrossSectionData(randn(rng, 5, 2); varnames=["a"])
        @test_throws ArgumentError CrossSectionData(randn(rng, 5, 2); obs_id=[1])
    end

    # =========================================================================
    # 4. Accessors, Mutators & Matrix/Vector Conversion
    # =========================================================================
    @testset "Accessors, rename_vars!, setters & Matrix/Vector" begin
        rng = Xoshiro(71)

        # Matrix/Vector/size/length across all 3 container types
        ts = TimeSeriesData(randn(rng, 10, 3); varnames=["a", "b", "c"],
                            frequency=Quarterly, desc="test")
        @test nobs(ts) == 10
        @test nvars(ts) == 3
        @test varnames(ts) == ["a", "b", "c"]
        @test frequency(ts) == Quarterly
        @test time_index(ts) == collect(1:10)
        @test desc(ts) == "test"
        @test vardesc(ts) isa Dict
        @test size(ts) == (10, 3)
        @test length(ts) == 30
        @test Matrix(ts) === ts.data
        @test_throws ArgumentError Vector(ts)  # multi-var

        ts1 = TimeSeriesData(randn(rng, 10))
        @test Vector(ts1) == ts1.data[:, 1]

        df_pd = DataFrame(id=repeat(1:2; inner=5), t=repeat(1:5, 2),
                          x=randn(rng, 10), y=randn(rng, 10))
        pd = xtset(df_pd, :id, :t; frequency=Monthly)
        @test nobs(pd) == 10
        @test nvars(pd) == 2
        @test frequency(pd) == Monthly
        @test size(pd) == (10, 2)
        @test length(pd) == 20
        @test Matrix(pd) === pd.data

        cs = CrossSectionData(randn(rng, 4, 2); varnames=["c1", "c2"])
        @test nobs(cs) == 4
        @test nvars(cs) == 2
        @test size(cs) == (4, 2)
        @test length(cs) == 8
        @test Matrix(cs) === cs.data

        # rename_vars! across TimeSeriesData, PanelData, CrossSectionData
        ts_r = TimeSeriesData(randn(rng, 20, 2); varnames=["old1", "old2"],
                              vardesc=Dict("old1" => "desc1"))
        rename_vars!(ts_r, "old1" => "new1")
        @test varnames(ts_r) == ["new1", "old2"]
        @test haskey(ts_r.vardesc, "new1")
        @test !haskey(ts_r.vardesc, "old1")
        rename_vars!(ts_r, ["A", "B"])
        @test varnames(ts_r) == ["A", "B"]
        @test_throws ArgumentError rename_vars!(ts_r, "nonexistent" => "z")
        @test_throws ArgumentError rename_vars!(ts_r, ["one"])

        rename_vars!(pd, "x" => "X_new")
        @test varnames(pd) == ["X_new", "y"]
        rename_vars!(pd, ["W", "Z"])
        @test varnames(pd) == ["W", "Z"]
        @test_throws ArgumentError rename_vars!(pd, "nonexist" => "x")

        cs_r = CrossSectionData(randn(rng, 5, 2); varnames=["c1", "c2"],
                                vardesc=Dict("c1" => "desc"))
        rename_vars!(cs_r, "c1" => "C1")
        @test varnames(cs_r) == ["C1", "c2"]
        @test haskey(cs_r.vardesc, "C1")
        rename_vars!(cs_r, ["P", "Q"])
        @test varnames(cs_r) == ["P", "Q"]
        @test_throws ArgumentError rename_vars!(cs_r, "nonexist" => "x")

        # Setters: set_time_index!, set_dates!, set_desc!, set_vardesc!, set_obs_id!
        ts_s = TimeSeriesData(randn(rng, 10, 2); varnames=["a", "b"])
        set_time_index!(ts_s, collect(101:110))
        @test time_index(ts_s) == collect(101:110)
        @test_throws ArgumentError set_time_index!(ts_s, [1, 2])

        set_dates!(ts_s, ["d$i" for i in 1:10])
        @test dates(ts_s) == ["d$i" for i in 1:10]
        set_dates!(ts_s, ["e$i" for i in 1:10])
        @test dates(ts_s)[1] == "e1"
        @test_throws ArgumentError set_dates!(ts_s, ["a"])

        ts_s = set_desc!(ts_s, "test description")
        @test desc(ts_s) == "test description"
        ts_s = with_desc(ts_s, "updated description")
        @test desc(ts_s) == "updated description"

        set_vardesc!(ts_s, "a", "variable a")
        @test vardesc(ts_s, "a") == "variable a"
        @test_throws ArgumentError set_vardesc!(ts_s, "nonexist", "x")
        set_vardesc!(ts_s, Dict("a" => "A desc", "b" => "B desc"))
        @test vardesc(ts_s, "b") == "B desc"
        @test_throws ArgumentError set_vardesc!(ts_s, Dict("fake" => "x"))
        @test_throws ArgumentError vardesc(ts_s, "nonexistent_key")

        cs_s = CrossSectionData(randn(rng, 5, 2))
        set_obs_id!(cs_s, [10, 20, 30, 40, 50])
        @test obs_id(cs_s) == [10, 20, 30, 40, 50]
        @test_throws ArgumentError set_obs_id!(cs_s, [1])
    end

    # =========================================================================
    # 5. Display
    # =========================================================================
    @testset "Display" begin
        rng = Xoshiro(81)

        d = TimeSeriesData(randn(rng, 100, 3); varnames=["GDP", "CPI", "FFR"],
                           frequency=Quarterly, desc="My data")
        s = sprint(show, d)
        @test occursin("TimeSeriesData", s)
        @test occursin("100 obs", s)
        @test occursin("3 vars", s)
        @test occursin("Quarterly", s)
        @test occursin("GDP", s)
        @test occursin("My data", s)
        @test occursin("TimeSeriesData", sprint(show, MIME("text/plain"), d))

        # No desc line when empty
        d_nodesc = TimeSeriesData(randn(rng, 50, 2); varnames=["GDP", "CPI"])
        @test !occursin("\n", sprint(show, d_nodesc))

        # Many vars omits inline varname list
        d_many = TimeSeriesData(randn(rng, 10, 15))
        s_many = sprint(show, d_many)
        @test occursin("15 vars", s_many)
        @test !occursin("x1", s_many)

        # PanelData show & MIME
        df = DataFrame(id=repeat(1:3; inner=5), t=repeat(1:5, 3), x=randn(rng, 15))
        pd = xtset(df, :id, :t)
        s_pd = sprint(show, pd)
        @test occursin("PanelData", s_pd)
        @test occursin("3 groups", s_pd)
        @test occursin("balanced", s_pd)
        @test !isempty(sprint(show, MIME("text/plain"), pd))

        # CrossSectionData show & MIME
        cs = CrossSectionData(randn(rng, 50, 2); varnames=["a", "b"], desc="CS data")
        s_cs = sprint(show, cs)
        @test occursin("CrossSectionData", s_cs)
        @test occursin("50 obs", s_cs)
        @test occursin("CS data", s_cs)
        @test !isempty(sprint(show, MIME("text/plain"), cs))
    end
end
