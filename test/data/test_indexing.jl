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
using Test

@testset "Data Container Indexing & Date/Time-Label Preservation" begin

    # =========================================================================
    # 1. Column & Date-String Indexing
    # =========================================================================
    @testset "Column indexing & errors" begin
        rng = Xoshiro(123)
        mat = randn(rng, 100, 3)
        d = TimeSeriesData(mat; varnames=["GDP", "CPI", "FFR"])

        gdp = d[:, "GDP"]
        @test gdp isa Vector
        @test length(gdp) == 100
        @test gdp ≈ mat[:, 1]
        @test d[:, 2] ≈ mat[:, 2]

        sub = d[:, ["GDP", "FFR"]]
        @test sub isa TimeSeriesData
        @test nvars(sub) == 2
        @test varnames(sub) == ["GDP", "FFR"]
        @test sub.data[:, 1] ≈ mat[:, 1]
        @test sub.data[:, 2] ≈ mat[:, 3]

        @test_throws ArgumentError d[:, "NONEXISTENT"]
        @test_throws ArgumentError d[:, ["GDP", "NONEXISTENT"]]
        @test_throws BoundsError d[:, 0]
        @test_throws BoundsError d[:, 4]

        cs = CrossSectionData(randn(rng, 10, 2); varnames=["a", "b"])
        @test cs[:, "a"] == cs.data[:, 1]
        @test_throws ArgumentError cs[:, "nope"]
    end

    @testset "TimeSeriesData Date Strings (Issue #19)" begin
        rng = Xoshiro(190)
        data = randn(rng, 5, 2)
        date_strings = ["2020-01", "2020-02", "2020-03", "2020-04", "2020-05"]
        d = TimeSeriesData(data; varnames=["x", "y"], dates=date_strings)

        @test dates(d) == date_strings
        @test length(dates(d)) == 5

        row = d["2020-03", :]
        @test row isa AbstractVector
        @test row ≈ data[3, :]

        sub = d[["2020-02", "2020-03", "2020-04"], :]
        @test sub isa TimeSeriesData
        @test nobs(sub) == 3
        @test sub.data ≈ data[2:4, :]

        @test_throws ArgumentError d["2025-01", :]
        @test_throws ArgumentError d[["2020-01", "2025-01"], :]

        # No dates set -> error on single and vector date lookup
        d2 = TimeSeriesData(randn(rng, 4, 2); varnames=["x", "y"])
        @test_throws ArgumentError d2["2020Q1", :]
        @test_throws ArgumentError d2[["a"], :]

        new_dates = ["2020Q1", "2020Q2", "2020Q3", "2020Q4"]
        set_dates!(d2, new_dates)
        @test dates(d2) == new_dates
        @test d2["2020Q2", :] == d2.data[2, :]
        @test_throws ArgumentError set_dates!(d2, ["a", "b"])
    end

    # =========================================================================
    # 2. TimeSeriesData Unified 2D Indexing (#877)
    # =========================================================================
    @testset "TimeSeriesData 2D Indexing (#877)" begin
        rng = Xoshiro(877)
        raw_mat = randn(rng, 10, 3)
        date_list = [
            "2020-01", "2020-02", "2020-03", "2020-04", "2020-05",
            "2020-06", "2020-07", "2020-08", "2020-09", "2020-10",
        ]
        d2d = TimeSeriesData(
            raw_mat;
            varnames=["GDP", "CPI", "FFR"],
            frequency=Monthly,
            tcode=[5, 5, 2],
            desc="US Macroeconomic Indicators",
            vardesc=Dict(
                "GDP" => "Real Gross Domestic Product",
                "CPI" => "Consumer Price Index",
            ),
            source_refs=[:FRED, :BEA],
            dates=date_list,
        )
        d_nodates = TimeSeriesData(
            raw_mat;
            varnames=["GDP", "CPI", "FFR"],
            frequency=Monthly,
        )

        # --- Dimension 1: Exact Algebraic & Metadata Invariants ---
        @testset "D1: Metadata Invariants & Mutation Isolation" begin
            sub = d2d[2:4, [3, 1]]
            @test sub isa TimeSeriesData{Float64}
            @test sub.data == raw_mat[2:4, [3, 1]]
            @test sub.varnames == ["FFR", "GDP"]
            @test sub.tcode == [2, 5]
            @test sub.time_index == [2, 3, 4]
            @test sub.T_obs == 3
            @test sub.n_vars == 2
            @test sub.frequency == Monthly
            @test sub.desc == "US Macroeconomic Indicators"
            @test sub.vardesc == Dict("GDP" => "Real Gross Domestic Product")
            @test sub.source_refs == [:FRED, :BEA]
            @test sub.dates == ["2020-02", "2020-03", "2020-04"]

            # Empty dates preservation
            sub_nd = d_nodates[1:5, 1:2]
            @test sub_nd.dates == String[]
            @test isempty(sub_nd.dates)

            # Mutation isolation
            sub.data[1, 1] = 999.0
            @test d2d.data[2, 3] != 999.0
            sub_upd = with_desc(sub, "Mutated description")
            @test desc(sub_upd) == "Mutated description"
            @test desc(d2d) == "US Macroeconomic Indicators"

            # Reverse order
            sub_rev = d2d[5:-1:1, 3:-1:1]
            @test sub_rev.time_index == d2d.time_index[5:-1:1]
            @test sub_rev.varnames == ["FFR", "CPI", "GDP"]
            @test sub_rev.tcode == [2, 5, 5]
            @test sub_rev.dates == d2d.dates[5:-1:1]

            # 1x1 sub-container
            sub_1x1 = d2d[1:1, 1:1]
            @test sub_1x1 isa TimeSeriesData
            @test nobs(sub_1x1) == 1
            @test nvars(sub_1x1) == 1
            @test sub_1x1.varnames == ["GDP"]
            @test sub_1x1.data[1, 1] == raw_mat[1, 1]
        end

        # --- Dimension 2: Property Round-Trip & Downstream Invariants ---
        @testset "D2: Property Round-Trip & Downstream Compatibility" begin
            @test to_matrix(d2d[3:7, 1:2]) == to_matrix(d2d)[3:7, 1:2]

            dgp_res = dgp_var(Xoshiro(999); T=200)
            ts_var = TimeSeriesData(
                dgp_res.Y;
                varnames=["y1", "y2", "y3"],
                frequency=Quarterly,
            )
            ts_sliced = ts_var[1:150, [:y1, :y2]]
            m = estimate_var(ts_sliced, 1)
            @test m.varnames == ["y1", "y2"]
            @test m.p == 1

            @test apply_tcode(d2d[:, 1:2]).data == apply_tcode(d2d).data[:, 1:2]

            mask = d2d[:, :GDP] .> 0.0
            sub_mask = d2d[mask, :]
            @test sub_mask.data == d2d.data[findall(mask), :]
            @test sub_mask.dates == d2d.dates[findall(mask)]
        end

        # --- Dimension 3: Type Stability & Return Signatures (@inferred) ---
        @testset "D3: Type Stability (@inferred)" begin
            mat32 = randn(rng, Float32, 10, 3)
            d32 = TimeSeriesData(mat32; varnames=["GDP", "CPI", "FFR"])

            r1 = @inferred d2d[1:5, 1:2]
            @test r1 isa TimeSeriesData{Float64}
            r2 = @inferred d32[1:5, 1:2]
            @test r2 isa TimeSeriesData{Float32}
            r3 = @inferred d2d[1:5, 1]
            @test r3 isa Vector{Float64}
            r4 = @inferred d2d[1:5, "GDP"]
            @test r4 isa Vector{Float64}
            r5 = @inferred d2d[1:5, :GDP]
            @test r5 isa Vector{Float64}
            r6 = @inferred d2d[1, 1:2]
            @test r6 isa Vector{Float64}
            r7 = @inferred d2d["2020-01", 1:2]
            @test r7 isa Vector{Float64}
            r8 = @inferred d2d[1, 1]
            @test r8 isa Float64
            r9 = @inferred axes(d2d)
            @test r9 == (Base.OneTo(10), Base.OneTo(3))
            r10 = @inferred lastindex(d2d, 1)
            @test r10 == 10
        end

        # --- Dimension 4: Concrete @test_throws Error Paths ---
        @testset "D4: Bounds and Argument Error Paths" begin
            @test_throws BoundsError d2d[0, :]
            @test_throws BoundsError d2d[-1, 1]
            @test_throws BoundsError d2d[d2d.T_obs + 1, :]
            @test_throws BoundsError d2d[0:5, :]
            @test_throws BoundsError d2d[1:(d2d.T_obs + 1), :]

            @test_throws BoundsError d2d[:, 0]
            @test_throws BoundsError d2d[1, 0]
            @test_throws BoundsError d2d[:, d2d.n_vars + 1]
            @test_throws BoundsError d2d[:, 0:2]
            @test_throws BoundsError d2d[:, 1:(d2d.n_vars + 1)]

            @test_throws ArgumentError d2d[:, "FOO"]
            @test_throws ArgumentError d2d[1:5, "FOO"]
            @test_throws ArgumentError d2d[:, :FOO]
            @test_throws ArgumentError d2d[1:5, :FOO]
            @test_throws ArgumentError d2d[:, ["GDP", "FOO"]]
            @test_throws ArgumentError d2d[:, [:GDP, :FOO]]

            @test_throws ArgumentError d2d["1900Q1", :]
            @test_throws ArgumentError d2d["1900Q1", 1]
            @test_throws ArgumentError d2d[["2020-01", "1900Q1"], :]
            @test_throws ArgumentError d_nodates["2020-01", :]

            @test_throws ArgumentError d2d[Bool[true, false], :]
            @test_throws ArgumentError d2d[:, Bool[true]]

            @test_throws ArgumentError d2d[Int[], :]
            @test_throws ArgumentError d2d[1:0, :]
            @test_throws ArgumentError d2d[falses(d2d.T_obs), :]
            @test_throws ArgumentError d2d[String[], :]
            @test_throws ArgumentError d2d[:, Int[]]
            @test_throws ArgumentError d2d[:, 1:0]
            @test_throws ArgumentError d2d[:, String[]]
            @test_throws ArgumentError d2d[:, Symbol[]]
            @test_throws ArgumentError d2d[:, falses(d2d.n_vars)]

            @test_throws BoundsError axes(d2d, 0)
            @test_throws BoundsError axes(d2d, -1)
            @test_throws BoundsError lastindex(d2d, 0)
            @test_throws BoundsError firstindex(d2d, 0)

            @test_throws ArgumentError d2d[true, 1]
            @test_throws ArgumentError d2d[1, true]
        end

        # --- Dimension 5: Syntax Lowering & Ergonomics ---
        @testset "D5: Syntax Lowering & Ergonomics" begin
            sub_end_r = d2d[end-2:end, :]
            @test nobs(sub_end_r) == 3
            @test sub_end_r.dates == ["2020-08", "2020-09", "2020-10"]

            sub_end_c = d2d[:, end-1:end]
            @test nvars(sub_end_c) == 2
            @test varnames(sub_end_c) == ["CPI", "FFR"]

            @test d2d[end, end] == raw_mat[10, 3]

            sub_sym = d2d[1:4, [:CPI, :FFR]]
            @test varnames(sub_sym) == ["CPI", "FFR"]
            @test sub_sym.data == raw_mat[1:4, [2, 3]]

            sub_bool_sym = d2d[d2d[:, :GDP] .> 0.0, [:GDP, :CPI]]
            @test sub_bool_sym isa TimeSeriesData
            @test varnames(sub_bool_sym) == ["GDP", "CPI"]

            @test d2d["2020-01", :GDP] == raw_mat[1, 1]
            @test d2d["2020-01", "GDP"] == raw_mat[1, 1]

            @test axes(d2d) == (Base.OneTo(10), Base.OneTo(3))
            @test axes(d2d, 1) == Base.OneTo(10)
            @test axes(d2d, 2) == Base.OneTo(3)
            @test axes(d2d, 3) == Base.OneTo(1)
            @test firstindex(d2d) == 1
            @test firstindex(d2d, 1) == 1
            @test firstindex(d2d, 2) == 1
            @test firstindex(d2d, 3) == 1
            @test lastindex(d2d) == 30
            @test lastindex(d2d, 1) == 10
            @test lastindex(d2d, 2) == 3
            @test lastindex(d2d, 3) == 1
            @test size(d2d, 1) == 10
            @test size(d2d, 2) == 3
            @test size(d2d, 3) == 1
        end
    end

    # =========================================================================
    # 3. INFRA-03: Typed Date/DateTime, Panel time_labels & Symmetric 2D Indexing
    # =========================================================================
    @testset "Typed Date / DateTime indexing & with_dates" begin
        rng = Xoshiro(1010)
        dts = collect(Date(2020, 1, 1):Month(3):Date(2021, 10, 1))
        mat = randn(rng, length(dts), 2)
        ts = TimeSeriesData(mat; varnames=["GDP", "CPI"], dates=dts, desc="Quarterly typed")
        @test ts.desc isa String
        @test desc(ts) == "Quarterly typed"
        @test dates(ts) == dts
        @test dates(ts) isa Vector{Date}

        @test ts[Date(2020, 4, 1), :GDP] == mat[2, 1]
        @test ts["2020-04-01", "CPI"] == mat[2, 2]
        sub_dt = ts[[Date(2020, 1, 1), Date(2020, 7, 1)], [:CPI, :GDP]]
        @test sub_dt isa TimeSeriesData{Float64}
        @test dates(sub_dt) == [Date(2020, 1, 1), Date(2020, 7, 1)]
        @test sub_dt.data == mat[[1, 3], [2, 1]]

        # with_dates upgrades Date -> DateTime without mutating original
        dtms = [DateTime(d) for d in dts]
        ts_dtm = with_dates(ts, dtms)
        @test dates(ts_dtm) isa Vector{DateTime}
        @test dates(ts) isa Vector{Date}
        @test ts_dtm[dtms[3], 1] == mat[3, 1]
    end

    @testset "PanelData time_labels preservation" begin
        rng = Xoshiro(1011)
        dts = [Date(2020, 1, 1), Date(2020, 4, 1), Date(2020, 7, 1), Date(2020, 10, 1),
               Date(2021, 1, 1), Date(2021, 4, 1), Date(2021, 7, 1), Date(2021, 10, 1)]
        df = DataFrame(
            firm=repeat(["A", "B"]; inner=length(dts)),
            qdate=repeat(dts, 2),
            x=abs.(randn(rng, 2 * length(dts))) .+ 2.0,
            y=randn(rng, 2 * length(dts)),
        )
        pd = xtset(df, :firm, :qdate; desc="Dated panel")
        @test time_labels(pd) isa Vector{Date}
        @test length(time_labels(pd)) == nobs(pd)
        @test pd.desc isa String

        g1 = group_data(pd, "A")
        @test dates(g1) == dts

        pd_tc = apply_tcode(pd, [5, 1])
        @test time_labels(pd_tc) isa Vector{Date}
        @test length(time_labels(pd_tc)) == nobs(pd_tc)
        @test time_labels(pd_tc)[1] == dts[2]

        pd_hp = apply_filter(pd, :hp)
        @test time_labels(pd_hp) isa Vector{Date}
        @test length(time_labels(pd_hp)) == nobs(pd_hp)

        pd_sub = pd[1:5, [:y, :x]]
        @test pd_sub isa PanelData{Float64}
        @test time_labels(pd_sub) == dts[1:5]
        @test varnames(pd_sub) == ["y", "x"]
        @test ngroups(pd_sub) == 1
    end

    @testset "Symmetric 2D indexing on CrossSectionData and PanelData" begin
        rng = Xoshiro(1012)
        mat = randn(rng, 10, 3)
        cs = CrossSectionData(mat; varnames=["y", "x1", "x2"], desc="CS")
        @test axes(cs) == (Base.OneTo(10), Base.OneTo(3))
        @test firstindex(cs, 1) == 1 && lastindex(cs, 2) == 3
        @test size(cs, 1) == 10 && size(cs, 2) == 3
        @test cs[2, :x1] == mat[2, 2]
        @test cs[2, [:y, :x2]] == mat[2, [1, 3]]
        @test cs[1:4, "x2"] == mat[1:4, 3]
        cs_sub = cs[2:6, [:x2, :y]]
        @test cs_sub isa CrossSectionData{Float64}
        @test cs_sub.data == mat[2:6, [3, 1]]
        @test cs_sub.obs_id == collect(2:6)
        @test_throws BoundsError cs[11, 1]
        @test_throws ArgumentError cs[true, 1]

        df = DataFrame(id=repeat(1:2; inner=5), t=repeat(1:5, 2),
                       a=mat[:, 1], b=mat[:, 2], c=mat[:, 3])
        pd = xtset(df, :id, :t)
        @test axes(pd) == (Base.OneTo(10), Base.OneTo(3))
        @test size(pd, 1) == 10 && size(pd, 2) == 3
        @test pd[3, :b] == pd.data[3, 2]
        @test pd[3, [:a, :c]] == pd.data[3, [1, 3]]
        @test pd[1:5, "a"] == pd.data[1:5, 1]
        pd_sub = pd[6:10, [:c, :a]]
        @test pd_sub isa PanelData{Float64}
        @test ngroups(pd_sub) == 1
        @test groups(pd_sub) == ["2"]
        @test_throws BoundsError pd[0, 1]
        @test_throws ArgumentError pd[1, true]

        # Wave 5B J5: pd[rows, cols] uses _panel_is_balanced (equal counts != aligned periods)
        pd_disj_sub = pd[[1, 2, 8, 9], [:a, :b]]   # group 1 has t=[1,2], group 2 has t=[3,4]
        @test ngroups(pd_disj_sub) == 2 && nobs(pd_disj_sub) == 4
        @test !isbalanced(pd_disj_sub)
    end
end
