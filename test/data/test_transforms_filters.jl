# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using DataFrames
using MacroEconometricModels
using Random
using Statistics
using Test

const _MEM_TF = MacroEconometricModels

@testset "Data Transformations & Filters" begin

    # =========================================================================
    # 1. apply_tcode & inverse_tcode (Codes 1-7)
    # =========================================================================
    @testset "Transformations (apply_tcode & inverse_tcode)" begin
        @testset "Vector apply_tcode codes 1-7 & validation" begin
            y = [100.0, 102.0, 105.0, 103.0, 108.0, 110.0, 115.0, 112.0, 120.0, 125.0]
            @test apply_tcode(y, 1) == y
            d2 = apply_tcode(y, 2)
            @test length(d2) == 9 && d2[1] ≈ 2.0
            @test apply_tcode([1.0, 3.0, 6.0, 10.0], 2) ≈ [2.0, 3.0, 4.0]
            @test length(apply_tcode(y, 3)) == 8
            @test apply_tcode([1.0, 3.0, 6.0, 10.0, 15.0], 3) ≈ [1.0, 1.0, 1.0]
            @test apply_tcode(y, 4) ≈ log.(y)
            @test apply_tcode([1.0, exp(1.0), exp(2.0)], 4) ≈ [0.0, 1.0, 2.0]
            d5 = apply_tcode(y, 5)
            @test length(d5) == 9 && d5[1] ≈ log(102.0) - log(100.0)
            @test apply_tcode([100.0, 110.0, 121.0], 5) ≈ [log(110 / 100), log(121 / 110)]
            @test length(apply_tcode(y, 6)) == 8
            @test length(apply_tcode(exp.([1.0, 2.0, 4.0, 7.0, 11.0]), 6)) == 3
            @test length(apply_tcode(y, 7)) == 8
            @test length(apply_tcode([100.0, 105.0, 112.0, 115.0], 7)) == 2

            # MV5-H07: tcode 7 supports negative / sign-changing values (FRED-MD NONBORRES);
            # only division by zero (x_{t-1} == 0) throws DataValidationError.
            y_neg = [10.0, 5.0, -2.0, -4.0, -3.0]
            t7_neg = apply_tcode(y_neg, 7)
            @test t7_neg ≈ [-0.9, 2.4, -1.25] atol = 1e-12
            @test inverse_tcode(t7_neg, 7; x_prev=y_neg[1:2]) ≈ y_neg[3:end] atol = 1e-12
            # Trailing zero is never in the denominator x[1:end-1] -> valid!
            @test apply_tcode([10.0, 5.0, 2.0, 0.0], 7) ≈ [-0.1, -0.4] atol = 1e-12
            @test_throws DataValidationError apply_tcode([10.0, 0.0, 2.0, 4.0], 7)

            # Scale invariance (tcodes 5, 6, 7) & equivariance (tcodes 1, 2, 3)
            for tc in (5, 6, 7)
                @test apply_tcode(100.0 .* y, tc) ≈ apply_tcode(y, tc) atol = 1e-12
            end
            for tc in (1, 2, 3)
                @test apply_tcode(100.0 .* y, tc) ≈ 100.0 .* apply_tcode(y, tc) atol = 1e-10
            end

            @test_throws ArgumentError apply_tcode(y, 0)
            @test_throws ArgumentError apply_tcode(y, 8)
            @test_throws DataValidationError apply_tcode([-1.0, 2.0, 3.0], 4)
            @test_throws DataValidationError apply_tcode([0.0, 2.0], 5)
            @test_throws DataValidationError apply_tcode([-1.0, 2.0, 3.0], 6)
        end

        @testset "TimeSeriesData apply_tcode (per-var, uniform, convenience, demotion #588)" begin
            rng = Xoshiro(7030)
            d = TimeSeriesData(rand(rng, 50, 3) .+ 1.0; varnames=["a", "b", "c"])
            d2 = apply_tcode(d, [5, 5, 1])
            @test nobs(d2) == 49
            @test nvars(d2) == 3
            @test d2.tcode == [1, 1, 1]
            @test occursin("tcode=5", vardesc(d2, "a"))
            @test occursin("tcode=5", vardesc(d2, "b"))
            @test !haskey(vardesc(d2), "c")
            @test apply_tcode(d2).data == d2.data

            d_u = apply_tcode(TimeSeriesData(rand(rng, 50, 2) .+ 1.0), 5)
            @test nobs(d_u) == 49 && d_u.tcode == [1, 1]

            d_noop = apply_tcode(d)  # default stored tcode = [1, 1, 1]
            @test nobs(d_noop) == nobs(d)

            @test_throws ArgumentError apply_tcode(TimeSeriesData(randn(rng, 50, 2)), [1])

            # Convenience method using stored d.tcode (Issue #14)
            tcodes = [5, 5, 1]
            d_c = TimeSeriesData(rand(rng, 200, 3) .+ 1.0;
                                 varnames=["GDP", "CPI", "FFR"], tcode=tcodes)
            d_c1 = apply_tcode(d_c)
            d_c2 = apply_tcode(d_c, tcodes)
            @test d_c1 isa TimeSeriesData && d_c1.n_vars == 3 && d_c1.T_obs < d_c.T_obs
            @test d_c1.data ≈ d_c2.data
            @test d_c1.varnames == d_c2.varnames

            # Non-positive column demoted from tcode 4 (#588)
            X = hcat(rand(rng, 20) .+ 1.0, rand(rng, 20) .+ 1.0, rand(rng, 20) .+ 1.0)
            X[7, 2] = 0.0   # kills tcode 4 on column 2
            X[3, 3] = -1.5  # and on column 3
            d_dem = TimeSeriesData(X; varnames=["a", "b", "c"], tcode=[1, 4, 4])
            d_dem2 = _MEM_TF._suppress_warnings() do
                apply_tcode(d_dem)
            end
            @test nobs(d_dem2) == 19
            @test d_dem2.tcode == [1, 1, 1]
            @test occursin("tcode=4->2", vardesc(d_dem2, "b"))
            @test occursin("tcode=4->2", vardesc(d_dem2, "c"))
            @test d_dem2.data[:, 1] ≈ X[2:end, 1]
            @test d_dem2.data[:, 2] ≈ diff(X[:, 2])
            @test all(isfinite, d_dem2.data)

            d_dem3 = _MEM_TF._suppress_warnings() do
                apply_tcode(TimeSeriesData(X; tcode=[1, 1, 1]), 4)
            end
            @test nobs(d_dem3) == 19 && d_dem3.tcode == [1, 1, 1]
            @test occursin("tcode=4", vardesc(d_dem3, "x1"))
            @test occursin("tcode=4->2", vardesc(d_dem3, "x2"))
            @test d_dem3.data[:, 1] ≈ log.(X[2:end, 1])
            d_dem4 = _MEM_TF._suppress_warnings() do
                apply_tcode(TimeSeriesData(X[:, 2:3]; tcode=[1, 1]), [4, 1])
            end
            @test nobs(d_dem4) == 19 && d_dem4.tcode == [1, 1]
            @test occursin("tcode=4->2", vardesc(d_dem4, "x1"))

            # MV5-H07 on TimeSeriesData: negative tcode=7 succeeds without demotion;
            # lagged zero demotes to tcode=2; invalid tcode=8 throws ArgumentError.
            ts_neg7 = TimeSeriesData(hcat([10.0, 5.0, -2.0, -4.0, -3.0], [1.0, 2.0, 3.0, 4.0, 5.0]);
                                     varnames=["nb", "x"])
            ts_neg7_out = @test_nowarn apply_tcode(ts_neg7, [7, 1])
            @test ts_neg7_out.tcode == [1, 1]
            @test occursin("tcode=7", vardesc(ts_neg7_out, "nb"))
            @test ts_neg7_out.data[:, 1] ≈ [-0.9, 2.4, -1.25] atol = 1e-12
            ts_zero7 = TimeSeriesData(hcat([10.0, 0.0, 2.0, 4.0, 6.0], [1.0, 2.0, 3.0, 4.0, 5.0]))
            ts_zero7_out = @test_logs (:warn, r"falling back") apply_tcode(ts_zero7, [7, 1])
            @test ts_zero7_out.tcode == [1, 1]
            @test occursin("tcode=7->2", vardesc(ts_zero7_out, "x1"))
            @test_throws ArgumentError apply_tcode(ts_neg7, [8, 1])
        end

        @testset "PanelData apply_tcode (per-var, uniform, MV5-H07 uniform fallback, metadata)" begin
            rng = Xoshiro(7031)
            df = DataFrame(id=repeat(1:3; inner=50), t=repeat(1:50, 3),
                           x=rand(rng, 150) .+ 1.0, y=rand(rng, 150) .+ 1.0)
            pd = xtset(df, :id, :t; desc="Test panel",
                       vardesc=Dict("x" => "X variable", "y" => "Y variable"))
            pd2 = apply_tcode(pd, [5, 5])
            @test pd2 isa PanelData
            @test ngroups(pd2) == 3 && nvars(pd2) == 2
            @test pd2.tcode == [1, 1]
            @test nobs(pd2) == 147 && isbalanced(pd2)
            @test apply_tcode(pd2).data == pd2.data

            pd_u = apply_tcode(pd, 2)
            @test pd_u isa PanelData && nobs(pd_u) == 147

            pd_m = apply_tcode(pd, [5, 1])
            @test nobs(pd_m) == 147 && pd_m.tcode == [1, 1]
            @test desc(pd_m) == "Test panel"
            @test occursin("X variable", vardesc(pd_m, "x")) && occursin("tcode=5", vardesc(pd_m, "x"))
            @test vardesc(pd_m, "y") == "Y variable"
            @test groups(pd_m) == ["1", "2", "3"]

            pd_d2 = apply_tcode(pd, [6, 5])  # max_lost = 2 per group -> 3 * 48 = 144
            @test nobs(pd_d2) == 144

            # MV5-H07: NEVER silently mix log-diff (group 1) and level-diff (group 2)!
            df_mix = DataFrame(id=[1, 1, 1, 1, 2, 2, 2, 2], t=[1, 2, 3, 4, 1, 2, 3, 4],
                               x=[100.0, 110.0, 121.0, 133.1, 100.0, -10.0, 20.0, 30.0])
            pd_mix = xtset(df_mix, :id, :t)
            pd_mix_t = @test_logs (:warn, r"falling back uniformly") apply_tcode(pd_mix, [5])
            @test pd_mix_t.tcode == [1]
            @test occursin("tcode=5->2", vardesc(pd_mix_t, "x"))
            @test isbalanced(pd_mix_t)
            @test group_data(pd_mix_t, 1).data[:, 1] ≈ [10.0, 11.0, 12.1] atol = 1e-12
            @test group_data(pd_mix_t, 2).data[:, 1] ≈ [-110.0, 30.0, 10.0] atol = 1e-12

            # tcode 4 fallback on one group keeps balanced panel balanced (uniform tcode 2)
            pd_mix4 = @test_logs (:warn, r"falling back uniformly") apply_tcode(pd_mix, [4])
            @test pd_mix4.tcode == [1] && isbalanced(pd_mix4) && nobs(pd_mix4) == 6
            @test occursin("tcode=4->2", vardesc(pd_mix4, "x"))

            # tcode 7 on negative/sign-changing PanelData succeeds uniformly with zero warning
            df_p7 = DataFrame(id=[1, 1, 1, 1, 1, 2, 2, 2, 2, 2],
                              t=[1, 2, 3, 4, 5, 1, 2, 3, 4, 5],
                              x=[10.0, 5.0, -2.0, -4.0, -3.0, 20.0, 10.0, -4.0, -8.0, -6.0])
            pd_p7 = @test_nowarn apply_tcode(xtset(df_p7, :id, :t), [7])
            @test pd_p7.tcode == [1] && isbalanced(pd_p7)
            @test occursin("tcode=7", vardesc(pd_p7, "x"))
            @test group_data(pd_p7, 1).data[:, 1] ≈ [-0.9, 2.4, -1.25] atol = 1e-12
            @test group_data(pd_p7, 2).data[:, 1] ≈ [-0.9, 2.4, -1.25] atol = 1e-12

            @test_throws ArgumentError apply_tcode(pd, [1])
            @test_throws ArgumentError apply_tcode(pd, [8, 1])
        end

        @testset "inverse_tcode round-trips (codes 1-7) & error paths" begin
            y = [100.0, 102.0, 105.0, 103.0, 108.0]
            @test inverse_tcode(y, 1) == y
            @test inverse_tcode(apply_tcode(y, 2), 2; x_prev=[y[1]]) ≈ y[2:end]
            @test inverse_tcode(apply_tcode(y, 3), 3; x_prev=y[1:2]) ≈ y[3:end]
            @test inverse_tcode(apply_tcode(y, 4), 4) ≈ y
            @test inverse_tcode(apply_tcode(y, 5), 5; x_prev=[y[1]]) ≈ y[2:end] atol=1e-10
            @test inverse_tcode(apply_tcode(y, 6), 6; x_prev=y[1:2]) ≈ y[3:end] atol=1e-10
            @test inverse_tcode(apply_tcode(y, 7), 7; x_prev=y[1:2]) ≈ y[3:end] atol=1e-10

            @test_throws ArgumentError inverse_tcode(y, 0)
            @test_throws ArgumentError inverse_tcode(y, 8)
            for tc in (2, 3, 5, 6, 7)
                @test_throws ArgumentError inverse_tcode([1.0, 2.0], tc)
            end
            @test_throws ArgumentError inverse_tcode(y, 2; x_prev=Float64[])
            @test_throws ArgumentError inverse_tcode(y, 5; x_prev=Float64[])
            for tc in (3, 6, 7)
                @test_throws ArgumentError inverse_tcode([1.0], tc; x_prev=[1.0])
            end
            # Invalid x_prev domain guards (LOW-07)
            @test_throws DataValidationError inverse_tcode([0.1, 0.2], 5; x_prev=[-1.0])
            @test_throws DataValidationError inverse_tcode([0.1, 0.2], 6; x_prev=[0.0, 2.0])
            @test_throws DataValidationError inverse_tcode([0.1, 0.2], 7; x_prev=[0.0, 2.0])

            # Defect #74 regression: 1-arg container inverse_tcode infers effective codes from vardesc and strips tags
            rng = Xoshiro(7401)
            M_ts = hcat(exp.(cumsum(fill(0.02, 12))), 10.0 .+ cumsum(randn(rng, 12)), 5.0 .+ rand(rng, 12))
            ts_in = TimeSeriesData(M_ts; varnames=["gdp", "cpi", "ffr"], tcode=[5, 2, 1],
                                   vardesc=Dict("gdp" => "Real GDP", "cpi" => "Price index"))
            ts_tr = apply_tcode(ts_in)
            @test ts_tr.tcode == [1, 1, 1]
            ts_rec = inverse_tcode(ts_tr; x_prev=to_matrix(ts_in[1:1, :]))
            @test ts_rec.data ≈ ts_in.data[2:end, :] atol = 1e-11
            @test vardesc(ts_rec, "gdp") == "Real GDP"
            @test vardesc(ts_rec, "cpi") == "Price index"
            @test inverse_tcode(ts_rec).data == ts_rec.data  # tag stripped -> idempotent no-op

            # Demotion [tcode=5->2] round-trip & empty vardesc cleanup on TimeSeriesData
            M_dem = copy(M_ts)
            M_dem[5, 1] = -3.0
            ts_dem_in = TimeSeriesData(M_dem; varnames=["gdp", "cpi", "ffr"], tcode=[5, 2, 1])
            ts_dem_tr = _MEM_TF._suppress_warnings() do
                apply_tcode(ts_dem_in)
            end
            @test occursin("tcode=5->2", vardesc(ts_dem_tr, "gdp"))
            ts_dem_rec = inverse_tcode(ts_dem_tr; x_prev=M_dem[1:1, :])
            @test ts_dem_rec.data ≈ M_dem[2:end, :] atol = 1e-11
            @test isempty(vardesc(ts_dem_rec))

            # PanelData 1-arg inverse_tcode (normal + uniform [tcode=5->2] fallback)
            df_pi = DataFrame(id=repeat(1:2; inner=6), t=repeat(1:6, 2),
                              y=vcat(exp.(cumsum(fill(0.03, 6))), exp.(cumsum(fill(0.05, 6)))),
                              x=collect(1.0:12.0))
            pd_pi = xtset(df_pi, :id, :t; tcode=[5, 2], vardesc=Dict("y" => "Output"))
            pd_pi_tr = apply_tcode(pd_pi)
            xp_pi = Dict("1" => group_data(pd_pi, 1).data[1:1, :],
                         "2" => group_data(pd_pi, 2).data[1:1, :])
            pd_pi_rec = inverse_tcode(pd_pi_tr; x_prev=xp_pi)
            @test group_data(pd_pi_rec, 1).data ≈ group_data(pd_pi, 1).data[2:end, :] atol = 1e-11
            @test group_data(pd_pi_rec, 2).data ≈ group_data(pd_pi, 2).data[2:end, :] atol = 1e-11
            @test vardesc(pd_pi_rec, "y") == "Output"
            @test !haskey(vardesc(pd_pi_rec), "x")

            df_pdem = copy(df_pi)
            df_pdem.y[9] = -2.0
            pd_pdem = xtset(df_pdem, :id, :t; tcode=[5, 1])
            pd_pdem_tr = _MEM_TF._suppress_warnings() do
                apply_tcode(pd_pdem)
            end
            @test occursin("tcode=5->2", vardesc(pd_pdem_tr, "y"))
            xp_pdem = Dict("1" => group_data(pd_pdem, 1).data[1:1, :],
                           "2" => group_data(pd_pdem, 2).data[1:1, :])
            pd_pdem_rec = inverse_tcode(pd_pdem_tr; x_prev=xp_pdem)
            @test group_data(pd_pdem_rec, 1).data ≈ group_data(pd_pdem, 1).data[2:end, :] atol = 1e-11
            @test group_data(pd_pdem_rec, 2).data ≈ group_data(pd_pdem, 2).data[2:end, :] atol = 1e-11
            @test isempty(vardesc(pd_pdem_rec))

            # Double-transform stack unwinds LIFO one tag at a time
            ts_dbl = apply_tcode(apply_tcode(ts_in[:, 1:1], [5]), [2])
            @test occursin("[tcode=5] [tcode=2]", vardesc(ts_dbl, "gdp"))
            ts_dbl_1 = inverse_tcode(ts_dbl; x_prev=reshape([apply_tcode(M_ts[:, 1], 5)[1]], 1, 1))
            @test occursin("[tcode=5]", vardesc(ts_dbl_1, "gdp")) && !occursin("[tcode=2]", vardesc(ts_dbl_1, "gdp"))
            ts_dbl_2 = inverse_tcode(ts_dbl_1; x_prev=M_ts[2:2, 1:1])
            @test ts_dbl_2.data ≈ M_ts[3:end, 1:1] atol = 1e-11
            @test vardesc(ts_dbl_2, "gdp") == "Real GDP"
        end

        @testset "Float32 precision & PanelData effective_tcodes" begin
            rng = Xoshiro(1013)
            v32 = Float32.(abs.(randn(rng, 20)) .+ 2.0f0)
            @test eltype(apply_tcode(v32, 5)) == Float32
            @test eltype(inverse_tcode(apply_tcode(v32, 2), 2; x_prev=v32[1:1])) == Float32

            ts32 = TimeSeriesData(Float32.(abs.(randn(rng, 30, 2)) .+ 2.0f0); varnames=["a", "b"])
            @test eltype(apply_tcode(ts32, [5, 2]).data) == Float32
            @test eltype(apply_filter(ts32, :hp).data) == Float32

            mat32 = Float32.(abs.(randn(rng, 40, 2)) .+ 2.0f0)
            mat32[5, 1] = Float32(-1.0)  # forces fallback 5 -> 2 on col 1
            pd32 = PanelData{Float32}(mat32, ["a", "b"], Quarterly, [5, 1],
                repeat(1:2; inner=20), repeat(1:20, 2), nothing, ["g1", "g2"],
                2, 2, 40, true, "f32", Dict{String,String}(), Symbol[], nothing)
            pd32_tc = _MEM_TF._suppress_warnings() do
                apply_tcode(pd32, [5, 1])
            end
            @test eltype(pd32_tc.data) == Float32
            @test pd32_tc.tcode == [1, 1]
            @test occursin("tcode=5->2", vardesc(pd32_tc, "a"))
            # Verify BOTH groups received uniform tcode 2 (level diffs), not mixed log/level
            @test group_data(pd32_tc, 1).data[:, 1] ≈ diff(mat32[1:20, 1]) atol = 1f-5
            @test group_data(pd32_tc, 2).data[:, 1] ≈ diff(mat32[21:40, 1]) atol = 1f-5
            @test eltype(apply_filter(pd32, :hp).data) == Float32
        end
    end

    # =========================================================================
    # 2. apply_filter & _filter_valid_range
    # =========================================================================
    @testset "apply_filter & _filter_valid_range" begin
        @testset "TimeSeriesData single symbol filters" begin
            rng = Xoshiro(42)
            d = TimeSeriesData(cumsum(randn(rng, 200, 3); dims=1);
                               varnames=["GDP", "CPI", "FFR"])

            d_hp = apply_filter(d, :hp; component=:cycle)
            @test d_hp isa TimeSeriesData
            @test nobs(d_hp) == 200 && nvars(d_hp) == 3
            @test varnames(d_hp) == ["GDP", "CPI", "FFR"]
            @test abs(mean(d_hp.data[:, 1])) < 30.0

            d_trend = apply_filter(d, :hp; component=:trend)
            @test nobs(d_trend) == 200 && nvars(d_trend) == 3

            d_ham = apply_filter(d, :hamilton; component=:cycle)
            @test 150 < nobs(d_ham) < 200 && nvars(d_ham) == 3

            d_bk = apply_filter(d, :baxter_king; component=:cycle)
            @test nobs(d_bk) < 200 && nvars(d_bk) == 3

            d_bhp = apply_filter(d, :boosted_hp; component=:cycle)
            @test nobs(d_bhp) == 200 && nvars(d_bhp) == 3
        end

        @testset "Per-variable specs, pass-through, tuples & vars keyword" begin
            rng = Xoshiro(43)
            d = TimeSeriesData(cumsum(randn(rng, 200, 3); dims=1);
                               varnames=["GDP", "CPI", "FFR"])

            d_all = apply_filter(d, [:hp, :hp, :hp]; component=:cycle)
            @test nobs(d_all) == 200 && nvars(d_all) == 3

            d_pass = apply_filter(d, [:hp, nothing, :hp]; component=:cycle)
            @test d_pass.data[:, 2] ≈ d.data[:, 2]

            d_none = apply_filter(d, [nothing, nothing, nothing])
            @test d_none.data ≈ d.data && nobs(d_none) == 200

            d_tup = apply_filter(d, [(:hp, :trend), (:hp, :cycle), nothing])
            @test nobs(d_tup) == 200 && nvars(d_tup) == 3

            d_mixed = apply_filter(d, [:hp, :hamilton, nothing])
            @test d_mixed isa TimeSeriesData && nvars(d_mixed) == 3

            # vars keyword (String and Int)
            d_vs = apply_filter(d, :hp; vars=["GDP", "CPI"], component=:cycle)
            @test nobs(d_vs) == 200 && d_vs.data[:, 3] ≈ d.data[:, 3]

            d_vi = apply_filter(d, :hp; vars=[1, 3], component=:cycle)
            @test nobs(d_vi) == 200 && d_vi.data[:, 2] ≈ d.data[:, 2]

            @test_throws ArgumentError apply_filter(d, :hp; vars=["nonexistent"])
            @test_throws BoundsError apply_filter(d, :hp; vars=[0])
            @test_throws BoundsError apply_filter(d, :hp; vars=[4])
        end

        @testset "Pre-computed results, common-range trimming, metadata & kwargs" begin
            rng = Xoshiro(44)
            vd = Dict("GDP" => "Real GDP", "CPI" => "Consumer prices")
            d = TimeSeriesData(cumsum(randn(rng, 200, 2); dims=1);
                               varnames=["GDP", "CPI"], frequency=Quarterly,
                               time_index=collect(1:200), desc="Test data",
                               vardesc=vd, source_refs=[:mccracken_ng2016])

            # Pre-computed HP and Hamilton results
            r_hp = filter_hp(d.data[:, 1])
            d_pre1 = apply_filter(d, [r_hp, :hp]; component=:cycle)
            @test nobs(d_pre1) == 200 && nvars(d_pre1) == 2

            r_ham = filter_hamilton(d.data[:, 1])
            d_pre2 = apply_filter(d, [r_ham, nothing])
            @test nobs(d_pre2) < 200

            # Mixed HP + Hamilton / HP + BK common range trimming
            d_mh = apply_filter(d, [:hp, :hamilton]; component=:cycle)
            @test nobs(d_mh) == length(filter_hamilton(d.data[:, 2]).valid_range)

            d_mbk = apply_filter(d, [:hp, :baxter_king]; component=:cycle)
            @test nobs(d_mbk) == length(filter_baxter_king(d.data[:, 2]).valid_range)

            # Metadata propagation & time_index trimming
            d_meta = apply_filter(d, :hp; component=:cycle)
            @test desc(d_meta) == "Test data"
            @test vardesc(d_meta, "GDP") == "Real GDP"
            @test vardesc(d_meta, "CPI") == "Consumer prices"
            @test d_meta.source_refs == [:mccracken_ng2016]
            @test frequency(d_meta) == Quarterly
            @test varnames(d_meta) == ["GDP", "CPI"]

            d_tidx = apply_filter(d, :hamilton; component=:cycle)
            @test d_tidx.time_index[1] > 1
            @test d_tidx.time_index[end] == 200
            @test length(d_tidx.time_index) == nobs(d_tidx)

            # Single variable & kwargs forwarding
            d1 = TimeSeriesData(cumsum(randn(rng, 200)); varname="GDP")
            d1_f = apply_filter(d1, :hp; component=:cycle)
            @test nobs(d1_f) == 200 && nvars(d1_f) == 1

            d_def = apply_filter(d, :hp; component=:cycle)
            d_sm = apply_filter(d, :hp; component=:cycle, lambda=100.0)
            @test !(d_def.data[:, 1] ≈ d_sm.data[:, 1])

            # Error cases
            @test_throws ArgumentError apply_filter(d, :invalid_filter)
            @test_throws ArgumentError apply_filter(d, [:hp])
            @test_throws ArgumentError apply_filter(d, [:hp, :hp]; component=:invalid)
        end

        @testset "PanelData apply_filter" begin
            rng = Xoshiro(45)
            df = DataFrame(id=repeat(1:3; inner=100), t=repeat(1:100, 3),
                           x=cumsum(randn(rng, 300)), y=cumsum(randn(rng, 300)))
            pd = xtset(df, :id, :t; desc="Test panel",
                       vardesc=Dict("x" => "X variable", "y" => "Y variable"))

            pd_hp = apply_filter(pd, :hp; component=:cycle)
            @test pd_hp isa PanelData
            @test ngroups(pd_hp) == 3 && nvars(pd_hp) == 2
            @test nobs(pd_hp) == 300 && isbalanced(pd_hp)
            @test desc(pd_hp) == "Test panel"
            @test vardesc(pd_hp, "x") == "X variable"
            @test groups(pd_hp) == ["1", "2", "3"]

            pd_ham = apply_filter(pd, :hamilton; component=:cycle)
            @test pd_ham isa PanelData && nobs(pd_ham) < 300 && ngroups(pd_ham) == 3

            pd_v = apply_filter(pd, :hp; vars=["x"], component=:cycle)
            @test nvars(pd_v) == 2 && nobs(pd_v) == 300

            pd_pv = apply_filter(pd, [:hp, nothing]; component=:cycle)
            @test nvars(pd_pv) == 2 && nobs(pd_pv) == 300

            # Wave 5B J5: apply_filter preserves unbalanced flag on equal-count disjoint periods
            df_disj = DataFrame(id=vcat(fill(1, 20), fill(2, 20)),
                                t=vcat(collect(1:20), collect(101:120)),
                                x=cumsum(randn(rng, 40)))
            pd_disj = xtset(df_disj, :id, :t)
            @test !isbalanced(pd_disj)
            pd_disj_hp = apply_filter(pd_disj, :hp; component=:cycle)
            @test !isbalanced(pd_disj_hp)
        end

        @testset "_filter_valid_range dispatches" begin
            rng = Xoshiro(7023)
            y = cumsum(randn(rng, 200))

            hp_r = filter_hp(y)
            @test _MEM_TF._filter_valid_range(hp_r) == 1:hp_r.T_obs
            ham_r = filter_hamilton(y)
            @test _MEM_TF._filter_valid_range(ham_r) == ham_r.valid_range
            bn_r = filter_beveridge_nelson(y)
            @test _MEM_TF._filter_valid_range(bn_r) == 1:bn_r.T_obs
            bk_r = filter_baxter_king(y)
            @test _MEM_TF._filter_valid_range(bk_r) == bk_r.valid_range
            bhp_r = filter_boosted_hp(y)
            @test _MEM_TF._filter_valid_range(bhp_r) == 1:bhp_r.T_obs
        end
    end
end
