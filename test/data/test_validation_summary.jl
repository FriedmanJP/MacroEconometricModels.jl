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

const _MEM_VS = MacroEconometricModels

@testset "Data Validation, Summary Statistics & Edge Cases" begin

    # =========================================================================
    # 1. Validation: diagnose, fix, dropna, keeprows, validate_for_model
    # =========================================================================
    @testset "Validation" begin
        @testset "diagnose (clean, NaN, Inf, constant, short, display)" begin
            rng = Xoshiro(501)

            d_clean = TimeSeriesData(randn(rng, 100, 3))
            diag_c = diagnose(d_clean)
            @test diag_c.is_clean
            @test all(==(0), diag_c.n_nan)
            @test all(==(0), diag_c.n_inf)
            @test !any(diag_c.is_constant)
            @test !diag_c.is_short
            @test occursin("clean", sprint(show, diag_c))

            mat_nan = randn(rng, 50, 2)
            mat_nan[5, 1] = NaN; mat_nan[10, 1] = NaN; mat_nan[3, 2] = NaN
            diag_n = diagnose(TimeSeriesData(mat_nan; varnames=["GDP", "CPI"]))
            @test !diag_n.is_clean
            @test diag_n.n_nan == [2, 1]
            @test occursin("issues detected", sprint(show, diag_n))

            mat_inf = randn(rng, 50, 2)
            mat_inf[1, 1] = Inf; mat_inf[2, 2] = -Inf
            diag_i = diagnose(TimeSeriesData(mat_inf))
            @test !diag_i.is_clean
            @test diag_i.n_inf == [1, 1]

            mat_const = hcat(ones(50), randn(rng, 50))
            diag_k = diagnose(TimeSeriesData(mat_const))
            @test !diag_k.is_clean
            @test diag_k.is_constant[1] && !diag_k.is_constant[2]

            diag_s = diagnose(TimeSeriesData(randn(rng, 5, 2)))
            @test !diag_s.is_clean && diag_s.is_short
        end

        @testset "fix (TimeSeriesData, PanelData, CrossSectionData)" begin
            rng = Xoshiro(502)

            mat_lw = [1.0 2.0; NaN 3.0; 4.0 5.0; 6.0 NaN; 7.0 8.0;
                      9.0 10.0; 11.0 12.0; 13.0 14.0; 15.0 16.0; 17.0 18.0;
                      19.0 20.0; 21.0 22.0]
            d_lw = fix(TimeSeriesData(mat_lw); method=:listwise)
            @test nobs(d_lw) == 10 && diagnose(d_lw).is_clean

            mat_ip = [1.0; NaN; 3.0; 4.0; NaN; NaN; 7.0; 8.0; 9.0; 10.0; 11.0; 12.0]
            d_ip = fix(TimeSeriesData(mat_ip); method=:interpolate)
            @test nobs(d_ip) == 12 && !any(isnan, Matrix(d_ip))
            @test d_ip.data[2, 1] ≈ 2.0

            mat_mn = [1.0; NaN; 3.0; 4.0; 5.0; 6.0; 7.0; 8.0; 9.0; 10.0; 11.0; 12.0]
            d_mn = fix(TimeSeriesData(mat_mn); method=:mean)
            @test nobs(d_mn) == 12 && !any(isnan, Matrix(d_mn))
            @test d_mn.data[2, 1] ≈ mean([1.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0])

            mat_inf = [1.0; Inf; 3.0; 4.0; 5.0; 6.0; 7.0; 8.0; 9.0; 10.0; 11.0; 12.0]
            d_inf = fix(TimeSeriesData(mat_inf); method=:listwise)
            @test !any(isinf, Matrix(d_inf))

            _MEM_VS._suppress_warnings() do
                d_c = TimeSeriesData(hcat(ones(20), randn(rng, 20));
                                     varnames=["const_col", "good_col"])
                d_cf = fix(d_c)
                @test nvars(d_cf) == 1 && varnames(d_cf) == ["good_col"]
            end

            @test_throws ArgumentError fix(TimeSeriesData(randn(rng, 20, 1)); method=:invalid)

            # PanelData listwise, interpolate & mean
            x_nan = vcat([1.0, NaN, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], Float64.(11:20))
            df_p = DataFrame(g=repeat(1:2; inner=10), t=repeat(1:10, 2),
                             x=x_nan, y=Float64.(1:20))
            pd = xtset(df_p, :g, :t)
            pd_lw = fix(pd; method=:listwise)
            @test nobs(pd_lw) == 19 && !any(isnan, Matrix(pd_lw)) && !isbalanced(pd_lw)
            pd_ip = fix(pd; method=:interpolate)
            @test nobs(pd_ip) == 20 && !any(isnan, Matrix(pd_ip)) && pd_ip.data[2, 1] ≈ 2.0

            # MV5-H09: All-NaN entity column in fix(::PanelData; method=:mean / :interpolate)
            # must fall back cleanly to global column mean with warning so diagnose().is_clean == true
            df_allnan_g = DataFrame(id=repeat(1:2; inner=10), t=repeat(1:10, 2),
                                    x=vcat(Float64.(1:10), fill(NaN, 10)),
                                    y=Float64.(1:20))
            pd_ang = xtset(df_allnan_g, :id, :t)
            pd_ang_m = @test_logs (:warn, r"entirely missing") match_mode=:any fix(pd_ang; method=:mean)
            @test count(isnan, pd_ang_m.data) == 0 && diagnose(pd_ang_m).is_clean
            @test group_data(pd_ang_m, 2).data[:, 1] ≈ fill(5.5, 10) atol = 1e-12
            pd_ang_i = @test_logs (:warn, r"entirely missing") match_mode=:any fix(pd_ang; method=:interpolate)
            @test count(isnan, pd_ang_i.data) == 0 && diagnose(pd_ang_i).is_clean
            @test group_data(pd_ang_i, 2).data[:, 1] ≈ fill(5.5, 10) atol = 1e-12

            # Time-aware interpolation across calendar gaps (t = [1990, 1991, 1995])
            df_gap = DataFrame(id=[1, 1, 1, 2, 2, 2], t=[1990, 1991, 1995, 1990, 1991, 1995],
                               x=[10.0, NaN, 20.0, 1.0, 2.0, 3.0])
            pd_gap_i = fix(xtset(df_gap, :id, :t); method=:interpolate)
            @test group_data(pd_gap_i, 1).data[2, 1] ≈ 12.0 atol = 1e-12

            # CrossSectionData listwise & mean
            cs_lw = fix(CrossSectionData(mat_lw; obs_id=collect(1:12)); method=:listwise)
            @test nobs(cs_lw) == 10 && !any(isnan, Matrix(cs_lw))
            @test cs_lw.obs_id == [1, 3, 5, 6, 7, 8, 9, 10, 11, 12]

            cs_mn = fix(CrossSectionData(reshape(mat_mn, :, 1)); method=:mean)
            @test nobs(cs_mn) == 12 && !any(isnan, Matrix(cs_mn))
            @test_throws ArgumentError fix(pd; method=:bogus)
            @test_throws ArgumentError fix(CrossSectionData(mat_lw); method=:bogus)
        end

        @testset "dropna & keeprows" begin
            rng = Xoshiro(503)

            mat = [1.0 2.0; NaN 3.0; 4.0 5.0; 6.0 NaN; 7.0 8.0;
                   9.0 10.0; 11.0 12.0; 13.0 14.0; 15.0 16.0; 17.0 18.0;
                   19.0 20.0; 21.0 22.0]
            d = TimeSeriesData(mat; time_index=collect(1:12), dates=["m$i" for i in 1:12])
            d2 = dropna(d)
            @test nobs(d2) == 10 && !any(isnan, Matrix(d2))
            @test d2.time_index == [1, 3, 5, 6, 7, 8, 9, 10, 11, 12]
            @test d2.dates == ["m1", "m3", "m5", "m6", "m7", "m8", "m9", "m10", "m11", "m12"]

            d_vars = dropna(TimeSeriesData([1.0 NaN; 2.0 3.0; NaN 4.0]; varnames=["a", "b"]);
                            vars=["a"])
            @test nobs(d_vars) == 2 && d_vars.data[1, 1] == 1.0 && d_vars.data[2, 1] == 2.0

            df_p = DataFrame(
                g=repeat(1:2; inner=5), t=repeat(1:5, 2),
                x=[1.0, NaN, 3.0, 4.0, 5.0, 6.0, 7.0, NaN, 9.0, 10.0],
                y=Float64.(1:10),
            )
            pd2 = dropna(xtset(df_p, :g, :t))
            @test nobs(pd2) == 8 && !any(isnan, Matrix(pd2)) && pd2.n_groups == 2

            cs2 = dropna(CrossSectionData([1.0 2.0; NaN 3.0; 4.0 5.0; 6.0 NaN; 7.0 8.0];
                                          obs_id=collect(10:10:50)))
            @test nobs(cs2) == 3 && !any(isnan, Matrix(cs2)) && cs2.obs_id == [10, 30, 50]

            d_inf = dropna(TimeSeriesData([1.0; Inf; 3.0; 4.0; 5.0; 6.0; 7.0; 8.0; 9.0; 10.0; 11.0; 12.0]))
            @test nobs(d_inf) == 11 && !any(isinf, Matrix(d_inf))

            # keeprows
            dk = TimeSeriesData(Float64.(reshape(1:20, 10, 2)); time_index=collect(1:10))
            mask = falses(10)
            mask[[1, 3, 5, 7, 9]] .= true
            dk_m = keeprows(dk, mask)
            @test nobs(dk_m) == 5 && dk_m.time_index == [1, 3, 5, 7, 9] && dk_m.data[1, 1] == 1.0
            dk_i = keeprows(dk, [2, 4, 6])
            @test nobs(dk_i) == 3 && dk_i.time_index == [2, 4, 6]

            pd_k = xtset(DataFrame(g=repeat(1:2; inner=5), t=repeat(1:5, 2), x=Float64.(1:10)), :g, :t)
            pd_k2 = keeprows(pd_k, [1, 2, 3, 6, 7, 8])
            @test nobs(pd_k2) == 6 && pd_k2.balanced && isbalanced(pd_k2)

            # MV5-H08: dropna, keeprows, and fix(:listwise) MUST prune empty ghost groups,
            # densely re-index group_id to 1:ngroups, preserve cohorts, and allow apply_tcode!
            df_ghost = DataFrame(
                id=repeat(1:3; inner=5), t=repeat(1:5, 3),
                x=vcat(Float64.(1:5), fill(NaN, 5), Float64.(11:15)),
                y=Float64.(1:15),
                coh=repeat([0, 2, 3]; inner=5),
            )
            pd_ghost = xtset(df_ghost, :id, :t; cohort=:coh)
            pd_dn = dropna(pd_ghost)
            @test ngroups(pd_dn) == 2 && groups(pd_dn) == ["1", "3"]
            @test sort(unique(pd_dn.group_id)) == [1, 2]
            @test isbalanced(pd_dn) && pd_dn.balanced
            @test Set(unique(pd_dn.cohort_id)) == Set([0, 3])
            # Downstream apply_tcode & group_data must NOT crash on ghost groups
            pd_dn_t = apply_tcode(pd_dn, [2, 2])
            @test nobs(pd_dn_t) == 8 && ngroups(pd_dn_t) == 2 && isbalanced(pd_dn_t)

            pd_flw = fix(pd_ghost; method=:listwise)
            @test ngroups(pd_flw) == 2 && groups(pd_flw) == ["1", "3"] && isbalanced(pd_flw)
            @test diagnose(pd_flw).is_clean

            pd_kr = keeprows(pd_ghost, vcat(1:5, 11:15))
            @test ngroups(pd_kr) == 2 && groups(pd_kr) == ["1", "3"] && isbalanced(pd_kr)

            cs_k = CrossSectionData(randn(rng, 10, 2); obs_id=collect(1:10))
            cs_k2 = keeprows(cs_k, [1, 5, 10])
            @test nobs(cs_k2) == 3 && cs_k2.obs_id == [1, 5, 10]
        end

        @testset "validate_for_model (classic & modernized)" begin
            rng = Xoshiro(504)
            d_multi = TimeSeriesData(randn(rng, 100, 3))
            d_uni = TimeSeriesData(randn(rng, 100, 1))
            pd = xtset(DataFrame(id=repeat(1:2; inner=10), t=repeat(1:10, 2),
                                 x=randn(rng, 20)), :id, :t)

            # Multivariate models need n_vars >= 2
            for sym in (:var, :vecm, :bvar, :factors, :favar, :qvar)
                @test validate_for_model(d_multi, sym) === nothing
            end
            @test_throws DataValidationError validate_for_model(d_uni, :var)
            @test_throws DataValidationError validate_for_model(d_uni, :vecm)

            # Univariate models need n_vars == 1
            for sym in (:arima, :arch, :hp_filter, :adf, :sarima, :star)
                @test validate_for_model(d_uni, sym) === nothing
            end
            @test_throws DataValidationError validate_for_model(d_multi, :arima)
            @test_throws DataValidationError validate_for_model(d_multi, :sv)

            # Flexible & panel models
            @test validate_for_model(d_multi, :lp) === nothing
            @test validate_for_model(d_uni, :lp) === nothing
            @test validate_for_model(d_multi, :gmm) === nothing
            @test validate_for_model(pd, :xtreg) === nothing
            @test validate_for_model(pd, :did) === nothing
            @test_throws DataValidationError validate_for_model(d_multi, :xtreg)
            @test_throws DataValidationError validate_for_model(d_uni, :ols)

            @test_throws ArgumentError validate_for_model(d_uni, :unknown_model)
            @test_throws ArgumentError validate_for_model(d_uni, :not_a_real_model)
        end
    end

    # =========================================================================
    # 2. Summary Statistics (describe_data)
    # =========================================================================
    @testset "Summary Statistics (describe_data)" begin
        @testset "population skew/kurtosis convention (T062 C-15)" begin
            x = [2.0, 4, 4, 4, 5, 5, 7, 9]
            s = describe_data(TimeSeriesData(reshape(x, :, 1); varnames=["x"]))
            @test s.skewness[1] ≈ 5.25 / 4^1.5 atol=1e-10
            @test s.kurtosis[1] ≈ 44.5 / 4^2 - 3.0 atol=1e-10
            @test s.std[1] ≈ std(x)
        end

        @testset "TimeSeriesData basic, NaN, display & quantile single-value" begin
            rng = Xoshiro(42)
            d = TimeSeriesData(randn(rng, 200, 3);
                               varnames=["GDP", "CPI", "FFR"], frequency=Quarterly)
            s = describe_data(d)
            @test s isa DataSummary
            @test s.n_vars == 3 && s.T_obs == 200 && s.frequency == Quarterly
            @test all(s.n .== 200)
            @test length(s.mean) == 3 && length(s.std) == 3
            @test all(s.min .<= s.mean) && all(s.mean .<= s.max)
            @test all(s.p25 .<= s.median) && all(s.median .<= s.p75)

            mat = randn(rng, 100, 2)
            mat[1, 1] = NaN; mat[2, 1] = NaN
            sn = describe_data(TimeSeriesData(mat))
            @test sn.n[1] == 98 && sn.n[2] == 100

            str = sprint(show, describe_data(TimeSeriesData(randn(rng, 50, 2); varnames=["a", "b"])))
            @test occursin("Summary Statistics", str)
            @test occursin("a", str) && occursin("b", str)

            s1 = describe_data(TimeSeriesData(fill(5.0, 1, 1)))
            @test s1.mean[1] == 5.0 && s1.p25[1] == 5.0 && s1.median[1] == 5.0
        end

        @testset "CrossSectionData & degenerate columns (all-NaN, 1-obs, 2-obs)" begin
            cs = CrossSectionData(randn(Xoshiro(1443), 50, 3); varnames=["x1", "x2", "x3"])
            s_cs = describe_data(cs)
            @test s_cs isa DataSummary
            @test s_cs.n_vars == 3 && s_cs.T_obs == 50
            @test s_cs.frequency == Other
            @test all(s_cs.n .== 50)
            @test occursin("Summary Statistics", sprint(show, s_cs))

            # All-NaN column
            Y_nan = randn(Xoshiro(1444), 30, 3)
            Y_nan[:, 2] .= NaN
            s_nan = describe_data(TimeSeriesData(Y_nan; varnames=["a", "b_nan", "c"]))
            @test s_nan.n[2] == 0
            @test isnan(s_nan.mean[2]) && isnan(s_nan.std[2])
            @test isnan(s_nan.min[2]) && isnan(s_nan.max[2])
            @test isnan(s_nan.skewness[2]) && isnan(s_nan.kurtosis[2])
            @test s_nan.n[1] == 30 && s_nan.n[3] == 30

            # Single-observation column (nf == 1)
            Y_one = fill(NaN, 20, 2)
            Y_one[5, 1] = 3.14
            Y_one[:, 2] .= randn(Xoshiro(1445), 20)
            s_one = describe_data(TimeSeriesData(Y_one; varnames=["single_obs", "normal"]))
            @test s_one.n[1] == 1 && s_one.std[1] == 0.0
            @test s_one.mean[1] == 3.14 && s_one.min[1] == 3.14 && s_one.max[1] == 3.14
            @test s_one.skewness[1] == 0.0 && s_one.kurtosis[1] == 0.0

            # Two-observation column (nf == 2)
            Y_two = fill(NaN, 20, 2)
            Y_two[3, 1] = 1.0; Y_two[7, 1] = 5.0
            Y_two[:, 2] .= randn(Xoshiro(1446), 20)
            s_two = describe_data(TimeSeriesData(Y_two; varnames=["two_obs", "normal"]))
            @test s_two.n[1] == 2
            @test s_two.skewness[1] == 0.0 && s_two.kurtosis[1] == 0.0
        end

        @testset "describe_data(::PanelData) has zero stdout side effect" begin
            rng = Xoshiro(1014)
            df = DataFrame(id=repeat(1:2; inner=30), t=repeat(1:30, 2),
                           x=randn(rng, 60), y=randn(rng, 60))
            pd = xtset(df, :id, :t)

            # Verify 0 bytes written to stdout (mktempdir per docs/testrule.md law 9)
            captured, s = mktempdir() do dir
                cap_path = joinpath(dir, "stdout_cap.txt")
                res = open(cap_path, "w") do io
                    redirect_stdout(io) do
                        describe_data(pd)
                    end
                end
                (read(cap_path, String), res)
            end
            @test isempty(captured)
            @test s isa DataSummary
            @test s.n_vars == 2
            @test s.n == [60, 60]
        end
    end

    # =========================================================================
    # 3. Edge Cases
    # =========================================================================
    @testset "Edge Cases" begin
        rng = Xoshiro(509)

        # Single observation
        d1 = TimeSeriesData(reshape([1.0], 1, 1))
        @test nobs(d1) == 1 && nvars(d1) == 1
        @test diagnose(d1).is_short

        # Single variable & large varnames
        d_sv = TimeSeriesData(randn(rng, 50, 1))
        @test nvars(d_sv) == 1 && Vector(d_sv) isa Vector
        d_lg = TimeSeriesData(randn(rng, 10, 15))
        @test nvars(d_lg) == 15 && length(varnames(d_lg)) == 15

        # DataFrames with only string columns
        @test_throws DataValidationError TimeSeriesData(DataFrame(a=["x", "y", "z"], b=["a", "b", "c"]))
        @test_throws DataValidationError CrossSectionData(DataFrame(a=["x", "y", "z"]))

        # fix all constant columns
        _MEM_VS._suppress_warnings() do
            @test_throws DataValidationError fix(TimeSeriesData(hcat(ones(20), 2.0 .* ones(20))))
        end

        # Transform too short
        @test_throws DataValidationError apply_tcode(TimeSeriesData(rand(rng, 2, 2) .+ 1.0), [3, 3])
        @test_throws DataValidationError apply_tcode(TimeSeriesData(rand(rng, 1, 1) .+ 1.0), [3])

        # Interpolate / mean / listwise all-NaN -> DataValidationError (Wave 5B J5)
        _MEM_VS._suppress_warnings() do
            d_allnan = TimeSeriesData(fill(NaN, 20, 1))
            @test_throws DataValidationError fix(d_allnan; method=:interpolate)
            @test_throws DataValidationError fix(d_allnan; method=:mean)
            @test_throws DataValidationError fix(d_allnan; method=:listwise)
        end
    end
end
