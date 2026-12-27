# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, Random, StatsAPI

@testset "Two-Break ADF Test" begin
    rng = Random.Xoshiro(88990)

    y_2break = vcat(randn(rng, 80), randn(rng, 60) .+ 3.0, randn(rng, 60) .+ 1.0)
    y_short = vcat(randn(rng, 30), randn(rng, 25) .+ 3.0, randn(rng, 25) .+ 1.0)

    # full-T anchor computed once and shared (deterministic estimator)
    result_A = test_adf_2break(y_2break; trend=:level)

    @testset "Model A (level shifts)" begin
        result = result_A
        @test result isa ADF2BreakResult
        @test result.model == :level
        @test result.break1 < result.break2
        @test result.break1 > 0
        @test result.break2 <= length(y_2break)
        # T159: broken-mean stationary series rejects decisively (−13.8 vs CV −5.8)
        # and both breaks are recovered exactly (truth: 80, 140; fixed seed).
        @test isfinite(result.statistic) && result.statistic < result.critical_values[5]
        @test (result.break1, result.break2) == (80, 140)
        @test haskey(result.critical_values, 5)
        @test result.nobs > 0
        @test result.break1_fraction > 0.0
        @test result.break2_fraction <= 1.0
        @test result.break1_fraction < result.break2_fraction
    end

    @testset "Model C (level + trend)" begin
        result = test_adf_2break(y_short; trend=:both, lags=1)
        @test result isa ADF2BreakResult
        @test result.model == :both
        @test result.break1 < result.break2
        # T159: rejects (−8.57 vs CV −6.39); break1 recovered exactly (truth 30).
        # break2 (69 vs truth 55) is left unpinned — short-sample search noise.
        @test isfinite(result.statistic) && result.statistic < result.critical_values[5]
        @test result.break1 == 30
        @test haskey(result.critical_values, 1)
        @test haskey(result.critical_values, 10)
    end

    @testset "Parameters" begin
        result = test_adf_2break(y_short; lags=2)
        @test result.lags == 2

        result_aic = test_adf_2break(y_short; lags=:aic)
        @test result_aic.lags >= 0

        result_bic = test_adf_2break(y_short; lags=:bic)
        @test result_bic.lags >= 0

        result_trim = test_adf_2break(y_short; trim=0.15, lags=1)
        @test isfinite(result_trim.statistic) && result_trim.statistic < result_trim.critical_values[5]   # T159: rejects (−7.62 vs −5.84)

        result_maxlags = test_adf_2break(y_short; max_lags=4)
        @test result_maxlags.lags <= 4

        result_hqic = test_adf_2break(y_short; lags=:hqic)
        @test result_hqic.lags >= 0
    end

    @testset "M-02: Scale invariance & short-sample boundary safety" begin
        for lopt in (:aic, :bic, :hqic)
            r_lo = test_adf_2break(0.01 .* y_short; trend=:level, lags=lopt)
            r_hi = test_adf_2break(100.0 .* y_short; trend=:level, lags=lopt)
            @test r_lo.lags == r_hi.lags
            @test r_lo.break1 == r_hi.break1 && r_lo.break2 == r_hi.break2
            @test r_lo.statistic ≈ r_hi.statistic atol=1e-8
        end
        # EMP-140: extreme scale invariance (1e-12..1e12) for both :level and :both
        for mod in (:level, :both)
            r_base = test_adf_2break(y_short; trend=mod, lags=1)
            for sc in (1e-12, 1e12)
                r_ext = test_adf_2break(sc .* y_short; trend=mod, lags=1)
                @test r_ext.break1 == r_base.break1
                @test r_ext.break2 == r_base.break2
                @test r_ext.statistic ≈ r_base.statistic atol=1e-8
                @test r_ext.pvalue ≈ r_base.pvalue atol=1e-8
            end
        end
        # Short sample with large max_lags stays well-conditioned when tb1 <= max_lags + 1
        r_edge = test_adf_2break(randn(Random.Xoshiro(88995), 50); trend=:both, lags=:aic, max_lags=10)
        @test r_edge isa ADF2BreakResult && isfinite(r_edge.statistic)
    end

    @testset "StatsAPI interface" begin
        result = result_A
        @test nobs(result) == result.nobs
        @test StatsAPI.pvalue(result) == result.pvalue
        @test dof(result) == result.lags + 5
        res_both = test_adf_2break(y_short; trend=:both, lags=1)
        @test dof(res_both) == res_both.lags + 7
    end

    @testset "Float type promotion" begin
        y_int = round.(Int, y_short .* 10)
        result = test_adf_2break(y_int; lags=1)
        @test result isa ADF2BreakResult{Float64}
    end

    @testset "Error handling" begin
        @test_throws ArgumentError test_adf_2break(randn(rng, 30))
        @test_throws ArgumentError test_adf_2break(y_2break; trend=:invalid)
        @test_throws ArgumentError test_adf_2break(y_short; lags=:bogus)
        @test_throws ArgumentError test_adf_2break(y_short; lags=-1)
        @test_throws ArgumentError test_adf_2break(y_short; trim=0.5)
        @test_throws ArgumentError test_adf_2break(y_short; trim=0.49)
        @test_throws ArgumentError test_adf_2break(y_short; max_lags=-1)
        @test_throws DataValidationError test_adf_2break(ones(100))
        y_nan = copy(y_short); y_nan[5] = NaN
        @test_throws DataValidationError test_adf_2break(y_nan)
    end

    # Issue #577: the Narayan-Popp tables do not describe this additive-outlier
    # statistic; they left a driftless random walk rejecting ~70% of the time at
    # 5%. Critical values are now simulated from the null of this implementation
    # (scripts/gen_lm_adf2break_cvs.jl).
    @testset "Simulated critical values (#577)" begin
        M = MacroEconometricModels
        grid = M.BREAK_TEST_SIM_T

        for model in (:level, :both), n in (60, 100, 150, 250, 500, 900)
            row = M._adf_2break_cv_row(model, n)
            @test row[1] < row[2] < row[3] < row[4]
            cv = M._adf_2break_cv(model, n, Float64)
            @test cv[1] == row[1] && cv[5] == row[3] && cv[10] == row[4]
        end

        for (i, Tg) in enumerate(grid)
            row = M._adf_2break_cv_row(:both, Tg)
            @test all(collect(row) .≈ M.ADF_2BREAK_SIM_CV[:both][i, :])
            @test all(abs.(collect(M._adf_2break_cv_row(:both, Tg - 1)) .- collect(row)) .< 0.01)
            @test all(abs.(collect(M._adf_2break_cv_row(:both, Tg + 1)) .- collect(row)) .< 0.01)
        end
        @test M._adf_2break_cv_row(:level, 40) == M._adf_2break_cv_row(:level, grid[1])
        @test M._adf_2break_cv_row(:level, 5000) == M._adf_2break_cv_row(:level, grid[end])
        # trend breaks add regressors: Model C needs a more negative cutoff
        @test M._adf_2break_cv_row(:both, 200)[3] < M._adf_2break_cv_row(:level, 200)[3]

        # A driftless random walk (the null) must not reject; white noise must.
        y_null = cumsum(randn(Xoshiro(577_001), 200))
        y_alt = randn(Xoshiro(577_002), 200)
        for model in (:level, :both)
            r0 = test_adf_2break(y_null; trend=model, lags=0)
            @test r0.statistic > r0.critical_values[5]
            @test r0.pvalue > 0.05
            r1 = test_adf_2break(y_alt; trend=model, lags=0)
            @test r1.statistic < r1.critical_values[5]
            @test r1.pvalue < 0.05
        end
    end

    @testset "show method" begin
        result = result_A
        io = IOBuffer()
        show(io, result)
        output = String(take!(io))
        @test contains(output, "Two-Break ADF")
        @test contains(output, "Break")
    end
end
