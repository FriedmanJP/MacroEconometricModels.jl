# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, Random, StatsAPI

@testset "LM Unit Root Tests" begin
    rng = Random.Xoshiro(77889)

    y_stat = zeros(200)
    y_stat[1] = randn(rng)
    for t in 2:200; y_stat[t] = 0.3 * y_stat[t-1] + randn(rng); end
    y_rw = cumsum(randn(rng, 200))
    y_break = vcat(randn(rng, 100), randn(rng, 100) .+ 3.0)

    @testset "No breaks" begin
        result = test_lm_unitroot(y_stat; breaks=0)
        @test result isa LMUnitRootResult
        @test result.breaks == 0
        @test isempty(result.break_dates)
        @test isempty(result.break_fractions)
        # T159: stationary AR(1) decisively rejects (−6.95 vs CV −1.95).
        @test isfinite(result.statistic) && result.statistic < result.critical_values[5]
        @test haskey(result.critical_values, 5)
        @test result.lags >= 0
        @test result.nobs > 0
    end

    @testset "No breaks - regression options" begin
        result_level = test_lm_unitroot(y_stat; breaks=0, trend=:level)
        @test result_level.regression == :level

        result_both = test_lm_unitroot(y_stat; breaks=0, trend=:both)
        @test result_both.regression == :both
    end

    @testset "No breaks - power" begin
        result_stat = test_lm_unitroot(y_stat; breaks=0)
        @test result_stat.pvalue < 0.50

        result_rw = test_lm_unitroot(y_rw; breaks=0)
        @test result_rw.pvalue > 0.01
    end

    @testset "One break" begin
        result = test_lm_unitroot(y_break; breaks=1, trend=:level)
        @test result isa LMUnitRootResult
        @test result.breaks == 1
        @test length(result.break_dates) == 1
        @test length(result.break_fractions) == 1
        @test result.break_dates[1] > 0
        @test 50 < result.break_dates[1] < 150
        # T159: broken-mean stationary series rejects (−14.76 vs CV −3.41) and the
        # break search recovers the true date t=100 exactly (fixed seed).
        @test isfinite(result.statistic) && result.statistic < result.critical_values[5]
        @test result.break_dates[1] == 100
        @test haskey(result.critical_values, 1)
        @test haskey(result.critical_values, 5)
        @test haskey(result.critical_values, 10)

        result_both = test_lm_unitroot(y_break; breaks=1, trend=:both)
        @test result_both.breaks == 1
        @test result_both.regression == :both
    end

    @testset "Two breaks" begin
        y_2break = vcat(randn(rng, 70), randn(rng, 60) .+ 3.0, randn(rng, 70) .+ 1.0)
        y_2break_s = vcat(randn(rng, 25), randn(rng, 20) .+ 3.0, randn(rng, 25) .+ 1.0)
        result = test_lm_unitroot(y_2break; breaks=2)
        @test result isa LMUnitRootResult
        @test result.breaks == 2
        @test length(result.break_dates) == 2
        @test length(result.break_fractions) == 2
        @test result.break_dates[1] < result.break_dates[2]
        # T159: sign pin only — with two searched breaks this seed sits just above
        # the 5% CV (−3.04 vs −3.67, low power), so rejection is not asserted.
        @test isfinite(result.statistic) && result.statistic < 0

        result_both = test_lm_unitroot(y_2break_s; breaks=2, trend=:both)
        @test result_both.breaks == 2
    end

    @testset "Fixed lags" begin
        result = test_lm_unitroot(y_stat; breaks=0, lags=2)
        @test result.lags == 2

        result1 = test_lm_unitroot(y_break; breaks=1, lags=1)
        @test result1.lags == 1
    end

    @testset "BIC & HQIC lag selection + M-02 scale invariance" begin
        result = test_lm_unitroot(y_stat; breaks=0, lags=:bic)
        @test result isa LMUnitRootResult
        @test result.lags >= 0

        result_hq = test_lm_unitroot(y_stat; breaks=0, lags=:hqic)
        @test result_hq isa LMUnitRootResult && result_hq.lags >= 0

        # Pillar 2: strict scale invariance across 0, 1, 2 breaks & IC lag selection (EMP-140: 1e-12..1e12)
        for (br, lopt) in ((0, :aic), (0, :hqic), (1, :aic), (1, :bic))
            y_src = br == 0 ? y_stat : y_break[1:120]
            r_lo = test_lm_unitroot(0.01 .* y_src; breaks=br, lags=lopt)
            r_hi = test_lm_unitroot(100.0 .* y_src; breaks=br, lags=lopt)
            @test r_lo.lags == r_hi.lags
            @test r_lo.break_dates == r_hi.break_dates
            @test r_lo.statistic ≈ r_hi.statistic atol=1e-8
        end
        for br in 0:2, tr in (:level, :both)
            y_src = br == 2 ? y_break[1:80] : y_break[1:100]
            r_base = test_lm_unitroot(y_src; breaks=br, trend=tr, lags=0)
            for sc in (1e-12, 1e12)
                r_ext = test_lm_unitroot(sc .* y_src; breaks=br, trend=tr, lags=0)
                @test r_ext.break_dates == r_base.break_dates
                @test r_ext.statistic ≈ r_base.statistic atol=1e-8
                @test r_ext.pvalue ≈ r_base.pvalue atol=1e-8
            end
        end

        # M-05: short-sample boundary break safety (drops all-zero trimmed pulse columns cleanly)
        r_edge = test_lm_unitroot(randn(Random.Xoshiro(77895), 55); breaks=1, trend=:both, lags=:aic, max_lags=8)
        @test r_edge isa LMUnitRootResult && isfinite(r_edge.statistic)
    end

    @testset "StatsAPI interface" begin
        result = test_lm_unitroot(y_stat; breaks=0)
        @test StatsAPI.nobs(result) == result.nobs
        @test StatsAPI.pvalue(result) == result.pvalue
        @test StatsAPI.dof(result) == result.lags + 1
        for (br, tr, extra) in ((0, :level, 1), (0, :both, 2), (1, :level, 3),
                                (1, :both, 4), (2, :level, 4), (2, :both, 6))
            rd = test_lm_unitroot(y_stat; breaks=br, trend=tr, lags=1)
            @test StatsAPI.dof(rd) == rd.lags + extra
        end
    end

    @testset "Integer input" begin
        result = test_lm_unitroot(round.(Int, y_stat * 10); breaks=0)
        @test result isa LMUnitRootResult
    end

    @testset "Error handling" begin
        @test_throws ArgumentError test_lm_unitroot(randn(rng, 10); breaks=0)
        @test_throws ArgumentError test_lm_unitroot(y_stat; breaks=3)
        @test_throws ArgumentError test_lm_unitroot(y_stat; breaks=0, trend=:trend)
        @test_throws ArgumentError test_lm_unitroot(y_stat; breaks=0, lags=:bogus)
        @test_throws ArgumentError test_lm_unitroot(y_stat; breaks=0, lags=-1)
        @test_throws ArgumentError test_lm_unitroot(y_stat; breaks=1, trim=0.5)
        @test_throws ArgumentError test_lm_unitroot(y_stat; breaks=2, trim=0.35)
        @test_throws ArgumentError test_lm_unitroot(y_stat; breaks=2, trim=0.45)
        @test_throws ArgumentError test_lm_unitroot(y_stat; breaks=0, max_lags=-1)
        @test_throws DataValidationError test_lm_unitroot(ones(100))
        y_nan = copy(y_stat); y_nan[5] = NaN
        @test_throws DataValidationError test_lm_unitroot(y_nan)
    end

    # Issue #577: the shipped tables were computed for other statistics, leaving
    # the break searches grossly mis-sized. They are now simulated from the null
    # of this implementation (scripts/gen_lm_adf2break_cvs.jl).
    @testset "Simulated critical values (#577)" begin
        M = MacroEconometricModels
        grid = M.BREAK_TEST_SIM_T

        @testset "monotone in significance level" begin
            for breaks in 0:2, reg in (:level, :both), n in (60, 100, 150, 220, 250, 400, 500, 900)
                row = M._lm_unitroot_cv_row(breaks, n, reg)
                @test row[1] < row[2] < row[3] < row[4]
                cv = M._lm_unitroot_critical_values(breaks, n, reg, Float64)
                @test cv[1] == row[1] && cv[5] == row[3] && cv[10] == row[4]
            end
        end

        @testset "interpolation" begin
            for (i, Tg) in enumerate(grid)
                row = M._lm_unitroot_cv_row(1, Tg, :both)
                # exact at a tabulated sample size
                @test all(collect(row) .≈ M.LM_UNITROOT_SIM_CV[(1, :both)][i, :])
                # and continuous across it
                @test all(abs.(collect(M._lm_unitroot_cv_row(1, Tg - 1, :both)) .- collect(row)) .< 0.01)
                @test all(abs.(collect(M._lm_unitroot_cv_row(1, Tg + 1, :both)) .- collect(row)) .< 0.01)
            end
            # clamped, not extrapolated, outside the grid
            @test M._lm_unitroot_cv_row(2, 55, :level) == M._lm_unitroot_cv_row(2, grid[1], :level)
            @test M._lm_unitroot_cv_row(2, 5000, :level) == M._lm_unitroot_cv_row(2, grid[end], :level)
            # searching more break dates needs a more negative critical value
            for reg in (:level, :both)
                @test M._lm_unitroot_cv_row(2, 200, reg)[3] < M._lm_unitroot_cv_row(1, 200, reg)[3]
                @test M._lm_unitroot_cv_row(1, 200, reg)[3] < M._lm_unitroot_cv_row(0, 200, reg)[3]
            end
            # Model C (level + trend break) is more conservative than Model A
            for breaks in 1:2
                @test M._lm_unitroot_cv_row(breaks, 200, :both)[3] <
                      M._lm_unitroot_cv_row(breaks, 200, :level)[3]
            end
        end

        @testset "p-value interpolation" begin
            row = M._lm_unitroot_cv_row(1, 200, :level)
            @test 0.0 < M._break_test_pvalue(row[1] - 1.0, row) < 0.01
            @test M._break_test_pvalue(row[1], row) ≈ 0.01 atol=1e-12
            @test M._break_test_pvalue(row[2], row) ≈ 0.025 atol=1e-12
            @test M._break_test_pvalue(row[3], row) ≈ 0.05 atol=1e-12
            @test M._break_test_pvalue(row[4], row) ≈ 0.10 atol=1e-12
            @test M._break_test_pvalue(row[4] + 1.0, row) > 0.10
            @test M._break_test_pvalue(0.0, row) > 0.50
            ps = [M._break_test_pvalue(s, row) for s in range(row[1] - 1.0, 0.0; length = 40)]
            @test all(diff(ps) .> 0)
        end

        @testset "size and power at 5%" begin
            # A driftless random walk (the null) must not reject; white noise must.
            y_null = cumsum(randn(Xoshiro(577_001), 200))
            y_alt = randn(Xoshiro(577_002), 200)
            for breaks in 0:2, reg in (:level, :both)
                r0 = test_lm_unitroot(y_null; breaks=breaks, trend=reg, lags=0)
                @test r0.statistic > r0.critical_values[5]
                @test r0.pvalue > 0.05
                r1 = test_lm_unitroot(y_alt; breaks=breaks, trend=reg, lags=0)
                @test r1.statistic < r1.critical_values[5]
                @test r1.pvalue < 0.05
            end
        end
    end
end
