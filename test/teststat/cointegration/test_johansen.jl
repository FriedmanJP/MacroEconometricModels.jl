# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using Random
using Statistics
using StatsAPI

@testset "Johansen Cointegration Test" begin

    @testset "Core Johansen Test & Deterministics" begin
        n, T = 3, 200
        rng = Random.Xoshiro(42)
        tr = cumsum(randn(rng, T))

        Y = zeros(T, n)
        Y[:, 1] = tr + 0.5 * randn(rng, T)
        Y[:, 2] = 0.8 * tr + 0.3 * randn(rng, T)
        Y[:, 3] = randn(rng, T)

        result = test_johansen(Y, 2; trend=:constant)
        @test result isa JohansenResult
        @test hasfield(JohansenResult, :trace_stats)
        @test hasfield(JohansenResult, :max_eigen_stats)
        @test hasfield(JohansenResult, :rank)
        @test hasfield(JohansenResult, :eigenvectors)
        @test hasfield(JohansenResult, :adjustment)

        @test length(result.trace_stats) == n
        @test length(result.max_eigen_stats) == n
        @test length(result.eigenvalues) == n
        @test size(result.eigenvectors, 1) == n
        @test size(result.adjustment, 1) == n
        @test result.deterministic == :constant
        @test result.lags == 2
        @test result.nobs > 0
        @test 0 <= result.rank <= n
        @test all(0 .<= result.eigenvalues .<= 1)
        @test all(result.trace_stats .>= 0)
        @test all(result.max_eigen_stats .>= 0)
        for i in 1:(n-1)
            @test result.trace_stats[i] >= result.trace_stats[i+1]
        end

        result_none = test_johansen(Y, 2; trend=:none)
        @test result_none.deterministic == :none && length(result_none.eigenvalues) == n

        result_trend = test_johansen(Y, 2; trend=:trend)
        @test result_trend.deterministic == :trend && length(result_trend.eigenvalues) == n

        @test result.critical_values_trace[1, 2] != result_none.critical_values_trace[1, 2]
        @test result_trend.critical_values_trace[1, 2] != result.critical_values_trace[1, 2]

        @test_throws ArgumentError test_johansen(Y, 0)
        @test_throws ArgumentError test_johansen(randn(Random.Xoshiro(77), 10, 3), 2)

        # Case 4 (:trend) on bivariate cointegrated system
        rng = Random.Xoshiro(7744)
        Y_coint = hcat(cumsum(randn(rng, 200)), cumsum(randn(rng, 200)))
        Y_coint[:, 2] = Y_coint[:, 1] + 0.1 * randn(rng, 200)
        result_trend4 = test_johansen(Y_coint, 2; trend=:trend)
        @test result_trend4 isa JohansenResult
        @test result_trend4.deterministic == :trend
        @test length(result_trend4.trace_stats) == 2
        @test result_trend4.rank == 1
        @test result_trend4.trace_stats[1] > result_trend4.critical_values_trace[1, 2]
        @test result_trend4.trace_stats[2] < result_trend4.critical_values_trace[2, 2]
        @test all(result_trend4.trace_stats .>= 0)
        @test issorted(result_trend4.trace_stats; rev=true)
        @test all(0 .<= result_trend4.eigenvalues .<= 1)
        @test all(isfinite, result_trend4.trace_stats)
    end

    @testset "Johansen rank selection (B1/T171)" begin
        rng = Xoshiro(11)
        tr = cumsum(randn(rng, 300, 1); dims=1)
        Y = hcat(tr, tr .+ 0.1 .* randn(rng, 300), tr .+ 0.1 .* randn(rng, 300))
        res = test_johansen(Y, 2)
        expected = 0
        for i in 1:3
            res.trace_stats[i] > res.critical_values_trace[i, 2] ? (expected = i) : break
        end
        @test res.rank == expected
        @test res.rank >= 1
        m = estimate_vecm(Y, 2; rank=:auto)
        @test m.johansen_result.rank == res.rank
    end

    @testset "Johansen StatsAPI & Show Branches" begin
        rng = Xoshiro(7010)
        Y = dgp_vecm(rng; T=200).Y
        r = test_johansen(Y, 2)
        @test StatsAPI.nobs(r) > 0
        @test StatsAPI.dof(r) == 2
        p = StatsAPI.pvalue(r)
        @test p == minimum(r.trace_pvalues)
        @test 0.0 <= p <= 1.0

        # Show: rank=0 (independent random walks)
        Y_rw = cumsum(randn(Random.Xoshiro(666), 200, 3), dims=1)
        s0 = sprint(show, test_johansen(Y_rw, 2))
        @test occursin("Johansen", s0)
        @test occursin("cointegrat", s0) || occursin("rank", s0) || occursin("stationary", s0)

        # Show: rank=n (all stationary)
        Y_st = randn(Random.Xoshiro(777), 200, 2)
        sn = sprint(show, test_johansen(Y_st, 2))
        @test occursin("Johansen", sn) && occursin("Eigenvalues", sn)
    end
end

# =============================================================================
# T078 (#177) Johansen: Doornik (1998) gamma-approximation p-values
# =============================================================================

@testset "MHM Johansen p-values (Doornik gamma approximation)" begin
    MEM = MacroEconometricModels

    @testset "reference values (independent scipy implementation)" begin
        for (stat, m, det, test, pref) in (
                (3.5,   1, :none,     :trace, 0.0709697630),
                (20.16, 2, :constant, :trace, 0.0500610501),
                (53.94, 4, :constant, :trace, 0.0500491847),
                (25.73, 2, :trend,    :trace, 0.0500154525),
                (15.0,  2, :constant, :max,   0.0675404161),
                (9.0,   1, :trend,    :max,   0.1849100718),
                (40.0,  4, :none,     :max,   0.0000611059))
            @test MEM._johansen_pvalue(stat, m, det, test) ≈ pref atol = 1e-8
        end
    end

    @testset "nominal levels at MHM critical values" begin
        cv95 = Dict(
            (:none, 1) => 3.84,  (:none, 2) => 12.53,
            (:constant, 1) => 9.24, (:constant, 2) => 19.96, (:constant, 4) => 53.12,
            (:trend, 1) => 12.53, (:trend, 2) => 25.32, (:trend, 4) => 62.99)
        for ((det, m), cv) in cv95
            p = MEM._johansen_pvalue(cv, m, det, :trace)
            @test 0.03 <= p <= 0.09
        end
    end

    @testset "p-value properties" begin
        MEMp = MacroEconometricModels._johansen_pvalue
        for det in (:none, :constant, :trend), test in (:trace, :max)
            ps = [MEMp(s, 2, det, test) for s in (1.0, 5.0, 15.0, 30.0, 60.0)]
            @test issorted(ps; rev=true)
            @test all(0 .<= ps .<= 1)
        end
        @test MEMp(0.0, 2, :constant, :trace) == 1.0
        @test MEMp(-1.0, 2, :constant, :trace) == 1.0
        @test MEMp(1e6, 2, :constant, :trace) < 1e-10
    end

    @testset "test_johansen p-values are Doornik-based" begin
        rng = Random.Xoshiro(17701)
        Tn = 200
        x = cumsum(randn(rng, Tn))
        Y = hcat(x .+ 0.2 .* randn(rng, Tn), x .+ 0.2 .* randn(rng, Tn),
                 cumsum(randn(rng, Tn)))
        res = test_johansen(Y, 2; trend=:constant)
        for r in 1:3
            m = 3 - (r - 1)
            @test res.trace_pvalues[r] ≈
                  MacroEconometricModels._johansen_pvalue(res.trace_stats[r], m, :constant, :trace) atol = 1e-12
            @test res.max_eigen_pvalues[r] ≈
                  MacroEconometricModels._johansen_pvalue(res.max_eigen_stats[r], m, :constant, :max) atol = 1e-12
        end
        @test res.trace_pvalues[1] < 0.01
        @test all(0 .<= res.trace_pvalues .<= 1) && all(0 .<= res.max_eigen_pvalues .<= 1)
        @test all(isfinite.(res.trace_pvalues)) && all(isfinite.(res.max_eigen_pvalues))
    end
end
