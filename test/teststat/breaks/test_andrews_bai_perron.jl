# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using StatsAPI
using Random
using Statistics

@testset "Andrews & Bai-Perron Types & Critical Value Tables" begin
    @testset "AndrewsResult construction & Float32" begin
        r = AndrewsResult(3.45, 0.02, 50, 0.5, :supwald,
            Dict(1 => 12.0, 5 => 8.5, 10 => 6.8),
            fill(2.0, 80), 0.15, 100, 3)
        @test r isa AndrewsResult{Float64}
        @test r.statistic == 3.45 && r.pvalue == 0.02
        @test r.break_index == 50 && r.break_fraction == 0.5
        @test r.test_type == :supwald && r.trimming == 0.15
        @test r.nobs == 100 && r.n_params == 3
        @test length(r.stat_sequence) == 80 && length(r.critical_values) == 3
        @test StatsAPI.nobs(r) == 100
        @test StatsAPI.pvalue(r) == 0.02
        @test StatsAPI.dof(r) == 3

        r32 = AndrewsResult(Float32(3.45), Float32(0.02), 50, Float32(0.5),
            :supwald, Dict(1 => Float32(12.0), 5 => Float32(8.5), 10 => Float32(6.8)),
            fill(Float32(2.0), 80), Float32(0.15), 100, 3)
        @test r32 isa AndrewsResult{Float32}
    end

    @testset "BaiPerronResult construction" begin
        r = BaiPerronResult(2, [30, 70], [(25, 35), (65, 75)],
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
            [10.0, 8.0], [0.01, 0.03],
            [9.0], [0.02],
            [100.0, 90.0, 85.0], [100.0, 92.0, 88.0],
            0.15, 100, 0.95, nothing)
        @test r isa BaiPerronResult{Float64}
        @test r.n_breaks == 2 && r.break_dates == [30, 70]
        @test length(r.break_cis) == 2 && r.break_cis[1] == (25, 35)
        @test length(r.regime_coefs) == 3 && length(r.supf_stats) == 2
        @test length(r.sequential_stats) == 1
        @test length(r.bic_values) == 3 && length(r.lwz_values) == 3
        @test r.trimming == 0.15
        @test StatsAPI.nobs(r) == 100
        @test StatsAPI.pvalue(r) == 0.01
        @test StatsAPI.dof(r) == 2

        r2 = BaiPerronResult(0, Int[], Tuple{Int,Int}[],
            [Float64[]], [Float64[]], Float64[], Float64[],
            Float64[], Float64[], [100.0], [100.0],
            0.15, 100, 0.95, nothing)
        @test StatsAPI.pvalue(r2) == 1.0
    end

    @testset "Critical value tables (Andrews & Bai-Perron)" begin
        @test haskey(MacroEconometricModels.HANSEN_ANDREWS_CV, 1)
        @test haskey(MacroEconometricModels.HANSEN_ANDREWS_CV, 5)
        @test haskey(MacroEconometricModels.HANSEN_ANDREWS_CV, 10)
        @test MacroEconometricModels.HANSEN_ANDREWS_CV[1][5] == 8.85
        @test MacroEconometricModels.HANSEN_ANDREWS_CV[1][1] == 12.35
        @test MacroEconometricModels.HANSEN_ANDREWS_CV[1][10] == 7.12

        @test haskey(MacroEconometricModels.ANDREWS_PLOBERGER_EXP_CV, 1)
        @test haskey(MacroEconometricModels.ANDREWS_PLOBERGER_EXP_CV, 10)
        @test MacroEconometricModels.ANDREWS_PLOBERGER_EXP_CV[1][5] == 2.56

        @test haskey(MacroEconometricModels.ANDREWS_PLOBERGER_MEAN_CV, 1)
        @test haskey(MacroEconometricModels.ANDREWS_PLOBERGER_MEAN_CV, 10)
        @test MacroEconometricModels.ANDREWS_PLOBERGER_MEAN_CV[1][5] == 3.72

        supf_q = MacroEconometricModels.BAIPERRON_SUPF_CV_Q
        @test sort(collect(keys(supf_q))) == [0.05, 0.10, 0.15, 0.20, 0.25]
        @test supf_q[0.15][0.05][1, 1] == 8.58
        @test supf_q[0.15][0.01][1, 1] == 12.29
        @test supf_q[0.15][0.10][1, 1] == 7.04
        @test size(supf_q[0.15][0.05]) == (10, 5)
        @test size(supf_q[0.05][0.05]) == (10, 9)
        @test all(diff(supf_q[0.15][0.05][:, 1]) .> 0)

        seqf_q = MacroEconometricModels.BAIPERRON_SEQF_CV_Q
        @test seqf_q[0.15][0.05][1, 2] == 10.13
        @test seqf_q[0.15][0.05][1, 1] == 8.58
        @test size(seqf_q[0.15][0.05]) == (10, 10)
    end
end

@testset "Andrews Structural Break Tests" begin
    rng = Random.Xoshiro(42)

    @testset "Known structural break & strong break detection" begin
        T_obs = 100
        X = hcat(ones(T_obs), randn(rng, T_obs))
        y = X * [1.0, 2.0] + randn(rng, T_obs) * 0.5
        y[51:end] .+= X[51:end, 2] .* 3.0

        result = test_andrews(y, X; test=:supwald, trimming=0.15)
        @test result isa AndrewsResult{Float64}
        @test result.test_type == :supwald
        @test result.nobs == T_obs && result.n_params == 2
        @test result.trimming == 0.15
        @test length(result.stat_sequence) > 0
        @test 0.0 <= result.pvalue <= 1.0
        @test 1 <= result.break_index <= T_obs
        @test result.pvalue < 0.10

        rng = Random.Xoshiro(7777)
        T2 = 150
        X2 = hcat(ones(T2), randn(rng, T2))
        y2 = X2 * [1.0, 2.0] + randn(rng, T2) * 0.3
        y2[76:end] .+= X2[76:end, 2] .* 5.0
        @test test_andrews(y2, X2; test=:supwald).pvalue < 0.10
        @test test_andrews(y2, X2; test=:suplr).pvalue < 0.10
    end

    @testset "No break (stable series)" begin
        T_obs = 200
        X = hcat(ones(T_obs), randn(rng, T_obs))
        y = X * [1.0, 2.0] + randn(rng, T_obs) * 0.5
        result = test_andrews(y, X; test=:supwald)
        @test result isa AndrewsResult{Float64}
        @test result.pvalue >= 0.0
    end

    @testset "All 9 test variants" begin
        rng = Random.Xoshiro(5555)
        T_obs = 120
        X = hcat(ones(T_obs), randn(rng, T_obs))
        y = X * [1.0, 2.0] + randn(rng, T_obs) * 0.5
        for test_type in (:supwald, :suplr, :suplm, :expwald, :explr, :explm,
                          :meanwald, :meanlr, :meanlm)
            result = test_andrews(y, X; test=test_type, trimming=0.15)
            @test result isa AndrewsResult{Float64}
            @test result.test_type == test_type
            @test result.statistic >= 0 || result.test_type in (:explr, :explm, :expwald)
            @test 0.0 <= result.pvalue <= 1.0
            @test 1 <= result.break_index <= T_obs
            @test 0.0 < result.break_fraction < 1.0
            @test haskey(result.critical_values, 1) && haskey(result.critical_values, 5) && haskey(result.critical_values, 10)
        end
    end

    @testset "Error handling & Float64 fallback" begin
        @test_throws ArgumentError test_andrews(randn(Random.Xoshiro(11), 100), ones(100, 1); test=:invalid)
        @test_throws ArgumentError test_andrews(randn(Random.Xoshiro(12), 10), ones(5, 1))
        @test_throws ArgumentError test_andrews(randn(Random.Xoshiro(1454), 100), ones(50, 1))
        @test_throws ArgumentError test_andrews(randn(Random.Xoshiro(1455), 10), ones(10, 1))
        @test_throws ArgumentError test_andrews(randn(Random.Xoshiro(1456), 100), ones(100, 1); trimming=0.6)
        @test_throws ArgumentError test_andrews(randn(Random.Xoshiro(1457), 100), ones(100, 1); trimming=-0.1)

        rng = Random.Xoshiro(6666)
        y_int = round.(Int, randn(rng, 100) .* 10)
        X_int = round.(Int, hcat(ones(100), randn(rng, 100)) .* 10)
        @test test_andrews(y_int, X_int; test=:supwald) isa AndrewsResult{Float64}
    end

    @testset "Andrews show: reject and fail-to-reject" begin
        rng = Random.Xoshiro(8888)
        T_obs = 150
        X = hcat(ones(T_obs), randn(rng, T_obs))

        y_break = X * [1.0, 2.0] + randn(rng, T_obs) * 0.3
        y_break[76:end] .+= X[76:end, 2] .* 5.0
        s = sprint(show, test_andrews(y_break, X; test=:supwald))
        @test occursin("Andrews", s) && occursin("Sup-Wald", s)
        @test occursin("Break", s) && occursin("Critical Values", s)

        y_stable = X * [1.0, 2.0] + randn(Random.Xoshiro(9999), T_obs) * 2.0
        @test occursin("Andrews", sprint(show, test_andrews(y_stable, X; test=:supwald)))
        for tt in (:suplr, :explr, :meanlm)
            @test length(sprint(show, test_andrews(y_stable, X; test=tt))) > 50
        end
    end

    @testset "Andrews internals: functional, critical values, p-value branches" begin
        stats = [1.0, 3.0, 2.0, 5.0, 4.0]
        val, idx = MacroEconometricModels._andrews_functional(stats, :sup)
        @test val == 5.0 && idx == 4

        val_exp, idx_exp = MacroEconometricModels._andrews_functional(stats, :exp)
        @test val_exp ≈ log(sum(exp.(stats ./ 2)) / length(stats)) && idx_exp == 4

        val_mean, idx_mean = MacroEconometricModels._andrews_functional(stats, :mean)
        @test val_mean ≈ mean(stats) && idx_mean == 4

        for func in (:sup, :exp, :mean), k in (1, 3, 5, 10, 20)
            cv = MacroEconometricModels._andrews_critical_values(k, func, Float64)
            @test cv[1] > cv[5] > cv[10]
        end
        @test MacroEconometricModels._andrews_critical_values(0, :sup, Float64) ==
              MacroEconometricModels._andrews_critical_values(1, :sup, Float64)
        # TC-H04: k > 10 is no longer silently clamped to k = 10
        @test MacroEconometricModels._andrews_critical_values(20, :sup, Float64)[5] >
              MacroEconometricModels._andrews_critical_values(10, :sup, Float64)[5]

        # TC-H04: trimming-dependent CVs & continuous exact-inversion p-values
        for k in (1, 3, 12), pi0 in (0.05, 0.15, 0.25), func in (:sup, :exp, :mean)
            cv = MacroEconometricModels._andrews_critical_values(k, func, Float64; trimming=pi0)
            @test cv[1] > cv[5] > cv[10]
            for lvl in (1, 5, 10)
                p = MacroEconometricModels._andrews_pvalue(cv[lvl], k, func; trimming=pi0)
                @test p ≈ lvl / 100 atol=1e-4
            end
        end
        # Tighter trimming (larger pi0) lowers sup-Wald CVs and raises mean-F CVs
        @test MacroEconometricModels._andrews_critical_values(2, :sup, Float64; trimming=0.05)[5] >
              MacroEconometricModels._andrews_critical_values(2, :sup, Float64; trimming=0.15)[5] >
              MacroEconometricModels._andrews_critical_values(2, :sup, Float64; trimming=0.25)[5]
        @test MacroEconometricModels._andrews_critical_values(2, :mean, Float64; trimming=0.05)[5] <
              MacroEconometricModels._andrews_critical_values(2, :mean, Float64; trimming=0.15)[5] <
              MacroEconometricModels._andrews_critical_values(2, :mean, Float64; trimming=0.25)[5]
        # Andrews (1993) Table 1 spot checks (k=1: pi0=0.15 -> 8.85, pi0=0.05 -> 9.84)
        @test MacroEconometricModels._andrews_critical_values(1, :sup, Float64; trimming=0.15)[5] ≈ 8.85 atol=0.35
        @test MacroEconometricModels._andrews_critical_values(1, :sup, Float64; trimming=0.05)[5] ≈ 9.84 atol=0.45

        cv = MacroEconometricModels._andrews_critical_values(2, :sup, Float64)
        @test MacroEconometricModels._andrews_pvalue(cv[1] + 15.0, 2, :sup) < 0.005
        @test 0.01 < MacroEconometricModels._andrews_pvalue((cv[1] + cv[5]) / 2, 2, :sup) < 0.05
        @test 0.05 < MacroEconometricModels._andrews_pvalue((cv[5] + cv[10]) / 2, 2, :sup) < 0.10
        @test MacroEconometricModels._andrews_pvalue(0.01, 2, :sup) >= 0.10
        for func in (:exp, :mean)
            @test MacroEconometricModels._andrews_pvalue(100.0, 2, func) < 0.005
            @test MacroEconometricModels._andrews_pvalue(0.001, 2, func) >= 0.10
        end

        # M-06: Exact LM(tb) == n * (SSR_full - SSR_split) / SSR_full identity
        rng = Random.Xoshiro(18006)
        n_lm = 100
        X_lm = hcat(ones(n_lm), randn(rng, n_lm))
        y_lm = X_lm * [1.0, -0.5] + randn(rng, n_lm) * 0.5
        y_lm[51:end] .+= X_lm[51:end, 2] .* 2.0
        r_lm = test_andrews(y_lm, X_lm; test=:suplm, trimming=0.15)
        u_full = y_lm - X_lm * (X_lm \ y_lm)
        ssr_full = sum(abs2, u_full)
        t_start = max(3, ceil(Int, 0.15 * n_lm))
        for (idx, tb) in enumerate(t_start:(t_start + length(r_lm.stat_sequence) - 1))
            u1 = y_lm[1:tb] - X_lm[1:tb, :] * (X_lm[1:tb, :] \ y_lm[1:tb])
            u2 = y_lm[(tb+1):end] - X_lm[(tb+1):end, :] * (X_lm[(tb+1):end, :] \ y_lm[(tb+1):end])
            lm_hand = n_lm * (ssr_full - (sum(abs2, u1) + sum(abs2, u2))) / ssr_full
            @test r_lm.stat_sequence[idx] ≈ lm_hand atol=1e-9
        end
        # L-14: NaN validation
        y_nan = copy(y_lm); y_nan[5] = NaN
        @test_throws DataValidationError test_andrews(y_nan, X_lm)
    end
end

@testset "Bai-Perron Multiple Break Tests" begin
    rng = Random.Xoshiro(123)

    @testset "Two known breaks" begin
        T_obs = 150
        X = hcat(ones(T_obs), collect(1:T_obs) ./ T_obs)
        y = zeros(T_obs)
        y[1:50] = X[1:50, :] * [1.0, 2.0] + randn(rng, 50) * 0.3
        y[51:100] = X[51:100, :] * [3.0, -1.0] + randn(rng, 50) * 0.3
        y[101:150] = X[101:150, :] * [0.0, 4.0] + randn(rng, 50) * 0.3

        result = test_bai_perron(y, X; max_breaks=3, trimming=0.15)
        @test result isa BaiPerronResult{Float64}
        @test result.nobs == T_obs
        @test 1 <= result.n_breaks <= 3
        @test length(result.break_dates) == result.n_breaks
        @test length(result.break_cis) == result.n_breaks
        @test length(result.regime_coefs) == result.n_breaks + 1
        @test length(result.supf_stats) <= 3
        @test length(result.bic_values) >= 2
    end

    @testset "No breaks & Float64 fallback" begin
        T_obs = 100
        X = ones(T_obs, 1)
        y = 2.0 .+ randn(rng, T_obs) * 0.5
        result = test_bai_perron(y, X; max_breaks=3)
        @test result isa BaiPerronResult{Float64} && result.n_breaks >= 0

        res_i = test_bai_perron(round.(Int, randn(Random.Xoshiro(21), 100) .* 10),
                                round.(Int, randn(Random.Xoshiro(22), 100, 1) .* 10))
        @test res_i isa BaiPerronResult{Float64}
    end

    @testset "Single known break & LWZ criterion" begin
        rng = Random.Xoshiro(456)
        T_obs = 100
        X = ones(T_obs, 1)
        y = vcat(fill(1.0, 50), fill(5.0, 50)) + randn(rng, T_obs) * 0.3
        result = test_bai_perron(y, X; max_breaks=3, trimming=0.15)
        @test result isa BaiPerronResult{Float64} && result.n_breaks >= 1
        @test abs(result.break_dates[1] - 50) <= 10

        rng = Random.Xoshiro(789)
        y2 = vcat(fill(2.0, 50), fill(4.0, 50)) + randn(rng, T_obs) * 0.5
        res_lwz = test_bai_perron(y2, X; max_breaks=3, criterion=:lwz)
        @test res_lwz isa BaiPerronResult{Float64} && length(res_lwz.lwz_values) >= 2
    end

    @testset "Error handling" begin
        @test_throws ArgumentError test_bai_perron(randn(Random.Xoshiro(23), 10), ones(10, 1))
        @test_throws ArgumentError test_bai_perron(randn(Random.Xoshiro(24), 100), ones(50, 1))
        @test_throws ArgumentError test_bai_perron(randn(Random.Xoshiro(25), 100), ones(100, 1); criterion=:invalid)
    end

    @testset "Regime coefs/SEs, sup-F/sequential stats, display & Bai (1997) CIs" begin
        rng = Random.Xoshiro(111)
        T_obs = 120
        X = ones(T_obs, 1)
        y = vcat(fill(3.0, 60), fill(7.0, 60)) + randn(rng, T_obs) * 0.2
        r = test_bai_perron(y, X; max_breaks=2, trimming=0.15)
        for coefs in r.regime_coefs; @test length(coefs) == 1; end
        for ses in r.regime_ses; @test length(ses) == 1 && all(ses .>= 0); end

        rng = Random.Xoshiro(222)
        y3 = vcat(fill(1.0, 50), fill(4.0, 50), fill(2.0, 50)) + randn(rng, 150) * 0.3
        r3 = test_bai_perron(y3, ones(150, 1); max_breaks=4, trimming=0.15)
        @test all(r3.supf_stats .>= 0) && all(0 .<= r3.supf_pvalues .<= 1)
        if !isempty(r3.sequential_stats)
            @test all(r3.sequential_stats .>= 0) && all(0 .<= r3.sequential_pvalues .<= 1)
        end

        rng = Random.Xoshiro(333)
        y4 = vcat(fill(2.0, 50), fill(5.0, 50)) + randn(rng, 100) * 0.5
        s = sprint(show, test_bai_perron(y4, ones(100, 1); max_breaks=2))
        @test occursin("Bai-Perron", s) && occursin("Observations", s)

        rng = Random.Xoshiro(55443)
        y_bp = vcat(2.0 * ones(50), 5.0 * ones(50)) + 0.5 * randn(rng, 100)
        res_bp = test_bai_perron(y_bp, ones(100, 1); max_breaks=3)
        for (lo, hi) in res_bp.break_cis
            @test 1 <= lo < hi <= 100
        end
    end

    @testset "T086: Bai-Perron q-indexed p-values" begin
        MEM = MacroEconometricModels
        p_q1 = MEM._baiperron_pvalue(10.0, 1, 1, 0.15, :supf)
        p_q3 = MEM._baiperron_pvalue(10.0, 1, 3, 0.15, :supf)
        @test p_q1 < 0.05 && p_q3 > 0.05 && p_q1 < p_q3

        supf = MEM.BAIPERRON_SUPF_CV_Q[0.15]
        for (lvl, p_expect) in ((0.10, 0.10), (0.05, 0.05), (0.025, 0.025))
            for q in (1, 2, 5), l in (1, 3)
                @test MEM._baiperron_pvalue(supf[lvl][q, l], l, q, 0.15, :supf) ≈ p_expect atol = 1e-10
            end
        end
        @test MEM._baiperron_pvalue(supf[0.01][2, 2], 2, 2, 0.15, :supf) ≈ 0.01 atol = 1e-10

        @test MEM._baiperron_pvalue(9.0, 1, 1, 0.15, :supf) != MEM._baiperron_pvalue(9.0, 1, 1, 0.05, :supf)
        @test_throws ArgumentError MEM._baiperron_pvalue(9.0, 1, 11, 0.15, :supf)
        @test isnan(MEM._baiperron_pvalue(9.0, 4, 1, 0.25, :supf))

        rng = Random.Xoshiro(18501)
        n = 200
        x = randn(rng, n)
        y = vcat(0.5 .+ 0.3 .* x[1:100], 2.5 .+ 0.3 .* x[101:200]) .+ 0.4 .* randn(rng, n)
        X = hcat(ones(n), x)
        r = test_bai_perron(y, X; max_breaks=3)
        @test r.supf_pvalues[1] ≈ MEM._baiperron_pvalue(r.supf_stats[1], 1, 2, 0.15, :supf) atol = 1e-12
        @test r.n_breaks >= 1
        @test_throws ArgumentError test_bai_perron(y, hcat(ones(n), randn(rng, n, 10)); max_breaks=1)
    end

    @testset "TC-C08, TC-H03 & M-07: k=4 unscaled sup-F, conditional seq-F, Picard CIs & BIC/LWZ" begin
        MEM = MacroEconometricModels

        # (1) TC-C08: k=4 regression with single break — unscaled sup-F(1) matches exact
        #     Bai-Perron (1998) eq. (10) ((n - 2k) * (SSR_0 - SSR_1) / SSR_1, NOT divided
        #     by k=4!) and rejects decisively.
        rng = Random.Xoshiro(18801)
        n, k = 200, 4
        X4 = hcat(ones(n), randn(rng, n, k - 1))
        y4 = X4 * [1.0, 0.5, -0.5, 0.2] + 0.5 * randn(rng, n)
        y4[101:end] .+= X4[101:end, 2] .* 2.0
        r4 = test_bai_perron(y4, X4; max_breaks=2, trimming=0.15)
        r4_1 = test_bai_perron(y4, X4; max_breaks=1, trimming=0.15)
        tb1 = r4_1.break_dates[1]
        h = max(k + 1, ceil(Int, 0.15 * n))
        _ssr(s, e) = let Xs = X4[s:e, :], ys = y4[s:e]; sum(abs2, ys - Xs * (Xs \ ys)); end
        ssr_0 = _ssr(1, n)
        ssr_1 = _ssr(1, tb1) + _ssr(tb1 + 1, n)
        supf1_hand = (n - 2 * k) * (ssr_0 - ssr_1) / ssr_1
        @test r4.supf_stats[1] ≈ supf1_hand atol=1e-7
        @test r4.supf_stats[1] > 2.0 * (supf1_hand / k)
        @test r4.supf_pvalues[1] < 0.01
        @test r4.n_breaks >= 1

        # (2) TC-C08: Conditional sequential sup-F(2|1) holds break-1 fixed
        best_cond = Inf
        for (s_i, e_i) in ((1, tb1), (tb1 + 1, n))
            (e_i - s_i + 1) >= 2 * h || continue
            other = ssr_1 - _ssr(s_i, e_i)
            for tau in (s_i + h - 1):(e_i - h)
                best_cond = min(best_cond, other + _ssr(s_i, tau) + _ssr(tau + 1, e_i))
            end
        end
        seq_hand = (ssr_1 - best_cond) / (best_cond / (n - 3 * k))
        @test r4.sequential_stats[1] ≈ seq_hand atol=1e-7

        # (3) M-07: BIC penalty includes m break dates: p* = (m+1)*k + m
        @test r4.bic_values[1] ≈ n * log(ssr_0 / n) + k * log(n) atol=1e-9
        @test r4.bic_values[2] ≈ n * log(ssr_1 / n) + (2 * k + 1) * log(n) atol=1e-9

        # (4) TC-H03: Exact symmetric Picard (1985) / Bai (1997) quantiles
        @test MEM._bai_picard_quantile(0.68) ≈ 2.930 atol=0.02
        @test MEM._bai_picard_quantile(0.90) ≈ 7.687 atol=0.02
        @test MEM._bai_picard_quantile(0.95) ≈ 11.033 atol=0.02
        @test MEM._bai_picard_quantile(0.99) ≈ 19.767 atol=0.03

        # Compact MC 95% break-date CI coverage (old buggy z^2=3.841 gave ~71.5%)
        rng = Random.Xoshiro(18803)
        covered = 0
        R_ci = 100
        X1 = ones(120, 1)
        for _ in 1:R_ci
            yc = vcat(zeros(60), fill(1.2, 60)) .+ randn(rng, 120)
            rc = test_bai_perron(yc, X1; max_breaks=1, trimming=0.15, conf_level=0.95)
            if rc.n_breaks == 1
                lo, hi = rc.break_cis[1]
                (lo <= 60 <= hi) && (covered += 1)
            end
        end
        @test covered >= 85

        # (5) L-14: NaN & invalid trimming validation
        y_nan = copy(y4); y_nan[3] = NaN
        @test_throws DataValidationError test_bai_perron(y_nan, X4)
        @test_throws ArgumentError test_bai_perron(y4, X4; trimming=0.55)
    end

    @testset "W4 (C2, C7, I7): HANSEN_ANDREWS_CV p=2..10, continuous BP p-values & Givens-QR exactness" begin
        MEM = MacroEconometricModels
        # C2: HANSEN_ANDREWS_CV matches Andrews (1993/2003, π₀=0.15) & is strictly increasing in p
        for p in 1:10
            cv_p = MEM.HANSEN_ANDREWS_CV[p]
            @test cv_p[10] < cv_p[5] < cv_p[1]
            if p >= 2
                @test cv_p[5] > MEM.HANSEN_ANDREWS_CV[p - 1][5]
                @test isapprox(MEM._andrews_pvalue(cv_p[5], p, :sup, Float64; trimming=0.15), 0.05; atol=0.005)
                @test isapprox(MEM._andrews_pvalue(cv_p[1], p, :sup, Float64; trimming=0.15), 0.01; atol=0.003)
                @test isapprox(MEM._andrews_pvalue(cv_p[10], p, :sup, Float64; trimming=0.15), 0.10; atol=0.008)
            end
        end

        # C7: Continuous _baiperron_pvalue (no 0.01 -> 0.001 jump or flat 0.20 ceiling)
        supf15 = MEM.BAIPERRON_SUPF_CV_Q[0.15]
        c1 = supf15[0.01][1, 1]
        c10 = supf15[0.10][1, 1]
        @test 0.0 < MEM._baiperron_pvalue(c1 + 1.0, 1, 1, 0.15, :supf) < 0.01
        @test MEM._baiperron_pvalue(c1 + 0.01, 1, 1, 0.15, :supf) > 0.005
        @test MEM._baiperron_pvalue(0.0, 1, 1, 0.15, :supf) == 1.0
        @test MEM._baiperron_pvalue(c10 * 0.2, 1, 1, 0.15, :supf) > 0.50
        bp_ps = [MEM._baiperron_pvalue(s, 1, 1, 0.15, :supf) for s in 0.0:0.5:(c1 + 3.0)]
        @test all(diff(bp_ps) .< 0)

        # I7: O(n^2 k^2) Givens-QR segment SSR matches naive OLS segment-by-segment to machine precision
        rng = Xoshiro(18999)
        n_qr, k_qr = 60, 4
        X_qr = hcat(ones(n_qr), randn(rng, n_qr, k_qr - 1))
        y_qr = X_qr * [1.0, -0.5, 0.3, 0.8] + 0.4 * randn(rng, n_qr)
        h_qr = 8
        S_qr = MEM._compute_segment_ssr(y_qr, X_qr, n_qr, k_qr, h_qr)
        max_err = 0.0
        for i in 1:(n_qr - h_qr + 1), j in (i + h_qr - 1):n_qr
            Xs = X_qr[i:j, :]; ys = y_qr[i:j]
            ssr_naive = sum(abs2, ys - Xs * (Xs \ ys))
            max_err = max(max_err, abs(S_qr[i, j] - ssr_naive))
        end
        @test max_err < 1e-10
    end

    @testset "#1118/#1124: Calendar break-date formatting & fixed-decimal _fmt cells" begin
        rng = Xoshiro(19118)
        n_cal = 100
        X_cal = ones(n_cal, 1)
        y_cal = vcat(zeros(50), fill(6.0, 50)) .+ 0.25 .* randn(rng, n_cal)
        cal_dates = [string(1950 + (t - 1) ÷ 4, "Q", ((t - 1) % 4) + 1) for t in 1:n_cal]

        r_and = test_andrews(y_cal, X_cal; test=:supwald, dates=cal_dates)
        idx_a = r_and.break_index
        for be in (:text, :latex, :html)
            sa = with_display_backend(be) do
                sprint(io -> report(io, r_and))
            end
            @test occursin("$(cal_dates[idx_a]) (obs $idx_a)", sa)
            @test !occursin(r"\d(?:\.\d+)?[eE][-+]?\d+", sa)
            @test !occursin(r"-0\.0+(?![0-9])", sa)
            @test !occursin(" 0.0 ", sa)
        end

        r_bp = test_bai_perron(y_cal, X_cal; max_breaks=2, dates=cal_dates)
        @test r_bp.n_breaks >= 1
        @test any(idx -> abs(idx - 50) <= 1, r_bp.break_dates)
        for be in (:text, :latex, :html)
            sb = with_display_backend(be) do
                sprint(io -> report(io, r_bp))
            end
            for k in 1:r_bp.n_breaks
                idx_b = r_bp.break_dates[k]
                lo_b, hi_b = r_bp.break_cis[k]
                @test occursin("$(cal_dates[idx_b]) (obs $idx_b)", sb)
                @test occursin("[$(cal_dates[lo_b]) (obs $lo_b), $(cal_dates[hi_b]) (obs $hi_b)]", sb)
            end
            @test !occursin(r"\d(?:\.\d+)?[eE][-+]?\d+", sb)
            @test !occursin(r"-0\.0+(?![0-9])", sb)
            @test !occursin(" 0.0 ", sb)
        end
    end

    @testset "Mixed-scale column equilibration (1e12)" begin
        rng = Xoshiro(14099)
        n_ms = 120
        x_ms = randn(rng, n_ms)
        X1 = hcat(ones(n_ms), x_ms)
        X_big = hcat(ones(n_ms), 1e12 .* x_ms)
        y_ms = vcat(1.0 .+ 2.0 .* x_ms[1:60], 4.0 .- 1.0 .* x_ms[61:120]) .+ 0.3 .* randn(rng, n_ms)

        r_and1 = test_andrews(y_ms, X1; test=:supwald)
        r_and2 = test_andrews(y_ms, X_big; test=:supwald)
        @test r_and2.break_index == r_and1.break_index
        @test r_and2.statistic ≈ r_and1.statistic atol=1e-8
        @test r_and2.pvalue ≈ r_and1.pvalue atol=1e-8

        r_bp1 = test_bai_perron(y_ms, X1; max_breaks=2)
        r_bp2 = test_bai_perron(y_ms, X_big; max_breaks=2)
        @test r_bp2.n_breaks == r_bp1.n_breaks
        @test r_bp2.break_dates == r_bp1.break_dates
        @test r_bp2.supf_stats ≈ r_bp1.supf_stats atol=1e-8
        for i in 1:(r_bp1.n_breaks + 1)
            @test r_bp2.regime_coefs[i][1] ≈ r_bp1.regime_coefs[i][1] atol=1e-8
            @test r_bp2.regime_coefs[i][2] ≈ r_bp1.regime_coefs[i][2] * 1e-12 rtol=1e-8
            @test r_bp2.regime_ses[i][1] ≈ r_bp1.regime_ses[i][1] rtol=1e-8
            @test r_bp2.regime_ses[i][2] ≈ r_bp1.regime_ses[i][2] * 1e-12 rtol=1e-8
        end
    end
end
