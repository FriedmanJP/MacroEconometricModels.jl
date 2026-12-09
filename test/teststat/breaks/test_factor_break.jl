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

@testset "Factor Model Structural Break Tests" begin

    @testset "FactorBreakResult construction" begin
        r = FactorBreakResult(4.5, 0.01, 50, :breitung_eickmeier, 3, 200, 20)
        @test r isa FactorBreakResult{Float64}
        @test r.statistic == 4.5 && r.break_date == 50
        @test r.method == :breitung_eickmeier
        @test r.n_factors == 3 && r.n_vars == 20
        @test StatsAPI.nobs(r) == 200
        @test StatsAPI.pvalue(r) == 0.01
        @test StatsAPI.dof(r) == 3

        r2 = FactorBreakResult(3.2, 0.05, nothing, :chen_dolado_gonzalo, 2, 100, 15)
        @test r2.break_date === nothing && r2.method == :chen_dolado_gonzalo
        @test r2.series_statistics === nothing && r2.series_break_dates === nothing

        r3 = FactorBreakResult{Float64}(4.5, 0.01, 50, :breitung_eickmeier, 3, 200, 3,
                                        [7.0, 12.5, 6.1], [48, 51, 60])
        @test r3.series_statistics == [7.0, 12.5, 6.1]
        @test r3.series_break_dates == [48, 51, 60]
    end

    @testset "Core methods: Breitung-Eickmeier, Chen-Dolado-Gonzalo, Han-Inoue" begin
        rng = Random.Xoshiro(42)
        T_obs, N = 100, 20
        X = randn(rng, T_obs, N)

        r_be = test_factor_break(X, 2; method=:breitung_eickmeier)
        @test r_be isa FactorBreakResult{Float64}
        @test r_be.method == :breitung_eickmeier
        @test r_be.n_factors == 2 && r_be.nobs == T_obs && r_be.n_vars == N
        @test 0.0 <= r_be.pvalue <= 1.0 && r_be.break_date isa Int

        # CDG without r and with r
        r_cdg = test_factor_break(X; method=:chen_dolado_gonzalo)
        @test r_cdg isa FactorBreakResult{Float64} && r_cdg.method == :chen_dolado_gonzalo
        r_cdg2 = test_factor_break(X, 3; method=:chen_dolado_gonzalo)
        @test r_cdg2 isa FactorBreakResult{Float64} && r_cdg2.method == :chen_dolado_gonzalo

        # Han-Inoue + per-series diagnostics (#606) + reproducibility (#605)
        r_hi = test_factor_break(X, 2; method=:han_inoue)
        @test r_hi isa FactorBreakResult{Float64} && r_hi.method == :han_inoue
        @test r_hi.break_date isa Int && 0.0 <= r_hi.pvalue <= 1.0
        @test length(r_hi.series_statistics) == N && length(r_hi.series_break_dates) == N
        @test all(r_hi.series_statistics .>= 0)
        @test all(d -> 1 <= d <= T_obs, r_hi.series_break_dates)
        @test test_factor_break(X, 2; method=:han_inoue).pvalue == r_hi.pvalue
        p_alt = test_factor_break(X, 2; method=:han_inoue, nsim=500, nboot=999, seed=99).pvalue
        @test 0.0 < p_alt <= 1.0
    end

    @testset "FactorModel dispatch, Float64 fallbacks & error handling" begin
        rng = Random.Xoshiro(3004)
        X = randn(rng, 100, 20)
        fm = estimate_factors(X, 2)
        for method in (:breitung_eickmeier, :han_inoue)
            res = test_factor_break(fm; method=method)
            @test res isa FactorBreakResult{Float64} && res.method == method
        end

        X_int = round.(Int, randn(Random.Xoshiro(3005), 80, 20) .* 10)
        @test test_factor_break(X_int, 2; method=:breitung_eickmeier) isa FactorBreakResult{Float64}
        @test test_factor_break(X_int; method=:chen_dolado_gonzalo) isa FactorBreakResult{Float64}

        # Matrix-only dispatch error for methods requiring r
        @test_throws ArgumentError test_factor_break(X; method=:breitung_eickmeier)
        @test_throws ArgumentError test_factor_break(X; method=:han_inoue)

        # Error handling
        @test_throws ArgumentError test_factor_break(randn(Random.Xoshiro(1458), 10, 5), 2)
        @test_throws ArgumentError test_factor_break(randn(Random.Xoshiro(1459), 100, 20), 2; method=:invalid)
        @test_throws ArgumentError test_factor_break(randn(Random.Xoshiro(1460), 100, 20); method=:invalid)
    end

    @testset "Internal helpers: _be_sup_lm_path, _hi_null_paths, _sup_lm_hac, _cdg_select_r" begin
        rng = Random.Xoshiro(3009)
        X = randn(rng, 120, 15)
        fm = estimate_factors(X, 2; standardize=true)
        F = fm.factors
        Xs = MacroEconometricModels._standardize(X)
        Lam = Xs' * F * MacroEconometricModels.robust_inv(F' * F)
        E = Xs - F * Lam'
        s2 = vec(sum(abs2, E; dims=1)) ./ 120

        sup, dates, pooled, paths = MacroEconometricModels._be_sup_lm_path(F, E, s2, 18, 102)
        @test length(sup) == 15 && length(dates) == 15
        @test length(pooled) == 102 - 18 + 1
        @test all(sup .>= 0) && all(d -> 18 <= d <= 102, dates)
        @test maximum(pooled) <= sum(sup) + 1e-8
        @test size(paths) == (102 - 18 + 1, 15)
        @test vec(maximum(paths; dims=1)) ≈ sup
        @test vec(sum(paths; dims=2)) ≈ pooled

        pool = MacroEconometricModels._be_null_pool(F, 18, 102, 200, Random.Xoshiro(7))
        @test length(pool) == 200 && all(pool .> 0)
        @test MacroEconometricModels._be_pooled_pvalue(1e6, pool, 15, Random.Xoshiro(8), 200) < 0.01
        @test MacroEconometricModels._be_pooled_pvalue(0.0, pool, 15, Random.Xoshiro(8), 200) ≈ 1.0

        # _hi_null_paths / _hi_pooled_sups (#605)
        hi_paths = MacroEconometricModels._hi_null_paths(F, 18, 102, 150, Random.Xoshiro(7))
        @test size(hi_paths) == (102 - 18 + 1, 150) && all(hi_paths .>= 0)
        hi_pool = MacroEconometricModels._hi_pooled_sups(hi_paths, 15, Random.Xoshiro(8), 300)
        @test length(hi_pool) == 300 && all(hi_pool .> 0)
        @test maximum(hi_pool) <= 15 * maximum(hi_paths) + 1e-8

        # _sup_lm_hac / _cdg_select_r
        rng = Random.Xoshiro(3010)
        n = 150
        Z = hcat(ones(n), randn(rng, n, 2))
        y = Z * [1.0, 0.5, -0.5] + randn(rng, n)
        stat_stable, bd = MacroEconometricModels._sup_lm_hac(y, Z, 0.15)
        @test stat_stable >= 0 && bd isa Int && 22 <= bd <= 128

        y_brk = copy(y); y_brk[76:end] .+= Z[76:end, 2] .* 6.0
        stat_brk, bd_brk = MacroEconometricModels._sup_lm_hac(y_brk, Z, 0.15)
        @test stat_brk > stat_stable && abs(bd_brk - 75) <= 15
        @test MacroEconometricModels._sup_lm_hac(y[1:5], Z[1:5, :], 0.15) == (0.0, nothing)

        r_sel = MacroEconometricModels._cdg_select_r(randn(Random.Xoshiro(3011), 100, 9))
        @test 1 <= r_sel <= 3
    end

    @testset "Show method: all conclusion branches & per-series table (#606)" begin
        rng = Random.Xoshiro(3011)
        X = randn(rng, 100, 25)

        result_be = test_factor_break(X, 2; method=:breitung_eickmeier)
        s = sprint(show, result_be)
        @test occursin("Factor Model Structural Break", s)
        @test occursin("Breitung-Eickmeier", s)
        @test occursin("Break date", s) || occursin("Fail to reject", s)
        @test occursin("Largest per-series break statistics", s)

        result_cdg = test_factor_break(X; method=:chen_dolado_gonzalo)
        s2 = sprint(show, result_cdg)
        @test occursin("Chen-Dolado-Gonzalo", s2)
        @test !occursin("Largest per-series break statistics", s2)

        result_hi = test_factor_break(X, 2; method=:han_inoue)
        s3 = sprint(show, result_hi)
        @test occursin("Han-Inoue", s3) && occursin("Largest per-series break statistics", s3)

        result_nothing = FactorBreakResult(0.0, 1.0, nothing, :chen_dolado_gonzalo, 2, 100, 25)
        s4 = sprint(show, result_nothing)
        @test occursin("Fail to reject", s4) && !occursin("Break date", s4)

        result_rej_nobd = FactorBreakResult(100.0, 0.001, nothing, :breitung_eickmeier, 2, 100, 25)
        s5 = sprint(show, result_rej_nobd)
        @test occursin("Reject", s5) && !occursin("observation", s5)
    end

    @testset "Calibration on stable vs broken panels (#583)" begin
        function _break_panel(rng; T_obs=300, N=60, r=3, brk=nothing, nb=N ÷ 2)
            F = zeros(T_obs, r)
            for j in 1:r
                f = 0.0
                for t in 1:T_obs
                    f = 0.7 * f + randn(rng)
                    F[t, j] = f
                end
            end
            Lam = randn(rng, N, r)
            E = randn(rng, T_obs, N)
            X = F * Lam' + E
            if brk !== nothing
                Lam2 = copy(Lam)
                Lam2[1:nb, :] .= -Lam[1:nb, :]
                X[(brk+1):end, :] = F[(brk+1):end, :] * Lam2' + E[(brk+1):end, :]
            end
            return X
        end

        stable = [_break_panel(Random.Xoshiro(583_000 + s)) for s in 1:8]
        broken = [_break_panel(Random.Xoshiro(583_100 + s); brk=150) for s in 1:8]

        for method in (:breitung_eickmeier, :chen_dolado_gonzalo, :han_inoue)
            n_rej = count(test_factor_break(X, 3; method=method).pvalue < 0.05 for X in stable)
            @test n_rej <= 3
        end

        for method in (:breitung_eickmeier, :han_inoue)
            results = [test_factor_break(X, 3; method=method) for X in broken]
            @test all(r -> r.pvalue < 0.05, results)
            @test all(r -> abs(r.break_date - 150) <= 30, results)
        end

        sparse_broken = [_break_panel(Random.Xoshiro(583_200 + s); brk=150, nb=6) for s in 1:4]
        for X in sparse_broken
            res = test_factor_break(X, 3; method=:breitung_eickmeier)
            @test sort(partialsortperm(res.series_statistics, 1:6; rev=true)) == 1:6
        end
        r_hi = test_factor_break(sparse_broken[1], 3; method=:han_inoue)
        r_be = test_factor_break(sparse_broken[1], 3; method=:breitung_eickmeier)
        @test r_hi.series_statistics ≈ r_be.series_statistics
        @test r_hi.series_break_dates == r_be.series_break_dates

        cdg = [test_factor_break(X, 3; method=:chen_dolado_gonzalo) for X in broken]
        @test count(r -> r.pvalue < 0.05, cdg) >= 4

        p1 = test_factor_break(stable[1], 3; method=:breitung_eickmeier).pvalue
        p2 = test_factor_break(stable[1], 3; method=:breitung_eickmeier).pvalue
        @test p1 == p2
        p_alt = test_factor_break(stable[1], 3; method=:breitung_eickmeier, nsim=500, seed=99).pvalue
        @test (p_alt < 0.05) == (p1 < 0.05)
    end
end
