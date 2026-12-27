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

        # Han-Inoue (2015) HAC factor second-moment test (TC-H05)
        r_hi = test_factor_break(X, 2; method=:han_inoue)
        @test r_hi isa FactorBreakResult{Float64} && r_hi.method == :han_inoue
        @test r_hi.break_date isa Int && 0.0 <= r_hi.pvalue <= 1.0
        @test r_hi.series_statistics === nothing && r_hi.series_break_dates === nothing
        @test test_factor_break(X, 2; method=:han_inoue).pvalue == r_hi.pvalue
        @test test_factor_break(X, 2; method=:han_inoue).statistic == r_hi.statistic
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

    @testset "Internal helpers: _be_sup_lm_path, _sup_lm_hac, _cdg_select_r" begin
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
        @test occursin("Han-Inoue", s3) && !occursin("Largest per-series break statistics", s3)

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

        results_be = [test_factor_break(X, 3; method=:breitung_eickmeier) for X in broken]
        @test all(r -> r.pvalue < 0.05, results_be)
        @test all(r -> abs(r.break_date - 150) <= 30, results_be)

        results_hi = [test_factor_break(X, 3; method=:han_inoue) for X in broken]
        @test count(r -> r.pvalue < 0.05, results_hi) >= 5
        @test all(r -> r.pvalue < 0.10, results_hi)
        @test count(r -> abs(r.break_date - 150) <= 45, results_hi) >= 6

        sparse_broken = [_break_panel(Random.Xoshiro(583_200 + s); brk=150, nb=6) for s in 1:4]
        for X in sparse_broken
            res = test_factor_break(X, 3; method=:breitung_eickmeier)
            @test sort(partialsortperm(res.series_statistics, 1:6; rev=true)) == 1:6
        end
        r_hi = test_factor_break(sparse_broken[1], 3; method=:han_inoue)
        @test r_hi.series_statistics === nothing && r_hi.series_break_dates === nothing

        cdg = [test_factor_break(X, 3; method=:chen_dolado_gonzalo) for X in broken]
        @test count(r -> r.pvalue < 0.05, cdg) >= 4

        p1 = test_factor_break(stable[1], 3; method=:breitung_eickmeier).pvalue
        p2 = test_factor_break(stable[1], 3; method=:breitung_eickmeier).pvalue
        @test p1 == p2
        p_alt = test_factor_break(stable[1], 3; method=:breitung_eickmeier, nsim=500, seed=99).pvalue
        @test (p_alt < 0.05) == (p1 < 0.05)
    end

    @testset "TC-H05 & M-08: Han-Inoue HAC robustness under AR(1) errors & trimming forwarding" begin
        # (1) Stable panel with serially correlated AR(1) idiosyncratic errors (ρ = 0.6):
        #     genuine Han & Inoue (2015) HAC second-moment test keeps size near nominal
        #     (old i.i.d. Breitung-Eickmeier clone falsely rejected ~100%!).
        rng = Random.Xoshiro(201501)
        rej_ar = 0
        for _ in 1:50
            T_ar, N_ar, r_ar = 200, 30, 2
            F = zeros(T_ar, r_ar)
            for t in 2:T_ar; F[t, :] .= 0.5 .* F[t-1, :] .+ randn(rng, r_ar); end
            E = zeros(T_ar, N_ar)
            for t in 2:T_ar; E[t, :] .= 0.6 .* E[t-1, :] .+ randn(rng, N_ar); end
            Lam = randn(rng, N_ar, r_ar)
            X_ar = F * Lam' + E
            test_factor_break(X_ar, r_ar; method=:han_inoue).pvalue < 0.05 && (rej_ar += 1)
        end
        @test rej_ar <= 8

        # (2) Power on full loading rotation/replacement break
        rng = Random.Xoshiro(201502)
        pow_hi = 0
        for _ in 1:15
            T_p, N_p, r_p = 200, 30, 2
            F = zeros(T_p, r_p)
            for t in 2:T_p; F[t, :] .= 0.5 .* F[t-1, :] .+ randn(rng, r_p); end
            E = randn(rng, T_p, N_p)
            Lam1 = randn(rng, N_p, r_p)
            Lam2 = randn(rng, N_p, r_p)
            X_p = vcat(F[1:100, :] * Lam1', F[101:end, :] * Lam2') + E
            test_factor_break(X_p, r_p; method=:han_inoue).pvalue < 0.05 && (pow_hi += 1)
        end
        @test pow_hi >= 13

        # (3) M-08: trimming kwarg forwarded to CDG and Han-Inoue
        X_tr = randn(Random.Xoshiro(201503), 120, 20)
        for meth in (:han_inoue, :chen_dolado_gonzalo)
            r_t25 = test_factor_break(X_tr, 2; method=meth, trimming=0.25)
            r_t10 = test_factor_break(X_tr, 2; method=meth, trimming=0.10)
            @test 30 <= r_t25.break_date <= 90
            @test r_t25.pvalue != r_t10.pvalue
        end

        # (4) L-14: NaN & invalid trimming guards
        X_nan = copy(X_tr); X_nan[5, 3] = NaN
        @test_throws DataValidationError test_factor_break(X_nan, 2; method=:han_inoue)
        @test_throws DataValidationError test_factor_break(X_nan; method=:chen_dolado_gonzalo)
        @test_throws ArgumentError test_factor_break(X_tr, 2; method=:han_inoue, trimming=0.6)
        @test_throws ArgumentError test_factor_break(X_tr, 2; method=:chen_dolado_gonzalo, trimming=0.0)

        # (5) W4 (H3): Han-Inoue honors explicit nsim / nboot / seed reproducibly
        r_hi_an = test_factor_break(X_tr, 2; method=:han_inoue)
        r_hi_s1 = test_factor_break(X_tr, 2; method=:han_inoue, nsim=200, seed=42)
        r_hi_s2 = test_factor_break(X_tr, 2; method=:han_inoue, nsim=200, seed=42)
        r_hi_s3 = test_factor_break(X_tr, 2; method=:han_inoue, nsim=200, seed=99)
        r_hi_nb = test_factor_break(X_tr, 2; method=:han_inoue, nboot=200, seed=42)
        @test r_hi_s1.statistic ≈ r_hi_an.statistic atol=1e-12
        @test r_hi_s1.pvalue == r_hi_s2.pvalue
        @test r_hi_nb.pvalue == r_hi_s1.pvalue
        @test 0.0 < r_hi_s1.pvalue <= 1.0 && 0.0 < r_hi_s3.pvalue <= 1.0
        @test r_hi_s1.pvalue != r_hi_an.pvalue || r_hi_s3.pvalue != r_hi_an.pvalue
        # EMP-145: nsim=0 selects analytic Andrews distribution; negative nsim throws
        r_hi_ns0 = test_factor_break(X_tr, 2; method=:han_inoue, nsim=0)
        @test r_hi_ns0.statistic == r_hi_an.statistic
        @test r_hi_ns0.pvalue == r_hi_an.pvalue
        r_hi_ns0s = test_factor_break(X_tr, 2; method=:han_inoue, nsim=0, seed=42)
        @test r_hi_ns0s.pvalue == r_hi_an.pvalue
        @test_throws ArgumentError test_factor_break(X_tr, 2; method=:han_inoue, nsim=-1)
        # EMP-145: CDG & BE accept seed=nothing/Int and rng uniformly
        r_cdg_ref = test_factor_break(X_tr, 2; method=:chen_dolado_gonzalo)
        r_cdg_sd = test_factor_break(X_tr, 2; method=:chen_dolado_gonzalo, seed=42, nsim=0, nboot=50)
        r_cdg_nor = test_factor_break(X_tr; method=:chen_dolado_gonzalo, seed=42, rng=Xoshiro(7))
        @test r_cdg_sd.statistic == r_cdg_ref.statistic
        @test r_cdg_sd.pvalue == r_cdg_ref.pvalue
        @test r_cdg_nor isa FactorBreakResult{Float64}
        r_be_rng = test_factor_break(X_tr, 2; method=:breitung_eickmeier, nsim=100, nboot=100, rng=Xoshiro(42))
        r_be_sd = test_factor_break(X_tr, 2; method=:breitung_eickmeier, nsim=100, nboot=100, seed=42)
        @test r_be_rng.pvalue == r_be_sd.pvalue
    end

    @testset "Zero-mean pure-scale panel: r_ICk == 0 guards in CDG & test_qfm_spanning" begin
        rng = Xoshiro(111001)
        T_obs, N = 150, 40
        g = 0.2 .+ 1.9 .* Float64.(rand(rng, T_obs) .> 0.5)
        lam = 0.6 .+ 0.8 .* rand(rng, N)
        X_scale = (g * lam') .* randn(rng, T_obs, N)

        # Zero conditional-mean factors => Bai-Ng selects r_ICk == 0
        ic_std = select_factors(X_scale, 4)
        ic_raw = select_factors(X_scale, 4; standardize=false)
        @test ic_std.r_IC2 == 0
        @test ic_raw.r_IC1 == 0 && ic_raw.r_IC2 == 0 && ic_raw.r_IC3 == 0

        # _cdg_select_r minimizes IC2 over r >= 1 and avoids r = 0 in CDG break test
        ic_cdg = select_factors(X_scale, clamp(floor(Int, sqrt(min(T_obs, N))), 1, 10))
        r_cdg_sel = MacroEconometricModels._cdg_select_r(X_scale)
        @test r_cdg_sel == argmin(ic_cdg.IC2) && 1 <= r_cdg_sel <= 6
        r_cdg_scale = test_factor_break(X_scale; method=:chen_dolado_gonzalo)
        @test r_cdg_scale isa FactorBreakResult{Float64} && r_cdg_scale.n_factors == r_cdg_sel

        # Pure scale quantile factor at tau = 0.9 is recovered and flagged unspanned by r_pca = :auto
        qfm = estimate_qfm(X_scale, 1, 0.9; init=:quantile_svd, n_starts=2, seed=42)
        @test cor(vec(qfm.factors), g)^2 > 0.70

        for (crit, ic_vec) in ((:ic1, ic_raw.IC1), (:ic2, ic_raw.IC2), (:ic3, ic_raw.IC3))
            res = test_qfm_spanning(qfm, X_scale; r_pca=:auto, r_max=4, criterion=crit)
            @test res isa QFMSpanningResult{Float64}
            @test res.r_pca == argmin(ic_vec) && 1 <= res.r_pca <= 4
            @test res.ols_r2[1][1] < 0.25
            @test any(any, res.unspanned) && res.unspanned[1][1]
        end

        res_std = test_qfm_spanning(qfm, X_scale; r_pca=:auto, r_max=4, standardize=true)
        @test res_std.r_pca == argmin(ic_std.IC2) && res_std.ols_r2[1][1] < 0.25
        @test any(any, res_std.unspanned) && res_std.unspanned[1][1]
    end
end
