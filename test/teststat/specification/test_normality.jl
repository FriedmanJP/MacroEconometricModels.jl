# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using Random
using LinearAlgebra
using Distributions
using StatsAPI: pvalue

@testset "Multivariate Normality Tests" begin
    rng = Random.Xoshiro(12345)

    # Generate Gaussian data (should not reject)
    n_obs, k = 500, 3
    Y_gauss = randn(rng, n_obs + 2, k)
    model_gauss = estimate_var(Y_gauss, 2)

    # Generate non-Gaussian data (t-distributed, should reject)
    Y_nong = rand(rng, TDist(3), n_obs + 2, k)
    model_nong = estimate_var(Y_nong, 2)

    @testset "Jarque-Bera Multivariate" begin
        r = test_jarque_bera(model_gauss)
        @test r isa NormalityTestResult{Float64}
        @test r.test_name == :jarque_bera
        @test r.n_vars == k
        @test r.n_obs == n_obs
        @test r.df == 2k
        @test r.statistic >= 0
        @test 0 <= r.pvalue <= 1
        @test r.components === nothing

        # Raw matrix dispatch
        r2 = test_jarque_bera(model_gauss.U)
        @test r2.statistic == r.statistic
    end

    @testset "Jarque-Bera Component-wise" begin
        r = test_jarque_bera(model_gauss; method=:component)
        @test r.test_name == :jarque_bera
        @test r.df == 2k
        @test r.components isa Vector{Float64}
        @test length(r.components) == k
        @test r.component_pvalues isa Vector{Float64}
        @test length(r.component_pvalues) == k
        @test all(r.components .>= 0)
        @test all(0 .<= r.component_pvalues .<= 1)
    end

    @testset "Mardia Skewness" begin
        r = test_mardia(model_gauss; type=:skewness)
        @test r.test_name == :mardia_skewness
        @test r.statistic >= 0
        @test 0 <= r.pvalue <= 1
        @test r.df == k * (k + 1) * (k + 2) ÷ 6
    end

    @testset "Mardia Kurtosis" begin
        r = test_mardia(model_gauss; type=:kurtosis)
        @test r.test_name == :mardia_kurtosis
        @test 0 <= r.pvalue <= 1
        @test r.df == 1
    end

    @testset "Mardia Combined" begin
        r = test_mardia(model_gauss; type=:both)
        @test r.test_name == :mardia_both
        @test r.statistic >= 0
        @test r.components isa Vector{Float64}
        @test length(r.components) == 2
    end

    @testset "Doornik-Hansen" begin
        r = test_doornik_hansen(model_gauss)
        @test r.test_name == :doornik_hansen
        @test r.df == 2k
        @test r.statistic >= 0
        @test 0 <= r.pvalue <= 1
        @test r.components isa Vector{Float64}
        @test length(r.components) == k
    end

    @testset "Henze-Zirkler" begin
        r = test_henze_zirkler(model_gauss)
        @test r.test_name == :henze_zirkler
        @test r.statistic >= 0
        @test 0 <= r.pvalue <= 1
        @test r.df == 0  # uses log-normal approximation

        # Raw matrix dispatch
        r2 = test_henze_zirkler(model_gauss.U)
        @test r2.statistic == r.statistic
    end

    @testset "Normality Test Suite" begin
        suite = normality_summary(model_gauss)
        @test suite isa NormalityTestSuite{Float64}
        @test length(suite.results) == 7
        @test suite.n_vars == k
        @test suite.n_obs == n_obs
        @test suite.residuals == model_gauss.U

        # Raw matrix dispatch
        suite2 = normality_summary(model_gauss.U)
        @test length(suite2.results) == 7

        # Test show method
        buf = IOBuffer()
        show(buf, suite)
        s = String(take!(buf))
        @test occursin("Normality Test Suite", s)
        @test occursin("Jarque", s)
    end

    @testset "Non-Gaussian data rejects across all 4 tests" begin
        # Heavy-tailed t(3): ALL FOUR tests must decisively reject
        @test test_jarque_bera(model_nong).pvalue < 0.01
        @test test_jarque_bera(model_nong; method=:component).pvalue < 0.01
        @test test_mardia(model_nong; type=:both).pvalue < 0.01
        @test test_doornik_hansen(model_nong).pvalue < 0.01
        @test test_henze_zirkler(model_nong).pvalue < 0.01

        # Skewed Exponential(1) (non-zero mean = 1.0): ALL FOUR tests must decisively reject
        U_exp = rand(Random.Xoshiro(12346), Exponential(1.0), 300, 3)
        @test test_jarque_bera(U_exp).pvalue < 0.01
        @test test_mardia(U_exp; type=:skewness).pvalue < 0.01
        @test test_doornik_hansen(U_exp).pvalue < 0.01
        @test test_henze_zirkler(U_exp).pvalue < 0.01
    end

    @testset "StatsAPI pvalue" begin
        r = test_jarque_bera(model_gauss)
        @test pvalue(r) == r.pvalue
    end

    @testset "Show methods" begin
        r = test_jarque_bera(model_gauss)
        buf = IOBuffer()
        show(buf, r)
        s = String(take!(buf))
        @test occursin("Normality Test", s)
        @test occursin("Statistic", s)
        @test occursin("P-value", s)
        @test occursin("H₀", s) && occursin("H₁", s)
        @test occursin("Conclusion", s)

        for (pv, star_tok, lvl_tok) in (
            (0.002, "***", "1% significance level"),
            (0.030, "**",  "5% significance level"),
            (0.075, "*",   "10% significance level"),
            (0.450, "",    "Fail to reject H₀ at 10% significance level"),
        )
            sr = sprint(show, NormalityTestResult{Float64}(:jarque_bera, 10.0, pv, 4, 2, 100, nothing, nothing))
            @test occursin(lvl_tok, sr)
            !isempty(star_tok) && @test occursin(star_tok, sr)
        end

        suite_s = sprint(show, normality_summary(model_nong))
        @test occursin("H₀", suite_s) && occursin("P-value", suite_s) && occursin("Conclusion", suite_s)
    end

    @testset "Bivariate case" begin
        Y2 = randn(rng, 200, 2)
        model2 = estimate_var(Y2, 1)
        suite2 = normality_summary(model2)
        @test length(suite2.results) == 7
        @test all(r -> r.n_vars == 2, suite2.results)
    end

    @testset "Raw matrix dispatch" begin
        U_raw = randn(Random.Xoshiro(5678), 200, 3)
        # test_mardia with raw matrix
        r_mardia = test_mardia(U_raw)
        @test r_mardia isa MacroEconometricModels.NormalityTestResult
        @test r_mardia.n_vars == 3

        # test_doornik_hansen with raw matrix
        r_dh = test_doornik_hansen(U_raw)
        @test r_dh isa MacroEconometricModels.NormalityTestResult
        @test r_dh.n_vars == 3
    end

    @testset "Large k=5 case" begin
        U_large = randn(Random.Xoshiro(5679), 200, 5)
        r_jb = test_jarque_bera(U_large)
        @test r_jb.n_vars == 5
        r_hz = test_henze_zirkler(U_large)
        @test r_hz.n_vars == 5
        @test 0 <= r_hz.pvalue <= 1
    end

    @testset "Univariate k=1 edge" begin
        U_uni = randn(Random.Xoshiro(5680), 200, 1)
        r_jb = test_jarque_bera(U_uni)
        @test r_jb.n_vars == 1
        @test r_jb.statistic >= 0
    end

    @testset "TC-C09: Exact invariances, MC null calibration (zero & non-zero mean) & guards" begin
        # (1) Pillar 2: Strict shift, positive-scale (including 1e-10/1e10), and column-permutation invariance
        rng = Random.Xoshiro(90901)
        A = [1.0 0.5 -0.3; 0.5 2.0 0.4; -0.3 0.4 1.5]
        U0 = randn(rng, 180, 3) * cholesky(Symmetric(A)).U
        U_shift = U0 .+ [12.0 -7.5 4.2]
        U_scale = U0 .* [0.01 10.0 100.0]
        U_tiny = U0 .* 1e-10
        U_huge = U0 .* 1e10
        U_perm = U0[:, [3, 1, 2]]

        for (lbl, U_alt) in (("shift", U_shift), ("scale", U_scale), ("tiny", U_tiny), ("huge", U_huge), ("perm", U_perm))
            for fn in (
                M -> test_jarque_bera(M; method=:multivariate),
                M -> test_jarque_bera(M; method=:component),
                M -> test_mardia(M; type=:skewness),
                M -> test_mardia(M; type=:kurtosis),
                M -> test_mardia(M; type=:both),
                M -> test_doornik_hansen(M),
                M -> test_henze_zirkler(M),
            )
                r0 = fn(U0)
                r1 = fn(U_alt)
                @test r0.statistic ≈ r1.statistic atol=1e-8
                @test r0.pvalue ≈ r1.pvalue atol=1e-8
            end
        end

        # Structural identities: JB multivariate == sum(component), DH == sum(component)
        r_jbm = test_jarque_bera(U0; method=:multivariate)
        r_jbc = test_jarque_bera(U0; method=:component)
        @test r_jbm.df == 6 && r_jbc.df == 6
        @test r_jbm.statistic ≈ sum(r_jbc.components) atol=1e-10
        r_dh = test_doornik_hansen(U0)
        @test r_dh.df == 6
        @test r_dh.statistic ≈ sum(r_dh.components) atol=1e-10

        # (2) Pillar 4: Compact MC null calibration on N(0, I_5) and non-zero mean N(5, I_3)
        #     (Before TC-C09 fix: DH blew up O(sqrt(n)), HZ had si2 < 0 / degenerate p,
        #      JB mixed Mardia b1/b2 with df=2k, and none demeaned raw matrices!)
        for (mu_val, k_mc, seed_mc) in ((0.0, 5, 90902), (5.0, 3, 90903))
            rng = Random.Xoshiro(seed_mc)
            R = 150
            rej = Dict(:jb => 0, :jbc => 0, :ms => 0, :mk => 0, :mb => 0, :dh => 0, :hz => 0)
            for _ in 1:R
                U = randn(rng, 150, k_mc) .+ mu_val
                r_jb = test_jarque_bera(U; method=:multivariate)
                r_jc = test_jarque_bera(U; method=:component)
                r_ms = test_mardia(U; type=:skewness)
                r_mk = test_mardia(U; type=:kurtosis)
                r_mb = test_mardia(U; type=:both)
                r_d  = test_doornik_hansen(U)
                r_h  = test_henze_zirkler(U)
                @test isfinite(r_d.statistic) && isfinite(r_h.pvalue)
                r_jb.pvalue < 0.05 && (rej[:jb] += 1)
                r_jc.pvalue < 0.05 && (rej[:jbc] += 1)
                r_ms.pvalue < 0.05 && (rej[:ms] += 1)
                r_mk.pvalue < 0.05 && (rej[:mk] += 1)
                r_mb.pvalue < 0.05 && (rej[:mb] += 1)
                r_d.pvalue  < 0.05 && (rej[:dh] += 1)
                r_h.pvalue  < 0.05 && (rej[:hz] += 1)
            end
            for (nm, cnt) in rej
                rate = cnt / R
                @test 0.005 <= rate <= 0.14
            end
        end

        # (3) Pillar 6: Validation & error guards
        U_nan = copy(U0); U_nan[5, 2] = NaN
        @test_throws DataValidationError test_jarque_bera(U_nan)
        @test_throws DataValidationError test_mardia(U_nan)
        @test_throws DataValidationError test_doornik_hansen(U_nan)
        @test_throws DataValidationError test_henze_zirkler(U_nan)
        @test_throws ArgumentError test_jarque_bera(randn(Random.Xoshiro(90909), 3, 3))
        @test_throws ArgumentError test_jarque_bera(U0; method=:bogus)
        @test_throws ArgumentError test_mardia(U0; type=:bogus)

        # (4) W4 (I7): O(T k^3) symmetric tensor skewness matches naive O(T^2) G^3 oracle exactly
        rng = Xoshiro(90977)
        for k_sk in (1, 3, 5)
            T_sk = 65
            U_sk = randn(rng, T_sk, k_sk) .+ 0.35 .* (randn(rng, T_sk, k_sk) .^ 2)
            r_sk = test_mardia(U_sk; type=:skewness)
            Uc = U_sk .- mean(U_sk; dims=1)
            S_ml = (Uc' * Uc) / T_sk
            G_mat = Uc * (S_ml \ Uc')
            b1_naive = sum(x -> x^3, G_mat) / (T_sk^2)
            @test r_sk.statistic ≈ (T_sk * b1_naive / 6.0) atol=1e-10
        end
    end
end
