# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, Random, LinearAlgebra, StatsAPI

@testset "Gregory-Hansen Cointegration Test" begin
    rng = Random.Xoshiro(99001)

    T_gh = 200
    x = cumsum(randn(rng, T_gh))
    y = vcat(1.0 .+ 0.5 .* x[1:100], 3.0 .+ 1.5 .* x[101:200]) + 0.3 .* randn(rng, T_gh)
    Y = hcat(y, x)

    # model=:C fit computed once and shared (deterministic estimator)
    gh_C = test_gregory_hansen(Y; trend=:const)

    @testset "Model C (level shift)" begin
        result = gh_C
        @test result isa GregoryHansenResult
        @test result.model == :const
        @test result.adf_break > 0
        # T159: signs only — the DGP has a SLOPE change, so level-shift-only :C is
        # misspecified and correctly fails to reject (−3.56 vs CV −4.61). :CS below
        # is the right spec and carries the rejection + break-recovery pins.
        @test isfinite(result.adf_statistic) && result.adf_statistic < 0  # T159: (see note above)
        @test isfinite(result.zt_statistic) && result.zt_statistic < 0  # T159: (see note above)
        @test isfinite(result.za_statistic) && result.za_statistic < 0  # T159: (see note above)
        @test haskey(result.adf_critical_values, 5)
        @test haskey(result.za_critical_values, 5)
        @test result.n_regressors == 1
        @test result.nobs == T_gh
    end

    @testset "Model CS (regime shift)" begin
        result = test_gregory_hansen(Y; trend=:regime_shift)
        @test result isa GregoryHansenResult
        @test result.model == :regime_shift
        # T159: :CS matches the DGP (regime shift) ⇒ decisive rejection (ADF −11.3
        # vs CV −4.95; Za −178 vs CV −47) and all three break searches land within
        # ±10 of the true t=100 (observed 96/101/100; a broken search lands at the
        # trim boundary ~30/170). No zt CV table exists ⇒ sign pin for Zt.
        @test isfinite(result.adf_statistic) && result.adf_statistic < result.adf_critical_values[5]  # T159: (see note above)
        @test isfinite(result.zt_statistic) && result.zt_statistic < 0  # T159: (see note above)
        @test isfinite(result.za_statistic) && result.za_statistic < result.za_critical_values[5]  # T159: (see note above)
        @test abs(result.adf_break - 100) <= 10
        @test abs(result.zt_break - 100) <= 10
        @test abs(result.za_break - 100) <= 10
    end

    @testset "Model CT (level + trend)" begin
        result = test_gregory_hansen(Y; trend=:const_trend)
        @test result isa GregoryHansenResult
        @test result.model == :const_trend
        # T159: sign pin only — :CT (no slope change) also misses the DGP's regime
        # shift and correctly fails to reject (−4.08 vs CV −4.99).
        @test isfinite(result.adf_statistic) && result.adf_statistic < 0
    end

    @testset "Fixed lags" begin
        result = test_gregory_hansen(Y; trend=:const, lags=2)
        @test result isa GregoryHansenResult
        @test isfinite(result.adf_statistic) && result.adf_statistic < 0   # T159: sign pin (−2.68)
    end

    @testset "BIC lag selection" begin
        result = test_gregory_hansen(Y; trend=:const, lags=:bic)
        @test result isa GregoryHansenResult
        @test isfinite(result.adf_statistic) && result.adf_statistic < 0   # T159: sign pin (−3.56)
    end

    @testset "Multiple regressors" begin
        x2 = cumsum(randn(rng, T_gh))
        Y3 = hcat(y, x, x2)
        result = test_gregory_hansen(Y3; trend=:const)
        @test result isa GregoryHansenResult
        @test result.n_regressors == 2
    end

    @testset "StatsAPI interface" begin
        result = gh_C
        @test StatsAPI.nobs(result) == T_gh
        @test StatsAPI.pvalue(result) == result.adf_pvalue
        @test StatsAPI.dof(result) == result.n_regressors
    end

    @testset "Non-Float64 input" begin
        Y_int = hcat(round.(Int, y), round.(Int, x))
        result = test_gregory_hansen(Y_int)
        @test result isa GregoryHansenResult{Float64}
    end

    @testset "show method" begin
        # EMP-144: display actual stored model labels (:const, :const_trend, :regime_shift)
        s_c = sprint(show, gh_C)
        @test occursin("Gregory-Hansen", s_c)
        @test occursin("C (level shift)", s_c)
        @test !occursin("C/S (regime shift)", s_c)

        gh_CT = test_gregory_hansen(Y; trend=:const_trend)
        s_ct = sprint(show, gh_CT)
        @test occursin("C/T (level + trend shift)", s_ct)
        @test !occursin("C/S (regime shift)", s_ct)

        gh_CS = test_gregory_hansen(Y; trend=:regime_shift)
        s_cs = sprint(show, gh_CS)
        @test occursin("C/S (regime shift)", s_cs)

        for (sym, lbl) in ((:C, "C (level shift)"), (:CT, "C/T (level + trend shift)"),
                           (:CS, "C/S (regime shift)"), (:regime_trend, "C/S/T (regime shift with trend)"))
            r_sym = GregoryHansenResult{Float64}(-5.0, 0.04, -5.0, 0.04, -40.0, 0.04,
                                                 50, 50, 50, sym, 1,
                                                 gh_C.adf_critical_values, gh_C.za_critical_values, 100)
            @test occursin(lbl, sprint(show, r_sym))
        end
    end

    @testset "TC-C06 & M-02: Z_t scale invariance, exact formula & lag criteria" begin
        # Pillar 2: Strict scale invariance (0.01*Y vs 100*Y) across models and IC lag selection
        # (Before TC-C06 fix, extra se_rho in Z_t denominator broke scale invariance by 10^4x!)
        for tr in (:const, :const_trend, :regime_shift)
            for lopt in (:aic, :bic, :hqic)
                r_lo = test_gregory_hansen(0.01 .* Y; trend=tr, lags=lopt)
                r_hi = test_gregory_hansen(100.0 .* Y; trend=tr, lags=lopt)
                @test r_lo.adf_break == r_hi.adf_break
                @test r_lo.zt_break == r_hi.zt_break
                @test r_lo.za_break == r_hi.za_break
                @test r_lo.adf_statistic ≈ r_hi.adf_statistic atol=1e-7
                @test r_lo.zt_statistic ≈ r_hi.zt_statistic atol=1e-7
                @test r_lo.za_statistic ≈ r_hi.za_statistic atol=1e-7
            end
        end

        # EMP-140/149: 1e12 scale invariance and exact-cointegration zero-residual identity
        r_big = test_gregory_hansen(1e12 .* Y; trend=:const, lags=:aic)
        @test r_big.adf_break == gh_C.adf_break
        @test r_big.adf_statistic ≈ gh_C.adf_statistic atol=1e-7
        @test r_big.zt_statistic ≈ gh_C.zt_statistic atol=1e-7
        r_exact = test_gregory_hansen(hcat(x, x); trend=:const, lags=0)
        @test r_exact.adf_statistic == -Inf
        @test r_exact.adf_pvalue == 0.0
        @test r_exact.zt_statistic == -Inf
        @test r_exact.za_statistic == -Inf

        # Independent hand-recomputation of _gh_pp_on_residuals (exact Phillips 1987 / GH 1996 Z_t)
        u_test = randn(Random.Xoshiro(99006), 120)
        for t in 2:120; u_test[t] = 0.7 * u_test[t-1] + u_test[t]; end
        zt_mod, za_mod = MacroEconometricModels._gh_pp_on_residuals(u_test, length(u_test), Float64)
        e_lag = u_test[1:end-1]
        e_curr = u_test[2:end]
        nobs_gh = length(e_lag)
        Sll = dot(e_lag, e_lag)
        rho = dot(e_lag, e_curr) / Sll
        u_ar = e_curr .- rho .* e_lag
        s2 = dot(u_ar, u_ar) / nobs_gh
        bw = floor(Int, 4.0 * (nobs_gh / 100.0)^(2 / 9))
        lam = 0.0
        for j in 1:bw
            w = 1.0 - j / (bw + 1.0)
            gam = dot(u_ar[(j+1):end], u_ar[1:(end-j)]) / nobs_gh
            lam += w * gam
        end
        omega2 = max(s2 + 2.0 * lam, s2 * 1e-6)
        se_rho = sqrt(s2 / Sll)
        t_rho = (rho - 1.0) / se_rho
        zt_hand = sqrt(s2 / omega2) * t_rho - nobs_gh * lam / (sqrt(omega2) * sqrt(Sll))
        za_hand = nobs_gh * (rho - 1.0) - nobs_gh^2 * lam / Sll
        @test zt_mod ≈ zt_hand atol=1e-10
        @test za_mod ≈ za_hand atol=1e-10
        # Verify invariance of _gh_pp_on_residuals to 1000x scaling
        zt_scaled, za_scaled = MacroEconometricModels._gh_pp_on_residuals(1000.0 .* u_test, length(u_test), Float64)
        @test zt_scaled ≈ zt_mod atol=1e-10
        @test za_scaled ≈ za_mod atol=1e-10
    end

    @testset "Error handling" begin
        @test_throws ArgumentError test_gregory_hansen(randn(rng, 50, 1))
        @test_throws ArgumentError test_gregory_hansen(Y; trend=:invalid)
        @test_throws ArgumentError test_gregory_hansen(Y; lags=:bogus)
        @test_throws ArgumentError test_gregory_hansen(Y; lags=-1)
        @test_throws ArgumentError test_gregory_hansen(Y; trim=0.5)
        @test_throws ArgumentError test_gregory_hansen(Y; max_lags=-1)
        @test_throws ArgumentError test_gregory_hansen(randn(rng, 30, 2))
        @test_throws DataValidationError test_gregory_hansen(ones(100, 2))
        @test_throws DataValidationError test_gregory_hansen(hcat(y[1:100], ones(100)))
        Y_nan = copy(Y); Y_nan[10, 1] = NaN
        @test_throws DataValidationError test_gregory_hansen(Y_nan)
    end

    @testset "W4 (C7, C8): Continuous _gh_pvalue & m > 4 clamp warning" begin
        M = MacroEconometricModels
        cv_gh = Dict{Int,Float64}(k => Float64(v) for (k, v) in M.GREGORY_HANSEN_CV[(:C, 1)][:ADF])
        @test 0.0 < M._gh_pvalue(cv_gh[1] - 1.0, cv_gh) < 0.01
        @test M._gh_pvalue(cv_gh[1], cv_gh) ≈ 0.01 atol=1e-12
        @test M._gh_pvalue(cv_gh[5], cv_gh) ≈ 0.05 atol=1e-12
        @test M._gh_pvalue(cv_gh[10], cv_gh) ≈ 0.10 atol=1e-12
        @test M._gh_pvalue(0.0, cv_gh) > 0.50
        gh_ps = [M._gh_pvalue(s, cv_gh) for s in -8.0:0.25:0.0]
        @test all(diff(gh_ps) .> 0)
        rng = Xoshiro(99008)
        Y_m5 = cumsum(randn(rng, 70, 6); dims=1)
        r_m5 = @test_logs (:warn, r"m=5") test_gregory_hansen(Y_m5; lags=0)
        @test r_m5 isa GregoryHansenResult
    end
end
