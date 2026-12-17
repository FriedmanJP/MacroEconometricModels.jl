# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, Random, StatsAPI

@testset "Fourier Unit Root Tests" begin
    rng = Random.Xoshiro(44556)

    # Stationary AR(1) with moderate persistence
    y_stat = zeros(200)
    y_stat[1] = randn(rng)
    for t in 2:200; y_stat[t] = 0.5 * y_stat[t-1] + randn(rng); end

    # Random walk (unit root)
    y_rw = cumsum(randn(rng, 200))

    # Stationary with smooth sinusoidal component
    y_smooth = zeros(200)
    for t in 1:200; y_smooth[t] = 2.0 * sin(2pi * t / 200) + randn(rng); end

    @testset "Fourier ADF Test" begin
        result = test_fourier_adf(y_stat; trend=:constant)
        @test result isa FourierADFResult
        @test result.frequency >= 1
        @test result.lags >= 0
        @test result.nobs > 0
        @test haskey(result.critical_values, 5)
        @test haskey(result.critical_values, 1)
        @test haskey(result.critical_values, 10)
        # T159: DF-type tau is negative on stationary data; the Fourier-term F is an
        # SSR ratio ≥ 0; both p-values are probabilities.
        @test isfinite(result.statistic) && result.statistic < 0
        @test isfinite(result.f_statistic) && result.f_statistic >= 0  # T159: (see note above)
        @test isfinite(result.pvalue) && 0 <= result.pvalue <= 1  # T159: (see note above)
        @test isfinite(result.f_pvalue) && 0 <= result.f_pvalue <= 1  # T159: (see note above)
        @test result.regression == :constant

        result_t = test_fourier_adf(y_rw; trend=:trend)
        @test result_t isa FourierADFResult
        @test result_t.regression == :trend

        # T159: designed comparisons (same :constant spec) — stationary tau is more
        # negative (−3.77 vs −1.86); the sinusoidal DGP yields a far more
        # significant Fourier F (p-values are cross-spec comparable: 0.001 vs 0.2).
        result_rw_c = test_fourier_adf(y_rw; trend=:constant)
        @test result.statistic < result_rw_c.statistic
        result_smooth = test_fourier_adf(y_smooth)
        @test result_smooth.f_pvalue < result.f_pvalue

        result_f2 = test_fourier_adf(y_smooth; fmax=2)
        @test result_f2.frequency <= 2

        # Fixed lags
        result_fixed = test_fourier_adf(y_stat; lags=2)
        @test result_fixed.lags == 2

        # BIC and HQIC selection
        result_bic = test_fourier_adf(y_stat; lags=:bic)
        @test result_bic.lags >= 0
        result_hqic = test_fourier_adf(y_stat; lags=:hqic)
        @test result_hqic.lags >= 0

        # TC-C04 Pillar 2: strict scale invariance of lags, frequency, tau, and F-stat
        for crit in (:aic, :bic, :hqic)
            r_lo = test_fourier_adf(0.01 .* y_rw; trend=:constant, lags=crit)
            r_hi = test_fourier_adf(100.0 .* y_rw; trend=:constant, lags=crit)
            @test r_lo.lags == r_hi.lags
            @test r_lo.frequency == r_hi.frequency
            @test r_lo.statistic ≈ r_hi.statistic atol=1e-8
            @test r_lo.f_statistic ≈ r_hi.f_statistic atol=1e-8
            @test r_lo.f_statistic >= 0.0
        end

        # Integer input fallback
        result_int = test_fourier_adf(round.(Int, y_stat * 10))
        @test result_int isa FourierADFResult

        # Too short & invalid kwargs
        @test_throws ArgumentError test_fourier_adf(randn(rng, 30))
        @test_throws ArgumentError test_fourier_adf(y_stat; trend=:none)
        @test_throws ArgumentError test_fourier_adf(y_stat; fmax=0)
        @test_throws ArgumentError test_fourier_adf(y_stat; fmax=6)
        @test_throws ArgumentError test_fourier_adf(y_stat; lags=:bogus)
        @test_throws ArgumentError test_fourier_adf(y_stat; lags=-1)
        @test_throws ArgumentError test_fourier_adf(y_stat; max_lags=-1)

        # Constant series & singular regression
        @test_throws DataValidationError test_fourier_adf(ones(100))
        @test_throws SingularSystemError test_fourier_adf(vcat(ones(49), 2.0); lags=0)

        # StatsAPI interface
        @test StatsAPI.nobs(result) == result.nobs
        @test StatsAPI.pvalue(result) == result.pvalue
        @test StatsAPI.dof(result) == result.lags + 4
        @test StatsAPI.dof(result_t) == result_t.lags + 5
    end

    @testset "W4 (D7, H3, C7, C8): Fourier IC freq selection, trim, fmax>3 warn & continuous p-values" begin
        M = MacroEconometricModels
        # D7: IC-based frequency selection recovers k=1 on clean sinusoidal series under :aic/:bic
        for crit in (:aic, :bic)
            r_ic = test_fourier_adf(y_smooth; trend=:constant, fmax=3, lags=crit)
            @test r_ic.frequency == 1
        end
        # H3: trim > 0 trims endpoints and reduces nobs; invalid trim throws ArgumentError
        r_t0 = test_fourier_adf(y_stat; trend=:constant, lags=1, trim=0.0)
        r_t10 = test_fourier_adf(y_stat; trend=:constant, lags=1, trim=0.1)
        @test r_t0.nobs - r_t10.nobs == 2 * floor(Int, 0.1 * length(y_stat))
        @test_throws ArgumentError test_fourier_adf(y_stat; trim=-0.05)
        @test_throws ArgumentError test_fourier_adf(y_stat; trim=0.5)
        # C8: Fourier KPSS warns instead of silently clamping when fmax > 3
        r_fk4 = @test_logs (:warn, r"fmax") test_fourier_kpss(y_stat; fmax=4)
        @test r_fk4 isa FourierKPSSResult
        # C7: Continuous Fourier ADF & KPSS p-values (no 0.01 floor or 0.50 cap)
        cv_fa = r_t0.critical_values
        @test 0.0 < M._interp_fourier_adf_pvalue(cv_fa[1] - 0.5, cv_fa) < 0.01
        @test M._interp_fourier_adf_pvalue(cv_fa[1], cv_fa) ≈ 0.01 atol=1e-12
        @test M._interp_fourier_adf_pvalue(cv_fa[5], cv_fa) ≈ 0.05 atol=1e-12
        @test M._interp_fourier_adf_pvalue(0.0, cv_fa) > 0.50
        r_fk = test_fourier_kpss(y_stat; trend=:constant)
        r_fk_rw = test_fourier_kpss(cumsum(ones(200)) .+ y_stat; trend=:constant)
        @test 0.0 <= r_fk_rw.pvalue < 0.01
        cv_fk = r_fk.critical_values
        @test 0.0 < M._interp_cv_pvalue_right(cv_fk[1] + 0.5, (Float64(cv_fk[10]), Float64(cv_fk[5]), Float64(cv_fk[1])), (0.10, 0.05, 0.01); nonnegative=true) < 0.01
        @test M._interp_cv_pvalue_right(0.0, (Float64(cv_fk[10]), Float64(cv_fk[5]), Float64(cv_fk[1])), (0.10, 0.05, 0.01); nonnegative=true) == 1.0
        cv_ff = r_fk.f_critical_values
        @test 0.0 < M._interp_f_pvalue(cv_ff[1] + 2.0, cv_ff) < 0.01
        @test M._interp_f_pvalue(cv_ff[5], cv_ff) ≈ 0.05 atol=1e-12
        @test M._interp_f_pvalue(0.0, cv_ff) == 1.0
    end

    @testset "Fourier KPSS Test" begin
        result = test_fourier_kpss(y_stat; trend=:constant)
        @test result isa FourierKPSSResult
        @test result.frequency >= 1
        @test result.bandwidth > 0
        # T159: KPSS LM and the Fourier F are non-negative by construction; p-values
        # are probabilities. RW inflates the LM two orders of magnitude (0.149 vs 2.88).
        @test isfinite(result.statistic) && result.statistic >= 0
        @test isfinite(result.f_statistic) && result.f_statistic >= 0  # T159: (see note above)
        @test isfinite(result.pvalue) && 0 <= result.pvalue <= 1  # T159: (see note above)
        @test isfinite(result.f_pvalue) && 0 <= result.f_pvalue <= 1  # T159: (see note above)
        @test result.regression == :constant
        result_rw_c = test_fourier_kpss(y_rw; trend=:constant)
        @test result.statistic < result_rw_c.statistic
        @test haskey(result.critical_values, 1)
        @test haskey(result.critical_values, 5)
        @test haskey(result.critical_values, 10)

        result_t = test_fourier_kpss(y_rw; trend=:trend)
        @test result_t isa FourierKPSSResult
        @test result_t.regression == :trend

        # Custom bandwidth
        result_bw = test_fourier_kpss(y_stat; bandwidth=5)
        @test result_bw.bandwidth == 5

        # Smooth series
        result_smooth = test_fourier_kpss(y_smooth)
        @test result_smooth isa FourierKPSSResult

        # Integer input fallback
        result_int = test_fourier_kpss(round.(Int, y_stat * 10))
        @test result_int isa FourierKPSSResult

        # Too short & invalid kwargs (L-07)
        @test_throws ArgumentError test_fourier_kpss(randn(rng, 30))
        @test_throws ArgumentError test_fourier_kpss(y_stat; trend=:none)
        @test_throws ArgumentError test_fourier_kpss(y_stat; fmax=0)
        @test_throws ArgumentError test_fourier_kpss(y_stat; fmax=6)
        @test_throws ArgumentError test_fourier_kpss(y_stat; bandwidth=-1)

        # TC-H08 Pillar 1: Becker, Enders & Lee (2006) Table 1 stationary-null F CVs (NOT unit-root 7.58)
        r_fk_100 = test_fourier_kpss(y_stat[1:100]; trend=:constant)
        @test isapprox(r_fk_100.f_critical_values[5], 4.929; atol=0.05)
        @test isapprox(r_fk_100.f_critical_values[1], 6.730; atol=0.05)
        @test isapprox(r_fk_100.f_critical_values[10], 4.133; atol=0.05)
        r_fk_200 = test_fourier_kpss(y_stat; trend=:constant)
        @test isapprox(r_fk_200.f_critical_values[5], 4.651; atol=0.05)

        # Pillar 2: scale invariance of Fourier KPSS
        rfk_lo = test_fourier_kpss(0.01 .* y_smooth; trend=:constant)
        rfk_hi = test_fourier_kpss(100.0 .* y_smooth; trend=:constant)
        @test rfk_lo.frequency == rfk_hi.frequency
        @test rfk_lo.statistic ≈ rfk_hi.statistic atol=1e-10
        @test rfk_lo.f_statistic ≈ rfk_hi.f_statistic atol=1e-10

        # Constant series
        @test_throws DataValidationError test_fourier_kpss(ones(100))

        # StatsAPI interface
        @test StatsAPI.nobs(result) == result.nobs
        @test StatsAPI.pvalue(result) == result.pvalue
        @test StatsAPI.dof(result) == 3
        @test StatsAPI.dof(result_t) == 4
    end

    @testset "Pillar 4: Fourier ADF/KPSS compact power" begin
        rng = Random.Xoshiro(202603)
        adf_pow = 0
        kpss_pow = 0
        for _ in 1:40
            t = collect(1.0:120.0)
            y_sm = 3.0 .* sin.(2pi .* t ./ 120.0) .+ randn(rng, 120)
            test_fourier_adf(y_sm; fmax=2, lags=0).pvalue < 0.05 && (adf_pow += 1)
            y_r = cumsum(randn(rng, 120))
            test_fourier_kpss(y_r; fmax=2).pvalue < 0.05 && (kpss_pow += 1)
        end
        @test adf_pow / 40 >= 0.70
        @test kpss_pow / 40 >= 0.60
    end
end
