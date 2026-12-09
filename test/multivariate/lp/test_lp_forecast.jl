# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using MacroEconometricModels
using Test
using Random
using LinearAlgebra
using Statistics

# Standalone-runnable: runtests.jl defines FAST for workers; default it here.
if !@isdefined(FAST)
    const FAST = get(ENV, "MACRO_FAST_TESTS", "") == "1"
end

@testset "LP Forecasting" begin
    # Diagonal AR(1) on the shared simulator (DGP-05 #794): same design as
    # the legacy inline loop (0.3 persistence, identity innovations).
    T_obs = 200
    n = 3
    A_fc = 0.3 .* Matrix{Float64}(I, n, n)
    Y = dgp_var(Xoshiro(123); A=A_fc, B0=Matrix{Float64}(I, n, n),
                T=T_obs).Y

    H = 8
    lp = estimate_lp(Y, 1, H; lags=4)

    # =========================================================================
    @testset "Basic forecast with analytical CIs" begin
        shock_path = ones(H)
        fc = forecast(lp, shock_path; ci_method=:analytical)

        @test fc isa LPForecast{Float64}
        @test size(fc.forecast) == (H, n)
        @test size(fc.ci_lower) == (H, n)
        @test size(fc.ci_upper) == (H, n)
        @test size(fc.se) == (H, n)
        @test fc.horizon == H
        @test fc.shock_var == 1
        @test fc.ci_method == :analytical
        @test fc.conf_level ≈ 0.68

        # T159: the point forecast is ci_method-invariant (bands change, points don't —
        # verified bit-identical); analytical bands bracket it (strict pins below).
        @test all(isfinite, fc.forecast)
        @test fc.forecast == forecast(lp, shock_path; ci_method=:none).forecast
        @test all(isfinite, fc.ci_lower)  # T159: (see note above)
        @test all(isfinite, fc.ci_upper)  # T159: (see note above)
        @test all(isfinite, fc.se)  # T159: (see note above)

        # SE should be non-negative
        @test all(fc.se .>= 0)

        # CI lower < forecast < CI upper (for analytical with positive SE)
        for h in 1:H, j in 1:n
            if fc.se[h, j] > 0
                @test fc.ci_lower[h, j] < fc.forecast[h, j]
                @test fc.forecast[h, j] < fc.ci_upper[h, j]
            end
        end
    end

    # =========================================================================
    @testset "Forecast with no CIs" begin
        shock_path = ones(H)
        fc = forecast(lp, shock_path; ci_method=:none)

        @test fc.ci_method == :none
        # ci_lower == ci_upper == forecasts when no CIs
        @test fc.ci_lower == fc.forecast
        @test fc.ci_upper == fc.forecast

        @test all(isfinite, fc.forecast)   # T159: kept — excludes the all-+Inf escape hatch of ==.
    end

    # =========================================================================
    @testset "Forecast with bootstrap CIs" begin
        shock_path = ones(H)
        fc = forecast(lp, shock_path; ci_method=:bootstrap, n_boot=(FAST ? 50 : 100))

        @test fc.ci_method == :bootstrap
        # T159: kept — the ordering below passes a −Inf lower bound, so finiteness is
        # meaningful; percentile bands need not bracket the point forecast.
        @test all(isfinite, fc.ci_lower)
        @test all(isfinite, fc.ci_upper)  # T159: (see note above)
        @test all(isfinite, fc.se)  # T159: (see note above)

        # CI bounds should be ordered
        for h in 1:H, j in 1:n
            @test fc.ci_lower[h, j] <= fc.ci_upper[h, j]
        end
    end

    # =========================================================================
    @testset "Zero shock path = unconditional forecast" begin
        zero_path = zeros(H)
        fc_zero = forecast(lp, zero_path; ci_method=:none)

        nonzero_path = ones(H)
        fc_nonzero = forecast(lp, nonzero_path; ci_method=:none)

        # The unit-shock path moves the forecast by a visible margin
        # (probed 0.55 on this design — not just bitwise inequality).
        @test maximum(abs, fc_nonzero.forecast - fc_zero.forecast) > 0.1
    end

    # =========================================================================
    @testset "Shock path of different magnitudes" begin
        path1 = ones(H)
        path2 = 2.0 * ones(H)

        fc1 = forecast(lp, path1; ci_method=:none)
        fc2 = forecast(lp, path2; ci_method=:none)
        fc0 = forecast(lp, zeros(H); ci_method=:none)

        # Affine-linearity in the shock path is EXACT (probed 7e-16): the
        # zero path is the intercept, so fc(2p) = 2·fc(p) − fc(0). (A plain
        # fc2 == 2·fc1 fails by the baseline — probed 0.19.)
        @test fc2.forecast ≈ 2 * fc1.forecast - fc0.forecast atol=1e-10
    end

    # =========================================================================
    @testset "Forecast from StructuralLP" begin
        slp = estimate_structural_lp(Y, H; method=:cholesky, lags=4)

        shock_path = ones(H)
        fc = forecast(slp, 1, shock_path; ci_method=:analytical)

        @test fc isa LPForecast{Float64}
        @test size(fc.forecast) == (H, n)
        @test all(isfinite, fc.forecast)
        # T159: point forecast is ci_method-invariant (bit-identical, verified).
        @test fc.forecast == forecast(slp, 1, shock_path; ci_method=:none).forecast

        # Test different shock indices
        for j in 1:n
            fc_j = forecast(slp, j, shock_path; ci_method=:none)
            @test size(fc_j.forecast) == (H, n)
        end
    end

    # =========================================================================
    @testset "Forecast from StructuralLP with bootstrap" begin
        slp = estimate_structural_lp(Y, H; method=:cholesky, lags=4)

        shock_path = ones(H)
        fc = forecast(slp, 1, shock_path; ci_method=:bootstrap, n_boot=(FAST ? 25 : 50))

        @test fc.ci_method == :bootstrap
        @test all(isfinite, fc.ci_lower)
        @test all(isfinite, fc.ci_upper)
        # T159: bootstrap bands are ordered and bracket the point forecast (verified).
        @test all(fc.ci_lower .<= fc.ci_upper)
        @test all(fc.ci_lower .<= fc.forecast .<= fc.ci_upper)
    end

    # =========================================================================
    @testset "Forecast shock_idx bounds check" begin
        slp = estimate_structural_lp(Y, H; method=:cholesky, lags=4)
        shock_path = ones(H)

        @test_throws ArgumentError forecast(slp, 0, shock_path)
        @test_throws ArgumentError forecast(slp, n+1, shock_path)
    end

    # =========================================================================
    @testset "Shock path length check" begin
        @test_throws DimensionMismatch forecast(lp, ones(H+1))
        @test_throws DimensionMismatch forecast(lp, ones(H-1))
    end

    # =========================================================================
    @testset "show method for LPForecast" begin
        shock_path = ones(H)
        fc = forecast(lp, shock_path; ci_method=:analytical)

        buf = IOBuffer()
        show(buf, fc)
        output = String(take!(buf))
        @test occursin("LP Forecast", output)
        @test occursin("analytical", output)
    end

    # =========================================================================
    @testset "show method for LPForecast with no CIs" begin
        shock_path = ones(H)
        fc = forecast(lp, shock_path; ci_method=:none)

        buf = IOBuffer()
        show(buf, fc)
        output = String(take!(buf))
        @test occursin("LP Forecast", output)
        @test occursin("none", output)
    end

    # =========================================================================
    @testset "print_table for LPForecast" begin
        shock_path = ones(H)
        fc = forecast(lp, shock_path; ci_method=:analytical)

        buf = IOBuffer()
        report(buf, fc)
        output = String(take!(buf))
        @test occursin("LP Forecast", output)
        @test size(long_table(fc), 1) > 0
    end

    # =========================================================================
    @testset "Different confidence levels" begin
        shock_path = ones(H)
        fc_90 = forecast(lp, shock_path; ci_method=:analytical, conf_level=0.90)
        fc_99 = forecast(lp, shock_path; ci_method=:analytical, conf_level=0.99)

        # Same point forecasts
        @test fc_90.forecast ≈ fc_99.forecast

        # 99% CI should be wider than 90% CI
        for h in 1:H, j in 1:n
            width_90 = fc_90.ci_upper[h, j] - fc_90.ci_lower[h, j]
            width_99 = fc_99.ci_upper[h, j] - fc_99.ci_lower[h, j]
            if width_90 > 0
                @test width_99 >= width_90 - 1e-10
            end
        end
    end

    # =========================================================================
    @testset "Horizon 1" begin
        lp_h1 = estimate_lp(Y, 1, 1; lags=4)
        shock_path = [1.0]
        fc = forecast(lp_h1, shock_path; ci_method=:analytical)

        @test fc.horizon == 1
        @test size(fc.forecast) == (1, n)
    end

    @testset "Forecast control origin off-by-one (#209 R-27)" begin
        M = MacroEconometricModels
        rng = Random.Xoshiro(2709)
        Y = randn(rng, 80, 2)
        lags = 3
        lp = estimate_lp(Y, 1, 4; lags=lags)
        T_obs = size(Y, 1)
        ctrl = M._build_forecast_controls(lp)
        # controls are the lags predetermined at origin T: [y_{T-1}, y_{T-2}, …, y_{T-lags}]
        @test ctrl ≈ vcat([Y[T_obs - lag, :] for lag in 1:lags]...)
        # and NOT the old off-by-one block starting at y_T
        @test !(ctrl ≈ vcat([Y[T_obs - lag + 1, :] for lag in 1:lags]...))
    end
end
