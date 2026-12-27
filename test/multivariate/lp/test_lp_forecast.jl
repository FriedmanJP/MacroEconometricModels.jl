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

@testset "LP Conditional Forecasting (MV2-C07)" begin
    M = MacroEconometricModels

    # ── Shared read-only fixtures ────────────────────────────────────────────
    A_fc = [0.75 0.0; 0.35 0.65]
    B0_fc = [1.0 0.0; 0.3 0.8]
    Y_fc = let rng = Xoshiro(4101)
        dgp_var(rng; A=A_fc, B0=B0_fc, c=[2.0, -1.0], T=400).Y
    end
    H = 6
    lp = estimate_lp(Y_fc, 1, H; lags=2)
    slp = estimate_structural_lp(Y_fc, H; method=:cholesky, var_lags=1, lags=2,
                                 shock_names=["s_one", "s_two"])

    # =========================================================================
    # Pillar 1: Exact Causal Shock-Path Convolution & Predictive SE Parity (MV2-C07)
    # =========================================================================
    @testset "1. Causal convolution & pulse propagation across all horizons (MV2-C07)" begin
        ir_lp = irf(lp)
        f0 = forecast(lp, zeros(H); ci_method=:none)

        # (a) One-time pulse at h = 1: response at h = 1..H equals [β_0, β_1, ..., β_{H-1}]
        # (Previously vanished identically to 0.0 for h = 2..H!)
        s_pulse = vcat(1.0, zeros(H - 1))
        f_pulse = forecast(lp, s_pulse; ci_method=:analytical)
        diff_pulse = f_pulse.forecast - f0.forecast
        @test isapprox(diff_pulse, ir_lp.values[1:H, :]; atol=1e-12)
        @test all(abs.(diff_pulse[2:H, 1]) .> 0.10)  # pulse persists through AR dynamics

        # (b) Delayed pulse at period 3: strictly 0 before period 3 (causality), then β_0, β_1, ...
        s_delay = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        f_delay = forecast(lp, s_delay; ci_method=:none)
        diff_delay = f_delay.forecast - f0.forecast
        @test isapprox(diff_delay[1:2, :], zeros(2, 2); atol=1e-14)
        @test isapprox(diff_delay[3:H, :], ir_lp.values[1:(H - 2), :]; atol=1e-12)

        # (c) General shock trajectory matches exact discrete convolution Σ_{m=0}^{h-1} β_m s_{h-m}
        s_gen = [1.0, -0.5, 0.25, 0.0, 0.5, -0.2]
        f_gen = forecast(lp, s_gen; ci_method=:none)
        expected_conv = [sum(ir_lp.values[m + 1, j] * s_gen[h - m] for m in 0:(h - 1))
                         for h in 1:H, j in 1:2]
        @test isapprox(f_gen.forecast - f0.forecast, expected_conv; atol=1e-12)

        # (d) Exact affine linearity: fc(2s) = 2 * fc(s) - fc(0)
        f_2gen = forecast(lp, 2.0 .* s_gen; ci_method=:none)
        @test isapprox(f_2gen.forecast, 2.0 .* f_gen.forecast .- f0.forecast; atol=1e-10)
    end

    @testset "2. Analytical vs bootstrap predictive SE consistency (MV2-C07)" begin
        s_pulse = vcat(1.0, zeros(H - 1))
        fc_anal = forecast(lp, s_pulse; ci_method=:analytical, conf_level=0.90)
        fc_boot = forecast(lp, s_pulse; ci_method=:bootstrap, conf_level=0.90, n_boot=500, seed=42)

        @test fc_anal.forecast == fc_boot.forecast
        @test all(fc_anal.ci_lower .< fc_anal.forecast .< fc_anal.ci_upper)
        @test all(fc_boot.ci_lower .<= fc_boot.ci_upper)

        # Both :analytical and :bootstrap include parameter uncertainty + residual variance σ̂_h²:
        # their SEs must agree on the same scale (ratio ≈ 1.0, NOT 5.5x-10.5x apart!)
        ratios = fc_anal.se ./ fc_boot.se
        @test all(0.75 .<= ratios .<= 1.35)

        # Analytical SE strictly exceeds pure residual SD (includes parameter variance x'Vx > 0)
        for h in 1:H, j in 1:2
            u = lp.residuals[h + 1][:, j]
            k = size(lp.B[h + 1], 1)
            sd_resid = sqrt(sum(abs2, u .- mean(u)) / (length(u) - k))
            @test fc_anal.se[h, j] > sd_resid
        end
    end

    @testset "3. Control origin alignment (#209 R-27) & StructuralLP forecasting" begin
        T_obs = size(Y_fc, 1)
        ctrl = M._build_forecast_controls(lp)
        @test isapprox(ctrl, vcat([Y_fc[T_obs - lag, :] for lag in 1:2]...); atol=1e-12)
        @test !isapprox(ctrl, vcat([Y_fc[T_obs - lag + 1, :] for lag in 1:2]...); atol=1e-6)

        # StructuralLP forecast uses Y-only control columns (consistent with BONUS-SL-01)
        s_pulse = vcat(1.0, zeros(H - 1))
        fc_s1 = forecast(slp, 1, s_pulse; ci_method=:analytical)
        fc_s0 = forecast(slp, 1, zeros(H); ci_method=:none)
        @test fc_s1 isa LPForecast{Float64}
        @test size(fc_s1.forecast) == (H, 2)
        @test isapprox(fc_s1.forecast - fc_s0.forecast, slp.irf.values[1:H, :, 1]; atol=1e-12)
        @test "s_one" in fc_s1.varnames  # preserves user shock_name (#531)

        fc_sb = forecast(slp, 2, ones(H); ci_method=:bootstrap, n_boot=120, seed=99)
        @test fc_sb.ci_method == :bootstrap
        @test all(fc_sb.ci_lower .<= fc_sb.ci_upper)
        fc_sa = forecast(slp, 2, ones(H); ci_method=:analytical)
        @test all(0.70 .<= (fc_sa.se ./ fc_sb.se) .<= 1.45)
    end

    # =========================================================================
    # Pillar 2, 3, 5 & 6: Scale Equivariance, Edge Cases, Display & Validation
    # =========================================================================
    @testset "4. Scale equivariance, edge cases, reporting & validation sweep" begin
        # Scale Y -> 10Y and shock_path -> 10 * shock_path: forecasts & SEs scale by exact 10x
        lp10 = estimate_lp(10.0 .* Y_fc, 1, H; lags=2)
        s_path = vcat(1.0, zeros(H - 1))
        fc1 = forecast(lp, s_path; ci_method=:analytical)
        fc10 = forecast(lp10, 10.0 .* s_path; ci_method=:analytical)
        @test isapprox(fc10.forecast, 10.0 .* fc1.forecast; rtol=1e-6)
        @test isapprox(fc10.se, 10.0 .* fc1.se; rtol=1e-5)

        # Confidence level monotonicity & bootstrap seed reproducibility
        fc90 = forecast(lp, ones(H); ci_method=:analytical, conf_level=0.90)
        fc99 = forecast(lp, ones(H); ci_method=:analytical, conf_level=0.99)
        @test isapprox(fc90.forecast, fc99.forecast)
        @test all((fc99.ci_upper .- fc99.ci_lower) .> (fc90.ci_upper .- fc90.ci_lower))

        fb1 = forecast(lp, ones(H); ci_method=:bootstrap, n_boot=50, seed=17)
        fb2 = forecast(lp, ones(H); ci_method=:bootstrap, n_boot=50, seed=17)
        @test fb1.ci_lower == fb2.ci_lower && fb1.se == fb2.se

        # ci_method=:none & horizon=1 edge case
        fc_none = forecast(lp, ones(H); ci_method=:none)
        @test fc_none.ci_lower == fc_none.forecast && fc_none.ci_upper == fc_none.forecast
        @test all(iszero, fc_none.se)

        lp_h1 = estimate_lp(Y_fc, 1, 1; lags=2)
        fc_h1 = forecast(lp_h1, [1.0]; ci_method=:analytical)
        @test fc_h1.horizon == 1 && size(fc_h1.forecast) == (1, 2) && all(fc_h1.se .> 0)

        # Display, report, long_table
        @test occursin("LP Forecast", sprint(show, fc1))
        @test occursin("analytical", sprint(show, fc1))
        @test occursin("none", sprint(show, fc_none))
        buf = IOBuffer(); report(buf, fc1)
        @test occursin("LP Forecast", String(take!(buf)))
        @test size(long_table(fc1), 1) == H * 2

        # Validation error sweep
        @test_throws DimensionMismatch forecast(lp, ones(H + 1))
        @test_throws DimensionMismatch forecast(lp, ones(H - 1))
        @test_throws ArgumentError forecast(lp, ones(H); ci_method=:bogus)
        @test_throws ArgumentError forecast(lp, ones(H); conf_level=1.5)
        @test_throws ArgumentError forecast(slp, 0, ones(H))
        @test_throws ArgumentError forecast(slp, 3, ones(H))
    end

    @testset "5. EMP-095: Forecast origin conditioning on y_T (AR(1) LP & StructuralLP)" begin
        # AR(1): y_t = 0.9 y_{t-1} + e_t (stationary sd ≈ 2.29) with terminal state
        # y_{T-2} = 0.0, y_{T-1} = 0.0, y_T = 5.0 (~2.2σ, avoiding OLS leverage distortion).
        # Exact conditional forecast at shock_path = 0 is 0.9^h * 5 = [4.5, 4.05, 3.645, 3.2805].
        rng = Xoshiro(810)
        T_ar = 2000
        Y_ar = zeros(T_ar, 1)
        for t in 2:T_ar
            Y_ar[t, 1] = 0.9 * Y_ar[t - 1, 1] + randn(rng)
        end
        Y_ar[T_ar - 2, 1] = 0.0
        Y_ar[T_ar - 1, 1] = 0.0
        Y_ar[T_ar, 1] = 5.0

        lp_ar = estimate_lp(Y_ar, 1, 6; lags=1, varnames=["y"])
        fc_ar = forecast(lp_ar, zeros(6); ci_method=:analytical)
        expected_ar = [0.9^h * 5.0 for h in 1:4]
        expected_exact = [lp_ar.B[h + 1][1, 1] + lp_ar.B[h + 1][2, 1] * Y_ar[T_ar, 1] +
                          lp_ar.B[h + 1][3, 1] * Y_ar[T_ar - 1, 1] for h in 1:6]
        @test isapprox(fc_ar.forecast[:, 1], expected_exact; atol=1e-12)
        @test isapprox(fc_ar.forecast[1:4, 1], expected_ar; atol=0.6)
        @test fc_ar.forecast[1, 1] > 3.9
        @test all(fc_ar.ci_lower .< fc_ar.forecast .< fc_ar.ci_upper)

        # StructuralLP on the same AR(1) also conditions on origin shock ε_T = u_T / σ
        slp_ar = estimate_structural_lp(Y_ar, 6; method=:cholesky, var_lags=1, lags=1, varnames=["y"])
        fc_slp_ar = forecast(slp_ar, 1, zeros(6); ci_method=:none)
        @test isapprox(fc_slp_ar.forecast[1:4, 1], expected_ar; atol=0.6)

        # Reversed terminal state y_{T-1} = 5.0, y_T = 0.0 => forecast matches LP origin identity near 0
        Y_ar2 = copy(Y_ar)
        Y_ar2[T_ar - 1, 1] = 5.0
        Y_ar2[T_ar, 1] = 0.0
        lp_ar2 = estimate_lp(Y_ar2, 1, 4; lags=1, varnames=["y"])
        fc_ar2 = forecast(lp_ar2, zeros(4); ci_method=:none)
        expected_exact2 = [lp_ar2.B[h + 1][1, 1] + lp_ar2.B[h + 1][2, 1] * Y_ar2[T_ar, 1] +
                           lp_ar2.B[h + 1][3, 1] * Y_ar2[T_ar - 1, 1] for h in 1:4]
        @test isapprox(fc_ar2.forecast[:, 1], expected_exact2; atol=1e-12)
        @test abs(fc_ar2.forecast[1, 1]) < 0.8

        # lags = 0 edge case still includes origin shock s_T = Y[T, shock_var]
        lp_l0 = estimate_lp(Y_ar, 1, 3; lags=0, varnames=["y"])
        fc_l0 = forecast(lp_l0, zeros(3); ci_method=:none)
        @test isapprox(fc_l0.forecast[1, 1], lp_l0.B[2][1, 1] + lp_l0.B[2][2, 1] * Y_ar[T_ar, 1]; atol=1e-12)
        @test isapprox(fc_l0.forecast[1, 1], 4.5; atol=0.6)
    end
end
