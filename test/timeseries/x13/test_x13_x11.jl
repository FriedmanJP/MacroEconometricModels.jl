# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using Random
using Statistics
using LinearAlgebra

const M_X13 = MacroEconometricModels.X13

@testset "X-13ARIMA-SEATS — Public API & X-11" begin

    rng = Xoshiro(42)
    n = 120
    trend_c = cumsum(randn(rng, n) .* 0.1)
    seasonal_c = 10.0 .* sin.(2π .* (1:n) ./ 12) .+ 5.0 .* cos.(2π .* (1:n) ./ 6)
    y = 100.0 .+ trend_c .+ seasonal_c .+ randn(rng, n)
    y_pos = exp.(3.0 .+ 0.01 .* (1:n) .+ 0.3 .* sin.(2π .* (1:n) ./ 12) .+ 0.1 .* randn(rng, n))

    nq = 80
    y_quarterly = 100.0 .+ cumsum(randn(rng, nq) .* 0.1) .+ 5.0 .* sin.(2π .* (1:nq) ./ 4) .+ randn(rng, nq)

    # Shared X-11 fit reused by deterministic same-input testsets below
    r_x11 = filter_x13(y; frequency=12, method=:x11)

    @testset "basic X-11 functionality" begin
        r = r_x11
        @test r isa X13FilterResult{Float64}
        @test r.method == :x11
        @test r.T_obs == n
        @test r.frequency == 12
        @test length(r.trend) == n
        @test length(r.seasonal) == n
        @test length(r.irregular) == n
        @test length(r.adjusted) == n
        @test length(r.original) == n
        @test r.original ≈ y
        @test r.arima_order isa NTuple{6,Int}
    end

    @testset "seasonally adjusted preserves trend" begin
        r = r_x11
        sa_std = std(diff(r.adjusted))
        orig_std = std(diff(y))
        @test sa_std < orig_std
    end

    @testset "seasonal component captures periodicity" begin
        r = r_x11
        @test std(r.seasonal) > 0.01
        @test std(r.irregular) < std(y)
    end

    @testset "unified accessors" begin
        r = r_x11
        @test trend(r) === r.trend
        @test cycle(r) === r.irregular
        @test seasonal(r) === r.seasonal
        @test adjusted(r) === r.adjusted
    end

    @testset "quarterly data" begin
        rng = Xoshiro(123)
        nq_local = 80
        yq = 100.0 .+ cumsum(randn(rng, nq_local) .* 0.1) .+ 5.0 .* sin.(2π .* (1:nq_local) ./ 4) .+ randn(rng, nq_local)
        r = filter_x13(yq; frequency=4, method=:x11)
        @test r isa X13FilterResult{Float64}
        @test r.frequency == 4
        @test r.T_obs == nq_local
        @test length(r.trend) == nq_local
    end

    @testset "log and auto transformation" begin
        r_log = filter_x13(y_pos; frequency=12, transform=:log)
        @test r_log.transform == :log
        @test all(isfinite, r_log.trend)
        @test all(isfinite, r_log.seasonal)
        @test all(r_log.trend .> 0)
        @test all(0.5 .< r_log.seasonal .< 2.0)

        r_auto = filter_x13(y_pos; frequency=12, transform=:auto)
        @test r_auto.transform in [:log, :none]

        r_none = filter_x13(y; frequency=12, transform=:none)
        @test r_none.transform == :none
    end

    @testset "ARIMA model identification" begin
        r = filter_x13(y; frequency=12)
        p, d, q, P, D, Q = r.arima_order
        @test p >= 0 && d >= 0 && q >= 0
        @test P >= 0 && D >= 0 && Q >= 0
        @test r.sigma2 > 0
        @test isfinite(r.aic)
        @test r.aic > 0
    end

    @testset "Float32 and Integer input fallbacks" begin
        y32 = Float32.(y)
        r32 = filter_x13(y32; frequency=12, method=:x11)
        @test r32 isa X13FilterResult{Float32}
        @test length(r32.trend) == n

        yi = round.(Int, y)
        ri = filter_x13(yi; frequency=12, method=:x11)
        @test ri isa X13FilterResult{Float64}
    end

    @testset "edge cases" begin
        @test_throws ArgumentError filter_x13(randn(Xoshiro(111), 20); frequency=12)
        @test_throws ArgumentError filter_x13(y; frequency=7)
        @test_throws ArgumentError filter_x13(y; frequency=12, method=:invalid)
    end

    @testset "display, refs, report, and plot_result" begin
        r = r_x11
        io = IOBuffer()
        show(io, r)
        s = String(take!(io))
        @test occursin("X-13ARIMA-SEATS", s)
        @test occursin("Observations", s)

        io2 = IOBuffer()
        refs(io2, r)
        s2 = String(take!(io2))
        @test occursin("Dagum", s2) || occursin("Findley", s2)

        io3 = IOBuffer()
        report(io3, r)
        @test !isempty(String(take!(io3)))

        p = plot_result(r)
        @test p isa PlotOutput
    end

    # =========================================================================
    # Internal X-13 types, Henderson, seasonal MA, auto-transform, X-11 engine
    # =========================================================================

    @testset "Internal Types" begin
        spec = M_X13._X13ARIMASpec(2, 1, 1, 1, 1, 1, 12)
        @test spec.p == 2 && spec.d == 1 && spec.Q == 1
        model = M_X13._X13ARIMAModel(spec)
        @test length(model.ar) == 2
        @test length(model.ma) == 1
        @test length(model.sar) == 1
        @test length(model.sma) == 1
        @test isnan(model.sigma2)
        @test !model.converged

        rs = M_X13._X13RegressionSpec()
        @test !rs.trading_day && !rs.easter

        x11 = M_X13._X13X11Spec()
        @test x11.mode == :auto && x11.sigma_lower == 1.5

        seats = M_X13._X13SEATSSpec()
        @test seats.approximation == :none && seats.tasman == 1.0

        ts = M_X13._X13TimeSeries(copy(y), (2000, 1), 12)
        @test ts.frequency == 12 && length(ts.y) == n
    end

    @testset "Henderson filter" begin
        w5 = M_X13._x13_henderson_weights(5)
        @test length(w5) == 3

        w13 = M_X13._x13_henderson_weights(13)
        @test length(w13) == 7

        fw = M_X13._x13_henderson_full_weights(13)
        @test length(fw) == 13
        @test sum(fw) ≈ 1.0 atol=1e-10

        fw5 = M_X13._x13_henderson_full_weights(5)
        @test length(fw5) == 5
        @test sum(fw5) ≈ 1.0 atol=1e-10

        tr = zeros(n)
        M_X13._x13_apply_henderson!(y, 13, tr)
        half = 6
        @test all(isnan, tr[1:half])
        @test all(isnan, tr[n-half+1:n])
        @test all(isfinite, tr[half+1:n-half])
    end

    @testset "Seasonal MA" begin
        b_m = M_X13._x13_seasonal_ma(y, 1, n, 0)
        @test length(b_m) == n
        @test any(b_m .!= 0.0)

        b_q = M_X13._x13_seasonal_ma(y_quarterly, 1, nq, 2)
        @test length(b_q) == nq
        @test any(b_q .!= 0.0)
    end

    @testset "Auto transform" begin
        trans, _ = M_X13._x13_auto_transform(y_pos, 12)
        @test trans == M_X13._X13_LOG || trans == M_X13._X13_NONE

        y_mixed = copy(y)
        y_mixed[1] = -1.0
        trans_neg, _ = M_X13._x13_auto_transform(y_mixed, 12)
        @test trans_neg == M_X13._X13_NONE
    end

    @testset "X-11 decomposition" begin
        x11_spec = M_X13._X13X11Spec()
        fc = zeros(12); bc = zeros(12)
        result = M_X13._x13_x11(y, 12, x11_spec; forecasts=fc, backcasts=bc)
        @test result isa M_X13._X13X11Result
        @test length(result.trend) == n
        @test length(result.seasonal) == n
        @test all(isfinite, result.trend)
        @test result.trend + result.seasonal + result.irregular ≈ y atol = 1e-8

        # Additive mode
        x11_add = M_X13._X13X11Spec(mode=:additive)
        result_add = M_X13._x13_x11(y, 12, x11_add; forecasts=fc, backcasts=bc)
        @test all(isfinite, result_add.trend)
        @test result_add.trend + result_add.seasonal + result_add.irregular ≈ y atol = 1e-8

        # Multiplicative mode
        x11_mult = M_X13._X13X11Spec(mode=:multiplicative)
        result_mult = M_X13._x13_x11(y_pos, 12, x11_mult;
                                     forecasts=exp.(zeros(12)), backcasts=exp.(zeros(12)))
        @test all(isfinite, result_mult.trend)
        @test result_mult.trend .* result_mult.seasonal .* result_mult.irregular ≈ y_pos atol = 1e-8

        # Quarterly
        x11_q = M_X13._X13X11Spec()
        fc_q = zeros(4); bc_q = zeros(4)
        result_q = M_X13._x13_x11(y_quarterly, 4, x11_q; forecasts=fc_q, backcasts=bc_q)
        @test length(result_q.trend) == nq

        # Custom henderson length
        x11_h5 = M_X13._X13X11Spec(henderson_length=5)
        result_h5 = M_X13._x13_x11(y, 12, x11_h5; forecasts=fc, backcasts=bc)
        @test all(isfinite, result_h5.trend)
        @test result_h5.trend + result_h5.seasonal + result_h5.irregular ≈ y atol = 1e-8

        # Custom sigma bounds
        x11_sigma = M_X13._X13X11Spec(sigma_lower=1.0, sigma_upper=3.0)
        result_sigma = M_X13._x13_x11(y, 12, x11_sigma; forecasts=fc, backcasts=bc)
        @test all(isfinite, result_sigma.trend)
        @test result_sigma.trend + result_sigma.seasonal + result_sigma.irregular ≈ y atol = 1e-8
    end

    @testset "Internal _x13_run paths" begin
        yf = Float64.(y)
        yp = Float64.(y_pos)
        spec = M_X13._X13ARIMASpec(0, 1, 1, 0, 1, 1, 12)

        res = M_X13._x13_run(yf; frequency=12, model=spec, forecast_horizon=24)
        @test res isa M_X13._X13InternalResult

        res2 = M_X13._x13_run(yf; frequency=12, model=spec, outliers=true)
        @test res2.model.spec.p == 0 && res2.model.spec.q == 1

        res3 = M_X13._x13_run(yf; frequency=12, model=spec, x11_henderson=5, x11_mode=:additive)
        @test res3.x11 !== nothing

        res4 = M_X13._x13_run(yf; frequency=12, model=spec, x11=false, seats=true)
        @test res4.x11 === nothing && res4.seats !== nothing

        res5 = M_X13._x13_run(yf; frequency=12, model=spec, x11=true, seats=false)
        @test res5.x11 !== nothing && res5.seats === nothing

        res6 = M_X13._x13_run(yf; frequency=12, model=spec, outliers=true,
                              outlier_types=[M_X13._X13_AO])
        @test res6 isa M_X13._X13InternalResult

        res7 = M_X13._x13_run(yp; frequency=12, model=spec, transform=:log)
        @test res7.transform == M_X13._X13_LOG
    end

    @testset "Wave 2 Econometric Rigor: TS1-H7, H8 & L1" begin
        @testset "TS1-H8: X-11 honors transform=:none (additive) vs :log (multiplicative)" begin
            # Strictly positive series with transform=:none MUST run additive X-11 (not multiplicative!)
            r_add = filter_x13(y_pos; frequency=12, method=:x11, transform=:none)
            @test r_add.transform == :none
            @test r_add.trend .+ r_add.seasonal .+ r_add.irregular ≈ y_pos atol=1e-8
            @test r_add.trend .+ r_add.irregular ≈ r_add.adjusted atol=1e-8
            # Additive seasonal oscillates around 0 (NOT around 1 like multiplicative factors)
            @test abs(mean(r_add.seasonal)) < 1.0

            # transform=:log runs multiplicative X-11 with factors around 1.0
            r_mul = filter_x13(y_pos; frequency=12, method=:x11, transform=:log)
            @test r_mul.transform == :log
            @test r_mul.trend .* r_mul.seasonal .* r_mul.irregular ≈ y_pos atol=1e-8
            @test r_mul.trend .* r_mul.irregular ≈ r_mul.adjusted atol=1e-8
            @test isapprox(mean(r_mul.seasonal), 1.0; atol=0.1)

            # Wired seasonal_filter (:s3x3 vs :stable) and sigma_lower alter X-11 output
            rng = Xoshiro(20330)
            y_evo = [100.0 + (8.0 + 0.08 * t) * sin(2π * t / 12) + 0.5 * randn(rng) for t in 1:120]
            y_evo[45] += 25.0
            fc0 = fill(y_evo[end], 12); bc0 = fill(y_evo[1], 12)
            r_s3x3 = M_X13._x13_x11(y_evo, 12, M_X13._X13X11Spec(mode=:additive, seasonal_filter=:s3x3);
                                    forecasts=fc0, backcasts=bc0)
            r_stab = M_X13._x13_x11(y_evo, 12, M_X13._X13X11Spec(mode=:additive, seasonal_filter=:stable);
                                    forecasts=fc0, backcasts=bc0)
            @test maximum(abs, r_s3x3.seasonal .- r_stab.seasonal) > 0.2
            @test r_s3x3.trend .+ r_s3x3.seasonal .+ r_s3x3.irregular ≈ y_evo atol=1e-8

            r_sig_lo = M_X13._x13_x11(y_evo, 12, M_X13._X13X11Spec(mode=:additive, sigma_lower=0.5, sigma_upper=2.5);
                                      forecasts=fc0, backcasts=bc0)
            r_sig_hi = M_X13._x13_x11(y_evo, 12, M_X13._X13X11Spec(mode=:additive, sigma_lower=2.4, sigma_upper=2.5);
                                      forecasts=fc0, backcasts=bc0)
            @test maximum(abs, r_sig_lo.seasonal .- r_sig_hi.seasonal) > 1e-4
        end

        @testset "TS1-H7: Auto-transform log-Jacobian sample consistency & scale invariance" begin
            # Strongly multiplicative series (large level + proportional seasonal amplitude) => :log
            rng = Xoshiro(20331)
            t_m = collect(1:120)
            y_mult = 1000.0 .* exp.(0.02 .* t_m .+ 0.25 .* sin.(2π .* t_m ./ 12) .+ 0.02 .* randn(rng, 120))
            tr1, _ = M_X13._x13_auto_transform(y_mult, 12)
            tr2, _ = M_X13._x13_auto_transform(100.0 .* y_mult, 12)
            @test tr1 == M_X13._X13_LOG
            @test tr2 == tr1   # Pillar 3: exact scale invariance of log-vs-level choice!

            # Purely additive series => :none (not biased toward :log by mismatched Jacobian length)
            y_add = 1000.0 .+ 5.0 .* t_m .+ 30.0 .* sin.(2π .* t_m ./ 12) .+ 2.0 .* randn(rng, 120)
            tr_add, _ = M_X13._x13_auto_transform(y_add, 12)
            @test tr_add == M_X13._X13_NONE
        end

        @testset "TS1-L1: Strict input validation in filter_x13" begin
            y_neg = copy(y); y_neg[5] = -2.0
            @test_throws ArgumentError filter_x13(y_neg; frequency=12, transform=:log)
            @test_throws ArgumentError filter_x13(y; frequency=12, transform=:bogus)
            @test_throws ArgumentError filter_x13(y; frequency=12, easter_window=0)
            @test_throws ArgumentError filter_x13(y; frequency=12, critical_value=-1.0)
            @test_throws ArgumentError filter_x13(y; frequency=12, model=:bogus)
        end
    end
end
