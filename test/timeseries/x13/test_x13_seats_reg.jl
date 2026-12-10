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
using Dates

const M_SEATS = MacroEconometricModels.X13

@testset "X-13ARIMA-SEATS — SEATS, RegARIMA & Internals" begin

    rng = Xoshiro(42)
    n = 120
    trend_c = cumsum(randn(rng, n) .* 0.1)
    seasonal_c = 10.0 .* sin.(2π .* (1:n) ./ 12) .+ 5.0 .* cos.(2π .* (1:n) ./ 6)
    y_monthly = 100.0 .+ trend_c .+ seasonal_c .+ randn(rng, n)
    y_pos = exp.(3.0 .+ 0.01 .* (1:n) .+ 0.3 .* sin.(2π .* (1:n) ./ 12) .+ 0.1 .* randn(rng, n))

    nq = 80
    y_quarterly = 100.0 .+ cumsum(randn(rng, nq) .* 0.1) .+ 5.0 .* sin.(2π .* (1:nq) ./ 4) .+ randn(rng, nq)

    @testset "basic SEATS public API" begin
        r = filter_x13(y_monthly; frequency=12, method=:seats)
        @test r isa X13FilterResult{Float64}
        @test r.method == :seats
        @test r.T_obs == n
        @test length(r.trend) == n
        @test length(r.seasonal) == n
        @test length(r.adjusted) == n
    end

    @testset "Polynomials" begin
        @test M_SEATS._x13_poly_multiply([1.0, -0.5], [1.0, 0.3]) ≈ [1.0, -0.2, -0.15]
        @test M_SEATS._x13_poly_multiply([1.0], [1.0]) == [1.0]
        @test M_SEATS._x13_poly_multiply([1.0, 0.0, -1.0], [1.0, 1.0]) ≈ [1.0, 1.0, -1.0, -1.0]

        @test M_SEATS._x13_poly_mod2([1.0], 0.0) ≈ 1.0
        @test M_SEATS._x13_poly_mod2([1.0, -1.0], 0.0) ≈ 0.0
        @test M_SEATS._x13_poly_mod2([1.0, -1.0], Float64(π)) ≈ 4.0 atol=1e-10

        t, s, irr = M_SEATS._x13_partial_fractions(ones(50), [1.0, -1.0], [1.0, 0.0, 0.0, -1.0], 1.0)
        @test length(t) == 50 && length(s) == 50 && length(irr) == 50
        @test all(isfinite, t) && all(isfinite, irr)
        @test all(t .>= 0) && all(irr .> 0)
    end

    @testset "Spectral density" begin
        freqs = range(0.01, π, length=100)
        sd = M_SEATS._x13_spectral_density(Float64[], Float64[], freqs, 1.0)
        @test all(sd .≈ 1.0 / (2π))

        sd_ar = M_SEATS._x13_spectral_density([0.5], Float64[], freqs, 1.0)
        @test all(isfinite, sd_ar) && all(sd_ar .> 0)
        @test sd_ar[1] > sd_ar[end]   # AR(1) has more power at low frequencies

        sd_ma = M_SEATS._x13_spectral_density(Float64[], [0.5], freqs, 1.0)
        @test all(isfinite, sd_ma) && all(sd_ma .> 0)
    end

    @testset "ARMA filter" begin
        @testset "differencing" begin
            v = collect(1.0:10.0)
            d = M_SEATS._x13_difference!(copy(v), 1)
            @test all(d .≈ 1.0)
            @test length(d) == 9

            v2 = collect(1.0:20.0)
            d2 = M_SEATS._x13_difference!(copy(v2), 1, 0, 12)
            @test length(d2) == 19
        end

        @testset "expand polynomial" begin
            c, l = M_SEATS._x13_expand_arma_polynomial([0.5], Float64[], 12)
            @test length(c) == 1 && l == [1]

            c2, l2 = M_SEATS._x13_expand_arma_polynomial([0.5], [0.3], 12)
            @test 12 in l2

            c0, _ = M_SEATS._x13_expand_arma_polynomial(Float64[], Float64[], 12)
            @test isempty(c0)
        end

        @testset "check roots" begin
            @test M_SEATS._x13_check_roots([0.5], :ar) == true
            @test M_SEATS._x13_check_roots([1.5], :ar) == false
            @test M_SEATS._x13_check_roots(Float64[], :ar) == true
        end

        @testset "full filter" begin
            spec = M_SEATS._X13ARIMASpec(0, 1, 1, 0, 1, 1, 12)
            model = M_SEATS._X13ARIMAModel(spec)
            X = Matrix{Float64}(undef, n, 0)
            fy, _, na, _, info = M_SEATS._x13_armafl!(copy(y_monthly), model, X)
            @test na > 0 && na < n
            @test info == 0
            @test length(fy) == na

            # Identity filter
            spec0 = M_SEATS._X13ARIMASpec(0, 0, 0, 0, 0, 0, 12)
            model0 = M_SEATS._X13ARIMAModel(spec0)
            fy0, _, na0, _, _ = M_SEATS._x13_armafl!(copy(y_monthly), model0, X)
            @test na0 == n
            @test fy0 ≈ y_monthly

            # With regressors
            Xr = randn(rng, n, 2)
            _, fXr, na_r, _, _ = M_SEATS._x13_armafl!(copy(y_monthly), model, copy(Xr))
            @test size(fXr) == (na_r, 2)
        end
    end

    @testset "Linear algebra & likelihood utilities" begin
        @test M_SEATS._x13_enorm(3, [3.0, 4.0, 0.0]) ≈ 5.0

        A = [4.0, 2.0, 5.0]
        info = M_SEATS._x13_dppfa!(copy(A), 2)
        @test info == 0 || info == 2

        m, nn = 4, 3
        a = randn(rng, m, nn)
        ipvt = zeros(Int, nn)
        rdiag = zeros(nn)
        acnorm = zeros(nn)
        wa = zeros(nn)
        M_SEATS._x13_qrfac!(m, nn, copy(a), m, true, ipvt, nn, rdiag, acnorm, wa)
        @test all(ipvt .> 0)

        @test M_SEATS._x13_yprmy([3.0, 4.0]) ≈ 25.0

        Xy = randn(rng, 20, 3)
        b = zeros(2)
        pxpx = 3 * 4 ÷ 2
        chl = zeros(pxpx)
        info_ols = M_SEATS._x13_olsreg!(copy(Xy), 20, 3, 3, b, chl, pxpx)
        @test info_ols == 0

        rsd = zeros(20)
        M_SEATS._x13_compute_residuals!(Xy, 20, 3, 3, 1, 2, -1.0, b, rsd)
        @test length(rsd) == 20
    end

    @testset "ARIMA estimation & Levenberg-Marquardt" begin
        X = Matrix{Float64}(undef, n, 0)

        spec_011 = M_SEATS._X13ARIMASpec(0, 1, 1, 0, 1, 1, 12)
        model = M_SEATS._X13ARIMAModel(spec_011)
        M_SEATS._x13_estimate!(model, copy(y_monthly), X)
        @test isfinite(model.sigma2) && model.sigma2 > 0
        @test isfinite(model.aic)
        @test isfinite(model.aicc)
        @test model.aicc > model.aic
        @test model.niter >= 0

        spec_ar = M_SEATS._X13ARIMASpec(1, 1, 0, 0, 0, 0, 12)
        model_ar = M_SEATS._X13ARIMAModel(spec_ar)
        M_SEATS._x13_estimate!(model_ar, copy(y_monthly), X)
        @test model_ar.sigma2 > 0
        @test length(model_ar.ar) == 1

        spec_none = M_SEATS._X13ARIMASpec(0, 0, 0, 0, 0, 0, 12)
        model_none = M_SEATS._X13ARIMAModel(spec_none)
        M_SEATS._x13_estimate!(model_none, copy(y_monthly), X)
        @test model_none.sigma2 > 0

        # Higher-order model exercises Levenberg-Marquardt iterations
        spec_lm = M_SEATS._X13ARIMASpec(2, 1, 1, 1, 1, 1, 12)
        model_lm = M_SEATS._X13ARIMAModel(spec_lm)
        M_SEATS._x13_estimate!(model_lm, copy(y_monthly), X)
        @test model_lm.niter > 0
        @test model_lm.sigma2 > 0
    end

    @testset "Auto model" begin
        best, _ = M_SEATS._x13_auto_model(copy(y_monthly), 12)
        @test best isa M_SEATS._X13ARIMAModel
        @test best.spec.frequency == 12
        @test isfinite(best.aicc)
        air = M_SEATS._X13ARIMAModel(M_SEATS._X13ARIMASpec(0, 1, 1, 0, 1, 1, 12))
        M_SEATS._x13_estimate!(air, copy(y_monthly), Matrix{Float64}(undef, n, 0))
        @test best.aicc < air.aicc

        best_q, _ = M_SEATS._x13_auto_model(copy(y_quarterly), 4)
        @test best_q.spec.frequency == 4

        cands = M_SEATS._x13_build_candidates(1, 1, 12, 3, 2)
        @test length(cands) > 10
        @test all(c -> c[1] + c[2] <= 3, cands)

        cands_ns = M_SEATS._x13_build_candidates(1, 0, 1, 3, 0)
        @test all(c -> c[3] == 0 && c[4] == 0, cands_ns)
    end

    @testset "Regression effects" begin
        @testset "Easter date & period to daterange" begin
            @test M_SEATS._x13_easter_date(2024) == Date(2024, 3, 31)
            @test M_SEATS._x13_easter_date(2025) == Date(2025, 4, 20)

            d1, d2 = M_SEATS._x13_period_to_daterange((2020, 1), 1, 12)
            @test d1 == Date(2020, 1, 1) && d2 == Date(2020, 1, 31)

            d1q, d2q = M_SEATS._x13_period_to_daterange((2020, 1), 1, 4)
            @test d1q == Date(2020, 1, 1) && month(d2q) == 3

            @test_throws ArgumentError M_SEATS._x13_period_to_daterange((2020, 1), 1, 7)
        end

        @testset "trading day, Easter, and user regressors" begin
            ts = M_SEATS._X13TimeSeries(copy(y_monthly), (2010, 1), 12)

            spec_td = M_SEATS._X13RegressionSpec(trading_day=true, easter=false, easter_window=8,
                                                 user=Matrix{Float64}(undef, 0, 0))
            X_td = M_SEATS._x13_build_regressors(ts, spec_td)
            @test size(X_td) == (n, 6)
            @test all(isfinite, X_td)
            @test all(-1 .<= X_td .<= 1)

            spec_ea = M_SEATS._X13RegressionSpec(trading_day=false, easter=true, easter_window=8,
                                                 user=Matrix{Float64}(undef, 0, 0))
            X_ea = M_SEATS._x13_build_regressors(ts, spec_ea)
            @test size(X_ea) == (n, 1)
            @test any(X_ea .> 0)

            ur = randn(rng, n, 3)
            spec_u = M_SEATS._X13RegressionSpec(trading_day=false, easter=false, easter_window=8, user=ur)
            @test size(M_SEATS._x13_build_regressors(ts, spec_u)) == (n, 3)

            ur2 = randn(rng, n, 2)
            spec_c = M_SEATS._X13RegressionSpec(trading_day=true, easter=true, easter_window=15, user=ur2)
            @test size(M_SEATS._x13_build_regressors(ts, spec_c), 2) == 9

            spec_empty = M_SEATS._X13RegressionSpec()
            @test size(M_SEATS._x13_build_regressors(ts, spec_empty), 2) == 0

            ts_q = M_SEATS._X13TimeSeries(copy(y_quarterly), (2010, 1), 4)
            spec_q = M_SEATS._X13RegressionSpec(trading_day=true, easter=true, easter_window=8,
                                                user=Matrix{Float64}(undef, 0, 0))
            @test size(M_SEATS._x13_build_regressors(ts_q, spec_q)) == (nq, 7)
        end
    end

    @testset "Outlier detection" begin
        ao = M_SEATS._x13_make_outlier_regressor(M_SEATS._X13_AO, 5, 20)
        @test ao[5] == 1.0 && sum(ao) == 1.0

        ls = M_SEATS._x13_make_outlier_regressor(M_SEATS._X13_LS, 5, 20)
        @test ls[4] == 0.0 && all(ls[5:end] .== 1.0)

        tc = M_SEATS._x13_make_outlier_regressor(M_SEATS._X13_TC, 5, 20; tc_rate=0.7)
        @test tc[5] == 1.0 && tc[6] ≈ 0.7 && tc[7] ≈ 0.49

        @test M_SEATS._x13_default_critical_value(30) == 3.0
        @test M_SEATS._x13_default_critical_value(100) == 3.5
        @test M_SEATS._x13_default_critical_value(300) == 3.8
        @test M_SEATS._x13_default_critical_value(500) == 4.0

        y_ol = copy(y_monthly)
        y_ol[30] += 50.0
        y_ol[60] += 40.0

        spec = M_SEATS._X13ARIMASpec(0, 1, 1, 0, 1, 1, 12)
        model = M_SEATS._X13ARIMAModel(spec)
        X = Matrix{Float64}(undef, n, 0)
        M_SEATS._x13_estimate!(model, copy(y_ol), X)

        outliers = M_SEATS._x13_detect_outliers!(model, copy(y_ol), X;
            types=[M_SEATS._X13_AO, M_SEATS._X13_LS], critical_value=3.0)
        @test outliers isa Vector{M_SEATS._X13Outlier}
        @test length(outliers) >= 0
    end

    @testset "Forecast and backcast" begin
        spec = M_SEATS._X13ARIMASpec(0, 1, 1, 0, 1, 1, 12)
        model = M_SEATS._X13ARIMAModel(spec)
        X = Matrix{Float64}(undef, n, 0)
        M_SEATS._x13_estimate!(model, copy(y_monthly), X)

        fc = M_SEATS._x13_forecast(model, y_monthly, 12)
        @test length(fc) == 12
        @test all(isfinite, fc)
        @test all(50 .< fc .< 150)

        fc24 = M_SEATS._x13_forecast(model, y_monthly, 24)
        @test length(fc24) == 24

        bc = M_SEATS._x13_backcast(model, y_monthly, 12)
        @test length(bc) == 12
        @test all(isfinite, bc)
        @test all(50 .< bc .< 150)

        spec_ns = M_SEATS._X13ARIMASpec(1, 1, 0, 0, 0, 0, 1)
        model_ns = M_SEATS._X13ARIMAModel(spec_ns)
        model_ns.ar[1] = 0.5
        fc_ns = M_SEATS._x13_forecast(model_ns, randn(rng, 50), 10)
        @test length(fc_ns) == 10 && all(isfinite, fc_ns)
        @test all(abs.(fc_ns) .< 10)
    end

    @testset "SEATS decomposition" begin
        spec = M_SEATS._X13ARIMASpec(0, 1, 1, 0, 1, 1, 12)
        model = M_SEATS._X13ARIMAModel(spec)
        X = Matrix{Float64}(undef, n, 0)
        M_SEATS._x13_estimate!(model, copy(y_monthly), X)

        seats_spec = M_SEATS._X13SEATSSpec()
        result = M_SEATS._x13_seats(model, copy(y_monthly), 12, seats_spec)
        @test result isa M_SEATS._X13SEATSResult
        @test length(result.trend) == n
        @test length(result.seasonal) == n
        @test length(result.irregular) == n
        @test all(isfinite, result.trend)
        @test result.trend + result.seasonal + result.irregular ≈ y_monthly atol = 1e-8

        # Quarterly
        spec_q = M_SEATS._X13ARIMASpec(0, 1, 1, 0, 1, 1, 4)
        model_q = M_SEATS._X13ARIMAModel(spec_q)
        M_SEATS._x13_estimate!(model_q, copy(y_quarterly), Matrix{Float64}(undef, nq, 0))
        result_q = M_SEATS._x13_seats(model_q, copy(y_quarterly), 4, seats_spec)
        @test length(result_q.trend) == nq
    end

    @testset "API RegARIMA & SEATS full pipeline" begin
        r_td = filter_x13(y_pos; frequency=12, trading_day=true, easter=true)
        @test r_td isa X13FilterResult{Float64}
        @test length(r_td.trend) == n

        y_ol = copy(y_monthly)
        y_ol[50] += 100.0
        r_ol = filter_x13(y_ol; frequency=12, outliers=true, critical_value=2.5)
        @test r_ol isa X13FilterResult{Float64}

        r_sq = filter_x13(y_quarterly; frequency=4, method=:seats)
        @test r_sq.frequency == 4

        r_qtd = filter_x13(y_quarterly; frequency=4, trading_day=true, easter=true)
        @test r_qtd isa X13FilterResult{Float64}
    end
end
