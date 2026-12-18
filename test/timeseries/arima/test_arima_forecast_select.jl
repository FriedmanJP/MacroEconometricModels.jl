# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using Statistics
using Random
using StatsAPI
using LinearAlgebra

@testset "Forecasting" begin
    rng = Xoshiro(420)

    @testset "AR forecast" begin
        # Stationary AR(1)
        phi = 0.7
        n = 200
        y = dgp_arima(rng; phi=[phi], T=n).y

        model = estimate_ar(y, 1)
        fc = forecast(model, 10)

        @test fc.horizon == 10
        @test length(fc.forecast) == 10
        @test length(fc.se) == 10
        @test all(fc.ci_lower .< fc.forecast .< fc.ci_upper)

        # Forecast SE should increase with horizon
        @test issorted(fc.se)

        # h-step forecast should converge to unconditional mean
        fc_long = forecast(model, 100)
        unconditional_mean = model.c / (1 - model.phi[1])
        @test abs(fc_long.forecast[end] - unconditional_mean) < 0.5
    end

    @testset "MLE forecast unbiased on non-demeaned series (R-01 / #121)" begin
        rng = Xoshiro(4121)
        n = 800
        mu, phi_true = 20.0, 0.6
        y = dgp_arima(rng; phi=[phi_true], c=mu * (1 - phi_true), sigma=0.5,
                      T=n).y
        # :mle stores c as the AR intercept μ(1-φ); the 1-step forecast is c + φ·y_T
        m = estimate_ar(y, 1; method=:mle)
        c, phi = m.c, m.phi[1]
        yhat = forecast(m, 1).forecast[1]
        @test yhat ≈ c + phi * y[end] atol=1e-8
        @test !isapprox(yhat, (c / (1 - phi)) + phi * y[end]; atol=1e-2)
        @test isapprox(forecast(m, 60).forecast[end], c / (1 - phi); atol=0.3)
        m_ols = estimate_ar(y, 1; method=:ols)
        @test isapprox(yhat, forecast(m_ols, 1).forecast[1]; atol=0.2)
    end

    @testset "MA forecast" begin
        y = randn(rng, 200)
        model = estimate_ma(y, 2)
        fc = forecast(model, 10)

        @test fc.horizon == 10
        @test length(fc.forecast) == 10

        # MA forecast beyond q should be constant (at mean)
        @test abs(fc.forecast[end] - fc.forecast[5]) < 0.01
    end

    @testset "ARMA forecast" begin
        y = randn(rng, 200)
        model = estimate_arma(y, 1, 1)
        fc = forecast(model, 12)

        @test fc.horizon == 12
        @test length(fc.forecast) == 12
        @test all(fc.se .> 0)
    end

    @testset "ARIMA forecast integration" begin
        # Random walk on the shared simulator (DGP-09 #798)
        y = dgp_arima(rng; d=1, T=200).y
        model = estimate_arima(y, 0, 1, 0; include_intercept=false)
        fc = forecast(model, 10)

        @test fc.horizon == 10
        # Forecast should start near last observation
        @test abs(fc.forecast[1] - y[end]) < 2 * fc.se[1]
    end

    @testset "ARIMA(d>=1) intervals via nondifferenced psi-weights (T094 #193)" begin
        rng = Xoshiro(321)
        y = dgp_arima(rng; d=1, T=300).y
        m = estimate_arima(y, 0, 1, 0; include_intercept=false)
        fc = forecast(m, 10; conf_level=0.95)
        z = 1.959963984540054   # Φ⁻¹(0.975)
        @test fc.ci_lower ≈ fc.forecast .- z .* fc.se atol=1e-10
        @test fc.ci_upper ≈ fc.forecast .+ z .* fc.se atol=1e-10
        @test fc.se ≈ sqrt(m.sigma2) .* sqrt.(1.0:10.0) rtol=1e-8
        @test issorted(fc.se)

        # ARIMA(1,1,0): expanded operator φ*(L) = φ(L)(1-L) = [1+φ₁, -φ₁]
        y2 = dgp_arima(rng; phi=[0.4], d=1, T=300).y
        m2 = estimate_arima(y2, 1, 1, 0; include_intercept=false)
        fc2 = forecast(m2, 8)
        @test fc2.conf_level == 0.68
        phistar = MacroEconometricModels._expand_ar_with_differencing(m2.phi, 1)
        @test phistar ≈ [1 + m2.phi[1], -m2.phi[1]] atol=1e-12
        psi = MacroEconometricModels._compute_psi_weights(phistar, m2.theta, 8)
        se_expected = sqrt.(MacroEconometricModels._forecast_variance(m2.sigma2, psi, 8))
        @test fc2.se ≈ se_expected atol=1e-10
        z68 = MacroEconometricModels._conf_z(0.68)
        @test fc2.ci_lower ≈ fc2.forecast .- z68 .* fc2.se atol=1e-10
        @test fc2.ci_upper .- fc2.forecast ≈ fc2.forecast .- fc2.ci_lower atol=1e-12
    end

    @testset "d≥3 forecast integration exact (#209 R-22)" begin
        M = MacroEconometricModels
        for d in 1:4
            f(t) = float(t)^d - 2.0 * t + 7.0
            n = 14
            h = 6
            y = Float64[f(t) for t in 1:n]
            dvec = copy(y)
            for _ in 1:d
                dvec = diff(dvec)
            end
            fc_diff = fill(dvec[end], h)
            fc = M._integrate_forecasts(y, fc_diff, d)
            @test isapprox(fc, Float64[f(n + j) for j in 1:h]; rtol=1e-7)
        end
    end

    @testset "Confidence interval coverage" begin
        phi = 0.5
        n = 200
        y = dgp_arima(rng; phi=[phi], T=n).y

        model = estimate_ar(y, 1)
        fc = forecast(model, 5; conf_level=0.95)

        @test fc.conf_level == 0.95
        @test all(fc.ci_lower .< fc.ci_upper)
    end

    @testset "Forecast with conf_level=0.99" begin
        rng = Xoshiro(6004)
        y = randn(rng, 100)
        m = estimate_ar(y, 2)
        fc = forecast(m, 5; conf_level=0.99)
        @test length(fc.forecast) == 5
        @test all(fc.ci_upper .> fc.ci_lower)
        fc95 = forecast(m, 5; conf_level=0.95)
        @test all(fc.ci_upper .- fc.ci_lower .>= fc95.ci_upper .- fc95.ci_lower .- 1e-10)
    end

    @testset "conf_level accepts Real" begin
        rng = Xoshiro(42)
        y = cumsum(randn(rng, 100))
        m = estimate_ar(y, 2)
        fc1 = forecast(m, 5; conf_level=0.9)
        @test fc1.conf_level ≈ 0.9
        fc2 = forecast(m, 5; conf_level=Float32(0.9))
        @test fc2.conf_level ≈ Float32(0.9) atol=1e-6
    end

    @testset "ARIMA d=2 (double differencing) forecast" begin
        rng = Xoshiro(6001)
        y_i2 = dgp_arima(rng; d=2, T=200).y
        m = estimate_arima(y_i2, 1, 2, 1; method=:css_mle)
        @test m isa MacroEconometricModels.ARIMAModel{Float64}
        @test m.d == 2
        fc = forecast(m, 5)
        @test length(fc.forecast) == 5
    end

    @testset "StatsAPI predict & forecast accessors" begin
        rng = Xoshiro(7050)
        y = dgp_arima(rng; phi=[0.5, 0.2], T=200).y
        model = estimate_ar(y, 2)

        # predict(model) returns fitted values
        @test length(predict(model)) == length(model.fitted)

        # predict(model, h) returns forecasts
        fc_vec = predict(model, 5)
        @test length(fc_vec) == 5

        # ARIMAForecast accessors
        afc = forecast(model, 5)
        @test point_forecast(afc) === afc.forecast
        @test lower_bound(afc) === afc.ci_lower
        @test upper_bound(afc) === afc.ci_upper
        @test forecast_horizon(afc) == 5
    end
end

@testset "Order Selection" begin
    rng = Xoshiro(421)

    @testset "Select correct AR order" begin
        n = 200
        phi_true = [0.5, 0.3]

        y = dgp_arima(rng; phi=phi_true, T=n).y

        result = select_arima_order(y, 2, 0; criterion=:bic)

        # BIC should select AR(2) or nearby
        @test result.best_p_bic in [1, 2]
        @test result.best_q_bic == 0
    end

    @testset "Select correct MA order" begin
        n = 200
        theta_true = 0.6

        y = dgp_arima(rng; theta=[theta_true], T=n).y

        result = select_arima_order(y, 0, 1; criterion=:bic)

        @test result.best_p_bic == 0
        @test result.best_q_bic in [0, 1]
    end

    @testset "CSS common conditioning window for order comparability (T108 #207)" begin
        rng = Xoshiro(4242)
        y = dgp_arima(rng; phi=[0.6, -0.2], T=300).y
        m1 = estimate_arma(y, 1, 0; method=:css, include_intercept=true)
        m2 = estimate_arma(y, 2, 2; method=:css, include_intercept=true)
        m_max = 2
        for m in (m1, m2)
            r = m.residuals[m_max+1:end]; N = length(r); s2 = sum(abs2, r) / N
            ll = -N / 2 * (log(2π * s2) + 1)
            k = MacroEconometricModels._count_params(m.p, m.q; include_intercept=true)
            @test MacroEconometricModels._css_ic(m, m_max, :aic, true) ≈ -2ll + 2k atol=1e-8
            @test MacroEconometricModels._css_ic(m, m_max, :bic, true) ≈ -2ll + k * log(N) atol=1e-8
        end
        @test length(m1.residuals) - m_max == length(m2.residuals) - m_max

        # Single :css model's BIC uses n_eff = n - max(p,q)
        kA = MacroEconometricModels._count_params(m2.p, m2.q; include_intercept=true)
        n_eff = length(m2.residuals) - max(m2.p, m2.q)
        @test m2.bic ≈ -2 * m2.loglik + kA * log(n_eff) atol=1e-6

        res = select_arima_order(y, 2, 2; method=:css, criterion=:bic, include_intercept=true)
        @test all(isfinite, res.bic_matrix)
        @test (res.best_p_bic, res.best_q_bic) == (2, 0)
        @test res.bic_matrix[res.best_p_bic+1, res.best_q_bic+1] == minimum(res.bic_matrix)
    end

    @testset "IC matrix dimensions" begin
        y = randn(rng, 200)
        result = select_arima_order(y, 1, 1)

        @test size(result.aic_matrix) == (2, 2)
        @test size(result.bic_matrix) == (2, 2)
    end

    @testset "Best model is fitted" begin
        y = randn(rng, 200)
        result = select_arima_order(y, 1, 1)

        @test isa(result.best_model_aic, AbstractARIMAModel)
        @test isa(result.best_model_bic, AbstractARIMAModel)
        @test ar_order(result.best_model_bic) == result.best_p_bic
        @test ma_order(result.best_model_bic) == result.best_q_bic
    end

    @testset "select_arima_order larger grid" begin
        rng = Xoshiro(6003)
        y = randn(rng, 100)
        result = select_arima_order(y, 2, 1)
        @test result isa MacroEconometricModels.ARIMAOrderSelection
        @test result.best_p_aic >= 0
        @test result.best_q_aic >= 0
        @test result.best_p_bic >= 0
        @test result.best_q_bic >= 0
    end

    @testset "select_arima_order with differencing" begin
        rng = Xoshiro(6003)
        y = cumsum(randn(rng, 200))
        result = select_arima_order(y, 2, 2; d=1, criterion=:bic)
        @test result isa MacroEconometricModels.ARIMAOrderSelection
        @test result.best_p_bic >= 0
        @test result.best_q_bic >= 0
    end

    @testset "select_arima_order validation" begin
        y = randn(rng, 100)
        @test_throws ArgumentError select_arima_order(y, -1, 1)
        @test_throws ArgumentError select_arima_order(y, 1, -1)
        @test_throws ArgumentError select_arima_order(y, 1, 1; d=-1)
        @test_throws ArgumentError select_arima_order(y, 1, 1; criterion=:hqic)
    end

    @testset "select_arima_order integer input" begin
        y_int = round.(Int, randn(rng, 150) .* 100)
        result = select_arima_order(y_int, 1, 1)
        @test result isa MacroEconometricModels.ARIMAOrderSelection
    end

    @testset "ic_table" begin
        y = randn(Xoshiro(6001), 200)
        result = select_arima_order(y, 2, 2; criterion=:bic)

        tbl_bic = MacroEconometricModels.ic_table(result; criterion=:bic)
        @test tbl_bic isa String
        @test occursin("BIC", tbl_bic)
        @test occursin("p\\q", tbl_bic)

        tbl_aic = MacroEconometricModels.ic_table(result; criterion=:aic)
        @test tbl_aic isa String
        @test occursin("AIC", tbl_aic)
    end
end

@testset "auto_arima & Stepwise Search" begin
    @testset "auto_arima basic" begin
        rng = Xoshiro(422)
        y = cumsum(randn(rng, 200))
        model = auto_arima(y; max_p=1, max_q=1, max_d=1)
        @test isa(model, AbstractARIMAModel)
    end

    @testset "auto_arima include_intercept=false" begin
        rng = Xoshiro(6002)
        y = randn(rng, 100)
        m = auto_arima(y; include_intercept=false, max_p=1, max_q=1)
        @test m isa MacroEconometricModels.AbstractARIMAModel
        fc = forecast(m, 3)
        @test length(fc.forecast) == 3
    end

    @testset "auto_arima criterion=:aic" begin
        rng = Xoshiro(6002)
        y = randn(rng, 200)
        model = auto_arima(y; criterion=:aic, max_p=2, max_q=2, max_d=1)
        @test model isa MacroEconometricModels.AbstractARIMAModel
        @test isfinite(model.aic)
        @test MacroEconometricModels.diff_order(model) == 0
        ll_aa = loglikelihood(model)
        @test ll_aa < 0
        @test model.aic ≈ -2 * ll_aa + 2 * dof(model) atol = 1e-8
    end

    @testset "auto_arima integer input" begin
        y_int = round.(Int, randn(Xoshiro(6005), 200) .* 100)
        model = auto_arima(y_int; max_p=1, max_q=1, max_d=0)
        @test model isa MacroEconometricModels.AbstractARIMAModel
    end

    @testset "stepwise=true (default) returns valid model" begin
        rng = Xoshiro(7001)
        y = randn(rng, 200)
        m = auto_arima(y; max_p=4, max_q=4, max_d=0)
        @test m isa MacroEconometricModels.AbstractARIMAModel
        @test ar_order(m) <= 4
        @test ma_order(m) <= 4
    end

    @testset "stepwise=false falls back to grid search" begin
        rng = Xoshiro(7002)
        y = randn(rng, 150)
        m = auto_arima(y; max_p=2, max_q=2, max_d=0, stepwise=false)
        @test m isa MacroEconometricModels.AbstractARIMAModel
    end

    @testset "stepwise finds same or comparable model to grid" begin
        rng = Xoshiro(7003)
        y = randn(rng, 200)
        m_step = auto_arima(y; max_p=3, max_q=3, max_d=0, stepwise=true, criterion=:bic)
        m_grid = auto_arima(y; max_p=3, max_q=3, max_d=0, stepwise=false, criterion=:bic)
        @test m_step.bic < m_grid.bic + 10.0
    end

    @testset "stepwise with d > 0" begin
        rng = Xoshiro(7004)
        y = cumsum(randn(rng, 200))
        m = auto_arima(y; max_p=3, max_q=3, max_d=2, stepwise=true)
        @test m isa MacroEconometricModels.AbstractARIMAModel
    end

    @testset "stepwise with criterion=:aic" begin
        rng = Xoshiro(7005)
        y = randn(rng, 150)
        m = auto_arima(y; max_p=3, max_q=3, max_d=0, stepwise=true, criterion=:aic)
        @test m isa MacroEconometricModels.AbstractARIMAModel
    end

    @testset "stepwise with small bounds max_p=1, max_q=0" begin
        rng = Xoshiro(7006)
        y = randn(rng, 100)
        m = auto_arima(y; max_p=1, max_q=0, max_d=0, stepwise=true)
        @test m isa MacroEconometricModels.AbstractARIMAModel
        @test ar_order(m) <= 1
        @test ma_order(m) == 0
    end

    @testset "stepwise respects tight bounds max_p=0, max_q=0 (R-23 / #117)" begin
        rng = Xoshiro(7007)
        y = randn(rng, 120)
        m = auto_arima(y; max_p=0, max_q=0, max_d=0, stepwise=true)
        @test m isa MacroEconometricModels.AbstractARIMAModel
        @test ar_order(m) == 0
        @test ma_order(m) == 0
    end

    @testset "_select_d_heuristic edge cases & ADF iteration (#209 R-24)" begin
        M = MacroEconometricModels
        rng = Xoshiro(6006)
        y = randn(rng, 100)
        @test M._select_d_heuristic(y, 0) == 0
        @test M._select_d_heuristic(y, 2) == 0

        # Self-contained LCG ensures identical series and ADF verdict across platforms.
        _lcg_uniform(n::Int, seed::UInt64) = begin
            x = seed
            out = Vector{Float64}(undef, n)
            for i in 1:n
                x = 0x5851f42d4c957f2d * x + 0x14057b7ef767814f
                out[i] = Float64(x >> 11) / Float64(UInt64(1) << 53) - 0.5
            end
            out
        end
        innov = _lcg_uniform(180, UInt64(2409))
        rw = cumsum(innov)
        @test M._select_d_heuristic(rw, 2) >= 1
        @test M._select_d_heuristic(innov, 2) == 0
    end

    @testset "Wave 2 M2: native :aicc criterion, strict validation & scale invariance" begin
        M = MacroEconometricModels
        rng = Xoshiro(20270)
        y = dgp_arima(rng; phi=[0.6, -0.25], T=120).y

        # Exact AICc formula on common CSS window
        m1 = estimate_arma(y, 1, 0; method=:css, include_intercept=true)
        k1 = M._count_params(1, 0; include_intercept=true)
        m_max = 2
        N_eff = length(m1.residuals) - m_max
        aic_c = M._css_ic(m1, m_max, :aic, true)
        aicc_c = M._css_ic(m1, m_max, :aicc, true)
        @test aicc_c ≈ aic_c + 2 * k1 * (k1 + 1) / (N_eff - k1 - 1) atol=1e-10
        @test aicc_c > aic_c

        # Exact AICc formula on MLE model
        m_mle = estimate_arma(y, 1, 0; method=:css_mle, include_intercept=true)
        n_mle = length(m_mle.residuals)
        @test M._arima_ic(m_mle, :aicc) ≈ m_mle.aic + 2 * dof(m_mle) * (dof(m_mle) + 1) / (n_mle - dof(m_mle) - 1) atol=1e-10

        # auto_arima & select_arima_order accept :aicc and reject unknown criteria
        m_step_aicc = auto_arima(y; max_p=2, max_q=1, max_d=0, criterion=:aicc, stepwise=true)
        m_grid_aicc = auto_arima(y; max_p=2, max_q=1, max_d=0, criterion=:aicc, stepwise=false)
        @test m_step_aicc isa AbstractARIMAModel
        @test m_grid_aicc isa AbstractARIMAModel
        sel_aicc = select_arima_order(y, 2, 1; criterion=:aicc)
        @test sel_aicc isa MacroEconometricModels.ARIMAOrderSelection
        @test_throws ArgumentError auto_arima(y; criterion=:bogus)
        @test_throws ArgumentError select_arima_order(y, 1, 1; criterion=:bogus)

        # Pillar 3: scale invariance of selected ARMA order and relative forecasts
        y_scaled = 100.0 .* y
        m_base = auto_arima(y; max_p=2, max_q=1, max_d=0, criterion=:bic, stepwise=false)
        m_scal = auto_arima(y_scaled; max_p=2, max_q=1, max_d=0, criterion=:bic, stepwise=false)
        @test ar_order(m_base) == ar_order(m_scal)
        @test ma_order(m_base) == ma_order(m_scal)
        fc_base = forecast(m_base, 5)
        fc_scal = forecast(m_scal, 5)
        @test fc_scal.forecast ≈ 100.0 .* fc_base.forecast rtol=1e-3
        @test fc_scal.se ≈ 100.0 .* fc_base.se rtol=1e-3
    end

    @testset "Wave 4B H3 & F5: select_arima_order honors criterion (:aic/:aicc/:bic) & _validate_data" begin
        rng = Xoshiro(20403)
        y = dgp_arima(rng; phi=[0.5, -0.25], T=90).y

        for crit in (:aic, :aicc, :bic)
            sel = select_arima_order(y, 2, 2; criterion=crit)
            @test sel.criterion === crit
            mat = crit === :aic ? sel.aic_matrix : (crit === :aicc ? sel.aicc_matrix : sel.bic_matrix)
            @test size(sel.aicc_matrix) == size(sel.aic_matrix)
            idx = argmin(mat)
            @test sel.best_p == idx[1] - 1
            @test sel.best_q == idx[2] - 1
            @test ar_order(sel.best_model) == sel.best_p
            @test ma_order(sel.best_model) == sel.best_q
            # ic_table defaults to sel.criterion and supports :aicc
            tbl = ic_table(sel)
            @test occursin(uppercase(string(crit)), tbl)
            @test occursin(uppercase(string(crit)), sprint(show, sel))
        end

        # auto_arima(stepwise=false) agrees with select_arima_order.best_model
        for crit in (:aic, :aicc, :bic)
            sel = select_arima_order(y, 2, 1; criterion=crit)
            ma = auto_arima(y; max_p=2, max_q=1, max_d=0, criterion=crit, stepwise=false)
            @test ar_order(ma) == sel.best_p
            @test ma_order(ma) == sel.best_q
        end

        # F5: NaN / Inf rejected cleanly
        y_nan = copy(y); y_nan[5] = NaN
        y_inf = copy(y); y_inf[5] = Inf
        @test_throws DataValidationError select_arima_order(y_nan, 1, 1)
        @test_throws DataValidationError select_arima_order(y_inf, 1, 1)
        @test_throws DataValidationError auto_arima(y_nan; max_p=1, max_q=1, max_d=0)
    end
end
