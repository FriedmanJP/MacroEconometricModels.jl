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

# Explicit rng for reproducibility (DGP-09 #798)
rng = Xoshiro(42)

@testset "AR Model Estimation" begin
    @testset "AR(1) OLS estimation" begin
        # Generate AR(1) data: yₜ = 0.5 + 0.7yₜ₋₁ + εₜ
        n = 500
        phi_true = 0.7
        c_true = 0.5
        sigma_true = 1.0

        y = dgp_arima(rng; phi=[phi_true], c=c_true, sigma=sigma_true,
                      T=n).y

        model = estimate_ar(y, 1; method=:ols)

        @test model.p == 1
        @test length(model.phi) == 1
        @test abs(model.phi[1] - phi_true) < 0.1  # Within 0.1 of true
        @test abs(model.c - c_true) < 0.3
        @test model.converged == true
        @test model.method == :ols
        @test length(model.residuals) == n - 1
        @test !isnan(model.loglik)
        @test !isnan(model.aic)
        @test !isnan(model.bic)
    end

    @testset "AR(2) OLS estimation" begin
        n = 500
        phi_true = [0.5, 0.3]

        y = dgp_arima(rng; phi=phi_true, T=n).y

        model = estimate_ar(y, 2; method=:ols, include_intercept=false)

        @test model.p == 2
        @test length(model.phi) == 2
        @test abs(model.phi[1] - phi_true[1]) < 0.15
        @test abs(model.phi[2] - phi_true[2]) < 0.15
    end

    @testset "AR(1) MLE estimation" begin
        n = 300
        phi_true = 0.8

        y = dgp_arima(rng; phi=[phi_true], T=n).y

        model = estimate_ar(y, 1; method=:mle, include_intercept=false)

        @test model.method == :mle
        @test abs(model.phi[1] - phi_true) < 0.1
    end

    @testset "AR StatsAPI interface" begin
        y = randn(rng, 200)
        model = estimate_ar(y, 2)

        @test nobs(model) == 200
        @test length(coef(model)) == 3  # c, phi1, phi2
        @test length(residuals(model)) == 198
        @test length(predict(model)) == 198
        @test !isnan(loglikelihood(model))
        @test !isnan(aic(model))
        @test !isnan(bic(model))
        @test dof(model) == 4  # c, phi1, phi2, sigma2
        @test 0 <= r2(model) <= 1
        @test islinear(model)
    end
end

@testset "MA Model Estimation" begin
    @testset "MA(1) CSS+MLE estimation" begin
        # Generate MA(1) data: yₜ = εₜ + θεₜ₋₁
        n = 500
        theta_true = 0.6
        sigma_true = 1.0

        y = dgp_arima(rng; theta=[theta_true], sigma=sigma_true, T=n).y

        model = estimate_ma(y, 1; method=:css_mle)

        @test model.q == 1
        @test length(model.theta) == 1
        @test abs(model.theta[1] - theta_true) < 0.15
        @test model.method == :css_mle
        @test !isnan(model.loglik)
    end

    @testset "MA(2) estimation" begin
        n = 500
        theta_true = [0.4, 0.3]

        y = dgp_arima(rng; theta=theta_true, T=n).y

        model = estimate_ma(y, 2)

        @test model.q == 2
        @test length(model.theta) == 2
        # MA estimation is harder, use relaxed tolerance
        @test abs(model.theta[1] - theta_true[1]) < 0.2
        @test abs(model.theta[2] - theta_true[2]) < 0.2
    end

    @testset "MA(1) invertibility check" begin
        y = randn(rng, 200)
        model = estimate_ma(y, 1)

        # Estimated theta should be invertible (|θ| < 1)
        @test abs(model.theta[1]) < 1.0
    end
end

@testset "ARMA Model Estimation" begin
    @testset "ARMA(1,1) CSS+MLE estimation" begin
        # Generate ARMA(1,1) data
        n = 500
        phi_true = 0.6
        theta_true = 0.4

        y = dgp_arima(rng; phi=[phi_true], theta=[theta_true], T=n).y

        model = estimate_arma(y, 1, 1; method=:css_mle)

        @test model.p == 1
        @test model.q == 1
        @test length(model.phi) == 1
        @test length(model.theta) == 1
        @test abs(model.phi[1] - phi_true) < 0.2
        @test abs(model.theta[1] - theta_true) < 0.2
    end

    @testset "ARMA(0,0) is white noise" begin
        y = randn(rng, 200)
        model = estimate_arma(y, 0, 0)

        @test model.p == 0
        @test model.q == 0
        @test isempty(model.phi)
        @test isempty(model.theta)
        @test abs(model.c - mean(y)) < 0.1
    end

    @testset "ARMA(p,0) matches AR(p)" begin
        y = randn(rng, 200)

        arma = estimate_arma(y, 2, 0; method=:css_mle)
        ar = estimate_ar(y, 2; method=:ols)

        # Coefficients should be similar
        @test abs(arma.phi[1] - ar.phi[1]) < 0.1
        @test abs(arma.phi[2] - ar.phi[2]) < 0.1
    end

    @testset "ARMA stationarity and invertibility" begin
        y = randn(rng, 200)
        model = estimate_arma(y, 2, 2)

        # Check stationarity via companion matrix
        if model.p > 0
            p = model.p
            if p == 1
                @test abs(model.phi[1]) < 1.0
            else
                F = zeros(p, p)
                F[1, :] = model.phi
                F[2:p, 1:p-1] = I(p-1)
                @test maximum(abs.(eigvals(F))) < 1.0
            end
        end

        # Check invertibility
        if model.q > 0
            q = model.q
            if q == 1
                @test abs(model.theta[1]) < 1.0
            else
                F = zeros(q, q)
                F[1, :] = model.theta
                F[2:q, 1:q-1] = I(q-1)
                @test maximum(abs.(eigvals(F))) < 1.0
            end
        end
    end
end

@testset "ARIMA Model Estimation" begin
    @testset "ARIMA(1,1,0) - random walk with drift" begin
        n = 300
        phi_true = 0.5
        drift = 0.1

        # I(1) process on the shared simulator (DGP-09 #798)
        y = dgp_arima(rng; phi=[phi_true], d=1, c=drift, T=n).y

        model = estimate_arima(y, 1, 1, 0)

        @test model.p == 1
        @test model.d == 1
        @test model.q == 0
        @test length(model.y_diff) == n - 1
        @test abs(model.phi[1] - phi_true) < 0.2
    end

    @testset "ARIMA(0,1,1) - IMA model" begin
        n = 300
        theta_true = 0.5

        # I(1) MA(1) process on the shared simulator (DGP-09 #798)
        y = dgp_arima(rng; theta=[theta_true], d=1, T=n).y

        model = estimate_arima(y, 0, 1, 1)

        @test model.p == 0
        @test model.d == 1
        @test model.q == 1
        @test isempty(model.phi)
        @test length(model.theta) == 1
    end

    @testset "ARIMA(p,0,q) matches ARMA(p,q)" begin
        y = randn(rng, 200)

        arima = estimate_arima(y, 1, 0, 1)
        arma = estimate_arma(y, 1, 1)

        @test arima.p == arma.p
        @test arima.q == arma.q
        @test abs(arima.phi[1] - arma.phi[1]) < 0.01
        @test abs(arima.theta[1] - arma.theta[1]) < 0.01
    end

    @testset "ARIMA with d=2" begin
        # I(2) process on the shared simulator (DGP-09 #798)
        y = dgp_arima(rng; d=2, T=200).y

        model = estimate_arima(y, 1, 2, 0)

        @test model.d == 2
        @test length(model.y_diff) == 198  # Two differences
    end
end

@testset "Forecasting" begin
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
        # (= μ + φ(y_T - μ)), not the pre-fix μ + φ·y_T which biased it by μ·φ.
        m = estimate_ar(y, 1; method=:mle)
        c, phi = m.c, m.phi[1]
        yhat = forecast(m, 1).forecast[1]
        @test yhat ≈ c + phi * y[end] atol=1e-8
        @test !isapprox(yhat, (c / (1 - phi)) + phi * y[end]; atol=1e-2)   # not the μ+φ·y_T bias
        @test isapprox(forecast(m, 60).forecast[end], c / (1 - phi); atol=0.3)  # multi-step -> μ
        # :ols already used the intercept convention; post-fix the two agree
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
        # ARIMA(0,1,0) random walk: forecast-error variance is σ²·h, and the band must be
        # forecast ± z·se. The old code integrated the differenced CI arrays (half-width linear
        # in h) but reported se = sqrt(cumsum(se_diff.^2)) (sqrt in h), so ci ≠ forecast ± z·se.
        y = dgp_arima(rng; d=1, T=300).y
        m = estimate_arima(y, 0, 1, 0; include_intercept=false)
        fc = forecast(m, 10; conf_level=0.95)
        z = 1.959963984540054   # Φ⁻¹(0.975)
        @test fc.ci_lower ≈ fc.forecast .- z .* fc.se atol=1e-10
        @test fc.ci_upper ≈ fc.forecast .+ z .* fc.se atol=1e-10
        @test fc.se ≈ sqrt(m.sigma2) .* sqrt.(1.0:10.0) rtol=1e-8
        @test issorted(fc.se)

        # ARIMA(1,1,0): the expanded operator φ*(L) = φ(L)(1-L) = [1+φ₁, -φ₁] carries the ψ
        # cross-terms the old _integrate_se dropped.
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

    @testset "Confidence interval coverage" begin
        # Generate known process
        phi = 0.5
        n = 200
        y = dgp_arima(rng; phi=[phi], T=n).y

        model = estimate_ar(y, 1)
        fc = forecast(model, 5; conf_level=0.95)

        @test fc.conf_level == 0.95
        @test all(fc.ci_lower .< fc.ci_upper)
    end

    @testset "StatsAPI predict with horizon" begin
        y = randn(rng, 200)
        model = estimate_ar(y, 2)

        # predict(model) returns fitted values
        @test length(predict(model)) == length(model.fitted)

        # predict(model, h) returns forecasts
        fc = predict(model, 5)
        @test length(fc) == 5
    end
end

@testset "Order Selection" begin
    @testset "Select correct AR order" begin
        # AR(2) data on the shared simulator (DGP-09 #798)
        n = 200
        phi_true = [0.5, 0.3]

        y = dgp_arima(rng; phi=phi_true, T=n).y

        result = select_arima_order(y, 2, 0; criterion=:bic)

        # BIC should select AR(2) or nearby
        @test result.best_p_bic in [1, 2]
        @test result.best_q_bic == 0
    end

    @testset "Select correct MA order" begin
        # Generate MA(1) data
        n = 200
        theta_true = 0.6

        y = dgp_arima(rng; theta=[theta_true], T=n).y

        result = select_arima_order(y, 0, 1; criterion=:bic)

        # BIC should select MA(1)
        @test result.best_p_bic == 0
        @test result.best_q_bic in [0, 1]
    end

    @testset "CSS common conditioning window for order comparability (T108 #207)" begin
        rng = Xoshiro(4242)
        y = dgp_arima(rng; phi=[0.6, -0.2], T=300).y
        m1 = estimate_arma(y, 1, 0; method=:css, include_intercept=true)
        m2 = estimate_arma(y, 2, 2; method=:css, include_intercept=true)
        m_max = 2
        # _css_ic scores every order on the SAME window residuals[m_max+1:end].
        for m in (m1, m2)
            r = m.residuals[m_max+1:end]; N = length(r); s2 = sum(abs2, r) / N
            ll = -N / 2 * (log(2π * s2) + 1)
            k = MacroEconometricModels._count_params(m.p, m.q; include_intercept=true)
            @test MacroEconometricModels._css_ic(m, m_max, :aic, true) ≈ -2ll + 2k atol=1e-8
            @test MacroEconometricModels._css_ic(m, m_max, :bic, true) ≈ -2ll + k * log(N) atol=1e-8
        end
        @test length(m1.residuals) - m_max == length(m2.residuals) - m_max   # identical N

        # Part A: a single :css model's BIC now uses n_eff = n - max(p,q).
        kA = MacroEconometricModels._count_params(m2.p, m2.q; include_intercept=true)
        n_eff = length(m2.residuals) - max(m2.p, m2.q)
        @test m2.bic ≈ -2 * m2.loglik + kA * log(n_eff) atol=1e-6

        # T159: BIC recovers the TRUE order (2,0) of the AR(2) DGP (BIC is consistent;
        # T=300 suffices here) — a mis-scaled likelihood or penalty changes the argmin.
        res = select_arima_order(y, 2, 2; method=:css, criterion=:bic, include_intercept=true)
        @test all(isfinite, res.bic_matrix)  # T159: (see note above)
        @test (res.best_p_bic, res.best_q_bic) == (2, 0)
        @test res.bic_matrix[res.best_p_bic+1, res.best_q_bic+1] == minimum(res.bic_matrix)
    end

    @testset "IC matrix dimensions" begin
        y = randn(rng, 200)
        result = select_arima_order(y, 1, 1)

        @test size(result.aic_matrix) == (2, 2)  # (max_p+1, max_q+1)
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

    @testset "auto_arima" begin
        # Random walk
        y = cumsum(randn(rng, 200))
        model = auto_arima(y; max_p=1, max_q=1, max_d=1)

        @test isa(model, AbstractARIMAModel)
    end
end

@testset "Edge Cases" begin
    @testset "AR(1) near unit root" begin
        phi = 0.99
        n = 200
        y = dgp_arima(rng; phi=[phi], T=n).y

        model = estimate_ar(y, 1)
        @test model.converged || model.method == :ols
        @test abs(model.phi[1]) < 1.0  # Should still be stationary
    end

    @testset "Short time series" begin
        y = randn(rng, 30)

        # Should still work with small n
        ar = estimate_ar(y, 1)
        @test length(ar.residuals) == 29

        ma = estimate_ma(y, 1)
        @test length(ma.residuals) == 30
    end

    @testset "p=0, q=0" begin
        y = randn(rng, 100)
        model = estimate_arma(y, 0, 0)

        @test isempty(model.phi)
        @test isempty(model.theta)
        @test abs(model.c - mean(y)) < 0.2
    end

    @testset "High order ARMA" begin
        y = randn(rng, 500)
        model = estimate_arma(y, 4, 3)

        @test model.p == 4
        @test model.q == 3
        @test length(model.phi) == 4
        @test length(model.theta) == 3
    end

    @testset "Input validation" begin
        y = randn(rng, 100)

        @test_throws ArgumentError estimate_ar(y, -1)
        @test_throws ArgumentError estimate_ma(y, -1)
        @test_throws ArgumentError estimate_arima(y, 1, -1, 0)

        # Too short
        y_short = randn(rng, 5)
        @test_throws ArgumentError estimate_ar(y_short, 1)
    end
end

@testset "Type Accessors" begin
    y = randn(rng, 200)

    ar = estimate_ar(y, 2)
    @test ar_order(ar) == 2
    @test ma_order(ar) == 0
    @test diff_order(ar) == 0

    ma = estimate_ma(y, 3)
    @test ar_order(ma) == 0
    @test ma_order(ma) == 3
    @test diff_order(ma) == 0

    arma = estimate_arma(y, 2, 1)
    @test ar_order(arma) == 2
    @test ma_order(arma) == 1
    @test diff_order(arma) == 0

    y_rw = dgp_arima(rng; d=1, T=200).y
    arima = estimate_arima(y_rw, 1, 1, 1)
    @test ar_order(arima) == 1
    @test ma_order(arima) == 1
    @test diff_order(arima) == 1
end

@testset "Display Methods" begin
    y = randn(rng, 200)

    ar = estimate_ar(y, 2)
    @test contains(repr(ar), "AR(2)")

    ma = estimate_ma(y, 1)
    @test contains(repr(ma), "MA(1)")

    arma = estimate_arma(y, 1, 1)
    @test contains(repr(arma), "ARMA(1,1)")

    y_rw = dgp_arima(rng; d=1, T=200).y
    arima = estimate_arima(y_rw, 1, 1, 0)
    @test contains(repr(arima), "ARIMA(1,1,0)")

    fc = forecast(ar, 5)
    @test contains(repr(fc), "Forecast")

    result = select_arima_order(y, 2, 2)
    @test contains(repr(result), "Order Selection")
end

@testset "Numerical Stability" begin
    @testset "Large variance data" begin
        y = 1000 .* randn(rng, 200)
        model = estimate_ar(y, 1)
        @test !isnan(model.loglik)
        @test !isinf(model.loglik)
    end

    @testset "Small variance data" begin
        y = 0.001 .* randn(rng, 200)
        model = estimate_ar(y, 1)
        @test !isnan(model.loglik)
    end

    @testset "Data with trend" begin
        y = collect(1.0:200.0) .+ randn(rng, 200)
        # First difference should remove trend
        model = estimate_arima(y, 1, 1, 0)
        @test !isnan(model.loglik)
    end
end

@testset "fit Interface" begin
    y = randn(rng, 200)

    ar = fit(ARModel, y, 2)
    @test isa(ar, ARModel)

    ma = fit(MAModel, y, 1)
    @test isa(ma, MAModel)

    arma = fit(ARMAModel, y, 1, 1)
    @test isa(arma, ARMAModel)

    y_rw = dgp_arima(rng; d=1, T=200).y
    arima = fit(ARIMAModel, y_rw, 1, 1, 0)
    @test isa(arima, ARIMAModel)
end

# =============================================================================
# StatsAPI Interface Tests for MA, ARMA, ARIMA
# =============================================================================

@testset "StatsAPI Interface - MA Model" begin
    rng = Xoshiro(7000)
    n = 300
    # MA(1) data on the shared simulator (DGP-09 #798)
    theta_true = 0.6
    y = dgp_arima(rng; theta=[theta_true], T=n).y

    model = estimate_ma(y, 1)

    # nobs
    @test nobs(model) == n
    @test nobs(model) == length(model.y)

    # dof: p + q + 2 (intercept + sigma2) = 0 + 1 + 2 = 3
    @test dof(model) == 3

    # StatsAPI.dof_residual
    @test StatsAPI.dof_residual(model) == length(model.residuals) - dof(model) + 1

    # coef: [intercept, theta]
    c = coef(model)
    @test length(c) == 2
    @test c[1] ≈ model.c
    @test c[2] ≈ model.theta[1]

    # residuals
    r = residuals(model)
    @test length(r) == length(model.residuals)
    @test r == model.residuals

    # predict (fitted values)
    f = predict(model)
    @test length(f) == length(model.fitted)
    @test f == model.fitted

    # fitted + residuals ≈ y (for the effective sample)
    y_eff = model.y[end-length(r)+1:end]
    @test isapprox(f + r, y_eff, atol=1e-8)

    # loglikelihood
    ll = loglikelihood(model)
    @test !isnan(ll)
    # T159: kept — excludes the Inf==Inf escape hatch of the identity below.
    @test isfinite(ll)
    @test ll == model.loglik
    # T159: Gaussian ll at σ²≈1, n=300 is ≈-409; a sign flip (reporting the
    # minimization objective instead of the maximized likelihood) gives +409.
    @test ll < 0

    # aic, bic
    @test !isnan(aic(model))
    @test !isnan(bic(model))
    @test aic(model) == model.aic
    @test bic(model) == model.bic
    # T159: exact definitional IC wiring (k=dof, N=n_resid for :css_mle).
    @test aic(model) ≈ -2 * ll + 2 * dof(model) atol = 1e-8
    @test bic(model) ≈ -2 * ll + dof(model) * log(length(r)) atol = 1e-8

    # r2
    r2_val = r2(model)
    @test 0 <= r2_val <= 1 || r2_val ≈ 0  # Can be 0 for weak fit

    # islinear
    @test islinear(model) == true

    # ar_order, ma_order, diff_order
    @test MacroEconometricModels.ar_order(model) == 0
    @test MacroEconometricModels.ma_order(model) == 1
    @test MacroEconometricModels.diff_order(model) == 0
end

@testset "StatsAPI Interface - MA(2) Model" begin
    rng = Xoshiro(7100)
    n = 300
    y = dgp_arima(rng; theta=[0.5, -0.3], T=n).y

    model = estimate_ma(y, 2)

    @test nobs(model) == n
    @test dof(model) == 4  # 0 + 2 + 2
    c = coef(model)
    @test length(c) == 3  # intercept + 2 theta
    @test islinear(model)
end

@testset "StatsAPI Interface - ARMA Model" begin
    rng = Xoshiro(7200)
    n = 400
    # ARMA(1,1) data on the shared simulator (DGP-09 #798)
    phi_true = 0.5
    theta_true = 0.3
    y = dgp_arima(rng; phi=[phi_true], theta=[theta_true], T=n).y

    model = estimate_arma(y, 1, 1)

    # nobs
    @test nobs(model) == n

    # dof: p + q + 2 = 1 + 1 + 2 = 4
    @test dof(model) == 4

    # StatsAPI.dof_residual
    @test StatsAPI.dof_residual(model) == length(model.residuals) - dof(model) + 1

    # coef: [intercept, phi, theta]
    c = coef(model)
    @test length(c) == 3

    # residuals and fitted
    r = residuals(model)
    f = predict(model)
    @test length(r) > 0
    @test length(f) > 0
    @test length(r) == length(f)
    y_eff = model.y[end-length(r)+1:end]
    @test isapprox(f + r, y_eff, atol=1e-8)

    # T159: loglik sign pin (Gaussian ll ≈-541 here; objective/likelihood sign
    # confusion gives +541) + exact definitional IC wiring (k=dof, N=n_resid).
    ll_arma = loglikelihood(model)
    @test isfinite(ll_arma) && ll_arma < 0  # T159: (see note above)
    @test aic(model) ≈ -2 * ll_arma + 2 * dof(model) atol = 1e-8
    @test bic(model) ≈ -2 * ll_arma + dof(model) * log(length(r)) atol = 1e-8

    # r2
    r2_val = r2(model)
    @test r2_val >= 0

    @test islinear(model)

    # ar_order, ma_order, diff_order
    @test MacroEconometricModels.ar_order(model) == 1
    @test MacroEconometricModels.ma_order(model) == 1
    @test MacroEconometricModels.diff_order(model) == 0
end

@testset "StatsAPI Interface - ARMA(2,1) Model" begin
    rng = Xoshiro(7300)
    n = 400
    y = dgp_arima(rng; phi=[0.4, 0.2], theta=[0.3], T=n).y

    model = estimate_arma(y, 2, 1)

    @test nobs(model) == n
    @test dof(model) == 5  # 2 + 1 + 2
    c = coef(model)
    @test length(c) == 4  # intercept + 2 phi + 1 theta
end

@testset "StatsAPI Interface - ARIMA Model" begin
    rng = Xoshiro(7400)
    n = 300
    # ARIMA(1,1,1) data on the shared simulator (DGP-09 #798)
    y = dgp_arima(rng; phi=[0.5], theta=[0.3], d=1, T=n).y

    model = estimate_arima(y, 1, 1, 1)

    # nobs (on original series)
    @test nobs(model) == n

    # dof: p + q + 2 = 1 + 1 + 2 = 4
    @test dof(model) == 4

    # StatsAPI.dof_residual
    @test StatsAPI.dof_residual(model) == length(model.residuals) - dof(model) + 1

    # coef: [intercept, phi, theta]
    c = coef(model)
    @test length(c) == 3

    # residuals and fitted
    r = residuals(model)
    f = predict(model)
    @test length(r) > 0
    @test length(f) > 0

    # T159: sign pin (ll ≈-434; sign flip gives +434) + exact IC wiring. Note N
    # is the effective residual count (299 after differencing), not nobs=300.
    ll_arima = loglikelihood(model)
    @test isfinite(ll_arima) && ll_arima < 0  # T159: (see note above)
    @test aic(model) ≈ -2 * ll_arima + 2 * dof(model) atol = 1e-8
    @test bic(model) ≈ -2 * ll_arima + dof(model) * log(length(r)) atol = 1e-8

    # r2
    r2_val = r2(model)
    @test r2_val >= 0

    @test islinear(model)

    # ar_order, ma_order, diff_order
    @test MacroEconometricModels.ar_order(model) == 1
    @test MacroEconometricModels.ma_order(model) == 1
    @test MacroEconometricModels.diff_order(model) == 1

    # ARIMA-specific fields
    @test length(model.y_diff) == n - 1
    @test model.d == 1
    @test model.p == 1
    @test model.q == 1
end

@testset "StatsAPI Interface - ARIMA(2,1,0) Model" begin
    rng = Xoshiro(7500)
    n = 300
    y = dgp_arima(rng; phi=[0.4, 0.2], d=1, T=n).y

    model = estimate_arima(y, 2, 1, 0)

    @test nobs(model) == n
    @test dof(model) == 4  # 2 + 0 + 2
    c = coef(model)
    @test length(c) == 3  # intercept + 2 phi + 0 theta
    @test MacroEconometricModels.diff_order(model) == 1
end

@testset "StatsAPI Interface - ARIMA(0,1,2) Model" begin
    rng = Xoshiro(7600)
    n = 300
    y = dgp_arima(rng; theta=[0.4, -0.2], d=1, T=n).y

    model = estimate_arima(y, 0, 1, 2)

    @test nobs(model) == n
    @test dof(model) == 4  # 0 + 2 + 2
    c = coef(model)
    @test length(c) == 3  # intercept + 0 phi + 2 theta
end

@testset "StatsAPI consistency checks" begin
    rng = Xoshiro(7700)

    # For each model type, check StatsAPI.dof_residual == nobs_residuals - dof + 1
    y = randn(rng, 300)

    for (ModelType, args) in [
        (MAModel, (y, 2)),
        (ARMAModel, (y, 1, 1)),
    ]
        model = fit(ModelType, args...)
        @test StatsAPI.dof_residual(model) == length(residuals(model)) - dof(model) + 1
    end

    y_rw = dgp_arima(rng; d=1, T=300).y
    model_arima = fit(ARIMAModel, y_rw, 1, 1, 1)
    @test StatsAPI.dof_residual(model_arima) == length(residuals(model_arima)) - dof(model_arima) + 1
end

@testset "Display methods - MA/ARMA/ARIMA" begin
    rng = Xoshiro(7800)
    y = randn(rng, 200)
    y_rw = dgp_arima(rng; d=1, T=200).y

    # MA show
    ma = estimate_ma(y, 1)
    io = IOBuffer()
    show(io, ma)
    output = String(take!(io))
    @test occursin("MA(1)", output)
    @test occursin("θ[1]", output)

    # ARMA show
    arma = estimate_arma(y, 1, 1)
    io = IOBuffer()
    show(io, arma)
    output = String(take!(io))
    @test occursin("ARMA(1,1)", output)
    @test occursin("φ[1]", output)
    @test occursin("θ[1]", output)

    # ARIMA show
    arima = estimate_arima(y_rw, 1, 1, 1)
    io = IOBuffer()
    show(io, arima)
    output = String(take!(io))
    @test occursin("ARIMA(1,1,1)", output)
end

@testset "ARIMA d=2 (double differencing)" begin
    rng = Xoshiro(6001)
    # I(2) series on the shared simulator (DGP-09 #798)
    y_i2 = dgp_arima(rng; d=2, T=200).y
    m = estimate_arima(y_i2, 1, 2, 1; method=:css_mle)
    @test m isa MacroEconometricModels.ARIMAModel{Float64}
    @test m.d == 2
    fc = forecast(m, 5)
    @test length(fc.forecast) == 5
end

@testset "auto_arima include_intercept=false" begin
    rng = Xoshiro(6002)
    y = randn(rng, 100)
    m = auto_arima(y; include_intercept=false, max_p=1, max_q=1)
    @test m isa MacroEconometricModels.AbstractARIMAModel
    fc = forecast(m, 3)
    @test length(fc.forecast) == 3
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

@testset "Forecast with conf_level=0.99" begin
    rng = Xoshiro(6004)
    y = randn(rng, 100)
    m = estimate_ar(y, 2)
    fc = forecast(m, 5; conf_level=0.99)
    @test length(fc.forecast) == 5
    @test all(fc.ci_upper .> fc.ci_lower)
    # 99% CI should be wider than default 95%
    fc95 = forecast(m, 5; conf_level=0.95)
    @test all(fc.ci_upper .- fc.ci_lower .>= fc95.ci_upper .- fc95.ci_lower .- 1e-10)
end

@testset "conf_level accepts Real" begin
    rng = Xoshiro(42)
    y = cumsum(randn(rng, 100))
    m = estimate_ar(y, 2)
    # Should accept Float64 and Float32 without error
    fc1 = forecast(m, 5; conf_level=0.9)
    @test fc1.conf_level ≈ 0.9
    fc2 = forecast(m, 5; conf_level=Float32(0.9))
    @test fc2.conf_level ≈ Float32(0.9) atol=1e-6
end

# =============================================================================
# Stepwise auto_arima (Hyndman-Khandakar 2008)
# =============================================================================

@testset "auto_arima stepwise search" begin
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
        # Stepwise may not find the exact same model, but BIC should be close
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
        # Only (0,0) is admissible; the _fit_and_cache bounds guard (parenthesized so the
        # full ||-chain gates the early return) must never admit an out-of-bounds order.
        rng = Xoshiro(7007)
        y = randn(rng, 120)
        m = auto_arima(y; max_p=0, max_q=0, max_d=0, stepwise=true)
        @test m isa MacroEconometricModels.AbstractARIMAModel
        @test ar_order(m) == 0
        @test ma_order(m) == 0
    end

    @testset "d≥3 forecast integration exact (#209 R-22)" begin
        M = MacroEconometricModels
        # A degree-d polynomial trend is continued EXACTLY when its constant d-th
        # difference is integrated back. The previous d≥3 branch used a wrong binomial
        # boundary term.
        for d in 1:4
            f(t) = float(t)^d - 2.0 * t + 7.0        # degree exactly d for d ≥ 1
            n = 14
            h = 6
            y = Float64[f(t) for t in 1:n]
            dvec = copy(y)
            for _ in 1:d
                dvec = diff(dvec)
            end
            fc_diff = fill(dvec[end], h)             # true constant d-th difference
            fc = M._integrate_forecasts(y, fc_diff, d)
            @test isapprox(fc, Float64[f(n + j) for j in 1:h]; rtol=1e-7)
        end
    end

    @testset "_select_d_heuristic ADF iteration (#209 R-24)" begin
        M = MacroEconometricModels
        # `randn(::MersenneTwister)` is NOT stream-stable across Julia versions
        # (the 1.10 vs 1.11+ streams differ), and this is a unit-root test decided
        # right at the 5% threshold — a seeded random draw therefore spuriously
        # rejected the unit root on Julia LTS. Build the innovations from a
        # self-contained LCG (UInt64 arithmetic wraps mod 2^64) so the series, and
        # hence the ADF verdict, are identical on every Julia version and platform.
        _lcg_uniform(n::Int, seed::UInt64) = begin
            x = seed
            out = Vector{Float64}(undef, n)
            for i in 1:n
                x = 0x5851f42d4c957f2d * x + 0x14057b7ef767814f
                out[i] = Float64(x >> 11) / Float64(UInt64(1) << 53) - 0.5   # U(-0.5, 0.5)
            end
            out
        end
        innov = _lcg_uniform(180, UInt64(2409))
        # I(1) random walk → ADF fails to reject at d=0, rejects after one difference ⇒ d ≥ 1
        rw = cumsum(innov)
        @test M._select_d_heuristic(rw, 2) >= 1
        # I(0) innovations → ADF rejects immediately ⇒ d = 0
        @test M._select_d_heuristic(innov, 2) == 0
    end
end

@testset "ARMA Kalman scalar-observation specialization (#210 box F)" begin
    # Box F specializes the scalar-observation Kalman update in `_kalman_filter_arma`: the 1×1
    # innovation variance is carried as a scalar `f` and the state/covariance updates `mul!` into
    # preallocated r-vectors / r×r buffers (with R Q R' formed once) instead of allocating small
    # matrices each step. Matrix-chain re-association reorders a few reductions, so loglik /
    # residuals / fitted must equal the dense-matrix form (the pre-refactor algorithm,
    # reconstructed here) to rtol≈1e-10.
    M = MacroEconometricModels

    # Faithful dense-matrix reference = the pre-refactor per-step update.
    function dense_kalman_ref(y, c, phi, theta, sigma2)
        Z, T_mat, R, Q, H, r = M._arma_state_space(c, phi, theta, sigma2, length(phi), length(theta))
        a, P = M._initialize_state(T_mat, R, Q, r, Float64)
        n = length(y); res = zeros(n); fit = zeros(n); ll = 0.0
        for t in 1:n
            y_pred = c + dot(Z, a); fit[t] = y_pred; v = y[t] - y_pred
            F = Z * P * Z' .+ H; f = F[1, 1]
            if f < 1e-12
                res[t] = v; a = T_mat * a; P = T_mat*P*T_mat' + R*Q*R'; continue
            end
            ll -= 0.5*(log(2π) + log(f) + v^2/f); res[t] = v
            K = T_mat * P * Z' / f
            a = T_mat*a + K*v
            P = T_mat*P*T_mat' + R*Q*R' - K*(K'*f)
            P = (P + P')/2
        end
        ll, res, fit
    end

    # Exercise several (p,q) shapes, including a pure-AR, pure-MA, and mixed model.
    cases = [(0.1, [0.5, -0.2], [0.3], 1.1),
             (0.0, [0.7], Float64[], 0.8),
             (-0.2, Float64[], [0.4, 0.1], 1.3),
             (0.05, [0.3, 0.2, -0.1], [0.5], 0.9)]
    rng = Random.Xoshiro(2024)
    y = zeros(160)
    for t in 2:160
        y[t] = 0.55*y[t-1] + randn(rng)
    end
    for (c, phi, theta, sigma2) in cases
        ll, res, fit = M._kalman_filter_arma(y, c, phi, theta, sigma2)
        ll0, res0, fit0 = dense_kalman_ref(y, c, phi, theta, sigma2)
        @test isapprox(ll, ll0; rtol=1e-10)
        @test isapprox(res, res0; rtol=1e-10)
        @test isapprox(fit, fit0; rtol=1e-10)
        # T159: res/fit finiteness is subsumed by the array ≈ pins above (they fail
        # on any non-finite element); kept belt-and-braces. ll gets a sign pin:
        # Gaussian ll at σ²≈1, n=160 is ≈-220; reporting the min-objective flips it.
        @test all(isfinite, res) && all(isfinite, fit)  # T159: (see note above)
        @test isfinite(ll) && ll < 0  # T159: (see note above)
    end

    # Loglik-only MLE fast path (kernel with store=nothing) agrees with the full filter (T147/#246).
    for (c, phi, theta, sigma2) in cases
        @test M._arma_loglik(y, c, phi, theta, sigma2) ≈ M._kalman_filter_arma(y, c, phi, theta, sigma2)[1]
    end

    # End-to-end: a fitted ARIMA is unaffected (loglik reproduces on a fixed seed).
    rng = Xoshiro(314)
    yr = 0.1 .+ cumsum(0.5 .* randn(rng, 200) .+ 0.3 .* [0.0; randn(rng, 199)])
    m1 = estimate_arima(yr, 1, 0, 1)
    m2 = estimate_arima(yr, 1, 0, 1)
    @test loglikelihood(m1) == loglikelihood(m2)
    ll_m1 = loglikelihood(m1)
    # T159: kept — excludes the Inf==Inf escape hatch of the determinism pin.
    @test isfinite(ll_m1)
    @test ll_m1 < 0   # Gaussian ll ≈-138 here; reporting the min-objective flips the sign
end

@testset "DIAG-05 ARIMA non-convergence & boundary root warnings" begin
    rng = Xoshiro(98210)
    y_diag = dgp_arima(rng; phi=[0.5, -0.2], theta=[0.4, 0.2], T=250).y
    tl = Test.TestLogger()  # default respect_maxlog=true
    Base.CoreLogging.with_logger(tl) do
        for _ in 1:5
            m = estimate_arima(y_diag, 2, 0, 2; max_iter=2)
            @test !m.converged
            @test m.iterations <= 2
        end
    end
    @test count(r -> occursin("did not converge", r.message), tl.logs) == 5

    # Stationary estimation stays silent; near-unit AR/MA triggers boundary warning
    y_stat = dgp_arima(Xoshiro(98211); phi=[0.5], T=200).y
    @test_nowarn estimate_ar(y_stat, 1; method=:ols)
    @test_logs (:warn, r"near the unit circle|boundary") MacroEconometricModels._check_arima_boundary_roots(
        "estimate_ar", [0.9995], Float64[])
    @test_logs (:warn, r"near the unit circle|boundary") MacroEconometricModels._check_arima_boundary_roots(
        "estimate_ma", Float64[], [0.9995])
end
