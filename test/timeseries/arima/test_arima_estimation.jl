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

@testset "AR Model Estimation" begin
    rng = Xoshiro(42)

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
    rng = Xoshiro(43)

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
    rng = Xoshiro(44)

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
    rng = Xoshiro(45)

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

@testset "Edge Cases" begin
    rng = Xoshiro(46)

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

@testset "Numerical Stability" begin
    rng = Xoshiro(47)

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

@testset "ARMA Estimation Methods & Fallback Paths" begin
    @testset "estimate_arma css_mle method" begin
        rng = Random.Xoshiro(1234)
        y = randn(rng, 200)
        m = estimate_arma(y, 1, 1; method=:css_mle)
        @test m isa ARMAModel
        @test m.method == :css_mle
        @test length(m.phi) == 1
        @test length(m.theta) == 1
        @test m.loglik < 0  # T159: ARMA Gaussian ll on randn data
    end

    @testset "estimate_arma unknown method" begin
        y = randn(Random.Xoshiro(1447), 100)
        @test_throws ArgumentError estimate_arma(y, 1, 1; method=:unknown)
    end

    @testset "_yule_walker singular fallback" begin
        # A constant series has zero autocorrelation -> singular Toeplitz matrix
        y_const = fill(3.0, 100)
        phi = MacroEconometricModels._yule_walker(y_const, 2)
        @test length(phi) == 2
        # Fallback is a finite small init for the optimizer
        @test all(isfinite, phi)
    end

    @testset "_arima_mle_stderror Hessian catch" begin
        # Estimate an MA(1) with near-degenerate data to stress the Hessian
        rng = Random.Xoshiro(777)
        y = randn(rng, 50)
        m = estimate_ma(y, 1; method=:mle)
        se = stderror(m)
        @test length(se) == 2  # c + theta
        @test all(isfinite, se)
        @test all(se .>= 0)

        # Very short series where MLE may produce a near-singular Hessian
        y_short = randn(rng, 15)
        m_short = estimate_ma(y_short, 1; method=:css)
        se_short = stderror(m_short)
        @test length(se_short) == 2
    end
end

@testset "ARMA Kalman scalar-observation specialization (#210 box F)" begin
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
        @test all(isfinite, res) && all(isfinite, fit)
        @test isfinite(ll) && ll < 0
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
