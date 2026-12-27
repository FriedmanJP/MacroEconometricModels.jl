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
using ForwardDiff

struct _DummyARIMAModel_W4 <: AbstractARIMAModel{Float64} end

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

        # Check invertibility: 1 + θ₁z + ... + θ_q z^q has companion first row -θ (TS1-C1)
        if model.q > 0
            q = model.q
            if q == 1
                @test abs(model.theta[1]) < 1.0
            else
                F = zeros(q, q)
                F[1, :] = -model.theta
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
    rng = Xoshiro(98211)
    y_stat = dgp_arima(rng; phi=[0.5], T=200).y
    @test_nowarn estimate_ar(y_stat, 1; method=:ols)
    @test_logs (:warn, r"near the unit circle|boundary") MacroEconometricModels._check_arima_boundary_roots(
        "estimate_ar", [0.9995], Float64[])
    @test_logs (:warn, r"near the unit circle|boundary") MacroEconometricModels._check_arima_boundary_roots(
        "estimate_ma", Float64[], [0.9995])
end

@testset "Wave 2 Econometric Rigor: Invertibility, MLE Hessian/vcov & Intercept Hygiene" begin
    M = MacroEconometricModels

    @testset "TS1-C1: Double-sided MA(2) invertibility & truncation sign" begin
        # Invertible triangle for 1 + θ₁z + θ₂z² = 0: |θ₂| < 1, θ₂ + θ₁ > -1, θ₂ - θ₁ > -1.
        # θ = [0.6, 0.6]: roots at (-0.6 ± i√2.04)/1.2 -> |z| = √(1/0.6) > 1 (INVERTIBLE)
        @test M._is_invertible([0.6, 0.6]) == true
        # θ = [0.6, -0.6]: 1 + 0.6z - 0.6z² has root z ≈ -0.884 inside unit circle (NON-INVERTIBLE)
        @test M._is_invertible([0.6, -0.6]) == false
        @test M._is_invertible([-0.6, -0.6]) == false
        @test M._is_invertible([0.6, 0.6]) != M._is_invertible([0.6, -0.6])
        @test M._is_invertible([NaN, 0.2]) == false
        @test M._is_invertible([Inf, 0.2]) == false

        # _truncate_to_invertible leaves invertible vectors untouched and projects non-invertible ones
        @test M._truncate_to_invertible([0.6, 0.6]) ≈ [0.6, 0.6] atol=1e-12
        trunc_bad = M._truncate_to_invertible([0.6, -0.6])
        @test M._is_invertible(trunc_bad)
        F_bad = [-trunc_bad[1] -trunc_bad[2]; 1.0 0.0]
        @test maximum(abs, eigvals(F_bad)) < 1.0

        # End-to-end MA(2) MLE recovery at θ = [0.6, 0.6] (previously rejected by TS1-C1!)
        rng = Xoshiro(20261)
        y_ma2 = dgp_arima(rng; theta=[0.6, 0.6], sigma=1.0, T=800).y
        m_ma2 = estimate_ma(y_ma2, 2; method=:css_mle)
        @test m_ma2.converged
        @test M._is_invertible(m_ma2.theta)
        @test m_ma2.theta[1] ≈ 0.6 atol=0.12
        @test m_ma2.theta[2] ≈ 0.6 atol=0.12
    end

    @testset "TS1-C4: Non-zero mean AR(1) & ARMA(1,1) MLE vcov/stderror vs FD Hessian & OLS" begin
        # Non-zero mean AR(1): y_t = 15 + 0.85 y_{t-1} + ε_t (unconditional mean μ = 100)
        rng = Xoshiro(20262)
        y_hi = dgp_arima(rng; phi=[0.85], c=15.0, sigma=1.0, T=500).y
        m_mle = estimate_ar(y_hi, 1; method=:mle)
        m_ols = estimate_ar(y_hi, 1; method=:ols)
        se_mle = stderror(m_mle)
        se_ols = stderror(m_ols)
        V_mle = vcov(m_mle)
        V_ols = vcov(m_ols)

        @test all(isfinite, se_mle) && all(se_mle .> 0)
        @test isapprox(se_mle, se_ols; rtol=0.15)
        @test size(V_mle) == (2, 2)
        @test V_mle ≈ V_mle' atol=1e-12
        @test isposdef(Symmetric(V_mle))
        @test sqrt.(diag(V_mle)) ≈ se_mle atol=1e-12
        # Off-diagonal Cov(ĉ, φ̂) must be strictly non-zero (negative when μ > 0)
        @test V_mle[1, 2] < -0.05
        @test isapprox(V_mle[1, 2], V_ols[1, 2]; rtol=0.2)

        # Direct finite-difference Hessian oracle in (μ, φ, log σ²) + delta-method Jacobian
        mu_hat = m_mle.c / (1 - m_mle.phi[1])
        p_opt = [mu_hat, m_mle.phi[1], log(m_mle.sigma2)]
        f_nll = p -> M._arma_negloglik(p, y_hi, 1, 0; include_intercept=true)
        h_fd = 1e-5
        H_fd = zeros(3, 3)
        for i in 1:3, j in i:3
            ei = zeros(3); ei[i] = h_fd
            ej = zeros(3); ej[j] = h_fd
            val = (f_nll(p_opt + ei + ej) - f_nll(p_opt + ei - ej) -
                   f_nll(p_opt - ei + ej) + f_nll(p_opt - ei - ej)) / (4 * h_fd^2)
            H_fd[i, j] = H_fd[j, i] = val
        end
        C_fd = inv(H_fd)[1:2, 1:2]
        J = [1 - m_mle.phi[1]  -mu_hat; 0.0  1.0]
        V_fd = J * C_fd * J'
        @test V_mle ≈ V_fd rtol=1e-2

        # Non-zero mean ARMA(1,1) MLE vcov & stderror
        rng = Xoshiro(20263)
        y_arma = dgp_arima(rng; phi=[0.7], theta=[0.4], c=6.0, sigma=1.0, T=400).y
        m_arma = estimate_arma(y_arma, 1, 1; method=:css_mle)
        V_arma = vcov(m_arma)
        se_arma = stderror(m_arma)
        @test size(V_arma) == (3, 3)
        @test V_arma ≈ V_arma' atol=1e-12
        @test all(isfinite, se_arma) && all(se_arma .> 0)
        @test abs(V_arma[1, 2]) > 1e-4  # full non-diagonal covariance (TS1-H11)
    end

    @testset "TS1-H11 & L5: ARMA(0,0) no-intercept σ², dof/coef hygiene & constant-series guard" begin
        rng = Xoshiro(20264)
        y_shift = 10.0 .+ randn(rng, 400)
        m_wn0 = estimate_arma(y_shift, 0, 0; include_intercept=false)
        @test m_wn0.c == 0.0
        @test m_wn0.sigma2 ≈ mean(abs2, y_shift) atol=1e-10
        @test m_wn0.sigma2 > 90.0   # must NOT demean around sample mean when include_intercept=false
        @test isempty(coef(m_wn0))
        @test isempty(stderror(m_wn0))
        @test size(vcov(m_wn0)) == (0, 0)
        @test dof(m_wn0) == 1       # σ² only
        @test aic(m_wn0) ≈ -2 * loglikelihood(m_wn0) + 2 * dof(m_wn0) atol=1e-8

        # AR(1) and ARMA(1,1) without intercept omit fixed-zero c from coef/stderror/vcov/dof
        rng = Xoshiro(20265)
        y_ar = dgp_arima(rng; phi=[0.6], T=300).y
        for meth in (:ols, :mle)
            m_ni = estimate_ar(y_ar, 1; method=meth, include_intercept=false)
            @test m_ni.c == 0.0
            @test length(coef(m_ni)) == 1
            @test coef(m_ni)[1] == m_ni.phi[1]
            @test length(stderror(m_ni)) == 1
            @test size(vcov(m_ni)) == (1, 1)
            @test dof(m_ni) == 2
            @test aic(m_ni) ≈ -2 * loglikelihood(m_ni) + 2 * dof(m_ni) atol=1e-8
            @test !occursin("Constant", sprint(show, m_ni))
        end

        # ARIMA(0,1,0) random walk r2 is computed on y_diff (near 0, not ~0.99 on levels)
        rng = Xoshiro(20266)
        y_rw = cumsum(randn(rng, 300))
        m_rw = estimate_arima(y_rw, 0, 1, 0; include_intercept=false)
        @test r2(m_rw) < 0.05

        # _innovations_algorithm on constant series returns finite zeros (no NaN)
        theta_const = M._innovations_algorithm(fill(5.0, 100), 2)
        @test length(theta_const) == 2
        @test all(isfinite, theta_const)
        @test all(iszero, theta_const)
    end

    @testset "Wave 4B A19 & ADR-02: CSS conditioning, equivariance, CSS vcov oracle & abstract fallback" begin
        M = MacroEconometricModels
        rng = Xoshiro(20401)
        y = dgp_arima(rng; phi=[0.55], theta=[0.35], c=0.2, sigma=1.0, T=250).y

        m0 = estimate_arma(y, 1, 1; method=:css)
        m_shift = estimate_arma(y .+ 1000.0, 1, 1; method=:css)
        m_scale = estimate_arma(50.0 .* y, 1, 1; method=:css)

        # Pillar 3: Strict location & scale equivariance under CSS
        @test m_shift.phi ≈ m0.phi atol=1e-10
        @test m_shift.theta ≈ m0.theta atol=1e-10
        @test m_shift.sigma2 ≈ m0.sigma2 rtol=1e-10
        @test r2(m_shift) ≈ r2(m0) atol=1e-10
        @test m_shift.c ≈ m0.c + 1000.0 * (1.0 - sum(m0.phi)) atol=1e-8

        @test m_scale.phi ≈ m0.phi atol=1e-10
        @test m_scale.theta ≈ m0.theta atol=1e-10
        @test m_scale.sigma2 ≈ 2500.0 * m0.sigma2 rtol=1e-10
        @test r2(m_scale) ≈ r2(m0) atol=1e-10

        # Post-conditioning dof_residual & show included observations alignment
        n_eff = length(y) - 1
        @test StatsAPI.dof_residual(m0) == n_eff - dof(m0) + 1
        @test occursin(string(n_eff), sprint(show, m0))

        # Pillar 1: CSS vcov matches independent FD Hessian of S(ψ)/(2σ̂²) & shift-invariance on (φ, θ)
        V0 = vcov(m0)
        V_shift = vcov(m_shift)
        @test size(V0) == (3, 3)
        @test V0 ≈ V0' atol=1e-12
        @test isposdef(Symmetric(V0))
        @test sqrt.(diag(V0)) ≈ stderror(m0) atol=1e-12
        @test V_shift[2:3, 2:3] ≈ V0[2:3, 2:3] rtol=1e-4

        y_bar = mean(y)
        y_c = y .- y_bar
        c_c = m0.c - y_bar * (1.0 - m0.phi[1])
        p_c = [c_c, m0.phi[1], m0.theta[1]]
        f_css = par -> M._css_objective(par, y_c, 1, 1; include_intercept=true) / (2.0 * m0.sigma2)
        h_fd = 1e-5
        H_fd = zeros(3, 3)
        for i in 1:3, j in 1:3
            ei = zeros(3); ei[i] = h_fd
            ej = zeros(3); ej[j] = h_fd
            H_fd[i, j] = (f_css(p_c + ei + ej) - f_css(p_c + ei - ej) -
                          f_css(p_c - ei + ej) + f_css(p_c - ei - ej)) / (4 * h_fd^2)
        end
        J_shift = [1.0 -y_bar 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0]
        V_fd = J_shift * inv(Symmetric(0.5 .* (H_fd .+ H_fd'))) * J_shift'
        @test V0 ≈ V_fd rtol=1e-4

        # Pillar 1: AR(1) via CSS matches closed-form post-conditioning OLS covariance σ²_ML (X'X)⁻¹
        m_ar_css = estimate_arma(y, 1, 0; method=:css)
        X_ar = hcat(ones(length(y) - 1), y[1:end-1])
        V_ols_ml = m_ar_css.sigma2 .* inv(X_ar' * X_ar)
        @test vcov(m_ar_css) ≈ V_ols_ml rtol=1e-4

        # Noiseless exact AR(1) OLS floors log(sigma2) at floatmin (no -Inf/Inf)
        y_exact = zeros(50); y_exact[1] = 1.0
        for t in 2:50; y_exact[t] = 0.5 * y_exact[t - 1]; end
        m_ex = estimate_ar(y_exact, 1; method=:ols)
        @test isfinite(m_ex.loglik) && isfinite(m_ex.aic) && isfinite(m_ex.bic)

        # ADR-02: abstract fallback throws ArgumentError
        @test_throws ArgumentError StatsAPI.vcov(_DummyARIMAModel_W4())
    end

    @testset "Exact ForwardDiff AD through _arma_negloglik (MA(2), ARMA(1,1), ARMA(1,2) & zero-root corners)" begin
        rng = Xoshiro(20261)
        y_ma2 = dgp_arima(rng; theta=[0.6, 0.6], sigma=1.0, T=800).y
        rng = Xoshiro(20262)
        y_hi = dgp_arima(rng; phi=[0.85], c=15.0, sigma=1.0, T=500).y

        function _central_fd_grad(f, x; h=1e-4)
            g = zeros(length(x))
            for i in eachindex(x)
                xp1 = copy(x); xp1[i] += h
                xm1 = copy(x); xm1[i] -= h
                xp2 = copy(x); xp2[i] += 2 * h
                xm2 = copy(x); xm2[i] -= 2 * h
                g[i] = (-f(xp2) + 8 * f(xp1) - 8 * f(xm1) + f(xm2)) / (12 * h)
            end
            return g
        end

        for (y_case, p_ord, q_ord, p0) in (
            (y_ma2, 0, 2, [0.05, 0.55, 0.50, 0.10]),   # pure MA(2), p == 0 closed-form P1
            (y_ma2, 0, 2, [0.0, 0.0, 0.0, 0.0]),       # MA(2) at θ = 0 (guards Chandrasekhar freeze)
            (y_hi,  1, 1, [98.0, 0.75, 0.25, 0.05]),   # ARMA(1,1), p >= 1 Lyapunov AD
            (y_hi,  1, 1, [98.0, 0.0, 0.25, 0.05]),    # ARMA(1,1) at φ = 0 (guards dP/dφ ≠ 0)
            (y_hi,  1, 2, [98.0, 0.65, 0.20, 0.15, 0.05]), # ARMA(1,2), r = 3 Lyapunov AD
        )
            f_nll = par -> M._arma_negloglik(par, y_case, p_ord, q_ord; include_intercept=true)
            ok, _, _ = M._probe_forwarddiff(f_nll, p0)
            @test ok
            g_ad = ForwardDiff.gradient(f_nll, p0)
            g_fd = _central_fd_grad(f_nll, p0)
            @test all(isfinite, g_ad)
            @test g_ad ≈ g_fd atol=1e-6
        end

        # Verify MA(2) MLE reaches true first-order optimality under exact ForwardDiff gradients
        m_ma2 = estimate_ma(y_ma2, 2; method=:css_mle)
        @test m_ma2.converged
        g_opt = ForwardDiff.gradient(
            par -> M._arma_negloglik(par, y_ma2, 0, 2; include_intercept=true),
            [m_ma2.c, m_ma2.theta..., log(m_ma2.sigma2)],
        )
        @test maximum(abs, g_opt) < 1e-6
    end

    @testset "v2.2.2 Regressions (EMP-042, EMP-045): Float32 ARMA MLE/CSS SE & convergence" begin
        rng = Xoshiro(4245)
        y64 = dgp_arima(rng; phi=[0.6], theta=[0.3], c=0.5, sigma=1.0, T=300).y
        y32 = Float32.(y64)

        m64 = estimate_arma(y64, 1, 1; method=:mle)
        m32 = estimate_arma(y32, 1, 1; method=:mle)
        @test m32 isa ARMAModel{Float32}
        @test m32.converged
        se64 = stderror(m64)
        se32 = stderror(m32)
        @test all(isfinite, se32)
        @test all(se32 .> 0.0f0)
        @test isapprox(Float64.(se32), se64; rtol=0.15)

        m32_css = estimate_arma(y32, 1, 1; method=:css)
        @test m32_css isa ARMAModel{Float32}
        @test m32_css.converged
        @test all(isfinite, stderror(m32_css))
        @test all(stderror(m32_css) .> 0.0f0)
    end
end
