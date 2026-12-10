# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using LinearAlgebra
using MacroEconometricModels
using Random
using Statistics
using Test

# =============================================================================
# 1. Large BVAR Nowcasting (GLP, Litterman, Minnesota Dummy, Marginal Lik)
# =============================================================================

@testset "BVAR Nowcasting" begin
    @testset "GLP hyperparameter sanity flag (B4/T173 / #571)" begin
        m = estimate_nowcast_bvar(randn(Random.Xoshiro(9), 50, 10), 6, 4; lags=5)
        log_pars = log.([m.lambda, m.theta, m.miu, m.alpha])
        @test m.converged == !any(x -> abs(x) >= 5 - 1e-3, log_pars)
        @test m.converged || occursin("WARNING", sprint(show, m))
        @test isfinite(m.loglik) && m.loglik > -1e9

        m2 = estimate_nowcast_bvar(randn(Random.Xoshiro(300), 100, 6), 4, 2; lags=3, max_iter=50)
        @test m2.converged && !occursin("WARNING", sprint(show, m2))

        m_pinned = MacroEconometricModels.NowcastBVAR{Float64}(
            m2.X_sm, m2.beta, m2.sigma, exp(5.0), m2.theta, m2.miu, m2.alpha,
            m2.lags, m2.loglik, m2.nM, m2.nQ, m2.data, false, NaN, :conjugate, nothing)
        @test occursin("WARNING", sprint(show, m_pinned))
    end

    @testset "Litterman non-conjugate prior (#602)" begin
        MEM = MacroEconometricModels
        rng = Random.Xoshiro(602)
        N, lags, T_obs = 3, 2, 40
        Y = randn(rng, T_obs, N)
        for t in 2:T_obs
            Y[t, :] .+= 0.6 .* Y[t-1, :]
        end
        sar = [std(diff(Y[:, j])) for j in 1:N]
        lam, th, tc, mu, al = 0.4, 1.3, 0.7, 1.1, 0.9

        beta, sigma, logml = MEM._litterman_estimate(Y, lags, sar, lam, th, tc, mu, al)

        Y_dep = Y[(lags+1):end, :]
        T_eff = size(Y_dep, 1)
        X = ones(T_eff, 1)
        for l in 1:lags
            X = hcat(X, Y[(lags+1-l):(end-l), :])
        end
        y_bar = [mean(Y[1:lags, j]) for j in 1:N]

        ref_logml = 0.0
        for m in 1:N
            A, c = MEM._litterman_prior_rows(m, N, lags, sar, y_bar, lam, th, tc, mu, al)
            P = A'A
            b = A \ c
            s2 = sar[m]^2
            @test (P + X'X / s2) \ (P * b + X' * Y_dep[:, m] / s2) ≈ beta[:, m] atol=1e-10
            Cov = Symmetric(s2 * Matrix(I, T_eff, T_eff) + X * inv(P) * X')
            e = Y_dep[:, m] - X * b
            ref_logml += -0.5 * (T_eff * log(2π) + logdet(Cov) + dot(e, Cov \ e))
        end
        @test logml ≈ ref_logml atol=1e-8
        @test sigma ≈ Matrix(Diagonal(sar .^ 2))

        # theta_cross = 1 reproduces conjugate Minnesota asymmetry; scaling scales cross rows only
        A1, _ = MEM._litterman_prior_rows(1, N, lags, sar, y_bar, lam, th, 1.0, 0.0, 0.0)
        A2, _ = MEM._litterman_prior_rows(2, N, lags, sar, y_bar, lam, th, 1.0, 0.0, 0.0)
        col = 1 + 2
        @test (1 / A1[col, col]) / (1 / A2[col, col]) ≈ sar[1] / sar[2] atol=1e-12
        A1h, _ = MEM._litterman_prior_rows(1, N, lags, sar, y_bar, lam, th, 0.5, 0.0, 0.0)
        @test (1 / A1h[col, col]) ≈ 0.5 * (1 / A1[col, col]) atol=1e-12
        @test A1h[2, 2] ≈ A1[2, 2] atol=1e-12

        mls = [MEM._litterman_estimate(Y, lags, sar, lam, th, t, mu, al)[3]
               for t in (0.1, 0.5, 1.0, 3.0)]
        @test length(unique(round.(mls, digits=6))) == 4 && all(isfinite, mls)

        # Public API end-to-end
        rng = Random.Xoshiro(6021)
        Yn = randn(rng, 70, 4)
        for t in 2:70
            Yn[t, :] .+= 0.5 .* Yn[t-1, :]
        end
        Yn[68:70, 4] .= NaN
        ml_fit = estimate_nowcast_bvar(Yn, 3, 1; lags=2, max_iter=120, prior=:litterman)
        @test ml_fit.prior == :litterman
        @test isfinite(ml_fit.theta_cross) && ml_fit.theta_cross > 0
        @test isfinite(ml_fit.loglik) && ml_fit.loglik > -1e9
        @test !any(isnan, ml_fit.X_sm) && occursin("Litterman", sprint(show, ml_fit))

        cj_fit = estimate_nowcast_bvar(Yn, 3, 1; lags=2, max_iter=120)
        @test cj_fit.prior == :conjugate && isnan(cj_fit.theta_cross)
        @test occursin("fixed by", sprint(show, cj_fit))
        @test_throws ArgumentError estimate_nowcast_bvar(Yn, 3, 1; lags=2, theta_cross0=0.5)
        @test_throws ArgumentError estimate_nowcast_bvar(Yn, 3, 1; lags=2, prior=:bogus)
        @test_throws MethodError MEM.NowcastBVAR{Float64}(
            cj_fit.X_sm, cj_fit.beta, cj_fit.sigma, cj_fit.lambda, cj_fit.theta,
            cj_fit.miu, cj_fit.alpha, cj_fit.lags, cj_fit.loglik, cj_fit.nM,
            cj_fit.nQ, cj_fit.data, cj_fit.converged)

        pinned_lo = MEM.NowcastBVAR{Float64}(
            ml_fit.X_sm, ml_fit.beta, ml_fit.sigma, ml_fit.lambda, ml_fit.theta,
            ml_fit.miu, exp(-5.0), ml_fit.lags, ml_fit.loglik, ml_fit.nM, ml_fit.nQ,
            ml_fit.data, false, exp(-5.0), :litterman, nothing)
        s_lo = sprint(show, pinned_lo)
        @test occursin("floor", s_lo) && occursin("theta_cross", s_lo) && !occursin("ceiling", s_lo)
        pinned_hi = MEM.NowcastBVAR{Float64}(
            ml_fit.X_sm, ml_fit.beta, ml_fit.sigma, exp(5.0), ml_fit.theta,
            ml_fit.miu, ml_fit.alpha, ml_fit.lags, ml_fit.loglik, ml_fit.nM, ml_fit.nQ,
            ml_fit.data, false, ml_fit.theta_cross, :litterman, nothing)
        s_hi = sprint(show, pinned_hi)
        @test occursin("ceiling", s_hi) && occursin("lambda", s_hi)
    end

    @testset "Basic estimation, ragged edge, optimization, StatsAPI & near-singular" begin
        rng = Random.Xoshiro(100)
        Y = randn(rng, 80, 5); Y[75:80, 4:5] .= NaN
        m = estimate_nowcast_bvar(Y, 3, 2; lags=2, max_iter=30)
        @test m isa NowcastBVAR{Float64} && size(m.X_sm) == (80, 5) && !any(isnan, m.X_sm)
        @test m.lags == 2 && m.nM == 3 && m.nQ == 2 && m.loglik < 0 && m.lambda > 0 && m.theta > 0

        Y2 = randn(Random.Xoshiro(200), 60, 4); Y2[56:60, 3:4] .= NaN
        @test !any(isnan, estimate_nowcast_bvar(Y2, 2, 2; lags=2, max_iter=20).X_sm[56:60, 3:4])

        # Ragged-edge fill conditions on observed variables (T105 #204)
        beta = zeros(3, 2); beta[2, 1] = 0.5; beta[3, 2] = 0.5
        sigma = [1.0 0.9; 0.9 1.0]
        Yp = zeros(6, 2); Yp[4, 1] = 3.0; Yp[4, 2] = NaN
        Xp = MacroEconometricModels._bvar_smooth_missing(Yp, beta, sigma, 1, 6)
        @test Xp[4, 1] == 3.0
        @test Xp[4, 2] ≈ 2.7 atol=1e-3
        Yn = zeros(6, 2); Yn[4, 1] = -3.0; Yn[4, 2] = NaN
        Xn = MacroEconometricModels._bvar_smooth_missing(Yn, beta, sigma, 1, 6)
        @test Xn[4, 2] ≈ -2.7 atol=1e-3
        @test all(isfinite, Xp) && all(isfinite, Xn)

        # Hyperparameter optimization, StatsAPI & validation
        m_opt = estimate_nowcast_bvar(randn(Random.Xoshiro(300), 100, 6), 4, 2; lags=3, max_iter=50)
        @test m_opt.lambda > 0 && m_opt.theta > 0 && m_opt.miu > 0 && m_opt.alpha > 0

        ms = estimate_nowcast_bvar(randn(Random.Xoshiro(400), 60, 4), 2, 2; lags=2, max_iter=10)
        @test loglikelihood(ms) == ms.loglik && predict(ms) == ms.X_sm && nobs(ms) == 60

        Yv = randn(Xoshiro(7204), 50, 5)
        @test_throws ArgumentError estimate_nowcast_bvar(Yv, 3, 3)
        @test_throws ArgumentError estimate_nowcast_bvar(Yv, 5, 0; lags=0)

        # Near-singular data without NaN
        rng = Random.Xoshiro(999)
        base = randn(rng, 80, 1)
        Y_ns = hcat(base, base .+ 1e-8 * randn(rng, 80, 1), base .+ 1e-8 * randn(rng, 80, 1))
        Y_ns[75:80, 3] .= NaN
        m_ns = estimate_nowcast_bvar(Y_ns, 2, 1; lags=2, max_iter=30)
        @test m_ns isa NowcastBVAR{Float64} && m_ns.loglik < 0 && !any(isnan, m_ns.X_sm)
    end

    @testset "Minnesota dummy design & smooth marginal likelihood (#571/#572)" begin
        rng = Random.Xoshiro(500)
        N, lags = 3, 2
        Y0 = randn(rng, lags, N)
        sigma_ar = [1.0, 2.0, 3.0]
        lambda, theta = 0.2, 2.0
        k = 1 + N * lags

        Y_d, X_d = MacroEconometricModels._bvar_dummy_obs(Y0, lags, sigma_ar, lambda, theta, 1.0, 2.0)
        for r in 1:(N * lags)
            @test count(!iszero, X_d[r, :]) == 1
        end
        @test rank(X_d) == k && isfinite(logdet(X_d' * X_d))
        @test X_d[1, 2] ≈ sigma_ar[1] * 1.0^theta / lambda
        @test Y_d[1, 1] ≈ X_d[1, 2]
        @test X_d[N + 1, 2 + N] ≈ sigma_ar[1] * 2.0^theta / lambda
        @test all(iszero, Y_d[(N + 1):(2 * N), :])

        _, X_hi = MacroEconometricModels._bvar_dummy_obs(Y0, lags, sigma_ar, lambda, 3.0, 1.0, 2.0)
        @test X_hi[N + 1, 2 + N] > X_d[N + 1, 2 + N] && X_hi[1, 2] ≈ X_d[1, 2]
        @test all(iszero, X_d[(end - N + 1):end, :]) && Y_d[(end - N + 1):end, :] ≈ diagm(sigma_ar)

        # Smooth marginal likelihood surface & interior convergence
        rng = Random.Xoshiro(4242)
        Nm, T_burn, T_obs = 4, 50, 120
        Yb = zeros(T_burn + T_obs, Nm)
        for t in 2:(T_burn + T_obs), j in 1:Nm
            Yb[t, j] = 0.7 * Yb[t - 1, j] + randn(rng)
        end
        Ym = Yb[(T_burn + 1):end, :]
        sar = [std(diff(Ym[:, j])) for j in 1:Nm]
        ml(lam, th) = MacroEconometricModels._bvar_estimate(Ym, 2, sar, lam, th, 1.0, 2.0)[3]

        for lam in (0.02, 0.05, 0.2), th in (0.5, 1.0, 1.1)
            @test isfinite(ml(lam, th)) && ml(lam, th) > -1e9
        end
        @test ml(0.2, 1.0) ≈ (ml(0.2, 0.99) + ml(0.2, 1.01)) / 2 rtol=1e-4
        @test ml(0.2, 0.5) < ml(0.2, 1.1)

        m = estimate_nowcast_bvar(Ym, 3, 1; lags=2)
        @test m.converged && all(x -> abs(log(x)) < 5 - 1e-3, (m.lambda, m.theta, m.miu, m.alpha))
    end
end

# =============================================================================
# 2. BVAR Fallback & Direct _bvar_smooth_missing Coverage
# =============================================================================

@testset "BVAR Nowcast Fallback & _bvar_smooth_missing Coverage" begin
    @testset "Fallback paths via public API" begin
        # All rows have some NaN (t_complete = 0)
        rng = Random.Xoshiro(9040)
        Y = randn(rng, 30, 3)
        for t in 1:30; Y[t, mod(t - 1, 3) + 1] = NaN; end
        m = estimate_nowcast_bvar(Y, 2, 1; lags=2, max_iter=5)
        @test m isa NowcastBVAR{Float64} && !any(isnan, m.X_sm) && m.loglik < 0

        # Entire column NaN
        rng = Random.Xoshiro(9041)
        Y2 = randn(rng, 20, 3); Y2[:, 3] .= NaN
        for t in 1:20
            (!isnan(Y2[t, 1]) && !isnan(Y2[t, 2])) && (Y2[t, 1] = NaN)
        end
        m2 = estimate_nowcast_bvar(Y2, 2, 1; lags=2, max_iter=5)
        @test m2 isa NowcastBVAR{Float64} && !any(isnan, m2.X_sm) && all(isfinite.(m2.X_sm[:, 3]))

        # Ragged edge with t_lag < 1
        rng = Random.Xoshiro(9055)
        Y3 = randn(rng, 20, 3); Y3[6:20, 2:3] .= NaN
        m3 = estimate_nowcast_bvar(Y3, 2, 1; lags=4, max_iter=5)
        @test m3 isa NowcastBVAR{Float64} && !any(isnan, m3.X_sm)

        # First-row NaN
        rng = Random.Xoshiro(9042)
        Y4 = randn(rng, 24, 3); Y4[1, 1] = NaN
        for t in 2:24; Y4[t, mod(t, 3) + 1] = NaN; end
        m4 = estimate_nowcast_bvar(Y4, 2, 1; lags=2, max_iter=5)
        @test m4 isa NowcastBVAR{Float64} && !any(isnan, m4.X_sm) && isfinite(m4.X_sm[1, 1])

        # Last-row NaN
        rng = Random.Xoshiro(9043)
        Y5 = randn(rng, 24, 3); Y5[24, 1] = NaN
        for t in 1:23; Y5[t, mod(t, 3) + 1] = NaN; end
        m5 = estimate_nowcast_bvar(Y5, 2, 1; lags=2, max_iter=5)
        @test m5 isa NowcastBVAR{Float64} && !any(isnan, m5.X_sm)

        # Consecutive NaN block
        rng = Random.Xoshiro(9044)
        Y6 = randn(rng, 30, 3); Y6[10:15, 1] .= NaN
        for t in 1:30; !any(isnan, Y6[t, :]) && (Y6[t, 2] = NaN); end
        m6 = estimate_nowcast_bvar(Y6, 2, 1; lags=2, max_iter=5)
        @test m6 isa NowcastBVAR{Float64} && !any(isnan, m6.X_sm) && all(isfinite, m6.X_sm[10:15, 1])
    end

    @testset "Direct _bvar_smooth_missing Kalman smoother coverage (#204)" begin
        beta0 = zeros(Float64, 5, 2)
        sigma0 = Matrix{Float64}(I(2))

        # Interior NaN
        Y = randn(Random.Xoshiro(9200), 20, 2); Y[10, 1] = NaN
        X_sm = MacroEconometricModels._bvar_smooth_missing(Y, beta0, sigma0, 2, 20)
        @test !any(isnan, X_sm) && abs(X_sm[10, 1]) < 1e-8
        @test X_sm[9, 1] ≈ Y[9, 1] atol=1e-6
        @test X_sm[11, 1] ≈ Y[11, 1] atol=1e-6

        # First-row NaN
        Y1 = randn(Random.Xoshiro(9210), 15, 2); Y1[1, 1] = NaN
        X1 = MacroEconometricModels._bvar_smooth_missing(Y1, beta0, sigma0, 2, 15)
        @test !any(isnan, X1) && abs(X1[1, 1]) < 1e-8
        @test X1[2, 1] ≈ Y1[2, 1] atol=1e-6

        # Last-row NaN
        Y2 = randn(Random.Xoshiro(9220), 15, 2); Y2[15, 1] = NaN
        X2 = MacroEconometricModels._bvar_smooth_missing(Y2, beta0, sigma0, 2, 15)
        @test !any(isnan, X2) && abs(X2[15, 1]) < 1e-8
        @test X2[14, 1] ≈ Y2[14, 1] atol=1e-6

        # Entire column NaN
        Y3 = randn(Random.Xoshiro(9230), 15, 2); Y3[:, 2] .= NaN
        X3 = MacroEconometricModels._bvar_smooth_missing(Y3, beta0, sigma0, 2, 15)
        @test !any(isnan, X3) && all(X3[:, 2] .== 0.0)

        # Consecutive NaN block
        Y4 = randn(Random.Xoshiro(9240), 20, 2); Y4[8:12, 1] .= NaN
        X4 = MacroEconometricModels._bvar_smooth_missing(Y4, beta0, sigma0, 2, 20)
        @test !any(isnan, X4) && all(abs.(X4[8:12, 1]) .< 1e-8)
        @test X4[7, 1] ≈ Y4[7, 1] atol=1e-6
        @test X4[13, 1] ≈ Y4[13, 1] atol=1e-6

        # Ragged edge t_complete < T_obs with t_lag < 1 zeros fallback
        rng = Random.Xoshiro(9250)
        Y5 = randn(rng, 10, 2); Y5[3:10, :] .= NaN
        beta5 = 0.01 * randn(rng, 7, 2)
        X5 = MacroEconometricModels._bvar_smooth_missing(Y5, beta5, Matrix{Float64}(0.1 * I(2)), 3, 2)
        @test !any(isnan, X5) && all(isfinite, X5)

        # Multiple NaN patterns across 3 columns
        Y6 = randn(Random.Xoshiro(9260), 20, 3)
        Y6[1:3, 1] .= NaN; Y6[10, 2] = NaN; Y6[18:20, 3] .= NaN
        X6 = MacroEconometricModels._bvar_smooth_missing(Y6, zeros(Float64, 7, 3), Matrix{Float64}(I(3)), 2, 20)
        @test !any(isnan, X6)
        @test all(abs.(X6[1:3, 1]) .< 1e-8) && abs(X6[10, 2]) < 1e-8 && all(abs.(X6[18:20, 3]) .< 1e-8)
        @test X6[4, 1] ≈ Y6[4, 1] atol=1e-6
        @test X6[17, 3] ≈ Y6[17, 3] atol=1e-6
    end
end
