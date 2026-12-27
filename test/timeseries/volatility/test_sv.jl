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
using StatsAPI

@testset "Stochastic Volatility (SV) Estimation & Forecasting" begin
    rng = Xoshiro(808)
    n_sv = 100
    mu_true = -1.0
    phi_true = 0.95
    sigma_eta_true = 0.2
    y_sv = dgp_sv(rng; mu=mu_true, phi=phi_true, sigma_eta=sigma_eta_true,
                  T=n_sv).y

    # Estimate :normal once with explicit RNG and reuse across subtests
    m_normal = estimate_sv(y_sv; n_draws=60, burnin=30, dist=:normal, rng=Xoshiro(909))

    @testset "Basic SV" begin
        @test m_normal isa SVModel{Float64}
        @test nobs(m_normal) == n_sv
        @test length(m_normal.mu_post) == 60
        @test length(m_normal.phi_post) == 60
        @test length(m_normal.sigma_eta_post) == 60
        @test length(m_normal.volatility_mean) == n_sv
        @test size(m_normal.volatility_quantiles) == (n_sv, 3)
        @test all(m_normal.volatility_mean .> 0)
        @test m_normal.dist == :normal
        @test m_normal.leverage == false
    end

    @testset "SV persistence & posterior shapes" begin
        phi_mean = mean(m_normal.phi_post)
        @test 0.0 < phi_mean < 1.0
        @test all(m_normal.sigma_eta_post .> 0)
        @test all(abs.(m_normal.phi_post) .< 1.0)
    end

    @testset "SV StatsAPI & full vcov (M-01, M-03)" begin
        @test nobs(m_normal) == n_sv
        @test length(coef(m_normal)) == 3  # mu, phi, sigma_eta
        @test length(stderror(m_normal)) == 3
        V = vcov(m_normal)
        @test size(V) == (3, 3)
        @test V ≈ V' atol=1e-12
        @test sqrt.(diag(V)) ≈ stderror(m_normal) rtol=1e-10
        @test maximum(abs, V - Diagonal(diag(V))) > 0.0   # off-diagonals preserved
        @test length(residuals(m_normal)) == n_sv
        @test length(predict(m_normal)) == n_sv
        @test islinear(m_normal) == false
        # M-03: exact log-normal unconditional variance exp(μ + σ_η² / (2(1-φ²))) > exp(μ)
        mu_m = mean(m_normal.mu_post)
        phi_m = mean(m_normal.phi_post)
        se_m = mean(m_normal.sigma_eta_post)
        uv = unconditional_variance(m_normal)
        @test uv ≈ exp(mu_m + se_m^2 / (2 * (1 - phi_m^2))) rtol=1e-10
        @test uv > exp(mu_m)
    end

    @testset "SV diagnostics dispatch (M-15)" begin
        lm_res = test_arch_lm(m_normal, 5)
        @test lm_res.q == 5
        @test lm_res.statistic >= 0 && 0.0 <= lm_res.pvalue <= 1.0
        lb_res = test_ljung_box_squared(m_normal; lags=8)
        @test lb_res.lags == 8
        @test lb_res.statistic >= 0 && 0.0 <= lb_res.pvalue <= 1.0
        @test_throws ArgumentError test_arch_lm(m_normal, 0)
        @test_throws ArgumentError test_arch_lm(m_normal, n_sv)
    end

    @testset "C-01: Student-t SV down-weights extreme outliers" begin
        rng = Xoshiro(202601)
        y_out = 0.5 .* randn(rng, 160)
        y_out[80] = 15.0  # 30-sigma outlier
        m_g = estimate_sv(y_out; n_draws=120, burnin=80, dist=:normal, rng=Xoshiro(202602))
        m_t = estimate_sv(y_out; n_draws=120, burnin=80, dist=:student_t, rng=Xoshiro(202603))
        @test m_t.dist == :student_t
        @test length(m_t.nu_post) == 120
        @test all(m_t.nu_post .> 2.0)
        @test length(coef(m_t)) == 4
        @test size(vcov(m_t)) == (4, 4)
        # Student-t precision mixture down-weights the 30-sigma spike relative to Gaussian SV:
        # lower relative spike amplification AND lower unstandardized scale ((ν-2)/ν * Var).
        @test (m_t.volatility_mean[80] / median(m_t.volatility_mean)) <
              (m_g.volatility_mean[80] / median(m_g.volatility_mean))
        nu_bar = mean(m_t.nu_post)
        @test ((nu_bar - 2.0) / nu_bar) * m_t.volatility_mean[80] < m_g.volatility_mean[80]
    end

    @testset "C-02: Leverage MH Jacobian, parameter recovery, storage & forecast" begin
        Mod = MacroEconometricModels
        # 1. Direct _ksc_draw_rho Jacobian check on zero-leverage data (true ρ = 0):
        #    inverted Jacobian (-log(1-ρ²)) pushed mean(|ρ|) to ~0.51; correct +log(1-ρ²) keeps it small.
        rng = Xoshiro(7701)
        n_j = 30
        h_j = zeros(n_j)
        for t in 2:n_j
            h_j[t] = 0.9 * h_j[t - 1] + 0.2 * randn(rng)
        end
        y_j = exp.(h_j ./ 2) .* randn(rng, n_j)
        rho_cur = 0.0
        rho_chain = zeros(1500)
        for s in 1:1500
            rho_cur = Mod._ksc_draw_rho(h_j, y_j, 0.0, 0.9, 0.2, rho_cur, rng)
            rho_chain[s] = rho_cur
        end
        @test all(-1.0 .< rho_chain .< 1.0)
        @test mean(abs.(rho_chain[501:end])) < 0.35

        # 2. Leverage DGP recovery (ρ = -0.75) and posterior storage
        rng = Xoshiro(7702)
        n_l = 240
        rho_true = -0.75
        h_l = zeros(n_l); y_l = zeros(n_l)
        h_l[1] = -1.0
        for t in 1:n_l
            eps_t = randn(rng)
            y_l[t] = exp(h_l[t] / 2) * eps_t
            if t < n_l
                eta_t = rho_true * eps_t + sqrt(1 - rho_true^2) * randn(rng)
                h_l[t + 1] = -1.0 + 0.92 * (h_l[t] + 1.0) + 0.30 * eta_t
            end
        end
        m_lev = estimate_sv(y_l; n_draws=140, burnin=100, leverage=true, rng=Xoshiro(7703))
        @test length(m_lev.rho_post) == 140
        @test all(-1.0 .< m_lev.rho_post .< 1.0)
        @test mean(m_lev.rho_post) < -0.2
        @test length(coef(m_lev)) == 4
        @test size(vcov(m_lev)) == (4, 4)
        @test occursin("ρ", sprint(show, m_lev))

        # 3. Leverage forecast responds to terminal return sign (negative return -> higher next-step vol)
        y_neg = copy(y_l); y_neg[end] = -4.0 * exp(mean(m_lev.h_draws[:, end]) / 2)
        y_pos = copy(y_l); y_pos[end] = +4.0 * exp(mean(m_lev.h_draws[:, end]) / 2)
        m_neg = SVModel(y_neg, m_lev.h_draws, m_lev.mu_post, m_lev.phi_post,
                        m_lev.sigma_eta_post, m_lev.volatility_mean, m_lev.volatility_quantiles,
                        m_lev.quantile_levels, m_lev.dist, true, m_lev.n_samples;
                        rho_post=fill(-0.7, m_lev.n_samples))
        m_pos = SVModel(y_pos, m_lev.h_draws, m_lev.mu_post, m_lev.phi_post,
                        m_lev.sigma_eta_post, m_lev.volatility_mean, m_lev.volatility_quantiles,
                        m_lev.quantile_levels, m_lev.dist, true, m_lev.n_samples;
                        rho_post=fill(-0.7, m_lev.n_samples))
        fc_neg = forecast(m_neg, 1; rng=Xoshiro(7704))
        fc_pos = forecast(m_pos, 1; rng=Xoshiro(7704))
        @test fc_neg.forecast[1] > fc_pos.forecast[1]
    end

    @testset "SV Student-t" begin
        m_t = estimate_sv(y_sv; n_draws=50, burnin=25, dist=:student_t, rng=Xoshiro(1010))
        @test m_t isa SVModel{Float64}
        @test m_t.dist == :student_t
        @test length(m_t.nu_post) == 50
        @test all(m_t.volatility_mean .> 0)
    end

    @testset "SV input validation" begin
        @test_throws ArgumentError estimate_sv(randn(Xoshiro(15), 10))
        @test_throws ArgumentError estimate_sv(y_sv; dist=:invalid)
    end

    @testset "SV forecast" begin
        fc = forecast(m_normal, 5; rng=Xoshiro(1111))
        @test fc isa VolatilityForecast{Float64}
        @test fc.model_type == :sv
        @test fc.horizon == 5
        @test all(fc.forecast .> 0)
        @test all(fc.ci_upper .> fc.ci_lower)
    end

    @testset "SVModel display" begin
        rng = Xoshiro(1313)
        y_disp = dgp_sv(rng; T=100).y
        m = estimate_sv(y_disp; n_draws=30, burnin=15, rng=Xoshiro(1314))
        output = sprint(show, m)
        @test occursin("Stochastic Volatility", output)
        @test occursin("φ", output)
    end

    @testset "SV leverage variant" begin
        rng = Xoshiro(5001)
        n = 100
        y = randn(rng, n) .* exp.(cumsum(0.15 .* randn(rng, n)) ./ 2)

        m = estimate_sv(y; n_draws=40, burnin=20, leverage=true, rng=Xoshiro(5101))
        @test m isa SVModel{Float64}
        @test m.leverage == true
        @test m.dist == :normal
        @test nobs(m) == n
        @test length(m.mu_post) == 40
        @test length(m.phi_post) == 40
        @test length(m.sigma_eta_post) == 40
        @test size(m.h_draws) == (40, n)
        @test all(m.volatility_mean .> 0)
        @test all(isfinite.(m.mu_post)) && all(-8 .< m.mu_post .< 2)
        @test all(isfinite.(m.phi_post)) && all(-1 .< m.phi_post .< 1)

        output = sprint(show, m)
        @test occursin("leverage", lowercase(output))
    end

    @testset "SV Student-t deeper coverage" begin
        rng = Xoshiro(5002)
        n = 100
        y = randn(rng, n) .* exp.(cumsum(0.1 .* randn(rng, n)) ./ 2)

        m = estimate_sv(y; n_draws=40, burnin=20, dist=:student_t, rng=Xoshiro(5102))
        @test m isa SVModel{Float64}
        @test m.dist == :student_t
        @test m.leverage == false
        @test all(m.volatility_mean .> 0)
        @test all(m.sigma_eta_post .> 0)

        output = sprint(show, m)
        @test occursin("Student-t", output)

        fc = forecast(m, 5; rng=Xoshiro(5003))
        @test fc isa VolatilityForecast{Float64}
        @test fc.model_type == :sv
        @test all(fc.forecast .> 0)
    end

    @testset "SV leverage + Student-t combined" begin
        rng = Xoshiro(5004)
        n = 100
        y = randn(rng, n) .* exp.(cumsum(0.12 .* randn(rng, n)) ./ 2)

        m = estimate_sv(y; n_draws=30, burnin=15, dist=:student_t, leverage=true, rng=Xoshiro(5104))
        @test m.leverage == true
        @test m.dist == :student_t
        @test length(m.rho_post) == 30 && all(-1.0 .< m.rho_post .< 1.0)
        @test length(m.nu_post) == 30 && all(m.nu_post .> 2.0)
        @test length(coef(m)) == 5
        @test size(vcov(m)) == (5, 5)
        @test all(m.volatility_mean .> 0)
        fc_comb = forecast(m, 3; rng=Xoshiro(5105))
        @test all(fc_comb.forecast .> 0) && all(isfinite, fc_comb.forecast)
    end

    @testset "T090 SUB-4: SV h_draws deterministic and correctly shaped" begin
        rng = Xoshiro(19004)
        y_det = 0.05 .* randn(rng, 300)
        m1 = estimate_sv(y_det; n_draws=20, burnin=10, rng=Xoshiro(42))
        m2 = estimate_sv(y_det; n_draws=20, burnin=10, rng=Xoshiro(42))
        @test size(m1.h_draws) == (20, 300)
        @test isequal(m1.h_draws, m2.h_draws)
        @test isequal(m1.volatility_mean, m2.volatility_mean)
    end

    @testset "Wave 4B F2: estimate_sv burnin & n_draws validation" begin
        rng = Xoshiro(20405)
        y_sv = 0.05 .* randn(rng, 80)
        @test_throws ArgumentError estimate_sv(y_sv; n_draws=20, burnin=-1, rng=rng)
        @test_throws ArgumentError estimate_sv(y_sv; n_draws=0, burnin=5, rng=rng)
        @test_throws ArgumentError estimate_sv(y_sv; n_draws=-5, burnin=5, rng=rng)
        # burnin = 0 is valid and produces finite posterior draws with zero undef entries
        m0 = estimate_sv(y_sv; n_draws=10, burnin=0, rng=Xoshiro(20406))
        @test size(m0.h_draws) == (10, 80)
        @test all(isfinite, m0.h_draws)
        @test all(isfinite, m0.mu_post) && all(isfinite, m0.phi_post) && all(isfinite, m0.sigma_eta_post)
    end

    @testset "v2.2.2 Regressions (EMP-051, EMP-052, EMP-055, EMP-057, EMP-058)" begin
        # EMP-051: scale equivariance across decimal vs percentage return scales
        rng = Xoshiro(5151)
        y_base = dgp_sv(rng; mu=-2.0, phi=0.92, sigma_eta=0.20, T=200).y
        y_dec = y_base .* 0.005
        y_pct = y_base .* 0.5
        m_dec = estimate_sv(y_dec; n_draws=60, burnin=40, rng=Xoshiro(5152))
        m_pct = estimate_sv(y_pct; n_draws=60, burnin=40, rng=Xoshiro(5152))
        shift_exp = 2 * log(100.0)
        @test mean(m_pct.mu_post) - mean(m_dec.mu_post) ≈ shift_exp atol=1e-4
        @test mean(m_pct.phi_post) ≈ mean(m_dec.phi_post) atol=1e-4
        @test mean(m_pct.sigma_eta_post) ≈ mean(m_dec.sigma_eta_post) atol=1e-4
        @test m_pct.volatility_mean ≈ m_dec.volatility_mean .* 10000.0 rtol=1e-4
        @test residuals(m_pct) ≈ residuals(m_dec) rtol=1e-4

        # EMP-052: Student-t SV unit-variance standardization matches dgp_sv(nu=4.5)
        rng = Xoshiro(5252)
        y_t45 = dgp_sv(rng; mu=-0.5, phi=0.90, sigma_eta=0.15, nu=4.5, T=400).y
        m_t45 = estimate_sv(y_t45; n_draws=120, burnin=80, dist=:student_t, rng=Xoshiro(5253))
        vr = var(residuals(m_t45))
        @test 0.70 < vr < 1.35
        uv_ratio = unconditional_variance(m_t45) / var(y_t45)
        @test 0.60 < uv_ratio < 1.60

        # EMP-055: reject constant zero-variance input
        @test_throws ArgumentError estimate_sv(fill(0.0, 60))
        @test_throws ArgumentError estimate_sv(fill(5.0, 60))

        # EMP-057: predict(m::SVModel, h) and halflife(m::SVModel)
        fc_sv = forecast(m_normal, 4; rng=Xoshiro(5757))
        pr_sv = predict(m_normal, 4; rng=Xoshiro(5757))
        @test pr_sv ≈ fc_sv.forecast atol=1e-12
        phi_m = mean(m_normal.phi_post)
        @test halflife(m_normal) ≈ log(0.5) / log(phi_m) rtol=1e-12

        # EMP-058: test_arch_lm(::SVModel, q) enforces n >= 2q + 2
        y_short = dgp_sv(Xoshiro(5858); T=20).y
        m_short = estimate_sv(y_short; n_draws=20, burnin=10, rng=Xoshiro(5859))
        @test_throws ArgumentError test_arch_lm(m_short, 12)
        @test_throws ArgumentError test_arch_lm(m_short, 10)
    end
end
