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

    @testset "SV StatsAPI" begin
        @test nobs(m_normal) == n_sv
        @test length(coef(m_normal)) == 3  # mu, phi, sigma_eta
        @test length(residuals(m_normal)) == n_sv
        @test length(predict(m_normal)) == n_sv
        @test islinear(m_normal) == false
    end

    @testset "SV Student-t" begin
        m_t = estimate_sv(y_sv; n_draws=50, burnin=25, dist=:student_t, rng=Xoshiro(1010))
        @test m_t isa SVModel{Float64}
        @test m_t.dist == :student_t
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
        @test all(m.volatility_mean .> 0)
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
end
