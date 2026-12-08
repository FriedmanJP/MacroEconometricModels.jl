# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Coverage improvement tests for volatility models (ARCH/GARCH/SV).

Targets uncovered paths:
- SV leverage variant (_ksc_ffbs_leverage, _ksc_draw_rho)
- SV Student-t deeper coverage (_ksc_draw_lambda, _ksc_draw_nu)
- GARCH/ARCH edge cases: persistence >= 1, halflife/unconditional_variance = Inf
- StatsAPI gaps for EGARCH/GJR-GARCH (coef, residuals, predict, loglikelihood, aic, bic)
- VolatilityForecast display with horizon > 10
"""

using Test
using MacroEconometricModels
using Random
using Statistics
using StatsAPI

# Standalone-runnable: runtests.jl defines FAST for workers; default it here.
if !@isdefined(FAST)
    const FAST = get(ENV, "MACRO_FAST_TESTS", "") == "1"
end

# =============================================================================
# SV Leverage Variant
# =============================================================================

@testset "SV leverage variant" begin
    rng = Xoshiro(5001)
    # Simulate data with leverage-like properties
    n = 100
    y = randn(rng, n) .* exp.(cumsum(0.15 .* randn(rng, n)) ./ 2)

    m = estimate_sv(y; n_samples=(FAST ? 20 : 40), burnin=(FAST ? 10 : 20), leverage=true)

    @test m isa SVModel{Float64}
    @test m.leverage == true
    @test m.dist == :normal
    @test nobs(m) == n
    @test length(m.mu_post) == (FAST ? 20 : 40)
    @test length(m.phi_post) == (FAST ? 20 : 40)
    @test length(m.sigma_eta_post) == (FAST ? 20 : 40)
    @test size(m.h_draws) == ((FAST ? 20 : 40), n)
    @test all(m.volatility_mean .> 0)
    # T159: φ draws must respect stationarity (sampler invariant — an explosive draw
    # is a bug); μ is log-variance scale (observed ≈−3; ±5 headroom catches divergent
    # Gibbs draws). Bounds-only: MCMC draws vary run to run (unseeded global RNG).
    @test all(isfinite.(m.mu_post)) && all(-8 .< m.mu_post .< 2)  # T159: (see note above)
    @test all(isfinite.(m.phi_post)) && all(-1 .< m.phi_post .< 1)  # T159: (see note above)

    # Display should include "leverage"
    io = IOBuffer()
    show(io, m)
    output = String(take!(io))
    @test occursin("leverage", lowercase(output))
end

# =============================================================================
# SV Student-t Deeper Coverage
# =============================================================================

@testset "SV Student-t deeper coverage" begin
    rng = Xoshiro(5002)
    n = 100
    y = randn(rng, n) .* exp.(cumsum(0.1 .* randn(rng, n)) ./ 2)

    m = estimate_sv(y; n_samples=(FAST ? 20 : 40), burnin=(FAST ? 10 : 20), dist=:studentt)

    @test m isa SVModel{Float64}
    @test m.dist == :studentt
    @test m.leverage == false
    @test all(m.volatility_mean .> 0)
    @test all(m.sigma_eta_post .> 0)

    # Display should include "Student-t"
    io = IOBuffer()
    show(io, m)
    output = String(take!(io))
    @test occursin("Student-t", output)

    # Forecast should work
    Random.seed!(5003)
    fc = forecast(m, 5)
    @test fc isa VolatilityForecast{Float64}
    @test fc.model_type == :sv
    @test all(fc.forecast .> 0)
end

# =============================================================================
# SV Leverage + Student-t Combined
# =============================================================================

@testset "SV leverage + Student-t combined" begin
    rng = Xoshiro(5004)
    n = 100
    y = randn(rng, n) .* exp.(cumsum(0.12 .* randn(rng, n)) ./ 2)

    m = estimate_sv(y; n_samples=(FAST ? 15 : 30), burnin=(FAST ? 8 : 15), dist=:studentt, leverage=true)

    @test m.leverage == true
    @test m.dist == :studentt
    @test all(m.volatility_mean .> 0)
end

# =============================================================================
# GARCH/ARCH Edge Cases: persistence >= 1
# =============================================================================

# Shared deterministic base fits (n=300) reused across edge-case, StatsAPI, and
# display testsets below — each reads distinct fields / constructs its own
# extreme model, so one shared fit per family suffices (dedupe).
rng = Xoshiro(5099)
y300 = randn(rng, 300)
garch300 = estimate_garch(y300, 1, 1)
egarch300 = estimate_egarch(y300, 1, 1)
gjr300 = estimate_gjr_garch(y300, 1, 1)
arch300 = estimate_arch(y300, 1)

@testset "Volatility edge cases: high persistence" begin
    @testset "GARCH halflife and unconditional_variance at boundary" begin
        # Estimate a model, then manually create one with extreme parameters
        m = garch300

        # Construct a model with persistence >= 1 using the GARCHModel constructor
        m_extreme = GARCHModel(
            m.y, m.p, m.q, m.mu,
            m.omega,
            [0.6],    # alpha high
            [0.5],    # beta high => persistence = 1.1
            m.conditional_variance, m.standardized_residuals,
            m.residuals, m.fitted, m.loglik, m.aic, m.bic,
            m.method, m.converged, m.iterations, m.param_vcov, m.dist, m.shape
        )

        @test persistence(m_extreme) >= 1.0
        @test halflife(m_extreme) == Inf
        @test unconditional_variance(m_extreme) == Inf
    end

    @testset "EGARCH persistence edge case" begin
        m = egarch300

        # Construct with beta sum >= 1
        m_extreme = EGARCHModel(
            m.y, m.p, m.q, m.mu, m.omega,
            m.alpha,
            m.gamma,
            [1.1],    # beta >= 1
            m.conditional_variance, m.standardized_residuals,
            m.residuals, m.fitted, m.loglik, m.aic, m.bic,
            m.method, m.converged, m.iterations, m.param_vcov, m.dist, m.shape
        )

        @test persistence(m_extreme) >= 1.0
        @test halflife(m_extreme) == Inf
        @test unconditional_variance(m_extreme) == Inf
    end

    @testset "GJR-GARCH persistence edge case" begin
        m = gjr300

        # Construct with persistence >= 1
        m_extreme = GJRGARCHModel(
            m.y, m.p, m.q, m.mu, m.omega,
            [0.4],    # alpha
            [0.3],    # gamma => alpha + gamma/2 + beta = 0.4 + 0.15 + 0.5 = 1.05
            [0.5],    # beta
            m.conditional_variance, m.standardized_residuals,
            m.residuals, m.fitted, m.loglik, m.aic, m.bic,
            m.method, m.converged, m.iterations, m.param_vcov, m.dist, m.shape
        )

        @test persistence(m_extreme) >= 1.0
        @test halflife(m_extreme) == Inf
        @test unconditional_variance(m_extreme) == Inf
    end

    @testset "ARCH halflife edge case: persistence <= 0" begin
        m = arch300

        # Construct with zero alpha
        m_zero = ARCHModel(
            m.y, m.q, m.mu, m.omega,
            [0.0],    # alpha = 0 => persistence = 0
            m.conditional_variance, m.standardized_residuals,
            m.residuals, m.fitted, m.loglik, m.aic, m.bic,
            m.method, m.converged, m.iterations
        )

        @test persistence(m_zero) <= 0.0
        @test halflife(m_zero) == Inf

        # Construct with persistence >= 1
        m_high = ARCHModel(
            m.y, m.q, m.mu, m.omega,
            [1.1],    # alpha >= 1
            m.conditional_variance, m.standardized_residuals,
            m.residuals, m.fitted, m.loglik, m.aic, m.bic,
            m.method, m.converged, m.iterations
        )

        @test persistence(m_high) >= 1.0
        @test halflife(m_high) == Inf
        @test unconditional_variance(m_high) == Inf
    end

    @testset "GARCH halflife edge case: persistence <= 0" begin
        m = garch300

        m_zero = GARCHModel(
            m.y, m.p, m.q, m.mu, m.omega,
            [0.0],    # alpha = 0
            [0.0],    # beta = 0  => persistence = 0
            m.conditional_variance, m.standardized_residuals,
            m.residuals, m.fitted, m.loglik, m.aic, m.bic,
            m.method, m.converged, m.iterations, m.param_vcov, m.dist, m.shape
        )

        @test persistence(m_zero) <= 0.0
        @test halflife(m_zero) == Inf
    end
end

# =============================================================================
# EGARCH / GJR-GARCH StatsAPI Completeness
# =============================================================================

@testset "EGARCH/GJR StatsAPI completeness" begin
    @testset "EGARCH StatsAPI" begin
        m = egarch300
        @test StatsAPI.nobs(m) == 300
        @test length(StatsAPI.coef(m)) == 5  # mu + omega + alpha + gamma + beta
        @test length(StatsAPI.residuals(m)) == 300
        @test length(StatsAPI.predict(m)) == 300
        # T159: sign pin (ll ≈-436) + exact IC wiring (k = 2+2q+p = 5 = dof).
        ll_eg = StatsAPI.loglikelihood(m)
        @test isfinite(ll_eg) && ll_eg < 0
        @test StatsAPI.aic(m) ≈ -2 * ll_eg + 2 * StatsAPI.dof(m) atol = 1e-8
        @test StatsAPI.bic(m) ≈ -2 * ll_eg + StatsAPI.dof(m) * log(StatsAPI.nobs(m)) atol = 1e-8
        @test StatsAPI.dof(m) == 2 + 2 * 1 + 1
        @test StatsAPI.islinear(m) == false
        @test arch_order(m) == 1
        @test garch_order(m) == 1
    end

    @testset "GJR-GARCH StatsAPI" begin
        m = gjr300
        @test StatsAPI.nobs(m) == 300
        @test length(StatsAPI.coef(m)) == 5
        @test length(StatsAPI.residuals(m)) == 300
        @test length(StatsAPI.predict(m)) == 300
        # T159: sign pin (ll ≈-436) + exact IC wiring (k = 2+2q+p = 5 = dof).
        ll_gjr = StatsAPI.loglikelihood(m)
        @test isfinite(ll_gjr) && ll_gjr < 0
        @test StatsAPI.aic(m) ≈ -2 * ll_gjr + 2 * StatsAPI.dof(m) atol = 1e-8
        @test StatsAPI.bic(m) ≈ -2 * ll_gjr + StatsAPI.dof(m) * log(StatsAPI.nobs(m)) atol = 1e-8
        @test StatsAPI.dof(m) == 2 + 2 * 1 + 1
        @test StatsAPI.islinear(m) == false
        @test arch_order(m) == 1
        @test garch_order(m) == 1
    end
end

# =============================================================================
# VolatilityForecast Display: horizon > 10 (triggers "..." branch)
# =============================================================================

@testset "VolatilityForecast display h > 10" begin
    m = garch300
    fc = forecast(m, 15; n_sim=500)

    io = IOBuffer()
    show(io, fc)
    output = String(take!(io))
    @test occursin("...", output)
    @test occursin("5 more", output)
end
