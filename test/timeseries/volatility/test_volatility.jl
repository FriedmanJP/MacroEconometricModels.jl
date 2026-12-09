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
if !@isdefined(FAST)
    const FAST = get(ENV, "MACRO_FAST_TESTS", "") == "1"
end

# ARCH/GARCH/GJR simulation now comes from the shared dgp_garch_family
# simulator (DGP-10 #799), which additionally returns the true conditional-
# variance path these helpers discarded. The rng-threaded GARCH(1,1)
# simulator below stays: the QMLE-sandwich testsets use its t5 arm.
# =============================================================================
# Helper: standardized innovation draw (unit variance): Gaussian or Student-t(5)
# =============================================================================
_std_innov(rng, innov) = innov === :t5 ?
    (randn(rng) / sqrt(sum(abs2, randn(rng, 5)) / 5)) / sqrt(5 / 3) :  # standardized t(5): Var[t5]=5/3
    randn(rng)

# rng-controllable GARCH(1,1) simulator with selectable innovation distribution
function simulate_garch11_rng(rng, n; omega=0.01, alpha1=0.05, beta1=0.90, mu=0.0, innov=:gauss)
    y = zeros(n); h = zeros(n)
    h[1] = omega / (1.0 - alpha1 - beta1)
    y[1] = mu + sqrt(h[1]) * _std_innov(rng, innov)
    for t in 2:n
        h[t] = omega + alpha1 * (y[t-1] - mu)^2 + beta1 * h[t-1]
        y[t] = mu + sqrt(h[t]) * _std_innov(rng, innov)
    end
    y
end

# =============================================================================
# ARCH Estimation Tests
# =============================================================================

@testset "ARCH estimation" begin
    rng = Xoshiro(123)
    y_arch = dgp_garch_family(rng; kind=:arch, omega=0.2, alpha=0.4,
                              T=1000).y
    m_arch = estimate_arch(y_arch, 1)  # shared deterministic MLE fit (dedupe)

    @testset "ARCH(1) basic" begin
        m = m_arch
        @test m isa ARCHModel{Float64}
        @test m.q == 1
        @test m.omega > 0
        @test all(m.alpha .> 0)
        @test length(m.conditional_variance) == length(y_arch)
        @test length(m.standardized_residuals) == length(y_arch)
        @test all(m.conditional_variance .> 0)
        # T159: sign pin (Gaussian ll ≈-785) + exact IC wiring (k = 2+q = dof).
        @test isfinite(m.loglik) && m.loglik < 0
        @test m.aic ≈ -2 * m.loglik + 2 * dof(m) atol = 1e-8
        @test m.bic ≈ -2 * m.loglik + dof(m) * log(length(y_arch)) atol = 1e-8
    end

    @testset "ARCH(1) stationarity" begin
        m = m_arch
        @test persistence(m) < 1.0
        @test persistence(m) > 0.0
    end

    @testset "ARCH(1) unconditional variance" begin
        m = m_arch
        uv = unconditional_variance(m)
        @test isfinite(uv)  # T159: (see note above)
        @test uv > 0
        # Should be roughly close to sample variance
        @test uv < var(y_arch) * 5
        # T159: exact definitional identity uv = ω/(1−Σα) recomputed from fields.
        @test uv ≈ m.omega / (1 - sum(m.alpha)) rtol = 1e-12
    end

    @testset "ARCH(2)" begin
        m2 = estimate_arch(y_arch, 2)
        @test m2.q == 2
        @test length(m2.alpha) == 2
        @test all(m2.alpha .> 0)
    end

    @testset "ARCH input validation" begin
        @test_throws ArgumentError estimate_arch(randn(Xoshiro(11), 10), 1)  # Too few obs
        @test_throws ArgumentError estimate_arch(randn(Xoshiro(12), 100), 0)  # q < 1
    end

    @testset "ARCH halflife" begin
        m = m_arch
        hl = halflife(m)
        @test isfinite(hl)
        @test hl > 0
        # T159: exact identity halflife = log(0.5)/log(persistence).
        @test hl ≈ log(0.5) / log(sum(m.alpha)) rtol = 1e-12
    end

    @testset "ARCH Integer input" begin
        y_int = round.(Int, y_arch .* 100)
        m = estimate_arch(y_int, 1)
        @test m isa ARCHModel{Float64}
    end
end

# =============================================================================
# GARCH Estimation Tests
# =============================================================================

@testset "GARCH estimation" begin
    rng = Xoshiro(456)
    y_garch = dgp_garch_family(rng; kind=:garch, omega=0.01, alpha=0.05,
                               beta=0.90, T=1000).y
    m_garch = estimate_garch(y_garch, 1, 1)  # shared deterministic MLE fit (dedupe)

    @testset "GARCH(1,1) basic" begin
        m = m_garch
        @test m isa GARCHModel{Float64}
        @test m.p == 1
        @test m.q == 1
        @test m.omega > 0
        @test all(m.alpha .> 0)
        @test all(m.beta .> 0)
        @test length(m.conditional_variance) == length(y_garch)
        @test all(m.conditional_variance .> 0)
    end

    @testset "GARCH(1,1) persistence" begin
        m = m_garch
        p = persistence(m)
        @test p < 1.0
        @test p > 0.5  # GARCH(1,1) typically has high persistence
    end

    @testset "GARCH(1,1) unconditional variance" begin
        m = m_garch
        uv = unconditional_variance(m)
        @test isfinite(uv)
        @test uv > 0
        # T159: exact identity uv = ω/(1−Σα−Σβ) recomputed from fields.
        @test uv ≈ m.omega / (1 - (sum(m.alpha) + sum(m.beta))) rtol = 1e-12
    end

    @testset "GARCH(2,1)" begin
        m = estimate_garch(y_garch, 2, 1)
        @test m.p == 2
        @test length(m.beta) == 2
    end

    @testset "GARCH(1,2)" begin
        m = estimate_garch(y_garch, 1, 2)
        @test m.q == 2
        @test length(m.alpha) == 2
    end

    @testset "GARCH arch/garch_order" begin
        m = m_garch
        @test arch_order(m) == 1
        @test garch_order(m) == 1
    end

    @testset "GARCH Integer input" begin
        y_int = round.(Int, y_garch .* 1000)
        m = estimate_garch(y_int)
        @test m isa GARCHModel{Float64}
    end
end

# =============================================================================
# EGARCH Estimation Tests
# =============================================================================

@testset "EGARCH estimation" begin
    rng = Xoshiro(789)
    # EGARCH with leverage (larger negative shocks → higher vol) on the
    # shared simulator (DGP-10 #799): same recursion as the inline loop.
    n = 1000
    y_lev = dgp_garch_family(rng; kind=:egarch, omega=-0.3, alpha=0.15,
                             gamma=-0.08, beta=0.95, T=n).y
    m_egarch = estimate_egarch(y_lev, 1, 1)  # shared deterministic MLE fit (dedupe)

    @testset "EGARCH(1,1) basic" begin
        m = m_egarch
        @test m isa EGARCHModel{Float64}
        @test m.p == 1
        @test m.q == 1
        @test length(m.gamma) == 1
        @test all(m.conditional_variance .> 0)
    end

    @testset "EGARCH leverage detection" begin
        m = m_egarch
        # Leverage coefficient should be negative for equity-like data
        @test m.gamma[1] < 0.1  # Allow some estimation noise
    end

    @testset "EGARCH persistence" begin
        m = m_egarch
        @test persistence(m) > 0.0
        @test persistence(m) < 1.0
    end

    @testset "EGARCH unconditional variance" begin
        m = m_egarch
        uv = unconditional_variance(m)
        @test isfinite(uv)
        @test uv > 0
        # T159: exact identity uv = exp(ω/(1−Σβ)) recomputed from fields.
        @test uv ≈ exp(m.omega / (1 - sum(m.beta))) rtol = 1e-12
    end

    @testset "EGARCH StatsAPI dof" begin
        m = m_egarch
        @test dof(m) == 2 + 2*1 + 1  # mu + omega + q alphas + q gammas + p betas
    end
end

# =============================================================================
# GJR-GARCH Estimation Tests
# =============================================================================

@testset "GJR-GARCH estimation" begin
    rng = Xoshiro(101)
    y_gjr = dgp_garch_family(rng; kind=:gjr, omega=0.01, alpha=0.03,
                             gamma=0.07, beta=0.85, T=1000).y
    m_gjr = estimate_gjr_garch(y_gjr, 1, 1)  # shared deterministic MLE fit (dedupe)

    @testset "GJR-GARCH(1,1) basic" begin
        m = m_gjr
        @test m isa GJRGARCHModel{Float64}
        @test m.p == 1
        @test m.q == 1
        @test length(m.gamma) == 1
        @test m.omega > 0
        @test all(m.conditional_variance .> 0)
    end

    @testset "GJR-GARCH asymmetry" begin
        m = m_gjr
        @test m.gamma[1] > 0  # Asymmetry should be detected
    end

    @testset "GJR-GARCH persistence" begin
        m = m_gjr
        p = persistence(m)
        @test p < 1.0
        @test p > 0.0
    end

    @testset "GJR-GARCH unconditional variance" begin
        m = m_gjr
        uv = unconditional_variance(m)
        @test isfinite(uv)
        @test uv > 0
        # T159: exact identity uv = ω/(1−Σα−Σγ/2−Σβ) — pins the γ/2 asymmetry weight.
        @test uv ≈ m.omega / (1 - (sum(m.alpha) + sum(m.gamma) / 2 + sum(m.beta))) rtol = 1e-12
    end
end

# =============================================================================
# Volatility Forecasting Tests
# =============================================================================

@testset "Volatility forecasting" begin
    rng = Xoshiro(202)
    y = dgp_garch_family(rng; kind=:garch, omega=0.01, alpha=0.05,
                         beta=0.90, T=500).y

    @testset "ARCH forecast" begin
        rng = Xoshiro(303)
        m = estimate_arch(y, 1)
        fc = forecast(m, 10; n_sim=500)
        @test fc isa VolatilityForecast{Float64}
        @test fc.horizon == 10
        @test fc.model_type == :arch
        @test length(fc.forecast) == 10
        @test all(fc.forecast .> 0)
        @test all(fc.ci_lower .> 0)
        @test all(fc.ci_upper .>= fc.ci_lower)
        @test all(fc.se .>= 0)
    end

    @testset "GARCH forecast" begin
        rng = Xoshiro(303)
        m = estimate_garch(y, 1, 1)
        fc = forecast(m, 10; n_sim=500)
        @test fc isa VolatilityForecast{Float64}
        @test fc.model_type == :garch
        @test length(fc.forecast) == 10
        @test all(fc.forecast .> 0)
        @test all(fc.ci_upper .>= fc.ci_lower)
    end

    @testset "EGARCH forecast" begin
        rng = Xoshiro(303)
        m = estimate_egarch(y, 1, 1)
        fc = forecast(m, 5; n_sim=500)
        @test fc isa VolatilityForecast{Float64}
        @test fc.model_type == :egarch
        @test length(fc.forecast) == 5
        @test all(fc.forecast .> 0)
    end

    @testset "GJR-GARCH forecast" begin
        rng = Xoshiro(303)
        m = estimate_gjr_garch(y, 1, 1)
        fc = forecast(m, 5; n_sim=500)
        @test fc isa VolatilityForecast{Float64}
        @test fc.model_type == :gjr_garch
        @test all(fc.forecast .> 0)
    end

    @testset "Forecast horizon validation" begin
        m = estimate_arch(y, 1)
        @test_throws ArgumentError forecast(m, 0)
        @test_throws ArgumentError forecast(m, -1)
    end

    @testset "Forecast mean reversion" begin
        rng = Xoshiro(404)
        m = estimate_garch(y, 1, 1)
        fc = forecast(m, 100; n_sim=500)
        uv = unconditional_variance(m)
        if isfinite(uv) && uv > 0
            # Long-horizon forecast should move toward unconditional variance
            @test abs(fc.forecast[end] - uv) < abs(fc.forecast[1] - uv) + uv * 0.5
        end
    end
end

# =============================================================================
# StatsAPI Compliance Tests
# =============================================================================

@testset "StatsAPI compliance" begin
    rng = Xoshiro(505)
    y = dgp_garch_family(rng; kind=:garch, omega=0.01, alpha=0.05,
                         beta=0.90, T=500).y

    @testset "ARCH StatsAPI" begin
        m = estimate_arch(y, 1)
        @test nobs(m) == 500
        @test length(coef(m)) == 3  # mu + omega + alpha
        @test length(residuals(m)) == 500
        @test length(predict(m)) == 500
        # T159: sign pin (ll ≈-289) + exact IC wiring (k = 2+q = dof).
        ll_arch = loglikelihood(m)
        @test isfinite(ll_arch) && ll_arch < 0
        @test aic(m) ≈ -2 * ll_arch + 2 * dof(m) atol = 1e-8
        @test bic(m) ≈ -2 * ll_arch + dof(m) * log(nobs(m)) atol = 1e-8
        @test dof(m) == 3
        @test islinear(m) == false
    end

    @testset "GARCH StatsAPI" begin
        m = estimate_garch(y, 1, 1)
        @test nobs(m) == 500
        @test length(coef(m)) == 4  # mu + omega + alpha + beta
        @test dof(m) == 4
        @test islinear(m) == false
        @test aic(m) < bic(m)  # BIC penalizes more for n > e²
    end

    @testset "EGARCH StatsAPI" begin
        m = estimate_egarch(y, 1, 1)
        @test length(coef(m)) == 5  # mu + omega + alpha + gamma + beta
        @test dof(m) == 5
    end

    @testset "GJR-GARCH StatsAPI" begin
        m = estimate_gjr_garch(y, 1, 1)
        @test length(coef(m)) == 5  # mu + omega + alpha + gamma + beta
        @test dof(m) == 5
    end
end

# =============================================================================
# Diagnostics Tests
# =============================================================================

@testset "Diagnostics" begin
    @testset "ARCH-LM on white noise" begin
        rng = Xoshiro(606)
        y_wn = randn(rng, 500)
        result = test_arch_lm(y_wn, 5)
        @test result.pvalue > 0.01  # White noise should not reject
        @test result.q == 5
        @test result.statistic >= 0
    end

    @testset "ARCH-LM on ARCH data" begin
        rng = Xoshiro(607)
        y_arch = dgp_garch_family(rng; kind=:arch, omega=0.1, alpha=0.5,
                                  T=1000).y
        result = test_arch_lm(y_arch, 5)
        @test result.pvalue < 0.05  # Should detect ARCH effects
    end

    @testset "ARCH-LM on fitted model" begin
        rng = Xoshiro(608)
        y = dgp_garch_family(rng; kind=:arch, omega=0.1, alpha=0.3,
                             T=500).y
        m = estimate_arch(y, 1)
        result = test_arch_lm(m, 5)
        # After fitting ARCH, standardized residuals should have less ARCH effect
        @test result.statistic >= 0
        @test 0 <= result.pvalue <= 1
    end

    @testset "ARCH-LM validation" begin
        @test_throws ArgumentError test_arch_lm(randn(Xoshiro(13), 5), 10)  # Too few obs
        @test_throws ArgumentError test_arch_lm(randn(Xoshiro(14), 100), 0)  # q < 1
    end

    @testset "Ljung-Box squared" begin
        rng = Xoshiro(609)
        y_wn = randn(rng, 500)
        result = test_ljung_box_squared(y_wn; lags=10)
        @test result.pvalue > 0.01  # No correlation in squared white noise
        @test result.lags == 10
        @test result.statistic >= 0
    end

    @testset "Ljung-Box squared on ARCH data" begin
        rng = Xoshiro(610)
        y = dgp_garch_family(rng; kind=:arch, omega=0.1, alpha=0.5,
                             T=1000).y
        z = y ./ std(y)
        result = test_ljung_box_squared(z; lags=10)
        @test result.pvalue < 0.05  # Should detect serial correlation in z²
    end

    @testset "Ljung-Box on fitted model" begin
        rng = Xoshiro(611)
        y = dgp_garch_family(rng; kind=:garch, omega=0.01, alpha=0.05,
                             beta=0.90, T=500).y
        m = estimate_garch(y, 1, 1)
        result = test_ljung_box_squared(m; lags=10)
        @test result.statistic >= 0
        @test 0 <= result.pvalue <= 1
    end
end

# =============================================================================
# News Impact Curve Tests
# =============================================================================

@testset "News impact curve" begin
    rng = Xoshiro(707)
    y = dgp_garch_family(rng; kind=:garch, omega=0.01, alpha=0.05,
                         beta=0.90, T=500).y

    @testset "GARCH NIC symmetry" begin
        m = estimate_garch(y, 1, 1)
        nic = news_impact_curve(m)
        @test length(nic.shocks) == 200
        @test length(nic.variance) == 200
        @test all(nic.variance .> 0)
        # Symmetric: variance at shock = +s should equal variance at shock = -s
        mid = length(nic.shocks) ÷ 2
        @test abs(nic.variance[1] - nic.variance[end]) / nic.variance[1] < 0.1
    end

    @testset "GJR-GARCH NIC asymmetry" begin
        y_gjr = dgp_garch_family(rng; kind=:gjr, omega=0.01, alpha=0.03,
                                 gamma=0.1, beta=0.85, T=1000).y
        m = estimate_gjr_garch(y_gjr, 1, 1)
        nic = news_impact_curve(m)
        # Negative shocks should produce higher variance than positive shocks
        neg_idx = findfirst(x -> x < 0, nic.shocks)
        pos_idx = findlast(x -> x > 0, nic.shocks)
        # At symmetric points, negative side should be steeper
        @test nic.variance[1] > nic.variance[end]  # Far negative > far positive
    end

    @testset "EGARCH NIC" begin
        m = estimate_egarch(y, 1, 1)
        nic = news_impact_curve(m)
        @test length(nic.shocks) == 200
        @test all(nic.variance .> 0)
    end

    @testset "NIC custom range" begin
        m = estimate_garch(y, 1, 1)
        nic = news_impact_curve(m; range=(-5.0, 5.0), n_points=100)
        @test length(nic.shocks) == 100
    end
end

# =============================================================================
# Stochastic Volatility Tests
# =============================================================================

@testset "SV estimation" begin
    rng = Xoshiro(808)
    # SV data on the shared simulator (DGP-10 #799)
    n_sv = 100
    mu_true = -1.0
    phi_true = 0.95
    sigma_eta_true = 0.2
    y_sv = dgp_sv(rng; mu=mu_true, phi=phi_true, sigma_eta=sigma_eta_true,
                  T=n_sv).y

    # Estimate :normal once and reuse across subtests
    Random.seed!(909)
    m_normal = estimate_sv(y_sv; n_draws=(FAST ? 20 : 50), burnin=(FAST ? 10 : 25), dist=:normal)

    @testset "Basic SV" begin
        @test m_normal isa SVModel{Float64}
        @test nobs(m_normal) == n_sv
        @test length(m_normal.mu_post) == (FAST ? 20 : 50)
        @test length(m_normal.phi_post) == (FAST ? 20 : 50)
        @test length(m_normal.sigma_eta_post) == (FAST ? 20 : 50)
        @test length(m_normal.volatility_mean) == n_sv
        @test size(m_normal.volatility_quantiles) == (n_sv, 3)
        @test all(m_normal.volatility_mean .> 0)
        @test m_normal.dist == :normal
        @test m_normal.leverage == false
    end

    @testset "SV persistence" begin
        phi_mean = mean(m_normal.phi_post)
        # With high persistence data, posterior should be near unit
        @test abs(phi_mean) < 1.0
        @test phi_mean > 0.0  # Should be positive
    end

    @testset "SV StatsAPI" begin
        @test nobs(m_normal) == n_sv
        @test length(coef(m_normal)) == 3  # mu, phi, sigma_eta
        @test length(residuals(m_normal)) == n_sv
        @test length(predict(m_normal)) == n_sv
        @test islinear(m_normal) == false
    end

    @testset "SV posterior shapes" begin
        @test all(m_normal.sigma_eta_post .> 0)  # sigma_eta is positive
        @test all(abs.(m_normal.phi_post) .< 1.0)  # phi in (-1, 1)
    end

    @testset "SV Student-t" begin
        Random.seed!(1010)
        m_t = estimate_sv(y_sv; n_draws=(FAST ? 20 : 50), burnin=(FAST ? 10 : 25), dist=:student_t)
        @test m_t isa SVModel{Float64}
        @test m_t.dist == :student_t
        @test all(m_t.volatility_mean .> 0)
    end

    @testset "SV input validation" begin
        @test_throws ArgumentError estimate_sv(randn(Xoshiro(15), 10))  # Too few obs
    end

    @testset "SV forecast" begin
        Random.seed!(1111)
        fc = forecast(m_normal, 5)
        @test fc isa VolatilityForecast{Float64}
        @test fc.model_type == :sv
        @test fc.horizon == 5
        @test all(fc.forecast .> 0)
        @test all(fc.ci_upper .> fc.ci_lower)
    end
end

# =============================================================================
# Display Tests
# =============================================================================

@testset "Display methods" begin
    rng = Xoshiro(1212)
    y = dgp_garch_family(rng; kind=:garch, omega=0.01, alpha=0.05,
                         beta=0.90, T=300).y

    @testset "ARCHModel display" begin
        m = estimate_arch(y, 1)
        io = IOBuffer()
        show(io, m)
        output = String(take!(io))
        @test occursin("ARCH(1)", output)
        @test occursin("ω", output)
        @test occursin("α[1]", output)
    end

    @testset "GARCHModel display" begin
        m = estimate_garch(y, 1, 1)
        io = IOBuffer()
        show(io, m)
        output = String(take!(io))
        @test occursin("GARCH(1,1)", output)
        @test occursin("β[1]", output)
    end

    @testset "EGARCHModel display" begin
        m = estimate_egarch(y, 1, 1)
        io = IOBuffer()
        show(io, m)
        output = String(take!(io))
        @test occursin("EGARCH(1,1)", output)
        @test occursin("γ[1]", output)
    end

    @testset "GJRGARCHModel display" begin
        m = estimate_gjr_garch(y, 1, 1)
        io = IOBuffer()
        show(io, m)
        output = String(take!(io))
        @test occursin("GJR-GARCH(1,1)", output)
    end

    @testset "VolatilityForecast display" begin
        m = estimate_garch(y, 1, 1)
        fc = forecast(m, 5; n_sim=500)
        io = IOBuffer()
        show(io, fc)
        output = String(take!(io))
        @test occursin("Volatility Forecast", output)
        @test occursin("garch", output)
    end

    @testset "SVModel display" begin
        rng = Xoshiro(1313)
        y_sv = dgp_sv(rng; T=100).y
        m = estimate_sv(y_sv; n_draws=(FAST ? 20 : 30), burnin=(FAST ? 10 : 15))
        io = IOBuffer()
        show(io, m)
        output = String(take!(io))
        @test occursin("Stochastic Volatility", output)
        @test occursin("φ", output)
    end
end

# =============================================================================
# GARCH-family QMLE sandwich SEs (Bollerslev–Wooldridge 1992) — T074 / #173
# =============================================================================
@testset "GARCH QMLE sandwich SEs (BW 1992)" begin
    Mod = MacroEconometricModels

    # (a) Backward-compat: cov_type=:hessian reproduces the OLD inverse-Hessian formula
    yg = simulate_garch11_rng(Xoshiro(11), 1500)
    mg = estimate_garch(yg, 1, 1)
    params_opt = vcat(mg.mu, log(mg.omega), log.(mg.alpha), log.(mg.beta))
    Hn = Mod._numerical_hessian(p -> Mod._garch_negloglik(p, mg.y, 1, 1), params_opt)
    Cn = Mod.robust_inv(Hn)
    se_h = stderror(mg; cov_type=:hessian)
    @test se_h[1] ≈ sqrt(max(Cn[1, 1], 0.0)) rtol=1e-8
    @test se_h[2] ≈ mg.omega   * sqrt(max(Cn[2, 2], 0.0)) rtol=1e-8
    @test se_h[3] ≈ mg.alpha[1] * sqrt(max(Cn[3, 3], 0.0)) rtol=1e-8
    @test se_h[4] ≈ mg.beta[1]  * sqrt(max(Cn[4, 4], 0.0)) rtol=1e-8

    # (b) Structural: default == :robust; transform-space sandwich is symmetric & PSD
    @test stderror(mg) ≈ stderror(mg; cov_type=:robust)
    se_r = stderror(mg; cov_type=:robust)
    # T159: kept — this block is structural (default==robust, sandwich PSD); the
    # robust-SE value pins live in (c) below on the larger-sample fit.
    @test all(isfinite, se_r) && all(se_r .> 0)
    S = Mod.ForwardDiff.jacobian(θ -> Mod._garch_loglik_contribs(θ, mg.y, 1, 1), params_opt)
    V = Mod._qmle_sandwich_cov(Hn, S)
    @test V ≈ V' rtol=1e-8
    @test all(diag(V) .>= 0)
    # invalid cov_type errors
    @test_throws ArgumentError stderror(mg; cov_type=:bogus)

    # (c) Correct-spec (Gaussian, large n): robust ≈ hessian up to sampling noise
    mg2 = estimate_garch(simulate_garch11_rng(Xoshiro(77), 4000), 1, 1)
    sr2 = stderror(mg2; cov_type=:robust)
    sh2 = stderror(mg2; cov_type=:hessian)
    @test 0.6 <= sr2[3] / sh2[3] <= 1.6
    @test 0.6 <= sr2[4] / sh2[4] <= 1.6
    @test 0.6 <= sr2[1] / sh2[1] <= 1.6   # T159: extended to μ (0.99) and ω (1.10)
    @test 0.6 <= sr2[2] / sh2[2] <= 1.6

    # (d) Fat-tail divergence (the point of the fix): t(5) innovations inflate the OPG
    #     meat B relative to H, so robust α/β SEs exceed the inverse-Hessian ones.
    mt = estimate_garch(simulate_garch11_rng(Xoshiro(2024), 3000;
                                             omega=0.02, alpha1=0.08, beta1=0.90, innov=:t5), 1, 1)
    srt = stderror(mt; cov_type=:robust)
    sht = stderror(mt; cov_type=:hessian)
    @test all(isfinite, srt) && all(srt .> 0)  # T159: (see note above)
    @test max(abs(srt[3] - sht[3]) / sht[3], abs(srt[4] - sht[4]) / sht[4]) > 0.05
    @test srt[3] > sht[3]
    @test srt[4] > sht[4]
    @test srt[2] > sht[2]   # T159: kurtosis also inflates the ω SE (1.29×); μ (≈1.00×) is location-robust, unpinned

    # (e) Monte-Carlo dispersion oracle: under misspecification the inverse-Hessian SE
    #     understates the true sampling dispersion; the robust SE tracks it better.
    R = 120; nrep = 1200
    ahat = Float64[]; ser = Float64[]; seh = Float64[]
    for r in 1:R
        yr = simulate_garch11_rng(Xoshiro(3000 + r), nrep;
                                  omega=0.02, alpha1=0.08, beta1=0.90, innov=:t5)
        mr = try; estimate_garch(yr, 1, 1); catch; continue; end
        mr.converged || continue
        a = stderror(mr; cov_type=:robust); b = stderror(mr; cov_type=:hessian)
        (all(isfinite, a) && all(isfinite, b)) || continue
        push!(ahat, mr.alpha[1]); push!(ser, a[3]); push!(seh, b[3])
    end
    @test length(ahat) >= 25
    sigma_mc = std(ahat)
    # The inverse-Hessian SE systematically understates the true sampling dispersion
    # under t(5) misspecification; the robust SE must recover at least half of the
    # understatement. (An absolute-distance comparison is knife-edge: with only ~40
    # surviving replications sigma_mc is noisy and the converged set is platform-
    # dependent — Windows resolves a different set — while both claims below are stable.)
    @test mean(seh) < sigma_mc
    @test mean(ser) - mean(seh) > 0.5 * (sigma_mc - mean(seh))

    # EGARCH / GJR smoke: robust SE finite, positive, correct length, ≠ hessian
    ye = simulate_garch11_rng(Xoshiro(303), 1200)
    me = estimate_egarch(ye, 1, 1)
    se_e = stderror(me; cov_type=:robust)
    se_eh = stderror(me; cov_type=:hessian)
    @test length(se_e) == 2 + 2 * 1 + 1 && all(isfinite, se_e) && all(se_e .> 0)
    # T159: Gaussian sim ⇒ sandwich ≈ Hessian on all 5 params (observed 0.98–1.11);
    # the 0.6–1.6 band mirrors (c) and catches delta-method Jacobian bugs (10–50×).
    @test all(0.6 .<= se_e ./ se_eh .<= 1.6)
    @test any(se_e .!= se_eh)
    mj = estimate_gjr_garch(ye, 1, 1)
    se_j = stderror(mj; cov_type=:robust)
    se_jh = stderror(mj; cov_type=:hessian)
    @test length(se_j) == 2 + 2 * 1 + 1 && all(isfinite, se_j) && all(se_j .> 0)
    @test all(0.6 .<= se_j ./ se_jh .<= 1.6)   # T159: observed 0.88–1.13
    @test any(se_j .!= se_jh)
end

# =============================================================================
# T090 (#189) SUB-4/SUB-5: SV layout + GARCH covariance cache (exact)
# =============================================================================

@testset "T090: SV contiguous layout + GARCH covariance cache" begin

    @testset "SUB-4: SV h_draws deterministic and correctly shaped" begin
        rng = Xoshiro(19004)
        y_sv = 0.05 .* randn(rng, 300)
        Random.seed!(42)
        m1 = estimate_sv(y_sv; n_draws=20, burnin=10)
        Random.seed!(42)
        m2 = estimate_sv(y_sv; n_draws=20, burnin=10)
        @test size(m1.h_draws) == (20, 300)         # public shape unchanged
        @test isequal(m1.h_draws, m2.h_draws)       # pure data movement: bit-identical
        @test isequal(m1.volatility_mean, m2.volatility_mean)
    end

    @testset "SUB-5: GARCH/EGARCH/GJR covariance cache" begin
        rng = Xoshiro(19005)
        n = 400
        h = zeros(n); yv = zeros(n)
        h[1] = 0.1
        for t in 2:n
            h[t] = 0.05 + 0.10 * yv[t-1]^2 + 0.80 * h[t-1]
            yv[t] = sqrt(h[t]) * randn(rng)
        end

        for (est, kfun) in ((y -> estimate_garch(y, 1, 1), m -> 2 + m.q + m.p),
                            (y -> estimate_egarch(y, 1, 1), m -> 2 + 2m.q + m.p),
                            (y -> estimate_gjr_garch(y, 1, 1), m -> 2 + 2m.q + m.p))
            m = est(yv)
            k = kfun(m)
            @test size(m.param_vcov) == (k, k)
            @test all(isfinite, m.param_vcov)        # T159: kept — excludes the all-Inf-cache escape hatch of the == pins below

            se_cached = stderror(m)                  # reads the cache
            @test se_cached == stderror(m)           # deterministic

            # NaN param_vcov cache forces the recompute path;
            # cached SEs must equal the from-scratch computation exactly
            nan_vcov = fill(NaN, k, k)
            m_nocache = if m isa GARCHModel
                GARCHModel(m.y, m.p, m.q, m.mu, m.omega, m.alpha, m.beta,
                           m.conditional_variance, m.standardized_residuals,
                           m.residuals, m.fitted, m.loglik, m.aic, m.bic,
                           m.method, m.converged, m.iterations, nan_vcov, m.dist, m.shape)
            elseif m isa EGARCHModel
                EGARCHModel(m.y, m.p, m.q, m.mu, m.omega, m.alpha, m.gamma, m.beta,
                            m.conditional_variance, m.standardized_residuals,
                            m.residuals, m.fitted, m.loglik, m.aic, m.bic,
                            m.method, m.converged, m.iterations, nan_vcov, m.dist, m.shape)
            else
                GJRGARCHModel(m.y, m.p, m.q, m.mu, m.omega, m.alpha, m.gamma, m.beta,
                              m.conditional_variance, m.standardized_residuals,
                              m.residuals, m.fitted, m.loglik, m.aic, m.bic,
                              m.method, m.converged, m.iterations, nan_vcov, m.dist, m.shape)
            end
            @test all(isnan, m_nocache.param_vcov)
            se_recomputed = stderror(m_nocache)
            @test se_cached == se_recomputed

            # :hessian path still works and differs from the sandwich in general
            se_h = stderror(m; cov_type=:hessian)
            @test length(se_h) == k
        end
    end

end

@testset "Student-t and GED GARCH likelihoods (#363/T264)" begin
    M = MacroEconometricModels
    nrm(z) = -(log(2π) + z^2) / 2

    @testset "densities are standardized to unit variance" begin
        # Simpson quadrature of exp(logpdf) over a wide domain.
        function moments(f; bound=400.0, N=400001)
            a, b = -bound, bound
            h = (b - a) / (N - 1)
            xs = [a + i * h for i in 0:(N - 1)]
            fx = [exp(f(x)) for x in xs]
            w = [i == 0 || i == N - 1 ? 1.0 : (i % 2 == 1 ? 4.0 : 2.0) for i in 0:(N - 1)]
            (sum(w .* fx) * h / 3, sum(w .* xs .^ 2 .* fx) * h / 3)
        end
        for nu in (5.0, 10.0, 50.0)
            m0, m2 = moments(z -> M._std_t_logpdf(z, nu))
            @test m0 ≈ 1.0 atol = 1e-6
            @test m2 ≈ 1.0 atol = 1e-3          # the (nu-2)/nu scaling is what does this
        end
        for nu in (1.0, 1.5, 2.0, 4.0)
            m0, m2 = moments(z -> M._std_ged_logpdf(z, nu))
            @test m0 ≈ 1.0 atol = 1e-5
            @test m2 ≈ 1.0 atol = 1e-6          # the lambda constant does this
        end
    end

    @testset "known limiting cases" begin
        # GED with nu = 2 IS the standard normal; nu = 1 is the unit-variance Laplace
        for z in -5.0:0.25:5.0
            @test M._std_ged_logpdf(z, 2.0) ≈ nrm(z) atol = 1e-12
            @test M._std_ged_logpdf(z, 1.0) ≈ log(1 / sqrt(2)) - sqrt(2) * abs(z) atol = 1e-12
            # Student-t converges to the normal as nu grows
            @test M._std_t_logpdf(z, 1e7) ≈ nrm(z) atol = 1e-4
            @test M._vol_innov_logpdf(z, :normal, 0.0) ≈ nrm(z) atol = 1e-14
        end
        # fatter tails than Gaussian: more mass far out for small nu
        @test M._std_t_logpdf(5.0, 4.0) > nrm(5.0)
        @test M._std_ged_logpdf(5.0, 1.0) > nrm(5.0)
        # A standardized fat-tailed density is MORE peaked at zero as well as fatter in the
        # tails — the mass it gives up is in the shoulders, not the centre.
        @test M._std_t_logpdf(0.0, 4.0) > M._std_t_logpdf(0.0, 1e7)
        @test M._std_ged_logpdf(0.0, 1.0) > M._std_ged_logpdf(0.0, 2.0)
    end

    @testset "shape transforms respect their constraints" begin
        for nu in (2.5, 5.0, 30.0)   # inside the clamp, so the round trip is exact
            @test M._vol_shape_transform(M._vol_shape_inverse(nu, :student_t), :student_t) ≈ nu atol = 1e-10
        end
        for nu in (0.5, 1.0, 2.0, 5.0)
            @test M._vol_shape_transform(M._vol_shape_inverse(nu, :ged), :ged) ≈ nu atol = 1e-10
        end
        # Student-t needs nu > 2 for a finite variance; the transform enforces it
        # Clamped strictly away from the singular boundaries at every coordinate, including
        # the extremes where `2 + exp(x)` would round to exactly 2.0 in Float64.
        for x in (-500.0, -50.0, -5.0, 0.0, 5.0, 500.0)
            @test M._vol_shape_transform(x, :student_t) > 2
            # T159: kept — excludes the +Inf escape hatch of the constraint pins.
            @test isfinite(M._vol_shape_transform(x, :student_t))
            @test M._vol_shape_transform(x, :ged) > 0
            @test isfinite(M._vol_shape_transform(x, :ged))  # T159: (see note above)
        end
        @test M._vol_dist_nparams(:normal) == 0
        @test M._vol_dist_nparams(:student_t) == 1
        @test M._vol_dist_nparams(:ged) == 1
        @test_throws ArgumentError M._vol_dist_check(:bogus)
    end

    @testset "the dist-aware likelihood reduces to the Gaussian one" begin
        rng = Random.Xoshiro(9); n = 500
        h = 0.5 .+ rand(rng, n)
        rsq = (h .* randn(rng, n) .^ 2)
        @test M._vol_negloglik_dist(h, rsq, n, :normal, 0.0) ≈
              M._volatility_negloglik(h, rsq, n) rtol = 1e-12
        @test M._vol_loglik_contribs_dist(h, rsq, :normal, 0.0) ≈
              M._volatility_loglik_contribs(h, rsq) rtol = 1e-12
    end

    @testset "recovers a known shape on simulated fat-tailed returns" begin
        function sim_t(n, om, al, be, nu; burn=2000, seed=4)
            rng = Random.Xoshiro(seed)
            N = n + burn; h = zeros(N); r = zeros(N)
            h[1] = om / (1 - al - be); sc = sqrt((nu - 2) / nu)
            for t in 2:N
                h[t] = om + al * r[t-1]^2 + be * h[t-1]
                r[t] = sqrt(h[t]) * (rand(rng, M.Distributions.TDist(nu)) * sc)
            end
            r[(burn + 1):end]
        end
        y = sim_t(2500, 0.05, 0.10, 0.85, 5.0)
        mn = estimate_garch(y, 1, 1)
        mt = estimate_garch(y, 1, 1; dist=:student_t)
        mg = estimate_garch(y, 1, 1; dist=:ged)

        @test mt.dist === :student_t && mg.dist === :ged && mn.dist === :normal
        @test isnan(mn.shape)                              # no shape under the Gaussian
        # T159: kept — subsumed by the shape-recovery pins below (scalar ≈/comparison
        # against finite targets fails on any non-finite value); belt-and-braces.
        @test mt.shape > 2 && isfinite(mt.shape)
        @test mg.shape > 0 && isfinite(mg.shape)  # T159: (see note above)
        @test isapprox(mt.shape, 5.0; atol=1.5)            # measured 4.79
        @test mg.shape < 2                                 # fatter than Gaussian
        # the fat-tailed likelihood fits better, and AIC/BIC charge for the extra parameter
        @test mt.loglik > mn.loglik
        @test mg.loglik > mn.loglik
        @test mt.aic < mn.aic
        @test mg.aic < mn.aic
        @test mt.aic ≈ -2 * mt.loglik + 2 * (2 + 1 + 1 + 1) rtol = 1e-10
        @test mn.aic ≈ -2 * mn.loglik + 2 * (2 + 1 + 1) rtol = 1e-10
        # the GARCH parameters themselves stay sensible
        for m in (mn, mt, mg)
            @test m.omega > 0 && m.alpha[1] > 0 && m.beta[1] > 0
            @test m.alpha[1] + m.beta[1] < 1
            @test all(m.conditional_variance .> 0)
        end
    end

    @testset "EGARCH and GJR accept the same distributions" begin
        rng = Random.Xoshiro(21); n = 1200
        y = randn(rng, n) .* 0.5
        for f in (estimate_egarch, estimate_gjr_garch)
            mn = f(y, 1, 1)
            mt = f(y, 1, 1; dist=:student_t)
            @test mn.dist === :normal && isnan(mn.shape)
            @test mt.dist === :student_t
            # T159: Gaussian data ⇒ effectively infinite ν (observed at the 500
            # ceiling); 30 is deep in the thin-tail region (t(30)≈Gaussian) while
            # transform bugs strand ν̂ near the 2.0 floor.
            @test isfinite(mt.shape) && mt.shape > 30
            @test isfinite(mt.loglik) && mt.loglik < 0
            # T159: exact IC wiring — the shape parameter counts (k = dof+1).
            @test mt.aic ≈ -2 * mt.loglik + 2 * (dof(mt) + 1) atol = 1e-8
            @test mt.bic ≈ -2 * mt.loglik + (dof(mt) + 1) * log(nobs(mt)) atol = 1e-8
            @test_throws ArgumentError f(y, 1, 1; dist=:bogus)
        end
    end

    @testset "dist=:normal is unchanged" begin
        rng = Random.Xoshiro(77); n = 1500
        y = randn(rng, n)
        m = estimate_garch(y, 1, 1)
        # the Gaussian path keeps the original parameter count and no shape
        @test m.dist === :normal
        @test isnan(m.shape)
        @test m.aic ≈ -2 * m.loglik + 2 * 4 rtol = 1e-10      # k = 2 + q + p
        @test_throws ArgumentError estimate_garch(y, 1, 1; dist=:bogus)
    end
end
