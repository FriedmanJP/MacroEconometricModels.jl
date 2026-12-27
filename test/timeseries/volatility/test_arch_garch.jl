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

struct _DummyVolModel_W4 <: AbstractVolatilityModel end

# =============================================================================
# ARCH Estimation Tests
# =============================================================================

@testset "ARCH estimation" begin
    y_arch = simulate_arch1(; n=1000, omega=0.2, alpha1=0.4, seed=123)
    m_arch = estimate_arch(y_arch, 1)

    @testset "ARCH(1) basic" begin
        m = m_arch
        @test m isa ARCHModel{Float64}
        @test m.q == 1
        @test m.omega > 0
        @test all(m.alpha .> 0)
        @test length(m.conditional_variance) == length(y_arch)
        @test length(m.standardized_residuals) == length(y_arch)
        @test all(m.conditional_variance .> 0)
        @test isfinite(m.loglik) && m.loglik < 0
        @test m.aic ≈ -2 * m.loglik + 2 * dof(m) atol = 1e-8
        @test m.bic ≈ -2 * m.loglik + dof(m) * log(length(y_arch)) atol = 1e-8
    end

    @testset "ARCH(1) stationarity, unconditional variance & halflife" begin
        m = m_arch
        @test 0.0 < persistence(m) < 1.0
        uv = unconditional_variance(m)
        @test isfinite(uv) && uv > 0 && uv < var(y_arch) * 5
        @test uv ≈ m.omega / (1 - sum(m.alpha)) rtol = 1e-12

        hl = halflife(m)
        @test isfinite(hl) && hl > 0
        @test hl ≈ log(0.5) / log(sum(m.alpha)) rtol = 1e-12
    end

    @testset "ARCH(2)" begin
        m2 = estimate_arch(y_arch, 2)
        @test m2.q == 2
        @test length(m2.alpha) == 2
        @test all(m2.alpha .> 0)
    end

    @testset "ARCH input validation & Integer fallback" begin
        @test_throws ArgumentError estimate_arch(randn(Xoshiro(11), 10), 1)
        @test_throws ArgumentError estimate_arch(randn(Xoshiro(12), 100), 0)

        y_int = round.(Int, y_arch .* 100)
        @test estimate_arch(y_int, 1) isa ARCHModel{Float64}
    end
end

# =============================================================================
# GARCH Estimation Tests
# =============================================================================

@testset "GARCH estimation" begin
    y_garch = simulate_garch11(; n=1000, omega=0.01, alpha1=0.05, beta1=0.90, seed=456)
    m_garch = estimate_garch(y_garch, 1, 1)

    @testset "GARCH(1,1) basic, persistence & unconditional variance" begin
        m = m_garch
        @test m isa GARCHModel{Float64}
        @test m.p == 1 && m.q == 1
        @test m.omega > 0 && all(m.alpha .> 0) && all(m.beta .> 0)
        @test length(m.conditional_variance) == length(y_garch)
        @test all(m.conditional_variance .> 0)
        @test 0.5 < persistence(m) < 1.0
        uv = unconditional_variance(m)
        @test isfinite(uv) && uv > 0
        @test uv ≈ m.omega / (1 - (sum(m.alpha) + sum(m.beta))) rtol = 1e-12
        @test arch_order(m) == 1
        @test garch_order(m) == 1
    end

    @testset "GARCH(2,1), GARCH(1,2) & Integer fallback" begin
        m21 = estimate_garch(y_garch, 2, 1)
        @test m21.p == 2 && length(m21.beta) == 2

        m12 = estimate_garch(y_garch, 1, 2)
        @test m12.q == 2 && length(m12.alpha) == 2

        y_int = round.(Int, y_garch .* 1000)
        @test estimate_garch(y_int) isa GARCHModel{Float64}
    end
end

# =============================================================================
# EGARCH Estimation Tests
# =============================================================================

@testset "EGARCH estimation" begin
    rng = Xoshiro(789)
    y_lev = dgp_garch_family(rng; kind=:egarch, omega=-0.3, alpha=0.15,
                             gamma=-0.08, beta=0.95, T=1000).y
    m_egarch = estimate_egarch(y_lev, 1, 1)

    @test m_egarch isa EGARCHModel{Float64}
    @test m_egarch.p == 1 && m_egarch.q == 1
    @test length(m_egarch.gamma) == 1
    @test all(m_egarch.conditional_variance .> 0)
    @test m_egarch.gamma[1] < 0.1
    @test 0.0 < persistence(m_egarch) < 1.0
    uv = unconditional_variance(m_egarch)
    @test isfinite(uv) && uv > 0
    # M-03: Jensen's inequality — E[σ²] = E[exp(log σ²)] > exp(E[log σ²]) whenever α or γ ≠ 0
    exp_elog = exp(m_egarch.omega / (1 - sum(m_egarch.beta)))
    @test uv > exp_elog
    # Degenerate zero-news EGARCH reduces exactly to exp(ω / (1 - Σβ))
    m_eg_flat = EGARCHModel(
        m_egarch.y, 1, 1, m_egarch.mu, m_egarch.omega, [0.0], [0.0], m_egarch.beta,
        m_egarch.conditional_variance, m_egarch.standardized_residuals,
        m_egarch.residuals, m_egarch.fitted, m_egarch.loglik, m_egarch.aic, m_egarch.bic,
        m_egarch.method, m_egarch.converged, m_egarch.iterations, m_egarch.param_vcov,
        m_egarch.dist, m_egarch.shape
    )
    @test unconditional_variance(m_eg_flat) ≈ exp_elog rtol = 1e-12
    @test dof(m_egarch) == 5
end

# =============================================================================
# Wave 3 Regressions: H-14 (q>=3, GJR γ<=0, zero-return AD), M-01, M-02, M-04
# =============================================================================

@testset "Wave 3 ARCH/GARCH regressions (H-14, M-01, M-02, M-04)" begin
    @testset "H-14: GARCH(1,3) & GARCH(1,4) feasible starts and convergence" begin
        rng = Xoshiro(31415)
        y = simulate_garch11(; n=800, omega=0.02, alpha1=0.08, beta1=0.85, seed=31416)
        for q_ord in (3, 4)
            mq = estimate_garch(y, 1, q_ord)
            @test mq.q == q_ord && length(mq.alpha) == q_ord
            @test isfinite(mq.loglik) && mq.loglik > -1e5
            @test sum(mq.alpha) + sum(mq.beta) < 1.0
            se_q = stderror(mq)
            @test length(se_q) == 2 + q_ord + 1
            @test all(isfinite, se_q) && all(se_q .>= 0)
            @test se_q[1] > 0 && se_q[2] > 0 && se_q[end] > 0
        end
    end

    @testset "H-14: GJR-GARCH permits γ ≤ 0 (reverse-leverage DGP)" begin
        rng = Xoshiro(31417)
        n = 1800
        h = zeros(n); y = zeros(n)
        # Positive shocks raise variance more than negative shocks: α = 0.14, γ = -0.09 (α + γ = 0.05 > 0)
        h[1] = 0.02 / (1 - 0.14 + 0.045 - 0.80)
        y[1] = sqrt(h[1]) * randn(rng)
        for t in 2:n
            ind = y[t - 1] < 0 ? 1.0 : 0.0
            h[t] = 0.02 + (0.14 - 0.09 * ind) * y[t - 1]^2 + 0.80 * h[t - 1]
            y[t] = sqrt(h[t]) * randn(rng)
        end
        mj = estimate_gjr_garch(y, 1, 1)
        @test mj.converged
        @test mj.gamma[1] < 0.0
        @test mj.alpha[1] + mj.gamma[1] >= 0.0
        @test all(isfinite, stderror(mj)) && all(stderror(mj) .> 0)
    end

    @testset "H-14: exact-zero returns safe for ForwardDiff under Student-t / GED" begin
        rng = Xoshiro(31418)
        y_base = simulate_garch11(; n=500, omega=0.05, alpha1=0.10, beta1=0.82, seed=31419)
        y_zeros = vcat(zeros(40), y_base[41:end])
        for dist in (:student_t, :ged)
            m = estimate_garch(y_zeros, 1, 1; dist=dist)
            @test isfinite(m.loglik) && m.loglik > -1e5
            se = stderror(m)
            @test all(isfinite, se) && all(se .> 0)
        end
    end

    @testset "M-01 & M-02: full vcov off-diagonals & ARCH BW sandwich" begin
        y = simulate_garch11(; n=1000, omega=0.02, alpha1=0.08, beta1=0.88, seed=31420)
        ma = estimate_arch(y, 1)
        Va_r = vcov(ma; cov_type=:robust)
        Va_h = vcov(ma; cov_type=:hessian)
        @test Va_r ≈ Va_r' atol=1e-10
        @test sqrt.(diag(Va_r)) ≈ stderror(ma; cov_type=:robust) rtol=1e-10
        @test sqrt.(diag(Va_h)) ≈ stderror(ma; cov_type=:hessian) rtol=1e-10
        @test Va_r != Va_h
        @test_throws ArgumentError stderror(ma; cov_type=:bogus)

        mg = estimate_garch(y, 1, 1)
        Vg = vcov(mg)
        @test Vg ≈ Vg' atol=1e-10
        @test sqrt.(diag(Vg)) ≈ stderror(mg) rtol=1e-10
        @test abs(Vg[3, 4]) > 1e-8   # Cov(α̂, β̂) strictly preserved (typically negative)
        @test Vg[3, 4] < 0.0

        # Scale equivariance: scaling returns by c=10 scales ω by c² while (α, β) stay invariant
        mg_s = estimate_garch(10.0 .* y, 1, 1)
        @test mg_s.omega ≈ 100.0 * mg.omega rtol=5e-2
        @test mg_s.alpha[1] ≈ mg.alpha[1] rtol=5e-2
        @test mg_s.beta[1] ≈ mg.beta[1] rtol=5e-2
    end

    @testset "M-04: forecast(::GARCHModel) uses exact analytical iteration (seed-invariant)" begin
        y = simulate_garch11(; n=600, omega=0.02, alpha1=0.08, beta1=0.85, seed=31421)
        mg = estimate_garch(y, 1, 1)
        fc1 = forecast(mg, 6; n_sim=200, seed=1)
        fc2 = forecast(mg, 6; n_sim=200, seed=2)
        @test fc1.forecast == fc2.forecast
        # Exact hand recursion h_{T+k|T} = ω + α e_T² + β h_T (k=1), ω + (α+β) h_{T+k-1|T} (k≥2)
        h_hand = zeros(6)
        h_hand[1] = mg.omega + mg.alpha[1] * mg.residuals[end]^2 + mg.beta[1] * mg.conditional_variance[end]
        for k in 2:6
            h_hand[k] = mg.omega + (mg.alpha[1] + mg.beta[1]) * h_hand[k - 1]
        end
        @test fc1.forecast ≈ h_hand rtol=1e-12
    end
end

# =============================================================================
# GJR-GARCH Estimation Tests
# =============================================================================

@testset "GJR-GARCH estimation" begin
    rng = Xoshiro(101)
    y_gjr = dgp_garch_family(rng; kind=:gjr, omega=0.01, alpha=0.03,
                             gamma=0.07, beta=0.85, T=1000).y
    m_gjr = estimate_gjr_garch(y_gjr, 1, 1)

    @test m_gjr isa GJRGARCHModel{Float64}
    @test m_gjr.p == 1 && m_gjr.q == 1
    @test length(m_gjr.gamma) == 1
    @test m_gjr.omega > 0 && all(m_gjr.conditional_variance .> 0)
    @test m_gjr.gamma[1] > 0
    @test 0.0 < persistence(m_gjr) < 1.0
    uv = unconditional_variance(m_gjr)
    @test isfinite(uv) && uv > 0
    @test uv ≈ m_gjr.omega / (1 - (sum(m_gjr.alpha) + sum(m_gjr.gamma) / 2 + sum(m_gjr.beta))) rtol = 1e-12
end

# =============================================================================
# Volatility Forecasting Tests
# =============================================================================

@testset "Volatility forecasting" begin
    y = simulate_garch11(; n=500, omega=0.01, alpha1=0.05, beta1=0.90, seed=202)

    @testset "ARCH forecast" begin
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
        @test_throws ArgumentError forecast(m, 0)
        @test_throws ArgumentError forecast(m, -1)
    end

    @testset "GARCH forecast, accessors & mean reversion" begin
        m = estimate_garch(y, 1, 1)
        fc = forecast(m, 10; n_sim=500)
        @test fc isa VolatilityForecast{Float64}
        @test fc.model_type == :garch
        @test length(fc.forecast) == 10
        @test all(fc.forecast .> 0)
        @test all(fc.ci_upper .>= fc.ci_lower)
        @test point_forecast(fc) === fc.forecast
        @test lower_bound(fc) === fc.ci_lower
        @test upper_bound(fc) === fc.ci_upper
        @test forecast_horizon(fc) == 10

        fc_long = forecast(m, 100; n_sim=500)
        uv = unconditional_variance(m)
        if isfinite(uv) && uv > 0
            @test abs(fc_long.forecast[end] - uv) < abs(fc_long.forecast[1] - uv) + uv * 0.5
        end
    end

    @testset "EGARCH & GJR-GARCH forecast" begin
        me = estimate_egarch(y, 1, 1)
        fce = forecast(me, 5; n_sim=500)
        @test fce isa VolatilityForecast{Float64} && fce.model_type == :egarch
        @test length(fce.forecast) == 5 && all(fce.forecast .> 0)

        mj = estimate_gjr_garch(y, 1, 1)
        fcj = forecast(mj, 5; n_sim=500)
        @test fcj isa VolatilityForecast{Float64} && fcj.model_type == :gjr_garch
        @test all(fcj.forecast .> 0)
    end
end

# =============================================================================
# StatsAPI Compliance, Accessors & Types Coverage
# =============================================================================

@testset "StatsAPI compliance & accessors" begin
    y500 = simulate_garch11(; n=500, omega=0.01, alpha1=0.05, beta1=0.90, seed=505)

    @testset "ARCH StatsAPI" begin
        m = estimate_arch(y500, 1)
        @test nobs(m) == 500
        @test length(coef(m)) == 3
        @test length(residuals(m)) == 500
        @test length(predict(m)) == 500
        ll_arch = loglikelihood(m)
        @test isfinite(ll_arch) && ll_arch < 0
        @test aic(m) ≈ -2 * ll_arch + 2 * dof(m) atol = 1e-8
        @test bic(m) ≈ -2 * ll_arch + dof(m) * log(nobs(m)) atol = 1e-8
        @test dof(m) == 3
        @test StatsAPI.dof_residual(m) > 0
        @test islinear(m) == false
        V = vcov(m)
        @test size(V, 1) == length(coef(m))
        ci = confint(m)
        @test size(ci, 2) == 2
    end

    @testset "GARCH/EGARCH/GJR StatsAPI & accessors" begin
        y400 = simulate_garch11(; n=400, seed=7064)
        garch = estimate_garch(y400)
        egarch = estimate_egarch(y400)
        gjr = estimate_gjr_garch(y400)

        @test arch_order(garch) == 1 && garch_order(garch) == 1
        @test persistence(garch) ≈ sum(garch.alpha) + sum(garch.beta)
        @test halflife(garch) > 0 && unconditional_variance(garch) > 0
        @test length(coef(garch)) == 4 && dof(garch) == 4

        @test arch_order(egarch) == 1 && garch_order(egarch) == 1
        @test persistence(egarch) ≈ sum(egarch.beta)
        @test unconditional_variance(egarch) > 0
        @test length(coef(egarch)) == 5 && dof(egarch) == 5

        @test arch_order(gjr) == 1 && garch_order(gjr) == 1
        @test persistence(gjr) ≈ sum(gjr.alpha) + sum(gjr.gamma) / 2 + sum(gjr.beta)
        @test unconditional_variance(gjr) > 0
        @test length(coef(gjr)) == 5 && dof(gjr) == 5

        for mod in (garch, egarch, gjr)
            @test nobs(mod) == 400
            @test length(residuals(mod)) == 400
            @test length(predict(mod)) == 400
            ll = loglikelihood(mod)
            @test isfinite(ll) && ll < 0
            @test aic(mod) ≈ -2 * ll + 2 * dof(mod) atol = 1e-8
            @test bic(mod) ≈ -2 * ll + dof(mod) * log(nobs(mod)) atol = 1e-8
            @test bic(mod) > aic(mod)
            @test StatsAPI.dof_residual(mod) > 0
            @test islinear(mod) == false
        end
    end

    @testset "GARCHModel show / StatsAPI (white noise)" begin
        rng = Xoshiro(11)
        y = randn(rng, 200)
        m = estimate_garch(y, 1, 1)
        @test m isa GARCHModel
        s = sprint(show, m)
        @test occursin("GARCH", s)
        @test length(m.fitted) == length(y)
        @test length(m.residuals) == length(y)
    end
end

# =============================================================================
# High-Persistence & Zero-Persistence Edge Cases
# =============================================================================

@testset "Volatility edge cases: persistence boundaries" begin
    rng = Xoshiro(5099)
    y300 = randn(rng, 300)
    garch300 = estimate_garch(y300, 1, 1)
    egarch300 = estimate_egarch(y300, 1, 1)
    gjr300 = estimate_gjr_garch(y300, 1, 1)
    arch300 = estimate_arch(y300, 1)

    @testset "GARCH persistence >= 1 and <= 0" begin
        m = garch300
        m_high = GARCHModel(
            m.y, m.p, m.q, m.mu, m.omega, [0.6], [0.5],
            m.conditional_variance, m.standardized_residuals,
            m.residuals, m.fitted, m.loglik, m.aic, m.bic,
            m.method, m.converged, m.iterations, m.param_vcov, m.dist, m.shape
        )
        @test persistence(m_high) >= 1.0
        @test halflife(m_high) == Inf
        @test unconditional_variance(m_high) == Inf

        m_zero = GARCHModel(
            m.y, m.p, m.q, m.mu, m.omega, [0.0], [0.0],
            m.conditional_variance, m.standardized_residuals,
            m.residuals, m.fitted, m.loglik, m.aic, m.bic,
            m.method, m.converged, m.iterations, m.param_vcov, m.dist, m.shape
        )
        @test persistence(m_zero) <= 0.0
        @test halflife(m_zero) == Inf
    end

    @testset "EGARCH persistence >= 1" begin
        m = egarch300
        m_high = EGARCHModel(
            m.y, m.p, m.q, m.mu, m.omega, m.alpha, m.gamma, [1.1],
            m.conditional_variance, m.standardized_residuals,
            m.residuals, m.fitted, m.loglik, m.aic, m.bic,
            m.method, m.converged, m.iterations, m.param_vcov, m.dist, m.shape
        )
        @test persistence(m_high) >= 1.0
        @test halflife(m_high) == Inf
        @test unconditional_variance(m_high) == Inf
    end

    @testset "GJR-GARCH persistence >= 1" begin
        m = gjr300
        m_high = GJRGARCHModel(
            m.y, m.p, m.q, m.mu, m.omega, [0.4], [0.3], [0.5],
            m.conditional_variance, m.standardized_residuals,
            m.residuals, m.fitted, m.loglik, m.aic, m.bic,
            m.method, m.converged, m.iterations, m.param_vcov, m.dist, m.shape
        )
        @test persistence(m_high) >= 1.0
        @test halflife(m_high) == Inf
        @test unconditional_variance(m_high) == Inf
    end

    @testset "ARCH persistence <= 0, >= 1, and high-alpha halflife" begin
        m = arch300
        m_zero = ARCHModel(
            m.y, m.q, m.mu, m.omega, [0.0],
            m.conditional_variance, m.standardized_residuals,
            m.residuals, m.fitted, m.loglik, m.aic, m.bic,
            m.method, m.converged, m.iterations
        )
        @test persistence(m_zero) <= 0.0
        @test halflife(m_zero) == Inf

        m_high = ARCHModel(
            m.y, m.q, m.mu, m.omega, [1.1],
            m.conditional_variance, m.standardized_residuals,
            m.residuals, m.fitted, m.loglik, m.aic, m.bic,
            m.method, m.converged, m.iterations
        )
        @test persistence(m_high) >= 1.0
        @test halflife(m_high) == Inf
        @test unconditional_variance(m_high) == Inf

        y_hp = simulate_arch1(; n=500, seed=7065, omega=0.1, alpha1=0.99)
        hl = halflife(estimate_arch(y_hp, 1))
        @test hl >= 0 || hl == Inf
    end
end

# =============================================================================
# Display Tests
# =============================================================================

@testset "Volatility display methods" begin
    y = simulate_garch11(; n=300, omega=0.01, alpha1=0.05, beta1=0.90, seed=1212)

    m_arch = estimate_arch(y, 1)
    s_arch = sprint(show, m_arch)
    @test occursin("ARCH(1)", s_arch) && occursin("ω", s_arch) && occursin("α[1]", s_arch)
    @test occursin("Persistence", s_arch)

    m_garch = estimate_garch(y, 1, 1)
    s_garch = sprint(show, m_garch)
    @test occursin("GARCH(1,1)", s_garch) && occursin("β[1]", s_garch)

    m_egarch = estimate_egarch(y, 1, 1)
    s_egarch = sprint(show, m_egarch)
    @test occursin("EGARCH(1,1)", s_egarch) && occursin("γ[1]", s_egarch)

    m_gjr = estimate_gjr_garch(y, 1, 1)
    @test occursin("GJR-GARCH(1,1)", sprint(show, m_gjr))

    fc_short = forecast(m_garch, 5; n_sim=500)
    s_fc = sprint(show, fc_short)
    @test occursin("Volatility Forecast", s_fc) && occursin("garch", s_fc)

    fc_arch = forecast(m_arch, 10; n_sim=500)
    s_fca = sprint(show, fc_arch)
    @test occursin("Volatility Forecast", s_fca) && occursin("arch", s_fca)

    fc_long = forecast(m_garch, 15; n_sim=500)
    s_fcl = sprint(show, fc_long)
    @test occursin("...", s_fcl) && occursin("5 more", s_fcl)
end

@testset "Wave 4B G6, G8 & ADR-02: Volatility dof guard, BEKK Tn > n & abstract vcov" begin
    rng = Xoshiro(20409)
    # G6: n <= max(p, q) + dof rejected cleanly
    @test_throws ArgumentError estimate_garch(randn(rng, 5), 1, 1)
    @test_throws ArgumentError estimate_arch(randn(rng, 4), 2)
    # G8: MGARCH (BEKK/DCC/CCC) requires Tn > n
    @test_throws ArgumentError estimate_bekk(randn(rng, 3, 3))
    @test_throws ArgumentError estimate_dcc(randn(rng, 3, 3))
    @test_throws ArgumentError estimate_ccc(randn(rng, 3, 3))
    # ADR-02: abstract fallback throws ArgumentError
    @test_throws ArgumentError StatsAPI.vcov(_DummyVolModel_W4())
end

@testset "EMP-050: Float32 GARCH stderror matches Float64 and rejects negative-var clamping" begin
    rng = Xoshiro(5050)
    y64 = dgp_garch_family(rng; kind=:garch, omega=0.05, alpha=0.10, beta=0.85, T=600).y
    y32 = Float32.(y64)
    m64 = estimate_garch(y64, 1, 1)
    m32 = estimate_garch(y32, 1, 1)
    @test m32 isa GARCHModel{Float32}
    se64 = stderror(m64)
    se32 = stderror(m32)
    @test all(isfinite, se32)
    @test all(se32 .> 0.0f0)
    @test isapprox(Float64.(se32), se64; rtol=0.10)
    se64_h = stderror(m64; cov_type=:hessian)
    se32_h = stderror(m32; cov_type=:hessian)
    @test all(isfinite, se32_h)
    @test isapprox(Float64.(se32_h), se64_h; rtol=0.10)

    # _vol_diag_se maps negative/non-finite variances to NaN while preserving exact PSD boundary zeros
    V_neg = [1.0 0.0; 0.0 -0.25]
    se_neg = MacroEconometricModels._vol_diag_se(V_neg)
    @test se_neg[1] == 1.0
    @test isnan(se_neg[2])
    V_zero = [0.0 0.0; 0.0 4.0]
    se_zero = MacroEconometricModels._vol_diag_se(V_zero)
    @test se_zero[1] == 0.0
    @test se_zero[2] == 2.0
    V_nf = [NaN 0.0; 0.0 Inf]
    se_nf = MacroEconometricModels._vol_diag_se(V_nf)
    @test isnan(se_nf[1])
    @test isnan(se_nf[2])
end
