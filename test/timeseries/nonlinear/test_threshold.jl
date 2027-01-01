# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.
#
# Tests for the nonlinear time series scaffold (EV-05 / #413):
# two-regime threshold LS, SETAR, Hansen (1996) linearity test, Hansen (2000)
# threshold confidence interval.
#
# Oracle discipline
# -----------------
# The issue names R `tsDyn::setar` as the cross-implementation oracle, but tsDyn
# is not installed in this environment. Primary in-env validation is therefore:
#   (1) analytic RECOVERY property — on a fixed-seed, large-n, low-noise
#       SETAR(2;1,1) DGP the SSR-grid minimiser recovers the true γ and per-regime
#       β within a seeded tolerance (grid over order statistics of q gives the
#       unique concentrated-SSR minimiser);
#   (2) KNOWN-VALUE oracle — the Hansen (2000, Table 1) constants
#       c(.90)=5.94, c(.95)=7.35, c(.99)=10.59 asserted exactly, and cross-checked
#       against their closed form (they solve (1−exp(−c/2))² = α);
#   (3) MONTE-CARLO analytic property for the linearity test — fixed-regressor
#       bootstrap p-values reject on the SETAR DGP and do not over-reject on a
#       linear-AR null.
# No reference numerics are invented.

using Test
using MacroEconometricModels
using StatsAPI
using Random
using Statistics
using LinearAlgebra

# -----------------------------------------------------------------------------
# Fixed-seed DGPs
# -----------------------------------------------------------------------------

"""Simulate a two-regime SETAR(2;1,1): switch on y_{t-1} ≤ γ."""
function _sim_setar(; n::Int, gamma::Float64=0.0,
                    b1=(0.5, 0.6), b2=(-0.3, -0.4), sigma::Float64=0.3,
                    seed::Int=20240716)
    rng = Xoshiro(seed)
    y = zeros(n)
    for t in 2:n
        if y[t-1] <= gamma
            y[t] = b1[1] + b1[2] * y[t-1] + sigma * randn(rng)
        else
            y[t] = b2[1] + b2[2] * y[t-1] + sigma * randn(rng)
        end
    end
    return y
end

"""Simulate a linear AR(1) (the linearity-test null)."""
function _sim_ar1(; n::Int, phi::Float64=0.4, sigma::Float64=1.0, seed::Int=1)
    rng = Xoshiro(seed)
    y = zeros(n)
    for t in 2:n
        y[t] = phi * y[t-1] + sigma * randn(rng)
    end
    return y
end

@testset "Nonlinear: Threshold / SETAR (EV-05)" begin

    # =========================================================================
    # (1) Analytic recovery oracle — SSR grid recovers γ and per-regime β
    # =========================================================================
    @testset "SETAR recovery on fixed-seed DGP" begin
        y = _sim_setar(; n=3000, gamma=0.0, b1=(0.5, 0.6), b2=(-0.3, -0.4),
                       sigma=0.3, seed=20240716)
        m = estimate_setar(y, 1; d=1, linearity=false)

        @test m isa ThresholdModel
        @test m isa MacroEconometricModels.AbstractNonlinearTSModel
        @test m.is_setar
        @test m.p == 1 && m.d == 1
        # True threshold is 0.0; the SSR minimiser must land in a tight band.
        @test isapprox(m.gamma, 0.0; atol=0.08)
        # Per-regime coefficients recover the DGP within a seeded tolerance.
        @test isapprox(m.beta1[1], 0.5; atol=0.06)
        @test isapprox(m.beta1[2], 0.6; atol=0.06)
        @test isapprox(m.beta2[1], -0.3; atol=0.06)
        @test isapprox(m.beta2[2], -0.4; atol=0.06)
        # Pooled SSR equals the sum of regime SSRs, residual decomposition holds.
        @test isapprox(m.ssr, m.ssr1 + m.ssr2; rtol=1e-12)
        @test m.n1 + m.n2 == m.n
        @test isapprox(m.sigma2, m.ssr / m.n; rtol=1e-12)
        # Threshold estimate lies inside its own CI.
        @test m.gamma_ci[1] <= m.gamma <= m.gamma_ci[2]
    end

    # =========================================================================
    # Concentrated SSR at γ̂ is the grid minimum (definition of the estimator)
    # =========================================================================
    @testset "γ̂ minimises the concentrated SSR over the grid" begin
        y = _sim_setar(; n=800, seed=99)
        m = estimate_setar(y, 1; d=1, linearity=false)
        yy, X, q = MacroEconometricModels._setar_design(Float64.(y), 1, 1, 1)
        grid = MacroEconometricModels._threshold_grid(q, 0.15)
        smin = Inf
        for g in grid
            s, _, ok = MacroEconometricModels._split_ssr(yy, X, q, g; min_obs=2)
            ok && (smin = min(smin, s))
        end
        @test isapprox(m.ssr, smin; rtol=1e-10)
        @test all(g -> begin
            s, _, ok = MacroEconometricModels._split_ssr(yy, X, q, g; min_obs=2)
            !ok || s >= m.ssr - 1e-10
        end, grid)
    end

    # =========================================================================
    # (2) Hansen (2000) tabulated critical constants — asserted EXACTLY
    # =========================================================================
    @testset "Hansen (2000) critical values — exact closed form & Table 1" begin
        @test isapprox(MacroEconometricModels._hansen2000_crit(0.68), -2 * log(1 - sqrt(0.68)); atol=1e-12)
        @test isapprox(MacroEconometricModels._hansen2000_crit(0.90), 5.94; atol=1e-2)
        @test isapprox(MacroEconometricModels._hansen2000_crit(0.95), 7.35; atol=1e-2)
        @test isapprox(MacroEconometricModels._hansen2000_crit(0.99), 10.59; atol=1e-2)
        @test isapprox(MacroEconometricModels._hansen2000_crit(0.80), -2 * log(1 - sqrt(0.80)); atol=1e-12)
        @test MacroEconometricModels.HANSEN2000_CRIT == (var"0.90"=5.94, var"0.95"=7.35, var"0.99"=10.59)
        @test_throws ArgumentError MacroEconometricModels._hansen2000_crit(0.0)
        @test_throws ArgumentError MacroEconometricModels._hansen2000_crit(1.0)
        # Cross-check against the closed form: c(α) solves (1 − exp(−c/2))² = α.
        cdf(x) = (1 - exp(-x/2))^2
        @test isapprox(cdf(MacroEconometricModels._hansen2000_crit(0.68)), 0.68; atol=1e-12)
        @test isapprox(cdf(5.94), 0.90; atol=1e-3)
        @test isapprox(cdf(7.35), 0.95; atol=1e-3)
        @test isapprox(cdf(10.59), 0.99; atol=1e-3)
    end

    # =========================================================================
    # Hansen (2000) CI properties
    # =========================================================================
    @testset "Hansen (2000) threshold CI" begin
        y = _sim_setar(; n=400, seed=3, b1=(1.0, 0.5), b2=(-1.0, -0.5))
        m90 = estimate_setar(y, 1; d=1, linearity=false, conf_level=0.90)
        m95 = estimate_setar(y, 1; d=1, linearity=false, conf_level=0.95)
        m99 = estimate_setar(y, 1; d=1, linearity=false, conf_level=0.99)
        # γ̂ inside every CI; nested CIs widen with the confidence level.
        for m in (m90, m95, m99)
            @test m.gamma_ci[1] <= m.gamma <= m.gamma_ci[2]
        end
        @test m90.gamma_ci[1] >= m95.gamma_ci[1] - 1e-9
        @test m90.gamma_ci[2] <= m95.gamma_ci[2] + 1e-9
        @test m95.gamma_ci[1] >= m99.gamma_ci[1] - 1e-9
        @test m95.gamma_ci[2] <= m99.gamma_ci[2] + 1e-9
        # Heteroskedasticity correction runs and returns a finite interval.
        mh = estimate_setar(y, 1; d=1, linearity=false, conf_level=0.95, het=true)
        # T159: kept — the bracketing below guards the het-corrected interval.
        @test all(isfinite, mh.gamma_ci)
        @test mh.gamma_ci[1] <= mh.gamma <= mh.gamma_ci[2]
    end

    # =========================================================================
    # (3) Hansen (1996) linearity test — rejects SETAR, size on linear null
    # =========================================================================
    @testset "Linearity test rejects the SETAR DGP" begin
        y = _sim_setar(; n=400, seed=3, b1=(1.0, 0.5), b2=(-1.0, -0.5))
        X = hcat(ones(length(y)-1), y[1:end-1])
        lt = test_hansen_linearity(y[2:end], X, y[1:end-1]; n_boot=200,
                                   rng=Xoshiro(11))
        @test lt isa HansenLinearityTest
        @test lt isa StatsAPI.HypothesisTest
        @test lt.sup_lm > 0
        @test lt.sup_wald > 0
        @test 0.0 <= lt.pvalue_lm <= 1.0
        @test lt.pvalue_lm < 0.05     # strong regime switch ⇒ reject linearity
        @test lt.pvalue_wald < 0.05
    end

    @testset "Linearity test does not over-reject a linear AR(1) null" begin
        # Single fixed-seed linear draw should NOT reject at 5%.
        y = _sim_ar1(; n=300, phi=0.4, seed=7)
        X = hcat(ones(length(y)-1), y[1:end-1])
        lt = test_hansen_linearity(y[2:end], X, y[1:end-1]; n_boot=300,
                                   rng=Xoshiro(11))
        @test lt.pvalue_lm > 0.05

        # Small Monte-Carlo: bootstrap p-values must not systematically over-reject.
        MC = 30
        rej10 = 0
        below = Float64[]
        for s in 1:MC
            yy = _sim_ar1(; n=140, phi=0.4, seed=1000 + s)
            Xs = hcat(ones(length(yy)-1), yy[1:end-1])
            l = test_hansen_linearity(yy[2:end], Xs, yy[1:end-1]; n_boot=99,
                                      rng=Xoshiro(500 + s))
            push!(below, l.pvalue_lm)
            l.pvalue_lm < 0.10 && (rej10 += 1)
        end
        # Nominal rejection at 10% is ~0.10; allow generous MC slack but flag gross
        # over-rejection (a broken bootstrap would reject almost always).
        @test rej10 / MC <= 0.40
        @test mean(below) > 0.15
    end

    # =========================================================================
    # SETAR auto-delay selection
    # =========================================================================
    @testset "SETAR :auto delay selection" begin
        # DGP switches on y_{t-2}; :auto should prefer d = 2.
        rng = Xoshiro(42)
        n = 1500
        y = zeros(n)
        for t in 3:n
            if y[t-2] <= 0.0
                y[t] = 0.6 + 0.5 * y[t-1] + 0.3 * randn(rng)
            else
                y[t] = -0.6 - 0.3 * y[t-1] + 0.3 * randn(rng)
            end
        end
        m = estimate_setar(y, 2; d=:auto, linearity=false)
        @test m.d == 2
        mr = estimate_setar(y, 2; d=1:2, linearity=false)
        @test mr.d == 2
    end

    # =========================================================================
    # Generic two-regime threshold API + input validation
    # =========================================================================
    @testset "estimate_threshold generic API and validation" begin
        y = _sim_setar(; n=600, seed=5)
        X = hcat(ones(length(y)-1), y[1:end-1])
        q = y[1:end-1]
        m = estimate_threshold(y[2:end], X, q; linearity=false)
        @test m isa ThresholdModel
        @test !m.is_setar
        @test size(m.X, 2) == 2
        @test length(m.regime) == m.n
        @test count(m.regime) == m.n1

        # trim out of range
        @test_throws ArgumentError estimate_threshold(y[2:end], X, q; trim=0.6, linearity=false)
        @test_throws ArgumentError estimate_threshold(y[2:end], X, q; trim=0.0, linearity=false)
        # dimension mismatch
        @test_throws DimensionMismatch estimate_threshold(y[2:end], X, q[1:end-1]; linearity=false)
        # too few observations for two 2-regressor regimes (need ≥ 2·(k+1) = 6)
        yt = randn(Xoshiro(1), 5); Xt = hcat(ones(5), randn(Xoshiro(2), 5))
        @test_throws ArgumentError estimate_threshold(yt, Xt, yt; trim=0.15, linearity=false)
        # SETAR order guard
        @test_throws ArgumentError estimate_setar(y, 0)
    end

    # =========================================================================
    # Forecast (bootstrap simulation)
    # =========================================================================
    @testset "SETAR bootstrap forecast" begin
        y = _sim_setar(; n=800, seed=8)
        m = estimate_setar(y, 1; d=1, linearity=false)
        f = forecast(m, 8; n_sim=500, conf_level=0.90, rng=Xoshiro(5))
        @test f isa ThresholdForecast
        @test f.horizon == 8
        @test length(f.forecast) == 8
        @test length(f.ci_lower) == 8 == length(f.ci_upper)
        @test all(f.ci_lower .<= f.forecast .+ 1e-8)
        @test all(f.forecast .- 1e-8 .<= f.ci_upper)
        @test all(f.se .>= 0)
        # AbstractForecastResult accessors
        @test point_forecast(f) == f.forecast
        @test forecast_horizon(f) == 8
        # generic threshold cannot forecast
        X = hcat(ones(length(y)-1), y[1:end-1])
        mg = estimate_threshold(y[2:end], X, y[1:end-1]; linearity=false)
        @test_throws ArgumentError forecast(mg, 5)
        @test_throws ArgumentError forecast(m, 0)
    end

    # =========================================================================
    # Information criteria and StatsAPI accessors
    # =========================================================================
    @testset "AIC/BIC and StatsAPI accessors" begin
        y = _sim_setar(; n=500, seed=13)
        m = estimate_setar(y, 1; d=1, linearity=false)
        npar = 2 * m.k + 2
        ll = -m.n/2 * (log(2π) + log(m.sigma2) + 1)
        @test isapprox(m.aic, -2ll + 2npar; rtol=1e-10)
        @test isapprox(m.bic, -2ll + log(m.n)*npar; rtol=1e-10)
        @test loglikelihood(m) ≈ ll rtol=1e-10
        @test aic(m) ≈ -2 * loglikelihood(m) + 2 * dof(m) atol=1e-10
        @test nobs(m) == m.n
        @test length(residuals(m)) == m.n
        @test length(coef(m)) == 2 * m.k
        @test dof(m) == npar
        # M-01: stderror & block-diagonal vcov consistency
        se = stderror(m)
        V = vcov(m)
        @test length(se) == 2 * m.k
        @test se ≈ vcat(m.se1, m.se2) atol=1e-12
        @test size(V) == (2 * m.k, 2 * m.k)
        @test V ≈ V' atol=1e-12
        @test sqrt.(diag(V)) ≈ se rtol=1e-10
        @test all(iszero, V[1:m.k, (m.k + 1):end])  # disjoint regimes -> zero cross-regime covariance
    end

    # =========================================================================
    # Display, refs, plotting smoke tests
    # =========================================================================
    @testset "report / refs / plot_result" begin
        y = _sim_setar(; n=400, seed=21)
        m = estimate_setar(y, 1; d=1, n_boot=100, rng=Xoshiro(3))
        @test m.linearity !== nothing

        io = IOBuffer()
        report(io, m)
        s = String(take!(io))
        @test occursin("SETAR", s)
        @test occursin("Regime 1", s)
        @test occursin("Regime 2", s)
        @test occursin("Hansen", s)

        # refs render for the model and the linearity test
        rio = IOBuffer(); refs(rio, m)
        rs = String(take!(rio))
        @test occursin("Hansen", rs)
        @test occursin("Tong", rs)
        rio2 = IOBuffer(); refs(rio2, m.linearity)
        @test occursin("Hansen", String(take!(rio2)))

        # forecast show
        f = forecast(m, 5; n_sim=200, rng=Xoshiro(1))
        fio = IOBuffer(); show(fio, f)
        @test occursin("Forecast", String(take!(fio)))

        # both plot views produce non-empty HTML
        p1 = plot_result(m; view=:regimes)
        @test p1 isa MacroEconometricModels.PlotOutput
        @test occursin("svg", p1.html)
        p2 = plot_result(m; view=:ssr)
        @test occursin("svg", p2.html)
        @test_throws ArgumentError plot_result(m; view=:bogus)
    end

    @testset "Wave 4B F5, G6, D6 & ADR-02: Threshold guards, d>p forecast, floatmin & block vcov" begin
        rng = Xoshiro(20411)
        y_th = _sim_setar(; n=120, seed=41)
        # G6: d > p retains max(p, d) history so forecast never throws BoundsError
        m_dp = estimate_setar(y_th, 1; d=6, linearity=false)
        @test length(m_dp.y_history) == 6
        fc_dp = forecast(m_dp, 5; n_sim=100, rng=Xoshiro(20412))
        @test length(fc_dp.forecast) == 5 && all(isfinite, fc_dp.forecast)

        # D6: noiseless exact-fit threshold regression produces finite loglik/aic/bic
        x_ex = randn(rng, 80)
        X_ex = hcat(ones(80), x_ex)
        q_ex = randn(rng, 80)
        y_ex = [q_ex[t] <= 0.0 ? (1.0 + 2.0 * x_ex[t]) : (-1.0 - 0.5 * x_ex[t]) for t in 1:80]
        m_ex = estimate_threshold(y_ex, X_ex, q_ex; linearity=false)
        @test isfinite(m_ex.aic) && isfinite(m_ex.bic) && isfinite(loglikelihood(m_ex))

        # F5: NaN/Inf, dimension mismatch, and n_boot < 1 rejected cleanly
        y_nan = copy(y_th); y_nan[5] = NaN
        @test_throws DataValidationError estimate_setar(y_nan, 1; d=1, linearity=false)
        @test_throws DataValidationError estimate_threshold(y_nan[2:end], hcat(ones(119), y_th[1:end-1]), y_th[1:end-1]; linearity=false)
        @test_throws DataValidationError test_hansen_linearity(y_nan[2:end], hcat(ones(119), y_th[1:end-1]), y_th[1:end-1]; n_boot=10)
        @test_throws ArgumentError test_hansen_linearity(y_th[2:end], hcat(ones(119), y_th[1:end-1]), y_th[1:end-1]; n_boot=0)
        @test_throws DimensionMismatch test_hansen_linearity(y_th[2:end], hcat(ones(100), y_th[1:100]), y_th[1:end-1]; n_boot=10)

        # ADR-02 helper: full block-diagonal OLS covariance has non-zero within-regime off-diagonals
        V_full = MacroEconometricModels._threshold_vcov(m_dp)
        @test size(V_full) == (2 * m_dp.k, 2 * m_dp.k)
        @test V_full ≈ V_full' atol=1e-12
        @test sqrt.(diag(V_full)) ≈ stderror(m_dp) rtol=1e-10
        @test all(iszero, V_full[1:m_dp.k, (m_dp.k + 1):end])
        @test abs(V_full[1, 2]) > 0.0
    end

    @testset "v2.2.2 regression: EMP-067 SETAR Sample (adjusted) span for d range" begin
        y_span = _sim_setar(; n=135, seed=67)
        m_rng = estimate_setar(y_span, 2; d=1:6, linearity=false)
        @test m_rng.n == 129
        @test length(m_rng.y_history) == 6
        s_rng = sprint(show, m_rng)
        @test occursin("7 – 135", s_rng)
        @test !occursin("3 – 131", s_rng)
    end

    @testset "Issue #1169: SETAR forecast centering & Stine DoF rescaling" begin
        # Pillar 1: exact per-regime pool variance == SSR_r / (n_r - k)
        y_s = _sim_setar(; n=42, gamma=0.0, b1=(0.5, 0.5), b2=(-0.4, -0.3), sigma=0.6, seed=116911)
        m_s = estimate_setar(y_s, 2; d=1, linearity=false)
        r1 = m_s.residuals[m_s.regime]
        r2 = m_s.residuals[.!m_s.regime]
        p1 = MacroEconometricModels._bootstrap_residual_pool(r1, m_s.k; center=true, dof_adjust=true)
        p2 = MacroEconometricModels._bootstrap_residual_pool(r2, m_s.k; center=true, dof_adjust=true)
        @test abs(mean(p1)) < 1e-12
        @test abs(mean(p2)) < 1e-12
        @test mean(abs2, p1) ≈ m_s.ssr1 / (m_s.n1 - m_s.k) rtol=1e-12
        @test mean(abs2, p2) ≈ m_s.ssr2 / (m_s.n2 - m_s.k) rtol=1e-12

        # 1-step simulated forecast SE tracks DoF-corrected active regime SD (not shrunk sqrt((n_r-k)/n_r))
        s2_act = m_s.y_history[end] <= m_s.gamma ? (m_s.ssr1 / (m_s.n1 - m_s.k)) : (m_s.ssr2 / (m_s.n2 - m_s.k))
        f1 = forecast(m_s, 1; n_sim=8000, conf_level=0.90, rng=Xoshiro(116912))
        @test f1.se[1] ≈ sqrt(s2_act) rtol=0.04

        # Pillar 2: scale equivariance (y -> 100y scales forecast SE & band width by 100x)
        m_100 = estimate_setar(100.0 .* y_s, 2; d=1, linearity=false)
        f100 = forecast(m_100, 1; n_sim=8000, conf_level=0.90, rng=Xoshiro(116912))
        @test f100.se[1] ≈ 100.0 * f1.se[1] rtol=1e-6
        @test (f100.ci_upper[1] - f100.ci_lower[1]) ≈ 100.0 * (f1.ci_upper[1] - f1.ci_lower[1]) rtol=1e-6

        # Pillar 4: compact MC (SETAR(2;2,2), T=60, k=3) verifying SE/SD ratio ~1.00 and h=1 coverage
        R_mc = 120
        se_ratios = Float64[]
        cov68 = 0
        cov90 = 0
        for r in 1:R_mc
            rng = Xoshiro(1169200 + r)
            yy = zeros(61)
            for t in 3:61
                if yy[t - 1] <= 0.0
                    yy[t] = 0.5 + 0.5 * yy[t - 1] + 0.1 * yy[t - 2] + 0.5 * randn(rng)
                else
                    yy[t] = -0.4 - 0.3 * yy[t - 1] + 0.1 * yy[t - 2] + 0.5 * randn(rng)
                end
            end
            y_tr = yy[1:60]
            y_next = yy[61]
            m_mc = estimate_setar(y_tr, 2; d=1, linearity=false)
            s2_r = y_tr[end] <= m_mc.gamma ? (m_mc.ssr1 / (m_mc.n1 - m_mc.k)) : (m_mc.ssr2 / (m_mc.n2 - m_mc.k))
            f68 = forecast(m_mc, 1; n_sim=600, conf_level=0.68, rng=Xoshiro(1169400 + r))
            f90 = forecast(m_mc, 1; n_sim=600, conf_level=0.90, rng=Xoshiro(1169400 + r))
            push!(se_ratios, f68.se[1] / sqrt(s2_r))
            (f68.ci_lower[1] <= y_next <= f68.ci_upper[1]) && (cov68 += 1)
            (f90.ci_lower[1] <= y_next <= f90.ci_upper[1]) && (cov90 += 1)
        end
        # Pre-fix unscaled ratio was 0.9465 (cov90=0.860); post-fix tracks ~1.00
        @test 0.97 <= mean(se_ratios) <= 1.03
        @test 0.56 <= cov68 / R_mc <= 0.80
        @test 0.82 <= cov90 / R_mc <= 0.97
    end

end
